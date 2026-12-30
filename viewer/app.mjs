// The page: deck text in, six views of it out. The text is the only state that matters; everything else is derived from it.
import {PRESETS} from './presets.mjs';
import {parse, edit, toFragment, fromFragment, RATES} from './deck.mjs';
import {axis, PARAMS, telemetry} from './finance.mjs';
import {bs} from './stochastic.sel.mjs';
import {DASH, INK, fmt, divisions, fit, frame, line, tag, phosphor, Surface} from './plot.mjs';

const $ = id => document.getElementById(id), esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[c]);
const VIEWS = {paths: 'PATHS & DENSITY', payoff: 'PAYOFF & GREEKS', smile: 'VOL SMILE 3D', pde: 'PDE SURFACE', calibration: 'CALIBRATION', hedge: 'DELTA-HEDGE P&L'};
const GREEKS = ['Delta', 'Gamma', 'Vega', 'Theta', 'Rho', 'Vanna', 'Volga'];
const TRACES = {payoff: GREEKS, smile: ['implied', 'local'], pde: ['PV', 'Delta', 'Gamma']};
const MESH_TRACES = {fit: null, residuals: null, 'local vol': 'vol', leverage: 'leverage'};    // what a calibrated mesh can show, and which mesh that is
const deckBox = $('deck'), scope = $('scope'), stage = $('stage'), solid = {smile: new Surface(), pde: new Surface(), mesh: new Surface()};
let view = 'payoff', leg = null, trace = {payoff: 'Gamma', smile: 'implied', pde: 'PV', calibration: 'fit'}, R = {}, job = 0, hover = null, map = null, dragging = false;

const traces = () => view === 'calibration' ? Object.keys(MESH_TRACES).filter(t => { const m = R.calibration?.data?.mesh; return m && (!MESH_TRACES[t] || m[MESH_TRACES[t]]); }) : TRACES[view] ?? [];
const meshOf = () => view === 'calibration' && traces().includes(trace.calibration) ? MESH_TRACES[trace.calibration] : null;    // the mesh on screen, if one is
const turning = () => meshOf() ? solid.mesh : solid[view];
// --- jobs: one worker answers drags, one does the long work. The drag worker only ever has one frame in hand. ---
const quick = new Worker('worker.mjs', {type: 'module'}), full = new Worker('worker.mjs', {type: 'module'});
let busy = false, waiting = null, timer = 0;
const working = on => stage.setAttribute('aria-busy', on);    // from the first request until the full solve is done
function ask(text) { working(true); if (busy) { waiting = text; return; } busy = true; quick.postMessage({id: ++job, text, quick: true}); }
quick.onmessage = ({data}) => {
  busy = false;
  if (data.part === 'frame') { R.deck = data.deck; R.book = {data: data.book}; for (const g of data.deck.legs) { const had = R.price?.legs[g.name]; R.price ??= {legs: {}}; R.price.legs[g.name] = {closed: null, pde: null, tele: had?.tele, best: data.legs[g.name] ?? had?.best, stale: true, mc: had?.mc}; } R.frameMs = data.ms; render(); }
  else if (data.part === 'refused') notice(data.message, true);
  if (waiting !== null) { const t = waiting; waiting = null; ask(t); } else if (!dragging && !timer) run();
};
let current = 0;
export function run() {
  clearTimeout(timer); timer = 0; current = ++job; R.pending = true; leaning = next = false; working(true); $('status').textContent = 'computing';
  document.body.classList.add('stale');    // what is on screen belongs to the deck before this one
  full.postMessage({id: current, text: deckBox.value, view, leg});
}
full.onmessage = ({data: {id, part, ...d}}) => {
  if (id !== current) return;
  document.body.classList.remove('stale');
  if (part === 'refused' || part === 'error') { working(false); R = {refused: d.message}; notice(d.message, true); $('status').textContent = part === 'error' ? 'failed' : 'refused'; if (part === 'error') console.error(d.stack); render(); say(d.message); return; }
  if (part === 'price') { R = {deck: d.deck, price: d.price, pending: true}; if (leg && !d.deck.legs.some(g => g.name === leg)) leg = null; notice(); }
  else if (part === 'mc') { R.mc = d.mc; for (const [n, r] of Object.entries(d.mc.legs)) { const p = R.price.legs[n]; p.mc = r; p.best ??= r.refused ? null : r; if (!p.closed && !p.pde && !r.refused) p.tele = telemetry(R.deck.model, R.deck.legs.find(g => g.name === n), r); } }
  else if (part === 'tilt') { leaning = false; R.tilt = d.tilt === null || !$('tilt-on').checked ? null : d; if (R.tilt) d.image = phosphor(d.columns, 160); if (next) { next = false; lean(); } else if (R.tilt && view === 'paths') say(tilted(d)); }
  else if (part === 'cloud') { R.cloud = d; if (!d.refused) d.image = phosphor(d.columns, d.rows); notice(); }
  else if (part === 'progress') { R.progress = `fitting ${d.what}: step ${d.steps + 1}, ${Math.round(100 * d.share)}% of its sweeps, RMS ${fmt(d.rms, 3)} bps`; if (view === 'calibration') draw(); return; }
  else if (part === 'done') { working(false); R.pending = false; R.ms = d.ms; summary(); }
  else R[part] = d;
  if (part === 'book' && d.data) { const has = n => Object.values(d.data.legs).some(l => l[n].some(Number.isFinite)); if (!has(trace.payoff)) trace.payoff = ['Gamma', 'Delta', 'Rho', ...GREEKS].find(has) ?? 'Gamma'; }
  if (part === 'calibration') { solid.mesh.node = null; notice(); }
  render();
};
for (const w of [quick, full]) w.onerror = e => { working(false); notice(`the worker failed: ${e.message}`, true); $('status').textContent = 'failed'; };

let spoken = 0;
function say(text) { clearTimeout(spoken); spoken = setTimeout(() => { $('live').textContent = text; }, 250); }
function summary() { const t = total('PV'); if (R.deck?.legs.length) say(`Book value ${fmt(t, 6)}. ${R.deck.legs.length} legs priced.`); }
const total = n => R.deck.legs.reduce((s, g) => s + g.qty * (R.price.legs[g.name]?.best?.[n] ?? NaN), 0);

function notice(message, bad = false) {
  const out = [];
  if (message) out.push(['bad', (bad ? '✕ ' : '') + message]);
  for (const n of R.deck?.notices ?? []) out.push(['', '! ' + n]);
  if (R.cloud?.why) out.push(['', `! ${R.cloud.why}; paths were drawn in float64 on the CPU`]);
  for (const w of R.calibration?.data?.warnings ?? []) out.push(['bad', '! ' + w]);
  $('notices').innerHTML = out.map(([c, t]) => `<p class="${c}">${esc(t)}</p>`).join(''); $('notices').hidden = !out.length;
}

// --- controls ---
$('preset').innerHTML = PRESETS.map(([k, name], i) => `<option value="${k}">${String(i + 1).padStart(2, '0')} · ${esc(name)}</option>`).join('') + '<option value="" hidden>your deck</option>';
$('preset').onchange = e => { deckBox.value = PRESETS.find(p => p[0] === e.target.value)[2]; leg = null; if (e.target.value.startsWith('calibrate')) show('calibration', false); else if (view === 'calibration') show('payoff', false); history.replaceState(null, '', location.pathname + location.search); run(); };
$('run').onclick = run;
$('share').onclick = async () => {
  const status = $('status'), said = 'the link is in the address bar'; history.replaceState(null, '', toFragment(deckBox.value)); status.textContent = said;
  try { await navigator.clipboard.writeText(location.href); if (status.textContent === said) status.textContent = 'link copied'; say('link copied'); } catch { say(said); }    // the clipboard may answer late, when the status is about something else
};
$('csv').onclick = () => { if (!R.deck) return; const rows = [...$('table').querySelectorAll('tr')].map(r => [...r.children].map(c => `"${c.textContent.trim()}"`).join(',')); const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([rows.join('\n') + '\n'], {type: 'text/csv'})); a.download = 'ofinance.csv'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000); };
deckBox.oninput = () => { $('preset').value = ''; clearTimeout(timer); timer = setTimeout(run, 350); };
addEventListener('keydown', e => { if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); run(); } });
$('tabs').innerHTML = Object.entries(VIEWS).map(([k, n]) => `<button role="tab" id="tab-${k}" data-view="${k}" aria-controls="stage">${esc(n)}</button>`).join('');
$('tabs').onclick = e => { const v = e.target.dataset?.view; if (v) show(v); };
$('tabs').onkeydown = e => { const d = {ArrowRight: 1, ArrowLeft: -1}[e.key]; if (!d) return; const ks = Object.keys(VIEWS), v = ks[(ks.indexOf(view) + d + ks.length) % ks.length]; show(v); $('tab-' + v).focus(); };
function show(v, draw = true) { view = v; hover = null; full.postMessage({view}); if (draw) render(); }
$('chips').onclick = e => { const b = e.target.closest('[data-leg]'); if (b) pick(leg === b.dataset.leg ? null : b.dataset.leg); };
$('chips').addEventListener('focusin', e => { const b = e.target.closest('[data-leg]'); if (b && b.matches(':focus-visible')) { hover = {leg: b.dataset.leg}; card(); } });
$('chips').addEventListener('focusout', () => { hover = null; card(); });
$('chips').addEventListener('pointerover', e => { const b = e.target.closest('[data-leg]'); if (b) { hover = {leg: b.dataset.leg}; draw(); card(); } });
$('chips').addEventListener('pointerleave', () => { hover = null; draw(); card(); });
$('greeks').onclick = e => { const t = e.target.dataset?.trace; if (t) { trace[view] = t; render(); } };
// Reweighting: the worker keeps the last paths, so moving the slider only weighs them again.
let leaning = false, next = false;
function lean() {
  const on = $('tilt-on').checked; $('tilt-to').disabled = !on; if (!on) R.tilt = null;
  if (leaning && on) { next = true; return; }
  leaning = on && !!R.cloud && !R.cloud.refused; next = false; full.postMessage({tilt: on ? $('tilt-to').value / 100 : null}); render();
}
$('tilt-on').onchange = $('tilt-to').oninput = lean;
const tilted = d => `Reweighted to a volatility of ${(100 * d.vol).toFixed(1)}%: worth ${Math.round(d.effective).toLocaleString('en')} of ${d.paths.toLocaleString('en')} equal paths, forward off by ${fmt(100 * d.drift, 2)}%`;
function pick(name) { leg = name; render(); if (name) say(describe(name)); if (view === 'pde') run(); }
function describe(name) { const g = R.deck?.legs.find(x => x.name === name), b = R.price?.legs[name]?.best; return g ? `${name}: ${g.qty} ${g.kind}${g.K ? `, strike ${g.K}` : ''}${g.B ? `, ${g.barrier} barrier ${g.B}` : ''}, expiry ${g.T} years. Value ${fmt(b?.PV)}, delta ${fmt(b?.Delta)}.` : ''; }

// --- drawing ---
const swatch = i => `<svg width="20" height="4" aria-hidden="true"><path d="M0 2H20" stroke="currentColor" stroke-width="1.8" stroke-dasharray="${DASH[i % DASH.length].join(' ')}"/></svg>`;
function render() {
  for (const b of $('tabs').children) { const on = b.dataset.view === view; b.setAttribute('aria-selected', on); b.tabIndex = on ? 0 : -1; }
  stage.setAttribute('aria-labelledby', 'tab-' + view);
  const legs = R.deck?.legs ?? [], chips = $('chips'), names = legs.map(g => `${g.name} ${g.qty} ${g.kind}`).join('|');
  if (chips.dataset.names !== names) { chips.dataset.names = names; chips.innerHTML = legs.map((g, i) => `<button data-leg="${esc(g.name)}">${swatch(i)}${esc(g.name)} ${g.qty > 0 ? '+' : ''}${g.qty} ${esc(g.kind)}</button>`).join(''); }
  for (const b of chips.children) { b.setAttribute('aria-pressed', b.dataset.leg === leg); b.setAttribute('aria-label', describe(b.dataset.leg)); }
  const tr = traces(); if (tr.length && view === 'calibration' && !tr.includes(trace.calibration)) trace.calibration = 'fit'; $('greeks').innerHTML = tr.map(t => `<button data-trace="${t}" aria-pressed="${t === trace[view]}">${t}</button>`).join('');
  const vol = R.cloud?.vol, to = $('tilt-to'); $('tilt').hidden = view !== 'paths' || !(vol > 0);
  if (vol > 0) { const v = `${(vol * to.value).toFixed(1)}%`; $('tilt-is').textContent = v; to.setAttribute('aria-valuetext', `${v}, which is ${to.value}% of the model's`); }
  table(); draw(); pins(); card();
}

function table() {
  if (!R.deck || !R.price) { $('table').innerHTML = ''; $('ledger').innerHTML = ''; return; }
  const ci = r => r?.refused ? `<small title="${esc(r.refused)}">refused</small>` : r ? `${fmt(r.PV, 6)} <small>±${fmt(1.96 * r.se, 2)}</small>` : R.pending ? '<small>…</small>' : '—';
  const row = g => { const p = R.price.legs[g.name] ?? {}, b = p.best ?? {}; return `<tr class="${g.name === leg ? 'sel' : ''}"><th scope="row">${esc(g.name)}</th><td>${g.qty}</td><td>${p.stale && !p.closed ? fmt(b.PV, 6) : fmt(p.closed?.PV, 6)}</td><td>${fmt(p.pde?.PV, 6)}</td><td class="${p.stale ? 'stale' : ''}">${ci(p.mc)}</td><td>${p.tele?.IV ? (100 * p.tele.IV).toFixed(2) : '—'}</td>${GREEKS.map(n => `<td>${fmt(b[n] ?? (n === 'Delta' && b.Delta1 !== undefined ? b.Delta1 : NaN))}</td>`).join('')}</tr>`; };
  if (view === 'calibration' && R.calibration?.data) {
    const c = R.calibration.data; $('table').innerHTML = `<table><caption>Calibration to quotes</caption><thead><tr><th scope="col">Expiry</th><th scope="col">Strike</th><th scope="col">Quoted IV %</th><th scope="col">Model IV %</th><th scope="col">Error, bps</th></tr></thead><tbody>${c.rows.map(r => `<tr><th scope="row">${r[0]}</th><td>${r[1]}</td><td>${(100 * r[2]).toFixed(3)}</td><td>${(100 * r[3]).toFixed(3)}</td><td>${(1e4 * (r[3] - r[2]) + 0).toFixed(2).replace(/^-(0\.0+)$/, '$1')}</td></tr>`).join('')}</tbody></table>`;
  } else if (view === 'paths' && R.tilt) {
    $('table').innerHTML = `<table><caption>Legs on the reweighted paths</caption><thead><tr><th scope="col">Leg</th><th scope="col">Qty</th><th scope="col">Paths as drawn</th><th scope="col">Reweighted</th><th scope="col">Change</th><th scope="col" title="Black–Scholes at the same volatility. A leg that depends only on S at expiry should match it; the rest shows what the model's own paths add.">Black–Scholes</th></tr></thead><tbody>${R.deck.legs.map(g => { const l = R.tilt.legs[g.name] ?? {}; return `<tr class="${g.name === leg ? 'sel' : ''}"><th scope="row">${esc(g.name)}</th><td>${g.qty}</td><td>${fmt(l.before, 6)}</td><td>${fmt(l.PV, 6)}</td><td>${fmt(l.PV - l.before)}</td><td>${fmt(l.lognormal ?? NaN, 6)}</td></tr>`; }).join('')}</tbody></table>`;
  } else if (view === 'hedge' && R.hedge?.data) $('table').innerHTML = `<table><caption>Replication error</caption><thead><tr><th scope="col">Rebalances</th><th scope="col">Mean P&amp;L</th><th scope="col">Standard deviation</th><th scope="col">sd × √N</th></tr></thead><tbody>${R.hedge.data.runs.map(r => `<tr><th scope="row">${r.n}</th><td>${fmt(r.mean)}</td><td>${fmt(r.sd)}</td><td>${fmt(r.sd * Math.sqrt(r.n))}</td></tr>`).join('')}</tbody></table>`;
  else if (R.deck.legs.length) $('table').innerHTML = `<table><caption>Prices and Greeks by leg</caption><thead><tr><th scope="col">Leg</th><th scope="col">Qty</th><th scope="col">Closed / Fourier</th><th scope="col">PDE</th><th scope="col">Monte Carlo</th><th scope="col">IV %</th>${GREEKS.map(g => `<th scope="col">${g}</th>`).join('')}</tr></thead><tbody>${R.deck.legs.map(row).join('')}<tr class="total"><th scope="row">Book</th><td></td><td colspan="2" title="Each leg by its closed form, else its PDE, else Monte Carlo">${fmt(total('PV'), 6)}</td><td></td><td></td>${GREEKS.map(n => `<td>${fmt(total(n))}</td>`).join('')}</tr></tbody></table>`;
  else $('table').innerHTML = '';
  const m = R.mc, mg = m?.martingale, bits = [];
  if (mg) bits.push(`martingale error <b>${fmt(mg[0], 2)}</b> ±${fmt(1.96 * mg[1], 2)}`);
  if (m?.VaR99 !== undefined) bits.push(`VaR 99% <b>${fmt(m.VaR99)}</b>`, `CVaR 99% <b>${fmt(m.CVaR99)}</b>`);
  $('ledger').innerHTML = bits.join(' · ');
}

const DRAW = {paths: drawPaths, payoff: drawPayoff, smile: drawSmile, pde: drawPde, calibration: drawCalibration, hedge: drawHedge};
function draw() {
  map = null; let msg = '';
  const part = {paths: 'cloud', payoff: 'book'}[view] ?? view, d = R[part];
  if (R.refused) msg = R.refused; else if (d?.refused) msg = d.refused; else if (!d) msg = view === 'calibration' && R.progress || 'computing';
  $('message').textContent = msg; $('message').style.display = msg ? 'grid' : 'none';
  if (!R.pending && !R.refused && R.ms !== undefined && !dragging) $('status').textContent = `done in ${Math.round(R.ms)} ms`;
  if (msg) { fit(scope); scope.setAttribute('aria-label', msg); return; }
  DRAW[view](d.data ?? d);
}
const edges = (w, h) => ({x: 58, y: 28, w: w - 58 - 18, h: h - 28 - 28}), lit = () => hover?.leg ?? leg;

const atZero = d => d.zero > 5e-5 ? `${(100 * d.zero).toFixed(d.zero < 0.01 ? 2 : 1)}% of paths at zero` : '';

function drawPaths(d) {
  const lean = R.tilt, shown = lean ?? d;    // the lines stay as drawn: only their weight changed
  const {c, w, h} = fit(scope), side = Math.min(260, w * 0.27), e = edges(w, h), box = {...e, w: e.w - side - 14}, right = {...e, x: box.x + box.w + 14, w: side}, Y = divisions(d.lo, d.hi, 8), T = d.t.at(-1), X = {lo: 0, hi: T, step: T / 10, n: 10};
  const f = frame(c, box, X, Y, {xName: 't, years', yName: `${d.paths.toLocaleString('en')} paths of ${d.unit}`});
  c.save(); c.beginPath(); c.rect(box.x, box.y, box.w, box.h); c.clip(); c.imageSmoothingEnabled = true;
  for (let i = 0; i < d.t.length - 1; i++) { const k = c.getTransform().a, a = Math.round(f.px(d.t[i]) * k) / k, b = Math.round(f.px(d.t[i + 1]) * k) / k; c.drawImage(shown.image, i + 0.5, 0, 1, d.rows, a, f.py(d.hi), b - a, f.py(d.lo) - f.py(d.hi)); }
  c.restore(); const tx = d.t.map(f.px); d.lines.forEach(l => line(c, box, tx, Array.from(l, f.py), {width: 0.7, alpha: 0.32}));
  const g = frame(c, right, {lo: 0, hi: 4, step: 1, n: 4}, Y, {labels: false}), top = Math.max(...d.density, ...shown.density, ...(d.zero ? [] : d.fp?.p ?? [])) * 1.08, bar = right.h * (d.hi - d.lo) / (Y.hi - Y.lo) / d.rows;
  c.fillStyle = '#4c4c51'; shown.density.forEach((p, i) => c.fillRect(right.x, g.py(d.lo + (i + 1) * (d.hi - d.lo) / d.rows), p / top * right.w, bar + 0.4));
  if (lean) line(c, right, Array.from(d.density, p => right.x + p / top * right.w), Array.from(d.density, (_, i) => g.py(d.lo + (i + 0.5) * (d.hi - d.lo) / d.rows)), {width: 1.2, dash: [3, 3], color: INK.mid});
  else if (d.fp) line(c, right, d.fp.p.map(p => right.x + Math.min(1, p / top) * right.w), d.fp.x.map(g.py), {width: 2});
  c.fillStyle = INK.mid; c.textAlign = 'left'; c.textBaseline = 'bottom'; c.fillText(`density at t = ${fmt(T)}`, right.x, right.y - 5);
  c.textBaseline = 'top'; c.textAlign = 'right'; c.fillStyle = INK.low; c.fillText(lean ? 'dashes: as drawn' : d.fp ? `line: Fokker–Planck · KS ${fmt(d.fp.ks, 2)}` : 'fill: paths', right.x + right.w, right.y + right.h + 5); if (!lean) c.fillText(atZero(d), right.x + right.w - 6, right.y + 6);    // at zero the density can have no bound: the line stops at the frame
  for (const [i, l] of R.deck.legs.entries()) {
    if (d.unit !== 'S') break; const b = R.price.legs[l.name]?.pde?.boundary, on = lit() === l.name;
    if (b) { line(c, box, b.map(p => f.px(p[0])), b.map(p => f.py(p[1])), {width: 2.4, dash: [8, 4]}); const p = b[Math.floor(b.length * 0.35)]; tag(c, `S*(t) ${l.name}`, f.px(p[0]), f.py(p[1]) + 14, {color: INK.hi}); }
    if (l.K && (on || !lit())) { line(c, box, [f.px(0), f.px(l.T)], [f.py(l.K), f.py(l.K)], {dash: DASH[i % DASH.length], width: on ? 1.8 : 1, color: on ? INK.hi : INK.mid}); if (on) tag(c, `K ${l.K}`, f.px(0) + 6, f.py(l.K) - 9, {color: INK.hi}); }
    if (l.B && (on || !lit())) line(c, box, [f.px(0), f.px(l.T)], [f.py(l.B), f.py(l.B)], {width: 2.6, color: INK.mid});
  }
  map = {...f, kind: 'paths'};
  if (hover?.x !== undefined && hover.x >= 0 && hover.x <= T) { line(c, box, [f.px(hover.x), f.px(hover.x)], [box.y, box.y + box.h], {width: 1, color: INK.mid, dash: [2, 3]}); line(c, box, [box.x, box.x + box.w], [f.py(hover.y), f.py(hover.y)], {width: 1, color: INK.mid, dash: [2, 3]}); }
  scope.setAttribute('aria-label', `${d.paths} simulated paths to ${T} years, drawn by ${d.by}. ${lean ? `${tilted(lean)}.` : d.fp ? `Kolmogorov-Smirnov distance to the Fokker-Planck density ${fmt(d.fp.ks, 2)}.${atZero(d) && ` ${atZero(d)}, where they stay.`}` : ''}`);
  if (!R.pending) $('status').textContent = lean ? tilted(lean) : `${d.by} · ${d.paths.toLocaleString('en')} paths × ${d.t.length - 1} steps in ${Math.round(d.ms)} ms`;
}

function drawPayoff(d) {
  const {c, w, h} = fit(scope), e = edges(w, h), rail = 30, gap = 34, space = e.h - rail - gap, up = {...e, h: Math.round(space * 0.6)}, dn = {...e, y: e.y + Math.round(space * 0.6) + gap, h: space - Math.round(space * 0.6)}, legs = R.deck.legs, x = d.x, name = trace.payoff;
  const sum = k => x.map((_, i) => legs.reduce((s, g) => s + g.qty * (d.legs[g.name]?.[k][i] ?? NaN), 0)), pv = sum('PV'), pay = sum('payoff'), gk = sum(name), X = divisions(d.lo, d.hi, 10), on = lit(), g1 = on && legs.find(g => g.name === on), of = k => g1 ? d.legs[on][k].map(v => v * g1.qty) : null;
  const range = (...s) => { const v = s.flat().filter(Number.isFinite); return v.length ? [Math.min(0, ...v), Math.max(0, ...v)] : [0, 1]; }, Y = divisions(...range(pv, pay, of('PV') ?? []), 8), inside = gk.filter((_, i) => Number.isFinite(gk[i])), G = divisions(...range(inside, ...legs.map(g => d.legs[g.name][name].map(v => v * g.qty))), 4);
  const f = frame(c, up, X, Y, {yName: 'value of the book', xName: d.axis}), g = frame(c, dn, X, G, {yName: `${name} of the book, and by leg`}), px = x.map(f.px);
  line(c, up, [up.x, up.x + up.w], [f.py(0), f.py(0)], {width: 1, color: '#5a5a60'}); line(c, dn, [dn.x, dn.x + dn.w], [g.py(0), g.py(0)], {width: 1, color: '#5a5a60'});
  line(c, up, [f.px(d.at), f.px(d.at)], [up.y, up.y + up.h], {width: 1, color: INK.mid, dash: [1, 3]});
  line(c, up, px, pay.map(f.py), {width: 1.4, dash: [5, 4], color: INK.mid}); line(c, up, px, pv.map(f.py), {width: 2.4, alpha: on ? 0.45 : 1});
  if (g1) line(c, up, px, of('PV').map(f.py), {width: 2, dash: DASH[legs.indexOf(g1) % DASH.length]});
  legs.forEach((l, i) => line(c, dn, px, d.legs[l.name][name].map(v => g.py(v * l.qty)), {dash: DASH[i % DASH.length], width: l.name === on ? 2.4 : 1.1, color: l.name === on ? INK.hi : INK.low, alpha: on && l.name !== on ? 0.5 : 1})); line(c, dn, px, gk.map(g.py), {width: 2.2, alpha: on ? 0.4 : 1});
  const last = s => { let i = s.length - 1; while (i > 0 && !(px[i] < up.x + up.w - 4 && Number.isFinite(s[i]))) i--; return i; }, i1 = last(pv), i2 = last(pay), ya = f.py(pv[i1]), yb = f.py(pay[i2]), close = Math.abs(ya - yb) < 16, into = v => Math.max(up.y + 8, Math.min(up.y + up.h - 8, v));
  if (Number.isFinite(ya)) tag(c, 'now', px[i1] - 6, into(ya - 10), {align: 'right', color: INK.hi}); if (Number.isFinite(yb)) tag(c, 'at expiry', px[i2] - (close ? 46 : 6), into(yb + (close ? 11 : -10)), {align: 'right'});
  if (hover?.x !== undefined) for (const b of [up, dn]) line(c, b, [f.px(hover.x), f.px(hover.x)], [b.y, b.y + b.h], {width: 1, color: INK.mid, dash: [2, 3]});
  const Tm = Math.max(...legs.map(l => l.T)) * 1.7, ry = e.y + e.h + 8; c.fillStyle = INK.low; c.textAlign = 'right'; c.textBaseline = 'middle'; c.fillText('expiry', e.x - 6, ry); line(c, {x: e.x, y: ry - 6, w: e.w, h: 12}, [e.x, e.x + e.w], [ry, ry], {width: 1, color: INK.axis});
  map = {...f, kind: 'payoff', X, up, dn, rail: {y: ry, x: e.x, w: e.w, max: railMax ?? Tm}};
  scope.setAttribute('aria-label', `Book value and ${name} against ${d.axis}. At ${fmt(d.at)} the book is worth ${fmt(total('PV'), 6)}.`);
  if (R.frameMs && dragging) $('status').textContent = `frame in ${fmt(R.frameMs, 2)} ms`;
}

function drawSmile(d) {
  const which = trace.smile === 'local' ? d.local : d.iv; solid.smile.draw(scope, {x: d.ks, y: d.Ts, z: which.map(r => r.map(v => 100 * v)), xName: 'ln(K / F)', yName: 'T, years', zName: `${trace.smile} volatility, %`});
  map = {kind: 'smile'}; scope.setAttribute('aria-label', `${trace.smile} volatility surface over log-moneyness and expiry${d.approx ? `, by ${d.approx}` : ''}. Arrow keys move between nodes; shift and arrows turn it.`);
}
function drawPde(d) {
  const k = trace.pde; solid.pde.draw(scope, {x: d.S, y: d.t, z: d[k], xName: 'S', yName: 't, years', zName: `${k} of ${d.leg}`, clip: k === 'Gamma', trace: k === 'PV' && d.boundary ? d.boundary.filter(b => b[1] >= d.S[0] && b[1] <= d.S.at(-1)).map(([t, s]) => { const g = R.deck.legs.find(l => l.name === d.leg); return [s, t, g ? Math.abs(s - g.K) : 0]; }) : null});
  map = {kind: 'pde'}; scope.setAttribute('aria-label', `${k} of ${d.leg} over spot and time, from the ${d.by}. Arrow keys move between nodes; shift and arrows turn it.`); if (!R.pending) $('status').textContent = `${d.leg}: ${d.by}${d.boundary ? ' · dashed: exercise boundary S*(t)' : ''}`;
}

function drawMesh(d, key) {    // the fitted mesh itself, over spot and time
  const m = d.mesh, name = key === 'vol' ? 'local volatility, %' : 'leverage L';
  solid.mesh.draw(scope, {x: m.S, y: m.t, z: key === 'vol' ? m.vol.map(r => r.map(v => 100 * v)) : m.leverage, xName: 'S', yName: 't, years', zName: name});
  map = {kind: 'mesh'}; if (!R.pending) $('status').textContent = `${m.t.length} × ${m.S.length} mesh · RMS ${fmt(d.rms_bps, 3)} bps in ${d.steps} steps`;
  scope.setAttribute('aria-label', `Fitted ${name.replace(', %', '')} over spot and time, ${m.t.length} times by ${m.S.length} spots. Arrow keys move between nodes; shift and arrows turn it.`);
}
function drawResiduals(d) {
  const {c, w, h} = fit(scope), n = d.slices.length, k = Math.min(n, Math.max(1, Math.ceil(Math.sqrt(n * w / h / 1.5)))), rows = Math.ceil(n / k), cw = w / k, ch = (h - 26) / rows, bps = r => 1e4 * (r[3] - r[2]), top = Math.max(...d.rows.map(r => Math.abs(bps(r)))), Y = divisions(-Math.max(0.1, top), Math.max(0.1, top), 8), xs = d.slices.flatMap(s => [s.k[0], s.k.at(-1)]), X = divisions(Math.min(...xs), Math.max(...xs), 10);
  map = {kind: 'calibration', panels: []};
  d.slices.forEach((s, i) => {
    const box = {x: (i % k) * cw + 50, y: Math.floor(i / k) * ch + 28, w: cw - 66, h: ch - 58}, f = frame(c, box, X, Y, {xName: 'ln(K / F)', yName: `T = ${s.T} · error, bps`});
    line(c, box, [box.x, box.x + box.w], [f.py(0), f.py(0)], {width: 1, color: INK.mid});
    for (const r of d.rows.filter(r => r[0] === s.T)) { const x = f.px(Math.log(r[1] / d.F[s.T])), y = f.py(bps(r)); line(c, box, [x, x], [f.py(0), y], {width: 2}); c.beginPath(); c.arc(x, y, 4, 0, 7); c.fillStyle = '#fff'; c.fill(); map.panels.push({x, y, r}); }
  });
  c.fillStyle = INK.mid; c.textAlign = 'left'; c.textBaseline = 'alphabetic'; c.fillText(`${d.kind} · RMS ${fmt(d.rms_bps, 3)} bps · largest ${fmt(top, 3)} bps · error: model − quote`, 14, h - 10);
  scope.setAttribute('aria-label', `Residuals of ${d.kind} at ${d.rows.length} quotes in basis points: RMS ${fmt(d.rms_bps, 3)}, largest ${fmt(top, 3)}. Arrow keys move between quotes.`);
}
function drawCalibration(d) {
  if (meshOf()) return drawMesh(d, meshOf()); if (d.mesh && trace.calibration === 'residuals') return drawResiduals(d);
  const {c, w, h} = fit(scope), n = d.slices.length, cols = Math.ceil(Math.sqrt(n * w / h / 1.5)) || 1, k = Math.min(n, Math.max(1, cols)), rows = Math.ceil(n / k), cw = w / k, ch = (h - 26) / rows, all = [...d.rows.flatMap(r => [r[2], r[3]]), ...d.slices.flatMap(s => s.w.map(v => Math.sqrt(Math.max(v, 0) / s.T)))].map(v => 100 * v), Y = divisions(Math.min(...all), Math.max(...all), 8), xs = d.slices.flatMap(s => [s.k[0], s.k.at(-1)]), X = divisions(Math.min(...xs), Math.max(...xs), 10);
  map = {kind: 'calibration', panels: []};
  d.slices.forEach((s, i) => {
    const box = {x: (i % k) * cw + 50, y: Math.floor(i / k) * ch + 28, w: cw - 66, h: ch - 58}, f = frame(c, box, X, Y, {xName: 'ln(K / F)', yName: `T = ${s.T} · IV %`});
    s.g.forEach((g, j) => { if (g < 0) { c.fillStyle = 'rgba(255,255,255,.12)'; c.fillRect(f.px(s.k[j]) - 2, box.y, 4, box.h); } });
    line(c, box, s.k.map(f.px), s.w.map(v => f.py(100 * Math.sqrt(Math.max(v, 0) / s.T))), {width: 2});
    for (const r of d.rows.filter(r => r[0] === s.T)) { const x = f.px(Math.log(r[1] / d.F[s.T])), y = f.py(100 * r[2]); c.beginPath(); c.arc(x, y, 4.5, 0, 7); c.fillStyle = '#0a0a0a'; c.fill(); c.strokeStyle = '#fff'; c.lineWidth = 1.6; c.setLineDash([]); c.stroke(); map.panels.push({x, y, r}); }
  });
  const text = d.params.map(([T, p]) => `${T === null ? '' : `T=${T}  `}${(PARAMS[d.kind] ?? []).map((q, i) => `${q} ${fmt(p[i])}`).join('  ')}`); c.fillStyle = INK.mid; c.textAlign = 'left'; c.textBaseline = 'alphabetic'; c.fillText(`${d.kind} · RMS ${fmt(d.rms_bps, 3)} bps · circles: quotes, line: fit${text.length === 1 ? ' · ' + text[0] : ''}${d.mesh ? ` · grid good to about ${fmt(d.grid_bps, 2)} bps · legs stay under .model` : ''}`, 14, h - 10);
  scope.setAttribute('aria-label', `${d.kind} fitted to ${d.rows.length} quotes, RMS error ${fmt(d.rms_bps, 3)} basis points. ${text.length ? text.join('; ') + '. ' : ''}${d.warnings.length ? d.warnings.join('; ') : 'No static arbitrage found.'}`);
}

function drawHedge({runs}) {
  const {c, w, h} = fit(scope), n = runs.length, ch = h / n, top = 4 * Math.max(...runs.map(r => r.sd)), mid = runs[0].mean, X = divisions(mid - top, mid + top, 10);
  runs.forEach((r, i) => {
    const box = {x: 58, y: i * ch + 26, w: w - 76, h: ch - 52}, bins = 100, H = Array(bins).fill(0); for (const p of r.pnl) { const b = Math.floor((p - X.lo) / (X.hi - X.lo) * bins); if (b >= 0 && b < bins) H[b]++; }
    const Y = divisions(0, Math.max(...H) / r.pnl.length * 100, 4), f = frame(c, box, X, Y, {yName: `N = ${r.n} rebalances · sd ${fmt(r.sd, 3)} · % of paths`, xName: "P&L of selling the book and hedging it"});
    c.fillStyle = '#c4c4ca'; H.forEach((v, b) => { if (v) { const y = f.py(100 * v / r.pnl.length); c.fillRect(box.x + b * box.w / bins + 0.5, y, box.w / bins - 1.5, box.y + box.h - y); } }); line(c, box, [f.px(0), f.px(0)], [box.y, box.y + box.h], {width: 1.4, dash: [3, 3]});
  });
  map = {kind: 'hedge'}; if (!R.pending) $('status').textContent = `${runs[0].pnl.length.toLocaleString('en')} paths, hedged at the model's own delta`; scope.setAttribute('aria-label', `Replication error. ${runs.map(r => `${r.n} rebalances: standard deviation ${fmt(r.sd, 3)}`).join('; ')}.`);
}

// --- pins: strikes, barriers and expiries as sliders in the page ---
let railMax = null, grab = 0;
const nice = v => { const e = 10 ** Math.floor(Math.log10(v)), r = v / e; return e * (r < 1.5 ? 1 : r < 3.5 ? 2 : r < 7.5 ? 5 : 10); }, snap = (v, s) => +(Math.round(v / s) * s).toPrecision(8);
function pins() {
  const box = $('pins'), want = new Map();
  if (view === 'payoff' && map && R.deck) {
    const ax = axis(R.deck), {up, rail} = map, place = [], rowOf = (x, w) => { let r = 0; while (place.some(p => p.r === r && Math.abs(p.x - x) < (p.w + w) / 2 + 4)) r++; place.push({x, r, w}); return r; };
    for (const g of R.deck.legs) {
      const f = ax.of(g);
      for (const [key, attr, word] of [['K', 'strike', 'strike'], ['B', 'barrier', `${g.barrier} barrier`]]) {
        if (!f || !g[key]) continue; const m = key === 'K' ? f : {x: v => v, K: v => v}, x = map.px(m.x(g[key]));
        if (!(x >= up.x - 1 && x <= up.x + up.w + 1)) continue;
        const text = `${g.name} ${key} ${fmt(g[key], 6)}`; want.set(`${attr}:${g.name}`, {attr, g, key, word, x, true: x, y: up.y, h: map.dn.y + map.dn.h - up.y, text, row: rowOf(x, text.length * 6.1 + 12), step: nice((m.K(map.X.hi) - m.K(map.X.lo)) / 500 || 1e-4), from: px => m.K(map.ix(px))});
      }
    }
    const ts = []; for (const g of R.deck.legs) { const x = rail.x + g.T / rail.max * rail.w, text = `${g.name} ${fmt(g.T)}y`, w = text.length * 6.1 + 12; let shift = 0; for (const p of ts) if (Math.abs(p - (x + shift)) < w) shift = p + w + 3 - x; ts.push(x + shift); want.set(`expiry:${g.name}`, {attr: 'expiry', g, key: 'T', word: 'expiry in years', true: x, x: Math.min(x + shift, rail.x + rail.w - 8), y: rail.y - 8, h: 16, text, row: 0, step: nice(rail.max / 100), from: px => (px - rail.x) / rail.w * rail.max}); }
  }
  for (const el of [...box.children]) if (!want.has(el.dataset.id)) el.remove();
  for (const [id, p] of want) {
    let el = [...box.children].find(e => e.dataset.id === id);
    if (!el) { el = document.createElement('div'); el.className = 'pin'; el.dataset.id = id; el.setAttribute('data-' + p.attr, p.g.name); el.setAttribute('role', 'slider'); el.tabIndex = 0; el.append(document.createElement('span')); wire(el); box.append(el); }
    el.pin = p; el.classList.toggle('sel', p.g.name === lit()); el.style.cssText = `left:${p.x}px;top:${p.y}px;height:${p.h}px`; el.firstChild.style.top = (p.attr === 'expiry' ? 0 : 3 + 18 * p.row) + 'px'; el.firstChild.textContent = p.text;
    el.setAttribute('aria-label', `${p.g.name} ${p.word}`); el.setAttribute('aria-valuenow', p.g[p.key]); el.setAttribute('aria-valuetext', `${fmt(p.g[p.key], 6)}`); el.setAttribute('aria-valuemin', p.step); el.setAttribute('aria-valuemax', fmt(Math.max(p.g[p.key], p.attr === 'expiry' ? map.rail.max : p.key === 'K' ? p.from(map.up.x) > p.from(map.up.x + map.up.w) ? p.from(map.up.x) : p.from(map.up.x + map.up.w) : map.X.hi), 6));
  }
}
function set(p, value) {
  let v = Math.max(p.step, snap(value, p.step)); const S0 = R.deck.model.S0;
  if (p.key === 'B') v = p.g.barrier[0] === 'u' ? Math.max(v, snap(S0 + p.step, p.step)) : Math.min(v, snap(S0 - p.step, p.step));
  if (v === p.g[p.key]) return;
  const all = p.key === 'T' && (R.deck.model.kind === 'sabr' || (view === 'payoff' && R.deck.asked.includes('hedge')));    // these need one expiry for every leg
  let text = deckBox.value; for (const g of all ? R.deck.legs : [p.g]) text = edit(text, g.name, p.key, v);
  const {scrollTop, scrollLeft} = deckBox; deckBox.value = text; deckBox.scrollTop = scrollTop; deckBox.scrollLeft = scrollLeft; $('preset').value = '';
  p.g[p.key] = v; ask(text);
}
function wire(el) {
  el.onpointerdown = e => { e.preventDefault(); el.focus({preventScroll: true}); el.setPointerCapture(e.pointerId); dragging = true; grab = e.clientX - stage.getBoundingClientRect().left - el.pin.true; railMax = map.rail.max; if (leg !== el.pin.g.name) { leg = el.pin.g.name; render(); } ask(deckBox.value); };    // a frame of the deck as it is, so that the first move finds the other legs done
  el.onpointermove = e => { if (!dragging || !el.hasPointerCapture(e.pointerId) || !map) return; set(el.pin, el.pin.from(e.clientX - stage.getBoundingClientRect().left - grab)); };
  el.onpointerup = el.onpointercancel = () => { if (!dragging) return; dragging = false; railMax = null; if (!busy) run(); say(describe(el.pin.g.name)); };
  el.onkeydown = e => {
    const d = {ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 10, PageDown: -10}[e.key]; if (!d) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(leg === el.pin.g.name ? null : el.pin.g.name); } return; }
    e.preventDefault(); const p = el.pin; set(p, p.g[p.key] + d * (e.shiftKey ? 10 : 1) * p.step * 5); say(`${p.g.name} ${p.word} ${fmt(p.g[p.key], 6)}`);
  };
  el.onfocus = el.onpointerenter = () => { if (!dragging) { hover = {leg: el.pin.g.name}; draw(); card(); } }; el.onblur = el.onpointerleave = () => { if (!dragging) { hover = null; draw(); card(); } };
}

// --- probing ---
const lineOf = (k, v) => `${k.padEnd(7)}${v}`;
function card() {
  const box = $('card'); let text = '', at = null;
  if (hover && map && R.deck) {
    if (hover.leg) {
      const p = R.price?.legs[hover.leg], b = p?.best; if (b) { text = `<b>${esc(hover.leg)}</b>\n` + [lineOf('PV', fmt(b.PV, 6)), p.tele?.IV ? lineOf('IV %', (100 * p.tele.IV).toFixed(2)) : '', ...GREEKS.map(n => b[n] === undefined ? '' : lineOf(n, fmt(b[n]))), p.tele?.PITM !== undefined ? lineOf('P(ITM)', fmt(p.tele.PITM, 3)) : ''].filter(Boolean).join('\n'); at = [stage.clientWidth, 34]; }
    } else if (map.kind === 'payoff' && hover.x !== undefined) {
      const d = R.book.data, i = Math.max(0, Math.min(d.x.length - 1, Math.round((hover.x - d.x[0]) / (d.x[1] - d.x[0])))), g = R.deck.legs.filter(l => !leg || l.name === leg), v = k => g.reduce((s, l) => s + l.qty * d.legs[l.name][k][i], 0);
      text = `<b>${leg ? esc(leg) : 'book'}</b> at ${fmt(d.x[i])}\n` + ['PV', 'payoff', ...GREEKS].map(k => lineOf(k, fmt(v(k)))).join('\n'); at = [hover.px, hover.py];
    } else if (map.kind === 'paths' && hover.x !== undefined && hover.x >= 0 && hover.x <= R.cloud.t.at(-1)) {
      const d = R.cloud, i = d.t.reduce((b, t, j) => Math.abs(t - hover.x) < Math.abs(d.t[b] - hover.x) ? j : b, 0), h = d.columns[i], b = Math.floor((hover.y - d.lo) / (d.hi - d.lo) * d.rows); let below = 0, all = 0; h.forEach((v, j) => { all += v; if (j <= b) below += v; });
      text = `t      ${fmt(d.t[i], 3)}\n${d.unit.padEnd(7)}${fmt(hover.y)}\nP(&lt;${esc(d.unit)}) ${fmt(below / Math.max(all, 1), 3)}`; at = [hover.px, hover.py];
    } else if (map.kind === 'smile' && solid.smile.node) {
      const d = R.smile.data, [i, j] = solid.smile.node, T = d.Ts[j], F = d.S0 * Math.exp((d.r - d.q) * T), K = F * Math.exp(d.ks[i]), iv = d.iv[j][i], phi = K >= F ? 1 : -1;
      if (Number.isFinite(iv)) { const o = bs(d.S0, K, T, d.r, d.q, iv, phi); text = `<b>${phi > 0 ? 'call' : 'put'} K ${fmt(K)} T ${fmt(T, 3)}</b>\n` + [['PV', o[0]], ['IV %', 100 * iv], ['local %', 100 * d.local[j][i]], ['Delta', o[1]], ['Gamma', o[2]], ['Vega', o[3]], ['Theta', -o[4]], ['Vanna', o[6]], ['Volga', o[7]]].map(([k, v]) => lineOf(k + ' ', fmt(v))).join('\n') + '\n<small>Black–Scholes Greeks at this IV</small>'; at = [12, 12]; }
    } else if (map.kind === 'pde' && solid.pde.node) { const d = R.pde.data, [i, j] = solid.pde.node; text = `<b>${esc(d.leg)}</b> S ${fmt(d.S[i])} t ${fmt(d.t[j], 3)}\n` + ['PV', 'Delta', 'Gamma'].map(k => lineOf(k, fmt(d[k][j][i]))).join('\n'); at = [12, 12]; }
    else if (map.kind === 'mesh' && solid.mesh.node) { const m = R.calibration.data.mesh, [i, j] = solid.mesh.node; text = `<b>S ${fmt(m.S[i])} t ${fmt(m.t[j], 3)}</b>\n${lineOf(m.leverage ? 'local % ' : 'vol %', fmt(100 * m.vol[j][i]))}${m.leverage ? '\n' + lineOf('L', fmt(m.leverage[j][i])) : ''}`; at = [12, 12]; }
    else if (map.kind === 'calibration' && hover.quote) { const r = hover.quote.r; text = `<b>K ${r[1]} T ${r[0]}</b>\n${lineOf('quote', (100 * r[2]).toFixed(3))}\n${lineOf('model', (100 * r[3]).toFixed(3))}\n${lineOf('bps', (1e4 * (r[3] - r[2])).toFixed(2).replace(/^-(0\.0+)$/, '$1'))}`; at = [hover.quote.x, hover.quote.y]; }
  }
  box.innerHTML = text; box.style.display = text ? 'block' : 'none';
  if (text) { const w = box.offsetWidth, h = box.offsetHeight; box.style.left = Math.max(4, at[0] + 16 + w > stage.clientWidth ? at[0] - w - 16 : at[0] + 16) + 'px'; box.style.top = Math.max(4, Math.min(at[1] + 12, stage.clientHeight - h - 6)) + 'px'; }
}
let turn = null;
scope.onpointerdown = e => { if (turning()) { turn = [e.clientX, e.clientY]; scope.setPointerCapture(e.pointerId); } };
scope.onpointerup = scope.onpointercancel = () => { turn = null; };
scope.onpointermove = e => {
  if (!map) return; const r = stage.getBoundingClientRect(), px = e.clientX - r.left - 1, py = e.clientY - r.top - 1, s = turning();
  if (turn && s) { s.yaw += (e.clientX - turn[0]) * 0.008; s.pitch = Math.max(0.05, Math.min(1.5, s.pitch + (e.clientY - turn[1]) * 0.006)); turn = [e.clientX, e.clientY]; }
  else if (s) { s.node = s.pick(px, py); hover = s.node ? {node: true} : null; }
  else if (map.kind === 'calibration') { const q = map.panels.map(p => [Math.hypot(p.x - px, p.y - py), p]).sort((a, b) => a[0] - b[0])[0]; hover = q && q[0] < 24 ? {quote: q[1]} : null; }
  else if (map.ix) { const b = map.box; hover = px >= b.x && px <= b.x + b.w && py >= b.y && (map.kind === 'payoff' || py <= b.y + b.h) ? {x: map.ix(px), y: map.iy(py), px, py} : null; }
  draw(); card();
};
scope.onpointerleave = () => { if (!turn) { hover = null; draw(); card(); } };
scope.onkeydown = e => {
  const d = {ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1]}[e.key]; if (!d || !map) return; e.preventDefault(); const s = turning();
  if (s) {
    const data = meshOf() ? R.calibration.data.mesh : R[view].data, nx = (data.ks ?? data.S).length, ny = (data.Ts ?? data.t).length;
    if (e.shiftKey) { s.yaw += d[0] * 0.1; s.pitch = Math.max(0.05, Math.min(1.5, s.pitch + d[1] * 0.08)); } else { const n = s.node ?? [nx >> 1, ny >> 1]; s.node = s.node ? [Math.max(0, Math.min(nx - 1, n[0] + d[0])), Math.max(0, Math.min(ny - 1, n[1] + d[1]))] : n; hover = {node: true}; }
  } else if (map.kind === 'calibration') { const p = map.panels, i = p.findIndex(q => q.r === hover?.quote?.r); hover = {quote: p[(i + d[0] + d[1] + p.length) % p.length]}; }
  else if (map.ix) { const b = map.box, px = Math.max(b.x, Math.min(b.x + b.w, (hover?.px ?? b.x + b.w / 2) + d[0] * b.w / 50)), py = Math.max(b.y, Math.min(b.y + b.h, (hover?.py ?? b.y + b.h / 2) - d[1] * b.h / 40)); hover = {x: map.ix(px), y: map.iy(py), px, py}; }
  draw(); card(); say($('card').textContent.replace(/\s+/g, ' '));
};
new ResizeObserver(() => { draw(); pins(); card(); }).observe(stage);

function open() { const given = fromFragment(location.hash); if (given !== null) { deckBox.value = given; $('preset').value = ''; } else { deckBox.value = PRESETS[0][2]; $('preset').value = PRESETS[0][0]; } let kind = null; try { kind = parse(deckBox.value).calibrate; } catch { /* the worker names what is wrong */ } if (kind) view = 'calibration'; run(); }
addEventListener('hashchange', open); open();
