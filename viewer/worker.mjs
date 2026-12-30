// Every number on the page is computed here, off the UI thread. Jobs are {id, text, view, leg, quick}; answers are {id, part, ...}. A job may also be only {view} or {tilt}.
import * as f from './finance.mjs';
import {parse, Refused, RATES} from './deck.mjs';
import {divisions} from './plot.mjs';
import {openGpu, simulateOnGpu} from './gpu.mjs';
import {priceLegOnGpu} from './gpu_multiasset.mjs';
import {deep} from './multiasset.mjs';

const memo = new Map();
let latest = 0, wanted = 'payoff', gpu, tilt = null, drawn = null;    // tilt: the volatility to reweight to, as a share of the model's own; drawn: the last paths
const breathe = () => new Promise(r => setTimeout(r));
const post = (id, part, data) => postMessage({id, part, ...data});

globalThis.onmessage = ({data: job}) => {
  wanted = job.view ?? wanted;
  if (job.tilt !== undefined) { tilt = job.tilt; if (job.text === undefined && drawn?.id === latest) post(latest, 'tilt', lean(drawn)); }
  if (job.text === undefined) return;    // only another tab, or another weighting: do that part next
  latest = job.id; run(job).catch(e => post(job.id, 'error', {message: e.message, stack: e.stack}));
};

async function run({id, text, view, leg, quick}) {
  const t0 = performance.now();
  let deck;
  try { deck = parse(text); } catch (e) { if (!(e instanceof Refused)) throw e; return post(id, 'refused', {message: e.message}); }
  if (quick) return post(id, 'frame', {deck, ...f.frame(deck, memo, divisions), ms: performance.now() - t0});    // one frame of a drag
  const price = f.price(deck, null);
  for (const g of deck.legs) Object.assign(price.legs[g.name], {tele: f.telemetry(deck.model, g, price.legs[g.name].best)});
  post(id, 'price', {deck, price, ms: performance.now() - t0});
  const attempt = (part, make) => { try { post(id, part, {data: make()}); } catch (e) { if (!(e instanceof Refused)) throw e; post(id, part, {refused: e.message}); } };
  const stages = {
    paths: () => cloud(id, deck),
    payoff: () => attempt('book', () => f.book(deck, 121, divisions)),
    smile: () => attempt('smile', () => smile(deck)),
    pde: () => attempt('pde', () => {
      const g = deck.legs.find(x => x.name === leg) ?? deck.legs[0];
      if (!g) throw new Refused('the deck has no legs'); if (RATES.has(deck.model.kind) || deck.model.kind === 'basket') throw new Refused(`no value surface over (t, S) under ${deck.model.kind}`);
      return {leg: g.name, ...f.valueSurface(deck.model, g)};
    }),
    calibration: () => attempt('calibration', () => { if (!deck.calibrate) throw new Refused('nothing to calibrate: add .quote T K iv lines and a .calibrate heston, sabr or svi card'); return {...f.calibrate(deck), F: Object.fromEntries(deck.quotes.map(q => [q[0], deck.model.S0 * Math.exp((deck.model.r - deck.model.q) * q[0])]))}; }),
    hedge: () => attempt('hedge', () => f.hedge(deck)),
  };
  const slow = deck.model.kind === 'basket' && deck.legs.some(deep);
  if (slow) try { gpu ??= await opened(); } catch { /* several() says why */ }
  const left = new Set([...(slow && gpu ? ['mc'] : []), view, 'mc', ...Object.keys(stages)]);    // on WebGPU such legs are priced sooner than their curves are drawn
  while (left.size) {
    await breathe(); if (latest !== id) return;
    const stage = slow && gpu && left.has('mc') ? 'mc' : left.has(wanted) ? wanted : [...left][0]; left.delete(stage);
    if (stage === 'mc') { if (deck.legs.length) { const s = performance.now(), {given, ...how} = await several(id, deck); if (latest !== id) return; const mc = f.monteCarlo(deck, deck.mc.paths, given); post(id, 'mc', {mc, ...how, ms: performance.now() - s}); } } else await stages[stage]();
  }
  post(id, 'done', {ms: performance.now() - t0});
}

// The drawn paths reweighted to another volatility: their columns, their density, and what that does to each leg.
function lean({deck, sim, vol, columns, density}) {
  if (tilt === null) return {tilt: null};
  const {w, ...told} = f.reweighted(deck, sim, tilt * vol), n = sim.t.length - 1;
  const c = columns(w);
  return {tilt, ...told, columns: c, density: density(c[n]), paths: w.length};
}

// The legs on several assets, by WebGPU where it can: {given: {leg: result}, by, why}. monteCarlo prices in float64 whatever is not given.
async function several(id, deck) {
  const {model: m, assets, corr, legs, mc} = deck, given = {}, missed = new Set();
  if (m.kind !== 'basket') return {given};
  const mine = legs.filter(g => assets.length <= f.MOST_ASSETS || deep(g));
  if (!mine.length) return {given};
  try { gpu ??= await opened(); } catch (e) { missed.add(e.message.split('\n')[0]); }
  if (gpu) for (const g of mine) {
    if (latest !== id) break;
    try { given[g.name] = await priceLegOnGpu(gpu, m, assets, corr, g, mc.paths, mc.seed); } catch (e) { missed.add(`${g.name}: ${e.message.split('\n')[0]}`); }
  } else if (!missed.size) missed.add('WebGPU is unavailable here');
  const done = Object.keys(given).length;
  return {given, by: done === mine.length ? `WebGPU ${gpu.label ?? ''}`.trim() : done ? 'WebGPU and float64 CPU' : 'float64 CPU', why: [...missed].join('; ')};
}

async function opened() { const device = await openGpu() ?? undefined; device?.lost.then(() => { if (gpu === device) gpu = undefined; }); return device; }

async function cloud(id, deck) {
  const {model: m, legs, mc} = deck, t0 = performance.now();
  if (!legs.length) return post(id, 'cloud', {refused: 'the deck has no legs, so there is no horizon to simulate to'});
  let sim, by = 'float64 CPU, Sobol + antithetic', summary = null, why = '';
  const equity = !RATES.has(m.kind) && m.kind !== 'basket', grid = f.grid(m, legs, Math.trunc(mc.steps), true);
  try {
    gpu ??= await opened();
    if (gpu) { sim = await simulateOnGpu(gpu, deck, grid); by = `WebGPU ${gpu.label ?? ''}`.trim(); } else why = 'WebGPU is unavailable here';
  } catch (e) { why = `WebGPU failed (${e.message.split('\n')[0]})`; gpu = undefined; }
  sim ??= f.paths(deck, grid);
  if (equity && m.kind !== 'sabr') summary = f.ensemble(deck, sim);
  const ms = performance.now() - t0;
  if (latest !== id) return;
  const {t, S} = sim, n = t.length - 1, N = S[0].length, rows = 160, sorted = S[n].slice().sort(), marks = !equity ? [] : legs.flatMap(g => [g.K, g.B]).filter(Boolean);
  let lo = Math.min(sorted[Math.floor(N * 0.001)], S[0][0], ...marks), hi = Math.max(sorted[Math.floor(N * 0.998)], S[0][0], ...marks); const pad = 0.06 * (hi - lo) || 1; lo -= pad; hi += pad;
  const count = (v, w) => { const h = new Float32Array(rows), up = rows / (hi - lo); for (let p = 0; p < N; p++) { const b = Math.floor((v[p] - lo) * up); if (b >= 0 && b < rows) h[b] += w ? w[p] * N : 1; } return h; };
  const spread = h => h.map(c => c / N / ((hi - lo) / rows)), columns = S.map(v => count(v)), zero = m.kind === 'cev' ? S[n].reduce((c, s) => c + (s < 1e-6 * m.S0), 0) / N : 0;    // paths absorbed at zero are told in words: as a bar they would flatten the rest
  const density = spread(zero ? count(S[n].filter(s => s >= 1e-6 * m.S0)) : columns[n]), few = 48, lines = Array.from({length: few}, (_, i) => Float32Array.from(S, s => s[Math.floor((i + 0.5) * N / few)]));
  let fp = null;
  try {
    const d = f.fokkerPlanck(m, t[n]); fp = {x: Array.from(d.x, d.log ? Math.exp : v => v), p: Array.from(d.p, (p, i) => d.log ? p / Math.exp(d.x[i]) : p), zero: d.zero, mass_error: d.mass_error, lowest: d.lowest, ks: f.ksDistance(S[n], d)};
  } catch (e) { if (!(e instanceof Refused)) throw e; }
  const vol = equity ? f.volSurface(m, [0], [t[n]]).iv[0][0] : NaN;
  drawn = equity ? {id, deck, sim, vol, columns: w => S.map(v => count(v, w)), density: spread} : null;
  post(id, 'cloud', {vol, zero, t, lo, hi, rows, columns, density, lines, fp, by, why, ms, paths: N, summary, unit: RATES.has(m.kind) ? 'r' : m.kind === 'basket' ? 'basket value' : 'S'});
  if (drawn && tilt !== null) post(id, 'tilt', lean(drawn));
}

function smile(deck) {
  const {model: m, legs} = deck;
  if (RATES.has(m.kind) || m.kind === 'basket') throw new Refused(`no volatility surface under ${m.kind}`);
  const T1 = Math.max(0.5, ...legs.map(g => g.T)) * 1.25, w = Math.min(0.6, 1.8 * (m.sigma ?? Math.sqrt(m.v0 ?? 0.04)) * Math.sqrt(T1)), Ts = Array.from({length: 13}, (_, i) => T1 * (0.12 + 0.88 * i / 12)), ks = Array.from({length: 25}, (_, i) => -w + 2 * w * i / 24);
  return {...f.volSurface(m, ks, Ts), S0: m.S0, r: m.r, q: m.q, approx: m.kind === 'sabr' || m.kind === 'cev' ? "Hagan's expansion" : ''};
}
