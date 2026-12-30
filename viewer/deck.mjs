// Decks: the text that describes a model and its legs. The text is the only state; edits change one token of it.

export class Refused extends Error {}

const EQ = {S0: 100, r: 0, q: 0};
export const MODELS = {
  gbm: {...EQ, sigma: null}, cev: {...EQ, sigma: null, beta: null},
  heston: {...EQ, v0: null, kappa: null, theta: null, xi: null, rho: null},
  sabr: {...EQ, alpha: null, beta: null, rho: null, nu: null},
  merton: {...EQ, sigma: null, lambda: null, muJ: null, sigmaJ: null},
  kou: {...EQ, sigma: null, lambda: null, p: null, eta1: null, eta2: null},
  vasicek: {r0: null, kappa: null, theta: null, sigma: null}, cir: {r0: null, kappa: null, theta: null, sigma: null},
  hullwhite: {r0: null, kappa: null, sigma: null}, basket: {r: 0},
};
export const RATES = new Set(['vasicek', 'cir', 'hullwhite']);
const POSITIVE = new Set(['S0', 'sigma', 'v0', 'kappa', 'theta', 'xi', 'alpha', 'nu', 'eta2', 'T', 'K', 'B', 'obs', 'dates', 'tau', 'sigmaJ', 'lo', 'hi', 'trigger', 'protect', 'notional']);
export const VANILLA = new Set(['call', 'put', 'digital-call', 'digital-put', 'forward']);
const EQUITY = new Set([...VANILLA, 'asian-call', 'asian-put', 'lookback-call', 'lookback-put']);
const RATE = new Set(['zcb', 'bond-call', 'bond-put']);
const NOTES = {'range-accrual': ['lo', 'hi', 'coupon', 'obs', 'dates'], autocall: ['K', 'trigger', 'protect', 'coupon', 'dates']};    // and what each needs
const RAINBOW = new Set(['basket-call', 'basket-put', 'bestof-call', 'bestof-put', 'worstof-call', 'worstof-put']);
const BASKET = new Set([...RAINBOW, 'exchange', ...Object.keys(NOTES)]);
const NOTE_KEYS = ['lo', 'hi', 'trigger', 'protect', 'coupon', 'notional'], MOST_ASSETS = 8, MOST_DATES = 64;    // of a leg that multiasset.mjs prices
const LEG_KEYS = new Set(['K', 'T', 'B', 'barrier', 'rebate', 'ex', 'dates', 'obs', 'avg', 'tau', ...NOTE_KEYS]);
export const DEFAULTS = {mc: {paths: 65536, steps: 64, seed: 1}, pde: {nx: 800, nt: 400}, hedge: {n: [12, 52, 252], cost: 0, paths: 4096}};

export function number(text, where) {
  const v = text.trim() === '' ? NaN : Number(text);
  if (!Number.isFinite(v)) throw new Refused(`${where}: '${text}' is not a number`);
  return v;
}
const no = m => { throw new Refused(m); };

function fields(kv, known, at) {
  const out = {...known};
  for (const [key, v] of Object.entries(kv)) { if (!(key in known)) no(`${at}: unknown parameter '${key}'`); out[key] = number(v, `${at} ${key}`); }
  for (const [key, v] of Object.entries(out)) {
    if (v === null) no(`${at}: needs ${key}`);
    if (POSITIVE.has(key) && v <= 0) no(`${at}: ${key} must be positive, not ${v}`);
    if (key === 'rho' && Math.abs(v) >= 1) no(`${at}: rho must be inside (-1, 1), not ${v}`);
  }
  return out;
}

// Words of the text with where they are, comments left out.
function* lines(text) {
  let start = 0, ln = 0;
  for (const raw of text.split('\n')) {
    ln++;
    const body = raw.split(';')[0], words = [...body.matchAll(/\S+/g)].map(m => ({w: m[0], at: start + m.index}));
    if (words.length && !'*#'.includes(words[0].w[0])) yield {ln, words};
    start += raw.length + 1;
  }
}

export function parse(text) {
  const deck = {model: null, assets: [], corr: null, legs: [], quotes: [], calibrate: null, notices: [], ...structuredClone(DEFAULTS), asked: [], spans: {}}, pairs = [];
  for (const {ln, words} of lines(text)) {
    const head = words[0].w, args = words.slice(1), at = `line ${ln}: ${head}`, kv = Object.create(null), plain = [], spans = {};
    for (const {w, at: p} of args) {
      const e = w.indexOf('=');
      if (e < 0) plain.push(w); else { const key = w.slice(0, e); kv[key] = w.slice(e + 1); spans[key] = [p + e + 1, p + w.length]; }
    }
    if (head === '.end') break;
    if (head === '.model') {
      const kind = plain[0] ?? '';
      if (!Object.hasOwn(MODELS, kind)) no(`${at}: unknown model '${kind}' (known: ${Object.keys(MODELS).join(', ')})`);
      deck.model = {kind, ...fields(kv, MODELS[kind], `${at} ${kind}`)}; deck.spans['.model'] = spans;
    } else if (head === '.asset') {
      if (!plain.length) no(`${at}: needs a name`);
      deck.assets.push({name: plain[0], ...fields(kv, {S0: null, q: 0, sigma: null, w: 1}, `${at} ${plain[0]}`)});
    } else if (head === '.corr') {
      if (plain.length !== 3) no(`${at}: needs two assets and a correlation`);
      pairs.push([plain[0], plain[1], number(plain[2], at)]);
    } else if (head === '.quote') {
      if (plain.length !== 3 && plain.length !== 4) no(`${at}: needs T K iv [weight]`);
      const [T, K, iv, w = 1] = plain.map(p => number(p, at));
      if (Math.min(T, K, iv) <= 0) no(`${at}: T, K and iv must be positive`);
      deck.quotes.push([T, K, iv, w]);
    } else if (head === '.calibrate') {
      if (!['heston', 'sabr', 'svi'].includes(plain[0])) no(`${at}: calibrates heston, sabr or svi`);
      deck.calibrate = {kind: plain[0], beta: number(kv.beta ?? '0.5', at)};
    } else if (head[0] === '.' && Object.hasOwn(DEFAULTS, head.slice(1))) {
      const o = deck[head.slice(1)];
      for (const [key, v] of Object.entries(kv)) {
        if (!Object.hasOwn(o, key)) no(`${at}: unknown option '${key}'`);
        o[key] = key === 'n' ? v.split(',').map(x => Math.trunc(number(x, at))) : number(v, at);
        if (key !== 'cost' && Math.min(...[o[key]].flat()) < 1) no(`${at}: ${key} must be positive`);
      }
      deck.asked.push(head.slice(1));
    } else if (head[0] === '.') no(`line ${ln}: unknown card '${head}'`);
    else { deck.legs.push(legOf(head, plain, kv, at)); deck.spans[head] = spans; }
  }
  check(deck, pairs);
  return deck;
}

function legOf(name, plain, kv, at) {
  if (plain.length !== 2) no(`${at}: a leg is NAME QUANTITY KIND key=value ...`);
  const g = {name, qty: number(plain[0], at), kind: plain[1]};
  if (!EQUITY.has(g.kind) && !RATE.has(g.kind) && !BASKET.has(g.kind)) no(`${at}: unsupported payoff '${g.kind}'`);
  for (const [key, v] of Object.entries(kv)) {
    if (!LEG_KEYS.has(key)) no(`${at}: unknown parameter '${key}'`);
    g[key] = ['barrier', 'ex', 'avg'].includes(key) ? v : number(v, `${at} ${key}`);
    if (POSITIVE.has(key) && g[key] <= 0) no(`${at}: ${key} must be positive, not ${v}`);
  }
  if (!('T' in g)) no(`${at}: needs T`);
  if (!['zcb', 'exchange', 'lookback-call', 'lookback-put', 'range-accrual'].includes(g.kind) && !('K' in g)) no(`${at}: needs K`);
  if (g.kind.startsWith('asian')) { g.obs ??= 12; g.avg ??= 'arith'; if (!['arith', 'geom'].includes(g.avg)) no(`${at}: avg is arith or geom`); }
  if (RAINBOW.has(g.kind) || g.kind in NOTES || NOTE_KEYS.some(key => key in g)) several(g, at);
  if (g.kind.startsWith('bond') && !('tau' in g)) no(`${at}: needs tau, the bond's life after T`);
  if ('barrier' in g) {
    if (!['up-out', 'up-in', 'down-out', 'down-in'].includes(g.barrier)) no(`${at}: barrier is up-out, up-in, down-out or down-in`);
    if (!('B' in g)) no(`${at}: needs the barrier level B`);
    if (g.kind !== 'call' && g.kind !== 'put') no(`${at}: barriers go on call and put`);
    if ((g.rebate ?? 0) < 0) no(`${at}: rebate must not be negative`);
  } else if ('B' in g || 'rebate' in g) no(`${at}: B and rebate need barrier=`);
  g.ex ??= 'european';
  if (!['european', 'american', 'bermudan'].includes(g.ex)) no(`${at}: ex is european, american or bermudan`);
  if (g.ex !== 'european' && g.kind !== 'call' && g.kind !== 'put' && !RAINBOW.has(g.kind) && !(g.kind in NOTES)) no(`${at}: early exercise goes on call and put`);
  if (g.ex !== 'european' && (g.barrier ?? '').endsWith('in')) no(`${at}: early exercise of a knock-in is unsupported`);
  if (g.ex === 'bermudan') g.dates ??= 12;
  return g;
}

// What the legs on several assets need, beyond K and T.
function several(g, at) {
  const needs = Object.hasOwn(NOTES, g.kind) ? NOTES[g.kind] : [], note = needs.length > 0;
  for (const key of NOTE_KEYS) if (key in g && !needs.includes(key) && !(key === 'notional' && note)) no(`${at}: ${key} is unsupported on ${g.kind}`);
  if (g.ex === 'american') no(`${at}: ex=american is unsupported on several assets; use ex=bermudan dates=N`);
  if ('avg' in g && (!g.kind.startsWith('basket') || !['arith', 'geom'].includes(g.avg))) no(`${at}: avg is arith or geom, on basket-call and basket-put`);
  for (const key of needs) if (!(key in g)) no(`${at}: needs ${key}`);
  for (const key of ['obs', 'dates']) if (key in g && (!Number.isInteger(g[key]) || g[key] > MOST_DATES)) no(`${at}: ${key} must be a whole number, up to ${MOST_DATES}`);
  if (note) { g.notional ??= 100; if (g.coupon < 0) no(`${at}: coupon must not be negative`); }
  if (g.kind === 'range-accrual' && g.lo >= g.hi) no(`${at}: lo must be below hi`);
  if (g.kind === 'range-accrual' && g.obs % g.dates) no(`${at}: obs must be a multiple of dates`);
  if (g.kind === 'autocall' && g.protect > g.trigger) no(`${at}: protect must not be above trigger`);
}

function check(deck, pairs) {
  const {model: m, legs} = deck;
  if (!m) no('the deck has no .model card');
  const kind = m.kind;
  if (new Set(legs.map(g => g.name)).size < legs.length) no('two legs have the same name');
  if (deck.calibrate && !deck.quotes.length) no('.calibrate needs .quote cards');
  if (deck.calibrate && (RATES.has(kind) || kind === 'basket')) no(`.calibrate needs an equity model for S0, r and q, not ${kind}`);
  if (!legs.length && !deck.calibrate) no('the deck has no legs');
  const allowed = RATES.has(kind) ? RATE : kind === 'basket' ? BASKET : EQUITY;
  for (const g of legs) {
    if (!allowed.has(g.kind)) no(`${g.name}: ${g.kind} is unsupported under ${kind}`);
    if ('B' in g && (g.barrier[0] === 'u') === (g.B <= m.S0)) no(`${g.name}: B=${g.B} is on the wrong side of S0=${m.S0} for ${g.barrier}`);
  }
  if (deck.mc.paths % 64 || deck.mc.paths > 2 ** 20) no('.mc: paths must be a multiple of 64, up to 1048576');
  if (deck.mc.steps > 2000 || deck.pde.nx > 5000 || deck.pde.nt > 5000 || deck.pde.nx < 20) no('grid too large or too small (.mc steps <= 2000, .pde nx 20..5000, nt <= 5000)');
  if (kind === 'cev' && !(m.beta > 0 && m.beta <= 1.5)) no(`.model cev: beta must be in (0, 1.5], not ${m.beta}`);
  if (kind === 'sabr') {
    if (!(m.beta >= 0 && m.beta <= 1)) no(`.model sabr: beta must be in [0, 1], not ${m.beta}`);
    if (new Set(legs.map(g => g.T)).size > 1) no('.model sabr: every leg must have the same T (each expiry has its own forward and smile)');
    for (const g of legs) {
      if (g.ex !== 'european') no(`${g.name}: early exercise is unsupported under sabr`);
      if (g.rebate) no(`${g.name}: rebates are unsupported under sabr`);
    }
  }
  if (kind === 'merton' || kind === 'kou') for (const g of legs) {
    if (g.rebate) no(`${g.name}: rebates are unsupported under ${kind}`);
  }
  if ((kind === 'merton' || kind === 'kou') && m.lambda < 0) no(`.model ${kind}: lambda must not be negative`);
  if (kind === 'kou' && (m.eta1 <= 1 || m.p < 0 || m.p > 1)) no('.model kou: needs eta1 > 1 and p in [0, 1]');
  if (kind === 'heston' && 2 * m.kappa * m.theta < m.xi ** 2)
    deck.notices.push(`Feller condition violated: 2 kappa theta = ${+(2 * m.kappa * m.theta).toPrecision(4)} < xi^2 = ${+(m.xi ** 2).toPrecision(4)}; the variance touches zero, and is stepped by the quadratic-exponential scheme`);
  if (kind === 'basket') {
    const n = deck.assets.map(a => a.name);
    if (n.length < 2 || new Set(n).size < n.length) no('.model basket: needs two or more .asset cards with different names');
    if (legs.some(g => g.kind === 'exchange') && n.length !== 2) no('exchange: needs exactly two assets');
    for (const g of legs) if (n.length > MOST_ASSETS && (g.ex !== 'european' || g.kind in NOTES || ['bestof-put', 'worstof-put'].includes(g.kind) || g.avg === 'geom')) no(`${g.name}: ${g.ex !== 'european' ? 'early exercise' : g.kind} takes up to ${MOST_ASSETS} assets, not ${n.length}`);
    const c = n.map((_, i) => n.map((_, j) => +(i === j)));
    for (const [a, b, rho] of pairs) {
      const i = n.indexOf(a), j = n.indexOf(b);
      if (i < 0 || j < 0 || i === j) no(`.corr ${a} ${b}: not two different assets of the deck`);
      if (Math.abs(rho) > 1) no(`.corr ${a} ${b}: ${rho} is outside [-1, 1]`);
      c[i][j] = c[j][i] = rho;
    }
    const low = Math.min(...eigenvalues(c));
    if (low < -1e-12) no(`.corr: the correlation matrix is not positive semidefinite (eigenvalue ${+low.toPrecision(4)})`);
    deck.corr = c;
  }
}

function eigenvalues(m) {    // Jacobi rotations
  const a = m.map(r => [...r]), n = a.length;
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      off += a[p][q] ** 2;
      if (Math.abs(a[p][q]) < 1e-300) continue;
      const h = (a[q][q] - a[p][p]) / (2 * a[p][q]), t = (h >= 0 ? 1 : -1) / (Math.abs(h) + Math.sqrt(h * h + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const x = a[k][p], y = a[k][q]; a[k][p] = c * x - s * y; a[k][q] = s * x + c * y; }
      for (let k = 0; k < n; k++) { const x = a[p][k], y = a[q][k]; a[p][k] = c * x - s * y; a[q][k] = s * x + c * y; }
    }
    if (off < 1e-30) break;
  }
  return a.map((r, i) => r[i]);
}

// Replaces one value of one card and nothing else: comments, spacing and every other number stay as written.
export function edit(text, card, key, value) {
  const span = parse(text).spans[card]?.[key];
  return span ? text.slice(0, span[0]) + value + text.slice(span[1]) : text;
}
export const toFragment = text => '#deck=' + btoa(String.fromCharCode(...new TextEncoder().encode(text))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
export function fromFragment(hash) {
  const m = /^#deck=([\w-]+)$/.exec(hash);
  if (!m) return null;
  try { return new TextDecoder('utf-8', {fatal: true}).decode(Uint8Array.from(atob(m[1].replace(/-/g, '+').replace(/_/g, '/')), c => c.charCodeAt(0))); } catch { return null; }
}
