// The pricing engine in float64 JavaScript: closed forms, Fourier, PDEs, Monte Carlo, hedging and calibration.
// The same engine as src/ofinance.py, on the same random numbers; every law and derivative comes from sel/stochastic.sel.
import * as k from './stochastic.sel.mjs';
import {ninv, ncdf, lgamma} from './special.mjs';
import {SOBOL} from './tables.mjs';
import {Refused, RATES, VANILLA, DEFAULTS} from './deck.mjs';

const {exp, log, sqrt, abs, max, min, PI} = Math;
const zeros = n => new Float64Array(n);
const phiOf = g => g.kind.endsWith('call') ? 1 : -1;
export const NAMES = ['PV', 'Delta', 'Gamma', 'Vega', 'Theta', 'Rho', 'Vanna', 'Volga'];
const greeks = o => { const g = {}; NAMES.forEach((n, i) => { g[n] = o[i]; }); g.Theta = -g.Theta; return g; };

// --- closed forms and Fourier ---

const RR = {    // Reiner and Rubinstein's table, by barrier, call?, K > B?
  'down-in11': [1, 'C E'], 'down-in10': [1, 'A -B D E'], 'up-in11': [-1, 'A E'], 'up-in10': [-1, 'B -C D E'],
  'down-in01': [1, 'B -C D E'], 'down-in00': [1, 'A E'], 'up-in01': [-1, 'A -B D E'], 'up-in00': [-1, 'C E'],
  'down-out11': [1, 'A -C F'], 'down-out10': [1, 'B -D F'], 'up-out11': [-1, 'F'], 'up-out10': [-1, 'A -B C -D F'],
  'down-out01': [1, 'A -B C -D F'], 'down-out00': [1, 'F'], 'up-out01': [-1, 'B -D F'], 'up-out00': [-1, 'A -C F'],
};

export function closed(m, g, assets, corr) {
  const {kind} = m, what = g.kind, {T, K} = g;
  if (g.ex !== 'european') return null;
  if (RATES.has(kind)) return closedRates(m, g);
  if (kind === 'basket') {
    if (what !== 'exchange') return null;
    const [a, b] = assets, o = k.margrabe(a.S0 * a.w, b.S0 * b.w, T, a.q, b.q, a.sigma, b.sigma, corr[0][1]);
    return {PV: o[0], Delta: o[1] * a.w, Delta2: o[2] * b.w, Theta: -o[6]};
  }
  const {S0: S, r, q} = m;
  if (what === 'forward') { const eq = exp(-q * T), er = exp(-r * T); return {PV: S * eq - K * er, Delta: eq, Gamma: 0, Vega: 0, Theta: q * S * eq - r * K * er, Rho: T * K * er, Vanna: 0, Volga: 0}; }
  const phi = phiOf(g);
  if (kind === 'gbm') {
    const s = m.sigma;
    if ('B' in g) {
      const [eta, terms] = RR[g.barrier + +(phi > 0) + +(K > g.B)], c = [0, 0, 0, 0, 0, 0];
      for (const t of terms.split(' ')) c['ABCDEF'.indexOf(t.at(-1))] = t[0] === '-' ? -1 : 1;
      return greeks(k.rr(S, K, T, r, q, s, g.B, g.rebate ?? 0, phi, eta, ...c));
    }
    if (what.startsWith('digital')) return greeks(k.bs_digital(S, K, T, r, q, s, phi));
    if (what.startsWith('asian')) return g.avg === 'geom' ? greeks(k.geo_asian(S, K, T, r, q, s, phi, g.obs)) : null;
    if (what.startsWith('lookback')) return abs(r - q) < 1e-6 ? null : greeks(K ? k.look_fixed(S, K, T, r, q, s, phi) : k.look_float(S, T, r, q, s, phi));
    return greeks(k.bs(S, K, T, r, q, s, phi));
  }
  if ('B' in g || !['call', 'put', 'digital-call', 'digital-put'].includes(what)) return null;
  if (kind === 'sabr') return sabrPrice(m, g);
  return ['heston', 'merton', 'kou'].includes(kind) ? fourier(m, g) : null;
}

function sabrPrice(m, g) {
  const {S0: S, r, q} = m, {K, T} = g, phi = phiOf(g), f = exp((r - q) * T);
  const [iv, , , , vF, vK, vT, vFF] = k.hagan(K, S * f, T, m.alpha, m.beta, m.rho, m.nu);
  const [p, d, gm, ve, dT, rh, va, vo, dK] = k.bs(S, K, T, r, q, iv, phi);
  if (g.kind.startsWith('digital')) return {PV: -phi * (dK + ve * vK), IV: iv};
  const s1 = vF * f, s2 = vFF * f * f;
  return {PV: p, Delta: d + ve * s1, Gamma: gm + 2 * va * s1 + vo * s1 * s1 + ve * s2, Vega: ve, Theta: -(dT + ve * (vT + vF * S * f * (r - q))),
    Rho: rh + ve * vF * S * f * T, Vanna: va + vo * s1, Volga: vo, IV: iv};
}

const [GX, GW] = (() => {    // 16-point Gauss-Legendre by Newton's method
  const n = 16, x = [], w = [];
  for (let i = 0; i < n; i++) {
    let z = Math.cos(PI * (i + 0.75) / (n + 0.5)), d = 1;
    for (let it = 0; it < 50; it++) {
      let a = 1, b = 0;
      for (let j = 0; j < n; j++) [a, b] = [((2 * j + 1) * z * a - j * b) / (j + 1), a];
      d = n * (z * a - b) / (z * z - 1);
      const s = a / d; z -= s;
      if (abs(s) < 1e-16) break;
    }
    x.push(-z); w.push(2 / ((1 - z * z) * d * d));
  }
  return [x, w];
})();

function quadrature(f, logM) {
  let total = null, scale, lo = 0, hi = 1;
  while (hi <= 16777216) {    // short-dated, low-vol Fourier tails die only far past the old 65536 cutoff
    const cells = 1 + Math.trunc((hi - lo) * abs(logM) / 6), half = (hi - lo) / cells / 2;
    let size = null;
    for (let c = 0; c < cells; c++) for (let i = 0; i < 16; i++) {
      const v = f(lo + half * (2 * c + 1 + GX[i])), w = half * GW[i];
      total ??= zeros(v.length); scale ??= zeros(v.length); size ??= zeros(v.length);
      for (let j = 0; j < v.length; j++) { total[j] += w * v[j]; size[j] += w * abs(v[j]); }
    }
    let done = hi > 4;
    for (let j = 0; j < size.length; j++) { scale[j] = max(scale[j], abs(total[j])); if (!(size[j] <= 1e-15 * scale[j] + 1e-18)) done = false; }
    if (done) break;
    lo = hi; hi *= 2;
  }
  return total;
}

const FOURIER = new Set(['heston', 'merton', 'kou']);
const lewisOf = (m, S, K, T) => m.kind === 'heston' ? u => k.heston_lewis(S, K, T, m.r, m.q, m.v0, m.kappa, m.theta, m.xi, m.rho, u)
  : m.kind === 'merton' ? u => k.merton_lewis(S, K, T, m.r, m.q, m.sigma, m.lambda, m.muJ, m.sigmaJ, u)
  : u => k.kou_lewis(S, K, T, m.r, m.q, m.sigma, m.lambda, m.p, m.eta1, m.eta2, u);

function fourier(m, g) {
  const {S0: S, r, q} = m, {K, T} = g, phi = phiOf(g), heston = m.kind === 'heston';
  const o = quadrature(lewisOf(m, S, K, T), log(S / K) + (r - q) * T).map(v => -v), iK = -o[heston ? 12 : 8], eq = exp(-q * T), er = exp(-r * T);
  if (g.kind.startsWith('digital')) return {PV: phi > 0 ? iK : er - iK};
  if (phi > 0) { o[0] += S * eq; o[1] += eq; o[4] -= q * S * eq; } else { o[0] += K * er; o[4] -= r * K * er; o[5] -= T * K * er; }
  const out = {...greeks(o), PITM: (phi > 0 ? iK : er - iK) / er};
  if (heston) { const s = sqrt(m.v0); Object.assign(out, {Vega: 2 * s * o[3], Vanna: 2 * s * o[6], Volga: 4 * m.v0 * o[7] + 2 * o[3], d_v0: o[3], d_kappa: o[8], d_theta: o[9], d_xi: o[10], d_rho: o[11]}); }
  return out;
}

function closedRates(m, g) {
  const {kind, r0, kappa, sigma} = m, {T} = g;
  const zcb = kind === 'hullwhite' ? t => { const p = exp(-r0 * t); return [p, -t * p, t * t * p, 0, -r0 * p]; } : t => (kind === 'vasicek' ? k.vasicek_zcb : k.cir_zcb)(r0, kappa, m.theta, sigma, t);
  const p = zcb(T);
  if (g.kind === 'zcb') return {PV: p[0], Rho: p[1], Gamma: p[2], Vega: p[3], Theta: -p[4]};
  if (kind === 'cir') return null;
  const u = zcb(T + g.tau), o = k.bond_option(p[0], u[0], g.K, kappa, sigma, T, g.tau, phiOf(g));
  return {PV: o[0], Rho: o[1] * p[1] + o[2] * u[1], Vega: o[1] * p[3] + o[2] * u[3] + o[3]};
}

// --- implied volatility ---

export function impliedVol(price, S, K, T, r, q, phi) {
  const F = S * exp((r - q) * T), D = exp(-r * T), lo = D * max(phi * (F - K), 0), hi = D * (phi > 0 ? F : K);
  if (!(lo < price && price < hi)) throw new Refused(`no implied volatility: the price ${price} is outside (${lo}, ${hi})`);
  const side = K >= F ? 1 : -1, target = side !== phi ? price - D * phi * (F - K) : price;
  let s = max(sqrt(2 * abs(log(F / K)) / T), 2.5 * target / (D * sqrt(F * K * T))), a = 1e-6, b = 1e3;
  for (let i = 0; i < 80; i++) {
    const [p, ve, vo] = k.bs_pv(S, K, T, r, q, s, side);
    if (p > target) b = s; else a = s;
    let next = -1;
    if (p > 0 && ve > 0) { const f1 = ve / p, step = log(p / target) / f1; next = s - step / max(0.5, 1 - 0.5 * step * (vo / ve - f1)); }
    if (abs(next - s) < 1e-14 * s) return next;
    if (!(a < next && next < b)) next = sqrt(a * b);
    s = next;
  }
  return s;
}

// --- finite differences, one space dimension ---

const cw = [];    // scratch for the tridiagonal solves
function tri(l, d, u, b, x = zeros(b.length)) {
  const n = b.length, c = (cw[0]?.length >= n ? cw : [zeros(n)])[0]; cw[0] = c;
  let w = d[0]; x[0] = b[0] / w;
  for (let i = 1; i < n; i++) { c[i - 1] = u[i - 1] / w; w = d[i] - l[i] * c[i - 1]; x[i] = (b[i] - l[i] * x[i - 1]) / w; }
  for (let i = n - 2; i >= 0; i--) x[i] -= c[i] * x[i + 1];
  return x;
}
const JUMPS = new Set(['merton', 'kou']), LINE = new Set(['gbm', 'cev', ...JUMPS]);    // LINE: models with a one-dimensional PDE
const coefs = (m, x) => m.kind === 'cev' ? k.logx_cev(exp(x), m.r, m.q, m.sigma, m.beta, m.S0) : k.logx_gbm(exp(x), m.r, m.q, m.sigma);

// sum over j of w[j] v[i + j], for i below n, on two arrays of real numbers at once: the real and the imaginary part of one
// transform. v has n + w.length - 1 entries; what wraps around lands outside the n that are kept.
function correlator(w, n) {
  let size = 1; while (size < n + w.length - 1) size *= 2;
  const cos = Float64Array.from({length: size / 2}, (_, i) => Math.cos(2 * Math.PI * i / size)), sin = Float64Array.from({length: size / 2}, (_, i) => Math.sin(2 * Math.PI * i / size));
  const down = (a, b) => {    // decimation in frequency, which leaves the bits reversed
    for (let len = size / 2, stride = 1; len; len >>= 1, stride *= 2) for (let s = 0; s < size; s += 2 * len) for (let i = s, t = 0; i < s + len; i++, t += stride) {
      const j = i + len, x = a[i] - a[j], y = b[i] - b[j]; a[i] += a[j]; b[i] += b[j]; a[j] = x * cos[t] + y * sin[t]; b[j] = y * cos[t] - x * sin[t];
    }
  };
  const back = (a, b) => {    // the inverse, from bits reversed to natural order
    for (let len = 1, stride = size / 2; len < size; len *= 2, stride >>= 1) for (let s = 0; s < size; s += 2 * len) for (let i = s, t = 0; i < s + len; i++, t += stride) {
      const j = i + len, x = a[j] * cos[t] - b[j] * sin[t], y = b[j] * cos[t] + a[j] * sin[t]; a[j] = a[i] - x; b[j] = b[i] - y; a[i] += x; b[i] += y;
    }
  };
  const p = zeros(size), q = zeros(size), a = zeros(size), b = zeros(size), last = w.length - 1;
  for (let j = 0; j <= last; j++) p[j] = w[last - j] / size;
  down(p, q);
  return (u, v) => {
    a.fill(0); b.fill(0); a.set(u); if (v) b.set(v);
    down(a, b); for (let i = 0; i < size; i++) { const x = a[i] * p[i] - b[i] * q[i]; b[i] = a[i] * q[i] + b[i] * p[i]; a[i] = x; } back(a, b);
    return [a.subarray(last, last + n), b.subarray(last, last + n)];
  };
}

// The law of one log jump on a grid of step h: weights from -n to n steps, exact for a value linear between the nodes, and for
// the jumps past either end their probability and their mean of e^J.
function jumpLaw(m, h, most) {
  const merton = m.kind === 'merton', sj = merton ? max(m.sigmaJ, 1e-9) : 0, reach = merton ? abs(m.muJ) + 8 * sj : 27 / min(m.eta1, m.eta2), n = min(Math.ceil(reach / h) + 1, most);
  const under = y => (merton ? k.merton_under(y, m.muJ, sj) : k.kou_under(y, m.p, m.eta1, m.eta2))[0], beyond = (y, side) => (merton ? k.merton_beyond(y, m.muJ, sj, side) : k.kou_beyond(y, m.eta1, m.eta2, side))[0];
  const u = Float64Array.from({length: 2 * n + 3}, (_, i) => under(h * (i - n - 1))), cdf = Float64Array.from({length: 2 * n + 2}, (_, i) => (u[i + 1] - u[i]) / h);    // averaged over each step
  const above = max(1 - cdf[2 * n + 1], 0), below = max(cdf[0], 0), y = (n + 0.5) * h;
  const mean = (prob, side) => prob > 1e-10 ? beyond(side * y, side) : exp(side * y);    // a probability this small is mostly rounding, and so would be a mean divided by it
  return {far: n, law: Float64Array.from({length: 2 * n + 1}, (_, i) => cdf[i + 1] - cdf[i]), above: [above, mean(above, 1)], below: [below, mean(below, -1)]};
}

function meanPayoff(g, x, h) {
  const phi = phiOf(g), lk = log(g.K), lo = x - h / 2, hi = x + h / 2;
  if (g.kind === 'forward') return exp(x) - g.K;
  const a = phi > 0 ? max(lo, lk) : min(lo, lk), b = phi > 0 ? max(hi, lk) : min(hi, lk);
  return g.kind.startsWith('digital') ? (b - a) / h : phi * ((exp(b) - exp(a)) / (2 * Math.sinh(h / 2) / h) - g.K * (b - a)) / h;    // e^x averaged over a cell, over e^x at its middle: divided out, so that a forward starts exact
}

// The value or a derivative at x0 of the cubic through the four nodes around it.
export function at(x, v, x0, h, d) {
  const i = min(max(Math.trunc((x0 - x[0]) / h + 1e-9) - 1, 0), x.length - 4), s = (x0 - x[i]) / h, j = i + Math.round(s);
  if (d === 2 && i >= 1 && abs(s - Math.round(s)) < 1e-6 && j < x.length - 1) return (v[j + 1] - 2 * v[j] + v[j - 1]) / (h * h);
  const [a, b, c, e] = [v[i], v[i + 1], v[i + 2], v[i + 3]], c1 = (-11 * a + 18 * b - 9 * c + 2 * e) / 6, c2 = (2 * a - 5 * b + 4 * c - e) / 2, c3 = (-a + 3 * b - 3 * c + e) / 6;
  return d === 0 ? a + s * (c1 + s * (c2 + s * c3)) : d === 1 ? (c1 + s * (2 * c2 + 3 * s * c3)) / h : (2 * c2 + 6 * s * c3) / (h * h);
}

// V, dV/dS and d2V/dS2 at log S = x0, from the cubic in S through the four nodes around it: exact for a value linear in S.
// `node`: where x0 is among the nodes, if they are not h apart all the way.
function inLevel(x, v, x0, h, node = (x0 - x[0]) / h) {
  const i = min(max(Math.trunc(node + 1e-9) - 1, 0), x.length - 4), s = (x0 - x[i]) / h, j = i + Math.round(s), S = exp(x0);
  if (abs(s - Math.round(s)) < 1e-6 && j > 0 && j < x.length - 1 && abs(x[j + 1] - x[j - 1] - 2 * h) < 1e-9) {    // on a node: the scheme's own differences
    const g = exp(h), up = v[j + 1] - v[j], dn = v[j] - v[j - 1], hu = S * (g - 1), hd = S * (1 - 1 / g);
    return [v[j], (up * hd / hu + dn * hu / hd) / (hu + hd), 2 * (up / hu - dn / hd) / (hu + hd)];
  }
  const a = [0, 1, 2, 3].map(e => exp(x[i + e] - x0) - 1), c = [v[i], v[i + 1], v[i + 2], v[i + 3]];    // Newton's divided differences
  for (let e = 1; e < 4; e++) for (let b = 3; b >= e; b--) c[b] = (c[b] - c[b - 1]) / (a[b] - a[b - e]);
  const [p, q, w] = a;
  return [c[0] - p * (c[1] - q * (c[2] - w * c[3])), (c[1] - (p + q) * c[2] + (p * q + p * w + q * w) * c[3]) / S, 2 * (c[2] - (p + q + w) * c[3]) / (S * S)];
}

// A knock-in is the vanilla less the knock-out; past the barrier it has become the vanilla.
function less(van, out, names) {
  const minus = (a, b) => Object.fromEntries(names.map(n => [n, a[n] - b[n]])), o = minus(van, out);
  if (van.read && out.read) { o.read = s => minus(van.read(s), out.read(s)); o.plain = van.read; }
  return o;
}

// Whether S can get to zero and be absorbed there. Above beta = 0.99 it is out of reach, and Milstein's step does.
const reachesZero = m => m.kind === 'cev' && m.beta < 0.99;
// log S/S0 so low that CEV gets back up from it within T once in a thousand times: the lower edge of the grids in log S.
const nearZero = (m, T) => { const nu = 0.5 / (1 - m.beta); return min(0, lgamma(nu + 1) + nu * log(m.sigma ** 2 * T / (2 * nu * nu))) - log(1e3); };
// log S/S0 after `wide` standard moves up from x = log S/S0, in the coordinate where CEV's noise does not depend on S.
const upper = (m, x, wide) => { const c = 1 - m.beta; return log(exp(c * x) + c * wide) / c; };
// The rates down and up a grid of log S, for differences taken in S itself. They are exact for a value linear in S, so the grid
// keeps the forward.
const inS = (h, below = h) => [Math.expm1(h), -Math.expm1(-below)];    // steps of h up and `below` down in log S, as steps in S over S
function levelDifferences(mu, a, h, [above, under] = inS(h)) {
  const two = 2 * a / (above + under), one = (mu + a) / (above + under);
  return [two / under - one, two / above + one];
}

// The rate at which one step of the theta scheme shrinks by exactly e^(-rate dt), and its slope in rate.
const fitted = (rate, dt, th) => { const e = exp(-rate * dt), w = th * e + 1 - th; return [(1 - e) / (w * dt), e / (w * w)]; };

const STIFF = 1e4;    // next to zero V is linear in S whatever the variance, and the true one would drown it in rounding: above this over T it is cut
// Crank-Nicolson in log S. A value linear in S is solved exactly, so puts and calls keep their parity. Under CEV, which has no
// formula for them, Vanna and Volga are derivatives of the scheme too. Volga is for European exercise only: an exercise boundary
// moves with sigma.
export function pde1d(m, leg, nx = 800, nt = 400, surface = false) {
  if (leg.barrier?.endsWith('in')) {
    const plain = {...leg}; delete plain.B; delete plain.barrier; delete plain.rebate;
    const out = pde1d(m, {...leg, barrier: leg.barrier.replace('in', 'out'), rebate: 0, less: leg.rebate ?? 0}, nx, nt, surface), van = pde1d(m, plain, nx, nt, surface);
    return less(van, out, ['PV', 'Delta', 'Gamma', 'Vega', 'Rho', 'Theta', ...(m.kind === 'cev' ? ['Vanna', 'Volga'] : [])]);
  }
  const {r, q, S0} = m, {T, K} = leg, x0 = log(S0), phi = phiOf(leg); let n = nx;
  let wide = 6.5 * m.sigma * sqrt(T) + abs(m.r - m.q) * T;
  const jumpy = JUMPS.has(m.kind);
  if (m.kind === 'cev') wide *= 1.6; else if (jumpy) wide *= guide(m, T)() / m.sigma;
  let nUse = n;
  if (jumpy) {    // heavy jump tails, especially Kou with eta1 near 1, land far outside a grid sized for diffusion alone
    const reach = m.kind === 'merton' ? abs(m.muJ) + 8 * max(m.sigmaJ, 1e-9) : 27 / min(m.eta1, m.eta2);
    if (reach > 2 * wide) { const wider = min(max(wide, reach), 6); nUse = min(5000, max(n, Math.round(n * wider / wide))); wide = wider; }
  }
  n = nUse;
  let lo = min(x0, log(K)) - wide, hi = max(x0, log(K)) + wide;
  const zero = reachesZero(m);    // zero is absorbing: the price is linear in S well before it, and the upper tail is thinner than a lognormal one. Any nearer to zero than this, and the price is up to 1e-2 out
  if (zero) { lo = max(lo, min(x0 + nearZero(m, T), log(K / 1e3))) - log(100); hi = min(hi, x0 + upper(m, max(x0, log(K)) - x0, wide)); }
  const upB = leg.barrier?.[0] === 'u', dnB = leg.barrier?.[0] === 'd', rebate = leg.rebate ?? 0;
  if (upB) hi = log(leg.B); if (dnB) lo = log(leg.B);
  const h = (hi - lo) / n, g = exp(h);
  if (!upB && !dnB) lo += x0 - (lo + Math.round((x0 - lo) / h) * h);
  const x = Float64Array.from({length: n + 1}, (_, i) => lo + h * i), S = x.map(exp), N = n - 1;
  let jumped = null, comp = 0;
  if (jumpy) {
    const {far, law, above, below} = jumpLaw(m, h, n), W = [zeros(N + 2 * far), zeros(N + 2 * far)], sums = correlator(law, N), grow = Float64Array.from({length: far + 1}, (_, i) => exp(i * h)), {lambda} = m;
    comp = above[0] * above[1] + below[0] * below[1] - 1; for (let i = -far; i <= far; i++) comp += law[i + far] * exp(i * h);    // of the weights themselves, so that the grid prices a forward exactly
    comp *= lambda;
    jumped = (vs, end) => {    // lambda (E[V(x + J)] - V), for one or two V at once, continued past the ends as below. The compensator sits in the drift.
      const ends = vs.map((v, e) => {
        const cu = (v[N - 1] - v[N - 2]) / (1 - 1 / g), cd = (v[1] - v[0]) / (g - 1), up = s => upB ? end : v[N - 1] + cu * (s - 1), dn = s => dnB ? end : v[0] + cd * (s - 1), to = W[e];
        to.set(v, far); for (let i = 1; i <= far; i++) { to[far - i] = dn(1 / grow[i]); to[far + N - 1 + i] = up(grow[i]); }
        return [up, dn];
      }), near = sums(W[0], vs[1] && W[1]);
      return vs.map((v, e) => { const [up, dn] = ends[e]; return Float64Array.from({length: N}, (_, i) => lambda * (near[e][i] + above[0] * up(S[i + 1] * above[1] / S[N]) + below[0] * dn(S[i + 1] * below[1] / S[1]) - v[i])); });
    };
  }
  const law = Array.from({length: N}, (_, i) => { const o = coefs(m, x[i + 1]), most = STIFF / T; return o[3] > most ? [o[0] + o[3] - most, 0, o[2], most, 0] : o; }), byStep = new Map(), cev = m.kind === 'cev';
  const bend = cev && leg.ex === 'european' ? law.map((o, i) => o[3] === STIFF / T ? [0, 0] : k.logx_cev_ss(S[i + 1], r, q, m.sigma, m.beta, S0)) : null, tangents = bend ? 3 : 2;
  const operators = (dt, th) => {    // the operator with its rates fitted to this step, and its derivatives in sigma and r, and twice in sigma
    const key = dt + ' ' + th; if (byStep.has(key)) return byStep.get(key);
    const [rs, slope] = fitted(r, dt, th), [qs] = fitted(q, dt, th), ops = Array.from({length: tangents + 1}, () => [zeros(N), zeros(N), zeros(N), zeros(N)]);
    for (let i = 0; i < N; i++) {
      const [mu, mus, mur, a, as] = law[i];
      [[mu - comp + (rs - r) - (qs - q), a, rs], [mus, as, 0], [mur * slope, 0, slope], ...(bend ? [[...bend[i], 0]] : [])].forEach(([mu, a, r], e) => { const [down, up] = levelDifferences(mu, a, h), o = ops[e]; o[0][i] = down; o[1][i] = -down - up - r; o[2][i] = up; });
    }
    for (const [l, d, u, b] of ops) {    // V is linear in S past the ends, or given at a barrier
      if (upB) b[N - 1] = u[N - 1] * rebate; else { d[N - 1] += u[N - 1] * (1 + g); l[N - 1] -= u[N - 1] * g; }
      if (dnB) b[0] = l[0] * rebate; else { d[0] += l[0] * (1 + 1 / g); u[0] -= l[0] / g; }
      l[0] = u[N - 1] = 0;
    }
    byStep.set(key, ops); return ops;
  };
  const addTimes = (out, o, v, w, withB = true) => {
    for (let i = 0; i < N; i++) out[i] += w * (o[1][i] * v[i] + (withB ? o[3][i] : 0) + (i ? o[0][i] * v[i - 1] : 0) + (i < N - 1 ? o[2][i] * v[i + 1] : 0));
  };
  let V = Float64Array.from({length: N}, (_, i) => meanPayoff(leg, x[i + 1], h) - (leg.less ?? 0)), tang = Array.from({length: tangents}, () => zeros(N));
  const intr = Float64Array.from({length: N}, (_, i) => phi * (S[i + 1] - K)), american = leg.ex === 'american';
  const stops = leg.ex !== 'bermudan' ? [T] : Array.from({length: leg.dates}, (_, i) => T * (i + 1) / leg.dates), steps = [];
  let last = 0;
  for (const s of [...new Set([...stops.map(v => T - v).filter(v => v !== 0), T])].sort((a, b) => a - b)) {
    const j = max(4, Math.round(nt * (s - last) / T)), dt = (s - last) / j;
    for (let i = 0; i < 4; i++) steps.push([dt / 2, 1, false]);
    for (let i = 0; i < j - 2; i++) steps.push([dt, 0.5, false]);
    steps.at(-1)[2] = s < T - 1e-12; last = s;
  }
  const keep = [[0, V]], boundary = [], l = zeros(N), d = zeros(N), u = zeros(N), L = zeros(N), Di = zeros(N), U = zeros(N), R = zeros(N), act = new Uint8Array(N);
  let tau = 0, before = null, since = 0;
  for (const [dt, th, exercise] of steps) {
    const old = V, rhs = V.slice(), w = dt * th, [A, ...dA] = operators(dt, th); let push = null;
    if (jumpy) {    // the integral is explicit, at the middle of the step by extrapolation, so each step stays tridiagonal
      const now = [V, ...tang], c = before && th < 1 ? dt / 2 / since : 0, [mid, ...mids] = now.map((v, e) => c ? v.map((a, i) => a + c * (a - before[e][i])) : v); push = [...jumped([mid], rebate), ...jumped(mids, 0)];
      before = exercise ? null : now; since = dt; for (let i = 0; i < N; i++) rhs[i] += dt * push[0][i];
    }
    if (th < 1) addTimes(rhs, A, V, dt * (1 - th));
    for (let i = 0; i < N; i++) { rhs[i] += w * A[3][i]; l[i] = -w * A[0][i]; d[i] = 1 - w * A[1][i]; u[i] = -w * A[2][i]; }
    if (!american) V = tri(l, d, u, rhs);
    else {
      for (let i = 0; i < N; i++) act[i] = +(old[i] <= intr[i]);
      for (let it = 0; it < 60; it++) {    // policy iteration: guess where it is exercised, solve, correct the guess
        for (let i = 0; i < N; i++) if (act[i]) { L[i] = U[i] = 0; Di[i] = 1; R[i] = intr[i]; } else { L[i] = l[i]; U[i] = u[i]; Di[i] = d[i]; R[i] = rhs[i]; }
        V = tri(L, Di, U, R);
        let same = true;
        for (let i = 0; i < N; i++) {
          const res = d[i] * V[i] - rhs[i] + (i ? l[i] * V[i - 1] : 0) + (i < N - 1 ? u[i] * V[i + 1] : 0), a = +(act[i] ? res >= -1e-12 : V[i] < intr[i] - 1e-13);
          if (a !== act[i]) { act[i] = a; same = false; }
        }
        if (same) break;
      }
      for (let i = 0; i < N; i++) V[i] = max(V[i], intr[i]);
    }
    const was = tang; tang = [];
    for (const [j, D] of dA.entries()) {    // dV/dsigma, dV/dr, d2V/dsigma2
      const t = was[j].slice(); if (push) for (let i = 0; i < N; i++) t[i] += dt * push[j + 1][i];
      addTimes(t, D, V, w);
      if (th < 1) { addTimes(t, A, was[j], dt * (1 - th), false); addTimes(t, D, old, dt * (1 - th)); }
      if (j === 2) { addTimes(t, dA[0], tang[0], 2 * w, false); if (th < 1) addTimes(t, dA[0], was[0], 2 * dt * (1 - th), false); }
      if (american) for (let i = 0; i < N; i++) if (act[i]) t[i] = 0;
      tang.push(american ? tri(L, Di, U, t) : tri(l, d, u, t));
    }
    tau += dt;
    if (exercise) for (let i = 0; i < N; i++) if (intr[i] > V[i]) { V[i] = intr[i]; tang[0][i] = tang[1][i] = 0; }
    if (american) { const i = phi < 0 ? act.lastIndexOf(1) : act.indexOf(1); if (i >= 0) boundary.push([T - tau, S[i + 1]]); }
    if (surface) keep.push([tau, V]);
  }
  const full = (v, end) => { const o = zeros(n + 1); o.set(v, 1); o[0] = dnB ? end : v[0] * (1 + 1 / g) - v[1] / g; o[n] = upB ? end : v[N - 1] * (1 + g) - v[N - 2] * g; return o; };
  const W = full(V, rebate), [vs, vr, vss] = tang.map(t => full(t, 0));
  const leap = jumpy ? jumped([V], rebate)[0] : null, inner = x.subarray(1, n);
  const read = s => {
    const y = log(s), [PV, Delta, Gamma] = inLevel(x, W, y, h), a = coefs(m, y)[3];
    const o = {PV, Delta, Gamma, Vega: inLevel(x, vs, y, h)[0], Rho: inLevel(x, vr, y, h)[0], Theta: -(a * s * s * Gamma + (r - q - comp) * s * Delta - r * PV) - (leap ? at(inner, leap, y, h, 0) : 0)};
    if (cev) o.Vanna = inLevel(x, vs, y, h)[1]; if (vss) o.Volga = inLevel(x, vss, y, h)[0];
    if (american && phi * (s - K) >= PV - 1e-10) o.Theta = 0;
    return o;
  };
  const out = {...read(S0)};
  if (surface) Object.assign(out, {x, h, read, t: keep.map(e => T - e[0]), V: keep.map(e => full(e[1], rebate))});
  if (boundary.length) out.boundary = boundary.reverse();
  return out;
}

// --- finite differences, Heston. Arrays are [x index * (nv + 1) + v index]. ---

const HV = 0.5 + sqrt(3) / 6;
// `fitted` for a step of pde2d: the rate at which it shrinks by exactly e^(-rate dt), and its slope in rate.
function fittedSplit(rate, dt, damped) {
  if (damped) return fitted(rate, dt, 1);
  let z = -rate * dt, slope = 1; const e = exp(z), w = HV;
  for (let i = 0; i < 20; i++) {    // Newton on the growth of a Hundsdorfer-Verwer step whose one eigenvalue is z / dt
    const y = (1 + z - w * z) / (1 - w * z), dy = 1 / (1 - w * z) ** 2, grow = (1 + z + z / 2 * (y - 1) - w * z * y) / (1 - w * z);
    slope = (1 + (y - 1) / 2 + z / 2 * dy - w * y - w * z * dy + w * grow) / (1 - w * z);
    const step = (grow - e) / slope; z -= step; if (abs(step) < 1e-16) break;
  }
  return [-z / dt, e / slope];
}

// log E[(S_T / S0)^p] under Heston, infinite where there is no such moment: how fast the tails of log S fall off.
function logMoment({r, q, v0, kappa, theta, xi, rho}, T, p) {
  const b = kappa - rho * xi * p, a = p * p - p, square = b * b - xi * xi * a, d = max(sqrt(abs(square)), 1e-9); let slope, size;
  if (square > 0) {
    const fade = exp(-d * T), den = (1 + b / d + (1 - b / d) * fade) / 2; if (den <= 0) return Infinity;
    slope = (1 - fade) / (2 * d * den); size = d * T / 2 + log(den);
  } else {
    if (d * T / 2 >= Math.atan2(d, -b)) return Infinity;
    const den = Math.cos(d * T / 2) + b / d * Math.sin(d * T / 2); slope = Math.sin(d * T / 2) / (d * den); size = log(den);
  }
  return (r - q) * p * T + a * slope * v0 + kappa * theta / (xi * xi) * (b * T - 2 * size);
}

const MISS = 1e-3, MISS_CHECK = 1e-5;    // of the strike, at most, for what lies past the ends of Heston's grid; the second for `doubt`
// How far below and above S0 and K the grid of log S must go under Heston. At its ends the price is taken to be linear in S, which
// is wrong by at most the strike: so S, or below S0 the share of S itself, may end past them with probability `miss` at most, by
// Chernoff's bound. The correlation makes one tail fat, and no number of standard moves is right for both.
function reach(m, T, miss) {
  const powers = Array.from({length: 80}, (_, i) => 0.05 * 1.15 ** i);
  return [p => 1 - p, p => p].map(e => min(...powers.map(p => (logMoment(m, T, e(p)) - log(miss)) / p)));
}
// [first, last, a, b, c]: the grid is even in y from first to last. log S is y between a and b, which is three standard moves past S0
// and K, or a barrier. Past them the steps grow by a factor e every c or so, to get as far as `reach` with few nodes.
function hestonRange(m, leg, miss) {
  const x0 = log(m.S0), lk = log(leg.K), side = leg.barrier?.[0], c = sqrt(max(m.v0, m.theta) * leg.T) + 0.02;
  const a = side === 'd' ? log(leg.B) : min(x0, lk) - 3 * c, b = side === 'u' ? log(leg.B) : max(x0, lk) + 3 * c;
  const [down, up] = reach(m, leg.T, miss).map(far => c * Math.asinh(max(far / c - 3, 0)));
  return [side === 'd' ? a : a - down, side === 'u' ? b : b + up, a, b, c];
}
// A knock-in is the first of these less the second: the option with no barrier, and the knock-out that pays the rebate less.
function inParts(leg) {
  const {B, barrier, rebate = 0, ...plain} = leg;
  return [plain, {...leg, barrier: barrier.replace('in', 'out'), rebate: 0, less: rebate}];
}

// v0 lies on a node whose number is a multiple of unit. Rho is a formula in Delta where there is one, and else the derivative of
// the scheme itself; that does not settle for an American option, which is solved again at two rates beside r.
export function pde2d(m, leg, nx = 440, nv = 80, nt = 100, unit = 1, rhoToo = true, miss = MISS) {
  if (leg.barrier?.endsWith('in')) {
    const [van, out] = inParts(leg).map(part => pde2d(m, part, nx, nv, nt, unit, rhoToo, miss));
    return less(van, out, ['PV', 'Delta', 'Gamma', 'Vega', 'Theta', ...(rhoToo ? ['Rho'] : [])]);
  }
  const {r, q, S0, v0, kappa, theta, xi, rho} = m, {T, K} = leg, x0 = log(S0), vbar = max(v0, theta), M = nv + 1, N = nx - 1, phi = phiOf(leg);
  const upB = leg.barrier?.[0] === 'u', dnB = leg.barrier?.[0] === 'd', reb = leg.rebate ?? 0;
  let [lo, hi, a, b, wide] = hestonRange(m, leg, miss); const h = (hi - lo) / nx;
  if (!upB && !dnB) lo += x0 - (lo + Math.round((x0 - lo) / h) * h);
  const place = y => y < a ? a - wide * Math.sinh((a - y) / wide) : y > b ? b + wide * Math.sinh((y - b) / wide) : y;
  const index = x => ((x < a ? a - wide * Math.asinh((a - x) / wide) : x > b ? b + wide * Math.asinh((x - b) / wide) : x) - lo) / h;    // which node log S = x is, or between which
  const x = Float64Array.from({length: nx + 1}, (_, i) => place(lo + h * i)), tm = min(T, 1 / kappa), even = i => lo + h * i > a - 1e-9 && lo + h * (i + 1) < b + 1e-9;
  const steps = Float64Array.from({length: nx}, (_, i) => even(i) ? h : x[i + 1] - x[i]), gLo = Math.expm1(steps[1]) / -Math.expm1(-steps[0]), gHi = Math.expm1(steps[nx - 1]) / -Math.expm1(-steps[nx - 2]);    // gLo, gHi: the steps in S on either side of the last inner nodes, one over the other
  const own = [0], row = Int32Array.from({length: N}, (_, i) => even(i) && even(i + 1) ? 0 : own.push(i) * M - M);    // where each inner node's coefficients are: where the steps are even, all share the first
  const vmax = vbar + 9 * xi * sqrt(vbar * tm) + 4 * xi * xi * tm, c = v0 / 2, zm = Math.asinh(vmax / c), z0 = Math.asinh(v0 / c), j0 = max(1, Math.round(z0 / (unit * zm / nv))) * unit;
  const v = Float64Array.from({length: M}, (_, j) => c * Math.sinh(zm * j / nv * z0 / (zm * j0 / nv)));
  const l2 = zeros(M), d2 = zeros(M), u2 = zeros(M), dl = zeros(M), dd = zeros(M), du = zeros(M);
  for (let j = 0; j < M; j++) {
    const [mv, av] = k.var_gen(v[j], kappa, theta, xi), hm = v[j] - v[j - 1], hp = v[j + 1] - v[j];
    if (j === 0) u2[j] = mv / hp; else if (j === nv) l2[j] = -mv / hm; else {
      dl[j] = -hp / (hm * (hm + hp)); dd[j] = (hp - hm) / (hm * hp); du[j] = hm / (hp * (hm + hp));
      l2[j] = 2 * av / (hm * (hm + hp)) + mv * dl[j]; u2[j] = 2 * av / (hp * (hm + hp)) + mv * du[j];
      if (l2[j] < 0 && v[j] > theta) { l2[j] = 2 * av / (hm * (hm + hp)) - mv / hm; u2[j] = 2 * av / (hp * (hm + hp)); }
    }
    d2[j] = -l2[j] - u2[j];    // to the last bit: what is constant in v must stay so
  }
  const law = Array.from(v, a => k.logx_gbm(1, r, q, sqrt(max(a, 1e-14))));
  // Along x, which has all the drift and discounting: every v has its own [below, at, above], fitted to a step of dt. And its slope in r.
  const over = own.map((i, e) => e ? inS(steps[i + 1], steps[i]) : inS(h)), still = {l: zeros(M * own.length), u: zeros(M * own.length)};    // still: before the rates are fitted
  for (let e = 0, p = 0; e < own.length; e++) for (let j = 0; j < M; j++, p++) [still.l[p], still.u[p]] = levelDifferences(law[j][0], law[j][3], h, over[e]);
  const operators = (dt, damped) => {
    const [rs, slope] = fittedSplit(r, dt, damped), [qs] = fittedSplit(q, dt, damped), [op, up] = [0, 1].map(() => ({l: zeros(M * own.length), d: zeros(M * own.length), u: zeros(M * own.length)}));
    const tilt = (rs - r) - (qs - q);
    for (let e = 0, p = 0; e < own.length; e++) for (let j = 0, one = 1 / (over[e][0] + over[e][1]); j < M; j++, p++) {
      const down = still.l[p] - tilt * one, rise = still.u[p] + tilt * one; op.l[p] = down; op.d[p] = -down - rise - rs; op.u[p] = rise;
      up.l[p] = -slope * one; up.d[p] = -slope; up.u[p] = slope * one;
    }
    return [op, up];
  };
  const size = N * M, P = zeros(size + 2 * M);    // V with a row past each end: linear in S there, or `end` at a barrier
  const pad = (V, end) => {
    P.set(V, M);
    for (let j = 0, e = size + M; j < M; j++) { P[j] = dnB ? end : V[j] * (1 + 1 / gLo) - V[M + j] / gLo; P[e + j] = upB ? end : V[size - M + j] * (1 + gHi) - V[size - 2 * M + j] * gHi; }
    return P;
  };
  const mixed = v.map(a => rho * xi * a);
  const split = (V, end, op, [f0, f1, f2]) => {    // the mixed derivative, the x part and the v part of the generator
    pad(V, end);
    for (let i = 0; i < N; i++) for (let j = 0, p = i * M, c = row[i], two = steps[i] + steps[i + 1]; j < M; j++, p++, c++) {
      const at0 = P[p + M], dn = P[p], up = P[p + 2 * M];
      f0[p] = j && j < nv ? mixed[j] * (dl[j] * ((P[p + 2 * M - 1] - P[p - 1]) / two) + dd[j] * ((up - dn) / two) + du[j] * ((P[p + 2 * M + 1] - P[p + 1]) / two)) : 0;
      f1[p] = op.d[c] * at0 + op.l[c] * dn + op.u[c] * up;
      f2[p] = d2[j] * at0 + (j ? l2[j] * P[p + M - 1] : 0) + (j < nv ? u2[j] * P[p + M + 1] : 0);
    }
  };
  const alongX = (V, end, op, out) => { pad(V, end); for (let i = 0; i < N; i++) for (let j = 0, p = i * M, c = row[i]; j < M; j++, p++, c++) out[p] = op.d[c] * P[p + M] + op.l[c] * P[p] + op.u[c] * P[p + 2 * M]; return out; };
  const cp = zeros(size), c2 = zeros(M), wd = zeros(M), e1 = zeros(M);
  const solve1 = (R, w, op, end) => {    // along x, every v at once, in place
    for (let i = 0; i < N; i++) {
      const first = i === 0, last = i === N - 1;
      for (let j = 0, p = i * M, c = row[i]; j < M; j++, p++, c++) {
        let l = -w * op.l[c], d = 1 - w * op.d[c], u = -w * op.u[c], b = R[p];
        if (last) { if (upB) b -= u * end; else { d += u * (1 + gHi); l -= u * gHi; } u = 0; }
        if (first) { if (dnB) b -= l * end; else { d += l * (1 + 1 / gLo); u -= l / gLo; } R[p] = b / d; } else { d -= l * cp[p - M]; R[p] = (b - l * R[p - M]) / d; }
        cp[p] = u / d;
      }
    }
    for (let p = size - M - 1; p >= 0; p--) R[p] -= cp[p] * R[p + M];
    return R;
  };
  const solve2 = (R, w) => {    // along v, in place
    for (let j = 0; j < M; j++) { e1[j] = j ? w * l2[j] : 0; wd[j] = 1 - w * d2[j] + (j ? e1[j] * c2[j - 1] : 0); c2[j] = -w * u2[j] / wd[j]; }
    for (let o = 0; o < size; o += M) {
      let b = R[o] /= wd[0];
      for (let j = 1; j < M; j++) b = R[o + j] = (R[o + j] + e1[j] * b) / wd[j];
      for (let j = nv - 1; j >= 0; j--) b = R[o + j] -= c2[j] * b;
    }
    return R;
  };
  const V = zeros(size);
  for (let i = 0; i < N; i++) V.fill(meanPayoff(leg, x[i + 1], h) - (leg.less ?? 0), i * M, (i + 1) * M);
  const american = leg.ex === 'american', dates = leg.ex === 'bermudan' ? leg.dates : 1, formula = leg.ex === 'european' && !upB && !dnB, slopes = rhoToo && !formula && !american;    // formula: V = e^(-rT) E[phi(S_T)], whose slope in r is T (S Delta - V)
  // steps that grow from expiry, and from every exercise date, on: the kinks there would otherwise cost an order of accuracy
  const n = dates > 1 || leg.ex === 'bermudan' ? unit * max(2, Math.ceil(nt / unit / dates)) : nt, when = Array.from({length: n + 1}, (_, i) => T / dates * (i / n) ** 2), three = () => [zeros(size), zeros(size), zeros(size)];
  const f = three(), e = three(), y0 = zeros(size), R = zeros(size), [f0, f1, f2] = f, [g0, g1, g2] = e, held = american ? zeros(size) : null;    // held: what holding on loses per unit of time where it is exercised
  const dV = zeros(size), [df, de, dy0, dR, U0, U1, U2, U3] = slopes ? [three(), three(), ...Array.from({length: 6}, () => zeros(size))] : [];
  for (let s = 0; s < n * dates; s++) {
    const dt = when[s % n + 1] - when[s % n], w = HV * dt;
    if (s < 2) {
      const [op, up] = operators(dt / 2, true);
      for (let half = 0; half < 2; half++) {
        split(V, reb, op, f); for (let p = 0; p < size; p++) V[p] += dt / 2 * (f0[p] + (held ? held[p] : 0)); solve1(V, dt / 2, op, reb);
        if (slopes) { split(dV, 0, op, df); alongX(V, reb, up, U1); for (let p = 0; p < size; p++) dV[p] += dt / 2 * (df[0][p] + U1[p]); solve2(solve1(dV, dt / 2, op, 0), dt / 2); }
        solve2(V, dt / 2);
      }
    } else {
      const [op, up] = operators(dt, false); split(V, reb, op, f);
      if (slopes) alongX(V, reb, up, U0);
      for (let p = 0; p < size; p++) { y0[p] = V[p] + dt * (f0[p] + f1[p] + f2[p] + (held ? held[p] : 0)); R[p] = y0[p] - w * f1[p]; }
      solve1(R, w, op, reb); if (slopes) alongX(R, reb, up, U1);
      for (let p = 0; p < size; p++) R[p] -= w * f2[p];
      split(solve2(R, w), reb, op, e); if (slopes) alongX(R, reb, up, U2);
      for (let p = 0; p < size; p++) V[p] = y0[p] + dt / 2 * (g0[p] + g1[p] + g2[p] - f0[p] - f1[p] - f2[p]) - w * g1[p];
      solve1(V, w, op, reb);
      if (slopes) {    // the same step, differentiated in r
        alongX(V, reb, up, U3); split(dV, 0, op, df); const [a0, a1, a2] = df, [b0, b1, b2] = de;
        for (let p = 0; p < size; p++) { a1[p] += U0[p]; dy0[p] = dV[p] + dt * (a0[p] + a1[p] + a2[p]); dR[p] = dy0[p] - w * a1[p] + w * U1[p]; }
        solve1(dR, w, op, 0); for (let p = 0; p < size; p++) dR[p] -= w * a2[p];
        split(solve2(dR, w), 0, op, de);
        for (let p = 0; p < size; p++) { b1[p] += U2[p]; dV[p] = dy0[p] + dt / 2 * (b0[p] + b1[p] + b2[p] - a0[p] - a1[p] - a2[p]) - w * b1[p] + w * U3[p]; }
        solve1(dV, w, op, 0); for (let p = 0; p < size; p++) dV[p] -= w * b2[p];
        solve2(dV, w);
      }
      for (let p = 0; p < size; p++) V[p] -= w * g2[p];
      solve2(V, w);
    }
    if (american || (s % n === n - 1 && s + 1 < n * dates)) for (let i = 0, p = 0; i < N; i++) {
      const pay = phi * (exp(x[i + 1]) - K);
      for (let j = 0; j < M; j++, p++) if (american) { const free = V[p] - dt * held[p]; if (free < pay) { held[p] += (pay - V[p]) / dt; V[p] = pay; } else { held[p] = 0; V[p] = free; } } else if (V[p] < pay) { V[p] = pay; dV[p] = 0; }
    }
  }
  const [op] = operators(1, true), across = zeros(N), column = (W, e) => Float64Array.from({length: nx + 1}, (_, i) => W[i * M + j0 + e]);
  split(V, reb, op, f); for (let i = 0; i < N; i++) across[i] = f0[i * M + j0] + f2[i * M + j0];
  const around = [-1, 0, 1].map(e => column(P, e)), inner = x.subarray(1, nx), slope = slopes ? column(pad(dV, 0), 0) : null, inV = around[1].map((a, i) => dl[j0] * around[0][i] + dd[j0] * a + du[j0] * around[2][i]);
  const beside = american && rhoToo ? [1e-3, -1e-3].map(e => pde2d({...m, r: r + e}, leg, nx, nv, nt, unit, false, miss).read) : null;
  const below = v[j0] - v[j0 - 1], above = v[j0 + 1] - v[j0], inVV = around[1].map((a, i) => 2 / (below + above) * ((around[2][i] - a) / above - (a - around[0][i]) / below));
  const read = (s, second = false) => {    // `second`: Vanna and Volga too, in the volatility sqrt(v0) as Vega is
    const y = log(s), node = index(y), [PV, Delta, Gamma] = inLevel(x, around[1], y, h, node), [slopeV, slopeSV] = inLevel(x, inV, y, h, node), o = {PV, Delta, Gamma, Vega: 2 * sqrt(v0) * slopeV};
    if (second) { o.Vanna = 2 * sqrt(v0) * slopeSV; o.Volga = 4 * v0 * inLevel(x, inVV, y, h, node)[0] + 2 * slopeV; }
    if (formula) o.Rho = T * (s * Delta - PV); else if (slope) o.Rho = inLevel(x, slope, y, h, node)[0]; else if (beside) o.Rho = (beside[0](s).PV - beside[1](s).PV) / 2e-3;
    o.Theta = american && phi * (s - K) >= PV - 1e-10 ? 0 : -(inLevel(inner, across, y, h, node - 1)[0] + v0 / 2 * s * s * Gamma + (r - q) * s * Delta - r * PV);
    return o;
  };
  return {...read(S0), read};
}

// Short rates: backwards from 1 at the bond's maturity, through the option's payoff at T, to today, without any bond formula.
// Hull-White is solved in x = r - shift(t). The derivatives in sigma and in a parallel shift of the rate are carried along.
// `upto` widens the grid to a rate that `read` will be asked for.
export function pdeRates(m, leg, nx = 800, nt = 400, upto = 0) {
  const {kind, r0, kappa, sigma} = m, {T} = leg, hw = kind === 'hullwhite', tau = leg.kind === 'zcb' ? 0 : leg.tau, x0 = hw ? 0 : r0, theta = hw ? 0 : m.theta, spread = (1 - exp(-2 * kappa * (T + tau))) / (2 * kappa);
  const top = max(x0, theta, hw ? 0 : upto), sd = sigma * sqrt(spread), cir = kind === 'cir', lo = cir ? 0 : min(x0, theta) - 7 * sd, hi = cir ? top + 8 * sigma * sqrt(top * spread) + 15 * sigma ** 2 * spread : top + 7 * sd;
  const n = nx, h = (hi - lo) / n, N = n + 1, x = Float64Array.from({length: N}, (_, i) => lo + h * i), gen = cir ? k.cir_gen : k.ou_gen, [l, d, u, ls, ds] = [0, 1, 2, 3, 4].map(() => zeros(N));
  for (let i = 0; i < N; i++) { const [mu, a, as] = gen(x[i], kappa, theta, sigma), h2 = h * h; l[i] = a / h2 - mu / (2 * h); d[i] = -2 * a / h2 - x[i]; u[i] = a / h2 + mu / (2 * h); ls[i] = as / h2; ds[i] = -2 * as / h2; }
  const m0 = gen(x[0], kappa, theta, sigma)[0] / h, m1 = gen(x[n], kappa, theta, sigma)[0] / h;    // no curvature at the ends; at r = 0 the CIR equation has none anyway
  l[0] = 0; d[0] = -m0 - x[0]; u[0] = m0; l[n] = -m1; d[n] = m1 - x[n]; u[n] = 0; ls[0] = ds[0] = ls[n] = ds[n] = 0;
  const A = [zeros(N), zeros(N), zeros(N)];
  const back = (V, tang, start, end, steps) => {
    const dt = (start - end) / steps; let t = start;
    for (let j = 0; j < steps + 2; j++) {
      const w = j < 4 ? dt / 2 : dt, th = j < 4 ? 1 : 0.5, [s, sSig] = hw ? k.hw_shift(t - w / 2, r0, kappa, sigma) : [0, 0], e = w * (1 - th), old = V;
      for (let i = 0; i < N; i++) { A[0][i] = -w * th * l[i]; A[1][i] = 1 - w * th * (d[i] - s); A[2][i] = -w * th * u[i]; }
      const forth = v => { const b = zeros(N); for (let i = 0; i < N; i++) b[i] = v[i] + e * ((i ? l[i] * v[i - 1] : 0) + (d[i] - s) * v[i] + (i < n ? u[i] * v[i + 1] : 0)); return b; };
      V = tri(...A, forth(old));
      const half = zeros(N), bs = forth(tang[0]), br = forth(tang[1]); for (let i = 0; i < N; i++) half[i] = w * th * V[i] + e * old[i];
      for (let i = 0; i < N; i++) { bs[i] += (i ? ls[i] * half[i - 1] : 0) + (ds[i] - sSig) * half[i] + (i < n ? ls[i] * half[i + 1] : 0); br[i] -= half[i]; }
      tang = [tri(...A, bs), tri(...A, br)];
      t -= w;
    }
    return [V, tang];
  };
  let V = zeros(N).fill(1), tang = [zeros(N), zeros(N)];
  if (tau) {
    const [B, dB] = back(V, tang, T + tau, T, max(20, Math.trunc(nt / 2))), phi = phiOf(leg), part = zeros(N);
    V = B.map((b, i) => {    // the payoff averaged over each cell, across which B is all but straight
      const slope = max(abs(i ? i < n ? (B[i + 1] - B[i - 1]) / 2 : b - B[i - 1] : B[1] - b) / 2, 1e-300), c = phi * (b - leg.K); part[i] = min(max((c + slope) / (2 * slope), 0), 1);
      return part[i] < 1 ? part[i] ** 2 * slope : c;
    });
    tang = dB.map(g => g.map((v, i) => phi * part[i] * v));
  }
  [V, tang] = back(V, tang, T, 0, nt);
  const read = r => {
    const PV = at(x, V, r, h, 0), Vega = at(x, tang[0], r, h, 0); if (hw) return {PV, Vega, Rho: at(x, tang[1], r, h, 0)};
    const [mu, a] = gen(r, kappa, theta, sigma), Rho = at(x, V, r, h, 1), Gamma = at(x, V, max(r, x[5]), h, 2);    // the one-sided difference at r = 0 is first order, which shows in the curvature of the few nodes beside it
    return {PV, Vega, Rho, Gamma, Theta: -(a * Gamma + mu * Rho - r * PV)};    // r0 is the state itself, and the law does not change with time
  };
  return {...read(x0), read};
}

// solve on a grid and on one twice as coarse: both errors are second order, so 4/3 of the one less 1/3 of the other has neither.
// Anything but a number is the finer grid's.
function twoGrids(solve, ...grid) {
  const half = grid.map(n => Math.ceil(n / 2)), fine = solve(...half.map(n => 2 * n), 2), coarse = solve(...half, 1);
  const both = (a, b) => Object.fromEntries(Object.entries(a).map(([n, v]) => [n, typeof v === 'number' ? (4 * v - b[n]) / 3 : v]));
  return {...both(fine, coarse), read: s => both(fine.read(s), coarse.read(s)), ...(fine.plain && {plain: s => both(fine.plain(s), coarse.plain(s))})};
}

// Finer where the value jumps at the barrier, the option being worth something else there at expiry than the rebate, and the
// correlation makes the variance fall on the way there, so that the jump stays sharp.
function hestonGrid(m, g) {
  const jump = g.barrier && max(phiOf(g) * (g.B - g.K), 0) !== (g.rebate ?? 0);
  return jump && (g.barrier[0] === 'u' ? m.rho < 0 : m.rho > 0) ? [880, 240, 300] : [440, 80, 100];
}

// On two grids. In a knock-in the option with no barrier comes from Fourier's integral, where that gives every Greek.
// `check`: the price alone, from half the grid laid over a wider range, to compare with.
function hestonPde(m, g, check = false) {
  const inside = g.barrier?.endsWith('in') && g.ex === 'european' && (g.kind === 'call' || g.kind === 'put'), [plain, solved] = inside ? inParts(g) : [null, g];
  let grid = hestonGrid(m, g);
  if (check) { const [lo, hi] = hestonRange(m, solved, MISS), [low, high] = hestonRange(m, solved, MISS_CHECK); grid = [Math.ceil(grid[0] / 2 * (high - low) / (hi - lo)), grid[1] / 2, grid[2] / 2]; }
  const out = twoGrids((...a) => pde2d(m, solved, ...a, !check, check ? MISS_CHECK : MISS), ...grid);
  return inside ? less(fourier(m, plain), out, Object.keys(out).filter(n => n !== 'read')) : out;
}

// What to say where the finer grid is not fine enough either, or does not go far enough: a coarser and wider one moves the price.
// In 31 decks solved on a much finer grid, it moved by more than 1.8e-3 in all 10 that were off by more than 1e-3, and in 5 that were not.
function doubt(m, g, pv) {
  if (m.kind !== 'heston' || hestonGrid(m, g)[0] === 440) return null;
  const moved = abs(hestonPde(m, g, true).PV - pv);
  return moved > 1.8e-3 ? `${g.name}: the PDE price may be off by about ${+moved.toPrecision(1)}, more than the usual 0.001: the variance is low and volatile, and the value jumps at the barrier. The limits checked there are 0.003 over one year and 0.01 over three` : null;
}

// `surface`: one grid only, with the whole solution.
export function pde(m, g, o = DEFAULTS.pde, surface = false) {
  if (RATES.has(m.kind)) return pdeRates(m, g, Math.trunc(o.nx), Math.trunc(o.nt));
  if (!VANILLA.has(g.kind)) return null;
  if (LINE.has(m.kind)) return surface ? pde1d(m, g, Math.trunc(o.nx), Math.trunc(o.nt), true) : twoGrids((nx, nt) => pde1d(m, g, nx, nt), Math.trunc(o.nx), Math.trunc(o.nt));
  return m.kind === 'heston' && g.kind !== 'forward' ? surface ? pde2d(m, g, 440, 80, 100) : hestonPde(m, g) : null;
}

// --- the forward equation ---

const bern = y => abs(y) < 1e-8 ? 1 - y / 2 : y / Math.expm1(y);
function changCooper(muHalf, aHalf, a, h, hw) {
  const n = hw.length, lo = zeros(n), di = zeros(n), up = zeros(n);
  for (let i = 0; i < n - 1; i++) {
    const hi = h.length ? h[i] : h, pe = min(500, max(-500, muHalf[i] * hi / max(aHalf[i], 1e-300))), R = a[i] / hi * bern(-pe), L = a[i + 1] / hi * bern(pe);
    di[i] -= R / hw[i]; up[i] += L / hw[i]; di[i + 1] -= L / hw[i + 1]; lo[i + 1] += R / hw[i + 1];
  }
  return [lo, di, up];
}

export function fokkerPlanck(m, T, nx = 400, nt = 0) {
  if (m.kind === 'heston') return fokkerPlanckHeston(m, T);
  let lo, hi, x0, gen;
  const cir = m.kind === 'cir', rate = cir || m.kind === 'vasicek', isLog = m.kind === 'gbm' || m.kind === 'cev';
  if (rate) {
    const s = m.sigma * (cir ? sqrt(max(m.r0, m.theta)) : 1), sd = s * sqrt((1 - exp(-2 * m.kappa * T)) / (2 * m.kappa));
    lo = min(m.r0, m.theta) - 8 * sd; hi = max(m.r0, m.theta) + 8 * sd; x0 = m.r0;
    if (cir) { lo = 0; hi += 4 * sd; }
    gen = y => { const [a, b] = k.var_gen(y, m.kappa, m.theta, m.sigma); return [a, cir ? b : 0.5 * m.sigma ** 2]; };
  } else if (isLog) {
    const sd = m.sigma * sqrt(T); x0 = log(m.S0); lo = x0 - 8 * sd - abs(m.r - m.q) * T; hi = x0 + 8 * sd + abs(m.r - m.q) * T;
    if (m.kind === 'cev') lo -= 6 * sd;
    if (reachesZero(m)) {    // above beta = 1/2 the density piles up at zero, so the grid goes further down
      lo = max(lo, x0 + nearZero(m, T) - log(1e3) * min(1, max(0, 0.5 / (1 - m.beta) - 1))); hi = x0 + upper(m, 0, 8 * sd) + abs(m.r - m.q) * T;
    }
    gen = y => { const o = coefs(m, y); return [o[0], o[3]]; };
  } else throw new Refused(`no forward equation for ${m.kind}`);
  const h = (hi - lo) / nx;
  if (!cir) lo += x0 - (lo + Math.round((x0 - lo) / h) * h);
  const n = cir ? nx : nx + 1, x = Float64Array.from({length: nx + 1}, (_, i) => lo + h * (i + (cir ? 0.5 : 0)));
  const cut = reachesZero(m); let l, d, u;
  if (cut) {    // the transpose of the PDE's own differences; what leaves by the lower edge has reached zero, and stays there
    l = zeros(nx + 1); d = zeros(nx + 1); u = zeros(nx + 1);
    for (let i = 0; i <= nx; i++) { let [down, rise] = levelDifferences(...gen(x[i]), h); if (i === nx) rise = 0; else l[i + 1] = rise; if (i) u[i - 1] = down; d[i] = -down - rise; }
  } else { const mid = Array.from({length: nx}, (_, i) => gen((x[i] + x[i + 1]) / 2)); [l, d, u] = changCooper(mid.map(e => e[0]), mid.map(e => e[1]), Array.from(x, y => gen(y)[1]), h, zeros(nx + 1).fill(h)); }
  let p = zeros(nx + 1), mass = 0, low = 0, zero = 0;
  const i = min(Math.trunc((x0 - x[0]) / h + 1e-9), nx - 1), f = (x0 - x[i]) / h, leak = -(d[0] + l[1]);    // leak: the rate at which the lowest cell empties into zero
  p[i] = (1 - f) / h; p[i + 1] = f / h;
  // Near zero CEV moves so fast that this would take millions of steps: there a cell is solved implicitly as far as p >= 0 needs.
  nt = max(Math.trunc(nt), Math.ceil(T * -Math.min(...d) / 2), 100); if (cut) nt = min(nt, 2000);
  const dt = T / nt, rows = [], every = max(1, Math.trunc(nt / 64)), now = Array.from(d, a => min(0.5, 1 / max(-a * dt, 1e-300)));    // now: the explicit share of each cell's step
  const side = (share, w) => [l.map((a, j) => j ? w * share(j - 1) * a : 0), d.map((a, j) => w * share(j) * a), u.map((a, j) => j < nx ? w * share(j + 1) * a : 0)];
  const left = share => { const [a, b, c] = side(share, -dt); return [a, b.map(v => 1 + v), c]; }, half = left(() => 0.5), [L, D, U] = left(j => 1 - now[j]), [EL, ED, EU] = side(j => now[j], dt);
  for (let s = 0; s < nt; s++) {
    if (s < 2) for (let e = 0; e < 2; e++) { p = tri(...half, p); if (cut) zero += dt / 2 * h * leak * p[0]; }
    else {
      const old = p; p = tri(L, D, U, old.map((a, j) => a + ED[j] * a + (j ? EL[j] * old[j - 1] : 0) + (j < nx ? EU[j] * old[j + 1] : 0)));
      if (cut) zero += h * leak * dt * (now[0] * old[0] + (1 - now[0]) * p[0]);
    }
    let sum = 0; for (const a of p) { sum += a; low = min(low, a); } mass = max(mass, abs(sum * h + zero - 1));
    if (s % every === every - 1 || s === nt - 1) rows.push([(s + 1) * dt, p]);
  }
  return {x, p, h, log: isLog, mass_error: mass, lowest: low, rows, zero};
}

export function fokkerPlanckHeston(m, T, ny = 300, nv = 160, nt = 600) {
  const {kappa, theta, xi, rho, v0} = m, vbar = max(v0, theta), tm = min(T, 1 / kappa), vmax = vbar + 8 * xi * sqrt(vbar * tm) + 3 * xi * xi * tm;
  const edge = Float64Array.from({length: nv + 1}, (_, i) => vmax * (i / nv) ** 3), v = zeros(nv).map((_, j) => (edge[j] + edge[j + 1]) / 2), hw = zeros(nv).map((_, j) => edge[j + 1] - edge[j]);
  const y0 = -rho / xi * v0, wide = 7 * sqrt(vbar * T) + 1.2 * xi * T * sqrt(vbar) + 0.05, mid = y0 - 0.5 * theta * T - rho / xi * (theta - v0) * (1 - exp(-kappa * T));
  const lo = min(y0, mid) - wide - abs(rho) / xi * vbar, hi = max(y0, mid) + wide + abs(rho) / xi * vbar, h = (hi - lo) / ny, y = i => lo + h * (i + 0.5);
  const ve = Array.from({length: nv - 1}, (_, j) => k.var_gen(edge[j + 1], kappa, theta, xi)), A2 = changCooper(ve.map(e => e[0]), ve.map(e => e[1]), Array.from(v, a => k.var_gen(a, kappa, theta, xi)[1]), zeros(nv - 1).map((_, j) => v[j + 1] - v[j]), hw);
  const A1 = Array.from(v, a => { const [mu, b] = k.fp_heston(a, kappa, theta, xi, rho); return changCooper(zeros(ny - 1).fill(mu), zeros(ny - 1).fill(b), zeros(ny).fill(b), h, zeros(ny).fill(h)); });
  let P = zeros(nv * ny), mass = 0, low = 0;
  const j = v.findIndex(a => a >= v0) - 1, i = Math.trunc((y0 - y(0)) / h), fj = (v0 - v[j]) / (v[j + 1] - v[j]), fi = (y0 - y(i)) / h;
  for (const [a, wa] of [[j, 1 - fj], [j + 1, fj]]) for (const [b, wb] of [[i, 1 - fi], [i + 1, fi]]) P[a * ny + b] = wa * wb / (hw[a] * h);
  const dt = T / nt, factor = ([l, d, u], w) => { const n = l.length, c = zeros(n), e = zeros(n); for (let s = 0; s < n; s++) { e[s] = 1 / (1 - w * d[s] + (s ? w * l[s] * c[s - 1] : 0)); c[s] = -w * u[s] * e[s]; } return {l: l.map(a => w * a), c, e}; };
  const f2 = [factor(A2, dt / 2), factor(A2, dt)], f1 = A1.map(a => factor(a, dt));
  const inV = ({l, c, e}) => {
    for (let a = 0; a < nv; a++) for (let b = 0; b < ny; b++) { const p = a * ny + b; P[p] = (P[p] + (a ? l[a] * P[p - ny] : 0)) * e[a]; }
    for (let a = nv - 2; a >= 0; a--) for (let b = 0; b < ny; b++) P[a * ny + b] -= c[a] * P[(a + 1) * ny + b];
  };
  const inY = () => { for (let a = 0; a < nv; a++) { const {l, c, e} = f1[a], o = a * ny; for (let b = 0; b < ny; b++) P[o + b] = (P[o + b] + (b ? l[b] * P[o + b - 1] : 0)) * e[b]; for (let b = ny - 2; b >= 0; b--) P[o + b] -= c[b] * P[o + b + 1]; } };
  for (let s = 0; s < nt; s++) {
    inV(f2[0]); inY(); inV(f2[0]);
    let sum = 0; for (let a = 0; a < nv; a++) for (let b = 0; b < ny; b++) { const c = P[a * ny + b]; sum += c * hw[a]; low = min(low, c); }
    mass = max(mass, abs(sum * h - 1));
  }
  const xs = lo - abs(rho) / xi * vmax + log(m.S0) + (m.r - m.q) * T, n = ny + Math.trunc(2 * abs(rho) / xi * vmax / h) + 3, p = zeros(n);
  for (let a = 0; a < nv; a++) for (let b = 0; b < ny; b++) { const s = (y(b) + rho / xi * v[a] - (lo - abs(rho) / xi * vmax)) / h, i0 = Math.floor(s), f = s - i0, c = P[a * ny + b] * hw[a]; p[i0] += c * (1 - f); p[i0 + 1] += c * f; }
  return {x: Float64Array.from({length: n}, (_, s) => xs + h * s), p, h, log: true, mass_error: mass, lowest: low, rows: []};
}

// --- random numbers: scrambled Sobol sets, antithetic halves, Brownian bridge ---

export const REPS = 32;
const mix = h => { h ^= h >>> 16; h = Math.imul(h, 0x85EBCA6B); h ^= h >>> 13; h = Math.imul(h, 0xC2B2AE35); return (h ^ h >>> 16) >>> 0; };
export const hash3 = (a, b, c) => mix(Math.imul(mix(mix(a + 0x9E3779B9 | 0) ^ b), 5) + 0xE6546B64 ^ c);
const reverse = x => { x = x >>> 1 & 0x55555555 | (x & 0x55555555) << 1; x = x >>> 2 & 0x33333333 | (x & 0x33333333) << 2; x = x >>> 4 & 0x0F0F0F0F | (x & 0x0F0F0F0F) << 4; x = x >>> 8 & 0x00FF00FF | (x & 0x00FF00FF) << 8; return (x >>> 16 | x << 16) >>> 0; };
const owen = (x, seed) => { x = reverse(x) + seed | 0; x ^= Math.imul(x, 0x6C50B47C); x ^= Math.imul(x, 0xB82F1E52); x ^= Math.imul(x, 0xC7AFE638); x ^= Math.imul(x, 0x8D22F6E6); return reverse(x); };

const NORMALS = new Map();

export class Draws {
  constructor(paths, seed) { this.N = paths; this.half = paths / (2 * REPS); this.seed = Math.trunc(seed); }
  fill(dim, f) {
    const {N, half} = this, out = zeros(N), base = new Uint32Array(half);
    if (dim < 64) for (let j = 0; j < half; j++) { let x = 0; for (let b = 0; j >> b; b++) if (j >> b & 1) x ^= SOBOL[dim * 32 + b]; base[j] = x; }
    for (let rep = 0; rep < REPS; rep++) {
      const key = hash3(this.seed, rep, dim);
      for (let j = 0, p = rep * 2 * half; j < half; j++, p++) { const u = ((dim < 64 ? owen(base[j], key) : hash3(key, j, dim)) + 0.5) / 4294967296; out[p] = f(u); out[p + half] = f(1 - u); }
    }
    return out;
  }
  uniform(dim) { return this.fill(dim, u => u); }
  normal(dim) {    // a curve asks for the same few normals at every spot, so small sets are kept
    if (this.N > 2048) return this.fill(dim, ninv);
    const key = `${this.N} ${this.seed} ${dim}`; let z = NORMALS.get(key);
    if (!z) { if (NORMALS.size >= 256) NORMALS.clear(); NORMALS.set(key, z = this.fill(dim, ninv)); }
    return z;
  }
}

export function bridge(n) {    // [index, left, right]: the end first, then midpoints, breadth first
  const out = [[n, 0, -1]], queue = [[0, n]];
  for (let s = 0; s < queue.length; s++) { const [a, b] = queue[s]; if (b - a > 1) { const c = (a + b) >> 1; out.push([c, a, b]); queue.push([a, c], [c, b]); } }
  return out;
}
function brownian(dr, t, factors) {
  const n = t.length - 1, order = bridge(n);
  return Array.from({length: factors}, (_, f) => {
    const W = [zeros(dr.N)];
    order.forEach(([c, a, b], lev) => {
      const g = dr.normal(lev * factors + f), o = zeros(dr.N);
      if (b < 0) { const s = sqrt(t[c] - t[a]); for (let p = 0; p < dr.N; p++) o[p] = s * g[p]; }
      else { const w = (t[c] - t[a]) / (t[b] - t[a]), s = sqrt((t[c] - t[a]) * (1 - w)), A = W[a], B = W[b]; for (let p = 0; p < dr.N; p++) o[p] = (1 - w) * A[p] + w * B[p] + s * g[p]; }
      W[c] = o;
    });
    for (let i = n; i > 0; i--) { const s = 1 / sqrt(t[i] - t[i - 1]), A = W[i - 1], B = W[i]; for (let p = 0; p < dr.N; p++) B[p] = (B[p] - A[p]) * s; }
    return W.slice(1);
  });
}

// --- Monte Carlo ---

export function grid(m, legs, steps, fine = false) {
  const T = max(...legs.map(g => g.T)), t = [0];
  for (const g of legs) {
    t.push(g.T);
    if (g.kind.startsWith('asian')) for (let i = 1; i <= g.obs; i++) t.push(g.T * i / g.obs);
    if ((m.kind === 'merton' || m.kind === 'kou') && ('B' in g || g.kind.startsWith('lookback'))) fine = true;
  }
  if (fine || ['cev', 'heston', 'sabr', 'cir'].includes(m.kind)) for (let i = 1; i <= steps; i++) t.push(T * i / steps);
  t.sort((a, b) => a - b);
  return t.filter((v, i) => !i || v - t[i - 1] > 1e-9 * T);
}
const index = (t, when) => { let best = 0; t.forEach((v, i) => { if (abs(v - when) < abs(t[best] - when)) best = i; }); return best; };

function jumps(m, dr, dt, dim) {
  const lam = m.lambda * dt, u = dr.uniform(dim), n = zeros(dr.N), J = zeros(dr.N), p0 = exp(-lam);
  let most = 0;
  for (let i = 0; i < dr.N; i++) { let p = p0, c = p0, j = 0; while (u[i] > c && j < 199) { j++; p *= lam / j; c += p; } n[i] = j; most = max(most, j); }
  if (m.kind === 'merton') { const z = dr.normal(dim + 1); for (let i = 0; i < dr.N; i++) J[i] = k.merton_J(n[i], m.muJ, m.sigmaJ, z[i])[0]; return J; }
  for (let j = 0; j < most; j++) {
    const w = dr.uniform(100000 + dim * 64 + j);
    for (let i = 0; i < dr.N; i++) if (n[i] > j) J[i] += w[i] < m.p ? -log(w[i] / m.p) / m.eta1 : log((1 - w[i]) / (1 - m.p)) / m.eta2;
  }
  return J;
}

// SABR's variance over each step, in the coordinate its bridges use.
function sabrVariance(m, t, v) {
  return Array.from({length: t.length - 1}, (_, i) => { const F = m.S0 * exp((m.r - m.q) * (t.at(-1) - (t[i] + t[i + 1]) / 2)), dt = t[i + 1] - t[i]; return p => k.sabr_tv(v[i][p], v[i + 1][p], F, m.beta, dt)[0]; });
}

// log E[(Z - z0)^n; Z > z0] for a standard normal Z, and its slope in z0: the trapezium rule over log(Z - z0).
function cutMoment(n, z0) {
  const root = sqrt(z0 * z0 + 4 * (n + 1)), top = z0 > 0 ? 2 * (n + 1) / (root + z0) : (root - z0) / 2, step = 0.35 / sqrt(top * top + n + 1), lt = log(top), most = (n + 1) * lt - (top + z0) ** 2 / 2;
  let sum = 0, slope = 0;
  for (const way of [1, -1]) for (let i = way > 0 ? 0 : 1; i < 121; i++) {
    const x = lt + way * i * step, y = exp(x), e = (n + 1) * x - (y + z0) ** 2 / 2 - most; if (e < -45) break;
    const p = exp(e); sum += p; slope -= p * (y + z0);
  }
  return [most + log(sum * step) - 0.5 * log(2 * PI), slope / sum];
}
// log E[S'^2] / S^2 of driftless CEV over a step, with nu = 1/(2(1 - beta)) and lam = 2 nu^2 / w: exact, zero absorbing.
function cevMoment(nu, lam) {
  let total = 1, term = 1;
  if (lam > 40) {    // the large-lam series, up to its smallest term
    let over = 0; for (let j = 1; j < 400; j++) { const next = term * (j - 1 - nu) * (j - 1 - 2 * nu) / (j * lam); if (abs(next) < 1e-17 * over || (j > 2 * nu && abs(next) > abs(term))) break; term = next; over += term; }
    return Math.log1p(over);
  }
  for (let j = 0; j < 2000; j++) { term *= (1 + 2 * nu + j) / (1 + nu + j) * lam / (j + 1); total += term; if (term < 1e-17 * total) break; }
  return lgamma(1 + 2 * nu) - lgamma(1 + nu) - nu * log(lam) - lam + log(total);
}
// [a, b] where nothing is cut off, a sum of the normal's own moments: the quadrature would lose six digits of a - 1 here.
function smallStep(n, w) {
  const over = (m, e) => {    // E[(1 + sqrt(e) Z)^m] - 1 and its slope in log e
    let total = 0, slope = 0, term = 1;
    for (let j = 1; j < 400; j++) { const next = term * (m - 2 * j + 2) * (m - 2 * j + 1) / (2 * j) * e; if (abs(next) < 1e-17 * abs(total) || (2 * j > m && abs(next) > abs(term))) break; term = next; total += term; slope += j * term; }
    return [total, slope];
  }, want = cevMoment(n / 2, n * n / 2 / w);
  let e = w / n ** 2;
  for (let i = 0; i < 30; i++) {
    const [two, dtwo] = over(2 * n, e), [one, done] = over(n, e), move = (Math.log1p(two) - 2 * Math.log1p(one) - want) / (dtwo / (1 + two) - 2 * done / (1 + one));
    e *= exp(-move); if (abs(move) < 1e-15) break;
  }
  const a = sqrt(w / n ** 2 / e); return [a, n * log(a) + Math.log1p(over(n, e)[0])];
}
const ZERO_SHARE = 1e-4, CEV_NODES = 160, CEV_LO = log(1e-4);    // with more of the paths than ZERO_SHARE at zero, CEV's Greeks are taken by differences
// (a - 1)/w and b/w of the step in sel/stochastic.sel at each log w: the cut-off normal with the step's exact mean and variance.
function cevNodes(beta, logw) {
  const n = 1 / (1 - beta);
  return logw.map(l => {
    const w = exp(l), want = cevMoment(n / 2, n * n / 2 / w), scale = sqrt(w) / n;
    if (scale < 0.1) { const [a, b] = smallStep(n, w); return [(a - 1) / w, b / w]; }    // zero is ten standard moves away
    let lo = -1.5 / scale - 5, hi = 40, z = max(lo, -1 / scale);
    for (let i = 0; i < 60; i++) {    // Newton, kept inside the bracket
      const [two, dtwo] = cutMoment(2 * n, z), [one, done] = cutMoment(n, z), off = two - 2 * one - want; if (off < 0) lo = z; else hi = z;
      let next = z - off / (dtwo - 2 * done); if (!(next > lo && next < hi)) next = (lo + hi) / 2;
      const still = abs(next - z) < 1e-13 * (1 + abs(z)); z = next; if (still) break;
    }
    return [(-z * scale - 1) / w, (cutMoment(n, z)[0] + n * log(scale)) / w];
  });
}
const cevTables = new Map();
// The spacing of the nodes in log w, and for each cell the cubics of a and b through the four nodes around it with their slopes in beta.
export function cevTable(beta) {
  let made = cevTables.get(beta); if (made) return made;
  const h = (log(2e5 * (0.5 / (1 - beta)) ** 2) - CEV_LO) / (CEV_NODES - 1), at = Array.from({length: CEV_NODES + 2}, (_, i) => CEV_LO + h * (i - 1)), e = 5e-3 * min(beta, 1 - beta);
  const y = cevNodes(beta, at), up = cevNodes(beta + e, at), dn = cevNodes(beta - e, at), slope = (i, c) => (up[i][c] - dn[i][c]) / (2 * e);
  const cells = Array.from({length: CEV_NODES - 1}, (_, i) => [...[0, 1].flatMap(c => { const [y0, y1, y2, y3] = [0, 1, 2, 3].map(j => y[i + j][c]); return [y1, y2 - y0 / 3 - y1 / 2 - y3 / 6, (y0 + y2) / 2 - y1, (y3 - y0) / 6 + (y1 - y2) / 2]; }),
    ...[0, 1].map(c => (slope(i + 1, c) + slope(i + 2, c)) / 2)]);
  if (cevTables.size > 15) cevTables.delete(cevTables.keys().next().value);
  made = {lo: CEV_LO, h, cells}; cevTables.set(beta, made); return made;
}
// One step of CEV as a function of S, dt and z: S and, for '_d' and '_tan', its first and second derivatives.
function cevStep(m, which = '') {
  const {r, q, sigma, beta, S0} = m;
  if (!reachesZero(m)) { const step = which === '_tan' ? k.cev_tan : k.cev_step; return (S, dt, z) => step(S, r, q, sigma, beta, S0, dt, z); }
  const {lo, h, cells} = cevTable(beta), step = k['cev_zero' + which], gone = [1e-8 * S0, 0, 0, 0, 0, 0, 0];
  return (S, dt, z) => {
    const y = (log(k.cev_w(S, r, q, sigma, beta, S0, dt)[0]) - lo) / h; if (y > cells.length) return gone;    // so close to zero that the step all but surely ends there
    const i = Math.trunc(min(max(y, 0), cells.length - 1)), c = cells[i];
    return step(S, r, q, sigma, beta, S0, dt, z, lo, lo + h * i, h, beta, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9]);
  };
}
// The variance the bridges use over each step: of log S, or where zero is in reach of the coordinate in which it is the same everywhere.
const cevVariance = (m, t, S) => Array.from({length: t.length - 1}, (_, i) => { const v = m.sigma ** 2 * (t[i + 1] - t[i]); return reachesZero(m) ? () => v : p => v * (S[i][p] / m.S0) ** (2 * m.beta - 2); });

export function simulate(m, t, dr, scheme = '', start = m.S0, given = null) {    // given: the normals, if drawn already
  const n = t.length - 1, {N} = dr, {kind, r, q} = m, two = kind === 'heston' || kind === 'sabr', z = given ?? brownian(dr, t, two ? 2 : 1);
  const S = [zeros(N).fill(start)], out = {t, S, z, J: null, var: null};
  const vars = f => Array.from({length: n}, (_, i) => f(i, t[i + 1] - t[i]));
  if (kind === 'gbm') {
    const step = scheme === 'milstein' ? k.gbm_mil_step : k.gbm_step;
    for (let i = 0; i < n; i++) { const a = S[i], b = S[i + 1] = zeros(N), dt = t[i + 1] - t[i], w = z[0][i]; for (let p = 0; p < N; p++) b[p] = step(a[p], r, q, m.sigma, dt, w[p])[0]; }
    out.var = vars((i, dt) => { const v = m.sigma ** 2 * dt; return () => v; });
  } else if (kind === 'cev') {
    const step = cevStep(m);
    for (let i = 0; i < n; i++) { const a = S[i], b = S[i + 1] = zeros(N), dt = t[i + 1] - t[i], w = z[0][i]; for (let p = 0; p < N; p++) b[p] = step(a[p], dt, w[p])[0]; }
    out.var = cevVariance(m, t, S);
  } else if (kind === 'heston') {
    const {kappa, theta, xi, rho} = m, v = [zeros(N).fill(m.v0)];
    for (let i = 0; i < n; i++) {
      const a = S[i], b = S[i + 1] = zeros(N), va = v[i], vb = v[i + 1] = zeros(N), dt = t[i + 1] - t[i], w = z[0][i], y = z[1][i];
      if (scheme === 'truncation') for (let p = 0; p < N; p++) { const o = k.heston_step(a[p], va[p], r, q, kappa, theta, xi, rho, dt, w[p], y[p]); b[p] = o[0]; vb[p] = o[6]; }
      else for (let p = 0; p < N; p++) { vb[p] = k.qe_step(va[p], kappa, theta, xi, dt, w[p])[0]; b[p] = a[p] * exp(k.qe_logS(va[p], vb[p], r, q, kappa, theta, xi, rho, dt, y[p])[0]); }
    }
    out.v = v; out.var = vars((i, dt) => p => (max(v[i][p], 0) + max(v[i + 1][p], 0)) / 2 * dt);
  } else if (kind === 'sabr') {
    S[0].fill(m.S0 * exp((r - q) * t[n]));
    let a = zeros(N).fill(m.alpha); const v = [a];
    for (let i = 0; i < n; i++) { const F = S[i], b = S[i + 1] = zeros(N), a2 = zeros(N), dt = t[i + 1] - t[i], w = z[0][i], y = z[1][i]; for (let p = 0; p < N; p++) [b[p], a2[p]] = k.sabr_step(F[p], a[p], m.beta, m.nu, m.rho, dt, y[p], w[p]); v.push(a = a2); }
    S.forEach((s, i) => { const f = exp(-(r - q) * (t[n] - t[i])); for (let p = 0; p < N; p++) s[p] *= f; });
    out.v = v; out.var = sabrVariance(m, t, v);
  } else {
    out.comp = (kind === 'merton' ? k.merton_comp(m.lambda, m.muJ, m.sigmaJ) : k.kou_comp(m.lambda, m.p, m.eta1, m.eta2))[0]; out.J = [];
    for (let i = 0; i < n; i++) { const a = S[i], b = S[i + 1] = zeros(N), dt = t[i + 1] - t[i], w = z[0][i], J = out.J[i] = jumps(m, dr, dt, n + 2 * i); for (let p = 0; p < N; p++) b[p] = k.jump_step(a[p], r, q, m.sigma, out.comp, dt, w[p], J[p])[0]; }
    out.var = vars((i, dt) => { const v = m.sigma ** 2 * dt; return () => v; });
  }
  return out;
}

function solveSym(A, b) {    // small symmetric systems, by elimination; a column with no pivot is left out
  const n = b.length, a = A.map((r, i) => [...r, b[i]]), scale = A.map((r, i) => r[i]), x = zeros(n), used = [];
  for (let c = 0; c < n; c++) {
    if (!(a[c][c] > 1e-12 * scale[c])) { for (let i = 0; i < n; i++) a[i][c] = 0; continue; }
    used.push(c);
    for (let i = 0; i < n; i++) if (i !== c) { const f = a[i][c] / a[c][c]; if (f) for (let j = c; j <= n; j++) a[i][j] -= f * a[c][j]; }
  }
  for (const c of used) x[c] = a[c][n] / a[c][c];
  return x;
}
const mean = v => { let s = 0; for (const a of v) s += a; return s / v.length; };

export function estimate(y, controls = []) {
  const N = y.length, my = mean(y), C = controls.map(c => [c, mean(c)]), A = C.map(([a, ma]) => C.map(([b, mb]) => { let s = 0; for (let p = 0; p < N; p++) s += (a[p] - ma) * (b[p] - mb); return s; }));
  const beta = solveSym(A, C.map(([a, ma]) => { let s = 0; for (let p = 0; p < N; p++) s += (a[p] - ma) * (y[p] - my); return s; }));
  const rep = zeros(REPS), n = N / REPS;
  for (let p = 0; p < N; p++) { let v = y[p]; for (let c = 0; c < C.length; c++) v -= beta[c] * C[c][0][p]; rep[Math.trunc(p / n)] += v / n; }
  const m = mean(rep); let s = 0; for (const a of rep) s += (a - m) ** 2;
  return [m, sqrt(s / (REPS - 1) / REPS)];
}

const fillN = (N, f) => { const o = zeros(N); for (let p = 0; p < N; p++) o[p] = f(p); return o; };

function value(m, g, sim, dr) {
  let {S} = sim; const {t, J} = sim, {N} = dr, j = index(t, g.T), D = exp(-m.r * g.T), ST = S[j], phi = phiOf(g), {K} = g, dS = {}, dvar = {}, what = g.kind;
  const into = i => dS[i] ??= zeros(N);
  if (what === 'forward') return {y: fillN(N, p => D * (ST[p] - K)), dS: {[j]: zeros(N).fill(D)}, dvar};
  if (what.startsWith('digital')) return {y: fillN(N, p => D * (phi * (ST[p] - K) > 0)), dS: null, dvar: null};
  if (what.startsWith('asian')) {
    const M = g.obs, ids = Array.from({length: M}, (_, i) => index(t, g.T * (i + 1) / M)), arith = g.avg === 'arith', y = zeros(N); ids.forEach(into);
    for (let p = 0; p < N; p++) {
      let A = 0; for (const i of ids) A += arith ? S[i][p] : log(S[i][p]); A = arith ? A / M : exp(A / M);
      if (phi * (A - K) > 0) { y[p] = D * phi * (A - K); for (const i of ids) dS[i][p] += D * phi / M * (arith ? 1 : A / S[i][p]); }
    }
    return {y, dS, dvar};
  }
  const v = sim.var, bent = m.kind === 'sabr' || reachesZero(m), line = s => exp(k.sabr_x(s, m.S0, m.beta)[0]);
  if (bent && ('B' in g || what.startsWith('lookback'))) S = S.map(row => row.map(line));    // the bridges run where the noise does not depend on S, whose exponential stands in for S; no pathwise Greeks come from it
  if (what.startsWith('lookback')) {
    if (!v) throw new Refused(`${g.name}: lookbacks are unsupported under ${m.kind}`);
    const side = K ? phi : -phi, best = S[0].slice(), where = new Int32Array(N).fill(-1), part = Array(N), y = zeros(N);
    for (let i = 0; i < j; i++) {
      const u = dr.uniform(50000 + i);
      for (let p = 0; p < N; p++) {
        const o = k.bridge_ext(S[i][p], J ? S[i + 1][p] * exp(-J[i][p]) : S[i + 1][p], side, v[i](p), u[p]), e = J ? side * max(side * o[0], side * S[i + 1][p]) : o[0];
        if (side * e > side * best[p]) { best[p] = e; where[p] = i; part[p] = o; }
      }
    }
    if (bent) for (let p = 0; p < N; p++) best[p] = k.sabr_S(log(best[p]), m.S0, m.beta)[0];
    for (let i = 0; i <= j; i++) into(i);
    for (let i = 0; i < j; i++) dvar[i] = zeros(N);
    for (let p = 0; p < N; p++) {
      let on;
      if (K) { on = phi * (best[p] - K) > 0 ? D * phi : 0; y[p] = on * (best[p] - K); } else { on = -phi * D; y[p] = D * phi * (ST[p] - best[p]); dS[j][p] += phi * D; }
      const i = where[p]; if (i < 0) dS[0][p] += on; else { const o = part[p]; dS[i][p] += on * o[1]; dS[i + 1][p] += on * o[2]; dvar[i][p] = on * o[3]; }
    }
    return {y, dS: bent ? null : dS, dvar};
  }
  const on = fillN(N, p => phi * (ST[p] - K) > 0 ? D * phi : 0), y = fillN(N, p => on[p] * (ST[p] - K));
  if (!('B' in g)) return {y, dS: {[j]: on}, dvar};
  if (g.rebate) throw new Refused(`${g.name}: Monte Carlo has no rebates (the closed form and the PDE do)`);
  if (!v) throw new Refused(`${g.name}: barriers are unsupported under ${m.kind}`);
  const side = g.barrier[0] === 'u' ? 1 : -1, B = bent ? line(g.B) : g.B, into_ = g.barrier.endsWith('in'), alive = zeros(N), w = zeros(N), o = Array(j);
  for (let i = 0; i <= j; i++) into(i);
  for (let i = 0; i < j; i++) dvar[i] = zeros(N);
  for (let p = 0; p < N; p++) {
    let a = 1;
    for (let i = 0; i < j; i++) { o[i] = k.bridge_surv(S[i][p], J ? S[i + 1][p] * exp(-J[i][p]) : S[i + 1][p], B, side, max(v[i](p), 1e-30)); a *= o[i][0]; if (J && !(side * (B - S[i + 1][p]) > 0)) a = 0; }
    alive[p] = a; const f = into_ ? 1 - a : a; w[p] = y[p] * f; dS[j][p] += on[p] * f;
    if (y[p]) for (let i = 0; i < j; i++) if (o[i][0] > 1e-14) { const rest = (into_ ? -1 : 1) * y[p] * a / o[i][0]; dS[i][p] += rest * o[i][1]; dS[i + 1][p] += rest * o[i][2]; dvar[i][p] = rest * o[i][3]; }
  }
  return {y: w, dS: bent ? null : dS, dvar, alive, plain: y};
}

// One reverse sweep over each path: d(payoff) in S0, r, T and every model parameter.
function adjoint(m, g, sim, val) {
  const {t, S, z, J} = sim, {kind, r, q} = m, N = S[0].length, j = index(t, g.T), {T} = g, names = kind === 'heston' ? ['kappa', 'theta', 'xi', 'rho'] : kind === 'cev' ? ['sigma', 'beta'] : ['sigma'];
  const step = kind === 'cev' ? cevStep(m, reachesZero(m) ? '_d' : '') : null, out = {S0: zeros(N), r: zeros(N), T: zeros(N)}; for (const n of names) out[n] = zeros(N); if (kind === 'heston') out.v0 = zeros(N);
  for (let p = 0; p < N; p++) {
    let lam = val.dS[j]?.[p] ?? 0, lv = 0, gr = -T * val.y[p], gT = -r * val.y[p]; const acc = [0, 0, 0, 0];
    for (let i = j - 1; i >= 0; i--) {
      const dt = t[i + 1] - t[i], w = dt / T;
      if (lam !== 0 || lv !== 0) {
        if (kind === 'heston') {
          const o = k.heston_step(S[i][p], sim.v[i][p], r, q, m.kappa, m.theta, m.xi, m.rho, dt, z[0][i][p], z[1][i][p]);
          for (let e = 0; e < 4; e++) acc[e] += lv * o[8 + e];
          gr += lam * o[3]; gT += (lam * o[5] + lv * o[12]) * w; lv = lam * o[2] + lv * o[7]; lam *= o[1];
        } else if (kind === 'cev') { const o = step(S[i][p], dt, z[0][i][p]); acc[0] += lam * o[4]; acc[1] += lam * o[5]; gr += lam * o[2]; gT += lam * o[6] * w; lam *= o[1]; }
        else { const o = J ? k.jump_step(S[i][p], r, q, m.sigma, sim.comp, dt, z[0][i][p], J[i][p]) : k.gbm_step(S[i][p], r, q, m.sigma, dt, z[0][i][p]); acc[0] += lam * o[4]; gr += lam * o[2]; gT += lam * o[J ? 6 : 5] * w; lam *= o[1]; }
      }
      if (kind === 'gbm' && val.dvar[i]) { acc[0] += val.dvar[i][p] * 2 * m.sigma * dt; gT += val.dvar[i][p] * m.sigma ** 2 * w; }
      lam += val.dS[i]?.[p] ?? 0;
    }
    out.S0[p] = lam; out.r[p] = gr; out.T[p] = gT; names.forEach((n, e) => { out[n][p] = acc[e]; }); if (out.v0) out.v0[p] = lv;
  }
  if (J) delete out.T;    // the number of jumps moves with T too, and a path does not show that
  return out;
}

function secondOrder(m, g, sim, val) {
  const {t, S} = sim, N = S[0].length, j = index(t, g.T), {S0, r, q, sigma} = m, {T} = g;
  if (g.kind.startsWith('digital') || 'B' in g) {
    const ratio = (y, B, side) => {
      const o = {S0: zeros(N), SS: zeros(N), sigma: zeros(N), ss: zeros(N), Ss: zeros(N), r: zeros(N), T: zeros(N)};
      for (let p = 0; p < N; p++) {
        if (!y[p]) continue;
        let first, a = 0, b = 0, c = 0, d = 0;
        for (let i = 0; i < j; i++) { const l = k.lr_logp(S[i][p], S[i + 1][p], r, q, sigma, t[i + 1] - t[i], B, side); if (!i) first = l; a += l[3]; b += l[4]; c += l[6]; d += l[7] * (t[i + 1] - t[i]) / T; }
        const w = y[p], ls = first[1];
        o.S0[p] = w * ls; o.SS[p] = w * (ls * ls + first[2]); o.sigma[p] = w * a; o.ss[p] = w * (a * a + b); o.Ss[p] = w * (ls * a + first[5]); o.r[p] = w * (c - T); o.T[p] = w * (d - r);
      }
      return o;
    };
    if (!('B' in g)) return ratio(val.y, 2 * S0, 0);
    const out = ratio(fillN(N, p => val.plain[p] * val.alive[p]), g.B, 1);
    if (g.barrier.endsWith('in')) { const van = ratio(val.plain, 2 * S0, 0); for (const n in out) out[n] = fillN(N, p => van[n][p] - out[n][p]); }
    return out;
  }
  const o = {SS: zeros(N), Ss: zeros(N), ss: zeros(N)}, used = Object.entries(val.dS);
  for (let p = 0; p < N; p++) {
    let first = 0, ls = 0;
    for (let i = 0; i < j; i++) { const l = k.lr_logp(S[i][p], S[i + 1][p], r, q, sigma, t[i + 1] - t[i], 2 * S0, 0); if (!i) first = l[1]; ls += l[3]; }
    for (const [i, w] of used) { if (!w[p]) continue; const [a, aS, , b, bS, bs] = k.gbm_tan(S[i][p], S0, r, q, sigma, t[i]); o.SS[p] += w[p] * (a * first + aS); o.Ss[p] += w[p] * (b * first + bS); o.ss[p] += w[p] * (b * ls + bs); }
  }
  return o;
}

// Heston paths of the variance only, from sqrt(v0) and from h of it either side. Given that path, log S is normal, so each
// expiry needs just a factor on S0 and the variance left over.
function givenVariance(m, t, z, whens, h = 0.05) {
  const {kappa, theta, xi, rho, r, q} = m, N = z[0].length, out = Object.fromEntries(whens.map(j => [j, []])), last = max(...whens);
  for (const up of [0, h, -h]) {
    const v = zeros(N).fill(m.v0 * (1 + up) ** 2), a = zeros(N), w = zeros(N);
    for (let i = 0; i < last; i++) {
      const dt = t[i + 1] - t[i], y = z[i], T = t[i + 1];
      for (let p = 0; p < N; p++) { const vn = k.qe_step(v[p], kappa, theta, xi, dt, y[p])[0], o = k.qe_given_v(v[p], vn, r, q, kappa, theta, xi, rho, dt); a[p] += o[0]; w[p] += o[1]; v[p] = vn; }
      out[i + 1]?.push([a.map((x, p) => exp(x + w[p] / 2 - (r - q) * T)), w.map(x => sqrt(max(x, 1e-14) / T))]);
    }
  }
  return out;
}

// Whether the payoff has a strike and depends on nothing but S at expiry.
const endsOnly = g => ['call', 'put', 'digital-call', 'digital-put'].includes(g.kind) && !('B' in g);

// First and second order for a payoff of S at expiry under Heston or CEV. The expectation over the last source of noise is
// taken exactly, which rounds off the kink or the jump, and what is left can be differentiated path by path.
function smoothed(m, g, sim, mixed) {
  const {t, S: x, z} = sim, {S0, r, q} = m, {K, T} = g, N = x[0].length, phi = phiOf(g), j = index(t, T), digital = g.kind.startsWith('digital');
  const o = {S0: zeros(N), SS: zeros(N), Ss: zeros(N), ss: zeros(N)};
  if (m.kind === 'heston') {    // Black-Scholes given the variance path; central differences in sqrt(v0) on the same draws
    const law = digital ? k.bs_digital : k.bs, s = sqrt(m.v0), h = 0.05 * s, [mid, up, dn] = mixed[j]; o.v0 = zeros(N);
    for (let p = 0; p < N; p++) {
      const at_ = ([f, vol]) => law(S0 * f[p], K, T, r, q, vol[p], phi), a = at_(mid), b = at_(up), c = at_(dn), f = mid[0][p];
      o.S0[p] = a[1] * f; o.SS[p] = a[2] * f * f; o.v0[p] = (b[0] - c[0]) / (2 * h) / (2 * s); o.Ss[p] = (b[1] * up[0][p] - c[1] * dn[0][p]) / (2 * h); o.ss[p] = (b[0] - 2 * a[0] + c[0]) / h ** 2;
    }
    return o;
  }
  const {sigma, beta} = m, D = exp(-r * t[j - 1]), law = digital ? k.cev_last_digital : k.cev_last, step = cevStep(m, '_tan'); o.sigma = zeros(N);
  for (let p = 0; p < N; p++) {
    let a = 1, b = 0, aa = 0, ab = 0, bb = 0;    // dS/dS0, dS/dsigma and the second derivatives, step by step
    for (let i = 0; i < j; i++) {
      const dt = t[i + 1] - t[i], [, fS, fs, fSS, fSs, fss] = i < j - 1 ? step(x[i][p], dt, z[0][i][p]) : law(x[i][p], K, dt, r, q, sigma, beta, S0, phi);
      [aa, ab, bb] = [fSS * a * a + fS * aa, (fSS * b + fSs) * a + fS * ab, fSS * b * b + 2 * fSs * b + fss + fS * bb]; b = fS * b + fs; a *= fS;
    }
    o.S0[p] = D * a; o.SS[p] = D * aa; o.sigma[p] = D * b; o.Ss[p] = D * ab; o.ss[p] = D * bb;
  }
  return o;
}

// The Greeks of a CEV leg when paths reach zero, by central differences on the same draws. The derivative of a path dies with it
// at zero, and what the survivors carry instead sits in a few huge ones, so an average of derivatives does not settle.
// A path from S0 e^x at volatility sigma e^y is e^(y/c) times the one from S0 e^(x - y/c) at sigma, c = 1 - beta. So the paths
// from S0 e^h and S0 e^-h give both orders in S0 and sigma; r, T and beta take a pair of their own each. near keeps them all.
function bumped(m, g, sim, dr, near) {
  const {t} = sim, {S0, sigma} = m, c = 1 - m.beta, {N} = dr, h = 0.2 * min(1, sigma * sqrt(g.T));    // wide, because two such paths may part at zero for good, which costs a second difference a variance of order h^-3
  const paths = (name, side) => near[name + side + (name === 'S0' ? h : '')] ??= (() => {
    if (name === 'S0') return [m, simulate(m, t, dr, '', S0 * exp(side * h), sim.z)];
    const size = {r: 0.01, beta: 0.1 * min(m.beta, c), T: 0.05}[name], there = name === 'T' ? m : {...m, [name]: m[name] + side * size};
    return [there, simulate(there, name === 'T' ? t.map(s => s * (1 + side * size)) : t, dr, '', S0, sim.z)];
  })();
  const at_ = (s, grow) => { const got = s ? paths('S0', s)[1] : sim, f = exp(grow * h); return value(m, g, {...got, S: grow ? got.S.map(row => row.map(v => v * f)) : got.S}, dr).y; };
  const mid = at_(0, 0), up = at_(1, 0), dn = at_(-1, 0), wide = at_(-1, 1), slim = at_(1, -1), far = at_(0, 1), back = at_(0, -1);
  const slopes = (hi, lo, x, e) => {    // both derivatives at x, from its values at x e^e, x and x e^-e
    const a = x * Math.expm1(e), b = -x * Math.expm1(-e), w = a * b * (a + b);
    return [fillN(N, p => (b * b * (hi[p] - mid[p]) + a * a * (mid[p] - lo[p])) / w), fillN(N, p => 2 * (b * (hi[p] - mid[p]) - a * (mid[p] - lo[p])) / w)];
  };
  const out = {}; [out.S0, out.SS] = slopes(up, dn, S0, h); [out.sigma, out.ss] = slopes(wide, slim, sigma, c * h);
  out.Ss = fillN(N, p => (far[p] + back[p] - up[p] - dn[p] - wide[p] - slim[p] + 2 * mid[p]) / (2 * h * c * h) / (S0 * sigma));
  for (const name of ['r', 'T', 'beta']) {
    const [[a, hi], [b, lo]] = [1, -1].map(side => paths(name, side)), T = [hi, lo].map(s => g.T * s.t.at(-1) / t.at(-1)), width = name === 'T' ? T[0] - T[1] : a[name] - b[name];
    const y = value(a, {...g, T: T[0]}, hi, dr).y, x = value(b, {...g, T: T[1]}, lo, dr).y; out[name] = fillN(N, p => (y[p] - x[p]) / width);
  }
  return out;
}

function extraControls(m, g, sim, dr, ST) {
  const {r, q, S0} = m, {T, K} = g, {N} = dr;
  if (K === undefined || g.kind === 'forward') return [];
  const D = exp(-r * T), phi = phiOf(g), van = (X, s) => { const c = k.bs_pd(S0, K, T, r, q, s, phi)[0]; return fillN(N, p => D * max(phi * (X[p] - K), 0) - c); };
  if (m.kind === 'gbm') {
    if (g.kind.startsWith('asian') && g.avg === 'arith') { const geo = {...g, avg: 'geom'}, c = closed(m, geo).PV; return [value(m, geo, sim, dr).y.map(a => a - c)]; }
    return 'B' in g || /^(asian|lookback|digital)/.test(g.kind) ? [van(ST, m.sigma)] : [];
  }
  if (m.kind !== 'cev' && m.kind !== 'heston') return [];
  const j = index(sim.t, T), W = zeros(N), c = sqrt(1 - (m.rho ?? 0) ** 2);
  for (let i = 0; i < j; i++) { const s = sqrt(sim.t[i + 1] - sim.t[i]), a = sim.z[0][i], b = sim.z[1]?.[i]; for (let p = 0; p < N; p++) W[p] += s * (b ? m.rho * a[p] + c * b[p] : a[p]); }
  const s = m.kind === 'cev' ? m.sigma : sqrt(m.theta + (m.v0 - m.theta) * (1 - exp(-m.kappa * T)) / (m.kappa * T));
  return [van(W.map(w => S0 * exp((r - q - s * s / 2) * T + s * w)), s)];
}

export function tail(total, q = 0.99) {
  if (!total.every(Number.isFinite)) return {};
  const m = mean(total), loss = total.map(a => m - a).sort(), i = Math.ceil(q * loss.length) - 1, bins = Array(64).fill(0), lo = loss[0], span = (loss.at(-1) - lo) || 1;
  let s = 0; for (const a of loss) { s += a * a; bins[min(63, Math.trunc((a - lo) / span * 64))]++; }
  return {PV: m, VaR99: loss[i], CVaR99: mean(loss.subarray(i)), sd: sqrt(s / loss.length), pnl: {lo: -(lo + span), hi: -lo, bins: bins.reverse()}};
}

const SHOWN = {S0: 'Delta', SS: 'Gamma', sigma: 'Vega', r: 'Rho', T: 'Theta', Ss: 'Vanna', ss: 'Volga', v0: 'd_v0', kappa: 'd_kappa', theta: 'd_theta', xi: 'd_xi', rho: 'd_rho', beta: 'd_beta'};

export function monteCarlo(deck, paths = deck.mc.paths) {
  const {model: m, legs, mc: o} = deck, dr = new Draws(paths, o.seed), {N} = dr;
  if (m.kind === 'basket') return mcBasket(deck, dr);
  if (RATES.has(m.kind)) return mcRates(deck, dr);
  const steps = Math.trunc(o.steps), {r, q, S0} = m, straight = legs.filter(g => g.ex === 'european'), out = {legs: {}, paths: N}, total = zeros(N);
  let sim, smooth, mixed; const near = {};
  if (straight.length) {
    const t = grid(m, straight, steps), n = t.length - 1;
    sim = simulate(m, t, dr); smooth = m.kind === 'heston' ? simulate(m, t, dr, 'truncation') : sim;
    if (m.kind === 'heston') { const ends = [...new Set(straight.filter(endsOnly).map(g => index(t, g.T)))]; if (ends.length) mixed = givenVariance(m, t, sim.z[0], ends); }
    out.martingale = estimate(sim.S[n].map(s => s * exp(-(r - q) * t[n]) / S0 - 1));
  }
  const book = (y, qty) => { for (let p = 0; p < N; p++) total[p] += qty * y[p]; };
  for (const g of legs) {
    if (g.ex !== 'european') { const {y, ...res} = lsm(m, g, steps, N, Math.trunc(o.seed)); y ? book(y, g.qty) : total.fill(NaN); out.legs[g.name] = res; continue; }
    let val;
    try { val = value(m, g, sim, dr); } catch (e) { if (!(e instanceof Refused)) throw e; out.legs[g.name] = {refused: e.message}; total.fill(NaN); continue; }
    book(val.y, g.qty);
    const ST = sim.S[index(sim.t, g.T)], D = exp(-r * g.T), ctl = [ST.map(s => s * D - S0 * exp(-q * g.T)), ...extraControls(m, g, sim, dr, ST)], [PV, se] = estimate(val.y, ctl), res = {PV, se};
    let adj = {};
    const ends = sim.S[index(sim.t, g.T)], zero = reachesZero(m) && mean(ends.map(s => +(s < 1e-6 * S0))) > ZERO_SHARE;
    if (zero) { if (!('B' in g) && !g.kind.startsWith('lookback')) adj = bumped(m, g, sim, dr, near); }
    else if (val.dS && m.kind !== 'sabr' && (m.kind === 'gbm' || !Object.keys(val.dvar).length)) {
      adj = adjoint(m, g, smooth, smooth === sim ? val : value(m, g, smooth, dr));
      if (m.kind === 'gbm' && !g.kind.startsWith('lookback')) { const {SS, Ss, ss} = secondOrder(m, g, sim, val); Object.assign(adj, {SS, Ss, ss}); }
    } else if (m.kind === 'gbm' && !val.dS) adj = secondOrder(m, g, sim, val);
    if (!zero && ['cev', 'heston'].includes(m.kind) && endsOnly(g)) Object.assign(adj, smoothed(m, g, sim, mixed));    // better too than the pathwise first order, which steps the variance more crudely
    for (const n in adj) { const [a, b] = estimate(adj[n], ctl.slice(0, 1)); res[SHOWN[n]] = n === 'T' ? -a : a; res[SHOWN[n] + '_se'] = b; }
    if ('d_v0' in res) { res.Vega = 2 * sqrt(m.v0) * res.d_v0; res.Vega_se = 2 * sqrt(m.v0) * res.d_v0_se; }
    out.legs[g.name] = res;
  }
  return Object.assign(out, tail(total));
}

// What a set of paths says about the book: prices with their errors, tail losses and drift, in float64 whatever drew the paths.
export function ensemble(deck, sim) {
  const {model: m, legs, mc} = deck, {t, S} = sim, N = S[0].length, dr = new Draws(N, mc.seed), n = t.length - 1, out = {legs: {}, paths: N}, total = zeros(N);
  if (m.kind === 'gbm') sim.var = Array.from({length: n}, (_, i) => { const v = m.sigma ** 2 * (t[i + 1] - t[i]); return () => v; });
  if (m.kind === 'cev') sim.var = cevVariance(m, t, S);
  if (m.kind === 'heston') sim.var = Array.from({length: n}, (_, i) => p => (sim.v[i][p] + sim.v[i + 1][p]) / 2 * (t[i + 1] - t[i]));
  out.martingale = estimate(S[n].map(s => s * exp(-(m.r - m.q) * t[n]) / m.S0 - 1));
  for (const g of legs) {
    if (g.ex !== 'european' || (['merton', 'kou'].includes(m.kind) && ('B' in g || g.kind.startsWith('lookback')))) { total.fill(NaN); continue; }
    try {
      const {y} = value(m, g, sim, dr), ST = S[index(t, g.T)], D = exp(-m.r * g.T), [PV, se] = estimate(y, [ST.map(s => s * D - m.S0 * exp(-m.q * g.T))]);
      out.legs[g.name] = {PV, se}; for (let p = 0; p < N; p++) total[p] += g.qty * y[p];
    } catch (e) { if (!(e instanceof Refused)) throw e; total.fill(NaN); }
  }
  return Object.assign(out, tail(total));
}

// Largest gap between the sorted sample and a density's distribution function.
export function ksDistance(sample, fp) {
  const s = sample.slice().sort(), {x, p, h} = fp, c = zeros(p.length + 1); c[0] = fp.zero ?? 0; for (let i = 0; i < p.length; i++) c[i + 1] = c[i] + p[i] * h;
  let worst = 0;
  for (let i = 0; i < s.length; i++) { const y = ((fp.log ? log(s[i]) : s[i]) - x[0]) / h + 0.5, j = min(p.length - 1, max(0, Math.floor(y))); if (c[0] && y < 0 && log(s[i + 1]) < x[0] - h / 2) continue;    // all that is at zero counts at once
    const F = c[j] + p[j] * h * min(1, max(0, y - j)); worst = max(worst, c[0] && y < 0 ? 0 : abs(F - i / s.length), abs(F - (i + 1) / s.length)); }
  return worst;
}

function basis(s, e, v, o) {    // Laguerre polynomials of the spot, a European price, and the variance beside them
  o[0] = 1; o[1] = 1 - s; for (let n = 1; n < 4; n++) o[n + 1] = ((2 * n + 1 - s) * o[n] - n * o[n - 1]) / (n + 1);
  o[5] = e;
  if (v !== undefined) { o[6] = v; o[7] = v * v; o[8] = v * o[1]; o[9] = v * o[2]; o[10] = v * e; o[11] = o[1] * e; }
}

// A volatility for Black-Scholes that roughly prices the rest of the option's life, as a function of S and the variance.
// It only has to give the regression a good shape to scale: under GBM it is exact, elsewhere the fit makes up the difference.
function guide(m, tau) {
  const {kind, sigma} = m;
  if (kind === 'heston') { const kt = max(m.kappa * tau, 1e-12), w = -Math.expm1(-kt) / kt; return (_, v) => sqrt(max(m.theta + (v - m.theta) * w, 1e-8)); }    // the mean variance still to come
  if (kind === 'cev') return s => sigma * (s / m.S0) ** (m.beta - 1);
  const all = kind === 'merton' ? sqrt(sigma ** 2 + m.lambda * (m.muJ ** 2 + m.sigmaJ ** 2)) : kind === 'kou' ? sqrt(sigma ** 2 + 2 * m.lambda * (m.p / m.eta1 ** 2 + (1 - m.p) / m.eta2 ** 2)) : sigma;
  return () => all;
}

export function lsm(m, g, steps, N, seed) {
  if (m.kind === 'sabr' || 'B' in g) return {refused: `${g.name}: least-squares Monte Carlo is unsupported here`};
  const {T, K} = g, {r, q, S0} = m, phi = phiOf(g), M = g.ex === 'bermudan' ? Math.trunc(g.dates) : 50, sub = ['cev', 'heston'].includes(m.kind) ? max(1, Math.ceil(steps / M)) : 1, back = exp(-(r - q) * T / M);
  const t = Array.from({length: M * sub + 1}, (_, i) => T * i / (M * sub)), rules = [], heston = m.kind === 'heston', gbm = m.kind === 'gbm', nb = heston ? 12 : 6, nc = nb + 4, o = zeros(nc), d1 = exp(-r * T / M);
  let S, cash, held, stop;    // held: S at the exercise date, discounted
  for (const run of [0, 1]) {
    const sim = simulate(m, t, new Draws(N, seed + 7919 * (1 - run)));
    S = Array.from({length: M + 1}, (_, i) => sim.S[i * sub]); cash = S[M].map(s => max(phi * (s - K), 0)); held = S[M].slice(); stop = new Int32Array(N).fill(M);
    for (let j = M - 1; j > 0; j--) {
      const s = S[j], v = heston ? sim.v[j * sub] : null;
      for (let p = 0; p < N; p++) { cash[p] *= d1; held[p] *= back; }
      const tau = T * (M - j) / M, vol = guide(m, tau), eu = s.map((x, p) => phi * (x - K) > 0 ? k.bs_pd(x, K, tau, r, q, vol(x, v ? v[p] : 0), phi)[0] : 0);
      const row = p => basis(s[p] / K, eu[p] / K, v ? v[p] / m.theta : undefined, o);
      if (!run) {
        const A = Array.from({length: nc}, () => zeros(nc)), b = zeros(nc); let count = 0;
        for (let p = 0; p < N; p++) if (phi * (s[p] - K) > 0) {
          count++; row(p); const noise = (held[p] - s[p]) / K; for (let a = 0; a < 4; a++) o[nb + a] = noise * o[a < 3 ? a : 5];
          for (let a = 0; a < nc; a++) { const x = o[a], R = A[a]; b[a] += x * cash[p]; for (let c = a; c < nc; c++) R[c] += x * o[c]; }
        }
        for (let a = 0; a < nc; a++) for (let c = 0; c < a; c++) A[a][c] = A[c][a];
        rules[j] = count > 200 ? solveSym(A, b) : null;
      }
      if (rules[j]) for (let p = 0; p < N; p++) {
        const pay = phi * (s[p] - K); if (pay <= 0) continue;
        row(p); let c = 0; for (let a = 0; a < nb; a++) c += rules[j][a] * o[a];
        if (pay > c && !(gbm && pay <= eu[p])) { cash[p] = pay; held[p] = s[p]; stop[p] = j; }    // under GBM waiting is worth the European price at least
      }
    }
    for (let p = 0; p < N; p++) cash[p] *= d1;
  }
  const D = exp(-r * T), ctl = [S[M].map(s => s * D - S0 * exp(-q * T))], plain = {...g, ex: 'european'}, eu = closed(m, plain) ?? pde(m, plain), at_ = fillN(N, p => S[stop[p]][p]);
  if (eu) ctl.push(S[M].map(s => D * max(phi * (s - K), 0) - eu.PV));
  ctl.push(at_.map((s, p) => s * exp(-(r - q) * stop[p] * T / M) - S0));
  const [PV, se] = estimate(cash, ctl), res = {PV: max(PV, phi * (S0 - K)), se, dates: M, y: cash};
  if (['gbm', 'merton', 'kou'].includes(m.kind)) [res.Delta, res.Delta_se] = estimate(at_.map((s, p) => cash[p] > 0 ? phi * s / S0 * exp(-r * stop[p] * T / M) : 0), ctl.slice(0, 1));
  return res;
}

export function cholesky(corr) {
  const L = corr.map(r => zeros(r.length));
  for (let i = 0; i < L.length; i++) for (let j = 0; j <= i; j++) { let s = corr[i][j]; for (let e = 0; e < j; e++) s -= L[i][e] * L[j][e]; L[i][j] = i === j ? sqrt(max(s, 0)) : L[j][j] > 1e-8 ? s / L[j][j] : 0; }
  return L;
}
function walk({model: {r}, assets, corr}, t, z) {    // every asset of a basket at every time
  const L = cholesky(corr), N = z[0][0].length;
  return assets.map((a, e) => { const path = [zeros(N).fill(a.S0)]; for (let i = 0; i < t.length - 1; i++) path.push(path[i].map((s, p) => { let w = 0; for (let f = 0; f <= e; f++) w += L[e][f] * z[f][i][p]; return k.gbm_step(s, r, a.q, a.sigma, t[i + 1] - t[i], w)[0]; })); return path; });
}

// The paths the page draws, on every date of t: S, or the basket's value, or the short rate.
export function paths(deck, t, dr = new Draws(deck.mc.paths, deck.mc.seed)) {
  const {model: m, assets} = deck, {N} = dr, n = t.length - 1;
  if (m.kind === 'basket') { const S = walk(deck, t, brownian(dr, t, assets.length)); return {t, S: t.map((_, i) => { const o = zeros(N); assets.forEach((a, e) => { const s = S[e][i]; for (let p = 0; p < N; p++) o[p] += a.w * s[p]; }); return o; })}; }
  if (!RATES.has(m.kind)) return simulate(m, t, dr);
  const hw = m.kind === 'hullwhite', theta = hw ? 0 : m.theta, z = brownian(dr, t, 1)[0], x = [zeros(N).fill(hw ? 0 : m.r0)];
  for (let i = 0; i < n; i++) {
    const a = x[i], b = x[i + 1] = zeros(N), dt = t[i + 1] - t[i], w = z[i];
    if (m.kind === 'cir') for (let p = 0; p < N; p++) b[p] = k.qe_step(a[p], m.kappa, theta, m.sigma, dt, w[p])[0]; else for (let p = 0; p < N; p++) { const [mean, sd] = k.ou_step(a[p], m.kappa, theta, m.sigma, dt); b[p] = mean + sd * w[p]; }
  }
  return {t, S: hw ? x.map((a, i) => { const s = k.hw_shift(t[i], m.r0, m.kappa, m.sigma)[0]; return a.map(e => e + s); }) : x};
}

function mcBasket(deck, dr) {
  const {model: {r}, assets: A, legs, corr} = deck, d = A.length, {N} = dr, t = [0, ...new Set(legs.map(g => g.T))].sort((a, b) => a - b), z = brownian(dr, t, d);
  const S = walk(deck, t, z);
  const out = {legs: {}, paths: N}, total = zeros(N);
  for (const g of legs) {
    const j = index(t, g.T), D = exp(-r * g.T), X = A.map((a, e) => S[e][j].map(s => a.w * s)), y = zeros(N), dX = A.map(() => zeros(N)), phi = phiOf(g);
    for (let p = 0; p < N; p++) {
      if (g.kind.startsWith('basket')) { let s = 0; for (const c of X) s += c[p]; if (phi * (s - g.K) > 0) { y[p] = D * phi * (s - g.K); for (const c of dX) c[p] = phi; } }
      else if (g.kind === 'exchange') { if (X[0][p] > X[1][p]) { y[p] = D * (X[0][p] - X[1][p]); dX[0][p] = 1; dX[1][p] = -1; } }
      else { let b = 0; for (let e = 1; e < d; e++) if (g.kind === 'bestof-call' ? X[e][p] > X[b][p] : X[e][p] < X[b][p]) b = e; if (X[b][p] > g.K) { y[p] = D * (X[b][p] - g.K); dX[b][p] = 1; } }
      total[p] += g.qty * y[p];
    }
    const ctl = A.map((a, e) => X[e].map(x => D * x - a.w * a.S0 * exp(-a.q * g.T))), [PV, se] = estimate(y, ctl), res = out.legs[g.name] = {PV, se};
    A.forEach((a, e) => { [res['Delta' + (e + 1)], res[`Delta${e + 1}_se`]] = estimate(X[e].map((x, p) => D * dX[e][p] * x / a.S0), ctl); });
  }
  return Object.assign(out, tail(total));
}

function mcRates(deck, dr) {
  const {model: m, legs} = deck, {kind, r0, kappa, sigma} = m, t = grid(m, legs, Math.trunc(deck.mc.steps)), n = t.length - 1, {N} = dr, cir = kind === 'cir', hw = kind === 'hullwhite', z = brownian(dr, t, cir ? 1 : 2), theta = hw ? 0 : m.theta;
  const x = [zeros(N).fill(hw ? 0 : r0)], I = [zeros(N)];
  for (let i = 0; i < n; i++) {
    const a = x[i], b = x[i + 1] = zeros(N), J = I[i], G = I[i + 1] = zeros(N), dt = t[i + 1] - t[i], w = z[0][i];
    if (cir) for (let p = 0; p < N; p++) { b[p] = k.qe_step(a[p], kappa, theta, sigma, dt, w[p])[0]; G[p] = J[p] + (a[p] + b[p]) / 2 * dt; }
    else for (let p = 0; p < N; p++) { const [mn, sd, Im, Iv, cov] = k.ou_step(a[p], kappa, theta, sigma, dt); b[p] = mn + sd * w[p]; G[p] = J[p] + Im + cov / sd * w[p] + sqrt(max(Iv - (cov / sd) ** 2, 0)) * z[1][i][p]; }
  }
  const out = {legs: {}, paths: N}, total = zeros(N);
  for (const g of legs) {
    const j = index(t, g.T), T = g.T, shift = hw ? r0 * T + sigma ** 2 / (2 * kappa ** 2) * (T - 2 * (1 - exp(-kappa * T)) / kappa + (1 - exp(-2 * kappa * T)) / (2 * kappa)) : 0, D = I[j].map(a => exp(-a - shift)), zero = u => closedRates(m, {...g, kind: 'zcb', T: u}).PV;
    let y = D, ctl = [];
    if (g.kind !== 'zcb') {
      const phi = phiOf(g), b = (1 - exp(-kappa * g.tau)) / kappa, P = x[j].map(hw ? a => exp(-r0 * g.tau - b * a - 0.5 * b * b * sigma ** 2 * (1 - exp(-2 * kappa * T)) / (2 * kappa) - b * (k.hw_shift(T, r0, kappa, sigma)[0] - r0)) : a => (cir ? k.cir_zcb : k.vasicek_zcb)(a, kappa, theta, sigma, g.tau)[0]), z0 = zero(T), z1 = zero(T + g.tau);
      y = D.map((e, p) => e * max(phi * (P[p] - g.K), 0)); ctl = [D.map(e => e - z0), D.map((e, p) => e * P[p] - z1)];
    }
    const [PV, se] = estimate(y, ctl); out.legs[g.name] = {PV, se};
    for (let p = 0; p < N; p++) total[p] += g.qty * y[p];
  }
  return Object.assign(out, tail(total));
}

// Closed forms and PDEs at once; Monte Carlo joins them when it is given.
export function price(deck, mc = monteCarlo(deck)) {
  const {model: m} = deck, out = {legs: {}, notices: [...deck.notices]};
  for (const g of deck.legs) {
    const res = {closed: closed(m, g, deck.assets, deck.corr), pde: pde(m, g, deck.pde), mc: mc?.legs[g.name] ?? null};
    if (res.pde) { delete res.pde.read; delete res.pde.plain; }
    res.best = res.closed || res.pde ? {...res.pde, ...res.closed} : res.mc; out.legs[g.name] = res;
    const why = res.pde && doubt(m, g, res.pde.PV); if (why) out.notices.push(why);
  }
  if (mc) { const {legs: _, ...rest} = mc; out.mc = rest; }
  out.total = Object.fromEntries(NAMES.map(n => [n, deck.legs.reduce((s, g) => s + g.qty * (out.legs[g.name].best?.[n] ?? NaN), 0)]));
  return out;
}

// Value and Greeks of one leg across spots, for the payoff diagram. `solve` gives the PDE solution they are all read from.
export function profile(deck, g, spots, solve = () => pde(deck.model, g, {nx: 600, nt: 200}, true), paths = 2048) {
  const m = deck.model, grid_ = VANILLA.has(g.kind) && (LINE.has(m.kind) || m.kind === 'heston');
  let solved = null;
  const out = spots.map(S0 => {
    const at0 = {...m, S0, ...(m.kind === 'cev' ? {sigma: m.sigma * (S0 / m.S0) ** (m.beta - 1)} : {})}, dead = 'B' in g && (g.barrier[0] === 'u' ? S0 >= g.B : S0 <= g.B);
    if (dead && g.barrier.endsWith('out')) return {PV: g.rebate ?? 0, Delta: 0, Gamma: 0, Vega: 0, Theta: 0, Rho: 0, Vanna: 0, Volga: 0};
    const c = closed(at0, dead ? (({B, barrier, rebate, ...rest}) => rest)(g) : g); if (c && (!grid_ || 'Delta' in c)) return c;    // some formulas give a price alone
    if (grid_) { solved ??= solve(); return {...(dead ? solved.plain(S0) : solved.read(S0, !!c)), ...c}; }    // a Heston digital, whose formula gives its price alone, has its second derivatives drawn too
    return monteCarlo({...deck, model: at0, legs: [g], mc: {...deck.mc, steps: min(deck.mc.steps, 32)}}, paths).legs[g.name];
  });
  if (solved && !('Rho' in solved)) for (const o of out) delete o.Rho;    // a drag leaves Rho out: a 0 past the barrier alone would mislead
  return out;
}
export const payoffAt = (g, S) => { const phi = phiOf(g); return g.kind === 'forward' ? S - g.K : g.kind.startsWith('digital') ? +(phi * (S - g.K) > 0) : g.K === undefined ? NaN : g.barrier?.endsWith('out') && (g.barrier[0] === 'u' ? S >= g.B : S <= g.B) ? g.rebate ?? 0 : max(phi * (S - g.K), 0); };

// --- hedging ---

export function hedge(deck) {
  const {model: m, hedge: o, legs: all} = deck, legs = all.filter(g => (g.kind === 'call' || g.kind === 'put') && !('B' in g) && g.ex === 'european');
  if (m.kind !== 'gbm' || !legs.length || legs.length < all.length) throw new Refused('.hedge: replicates European calls and puts under gbm');
  const {T} = legs[0], {r, q, sigma, S0} = m, paths = Math.trunc(o.paths), dr = new Draws(max(64, paths - paths % 64), Math.trunc(deck.mc.seed) + 101), {N} = dr;
  if (legs.some(g => abs(g.T - T) > 1e-12)) throw new Refused('.hedge: every leg must have the same T');
  const book = (S, tau) => { let v = 0, d = 0; for (const g of legs) { const b = k.bs_pd(S, g.K, tau, r, q, sigma, phiOf(g)); v += g.qty * b[0]; d += g.qty * b[1]; } return [v, d]; };
  const runs = o.n.map(n => {
    const dt = T / n, z = brownian(dr, Array.from({length: n + 1}, (_, i) => T * i / n), 1)[0], pnl = zeros(N), [v0, d0] = book(S0, T), grow = exp(r * dt), div = exp(q * dt);
    for (let p = 0; p < N; p++) {
      let S = S0, d = d0, cash = v0 - d * S - o.cost * abs(d) * S;
      for (let i = 0; i < n; i++) {
        S = k.gbm_step(S, r, q, sigma, dt, z[i][p])[0]; cash = cash * grow + d * (S * div - S);
        if (i < n - 1) { const e = book(S, T - (i + 1) * dt)[1]; cash -= (e - d) * S + o.cost * abs(e - d) * S; d = e; }
      }
      let pay = 0; for (const g of legs) pay += g.qty * max(phiOf(g) * (S - g.K), 0);
      pnl[p] = (cash + d * S - o.cost * abs(d) * S - pay) * exp(-r * T);
    }
    const mu = mean(pnl); let s = 0; for (const a of pnl) s += (a - mu) ** 2;
    return {n, mean: mu, sd: sqrt(s / N), pnl};
  });
  return {runs};
}

// --- calibration ---

export const BOUNDS = {heston: [[1e-4, 1], [0.05, 15], [1e-4, 1], [0.02, 3], [-0.98, 0.98]], sabr: [[1e-4, 50], [-0.98, 0.98], [1e-3, 8]], svi: [[-0.5, 2], [1e-5, 5], [-0.98, 0.98], [-2, 2], [1e-3, 3]]};
export const PARAMS = {heston: ['v0', 'kappa', 'theta', 'xi', 'rho'], sabr: ['alpha', 'rho', 'nu'], svi: ['a', 'b', 'rho', 'm', 's']};

export function hestonIv(p, S, K, T, r, q) {
  const o = quadrature(u => k.heston_lewis_fit(S, K, T, r, q, ...p, u), log(S / K) + (r - q) * T), phi = K >= S * exp((r - q) * T) ? 1 : -1;
  const iv = impliedVol((phi > 0 ? S * exp(-q * T) : K * exp(-r * T)) - o[0], S, K, T, r, q, phi), ve = k.bs_pv(S, K, T, r, q, iv, phi)[1];
  return [iv, Array.from(o.subarray(1), a => -a / ve)];
}
function modelIv(kind, p, [T, K], S, r, q, beta) {
  if (kind === 'heston') return hestonIv(p, S, K, T, r, q);
  const F = S * exp((r - q) * T);
  if (kind === 'sabr') { const o = k.hagan(K, F, T, p[0], beta, p[1], p[2]); return [o[0], o.slice(1, 4)]; }
  const o = k.svi(log(K / F), ...p), v = sqrt(max(o[0], 1e-8) / T); return [v, o.slice(1, 6).map(a => a / (2 * v * T))];
}

// L-BFGS on [0, 1]^n: variables held at a bound sit out, and the line search bends along the box.
export function lbfgsb(f, y, iters = 800, memory = 20) {
  const n = y.length, dot = (a, b) => { let s = 0; for (let i = 0; i < n; i++) s += a[i] * b[i]; return s; }, clip = v => min(1, max(0, v));
  let [F, g] = f(y), pairs = [];
  for (let it = 0; it < iters; it++) {
    const free = y.map((v, i) => +!(v <= 0 && g[i] > 0 || v >= 1 && g[i] < 0)), pg = g.map((a, i) => a * free[i]);
    if (max(...y.map((v, i) => abs(clip(v - g[i]) - v))) < 1e-10) break;
    let d = pg.map(a => -a); const al = [];
    for (let i = pairs.length - 1; i >= 0; i--) { const {s, t, r} = pairs[i]; al[i] = r * dot(s, d); d = d.map((a, j) => (a - al[i] * t[j]) * free[j]); }
    if (pairs.length) { const {s, t} = pairs.at(-1), c = dot(s, t) / dot(t, t); d = d.map(a => a * c); } else { const c = min(1, 0.1 / max(1e-300, sqrt(dot(pg, pg)))); d = d.map(a => a * c); }
    for (let i = 0; i < pairs.length; i++) { const {s, t, r} = pairs[i], b = r * dot(t, d); d = d.map((a, j) => (a + s[j] * (al[i] - b)) * free[j]); }
    if (dot(d, pg) >= 0) { d = pg.map(a => -a); pairs = []; }
    let step = 1, y2, F2, g2, ok = false;
    for (let ls = 0; ls < 40; ls++, step /= 2) {
      y2 = y.map((v, i) => clip(v + step * d[i])); [F2, g2] = f(y2);
      if (F2 <= F + 1e-4 * dot(g, y2.map((v, i) => v - y[i]))) { ok = true; break; }
    }
    if (!ok) { if (!pairs.length) break; pairs = []; continue; }
    const s = y2.map((v, i) => v - y[i]), t = g2.map((v, i) => v - g[i]), st = dot(s, t);
    if (st > 1e-14 * dot(t, t)) { pairs.push({s, t, r: 1 / st}); if (pairs.length > memory) pairs.shift(); }
    const small = F - F2 <= 1e-15 * max(F, 1e-12); [y, F, g] = [y2, F2, g2];
    if (small) break;
  }
  return [y, F];
}

function fit(kind, quotes, S, r, q, beta) {
  const B = BOUNDS[kind], near = quotes.reduce((a, b) => abs(log(b[1] / S)) + 0.01 * b[0] < abs(log(a[1] / S)) + 0.01 * a[0] ? b : a)[2], v = near ** 2, T = quotes[0][0], w = v * T, far = quotes.at(-1)[2] ** 2;
  const from = kind === 'heston' ? [[v, 1.5, far, 0.5, -0.5], [v, 4, v, 1, -0.2], [v, 0.6, 1.3 * v, 0.3, 0.3]] : kind === 'sabr' ? [[-0.3, 0.5], [0.3, 1], [-0.7, 2]].map(p => [near * S ** (1 - beta), ...p])
    : [[0.5 * w, 0.1 * sqrt(T), -0.4, 0, 0.1], [0.8 * w, 0.04, 0, 0, 0.3], [0.2 * w, 0.2 * sqrt(T), -0.7, 0.1, 0.2]];
  const real = y => y.map((a, i) => B[i][0] + (B[i][1] - B[i][0]) * a);
  const f = y => {
    const p = real(y), g = y.map(() => 0); let e2 = 0;
    for (const x of quotes) { const [iv, d] = modelIv(kind, p, x, S, r, q, beta), e = iv - x[2]; e2 += x[3] * e * e; d.forEach((a, i) => { g[i] += 2e4 * x[3] * e * a * (B[i][1] - B[i][0]); }); }
    return [1e4 * e2, g];
  };
  let best = null;
  for (const p of from) { const got = lbfgsb(f, p.map((a, i) => min(1 - 1e-6, max(1e-6, (a - B[i][0]) / (B[i][1] - B[i][0]))))); if (!best || got[1] < best[1]) best = got; if (best[1] < 1e4 * quotes.length * 4e-12) break; }
  return real(best[0]);
}

export function smile(kind, p, x, T, S, r, q, beta) {    // [w, g] at log-moneyness x
  if (kind === 'svi') { const o = k.svi(x, ...p); return [o[0], o[8]]; }
  if (kind === 'sabr') { const o = k.sabr_w(x, T, S * exp((r - q) * T), p[0], beta, p[1], p[2]); return [o[0], k.durrleman(x, o[0], o[1], o[2])[0]]; }
  const K = S * exp((r - q) * T + x), o = quadrature(u => k.heston_lewis(S, K, T, r, q, ...p, u), -x), phi = x >= 0 ? 1 : -1, w = impliedVol((phi > 0 ? S * exp(-q * T) : K * exp(-r * T)) - o[0], S, K, T, r, q, phi) ** 2 * T;
  return [w, -o[13] * exp(r * T) * K / k.smile_density(x, w, 1)[0]];
}

export function calibrate(deck) {
  const {calibrate: {kind, beta}, model: {S0: S, r, q}} = deck, quotes = [...deck.quotes].sort((a, b) => a[0] - b[0] || a[1] - b[1]), expiries = [...new Set(quotes.map(x => x[0]))];
  const groups = kind === 'heston' ? [[null, quotes]] : expiries.map(T => [T, quotes.filter(x => x[0] === T)]), out = {kind, beta, params: [], rows: [], warnings: [], slices: []};
  for (const [T, group] of groups) {
    const need = BOUNDS[kind].length;
    if (group.length < need) throw new Refused(`.calibrate ${kind}: ${T === null ? 'the surface' : `expiry ${T}`} has ${group.length} quotes and needs ${need}`);
    const p = fit(kind, group, S, r, q, beta); out.params.push([T, p]);
    for (const x of group) out.rows.push([x[0], x[1], x[2], modelIv(kind, p, x, S, r, q, beta)[0]]);
  }
  out.rms_bps = 1e4 * sqrt(out.rows.reduce((s, x) => s + (x[3] - x[2]) ** 2, 0) / out.rows.length);
  for (const T of expiries) {
    const F = S * exp((r - q) * T), ks = quotes.filter(x => x[0] === T).map(x => log(x[1] / F)), a = min(...ks), b = max(...ks), pad = 0.25 * (b - a) + 0.02, p = (out.params.find(e => e[0] === T) ?? out.params[0])[1];
    const kk = Array.from({length: 81}, (_, i) => a - pad + (b - a + 2 * pad) * i / 80), wg = kk.map(x => smile(kind, p, x, T, S, r, q, beta)), s = {T, k: kk, w: wg.map(e => e[0]), g: wg.map(e => e[1])}, i = s.g.indexOf(min(...s.g));
    out.slices.push(s);
    if (s.g[i] < 0) out.warnings.push(`butterfly arbitrage at T=${T}: the implied density is negative near K=${+(F * exp(kk[i])).toPrecision(4)}`);
  }
  const lin = (s, x) => { const h = s.k[1] - s.k[0], i = min(79, max(0, Math.trunc((x - s.k[0]) / h))), f = (x - s.k[i]) / h; return s.w[i] * (1 - f) + s.w[i + 1] * f; };
  for (let e = 1; e < out.slices.length; e++) {
    const a = out.slices[e - 1], b = out.slices[e], lo = max(a.k[0], b.k[0]), hi = min(a.k[80], b.k[80]);
    let worst = 0, where = 0; for (let i = 0; i <= 60; i++) { const x = hi > lo ? lo + (hi - lo) * i / 60 : 0, d = lin(b, x) - lin(a, x); if (d < worst) { worst = d; where = x; } }
    if (worst < -1e-10) out.warnings.push(`calendar arbitrage between T=${a.T} and T=${b.T}: total variance falls near k=${where.toFixed(3)}`);
  }
  return out;
}

// Implied and local volatility of the deck's own model over log-moneyness and expiry.
export function volSurface(m, ks, Ts) {
  const {S0: S, r, q} = m, one = (x, T) => {
    const F = S * exp((r - q) * T), K = F * exp(x);
    if (m.kind === 'gbm') return [m.sigma, m.sigma];
    if (m.kind === 'cev' || m.kind === 'sabr') {
      const p = m.kind === 'cev' ? [m.sigma * S ** (1 - m.beta), m.beta, 0, 1e-8] : [m.alpha, m.beta, m.rho, m.nu], o = k.sabr_w(x, T, F, ...p);
      return [sqrt(o[0] / T), m.kind === 'cev' ? k.milstein(K, m.sigma, m.beta, S, 1, 1)[3] / K : sqrt(k.locvar(x, ...o)[0])];
    }
    const o = quadrature(lewisOf(m, S, K, T), -x), h = m.kind === 'heston' ? 12 : 8, eq = S * exp(-q * T), phi = x >= 0 ? 1 : -1;
    return [impliedVol((phi > 0 ? eq : K * exp(-r * T)) - o[0], S, K, T, r, q, phi), sqrt(k.dupire_c(K, r, q, eq - o[0], -q * eq - o[4], -o[h], -o[h + 1])[0])];
  };
  const grid_ = Ts.map(T => ks.map(x => { try { return one(x, T); } catch (e) { if (!(e instanceof Refused)) throw e; return [NaN, NaN]; } }));
  return {ks, Ts, iv: grid_.map(a => a.map(e => e[0])), local: grid_.map(a => a.map(e => e[1]))};
}

// A discrete Schrodinger bridge: path weights nearest to uniform that give each expiry its target distribution.
export function reweight(values, cdfs, bins = 64, rounds = 200) {
  const N = values[0].length, w = zeros(N).fill(1 / N), cells = values.map((v, e) => {
    const s = v.slice().sort(), edges = Array.from({length: bins - 1}, (_, i) => { const p = (i + 1) / bins * (N - 1), j = Math.trunc(p); return s[j] + (p - j) * (s[min(j + 1, N - 1)] - s[j]); }), c = [0, ...edges.map(cdfs[e]), 1];
    return {idx: Int32Array.from(v, a => { let lo = 0, hi = bins - 1; while (lo < hi) { const mid = (lo + hi) >> 1; if (edges[mid] < a) lo = mid + 1; else hi = mid; } return lo; }), want: c.slice(1).map((a, i) => a - c[i])};
  });
  for (let it = 0; it < rounds; it++) {
    let worst = 0;
    for (const {idx, want} of cells) {
      const have = zeros(bins); for (let p = 0; p < N; p++) have[idx[p]] += w[p];
      for (let b = 0; b < bins; b++) worst = max(worst, abs(have[b] - want[b]));
      for (let p = 0; p < N; p++) w[p] *= want[idx[p]] / max(have[idx[p]], 1e-300);
    }
    if (worst < 1e-12) break;
  }
  return w;
}

// The book on paths reweighted so that S is lognormal with volatility vol at every leg's expiry. The paths stay as they
// were drawn, so what depends on the way there still follows the deck's own model.
export function reweighted(deck, sim, vol, bins = 1024) {
  if (deck.model.kind === 'sabr' && sim.v) sim.var ??= sabrVariance(deck.model, sim.t, sim.v);    // the GPU gives the volatilities
  const {model: m, legs, mc} = deck, {t, S} = sim, {r, q, S0} = m, N = S[0].length, dr = new Draws(N, mc.seed), expiries = [...new Set(legs.map(g => g.T))].sort((a, b) => a - b), last = expiries.at(-1);
  const w = reweight(expiries.map(T => S[index(t, T)]), expiries.map(T => s => k.bs_digital(S0, s, T, r, q, vol, -1)[0] * exp(r * T)), bins), under = y => { let s = 0; for (let p = 0; p < N; p++) s += w[p] * y[p]; return s; };
  const out = {vol, effective: 1 / under(w), drift: under(S[index(t, last)]) * exp((q - r) * last) / S0 - 1, legs: {}, w};
  for (const g of legs) {
    if (g.ex !== 'european' || (['merton', 'kou'].includes(m.kind) && !sim.J && ('B' in g || g.kind.startsWith('lookback')))) continue;    // the GPU keeps no record of the jumps
    try { const {y} = value(m, g, sim, dr); out.legs[g.name] = {before: mean(y), PV: under(y), lognormal: closed({kind: 'gbm', S0, r, q, sigma: vol}, g)?.PV ?? null}; } catch (e) { if (!(e instanceof Refused)) throw e; }
  }
  return out;
}
export {ncdf};

// Implied volatility and the risk-neutral chance of ending in the money, for the telemetry card.
export function telemetry(m, g, res) {
  const out = {};
  if (RATES.has(m.kind) || m.kind === 'basket' || !(g.kind === 'call' || g.kind === 'put')) return out;
  if (res?.PV > 0) try { out.IV = res.IV ?? impliedVol(res.PV, m.S0, g.K, g.T, m.r, m.q, phiOf(g)); } catch { /* outside the no-arbitrage range, as knock-outs often are */ }
  const dig = {name: g.name, kind: g.kind === 'call' ? 'digital-call' : 'digital-put', K: g.K, T: g.T, ex: 'european'}, d = res?.PITM ?? (closed(m, dig) ?? pde(m, dig, {nx: 400, nt: 100}))?.PV * exp(m.r * g.T);
  if (d >= 0) out.PITM = min(1, d);
  return out;
}

// V, Delta and Gamma of one leg over (t, S).
export function valueSurface(m, g, nx = 48, nt = 32) {
  const {S0} = m, sd = m.sigma ?? sqrt(m.v0 ?? 0.04), wide = 2.5 * sd * sqrt(g.T), marks = [S0, g.K ?? S0, g.B ?? S0], lo = min(...marks) * exp(-wide), hi = max(...marks) * exp(wide);
  let a = lo, b = hi; if (g.barrier?.endsWith('out')) { if (g.barrier[0] === 'u') b = g.B; else a = g.B; }
  const S = Array.from({length: nx + 1}, (_, i) => a + (b - a) * i / nx), t = Array.from({length: nt + 1}, (_, i) => g.T * i / nt);
  if (LINE.has(m.kind) && VANILLA.has(g.kind) && !g.barrier?.endsWith('in')) {
    const r = pde1d(m, g, 500, 200, true), rows = t.map(when => { let k0 = 0; r.t.forEach((v, i) => { if (abs(v - when) < abs(r.t[k0] - when)) k0 = i; }); const V = r.V[k0]; return S.map(s => { const y = log(s), d1 = at(r.x, V, y, r.h, 1), d2 = at(r.x, V, y, r.h, 2); return [at(r.x, V, y, r.h, 0), d1 / s, (d2 - d1) / (s * s)]; }); });
    return {S, t, PV: rows.map(w => w.map(e => e[0])), Delta: rows.map(w => w.map(e => e[1])), Gamma: rows.map(w => w.map(e => e[2])), boundary: r.boundary ?? null, by: 'Crank-Nicolson PDE'};
  }
  if (g.kind.startsWith('asian') || g.kind.startsWith('lookback') || !closed(m, g)) throw new Refused(`${g.name}: no value surface over (t, S) for ${g.kind} under ${m.kind}`);
  const rows = t.map(when => S.map(s => { if ('B' in g && (g.barrier[0] === 'u' ? s >= g.B : s <= g.B)) { const {B, barrier, rebate, ...v} = g; return closed({...m, S0: s}, {...v, T: max(g.T - when, g.T / 200)}); } return closed({...m, S0: s}, {...g, T: max(g.T - when, g.T / 200)}); }));
  return {S, t, PV: rows.map(w => w.map(e => e.PV)), Delta: rows.map(w => w.map(e => e.Delta ?? NaN)), Gamma: rows.map(w => w.map(e => e.Gamma ?? NaN)), boundary: null, by: m.kind === 'gbm' ? 'closed form' : m.kind === 'sabr' ? 'Hagan expansion' : 'Fourier integral'};
}

// The horizontal axis of the payoff diagram: spot, short rate, or the value of the basket.
export function axis(deck) {
  const {model: m, assets, legs} = deck, scaled = (fx, fk) => ({x: fx, K: fk}), same = scaled(v => v, v => v);
  if (RATES.has(m.kind)) return {name: 'short rate r', at: m.r0, of: g => g.K && g.tau ? scaled(K => -log(K) / g.tau, x => exp(-x * g.tau)) : null, move: x => ({...deck, model: {...m, r0: x}})};
  if (m.kind === 'basket') {
    const parts = assets.map(a => a.w * a.S0), B0 = parts.reduce((a, b) => a + b, 0);
    return {name: 'basket value', at: B0, of: g => { if (!g.K) return null; const c = g.kind === 'bestof-call' ? B0 / max(...parts) : g.kind === 'worstof-call' ? B0 / min(...parts) : 1; return scaled(K => K * c, x => x / c); }, move: x => ({...deck, assets: assets.map(a => ({...a, S0: a.S0 * x / B0}))})};
  }
  return {name: 'spot S', at: m.S0, of: () => same, move: null, legs};
}

// Every leg's value and Greeks along that axis. Legs that cost more than a formula are computed on fewer points and joined up.
const FULL = {points: 121, simulated: 31, paths: 2048, fourier: 1, nx: 800, nt: 400, solve: undefined, keep: (key, make) => make()};
export function book(deck, points = FULL.points, round = (lo, hi) => ({lo, hi}), o = FULL) {
  const {model: m, legs, assets} = deck, ax = axis(deck), marks = [ax.at], rate = RATES.has(m.kind);
  for (const g of legs) { const f = ax.of(g); if (f && g.K) marks.push(f.x(g.K)); if (g.B) marks.push(g.B); }
  const span = rate ? 0.05 : 0.35 * max(...marks), lo = rate ? min(...marks) - span : max(min(...marks) - span, 0.02 * ax.at), hi = max(...marks) + span;
  const {lo: from, hi: to} = round(lo, hi, 10), low = max(from, rate && m.kind !== 'cir' ? -1 : 1e-3 * ax.at), across = n => Array.from({length: n}, (_, i) => low + (to - low) * i / (n - 1)), x = across(points);
  const out = {axis: ax.name, at: ax.at, x, lo: from, hi: to, legs: {}};
  const curve = g => {
    const formula = closed(m, g, assets, deck.corr), sim = !formula && !rate && (!VANILLA.has(g.kind) || m.kind === 'sabr'), n = sim ? o.simulated : formula && FOURIER.has(m.kind) ? (points - 1) / o.fourier + 1 : points, dead = s => 'B' in g && (g.barrier[0] === 'u' ? s >= g.B : s <= g.B);
    const at_ = sim && 'B' in g ? [...across(n).filter(s => !dead(s)), g.B, ...x.filter(s => dead(s) && s !== g.B)].sort((a, b) => a - b) : across(n);    // beyond a barrier the value is a formula: only the live side is simulated
    const got = m.kind === 'cir' && g.tau ? at_.map(pdeRates(m, g, o.nx, o.nt, to).read) : !ax.move ? profile(deck, g, at_, o.solve && (() => o.solve(g)), o.paths) : at_.map(v => { const d = ax.move(v); return closed(d.model, g, d.assets, d.corr) ?? monteCarlo({...d, legs: [g], mc: {...d.mc, steps: min(d.mc.steps, 16)}}, o.paths / 2).legs[g.name]; });
    if (m.kind === 'basket') { const B = assets.reduce((c, a) => c + a.w * a.S0, 0); for (const r of got) r.Delta = assets.reduce((c, a, i) => c + (r['Delta' + (i + 1)] ?? (i ? NaN : r.Delta)) * a.S0 / B, 0); }    // along the axis every asset moves together
    const h = (to - low) / (n - 1);
    return Object.fromEntries(NAMES.map(k_ => {
      const v = got.map(r => r[k_] ?? NaN); if (n === points) return [k_, v];
      if (!sim) return [k_, x.map(s => at(at_, v, s, h, 0))];
      let j = 0; return [k_, x.map(s => { while (j < at_.length - 2 && at_[j + 1] <= s) j++; const f = (s - at_[j]) / (at_[j + 1] - at_[j]); return f <= 0 ? v[j] : f >= 1 ? v[j + 1] : v[j] * (1 - f) + v[j + 1] * f; })];
    }));
  };
  for (const g of legs) {
    const {name, qty, ...law} = g;
    out.legs[name] = {...o.keep(JSON.stringify(['curve', m, assets, deck.corr, deck.mc, law, low, to]), () => curve(g)), payoff: x.map(v => ax.move ? NaN : payoffAt(g, v))};
  }
  return out;
}

// One frame of a drag: the table and the diagram from one coarse solve per leg. `memo` holds what the last frame computed,
// so only the leg that moved costs anything. The full solve follows when the drag ends.
export const DRAG = {nx: 400, nt: 100, heston: [160, 30, 25], points: 81, simulated: 16, paths: 1024, fourier: 2};
export function frame(deck, memo = new Map(), round = undefined) {
  const {model: m, assets, corr} = deck, now = new Map(), legs = {};
  const keep = (key, make) => { const v = now.get(key) ?? memo.get(key) ?? make(); now.set(key, v); return v; };
  const solve = ({name, qty, ...law}) => keep(JSON.stringify(['solution', m, law]), () => m.kind === 'heston' ? pde2d(m, law, ...DRAG.heston, 1, false) : pde(m, law, DRAG, true));
  for (const g of deck.legs) {
    const c = closed(m, g, assets, corr), grid_ = VANILLA.has(g.kind) && (LINE.has(m.kind) || m.kind === 'heston');
    const coarse = grid_ && !(c && 'Delta' in c), best = coarse ? {...solve(g).read(m.S0), ...c} : c ?? (RATES.has(m.kind) ? solve(g) : null);
    if (best) legs[g.name] = coarse || !c ? {...best, rough: true, exact: !!c} : best;    // from a coarse grid, though the price may be a formula's: the page says so
  }
  const drawn = book(deck, DRAG.points, round, {...DRAG, solve, keep});
  memo.clear(); for (const [key, v] of now) memo.set(key, v);
  return {legs, book: drawn};
}
