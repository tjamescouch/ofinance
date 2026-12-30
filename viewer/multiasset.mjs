// Early exercise on several assets, its lower and upper bounds, and the matrices of cross-Greeks, in float64 JavaScript.
// The same engine as src/multiasset.py, whose header says how it works; gpu_multiasset.mjs runs its two loops over paths on WebGPU.
import * as k from './stochastic.sel.mjs';

const {exp, log, sqrt, max, min, ceil} = Math;
const zeros = n => new Float64Array(n);
export const RIDGE = 1e-4, STILL = 3e-3, CLOSE = 1 - 1e-6, SINGULAR = 1e-6, FIT_PATHS = 32768, FIT_SEED = 7919, REPS = 32;
export const NOTES = new Set(['range-accrual', 'autocall']);
export const deep = g => g.ex !== 'european' || NOTES.has(g.kind) || g.kind === 'bestof-put' || g.kind === 'worstof-put' || g.avg === 'geom';

function cholesky(c) {
  const L = c.map(r => zeros(r.length));
  for (let i = 0; i < L.length; i++) for (let j = 0; j <= i; j++) { let s = c[i][j]; for (let e = 0; e < j; e++) s -= L[i][e] * L[j][e]; L[i][j] = i === j ? sqrt(max(s, 0)) : L[j][j] > 1e-8 ? s / L[j][j] : 0; }
  return L;
}

// P = C^-1 = L^-T L^-1, or null where the correlation matrix is singular: its smallest eigenvalue is at least 1 / trace(P).
function inverted(L) {
  const d = L.length, V = L.map(() => zeros(d));
  for (let i = 0; i < d; i++) { if (L[i][i] ** 2 < SINGULAR) return null; for (let j = 0; j <= i; j++) { let s = +(i === j); for (let e = j; e < i; e++) s -= L[i][e] * V[e][j]; V[i][j] = s / L[i][i]; } }
  const P = V.map((_, i) => V.map((_, j) => { let s = 0; for (let e = max(i, j); e < d; e++) s += V[e][i] * V[e][j]; return s; }));
  return P.reduce((s, r, i) => s + r[i], 0) > 1 / SINGULAR ? null : P;
}

// --- what a leg pays, and the features ---

function plan(g, r) {
  const n = g.kind === 'range-accrual' ? g.obs : g.kind === 'autocall' || g.ex === 'bermudan' ? g.dates : 1, every = g.kind === 'range-accrual' ? n / g.dates : 1, dates = Array.from({length: n + 1}, (_, i) => i);
  return {n, t: dates.map(i => g.T * i / n), disc: dates.map(i => exp(-r * g.T * i / n)), paid: dates.map(i => exp(-r * g.T * ceil(i / every) * every / n)),
    can: dates.map(i => g.ex === 'bermudan' && i > 0 && i < n && i % every === 0), sign: NOTES.has(g.kind) ? -1 : 1};
}

export const ONE = 0, MOVE = 1, WICK = 2, CALL = 3, SWAP = 4, ABOVE = 5;
function table(g, a) {    // rows of [what, i, j, strike, ends at the next date?, unit it is counted in]
  const {d, unit: X, X0} = a, {kind, K, T} = g, each = Array.from({length: d}, (_, i) => i), others = each.slice(1);
  const call = (i, K, e) => [CALL, i, i, K, e, 1 / X], above = (i, K, e) => [ABOVE, i, i, K, e, 0.1], swap = (j, e) => [SWAP, 0, j, 0, e, 1 / X];
  const f = [[ONE, 0, 0, 0, 0, 1], ...each.map(i => [MOVE, i, i, 0, 0, 1 / sqrt(T)]), ...each.flatMap(i => each.slice(0, i + 1).map(j => [WICK, i, j, 0, 0, 1 / T])), ...each.map(i => call(i, 1e-3 * X, 0))];
  if (kind === 'exchange') return [...f, swap(1, 0)];
  if (kind === 'range-accrual') return [...f, ...each.flatMap(i => [above(i, g.lo, 1), above(i, g.hi, 1)])];
  if (kind === 'autocall') return [...f, ...each.map(i => call(i, K, 0)), ...each.flatMap(i => [above(i, g.trigger, 1), above(i, g.protect, 0)]), ...others.map(j => swap(j, 0))];
  const ends = g.ex === 'bermudan' ? [0, 1] : [0], sum = X0.reduce((s, x) => s + x, 0);
  if (kind.startsWith('basket')) return [...f, ...ends.map(e => call(d, K, e)), ...(g.avg === 'geom' ? [] : each.flatMap(i => ends.map(e => call(i, K * X0[i] / sum, e))))];
  return [...f, ...each.flatMap(i => ends.map(e => call(i, K, e))), ...others.flatMap(j => ends.map(e => swap(j, e)))];
}

function market(r, A, corr, g) {
  const d = A.length, X0 = A.map(a => a.S0 * a.w), q = A.map(a => a.q), s = A.map(a => a.sigma), sum = X0.reduce((c, x) => c + x, 0), geom = g.avg === 'geom', share = X0.map(x => geom ? 1 / d : x / sum);
  let v = 0, drift = 0, level = geom ? 0 : log(sum);
  for (let i = 0; i < d; i++) { drift += share[i] * (r - q[i] - s[i] ** 2 / 2); if (!geom) level -= share[i] * log(X0[i]); for (let j = 0; j < d; j++) v += share[i] * s[i] * corr[i][j] * share[j] * s[j]; }
  v = max(v, 1e-12);
  return {d, r, X0, unit: sum / d, q: [...q, r - v / 2 - drift], s: [...s, sqrt(v)], corr, rho: corr.map(c => c.map(x => min(x, CLOSE))), share, level, geom};
}

// How the features of a step count the assets: 1 from the highest, -1 from the lowest, 0 as the deck does.
const ranking = g => /^(basket|range|exchange)/.test(g.kind) ? 0 : g.kind.startsWith('best') ? 1 : -1;
function ranked(way, x, who) {
  for (let i = 0; i < x.length; i++) { let j = i; if (way) for (; j > 0 && way * x[who[j - 1]] < way * x[i]; j--) who[j] = who[j - 1]; who[j] = i; }
  who[x.length] = x.length; return who;
}

export function setup({r}, assets, corr, g, {cross = true} = {}) {
  const p = plan(g, r), a = market(r, assets, corr, g), rows = table(g, a), L = cholesky(corr);
  const flat = e => Float64Array.from(rows, r => r[e]), columns = {what: flat(0), one: Int32Array.from(flat(1)), two: Int32Array.from(flat(2)), strike: flat(3), soon: flat(4), unit: flat(5), rho: Float64Array.from(a.rho.flatMap(r => [...r])), y: zeros(a.d + 1), share: Float64Array.from(a.share), q: Float64Array.from(a.q), s: Float64Array.from(a.s), level: a.level};
  return {g, p, a, rows, columns, L, P: cross ? inverted(L) : null, assets, way: ranking(g), F: rows.length, C: 2 * rows.length, phi: g.kind.endsWith('call') ? 1 : -1, notional: g.notional ?? a.unit};    // C regressors: F features, the payoff, F - 1 moves
}

// The product of powers that follows the basket from log prices x on: the weights the assets have there. They stay fixed over the step,
// so its moves are martingales too. Of a geometric basket it is the basket itself.
function standIn({a, g, columns: c}, x) {
  if (a.geom || !g.kind.startsWith('basket')) return;
  const {d, r, corr} = a; let sum = 0, v = 0, drift = 0;
  for (let i = 0; i < d; i++) sum += c.share[i] = exp(x[i]);
  c.level = log(sum);
  for (let i = 0; i < d; i++) { c.share[i] /= sum; c.level -= c.share[i] * x[i]; drift += c.share[i] * (r - c.q[i] - c.s[i] ** 2 / 2); for (let j = 0; j <= i; j++) v += (i === j ? 1 : 2) * c.share[i] * c.s[i] * corr[i][j] * c.share[j] * c.s[j]; }
  v = max(v, 1e-12); c.q[d] = r - v / 2 - drift; c.s[d] = sqrt(v);
}

function features({a, columns, p, F}, x, W, i, soon, who, out, at) {
  const t = p.t[i], long = p.t[p.n] - t, short = p.t[soon] - t, {d, r, corr} = a, {what, one, two, strike, soon: ends, unit, rho, y, share, q, s} = columns, D = exp(-r * t);
  let mean = columns.level; for (let e = 0; e < d; e++) { y[e] = x[e]; mean += share[e] * x[e]; }
  y[d] = mean;
  for (let n = 0; n < F; n++) {
    const u = who[one[n]], tau = ends[n] ? short : long; let v = 1;
    switch (what[n]) {
      case MOVE: v = W[u]; break;
      case WICK: { const w = who[two[n]]; v = k.wick2(W[u], W[w], corr[u][w] * t)[0]; break; }
      case CALL: v = D * k.mm_call(y[u], strike[n], tau, r, q[u], s[u], 1)[0]; break;
      case SWAP: { const w = who[two[n]]; v = D * k.mm_swap(y[u], y[w], tau, q[u], q[w], s[u], s[w], rho[u * d + w])[0]; break; }
      case ABOVE: v = D * k.mm_above(y[u], strike[n], tau, r, q[u], s[u])[0]; break;
    }
    out[at + n] = v * unit[n];
  }
}

// [what is paid whatever happens, whether the leg ends, what it pays when it ends or is ended]
function settle({g, p, a, phi}, i, x, o) {
  const {d} = a, D = p.disc[i];
  let low = x[0], high = x[0], sum = 0, logs = 0;
  for (let e = 0; e < d; e++) { low = min(low, x[e]); high = max(high, x[e]); sum += exp(x[e]); logs += x[e] / d; }
  low = exp(low); high = exp(high); o[0] = 0; o[1] = +(i === p.n);
  if (g.kind === 'range-accrual') { o[0] = p.paid[i] * g.notional * g.coupon * g.T / p.n * k.pay_range(low, high, g.lo, g.hi)[0]; o[2] = D * g.notional; }
  else if (g.kind === 'autocall') {
    const gain = g.coupon * p.t[i];
    if (i === p.n) o[2] = D * g.notional * k.pay_autocall(low, g.trigger, g.protect, g.K, gain)[0]; else { o[1] = +(low >= g.trigger); o[2] = D * g.notional * (1 + gain); }
  } else if (g.kind === 'exchange') o[2] = D * k.pay_option(exp(x[0]) - exp(x[1]), 0, 1)[0];
  else o[2] = D * k.pay_option(g.kind.startsWith('best') ? high : g.kind.startsWith('worst') ? low : g.avg === 'geom' ? exp(logs) : sum, g.K, phi)[0];
}

// --- paths, and the two loops over them ---

// Correlated Brownian motions W[asset][date][path]. `lift` moves every log price at the start, path by path.
export function walk({a, p, L}, dr, brownian, lift = null) {
  const z = brownian(dr, p.t, a.d), {N} = dr;
  return L.map((row, e) => {
    const W = [zeros(N)]; if (lift) for (let q = 0; q < N; q++) W[0][q] = lift(q) / a.s[e];
    for (let i = 0; i < p.n; i++) { const o = zeros(N), h = sqrt(p.t[i + 1] - p.t[i]), prev = W[i]; for (let f = 0; f <= e; f++) { const c = row[f] * h, y = z[f][i]; for (let q = 0; q < N; q++) o[q] += c * y[q]; } for (let q = 0; q < N; q++) o[q] += prev[q]; W.push(o); }
    return W;
  });
}

// One path at one date: Brownian motions and log prices, from the exact flow of the law.
function state({a, p}, W, i, q, w, x) { for (let e = 0; e < a.d; e++) { w[e] = W[e][i][q]; x[e] = log(k.asset_at(a.X0[e], a.r, a.q[e], a.s[e], p.t[i], w[e])[0]); } }

// Normal equations scaled to a unit diagonal, a small ridge, Cholesky; a feature that hardly moves is left out.
export function regress(G, b, C, N) {
  const s = zeros(C), L = zeros(C * C), y = zeros(C);
  for (let i = 0; i < C; i++) { const d = sqrt(max(G[i * C + i], 0)); s[i] = d > STILL * sqrt(N) ? 1 / d : 0; }
  for (let i = 0; i < C; i++) for (let j = 0; j <= i; j++) { let v = i === j ? 1 + RIDGE : G[i * C + j] * s[i] * s[j]; for (let e = 0; e < j; e++) v -= L[i * C + e] * L[j * C + e]; L[i * C + j] = i === j ? sqrt(v) : v / L[j * C + j]; }
  for (let i = 0; i < C; i++) { let v = s[i] * b[i]; for (let e = 0; e < i; e++) v -= L[i * C + e] * y[e]; y[i] = v / L[i * C + i]; }
  for (let i = C - 1; i >= 0; i--) { let v = y[i]; for (let e = i + 1; e < C; e++) v -= L[e * C + i] * y[e]; y[i] = v / L[i * C + i]; }
  return y.map((v, i) => v * s[i]);
}

const dot = (b, from, to, z, at) => { let s = 0; for (let e = from; e < to; e++) s += b[e] * z[at + e]; return s; };
const chosen = ({p}, i, end, stay) => p.can[i] && p.sign * (end - stay) > 0 && (p.sign < 0 || end > 0);

// The regressors of step i for one path, into Z from `at`: the features and the payoff now, then the moves of the features.
function regressors(c, W, i, q, w, x, who, next, o, Z, at, pooled) {
  const {F, way, p} = c;
  state(c, W, i, q, w, x); ranked(way, x, who); standIn(c, x); features(c, x, w, i, i + 1, who, Z, at);
  if (i) settle(c, i, x, o); else o[0] = o[1] = o[2] = 0;
  Z[at + F] = p.can[i] && !o[1] ? o[2] / c.notional : 0;
  state(c, W, i + 1, q, w, x); features(c, x, w, i + 1, i + 1, who, next, 0);
  for (let e = 1; e < F; e++) Z[at + F + e] = next[e] - Z[at + e];
  if (!i && !pooled) for (let e = 1; e < F; e++) Z[at + e] = 0;    // every path starts from the same prices
}

export function fit(c, W, pooled = false) {
  const {p, a, F, C} = c, N = W[0][0].length, V = zeros(N), Z = zeros(4 * C), w = zeros(a.d), x = zeros(a.d), who = new Int32Array(a.d + 1), next = zeros(F), o = zeros(3), beta = [];
  for (let q = 0; q < N; q++) { state(c, W, p.n, q, w, x); settle(c, p.n, x, o); V[q] = o[0] + o[2]; }
  const all = zeros(N * C), told = zeros(3 * N);
  for (let i = p.n - 1; i >= 0; i--) {
    const G = zeros(C * C), b = zeros(C);
    for (let q = 0; q < N; q++) { regressors(c, W, i, q, w, x, who, next, o, all, q * C, pooled); told.set(o, 3 * q); }
    for (let q = 0; q < N; q += 4) {    // four paths at a time
      for (let j = 0; j < 4; j++) for (let e = 0; e < C; e++) Z[j * C + e] = told[3 * (q + j) + 1] ? 0 : all[(q + j) * C + e];
      for (let e = 0; e < C; e++) {
        const z0 = Z[e], z1 = Z[C + e], z2 = Z[2 * C + e], z3 = Z[3 * C + e], row = e * C;
        b[e] += z0 * V[q] + z1 * V[q + 1] + z2 * V[q + 2] + z3 * V[q + 3];
        for (let f = 0; f <= e; f++) G[row + f] += z0 * Z[f] + z1 * Z[C + f] + z2 * Z[2 * C + f] + z3 * Z[3 * C + f];
      }
    }
    const B = beta[i] = regress(G, b, C, N);
    for (let q = 0; q < N; q++) {
      const flow = told[3 * q], end = told[3 * q + 2], stop = told[3 * q + 1] || chosen(c, i, end, dot(B, 0, F + 1, all, q * C));
      V[q] = flow + (stop ? end : V[q] - dot(B, F + 1, C, all, q * C));
    }
  }
  return beta;
}

// Where each Greek's sum is kept: slopes, then curvatures and then volatilities and correlations of the pairs i >= j.
export const pairs = d => Array.from({length: d}, (_, i) => Array.from({length: i + 1}, (_, j) => [i, j])).flat();
export const counted = (c, greeks) => !greeks || !c.P ? 0 : greeks === 'slope' ? c.a.d : c.a.d + 2 * pairs(c.a.d).length;

// Follow the rule along fresh paths. Per path: what it pays less the hedge, the best with hindsight less the hedge, and what it pays.
// Per replicate: sums of what the hedge leaves over times the Malliavin weights.
export function run(c, beta, W, greeks = 'all', pooled = false) {
  const {p, a, F, C, P} = c, {d, s} = a, {n, sign, can} = p, N = W[0][0].length, H = counted(c, greeks), pq = pairs(d), full = greeks === 'all', dt = p.t.slice(1).map((t, i) => t - p.t[i]);
  const got = zeros(N), best = zeros(N), paid = zeros(N), sums = zeros(REPS * H), w = zeros(d), x = zeros(d), who = new Int32Array(d + 1), next = zeros(F), o = zeros(3), Z = zeros(C), dM = zeros(n), dw = zeros(d), u = zeros(d);
  for (let q = 0; q < N; q++) {
    let flows = 0, M = 0, U = -Infinity, value = 0, hedge = 0, life = 0, base = 0, open = true;    // life: the date it ends, or 0 before then
    for (let i = 0; i <= n; i++) {
      if (i < n) regressors(c, W, i, q, w, x, who, next, o, Z, 0, pooled); else { state(c, W, n, q, w, x); settle(c, n, x, o); }
      flows += o[0];
      if (open && (o[1] || can[i])) U = max(U, sign * (flows + o[2] - M));
      if (o[1]) open = false;
      if (i === 0) base = dot(beta[0], 0, F + 1, Z, 0);
      else if (!life && (o[1] || chosen(c, i, o[2], dot(beta[i], 0, F + 1, Z, 0)))) { value = flows + o[2]; hedge = M; life = i; }
      if (!open) break;
      M += dM[i] = dot(beta[i], F + 1, C, Z, 0);
    }
    paid[q] = value; got[q] = value - hedge; best[q] = sign * U;
    if (!H) continue;
    const at = Math.trunc(q / (N / REPS)) * H, left = got[q] - base;
    for (let i = 0; i < (full ? life : 1); i++) {
      const h = sqrt(dt[i]);
      for (let e = 0; e < d; e++) dw[e] = (W[e][i + 1][q] - W[e][i][q]) / h;
      for (let e = 0; e < d; e++) { let v = 0; for (let f = 0; f < d; f++) v += P[e][f] * dw[f]; u[e] = v; }
      if (!i) for (let m = 0; m < (full ? pq.length : d); m++) {
        const [e, f] = full ? pq[m] : [m, m], y = k.mal_first(0, 0, s[e], s[f], s[e], s[f], dt[0], dw[e], dw[f], u[e], u[f], P[e][e], P[e][f], P[f][f]);
        if (e === f) sums[at + e] += left * y[1];
        if (full) sums[at + d + m] += left * y[e === f ? 2 : 3];
      }
      if (full) for (let m = 0; m < pq.length; m++) {
        const [e, f] = pq[m], y = e === f ? k.mal_sigma(0, 0, s[e], s[e], s[e], s[e], dt[i], dw[e], dw[e], u[e], 0, P[e][e], 0, 0)[1] : k.mal_corr(0, u[e], u[f], P[e][e], P[e][f], P[f][f])[1];
        sums[at + d + pq.length + m] += (left + dM[i]) * y;
      }
    }
  }
  return {got, best, paid, sums};
}

// --- the answer ---

// Slope and curvature of the hedge at the start, in the log prices x: beta times its features, which are formulas.
function hedgeGreeks({a, rows, p, way, F}, beta, x) {
  const {d, r, q, s, share, rho} = a, g = zeros(d), H = g.map ? Array.from({length: d}, () => zeros(d)) : null, who = ranked(way, x, new Int32Array(d + 1)), y = [...x, x.reduce((c, v, e) => c + share[e] * v, a.level)];
  const lean = [...x].map((_, i) => Float64Array.from(x, (_, j) => +(i === j))); lean.push(Float64Array.from(share));
  for (let n = 1; n < rows.length; n++) {
    const [what, i_, j_, K, e, unit] = rows[n], i = who[i_], j = who[j_], tau = e ? p.t[1] : p.t[p.n], b = beta[F + n] * unit;
    let first = [0, 0], second = [0, 0, 0];
    if (what === MOVE) first = [1 / s[i], 0]; else if (what === WICK) { const w = m => (x[m] - log(a.X0[m])) / s[m], o = k.wick2_d(w(i), w(j), 0); first = [o[1] / s[i], o[2] / s[j]]; second = [0, o[3] / (s[i] * s[j]), 0]; }
    else if (what === SWAP) { const o = k.mm_swap_d(y[i], y[j], tau, q[i], q[j], s[i], s[j], rho[i][j]); first = [o[1], o[2]]; second = [o[3], o[4], o[5]]; }
    else { const o = what === CALL ? k.mm_call_d(y[i], K, tau, r, q[i], s[i], 1) : k.mm_above_d(y[i], K, tau, r, q[i], s[i]); first = [o[1], 0]; second = [o[2], 0, 0]; }
    const u = lean[i], v = lean[j];
    for (let l = 0; l < d; l++) { g[l] += b * (first[0] * u[l] + first[1] * v[l]); for (let m = 0; m < d; m++) H[l][m] += b * (second[0] * u[l] * u[m] + second[1] * (u[l] * v[m] + v[l] * u[m]) + second[2] * v[l] * v[m]); }
  }
  return [g, H];
}

const spread = v => { let m = 0, s = 0; for (const a of v) m += a / v.length; for (const a of v) s += (a - m) ** 2; return [m, sqrt(s / (v.length - 1) / v.length)]; };
const replicated = y => { const o = zeros(REPS), n = y.length / REPS; for (let p = 0; p < y.length; p++) o[Math.trunc(p / n)] += y[p] / n; return spread(o); };

export function answer(c, beta, {got, best, paid, sums}, greeks = 'all', lift = 0) {
  const {p, a, assets} = c, {d} = a, N = got.length, [PV, se] = replicated(got), out = {PV, se, y: paid};
  if (p.can.some(Boolean)) { const [v, e] = replicated(best), [lo, hi] = p.sign > 0 ? [[PV, se], [v, e]] : [[v, e], [PV, se]]; Object.assign(out, {lower: lo[0], lower_se: lo[1], upper: hi[0], upper_se: hi[1]}); }
  const H = counted(c, greeks);
  if (!H) return out;
  const S = assets.map(x => x.S0 * exp(lift)), sum = m => spread(Array.from({length: REPS}, (_, r) => sums[r * H + m] / (N / REPS))), [g, curve] = hedgeGreeks(c, beta[0], a.X0.map(x => log(x) + lift));
  const slope = Array.from(g, (v, i) => { const [m, e] = sum(i); return [v + m, e]; });
  slope.forEach(([v, e], i) => { out['Delta' + (i + 1)] = v / S[i]; out[`Delta${i + 1}_se`] = e / S[i]; });
  if (greeks !== 'all') return out;
  const count = d * (d + 1) / 2, spot = (i, j) => { const l = max(i, j); return l * (l + 1) / 2 + min(i, j); }, square = f => S.map((_, i) => S.map((_, j) => f(i, j))), many = Array.from({length: 2 * count}, (_, m) => sum(d + m));
  out.cross = {Delta: slope.map(([v], i) => v / S[i]), Delta_se: slope.map(([, e], i) => e / S[i]), Vega: S.map((_, i) => many[count + spot(i, i)][0]), Vega_se: S.map((_, i) => many[count + spot(i, i)][1]),
    Gamma: square((i, j) => (curve[i][j] + many[spot(i, j)][0] - (i === j ? slope[i][0] : 0)) / (S[i] * S[j])), Gamma_se: square((i, j) => many[spot(i, j)][1] / (S[i] * S[j])),
    Corr: square((i, j) => i === j ? 0 : many[count + spot(i, j)][0]), Corr_se: square((i, j) => i === j ? 0 : many[count + spot(i, j)][1])};
  return out;
}

// One leg in float64. `tools` are Draws and brownian of finance.mjs.
export function priceLeg(m, assets, corr, g, paths, seed, {Draws, brownian}) {
  const c = setup(m, assets, corr, g), beta = fit(c, walk(c, new Draws(min(paths, FIT_PATHS), seed + FIT_SEED), brownian));
  return answer(c, beta, run(c, beta, walk(c, new Draws(paths, seed), brownian)));
}

// The value and Delta of a leg as every asset moves together by the factors `by`: one rule for them all, fitted on starts from the
// first to the last, then followed from each on the same few paths.
export function curve(m, assets, corr, g, by, paths, seed, {Draws, brownian}) {
  const c = setup(m, assets, corr, g), most = min(8 * paths, 16384), lo = log(by[0]), hi = log(by.at(-1)), beta = fit(c, walk(c, new Draws(most, seed + FIT_SEED), brownian, q => lo + (hi - lo) * (q * 0.6180339887498949 % 1)), true), dr = new Draws(paths, seed);
  return by.map(f => answer(c, beta, run(c, beta, walk(c, dr, brownian, () => log(f)), 'slope', true), 'slope', log(f)));
}
