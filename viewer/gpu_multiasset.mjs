// The engine of multiasset.mjs on WebGPU, in float32: the same paths, features and regressions. Per leg:
//   the fitting paths; the normal equations of every date; all of them factorized at once by Cholesky's method, a workgroup to a date;
//   then, from the last date to the first, right-hand side, triangular solves, and each path's value; then the rule, the dual bound and
//   the Malliavin weights along fresh paths. Means and standard errors are taken from its sums in float64 (answer in multiasset.mjs).
import wgsl from './stochastic.wgsl.mjs';
import {SOBOL, ERFC} from './tables.mjs';
import {RANDOM, f, bridgeTables, Mismatch, REPLAYED, STRAY} from './gpu.mjs';
import {Few, brownian} from './finance.mjs';
import {setup, answer, run, walk, counted, pairs, RIDGE, STILL, FIT_PATHS, FIT_SEED, REPS} from './multiasset.mjs';

const array = (name, v) => `var<private> ${name}: array<f32, ${v.length}> = array<f32, ${v.length}>(${v.map(f)});`;
const ROUNDS = 3;    // of each solve, all but the first on what the last left over
const gcd = (a, b) => b ? gcd(b, a % b) : a;

const SETTLE = {    // flow, whether the leg ends, and what it pays when it ends; dates[i] is (t, discount, discount of the coupon, choice?)
  'range-accrual': ({g, p}) => `o.x = t.z * ${f(g.notional * g.coupon * g.T / p.n)} * pay_range(low, high, ${f(g.lo)}, ${f(g.hi)})[0]; o.z = t.y * ${f(g.notional)};`,
  autocall: ({g}) => `let gain = ${f(g.coupon)} * t.x;
  if (i == N) { o.z = t.y * ${f(g.notional)} * pay_autocall(low, ${[g.trigger, g.protect, g.K].map(f)}, gain)[0]; } else { o.y = f32(low >= ${f(g.trigger)}); o.z = t.y * ${f(g.notional)} * (1.0 + gain); }`,
  exchange: () => 'o.z = t.y * pay_option(exp(x[0]) - exp(x[1]), 0.0, 1.0)[0];',
};
const level = g => g.kind.startsWith('best') ? 'high' : g.kind.startsWith('worst') ? 'low' : g.avg === 'geom' ? 'exp(logs)' : 'sum';

const shader = (c, paths, chunk, H) => { const {g, p, a, L, P, F, C, way} = c, {d} = a, n = p.n, flat = m => m.flatMap(r => [...r]), pq = pairs(d), Q = pq.length; return `
struct Params { seed: u32, first: u32, half: u32, date: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> sobol: array<u32>;
@group(0) @binding(2) var<storage, read> order: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> facts: array<vec4<f32>>;    // the dates, then two for each feature
@group(0) @binding(5) var<storage, read_write> walked: array<f32>;    // [date][asset][path]
@group(0) @binding(6) var<storage, read_write> Zs: array<f32>;    // [regressor][path], and after the regressors what they are to explain
@group(0) @binding(7) var<storage, read_write> told: array<vec4<f32>>;    // flow, ends?, pays, value one date later
@group(0) @binding(8) var<storage, read_write> G: array<f32>;    // [date][row][column]: normal equations, then their Cholesky factors
@group(0) @binding(9) var<storage, read_write> beta: array<f32>;    // [date][regressor], then the scales of the regressors
@group(0) @binding(10) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(11) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> sums: array<f32>;
const N = ${n}u; const D = ${d}u; const F = ${F}u; const C = ${C}u; const NF = ${paths}u; const RIDGE = ${f(RIDGE)}; const SIGN = ${f(p.sign)};
const ERFC = array<f32, 14>(${Array.from(ERFC.slice(0, 14), f)});
${RANDOM}${wgsl}
${array('X0', a.X0)} ${array('Qs', a.q)} ${array('Ss', a.s)} ${array('SHARE', a.share)} var<private> LEVEL: f32 = ${f(a.level)};
${array('CORR', flat(a.corr))} ${array('RHO', flat(a.rho))} ${array('LOW', flat(L))} ${array('INV', P ? flat(P) : [0])}
var<private> W: array<f32, ${d * (n + 1)}>; var<private> w: array<f32, ${d}>; var<private> x: array<f32, ${d + 1}>; var<private> who: array<u32, ${d + 1}>;
var<private> Z: array<f32, ${C}>; var<private> ft: array<f32, ${F}>;

fn draw(path: u32) {    // independent Brownian motions on every date
  rep = path / (2u * P.half); let j = path % (2u * P.half); flip = j >= P.half; pt = j % P.half;
  for (var e = 0u; e < D; e++) { W[e] = 0.0; }
  for (var l = 0u; l < N; l++) {
    let o = order[l]; let u = weight[l].x; let s = weight[l].y;
    for (var e = 0u; e < D; e++) { let y = s * normal(l * D + e); if (l == 0u) { W[N * D + e] = y; } else { W[o.x * D + e] = (1.0 - u) * W[o.y * D + e] + u * W[o.z * D + e] + y; } }
  }
}
// The correlated ones on date i. W itself is never rewritten: Metal's compiler has lost a store that did.
fn motion(i: u32) { for (var e = 0u; e < D; e++) { var y = 0.0; for (var c = 0u; c <= e; c++) { y += LOW[e * D + c] * W[i * D + c]; } w[e] = y; } }
fn price_at(t: f32) {    // log prices, the stand-in for the basket last
  var y = LEVEL;
  for (var e = 0u; e < D; e++) { x[e] = log(asset_at(X0[e], ${f(a.r)}, Qs[e], Ss[e], t, w[e])[0]); y += SHARE[e] * x[e]; }
  x[D] = y;
}
fn stand_in() {${g.kind.startsWith('basket') && g.avg !== 'geom' ? `    // the basket's follower from here on, as in multiasset.mjs
  var sum = 0.0; var v = 0.0; var drift = 0.0;
  for (var i = 0u; i < D; i++) { SHARE[i] = exp(x[i]); sum += SHARE[i]; }
  LEVEL = log(sum);
  for (var i = 0u; i < D; i++) {
    SHARE[i] /= sum; LEVEL -= SHARE[i] * x[i]; drift += SHARE[i] * (${f(a.r)} - Qs[i] - 0.5 * Ss[i] * Ss[i]);
    for (var j = 0u; j <= i; j++) { v += select(2.0, 1.0, i == j) * SHARE[i] * Ss[i] * CORR[i * D + j] * SHARE[j] * Ss[j]; }
  }
  v = max(v, 1e-12); Qs[D] = ${f(a.r)} - 0.5 * v - drift; Ss[D] = sqrt(v); x[D] = log(sum);` : ''}
}
fn rank() { for (var i = 0u; i < D; i++) { var j = i; ${way ? `while (j > 0u) { if (!(${f(way)} * x[who[j - 1u]] < ${f(way)} * x[i])) { break; } who[j] = who[j - 1u]; j--; }` : ''} who[j] = i; } who[D] = D; }
fn features(i: u32, soon: u32) {
  let t = facts[i].x; let disc = facts[i].y; let r = ${f(a.r)};
  for (var n = 0u; n < F; n++) {
    let h = facts[N + 1u + 2u * n]; let c = facts[N + 2u + 2u * n]; let u = who[u32(h.y)]; let v = who[u32(h.z)];
    let tau = select(facts[N].x, facts[soon].x, h.w > 0.5) - t; var y = 1.0;
    switch u32(h.x) {
      case 1u: { y = w[u]; }
      case 2u: { y = wick2(w[u], w[v], CORR[u * D + v] * t)[0]; }
      case 3u: { y = disc * mm_call(x[u], c.x, tau, r, Qs[u], Ss[u], 1.0)[0]; }
      case 4u: { y = disc * mm_swap(x[u], x[v], tau, Qs[u], Qs[v], Ss[u], Ss[v], RHO[u * D + v])[0]; }
      case 5u: { y = disc * mm_above(x[u], c.x, tau, r, Qs[u], Ss[u])[0]; }
      default: {}
    }
    ft[n] = y * c.y;
  }
}
fn settle(i: u32) -> vec4<f32> {
  let t = facts[i]; var o = vec4<f32>(0.0, f32(i == N), 0.0, 0.0); var l = x[0]; var h = x[0]; var sum = 0.0; var logs = 0.0;
  for (var e = 0u; e < D; e++) { l = min(l, x[e]); h = max(h, x[e]); sum += exp(x[e]); logs += x[e] / f32(D); }
  let low = exp(l); let high = exp(h);
  ${(SETTLE[g.kind] ?? (() => `o.z = t.y * pay_option(${level(g)}, ${f(g.K)}, ${f(c.phi)})[0];`))(c)}
  return o;
}
fn chosen(i: u32, end: f32, stay: f32) -> bool { return facts[i].w > 0.5 && SIGN * (end - stay) > 0.0 && (SIGN < 0.0 || end > 0.0); }
// The regressors of step i, once w holds the motions of its start: the features and the payoff now, then the moves of the features.
fn regressors(i: u32) -> vec4<f32> {
  price_at(facts[i].x); rank(); stand_in(); features(i, i + 1u);
  var o = vec4<f32>(0.0); if (i > 0u) { o = settle(i); }
  for (var n = 0u; n < F; n++) { Z[n] = select(ft[n], 0.0, i == 0u && n > 0u); if (n > 0u) { Z[F + n] = -ft[n]; } }
  Z[F] = select(0.0, o.z / ${f(c.notional)}, facts[i].w > 0.5 && o.y < 0.5);
  return o;
}
fn moves(i: u32) { price_at(facts[i + 1u].x); features(i + 1u, i + 1u); for (var n = 1u; n < F; n++) { Z[F + n] += ft[n]; } }

// --- the rule and its hedge ---
@compute @workgroup_size(64) fn start(@builtin(global_invocation_id) id: vec3<u32>) {
  let q = id.x; if (q >= NF) { return; } draw(q);
  for (var i = 0u; i <= N; i++) { motion(i); for (var e = 0u; e < D; e++) { walked[(i * D + e) * NF + q] = w[e]; } }
  price_at(facts[N].x); let o = settle(N); told[q] = vec4<f32>(0.0, 0.0, 0.0, o.x + o.z);
}
@compute @workgroup_size(64) fn look(@builtin(global_invocation_id) id: vec3<u32>) {
  let q = id.x; if (q >= NF) { return; } let i = P.date;
  for (var e = 0u; e < D; e++) { w[e] = walked[(i * D + e) * NF + q]; } let o = regressors(i);
  for (var e = 0u; e < D; e++) { w[e] = walked[((i + 1u) * D + e) * NF + q]; } moves(i);
  told[q] = vec4<f32>(o.xyz, told[q].w);
  for (var n = 0u; n < C; n++) { Zs[n * NF + q] = select(Z[n], 0.0, o.y > 0.5); } Zs[C * NF + q] = select(told[q].w, 0.0, o.y > 0.5);
}
var<workgroup> part: array<f32, 64>;
fn gather() -> f32 { for (var s = 32u; s > 0u; s = s >> 1u) { for (var j = 0u; j < s; j++) { part[j] += part[j + s]; } } return part[0]; }
@compute @workgroup_size(64) fn gram(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) l: u32) {    // one entry of X'X
  var a = u32((sqrt(8.0 * f32(id.x) + 1.0) - 1.0) / 2.0); if (a * (a + 1u) / 2u > id.x) { a--; } if ((a + 1u) * (a + 2u) / 2u <= id.x) { a++; }
  let b = id.x - a * (a + 1u) / 2u; let each = NF / 64u; let from_ = l * each; var s = 0.0;
  for (var q = from_; q < from_ + each; q += 16u) { var few = 0.0; for (var e = q; e < min(q + 16u, from_ + each); e++) { few += Zs[a * NF + e] * Zs[b * NF + e]; } s += few; }
  part[l] = s; workgroupBarrier(); if (l == 0u) { G[(P.date * C + a) * C + b] = gather(); }
}
@compute @workgroup_size(64) fn factor(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) l: u32) {    // every date at once
  let at = id.x * C * C; let sc = (N + id.x) * C;
  for (var i = l; i < C; i += 64u) { let v = sqrt(max(G[at + i * C + i], 0.0)); beta[sc + i] = select(0.0, 1.0 / max(v, 1e-30), v > ${f(STILL * Math.sqrt(paths))}); }
  storageBarrier();
  for (var i = l; i < C; i += 64u) { for (var j = 0u; j < i; j++) { G[at + i * C + j] *= beta[sc + i] * beta[sc + j]; } G[at + i * C + i] = 1.0 + RIDGE; }
  storageBarrier();
  for (var j = 0u; j < C; j++) {
    if (l == j % 64u) { var v = G[at + j * C + j]; for (var e = 0u; e < j; e++) { let y = G[at + j * C + e]; v -= y * y; } if (!(v > 0.5 * RIDGE)) { v = 1.0; beta[sc + j] = -1.0; } G[at + j * C + j] = sqrt(v); }    // no pivot is below the ridge, but for rounding: a scale of -1 says so
    storageBarrier();
    for (var i = l; i < C; i += 64u) { if (i > j) { var v = G[at + i * C + j]; for (var e = 0u; e < j; e++) { v -= G[at + i * C + e] * G[at + j * C + e]; } G[at + i * C + j] = v / G[at + j * C + j]; } }
    storageBarrier();
  }
}
@compute @workgroup_size(64) fn right(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) l: u32) {
  let each = NF / 64u; let from_ = l * each; var s = 0.0;
  for (var q = from_; q < from_ + each; q += 16u) { var few = 0.0; for (var e = q; e < min(q + 16u, from_ + each); e++) { few += Zs[id.x * NF + e] * Zs[C * NF + e]; } s += few; }
  part[l] = s; workgroupBarrier(); if (l == 0u) { rhs[id.x] = gather(); }
}
@compute @workgroup_size(1) fn solve() {
  let at = P.date * C * C; let sc = (N + P.date) * C; let to = P.date * C;
  for (var i = 0u; i < C; i++) { let s = beta[sc + i]; var v = s * rhs[i]; if (s > 0.0) { v -= RIDGE * beta[to + i] / s; } for (var e = 0u; e < i; e++) { v -= G[at + i * C + e] * rhs[e]; } rhs[i] = v / G[at + i * C + i]; }
  for (var i = C; i > 0u; i--) { var v = rhs[i - 1u]; for (var e = i; e < C; e++) { v -= G[at + e * C + i - 1u] * rhs[e]; } rhs[i - 1u] = v / G[at + (i - 1u) * C + i - 1u]; }
  for (var i = 0u; i < C; i++) { beta[to + i] += beta[sc + i] * rhs[i]; }
}
@compute @workgroup_size(64) fn left_over(@builtin(global_invocation_id) id: vec3<u32>) {    // what float32's first answer misses, for a second solve
  let q = id.x; if (q >= NF || told[q].y > 0.5) { return; } var v = told[q].w;
  for (var n = 0u; n < C; n++) { v -= beta[P.date * C + n] * Zs[n * NF + q]; } Zs[C * NF + q] = v;
}
@compute @workgroup_size(64) fn back(@builtin(global_invocation_id) id: vec3<u32>) {
  let q = id.x; if (q >= NF) { return; } let o = told[q]; let sc = P.date * C; var stay = 0.0; var hedge = 0.0;
  for (var n = 0u; n <= F; n++) { stay += beta[sc + n] * Zs[n * NF + q]; } for (var n = F + 1u; n < C; n++) { hedge += beta[sc + n] * Zs[n * NF + q]; }
  told[q].w = o.x + select(o.w - hedge, o.z, o.y > 0.5 || chosen(P.date, o.z, stay));
}

// --- the rule on fresh paths, the dual, and the weights ---
@compute @workgroup_size(16) fn follow(@builtin(global_invocation_id) id: vec3<u32>) {
  let block = P.first + id.x; if (block * ${chunk}u >= P.date) { return; }    // here date holds the number of paths
  var S: array<f32, ${Math.max(H, 1)}>; var dM: array<f32, ${n}>; var u: array<f32, ${d}>; var dw: array<f32, ${d}>;
  for (var q = block * ${chunk}u; q < (block + 1u) * ${chunk}u; q++) {
    draw(q); var flows = 0.0; var M = 0.0; var U = -1e30; var value = 0.0; var hedge = 0.0; var life = 0u;
    for (var i = 0u; i <= N; i++) {
      motion(i); var o: vec4<f32>;
      if (i < N) { o = regressors(i); } else { price_at(facts[N].x); o = settle(N); }
      flows += o.x; let ends = o.y > 0.5;
      if (i > 0u && (ends || facts[i].w > 0.5)) { U = max(U, SIGN * (flows + o.z - M)); }
      if (i > 0u && life == 0u) { var stay = 0.0; for (var n = 0u; n <= F && i < N; n++) { stay += beta[i * C + n] * Z[n]; } if (ends || chosen(i, o.z, stay)) { value = flows + o.z; hedge = M; life = i; } }
      if (ends) { break; }
      motion(i + 1u); moves(i);
      var step = 0.0; for (var n = F + 1u; n < C; n++) { step += beta[i * C + n] * Z[n]; } dM[i] = step; M += step;
    }
    out[q] = vec4<f32>(value - hedge, SIGN * U, value, 0.0);
    ${H ? `let left = value - hedge - beta[0];
    for (var i = 0u; i < life; i++) {
      let dt = weight[i].z;
      for (var e = 0u; e < D; e++) { var v = 0.0; for (var c = 0u; c <= e; c++) { v += LOW[e * D + c] * (W[(i + 1u) * D + c] - W[i * D + c]); } dw[e] = v * weight[i].w; }
      for (var e = 0u; e < D; e++) { var v = 0.0; for (var j = 0u; j < D; j++) { v += INV[e * D + j] * dw[j]; } u[e] = v; }
      var m = 0u;
      for (var e = 0u; e < D; e++) { for (var j = 0u; j <= e; j++) {
        let Pee = INV[e * D + e]; let Pej = INV[e * D + j]; let Pjj = INV[j * D + j];
        if (i == 0u) { let y = mal_first(0.0, 0.0, Ss[e], Ss[j], Ss[e], Ss[j], dt, dw[e], dw[j], u[e], u[j], Pee, Pej, Pjj); if (e == j) { S[e] += left * y[1]; } S[D + m] += left * select(y[3], y[2], e == j); }
        var y = 0.0; if (e == j) { y = mal_sigma(0.0, 0.0, Ss[e], Ss[e], Ss[e], Ss[e], dt, dw[e], dw[e], u[e], 0.0, Pee, 0.0, 0.0)[1]; } else { y = mal_corr(0.0, u[e], u[j], Pee, Pej, Pjj)[1]; }
        S[D + ${Q}u + m] += (left + dM[i]) * y; m++;
      } }
    }` : ''}
  }
  ${H ? `for (var m = 0u; m < ${H}u; m++) { sums[block * ${H}u + m] = S[m]; }` : ''}
}`; };

// Replays some blocks of the last pass in float64, by the rule WebGPU found: a poor rule only widens the bounds, but a fault in this pass
// gives a wrong price. Paths must agree, and so must the sums behind each kind of Greek in most of the blocks.
const OFF = 2e-4, GREEK_OFF = 1e-2;    // of the notional or of what the path pays; of the largest sum of its kind
function audit(c, beta, o, s, {paths, seed, chunk, blocks, H}) {
  const {a: {d}, notional} = c, few = Math.min(blocks, Math.ceil(REPLAYED / chunk)), Q = pairs(d).length, kinds = H ? [[0, d], [d, d + Q], [d + Q, H]] : [];
  let stray = 0, skew = 0;
  for (let i = 0; i < few; i++) {
    const b = Math.floor((i + 0.5) * blocks / few), chosen = Array.from({length: chunk}, (_, j) => b * chunk + j), {got, best, paid, sums} = run(c, beta, walk(c, new Few(paths, seed, chosen), brownian));
    chosen.forEach((q, j) => { const near = (x, y) => Math.abs(x - y) <= OFF * Math.max(notional, Math.abs(y)); if (!near(o[4 * q], got[j]) || !near(o[4 * q + 1], best[j]) || !near(o[4 * q + 2], paid[j])) stray++; });
    const want = Float64Array.from({length: H}, (_, h) => { let v = 0; for (let r = h; r < sums.length; r += H) v += sums[r]; return v; });
    if (!kinds.every(([from, to]) => { const most = want.subarray(from, to).reduce((m, v) => Math.max(m, Math.abs(v)), 1e-4 * notional); return want.subarray(from, to).every((v, h) => Math.abs(s[b * H + from + h] - v) <= GREEK_OFF * most); })) skew++;
  }
  if (stray > STRAY * few * chunk) throw new Mismatch(`${stray} of ${few * chunk} paths replayed in float64 came out different`);
  if (skew > few / 2) throw new Mismatch(`the Greeks of ${skew * chunk} of ${few * chunk} paths replayed in float64 came out different`);
}

const USES = {start: [0, 1, 2, 3, 4, 5, 7], look: [0, 4, 5, 6, 7], gram: [0, 6, 8], factor: [8, 9], right: [6, 10], solve: [0, 8, 9, 10], left_over: [0, 6, 7, 9], back: [0, 4, 6, 7, 9], follow: [0, 1, 2, 3, 4, 9, 11]};

export async function priceLegOnGpu(device, m, assets, corr, g, paths, seed) {
  const c = setup(m, assets, corr, g), {p, F, C, rows} = c, {n} = p, d = assets.length, H = counted(c, 'all'), NF = Math.min(paths, FIT_PATHS), chunk = gcd(64, paths / REPS), made = [], U = GPUBufferUsage;
  const buffer = (size, usage = U.STORAGE | U.COPY_DST | U.COPY_SRC) => { const b = device.createBuffer({size: Math.max(size, 16), usage}); made.push(b); return b; };
  const upload = data => { const b = buffer(data.byteLength); device.queue.writeBuffer(b, 0, data); return b; };
  const facts = new Float32Array(4 * (n + 1 + 2 * F)), {order, weight} = bridgeTables(p.t);
  p.t.forEach((t, i) => facts.set([t, p.disc[i], p.paid[i], +p.can[i]], 4 * i));
  rows.forEach(([what, i, j, K, e, unit], r) => facts.set([what, i, j, e, K, unit], 4 * (n + 1 + 2 * r)));
  device.pushErrorScope('validation'); device.pushErrorScope('out-of-memory');
  try {
    const module = device.createShaderModule({code: shader(c, NF, chunk, H)}), names = Object.keys(USES), blocks = paths / chunk, few = 256, batches = Math.ceil(blocks / few);
    const pipes = Object.fromEntries(await Promise.all(names.map(async name => [name, await device.createComputePipelineAsync({layout: 'auto', compute: {module, entryPoint: name}})])));
    const params = buffer(256 * (n + batches), U.UNIFORM | U.COPY_DST), said = new Uint32Array(64 * (n + batches));
    for (let i = 0; i < n; i++) said.set([seed + FIT_SEED, 0, NF / (2 * REPS), i], 64 * i);
    for (let b = 0; b < batches; b++) said.set([seed, b * few, paths / (2 * REPS), paths], 64 * (n + b));
    device.queue.writeBuffer(params, 0, said);
    const store = [null, ...[SOBOL, order, weight, facts].map(upload), buffer(4 * NF * d * (n + 1)), buffer(4 * NF * (C + 1)), buffer(16 * NF), buffer(4 * n * C * C), buffer(8 * n * C), buffer(4 * C), buffer(16 * paths), buffer(4 * blocks * H)];
    const bound = (name, slot) => device.createBindGroup({layout: pipes[name].getBindGroupLayout(0), entries: [...USES[name], ...(name === 'follow' && H ? [12] : [])].map(binding => ({binding, resource: binding ? {buffer: store[binding]} : {buffer: params, offset: 256 * slot, size: 16}}))});
    const send = work => { const enc = device.createCommandEncoder(), pass = enc.beginComputePass(); for (const [name, slot, count] of work) { pass.setPipeline(pipes[name]); pass.setBindGroup(0, bound(name, slot)); pass.dispatchWorkgroups(count); } pass.end(); device.queue.submit([enc.finish()]); };
    const all = Math.ceil(NF / 64), dates = Array.from({length: n}, (_, i) => i);
    send([['start', 0, all]]);
    for (const i of dates) send([['look', i, all], ['gram', i, C * (C + 1) / 2]]);
    send([['factor', 0, n]]);
    for (const i of dates.reverse()) send([...(i || n > 1 ? [['look', i, all]] : []), ...Array(ROUNDS).fill([['right', i, C], ['solve', i, 1], ['left_over', i, all]]).flat(), ['back', i, all]]);
    for (let b = 0; b < batches; b++) send([['follow', n + b, Math.ceil(Math.min(few, blocks - b * few) / 16)]]);
    const read = async (b, size) => { const to = buffer(size, U.MAP_READ | U.COPY_DST), enc = device.createCommandEncoder(); enc.copyBufferToBuffer(b, 0, to, 0, size); device.queue.submit([enc.finish()]); await to.mapAsync(GPUMapMode.READ); const v = new Float32Array(to.getMappedRange().slice(0)); to.unmap(); return v; };
    const [B, o, s] = await Promise.all([read(store[9], 8 * n * C), read(store[11], 16 * paths), H ? read(store[12], 4 * blocks * H) : []]);
    if (B.subarray(n * C).some(v => v < 0)) throw new Error('normal equations too close to singular for float32');
    const column = e => Float64Array.from({length: paths}, (_, q) => o[4 * q + e]), sums = new Float64Array(REPS * H), beta = dates.sort((x, y) => x - y).map(i => Float64Array.from(B.subarray(i * C, (i + 1) * C)));
    for (let b = 0; b < blocks; b++) for (let e = 0, r = Math.trunc(b * REPS / blocks); e < H; e++) sums[r * H + e] += s[b * H + e];
    audit(c, beta, o, s, {paths, seed, chunk, blocks, H});
    const got = answer(c, beta, {got: column(0), best: column(1), paid: column(2), sums});
    if (![got.PV, got.lower ?? 0, got.upper ?? 0].every(Number.isFinite)) throw new Error('not a number in float32');
    return got;
  } finally {
    const errors = await Promise.all([device.popErrorScope(), device.popErrorScope()]), bad = errors.find(Boolean);
    made.forEach(b => b.destroy());
    if (bad) throw new Error(bad.message);
  }
}
