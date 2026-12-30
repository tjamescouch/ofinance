// Paths on WebGPU: the same random numbers as Draws in finance.mjs, stepped by the kernels of sel/stochastic.sel in float32.
// Only paths come from here. Payoffs, means and tail quantiles are taken from them in float64 (ensemble in finance.mjs).
import wgsl from './stochastic.wgsl.mjs';
import {SOBOL, ERFC} from './tables.mjs';
import {REPS, Few, bridge, cholesky, cevTable, paths as walked} from './finance.mjs';
import {merton_comp, kou_comp, hw_shift} from './stochastic.sel.mjs';

export const f = x => { const s = String(Math.fround(x)); return /[.e]/.test(s) ? s : s + '.0'; };

// A result that float64 does not bear out: on a few hundred of its own paths, more than STRAY of them are off by more than the engine allows.
export class Mismatch extends Error {}
export const REPLAYED = 512, STRAY = 0.02;    // float32 may choose otherwise on a path that is close to the edge, so a few may stray
const OFF = 1e-3, LEAST = 1e-6;    // of the largest price or rate along the path; and in all, for a rate that stays about zero

// Replays some of the paths in float64.
function audit(deck, t, S) {
  const {paths, seed} = deck.mc, few = Math.min(REPLAYED, paths), chosen = Array.from({length: few}, (_, i) => Math.floor((i + 0.5) * paths / few)), want = walked(deck, t, new Few(paths, seed, chosen)).S;
  let stray = 0;
  chosen.forEach((q, i) => { const most = want.reduce((m, row) => Math.max(m, Math.abs(row[i])), 0); if (!want.every((row, n) => Math.abs(S[n][q] - row[i]) <= OFF * most + LEAST)) stray++; });
  if (stray > STRAY * few) throw new Mismatch(`${stray} of ${few} paths replayed in float64 came out different`);
}

export async function openGpu() {
  const adapter = await globalThis.navigator?.gpu?.requestAdapter();
  if (!adapter) return null;
  const {maxStorageBufferBindingSize, maxBufferSize} = adapter.limits, device = await adapter.requestDevice({requiredLimits: {maxStorageBufferBindingSize, maxBufferSize}});
  device.label = [adapter.info?.vendor, adapter.info?.architecture, adapter.info?.description].filter(Boolean).join(' ');
  return device;
}

export const RANDOM = /* wgsl */`
fn erf(x: f32) -> f32 {
  let z = abs(x);
  if (z < 0.3) { let y = x * x; return 1.12837917 * x * (1.0 - y * (0.333333333 - y * (0.1 - y * (0.0238095238 - y * 0.00462962963)))); }
  let t = 2.0 / (2.0 + z); let y = 2.0 * t - 1.0;
  var a = 0.0; var b = 0.0;
  for (var i = 13; i > 0; i--) { let c = 2.0 * y * a - b + ERFC[i]; b = a; a = c; }
  return sign(x) * (1.0 - t * exp(-z * z + y * a - b + ERFC[0]));
}
// The lower half of the normal distribution, where float32 still resolves the tail.
fn tail(p: f32) -> f32 {
  if (p < 0.02425) {
    let q = sqrt(-2.0 * log(p));
    return (((((-0.0077848940 * q - 0.32239646) * q - 2.4007583) * q - 2.5497325) * q + 4.3746641) * q + 2.9381640) / ((((0.0077846957 * q + 0.32246713) * q + 2.4451341) * q + 3.7544087) * q + 1.0);
  }
  let q = p - 0.5; let r = q * q;
  return (((((-39.696830 * r + 220.94610) * r - 275.92851) * r + 138.35775) * r - 30.664798) * r + 2.5066283) * q / (((((-54.476099 * r + 161.58584) * r - 155.69898) * r + 66.801312) * r - 13.280682) * r + 1.0);
}
fn mix_(a: u32) -> u32 { var h = a; h ^= h >> 16u; h *= 0x85EBCA6Bu; h ^= h >> 13u; h *= 0xC2B2AE35u; return h ^ (h >> 16u); }
fn hash3(a: u32, b: u32, c: u32) -> u32 { return mix_((mix_(mix_(a + 0x9E3779B9u) ^ b) * 5u + 0xE6546B64u) ^ c); }
fn owen(a: u32, seed: u32) -> u32 { var x = reverseBits(a) + seed; x ^= x * 0x6C50B47Cu; x ^= x * 0xB82F1E52u; x ^= x * 0xC7AFE638u; x ^= x * 0x8D22F6E6u; return reverseBits(x); }
var<private> rep: u32; var<private> pt: u32; var<private> flip: bool;
fn bits(dim: u32) -> u32 {
  let key = hash3(P.seed, rep, dim); var x = 0u;
  if (dim < 64u) { for (var b = 0u; (pt >> b) != 0u; b++) { if (((pt >> b) & 1u) != 0u) { x ^= sobol[dim * 32u + b]; } } x = owen(x, key); } else { x = hash3(key, pt, dim); }
  return select(x, ~x, flip);
}
fn uni(dim: u32) -> f32 { return clamp((f32(bits(dim)) + 0.5) / 4294967296.0, 1e-10, 0.99999994); }
fn low(x: u32) -> f32 { return (f32(x) + 0.5) / 4294967296.0; }
fn normal(dim: u32) -> f32 { let x = bits(dim); if (x < 0x80000000u) { return tail(low(x)); } return -tail(low(~x)); }
`;

const ou = (kappa, theta, sigma) => `let o = ou_step(S, ${[kappa, theta, sigma].map(f)}, dt); S = o[0] + o[1] * z;`;
const STEP = {    // one step from S (and v) to the next; z and y are standard normals
  gbm: m => `S = gbm_step(S, ${f(m.r)}, ${f(m.q)}, ${f(m.sigma)}, dt, z)[0];`,
  cev: m => {
    const a = `S, ${[m.r, m.q, m.sigma, m.beta, m.S0].map(f)}, dt`; if (!(m.beta < 0.99)) return `S = cev_step(${a}, z)[0];`;
    const {lo, h, cells} = cevTable(m.beta);
    return `let y = (log(cev_w(${a})[0]) - ${f(lo)}) / ${f(h)}; let c = u32(clamp(y, 0.0, ${f(cells.length - 1)})); let A = CEV_A[c]; let B = CEV_B[c];
      if (y > ${f(cells.length)}) { S = ${f(1e-8 * m.S0)}; } else { S = cev_zero(${a}, z, ${f(lo)}, ${f(lo)} + ${f(h)} * f32(c), ${f(h)}, ${f(m.beta)}, A.x, A.y, A.z, A.w, B.x, B.y, B.z, B.w, 0.0, 0.0)[0]; }`;
  },
  heston: m => { const a = [m.kappa, m.theta, m.xi].map(f), rq = [m.r, m.q].map(f); return `let w = qe_step(v, ${a}, dt, z)[0]; S *= exp(qe_logS(v, w, ${rq}, ${a}, ${f(m.rho)}, dt, y)[0]); v = w;`; },
  sabr: m => `let o = sabr_step(S, v, ${f(m.beta)}, ${f(m.nu)}, ${f(m.rho)}, dt, y, z); S = o[0]; v = o[1];`,
  vasicek: m => ou(m.kappa, m.theta, m.sigma), hullwhite: m => ou(m.kappa, 0, m.sigma),
  cir: m => `S = qe_step(S, ${[m.kappa, m.theta, m.sigma].map(f)}, dt, z)[0];`,
  basket: (m, {assets, corr}) => { const L = cholesky(corr); return `S = 0.0; ${assets.map((a, e) => `X[${e}] = gbm_step(X[${e}], ${[m.r, a.q, a.sigma].map(f)}, dt, ${Array.from(L[e].slice(0, e + 1), (c, j) => `${f(c)} * Z(${j}u, i)`).join(' + ')})[0]; S += ${f(a.w)} * X[${e}];`).join('\n      ')}`; },
  merton: m => jump(m, merton_comp(m.lambda, m.muJ, m.sigmaJ)[0], `if (n > 0u) { let c = f32(n); J = c * ${f(m.muJ)} + sqrt(c) * ${f(m.sigmaJ)} * normal(d + 1u); }`),
  kou: m => jump(m, kou_comp(m.lambda, m.p, m.eta1, m.eta2)[0], `for (var j = 0u; j < n; j++) { let e = uni(100000u + d * 64u + j);
        if (e < ${f(m.p)}) { J -= log(e / ${f(Math.max(m.p, 1e-30))}) / ${f(m.eta1)}; } else { J += log((1.0 - e) / ${f(Math.max(1 - m.p, 1e-30))}) / ${f(m.eta2)}; } }`),
};
const jump = (m, comp, size) => `let lam = ${f(m.lambda)} * dt; let d = N + 2u * i; let u = uni(d); var n = 0u; var pr = exp(-lam); var cum = pr;
      while (u > cum && n < 60u) { n++; pr *= lam / f32(n); cum += pr; }
      var J = 0.0; ${size}
      S = jump_step(S, ${f(m.r)}, ${f(m.q)}, ${f(m.sigma)}, ${f(comp)}, dt, z, J)[0];`;

// What the kernel starts from, and what turns its rows into the page's: SABR moves the forward, Hull-White the rate less its shift.
const FROM = {
  sabr: (m, t) => { const T = t.at(-1); return {S: m.S0 * Math.exp((m.r - m.q) * T), v: m.alpha, scale: s => Math.exp(-(m.r - m.q) * (T - s))}; },
  vasicek: m => ({S: m.r0}), cir: m => ({S: m.r0}), hullwhite: m => ({S: 0, shift: s => hw_shift(s, m.r0, m.kappa, m.sigma)[0]}),
  basket: (m, t, assets) => ({S: assets.reduce((s, a) => s + a.w * a.S0, 0)}),
};

// The table behind CEV's step, as constants of the shader.
const cevCells = m => { if (m.kind !== 'cev' || !(m.beta < 0.99)) return ''; const {cells} = cevTable(m.beta), rows = at => cells.map(c => `vec4<f32>(${c.slice(at, at + 4).map(f)})`); return `var<private> CEV_A: array<vec4<f32>, ${cells.length}> = array<vec4<f32>, ${cells.length}>(${rows(0)});\nvar<private> CEV_B: array<vec4<f32>, ${cells.length}> = array<vec4<f32>, ${cells.length}>(${rows(4)});`; };

const shader = (deck, n, factors, keep, from) => { const m = deck.model, A = deck.assets ?? []; return `
struct Params { seed: u32, first: u32, half: u32, stride: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> sobol: array<u32>;
@group(0) @binding(2) var<storage, read> order: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
const N = ${n}u;
const ERFC = array<f32, 14>(${Array.from(ERFC.slice(0, 14), f)});
${RANDOM}${wgsl}
${cevCells(m)}
const F = ${factors}u;
var<private> W: array<f32, ${factors * (n + 1)}>;    // factor after factor
${A.length ? `var<private> X: array<f32, ${A.length}>;` : ''}
fn Z(e: u32, i: u32) -> f32 { let a = e * (N + 1u) + i; return (W[a + 1u] - W[a]) * weight[i].w; }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let slot = id.x; if (slot >= P.stride) { return; }
  let path = P.first + slot; rep = path / (2u * P.half); let k = path % (2u * P.half); flip = k >= P.half; pt = k % P.half;
  for (var e = 0u; e < F; e++) { W[e * (N + 1u)] = 0.0; }
  for (var l = 0u; l < N; l++) {    // Brownian bridge: the end first, then midpoints
    let o = order[l]; let w = weight[l].x; let s = weight[l].y;
    for (var e = 0u; e < F; e++) {
      let a = e * (N + 1u); let g = s * normal(l * F + e);
      if (l == 0u) { W[a + N] = g; } else { W[a + o.x] = (1.0 - w) * W[a + o.y] + w * W[a + o.z] + g; }
    }
  }
  var S = ${f(from.S)}; var v = ${f(from.v ?? 0)}; ${A.map((a, e) => `X[${e}] = ${f(a.S0)};`).join(' ')}
  out[slot] = S; ${keep ? 'out[(N + 1u) * P.stride + slot] = v;' : ''}
  for (var i = 0u; i < N; i++) {
    let dt = weight[i].z; let z = Z(0u, i); ${factors === 2 ? 'let y = Z(1u, i);' : ''}
    { ${STEP[m.kind](m, deck)} }
    out[(i + 1u) * P.stride + slot] = S; ${keep ? 'out[(N + i + 2u) * P.stride + slot] = v;' : ''}
  }
}`; };

// The Brownian bridge as the shaders read it: which points each level joins, and with what weights; and each step's length.
export function bridgeTables(t) {
  const n = t.length - 1, order = new Uint32Array(4 * n), weight = new Float32Array(4 * n);
  bridge(n).forEach(([c, a, b], l) => {
    order.set([c, a, Math.max(b, 0)], 4 * l);
    if (b < 0) weight[4 * l + 1] = Math.sqrt(t[c] - t[a]); else { const w = (t[c] - t[a]) / (t[b] - t[a]); weight.set([w, Math.sqrt((t[c] - t[a]) * (1 - w))], 4 * l); }
  });
  for (let i = 0; i < n; i++) weight.set([t[i + 1] - t[i], 1 / Math.sqrt(t[i + 1] - t[i])], 4 * i + 2);
  return {order, weight};
}

// {t, S, v} as paths() gives them, or an error; the caller falls back to float64.
export async function simulateOnGpu(device, deck, t) {
  const {model: m, mc: {paths, seed}} = deck, basket = m.kind === 'basket', from = FROM[m.kind]?.(m, t, deck.assets) ?? {S: m.S0, v: m.v0};
  const n = t.length - 1, keep = m.kind === 'heston' || m.kind === 'sabr', factors = basket ? deck.assets.length : keep ? 2 : 1, rows = (n + 1) * (keep ? 2 : 1), made = [];
  const code = shader(basket ? deck : {model: m}, n, factors, keep, from), {order, weight} = bridgeTables(t);
  const buffer = (size, usage) => { const b = device.createBuffer({size, usage}); made.push(b); return b; }, U = GPUBufferUsage;
  const upload = data => { const b = buffer(data.byteLength, U.STORAGE | U.COPY_DST); device.queue.writeBuffer(b, 0, data); return b; };
  const most = Math.floor(Math.min(device.limits.maxStorageBufferBindingSize, 2 ** 28) / (4 * rows) / 64) * 64, stride = Math.min(paths, most, 64 * device.limits.maxComputeWorkgroupsPerDimension);
  device.pushErrorScope('validation'); device.pushErrorScope('out-of-memory');
  try {
    const pipeline = await device.createComputePipelineAsync({layout: 'auto', compute: {module: device.createShaderModule({code}), entryPoint: 'main'}});
    const uniform = buffer(16, U.UNIFORM | U.COPY_DST), fixed = [SOBOL, order, weight].map(upload), out = buffer(4 * rows * stride, U.STORAGE | U.COPY_SRC), back = buffer(4 * rows * stride, U.MAP_READ | U.COPY_DST);
    const group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0), entries: [uniform, ...fixed, out].map((b, binding) => ({binding, resource: {buffer: b}}))});
    const all = Array.from({length: rows}, () => new Float64Array(paths));
    for (let first = 0; first < paths; first += stride) {
      const count = Math.min(stride, paths - first);
      device.queue.writeBuffer(uniform, 0, new Uint32Array([seed, first, paths / (2 * REPS), stride]));
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(Math.ceil(count / 64)); pass.end();
      enc.copyBufferToBuffer(out, 0, back, 0, 4 * rows * stride); device.queue.submit([enc.finish()]);
      await back.mapAsync(GPUMapMode.READ);
      const got = new Float32Array(back.getMappedRange());
      all.forEach((row, i) => row.set(got.subarray(i * stride, i * stride + count), first));
      back.unmap();
    }
    t.forEach((s, i) => { const by = from.scale?.(s) ?? 1, more = from.shift?.(s) ?? 0, row = all[i]; if (by !== 1 || more) for (let p = 0; p < paths; p++) row[p] = row[p] * by + more; });
    audit(deck, t, all);
    return {t, S: all.slice(0, n + 1), v: keep ? all.slice(n + 1) : null, J: null};
  } finally {
    made.forEach(b => b.destroy());
    const errors = await Promise.all([device.popErrorScope(), device.popErrorScope()]), bad = errors.find(Boolean);
    if (bad) throw new Error(bad.message);
  }
}
