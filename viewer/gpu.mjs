// Paths on WebGPU: the same random numbers as Draws in finance.mjs, stepped by the kernels of sel/stochastic.sel in float32.
// Only paths come from here. Payoffs, means and tail quantiles are taken from them in float64 (ensemble in finance.mjs).
import wgsl from './stochastic.wgsl.mjs';
import {SOBOL, ERFC} from './tables.mjs';
import {REPS, bridge} from './finance.mjs';
import {merton_comp, kou_comp} from './stochastic.sel.mjs';

export const MODELS = new Set(['gbm', 'cev', 'heston', 'merton', 'kou']);
const f = x => { const s = String(Math.fround(x)); return /[.e]/.test(s) ? s : s + '.0'; };

export async function openGpu() {
  const adapter = await globalThis.navigator?.gpu?.requestAdapter();
  if (!adapter) return null;
  const {maxStorageBufferBindingSize, maxBufferSize} = adapter.limits, device = await adapter.requestDevice({requiredLimits: {maxStorageBufferBindingSize, maxBufferSize}});
  device.label = [adapter.info?.vendor, adapter.info?.architecture, adapter.info?.description].filter(Boolean).join(' ');
  return device;
}

const RANDOM = /* wgsl */`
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

const STEP = {    // one step from S (and v) to the next; z and y are standard normals
  gbm: m => `S = gbm_step(S, ${f(m.r)}, ${f(m.q)}, ${f(m.sigma)}, dt, z)[0];`,
  cev: m => `S = cev_step(S, ${f(m.r)}, ${f(m.q)}, ${f(m.sigma)}, ${f(m.beta)}, ${f(m.S0)}, dt, z)[0];`,
  heston: m => { const a = [m.kappa, m.theta, m.xi].map(f), rq = [m.r, m.q].map(f); return `let w = qe_step(v, ${a}, dt, z)[0]; S *= exp(qe_logS(v, w, ${rq}, ${a}, ${f(m.rho)}, dt, y)[0]); v = w;`; },
  merton: m => jump(m, merton_comp(m.lambda, m.muJ, m.sigmaJ)[0], `if (n > 0u) { let c = f32(n); J = c * ${f(m.muJ)} + sqrt(c) * ${f(m.sigmaJ)} * normal(d + 1u); }`),
  kou: m => jump(m, kou_comp(m.lambda, m.p, m.eta1, m.eta2)[0], `for (var j = 0u; j < n; j++) { let e = uni(100000u + d * 64u + j);
        if (e < ${f(m.p)}) { J -= log(e / ${f(Math.max(m.p, 1e-30))}) / ${f(m.eta1)}; } else { J += log((1.0 - e) / ${f(Math.max(1 - m.p, 1e-30))}) / ${f(m.eta2)}; } }`),
};
const jump = (m, comp, size) => `let lam = ${f(m.lambda)} * dt; let d = N + 2u * i; let u = uni(d); var n = 0u; var pr = exp(-lam); var cum = pr;
      while (u > cum && n < 60u) { n++; pr *= lam / f32(n); cum += pr; }
      var J = 0.0; ${size}
      S = jump_step(S, ${f(m.r)}, ${f(m.q)}, ${f(m.sigma)}, ${f(comp)}, dt, z, J)[0];`;

const shader = (m, n, two) => `
struct Params { seed: u32, first: u32, half: u32, stride: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> sobol: array<u32>;
@group(0) @binding(2) var<storage, read> order: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
const N = ${n}u;
const ERFC = array<f32, 14>(${Array.from(ERFC.slice(0, 14), f)});
${RANDOM}${wgsl}
var<private> W: array<f32, ${n + 1}>; var<private> Y: array<f32, ${two ? n + 1 : 1}>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let slot = id.x; if (slot >= P.stride) { return; }
  let path = P.first + slot; rep = path / (2u * P.half); let k = path % (2u * P.half); flip = k >= P.half; pt = k % P.half;
  W[0] = 0.0; Y[0] = 0.0;
  for (var l = 0u; l < N; l++) {    // Brownian bridge: the end first, then midpoints
    let o = order[l]; let w = weight[l].x; let s = weight[l].y;
    if (l == 0u) { W[N] = s * normal(0u); ${two ? 'Y[N] = s * normal(1u);' : ''} }
    else { W[o.x] = (1.0 - w) * W[o.y] + w * W[o.z] + s * normal(l * ${two ? 2 : 1}u); ${two ? 'Y[o.x] = (1.0 - w) * Y[o.y] + w * Y[o.z] + s * normal(l * 2u + 1u);' : ''} }
  }
  var S = ${f(m.S0)}; var v = ${f(m.v0 ?? 0)};
  out[slot] = S; ${two ? 'out[(N + 1u) * P.stride + slot] = v;' : ''}
  for (var i = 0u; i < N; i++) {
    let dt = weight[i].z; let z = (W[i + 1u] - W[i]) * weight[i].w; ${two ? 'let y = (Y[i + 1u] - Y[i]) * weight[i].w;' : ''}
    { ${STEP[m.kind](m)} }
    out[(i + 1u) * P.stride + slot] = S; ${two ? 'out[(N + i + 2u) * P.stride + slot] = v;' : ''}
  }
}`;

// {t, S, v} as simulate() gives them, or an error; the caller falls back to float64.
export async function simulateOnGpu(device, m, t, paths, seed) {
  if (!MODELS.has(m.kind)) throw new Error(`no GPU kernel for ${m.kind}`);
  const n = t.length - 1, two = m.kind === 'heston', rows = (n + 1) * (two ? 2 : 1), made = [];
  const code = shader(m, n, two), order = new Uint32Array(4 * n), weight = new Float32Array(4 * n);
  bridge(n).forEach(([c, a, b], l) => {
    order.set([c, a, Math.max(b, 0)], 4 * l);
    if (b < 0) weight[4 * l + 1] = Math.sqrt(t[c] - t[a]); else { const w = (t[c] - t[a]) / (t[b] - t[a]); weight.set([w, Math.sqrt((t[c] - t[a]) * (1 - w))], 4 * l); }
  });
  for (let i = 0; i < n; i++) weight.set([t[i + 1] - t[i], 1 / Math.sqrt(t[i + 1] - t[i])], 4 * i + 2);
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
    return {t, S: all.slice(0, n + 1), v: two ? all.slice(n + 1) : null, J: null};
  } finally {
    made.forEach(b => b.destroy());
    const errors = await Promise.all([device.popErrorScope(), device.popErrorScope()]), bad = errors.find(Boolean);
    if (bad) throw new Error(bad.message);
  }
}
