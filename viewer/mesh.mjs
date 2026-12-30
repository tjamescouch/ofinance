// Calibration of volatility meshes: sigma(t_k, S_j), or SLV's leverage L(t_k, S_j), chosen so that a forward equation reprices the
// quotes. The same steps as src/ofinance.py's; laws and derivatives come from sel/stochastic.sel. Prices are undiscounted and over the
// forward, strikes are k = K / F(T). A forward sweep returns the price of every quote and pull(), which takes derivatives by those
// prices back to the logs of the mesh: the adjoint of the very same steps, so the gradient is the discrete objective's own.
import * as k from './stochastic.sel.mjs';
import {Refused} from './deck.mjs';
import {impliedVol} from './finance.mjs';

const {exp, log, sqrt, abs, max, min, sinh, ceil} = Math, zeros = n => new Float64Array(n);
const g6 = v => String(+v.toPrecision(6));    // as Python's :g prints it
export const MESHES = new Set(['localvol', 'slv']);
const LINE = [400, 160, 36], PLANE = [240, 48, 90, 24, 8];    // nodes in k (and v), steps, nodes per standard deviation of the nearest expiry, deviations of v covered
const LINE_FINE = [600, 240, 54];    // the grid that a fit's own grid is judged by
class Unstable extends Error {}

function spreadGrid(h, wide, half) {    // k = e^y: steps of h at the forward that widen like a sinh, and a node on the forward
  let s = 1e-9, lo = 1e-9, hi = 50 / half;
  if (wide > h * half) for (let i = 0; i < 100; i++) { s = (lo + hi) / 2; if (sinh(s * half) / s < wide / h) lo = s; else hi = s; }
  return Float64Array.from({length: 2 * half + 1}, (_, i) => exp(wide * sinh(s * (i - half)) / sinh(s * half)));
}
function clock(expiries, n) {    // steps even in sqrt(t) that end on every expiry; four implicit half-steps, then Crank-Nicolson
  let dt = [], s0 = 0; const ends = [];
  for (const T of expiries) {
    const s1 = sqrt(T), m = max(ceil((s1 - s0) / sqrt(expiries.at(-1)) * n), ends.length ? 6 : 20), at = i => (s0 + (s1 - s0) * i / m) ** 2;
    for (let i = 0; i < m; i++) dt.push(at(i + 1) - at(i));
    ends.push(dt.length + 2); s0 = s1;
  }
  dt = [dt[0] / 2, dt[0] / 2, dt[1] / 2, dt[1] / 2, ...dt.slice(2)]; let t = 0;
  return {dt, th: dt.map((_, i) => i < 4 ? 1 : 0.5), mid: dt.map(d => (t += d) - d / 2), ends};
}
const above = (a, x) => { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < x) lo = m + 1; else hi = m; } return lo; };    // the first entry at or past x
const lerp = (x, xs, ys) => { if (x <= xs[0]) return ys[0]; if (x >= xs.at(-1)) return ys.at(-1); const i = above(xs, x), f = (x - xs[i - 1]) / (xs[i] - xs[i - 1]); return ys[i - 1] * (1 - f) + ys[i] * f; };
function reading(grid, x) {    // the cubic through the four nodes around x: the first of them, and their weights
  const i = min(max(above(grid, x) - 2, 0), grid.length - 4), n = grid.slice(i, i + 4);
  return [i, Array.from(n, (a, j) => n.reduce((p, b, l) => l === j ? p : p * (x - b) / (a - b), 1))];
}

// The quotes over the forward, the mesh that fits them, and where grid points lie in the mesh.
class Sheet {
  constructor(m, quotes, noise, most) {
    this.S0 = m.S0; this.b = m.r - m.q; this.noise = 1e-4 * noise; this.T = [...new Set(quotes.map(x => x[0]))];
    this.q = quotes.map(([T, K, iv, w]) => [T, K / this.forward(T), iv, w]); this.at = this.q.map(x => this.T.indexOf(x[0]));
    const near = this.T.map(T => this.q.filter(x => x[0] === T).reduce((a, b) => abs(log(b[1])) < abs(log(a[1])) ? b : a)[2]), sds = near.map((s, i) => s * sqrt(this.T[i]));
    this.fine = min(...sds); this.span = max(...sds) / this.fine; this.wide = max(6 * max(...this.q.map(x => x[2] * sqrt(x[0]))), 1.3 * max(...this.q.map(x => abs(log(x[1])))) + 2 * max(...sds));
    this.t = [0, ...this.T]; this.x = meshLine(quotes.map(x => log(x[1])), log(this.S0), max(...sds), most); this.nt = this.t.length; this.nx = this.x.length; this.n = this.nt * this.nx;
    this.level = Float64Array.from({length: this.n}, (_, i) => log(lerp(this.t[Math.trunc(i / this.nx)], this.T, near)));
    this.steep = this.q.map(([T, x, iv]) => k.lv_error(1, x, T, iv)[0] - k.lv_error(0, x, T, iv)[0]);    // one over the quote's vega
  }
  forward(t) { return this.S0 * exp(this.b * t); }
  // For each time and each inner node of k: the mesh cell that S = F(t) k lies in, and the shares across it. Past its edge a mesh is flat.
  places(mid, grid) {
    const n = grid.length - 2, {t, x, nx} = this, cell = new Int32Array(mid.length * n), fx = zeros(mid.length * n), ft = zeros(mid.length);
    mid.forEach((s, i) => {
      const e = min(max(above(t, s) - 1, 0), t.length - 2), f = log(this.forward(s)); ft[i] = (s - t[e]) / (t[e + 1] - t[e]);
      for (let m = 0, j = 0; m < n; m++) { const y = f + log(grid[m + 1]); while (j < nx - 2 && x[j + 1] <= y) j++; cell[i * n + m] = e * nx + j; fx[i * n + m] = min(1, max(0, (y - x[j]) / (x[j + 1] - x[j]))); }
    });
    return {cell, fx, ft, n};
  }
  misfit(c) { let F = 0; const bar = this.q.map(([T, x, iv, w], i) => { const o = k.lv_misfit(c[i], x, T, iv, w / this.noise ** 2); F += o[0]; return o[1]; }); return [F, bar]; }
  // The regularizer, for a mesh's logs over their start, and its gradient. Lengths count in units of 0.25 in log S and of one in sqrt(t).
  rough(u) {
    const {nt, nx, x, t} = this, g = zeros(this.n), unit = 0.25; let F = 0;
    for (let e = 0; e < nt; e++) for (let j = 0; j < nx; j++) {
      const i = e * nx + j, hl = j ? x[j] - x[j - 1] : x[1] - x[0], hr = j < nx - 1 ? x[j + 1] - x[j] : hl, edge = !j || j === nx - 1, cell = (edge ? hl : hl + hr) / 2 / unit;
      const l = j ? i - 1 : i, r = j < nx - 1 ? i + 1 : i, n = e < nt - 1 ? i + nx : i, wt = e < nt - 1 ? 10 / (sqrt(t[e + 1]) - sqrt(t[e])) * cell : 0;
      const o = k.lv_rough(u[l], u[i], u[r], u[n], hl, hr, edge ? 0 : cell * unit ** 4, wt, j < nx - 1 ? 1e-2 * unit / hr : 0, 1e-3 * cell);
      F += o[0]; g[l] += o[1]; g[i] += o[2]; g[r] += o[3]; g[n] += o[4];
    }
    return [F, g];
  }
}
function meshLine(xs, x0, wide, most) {    // the strikes and the spot where they are far enough apart, points between them while there is room, one node past either end
  const lo = min(...xs, x0), hi = max(...xs, x0), gap = max((hi - lo) / (most - 3), 1e-3), out = [x0];
  for (const v of [...new Set(xs)].sort((a, b) => a - b).sort((a, b) => abs(a - x0) - abs(b - x0))) if (min(...out.map(o => abs(v - o))) > 0.75 * gap) out.push(v);
  out.sort((a, b) => a - b);
  while (out.length < most - 2) {
    let i = 0; for (let j = 1; j < out.length - 1; j++) if (out[j + 1] - out[j] > out[i + 1] - out[i]) i = j;
    if (out.length >= 9 && out[i + 1] - out[i] < 0.08) break;
    out.splice(i + 1, 0, (out[i] + out[i + 1]) / 2);
  }
  const pad = max(0.5 * wide, out[1] - out[0], out.at(-1) - out.at(-2)); return [out[0] - pad, ...out, out.at(-1) + pad];
}

// Dupire's forward equation on a grid of k, for a mesh of local volatility.
class Line {
  constructor(s, [nx, nt, per] = LINE) {
    this.s = s; this.k = spreadGrid(s.fine / per, s.wide, nx >> 1); Object.assign(this, clock(s.T, nt)); this.in = s.places(this.mid, this.k);
    this.read = s.q.map((x, i) => [this.ends[s.at[i]], ...reading(this.k, x[1])]);
  }
  sweep(u) {
    const {k: K, dt, th, s} = this, {cell, fx, ft, n} = this.in, nx = s.nx, N = n + 2, steps = dt.length, C = Array.from({length: steps + 1}, () => zeros(N)), old = [zeros(steps * n), zeros(steps * n), zeros(steps * n)], lo = zeros(steps * n), piv = zeros(steps * n), up = zeros(steps * n);
    for (let j = 0; j < N; j++) C[0][j] = max(1 - K[j], 0);
    for (let i = 0; i < steps; i++) {    // a row times the new prices is minus its other half times the old; the end nodes keep theirs
      const a = C[i], b = C[i + 1]; b[0] = a[0]; b[N - 1] = a[N - 1];
      for (let m = 0; m < n; m++) {
        const q = i * n + m, e = cell[q], o = k.lv_row(0, 0, 0, 0, 0, 0, K[m], K[m + 1], K[m + 2], k.lv_vol(u[e], u[e + 1], u[e + nx], u[e + nx + 1], fx[q], ft[i])[0], dt[i], th[i]);
        old[0][q] = o[3]; old[1][q] = o[4]; old[2][q] = o[5]; lo[q] = o[0]; piv[q] = o[1] - (m ? o[0] * up[q - 1] : 0); up[q] = o[2] / piv[q];
        b[m + 1] = (-(o[3] * a[m] + o[4] * a[m + 1] + o[5] * a[m + 2]) - o[0] * b[m]) / piv[q];
      }
      for (let m = n - 1; m >= 0; m--) b[m + 1] -= up[i * n + m] * b[m + 2];
    }
    this.calls = this.ends.map(e => C[e]);
    const pull = bar => {
      const out = zeros(s.n), last = max(0, ...this.read.map((r, i) => bar[i] ? r[0] : 0)); let next = zeros(N), z = zeros(N);
      for (let i = last - 1; i >= 0; i--) {
        z.fill(0); this.read.forEach(([e, a, w], r) => { if (e === i + 1 && bar[r]) for (let j = 0; j < 4; j++) z[a + j] -= w[j] * bar[r]; });
        if (i < last - 1) for (let m = 0; m < n; m++) { const q = (i + 1) * n + m, y = next[m + 1]; z[m] -= old[0][q] * y; z[m + 1] -= old[1][q] * y; z[m + 2] -= old[2][q] * y; }
        for (let m = 1; m < n; m++) z[m + 1] -= up[i * n + m - 1] * z[m];    // the transposed system, by the same factors
        for (let m = n - 1; m >= 0; m--) z[m + 1] = (z[m + 1] - (m < n - 1 ? lo[i * n + m + 1] * z[m + 2] : 0)) / piv[i * n + m];
        const a = C[i], b = C[i + 1];
        for (let m = 0; m < n; m++) {
          const q = i * n + m, e = cell[q], o = k.lv_step(z[m + 1], b[m], b[m + 1], b[m + 2], a[m], a[m + 1], a[m + 2], K[m], K[m + 1], K[m + 2], u[e], u[e + 1], u[e + nx], u[e + nx + 1], fx[q], ft[i], dt[i], th[i]);
          out[e] += o[1]; out[e + 1] += o[2]; out[e + nx] += o[3]; out[e + nx + 1] += o[4];
        }
        [next, z] = [z, next];
      }
      return out;
    };
    return [this.read.map(([e, a, w]) => w.reduce((c, v, j) => c + v * C[e][a + j], 0)), pull];
  }
}

function varianceLine({v0, theta, kappa, xi}, T, n, sds) {    // from 0 to `sds` standard deviations above, closer together near 0, with v0 on a node
  let sd = 0; for (let i = 0; i < 20; i++) { const t = T / 20 + (T - T / 20) * i / 19; sd = max(sd, sqrt(v0 * xi ** 2 / kappa * (exp(-kappa * t) - exp(-2 * kappa * t)) + theta * xi ** 2 / (2 * kappa) * (1 - exp(-kappa * t)) ** 2)); }
  const top = max(v0, theta) + sds * sd, at = (s, i) => top * sinh(s * i / n) / sinh(s); let node = 0, lo = 1e-6, hi = 20, s = 0; while (node < n && at(4, node) < v0) node++;
  node = min(max(node, 3), n - 1); for (let i = 0; i < 80; i++) { s = (lo + hi) / 2; if (at(s, node) > v0) lo = s; else hi = s; }
  return [Float64Array.from({length: n + 1}, (_, i) => at(s, i)), node];
}

// The Fokker-Planck equation of S / F and Heston's v under a mesh of leverage, by Craig and Sneyd's splitting. The state is the
// probability at each node; its operators are the transposes of the generator's, so the total and the forward are kept.
// Arrays run over v first, then k. A tridiagonal part is kept as its rows (l, d, u) and the factors of 1 - g (l, d, u).
class Plane {
  constructor(s, h, [nx, nv, nt, per, sds] = PLANE) {
    per = min(per, max(per / 2.4, sqrt(200 * nt) / s.span)); nt = max(nt, Math.ceil((s.span * per) ** 2 / 200));    // the split steps are only stable while the longest one spreads over a bounded number of cells, set by the nearest expiry
    this.nt = nt; this.per = per; this.s = s; this.h = h; this.k = spreadGrid(s.fine / per, s.wide, nx >> 1); [this.v, this.v0] = varianceLine(h, s.T.at(-1), nv, sds); Object.assign(this, clock(s.T, nt)); this.in = s.places(this.mid, this.k);
    this.V = nv + 1; this.N = this.k.length; this.size = this.V * this.N; const {v, V} = this, l = zeros(V), d = zeros(V), u = zeros(V);
    for (let j = 1; j < V - 1; j++) [l[j], d[j], u[j]] = k.slv_v(0, 0, 0, v[j] - v[j - 1], v[j + 1] - v[j], v[j], h.kappa, h.theta, h.xi);
    [d[0], u[0]] = k.slv_end(0, 0, v[1] - v[0], v[0], h.kappa, h.theta); [d[V - 1], l[V - 1]] = k.slv_end(0, 0, v[V - 2] - v[V - 1], v[V - 1], h.kappa, h.theta);
    this.a2 = {l, d, u}; this.f2 = this.dt.map((dt, i) => { const g = dt * this.th[i], p = zeros(V), c = zeros(V); for (let j = 0; j < V; j++) { p[j] = 1 - g * d[j] + (j ? g * l[j] * c[j - 1] : 0); c[j] = -g * u[j] / p[j]; } return {p, c}; });
    this.pay = s.q.map(x => { const [i, w] = reading(this.k, x[1]); return Float64Array.from(this.k, y => w.reduce((c, a, j) => c + a * max(y - this.k[i + j], 0), 0)); });
    this.upto = s.at.map(e => this.ends[e]);
  }
  start() { const p = zeros(this.size); p[(this.N >> 1) * this.V + this.v0] = 1; return p; }
  parts(L, g) {    // the part along k with its factors, and the cross term's coefficient, for the leverage at the inner nodes of k
    const {V, N, k: K, v, h} = this, l = zeros(this.size), d = zeros(this.size), u = zeros(this.size), p = zeros(this.size).fill(1), c = zeros(this.size), x = zeros(this.size);
    for (let m = 1; m < N - 1; m++) for (let j = 0, i = m * V; j < V; j++, i++) {
      const o = k.slv_s(0, 0, 0, K[m - 1], K[m], K[m + 1], v[j], L[m - 1]); l[i] = o[0]; d[i] = o[1]; u[i] = o[2]; p[i] = 1 - g * o[1] + g * o[0] * c[i - V]; c[i] = -g * o[2] / p[i];
      if (j && j < V - 1) x[i] = k.slv_x(0, 0, 0, 0, K[m - 1], K[m], K[m + 1], v[j - 1], v[j], v[j + 1], L[m - 1], h.xi, h.rho)[0];
    }
    return {l, d, u, p, c, x};
  }
  on1({l, d, u}, f) { const {V, size} = this, o = zeros(size); for (let i = V; i < size - V; i++) o[i] = l[i] * f[i - V] + d[i] * f[i] + u[i] * f[i + V]; return o; }
  back1({l, d, u}, p) { const {V, size} = this, o = zeros(size); for (let i = V; i < size - V; i++) { o[i - V] += l[i] * p[i]; o[i] += d[i] * p[i]; o[i + V] += u[i] * p[i]; } return o; }
  solve1({l, p, c}, g, y) { const {V, size} = this; for (let i = V; i < size; i++) y[i] = (y[i] + g * l[i] * y[i - V]) / p[i]; for (let i = size - V - 1; i >= 0; i--) y[i] -= c[i] * y[i + V]; return y; }
  flip1({l, p, c}, g, y) { const {V, size} = this; for (let i = V; i < size; i++) y[i] -= c[i - V] * y[i - V]; for (let i = size - V; i < size; i++) y[i] /= p[i]; for (let i = size - V - 1; i >= 0; i--) y[i] = (y[i] + g * l[i + V] * y[i + V]) / p[i]; return y; }
  on2(f) { const {V, N, a2: {l, d, u}} = this, o = zeros(this.size); for (let m = 1; m < N - 1; m++) for (let j = 0, i = m * V; j < V; j++, i++) o[i] = d[j] * f[i] + (j ? l[j] * f[i - 1] : 0) + (j < V - 1 ? u[j] * f[i + 1] : 0); return o; }
  back2(p) { const {V, N, a2: {l, d, u}} = this, o = zeros(this.size); for (let m = 1; m < N - 1; m++) for (let j = 0, i = m * V; j < V; j++, i++) { o[i] += d[j] * p[i]; if (j) o[i - 1] += l[j] * p[i]; if (j < V - 1) o[i + 1] += u[j] * p[i]; } return o; }
  solve2(n, g, y) { const {V, N, a2: {l}} = this, {p, c} = this.f2[n]; for (let m = 1; m < N - 1; m++) { const i = m * V; y[i] /= p[0]; for (let j = 1; j < V; j++) y[i + j] = (y[i + j] + g * l[j] * y[i + j - 1]) / p[j]; for (let j = V - 2; j >= 0; j--) y[i + j] -= c[j] * y[i + j + 1]; } return y; }
  flip2(n, g, y) { const {V, N, a2: {l}} = this, {p, c} = this.f2[n]; for (let m = 1; m < N - 1; m++) { const i = m * V; for (let j = 1; j < V; j++) y[i + j] -= c[j - 1] * y[i + j - 1]; y[i + V - 1] /= p[V - 1]; for (let j = V - 2; j >= 0; j--) y[i + j] = (y[i + j] + g * l[j + 1] * y[i + j + 1]) / p[j]; } return y; }
  on0({x}, f) { const {V, size} = this, o = zeros(size); for (let i = V + 1; i < size - V - 1; i++) if (x[i]) o[i] = x[i] * (f[i + V + 1] - f[i + V - 1] - f[i - V + 1] + f[i - V - 1]); return o; }
  back0({x}, p) { const {V, size} = this, o = zeros(size); for (let i = V + 1; i < size - V - 1; i++) if (x[i]) { const q = x[i] * p[i]; o[i + V + 1] += q; o[i + V - 1] -= q; o[i - V + 1] -= q; o[i - V - 1] += q; } return o; }
  step(p, L, n) {
    const {size} = this, dt = this.dt[n], g = dt * this.th[n], a = this.parts(L, g), q0 = this.back0(a, p), q1 = this.back1(a, p), q2 = this.back2(p), y1 = zeros(size), r = zeros(size), w1 = zeros(size), y2 = zeros(size);
    for (let i = 0; i < size; i++) { w1[i] = p[i] + dt * (q0[i] + q1[i] + q2[i]) - g * q1[i]; y1[i] = w1[i]; }
    this.flip1(a, g, y1); for (let i = 0; i < size; i++) r[i] = y1[i] - g * q2[i];
    this.flip2(n, g, r); for (let i = 0; i < size; i++) r[i] -= p[i];
    const c = this.back0(a, r); for (let i = 0; i < size; i++) w1[i] += dt / 2 * c[i];
    this.flip1(a, g, w1); let top = 0; for (let i = 0; i < size; i++) y2[i] = w1[i] - g * q2[i];
    this.flip2(n, g, y2); for (let i = 0; i < size; i++) top += abs(y2[i]);
    if (!(top < 2)) throw new Unstable();    // a total of one, with little below zero: more is an instability
    return [y2, {p, y1, r, w1, a}];
  }
  over(p) { const {V, N} = this, m = zeros(N); for (let i = 0; i < N; i++) for (let j = 0; j < V; j++) m[i] += p[i * V + j]; return m; }
  leverage(u, i) { const {cell, fx, ft, n} = this.in, nx = this.s.nx; return Float64Array.from({length: n}, (_, m) => { const q = i * n + m, e = cell[q]; return k.lv_vol(u[e], u[e + 1], u[e + nx], u[e + nx + 1], fx[q], ft[i])[0]; }); }
  // The start: Gyongy's leverage for the local volatility exp(u), sigma / sqrt(E[v | S]), read off one sweep that uses it as it goes,
  // and laid on the mesh by least squares in its log, weighted by the density.
  project(u) {
    const {s, V, N, v, k: K} = this, {cell, fx, ft, n} = this.in, nx = s.nx, A = curvature(s).map(r => r.map(a => 1e-6 * a)), rhs = zeros(s.n), lk = Array.from(K, log), floor = 0.02 * min(this.h.v0, this.h.theta); let p = this.start();
    for (let i = 0; i < this.dt.length; i++) {
      const m = this.over(p), top = max(...m), good = []; for (let j = 1; j < N - 1; j++) if (m[j] > 1e-5 * top) good.push(j);
      const xs = good.map(j => lk[j]), ys = good.map(j => { let e = 0; for (let l = 0; l < V; l++) e += p[j * V + l] * v[l]; return max(e / m[j], floor); }), L = this.leverage(u, i);
      for (let j = 0; j < n; j++) {
        L[j] /= sqrt(lerp(lk[j + 1], xs, ys)); const w = this.dt[i] * max(m[j + 1], 0); if (!w) continue;
        const q = i * n + j, e = [cell[q], cell[q] + 1, cell[q] + nx, cell[q] + nx + 1], f = [(1 - ft[i]) * (1 - fx[q]), (1 - ft[i]) * fx[q], ft[i] * (1 - fx[q]), ft[i] * fx[q]], y = log(L[j]);
        for (let a = 0; a < 4; a++) { rhs[e[a]] += w * f[a] * y; for (let b = 0; b < 4; b++) A[e[a]][e[b]] += w * f[a] * f[b]; }
      }
      p = this.step(p, L, i)[0];
    }
    return solveSymmetric(A, rhs);
  }
  sweep(u, hold = true) {    // without `hold` the states are not kept, and there is no adjoint sweep
    const {s, V, N, size, k: K, v, h} = this, {cell, fx, ft, n} = this.in, nx = s.nx, held = [], marg = new Map(); let p = this.start();
    for (let i = 0; i < this.dt.length; i++) { const [q, kept] = this.step(p, this.leverage(u, i), i); if (hold) held.push(kept); p = q; if (this.ends.includes(i + 1)) marg.set(i + 1, this.over(p)); }
    this.calls = this.ends.map(e => { const m = marg.get(e), c = zeros(N); for (let j = N - 2, mass = 0; j >= 0; j--) { mass += m[j + 1]; c[j] = c[j + 1] + (K[j + 1] - K[j]) * mass; } return c; });
    const pull = bar => {
      const out = zeros(s.n), last = max(0, ...this.upto.map((e, i) => bar[i] ? e : 0)); let lam = zeros(size);
      for (let i = last - 1; i >= 0; i--) {
        this.upto.forEach((e, r) => { if (e === i + 1 && bar[r]) for (let m = 0; m < N; m++) for (let j = 0; j < V; j++) lam[m * V + j] += bar[r] * this.pay[r][m]; });
        const {p: old, y1, r, w1, a} = held[i], dt = this.dt[i], g = dt * this.th[i], w = this.solve2(i, g, lam), c = this.solve1(a, g, w.slice()), half = this.on0(a, c);
        for (let q = 0; q < size; q++) half[q] *= dt / 2;
        const y = this.solve2(i, g, half.slice()), b = this.solve1(a, g, y.slice()), t = zeros(size), z = zeros(size);
        for (let q = 0; q < size; q++) { t[q] = c[q] + b[q]; z[q] = dt * t[q] - g * (w[q] + y[q]); }
        const x0 = this.on0(a, t), x1 = this.on1(a, t), x2 = this.on2(z);
        lam = z; for (let q = 0; q < size; q++) lam[q] = t[q] - half[q] + dt * x0[q] + (dt - g) * x1[q] + x2[q];
        for (let m = 0; m < n; m++) {
          const q = i * n + m, e = cell[q], ua = u[e], ub = u[e + 1], uc = u[e + nx], ud = u[e + nx + 1], x = fx[q], l = ft[i], kl = K[m], k0 = K[m + 1], kr = K[m + 2]; let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
          for (let j = 0, f = (m + 1) * V; j < V; j++, f++) {    // no cross term at the ends of the v grid
            const inner = j > 0 && j < V - 1, vl = inner ? v[j - 1] : v[j] - 1, vr = inner ? v[j + 1] : v[j] + 1, up = f + V, dn = f - V, one = +inner, pp = up + one, pm = up - one, mp = dn + one, mm = dn - one;
            let o = k.slv_step(old[f], (dt - g) * t[dn], (dt - g) * t[f], (dt - g) * t[up], inner ? old[f] : 0, dt * t[pp], dt * t[pm], dt * t[mp], dt * t[mm], kl, k0, kr, vl, v[j], vr, ua, ub, uc, ud, x, l, h.xi, h.rho); s0 += o[1]; s1 += o[2]; s2 += o[3]; s3 += o[4];
            o = k.slv_step(y1[f], g * b[dn], g * b[f], g * b[up], inner ? r[f] : 0, dt / 2 * c[pp], dt / 2 * c[pm], dt / 2 * c[mp], dt / 2 * c[mm], kl, k0, kr, vl, v[j], vr, ua, ub, uc, ud, x, l, h.xi, h.rho); s0 += o[1]; s1 += o[2]; s2 += o[3]; s3 += o[4];
            o = k.slv_step(w1[f], g * c[dn], g * c[f], g * c[up], 0, 0, 0, 0, 0, kl, k0, kr, vl, v[j], vr, ua, ub, uc, ud, x, l, h.xi, h.rho); s0 += o[1]; s1 += o[2]; s2 += o[3]; s3 += o[4];
          }
          out[e] += s0; out[e + 1] += s1; out[e + nx] += s2; out[e + nx + 1] += s3;
        }
      }
      return out;
    };
    return [this.pay.map((y, i) => { const m = marg.get(this.upto[i]); return y.reduce((c, a, j) => c + a * m[j], 0); }), pull];
  }
}

const curvature = s => Array.from({length: s.n}, (_, i) => { const e = zeros(s.n); e[i] = 1; return s.rough(e)[1]; });    // the regularizer's second derivatives: it is quadratic
function solveSymmetric(A, b) {    // by Cholesky; null where A is not positive
  const n = b.length, L = A.map(r => r.slice()), x = Float64Array.from(b);
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { let s = L[i][j]; const a = L[i], c = L[j]; for (let l = 0; l < j; l++) s -= a[l] * c[l]; if (i === j) { if (!(s > 0)) return null; a[i] = sqrt(s); } else a[j] = s / c[j]; }
  for (let i = 0; i < n; i++) { let s = x[i]; for (let l = 0; l < i; l++) s -= L[i][l] * x[l]; x[i] = s / L[i][i]; }
  for (let i = n - 1; i >= 0; i--) { let s = x[i]; for (let l = i + 1; l < n; l++) s -= L[l][i] * x[l]; x[i] = s / L[i][i]; }
  return x;
}

// The logs that minimize the misfit plus the roughness over the start, by damped Gauss-Newton. The gradient is exact at each step.
// A row of the Jacobian is an adjoint sweep for one quote, so the Jacobian is only renewed after a step that did not cut the
// objective to a fifth. The damping follows how much of the gain that the quadratic model promised came true; the search ends once
// both the gain and the promise are small. Yields between sweeps, so that a caller can stop it or tell how far it is.
function* fitMesh(s, model, start, what, rounds = 25) {
  const n = s.n, R = curvature(s), M = s.q.length, w = s.q.map((x, i) => 2 * x[3] / s.noise ** 2 * s.steep[i] ** 2), rms = c => 1e4 * sqrt(s.q.reduce((e, [T, x, iv], i) => e + k.lv_error(c[i], x, T, iv)[0] ** 2, 0) / M);
  const value = u => { let c, pull; try { [c, pull] = model.sweep(u); } catch (e) { if (e instanceof Unstable) return {F: Infinity}; throw e; } const [a, bar] = s.misfit(c), [b, g] = s.rough(u.map((v, i) => v - start[i])); return {F: a + b, bar, g, c, pull}; };
  let u = start, now = value(u), damp = 1e-3, J = null, steps = 0;
  if (now.F === Infinity) throw new Unstable();
  while (steps < rounds) {
    const {F, bar, g, c, pull} = now, fresh = !J;
    if (fresh) { J = []; for (let i = 0; i < M; i++) { const e = zeros(M); e[i] = 1; J.push(pull(e)); yield {what, steps, rms: rms(c), share: (i + 1) / M}; } }
    const p = pull(bar), H = R.map(r => r.slice()), b = p.map((v, i) => -v - g[i]);
    for (let q = 0; q < M; q++) for (let i = 0; i < n; i++) { const a = w[q] * J[q][i]; if (a) for (let j = 0; j <= i; j++) H[i][j] += a * J[q][j]; }
    let next = null, to = null, hope = 0;
    while (damp < 1e8) {
      const d = solveSymmetric(H.map((r, i) => { const a = r.slice(); a[i] += damp * R[i][i]; return a; }), b);
      if (d) { const cut = min(1, 0.7 / d.reduce((m, v) => max(m, abs(v)), 0)); to = u.map((v, i) => v + cut * d[i]); next = value(to); hope = 0; for (let i = 0; i < n; i++) { let h = H[i][i] * d[i] / 2; for (let j = 0; j < i; j++) h += H[i][j] * d[j]; hope += cut * d[i] * (b[i] - cut * h); } yield {what, steps, rms: rms(c), share: 1}; if (next.F < F) break; }
      next = null; damp *= 8;
    }
    if (!next) { if (fresh) break; J = null; damp = 1e-3; continue; }
    const gain = F - next.F; u = to; now = next; steps++; damp *= gain > 0.75 * hope ? 0.2 : gain > 0.25 * hope ? 1 : 5;
    if (max(gain, hope) < 3e-3 * F + 1e-3 * M) break;
    if (next.F > 0.2 * F) J = null;
  }
  if (!J) { J = []; for (let i = 0; i < M; i++) { const e = zeros(M); e[i] = 1; J.push(now.pull(e)); yield {what, steps, rms: rms(now.c), share: (i + 1) / M}; } }
  const G = now.pull(now.bar).map((v, i) => v + now.g[i]), H = R.map(r => r.slice());
  for (let q = 0; q < M; q++) for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) H[i][j] += w[q] * J[q][i] * J[q][j];
  const d = solveSymmetric(H, G), left = d ? d.reduce((a, v, i) => a + v * G[i], 0) / 2 / (now.F + 1e-3 * M) : 1;    // the share of the objective that a full step still promises to remove
  return [u, now.c, steps, left];
}

// Static arbitrage in the quotes themselves, which no volatility surface can fit: a butterfly of neighbouring strikes, or a total
// variance that falls between expiries at one strike over the forward.
function sheetFaults(s, quotes) {
  const out = [], lines = s.T.map(T => s.q.map((x, i) => [x[1], quotes[i][1], k.bs_pv(1, x[1], T, 0, 0, x[2], 1)[0], x[2] ** 2 * T, x[0]]).filter(x => x[4] === T));
  lines.forEach((l, e) => {
    const x = [0, ...l.map(y => y[0])], c = [1, ...l.map(y => y[2])], slope = [...l.map((_, i) => (c[i + 1] - c[i]) / (x[i + 1] - x[i])), 0], d = l.map((_, i) => slope[i + 1] - slope[i]), i = d.indexOf(min(...d));    // a strike of zero is the forward itself, one without end is worth nothing
    if (d[i] < 0) out.push(`the quotes hold butterfly arbitrage at T=${g6(s.T[e])}, strikes ${l.slice(max(i - 1, 0), i + 2).map(y => g6(y[1])).join(', ')}`);
  });
  for (let e = 1; e < lines.length; e++) {
    const [a, b] = [lines[e - 1], lines[e]].map(l => [l.map(y => log(y[0])), l.map(y => y[3])]), kk = [...a[0], ...b[0]].sort((x, y) => x - y).filter(x => x >= max(a[0][0], b[0][0]) && x <= min(a[0].at(-1), b[0].at(-1))), d = kk.map(x => lerp(x, ...b) - lerp(x, ...a)), i = d.indexOf(min(...d));
    if (d[i] < 0) out.push(`the quotes hold calendar arbitrage between T=${g6(s.T[e - 1])} and T=${g6(s.T[e])}: total variance falls near k=${kk[i].toFixed(3)}`);
  }
  return out;
}
const otmVol = (call, x, T) => impliedVol(max(call - max(1 - x, 0), 1e-15), 1, x, T, 0, 0, x >= 1 ? 1 : -1);    // of an undiscounted call over the forward, from its out-of-the-money side

// .calibrate localvol or slv, for sorted quotes: yields its progress, returns the mesh, the quotes it was fitted to, and its smiles.
export function* calibrateMesh({calibrate: {kind, noise, nodes}, model: m}, quotes) {
  const at = `.calibrate ${kind}`, no = text => { throw new Refused(`${at}: ${text}`); }, expiries = [...new Set(quotes.map(x => x[0]))];
  if (expiries.length < 2) no(`the surface has ${expiries.length} expiry and needs 2`);
  for (const T of expiries) { const n = quotes.filter(x => x[0] === T).length; if (n < 3) no(`expiry ${g6(T)} has ${n} quotes and needs 3`); }
  quotes.forEach((x, i) => { if (i && x[0] === quotes[i - 1][0] && x[1] === quotes[i - 1][1]) no(`two quotes for T=${g6(x[0])} K=${g6(x[1])}`); });
  for (const [T, K, iv, w] of quotes) {
    if (w <= 0) no(`the weight of the quote T=${g6(T)} K=${g6(K)} must be positive`);
    if (!(iv >= 0.01 && iv <= 3)) no(`the quote T=${g6(T)} K=${g6(K)} has volatility ${g6(iv)}, outside 0.01 to 3`);
    if (abs(log(K / m.S0) - (m.r - m.q) * T) > 5 * iv * sqrt(T)) no(`the quote T=${g6(T)} K=${g6(K)} is over 5 standard deviations from the forward, where its price says nothing about volatility`);
  }
  const s = new Sheet(m, quotes, noise, nodes), rowsOf = u => Array.from({length: s.nt}, (_, e) => Array.from(u.slice(e * s.nx, (e + 1) * s.nx), exp)); let grid = new Line(s), [u, price, steps, left] = yield* fitMesh(s, grid, s.level, 'local volatility');
  const inner = Array.from(u, exp).filter((_, i) => i % s.nx && i % s.nx < s.nx - 1), few = v => +v.toPrecision(3), warnings = sheetFaults(s, quotes), mesh = {t: s.t, S: s.x.map(exp), vol: rowsOf(u)};
  if (max(...Array.from(u, (v, i) => i % s.nx && i % s.nx < s.nx - 1 ? abs(v - s.level[i]) : 0)) > log(5)) warnings.push(`the quotes ask for local volatility from ${few(min(...inner))} to ${few(max(...inner))}: they are close to arbitrage, or past it`);
  if (kind === 'slv') {
    grid = new Plane(s, m); let more;
    try { [u, price, more, left] = yield* fitMesh(s, grid, grid.project(u), 'leverage'); } catch (e) { if (!(e instanceof Unstable)) throw e; no(`no stable leverage: the local volatility of these quotes runs from ${few(min(...inner))} to ${few(max(...inner))}`); }
    steps += more; mesh.leverage = rowsOf(u);
  }
  if (left > 0.05) warnings.push(`the fit stopped after ${steps} steps short of its best: about ${(100 * min(left, 1)).toFixed(0)}% of its objective could still go`);
  yield {what: 'grid check', steps, rms: 1e4 * sqrt(s.q.reduce((e, [T, x, iv], i) => e + k.lv_error(price[i], x, T, iv)[0] ** 2, 0) / s.q.length), share: 1};
  let off = Infinity; try { const [c] = (kind === 'slv' ? new Plane(s, m, [360, 96, Math.ceil(2.25 * grid.nt), 1.5 * grid.per, 14]) : new Line(s, LINE_FINE)).sweep(u, false); off = 3e4 * sqrt(c.reduce((e, v, i) => e + ((v - price[i]) * s.steep[i]) ** 2, 0) / c.length); } catch (e) { if (!(e instanceof Unstable)) throw e; }    // a finer, wider grid moves by a third of the error or more
  if (off > 2) warnings.push(`the grid itself may be ${off === Infinity ? 'inf' : +off.toPrecision(2)} bps rms off under this mesh, whatever the error at the quotes says`);
  const rows = quotes.map(([T, K, iv], i) => [T, K, iv, otmVol(price[i], s.q[i][1], T)]), slices = expiries.map((T, e) => {
    const call = grid.calls[e], K = grid.k, ks = s.q.filter(x => x[0] === T).map(x => log(x[1])), a = min(...ks), b = max(...ks), pad = 0.25 * (b - a) + 0.02, kk = Array.from({length: 81}, (_, i) => a - pad + (b - a + 2 * pad) * i / 80);
    const w = kk.map(x => { const [i, c] = reading(K, exp(x)); return otmVol(c.reduce((p, y, j) => p + y * call[i + j], 0), exp(x), T) ** 2 * T; }), bend = Array.from(K, (_, i) => i && i < K.length - 1 ? 2 * ((call[i + 1] - call[i]) / (K[i + 1] - K[i]) - (call[i] - call[i - 1]) / (K[i] - K[i - 1])) / (K[i + 1] - K[i - 1]) : 0);
    return {T, k: kk, w, g: kk.map((x, i) => lerp(exp(x), K, bend) * exp(x) / k.smile_density(x, w[i], 1)[0])};
  });
  return {kind, params: [], mesh, rows, steps, left, grid_bps: off, slices, warnings};
}
