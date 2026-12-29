// Drawing. One plot area is a 10 x 8 graticule with calibrated divisions; series differ by dash and weight, and carry their name.
export const DASH = [[], [7, 4], [2, 3], [10, 3, 2, 3], [14, 5], [4, 2, 1, 2]];
export const FONT = '11px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace';
export const INK = {hi: '#fafafa', mid: '#b4b4bb', low: '#85858c', grid: '#222225', axis: '#3a3a40'};

export const fmt = (v, n = 4) => v === null || v === undefined || !Number.isFinite(v) ? '—' : Math.abs(v) >= 1e6 || (v !== 0 && Math.abs(v) < 1e-4) ? v.toExponential(2) : String(+v.toPrecision(n));

// n round divisions that cover [lo, hi].
export function divisions(lo, hi, n) {
  if (!(hi > lo)) { const p = Math.abs(lo) * 0.1 || 1; lo -= p; hi = lo + 2 * p; }
  if (Math.abs(lo) < 1e-6 * hi) lo = 0; if (Math.abs(hi) < -1e-6 * lo) hi = 0;
  const raw = (hi - lo) / n; let e = 10 ** Math.floor(Math.log10(raw));
  for (let i = 0; i < 3; i++) for (const s of [1, 1.5, 2, 2.5, 3, 4, 5, 7.5].map(k => k * 10 ** (Math.floor(Math.log10(raw)) + i))) { e = s; const a = Math.floor(lo / s + 1e-9) * s; if (s >= raw * 0.999 && a + n * s >= hi - 1e-9 * s) return {lo: a, hi: a + n * s, step: s, n}; }
  return {lo, hi: lo + n * e, step: e, n};
}

export function fit(canvas) {
  const r = canvas.getBoundingClientRect(), d = Math.min(3, devicePixelRatio || 1), w = Math.max(1, r.width), h = Math.max(1, r.height);
  if (canvas.width !== Math.round(w * d) || canvas.height !== Math.round(h * d)) { canvas.width = Math.round(w * d); canvas.height = Math.round(h * d); }
  const c = canvas.getContext('2d'); c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, w, h); c.font = FONT; c.lineJoin = 'round';
  return {c, w, h};
}

// Graticule in a box {x, y, w, h}; returns the maps between data and pixels.
export function frame(c, box, X, Y, {xName = '', yName = '', labels = true} = {}) {
  const px = v => box.x + (v - X.lo) / (X.hi - X.lo) * box.w, py = v => box.y + box.h - (v - Y.lo) / (Y.hi - Y.lo) * box.h;
  c.lineWidth = 1; c.setLineDash([]);
  for (let i = 0; i <= X.n; i++) { const x = Math.round(box.x + i * box.w / X.n) + 0.5; c.strokeStyle = i % 5 ? INK.grid : INK.axis; c.beginPath(); c.moveTo(x, box.y); c.lineTo(x, box.y + box.h); c.stroke(); }
  for (let i = 0; i <= Y.n; i++) { const y = Math.round(box.y + i * box.h / Y.n) + 0.5; c.strokeStyle = i % 4 ? INK.grid : INK.axis; c.beginPath(); c.moveTo(box.x, y); c.lineTo(box.x + box.w, y); c.stroke(); }
  if (labels) {
    c.fillStyle = INK.low; c.textAlign = 'center'; c.textBaseline = 'top'; const every = box.w / X.n < 46 ? 2 : 1;
    for (let i = 0; i <= X.n; i += every) c.fillText(fmt(X.lo + i * X.step, 5), box.x + i * box.w / X.n, box.y + box.h + 5);
    c.textAlign = 'right'; c.textBaseline = 'middle'; const ev = box.h / Y.n < 16 ? 2 : 1;
    for (let i = 0; i <= Y.n; i += ev) c.fillText(fmt(Math.abs(Y.lo + i * Y.step) < 1e-9 * Y.step ? 0 : Y.lo + i * Y.step, 4), box.x - 6, box.y + box.h - i * box.h / Y.n);
    c.fillStyle = INK.mid; c.textAlign = 'left'; c.textBaseline = 'bottom'; c.fillText(yName, box.x, box.y - 5);
    c.textAlign = 'right'; c.fillText(xName, box.x + box.w, box.y - 5);
  }
  return {px, py, ix: p => X.lo + (p - box.x) / box.w * (X.hi - X.lo), iy: p => Y.lo + (box.y + box.h - p) / box.h * (Y.hi - Y.lo), box};
}

export function line(c, box, xs, ys, {dash = [], width = 1.6, color = INK.hi, alpha = 1} = {}) {
  c.save(); c.beginPath(); c.rect(box.x, box.y, box.w, box.h); c.clip();
  c.strokeStyle = color; c.lineWidth = width; c.globalAlpha = alpha; c.setLineDash(dash); c.beginPath();
  let pen = false; for (let i = 0; i < xs.length; i++) { if (!Number.isFinite(ys[i]) || !Number.isFinite(xs[i])) { pen = false; continue; } if (pen) c.lineTo(xs[i], ys[i]); else c.moveTo(xs[i], ys[i]); pen = true; }
  c.stroke(); c.restore();
}

export function tag(c, text, x, y, {align = 'left', color = INK.mid} = {}) {
  c.textAlign = align; c.textBaseline = 'middle'; const w = c.measureText(text).width, x0 = align === 'left' ? x : align === 'right' ? x - w : x - w / 2;
  c.fillStyle = 'rgba(10,10,10,.84)'; c.fillRect(x0 - 3, y - 7, w + 6, 14); c.fillStyle = color; c.fillText(text, x, y);
}

// Column histograms as phosphor: brightness is the square root of the share of paths in a cell.
export function phosphor(columns, rows) {
  const img = new OffscreenCanvas(columns.length, rows), c = img.getContext('2d'), d = c.createImageData(columns.length, rows);
  columns.forEach((h, i) => { let top = 0, sum = 0; for (const v of h) { top = Math.max(top, v); sum += v; } top = Math.max(1, Math.min(top, sum * 0.12)); for (let j = 0; j < rows; j++) { const o = 4 * ((rows - 1 - j) * columns.length + i); d.data[o] = d.data[o + 1] = 236; d.data[o + 2] = 240; d.data[o + 3] = 175 * Math.sqrt(Math.min(1, h[j] / top)); } });
  c.putImageData(d, 0, 0); return img;
}

// A surface z[row][col] over (x, y) as a wireframe with hidden faces painted out, far to near.
export class Surface {
  constructor() { this.yaw = -0.7; this.pitch = 0.52; this.node = null; }
  draw(canvas, s) {
    const {c, w, h} = fit(canvas), {x, y, z} = s, flat = z.flat().filter(Number.isFinite); this.points = [];
    if (!flat.length) return;
    let lo = Math.min(...flat), hi = Math.max(...flat); if (s.clip) { const q = flat.slice().sort((a, b) => a - b); hi = Math.min(hi, q[Math.floor(0.995 * (q.length - 1))] * 1.15); } const Z = divisions(lo, hi, 4); lo = Z.lo; hi = Z.hi;
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch), nx = x.length - 1, ny = y.length - 1;
    const unit = (a, b, e) => { const u = a - 0.5, v = b - 0.5, t = (e - 0.5) * 0.62, p = u * cy - v * sy, q = u * sy + v * cy; return [p, -(t * cp + q * sp), q * cp - t * sp]; };
    const ends = [-0.2, 1.2].flatMap(a => [-0.2, 1.2].map(b => unit(a, b, 0))).concat([0, 1].flatMap(a => [0, 1].map(b => unit(a, b, 1)))), xs = ends.map(p => p[0]), ys = ends.map(p => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const size = Math.min((w - 90) / (x1 - x0), (h - 74) / (y1 - y0)), at = (a, b, e) => { const p = unit(a, b, e); return [w / 2 + (p[0] - (x0 + x1) / 2) * size, h / 2 + 8 + (p[1] - (y0 + y1) / 2) * size, p[2]]; };
    const fx = i => (x[i] - x[0]) / (x[nx] - x[0]), fy = j => (y[j] - y[0]) / (y[ny] - y[0]), fz = v => (Math.min(v, hi) - lo) / (hi - lo);
    const path = (pts, close) => { c.beginPath(); pts.forEach((p, i) => i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])); if (close) c.closePath(); };
    c.strokeStyle = INK.grid; for (let i = 0; i <= 10; i++) { path([at(i / 10, 0, 0), at(i / 10, 1, 0)]); c.stroke(); } for (let i = 0; i <= 8; i++) { path([at(0, i / 8, 0), at(1, i / 8, 0)]); c.stroke(); }
    const P = z.map((row, j) => row.map((v, i) => Number.isFinite(v) ? at(fx(i), fy(j), fz(v)) : null)); this.points = P;
    const faces = []; for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const q = [P[j][i], P[j][i + 1], P[j + 1][i + 1], P[j + 1][i]]; if (q.every(Boolean)) faces.push([q[0][2] + q[1][2] + q[2][2] + q[3][2], q, (z[j][i] + z[j + 1][i + 1]) / 2]); }
    faces.sort((a, b) => b[0] - a[0]); c.lineWidth = 0.8;
    for (const [, q, v] of faces) { const g = Math.max(0, Math.min(1, fz(v))); path(q, true); const k = Math.round(16 + 62 * g); c.fillStyle = `rgb(${k},${k},${k + 2})`; c.fill(); const e = Math.round(110 + 120 * g); c.strokeStyle = `rgb(${e},${e},${e + 3})`; c.stroke(); }
    if (s.trace) { c.strokeStyle = '#fff'; c.lineWidth = 2; c.setLineDash([6, 4]); path(s.trace.map(([a, b, e]) => at((a - x[0]) / (x[nx] - x[0]), (b - y[0]) / (y[ny] - y[0]), fz(e)))); c.stroke(); c.setLineDash([]); }
    c.lineWidth = 1; c.strokeStyle = INK.axis;
    const nearY = cy > 0 ? 0 : 1, nearX = sy > 0 ? 0 : 1, side = 1 - nearX;    // label the edges that face the viewer
    c.fillStyle = INK.low; c.textBaseline = 'middle';
    for (let i = 0; i <= 5; i++) { const p = at(i / 5, nearY, 0), o = at(i / 5, nearY ? 1.07 : -0.07, 0); c.textAlign = 'center'; c.fillText((s.xText ?? fmt)(x[0] + (x[nx] - x[0]) * i / 5, 4), o[0], o[1] + 4); path([p, at(i / 5, nearY ? 1.025 : -0.025, 0)]); c.stroke(); }
    for (let i = 0; i <= 4; i++) { const o = at(nearX ? 1.07 : -0.07, i / 4, 0); c.textAlign = 'center'; c.fillText(fmt(y[0] + (y[ny] - y[0]) * i / 4, 3), o[0], o[1] + 4); path([at(nearX, i / 4, 0), at(nearX ? 1.025 : -0.025, i / 4, 0)]); c.stroke(); }
    const post = [[nearX, 1 - nearY], [side, nearY]].map(([a, b]) => [a, b, at(a, b, 0)[0]]).sort((a, b) => a[2] - b[2])[0];
    path([at(post[0], post[1], 0), at(post[0], post[1], 1)]); c.stroke(); for (let i = 0; i <= 4; i++) { const p = at(post[0], post[1], i / 4); c.textAlign = 'right'; c.fillText((s.zText ?? fmt)(lo + (hi - lo) * i / 4), p[0] - 7, p[1]); }
    c.fillStyle = INK.mid; let p = at(0.5, nearY ? 1.17 : -0.17, 0); c.textAlign = 'center'; c.fillText(s.xName, p[0], p[1] + 6); p = at(nearX ? 1.19 : -0.19, 0.5, 0); c.fillText(s.yName, p[0], p[1] + 6); p = at(post[0], post[1], 1); c.fillText(s.zName, p[0], p[1] - 15);
    if (this.node) { const q = P[this.node[1]]?.[this.node[0]]; if (q) { const base = at(fx(this.node[0]), fy(this.node[1]), 0); c.strokeStyle = '#777'; c.setLineDash([2, 3]); path([base, q]); c.stroke(); c.setLineDash([]); c.beginPath(); c.arc(q[0], q[1], 5, 0, 7); c.fillStyle = '#fff'; c.fill(); c.strokeStyle = '#0a0a0a'; c.lineWidth = 2; c.stroke(); } }
  }
  pick(px, py) { let best = 900, got = null; this.points?.forEach((row, j) => row.forEach((p, i) => { if (p) { const d = (p[0] - px) ** 2 + (p[1] - py) ** 2; if (d < best || (got && d < best + 4 && p[2] < this.points[got[1]][got[0]][2])) { best = d; got = [i, j]; } } })); return got; }
}
