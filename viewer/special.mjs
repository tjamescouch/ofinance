// erf, erfc, the inverse normal distribution and log Gamma in float64, which JavaScript lacks.
import {ERFC} from './tables.mjs';

export function erfc(x) {
  const z = Math.abs(x), t = 2 / (2 + z), y = 2 * t - 1;    // erfc(z) = t exp(-z^2 + series), y in (-1, 1]
  let a = 0, b = 0;
  for (let i = ERFC.length - 1; i > 0; i--) { const c = 2 * y * a - b + ERFC[i]; b = a; a = c; }
  const r = t * Math.exp(-z * z + y * a - b + ERFC[0]);
  return x >= 0 ? r : 2 - r;
}

export function erf(x) {
  if (Math.abs(x) > 0.5) return 1 - erfc(x);
  let term = x, sum = x;    // Taylor, where 1 - erfc would cancel
  for (let n = 1; n < 20; n++) { term *= -x * x / n; sum += term / (2 * n + 1); }
  return 2 / Math.sqrt(Math.PI) * sum;
}

export const ncdf = x => 0.5 * erfc(-x / Math.SQRT2);

const A = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
const B = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
const C = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
const D = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
// Acklam's rational approximation, then one Halley step: exact to rounding.
export function ninv(p) {
  if (p > 0.5) return -ninv(1 - p);
  let x;
  if (p < 0.02425) {
    const q = Math.sqrt(-2 * Math.log(p));
    x = (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1);
  } else {
    const q = p - 0.5, r = q * q;
    x = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1);
  }
  const e = (ncdf(x) - p) * Math.sqrt(2 * Math.PI) * Math.exp(x * x / 2);
  return x - e / (1 + x * e / 2);
}

// log Gamma for x > 0: Stirling's series, after stepping up to where it is exact to rounding.
export function lgamma(x) {
  let f = 1; while (x < 12) f *= x++;
  const y = 1 / (x * x);
  return (x - 0.5) * Math.log(x) - x + 0.5 * Math.log(2 * Math.PI) - Math.log(f) + (1 / 12 - y * (1 / 360 - y * (1 / 1260 - y * (1 / 1680 - y * (1 / 1188 - y * 691 / 360360))))) / x;
}
