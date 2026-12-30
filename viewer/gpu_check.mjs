// Whether WebGPU computes what it was told to. A driver or shader compiler can lose an instruction and raise no error, so nothing
// from it is shown before one fixed deck has come out the same in float32 and float64. That covers the shaders of that deck alone;
// every later result has some of its own paths replayed in float64 as well (audit in gpu.mjs and gpu_multiasset.mjs).
import {parse} from './deck.mjs';
import {Draws, brownian, grid} from './finance.mjs';
import {openGpu, simulateOnGpu, Mismatch} from './gpu.mjs';
import {priceLegOnGpu} from './gpu_multiasset.mjs';
import {priceLeg} from './multiasset.mjs';

export const PRICE = 1e-4, GREEK = 1e-3, NOISE = 0.05;    // of the price; of the largest Greek of its kind, plus this many standard errors
// 16 looks and both kinds of choice: the shape that Metal's compiler once got wrong, and every pass of the shader.
const SEVERAL = `.model basket r=0.05
.mc paths=2048
.asset A S0=100 q=0.01 sigma=0.3
.asset B S0=95 sigma=0.35
.corr A B 0.4
RANGE 1 range-accrual T=2 obs=16 dates=4 lo=75 hi=125 coupon=0.3 ex=bermudan
WORST 1 worstof-put K=100 T=1 ex=bermudan dates=4`;
const PATHS = '.model gbm S0=100 r=0.04 q=0.01 sigma=0.25\n.mc paths=2048 steps=16\nA 1 call K=100 T=1';

// '' if WebGPU can be trusted, else what is wrong with it.
export async function check(device) {
  try {
    const one = parse(PATHS), {model, assets, corr, legs, mc} = parse(SEVERAL);
    await simulateOnGpu(device, one, grid(one.model, one.legs, one.mc.steps, true));
    for (const g of legs) {
      const a = await priceLegOnGpu(device, model, assets, corr, g, mc.paths, mc.seed), b = priceLeg(model, assets, corr, g, mc.paths, mc.seed, {Draws, brownian});
      for (const n of ['PV', 'lower', 'upper']) if (!(Math.abs(a[n] - b[n]) <= PRICE * Math.abs(b[n]))) throw new Mismatch(`${g.name} came out at ${a[n].toPrecision(7)}, and in float64 at ${b[n].toPrecision(7)}`);
      for (const n of ['Delta', 'Vega', 'Gamma', 'Corr']) {
        const [x, y, se] = [a.cross[n], b.cross[n], b.cross[n + '_se']].map(v => v.flat()), most = Math.max(...y.map(Math.abs));
        if (!y.every((v, i) => Math.abs(x[i] - v) <= NOISE * se[i] + GREEK * most)) throw new Mismatch(`the ${n} of ${g.name} differs from float64's`);
      }
    }
    return '';
  } catch (e) { return e.message.split('\n')[0]; }
}

// A checked device, or an error that says why there is none. One that failed stays off until the page is loaded again.
let off = '', pending = null;
export function openChecked() {
  if (off) return Promise.reject(new Error(off));
  return pending ??= (async () => {
    const device = await openGpu();
    if (!device) { pending = null; throw new Error('WebGPU is unavailable here'); }
    let lost = false; device.lost.then(() => { lost = true; pending = null; });
    const wrong = await check(device);
    if (wrong) { pending = null; if (!lost) off = `WebGPU is off, because it failed its check against float64: ${wrong}`; device.destroy(); throw new Error(off || 'WebGPU was lost during its check'); }
    return device;
  })().catch(e => { pending = null; throw e; });
}
