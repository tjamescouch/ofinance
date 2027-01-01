# Reference

## Decks

A deck is plain text. `*` or `#` starts a comment line, `;` comments out the rest of a line, `.end` stops reading. Times are in years, rates and volatilities are decimals per year.

| Card | Meaning |
|---|---|
| `.model KIND key=value …` | the law of the underlying; exactly one |
| `NAME QTY KIND key=value …` | a leg; a negative quantity is short |
| `.asset NAME S0= sigma= q=0 w=1` | an asset of `.model basket` |
| `.corr A B rho` | a correlation of two assets |
| `.quote T K iv [weight]` | a quoted implied volatility |
| `.calibrate heston`, `sabr beta=0.5` or `svi` | fit the quotes |
| `.mc paths=65536 steps=64 seed=1` | Monte Carlo; paths are a multiple of 64 |
| `.pde nx=800 nt=400` | the one-dimensional grid |
| `.hedge n=12,52,252 cost=0 paths=4096` | the hedging experiment; cost is a fraction of the value traded |

### Models

| Kind | Parameters | Prices from |
|---|---|---|
| `gbm` | `S0 r q sigma` | closed form, PDE, Monte Carlo |
| `cev` | `S0 r q sigma beta` | PDE, Monte Carlo |
| `heston` | `S0 r q v0 kappa theta xi rho` | Fourier integral, PDE, Monte Carlo |
| `sabr` | `S0 r q alpha beta rho nu` | Hagan's expansion, Monte Carlo |
| `merton` | `S0 r q sigma lambda muJ sigmaJ` | Fourier integral, PDE, Monte Carlo |
| `kou` | `S0 r q sigma lambda p eta1 eta2` | Fourier integral, PDE, Monte Carlo |
| `vasicek`, `cir` | `r0 kappa theta sigma` | closed form (not for CIR bond options), PDE, Monte Carlo |
| `hullwhite` | `r0 kappa sigma` | closed form, PDE, Monte Carlo |
| `basket` | `r`, with `.asset` and `.corr` | closed form for `exchange`, Monte Carlo |

`S0` defaults to 100, `r` and `q` to 0. `cev` scales its volatility so that `sigma` is the lognormal volatility at `S0`. With `beta` below 1 the price can reach zero, and then it stays there: the PDE, the Monte Carlo paths and the Fokker–Planck density all take zero as absorbing, and the page says what share of the paths is there. `beta` above 1 is refused, because Monte Carlo and the PDE do not agree there. CIR refuses a negative `r0`. Kou with `eta1` at most 2 has infinite second moment, and the page warns that Monte Carlo means and standard errors are unreliable.

### Legs

| Kind | Needs | Also takes |
|---|---|---|
| `call`, `put` | `K T` | `ex=american`, `ex=bermudan dates=12`, `barrier=up-out\|up-in\|down-out\|down-in B= rebate=0` |
| `digital-call`, `digital-put`, `forward` | `K T` | |
| `asian-call`, `asian-put` | `K T` | `obs=12`, `avg=arith\|geom` |
| `lookback-call`, `lookback-put` | `T` | `K`; without it the strike floats |
| `basket-call`, `basket-put`, `bestof-call`, `worstof-call` | `K T` | |
| `exchange` | `T` | the first asset for the second |
| `zcb` | `T` | |
| `bond-call`, `bond-put` | `K T tau` | `tau` is the bond's life after `T` |

Spreads and straddles are several legs. What an engine cannot price is refused by name; nothing is quietly approximated.

### Greeks

Vega, Vanna and Volga are per 1.00 of volatility, Theta is per year, Rho per 1.00 of rate. Under Heston, Vega is the derivative by √v0. For a bond, Rho and Gamma are the first and second derivatives by today's short rate.

## The workbench

- **Drag a strike or barrier**, or focus it with Tab and press ← → (Shift for larger steps). Only that number in the deck changes.
- **Hover or arrow-key** over a curve or surface for the values there. Drag a 3D surface to turn it, or hold Shift with the arrow keys.
- **⌘↵ / Ctrl↵** runs the deck. **SHARE** puts the whole deck in the link; nothing is uploaded. **CSV** saves the table.
- **Reweight to volatility**, on PATHS & DENSITY, gives the drawn paths new weights so that S is lognormal with the volatility you choose at every leg's expiry. The table then compares each leg before and after, with Black–Scholes at that volatility beside them. A leg that depends only on S at expiry should match Black–Scholes; for a barrier or an average, the difference is what the model's own paths add.
- Results that belong to the previous deck are dimmed until the new ones arrive.

## How it computes

`sel/stochastic.sel` states each law once. `src/live.py` has `sel2metal` differentiate and compile it into `viewer/stochastic.sel.mjs`, `viewer/stochastic.wgsl.mjs` and `src/_stochastic_gen.py`, which are committed. After editing the `.sel`:

```sh
SEL2METAL=path/to/sel2metal .venv/bin/python src/live.py
```

- **PDE.** Crank–Nicolson in ln S with four backward-Euler half-steps after every kink. Early exercise is solved by policy iteration. Under Merton and Kou the jump integral is explicit, extrapolated to the middle of each step, with jumps past the edge of the grid added exactly. Short rates are solved in r, back from the bond's maturity, without using a bond formula. Heston uses an alternating-direction scheme on (S, v). Differences are taken in S and the rates are fitted to each step, so a price linear in S is solved exactly and puts and calls keep their parity to 1e-10. In the browser the jump integral goes through a Fourier transform, whose rounding grows with the largest S on the grid: parity is 2e-10 at five jumps a year of size 0.5, and 6e-7 over three years at three a year of size 0.6. Under Heston the damping half-steps come only after expiry, not after a Bermudan date. Each price outside a drag is solved on two grids, one twice as coarse, and combined to cancel their leading error; short rates need only one.
- **Dragging.** Each frame solves only the leg that moved, once, on a coarser grid, and reads both the table and the diagram from that solution. Prices in a frame are within 5e-4 of the full ones, except where Heston needs a grid. There they are rough, and marked ≈ until the full solve replaces them: at the reference parameters of the tests American and Bermudan puts are about 0.01 off and knock-outs up to 0.06, and at a correlation of -0.95 an up-and-out call is up to 0.5 off. When several full solves are asked for in a row, only the newest waits its turn. A simulated leg keeps its last table price until then.
- **Monte Carlo.** Scrambled Sobol points, Brownian bridge, antithetic pairs and control variates. Heston's variance takes Andersen's quadratic-exponential step, so it is never negative. The Python and JavaScript engines draw the same numbers.
- **WebGPU** draws the path cloud for every model, in about 50 ms for 65,536 paths of 64 steps on an Apple-silicon Mac, against 0.4–1.5 s on the CPU. For a basket the cloud shows the basket's value; for short rates, the rate. It also gives the cloud's density, VaR and CVaR, in float32; the summary is taken in float64. Prices and Greeks in the table always come from the float64 engines. Under SABR, baskets and short rates, so do VaR and CVaR. Without WebGPU the CPU draws the same paths, and the page says so.
- **Calibration.** Several starts of bounded L-BFGS-B with the exact gradient, then a check for butterfly and calendar arbitrage.

## Accuracy

Tolerances the tests enforce, on 300 seeded decks against QuantLib and for both engines:

| Result | Tolerance |
|---|---|
| closed forms, Fourier integrals and their Greeks | 1e-7 relative |
| one-dimensional PDE (jumps and short rates included), American exercise | 5e-4 |
| Heston PDE | 1e-3 |
| Monte Carlo | the larger of 3 standard errors and 5e-4 of S0 |
| American Monte Carlo | not above the price of the same contract with 50 exercise dates; at most 1e-3 below it, beyond 3 standard errors |

## Limits

- **± covers sampling only.** CEV, SABR, CIR and Heston paths also carry an error from the time step, which shrinks as `steps` grows. That is why the Monte Carlo tolerance has a second term.
- **CEV with paths at zero.** Below `beta` 0.99 each step is a normal draw in S^(1−beta), cut off at zero, with the exact mean and variance of CEV over that step. In 54 cases, `beta` 0.05 to 0.9 and `sigma` 0.2 to 0.8 over half a year to 5 years, with up to 56% of the paths ending at zero, 65,536 paths of 64 steps came within 0.13% of S0 of the exact price, but for one: at `beta` 0.9, `sigma` 0.8 and 5 years a far call was 0.41% out, from sampling its long upper tail. The PDE was within 0.03% in all of them, and is now held to 5e-4 in the six cases the tests cover. Next to zero, where the variance of log S has no bound, the PDE cuts it at 10,000 over T: V is linear in S there, so the price does not notice, and rounding stays small. With 4 steps the error reached 0.34%.
- **American Monte Carlo is a slightly low estimate**, because the fitted exercise rule is not quite the best one. Averaged over six seeds, in one put under each of GBM, CEV, Heston, Merton and Kou, it was at most 0.07% below the PDE price with the same 50 dates; the rule is fitted on one set of paths and valued on another, so it cannot be biased high. The PDE is the better number wherever both appear.
- **SABR's closed price is Hagan's expansion**, an approximation. Barriers and lookbacks under SABR come from Monte Carlo alone, which gives their price and its ± but no Greeks. With a strongly correlated volatility (nu 0.8, rho −0.6), 64 steps gave a knock-out 0.4% below its price at 256 steps, and lookbacks 0.3% below. Zero absorbs the forward. Early exercise and rebates are refused.
- **No PDE for SABR or baskets.** Early exercise of knock-ins, and rebates under jumps, are refused. A barrier option with early exercise is priced by the PDE alone.
- **Other Heston prices by PDE**, on the ordinary grid, can miss 1e-3 too, without a notice. In 84 random markets with correlations from -0.4 to -0.9, 40 of the American, Bermudan and barrier prices did, by up to 9e-3; the worst were Bermudan puts over three years with a volatile variance.
- **How far the Heston grid reaches** follows from the moments of S, not from a number of standard deviations: with a volatile variance and a positive correlation the upper tail of log S is fat. The chance of ending past an open end of the grid is at most 1 in 1,000, weighted by S at the lower end, and what that cost was below 1e-4 in the three-year decks we tried. With v0 0.02, kappa 0.5, theta 0.03, xi 1.2 and rho 0.6, a call at 75 that knocks in or out at 85 over three years is within 2e-4 of a much finer and wider grid. A European knock-in is the Fourier price of the plain option less the knock-out.
- **Heston barriers where the value jumps**, that is where the option would be worth something other than the rebate at the barrier, are solved on a finer grid if the correlation makes the variance fall on the way there. The page then takes about ten seconds. At the tests' parameters they are within 1e-3 of QuantLib, for correlations from -0.7 to 0.95. The limit is not reached when the variance is low and moves a lot: with v0 0.02, kappa 1, theta 0.03, xi 0.9 and rho -0.7, an up-and-out call at 100 is within 3e-3 for a barrier of 115 over one year and within 1e-2 for 130 over three. Two outside solvers differ from each other by 5e-3 and 1.4e-2 there. Such a price comes with a notice of its own, given when a grid half as fine that reaches further moves it by more than 1.8e-3. In 31 decks, held to a much finer grid of our own, the notice came with all 10 prices off by more than 1e-3 (the worst by 2.3e-3), and with 5 others. Theta is held to a finer grid of our own, within 5e-3 a year.
- **Heston Theta and Rho.** Theta is calendar Theta per year, Rho per 1.00 of rate: a call's Rho is positive and a put's negative, as QuantLib has them. Fourier Theta and Rho match finite differences of QuantLib's analytic Heston engine within 1e-6. The PDE's European Theta matches within 1e-3 and Rho within 1e-2: on a two-year put at 120, Rho was 8.3e-3 out. The table uses the Fourier numbers wherever they exist.
- **Gamma, Vanna and Volga by Monte Carlo** are given under `gbm`, and under `cev` and `heston` for calls, puts and digitals that depend only on S at expiry. Under `cev`, once more than 1 path in 10,000 ends at zero, every Monte Carlo Greek is a central difference on the same draws, over 20% of S0 either side, or less where the volatility up to expiry is below 1: derivatives along single paths do not settle there. In six cases with up to 52% of the paths at zero, Delta and Vega had a standard error of at most 0.7% of their value, Gamma of 11%, and Vanna and Volga reached 42% and 70%; the page shows the PDE's there. Its Vanna and Volga come from the derivatives of the scheme: against a Richardson difference of the exact law, Vanna is within 1e-5 and Volga within 2e-3. Volga is not given with early exercise, and Bermudan Vanna moves from grid to grid, because exercise prices fall between nodes: by 0.8% in the median case, but by 14% in the worst, a put with 12 dates at `beta` 0.9. The page prints ± beside every simulated Greek, but not beside the book's total. For a Heston digital the table's Vanna and Volga are simulated, and the diagram's come from the PDE on one grid: within 3% of the curve's peak at v0 0.04, kappa 1.5, theta 0.05, xi 0.5, rho -0.7 and one year. In 30 random markets with v0 from 0.01 to 0.09, xi from 0.2 to 1 and rho from -0.9 to 0.5 the largest error along the curve was below 1% in the median one, above 3% in nine, and 12% in the worst, over three years with xi 0.75 and rho -0.81. Under `heston` the volatility derivatives are central differences over 5% of √v0 either side, which adds an error of up to about 0.3%. Vanna and Volga are noisiest when the variance often touches zero: in one such deck Volga's ± was 4% of its value. Barriers, averages and lookbacks have none beyond `gbm`, and the jump models and SABR have none at all.
- **The lookback formula** needs r ≠ q; otherwise the other engines answer.
- **Speed.** Measured in a browser on an Apple-silicon Mac, a typical drag frame takes about 1 ms or less with closed forms, 7 ms under Heston, and 3–10 ms with a one-dimensional PDE; American exercise under Heston takes 6 ms in Node. American exercise and knock-outs under jumps take 15–34 ms in Node, knock-ins 47–64 ms, and a CIR bond option 7 ms. Two other cases miss 16 ms: a knock-in under Heston (18–24 ms in Node), and dragging a leg that only simulation can price, such as an arithmetic Asian under GBM (55 ms) or a barrier or lookback under SABR (about 60 and 100 ms in Node). The first frame, and any frame that rescales the axis, computes every leg and takes longer.
- **Path reweighting** cannot reach further than the paths did. Above the model's own volatility the tails run short: at 120% of it, the top of the slider, the forward was up to 0.1% low in our measurements. The status line gives that error and how many equal paths the weighted ones are worth. It covers equity models and European legs, and its only target is a lognormal law; fitted quotes are not a target yet.

## Files

| Path | What it is |
|---|---|
| `sel/stochastic.sel` | every law, formula and payoff kernel |
| `src/live.py` | generates the kernels |
| `src/ofinance.py` | the reference engine, and a command line |
| `src/run.py` | serves the workbench locally |
| `viewer/finance.mjs`, `deck.mjs`, `special.mjs` | the browser engine |
| `viewer/gpu.mjs`, `worker.mjs` | WebGPU paths; the background worker |
| `viewer/app.mjs`, `plot.mjs`, `presets.mjs`, `index.html` | the page |
| `tests/oracle.py` | the QuantLib decks and answers |
