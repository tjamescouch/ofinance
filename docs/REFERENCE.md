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
| `basket` | `r`, with `.asset` and `.corr` | closed form for `exchange`, Monte Carlo (on WebGPU in the page) |

`S0` defaults to 100, `r` and `q` to 0. `cev` scales its volatility so that `sigma` is the lognormal volatility at `S0`. With `beta` below 1 the price can reach zero, and then it stays there: the PDE, the Monte Carlo paths and the Fokker–Planck density all take zero as absorbing, and the page says what share of the paths is there.

### Legs

| Kind | Needs | Also takes |
|---|---|---|
| `call`, `put` | `K T` | `ex=american`, `ex=bermudan dates=12`, `barrier=up-out\|up-in\|down-out\|down-in B= rebate=0` |
| `digital-call`, `digital-put`, `forward` | `K T` | |
| `asian-call`, `asian-put` | `K T` | `obs=12`, `avg=arith\|geom` |
| `lookback-call`, `lookback-put` | `T` | `K`; without it the strike floats |
| `basket-call`, `basket-put` | `K T` | `avg=geom`, `ex=bermudan dates=` |
| `bestof-call`, `bestof-put`, `worstof-call`, `worstof-put` | `K T` | `ex=bermudan dates=` |
| `range-accrual` | `T obs dates lo hi coupon` | `notional=100`, `ex=bermudan` |
| `autocall` | `T dates K trigger protect coupon` | `notional=100`, `ex=bermudan` |
| `exchange` | `T` | the first asset for the second |
| `zcb` | `T` | |
| `bond-call`, `bond-put` | `K T tau` | `tau` is the bond's life after `T` |

The basket, best-of, worst-of, `exchange`, `range-accrual` and `autocall` kinds belong to `.model basket`, where each asset counts as its price times its `w`. `avg=geom` pays on the geometric mean of the assets, not their sum. Two of them are notes, whose `coupon` is per year:

- **`range-accrual`** looks at the assets `obs` times. Each time all of them are from `lo` to `hi` it earns `notional · coupon · T / obs`, paid on the next of its `dates` coupon dates. It repays `notional` at `T`; with `ex=bermudan` the issuer may repay it on any earlier coupon date. `obs` is a multiple of `dates`.
- **`autocall`** ends on the first of its `dates` when the worst asset is at or above `trigger`, and pays `notional · (1 + coupon · t)`. Otherwise it pays at `T`: `notional` if the worst asset is at or above `protect`, else `notional` times the worst asset over `K`. With `ex=bermudan` the issuer may also end it on any earlier date, for the same amount.

On several assets `dates` and `obs` go up to 64, and these kinds and early exercise take up to 8 assets. `ex=american` is refused there, and so is an `exchange` with early exercise.

Spreads and straddles are several legs. What an engine cannot price is refused by name; nothing is quietly approximated.

### Greeks

Vega, Vanna and Volga are per 1.00 of volatility, Theta is per year, Rho per 1.00 of rate. Under Heston, Vega is the derivative by √v0. On several assets the table's Delta is the first asset's, with its name beside it. A second table gives the chosen leg's Delta and Vega for every asset, Γ for every pair of assets, and ∂ρ, the derivative by their correlation; hover for the ±. One that its ± cannot tell from zero is dimmed, with the ± beside it. For a bond, Rho and Gamma are the first and second derivatives by today's short rate.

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

- **PDE.** Crank–Nicolson in ln S with four backward-Euler half-steps after every kink. Early exercise is solved by policy iteration. Under Merton and Kou the jump integral is explicit, extrapolated to the middle of each step, with jumps past the edge of the grid added exactly. Short rates are solved in r, back from the bond's maturity, without using a bond formula. Heston uses an alternating-direction scheme on (S, v).
- **Dragging.** Each frame solves only the leg that moved, once, on a coarser grid, and reads both the table and the diagram from that solution. Prices in a frame are within 5e-4 of the full ones, or 5e-3 where Heston needs a grid; the full solve replaces them on release. A simulated leg keeps its last table price until then.
- **Monte Carlo.** Scrambled Sobol points, Brownian bridge, antithetic pairs and control variates. Heston's variance takes Andersen's quadratic-exponential step, so it is never negative. The Python and JavaScript engines draw the same numbers.
- **Early exercise on several assets** regresses the value one date later on the features now and on their moves over the step. The features are martingales with formulas: options on each asset, swaps between them, and an option on a lognormal stand-in for the basket. The first part says when to exercise; the second is a hedge. The normal equations of every date are factorized at once by Cholesky's method. The rule is then used on fresh paths, less the hedge's gains, for a **lower bound**; the best exercise with hindsight, less the same gains, is an **upper bound** by duality. Where the issuer chooses, the two change places. The table shows what the fitted rule gives, and both bounds under it.
- **Cross-Greeks** multiply what the hedge leaves over by Malliavin weights, built from the inverse of the correlation matrix, and add the hedge's own Greeks, which are formulas. No price is bumped, so jumps in the payoff do no harm.
- **WebGPU** also prices every leg on up to 8 assets, with its bounds and cross-Greeks, by the same steps in float32. If it is missing, or its equations come out too close to singular, float64 on the CPU answers instead and the page says so. It draws the path cloud for every model, in about 50 ms for 65,536 paths of 64 steps on an Apple-silicon Mac, against 0.4–1.5 s on the CPU. For a basket the cloud shows the basket's value; for short rates, the rate. It also gives the cloud's density, VaR and CVaR, in float32; the summary is taken in float64. Every other price and Greek in the table comes from the float64 engines. Under SABR, baskets and short rates, so do VaR and CVaR. Without WebGPU the CPU draws the same paths, and the page says so.
- **WebGPU is checked before it is believed**, because a driver or shader compiler can lose an instruction and raise no error; Apple's Metal compiler did so while this was built. When the page starts, two small fixed decks run in float32 and float64. Prices and bounds must agree to 1e-4 of their value, and Greeks to 1e-3 of the largest of their kind plus 0.05 standard errors; otherwise WebGPU stays off until the page is loaded again. That takes 0.3–0.7 s. The shaders differ from deck to deck, so 512 paths of every later result are replayed in float64 too, and the result is dropped if more than 2% of them differ or if the sums behind the Greeks are more than 1% out in most blocks of paths. The page then gives the reason and float64's answer.
- **Calibration.** Several starts of bounded L-BFGS-B with the exact gradient, then a check for butterfly and calendar arbitrage.

## Accuracy

Tolerances the tests enforce, on 300 seeded decks against QuantLib and for both engines:

| Result | Tolerance |
|---|---|
| closed forms, Fourier integrals and their Greeks | 1e-7 relative |
| one-dimensional PDE (jumps and short rates included), American exercise | 5e-4 of the price, or 5e-4 if the price is under 1 |
| Heston PDE | 1e-3, likewise |
| Monte Carlo | the larger of 3 standard errors and 5e-4 of S0 |
| early exercise on 2 or 3 assets | QuantLib's grid (2 assets) or quadrature (3) lies between the bounds, give or take 3 or 4 standard errors and 1e-3 or 1e-4 of the price |
| the same on 5 and 8 assets, geometric basket | likewise, and the lower bound within 2e-3 |
| cross-Greeks | 4 standard errors and 1–3% of the largest of their kind |
| WebGPU against float64 on several assets | 5e-5 of the price; Greeks 0.05 standard errors and 1e-3 of the largest |
| American Monte Carlo | not above the price of the same contract with 50 exercise dates; at most 1e-3 below it, beyond 3 standard errors |

## Limits

- **± covers sampling only.** CEV, SABR, CIR and Heston paths also carry an error from the time step, which shrinks as `steps` grows. That is why the Monte Carlo tolerance has a second term.
- **CEV with paths at zero.** Below `beta` 0.99 each step is a normal draw in S^(1−beta), cut off at zero, with the exact mean and variance of CEV over that step. In 54 cases, `beta` 0.05 to 0.9 and `sigma` 0.2 to 0.8 over half a year to 5 years, with up to 56% of the paths ending at zero, 65,536 paths of 64 steps came within 0.13% of S0 of the exact price, but for one: at `beta` 0.9, `sigma` 0.8 and 5 years a far call was 0.41% out, from sampling its long upper tail. The PDE was within 0.03% in all of them. With 4 steps the error reached 0.34%.
- **American Monte Carlo is a slightly low estimate**, because the fitted exercise rule is not quite the best one. Averaged over six seeds in sixteen GBM, CEV and Heston cases, it was at most 0.06% below the PDE price with the same 50 dates; the rule is fitted on one set of paths and valued on another, so it cannot be biased high. The PDE is the better number wherever both appear.
- **SABR's closed price is Hagan's expansion**, an approximation. Barriers and lookbacks under SABR come from Monte Carlo alone, which gives their price and its ± but no Greeks. With a strongly correlated volatility (nu 0.8, rho −0.6), 64 steps gave a knock-out 0.4% below its price at 256 steps, and lookbacks 0.3% below. Zero absorbs the forward. Early exercise and rebates are refused.
- **Early exercise on several assets** is known only to lie between its bounds. With 65,536 paths, assets at 15–35% volatility and correlation 0.3, the gap was:

  | Leg | 3 assets | 5 assets | 8 assets | WebGPU, 3 to 8 assets | Python, 3 to 8 assets |
  |---|---|---|---|---|---|
  | best-of call, 9 dates | 1.2% | 0.8% | 0.6% | 160–543 ms | 1.9–6.9 s |
  | worst-of put, 9 dates | 3.6% | 2.6% | 1.8% | 154–541 ms | 2.3–6.8 s |
  | basket put, 9 dates | 1.0% | 1.3% | 1.1% | 140–427 ms | 1.8–4.1 s |
  | callable range accrual, 48 looks | 0.03% | 0.2% | 0.3% | 486–1876 ms | 6.4–16 s |
  | callable autocall, 6 dates | 0.03% | 0.01% | 0.01% | 98–351 ms | 1.3–3.4 s |

  Times are on an Apple-silicon Mac. WebGPU's include the replay in float64 and were taken while the Mac was busy with other work; a leg's first run also compiles its shader, which took 0.1 s more. Where quadrature gives the exact value, the lower bound was within 0.15% of it, so most of the gap is above the price. The gap of a worst-of call is wider: 6.6% in one case. Without WebGPU the page needs about 18 s for the three legs of the example deck.
- **Cross-Greeks** are noisier than prices, and more so with more assets or a short first step. In the same decks the standard error of the largest Γ was 2–3% of it with 3 assets and 6–18% with 8. A callable range accrual near par has Greeks near zero, which are lost in the noise. There are none when the correlation matrix is close to singular (a smallest eigenvalue under about 1e-6), nor above 8 assets.
- **No PDE for SABR or baskets.** Early exercise of knock-ins, and rebates under jumps, are refused. A barrier option with early exercise is priced by the PDE alone.
- **The PDE under strong jumps** can miss the 5e-4 tolerance: of 880 random Merton and Kou prices with up to three jumps a year, 875 were within it of the Fourier price, and the worst was 1.3e-3 away.
- **Gamma, Vanna and Volga by Monte Carlo** are given under `gbm`, and under `cev` and `heston` for calls, puts and digitals that depend only on S at expiry. Under `cev`, once more than 1 path in 10,000 ends at zero, every Monte Carlo Greek is a central difference on the same draws, over 20% of S0 either side, or less where the volatility up to expiry is below 1: derivatives along single paths do not settle there. In six cases with up to 52% of the paths at zero, Delta and Vega had a standard error of at most 0.7% of their value, Gamma of 11%, and Vanna and Volga were noisier still; the PDE's Delta, Gamma and Vega are the better numbers there. Under `heston` the volatility derivatives are central differences over 5% of √v0 either side, which adds an error of up to about 0.3%. Vanna and Volga are noisiest when the variance often touches zero: in one such deck Volga's ± was 4% of its value. Barriers, averages and lookbacks have none beyond `gbm`, and the jump models and SABR have none at all.
- **The lookback formula** needs r ≠ q; otherwise the other engines answer.
- **Speed.** Measured in a browser on an Apple-silicon Mac, a typical drag frame takes about 1 ms or less with closed forms, 7 ms under Heston, and 3–10 ms with a one-dimensional PDE; American exercise under Heston takes 6 ms in Node. American exercise and knock-outs under jumps take 15–24 ms in Node, and a CIR bond option 7 ms. Two other cases miss 16 ms: a knock-in under Heston (18 ms in Node), and dragging a leg that only simulation can price, such as an arithmetic Asian under GBM (55 ms) or a barrier or lookback under SABR (about 60 and 100 ms in Node). A leg with early exercise on several assets takes about 0.4 s a frame. The first frame, and any frame that rescales the axis, computes every leg and takes longer.
- **Path reweighting** cannot reach further than the paths did. Above the model's own volatility the tails run short: at 120% of it, the top of the slider, the forward was up to 0.1% low in our measurements. The status line gives that error and how many equal paths the weighted ones are worth. It covers equity models and European legs, and its only target is a lognormal law; fitted quotes are not a target yet.

## Files

| Path | What it is |
|---|---|
| `sel/stochastic.sel` | every law, formula and payoff kernel |
| `src/live.py` | generates the kernels |
| `src/ofinance.py` | the reference engine, and a command line |
| `src/run.py` | serves the workbench locally |
| `viewer/finance.mjs`, `deck.mjs`, `special.mjs` | the browser engine |
| `src/multiasset.py`, `viewer/multiasset.mjs`, `gpu_multiasset.mjs` | early exercise and cross-Greeks on several assets: Python, JavaScript, WebGPU |
| `viewer/gpu.mjs`, `gpu_check.mjs`, `worker.mjs` | WebGPU paths; the check that WebGPU can be trusted; the background worker |
| `viewer/app.mjs`, `plot.mjs`, `presets.mjs`, `index.html` | the page |
| `tests/oracle.py`, `lattice.py` | the QuantLib decks and answers; quadrature on up to three assets |
