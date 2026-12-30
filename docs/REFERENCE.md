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
| `.calibrate localvol noise=1 nodes=24` | fit a mesh of local volatility σ(t, S) to the quotes |
| `.calibrate slv noise=1 nodes=24` | fit a mesh of leverage L(t, S) on the volatility of `.model heston` |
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

`S0` defaults to 100, `r` and `q` to 0. `cev` scales its volatility so that `sigma` is the lognormal volatility at `S0`. With `beta` below 1 the price can reach zero, and then it stays there: the PDE, the Monte Carlo paths and the Fokker–Planck density all take zero as absorbing, and the page says what share of the paths is there.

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

### Volatility meshes

`localvol` fits dS/S = (r − q) dt + σ(t, S) dW. `slv` fits dS/S = (r − q) dt + L(t, S) √v dW with v from the `.model heston` card, whose `v0 kappa theta xi rho` stay as given. The mesh has a row at time 0 and at each expiry, and up to `nodes` spots (8 to 60): the strikes and S0 where they are far enough apart, points between them, and one past either end. Between nodes the logarithm is linear in t and ln S; past the edges it is flat.

The fit minimizes Σ weight · (error / `noise`)² plus a roughness: the squared second derivative in ln S and the squared change over √t, with a weak pull to the starting level. `noise` is the size of error, in basis points of volatility, that the quotes are trusted to (0.01 to 1000). Raise it for rough quotes: a smoother surface then fits them less closely.

Refused by name: fewer than two expiries, fewer than three quotes at an expiry, the same quote twice, a volatility outside 0.01 to 3, a strike more than 5 standard deviations from the forward, `slv` without `.model heston`, and quotes for which no stable leverage exists.

Two checks follow every fit, because a small error at the quotes does not prove a good surface:

- **The grid.** The fitted mesh is priced again on a finer, wider grid, and three times the RMS change is reported as what the grid may be off by. Over 2 bps it is a warning.
- **The search.** A fit that ran out of steps while more than 5% of its objective could still go says so.

The fitted mesh is shown and audited, but legs are still priced under the `.model` card, and the view says so.

## The workbench

- **Drag a strike or barrier**, or focus it with Tab and press ← → (Shift for larger steps). Only that number in the deck changes.
- **Hover or arrow-key** over a curve or surface for the values there. Drag a 3D surface to turn it, or hold Shift with the arrow keys.
- **⌘↵ / Ctrl↵** runs the deck. **SHARE** puts the whole deck in the link; nothing is uploaded. **CSV** saves the table.
- **Reweight to volatility**, on PATHS & DENSITY, gives the drawn paths new weights so that S is lognormal with the volatility you choose at every leg's expiry. The table then compares each leg before and after, with Black–Scholes at that volatility beside them. A leg that depends only on S at expiry should match Black–Scholes; for a barrier or an average, the difference is what the model's own paths add.
- **On CALIBRATION**, a fitted mesh has buttons for the smiles, the residuals, the local volatility and, under `slv`, the leverage. A long fit says how far it is, and the other views stay usable while it runs.
- Results that belong to the previous deck are dimmed until the new ones arrive.

## How it computes

`sel/stochastic.sel` states each law once. `src/live.py` has `sel2metal` differentiate and compile it into `viewer/stochastic.sel.mjs`, `viewer/stochastic.wgsl.mjs` and `src/_stochastic_gen.py`, which are committed. After editing the `.sel`:

```sh
SEL2METAL=path/to/sel2metal .venv/bin/python src/live.py
```

- **PDE.** Crank–Nicolson in ln S with four backward-Euler half-steps after every kink. Early exercise is solved by policy iteration. Under Merton and Kou the jump integral is explicit, extrapolated to the middle of each step, with jumps past the edge of the grid added exactly. Short rates are solved in r, back from the bond's maturity, without using a bond formula. Heston uses an alternating-direction scheme on (S, v).
- **Dragging.** Each frame solves only the leg that moved, once, on a coarser grid, and reads both the table and the diagram from that solution. Prices in a frame are within 5e-4 of the full ones, or 5e-3 where Heston needs a grid; the full solve replaces them on release. A simulated leg keeps its last table price until then.
- **Monte Carlo.** Scrambled Sobol points, Brownian bridge, antithetic pairs and control variates. Heston's variance takes Andersen's quadratic-exponential step, so it is never negative. The Python and JavaScript engines draw the same numbers.
- **WebGPU** draws the path cloud for every model, in about 50 ms for 65,536 paths of 64 steps on an Apple-silicon Mac, against 0.4–1.5 s on the CPU. For a basket the cloud shows the basket's value; for short rates, the rate. It also gives the cloud's density, VaR and CVaR, in float32; the summary is taken in float64. Prices and Greeks in the table always come from the float64 engines. Under SABR, baskets and short rates, so do VaR and CVaR. Without WebGPU the CPU draws the same paths, and the page says so.
- **Calibration.** Several starts of bounded L-BFGS-B with the exact gradient, then a check for butterfly and calendar arbitrage.
- **Mesh calibration.** One forward sweep prices every quote: Dupire's equation in K / F for `localvol` (400 × 160 grid), the Fokker–Planck equation of (S / F, v) for `slv` (240 × 48 × 90, Craig–Sneyd splitting, with more steps where the expiries lie far apart, since the split is only stable while σ²Δt / Δx² stays bounded). The adjoint of the same discrete steps, with each step's derivative from `sel/stochastic.sel`, gives the exact gradient, and one adjoint sweep per quote gives the rows of a damped Gauss–Newton step. `slv` starts from the leverage σ(t, S) / √E[v | S] of the fitted local volatility.

## Accuracy

Tolerances the tests enforce, on 300 seeded decks against QuantLib and for both engines:

| Result | Tolerance |
|---|---|
| closed forms, Fourier integrals and their Greeks | 1e-7 relative |
| one-dimensional PDE (jumps and short rates included), American exercise | 5e-4 of the price, or 5e-4 if the price is under 1 |
| Heston PDE | 1e-3, likewise |
| Monte Carlo | the larger of 3 standard errors and 5e-4 of S0 |
| American Monte Carlo | not above the price of the same contract with 50 exercise dates; at most 1e-3 below it, beyond 3 standard errors |

For volatility meshes, on sheets of 6 to 66 quotes made by a Heston model or by QuantLib from a known local volatility:

| Result | Tolerance | Measured |
|---|---|---|
| adjoint gradient against central differences, relative to its norm, from a day to three years, with weights from 0.01 to 100 and `xi` from 0.02 to 1.5 | 1e-7 at a bump of 1e-4 | error falls as the bump squared |
| fitted against quoted volatility | 0.5 bps RMS, 2 bps at worst | 0.38 and 1.6 bps |
| QuantLib's price of the fitted mesh, as volatility (`slv` at `xi` up to 0.6, `rho` down to -0.6) | 2 bps RMS, 5 bps at worst | 1.0 and 2.4 bps |
| known local volatility, within one standard deviation of spot | 50 bps RMS | 10 bps |
| Python against JavaScript, fitted volatilities | 1e-6 bps | 1e-9 bps |

## Limits

- **A mesh is only known where there are quotes.** Between the strikes of a 20-quote sheet its smiles were within 3 bps of the truth, but up to 63 bps off in the quarter-width drawn past the outer strikes; with three strikes per expiry, 39 bps between them and 181 past them.
- **Rough quotes.** With 5 bps of random error in 66 quotes and `noise=5`, the fit came within 3.6 bps RMS of the clean surface (`slv` 4.0), and within 4.7 (4.9) at `noise=1`. With 20 bps and `noise=20`, 10.7.
- **Quotes that hold arbitrage** cannot be fitted by any surface. The fault is named with its expiry and strikes, the error stays visible in the residuals, and the fit is not repaired.
- **Strong volatility of variance** under `slv` outruns the grid. QuantLib's price of the fitted mesh differed by 4 bps RMS at `xi` 1 and `kappa` 1, by 17 at `xi` 1.5, and by 3 at `xi` 0.6 with `rho` -0.95, against 1 bp or less at `xi` 0.3 to 0.6 with milder `rho`. The grid check warned of all of these. With 66 quotes at `rho` -0.95 the density broke down, and the fit was refused.
- **Time to fit a mesh** in Node on an Apple-silicon Mac: 20 quotes 0.9 s (`slv` 5 s), 66 quotes 3 s (12 s), 250 quotes over ten expiries 5 to 7 s (33 to 40 s). Expiries far apart need more steps under `slv`: 9 quotes at 1 day, 7 days, and 3 years took 26 s.

- **± covers sampling only.** CEV, SABR, CIR and Heston paths also carry an error from the time step, which shrinks as `steps` grows. That is why the Monte Carlo tolerance has a second term.
- **CEV with paths at zero.** Below `beta` 0.99 each step is a normal draw in S^(1−beta), cut off at zero, with the exact mean and variance of CEV over that step. In 54 cases, `beta` 0.05 to 0.9 and `sigma` 0.2 to 0.8 over half a year to 5 years, with up to 56% of the paths ending at zero, 65,536 paths of 64 steps came within 0.13% of S0 of the exact price, but for one: at `beta` 0.9, `sigma` 0.8 and 5 years a far call was 0.41% out, from sampling its long upper tail. The PDE was within 0.03% in all of them. With 4 steps the error reached 0.34%.
- **American Monte Carlo is a slightly low estimate**, because the fitted exercise rule is not quite the best one. Averaged over six seeds in sixteen GBM, CEV and Heston cases, it was at most 0.06% below the PDE price with the same 50 dates; the rule is fitted on one set of paths and valued on another, so it cannot be biased high. The PDE is the better number wherever both appear.
- **SABR's closed price is Hagan's expansion**, an approximation. Barriers and lookbacks under SABR come from Monte Carlo alone, which gives their price and its ± but no Greeks. With a strongly correlated volatility (nu 0.8, rho −0.6), 64 steps gave a knock-out 0.4% below its price at 256 steps, and lookbacks 0.3% below. Zero absorbs the forward. Early exercise and rebates are refused.
- **No PDE for SABR or baskets.** Early exercise of knock-ins, and rebates under jumps, are refused. A barrier option with early exercise is priced by the PDE alone.
- **The PDE under strong jumps** can miss the 5e-4 tolerance: of 880 random Merton and Kou prices with up to three jumps a year, 875 were within it of the Fourier price, and the worst was 1.3e-3 away.
- **Gamma, Vanna and Volga by Monte Carlo** are given under `gbm`, and under `cev` and `heston` for calls, puts and digitals that depend only on S at expiry. Under `cev`, once more than 1 path in 10,000 ends at zero, every Monte Carlo Greek is a central difference on the same draws, over 20% of S0 either side, or less where the volatility up to expiry is below 1: derivatives along single paths do not settle there. In six cases with up to 52% of the paths at zero, Delta and Vega had a standard error of at most 0.7% of their value, Gamma of 11%, and Vanna and Volga were noisier still; the PDE's Delta, Gamma and Vega are the better numbers there. Under `heston` the volatility derivatives are central differences over 5% of √v0 either side, which adds an error of up to about 0.3%. Vanna and Volga are noisiest when the variance often touches zero: in one such deck Volga's ± was 4% of its value. Barriers, averages and lookbacks have none beyond `gbm`, and the jump models and SABR have none at all.
- **The lookback formula** needs r ≠ q; otherwise the other engines answer.
- **Speed.** Measured in a browser on an Apple-silicon Mac, a typical drag frame takes about 1 ms or less with closed forms, 7 ms under Heston, and 3–10 ms with a one-dimensional PDE; American exercise under Heston takes 6 ms in Node. American exercise and knock-outs under jumps take 15–24 ms in Node, and a CIR bond option 7 ms. Two other cases miss 16 ms: a knock-in under Heston (18 ms in Node), and dragging a leg that only simulation can price, such as an arithmetic Asian under GBM (55 ms) or a barrier or lookback under SABR (about 60 and 100 ms in Node). The first frame, and any frame that rescales the axis, computes every leg and takes longer.
- **Path reweighting** cannot reach further than the paths did. Above the model's own volatility the tails run short: at 120% of it, the top of the slider, the forward was up to 0.1% low in our measurements. The status line gives that error and how many equal paths the weighted ones are worth. It covers equity models and European legs, and its only target is a lognormal law; fitted quotes are not a target yet.

## Files

| Path | What it is |
|---|---|
| `sel/stochastic.sel` | every law, formula and payoff kernel |
| `src/live.py` | generates the kernels |
| `src/ofinance.py` | the reference engine, and a command line |
| `src/run.py` | serves the workbench locally |
| `viewer/finance.mjs`, `deck.mjs`, `special.mjs` | the browser engine |
| `viewer/mesh.mjs` | calibration of volatility meshes |
| `viewer/gpu.mjs`, `worker.mjs` | WebGPU paths; the background worker |
| `viewer/app.mjs`, `plot.mjs`, `presets.mjs`, `index.html` | the page |
| `tests/oracle.py` | the QuantLib decks and answers |
