# monte-carlo-and-pde

dual primal-and-dual pricing engine running `65,536`-path variance-reduced WebGPU Monte Carlo alongside a deterministic Feynman-Kac Crank-Nicolson PDE solver so stochastic paths and density evolution cross-check each other live.

## state

- quasi-random Sobol and normal increments with antithetic variates and Black-Scholes control variates across up to `65,536` parallel paths on WebGPU
- 1d and 2d spatial finite-difference grids (`S` and `(S, v)`), Rannacher-smoothed Crank-Nicolson tridiagonal, jump-integral, and ADI operators, and early-exercise obstacle masks
- Fokker-Planck forward probability density `p(S, t)` (including boundary absorption mass at `S = 0` under `CEV`) and empirical path histogram bins

## capabilities

- simulate up to `65,536` antithetic SDE paths in parallel on WebGPU across `GBM`, `CEV`, `Heston`, jump-diffusion, `SABR`, correlated multi-asset baskets, and short-rate models, cross-checking tail quantiles (`VaR_99`, `CVaR_99`) and summary moments in float64 [partial: WebGPU generates paths across all models and computes terminal density and tail quantiles on single-asset equity models; control variates, Greeks other than those of multi-asset legs on up to `8` assets, and tail summaries for `SABR`, baskets, and short rates run in float64 on CPU]
- price American and Bermudan early-exercise claims via Longstaff-Schwartz least-squares Monte Carlo (`LSM` with Laguerre/Chebyshev basis) and policy-iteration Crank-Nicolson PDE obstacle solving (including jump-diffusion early exercise) [partial: `LSM` evaluates a fitted exercise rule on `50` exercise dates and produces a lower-bound estimate within `0.06%` on measured benchmarks and within `1e-3` across the `250`-deck corpus]
- price high-dimensional (`D >= 3`) correlated multi-asset Bermudan basket, best-of, worst-of, and callable range-accrual and autocall structures directly on WebGPU using batched Cholesky-factorized `LSM` regression (all dates' normal equations factorized in one dispatch, ridge `1e-4`) and dual martingale upper-bound certificates, reporting `lower`, `upper`, and the standard error of each, on up to `64` dates [partial: up to `8` assets under constant volatility and correlation]
- price multi-asset claims under one local-volatility surface per `.asset`, so worst-of and autocall values carry each constituent's skew [not-implemented: `.model basket` gives every asset one constant `sigma`]
- solve the backward Feynman-Kac pricing PDE and transpose forward Fokker-Planck density PDE (`dp/dt = -d/dS(mu * p) + 0.5 * d2/dS2(sigma^2 * p)`) across `GBM`, `CEV` (with exact zero-boundary mass accounting), `Heston` `(t, S, v)`, jump-diffusion PIDE, and short-rate models with Rannacher half-steps at payoff kinks, plus Schrödinger-bridge / optimal-transport path reweighting across terminal marginals [partial: no PDE solver exists for `SABR` or multi-asset baskets, and the browser UI exposes path reweighting to lognormal target marginals only]
- evaluate Heston characteristic-function Fourier integrals (Carr-Madan / Lewis) in float64 as a semi-analytical reference in both CLI and browser

## interfaces

exposes:
- Monte Carlo ensemble runner returning present value, standard error, path cloud, terminal density, `VaR` / `CVaR`, and pathwise/score Greeks
- Feynman-Kac and Fokker-Planck PDE solver returning `(t, S)` value, density, early-exercise boundary, and Greek surfaces

depends on:
- [sde-models](sde-models.md) and [payoff-and-greeks](payoff-and-greeks.md)

## invariants

- the fitted exercise rule is regressed on at most `32,768` paths of one seed and valued on paths of another, so a holder's `lower` (an issuer's `upper`) carries no in-sample bias
- `lower <= V <= upper` within `4 * stderr + 1e-4 * V` on `2`- and `3`-asset Bermudan and callable claims, `V` taken by quadrature, and within `3 * stderr + 1e-3 * V` against `QuantLib` on `2` assets
- `(upper - lower) / V` is at most `2%` on Bermudan best-of calls and worst-of puts, `5%` on basket puts, `1%` on callable range accruals, and `0.1%` on callable autocalls, at `8` assets and `65,536` paths
- `(upper - lower) / V` is at most `1%` on every multi-asset early-exercise leg at `65,536` paths [not-implemented: measured up to `3.6%` on `3`-asset worst-of puts and `6.6%` on `3`-asset worst-of calls; the slack is in the hedge features behind `upper`, since `lower` is within `0.15%` of quadrature]
- WebGPU multi-asset prices and bounds match float64 within `5e-5` relative on `4,096`- and `8,192`-path decks, and a leg whose float32 Cholesky pivot falls to half the ridge or below is repriced in float64 with the reason displayed
- no WebGPU result is shown before the startup decks agree with float64: `PV`, `lower`, and `upper` within `1e-4` relative, and `Delta`, `Vega`, `Gamma`, and `dV/drho` within `0.05 * stderr` plus `1e-3` of the largest entry of its kind
- no WebGPU result is shown when more than `2%` of its replayed paths differ from float64 (by `1e-3` of the path's largest value on a path cloud, by `2e-4` of the notional or payment on a multi-asset leg), or when the Malliavin sums of any Greek differ by more than `1%` of the largest of its kind in most replayed blocks
- on 1d Markovian European and barrier claims, `65,536`-path variance-reduced Monte Carlo and the Crank-Nicolson Feynman-Kac PDE agree within `max(3 * stderr, 5e-4 * S0)`
- forward Fokker-Planck probability density (plus absorbed zero-boundary mass under `CEV`) integrates to `1.0` within `1e-6` at every timestep and remains non-negative (`>= -1e-12`)
