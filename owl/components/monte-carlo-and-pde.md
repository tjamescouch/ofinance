# monte-carlo-and-pde

dual primal-and-dual pricing engine running `65,536`-path variance-reduced WebGPU Monte Carlo alongside a deterministic Feynman-Kac Crank-Nicolson PDE solver so stochastic paths and density evolution cross-check each other live.

## state

- quasi-random Sobol and normal increments with antithetic variates and Black-Scholes control variates across up to `65,536` parallel paths on WebGPU, the default; a deck may ask for any multiple of 64 up to `1,048,576`
- 1d and 2d spatial finite-difference grids (`S` and `(S, v)`), Rannacher-smoothed Crank-Nicolson tridiagonal, jump-integral, and ADI operators, and early-exercise obstacle masks
- Fokker-Planck forward probability density `p(S, t)` (including boundary absorption mass at `S = 0` under `CEV`) and empirical path histogram bins

## capabilities

- simulate up to `65,536` antithetic SDE paths in parallel on WebGPU across `GBM`, `CEV`, `Heston`, jump-diffusion, `SABR`, correlated multi-asset baskets, and short-rate models, cross-checking tail quantiles (`VaR_99`, `CVaR_99`) and summary moments in float64 [partial: WebGPU generates paths across all models and computes terminal density and tail quantiles on single-asset equity models; control variates, Greeks, and tail summaries for `SABR`, baskets, and short rates run in float64 on CPU]
- price American and Bermudan early-exercise claims via Longstaff-Schwartz least-squares Monte Carlo (`LSM` with Laguerre/Chebyshev basis) and policy-iteration Crank-Nicolson PDE obstacle solving (including jump-diffusion early exercise) [partial: `LSM` evaluates a fitted exercise rule on `50` exercise dates and produces a lower-bound estimate, within `0.07%` of the PDE price with the same dates on average in one put under each of `GBM`, `CEV`, Heston, Merton, and Kou, and within `1e-3` beyond `3` standard errors across the corpus's 30 American decks; early exercise with a barrier is priced by PDE alone]
- price high-dimensional (`D >= 3`) correlated multi-asset Bermudan basket, worst-of, and callable range-accrual structures directly on WebGPU using batched Cholesky-factorized `LSM` regression and dual martingale upper-bound certificates [not-implemented: today's `.model basket` prices European multi-asset claims without Bermudan early exercise or WebGPU `LSM` regression]
- solve the backward Feynman-Kac pricing PDE and transpose forward Fokker-Planck density PDE (`dp/dt = -d/dS(mu * p) + 0.5 * d2/dS2(sigma^2 * p)`) across `GBM`, `CEV` (with exact zero-boundary mass accounting), `Heston` `(t, S, v)`, jump-diffusion PIDE, and short-rate models with Rannacher half-steps at payoff kinks, plus Schrödinger-bridge / optimal-transport path reweighting across terminal marginals [partial: no PDE solver exists for `SABR` or multi-asset baskets, no forward density for those, jump-diffusion, or Hull-White, and the browser UI exposes path reweighting to lognormal target marginals only]
- end the Heston grid in `log S` where the moments of `S_T` bound the chance of ending further out by `1e-3` on each side (weighted by `S_T` below), or at a barrier, and price a European knock-in call or put as the Fourier price of the plain option less the knock-out
- evaluate Heston characteristic-function Fourier integrals (Carr-Madan / Lewis) in float64 as a semi-analytical reference in both CLI and browser

## interfaces

exposes:
- Monte Carlo ensemble runner returning present value, standard error, path cloud, terminal density, `VaR` / `CVaR`, and pathwise/score Greeks
- Feynman-Kac and Fokker-Planck PDE solver returning `(t, S)` value, density, early-exercise boundary, and Greek surfaces

depends on:
- [sde-models](sde-models.md) and [payoff-and-greeks](payoff-and-greeks.md)

## invariants

- on 1d Markovian European and barrier claims, `65,536`-path variance-reduced Monte Carlo and the Crank-Nicolson Feynman-Kac PDE agree within `max(3 * stderr, 5e-4 * S0)` [partial: under `CEV` with `beta` from `0.05` to `0.9` and `sigma` up to `0.8`, 2 of 594 prices at 64 steps fall outside, both up-and-out puts over 5 years, by `3.0` and `3.2` standard errors]
- forward Fokker-Planck probability density (plus absorbed zero-boundary mass under `CEV`) integrates to `1.0` within `1e-6` at every timestep and remains non-negative (`>= -1e-12`)
