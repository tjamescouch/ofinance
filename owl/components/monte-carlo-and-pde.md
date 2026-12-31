# monte-carlo-and-pde

dual primal-and-dual pricing engine running `65,536`-path variance-reduced WebGPU Monte Carlo alongside deterministic Feynman-Kac Crank-Nicolson PDE solvers with Brennan-Schwartz, PSOR, and policy-iteration early-exercise complementarity.

## state

- quasi-random Owen-scrambled Sobol and normal increments with antithetic variates, Brownian-bridge survival/extremum estimators, and analytical Black-Scholes / geometric-Asian control variates across up to `65,536` parallel paths on WebGPU by default (`64` to `1,048,576` configurable)
- 1d and 2d spatial finite-difference grids (`S` and `(S, v)`), Rannacher 4-half-step backward-Euler startup, Crank-Nicolson tridiagonal, jump-integral, and Hundsdorfer-Verwer ADI operators, and early-exercise linear complementarity obstacle masks
- Fokker-Planck forward probability density `p(S, t)` (including boundary absorption mass at `S = 0` under `CEV`) and empirical path histogram bins

## capabilities

- simulate up to `65,536` antithetic SDE paths in parallel on WebGPU across `GBM`, `GK`, `CEV`, `Heston`, jump-diffusion, `SABR`, correlated multi-asset baskets, and short-rate models, cross-checking tail quantiles (`VaR_99`, `CVaR_99`) and summary moments in float64 [partial: WebGPU generates paths across all models and computes terminal density and tail quantiles on single-asset equity models; control variates, Greeks, and tail summaries for `SABR`, baskets, and short rates run in float64 on CPU]
- price American and Bermudan early-exercise puts and calls via Crank-Nicolson + Rannacher startup with `O(N)` Brennan-Schwartz direct tridiagonal projection, Projected Successive Over-Relaxation (`PSOR`), and exact policy-iteration linear complementarity solvers (`american_pde` / `pde1d`), cross-checked against `QuantLib` `FdBlackScholesVanillaEngine` and Broadie-Detemple Richardson-extrapolated Cox-Ross-Rubinstein binomial trees within `< 5e-4`, alongside Longstaff-Schwartz least-squares Monte Carlo (`LSM`) [partial: `LSM` evaluates a fitted exercise rule on `50` exercise dates and produces a lower-bound estimate within `0.07%` of the 50-date PDE value on average; early exercise with a knock-out barrier is priced by PDE alone]
- price Asian arithmetic/geometric averages and single-barrier options via scrambled-Sobol + antithetic + control-variate Monte Carlo (`mc_asian_barrier` and `monte_carlo`) returning `95%` confidence intervals (`+- 1.96 * stderr`) and achieving `> 25x` variance reduction on arithmetic Asians and `> 3x` variance reduction on barriers relative to crude Monte Carlo
- price high-dimensional (`D >= 3`) correlated multi-asset Bermudan basket, worst-of, and callable range-accrual structures directly on WebGPU using batched Cholesky-factorized `LSM` regression and dual martingale upper-bound certificates [not-implemented: today's `.model basket` prices European multi-asset claims without Bermudan early exercise or WebGPU `LSM` regression]
- solve the backward Feynman-Kac pricing PDE and transpose forward Fokker-Planck density PDE (`dp/dt = -d/dS(mu * p) + 0.5 * d2/dS2(sigma^2 * p)`) across `GBM`, `GK`, `CEV` (with exact zero-boundary mass accounting), `Heston` `(t, S, v)`, jump-diffusion PIDE, and short-rate models with Rannacher half-steps at payoff kinks, plus Schrödinger-bridge relative-entropy path reweighting across terminal marginals [partial: no PDE solver exists for `SABR` or multi-asset baskets, no forward density for those, jump-diffusion, or Hull-White, and the browser UI exposes path reweighting to lognormal target marginals only]
- evaluate Heston, Merton, and Kou characteristic-function Lewis Fourier integrals in float64 as semi-analytical references in both CLI and browser

## interfaces

exposes:
- Monte Carlo ensemble and `mc_asian_barrier` runners returning present value, standard error, `95%` confidence interval, variance-reduction ratio, path cloud, terminal density, `VaR` / `CVaR`, and pathwise/score Greeks
- Feynman-Kac, `american_pde` (`brennan-schwartz`, `psor`, `policy`), and Fokker-Planck PDE solvers returning `(t, S)` value, density, monotone early-exercise boundary `S*(t)`, and Greek surfaces

depends on:
- [sde-models](sde-models.md) and [payoff-and-greeks](payoff-and-greeks.md)

## invariants

- Brennan-Schwartz, `PSOR`, and policy-iteration LCP solvers agree on the identical Crank-Nicolson + Rannacher grid within `< 1e-8`, match `QuantLib` `FdBlackScholesVanillaEngine` and Richardson-extrapolated CRR binomial trees within `< 5e-4`, and produce monotone early-exercise free boundaries (`S_put*(t)` non-decreasing toward maturity; `S_call*(t)` non-increasing when `q > r`; zero early-exercise premium for calls when `q = 0`)
- on 1d Markovian European and barrier claims, `65,536`-path variance-reduced Monte Carlo and the Crank-Nicolson Feynman-Kac PDE agree within `max(3 * stderr, 5e-4 * S0)` [partial: under `CEV` with `beta` from `0.05` to `0.9` and `sigma` up to `0.8`, 2 of 594 prices at 64 steps fall outside, both up-and-out puts over 5 years, by `3.0` and `3.2` standard errors]
- forward Fokker-Planck probability density (plus absorbed zero-boundary mass under `CEV`) integrates to `1.0` within `1e-6` at every timestep and remains non-negative (`>= -1e-12`)
