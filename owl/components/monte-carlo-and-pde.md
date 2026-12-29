# monte-carlo-and-pde

dual primal-and-dual pricing engine running 65,536-path variance-reduced gpu monte carlo alongside a deterministic feynman-kac crank-nicolson pde solver so stochastic paths and density evolution cross-check each other live.

## state

- quasi-random sobol / box-muller normal increments with antithetic variates and black-scholes control variates across `M` parallel paths (up to `65,536` on webgpu)
- 1d and 2d spatial finite-difference grids (`S` and `(S, v)`), rannacher-smoothed crank-nicolson tridiagonal / adi operators, and early-exercise projection masks
- fokker-planck forward probability density `p(S, t)` and empirical path histogram bins

## capabilities

- simulate up to `65,536` antithetic + control-variate sde paths in parallel on webgpu, re-verifying extreme payoff quantiles (`VaR_99`, `CVaR_99`) and summary moments in float64 [partial: webgpu gives paths, density and tail quantiles; control variates and greeks run in float64 on the cpu; sabr, basket and short-rate paths have no gpu kernel]
- price american and bermudan early-exercise claims via longstaff-schwartz least-squares monte carlo (`LSM` with laguerre/chebyshev basis) and projected-sor crank-nicolson pde obstacle solving [partial: the obstacle problem is solved by policy iteration, not projected sor; `LSM` is a low estimate, by up to about 0.06% in the cases measured]
- solve the backward feynman-kac pricing pde and forward fokker-planck density pde (`dp/dt = -d/dS(mu * p) + 0.5 * d2/dS2(sigma^2 * p)`) on `(t, S)` and `(t, S, v)` grids with rannacher half-steps at payoff kinks to eliminate crank-nicolson gamma oscillation, plus schrodinger-bridge / optimal-transport path reweighting across terminal marginals [partial: no pde for jump, sabr, short-rate or basket prices; on the page, paths are reweighted to lognormal marginals only]
- price heston characteristic-function fourier integrals (carr-madan / lewis) in float64 as an exact semi-analytical reference inside both cli and browser

## interfaces

exposes:
- monte carlo ensemble runner returning price, confidence interval, path cloud, terminal density, `VaR` / `CVaR`, and pathwise greeks
- feynman-kac / fokker-planck pde solver returning full `(t, S)` value, density, and greek surfaces

depends on:
- [sde-models](sde-models.md) and [payoff-and-greeks](payoff-and-greeks.md)

## invariants

- on 1d markovian european and barrier claims, `65,536`-path variance-reduced monte carlo and the crank-nicolson feynman-kac pde agree within `max(3 * stderr, 5e-4 * S0)`
- forward fokker-planck probability density integrates to `1.0` within `1e-6` at every timestep and stays non-negative (`>= -1e-12`)
