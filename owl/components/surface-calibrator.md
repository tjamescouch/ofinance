# surface-calibrator

differentiable implied-volatility surface and discount-curve calibrator driven by exact analytical gradients with static butterfly and calendar arbitrage diagnostics.

## state

- market quote table: `(expiry T_i, strike K_ij, bid, ask, mid_price_or_iv, vega_weight)` [partial: `.quote T K iv [weight]` holds one implied volatility and a weight that defaults to `1`; bid, ask, and quoted prices have no syntax]
- bounded model parameter vector (`heston`: `v0, kappa, theta, xi, rho`; `sabr`: `alpha, rho, nu` at fixed `beta`; `svi` total-variance slice parameters; or piecewise-flat hazard and forward rates) [partial: hazard and forward-rate vectors are not built, and no discount-curve calibrator exists]
- Dupire local-volatility grid `sigma_loc(T, K)` derived symbolically from total implied variance
- fitted mesh of `log sigma_loc` or `log L` with one row at `t = 0` and one per expiry, and at most `nodes` spots (default `24`, `8` to `60`), bilinear in `(t, ln S)` and flat past its edges

## capabilities

- invert Black-Scholes implied volatility `sigma_imp(K, T)` to `< 1e-10` accuracy across strikes and expiries via Householder-Halley iteration
- fit `Heston`, `SABR`, or `SVI` parameters to market option chains via multi-start bounded `L-BFGS-B` using analytical parameter gradients (`dIV/dtheta`)
- calibrate non-parametric 2d Dupire local-volatility meshes `sigma_loc(t_k, S_j)` and stochastic-local-volatility (`SLV` leverage) surfaces to full multi-expiry market option sheets via `@` regularized objective minimization and exact `.sel` reverse-mode Fokker-Planck / Dupire forward-PDE adjoints
- minimize `sum(weight * ((iv_model - iv) / noise)^2) + roughness(log mesh - log start)` for a mesh, where `noise` is in bps of implied volatility (default `1`, `0.01` to `1000`) and roughness is a quadratic in the second derivative over `ln S`, the change over `sqrt(t)`, and a weak pull to the start
- start `slv` from Gyongy's leverage `sigma_loc / sqrt(E[v | S])` and fit `L(t, S)` alone, holding `v0, kappa, theta, xi, rho` at the `.model heston` card [unclear: should `.calibrate slv` first fit the variance parameters to the sheet, so that leverage corrects a small residual, or keep them as the user's own view of forward skew?]
- price every leg of a deck under its fitted mesh by PDE and Monte Carlo, so that barriers and early exercise see the same surface as the quotes [not-implemented: a fitted mesh is displayed and audited, and legs keep pricing under the `.model` card, as the view states]
- fit a sheet of bid and ask volatilities with zero misfit anywhere inside the spread, reporting the count and strikes of quotes fitted outside it [not-implemented: the misfit is measured from one volatility per quote]
- report a standard error for every mesh node from the inverse Gauss-Newton Hessian, and mark nodes whose value the regularizer sets rather than the quotes [not-implemented: nodes past the outer strikes carry no uncertainty, though smiles there miss a known surface by up to `181` bps on a six-quote sheet]
- audit fitted surfaces for static butterfly arbitrage (`d2C/dK2 >= 0` / Durrleman `g(k) >= 0`) and calendar-spread arbitrage (`dw/dT >= 0` where `w = sigma_imp^2 * T`), surfacing every violation explicitly
- audit a mesh's quotes, apart from the fitted surface, for butterflies of neighbouring strikes and total variance falling between expiries, naming the worst violation of each kind per expiry with its strikes or log-moneyness, and leave the quotes unrepaired
- extract Dupire local volatility `sigma_loc(T, K)` symbolically from smooth total-variance surfaces

## interfaces

exposes:
- `.calibrate` solver returning fitted parameters, RMS implied-volatility error in basis points (`bps`), per-strike residual table, and butterfly/calendar arbitrage verdict
- deck cards `.calibrate localvol noise= nodes=` and `.calibrate slv noise= nodes=`, which also return the mesh `(t, S, vol[, leverage])` and parse identically in python and javascript
- report beside a mesh's RMS error at the quotes the error its own grid may carry, as three times the RMS change when the fitted mesh is priced on a grid `1.5` times finer in `S`, `2.25` times in time, twice in `v`, and reaching `14` rather than `8` standard deviations of `v`
- named refusals of a mesh calibration for fewer than `2` expiries, fewer than `3` quotes at an expiry, a repeated `(T, K)`, a volatility outside `0.01` to `3`, a strike over `5` standard deviations from the forward, an unknown or out-of-range option, `slv` without `.model heston`, and quotes that admit no stable leverage

depends on:
- [sde-models](sde-models.md), [payoff-and-greeks](payoff-and-greeks.md), and [monte-carlo-and-pde](monte-carlo-and-pde.md)

## invariants

- on synthetic noise-free option chains generated from known `Heston` or `SABR` parameters, `.calibrate` recovers market implied volatilities to `< 2.0 bps` RMS error
- butterfly density `exp(r * T) * d2C/dK2` integrates to `1.0` and any negative density slice is surfaced as an explicit arbitrage warning rather than clamped silently
- the adjoint gradient of the mesh misfit matches central differences at a bump of `1e-4` within `1e-7` of the gradient's norm, for both `localvol` and `slv`, for expiries from `1` day to `3` years, weights from `0.01` to `100`, and `xi` from `0.02` to `1.5`
- on noise-free sheets of `6` to `66` quotes a mesh recovers quoted volatilities to `< 0.5` bps RMS and `< 2` bps at worst, and `QuantLib`'s local-volatility and Heston-SLV finite-difference engines reprice the meshes of `20` and `66` quotes to `< 2` bps RMS and `< 5` bps at worst, for `slv` at `xi` up to `0.6` and `rho` down to `-0.6`
- on quotes that `QuantLib` prices from a known `sigma_loc(t, S)`, the fitted mesh is within `50` bps RMS of it inside one standard deviation of spot
- with `5` bps of random error on `66` quotes, `noise=5` lands closer to the noise-free smile than `noise=1`, within `4.5` bps RMS, and adds no arbitrage of its own
- the reported grid error is at least `QuantLib`'s RMS distance from the same mesh less `0.6` bps, and over `2` bps it is a warning however small the misfit
- a mesh fit whose last full Gauss-Newton step still promises over `5%` of the objective is reported as stopped short, never as converged
- the split Fokker-Planck steps keep `sigma^2 dt / dx^2`, for `dx` a cell at the forward, within the bound that holds the sum of absolute probabilities under `1.3` for expiries from `1` day to `5` years apart and `rho` from `-0.95` to `0.98`
- a Fokker-Planck state whose absolute values sum to `2` or more is unstable, and is refused rather than priced
- python and javascript take the same number of steps and agree on fitted volatilities within `1e-6` bps
- the leveraged Fokker-Planck state keeps total probability and `E[S / F] = 1` within `1e-10` at every step
- `.calibrate slv` keeps its grid within `2` bps RMS for every `xi` up to `1.5` and `rho` down to `-0.95` [not-implemented: `QuantLib` differs by `17` bps at `xi = 1.5`, `kappa = 1`, which the fit warns of but does not cure]
- `.calibrate slv` fits `250` quotes over `10` expiries in `< 10` seconds [not-implemented: it takes `33` to `40` seconds on an Apple-silicon Mac, about `90%` of it in adjoint sweeps, one per quote and Jacobian, which could be batched on WebGPU]
