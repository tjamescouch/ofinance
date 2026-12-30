# surface-calibrator

differentiable implied-volatility surface and discount-curve calibrator driven by exact analytical gradients with static butterfly and calendar arbitrage diagnostics.

## state

- market quote table: `(expiry T_i, strike K_ij, bid, ask, mid_price_or_iv, vega_weight)` [partial: a quote is `(T, K, iv, weight)`; prices and bid-ask pairs are not accepted]
- bounded model parameter vector (`heston`: `v0, kappa, theta, xi, rho`; `sabr`: `alpha, rho, nu` at fixed `beta`; `svi` total-variance slice parameters; or piecewise-flat hazard and forward rates) [partial: no discount, hazard, or forward curve is fitted; `r` and `q` are constants of the deck]
- Dupire local-volatility grid `sigma_loc(T, K)` derived symbolically from total implied variance

## capabilities

- invert Black-Scholes implied volatility `sigma_imp(K, T)` to `< 1e-10` accuracy across strikes and expiries via Householder-Halley iteration
- fit `Heston`, `SABR`, or `SVI` parameters to market option chains via multi-start bounded `L-BFGS-B` using analytical parameter gradients (`dIV/dtheta`)
- calibrate non-parametric 2d Dupire local-volatility meshes `sigma_loc(t_k, S_j)` and stochastic-local-volatility (`SLV` leverage) surfaces to full multi-expiry market option sheets via `@` regularized objective minimization and exact `.sel` reverse-mode Fokker-Planck / Dupire forward-PDE adjoints [not-implemented: parametric `Heston`, `SABR`, and `SVI` calibration and symbolic Dupire surface extraction from smooth variance slices are implemented; `@` reverse-mode PDE-adjoint local-vol/SLV mesh calibration against discrete market quotes is not yet built]
- audit fitted surfaces for static butterfly arbitrage (`d2C/dK2 >= 0` / Durrleman `g(k) >= 0`) and calendar-spread arbitrage (`dw/dT >= 0` where `w = sigma_imp^2 * T`), surfacing every violation explicitly [partial: each expiry is audited from its lowest to its highest quoted strike, and beyond each end by a quarter of that log-strike range plus `0.02`; violations further out are not seen]
- extract Dupire local volatility `sigma_loc(T, K)` symbolically from smooth total-variance surfaces

## interfaces

exposes:
- `.calibrate` solver returning fitted parameters, RMS implied-volatility error in basis points (`bps`), per-strike residual table, and butterfly/calendar arbitrage verdict

depends on:
- [sde-models](sde-models.md), [payoff-and-greeks](payoff-and-greeks.md), and [monte-carlo-and-pde](monte-carlo-and-pde.md)

## invariants

- on synthetic noise-free option chains generated from known `Heston` or `SABR` parameters, `.calibrate` recovers market implied volatilities to `< 2.0 bps` RMS error
- butterfly density `exp(r * T) * d2C/dK2` integrates to `1.0` and any negative density slice is surfaced as an explicit arbitrage warning rather than clamped silently [partial: negative density is reported, but the integral of a fitted density is not checked]
