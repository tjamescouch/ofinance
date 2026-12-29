# surface-calibrator

differentiable implied-volatility surface and discount-curve calibrator driven by exact symbolic gradients (`argmin` over model parameters) with static arbitrage diagnostics.

## state

- market quote table: `(expiry T_i, strike K_ij, bid, ask, mid_price_or_iv, vega_weight)`
- bounded model parameter vector `theta` (`heston`: `v0, kappa, theta, xi, rho`; `sabr`: `alpha, rho, nu` at fixed `beta`; `svi` total-variance slice parameters; or piecewise-flat hazard / forward rates)
- dupire local-volatility grid `sigma_loc(T, K)` derived symbolically from total implied variance

## capabilities

- invert black-scholes implied volatility `sigma_imp(K, T)` to `< 1e-10` accuracy across strikes and expiries via jaeckel / householder-halley iteration [not-implemented: greenfield spec]
- fit `heston`, `sabr`, or `svi` parameters to market option chains via multi-start bounded l-bfgs-b using exact analytical parameter gradients (`dIV/dtheta`) [not-implemented: greenfield spec]
- audit fitted surfaces for static butterfly arbitrage (`d2C/dK2 >= 0` / durrleman g-function `g(k) >= 0`) and calendar-spread arbitrage (`d(w)/dT >= 0` where `w = sigma_imp^2 * T`), flagging violations explicitly [not-implemented: greenfield spec]
- extract dupire local volatility `sigma_loc(T, K)` symbolically from smooth total-variance surfaces [not-implemented: greenfield spec]

## interfaces

exposes:
- `.calibrate` solver returning fitted parameters, rms implied-vol error in basis points (`bps`), per-strike residual table, and butterfly/calendar arbitrage verdict

depends on:
- [sde-models](sde-models.md), [payoff-and-greeks](payoff-and-greeks.md), and [monte-carlo-and-pde](monte-carlo-and-pde.md)

## invariants

- on synthetic noise-free option chains generated from known `heston` or `sabr` parameters, `.calibrate` recovers market implied volatilities to `< 2.0 bps` rms error
- butterfly density `exp(r * T) * d2C/dK2` integrates to `1.0` and any negative density slice is surfaced as an explicit arbitrage warning rather than clamped silently
