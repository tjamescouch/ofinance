# surface-calibrator

differentiable implied-volatility surface inverter and smile calibrator driven by exact analytical `.sel` gradients with static butterfly and calendar arbitrage diagnostics.

## state

- market quote table: `(expiry T_i, strike K_ij, bid, ask, mid_price_or_iv, vega_weight)` [partial: a `.quote` card takes `(T, K, iv, weight)`; raw option prices and bid-ask pairs are inverted via `implied_vol` outside deck `.quote` lines]
- bounded volatility-surface parameter vector (`heston`: `v0, kappa, theta, xi, rho`; `sabr`: `alpha, rho, nu` at fixed `beta`; `svi` total-variance slice parameters), while zero-coupon and Nelson-Siegel-Svensson discount/forward curves live in [yield-curves-and-treasury-risk](yield-curves-and-treasury-risk.md) [partial: deck-level `.model` equity cards take scalar `r` and `q`]
- Dupire local-volatility grid `sigma_loc(T, K)` derived symbolically from total implied variance

## capabilities

- invert Black-Scholes implied volatility `sigma_imp(K, T)` to `< 1e-12` round-trip price accuracy across deep ITM, ATM, deep OTM, and ultra-short-expiry (`T = 0.005`) regimes via 4th-order Householder iteration backed by `.sel` 3rd-order volatility derivatives (`bs_iv_jet`) and `erfcx` tail stabilization
- fit `Heston`, `SABR`, or `SVI` parameters to market option chains via multi-start bounded `L-BFGS-B` using analytical parameter gradients (`dIV/dtheta`)
- calibrate non-parametric 2d Dupire local-volatility meshes `sigma_loc(t_k, S_j)` and stochastic-local-volatility (`SLV` leverage) surfaces to full multi-expiry market option sheets via `@` regularized objective minimization and exact `.sel` reverse-mode Fokker-Planck / Dupire forward-PDE adjoints [not-implemented: parametric `Heston`, `SABR`, and `SVI` calibration and symbolic Dupire surface extraction from smooth variance slices are implemented; `@` reverse-mode PDE-adjoint local-vol/SLV mesh calibration against discrete market quotes is not yet built]
- audit fitted surfaces for static butterfly arbitrage (`d2C/dK2 >= 0` / Durrleman `g(k) >= 0`) and calendar-spread arbitrage (`dw/dT >= 0` where `w = sigma_imp^2 * T`), surfacing every violation explicitly [partial: each expiry is audited from its lowest to its highest quoted strike, and beyond each end by a quarter of that log-strike range plus `0.02`; violations further out are not seen]
- extract Dupire local volatility `sigma_loc(T, K)` symbolically from smooth total-variance surfaces

## interfaces

exposes:
- `implied_vol` / `impliedVol` 4th-order Householder inverter
- `.calibrate` solver returning fitted parameters, RMS implied-volatility error in basis points (`bps`), per-strike residual table, and butterfly/calendar arbitrage verdict

depends on:
- [sde-models](sde-models.md), [payoff-and-greeks](payoff-and-greeks.md), and [monte-carlo-and-pde](monte-carlo-and-pde.md)

## invariants

- across deep ITM, ATM, deep OTM (`K/S` in `[0.45, 2.20]`), and short-to-long maturities (`T` in `[0.005, 5.0]`), `implied_vol` round-trips Black-Scholes prices within `< 1e-12` in both Python and JavaScript and matches `QuantLib.blackFormulaImpliedStdDev` and `tests/reference_quant.py`
- on synthetic noise-free option chains generated from known `Heston` or `SABR` parameters, `.calibrate` recovers market implied volatilities to `< 2.0 bps` RMS error
- butterfly density `exp(r * T) * d2C/dK2` integrates to `1.0` and any negative density slice is surfaced as an explicit arbitrage warning rather than clamped silently [partial: negative density is reported, but the integral of a fitted density is not checked]
