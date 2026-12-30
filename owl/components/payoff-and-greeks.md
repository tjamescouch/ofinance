# payoff-and-greeks

declarative contingent-claim payoff specification and exact symbolic sensitivity engine computing first- and second-order greeks without unseeded bump-and-revalue noise.

## state

- instrument schedule: strikes `K`, maturities `T`, observation dates `t_1..t_M`, barrier levels `B`, rebate amounts, and multi-leg portfolio weights
- smoothing bandwidth `eps` for discontinuous digital or barrier payoffs and likelihood-ratio (score-function / Malliavin weight) accumulators

## capabilities

- express European calls and puts, vertical/butterfly/calendar spreads, straddles, digitals, Asian arithmetic and geometric averages, up/down knock-in and knock-out barriers, lookbacks, and multi-asset rainbow/basket claims [partial: under `SABR`, barriers and lookbacks have a Monte Carlo price without Greeks, and early exercise is refused under `SABR` and on knock-in barriers across all models]
- compute exact pathwise automatic-differentiation sensitivities (`Delta = dV/dS0`, `Vega = dV/dsigma`, `Rho = dV/dr`, `Theta = -dV/dT`, plus Heston `dV/dv0`, `dV/dxi`, `dV/drho`) in a single reverse-mode pass
- compute `Gamma = d2V/dS0^2`, `Vanna = d2V/(dS0 dsigma)`, `Volga = d2V/dsigma^2`, and discontinuous digital/barrier Greeks via hybrid pathwise and likelihood-ratio / Malliavin weights [partial: second-order Monte Carlo Greeks are available under `GBM`, and under `CEV` and `Heston` for calls, puts, and digitals; Heston volatility derivatives and `CEV` Greeks when paths absorb at zero use common-random-number central differences]
- compute full `D x D` multi-asset cross-Greeks (`Cross-Gamma` `d2V/(dS_i dS_j)`, `Correlation Vega` `dV/drho_ij`, and per-constituent `Delta`/`Vega` matrices) across correlated Basket, Rainbow, Worst-of, exchange, range-accrual, and Bermudan autocallable claims on WebGPU via Cholesky-inverted Malliavin integration-by-parts weights, each entry with its standard error [partial: up to `8` assets, and none where the smallest eigenvalue of the correlation matrix is below about `1e-6`]
- aggregate `D x D` cross-Greeks over the legs of a book, weighted by `qty` [not-implemented: matrices are given per leg, and the leg table's `Delta` on several assets is the first asset's alone]
- watch an autocall's `protect` level on every date or continuously, and pay missed coupons later (memory coupons) [not-implemented: `protect` is read at `T` only, and a coupon is paid only when the note ends]

## interfaces

accepts, under `.model basket`:
- `basket-call|put K T [avg=geom]`, `bestof-call|put K T`, `worstof-call|put K T`, each with `[ex=bermudan dates=N]`
- `range-accrual T obs dates lo hi coupon [notional=100] [ex=bermudan]` and `autocall T dates K trigger protect coupon [notional=100] [ex=bermudan]`, where `ex=bermudan` gives the issuer the choice

refuses by name:
- on several assets, `ex=american`, `exchange` with early exercise, more than `8` assets with early exercise or a note, and `dates` or `obs` above `64`
- `obs` not a multiple of `dates`, `lo >= hi`, `protect > trigger`, a missing key, and a note's key on another kind

exposes:
- portfolio present value `V`, standard error, and Greek matrix (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`, `Vanna`, `Volga`) per leg and across spot-by-time grids

depends on:
- [sde-models](sde-models.md) for path tangent and adjoint propagation and score weights

## invariants

- cross-`Gamma` and `dV/drho` matrices are symmetric, and every multi-asset `Delta`, `Vega`, `Gamma`, and `dV/drho` matches central differences of an independent quadrature price within `4 * stderr` plus `1%`, `2%`, `3%`, and `2%` of the largest entry of its kind, on `2` or `3` assets
- `65,536`-path standard error of the largest cross-`Gamma` is at most `5%` of it on Bermudan option legs of up to `8` assets [not-implemented: measured `6%` to `18%` at `8` assets, because all of the `Gamma` weight falls on the first exercise interval]
- European call and put prices and all five primary Greeks (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`) satisfy put-call parity (`C - P = S0 * exp(-q*T) - K * exp(-r*T)`) within `1e-10` on PDE and closed-form solves and within statistical standard error on pathwise Monte Carlo
- pathwise automatic-differentiation `Delta` and `Vega` on smooth payoffs have strictly lower Monte Carlo variance than unseeded bump-and-revalue finite differences and match common-random-number central differences within `1e-6` per path
