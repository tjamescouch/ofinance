# payoff-and-greeks

declarative contingent-claim payoff specification and exact symbolic sensitivity engine computing first- and second-order greeks without unseeded bump-and-revalue noise.

## state

- instrument schedule: strikes `K`, maturities `T`, observation dates `t_1..t_M`, barrier levels `B`, rebate amounts, and multi-leg portfolio weights
- smoothing bandwidth `eps` for discontinuous digital or barrier payoffs and likelihood-ratio (score-function / Malliavin weight) accumulators

## capabilities

- express European calls and puts, vertical/butterfly/calendar spreads, straddles, digitals, Asian arithmetic and geometric averages, up/down knock-in and knock-out barriers, lookbacks, and multi-asset rainbow/basket claims [partial: under `SABR`, barriers and lookbacks have a Monte Carlo price without Greeks, and these are refused by name: early exercise under `SABR` and on knock-in barriers, rebates under `SABR`, Merton, and Kou, and legs of different expiry under `SABR`]
- compute exact pathwise automatic-differentiation sensitivities (`Delta = dV/dS0`, `Vega = dV/dsigma`, `Rho = dV/dr`, `Theta = -dV/dT`, plus Heston `dV/dv0`, `dV/dxi`, `dV/drho`) in a single reverse-mode pass
- compute `Gamma = d2V/dS0^2`, `Vanna = d2V/(dS0 dsigma)`, `Volga = d2V/dsigma^2`, and discontinuous digital/barrier Greeks via hybrid pathwise and likelihood-ratio / Malliavin weights [partial: second-order Monte Carlo Greeks are available under `GBM` except for lookbacks, and under `CEV` and `Heston` for calls, puts, and digitals; beyond `GBM`, barriers and lookbacks have no Monte Carlo Greeks, nor do digitals under jumps, nor any leg under `SABR`; Heston volatility derivatives and `CEV` Greeks when paths absorb at zero use common-random-number central differences]
- compute full `D x D` multi-asset cross-Greeks (`Cross-Gamma` `d2V/(dS_i dS_j)`, `Correlation Vega` `dV/drho_ij`, and per-constituent `Delta`/`Vega` matrices) across correlated Basket, Rainbow, Worst-of, and Bermudan autocallable claims on WebGPU via Cholesky-inverted Malliavin integration-by-parts weights [not-implemented: correlated European basket pricing and first-order per-asset `Delta` run on CPU today; multi-asset Bermudan early exercise and WebGPU Malliavin cross-Gamma / correlation-sensitivity tensors are not yet built]
- keep the standard error of `Delta` and `Vega` under `1%`, and of `Gamma` under `12%`, of their values from `65,536` `CEV` paths when more than 1 path in 10,000 ends at zero [partial: `Vanna` and `Volga` have no bound by simulation, where their standard errors reached `42%` and `70%` of their values in six decks]
- take `Vanna` and European `Volga` under `CEV` from tangents of the PDE scheme: against a Richardson difference of the exact law, `Vanna` within `1e-5` and `Volga` within `2e-3`, zero-absorbing decks included; against finite differences of QuantLib's `AnalyticCEVEngine` at `r = q`, `Vanna` within `1e-5` and `Volga` within `1e-3`; `Volga` with early exercise is not given

## interfaces

exposes:
- portfolio present value `V`, standard error, and Greek matrix (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`, `Vanna`, `Volga`) per leg and across spot-by-time grids

depends on:
- [sde-models](sde-models.md) for path tangent and adjoint propagation and score weights

## invariants

- European call and put prices and all five primary Greeks (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`) satisfy put-call parity (`C - P = S0 * exp(-q*T) - K * exp(-r*T)`) within `1e-10` on PDE and closed-form solves [partial: the browser's jump-diffusion PDE rounds more under strong jumps, up to `6e-7` at three jumps a year of size `0.6` over three years] and within statistical standard error on pathwise Monte Carlo
- pathwise automatic-differentiation `Delta` and `Vega` on smooth payoffs have strictly lower Monte Carlo variance than unseeded bump-and-revalue finite differences and match common-random-number central differences within `1e-6` per path [partial: paths that cross a strike inside the bump do not match; the test requires `99.8%` of paths to]
