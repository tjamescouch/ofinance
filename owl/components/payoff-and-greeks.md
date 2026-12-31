# payoff-and-greeks

declarative contingent-claim payoff specification and exact symbolic sensitivity engine computing first- and second-order greeks without unseeded bump-and-revalue noise.

## state

- instrument schedule: strikes `K`, maturities `T`, observation dates `t_1..t_M`, barrier levels `B`, rebate amounts, domestic/foreign FX rates `rd` and `rf`, and multi-leg portfolio weights
- smoothing bandwidth `eps` for discontinuous digital or barrier payoffs and likelihood-ratio (score-function / Malliavin weight) accumulators

## capabilities

- express European calls and puts, Garman-Kohlhagen FX spot options, vertical/butterfly/calendar spreads, straddles, digitals, Asian arithmetic and geometric averages, up/down knock-in and knock-out barriers, lookbacks, and multi-asset rainbow/basket claims [partial: under `SABR`, barriers and lookbacks have a Monte Carlo price without Greeks, and these are refused by name: early exercise under `SABR` and on knock-in barriers, rebates under `SABR`, Merton, and Kou, and legs of different expiry under `SABR`]
- compute exact symbolic closed-form and Fourier sensitivities (`Delta = dV/dS0`, `Gamma = d2V/dS0^2`, `Vega = dV/dsigma`, `Theta = -dV/dT`, `Rho = dV/dr`, Garman-Kohlhagen foreign-rate `Rho_f = dV/drf`, `Vanna = d2V/(dS0 dsigma)`, and `Volga = d2V/dsigma^2`) directly from `sel/stochastic.sel`
- compute exact pathwise automatic-differentiation sensitivities (`Delta`, `Vega`, `Rho`, `Theta`, plus Heston `dV/dv0`, `dV/dxi`, `dV/drho`, `dV/dkappa`, `dV/dtheta`) in a single reverse-mode pass
- compute second-order and discontinuous digital/barrier Monte Carlo Greeks (`Gamma`, `Vanna`, `Volga`) via hybrid pathwise and likelihood-ratio / Malliavin weights [partial: second-order Monte Carlo Greeks are available under `GBM` and `GK` except for lookbacks, and under `CEV` and `Heston` for calls, puts, and digitals; beyond `GBM`/`GK`, barriers and lookbacks have no Monte Carlo Greeks, nor do digitals under jumps, nor any leg under `SABR`; Heston volatility derivatives and `CEV` Greeks when paths absorb at zero use common-random-number central differences]
- compute full `D x D` multi-asset cross-Greeks (`Cross-Gamma` `d2V/(dS_i dS_j)`, `Correlation Vega` `dV/drho_ij`, and per-constituent `Delta`/`Vega` matrices) across correlated Basket, Rainbow, Worst-of, and Bermudan autocallable claims on WebGPU via Cholesky-inverted Malliavin integration-by-parts weights [not-implemented: correlated European basket pricing and first-order per-asset `Delta` run on CPU today; multi-asset Bermudan early exercise and WebGPU Malliavin cross-Gamma / correlation-sensitivity tensors are not yet built]
- keep the standard error of `Delta` and `Vega` under `1%`, and of `Gamma` under `12%`, of their values from `65,536` `CEV` paths when more than 1 path in 10,000 ends at zero [partial: `Vanna` and `Volga` have no bound, and their standard errors reached `42%` and `70%` of their values in six decks; the PDE gives the better `Delta`, `Gamma`, and `Vega` there]

## interfaces

exposes:
- portfolio present value `V`, standard error, and Greek matrix (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`, `Rho_f`, `Vanna`, `Volga`) per leg and across spot-by-time grids

depends on:
- [sde-models](sde-models.md) for path tangent and adjoint propagation and score weights

## invariants

- European call and put prices and all five primary Greeks (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`) satisfy put-call parity (`C - P = S0 * exp(-q*T) - K * exp(-r*T)`) within `1e-10` on PDE and closed-form solves (`< 1e-12` against `QuantLib` and `tests/reference_quant.py` on BSM and Garman-Kohlhagen FX) and within statistical standard error on pathwise Monte Carlo [partial: the 2d Heston PDE misses parity by about `2e-4` on a price near 10, and gives no `Theta` or `Rho`]
- Black-Scholes-Merton prices satisfy the symbolic Feynman-Kac PDE residual identically to `< 1e-11` across `(S, T)`:

```math
-\frac{\partial V}{\partial T} + (r - q) S \frac{\partial V}{\partial S} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} - r V \;=\; 0
```

```sel
bs_fk(S, K, T, r, q, sigma, phi) =
  0.0 - ('[T] bs(S, K, T, r, q, sigma, phi)) + gbm_mu(S, r, q) * ('[S] bs(S, K, T, r, q, sigma, phi))
  + 0.5 * sg * sg * ('[S] ('[S] bs(S, K, T, r, q, sigma, phi))) - r * bs(S, K, T, r, q, sigma, phi)
  where sg = gbm_sig(S, sigma)
```

- pathwise automatic-differentiation `Delta` and `Vega` on smooth payoffs have strictly lower Monte Carlo variance than unseeded bump-and-revalue finite differences and match common-random-number central differences within `1e-6` per path [partial: paths that cross a strike inside the bump do not match; the test requires `99.8%` of paths to]
