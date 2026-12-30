# model-to-risk-surface

interactive loop from specifying a stochastic process and multi-leg derivative structure to probing calibrated implied-volatility smiles, path clouds, and analytical Greeks.

## flow

1. user selects a benchmark derivatives preset, opens a `#deck=` share link, edits the model and instrument deck, or drags a strike or barrier pin on the payoff diagram in [trading-desk-workbench](../components/trading-desk-workbench.md).
2. workbench updates the canonical deck text, checks correlation matrix positive-semidefiniteness and parameter bounds via [sde-models](../components/sde-models.md), and refreshes the accessible ARIA leg tree.
3. background worker dispatches the float64 Feynman-Kac PDE and Fourier solvers alongside the `65,536`-path WebGPU SDE kernel in [monte-carlo-and-pde](../components/monte-carlo-and-pde.md) (or runs `.calibrate` `L-BFGS-B` surface fitting in [surface-calibrator](../components/surface-calibrator.md) when market quotes are present).
4. float64 summary certification verifies tail quantiles (`VaR_99`, `CVaR_99`), martingale drift conservation, put-call parity in [payoff-and-greeks](../components/payoff-and-greeks.md), and static butterfly and calendar arbitrage conditions.
5. phosphor scope plots the Itô path cloud, terminal Fokker-Planck versus empirical density, and multi-Greek profiles (`Delta`, `Gamma`, `Vega`, `Theta`, `Vanna`, `Volga`) while the 3d canvas renders the implied and Dupire local volatility surface.
6. hovering, tabbing, or clicking any leg, strike, barrier, or `(K, T)` surface node previews live Greek and hedging telemetry without toolbar mode switches.

## failure modes

- non-positive-semidefinite correlation matrix or invalid parameter domain (`sigma <= 0`, `T <= 0`): parser refuses the deck by naming the offending parameter or negative eigenvalue before launching compute kernels.
- Feller condition violated in Heston (`2 * kappa * theta < xi^2`): solver logs an explicit Feller-boundary notice and steps variance with full-truncation / quadratic-exponential updates so variance never turns negative or emits `NaN`.
- WebGPU unavailable in browser, or in disagreement with float64 under the checks of [monte-carlo-and-pde](../components/monte-carlo-and-pde.md): workbench falls back automatically to float64 Sobol + antithetic Web Worker Monte Carlo and PDE execution.
