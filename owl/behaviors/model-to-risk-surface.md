# model-to-risk-surface

interactive loop from specifying a stochastic process and multi-leg derivative structure to probing calibrated implied-volatility smiles, path clouds, and analytical greeks.

## flow

1. user selects a benchmark derivatives preset, opens a `#deck=` share link, edits the model/instrument deck, or drags a strike or barrier pin on the payoff diagram.
2. workbench updates the canonical deck text, validates correlation positive-semidefiniteness and parameter bounds, and rebuilds the accessible aria dom leg tree.
3. background worker dispatches the deterministic feynman-kac pde / fourier solver in float64 alongside the 65,536-path webgpu sde kernel (or `.calibrate` l-bfgs-b surface fit when market quotes are present).
4. float64 summary certification cross-checks tail quantiles (`VaR_99`, `CVaR_99`), martingale drift conservation, put-call parity, and static butterfly/calendar arbitrage conditions.
5. phosphor scope plots the ito path cloud, terminal fokker-planck vs empirical density, and multi-greek profiles (`Delta`, `Gamma`, `Vega`, `Theta`, `Vanna`, `Volga`) while the 3d canvas renders the implied/local volatility surface.
6. hovering, tabbing, or clicking any leg, strike, barrier, or `(K, T)` node previews live greek and hedging telemetry without toolbar mode switches.

## failure modes

- non-positive-semidefinite correlation matrix or invalid parameter domain (`sigma <= 0`, `T <= 0`): parser refuses the deck by naming the offending parameter or negative eigenvalue before launching kernels.
- feller condition violated in heston (`2 * kappa * theta < xi^2`): solver logs an explicit feller-boundary notice and uses full-truncation / quadratic-exponential variance stepping so variance never turns negative or produces NaNs.
- webgpu unavailable in browser: workbench falls back automatically to float64 sobol + antithetic web-worker monte carlo and pde execution.
