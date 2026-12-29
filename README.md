# ofinance

Open Stochastic Calculus & Quantitative Derivatives Workbench — a browser-native Itô SDE simulator, Feynman–Kac / Fokker–Planck PDE solver, differentiable volatility-surface calibrator, and pathwise-Greeks risk scope written on top of [Selection Calculus (`sel`)](https://github.com/tjamescouch/sel).

In quantitative libraries, thousands of lines of C++ hand-code Milstein diffusion derivatives ($\sigma\sigma'$), Itô Hessian convexity terms, Dupire local-volatility partials, and per-payoff Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \text{Vanna}, \text{Volga}$). In `ofinance`, stochastic drift/diffusion laws and payoffs live once in `sel/stochastic.sel`, and `sel` derives exact analytical derivatives symbolically (`'[S]`, `'[sigma]`, `'[S]'[S]`), compiling directly to browser JavaScript and 65,536-path WebGPU WGSL via [`sel2metal`](https://github.com/tjamescouch/sel2metal) and held against closed-form stochastic calculus identities and `QuantLib` in CI.

## Specification (`owl/`)

This repository is specified in [OWL](https://github.com/tjamescouch/owl):

- [`owl/product.md`](owl/product.md) — system overview, components, and behaviors
- [`owl/components/sde-models.md`](owl/components/sde-models.md) — GBM, Heston, SABR, jump-diffusion, and short-rate laws with symbolic Milstein & Itô generator derivatives
- [`owl/components/payoff-and-greeks.md`](owl/components/payoff-and-greeks.md) — multi-leg contingent claims and pathwise + likelihood-ratio 1st/2nd-order Greeks
- [`owl/components/monte-carlo-and-pde.md`](owl/components/monte-carlo-and-pde.md) — 65,536-path WebGPU Monte Carlo, Longstaff–Schwartz American exercise, and Feynman–Kac / Fokker–Planck PDEs
- [`owl/components/surface-calibrator.md`](owl/components/surface-calibrator.md) — differentiable Heston/SABR/SVI surface calibration and butterfly/calendar arbitrage checks
- [`owl/components/trading-desk-workbench.md`](owl/components/trading-desk-workbench.md) — monochrome phosphor path/density scope, 3D smile viewer, delta-hedge P&L simulator, and ARIA DOM payoff diagram
- [`owl/behaviors/model-to-risk-surface.md`](owl/behaviors/model-to-risk-surface.md) — interactive model-to-Greeks workflow
- [`owl/behaviors/differential-verification.md`](owl/behaviors/differential-verification.md) — 250-deck `QuantLib` differential oracle, Fokker–Planck vs Itô duality, and hedging convergence checks
- [`owl/constraints.md`](owl/constraints.md) — single-source `.sel` stochastic calculus, zero-backend browser stack, and layout rules

## License

[MIT](LICENSE).
