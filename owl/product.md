# ofinance

browser-native stochastic calculus, quantitative derivatives, fixed-income yield-curve, and offline personal-treasury workbench whose sde laws, greeks, pricing pdes, discount curves, and tail-risk formulas are derived symbolically from selection calculus.

## components

- [sde-models](components/sde-models.md) - symbolic drift, volatility, fx, jump, and short-rate laws with exact itô and milstein derivatives
- [payoff-and-greeks](components/payoff-and-greeks.md) - composable contingent-claim payoff algebra and automatic first- and second-order greeks
- [monte-carlo-and-pde](components/monte-carlo-and-pde.md) - parallel gpu path simulator, variance-reduced exotic monte carlo, and brennan-schwartz / psor crank-nicolson pde solver
- [surface-calibrator](components/surface-calibrator.md) - machine-precision householder implied-volatility inverter and differentiable smile surface fitter with arbitrage checks
- [yield-curves-and-treasury-risk](components/yield-curves-and-treasury-risk.md) - multi-curve zero-coupon bootstrapper, nelson-siegel-svensson curve fitter, bond dv01/convexity, cvar/kelly/mean-variance risk, and oledger runway planner
- [trading-desk-workbench](components/trading-desk-workbench.md) - zero-backend monochrome risk scope, volatility-smile surface viewer, and accessible payoff diagram

## behaviors

- [model-to-risk-surface](behaviors/model-to-risk-surface.md) - editing an sde or payoff deck, simulating paths and pdes, and probing live greeks and smiles
- [differential-verification](behaviors/differential-verification.md) - holding closed-form, fourier, pde, monte carlo, yield-curve, and risk engines simultaneously against quantlib and an independent reference oracle
- [treasury-runway-to-hardware-goal](behaviors/treasury-runway-to-hardware-goal.md) - projecting deterministic emergency runway and alberta gst-adjusted 512 gb workstation acquisition timelines from offline cibc ledgers

## constraints

see [constraints.md](constraints.md)
