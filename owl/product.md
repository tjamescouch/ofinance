# ofinance

browser-native stochastic calculus and quantitative derivatives workbench whose itô sde drift-diffusion laws, milstein corrections, pathwise and likelihood-ratio greeks, and feynman-kac pricing pdes are derived symbolically from selection calculus.

## components

- [sde-models](components/sde-models.md) - symbolic drift, volatility, jump, and short-rate laws with exact itô and milstein derivatives
- [payoff-and-greeks](components/payoff-and-greeks.md) - composable contingent-claim payoff algebra and automatic first- and second-order greeks
- [monte-carlo-and-pde](components/monte-carlo-and-pde.md) - parallel gpu path simulator, american least-squares exerciser, and crank-nicolson feynman-kac pde solver
- [surface-calibrator](components/surface-calibrator.md) - differentiable implied-volatility surface and yield-curve fitter with arbitrage checks
- [trading-desk-workbench](components/trading-desk-workbench.md) - zero-backend monochrome risk scope, volatility-smile surface viewer, and accessible payoff diagram

## behaviors

- [model-to-risk-surface](behaviors/model-to-risk-surface.md) - editing an sde or payoff deck, simulating paths and pdes, and probing live greeks and smiles
- [differential-verification](behaviors/differential-verification.md) - holding monte carlo, pde, and symbolic greeks against closed-form analytical solutions and quantlib

## constraints

see [constraints.md](constraints.md)
