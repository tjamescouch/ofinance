# payoff-and-greeks

declarative contingent-claim payoff specification and exact symbolic sensitivity engine computing first- and second-order greeks without finite-difference bump-and-revalue noise.

## state

- instrument schedule: strikes `K`, maturities `T`, observation dates `t_1..t_M`, barrier levels `B`, rebate amounts, and multi-leg portfolio weights
- smoothing bandwidth `eps` for discontinuous digital or barrier payoffs and likelihood-ratio (score-function / malliavin weight) accumulators

## capabilities

- express european calls and puts, vertical/butterfly/calendar spreads, straddles, digitals, asian arithmetic/geometric averages, up/down knock-in and knock-out barriers, lookbacks, and multi-asset rainbow/basket claims [partial: under sabr, barriers and lookbacks have a monte carlo price but no greeks, and early exercise is refused, as it is for knock-ins under every model]
- compute exact pathwise automatic-differentiation sensitivities (`Delta = dV/dS0`, `Vega = dV/dsigma`, `Rho = dV/dr`, `Theta = -dV/dT`, plus heston `dV/dv0`, `dV/dxi`, `dV/drho`) in a single reverse-mode pass
- compute unbiased `Gamma = d2V/dS0^2`, `Vanna = d2V/(dS0 dsigma)`, `Volga = d2V/dsigma^2`, and discontinuous digital/barrier greeks via hybrid pathwise + likelihood-ratio / malliavin weights [partial: second-order monte carlo greeks under gbm, and under cev and heston for calls, puts and digitals only; heston volatility derivatives, and all cev greeks once paths reach zero, are central differences, not unbiased]

## interfaces

exposes:
- portfolio present value `V`, standard error, and full greek matrix (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`, `Vanna`, `Volga`) per leg and across spot-by-time grids

depends on:
- [sde-models](sde-models.md) for path tangent / adjoint propagation and score weights

## invariants

- european call and put prices and all five primary greeks (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`) satisfy exact put-call parity (`C - P = S0 * exp(-q*T) - K * exp(-r*T)`) within `1e-10` on pde/closed-form solves and within statistical standard error on pathwise monte carlo
- pathwise automatic-differentiation `Delta` and `Vega` on smooth payoffs have strictly lower monte carlo variance than unseeded bump-and-revalue finite differences and match common-random-number central differences within `1e-6` per path
