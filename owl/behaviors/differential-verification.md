# differential-verification

continuous oracle verification holding both the python reference engine and the browser javascript / webgpu engine against closed-form stochastic calculus identities and `quantlib`.

## flow

1. symbolic ito & greek referee checks `sel2metal`-generated milstein diffusion derivatives, ito generator hessians, and pathwise automatic-differentiation sensitivities against central finite differences (`< 1e-8` in float64).
2. analytical closed-form oracle checks black-scholes-merton prices and all analytic greeks (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`, `Vanna`, `Volga`), margrabe exchange options, geometric asian options, rubinstein-reiner single-barrier options, vasicek / cir zero-coupon bond formulas, hagan asymptotic `sabr`, and carr-madan fourier `heston` to `< 1e-7` relative accuracy.
3. seeded differential derivatives corpus (`>= 250` randomized multi-model decks spanning european, american, barrier, asian, basket, heston, jump-diffusion, and short-rate claims) compares `src/ofinance.py` and `viewer/finance.mjs` directly against `QuantLib-Python` (`quantlib`) in ci (`< 1e-6` relative on closed-form/fourier, `< 5e-4` on crank-nicolson pde and american early exercise, and `< 3` standard errors on variance-reduced monte carlo, or `5e-4 * S0` where the time step's own error is larger; the 2d heston pde is held to `1e-3`).
4. fokker-planck vs ito duality test evolves 65,536 webgpu paths (under software vulkan in ci) and compares empirical terminal distributions and moments against the forward fokker-planck pde density (`kolmogorov-smirnov < 1e-2`).
5. discrete delta-hedging convergence test verifies that self-financing replication variance shrinks monotonically across `12 -> 52 -> 252 -> 1,008` re-hedging steps on simulated gbm paths.

## failure modes

- american exercise boundary discretization noise between binomial/pde and `LSM` monte carlo: oracle compares crank-nicolson pde against `QuantLib` `FdBlackScholesVanillaEngine` (`< 5e-4`) and checks `LSM` against the same contract with `50` exercise dates: never above it, and at most `5e-3` below beyond `3 * stderr`.
- crank-nicolson oscillation near digital or barrier discontinuities: rannacher `4` half-step backward-euler damping at payoff/barrier kinks is enforced and checked for non-oscillatory `Gamma`.
