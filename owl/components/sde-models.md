# sde-models

stochastic differential equation drift and diffusion laws written once so every milstein diffusion derivative, ito generator convexity term, and parameter sensitivity is derived symbolically.

## state

- geometric brownian motion parameters: spot `S0`, risk-free rate `r`, dividend yield `q`, and volatility `sigma`
- heston stochastic-volatility parameters: initial variance `v0`, mean-reversion speed `kappa`, long-run variance `theta`, vol-of-vol `xi`, and spot-vol correlation `rho`
- sabr smile parameters (`alpha`, `beta`, `rho`, `nu`), merton / kou jump-diffusion parameters (`lambda_J`, `mu_J`, `sigma_J`), and hull-white / vasicek / cir short-rate parameters (`kappa_r`, `theta_r`, `sigma_r`)
- cholesky correlation matrix `L: [D, D]` for multi-asset basket dynamics

## capabilities

- evaluate drift `mu(t, X, theta)` and diffusion `sigma(t, X, theta)` together with exact symbolic diffusion spatial derivative `sigma'(X)` for strong order-1.0 milstein stepping (`0.5 * sigma * sigma' * (dW^2 - dt)`) [not-implemented: greenfield spec]
- derive the exact symbolic ito infinitesimal generator `L f = df/dt + mu * df/dx + 0.5 * sigma^2 * d2f/dx2` on any smooth observable `f(t, x)` via first- and second-order symbolic differentiation [not-implemented: greenfield spec]
- step correlated multi-asset, full-truncation / andersen-qe heston variance, jump-diffusion, and mean-reverting short-rate paths without negative-variance NaNs [not-implemented: greenfield spec]

## interfaces

exposes:
- compiled scalar float64 and batched webgpu float32 drift, diffusion, milstein, and ito-generator kernels
- named refusal diagnostics when correlation matrices are non-positive-semidefinite or feller / volatility bounds are invalid

depends on:
- symbolic differentiation of `sel/stochastic.sel` during code generation

## invariants

- discounted asset price `exp(-(r - q) * t) * S_t` under risk-neutral drift satisfies the martingale conservation test within `3` standard errors across `65,536` antithetic paths
- symbolic milstein derivative `sigma * '[x] sigma(x)` and ito hessian term `'[x]'[x] f(x)` match central finite differences within `1e-8` in float64
