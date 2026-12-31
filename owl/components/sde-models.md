# sde-models

stochastic differential equation drift and diffusion laws written once so every milstein diffusion derivative, itô generator convexity term, and parameter sensitivity is derived symbolically.

## state

- geometric brownian motion (`gbm`), garman-kohlhagen foreign-exchange (`gk` with domestic rate `rd` and foreign rate `rf`), and constant-elasticity-of-variance (`cev`, `0 < beta <= 1` with exact absorption mass at zero) parameters: spot `S0`, risk-free rate `r`, dividend yield `q`, volatility `sigma`, and elasticity `beta`
- heston stochastic-volatility parameters: initial variance `v0`, mean-reversion speed `kappa`, long-run variance `theta`, vol-of-vol `xi`, and spot-vol correlation `rho`
- sabr smile parameters (`alpha`, `beta`, `rho`, `nu`), merton / kou jump-diffusion parameters (`lambda_J`, `mu_J`, `sigma_J`), and hull-white / vasicek / cir short-rate parameters (`kappa_r`, `theta_r`, `sigma_r`)
- Cholesky correlation factor `L` for multi-asset basket dynamics

## capabilities

- evaluate drift `mu(t, X, theta)` and diffusion `sigma(t, X, theta)` together with exact symbolic diffusion spatial derivative `sigma'(X)` for strong order-`1.0` Milstein stepping (`0.5 * sigma * sigma' * (dW^2 - dt)`)
- derive the exact symbolic Itô infinitesimal generator `L f = df/dt + mu * df/dx + 0.5 * sigma^2 * d2f/dx2` on any smooth observable `f(t, x)` via first- and second-order symbolic differentiation
- step correlated multi-asset baskets, Garman-Kohlhagen FX spots, absorbing-zero `CEV` (`S^(1 - beta)` moment-matched transitions), full-truncation / quadratic-exponential Heston variance, jump-diffusion, `SABR`, and mean-reverting short-rate paths across Python, JavaScript, and WebGPU without negative-variance `NaN`s
- simulate non-Markovian rough-volatility paths (`rBergomi` and rough Heston driven by fractional Brownian Volterra kernels `K(t - s) = (t - s)^(H - 0.5)` with Hurst exponent `0 < H < 0.5` and hybrid multifactor Markovian lifting) authored directly in `.sel` [not-implemented: today's volatility models are Markovian (`GBM`, `GK`, `CEV`, `Heston`, `SABR`, and jump-diffusion); fractional Brownian kernel convolution and rough Bergomi `.sel` path stepping are not yet built]
- refuse `CEV` with `beta > 1` by name, in every engine and on the page, until Monte Carlo and PDE agree there

## interfaces

exposes:
- compiled scalar float64 and batched WebGPU float32 drift, diffusion, Milstein, and Itô-generator kernels
- named refusal diagnostics when correlation matrices are non-positive-semidefinite or volatility/expiry bounds are invalid

depends on:
- symbolic differentiation of `sel/stochastic.sel` during code generation

## invariants

- discounted asset price `exp(-(r - q) * t) * S_t` under risk-neutral drift satisfies the martingale conservation test within `3` standard errors across `65,536` antithetic paths (including `CEV` regimes where a non-zero fraction of paths absorb at `S = 0`)
- zero is absorbing under `CEV` for `0 < beta < 1`: a path, a PDE value, and the forward density that reach `S = 0` stay there, and `P(S_T = 0)` is exact [partial: tests hold it to `3e-3` by density and `5e-3` by paths, for `beta` from `0.05` to `0.7`; from `beta = 0.99` up zero is treated as out of reach]
- symbolic Milstein derivative `sigma * '[x] sigma(x)` and Itô Hessian term `'[x]'[x] f(x)` match 8th-order central finite differences within `1e-8` in float64:

```math
\sigma_{\mathrm{CEV}}(S) \;=\; \sigma S_{\mathrm{ref}}\!\left(\frac{S}{S_{\mathrm{ref}}}\right)^{\!\beta}, \qquad m_{\mathrm{CEV}}(S) \;=\; \frac{1}{2}\,\sigma_{\mathrm{CEV}}(S)\,\frac{\partial \sigma_{\mathrm{CEV}}(S)}{\partial S}
```

```sel
cev_sig(S, sigma, beta, Sref) = sigma * Sref * exp(beta * log(S / Sref))
cev_mil(S, sigma, beta, Sref) = 0.5 * cev_sig(S, sigma, beta, Sref) * ('[S] cev_sig(S, sigma, beta, Sref))
```
