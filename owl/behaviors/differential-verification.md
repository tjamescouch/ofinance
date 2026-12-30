# differential-verification

continuous oracle verification holding both the python reference engine and the browser javascript and WebGPU engines against closed-form stochastic calculus identities and `QuantLib`.

## flow

1. symbolic Itô and Greek checks compare `sel2metal`-generated Milstein diffusion derivatives, Itô generator Hessians, and pathwise automatic-differentiation sensitivities against central finite differences (`< 1e-8` in float64).
2. analytical closed-form checks verify Black-Scholes-Merton prices and all analytic Greeks (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`, `Vanna`, `Volga`), non-central chi-square `CEV` prices and zero-absorption probabilities (`0 < beta < 1`), Margrabe exchange options, geometric Asian options, Rubinstein-Reiner single-barrier options, Vasicek and CIR zero-coupon bonds, Hagan asymptotic `SABR`, and Carr-Madan Fourier `Heston` to `< 1e-7` relative accuracy.
3. seeded `>= 250`-deck differential corpus spanning vanilla, barrier, American, Asian, lookback, correlated basket, Heston, Merton jump-diffusion, `CEV`, `SABR`, and short-rate families compares both the Python reference solver and the browser solver directly against `QuantLib` (`< 1e-7` relative on closed-form, `< 5e-4` on 1d Crank-Nicolson PDE and American early exercise, `< 1e-3` on 2d Heston PDE, and `< max(3 * stderr, 5e-4 * S0)` on variance-reduced Monte Carlo).
4. Fokker-Planck versus Itô duality and WebGPU parity checks evolve `65,536` WebGPU paths across `GBM`, `CEV` (including zero-absorbing regimes), `Heston`, jump-diffusion, `SABR`, baskets, and short rates under software Vulkan in CI, verifying pathwise median parity (`< 1e-5`), `VaR_99` parity (`< 1e-3`), and terminal distribution agreement against forward Fokker-Planck PDE density (`Kolmogorov-Smirnov < 1e-2`).
5. discrete delta-hedging convergence checks verify that self-financing replication variance shrinks monotonically across `12 -> 52 -> 252 -> 1,008` re-hedging steps on simulated `GBM` paths.
6. mesh calibration checks fit quotes that `QuantLib` prices from a known local volatility and quotes from a `Heston` law other than the deck's, reprice the fitted local-volatility and leverage meshes with `QuantLib` (`< 2` bps RMS), and difference the adjoint gradient centrally (`< 1e-7` of its norm).

## failure modes

- American early-exercise discretization bias between PDE and `LSM` Monte Carlo: oracle holds the Crank-Nicolson policy-iteration PDE against `QuantLib` `FdBlackScholesVanillaEngine` (`< 5e-4`) and compares `LSM` against the matching `50`-date Bermudan PDE value—never exceeding the upper bound beyond `3 * stderr + 1e-4 * max(PV, 1)` and falling at most `1e-3 * max(PV, 1)` below `3 * stderr`.
- Crank-Nicolson Gamma oscillation near digital or barrier payoff kinks: Rannacher half-step backward-Euler damping at payoff and barrier discontinuities is enforced and verified for non-oscillatory `Gamma`.
