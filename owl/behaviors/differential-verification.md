# differential-verification

continuous oracle verification holding both the python reference engine and the browser javascript and WebGPU engines against closed-form stochastic calculus identities and `QuantLib`.

## flow

1. symbolic Itô and Greek checks compare `sel2metal`-generated Milstein diffusion derivatives, Itô generator Hessians, and pathwise automatic-differentiation sensitivities against central finite differences (`< 1e-8` in float64).
2. analytical closed-form checks verify Black-Scholes-Merton prices and all analytic Greeks (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`, `Vanna`, `Volga`), non-central chi-square `CEV` prices and zero-absorption probabilities (`0 < beta < 1`), Margrabe exchange options, geometric Asian options, Rubinstein-Reiner single-barrier options, Vasicek and CIR zero-coupon bonds, Hagan asymptotic `SABR`, and Carr-Madan Fourier `Heston` to `< 1e-7` relative accuracy.
3. seeded `>= 250`-deck differential corpus spanning vanilla, barrier, American, Asian, lookback, correlated basket, Heston, Merton jump-diffusion, `CEV`, `SABR`, and short-rate families compares both the Python reference solver and the browser solver directly against `QuantLib` (`< 1e-7` relative on closed-form, `< 5e-4` on 1d Crank-Nicolson PDE and American early exercise, `< 1e-3` on 2d Heston PDE, and `< max(3 * stderr, 5e-4 * S0)` on variance-reduced Monte Carlo).
4. Fokker-Planck versus Itô duality and WebGPU parity checks evolve `65,536` WebGPU paths across `GBM`, `CEV` (including zero-absorbing regimes), `Heston`, jump-diffusion, `SABR`, baskets, and short rates under software Vulkan in CI, verifying pathwise median parity (`< 1e-5`), `VaR_99` parity (`< 1e-3`), and terminal distribution agreement against forward Fokker-Planck PDE density (`Kolmogorov-Smirnov < 1e-2`).
5. multi-asset checks hold Bermudan, callable, and European legs on `2` and `3` assets against quadrature over independent Brownian motions, `2`-asset Bermudan options against `QuantLib` `Fd2dBlackScholesVanillaEngine`, `5`- and `8`-asset geometric baskets against the single lognormal asset they equal, Python against JavaScript (`1e-8` relative on prices and bounds, `1e-7` on cross-Greeks), and WebGPU against float64 (`5e-5` relative on prices and bounds).
6. fault checks break the WebGPU shaders on purpose: a lost store, a wrong path, a wrong bound, a wrong `Gamma` weight, and a wrong regression solve each fail the startup check, a lost store confined to `12`-date shaders fails the replay, the page names the fault and shows float64's price, and unaltered shaders pass both.
7. discrete delta-hedging convergence checks verify that self-financing replication variance shrinks monotonically across `12 -> 52 -> 252 -> 1,008` re-hedging steps on simulated `GBM` paths.

## failure modes

- GPU driver or shader-compiler fault on a reader's machine, which raises no error: workbench runs fixed path, range-accrual, and worst-of decks in float32 and float64 before showing any WebGPU result, and on disagreement turns WebGPU off until the page is reloaded, names the reason, and answers in float64.
- fault confined to one deck's generated shader, which fixed decks cannot meet: workbench replays `512` paths of every WebGPU path cloud and multi-asset leg in float64, drops a result that disagrees, names the reason, and answers in float64.
- American early-exercise discretization bias between PDE and `LSM` Monte Carlo: oracle holds the Crank-Nicolson policy-iteration PDE against `QuantLib` `FdBlackScholesVanillaEngine` (`< 5e-4`) and compares `LSM` against the matching `50`-date Bermudan PDE value—never exceeding the upper bound beyond `3 * stderr + 1e-4 * max(PV, 1)` and falling at most `1e-3 * max(PV, 1)` below `3 * stderr`.
- Crank-Nicolson Gamma oscillation near digital or barrier payoff kinks: Rannacher half-step backward-Euler damping at payoff and barrier discontinuities is enforced and verified for non-oscillatory `Gamma`.
