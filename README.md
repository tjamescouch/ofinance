# ofinance

[![Left, a fan of simulated prices spreading from 100 over one year, brightest in the middle. Right, the density at one year on the same price axis: the Fokker–Planck curve follows the simulated histogram, peaks near 110 and has a long lower tail that the dashed lognormal lacks.](examples/files/heston/heston.png)](https://tjamescouch.github.io/ofinance/)

**[Open it in your browser](https://tjamescouch.github.io/ofinance/)** · [Examples](examples/README.md)

Open Stochastic Calculus, Quantitative Derivatives & Personal Treasury Workbench — a browser-native Itô SDE simulator, Feynman–Kac / Fokker–Planck PDE solver, differentiable volatility-surface and multi-curve yield calibrator, pathwise-Greeks risk scope, and offline treasury runway engine in the **Thoughtscape** (`o`-series) suite, written on top of [Selection Calculus (`sel`)](https://github.com/tjamescouch/sel).

In quantitative libraries, thousands of lines of C++ hand-code Milstein diffusion derivatives ($\sigma\sigma'$), Itô Hessian convexity terms, Dupire local-volatility partials, Nelson–Siegel–Svensson forward rates, and per-payoff Greeks ($\Delta, \Gamma, \mathcal{V}\text{ega}, \Theta, \rho_d, \rho_f, \text{Vanna}, \text{Volga}$). In `ofinance`, stochastic drift/diffusion laws, option pricing kernels, yield-curve laws, and Expected Shortfall (`CVaR`) risk formulas live once in `sel/stochastic.sel`, and `sel` derives exact analytical derivatives symbolically (`'[S]`, `'[sigma]`, `'[S]'[S]`, `'[T]`), compiling directly to browser JavaScript, 65,536-path WebGPU WGSL, and float64 NumPy via [`sel2metal`](https://github.com/tjamescouch/sel2metal).

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/run.py                             # the workbench, served locally
.venv/bin/python src/ofinance.py examples/files/condor/condor.deck  # the reference engine, in the terminal
.venv/bin/pytest -n auto                                # dual-oracle CI: QuantLib + reference_quant.py + Node + Chrome
```

## Symbolic Calculus (`TeX` + `SEL`)

Every stochastic law, closed-form pricing kernel, yield-curve discount factor, and tail-risk metric is authored once in `sel/stochastic.sel` directly beneath its governing mathematical equation:

```math
V_{\mathrm{GK}}(S, K, T, r_d, r_f, \sigma, \phi) \;=\; \phi \Big( S e^{-r_f T} \Phi(\phi d_1) - K e^{-r_d T} \Phi\big(\phi (d_1 - \sigma\sqrt{T})\big) \Big), \qquad d_1 \;=\; \frac{\ln(S/K) + (r_d - r_f + \tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}}
```

```sel
bs_d1(S, K, T, r, q, sigma) = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt(T))
bs(S, K, T, r, q, sigma, phi) =
  phi * (S * exp(0.0 - q * T) * ncdf(phi * d1) - K * exp(0.0 - r * T) * ncdf(phi * (d1 - sigma * sqrt(T))))
  where d1 = bs_d1(S, K, T, r, q, sigma)
gk(S, K, T, rd, rf, sigma, phi) = bs(S, K, T, rd, rf, sigma, phi)
```

```math
y_{\mathrm{NSS}}(T) \;=\; \beta_0 + \beta_1 \frac{1 - e^{-T/\tau_1}}{T/\tau_1} + \beta_2 \!\left(\frac{1 - e^{-T/\tau_1}}{T/\tau_1} - e^{-T/\tau_1}\right) + \beta_3 \!\left(\frac{1 - e^{-T/\tau_2}}{T/\tau_2} - e^{-T/\tau_2}\right), \qquad f_{\mathrm{NSS}}(T) \;=\; \frac{\partial}{\partial T}\big(T\,y_{\mathrm{NSS}}(T)\big)
```

```sel
nss_l1(T, tau) = grow(0.0 - T / tau)
nss_l2(T, tau) = nss_l1(T, tau) - exp(0.0 - T / tau)
nss_yield(T, nb0, nb1, nb2, nb3, tau1, tau2) =
  nb0 + nb1 * nss_l1(T, tau1) + nb2 * nss_l2(T, tau1) + nb3 * nss_l2(T, tau2)
nss_ty(T, nb0, nb1, nb2, nb3, tau1, tau2) = T * nss_yield(T, nb0, nb1, nb2, nb3, tau1, tau2)
nss_fwd(T, nb0, nb1, nb2, nb3, tau1, tau2) = '[T] nss_ty(T, nb0, nb1, nb2, nb3, tau1, tau2)
```

## What it does

- **Models**: GBM, Garman–Kohlhagen FX (`gk`), CEV, Heston, SABR, Merton and Kou jumps, Vasicek, CIR and Hull–White short rates, and correlated baskets.
- **Claims & Early Exercise**: calls, puts, digitals, forwards, Asian arithmetic and geometric averages, barriers, lookbacks, American and Bermudan exercise (Crank–Nicolson + Rannacher startup with Brennan–Schwartz, PSOR, and policy-iteration linear complementarity solvers, plus Longstaff–Schwartz Monte Carlo), basket and exchange options, bonds and bond options.
- **Fixed Income, Tail Risk & Personal Treasury**: dual-curve OIS/IBOR zero-coupon bootstrapping, Nelson–Siegel–Svensson yield-curve fitting, exact symbolic bond DV01/duration/convexity, parametric and coherent historical Expected Shortfall (`CVaR_alpha`), Kelly and Markowitz Mean–Variance efficient frontiers, and offline [`oLedger`](tools/oledger/README.md) CIBC integer-cent savings runway & 512 GB workstation goal projection.
- **The workbench**: drag strikes on the payoff diagram, watch 65,536 WebGPU paths against the Fokker–Planck density, turn the implied and local volatility surfaces, calibrate Heston, SABR or SVI to quotes with arbitrage warnings, and see hedging error shrink as you rebalance more often. It is a static page with no server.

## How it is checked

Under Thoughtscape's **Universal Dual-Oracle Differential Standard**, `ofinance` (both Python and JavaScript) is held simultaneously against `QuantLib` and an independent first-principles reference oracle (`tests/reference_quant.py` with zero `.sel` imports) across >300 seeded decks and dedicated Level-5 test suites. Closed forms and Fourier prices agree to `1e-7` relative (`1e-12` on BSM and Garman–Kohlhagen), 4th-order Householder implied volatility round-trips prices to `< 1e-12` across deep ITM/OTM and ultra-short expiries, 1D PDE and American early-exercise prices agree to `< 5e-4`, multi-curve bootstrapping and bond DV01/convexity agree to `< 1e-11`, and every symbolic derivative matches 8th-order central differences to `< 1e-8`.

The deck language, tolerances and known limits are in [`docs/REFERENCE.md`](docs/REFERENCE.md); twelve decks with pictures are in [`examples/`](examples/README.md).

For study and research. It gives no investment advice and connects to no market.

## Specification (`owl/`)

This repository is specified in [OWL](https://github.com/tjamescouch/owl):

- [`owl/product.md`](owl/product.md) — system overview, components, behaviors, and constraints
- [`owl/components/sde-models.md`](owl/components/sde-models.md) — GBM, Garman–Kohlhagen FX, CEV, Heston, SABR, jump-diffusion, and short-rate laws with symbolic Milstein & Itô generator derivatives
- [`owl/components/payoff-and-greeks.md`](owl/components/payoff-and-greeks.md) — multi-leg contingent claims and symbolic autodiff + pathwise/likelihood-ratio 1st/2nd-order Greeks
- [`owl/components/monte-carlo-and-pde.md`](owl/components/monte-carlo-and-pde.md) — 65,536-path WebGPU Monte Carlo, Brennan–Schwartz / PSOR / policy-iteration American PDEs, and Fokker–Planck solvers
- [`owl/components/surface-calibrator.md`](owl/components/surface-calibrator.md) — 4th-order Householder implied volatility (`< 1e-12`), Heston/SABR/SVI calibration, and butterfly/calendar arbitrage checks
- [`owl/components/yield-curves-and-treasury-risk.md`](owl/components/yield-curves-and-treasury-risk.md) — multi-curve OIS/IBOR zero-coupon bootstrapping, Nelson–Siegel–Svensson curves, bond DV01/convexity, `CVaR_alpha`, Kelly/Mean–Variance frontier, and `oLedger` treasury runway
- [`owl/components/trading-desk-workbench.md`](owl/components/trading-desk-workbench.md) — monochrome phosphor path/density scope, 3D smile viewer, delta-hedge P&L simulator, and ARIA DOM payoff diagram
- [`owl/behaviors/model-to-risk-surface.md`](owl/behaviors/model-to-risk-surface.md) — interactive model-to-Greeks workflow
- [`owl/behaviors/differential-verification.md`](owl/behaviors/differential-verification.md) — dual-oracle `QuantLib` + `reference_quant.py` differential verification, Fokker–Planck vs Itô duality, and hedging convergence checks
- [`owl/behaviors/treasury-runway-to-hardware-goal.md`](owl/behaviors/treasury-runway-to-hardware-goal.md) — offline CIBC ledger ingestion to yield-discounted runway and 512 GB workstation goal projection
- [`owl/constraints.md`](owl/constraints.md) — single-source `.sel` stochastic calculus, `TeX`-above-`SEL` discipline, dual-oracle standard, and zero-backend browser stack

## License

[MIT](LICENSE).
