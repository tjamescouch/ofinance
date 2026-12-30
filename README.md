# ofinance

[![Left, a fan of simulated prices spreading from 100 over one year, brightest in the middle. Right, the density at one year on the same price axis: the Fokker–Planck curve follows the simulated histogram, peaks near 110 and has a long lower tail that the dashed lognormal lacks.](examples/files/heston/heston.png)](https://tjamescouch.github.io/ofinance/)

**[Open it in your browser](https://tjamescouch.github.io/ofinance/)** · [Examples](examples/README.md)

Open Stochastic Calculus & Quantitative Derivatives Workbench — a browser-native Itô SDE simulator, Feynman–Kac / Fokker–Planck PDE solver, differentiable volatility-surface calibrator, and pathwise-Greeks risk scope written on top of [Selection Calculus (`sel`)](https://github.com/tjamescouch/sel).

In quantitative libraries, thousands of lines of C++ hand-code Milstein diffusion derivatives ($\sigma\sigma'$), Itô Hessian convexity terms, Dupire local-volatility partials, and per-payoff Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \text{Vanna}, \text{Volga}$). In `ofinance`, stochastic drift/diffusion laws and payoffs live once in `sel/stochastic.sel`, and `sel` derives exact analytical derivatives symbolically (`'[S]`, `'[sigma]`, `'[S]'[S]`), compiling directly to browser JavaScript and 65,536-path WebGPU WGSL via [`sel2metal`](https://github.com/tjamescouch/sel2metal) and held against closed-form stochastic calculus identities and `QuantLib` in CI.

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/run.py                             # the workbench, served locally
.venv/bin/python src/ofinance.py examples/files/condor/condor.deck  # the reference engine, in the terminal
.venv/bin/pytest -n auto                                # needs Node; Chrome too for the browser tests
```

## What it does

- **Models**: GBM, CEV, Heston, SABR, Merton and Kou jumps, Vasicek, CIR and Hull–White short rates, and correlated baskets.
- **Claims**: calls, puts, digitals, forwards, Asian averages, barriers, lookbacks, American and Bermudan exercise, basket and exchange options, Bermudan basket, best-of and worst-of options, callable range accruals and autocalls on up to 8 assets, bonds and bond options, in any number of legs.
- **Up to three independent prices per leg**: closed form or Fourier integral, PDE, and Monte Carlo with its 95% interval, side by side.
- **The workbench**: drag strikes on the payoff diagram, watch 65,536 WebGPU paths against the Fokker–Planck density, turn the implied and local volatility surfaces, calibrate Heston, SABR or SVI to quotes with arbitrage warnings, and see hedging error shrink as you rebalance more often. It is a static page with no server.

## How it is checked

Both engines, Python and JavaScript, are held against `QuantLib` on 300 seeded decks. Closed forms and Fourier prices agree to 1e-7 relative, PDE prices to 5e-4 (Heston's to 1e-3). Every symbolic derivative is compared with central differences to 1e-8, WebGPU paths with float64 paths, and the page is driven in headless Chrome.

The deck language, tolerances and known limits are in [`docs/REFERENCE.md`](docs/REFERENCE.md); thirteen decks with pictures are in [`examples/`](examples/README.md).

For study and research. It gives no investment advice and connects to no market.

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
