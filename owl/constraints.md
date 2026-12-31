# constraints

architectural, mathematical, verification, and security rules that govern every module and markdown specification in ofinance under the Thoughtscape studio standard.

## single source of stochastic calculus

> write all sde drift and diffusion laws, itô generator operators, closed-form pricing kernels, black-scholes / garman-kohlhagen / sabr formulas, nelson-siegel-svensson curves, and parametric expected shortfall laws once in `sel/stochastic.sel`; never hand-author milstein derivatives (`sigma * sigma'`), symbolic greek partials, forward-rate derivatives, or dupire local-volatility partials in python, javascript, or wgsl.

- compile `sel/stochastic.sel` via `sel2metal` into committed standalone browser and python modules (`viewer/stochastic.sel.mjs`, `viewer/stochastic.wgsl.mjs`, and `src/_stochastic_gen.py`) so contributors and ci run without building `sel2metal` first
- regenerate committed `.mjs`, `.wgsl`, and python artifacts whenever `sel/*.sel` changes; a test regenerates them and requires identical text

## tex above sel documentation rule

- precede every fenced `sel` code block across `README.md`, `owl/**`, and `tools/**` directly with its matching fenced `math` tex equation block, enforced by an automated markdown test:

```math
\mathcal{L} f(S) \;=\; \mu(S)\,\frac{\partial f}{\partial S} + \frac{1}{2}\,\sigma(S)^2\,\frac{\partial^2 f}{\partial S^2}, \qquad \mathrm{Milstein}(S) \;=\; \frac{1}{2}\,\sigma(S)\,\sigma'(S)
```

```sel
gbm_mil(S, sigma) = 0.5 * gbm_sig(S, sigma) * ('[S] gbm_sig(S, sigma))
ito_log(S, mu, sig) = mu * ('[S] log(S)) + 0.5 * sig * sig * ('[S] ('[S] log(S)))
```

## dual-oracle differential verification & stack

- reference engine and verification suite: python 3, numpy, scipy, and pytest, running every pricing, greek, implied-volatility, yield-curve, bond-risk, and portfolio-risk computation side-by-side against both `QuantLib` (`QuantLib-Python`) and an independent first-principles oracle `tests/reference_quant.py` containing zero `.sel` or `ofinance` imports
- browser workbench: vanilla es modules, single static `viewer/index.html`, web workers, canvas 2d / webgl2 surface rendering, and webgpu wgsl compute
- zero runtime server or cloud backend: run the workbench client-side from static files and run `tools/oledger/oledger.py` strictly offline with zero network imports and integer-cent accounting

## scientific honesty & scope

- educational, quantitative research, and offline personal-ledger instrument only: never connect to live brokerage order routing, custody, or personalized investment advice feeds
- display Monte Carlo `95%` confidence intervals (`+- 1.96 * stderr`), martingale drift errors, and static butterfly and calendar arbitrage warnings transparently alongside every price [partial: baskets and short rates report no martingale error, and arbitrage is checked only on calibrated surfaces]
- display every Monte Carlo Greek with its own `95%` interval [not-implemented: the engines compute the standard errors, but the page and its telemetry card print these Greeks without them, and leave `Vanna` and `Volga` blank wherever a PDE price takes precedence]
- refuse unsupported payoff cards, invalid expiries, or non-positive-semidefinite correlation or covariance matrices explicitly by name

## layout & style

- keep repository root minimal (`LICENSE`, `README.md`, `pyproject.toml`, `requirements.txt`, `sel/`, `src/`, `viewer/`, `docs/`, `examples/`, `tools/`, `tests/`, `owl/`)
- maintain the monochrome Thoughtscape `o`-series bench-instrument aesthetic (`#0a0a0a` ground, calibrated `10 x 8` phosphor graticule, print-sharp typography, and full keyboard and aria dom accessibility on interactive payoff legs and strikes)
- license all original code, `.sel` specifications, and documentation under mit (`LICENSE`)
