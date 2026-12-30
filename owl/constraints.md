# constraints

## single source of stochastic calculus

> write all sde drift and diffusion laws, itô generator operators, payoff kernels, and black-scholes / sabr formulas once in `sel/stochastic.sel`; never hand-author milstein derivatives (`sigma * sigma'`), pathwise greek partials, or dupire local-volatility partials in python, javascript, or wgsl.

- compile `sel/stochastic.sel` via `sel2metal` into committed standalone browser and python modules (`viewer/stochastic.sel.mjs`, `viewer/stochastic.wgsl.mjs`, and `src/_stochastic_gen.py`) so contributors and ci run without building `sel2metal` first
- regenerate committed `.mjs`, `.wgsl`, and python artifacts whenever `sel/*.sel` changes; a test regenerates them and requires identical text [partial: ci has no `sel2metal`, so it skips that test and a stale kernel can merge]

## stack

- reference engine and verification suite: python 3, numpy, scipy, and pytest, using `QuantLib` (`QuantLib-Python`) strictly as an independent differential test oracle in `tests/`
- browser workbench: vanilla es modules, single static `viewer/index.html`, web workers, canvas 2d / webgl2 surface rendering, and webgpu wgsl compute
- zero runtime python or server backend: run the entire workbench client-side from static files

## scientific honesty & scope

- educational and quantitative research instrument only: never connect to live brokerage order routing, custody, or personalized investment advice feeds
- display Monte Carlo `95%` confidence intervals (`+- 1.96 * stderr`), martingale drift errors, and static butterfly and calendar arbitrage warnings transparently alongside every price [partial: baskets and short rates report no martingale error, and arbitrage is checked only on calibrated surfaces]
- display every Monte Carlo Greek with its own `95%` interval [not-implemented: the engines compute the standard errors, but the page and its telemetry card print these Greeks without them, and leave `Vanna` and `Volga` blank wherever a PDE price takes precedence]
- refuse unsupported payoff cards, invalid expiries, or non-positive-semidefinite correlation matrices explicitly by name

## layout & style

- keep repository root minimal (`LICENSE`, `README.md`, `pyproject.toml`, `requirements.txt`, `sel/`, `src/`, `viewer/`, `docs/`, `examples/`, `tests/`, `owl/`)
- maintain the monochrome `o`-series bench-instrument aesthetic (`#0a0a0a` ground, calibrated `10 x 8` phosphor graticule, print-sharp typography, and full keyboard and aria dom accessibility on interactive payoff legs and strikes)
- license all original code, `.sel` specifications, and documentation under mit (`LICENSE`)
