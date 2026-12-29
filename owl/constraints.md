# constraints

## single source of stochastic calculus

> write all sde drift and diffusion laws, ito generator operators, payoff kernels, and black-scholes / sabr formulas once in `sel/stochastic.sel`; never hand-author milstein derivatives (`sigma * sigma'`), pathwise greek partials, or dupire local-vol partials in python, javascript, or wgsl.

- compile `sel/stochastic.sel` via `sel2metal` into committed standalone browser modules (`viewer/stochastic.sel.mjs` and `viewer/stochastic.wgsl.mjs`) so contributors and ci can run and test without building `sel2metal` first.
- regenerate committed `.mjs` and `.wgsl` artifacts whenever `sel/*.sel` changes.

## stack

- reference engine and verification suite: python 3, numpy, scipy, pytest, with `QuantLib` (`QuantLib-Python`) used strictly as an independent differential test oracle in `tests/`.
- browser workbench: vanilla es modules (`viewer/*.mjs`), single static `viewer/index.html`, web workers, canvas 2d / webgl2 surface rendering, and webgpu wgsl compute.
- zero runtime python or server backend: the entire workbench runs client-side from static files on github pages.

## scientific honesty & scope

- educational and quantitative research instrument only: never connect to live brokerage order routing, custody, or personalized investment advice feeds.
- display monte carlo `95%` confidence intervals (`+- 1.96 * stderr`), martingale drift errors, and static butterfly/calendar arbitrage warnings transparently alongside every price.
- refuse unsupported payoff cards, invalid expiries, or non-psd correlation matrices explicitly by name.

## layout & style

- keep repository root minimal (`LICENSE`, `README.md`, `pyproject.toml`, `requirements.txt`, `sel/`, `src/`, `viewer/`, `docs/`, `examples/`, `tests/`, `owl/`), matching `ospice`, `owavefront`, and `omolecule`.
- maintain the restrained monochrome `o`-series bench-instrument aesthetic (`#0a0a0a` ground, calibrated `10 x 8` phosphor graticule, print-sharp typography, and full keyboard/aria dom accessibility on interactive payoff legs and strikes).
- license all original code, `.sel` specifications, and documentation under mit (`LICENSE`).
