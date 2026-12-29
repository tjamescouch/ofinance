# trading-desk-workbench

zero-backend monochrome quantitative bench instrument pairing an interactive payoff & greek diagram (with aria dom legs), a 3d volatility-smile / pde surface canvas, and a phosphor sde path & fokker-planck density scope.

## state

- canonical declarative instrument and model deck text (sole source of truth, shareable via `#deck=` url fragments)
- active view mode (`PATHS & DENSITY`, `PAYOFF & GREEKS`, `VOL SMILE 3D`, `PDE SURFACE`, `CALIBRATION`, `DELTA-HEDGE P&L`), hovered/probed option leg, strike, or expiry slice, and calibrated graticule cursors

## capabilities

- render a `10 x 8` division phosphor scope displaying live 65,536-path webgpu ito diffusion clouds alongside the overlaid forward fokker-planck density `p(S, t)` and early-exercise boundary `S*(t)`
- render an interactive multi-leg payoff and greek diagram where every option leg (`[data-leg]`), strike pin (`[data-strike]`), barrier rail (`[data-barrier]`), and expiry marker (`[data-expiry]`) is a keyboard-focusable dom element with full aria roles, labels, pressed states, and polite live announcements
- point-to-probe directly on the payoff diagram, smile curve, or 3d vol surface: hovering or tabbing over any leg, strike, or `(K, T)` grid point opens a live telemetry card (`PV`, `IV %`, `Delta`, `Gamma`, `Vega`, `Theta`, `Vanna`, `Volga`, `P(ITM)`) and highlights that leg's sensitivity trace on the scope
- drag strike pins or barrier rails directly on the diagram to mutate only the affected tokens in the deck while re-solving pde and gpu greeks off-thread in under `16 ms` per frame [partial: legs priced only by simulation, such as an arithmetic asian, and knock-ins under heston take longer; frames use coarser grids, with the full solve on release; gpu paths are redrawn after the drag]
- simulate discrete-time delta-hedging replication error (`P&L` histogram across hedging frequencies `N = 12, 52, 252` steps and transaction costs) to visualize ito hedging variance collapsing as `dt -> 0`

## interfaces

exposes:
- static browser application served from `viewer/index.html` with web-worker and webgpu execution

depends on:
- [sde-models](sde-models.md), [payoff-and-greeks](payoff-and-greeks.md), [monte-carlo-and-pde](monte-carlo-and-pde.md), and [surface-calibrator](surface-calibrator.md)

## invariants

- round-tripping any preset or multi-leg deck through direct strike/barrier dragging preserves hand-authored deck comments and non-edited parameters
- all monte carlo, pde, and `.calibrate` runs execute in background web workers so scope cursors and 3d surface rotation never freeze the ui thread
