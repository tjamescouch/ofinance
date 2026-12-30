# trading-desk-workbench

zero-backend monochrome quantitative bench instrument pairing an interactive accessible payoff and Greek diagram, a 3d volatility-smile and PDE surface canvas, and a phosphor SDE path and Fokker-Planck density scope.

## state

- canonical declarative instrument and model deck text as sole source of truth, shareable via `#deck=` URL fragments and per-example gallery deep links
- active view mode (`PATHS & DENSITY`, `PAYOFF & GREEKS`, `VOL SMILE 3D`, `PDE SURFACE`, `CALIBRATION`, `DELTA-HEDGE P&L`), hovered or focused option leg, strike, or expiry slice, and calibrated graticule cursors

## capabilities

- render a `10 x 8` division phosphor scope displaying live `65,536`-path WebGPU Itô diffusion clouds alongside the overlaid forward Fokker-Planck density `p(S, t)` and early-exercise boundary `S*(t)`
- render an interactive multi-leg payoff and Greek diagram where every option leg, strike pin, barrier rail, and expiry marker is a keyboard-focusable element with complete ARIA roles, labels, pressed states, and polite live announcements
- probe directly on the payoff diagram, smile curve, or 3d volatility surface: hovering or tabbing over any leg, strike, or `(K, T)` grid point opens a live telemetry card (`PV`, `IV %`, `Delta`, `Gamma`, `Vega`, `Theta`, `Vanna`, `Volga`, `P(ITM)`) and highlights that leg's sensitivity trace on the scope [partial: `P(ITM)` is given for call and put legs only, not for surface nodes]
- drag strike pins, barrier rails, or expiry markers directly on the diagram to mutate only the affected deck tokens while re-solving closed-form and coarse-grid PDE frames off-thread in `< 16 ms` per frame and committing the full-resolution PDE and GPU path solve on pointer release [partial: legs that only Monte Carlo can price, knock-ins under Heston, and American or barrier legs under Merton and Kou exceed `16 ms` during drag, and WebGPU path clouds redraw upon drag release]
- simulate discrete-time delta-hedging replication error (`P&L` histogram across hedging frequencies `N = 12, 52, 252` steps and proportional transaction costs) to visualize Itô hedging variance collapsing as `dt -> 0`

## interfaces

exposes:
- static browser application at `viewer/index.html` with Web Worker and WebGPU execution

depends on:
- [sde-models](sde-models.md), [payoff-and-greeks](payoff-and-greeks.md), [monte-carlo-and-pde](monte-carlo-and-pde.md), and [surface-calibrator](surface-calibrator.md)

## invariants

- round-tripping any preset or multi-leg deck through direct strike or barrier dragging preserves hand-authored deck comments and unedited parameters
- all Monte Carlo, PDE, and `.calibrate` solves execute inside background Web Workers while surfacing explicit busy status so scope cursors and 3d surface rotation never block the UI thread
