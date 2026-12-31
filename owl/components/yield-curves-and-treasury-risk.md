# yield-curves-and-treasury-risk

multi-curve ois/ibor zero-coupon bootstrapper, nelson-siegel-svensson yield-curve calibrator, fixed-income sensitivity calculator, coherent expected-shortfall and kelly/mean-variance portfolio engine, and offline oledger treasury runway planner.

## state

- multi-curve fixed-income state: `ZeroCurve` pillar maturities and log-discount factors (`OIS` discount curve `P_d(0, T)` and forward tenor projection curve `P_f(0, T)`), `NSSCurve` parameters `(beta_0, beta_1, beta_2, beta_3, tau_1, tau_2)`, and coupon bond cashflow schedules
- portfolio and treasury risk state: asset expected return vector `mu`, positive-definite covariance matrix `Sigma`, confidence level `alpha`, offline `oLedger` integer-cent monthly CIBC cashflows, Home-Cook vs. Uber Piggy Bank balance, and Thoughtscape hardware-goal parameters

## capabilities

- bootstrap piecewise log-linear zero-coupon discount curves (`bootstrap_zero_curve`) from deposits, zero rates, par bonds, OIS swaps, and dual-curve OIS-discounted IBOR swaps (`MultiCurve`), re-pricing all input instruments to `< 1e-13` par error
- fit 6-parameter Nelson-Siegel-Svensson yield curves (`fit_nss` / `NSSCurve`) using exact `.sel` symbolic parameter Jacobians and symbolic instantaneous forward rates `f(T) = '[T](T * y(T))`
- compute fixed-rate bond dirty/clean prices, Halley-solved continuous and periodic YTM, Macaulay duration, Modified duration, parallel/curve `DV01`, and exact Convexity (`bond_analytics`) from symbolic `.sel` cashflow derivatives (`bond_cf_pv`)
- compute parametric Gaussian Value-at-Risk and Expected Shortfall (`parametric_cvar`) with exact symbolic `.sel` Euler component-CVaR risk decomposition, alongside coherent Acerbi-Tasche historical Expected Shortfall (`historical_cvar`), continuous-time full/fractional Kelly allocations (`kelly_allocation`), and constrained/unconstrained Markowitz Mean-Variance efficient frontiers (`mean_variance_frontier`)
- connect `ofinance` yield-curve discounting and `CVaR_alpha` cashflow-at-risk to `tools/oledger/oledger.py` (`treasury_runway_plan` and `LocalLedgerDB.workstation_runway_projection`) to compute deterministic emergency runway, 5% Alberta GST Input Tax Credit shields, and months-to-goal projections for a Thoughtscape 512 GB workstation

## interfaces

exposes:
- `ZeroCurve`, `MultiCurve`, `bootstrap_zero_curve`, `NSSCurve`, `fit_nss`, and `bond_analytics`
- `parametric_cvar`, `historical_cvar`, `kelly_allocation`, `mean_variance_frontier`, `treasury_runway_plan`, and `LocalLedgerDB.workstation_runway_projection`

depends on:
- symbolic kernels `nss`, `bond_cf_pv`, and `gauss_tail` compiled from `sel/stochastic.sel`, plus offline SQLite integer-cent records from `tools/oledger/oledger.py`

## invariants

- single-curve and dual-curve OIS-discounted `bootstrap_zero_curve` discount factors match `QuantLib` `PiecewiseLogLinearDiscount` within `< 1e-11` relative and `tests/reference_quant.py` within `< 1e-12`, and `fit_nss` recovers noise-free NSS yield curves to `< 0.5 bps` RMS
- symbolic cashflow discounting and parametric Gaussian Expected Shortfall satisfy exact Euler homogeneity (`sum_i w_i * dCVaR/dw_i == CVaR` within `< 1e-13`) and match `QuantLib` `BondFunctions` / `RiskStatistics` within `< 1e-11`:

```math
P_{\mathrm{cf}}(c, T, y) \;=\; c\,e^{-y T}, \qquad \mathrm{CVaR}_{\alpha}(\mu, \sigma, T) \;=\; -\mu T + \sigma\sqrt{T}\,\frac{\phi(z_{\alpha})}{1 - \alpha}, \qquad \phi(z) \;=\; \frac{d}{dz}\Phi(z)
```

```sel
bond_cf_pv(cf, T, y) = cf * exp(0.0 - y * T)
npdf(z) = '[z] ncdf(z)
gauss_var(mu, sigma, T, za) = 0.0 - mu * T + sigma * sqrt(T) * za
gauss_cvar(mu, sigma, T, za, tailp) = 0.0 - mu * T + sigma * sqrt(T) * npdf(za) / tailp
```

- historical `CVaR_alpha` satisfies subadditivity (`CVaR(X + Y) <= CVaR(X) + CVaR(Y)`), and `oLedger` internal CIBC Chequing-to-Visa transfers net to `0` cents while preserving exact integer-cent accounting and zero network imports
