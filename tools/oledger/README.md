# oLedger — 100% Offline Local-First CIBC Expense, Subscription, Alberta GST & Treasury Runway Tracker

Zero cloud dependencies, zero Plaid/screen-scraping tokens, and exact integer-cent accounting for Canadian CIBC Chequing and Visa CSV/QFX exports, integrated with `ofinance` yield-curve discounting and Expected Shortfall (`CVaR_alpha`) for Thoughtscape hardware-goal and emergency-runway planning.

## Mathematical Invariants (TeX + SEL)

```math
\Delta \mathrm{NetWorth} \;=\; \sum_{t \notin \mathcal{T}_{\mathrm{internal}}} c_t, \qquad \mathrm{ITC}_{\mathrm{AB}}(c_t) \;=\; \left\lfloor \frac{|c_t| \cdot 5}{105} + \frac{1}{2} \right\rfloor
```

```sel
match_transfers = @ sum_{(i,j)} |dt(i,j)| * ?P[i,j]   where c[i] + c[j] == 0, ?P[i,j] in {0,1}
```

```math
\mathrm{PV}_{\mathrm{goal}}(G_{\mathrm{net}}, T, y) \;=\; G_{\mathrm{net}}\,e^{-y T}, \qquad \mathrm{CVaR}_{\alpha}(\mu_s, \sigma_s) \;=\; -\mu_s + \sigma_s\,\frac{\phi(z_{\alpha})}{1 - \alpha}
```

```sel
bond_cf_pv(cf, T, y) = cf * exp(0.0 - y * T)
gauss_cvar(mu, sigma, T, za, tailp) = 0.0 - mu * T + sigma * sqrt(T) * ('[za] ncdf(za)) / tailp
```

- **Exact integer cents (`int`):** Eliminates IEEE-754 floating-point drift across multi-year ledgers.
- **Internal CIBC transfer netting:** Pairs offsetting Chequing <-> Visa / Savings transfers so credit-card payoffs are never double-counted.
- **5% Alberta GST Input Tax Credit (ITC) estimator:** Flags eligible Thoughtscape Inc. software, 512 GB workstation hardware, and cloud receipts (`5 / 105` tax-included extraction).
- **Home-Cook vs. Uber Piggy Bank & Runway Planner:** Credits home-cooked meals, automatically deducts delivery/Uber charges on statement ingest, and projects yield-compounded months-to-goal with `ofinance` `CVaR_95` cashflow stress.
