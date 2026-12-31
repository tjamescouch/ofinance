# oLedger — 100% Offline Local-First CIBC Expense, Subscription & Alberta GST Tracker

Zero cloud dependencies, zero Plaid/screen-scraping tokens, and exact integer-cent accounting for Canadian CIBC Chequing and Visa CSV/QFX exports.

## Mathematical Invariant (TeX + SEL)

```math
\Delta \mathrm{NetWorth} \;=\; \sum_{t \notin \mathcal{T}_{\mathrm{internal}}} c_t, \qquad \mathrm{ITC}_{\mathrm{AB}}(c_t) \;=\; \left\lfloor \frac{|c_t| \cdot 5}{105} + \frac{1}{2} \right\rfloor
```

```sel
match_transfers = @ sum_{(i,j)} |dt(i,j)| * ?P[i,j]   where c[i] + c[j] == 0, ?P[i,j] in {0,1}
```

- **Exact integer cents (`int`):** Eliminates IEEE-754 floating-point drift across multi-year ledgers.
- **Internal CIBC transfer netting:** Descriptions that match a CIBC card payment or account transfer are classified as internal and left out of income and spending, so a Visa payoff is not counted twice.
- **5% Alberta GST Input Tax Credit (ITC) estimator:** Flags eligible Thoughtscape Inc. software, hardware, and cloud receipts (`5 / 105` tax-included extraction).
- **Recurring AI & SaaS subscription detector:** Highlights monthly burn across Google AI Ultra, Anthropic, GitHub, domains, and utilities.
