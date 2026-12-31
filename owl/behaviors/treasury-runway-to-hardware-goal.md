# treasury-runway-to-hardware-goal

end-to-end offline treasury workflow linking cibc integer-cent ledger statements and home-cook piggy-bank credits to yield-curve discounting, cashflow cvar stress, and 512 gb workstation acquisition planning.

## flow

1. user imports local CIBC Chequing and Visa CSV or `.QFX` exports and logs Home-Cook versus Uber Piggy Bank events into the owner-only `0600` SQLite ledger in `tools/oledger/oledger.py` with SHA-256 deduplication.
2. `LocalLedgerDB.monthly_cashflows` nets internal CIBC Chequing-to-Visa bill payments to `0` cents, aggregates monthly real spend and net savings in exact integer cents, flags recurring SaaS/AI subscriptions, and extracts 5% Alberta GST Input Tax Credits (`round(deductible_cents * 5 / 105)`).
3. [yield-curves-and-treasury-risk](../components/yield-curves-and-treasury-risk.md) bootstraps an OIS `ZeroCurve` or calibrates a Nelson-Siegel-Svensson `NSSCurve` to risk-free short-term deposit and swap quotes.
4. `LocalLedgerDB.workstation_runway_projection` invokes `ofinance.treasury_runway_plan` to compute deterministic operating runway in months, enforce the safety-reserve floor (`min_runway_months * avg_monthly_burn`), apply the Thoughtscape 5% Alberta GST ITC tax shield on the 512 GB workstation target, and compound deployable surplus plus Piggy Bank savings along the yield curve.
5. `historical_cvar` and `parametric_cvar` evaluate `95%` monthly Cashflow-at-Risk (`CVaR_95`) alongside present-value discounted goal cost so hardware capital expenditure never breaches minimum operating runway.

## failure modes

- duplicate CIBC statement re-imports or offsetting Chequing-to-Visa payoffs: idempotent transaction hashing skips duplicate rows and `Internal Transfer` classification prevents credit-card repayments from inflating monthly burn or double-deducting Piggy Bank balances.
- zero or negative monthly net savings without sufficient deployable surplus above the safety-reserve floor: `treasury_runway_plan` returns `None` for months-to-goal rather than extrapolating a bogus negative horizon.
- accidental outbound network dependency in personal ledger tooling: automated AST inspection enforces zero network module imports (`socket`, `urllib`, `http`, `requests`) inside `tools/oledger/oledger.py`.
