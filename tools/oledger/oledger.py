#!/usr/bin/env python3
"""oLedger — 100% Offline, Local-First CIBC CSV & QFX Expense, Burn & Subscription Tracker.

Security invariants:
- Zero network imports (`socket`, `urllib`, `http.client` never used for outbound traffic).
- Owner-only `0700` directory and `0600` SQLite database permissions.
- Parses CIBC's headerless 4-column (Chequing/Savings) & 5-column (Visa/Mastercard) CSVs
  plus standard Quicken `.QFX` / `.OFX` downloads with SHA-256 idempotent deduplication.
- Automatically nets internal CIBC Chequing <-> Credit Card bill payments so credit card
  payoffs are never double-counted as expenses.
- Flags recurring monthly subscriptions and separates Personal vs. Softscape Business
  deductible expenses (including 5% Alberta GST Input Tax Credit estimates).
"""
from __future__ import annotations

import collections
import csv
import dataclasses
import hashlib
import io
import os
import pathlib
import re
import sqlite3
from typing import Iterable


CATEGORY_RULES: list[tuple[str, str, bool]] = [
    # (regex, category, is_business_deductible)
    (r"CIBC\s*(?:VISA|MASTERCARD)|PAYMENT\s*-\s*THANK\s*YOU|INTERNET\s*TRANSFER|ACCT\s*XFER", "Internal Transfer", False),
    (r"GOOGLE\s*\*(?:AI|ONE|CLOUD)|ANTIGRAVITY|ANTHROPIC|CLAUDE\.AI|OPENAI|GITHUB|NAMECHEAP|CLOUDFLARE", "AI & Dev Tools", True),
    (r"MEMORY\s*EXPRESS|APPLE\s*STORE|ANKER|DIGI-KEY|MOUSER|AMAZON\.CA\*TECH", "Hardware & Office", True),
    (r"ENMAX|DIRECT\s*ENERGY|ATCO|CITY\s*OF\s*CALGARY", "Utilities", False),
    (r"ROGERS|SHAW|TELUS|BELL|FREEDOM\s*MOBILE", "Internet & Mobile", True),
    (r"SUPERSTORE|SAFEWAY|SOBEYS|CALGARY\s*CO-OP|COSTCO|SAVE\s*ON\s*FOODS|WAL-MART", "Groceries", False),
    (r"TIM\s*HORTONS|STARBUCKS|SKIPTHEDISHES|DOORDASH|UBER\s*EATS|RESTAURANT|CAFE|PUB", "Dining & Coffee", False),
    (r"PETRO-?CAN|ESSO|SHELL|CHEVRON|CALGARY\s*TRANSIT|UBER\s*\*TRIP|PARKPLUS", "Transport & Fuel", False),
    (r"PLAYSTATION|SONY|STEAM\s*GAMES|NINTENDO|NETFLIX|SPOTIFY", "Entertainment", False),
    (r"PAYROLL|DIRECT\s*DEPOSIT|CANADA\s*RIT|INTEREST", "Income", False),
]

MERCHANT_CLEAN_RE = re.compile(
    r"^(?:POS\s+PURCHASE\s*-?\s*|VISA\s+DEBIT\s*-?\s*|PRE-?AUTHORIZED\s+DEBIT\s*-?\s*|E-?TRANSFER\s*\d*\s*|"
    r"INTERNET\s+BILL\s+PAY\s*\d*\s*)",
    re.I,
)
STORE_NUM_RE = re.compile(r"\s+#\d+.*$|\s+\d{4,}.*$|\s+CALGARY\s+AB.*$", re.I)


@dataclasses.dataclass(frozen=True)
class Transaction:
    tx_id: str
    date: str          # YYYY-MM-DD
    raw_desc: str
    merchant: str
    cents: int         # Negative = outflow/expense, Positive = inflow/refund/income
    account: str
    category: str
    business_deductible: bool


def normalize_merchant(raw: str) -> str:
    s = " ".join((raw or "").strip().split())
    s = MERCHANT_CLEAN_RE.sub("", s)
    s = STORE_NUM_RE.sub("", s)
    return s.strip(" -*/") or "Unknown"


def classify(raw_desc: str, cents: int) -> tuple[str, bool]:
    for pat, cat, biz in CATEGORY_RULES:
        if re.search(pat, raw_desc, re.I):
            return cat, biz
    if cents > 0:
        return "Income / Refund", False
    return "Uncategorized", False


def _norm_date(d: str) -> str:
    s = d.strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return s
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", s)
    if m:
        mm, dd, yy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return f"{yy:04d}-{mm:02d}-{dd:02d}"
    m2 = re.match(r"^(\d{4})(\d{2})(\d{2})", s)
    if m2:
        return f"{m2.group(1)}-{m2.group(2)}-{m2.group(3)}"
    raise ValueError(f"Unrecognized date format: {d!r}")


def _to_cents(val: str) -> int:
    s = (val or "").strip().replace("$", "").replace(",", "")
    if not s:
        return 0
    return int(round(float(s) * 100))


def parse_cibc_csv(csv_text: str, account: str = "CIBC") -> list[Transaction]:
    """Parse CIBC headerless 4-col (Chequing) or 5-col (Credit Card) CSV export."""
    out: list[Transaction] = []
    occ_counter: dict[str, int] = collections.Counter()
    reader = csv.reader(io.StringIO(csv_text))
    for row in reader:
        if not row or len(row) < 3:
            continue
        first = row[0].strip()
        if not first or first.lower() in ("date", "transaction date"):
            continue
        dt = _norm_date(first)
        desc = row[1].strip()
        debit_c = _to_cents(row[2]) if len(row) >= 3 else 0
        credit_c = _to_cents(row[3]) if len(row) >= 4 else 0
        # CIBC puts withdrawals/charges in col 3 (debit) and deposits/payments in col 4 (credit)
        cents = credit_c - debit_c
        base_key = f"{account}|{dt}|{desc}|{cents}"
        occ_counter[base_key] += 1
        tx_id = hashlib.sha256(f"{base_key}#{occ_counter[base_key]}".encode("utf-8")).hexdigest()[:20]
        merch = normalize_merchant(desc)
        cat, biz = classify(desc, cents)
        out.append(
            Transaction(
                tx_id=tx_id,
                date=dt,
                raw_desc=desc,
                merchant=merch,
                cents=cents,
                account=account,
                category=cat,
                business_deductible=biz,
            )
        )
    return out


def parse_qfx(qfx_text: str, account: str = "CIBC-QFX") -> list[Transaction]:
    """Parse standard Quicken .QFX / .OFX `<STMTTRN>` blocks exported by CIBC."""
    out: list[Transaction] = []
    blocks = re.findall(r"<STMTTRN>(.*?)</STMTTRN>", qfx_text, re.S | re.I)
    for blk in blocks:
        dt_m = re.search(r"<DTPOSTED>([^\r\n<]+)", blk, re.I)
        amt_m = re.search(r"<TRNAMT>([^\r\n<]+)", blk, re.I)
        fit_m = re.search(r"<FITID>([^\r\n<]+)", blk, re.I)
        name_m = re.search(r"<NAME>([^\r\n<]+)", blk, re.I)
        memo_m = re.search(r"<MEMO>([^\r\n<]+)", blk, re.I)
        if not (dt_m and amt_m):
            continue
        dt = _norm_date(dt_m.group(1))
        cents = _to_cents(amt_m.group(1))
        desc = " ".join(p.strip() for p in [name_m.group(1) if name_m else "", memo_m.group(1) if memo_m else ""] if p.strip())
        fit = fit_m.group(1).strip() if fit_m else f"{dt}|{desc}|{cents}"
        tx_id = hashlib.sha256(f"{account}|{fit}".encode("utf-8")).hexdigest()[:20]
        cat, biz = classify(desc, cents)
        out.append(
            Transaction(
                tx_id=tx_id,
                date=dt,
                raw_desc=desc,
                merchant=normalize_merchant(desc),
                cents=cents,
                account=account,
                category=cat,
                business_deductible=biz,
            )
        )
    return out


class LocalLedgerDB:
    """Owner-only `0600` SQLite ledger with deduplication, transfer netting & subscription detection."""

    def __init__(self, db_path: str | pathlib.Path) -> None:
        self.db_path = pathlib.Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.db_path.parent, 0o700)
        except OSError:
            pass
        self._conn = sqlite3.connect(str(self.db_path))
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                tx_id TEXT PRIMARY KEY,
                date TEXT NOT NULL,
                raw_desc TEXT NOT NULL,
                merchant TEXT NOT NULL,
                cents INTEGER NOT NULL,
                account TEXT NOT NULL,
                category TEXT NOT NULL,
                business_deductible INTEGER NOT NULL
            )
            """
        )
        self._conn.commit()

    def ingest(self, txs: Iterable[Transaction]) -> dict[str, int]:
        inserted = 0
        skipped = 0
        with self._conn:
            for t in txs:
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO transactions
                    (tx_id, date, raw_desc, merchant, cents, account, category, business_deductible)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (t.tx_id, t.date, t.raw_desc, t.merchant, t.cents, t.account, t.category, int(t.business_deductible)),
                )
                if cur.rowcount > 0:
                    inserted += 1
                else:
                    skipped += 1
        return {"inserted": inserted, "duplicates_skipped": skipped}

    def report(self) -> dict[str, object]:
        rows = self._conn.execute(
            "SELECT date, merchant, cents, account, category, business_deductible FROM transactions ORDER BY date ASC"
        ).fetchall()

        income_cents = 0
        spend_cents = 0
        transfer_net_cents = 0
        biz_spend_cents = 0
        by_cat: dict[str, int] = collections.Counter()
        merch_charges: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)

        for dt, merch, cents, acct, cat, biz in rows:
            if cat == "Internal Transfer":
                transfer_net_cents += cents
                continue
            if cents > 0:
                income_cents += cents
            else:
                outflow = -cents
                spend_cents += outflow
                by_cat[cat] += outflow
                if biz:
                    biz_spend_cents += outflow
                merch_charges[merch].append((dt[:7], outflow))

        # Recurring subscription detector: same merchant across >=2 distinct months (or >=2 identical charges)
        recurring = []
        for merch, hits in merch_charges.items():
            months = {m for m, _ in hits}
            amts = [a for _, a in hits]
            if len(months) >= 2 or (len(hits) >= 2 and len(set(amts)) == 1):
                avg_c = int(round(sum(amts) / len(amts)))
                recurring.append({"merchant": merch, "monthly_est_cad": round(avg_c / 100.0, 2), "occurrences": len(hits)})
        recurring.sort(key=lambda r: -r["monthly_est_cad"])

        # 5% Alberta GST Input Tax Credit embedded in GST-taxable business expenses: amount * (5 / 105)
        est_ab_gst_itc_cents = int(round(biz_spend_cents * (5.0 / 105.0)))

        return {
            "total_income_cad": round(income_cents / 100.0, 2),
            "total_real_spend_cad": round(spend_cents / 100.0, 2),
            "net_savings_cad": round((income_cents - spend_cents) / 100.0, 2),
            "internal_transfers_ignored_net_cad": round(transfer_net_cents / 100.0, 2),
            "softscape_deductible_cad": round(biz_spend_cents / 100.0, 2),
            "est_alberta_5pct_gst_itc_cad": round(est_ab_gst_itc_cents / 100.0, 2),
            "spend_by_category_cad": {k: round(v / 100.0, 2) for k, v in by_cat.most_common()},
            "recurring_subscriptions": recurring,
        }

    def close(self) -> None:
        self._conn.close()
