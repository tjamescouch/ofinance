import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools" / "oledger"))
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oledger import LocalLedgerDB, parse_cibc_csv, parse_qfx, _to_cents, _norm_date


# Invented transactions: round amounts, dates in 2001, a card number of zeros. Never paste a real statement here.
SAMPLE_CHEQUING = """2001-01-15,"PAYROLL DIRECT DEPOSIT", ,1000.00
2001-01-16,"PRE-AUTHORIZED DEBIT ATCO",100.00,
2001-01-20,"INTERNET TRANSFER CIBC VISA PAYMENT",300.00,
2001-01-31,"PAYROLL DIRECT DEPOSIT", ,1000.00
2001-02-16,"PRE-AUTHORIZED DEBIT ATCO",100.00,
"""

SAMPLE_VISA = """2001-01-03,"GITHUB",20.00, ,"0000********0000"
2001-01-05,"CLOUDFLARE",10.00, ,"0000********0000"
2001-01-08,"POS PURCHASE - SAFEWAY 000",50.00, ,"0000********0000"
2001-01-20,"PAYMENT - THANK YOU", ,300.00,"0000********0000"
2001-02-03,"GITHUB",20.00, ,"0000********0000"
2001-02-05,"CLOUDFLARE",10.00, ,"0000********0000"
2001-02-10,"MOUSER 000",40.00, ,"0000********0000"
"""


class OLedgerTests(unittest.TestCase):
    def test_cibc_transfer_netting_dedup_subscriptions_and_ab_gst(self):
        with tempfile.TemporaryDirectory() as td:
            db = LocalLedgerDB(Path(td) / "vault.sqlite")
            r1 = db.ingest(parse_cibc_csv(SAMPLE_CHEQUING, "CIBC-Chequing"))
            r2 = db.ingest(parse_cibc_csv(SAMPLE_VISA, "CIBC-Visa"))
            # Re-importing the exact same CIBC CSV must insert 0 duplicates!
            r_dup = db.ingest(parse_cibc_csv(SAMPLE_VISA, "CIBC-Visa"))
            self.assertEqual(r1["inserted"], 5)
            self.assertEqual(r2["inserted"], 7)
            self.assertEqual(r_dup["inserted"], 0)
            self.assertEqual(r_dup["duplicates_skipped"], 7)

            rep = db.report()
            self.assertEqual(rep["total_income_cad"], 2000.00)
            # The $300.00 CIBC Visa payment from Chequing <-> Visa nets to 0.00 and is NOT counted as spending!
            self.assertEqual(rep["internal_transfers_ignored_net_cad"], 0.00)
            self.assertAlmostEqual(rep["total_real_spend_cad"], 100.00 * 2 + 20.00 * 2 + 10.00 * 2 + 50.00 + 40.00, places=2)
            # Thoughtscape deductible: GitHub (2x20) + Cloudflare (2x10) + Mouser (40) = 100
            self.assertAlmostEqual(rep["thoughtscape_deductible_cad"], 100.00, places=2)
            self.assertAlmostEqual(rep["est_alberta_5pct_gst_itc_cad"], 100 * 5 / 105, places=1)
            sub_names = [s["merchant"] for s in rep["recurring_subscriptions"]]
            self.assertIn("GITHUB", sub_names)
            self.assertIn("CLOUDFLARE", sub_names)
            db.close()

    def test_qfx_import(self):
        qfx = """<OFX><BANKMSGSRSV1><STMTTRNRS><STMTRS><BANKTRANLIST>
        <STMTTRN><TRNTYPE>DEBIT<DTPOSTED>20010103120000<TRNAMT>-40.00<FITID>1<NAME>PETRO-CANADA 000</STMTTRN>
        </BANKTRANLIST></STMTRS></STMTTRNRS></BANKMSGSRSV1></OFX>"""
        txs = parse_qfx(qfx)
        self.assertEqual(len(txs), 1)
        self.assertEqual(txs[0].date, "2001-01-03")
        self.assertEqual(txs[0].cents, -4000)
        self.assertEqual(txs[0].category, "Transport & Fuel")

    def test_cheap_meal_piggy_bank_deposit_and_automatic_uber_deduction(self):
        with tempfile.TemporaryDirectory() as td:
            db = LocalLedgerDB(Path(td) / "piggy.sqlite")
            # 1) Cook two cheap meals at home (+$25.00 CAD each = +$50.00 CAD)
            db.log_cheap_meal("Meal one", date="2001-03-01")
            s1 = db.log_cheap_meal("Meal two", meal_cost_cents=350, benchmark_delivery_cents=1850, date="2001-03-01")
            self.assertEqual(s1["home_meals_count"], 2)
            self.assertEqual(s1["balance_cad"], 40.00)  # $25.00 + $15.00

            # 2) Importing a CIBC Visa CSV with an Uber Eats & Uber Trip charge automatically deducts both!
            uber_csv = '''2001-03-01,"UBER *EATS HELP.UBER.COM",30.00, ,"0000********0000"
2001-03-01,"UBER *TRIP HELP.UBER.COM",15.00, ,"0000********0000"
'''
            db.ingest(parse_cibc_csv(uber_csv, "CIBC-Visa"))
            # Re-importing the same statement must NOT double-deduct!
            db.ingest(parse_cibc_csv(uber_csv, "CIBC-Visa"))

            pb = db.report()["piggy_bank"]
            self.assertEqual(pb["uber_orders_count"], 2)
            self.assertEqual(pb["total_uber_deducted_cad"], 45.00)
            self.assertEqual(pb["balance_cad"], -5.00)  # $40.00 - $45.00 = -$5.00
            db.close()

    def test_cents_dates_interest_charges_and_gst_use_decimal_money(self):
        self.assertEqual(_to_cents("1.005"), 101)
        self.assertEqual(_to_cents("19.99"), 1999)
        self.assertEqual(_to_cents("1.225"), 123)
        self.assertEqual(_norm_date("01/02/2001"), "2001-01-02")
        with self.assertRaises(ValueError):
            _norm_date("13/02/2001")
        with self.assertRaises(ValueError):
            _norm_date("2001-02-29")
        charge = parse_cibc_csv('2001-01-20,"INTEREST CHARGE",25.00,\n')[0]
        self.assertEqual(charge.cents, -2500)
        self.assertNotEqual(charge.category, "Income")
        with tempfile.TemporaryDirectory() as td:
            db = LocalLedgerDB(Path(td) / "gst.sqlite")
            db.ingest(parse_cibc_csv('2001-01-03,"GITHUB",21.00, ,"0000********0000"\n2001-01-05,"CLOUDFLARE",10.00, ,"0000********0000"\n', "CIBC-Visa"))
            # floor(|c| * 5 / 105 + 1/2) on each business outflow: 21.00 -> 1.00, 10.00 -> 0.48
            self.assertEqual(db.report()["est_alberta_5pct_gst_itc_cad"], 1.48)
            db.close()


if __name__ == "__main__":
    unittest.main()
