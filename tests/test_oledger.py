import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools" / "oledger"))
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oledger import LocalLedgerDB, parse_cibc_csv, parse_qfx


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
            # Softscape deductible: GitHub (2x20) + Cloudflare (2x10) + Mouser (40) = 100
            self.assertAlmostEqual(rep["softscape_deductible_cad"], 100.00, places=2)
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


if __name__ == "__main__":
    unittest.main()
