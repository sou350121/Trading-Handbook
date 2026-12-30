"""Independent ledger arithmetic, counterexamples, causality, and input tests."""
import contextlib
import csv
from dataclasses import replace
from datetime import date
from decimal import Decimal
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trust


def fixture():
    return trust.read_rows(trust.SAMPLE.read_text(encoding="utf8"))


def tiny():
    # Both sleeves fall by half. The ratio floor holds while absolute wealth halves.
    return [trust.Observation(date(2020, 1, 1), 1, .2, 1),
            trust.Observation(date(2020, 1, 2), .5, .1, .5)]


class LedgerArithmetic(unittest.TestCase):
    def test_fixture_identity_and_hash(self):
        text = trust.SAMPLE.read_text(encoding="utf8")
        self.assertEqual(trust.canonical_hash(text), trust.FIXTURE_SHA256)
        self.assertEqual(trust.canonical_hash(text.replace("\n", "\r\n")), trust.FIXTURE_SHA256)
        rows = fixture()
        self.assertEqual(len(rows), 2166)
        self.assertEqual(str(rows[0].date), "2017-02-07")
        self.assertEqual(str(rows[-1].date), "2025-09-18")

    def test_decimal_reference_relative_gap_and_drawdown(self):
        records = list(csv.DictReader(io.StringIO(trust.SAMPLE.read_text(encoding="utf8"))))
        ratios = [Decimal(r["protected_wealth"]) / Decimal(r["safe_wealth"]) for r in records]
        wealth = [Decimal(1)] + [Decimal(r["protected_wealth"]) for r in records]
        peak, worst_dd = Decimal(1), Decimal(0)
        for value in wealth:
            peak = max(peak, value)
            worst_dd = max(worst_dd, 1 - value / peak)
        m = trust.replay(fixture())["metrics"]
        self.assertAlmostEqual(m["worst_relative_shortfall_bps"], float((1-min(ratios))*10000), places=9)
        self.assertAlmostEqual(m["max_drawdown_pct"], float(worst_dd*100), places=10)
        self.assertEqual(m["drawdown_peak_date"], "2020-02-11")
        self.assertEqual(m["drawdown_trough_date"], "2020-03-20")
        self.assertEqual(m["worst_relative_date"], "2025-09-09")
        self.assertAlmostEqual(m["max_drawdown_pct"], 37.25957416137462)
        self.assertAlmostEqual(m["terminal_relative_gain_bps"], -15.936682039274785)

    def test_released_summary_matches_independent_daily_recalculation(self):
        m = trust.replay(fixture())["metrics"]
        reference = trust.paper_ablation()["rows"][0]
        for key in ("terminal_relative_gain_bps", "worst_relative_shortfall_bps"):
            self.assertAlmostEqual(m[key], reference[key], places=9)
        self.assertGreater(trust.paper_ablation()["full_minus_no_gate_shortfall_bps"], 5)

    def test_rho_endpoints_and_exact_scaling(self):
        rows = fixture()
        original = trust.replay(rows)["metrics"]
        unprotected = trust.replay(rows, rho=0)["metrics"]
        safe = trust.replay(rows, rho=1)["metrics"]
        self.assertAlmostEqual(unprotected["worst_relative_shortfall_bps"],
                               5*original["worst_relative_shortfall_bps"], places=8)
        self.assertEqual(safe["worst_relative_shortfall_bps"], 0)
        self.assertEqual(safe["terminal_relative_gain_bps"], 0)
        self.assertAlmostEqual(safe["max_drawdown_pct"], original["safe_max_drawdown_pct"])

    def test_relative_floor_is_not_absolute_protection(self):
        m = trust.replay(tiny())["metrics"]
        self.assertEqual(m["floor_violations"], 0)
        self.assertEqual(m["worst_relative_shortfall_bps"], 0)
        self.assertEqual(m["max_drawdown_pct"], 50)
        self.assertEqual(m["minimum_wealth"], .5)

    def test_common_shock_preserves_relative_ratios(self):
        base = trust.replay(tiny(), series=True)
        stressed = trust.replay(tiny(), safe_shock=.4, shock_row=1, series=True)
        self.assertEqual(stressed["experiment"], "synthetic_common_shock_on_fixed_path")
        self.assertAlmostEqual(stressed["metrics"]["max_drawdown_pct"], 70)
        for a,b in zip(base["series"], stressed["series"]):
            self.assertAlmostEqual(a["relative_gain_bps"], b["relative_gain_bps"], places=9)
        self.assertAlmostEqual(stressed["series"][1]["protected_wealth"], .3)

    def test_future_changes_do_not_change_past_replay(self):
        rows = fixture()
        old = trust.replay(rows, series=True)["series"]
        changed = rows[:500] + [replace(r, safe=r.safe*.7, satellite=r.satellite*.7,
                                        protected=r.protected*.7) for r in rows[500:]]
        new = trust.replay(changed, series=True)["series"]
        self.assertEqual(old[:500], new[:500])


class InputContracts(unittest.TestCase):
    def test_reject_bad_csv(self):
        valid = "date,safe_wealth,satellite_wealth,protected_wealth\n2020-01-01,1,.2,1\n2020-01-02,.5,.1,.5\n"
        bad = [valid.replace("date,", "time,", 1), valid.replace("2020-01-02", "2020-01-01"),
               valid.replace("2020-01-02", "2019-12-31"), valid.replace("2020-01-02", "20200102"),
               valid.replace("1,.2,1", "nan,.2,1"), valid.replace("1,.2,1", "1,inf,1"),
               valid.replace("1,.2,1", "1,-.2,1"), valid.replace("1,.2,1", "0,.2,1"),
               valid.replace("1,.2,1", "1,.2,2"), valid.replace("1,.2,1", "1,,1"),
               valid.replace("1,.2,1", "1,.2,1,8"), "\n".join(valid.splitlines()[:2]),
               "date,safe_wealth,satellite_wealth,protected_wealth\n"]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                trust.read_rows(text)

    def test_reject_invalid_settings(self):
        bad = [{"rho": v} for v in (-.1, 1.01, float("nan"), float("inf"))]
        bad += [{"safe_shock": v} for v in (-1, 1, float("nan"))]
        bad += [{"recorded_rho": 1}, {"shock_row": -1}, {"shock_row": True},
                {"safe_shock": .4, "shock_row": 2}]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                trust.replay(tiny(), **kwargs)

    def test_custom_data_never_inherits_paper_label(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = trust.main(["--data", str(trust.SAMPLE), "--json"])
        self.assertEqual(status, 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["evidence"], "custom_unverified_daily_ledger")
        self.assertIsNone(result["source"])

    def test_cli_errors_are_nonzero_without_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory)/"missing.csv")
            for args in (["--data", missing], ["--rho", "nan"], ["--recorded-rho", ".7"]):
                error = io.StringIO()
                with contextlib.redirect_stderr(error):
                    self.assertEqual(trust.main(args), 2)
                self.assertIn("error:", error.getvalue())
                self.assertNotIn("Traceback", error.getvalue())

    def test_unclosed_csv_quote_is_rejected_without_traceback(self):
        broken = 'date,safe_wealth,satellite_wealth,protected_wealth\n2020-01-01,1,.2,1\n2020-01-02,1,.2,"1\n'
        with self.assertRaises(csv.Error):
            trust.read_rows(broken)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.csv"
            path.write_text(broken, encoding="utf8")
            error = io.StringIO()
            with contextlib.redirect_stderr(error):
                self.assertEqual(trust.main(["--data", str(path)]), 2)
            self.assertIn("error:", error.getvalue())
            self.assertNotIn("Traceback", error.getvalue())

    def test_modified_default_fixture_fails_closed(self):
        original = trust.FIXTURE_SHA256
        try:
            trust.FIXTURE_SHA256 = "0"*64
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(trust.main([]), 2)
        finally:
            trust.FIXTURE_SHA256 = original


if __name__ == "__main__":
    unittest.main()
