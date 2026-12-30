"""Independent counts, counterexamples, and strict-input checks for baserate."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from fractions import Fraction as F

import baserate as b


HEADER = ",".join(b.WINDOW_COLUMNS) + "\n"


class SourceTests(unittest.TestCase):
    def test_opposite_direction_on_identical_eligible_windows(self):
        d = b.paper_audit(horizon=2)
        opposite = (F(24, 66) + F(35, 69) + F(57, 72)) / 3
        observed = (F(41, 66) + F(31, 69) + F(27, 72)) / 3
        self.assertAlmostEqual(d["always_down_accuracy"], float(opposite))
        self.assertAlmostEqual(d["excess_vs_down"], float(observed - opposite))
        self.assertLess(d["excess_vs_down"], 0)
        self.assertGreater(d["excess_accuracy"], 0)

    def test_primary_counts_and_period_counterexample(self):
        full = b.paper_audit(horizon=2)
        self.assertAlmostEqual(full["excess_accuracy"], float((F(-1, 66) + F(-3, 69) + F(12, 72)) / 3))
        self.assertEqual(full["n_windows"], 207)
        early = b.paper_audit(horizon=2, omit=[2])
        self.assertAlmostEqual(early["excess_accuracy"], float((F(-1, 66) + F(-3, 69)) / 2))
        self.assertLess(early["excess_accuracy"], 0)

    def test_exact_window_cancellation(self):
        self.assertEqual(b.paper_audit(horizon=32, weighting="window")["excess_accuracy"], 0)
        self.assertGreater(b.paper_audit(horizon=32)["excess_accuracy"], 0)

    def test_long_horizon_all_folds_negative(self):
        for universe in ("nasdaq", "sp500"):
            report = b.paper_audit(universe)
            self.assertTrue(all(r["excess_accuracy"] < 0 for r in report["fold_rows"]))

    def test_denominator_is_not_trades(self):
        report = b.paper_audit(horizon=8)
        self.assertEqual(report["n_windows"], 206)
        self.assertEqual(report["n_trades"], 207)
        self.assertEqual(report["fold_rows"][-1]["n_windows"], 71)

    def test_all_author_selections_valid(self):
        for universe, method in (("nasdaq", "pooled"), ("sp500", "pooled"), ("sp500", "per_sector")):
            for horizon in (2, 4, 8, 16, 32, 64, 128):
                for weighting in ("fold", "window"):
                    self.assertEqual(len(b.paper_audit(universe, method, horizon, weighting)["fold_rows"]), 3)

    def test_fixture_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "edited.csv"
            path.write_text(b.FIXTURE.read_text().replace("0.6212121212121212", "0.6000000000000000"), encoding="utf-8")
            # Alter a guaranteed field even if the rate spelling changes upstream.
            path.write_text(path.read_text() + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "identity"):
                b.paper_audit(path=path)

    def test_invalid_source_selection(self):
        for kwargs in ({"omit": [2, 2]}, {"omit": [0, 1, 2]}, {"method": "per_sector"}):
            with self.assertRaises(ValueError):
                b.paper_audit(**kwargs)
        with self.assertRaises(ValueError):
            b.hit_count("0.333", 3)


class PairedTests(unittest.TestCase):
    def test_excluding_abstentions_changes_both_denominators(self):
        rows = b.read_windows(HEADER + "A,2020-01-01,2020-01-02,1,0\nA,2020-01-02,2020-01-03,-1,-1\n")
        keep = b.summarize(rows)
        calls = b.summarize(rows, abstention="exclude")
        self.assertEqual((keep['model_accuracy'], keep['always_up_accuracy'], keep['excess_accuracy']), (.5, .5, 0))
        self.assertEqual((calls['n_scored'], calls['model_accuracy'], calls['always_up_accuracy']), (1, 1, 0))
        self.assertEqual((calls['call_rate_nonflat'], calls['coverage'], calls['prediction_abstentions']), (.5,.5,1))
        self.assertEqual(calls['excess_vs_down'], 0)
        with self.assertRaises(ValueError):
            b.summarize(rows[:1], abstention="exclude")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            b.main(["--abstention", "exclude"])

    def test_controls(self):
        for scenario, accuracy, excess in (("drift", .8, 0), ("balanced", .5, 0), ("skill", .95, .15)):
            result = b.summarize(b.synthetic(scenario))
            self.assertEqual(result["model_accuracy"], accuracy)
            self.assertEqual(result["excess_accuracy"], excess)
            self.assertEqual(result["wins"] - result["losses"], round(excess * 20))
        self.assertEqual(b.summarize(b.synthetic("drift"))["balanced_accuracy"], .5)

    def test_missing_flat_abstain_shared_denominator(self):
        rows = b.read_windows(HEADER + "A,2020-01-01,2020-01-02,1,0\nA,2020-01-02,2020-01-03,-1,-1\nA,2020-01-03,2020-01-04,0,1\nA,2020-01-04,2020-01-05,1,\n")
        with self.assertRaises(ValueError):
            b.summarize(rows)
        r = b.summarize(rows, missing="drop")
        self.assertEqual((r["n_scored"], r["missing_pairs"], r["flat_targets_excluded"], r["prediction_abstentions"]), (2, 1, 1, 1))
        self.assertEqual((r["wins"], r["losses"], r["ties"]), (1, 1, 0))
        self.assertEqual(r["coverage"], .5)

    def test_overlap_and_touching(self):
        rows = b.read_windows(HEADER + "A,2020-01-01,2020-01-04,1,1\nA,2020-01-02,2020-01-03,-1,1\nA,2020-01-04,2020-01-05,1,1\n")
        with self.assertRaises(ValueError):
            b.summarize(rows)
        self.assertEqual(b.summarize(rows, overlap="report")["overlap_pairs"], 1)

    def test_single_class_no_balanced_accuracy(self):
        r = b.summarize(b.read_windows(HEADER + "A,2020-01-01,2020-01-02,1,1\n"))
        self.assertIsNone(r["balanced_accuracy"])

    def test_reject_malformed(self):
        valid = "A,2020-01-01,2020-01-02,1,1\n"
        bad = [valid + valid, valid.replace(",1,1", ",NaN,1"), valid.replace(",1,1", ",2,1"),
               valid.replace("2020-01-02", "2020-01-01"), valid.replace("2020-01-01", "2020-02-30"),
               valid.replace(",1,1", ",1,1,extra"), valid.replace(",1,1", ",1, 1")]
        for rows in bad:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                b.read_windows(HEADER + rows)
        with self.assertRaises(ValueError):
            b.read_windows(HEADER)
        with self.assertRaises(ValueError):
            b.summarize(b.read_windows(HEADER + valid.replace(",1,1", ",0,1")))

    def test_cli_json_and_custom_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "private.csv"
            path.write_text(HEADER + "A,2020-01-01,2020-01-02,-1,-1\n", encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                b.main(["--csv", str(path), "--json"])
            result = json.loads(output.getvalue())
            self.assertEqual(result["evidence_kind"], "custom_windows")
            self.assertIsNone(result["paper_audit"])
            self.assertNotIn(str(path), output.getvalue())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            b.main(["--scenario", "drift", "--omit-fold", "2"])
        self.assertEqual(cm.exception.code, 2)

    def test_unclosed_final_quote_rejected(self):
        # csv.reader without strict=True accepts this damaged final number.
        text = HEADER + 'A,2020-01-01,2020-01-02,1,"1'
        with self.assertRaises(csv.Error):
            b.read_windows(text)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.csv"
            path.write_text(text, encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                b.main(["--csv", str(path), "--json"])
            self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
