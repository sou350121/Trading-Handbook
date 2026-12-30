"""Independent arithmetic, counterexample, and input-boundary checks."""
import contextlib
import csv
from dataclasses import replace
from datetime import date, timedelta
from fractions import Fraction
import io
import json
import math
from pathlib import Path
import sys
import unittest

# Works with direct invocation and unittest discovery from the handbook root.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import risk


def fixture():
    with risk.SAMPLE.open(encoding="utf-8", newline="") as source:
        return risk.read_rows(source)


def history(n, matching, old_score=1.0):
    return [risk.Observation(date(2000, 1, 1) + timedelta(days=i), "calibration",
                             "stress" if i < matching else "calm",
                             old_score * 0.01, 0, 0.01, 1, 0.01)
            for i in range(n)]


def csv_text(records):
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(risk.COLUMNS)
    writer.writerows(records)
    return output.getvalue()


def minimal_records():
    return [["2020-01-01", "calibration", "calm", "-.02", "0", ".02", "1", ".01"],
            ["2020-01-02", "evaluation", "calm", "-.02", "0", ".02", "1", ".01"]]


class PublishedArithmetic(unittest.TestCase):
    def test_table_10_counts_and_exact_tail(self):
        result = risk.paper_recalculation()
        self.assertEqual(result["raw_breach_rate"], float(Fraction(51, 1256)))
        self.assertEqual(risk.exact_mcnemar(0, 51), Fraction(1, 2**50))
        self.assertEqual(result["exact_mcnemar_p"], 2**-50)
        self.assertLess(result["exact_mcnemar_p"], 1e-15)

    def test_mcnemar_non_extreme_and_no_discordance(self):
        # The two tails contain 2 * (C(8,0) + C(8,1)) outcomes out of 256.
        self.assertEqual(risk.exact_mcnemar(1, 7), Fraction(18, 256))
        self.assertEqual(risk.exact_mcnemar(7, 1), Fraction(18, 256))
        self.assertEqual(risk.exact_mcnemar(4, 4), 1)
        self.assertEqual(risk.exact_mcnemar(0, 0), 1)
        for args in [(-1, 0), (0.5, 1), (True, 1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                risk.exact_mcnemar(*args)


class ConformalBoundaries(unittest.TestCase):
    def test_order_statistic_and_equality(self):
        radius, rank = risk.conformal_radius(list(range(1, 100)), .1)
        self.assertEqual((radius, rank), (90, 90))
        self.assertFalse(risk.exceeds(90, radius))
        self.assertTrue(risk.exceeds(91, radius))

    def test_n_plus_one_is_not_clipped(self):
        with self.assertRaisesRegex(ValueError, "no finite conformal radius"):
            risk.conformal_radius([1, 2, 3], .1)
        self.assertEqual(risk.conformal_radius([1, 2, 3], .25), (3, 3))

    def test_zero_score_radius_floor(self):
        self.assertEqual(risk.conformal_radius([0] * 60, .1), (.005, 55))

    def test_exact_bucket_and_fallback_boundaries(self):
        self.assertEqual(risk.select_radius(history(60, 60), "stress", .1)[3], "bucket")
        self.assertEqual(risk.select_radius(history(126, 59), "stress", .1)[3], "pooled_fallback")
        with self.assertRaisesRegex(ValueError, "126"):
            risk.select_radius(history(125, 59), "stress", .1)
        self.assertEqual(risk.select_radius(history(126, 60), "stress", .1, True)[3], "pooled_control")

    def test_only_final_504_calibration_rows(self):
        rows = history(600, 600)
        for i in range(96):
            rows[i] = replace(rows[i], realized=.99)
        radius, _, n, mode = risk.select_radius(rows, "stress", .1)
        self.assertEqual((radius, n, mode), (1, 504, "bucket"))

    def test_rank_enumeration_marginal_is_not_subgroup(self):
        result = risk.rank_check()
        self.assertEqual(result["marginal_coverage"], .9)
        self.assertEqual(result["largest_ten_coverage"], 0)

    def test_invalid_quantile_inputs(self):
        for alpha in [0, 1, -.1, math.nan, math.inf]:
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                risk.conformal_radius([1] * 100, alpha)
        for scores in [[], [-1], [math.nan], [math.inf]]:
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                risk.conformal_radius(scores, .5)


class ScalarGate(unittest.TestCase):
    def test_no_absolute_slack_at_zero_or_tiny_positive_budgets(self):
        self.assertEqual(risk.scalar_gate(1, 0, 1e-13, 1, 0), (0, 1e-13, 0))
        self.assertTrue(risk.exceeds(1e-19, 0))
        self.assertFalse(risk.exceeds(0, 0))
        self.assertTrue(risk.exceeds(2e-18, 1e-18))
        self.assertAlmostEqual(risk.scalar_gate(1, 0, 2e-18, 1, 1e-18)[0], .5)

    def test_projection_arithmetic_and_inside_set_bound(self):
        # U=[-.05,.03], budget .02. Endpoint loss is .05*w, so w<=.4.
        weight, before, after = risk.scalar_gate(.8, -.01, .02, 2, .02)
        self.assertAlmostEqual(weight, .4)
        self.assertAlmostEqual(before, .04)
        self.assertAlmostEqual(after, .02)
        for realized in [-.05, -.03, 0, .03]:
            self.assertLessEqual(-weight * realized, .02 + 1e-14)
        self.assertGreater(-weight * -.10, .02)

    def test_zero_budget_all_cash_and_feasible_pass_through(self):
        self.assertEqual(risk.scalar_gate(1, 0, .02, 1, 0), (0, .02, 0))
        self.assertEqual(risk.scalar_gate(.25, 0, .02, 1, .01), (.25, .005, .005))
        self.assertEqual(risk.scalar_gate(0, 0, .02, 1, .01), (0, 0, 0))
        self.assertEqual(risk.scalar_gate(1, .05, .02, 1, 0)[0], 1)

    def test_invalid_gate_values(self):
        for args in [(2, 0, .02, 1, .01), (1, 0, 0, 1, .01),
                     (1, 0, .02, -1, .01), (1, 0, .02, 1, -.01),
                     (1, math.nan, .02, 1, .01)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                risk.scalar_gate(*args)


class SyntheticCounterexamples(unittest.TestCase):
    def test_fixture_composition_and_default_counterexample(self):
        rows = fixture()
        self.assertEqual(len(rows), 400)
        for phase in ["calibration", "evaluation"]:
            self.assertEqual(sum(row.phase == phase and row.bucket == "stress" for row in rows), 10)
        result = risk.experiment(rows)
        self.assertEqual(result["coverage"], .95)
        self.assertEqual(result["worst_bucket_coverage"], 0)
        self.assertEqual(result["raw_certificate_breach_rate"], 1)
        self.assertEqual(result["gated_certificate_breach_rate"], 0)
        self.assertEqual(result["gated_loss_budget_breach_rate"], .05)
        self.assertEqual(result["mean_gated_risky_weight"], .5)

    def test_alpha_change_resolves_this_fixture_not_all_regimes(self):
        result = risk.experiment(fixture(), alpha=.01)
        self.assertEqual(result["coverage"], 1)
        self.assertEqual(result["gated_loss_budget_breach_rate"], 0)
        self.assertAlmostEqual(result["mean_gated_risky_weight"], float(Fraction(77, 160)))
        self.assertEqual(result["by_bucket"]["stress"]["radius"], 4)
        self.assertEqual(risk.experiment(fixture(), alpha=.01, test_scale=2)["coverage"], 0)

    def test_pooled_control_uses_same_calibration_and_evaluation(self):
        result = risk.experiment(fixture(), alpha=.01, pooled=True)
        self.assertEqual(result["coverage"], 1)
        self.assertEqual(result["mean_gated_risky_weight"], .125)
        self.assertEqual(result["gated_loss_budget_breach_rate"], 0)

    def test_shift_changes_outcomes_but_not_certificates(self):
        stable = risk.experiment(fixture())
        shifted = risk.experiment(fixture(), test_scale=2)
        self.assertEqual(shifted["coverage"], 0)
        self.assertEqual(shifted["gated_certificate_breach_rate"], 0)
        self.assertEqual(shifted["gated_loss_budget_breach_rate"], 1)
        self.assertEqual(shifted["mean_gated_risky_weight"], .5)
        for bucket in ["calm", "stress"]:
            self.assertEqual(stable["by_bucket"][bucket]["radius"], shifted["by_bucket"][bucket]["radius"])

    def test_uncovered_positive_returns_do_not_imply_losses(self):
        rows = [replace(row, realized=.08)
                if row.phase == "evaluation" and row.bucket == "stress" else row
                for row in fixture()]
        result = risk.experiment(rows)
        self.assertEqual(result["coverage"], .95)
        self.assertEqual(result["gated_loss_budget_breach_rate"], 0)

    def test_invalid_shift_and_small_sample(self):
        for scale in [0, -1, math.nan, math.inf, 20]:
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                risk.experiment(fixture(), test_scale=scale)
        with self.assertRaises(ValueError):
            risk.experiment([fixture()[0], fixture()[200]])


class InputAndCli(unittest.TestCase):
    def test_invalid_csv_header_rows_and_time_order(self):
        malformed = ["", "bad,header\n1,2\n", csv_text([])]
        for column, value in [(0, "2020-02-30"), (1, "test"), (2, ""),
                              (3, "-1.1"), (4, "nan"), (5, "0"), (6, "1.1"), (7, "-1")]:
            records = minimal_records()
            records[0][column] = value
            malformed.append(csv_text(records))
        records = minimal_records()
        records[1][0] = records[0][0]
        malformed.append(csv_text(records))
        malformed.append(csv_text(minimal_records()[::-1]))
        records = minimal_records()
        records[0][1], records[1][1] = "evaluation", "calibration"
        malformed.append(csv_text(records))
        malformed.append(csv_text([minimal_records()[0]]))
        malformed.append(csv_text([minimal_records()[0] + ["extra"]]))
        for text in malformed:
            with self.subTest(text=text), self.assertRaises(ValueError):
                risk.read_rows(io.StringIO(text))

    def test_nonfinite_inputs_rejected(self):
        for column in range(3, 8):
            for value in ["nan", "inf", "-inf"]:
                records = minimal_records()
                records[0][column] = value
                with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                    risk.read_rows(io.StringIO(csv_text(records)))

    def test_all_four_cli_outputs_are_finite_json(self):
        for args in [[], ["--alpha", ".01"], ["--test-scale", "2"],
                     ["--alpha", ".01", "--pooled"]]:
            output = io.StringIO()
            with self.subTest(args=args), contextlib.redirect_stdout(output):
                self.assertEqual(risk.main(args + ["--json"]), 0)
            parsed = json.loads(output.getvalue(), parse_constant=lambda x: self.fail(x))
            self.assertEqual(parsed["schema_version"], 1)
            self.assertEqual(parsed["paper_recalculation"]["paired_days"], 1256)

    def test_cli_invalid_inputs_exit_two_without_json(self):
        for args in [["--alpha", "0"], ["--alpha", ".001"], ["--test-scale", "nan"]]:
            output, error = io.StringIO(), io.StringIO()
            with self.subTest(args=args), contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
                with self.assertRaises(SystemExit) as caught:
                    risk.main(args + ["--json"])
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(output.getvalue(), "")
            self.assertIn("error", error.getvalue())


if __name__ == "__main__":
    unittest.main()
