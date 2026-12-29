"""Independent offline accounting checks for the paired cost experiment."""
import contextlib
import csv
from fractions import Fraction as F
import io
import json
import math
from pathlib import Path
import random
import tempfile
from statistics import stdev
import unittest

import cost_replay as replay


def day(gross, traded, short=0):
    return replay.Day(F(str(gross)), F(str(traded)), F(str(short)))


def ledger_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(replay.COLUMNS)
    writer.writerows(rows)
    return stream.getvalue()


def minimum_rows():
    return [
        ["2025-01-06", "A", "6", ".1", ".1", ".5"],
        ["2025-01-06", "B", "6", ".2", ".2", ".5"],
        ["2025-01-07", "A", "22", ".9", ".9", ".5"],
        ["2025-01-07", "B", "16", ".2", ".2", ".5"],
    ]


class SyntheticExample(unittest.TestCase):
    def setUp(self):
        with replay.SAMPLE.open(encoding="utf-8", newline="") as source:
            self.dates, self.books = replay.read_ledger(source)
        self.models = [replay.Replay.from_days(b, F(50)) for b in self.books]

    def test_fixture_has_the_declared_four_periods(self):
        self.assertEqual(self.dates, ["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"])
        self.assertEqual([d.gross for d in self.books[0]], [6, 22, -2, 30])
        self.assertEqual([d.gross for d in self.books[1]], [6, 16, -6, 16])
        self.assertEqual([d.traded for d in self.books[0]], [F(1, 5), F(9, 5)] * 2)
        self.assertEqual([d.traded for d in self.books[1]], [F(2, 5)] * 4)
        self.assertTrue(all(d.short == F(1, 2) for b in self.books for d in b))

    def test_golden_means_and_sample_sharpes(self):
        # Calculated independently from the four daily returns, with ddof=1.
        cases = [
            (0, 1, [F(3503, 252), F(1991, 252)], [.9517222812205343, .7556043069697063]),
            (10, 1, [F(983, 252), F(983, 252)], [.5971846272707996, .37305827913170325]),
            (12, 1, [F(479, 252), F(3907, 1260)], [.35288740556981163, .2965490735641026]),
            (15, 1, [F(-277, 252), F(479, 252)], [-.23798515560346178, .18178526521270177]),
            (12, 2, [F(1991, 252), F(6931, 1260)], [.8307272014860565, .5260766902669044]),
        ]
        for cost, divisor, means, sharpes in cases:
            for name, model, expected_mean, expected_sr in zip("AB", self.models, means, sharpes):
                with self.subTest(cost=cost, divisor=divisor, strategy=name):
                    avg, ratio = model.at(F(cost, divisor))
                    self.assertEqual(avg, expected_mean)
                    self.assertAlmostEqual(ratio, expected_sr, places=12)

    def test_mean_rank_and_sharpe_rank_are_distinct(self):
        a, b = self.models
        self.assertEqual(replay.crossing(a, b), F(10))
        self.assertEqual(a.at(F(10))[0], b.at(F(10))[0])
        self.assertLess(a.at(F(12))[0], b.at(F(12))[0])
        self.assertGreater(a.at(F(12))[1], b.at(F(12))[1])
        self.assertLess(a.at(F(15))[1], b.at(F(15))[1])
        self.assertGreater(a.at(F(6))[0], b.at(F(6))[0])

    def test_half_volume_is_labelled_diagnostic(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            replay.text_result(self.models, F(12), 2)
        self.assertIn("basis=half (diagnostic)", out.getvalue())
        self.assertIn("mean leader=A", out.getvalue())
        self.assertIn("equal mean at fee_bp=20.000000", out.getvalue())

    def test_all_supported_chart_points_match_direct_daily_deductions(self):
        for model, days in zip(self.models, self.books):
            for step in range(401):
                fee = F(step, 8)
                net = [d.gross - fee * d.traded - d.short * F(50, 252) for d in days]
                expected_mean = sum(net) / len(net)
                expected_sd = stdev([float(x) for x in net])
                avg, ratio = model.at(fee)
                with self.subTest(step=step, base=model.base):
                    self.assertEqual(avg, expected_mean)
                    self.assertAlmostEqual(ratio, float(expected_mean) / expected_sd, places=11)


class PathAccounting(unittest.TestCase):
    def test_varying_short_balances_and_borrow_rates_match_daily_path(self):
        generator = random.Random(7729)
        for sample in range(12):
            days = [replay.Day(F(generator.randrange(-20, 41)),
                               F(generator.randrange(0, 21), 10),
                               F(generator.randrange(0, 11), 10)) for _ in range(7)]
            for borrow in (F(0), F(50), F("137.25")):
                model = replay.Replay.from_days(days, borrow)
                for fee in (F(0), F(".125"), F(12), F(15), F(50)):
                    net = [d.gross - fee*d.traded - borrow*d.short/252 for d in days]
                    # Pairwise-difference identity is independent of the stored covariance expansion.
                    variance = sum((net[i]-net[j])**2 for i in range(len(net))
                                   for j in range(i+1, len(net))) / (len(net)*(len(net)-1))
                    avg, sr = model.at(fee)
                    with self.subTest(sample=sample, borrow=borrow, fee=fee):
                        self.assertEqual(avg, sum(net)/len(net))
                        self.assertEqual(model.var_base-2*fee*model.cov+fee*fee*model.var_volume, variance)
                        if not variance:
                            self.assertIsNone(sr)
                        else:
                            self.assertAlmostEqual(sr, float(avg)/math.sqrt(float(variance)), places=12)

    def test_borrow_applies_only_to_short_notional(self):
        days = [day(3, 0, 0), day(3, 0, 1)]
        model = replay.Replay.from_days(days, F(252))
        self.assertEqual(model.base, F(5, 2))
        self.assertEqual(model.var_base, F(1, 2))
        self.assertEqual(model.at(F(100)), model.at(F(0)))

    def test_same_aggregates_do_not_determine_post_cost_sharpe(self):
        a = replay.Replay.from_days([day(100, 0), day(300, 2)], F(0))
        b = replay.Replay.from_days([day(100, 2), day(300, 0)], F(0))
        self.assertEqual(a.base, b.base)
        self.assertEqual(a.volume, b.volume)
        self.assertEqual(a.at(F(0)), b.at(F(0)))
        self.assertEqual(a.at(F(50))[0], b.at(F(50))[0])
        self.assertAlmostEqual(a.at(F(50))[1]/b.at(F(50))[1], 3)

    def test_sharpe_can_increase_as_mean_return_decreases(self):
        m = replay.Replay.from_days([day(g, u) for g, u in zip((4, 8, 12, 16), (0, .1, .2, .3))], F(0))
        self.assertLess(m.at(F(10))[0], m.at(F(0))[0])
        self.assertGreater(m.at(F(10))[1], m.at(F(0))[1])
        self.assertEqual(m.at(F(40)), (F(4), None))
        self.assertLess(m.at(F(60))[1], m.at(F(0))[1])

    def test_zero_variance_is_undefined_for_any_constant_mean(self):
        for value in (-1, 0, 1):
            with self.subTest(value=value):
                m = replay.Replay.from_days([day(value, 0)]*3, F(0))
                self.assertEqual(m.at(F(0)), (F(value), None))

    def test_fee_never_improves_a_fixed_nonnegative_traded_mean(self):
        m = replay.Replay.from_days([day(-10, 0), day(15, 2), day(20, .5)], F(0))
        means = [m.at(F(c))[0] for c in (0, 1, 5, 10, 50)]
        self.assertEqual(means, sorted(means, reverse=True))

    def test_nav_depletion_rejected_even_with_a_positive_mean(self):
        m = replay.Replay.from_days([day(-9999, 1), day(20000, 0)], F(0))
        self.assertEqual(m.max_fee, F(1))
        self.assertIsInstance(m.at(F(999, 1000))[0], F)
        for fee in (F(-1), F(1), F(2)):
            with self.subTest(fee=fee), self.assertRaises(ValueError):
                m.at(fee)

    def test_invalid_sample_borrow_or_initial_nav_rejected(self):
        for days, borrow in [([], F(0)), ([day(1, 1)], F(0)),
                             ([day(1, 1)]*2, F(-1)),
                             ([day(-10000, 0), day(1, 0)], F(0)),
                             ([day(-9999, 0, 1), day(1, 0)], F(252))]:
            with self.subTest(days=days, borrow=borrow), self.assertRaises(ValueError):
                replay.Replay.from_days(days, borrow)

    def test_equal_parallel_and_negative_crossings(self):
        m = lambda gross, volume: replay.Replay.from_days([day(gross, volume)]*2, F(0))
        self.assertEqual(replay.crossing(m(10, 1), m(10, 1)), "all")
        self.assertEqual(replay.crossing(m(10, 1), m(20, 1)), "parallel")
        self.assertEqual(replay.crossing(m(10, 2), m(20, 1)), "outside")
        self.assertEqual(replay.crossing(m(10, 1), m(10, 2)), F(0))
        self.assertEqual(replay.crossing(m(10, 1), m(5, 0)), F(5))

    def test_mean_crossing_after_daily_insolvency_is_outside(self):
        a = replay.Replay.from_days([day(-9999, 1), day(20000, 1)], F(0))
        b = replay.Replay.from_days([day(0, 0)]*2, F(0))
        self.assertEqual(replay.crossing(a, b), "outside")


class LedgerValidation(unittest.TestCase):
    def test_decimal_number_contract(self):
        for literal, expected in [("0", F(0)), (".125", F(1, 8)), ("1.", F(1)), ("12.50", F(25, 2))]:
            self.assertEqual(replay.number(literal), expected)
        self.assertEqual(replay.number("-.5", signed=True), F(-1, 2))
        for literal in ("", "NaN", "nan", "inf", "-Infinity", "1e3", "12%", "+1", "1,000", "１", "1/2", "1"*31, "-1"):
            with self.subTest(literal=literal), self.assertRaises(ValueError):
                replay.number(literal)

    def test_row_order_normalized_without_changing_pairs(self):
        rows = minimum_rows()
        expected = replay.read_ledger(io.StringIO(ledger_text(rows)))
        actual = replay.read_ledger(io.StringIO(ledger_text(list(reversed(rows)))))
        self.assertEqual(actual, expected)

    def test_wrong_header_and_unexpected_field_counts(self):
        for text in ("", "date,strategy,gross_bp,buy_nav,sell_nav\n",
                     ledger_text([minimum_rows()[0][:-1]]),
                     ledger_text([minimum_rows()[0]+["extra"]])):
            with self.subTest(text=text), self.assertRaises(ValueError):
                replay.read_ledger(io.StringIO(text))

    def test_missing_strategy_day_and_duplicate_are_rejected(self):
        rows = minimum_rows()
        for bad in (rows[:-1], rows+[rows[0]], rows[:2], rows[::2], []):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                replay.read_ledger(io.StringIO(ledger_text(bad)))

    def test_invalid_date_strategy_and_row_numbers_are_rejected(self):
        changes = [(0, "2025-02-29"), (0, "20250106"), (0, "2025-W02-1"),
                   (0, "2025-1-6"), (1, "C"), (2, ""), (2, "NaN"),
                   (3, ""), (3, "-1"), (4, "-1"), (5, ""), (5, "-0.5"),
                   (5, "inf")]
        for column, value in changes:
            rows = minimum_rows()
            rows[0][column] = value
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                replay.read_ledger(io.StringIO(ledger_text(rows)))

    def test_unterminated_quoted_csv_is_rejected(self):
        text = ",".join(replay.COLUMNS) + '\n"2025-01-06,A,6,.1,.1,.5'
        with self.assertRaises(csv.Error):
            replay.read_ledger(io.StringIO(text))

    def test_cli_numeric_errors_are_nonzero(self):
        for argv in (["--bps", "NaN"], ["--borrow", "-1"], ["--bps", "1e3"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                replay.main(argv)
            self.assertEqual(error.exception.code, 2)


class OfflineChart(unittest.TestCase):
    def test_embedded_results_and_initial_fee(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "plot.html"
            replay.main(["--bps", "10.25", "--html", str(path)])
            html = path.read_text(encoding="utf-8")
            self.assertNotIn("/*DATA*/null", html)
            data, _ = json.JSONDecoder().raw_decode(html.split("const data = ", 1)[1])
            self.assertEqual(data["initial"], 10.25)
            self.assertEqual(data["cross"], 10)
            self.assertEqual(len(data["grid"]), 401)
            self.assertEqual([data["grid"][i][-1] for i in (48, 80, 96)], [1, 0, -1])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                replay.main(["--html", str(path)])
            self.assertEqual(html, path.read_text(encoding="utf-8"))

    def test_unrepresentable_slider_positions_do_not_write(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "plot.html"
            for fee in ("2.51", "50.25"):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    replay.main(["--bps", fee, "--html", str(path)])
                self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
