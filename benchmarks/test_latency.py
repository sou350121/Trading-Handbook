"""Independent cash-flow, timing, source-arithmetic, and rejection checks."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction as F

import latency as lab


class TradeChecks(unittest.TestCase):
    def setUp(self):
        with lab.SAMPLE.open(encoding="utf-8", newline="") as source:
            self.quotes = lab.read_quotes(source)

    def test_fractional_timestamp_includes_update_but_not_the_next_quote(self):
        tape = [lab.Quote(t, 100+i, 101+i, 3, 2)
                for i, t in enumerate((0.3, 0.9, 1.0, 1.1))]
        result = lab.replay(tape, signal_ms=.3, latency_ms=.6, hold_ms=.1)
        self.assertEqual(result["entry_quote_time_ms"], .9)
        self.assertEqual(result["exit_quote_time_ms"], 1.0)
        self.assertEqual(result["entry_price"], 102)
        self.assertEqual(result["exit_price"], 102)

    def test_default_against_independent_cash_ledger(self):
        result = lab.replay(self.quotes)
        # Buy one at 100.001, sell one at 100.007. No mid-price fills.
        expected = (F("100.007") - F("100.001")) / F("100.001") * 10000
        self.assertAlmostEqual(result["net_bp"], float(expected), places=9)
        self.assertEqual(result["entry_quote_time_ms"], 0)
        self.assertEqual(result["exit_quote_time_ms"], 200)
        self.assertEqual(result["entry_time_ms"], 4)
        self.assertEqual(result["exit_time_ms"], 204)
        self.assertTrue(result["target_direction_correct"])

    def test_microprice_uses_opposite_price_weights_and_post_event_base(self):
        self.assertAlmostEqual(self.quotes[0].microprice, 100.0005, places=10)
        self.assertAlmostEqual(self.quotes[5].microprice, 100.008, places=10)
        self.assertAlmostEqual(lab.replay(self.quotes)["target_log_bp"],
                               .749968126703, places=9)
        reverse = lab.Quote(0, 99, 101, 1, 3)
        self.assertEqual(reverse.microprice, 99.5)

    def test_latency_alone_reverses_pnl_without_changing_original_target(self):
        fast = lab.replay(self.quotes)
        slow = lab.replay(self.quotes, latency_ms=100)
        # Enter at the quote from 80 ms, not the future quote from 120 ms.
        expected = (F("99.999") - F("100.008")) / F("100.008") * 10000
        self.assertAlmostEqual(slow["net_bp"], float(expected), places=9)
        self.assertGreater(fast["net_bp"], 0)
        self.assertLess(slow["net_bp"], 0)
        self.assertEqual(fast["target_log_bp"], slow["target_log_bp"])
        self.assertTrue(slow["target_direction_correct"])
        self.assertEqual(slow["entry_quote_time_ms"], 80)

    def test_fees_on_both_actual_notionals(self):
        result = lab.replay(self.quotes, fee_bps=1)
        entry, exit_price = F("100.001"), F("100.007")
        expected_fee = (entry + exit_price) / entry
        expected_net = ((exit_price - entry) * 10000 - entry - exit_price) / entry
        self.assertAlmostEqual(result["fee_bp"], float(expected_fee), places=10)
        self.assertAlmostEqual(result["net_bp"], float(expected_net), places=9)
        self.assertLess(result["net_bp"], 0)

    def test_spread_alone_reverses_pnl(self):
        result = lab.replay(self.quotes, spread_multiplier=10)
        expected = (F("99.998") - F("100.010")) / F("100.010") * 10000
        self.assertAlmostEqual(result["net_bp"], float(expected), places=9)
        self.assertLess(result["net_bp"], 0)

    def test_reported_break_even_fee_really_breaks_even(self):
        free = lab.replay(self.quotes)
        charged = lab.replay(self.quotes, fee_bps=free["break_even_fee_bps"])
        self.assertAlmostEqual(charged["net_bp"], 0, places=10)

    def test_zero_delay_zero_spread_and_exact_endpoint(self):
        result = lab.replay(self.quotes, latency_ms=0, spread_multiplier=0)
        self.assertAlmostEqual(result["net_bp"], .8, places=9)
        self.assertEqual(result["exit_quote_time_ms"], 200)
        # A final row is usable exactly at its timestamp, never afterward.
        end = lab.replay(self.quotes, latency_ms=800)
        self.assertEqual(end["exit_time_ms"], 1000)
        with self.assertRaises(ValueError):
            lab.replay(self.quotes, latency_ms=800.001)

    def test_short_uses_bid_then_ask(self):
        quotes = [lab.Quote(0, 99, 101, 1, 3), lab.Quote(200, 96, 98, 2, 2)]
        result = lab.replay(quotes, latency_ms=0, fee_bps=1)
        expected = (F(1) - F(197, 10000)) / F(99) * 10000
        self.assertEqual(result["side"], -1)
        self.assertEqual((result["entry_price"], result["exit_price"]), (99, 98))
        self.assertAlmostEqual(result["net_bp"], float(expected), places=10)

    def test_balanced_book_does_not_trade(self):
        result = lab.replay(self.quotes, signal_ms=20)
        self.assertEqual(result["status"], "no_signal")
        self.assertEqual(result["side"], 0)
        self.assertEqual(result["net_bp"], 0)

    def test_future_quotes_do_not_form_signal(self):
        opposite_future = [self.quotes[0]] + [
            lab.Quote(q.ts_ms, 90, 91, 1, 3) for q in self.quotes[1:]
        ]
        result = lab.replay(opposite_future)
        self.assertEqual(result["signal_imbalance"], .5)
        self.assertEqual(result["side"], 1)
        self.assertLess(result["net_bp"], 0)

    def test_quantity_changes_cash_not_return_without_impact(self):
        full = lab.replay(self.quotes)
        half = lab.replay(self.quotes, quantity=.5)
        self.assertAlmostEqual(half["net_bp"], full["net_bp"])
        self.assertAlmostEqual(half["pnl_quote"], full["pnl_quote"] / 2)
        with self.assertRaises(ValueError):
            lab.replay(self.quotes, quantity=1.01)


class SourceAndQueueChecks(unittest.TestCase):
    def test_paper_units_and_rounding_are_kept_distinct(self):
        paper = lab.paper_arithmetic()
        self.assertEqual(paper["rounded_p50_reciprocal_events_per_second"], 250)
        self.assertEqual(paper["reported_events_per_second"], 247)
        self.assertEqual(paper["p50_horizon_fraction"], .02)
        self.assertAlmostEqual(paper["median_rate_utilization"], float(F(199, 247)))

    def test_uniform_burst_against_closed_form(self):
        result = lab.fifo_queue()
        # 1000 services finish at 1000000/247; last arrival is at 999 ms.
        expected = F(1000000, 247) - 999
        self.assertAlmostEqual(result["max_age_ms"], float(expected), places=7)
        self.assertEqual(result["expired_count"], 935)
        self.assertEqual(result["expired_fraction"], .935)

    def test_median_rate_has_no_backlog_under_constant_service(self):
        result = lab.fifo_queue(event_rate=199)
        self.assertAlmostEqual(result["max_age_ms"], float(F(1000, 247)), places=8)
        self.assertEqual(result["expired_count"], 0)

    def test_repeating_fraction_deadline_does_not_drift(self):
        result = lab.fifo_queue(event_rate=300, events=1000,
                                service_ms=1000/300, horizon_ms=1000/300)
        self.assertEqual(result["expired_count"], 1000)
        self.assertEqual(result["max_age_ms"], 1000/300)
        # Independently replay the service clock in tenths of a millisecond.
        for interval in (2, 5, 10, 20):
            for service in (1, 4, 5, 13):
                for horizon in (1, 4, 5, 13, 98):
                    finish = expired = 0
                    for i in range(50):
                        finish = max(finish, i * interval) + service
                        expired += finish - i * interval >= horizon
                    queue = lab.fifo_queue(event_rate=10000/interval, events=50,
                                           service_ms=service/10, horizon_ms=horizon/10)
                    self.assertEqual(queue["expired_count"], expired)

    def test_one_event_and_closed_horizon_boundary(self):
        result = lab.fifo_queue(events=1, service_ms=200, horizon_ms=200)
        self.assertEqual(result["max_age_ms"], 200)
        self.assertEqual(result["expired_count"], 1)

    def test_exact_capacity_does_not_accumulate_delay(self):
        result = lab.fifo_queue(event_rate=250, service_ms=4)
        self.assertEqual(result["max_age_ms"], 4)
        self.assertEqual(result["expired_count"], 0)


class InputChecks(unittest.TestCase):
    def test_bad_csv(self):
        good = "ts_ms,bid,ask,bid_size,ask_size\n0,99,101,3,1\n200,100,102,1,1\n"
        invalid = ["", good.replace("ts_ms", "time"),
                   good.replace("200,", "0,"), good.replace("200,", "-1,"),
                   good.replace("99,101", "102,101"), good.replace("99,101", "0,101"),
                   good.replace("99,101", "NaN,101"), good.replace("99,101", "99,inf"),
                   good.replace("3,1", "0,1"), good.replace("3,1", "3,"),
                   good.replace("3,1", "3,1,7"), good.splitlines()[0] + "\n0,99,101,3,1\n"]
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                lab.read_quotes(io.StringIO(text))

    def test_nonfinite_negative_and_zero_parameters(self):
        quotes = [lab.Quote(0, 99, 101, 3, 1), lab.Quote(1000, 100, 102, 1, 1)]
        for name in ("latency_ms", "signal_ms", "fee_bps", "spread_multiplier", "hold_ms", "quantity"):
            for value in (float("nan"), float("inf"), -1):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    lab.replay(quotes, **{name: value})
        for name in ("hold_ms", "quantity"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                lab.replay(quotes, **{name: 0})
        with self.assertRaises(ValueError):
            lab.replay(quotes, signal_ms=1)
        with self.assertRaises(ValueError):
            lab.replay(quotes, spread_multiplier=200)

    def test_queue_rejects_invalid_arguments(self):
        for name in ("event_rate", "service_ms", "horizon_ms"):
            for value in (0, -1, float("nan"), float("inf")):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    lab.fifo_queue(**{name: value})
        for value in (0, -1, 1.5, True, 1000001):
            with self.subTest(value=value), self.assertRaises(ValueError):
                lab.fifo_queue(events=value)

    def test_asof_never_uses_future_quote(self):
        quotes = [lab.Quote(10, 99, 101, 3, 1), lab.Quote(20, 100, 102, 1, 1)]
        self.assertEqual(lab.quote_at(quotes, 19.999).ts_ms, 10)
        self.assertEqual(lab.quote_at(quotes, 20).ts_ms, 20)
        for value in (9, 21, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                lab.quote_at(quotes, value)


class CliChecks(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(Path(lab.__file__).resolve()), *args],
                              capture_output=True, text=True, check=False)

    def test_json_is_single_machine_readable_finite_payload(self):
        run = self.run_cli("--json")
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout, parse_constant=lambda x: self.fail(x))
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["quote_data"], "synthetic_default")
        self.assertGreater(result["trade"]["net_bp"], 0)
        self.assertEqual(len(result["quote_sha256"]), 64)
        self.assertEqual(run.stderr, "")

    def test_cli_fails_without_a_summary_on_invalid_input(self):
        for args in (("--latency-ms", "nan"), ("--fee-bps", "-1"),
                     ("--burst-events", "0"), ("--latency-ms", "999")):
            with self.subTest(args=args):
                run = self.run_cli(*args, "--json")
                self.assertEqual(run.returncode, 2)
                self.assertEqual(run.stdout, "")
                self.assertIn("error", run.stderr)

    def test_external_csv_runs_without_modifying_input(self):
        raw = b"ts_ms,bid,ask,bid_size,ask_size\n0,99,101,3,1\n1000,102,104,1,1\n"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "quotes.csv"
            path.write_bytes(raw)
            run = self.run_cli("--csv", str(path), "--latency-ms", "0",
                               "--hold-ms", "1000", "--json")
            self.assertEqual(run.returncode, 0, run.stderr)
            result = json.loads(run.stdout)
            self.assertEqual(result["quote_data"], "external_quotes")
            self.assertAlmostEqual(result["trade"]["net_bp"], 10000 / 101)
            self.assertEqual(path.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
