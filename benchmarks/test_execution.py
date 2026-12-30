"""Independent numeric, counterexample and invalid-input checks."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import execution as ex


class PaperAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orders, cls.digest = ex.load_orders(ex.DEFAULT_CSV)
        cls.result = ex.audit(cls.orders)

    def test_source_fixture_and_published_rounding(self):
        self.assertEqual(self.digest, ex.PAPER_DATA_SHA256)
        # Independent published Table 2 values, tolerance half a 4-decimal unit.
        self.assertAlmostEqual(self.result["methods"]["rloo"]["mean_regret"], .0549, delta=.00005)
        self.assertAlmostEqual(self.result["methods"]["grpo"]["mean_regret"], .0790, delta=.00005)
        self.assertEqual(self.result["grpo_better_orders"], 11)
        self.assertAlmostEqual(self.result["prediction_correlation"], .998, delta=.0005)
        self.assertAlmostEqual(self.result["correlation_excluding_top3"], .993, delta=.0005)

    def test_provenance_survives_newlines_but_not_numeric_change(self):
        source = ex.DEFAULT_CSV.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"orders.csv"
            path.write_bytes(("\ufeff"+source.replace("\n", "\r\n")).encode("utf-8"))
            self.assertEqual(ex.load_orders(path)[1], ex.PAPER_DATA_SHA256)
            path.write_text(source.replace("1.417", "1.418"), encoding="utf-8")
            run = subprocess.run([sys.executable, str(Path(ex.__file__).resolve()), str(path), "--json"],
                                 capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(run.stdout)["data_status"], "user_data_not_paper_reproduction")

    def test_high_correlation_does_not_imply_all_signs_correct(self):
        self.assertEqual(self.result["prediction_sign_disagreement_ids"], ["1"])

    def test_concentration_and_metric_ranking(self):
        r = self.result
        self.assertEqual(r["top3_order_ids"], ["14", "12", "13"])
        self.assertAlmostEqual(r["top3_difference_sum"], .5515)
        self.assertAlmostEqual(r["other_difference_sum"], -.1655)
        self.assertAlmostEqual(r["difference_sum"], .386)
        self.assertGreater(r["methods"]["grpo"]["sum_cost"], r["methods"]["rloo"]["sum_cost"])
        self.assertLess(r["methods"]["grpo"]["mean_order_above_ideal_pct"],
                        r["methods"]["rloo"]["mean_order_above_ideal_pct"])

    def test_ac_equations_against_independent_linear_system(self):
        # Solve the first-order tridiagonal system, without hyperbolic functions.
        for order in self.orders:
            n, tau = 20, .05
            c = order["eta"] / tau
            q = order["risk_aversion"] * order["sigma"]**2 * tau
            diag = [2*c+q] * (n-1)
            rhs = [c*order["x"]] + [0.0] * (n-2)
            for k in range(1, n-1):
                multiplier = -c/diag[k-1]
                diag[k] -= multiplier*(-c)
                rhs[k] -= multiplier*rhs[k-1]
            free = [0.0] * (n-1)
            free[-1] = rhs[-1]/diag[-1]
            for k in range(n-3, -1, -1):
                free[k] = (rhs[k] + c*free[k+1])/diag[k]
            exact = ex.ac_schedule(order)
            for actual, expected in zip(exact[1:-1], free):
                self.assertAlmostEqual(actual, expected, delta=1e-11)
            self.assertLessEqual(ex.ac_cost(order, exact),
                                 ex.ac_cost(order, [order["x"]*(1-k/n) for k in range(n+1)])+1e-12)

    def test_zero_risk_limit_is_twap(self):
        order = {"x": 2, "sigma": .2, "risk_aversion": 0, "eta": .1}
        self.assertEqual(ex.ac_schedule(order, 4), [2, 1.5, 1, .5, 0])
        self.assertAlmostEqual(ex.ac_cost(order, ex.ac_schedule(order, 4)), .4)

    def test_duplicate_missing_negative_and_nonfinite_csv(self):
        header = ",".join(ex.FIELDS) + "\n"
        good = "A,1,.2,1,.1,.01,.02,.01\n"
        bad_inputs = [header, header+good+good,
                      header+good+"B,1,.2,1,.1,.01,.02\n",
                      header+good+"B,1,.2,1,.1,.01,.02,.01,extra\n",
                      header+good+"B,-1,.2,1,.1,.01,.02,.01\n",
                      header+good+"B,1,.2,1,.1,NaN,.02,.01\n",
                      header+good+"B,1,.2,1,.1,-.01,.02,.01\n"]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"orders.csv"
            for content in bad_inputs:
                with self.subTest(content=content):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        ex.load_orders(path)


class QuadraticTests(unittest.TestCase):
    def test_published_three_order_example(self):
        r = ex.quadratic_experiment([0, 1, 5], [1, 1, 1])
        self.assertEqual(r["methods"]["desk"]["theta"], 2)
        self.assertAlmostEqual(r["methods"]["grpo"]["theta"], 1, delta=.00005)
        self.assertLess(r["grpo_root_residual"], 1e-10)

    def test_three_point_gaussian_quadrature_validates_reward_moments(self):
        # Nodes integrate Gaussian moments through degree five, independently of formula.
        theta, target, scale, s = 1.3, -.7, 4, .2
        weights = [1/6, 2/3, 1/6]
        values = [-scale*(theta+s*z-target)**2 for z in [-math.sqrt(3), 0, math.sqrt(3)]]
        mean = sum(w*v for w, v in zip(weights, values))
        variance = sum(w*(v-mean)**2 for w, v in zip(weights, values))
        self.assertAlmostEqual(mean, -scale*((theta-target)**2+s*s))
        self.assertAlmostEqual(variance, ex.reward_sd(theta, target, scale, s)**2)

    def test_scale_cancels_but_not_costs(self):
        first = ex.quadratic_experiment([0, 1, 5], [1, 1, 1])
        second = ex.quadratic_experiment([0, 1, 5], [1, 1, 20])
        self.assertAlmostEqual(first["methods"]["grpo"]["theta"],
                               second["methods"]["grpo"]["theta"], places=11)
        self.assertGreater(second["grpo_over_desk_cost_pct"], first["grpo_over_desk_cost_pct"])

    def test_more_scale_dispersion_can_reduce_the_gap(self):
        equal = ex.quadratic_experiment([0, 1, 5], [1, 1, 1])
        middle = ex.quadratic_experiment([0, 1, 5], [1, 20, 1])
        self.assertLess(middle["grpo_over_desk_cost_pct"], equal["grpo_over_desk_cost_pct"])

    def test_equal_scales_do_not_make_grpo_equal_to_per_order_scaled_cost_optimum(self):
        r = ex.quadratic_experiment([0, 1, 5], [1, 1, 1])["methods"]
        self.assertGreater(r["grpo"]["mean_scale_adjusted_cost"],
                           r["scale_adjusted"]["mean_scale_adjusted_cost"])

    def test_common_normalization_and_shared_optimum_controls(self):
        r = ex.quadratic_experiment([0, 1, 5], [1, 1, 20])
        self.assertEqual(r["methods"]["book_common"], r["methods"]["desk"])
        theta = r["methods"]["book_common"]["theta"]
        def cost(t):
            return sum(a*((t-c)**2+.05**2) for c, a in zip([0, 1, 5], [1, 1, 20]))
        derivative = (cost(theta+1e-5)-cost(theta-1e-5))/(2e-5)
        common_sd = sum(ex.reward_sd(theta, c, a, .05)
                        for c, a in zip([0, 1, 5], [1, 1, 20]))/3
        self.assertLess(abs(derivative/common_sd), 1e-8)
        same = ex.quadratic_experiment([3, 3, 3], [1, 20, 100], noise=10)
        self.assertEqual(same["grpo_over_desk_cost_pct"], 0)
        self.assertIsNone(same["extra_over_compromise_ratio"])

    def test_two_order_corollary_excludes_exploration_floor(self):
        r = ex.quadratic_experiment([0, 1], [1, 9])
        self.assertAlmostEqual(r["methods"]["grpo"]["theta"], .5)
        self.assertAlmostEqual(r["methods"]["desk"]["theta"], .9)
        self.assertAlmostEqual(r["grpo_extra_cost"], 1.6)
        self.assertAlmostEqual(r["extra_over_compromise_ratio"], 64/36)
        self.assertAlmostEqual(r["two_order_corollary_ratio"], 64/36)
        self.assertAlmostEqual(r["grpo_over_desk_cost_pct"], 100*1.6/.925)
        self.assertGreater(r["extra_over_compromise_ratio"], r["grpo_over_desk_cost_pct"]/100)

    def test_fixed_exploration_total_cost_ratio_has_finite_limit(self):
        # Corollary's denominator differs from the full expected-cost denominator.
        r = ex.quadratic_experiment([0, 1], [1, 1e6])
        total_ratio = r["grpo_over_desk_cost_pct"]/100
        self.assertLess(total_ratio, 1/(4*.05**2))
        self.assertAlmostEqual(total_ratio, 1/(4*.05**2), delta=.05)
        self.assertGreater(r["extra_over_compromise_ratio"], 1e5)

    def test_epsilon_and_common_noise_break_scale_invariance(self):
        for option in ({"epsilon": 10}, {"noise": 10}):
            equal = ex.quadratic_experiment([0, 1], [1, 1], **option)
            unequal = ex.quadratic_experiment([0, 1], [1, 9], **option)
            self.assertGreater(unequal["methods"]["grpo"]["theta"],
                               equal["methods"]["grpo"]["theta"]+.1)

    def test_reward_scale_is_not_an_extra_capital_weight(self):
        r = ex.quadratic_experiment([0, 1], [1, 9])
        self.assertAlmostEqual(r["methods"]["desk"]["theta"], .9)
        self.assertNotAlmostEqual(r["methods"]["desk"]["theta"], 81/82)

    def test_normalized_direction_is_not_derivative_of_cost_over_sd(self):
        targets, scales, s = [0, 1, 5], [1, 1, 1], .05
        theta = ex.normalized_root(targets, scales, s)
        def quotient(t):
            return sum(a*((t-c)**2+s*s)/ex.reward_sd(t, c, a, s)
                       for c, a in zip(targets, scales))
        derivative = (quotient(theta+1e-6)-quotient(theta-1e-6))/(2e-6)
        self.assertLess(abs(ex.normalized_cost_direction(theta, targets, scales, s)), 1e-10)
        self.assertGreater(abs(derivative), .0001)

    def test_invalid_parameters(self):
        cases = [([0, 1], [1], {}), ([0, 1], [1, 0], {}),
                 ([0, float("nan")], [1, 1], {}), ([0, 1], [1, 1], {"s": 0}),
                 ([0, 1], [1, 1], {"epsilon": -1}),
                 ([0, 1], [1, 1], {"noise": float("inf")})]
        for targets, scales, options in cases:
            with self.subTest(options=options, targets=targets, scales=scales):
                with self.assertRaises(ValueError):
                    ex.quadratic_experiment(targets, scales, **options)

    def test_json_subprocess_from_other_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            run = subprocess.run([sys.executable, str(Path(ex.__file__).resolve()), "--json"],
                                 cwd=temp, capture_output=True, text=True, check=True)
        result = json.loads(run.stdout, parse_constant=lambda value: self.fail(value))
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["paper_audit"]["orders"], 16)

    def test_bad_cli_returns_nonzero_without_json(self):
        run = subprocess.run([sys.executable, str(Path(ex.__file__).resolve()),
                              "--s", "nan", "--json"], capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(run.stdout, "")
        self.assertIn("finite", run.stderr)


if __name__ == "__main__":
    unittest.main()
