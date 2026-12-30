"""Ensure every offline control has a matching computation and a defensible sign."""
import io
import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import lab


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = lab.PAGE.read_text(encoding="utf8")
        cls.data = json.loads(lab.parts(cls.page)[1])

    def test_all_cases_equal_the_regenerated_public_cli_outputs(self):
        self.assertEqual(lab.compute(), self.data)
        self.assertEqual([len(self.data[k]) for k in lab.CASES], [6, 4, 4, 4])

    def test_statements_match_cases(self):
        q, t, e, r = (self.data[k] for k in ("qbx","latency","execution","risk"))
        self.assertEqual([a["delta"] > 0 for a in q], [True,True,True,False,True,False])
        self.assertEqual([a["n"] for a in q], [8,7,6,5,8,7])
        self.assertEqual([a["wins"] for a in q if a["n"] == 8], [4,4])
        self.assertTrue(all(a["target_log_bp"] > 0 for a in t))
        self.assertEqual([a["net_bp"] > 0 for a in t], [True,False,False,False])
        self.assertEqual([a["grpo_better_orders"] for a in e], [11,2,2,2])
        self.assertTrue(all(a["costs"][1] > a["costs"][0] for a in e))
        self.assertGreater(e[2]["grpo_over_desk_cost_pct"],e[1]["grpo_over_desk_cost_pct"])
        self.assertLess(e[3]["grpo_over_desk_cost_pct"],e[1]["grpo_over_desk_cost_pct"])
        self.assertEqual([a["gated_loss_budget_breach_rate"] for a in r],[.05,0,0,1])
        self.assertEqual([a["stress"] for a in r],[0,1,1,0])
        self.assertEqual([a["gated_certificate_breach_rate"] for a in r],[0]*4)

    def test_guard_edited_snapshot_and_preserve_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.html"
            path.write_text(self.page, encoding="utf8")
            with patch.object(lab,"compute",return_value={}), contextlib.redirect_stderr(io.StringIO()):
                for args in ([], ["--html", str(path)]):
                    with self.assertRaises(SystemExit) as exc:
                        lab.main(args)
                    self.assertEqual(exc.exception.code, 2)
            self.assertEqual(path.read_text(encoding="utf8"), self.page)
        with self.assertRaises(ValueError):
            lab.parts(self.page + self.page)
        with self.assertRaises(ValueError):
            lab.parts("no data")

    def test_refuse_other_data_as_bundled_example(self):
        with patch.dict(lab.FIXTURES, qbx="0"*64):
            with self.assertRaisesRegex(ValueError, "qbx.csv changed"):
                lab.compute()


if __name__ == "__main__":
    unittest.main()
