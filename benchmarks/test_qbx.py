"""Offline contracts for paired, rounded rank IC and diagnostic omissions."""
import contextlib
from fractions import Fraction as F
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import qbx


class PairedResults(unittest.TestCase):
    def setUp(self):
        self.text = qbx.SAMPLE.read_text(encoding="utf-8")
        self.pairs = qbx.read_pairs(self.text)

    def test_full_table_and_primary_endpoint(self):
        # Separately transcribed visible deltas, in 0.0001 IC units.
        reference = {"new": [-32, 181, 15, 0, 89, -2, 84, -56],
                     "same": [4, 32, 147, 0, 9, -14, -31, -53]}
        for cohort, units in reference.items():
            data = qbx.summarize(self.pairs, cohort)
            self.assertEqual([data[k] for k in ("wins", "ties", "losses")], [4, 1, 3])
            for key, x in enumerate(units):
                self.assertEqual(data["paired_ic_delta"][str(key)], x / 10000)
                self.assertEqual(data["leave_one_out"][str(key)], (sum(units)-x) / 70000)
        r = qbx.summarize(self.pairs, "new")
        self.assertEqual((r["free_mean"], r["qbx_mean"]), (.08425, .0877375))
        self.assertEqual((r["delta"], r["median"]), (.0034875, .00075))
        self.assertTrue(r["all_leave_one_above"])
        self.assertEqual(r["minimum_removal"], {"drop": ["1","4","6"], "remaining_mean": -.0015})

    def test_same_stocks_and_custom_margin(self):
        r = qbx.summarize(self.pairs, "same")
        self.assertEqual((r["delta"], r["median"]), (.001175, .0002))
        self.assertFalse(r["all_leave_one_above"])
        self.assertEqual(r["minimum_removal"]["drop"], ["2"])
        m = qbx.summarize(self.pairs, "new", margin=F(".002"))
        self.assertTrue(m["above_margin"])
        self.assertFalse(m["all_leave_one_above"])
        self.assertEqual(m["minimum_removal"]["drop"], ["1"])

    def test_exhaust_all_subsets_against_closed_form(self):
        for cohort in ("same", "new"):
            diffs = [b-a for a,b in (v[cohort] for v in self.pairs.values())]
            for margin in map(F, ["-.02", "-.001", "0", ".00015", ".0034875", ".3"]):
                feasible = [len(diffs)-n for n in range(1,9)
                            for subset in itertools.combinations(diffs, n)
                            if sum(subset) <= margin*n]
                expected = min(feasible, default=None)
                removal = qbx.summarize(self.pairs, cohort, margin=margin)["minimum_removal"]
                self.assertEqual(len(removal["drop"]) if removal else None, expected)

    def test_drop_whole_pair_and_keep_fallback_ties(self):
        x = qbx.summarize(self.pairs, "new", ["4", "1"])
        self.assertEqual((x["n"], x["delta"], x["ties"]), (6, .00015, 1))
        self.assertFalse(qbx.summarize(self.pairs, "new", margin=F(".0034875"))["above_margin"])
        for omitted in (["0","0"], ["unknown"], list(self.pairs)[:-1]):
            with self.assertRaises(ValueError):
                qbx.summarize(self.pairs, "new", omitted)

    def test_invalid_input_not_silently_filtered(self):
        lines = self.text.splitlines()
        for text in ("", self.text.replace("free_new", "qbx_new"), "\n".join(lines[:2]),
                     self.text + lines[1], self.text + "x,.3,.2,\n", self.text + ",.3,.1,.2,.4\n"):
            with self.assertRaises(ValueError):
                qbx.read_pairs(text)
        for invalid in ["1.001", "-1.2", "nan", "inf", "", "2%", "1e2"]:
            with self.assertRaises(ValueError):
                qbx.read_pairs(self.text.replace("0.0895", invalid))

    def test_mutated_sample_cannot_claim_paper_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "scores.csv"
            p.write_text(self.text.replace("0.0895", "0.0896"), encoding="utf-8")
            with patch.object(qbx, "SAMPLE", p), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    qbx.main([])
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                qbx.main(["--csv", str(p), "--json"])
            self.assertEqual(json.loads(output.getvalue())["source"], "custom CSV")


if __name__ == "__main__":
    unittest.main()
