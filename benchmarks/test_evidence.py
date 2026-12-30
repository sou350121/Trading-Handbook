"""Verify the reader-facing scenarios from known source counts and accounting identities."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import evidence


class EvidenceIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = evidence.PAGE.read_text(encoding='utf-8')
        cls.saved = evidence.split_page(cls.text)[1]

    def test_recompute_every_preset(self):
        self.assertEqual(evidence.compute(), self.saved)
        self.assertEqual([len(v) for v in self.saved.values()], [4, 4, 4])
        commands = {r['command'] for rows in self.saved.values() for r in rows}
        self.assertEqual(len(commands), 12)

    def test_symmetric_forecast_baselines(self):
        a, first_two, long_nasdaq, long_sp = self.saved['baserate']
        self.assertAlmostEqual(a['model_accuracy'], (41/66 + 31/69 + 27/72)/3)
        self.assertAlmostEqual(a['always_down_accuracy'], (24/66 + 35/69 + 57/72)/3)
        self.assertLess(a['always_up_accuracy'], a['model_accuracy'])
        self.assertLess(a['model_accuracy'], a['always_down_accuracy'])
        self.assertEqual(first_two['omitted_folds'], [2])
        self.assertEqual(first_two['n_windows'], 135)
        self.assertAlmostEqual(first_two['excess_accuracy'], (-1/66 - 3/69)/2)
        for result in (long_nasdaq, long_sp):
            self.assertTrue(all(row['excess_accuracy'] < 0 for row in result['folds']))

    def test_separate_dating_from_intervention(self):
        rows = self.saved['dating']
        for row in rows:
            self.assertEqual(sum(row[k] for k in ('correct_year_n', 'wrong_year_n', 'undated_year_n')),
                             row['sample_n'])
        self.assertAlmostEqual(rows[0]['year_gap_pp'], 30.8)
        self.assertLess(rows[2]['year_gap_ci95_pp'][0], 0)
        self.assertGreater(rows[2]['following_ci95_pp'][0], 0)
        for r in rows[:3]:
            self.assertIsNone(r['date_change_rate_pct'])
            self.assertEqual(r['data_status'], 'paper_rounded_aggregate_transcription')
        self.assertEqual(rows[3]['data_status'], 'constructed_counterexample_not_paper')
        self.assertEqual([rows[3][k] for k in ('year_gap_pp','following_pp','date_change_rate_pct')], [30,0,0])

    def test_relative_and_absolute_risk_are_different(self):
        base, all_satellite, core95, shock = self.saved['trust']
        self.assertEqual((base['observations'],base['peak'],base['trough'],base['worst_relative_date']),
                         (2166, '2020-02-11', '2020-03-20', '2025-09-09'))
        self.assertAlmostEqual(base['max_drawdown_pct'], 100*(1-.9420444822985242/1.5014951997959918))
        short = 'worst_relative_shortfall_bps'
        self.assertAlmostEqual(all_satellite[short], 5 * base[short])
        self.assertAlmostEqual(core95[short], base[short]/4)
        self.assertAlmostEqual(base[short], shock[short])
        self.assertGreater(shock['max_drawdown_pct'], 60)
        for row in self.saved['trust']:
            self.assertEqual(len(row['months']),104)
            magnitudes = dict(row['months'])
            self.assertEqual(len(magnitudes),104)
            self.assertAlmostEqual(magnitudes[row['trough'][:7]], row['max_drawdown_pct'], places=5)
            self.assertLessEqual(max(magnitudes.values()), 70)

    def test_reject_stale_duplicate_and_avoid_overwrite(self):
        with self.assertRaises(ValueError):
            evidence.split_page(self.text + self.text)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'test.html'
            output.write_text('keep', encoding='utf-8')
            with patch.object(evidence,'compute',return_value={}), contextlib.redirect_stderr(io.StringIO()):
                for argv in ([],['--html',str(output)]):
                    with self.assertRaises(SystemExit) as status:
                        evidence.main(argv)
                    self.assertEqual(status.exception.code,2)
            self.assertEqual(output.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
