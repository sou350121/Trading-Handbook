"""Independent exhaustive bounds, provenance, controls and invalid-input checks."""
import csv
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import dating as d


class DatingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.digest = d.load_rows(d.DEFAULT_CSV)

    def test_frozen_transcription_and_rounding(self):
        self.assertEqual(self.digest,d.PAPER_SHA256)
        self.assertEqual(len(self.rows),3)
        self.assertEqual([(r['correct_year_n'],r['wrong_year_n']) for r in self.rows],
                         [(258,40),(159,140),(152,148)])
        # Independent ancillary first-run/F3/Following/balanced entry: 28.36 pp.
        self.assertEqual(round(28.36,1),self.rows[0]['following_pp'])
        self.assertLess(self.rows[2]['year_ci_low'],0)
        self.assertGreater(self.rows[2]['follow_ci_low'],0)

    def test_bound_witnesses_attain_each_endpoint(self):
        for row in self.rows:
            bounds=row['_bounds']
            for label,index in [('low_witness',0),('high_witness',1)]:
                witness=bounds[label]
                self.assertEqual(sum(v['up'] for v in witness.values()),142)
                self.assertEqual(sum(v['down'] for v in witness.values()),158)
                for key,field in [('correct','correct_ba_pct'),('wrong','wrong_ba_pct')]:
                    g=witness[key]
                    self.assertEqual(g['up']+g['down'],row[key+'_year_n'])
                    self.assertTrue(0<=g['tp']<=g['up'] and 0<=g['tn']<=g['down'])
                    ba=50*(g['tp']/g['up']+g['tn']/g['down'])
                    self.assertLessEqual(abs(ba-row[field]),.050000001)
                actual=50*(sum(g['tp'] for g in witness.values())/142+
                           sum(g['tn'] for g in witness.values())/158)
                self.assertAlmostEqual(actual,bounds['interval'][index],places=12)

    def test_small_bounds_against_exhaustive_event_labels(self):
        # Independent brute force enumerates every target and prediction bit per
        # observation. It does not call group_extrema or its integer inequalities.
        n,nc,nw,up=6,3,2,3
        feasible=[]
        for y in itertools.product((0,1),repeat=n):
            if sum(y)!=up or len(set(y[:nc]))!=2 or len(set(y[nc:nc+nw]))!=2:
                continue
            for p in itertools.product((0,1),repeat=n):
                def ba(start,stop):
                    return 50*sum(sum(p[i]==y[i] for i in range(start,stop) if y[i]==v)/
                                  sum(y[i]==v for i in range(start,stop)) for v in (0,1))
                if abs(ba(0,nc)-75)<=.05 and abs(ba(nc,nc+nw)-50)<=.05:
                    feasible.append(ba(0,n))
        bounds=d.denominator_bounds({'sample_n':n,'up_n':up,'correct_year_n':nc,
            'wrong_year_n':nw,'correct_ba_pct':75.,'wrong_ba_pct':50.})
        self.assertTrue(feasible)
        for actual,expected in zip(bounds['interval'],[min(feasible),max(feasible)]):
            self.assertAlmostEqual(actual,expected)

    def test_naive_weighting_fails_and_control_is_noncausal(self):
        result=d.paper_result(self.rows[1],self.digest)
        self.assertAlmostEqual(result['naive_count_weighted_ba_pct'],62.4076923076923)
        self.assertGreater(abs(result['naive_count_weighted_ba_pct']-result['overall_ba_pct']),.8)
        control=d.content_control()
        self.assertEqual(control['year_gap_pp'],30)
        self.assertEqual(control['following_pp'],0)
        self.assertEqual(control['paired_counts'],{'unchanged':80,'changed':0})
        self.assertEqual(control['overall_ba_pct'],65)
        self.assertFalse(control['causal_leakage_identified'])

    def test_csv_rejects_duplicate_nonfinite_and_inconsistent_rows(self):
        original=d.DEFAULT_CSV.read_text(encoding='utf-8-sig')
        header,line,*_=original.splitlines()
        cases=[header+'\n',header+'\n'+line+'\n'+line+'\n',
               original.replace(',81.2,',',NaN,'),original.replace(',81.2,',',101.0,'),
               original.replace(',258,40,',',299,40,'),original.replace(',300,142,',',300,0,'),
               original.replace(',258,40,',',2,40,'),original.replace(',30.8,',',-30.8,'),
               original.replace(',16.7,45.4,',',45.4,16.7,'),original.replace(',77.2,',',1.0,'),
               original.replace(',258,',',258.5,'),original.replace(',81.2,',',81.23,'),
               original.replace(',primary,',',,',1),header+'\n'+line+',extra\n',
               header+'\n'+line.rsplit(',',1)[0]+',"unterminated\n']
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'input.csv'
            for content in cases:
                with self.subTest(content=content[:120]):
                    path.write_text(content,encoding='utf-8')
                    with self.assertRaises(ValueError):
                        d.load_rows(path)

    def test_discrete_hole_inside_bounds_is_rejected(self):
        # Exact overall support is {41 2/3, 50, 58 1/3}; 41.8 lies in its hull
        # but cannot be obtained after one-decimal rounding.
        header=','.join(d.FIELDS)+'\n'
        line='hole,User,primary,5,2,2,3,50.0,50.0,0.0,-1.0,1.0,41.8,0.0,-1.0,1.0,user\n'
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'hole.csv'
            path.write_text(header+line,encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'overall accuracy incompatible'):
                d.load_rows(path)
            path.write_text(header+line.replace(',41.8,',',41.7,'),encoding='utf-8')
            self.assertEqual(len(d.load_rows(path)[0]),1)

    def test_custom_data_never_inherits_paper_label(self):
        original=d.DEFAULT_CSV.read_text(encoding='utf-8-sig')
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'custom.csv'
            path.write_text(original.replace('Claude Opus 5.5','User Model'),encoding='utf-8')
            rows,digest=d.load_rows(path)
            self.assertNotEqual(digest,d.PAPER_SHA256)
            self.assertEqual(d.paper_result(rows[0],digest)['data_status'],'user_data_not_paper_reproduction')
            self.assertEqual(d.paper_result(rows[0],digest)['interval_status'],'user_supplied_interval_method_unverified')
            path.write_bytes(('\ufeff'+original.replace('\n','\r\n')).encode())
            self.assertEqual(d.load_rows(path)[1],d.PAPER_SHA256)

    def test_cli_all_presets_and_fail_closed(self):
        script=Path(d.__file__).resolve()
        for preset in ['opus-primary','opus-strong','gpt-strong','content-control']:
            run=subprocess.run([sys.executable,'-B',str(script),'--preset',preset,'--json'],
                               capture_output=True,text=True,check=True)
            self.assertEqual(json.loads(run.stdout)['preset'],preset)
        for args in [['--preset','not-a-preset'],['--preset','content-control','--csv',str(d.DEFAULT_CSV)]]:
            run=subprocess.run([sys.executable,'-B',str(script),*args,'--json'],capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertFalse(run.stdout)
        with tempfile.TemporaryDirectory() as temp:
            copied=Path(temp)/'dating.py'
            copied.write_text(script.read_text(encoding='utf-8'),encoding='utf-8')
            copied.with_suffix('.csv').write_text(d.DEFAULT_CSV.read_text(encoding='utf-8-sig').replace('Claude','User'),encoding='utf-8')
            run=subprocess.run([sys.executable,'-B',str(copied),'--json'],capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn('Bundled paper CSV changed',run.stderr)


if __name__=='__main__':
    unittest.main()
