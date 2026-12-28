import unittest
import distill_pass_b as p
from _source_markdown import numeric_source_text


class DerivedValues(unittest.TestCase):
    header = '| 市場 | Metric | 前SOTA | 本方法 | Δ |\n| --- | --- | --- | --- | --- |\n'

    def test_no_inferred_operand(self):
        for a in ['.471', '0.584 (C=1.0)', '0.60 (2020)', '未披露']:
            base = '| A | F1 | ' + a + ' | 0.789 |'
            self.assertEqual(p.omit_ambiguous_deltas(self.header + base + ' +0.318 |\n'),
                             self.header + base + ' — |\n')

    def test_keep_unambiguous_and_unrelated(self):
        for text in [self.header+'| A | F1 | 0.471 | 0.789 | +0.318 |\n',
                     self.header+'| A | F1 | .471 | .789 | +0.318 (source) |\n',
                     '| A | F1 | .471 | .789 | +0.318 |\n',
                     '~~~\n'+self.header+'| A | F1 | .471 | .789 | +0.318 |\n~~~\n']:
            self.assertEqual(p.omit_ambiguous_deltas(text), text)

    def test_annotated_benchmark_column(self):
        header = self.header.replace('前SOTA', '前SOTA（＝ML 基線）').replace('本方法', '本方法（＝零樣本 LLM）')
        row = '| Tier I | ROC-AUC | XGBoost 0.834 | Claude Sonnet 4.6 0.804 | −0.030 |\n'
        self.assertEqual(p.omit_ambiguous_deltas(header + row), header + row.replace('−0.030', '—'))
        for unchanged in (header.replace('本方法（＝零樣本 LLM）', '本方法以外') + row,
                          header + row.replace('Claude Sonnet 4.6 ', 'Claude Sonnet '),
                          header + row.replace('−0.030', '−0.030 (source)')):
            self.assertEqual(p.omit_ambiguous_deltas(unchanged), unchanged)

    def test_literal_group(self):
        raw = dict(source_kind='fulltext-html',extraction_version=6,body='a +1{,}126.2 and −1{,}147.3%')
        self.assertIn('+1,126.2 and −1,147.3%', numeric_source_text(raw))
        self.assertIn('{,}', raw['body'])
        for s in ['1{,}12.3','1{,}1234.5','0{,}123.4','1{,}234', 'X1{,}123.4', '1{,}123.4e3']:
            self.assertIn(s,numeric_source_text(dict(raw,body=s)))

    def test_units_apply_only_to_explicit_rows(self):
        body = 'Window\tA\tB\nReturn (% a year)\t14.25\t10.49\nVolatility (% a year)\t2.40\t1.53\nSharpe\t5.93\t6.84'
        visible = lambda b:numeric_source_text(dict(body=b,source_kind='fulltext-html',extraction_version=6))
        self.assertIn('14.25%',visible(body))
        self.assertIn('2.40%',visible(body))
        self.assertNotIn('5.93%',visible(body))
        for a,b in [('Return (% a year)','Return'),('2.40','2.40 (t=5)'),('\t10.49',''),
                    ('Volatility','Return'),('Window\tA\tB','Window\tA\tA')]:
            self.assertNotIn('14.25%',visible(body.replace(a,b)))
