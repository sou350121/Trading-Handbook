import unittest
from arxiv_dissect import html_to_text
from test_math_percent import source, validate

def table(rows):
    return '<table>' + ''.join('<tr>' + ''.join('<td>'+v+'</td>' for v in row) + '</tr>' for row in rows) + '</table>'

SIMPLE=[['Training','Cal','Return (%)','Cash (%)','Cells'],
        ['Chance','<math alttext="C"><mi>C</mi></math>','1.91','79.53','5/8'],
        ['Task','None','-1.02','89.95','8/8']]
GROUP=[['','Calm','Volatile'],['Bucket','#ag','A1','Used','#ag','A1','Used'],
       ['','','Only (%)','A2 (%)','','Only (%)','A2 (%)'],
       ['0–1M','2.37','9.9','42.9','2.44','11.6','40.4'],
       ['100M+','1.09','93.2','1.9','1.17','87.8','5.4']]

def raw(rows):
    return source(html_to_text('<p>Prior</p>'+table(rows)+'<p>After</p>'))

class ColumnEvidence(unittest.TestCase):
    def test_math_cell(self):
        record=raw(SIMPLE)
        self.assertIn('Chance\tC\t1.91\t79.53\t5/8',record['body'])
        with self.assertRaisesRegex(ValueError, 'unverified_empirical_number'):
            validate('Cash 79.53%.',record)
        validate('Cash (%) | 79.53',record)
    def test_two_groups(self):
        record=raw(GROUP)
        self.assertIn('\n\t\tOnly (%)\tA2 (%)\t\tOnly (%)',record['body'])
        with self.assertRaises(ValueError):
            validate('9.9%',record)
    def test_multiple_unverified_values(self):
        from _content_gate import UnsupportedNumbers
        with self.assertRaises(UnsupportedNumbers) as r:
            validate('Cash 79.53%, 79.53%, 88.95%, 1.91, −1.60',raw(SIMPLE))
        self.assertEqual(str(r.exception),'unverified_empirical_number:79.53%')
        self.assertEqual(r.exception.tokens, ('79.53%','88.95%','−1.60'))
    def test_bound(self):
        from _content_gate import UnsupportedNumbers
        with self.assertRaises(UnsupportedNumbers) as r:
            validate(' '.join(str(i)+'.123%' for i in range(100)),raw(GROUP))
        self.assertEqual(len(r.exception.tokens),32)
    def test_old_layout(self):
        d=raw(SIMPLE);d['extraction_version']=6
        with self.assertRaisesRegex(ValueError,'source_extraction_requires_refresh'):
            validate('Cash 79.53%.',d)
