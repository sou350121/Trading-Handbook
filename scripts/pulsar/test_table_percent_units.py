import json
from pathlib import Path
import unittest

from _source_markdown import numeric_source_text


class TableUnitsTests(unittest.TestCase):
    def source(self, table):
        return numeric_source_text({'body': table, 'source_kind': 'fulltext-html', 'extraction_version': 6})

    def test_explicit_aligned_units_preserve_signed_values(self):
        text = self.source('Strategy\tReturn\tSharpe\tMDD\n(%)\tRatio\t(%)\nA\t5.32\t0.30\t-13.07\nB\t3.68\t0.08\t-3.24\n\n')
        self.assertIn('\n-3.24%', text)
        self.assertIn('\n5.32%', text)
        self.assertNotIn('\n0.30%', text)
        self.assertNotIn('\n3.24%', text)

    def test_no_unit_does_not_invent_percent(self):
        self.assertNotIn('3.24%', self.source('Strategy\tMDD\tSharpe\nA\t3.24\t0.2\nB\t2.00\t0.3\n'))

    def test_ambiguous_column_count_rejects_table(self):
        self.assertNotIn('3.24%', self.source('Strategy\tMDD\tSharpe\n(%)\nA\t3.24\t0.2\nB\t2.00\t0.3\n'))

    def test_bad_row_cannot_shift_units(self):
        self.assertNotIn('3.24%', self.source('Strategy\tMDD\tSharpe\n(%)\tRatio\nA\t3.24\t0.2\nB\t2.00\t0.3\textra\n'))

    def test_unrecognized_unit_is_not_a_percent(self):
        self.assertNotIn('3.24%', self.source('Strategy\tMDD\tSharpe\nUSD\tRatio\nA\t3.24\t0.2\nB\t2.00\t0.3\n'))

    def test_one_row_is_insufficient_table_structure(self):
        self.assertNotIn('3.24%', self.source('Strategy\tMDD\tSharpe\n(%)\tRatio\nA\t3.24\t0.2\n'))

    def test_plain_text_without_html_provenance_stays_literal(self):
        body = 'Strategy\tMDD\tSharpe\n(%)\tRatio\nA\t3.24\t0.2\nB\t2.00\t0.3\n'
        self.assertEqual(numeric_source_text({'body': body}), body)


if __name__ == '__main__':
    unittest.main()
