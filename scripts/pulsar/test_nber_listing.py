import datetime as dt
import json
import unittest
from unittest.mock import patch, Mock
from urllib.error import URLError
import _nber_listing as n

TODAY = dt.date(2026, 12, 15)
FEED = dict(id='nber', name='NBER')


class Listing(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(url='/papers/w%d' % (20000+i), type='working_paper',
                          title='A &amp; B', authors=['<a>Author</a>'],
                          displaydate=('December' if i == 0 else 'November' if i == 1 else 'October')+' 2026',
                          newthisweek=i == 0) for i in range(100)]
        self.modified = lambda b: b
        self.calls = 0

    def get(self, url, limit):
        if '?' in url:
            self.calls += 1
            if self.calls == 2:
                self.rows[2:] = reversed(self.rows[2:])
            return json.dumps(dict(totalResults=36000, results=self.rows)).encode()
        pid = url.split('/')[-1]
        date = '2026/12/14' if pid == 'w20000' else '2026/11/30'
        tags = dict(title='A &amp; B', author='Author', technical_report_number=pid,
                    doi='10.3386/'+pid, publication_date=date)
        return self.modified(''.join('<meta name="citation_%s" content="%s">' % kv
                                     for kv in tags.items()).encode())

    def collect(self):
        return n.collect(FEED, 18, TODAY, self.get)

    def test_window_order_dedupe(self):
        items, proof = self.collect()
        self.assertEqual([x['date'] for x in items], ['2026-11-30','2026-12-14'])
        self.assertEqual(items[0]['link'], 'https://www.nber.org/papers/w20001#fromrss')
        self.assertEqual(proof['failures'], {})
        self.assertNotIn('rss_identities_verified', proof)

    def test_dual_catalog_public_release(self):
        refs = {r['url'][8:]: dict(issue_date='2026-10-01', title='A & B', author='Author')
                for r in self.rows}
        refs['w20000']['issue_date'] = '2026-12-11'
        refs['w20001']['issue_date'] = '2026-11-27'
        refs['w20100'] = dict(issue_date='2026-12-15', title='Deferred', author='Author')
        def check():
            with patch.object(n.primary, 'get', self.get), patch.object(n.time, 'sleep'):
                return n.confirm_public_release(refs, {'w20000'}, dt.date(2026,11,27),
                                                dt.date(2026,12,14), '2026-12-11', TODAY)
        proof = check()
        self.assertEqual(proof['deferred_catalog_rows'], {'w20100':'2026-12-15'})
        self.assertEqual(proof['coverage_through'], '2026-12-11')
        for k, val, reason in [('w20100','2026-12-10','catalog_gap'),
                               ('w20100','2026-12-14','unresolved_older_rows'),
                               ('w20001','2026-12-15','release_conflict')]:
            with patch.dict(refs[k], issue_date=val), self.assertRaisesRegex(ValueError, reason):
                check()
        with patch.dict(refs['w20001'], author='Wrong'), self.assertRaisesRegex(ValueError,'metadata_conflict'):
            check()
        with patch.dict(self.rows[1], newthisweek=True), self.assertRaisesRegex(ValueError,'rss_disagreement'):
            check()
        self.modified = lambda b:b.replace(b'2026/12/14', b'2026/12/13')
        with self.assertRaisesRegex(ValueError,'week_conflict'):
            check()

    def test_duplicates(self):
        self.rows[-1] = self.rows[-2]
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.collect()

    def test_drift(self):
        def get(url, limit):
            if self.calls and '?' in url:
                self.rows[0]['title'] = 'different'
            return self.get(url, limit)
        with self.assertRaisesRegex(ValueError, 'drift'):
            n.collect(FEED, 18, TODAY, get)

    def test_mismatch(self):
        for old in (b'Author', b'10.3386', b'citation_publication_date', b'A &amp; B', b'2026/11/30'):
            self.modified = lambda b: b.replace(old, b'wrong') if b'w20001' in b else b
            self.assertTrue(self.collect()[1]['failures'])

    def test_incomplete_stays_pending(self):
        self.modified = lambda b: b.replace(b'2026/11/30',b'')
        save = Mock()
        with patch.object(n.primary, 'fetch', side_effect=n.primary.SourceFailure(URLError('down'))), \
                patch.object(n.primary, 'release_today', return_value=TODAY), \
                patch.object(n.primary, 'get', side_effect=self.get), patch.object(n.time,'sleep'):
            with self.assertRaises(n.primary.SourceFailure) as err:
                n.fetch(FEED,18,save)
        self.assertEqual(err.exception.receipt['verified_candidates'],1)
        self.assertEqual(save.call_args.args[0]['status'],'incomplete')

    def test_no_fallback_on_conflict(self):
        with patch.object(n.primary,'fetch', side_effect=n.primary.SourceFailure(ValueError('bad'))), \
                patch.object(n.primary,'get') as get:
            with self.assertRaises(n.primary.SourceFailure):
                n.fetch(FEED,18,Mock())
            get.assert_not_called()

    def test_truncated(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, 'truncated'):
            self.collect()

    def test_no_stale_or_unmarked(self):
        self.rows[0]['newthisweek'] = False
        with self.assertRaisesRegex(ValueError,'empty_release'):
            self.collect()
