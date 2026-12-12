"""Offline regressions through the real HTTP decoder, reviewer and source transaction."""
import contextlib
import datetime as dt
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import _deepseek
import _health
import _nber
import fetch_article
import distill_pass_a as pa
import distill_pass_b as pb
import practitioner_radar as radar
import test_review_resume as review_fixtures
import test_classification_repair as classification_fixtures


PRO = 'deepseek-v4-pro'


class PassAContent(unittest.TestCase):
    @staticmethod
    def envelope(content, reason='stop'):
        body = {'choices': [{'finish_reason': reason, 'message': {'content': content}}]}
        response = io.BytesIO(json.dumps(body).encode())
        response.status = 200
        return response

    def classify(self, first, second=None, model=PRO):
        good = json.dumps(classification_fixtures.ClassificationRepair().valid())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'raw.json'
            source.write_text(json.dumps(dict(msgid='sample', pos=1, title='Test', url='https://example.org',
                                              chars=350, body='source ' * 50)))
            opener = Mock()
            opener.open.side_effect = [first, second or self.envelope(good)]
            with patch.dict(os.environ, {'TRADING_DEEPSEEK_REPAIR_MODEL': model, 'TRADING_DEEPSEEK_BATCH': ''}), \
                 patch.object(_deepseek, '_paused', set(), create=True), \
                 patch.object(_deepseek, '_key', return_value='fixture'), \
                 patch.object(_deepseek, 'deepseek_opener', return_value=opener), \
                 patch.object(pa, 'OUT', root), patch.object(pa, '_stats', dict(ok=0, fail=0, skip=0)), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                pa.do_one(source)
            requests = [json.loads(call.args[0].data)['model'] for call in opener.open.call_args_list]
            return requests, (root / 'sample.json').exists()

    def test_only_invalid_stopped_inner_json_gets_one_configured_repair(self):
        self.assertEqual(self.classify(self.envelope('{"zone":')), ([_deepseek.MODEL, PRO], True))
        self.assertEqual(self.classify(self.envelope('{'), self.envelope('{')), ([_deepseek.MODEL, PRO], False))
        self.assertEqual(self.classify(self.envelope('{'), model=''), ([_deepseek.MODEL], False))

    def test_http_402_envelope_json_and_incomplete_are_never_schema_repaired(self):
        for first in (HTTPError('https://example.org', 402, 'fixture', {}, None),
                      io.BytesIO(b'{'), self.envelope('{', 'length'), self.envelope('')):
            with self.subTest(first=type(first).__name__):
                self.assertEqual(self.classify(first), ([_deepseek.MODEL], False))


class BatchBilling(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.dict(os.environ, {'TRADING_DEEPSEEK_BATCH': 'a' * 32}))
        stack.enter_context(patch.object(_deepseek, '_paused', set(), create=True))
        stack.enter_context(patch.object(_deepseek, 'BILLING_DIR', self.root, create=True))
        stack.enter_context(patch.object(_deepseek, '_key', return_value='fixture'))
        self.opener = Mock()
        stack.enter_context(patch.object(_deepseek, 'deepseek_opener', return_value=self.opener))
        self.stderr = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

    @staticmethod
    def error(code):
        return HTTPError('https://example.org', code, 'private-body-sentinel', {}, None)

    def test_one_real_http_402_stops_sibling_processes_but_not_next_batch(self):
        self.opener.open.side_effect = [self.error(402), PassAContent.envelope('ok')]
        with self.assertRaisesRegex(RuntimeError, 'deepseek_http_402'):
            _deepseek.ask('fixture')
        # A different subprocess has no in-memory record.
        with patch.object(_deepseek, '_paused', set(), create=True):
            with self.assertRaisesRegex(RuntimeError, 'deferred_after_402'):
                _deepseek.ask('fixture', model=PRO)
        self.assertEqual(self.opener.open.call_count, 1)
        self.assertEqual(self.stderr.getvalue().count('DEEPSEEK_CALL '), 1)
        self.assertFalse(_deepseek.billing_paused('fetch'))
        self.assertNotIn('private-body-sentinel', self.stderr.getvalue())
        with patch.dict(os.environ, {'TRADING_DEEPSEEK_BATCH': 'b' * 32}):
            self.assertEqual(_deepseek.ask('fixture'), 'ok')

    def test_fetch_does_not_count_suppressed_http_and_does_not_block_chat(self):
        article = {'msgid': 'fixture', 'itemidx': '1', 'url': 'https://example.org'}
        with patch.object(fetch_article, 'official_album_evidence', return_value={}), \
             patch.object(fetch_article, '_fetch_attempted', set()), patch.object(fetch_article, '_fetch_calls', 0), \
             patch.object(fetch_article.urllib.request, 'urlopen', side_effect=self.error(402)) as opened:
            with self.assertRaisesRegex(RuntimeError, 'deepseek_fetch_http_402'):
                fetch_article.fetch_markdown(article)
            with self.assertRaisesRegex(RuntimeError, 'deferred_after_402'):
                fetch_article.fetch_markdown(dict(article, msgid='other'))
            self.assertEqual(fetch_article._fetch_calls, 1)
            self.assertEqual(opened.call_count, 1)
        self.assertFalse(_deepseek.billing_paused('chat'))

    def test_auth_timeout_and_rate_limit_do_not_set_a_balance_pause(self):
        for error in [self.error(401), self.error(403), self.error(429), TimeoutError()]:
            self.opener.open.side_effect = [error, PassAContent.envelope('ok')]
            with self.assertRaises(RuntimeError):
                _deepseek.ask('fixture', retries=1)
            self.assertEqual(_deepseek.ask('fixture', retries=1), 'ok')

    @unittest.skipUnless(os.name == 'posix', 'production batch lock requires Linux')
    def test_locked_runner_propagates_pause_across_real_children_and_renews_next_batch(self):
        r = review_fixtures.runner
        (self.root / 'data').mkdir()
        script_dir = Path(_deepseek.__file__).parent
        batches = []
        def process(*_):
            batches.append(os.environ['TRADING_DEEPSEEK_BATCH'])
            lines = ("import pathlib,sys,_deepseek as d; d.BILLING_DIR=pathlib.Path(sys.argv[1]); "
                     "assert d.billing_paused('chat') is False; d.pause_after_402('chat')",
                     "import pathlib,sys,_deepseek as d; d.BILLING_DIR=pathlib.Path(sys.argv[1]); "
                     "assert d.billing_paused('chat') and not d.billing_paused('fetch')")
            for code in lines:
                subprocess.run([sys.executable, '-c', code, str(self.root)], cwd=script_dir, check=True, timeout=10)
            return ['distill_pass_b.py']
        with patch.object(r, 'ROOT', self.root), patch.object(r, 'process', side_effect=process), \
             patch.object(r, 'git', return_value='a' * 40), patch.object(r, 'code_digest', return_value='b' * 64), \
             patch.object(sys, 'argv', ['runner', '--job', 'daily', '--publish']), contextlib.redirect_stdout(io.StringIO()):
            for _ in range(2):
                self.assertEqual(r.main(), 2)
                receipt = json.loads((self.root / 'data/health/pipeline-daily.json').read_bytes())
                self.assertEqual(receipt['deferred_after_402'], ['chat'])
                self.assertEqual(receipt['status'], 'partial')
        self.assertEqual(len(set(batches)), 2)


class PassBRoute(unittest.TestCase):
    def setUp(self):
        self.case = review_fixtures.ReviewResume()
        self.addCleanup(self.case.doCleanups)
        self.case.setUp()
        self.env = patch.dict(os.environ, {'TRADING_DEEPSEEK_REPAIR_MODEL': PRO})
        self.env.start()
        self.addCleanup(self.env.stop)

    def interrupt_second(self):
        c = self.case
        first = Mock(return_value='{"passed":false,"issues":["condition omitted"]}')
        writer = Mock(side_effect=[c.md, c.md + '\nRevised text.', RuntimeError('deepseek_network_error')])
        c.run_writer(first, writer)
        self.assertEqual([call.kwargs.get('model') for call in writer.call_args_list], [None, PRO, PRO])
        self.assertEqual(first.call_count, 1)
        self.assertFalse(c.out.exists())
        return pb.load_draft_checkpoint(c.checkpoint, c.fingerprint())

    def test_second_review_resumes_pro_exactly_once_and_validates_output(self):
        pending = self.interrupt_second()
        primary, pro = Mock(), Mock(return_value='{"passed":true,"issues":[]}')
        self.case.run_writer(primary, pro)
        primary.assert_not_called()
        self.assertEqual(pro.call_count, 1)
        self.assertEqual(pro.call_args.kwargs['model'], PRO)
        self.assertEqual(pro.call_args.kwargs['timeout'], 300)
        self.assertEqual(json.loads(pro.call_args.args[0])['draft'], pending)
        self.assertEqual(self.case.out.read_bytes(), pending.encode())
        review_fixtures.runner.validate_outputs([self.case.name])

    def test_second_review_rejected_cannot_issue_a_third_draft(self):
        self.interrupt_second()
        rejected = '{"passed":false,"issues":["still wrong"]}'
        primary, pro = Mock(return_value=rejected), Mock(return_value=rejected)
        self.case.run_writer(primary, pro)
        primary.assert_not_called()
        self.assertEqual(pro.call_count, 1)
        self.assertEqual(pro.call_args.kwargs['model'], PRO)
        self.assertFalse(self.case.out.exists())
        self.assertFalse(self.case.checkpoint.exists())

    def test_route_change_cannot_restart_or_downgrade(self):
        self.interrupt_second()
        before = self.case.checkpoint.read_bytes()
        primary, pro = Mock(), Mock()
        with patch.dict(os.environ, {'TRADING_DEEPSEEK_REPAIR_MODEL': ''}):
            self.case.run_writer(primary, pro)
        primary.assert_not_called()
        pro.assert_not_called()
        self.assertEqual(self.case.checkpoint.read_bytes(), before)

    def test_unproven_legacy_or_damaged_route_is_not_a_new_attempt(self):
        self.interrupt_second()
        record = json.loads(self.case.checkpoint.read_bytes())
        for broken in ({k: record[k] for k in ('draft', 'source', 'sha256')},
                       dict(record, attempt=1), dict(record, draft='changed')):
            self.case.checkpoint.write_text(json.dumps(broken))
            primary, pro = Mock(), Mock()
            self.case.run_writer(primary, pro)
            primary.assert_not_called()
            pro.assert_not_called()
            self.assertEqual(json.loads(self.case.checkpoint.read_bytes()), broken)


class OfficialAuthors(unittest.TestCase):
    def test_full_snapshot_requires_both_nonempty_matching_authors(self):
        ref = b'paper\tauthor\ttitle\tissue_date\tdoi\n' + b''.join(
            f'w{i}\tAuthor\tSample {i}\t2000-01-01\tdoi{i}\n'.encode() for i in range(10000, 20000))
        dates = b'paper\tissue_date\n' + b''.join(
            f'w{i}\t2000-01-01\n'.encode() for i in range(10000, 20000))
        for suffix, reason in [(' -- by Author', None), ('', 'nber_rss_author_missing'),
                               (' -- by ...', 'nber_rss_author_missing'), (' -- by Other', 'nber_rss_author_mismatch')]:
            xml = (f'<rss><channel><item><link>https://www.nber.org/papers/w10000</link>'
                   f'<title>Sample 10000{suffix}</title></item></channel></rss>').encode()
            with self.subTest(suffix=suffix), patch.object(_nber, 'get', side_effect=[ref, dates, xml]):
                if reason is None:
                    self.assertEqual(_nber.fetch({'id': 'nber', 'name': 'NBER'}, 8)[1]['rss_identities_verified'], 1)
                else:
                    with self.assertRaises(_nber.SourceFailure) as caught:
                        _nber.fetch({'id': 'nber', 'name': 'NBER'}, 8)
                    self.assertEqual(caught.exception.receipt['reason'], reason)


class RadarContinuity(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.data = data = root / 'data'
        (data / 'health').mkdir(parents=True)
        self.out = root / 'radar/practitioner'
        self.seen, self.state = data / 'radar_prac_seen.json', data / 'radar_prac_state.json'
        self.feeds = data / 'feeds.json'
        self.feeds.write_text(json.dumps([{'id': 'nber', 'name': 'NBER', 'url': _nber.RSS}]))
        self.calls = []
        self.windows = []
        self.status = 'ok'
        self.rows = [dict(feed_id='nber', feed_name='NBER', link=f'https://www.nber.org/papers/w{10000+i}',
                          title=str(i), date='2026-12-05', metadata_sha256='catalog-a') for i in range(1, 302)]
        for obj, name, value in [(_health, 'ROOT', root), (radar, 'ROOT', root),
                                 (radar, 'DATA', data), (radar, 'OUT_DIR', self.out),
                                 (radar, 'SEEN_FILE', self.seen), (radar, 'STATE_FILE', self.state),
                                 (radar, 'FEEDS_FILE', self.feeds), (radar, 'fetch_feed', self.fetch),
                                 (radar, 'classify', self.classify)]:
            stack.enter_context(patch.object(obj, name, value))
        self.today = dt.date(2026, 12, 12)
        fixture = self
        class Clock(dt.date):
            @classmethod
            def today(cls):
                return fixture.today
        stack.enter_context(patch.object(radar.dt, 'date', Clock))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def fetch(self, feed, days):
        self.windows.append((feed['id'], days))
        return (self.rows if self.status == 'ok' else []), self.status

    def classify(self, item):
        self.calls.append(item['title'])
        return {'relevant': item['title'] != '2', 'zone': 'meta', 'must_read': False, 'one_liner_zh': 'verified'}

    def run_radar(self, cap=300, flags=()):
        argv = ['practitioner', '--cap', str(cap), '--allow-verified-partial', *flags]
        with patch.object(sys, 'argv', argv):
            return _health.run('practitioner', radar.main)

    def assert_invisible(self):
        self.assertFalse(self.seen.exists())
        self.assertFalse(self.state.exists())
        self.assertFalse(list(self.out.glob('*.md')))

    def test_301_is_300_plus_one_and_irrelevant_stays_private_until_complete(self):
        self.assertEqual(self.run_radar(), 1)
        self.assertEqual(len(self.calls), 300)
        self.assert_invisible()
        self.assertEqual(self.run_radar(), 0)
        self.assertEqual(self.calls, [str(i) for i in range(1, 302)])
        self.assertEqual(len(json.loads(self.seen.read_text())), 301)
        self.assertEqual(len(json.loads(self.state.read_text())['2026-W50']), 300)
        self.assertEqual(self.run_radar(), 0)
        self.assertEqual(len(self.calls), 301)

    def test_only_changed_item_reclassified_even_if_catalog_digest_changes(self):
        self.rows = self.rows[:4]
        self.assertEqual(self.run_radar(cap=3), 1)
        self.rows = [dict(r, metadata_sha256='catalog-b') for r in self.rows]
        self.rows[0]['title'] = 'Corrected'
        self.assertEqual(self.run_radar(cap=3), 0)
        self.assertEqual(self.calls, ['1', '2', '3', 'Corrected', '4'])
        rows = json.loads(self.state.read_text())['2026-W50']
        self.assertTrue(all(r['metadata_sha256'] == 'catalog-b' for r in rows))

    def test_outage_across_weeks_keeps_unfinished_window_and_prior_classifications(self):
        self.rows = self.rows[:3]
        (self.data / 'health/nber-provenance.json').write_text(json.dumps(
            {'window_start': '2026-11-27', 'window_end': '2026-12-05', 'working_papers': 36110}))
        self.status = 'fetch-fail'
        self.assertEqual(self.run_radar(), 1)
        self.today = dt.date(2026, 12, 26)
        self.status = 'ok'
        self.assertEqual(self.run_radar(cap=2), 1)
        self.assert_invisible()
        self.assertGreaterEqual(self.windows[-1][1], 21)
        self.today = dt.date(2027, 1, 2)
        self.status = 'fetch-fail'
        self.assertEqual(self.run_radar(), 1)
        self.assert_invisible()
        self.status = 'ok'
        self.assertEqual(self.run_radar(), 0)
        self.assertGreaterEqual(self.windows[-1][1], 28)
        self.assertEqual(self.calls, ['1', '2', '3'])

    def test_cancelled_classification_is_private_and_resumes_without_double_charge(self):
        self.rows = self.rows[:3]
        def stop(item):
            if item['title'] == '2':
                raise _health.SourceCancelled()
            return self.classify(item)
        with patch.object(radar, 'classify', side_effect=stop):
            self.assertEqual(self.run_radar(), 143)
        self.assert_invisible()
        self.assertEqual(self.run_radar(), 0)
        self.assertEqual(self.calls, ['1', '2', '3'])

    def test_late_failure_rolls_back_coverage_and_retains_private_work(self):
        self.rows = self.rows[:2]
        with patch.object(radar, 'render_overview', side_effect=ValueError('offline')):
            self.assertEqual(self.run_radar(), 1)
        self.assert_invisible()
        self.today = dt.date(2026, 12, 26)
        self.assertEqual(self.run_radar(), 0)
        self.assertGreaterEqual(self.windows[-1][1], 22)
        self.assertEqual(self.calls, ['1', '2'])

    def test_official_catalog_cannot_silently_drop_a_pending_identity(self):
        self.rows = self.rows[:2]
        self.assertEqual(self.run_radar(cap=1), 1)
        original = self.rows
        self.rows = original[1:]
        self.assertEqual(self.run_radar(), 1)
        self.assert_invisible()
        self.assertEqual(self.calls, ['1'])
        self.rows = original
        self.assertEqual(self.run_radar(), 0)
        self.assertEqual(self.calls, ['1', '2'])

    def test_rolling_feed_keeps_original_snapshot_and_dates_across_weeks(self):
        self.feeds.write_text(json.dumps([{'id': 'rss', 'name': 'RSS', 'url': 'https://example.org/rss'}]))
        self.rows = [dict(r, feed_id='rss', feed_name='RSS') for r in self.rows[:3]]
        self.assertEqual(self.run_radar(cap=2), 1)
        self.today = dt.date(2026, 12, 26)
        self.rows = []
        self.assertEqual(self.run_radar(), 0)
        self.assertEqual(self.calls, ['1', '2', '3'])
        kept = json.loads(self.state.read_bytes())['2026-W52']
        self.assertEqual([r['date'] for r in kept], ['2026-12-05', '2026-12-05'])

    def test_skipped_week_after_complete_feed_reopens_from_last_covered_day(self):
        self.rows = self.rows[:1]
        self.assertEqual(self.run_radar(), 0)
        self.today = dt.date(2027, 1, 2)
        self.assertEqual(self.run_radar(), 0)
        self.assertEqual(self.windows[-1], ('nber', 21))
        self.assertEqual(self.calls, ['1'])

    def test_changed_policy_invalidates_cache_and_dry_run_does_not_commit(self):
        self.rows = self.rows[:2]
        self.assertEqual(self.run_radar(cap=1), 1)
        with patch.object(radar, 'CLASSIFY_SYSTEM', 'changed policy'):
            self.assertEqual(self.run_radar(flags=['--dry-run']), 0)
            self.assert_invisible()
            self.assertEqual(self.run_radar(), 0)
        self.assertEqual(self.calls, ['1', '1', '2', '1', '2'])


if __name__ == '__main__':
    unittest.main()
