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


REPAIR = 'deepseek-flash'


class PassAContent(unittest.TestCase):
    @staticmethod
    def envelope(content, reason='stop'):
        body = {'choices': [{'finish_reason': reason, 'message': {'content': content}}]}
        response = io.BytesIO(json.dumps(body).encode())
        response.status = 200
        return response

    def classify(self, first, second=None, model=REPAIR):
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
        self.assertEqual(self.classify(self.envelope('{"zone":')), ([_deepseek.MODEL, REPAIR], True))
        self.assertEqual(self.classify(self.envelope('{'), self.envelope('{')), ([_deepseek.MODEL, REPAIR], False))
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
                _deepseek.ask('fixture', model=REPAIR)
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
        self.env = patch.dict(os.environ, {'TRADING_DEEPSEEK_REPAIR_MODEL': REPAIR})
        self.env.start()
        self.addCleanup(self.env.stop)

    def interrupt_second(self):
        c = self.case
        first = Mock(return_value='{"passed":false,"issues":["condition omitted"]}')
        writer = Mock(side_effect=[c.md, c.md + '\nRevised text.', RuntimeError('deepseek_network_error')])
        c.run_writer(first, writer)
        self.assertEqual([call.kwargs.get('model') for call in writer.call_args_list], [None, REPAIR, REPAIR])
        self.assertEqual(first.call_count, 1)
        self.assertFalse(c.out.exists())
        return pb.load_draft_checkpoint(c.checkpoint, c.fingerprint())

    def test_second_review_resumes_flash_exactly_once_and_validates_output(self):
        pending = self.interrupt_second()
        primary, pro = Mock(), Mock(return_value='{"passed":true,"issues":[]}')
        self.case.run_writer(primary, pro)
        primary.assert_not_called()
        self.assertEqual(pro.call_count, 1)
        self.assertEqual(pro.call_args.kwargs['model'], REPAIR)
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
        self.assertEqual(pro.call_args.kwargs['model'], REPAIR)
        self.assertFalse(self.case.out.exists())
        self.assertFalse(self.case.checkpoint.exists())

    def test_legacy_draft_is_reviewed_once_only_by_flash(self):
        c = self.case
        c.md = pb.format_page(c.md,c.out)
        pb.save_draft_checkpoint(c.checkpoint,c.fingerprint(),c.md,attempt=2,model='deepseek-v4-pro')
        primary, repair = Mock(), Mock(return_value='{"passed":true,"issues":[]}')
        c.run_writer(primary,repair)
        primary.assert_not_called()
        self.assertEqual(repair.call_count,1)
        self.assertEqual(repair.call_args.kwargs['model'],'deepseek-flash')
        self.assertEqual(json.loads(repair.call_args.args[0])['draft'],c.md)
        self.assertEqual(c.out.read_bytes(),c.md.encode())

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
        # Use a current batch for this author-only check, with historical
        # records left in both TSV files to exercise the full-catalog gate.
        current = (dt.date.today() - dt.timedelta(days=1)).isoformat().encode()
        ref = ref.replace(b'2000-01-01', current, 1)
        dates = dates.replace(b'2000-01-01', current, 1)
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


class OfficialCalendar(unittest.TestCase):
    def documents(self, latest, published, rss=(10000,)):
        rows = {i: '2000-01-01' for i in range(10000, 20000)}
        rows[10000] = latest
        rows.update(published)
        ref = b'paper\tauthor\ttitle\tissue_date\tdoi\n' + b''.join(
            f'w{i}\tAuthor\tSample {i}\t{day}\tdoi{i}\n'.encode() for i,day in rows.items())
        dates = b'paper\tissue_date\n' + b''.join(f'w{i}\t{day}\n'.encode() for i,day in rows.items())
        xml = b'<rss><channel>' + b''.join(
            (f'<item><link>https://www.nber.org/papers/w{i}</link>'
             f'<title>Sample {i} -- by Author</title></item>').encode() for i in rss) + b'</channel></rss>'
        return ref, dates, xml

    def check(self, latest, published=None, rss=(10000,), today='2026-12-12', days=8):
        return _nber.reconcile(*self.documents(latest, published or {}, rss), days,
                               today=dt.date.fromisoformat(today))

    def test_matching_but_stale_catalog_and_rss_cannot_become_current_by_longer_lookback(self):
        for days in (8, 90):
            with self.assertRaisesRegex(ValueError, 'nber_release_currency_unverified'):
                self.check('2026-11-23', days=days)

    def test_new_catalog_batch_missing_from_rss_fails_even_with_old_identity_match(self):
        with self.assertRaisesRegex(ValueError, 'nber_rss_behind_catalog'):
            self.check('2026-11-23', {10001:'2026-12-07'})

    def test_rss_may_contain_only_a_sample_of_the_latest_batch(self):
        rows, proof = self.check('2026-12-07', {10001:'2026-12-07'})
        self.assertEqual(len(rows), 2)
        self.assertEqual(proof['rss_identities_verified'], 1)
        self.assertEqual(proof['latest_verified_issue_date'], '2026-12-07')

    def test_future_entries_do_not_displace_latest_released_batch(self):
        rows, proof = self.check('2026-12-07', {10001:'2026-12-07', 10002:'2026-12-14'}, (10000,10001))
        self.assertEqual([r['paper'] for r in rows], ['w10000','w10001'])
        self.assertEqual(proof['latest_catalog_issue_date'], '2026-12-07')
        self.assertEqual(proof['latest_verified_issue_date'], '2026-12-07')
        self.assertEqual(proof['window_end'], '2026-12-12')

    def test_early_week_rollover_and_delayed_holiday_release(self):
        for day in ('2026-12-07', '2026-12-08', '2026-12-09'):
            _, proof = self.check('2026-11-30', today=day)
            self.assertEqual(proof['latest_verified_issue_date'], '2026-11-30')
            self.assertEqual(proof['window_end'], day)
            self.assertEqual(proof['last_completed_monday'], '2026-11-30' if day.endswith('07') else '2026-12-07')
        _, proof = self.check('2026-12-08', today='2026-12-09')
        self.assertEqual(proof['latest_verified_issue_date'], '2026-12-08')

    def test_cross_year_window_and_historical_backfill_keep_actual_issue_dates(self):
        rows, proof = self.check('2027-01-05', {10001:'2026-12-15'}, today='2027-01-09', days=30)
        self.assertEqual([r['issue_date'] for r in rows], ['2026-12-15','2027-01-05'])
        self.assertEqual(proof['last_completed_monday'], '2027-01-04')
        self.assertEqual(proof['window_start'], '2026-12-10')

    def test_noncanonical_date_cannot_change_order_or_skip_future_filter(self):
        for day in ('20261207', '2026-W50-1', '2026-02-30'):
            with self.assertRaisesRegex(ValueError, 'publication_date_invalid'):
                self.check(day)

    def test_stale_source_only_marks_nber_incomplete_preserving_independent_feed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / 'data'
            health = data / 'health'; health.mkdir(parents=True)
            feeds = data / 'feeds.json'
            feeds.write_text(json.dumps([{'id':'nber','name':'NBER','url':_nber.RSS},
                                         {'id':'other','name':'Other','url':'https://example.org/rss'}]))
            proof = health / 'nber-provenance.json'
            proof.write_text('{"window_start":"2026-11-27","window_end":"2026-12-05"}')
            before = proof.read_bytes()
            out = root / 'radar/practitioner'
            seen, state = data / 'radar_prac_seen.json', data / 'radar_prac_state.json'
            original = radar.fetch_feed
            def fetch(feed, days):
                if feed['id']=='nber':
                    return original(feed, days)
                return [dict(feed_id='other',feed_name='Other',title='New independent item',
                             date='2026-12-11',link='https://example.org/item')], 'ok'
            class Date(dt.date):
                @classmethod
                def today(cls):
                    return cls(2026,12,12)
            result = dict(relevant=True,zone='meta',must_read=False,one_liner_zh='verified')
            with patch.object(dt,'date',Date), patch.object(_nber,'release_today',return_value=Date.today(),create=True), \
                 patch.object(_health,'ROOT',root), \
                 patch.multiple(radar, ROOT=root, DATA=data, SEEN_FILE=seen, STATE_FILE=state,
                                OUT_DIR=out, FEEDS_FILE=feeds, fetch_feed=fetch), \
                 patch.object(_nber,'get',side_effect=self.documents('2026-11-23',{})), \
                 patch.object(radar,'classify',return_value=result) as classifier, \
                 patch.object(sys,'argv',['radar','--allow-verified-partial']), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(_health.run('practitioner',radar.main), 2)
            self.assertEqual(proof.read_bytes(), before)
            self.assertEqual(classifier.call_count, 1)
            self.assertEqual(json.loads(seen.read_bytes()),[radar.link_hash('https://example.org/item')])
            failed = json.loads((health/'feed-nber.json').read_bytes())
            self.assertEqual(failed['reason'], 'nber_release_currency_unverified')
            self.assertEqual(failed['latest_verified_issue_date'], '2026-11-23')
            self.assertEqual(failed['latest_catalog_issue_date'], '2026-11-23')
            self.assertEqual(failed['calendar_as_of'], '2026-12-12')
            self.assertEqual(set(json.loads((data/'radar_prac_coverage_state.json').read_bytes())), {'other'})
            self.assertIn('New independent item',(out/'2026-W50.md').read_text())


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
