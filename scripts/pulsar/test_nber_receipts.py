import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
import xml.etree.ElementTree as ET

import _nber
import practitioner_radar as radar


class NberReceipts(unittest.TestCase):
    feed = {'id': 'nber', 'name': 'NBER'}

    def test_download_failure_identifies_exact_official_input(self):
        with patch.object(_nber, 'get', side_effect=URLError('private-response-sentinel')):
            with self.assertRaises(_nber.SourceFailure) as caught:
                _nber.fetch(self.feed, 14)
        receipt = caught.exception.receipt
        self.assertEqual(receipt['source_url'], _nber.REF)
        self.assertEqual(receipt['phase'], 'download')
        self.assertEqual(receipt['status'], 'unavailable')
        self.assertNotIn('private-response-sentinel', json.dumps(receipt))

    def test_second_input_failure_is_not_labeled_as_first(self):
        with patch.object(_nber, 'get', side_effect=[b'ref', TimeoutError('private-response-sentinel')]):
            with self.assertRaises(_nber.SourceFailure) as caught:
                _nber.fetch(self.feed, 14)
        self.assertEqual(caught.exception.receipt['source_url'], _nber.DATES)

    def test_third_input_failure_is_not_a_successful_empty_feed(self):
        with patch.object(_nber, 'get', side_effect=[b'ref', b'dates', URLError('failed')]):
            with self.assertRaises(_nber.SourceFailure) as caught:
                _nber.fetch(self.feed, 14)
        self.assertEqual(caught.exception.receipt['source_url'], _nber.RSS)

    def test_http_status_and_safe_reason_without_response_body(self):
        for code, status in [(503, 'unavailable'), (429, 'unavailable'), (403, 'verification_failed')]:
            error = HTTPError(_nber.REF, code, 'private-response-sentinel', {}, None)
            receipt = _nber.SourceFailure(error, _nber.REF).receipt
            self.assertEqual(receipt['http_status'], code)
            self.assertEqual(receipt['status'], status)
            self.assertNotIn('private-response-sentinel', json.dumps(receipt))

    def test_crosscheck_error_preserves_rejection_and_safe_code(self):
        with patch.object(_nber, 'get', return_value=b'x'), patch.object(
                _nber, 'reconcile', side_effect=ValueError('nber_rss_author_mismatch')):
            with self.assertRaises(_nber.SourceFailure) as caught:
                _nber.fetch(self.feed, 14)
        self.assertEqual(caught.exception.receipt['phase'], 'crosscheck')
        self.assertEqual(caught.exception.receipt['reason'], 'nber_rss_author_mismatch')
        self.assertEqual(caught.exception.receipt['status'], 'verification_failed')

    def test_invalid_xml_is_recorded_as_verification_failure(self):
        with patch.object(_nber, 'get', return_value=b'x'), patch.object(
                _nber, 'reconcile', side_effect=ET.ParseError('private-response-sentinel')):
            with self.assertRaises(_nber.SourceFailure) as caught:
                _nber.fetch(self.feed, 14)
        self.assertEqual(caught.exception.receipt['status'], 'verification_failed')
        self.assertNotIn('private-response-sentinel', json.dumps(caught.exception.receipt))

    def test_incomplete_snapshot_still_fails(self):
        with patch.object(_nber, 'get', return_value=b'x'), patch.object(
                _nber, 'reconcile', return_value=([], {'working_papers': 9999})):
            with self.assertRaises(_nber.SourceFailure) as caught:
                _nber.fetch(self.feed, 14)
        self.assertEqual(caught.exception.receipt['reason'], 'nber_metadata_snapshot_incomplete')

    def test_no_extra_fetch_or_fallback_is_introduced(self):
        row = {'paper': 'w12345', 'title': 'Verified title', 'issue_date': '2026-12-01'}
        proof = {'working_papers': 10000, 'metadata_sha256': 'known-digest'}
        with patch.object(_nber, 'get', return_value=b'x') as get, patch.object(
                _nber, 'reconcile', return_value=([row], proof)):
            items, actual = _nber.fetch(self.feed, 14)
        self.assertEqual([c.args[0] for c in get.call_args_list], [_nber.REF, _nber.DATES, _nber.RSS])
        self.assertEqual(items[0]['link'], 'https://www.nber.org/papers/w12345#fromrss')
        self.assertEqual(actual, proof)

    def test_cancellation_is_not_converted_to_source_failure(self):
        class Cancelled(BaseException):
            pass
        with patch.object(_nber, 'get', side_effect=Cancelled()):
            with self.assertRaises(Cancelled):
                _nber.fetch(self.feed, 14)

    def test_latest_failure_does_not_replace_last_good_or_touch_seen(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            (data / 'health').mkdir()
            old = data / 'health/nber-provenance.json'
            old.write_text('{"old_verified":true}')
            seen = data / 'radar_prac_seen.json'
            seen.write_text('["existing"]')
            with patch.object(_nber, 'get', side_effect=URLError('offline')), \
                    patch.object(radar, 'DATA', data), patch.object(_nber, 'fetch',
                    side_effect=_nber.SourceFailure(URLError('private-response-sentinel'), _nber.REF)), \
                    contextlib.redirect_stderr(io.StringIO()):
                items, status = radar.fetch_feed(self.feed, 14)
            self.assertEqual((items, status), ([], 'official-metadata-verification-failed'))
            self.assertEqual(json.loads(old.read_text()), {'old_verified': True})
            self.assertEqual(seen.read_text(), '["existing"]')
            latest = json.loads((data / 'health/feed-nber.json').read_text())
            self.assertEqual(latest['status'], 'unavailable')
            self.assertIn('checked_at', latest)

    def test_unexpected_exception_also_replaces_latest_status_safely(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            (data / 'health').mkdir()
            latest = data / 'health/feed-nber.json'
            latest.write_text('{"status":"verified"}')
            with patch.object(radar, 'DATA', data), patch.object(_nber, 'fetch',
                    side_effect=RuntimeError('private-response-sentinel')), \
                    contextlib.redirect_stderr(io.StringIO()):
                radar.fetch_feed(self.feed, 14)
            receipt = json.loads(latest.read_text())
            self.assertEqual(receipt['status'], 'verification_failed')
            self.assertNotIn('private-response-sentinel', json.dumps(receipt))

    def test_success_refreshes_both_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            proof = {'working_papers': 10000, 'scope': 'metadata, not full text'}
            with patch.object(radar, 'DATA', data), patch.object(_nber, 'fetch', return_value=([], proof)):
                self.assertEqual(radar.fetch_feed(self.feed, 14), ([], 'ok'))
            self.assertEqual(json.loads((data / 'health/nber-provenance.json').read_text()), proof)
            latest = json.loads((data / 'health/feed-nber.json').read_text())
            self.assertEqual(latest['status'], 'verified')
            self.assertIn('checked_at', latest)


if __name__ == '__main__':
    unittest.main()
