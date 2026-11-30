"""Offline review-stage recovery through the real writer and publication gate."""
import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import _deepseek
import distill_pass_b as pb
from _fact_review import FactReviewRejected

if os.name == 'nt':
    with patch.dict(sys.modules, {'fcntl': ModuleType('fcntl')}):
        runner = importlib.import_module('run_pipeline')
else:
    import run_pipeline as runner


class ReviewResume(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.rawdir = self.root / 'data/raw'; self.rawdir.mkdir(parents=True)
        self.disdir = self.root / 'data/distill'; self.disdir.mkdir()
        self.metadata = {'msgid': '123', 'pos': 1, 'zone': 'zone', 'title': 'Paper',
                         'date': '2026-10-06', 'url': 'https://example.test/source',
                         'source': {'framework': 'Framework'},
                         'axes': dict.fromkeys(('data', 'horizon', 'paradigm', 'alpha', 'autonomy'), 'x')}
        self.meta = self.disdir / '123.json'; self.meta.write_bytes(json.dumps(self.metadata).encode())
        self.source = self.rawdir / '123_1.json'
        self.source.write_bytes(json.dumps({'body': 'Source-bound analysis ' * 100,
                                           'msgid': '123', 'itemidx': '1',
                                           'url': self.metadata['url']}).encode())
        self.name = 'foundations/zone/framework.md'; self.out = self.root / self.name
        self.md = ('<!-- ontology-5axis ' + ' '.join(k + '=x' for k in self.metadata['axes']) + ' -->\n'
                   '# Framework\n\n> Source: ' + self.metadata['url'] + '\n\n'
                   + ''.join('\n## §' + str(i) + ' · Section\n' + 'Source-bound analysis ' * 20
                             + '\n' for i in range(1, 9)))
        for module, name, value in [(pb, 'ROOT', self.root), (pb, 'RAW', self.rawdir),
                                    (pb, 'DIS', self.disdir), (runner, 'ROOT', self.root),
                                    (pb, '_n', {'ok': 0, 'fail': 0, 'skip': 0}),
                                    (runner, 'git', self.git)]:
            ctx = patch.object(module, name, value); ctx.start(); self.addCleanup(ctx.stop)
        ctx = patch.dict(os.environ, {'TRADING_DEEPSEEK_REPAIR_MODEL': ''})
        ctx.start(); self.addCleanup(ctx.stop)

    def git(self, *args):
        if args[0] == 'ls-tree':
            return ''
        if args[0] == 'show':
            return pb.load_draft_checkpoint(self.checkpoint, self.fingerprint())
        raise AssertionError(args)

    @property
    def checkpoint(self):
        return pb.draft_checkpoint('123')

    def fingerprint(self):
        return pb.input_fingerprint((self.meta, self.meta.read_bytes()),
                                    (self.source, self.source.read_bytes()))

    def run_writer(self, review, writer=None):
        writer = writer or Mock(return_value=self.md)
        with patch.object(pb, 'ask', writer), patch.object(_deepseek, 'ask', review), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            pb.do_one(self.metadata, (self.meta, self.meta.read_bytes()), self.source)
        return writer

    def assert_pending_failure(self):
        self.assertEqual(pb._n, {'ok': 0, 'fail': 1, 'skip': 0})
        self.assertFalse(self.out.exists())
        pending = pb.load_draft_checkpoint(self.checkpoint, self.fingerprint())
        self.assertIsNotNone(pending)
        self.assertEqual(list((self.root / 'data/health/pass-b-fact-reviews').glob('*.json')), [])
        with self.assertRaisesRegex(ValueError, 'fact_review_receipt_missing'):
            runner.validate_outputs([self.name], revision='candidate')
        return pending

    def assert_resume_passes(self, pending):
        review = Mock(return_value='{"passed":true,"issues":[]}')
        writer = self.run_writer(review)
        writer.assert_not_called(); self.assertEqual(review.call_count, 1)
        self.assertEqual(json.loads(review.call_args.args[0])['draft'], pending)
        self.assertEqual(review.call_args.kwargs['retries'], 1)
        self.assertEqual(review.call_args.kwargs['timeout'], 300)
        self.assertEqual(self.out.read_bytes(), pending.encode('utf-8'))
        self.assertFalse(self.checkpoint.exists())
        self.assertEqual(pb._n['ok'], 1)
        runner.validate_outputs([self.name])

    def test_network_failure_preserves_existing_resume_behavior(self):
        review = Mock(side_effect=RuntimeError('deepseek_network_error'))
        writer = self.run_writer(review)
        self.assertEqual(writer.call_count, 1); self.assertEqual(review.call_count, 1)
        self.assert_resume_passes(self.assert_pending_failure())

    def test_invalid_schema_stops_without_regenerating_and_resumes_exact_draft(self):
        review = Mock(return_value='{"passed":true,"issues":["contradictory verdict"]}')
        writer = self.run_writer(review)
        self.assertEqual(writer.call_count, 1); self.assertEqual(review.call_count, 1)
        pending = self.assert_pending_failure()
        self.assertFalse((self.root / 'data/rejected').exists())
        self.assert_resume_passes(pending)

    def test_invalid_json_is_pending_without_content_rejection(self):
        review = Mock(return_value='not JSON')
        writer = self.run_writer(review)
        self.assertEqual(writer.call_count, 1); self.assertEqual(review.call_count, 1)
        self.assert_resume_passes(self.assert_pending_failure())

    def test_duplicate_review_keys_are_not_an_approval_or_content_rejection(self):
        review = Mock(return_value='{"passed":false,"passed":true,"issues":[]}')
        writer = self.run_writer(review)
        self.assertEqual(writer.call_count, 1); self.assertEqual(review.call_count, 1)
        self.assert_resume_passes(self.assert_pending_failure())

    def test_content_rejection_still_uses_the_existing_second_draft(self):
        review = Mock(side_effect=['{"passed":false,"issues":["wrong experiment condition"]}',
                                  '{"passed":true,"issues":[]}'])
        writer = Mock(side_effect=[self.md, self.md + '\nRevised source-bound discussion.'])
        self.run_writer(review, writer)
        self.assertEqual(writer.call_count, 2); self.assertEqual(review.call_count, 2)
        self.assertIn('wrong experiment condition', writer.call_args.args[0])
        self.assertFalse(self.checkpoint.exists())
        self.assertTrue((self.root / 'data/rejected/123-attempt1.md').exists())
        self.assertEqual(pb._n, {'ok': 1, 'fail': 0, 'skip': 0})
        runner.validate_outputs([self.name])

    def test_two_content_rejections_remove_checkpoint_and_never_publish(self):
        review = Mock(return_value='{"passed":false,"issues":["wrong experiment condition"]}')
        writer = self.run_writer(review)
        self.assertEqual(writer.call_count, 2); self.assertEqual(review.call_count, 2)
        self.assertFalse(self.checkpoint.exists()); self.assertFalse(self.out.exists())
        self.assertEqual(pb._n['fail'], 1); self.assertEqual(pb._n['ok'], 0)

    def test_explicit_fact_rejection_exception_still_revises(self):
        with patch.object(pb, 'review_page', side_effect=FactReviewRejected(['wrong condition'])) as review:
            writer = self.run_writer(Mock())
        self.assertEqual(writer.call_count, 2); self.assertEqual(review.call_count, 2)
        self.assertFalse(self.checkpoint.exists()); self.assertFalse(self.out.exists())

    def test_changed_raw_requires_new_writing_and_validates_the_new_fingerprint(self):
        self.run_writer(Mock(side_effect=RuntimeError('deepseek_network_error')))
        pending = self.assert_pending_failure()
        self.source.write_bytes(self.source.read_bytes() + b' ')
        self.assertIsNone(pb.load_draft_checkpoint(self.checkpoint, self.fingerprint()))
        review = Mock(return_value='{"passed":true,"issues":[]}')
        writer = self.run_writer(review, Mock(return_value=self.md + '\nNew source revision.'))
        self.assertEqual(writer.call_count, 1); self.assertEqual(review.call_count, 1)
        self.assertNotEqual(self.out.read_bytes(), pending.encode())
        runner.validate_outputs([self.name])

    def test_changed_metadata_requires_new_writing(self):
        self.run_writer(Mock(side_effect=RuntimeError('deepseek_network_error')))
        self.assert_pending_failure()
        self.meta.write_bytes(self.meta.read_bytes() + b' ')
        self.assertIsNone(pb.load_draft_checkpoint(self.checkpoint, self.fingerprint()))
        review = Mock(return_value='{"passed":true,"issues":[]}')
        writer = self.run_writer(review)
        self.assertEqual(writer.call_count, 1); self.assertEqual(review.call_count, 1)
        runner.validate_outputs([self.name])

    def test_before_review_numeric_error_does_not_save_or_resume(self):
        review = Mock(return_value='{"passed":true,"issues":[]}')
        writer = self.run_writer(review, Mock(return_value=self.md + '\nUnsupported result 99.9%.'))
        self.assertEqual(writer.call_count, 2); review.assert_not_called()
        self.assertFalse(self.checkpoint.exists()); self.assertFalse(self.out.exists())
        self.assertEqual(pb._n['fail'], 1)

    def test_checkpoint_write_failure_never_calls_review(self):
        review = Mock(return_value='{"passed":true,"issues":[]}')
        with patch.object(pb, 'save_draft_checkpoint', side_effect=OSError('fixture disk failure')):
            writer = self.run_writer(review)
        self.assertEqual(writer.call_count, 1); review.assert_not_called()
        self.assertFalse(self.checkpoint.exists()); self.assertFalse(self.out.exists())
        self.assertEqual(pb._n['fail'], 1)

    def test_review_cancellation_propagates_and_keeps_existing_checkpoint(self):
        review = Mock(side_effect=runner.PipelineCancelled())
        with self.assertRaises(runner.PipelineCancelled):
            self.run_writer(review)
        self.assertEqual(review.call_count, 1)
        self.assertFalse(self.out.exists())
        self.assertIsNotNone(pb.load_draft_checkpoint(self.checkpoint, self.fingerprint()))
        self.assertEqual(pb._n, {'ok': 0, 'fail': 0, 'skip': 0})


if __name__ == '__main__':
    unittest.main()
