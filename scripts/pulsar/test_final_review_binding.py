"""Offline final-byte acceptance; no Git mutations or model/network requests."""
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

import distill_pass_b as pb
import github_links
from _page_format import check_final_format

if os.name == 'nt':
    # Only the test import is portable; no production lock replacement.
    with patch.dict(sys.modules, {'fcntl': ModuleType('fcntl')}):
        runner = importlib.import_module('run_pipeline')
else:
    import run_pipeline as runner


class FinalReviewBinding(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.rawdir = self.root / 'data/raw'; self.rawdir.mkdir(parents=True)
        self.disdir = self.root / 'data/distill'; self.disdir.mkdir()
        self.d = {'msgid': '123', 'pos': 1, 'zone': 'zone', 'title': 'Paper',
                  'date': '2026-10-06', 'url': 'https://example.test/source',
                  'source': {'framework': 'Framework'},
                  'axes': dict.fromkeys(('data', 'horizon', 'paradigm', 'alpha', 'autonomy'), 'x')}
        self.meta = self.disdir / '123.json'
        self.meta.write_bytes(json.dumps(self.d).encode())
        self.source = self.rawdir / '123_1.json'
        self.source.write_bytes(json.dumps({'body': 'Source-bound analysis ' * 100,
                                           'msgid': '123', 'itemidx': '1', 'url': self.d['url']}).encode())
        self.name = 'foundations/zone/framework.md'; self.out = self.root / self.name
        self.out.parent.mkdir(parents=True)
        (self.root / 'README.md').write_bytes(b'# Home\n')
        self.md = ('<!-- ontology-5axis ' + ' '.join(k + '=x' for k in self.d['axes']) + ' -->\n'
                   '# Framework\n\n> Source: ' + self.d['url'] + '\n\n'
                   + ''.join('\n## §' + str(i) + ' · Section\n' + 'Source-bound analysis ' * 20
                             + '\n' for i in range(1, 9))
                   + '\n[Home](/README#topic)\n\n| Formula | Meaning |\n| $a | b$ | Condition |\n'
                   + '\n```mermaid\nflowchart LR\n A["S&P"] --> B["Output"]\n```\n')
        self.blobs = {}; self.base_paths = []
        for module, name, value in [(pb, 'ROOT', self.root), (pb, 'RAW', self.rawdir),
                                    (pb, 'DIS', self.disdir), (runner, 'ROOT', self.root),
                                    (github_links.audit, 'ROOT', self.root),
                                    (pb, '_n', {'ok': 0, 'fail': 0, 'skip': 0}),
                                    (runner, 'git', self.git)]:
            ctx = patch.object(module, name, value); ctx.start(); self.addCleanup(ctx.stop)

    def git(self, *args):
        if args[0] == 'ls-tree':
            return '\0'.join(self.base_paths)
        if args[0] == 'show':
            return self.blobs[args[1]].decode('utf-8')
        raise AssertionError(args)

    def fingerprint(self):
        return pb.input_fingerprint((self.meta, self.meta.read_bytes()),
                                    (self.source, self.source.read_bytes()))

    def prepared(self):
        review = Mock(return_value={'passed': True, 'issues': []})
        with patch.object(pb, 'ask', return_value=self.md) as ask, patch.object(pb, 'review_page', review), \
             contextlib.redirect_stdout(io.StringIO()):
            pb.do_one(self.d, (self.meta, self.meta.read_bytes()), self.source)
        self.assertEqual(pb._n['ok'], 1)
        self.assertEqual(ask.call_count, 1); self.assertEqual(review.call_count, 1)
        self.assertEqual(review.call_args.args[0].encode(), self.out.read_bytes())
        self.assertIn(b'../../README.md#topic', self.out.read_bytes())
        self.assertIn(b'\\mid', self.out.read_bytes())
        self.assertIn(b'S&amp;P', self.out.read_bytes())
        self.assertIn('五軸座標', self.out.read_text(encoding='utf-8'))
        return next((self.root / 'data/health/pass-b-fact-reviews').glob('*.json'))

    def validate(self, **options):
        runner.validate_outputs([self.name], **options)

    def test_prepare_then_publish_uses_one_review_and_preserves_bytes(self):
        self.prepared(); before = self.out.read_bytes()
        check_final_format(self.root, [self.name])
        self.validate()
        with patch.object(pb, 'ask') as ask, patch.object(pb, 'review_page') as review:
            pb.do_one(self.d)
        ask.assert_not_called(); review.assert_not_called()
        self.validate()
        self.assertEqual(self.out.read_bytes(), before)

    def test_pending_draft_is_formatted_before_its_one_review(self):
        pb.save_draft_checkpoint(pb.draft_checkpoint('123'), self.fingerprint(), self.md)
        review = Mock(return_value={'passed': True, 'issues': []})
        with patch.object(pb, 'ask') as ask, patch.object(pb, 'review_page', review), \
             contextlib.redirect_stdout(io.StringIO()):
            pb.do_one(self.d, (self.meta, self.meta.read_bytes()), self.source)
        ask.assert_not_called(); self.assertEqual(review.call_count, 1)
        self.assertEqual(review.call_args.args[0].encode(), self.out.read_bytes())
        self.assertFalse(pb.draft_checkpoint('123').exists())
        check_final_format(self.root, [self.name]); self.validate()

    def test_process_prepare_then_publish_and_pending_completion_offline(self):
        self.prepared()
        base, head, tree, digest = 'a' * 40, 'b' * 40, 'c' * 40, 'd' * 64
        state = {'head': base, 'remote': base, 'staged': False, 'dirty': True}
        commands = []
        def git(*args):
            if args[0] == 'ls-tree':
                return '' if args[-1] == base or state['head'] == base else self.name
            if args[0] == 'show':
                return self.out.read_bytes().decode('utf-8')
            if args[0] == 'symbolic-ref':
                return 'main'
            if args[0] == 'rev-list':
                return head + ' ' + base
            if args[0] == 'rev-parse':
                if 'tree' in args[-1]:
                    return tree
                return state['remote'] if args[-1] == 'refs/remotes/origin/main' else state['head']
            if args[0] == 'diff':
                if '--cached' in args:
                    return self.name if state['staged'] else ''
                if '--no-renames' in args:
                    return self.name
                return ''
            raise AssertionError(args)
        def execute(command, *args, **kwargs):
            commands.append(command)
            if command[:3] == ['git', '--literal-pathspecs', 'add']:
                state['staged'] = True
            if command[:2] == ['git', 'commit']:
                state.update(head=head, staged=False, dirty=False)
            if command[:2] == ['git', 'push']:
                state['remote'] = head
        with patch.object(runner, 'git', git), patch.object(runner, 'execute', execute), \
             patch.object(runner, 'dirty_paths', side_effect=lambda: [self.name] if state['dirty'] else []), \
             patch.object(runner, 'code_digest', return_value=digest), \
             patch.object(runner, 'weekly_arxiv_batch', return_value=[]), patch.object(runner, 'pending'), \
             patch.object(runner, 'publication_preflight', return_value=(base, None)), \
             patch.object(runner, 'fetch_main', side_effect=lambda: state['remote']), patch.dict(os.environ):
            self.assertEqual(runner.process('weekly'), [])
            self.assertFalse(any(command[:2] == ['git', 'commit'] for command in commands))
            self.assertEqual(runner.process('weekly', publish=True), [])
        self.assertEqual(state['remote'], head)
        self.assertFalse(runner.publication_path().exists())
        self.assertEqual(sum(command[:2] == ['git', 'push'] for command in commands), 1)
        self.assertFalse(any('scripts/add_fingerprint.py' in command or
                             'scripts/pulsar/fix_github_render.py' in command for command in commands))

    def test_missing_receipt_and_edited_draft_are_rejected(self):
        receipt = self.prepared()
        old = self.out.read_bytes(); self.out.write_bytes(old + b'\nEdited after review.\n')
        with self.assertRaisesRegex(ValueError, 'fact_review'):
            self.validate()
        self.out.write_bytes(old); receipt.unlink()
        with self.assertRaisesRegex(ValueError, 'fact_review'):
            self.validate()

    def test_changed_source_or_metadata_is_rejected(self):
        self.prepared()
        for path in (self.source, self.meta):
            with self.subTest(path=path.name):
                old = path.read_bytes(); path.write_bytes(old + b' ')
                with self.assertRaisesRegex(ValueError, 'receipt_mismatch'):
                    self.validate()
                path.write_bytes(old)

    def test_malformed_duplicate_rejected_or_wrong_receipt_cannot_pass(self):
        receipt = self.prepared(); original = receipt.read_bytes()
        record = json.loads(original)
        invalid = [dict(record, version=True), dict(record, version=2),
                   dict(record, draft_sha256='0' * 64), dict(record, input_fingerprint='0' * 64),
                   dict(record, review={'passed': False, 'issues': ['wrong metric']}),
                   dict(record, review={'passed': True, 'issues': ['wrong metric']}),
                   dict(record, review={'passed': 1, 'issues': []}),
                   dict(record, extra=True)]
        for value in invalid:
            receipt.write_bytes(json.dumps(value).encode())
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.validate()
        for duplicate in [original.replace(b'"version": 1', b'"version": 0, "version": 1'),
                          original.replace(b'"passed": true', b'"passed": false, "passed": true')]:
            receipt.write_bytes(duplicate)
            with self.assertRaisesRegex(ValueError, 'duplicate_key'):
                self.validate()

    def test_target_metadata_collision_fails_but_unrelated_history_does_not(self):
        self.prepared()
        other = self.disdir / 'other.json'; other.write_bytes(self.meta.read_bytes())
        with self.assertRaisesRegex(RuntimeError, 'metadata_ambiguous'):
            self.validate()
        d = dict(self.d, zone='historical'); other.write_bytes(json.dumps(d).encode())
        (self.disdir / 'another.json').write_bytes(other.read_bytes())
        self.validate()
        runner.validate_outputs(['foundations/zone/overview.md'])

    def test_raw_wildcard_cannot_guess_and_explicit_item_selects_exact_source(self):
        self.prepared()
        (self.rawdir / '123_2.json').write_bytes(self.source.read_bytes())
        with self.assertRaisesRegex(ValueError, 'source_ambiguous'):
            self.validate()
        self.assertEqual(pb.select_source(dict(self.d, itemidx='1'), self.rawdir), self.source)
        self.assertEqual(pb.select_source(dict(self.d, itemidx='2'), self.rawdir).name, '123_2.json')

    def test_single_wrong_raw_identity_is_rejected(self):
        self.prepared()
        raw = json.loads(self.source.read_bytes()); raw['msgid'] = '456'
        self.source.write_bytes(json.dumps(raw).encode())
        with self.assertRaisesRegex(ValueError, 'source_identity_mismatch'):
            self.validate()

    def test_historical_article_change_is_protected_without_receipt(self):
        self.base_paths = [self.name]; self.out.write_bytes(b'Historical manual article\r\n')
        with self.assertRaisesRegex(RuntimeError, 'existing_article_changed'):
            self.validate()
        self.assertEqual(self.out.read_bytes(), b'Historical manual article\r\n')

    def test_staged_and_pending_head_blobs_must_match_reviewed_bytes(self):
        self.prepared(); draft = self.out.read_bytes()
        for revision in ('', 'published-head'):
            self.blobs[revision + ':' + self.name] = draft
            self.validate(base='publication-base', revision=revision)
            self.blobs[revision + ':' + self.name] = draft.replace(b'\n', b'\r\n')
            with self.assertRaisesRegex(ValueError, 'fact_review'):
                self.validate(base='publication-base', revision=revision)

    def test_pending_recovery_validates_commit_and_requires_receipt_before_push(self):
        receipt_file = self.prepared()
        self.blobs['head:' + self.name] = self.out.read_bytes()
        receipt = {'head': 'head', 'base': 'base', 'paths': [self.name], 'incomplete': []}
        with patch.object(runner, 'publication_preflight', return_value=('base', receipt)), \
             patch.object(runner, 'code_digest', return_value='digest'), \
             patch.object(runner, 'pending'), patch.object(runner, 'execute') as execute, \
             patch.object(runner, 'complete_publication') as complete:
            self.assertEqual(runner.process('weekly', publish=True), [])
            complete.assert_called_once_with(receipt, 'weekly')
            self.assertEqual(execute.call_count, 1)
            complete.reset_mock(); receipt_file.unlink()
            with self.assertRaisesRegex(ValueError, 'fact_review'):
                runner.process('weekly', publish=True)
            complete.assert_not_called()

    def test_complete_publication_rechecks_fact_receipt_before_network(self):
        receipt_file = self.prepared(); self.blobs['head:' + self.name] = self.out.read_bytes()
        receipt = {'head': 'head', 'base': 'base', 'paths': [self.name]}
        receipt_file.unlink()
        with patch.object(runner, 'read_pending', return_value=receipt), \
             patch.object(runner, 'verify_pending'), patch.object(runner, 'fetch_main') as fetch:
            with self.assertRaisesRegex(ValueError, 'fact_review'):
                runner.complete_publication(receipt, 'weekly')
            fetch.assert_not_called()

    def test_format_change_is_detected_without_rewriting_or_reviewing(self):
        self.prepared(); before = self.out.read_bytes()
        self.out.write_bytes(before + b'\n[Home](/README)\n')
        changed = self.out.read_bytes()
        with self.assertRaisesRegex(RuntimeError, 'format_changed'):
            check_final_format(self.root, [self.name])
        self.assertEqual(self.out.read_bytes(), changed)


if __name__ == '__main__':
    unittest.main()
