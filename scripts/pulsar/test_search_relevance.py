"""Offline ranking contracts; the host BM25 engine is deliberately not copied."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch


def unavailable(*args, **kwargs):
    raise AssertionError('host engine must be explicitly replaced by an offline fixture')


engine = ModuleType('_local_memory_search')
for name in ('make_index', 'load_index', 'search_index'):
    setattr(engine, name, unavailable)
engine.tokenize = lambda text: re.findall(r'\w+', text)
engine.MAX_INDEX_BYTES = 10_000_000
spec = importlib.util.spec_from_file_location(
    'search_relevance_under_test', Path(__file__).with_name('local_index.py'))
m = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {'_local_memory_search': engine}):
    spec.loader.exec_module(m)


def hit(source, score=1, text='Evidence', section='Evidence', id=None):
    return {'source': source, 'score': score, 'date': '2026-11-30',
            'source_type': 'trading_handbook', 'section': section, 'text': text,
            'id': id or source}


class HeadingTests(unittest.TestCase):
    def test_ontology_and_comment_headings_are_not_titles(self):
        body = '<!-- ontology-5axis\n# Hidden title\n-->\n\n# Actual Method 解構\n'
        self.assertEqual(m.first_heading(body), 'Actual Method 解構')

    def test_code_headings_and_closing_hashes(self):
        body = '```markdown\n# Example heading\n```\n~~~\n## Example\n~~~\n## Real title ###\n'
        self.assertEqual(m.first_heading(body), 'Real title')

    def test_unclosed_comment_has_no_heading(self):
        self.assertEqual(m.first_heading('<!--\n# Hidden', 'filename'), 'filename')

    def test_literal_comment_in_code_does_not_hide_real_heading(self):
        body = '```html\n<!-- literal example\n```\n# Actual Method\n'
        self.assertEqual(m.first_heading(body), 'Actual Method')

    def test_titles_use_full_chunk_not_engine_snippet(self):
        chunks = [hit('foundations/method.md', text='<!-- ontology -->\n# Actual Method\nBody'),
                  hit('foundations/method.md', text='## Later section')]
        self.assertEqual(m.document_titles(chunks), {'foundations/method.md': 'Actual Method'})


class RankingTests(unittest.TestCase):
    def test_content_excludes_control_examples_but_retains_engineering(self):
        rows = [hit('README.md', 90), hit('MAINTAINER.md', 80),
                hit('deployment/engineering.md', 70), hit('foundations/a.md', 60)]
        self.assertEqual([r['source'] for r in m.rank_results(rows, '成本', {})],
                         ['deployment/engineering.md', 'foundations/a.md'])
        self.assertEqual(m.rank_results(rows, '成本', {}, scope='all'), rows)

    def test_diversity_does_not_lose_lower_scoring_documents(self):
        rows = [hit('crossing/long.md', 100 - i, id=str(i)) for i in range(30)]
        rows += [hit(f'foundations/{i}.md', 10 - i) for i in range(6)]
        chosen = m.rank_results(rows, '成本', {})
        self.assertEqual(len(chosen), 5)
        self.assertEqual(len({r['source'] for r in chosen}), 5)
        self.assertEqual(chosen[0]['id'], '0')

    def test_named_title_beats_incidental_body_reference(self):
        rows = [hit('crossing/comparison.md', 50), hit('foundations/new-method.md', 2)]
        titles = {'crossing/comparison.md': 'Forecast comparison',
                  'foundations/new-method.md': 'New-Method 解構'}
        self.assertEqual(m.rank_results(rows, 'New-Method 样本外', titles)[0], rows[1])

    def test_title_matching_is_case_insensitive_and_word_bounded(self):
        self.assertEqual(m.title_matches('NEW-METHOD', 'New-Method 解構', 'a.md'), 1)
        self.assertEqual(m.title_matches('CAST 样本外', 'Forecasting 解構', 'forecasting.md'), 0)

    def test_absent_method_does_not_synthesize_a_result(self):
        row = hit('foundations/existing.md', text='Existing evidence only')
        self.assertEqual(m.rank_results([row], 'CAST 样本外', {}), [row])
        self.assertEqual(m.rank_results([], 'CAST 样本外', {}), [])

    def test_rows_and_raw_scores_are_preserved(self):
        row = hit('foundations/a.md', 0.75)
        before = dict(row)
        results = m.rank_results([row], 'a', {})
        self.assertIs(results[0], row)
        self.assertEqual(row, before)
        self.assertEqual(set(row), {'source', 'score', 'date', 'source_type', 'section', 'text', 'id'})

    def test_invalid_scope_fails(self):
        with self.assertRaisesRegex(ValueError, 'search_scope_invalid'):
            m.rank_results([], 'query', {}, scope='invalid')

    def test_query_uses_engine_diversity_before_its_candidate_limit(self):
        rows = [hit('README.md', 9), hit('foundations/a.md', 3)]
        index = {'chunk_count': 2, 'chunks': rows}
        with patch.object(m, 'search_index', return_value=rows) as search:
            self.assertEqual(m.query_index(index, '成本'), [rows[1]])
            search.assert_called_once_with(index, '成本', days=365, top=50,
                                           distinct_sources=True, title_weight=2)

    def test_cli_keeps_json_list_and_explicit_all_scope(self):
        rows = [hit('README.md', 9), hit('foundations/a.md', 3)]
        index = {'chunk_count': 2, 'chunks': rows}
        for flags, expected in [([], [rows[1]]), (['--scope', 'all'], rows)]:
            output = io.StringIO()
            with patch.object(sys, 'argv', ['local_index.py', '--query', '成本', *flags]), \
                    patch.object(m, 'published_head', return_value='a' * 40), \
                    patch.object(m, 'check', return_value=index), \
                    patch.object(m, 'search_index', return_value=rows), \
                    contextlib.redirect_stdout(output):
                m.main()
            self.assertEqual(json.loads(output.getvalue()), expected)


class BuildFixtureTests(unittest.TestCase):
    def test_build_retains_control_documents_and_complete_text(self):
        documents = {'README.md': '# Handbook\nSearch example',
                     'foundations/a.md': '<!-- ontology -->\n# A Method\nIntro\n## Evidence\nFull evidence'}
        captured = []

        def git(*args):
            if args[0] == 'ls-tree':
                return '\n'.join(documents)
            if args[:2] == ('show', '-s'):
                return '2026-11-30T00:00:00+00:00'
            if args[0] == 'show':
                return documents[args[1].split(':', 1)[1]]
            raise AssertionError(args)

        def make_index(chunks):
            captured.extend(chunks)
            return {'chunks': chunks, 'chunk_count': len(chunks), 'engine': 'offline-fixture'}, 0

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.multiple(m, PATH=root / 'index.json', MANIFEST=root / 'manifest.json',
                                published_head=lambda expected=None: 'a' * 40, git=git,
                                make_index=make_index,
                                load_index=lambda path, fresh: json.loads(Path(path).read_text())):
                result = m.build()
                self.assertEqual(result['documents'], 2)
                self.assertEqual({r['source'] for r in captured}, set(documents))
                self.assertEqual([r['section'] for r in captured], ['Handbook', 'A Method', 'Evidence'])
                self.assertIn('<!-- ontology -->', captured[1]['text'])
                self.assertIn('Full evidence', captured[2]['text'])
                manifest = json.loads((root / 'manifest.json').read_text())
                self.assertEqual(manifest['documents'], 2)
                self.assertEqual(manifest['chunks'], 3)


if __name__ == '__main__':
    unittest.main()
