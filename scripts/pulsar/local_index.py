#!/usr/bin/env python3.11
"""Index committed Handbook Markdown with the already deployed local BM25 engine."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, '/home/admin/clawd/scripts')
from _local_memory_search import make_index, load_index, search_index, tokenize, MAX_INDEX_BYTES
from _health import atomic

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / 'data/trading-search-index.json'
MANIFEST = ROOT / 'data/trading-search-manifest.json'
CONTROL_DOCUMENTS = frozenset({'README.md', 'MAINTAINER.md', 'AGENTS.md',
                               'ONBOARDING.md', 'CONTRIBUTING.md'})


def first_heading(markdown, fallback=''):
    """Find an ATX heading outside HTML comments and fenced code blocks."""
    fence = None
    comment = False
    for line in markdown.splitlines():
        if fence is None:
            visible = ''
            while line:
                if comment:
                    end = line.find('-->')
                    if end < 0:
                        break
                    line, comment = line[end + 3:], False
                else:
                    start = line.find('<!--')
                    if start < 0:
                        visible += line
                        break
                    visible += line[:start]
                    line, comment = line[start + 4:], True
            line = visible
        marker = re.match(r'^ {0,3}(`{3,}|~{3,})(.*)$', line)
        if marker:
            run, suffix = marker.groups()
            if fence is None:
                fence = run
            elif run[0] == fence[0] and len(run) >= len(fence) and not suffix.strip():
                fence = None
            continue
        if fence is None:
            heading = re.match(r'^ {0,3}#{1,6}[ \t]+(.+?)\s*$', line)
            if heading:
                return re.sub(r'[ \t]+#+[ \t]*$', '', heading.group(1)).strip()
    return fallback


def document_titles(chunks):
    """Read titles from complete indexed text, never from a result snippet."""
    titles = {}
    for chunk in chunks:
        source = chunk['source']
        if source not in titles:
            titles[source] = first_heading(chunk['text'], Path(source).stem)
    return titles


def title_matches(query, title, source):
    """Match complete identifier words; CAST must not match 'forecasting'."""
    words = set(re.findall(r'[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*', query.casefold()))
    words = {word for word in words if len(word) >= 3}
    name_words = set(re.findall(r'[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*',
                               (title + ' ' + Path(source).stem).casefold()))
    return len(words & name_words)


def rank_results(results, query, titles, scope='content', limit=5):
    """Keep original engine rows, with named methods and distinct documents first."""
    if scope not in ('content', 'all'):
        raise ValueError('search_scope_invalid')
    candidates = [row for row in results
                  if scope == 'all' or row['source'] not in CONTROL_DOCUMENTS]
    candidates.sort(key=lambda row: (
        -title_matches(query, titles.get(row['source'], ''), row['source']),
        -row['score']))
    chosen, seen = [], set()
    for row in candidates:
        if row['source'] in seen:
            continue
        chosen.append(row)
        seen.add(row['source'])
        if len(chosen) >= limit:
            break
    return chosen


def query_index(index, query, scope='content'):
    # The deployed engine diversifies all matching chunks before its top<=50 cap.
    # The wider pool leaves room for control-document filtering and title ranking.
    results = search_index(index, query, days=365, top=50,
                           distinct_sources=True, title_weight=2)
    return rank_results(results, query, document_titles(index['chunks']), scope)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT).decode('utf-8')


def published_head(expected=None):
    head = git('rev-parse', '--verify', 'HEAD^{commit}').strip()
    remote = git('rev-parse', '--verify', 'refs/remotes/origin/main^{commit}').strip()
    if (head != remote or (expected is not None and head != expected)
            or git('rev-parse', '--verify', 'HEAD^{commit}').strip() != head
            or git('rev-parse', '--verify', 'refs/remotes/origin/main^{commit}').strip() != remote):
        raise ValueError('index_head_unpublished_or_changed')
    return head


def build():
    head = published_head()
    day = git('show', '-s', '--format=%cI', head).strip()[:10]
    paths = sorted(p for p in git('ls-tree', '-r', '--name-only', head).splitlines()
                   if p.endswith('.md') and not p.startswith(('scripts/', 'data/')))
    chunks = []
    for path in paths:
        body = git('show', head + ':' + path)
        if not tokenize(body):
            raise IndexError('local_document_has_no_searchable_terms')
        document_chunks = []
        title = first_heading(body, Path(path).stem)
        for section_no, section in enumerate(re.split(r'\n(?=## )', body)):
            for offset in range(0, len(section), 2200):
                text = section[offset:offset + 2200].strip()
                if not text:
                    continue
                if document_chunks and not tokenize(text):
                    document_chunks[-1]['text'] += '\n' + text
                else:
                    document_chunks.append({'id': hashlib.sha256(f'{path}:{section_no}:{offset}'.encode()).hexdigest(),
                        'text': text, 'date': day, 'source_type': 'trading_handbook',
                        'source': path, 'section': first_heading(section, title)})
        # Attach a termless prefix to the first searchable chunk in this document.
        if len(document_chunks) > 1 and not tokenize(document_chunks[0]['text']):
            document_chunks[1]['text'] = document_chunks[0]['text'] + '\n' + document_chunks[1]['text']
            document_chunks.pop(0)
        chunks.extend(document_chunks)
    if not paths or not chunks:
        raise ValueError('published_content_empty')
    index, reused = make_index(chunks)
    # JSON whitespace is not searchable data. Keep the existing size ceiling
    # while storing the same complete BM25 object without indentation overhead.
    encoded = json.dumps(index, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if len(encoded) > MAX_INDEX_BYTES:
        raise ValueError('index_too_large')
    PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='trading-index-', dir=PATH.parent) as staging:
        staging = Path(staging)
        candidate = staging / 'index.json'
        candidate.write_bytes(encoded)
        loaded = load_index(str(candidate), fresh=True)
        if len({c['source'] for c in loaded['chunks']}) != len(paths):
            raise ValueError('index_document_missing')
        manifest = staging / 'manifest.json'
        atomic(manifest, {'head': head, 'documents': len(paths), 'chunks': len(chunks),
            'built_at': dt.datetime.now(dt.timezone.utc).isoformat(), 'engine': index['engine'],
            'index_sha256': hashlib.sha256(candidate.read_bytes()).hexdigest(),
            'date_semantics': 'repository snapshot commit date, not paper publication date'})
        backups = {}
        for target in (PATH, MANIFEST):
            backup = staging / (target.name + '.previous')
            if target.exists():
                backup.write_bytes(target.read_bytes())
            backups[target] = backup
        published_head(head)
        replaced = []
        try:
            for source, target in ((candidate, PATH), (manifest, MANIFEST)):
                replaced.append(target)
                os.replace(source, target)
            published_head(head)
        except BaseException:
            for target in reversed(replaced):
                if backups[target].exists():
                    os.replace(backups[target], target)
                else:
                    target.unlink(missing_ok=True)
            raise
    return {'documents': len(paths), 'chunks': len(chunks), 'reused': reused}


def check():
    head = published_head()
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    index = load_index(str(PATH), fresh=True)
    if manifest['head'] != head:
        raise ValueError('index_head_stale')
    if manifest['index_sha256'] != hashlib.sha256(PATH.read_bytes()).hexdigest():
        raise ValueError('index_hash_mismatch')
    published_head(head)
    return index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--query')
    parser.add_argument('--scope', choices=('content', 'all'), default='content',
                        help='query research content (default), or include control documents')
    args = parser.parse_args()
    if args.query:
        head = published_head()
        results = query_index(check(), args.query, scope=args.scope)
        published_head(head)
        print(json.dumps(results, ensure_ascii=False))
    elif args.check:
        print(json.dumps({'status': 'success', 'chunks': check()['chunk_count']}))
    else:
        print(json.dumps(build()))


if __name__ == '__main__':
    main()
