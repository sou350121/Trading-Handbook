"""Derive numeric evidence from visible CommonMark without rewriting the source."""
from functools import lru_cache
from pathlib import Path
import sys
import re


@lru_cache(maxsize=4)
def _visible(body):
    dependencies = Path(__file__).resolve().parents[2] / '.pulsar-deps'
    if dependencies.is_dir() and str(dependencies) not in sys.path:
        sys.path.insert(0, str(dependencies))
    try:
        import markdown_it
        if markdown_it.__version__ != '4.2.0':
            raise ImportError('pinned_parser_required')
    except ImportError:
        raise ValueError('source_markdown_parser_dependency_missing') from None
    if len(body.encode('utf-8')) > 600_000:
        raise ValueError('source_markdown_outside_bounds')
    tokens = markdown_it.MarkdownIt('commonmark', {'html': True, 'maxNesting': 32}).parse(body)
    parts = []
    for token in tokens:
        if token.type == 'html_block':
            # Unreviewed raw HTML cannot supply visible numerical evidence.
            raise ValueError('source_markdown_raw_html_requires_review')
        if token.type in ('fence', 'code_block'):
            parts.append(token.content)
        elif token.type == 'inline':
            for child in token.children or []:
                if child.type == 'html_inline':
                    raise ValueError('source_markdown_raw_html_requires_review')
                if child.type in ('text', 'code_inline'):
                    parts.append(child.content)
                elif child.type in ('softbreak', 'hardbreak'):
                    parts.append('\n')
                # Image alt text and URL destinations are not inspected evidence.
    # Preserve boundaries: separate nodes must not invent a joined decimal.
    return '\n'.join(parts)


def _tabular_percent_values(body):
    """Read literal values under explicit units in extracted HTML TSV tables."""
    lines = body.splitlines()
    found = []
    number = re.compile(r'[-−]?\d+(?:,\d{3})*(?:\.\d+)?')
    units = {'(%)', '%', '(%/mo)', '(%/month)', 'Ratio', ''}
    percent = {'(%)', '%', '(%/mo)', '(%/month)'}
    for i in range(1, len(lines) - 1):
        if '\t' not in lines[i - 1] or '\t' not in lines[i]:
            continue
        header = [c.strip() for c in lines[i - 1].split('\t')]
        labels = [c.strip() for c in lines[i].split('\t')]
        if len(header) < 3 or not all(header) or any(c not in units for c in labels):
            continue
        # HTML extraction omits the empty unit cell of the textual row label.
        if len(labels) == len(header) - 1:
            labels = [''] + labels
        if len(labels) != len(header) or labels[0] or not any(c in percent for c in labels):
            continue
        values, rows = [], 0
        for line in lines[i + 1:]:
            if not line.strip():
                break
            cells = [c.strip() for c in line.split('\t')]
            if (len(cells) != len(header) or not cells[0] or number.fullmatch(cells[0])
                    or any(not number.fullmatch(c) for c in cells[1:])):
                values = []
                break
            rows += 1
            values.extend(cells[j] + '%' for j in range(1, len(cells)) if labels[j] in percent)
        if rows >= 2 and values:
            found.extend(values)
    return found


def _row_percent_values(body):
    """Read an explicitly labelled percent row, never infer units by proximity."""
    number = re.compile(r'[-−]?\d+(?:,\d{3})*(?:\.\d+)?')
    # Require two adjacent, fully tab-delimited measures and a column
    # heading. Never transfer a percent unit to Sharpe, t values or ratios.
    lines = body.splitlines()
    for i, heading in enumerate(lines[:-2]):
        cols = heading.split('\t')
        if not (3 <= len(cols) <= 20 and all(c.strip() for c in cols)
                and len(set(cols)) == len(cols) and (not i or not lines[i-1].strip())):
            continue
        rows = []
        for row in lines[i+1:i+3]:
            name, *cells = [x.strip() for x in row.split('\t')]
            if (not re.fullmatch(r'[A-Za-z][A-Za-z -]{1,60} \(%(?: a year| per year)?\)', name)
                    or len(cells) + 1 != len(cols) or not all(number.fullmatch(x) for x in cells)):
                break
            rows.append((name, cells))
        if len(rows) == 2 and rows[0][0] != rows[1][0]:
            for _, cells in rows:
                yield from (value + '%' for value in cells)


def numeric_source_text(raw):
    body = raw['body']
    if raw.get('source_format') == 'markdown':
        return _visible(body)
    if raw.get('source_kind') == 'fulltext-html' and raw.get('extraction_version') in (5, 6, 7):
        # MathML alt text carries TeX grouping around literal thousands
        # separators. Only an exact grouped integer part with a decimal
        # fraction qualifies. Preserve the original sign, unit and precision.
        body = re.sub(r'(?<![\w.,])[-−+]?[1-9]\d{0,2}(?:\{,\}\d{3})+\.\d+(?![\w.]|\{,\})',
                      lambda m: m[0].replace('{,}', ','), body)
        # arXiv MathML alt text retains presentation macros around a literal %.
        # Recognize only numerical values, thin-space presentation, and the exact
        # roman-percent wrapper. Do not add units to plain numbers or decode text.
        body = re.sub(
            r'(?<![\w.])([-−]?\d+(?:,\d{3})*(?:\.\d+)?)'
            r'(?:\\text\{\\,\}|\\,|[ \t\u2009])*\\mathrm\{\\?%\}',
            r'\1%', body)
        # Nonbreaking/thin Unicode spacing keeps a literal percent unit with
        # its number. Never join ordinary spaces, tabs, newlines, or cells.
        body = re.sub(r'(?<![\w.])([-−]?\d+(?:,\d{3})*(?:\.\d+)?)[\u00a0\u2009\u202f]+%',
                      r'\1%', body)
        # This is a derived evidence view only. Never mutate the cached source.
        # Column alignment and explicit units are required; signs and precision
        # remain literal. Independent review still checks metric/time attribution.
        return body + '\n' + '\n'.join(_tabular_percent_values(body) + list(_row_percent_values(body)))
    return body
