"""The existing non-model page transforms, applied before factual review."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from add_fingerprint import fix as add_fingerprint
from fix_github_render import fix_text
from github_links import rewrite


def format_page(text, path):
    text = add_fingerprint(text) or text
    text = fix_text(text)
    return rewrite(text, path)[0]


def check_final_format(root, paths):
    """Never rewrite reviewed bytes; fail if another transform would change them."""
    for name in paths:
        path = root / name
        text = path.read_bytes().decode('utf-8')
        if format_page(text, path) != text:
            raise RuntimeError('reviewed_article_format_changed')
