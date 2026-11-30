#!/usr/bin/env python3
"""Offline regressions for literal GitHub links, nav routes and generation."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import handbook_audit as audit

sys.path.insert(0, str(Path(__file__).resolve().parent / "pulsar"))
import github_links


class GithubNavigationTests(unittest.TestCase):
    def test_real_causalstock_route_fails_until_extension_is_explicit(self):
        source = audit.ROOT / "foundations/causal-structural/overview.md"
        # This is the exact href observed returning 404 in the browser.
        self.assertIsNone(audit.resolve_github_target(source, "causalstock"))
        self.assertEqual(audit.resolve_github_target(source, "causalstock.md"),
                         source.parent / "causalstock.md")
        # Conversion still needs the legacy lookup; changing it breaks repair.
        self.assertEqual(audit.resolve_target(source, "causalstock"),
                         source.parent / "causalstock.md")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "overview.md"
            (path.parent / "causalstock.md").write_text("# Method", encoding="utf-8")
            path.write_text("[CausalStock](causalstock)", encoding="utf-8")
            self.assertEqual(len(audit.check_broken_links([path])), 1)
            path.write_text("[CausalStock](causalstock.md)", encoding="utf-8")
            self.assertEqual(audit.check_broken_links([path]), [])

    def test_full_audit_rejects_the_observed_404_href(self):
        source = audit.ROOT / "foundations/causal-structural/overview.md"
        read_text = Path.read_text
        current = source.read_text(encoding="utf-8")
        self.assertIn("](causalstock.md)", current)
        old_input = current.replace("](causalstock.md)", "](causalstock)")

        def read_with_old_href(path, *args, **kwargs):
            return old_input if path == source else read_text(path, *args, **kwargs)

        output = io.StringIO()
        with patch.object(Path, "read_text", read_with_old_href), contextlib.redirect_stdout(output):
            status = audit.main()
        self.assertEqual(status, 1)
        self.assertIn("causalstock", output.getvalue())
        self.assertIn("RESULT: FAIL", output.getvalue())

    def test_literal_files_directories_anchors_and_external_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "README.md"
            (root / "folder").mkdir()
            (root / "method.md").write_text("# Method", encoding="utf-8")
            (root / "other.mdx").write_text("# Other", encoding="utf-8")
            source.write_text(
                "[Method](method.md#method) [Query](method.md?raw=1#method) "
                "[MDX](other.mdx) [Dir](folder/) [Anchor](#topic) "
                "[Web](https://example.invalid/method) [Email](mailto:a@example.invalid)\n"
                "```md\n[Example](missing)\n```", encoding="utf-8")
            self.assertEqual(audit.check_broken_links([source]), [])
            self.assertIsNone(audit.resolve_github_target(source, "method"))
            self.assertIsNone(audit.resolve_github_target(source, "/README.md"))

    def test_legacy_conversion_and_docs_nav_contract_remain_intact(self):
        source = audit.ROOT / "radar/overview.md"
        after, count = github_links.rewrite("[Home](/README?raw=1#topic)", source)
        self.assertEqual((after, count), ("[Home](../README.md?raw=1#topic)", 1))
        self.assertEqual(audit.nav_page_to_file("foundations/causal-structural/causalstock"),
                         audit.ROOT / "foundations/causal-structural/causalstock.md")

    def test_generator_emits_github_links_without_postprocessing(self):
        # Keep the generator fixture independent of model clients and source caches.
        stub = types.ModuleType("distill_pass_b")
        stub.slugify = lambda item: item["slug"]
        spec = importlib.util.spec_from_file_location(
            "navigation_test_gen_overviews", Path(__file__).with_name("gen_overviews.py"))
        generator = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"distill_pass_b": stub}):
            spec.loader.exec_module(generator)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data/distill").mkdir(parents=True)
            (root / "foundations/test").mkdir(parents=True)
            (root / "foundations/test/example.md").write_text("# Example", encoding="utf-8")
            (root / "data/distill/one.json").write_text(json.dumps({
                "zone": "test", "slug": "example", "title": "Example", "rating": "⚡"
            }), encoding="utf-8")
            with patch.object(generator, "ROOT", root), patch.object(
                    generator, "ZONES", {"test": {"name": "Test"}}), contextlib.redirect_stdout(io.StringIO()):
                generator.main()
            zone = root / "foundations/test/overview.md"
            index = root / "foundations/overview.md"
            self.assertIn("[Example](example.md)", zone.read_text(encoding="utf-8"))
            self.assertIn("[Test](test/overview.md)", index.read_text(encoding="utf-8"))
            self.assertEqual(audit.check_broken_links([zone, index]), [])

    def test_readme_graph_reaches_every_existing_method(self):
        methods = {p.resolve() for p in audit.ROOT.glob("foundations/*/*.md")
                   if p.name != "overview.md"}
        seen = set()
        pending = [audit.ROOT / "README.md"]
        while pending:
            path = pending.pop().resolve()
            if path in seen:
                continue
            seen.add(path)
            text = re.sub(r"```.*?```|~~~.*?~~~", "", path.read_text(encoding="utf-8"), flags=re.S)
            for match in audit.LINK_RE.finditer(text):
                target = match.group(1)
                if target.startswith(("http://", "https://", "mailto:", "tel:", "#")):
                    continue
                resolved = audit.resolve_github_target(path, target)
                if isinstance(resolved, Path) and resolved.is_file() and resolved.suffix in audit.DOC_EXTS:
                    pending.append(resolved)
        self.assertFalse(methods - seen, sorted(str(p.relative_to(audit.ROOT)) for p in methods - seen))


if __name__ == "__main__":
    unittest.main()
