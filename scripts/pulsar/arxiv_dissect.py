#!/usr/bin/env python3
"""#1  arXiv ⚡ -> 一手全文自主解構 pipeline.

Reads the hot (⚡) items the weekly radar appended to data/radar_queue.json, fetches each
paper's FULL TEXT (arxiv.org/html -> ar5iv -> abs-abstract fallback), ingests it as a QuantML
raw record (data/raw/arxiv_<id>_1.json), then REUSES the existing pipeline unchanged:
  Pass A (qwen classify -> zone/5-axis/rating) -> patch source.origin=arxiv -> Pass B (writes a
  first-hand dissection page; header + body-length are origin-aware in distill_pass_b.py).

This is the leverage move: QuantML gives second-hand digests (+~3/day); this gives first-hand,
primary-source dissections straight off arXiv -- the same intake shape that lets VLA-Handbook grow.

Downstream (fingerprint / mermaid / overviews / nav / resolver / gate / commit) is run by the
caller (radar_weekly.sh) so this script stays a pure content-producer and is trivially resumable:
raw existence skips re-fetch, distill existence skips Pass A, page existence skips Pass B.

Usage:
  python3.11 arxiv_dissect.py [--limit N] [--ids 2607.15195,2607.13929] [--ingest-only] [--workers W]
  python3.11 arxiv_dissect.py --refresh-stale --limit N
"""
import json, re, sys, html, time, pathlib, argparse, urllib.request, urllib.parse, hashlib
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import distill_pass_a as PA
import distill_pass_b as PB

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DIS = ROOT / "data" / "distill"
QUEUE = ROOT / "data" / "radar_queue.json"
OA_QUEUE = ROOT / "data" / "oa_queue.json"     # journal ⚡ papers with an Unpaywall OA pdf
POS_BASE = 100000     # arXiv pos band, far above QuantML (~419) -> never collides with corpus pos
INGEST_ERRORS = []
OA_POS_BASE = 200000  # OA-journal band, disjoint from both
UA = {"User-Agent": "Mozilla/5.0 (Trading-Handbook research bot)"}


class _Text(HTMLParser):
    """Generic HTML -> readable text (arXiv/ar5iv have no js_content div, so we can't reuse
    fetch_article's WeChat extractor). Drops script/style/nav chrome, keeps paragraph breaks."""
    SKIP = {"script", "style", "head", "nav", "footer", "noscript", "annotation"}

    def __init__(self):
        super().__init__(); self.parts = []; self.skip = 0; self.math_alt_depth = 0

    def handle_starttag(self, t, a):
        if self.math_alt_depth:
            if t == 'math':
                self.math_alt_depth += 1
            return
        if t == 'math' and not self.skip and dict(a).get('alttext') is not None:
            # LaTeXML includes both rendered MathML and a TeX annotation. Taking
            # both turns 1.0222 into 1.02221.0222. Use its exact accessible formula once.
            # TeX escapes a literal percent as \%; MathML renders the same %.
            # Preserve that visible unit so strict source-token checks can match it.
            formula = dict(a)['alttext'].replace(r'\%', '%')
            # Only math-node content is normalized. Plain text, lists, and
            # table-cell separators cannot become signed numerical evidence.
            signed_number = re.fullmatch(
                r'([-−])[ \t\u00a0\u2009\u202f]+(\d+(?:,\d{3})*(?:\.\d+)?%?)', formula)
            if signed_number:
                formula = ''.join(signed_number.groups())
            # LaTeXML may put only the minus in MathML and the digits in the
            # same cell's following text. Do not insert a new trailing space.
            # A following td/ltx_td still inserts its existing cell delimiter.
            self.parts.append(' ' + formula + ('' if formula in ('-', '−') else ' '))
            self.math_alt_depth = 1
            return
        if t in self.SKIP:
            self.skip += 1
        elif not self.skip:
            # LaTeXML uses both semantic tables and span/div tables for layout.
            classes = set((dict(a).get('class') or '').split()) if t in ('span', 'div') else set()
            if t in ('td', 'th') or classes.intersection({'ltx_td', 'ltx_th'}):
                self.parts.append('\t')
            elif 'ltx_tr' in classes or t in ("p", "br", "div", "section", "li", "h1", "h2", "h3", "h4", "tr", "table"):
                self.parts.append("\n")

    def handle_endtag(self, t):
        if self.math_alt_depth:
            if t == 'math':
                self.math_alt_depth -= 1
            return
        if t == 'table' and not self.skip:
            self.parts.append('\n\n')
        if t in self.SKIP and self.skip > 0:
            self.skip -= 1

    def handle_data(self, d):
        if not self.skip and not self.math_alt_depth and d.strip():
            self.parts.append(d.replace('\t', ' '))


# arXiv / ar5iv page chrome that leaks into the text extract -- strip so qwen sees only the paper.
_BOILER = [
    r"Skip to main content", r"Press Enter to search[^\n]*", r"Advanced search",
    r"Search arXiv", r"Report GitHub Issue.?", r"Content selection saved[^\n]*",
    r"arXiv is now an independent nonprofit.*?Learn more.?", r"Back to arXiv",
    r"View a PDF of the paper titled.*?View PDF", r"Bibliographic.*?Tools", r"Bibliographic Explorer.*",
    r"License:\s*arXiv\.org perpetual[^\n]*", r"These authors contributed equally\.",
    r"\d+footnotemark:\s*\d+", r"Learn more.?",
]
_BOILER_RE = re.compile("|".join(_BOILER), re.S)


def html_to_text(h):
    p = _Text(); p.feed(h)
    s = html.unescape("".join(p.parts))
    s = _BOILER_RE.sub("", s)
    # Consume only the synthetic separator before the first cell.
    # Spaces around MathML must not erase tab boundaries or empty cells.
    s = re.sub(r" {2,}", " ", s)
    s = s.replace(" \t", "\t").replace("\t ", "\t")
    s = re.sub(r"\n *\t?", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _fetch(url, timeout=30, retries=3):
    """(bytes, final_url). ar5iv is flaky under load -> retry with backoff. final_url matters:
    ar5iv redirects to arxiv.org/abs/<id> when no HTML render exists yet (paper too new)."""
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            r = urllib.request.urlopen(req, timeout=timeout)
            return r.read(), r.geturl()
        except Exception as e:
            last = e
            if i < retries - 1:
                time.sleep(2.5 * (i + 1))
    raise last


def _pdf_text(pdf_bytes):
    """PDF -> reading-order text via poppler's pdftotext (primary-source path for HTML-less papers)."""
    import subprocess
    p = subprocess.run(["pdftotext", "-q", "-nopgbrk", "-", "-"],
                       input=pdf_bytes, capture_output=True, timeout=150)
    txt = p.stdout.decode("utf-8", "replace")
    txt = _BOILER_RE.sub("", txt)
    txt = re.sub(r"-\n(?=[a-z])", "", txt)       # de-hyphenate line-wrapped words
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    txt = re.sub(r"[ \t]{2,}", " ", txt)
    return txt.strip()


def fetch_fulltext(item):
    """(body, kind). kind in {fulltext-html, fulltext-pdf, abstract-only, none}.
    Order: HTML mirror (best reading text) -> PDF (reliable for HTML-less new papers) -> abstract."""
    tid = item["id"]
    vurl = item.get("abs_url", "")
    m = re.search(r"/(\d{4}\.\d{4,5}(?:v\d+)?)$", vurl)
    vid = m.group(1) if m else tid
    best = ""
    for u in (f"https://arxiv.org/html/{vid}", f"https://ar5iv.org/html/{vid}",
              f"https://ar5iv.labs.arxiv.org/html/{vid}"):
        try:
            data, final = _fetch(u)
            if "/abs/" in final:        # ar5iv bounced to the abstract page -> no HTML render, skip
                continue
            if urllib.parse.urlsplit(final).hostname not in {'arxiv.org', 'ar5iv.org', 'ar5iv.labs.arxiv.org'}:
                continue
            txt = html_to_text(data.decode("utf-8", "replace"))
            if not re.search(r'arXiv:\s*' + re.escape(vid) + r'(?!\d)', txt):
                continue
            if len(txt) > len(best):
                best = txt
            if len(best) > 8000:
                break
        except Exception:
            pass
    if len(best) > 3000:
        return best, "fulltext-html"
    # PDF fallback -- first-hand full text when no HTML exists (common for brand-new q-fin papers)
    try:
        data, _ = _fetch(f"https://arxiv.org/pdf/{vid}", timeout=60)
        if data[:5] == b"%PDF-":
            txt = _pdf_text(data)
            if len(txt) > 2500:
                return txt, "fulltext-pdf"
    except Exception:
        pass
    # abstract-only last resort
    try:
        h, _ = _fetch(f"https://arxiv.org/abs/{vid}")
        h = h.decode("utf-8", "replace")
        m = re.search(r'<blockquote class="abstract[^"]*">(.*?)</blockquote>', h, re.S)
        ab = html_to_text(m.group(1)) if m else ""
        if len(ab) > 120:
            return "（僅取得摘要，正文未抓到）\n\n" + ab, "abstract-only"
    except Exception:
        pass
    return "", "none"


def ingest(item, seq):
    """Write data/raw/arxiv_<id>_1.json in QuantML raw schema. Returns (msgid, status)."""
    tid = item["id"]
    msgid = f"arxiv_{tid}"
    out = RAW / f"{msgid}_1.json"
    old = json.loads(out.read_text()) if out.exists() else None
    if old and len(old.get('body', '')) > 800 and old.get('source_kind', '').startswith('fulltext'):
        if old['source_kind'] != 'fulltext-html' or old.get('extraction_version') == PB.HTML_TEXT_VERSION:
            return msgid, 'cached'
    body, kind = fetch_fulltext(item)
    if not kind.startswith("fulltext") or len(body) < 400:
        return msgid, "fetch-fail"
    rec = {"pos": POS_BASE + seq, "msgid": msgid, "itemidx": "1",
           "title": item["title"], "wechat_title": item["title"],
           "date": item.get("date", ""),
           "url": item.get("abs_url") or f"https://arxiv.org/abs/{tid}",
           "chars": len(body), "body": body, "source_kind": kind,
           "extraction_version": PB.HTML_TEXT_VERSION,
           "body_sha256": hashlib.sha256(body.encode('utf-8')).hexdigest()}
    RAW.mkdir(parents=True, exist_ok=True)
    if old:
        backup = ROOT / 'data/source-cache-backups' / (out.name + '.' + hashlib.sha256(out.read_bytes()).hexdigest())
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            backup.write_bytes(out.read_bytes())
    from _health import atomic
    atomic(out, rec)
    return msgid, kind


def refresh_stale(limit):
    """Refetch classified, unpublished arXiv HTML using the stored paper URL."""
    ledger = PB.load_attempts()["items"]
    candidates = []
    for metadata in sorted(DIS.glob('arxiv_*.json')):
        metadata_bytes = metadata.read_bytes()
        row = json.loads(metadata_bytes)
        msgid = metadata.stem
        match = re.fullmatch(r'arxiv_(\d{4}\.\d{4,5})', msgid)
        if (not match or row.get('msgid') != msgid or (row.get('source') or {}).get('origin') != 'arxiv'
                or not row.get('page_worthy') or row.get('rating') not in ('⚡', '🔧')
                or row.get('dup_of') or PB.output_path(row).exists()):
            continue
        path = RAW / (msgid + '_1.json')
        if not path.is_file():
            continue
        source_bytes = path.read_bytes()
        source = json.loads(source_bytes)
        if source.get('source_kind') != 'fulltext-html' or source.get('extraction_version') == PB.HTML_TEXT_VERSION:
            continue
        fingerprint = PB.input_fingerprint((metadata, metadata_bytes), (path, source_bytes))
        last = ledger.get(msgid)
        time_ns = last['attempted_at_ns'] if last and last['fingerprint'] == fingerprint else 0
        candidates.append((time_ns, source.get('date', ''), msgid, match[1], source, row, fingerprint))
    candidates.sort(key=lambda c: (c[1], c[2]), reverse=True)
    candidates.sort(key=lambda c: c[0])
    refreshed = 0
    for _, _, msgid, paper, source, row, fingerprint in candidates[:limit]:
        PB.record_attempt(row, fingerprint)
        url = source.get('url', '')
        if (not isinstance(url, str)
                or not re.fullmatch(r'https://arxiv\.org/abs/' + re.escape(paper) + r'(?:v[1-9][0-9]*)?', url)
                or row.get('url') != url or source.get('msgid') != msgid or source.get('itemidx') != '1'):
            INGEST_ERRORS.append('arxiv_refresh_identity_mismatch')
            print('ARXIV_REFRESH', msgid, 'identity_mismatch', flush=True)
            continue
        _, kind = ingest({'id': paper, 'abs_url': url, 'title': source['title'], 'date': source['date']},
                         source['pos'] - POS_BASE)
        if kind not in ('fulltext-html', 'fulltext-pdf', 'cached'):
            INGEST_ERRORS.append('arxiv_refresh_unavailable')
        else:
            refreshed += 1
        print('ARXIV_REFRESH', msgid, kind, flush=True)
    print(f'ARXIV_REFRESH eligible={len(candidates)} refreshed={refreshed} deferred={max(0, len(candidates) - limit)}',
          flush=True)


def patch_origin(msgid, tid):
    """Pass A rewrites `source` from qwen output (no origin) -> stamp it back so Pass B renders the
    arXiv-origin header/body-length. Returns the distill dict, or None if Pass A produced none."""
    f = DIS / f"{msgid}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    src = d.setdefault("source", {})
    src["origin"] = "arxiv"
    src["arxiv"] = tid
    f.write_text(json.dumps(d, ensure_ascii=False, indent=2))
    return d


# ---------------- OA-journal branch (Unpaywall pdfs queued by journal_radar.py) ----------------

def oa_key(doi):
    return re.sub(r"[^A-Za-z0-9]+", "_", doi).strip("_").lower()


def ingest_oa(entry, seq):
    """Try each OA pdf candidate (repository copies first; publisher-hosted ones 403 this IP)
    -> pdftotext -> QuantML-schema raw. Returns (msgid, status)."""
    doi = entry["doi"]
    msgid = f"oa_{oa_key(doi)}"
    out = RAW / f"{msgid}_1.json"
    if out.exists() and len(json.loads(out.read_text()).get("body", "")) > 800 and json.loads(out.read_text()).get("source_kind", "").startswith("fulltext"):
        return msgid, "cached"
    cands = entry.get("pdf_candidates") or ([entry["pdf"]] if entry.get("pdf") else [])
    data = b""
    for cu in cands:
        try:
            data, _ = _fetch(cu, timeout=90, retries=2)
        except Exception:
            continue
        if data[:5] != b"%PDF-":
            # some OA links serve a landing page; try one embedded pdf link
            try:
                h = data.decode("utf-8", "replace")
                m = re.search(r'href="([^"]+\.pdf[^"]*)"', h)
                if m:
                    data, _ = _fetch(urllib.request.urljoin(cu, m.group(1)), timeout=90, retries=2)
            except Exception:
                pass
        if data[:5] == b"%PDF-":
            break
    if data[:5] != b"%PDF-":
        return msgid, "no-fetchable-pdf"
    txt = _pdf_text(data)
    if len(txt) < 2500:
        return msgid, "too-short"
    rec = {"pos": OA_POS_BASE + seq, "msgid": msgid, "itemidx": "1",
           "title": entry["title"], "wechat_title": entry["title"],
           "date": entry.get("date", ""), "url": f"https://doi.org/{doi}",
           "chars": len(txt), "body": txt, "source_kind": "fulltext-pdf"}
    RAW.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=2))
    return msgid, "fulltext-pdf"


def patch_origin_oa(msgid, entry):
    """Stamp origin=oa + authoritative journal/doi metadata onto the distill record."""
    f = DIS / f"{msgid}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    src = d.setdefault("source", {})
    src["origin"] = "oa"
    src["doi"] = entry["doi"]
    src["venue"] = entry.get("journal") or src.get("venue")   # journal name is authoritative
    if not d.get("slug_override"):
        # english title -> meaningful slug (otherwise slugify falls back to ugly art-<pos>)
        s = re.sub(r"[^a-zA-Z0-9]+", "-", entry.get("title", "")).strip("-").lower()
        words = [w for w in s.split("-") if w][:7]
        if len("-".join(words)) > 4:
            d["slug_override"] = "-".join(words)
    f.write_text(json.dumps(d, ensure_ascii=False, indent=2))
    return d


def run_oa(limit, workers):
    q = json.load(open(OA_QUEUE)) if OA_QUEUE.exists() else []
    todo = []
    for e in q:
        if (DIS / f"oa_{oa_key(e['doi'])}.json").exists():
            continue
        if e.get("attempts", 0) >= 3:
            INGEST_ERRORS.append('oa_retry_exhausted')
            print('OA_SOURCE_BLOCKED', e['doi'], 'retry_exhausted', flush=True)
            continue
        todo.append(e)
    todo.sort(key=lambda e: e.get("date", ""), reverse=True)
    if limit:
        todo = todo[:limit]
    if not todo:
        print("oa_dissect: no runnable items; exhausted sources remain failed"
              if INGEST_ERRORS else "oa_dissect: nothing to do")
        return
    print(f"oa_dissect: {len(todo)} paper(s)", flush=True)
    ingested = []
    for seq, e in enumerate(todo):
        msgid, st = ingest_oa(e, seq)
        print(f"  ingest oa {e['doi'][:34]:>34} [{st}]  {e['title'][:44]}", flush=True)
        if st in ("fulltext-pdf", "cached"):
            ingested.append((e, msgid))
        else:
            INGEST_ERRORS.append('oa_fulltext_unavailable')
            e["attempts"] = e.get("attempts", 0) + 1   # bounded retries across weeks
    OA_QUEUE.write_text(json.dumps(q, ensure_ascii=False, indent=1))
    if not ingested:
        return
    print("Pass A (classify) ...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(PA.do_one, RAW / f"{mid}_1.json") for _, mid in ingested]):
            fu.result()
    pages = []
    for e, mid in ingested:
        d = patch_origin_oa(mid, e)
        if d and d.get("page_worthy") and d.get("rating") in ("⚡", "🔧"):
            pages.append(d)
        else:
            print(f"  gate: {e['doi']} rating={(d or {}).get('rating','?')} -> no page", flush=True)
    print(f"Pass B (dissect) on {len(pages)} page(s) ...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(PB.do_one, d) for d in pages]):
            fu.result()
    print(f"oa_dissect done: ingested={len(ingested)} pages_attempted={len(pages)} "
          f"pageB_ok={PB._n['ok']} pageB_fail={PB._n['fail']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=8, help="max papers per run (0 = all queued)")
    ap.add_argument("--ids", type=str, default="", help="comma arXiv ids; overrides queue")
    ap.add_argument("--ingest-only", action="store_true", help="fetch+raw only, skip qwen")
    ap.add_argument("--refresh-stale", action="store_true", help="refetch stale HTML for unpublished classified arXiv papers")
    ap.add_argument("--oa", action="store_true", help="process the OA-journal queue instead of arXiv")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    if args.refresh_stale:
        if args.oa or args.ids or args.ingest_only or not 1 <= args.limit <= 30:
            ap.error("--refresh-stale requires a limit from 1 to 30 and no other intake mode")
        refresh_stale(args.limit)
        return

    if args.oa:
        run_oa(args.limit, args.workers)
        return

    if args.ids:
        wanted = [i.strip() for i in args.ids.split(",") if i.strip()]
        q = json.load(open(QUEUE)) if QUEUE.exists() else []
        by_id = {it["id"]: it for it in q}
        items = [by_id.get(i, {"id": i, "title": i, "abs_url": f"https://arxiv.org/abs/{i}", "date": ""})
                 for i in wanted]
    else:
        q = json.load(open(QUEUE)) if QUEUE.exists() else []
        # skip ones already turned into a distill record (resume); newest first
        items = [it for it in q if not (DIS / f"arxiv_{it['id']}.json").exists()]
        items.sort(key=lambda it: it.get("date", ""), reverse=True)
    if args.limit:
        items = items[:args.limit]
    if not items:
        print("arxiv_dissect: nothing to do (queue drained)"); return

    print(f"arxiv_dissect: {len(items)} paper(s)", flush=True)
    ingested = []  # (item, msgid)
    for seq, it in enumerate(items):
        msgid, st = ingest(it, seq)
        print(f"  ingest {it['id']:>14} [{st}]  {it['title'][:52]}", flush=True)
        if st.startswith("fulltext") or st == "cached":
            ingested.append((it, msgid))
        else:
            INGEST_ERRORS.append('arxiv_fulltext_unavailable')
    if args.ingest_only or not ingested:
        print(f"ingested {len(ingested)} raw record(s); qwen skipped"); return

    # Pass A (classify) on just the new arXiv raws -- do_one skips any that already have a distill.
    print("Pass A (classify) ...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(PA.do_one, RAW / f"{mid}_1.json") for _, mid in ingested]
        for fu in as_completed(futs):
            fu.result()

    # Stamp origin=arxiv, then Pass B on page-worthy ⚡/🔧 (mirror the daily gate; junk stays out).
    pages = []
    for it, mid in ingested:
        d = patch_origin(mid, it["id"])
        if d and d.get("page_worthy") and d.get("rating") in ("⚡", "🔧"):
            pages.append(d)
        else:
            r = (d or {}).get("rating", "?")
            print(f"  gate: {it['id']} rating={r} page_worthy={(d or {}).get('page_worthy')} -> no page", flush=True)
    print(f"Pass B (dissect) on {len(pages)} page(s) ...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(PB.do_one, d) for d in pages]
        for fu in as_completed(futs):
            fu.result()
    print(f"arxiv_dissect done: ingested={len(ingested)} pages_attempted={len(pages)} "
          f"pageB_ok={PB._n['ok']} pageB_skip={PB._n['skip']} pageB_fail={PB._n['fail']}", flush=True)


if __name__ == "__main__":
    main()
    sys.exit(1 if INGEST_ERRORS or PA._stats["fail"] or PB._n["fail"] else 0)
