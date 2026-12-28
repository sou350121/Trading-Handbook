#!/usr/bin/env python3
"""Practitioner Radar — weekly quant-practitioner blog/institute digest.

Aggregates curated RSS/Atom feeds (scripts/pulsar/radar_feeds.json), dedupes,
qwen-classifies each fresh item into a handbook zone + one-line Chinese take,
and publishes radar/practitioner/<ISO-year>-W<week>.md (links + OUR takes only —
never article body text; copyright-safe).

Design:
  * stdlib only, python3.11, resumable.
  * Per-feed try/except — one dead feed never kills the run.
  * Dedupe set persisted at data/radar_prac_seen.json (link-hash).
  * Classified items persisted per ISO week at data/radar_prac_state.json so a
    same-week rerun regenerates the page deterministically (idempotent) without
    re-spending qwen calls.
  * Private per-feed checkpoints survive incomplete runs. Only a complete feed
    advances seen, page state and coverage in the rollback-protected transaction.

Usage:
  python3.11 practitioner_radar.py [--days 8] [--cap 60] [--week 2026-W29]
                                   [--dry-run] [--no-llm]
"""
import argparse
import datetime as dt
import hashlib
import html
import json
import pathlib
import re
import secrets
import sys
import time
import urllib.error
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _qwen import ask, MODEL  # noqa: E402
from _deepseek import billing_paused

import _health

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
FEEDS_FILE = HERE / "radar_feeds.json"
DATA = ROOT / "data"
SEEN_FILE = DATA / "radar_prac_seen.json"          # gitignored (data/*)
STATE_FILE = DATA / "radar_prac_state.json"        # gitignored (data/*)
OUT_DIR = ROOT / "radar" / "practitioner"          # published pages

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

# 10 canonical handbook zones (foundations/<slug>) + Chinese labels + one-line scope.
ZONES = [
    ("time-series-forecasting",     "时序预测",     "价格/收益率/波动率序列建模，Transformer/RNN/状态空间/频域架构"),
    ("graph-networks",              "图网络",       "股票关系图/产业链/共现图，异构图与动态图做预测与组合"),
    ("reinforcement-learning",      "强化学习",     "DRL/MARL 做选股调仓做市执行对冲，奖励设计与环境模拟"),
    ("llm-agentic",                 "大模型智能体", "LLM 做因子挖掘/情绪/研报/RAG 与多智能体交易工作流"),
    ("market-microstructure",       "微观高频",     "限价订单簿/订单流/做市/高频套利/流动性与价格形成"),
    ("factor-mining",               "因子挖掘",     "公式型 Alpha/AutoML/风格因子/信号衰减与拥挤度"),
    ("portfolio-optimization",      "组合优化",     "均值方差/风险平价/BL/执行算法/多资产轮动配置"),
    ("causal-structural",           "因果结构",     "因果发现/反事实/结构 VAR/事件对价格的因果路径"),
    ("evaluation-benchmarks",       "评测基准",     "回测防穿越/样本外/过拟合检测/鲁棒性/基准与衰减归因"),
    ("data-generation-augmentation","数据生成",     "GAN/扩散合成金融时序/插补/增强/分布外泛化"),
]
ZONE_SLUGS = {z[0] for z in ZONES}
ZONE_NAME = {z[0]: z[1] for z in ZONES}
ZONE_NAME["meta"] = "行业/职业/工具"  # non-zone bucket
ZONE_ORDER = [z[0] for z in ZONES] + ["meta"]

CLASSIFY_SYSTEM = (
    "你是量化交易手册的策展编辑。只根据给定的标题与来源，判断这条博客/机构文章是否是"
    "真正的量化交易/投资研究内容（不是产品营销/招聘/公司公告/纯新闻）。"
    "然后把它归入下面某一个方法族 zone，或 meta（行业动态/职业/工具，不属于具体方法族）。"
    "仅做题名层的主题判断和导览；不得补充题名未支持的发现、数字或结论，不得声称已读全文或已听访谈。"
    "只输出一个 JSON 对象，不要解释。"
)


# ---------- persistence ----------
def load_json(p, default):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def save_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(p)


def link_hash(url):
    return hashlib.sha1((url or "").strip().lower().encode("utf-8")).hexdigest()[:16]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def _progress_path(fid):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', fid):
        raise ValueError('invalid_practitioner_feed_id')
    return DATA / 'health/practitioner-pending' / (fid + '.json')


def _save_progress(fid, work):
    path = _progress_path(fid)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _health.atomic(path, work)


def _start_feed(feed, coverage, today, days):
    """An attempted download never advances the last committed coverage day."""
    fid = feed['id']
    path = _progress_path(fid)
    work = json.loads(path.read_bytes()) if path.exists() else None
    done = coverage.get(fid, {})
    start = today - dt.timedelta(days=days)
    if done:
        start = min(start, dt.date.fromisoformat(done['through']))
    elif fid == 'nber':
        # First use after upgrade. A download certificate alone does not prove
        # the entire feed was classified; replay its interval with seen dedupe.
        proof = DATA / 'health/nber-provenance.json'
        if proof.exists():
            last = json.loads(proof.read_bytes())
            start = min(start, dt.date.fromisoformat(last.get('window_start') or last['window_end']))
    if work and work['token'] != done.get('token'):
        if (work['version'] != 1 or work['feed'] != _digest(feed)
                or work['rows_sha256'] != _digest(work['rows'])):
            raise ValueError('practitioner_pending_source_changed')
        work['start'] = min(work['start'], start.isoformat())
        return work
    return {'version': 1, 'feed': _digest(feed), 'token': secrets.token_hex(16),
            'start': start.isoformat(), 'rows': {}, 'rows_sha256': _digest({}), 'results': {}}


def _classification_key(item):
    # The NBER catalog changes when unrelated papers arrive. Bind this row
    # (including its own author/date digest) and the actual classification policy.
    row = {k: v for k, v in item.items() if k != 'metadata_sha256'}
    return _digest([1, MODEL, CLASSIFY_SYSTEM, build_classify_prompt(item), row])


def _cached_result(work, key):
    saved = work['results'].get(key)
    if not isinstance(saved, dict):
        return None
    result = saved.get('result')
    if (saved.get('sha256') != _digest([key, result]) or not isinstance(result, dict)
            or set(result) != {'relevant', 'must_read', 'zone', 'one_liner_zh'}
            or type(result['relevant']) is not bool or type(result['must_read']) is not bool
            or not isinstance(result['zone'], str) or result['zone'] not in ZONE_NAME
            or not isinstance(result['one_liner_zh'], str) or not result['one_liner_zh'].strip()
            or len(result['one_liner_zh']) > 60):
        return None
    return result


# ---------- feed fetch + parse ----------
def strip_ns(tag):
    return tag.split("}")[-1].lower() if tag else ""


def _text(el):
    return (el.text or "").strip() if el is not None else ""


def _find_child(entry, names):
    for c in entry:
        if strip_ns(c.tag) in names:
            return c
    return None


def _find_all(entry, names):
    return [c for c in entry if strip_ns(c.tag) in names]


def parse_date(s):
    """Best-effort date parse -> date object (or None)."""
    if not s:
        return None
    s = s.strip()
    fmts = [
        "%a, %d %b %Y %H:%M:%S %z", "%a, %d %b %Y %H:%M:%S %Z",
        "%a, %d %b %Y %H:%M %z", "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S", "%Y-%m-%d",
    ]
    for f in fmts:
        try:
            d = dt.datetime.strptime(s, f)
            return d.date()
        except ValueError:
            continue
    # ISO 8601 fallback (handles fractional seconds / offsets like +00:00)
    try:
        s2 = s.replace("Z", "+00:00")
        return dt.datetime.fromisoformat(s2).date()
    except Exception:
        return None


def extract_link(entry):
    """Pick the best outbound/canonical link for an entry.

    Aggregators (Quantocracy) link OUT to the original blog. WordPress feeds
    expose that outbound target in <feedburner:origLink> / <link> is the
    aggregator permalink. We prefer, in order:
      1) Atom <link rel="alternate"> / first Atom link with href
      2) feedburner:origLink (outbound)
      3) plain <link> text (RSS2)
    """
    # Atom-style <link href=...>
    atom_alt = None
    atom_any = None
    for c in entry:
        if strip_ns(c.tag) == "link":
            href = c.attrib.get("href")
            rel = c.attrib.get("rel", "alternate")
            if href:
                if rel == "alternate" and atom_alt is None:
                    atom_alt = href
                if atom_any is None:
                    atom_any = href
    orig = _find_child(entry, {"origlink"})  # feedburner:origLink
    plain = None
    for c in entry:
        if strip_ns(c.tag) == "link" and (c.text or "").strip():
            plain = c.text.strip()
            break
    for cand in (plain, orig.text.strip() if orig is not None and orig.text else None,
                 atom_alt, atom_any):
        if cand and cand.startswith("http"):
            return cand
    return atom_alt or atom_any or plain or ""


def clean_title(t):
    t = html.unescape(t or "").strip()
    t = re.sub(r"\s+", " ", t)
    # feeds sometimes append " [PREMIUM]" / trailing markers — keep as-is (informative)
    return t


def parse_feed_document(feed_id, url, effective_url, raw, provenance):
    """Repair only the publisher's literal paragraph VT in an unused text field."""
    try:
        return ET.fromstring(raw)
    except ET.ParseError:
        canonical = 'https://blog.quantinsti.com/rss/'
        if (feed_id != 'quantinsti' or url != canonical or effective_url != canonical
                or provenance.get('http_status') != 200 or b'<!DOCTYPE' in raw.upper()
                or raw.count(b'\x0b') != 1 or b'<p>\x0b' not in raw):
            raise
        # Prove that the offending character belongs to the body CDATA.
        at = raw.index(b'\x0b')
        start = raw.rfind(b'<![CDATA[', 0, at)
        if start < 0 or b']]>' in raw[start:at]:
            raise
        marker = 'PULSAR_VT_' + hashlib.sha256(raw).hexdigest()
        if marker.encode() in raw:
            raise
        root = ET.fromstring(raw.replace(b'\x0b', marker.encode()))
        bodies = root.findall('./channel/item/{http://purl.org/rss/1.0/modules/content/}encoded')
        matches = [b for b in bodies if '<p>' + marker in (b.text or '')]
        if (root.tag != 'rss' or len(root.findall('channel')) != 1
                or root.findtext('channel/link') != 'https://blog.quantinsti.com/'
                or len(matches) != 1 or len(matches[0]) or matches[0].text.count(marker) != 1):
            raise
        matches[0].text = matches[0].text.replace(marker, ' ')
        provenance['normalization'] = 'quantinsti_single_body_vt_to_space'
        return root


def fetch_feed(feed, days):
    """Return list of {feed_id, feed_name, title, link, date} within `days`.

    Never raises: per-feed failures are caught and logged.
    """
    if feed['id'] == 'finominal':
        try:
            import _finominal
            items, proof = _finominal.fetch(feed, days)
            _health.atomic(DATA / 'health/feed-finominal.json', proof)
            return items, 'ok'
        except (OSError, ValueError) as error:
            print('  FINOMINAL-FAIL ' + type(error).__name__, file=sys.stderr)
            return [], 'official-publication-verification-failed'
    if feed['id'] == 'nber':
        try:
            import _nber_listing
            items, proof = _nber_listing.fetch(
                feed, days, lambda data: _health.atomic(DATA / 'health/nber-listing-incomplete.json', data))
            if 'coverage_through' in proof:
                for item in items:
                    item['coverage_through'] = proof['coverage_through']
            _health.atomic(DATA / 'health/nber-provenance.json', proof)
            _health.atomic(DATA / 'health/feed-nber.json', {
                **proof, 'status': 'verified',
                'checked_at': dt.datetime.now(dt.timezone.utc).isoformat()})
            return items, 'ok'
        except Exception as error:
            receipt = getattr(error, 'receipt', None)
            if not isinstance(receipt, dict):
                receipt = {'status': 'verification_failed',
                           'checked_at': dt.datetime.now(dt.timezone.utc).isoformat(),
                           'error_type': type(error).__name__,
                           'scope': 'official w-series metadata, not full text'}
            _health.atomic(DATA / 'health/feed-nber.json', receipt)
            print('  NBER-FAIL ' + type(error).__name__, file=sys.stderr)
            return [], 'official-metadata-verification-failed'
    url = feed["url"]
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": UA,
                          "Accept": "application/rss+xml,application/atom+xml,application/xml,text/xml,*/*"})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read(8_000_001)
            content_type = r.headers.get('Content-Type', '').lower()
            effective = urllib.parse.urlsplit(r.geturl())
            provenance = {'source_url': url, 'effective_host': effective.hostname,
                          'effective_path': effective.path, 'http_status': r.status,
                          'retrieved_at': dt.datetime.now(dt.timezone.utc).isoformat(),
                          'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
        if len(raw) > 8_000_000:
            return [], 'feed-response-too-large'
        if 'text/html' in content_type:
            status = 'redirected-to-html' if effective.hostname != urllib.parse.urlsplit(url).hostname else 'html-not-feed'
            _health.atomic(DATA / 'health' / ('feed-' + feed['id'] + '.json'), {**provenance, 'status': status})
            return [], status
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"  FEED-FAIL {feed['id']:<18} {type(e).__name__}: {e}", file=sys.stderr)
        return [], "fetch-fail"
    try:
        root = parse_feed_document(feed['id'], url, effective.geturl(), raw, provenance)
    except ET.ParseError as e:
        print(f"  PARSE-FAIL {feed['id']:<18} {e}", file=sys.stderr)
        return [], "parse-fail"

    if strip_ns(root.tag).lower() not in {"rss", "rdf", "feed"}:
        return [], "invalid-feed"
    if feed['id'] == 'validea-excess-returns':
        channel = root.find('channel')
        if channel is None or clean_title(channel.findtext('title', '')) != 'Excess Returns':
            return [], 'publisher-identity-mismatch'
    _health.atomic(DATA / 'health' / ('feed-' + feed['id'] + '.json'), {**provenance, 'status': 'parsed'})
    cutoff = dt.date.today() - dt.timedelta(days=days)
    items = []
    # iterate any <item> (RSS2 / RSS1-RDF) and <entry> (Atom) anywhere in tree
    for entry in root.iter():
        tag = strip_ns(entry.tag)
        if tag not in ("item", "entry"):
            continue
        title_el = _find_child(entry, {"title"})
        title = clean_title(_text(title_el))
        if not title:
            _health.fail(feed['id'], 'article_title_missing')
            continue
        link = extract_link(entry)
        if not link:
            _health.fail(feed['id'], 'article_link_missing')
            continue
        # date fields: pubDate / dc:date / published / updated / date
        date_el = _find_child(entry, {"pubdate", "date", "published", "updated"})
        d = parse_date(_text(date_el))
        if d is None:
            _health.fail(feed["id"], "publication_date_missing")
            continue
        if d > dt.date.today():
            _health.fail(feed["id"], "publication_date_future")
            continue
        if d < cutoff:
            continue
        items.append({
            "feed_id": feed["id"],
            "feed_name": feed["name"],
            "title": title,
            "link": link.strip(),
            "date": d.isoformat() if d else "",
        })
    return items, "ok"


import signal


def _alarm_raise(_s, _f):
    raise TimeoutError("qwen hard wall-clock timeout")


# ---------- qwen classify ----------
def build_classify_prompt(item):
    zlines = "\n".join(f"  - {slug} ({name}): {scope}" for slug, name, scope in ZONES)
    return (
        f"公开条目标题: {item['title']}\n"
        f"来源博客/机构: {item['feed_name']}\n\n"
        f"可选 zone（方法族）:\n{zlines}\n"
        f"  - meta (行业/职业/工具): 行业动态、职业发展、工具/数据平台、访谈，不属于具体方法族\n\n"
        "输出 JSON:\n"
        "{\n"
        '  "relevant": true/false,   // 是否为真正的量化交易/投资研究内容（排除产品营销/招聘/公告/纯新闻）\n'
        '  "zone": "上面某个 slug 或 meta",\n'
        '  "one_liner_zh": "≤40字中文，讲清这条内容的机制/要点，不要复述标题",\n'
        '  "must_read": true/false   // 是否对实盘或方法论有较强启发、值得本周优先读\n'
        "}"
    )


def parse_json(raw):
    t = raw.strip()
    if t.startswith("```"):
        t = t.split("```", 2)[-1] if t.count("```") >= 2 else t.strip("`")
        if t.lstrip().startswith("json"):
            t = t.lstrip()[4:]
    i, j = t.find("{"), t.rfind("}")
    return json.loads(t[i:j + 1])


def classify(item):
    old = signal.signal(signal.SIGALRM, _alarm_raise)
    signal.alarm(85)
    prompt = build_classify_prompt(item)
    try:
        for attempt in range(2):
            raw = ask(prompt, system=CLASSIFY_SYSTEM, thinking=False,
                      temperature=0.1, max_tokens=220, json_mode=True,
                      timeout=55 if attempt == 0 else 25, retries=1)
            result = parse_json(raw)
            if type(result.get("relevant")) is not bool or type(result.get("must_read")) is not bool:
                raise ValueError("classification_boolean_invalid")
            zone = result.get("zone")
            if zone in ZONE_SLUGS or zone == "meta":
                break
            if attempt:
                raise ValueError("classification_zone_invalid")
            prompt += "\nzone must be exactly one of: " + ", ".join([*sorted(ZONE_SLUGS), "meta"])
        if not isinstance(result.get("one_liner_zh"), str) or not result["one_liner_zh"].strip():
            raise ValueError("classification_summary_missing")
        summary = result["one_liner_zh"].strip()
        if len(summary) > 60:
            summary = summary[:58] + "\u2026"
        return {
            "relevant": result["relevant"],
            "zone": zone,
            "one_liner_zh": summary,
            "must_read": result["must_read"],
        }
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


# ---------- ISO week helpers ----------
def iso_week_key(d=None):
    d = d or dt.date.today()
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def week_range(week_key):
    """Return (monday_date, sunday_date) for an ISO week key like 2026-W29."""
    y, w = week_key.split("-W")
    y, w = int(y), int(w)
    monday = dt.date.fromisocalendar(y, w, 1)
    sunday = dt.date.fromisocalendar(y, w, 7)
    return monday, sunday


# ---------- markdown rendering ----------
def md_escape_cell(s):
    return (s or "").replace("|", "\\|").replace("\n", " ").strip()


def render_weekly(week_key, items, feeds, failed_feeds=()):
    """items: list of enriched dicts (relevant only). Deterministic ordering."""
    mon, sun = week_range(week_key)
    lines = []
    lines.append(f"# 实践者雷达 · {week_key}")
    lines.append("")

    if failed_feeds:
        names = [f['name'] for f in feeds if f['id'] in failed_feeds]
        lines.append('> **來源覆蓋未完成**：' + '、'.join(names) +
                     ' 本次未完成取得／核驗／分類。下列僅保留已核驗項目；'
                     '失敗來源的既有收錄不代表本次已更新，缺項不代表沒有新研究。')
        lines.append('')
    lines.append(f"> 掃描批次 {week_key}（收錄日期以各項原文為準，非發布周統計） · "
                 "量化从业者博客/机构精选 · 仅标题+链接+我们的一句话解读（不转载正文）")
    lines.append("")
    if any(it['feed_id'] == 'nber' for it in items):
        lines.append('NBER 僅核對書目，未據此宣稱讀過全文。來源為[官方書目與日期表](https://www.nber.org/research/data/nber-working-papers-and-chapters-metadata)與 RSS，'
                     '或[官方論文清單](https://www.nber.org/papers)與逐篇引用資料。')
        lines.append('')
    if any(it['feed_id'] == 'validea-excess-returns' for it in items):
        lines.append('Validea / Excess Returns 為主站連結的官方訪談節目；只提供題名層主題導覽，'
                     '未聽錄音、未讀逐字稿，不代表已核驗訪談結論，也不代表取回原 Blog。')
        lines.append('')

    # per-source counts (deterministic: by feed order in config, then id)
    fid_order = {f["id"]: i for i, f in enumerate(feeds)}
    counts = {}
    for it in items:
        counts[it["feed_id"]] = counts.get(it["feed_id"], 0) + 1
    if counts:
        parts = []
        for fid in sorted(counts, key=lambda k: (fid_order.get(k, 999), k)):
            name = next((f["name"] for f in feeds if f["id"] == fid), fid)
            parts.append(f"{name} {counts[fid]}")
        lines.append("**本週來源計數**: " + " · ".join(parts))
        lines.append("")

    # deterministic sort inside any group: date desc (empty last), then title
    def sort_key(it):
        return (it.get("date", "") == "",
                _neg_date(it.get("date", "")), it["title"].lower())

    # ⚡ 本週必讀
    must = [it for it in items if it.get("must_read")]
    must.sort(key=sort_key)
    if must:
        lines.append("## ⚡ 本週必讀")
        lines.append("")
        lines.append("| 来源 | 标题 | 一句话解读 |")
        lines.append("|---|---|---|")
        for it in must:
            zlabel = ZONE_NAME.get(it["zone"], it["zone"])
            lines.append(
                f"| {md_escape_cell(it['feed_name'])} · {zlabel} "
                f"| [{md_escape_cell(it['title'])}]({it['link']}) "
                f"| {md_escape_cell(it['one_liner_zh'])} |")
        lines.append("")

    # by-zone sections
    by_zone = {}
    for it in items:
        by_zone.setdefault(it["zone"], []).append(it)
    for zone in ZONE_ORDER:
        group = by_zone.get(zone)
        if not group:
            continue
        group.sort(key=sort_key)
        zlabel = ZONE_NAME.get(zone, zone)
        anchor = "🧭 " if zone == "meta" else ""
        lines.append(f"## {anchor}{zlabel}")
        lines.append("")
        lines.append("| 来源 | 标题 | 一句话解读 |")
        lines.append("|---|---|---|")
        for it in group:
            lines.append(
                f"| {md_escape_cell(it['feed_name'])} "
                f"| [{md_escape_cell(it['title'])}]({it['link']}) "
                f"| {md_escape_cell(it['one_liner_zh'])} |")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("*版权说明：本页仅收录公开 RSS／机构官方元资料的标题与链接，加上本手册的一句话解读；"
                 "正文版权归原作者。索引见 [overview](/radar/practitioner/overview)。*")
    lines.append("")
    return "\n".join(lines)


def _neg_date(s):
    """Return a sortable value so newer dates sort first."""
    return tuple(-int(x) for x in s.replace("-", " ").split()) if s else (0,)


def render_overview(feeds, weeks_index):
    lines = []
    lines.append("# 实践者雷达")
    lines.append("")
    lines.append("每週聚合一批量化從業者博客與機構研究的 RSS／官方元資料，DeepSeek 按十大方法族 zone 分類，"
                 "產出一頁分類週報。**只放標題、鏈接與我們的一句話解讀**，從不轉載正文（版權歸原作者）。"
                 "數據源以 `scripts/pulsar/radar_feeds.json` 配置，可增減。")
    lines.append("")
    lines.append("## 訂閱源")
    lines.append("")
    lines.append("| 来源 | 权重 | 链接 |")
    lines.append("|---|---|---|")
    for f in feeds:
        w = {"core": "核心", "institutional": "機構/央行"}.get(f.get("weight"), "扩展")
        origin = ' · [官方入口](' + f['publisher_page'] + ')' if f.get('publisher_page') else ''
        lines.append(f"| {md_escape_cell(f['name'])} | {w} | [{md_escape_cell(f['url'])}]({f['url']}){origin} |")
    lines.append("")
    lines.append("## 週報索引")
    lines.append("")
    if weeks_index:
        for wk in weeks_index:  # already reverse-chron
            mon, sun = week_range(wk)
            lines.append(f"- [{wk}](/radar/practitioner/{wk}) — {mon.isoformat()} ~ {sun.isoformat()}")
    else:
        lines.append("*（暂无周报）*")
    lines.append("")
    return "\n".join(lines)


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=8, help="lookback window for feed entries")
    ap.add_argument("--cap", type=int, default=60, help="max qwen classify calls this run")
    ap.add_argument("--week", default=None, help="ISO week key override, e.g. 2026-W29")
    ap.add_argument("--dry-run", action="store_true", help="fetch+classify but don't write pages")
    ap.add_argument("--no-llm", action="store_true", help="skip qwen (only reuse cached state)")
    ap.add_argument('--allow-verified-partial', action='store_true',
                    help='retain complete independent feeds; remain partial/nonzero on gaps')
    args = ap.parse_args()

    feeds = json.loads(FEEDS_FILE.read_text())
    week_key = args.week or iso_week_key()
    print(f"Practitioner Radar · week={week_key} · days={args.days} · cap={args.cap} · feeds={len(feeds)}")

    # 1) Preserve the earliest unfinished date before issuing a request. Coverage
    # lives beside seen/state so _health also rolls it back after a late error.
    today = dt.date.today()
    coverage_path = DATA / 'radar_prac_coverage_state.json'
    coverage = json.loads(coverage_path.read_bytes()) if coverage_path.exists() else {}
    progress = {}
    through_by_feed = {}
    seen = set(load_json(SEEN_FILE, []))
    all_items = []
    failed_feeds = set()
    for f in feeds:
        fid = f['id']
        work = progress[fid] = _start_feed(f, coverage, today, args.days)
        if not args.dry_run:
            _save_progress(fid, work)
        errors_before = len(_health.ERRORS)
        got, status = fetch_feed(f, (today - dt.date.fromisoformat(work['start'])).days)
        if len(_health.ERRORS) != errors_before:
            status = 'entry-verification-failed'
        if status == 'ok':
            if fid == 'nber' and got:
                through_by_feed[fid] = min(item.pop('coverage_through', today.isoformat()) for item in got)
            rows = {item['link']: item for item in got if link_hash(item['link']) not in seen}
            missing = {link: row for link, row in work['rows'].items()
                       if link not in rows and link_hash(link) not in seen}
            if missing and fid == 'nber':
                # NBER is a full catalog, so a disappearing pending identity
                # requires reconciliation, never publication of an obsolete row.
                status = 'pending-identity-missing'
            else:
                # Rolling feeds may no longer display older, verified entries.
                # Keep their original dates. A refreshed identity wins per link.
                work['rows'] = {**missing, **rows}
                work['rows_sha256'] = _digest(work['rows'])
                got = list(work['rows'].values())
                if not args.dry_run:
                    _save_progress(fid, work)
        if status != "ok":
            _health.fail(f["id"], status)
            failed_feeds.add(f['id'])
            got = []
        print(f"  {status:<10} {f['id']:<18} raw={len(got)}")
        all_items.extend(got)
    print(f"Fetched {len(all_items)} raw items across {len(feeds)} feeds")

    # 2) dedupe against global seen-set (link-hash)
    seen_before = set(seen)
    state = load_json(STATE_FILE, {})  # {week_key: [enriched items]}
    week_state = state.get(week_key, [])
    already_classified = {it["link"] for it in week_state}

    fresh = []
    for it in all_items:
        h = link_hash(it["link"])
        if it["link"] in already_classified:
            continue  # already in this week's state (idempotent rerun)
        if h in seen:
            continue  # seen in a prior run/week
        fresh.append(it)
    # de-dupe within this batch by link (feeds can echo each other)
    uniq = {}
    for it in fresh:
        uniq.setdefault(it["link"], it)
    fresh = list(uniq.values())
    print(f"Fresh (unseen, unclassified): {len(fresh)}")

    # 3) classify up to cap
    classified = []
    used = reused = deferred = 0
    for it in fresh:
        fid = it['feed_id']
        work = progress[fid]
        key = _classification_key(it)
        c = _cached_result(work, key)
        if c is not None:
            reused += 1
        else:
            if args.no_llm or used >= args.cap or billing_paused('chat'):
                deferred += 1
                failed_feeds.add(fid)
                continue
            try:
                used += 1
                c = classify(it)
            except Exception as e:
                failed_feeds.add(fid)
                _health.fail(fid, "classification_failed")
                print(f"  CLASSIFY-FAIL {fid} :: {type(e).__name__}", file=sys.stderr)
                continue
            work['results'][key] = {'result': c, 'sha256': _digest([key, c])}
            if _cached_result(work, key) is None:
                raise ValueError('invalid_practitioner_classification')
            if not args.dry_run:
                _save_progress(fid, work)
        seen.add(link_hash(it["link"]))
        if c["relevant"]:
            classified.append({**it, **c})
    print(f"Classification attempts={used} reused={reused} deferred={deferred}")
    if deferred:
        _health.fail("practitioner", "classification_deferred")

    # A feed is one transaction: one failed/deferred item rolls back ALL its new
    # classifications, including irrelevant seen IDs. Other complete feeds survive
    # only under the explicit partial publication authorization.
    classified = [it for it in classified if it['feed_id'] not in failed_feeds]
    for it in fresh:
        if it['feed_id'] in failed_feeds and link_hash(it['link']) not in seen_before:
            seen.discard(link_hash(it['link']))

    # 4) merge into week state (relevant items only), dedupe by link, deterministic
    merged = {it["link"]: it for it in week_state}
    for it in classified:
        merged[it["link"]] = it
    week_items = list(merged.values())
    state[week_key] = week_items

    relevant_n = len(week_items)
    must_n = sum(1 for it in week_items if it.get("must_read"))
    print(f"Week {week_key}: relevant={relevant_n} must_read={must_n} (this run classified {len(classified)} new relevant)")

    if args.dry_run:
        print("--dry-run: not writing pages / state")
        return

    if len(failed_feeds) == len(feeds):
        return  # No complete independent source exists: wrapper rolls back everything.

    # 5) persist seen + state
    save_json(SEEN_FILE, sorted(seen))
    save_json(STATE_FILE, state)
    for fid, work in progress.items():
        if fid not in failed_feeds:
            through = min(today.isoformat(), through_by_feed.get(fid, today.isoformat()))
            coverage[fid] = {'through': through, 'token': work['token']}
    save_json(coverage_path, coverage)

    # 6) render weekly page (idempotent — full regenerate from week_items)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    page = render_weekly(week_key, week_items, feeds, failed_feeds)
    (OUT_DIR / f"{week_key}.md").write_text(page)
    print(f"Wrote {OUT_DIR / (week_key + '.md')} ({len(page)} bytes)")

    # 7) rebuild overview with reverse-chron index of all weekly files present
    week_files = sorted(
        (p.stem for p in OUT_DIR.glob("*-W*.md")),
        reverse=True)
    overview = render_overview(feeds, week_files)
    (OUT_DIR / "overview.md").write_text(overview)
    print(f"Wrote {OUT_DIR / 'overview.md'} (index: {len(week_files)} weeks)")
    if args.allow_verified_partial and failed_feeds:
        return 'verified_partial_outputs'


if __name__ == "__main__":
    import _health
    sys.exit(_health.run("practitioner", main))
