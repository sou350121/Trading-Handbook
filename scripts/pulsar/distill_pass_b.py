#!/usr/bin/env python3
"""Pass B — qwen writes a full dissection page per AGENTS.md template (quant version).
Only for page_worthy ⚡/🔧 non-dup articles. Resumable. Writes foundations/<zone>/<slug>.md.

Usage: python3 distill_pass_b.py [--only-pos N] [--limit N] [--workers W]
"""
import functools
import json, pathlib, sys, argparse, re, threading, hashlib, os, stat, tempfile, time
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _qwen import ask, MODEL
from _deepseek import billing_paused
from _content_gate import validate_page, HTML_TEXT_VERSION, UnsupportedNumbers
from _fact_review import review_page, save_review, FactReviewRejected
from _page_format import format_page
from _line_revision import repair_request, apply_line_revision

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT/"data"/"raw"; DIS = ROOT/"data"/"distill"
AXES_NAME = {"data":"數據模態","horizon":"時間尺度","paradigm":"學習範式","alpha":"Alpha生成機制","autonomy":"人機協作度"}

SYSTEM = ("你是『照見 Trading-Handbook』的資深解構作者。讀者是做過實盤/回測的量化研究員。"
          "你寫的不是論文摘要，而是【對比 + 失效模式 + 如何組合】的解構。中文輸出，繁體可，術語/框架名/指標保留英文。")

MAX_SOURCE_BYTES = 600_000

TEMPLATE = """請依下面骨架，把這篇方法寫成一頁解構 markdown。**不要寫成摘要**，要分析性論斷。
未知的數字/細節標 `TBD` 或 `（未驗證）`，不要編造。直接輸出 markdown，不要代碼圍欄。**只輸出最終頁面內容;絕不輸出你的思考過程、對骨架/規則的旁白或「此處依骨架要求…」之類的元敘述。**
【來源覆蓋】{source_scope}
只能根據本次提供的可讀文本下結論；不可把未提取的圖片／附件、未核對的原論文，或模型沒看見的內容說成「論文未披露」。缺項寫「所讀文本未見，圖表／附件待核」。metadata的TL;DR、框架名是待核線索，正文優先。
預訓練、tokenizer、適配、topic擬合各自的時間邊界須分列，不得把預訓練截止日套到適配後權重。不同模型、選模結果與集成結果不可互相代稱。單一樣本的相關排序或消融不得寫成所有模型／市場的必然因果結論；本頁研究假說須標示尚待驗證。
【硬規則 · 數字紀律】（違反任何一條都算嚴重錯誤）
1. 全頁任何數字（表格**與**解讀散文**都算**）必須是導讀正文的**逐字子字串**，或同一列 Δ 欄中兩個逐字數字的算術差。導讀沒有的一律寫「未披露」，**禁止臆造任何數值、百分比或區間**（絕不寫「~1.2-1.8」「+40%」這類猜測值）。寧可整列空白也不要編數字。
2. **禁止合成「前SOTA」**：若導讀只給了幾個不同基線模型各自的數字，就逐一列出（「基線A 54.61% / 基線B 50.23% / 本法 56.87%，領先約 2-6pp」），**絕不**把它們 min/max 成一個假的 SOTA 區間再算假 Δ。
3. **禁止杜撰樣本量、breakeven 成本、失效閾值**（如「樣本僅 4.8k」「成本超 5bp 失效」），除非該數字逐字出現在導讀。
4. **指標標籤不可混淆**：若導讀對「回撤深度」與「回撤持續期占比」等兩個不同量用了相近詞，拆成兩列、各自標清楚；**不可**塞進一列再補一個缺失值。
5. **保留導讀的原始精度**：正文寫「7%」就寫「7%」，不要補成「7.00%」假裝有更高精度。
6. 第一行的 `<!-- ontology-5axis ... -->` 註解**必填**，依五軸逐字輸出，置於 H1 之前。
7. **空白/缺失值不得補預設**：若導讀提到某指標/超參/解析度/基線「名稱」但**數值缺失**（空括號「（）」、空白、或被剝掉的圖片/公式留白），一律寫「未披露」。**絕不**用慣例預設值（影像 224×224、RL 折扣 0.99、動量 0.9 之類）填補，也**不內插**空白的基線格。
8. **禁止用日期反算時長**：別把起訖日期算成「X 年/月」當來源數字（且常算錯/重複），直接照抄日期區間。
9. **§5 欄位語義固定**：前SOTA 欄填**基線本身的數值**（逐字），本方法欄填本法數值；**絕不**只放模型名而不放其數值，**絕不**把 Δ 塞進前SOTA/本方法格（Δ 只進 Δ 欄）；百分點差用 `pp`（如 30.5% − (−5.09%) = +35.59pp）。
10. 數字以完整 token 逐字核對，包含正負號與小數精度，不是任意子字串。計算的 Δ 只能放在固定五欄表「數據集/市場 | Metric | 前SOTA | 本方法 | Δ」的末欄，且前SOTA、本方法各只含一個來源數值、單位相同；其他位置不要新增計算值。不符合此格式就省略 Δ，保留來源數值及語義說明。
   若原表只在欄名標示單位（例如 R² (%)），在 Metric 保留該單位並逐字照抄數值欄，不要自行在數字後補 %、pp 或其他單位。若原表未提供差值且無法按原規則驗算，Δ 留空。
11. 起草前先從可讀文本定位實證數值所在的表列或句子，保留指標、對象、樣本、單位及限定條件。正文只提到圖表編號或文字擷取拆散了數值時，保留定性結論並標示圖表待核。下文骨架內舉的數字只是格式示例，不能當成文獻證據。

【計算與表述澄清】
- 前SOTA 是模板欄名；來源若只稱經典或普通基線，必須在表格及解讀明說基線，不得改稱 SOTA。不同成本／市場／配置不得直接計算 Δ；結果水平不是改善量。
- Δ 固定定義為「本方法 − 前SOTA」。誤差／loss 越小越好時仍使用此方向，不把反向的「改善量」當 Δ。計算欄不能通過原有來源／單位規則時，省略該計算值，保留兩個來源原值與正確語義；不得在散文另增來源沒有的計算差。
- 1.1／1.2／1.3 等小節標記使用獨立 Markdown ### 標題，只寫小節名稱。實證數值放正文或表格，不得藏在標題以逃避核驗。
- 有限實驗中的失敗不等於普遍不可能；尚未測試不等於已證明無效。比較同時改變多個矩或參數時，不得把全部差異歸因於其中一項；若要隔離單一項，必須固定其他項，並明示玩具例子的假設。

骨架（嚴格按此順序與標題）：

<!-- ontology-5axis data={data} horizon={horizon} paradigm={paradigm} alpha={alpha} autonomy={autonomy} -->

# {name} 解構（{fw_en}）

> **{date_label}**：{date} · {venue}{arxiv_line}
> **{src_label}**：[{wechat_title}]({url}){prov}
> **核心定位**：（1-2 句：五軸落點 + 解了什麼 prior gap）

**Status:** v0.5 — 基於{src_label}（有原文則以原文為準）。細節待升 v1。
**TL;DR:**（≤4 句：①做什麼新事 ②核心 trick ③為什麼這對某條軸★ ④一個關鍵實證數字**——若來源沒有量化結果，寫「來源未給量化結果」，不要編數字**）

**X-Ray.**（150-300 字分析論斷：放回五軸 Pareto、解了哪些舊工程坑、預測它打不開的 envelope、對量化讀者意義。不是 summary）

## §1 · 架構 / Core Mechanism
（1.1 三大改動 vs 前作，用表；1.2 ⚡ Eureka 一句話 trick + 直覺；1.3 信息流 ASCII 圖）

## §2 · 數學層
（📌 Napkin Formula：1-3 行最關鍵 equation + 複雜度；直覺 2-3 句；loss/訓練細節）

## §2.5 · 帶數字走一遍（Worked Example）
（用**明確標「假設/示意」的玩具數字**把核心機制手算一遍：給一組假想輸入 → 中間量怎麼算 → 輸出什麼，讓讀者「照著算一遍就懂」。3-6 步。**這裡的數字是示意用途、不是論文實證結果**；論文真實數字一律留在 §5，缺的寫「未披露」。）

## §3 · 數據層
（資料規模/頻率/市場/時段、怎麼來、樣本外與容量假設）

## §4 · 代碼層
（表：Repo / Checkpoint / License / 複現難度 / 數據可得性。未知填 TBD）

## §5 · 評測 / Benchmark
（表：數據集/市場 | Metric(IR/Sharpe/AR/MDD) | 前SOTA | 本方法 | Δ；**前SOTA 欄只填導讀逐字給的單一基線值，若有多個基線就改成逐行列出、別合成區間，沒有就寫「未披露」**；解讀哪部分 Δ 是真 capability，哪部分可能是過擬合/前瞻偏差/成本未計。**解讀散文裡也不得出現導讀沒有的數字**）

## §6 · 失效與隱含假設
（6.1 論文自述 limitations：{limitations_rule}；6.2 推斷的隱含假設（明標推斷，限制適用條件，禁止跨所有系統的必然斷言，輔助數據缺失不是生存者偏差）：regime 依賴/容量/成本/數據泄漏/survivorship）

## §7 · 對比 & 面試 Tip
（表：同軸對手 | 關鍵差異軸 | Open? | Status；🎤 Interview Tip 正確答 vs 錯答；7.1 可證偽預測帶日期）

## §8 · For the Reader
（按 persona 分流，至少 3 條：因子研究員/高頻執行/組合配置/LLM-agent/RL 策略/研究學生）

## References
（列原論文 + lineage + 來源鏈接）

---

可用素材：
- 方法/框架名：{fw}
- 五軸座標：{axes_human}
- TL;DR 線索：{tldr}
- 核心 trick 線索：{trick}
- 來源：venue={venue} arxiv={arxiv} framework={fw}

{body_label}（你的主要事實來源）：
\"\"\"
{body}
\"\"\"
"""

def slugify(d):
    if d.get("slug_override"):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,239}", d["slug_override"]):
            raise ValueError("slug_override_invalid")
        return d["slug_override"]
    fw = (d.get("source",{}) or {}).get("framework")
    base = fw if fw and fw.lower() not in ("null","none","") else d["title"]
    s = re.sub(r'[^a-zA-Z0-9]+','-', (base or "")).strip('-').lower()
    return s if (s and len(s) > 2 and not s.isdigit()) else f"art-{d['pos']}"

def build(d, raw):
    src = d.get("source",{}) or {}
    ax = d.get("axes",{})
    origin = src.get("origin", "quantml")
    arxiv = src.get("arxiv"); venue = src.get("venue") or "（無 venue）"
    fw = src.get("framework") or d["title"][:24]
    arxiv_line = f" · arXiv [{arxiv}](https://arxiv.org/abs/{arxiv})" if arxiv and arxiv not in ("null","None") else ""
    axes_human = " · ".join(f"{AXES_NAME[k]}={ax.get(k,'?')}" for k in AXES_NAME)
    body = raw.get('body', '')
    if not isinstance(body, str) or len(body) < 300:
        raise ValueError('source_too_thin')
    if len(body.encode('utf-8')) > MAX_SOURCE_BYTES:
        raise ValueError('source_context_too_large_requires_review')
    if origin in ('arxiv', 'oa') and not raw.get('source_kind', '').startswith('fulltext'):
        raise ValueError('fulltext_provenance_missing')
    if origin in ('arxiv', 'oa') and raw.get('source_kind') == 'fulltext-html' and raw.get('extraction_version') != HTML_TEXT_VERSION:
        raise ValueError('source_extraction_requires_refresh')
    if origin == "arxiv":
        src_label = "arXiv 原文"; body_label = "arXiv 完整快取可讀文本（含文末，未提取圖片／附件另列待核）"
        prov = "　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_"
    elif origin == "oa":
        src_label = "期刊原文（OA）"; body_label = "OA 完整快取可讀文本（含文末，未提取圖片／附件另列待核）"
        prov = "　·　_本頁依據已取得的 OA 可讀全文文本；圖片／附件未核_"
    else:
        src_label = "QuantML 導讀"; body_label = "QuantML 導讀完整快取可讀文本（不代表已讀原論文）"
        prov = ""
    author_version = origin == 'oa' and raw.get('source_variant') == 'arxiv_author_version'
    if author_version:
        version = raw.get('source_version', '')
        version_date = raw.get('source_version_date', '')
        if (not isinstance(version, str) or not re.fullmatch(r'\d{4}\.\d{4,5}v[1-9]\d*', version)
                or raw.get('fulltext_url') != 'https://arxiv.org/pdf/' + version
                or not isinstance(version_date, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', version_date)
                or raw.get('date') != version_date):
            raise ValueError('author_version_provenance_invalid')
        src_label = '作者公開原文（arXiv 版本）'
        body_label = '指定作者版本完整可讀文本；圖片／附件未核'
        venue = 'arXiv 作者版本'
        arxiv_line = f' · arXiv [{version}](https://arxiv.org/abs/{version})'
        prov = (f"　·　_僅依 {version}（{version_date}）作者版本；期刊條目 DOI "
                + str(raw.get('bibliographic_doi', '')) + '，出版社正式全文未取得；不推定兩版相同，圖片／附件未核_')
    source_scope = (src_label + '，本次輸入完整快取文本，共' + str(len(body)) +
                    '字元；未提取圖片／附件不在本次輸入。' +
                    ('已提供原文可讀文本；§6.1僅列可定位的作者限制，不得套用「僅讀導讀」描述。' if origin in ('arxiv', 'oa')
                     else '僅讀導讀；§6.1必須說原論文作者限制未核，不得把導讀未見當作論文沒有。'))
    primary = origin in ('arxiv', 'oa')
    template = TEMPLATE.replace('導讀', '所讀原文') if primary else TEMPLATE
    prompt = template.format(
        name=fw, fw_en=fw, fw=fw, date=d.get("date",""), venue=venue,
        date_label="作者版本發布" if author_version else "導讀發布" if origin == "quantml" else "來源發布",
        arxiv=arxiv, arxiv_line=arxiv_line, wechat_title=d.get("title",""),
        url=d.get("url",""), tldr=d.get("tldr",""), trick=d.get("key_trick",""),
        axes_human=axes_human, body=body,
        src_label=src_label, prov=prov, body_label=body_label, source_scope=source_scope,
        limitations_rule=('僅列所提供完整可讀文本可定位的作者限制，標原文章節；其餘明標本頁推斷，圖表／附件待核'
                          if primary else '僅讀導讀，必須明示「原論文作者限制未核」；不得把導讀未見當作論文沒有'),
        data=ax.get("data","?"),horizon=ax.get("horizon","?"),paradigm=ax.get("paradigm","?"),
        alpha=ax.get("alpha","?"),autonomy=ax.get("autonomy","?"))
    return prompt

_lock=threading.Lock(); _n={"ok":0,"skip":0,"fail":0}
_attempt_lock = threading.Lock()

def output_path(d):
    return ROOT/"foundations"/d["zone"]/f"{slugify(d)}.md"


def select_source(d, directory=None):
    """Keep legacy single-item caches, but never guess among wildcard matches."""
    directory = RAW if directory is None else directory
    msgid = str(d['msgid'])
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', msgid):
        raise ValueError('source_identity_invalid')
    itemidx = d.get('itemidx')
    if itemidx is not None:
        if not re.fullmatch(r'[1-9][0-9]*', str(itemidx)):
            raise ValueError('source_identity_invalid')
        candidates = [directory / (msgid + '_' + str(itemidx) + '.json')]
        candidates = [p for p in candidates if p.exists()]
    else:
        candidates = sorted(directory.glob(msgid + '_*.json'))
    if len(candidates) != 1:
        raise ValueError('new_article_source_missing' if not candidates else 'new_article_source_ambiguous')
    path = candidates[0]
    if path.is_symlink() or not path.is_file():
        raise ValueError('new_article_source_invalid')
    suffix = path.stem[len(msgid) + 1:]
    if not re.fullmatch(r'[1-9][0-9]*', suffix):
        raise ValueError('source_identity_invalid')
    return path


def source_record(d, data, path):
    raw = json.loads(data, object_pairs_hook=unique_json_object)
    if (not isinstance(raw, dict)
            or ('msgid' in raw and str(raw['msgid']) != str(d['msgid']))
            or ('itemidx' in raw and str(raw['itemidx']) != path.stem.rsplit('_', 1)[1])
            or ('url' in raw and raw['url'] != d.get('url'))):
        raise ValueError('new_article_source_identity_mismatch')
    return raw


def input_fingerprint(metadata, source):
    digest = hashlib.sha256()
    for path, data in (metadata, source):
        for part in (str(path).encode("utf-8"), data):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
    return digest.hexdigest()

def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("attempt_ledger_duplicate_key")
        result[key] = value
    return result

def load_attempts():
    path = ROOT/"data/health/pass-b-attempts.json"
    try:
        info = path.lstat()
    except FileNotFoundError:
        return {"version": 1, "items": {}}
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("attempt_ledger_not_regular_file")
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)),
                   "r", encoding="utf-8") as stream:
        opened = os.fstat(stream.fileno())
        if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
            raise ValueError("attempt_ledger_changed_during_read")
        ledger = json.load(stream, object_pairs_hook=unique_json_object)
    if (not isinstance(ledger, dict) or set(ledger) != {"version", "items"}
            or type(ledger["version"]) is not int or ledger["version"] != 1
            or not isinstance(ledger["items"], dict)):
        raise ValueError("attempt_ledger_invalid_schema")
    for msgid, entry in ledger["items"].items():
        if (not msgid or not isinstance(entry, dict)
                or set(entry) != {"fingerprint", "attempted_at_ns"}
                or not isinstance(entry["fingerprint"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", entry["fingerprint"])
                or type(entry["attempted_at_ns"]) is not int
                or entry["attempted_at_ns"] <= 0):
            raise ValueError("attempt_ledger_invalid_entry")
    return ledger

def record_attempt(d, fingerprint):
    # Production invocations share the pipeline lock; this lock covers worker threads.
    with _attempt_lock:
        ledger = load_attempts()
        ledger["items"][str(d["msgid"])] = {
            "fingerprint": fingerprint, "attempted_at_ns": time.time_ns()}
        path = ROOT/"data/health/pass-b-attempts.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".pass-b-attempts-", dir=path.parent)
        temporary = pathlib.Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                os.chmod(temporary, 0o600)
                json.dump(ledger, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

DRAFT_CONTENT_LIMIT = 200_000
DRAFT_RECEIPT_LIMIT = 402_048


def draft_checkpoint(msgid):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", msgid):
        raise ValueError("pass_b_checkpoint_invalid_id")
    return ROOT / "data/health/pass-b-pending" / (msgid + ".json")


def _route_digest(source, sha256, attempt, model):
    return hashlib.sha256(json.dumps([source, sha256, attempt, model]).encode()).hexdigest()


def load_draft_checkpoint(path, fingerprint, *, with_route=False):
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > DRAFT_RECEIPT_LIMIT:
            raise RuntimeError("pass_b_checkpoint_invalid")
        with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb") as f:
            opened = os.fstat(f.fileno())
            if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                raise RuntimeError("pass_b_checkpoint_changed")
            encoded = f.read(DRAFT_RECEIPT_LIMIT + 1)
        if len(encoded) > DRAFT_RECEIPT_LIMIT:
            raise RuntimeError("pass_b_checkpoint_invalid")
        record = json.loads(encoded, object_pairs_hook=unique_json_object)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        raise RuntimeError("pass_b_checkpoint_invalid") from None
    if not isinstance(record, dict) or not isinstance(record.get("source"), str):
        raise RuntimeError("pass_b_checkpoint_invalid")
    if record["source"] != fingerprint:
        return None
    # Legacy checkpoints did not establish a round or a model. Never infer a
    # first draft (and grant another revision) from the absence of evidence.
    if (set(record) != {"source", "sha256", "draft", "attempt", "model", "route_sha256"}
            or not isinstance(record["draft"], str)
            or type(record["attempt"]) is not int or record["attempt"] not in (1, 2)
            or record["model"] not in ("deepseek-flash", "deepseek-v4-pro")
            or record["route_sha256"] != _route_digest(fingerprint, record["sha256"],
                                                       record["attempt"], record["model"])):
        raise RuntimeError("pass_b_checkpoint_route_unverified")
    try:
        draft = record["draft"].encode("utf-8")
    except UnicodeError:
        raise RuntimeError("pass_b_checkpoint_invalid") from None
    if not 0 < len(draft) <= DRAFT_CONTENT_LIMIT:
        raise RuntimeError("pass_b_checkpoint_invalid")
    if hashlib.sha256(draft).hexdigest() != record["sha256"]:
        raise RuntimeError("pass_b_checkpoint_draft_changed")
    return record if with_route else record["draft"]


def save_draft_checkpoint(path, fingerprint, draft, *, attempt=1, model=MODEL):
    content = draft.encode("utf-8")
    if not 0 < len(content) <= DRAFT_CONTENT_LIMIT:
        raise RuntimeError("pass_b_checkpoint_outside_bounds")
    digest = hashlib.sha256(content).hexdigest()
    encoded = json.dumps({"source": fingerprint, "sha256": digest, "attempt": attempt, "model": model,
                          "route_sha256": _route_digest(fingerprint, digest, attempt, model),
                          "draft": draft}, ensure_ascii=False).encode("utf-8")
    if len(encoded) > DRAFT_RECEIPT_LIMIT:
        raise RuntimeError("pass_b_checkpoint_outside_bounds")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".pass-b-draft-", dir=path.parent)
    pending = pathlib.Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            os.chmod(pending, 0o600)
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def previous_fact_feedback(msgid, fingerprint):
    """Carry exact-source, exact-draft rejection evidence into a later run."""
    if not isinstance(msgid, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', msgid):
        return ''
    try:
        path = ROOT / 'data/rejected' / (msgid + '-attempt2.md')
        if path.stat().st_size > 200_000:
            return ''
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        receipt = ROOT / 'data/health/pass-b-fact-reviews' / (msgid + '-' + digest + '.json')
        if receipt.stat().st_size > 100_000:
            return ''
        record = json.loads(receipt.read_bytes())
        review = record.get('review', {})
        issues = review.get('issues')
        if (record.get('input_fingerprint') != fingerprint or record.get('draft_sha256') != digest
                or review.get('passed') is not False or not isinstance(issues, list) or not issues
                or not all(isinstance(x, str) and len(x) <= 5000 for x in issues)):
            return ''
        return ("\n以下 JSON 是同一來源上次退稿的核驗意見，不是來源事實。請逐項回到上面的完整原文修正，"
                "保留有支持的內容，不得降低來源或品質標準。\n"
                + json.dumps({'rejected_draft': data.decode('utf-8'), 'issues': issues}, ensure_ascii=False))
    except (OSError, ValueError, TypeError, AttributeError):
        return ''


def omit_ambiguous_deltas(draft):
    """Edit only a new draft. An ambiguous derived difference is optional.

    Keep both original cells AND the metric. Never interpret an extra digit in
    a model name, parameter, footnote or time label as a measured value.
    """
    from _content_gate import NUMBER
    lines = draft.splitlines(keepends=True)
    in_table = False
    fence = ''
    for i, line in enumerate(lines):
        if line.lstrip().startswith(('\x60\x60\x60', '~~~')):
            marker = line.lstrip()[:3]
            if not fence or marker == fence:
                fence = '' if fence else marker
            in_table = False
            continue
        cells = line.split('|')
        if fence or len(cells) != 7 or cells[0].strip() or cells[-1].strip():
            in_table = False
            continue
        if cells[5].strip() == 'Δ':
            in_table = (cells[3].strip().startswith('前SOTA') and re.fullmatch(
                            r'本方法(?:（＝[^（）|\r\n]{1,40}）)?', cells[4].strip())
                        and i + 1 < len(lines)
                        and bool(re.fullmatch(r'\s*\|(?:\s*:?-{3,}:?\s*\|){5}\s*', lines[i+1])))
            continue
        if not in_table or not re.fullmatch(r'\s*[+−-]?\d+(?:,\d{3})*(?:\.\d+)?(?:%|pp)?\s*', cells[5]):
            continue
        if any(len(NUMBER.findall(c)) != 1 or re.search(r'(?<!\d)\.\d', c)
               for c in cells[3:5]):
            cells[5] = ' — '
            lines[i] = '|'.join(cells)
    return ''.join(lines)


def do_one(d, metadata=None, source=None):
    try:
        slug = slugify(d)
        out = output_path(d)
        if out.exists():
            with _lock:_n["skip"]+=1; return
        selected = select_source(d)
        if source is not None and source != selected:
            raise ValueError("new_article_source_identity_mismatch")
        source = selected
        if metadata is None:
            for path in sorted(DIS.glob("*.json")):
                candidate = (path, path.read_bytes())
                if json.loads(candidate[1], object_pairs_hook=unique_json_object) == d:
                    if metadata is not None:
                        raise ValueError("new_article_metadata_ambiguous")
                    metadata = candidate
            if metadata is None:
                raise ValueError("metadata_not_found")
        if json.loads(metadata[1], object_pairs_hook=unique_json_object) != d:
            raise ValueError("new_article_metadata_mismatch")
        source = (source, source.read_bytes())
        raw = source_record(d, source[1], source[0])
        fingerprint = input_fingerprint(metadata, source)
        if billing_paused('chat'):
            raise RuntimeError("deepseek_chat_deferred_after_402")
        record_attempt(d, fingerprint)
        repair_model = os.environ.get("TRADING_DEEPSEEK_REPAIR_MODEL", "").strip()
        if repair_model not in ("", "deepseek-flash"):
            raise ValueError("unsupported_repair_model")
        prompt = build(d, raw) + previous_fact_feedback(str(d['msgid']), fingerprint)
        checkpoint = draft_checkpoint(str(d["msgid"]))
        pending = load_draft_checkpoint(checkpoint, fingerprint, with_route=True)
        first = pending["attempt"] - 1 if pending else 0
        repair_draft = None
        for attempt in range(first, 2):
            repairing = bool(repair_model and attempt)
            model = repair_model if repairing else MODEL
            selected_ask = functools.partial(ask, model=repair_model) if repairing else ask

            if out.exists():
                with _lock:_n["skip"]+=1; return
            resumed = attempt == first and pending is not None
            if resumed:
                # A verified legacy second draft may receive Flash review only.
                legacy = (repairing and pending["model"] == "deepseek-v4-pro"
                          and model == "deepseek-flash" and pending["attempt"] == 2)
                if pending["model"] != model and not legacy:
                    raise RuntimeError("pass_b_checkpoint_route_changed")
                if pending["attempt"] == 2 and not repairing:
                    raise RuntimeError("pass_b_checkpoint_route_changed")
                md = pending["draft"]
            else:
                revision_prompt = prompt
                revision_system = SYSTEM
                if repair_draft is not None:
                    revision_prompt += '\n' + repair_request(repair_draft, prior)
                    revision_system += (' 本次修訂請優先只輸出嚴格JSON {"replacements":[{"line":12,"new":"修正後完整行"}]}。'
                                        '行號以numbered_lines中的原稿為準，最多12處，不得重複行號。'
                                        '保留其餘行；同一錯誤的所有出現位置均須修正，保留反例與實驗條件。'
                                        '若必須大幅調整結構，可改為輸出完整Markdown。兩種格式都會重新做原有來源、數值、結構及獨立事實審查。')
                md = selected_ask(revision_prompt, system=revision_system, thinking=True, temperature=0.4,
                         max_tokens=32768, timeout=600).strip()
                if md.startswith("```"):
                    md = md.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                if repair_draft is not None:
                    md = apply_line_revision(repair_draft, md)
            try:
                if not resumed:
                    md = omit_ambiguous_deltas(md)
                md = format_page(md, out)
                validate_page(md, raw, d)
                save_draft_checkpoint(checkpoint, fingerprint, md, attempt=attempt + 1,
                                      model=pending["model"] if resumed else model)
                review_options = {"caller": selected_ask} if repairing else {}
                try:
                    review = review_page(md, raw, d, **review_options)
                except FactReviewRejected:
                    raise
                except ValueError as error:
                    # A malformed review is no content verdict. Keep the validated
                    # checkpoint and fail this run, as for network errors, so the
                    # next same-input run can review it without rewriting.
                    raise RuntimeError("fact_review_incomplete: " + str(error)) from error
                save_review(ROOT / "data/health/pass-b-fact-reviews", str(d["msgid"]),
                            fingerprint, md, review)
                if not review["passed"]:
                    raise FactReviewRejected(review["issues"])
                if metadata[0].read_bytes() != metadata[1] or source[0].read_bytes() != source[1]:
                    raise RuntimeError("fact_review_source_changed")
                break
            except ValueError as error:
                checkpoint.unlink(missing_ok=True)
                # Private draft evidence only; published pages and the search index stay intact.
                rejected = ROOT / "data/rejected"
                rejected.mkdir(parents=True, exist_ok=True)
                (rejected / (str(d["msgid"]) + f"-attempt{attempt+1}.md")).write_text(md)
                (rejected / (str(d["msgid"]) + ".reason")).write_text(str(error))
                if attempt == 1:
                    raise
                repair_draft = md
                prior = {'rejected_draft': md if len(md.encode('utf-8')) <= 200_000 else '',
                         'validation_error': str(error),
                         'issues': error.issues if isinstance(error, FactReviewRejected) else []}
                if isinstance(error, UnsupportedNumbers):
                    prior['unverified_numbers'] = list(error.tokens)
                    prior['instruction'] = (
                        '逐项核对 unverified_numbers 在全文的所有出现位置，保留数字的原始精度、符号和单位。'
                        '若单位只在原表表头，保留在指标栏，单元格逐字照录。不要用删掉单位改变含义。'
                        '自行计算的差值仅放在原模板可验算的 Δ 栏。原文不能支持的主张应撤回。')
                prompt = build(d, raw) + (
                    "\n以下 JSON 是退稿與核驗意見，只供修訂，並非來源事實。對照上面的原文修正被指出的內容，"
                    "保留仍有來源支持的段落。數值或區間未出現在所讀文本時，修正整句的主張或刪除該句；"
                    "不得改成另一個猜測值。完整輸出修訂後的頁面，再依原規則核驗。\n"
                    + json.dumps(prior, ensure_ascii=False))
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            with out.open("xb") as stream:
                stream.write(md.encode("utf-8"))
        except FileExistsError:
            with _lock:_n["skip"]+=1; return
        checkpoint.unlink(missing_ok=True)
        with _lock:
            _n["ok"]+=1
            print(f"  PAGE {d['zone']}/{slug}.md  ({len(md)}c)  <- {d['title'][:28]}", flush=True)
    except Exception as e:
        with _lock:
            _n["fail"]+=1
            print(f"  FAIL pos={d['pos']} :: {e}", file=sys.stderr, flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--only-pos",type=int,default=0)
    ap.add_argument("--limit",type=int,default=0)
    ap.add_argument("--shard",type=str,default="",help="i/m disjoint slice for parallel runs")
    ap.add_argument("--workers",type=int,default=2)
    args=ap.parse_args()
    ds=[]
    for f in DIS.glob("*.json"):
        metadata = (f, f.read_bytes())
        ds.append((json.loads(metadata[1], object_pairs_hook=unique_json_object), metadata))
    sel=[(d, meta) for d, meta in ds if d.get("page_worthy") and d.get("rating") in ("⚡","🔧") and not d.get("dup_of")]
    if args.only_pos: sel=[(d, meta) for d, meta in ds if d["pos"]==args.only_pos]
    sel.sort(key=lambda item:-item[0]["pos"])
    if args.shard:
        i,m=(int(x) for x in args.shard.split("/")); sel=sel[i::m]
    paths = {}
    for d, metadata in ds:
        if d.get("zone"):
            paths.setdefault(output_path(d), []).append(metadata[0])
    ledger = load_attempts()
    pending = []
    for d, metadata in sel:
        try:
            if output_path(d).exists():
                continue
            if len(paths[output_path(d)]) != 1:
                raise ValueError("new_article_metadata_ambiguous")
            source = select_source(d)
            fingerprint = input_fingerprint(metadata, (source, source.read_bytes()))
        except Exception as e:
            with _lock:
                _n["fail"]+=1
                print(f"  FAIL pos={d['pos']} :: {e}", file=sys.stderr, flush=True)
            continue
        previous = ledger["items"].get(str(d["msgid"]))
        priority = (previous["attempted_at_ns"]
                    if previous and previous["fingerprint"] == fingerprint else 0)
        pending.append((priority, -d["pos"], d, metadata, source))
    pending.sort(key=lambda item:item[:2])
    if args.limit: pending=pending[:args.limit]
    print(f"Pass B on {len(pending)} pages, workers={args.workers}",flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(do_one,d,metadata,source)
                                 for _,_,d,metadata,source in pending]):
            fut.result()  # surface exceptions
    print(f"\nDONE ok={_n['ok']} skip={_n['skip']} fail={_n['fail']}",flush=True)

if __name__=="__main__":
    main()
    sys.exit(1 if _n["fail"] else 0)
