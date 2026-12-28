# Trading 自動內容管線合約（2026-10 修復）

本次依維護者指示改用現有 DeepSeek 帳戶；不使用 GPT、Opus、qwen 或 OpenRouter 作為自動管線供應商。下方舊 qwen/Opus 名稱描述歷史分工；現役呼叫統一經 `_qwen.py` 相容入口轉到 `_deepseek.py`。

- 所有聊天請求只使用 deepseek-flash。TRADING_DEEPSEEK_EFFORT 可選 low、high、max，預設為 high。各階段可分別以 TRADING_DEEPSEEK_PRIMARY_EFFORT、TRADING_DEEPSEEK_REPAIR_EFFORT、TRADING_DEEPSEEK_REVIEW_EFFORT 覆寫。
- API key 僅在主機讀取現有 `DEEPSEEK_API_KEY`；金鑰、原文快取不入 Git。
- 日更與週更的第二次修訂及獨立審查都使用 Flash。舊版第二稿只有在來源、草稿、輪次及原模型紀錄全部通過核對後，才可由 Flash 接續審查。保留原作者模型，不增加修稿次數。全文、數值、事實審查、單工和期限維持不變。
- 保留既有五軸、評級、分類、寫作模板；分類欄位不合法就拒收，不補猜測預設。
- 空、截斷或非 JSON 回應均算失敗；401 不重試；網路／429／5xx 只在單次期限內重試。
- 每次只跑一個管線，LLM workers=1；每日與週度使用共同互斥鎖。
- 單一帳戶同批收到明確 HTTP 402 時，原始請求只記一次。同批子程序暫停該計費服務，未發出的請求列待補，不計為 HTTP 嘗試。聊天與 Fetch 分開處理，下一批重新判斷。逾時、驗證錯誤和 429 不觸發這項暫停。
- Pass A 僅在已正常結束的回應內文 JSON 或分類欄位不合法時，使用原有一次 Flash 修復及共用期限。傳輸、外層 JSON、空白或中斷不觸發修復。Pass B 私有待審檔保存輪次、路由、來源指紋與草稿雜湊，第二稿由 Flash 續核，不增加修稿次數。無法核實輪次、路由或內容的待審稿保留待查。
- 日更保留原 cron 的1200秒期限：列舉60秒，取文以180秒硬牆、210秒子程序上限，分類120秒、去重30秒、寫作600秒，預留稽核／發布／索引時間。取文以單工輪轉：未試項優先、同條件新文優先；已失敗或中斷項移到後面。未完成項列deferred／failed，不能當無新文或成功；只發布原閘已通過的獨立產物。
- 各來源需完整抓取與成功分類；錯誤、未分類積壓、日期缺失不算「沒有新文」。來源失敗的頁面與 seen/state 一起回復，另留失敗收據。
- NBER 缺日期的 RSS 以其官方 `ref.tsv` 與 `date.tsv` 交叉核對；逐篇編號、題名、作者與現行 RSS 一致才採用官方 issue_date。兩週回補依完整 w-series 元資料，不以抓取時間、DOI 註冊時間或論文編號推算日期；只取得元資料不得稱讀過全文。
- NBER 以[官方每週一發布節奏](https://www.nber.org/subscribe/free-newsletters-and-periodicals)核對時效。最後核實批次取自 RSS 已核對編號的官方發行日，須與目錄最近已發行批次相同，不要求 RSS 收齊該批每一篇。以美東已結束的週一為準，保留一個發行週期的容差，超過便列 NBER 時效未核。這是本管線的保守判斷，無法據此判定放假或停刊。讀取時間、篩選窗和實際發行日分開記錄。長窗補收保留原日期，其他完整來源仍沿用原有獨立發布條件。
- NBER 最新取得／核驗結果寫入私有 `data/health/feed-nber.json`，區分來源不可用與內容核驗拒收；既有 `nber-provenance.json` 保留最後通過的證據，不得拿它當本次成功。錯誤收據不保存原始錯誤內文。官方 XML／RIS／RePEc 入口只有實際取得並符合相同身分、作者、精確發行日期、完整性及時效核驗後才能採用；維護頁、503、第三方快照均不能取代已驗證來源。
- 實踐者雷達的 partial 模式以「完整來源」為交易單位：某來源取得／分類失敗或達上限，就回復該來源全部新增 seen／項目；其餘已完整核驗來源可保留，頁首明示缺口，整體仍 partial／非零。未帶明確 partial 旗標或發生非預期例外時，仍回復整批。
- 每個來源在私有的 data/health/practitioner-pending 記錄最早未結日期、已核對條目與逐筆分類。只重用同條目、提示、模型和分類規則的有效結果。下次從上次完整來源的覆蓋日與未結日期繼續，保留滾動訂閱源先前已核對的待辦。整源完成後才連同 seen 和週頁狀態更新覆蓋日。NBER 須重新核對全目錄，當期 RSS 缺作者、作者不符或待辦編號從全目錄消失均保留缺口。
- Validea 原 Blog 不可讀時保留失敗監控；由其主站明確連結的官方 Excess Returns RSS 可作獨立「訪談節目」補充來源，不宣稱取回 Blog。節目只收題名、發布日期、連結與題名層的一句話主題導覽；未讀逐字稿／未聽錄音不得宣稱已驗證訪談結論。
- Pass B 必須收到完整的已快取可讀文本，不再只取開頭8,000／11,000字；來源超過600,000 UTF-8 bytes即告警交人工處理，不默默截斷。原文來源需fulltext provenance；沒有讀到的圖表／附件不得說「論文未披露」。導讀與原文用不同來源標籤，metadata線索不能覆蓋正文。
- SIGTERM 取消須終止整個runner，落failed收據並退出143；partial只處理一般來源失敗，不得吞掉取消並繼續提交／推送。
- 原文HTML擷取第6版保留表格儲存格分隔，數學式取其alttext一次，並將TeX的字面百分號轉義還原為可見百分號，避免MathML與TeX註記重複黏合或百分比單位誤拒；單獨數學負號不再被擷取器插入尾端空格；跨表格欄位、普通清單與來源本有的空白不任意拼接。數值與精度不改，舊HTML快取需先備份、依固定arXiv版本重取，不得靠放寬數字比對來接受黏合欄位。來源collector被取消也須回復seen與未發布頁，落failed／143。
- 原第二次修訂可用精確行號JSON只修已定位問題，或沿用完整Markdown；不增加呼叫或嘗試。兩種格式都對最終整頁重新執行相同來源、數字、結構及獨立事實閘；只有未發布草稿適用，既有文章不改。
- 新頁若未過品質閘，最多依原規則重寫一次；退稿與原因只留私有 `data/rejected`，兩次仍失敗就退出告警。
- 導讀日期與論文日期分開標示；未讀原文不得稱作者自述限制；條件式推斷不能改成跨所有券商／系統的必然結論；輔助輸入缺失不能等同生存者偏差。
- 新解構需來源、五軸與 §1–8；摘要不能標成取得全文。數字檢查拒絕沒有來源支持的百分比／小數；這項機械檢查不能證明指標語義完全正確。
- HTML 全文的 TSV 表格若有完整對齊的欄名、明示百分比單位列與至少兩列純數值資料，可把該百分比欄的原值讀作帶 `%` 的數值證據。正負號、精度與欄位對應不變；缺單位、欄數不一致或非數值列不推補。此讀法只作用於檢查用的衍生視圖，不改原文快取；事實審查仍須核對指標、期間與條件。
- 既有人工與歷史文章不做自動內容重寫。待發草稿不進已發布本地索引。
- 既有結構稽核擴至 radar、guides 與根文件。既有警告不冒稱全部硬閘。
- `--allow-verified-partial` 需維護者明確批准啟用：只允許已過來源／內容／結構閘的獨立輸出發布；失敗來源交易回復，整體收據仍為 partial 並告警，不更新完整成功時間。
- 預設只準備草稿；`--publish` 才提交／推送。修補發布仍需維護者批准。
- 成功需品質稽核通過、推送回讀一致、本地 BM25 索引完整且對應已發布 commit。

## 新稿獨立事實審查（2026-11）

- QuantML、arXiv 與 OA 的新解構共用 Pass B：先通過原有數值／來源／結構閘，再由現有 DeepSeek 的獨立請求核對完整來源與整篇草稿，通過才建立新文章。數值相同不代表模型、指標、成本與市場歸屬正確；普通基線不可冒稱 SOTA，結果水準不可寫成改善量。
- 來源日期／標題／URL 依現有來源門核對過的采集元資料；導讀日期不是論文日期。五軸是編輯分類，不是論文自稱標籤。研究事實仍只依完整可讀文本，metadata 摘要不能補來源內容。
- 審查需明確 passed=true 且 issues=[]。空白、截斷、重複 JSON 鍵、欄位不合法、矛盾判定與 API 失敗均不得作通過。單次最多300秒、一次請求；沿用 DeepSeek、單工與既有外部日更／週更硬期限，不延長排程。
- 原有最多兩次草稿嘗試不增加。拒稿問題回饋給下一次寫作，依然只留私有退稿；來源或分類在審查期間變動則停止本篇。私有收據綁定輸入指紋及草稿 SHA256，不含金鑰。
- 審查模型也是可錯的證據，不是學術真相保證。保留來源邊界、明示推斷及既有人工／歷史文章保護；不為清除積壓而放行未通過草稿。

### 最終稿與既有審查的綁定（2026-11-30）

- 五軸表、GitHub 公式／圖示格式及相對連結轉換在原本那一次獨立事實審查前完成；不新增模型呼叫、修訂次數或品質閾值。
- 發布只對本批新方法頁重核通過收據、完整來源及metadata fingerprint、最終稿SHA256。缺失、拒稿、換來源或換稿的收據不得沿用；本地prepare、staged內容與既有pending-publication恢復使用相同約束。
- 既有人工／歷史正文不重審、不自動改寫；同一路徑的來源映射不唯一時不能任選一筆。未觸及的新舊頁面不得因無關歷史slug碰撞而阻塞正常零新稿日更。

---

## 歷史合約（供理解舊語料，不是現役路由設定）

# QWEN_USAGE.md — Opus 主導下「如何使用 qwen」的操作合約

> 原則由 Peter 於 2026-06-21 設定：**智能要求不高的大量任務交給 qwen；放 qwen 上規模之前，先由 Opus 4.8 ultrathink 把怎麼用 qwen 定死。** 本文件就是那份契約。改 prompt / schema / 路由前先改本文件。

## 0. 分工總則

| 角色 | 定位 | 負責 |
|---|---|---|
| **Opus（我）** | 架構師 / 大腦 | 本體論、prompt 模板、JSON schema、品質閘、跨篇綜合（Crossing）、誤分類裁決、docs.json/audit/腳手架 |
| **qwen**（qwen3.5-plus, DashScope CodingPlan, thinking on） | 主力勞動 | 399× 的逐篇蒸餾、分類打標、來源論文抽取、評級、套模板成 markdown、zone overview 初稿 |

鐵律：**Opus 先想清楚並凍結合約 → qwen 在合約內無人值守批量跑 → Opus 抽樣校準、裁決長尾。** qwen 永遠不准自創 zone slug；超出注入清單的一律歸 `unsorted` 交 Opus。

## 1. 任務路由表

| 任務 | Owner | 理由 |
|---|---|---|
| 本體論 / 五軸 / zone 劃分 | Opus（qwen 出草稿） | 手冊靈魂，高判斷 |
| prompt 模板 + JSON schema | Opus | 定義契約本身 |
| 逐篇蒸餾（399×） | **qwen** | 對乾淨輸入做摘要/抽取 |
| 逐篇分類 → zone + 五軸座標 | **qwen** | 在固定本體內打標 |
| 來源論文抽取（venue/arXiv/框架名） | **qwen** | 抽取 |
| 評級 ⚡/🔧/📖/❌ | **qwen** | rubric 驅動 |
| dissection markdown（被選中的篇） | **qwen** | 模板化寫作 |
| zone overview 綜述 | qwen 初稿 → Opus 改 | 輕綜合 |
| Crossing 張力圖（跨篇本質衝突） | **Opus** | 真綜合，非摘要 |
| 去重裁決 / 誤分類修正 | **Opus** | 判斷 |
| audit / docs.json / 腳手架 | **Opus** | 架構 |

## 2. 兩段式 qwen 管線

### Pass A — Router + Metadata（全 399，便宜，temp 0.1，JSON-out）
- **輸入**：`title` + `body`(截 ≤7000 字) + 注入的 taxonomy（zone slug 清單 + 五軸 poles）
- **輸出 schema**（嚴格 JSON）：
```json
{
  "zone": "<taxonomy 裡的 slug，否則 unsorted>",
  "axes": {"data":"...","horizon":"...","paradigm":"...","alpha":"...","autonomy":"..."},
  "rating": "⚡|🔧|📖|❌",
  "tldr": "≤60 字一句話",
  "key_trick": "≤80 字核心 trick",
  "source": {"venue":"ICLR26|KDD|JFE|null","arxiv":"NNNN.NNNNN|null","framework":"名字|null","confidence":"high|mid|low"},
  "tags": ["≤5 個"],
  "dup_of": "重複的 pos 或 null",
  "page_worthy": true
}
```
- **Opus 閘**：跑完先抽 20 篇人工校準 prompt → 凍結 → 再跑全 399。

### Pass B — Dissection 全頁（只給 `page_worthy && rating∈{⚡,🔧} && dup_of==null`，估 ~120-180 篇；其餘變成 zone overview 裡的 registry 一行）
- **輸入**：`body` + Pass A metadata + dissection 模板（量化版：§架構 / §數學 napkin / §數據 / §代碼 / §評測 / §失效與隱含假設 / §對比 / §For Reader）
- **輸出**：依模板的完整 markdown。temp 0.4。
- **不寫**：paper abstract 摘要、主觀讚美。要的是 **對比 + 失效模式 + 如何組合**（沿用 sister handbook AGENTS 反 anti-pattern 規則）。

## 3. 品質閘（機械，零 LLM）
- JSON schema 合法；`zone` ∈ taxonomy slugs；`axes` 各值 ∈ 允許 poles。
- body floor：<300 字標 `thin`，不進 Pass B。
- 去重：同 zone 內 title Jaccard ≥0.6 → flag 給 Opus 裁決（不自動刪）。
- commit 前過 `scripts/handbook_audit.py`（斷鏈/孤兒頁/nav 一致性）。

## 4. qwen 調用紀律
- 走 `_qwen.py`（DashScope coding endpoint，BAILIAN key，thinking on）。
- temp：分類 0.1 / 寫作 0.4。retry 4×（429/5xx，backoff 5*(i+1)s）。
- 並發 ≤4（host 3.5GB RAM 無 swap，序列或小並發）。
- 全程**可續傳**：每篇輸出落 `data/distill/<msgid>.json`，重跑跳過已完成。

## 5. Opus 留在環裡的「縫」
1. 定稿本體論（已：審 qwen 草稿 → `data/taxonomy.json`）。
2. Pass A 跑前抽 20 樣校準。
3. 定 Pass B 入選政策（page_worthy 標準）。
4. 手寫 Crossing atlases + cheat-sheet 五軸總圖。
5. 跑 audit、定 docs.json、修長尾。

## 6. 多源情報層的 qwen 偵察角色（2026-07-22 增）
- **頂刊雷達分類**（`journal_radar.py`）：12 本頂刊新文 → {relevance, zone, rating, 一句話}；temp 0.1、thinking off、json_mode、signal.alarm(85) 硬牆。分類失敗不記 seen → 下週自動重試。
- **GitHub 工程蒸餾**（`gh_quant_issues.py`）：每庫一批高互動 issues → 「坑→解法」JSON；**只依據 issue 原文，數字須逐字在文本中**；thinking on、alarm(170)。
- **正典一句話**（`build_seminal_canon.py`）：開山論文各 ≤40 字「開創了什麼」；引用計數一律 Crossref 機械統計，qwen 不碰數字。
- **OA 一手解構**：復用 Pass A/B（同 §2-4 紀律），origin=oa 由管線機械蓋章，qwen 無權決定來源標籤。

## Trading 專輯日期與有限 Fetch 備援契約（2026-10）

- 專輯 `create_time` 統一轉成上海（UTC+8）日曆日，與原頁 `ct` 相同；不採本機日期、搜尋日期或模型提供日期。既有正式索引日期的遷移須另列逐筆身分、原始時間、舊日期及新日期，交維護者批准後才套用；本候選不修改索引或歷史快取。
- 原公開 HTML 與既有代理均無可讀正文時，才可用現有 DeepSeek Fetch `POST /v1/tools/fetch`，只提交同一個微信官方 HTTPS 公開文章 URL。沿用 `_deepseek._key()`，不新增憑證、供應商或充值；Fetch 成功按次計費，不呼叫 Search、不拿摘要補正文、不生成 HTML 偽裝原頁。原 HTML 成功時保留既有正文、HTML SHA256、題名及日期核對；日期衝突直接 failed，不改用 Fetch。
- Fetch 前核對 `data/health/album.json`：本次列舉完整、狀態與 current/retained 數量一致、`index_sha256` 與完整索引一致、`missing_ids` 與 retained 區段一致。只有索引前 `current_count` 筆可授權；請求條目的 msgid、itemidx、pos、URL、官方題名、原始 create_time、上海日期須逐一相符。retained history、缺收據、雜湊不符或日期不一致均不可解鎖。
- Fetch 每篇每個 process 最多一次、process 總計最多20次，失敗也占嘗試額度；HTTP401/402/403 不重試。HTTP timeout 最多20秒，回應最多2,000,000 bytes；串流按剩餘時間讀取，日更 POSIX 單工路徑另有20秒整次硬牆，並保留較早到期的180秒批次硬牆及輪轉／deferred 保護，不延長既有日更期限。
- 只接受 JSON 物件中的字串 `title`、`content`；若返回 `url`，必須與請求一致。實際返回題名須與官方題名一致，正文須達既有300字下限且含足夠可見文字；空、過大、非 JSON、驗證頁、HTML 頁殼、thin 正文或身分不符均維持 failed，不寫快取。存檔前重核專輯收據與雜湊。操作日誌只留受控錯誤碼，不記金鑰、完整請求 URL 或原始回應。
- Markdown 快取保存來源 `url`、實際 `title`、官方 `wechat_title`、msgid/itemidx、原始 `create_time`、`official_album_index_sha256`、`body_sha256`，並明標 `date_source=official_album_create_time`、`source_format=markdown`、`fetch_provider=deepseek_fetch`。不填 `source_html_sha256`，不宣稱 Markdown 提供發布日期。Markdown 只代表公開文章正文抽取，不代表取得圖像、附件或原論文全文；下游品質、數字及語意標準保持不變，只準備未發布候選。
- 原頁或代理已識別的題名／日期須在正文長度及驗證頁判定前核對；衝突直接 failed，不得由後續代理或 Fetch 蓋過。Markdown 的300字門檻只計可見文字，扣除圖片（含替代文字）、連結目的 URL、引用定義及 HTML 標記／非顯示內容；此計數不改寫儲存正文或正文 SHA256。

## Markdown 來源的數值核對（顯示等價修復）

- 僅 `source_format=markdown` 的來源，先以固定版本 CommonMark 解析器取得可見文字，再作既有逐 token 數值核對。`17\.12` 與 `11\.22\%` 在普通段落顯示為 `17.12` 與 `11.22%`；程式碼中的反斜線仍是字面內容，不得重複解碼。圖片替代文字與連結目的 URL 不作數值證據；未審查的原始 HTML 拒收。原始快取、來源 SHA256、日期與身分鏈不改。
- 既有固定五欄評測表末欄的百分點差允許 `pp`：兩個運算元都必須是原文支持的同單位百分比，差值必須精確等於本方法減基線。散文新增計算、錯誤符號、精度、單位或數值仍拒收，不能用註記「待核」保留無來源數值。
- 解析器依賴鎖在 `scripts/pulsar/requirements-markdown.txt`。部署時在儲存庫根目錄執行該檔案註解的 `--target .pulsar-deps --require-hashes` 安裝；不改全域 Python。相關離線檢查為 `test_markdown_numeric.py`，連同原有來源、期限、取消、文章保護與書目測試執行。


本次可靠性修復：日更漏跑補救呼叫原 `daily_update.sh`，沿用原 1200 秒上限及同一模型設定。分類遇到 JSON／枚舉不合格時，僅在既有 Pro 修復設定啟用下做一次 Pro 重分類；兩次合計仍限原 180 秒。傳輸／憑證錯誤不觸發此重分類，所有分類列舉與 page_worthy 標準不變。

同一來源的後續寫作會沿用已保存的事實退稿意見，僅在來源／metadata fingerprint、退稿位元組雜湊及失敗審查三者相符時讀取。換來源或換稿即忽略。仍限原兩次嘗試，通過完整數值與獨立事實審查才可發布；不把退稿或審查意見當原文事實。

週更每個 Asia/Shanghai ISO 週最多保留原定六篇 arXiv 入庫名額。重跑沿用同一批未完成 ID，不因分類／寫作失敗又吸納下一批；未滿六篇可補齊剩餘名額，下一週另開新批。雷達來源掃描、OA 分支、全文核驗與原 9000 秒期限不變。已分類但未完成的頁面仍由 Pass B 與 pending 檢查追蹤，未通過不能寫成功收據。

經題名、作者與原始書目來源核對的 arXiv 固定作者版本，可在原 OA 完整來源契約下作明列版本的替代：正文、日期與結論只依該作者版本；保留出版社取文失敗紀錄，不推定與正式版相同。寫作與獨立審查都會收到版本、完整來源 URL 及正式全文未取得的界線。全文長度、數值、品質與發布驗收均不變。
