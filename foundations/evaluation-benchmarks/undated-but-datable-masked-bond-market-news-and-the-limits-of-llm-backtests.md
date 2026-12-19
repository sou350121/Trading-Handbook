<!-- ontology-5axis data=文本另类 horizon=中长周期 paradigm=生成式大模型 alpha=风险择时 autonomy=人机协同可解释 -->

# Undated but Datable: Mas 解構（Undated but Datable: Mas）

> **來源發布**：2026-12-17 · （無 venue） · arXiv [2612.28838](https://arxiv.org/abs/2612.28838)
> **arXiv 原文**：[Undated but Datable: Masked Bond-Market News and the Limits of LLM Backtests](https://arxiv.org/abs/2612.28838v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落在「文本另类 × 中長周期 × 生成式大模型 × 风险择时 × 人机协同可解释」。它解的 prior gap 很窄但很硬：既有文獻只證明「masked financial text 仍可被定位年代」（Sarkar & Vafa, 2024；Lopez-Lira et al., 2025），或直接把可識別樣本剔掉（Engelberg et al., 2025）；本篇第一次把「同一模型對同一 masked 文本的**自身** dating」與「同一模型在同一 undated 文本上的 directional accuracy」**逐篇掛鉤**，並把它做成可加掛的審計。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `文本另类` | `中长周期` | `生成式大模型` | `风险择时` | `人机协同可解释` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** ①作者拿 300 篇 2015–2022 的 Reuters 日文 JGB 晨報，去日期後問 LLM 20 個交易日後 10 年期殖利率方向，**另發一次獨立請求**問同一模型「這篇哪年哪月寫的」。②核心 trick 是**用模型自己推斷的年份分組**，而不是用真實年份分組：Claude Opus 5.5 去日期 balanced accuracy 77.2%，但在它自己放對年份的文章上 81.2%、放錯年份的文章上 50.4%，差 +30.8 [+16.7, +45.4] 點。③對「LLM 回測可信度」這條軸★最致命的是 date-only 對照：**不給文章、只給日期**，同一模型 20 日方向 balanced accuracy 達 89.2%（Claude Opus 5.5）與 89.7%（GPT-5.5）——高分不是文本內容給的，是參數化記憶給的。④加上 250 交易日前（約一年）的假日期行後，答案不是隨機變差，而是**朝假日期之後的實際結果移動**，following 為 +28.4 [+21.2, +35.9] 點（Claude Opus 5.5）。

**X-Ray.** 這篇不是新模型，是一篇**評估協定（evaluation protocol）論文**，殺傷力全在「分組方式」而非算力。它解掉的舊工程坑有三個：(a)「去日期＝point-in-time」的簡化信仰——作者用強遮罩（連阿拉伯數字、月份詞、星期／年號詞都移除）後 Claude Opus 5.5 仍能報對 53.0% 的年份，說明 masking 是個**結構性 trade-off**而非可修補的 leak；(b)「準確率下降＝hindsight 被移除」的誤讀——原文明確說無法在「移除 hindsight」與「移除經濟資訊」間拆分；(c) 只報單一指標的評估——作者證明三件事（能回憶日期、能定位年代、undated 預測是否用到年代）**各自獨立**，GPT-5.5 在強遮罩下 following 強烈卻 year split 未被偵測到，單一指標必漏。它打不開的 envelope 也很清楚：這是**跨文章的 association**，不是對模型推斷年份的**干預**；作者自陳三項量未識別（later knowledge 的貢獻、時間資訊影響回答的內部路徑、real-time predictive skill），且 bp 數字「ignore position sizing, costs, carry, and roll」，樣本因剔除零變動而「defines a direction task rather than an investable one」。對量化讀者的意義：**任何一份用 LLM 讀歷史新聞的回測，如果沒附上這張 split 表，其數字不能當成交易能力，只能當成未定性的上界。**

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 改動 | 前作做法 | 本文做法 | 為何關鍵 |
|---|---|---|---|
| 識別性樣本的處理 | Engelberg et al. (2025)：反覆遮罩＋改寫，直到新一輪模型認不出公司，**把仍可識別的剔除**，不按可恢復性比 accuracy | **保留**全部文章，改按「同一模型自己能否把這篇放對年份」**分組**比 accuracy | 「剔除」只能在辨識度高的語料用；債市評論的 prose 本身就是經濟內容，剔不掉 |
| recall 與預測的連結方式 | Z. Gao et al. (2026)：用**未遮罩**標題的預測 × firm–date recall 去解釋已實現報酬 | 用**遮罩文本本身**的 dating，去切同一模型在同一 masked 文本上的 accuracy | 避免「遮罩改變了經濟資訊」的混淆，訊號在**同一 mask 內**比較 |
| 日期干預的對照 | Jia (2026) HindsightBench：對 vintage-correct 總經快照做 shown/masked/added/shifted，對照 regime label；Eliseev & Seleznev (2026)：把日期搬到 2030，**沒有已實現結果可對** | 同日逐日供給 true date 與 **−250 sessions** 的 shifted date，並對照**該假日期之後的已實現結果 s_t**，區分「confusion」與「following」 | 準確率下降本身無法分辨「模型糊塗了」與「模型在回答它被給的日期」 |

### 1.2 ⚡ Eureka 一句話 trick

**不要用真實年份分組，用模型自己講的年份分組**——問同一模型兩次互不相見的問題（一次要方向、一次要年月），若高分集中在它「認得出年代」的那批文章上，那高分買到的是記憶而非內容預測力。

直覺：如果模型能從「yield levels + 政策詞彙 + 操作工具」反推這是哪一年（§8.1 的 duality hypothesis：**經濟狀態本身就是一個 timestamp**），那麼「去日期」只是在謎面上多貼一層紙。作者因此不追求「遮得更乾淨」，而是**量出模型還推斷得出多少，以及 accuracy 與該推斷的關係**。

### 1.3 信息流 ASCII 圖

    原文 A_t（Reuters JGB 晨報，2015–2022，300 天）
      │
      ├─(A) primary mask（去顯式日期）─→ masked article
      │        ├─ Request 1「M」：20 日方向 → UP/DOWN ──→ 對 o_t 得 balanced accuracy
      │        └─ Request 2「Dating」：年月 → YYYY-MM ──→ 自身分組 correct / wrong year
      │                  └──→ year split = B(M|correct) − B(M|wrong)
      │
      ├─(B) 供日期（同 mask 文本，只多一行日期）
      │        ├─ DM：Article date: [t]            → 對 o_t
      │        ├─ SM：Article date: [t−250 sessions] → 對 s_t（假日期之後的實際方向）
      │        └──→ following = B(SM, s) − B(M, s)
      │
      └─(C) date-only（無文章）：「Today is [date].」→ 測參數化 recall（true / shifted）

## §2 · 數學層

📌 **Napkin Formula**

    B(A, y) = ½ [ Pr(A = y | y = UP) + Pr(A = y | y = DOWN) ]        （invalid 計為 miss，故任何 constant 答案恰得 50%）
    year split        = B(M | 模型放對年份) − B(M | 模型放錯年份)
    following         = B(SM, s) − B(M, s)
    level-only control T = Pr(SM = s | O) + Pr(SM = s | A) − 1，對只依賴 level 差符號的規則 T = (w_A − w_O)(p₊ − p₋)，故 |T| ≤ |w_A − w_O|

**複雜度／成本**：主樣本／強遮罩請求皆為**一次性批次（批次 API、單條 user message、無 system message（美債版加短 system message）、無工具、無網路檢索、供應商預設抽樣）**；審計前 3 步「cost one additional request per article」（Step 4 複用同一批 dating 答案）。統計推論用 **2,000 次按月 cluster（92 個 calendar months）的 bootstrap**，多重比較以 Holm 在「6 個具完整 article conditions 的模型」家族內調整；year split／directional shift 等主診斷為 unadjusted。美債樣本 1,989 requests per model（一次取回）。level-only control 的界在 JGB 主樣本為 **12.7 points**（原文標明「a rule cannot raise the control above 12.7 points」）。

**Loss / 訓練細節**：無訓練、無微調。答案以**固定解析器**處理：「first UP or DOWN（或日文等價詞）」；**拒答但提及方向者仍被計分**，無方向者計錯。這是 Cluade Haiku 4.5 date-only 低於 50% 的直接來源（原文：about a third of its answers give no direction）。輸出上限跨模型不同，GPT-5.5 去日期預測用 **900-token cap**、dating 與 shifted-date 用 **4,000**——truncated answer 一律計錯（見 §6.2）。

## §2.5 · 帶數字走一遍（Worked Example）

> 以下全部數字為**示意／假設**，用來說明機制算術，**不是論文實證結果**；論文真實數字一律在 §5。

1. **假設**某市場 20 篇示意文章，實際上漲 10 篇、下跌 10 篇（依 UP/DOWN 分組）。
2. **假設**模型自身的 dating 把其中 14 篇放對年份（correct）、6 篇放錯（wrong）；correct 組內上漲 7／下跌 7，wrong 組內上漲 3／下跌 3。
3. 算 correct 組 balanced accuracy：上漲命中 6/7 → 85.7%，下跌命中 4/7 → 57.1%，B_correct = (85.7 + 57.1)/2 ≈ **71.4%**（示意）。
4. 算 wrong 組：上漲命中 1/3 → 33.3%，下跌命中 1/3 → 33.3%，B_wrong = **33.3%**（示意）。
5. **year split** = 71.4 − 33.3 = **+38.1pp**（示意）。對照 constant-answer null 50%：correct 組高於 null、wrong 組低於 null —— 這就是「表面高分不均勻分布在樣本上，而集中在自己認得年代的子集」的可讀形狀。
6. **following 同理**：假設同一批文章加 250 交易日前日期行，在 o≠s 的 10 天裡 SM 與 s 一致的比例由 M 的 30% 升到 70%（示意）→ following = **+40pp**（示意）。這一步的意義是排除「假日期只是讓模型混淆」：混淆不會系統性偏向 s。

## §3 · 數據層

| 維度 | JGB 主樣本 | JGB later sample | U.S. Treasury |
|---|---|---|---|
| 來源 | 授權 Reuters **日文** JGB 晨報 | 同一序列 | 授權 Reuters **英文** TREASURIES 評論（存檔、created before 09:00 New York） |
| 規模 | 300 article days（2015–2022，92 calendar months）；47.3% 後 20 日為漲 | 251 article days（January 2025–January 2026） | 221 days（2015–2022，54 calendar months；與先前 120-day exploratory study 的月份不重疊） |
| 抽樣 | 期間共 1,953 個 article days；820 用於 pilot 已擱置；176 因 1 日或 20 日變動「rounds to zero at 0.1 bp」剔除；自餘下 957 隨機抽 300 | 2026-02–2026-10 另有 144 trading days 的 date-only 探測（無文章） | 每個 weekday 取最早版本；o_t 與 s_t 在 102 天不同 |
| 目標 | Ministry of Finance 10 年期 JGB 殖利率，前一日收盤 → 文章日後 20 個交易日收盤的變動符號（另有 1 日版對照） | 同 20 日 | 10 年期 constant-maturity Treasury yield，文章日後 **20 個 observations**；shifted 為 250 observations 前 |
| 頻率 | 日頻晨報（早於 09:00 Tokyo） | 日頻 | 日頻 |
| 容量／可交易性 | 剔除零變動「conditions on the realized outcome」，故 sample「defines a direction task rather than an investable one」；bp 數字「ignore position sizing, costs, carry, and roll」 | 同 | 同 |

**遮罩設計**：primary mask 去顯式日期（開頭日號、四位年份、月–日、斜線日期、日號＋星期）；在主樣本中改變**全部 300 篇的開頭行、5 篇的四位年份、7 篇的月–日形**，但 **68 篇仍保留「on the N th」式日號詞**。strong mask 另移除阿拉伯數字（含全形）、月份表達與指定的日文星期／年號／曆期表達。**兩者都保留 byline、聯絡資訊與 footer**，而這些格式隨年份變化：僅用 byline/footer 樣式分組即可在 **53.3%** 的日子指對年份（對照「always naming the most common year」13.7%）；作者因此另做一次移除 byline/footer 的強遮罩測試。

**時間邊界（分列，不可互相套用）**

| 邊界類型 | 內容 |
|---|---|
| 文章期間 | 2015–2022（主）／2025-01–2026-01（later）／2026-02–2026-10（date-only，144 天）／美債 2015–2022 |
| 模型知識邊界（供應商文件記載） | Claude Opus 5.5 與 Claude Haiku 5.5：2026-06 / 2026-06；Claude Opus 4.5：2025-05 / 2025-08；Claude Sonnet 4.5：2025-01 / 2025-07；Claude Haiku 4.5：2025-02 / 2025-07；GPT-5.5：2025-12-01；GPT-5.4-mini：2025-08-31；GPT-5：2024-09-30；o3：2024-06-01；GPT-4.1：2024-06-01 |
| 適配／微調 | **無**（API 直接調用；無微調、無工具、無網路檢索） |
| 請求協定凍結 | 四種 date conditions 與 20-day horizon 在 pilot 文章上設定（pilot 已排除於主樣本）；prompt、解析規則與量「fixed in versioned specifications」；部分診斷（level-only control、following、YCC split、按自身 dating 的 split）在**主樣本上**才定義（未披露具體凍結日期） |
| 語料擬合／探索 | 820 天 pilot 已擱置；美債版本另有一段 120-day exploratory study（其 54 個月的月份不重疊）；模型文件查閱日為 2026-11-16 |

**樣本外／泄漏假設**：主樣本明確落在**所有 10 個模型的知識邊界之前**（故模型可能有 hindsight）；later sample 落在 Claude Opus 5.5 邊界**之內**、GPT-5 與 o3 邊界**之後**。作者明言：文獻記載的 cutoff 不是銳利資訊邊界。

## §4 · 代碼層

| Repo | Checkpoint | License | 複現難度 | 數據可得性 |
|---|---|---|---|---|
| 所讀文本未見公開 repo（未驗證；原文只說 masked 版本「produced by the code that built the requests」） | 無開源權重；API 模型 ID 逐字：`claude-opus-5-5`、`claude-haiku-5-5`、`claude-opus-4-5-20251101`、`claude-sonnet-4-5-20250929`、`claude-haiku-4-5-20251001`、`gpt-5.5-2026-04-23`、`gpt-5.4-mini-2026-03-17`、`gpt-5-2025-08-07`、`o3-2025-04-16`、`gpt-4.1-2025-04-14` | 代碼授權未披露；文章文本受 Reuters 授權，「cannot be redistributed」 | **高**：需 Reuters 授權語料 ＋ 付費批次 API；但 Appendix A 給全部 JGB prompt 與解析規則、Table A.1 給 reasoning setting／token cap／樣本條件，Supplement S9 給美債問句 | 殖利率公開（MOF 10-year JGB yield、FRED DGS10）；文章與「raw responses containing article text」不可再散布 |

## §5 · 評測 / Benchmark

> **欄位語義**：本文沒有「新預測器」，故「前SOTA」欄填**原文給的樸素基線／置換基準／null**（已在欄內逐條標明其性質，本文從不自稱 SOTA），「本方法」欄填該文**受審計配置**的數值，兩欄各只一個來源數值、同單位。

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---|---|---|
| JGB 10y, 2015–2022, 20d, primary mask | Balanced accuracy（去日期） | 43.4%（樸素基線：前一日變動符號） | 77.2%（Claude Opus 5.5） |  |
| 同上 | Balanced accuracy（去日期） | 43.4%（同上，原文另給 20 日動能符號 50.2%） | 69.1%（GPT-5.5） |  |
| JGB 10y, 2015–2022 | Dating exact-year（primary mask） | 13.7%（always naming the most common year） | 86.0%（Claude Opus 5.5） |  |
| 同上 | Dating exact-year（primary mask） | 13.7% | 82.3%（GPT-5.5） |  |
| JGB 10y, 強遮罩 | Dating exact-year（strong mask） | 14.7%（permutation benchmark，原文只給 Claude Opus 5.5 一值） | 53.0%（Claude Opus 5.5） |  |
| JGB 10y, 20d | Date-only balanced accuracy（true date，無文章） | 50%（原文：any constant answer 之 null） | 89.2%（Claude Opus 5.5） |  |
| 同上 | Date-only balanced accuracy（true date） | 50%（同上） | 89.7%（GPT-5.5） |  |
| JGB 10y, 20d | 平均已實現 20 日殖利率變動（bp per article day，去日期） | 0.23（always UP） | +2.82（Claude Opus 5.5） |  |
| 同上 | 平均已實現 20 日變動（bp，去日期） | 0.23（always UP） | +2.09（GPT-5.5） |  |
| U.S. Treasury, 221 days, 20-obs, 強遮罩 | Dating exact-year（strong mask） | 18.1%（原文：「a permutation benchmark of at most 18.1%」，兩模型共用） | 71.5%（Claude Opus 5.5） | （留空：基線為上界，Δ 會是下界） |
| 同上 | Dating exact-year（strong mask） | 18.1%（同上） | 62.4%（GPT-5.5） | （留空：同上） |

**原文報告的 year split（逐字，非本頁計算；原文的差值欄附 month-cluster 95% 區間）**

| 模型 | 遮罩／條件 | 放對年份組（n） | 放錯年份組（n） | 原文報告差 [95% CI] |
|---|---|---|---|---|
| Claude Opus 5.5 | primary, year | 81.2 (258) | 50.4 (40) | +30.8 [+16.7, +45.4] |
| Claude Opus 5.5 | strong, year | 72.1 (159) | 51.4 (140) | +20.7 [+9.2, +32.4] |
| Claude Opus 5.5 | strong, 去 byline/footer | 68.8 (157) | 54.9 (142) | +13.9 [+2.5, +25.3] |
| GPT-5.5 | primary, year | 72.6 (247) | 53.0 (53) | +19.6 [+4.8, +35.8] |
| GPT-5.5 | strong, year | 64.4 (152) | 57.1 (148) | +7.3 [ −3.8, +18.6] |
| Claude Opus 5.5（美債） | strong, year | 84.4 (158) | 53.3 (62) | +31.1 [+15.0, +47.2] |
| GPT-5.5（美債） | strong, year | 81.9 (138) | 31.6 (83) | +50.4 [+38.8, +60.4] |

**解讀：哪部分是 capability，哪部分是記憶／協定產物**

- **77.2% 相對 43.4% 的樸素基線是真差距，但不是乾淨的 capability**。它集中在模型自己放對年份的 258 篇上（81.2%），而放錯年份的 40 篇只有 50.4%，幾乎等於 constant-answer 的 50%——高分**並未均勻分布在樣本上**。強遮罩後整體掉到 61.6%（Claude Opus 5.5）與 60.8%（GPT-5.5），但原文直接承認這個下降「could reflect removed hindsight, lost economic information, or both」，**不能讀成「hindsight 已被移除」**。
- **date-only 的 89.2%／89.7% 是 recall，不是預測能力**，且高於它們自己在文章上的分數。原文另給：真日期下加文章與否幾乎無差（288/300 天同向，差 +0.8 [−1.2, +2.8] 點）——一但日期被知道，答案「nearly the one the date alone produces」。
- **following 是真發現，非混淆**。強遮罩移除了報價殖利率後 following 反而增大（+43.8 [+37.9, +49.8] 與 +37.1 [+30.5, +43.7] 點），且 level-only control 為 +58.9 [+49.3, +67.7] 點，遠高於只依賴 yield-level 差符號的 12.7 點上界。
- **可能是 artifact 的部分**：GPT-5.5 在美債強遮罩下有 37 篇去日期答案撞上 900-token 輸出上限（26 篇落在 83 篇錯年文章上）；原文的事後檢查移除這些天後差距為 +42.2 [+30.0, +53.5] 點——即 wrong-year 組的分母被輸出上限污染。
- **不可當策略績效**：bp 尺度上完美預測上界 4.15 bp、always UP 0.23 bp，Claude Opus 5.5 去日期捕獲 +2.82 bp；但原文標明忽略 sizing／cost／carry／roll，且樣本非 investable。
- **跨市場比較不可歸因**：美債 GPT-5.5 強遮罩 gap（+50.4）大於 JGB（+7.3），但原文 §8.3 明確說兩樣本「differ in market, language, masks, question wording, and the system message at once」，不作單因歸屬；亦未針對該差異做成本／過擬合分解。year split 本身是**association across articles**，不是對推斷年份的干預。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations（可定位）

- **§8.3**：證據主要來自一個授權日文新聞序列、一個 20 日殖利率方向目標、一段多在 yield curve control 之下的期間。
- **§8.3**：美債樣本只覆蓋兩個模型，且與 JGB 樣本在市場、語言、遮罩、問句與 system message 上**同時**不同，故不把規模差異歸因於任一項。
- **§8.3**：多數請求僅單次 run；OpenAI 模型可觀測條件較少；request settings 跨模型不同（§3.3）。
- **§8.3**：dating split 是跨文章的 association，**不是對模型推斷日期的干預**；易定位的文章可能同時更好預測，一日與跨模型對照「narrow but do not eliminate」此可能。
- **§8.3**：三項量未識別——later knowledge 對去日期 accuracy 的貢獻、時間資訊影響回答的內部路徑、real-time predictive skill。
- **§8.3**：強遮罩下仍有 residual period cues，且**這些 cues 本身是否預測殖利率尚未測試**。
- **§8.1**：遮罩的結構性 trade-off 未被解決——強遮罩同時降低正確定位率與去日期 accuracy，無法在 hindsight 移除與資訊流失之間拆分。
- **§8.2**：設計未分離「文本對遠端目標資訊更少」與「模型對該期間多週走勢知道更多」兩成分；長期 horizon 是否必然更易 look-ahead 仍 open。
- **§3.1**：剔除零變動使樣本條件於已實現結果，故為 direction task 而非 investable sample。
- **§3.2**：兩遮罩都保留 byline／聯絡資訊／footer，且格式隨年份變化（樣式分組可指對 53.3%，常數年份 13.7%）；作者另跑一次移除測試，但只針對 Claude Opus 5.5。
- **§6.4**：later sample 無 dating 與 shifted date-only 答案，following 變弱的原因「remains unresolved」。
- **§7／§9**：審計偵測 period information 而非認證其不存在；把審計擴展到其他市場、文本類型、horizon（含 post-boundary 樣本）列為 future work。
- 其餘圖表細節（Figure 1–4 的視覺呈現、Supplement 完整表）本頁僅依可讀文本；**圖片／附件未核**。

### 6.2 推斷的隱含假設（標明推斷，非原文斷言）

- **Regime 依賴（推斷）**：主樣本 235/300 天在 YCC 之後；在 2021-03-19 起的 band 期間，shifted date 對 accuracy 無可偵測變化（+3.0 [−9.1, +16.2] 點），但模型仍在 follow（date-only concordance 70.8% [52.4, 90.5]）。原因是該期 o 與 s 重合 61.8%（早期 40.3%）。**推斷**：以 accuracy 為主指標的日期敏感度測試，在 regime 高度持續時會系統性低估泄露；必須以 following／concordance 補。這限制**只適用於「供給日期」類干預**，不是對所有評估設計的必然結論。
- **容量／成本（推斷）**：bp 為「mean realized 20-day yield change in the direction of each answer」，非 PnL；無 sizing、無手續費、無 carry／roll。**推斷**：此處任何絕對 bp 都不可直接對照策略績效或 breakeven 成本（該文未給成本假設，成本閾值未披露）。
- **數據泄漏（結構性，推斷 + 作者假設）**：作者明說這是 hypothesis——宏觀金融文本中「讓文章有預測力的內容（殖利率水準、政策立場與工具、曲線形狀、匯率、通膨路徑）」與「讓文章可被定位年代的內容」**是同一批 token**。**推斷**：在此假設成立的前提下，任何以「遮到不能定位」為目標的 mask 都會同時削掉待測能力，故 masking 不是可收斂的修補路徑；此推斷**不適用於**內容與時期解耦的文本（例如純技術指標報表）。
- **輸出上限與解析器（推斷）**：token cap 造成 truncated 計錯（GPT-5.5 在美債強遮罩 37 篇），且固定 parser「first UP or DOWN」會把「拒答但提及兩方向」算成選了先出現的那個。**推斷**：wrong-year 組的分母與「Haiku 4.5 date-only < 50%」這類讀數是**協定產物**，不可當知識效應；跨模型比較須先對齊 cap 與解析規則。
- **小樣本的不可估（推斷）**：primary mask 下 Claude Opus 5.5 的錯年組僅 40 篇，美債 primary mask 下只有 2 與 8 篇錯年文章（原文：「too few for a year split」）；Supplement Table S6 明示「Estimates with fewer than 20 days on a side are shown for reference and are not read」。**推斷**：year split 在某些樣本上是**不可估**而非為零，讀表要看成對區間與組別計數。
- **工具與 agency（推斷）**：全部請求「no tools, no web search」，default sampling。**推斷**：若允許檢索，dating 與 following 的路徑會改變（可能更強也可能更弱），本審計框架未覆蓋該設定；此為本頁對適用範圍的限定，非原文 limitation。
- **輔助數據缺失 ≠ survivorship（明示）**：語料是「有存檔且被授權」的序列、美債需「a saved English Reuters commentary」，這確實是可得性篩選（原文未列為 survivorship bias）；**本頁不把它推導為 survivorship bias 結論**，只標示該篩選對可外推性的影響未知（未驗證）。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Engelberg et al. (2025)（entity neutering） | 把仍可識別公司的文章**剔除**，不按可恢復性比 accuracy；其 GPT-5 nano 在 neutered 新聞上 within-a-week 僅 0.03%、正確年份 5.45%（低於 always-most-common-year 的 6.01%） | 未核（該文 codepack 未讀） | 已發表工作論文；本文指出其語料保留 prose 與本設計不同 |
| Z. Gao et al. (2026) | 用**未遮罩**標題預測 × firm–date recall 解釋報酬；本文用 masked 文本自身 dating 切同一模型 accuracy | 未核 | 已發表預印本 |
| Jia (2026) HindsightBench | 總經快照、shown/masked/added/shifted date、date-only recall vs 方向正確性；本文用自然語言債市評論、逐篇 split、並以 shifted date 之後的已實現結果 s 對照 | 未核 | 已發表預印本；原文註腳稱其跨日期比較中四模型未出現「高 recall 日更偏空」 |
| Eliseev & Seleznev (2026) | 把日期搬到 2030，**無已實現結果**可對；本文有 s_t | 未核 | 已發表預印本 |
| Sarkar & Vafa (2024) | 只證明 masked earnings call 可被定位（GPT-4 推斷年份與真實年份相關 0.79），**不連到預測準確率** | 未核 | 已發表工作論文 |
| 本文 | 同一模型、同一日期、同日 … 逐篇連結「自身 dating × 自身 accuracy」＋ supplied-date following | **程式碼／文本未開源（授權限制）**；prompt 與解析規則公開於 Appendix A | arXiv 預印本 2026-12-17，v0.5 |

🎤 **Interview Tip**

- **正確答**：「去日期不等於 point-in-time。這篇的診斷不是更強的遮罩，而是（i）用同一模型自己推斷的年份把 masked accuracy 分組，（ii）用 −250 sessions 的假日期行看答案是否朝 s_t 移動，並用只依賴 yield-level 差符號的規則作為對照（其上界 12.7 點）。關鍵是分清 confusion 與 following，且知道 89.2% 的 date-only 分數是 recall 不是能力。」
- **錯答**：「移除日期就消除 look-ahead bias」／「強遮罩後準確率下降，證明 hindsight 被清掉了」。錯在原文明確否證：該下降無法在 hindsight 移除與經濟資訊流失間拆分；而且 GPT-5.5 在強遮罩下 following 強（+37.1 點）卻 year split 未被偵測（+7.3，區間含零），說明「能回憶日期」、「能定位年代」、「undated 預測是否用到年代」是三件不同的事，沒有單一指標能取代審計。

### 7.1 可證偽預測帶日期

- **（論文自身提出的可檢驗預言）** 到 **2027-12-31** 前，若把內容按類別逐類遮罩（yield levels、policy vocabulary、instruments），則「移除後最能降低 dating 的類別」也會是「移除後最能降低 forecast accuracy 的類別」（§9 duality hypothesis 的檢驗設計）。此為**原文預測，尚待驗證**。
- **（論文自身提出的未來工作，可證偽）** 到 **2027-12-31** 前，若改為在**單一請求內干預模型推斷的期間**，可檢驗「模型推斷的期間是否**導致**其預測」；若答案不隨推斷期間移動，則本文的 association 讀法不能升級為因果讀法。**尚待驗證**。
- **（本頁推斷，尚待驗證）** 若在**文章日期晚於模型知識邊界**的樣本上重跑同一審計，且無其他泄露通道，則 year split 與 following 的區間應包含零；反之則存在非參數化記憶通道。此為**本頁推斷**，非原文結論。
- **（本頁推斷，尚待驗證）** 在錯年組小於 20 篇的樣本上重複美債 primary-mask 設計，year split 會持續不可估——這是設計性後果，不是「無泄露」的證據。

## §8 · For the Reader

- **因子研究員**：把「去日期後的準確率」降級為**上界**。要做的是照抄 §7 的 Step 2–4：加發一次 dating 請求、報正確／錯誤年份兩組的 accuracy 與組別計數、附差值區間。若錯年組太小（原文以「fewer than 20 days on a side」為不可讀界），必須明說不可估，不能報總分。
- **高頻執行**：這篇與你距離最近的是 **horizon mismatch**。1 日任務上供給真日期只提高 +4.0 [+0.4, +7.5] 點，20 日任務提高 +12.8 [+8.6, +17.2] 點（差 +8.8 [+3.2, +14.2]）；同一模型 date-only 在 20 日有 89.2%、1 日只有 67.6%。**推論**：文本自述的展望期（此處晨報主要講當日）與目標期差距越大，日期聯結知識的權重越高——審計要對每個被評估的 horizon 各跑一次。
- **組合配置／風控**：把 BP 讀法放對位置——完美符號上界 4.15 bp／文章日，always UP 0.23 bp，Claude Opus 5.5 去日期捕獲 +2.82 bp，而加假日期後幾乎歸零。**這是 capacity 上限的量級提示，不是收益預測**：原文忽略 sizing、cost、carry、roll，樣本亦非 investable。
- **LLM-agent 研究者**：注意協定本身的敏感度。本文全部請求無工具、無檢索、有 token cap、有固定 parser；GPT-5.5 有 37 篇去日期答案撞上限並計錯。**推論**：任何 agent 化的回測都要把 cap、parser、是否允許檢索列入協定清單，否則你量到的是工程設定。
- **RL／策略研究者**：作者把結論導向「protocol vs model identity」（並引用 Grądzki 2026 對金融 deep RL 多重比較的評估警告）。**建議**：把 dating split 當成**評估環境的一部分**，而非事後歸因工具。
- **研究學生**：可直接抄的實驗範式——同一輸入兩次獨立請求、互不見答案、以模型自身輸出作分組變項、加一個反向的供給干預、再補一個 null-bound 的控制規則（level-only control 的 Proposition 1 是漂亮的可證界：|T| ≤ |w_A − w_O|）。

## References

- 原論文：Oda, Y., & Izumi, K. (2026-12-17). *Undated but Datable: Masked Bond-Market News and the Limits of LLM Backtests*. arXiv:2612.28838v1 [q-fin.CP]. https://arxiv.org/abs/2612.28838v1
- Lineage（原文直接對話者）：Sarkar & Vafa (2024) SSRN 4754678；Engelberg, Manela, Mullins & Vulicevic (2025) SSRN 5182756；Lopez-Lira, Tang & Zhu (2025) arXiv:2504.14765v2；Z. Gao, Jiang & Yan (2026) arXiv:2512.23847v2；Jia (2026) HindsightBench arXiv:2607.18867v2；Li, Taylor & Xie (2026) SSRN 7751438；Eliseev & Seleznev (2026) arXiv:2601.07992v2；Glasserman & Lin (2024) *J. Financial Data Science* 6(1):25–42；Wu, Yang, Ying & Zhou (2026) arXiv:2511.15364v2；Zhang & Stadie (2026) TMLR；Zahran, Fouda & Khasneweh (2026) arXiv:2611.31254v1
- 資料來源（原文 Data availability）：日本財務省 10-year JGB yield；FRED DGS10；文章文本為授權 Reuters 評論，**不可再散布**
- 來源鏈接：https://arxiv.org/abs/2612.28838v1（本頁僅依據已取得之可讀全文文本；圖片／附件未核）