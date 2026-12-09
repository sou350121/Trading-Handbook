<!-- ontology-5axis data=文本另类 horizon=日频波段 paradigm=监督回归 alpha=因子挖掘 autonomy=人机协同可解释 -->

# Structural Attention and 解構（Structural Attention and）

> **來源發布**：2026-12-06 · （無 venue） · arXiv [2612.09376](https://arxiv.org/abs/2612.09376)
> **arXiv 原文**：[Structural Attention and Sentiment](https://arxiv.org/abs/2612.09376v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落在「文本另類／日頻波段／監督回歸／因子挖掘／人機協同可解釋」。它解的不是「情緒能不能預測報酬」這個舊問題，而是把社群信號本身當成被解釋變數、用 415 個公司特徵滾動樣本外拆成 Char/FE/Res 三分量，去問「特徵可解釋的部分」與「殘差部分」誰才是報酬預測力的載體——並用兩個投資者社群（Guba vs Xueqiu）做自然對照。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `文本另类` | `日频波段` | `监督回归` | `因子挖掘` | `人机协同可解释` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1（圖片內座標、圖 4 各期點估計、Table A.4/A.5/A.6 全表未逐一核）。
**TL;DR:** 用 more than 500 million 則 Guba 與 Xueqiu 貼文（合併樣本 5,489 家 A 股公司），把 attention 與 sentiment 各自以 415 個 point-in-time 特徵加 firm FE 做滾動樣本外分解成 Char、FE、Residual。核心 trick 是「解釋力度與增量預測力反向」：特徵與 firm FE 解釋了 48.3%（Guba）與 47.9%（Xueqiu）的樣本外 attention 變異，但 Char attention 在控制同特徵集的 Elastic Net 報酬預測後只剩 -0.6 basis points（不顯著）；反過來 sentiment 只有 7.7% 與 1.5% 可解釋，Char sentiment 卻是 -6.9 basis points（Guba）與 5.3 basis points（Xueqiu）、且兩平台反號。對「因子挖掘」軸★的意義：情緒的 alpha 不在情緒水平，而在「社群把哪些特徵權重寫進情緒」這件事本身。

**X-Ray.** 這篇的真正位置不是「又一個 text alpha」，而是把 text signal 從 *predictor* 降級為 *object of measurement*——一個可被橫截面特徵回歸的應變數。這個降級換來三件事：其一，把「情緒很吵」這個已知事實量化成一個可比較的 R² 差距（attention approximately one-half、sentiment less than one-tenth），並用 Random Forest／Gradient Boosting／XGBoost 證明這個差距不是線性誤設；其二，把兩個平台的差異從「語料不同」推進到「權重不同」（profitability 與 investment 的橫截面權重分歧），這是舊文獻（Cookson et al. 2024 的平台共性 vs 平台特異性）沒有拆到的一層；其三，horse race 用同一組 415 特徵同時造分解與造報酬預測，邏輯上是乾淨的「同信息集、不同加權」檢定。

它打不開的 envelope 也很清楚：同日關聯（Guba Char sentiment 對同日 AR 為 263.2 basis points、Xueqiu 為 77.6 basis points lower return）比次日係數大得多；但 Table 4 註明那些只是 contemporaneous associations，§4.3.3 明確不確立因果方向，所以不能據此推論情緒跟隨價格或「絕大部分預測力是同期鏡像」。能穩說的只有：次日可交易的那一段小一個量級，且所讀文本未見交易成本、換手、借券可行性處理；30 日多空 alpha（0.992 與 0.921 percentage points）在扣除成本後能否存活，文本未給答案。對量化讀者的正面價值：這是一個方法論模板——「先把信號對已知因子集做樣本外正交化，再看殘差與擬合值誰帶 alpha」，可直接搬去任何 alt-data。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 維度 | 前作（所讀文本所述） | 本文改動 | 工程意義 |
|---|---|---|---|
| 被解釋對象 | Cookson et al. (2024)、Engelberg et al. (2026) 等直接把社群信號對報酬／異象連結 | 把 attention／sentiment 當成 Y，用 415 特徵 + firm FE 做滾動樣本外映射 | 信號從「預測子」變成「可分解的中間產物」，才問得出「哪一部分帶 alpha」 |
| 平台比較方式 | 分別看兩平台原始信號的共性與報酬意涵 | 固定同一樣本、同一標準化、同一組 Elastic Net 超參，分別估 β^Guba 與 β^Xueqiu | 差異被鎖定在「權重 β」而非「樣本／調參」 |
| 報酬檢驗設計 | 原始信號 → 報酬 | Char／FE／Res 三分量聯合進 Fama–MacBeth，並用**同一組 415 特徵**的 Elastic Net 報酬預測作 horse race 控制 | 分離「重複定價已知特徵」與「社群加權方式」的增量內容 |

另有一個對照點：Didisheim et al. (2026) 把新聞中「無法由特徵預測」的部分隔離出來；本文反其道，把**可被特徵解釋的部分**留下當研究對象，理由是「社群如何加權特徵」本身就是經濟上有意義的量（§1）。

### 1.2 ⚡ Eureka

> **一句話**：不要把「情緒」當成盈餘意外的代理變數，要把「特徵 → 情緒」這條映射的係數當成研究對象——因為同一組特徵在兩個社群被賦予不同權重，而這個權重差異帶相反號的次日報酬。

直覺：若情緒只是基本面信號的雜訊版，那麼「特徵可解釋的情緒」應該在控制特徵報酬預測後失效。實測沒有失效（-6.9 / 5.3 basis points，1% 顯著），反而兩平台反號——說明擬合值裡裝的不是基本面，是**社群的解讀習慣**（原文以 suggests / may reflect 表述，未排除其他機制）。這也是它與「情緒即散戶錯誤定價」敘事的關鍵分歧點。

### 1.3 信息流

```text
Guba / Xueqiu 貼文（t 日 00:00:00–23:59:59 北京時間）
   └─ DataGo 情緒標註（正/中/負）
        ├─ Attention_{i,t} = log(1 + N_{i,t})
        └─ Sentiment_{i,t} = (N+ − N−) / (N+ + N− + N0)
                     │
415 個 point-in-time 特徵 X（市場類用 t−1 收盤；財報類依披露日）
   └─ 每日橫截面標準化 → 去 firm FE + date FE → X̃
                     │
    ┌── 39 個月 train / 9 個月 validate 選 (λ, ρ) ──► refit 48 個月 ──► β̂_t
    │
    ├─► Char_{i,t} = X̃_test′ β̂_t                         （特徵貢獻部分）
    ├─► FE_{i,t}   = μ̂ + α̂_i                             （截距 + firm FE）
    ├─► Full_{i,t} = Char_{i,t} + FE_{i,t}
    └─► Res_{i,t}  = Raw − Full_{i,t}

        Fama–MacBeth：AR_{t+1} ~ 12 個分量（2 平台 × 2 測度 × 3 分量）+ 10 期 lag
        Table 4   ：同一組分量 ~ 同日 AR_t（同時性，非 alpha）
```

## §2 · 數學層

### 📌 Napkin Formula

在去雙向固定效應後的空間裡估 Elastic Net，再把擬合值與殘差拆開：

```text
Ỹ_{i,d} = X̃_{i,d}′ β + ε ,   β̂ = argmin { (1/N)Σ(Ỹ − X̃′β)²
                                          + λ[ ρ‖β‖₁ + (1−ρ)/2 ‖β‖₂² ] }      (21)

Full = Char + FE
Char = X̃_test′ β̂
FE   = μ̂ + α̂_i
Res  = Raw − Full                                                             (6)
```

滾動：每月用前 39 個月訓練、後 9 個月驗證選 (λ, ρ)，再以完整 48 個月重估、預測下一個月；首次樣本外分解為 December 2012，首個具完整 48 個月窗口的測試月為 January 2016。測試期的 **Y 的 date FE 設為 0**（預測時不可觀測），X 的測試期 date FE 則可由當日橫截面算出。

**直覺**：Char 是「以這個社群的偏好，這組特徵應該產生多少關注／情緒」；Res 是「超乎該偏好的異常」。前者裝權重，後者裝衝擊。**複雜度**：原文給出的滾動分解樣本外觀察數為 9,991,914 筆；415 特徵規模的訓練成本與耗時未披露。

**Loss / 訓練細節**：λ 控制整體正則化強度、ρ 控制 L1/L2 比重；訓練需至少 50,000 個 stock-day、驗證需至少 10,000 個，以允許 2012 年 12 月就產出第一批樣本外分解。報酬側則用 daily Fama–MacBeth 橫截面回歸，Newey–West 標準誤（Table 6 為 5 期 lag；Figure 6 的 CAR 用 h−1 期 lag），所有自變數在每個交易日橫截面 winsorize 1%/99% 後標準化，係數單位為 percentage points（原文表格；正文另以 basis points 換算）。

## §2.5 · 帶數字走一遍（Worked Example）

> ⚠️ 以下全部為**假設／示意**的玩具數字，用來演示分解算術，**不是論文實證結果**。論文真實係數一律見 §5。

**Step 0（假設）**：某交易日橫截面只有 3 檔股票，兩個已標準化的特徵 z_profit ∈ {+1, 0, −1}、z_invest ∈ {−1, 0, +1}（A、B、C）。假設（示意）估出的映射係數為 β^Guba = (profit −0.20, invest +0.10)、β^Xueqiu = (profit +0.15, invest −0.05)。

**Step 1（算 Char 的特徵部分）**：

| 股票 | z_profit | z_invest | Xβ^Guba | Xβ^Xueqiu |
|---|---|---|---|---|
| A | +1 | −1 | −0.20×1 + 0.10×(−1) = −0.30 | 0.15×1 − 0.05×(−1) = +0.20 |
| B | 0 | 0 | 0.00 | 0.00 |
| C | −1 | +1 | −0.20×(−1) + 0.10×1 = +0.30 | 0.15×(−1) − 0.05×1 = −0.20 |

**Step 2（讀排序）**：Guba 的 Char 把 A 排在最後、Xueqiu 把 A 排在最前——同一組特徵、相反排序。這正是論文所稱「cross-platform divergence in characteristic contributions」（Figure 5）的玩具版；它的來源純粹是 β 的反號，而不是樣本或資料差異。

**Step 3（算 Res）**：假設（示意）股票 A 當日真實情緒 Raw_A = 0.10，且該股在該平台的 μ̂ + α̂_i = 0.05，則 Char_A = −0.30、Full_A = 0.05 + (−0.30) = −0.25，Res_A = 0.10 − (−0.25) = 0.35。Char 與 Res 一個為負一個為正，兩者對次日報酬各給一個獨立係數。

**Step 4（進回歸）**：每個交易日重複 Step 1–3，把 Char 與 Res 各自在當日橫截面標準化成 z 值（均值 0、標準差 1），再跑 Fama–MacBeth。若「z(Char^Xueqiu) 高的股票次日 AR 高」，係數為正；若 z(Char^Guba) 高的股票次日 AR 低，係數為負——這組「Char 反號、Res 同號」的組合，就是 Table 3 Column (4) 的結構。

**Step 5（判讀陷阱）**：Char 與 Res 的橫截面相關不是 0（兩者都是同一 Raw 的加減項），所以把兩者同時放入回歸時，係數是**條件**關聯，不是各自獨立的 alpha。論文明言平台上單獨回歸與聯合回歸會給出不同結論（Xueqiu 的 Char sentiment 單獨回歸為 -0.001、聯合回歸為 0.076）。

## §3 · 數據層

**社群原始資料**（DataGo 商業供應）：Guba 455.40 million 則貼文（11.31 million 活躍用戶、5,683 檔股票），Xueqiu 58.66 million 則（1.53 million 活躍用戶、5,682 檔股票）；原文摘要稱 more than 500 million posts。原始覆蓋期 Guba 為 January 2007 至 July 2025、Xueqiu 為 December 2010 至 July 2025，實證共同窗口收斂到 January 2012–October 2024。

**市場與財報**（DataYes）：日頻開盤價、會計資料、交易資料，用於 415 個特徵與報酬。特徵分類沿用 Hou et al. (2020) 六組（intangibles、investment、momentum、profitability、trading frictions、value），建構方式跟隨 Wang et al. (2026)。

**樣本建構與損耗**：初始合併 panel 11,360,566 個 firm-day；剔除金融業 285,763 筆（2.52%）、剔除當日或後兩個交易日內被列 ST 者 586,873 筆（剩餘樣本的 5.30%），合計減 7.68%，得 10,487,930 筆；再排除停牌日。滾動分解產出樣本外估計 9,991,914 筆、覆蓋 5,427 家公司，期間 December 3, 2012 至 October 8, 2024（相對進入滾動估計的樣本減少 4.73%）。

**時間對齊**：t 日 00:00–23:59:59 的貼文 → t+1 開盤至 t+2 開盤的 open-to-open 報酬，減 CSI 500 同期 open-to-open，稱為 abnormal return。市場類特徵用 t−1 收盤可得資訊，會計類依披露日而非會計期間。DataGo 於次日 02:00（UTC+8）交付前一日資料，因此情緒標註原則上早於 t+1 開盤。**這是全篇時序安全的核心假設**，若實際交付延遲則次日係數即失效。

**情緒標註**：DataGo 專有中文 Transformer（whole-word masking 適配），人工標註語料含超過 two million 社群樣本與 100,000 則新聞；供應商稱升級後 weighted F1 約 0.95（舊版 0.92，原文為「approximately 0.95」與「0.92」）。**兩平台共用同一標註模型**——這是重要的可比性優勢，同時也意味著「平台差異」不可能來自標註器差異，只可能來自語料與社群。

**描述統計**：firm-day 貼文數 Guba 均值 35.59（中位數 17）、Xueqiu 均值 9.05（中位數 2）；attention 均值 2.87 vs 1.23；sentiment 均值 −0.21 vs 0.26，標準差 0.36 vs 0.62。無貼文日 attention 記 0、sentiment 記 missing（主規格不補零，Appendix A.11 提供補零穩健性）。

**容量假設**：所讀文本未見周轉率、成本、借券可行性、漲跌停約束分析。

## §4 · 代碼層

| 項目 | 內容 |
|---|---|
| Repo | 所讀文本未見（無 GitHub／資料連結，僅列 DataGo 與 DataYes 的商業資料來源網址） |
| Checkpoint | 未披露；情緒分類器為 DataGo 專有模型，權重不公開 |
| License | TBD（文本未提） |
| 複現難度 | 高：核心依賴兩份商業資料授權（貼文＋情緒標籤、特徵與報價）；演算法本身（Elastic Net + 雙向 FE + 滾動窗口）易寫，資料不可得則無法複現 |
| 數據可得性 | 非公開。貼文與情緒來自 DataGo，行情／財報來自 DataYes（https://www.datayes.com/） |
| 可複現的替代路徑 | 用公開美股社群語料（Reddit／StockTwits）＋公開特徵庫重跑同一分解流程，屬**本頁推斷**，論文未做 |

## §5 · 評測 / Benchmark

> **欄位說明（必讀）**：本文屬 asset-pricing／解釋性研究，**原文沒有 SOTA 概念**。下表「前SOTA（基線）」一欄指原文的**基線規格**：即未加入 Elastic Net 特徵報酬預測作 horse race 控制的 Char 分量係數；「本方法」指加入該控制後的 Char 分量係數。Δ = 本方法 − 前SOTA，正值表示控制後係數往正向移動。**注意兩欄樣本不同**（Observation days 2,599 vs 2,133），Δ 為跨樣本算術差，非嚴格同規格對照。
>
> **係數單位**：下表 return coefficient 採原文表格原始數值，單位為 percentage points（1sd）；正文另有 basis points 換算。Table 3 的 raw sentiment 0.013 / 0.016 即正文所述 1.3 / 1.6 basis points。

| 數據集/市場 | Metric | 前SOTA（基線） | 本方法（加 EN 報酬預測） | Δ |
|---|---:|---:|---:|---:|
| A 股 · Guba · Char sentiment | 次日 AR 係數，1sd，percentage points（Table 3/5 原值） | -0.099 | -0.069 | +0.030 |
| A 股 · Xueqiu · Char sentiment | 次日 AR 係數，1sd，percentage points（Table 3/5 原值） | 0.076 | 0.053 | -0.023 |
| A 股 · Guba · Char attention | 次日 AR 係數，1sd，percentage points（Table 3/5 原值） | -0.018 | -0.006 | +0.012 |
| A 股 · Xueqiu · Char attention | 次日 AR 係數，1sd，percentage points（Table 3/5 原值） | 0.024 | 0.021 | -0.003 |

Raw sentiment 基線（原文表格原值）：

| 數據集/市場 | Metric | 數值 |
|---|---|---:|
| A 股 · Guba · Raw sentiment（Table 3 Column (1)，未控 EN 報酬預測） | 次日 AR 係數，1sd，percentage points | 0.013 |
| A 股 · Xueqiu · Raw sentiment（Table 3 Column (1)，未控 EN 報酬預測） | 次日 AR 係數，1sd，percentage points | 0.016 |
| A 股 · Guba · Raw sentiment（Table 5 Column (1)，已控 EN 報酬預測） | 次日 AR 係數，1sd，percentage points | 0.010 |
| A 股 · Xueqiu · Raw sentiment（Table 5 Column (1)，已控 EN 報酬預測） | 次日 AR 係數，1sd，percentage points | 0.015 |

**原文的預測力對比（非 SOTA 對比，故不列 Δ）**：

| 目標量 | 樣本內 R²（date FE + firm FE + 415 特徵） | 樣本外 R²（Elastic Net） | 樣本外 R² 區間（Linear/RF/GB/XGBoost） |
|---|---|---|---|
| Guba attention | 0.655 | 0.483 | 45.2%–49.1% |
| Xueqiu attention | 0.655 | 0.479 | 46.6%–49.7% |
| Guba sentiment | 0.146 | 0.077 | 7.7%–8.2% |
| Xueqiu sentiment | 0.105 | 0.015 | 1.4%–1.6% |

（上表樣本內 R² 以原文小數逐字照抄：0.655／0.655／0.146／0.105；樣本外以 0.483／0.479／0.077／0.015 逐字照抄。）

**解讀：哪部分是 capability、哪部分是水分。**

1. **真 capability 的部分**：Char sentiment 在控制「同一組 415 特徵」的報酬預測後仍為 -0.069 / 0.053 percentage points（1% 顯著）。這在邏輯上把最常見的質疑——「只是把已知特徵的報酬預測換個殼」——壓到很小，因為控制變數與分解變數**用的是同一信息集**；剩下的主要候選是「社群如何解讀或加權同一組特徵」。原文僅以 suggests / may reflect 表述，並未排除其他機制，因此這是本文最硬、但仍是假說的部分。
2. **不成立的部分**：Char attention 在同樣控制下塌到 -0.006（不顯著）與 0.021 percentage points（僅 10% 顯著）。這反而說明 attention 的 48.3% 高 R² 是「可解釋但無增量」的典型——高解釋力度完全可能是特徵報酬預測的重複，論文自己把這點寫成主要對比，態度是誠實的。
3. **可能是過擬合／規格驅動的部分**：Table 6 顯示 Char attention 的 Guba 係數在五種分解模型下橫跨 -7.0 到 -1.3 basis points，Xueqiu 橫跨 1.3 到 4.6，符號一致但量級與顯著性不穩；Char sentiment 較穩（Guba -10.2 到 -6.6、Xueqiu 2.0 到 7.6，全部 5% 以上顯著）。**同一篇論文裡，attention 側不穩、sentiment 側穩，不能互相代言。**
4. **前瞻偏差與成本**：時序對齊檢查通過（貼文 t 日、報酬 t+1 開盤起），但同日關聯與次日係數的差距很大：Guba Char sentiment 對同日 AR 的係數是 263.2 basis points，對次日係數為 -0.099 percentage points；Xueqiu 的同日關聯為 77.6 basis points 的負向，次日為 0.076 percentage points。Table 4 明示同日為 contemporaneous associations，§4.3.3 說明不確立因果方向；因此可交易的部分落在次日，而它小一個量級。所讀文本未見交易成本、換手、做空可行性檢驗；Table A.7 的 30 日多空 alpha（attention 差 0.992 percentage points、sentiment 差 0.921 percentage points，t 分別為 3.29 與 4.27）是**費前**數字。
5. **橫截面相關性提供的反證**：兩平台的 Char 分量平均日橫截面相關為 0.81（attention）與 0.85（sentiment），組內時間序列相關 0.81 與 0.86——擬合值幾乎一樣，報酬含義卻反號。這排除了「兩個模型抓到不同東西」的解釋，把矛頭指向權重差異，但屬相關性證據。

## §6 · 失效與隱含假設

### 6.1 論文自述限制（可定位至章節）

| 限制 | 位置 | 原文要點 |
|---|---|---|
| 因果方向不可辨 | §4.3.3 | 殘差分量與當期市場條件的檢定「do not establish the direction of causality」 |
| 結論條件於「有貼文」 | §4.1、Table 3 note | 平台內回歸限於當日至少一則貼文的 firm-day；「our results are conditional on the presence of posting activity」 |
| 無貼文日 sentiment 缺失 | §2.2、Table 1 Panel B note | 主規格不補零（補零版本見 Appendix A.11），因此樣本被無討論日系統性排除 |
| 測試期 Y 的 date FE 不可估 | §3.1、Table 2 note | 樣本外預測時將被解釋變數的測試期固定效應設為 0，靠 X 的同期橫截面補回 |
| 只排除了一種替代解釋 | §5.3.1 | 兩平台對過去報酬的反應方向一致，故「反向反應」解釋被削弱，但「magnitude、timing、functional form 的差異」仍開放 |
| 分組係數不可加總 | Figure 6 note | 六組特徵的條件係數「do not add up to the coefficient on the aggregate fitted measure」 |
| PCA 章節為全樣本樣本內描述 | §A.8 | 「This is a insample full-sample descriptive exercise」；PC1 只代表該組主導維度（Table A.4：R&D 調整獲利 70.7%、Asset CAPEX 投資 15.1%） |
| 平台比較未涵蓋所有社群 | §1、§2.1 | 僅 Guba（散戶為主）與 Xueqiu（含基金經理、分析師），兩者皆為中國 A 股；其他市場未測 |

### 6.2 本頁推斷的隱含假設（明標推斷）

1. **Regime 依賴（推斷）**：樣本橫跨 January 2012–October 2024，內含 2015 年與 2021 年前後的散戶參與高峰。Figure 1 顯示 Guba 每家公司年均活躍用戶由「fewer than 200」升至「approximately 3,000」後回落至「about 1,500」，社群組成明顯非平穩。所讀文本未見子期間分段估計，故「Char sentiment 反號」是否在每一段都成立，**圖表／附件待核**。不得外推為「所有市場、所有時期皆反號」。
2. **容量與成本（推斷）**：Fama–MacBeth 係數為個股層、每日橫截面、1 標準差口徑，未含成本；Table A.7 的 30 日多空為等權、top/bottom 20%、持有 30 日、相鄰期間重疊（因此用 30 期 lag 的 Newey–West）。實際可實施性、沖銷成本、借券費、漲跌停限制 未披露。
3. **標註器版本漂移（推斷）**：情緒由 DataGo 專有模型產生，供應商自述 F1 由 0.92 升至約 0.95。若版本在樣本期內變更，sentiment 水準會出現非經濟性的結構斷點；文本未交代版本上線時間表。這對「Char 分量的權重」影響可能不大（權重是相對的），但對 Res 分量與情緒水準比較影響直接。
4. **選擇性而非生存者偏差（推斷）**：樣本要求公司至少在一平台有一則貼文、且 415 特徵齊全，並剔除金融業與 ST 之後所有期間。這是明確的樣本條件，**不是**用「存活到期末」篩選，因此不構成典型 survivorship bias；但它構成「有討論度」的選擇性，會壓縮低關注股票的橫截面變異。
5. **特徵集固定性（推斷）**：415 特徵來自 Wang et al. (2026) 一套既定建構，若換特徵庫，Char 分量的內容會改變，反號結論是否保留 未驗證。
6. **同日重疊的解釋風險（推斷）**：Table 4 的日內窗口與貼文窗口重疊，作者已明示為同時性關聯。任何把 Table 4 數字當 alpha 的解讀都是誤用。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Cookson, Lu, Mullins & Niessner (2024), *The social signal* | 他們量化平台間 attention 共性與 sentiment 平台特異性；本文進一步估「特徵 → 信號」的權重並比較 | 否（期刊） | 本文主要對話對象 |
| Engelberg, Hwang, Lu & Mullins (2026) | 他們把社群討論接到異象空頭邊；本文把討論接到特徵權重 | 否（SSRN） | 互補 |
| Didisheim, Kelly, Pourmohammadi & Tian (2026) | 他們隔離「特徵無法解釋」的新聞成分；本文保留「特徵可解釋」成分當研究對象 | 否（NBER WP） | 方法論鏡像 |
| Da, Hua, Hung & Peng (2025) | 他們比較散戶 vs 機構 attention 的報酬含義；本文用平台社群而非持有人類型切分 | 否（Management Science） | 概念近親 |
| Gu, Kelly & Xiu (2020) / Freyberger et al. (2020) | 那些用 ML 預測報酬；本文用 ML 預測「社群行為」再檢驗其報酬內容 | 部分（特徵庫公開） | 工具同源、目標不同 |

**🎤 Interview Tip**

- **正確答**：「這篇的識別策略是把 text signal 當應變數，用同一組特徵做兩次擬合——一次擬合情緒、一次擬合報酬——然後看情緒的擬合值在控制報酬預測後還剩多少係數。結果是 attention 側塌掉（-0.6 bp 不顯著）、sentiment 側活下來（-6.9 與 5.3 bp，1% 顯著）且兩平台反號。所以貢獻是『社群加權方式的差異』，不是『情緒能預測報酬』。」
- **正確答（加分）**：「但要注意同日係數——Guba Char sentiment 對同日 AR 是 263.2 bp，次日只有 -9.9 bp，這條信號的次日可交易部分很小。Table 4 明示同日只是 simultaneity，不能拿來當 alpha；而且文本未見成本。所以這是解釋性成果，不是策略成果。」
- **錯答**：「sentiment 比 attention 好預測」——正好相反，樣本外 R² 是 0.077／0.015 對 0.483／0.479。
- **錯答**：「Xueqiu 情緒正向，所以 Xueqiu 用戶看多，應做多」——Char 分量在 Xueqiu 為正、Guba 為負是**條件於另一平台的聯合回歸**，且 Xueqiu 的 Char sentiment 在單獨回歸時為 -0.001 且不顯著；把它當方向性信號是直接把條件係數讀成無條件 alpha。

### 7.1 可證偽預測（帶檢驗條件）

1. **樣本外延伸**：原始社群資料覆蓋至 July 2025，若把樣本延到 2025 年重跑同一 415 特徵與同一滾動流程，Char sentiment 的跨平台反號（Guba 負／Xueqiu 正）應保留；若消失，則 2012–2024 的結論屬特定投資者結構而非普遍機制。**檢驗日期 TBD，尚待驗證。**
2. **標註器換版**：若 DataGo 更新情緒模型，Char 分量權重應大致不變（因權重來自相對排序），而 Res 分量的水準與係數會移動；若 Char 係數同步大幅衰減，說明結論依賴特定標註器。**未驗證。**
3. **成本壓力測試**：對 Table A.7 的 30 日多空（0.992 與 0.921 percentage points）施加雙邊交易成本與換手約束，若 alpha 歸零，則本文只能停在解釋層。**原文未給成本，屬本頁推斷的檢驗。**
4. **跨市場外推**：換成美股社群語料（Reddit／StockTwits）重跑，若 Char sentiment 不再反號，則「兩社群加權不同 → 報酬含義不同」仍是通則，但「哪個方向」屬中國 A 股特性。**未驗證。**

## §8 · For the Reader

- **因子研究員**：把這篇當模板，不要當 alpha 來源。可搬走的三步是：①用既有因子庫對 alt-signal 做滾動樣本外正交化，②把擬合值與殘差分開進回歸，③用「同一因子庫造的報酬預測」做 horse race。這三步可以直接套在你的 NLP 因子、供應鏈數據、衛星數據上，而且 horse race 這一步是多數內部研究缺的。
- **高頻執行／做市**：可以忽略次日那一段（-0.099 pp 級別），但要看同日那一段（263.2 bp 級別）——那反映的是「情緒貼文與當日價格同向」的微觀結構關係，對 event-driven 的日內進出場時點有參考價值；但 Table 4 僅為同時性關聯、未確立因果，且本文未做日內頻率分析，屬外推。
- **組合配置**：注意兩件事。第一，Char 分量的跨平台相關是 0.81／0.85 卻報酬反號，代表這是**多空相對**信號而非方向性信號，單邊使用會把風險暴露誤當 alpha。第二，Table A.7 顯示 attention 差組合有正 RMW 與 MOM 曝險、sentiment 差組合有負 HML 與 MOM 曝險——在既有因子模型下的 alpha 是費前值，配置前必須先做因子中性化與成本模擬。
- **LLM-agent／NLP 研究者**：本文最大的方法論提醒是「情緒分類器的跨平台一致性」被作者當成設計前提（同一 DataGo 模型跑兩平台）。你若用不同 LLM 分別處理兩個語料，平台差異會與模型差異混淆，整個識別策略失效。要做同類研究，必須固定分類器。
- **研究學生**：這是一篇很好的「如何把描述性事實寫成識別策略」的範本——先展示 asymmetry（0.483 vs 0.077），再排除線性誤設（attention：Guba 45.2%–49.1%、Xueqiu 46.6%–49.7%；sentiment：Guba 7.7%–8.2%、Xueqiu 1.4%–1.6%），再做增量檢定（horse race），最後做機制拆解（六組特徵 + 66 組 PC1）。每一步都對應一個可反駁的替代解釋。
- **RL／策略工程**：本文沒有策略層，不要從裡面找 reward 設計。可借用的只有一點：把「可解釋分量」與「殘差分量」當成兩個獨立的狀態特徵餵進模型，因為它們在本文中承擔完全不同的報酬含義（Char 反號、Res 同號），混在一起會互相抵消。

## References

- Hu, M., Liu, Y., Yang, Z., & Zhu, W. (2026). *Structural Attention and Sentiment.* arXiv:2612.09376v1 [q-fin.ST]. https://arxiv.org/abs/2612.09376v1
- 主要 lineage（本文引用）：Cookson, Lu, Mullins & Niessner (2024), *The social signal*, JFE 158, 103870；Engelberg, Hwang, Lu & Mullins (2026), *Giving users what they want: social media and anomalies*；Didisheim, Kelly, Pourmohammadi & Tian (2026), *The inefficient pricing of news*, NBER WP；Da, Hua, Hung & Peng (2025), *Market returns and a tale of two types of attention*, Management Science 71(12)；Antweiler & Frank (2004)；Chen, De, Hu & Hwang (2014)；Cookson & Niessner (2020)。
- 方法工具：Hou, Xue & Zhang (2020), *Replicating anomalies*（六組特徵分類）；Wang, Gao, Harvey, Liu & Tao (2026)（415 特徵建構）；Gu, Kelly & Xiu (2020)；Elastic Net（原文僅稱 Elastic Net，未引具體出處，**所讀文本未見明確引註**）。
- 資料來源：DataGo（貼文與情緒標註，商業授權）、DataYes（https://www.datayes.com/，行情與財報）。