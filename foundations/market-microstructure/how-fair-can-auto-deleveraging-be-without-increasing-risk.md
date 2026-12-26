<!-- ontology-5axis data=量价表格 horizon=高频日内 paradigm=监督回归 alpha=组合执行优化 autonomy=人机协同可解释 -->

# How Fair Can Auto-Deleve 解構（How Fair Can Auto-Delevering Be）

> **來源發布**：2026-12-24 · （無 venue） · arXiv [2612.40535](https://arxiv.org/abs/2612.40535)（CC BY 4.0）
> **arXiv 原文**：[How Fair Can Auto-Deleveraging Be Without Increasing Risk?](https://arxiv.org/abs/2612.40535v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核（Figure 1–4、Table 1–4 的數值以正文逐字文本為準）_
> **核心定位**：在「風險上限」給定的前提下，把交易所 ADL 的公平性寫成一條可解的凸規劃，並證明 Schlegel–Mamageishvili 的公理式 θ-family 只是同一數學結構的特例；補上的 prior gap 是「min-CVaR 解不唯一時該挑哪一個」。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `高频日内` | `监督回归` | `组合执行优化` | `人机协同可解释` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** ① 問題是 ADL 該減多少、減誰、多公平；Campbell et al. 已證 water-filling 在每個未來價格下最小化未覆蓋損失，且 min-risk 解不唯一，但沒說該挑哪一個。② 作者把「風險上限下的公平」直接寫成一條嚴格凸規劃：以 CVaR 為約束、最小化減倉比例的倉位加權變異數，並反推每個有限 θ 規則都是「每帳戶一個、且不依賴未來價格路徑的固定凸懲罰」之可分規劃。③ 核心 trick 是在單資產、孤立保證金下 CVaR 可按帳戶分離（Lemma 1），風險約束因此化為 Σφ_i(r_i) ≤ R̄，並用 κ∈[0,1] 把風險預算內插在 R^min 與 R^prop 之間。④ 實證：Hyperliquid 2025-10-10 事件 18 個市場、39,482 筆空倉，θ=-1 規則 Gini 0.38，鎖住每個市場的相同風險後可壓到 0.02（realized path；摘要以 0.38/0.02 呈現，Table 1 為 0.380/0.024）。

**X-Ray.** 五軸裡「量价表格＋高頻日內」是硬落點：輸入是帳戶快照＋分鐘標記價，事件時間戳落在 21:16:04 至 21:17:06 UTC 之間；「監督回歸」與「人機協作可解釋」則是最弱的兩格——本文沒有訓練任何模型，輸出是一條凸規劃的唯一解，κ 由交易所政策選定，屬於 mechanism design 而非統計學習。它解的舊坑有兩個：(a) Campbell et al. 的 min-CVaR 解是一個連續體，缺少選擇準則；(b) θ-family 由公理反推而來，看不出它在優化什麼，也無法在批次層級直接吃一個風險預算。本文把兩者接上：任一個有限 θ 都在最小化可分凸懲罰，其共同乘數是 λ（轉換後保留比例）；風險約束（式 15）的 Lagrange 乘數 η 才由整批帳戶共同決定、θ 則是先驗釘死的。它打不開的 envelope 很清楚：單資產孤立保證金、損失對價格單調（否則 Lemma 1 的 CVaR 可分性斷掉）；split-proofness 只由 Corollary 1 在 R^min=0 時保證，即使 κ=0，ZEC 的正最小風險仍使 23 筆分割獲利；merge 增益在 κ=0（7.2 percent）與 κ=0.25（3.8 percent）、water-filling（31.4 percent）皆存在，帳戶結構漏洞與 κ 是否為零無關。headline 的 realized path 用的是事後 24 小時最高價，作者自己在 §4.3 也承認只有「前一個月」的分布在批次當時可建構。對量化讀者的意義是方法論轉移：同一套「固定風險、壓低分配離散度」的寫法，可拿來稽核任何強制平倉／清算／減倉機制，而不必先接受某一組公理。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| # | 前作狀態 | 本文改動 | 代價 |
|---|---|---|---|
| 1 | Campbell et al. (2026)：water-filling 逐價格最小化總未覆蓋損失，但 min-CVaR 解為連續體 | 在風險最小解集內選「減倉比例變異數最小」者（κ=0） | 只保證 variance 不增，Gini 不保證（§5.1 有 4 例上升） |
| 2 | Schlegel–Mamageishvili (2026)：以 equal treatment / continuity / consistency / path independence 公理化出 θ-family，θ 需靠歷史批次校準 | Proposition 1：每個有限 θ 都是可分凸規劃的唯一解，懲罰只依初始倉位與 equity | 反過來說，θ 的彈性被寫死成「不依賴減倉後價格路徑」的懲罰形狀 |
| 3 | 兩者皆未把風險當「可調旋鈕」 | 以 R_κ = R^min + κ(R^prop − R^min) 內插風險預算，κ=0 取最小變異、κ=1 回等比例 | 中間 κ 失去 consistency（§6.1）與 split-proof（Corollary 1 僅在 R^min=0 成立） |

### 1.2 ⚡ Eureka 一句話

**把「選一個規則」換成「先釘住 CVaR 上限、再直接最小化減倉比例的倉位加權變異數」**——直覺是：兩個保證金都足以撐過某個反彈價格的帳戶，把槓桿高的那個多砍一點對交易所毫無保護作用，那部分減倉可以在兩者之間重新分配而不改變損失；CVaR 的可分性讓這個「重新分配」變成一個有唯一解的凸規劃。

### 1.3 信息流

```
帳戶快照(block 758,750,000) + trades/ledger
        │  §4.1 重建 q_i, e_i（equity 依 marked notional 比例分配，式21）
        ▼
 目標 Ê（= Hyperliquid 實際減倉後的殘留總倉）
        │
價格情境 p_s（realized path 為事後 24h 單一最高價；前月/後週重抽與 7 檔固定反彈分別求解）
        │  β=0.95；重抽情境為 300 路等機率路徑 → 只有 15 個最大峰值入尾；7 檔固定反彈為 S=1 單價情境（Proposition 2）
        ▼
 w_s ──► φ_i(r_i)=Σ_s w_s [(p_s−p_τ)r_i − e_i]_+  ──► ρ(r)=Σ_i φ_i(r_i)   (Lemma 1)
                                                        │
 D(r)=Σ r_i²/q_i − Ê²/Q  ──────────►  min D(r)  s.t. ρ(r) ≤ R_κ,  r∈F(q,Ê)
                                                        │  CVXPY + Clarabel
                                                        ▼
                                              r^κ  ──► h_i, Gini / MAD / parity gaps
```

## §2 · 數學層

📌 **Napkin Formula**（式 9 / 式 15）

```
min_{r∈F(q,Ê)}  Σ_i q_i h_i²   (等價於 min Σ_i r_i²/q_i − Ê²/Q)
s.t.  Σ_i φ_i(r_i) ≤ R_κ = R^min + κ(R^prop − R^min),   κ∈[0,1]
      φ_i(r_i) = Σ_s w_s [(p_s − p_τ) r_i − e_i]_+ ,  r_i∈[0,q_i], Σ r_i = Ê
```

複雜度與數值：目標嚴格凸、可行集閉且有界 → 唯一解；300 路等機率情境下只有 15 個最大峰值進入 CVaR；單一反彈價格（S=1）時退化為兩個獨立二分（式 18 決定 h_lo、式 19 決定 h_hi）；有限 θ 規則用 200 次二分求 λ。

直覺：風險項只吃「超過 equity 覆蓋的那段倉位」，變異數項只吃殘留倉位的平方除倉位；兩者都凸且按帳戶可加，所以一階條件就是「所有帳戶的共同乘數相同」，這正是 Young (1987) 可分懲罰結構的同一個 λ。

**loss / 訓練細節**：無。本文不訓練參數、不定義 loss，超參是政策性的（β、評估期 Δ、情境分布、κ）。所謂「監督回歸」軸在此只是資料形態標籤，實作是確定性凸規劃；θ-family 的懲罰 Ψ_θ 由式 13 解析給出，非擬合而來。

## §2.5 · 帶數字走一遍（Worked Example）

> 以下每一步的數字全部逐字取自原文 §1.1／§2.3 之外，而是 §5.2 與 Figure 2 的 **HYPE 個案**；**本頁不新增任何計算值**，僅示範操作順序。這不是本頁自造的玩具數字。

1. **給定輸入**：Hyperliquid 把 HYPE 的總空倉減了 **20.59 percent**；樣本內 **8,144** 筆倉位；realized 24 小時峰值為 **1.1351 p_τ**（現貨式說法是 **13.51 percent** 的上漲）。
2. **算無損上限**：每單位資產損失 p−p_τ，故單帳戶可無損保留 b_i = e_i/(p−p_τ)，對應殘留槓桿上限 = 1/σ = **7.40**。
3. **零風險＋共同減倉（式 17）**：共同減倉比例 h_lo = **20.53 percent**；初始槓桿超過 **9.32** 的帳戶在共同減倉後殘留槓桿仍高於 7.40，需再壓回 7.40（原文即為 7.4029/(1−0.2053)≈9.32）。
4. **water-filling 的對照行為**：把槓桿上限壓到 **1.315**，結果 **7,154** 筆完全不動，其餘 **990** 筆承受全部減倉。
5. **兩個帳戶（初始槓桿 1 與 9）三規則對照**：water-filling 保留 全部 / **14.6 percent**；θ=-1 保留 **85.3** 與 **26.5 percent**；κ=0 兩者都保留 **79.5 percent**。
6. **讀法**：三條規則在 realized peak 下未覆蓋損失都是零——差別純粹是「誰承擔」。這就是 §5 那句話的機制來源：風險相同時仍有大量可重分配的減倉。

## §3 · 數據層

- **來源**：ConejoCapital 的 HyperReplay 與 HyperMultiAssetedADL 倉庫（§4.1）；帳戶快照在 block **758,750,000**（20:04:54 UTC），trades 與 ledger movements 涵蓋 20:00 至 22:00 UTC，另含 10 月 10 日的 Hyperliquid 一分鐘標記價與 **34,983** 筆 deleveraging fills。
- **樣本**：取 notional 最大的 **18** 個市場（MNT 因缺一分鐘價格歷史被 IP 取代）；批次落在 **21:16:04** 至 **21:17:06** UTC 之間；共重建 **39,482** 筆空倉、名目 **\$5.233 billion**，Hyperliquid 實際平掉 **\$543.9 million**、即總量的 **10.39 percent**（摘要以 **544 million** 呈現）。全事件為 **67** 個市場、略多於一分鐘（a little over a minute），此前一小時標記價跌 **5 to 28 percent**。
- **排除規則**（§4.1）：不在快照中的帳戶、equity 非正、以及槓桿超過該市場快照中所見最高槓桿設定兩倍的倉位。equity 依 marked notional 比例分配（式 21），使同一帳戶所有倉位槓桿相同。
- **情境**（§4.3 / A.1）：評估期 Δ 為 24 小時、β=**0.95**、**300** 路等機率路徑；重抽法把 Binance 永續一分鐘 log 報酬切成 240 個報酬的四小時塊、每路抽 6 塊。峰值/批次價比：前月重抽平均 **1.026**、95 百分位 **1.073**；後週重抽為 **1.054** 與 **1.172**。另加 **2, 5, 10, 15, 20, 30, 50 percent** 七檔固定反彈。
- **容量／樣本外假設**：Assumption 2 明言忽略期間交易、清算與資金費；Assumption 1 名目上說批次間獨立處理。**僅前月情境可在批次時刻建構**（作者自述），後週情境與 realized 24h peak 屬事後資訊——這是本頁認為最關鍵的資料邊界。

## §4 · 代碼層

| Repo | Checkpoint | License | 複現難度 | 數據可得性 |
|---|---|---|---|---|
| 本文自帶釋出：所讀文本未見（未驗證／待核） | 不適用（無學習模型；κ、β、Δ 為政策超參） | 論文 CC BY 4.0 | 中：需 CVXPY + Clarabel、有限 θ 規則 200 次二分、二分求解式 18/19 | 高但受限：HyperReplay 為 HyperReplay Custom License v1.0（非商業＋署名），HyperMultiAssetedADL 另行授權 |
| Schlegel–Mamageishvili / Campbell et al. 之 code | TBD | TBD（所讀文本未見） | TBD | 本文以兩篇的 model、分散度指標與 replay 設計為基礎 |

重現細節已足夠具體：seed zero、五個 bootstrap seed、每市場 20 個一致性子集、Hyperliquid 與 θ 規則用 300 次重抽、受約束規則前 100 次（A.3）。缺項寫「所讀文本未見，圖表／附件待核」。

## §5 · 評測 / Benchmark

> **欄名約定**：本表「前SOTA」欄放的是**基線本身的逐字數值**，此處基線為公理式 θ=-1 規則、water-filling 與 Hyperliquid 實際部署，**皆非 leaderboard SOTA**；「本方法」為與前欄基線同風險的匹配配置（matched allocation；water-filling 列即為 κ=0 的最小變異解）。Δ = 本方法 − 基線；Gini 與 MAD 為誤差型指標（越低越分散友善），故負值為改善方向，僅在 Δ 欄計算。原文 Table 1 未提供與 Hyperliquid 同風險的匹配行，故 Hyperliquid 列不填本方法欄、不計算 Δ。全部為 18 個市場、β=0.95、24 小時、以初始 notional 加權的加總值（Table 1 逐字）。

| 數據集 / 市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---|---|---|
| 18 markets｜realized path｜基線 = θ=-1 公理規則 | Gini | 0.380 | 0.024 | −0.356 |
| 18 markets｜前月重抽｜基線 = θ=-1 | Gini | 0.380 | 0.030 | −0.350 |
| 18 markets｜後週重抽｜基線 = θ=-1 | Gini | 0.380 | 0.164 | −0.216 |
| 18 markets｜realized path｜基線 = θ=-1 | MAD (pp) | 4.00 | 0.15 | −3.85 |
| 18 markets｜前月重抽｜基線 = θ=-1 | MAD (pp) | 4.00 | 0.20 | −3.80 |
| 18 markets｜後週重抽｜基線 = θ=-1 | MAD (pp) | 4.00 | 2.33 | −1.67 |
| 18 markets｜realized path｜基線 = water-filling（min risk） | Gini | 0.731 | 0.026 | −0.705 |
| 18 markets｜前月重抽｜基線 = water-filling | Gini | 0.731 | 0.056 | −0.675 |
| 18 markets｜後週重抽｜基線 = water-filling | Gini | 0.731 | 0.232 | −0.499 |
| 18 markets｜realized path｜基線 = θ=-0.3 公理規則 | Gini | 0.124 | 0.017 | −0.107 |
| 18 markets｜realized path｜Hyperliquid 實際減倉（無同風險 matched 行，原文僅有該列基線值） | Gini | 0.833 | 未披露 |  |

**解讀**：① **真 capability 部分**——每個市場「先用基線算出它自己的 CVaR，再拿這個數當上限」，所以風險不是跨市場挪移來的（§5.1）：θ=-1 在 realized path 下的損失只比最小風險多約 **\$38,000**，而 Gini 由 0.380 降到 0.024、MAD 由 4.00 降到 0.15 個百分點，兩個情境的降幅都 **exceeds 90 percent**（原文語）。結構原因是只有 **1.59 percent** 的倉位（佔初始 notional **0.70 percent**）在 realized 24h 峰值下是 exposed，其餘倉位的減倉是可自由重分配的。② **最小風險端的獨立證據**——water-filling 在三種價格分布下 Gini 都是 0.731，問題本身不是「風險換公平」，而是「min-risk 解集太大」。③ **哪些可能是操控**——realized path 用了事後 24 小時峰值；風險上限與評估用同一組 300 路徑（作者 §8 自承）；後週重抽情境更極端，Gini 從 0.164 一路放大到 0.232（κ=0）／0.232 一列對應 min-risk，顯示公平紅利會隨反彈幅度收縮。④ **不能寫成必然因果**：54 個「市場×情境」組合中仍有 4 個 Gini 上升（前月的 ASTER 由 0.165 到 0.201；後週的 DOGE 由 0.714 到 0.903、XRP 由 0.562 到 0.700、HYPE 由 0.170 到 0.179），且這 4 例的變異數都下降——**目標函數與 Gini 不同調**，吻合原文警語「minimizing the variance of cuts need not minimize the Gini coefficient」。⑤ **7 檔固定反彈**：matched allocation 在全部 **126**（18×7）組合 Gini 更低；在最極端的 50 percent 反彈下（超過 50 percent 初始 notional 的倉位會 underwater），Gini 由 0.38 降到 0.21，而同風險。

## §6 · 失效與隱含假設

### 6.1 作者自述限制（僅列可讀文本可定位者）

- **§8「Estimation of risk」**：選配置與量測風險用同一組情境；β=0.95 時 300 路中只有 15 路進入約束；只有前月分布可在批次時刻估計；單一反彈可免去分布估計，但交易所仍須選反彈幅度。
- **§8「Margin and portfolio effects」**：equity 依 marked notional 比例分配，孤立倉位分到的額度可能與實際抵押不同；跨保證金下盈虧可互抵，而本文忽略此互抵；若尾部情境隨配置改變，**Lemma 1 可能失效**。
- **§8「Subsequent intervention」**：假設批次後倉位不變，忽略補繳、減倉、交易所提前清算。
- **§8「Evidence from one event」**：每市場只回放一個批次；18 個市場同屬一次下跌、同一交易所；快照比首批次早約 **71 minutes**，觀察不到其後 margin mode 或孤立抵押的變化；§7 的差距是描述性的。
- **§4.2**：與 Schlegel–Mamageishvili 的復現落差無法歸因（本文 39,482 筆／\$5.233 billion／10.39 percent，對方 39,915 筆／\$5.219 billion／10.24 percent；八種配置 Gini 最大絕對差 0.008）。
- **§6.2／§6.3**：κ=0 時 realized path 只有 ZEC 出現正的最小風險，全部 **23** 筆獲利分割都發生在 ZEC；κ=0.5 時 **171 of 341** 次分割獲利（最大增益 16.1 percent 出現在 κ=0.05）；最小風險下「兩步達成目標」仍可讓個別帳戶減倉差達 **34 percentage points**，中段 κ 下可達 **46 percentage points**。
- **§7.2**：「These comparisons do not identify Hyperliquid's ranking rule or the causal effect of margin mode.」槓桿/獲利四種替代分組的絕對 gap 為 **26, 27, 25, 30 points**；θ=-1 的保證金 gap 隨分箱數（5/10/50）由 **7.1** 降至 **1.9**、**0.4**，而 Hyperliquid 的 gap 在 **38.9** 至 **41.7** 之間。
- **§3.4／§6.1**：中間 κ 不具 consistency（重整 min risk 與 proportional risk 後風險上限會變）。

### 6.2 本頁推斷的隱含假設（明標推斷，非作者原話）

1. **尾部情境外生**（推斷）：整套解法把 w_s 當成與 r 無關。只要跨保證金或組合層級使尾部分布依賴配置，§8 自承的 Lemma 1 失效就會把問題打回非可分，「一次凸規劃」的賣點消失。**適用條件**：單資產、孤立保證金、損失對價格單調。
2. **同源校準＝效率上界**（推斷，尚待驗證假說）：R̄ 與評估共用 300 路徑、且只有 15 路 binding；若 R̄ 由獨立樣本或保守倍數決定，matched 比較的 Gini 落差會縮小多少，本文未測。
3. **Look-ahead 屬性**（推斷）：0.02 的 headline 用的是事後 24h 峰值，不可視為可部署政策績效；可部署的對照應是前月重抽那一列（0.030）與其五個 seed 的區間（原文報告 0.03 至 0.06）。
4. **可被套利耗散**（推斷，尚待驗證假說）：split-proofness 只在 R^min=0 且 κ=0 時由 Corollary 1 保證；ZEC 正最小風險下 κ=0 已有 23 筆獲利分割。Table 3 顯示「一個 exposed 配一個 unexposed」的合併在 κ=0 平均增益 **7.2 percent**、κ=0.25 為 **3.8 percent**、water-filling 為 **31.4 percent**，故帳戶結構型套利不是 κ>0 才出現。規則一旦公開且被反覆使用，觀測到的分散度可能被參與者行為反噬——本文只做單次實驗，作者 §8 亦明言不能推論多輪。
5. **成本/容量未計**：交易成本、資金費、清算滑價被 Assumption 2 明文忽略；本頁不對其量級做任何估計（所讀文本未披露）。
6. **不是 survivorship bias**：排除快照缺席與非正 equity 倉位是作者的方法定義（§4.1），不應讀成生存者偏差；但 Table 4 的區間只衡量抽樣波動，且「在各市場內重抽會打斷同一帳戶跨市場的連結」（作者 §8 自述），因此不能推論事件再現頻率。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Campbell et al. (2026) water-filling | 逐價格最小化未覆蓋損失；不處置 min-CVaR 解集的選擇 | 代碼所讀文本未見 | arXiv 2603.15963 |
| Schlegel–Mamageishvili (2026) θ-family | 公理化參數族；θ 由歷史批次校準；所有 θ≤0 皆 split-proof | 代碼所讀文本未見 | arXiv 2611.26623 |
| Hyperliquid 實際部署 | 條件 parity gap 最大（保證金模式 38.9、規模 33.7 百分點） | 資料可由 HyperReplay 重建 | 2025-10-10 事件 |
| Chitra (2025) capped pro-rata | 論證 solvency／revenue／fairness 三角不可能，以 cap 限制 haircut | 未披露 | arXiv 2512.01112（Version 3, revised 16 February 2026） |
| Chitra et al. (2026) | 每輪覆蓋多少缺口、減誰的獲利 → online learning | 未披露 | arXiv 2602.15182 |

🎤 **Interview Tip**
- **正確答**：這篇的貢獻不是「新規則」，而是換了建模文化——先釘風險再直接解分配問題，並用 Proposition 1 把 θ-family 翻譯成「固定每帳戶凸懲罰」的可分規劃；關鍵引理是 CVaR 在單資產孤立保證金下可按帳戶分離（依賴損失對價格單調），因此「同風險下 Gini 落差」是純重分配，不是風險套利。也要說出代價：κ=0 才有 consistency（Proposition 3），且只有 R^min=0 才有 split-proofness（Corollary 1）。
- **錯答**：①「把 water-filling 換成等比例減倉就最公平」——等比例是 κ=1，風險為 R^prop，不是同風險比較。②「公平必然犧牲風險」——本文的 matched 設計正是在同 CVaR 下壓低 Gini，差異來自 min-risk 解集過大。③把 Table 1 的 0.833／0.380 說成 SOTA 對比（它們是實際部署與公理基線）。

### 7.1 可證偽預測（帶日期）

1. **至 2027-06-30**：若任何交易所以 κ>0 部署此規則，公開回放應可觀察到「倉位 70／equity 30」分割對高槓桿 exposed 帳戶產生正增益（本文已在 κ=0.5 觀測到 171/341 次獲利）。若屆時無任何正增益報告，則說明實務保證金結構使分割不可行——本頁此預測即被否證。
2. **至 2027-12-31**：預期出現後續工作把 Lemma 1 的可分 CVaR 推廣到跨保證金組合；若未出現，代表本文方法被鎖在 isolated margin 的單資產模型內，跨保證金擴展仍是未解問題（依 §8 作者自承）。
3. **本頁自身標示為尚待驗證**：matched 比較的 Gini 落差在「R̄ 由獨立樣本決定」下會收縮——此假說本文未測，圖表／附件待核。

## §8 · For the Reader

- **因子／機制研究員**：把「風險上限→分配」的對偶寫法抄走。真正可複用的是 Proposition 1 的反推路徑（Young 的可分懲罰 ∫₀^r f⁻¹(q,t)dt）——任何「先有一族規則、想找它的目標函數」的問題都能照做。
- **高頻／執行（交易所機制）**：關注 §6 的三組數字：一致性平均變動在 realized path 最大 0.28 個百分點、但個別帳戶可差 46 percentage points；兩步達成目標可差 34 percentage points。對實務的含義是**批次切分本身就是一種公平漏洞**，跟選哪條規則同樣重要。
- **組合配置／做市**：Table 3 是最直接的套利線索——一個 exposed 配一個 unexposed 的合併，在 κ=0 平均增益 7.2 percent、κ=0.25 為 3.8 percent、water-filling 達 31.4 percent。若你的策略會被 ADL 波及，mantissa 不在規則而在**帳戶結構**。
- **LLM-agent／研究學生**：§7 的 conditional demographic parity（以 leverage 當 risk score、分五等分箱、取組內 max−min 的 notional 加權平均）是可直接搬到任何「有風險分數＋有群體標籤」的稽核任務上的度量；注意作者 §7.2 的警告——這是描述性比較，不做因果識別。學生若要入門，讀 Young (1987) + Kaminski (2006) → Proposition 1 → Lemma 1 這條線最短。
- **RL 策略**：這裡沒有學習，但 κ 是一個「風險預算旋鈕」的乾淨案例：可當作 constraint-conditioned policy 的離散對照組，用來檢驗 constrained RL 的公平性指標是否只是在買風險。

## References

- **原論文**：Pranay Anchuri (Offchain Labs), *How Fair Can Auto-Deleveraging Be Without Increasing Risk?*, arXiv:2612.40535v1 [cs.GT], 24 Dec 2026（CC BY 4.0）。<https://arxiv.org/abs/2612.40535v1>
- **直接 lineage**：Campbell, Hey, Moallemi, Nutz, *Risk-based auto-deleveraging*, arXiv:2603.15963；Schlegel & Mamageishvili, *Path-independent deleveraging rules*, arXiv:2611.26623；Chitra, *Autodeleveraging: Impossibilities and optimization*, arXiv:2512.01112（Version 3, revised 16 February 2026）；Chitra, Thogiti, Trujillo Ramirez, Xu, *Autodeleveraging as online learning*, arXiv:2602.15182。
- **方法基礎**：Rockafellar & Uryasev (2000, 2002)（CVaR 與離散分布版本）；Young (1987)（consistency 與可分懲罰）；Kaminski (2006)（多型別索賠的參數化配給）；O'Neill (1982)、Aumann & Maschler (1985)、Thomson (2003)（claims and rationing）；Kleinberg et al. (2017)、Chouldechova (2017)（條件 parity 稽核）；Bertsimas et al. (2011)（price of fairness）；Breiman (2001)（兩種建模文化）。
- **數據與工具**：ConejoCapital, *HyperReplay*（HyperReplay Custom License v1.0，非商業＋署名）<https://github.com/ConejoCapital/HyperReplay>；ConejoCapital, *HyperMultiAssetedADL* <https://github.com/ConejoCapital/HyperMultiAssetedADL>；求解器 CVXPY + Clarabel。
- **待核**：Figure 1–4、Table 1–4 之圖像與完整附件未在本次輸入中提取；§5 數值取自正文可讀文本的 Table 1/Table 4 線性化內容。