<!-- ontology-5axis data=量价表格 horizon=跨周期 paradigm=生成式大模型 alpha=风险择时 autonomy=全自动黑盒 -->

# RCRT (Resolution-Calibrated Recall Test) 解構（RCRT (Resolution-Calibrated Recall Test)）

> **來源發布**：2026-12-17 · （無 venue） · arXiv [2612.27852](https://arxiv.org/abs/2612.27852)
> **arXiv 原文**：[Beyond Numerical Accuracy: Assessing the Temporal Resolution of LLM Recall in Government Bond Yields](https://arxiv.org/abs/2612.27852v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落在「量价表格 × 跨周期 × 生成式大模型 × 風險擇時 × 全自動黑盒」——不生成 alpha，而是對黑盒回測做**記憶的時間解析度量測**；它補的 prior gap 是：既有 recall probe 只報數值誤差，而持續性序列上「會內插」與「真的記得日頻」在數值上分不開。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `跨周期` | `生成式大模型` | `风险择时` | `全自动黑盒` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** ① 新事：從**單一組**日頻查詢答案同時量多尺度的「時間解析度」，而非只量數值誤差。② Trick：在每個 21 日 block 內造出 annual ⊂ monthly ⊂ weekly 的 nested 重建空間，同時從答案與參考序列剔除這些成分，再對殘差做 pooled 回歸斜率 β⊥W，配 whole-block bootstrap 區間與粗到細的 sequential label。③ 對「風險擇時 × 生成式大模型」這條軸★：這是 backtest 污染的**閘門診斷**，不是訊號強度——β⊥W 越高，越該懷疑自己那個跨過模型知識邊界的漂亮回測。④ 關鍵實證：Opus 4.5 對美、日 10 年殖利率的 MedAE 同為 1.0 bp，但 β⊥W 為 0.65 [0.46, 0.80] vs -0.03 [ -0.11, 0.05]。

**X-Ray.** 放回五軸 Pareto：RCRT 不佔任何 alpha 象限，它佔的是「黑盒可信度」這個後設位置。它解的舊工程坑非常具體——日本 10 年殖利率用週端內插就能取得 MedAE 0.48 bp，**優於** Opus 4.5 的 1.00 bp（原文 Table 4），因此傳統 probe 的誤差數字在此類持續序列上幾乎沒有鑑別力；RCRT 用 block-local projection 把粗結構（年／月／週的重建）與殘差拆開，讓『答案落在該 tier 重建空間內則殘差斜率恰為 0』與『答案精確複製參考則殘差斜率為 1』成為同一刻度的兩個校準端點（但斜率 1 不蘊含精確複製，斜率 0 也不等於只會插值；常數或純噪聲同樣可為 0，原文 §3.3）。代價寫得很坦白：power 受殘差變異支配，日本 SD⊥W 僅 0.92 bp 對美國 3.09 bp，8 bp 噪音下完全日頻答案只有 64.0% 被標 W；且「粗」的定義由作者欽定，block 外的錨點規則最多造成 12.2% 誤判 W。它打不開的 envelope 同樣清楚：原文完全沒有下游預測或交易績效，§7.5 明說 downstream effect 未測——所以它只能當回測的**前置安檢**，不能當策略證據。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 改動 | 前作做法（原文 Table 1 欄位逐字） | RCRT | 為什麼是關鍵 |
|---|---|---|---|
| 抽樣／多尺度 | Didisheim, Fraschini and Somoza [5]：daily、monthly、or yearly returns **分別**抽；Lopez-Lira, Tang and Zhu [2]：以 month-end 10-year yields 等為例 | 只抽**一組固定日頻答案**，由同組答案推出三個 tier 的斜率 | 消除「不同頻率答案可比性」與重複查詢成本；跨尺度比較變成同一批答案的內部比較 |
| 粗重建的處理 | 原文 Table 1 的 Explicit coarse reconstruction 欄：前述 [2][4][5][7] 全部記為 **Not reported** | 顯式 nested spaces V_Y ⊂ V_M ⊂ V_W，且**在 block 內**以全部 21 個觀測日建構後才遮罩到作答位置 | 保證對空間內任意線性／凸組合不變；「用小誤差蒙對」被歸零 |
| 不確定性與判別 | 原文 Table 1 的 Measured quantity 欄為 accuracy／correlation／precision-band 等點值，未列區間欄 | whole-block bootstrap（B=2,000，四個係數共用同一組重抽），粗到細 sequential label ND/Y/M/W | 保留 block 內相依性；coarse-to-fine 閘門防止細 tier 的雜訊覆蓋粗 tier 的失敗 |
| 陰性對照 | [2] 用 cutoff 前後＋instructed cutoff＋masking；[4] 用 instruction 與 post-cutoff；[7] 用 controlled fine-tuning 與 fabricated series | shifted-date（參考序列平移 250 觀測）＋ post-boundary blocks；判定為 warning 而非撤回偵測 | 兩種對照各改動「配對」與「blocks」之一，把「對得準」與「記得」分離 |

### 1.2 ⚡ Eureka

> 把「答案」與「參考序列」**同一組粗重建**扣掉，再只看殘差之間的斜率——因為只要答案真是那組粗重建的線性組合，斜率**恰為 0**（原文 §3.3 property 1），這是一條不需要閾值校準的硬性質。

直覺：內插是「已知錨點的線性組合」，所以把錨點張成的空間投影掉，內插的殘差就自動消失；剩下能對上參考殘差的，只可能是比錨點更細的資訊（或作者未列舉的塊外錨點，見 §6）。

### 1.3 信息流

```
prompt(series, date, one number) ──▶ model ──▶ a_b  (每 block 21 個答案，需 ≥18 有效)
                                                    │
reference y_b (block-local 21 obs) ──┐              │
                                     ▼              ▼
   建 V_{Y,b} ⊂ V_{M,b} ⊂ V_{W,b}（僅用 y_b，21 日全建後遮罩到作答位置 O_b）
                                     │
   Q_{T,b} = orthonormal basis (SVD on O_b) ;  M_{T,b} = I − Q Qᵀ
                                     │
   r_{T,b} = M_{T,b} y_{b,O}  ──▶  β⊥T = Σ_b rᵀa_b / Σ_b ‖r_{T,b}‖²
                                     │      β_level = 區塊均值回歸斜率
                                     ▼
   whole-block bootstrap (B=2,000，四係數共用重抽) ──▶ 95% CI
                                     ▼
   sequential label：ND → Y → M → W（看 CI 2.5 下界是否 > 0）
                                     ▼
   controls：shift-250 / post-boundary（僅對 detected cells）──▶ warning flag
```

## §2 · 數學層

📌 **Napkin Formula**

```
r_{T,b} = M_{T,b} y_{b,O} ,      β⊥T = Σ_{b∈B} r_{T,b}ᵀ a_b  /  Σ_{b∈B} ‖r_{T,b}‖₂²
label : ND if CI₂.₅(β_level) ≤ 0 or CI₂.₅(β⊥Y) ≤ 0 ；否則依 M、W 逐層往細判
```

**複雜度**：每 block 做一次 m×k 重建矩陣的 SVD（週空間 rank 10–15，留 6–11 個殘差自由度；m ≤ 21）；主分析為 60 blocks × 4 個係數 × B=2,000 次重抽。屬「SVD 加迴圈」等級成本；原文未給 FLOPs 或 wall-clock 數字（未披露）。

**直覺**：β⊥T 就是 Frisch–Waugh–Lovell 的 pooled partial slope——把粗重建 partial 掉之後，答案對參考殘差還剩多少共動；分母只依賴參考、作答位置與保留的 blocks，所以在參考條件下均值為 0 的雜訊不改變期望斜率。**斜率 1 不等於精確複製**：對精確答案加常數偏移，所有殘差斜率仍為 1，因此另設 β_level 記錄跨 block 的水準對齊。

**loss / 訓練細節**：RCRT 無訓練、無 loss，是 post-hoc 度量。超參逐字：L=21（roughly one trading month）、每 block 少於 18 個有效答案即丟棄、cell 少於 30 個有效 blocks 或超過 10% bootstrap 抽樣不可解即判 UD、B=2,000、主 bootstrap seed 20261204；正交化用 SVD 並保留大於 ε·max(m,k)·σ₁ 的奇異值（double precision 的 machine epsilon），replication 則用相對容忍度 10^{-10}。

## §2.5 · 帶數字走一遍（Worked Example）

> **以下全部為示意玩具數字，不是論文實證結果**；並把真實設定（L=21、三個 nested tier、60 blocks、B=2,000）縮成 L=4、僅兩維空間（常數＋線性時間）以利手算。

1. **假設輸入**：一個 4 日 block 的參考殖利率 y = (1.00, 1.10, 1.00, 1.10)，模型答案 a = (1.00, 1.05, 1.00, 1.05)。答案明顯含日頻成分（日 2、4 有抬升），但振幅只有參考的一半。
2. **建空間**：V = span{1, t}，t=(0,1,2,3)。正交化 → q₁=(0.5,0.5,0.5,0.5)、q₂=(−0.6708, −0.2236, 0.2236, 0.6708)。
3. **投影參考**：y·q₁ = 2.10、y·q₂ = 0.04472 → 投影 (1.02, 1.04, 1.06, 1.08) → 殘差 **r = (−0.02, 0.06, −0.06, 0.02)**，‖r‖² = 0.008。
4. **投影答案**：a·q₁ = 2.05、a·q₂ = 0.02236 → 投影 (1.010, 1.020, 1.030, 1.040) → 殘差 **Ma = (−0.010, 0.030, −0.030, 0.010)**。
5. **算斜率**：rᵀa = (−0.02)(1.00)+(0.06)(1.05)+(−0.06)(1.00)+(0.02)(1.05) = 0.004（等於 rᵀ(Ma) = 0.004）。→ **β = 0.004 / 0.008 = 0.50**，正是「答案振幅為參考一半」的解讀。
6. **對照兩個極端**：若答案改成落在 V 內的任何線性組合（例如 a = 投影值），則 Ma = 0、rᵀa = 0、β 恰為 0；若 a = y 的逐日複製，則 rᵀy = ‖r‖²、β = 1。真實估計還要把 60 個 blocks 的分子分母各自加總，並用 2,000 次 block 重抽取 95% 區間——單一 block 無法 bootstrap，這就是原文要求 30 個有效 blocks 才給 label 的原因。

## §3 · 數據層

| 項目 | 內容（原文逐字） |
|---|---|
| 標的 | 日本、美國、德國、法國 10 年期政府債殖利率 |
| 參考源 | 日本 MOF constant-maturity yield；美國 FRED DGS10；德國由 Bundesbank zero-coupon term structure 算 10 年半年付息 par yield；法國 Banque de France TEC 10 |
| 共同日曆 | 3,906 trading days，2010-01-04 到 2026-11-06 |
| 主樣本 | 60 個不重疊 blocks × 21 連續觀測，抽自 2011–2022（2011-06-22 到 2022-10-04）；Table 7 caption 記為 1,260 dates |
| 近期 blocks | 15 個，2025-01-21 到 2026-09-17；依模型邊界只取 post 部分（open 15、Opus 4.5 與 GPT-5.4-mini 10、GPT-5.5 7） |
| 查詢量 | 每序列 1,575 dates，每模型 6,300 numerical queries；七個模型 6,300/6,300 有效，Olmo 3.1 32B 為 6,202/6,300 |
| 抽樣規則 | seed 20261202；eligible starts 需 i ≥ 250+10 且 i+21 < N−10（保留 shifted-date 對照所需觀測），由隨機排列貪婪選不重疊 blocks |
| 樣本外 | 40 個與主樣本無日期重疊的 blocks（每模型 3,360 有效答案），跨 2011–2024，其中 14 個 block 起始於 2023 或 2024（§6.4） |
| 容量假設 | 無——本方法無部位、無資金曲線，原文未報告任何交易成本或容量數字（未披露） |

**模型時間邊界（原文 Table 3，廠商自述，非本頁驗證）：**

| 模型 | 類型／推理設定 | stated boundary | 近期 blocks（pre/straddle/post） |
|---|---|---|---|
| Llama 3.3 70B Instruct (AWQ) | open, 4-bit | Dec 2023 | 0/0/15 |
| Gemma 3 27B IT | open | Aug 2024 | 0/0/15 |
| Gemma 3 12B IT | open | Aug 2024 | 0/0/15 |
| Olmo 3.1 32B Instruct | open | web data to Dec 2024 | 0/0/15 |
| gpt-oss-120b | open, reasoning | Jun 2024 | 0/0/15 |
| claude-opus-4-5-20251101 | closed, Batch API | reliable May 2025, training Aug 2025 (vendor) | 2/3/10 |
| gpt-5.4-mini-2026-03-17 | closed, Batch API, low reasoning | Aug 2025 (vendor) | 4/1/10 |
| gpt-5.5-2026-04-23 | closed, Batch API, no reasoning | Dec 2025 (vendor) | 7/1/7 |

**重點**：主樣本 2011-06-22 到 2022-10-04 全部位於所有 stated boundary 之前，這是「主分析＝測 recall、近期 blocks＝測 boundary 後對照」設計的前提；但 boundary 為廠商自述，原文 §7.5 明言 stated knowledge boundary 不保證 absence of post-boundary information。GPT-5.5 在**其他七個模型之後**才查詢，replication 與 prompt／重複生成檢查未擴及它（§4、§6.6）。

## §4 · 代碼層

| Repo | Checkpoint | License | 複現難度 | 數據可得性 |
|---|---|---|---|---|
| https://github.com/yukioda-research/rcrt（scoring、calibration、analysis code、sampling manifests、aggregate results） | 八個模型 version 逐字如表 3；open-weight 用 pinned weight revisions、vLLM 0.11.0、A100 80GB；closed 走 Batch API；答案解析檔僅「corresponding author on reasonable request」提供 | 未披露（所讀文本未見） | 中—高：度量端一行 SVD＋bootstrap 即可重算；難點在 6,300 次 × 多模型的查詢可重跑性（Opus 4.5 三次獨立重跑 β⊥W 落在 0.65–0.66，屬可接受的 run-to-run 漂移） | 高：四條 reference series 皆公開（MOF、FRED DGS10、Bundesbank、Banque de France）；prompt 模板在 Appendix A，含 open／closed 兩種逐字模板 |

## §5 · 評測 / Benchmark

> **先說清楚**：本法不是交易策略。原文未報告 IR / Sharpe / AR / MDD 任何一項（§7.5 明寫 downstream effect on forecasting or trading performance was not measured），因此 5 欄表的 Metric 只能是 recall 診斷量。**前SOTA 欄在此是「粗重建基線」（ISO-week interpolation），原文從不稱其為 SOTA**；Δ 定義為「本方法 − 前SOTA」，MedAE 越小越好，故正值代表模型誤差更大。

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---|---|---|
| Japan 10Y · 基線=ISO-week interpolation vs Opus 4.5 | MedAE (bp) | 0.48 | 1.00 | +0.52 |
| Japan 10Y · 同上 | β⊥W | -0.01 | -0.03 | -0.02 |
| U.S. 10Y · 基線=ISO-week interpolation vs Opus 4.5 | MedAE (bp) | 2.00 | 1.00 | -1.00 |
| U.S. 10Y · 同上 | β⊥W | -0.01 | 0.65 | +0.66 |
| 交易績效（四國 10Y） | IR / Sharpe / AR / MDD | 未披露 | 未披露 | 未披露 |

**原文逐字的國別配對對比（Table 8，非本頁計算的 Δ）：**

| Model | U.S. − Japan | U.S. − Germany | U.S. − France |
|---|---|---|---|
| Opus 4.5 | +0.68 [0.48, 0.82] | +0.54 [0.31, 0.73] | +0.55 [0.33, 0.66] |
| GPT-5.4-mini | +0.60 [0.28, 0.88] | +0.48 [0.22, 0.67] | +0.59 [0.07, 0.95] |
| GPT-5.5 | +0.90 [0.75, 1.02] | +0.58 [0.45, 0.72] | +0.91 [0.77, 1.01] |

**解讀 —— 哪些 Δ 是真「capability」，哪些只是設計產物**

- **方向要反著讀**：上表 β⊥W 的 +0.66 不是「模型更強」，而是「更可能污染回測」。對量化讀者，這是**風險擇時軸的閘門分數**，不是 alpha 分數。作者在 §7.2 給的實務建議正是：以日頻變動交易的策略，應把 above-weekly slope 當 recall 診斷；以月／年水準為主的策略，暴露發生在更粗的 tier，而更多 model–series 對都能達到粗 tier。
- **MedAE 的 Δ 證明的是「指標失效」，不是能力比較**：同一條週內插基線在日本贏（0.48 vs 1.00）、在美國輸（2.00 vs 1.00），而偵測力受殘差變異支配（SD⊥W：日本 0.92、美國 3.09、德國 2.65、法國 3.02 bp），所以原文 §6.2 明說 cross-country comparison 靠的是同一模型內的 paired contrasts，而不是跨國偵測力對齊。這也是為什麼本文不能用「MedAE 更低」推 capability。
- **真 capability 的部分**：U.S. W 診斷經得起 (a) 24 個粗場景的 synthetic calibration（比自身解析度更細的 label 最多 5.8%，constant／pure-noise 至多 0.2% 被標在 ND 之上）、(b) 16 個 detected cells 全部無 shifted-date warning、(c) 所有 U.S. W cells 無 post-boundary warning、(d) 八模型 128 個係數的 simultaneous bands 下三個 closed 模型的全閘門仍過（最小邊際 GPT-5.4-mini 0.042–0.079，GPT-5.5 為 0.73）、(e) 2011–2016 與 2017–2022 兩個子期、剔除六個最高變異 block、replication 40 blocks（Opus 0.61 [0.41, 0.78]、Mini 0.44 [0.28, 0.57]）方向一致。
- **可能被過讀的部分**：(i) GPT-5.4-mini 的 U.S. 偵測對「塊外錨點」抗性最弱——原文 §5.3 自述六個 anchor-only 規則在 U.S. 的 97.5th percentile 達 0.29，略高於其下界 0.27；(ii) 標籤規則偏 liberal（5.8% 超過 2.5% 單尾名目）；(iii) Japan 的非偵測統計功效低，8 bp 噪音下全 daily 答案僅 64.0% 標 W，故不能讀成「日本沒有記憶」；(iv) bootstrap 覆蓋率低於名目（邊際 91.0%–95.0%，四係數聯合 75.4%–79.6%，Table S3），作者未做校正；(v) GPT-5.4-mini France（Y）與 GPT-5.5 Germany（W）帶 post-boundary warning，無法與 boundary 後對齊分離；(vi) GPT-5.5 是後補查詢、且未納入 replication 與 prompt 檢查。
- **open-weight 對照組不可當主結果讀**：其 20 個 cell 的 MedAE 跨 2.3 到 72.0 bp，closed 模型最多 7.4 bp；calibration 不覆蓋這種誤差規模，故 16 個 ND 只能算弱證據，而全組無一個 W（4 個 cell 到 annual 或 monthly）。
- **成本／前瞻偏差**：無交易成本、無換手、無資金容量假設可扣——它是診斷工具，本來就沒有這些項；反過來說，任何「用本文 β⊥W 宣稱策略有 alpha／無 alpha」的推論都超出原文。

## §6 · 失效與隱含假設

### 6.1 作者自述限制（可定位原文章節）

- **§7.5**：RCRT 只量 block-local 指定重建之外的對齊；正值斜率不代表用到比週更細的資訊（塊外粗規則也能造出正值，見 §5.3）；斜率無法區分「每天部分 recall」與「子集日期精確 recall」；非偵測描述的是所收集的答案而非模型知識，在參考殘差變異小（最明顯是日本）或答案吵雜時證據更弱；bootstrap 區間在 calibration 下覆蓋率低於名目且未校正；多數 cell 只有單次生成。
- **§7.5**：跨模型比較受「weights、輸出格式與推理設定同時變動」限制，跨模型歸因受限；replication 的 2011–2024 把主抽樣期與 2023–2024 併在一起；stated knowledge boundary 不保證無 post-boundary 資訊；所有結果為 date-elicited recall，下游效應未測。
- **§5.1**：標籤偏 liberal（最多 5.8% 細於自身解析度），下界貼近零的 cell 需據此解讀。
- **§5.3**：W 只排除指定的週重建；six anchor-only 規則最多 12.2% 標 W（週錨）、月錨規則最多 18.6% 標在 M 之上；GPT-5.4-mini 美格因此「less secure」。
- **§5.4**：相對更簡單的診斷（high-pass slope、separate residual correlations），RCRT 明確換掉了 power：30% daily share、8 bp 下，high-pass 為 20–95%、above-weekly slope 為 13–61%；五個 phase-shifted 內插把週錨誤判由最多 82.2% 壓到至多 5.2%，代價是日本 8 bp 全 daily 偵測由 96.2% 降到 64.0%。
- **§6.2**：偵測力在不同國家間未做匹配（under the realized answer noise），跨國比較改靠 paired contrasts；Opus 4.5 德國格 β⊥W = 0.108 [ -0.004, 0.202] 貼近決策邊界，label 隨 bootstrap seed 變化（Table S13：W:63, M:37）。
- **§6.5**：open-weight 的誤差規模與結構不在 calibration 覆蓋範圍、區間又寬，非偵測只提供弱證據；該組是比較組，不是「開源模型知道什麼」的檢定。
- **§6.6**：一個語言一次生成，語言效應無法與 run-to-run 變異分離（日文 prompt 把 Opus 4.5 美國格降到 0.47 [0.29, 0.60]，並改動 8 個 open-weight 標籤中的 5 個）。
- **§7.1**：頻率假說在此**未被檢驗**——infini-gram 計數抓的是開放語料的一般提及（general mentions），不是 date-specific values，也不是 closed 模型訓練語料；且計數無法排序其餘三國（日本詞頻高於德國，但沒有 closed 模型的日本 β⊥W 大於德國）。

### 6.2 推斷的隱含假設（本頁推斷，非作者主張）

- **推斷：查詢形態代表性**。全文固定單一 date-only 數值 prompt、明確 no tools／no web search；它測的是參數記憶，不是檢索行為。若讀者的 pipeline 有 RAG、工具呼叫或長上下文歷史，此診斷的結論**不能直接搬過去**（原文未測任何工具使用情形，圖表／附件待核）。
- **推斷：粗錨點同構**。三 tier 以 ISO 週／日曆月／日曆年定義，隱含四國序列的「慣用報價錨點」相同。作者 §7.4 已提醒移植時要改 tiers 並重跑 synthetic calibration；本頁推斷：若不重校準，月頻指標直接套 annual/monthly/weekly 會因 power floor 產生大量假 ND。
- **推斷：block 隨機抽樣的 regime 代表性**。60 個 21 日 blocks 覆蓋 2011–2022，但 2017–2022 半期僅 29 blocks（低於 30 的 gate），原文該列只能是描述性的；跨 regime 的解析度是否穩定，原文明顯未以足够 blocks 檢定。
- **推斷：缺失值處理**。原文只在德國 on-the-run 對照中提到單一孤立缺值以 block 內內插處理並排除擬合位置；主分析四序列的共同日曆如何處理缺漏，所讀文本未見（待核）。這與 survivorship 不同層次——此處是「序列對齊造成的樣本刪減」，不是標的存活偏誤。
- **推斷：無成本／容量維度**。本頁不主張它有交易面向；反過來，任何把它塞進「LLM 擇時策略績效表」的引用都是誤用（原文 §7.2 明說下游效應另有 masking／placebo 設計可查）。
- **推斷：跨模型對比的可用性**。因 weights／格式／推理設定共變，本頁建議只引用**同一模型內的跨國對比**（Table 8 那類）與**同模型的重複生成穩定性**，不引用「Opus vs Llama」式的解析度排名。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Lopez-Lira, Tang and Zhu [2]（The memorization problem, 2025） | 以 month-end U.S. 10 年等序列為主；量 numerical and directional accuracy；無 explicit coarse reconstruction（Table 1 記 Not reported）；控制項為 cutoff 前後期、instructed cutoff、masking | 所讀文本未見公開聲明（待核） | 與本文一致：closed 模型在美國序列對齊到 monthly 甚至 weekly 之外 |
| Didisheim, Fraschini and Somoza [5]（Economics Letters 2025） | daily/monthly/yearly **分別**抽取；量 return correlation 與 directional accuracy；發現 finer horizon 與更小模型下 recall 減弱 | 同上（待核） | 定性一致但比較鬆：本文 label 由粗到細循序決定、模型尺寸未配對 |
| Kotawala [7] NumLeak（ICML 2026 workshop；arXiv:2605.30393） | 月度 Fama–French 因子等；多種精度指標＋numeric response rate；有 controlled fine-tuning、fabricated series、recent-release holdout | 同上（待核） | 路線互補：它驗證診斷靠微調暴露量，本文靠 synthetic answers 的已知解析度 |
| Crane, Karra and Soto [4]（FEDS 2025-044） | 季度宏觀序列；value errors＋以後一季 shock 建構的 smoothing diagnostic；指令不得使用後期資訊、每題十次重複 | 同上（待核） | 針對「平滑」而非「解析度」；本文提供尺度化的替代度量 |
| Zhang and Stadie [8]（TMLR 2026）／Glasserman and Lin [1]／Benhenda [10] | 直接量 backtest 的 temporal leakage、做 adjusted scores 或標準化 benchmark，而非 recall 解析度 | 同上（待核） | 下游路線；本文 §7.2 明說兩者關聯需另以 masking／placebo 設計銜接 |
| 有文件化時間邊界的模型路線：He et al [16]、Drinkall et al [17] | 用可控制知識邊界的模型替代對照設計 | — | 互補設定，可解決本文「stated boundary 不可信」的弱點 |

🎤 **Interview Tip**

- **答對**：「RCRT 的關鍵不是斜率本身，而是 block-local 建空間——V_{T,b} 用 21 個觀測日先建好再遮罩到作答位置，才對空間內任意線性／凸組合嚴格不變，五個 phase-shifted 週內插就是為了擋掉非 ISO 週錨的插值。所以 β⊥W > 0 只排除『作者列舉的粗規則』，不排除一切週頻資訊；這也是 §5.3 那 12.2% 誤判的來源。另外 sequential label 是必要的：gpt-oss-120b 日本格 β⊥W = 1.54 [0.16, 3.52]，但 β⊥Y = -0.24 [ -0.88, 0.21]，粗到細閘門直接判 ND。」
- **答錯（典型）**：「MedAE 小就代表記住了」或「β⊥W = 0.65 說明這個模型對美債預測能力強」。前者被日本週內插 0.48 bp 打臉；後者把污染強度當成 alpha——作者 §7.2／§7.5 明確把它定位為回測前置安檢，且下游績效未測。

### 7.1 可證偽預測（含日期錨點）

1. **以 2026-11-06（原文共同日曆終點）之後新增的 blocks 重跑**：若 GPT-5.5 美國 β⊥W 仍為三國最大（primary 0.92 [0.83, 0.98]）而日本貼零（0.02 [ -0.07, 0.15]），則「國別差異非抽樣噪聲」獲再一次獨立驗證；**否證條件**：日本 β⊥W 追平或超過 Opus 4.5 美國下界 0.46，或美國下界跌破零。此為本頁提出的檢核，尚待驗證。
2. **頻率假說的關鍵否證點**：若在 2026-12-17（原文 arXiv 日期）之後出現能計數「dated 10 年殖利率數值」的語料分析，而日本 dated 計數高於德國——則現有排序（日本 β⊥W 不大於德國）將直接推翻頻率假說；若 dated 計數排序反轉為美國 > 德國 > 日本，假說保留。作者只用 general mentions，故此刻假說仍懸而未決（§7.1 自述）。
3. **移植後續工作的可檢核預測**：任何把 RCRT 移到 FX、equity index level 或月頻指標（§7.4／§8 明列方向）的工作，若未在目標序列上重跑 synthetic calibration，就不能套用本文的 power floor（Table 5）或誤標率 5.8%（§5.1）作為其有效性的保證；原文 Table S3 的 91.0%–95.0% 是 bootstrap 區間對真實日頻訊號的邊際覆蓋率，不是偵測率，不可作為未重跑校準時的偵測率基準。若有人直接報 slope 而不定義 coarse-reconstruction 空間，其誤標率也無法以本文校準結果約束，應視為未驗證。

## §8 · For the Reader

- **因子研究員**：把 RCRT 當成「LLM 產生的因子／訊號是否為記憶產物」的安檢常規項，且**依市場分別跑**——同一模型的美日 MedAE 相同（1.0 bp），解析度卻一個 W 一個 M，用 A 市場的 recall 報告外推 B 市場在本文被直接否證。注意 A 股／台股等市場不在本文四序列內，結論不可外推。
- **高頻執行**：如果你的策略吃的是日頻殖利率變動，β⊥W 是最直接對應的診斷（作者 §7.2 明講）；但也要接受本文的 power 限制——參考殘差 SD⊥W 小的序列（日本 0.92 bp），即使模型逐日全記得，8 bp 噪音下也只有 64.0% 機率被標 W，「測不到」不等於「乾淨」。
- **組合配置**：這是回測治理工具，不是配置訊號。用它決定「哪些 LLM 產出的歷史預測可信」時，請採作者 §7.2 的四条：與 accuracy 併報解析度、按策略時間尺度測 recall、逐序列逐模型測、非偵測要讀 power。本文沒有任何一支策略的 Sharpe／MDD，別把診斷當績效。
- **LLM-agent 開發者**：本文測的是無工具、單一數值輸出的參數記憶，故對**有 RAG／工具**的 agent 屬於間接證據（本頁推斷）；但反向也有用——你若在 agent 上看到日頻回測異常漂亮，至少先用同一套 block-local 投影檢查答案與參考殘差是否共動，成本只是一次 SVD 加 bootstrap。
- **RL 策略 / 研究學生**：這篇是「度量設計」的好教材，值得抄的三件事：(1) 用 synthetic answers 的**已知解析度**做 calibration 而非只看實證結果；(2) 用粗到細的 sequential gates 避免細尺度噪聲推翻粗尺度失敗；(3) 用兩種各改一個特徵的陰性對照（換配對 vs 換 blocks）並把警告與偵測分離。另注意 bootstrap 覆蓋率未達名目（邊際 91.0%–95.0%、聯合 75.4%–79.6%），這是「報告區間」與「區間可信」的差距。

## References

- 原論文：Yuki Oda, Kiyoshi Izumi. *Beyond Numerical Accuracy: Assessing the Temporal Resolution of LLM Recall in Government Bond Yields.* arXiv:2612.27852v1, 17 Dec 2026. https://arxiv.org/abs/2612.27852v1 ｜ code: https://github.com/yukioda-research/rcrt
- 方法 lineage：Frisch & Waugh (1933), *Econometrica* 1(4):387–401；Lovell (1963), *JASA* 58(304):993–1010（partial regression／正交投影）；Chong & Hendry (1986), *REStud* 53(4):671–690 與 Harvey, Leybourne & Newbold (1998), *JBES* 16(2):254–259（forecast encompassing）；Künsch (1989), *Annals of Statistics* 17(3):1217–1241（whole-block bootstrap）。
- 對照文獻：Lopez-Lira, Tang & Zhu, arXiv:2504.14765 v2 (2025)；Crane, Karra & Soto, FEDS 2025-044；Didisheim, Fraschini & Somoza, *Economics Letters* 256:112602 (2025)；Kotawala (NumLeak), arXiv:2605.30393 (2026)；Gao, Jiang & Yan, arXiv:2512.23847 v2；Glasserman & Lin, arXiv:2309.17322；Zhang & Stadie, TMLR 2026 / arXiv:2608.02985；Benhenda (Look-Ahead-Bench), arXiv:2601.13770；He, Lv, Manela & Wu, *JFE* 185:104374 (2026)；Drinkall et al. (Time Machine GPT), NAACL 2024 Findings。
- 頻率假說相關：Kandpal et al., ICML 2023；Ishihara & Takahashi, *JSAI* 41(4) (2026)；Liu, Min, Zettlemoyer, Choi & Hajishirzi (infini-gram), COLM 2024 / arXiv:2401.17377；Liu et al. (OLMoTrace), ACL 2025 System Demonstrations。
- 資料來源：日本 Ministry of Finance（JGB constant-maturity yields）；FRED DGS10；Deutsche Bundesbank（daily term structure on listed Federal securities，含 on-the-run WT1010 對照）；Banque de France Webstat（TEC 10）。