<!-- ontology-5axis data=微观盘口 horizon=高频日内 paradigm=强化学习 alpha=组合执行优化 autonomy=人机协同可解释 -->

# self-financing continuation-value reset controller + matched attribution benchmark 解構

> **來源發布**：2026-12-07 · （無 venue） · arXiv [2612.10372](https://arxiv.org/abs/2612.10372)
> **arXiv 原文**：[Cost-aware inventory control in RFQ markets](https://arxiv.org/abs/2612.10372v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落在「微觀盤口 × 高頻日內 × 模板標為强化学习但正文自述未用 RL（實為 finite-state DP 近似）× 組合執行優化 × 人機協同可解釋」。它解的不是「怎麼做 inventory control」，而是「如何把干預規則的增量貢獻從整條策略中剝離」——以 matched attribution benchmark 對照 conventional B4 band controller 與 continuation-reset R2B，並誠實回報 R2B 在 mean PnL 上輸。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `微观盘口` | `高频日内` | `强化学习` | `组合执行优化` | `人机协同可解释` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。

**TL;DR:** ①把 RFQ 交易商的庫存干預寫成 self-financing controlled walker，用 continuation value 而非即時成本評價 partial exchange reset，並以 matched benchmark 隔離干預規則本身的貢獻；②核心 trick 是固定 predictive information、quote-price rule、parameter package、admissible inventory，讓 B4 與 R2B 在同一 exogenous tape 上配對比較；③對「組合執行優化」軸的意義是負面但關鍵——在 B4 選出的 shared package 下，continuation-reset controller 的 mean PnL 輸給 conventional controller；④mean monetary PnL：B4 8.3337 vs R2B 6.8864，paired Δ = −1.4474，stratified path-bootstrap 95% interval [−2.2133, −0.6791]。

**X-Ray.** 這篇的價值不在「R2B 更好」而在「R2B 更差，且作者把差在哪裡算給你看」。對做過回測的人來說，最痛的老坑是「整條策略一起換，績效提升歸因不明」；本文用 matched design 把資訊集、報價公式、參數包、可持倉區間全部釘死，只讓 controller 換，這是執行層研究該有的紀律，也是它最可複用之處。第二個坑是「部分重置」在 Brownian/band-policy 文獻裡常被當成 cost 問題，本文改以 continuation value 排序候選動作，動機合理。但 envelope 也很清楚：價格外生、對手是公開特徵啟發式且不下 exchange hedge、無 market impact、兩產品、單一合成環境、R2B 的 continuation kernel 被截斷且無 exact oracle。因此這篇撐不起「continuation reset 普遍無效」的推論；它只撐得起「在此合成設定、此 shared package、此 truncated approximation 下，R2B 的 mean PnL 低於 B4，但費用與 measured exposure 更低」。對量化讀者的實務意義：把它當成 attribution 方法論模板與 benchmark harness，而不是當成策略。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 維度 | 前作（whole-policy 比較／band-policy 文獻） | 本文改動 | 對讀者的意義 |
|---|---|---|---|
| 干預的評價方式 | B4 以即時 fee-aware partial-target band 選擇 target；Brownian adjustment-cost 文獻給出 band 結果 | R2B 以 continuation value 排序候選：B4 target、retain current inventory、zero inventory、quarter/half/three-quarter reductions | 把未來 customer flow、quoting capacity、settlement 納入干預決策 |
| 歸因方式 | 整條策略一起換（forecast、risk preference、reset rule 混在一起） | matched attribution：固定 predictive information、quote-price rule、parameter package、admissible inventory | 讓「干預規則貢獻」與「策略其他部位優勢」可分離 |
| 選模與比較單位 | earlier whole-policy studies changed forecasts and risk preferences alongside the reset rule | 同一 24 個 joint parameter packages、同一 shared B4-validation-selected package、同一 path 上配對、兩個 held-out opponent structures | 消除選模與資訊不對稱造成的假增益 |

### 1.2 ⚡ Eureka 一句話 trick + 直覺

**Trick**：不要問「這個 reset 動作現在划不划算」，要問「這個 reset 動作把我帶到的下一個狀態，其後續價值減掉執行成本後是否更高」——並且為了讓這個比較公平，把 policy 的其他所有部位都鎖成同一份。

直覺：庫存是 controlled walker，customer fill 是 jump、報價影響 jump 的機率、exchange trade 是花錢買一個「不同的 continuation」。既然每一步都在買 continuation，評價單位就該是 continuation，而不是當期 fee。問題在於 continuation 需要 kernel；本文的 kernel 是 assumed RFQ law，且只往後看 at most three remaining intervals。作者在 §5 承認這個 truncated continuation 沒有 matching exact oracle，因此觀測到的 mean loss 尚不能把 approximation quality 與 intervention opportunity 分開。

### 1.3 信息流 ASCII 圖

```
         ┌──────────────── shared exogenous tape (path ω) ────────────────┐
         │  factor prices / basis innovations / customer attributes /     │
         │  opponents / RFQ-keyed ties（各自獨立 random stream）          │
         └───────────────────────────┬────────────────────────────────────┘
                                     │  同一條 path 上配對
        ┌────────────────────────────┴─────────────────────────────┐
        │                                                          │
 ┌──────▼───────┐                                        ┌─────────▼────────┐
 │ Controller B4 │                                        │ Controller R2B   │
 │ basis-aware   │                                        │ B4 target ∪ {retain│
 │ fee-aware     │◄── 同一 quote-price formula ──────────►│ , zero, 1/4, 1/2, │
 │ partial band  │    (edge + basis, own-inventory=0)      │ 3/4 reductions}   │
 └──────┬───────┘                                        └─────────┬────────┘
        │                                                          │
        │   R2B 內部：Q_k^b(x,a)=g_k+Σ P_k V_{k+1}^b                │
        │   freeze public basis；假設 future fill/size/side law     │
        │   computed advantage > 0.002 才替換，否則 fallback B4     │
        │                                                          │
        └──────────────┬───────────────────────────────────────────┘
                       ▼
        ┌──────────────────────────────────────────┐
        │ Offline RFQ execution engine（matching    │
        │ eligibility、ties、lot/tick rounding、fees │
        │ 、penalties、settlement）                  │
        └──────────────────┬───────────────────────┘
                           ▼
        ┌──────────────────────────────────────────┐
        │ Private inventory rectangle C_L 先行過濾   │
        │ （live-quote fill 子集 + pending execution │
        │ 皆須 fit；hedge 須確認成交才給 capacity）  │
        └──────────────────┬───────────────────────┘
                           ▼
        ┌──────────────────────────────────────────┐
        │ 分項帳：customer spread / marked price     │
        │ movement / terminal residual / exchange    │
        │ edge / fees / penalties → Π_T             │
        └──────────────────────────────────────────┘
```

## §2 · 數學層

📌 **Napkin Formula**

self-financing 帳務（原文式 1–3）：

$$\Delta q_o=-d_o z_o F_o e_{i_o},\quad \Delta c_o=d_o m_{i_o} z_o p_o F_o$$

$$q'=q+u,\quad c'=c-(Mu)^\top \bar p^{\rm ex}(u)-C_{\rm fee}(u)$$

$$\Pi_T=c_T+(Mq_T)^\top \mathcal S(s_T)-c_0$$

continuation 與對比估計量（原文式 5、6）：

$$Q_k^b(x,a)=g_k(x,a)+\sum_{x'}P_k(x'\mid x,a)V_{k+1}^b(x')$$

$$\Delta(p,m,L)=\frac{1}{8}\sum_{s=0}^{7}\mathbb E_{\omega\mid s}\Big[\frac{1}{2}\sum_{f=1}^{2}\{\Pi_{\rm R2B}-\Pi_{\rm B4}\}\Big]$$

複雜度：有限狀態 DP 的 exact 版本在 supplement；所讀文本未見其維度與狀態數，圖表／附件待核。**實作為 truncated approximation**——用 observed RFQ batch 與 at most three remaining intervals、凍結 public basis，並以 B4 為 baseline policy 估算後續值。因此實跑成本遠低於 exact lifted reference，代價是 kernel 假設。

**直覺 2–3 句**：式 1–2 保證 reset 不是「免費挪倉」，而是把本金與費用一起記進 cash，於是 accumulated PnL、elapsed time、available information 都留在 state 裡——這是「self-financing」的實質含義，也是它與把 reset 當外生 stochastic resetting 的物理類比之分界。式 6 則把「同一條 path、同一組參數、同一組對手」寫進估計量本身，讓 Δ 的語義是 pure controller substitution。

**Loss / 訓練細節**：本文**不是** RL 訓練——§5 明言 the experiment uses neither reinforcement learning nor a dynamical mean-field approximation。該學習範式在模板中標為强化学习，但本文的「選擇」是 24 個 joint parameter packages 的 tuning 與 validation 選模（tuning 2,304 executions、validation 3,072 executions），未見 gradient-based reward model 訓練。B4 的 holding approximation 為原文式 4：

$$\mathcal J(z;q)=\sum_i m_i b_i z_i-\lambda T\sum_i z_i^2-\sum_i C_i(z_i-q_i)-\sum_i \mathrm{breach}_i(z_i)$$

其中 breach 項屬 model objective；實際 penalties 依 engine contract。此區分很重要：不要把 objective 的軟懲罰誤讀成實際費用。

## §2.5 · 帶數字走一遍（Worked Example）

> **以下全部為假設／示意數字，不是論文實證結果**；論文真實數字一律見 §5。

假設當前 \(q=(4,2)\)、\(L=20\)、剩餘期限 \(T\)、\(b_A=0\)、\(b_B=2s_A-s_B>0\)、\(\lambda=0\)（示意）。

1. **枚舉候選**：R2B 只考慮 B4 target、retain \((4,2)\)、zero \((0,0)\)、以及 1/4、1/2、3/4 減倉三個點（示意）。
2. **B4 先算一個 target**：以式 4 最大化，假設得 \(z^{\rm B4}=(2,1)\)（示意）；先做 lot/tick rounding，再重算 fees 與 value。
3. **對每個候選算 continuation**：以式 5，\(g_k\) 取 expected one-step reward（含 spread 與 fee），第二項用**假設的** future fill/size/side law 與凍結的 public basis 推 \(V_{k+1}^{b}\)，且只往後推 at most three remaining intervals。
4. **比 advantage**：若某候選的 computed advantage 大於原文門檻 0.002 currency units，才替換 B4；否則 fallback B4。
5. **假設** zero-inventory 候選勝出、advantage \(=0.010\)（示意）→ 執行 exchange trade \(u=-q\)，依式 2 記 \(q'=0\) 與 \(-(Mu)^\top\bar p^{\rm ex}-C_{\rm fee}\) 進 cash。
6. **檢查可行域**：所有 live-quote fill 子集與 pending execution 必須 fit \(\mid q_A \mid \le L,\ \mid q_B \mid \le L/2\)；hedge 須待 execution confirmed 才計入 capacity。

走完這 6 步你會看到：R2B 的優勢判斷完全依賴 step 3 那個**假設的** continuation kernel。若 kernel 不準，advantage 的符號可能跟著錯。**但必須注意**：原文 §3.4 的 monetary decomposition 是 ledger reconciliation，原文 §5 明言它不是 causal mediation；因此不能把觀測到的 primary mean price-movement 差距（−1.6494）直接歸因於 kernel 錯誤。kernel 品質與 intervention opportunity 在本文中尚未分離。

## §3 · 數據層

- **模態**：合成 RFQ 市場，非真實成交數據。八個等權 scenario laws 變化 basis persistence、volatility、regime changes、terminal settlement。
- **結構**：兩個產品（A、B）、12 個 five-second RFQ intervals、每 interval 三次 RFQ、最後 2 秒 hedge window。Customer quantities 抽自 2、4、10 units。
- **公開限制與費用**：public position limits A 50 units、B 25 units；exchange fees 0.01（A）與 0.02（B）per unit。兩產品 unit multipliers 在實驗中，具體數值所讀文本未見，supplement 稱給出完整 event contract（圖表／附件待核）。
- **樣本**：final design 2,272 independent paths（284 per scenario），72,704 policy executions；tuning 2,304 executions；validation 3,072 executions on 96 independent paths。所有 scheduled paths retained。
- **時間邊界分列**：本頁無預訓練／tokenizer／適配。參數包時序為 tuning（12 training cases per package → 2,304 executions）→ validation（8 scenarios × 12 new paths × 2 development opponents → 3,072 executions on 96 paths）→ final execution（2,272 independent paths、72,704 executions）；所有 policy choices 在 final execution 前固定（prospective specification）。不得把 validation 的 96 paths 與 final 的 2,272 paths 混稱。
- **對手結構**：development 用 standard 與 wide 兩種 opponent quote laws；final 用兩個 held-out structures（一個對較大 RFQ 報更緊、一個用 current public basis 偏移 fair value），原文明言兩者皆不下 exchange hedge。
- **樣本外宣稱的邊界**：held-out 僅指對手結構未參與參數選擇，非真實市場 out-of-sample；價格與 customer 生成律全程外生且已知。
- **容量假設**：private rectangle \(\mathcal C_L=\{q:\mid q_A \mid\le L,\ \mid q_B \mid\le L/2\}\)，primary \(L=20\)、tighter \(L=10\)，並與 public limits 取交集。gross A-equivalent loading proxy 為 \(\mid q_A\mid+2\mid q_B\mid\le 2L\)；原文 §5 明言此代理不是 PnL variance。

## §4 · 代碼層

| 項目 | 內容 |
|---|---|
| Repo | https://github.com/nalin-dhiman/interiit_15_quant（research code、experiment configurations、aggregate results） |
| Checkpoint | 未披露（非神經網路方法，無 checkpoint 概念；參數包以 configuration 形式存在） |
| License | 論文本文 CC BY 4.0；repo code license 所讀文本未見，待核 |
| 複現難度 | 中—高。事件語義、matching/ties/lot-tick rounding/fees/penalties/settlement 全在 offline engine；作者稱有 32-execution sequential/parallel 前綴與獨立 replay，但 complete raw simulation archives 不公開 |
| 數據可得性 | 合成生成，理論可重製；但 third-party SDK files and supplied datasets are not redistributed，SDK-based 實驗需另行取得 verified SDK 存取權 |

複現的實務風險：沒有 SDK 就無法重跑 SDK-based 實驗，只能複現論文描述的生成律（若 supplement 足夠詳細）或使用 repo 的 aggregate results 做 sanity check。

## §5 · 評測 / Benchmark

**Primary comparison（shared B4-selected package、wider rectangle \(L=20\)、fixed-price rule、2,272 independent paths）**

| 數據集/市場 | Metric | 前SOTA（此處為 conventional baseline B4，非 SOTA） | 本方法（R2B） | Δ（R2B − B4） |
|---|---|---|---|---|
| 合成 RFQ（primary） | Mean monetary PnL（currency units/session） | 8.3337 | 6.8864 | −1.4474 |
| 合成 RFQ（primary） | 5% PnL quantile（descriptive） | −40.8498 | −31.2993 |  |
| 合成 RFQ（primary） | Customer fills/session | 1.1142 | 1.7388 |  |
| 合成 RFQ（primary） | Mean fees/session | 1.2088 | 0.9334 |  |
| 合成 RFQ（primary） | Mean squared loading proxy | 325.2487 | 209.1128 |  |
| 合成 RFQ（primary） | Mean squared B inventory | 81.0071 | 52.0427 |  |

僅 Mean PnL 的 paired difference 由原文逐字給出（−1.4474，bootstrap 95% interval [−2.2133, −0.6791]）；其餘行為 descriptive，原文只給兩個水準，不另算差。原文 §3.3 對 loading proxy 稱 a reduction of about 35.7%、對 fees 稱 about 22.8% lower，這些百分比為原文逐字表述，但依規則不放入 Δ 欄。

**配置敏感性（原文 Table 2）**

| Rectangle | Quote rule | B4 mean | R2B mean | Mean gap |
|---|---|---|---|---|
| Wide | fixed | 8.3337 | 6.8864 | −1.4474 |
| Wide | inventory | 8.3337 | 6.8864 | −1.4474 |
| Tight | fixed | 4.9811 | 3.6186 | −1.3626 |
| Tight | inventory | 5.0143 | 3.8249 | −1.1894 |

解讀要點：

- **Δ 是 capability 差異還是其他？** 帳務分解（§3.4）給出 R2B−B4 分項：customer spread −0.0747、price movement −1.6494、terminal residual +0.0014、lower fees +0.2754；exchange edge 與 penalties 為零。原文 §5 明言這是 ledger reconciliation，不是 causal mediation；R2B 帳上輸的主因是 price movement 項，但這不能用來宣稱 kernel 錯誤就是機制。因 truncated continuation 無 exact oracle，approximation quality 與 intervention opportunity 尚未分解。
- **是否有選模／前瞻偏差？** 選模是 predeclared：primary 用 B4-validation-selected package；R2B 的 selection 只作 secondary transfer。所有 policy choices 在 final execution 前固定，且宣稱 prospective。此設計排除了「用 R2B 自選包美化 R2B」這類偏誤；讀者應注意 primary package 由 B4 validation selection 決定，不是中立擂台。
- **成本是否計入？** 是。fees、penalties、settlement 全程入帳；replay 逐筆核對，最大 cash discrepancy below \(8.74\times10^{-11}\) currency units（逐字）。但 market impact 不在模型內（§5 limitations 明列需額外模型），因此費用結論只在此成本結構下成立。
- **情境異質性**：八個 scenario 中七個 favour B4，LAST_PRICE 情境 favour R2B by 0.9413（逐字）。這是 descriptive heterogeneity，不是次群體顯著性檢定。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations（可定位者，標原文章節）

- **§5**：empirical conclusions 僅適用於 declared synthetic setting；價格外生、八個 scenario laws 事先指定、final opponents 為 public-feature quote heuristics 且 empty hedge actions；strategic competition、finite-depth execution、market impact、calibrated joint fill/markout law 均需額外模型與證據。
- **§5**：two-product 研究使用固定 inventory allocations；A-equivalent loading proxy omits basis and idiosyncratic risk，且不是 PnL variance，也不是 exact LAST_PRICE settlement exposure。
- **§5**：R2B 使用 assumed RFQ law 與 truncated continuation；executed kernel 在本研究中沒有 matching exact oracle，因此觀測到的 mean loss 使 approximation quality 與 available intervention opportunity 尚未分解。
- **§5**：finite-model improvement result 僅在其 stated 的 sufficient-state、kernel、reward、feasibility 假設下成立；Brownian 與 response 結果亦僅限其指定 model families；不構成 general market-optimality 或 literature-priority claim。
- **§5**：the experiment uses neither reinforcement learning nor a dynamical mean-field approximation；high-dimensional physical motivation 僅為背景。
- **§5**：primary interval 基於 independent generated paths、fixed scenario weights、approximate bootstrap coverage；power calculation 用 pilot variance，其轉移到新對手是假設；common 24-package search 是 bounded；duplicate policy labels 共享觀測；tighter quote-mode comparisons 同時改變 forecast weight；secondary intervals 無 simultaneous-coverage guarantee；fifth percentile 為 descriptive。
- **§5**：negative primary comparison 既不建立 practical equivalence，也不是對 partial resetting 的 universal rejection；其 lower-exposure 結果也不允許 overall risk-dominance 結論；monetary decomposition 是 ledger reconciliation 而非 causal mediation。
- **§5**：raw audit 重用先前驗證過的 ledger routine，並從 archived participant traces（而非 complete exchange-action log）重建 reservation/pending arithmetic；只檢查本實作內的可複現性，外部同儕審查與另一交易環境的驗證仍待進行；earlier fill-model and markout-transfer failures 保留在 supplement。

### 6.2 推斷的隱含假設（本頁推斷，非作者自述）

- **Regime 依賴（推斷）**：七個 scenario 中 B4 勝、LAST_PRICE 中 R2B 勝，說明結論對 settlement 規則與 basis dynamics 高度敏感。若真實 RFQ 市場的 settlement 慣例不同，排序可能翻轉；本文未測試真實 settlement 分佈，此為假設。
- **Kernel 正確性假設（推斷）**：R2B 的優勢判斷依賴 assumed future fill/size/side law。若真實 customer flow 有 clustering、size-inventory 相關或 adverse selection 動態，truncated continuation 可能系統性偏誤。本文負面結果不能推論到「有正確 kernel 的 continuation reset 也無效」。
- **對手模型假設（推斷）**：final opponents 不下 exchange hedge 且用公開特徵啟發式。若真實對手有 internalisation 或 adaptive quoting，B4/R2B 相對表現未驗證。
- **容量／曝險簡化（推斷）**：固定 rectangle 使 admissibility 直接由 \(\mathcal C_L\) 決定，無需額外 remaining-budget state；若真實 dealer capacity 隨 regime 或 counterparty 變動，曝險代理可能失真。
- **Survivorship（推斷）**：所有 scheduled paths retained，無 path 剔除，這點尚無 survivorship 問題；但所有政策固定於 final execution 前，並未涵蓋參數在 final 期間漂移的再校準情境。
- **輔助數據缺失（推斷）**：raw simulation archives 不公開、SDK 不重散佈，限制第三方獨立複現，但不等於論文 ledger 有問題；作者提供 replay 與 32-execution 前綴檢查作為部分補償。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Avellaneda–Stoikov (2008) / Guéant et al. (2013) 庫存感知報價 | 連續時間解析最優控制 vs 本文有限事件離散 DP 近似＋合成 benchmark | 否（文獻方法） | 本文引用為經濟設定基礎 |
| Guilbaud & Pham (2013) mixed regular/impulse control | 被動報價＋離散市價單聯合控制 vs 本文 reset-as-controller-substitution | 否 | 本文問題設定相近，但重點在歸因 |
| Barzykin et al. (2022) dealer pricing with external hedging / internalisation | 含 impact 與內部化區域 vs 本文無 impact、無 internalisation 區域 | 否 | 本文列為 setting 對照 |
| Bergault et al. (2025) stochastic flow 的 warehousing/hedging | 不可 skew 的外生 flow vs 本文 controlled walker＋reset | 否 | 本文列為 lineage |
| Barzykin (2026) Hawkes-driven OTC paired simulated regret | 以 paired simulated regret 比近似 vs 本文以 matched PnL 歸因 | 否 | 方法論近親；本文未做 regret 比較 |
| Dai & Yao (2013) Brownian inventory convex holding cost band policy | 平均最優 band 解析結果 vs 本文以 band 作為 baseline B4 | 否 | 本文作 diagnostic 背景 |
| Evans et al. (2011, 2020) / Sunil et al. (2023) stochastic resetting cost | 物理 resetting 的 cost diagnostics vs 本文 self-financing reset | 否 | 類比動機，非同一問題 |
| 本文 benchmark harness | 可複現的 matched attribution 設計 | 是（repo 公開，raw archives 不公開） | 可作為自家策略的歸因模板 |

🎤 **Interview Tip**

- **正確答**：「這篇的主要發現是 negative result——在 matched design 下，continuation-reset controller 的 mean PnL 低於 conventional basis-aware band（8.3337 vs 6.8864，paired Δ −1.4474），但費用與 measured exposure 更低、fifth PnL percentile 較不負。貢獻是 attribution 方法論，不是 SOTA 數字。」並能指出帳務分解把差距定位在 price movement（−1.6494）與 fees（+0.2754），但 decomposition 非 causal mediation。
- **錯答（典型）**：「continuation-value reset controller 比 conventional band controller 好，因為它更聰明。」——這是把動機當結果；primary 結論相反。另一個錯答：「這是 RL 方法。」——§5 明言實驗既不用 reinforcement learning 也不用 dynamical mean-field approximation。
- **加分答**：能主動指出 truncated continuation 無 exact oracle，因此「近似品質」與「干預機會」不可分，負面結果不能外推成「partial resetting 普遍無效」。

### 7.1 可證偽預測帶日期

1. **2027-06 前**：若作者或第三方在同一 2,272 paths 與同一 shared package 上，以 §4.2 所說的 exact matching finite reference 重跑 R2B，則 primary gap 可能縮小但不必然轉正（本頁推斷，尚待驗證；檢驗方式：同一 estimand、同一 paths）。若 exact reference 下 gap 轉正，則本頁對截斷近似的解讀需修正。
2. **2027-12 前**：若將 final opponents 改為會執行 exchange hedge 的結構，B4 的領先幅度可能縮小（本頁推斷，尚待驗證）。
3. **2027-06 前**：若研究社群能取得 verified SDK 及 complete raw simulation archives，並以公開 research code 重建 final 2,272 paths，則 paired bootstrap 應重現 primary 95% interval [−2.2133, −0.6791]。目前僅有 aggregate results，不足以重建 bootstrap；這項檢驗有賴未公開資料（本頁推斷，尚待驗證）。

## §8 · For the Reader

- **因子研究員**：這篇的 matched design 可直接借用——固定資訊集、報價公式、參數包與可行域，只換你要測的那一個決策模組。若你的回測把 alpha 訊號與執行規則一起換，任何「改善」都不可信。
- **高頻執行 / 做市**：注意 §3.4 的帳務分解邏輯——PnL 差距在帳上可能來自 price-move exposure 而非 fees。實務上若你更在意尾部（本文 descriptive fifth percentile：−40.8498 vs −31.2993），R2B 的 exposure 與尾部特性值得參考，但必須先在自己的成本結構下重測；本文無 market impact 模型。
- **組合配置**：作者在 §4.1 明說不同 utility / portfolio-risk budget 的 dealer 可能偏好不同 trade-off，且該 objective 應在 policy tuning 之前選定。把它當成「先定目標函數再調參」的方法論提醒。
- **RL 策略研究者**：把本文當成 finite-state DP 的**離散化實作案例**，而非 RL 文獻。其 truncated continuation＋advantage threshold 0.002＋fallback to B4 是一個實用的 safety wrapper 設計範式：不確定時回退到既有控制器。
- **研究學生 / 想複現的人**：從 repo 的 aggregate results 與 supplement 的 event contract 入手；須注意 raw simulation archives 不公開、SDK 需另行取得。先複現 §3.1 的 tuning/validation 計數（2,304 / 3,072）與 planning rule（原文式 8：effective within-stratum pilot variance 289.1408、required 2,271、allocated 2,272、cap 4,096），這是成本最低的正確性檢查。

## References

- 原論文：Dhiman, N., Thakur, K. *Cost-aware inventory control in RFQ markets.* arXiv:2612.10372v1 [physics.soc-ph], 07 Dec 2026. https://arxiv.org/abs/2612.10372v1 （CC BY 4.0）
- 代碼：https://github.com/nalin-dhiman/interiit_15_quant
- Lineage（本文引用）：Avellaneda & Stoikov (2008); Guéant, Lehalle & Fernandez-Tapia (2013); Guilbaud & Pham (2013); Barzykin, Bergault & Guéant (2022); Barzykin (2026, arXiv:2608.02002); Barzykin, Bergault, Guéant & Lemmel (2026, arXiv:2508.20225); Bergault, Guéant & Bodor (2025, arXiv:2503.02496); Boyce & Neuman (2026, arXiv:2606.06413); Marín Martínez, Ardanza-Trevijano & Sabio (2026, PLOS ONE); Lalor & Swishchuk (2026, arXiv:2409.12721); Dai & Yao (2013); Evans & Majumdar (2011); Evans, Majumdar & Schehr (2020); Sunil, Blythe, Evans & Majumdar (2023); Maes (2020, 2026); Ros (2026).
- 來源鏈接：https://arxiv.org/abs/2612.10372
- **待核**：Figure 1–6 未提取；supplement（supp.pdf）未在本次輸入中，其中 finite-state 完整遞迴、event contract、audit 細節均待核。