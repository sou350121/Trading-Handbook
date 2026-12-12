<!-- ontology-5axis data=量价表格 horizon=高频日内 paradigm=强化学习 alpha=组合执行优化 autonomy=全自动黑盒 -->

# GRPO / Almgren-Chriss 解構（GRPO / Almgren-Chriss）

> **來源發布**：2026-12-06 · Agenthon 2026 · arXiv [2612.09851](https://arxiv.org/abs/2612.09851)
> **arXiv 原文**：[One Order, One Vote: How GRPO's Reward Normalization Reweights an Execution Desk, Measured Exactly](https://arxiv.org/abs/2612.09851v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落在「量价表格 × 高频日内 × 强化学习 × 组合执行优化 × 全自动黑盒」；本篇不是新 alpha，而是把 GRPO 的 per-instance 獎勵歸一化放進 Almgren-Chriss 這個成本、梯度、變異數全部閉式的環境，量出「歸一化 = 隱式逆波動率加權」對執行 desk 的 regret 影響。補的 gap 是：ML 文獻已知 normalization 有 bias，但在真實訓練中 true objective 與梯度不可算，故一直只能定性討論。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `高频日内` | `强化学习` | `组合执行优化` | `全自动黑盒` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** 作者把每張客戶單當成一個 prompt，把 GRPO 的 group z-score 當成跨單加權規則，在 Almgren-Chriss 下證明 GRPO 的更新收斂到「以 1/σ_i 加權的梯度零點」而非總成本最小點，於是每單一票、大單不再多票。核心 trick 是不做模擬：預期成本、梯度、成本波動全部閉式（Lemma 1/2），可直接算出兩個穩態點並逐單歸因。對「組合執行優化」軸★的意義是：optimizer default 正在替 desk 做一個類似 naive risk-parity 的配置決策，而且無人按下按鈕。關鍵實證：clock-only 下 trained GRPO 相對 RLOO 把全書風險調整後執行成本抬高 12.7%（95% CI 4.6 - 19.6%）。

**X-Ray.** 這篇的價值不在演算法，而在「量尺」。它把執行問題壓到 Pareto 上偏解析的角落：線性臨時衝擊、預計算排程、單一 policy 服務整本書——代價是 realism，換來的是 estimator bias 第一次能被算成精確量。舊工程坑它解掉的是「知道有 bias 但無法歸因到哪一單」；給出的答案是中位數法則：GRPO 極限逼近各單理想排程的中位數，desk 最優則是按成本加權的均值，所以偏離中位數最遠的緊急大單付帳（correlation 0.998，去掉三個最大輸家仍有 0.993）。但它打不開的 envelope 也清楚：市場價格噪聲一進來，效應縮到 +2.1%（不顯著），精確預測也只有 +2.6%——真實 desk 上價格噪聲本來就主導成本波動，效應可能被稀釋到量不出來；加上成本是「模型單位」而非美元、16 張合成單、均值-方差代理，任何想把 12.7% 換算成 bp 或手續費的動作都不成立。對量化讀者的意義是雙面：若你用 GRPO 訓跨訂單／跨任務 policy，你在無意中選了一個 objective；但若你要的是 order-level 執行品質，GRPO 反而在 volatility-adjusted regret 上贏（2.39 vs 2.81），這不是 bug，是 objective 被藏起來。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 維度 | 既有做法／文獻 | 本文 |
|---|---|---|
| 問題定位 | GRPO 的 per-instance z-score 被指為 bias 來源（[10]、[14]），並有替代方案（[7]），但後果不可量測 | 造一個 true objective 已知的 testbed，把 bias 變成可算的 regret |
| 環境 | 一般 RL 訓練，梯度與最優點不可算 | Almgren-Chriss：任意 policy 的預期成本、梯度、成本變異數全閉式（Lemma 1、2） |
| 量測對象 | 訓練曲線、下游 benchmark 分數 | 穩態點 θ*_GRPO 與 desk 最優 θ*_true 的 regret 差，並逐單歸因到「誰付錢」 |
| 可操作開關 | 換演算法 | book-level normalization（保留去噪、不改相對尺度）或顯式 1/σ_i 權重 |
| 與 LLM 的橋 | — | Appendix Table 8 把「訂單↔prompt、模擬清算↔生成答案、風險調整成本↔verifier 分數」逐項對齊 |

### 1.2 ⚡ Eureka

> GRPO 的 z-score 表面上是「去噪」，實質上是對整本書做一次 **逆波動率加權**；訓練不會停在總成本最小點，而是停在「各單梯度除以自身成本波動後相加為零」的平衡點——一個不對應任何成本函數的點。

直覺：z-score 把「一個標準差」在每張單上定義成等價，於是 σ_i 大的單（正是當前規則服務得最差、虧最多錢的單）每次只推同樣大小的力，不會因為虧更多錢而推更大力。力被歸一化，錢就沒有投票權。

### 1.3 信息流

> 訂單簿 {(X, σ, λ, η)_i}
> 　├─ AC 解析解 ──► 理想排程 x*_k(κ_i)、理想成本（Eq. 2）
> 　▼
> policy θ：a_k = θᵀφ(t_k, order)　→　實際 a_k = m_k + s·z_k
> 　▼
> 每單 G 次模擬 → r_ij（= −風險調整成本，Eq. 1）
> 　├─ RLOO　　A = r_ij − mean_{l≠j} r_il　　→ Σ_i ∇J_i（美元加權）
> 　├─ Dr.GRPO　A = r_ij − r̄_i　　　　　　→ Σ_i ∇J_i
> 　└─ GRPO　　A = (r_ij − r̄_i)/(ŝ_i+ε)　→ Σ_i ∇J_i/σ_i（逆波動率）
> 　▼
> θ 更新收斂處：Σ_i ∇J_i(θ)/σ_i(θ) = 0　←　GRPO limit
> 　▼
> regret_i = cost_i(θ) − ideal_i　→　逐單歸因、與 σ_i 對畫（Fig. 2）

## §2 · 數學層

📌 **Napkin Formula**

- GRPO advantage：`A^GRPO_ij = (r_ij − r̄_i) / (ŝ_i + ε)`（Eq. 3）；更新方向 `ĝ = (1/nG) Σ_i Σ_j A_ij ∇log π_θ`（Eq. 4）。
- 大 G 極限：`F(θ) = (1/n) Σ_i w_i ∇J_i(θ)`，`w_i = 1/(σ_i(θ)+ε)`（Eq. 5）；ε→0 後為 `Σ_i ∇J_i/σ_i`。
- 兩個穩態點：desk 最優 `Σ_i ∇J_i(θ*_true) = 0`；GRPO 極限 `Σ_i ∇J_i(θ*_GRPO)/σ_i(θ*_GRPO) = 0`（Def. 1）。
- 複雜度：不需模擬。單一 policy 的成本由 Lemma 1 的連乘式給出、成本變異數由 Lemma 2 的兩條遞迴（`Z_k = H_k + B_k Z_{k+1}`）給出，全部是 θ 的可微函數。

**直覺**：權重 `1/σ_i` 做兩件事——一是抵銷每單的成本尺度（Prop. 1 的對偶），二是把「當前規則服務得最差的單」的影響力封頂。因為 σ_i 隨規則偏離程度上升，所以虧得越多的單不會喊得越大聲。注意這不是任何成本函數的極小點：權重本身依賴 θ，所以它是平衡點。

**Loss／訓練細節**：線性規則用 Adam，learning rate 0.05，1,500 steps，gradient-norm clipping 5，初始化近 TWAP；每單 G=16 次模擬，16 單全進每次更新，5 seeds。作者明說省略 GRPO 的 clipping 與 KL 項以隔離 z-score（§2.3、Appendix I）。神經規則另用 2×64 tanh MLP，per-method 調 lr（附錄 G）。

## §2.5 · 帶數字走一遍（Worked Example）

以下數字標「示意」，是照 Eq. 6 與 Prop. 5 的結構手算的玩具例子，**不是論文實證結果**；論文真實數字全部留在 §5。

假設三張單、成本尺度相同（a₁=a₂=a₃），各自的理想排程 c = 0, 1, 5，探索幅度 s = 0.05，收益 `r_i = −a_i(u − c_i)²`、`u = θ + s·ξ`。

1. desk 最優（Prop. 4）：成本加權均值 = (1·0 + 1·1 + 1·5)/3 = **2**。
2. GRPO 極限條件：`Σ_i g_s(θ − c_i) = 0`，其中 `g_s(d) = d/√(2s²+4d²)`；這裡 2s² = 0.005。
3. 在 θ = 1 試算：d = (1, 0, −4) → g ≈ (0.4997, 0, −0.5000)，和 ≈ **−0.0003**，幾乎為零。
4. 在 θ = 2 試算：d = (2, 1, −3) → g ≈ (0.5000, 0.4997, −0.5000)，和 ≈ **+0.500**，明顯為正。
5. 因每個 g 嚴格遞增、根唯一，GRPO 極限落在 θ ≈ 1：即三張單的**中位數**，與 a_i 完全無關。原文對「三張等大小、理想規則 0/1/5」給出 desk 最優 2、GRPO 極限 1.00（s=0.05），與此一致。
6. 解讀：等大小時兩者已差 1 個單位；若放大第二張單的 a₂，desk 最優會朝 c₂=1（也是中位數）移動、更靠近 GRPO 極限，兩者差距縮小而非拉大。Corollary 1 的無界額外成本比例 `(a₁−a₂)²/(4a₁a₂)` 只適用原文兩單 c₁=0,c₂=D 的設定：那時 GRPO 極限停在 D/2，desk 最優隨尺度失衡移向大單，比例隨失衡無界增長；不能把該公式套進這個三單例子。

## §3 · 數據層

- **性質**：完全合成的固定訂單簿，**16 張單**（seed 777），非歷史成交、非 Level-2 重建。所讀文本未見 train/validation/test 切分，合成 book 亦未提供樣本外評估。
- **參數分布**（Appendix C/E）：X ~ U[0.5, 2]、σ ~ U[0.1, 0.6]、λ ∈ [0.1, 10]、η ∈ [0.01, 0.1]（log-uniform）；N = 20 期、T = 1。緊迫度 κ 從 0.27（近 TWAP）到 6.5（極度前置），各單成本波動相差 **55 倍**。
- **「高頻日內」的邊界**：原文只給 N=20、T=1 的離散期結構，**未披露**具體的秒／分鐘對應，也未給真實市場的 tick 頻率；本頁不代為換算。
- **三種特徵集**：φ_κ 看得到 κ（urgency-aware）、φ₁ 只有鐘面（clock-only）、φ₂ 看得到 size/σ/λ/η 但看不到非線性組合 κ。
- **容量／微結構假設**：線性臨時衝擊 η，**無永久衝擊、無 transient impact**（作者在 Appendix I 明說相對 [16] 是簡化）、無最小跳動、無漲跌停、無借券成本、無延遲。headline 數字使用**無價格噪聲**的 reward。
- **驗證**：Appendix Table 6 列 7 項檢查（解析目標 vs 10⁵ rollouts、autograd vs 有限差分、RLOO 期望梯度 vs 精確 Σ∇J_i 相對誤差 0.019、GRPO 期望梯度 vs Σ∇J_i/σ_i cosine 1.0000 等），全部通過。

## §4 · 代碼層

| 項目 | 狀態 |
|---|---|
| Repo | TBD（所讀文本未見連結） |
| Checkpoint | TBD（本頁未見模型權重釋出描述） |
| License | TBD（所讀文本未見） |
| 複現難度 | 中：無需大算力，但需自行實作 Lemma 1/2 的閉式成本與變異數，以及「凍結權重交替最大化」的 8×400 迭代；作者稱曾有 10⁴-rollout 蒙卡版本，regret 相差在 0.1% 內 |
| 數據可得性 | 高：訂單簿由 seed 777 + Appendix Table 5 完整列出 16 張單的 X/σ/λ/η/κ，可直接重建 |

## §5 · 評測 / Benchmark

> 基線說明：原文的比較基線是 **RLOO**（unbiased estimator）與 **Dr. GRPO**，**不是**任何外部 SOTA；下表「前SOTA」欄即模板欄名，實際填的是 RLOO 的數值。表中數值均為所讀原文逐字。Δ 欄為「本方法 − 前SOTA」的算術差，僅放在 Δ 欄；指標越小越好時，Δ 為正代表變差。

**表 A — clock-only（單一排程模型服務全書）**

| 數據集/市場 | Metric | 前SOTA（基線＝RLOO） | 本方法（GRPO） | Δ |
|---|---|---|---|---|
| 合成 16 單 desk | Regret（越低越好） | 0.0549 | 0.0790 | +0.0241 |
| 合成 16 單 desk | Book 總成本高於理想（dollar-weighted，越低越好） | +40.4% | +58.0% | +17.6pp |
| 合成 16 單 desk | 平均單成本高於其理想（order-weighted，越低越好） | +46.5% | +44.1% | −2.4pp |

表注：第一列 95% CI 分別為 RLOO [0.0516, 0.0581]、GRPO [0.0589, 0.0992]；第二列 95% CI 為 [+38.9, +41.8] 與 [+48.0, +66.6]。原文另以 paired bootstrap 報「總成本上升 12.7%（95% CI 4.6 - 19.6%）」，與表中「高於理想」的百分點差是**不同口徑**，兩者不可互換。同表另載 Dr. GRPO regret 0.0570 [0.0498, 0.0643]，及「比另一方法更好的單數」RLOO 5 單、GRPO 11 單。

**表 B — urgency-aware（模型能服務每一單）**

| 數據集/市場 | Metric | 前SOTA（基線＝RLOO） | 本方法（GRPO） | Δ |
|---|---|---|---|---|
| 合成 16 單 desk（φ_κ） | Regret（越低越好） | 0.0278 | 0.0269 | −0.0009 |

表注：CI 分別為 [0.0254, 0.0302] 與 [0.0243, 0.0296]，統計上不可區分；desk 最優 0.0245、GRPO 極限預測 0.0243。此列 Δ 的負號**不可**讀成「GRPO 更好」，只能讀成「在可完全服務時歸一化無害」（Prop. 3）。

**表 C — 逐單歸因（clock-only，原文 Table 3）**

| 訂單 | Metric | 前SOTA（RLOO） | 本方法（GRPO） | Δ |
|---|---|---|---|---|
| Order 14（urgency 6.5，佔 book 成本 17%） | 成本高於理想 | +52% | +127% | +75pp |
| Order 12（urgency 5.0，15%） | 成本高於理想 | +29% | +83% | +54pp |
| Order 13（urgency 2.9，18%） | 成本高於理想 | +11% | +34% | +23pp |

**表 D — 換一個目標函數，排名反轉**

| 數據集/市場 | Metric | 前SOTA（RLOO） | 本方法（GRPO） | Δ |
|---|---|---|---|---|
| 合成 16 單 desk | Volatility-adjusted regret（越低越好） | 2.81 | 2.39 | −0.42 |

表注：GRPO 極限 2.51 優於 desk 最優 2.74（原文 Table 4）。此列證明 GRPO 在一個 desk 從未選擇的目標上表現更好。

**表 E — 理論穩態 vs oracle**

| 數據集/市場 | Metric | 前SOTA（參考＝desk optimum θ*_true） | 本方法（GRPO 極限預測值） | Δ |
|---|---|---|---|---|
| 合成 16 單 desk（φ₁） | Regret（越低越好） | 0.0515 | 0.0608 | +0.0093 |

表注：此列「前SOTA」是 oracle 參考點而非外部基線；原文據此給出「GRPO 極限比 desk 最優差 18%」。

**解讀：哪些 Δ 是真 capability、哪些不是**

1. **urgency-aware 下效應消失是本篇最強的內部對照**。同一套 code、同一個 GRPO，只要模型看得到 κ，效應就消失——所以第一表 Δ 欄所示差異的來源是「模型被迫妥協」×「歸一化抹掉尺度」，不是 GRPO 作為 optimizer 的普遍缺陷。
2. **trained GRPO 的 0.0790 不能全部歸因於穩態偏差**。精確穩態是 0.0608；作者明說 trained GRPO 在最緊急單上 overshoot，這是 training dynamics，固定點分析不建模。此外 G=16 的有限 group 穩態點距大 G 極限僅 2×10⁻⁴（regret 0.0609），G=4 也只移 0.0062——所以該差距不是 finite-group bias。
3. **逐單方向可信，幅度不可直接外推**。相關性 0.998（去三大輸家 0.993）說明「誰付錢」判斷很準；但幅度上，贏家實際是預測的 1.1 - 1.25 倍，三個輸家是 1.8 - 2.1 倍——作者明說 trained GRPO 在最緊急單上 overshoot。
4. **價格噪聲進來後效應不顯著**。精確預測 +2.6%，訓練 +2.1%（[-1.1, 5.5]，10 seeds、3,000 steps）。這是全篇最關鍵的外部效度邊界：不能說「實盤無效應」，只能說「在此噪聲水平下量不到」。
5. **成本口徑要分開**。逐單與 book 表中「高於理想」的百分數是相對各單（或 book）理想 Almgren-Chriss 成本；而「總成本上升 12.7%（95% CI 4.6 - 19.6%）」是 trained GRPO 相對 RLOO 的 total execution cost 增幅，與前者不同口徑、不可互換。所有成本仍是模型單位，不是美元、不是 bp；任何換算成金額的動作，所讀文本不支持。
6. **沒有樣本外**。整本書是合成的，所讀文本未見 train/test 分割，因此不存在前瞻偏差，但也不存在「這策略能不能賺錢」的證據。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations（可定位）

- **規則形式**：desk 的規則是預計算排程（pre-computed schedule），不是自適應執行；作者明說這是讓問題可精確求解的原因，自適應需要模擬 ground truth（Appendix I）。
- **衝擊模型**：用線性臨時衝擊，而非 transient impact [16]；並用均值-方差 surrogate，所以成本是**模型單位**的風險調整成本，不是美元（Appendix I）。
- **書的規模**：16 張**合成**訂單；絕對成本水平反映一個刻意受限的 desk 模型（Appendix I）。
- **理論 vs 訓練**：理論捕捉「誰付錢」，但 trained GRPO 在最緊急訂單上超過預測穩態點，這是固定點分析不建模的 training-dynamics 效應（Appendix I；§5 Finding 1）。
- **省略項**：GRPO 的 clipping 與 KL 項被省略（§2.3、Appendix I）。
- **pass/fail 結論範圍**：只覆蓋作者能穩定訓練的 pass rate（Appendix I）。
- **headline 用無噪聲 reward**：主要數字在無價格噪聲設定下；有噪聲版本另有 10 seeds / 3,000 steps 的結果（§6 Limitations、Appendix K）。

### 6.2 推斷的隱含假設（本頁推斷，非作者自述）

- **四階矩存在**：Prop. 2 要求 reward 與 score 的有限四階矩；Gaussian policy 下成立。真實厚尾成本分布下 ŝ_i 不穩，1/σ_i 權重可能被單一極端 rollout 主導——此為本頁推斷，未在原文測試。
- **單一 desk、單一 policy、單期**：整篇是一本書一個 policy 的一次性收斂分析；多 desk 共享訓練、或多期再平衡下的權重交互，所讀文本未見。
- **噪聲不顯著 ≠ 效應不存在**：+2.1%（[-1.1, 5.5]）只說明在此噪聲量級與此 book 下置信區間跨零；不能反推「實盤因此無此問題」。
- **G=4 量不到 ≠ 小 group 無偏**：作者說種子噪音超過預測效應；本頁認為這是「檢測功率不足」，不是「效應消失」。
- **合成 book 的 survivorship 問題不適用**：這裡沒有真實標的池，所以不存在倖存者偏差；但反過來，**參數分布是研究者選的**（U[0.5,2]、U[0.1,0.6] 等），κ 與 σ_r 的離散度直接決定效應大小，這是比 survivorship 更實質的外部效度風險。
- **與真實微結構的落差**：無永久衝擊、無佇列位置、無部分成交、無延遲、無手續費；任何一項都可能改變 σ_i 的相對結構，而 σ_i 的離散度正是本效應的油門。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| RLOO [8, 1] | leave-one-out baseline，等權美元加權；本文的 unbiased 對照 | 是 | 本文主基線 |
| Dr. GRPO [10] | 去掉 z-score 分母、保留 mean-centering | 是 | 本文基線之一，clock-only regret 0.0570，接近 RLOO |
| REINFORCE++ [7] book-level normalization | 整本書共用一個 σ，保留相對尺度 | 是 | 本文的「關掉效應」開關，regret 0.0562，貼近 RLOO |
| 顯式 1/σ_i 加權 RLOO（凍結於 θ*_GRPO） | 把隱式權重做成顯式 | 是 | regret 0.0658，落在 GRPO 極限 0.0608 附近，「打開效應」 |
| 逆波動率／risk parity [11]、vol targeting [13] | 組合配置層的同構概念 | 是 | 概念對照，非 RL 方法 |
| Almgren-Chriss 解析解 [2] | 給定 κ 的最優排程 | 是 | 本文的 oracle，不是學習方法 |
| Nevmyvaka et al. [15]、RL-AC [6] | 問「RL 能否贏 AC」 | 部分 | 問題相反：本文拿 AC 當量尺去量 estimator |

🎤 **Interview Tip**

- **正確答**：「GRPO 的 per-instance z-score 在異質 reward scale 下等於隱式逆波動率加權，穩態點不對應任何成本函數。在執行 desk 上，它讓每單一票，犧牲 dollar-weighted 目標下的大單；但同一份結果顯示它在 order-weighted 與 volatility-adjusted 指標上更好——所以癥結是 objective 被 optimizer 默認選掉了，不是演算法好壞。」
- **錯答**：「GRPO normalize 後訓練更穩、所以全面更好。」——把「降低估計變異數」與「目標被移動」混為一談；原文 Appendix Figure 3 正是說 GRPO 的更新對**它自己的**目標最不噪，但那個目標不是 desk 的。

### 7.1 可證偽預測（本頁提出，非原文結論）

1. **離散度單調性**：若構造一系列 book，逐步壓縮各單成本波動的離散度（從 55 倍往 1 倍收），GRPO − RLOO 的 book 成本差應單調趨零；pass/fail verifier 的權重差 ≤ 3.2×（原文）對應的效應應接近零。檢驗窗口：2027-06 前用公開執行 benchmark 重跑。
2. **group size 高原**：若 G 從 16 再往上加，穩態 regret 應停在 0.0608 附近（原文 G=16 距大 G 極限 2×10⁻⁴、G=4 移 0.0062）；若觀察到隨 G 單調下降，則「訓練 overshoot 是 dynamics 而非 finite-group bias」的解釋需修正。
3. **真實訂單簿的稀釋假設**：在含價格噪聲的歷史訂單簿上，若效應仍落在 +2.1% 附近且 CI 跨零，則支持「噪聲主導時效應不可測」；若在緊急子書（高 κ 分位）上仍顯著為正，則效應在 dollar-weighted 口徑下可外推。

## §8 · For the Reader

- **因子研究員**：你對 reward 做的任何 normalization 都是一次 portfolio weighting。先畫出 training book 的 σ_i 分布；若離散度大且你的目標是金額加權，per-instance z-score 就是錯的默認值。
- **高頻執行**：若一個 policy 服務整張 order book，先算各單的 κ 分布。離散度大（本文 0.27 到 6.5、成本波動差 55 倍）就別用 per-instance 歸一化；改用 RLOO／Dr. GRPO，或 book-level 歸一化一次。
- **組合配置**：把 GRPO 的隱式 1/σ_i 權重與你的 risk parity 放同一張表看——兩者是同一個數學物件在不同層級出現；client-level 執行品質報告本來就偏 order-weighted，這不是錯，但要說出來。
- **LLM-agent / RL 策略**：graded reward（backtest P&L、分級評分）下效應可能更嚴重；pass/fail verifier 下作者明說只是 hypothesis、不是結果，別當結論引用。
- **研究學生**：這篇是「用可解析環境量 estimator bias」的方法論範本——找一個 true objective 閉式的玩具世界，把不可測的偏誤變成可歸因的量。注意它的代價：所有 realism 都被換掉了，結論只在那個角落成立。

## References

- Tiwari, N. *One Order, One Vote: How GRPO's Reward Normalization Reweights an Execution Desk, Measured Exactly.* Agenthon 2026, arXiv:2612.09851v1 [q-fin.TR], 2026-12-06.
- [2] Almgren, R. & Chriss, N. *Optimal execution of portfolio transactions.* Journal of Risk 3(2), 2000.（本文的量尺）
- [18] Shao, Z. et al. *DeepSeekMath.* arXiv:2402.03300, 2024.（GRPO 原始出處）
- [10] Liu, Z. et al. *Understanding R1-Zero-like training: A critical perspective.* arXiv:2503.20783, 2025.（Dr. GRPO；normalization 偏誤的先前提案）
- [14] Mroueh, Y. *RL with verifiable rewards: GRPO's effective loss, dynamics, and success amplification.* arXiv:2503.06639, 2025.（bias 的另一條線索）
- [7] Hu, J. et al. *REINFORCE++: Stabilizing critic-free policy optimization with global advantage normalization.* arXiv:2501.03262, 2025.（book-level 歸一化對照）
- [8] Kool, W. et al. *Buy 4 REINFORCE samples, get a baseline for free!* ICLR Workshop, 2019. / [1] Ahmadian, A. et al. ACL, 2024.（RLOO）
- [11] Maillard, S., Roncalli, T. & Teïletche, J. *The properties of equally weighted risk contribution portfolios.* JPM 36(4), 2010. / [13] Moreira, A. & Muir, A. *Volatility-managed portfolios.* JF 72(4), 2017.（逆波動率／risk parity 對照）
- [15] Nevmyvaka, Y., Feng, Y. & Kearns, M. ICML, 2006. / [6] Hendricks, D. & Wilcox, D. IEEE CIFEr, 2014. / [16] Obizhaeva, A. & Wang, J. JFM 16(1), 2013.（執行 RL 與 transient impact 的 lineage）
- [17] Perold, A. F. *The implementation shortfall.* JPM 14(3), 1988.（dollar-weighted 目標的來源）
- [5] Hambly, B., Xu, R. & Yang, H. *Recent advances in RL in finance.* Mathematical Finance 33(3), 2023. / [9] Liu, Z. et al. *Fin-R1.* arXiv:2503.16252, 2025.（金融 RL 與 GRPO 實務脈絡）
- 來源連結：<https://arxiv.org/abs/2612.09851v1>