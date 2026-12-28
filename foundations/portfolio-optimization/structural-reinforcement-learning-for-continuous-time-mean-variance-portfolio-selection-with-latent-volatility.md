<!-- ontology-5axis data=量价表格 horizon=高频日内 paradigm=强化学习 alpha=组合执行优化 autonomy=人机协同可解释 -->

# Structural Reinforcement 解構（Structural Reinforcement）

> **來源發布**：2026-12-22 · （無 venue） · arXiv [2612.36300](https://arxiv.org/abs/2612.36300)
> **arXiv 原文**：[Structural Reinforcement Learning for Continuous-Time Mean-Variance Portfolio Selection with Latent Volatility](https://arxiv.org/abs/2612.36300v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：量价表格 × 高频日内 × 强化学习 × 组合执行优化 × 人机协同可解释。解的 prior gap 不是「RL 收斂不夠快」，而是**當波動率是 latent、你用 realized variation 去替代它時，martingale orthogonality 的估計方程極限根會被推偏**——連固定策略的 policy evaluation 都不一致，後面所有 policy improvement 都建立在一個被平移的 root 上（原文 Abstract、§1、§4.1）。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `高频日内` | `强化学习` | `组合执行优化` | `人机协同可解释` |

**Status:** v0.5 — 基於arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** ①在連續時間 mean–variance 的 martingale 學習框架下，證明「以 RV 替代 spot variance」會讓 FMO 方程的極限根產生可解析的漸近偏差 `B_ω(ζ)`，且即使 instrument 只依賴 wealth，wealth 與 volatility 的共同衝擊也足以造出偏差。②Trick：對 instrument 做固定窗 ℓ 的移動平均 `(S_ℓH)_i` 但保留單步 value increment，使可與 `Ĵ_i` 誤差共變的成分由 1 個減為 `H_i/ℓ`，偏差被 `C e_n²/τ` 這個界控制；同時在 actor update 補上 leverage 修正項 `η B J_{xσ}`。③這打在「強化学习 × 組合執行優化」這條軸上：它把 critic 的**估計方程偏差**而非 policy 參數化當成主要矛盾，是 RL-for-portfolio 文獻裡少見的「先修計量再談策略」路線。④關鍵實證：固定策略評估中，真值 `(-1, 0)` 下未平滑極限根為 `(-0.2389, 0.0467)`，而 `N_n=k_n=256` 時 SFMO 為 `-0.9639`、FML 為 `-0.9715`（原文 §5.1 Table 1）；七資產滾動樣本外（2021–2025）有／無交易成本下結構法在五個資產上排第一或併列第一（原文 §6）。

**X-Ray.** 這篇的價值不在 Sharpe 數字，而在於它指出了 continuous-time RL 在本軸上的一個結構性病灶：policy evaluation 的 moment 條件一旦用 plug-in 的 `σ̂` 建構，誤差不是 `o(·)` 而是會改變估計方程的**極限根**，且這個偏差隨著觀測網格變細不會消失（原文 Table 1 顯示未平滑估計由 `-0.2718` 收到 `-0.2424`、趨近 `-0.2389` 而非真值 `-1`）。它借的是高頻計量那條 lineage 的招（"filter the inputs to the weights while keeping the observed increments"，引 Abdulle et al. 2022、Garegnani and Zanoni 2023），把難題從「更好的 policy class」搬到「更好的 estimating equation」。它打不開的 envelope 很明確：一維風險資產、單一隨機波動因子、log-OU 為模擬基準、`ξ̂`（diffusion 與 correlation 係數）必須先估好並固定且接近真值、Theorem 4.4 的 SVPI/SVAC joint convergence 是 local（Theorem 3.1 全觀測精確策略迭代另有單調收斂），且實證 β 對比同時改了波動率模型與 critic 準則，無法把增益單獨歸因於 bias 修正。對量化讀者的意義是負面的好訊號：很多「RL 打敗 baseline」的差距，可能來自 critic 方程的病而非 alpha 本身。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 改動 | 前作／對照 | 本文做法 | 為什麼關鍵 |
|---|---|---|---|
| 狀態資訊 | Wang and Zhou (2020)、Jia and Zhou (2022b) 的常係數／constant-volatility 設定 | 只觀測價格，用 trailing block 的 RV per unit time 造 `σ̂_i²`（式 19），且 `σ̂` 同時進入評價式與生成財富的策略 | 波動率不再是外生常數，「同一個價格序列既用來估風險、又用選倉位、又用來評估策略」（§1） |
| Critic 方程 | Jia and Zhou (2022a) 的 MO/ML，instrument 用當期值 | SFMO：`(S_ℓH)_i = (1/ℓ)Σ_{j=0}^{ℓ-1} H_{i-j}`，保留單步 `ΔM̂_{i+1}` | 把可與估計誤差共變的成分縮到 `H_i/ℓ`，使偏差由 `O(1)` 收到 `C e_n²/τ` |
| Actor / 乘子 | 固定乘子 w、線性 mean 約束處理 | actor update 引入 leverage 修正（式 31 的 `σ̂η̂B̂Ĵ_{xσ}∇_φ m̂_1`）；w 以批次終端均值做投影更新（式 26） | 波幅與報酬相關時，最優均值持倉本身含 `η B F_σ` 項（式 10），漏掉它等於改了一個 Hamiltonian 分量 |

### 1.2 ⚡ Eureka 一句話 trick + 直覺

**把 instrument 做固定窗移動平均，但不要去平滑「價值增量」。** 直覺：`ΔM̂_{i+1}` 的誤差來自 `Ĵ_i` 與 `Ĵ_{i+1}`，而給定 `F_{t_{i-1}}` 的歷史後，`(S_ℓH)_i` 中只有 `H_i/ℓ` 那一項與 `Ĵ_i` 的病態部分共變——所以平滑 instrument 等於把「自己製造出來並咬回自己」的共變係數乘上 `1/ℓ`，而 equation 的 population limit 仍然是一個合法的 martingale orthogonality（只是對 `A_τζ` 的窗平均），因此根會回到 `π` 的真值附近，而非被推偏。

### 1.3 信息流

```
1-min log 報酬 Δ_n ──► block RV (式19) ──► σ̂_i ─┬─► r̂_{b,i} (式28, entropy-regularized reward)
                                                 │
price grid ─► 抽樣 π_m(·|t_i, X_i, σ̂_i; w) ─► X_{b,i+1} = X_{b,i} + U_{b,i} R_{b,i+1}
                                                 │
H_j = ∇_ψ Ĵ_j ──► S_ℓ 平均 (ℓ=⌈N_n/2⌉) ─► Z_i^n (式29) ─┐
                                                          ├─► m̂(ψ,ξ̂) (式30) ─► ψ_{m+1}  [SFMO 或 FML]
ΔM̂_{i+1} = Ĵ_{i+1} − Ĵ_i + h_i r̂_i (式20) ───────────────┘        │
                                                                    ├─► SVPI: φ_{m+1}=ψ_{m+1}, 用式(14) 更新 K,V
                                                                    └─► SVAC: g_i (式31, leverage 修正) ─► φ_{m+1}
每 D 批：\overline{X}_{T,m} ──► w_{k+1} = Π_W[w_k − γ_w(批次均值 − z)] (式26) ──► 回饋到 π_m 與 h(x;w)
```

## §2 · 數學層

📌 **Napkin Formula**（Theorem 4.1 的偏差 + Theorem 4.2 的界，兩式一體）：

```
B_ω(ζ) = E∫_0^T σ_t J^ψ_σ { (η B m_1^π / 2)·ζ_x + ( B²/(6σ_t²) − ω/2 )·σ_t ζ_σ } dt ,   ω = lim (k_n h_n)^{-1}   (21)
sup_ψ ‖ FMO_n^ψ(S_ℓ H) − M_τ^ψ(ζ) ‖ ≤ C e_n² / τ ,      e_n = N_n^{-1/2} + k_n^{-1/2}                    (22)
```

**直覺 2–3 句**：`B_ω` 的三個來源被原文明確分開——共同衝擊（`η B m_1^π ζ_x/2`）、block 內平均（`B²/(6σ_t²)`）、離散價格抽樣（`−ω/2`）。第一項即使在 instrument 只看 wealth（`ζ_σ = 0`）時也非零，這正是「固定策略也會評錯」的根。平滑後目標方程換成 `M_τ^ψ(ζ) = M_0^ψ(A_τζ)`，且因為 `M^π` 是 martingale，`M_τ^π(ζ) = 0` 仍對任何 `0 < τ ≤ T` 成立，所以換窗不是換題目。

**loss / 訓練細節**：兩條 critic 路徑——SFMO 直接解 `m̂(ψ,ξ̂) = 0`（式 30）的經驗矩條件；FML 是 `τ=T`、`H_0 = ∇_ψĴ_0^ψ` 時由交換求和得到（原文 §4.2），一階條件等同 full-window SFMO，因此 FML 是 SFMO 在 `τ=T` 的特例。複雜度方面，原文未給出計算複雜度的顯式分析；`ℓ=⌈N_n/2⌉` 下若用滾動和則攤銷複雜度可為常數級（**本頁推斷**，原文未披露）。式 (24) 給 asymptotic normality：`√N(ψ̂ − ψ_{n,τ})` 極限常態，`N_n ≍ k_n ≍ √n` 時 population error 為 `O(n^{-1/2})`，故 `N = o(n)` 便足以中心化在 `ψ_0`。

## §2.5 · 帶數字走一遍（Worked Example）

> **以下為示意走查**，數字全部逐字取自原文 §5.1 / Table 1 的固定策略設定，計算是為了讓機制可手算，**不是**本頁新增實證。

1. **設定**（原文 §5.1）：`r = ρ = 0`、`w = z = x_0 = 1`，固定策略 `π_t = N(a/σ_t, q/σ_t²)` 且 `a = 0.05`、`q = 0.0025`；待估真值 `(α, β) = (-1, 0)`。instrument 取 value gradient。
2. **看不同網格的未平滑估計**：`N_n=k_n=32` → `α̂ = -0.2718`；`64` → `-0.2567`；`128` → `-0.2493`；`256` → `-0.2424`。原文給出這些值趨近的極限根是 `(-0.2389, 0.0467)`。手算結論：**細化網格不解決問題**，序列是收斂到一個不等於 `-1` 的點（是漸近偏差，不是有限樣本噪音）。
3. **換 instrument**：同一 `32` 格，`SFMO` 給 `α̂ = -0.8049`、`FML` 給 `-0.8366`——兩者都已經比 `-0.2718` 更靠近真值 `-1`，而 `FML` 是 `τ=T` 的 SFMO 特例，因此粗糙網格上全域平滑比半窗平滑略準；到 `256` 格時兩者分別是 `-0.9639` 與 `-0.9715`，差距縮小。
4. **機制手算**：`(S_ℓH)_i = (1/ℓ)Σ_{j=0}^{ℓ-1} H_{i-j}`。給定 `F_{t_{i-1}}`，只有 `H_i`（權重 `1/ℓ`）與 `Ĵ_i` 的估計誤差共變 ⇒ 偏差項 ≈ `(1/ℓ) ×` 原始共變量。原文預設 `ℓ = ⌈N_n/2⌉`，即把係數壓到約半格窗分之一（以 `N_n = 32` 為例 `ℓ = 16`）。
5. **代價是什麼**：Theorem 4.2 的界是 `C e_n²/τ`，所以 τ 越大（越平滑）界越緊，但 population target `M_τ^ψ` 也隨 τ 改變——**這不是免費的偏差-方差權衡**，而是換了一個方程。經驗上原文 §5.1 報的是：半窗 SFMO 相比 FML 的 empirical variance 對 `α̂` 低 `20.0% – 26.7%`、對 `β̂` 低 `11.6% – 14.5%`，且在四個網格上兩個係數的 RMSE 都更小——**這是有限樣本結論，不是定理**。
6. **覆蓋率檢查**：`N_n=k_n=32` 時 SFMO 為 `88.1`%、FML 為 `91.6`%；`256` 時為 `93.4`% 與 `93.2`%（原文 Table 1 的 Coverage 欄）。方向：平滑修的是偏差，不是把 variance 也順手修掉。

## §3 · 數據層

- **模擬**：log-OU（Example 3.1），`κ=3`、`ν=2`、`Y_0 = Ȳ = log(0.15)`、`λ_E = 0.005`、`λ_R = 0`；除另述外 `T = 1/12`、`η = -0.5`（§5）。
- **固定策略評估實驗**：`1,000` 次獨立複製、每次 `500` 條路徑；網格 `N_n = k_n` 取 `32 / 64 / 128 / 256`；預設 `ℓ = ⌈N_n/2⌉`；另有 presample returns 提供初始 `σ̂`（§4.1、§5.1）。
- **樣本外組合模擬**：`x_0 = 1`、`z = 1.20^{21/252}`；`β_0 ∈ {-5,-3,-1,0,1,3,5}` × `β_1 ∈ {0.10,0.20,0.40}` 共 `21` 組設計；每設計 `50` 次獨立重複，訓練 `23` 個月價格、條件於訓練末端狀態生成 `20` 條獨立一個月路徑、每條路徑 `50` 條財富路徑；spot vol 為最近 `60` 條一分鐘 log 報酬的 annualized RV 開根號（一年 `252` 日 × `390` 分鐘）；開盤用前一日最後一小時（§5.2）。Y 在 drift 與 diffusion 中截斷於 `Ȳ ± 6ν/√(2κ)`。
- **成本假設**：turnover 手續費 `0` 與 `5` basis points；KL projection 用 `w_m = 2z` 並對調整幅度最優化（式 32）。
- **實證**：七個資產（AAPL、AMZN、DIA、IWM、MSFT、QQQ、SPY），期間 **From January 2021 through December 2025**，每月用前 `23` 個月重估政策，spot vol 用最近一個完整交易小時的一分鐘 log 報酬；每資產每個學習法 `50` 個帳戶共用同一條價格路徑（§6）。
- **容量／流動性**：所讀文本未見資金規模、ADV 限制或市場衝擊模型；僅有固定 bp 的 turnover 費用與「每標的 50 個共用價格路徑的帳戶」這一並行設定。市場衝擊與容量假設 → **未披露**。

## §4 · 代碼層

| Repo | Checkpoint | License | 複現難度 | 數據可得性 |
|---|---|---|---|---|
| TBD（所讀文本未見 repo 連結或補充碼包） | TBD（未披露） | TBD（未披露） | 中高（**本頁推斷**）：需要 SDE 模擬器、SVPI/SVAC 兩套 critic＋batch 乘子更新、以及 KL projection 的內層最優化 | 模擬端完全可自造；實證端為公開 ETF／美股一分鐘資料，但原文未列具體供應商與清洗規則（未披露） |

原文只提到 "The three constant-volatility benchmarks adapt the code of Wang and Zhou (2020) ... and Jia and Zhou (2022b) ..."（§5.2），即 baseline 是改編既有實作；本文自身的實作未見公開說明。補充材料在本頁輸入中未提取（"The supplement contains additional assumptions, proofs, and numerical results."），Figure 1 亦未提取，**圖表待核**。

## §5 · 評測 / Benchmark

> **欄位語義**：`前SOTA` 欄一律填原文的**對照基線**數值（原文未以 SOTA 稱呼任何基線，包含 EMV、CVAC-MO、CVAC-ML、Classical MV、以及未平滑 plug-in）；`Δ = 本方法 − 前SOTA`。Annualized Sharpe ratio 無單位，不標 pp；`α̂` 列因真值為 `-1`，**Δ 為負才是往真值靠**，已於列內註明。

| 數據集／市場 | Metric | 前SOTA（基線） | 本方法 | Δ |
|---|---|---|---|---|
| 固定策略評估，`N_n=k_n=256`（Table 1） | `α̂`（真值 `-1`） | Unsmoothed `-0.2424` | SFMO `-0.9639` | -0.7215（越負越靠近真值） |
| 固定策略評估，`N_n=k_n=256`（Table 1） | `α̂`（真值 `-1`） | Unsmoothed `-0.2424` | FML `-0.9715` | -0.7291（越負越靠近真值） |
| 固定策略評估，`N_n=k_n=32`（Table 1） | `α̂`（真值 `-1`） | Unsmoothed `-0.2718` | SFMO `-0.8049` | -0.5331（越負越靠近真值） |
| 模擬 `β_0=-5, β_1=0.10`，policy sampling `0 bp`（Table 2） | Annualized Sharpe | EMV `0.60` | SVAC-FML `3.07` | +2.47 |
| 同上（Table 2） | Annualized Sharpe | CVAC-MO `0.91` | SVAC-FML `3.07` | +2.16 |
| 模擬 `β_0=-1, β_1=0.10`，policy sampling `0 bp`（Table 2） | Annualized Sharpe | EMV `0.01` | SVPI-FML `0.81` | +0.80 |
| 同上（Table 2） | Annualized Sharpe | CVAC-MO `0.25` | SVPI-FML `0.81` | +0.56 |
| 模擬 `β_0=-5, β_1=0.10`，KL projection `5 bp`（Table 3） | Annualized Sharpe | EMV `0.05` | SVPI-SFMO `2.19` | +2.14 |
| 模擬 `β_0=3, β_1=0.40`，KL projection `5 bp`（Table 3） | Annualized Sharpe | CVAC-MO `0.28` | SVPI-FML `1.94` | +1.66 |
| AAPL，policy sampling `0 bp`（Table 5） | Annualized Sharpe | EMV `0.01` | SVPI-FML `0.72` | +0.71 |
| AAPL，KL projection `5 bp`（Table 6） | Annualized Sharpe | Classical MV `0.30` | SVPI-SFMO `0.59` | +0.29 |
| IWM，policy sampling `0 bp`（Table 5） | Annualized Sharpe | Classical MV `-0.55` | SVPI-SFMO `-0.34` | +0.21 |
| SPY，KL projection `5 bp`（Table 6） | Annualized Sharpe | EMV `-0.09` | SVAC-SFMO `0.61` | +0.70 |
| **DIA，KL projection `5 bp`（Table 6）— 失效格** | Annualized Sharpe | Classical MV `-0.09` | SVPI-FML `-0.33` | -0.24 |
| **IWM，KL projection `5 bp`（Table 6）— 失效格** | Annualized Sharpe | CVAC-MO `0.03` | SVPI-FML `-0.09` | -0.12 |

**解讀——哪部分是真 capability，哪部分是別的東西：**

- **真正被隔離出來的 capability 在 §5.1**：policy 固定、multiplier 固定、`r = ρ = 0`，唯一動的是 instrument 平滑。未平滑估計往 `-0.2389` 收、平滑往 `-1` 收，這裡沒有任何策略學習、沒有任何波動率擇時，是乾淨的 capability 證據。
- **Table 2／3 的 SR 差距不是乾淨的歸因**：如原文 §5.2 自述，結構法「estimate volatility for both learning and trading」，而對照的 EMV／CVAC 是 constant-volatility learners。所以 SR 的 Δ 至少混合了 (a) critic 方程偏差修正、(b) leverage 修正的 actor 方向、(c) 直接用 RV 做波動率擇時。原文 §5.3 把 (b) 單獨拆出來（Table 4，見下），(a) 只在 §5.1 以 coefficient 形式拆出來；**(a)+(c) 的聯合分解在滾動樣本外並未做**——這是本頁最需要保留的懷疑。
- **「rank first or tie for first」的措辭要打折**：原文說結構法在 policy sampling 的 `20 of 21` 設計、KL projection `5 bp` 全部 `21` 設計中排第一或併列第一（Table 2／3），以及七資產中五個資產排第一或併列第一（Table 5／6）。但排名不等於絕對表現：Table 2 中 `β_0 = -1, β_1 = 0.10` 的 True state and parameters 為 `1.21`，最好的結構法 SVAC-SFMO 只有 `1.04`；`β_0 = 3, β_1 = 0.10` 真狀態 `2.51`，SVPI-FML 為 `1.86`——**在部分設計上學習法仍落後於 oracle 真狀態**，只是大幅領先常波動率基線。
- **乘子／均值約束的貼合度反而是弱點**：原文報「Averaged over designs, |E[X_T] − z| ranges across structural methods from 67 to 70 bp and from 354 to 355 bp, respectively.」——第二個區間若對應 KL projection 情境，意味著均值目標偏離達數百 bp，這與 Theorem 4.4(ii) 的 `q^{2K}` 衰減敘事之間有張力（是 `q` 慢、還是批次變異數主導？原文未在可讀文本中拆解，**待核**）。
- **成本**：只有 `0` 與 `5 bp` 兩檔，且 `5 bp` 只在 KL projection 情境；policy sampling 情境未加費（原文 §5.2 明說 "without fees"）。所以「有交易成本下仍勝」這個 claim 僅限 `5 bp` 檔位。
- **樣本外**：實證是滾動重估（每月、前 `23` 個月），2021–2025，無前瞻資訊的設計是乾淨的；但七個標的皆為美國大型股／寬基 ETF，見 §6.2。

**Leverage 修正的獨立檢驗（Table 4，原文 §5.3）**：`T = 42/252 = 1/6`、`z = 1.20^T`、`(β_0, β_1) = (5, 0.4)`、`η ∈ {0, -0.4, -0.8}`，`50` 對獨立樣本、`20,000` 對 bootstrap。`η = 0` 時四個結構法的中位 `SR − SR_MF` 皆為 `0.000`（置信區間上界 `0.001` 或 `0.000`）；`η = -0.8` 時 SVPI 為 `0.170 – 0.177`、SVAC 為 `0.236 – 0.264`。**這是全篇最像「機制檢驗」的實驗**：gain 隨負相關強度單調上升，且在 `η = 0` 歸零，與式 (10) 的 `η B F_σ` 項符號一致。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations（可定位）

- **Theorem 4.4 的 joint convergence（SVPI/SVAC）是 local**：其標題即 "Local convergence of SVPI and SVAC"，條件包含「參數球 `\mathcal{B}` 足夠小、`ξ̂` 足夠接近 `ξ_*`、足夠細的網格」（§4.3）。Theorem 3.1 在完全觀測下的 exact policy iteration 則給出 `J^{π_n}↑J*`、`F_n↓F`、`G_n↑G` 的全域單調收斂，不在本條 local 範圍。
- **`ξ̂` 是固定的外生輸入**："The diffusion and correlation estimates `ξ̂` remain fixed during training."（§4.3）——即 `ν`、`η` 需先估好，且 Theorem 4.4 的界含 `‖ξ̂ − ξ_*‖²`。
- **中間策略可被誤設**："For intermediate policies, the family may be misspecified."（§4.3）
- **識別需要 `Γ_F ≻ 0` 與 `G_π(ψ_0) ≻ 0`**（式 25、§4.2）、`a_0 > 0`（Proposition 3.1、§4.3）、`0 < γ_w a_0 < 2`。
- **窗長下界**：τ 必須落在 `[τ_0, T]`、`τ_0 > 0`，誤差界含 `e_n²/τ`（Theorem 4.2），無法覆蓋 τ→0 的極端。
- **模擬端的正則化**：`Y` 截斷於 `Ȳ ± 6ν/√(2κ)` 以限制極端報酬（§5.2，作者明述）。
- **模型範圍**：單一風險資產、一維 `(W, B)`、常數 `r`（§2.1）；理論與模擬主體為 log-OU（Example 3.1）。
- **補充材料與 Figure 1 未提取**，其內的 additional assumptions 待核。

### 6.2 本頁推斷的隱含假設（**非論文自述**）

- **regime 依賴**：`σ̂` 來自 trailing RV（`60` 條一分鐘報酬；開盤用前一日最後一小時），這是一個極短窗估計。若波動率存在跳躍或 regimes，`ξ̂` 固定假設（§4.3）會失準，而 Theorem 4.4 只給 `‖ξ̂ − ξ_*‖²` 的一階界，沒告訴你失準後 policy 會漂到哪裡。**本頁推斷**。
- **容量**：完全未披露資金規模，也沒有市場衝擊模型；只有固定 `5 bp` turnover 費。對一分鐘、`60` 條報酬窗、單一資產的頻率，這種設定在實盤容量上高度樂觀。**本頁推斷，數據缺失**。
- **數據泄漏**：設計上 `σ̂_i` 用前一個 block `(i-1)k_n+1 … ik_n`、`(S_ℓH)_i` 只用落後值，`w` 也只用過去批次，**未見明顯前瞻泄漏**。真正要盯的是 `ξ̂` 的估計樣本與滾動評估期間是否重疊——原文只說每月用前 `23` 個月重估，`ν`、`η` 的估計窗與滾動方式**所讀文本未見，待核**。
- **Survivorship / selection**：七個標的是 AAPL、AMZN、DIA、IWM、MSFT、QQQ、SPY。這是 2021–2025 事後仍存活且在場的大型股／寬基 ETF，含明顯的 ex-post selection 與單一市場（美股）風險；本頁推斷存在 survivorship/selection 偏誤，且無跨市場驗證。
- **放空與限制**：policy 為無界 Gaussian `N(-K(x-w), V)`（式 13），無倉位上下界約束（`I=(0,∞)` 為預設），實務上需要借券、保證金與漲跌幅限制——原文未計這些成本。**本頁推斷**。
- **「邊界時段」與微結構**：`5 bp` 費用未含滑點與市場衝擊，也未區分開盤前一小時估計的品質差異。**本頁推斷**。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Wang and Zhou (2020) EMV | 常係數市場、constant volatility、Gaussian policy iteration；本文視為 baseline 並改編其程式碼 | 未披露（原文引其程式碼改編） | 原文 Table 2／3／5／6 的 baseline |
| Jia and Zhou (2022b) CVAC-MO / CVAC-ML | martingale orthogonality / martingale loss 兩種 critic、constant volatility | 未披露 | 原文 baseline，差別只在 critic 準則，與 SFMO/FML 對位 |
| Huang et al. (2026) | 有可觀測 diffusion factors 的 mean–variance learning，非 latent | 未披露 | 引用（§1） |
| Dai et al. (2026) | 有雜訊的波動率代理，policy randomization | 未披露 | 引用（§1） |
| Nguyen and Nkuize (2026) | 隨機波動下帶倉位約束的 policy iteration | 未披露 | 引用（§1） |
| Classical MV | 月度再平衡、無學習 | — | 原文 Table 5／6 的對照（在 DIA 上 Classical MV 高於 SVPI-FML；在 IWM 上 SVPI-FML 兩表均高於 Classical MV，並未打贏 SVPI-FML） |
| 高頻計量 lineage：Li and Xiu (2016)、Wang and Mykland (2014)、Abdulle et al. (2022)、Garegnani and Zanoni (2023) | 「濾波輸入權重但保留觀測增量」的估計手法 | — | 本文 trick 的思想來源 |

🎤 **Interview Tip**

- **正確答**：問「這篇的貢獻是什麼？」，不要答「提出了一個更強的 RL 選股模型」。要答：它診斷出在 latent volatility 下以 RV 替代 spot variance 會**位移** martingale 估計方程的極限根（即使是固定策略），並用「平滑 instrument、不平滑 value increment」把 root 拉回真值，且用固定窗的 martingale 性質證明換窗不改變零點；leverage 修正則是第二個獨立來源的偏差，由 Table 4 的 `η = 0` 歸零與 `η = -0.8` 增大來交叉驗證。
- **錯答**：說「他們用高頻 RV 改善了波動率估計所以 Sharpe 更高」。這在原文的設計下**無法與** critic bias 修正分離——§5.2 的比較是 structural vs constant-volatility learners，兩件事同時換了。要講 Sharpe，就必須同時指出 §5.1 才是隔離實驗、§5.3 才是 leverage 機制的隔離實驗。
- **加分答**：指出 `B_ω(ζ)` 第一項 `η B m_1^π ζ_x/2` 在 `ζ_σ = 0`（instrument 只看 wealth）時仍非零——這說明病不在「用了壞的波動率估計」而在「instrument 與 wealth 共同衝擊」的共變，所以任何「把 `σ̂` 做更準」的解法都不對症。

### 7.1 可證偽預測（帶日期）

1. **2027-06-30 前**：若結構法的主要優勢來自 leverage 修正與 critic bias 修正（而非單純 RV 擇時），則在 `η = 0` **且** `β_1` 再往下壓（原文 Table 2／3 的最小 `β_1` 為 `0.10`，未含 `β_1 = 0`）的雙重設定下，結構法對「具備同等 RV 特徵的 constant-volatility-ish baseline」的 SR 優勢應顯著收窄。若此時優勢仍維持與 `β_1 = 0.40` 相當的量級，則「機制主導」的解釋被否證，應改判為「RV 擇時主導」。
2. **2027-12-31 前**：Theorem 4.2 預測偏差由 `e_n²/τ` 控制，故若把 `ℓ` 從網格依賴的 `⌈N_n/2⌉` 改為固定「牆鐘時間窗」，未平滑極限根現象（`-0.2389` 這一類）應隨網格細化穩定地消失。若改窗後極限根仍穩定停在偏誤點，則 `B_ω` 的分解漏了項，需重審式 (21)。
3. **2027-06-30 前**：The `5 bp` 下 IWM／DIA 的結構法負 SR 格（Table 6 的 `-0.09`、`-0.33`）預測在費用升到更高檔位（例如原文未測的 `10 bp`）時會進一步惡化，且惡化幅度在 SVPI 與 SVAC 間不對稱（SVAC 因均值乘子 `w` 更新更慢而更敏感）。此為本頁推斷的假說，**尚待驗證**。

## §8 · For the Reader

- **因子／Alpha 研究員**：把這篇當成「你的 t-stat 可能是 critic 方程造出來的」的警示。檢查你自己的 learned-alpha 評估：instrument 與 value 增量是否共用同一組估計量？若是，先做 §5.1 那種 fixed-policy、單一參數的隔離實驗，再談策略。
- **高頻執行**：`60` 條一分鐘報酬的 annualized RV、開盤回退到前一日最後一小時——這是可直接搬的 `σ̂` 規格，但注意它在開盤時段的資訊延遲。若你要接實盤，先補上原文缺的滑點／衝擊模型；原文僅 `5 bp` turnover。
- **組合配置**：`w` 的批次投影更新（式 26，`0 < γ_w a_0 < 2`）是小實作但常被忽略的一環；配合式 (11) 的損失分解 `d(π;w*) = 前緣缺口 + 均值偏離罰`，這給了你一個可監控的聯合指標，比單看 SR 更適合做線上質檢。
- **LLM-agent / RL 策略研究者**：本文的 meta-lesson 是「先修 estimating equation，再改 policy class」。如果你的方法是 on-policy actor-critic 且 critic 用 plug-in 隱狀態，這篇的 `(S_ℓH)` 一階論證可移植——但**只在你保留了「平滑後仍是合法 martingale orthogonality」這個性質時**（原文靠 `M^π` 是 martingale 撐起來的），換成 non-martingale critic 不能照抄。
- **研究學生**：讀文獻鏈要分三層——(1) mean–variance RL 主線（Zhou and Li 2000 → Wang and Zhou 2020 → Jia and Zhou 2022a/b → Huang et al. 2026）；(2) 高頻估計偏差線（Foster and Nelson 1996 → Jacod and Rosenbaum 2013 → Li and Xiu 2016 → Wang and Mykland 2014）；(3) 「濾波輸入、保留增量」的橋接（Abdulle et al. 2022、Garegnani and Zanoni 2023）。本文的貢獻風格是 (2)+(3) 搬到 (1) 上，這個搬運邏輯本身就是可複用的研究範式。

## References

- Ming Cheng, Zhao Chen, Christina Dan Wang (2026). *Structural Reinforcement Learning for Continuous-Time Mean–Variance Portfolio Selection with Latent Volatility*. arXiv:2612.36300v1 [stat.ML], 22 Dec 2026. https://arxiv.org/abs/2612.36300
- 主線 lineage：Markowitz (1952)；Merton (1973)；Zhou and Li (2000)；Lim (2004)；Liu (2007)；Chacko and Viceira (2005)；Wang et al. (2020)；Wang and Zhou (2020)；Jia and Zhou (2022a, 2022b, 2023)；Jia et al. (2026)；Huang et al. (2026)；Dai et al. (2026)；Nguyen and Nkuize (2026)；Tang and Zhou (2026)；Jiao et al. (2026)；Yao and Zhu (2026)
- 高頻計量 lineage：Foster and Nelson (1996)；Jacod and Rosenbaum (2013)；Li and Xiu (2016)；Wang and Mykland (2014)；Abdulle et al. (2022)；Garegnani and Zanoni (2023)
- 波動率模型：Kim and Omberg (1996)；Kim et al. (1998)；Fleming et al. (2001, 2003)
- 來源說明：本頁依據 arXiv 可讀全文文本；Figure 1、Appendix／Supplementary Materials 未在本次輸入中提取，相關細節標為待核。