<!-- ontology-5axis data=量价表格 horizon=日频波段 paradigm=监督回归 alpha=组合执行优化 autonomy=人机协同可解释 -->

# Risk-weighted Procrustes / geometric-mean alignment transport 解構（Risk-weighted Procrustes / geometric-mean alignment transport）

> **來源發布**：2026-11-16 ·（無 venue）· arXiv [2611.20911](https://arxiv.org/abs/2611.20911)
> **arXiv 原文**：[A Second Order Transport Scheme for Dynamic Portfolio Subspaces under a Varying Risk Metric](https://arxiv.org/abs/2611.20911v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：在變動 positive definite risk metric 下，把 rolling subspace 的 exposure 搬運從「端點對齊」提升為「與 selected connection 一致的二階幾何傳輸」；針對 risk-weighted Procrustes 的一階缺陷給出 explicit defect、兩種消去法與估計誤差界，並把 transport rule 的數值精度與 target persistence 的經濟效應分開。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `日频波段` | `监督回归` | `组合执行优化` | `人机协同可解释` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。

**TL;DR:** ① 在 metric 與 subspace 同時變動時，把 risk-weighted Procrustes 的 leading local error 顯式展開成 metric deformation 與 normal covariant motion 的 skew coupling，並用 commuting metric 的 rank two 例子證明它可退化到一階全局精度。② 核心 trick 是用 geometric mean alignment（Q₀#Q₁ 先做 ambient alignment 再 polar）或 forward/backward Procrustes 對稱化，把該 h² 項對消，得到可逆、二階全局精度的 endpoint 更新。③ 對「组合执行优化」軸★：它把 basis／metric 的座標變動與 exposure 目標變動解耦，讓換手歸因不再混疊。④ 關鍵實證：48 industries 與 100 size–value 面板上，geometric mean 相對 independent local refitting 的年化 turnover 降幅為 48.06% 與 42.89%（該降幅含 target persistence），對應 CE 差 −9.37 bp 與 −117.20 bp；固定 persistence 下，geometric mean 相對 risk-weighted Procrustes 的 CE 差僅 −1.56 bp 與 0.26 bp。

**X-Ray.** 這是一篇幾何數值方法論文，不是 alpha 預測器：輸入是量價衍生的 covariance 與 rolling subspace，決策網格是 21 trading days，但真正貢獻在「connection 選擇—endpoint 投影」這段管線，屬於组合执行优化與可解釋幾何診斷。它解掉三個舊工程坑：（a）直接比較新舊 coefficient vector 會把 target 變動與 basis／metric 變動混疊；（b）principal square root whitening 保 endpoint isometry，卻不自動與 selected connection 一致——ambient 差為 Q-skew-adjoint，零條件是 [Q,Q̇]=0，但 projected 一致性看 UᵀQKU=0，rank one 恆成立；（c）varying metric 下 risk-weighted Procrustes 只有一階，且這個掉階與 metric 是否與其導數可交換無關。Envelope 講得很白：fixed rank、三階平滑路徑、uniformly positive metric、非奇異 endpoint overlap、spectral gap；成本只到 proportional cost，不含 market impact。對量化讀者，意義是把它當「exposure 搬運的數值一致性控制＋事前 defect 診斷」；若要談經濟價值，必須先固定 persistence，因為原文自己在該設定下量到的 transport rule 差異很小、且 turnover 方向不一致。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 面向 | 前作／基線 | 本文改動 | 直接後果 |
|---|---|---|---|
| 誤差分析 | Littlejohn et al. 2022 show 奇異值 basis 與 parallel transported basis 在二階以內一致；Harland 2023 develop gauge covariant approximations of induced transport through order four，其框架涵蓋 arbitrary metric compatible connection，但在 ambient parallel trivialization 之後，且需 ambient propagator；Zhang 2026 分析 second order discrete polar transport 與 spectral interpolation。 | 在 endpoint setting（僅有 consecutive metrics/frames、不先解 ambient differential equation）給出 risk-weighted Procrustes 的 explicit leading error 𝒟 = ¼(NᵀQB − BᵀQN)，並以 commuting metric 的 rank two 例子證明 sharpness（Prop. 3.8）。 | 區分「metric 與導數可交換」與「normal coupling 為零」：commutation 移除 principal square root 的 ambient discrepancy，但不保證 risk-weighted Procrustes 保二階。 |
| Endpoint 更新 | principal square root whitening 保 endpoint isometry；但它收斂到哪個 connection 取決於 projected discrepancy UᵀQKU。 | geometric mean alignment（Eq. 3.28）與 symmetric Procrustes（Eq. 3.38）兩個二階、可逆 endpoint updates。 | geometric mean 用 Q₀#Q₁ 做 ambient alignment；symmetric 版採 polar((F+Bᵀ)/2) 對消前後向 defect，額外工作 O(n²p+np²+p³)。 |
| 估計誤差 | 多數分析聚焦 discretization。 | 把 frame／connection 估計誤差與 discretization 誤差分開，給 stability bound（Thm 3.11）與 turnover perturbation bound（Cor. 3.13）。 | 可診斷 spectral gap 崩潰、endpoint overlap 奇異、connection 導數誤差；這些日期須與 smooth path 分開處理。 |

### 1.2 ⚡ Eureka

**一句話 trick：** risk-weighted Procrustes 的局部誤差不是「對齊不夠準」，而是「法向協變運動」與「法向度量形變」的 skew coupling；用 geometric mean 先做 ambient alignment，或把 forward/backward Procrustes 對稱化，就能把這個 h² 項對消。

**直覺：** 把舊 frame 用新 metric 白化再 polar，只處理了 endpoint inner product；但路徑上 metric 在形變、subspace 在轉動，兩者的法向分量會耦合出一個反對稱項 𝒟。geometric mean 沿 affine-invariant geodesic 把 metric 搬過去；symmetric Procrustes 則把 forward／backward 的誤差平均掉，讓 𝒟(t) − 𝒟(t+h) 形成 O(h) 差分。兩者都把局部誤差從 h² 推到 h³，全局從 O(h_max) 回到 O(h_max²)。

### 1.3 信息流

```text
rolling window ──> Q_t（Ledoit–Wolf + 10⁻¹⁰Iₙ）、U_t（Q-orthonormal frame）
                      │
                      ├─ local signal s_t ──> active direction／risk scaling／gross cap
                      │
carried state v_{t−1} ─┬─ RP ：U₀ 在 Q₁ 正規化 → polar → c_t
                       ├─ geo：Q₀#Q₁ → polar → c_t
                       ├─ sym：(F + Bᵀ)/2 → polar → c_t
                       └─ 基線：independent local refitting（丟棄 stored target）
                      │
                      └─ 與新 target 按 persistence 混合 → 約束 → 交易 → TO／proportional cost
```

## §2 · 數學層

📌 **Napkin Formula**

```text
P = UUᵀQ,   A_min = ½Q⁻¹Q̇
B = (I−P)Q⁻¹Q̇U,            N = (I−P)(U̇ + A_min U)
𝒟 = ¼(NᵀQB − BᵀQN),        𝒟ᵀ = −𝒟
R_RP(t+h,t) − Ψ(t+h,t) = h²𝒟(t) + O(h³)
R_geo(t+h,t) − Ψ(t+h,t) = O(h³)
```

**複雜度：** symmetric Procrustes 的額外工作為 O(n²p+np²+p³)，只需 p 維矩陣函數，避開直接評估 geometric mean 的 n 維矩陣函數；geometric mean 的 flop 計數與 wall-clock 比較，所讀文本未見（圖表／附件待核）。

**直覺：** 𝒟 只在 metric 形變的法向分量與 subspace 運動的法向分量同時非零時才不為零；常數 metric、固定 subspace、或 B=0（含固定 metric 的純量縮放）時，risk-weighted Procrustes 也回到二階。這不是 basis 對齊問題，而是 connection 選擇與 endpoint 投影的一致性問題。

**Loss／訓練細節：** 本文沒有神經網路 loss；更新是 endpoint overlap 的 polar projection。超參不是 learning rate，而是 covariance window（504）、rebalance 頻率（21）、representation rank（industry five／size–value eight）、persistence weight（primary 25 percent；grid 10／25／50／75 percent）與成本（10、15 basis points）。估計幾何誤差由 stability bound 控制，不靠 gradient descent 擬合。

## §2.5 · 帶數字走一遍（Worked Example）

> **以下全部為本頁自造的「假設／示意」數值，用來手算 𝒟 的機制，不是論文實證結果。** 論文真實數字一律在 §5。

1. **假設**在某時刻 n=3、p=2，取 Q=I₃（簡化不影響機制）、U=[e₁ e₂]，故 P=diag(1,1,0)。設對稱 metric derivative Q̇ 只有 (2,3) 與 (3,2) 分量為 0.4；frame derivative U̇ 只有 (3,1) 分量為 0.3。
2. 先算兩個法向分量：
   - Q̇U 的兩欄分別是 0 與 [0,0,0.4]ᵀ，投影不掉該 third coordinate，所以 B=(I−P)Q̇U = [[0,0],[0,0],[0,0.4]]。
   - A_min U = ½Q̇U = [[0,0],[0,0],[0,0.2]]；U̇ = [[0,0],[0,0],[0.3,0]]。
   - 因此 U̇ + A_min U = [[0,0],[0,0],[0.3,0.2]]，且 N=(I−P)(U̇ + A_min U) 保持同矩陣。
3. 組 skew coupling：
   - NᵀB = [[0,0.12],[0,0.08]]；BᵀN = [[0,0],[0.12,0.08]]。
   - NᵀB − BᵀN = [[0,0.12],[−0.12,0]]，故 𝒟 = ¼[[0,0.12],[−0.12,0]] = [[0,0.03],[−0.03,0]]，∥𝒟∥₂ = 0.03。
4. **假設**步長 h=0.1，則局部係數誤差主導項 h²𝒟 的元素量級為 0.01×0.03 = 3×10⁻⁴；若路徑長度 T=1、共 10 步，按 A.6 的 O(h_max) 累積邏輯，全局誤差主導項量級約 h∥𝒟∥ = 0.1×0.03 = 3×10⁻³（示意，忽略 O(h²) 與常數）。
5. 同一組輸入下，geometric mean 用 Q₀#Q₁ 對齊、symmetric 用 ½(F+Bᵀ) 把 𝒟(t) 與 𝒟(t+h) 差分成 O(h³)，主導項消失——這就是「同一個 endpoint 問題，換一個更新規則就把一階掉階補回來」的最小演示。

## §3 · 數據層

- **市場／頻率：** 美國 daily value-weighted portfolio returns；48 industry portfolios 與 100 portfolios（10 size × 10 book-to-market）。決策網格每 21 trading days 一次；5 與 63 observations 僅作 sensitivity。
- **樣本：** 候選樣本 2 January 1990 through 30 April 2026。按「最長不中斷可得區間」規則（依 availability、對所有方法相同），industry panel 為 9,149 observations（2 January 1990 through 30 April 2026），100 portfolio panel 為 3,774 observations（1 July 2009 through 28 June 2024）。初始 504 observations 之後，primary tests 分別為 8,645 returns／412 decisions 與 3,270 returns／156 decisions。兩 panel 期間不同，故只做 panel 內比較。
- **協議：** covariance 為 preceding 504 observations 的 Ledoit–Wolf estimate 加 10⁻¹⁰Iₙ；active direction 以 252 observations 年化 rescale 到 5% volatility；equal weight anchor＋gross exposure cap two；成本 c=0.001（industries）與 c=0.0015（size–value），按 (1−c·TO) 於持有期首日乘入。信號為 252 daily returns、ending 21 observations before decision，並做 median±4 MAD 截尾與去均值。
- **樣本外與容量：** 信號與 covariance 皆只用 decision date 之前觀察；但樣本選擇與來源檔案是 retrospective，作者明說比較 conditional on specified research panels。AUM／capacity curve／market impact：未披露（僅 proportional cost）。

## §4 · 代碼層

| 項目 | 狀態 |
|---|---|
| Repo | 所讀文本未見 |
| Checkpoint | 不適用（非學習模型）；未披露 |
| License | 論文標示 CC BY-NC-ND 4.0；代碼 license 未披露 |
| 複現難度 | 本頁推斷：中高。需 matrix geometric mean、polar decomposition、DOP853／RK4 參考解、moving block bootstrap；代碼未見 |
| 數據可得性 | Kenneth R. French Data Library 公開；原文稱 consulted November 14, 2026，實證檔案 end on April 30, 2026 |

## §5 · 評測 / Benchmark

> 本文不以 SOTA 自稱。下表「前SOTA」欄放的是**基線本身**（independent local refitting）的逐字數值；「本方法」欄為 geometric mean transport。Δ 固定為「本方法 − 基線」，只放末欄。TO 的 Δ 是兩個 source 值的算術差；CE 的 Δ 以兩個 % 值相減成 percentage points，原文另給 paired moving block bootstrap 的 bp 估計。

| 數據集/市場 | Metric | 前SOTA（基線：independent local refitting） | 本方法（geometric mean transport） | Δ（本方法 − 基線） |
|---|---|---|---|---|
| 48 industries | 年化 turnover（TO） | 2.997 | 1.557 | -1.440 |
| 100 size–value | 年化 turnover（TO） | 4.654 | 2.658 | -1.996 |
| 48 industries | CE annualized (%) | 8.458% | 8.364% | -0.094pp |
| 100 size–value | CE annualized (%) | 6.781% | 5.609% | -1.172pp |

原文另給 paired estimates：ΔCE = −9.37 bp，95% interval [−95.93, 81.48]（industries）；ΔCE = −117.20 bp，95% interval [−279.61, −1.64]（100 size–value）。

**幾何收斂（manufactured examples，非投資績效）**

Noncommuting path 上，risk-weighted Procrustes 全局 order 1.001、finest risk norm error 2.56×10⁻⁴；principal square root map order −0.000、error 6.36×10⁻²；geometric mean update order 2.000、error 3.47×10⁻⁷；symmetric Procrustes order 2.000、error 2.75×10⁻⁷。Commuting control 下，risk-weighted Procrustes 為 0.991，principal square root map 2.000，geometric mean 與 symmetric Procrustes 均為 2.000。同路徑的 projected discrepancy norm 9.48×10⁻²、metric derivative commutator norm 4.54；commuting control 下兩者皆消失。

**Composition diagnostic（industry panel，對 composed geometric-mean 參考的中位 relative risk norm discrepancy）**

21 日：ambient 2.305%、risk Procrustes 0.162%、geometric 0.131%；63 日：ambient 6.307%、risk Procrustes 0.803%、geometric 0.675%。

**解讀。** 上表 TO 的 Δ 與 48.06%／42.89% 降幅**不是乾淨的 transport-rule capability**：independent local refitting 直接丟棄 stored target，而 transported rules 以 primary 25 percent 權重混入新目標，因此該降幅主要吃到 target persistence。把 persistence 固定後，geometric mean 相對 risk-weighted Procrustes 的 turnover 差只有**對應 Procrustes 水平的 0.016% 與 −0.210%**，方向不一致；相對 symmetric Procrustes 的 CE 差為 −0.58 與 −0.76 bp，兩個 interval 都跨零。CE 方面，industry 的 paired interval 跨零，100 panel 的 nominal interval 在零以下——作者自己的解讀是：在指定 signal 與 constraints 下，slower adjustment 的 performance cost 超過 transaction cost saving。因此本頁判讀：**真 capability 在「二階收斂與可逆性」這條數值軸**（Table 2／3 的 order 與 manufactured error 是獨立參考，不是報酬）；TO／CE 的差屬於「persistence 主導＋成本模型只含 proportional cost」的實作層結果。歷史幾何診斷（1,727 次比較，Spearman 0.458，區間 [0.394,0.518]；最高對最低 defect quartile separation ratio 5.24）是**樣本內、無 portfolio performance 參與的 geometric diagnostic**，不應直接當 live alpha；且 panel selection retrospective，資料修訂不在資訊限制內。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations（可定位）

- **§3.7 末段與 §4.8：** convergence bounds 要求 smooth paths of fixed rank、uniformly positive metrics、nonsingular endpoint overlaps；使用 eigenspace perturbation bound 時另需 spectral separation。spectral gap 退化或 endpoint overlap 奇異的日期，須與 smooth path 分開處理。
- **§4.6：** 樣本選擇與 source files 是 retrospective，historical data revisions 不在實驗的資訊限制內；比較 conditional on specified research panels。
- **§4.8：** portfolio experiments conditional on retrospective research panels、momentum signal、constraints 與 proportional cost specification；proportional cost 排除 endogenous market impact；兩 panel sample periods 不同，只做 panel 內比較。
- **Appendix B.2：** connection error 取決於 metric 與 frame 的 temporal derivatives；只有 pointwise covariance consistency、沒有 derivative control，不足以保證 connection consistency。

### 6.2 推斷的隱含假設（本頁推斷）

- **Regime 依賴：** 理論要求 rank 固定、路徑平滑、metric uniformly positive。若 regime break 造成 rank 改變、spectral gap 崩潰或 endpoint overlap 近奇異，二階保證與 stability bound 不適用；這是推斷，不是原文對所有市場的必然結論。
- **容量／成本：** 只建模 proportional cost（10、15 basis points）與 gross exposure cap two；未建模 market impact、借券成本、capacity。turnover 降幅不等於可規模化的淨收益。AUM 與 breakeven capacity：未披露。
- **數據泄漏：** 信號與 covariance 的時間方向正確（ending 21 observations before decision／preceding 504 observations），但 panel selection 與 data revisions 仍可能帶 selection／revision bias；這是推斷。
- **Survivorship：** French 48 industry 與 100 size–value 是 maintained portfolios，非個股 universe；「最長不中斷可得區間」依 availability 且對所有 methods 一致，故不是典型個股 survivorship，但仍是 panel availability selection；這是推斷。
- **Gauge／basis：** gauge 不影響 transported asset vector 與 risk norm，但 endpoint overlap 必須非奇異；repeated eigenvalues 的 matrix functions 需用 divided difference 正確處理（原文 Appendix C 明說用 continuous divided difference，而非 subtract nearly equal eigenvalues）。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Principal square root whitening（Löwdin 類型） | 保 endpoint isometry；ambient 差為 Q-skew-adjoint，零條件是 [Q,Q̇]=0；projected 一致性看 UᵀQKU=0，rank one 恆成立 | 文獻公開；代碼未見 | noncommuting path order −0.000、error 6.36×10⁻²；converges to a different connection on the noncommuting path（source） |
| Risk-weighted Procrustes | 在新 metric 下 normalize 舊 frame 再 polar；varying metric 下有 h²𝒟 defect | 文獻公開 | noncommuting order 1.001、error 2.56×10⁻⁴；commuting control order 0.991 |
| Symmetric Procrustes | 以前後向平均對消 𝒟；只用 p 維 matrix functions | 本文提出；代碼未見 | order 2.000、error 2.75×10⁻⁷；noncommuting test 誤差小於 geometric mean，commuting test 較大 |
| Geometric mean transport | affine-invariant geodesic endpoint map；可逆、二階 | 矩陣 geometric mean 文獻公開，本文應用 | order 2.000、error 3.47×10⁻⁷；與 symmetric 的 median scaled separation 7.62×10⁻⁷，約比它到 RP 的 1.65×10⁻⁵ 近 21.7 倍 |
| Ambient projection／Euclidean Procrustes | 忽略 metric deformation 與 connection | 文獻公開 | Composition diagnostic：21 日 ambient 2.305% vs geometric 0.131%；63 日 ambient 6.307% vs geometric 0.675% |

🎤 **Interview Tip**

- **正確答：** 這篇的重點不是「geometric mean 一定賺更多／一定降 turnover」，而是「metric 與 subspace 同時變動時，risk-weighted Procrustes 的 endpoint overlap 帶 h² skew defect，累積成一階全局誤差；geometric mean 與 symmetric Procrustes 把它消到二階」。經濟上，固定 persistence 後 transport rule 之間差異很小，turnover 主要由 persistence 決定；而且 principal square root whitening 保 inner product 不等於與 selected connection 一致，要看 projected UᵀQKU 是否為零。
- **錯答：** 把 endpoint isometry 等同 connection consistency；用「[Q,Q̇]≠0 就必然收斂到不同 connection」一刀切，忽略 projected cancellation 且 rank one 恆成立；或把 48.06%／42.89% 的 turnover 降幅直接當成 transport rule 的 execution alpha，忽略它與 target persistence 混在一起、且固定 persistence 下 relative differences 只有 Procrustes 水平的 0.016%／−0.210%。

### 7.1 可證偽預測（帶日期）

- 以 **30 April 2026** 為 sample endpoint 的 48 industries panel，若按相同 504／21／rank five protocol 重跑，ex ante defect 最高 quartile 的後續 scaled separation 不高於最低 quartile，則「defect 可預測後續 RP 與二階 update 分離」在本樣本失效。
- 以 **28 June 2024** 為 endpoint 的 100 size–value panel，若固定 primary persistence 後 geometric mean 相對 risk-weighted Procrustes 的 CE difference 系統性落在 source paired interval 之外，則「transport rule 的經濟差異遠小於 persistence」需修正。
- 在 **§4.4 的 rank two analytic construction**（T=1/2、精確 reference 為 I₂）上，若 further refinement 後 ∥E_RP∥₂/h 不收斂到 sin(1/2)/4、且 geometric mean 不維持 machine precision，則 Theorem 3.7 的 defect coefficient 或 implementation 有誤。

## §8 · For the Reader

- **因子研究員：** 把 rolling PCA／factor subspace 的 basis transport 與 signal update 解耦；用 𝒟 診斷何時 risk-weighted Procrustes 會掉階，gauge 固定後再比較 transport rule。不要直接把 coefficient vector difference 當成 target 變動。
- **高頻執行：** 這不是 intraday alpha；decision grid 是 21 trading days、成本是 proportional 10／15 basis points。可用的是 turnover geometry 與 endpoint update 可逆性，不是日內 signal；若要做 intraday，需自行補 market impact model。
- **組合配置：** 先調 persistence 與 rebalance frequency，因為 primary 25 percent 的經濟效果大於 transport rule 選擇；固定 persistence 後 geometric mean／symmetric 的 CE difference 在 bp 級、多數 interval 跨零。把它當幾何一致性與二階精度的保險，而非降 turnover 萬靈丹。
- **LLM-agent／RL 策略：** 可把 𝒟 當 state diagnostic 或 action smoothness prior（只有 subspace 旋轉、metric 形變同時非零才顯著），但原文未在 agent／RL 設定驗證，需另做 out-of-sample 與 capacity 測試。
- **研究學生：** 先重現 Table 2 的 noncommuting／commuting convergence，再讀 Appendix A 的 overlap expansion；重點是分清「metric commutativity」與「normal coupling」，以及「ambient commutation」與「projected cancellation」這兩組容易混淆的條件。

## References

- 原論文：Alejandro Rodríguez Domínguez, _A Second Order Transport Scheme for Dynamic Portfolio Subspaces under a Varying Risk Metric_, arXiv:2611.20911, 2026. https://arxiv.org/abs/2611.20911
- Littlejohn, Rawlinson, Subotnik (2022), _The parallel-transported (quasi)-diabatic basis_, J. Chem. Phys. 157, 184303. doi:10.1063/5.0122781
- Harland (2023), _Approximating the parallel transport of an induced connection_, Proc. R. Soc. A 479, 20220761. doi:10.1098/rspa.2022.0761
- Zhang (2026), _Second-order steps, spectral accuracy: Discrete parallel transport of invariant subspaces_, arXiv:2610.34494.
- Artacho & O’Regan (2017), _Quantum mechanics in an evolving Hilbert space_, Phys. Rev. B 95, 115155. doi:10.1103/PhysRevB.95.115155
- Moakher (2005), _A differential geometric approach to the geometric mean of symmetric positive-definite matrices_, SIAM J. Matrix Anal. Appl. 26, 735–747. doi:10.1137/S0895479803436937
- Pennec, Fillard, Ayache (2006), _A Riemannian framework for tensor computing_, IJCV 66, 41–66. doi:10.1007/s11263-005-3222-z
- Hairer, Lubich, Wanner (2006), _Geometric Numerical Integration_, 2nd ed., Springer. doi:10.1007/3-540-30666-8
- Higham (2008), _Functions of Matrices: Theory and Computation_, SIAM. doi:10.1137/1.9780898717778
- 數據：Kenneth R. French Data Library, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html（原文稱 consulted November 14, 2026；實證檔案 end on April 30, 2026）