<!-- ontology-5axis data=量价表格 horizon=高频日内 paradigm=因果结构 alpha=风险择时 autonomy=人机协同可解释 -->

# Common shock multivariate Hawkes processes 解構（Common shock multivariate Hawkes processes）

> **來源發布**：2026-12-07 · （無 venue） · arXiv [2612.11615](https://arxiv.org/abs/2612.11615)
> **arXiv 原文**：[Common shock multivariate Hawkes processes and multiscale statistical calibration](https://arxiv.org/abs/2612.11615v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落點＝量价表格／高頻日內／因果結構／風險擇時／人機協同可解釋。它解的 prior gap 是：多變量 Hawkes 把相依性幾乎全寫進內生核 φ；經典 common shock Poisson 只能造同步外生跳；所讀文本稱尚無框架同時容納「延遲共同衝擊＋Hawkes 內生激發＋隨機跳大小進入強度＋時變 baseline」並給出任意採樣尺度下的經驗協變極限。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `高频日内` | `因果结构` | `风险择时` | `人机协同可解释` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準），數字逐字核對；細節待升 v1。
**TL;DR:** ①提出 \(X=X^{CS}+X^{H}\)：外生源事件以隨機延遲 \(L\) 到達各分量，內生 Hawkes 強度接受外生＋內生全部跳；②核心 trick 是證明任意採樣尺度 \(\Delta\)、相對觀測期為小的 lag \(\tau\) 下，中心化經驗協變矩陣有顯式極限 \(v^H_{\Delta,\tau}+v^{CS}_{\Delta,\tau}\)，把 individual jumps 與 delayed common shocks 分離；③對「因果結構」軸★的意義是識別力來自兩類機制在跨尺度協方差上的形狀差異，而非單點相關；④德国 EPEX 的 December 1 to December 20, 2022、6 p.m. and 7 p.m. 兩交割小時，Endo+Exo 與 Exo 的 Total MSE 皆為 \(4.2\times 10^{1}\)，Endo 為 \(1.1\times 10^{2}\)，全模型估計 \(n_c=1.88\times 10^{-11}\) 數值為零。

**X-Ray.** 這篇的價值不在「又一個 Hawkes 模型」，而在把「相關性從哪來」變成可校準的統計問題。舊工程坑有兩個：多變量 Hawkes 的 off-diagonal \(\varphi\) 把一切相依性都解釋為內生，但高頻上多個產品對同一信息分段反應，同步跳不現實；經典 common shock Poisson 只能產生同時跳，等於把延遲抹掉。本文把延遲放進外生源的抵達時間 \(\tau+L^k\)，並證明延遲雖不改邊際律（Prop. 1），卻破壞 martingale 結構，這是主要技術困難；因此必須直接對跨尺度中心化經驗協變做極限。對量化讀者最有用的一點：Epps 效應的形狀由兩類機制共同決定；一般情形下，外生項 \(v^{CS}\) 經 Hawkes 互動傳播 common shock 的協方差、涉及 \(\mu_Y\) 與 \(\mu_L\) 的雙變量邊際，內生項 \(v^H\) 經完整 Hawkes kernel（self- and cross-excitation）傳播，兩者在 \(\Delta\) 上的依賴不同；式 (1.5) 只在 \(\varphi=0\)、單位跳、延遲有密度的特殊設定下，才把外生 Epps 形狀單獨交給 \(\mu_{L^k-L^l}\)。它打不開的 envelope 也很清楚：樣本僅限 December 1 to December 20, 2022 的兩個交割小時，全模型估計 \(n_c=1.88\times 10^{-11}\)、且 \(\bar{\mu}_1^2\) 在 Endo+Exo 與 Exo 為 \(0\)、在 Endo 為 \(1.95\times 10^{-14}\)（原文以數值零視之，約束 (4.10) binding），作者自述模型可能 too simplistic 或估計 too noisy（§4.4）；所讀文本未見樣本外、交易成本、真實交易回測或與其他校準方法的 SOTA 對比。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 維度 | [3] 多變量 Hawkes | [26]/[25] 經典 common shock Poisson | 本文 |
|---|---|---|---|
| 外生衝擊 | 無 common shock；migrants 為 Poisson 但各分量獨立 | 有，**同時跳**（\(N=QN^{0}\)） | 有，**隨機延遲跳** \(\tau+L^k\) |
| 內生激發 | 有（核 φ） | 無 | 有，且強度接受外生＋內生全部跳 |
| 隨機跳大小 | 本文退化情形為 unit jumps | 無 | 有（\(\mu_Y\)，且可線性進入強度） |
| 時變 baseline | 本文退化情形為常數 | 無 | 有（局部平穩，\(\mu^{0}(\cdot/T)\)） |
| 跨尺度協方差極限 | 有（無 common shock 時） | 經典 Poisson 模型直接給 Cov，不涉及本文極限 | 有，且顯式分離 \(v^H+v^{CS}\) |
| 延遲 | 無 | 無 | 有（\(\mu_L\)） |

### 1.2 ⚡ Eureka

**一句話**：把「外生延遲源」與「Hawkes 內生激發」折進同一個響應函數 \(R_u(ds,y,f)=f(y)\delta_u(ds)+\bar{f}\tilde{\Psi}(s-u,y)ds\)，再對採樣窗三角權重積分——第一項走 \(\Sigma\) 對角、第二項走 \(D(du,dv)\otimes\Sigma^{CS}\)；兩種機制在 \(\Delta\) 上「形狀不同」，於是可以同一組 signature plot 與 Epps curve 上一次校準並分離。

### 1.3 信息流 ASCII

    p 個獨立 Poisson 源 N⁰（baseline μ⁰(t), 載荷 Q∈{0,1}^{d×p}）
            │  源事件 (τ, j, Y~μ_Y, L~μ_L)
            ▼
    ┌───────────────────────────────┐
    │ 延遲分支：τ + L^k 到達分量 k    │  ← 延遲不改邊際律（Prop.1），
    │ （若 Q^{kj}=1）                │     但破壞 martingale 結構
    └───────────────┬───────────────┘
                    ▼
            X^CS（外生累計跳）──┐
                                ├──→ X = X^CS + X^H ──→ λ^H_t = ∫ φ(t−s,y) N^X(ds,dy)
            X^H（內生 Hawkes）──┘         （外生跳亦激發內生強度）
                    │
                    ▼
       跨尺度中心化經驗協變 V_{Δ,T}(X(f)−E[X(f)], X_{τ+·}(g)−E[X_{τ+·}(g)])
                    │  T→∞, Δ/T→0, τ/T→0
                    ▼
       極限 = v^H_{Δ,τ} + v^CS_{Δ,τ}（顯式，式 3.4）
                    │
                    ▼
       矩估計 min_θ Σ_{(Δ,τ)∈D} ||v_{Δ,τ}(θ) − V_{Δ,τ}||²
       同時擬合 signature plot 與 Epps → 分離 n_c（內生） vs μ^c, a_c（外生）

## §2 · 數學層

📌 **Napkin Formula**

- 模型：\(X=X^{CS}+X^{H}\)，\(\lambda^H_t=\int_{(0,t)}\int \varphi(t-s,y)\,N^X(ds,dy)\)（式 1.2／2.13）
- 穩定條件：\(K^{ij}=\int_0^\infty\int \varphi^{ij}(t,y^j)\mu_Y(dy)dt\)，\(\rho(K)<1\)（Assumption 1）
- **主極限**（Theorem 2；對**中心化過程**）：對 \(f,g\in L^4(\mu_Y)\)，當 \(\Delta_T/T\to0\)、\(\tau_T/T\to0\) 時
  \[
  V_{\Delta_T,T}\big(X(f)-\mathbf{E}[X(f)],\,X_{\tau_T+\cdot}(g)-\mathbf{E}[X_{\tau_T+\cdot}(g)]\big)
  -v_{\Delta_T,\tau_T}(f,g)\to0
  \]
  在 \(L^2(\mathbf{P})\) 中；Corollary 1 在額外可積條件下允許以一階近似取代 \(\mathbf{E}[X_{t}(f)]\)。\(v_{\Delta,\tau}(f,g)\) 為
  \[
  \begin{aligned}
  v_{\Delta,\tau}(f,g)=&\int_{\mathbf{R}_+^2}\int_{\mathbf{R}^d}\Big(1-\frac{|t-s-\tau|}{\Delta}\Big)^+ R_0(ds,y,f)\,\Sigma\,R_0(dt,y,g)^\top\mu_Y(dy)\\
  &+\int_{\mathbf{R}_+^4}\int_{\mathbf{R}^d}\Big(1-\frac{|t-s-\tau|}{\Delta}\Big)^+ R_u(ds,y,f)\big(D(du,dv)\otimes\Sigma^{CS}\big) R_v(dt,y,g)^\top\mu_Y(dy).
  \end{aligned}
  \]

**直覺**：第一項 \(v^H\) 把 individual jumps 的變異數經 Hawkes 互動傳播，只吃 \(\mu_Y\) 的**單變量**邊際（\(\Sigma\) 為對角矩陣），與延遲無關（同 Remark 2）。第二項 \(v^{CS}\) 把 common shocks 的協方差經 Hawkes 互動傳播，吃 \(\mu_Y\) 的**雙變量**邊際（\(\Sigma^{CS}\)）與 \(\mu_L\) 的**雙變量**邊際（\(D\)）。一般情形下，外生 Epps 的形狀因此同時由共同衝擊的跳大小耦合與延遲耦合決定，不是只由延遲決定。**只有在** \(\varphi=0\)、單位跳、延遲有密度的特殊設定下，式 (1.5) 才顯示：外生協變在 \(\Delta\to0\) 時消失、隨 \(\Delta\) 增大升至無延遲 common shock 水平，且形狀由 \(\mu_{L^k-L^l}\) 給出；若 \(\varphi\ne0\) 或延遲有原子，不能直接套用式 (1.5) 的形狀結論。內生項則由 Hawkes kernel／resolvent（包含 self- and cross-excitation）傳播。**兩種機制都產生 Epps effect，但跨尺度形狀不同**——這是識別來源，不是「外生才是唯一來源」。

**Loss／訓練細節**：矩估計，\(\min_\theta \sum_{(\Delta,\tau)\in\mathcal{D}}||v_{\Delta,\tau}(\theta)-V_{\Delta,\tau}||^2\)（式 4.9）；應用中 \(\mathcal{D}=\{(\Delta,0):\Delta=1,\ldots,300\text{ seconds}\}\)（原文 §4.4）；受穩定性約束 (4.3) 與 baseline 非負約束 (4.10)。**複雜度：原文未披露算法複雜度分析**；顯式積分僅在指數核線性影響（§3.4）下給出，附錄 D 給出四維指數核 resolvent 的封閉形式。

## §2.5 · 帶數字走一遍（Worked Example）

> 以下步驟標「假設/示意」者為玩具推演，**不是論文實證**；標「原文」者為論文逐字參數或數值。

**設定（假設/示意）**：取 \(p=1\) 個共同源、\(d=2\) 個分量、關閉 Hawkes 激發（\(\varphi=0\)）、\(Q=(1,1)^\top\)、單位跳 \(Y\equiv1\)、延遲 \(L^1,L^2\) 獨立指數延遲；源到達率 \(\mu_c\) 不指定數值。假設某次源事件後 \(L^1=0.2\)、\(L^2=0.5\)（示意單位）。

1. **Δ→小（示意 Δ=0.1）**：三角權重 \((1-|L^1-L^2|/\Delta)^+\) 中 \(|0.2-0.5|=0.3\)，\(0.3>0.1\)，權重為 \(0\)；兩分量幾乎不同時跳 → 協方差 → 0。
2. **Δ 中等（示意 Δ=1）**：權重 \((1-0.3/1)^+=0.7\)（示意計算）；協方差由 \(\Sigma^{CS,12}=Q^{1j}Q^{2j}\int \mu^0(r)dr\) 抬升；**在此 \(\varphi=0\)、單位跳、延遲有密度的特殊設定下**，形狀由 \(\mu_{L^1-L^2}\) 決定（式 1.5）。
3. **Δ≫延遲尺度（示意 Δ=10）**：權重 \((1-0.3/10)^+=0.97\)（示意計算）；協方差趨近無延遲 common shock 水平。這就是純外生機制也能產生 Epps 曲線的原因（仍限上述特殊設定）。
4. **打開內生激發（示意）**：加入 \(n_c>0\) 後，\(v^H\) 與 \(v^{CS}\) 都改由完整 Hawkes kernel／resolvent（包含 self- and cross-excitation）傳播，跨尺度形狀不再單獨由延遲分布或單一自激衰減描述。
5. **對照原文合成實驗（原文 §4.4）**：\(T_1=T_2=100\)、\(n_1=n_2=n_c=0.4\)、\(\beta_1=500\)、\(\beta_2=200\)、\(\beta_c=100\)、\(\mu_1=\mu_2=10\)、\(\mu_c=200\)、\(a_c=200\)、跳大小 exponential(0.5)，100 次模擬下目標函數值＝全模型 0.23、純外生 89.5、純內生 148.3；只有全模型能同時抓住長尺度變異數與協方差。
6. **回到德國實證（原文 §4.4）**：純內生 Endo 模型「cannot reach the empirical level of covariance at time scales larger than 3 minutes」；這與步驟 1–3 的跨尺度形狀限制一致（本頁推斷），全模型因此把內生 cross-maturity 估計到 \(n_c=1.88\times10^{-11}\)。

## §3 · 數據層

- **市場／樣本**：德國 EPEX 日內交易價格；文本給定期間為 **December 1 to December 20, 2022**（原文 §4.4）；合約為 **6 p.m. and 7 p.m.** 兩個交割小時（Figure 1 圖註以 18h／19h 標示）。所讀文本未給交易日數。
- **頻率／時段**：日內；每個交易日估計窗口自 6 p.m. 前 **8 hours** 開始，每個價格觀測到交割前 **one hour**（原文 §4.4，理由引 [17]）。
- **清洗**：移除收益大於 **5 times** 全樣本標準差者（對應大於 **16€ per MWh**、即 tick size 的 **1600 times**）；每期移除比例 **less than 0.25%**（原文註腳）。
- **估計尺度集**：\(\mathcal{D}=\{(\Delta,0):\Delta=1,\ldots,300\text{ seconds}\}\)，無 lag，聚焦 signature plot 與 Epps（原文 §4.4）。
- **樣本外／容量**：**未披露**——所讀文本未給 train/test 分割與容量假設；所有擬合為 in-sample。
- **合成數據（原文 §4.4）**：全模型生成 **100 simulations**；參數為 \(T_1=T_2=100\)、\(n_1=n_2=n_c=0.4\)、\(\beta_1=500\)、\(\beta_2=200\)、\(\beta_c=100\)、\(\mu_1=\mu_2=10\)、\(\mu_c=200\)、\(a_c=200\)、跳大小 exponential(0.5)。

## §4 · 代碼層

| 項目 | 內容 |
|---|---|
| Repo | TBD（所讀文本未見連結） |
| Checkpoint | TBD（所讀文本未見） |
| License | TBD（所讀文本未見） |
| 複現難度 | 中高：需自寫矩估計（式 4.9）＋指數核 resolvent（附錄 D）＋約束求解；EPEX 逐筆交易數據需商業取得（未驗證） |
| 數據可得性 | TBD（所讀文本未見公開版本；EPEX German intraday 交易數據需商業訂閱，未驗證） |

## §5 · 評測 / Benchmark

> **基線語義說明**：來源**未提供**與其他校準方法（如經典 MLE Hawkes 等）的 SOTA benchmark。下表以論文自身的 **Endo（純內生受限模型）為對照基線**、**Endo+Exo（全模型）為本方法**，比較跨尺度協方差函數的擬合 MSE。Endo **不是 SOTA**，是模型規格。純外生 **Exo** 的四個 MSE 與 Endo+Exo 相同（\(8.6\times10^{1}\)、\(4.6\times10^{1}\)、\(1.7\times10^{1}\)、\(4.2\times10^{1}\)），因全模型估計 \(n_c=1.88\times10^{-11}\) 數值為零，全模型退化為 Exo。MSE 越低越好。

| 數據集/市場 | Metric | 前SOTA（基線：Endo 受限模型，非SOTA） | 本方法（Endo+Exo 全模型） | Δ（本方法 − 基線） |
|---|---|---|---|---|
| Variance \(P^1\) | MSE | \(1.1\times10^{2}\) | \(8.6\times10^{1}\) | \(-24\) |
| Variance \(P^2\) | MSE | \(9.5\times10^{1}\) | \(4.6\times10^{1}\) | \(-49\) |
| Covariance \((P^1,P^2)\) | MSE | \(1.3\times10^{2}\) | \(1.7\times10^{1}\) | \(-113\) |
| Total | MSE | \(1.1\times10^{2}\) | \(4.2\times10^{1}\) | \(-68\) |

Δ 欄為同列兩個逐字來源數值的算術差（本方法 − 基線）；負值表示 MSE 較低。

**解讀（哪些 Δ 是真 capability、哪些可能是擬合）**

- **失配來源未定，不能排除估計噪音**：Endo 的協方差只能透過 \(n_c\)（純內生 cross-excitation）產生；原文 §4.4 明言 Endo 無法在 scales larger than 3 minutes 達到經驗協方差水平、受 binding constraint (4.10) 限制。但作者同時說明三個模型可能 too simplistic 或 estimators too noisy，未排除估計噪音；因此 Covariance \((P^1,P^2)\) 的 MSE 改善可反映機制差異，但不構成「機制缺失而非樣本噪音」的結論。
- **全模型 ≈ Exo 的含義**：\(n_c=1.88\times10^{-11}\) 使全模型與純外生不可區分；也就是說，在此樣本上「內生 cross-maturity」被外生延遲共同衝擊吸收了。但這只在此估計點成立，不能反推所有市場皆如此。
- **可能是擬合／未計項**：所有 MSE 皆 in-sample；所讀文本無樣本外、無交易成本、無真實交易策略回測；MSE 無單位（原文僅標 Mean squared errors）。\(\bar{\mu}_1^2\) 在 Endo+Exo 與 Exo 為 \(0\)、在 Endo 為 \(1.95\times10^{-14}\)，原文以「For all three models, \(\bar{\mu}_1^2=0\)」視約束 binding，並自承模型可能 too simplistic 或估計 too noisy（§4.4）。
- **合成數據目標值（原文 §4.4）**：全模型 0.23、純外生 89.5、純內生 148.3——這是模型選擇驗證，不是市場績效。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations（可定位章節）

- **§4.4**：\(\bar{\mu}_1^2=0\)（Endo 表中為 \(1.95\times10^{-14}\)，原文以數值零視之），使約束 (4.10) binding；作者明言「the three models might be too simplistic for this application, or that the estimators might be too noisy in this setting」。
- **§4.4**：全模型 \(n_c\) 估計為 \(1.88\times10^{-11}\)，數值為零；Endo+Exo 與 Exo 的參數與誤差幾乎相同。
- **Remark 4**：在 \((T_1,T_2]\) 上把 \((X^3,X^4)\) 當作新的二元價格過程，**忽略過往事件的影響**；作者以 short-memory exponential kernels 自我辯護，但這是明確近似假設。
- **§3.4**：交叉矩 \(\int y^i y^j\,\mu_Y(dy)\)「hard to estimate without further assumptions, even when \(X\) is fully observed」；需引入 comonotonic 假設 \(Y^i=h^i(W)\)（式 3.7）。
- **§4.1**：只考慮**兩個**連續交割時間，未涵蓋整條 maturity term structure。
- **§4.3 Remark 5**：baseline 僅以積分進入極限，推論只到積分層級（屬 semiparametric nuisance 處理，不算缺陷，但限定可估範圍）。

### 6.2 推斷的隱含假設（明標本頁推斷）

- **Regime 依賴（推斷）**：樣本期為 December 1 to December 20, 2022 的德國 EPEX 6 p.m.／7 p.m. 兩交割小時；「依賴主要由延遲共同衝擊驅動」只在此樣本與此配對成立，**不可外推**至其他年份、其他市場或其他 maturity 配對。
- **橫截面識別力（推斷）**：只有兩個交割小時、且 \(\bar{\mu}_1^2\) 數值為零，\(n_c\) 與 \(\mu^c\) 的可識別性高度依賴「兩種機制的 Epps 形狀不同」這一結構假設；若真實跳是異步且非 comonotonic，式 (3.7) 的交叉矩估計可能偏。
- **成本／容量（推斷）**：原文不涉及交易策略回測與成本分析；MSE 水平是擬合優度，不是改善量，不能當策略績效解讀。
- **數據泄漏（推斷）**：所讀文本無樣本外驗證；在短樣本期且基線非負約束 binding 下，參數可能貼邊界。
- **Survivorship（推斷）**：只選 6 p.m.／7 p.m. 兩合約，選擇邏輯所讀文本未見；輔助數據缺失不是 survivorship 偏差的證據，但樣本選擇本身未做穩健性。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open?（所讀文本未披露，待核） | Status |
|---|---|---|---|
| Bacry et al. [3] 多變量 Hawkes 極限定理 | 只有內生 φ；本文退化情形為無延遲、unit jumps、無 common shocks、常數 baseline；有跨尺度經驗協變極限（原文 §1.1／§1.2／§2.3） | 未披露 | 已發表（SPA 2013） |
| Deschatre & Warin [18] common shock 電價模型 | 所讀文本稱其為不同交割小時價格依賴的 common shock 模型（§1.1），附錄 B 回顧其時變 common shock 設定；是否含 Hawkes、延遲、跨尺度協方差極限，所讀文本未披露（待核） | 未披露 | 已發表（QF 2024） |
| Zhang & Xing [31] 允許 common shock 的多元 Hawkes | 所讀文本僅稱其把 common shocks 納入 Hawkes 框架（§1.1）；延遲與跨尺度協方差極限未披露（待核） | 未披露 | 已發表（SPL 2025） |
| Bielecki et al. [6] 同時激發事件的多元 Hawkes | 所讀文本稱其 generalized multivariate Hawkes 允許跨分量 common events，且是內生生成（§1.1）；非外生 delayed common shock | 未披露 | 已發表（Stoch Models 2023） |
| **本文** | delayed common shocks + Hawkes + 隨機跳大小 + 時變 baseline + 跨尺度顯式極限 | 未披露 | arXiv preprint |

🎤 **Interview Tip**

- **正確答**：「Theorem 2 把中心化跨尺度協變拆成 \(v^H+v^{CS}\)：\(v^H\) 走 \(\Sigma\) 傳播 individual jumps 的變異，\(v^{CS}\) 走 \(D(du,dv)\otimes\Sigma^{CS}\) 傳播 common shocks 的協方差，後者涉及 \(\mu_Y\) 與 \(\mu_L\) 的雙變量邊際。式 (1.5) 只有在 \(\varphi=0\)、單位跳、延遲有密度的特殊設定下，才給出『外生 Epps 形狀由 \(\mu_{L^k-L^l}\) 決定、\(\Delta\to0\) 消失、\(\Delta\) 增大回升至無延遲 common shock 水平』；一般 \(\varphi\ne0\) 時外生與內生項都經完整 Hawkes kernel／resolvent（self- and cross-excitation）傳播。只有同時對**所有採樣尺度**擬合中心化協方差，才能分離 \(n_c\) 與 \((\mu^c,a_c)\)。」
- **錯答**：「用 Hawkes 模型擬合高頻價格／相關性」——沒有區分外生 vs 內生、沒有延遲機制、沒有跨尺度極限；那只是用 Hawkes 建模 microstructure noise，不是本文要解的 identification 問題。

### 7.1 可證偽預測（帶日期）

- **2027 Q2 前**：把同一框架套到其他日內配對（如其他連續交割小時或其他日內商品），若該市場同時存在內生 cross-excitation 與延遲 common shock 且兩者跨尺度形狀可分，則全模型目標函數值應低於純外生模型與純內生模型；若延遲分布退化（\(\mu_L\) 集中於 0）或僅有少數流動合約，則 \(n_c\) 與 \(\mu^c\) 不可識別、全模型應退化為 Endo 或 Exo。具體數值 TBD（未驗證）。
- **2027 Q4 前**：若後續在相同 EPEX 樣本、相同尺度集與相同 in-sample MSE 協議下，出現另一模型或校準方法在不使用外生延遲共同衝擊的前提下，於 Covariance \((P^1,P^2)\) 上重現經驗 Epps 曲線，且另提供樣本外驗證，則本文「外生主導」結論需重新評估；若仍無樣本外或不固定協議，則無法推翻。本預測不設數值門檻。

## §8 · For the Reader

- **因子研究員**：把「跨尺度協方差形狀」當成新的依賴來源分類信號，而不是直接 alpha；Epps 曲線的拐點位置可作為延遲尺度的代理，用於區分「同一信息分段反應」與「真內生傳導」。
- **高頻執行**：若兩產品主要由外生延遲共同衝擊驅動（如本文樣本），跨產品對沖的有效性取決於**採樣尺度與延遲尺度之比**；若為內生，則需考慮 Hawkes kernel（self- and cross-excitation）傳導。本文無成本分析，不能直接轉為執行策略。
- **組合配置**：可用來校準日內多 maturity 的相關矩陣，且把時變 baseline 當 nuisance 只以積分進入極限——對短窗口配置友善；但樣本覆蓋僅 December 1 to December 20, 2022，配置穩健性需另驗。
- **RL 策略／LLM-agent**：本文不是 RL／agent；可借鑒的是「把相關性分解為外生 shock 與內生激發兩通道」的建模思路，用於設計狀態表示，但不可把本文結果當成 agent 績效證據。
- **研究學生**：作為「Hawkes＋common shock＋跨尺度極限＋矩估計」的範本讀；重點在 Remark 3 的極限分解、式 (1.5) 成立的特殊條件，以及 §3.4 comonotonic 假設如何讓交叉矩可估。

## References

- **原論文**：Deschatre, T., Gruet, P., Hoffmann, M. *Common shock multivariate Hawkes processes and multiscale statistical calibration*. arXiv:2612.11615v1 [math.ST], 07 Dec 2026. https://arxiv.org/abs/2612.11615v1
- **Lineage**：
  - [3] Bacry, Delattre, Hoffmann, Muzy (2013), *Some limit theorems for Hawkes processes and application to financial statistics*, SPA 123(7):2475–2499.（本文在無延遲／unit jumps／無 common shock／常數 baseline 下退化為此模型）
  - [18] Deschatre & Warin (2024), *A common shock model for multidimensional electricity intraday price modelling with application to battery valuation*, QF 24(8):1157–1176.（時變 common shock 前作，附錄 B 回顧）
  - [9] Cox & Lewis (1972), *Multivariate point processes*, Berkeley Symp.（延遲不改邊際律的來源）
  - [26]/[25] Powojowski et al. (2002) / Lindskog & McNeil (2003), common Poisson shock models.
  - [31] Zhang & Xing (2025), *Multivariate Hawkes process allowing for common shocks*, SPL 216.
  - [6] Bielecki et al. (2023), *Multivariate Hawkes processes with simultaneous occurrence of excitation events*, Stoch Models 39(3).
  - [17] Deschatre & Gruet (2022), *Electricity intraday price modelling with marked Hawkes processes*, AMF 29(4):227–260.（單 maturity 模型來源）
  - [2] Bacry, Delattre, Hoffmann, Muzy (2013), *Modelling microstructure noise with mutually exciting point processes*, QF 13(1):65–77.（signature plot 函數形式）
- **來源鏈接**：https://arxiv.org/abs/2612.11615