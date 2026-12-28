<!-- ontology-5axis data=量价表格 horizon=中长周期 paradigm=监督回归 alpha=组合执行优化 autonomy=全自动黑盒 -->

# Pretrain-Then-Calibrate 解構（Pretrain-Then-Calibrate）

> **來源發布**：2026-12-22 · （無 venue） · arXiv [2612.37981](https://arxiv.org/abs/2612.37981)
> **arXiv 原文**：[Pretrain-Then-Calibrate: Enhancing Optimality-Feasibility Tradeoff in Chance-Constrained Contextual Optimization](https://arxiv.org/abs/2612.37981v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落在「量價表格／中長周期／監督回歸／組合執行優化／全自動黑盒」；針對 chance-constrained contextual optimization 中「可行性保證越強、optimality 越被犧牲」的 prior gap，提出 model-agnostic 的後校準 wrapper，而不是重寫 training algorithm。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `中长周期` | `监督回归` | `组合执行优化` | `全自动黑盒` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。

**TL;DR:** ① 把任何 pretrained objective-driven decision rule 與一個幾乎必然安全的 reference rule 做低維凸插值，再用 validation 選安全參數 λ。② 四種 calibrator（conformal、DKW、normalized/unnormalized Gaussian）把可行性檢查變成 scalar selection，理論上給 expected-violation 或 high-confidence feasibility 與 pathwise optimality。③ 對「組合執行優化」軸★的意義是：可行性可作為模型外的 validation wrapper，而不是改 training loss；這降低了 constrained learning 的 tractability 與 conservatism 摩擦。④ Bakery newsvendor 上本方法 normalized cost .519、violation rate（欄位單位 %，下同）6.24，CPO .676、violation rate 3.68；成本較低但 violation 較高，且仍在 10% 目標內。

**X-Ray.** 這篇的本質是「風險校準層」而非「alpha 模型」：pretrained rule 負責 optimality，safe reference 負責 endpoint，validation 只選一維 λ。它解掉舊工程坑——robust/CPO 類方法用 worst-case 或 conformal set 換 feasibility，常過度保守；constrained learning 直接改訓練，又缺有限樣本 feasibility certificate。它打不開的 envelope 也很清楚：需要 convex／star-shaped 約束與可信 safe reference；pathwise guarantee 只對「同一條插值路徑上高於 margin 的候選」有效，不是 global optimum；portfolio 實驗未見交易成本、換手、容量與市場衝擊。對量化讀者，最合理的定位是 downside-floor 或 allocation constraint 的 post-hoc risk wrapper；要拿它當交易策略，必須另做成本、regime shift 與 capacity 壓力測試。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 改動 | 前作／常見路線 | 本法 | 解構判讀 |
|---|---|---|---|
| 訓練 vs 校準 | constrained learning、Lagrangian、smoothing、repair 直接改 training | pretraining 保持不變；validation 階段只調 λ | 把高維參數學改成低維決策空間路徑，統計效率來自低維度 |
| 可行性物件 | robust／DRO／conformal uncertainty set；CPO、LRO、Trim–DRO | 與 safe reference 做凸插值，候選是同一路徑上的決策規則 | 不需每次 context 解 robust program；部署是 forward evaluation 加插值 |
| 保證形式 | worst-case coverage 或 empirical penalty | DKW：distribution-free high-confidence；Gaussian：data-dependent high-confidence；conformal：expected violation | 不同 calibrator 賣的是不同 guarantee，不可互相代稱 |

### 1.2 ⚡ Eureka 一句話 trick

**不要為了 feasibility 重訓模型；把 pretrained rule 往已知安全規則拉一條一維線，再用 validation 選「拉多少」。** 直覺是：optimality 已由 pretrained heuristic 提供，風險只需在決策空間做 scalar shrinkage；convex constraint 使 satisfaction event 隨 λ 單調嵌套，於是 validation 可以像選 threshold 一樣選可行性。

### 1.3 信息流 ASCII 圖

```text
training data --> pretrained rule w_pre(x) --+
                                             +--> interpolation w_λ=(1-λ)w_pre+λw_0
known support / safe rule w_0(x) -----------+              |
                                                             v
validation data --> indicators Y_ij, costs C_hat_j --> calibrator (C/D/N/U)
                                                             |
                                                             v
                                                    selected λ_j* --> w_j*(x)
```

## §2 · 數學層

📌 **Napkin Formula**：原問題是
\[
\min_{w(\cdot)\in\mathcal H}\ \mathbb E[c(w(x),z)]
\quad\text{s.t.}\quad
\mathbb P\{g(w(x),z)\le 0\}\ge 1-\alpha .
\]
校準核心是
\[
w_\lambda(x)=(1-\lambda)w^{\text{pre}}(x)+\lambda w_0(x),
\qquad
j^*=\arg\min_{j:\,\widehat R_j-M_j\ge 1-\alpha}\widehat C_j
\]
（D/N/U；C 則取第一個通過 conformal risk criterion 的 j）。

直覺：λ 是 safety parameter；λ=0 回到 pretrained，λ=1 回到 safe reference。convexity of Ω 保證插值仍在決策空間，convexity of g(·,z) 保證 satisfaction event nested。校準只掃描一維網格 p 個候選，成本取決於 p 與 n_val，不需更新 pretrained 參數；所讀文本未見額外複雜度常數或 FLOPs 披露。

Loss／訓練細節：pretraining 可使用 empirical constrained optimization、smoothing、Lagrangian、predict-then-optimize 等；實驗中以 smoothed empirical constraint 與 Adam／projected dual ascent 訓練 linear 與 neural rule，RF–SAA 則作為非參數黑盒。calibration 階段固定 pretrained rule，只用 validation 資料算 \(\widehat R_j,\widehat C_j,\widehat\Sigma\) 與 margins。C 控 expected violation；D/N/U 以 \(1-\beta\) 高信心選 feasible candidate。

## §2.5 · 帶數字走一遍（Worked Example）

以下為**假設／示意**；為避免臆造，僅用符號與原文給定的網格，不填入任何未披露的實證數值。

1. 假設已有 \(w^{\text{pre}}\) 與幾乎必然安全的 \(w_0\)，取原文主實驗的 101 個候選 \(\lambda\in\{0,.01,\ldots,1\}\)。
2. 對 validation 樣本 i 與候選 j，算 \(Y_{ij}=\mathbf 1\{g(w_j(x_i^{\text{val}}),z_i^{\text{val}})\le 0\}\)。因 nested，固定 i 的 \(Y_{ij}\) 序列隨 j 單調。
3. 算 \(\widehat R_j=n_{\text{val}}^{-1}\sum_i Y_{ij}\)、\(\widehat C_j=n_{\text{val}}^{-1}\sum_i c(\cdot)\)；D 用 \(M_j^{\mathsf D}=\sqrt{\log(1/\beta)/(2n_{\text{val}})}\)，N/U 用 Gaussian margin。
4. 對 D/N/U 形成接受集 \(\widehat{\mathcal J}=\{j:\widehat R_j-M_j\ge 1-\alpha\}\)；空集就回 \(w_p=w_0\)，否則選 \(\widehat C_j\) 最低者。這就是「用 validation 買 feasibility」。
5. 若用 C，則對 binary violation indicator 做 conformal risk control，選第一個滿足 criterion 的 j；它不挑最低成本，但 margin 較薄、實證上通常較不保守。

## §3 · 數據層

- **合成資料**：newsvendor 與 portfolio 各兩個 DGP（control／stress）；每個 pretrained rule 用 3,600 筆 training、1,200 筆 validation、10,000 筆 test；每個 DGP 200 repetitions。portfolio 使用 4 個 risky assets 加 cash；newsvendor 為 demand 預測與訂購量。
- **真實資料（newsvendor）**：Bakery、Restaurant、Store Item Demand（SID）；context 在決策時可得，校準後 28 test days。資料來源為 Buttler et al. (2022) 與 D3 Group (2022)。
- **真實資料（portfolio）**：四組 Fama–French panels；以 lagged factors 為 context；annual refits 用 240 months training 與 240 disjoint months validation；testing spans July 2003–December 2018。
- **樣本外與容量假設**：真實資料先 calibrate earlier observations、再 evaluate later test data，時間順序有助降低同窗 leakage；但所讀文本未見 transaction cost、turnover、capacity、market impact 或 borrow/short-sale 限制的量化模型，圖表／附件待核。合成實驗的 repetition 是 finite-test diagnostic，不等於所有市場的必然因果。

## §4 · 代碼層

| 項目 | 內容 |
|---|---|
| Repo | 作者 code repo：所讀文本未見；D3 Group 資料 repo 有引用，但屬資料端 |
| Checkpoint | 未披露 |
| License | 未披露 |
| 複現難度 | 中高：需自建 pretraining pipeline、safe reference rule 與四種 calibrator；Appendix D 給 DGP、架構、smoothed constraint 與部分實作細節，但未見完整 code |
| 數據可得性 | 合成 DGP 可依 Appendix D.1 重建；Bakery／Restaurant／SID 與 Fama–French 為公開資料；實際 split 與前處理細節需依 Appendix D 補齊 |

## §5 · 評測 / Benchmark

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---:|---:|---:|
| Bakery | normalized cost（基線 CPO） | .676 | .519 | -.157 |
| Bakery | normalized cost（基線 LRO） | .887 | .519 | -.368 |
| Bakery | normalized cost（基線 CPP） | 1.015 | .519 | -.496 |
| Bakery | normalized cost（基線 Trim–DRO） | n/a | .519 |  |
| Size–BM 6 | annualized excess return（%，基線 CPO） | .00 | 1.62 | — |
| Size–BM 6 | annualized excess return（%，基線 LRO） | 3.19 | 1.62 | -1.57pp |
| Size–BM 6 | annualized excess return（%，基線 CPP） | .87 | 1.62 | +.75pp |
| Size–BM 6 | annualized excess return（%，基線 Trim–DRO） | 1.07 | 1.62 | +.55pp |

解讀：此表的前SOTA欄只是原文列出的基線，本頁沒有把多個基線合成 SOTA。Δ 固定為「本方法 − 基線」；成本更低為負，報酬更高為正，且不是 violation 改善量。可行性側（欄位單位 %，下同）：Bakery 本方法 6.24，CPO 3.68，LRO 3.95，CPP 3.53，Trim–DRO n/a；Size–BM 6 本方法 6.45，CPO .00，LRO .00，CPP 2.69，Trim–DRO 5.38。原文稱本方法在 Bakery 與 Restaurant 取得最低 newsvendor cost、在 SID 與 CPO 於顯示精度下並列；portfolio 中本方法在三組 panel 報酬最高，Size–BM 6 則 LRO 最高。真正的 capability 是「在 violation 不超過 10% 的約束下，保留較佳 objective」；但 CPO／LRO 等基線常更保守、violation 遠低於目標，這是 tradeoff 而非單向支配。是否過擬合、是否存在 regime shift 或成本未計，仍須看時間外測試與成本模型；所讀文本未給 transaction cost，圖表待核。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations

- Assumption 1 要求 Ω convex、g(·,z) convex、且存在幾乎必然安全的參考規則；作者在 Appendix C.1 放寬為高機率安全參考，在 C.3 放寬為 star-shaped（§3.1、Appendix C）。
- DKW／Gaussian 給 high-confidence feasibility；conformal 只給 expected violation，作者明說 C 的統計保證較弱（§3.2、Theorem 1–2）。
- pathwise optimality 是相對「同一條插值路徑上 \(R_j\ge 1-\alpha+\eta\) 的候選」而言，不是 global optimality；作者稱其為 pathwise guarantee（§3.2）。
- 多個 safe reference rules 需要 union-bound correction；作者在 Appendix C.2 與 D.7 指出 joint DKW 可能更保守。
- 作者在 §5 列 future work：context-dependent、multidimensional interpolation paths，以及學習 reference rules 時納入其 feasibility uncertainty。

### 6.2 推斷的隱含假設（本頁推斷）

- **i.i.d.／stationarity**：Theorem 1–2 條件在 training sigma-field 與 validation 抽樣上；本頁推斷部署期與 validation 期須近似同分布，否則 high-confidence 不自動轉移。real data 用時間外測試只能部分檢查，不能證明所有 regime 穩定。
- **safe reference 的可信度**：若 \(w_0\) 實務上不真的安全，原保證失效；C.1 的 \(\varepsilon\) 構造需要獨立資料與 confidence budget。所讀文本未見對 reference rule 實務錯設的壓力測試，附件待核。
- **單一 scalar λ 的適應性**：主方法 λ 不隨 context 改變；D.8 的 λ(x) 是 extension，作者報 mean objective 改善但 test violation 上升，且不是主定理的 certified default。不能把 D.8 的結果寫成主方法保證。
- **市場微結構缺失**：portfolio 只設 downside floor chance constraint；未見換手、交易成本、容量、流動性與 market impact。本頁推斷高頻或大資金部署時，net objective 可能反轉；這不是原文已證結論，而是待驗證風險。
- **資料泄漏邊界**：C.1.1 明說 validation 必須獨立於 pretraining 與 reference construction。若研究流程把同一 validation set 同時用於 reference 選擇、λ 校準與 early stopping，保證會失效；本頁推斷這是實作最常見的 leak 點。
- **survivorship／資料細節**：所讀文本未見 Fama–French 面板的 survivorship 或 missing-data 處理明細；圖表／附件待核。不能因原文未列就斷言存在倖存者偏差。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| CPO（Patel et al., 2024） | conformal uncertainty set 加 downstream robust solve | 未披露 | 原文實證基線；常更保守 |
| LRO（Wang et al., 2023） | 學 contextual ellipsoid／robust solution map | 未披露 | 原文實證基線 |
| CPP（Zhao et al., 2024） | conformal quantile reformulation | 未披露 | 原文實證基線 |
| Trim–DRO | conditional ambiguity set trimming | 未披露 | 原文實證基線 |
| constrained learning／repair | 直接改 training 或投影到 feasible set | 未披露 | 不同路線；本法不重訓 |
| robust／scenario optimization | worst-case 或 scenario approximation | 未披露 | 常保守；本法以 validation 校準 tradeoff |

🎤 **Interview Tip**：正確答是「把 pretrained black-box rule 與 safe reference 做 convex interpolation，把 chance constraint 的 feasibility 檢查降成一維 λ 的 validation selection；保證是 model-agnostic、pathwise，且 DKW／Gaussian 與 conformal 的 guarantee 類型不同」。錯答是「本法直接對 neural network 做 constrained training」或「validation violation 低於 α 就等於 population feasibility certificate」；後者混淆 empirical diagnostic 與 high-confidence bound。

### 7.1 可證偽預測（以下一個晚於 2026-12-22 的 arXiv 版本核對）

- 若後續版本加入非凸且不 star-shaped 的約束、又沒有額外安全參考假設，主定理應需新增條件或退化；若仍宣稱 universal guarantee，即可證偽。
- 若加入換手、交易成本或容量限制的 portfolio backtest，calibrated rule 的 net objective 優勢可能縮小或消失；待後續版本驗證。
- D.8 的 context-dependent λ(x) 若仍只給 test-pass diagnostic、未給 finite-sample certificate，則只能視為 heuristic extension，不能稱 certified。

## §8 · For the Reader

- **因子／組合研究員**：把它當 downside-floor 或 allocation constraint 的 validation wrapper，不是 alpha。先檢查 reference rule 是否過度保守、validation 是否獨立、成本後 objective 是否仍成立。
- **高頻／執行研究員**：本方法不解執行微結構；相對於 per-context robust LP，部署是 forward evaluation 加插值，但未見 capacity、impact、latency 的量化保證。不要把它直接套到 tick-level。
- **LLM-agent／RL 策略**：可作為 black-box policy 的 safe fallback 校準層；需要獨立 validation split 與 known-safe action。若 policy 輸出非凸或 reference 不可得，先確認 star-shaped 條件。
- **研究學生**：重點讀 Assumption 1、Lemma 1、Theorem 2 的 pathwise 語義；不要把「pathwise optimality」寫成 global optimality，也不要把四種 calibrator 的 guarantee 混寫成同一種。

## References

- Lan, Wang & Lam (2026). *Pretrain-Then-Calibrate: Enhancing Optimality-Feasibility Tradeoff in Chance-Constrained Contextual Optimization.* arXiv:2612.37981. https://arxiv.org/abs/2612.37981
- Angelopoulos et al. (2024). Conformal risk control.
- Lam & Qian (2019); Chen et al. (2021). Gaussian validation calibration.
- Massart (1990). DKW inequality.
- Patel et al. (2024). Conformal contextual robust optimization（CPO）.
- Wang et al. (2023). Learning decision-focused uncertainty sets in robust optimization（LRO）.
- Zhao et al. (2024). Conformal predictive programming（CPP）.
- Esteban-Pérez & Morales (2022, 2023). Trim–DRO.
- Campi & Garatti (2008). Scenario optimization.