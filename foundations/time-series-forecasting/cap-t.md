<!-- ontology-5axis data=量价表格 horizon=中长周期 paradigm=监督回归 alpha=因子挖掘 autonomy=人机协同可解释 -->

# CAP-T 解構（CAP-T）

> **來源發布**：2026-11-15 · Journal of Econometrics · arXiv [2611.19783](https://arxiv.org/abs/2611.19783)
> **arXiv 原文**：[Conditional Asset Pricing Transformer](https://arxiv.org/abs/2611.19783v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：把 conditional asset pricing 的「估條件均值」與「可解釋分解」拆成兩階段：先用 cross-firm attention Transformer 估 f，再對殘差做 local PCA 建 risk／alpha targets，最後用兩個 Transformer 分別學這兩個分量。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `中长周期` | `监督回归` | `因子挖掘` | `人机协同可解释` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** CAP-T 用跨企業 attention 的 Transformer 先估條件期望，再把殘差經 quartic-kernel local PCA 投影成載荷空間，將條件均值拆成 factor risk compensation 與 orthogonal conditional mispricing，並用兩個獨立 Transformer 分別學習後相加預測。核心 trick 是「先估總和，再用殘差局部 PCA 建可分別監督的 risk／alpha targets」。對因子挖掘軸★的意義是：alpha 不再是總回歸的殘差，而是有經濟約束 β(X)ᵀg_α(X)=0 的分量。關鍵實證：引言稱五因子、半年更新下三層 CAP-T(ReLU) 的 mispricing portfolio 淨年化 Sharpe 為 0.85，DNN-varying 至多 0.69、IPCA 0.67；Table 6 Panel B（top-decile conditional-alpha）該架構 K=5 的 SR 為 0.848。

**X-Ray.** 五軸上它是「量價表格 × 中長週期 × 監督回歸 × 因子挖掘 × 人機協同可解釋」的交叉點：把 IPCA 的線性載荷與 DNN-varying 的逐檔非線性，推進到跨公司 attention 的聯合特徵狀態。它解的舊坑不是預測精度本身，而是「只學總和無法區分風險補償與錯誤定價」：用 βᵀg_α=0 把 alpha 定義成載荷空間的正交殘差，讓兩個網絡分頭學。Envelope 很清楚：167 檔平衡面板、月度、Nov 2009–Dec 2020 OOS、long-only、0.002 turnover cost；沒有市場衝擊／容量測試，也沒有把 attention 權重識別成因果經濟鏈接。對量化讀者的意義是：可把 alpha 與 risk 兩個預測頭接不同組合約束，但別把 post-hoc 聚類與 filing 佐證當成結構因果。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 改動 | 前作（IPCA／DNN-varying） | CAP-T | 讀者影響 |
|---|---|---|---|
| 資訊範圍 | IPCA 用公司自身特徵的線性映射；DNN-varying 的 pricing functions 主要用 each firm’s own characteristics | 用整個 cross-section X_{t-1} 的 attention 聯合公司特徵 | 同業／供應鏈／競爭資訊可進入預測；但 attention 是學習關聯，不是預設經濟網絡 |
| 學習目標 | 多數直接學總條件均值，或對分量做後續回歸 | 先用 residual local PCA 建 risk／alpha targets，再用 separate transformers 分別學 | 避免只學不可識別的總和；兩個頭可用不同的 cross-firm 關係 |
| 統計保證 | IPCA 線性；DNN-varying 有結構但非 cross-firm attention | 給 approximation／generalization bounds，追蹤 first-stage error 經 local PCA 與 component learning 的傳播 | 提供 rate，但依賴 manifold、β-mixing、slow variation 等假設 |

### 1.2 ⚡ Eureka

先估總均值，再把殘差的局部共變異投影成載荷空間；投影內是 risk compensation target，投影外的正交殘差是 alpha target——把一個不可識別的總和拆成兩個可分別學習的監督目標。

### 1.3 信息流

```
X_{t-1}（N×P 聯合特徵矩陣）
　│
　▼
Transformer Fθ ──► fhat(X_{t-1})
　│　　　　　　　　　│
　│ y_t　　　　　　　│
　▼　　　　　　　　　▼
νhat = y_t − fhat ──► local PCA（quartic kernel、window m_PCA）
　　　　　　　　　　　│
　　　　　　　　　　　▼
　　　　　　　　　βhat(X_{t-1}) = √N [v_{1,t},...,v_{K,t}]（N×K）
　　　　　　　　　　　│
fhat ─────────────► λhat = (1/N) βhatᵀ fhat
　　　　　　　　　　　│
　　　　　　　　　　　▼
　　　　　　　　gtilde_risk = βhat λhat
　　　　　　　　　　　│
fhat − gtilde_risk ──► gtilde_α
　　　　　　　　　　　│
　　　　　　　　　　　▼
　　　　separate transformers：ghat_α、ghat_risk
　　　　　　　　　　　│
　　　　　　　　　　　▼
　　　　yhat_{T+1|T} = ghat_α(X_T) + ghat_risk(X_T)
```

## §2 · 數學層

📌 **Napkin Formula**

```
y_t = g_α(X_{t-1}) + β(X_{t-1})λ(X_{t-1}) + β(X_{t-1})ζ_t + u_t

E[y_t | X_{t-1}] = g_α(X_{t-1}) + g_risk(X_{t-1})，且 β(X)ᵀ g_α(X)=0

βhat(X_{t-1}) := √N [v_{1,t},...,v_{K,t}]
λhat = (1/N) βhatᵀ fhat
gtilde_risk = βhat λhat
gtilde_α = fhat − gtilde_risk
```

直覺：第一階段只負責估 f；第二階段用殘差的局部二階矩找當期載荷空間，再把 fhat 投影進去。投影內解釋為風險補償，投影外解釋為條件錯誤定價。識別依賴 βᵀg_α=0；載荷矩陣 full column rank，且載荷空間只識別到 nonsingular transformation of factor coordinates。

Loss／訓練：S1 用 least squares 擬合 transformer 估 f；S4 用兩個 separate transformers 分別對 gtilde_α、gtilde_risk 做 least squares。所讀文本未見 optimizer、learning rate、early stopping、regularization 的具體數值；FLOPs／GPU 時數在所讀文本亦未見，supplement.pdf 未提取，待核。

## §2.5 · 帶數字走一遍（Worked Example）

以下僅用原文模擬維度 N=120、P=20、K=5、m_PCA=12 當「維度示意」，數值全部以符號表示，不引入原文沒有的實證數字。

1. 取某一期聯合特徵矩陣 X_{t-1}（N=120、P=20）。第一階段 Transformer 輸出 fhat(X_{t-1})，並用實際 y_t 得殘差 νhat_t = y_t − fhat(X_{t-1})。
2. 對過去 m_PCA=12 個殘差做 quartic kernel 加權；原文模擬設定 bandwidth nine，正權重落在最近八個殘差。得到局部殘差二階矩 Zhat_t。
3. 取 Zhat_t 前 K=5 個 orthonormal eigenvectors v_{1,t},...,v_{K,t}，再按原文縮放為 βhat(X_{t-1})=√N [v_{1,t},...,v_{K,t}]（N×K），使 (1/N)βhatᵀβhat=I_K。這是當期局部載荷空間的估計。
4. 用 λhat = (1/N) βhatᵀ fhat 得 risk target gtilde_risk = βhat λhat；alpha target 為 gtilde_α = fhat − gtilde_risk。由構造，βhatᵀ gtilde_α=0。
5. 兩個 Transformer 分別擬合 gtilde_α 與 gtilde_risk；新狀態 X_T 到來時，預測相加為 yhat_{T+1|T}=ghat_α(X_T)+ghat_risk(X_T)。若要看分解，則分開輸出兩個頭。

## §3 · 數據層

| 層 | 設定 | 備註 |
|---|---|---|
| 模擬面板 | N=120 firms、T=600 periods、K=5 factors、P=20（18 characteristics + intercept） | 10 個 panels；first 80% initial estimation、remaining 20% OOS |
| 模擬訓練 | 360-period rolling training windows、six-period parameter updates、one-period-ahead forecasts | CAP-T 用 preceding 12 dates 的 residual local PCA；quartic kernel bandwidth nine，正權重給最近八個殘差 |
| 實證市場 | 月度 panel spanning 1965-2020；U.S. common stocks listed on NYSE、AMEX、NASDAQ | Returns 來自 CRSP；accounting 來自 Compustat |
| 實證特徵 | 150 firm characteristics，主要來自 Jensen et al. (2023) | 會計特徵按 reporting lag 匹配：fiscal year ending in calendar year t-1 對應 July of year t 到 June of year t+1 的 returns |
| 實證樣本 | balanced panel of 167 firms、670 monthly observations、no missing returns | Characteristics Feb 1965–Nov 2020；paired with excess returns Mar 1965–Dec 2020 |
| 樣本切分 | first 536 observations 為 initial estimation；remaining 134 months（Nov 2009–Dec 2020）為 common evaluation period | 完整 sample filters／市值分組細節所讀文本未列，TBD |
| 成本與約束 | 所有策略 long-only、fully invested；turnover cost 公式 r_{t+1,net}=w_tᵀy_{t+1}−0.002 TO_t，initial turnover 0.5 | forecast-based MV 另有 each asset weight no more than 12%；top-decile alpha 組合權重 proportional to predicted alpha within top decile（17 of 167 firms） | 
| 市場摩擦 | 所讀文本未見市場衝擊／容量曲線；TBD | 成本設定僅為 turnover-based transaction cost |

## §4 · 代碼層

| Repo | Checkpoint | License | 複現難度 | 數據可得性 |
|---|---|---|---|---|
| 所讀文本未見 GitHub／URL | 未披露 | 論文 arXiv 頁標示 CC Zero；代碼授權未披露 | 高（本頁推斷：rolling 兩階段、local PCA、三個 Transformer pipelines） | CRSP／Compustat 需授權；模擬 DGP 可重寫，但文本未給完整 code |

## §5 · 評測 / Benchmark

> 前SOTA 為模板欄名；本表逐一列出具名基線，**未把多個基線合成一個 SOTA 區間**。Δ 只在末欄，定義為「本方法 − 前SOTA／基線」；RMSE／d_proj 越低越好，故負 Δ 表示本方法誤差較低。不同表、不同 K、不同成本／配置不互算。

| 數據集/市場 | Metric | 前SOTA／基線 | 本方法 | Δ |
|---|---:|---:|---:|---:|
| 模擬 OOS；DNN-varying 1層 → CAP-T(Softmax) 1層 | Returns RMSE（×10^3） | 37.3789 | 36.5364 | -0.8425 |
| 模擬 OOS；DNN-varying 1層 → CAP-T(Softmax) 1層 | Total R²（%） | 0.4200 | 4.8601 | 4.4401 pp |
| 模擬 OOS；IPCA → CAP-T(Softmax) 1層 | Returns RMSE（×10^3） | 37.6078 | 36.5364 | -1.0714 |
| 模擬 OOS；DNN-varying 3層 → CAP-T(ReLU) 2層 | Mispricing RMSE（×10^3） | 5.0864 | 1.0551 | -4.0313 |
| 模擬 OOS；DNN-varying 1層 → CAP-T(Softmax) 3層 | Loading-space d_proj（越低越好） | 0.7869 | 0.1169 | -0.6700 |
| 實證 K=5、M=6；DNN-varying 3層 → CAP-T(Softmax) 2層 | Total R²（%） | 0.6238 | 1.6652 | 1.0414 pp |
| 實證 K=5、M=6；DNN-varying 1層 → CAP-T(Softmax) 2層 | Risk R²（%） | 0.7487 | 1.2805 | 0.5318 pp |
| 實證 K=7、M=6；DNN-varying 3層 → CAP-T(ReLU) 3層 | Mispricing R²（%） | <0 | 0.8989 | — |
| 實證 K=5、Panel A；DNN-varying 3層 → CAP-T(ReLU) 3層 | Net SR（forecast MV） | 1.064 | 1.136 | 0.072 |
| 實證 K=5、Panel B；DNN-varying 1層 → CAP-T(ReLU) 1層 | Net SR（top-decile alpha） | 0.687 | 0.854 | 0.167 |

**解讀。** 模擬的 Δ 是比較乾淨的 capability 證據：DGP 已知真實 g_α、g_risk 與載荷空間，CAP-T 在 mispricing RMSE、risk RMSE、loading-space d_proj 上拉開與 DNN-varying／IPCA 的距離，且原文 §4.1 陳述六個 CAP-T 規格在五個誤差量與 Total R² 都優於兩個基線。但這個 DGP 有平滑旋轉載荷、exact manifold、Gaussian innovations；不能直接外推到跳躍載荷或非平穩 regime。

實證的 Δ 更接近「樣本內可交易性」而非結構因果：OOS 只有 167 檔平衡面板、134 個月（Nov 2009–Dec 2020），long-only、0.002 turnover cost；forecast-based MV 另有 12% 權重上限，top-decile alpha 組合則按預測 alpha 在 top decile 內比例配置，未共用該 12% cap。Table 6 Panel B 的 top-decile alpha 組合使用預測 alpha 選股；原文說 evaluated sample 中 selected alpha forecasts 全為正，這使 long-only 選股可能吃到樣本期的 alpha 水準。attention 聚類與 filing 佐證是 post-hoc 經濟解釋，不是 attention 權重的因果識別。所讀文本未見 explicit leakage test；但 rolling origin 與 accounting lag 的描述符合「只用 T 以前資訊」的設計。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations

| 作者限制 | 原文章節 | 內容 |
|---|---|---|
| 依賴 structured firm characteristics | §5 Conclusion | 當前實現只用結構化公司特徵；作者提出可擴充 financial text／images，並需 inference accounting for uncertainty across learning stages under temporal dependence。 |
| exact-support manifold 為理論簡化 | §3 Assumption 1 討論 | 作者稱 exact-support condition 主要為 theoretical simplicity，原則上可放寬到近似 manifold，但需額外 regularity。 |

其餘在所讀文本中未見作者以可定位段落系統性列出容量、市場衝擊、不同 universe 的限制；圖表／附件待核。

### 6.2 推斷的隱含假設（本頁推斷）

| 隱含假設 | 為何重要 | 若失效 |
|---|---|---|
| balanced panel of 167 firms、no missing returns 不引入選擇偏差 | 平衡面板便於估計，但排除缺失／下市公司可能造成 survivorship-like selection | OOS R² 與 Sharpe 可能偏樂觀；本頁推斷，原文未給 delisting／NaN 的敏感度 |
| 2009-2020 evaluation period 的 alpha／risk 映射可外推 | 這是 common evaluation period | 不同 regime 下 alpha 分量可能不穩定；未見跨 regime 檢驗 |
| local PCA 的 slow variation 假設成立 | Assumption 4 要求載荷在窗口內緩慢變動 | 載荷跳躍時，risk target 與 alpha target 會互相污染 |
| βᵀg_α=0 的識別等於「真正的錯誤定價」 | 這是分解的定義 | alpha 只是載荷空間的正交殘差；若真實 alpha 與載荷相關，分解會把部分 alpha 歸到 risk |
| long-only、0.002 turnover cost 足以代表可交易性；MV 另有 12% cap，alpha selection 則無此 cap | 這是 portfolio 評估的全部摩擦設定 | 大資金／高換手時市場衝擊未計；原文未給 breakeven cost 或容量曲線 |
| attention 學到的公司關聯有經濟意義 | 作者用 clustering、filing、characteristic similarity 佐證 | 這是 association 而非 causal link；不能用 attention 權重直接做供應鏈交易 |

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| IPCA（Kelly et al., 2019） | 線性 characteristic→loading；無 cross-firm attention；無 separate alpha／risk targets | 未核 | 原文基線；Table 2／3／4／5／6 均有對照 |
| DNN-varying（Fan et al., 2026） | 非線性 per-firm pricing functions + local PCA；pricing functions 主要用 each firm’s own characteristics | 未核 | 原文基線；working paper revised February 2026；first circulated in 2022 |
| AI asset pricing models（Kelly et al., 2026） | attention 放進 stochastic discount factor estimation；不是 conditional expected return 的 alpha／risk 分解 | 未核 | NBER Working Paper 33351；revised June 2026；first issued January 2025 |
| Autoencoder asset pricing（Gu et al., 2021） | conditional autoencoder 建模 nonlinear factor exposures；非 cross-firm attention + identified decomposition | 未核 | 原文 lineage；非直接 benchmark |
| CAP-T（本法） | cross-firm attention + residual local PCA + separate component transformers | 未披露 | 本頁主題；arXiv 2611.19783v1 |

🎤 **Interview Tip**

- **正確答**：CAP-T 的兩個 Transformer 不是端到端聯合訓練；第一階段只估 f，殘差經 quartic-kernel local PCA 得 βhat，再用 λhat=(1/N)βhatᵀfhat 建 risk target，alpha 是正交殘差；第二階段才分頭學兩個 target。它的經濟解釋來自 βᵀg_α=0 的識別約束，不是 attention 權重本身。
- **錯答**：「CAP-T 用 attention 直接學出 causal firm network」「Sharpe 0.85 證明可容量化大資金」「alpha 就是真實錯誤定價」——這些都超出原文；原文只說 attention representations 與 filing／characteristic similarity 有支持，且 portfolio 只用 167 檔、134 個月、0.002 turnover cost。

### 7.1 可證偽預測

- 在 2026-11-15 之後的下一個 arXiv 版本（v2）或期刊定稿前，若作者主張 cross-firm attention 是主要增益，應補「同架構 attention-off／shuffled-firm」ablation；所讀文本未見，待核。
- 若 §5 的 text／images 擴充被實現，應報告新模態對 risk 與 alpha 的增量 OOS R²，以及跨學習階段的不確定性；否則該 extension 仍屬未驗證。
- 若 net Sharpe 優勢不是樣本／容量假象，應在擴大 universe、加入市場衝擊、或不同 OOS 視窗後仍保留；文本只給 167 檔、134 個月、0.002 cost，未給容量曲線或 breakeven cost。

## §8 · For the Reader

- **因子研究員**：把 CAP-T 當「alpha／risk 雙頭」的 supervised decomposition 模板，而不是新的 end-to-end 黑箱。優先復現 S1→S3 的 target construction，確認 βhatᵀgtilde_α 是否數值上接近零；再比較 separate heads 與直接學 f 的 OOS R²。
- **高頻執行**：本文是月度、long-only、0.002 turnover cost；沒有日內／市場衝擊。若要做執行，先補容量曲線與 impact model，別把 0.85／0.848 的 Sharpe 直接當可交易上限。
- **組合配置**：Table 6 的 forecast-based MV 與 top-decile alpha 是兩種不同約束；前者用 covariance 且有 12% cap，後者用 ranking、按預測 alpha 在 top decile 內比例配置。可把 risk head 接 risk budgeting、alpha head 接 long-only 選股，但需重新估 turnover 與兩種策略各自約束的敏感度。
- **LLM-agent／研究學生**：這篇的價值在「兩階段目標構造」與「error propagation bounds」的組合。若要做 agent 文獻回顧，應把 CAP-T 放在 IPCA→DNN-varying→cross-firm attention 的 lineage，而不是泛泛的「Transformer 預測股票」。
- **RL 策略**：CAP-T 給的是條件期望分解，不是 policy learning；若拿 alpha head 當 reward shaping，需另做 off-policy 評估。文本未給 RL 實驗，TBD。

## References

- 原論文：Hao Fu, Xinbing Kong, Zeyu Li, Junfan Mao, “Conditional Asset Pricing Transformer,” arXiv:2611.19783v1 [stat.ML], 15 Nov 2026; Journal of Econometrics. [abs](https://arxiv.org/abs/2611.19783) · [pdf](https://arxiv.org/pdf/2611.19783v1)
- Lineage：Fan et al. (2026), “Structural deep learning in conditional asset pricing,” working paper, revised February 2026; first circulated in 2022.
- Lineage：Kelly, Pruitt, and Su (2019), “Characteristics are covariances: a unified model of risk and return,” Journal of Financial Economics.
- Lineage：Su and Wang (2017), “On time-varying factor models: estimation and testing,” Journal of Econometrics.
- Lineage：Gu, Kelly, and Xiu (2020), “Empirical asset pricing via machine learning,” The Review of Financial Studies; Gu, Kelly, and Xiu (2021), “Autoencoder asset pricing models,” Journal of Econometrics.
- Lineage：Havrilla and Liao (2024), “Understanding scaling laws with statistical and approximation theory for transformer neural networks on intrinsically low-dimensional data,” NeurIPS.
- Lineage：Vaswani et al. (2017), “Attention is all you need,” NeurIPS; Kelly et al. (2026), “Artificial intelligence asset pricing models,” NBER Working Paper 33351.
- 來源鏈接：arXiv HTML／PDF 可讀全文（本次輸入）；supplement.pdf 未提取，圖表／附件待核。