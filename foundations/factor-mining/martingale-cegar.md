<!-- ontology-5axis data=量价表格 horizon=日频波段 paradigm=元学习搜索 alpha=因子挖掘 autonomy=Agent自主演进 -->

# Martingale-CEGAR 解構（Martingale-CEGAR）

> **來源發布**：2026-12-16 · （無 venue） · arXiv [2612.26143](https://arxiv.org/abs/2612.26143)
> **arXiv 原文**：[Sequential Admission and Predictive Participation of Symbolic Rules in Self-Evolving Agents under Delayed Feedback](https://arxiv.org/abs/2612.26143v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落在「量價表格／日頻波段／元學習搜索／因子挖掘／Agent 自主演進」。它解的是 delayed-feedback 下「規則尚未等到 holding-period return label 結算，能否先以可逆權重參與、何時才正式准入」這個 prior gap。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `日频波段` | `元学习搜索` | `因子挖掘` | `Agent自主演进` |

**Status:** 基於 arXiv 原文（有原文則以原文為準）。細節待升。
**TL;DR:** 提出 Martingale-CEGAR，把可逆試用權重（probation）與正式結構准入（formal commitment）解耦，在日頻與五日雙時鐘下用三階段虛擬超鞅支配已實現有效分數，控制正式促銷的 online FDR 與 true-null 試用權重比。核心 trick 是按最小結算滯後交錯子流，日頻累積證據、日內 latch、五日期限 commit，並以跨流平均虛擬財富 \(1/\alpha_j\) 橋接 latch 到 commit 的空窗。關鍵實證：CSI 500 的 CalAbs 下 CART 與 LLM 全軌跡促銷 18 與 20 個節點，5 日 RankIC 為 0.05869 與 0.05961，但 full-sample Net Sharpe 為 +0.2042 與 +0.1922，且配對 95% CI 跨 0；四個 BalancedIUT 路徑均為 0 促銷。

**X-Ray.** 這篇的價值不在「又一個 LLM 選因子」，而在把 **delayed feedback 下的 sequential admission** 寫成可證明的 online testing 問題：試用權重可逆、正式促銷不可逆，兩者用不同 estimand 分開控制。它解掉舊工程坑——日頻證據與五日 commit 不同步、latch 後 production wealth 凍結但 opposite-stream in-flight bet 仍未結算、shadow 權重可能被 null 規則長期佔用。對量化讀者，最重要的教訓是：**促銷數、正式參與率、RankIC、Net Sharpe 是四層不同量，不能互相代替**；BalancedIUT 的 0 促銷不是「沒有 alpha」的證據，而是 joint gate 下樣本內幾乎不開門。它的 envelope 很清楚：Theorem 1–2 的 online FDR／SupFDR 與 Theorem 3 的 shadow-ratio 界都只落在 Assumption A1 條件下，Theorem 3 更限定 pre-specified fixed time 與 stock，Theorem 4–5 也各有 single-detector／legal comparator 條件，皆非 live market FDR；實證是歷史重放與 read-only LLM cache，不是 live forward blind test。相對 matched no-risk／low-turnover baseline 沒有 consistent 優勢，不能泛化成無任何基線改善——原文在 CSI 300 2018–2026 full sample 另有 Deep-Tail vs Legacy Tight (Tier 0) 的 ΔNetSR=+0.5254、Holm p=0.0020。對做因子挖掘的讀者，這是一套「准入控制層」而非「alpha 生成器」，可直接移植到任何 candidate rule 的 shadow→active 流程，但别把它當成收益保證。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 面向 | 前作／鄰近線 | Martingale-CEGAR 的改動 |
|---|---|---|
| 規則准入 | Qu et al. [23]：LLM factor proposal 與 frozen statistical referee 分離，偏 flat factor screening | 從 flat screening 擴到 local symbolic-tree edits（macro split、leaf re-metric reset），並加入 bounded reversible probationary participation |
| 線上多重檢定 | Xu & Ramdas [32,33]：asynchronous online e-LOND、dynamic online testing、SupFDR | 以 modulo-\(d\) interleaved substreams 對齊 minimum causal settlement lag；日頻 latch 後等五日 boundary commit，且不假設 cross-stream independence |
| 子樹／專家聚合 | MLHAT [9]、growing experts [20]、sleeping experts [10,14,17] | 明確分離 reversible shadow slot weights、monotone cumulative formal promotions \(R_t\)、active-tree aggregation weights，分別給條件界與 trajectory certificate |
| 延遲結算下的統計耦合 | 既有 per-stream e-process domination 難直接套用 | Proposition 1 將 SHADOW 切成 unlatched、latched-pending-commit、latched-retired；pending 期間改用 cross-stream virtual mean wealth \(1/\alpha_j\) 橋接 |

### 1.2 ⚡ Eureka

一句話：**把「試用」做成可逆的 shadow 權重，把「准入」做成不可逆的 commit；日頻只看證據、五日才收結構，並用三階段虛擬超鞅把 latch 後的 in-flight 結算缺口補起來。**

直覺：latch 時觸發流已經達到 \(d/\alpha_j\)，且該流沒有重複 in-flight bet，所以其虛擬財富在 latch 後不再下注、維持在門檻之上；即使 opposite stream 的舊 bet 結算吃虧，跨流平均仍至少 \(1/\alpha_j\)，足以讓任何 per-stock shadow weight \(w_{j,t,i}\in[0,1]\) 被 \(\alpha_j\bar W^{\mathrm{virt}}\) 支配。

### 1.3 信息流

Candidate rule（macro split / leaf re-metric）
→ 分配 finite budget \(\gamma_j\)，得 \(\alpha_j=\min(1,\alpha\gamma_j(1+R_{b_j}^-))\)
→ 日頻 clock（\(d_{\mathrm{daily}}=2\) trading days）：odd/even 子流累積 \(Z_a\)／\(Z_c\)
→ 若 active、stream count \(\ge 8\)、stream wealth \(\ge d/\alpha_j\)：**latch**
→ latched-pending-commit：日頻 production wealth 凍結，shadow 權重仍可貢獻
→ 五日 clock（\(d=2\) epochs）：結算 epoch \(k-2\)、commit latched promotions、生成 epoch \(k\) forecast
→ ACTIVE tree 聚合 \(p_{\mathrm{active}}\)；shadow blend 成 \(p_{\mathrm{agg}}\) → downstream portfolio
→ retired／hibernated 不再增加 \(R_t\)，shadow weight 歸零

## §2 · 數學層

📌 **Napkin Formula**

\[
\widetilde W_{u,j,s,r}=\widetilde W_{u,j,s,r-1}\bigl(1+\lambda^{\mathrm{virt}}_{u,j,s,t_{s,r}}Z^{\mathrm{eff}}_{u,j,t_{s,r}}\bigr),\qquad
\alpha_j=\min\!\bigl(1,\ \alpha\gamma_j(1+R_{b_j}^-)\bigr)
\]

\[
c_{j,t}=\min\!\bigl\{1,\ \alpha_j\max(0,\bar W_j(t)-1)\bigr\},\qquad
p_{\mathrm{agg},t,i}=\Bigl(1-\sum_j w_{j,t,i}\Bigr)p_{\mathrm{active},t,i}+\sum_j w_{j,t,i}q^{\mathrm{cal}}_{j,t,i}
\]

直覺：\(\widetilde W\) 是 virtual proof supermartingale，不是 production ledger；\(\alpha_j\) 是按 birth clock 鎖定的 slot-level level；\(c_{j,t}\) 把 settled cross-stream mean wealth 轉成 per-stock shadow cap，確保 true-null shadow ratio 在固定 \(t,i\) 被 \(\alpha\) 控制。複雜度：原文未給 asymptotic complexity；工程上主要是逐日更新與五日期限掃描，TBD／未披露。

Loss／訓練細節：root 用 two-timescale long-anchored ridge，fast-decay age weights \(\omega_m=0.995^{\Delta k_m}\)，observation cap \(240{,}000\) stock-epoch rows，base ridge \(\lambda_0=1200\,g(b)\)；child 用 residual ridge，\(\lambda_v=420\,g(b_v)\)，raw score clip 到 \([0.05,0.95]\)，calibration 用 online empirical-Bayes slope shrinkage（prior strength \(0.15\)，slope clip 到 \([0.05,0.65]\)）。這些是模型細節，不是 FDR 保證本身。

## §2.5 · 帶數字走一遍（Worked Example）

以下用原文 Appendix B.1 的 **示意路徑**，不是實證結果；數字皆為原文示意值。

1. 設 \(d=2\)、\(\lambda=1/2\)、\(\alpha=0.95\)，single slot \(\gamma_1=1\)，門檻 \(2/0.95\approx 2.1053\)。
2. 五個分數 \(Z_2,\dots,Z_6=(-1,+1,+1,+1,-1)\)；even stream 收到 \(-1,+1,-1\)，odd stream 收到 \(+1,+1\)。
3. 到 \(t=7\) 結算 step 5 時，odd-stream wealth 達 \((3/2)^2=9/4\ge 2/0.95\)，觸發 latch；even-stream production wealth 凍結在 \(3/4\)。
4. 到 \(t=8\)，pre-latch 的 even-stream in-flight bet \(Z_6=-1\) 結算，虛擬 even-stream wealth 掉到 \(3/8<3/4\)：這就是「per-stream domination 在 pending 期間失效」的路徑。
5. 但 cross-stream virtual mean 為 \((9/4+3/8)/2=21/16>20/19=1/\alpha_1\)，因此 Proposition 1 的 pending-commit 下界成立，shadow weight 仍被 \(\alpha_j\bar W^{\mathrm{virt}}\) 支配。

## §3 · 數據層

- 市場／頻率：中國 A 股 CSI 300 與 CSI 500 成分股；日頻 open-to-open 與五日 epoch 雙時鐘。
- 樣本：2016–2017 為 warmup（84 個五日 epoch）；2018 至 2026-12-03 結算為 evaluation，432 個五日 evaluation epochs；合計 516 epochs（514 settled epochs 用於 trajectory certification），2,163 個 daily net returns。
- 缺失處理：五日 clock 的 missing endpoint returns imputed to zero；日頻 admission clock 只在有效 opening prices 的股票上算 cross-sectional median。原文 Table 3：CSI 300 有 277/2,163 (12.8%) 交易日含至少一個 invalid daily label；CSI 500 為 501/2,163 (23.2%)。
- 樣本外／容量：2021–2025 與 2026 是 non-overlapping revealed historical windows，不是 live forward blind test；2018–2020 development window 同時用於 tail-tier selection 並進入 full-sample tests。容量假設未披露。費用為 baseline slippage-inclusive schedule：2.5 bps commission、0.1 bps transfer fee、5.0 bps one-way slippage、stamp duty 10.0/5.0 bps（前／後），即 7.6 bps buy / 12.6 bps sell。

## §4 · 代碼層

| Repo | Checkpoint | License | 複現難度 | 數據可得性 |
|---|---|---|---|---|
| TBD（原文未給公開 repo） | TBD | TBD | 高：需重作雙時鐘、三階段 virtual accounting、tree lifecycle、read-only LLM cache 與 PDE audit；原文稱源碼／凍結配置／摘要輸出／去識別化審計日誌保存於研究檔案 | 商業行情面板、私有 API 憑證、未去識別化 raw cache 不分發；LLM 為 326 unique pre-recorded sanitized responses，零 live network calls |

## §5 · 評測 / Benchmark

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---:|---:|---:|
| CSI 500 CalAbs | 5 日 RankIC | 0.05869 | 0.05961 | +0.00092 |
| CSI 500 CalAbs | Net Sharpe | +0.2042 | +0.1922 | -0.0120 |

**注意**：本表沒有外部 SOTA；「前SOTA」欄填的是原文同一框架內的 CART proposer 基線，本方法是 LLM proposer。兩者共用相同 gating 與 low-turnover execution，不可把它讀成跨文獻 SOTA 對比。

解讀：LLM 的 5 日 RankIC 高 0.00092，但 full-sample Net Sharpe 低 0.0120；原文又稱 full-sample geometric annualized net return 為 +2.09% 與 +1.87%，LLM 低 0.23 percentage points（以未四捨五入 ledger 計）。更重要的是，跨兩個 pool、三個 historical windows 的六個 paired 95% CI 對 proposer Net Sharpe difference 全跨 0；這代表 **RankIC 的點估計優勢沒有轉成可分辨的 Net Sharpe 優勢**，不能寫成「LLM 顯著提升交易績效」。CSI 500 CalAbs 的正式非 root 參與為 393/432 與 357/432 epochs；CSI 300 兩者各促銷 1 個 evaluation node。四個 BalancedIUT 路徑均 0 促銷，但仍有 shadow participation，這說明 joint gate 的零促銷不是「無預測力」的等價命題。成本、look-ahead、sample overlap 的風險見 §6；原文已用 PEEK 64/64 陽性控制與 joint gate 0/64 做單路徑診斷，但作者明確說這不能驗證市場 Assumption A1。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations（原文 §6.2）

- **Assumption A1 不可驗證**：真實市場沒有可觀察 true-null labels；birth-measurable persistent true-null condition 是統計建模假設，不能由軟體檢查或單路徑 fixed-stream circular-permutation 診斷驗證。label exchangeability 對 Brier scoring 不足；informative endpoint missingness 可使 expected wealth 達 1.45>1。引用 CEGAR 只是概念啟發，不主張 formal-verification completeness 或 termination。
- **Estimand 不可混用**：comparative null \(\mathcal H_0^c\) 由 rescaled score \(Z_c\) 定義，不推廣到 zero mean AUC difference、RankIC gain 或 trading-return gain；Theorem 1（CalAbs）只控制 \(\mathcal H_0^a\)，不控制 \(\mathcal H_0^c\)。\(\sum_j\gamma_j\le 1\) 不蘊含 \(\sum_j\alpha_j\le\alpha\)。
- **Theorem 3 的固定時點限制**：cross-stream mean virtual wealth 在 global calendar filtration 下未必是 supermartingale，因此 bound 只在 pre-specified fixed time \(t\) 與 stock \(i\)，不是 arbitrary stopping times，也不是 hard per-period total shadow-weight cap \(\le\alpha\)、capital cap 或 drawdown cap。
- **Theorem 4／5 的範圍**：Theorem 4 只涵蓋 single detector with pre-decision eligibility，不含 newly promoted nodes 的 same-epoch reuse、tree-wide earliest alarm、post-cooldown waiting；Theorem 5 針對 ex-post legal comparator trajectories，fixed \(\beta\) 產生 linear stay term，bound 本身不蘊含 vanishing average regret。514-epoch trajectory certificates 報的是 certificate tolerances，不是 row-wise empirical maximum errors；不推廣到 \(p_{\mathrm{agg}}\)、portfolio Sharpe 或 live market FDR。
- **歷史重放與 cache**：2021–2025 與 2026 是 revealed historical windows，不是 live forward blind tests；2026 面板 is_st 全記 normal，部分成分更新在 weight-snapshot dates 生效，rights-issue／delisting tables carried forward。LLM proposer 與 risk advisor 都是 read-only replay 的 326 unique pre-recorded sanitized responses，不等於 live external regeneration。
- **缺失與推論範圍**：五日訓練／評估用 zero-imputation；模型未在替代 missing-data conventions 下重訓，不能估計 ranking 是否改變。2018–2020 development 同時選 tier 又進 full-sample；CSI 300／500 共享 A 股 macro regimes、non-stationarity、serial correlation。paired circular block bootstrap conditions on fixed realized return paths，不含 re-proposing、retraining、re-selecting tiers 的 variance；60 個 contrasts 以 6 個 within-family Holm families 調整，且每 family 含 5 個 post-hoc exploratory contrasts。六個 zero-spanning CIs 不是 superiority，也不是 equivalence／non-inferiority test。
- **多參數 bundle**：Balanced finite budget vs short-budget、BalancedIUT vs CalAbs、2026 low-fee schedule、Settings I→II→III 都同時改多個參數或實作，不能做 single-parameter causal attribution。Pair 2b 同時改 predictor 與 risk tier，不能單獨證明 advisor、LLM 或 option-rule 的優勢；deep-tail 相對 no-risk baseline 沒有 consistent advantage；沒有 exposure-matched simple stop-loss baseline。

### 6.2 推斷的隱含假設（本頁推斷）

- **Regime 依賴**：CSI 300／500 共享 A 股 macro regime；把 2018–2026 的促銷與 shadow 行為外推到其他市場或更高波動 regime，需重驗 A1 與 exchangeability（本頁推斷）。
- **容量與成本**：原文給 fee schedule，但沒有 market-impact／capacity 曲線；low-turnover 20/60 rank buffer 與 3/12 日 rebalance cadence 的成本假設只覆蓋給定 schedule，不能外推到更大 AUM（本頁推斷）。
- **數據泄漏**：read-only sanitized cache、PEEK 64/64 與 joint gate 0/64 只排除該強 look-ahead construction 的單路徑偵測；不能證明所有 vendor timestamp 對齊、所有 adaptive multi-candidate 泄漏都已排除（原文 §6.2 亦明示；本頁推斷）。
- **Survivorship／point-in-time**：CSI 300／500 成分與 2026 面板的 is_st、weight-snapshot dates、carried-forward rights-issue／delisting tables 可能帶來 survivorship 與 point-in-time 風險；原文只說 internal prefix-truncation／alignment checks 不驗證每個 vendor field 的原始發布時間（本頁推斷）。
- **單一樣本排序**：CART 與 LLM 的促銷數、RankIC、Net Sharpe 差異不應寫成所有模型／所有市場的必然因果；六個 CI 跨 0 只表示此樣本下不可分辨（本頁推斷）。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Qu et al. [23]：LLM factor proposal + frozen referee | flat factor screening、admission waiting cost；無 local symbolic-tree probation weight | arXiv 公開；代碼未核 | 最近鄰；本文擴到 tree edits 與可逆 shadow |
| Xu & Ramdas [32,33]：online e-values、asynchronous e-LOND、SupFDR | 多檢定 online FDR／time-uniform bound；無雙時鐘 latch/commit 與 shadow weight ratio | 公開論文；實作未核 | 理論基礎；本文加三階段 virtual domination |
| MLHAT [9]／sleeping experts [10,14,17] | alternate subtrees、growing expert pools、tracking regret | 公開論文；實作未核 | 聚合層鄰近；本文分離 formal／shadow weights |
| Henzi & Ziegel [13]／Choe & Ramdas [4] | forecast performance sequential inference、cross-filtration evidence | 公開論文 | 推論工具；本文處理 delayed settlement coupling |

🎤 **Interview Tip**

- **正確答**：先講清楚兩個 estimand——formal-promotion online FDR／SupFDR，以及 fixed-time true-null shadow weight ratio；再講 CalAbs 控制的是 \(\mathcal H_0^a\)，CalIUT 控制的是 union null \(\mathcal H_0^\cup\)，不是「所有 alpha 都保證」。最後說 BalancedIUT 的 0 促銷與 CalAbs 的促銷是不同 gating 下的結果，不能拿促銷數直接當 alpha 強弱，也不能把 RankIC 點估計當 Net Sharpe 改善。
- **錯答**：「LLM 的 RankIC 高 0.00092，所以 Net Sharpe 一定更高」；「BalancedIUT 零促銷證明沒有泄漏」；「Theorem 1 證明 live market FDR 被控制」；「shadow ratio bound 是硬性總倉位上限」。這些都混淆 estimand、把單路徑診斷當市場假設驗證，或把 fixed-time bound 當 arbitrary stopping cap。

### 7.1 可證偽預測

以 2026-12-03 結算日之後的新樣本重放為準（本頁預測，尚待驗證）：

1. 在相同 CalAbs 門檻與相同 fee schedule 下，CSI 300／CSI 500 仍會出現正式促銷；BalancedIUT 在相同 joint gate 下仍可能錄得 0 促銷，但這不應被解讀為無預測力。
2. 若把 CalAbs-LLM 與 CalAbs-CART 的 Net Sharpe 差做 paired block bootstrap，95% CI 仍可能跨 0；若跨 0，不能宣稱 proposer 優越。
3. 若把 read-only LLM cache 換成 live external regeneration 而未重訓／重驗 Assumption A1，formal-promotion FDR 與 shadow ratio 保證不應自動沿用。

## §8 · For the Reader

- **因子研究員**：把這篇當「准入控制層」讀，不是 alpha 生成器。重點是 delayed label 下的 latch/commit 設計與 \(H_0^a\)／\(H_0^c\) 區分；若要復現，先固定資料時鐘與 endpoint validity mask，再談 FDR。
- **高頻執行**：不適合直接搬到 intraday HFT；它的時間尺度是日頻與五日 epoch，且 broker clock 是 prior-close frozen intents。可借的是「決策 close → 執行 open」的因果凍結與 corporate-action 先結算順序。
- **組合配置**：看 Net Sharpe 的 paired CI，不要只看 RankIC 或促銷數；deep-tail free-boundary 在原文中是 extreme-tail guardrail，不是 frequent market-timing overlay，且相對 no-risk baseline 沒有 consistent advantage。
- **LLM-agent 研究者**：sanitized feedback 只給 operation type、predicate feature names、leaf feature names、rejection status，不給 raw numeric thresholds 與 wealth values；read-only cache 的 326 unique responses 不是 live agent。要主張 agent 自主演進，需另外做 live regeneration 與 leakage audit。
- **RL／online learning 學生**：讀 Proposition 1 的三階段切分與 pending 期間的 \(1/\alpha_j\) 橋接；這是把「delayed settlement」與「irreversible commitment」拆開的乾淨範例，但記得 Theorem 3 只 fixed-time、Theorem 5 只 ex-post legal comparator。

## References

- 原論文：Weiran Zhao, Ting Gao. _Sequential Admission and Predictive Participation of Symbolic Rules in Self-Evolving Agents under Delayed Feedback._ arXiv:2612.26143v1, 2026. https://arxiv.org/abs/2612.26143
- Ville [29]：_Étude critique de la notion de collectif_, 1939.
- Waudby-Smith & Ramdas [30]：_Estimating means of bounded random variables by betting_, JRSS-B, 2024.
- Xu & Ramdas [32,33]：dynamic online multiple testing; online multiple testing with e-values, 2022/2024.
- Henzi & Ziegel [13]：_Valid sequential inference on probability forecast performance_, Biometrika, 2022.
- Choe & Ramdas [4]：_Combining evidence across filtrations_, arXiv:2402.09698, 2024.
- Qu, Chen & Wang [23]：_Propose, don't judge: An anytime-valid referee for LLM agents that mine investment factors_, arXiv:2609.27051, 2026.
- Esteban et al. [9]：_Hoeffding adaptive trees for multi-label classification on data streams_, arXiv:2410.20242, 2024.