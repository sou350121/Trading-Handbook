<!-- ontology-5axis data=量价表格 horizon=高频日内 paradigm=强化学习 alpha=组合执行优化 autonomy=全自动黑盒 -->

# AllocFlow 解構（AllocFlow）

> **來源發布**：2026-11-15 · （無 venue） · arXiv [2611.19937](https://arxiv.org/abs/2611.19937)
> **arXiv 原文**：[AllocFlow: End-to-End Portfolio Trading Action Generation from Raw Market Data](https://arxiv.org/abs/2611.19937v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落點為量價表格 × 高頻日內 × 強化學習 × 組合執行優化 × 全自動黑箱；把 raw multi-asset histories 直接映射成 joint signed target book，補上 forecast/alpha 與 portfolio construction 脫節的 prior gap。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `高频日内` | `强化学习` | `组合执行优化` | `全自动黑盒` |

**Status:** v0.5 — 基於arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** AllocFlow 把 raw multi-asset OHLCV 直接映射成完整 signed target book，不再先產 alpha score 再交給 optimizer。核心 trick 是 frozen Kronos representation + cross-asset flow Transformer 生成聯合倉位，先用 AgenticAlpha 的 causal books 做 imitation，再用 group-relative Flow-GRPO 以組合層 Sharpe 精調，並凍結 IL reference。對「預測/alpha 與配置執行脫節」這條軸，它給出一個全自動黑箱的端到端實例。關鍵實證：hourly crypto perp 上 IL→RL 的 annualized net return 27.79%→51.38%、Calmar 0.955→4.043；同一策略未重訓在 2026 年 1–6 月 Calmar 4.90。

**X-Ray.** 它真正解的是介面問題：alpha/forecast 與 position sizing 分離，會讓模型學的目標和交易帳戶要的目標錯位。AllocFlow 把 action 改成完整 signed book，讓 RL 在組合層比較候選書，而不是逐資產打分；frozen Kronos 只是 representation，IL 只是給 RL 一個非隨機的起點。工程上它避開純 RL 從零探索的樣本效率坑，也用 group-relative 同一路徑比較壓住金融 reward 的噪聲。但 envelope 被 hourly、top 20、5 bps、price-taker 鎖住；對 alpha 基線的領先混了完整 pipeline 差異，不能全算成 action head 的因果。對量化讀者，價值在「action interface + reward 對齊」的設計，而非又一個日內印鈔機。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 改動 | 前作 | AllocFlow | 讀者含義 |
|---|---|---|---|
| 動作表徵 | alpha score、optimizer input、trading program、逐資產 action | 一次生成 joint signed weights \(w_t\)，再做 dollar-neutral projection | 決策邊界從「信號」移到「完整 book」 |
| 生成器 | 獨立 per-asset 模型、diagonal Gaussian、AR categorical | cross-asset flow Transformer，\(2N_t+1\) tokens，instrument-ID mapping | 相關資產的 long/short 可以一起決定 |
| 訓練 | forecast/alpha supervised，或 RL from scratch | IL on causal strategy books + Flow-GRPO，frozen IL reference | 先學「像樣的書」，再學「更好的書」 |
| 執行耦合 | signal→optimizer→order 分層 | target book 進 ledger，next bar 生效，5 bps per absolute traded weight；base policy 不讀 holdings | 訓練目標仍是 fixed-book reward，部署是逐小時 target-change |

### 1.2 ⚡ Eureka

**把「投資組合」當成一個聯合動作樣本，而不是 N 個獨立 alpha 分數的事後加權；flow 生成完整 book，GRPO 在同一市場路徑、同一 gross 下比較 book 組成，reward 才對齊 allocation。** 直覺是：若 reward 只鼓勵拉槓桿，policy 會學 leverage；先 normalize 到 \(g_0=0.85\)，group-relative 比的是 composition，不是誰膽子大。

### 1.3 信息流 ASCII 圖

```text
raw OHLCV X_t
  └─ frozen Kronos（coarse/fine tokens）
        └─ 交錯 + shared token → 2N_t+1 tokens
              └─ cross-asset flow head（DiT-style）
                    z0 ~ N(0,I) ── four Euler steps ──► z1
                          └─ w_t = (1/c) P_t z1, c=10, 1^T w_t=0
                                └─ round \hat w_t
                                      └─ ledger: Δw_{t+1}=\hat w_t-\hat w_{t-1}, 5 bps
Stage 1: AgenticAlpha causal books ── IL（FM + score/weight/rank/gross）──► θ_IL
Stage 2: θ_IL frozen reference + Flow-GRPO（G=8, K=10, H=24, g0=0.85）──► θ_RL
```

## §2 · 數學層

📌 **Napkin Formula**

\[
w_t=\frac{1}{c}P_t z_1,\quad P_t=I-\frac{\mathbf{1}\mathbf{1}^{\top}}{N_t},\quad c=10
\]

\[
\mathcal{L}_{\mathrm{FM}}=\mathbb{E}\!\left[\frac{1}{N_t}\left\|v_{\theta}(z_{\tau},\tau;X_t)-(a_t-\epsilon)\right\|_2^2\right]
\]

\[
\mathcal{L}_{\mathrm{RL}}=\mathbb{E}\left[\mathcal{C}(q_{i,k},A_i)+\lambda\mathcal{C}(q_{i,k},B_{i,k})+\beta\mathcal{K}_{i,k}\right],\quad \lambda=0.1,\ \beta=0.004,\ \delta=10^{-3}
\]

**直覺**：\(P_t\) 只移除 common component，迫使 book dollar-neutral；模型仍自己決定相對方向、大小與 gross \(\|w_t\|_1\)。Flow time \(\tau\) 不是 market time \(t\)；推論用 four Euler steps，訓練用 stochastic flow transitions 取得 Flow-GRPO 需要的 likelihood。**Loss/訓練**：IL 係數為 score 1.0、weight 0.5、ranking 0.05、gross 0.1；RL 每 context 抽 \(G=8\) 個 candidate、\(K=10\) transitions、持有 \(H=24\) bars、正規化到 \(g_0=0.85\)；只更新 action head，Kronos 與 IL reference 凍結。**複雜度**：推論 four Euler steps；訓練 \(G=8 \times K=10\)；head 32 layers / 32 attention heads / head dimension 48 / about 1.03B parameters；FLOPs 未披露。

## §2.5 · 帶數字走一遍（Worked Example）

以下為**符號化玩具例（假設/示意）**，只使用原文常數，不引入原文沒有的價格、報酬或績效數字；真實實證留在 §5。

1. 取一個 market context \(X_t\)。Frozen Kronos 對每個 asset 給一對 coarse/fine token；交錯後加 shared token，共 \(2N_t+1\) tokens。
2. 抽 \(z_0\sim\mathcal{N}(0,I)\)。Flow head 以 \(v_{\theta}\) 做 **four Euler steps** 得 \(z_1\)；每一步更新整個 vector，不是逐資產座標獨立抽樣。
3. 解碼 \(w_t=(1/c)P_t z_1\)，\(c=10\)。\(P_t\) 把 common component 減掉，所以 \(\mathbf{1}^{\top}w_t=0\)；但 gross \(\|w_t\|_1\) 仍由模型決定，沒有额外 hard gross cap。
4. 執行時 round 成 \(\widehat{w}_t\)，next bar 生效；ledger 的 action 是 \(\Delta w_{t+1}=\widehat{w}_t-\widehat{w}_{t-1}\)，成本按 **5 bps × \(\|\Delta w\|_1\)**。
5. RL 對同一 context 抽 \(G=8\) 個 candidate，各正規化到 \(g_0=0.85\)，持有 \(H=24\) bars，算 \(R_i=\sqrt{8760}\cdot \mathrm{mean}/\mathrm{std}\)；group-relative advantage 比較同一路徑下的 book 組成。
6. 只更新 action head；frozen \(\theta_{\mathrm{IL}}\) 作 reference；推論回到 **four deterministic Euler steps**。若把這例換成真實資產，結果只能看 §5，不能把示意常數當績效。

## §3 · 數據層

- **市場/頻率**：hourly cryptocurrency perpetual futures；OHLCV + derived amount；1-hour bars；long/short 同費率；每週日以 trailing 60-day traded amount 重選 top 20。
- **樣本外**：Kronos pretraining ends in June 2024；hourly test 為 Nov 2 2024–Dec 31 2025；Jan–Jun 2026 extension 不重訓。完整訓練起訖所讀文本未見；Figure 1 的 01 Jan 2020–31 Dec 2025 是圖說績效窗，不是訓練樣本定義。
- **評估**：423–425 evaluation days across methods；5 bps per absolute traded weight；median half-spread 0.24 bps；原文定義 1 bp = 0.01%、5 bps = 0.05%。
- **容量假設**：price taker，trades do not move prices；high-volume USD-margined perpetual contracts；execution after one bar；target-change ledger。容量曲線、market impact、slippage 模型未披露。
- **數據可得性**：作者稱 granular historical trading records freely and publicly available；exact snapshot、交易所 API 版本、清洗規則未披露。

## §4 · 代碼層

| Repo | Checkpoint | License | 複現難度 | 數據可得性 |
|---|---|---|---|---|
| 未披露 | Kronos-base checkpoint（原文指定）；AllocFlow weights 未披露 | 未披露 | 高：需 frozen Kronos、Flow-GRPO 客製、5 bps ledger；configuration table 有，code 未見 | 公開交易所歷史；exact snapshot 未披露 |

## §5 · 評測 / Benchmark

> 下表「前SOTA」欄只放原文對照**基線**的單一數值，不代表本文宣稱之 SOTA；AllocFlow 欄只取均值，標準差見原文 Table 1。Δ 一律為「本方法 − 對照基線」；MDD 越低越好，負 Δ 代表回撤較低。

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---:|---:|---:|
| 加密永續合約（AlphaGen 基線） | Return (%) ↑ | 35.42 | 51.38 | +15.96pp |
| 加密永續合約（AlphaGen 基線） | Calmar ↑ | 1.720 | 4.043 | +2.323 |
| 加密永續合約（AlphaSAGE 基線） | Return (%) ↑ | 31.30 | 51.38 | +20.08pp |
| 加密永續合約（AlphaSAGE 基線） | Calmar ↑ | 1.340 | 4.043 | +2.703 |
| 加密永續合約（R&D-Agent-Quant 基線） | Return (%) ↑ | 20.69 | 51.38 | +30.69pp |
| 加密永續合約（R&D-Agent-Quant 基線） | Calmar ↑ | 1.117 | 4.043 | +2.926 |
| 加密永續合約（AlphaAgent 基線） | Return (%) ↑ | 29.12 | 51.38 | +22.26pp |
| 加密永續合約（AlphaAgent 基線） | Calmar ↑ | 1.081 | 4.043 | +2.962 |
| 加密永續合約（AgenticAlpha 教師） | Return (%) ↑ | 33.92 | 51.38 | +17.46pp |
| 加密永續合約（AgenticAlpha 教師） | MDD (%) ↓ | 19.57 | 12.81 | -6.76pp |
| 加密永續合約（AgenticAlpha 教師） | Sharpe ↑ | 1.472 | 2.192 | +0.720 |
| 加密永續合約（AgenticAlpha 教師） | Calmar ↑ | 1.733 | 4.043 | +2.310 |

**解讀**：最像 capability 的 Δ 是 IL→RL：同一 frozen encoder、同一 action-head 架構、同一 ledger 下，Return 27.79%→51.38%、MDD 29.10%→12.81%、Calmar 0.955→4.043，這是 reward refinement 最乾淨的證據。對 AlphaGen/AlphaSAGE/R&D-Agent-Quant/AlphaAgent 的 Δ 是完整 signal-to-allocation pipeline 對完整 pipeline，混了 alpha construction 與 allocation rule，不能當 action head 的因果；原文也說最強 alpha 基線 Calmar 1.720。成本面向：主表扣 5 bps，但 reward 用 fixed-book 24-bar gross-normalized Sharpe，部署是逐小時 target-change ledger；作者自己的 deployment-aligned 變體顯示把 gross exposure 或 fees 放進 reward 會降 Calmar（2.76 / 1.98），所以 4.043 不是「成本感知最優」。2026 Jan–Jun 未重訓 extension：Return 62.53、MDD 12.77、Sharpe 2.06、Calmar 4.90；只有六個月且未見多 seed，當穩健性線索而非普遍因果。Kronos pretraining ends in June 2024，早於 hourly test，作者稱 frozen encoder 權重無 test-period information；但 alpha mining 與 IL/RL 訓練邊界未見獨立審計。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations（可定位）

- **§3.1 / Appendix A.2**：dollar neutrality 不等於 beta neutrality、sector neutrality 或 bounded drawdown；evaluated decoder 沒有额外 hard gross cap；grid rounding 可能留下 residual net position。
- **Appendix C.1**：additive drawdown 在此簿記下可超過 100%，不應讀成 funded account 破產後仍可持續；共同算術慣例不等化 fills、rebalancing、asset availability。
- **Appendix C.3**：5 bps 是保守的 base-tier taker fee；maker fee 至多 2 bps 只是 venue 上限描述，主 ledger 仍按 5 bps 對每次 target book 變動收費。
- **§5.5 / Appendix B.4**：deployment-aligned objectives 會降績效；gross-scaled Sharpe 的 MDD 18.1%、Calmar 2.76；fee-aware reward 的 turnover 1.30、MDD 26.0%、Calmar 1.98。
- **§3.1 / §5.5**：base policy input 不含 current holdings；closed-loop variant 加 holdings 後 Calmar 4.59、turnover 1.38；加 no-trade band 後 Sharpe 2.46、Calmar 5.75。這些是不同配置，不能直接套回主表。
- **§5.2**：Figure 3 的兩個反轉窗口只解釋 mechanism，不代表這種 timing 在整個組合中的 frequency。
- **Appendix B.3**：deterministic inference 是 timestamp-seeded repeatability，不是 zero initial noise。

### 6.2 推斷的隱含假設（本頁推斷）

- **Regime 依賴**：只在 2024–2026 的 crypto perpetual futures 上驗證；沒有 equities、futures、FX 的跨市場證據。若市場微結構或 trend/vol regime 改變，4.043/4.90 不應外推。
- **容量/impact**：policy 是 price taker，訓練與回測都不建模自身 impact；top 20 high-volume USD-margined perps 的容量未量化。資金規模放大後，5 bps 與 half-spread 0.24 bps 的假設可能先失效。
- **成本/資金費**：主 ledger 公式只寫 \(g_{t+1}-0.0005u_{t+1}\)；2026 另外按交易所 funding history 結算，作者稱原測試以同法結算仍在 seed 變異內。未見 borrow、滑價、排隊/拒單模型。
- **泄漏**：Kronos pretraining ends in June 2024，test 從 Nov 2 2024 開始；IL/RL demonstrations 與 reward windows 排除 test。這降低了 encoder 泄漏，但 AgenticAlpha 的 alpha mining 訓練截止與特徵可用時點未見逐項審計。
- **Survivorship**：每週以 trailing 60-day volume 因果重選 top 20，entries/exits 進 ledger，已部分避開「用全期選幣」；但交易所 listing/delisting、資料可得性與下市資產處理未見獨立壓力測試。
- **單一 extension**：2026 Jan–Jun 是同一策略、未重訓的單一 extension；主表 RL 有五個 random seeds，2026 未見多 seed 標準差。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| AlphaGen / AlphaSAGE / R&D-Agent-Quant / AlphaAgent | alpha mining + 共同 signal-to-allocation pipeline，非直接 joint book | 未披露 | 完整 pipeline 對比；最強 alpha 基線 Calmar 1.720 |
| Gaussian one-pass Transformer | 同一 GRPO，但 diagonal Gaussian 逐座標擾動，非 flow joint distribution | 未披露 | Calmar at most 1.92 vs flow 4.043 |
| DRaFT（direct differentiable optimization） | 對 deterministic 4-step ODE 反傳同一 reward | 未披露 | Calmar at most 1.74 vs Flow-GRPO 4.043 |
| Pure RL from scratch | 無 IL，直接 group-relative RL | 未披露 | loses 75% per year；4.8× steps 後 gross 4.5× capital |
| Kronos-direct | 用 Kronos next-bar forecast + native long-only top-K | 未披露 | zero-shot 與 LoRA 都虧錢 |
| MARS / ReCAP / DeepAries / classic RL | 在相同 data/split/fee/ledger 從零訓練 | 未披露 | 11 個 pure-RL 方法無一達到 BTC buy-and-hold Sharpe；AllocFlow 為最佳者 Sharpe 的四倍、drawdown 四分之一 |

🎤 **Interview Tip**

- **正確答**：AllocFlow 的 action 是完整 signed target book；frozen Kronos 只給 representation，IL 只做 initialization，RL 用 group-relative 比較同一 path 的 candidate books，frozen IL reference 防止丟掉結構。關鍵 ablation 是同一 GRPO 下 flow vs Gaussian/MLP/AR，以及無 IL 的 pure RL。
- **錯答**：「它就是 Kronos 預測下一根 K 棒再做 mean-variance」——原文明确 Kronos next-bar forecast 直接部署是虧的；「RL 從零開始就能學會」——無 IL 的 control loses 75% per year；「Calmar 4.043 證明所有市場都有效」——只在 hourly crypto perp、top 20、5 bps ledger 上成立。

### 7.1 可證偽預測（期限：2026 年，來源已含此年份）

1. 若官方釋出 code/weights，獨立復現應能在同一 hourly top-20 perp、5 bps ledger 上重現 IL→RL 的 Calmar 方向（0.955→4.043）；若不能，two-stage 的 capability claim 需修正。
2. 若把 action head 換成 parameter-matched Gaussian 並保持相同 GRPO，Calmar 不應超過 flow head；若超過，flow 作為 joint book generator 的必要性被否證。
3. 若同一策略在未見的後續資料上 Calmar 仍接近 4.90，regime robustness 增加；若崩潰，2026 Jan–Jun 的 4.90 更可能是 regime-specific。
4. 若把同一 action interface 搬到 equities/futures、不重新適配仍保留優勢，跨市場 claim 才成立；若不能，envelope 限 crypto perpetual futures。

## §8 · For the Reader

- **因子研究員**：不要把 AlphaGen/AlphaSAGE 的 alpha 當成可轉移 alpha；這篇的 IL 是 initialization，teacher Calmar 1.733 被 RL 4.043 超越。可借鏡的是「book-level reward + group-relative 比較」，不是 alpha 公式本身。
- **高頻執行**：主 ledger 是 hourly、5 bps per absolute traded weight、TO 1.976；這已扣費，但沒有 market impact。若你要實盤，先做 capacity/impact 壓力測試；closed-loop 的 no-trade band（Sharpe 2.46、Calmar 5.75）是另一配置，不能直接當主策略。
- **組合配置**：dollar-neutral 不是 beta-neutral；原文 Appendix A.2 明說 factor exposure 不必為零，且沒有 hard gross cap。看這篇要同時看 gross \(\|w_t\|_1\) 與 factor exposure，不要只看 Calmar。
- **RL 策略 / LLM-agent**：two-stage + frozen reference + flow sampler 是重點；pure RL from scratch 在同樣資料上失敗，parameter-matched Gaussian 也弱。AgenticAlpha 是 AlphaGen/AlphaSAGE alpha 的組合，不是 LLM agent；若你要接 agent，action interface 是 book 而非文字信號。
- **研究學生**：先讀 Table 2（head ablation）、Table 4（teacher variation）、Table 6（encoder/depth）、Table 7（reward）、Table 10（deployment-aligned）、Table 12（2026 OOS）、Table 15（DRaFT）。注意主表是多 seed 均值，2026 是單一 extension。

## References

- 原論文：Annan Wang et al., _AllocFlow: End-to-End Portfolio Trading Action Generation from Raw Market Data_, arXiv:2611.19937v1, 2026. [連結](https://arxiv.org/abs/2611.19937v1)
- Kronos: Shi et al., _Kronos: a foundation model for the language of financial markets_, arXiv:2508.02739.
- Flow-GRPO: Liu et al., _Flow-GRPO: training flow matching models via online RL_, arXiv:2505.05470.
- Flow Matching: Lipman et al., _Flow matching for generative modeling_, arXiv:2210.02747.
- DiT: Peebles & Xie, _Scalable diffusion models with transformers_, arXiv:2212.09748.
- PPO: Schulman et al., _Proximal policy optimization algorithms_, arXiv:1707.06347.
- Alpha101: Kakushadze, _101 formulaic alphas_, arXiv:1601.00991.
- iTransformer: Liu et al., _iTransformer: inverted transformers are effective for time series forecasting_, arXiv:2310.06625.
- 其他 lineage：AlphaGen（KDD 2023）、AlphaSAGE（ICLR 2026）、R&D-Agent-Quant（arXiv:2505.15155）、AlphaAgent（arXiv:2502.16789）、DRaFT（ICLR 2024）; 具體 repo/license 未披露。