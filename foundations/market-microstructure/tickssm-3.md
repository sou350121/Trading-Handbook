<!-- ontology-5axis data=微观盘口 horizon=高频日内 paradigm=监督回归 alpha=端到端表征 autonomy=全自动黑盒 -->

# TickSSM 3 解構（TickSSM 3）

> **來源發布**：2026-12-16 · （無 venue） · arXiv [2612.26164](https://arxiv.org/abs/2612.26164)
> **arXiv 原文**：[TickSSM 3: Nested Multi-Horizon Order-Flow Forecasting with Fused Continuous-Time Scans](https://arxiv.org/abs/2612.26164v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落點為微觀盤口 × 高頻日內 × 監督回歸 × 端到端表徵 × 全自動黑盒；它把 continuous-time SSM 從「per-horizon probe 的 representation backbone」推進到單一 anchored nested DecisionHead + causal RunAdapter，解的是短／長 horizon 預測可互相矛盾、每 venue 要 refit、O(L) attention cache 的 prior gap。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `微观盘口` | `高频日内` | `监督回归` | `端到端表征` | `全自动黑盒` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** TickSSM 3 用 16 維嚴格因果微觀流、fused Triton ZOH scan、anchored nested DecisionHead 與 session-local RunAdapter，把多 horizon 預測包成單一 O(1) streaming 模型。核心 trick 是 RV／Count 以 causal trailing scale 錨定的正部分和參數化，讓 horizon monotonicity 成為構造保證。這對「端到端表徵 × 全自動黑盒」軸的意義，是不用逐 horizon 訓練 probe 也能零樣本輸出多 horizon。關鍵實證：strict 5-day-gap 零樣本 OFI 5min +0.185，對照 LightGBM (20) -0.006。

**X-Ray.** 放回五軸 Pareto，它不是把 attention 換成 SSM 而已，而是把「表徵好壞」改成「凍結表徵 + 單一決策頭能否零樣本校準」的工程命題；舊坑是 per-horizon linear probe 可給出互相矛盾的 risk 曲線、每市場 refit、以及 Python associative scan 的記憶體與速度成本。它預測打不開的 envelope 很清楚：L1 trade executions 沒有 L2/L3 queue depth；主訓練只有單一 random seed；成本只給 0.5 bps half-spread sensitivity，且 60s OFI 的 gross 為正但 net 為負。對量化讀者，這頁的重點不是「全面 SOTA」，而是零樣本／probe 要分開看，PnL 是 gate 後 gross markout，不能直接當可交易淨利。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 前作／舊做法 | TickSSM 3 改動 | 為什麼重要（Pareto 軸） |
|---|---|---|
| TickSSM v1/v2 用 per-horizon independent probe；短長 horizon 可互相矛盾，且每 venue 要 refit | 單一 anchored nested DecisionHead，從 h_t 產生 H=(5,15,30,60,300,900) 的 Six-horizon forecasts；RV／Count 以 σ300、ρ300 錨定部分和 | 把多 horizon 一致性從「事後檢查」變成「構造保證」；零樣本決策頭可直接部署 |
| Python associative scan 在 (B,L,D,N) 上配置中間副本；O(L) 掃描成本與 VRAM 壓力 | fused Triton ZOH forward/backward kernel；34.2× speedup；B=24、L=1,024 時 4.89 GB peak VRAM；O(1) per-tick inference、192 KB constant state | 讓長序列訓練與 streaming 部署同時可行；這是「高頻日內」軸的工程門檻 |
| 9 維輸入與 unconstrained 1-tick skip；VICReg 變異數保護不足 | 16 維 strictly causal microstructure stream；關閉 unconstrained skip；λ_VIC=1.0；validation embedding std 0.94 | 補上 arrival intensity、OFI 與多尺度 volatility parity；避免 1-tick shortcut 餓死 temporal SSM layers |
| 無 causal online calibration；策略耦合無原則 | session-local RunAdapter 只在 horizon elapsed 後更新；couple_position 保號 sizing／veto | 把 forecast 轉成可用於 execution／risk overlay 的介面；但仍受成本與 regime 限制 |

### 1.2 ⚡ Eureka 一句話 trick + 直覺

**Eureka：** 與其讓每個 horizon 各訓練一個頭，不如把多 horizon 預測寫成「錨定在 causal trailing scale 上的單調部分和」。

直覺：同一個 h_t 只輸出各 bin 的 raw logits；RV 與 Count 的正增量累加，使 H_{k+1} 的預測量必然大於 H_k，零權重時還退化為 σ300(t)√(H_k/300) 與 ρ300(t)H_k。這讓 zero-shot 校準先驗直接寫進 parameterization，而不是靠大量 per-venue 標籤。

### 1.3 信息流 ASCII 圖

```text
trade event e_i=(t_i,m_i)
        │  Δt_i=(t_i-t_{i-1})×10^{-6}
        ▼
C++20 zero-lookahead sharder
        │  x_i ∈ R^{16}（strictly causal）
        ▼
6-layer Δt-conditioned ZOH SSM（d_model=216；fused Triton scan / O(1) streaming）
        │  h_t ∈ R^{216}；state 192 KB
        ▼
Anchored Nested DecisionHead
        │  H=(5,15,30,60,300,900)
        │  RV / Count / Ret / OFI / Jump
        ▼
RunAdapter（strictly after t+H_k；session-local）
        │
        ├──► calibrated forecasts
        └──► couple_position(p_user, forecast)
                 │  sign-preserving sizing / jump-veto
                 ▼
              p_out ∈ [-1,1]
```

## §2 · 數學層

📌 **Napkin Formula：**

ZOH recurrence：

\[
\Delta_i^{\mathrm{eff}}=\operatorname{softplus}\!\left(W_\Delta\tilde{x}_i+w_t\log(1+\Delta t_i/\tau_0)\right),\quad
a_i=\exp\!\left(-\Delta_i^{\mathrm{eff}}\odot e^{A_{\log}}\right)
\]

\[
\mathbf{s}_i=a_i\odot\mathbf{s}_{i-1}+(1-a_i)\odot(\tilde{x}_i\otimes B_i)
\]

Anchored nested head：

\[
\mathrm{RV}(H_k)=\sigma_{300}(t)\sqrt{\frac{1}{300}\sum_{b=1}^{k}e^{1.5\tanh(u_b)}\,\Delta_b},\qquad
\mathrm{Count}(H_k)=\rho_{300}(t)\sum_{b=1}^{k}e^{1.5\tanh(m_b)}\,\Delta_b
\]

\[
\mathrm{Ret}(H_k)=\sum_{b=1}^{k}r_b,\qquad
\mathrm{OFI}(H_k)=\frac{\sum_{b=1}^{k}\tanh(\tilde{o}_b)\,c_b}{\mathrm{Count}(H_k)}
\]

**直覺：** a_i ∈ (0,1] 使 streaming state 有界；RV／Count 的 bin increments 嚴格為正，因此 monotonicity 不是靠 post-hoc clipping。零 last-layer 權重時，u_b=m_b=0，退化為 σ300(t)√(H_k/300) 與 ρ300(t)H_k。

**複雜度：** inference O(1) per tick、192 KB constant state；training 用 fused Triton scan，主要成本在 O(L) 掃描但無 PyTorch 掃描的中間 global-memory 配置。原文 Proposition 3.1 給 bounded streaming state stability；Proposition 3.2 給 guaranteed horizon monotonicity。

**Loss／訓練：** masked multi-task decision loss：Smooth-L1 on log(1+RV) weight 2.0、log(1+Count) 2.0、asinh(Ret/5) 1.0、OFI 1.0，jump BCE 1.5；總 self-supervised objective 加上 Log-Normal Mixture MTPP、Shock-Conditioned Market-JEPA、Clock-Time Summary（λ_clk=2.0）與 VICReg（λ_VIC=1.0），λ_dec=3.0。訓練 8,000 steps、3.22h on A40、BF16 AMP、gradient checkpointing、AdamW 10^{-3} cosine decay。

## §2.5 · 帶數字走一遍（Worked Example）

> **假設／示意，不是論文實證結果；本節不引入原文外數值。** 以下用原文 Proposition 3.2 的零 last-layer 權重情形，展示 anchored head 的單調性。

- **假設輸入：** 某 t 時刻 anchors σ300(t)、ρ300(t)>0；DecisionHead 的 raw bin logits 全為 0（u_b=0、m_b=0、r_b=0、õ_b=0）。horizons 為 H=(5,15,30,60,300,900)。
- **第一步：** e^{1.5 tanh(0)}=1，因此每個 bin 的 count increment 為 c_b=ρ300(t)Δ_b。
- **第二步：** Count(H_k)=ρ300(t)ΣΔ_b=ρ300(t)H_k；因 Δ_b>0，H_1=5s 到 H_6=900s 嚴格遞增。
- **第三步：** RV(H_k)=σ300(t)√((1/300)ΣΔ_b)=σ300(t)√(H_k/300)；在 H_k=900s 時寫成 σ300(t)√(900/300)。
- **第四步：** Ret(H_k)=0、OFI(H_k)=0；因為所有 signed bin logits 為 0。
- **第五步：** RunAdapter 在 t+H_k 尚未 elapsed 前不更新；因此這個 toy 例子的輸出是「構造上單調、零樣本錨定」的 forecast，而不是靠事後校正。

## §3 · 數據層

- **預訓練：** 63 strictly disjoint multi-market shards：40 crypto futures、3 NASDAQ equities、10 days of Spot FX、10 days of Spot Gold；inverse-square-root shard balancing；public anonymized trade-tape records。所讀文本未見逐 shard 的起訖日期與完整 venue 清單，圖表／附件待核。
- **strict 5-day-gap transfer：** baseline probes fit on BTCUSDT/ETHUSDT from 8 to 10 January 2025，hyperparameters selected on 10 January；held-out sessions 為 BTCUSDT 16, 17, 18, 20 January 與 ETHUSDT 16 January 2025。Queries 每 15 seconds；non-overlapping subset：n=17,861 at 15s、6,160 at 60s、1,373 at 300s、470 at 900s。Permutation label controls pull Pearson correlation to zero。
- **24-shard futures：** 24 held-out futures shards、40.97M events；用於 RV-10s、RV-60s、Jump-30s、Cnt-5s、OFI-5s、Ret-5s、Ret-30s probing。
- **last-60-days OOS：** SUIUSDT USD-M futures trade tapes，Oct 14 to Dec 12, 2026；15M evaluated events；strictly disjoint from pretraining。Baselines 在 day d-1 refit；TickSSM 3 (0-shot) zero day-d-1 refitting。
- **策略耦合樣本：** 5 held-out BTC/ETH sessions（Jan 16 to 20, 2025）；N=6,160 non-overlapping 60s decisions、N=1,373 non-overlapping 300s decisions；成本敏感度為 0.5 bps half-spread。
- **容量／市場衝擊：** 所讀文本未見完整 TCA 或容量曲線；0.5 bps half-spread sensitivity 是唯一明示成本敏感度。數據下載鏈與清洗腳本待核。

## §4 · 代碼層

| 項目 | 內容 |
|---|---|
| Repo | https://github.com/koderAP/tickssm |
| Checkpoint | https://huggingface.co/koderAP/TickSSM-3-3.5M |
| License | MIT |
| 複現難度 | TBD（本頁未驗）；原文稱 15/15 unit tests passing、A40 上 3.22h 訓練、fused Triton scan kernels 已釋出 |
| 數據可得性 | 原文稱 public anonymized trade-tape records；具體下載／清洗流程待核 |
| 其他 | 原文稱 all code、fused Triton scan kernels、evaluation scripts、pretrained weights 已釋出；圖片／附件未核 |

## §5 · 評測 / Benchmark

> **欄位語義：** 「前SOTA」是模板欄名，實際填入原文逐字給出的單一基線值，不把多個基線合成 SOTA 區間；「Δ」僅在可算式差值時填入，方向固定為「本方法 − 前SOTA」。除列名註明外，本方法為 TickSSM 3 (0-shot)。

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---:|---:|---:|
| 5-day-gap BTC/ETH（基線：LightGBM (20)） | OFI 5min RankIC | -0.006 | +0.185 | +0.191 |
| 5-day-gap BTC/ETH（基線：LightGBM (20)） | Return 15s RankIC | +0.052 | +0.070 | +0.018 |
| 5-day-gap BTC/ETH（基線：LightGBM (20)） | Return 15min RankIC | +0.110 | +0.097 | -0.013 |
| 5-day-gap BTC/ETH（基線：LightGBM (20)） | Count 5min RankIC | +0.871 | +0.881 | +0.010 |
| 5-day-gap BTC/ETH（基線：LightGBM (20)） | Vol 15min RankIC | +0.622 | +0.621 | -0.001 |
| 5-day-gap BTC/ETH（基線：LightGBM (20)） | Jump 15min AUROC | 0.727 | 0.738 | +0.011 |
| 24-shard futures（基線：TickSSM v2.0.0 (2.73M)） | RV-60s RankIC（Probe） | +0.672 | +0.628 | -0.044 |
| 24-shard futures（基線：TickSSM v2.0.0 (2.73M)） | Jump-30s AUROC | 0.753 | 0.768 | +0.015 |
| 5-venue Polymarket CLOB（基線：LightGBM (20 feats)） | Vol-60s RankIC（0-shot） | +0.350 | +0.418 | +0.068 |
| 5-venue Spot Crypto（基線：LightGBM (20 feats)；本方法=TickSSM 3 (Probe)） | Vol-60s RankIC（Probe） | +0.441 | +0.480 | +0.039 |
| 5-day-gap BTC/ETH 60s OFI Book（基線：LightGBM (20) Gate） | Cum Gross (bps) | +826.2 | +1,126.2 | +300.0 |
| 5-day-gap BTC/ETH 300s OFI Book adverse（基線：LightGBM (20) Gate；本方法=TickSSM 3 + RunAdapter） | Cum Net (bps) | -1,904.4 | -551.7 | +1,352.7 |
| SUIUSDT last-60-days（基線：LightGBM (20) day-ahead refit） | Vol-60s RankIC | +0.794 | +0.809 | +0.015 |
| SUIUSDT last-60-days（基線：LightGBM (20) day-ahead refit） | QLIKE ↓ | 6.379 | 1.182 | -5.197 |

**解讀：**

- **真 capability 的部分：** zero-shot OFI 5min +0.185 對 LightGBM -0.006 是強訊號，且 TickSSM 3 沒有在 train-day refit；Polymarket CLOB 0-shot +0.418 對 LightGBM +0.350 也是零訓練 shard 的跨市場轉移。這些支持「anchored DecisionHead 可當 cross-market prior」的研究假說，但仍不是所有市場、所有 horizon 的必然因果結論。
- **不是全面壓倒：** 15min Return 與 15min Vol 的基線仍較高或持平；24-shard RV-60s Probe 還是 TickSSM v2.0.0 較高（+0.672 vs +0.628）。作者把後者歸因於 λ_dec=3.0 把 backbone capacity 分給 direct multi-horizon forecasting，而非單 horizon linear separability；這是 capacity trade-off，不是已證明無效。
- **PnL 要拆 gross／net：** 60s OFI 的 +1,126.2 bps 是 Cum Gross；同列 Cum Net 為 -1,147.3 bps（0.5 bps half-spread sensitivity），不能講成淨利。300s adverse 的 Cum Net 改善 +1,352.7 bps 是相對 LightGBM 的差值，且仍要核 maker/taker fee、queue position 與 market impact。
- **last-60-days：** Vol-60s RankIC +0.809 與 QLIKE 1.182 是嚴格 zero-shot，但 directional strategy coupling 是 gross mid-to-mid markout before maker/taker fees；AS-MM 的 +172.83% 也不應外推成所有成本下的可實現報酬。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations

- **原文 §5 Limitations：** LightGBM on 20 engineered features 仍在 strict 5-day-gap 的 15s to 5min volatility 領先（+0.755 to +0.708），且在 Spot FX/Gold 領先；HAR 仍在單日 2012 NASDAQ equities 領先，因 public LOBSTER 只有三個 equity training days。
- **原文 §5 Limitations：** TickSSM 3 只吃 L1 trade executions，沒有 L2/L3 order-book queue depth；book-optional depth channels 是 TickSSM 4 的方向。
- **原文 §5 Limitations：** 主訓練只用單一 random seed；multi-seed variance sweeps 與 synchronous cross-asset panel conditioning 尚未做。
- **原文 §4.4：** 24-shard RV-60s linear probe 上 v2.0.0 仍較高（+0.672 vs +0.628），作者明示是 capacity trade-off。

### 6.2 推斷的隱含假設

> 以下為本頁推斷，不是作者明示；限制適用條件，不作跨所有系統的必然斷言。

- **Regime 依賴：** 300s adverse regime 的 gating 改善最大；這推斷策略耦合的有效性依賴 regime 可被 jump/disagreement 特徵捕捉。正常 regime 是否同樣有效，所讀文本未見完整分層，圖表待核。
- **容量與 seed：** 單一 random seed 下，3.54M 模型的 variance 與跨資產 panel 穩定性未知；不能把一次 zero-shot sweep 當成所有 seed 的必然結果。
- **成本：** 主要 PnL 只用 0.5 bps half-spread sensitivity；last-60-days directional coupling 是 gross mid-to-mid before maker/taker fees。推斷在更高費用、queue latency、market impact 下，net edge 會顯著收斂；完整 TCA 未披露。
- **數據泄漏／前瞻：** 原文用 strict 5-day-gap、non-overlapping subset、permutation controls 與 RunAdapter strictly after t+H_k 來壓泄漏；但 asset/session 選擇、Polymarket 零 shard 與 SUIUSDT 單一 unseen asset 的外部效度仍有限。所讀文本未見完整 pre-registration 或所有 baselines 的相同調參預算。
- **Survivorship：** 所讀文本未見對上市／退市資產的存活偏差處理；輔助數據缺失（L2/L3）不是 survivorship bias，但會限制 queue-depth 相關推論。此項待核。
- **Horizon envelope：** 主 DecisionHead 只到 H=(5,15,30,60,300,900)；更長 horizon 的行為未披露，不能外推。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| TickSSM v2.0.0（2.73M） | 無 anchored nested DecisionHead；以 per-horizon probe 為主；0-shot 跨市場較弱 | TBD（本頁未核 v2 repo） | 主要 lineage baseline；24-shard RV-60s Probe 仍較高 |
| LightGBM (20 feats) | tree baseline 吃 20 個 causal features；短 horizon volatility 與 Spot FX/Gold 仍強 | 是（常用開源） | 嚴格 5-day-gap 的強基線；不是 SOTA 合成區間 |
| HAR (1s/5s/30s/300s) | 經典 realized volatility 基線；單日 2012 NASDAQ equities 仍領先 | 是 | 低複雜度強基線 |
| EventTransformer (3.24M) | event-stream Transformer；context 成本與 0-shot 行為不同 | TBD | 24-shard 與 SUIUSDT 對照基線 |
| Polymarket CLOB 上的 LightGBM (20 feats) | 零訓練 shard 的 live CLOB；domain shift 最大 | 是 | TickSSM 3 0-shot +0.418 vs LightGBM +0.350 |

🎤 **Interview Tip**

- **正確答：** 「TickSSM 3 的賣點是單一 anchored nested DecisionHead 的 monotonicity 與 zero-shot 校準，不是把所有 horizon 獨立 probe 後拼起來；Table 1 的 0-shot 與 Probe 不可互相代稱。24-shard RV-60s Probe 還輸 v2.0.0，60s OFI gross +1,126.2 bps 但 net 是 -1,147.3 bps，成本與 sign-preserving 規則要另核。」
- **錯答：** 「看到 abstract 的 +0.881、+1,126.2 bps 就說全面 SOTA、已含成本、所有市場必勝。」這會混淆 zero-shot／Probe、gross／net、以及單一 seed 與 L1-only 的限制。

### 7.1 可證偽預測（帶日期）

在 **2026-12-16 之後的下一個 arXiv 版本**，若作者仍未補 multi-seed variance sweep，或第三方在獨立 L2/L3 數據上仍只看到 L1-only 版本的 monotonicity 保證，則「可跨所有市場與成本結構」的強說法應被否證；反之，若下一版給出多 seed、L2/L3 depth 與完整 TCA 後仍保持 zero-shot 優勢，則本頁對 envelope 的悲觀推斷應被修正。此預測待驗。

## §8 · For the Reader

- **因子研究員：** 把 TickSSM 3 (0-shot) 當 cross-market prior，而不是直接取代 LightGBM；先重現 OFI 5min +0.185 vs LightGBM -0.006，並分開報告 0-shot／Probe。檢查 horizon monotonicity 與 permutation label controls。
- **高頻執行：** RunAdapter 必須在 t+H_k elapsed 後才更新；couple_position 只做 sign-preserving sizing／veto。注意 60s OFI gross +1,126.2 bps、net -1,147.3 bps，先補自己的 fee／latency／queue model。
- **組合配置：** 15min tail-jump AUROC 0.738 與 24-shard Jump-30s AUROC 0.768 可作 tail-risk overlay 的研究假說；但單 seed、L1-only、無完整 TCA，不宜直接當 live allocation 的必然因果。
- **RL 策略：** 可把 DecisionHead 輸出當 risk-state encoder，couple_position 當 action mask／position cap；不要把它當可微環境或完整 execution simulator。
- **LLM-agent：** 適合當結構化 forecast tool（固定 H 與 monotone schema），不適合當 reasoning agent 的替代；要傳遞 horizon、anchors、calibration 狀態與 sign-preserving 約束。
- **研究學生：** 先跑 15/15 unit tests，重現 fused Triton scan 的 34.2× speedup 與 4.89 GB peak VRAM；再讀 Table 1、Table 4、Table 5，避免把 0-shot、Probe、gross、net 混成一個「SOTA」數字。

## References

- Pandey, A. **TickSSM 3: Nested Multi-Horizon Order-Flow Forecasting with Fused Continuous-Time Scans.** arXiv:2612.26164v1, 2026-12-16. https://arxiv.org/abs/2612.26164v1
- Pandey, A. **TickSSM: a continuous-time selective state-space foundation model for high-frequency order flow.** Preprint, 2026.（lineage：TickSSM v1/v2）
- Gu, A., Goel, K., Ré, C. **Efficiently Modeling Long Sequences with Structured State Spaces.** ICLR, 2022.
- Gu, A., Dao, T. **Mamba: Linear-Time Sequence Modeling with Selective State Spaces.** arXiv:2312.00752, 2023.
- Hawkes, A. G. **Spectra of some self-exciting and mutually exciting point processes.** Biometrika, 1971.
- Ansari, A. F. et al. **Chronos: Learning the Language of Time Series.** TMLR, 2024.
- Das, A. et al. **A Decoder-Only Foundation Model for Time-Series Forecasting.** ICML, 2024.
- Shi, Y. et al. **Kronos: a Foundation Model for the Language of Financial Markets.** arXiv:2508.02739, 2025.
- Repo: https://github.com/koderAP/tickssm
- Checkpoint: https://huggingface.co/koderAP/TickSSM-3-3.5M