<!-- ontology-5axis data=多模态 horizon=高频日内 paradigm=生成式大模型 alpha=风险择时 autonomy=人机协同可解释 -->

# Measure, Then Decide 解構（Measure, Then Decide）

> **來源發布**：2026-12-24 · （無 venue） · arXiv [2612.40490](https://arxiv.org/abs/2612.40490)
> **arXiv 原文**：[Measure, Then Decide: Small Vision-Language Models for Reading Charts](https://arxiv.org/abs/2612.40490v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落在「多模態 chart VLM × 高頻日內規則 × 生成式大模型 × 風險擇時式 rule label × 人機可審計」；補的 prior gap 是把 chart VLM 從「直接猜交易標籤」改成「只量 16 個價位、固定程式執行規則」，並用 known-rule benchmark 分開評 reading 與 decision。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `多模态` | `高频日内` | `生成式大模型` | `风险择时` | `人机协同可解释` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** ① 把日內圖表決策拆成「VLM 只輸出 16 個價位測量，固定 code 套規則」的 benchmark 與 recipe。② 核心 trick 是監督 measurements 而非 label，規則不進模型權重；單一 Qwen/Gemma reader（9–12B）setup macro-F1 達 .78–.83，多 reader median 達 .82–.85。③ 對照 direct label prediction，rule-in-prompt 在 11 of 12 cases 更差；frontier ablation 顯示「知道 rule」比「精確讀圖」更關鍵。④ 限制是僅 NQ 與自家 renderer、無成本／PnL；自家 renderer 上手寫 pixel parser 可打平或更好。

**X-Ray.** 這篇解的不是「VLM 能否預測行情」，而是「圖表是唯一輸入、模型必須 on-prem 時，如何把可驗證的規則決策拆給小模型與程式」。它補上 Cohen 式直接分類與 DePlot/SIMPLOT 式 derender 之間的空白：固定 16 個 measurement、固定 executor、可評 intermediate 與 18 comparisons。Pareto 上落在低延遲單 GPU、可審計、可重用新規則；打不開的 envelope 是未知 renderer／第三方程式碼、非 NQ 品種、以及任何含執行成本的 alpha 命題。對量化讀者的意義：macro-F1 只是 rule-label 讀圖能力，不是可交易 Sharpe。

## §1 · 架構 / Core Mechanism

### 1.1 · 三大改動 vs 前作

| 改動 | 前作／常見替代 | 本法 | 直接影響 |
|---|---|---|---|
| 監督目標 | 直接預測 setup label（Cohen et al., 2020 式）；或把 rule 寫進 prompt 再微調 | 只輸出 16 個 signed distance measurements，一位小數 | 可評 reading error；同一次生成服務四任務 |
| 決策者 | learned classification head 或 LLM 自己選字母 | 固定 code executor `R(·)`，與產生 2022–2026 labels 的程式同一套 | rule 不學、不漂移；可重用未訓練規則 |
| 任務介面 | 一個規則／一個 label／一次 fine-tune | 同一組 16 measurements 供 setup、regime、VWAP、previous-day、trade side 與 13 個新規則 | 新規則不必重標註、不必重訓 |

### 1.2 · ⚡ Eureka 一句話 trick + 直覺

**不是教模型做交易，而是教它當量尺；規則永遠交給 code。** 直覺是：小 VLM 的瓶頸不在「會不會寫 if/else」，而在「把圖上的線讀成數字」；一旦數字可讀、可審計，決策就是確定性程式。作者用 frontier ablation 反證這點：同一個 rule 寫進 prompt 後分數大升，而只換成 true measurements、不給 rule 幾乎無效。

### 1.3 · 信息流

價格 1-min bars → 渲染 30-min／5-min／1-min 三張圖（無 ticker、無價格軸標籤）  
　├─ VLM reader → 16 個 measurements（一位小數）→ regex parse →〔可選：多 reader median〕→ 固定 executor → setup + side + 其他三任務  
　└─ 真值 16 個 measurements → 同一個 executor → ground-truth labels（只用於評分，不進模型）

## §2 · 數學層

📌 **Napkin Formula**

\[
\hat m = f_\theta(C_{30m}, C_{5m}, C_{1m}) \in \mathbb{R}^{16}, \qquad
m_j=\frac{L_j-P_t}{u}, \qquad
u=\operatorname{mean}_{14\times 5\mathrm{min}}(H-L)
\]

\[
\hat y = R(\hat m_1,\ldots,\hat m_{16},t)
\]

- `f_theta` 是 fine-tuned VLM；`L_j` 是圖上某價位線／最近 K 根 bar 的 high/low/close；`P_t` 是決策時最後完整 bar 的 close；`u` 作者稱 ATR（最後 14 根 5-min bar 的平均 high–low range）。  
- `R` 是固定程式，不是 learned head；setup rule 有 18 個 threshold comparisons（作者在 Appendix B 定義）。推理成本由 VLM 解碼主導，規則端只是 16 個數字與固定比較。  
- Loss／訓練：reader 用 16 行 answer tokens 的 token cross-entropy，target 為 true measurements 四捨五入到一位小數；direct 用 class-weighted cross-entropy over option letters。三者共享 backbone、2018–2019 training sessions、LoRA rank 16（alpha 32、dropout .05）與 226 optimiser steps；checkpoint 在 2020 validation 選。單 reader 中位延遲 6.7–9.9 s／example（one H100 GPU）。

## §2.5 · 帶數字走一遍（Worked Example）

> 以下數字僅為**假設／示意**，不是論文實證，也不參與 §5。

1. 假設 current close = 100.0，`u` = 2.0，決策時間 10:30；reader 輸出 16 個一位小數。  
2. 取幾個示意值：opening-range high `h_o = -0.5`；previous 9 closes 最低 `c9_min = -0.6`；previous-day low `l_p = -3.0`；opening-range low `l_o = -1.5`；last 30 bars lowest low `l30 = -1.0`；previous-day high `h_p = +1.5`；last 30 bars highest high `h30 = +0.5`。  
3. 先檢查 failed breakout：`L = min(l_p, l_o) = -3.0`；long 條件要求 `l30 < L`，但 `-1.0 < -3.0` 為 false；short 條件要求 `h30 > H`，但 `+0.5 > +1.5` 為 false。  
4. 再檢查 opening-range breakout：`h_o < 0` 為 true，且 `c9_min <= h_o`（`-0.6 <= -0.5`）為 true；10:30 已超過 09:30 後 40 分鐘的 gate。  
5. 因此 executor 輸出 `breakout, long`；同一組 16 個數字也繼續供 regime、VWAP position、previous-day position 使用。

## §3 · 數據層

- **市場／頻率**：CME Globex one-second bars of Nasdaq-100 E-mini futures（NQ），aggregated to one-minute bars；front-month contract；raw（not back-adjusted）prices；regular trading hours 09:30–16:00 US Eastern time。  
- **圖表**：每個 example 三張 PNG：30-min 最後五個 sessions（含今日至決策時間）、5-min 最後 60 根、1-min 最後 30 根；圖上不顯示 ticker、日期、價格軸 labels；每 session 12 個 decision points：10:00, 10:30, …, 15:30。  
- **Labels**：不是市場 outcome，而是 16 個 measurements 的固定規則；true measurements 由價格資料精確算出，套 rule 可重現 stored label。作者明說「no claim that any rule is profitable」。  
- **Splits**：

| Split | Period | Sessions | Examples |
|---|---|---:|---:|
| Train | 2018–2019 | 452 | 5,424 |
| Validation | 2020 | 227 | 2,724 |
| Development | 2021 | 233 | 2,796 |
| Sealed test | 2022 | 230 | 2,760 |
| Test | 2023 | 228 | 2,736 |
| Test | 2024 | 230 | 2,760 |
| Holdout | 2025 | 230 | 2,760 |
| Holdout | 2 Jan–5 Apr 2026 | 58 | 696 |

- **樣本外與容量假設**：2022 是 sealed test；2025 與 early 2026 在 holdout 打開前未被讀取；2021 是 iterative development，作者明說不是 confirmatory。Session filter 要求至少 385 of 390 one-minute bars、有 previous session 與 20 sessions history、且不在 roll 後四個日曆日內；作者自述這個 385-bar filter 是 retrospective selection。  
- **時間邊界分列**：預訓練截止日／tokenizer 版本：所讀文本未披露（模型卡／附件待核）；LoRA 適配只使用 2018–2019 training sessions；checkpoint 選模用 2020；2021 反覆開發；2022 密封；2023–2024 test；2025–2026 holdout。作者另披露：test 期間的價格曾在先前專案中用於交易策略評估與無關預測研究，但未使用這些 charts、labels、models 或 prompts。

## §4 · 代碼層

| 項目 | 狀態 |
|---|---|
| Repo | TBD（所讀文本稱 code available on request；未見公開 URL） |
| Checkpoint | 未釋出（trained weights not released） |
| License | 論文 CC BY 4.0；Databento 市場資料 license 不允許再散布；程式碼授權 TBD |
| 複現難度 | 高：需同一 NQ 1-minute data、renderer、prompts、exact settings 與 selected checkpoint step；作者稱提供 synthetic-price test |
| 數據可得性 | 市場資料、chart images、labels、weights、saved outputs 未釋出；sessions／decision times／rendering scripts 可 request |

## §5 · 評測 / Benchmark

> 下表「前SOTA」欄是所讀原文給出的**基線／參考模型**數值，不是作者宣稱的業界 SOTA。不同 backbone、single reader、ensemble 與 frontier 不可互相代稱。

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---:|---:|---:|
| NQ 2022 sealed · Qwen3.5-9B direct vs reader+code | setup macro-F1 | .559 | .789 | +0.230 |
| NQ 2022 sealed · Gemma-4-12B direct vs reader+code | setup macro-F1 | .402 | .811 | +0.409 |
| NQ 2025 holdout · Qwen3.5-9B direct vs reader+code | setup macro-F1 | .594 | .799 | +0.205 |
| NQ 2022 sealed · frontier 600 examples · gpt-6.2-sol read-then-code vs primary ensemble | setup macro-F1 | .930 | .856 | |
| NQ 2025 holdout · training style · pixel parser vs six-reader ensemble | setup macro-F1 | .862 | .833 | -0.029 |

**解讀。** 主要 capability 證據是前兩列：Qwen 與 Gemma 在同一 backbone、同一 2018–2019 資料、同一 226 steps 下，reader+code 高於 direct label prediction；作者報告 paired intervals 在 six periods 排除 zero。但這是**完整 recipe** 對比（prompt、loss、decoding、checkpoint selection 都不同），不是單一因子隔離；作者用早期 checkpoint 的 executor ablation 補強：同一次生成中，code 對 numbers 的決策高於模型自己寫的 setup letter（Qwen .640 vs .270；Gemma .471 vs .350，sealed 2022）。  
Rule-in-prompt 在 11 of 12 cells 比 direct 更差（例外 Gemma early 2026 +0.022，作者稱不顯著）。Frontier ablation 更直接：gpt-6.2-sol 在 2021–2022 無 rule 時 .50–.54；給 true measurements 但無 rule 只到 .53–.55；寫上 rule 到 .95–.96。對該 frontier 模型，知道 rule 遠比精確讀圖重要；小模型則由 code 補上 rule。  
Frontier 600-example 子集上，primary ensemble 在 2021–early 2026 為 gpt-6.2-sol read-then-code 的 87–92%；frontier 在 setup 上仍領先 .07–.12。作者也明說 holdout 上 five-reader primary ensemble 沒有贏 best single reader（-0.009 與 ≈0），所以應把功勞歸給 reader 而非 ensemble。  
**邊界與偏差風險**：自家 renderer 上手寫 pixel parser 的 .84–.86 與 primary ensemble 的 .82–.85 同級或更好；換到五種未見 chart styles，parser 掉到 .19–.56，直到告訴它新 style。這是「未知 renderer」才是 learned reader 賣點的證據。全文沒有 PnL、spread、slippage、market impact 或容量測試；macro-F1 不是 alpha。2022 sealed 與 2025/2026 holdout 降低 lookahead 疑慮，但 2025/2026 的 primary ensemble 是 five readers（一個 seed-1 reader 權重遺失），sixth reader 是後來重訓，作者列為 secondary。

## §6 · 失效與隱含假設

### 6.1 · 論文自述 limitations

- **單一 instrument 與自家 renderer**（§6）：所有證據來自 NQ 與作者自己的 renderer；第三方平台截圖、其他 instruments、其他 timeframes 是未跑的測試。  
- **自家圖表上 parser 可打平或更好**（§5.6、§6）：若公司控制 renderer，learned readers 在 accuracy 上沒有優勢；learned reader 的價值在 chart styles 未知或會變。  
- **需要 explicit rule over measurable quantities**（§6）：labels 是這些 rules，不是 market outcomes；作者不做任何 rule 可獲利的 claim。  
- **Frontier reference 限制**（§6）：只有一個 hosted model、一個 interface、每 period 600 examples；七個 arms 中五個只跑 2021–2022。  
- **訓練設定未逐 backbone 調參**（§6）：shared settings 可能解釋 Phi-4 低分；最多兩個 seeds（Phi-4 與 rule-in-prompt 只有一個）。  
- **Ensemble 未在 holdout 贏 best single reader**（§6）；部分分析是看到早前結果後加入（§3.8）。  
- **H3′ 是 exploratory**（§5.4）：all-18-comparisons-right 的排序在 analyzed readers 上成立，但沒有 separate test set。  
- **資料不可再散布**（Code and data availability）：NQ 資料來自 Databento，圖像與 weights 也不釋出。  
- **Session filter 是 retrospective**（§3.1）：385-bar filter 看完整 session，作者明示會移除 half days 與 gaps；這是資料完整度篩選，不是 survivorship bias。  
- 圖表／附件待核：Figure 1、3、4、5 未提取；本頁只依正文與表格數值。

### 6.2 · 推斷的隱含假設（本頁推斷）

- **Renderer 穩定性假設**：prompt 以文字命名 lines／colours；若第三方程式碼的線名、顏色、layout 改變，需改 prompt 或重配 parser；作者只測五種 restyled variants。  
- **Ensemble 誤差可聚合假設**：median ensemble 假設 reader errors 可跨成員聚合；六個 members 是 Qwen/Gemma 的 seed 與解析度變體，不是六個獨立模型家族，相關誤差可能未被消除。  
- **決策時鐘 vs 推論延遲**：單 reader 6.7–9.9 s、六 reader 49.5 s（one GPU）或 10.0 s（one GPU per reader），相對 30 分鐘 decision interval 有餘裕；但 production queue、retries、圖表生成時間未測。  
- **無執行成本假設**：沒有 spread、commission、slippage、market impact、capacity；因此 rule-label macro-F1 不能直接推成可交易策略。  
- **Lookahead 邊界**：30-min chart 含 previous four sessions；作者說 split 開頭圖表可能含前一 split 的 bars，但沒有使用前一 split 的 label 或 output。這是作者披露的 context overlap，不是已證 leak。  
- **品種／regime 外推**：只有 NQ；其他期貨、股票、crypto 或不同 volatility regime 未驗證。作者自己也說 labels 不預測市場，只隔離 reading 與 rule application。  
- **Rule 固定且已知**：方法要求 decision 能寫成 measurable quantities 的 explicit rule；若 alpha 來自 pattern、news、order flow 或不可量化的裁量，這個 design 不覆蓋。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Direct label classifier（Cohen et al., 2020 式） | 直接從 chart 預測 strategy label；新規則要新 labels／新 fine-tune | TBD | 基線 |
| Rule-in-prompt VLM | 把完整 rule 寫進 fine-tune prompt；同 backbone／資料 | TBD | 基線；11 of 12 cells 更差 |
| DePlot／SIMPLOT | derender chart 成 table，再由 LM reason | TBD | 相關 work；非固定 executor |
| Concept bottleneck model | 監督 intermediate concepts，第二階段 learned head | TBD | 相關 work；本案第二階段是 fixed program |
| Hand-written pixel parser | 知道 renderer 的顏色／線型／layout；無 learned vision | code on request | 自家 renderer 可打平或更好；新 style 脆弱 |
| Hosted frontier（gpt-6.2-sol） | proprietary、不可 on-prem；同 read-then-code pipeline | proprietary | 參考；setup 仍領先 .07–.12 |

🎤 **Interview Tip**  
- **正確答**：這篇的新意在「監督目標」與「決策外置」：VLM 只量 16 個可審計價位，rule 由 code 執行，因此能重用新規則、給 side、可查 intermediate。關鍵證據是同一 backbone 的 direct vs reader（Qwen 2022 .559 vs .789）與 frontier ablation（rule stated .95–.96 vs 無 rule .50–.54）。但自家 renderer 上 parser 可打平，所以價值在未知／多變 renderer，不是 absolute accuracy。  
- **錯答**：把它說成「小 VLM 自己學會交易規則並賺錢」，或把 macro-F1 當 Sharpe／alpha。作者明說 labels 是固定 rules、不是 market outcomes，且沒有成本與 PnL。

### 7.1 · 可證偽預測（日期為本頁設定，非來源數字）

- **2027-06-30 前**：若第三方券商截圖未經 prompt 的顏色／layout 適配，五讀者 ensemble 的 setup macro-F1 應低於本頁自家 renderer 的 .82–.85；若仍達 .82–.85，則本頁「renderer-stability 是主要 envelope」的推斷失準。  
- **2027-12-31 前**：若把「all 18 comparisons right」的 share 納入 checkpoint selection 或訓練目標，reader 與 frontier 在 setup 上的 .07–.12 gap 應縮小；若完全無變化，則 H3′ 的 operational value 被削弱。  
- **2027-12-31 前**：任何把這套 rule-label 直接接上 execution 的回測，若加入 spread／slippage／impact，macro-F1 排序不應被當成 Sharpe/IR 排序；本文沒有提供可反駁的交易績效數字。

## §8 · For the Reader

- **因子研究員**：把這篇當「rule-label 讀圖 benchmark」而非 alpha 論文；可借用 16 measurements 與 all-18-comparisons diagnostic 來檢查 OCR/VLM 的 threshold 敏感度，不要只看 mean absolute error。  
- **高頻執行**：單 reader 6.7–9.9 s／example on one H100；六 reader 49.5 s one GPU 或 10.0 s one GPU per reader；相對 30 分鐘 decision interval 有餘裕，但需自行補 queue、render latency、spread／impact。  
- **組合配置**：unanimity filter 把 signal precision 從 78–84% 拉到 88–95%，但 recall 只有 46–56%（frontier 88–92%）；適合 false signal 成本高於 missed signal 的場景，不適合要 coverage。  
- **LLM-agent**：可把「measurement tool」與「code executor」拆開；不要讓 LLM 自己從 measurements 做多步 rule application（同生成中 code 的 setup 明顯優於模型自己字母）。  
- **RL 策略**：這不是 RL，是 supervised SFT + deterministic executor；若要做 RL，reward 應重新定義為含成本 PnL，不能沿用 macro-F1。  
- **研究學生**：值得學的是實驗設計：known-rule benchmark、sealed 2022、2025/2026 holdout、session-block bootstrap、planned vs exploratory 的 H3/H3′ 分開標記。

## References

- Upadhyay, R. (2026). _Measure, Then Decide: Small Vision-Language Models for Reading Charts_. arXiv:2612.40490v1. https://arxiv.org/abs/2612.40490v1  
- Cohen, T., Balch, T., & Veloso, M. (2020). _Trading via image classification_. ICAIF.  
- Liu, F., et al. (2023a). _DePlot: One-shot visual language reasoning by plot-to-table translation_.  
- Kim, W., et al. (2025). _SIMPLOT: Enhancing chart question answering by distilling essentials_.  
- Koh, P. W., et al. (2020). _Concept bottleneck models_.  
- Masry, A., et al. (2022). _ChartQA_.；Wang, Z., et al. (2024). _CharXiv_.  
- Qwen Team (2026). _Qwen3.5_; Gemma Team (2026). _Gemma 4_; Aneja, J., et al. (2026). _Phi-4-reasoning-vision-15B_.