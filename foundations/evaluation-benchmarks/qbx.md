<!-- ontology-5axis data=微观盘口 horizon=高频日内 paradigm=元学习搜索 alpha=因子挖掘 autonomy=Agent自主演进 -->

# QBX 解構（QBX）

> **來源發布**：2026-12-07 ·（無 venue）· arXiv [2612.10760](https://arxiv.org/abs/2612.10760)
> **arXiv 原文**：[Beyond the Final IC: Recording and Benchmarking the Process of LLM Alpha Mining with QBX](https://arxiv.org/abs/2612.10760v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落點為微觀盤口／高頻日內／元學習搜索／因子挖掘／Agent 自主演進。解的 prior gap：現有 agentic quant research 基準多數只給 outcome score，部分附 trial ledger／audit trail；但少見 typed candidate 可支持 process measures，也少有 matched token budget 的 interface comparison 與 non-adaptive ablation table。QBX 把 harness 從隱變量升為 treatment，在三組共十一項指標上做預算配對對照。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `微观盘口` | `高频日内` | `元学习搜索` | `因子挖掘` | `Agent自主演进` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** 用 QBX 這個類型化研究 API，把 LLM 挖因子的每一步變成經過驗證、內容尋址的記錄，並用分階段裁判（凍結提名、獨立 confirmation、未見股票 final test）為過程／完整性／結果三組共十一項指標建立基準。核心 trick 是限制 Agent 只能提交可校驗的規範，使挖掘行為本身成為可比較、可重放、可診斷的結構化證據，等於把 harness 從隱變量升為 treatment。對「元學習搜索 × Agent 自主演進」這條軸最具參考價值。實證上，在 A 股 LOB 與自由寫碼同預算對照：主終點未見股票 rank IC 的 QBX − Free 為 +0.0035，95% 區間 [-0.0023,+0.0102]，作者明示不宣稱等價；CPU 少 62%、每個 distinct prediction 的 token 少 37%；同時開發增益在未見股票上幾乎消失（Free .0227→.0001、QBX .0220→.0036）。

**X-Ray.** QBX 不是在 alpha 上加維度，而是在評估上換維度：把「Agent 挖因子」的行為流約束成類型化、內容尋址的規範，使成本、重複、失敗原因、提名軌跡變成可複核的結構化證據。這是把 harness 從隱變量升為 treatment 的少數金融場景嘗試，對做 LLM-agent 的量化讀者最值得抄的是協議（§3）而非某個模型。但它有兩條明確邊界：結果層面與自由寫碼不可分辨（主終點 +0.0035，區間含零），「沒有檢測到損失」不是等價證明；開發期增益到未見股票幾乎消失（.0227→.0001 / .0220→.0036），QBX 只讓這種過擬合可測量，沒有阻止它。預測其封套：在日／月頻、特徵面板不大、且因果鏈需要外部世界知識的場景，類型化詞彙本身會成為新瓶頸（作者引 QBX compiler 論文的 13%～26% 方言外比率佐證）；但在多人協作、必須做 trial ledger 與審計的產研流程裡，記錄層是確定性收益。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

**A. Free arm vs QBX arm**

| 維度 | Free control | QBX |
|---|---|---|
| 候選表示 | 任意 Python source；可歸檔／哈希，但須執行才能比對、分類或檢查 | 類型化規範：validate → fit once → content-address；record 可讀出 model family、inputs、hyperparameters，無需執行 |
| 可犯錯誤類 | 37 個候選預測依賴 batch 其他行；3 of 19 提名 replay 失敗 | 類型化規範不可表達 row-dependent；0 of 17 提名 replay 失敗 |
| 成本帳 | 同 180k weighted tokens；CPU 2,954；每 distinct prediction 3,132 tokens | 同 180k weighted tokens；CPU 1,108；每 distinct prediction 1,982 tokens |

**B. 公開基準（來源 Table 2，as documented）**

| Benchmark | Selection control | Held-out design | Runs |
|---|---|---|---|
| Quant-Arena | 5 evaluations, one frozen strategy | sealed year, scored once | 1 |
| OpenFinGym | rate-limited verifier | hidden labels | 1–3 |
| rta-bench-1 | not reported | post-cutoff periods | 3 |
| Gençay | full trial ledger, deflated Sharpe | separate evaluation period | 5 |
| CLQT | configurations counted | point-in-time replay | 5 |
| OpenPM | prompts disclosed | one frozen window | 3 |
| This study | tokens and CPU with failures charged; frozen nominations; confirmation gate | later period and unseen stocks, opened once | 8 |

本研究作者自稱「to our knowledge」第一個在 real limit-order-book data 上做 typed interface vs free-form interface 的 budget-matched comparison，並同時評分 non-adaptive ablation table；這不是絕對「無前人記 process」，而是候選層級 typed record 與 process measures 的組合是新的。

### 1.2 ⚡ Eureka

把每個候選從「一段程式」變成「一條可計算、可比較、可重現的記錄」——因而把「Agent 怎麼到那兒」從不可觀測量變成一級觀測量。直覺：程式只能被存檔，規範可以被讀、被比對、被重跑；於是「找到好信號」不再是唯一可評分維度，過程本身成為可診斷的對象。

### 1.3 信息流

```
LLM Agent (DeepSeek V4 Pro, T=0.6, reasoning off)
│  Budget: 180k weighted tokens per run (input + 3×output)
│  每回覆最多 8 個候選，每個都評估並計費
│
├── Free 通道：提交 fit(X,y,columns,params,seed) Python 源碼
│     └─ 沙箱（NumPy/pandas/SciPy/sklearn/LightGBM/PyTorch）
│          └─ 記錄：source text + 參數映射 + 序列化物件
│
└── QBX 通道：提交類型化規範 { model, features, hyperparams }
      └─ validate → fit-once on train → 內容尋址存入
            └─ 記錄：規範 + canonical form（bundle 展開、運算元排序）
                  └─ 無需執行即可讀出模型族／輸入／超參
                  
Dev referee：每候選回傳 mean daily rank-IC gain over Ridge14
            + 三個連續 block 的值 + stability score
              │
              ▼
Nomination @ 45k / 90k / 180k：每 run 選 stability 最高正者；決策凍結
              │
              ▼
Confirmation（2024-07 ~ 2024-09，8 research + 2 new stocks）
  規則：paired mean IC gain ≥ 0.002、兩 cohort、三 block 皆正、
        單側 circular block bootstrap 下界 > 0、pooled ICIR 不下降
              │  通過 → 提名成為 policy；未通過 → 回退 Ridge14
              ▼
Test（2024-10 ~ 2024-12，opened once）
  分兩份：same 8 stocks（time transfer）/ new 4 stocks（stock transfer）
  被拒提名也計分，僅作診斷，不改變 policy
```

## §2 · 數學層

📌 **Napkin Formula**

```
y_t = 10^4 · log(m_{t+40s} / m_{t+10s})                     # bps, log mid-price return
metric = Spearman rank IC within each stock and day,
         averaged with unit weight per market day
stability = mean(block_gain) − ½ · SD(block_gain)           # 三個時間 block
gate: paired IC gain ≥ 0.002  ∧  both cohorts  ∧  3 blocks 皆正
      ∧  1-sided circular block bootstrap lower > 0  ∧  pooled ICIR 不下降
```

**複雜度直覺**：無梯度訓練；每回覆最多 8 個候選、皆計費與評分；run 直到 180k weighted tokens 不能覆蓋下一次 call 為止。store 命中不再擬合（8 runs 中 409 次命中，回擬合原成本約 340 CPU-s）。主要成本是擬合與 dev 評分，不是驗證。

**Loss / 訓練細節**：無 loss 概念——所有候選共享同一訓練行、同一 referee；Ridge14 的訓練標籤在 ±35 bps 截斷，agent 規範不受此截斷約束。confirmation 用 5-day blocks、5,000 draws、tail probability 0.05/3 的單側 circular block bootstrap。

## §2.5 · 帶數字走一遍（Worked Example）

**以下全部為假設/示意，非論文實證結果；真實數字見 §5。**

1. 示意一次 QBX run 在 45k 預算提交 A／B／C 三個規範，模型族分別 ridge／gbdt／ridge+gbdt；每次擬合成本取源 Table 5 的 0.2 / 3.5 / 2.5 CPU-s 作示意。
2. 開發期三個 block 的 IC 增益假設：
   - A：`[0.008, 0.010, 0.012]` → mean 0.010、SD ≈ 0.0016 → stability ≈ 0.0092
   - B：`[0.005, 0.025, 0.045]` → mean 0.025、SD ≈ 0.0163 → stability ≈ 0.0168
   - C：`[0.012, 0.018, 0.024]` → mean 0.018、SD ≈ 0.0049 → stability ≈ 0.0156
3. 45k 提名：選 stability 最高者 = B（0.0168）。
4. 90k／180k 繼續提交；假設 B 仍是最高 stability，最終提名凍結為 B。
5. Confirmation（示意）：B 在 unseen cohort 的配對 IC 增益僅 +0.0015，低於閾值 0.002 → 拒絕，本 run 的 policy 回退 Ridge14，失敗寫入 record。
6. 若同一規範再次提交（bundle 展開 + 運算元排序後完全一致），store 命中，返回舊預測，不重擬合，CPU 成本為 0。

## §3 · 數據層

| 維度 | 內容 |
|---|---|
| 市場 / 頻率 | 中國 A 股，手選 14 隻大盤股；10 秒 bars，決策每 40 秒一次（label 不重疊） |
| 期間 | 2023-10 至 2024-12（15 個月）；與前三輪股票與期間完全不重疊 |
| 原始數據 | level-2 報價快照（約每 3 秒到達）+ 逐筆成交；不插值，午休／隔夜／缺失快照重置所有滾動量 |
| 特徵 | 103 個數值列，皆在 t 或之前計算：五檔 queue imbalance、microprice、spread、snapshot OFI、signed trade flow、trade count / size、過去收益與波動 |
| Label | `y_t = 10^4 log(m_{t+40s}/m_{t+10s})`（bps），從決策點後 10 秒到 40 秒 |
| 切分 | Train 2023-10→2024-04（133 天 / 160,000 行）；Dev 2024-05→06（38 天 / 60,000 行）；Conf 2024-07→09（63 天 / 215,993 行）；Test-same 2024-10→12（59 天 / 162,454 行）；Test-new 同期（59 天 / 80,986 行） |
| 樣本外機制 | Conf / Test 標籤由 referee 持有；提名與確認決策凍結且哈希後才一次性開啟 |
| 容量 / 交易假設 | 無執行模型；報酬只計 10 秒延遲、30 秒持有，未扣 spread／fee／impact／queue；作者明示「no claim of tradable alpha」 |

**注意**：Level-2 快照來源、清洗細節與圖 1 的完整數據點未在可讀文本中逐項列出，圖表／附件待核。行內不含股票或時間標識，防止模型記憶直接對齊。

## §4 · 代碼層

| 項目 | 內容 |
|---|---|
| Repo | TBD（正文只述附錄 F 的 artefact：protocol、prompts、328 次模型調用、2,086 個候選請求、36 個提名 artefact、16,134 檔案 manifest；未給 URL） |
| Checkpoint | 不適用（無神經權重；LLM 為 DeepSeek V4 Pro 遠端推理） |
| License | 論文 CC BY 4.0；code licence 未見於可讀文本 |
| 複現難度 | 高：市場數據有授權不可釋出；artefact 含協議、prompts、每個規範/程式、逐候選收據、輸入/預測哈希、分析代碼，但「public or synthetic data 的可運行版本尚不存在」 |
| 數據可得性 | 原始 LOB 與 fitted Python 物件留在授權 host；無公開或合成可跑版本 |

## §5 · 評測 / Benchmark

> 說明：本文對象不是文獻「SOTA」，而是 **control／fixed-reference 基線**；下表逐字保留來源值。若有多個基線，逐列列出，不合成區間。

| 數據集 / 市場 | Metric | 基線（逐字） | QBX／本方法（逐字） | Δ |
|---|---|---|---|---|
| A 股 / 未見股票 4 隻（primary） | 平均日 rank IC，8-run aggregate | Free .0843 | QBX .0877 | `+.0035`（Table 7 配對差） |
| A 股 / 未見股票 4 隻 | 平均日 rank IC | Ridge14 .0841 | QBX .0877 | +.0036 |
| A 股 / 未見股票 4 隻 | 平均日 rank IC | Ridge14+OFI .0886（12 參考事後最佳） | QBX .0877 | −.0009 |
| A 股 / 同股票後段 | 平均日 rank IC | Ridge14 .0803 | QBX .0933 | +.0130 |
| A 股 / 同股票後段 | 平均日 rank IC | Ridge14 .0803 | Free .0921 | +.0118 |
| A 股 / 8 run 間新股票 IC 標準差 | 跨 run SD | Free .0060 | QBX .0029 | −.0031 |
| 8 run 全部 | CPU-秒 | Free 2,954 | QBX 1,108 | −1,846 |
| 8 run 全部 | 每 distinct prediction 的 tokens | Free 3,132 | QBX 1,982 | −1,150 |
| 8 run 全部 | 每 rank cluster 的 tokens | Free 6,222 | QBX 5,599 | −623 |
| 8 run 全部 | 有效提交比例 | Free 87% | QBX 94% | +7pp |
| 8 run 全部 | 完全 distinct predictions | Free 439 | QBX 695 | +256 |
| 8 run 全部 | rank clusters | Free 221 | QBX 246 | +25 |
| 8 run 全部 | 提名 replay 失敗 | Free 3 of 19 | QBX 0 of 17 | —（分母不同，不可相減） |

**Table 7 顯式配對差（5-day blocks bootstrap）**：

- Unseen stocks：QBX − Free `+.0035 [-.0023,+.0102]`（pre-specified primary endpoint）
- Same stocks：QBX − Free `+.0012 [-.0025,+.0060]`
- QBX − Ridge14：unseen `+.0036 [-.0024,+.0100]`；same `+.0130 [+.0076,+.0192]`
- Free − Ridge14：same `+.0118 [+.0059,+.0188]`；unseen `+.0001 [-.0080,+.0076]`
- Before gate：QBX−Free same `+.0010 [-.0027,+.0060]`；unseen `+.0027 [-.0035,+.0097]`
- Gate effects：Free same `-.0014 [-.0045,.0000]`；Free unseen `-.0007 [-.0028,.0000]`；QBX same `-.0012 [-.0040,.0000]`；QBX unseen `+.0001 [-.0013,+.0019]`

**解讀哪些區間含零、哪些不含零：** primary `+.0035`、same QBX−Free `+.0012`、Free−ridge unseen `+.0001`、QBX−ridge unseen `+.0036` 以及 gate effects 均含零；**same-stock 上路徑上 Free−Ridge14 `+.0118 [+.0059,+.0188]` 與 QBX−Ridge14 `+.0130 [+.0076,+.0192]` 不含零**。作者在主終點仍明示：不宣稱等價（no equivalence is claimed），但區間可排除大於 0.0023 IC 的損失，約 baseline IC 的 3%。

**解讀——哪些是真能力，哪些不是：**

- **成本差異是結構性的、可信的**：62% CPU 與 37% token／distinct prediction 的節省，Appendix E 拆為 store 命中重擬合約 340 CPU-s；若把這 409 次重擬合，QBX 總成本約 1,448 CPU-s，仍比 Free 低 51%。其餘來自 Free 在失敗候選上花費 525 CPU-s（QBX 的 65 個失敗全在擬合前被攔），以及更便宜的首擬合（1.1 vs 2.4 CPU-s per distinct prediction）。這是接口設計屬性，不是統計噪聲。
- **完整性差異也是結構性的**：Free 有 37 個候選預測依賴 batch 其他行、3 個提名在 new inputs 上 replay 失敗；QBX 全為 0。作者謹慎標註「該檢查不證明任何程式使用了未來資訊」——這是設計層的錯誤消除，不是 α 能力。
- **品質差異不可分辨**：主終點 +.0035、區間含零，且 4/8 的 run pair 才偏向 QBX；同股票 +.0012 也含零。
- **時間轉移 ≠ 股票轉移**：對 Ridge14 的增益在研究股票後段 +.0130 [+.0076,+.0192] 顯著、未見股票 +.0036 [-.0024,+.0100] 含零——這是典型的開發股票集過擬合信號；作者在 §5 明示這是 diagnostic, not a cause。
- **一個固定參考就擊敗兩臂**：Ridge14+OFI 未見股票 .0886，高於 QBX .0877 與 Free .0843（事後從 12 個參考挑最佳）；若按 development IC 挑則是全因子模型 .0860，介於兩臂之間。2,086 個自適應候選沒有在未見股票上擊敗一張 12 列的消融表。
- **未計成本、30 秒報酬**：所有 rank IC 都是 before costs，作者明示不主張可交易 alpha——任何超出概念驗證的解讀都是誤讀。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations（可定位，標原文章節）

- **§6 One model, one market**：單一 LLM、reasoning 關閉；14 隻大盤 A 股、15 個月、手選「期間內一直上市」的名字 → **survivorship bias（附錄 A 亦標 Fail）**；未見股票僅 4 隻；所有 run 共享同一市場樣本。
- **§6 Ranking, not trading**：30 秒報酬的 rank IC 不計 spread、fee、queue position、impact；「Nothing here shows a tradable strategy」。
- **§6 Model memory**：假設 test period（2024 年末）早於 LLM 訓練截止；模型知道已發表 OFI 文獻但**未量化其貢獻**；附錄 A 標 Partial。
- **§6 Alternatives not tested**：無「Free + prediction cache」、「QBX 無 store」、兩臂的 past-attempt memory、隨機或貝氏搜索、非線性固定參考；12 個參考全是 ridge，而多數最終提名是 tree——**模型族落差未隔離**。
- **§6 Engineering asymmetry**：Free 首次啟動誤解析 wrapped parameter object，造成 455 個假失敗；修復後重跑全部 8 個 Free run（原 1,107 attempts 歸檔排除）；QBX 保留原 run。provider 無 seed，run pair 只按 index 配對。
- **§6 Adaptive design**：四輪中只有最後一輪為 confirmatory，其設計受同一市場前三輪資料影響。
- **§6 Power**：8 run／arm、59 test days，區間寬；0.003 IC 差異與資料相容。
- **§6 Availability**：市場數據有授權，不可釋出；無 public 或 synthetic 可運行版本。
- **§5 Discussion**：development gain 高估 unseen-stock gain 至少 6 倍；gate 決策對最終結果幾乎無資訊；**0.995 clustering 閾值與 5-day bootstrap block 的敏感性未測**。
- **附錄 A 檢查表**：Survivorship Fail、Objective Fail、Cost Fail、Model memory Partial，其餘 Pass 或 N/A。

### 6.2 本頁推斷的隱含假設（標「推斷」，圖表／附件待核）

- **推斷**：dev referee 只回報研究股票上的 three-block gain 與 stability，使提名傾向於 research-stock 信號；本文 observation 是 development gain 高估 new-stock gain 至少 6 倍，且同一樹模型漂移在 round 3 也出現。**但來源明示這是 diagnostic, not a cause**：重複使用 dev set、selection noise、模型複雜度、研究股與未見股差異是 competing explanations，未被分離。此推斷只適用於本研究 14 股切片，不得外推所有 pipeline 或市場。
- **推斷**：confirmation gate 以 63 天為獨立期，但三檔提名共用同一確認樣本，作者已用 0.05/3 尾部校正與 5-day blocks 處理；不過**同一市場切片下，任何未測的 regime 突變都會等量影響兩臂**——這是 paired design 的好處，也是外部效度的限制。
- **推斷**：103 個特徵全在 t 或之前計算、行內無 id，降低個股記憶通道；但 LLM 對「A 股大盤 + 2023-24 + OFI 家族」的整體知識仍可能透過提示詞選擇產生弱對齊，作者明示未量化。
- **推斷**：Free 的 row-dependence 被歸為錯誤類，但作者也承認「不能證明任何此類程式用了未來資訊」；因此 37 這個數字應讀作接口契約違反計數，不是前視偏差證據。
- **推斷**：Ridge14+OFI 是最佳固定參考，但 12 個參考中只有 OFI 家族在未見股票上明顯提升；若換成非線性固定參考（作者列為未做），固定式基線可能更高，兩臂的相對位置未必穩定。
- **推斷**：type-safe 詞彙在 60 秒內、103 特徵的空間足夠，但作者引 compiler 論文的 13%～26% 方言外比率；本輪的「無質量成本」不能外推為「詞彙在其他任務也足夠」。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Quant-Arena（Qian et al. 2026） | 5 evaluations, one frozen strategy; sealed year, scored once | 未提及 | 來源外部，TBD |
| OpenFinGym（Zhang et al. 2026a） | rate-limited verifier; hidden labels | 未提及 | 來源外部，TBD |
| Gençay（2026） | full trial ledger + deflated Sharpe; separate evaluation period | 未提及 | 來源外部，TBD |
| CLQT（Qu & Chen 2026） | configurations counted; point-in-time replay | 未提及 | 來源外部，TBD |
| OpenPM（Cai et al. 2026） | prompts disclosed; one frozen window | 未提及 | 來源外部，TBD |
| **QBX（本文 Round 4）** | matched token budget、failures charged、frozen nominations、single-use confirmation、unseen-stock test、replay audit、non-adaptive references並排 | artefact 含 protocol／prompts／逐候選收據／預測哈希 | 部分可複現（原始數據不可釋出；無 public 版本） |

**🎤 Interview Tip**

- **正確答**：「QBX 的貢獻在 harness 層：把 alpha mining 從『看終點指標』變成『看過程 + 終點 + 完整性』。在 A 股 10 秒 LOB 上，Free 與 QBX 的未見股票 rank IC 不可分辨（+0.0035，區間含零），但 QBX 少 62% CPU、每個 distinct prediction 少 37% token，且沒有 row-dependent 候選、提名全部可重放。它不證明找到更好 alpha，也沒有阻止過擬合——恰恰相反，開發增益在未見股票上幾乎消失。」
- **錯答**（會被追問到死）：
  - 「QBX 找到的 IC 更高」——主終點不顯著。
  - 「這是可交易 α」——作者明示 before costs、30 秒報酬、no claim of tradable alpha。
  - 「62% CPU 節省等於質量提升」——成本與質量是兩個軸，本文的主要論點正是拆開它們。
  - 「14 隻 A 股手選代表全市場」——附錄 A 標 survivorship Fail，作者自己限定結論。
  - 「單一 LLM、8 run 就證明類型化接口普遍更優」——作者明示只有 Round 4 是 confirmatory，且 power 有限。

### 7.1 可證偽預測（帶日期）

- **2027-06 前**：若在公開 LOB 數據（如 LOBSTER、FI-2010）以同協議重跑，預測 Free vs QBX 的未見股票 rank IC 差仍落在本文主終點區間量級（含零），而 store 命中率、CPU 節省、replay 零失敗這幾項過程／完整性指標會更穩健。
- **2027-12 前**：若把任務移到更長 horizon（≥ 日頻）或需跨資產外部知識的特徵空間，類型化詞彙會成為新瓶頸，QBX 相對 Free 的「無質量成本」結論預期不再成立——這是本頁推斷，尚待驗證。

## §8 · For the Reader

- **因子研究員**：即便不用 QBX 接口，§3 的協議值得直接抄——逐候選計費、45k/90k/180k 三檔凍結提名、單次開啟的 confirmation、並排固定消融表、未見股票 final test、replay 審計。這些是「讓 alpha mining 可診斷」的最低規格。
- **高頻執行**：這篇不是交易論文。30 秒收益 rank IC、10 秒執行延遲、before costs，作者自己說不展示可交易策略。當作「LLM 因子搜索的前置篩選」讀，不要當作可上線信號。
- **組合配置**：把 QBX 看成審計機制，不是 alpha 生產器。關鍵洞見：本文在本市場切片看到 development gain 高估 new-stock gain 至少 6 倍；這項偏差是否在其它 agent pipeline 一樣存在，本文未驗證。作者的 trial ledger + frozen nomination 是可遷移的治理實踐。
- **LLM-agent 工程**：核心是 harness design 論文——類型化限制沒有拖慢效率（反而更省）；這對 agent engineering 是正面樣本。真正待改進的是 **feedback 通道**（作者建議：searchable memory 取代只看最近六個 outcome、告知候選是否重複、dev 也在 held-out 股票上計分）。
- **RL 策略**：Metric 設計可借——stability = mean − ½·SD（三個 block）、single-use confirmation、0.05/3 尾部校正的 circular block bootstrap、paired run design。這些可直接搬進任何 adaptive search 的驗證流程。
- **研究學生**：注意 confirmatory vs exploratory 的分野——四輪只有 Round 4 是 confirmatory，前三輪是設計訓練。寫作時務必像本文一樣明示 adaptive design，否則重現性會被質疑。

## References

- **主論文**：Bai, Y., Wang, Q., Xing, Z., Mao, X. (2026). *Beyond the Final IC: Recording and Benchmarking the Process of LLM Alpha Mining with QBX.* arXiv:2612.10760. https://arxiv.org/abs/2612.10760
- **QBX 編譯器前作**：Bai, Y., Bian, K. (2026). *QBX: a compiler for well-formed, auditable alpha programs.* ICAIF '26.
- **偏差清單方法論**：Kong, Y. et al. (2026). *Evaluating LLMs in Finance Requires Explicit Bias Consideration.* arXiv:2602.14233.
- **Agent harness 效應**：Kapoor, B. et al. (2024). *AI Agents That Matter.* arXiv:2407.01502；Zhang, Y. et al. (2026b). *Stop Comparing LLM Agents Without Disclosing the Harness.* arXiv:2605.23950.
- **Lineage — 同軸基準**：Qian, H. et al. (2026). *Quant-Arena.* arXiv:2610.30113；Zhang, K. et al. (2026a). *OpenFinGym.* arXiv:2606.26350；Gençay, E. (2026). arXiv:2608.27734；Qu, B., Chen, M. (2026). *CLQT.* arXiv:2606.29771；Cai, X. et al. (2026). *OpenPM.* arXiv:2608.09988.
- **Order-book 特徵家族**：Cont, Kukanov, Stoikov (2010)；Xu, Gould, Howison (2019)；Kolm, Turiel, Westray (2023)；Sirignano & Cont (2018)。
- **選模偏差理論**：Cawley & Talbot (2010)；Dwork et al. (2014)。
- **來源鏈接**：arXiv 摘要頁 https://arxiv.org/abs/2612.10760v1（本次輸入為可讀全文快取約 56,973 字元；圖片與附件未提取）。