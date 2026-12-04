<!-- ontology-5axis data=文本另类 horizon=中长周期 paradigm=生成式大模型 alpha=端到端表征 autonomy=全自动黑盒 -->

# NoLBERT-Calls-2023 解構（NoLBERT-Calls-2023）

> **來源發布**：2026-11-15 · （無 venue） · arXiv [2611.19849](https://arxiv.org/abs/2611.19849)
> **arXiv 原文**：[NoLBERT-Calls: Reading Earnings Calls Without Hindsight](https://arxiv.org/abs/2611.19849v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落點為「文本另類 × 中長周期 ×（名義）生成式大模型 × 端到端表征 × 全自動黑盒」，但實作是 encoder-only 對比學習適配、無生成解碼，真正解的是把 point-in-time 的時間邊界從 pretraining 延伸到 adaptation，使特徵層無後視，可被 2024 年起的樣本外回測使用。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `文本另类` | `中长周期` | `生成式大模型` | `端到端表征` | `全自动黑盒` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。

**TL;DR:** ①用僅以 1976–1995 年文本預訓練的 NoLBERT，在財報電話會上做兩階段對比學習適配，全程不讀 2023-12-31 之後的文本。②訊號來自電話會本身：分析師提問與管理層回答天然配對，同場其他回答作 hard negatives，損失為 symmetric InfoNCE + MLM（τ=0.05、λ=1）。③對時間軸的意義是：後視偏誤坐在 encoder 特徵裡，hold-out 測試期救不了，只有移動 encoder 的閱讀截止日能救。④主測 20,323 場、254,575 題 within-call answer retrieval，released model Top-1 78.0%、chance 8.0%、零樣本 NoLBERT 26.3%；但同配方 150 分鐘下 NoLBERT 是四個 encoder 中最差的 67.0%（FinBERT 74.7%），領先來自約 13 GPU-hours 的分階段長訓練。

**X-Ray.** 這篇的價值不在 78.0%，而在它把「無後視」變成可審計的工程時間戳：NoLBERT 預訓練語料止於 1995；stage 1 讀各國 calls 至 2012-12-31；stage 2 讀美國 calls 至 2023-12-31；released model 的選模在 300 場 2024 calls 上完成；主測試為 2025–2026。另有一組時間檢驗：stage-1 checkpoint 在 2013–2015 的 300 場選出，time test 以 2013–2024 每年 500 場加上主測試檢查 look-ahead premium。它踩過的舊坑是：point-in-time encoder 乾淨但讀不懂專業文本（NoLBERT 零樣本 26.3%，輸給只數共同詞的 BM25 58.2%），「乾淨」與「好用」被迫二選一；本文用對比學習證明兩者可以兼得，代價是 compute。它打不開的 envelope 很明確：§4.5 自承任務 mirror 訓練目標，主測衡量技能保留而非遷移到經濟結果；§5.5 顯示 passage matching 只有 7.6%，輸 TF-IDF 12.6%。對量化讀者而言，這是一個帶時間戳的特徵抽取器與一套可複用的 look-ahead premium 檢驗設計（含 2012-cutoff placebo），不是一個已經接上 return／volatility 的 alpha。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 維度 | 前作／基線做法 | 本文改動 | 換來什麼／代價 |
|---|---|---|---|
| 時間邊界 | FinBERT 預訓練含 2004–2019 電話會；E5/BGE/mpnet 網頁語料無日期控制 | 起點 NoLBERT（1976–1995），stage 1 讀各國 calls 至 2012-12-31、stage 2 讀美國 calls 至 2023-12-31 | 特徵層無後視；代價是 base 讀不懂現代電話會（零樣本 26.3%） |
| 領域能力 | 續預訓練／FinBERT 式 MLM | 電話會問答對比（symmetric InfoNCE）+ MLM 雙損失 | 四 encoder 同配方下 gain between 41 and 58 points；但同配方 NoLBERT 仍最差（67.0%） |
| 標籤來源 | 需 return、人工標註或合成資料 | 完全自監督：問題–回答對 + 同場 passage 對 | 無標籤、無合成；缺點是題型單一，主測與訓練目標同構 |

### 1.2 ⚡ Eureka

同一場電話會裡，分析師的問題天然只有一個正確答案，而其他回答共享同一家公司、同一季度、同一套詞彙——這些就是最難的負樣本。直覺：一般 retrieval 的負樣本來自別家公司，模型只要認出「這是哪家公司」就能得分；把候選池鎖進同一場 call，就強迫模型學「回答是否真的回應了這個問題」而不是「這是不是同一家公司」。這也解釋了為何 blended word overlap 只再加 1.0 point：共同詞能講的，模型已經學完。

### 1.3 信息流

```
S&P Capital IQ transcripts：1,318,483 份 → 保留最處理版本後 416,463 calls / 16,657 firms / 98 countries
        │  清洗：無文本、turn 斷號、<500 詞、重複、非英語
        ▼
exchange = analyst question → management answer
passage  = management speech 的 200-word window
        │
        ├─ stage 1：NoLBERT（預訓練文本 1976–1995）
        │   all-countries calls, up to 31 Dec 2012
        │   480 min / 1×RTX 3060 / about 19,000 steps / best step 17,451 / val top-1 70.3%
        ▼
        ├─ stage 2：US calls, up to 31 Dec 2023
        │   2 × 150 min / 1×T4 / up to 32 exchanges per call / answers 256 tokens
        │   validation top-1 80.3% → 80.7%（released）
        ▼
NoLBERT-Calls-2023（half precision）
        ▼
每題對同場所有 answers 算 cosine，rank r_q = 1 + #{ a ≠ a_q : s(q,a) ≥ s(q,a_q) }；平手算輸
```

## §2 · 數學層

📌 **Napkin Formula**

```
e(x) = h̄(x) / ‖h̄(x)‖,   h̄(x) = (1/T) Σ_t h_t(x)
u_i = e(q_i),  v_i = e(a_i),  s_ij = u_iᵀ v_j / τ,  τ = 0.05
L_NCE = −(1/2B) Σ_i [ log softmax_j(s_ij) + log softmax_j(s_ji) ]
L = L_NCE + λ·L_MLM, λ = 1；回答／passage 側 15% masking
```

複雜度：每 batch B=32 對；similarity 矩陣 O(B²·d)，d=768（DeBERTa-v3-base 架構，12 encoder layers、hidden size 768）。stage 1 序列長度為 question 128 / answer 128；stage 2 為 question 128 / answer 256。成本主要由 B² 與 answer token 數驅動。

直覺：InfoNCE 教「兩段文本像不像」；MLM 教「電話會詞彙長什麼樣」。τ=0.05 讓 softmax 極尖銳，等同對同場難負樣本施壓。訓練細節：AdamW、learning rate 2×10⁻⁵、weight decay 0.01、betas (0.9, 0.98)、clipping at 1、5% warm-up 後 cosine decay；75% batches 為問答對、25% 為同場 passage 對；stage 2 第二輪重啟 optimizer 與 schedule。

## §2.5 · 帶數字走一遍（Worked Example）

> 以下全部為假設／示意數字，用來手算機制，不是論文實證結果；論文真實數字見 §5。

1. 假設某場電話會有 4 個回答，某問題對 4 個回答的 cosine 相似度（假設）為 `s = [0.62, 0.41, 0.38, 0.35]`，真答案為第 1 個。
2. 除以 τ=0.05（即 ×20）：`[12.4, 8.2, 7.6, 7.0]`。
3. Softmax 近似：`e^12.4 ≈ 2.4×10⁵`、`e^8.2 ≈ 3.6×10³`、`e^7.6 ≈ 2.0×10³`、`e^7.0 ≈ 1.1×10³`，分母 ≈ `2.47×10⁵`。
4. 真答案機率 ≈ `2.4×10⁵ / 2.47×10⁵ ≈ 0.97`；單向 NCE loss ≈ `−ln 0.97 ≈ 0.03`，另一向與 MLM 項另加。
5. 若模型只靠「同一家公司」取巧，四個相似度假設被壓成 `[0.45, 0.44, 0.43, 0.42]`，×20 後 softmax 幾乎均勻，單向損失近 `ln 4 ≈ 1.39`——這就是同場 hard negatives 封死取巧路徑的數學直覺。

## §3 · 數據層

- **來源**：S&P Capital IQ 逐字稿，經 WRDS 取得；key-development type 48；保留每場最處理後版本，1,318,483 份縮為 **416,463 calls / 16,657 firms / 98 countries**。美國 call 定義為任一關聯公司為美國公司：**232,324 calls / 7,427 firms**；**99.7%** 帶 GVKEY，可直接串 Compustat／CRSP。原始文本為授權資料，不轉散布。
- **時間邊界必須分列，不可互相代稱：**

| 階段 | 時間邊界 | 數量／規模 |
|---|---|---|
| 預訓練（NoLBERT，外部模型） | 1976–1995 出版文本 | 本文未重訓；原始預訓練量未披露 |
| Tokenizer／詞表 | 隨 NoLBERT 自帶 own vocabulary 與 masked-word head，未用電話會語料重建 | 未披露 |
| Stage 1 適配 | all-countries calls, up to 31 Dec 2012 | 原文未給 all-countries 全量；僅給 US calls up to end 2012：59,523 calls、1,067,124 exchanges |
| Stage 2 適配 | US calls, up to 31 Dec 2023 | 196,569 calls、3,052,636 exchanges、785,924 passages |
| 驗證（released model 選模） | 300 US calls from 2024 | 3,763 questions |
| 主測試 | Every US call from Jan 2025 to Oct 2026，with at least three exchanges | 20,323 calls、254,575 questions（2025：11,183；2026：9,140） |
| 時間檢驗（stage-1 選模） | 300 US calls from 2013–2015 | 5,398 questions |
| 時間檢驗（time test） | 500 random US calls a year, 2013–2024，then main test | 每年 6,268 至 8,864 questions |
| Topic 擬合 | 本文未執行；§6 “Uses” 僅列為未來用途 | 未驗證 |

- **結構漂移**：隨機抽樣顯示中位 call 約 6,900 words，其中 prepared remarks 2,900、Q&A 3,800；中位 6 位分析師；executives speak 82% of words。每場 exchanges 由 27 降至 13；Q&A words 由約 4,500（2006）降為 3,700（2025），故單題答案明顯變長，這是 256-token 窗口有效的資料面原因。主題強度在測試年出現訓練期未達的峰值：pandemic 由 0.4%（2019）至 86%（2020）；tariffs 由 6%（2024）至 57%（2025）；artificial intelligence 由 23%（2023）至 55%（2026）。
- **容量／樣本外假設**：美國覆蓋率自 2010 年起每年 11,000–14,000 calls；非美由 5,004（2011）增至 18,578（2025）。驗證與測試以固定 seed 抽一次、所有 reader 共用。**本頁推斷**：單一供應商 + 英文 + 99.7% GVKEY，隱含「可連結 Compustat/CRSP 的公司樣本框」；原文未以「未連結者」檢定 survivorship，不以本頁推斷當偏誤證據。

## §4 · 代碼層

| 項目 | 內容 | 狀態 |
|---|---|---|
| Repo | `https://github.com/Shivesh777/NoLBERT-Calls` | 公開；含 code、aggregate results、released model |
| Checkpoint | NoLBERT-Calls-2023，half precision + checksums | 權重 research use；stage-1 權重是否隨附：所讀文本未見 |
| License | 程式碼 MIT；權重 for research use | 非全開放 |
| 基礎模型 | NoLBERT（Kakhbod and Li, 2025；DeBERTa-v3-base，12 layers、hidden 768） | 外部依賴 |
| 數據可得性 | S&P Capital IQ via WRDS；授權、不可轉散布；repo 不含任何 transcript text | 複現最大瓶頸 |
| 複現難度 | 硬體門檻低：one RTX 3060 (12 GB) + one T4，released model 總計 about 13 GPU-hours；數據門檻高 | 中／低 |

## §5 · 評測 / Benchmark

> 以下「前SOTA」欄沿用模板名，但來源稱這些是 word-overlap、pretrained、shared-recipe 等比較組，**並非文獻 SOTA**；本文只宣稱領先其自建比較組。所有數字皆為 within-call answer retrieval，並非 Sharpe／AR／MDD。Δ 欄若原文有 paired difference，直接引用原文區間；否則以同列兩個來源值做算術差。

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---|---|---|
| 全美 call 2025-01–2026-10（20,323 calls、254,575 questions） | Top-1（%）：NoLBERT zero-shot | 26.3 | 78.0 | +51.7 [51.5, 51.9] |
| 同上 | Top-1（%）：BM25 | 58.2 | 78.0 | +19.8 [19.6, 20.0] |
| 同上 | Top-1（%）：E5-base-v2 | 59.3 | 78.0 | +18.7 [18.5, 18.9] |
| 同上 | Top-1（%）：FinBERT-Calls-2023，shared recipe，128-token answers | 74.7 | 78.0 | +3.4 [3.2, 3.5] |
| 同上 | Top-1（%）：ChronoBERT-Calls-2023，shared recipe，256-token answers | 77.0 | 78.0 | +1.0 [0.9, 1.2] |
| 同上 | Top-1（%）：NoLBERT-Calls-2023, same recipe | 67.0 | 78.0 | +11.1 [10.9, 11.2] |
| 同上 | MRR（%）：ChronoBERT-Calls-2023 at 256 tokens | 85.7 | 86.4 | +0.7pp |
| 同上 | Top-1（%），雙方皆 + word overlap：ChronoBERT-Calls-2023 at 256 tokens | 77.9 | 79.0 | +1.1 [0.9, 1.2] |

補充（同表／同文）：released model 的 Top-3 = 94.0；call-weighted Top-1 = 80.2；2025 = 77.8%、2026 = 78.3%；按候選答案數分箱，由 89.3%（3–5 個 answers）降至 69.8%（>25 個 answers），排序不變，released model 每箱領先 ChronoBERT-Calls@256 為 0.6 至 1.3 points。時間檢驗：released model 對 NoLBERT-Calls-2012（同配方）在 2013–2023 平均領先 +12.0、2025–2026 平均領先 +12.9，premium −0.9 [−1.2, −0.5]；改以 2021–2023 為基準 premium +0.3 [−0.3, +1.0]；兩個 2012-cutoff placebo 的 premium 為 +0.2。

**解讀：**

1. **+51.7pp（26.3 → 78.0）幾乎全是 domain adaptation，不是 point-in-time 的功勞。** 同配方對照為證：150 分鐘下四個 encoder 都落在 67.0%–74.7%，NoLBERT 反而最低。切勿讀成「NoLBERT 語料老所以更準」。

2. **ChronoBERT 的 +1.0pp 不應稱「唯一算力對齊」。** ChronoBERT-Calls-2023@256 是 shared 150-minute recipe 的結果；released model 是 staged adaptation、總計 about 13 GPU-hours。該列只在「256-token 讀取窗」上可對齊，不在 compute／recipe 上對齊。

3. **Stage-2 recipe 只為 NoLBERT 調過；ChronoBERT 改讀 256-token answers 就從 72.3% 升至 77.0%，即 +4.7 points。** 因而 1.0pp 是「NoLBERT 專屬調參 + 更長 staged adaptation」對「shared recipe ChronoBERT」的混合差，不可外推為 base model 優勢。

4. **無任何 Sharpe／return／MDD 數字，也無交易成本。** 一切「拿它做 alpha」都需另做 return 檢定；原文 §6 明言經濟結果未測。

5. **每次 run 只有一個 training seed。** 區間覆蓋測試 call 抽樣，不覆蓋訓練隨機性；1.0pp 量級差距在別 seed 下是否穩定，原文未答。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations（可定位）

- §5.6／§6：**每次 run 只用一個 training seed**；區間只覆蓋測試 call 抽樣，不含訓練隨機性。
- §5.3／§6：**stage-2 recipe 只為 NoLBERT 調過**；其他 encoder 只跑一次 shared recipe，作者自承 it might close part of the gap。
- §6：**stage 2 與全部測試只用單一供應商的美國 call**；其他國家／其他供應商是 natural next test sets，未測。
- §6：**answer retrieval 衡量閱讀，不測經濟結果**；volatility 或 call 後 return 的增益 is not tested here。
- §6：**逐字稿授權條款禁止把文本送入 hosted LLM 服務**，故比較不含可託管 open-weight generative models。
- §6：**time test 本身有限**：每年 500 場，且所有模型領先度在訓練年份呈上行趨勢，故同時報告全訓練期與最後三年（2021–2023）兩種 premium。
- Table A1 note：時間檢驗中 2013–2015 為 stage-1 checkpoint 選模年份，2024 為 2023 模型選模年份，故對相應模型不是完全 untouched 的測試年。

### 6.2 推斷的隱含假設（本頁推斷，非作者主張）

- **任務同構假設**：主測 mirror 訓練目標（§4.5 自承）。78.0% 主要證明「技能保留」，不是「表徵通用金融能力」；passage matching 7.6% vs TF-IDF 12.6% 是反例。
- **regime 假設**：測試年出現訓練期未達的主題強度。作者觀察 2012-cutoff stage-1 model 在 2013 年 70.1%、2026 年 71.5%，但這是單任務、單模型族的觀察，非所有 encoder／市場的必然結論。
- **容量／成本假設**：about 13 GPU-hours 是訓練端門檻；前提是已握有授權 transcripts。inference 需對同場全部 answers 打分，候選 >25 的 call 準確率降至 69.8%，長 call 成本與難度同時上升。原文未計 inference 成本。
- **時間戳假設**：無後視由建構保證（未讀 2023-12-31 後文本），但只排除「訓練語料後視」；不排除清洗／「保留最處理版本」流程中的未來資訊。原文未討論此點，圖表／附件待核。
- **樣本框假設**：以 99.7% GVKEY 串接與「任一關聯公司為美企」定義美國 call，樣本框由資料供應商決定；原文未報告少數未連結者處理，但不足以支撐 survivorship 指控。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| NoLBERT（Kakhbod and Li, 2025） | 同 1976–1995 預訓練語料；無呼叫領域適配 | 論文公開（arXiv:2509.01110） | zero-shot 26.3；同配方 67.0 |
| ChronoBERT-Calls-2023@256 | vintage 截止年；shared 150-min recipe + 256 token | 論文公開（arXiv:2502.21206） | 77.0；最接近，但訓練算力不同 |
| FinBERT-Calls-2023 | 預訓練含 2004–2019 calls（帶後視）；同配方 128 token | 論文公開（Huang et al., 2023） | 74.7；同算力下最強 base |
| E5 / BGE / all-mpnet | 無日期控制的 retrieval 語料 | 開源 | 59.3 / 58.1 / 57.5 |
| BM25 / TF-IDF | 無訓練詞重疊 | 公開 | 58.2 / 57.3；但 passage matching TF-IDF 12.6 勝本模型 7.6 |
| StoriesLM / DatedGPT | 生成式 vintage 家族 | 未核 | 本文未與之直接比較（TBD） |

🎤 **Interview Tip**

- **正確答**：「關鍵不是 78.0%，而是時間邊界被釘在特徵層：NoLBERT 預訓練止於 1995、stage 1 讀到 2012-12-31、stage 2 讀到 2023-12-31；released model 的選模在 2024，主測在 2025–2026。26.3 → 78.0 是 domain adaptation 的效果，不是 point-in-time 的效果，因為同配方下 NoLBERT 只剩 67.0%，四個 encoder 中最低。ChronoBERT@256 的 1.0pp 是 shared 150-min recipe 對 staged about 13 GPU-hours 的混合差，不能說同算力。文章最可複用的是含 2012-cutoff placebo 的 look-ahead premium 檢驗；而且只有單 seed。」
- **錯答**：「NoLBERT 用 1976–1995 的乾淨語料，所以比 FinBERT 更準、更沒前視偏誤。」零樣本 26.3% 遠低於 BM25 58.2%，同配方下最差；「無後視」是建構性質，不是準確率來源。
- **加分答**：可指出 time test 的 −0.9 [−1.2, −0.5] 與短窗 +0.3 [−0.3, +1.0] 兩種讀法都不能簡單說「完全無效」；並點出 stage-1 選模年份（2013–2015）與 2024 對對應模型不是 untouched，以及單一供應商與單 seed 是外部效度缺口。

### 7.1 可證偽預測（本頁推斷，帶日期）

1. **2027-12-31 前**：若將 staged recipe（32 exchanges/batch、256-token answers、2×150 min）套用於 ChronoBERT 或 FinBERT，released model 對它們的 1.0pp 領先很可能縮小。原文只稱 might close part of the gap，未做此實驗。
2. **2027-12-31 前**：把 released model 的問答相似度當 evasiveness／non-answer 指標，接到 2024 年起 call-window return 或 volatility 上，其增量經濟解釋力尚待正面證據；原文未測經濟結果，判顯著前不應預設有效。
3. **2027 年內**：預期會出現以更新年份為 cutoff 的同族 vintage（作者已提議 A family of vintages），並被拿去與本模型在 2025–2026 主測試比較；屆時本頁的 78.0% 將只是某一個 vintage 分數。
4. **可反駁條件**：若 (1) 中 NoLBERT 領先反而擴大，則「領先來自 compute 而非 base」的本頁判斷被推翻，需改為「1995 前語料對 modern earnings-call language 有額外好處」的假說。

## §8 · For the Reader

- **因子研究員**：把它當帶時間戳的文本特徵抽取器，不是 alpha。可繼承的是 §4.6 的 word-overlap blend 與 §7 的 premium 檢驗（含 placebo）；不可繼承的是未經 return 檢定的推論——你必須自己在 2024 之後的樣本外做 evasiveness／topic share 的增量測試。
- **組合配置／宏觀**：stage-1 具 2012 cutoff 的 vintage 對長樣本歷史研究有用，但 repo 只明列 released model；stage-1 權重是否實質可取得是執行前先確認項。2025–2026 主題強度（tariffs 57%、AI 55%）超出訓練期常態，跨 regime 穩定只有單任務觀察。
- **LLM-agent／NLP 研究者**：可複用的是「用文件自身結構造對（Q-A、同 call passage）」與同場 hard negatives；成本 about 13 GPU-hours。但主測與訓練目標同構，passage matching 只有 7.6%，不要拿 retrieval 分數當通用語意能力。
- **研究學生**：這是一份時間邊界如何寫才不自欺的範本：pretraining、stage 1、stage 2、validation、time test 各自年月分行列出，並用 2012 placebo 檢查統計量自身的漂移；照抄這個披露結構比照抄模型更有價值。
- **高頻執行**：不適用。無 intraday、無交易成本、無執行延遲；長 call（>25 個 answers）準確率降至 69.8%，inference 成本未披露。

## References

- 原文：*NoLBERT-Calls: Reading Earnings Calls Without Hindsight*，arXiv:2611.19849v1（2026-11-15）。https://arxiv.org/abs/2611.19849v1
- 基礎模型：Kakhbod and Li, *NoLBERT: a no lookahead(back) foundational language model*，arXiv:2509.01110。
- 對照模型：He et al., *Chronologically consistent large language models*（ChronoBERT），arXiv:2502.21206；Huang, Wang and Yang, *FinBERT*, Contemporary Accounting Research 40(2), 2023。
- 方法 lineage：van den Oord et al.（InfoNCE），arXiv:1807.03748；Gao, Yao and Chen（SimCSE），EMNLP 2021；Reimers and Gurevych（Sentence-BERT），EMNLP-IJCNLP 2019；Gururangan et al.（Don’t stop pretraining），ACL 2020；Robertson and Zaragoza（BM25），FnT IR 2009。
- 數據：S&P Global Market Intelligence, S&P Capital IQ transcripts（WRDS, key-development type 48, 2026）。
- 代碼／權重：https://github.com/Shivesh777/NoLBERT-Calls（程式碼 MIT；權重 research use）。
- 本頁未核項：Figure 1–6、Table A1–A7 全表細格，以及 NoLBERT／ChronoBERT／DatedGPT 權重釋出條款（TBD）。