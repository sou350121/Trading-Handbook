<!-- ontology-5axis data=文本另类 horizon=日频波段 paradigm=生成式大模型 alpha=端到端表征 autonomy=全自动黑盒 -->

# Nemotron 3.5 Decision / model-distillation-finetuning-recipes 解構（Nemotron 3.5 Decision / model-distillation-finetuning-recipes）

> **導讀發布**：2026-12-18 · NVIDIA Technical Blog
> **QuantML 導讀**：[英伟达开源模型蒸馏方案，基于 8B 决策模型的金融新闻事件自动标注](https://mp.weixin.qq.com/s?__biz=Mzg2MzAwNzM0NQ==&mid=2247495076&idx=1&sn=fa209c85562ee81f4bfa828a1e23dde8&chksm=ce7d8abaf90a03acd8b27b8548b70c1736b1a1b311c28ff748d6ffb8fe14085b751b058818a6#rd)
> **核心定位**：五軸落點為文本另類 × 日頻波段 × 生成式大模型 × 端到端表徵 × 全自動黑盒；它把 35 類金融新聞事件標註從自回歸提示工程改造成單次前向候選打分與 8B 蒸餾適配，補的是小模型零樣本校準差、大模型逐條打標成本高的工程 gap。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `文本另类` | `日频波段` | `生成式大模型` | `端到端表征` | `全自动黑盒` |

**Status:** v0.5 — 基於 QuantML 導讀（有原文則以原文為準）。細節待原論文核。

**TL;DR:** 開源 PyTorch 配方，用 Nemotron 3 Super 教師標籤蒸餾 Nemotron 3.5 Decision 8B，做 35 類金融新聞事件標註；核心 trick 是單次前向同時評估全部候選類別並輸出概率，無需自回歸生成，再以 LoRA 或全量微調跑 1 個 epoch。這對「生成式大模型 × 端到端表徵」軸的意義是把生成任務改成可校準的候選打分，讓事件概率可直接進閾值／權重流水線。導讀關鍵數字：凍結基線 54.90%、ECE 39.91%；LoRA 91.80%、ECE 0.54%；全量 91.63%、ECE 0.48%。但這些是與教師模型參考標籤的一致性，不是人類金標或實盤 alpha。

**X-Ray.** 五軸 Pareto 上，這條路線把「文本另類 → 日頻波段」的事件抽取從生成式解碼推向判別式打分：8B 模型單次前向評估 35 類，解掉自回歸格式漂移與大模型逐條打標的吞吐／成本痛點，並用教師標籤蒸餾把 ECE 從 39.91% 壓到 0.54%／0.48%。它打不開的 envelope 是：沒有 P&L、沒有真實市場人工標註、沒有 inference 成本與跨 regime 驗證，且 accuracy 本質上是與 Nemotron 3 Super 標籤一致。對量化讀者，價值在「可校準事件概率＋可復現蒸餾配方」，不是已證 alpha；若把 91.80% 當事件真相會高估。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

導讀未給明確「前作版本」或論文 ablation；下表以導讀描述的常規做法作對照，不是原論文實證分解。

| 改動 | 導讀描述的常規做法（對照） | 本方案 | 解掉的工程坑 |
|---|---|---|---|
| 輸出接口 | 把類別塞進提示詞，讓模型逐 token 吐標籤文本 | `AutoModelForDecision` 單次前向同時評估全部候選類別，直接輸出概率分佈 | 自回歸解碼延遲與格式漂移 |
| 監督信號 | 大推理模型逐條打標，或 8B 零樣本推理 | Nemotron 3 Super 生成參考標籤，1 個 epoch 蒸餾到 Nemotron 3.5 Decision 8B | 大模型吞吐／成本與小模型精度／校準 |
| 可用性指標 | 只看 accuracy | 同報 Accuracy、Macro F1、NLL、ECE；ECE 由 39.91% 到 0.54%／0.48% | 高置信錯判不可直接進生產閾值 |

### 1.2 ⚡ Eureka

一句話 trick：把「分類」從生成式解碼改寫成一次前向的候選打分，再用教師標籤把 8B 打分器拉進可校準區間。直覺是：問題模板與全部 35 類描述已在同一個提示裡，模型只需一次注意力前向給出各候選概率，解碼成本與格式漂移同時被移除。

### 1.3 信息流

```text
taxonomy.json（決策問題 + 35 類事件描述）
        │
FinHeadlineMix 標題 ── NeMo Data Designer / NeMo Curator 去重
        │
Nemotron 3 Super 教師模型生成參考標籤
        │
convert_chat.py → decisions.jsonl → split_data.py → train / validation / test
        │
Nemotron 3.5 Decision 8B（--native-decision）
        │  單次前向：問題 + 全部 35 類描述 → 候選概率分佈
        ├─ LoRA（PyTorch DDP）
        └─ 全量微調（分組 FSDP2）
        │
evaluate.py → score.py → score.json / score.md / predictions.jsonl / run.json
```

## §2 · 數學層

📌 **Napkin Formula**（標準寫法；導讀只說「最小化候選事件概率分佈上的交叉熵」，未逐字給公式）：

$$
\mathcal{L}=-\log p(y\mid x,\mathcal{C}),\qquad
\mathrm{ECE}=\sum_m \frac{|B_m|}{N}\left|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\right|
$$

直覺：$p(y\mid x,\mathcal{C})$ 是模型在候選類別集合 $\mathcal{C}$ 上給正標籤 $y$ 的概率；$p_y$ 越大，交叉熵越小。ECE 則把樣本按置信度分箱，量「置信度」與「命中率」的差距；兩者都是越低越好。

複雜度：單次前向、無自回歸解碼；主要成本是問題模板與全部 35 類描述重複拼接後的序列長度，以及 4 卡分散式訓練的顯存與通信。具體 FLOPs／推理延遲未披露。

Loss／訓練細節：LoRA 凍結基座，只更新注意力層與前饋網絡線性投影的低秩更新，配置含 `--lr 3e-4 --rank 32 --alpha 64 --dropout 0`；全量微調放開 Transformer 塊與最終歸一化層，凍結 token embeddings 與輸出頭，`--lr 5e-6`；兩者皆 `--batch 768 --per-device-batch-size 192 --epochs 1`，1 epoch 為 248 步，BF16，LoRA 用 PyTorch DDP，全量用分組調度 FSDP2。LoRA 導出時自動把適配器權重合併回基座。

## §2.5 · 帶數字走一遍（Worked Example）

> 本節為**符號示意**，不是論文實證；為守數字紀律，不引入導讀未給的臆造數值。真實數值一律留在 §5。

1. **假想輸入**：取導讀格式示例標題 `Example Corp acquired Sample Labs.`，候選類別集合大小記為 $K$（導讀實例 $K=35$），教師標籤為 `acquisition`。
2. **單次前向**：把問題模板與全部 $K$ 個候選描述拼接，模型一次前向輸出正規化概率向量 $p=(p_1,\dots,p_K)$。
3. **Loss**：交叉熵為 $\mathcal{L}=-\log p_{\text{acquisition}}$；若模型把 `acquisition` 的概率給高，Loss 小；若錯類仍高置信，NLL 與 ECE 都會被拉高。
4. **校準**：按置信度分箱 $B_m$，ECE 以各箱「命中率與平均置信度之差」加權求和；高置信錯判會直接放大 ECE。
5. **適配**：LoRA 只更新低秩矩陣；全量微調更新 Transformer 塊與最終歸一化但凍結 embeddings／輸出頭；跑 1 個 epoch 後比 Accuracy、Macro F1、NLL、ECE。本例不推導數值，實際結果見 §5。

## §3 · 數據層

- **來源**：開源合成金融新聞標題庫 FinHeadlineMix；NVIDIA 先用 NeMo Data Designer 與 NeMo Curator 做語義去重，再參照論文 *Scaling Laws for Task-Specific LLM Distillation* 建 35 類金融事件分類體系，含 Earnings Surprise、Guidance Revision、Credit Rating Action、Cybersecurity Incident 與兜底 OTHER 等。
- **規模／切分**：分層切分為 189,990 條訓練標題、10,000 條驗證標題、10,151 條留出測試標題。
- **Token 預算**：訓練集純標題正文共 510 萬個 token；但每條樣本都要重複餵入問題模板與全部 35 類描述，1 個 epoch 實際訓練總 token 數為 2.623 億，導讀稱相當於純標題長度的五十多倍。
- **頻率／市場／時段**：事件級文本標註，不是日頻價格序列；導讀未限定市場、語言與時段，未披露。
- **樣本外與容量假設**：測試集留出，超參只按驗證集選，測試集最後做微調前後橫向對比；但測試標籤同樣由教師模型生成，評的是「對教師標籤一致度」。訓練硬體為 1 台 GB200 NVL72 計算托盤（4 卡），換硬體需調進程數與單卡 batch，耗時不能直接外推。

**時間邊界分列**：預訓練截止日未披露，不可由文章日期反推；tokenizer 邊界未披露，只知接口依賴 Transformers 5.24.1；本次適配邊界為 1 個 epoch 微調，文章日期 2026 年 12 月 17 日／導讀 2026-12-18；topic／標籤擬合邊界為 35 類體系參照 *Scaling Laws for Task-Specific LLM Distillation*，FinHeadlineMix 與教師標籤的生成時間未披露。

## §4 · 代碼層

| 項目 | 內容 |
|---|---|
| Repo | `model-distillation-finetuning-recipes`（導讀稱 NVIDIA 開源 PyTorch 配方） |
| Checkpoint | `NVIDIA-Nemotron-3.5-Decision-8B-BF16`；教師為 Nemotron 3 Super |
| License | TBD（導讀未披露） |
| 複現難度 | 中高：需支援 BF16 的 NVIDIA GPU、4 卡並行、Transformers 5.24.1；完整 35 類標籤需自備 |
| 數據可得性 | FinHeadlineMix 為開源合成標題庫；倉庫 `chat.jsonl` 僅四分類輕量示例，35 類篩選後標題與教師參考標籤需自行準備，具體可得性 TBD |
| 主要入口 | `convert_chat.py`、`split_data.py`、`finetune_fsdp2.py`、`evaluate.py --native-decision`、`validate_checkpoint.py`、`score.py` |

## §5 · 評測 / Benchmark

導讀未提供外部 SOTA；下表「前SOTA」欄放導讀唯一基線「預訓練基線（凍結）」，**不是 SOTA**。LoRA 與全量微調是兩個適配結果，不是集成，也不能互相代稱。Δ 固定為「本方法 − 前SOTA」；NLL／ECE 越小越好，因此負值代表下降。

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---:|---:|---:|---:|
| FinHeadlineMix 35 類 / 留出測試（LoRA） | Accuracy | 54.90% | 91.80% | 36.90pp |
| FinHeadlineMix 35 類 / 留出測試（全量） | Accuracy | 54.90% | 91.63% | 36.73pp |
| FinHeadlineMix 35 類 / 留出測試（LoRA） | Macro F1 | 54.96% | 80.92% | 25.96pp |
| FinHeadlineMix 35 類 / 留出測試（全量） | Macro F1 | 54.96% | 81.35% | 26.39pp |
| FinHeadlineMix 35 類 / 留出測試（LoRA） | NLL | 2.9196 | 0.2067 | -2.7129 |
| FinHeadlineMix 35 類 / 留出測試（全量） | NLL | 2.9196 | 0.2080 | -2.7116 |
| FinHeadlineMix 35 類 / 留出測試（LoRA） | ECE | 39.91% | 0.54% | -39.37pp |
| FinHeadlineMix 35 類 / 留出測試（全量） | ECE | 39.91% | 0.48% | -39.43pp |

解讀：ECE 由 39.91% 到 0.54%／0.48%（導讀稱 0.5% 左右）最像「可校準性」改善；準確率由 54.90% 到 91.80%／91.63%，導讀稱拉高 36 個百分點以上。但因為參考標籤由 Nemotron 3 Super 生成，Accuracy／Macro F1 的 Δ 只能解讀為「對教師標籤一致度」提升，不能直接說成人工金標事件識別率或實盤 alpha。LoRA 在 Accuracy（91.80% 對 91.63%，導讀稱高 0.17 個百分點）與 NLL（0.2067 對 0.2080，導讀稱略低一籌）上表現更優；全量則在 Macro F1（81.35% 對 80.92%）與 ECE（0.48% 對 0.54%，導讀稱微弱上風）上表現更優。單 epoch、單一資料集、無多 seed／置信區間，過擬合與資料泄漏風險不能由導讀排除；訓練耗時有給，但 inference 成本、延遲、交易成本未披露。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations

**僅讀 QuantML 導讀；原論文作者自述限制未核；導讀未見不代表論文沒有，圖表／附件待核。** 所讀導讀未見：多 seed、置信區間、外部 SOTA、人工標註驗證、跨市場／跨語言測試、推理成本與延遲、教師標籤噪聲評估、原論文完整 limitations 段落。前述時間邊界須分列：預訓練截止未披露、tokenizer 邊界未披露、適配為本次 1 個 epoch、topic／標籤生成時間未披露；不可把預訓練截止日套到適配後權重，也不可由文章日期反推訓練時長。

### 6.2 推斷的隱含假設

以下為本頁推斷，不是原論文已證結論，且不構成跨所有系統的必然斷言：

- **標籤假設**：教師模型 Nemotron 3 Super 的參考標籤被當作可接受監督信號；若教師錯標，8B 會蒸餾其偏差，ECE 也僅對教師標籤校準。
- **分佈假設**：FinHeadlineMix 合成標題與生產新聞同分佈；若真實長尾事件、OTHER 類或語言／市場漂移，Macro F1 與 ECE 可能惡化。
- **模板固定**：問題模板與 35 類描述固定；新增類別或改描述會改變提示長度與候選集合，需重算 token 預算並重訓／重校準。
- **容量與硬體**：訓練依賴 4 卡 GB200 BF16 與 FSDP2／DDP 配置；換硬體後 wall-clock 與顯存策略不可直接外推。
- **泄漏與污染**：分層切分假設無標題泄漏；但教師模型是否在預訓練見過相同合成標題未披露，存在蒸餾泄漏／基準污染風險（推斷）。
- **Regime 依賴**：只覆蓋日頻波段的事件標註，未證盤中、高頻或極端 regime；合成標題庫是否含退市／倒閉公司事件未披露，輔助數據缺失不能直接當成生存者偏差，需以原始生成流程核對。
- **成本假設**：訓練端到端耗時有給，但部署 inference 成本、延遲、交易成本未披露；不能把訓練較快等同生產較便宜。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| 大型推理模型逐條打標（Nemotron 3 Super 教師） | 成本／吞吐 vs 標籤質量 | TBD（導讀未給 license） | 導讀稱成本扛不住 |
| 常規對話 LLM 分類 | 自回歸生成標籤 vs 單次前向 35 類概率 | TBD | 慢且格式漂移 |
| 8B 零樣本 Decision（凍結基線） | 無適配 vs 1 個 epoch 蒸餾適配 | 本方案 checkpoint／recipe 開源 | 54.90%、ECE 39.91% |
| LoRA vs 全量微調 | 參數更新量 vs 牆鐘時間／顯存 | 同一 recipe | LoRA 1 小時 56 分 44 秒；全量 1 小時 36 分 58 秒 |

🎤 **Interview Tip**

- **正確答**：先說「單次前向候選打分＋教師蒸餾＋ECE 校準」；再補「accuracy 是對教師標籤一致，不是 SOTA 或人類金標」；最後說 LoRA 不一定更快（本例全量更快）且 1 個 epoch 不能外推。
- **錯答**：把 91.80% 說成真實事件準確率；把 54.90% 當 SOTA；把 35 類當通用分類器；把 LoRA 參數少等於牆鐘快；把合成標題結果當實盤 alpha。

### 7.1 可證偽預測

以 2026-12-18 導讀版本為基準，下一次公開更新驗證（具體日期 TBD）：

1. 若以人工金標重評，Macro F1／ECE 相對凍結基線的優勢方向仍存在，但數值會小於對教師標籤的結果（幅度未披露）。
2. 新增事件類別或改提示模板後，ECE 會先惡化，需重校準；凍結基線與微調版的差距不會自動保持。
3. 在真實長尾新聞流上，OTHER 類與冷門事件的 Macro F1 會是主要失效點。
4. 以上為研究假說，尚待原論文與獨立實盤資料驗證。

## §8 · For the Reader

- **因子研究員**：可把 35 類事件概率當另類數據特徵，但先用人類標註抽檢教師標籤偏差；不要把 91.80% 當事件真相，重點看 ECE 與長尾 Macro F1。
- **高頻執行**：此方案是事件級／日頻波段標註，不是盤中執行模型；單次前向雖移除自回歸解碼，但部署延遲與推理成本未披露，不能假定即時。
- **組合配置**：適合做事件閾值過濾、風險標籤與權重調整的前置標註；導讀沒有 P&L、交易成本與跨 regime 驗證，不能直接當 alpha 證據。
- **LLM-agent**：`AutoModelForDecision` 的價值在受限分類與概率輸出，可避免 agent 生標籤時的格式漂移；需固定 taxonomy 與模板，並處理新增類別後的再校準。
- **RL 策略**：可把教師蒸餾標記當獎勵或狀態特徵的 bootstrap，但需顯式建模教師噪聲與分佈偏移；不建議把單一教師標籤當真值 reward。
- **研究學生**：先用倉庫 `chat.jsonl` 四分類示例跑通格式，再自行準備 35 類 taxonomy、篩選標題與教師標籤；注意 license TBD，復現前先核對原論文與倉庫。

## References

- NVIDIA Technical Blog《Fine-Tune NVIDIA Nemotron 3.5 Decision with PyTorch》（2026 年 12 月 17 日；作者 Lavinia Ghita、Dhruv Desai；URL 導讀未給，待補）。
- QuantML 導讀：[英伟达开源模型蒸馏方案，基于 8B 决策模型的金融新闻事件自动标注](https://mp.weixin.qq.com/s?__biz=Mzg2MzAwNzM0NQ==&mid=2247495076&idx=1&sn=fa209c85562ee81f4bfa828a1e23dde8&chksm=ce7d8abaf90a03acd8b27b8548b70c1736b1a1b311c28ff748d6ffb8fe14085b751b058818a6#rd)。
- Lineage：*Scaling Laws for Task-Specific LLM Distillation*；FinHeadlineMix；NeMo Data Designer；NeMo Curator；Transformers 5.24.1 的 `AutoModelForDecision`；Nemotron 3 Super 教師模型。
- 原論文：arxiv=None（導讀未給）；框架名 `model-distillation-finetuning-recipes` 待原論文／倉庫核對。