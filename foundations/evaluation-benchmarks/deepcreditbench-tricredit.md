<!-- ontology-5axis data=量价表格 horizon=跨周期 paradigm=监督回归 alpha=风险择时 autonomy=人机协同可解释 -->

# DeepCreditBench / TriCredit 解構（DeepCreditBench / TriCredit）

> **來源發布**：2026-12-22 · （無 venue） · arXiv [2612.39317](https://arxiv.org/abs/2612.39317)
> **arXiv 原文**：[DeepCreditBench: A Benchmark for Corporate Credit Risk Assessment](https://arxiv.org/abs/2612.39317v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：把「企業信用判斷」拆成**多 horizon 違約預測 → 跨環境遷移 → 分析性信用報告**三層的評測基準（TriCredit / DeepCreditBench），解的是「單一金融任務高分不能證明模型能形成並論證信用判斷」這個 prior gap；五軸落點為量價表格 × 跨周期 × 監督回歸 × 風險擇時 × 人機協同可解釋。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `跨周期` | `监督回归` | `风险择时` | `人机协同可解释` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。

**TL;DR:** ① 提出 DeepCreditBench，以 TriCredit 三層框架把違約預測、跨環境遷移與信用報告生成串成一條鏈，覆蓋 30 economies、11 industries、three macroeconomic regimes，合計 84,305 training and test instances。② 核心 trick 是**把標籤來源分開**：default 判斷對照 observed events，PD 與評級對照 NUS-CRI 的 model-based reference，敘事再用 rule-based 財務 driver 準則 + 產業／宏觀 keyword anchors 評。③ 對「風險擇時」軸★ 的價值在於揭露一個常見誤讀——ROC-AUC 0.755–0.804 的排序能力，與 0.5 門檻下的抓違約能力是兩件事（十個 LLM 有七個的 recall 低於 0.25）。④ 關鍵實證：九級 letter grade exact agreement 最佳 35.71%，高於 constant BBB 的 27.00%；但 rating migration 上沒有任何模型打敗 constant downgrade 基線。

**X-Ray.** 這不是 alpha 論文，是**評測工程論文**，但它處理的正是量化研究最常自欺的一點：balanced test 上的 AUC 與實盤可用的 threshold 決策是兩個不同的量。舊工程坑它拆了三個——(a) 一般金融 benchmark 的總分不能推論信用能力，因為信用是多 horizon、跨環境、要附理由的複合能力；(b) 結構模型輸入（precomputed distance to default）會把「別人的風險評估」灌進特徵，故明確剔除；(c) 轉移評測必須明講「變什麼、固定什麼」，否則 transfer 分數不可解釋。Pareto 上它換到的是精細的 failure-mode 地圖，代價是 default-enriched 抽樣（Tier III 700 cases 中 200 為 12 個月內違約）、無校準驗證、以及 Tier III 由 LLM judge 評分。打不開的 envelope：僅 listed firms、僅供給式輸入（不做 filings／earnings calls／news 檢索）、不含 domain-adapted 微調、retrieval 或 tool use，也完全不碰交易成本與容量。對量化讀者的意義是：把「排序／門檻決策／風險敘事」三個交付物分開做 go-no-go，而不是用一個 AUC 交差。

## §1 · 架構 / Core Mechanism

### 三大改動 vs 前作

| 改動 | 前作（源文所述） | DeepCreditBench / TriCredit |
|---|---|---|
| 評測目標對齊信用實務 | FinBen 將 bankruptcy prediction 置於 broader financial evaluation suite；來源主張「overall financial benchmark score 不能單獨建立模型如何評估企業信用」 | TriCredit 三層：Tier I 多 horizon default prediction、Tier II cross-environment evaluation、Tier III analytical credit report generation |
| 信用專屬設計 | CALM 研究 LLM-based credit scoring；其他工作做 corporate rating prediction、financial statement analysis | industry-appropriate features（Financials、Real Estate 用 cash-to-assets，其他 sector 用 current ratio）；四個 transfer scenario group（C1 cross-economy / C2 cross-regime / C3 cross-industry / C4 low-resource economy）；明確剔除 precomputed DTD |
| 評測延伸到 default 以外 | 先前多以單一分類任務或靜態推理為主 | 同一份報告內同時評 default judgement、investment-grade、九級 letter rating、rating migration、1/3/6/12 個月 PD term structure、PD–rating consistency 與 narrative reasoning |

### Eureka 一句話 trick

**把「能不能排序」與「能不能在固定門檻上抓出違約、且說得出為什麼」拆成互補的三層任務，並讓三層各自對照性質不同的參考答案**——default 對 observed event、PD 與評級對 model-based reference、理由對規則化 driver 與產業／宏觀 anchors。直覺：一個模型可以 s 排序正確但整批分數低於 τ=0.5，於是 recall 慘；這件事只有把 τ 寫死才會現形。

### 信息流

```
[ firm i @ month t ]
  ├── x_{i,t} : 12 個數值特徵（leverage、liquidity、volatility、valuation、macro …）
  └── c_{i,t} : economy + industry（Tier I LLM prompt 中設為 ∅，並省略 observation date）
        │
        ▼  f_h(x, c) → s^(h) ∈ [0,1]，ŷ = 1[s ≥ τ]        (Tier I, h ∈ {1,3,6,12} 個月)
        │
        ├──► Tier I  : balanced tests（250 defaults + 250 controls / horizon）
        │              ＋補測：natural default rates、threshold sensitivity、six-shot
        │
        ├──► Tier II : 80 source→target tasks（C1–C4，每 task 5 家、2D/3N 或 3D/2N）
        │              ML 在 source 上訓練、在 target 評估；zero-shot LLM 直接評 target
        │
        └──► Tier III: 700 cases（26 economies，其中 200 在 12 個月內違約）
                       輸入 + report template → {DEFAULT_12M, IG, 9 級 rating,
                       migration, PD(1/3/6/12), narrative |
                       risk drivers / industry adj. / macro adj.}
                        │
                        ├─ 60 分：六項 rule-based structured output
                        └─ 40 分：LLM judge（GPT-6.1 Sol）評 narrative
```

## §2 · 數學層

📌 **Napkin Formula**

```
s^(h)_{i,t} = f_h(x_{i,t}, c_{i,t}) ∈ [0,1],   ŷ^(h)_{i,t} = 1[ s^(h)_{i,t} ≥ τ ]        (1)
M_c = (1/|T_{c,M}|) Σ_t M_{c,t},   M_II = (1/4) Σ_{c=1}^{4} M_c                          (2)
B(π) = π·e_1 + (1−π)·e_0  vs  constant forecast π(1−π)                                   (4)
```

**直覺（2–3 句）**：式 (1) 把「風險分數」與「決策」硬切開，τ 固定為 common reference threshold（主結果 τ=0.5，且不在 test label 上調參），所以同一組分數可以同時有漂亮 ROC-AUC 與災難性 recall。式 (2) 的聚合順序是 task → scenario → 四 scenario 等權，**不 pool 跨 task 的預測**，因此單一難 task 不會被大量易 task 稀釋。式 (4) 用來反證 calibration 的判讀會隨類別比例反轉，而非斷言參考 PD 有問題。

**複雜度**：所讀文本未見時間／空間複雜度分析（TBD）。可查到的資源帳是**工程量而非演算法量**：ML 端 84 個 task × 五模型 × 三 seed 的 1,260 個 job 共 66,267 seconds；LLM 端記錄 54,419,242 tokens、估計 \$195.50。

**Loss／訓練細節**：Tier I／II 的 ML 為監督式二元分類，class weighting 與超參聯合選（weight ratio = (n₋/n₊)^b，b ∈ {0, 0.5, 1}）；Optuna TPE、50 attempts、最多 three enterprise-grouped source-validation folds；final refit seeds 42, 2026, 31415；preprocessing fitted within each training fold，test 只用於最終評估。LLM 端 temperature 0，Tier I／II max output tokens 256（Gemini 系列 1024），Tier III 4096。

## §2.5 · 帶數字走一遍（Worked Example）

> 以下為**假設／示意**流程，數值僅沿用原文的門檻、聚合與評分刻度；論文真實結果一律見 §5。

1. **輸入**：抽一個 firm-month，取 12 個數值特徵；示意固定 horizon h = 12 個月（原文 Tier I horizon 集為 {1,3,6,12}）。若跑 ML，另加一熱編碼 economy／industry；若跑 zero-shot LLM，prompt 只給 12 個 predictor 與 horizon，c 設為 ∅。
2. **決策**：模型回傳 s ∈ [0,1]，以 τ = 0.5 判 ŷ。示意：若某批案件的 s 全體偏保守而落在 0.5 以下，即使排序正確，recall 也會塌——原文觀測到十個 LLM 中有七個在此門檻下 recall 低於 0.25，正是這一步的後果。
3. **Tier I 聚合**：每個 horizon 500 test observations，四個 horizon 等權平均；ML 先按 seed 算再平均。
4. **Tier II 聚合**：每個 task 5 家、2D/3N 或 3D/2N → task 內算指標（分母為零時 Precision／Recall／F1 記 0）→ scenario 內 20 個 task macro-average → 四 scenario 等權。
5. **Tier III 打分**：structured 六項各 10 分共 60，narrative 40（risk driver 20 + industry adjustment 10 + macro adjustment 10）。PD 分項每 horizon 最多 2.5 分，判定用 log₁₀ 距離：≤ 0.4 滿分、≤ 0.8 給 1 分、其餘 0 分。
6. **檢查參考 PD 的可信度**（示意公式 (4)）：固定 200 個違約案的條件 MSE 與 500 個非違約案的條件 MSE，只改動 default share π 重算 B(π)。原文 Table 27 顯示，在 1%／5%／10% 三種假設比例下 reference PD 的 Brier 低於 constant π，但最後一行（觀測的 Tier III 混合）反轉——**同一組預測，比較結論隨抽樣比例改變**。

## §3 · 數據層

| 項目 | 內容（逐字自源文） |
|---|---|
| 規模 | 81,205 training 與 3,100 test assignments ＝ 84,305 instances；test split 去重後 2,089 distinct firms |
| 分層規模 | Tier I Train 2,000 / Test 2,000；Tier II Train 79,205 / Test 400；Tier III Test 700（Tier III has no training split） |
| 頻率／單位 | 月度 panel，單位為 firm-month；accounting 用當月可得的最新季報並 carry forward |
| 市場／產業 | 30 economies、11 BICS industries；Tier III 覆蓋 26 economies |
| 時段 | 歷史資料自 1990 起，panel 跨 1990 to 2025；evaluation cases concentrated in 2017–2023（Tier I test 2017-01 to 2021-12、Tier II／III test 2017-01 to 2023-12） |
| 標籤來源 | default = observed events（bankruptcy filing、逾寬限期未付、distressed restructuring 等）；reference PD 與 PD-implied rating 來自 NUS-CRI；migration 依一年期 rating transition，年內違約計為 downgrade |
| 抽樣 | Tier I 每 horizon 250 defaults paired with 250 controls（配對同 economy、industry、observation month；controls 於其後 12 個月未違約），125 pairs 在 2017–2019、125 在 2020–2021；補測 natural default rates 共 51,408 observations（每 horizon 僅 20 個 default） |
| 轉移設計 | 80 source–target tasks 分 C1–C4；C4 目標經濟體（Indonesia、Malaysia、Mexico、South Africa、Thailand）為**定性判斷**，源文明言「We applied no numerical cutoff」 |
| 參考解釋 anchors | 以同一 economy／宏觀期間／industry 內的分布，取 upper or lower 30% 為 salient；五個 rule-based driver group：leverage、liquidity、profitability、valuation、volatility |
| 容量／成本 | 所讀文本未見（TBD）：無交易成本、無市場容量、無 screening 決策成本模型 |

**樣本外假設的灰區**：Tier I 的 train/test 時間切分乾淨（1990-05 to 2016-12 / 2017-01 to 2021-12），但 **Tier II 的 train split 標示到 2025-11、test 為 2017-01 to 2023-12**，兩者在時間上重疊；C4 雖然換了 economy，仍屬回溯式（原文稱 retrospective cross-domain evaluation）。此為本頁對照 Table 6 的觀察，未見作者就此說明（待核）。

## §4 · 代碼層

| 欄位 | 內容 |
|---|---|
| Repo | 未釋出（原文僅稱 "The data and code will be made publicly available"；所讀文本未見連結）→ TBD |
| Checkpoint | 無新訓練權重；ML baseline 為現成套件，LLM 全走商用 API（OpenAI、Anthropic、Google、OpenRouter），無本地 GPU inference |
| License | 未披露（TBD） |
| 複現難度 | 中高：需 NUS-CRI 衍生欄位與 macro series；LLM 端依賴當時 API 型號（含 GPT-5.4、Claude Opus 4.6、Gemini 3.1 Pro 等）；Tier III 另依賴 judge 模型（GPT-6.1 Sol）與其 reasoning effort 設定 |
| 特殊性設定 | 84 個 task 中，78 個走 Optuna 搜參；**六個 Tier II task 因正類觀測僅來自單一公司（positive observations from only one firm）而使用 prespecified hyperparameters**，源文稱將納入 code release |
| 數據可得性 | 財務資訊 self-described 為公開可得；NUS-CRI 之 reference PD／PDiR 為外部研究機構產出，取得條件未在文本說明（TBD） |
| 資源帳 | ML 66,267 seconds（18.41 hours）；LLM 記錄 54,419,242 tokens、\$195.50，且源文明言六-shot、natural-rate 與 200 個 Tier III default case 的推論與評分**不在**此帳內 |

## §5 · 評測 / Benchmark

> **欄位聲明**：「前SOTA」為模板欄名，此處依源文填入的是**對照基線**（最強監督式 ML 或 constant predictor），源文未稱其為 SOTA；「本方法」欄填入的是受測 zero-shot LLM 讀數，本頁不主張任何受測 LLM 是論文提出的方法。Δ 一律為「本方法 − 前SOTA」。不同 Tier 的結果水平不得互相換算。

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---|---|---|
| Tier I（balanced，四 horizon 等權） | ROC-AUC | XGBoost 0.834 | Claude Sonnet 4.6 0.804 | — |
| Tier I（balanced，四 horizon 等權） | F1（τ=0.5） | Logistic 0.624 | DeepSeek-V4-Pro 0.691 | 0.067 |
| Tier I（balanced，四 horizon 等權） | Recall（τ=0.5） | Logistic 0.595 | DeepSeek-V4-Pro 0.633 | 0.038 |
| Tier II（80 tasks，四 scenario 等權） | ROC-AUC | CatBoost 0.763 | Gemini 3.1 Pro 0.783 | — |
| Tier III（700 cases） | 100 分總分 | 未披露（Tier III 欄之 ML 基線為「—」） | Gemini 3 Flash 55.57 |  |
| Tier III（700 cases） | 九級 letter grade exact agreement | Always BBB 27.00 | Claude Opus 4.6 35.71 | — |
| Tier III（700 cases） | rating migration exact agreement | Always downgrade 46.14 | DeepSeek-V4-Pro 41.57 |  |
| Tier III（700 cases） | PD term-structure 分項（占可用配分 %） | 未披露 | Gemini 3 Flash 26.56 |  |

**解讀**

- **真 capability 的部分**：Tier I 上四個樹模型基線的平均 ROC-AUC 點估計高於 zero-shot LLM（最高為 XGBoost 0.834，最高 LLM 為 Claude Sonnet 4.6 0.804）；源文指出最接近的一對 Random Forest 0.813 與 Claude Sonnet 4.6 0.804 只差 0.009，並明言小差異只作描述性。可靠訊號不是「誰贏」，而是**排序能力存在（LLM AUC 0.755–0.804）但 threshold 決策崩壞**——十個 LLM 有七個在 τ=0.5 下 recall 低於 0.25。這是 protocol 揭露的模型失效模式，不是基準漏洞。
- **不能宣稱的部分**：Tier II 的 LLM 優勢不成立——原文給的是 paired interval [-0.026, 0.066]，含零；C4 最大觀測差（Gemini 3.1 Pro 對 CatBoost）paired 估計 0.0847、95% 區間 [-0.0236, 0.1903]，同樣含零。且 C4 全部十個 LLM 的絕對表現都低於其在 C1 的表現，「相對競爭力 + 絕對辨識力較弱」並存。
- **口徑混用風險（最需注意）**：LLM 是 zero-shot、ML 是監督式，源文明言此比較描述的是**不同 adaptation regime** 下的表現。當目標域標籤可得時（68 of 80 tasks、含 16 of 20 C4 tasks），同一批五個 ML 模型的平均 ROC-AUC 由 0.767 升到 0.826，C4 由 0.707 升到 0.844。源文只說「Local labels therefore change the comparison substantially」，且該對照是回溯式（retrospective comparison）、不主張所有訓練標籤在事前可得；據此，Tier II 的 LLM 相對表現必須與 adaptation regime 併讀——餵入訓練標籤後差距縮小，說明「對手沒看標籤」是比較條件的一部分，但源文未把差異歸因為單一因素（本頁推斷，尚待驗證）。
- **類別不平衡／成本未計**：balanced test 掩蓋 base rate。natural-rate 補測（每 horizon 20 defaults）中 CatBoost 的 ROC-AUC 0.887、Claude Sonnet 4.6 0.784，但 τ=0.50 下 CatBoost 的 precision 僅 0.028、recall 0.379，且「All displayed F1 values are below 0.05」。文本未見誤判成本、審查容量或任何 breakeven 設定。
- **Tier III 的基準結構問題**：letter grade 的 8.71pp 優勢是對 constant BBB，而非對 ML 基線（Tier III 無 ML baseline）。migration 上 DeepSeek-V4-Pro 的 exact agreement 為 41.57，低於 Always downgrade 的 46.14（後者已計入全部 200 個違約案，源文自陳），故「無模型打敗 constant downgrade」是**此 default-enriched 樣本**的結論，不可外推為普遍無效。
- **參考尺度的性質**：PD 與 rating 是 model-based reference（NUS-CRI），源文明言「A difference from that scale alone does not establish that a credit judgment is wrong」；且 benchmark 特意剔除 DTD，特徵與 NUS-CRI 模型輸入僅部分重疊。參考 PD 自身在 700 cases 上對實現違約的 ROC-AUC 為 0.8775，Brier 0.2450 高於 constant 的 0.2041——來源自己也把它定位為 ranking diagnostic，不是 calibration 證據。
- **前瞻／泄漏**：Table 14 記錄的 knowledge cutoff 全部落在最後觀測年之後（例如 GPT-5.4 為 31 Aug 2025），源文坦承這「indicate possible exposure to later events」但無法確認個別發行人是否入訓；Tier II target cases 含 economy、industry 與 observation-date context，Tier III 的 prompt 提供 economy、industry 與 time information（Appendix K 的欄位是 Fiscal year: 2019），且**未做 date ablation**。時間邊界須分列：此處受測模型為 zero-shot，無適配後權重與 tokenizer 變更，但仍受預訓練截止日影響（表 14 的 Knowledge 與 Training 兩欄在多個模型上互相不同或缺漏）。另 Appendix K 自陳 archived prompt 的欄位標籤與 data dictionary 不一致（prompt 寫 GICS 與 Debt to total assets、relative size 用 past-year median、CPI 以百分比點呈現，而資料端是 BICS、total liabilities／total assets、同 economy 同月 median、CPI index point 變動）；該口徑差異對分數的影響，所讀文本未見量化（待核）。
- **統計不確定性**：bootstrap 10,000 draws 分層於每個 horizon／task 的類別內；95% 區間寬度 Tier I 為 0.0347 到 0.0441（ML）與 0.0375 到 0.0427（LLM），Tier II 為 0.0813–0.0876 與 0.0695–0.0859。源文明言此程序 condition on fitted models、選定 tasks 與類別數，不重抽整家公司、不重抽跨 horizon 配對、也不重抽環境。Tier II 另有輸出覆蓋問題（3,932 of 4,000 有效；DeepSeek-V4-Pro 375、Llama 4 Maverick 357），Llama 在 C2-09、C3-15、C4-15 的 AUC 因單類別被排除（其 C2–C4 各平均 19 個 task）。
- **人機協同的錨點很薄**：Tier III 由 LLM judge 評 narrative，外部錨僅有 90-case、三位分析師的演練（90.60、92.33、91.27，mean 91.40），與最高模型 55.57 **case set 不同**（源文明言「means do not give a paired estimate」）；judge 對 500 份報告的 pooled Spearman 0.744、MAE 2.76 points 是與在位分析師的對比，且該 500 份抽自非違約案件。

## §6 · 失效與隱含假設

### 6.1 論文自述的限制

| 類別 | 內容 | 出處 |
|---|---|---|
| Scope | 僅評 listed firms、僅使用供給的財務資訊；延伸至 private firms、以及從 filings／earnings calls／news 取證列為未來工作 | Limitations（Scope of credit assessment） |
| Model configurations | 僅覆蓋監督式 ML 與 zero-shot／six-shot LLM；每個 Tier I horizon 固定用六個範例（three defaults and three non-defaults），**未變動範例數量、選擇或順序**；domain-adapted 模型、retrieval、tool use 未評 | Limitations（Model configurations） |
| Evaluation coverage | threshold 相關結果反映各樣本違約率，natural-prevalence 可再擴展期間與市場；Tier III 用 model-based PD／rating 參考與 rubric-guided LLM judging；**未做 date ablation 以評估 C4 與 Tier III 的時間線索效應**；需更多專家評估與對實現違約的校準 | Limitations（Evaluation coverage） |
| 校準不可推論 | default-enriched 樣本「supports a ranking diagnostic but cannot establish calibration at market prevalence」 | §3.4、Appendix J.1 |
| 歸因不可分離 | Tier II 的模式描述的是指定的 task mixture（economy／industry／horizon 皆異），「do not establish which environmental factor causes a performance difference」 | §3.3 |
| Horizon 不可分離 | 每個 horizon 用獨立測試樣本與獨立擬合模型，「do not isolate the effect of horizon length」 | §3.3 |
| 預訓練暴露 | knowledge cutoff 都在最後觀測年之後；「cannot establish whether any particular issuer or outcome appeared in pretraining」；分數本身無法分離「使用供給指標」與「使用預訓練取得的歷史知識」 | Appendix D、Appendix F |
| 不確定性範圍 | bootstrap 條件於已擬合模型、選定 task 與類別數；不重抽整家公司、跨 horizon 配對或環境本身 | Appendix E.2 |
| 低資源定義 | C4 目標經濟體為定性判斷，「We applied no numerical cutoff」 | §2.2 |
| 小樣本 | 部分經濟體樣本小，個別排名對少數觀測敏感；natural-rate 每 horizon 僅 20 defaults，小差異應謹慎 | §3.3、Appendix H.2 |

未見於所讀文本者：repo／license 細節、複雜度分析、交易成本與容量分析、Tier III 的 ML 基線、judge 的**跨供應商**穩健性（Appendix J.2 明言兩位 judge 皆為 OpenAI，故未測跨供應商）。圖表／附件待核。

### 6.2 推斷的隱含假設（本頁推斷，非作者主張）

- **對抗式環境位移未覆蓋**：C1–C4 的位移是「換 economy／regime／industry／資料可得性」，未包含市場結構變化或標籤定義漂移；把「transfer 可行」等同「跨環境穩定」是外推。
- **Regime 依賴**：Tier I 的 stable 與 crisis 各有不同 F1 排序（源文 §H.5 指出 XGBoost 在兩段期間 ROC-AUC 都最高，而 stable 期 LLM 高 precision、低 recall）。這意味著單一 regime 的 recall 值不能當作長期營運門檻的估計；本頁推斷這是 **threshold 與 base rate 的聯合效應**，不是模型普遍失效。
- **抽樣導致的選擇偏差**：balanced matched-pair 設計（同 economy／industry／observation month）與 Tier III 的 default enrichment 都是有意的診斷設計，但任何以這些比例解讀 precision 或 migration 的做法都會失真。輔助數據缺失不等於 survivorship bias；此處的實際風險是**只收 listed firms 且需有完整特徵**（無完整特徵者不入 pool），這在本頁是待驗證的覆蓋缺口，不是已證實的生存者偏差。
- **時間重疊與取證窗**：Tier II train 標示至 2025-11 而 test 至 2023-12（Table 6），加上 Tier II target cases 帶 observation-date context、Tier III prompt 帶 time information（Appendix K 為 fiscal year），構成潛在的期間信息滲漏面；源文已承認未做 date ablation，本頁據此把「Tier II／III 分數含時間線索紅利」列為**尚待驗證的研究假說**。
- **Judge 敏感度只被部分量化**：narrative 佔 40 分且由單一 judge（GPT-6.1 Sol）評分。來源已給出部分穩健性證據——Table 28 顯示兩位 judge（Sol / GPT-4o）在**十個模型的均值排序**上相關 0.891，但在**逐份報告**上僅 0.540；Appendix J.2 的另一次敏感性分析中，GPT-4o 與 GPT-5.5 對同一批 1,000 份配對評分給出完全相同的生成器均值排序（ρ=1.000），逐報告 ρ=0.661、MAE 3.36，且子維度相關差異大（driver reasoning 0.730、industry adjustment 0.456、macroeconomic adjustment 0.267）。故敏感度**並非未被量化**：聚合層級排序穩、逐報告與宏觀維度層級不穩。真正的缺口在供應商多樣性（受測 judge 均屬 OpenAI），且相對於分析師的 MAE（Sol 2.76、GPT-4o 2.50）本身伴隨逐報告分歧，故以 narrative 分數做**個案層級**的模型判斷仍有未量化的風險。
- **成本與操作門檻缺席**：無誤判成本、無人工覆核容量、無審查佇列延遲，因此 precision 0.028 這類數字對實務 screening 的殺傷力只能定性判斷，無法換算成 breakeven 條件（源文未披露，本頁不推估）。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| FinBen (Xie et al., 2024) | 廣域金融評測內含 bankruptcy prediction；Table 15 記其 economic diversity 為 20 Economies、horizon 為 Single、regime 為 Static、無 distribution-shift 評測 | 未於所讀文本說明（TBD） | 對照基準，非同軸子集 |
| V4FinBench (Kostrzewa et al., 2026) | over one million company-year records across four economies 的多 horizon distress prediction，重度類別不平衡；label 用 composite financial-distress criterion，含對外部資料集的 transfer | 未於所讀文本說明（TBD） | 所讀文本僅述及上述 distress prediction 設定，未對本基準的報告生成或 PD／rating 對照作任何比較說明；此處不斷言 V4FinBench 無此類設計，僅記源文未提（待核） |
| CALM (Feng et al., 2024) | instruction-tuned LLM 做 credit scoring | 未於所讀文本說明（TBD） | 所讀文本僅稱其研究 instruction-tuned LLM 做 credit scoring，未對任務層數作比較說明；不能據此斷言 CALM 為單一任務，僅記源文未提（待核） |
| FCMBench (Yang et al., 2026) | 信用申請文件的 perception 與 reasoning（多模態文件） | 未於所讀文本說明（TBD） | 模態互補，非替代 |
| FinAR-Bench (Wu et al., 2025) | 財報分析中的資訊抽取、指標計算與推理 | 未於所讀文本說明（TBD） | 任務互補 |
| Drinkall et al. (2025) | 公司 rating 預測；結論為傳統方法優於 generative LLM | 未於所讀文本說明（TBD） | 與本基準 Tier III 呈同向 |

🎤 **Interview Tip**

- **正確答**：「Tier I 上四個樹模型基線的平均 ROC-AUC 點估計高於 zero-shot LLM（最接近的一對 Random Forest 0.813 對 Claude Sonnet 4.6 0.804 只差 0.009，源文把這類小差異視為描述性、不作強解讀），真正的診斷價值在**排序與門檻決策分離**：LLM 的 AUC 有 0.755–0.804，但在 τ=0.5 下十個有七個 recall 低於 0.25。且 ML 是監督式、LLM 是 zero-shot，這是不同 adaptation regime 的比較，不能讀成方法優劣；當目標域標籤可得時 ML 平均 ROC-AUC 由 0.767 升到 0.826。」
- **錯答**（典型三種）：
 ① 「LLM ROC-AUC 0.804 打敗 XGBoost」（方向錯，XGBoost 是 0.834；且混淆 supervised 與 zero-shot）；
 ② 「Tier II LLM 全面較強」（來源給的 paired interval 含零，C4 甚至全部 LLM 絕對表現低於自身 C1）；
 ③ 「Tier III migration 證明模型無效」（那是 default-enriched 樣本對 constant downgrade 的比較，200 個違約案全計入 downgrade；來源明言不可外推）。

### 7.1 可證偽預測（本頁推斷，尚待驗證）

1. **2027 年前**：若後續版本補做 C4／Tier III 的 date ablation，提供 observation-date context（Tier II）或 fiscal-year 等 time cue（Tier III）與 economy／industry 的版本在其他條件固定下，Tier III 的 letter grade exact agreement 會高於去識別時間線索的版本——方向性預測，幅度未披露。
2. **2027 年前**：若把 Tier III 的 ML baseline 補上（目前為「—」），且補上 target-domain 訓練標籤，ML 在 letter grade 與 PD 分項上會縮小與零樣本 LLM 的差距（依 Tier II 由 0.767 到 0.826 的類比，但 Tier III 未有對應披露，故為假說）。
3. **若 C4 更換目標經濟體名單**（目前為定性選取、無數值 cutoff）：以 1990–2016 年違約事件數分層（Indonesia 103、Malaysia 202、Mexico 32、South Africa 46、Thailand 119，對比 US 1,369）觀察到的 C4 優勢，應隨目標域事件密度單調衰減；若否，則現有 C4 的相對優勢主要來自任務混合而非資料稀缺。
4. **校準可證偽點**：在一個未 enriches 的代表性樣本上，參考 PD 的 Brier 應優於 constant 預測（現有 Table 27 在 200/700 的混合下反轉）。若在代表性比例下仍不優於常數，則基準對 PD 分項的「分歧＝失望」敘事站不住。

## §8 · For the Reader

- **因子／信用研究員**：把 Tier I 當成「threshold 校準報告」而非 leaderboard 讀。真正可搬走的是三個欄位：horizon-specific recall、natural-rate precision、以及 reference PD 的 Brier 比較隨 π 反轉的警訊。不要拿 balanced 的 F1 去設 screening 門檻。
- **組合配置／風險管理**：Tier III 的 PD–rating consistency 檢查（把預測 12 個月 PD 換成基點後對照 NUS-CRI 的 rating interval）是一個可直接內製的 sanity check；Appendix I 的 L3-039 是**作者選取的示例**（archived Claude Opus 4.6 回應：四項類別判斷全對，但 PD 與自身 rating interval 衝突），來源自陳該例「does not establish how frequently these errors occur」——故它只示範可檢查的失敗型態，不能推出此類錯誤的出現頻率，也不能據此概括為模型在其它案例或整體結論皆正確。
- **LLM-agent 開發者**：zero-shot 到 six-shot 的結果不是單調改善——來源記錄 GPT-5.4 由 0.797 到 0.838、Llama 4 Maverick 由 0.755 到 0.830，但 Claude Opus 4.6、Claude Sonnet 4.6、Gemini 3.1 Pro 反而下降。做 in-context 適配時，demo 的數量／選擇／順序被來源列為未變動的限制，別把它的 six-shot 數字當超參下界。
- **執行／風控工程**：文本不含 transaction cost 與容量，故不適合直接推交易信號；可用的是「輸出覆蓋率」概念（Tier II 3,932 of 4,000 有效、DeepSeek-V4-Pro 375、Llama 4 Maverick 357）——在任何 threshold 驅動流程裡，parse 失敗率應該與 precision 一起被報告。
- **研究學生**：這篇最值得抄的是實驗設計而非題目：把「變什麼、固定什麼」寫清楚（C1 換 economy 固定 industry、C3 換 industry 固定 economy、C2 換 period 固定 economy–industry），以及對閾值依賴做敏感性（τ ∈ {0.01, 0.10, 0.50} 與 {0.1, 0.3, 0.5, 0.7, 0.9}）而不是選一個 test-optimal 的閾值。

## References

- 原論文：Xiangyu Li, Shuping Li, Xuan Yao, Xiaoni Wang, Yuxuan Tan, Yi Zhou, Xiaoluan Liu, Kelvin J.L. Koa, Fengbin Zhu, Ke-Wei Huang. *DeepCreditBench: A Benchmark for Corporate Credit Risk Assessment.* arXiv:2612.39317v1 [q-fin.RM], 22 Dec 2026. https://arxiv.org/abs/2612.39317
- Lineage（源文引用之方法來源）：Credit Research Initiative (2023), NUS-CRI technical report（reference PD／PDiR 之來源）；Duan and Li (2021)（PD-implied ratings 映射）；Xie et al. (2024) FinBen；Feng et al. (2024) CALM；Drinkall et al. (2025)；Wu et al. (2025) FinAR-Bench；Yang et al. (2026) FCMBench；Kostrzewa et al. (2026) V4FinBench；Lee et al. (2026)；Geng et al. (2026)
- Baseline 實作：Cox (1958) Logistic；Breiman (2001) Random Forest；Chen and Guestrin (2016) XGBoost；Ke et al. (2017) LightGBM；Prokhorenkova et al. (2018) CatBoost；Akiba et al. (2019) Optuna
- 來源連結：https://arxiv.org/abs/2612.39317v1 （本頁僅據快取之可讀全文文本；圖片、圖 1–圖 4、各附錄表格之視覺排版與未提取附件待核）