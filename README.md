<!-- markdownlint-disable MD033 MD041 -->
<p align="center"><img src="docs/banner.svg" width="100%" alt="Trading-Handbook 量化交易手冊"></p>

<div align="center">

**照見（Pulsar）系列 · Decision / Trading 端**

給做過實盤的人的一張「量化 ML 方法活地圖」——不科普概念，只回答<br>
**這個方法跟另一個差在哪 · 哪些 claim 在真實市場會崩 · 誰在持續付錢**

[![CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
![每日排程更新](https://img.shields.io/badge/內容-每日排程更新-2ea043)
![方法地圖](https://img.shields.io/badge/10_方法族-6_深度綜述-1f6feb)
![一手解構](https://img.shields.io/badge/新-arXiv_一手全文解構-D4910A)
[![照見 Pulsar](https://img.shields.io/badge/照見_Pulsar-自動驅動-8B5CF6)](https://github.com/sou350121/Pulsar-KenVersion)

`2026-11-30 快照：482 篇方法文件` · `10 方法族` · `6 篇方法族綜述＋1 篇研究流程指南` · `7 張策略張力圖` · `每日排程更新`

</div>

> [!NOTE]
> **閱讀入口與數量**：GitHub 為主要閱讀入口。2026-11-30 快照的 482 篇，指 `foundations/*/*.md` 中排除 `overview.md` 的方法文件；本次修補前的結構稽核掃描 569 份文件另含綜述、雷達及維護說明，不能混作方法數。歷史的 2026-10-20 快照為 378 篇。
>
> **證據邊界**：文件存在、結構通過或回測數字相同，都不代表論斷已核實。先看頁內來源、版本與人工更正，再對照[已核驗勘誤與閱讀限制](cheat-sheet/evidence-notes.md)。更新排程、管線與故障排查見[維護說明](MAINTAINER.md)。

---

## 這是什麼

不是教科書、不是論文摘要，是一張**可導航的方法地圖**。每一頁把一個量化 ML 方法拆成「架構 → 數學 → 數據 → 評測 → **失效模式** → 怎麼跟別的線組合」，再投到**五軸本體論**上跟其他方法做 Pareto 對比。多數頁已回鏈原始論文（arXiv/DOI＋被引數，Crossref 核）。

> [!TIP]
> **想在裡面找靈感？五條路——**
> 1. 想吃透**一整族** → **🧭 深度綜述**：把幾十頁串成演進主線＋核心張力＋失效合集
> 2. 要**策略角度** → **⚔️ 七個策略問題**：每個都是一場「誰持續付錢」的博弈
> 3. 查**某類方法** → **📂 10 區地圖**，每區 `⚡` = 最值得先讀
> 4. 追**前沿** → **📡 三路雷達**：12 本頂刊 ＋ arXiv ＋ 從業者/NBER/Fed/BIS（`⚡` 命中自動一手全文解構）
> 5. 要**工程實戰** → **🔧 GitHub 工程筆記**：11 個 quant 開源庫的坑→解法，論文不會告訴你的事

## 三個理由選它

1. **不只是摘要**：每頁把「架構怎麼改、Napkin 公式、§5 評測的 Δ 哪部分是真 capability 哪部分是過擬合」都寫出來——看懂和能用之間的坑，標出來。
2. **只關心能落地的**：每頁 §6 拆「隱含假設 + 什麼時候崩」——regime 依賴、換手成本未計、前瞻偏差、容量天花板、因子擁擠。哪些 claim 在真實市場會碎，直接點破。
3. **活的知識庫**：每日自動抓 QuantML 語料，每週掃 arXiv q-fin，將 ⚡ 候選排入全文解構；來源抓取失敗與待處理積壓會保留狀態。

## 和這些方式相比

跟上量化 ML 方法，大多數人用這幾種方式——先說各自真正好在哪：

**讀 arXiv 原文**：最權威的一手來源，但每週幾十篇讀不完，也看不出方法之間的關係。
**量化公眾號**（QuantML 等）：可讀的中文導讀，碎片時間友好——本手冊的選題與發現正是源於它的策展。
**券商金工研報**：深度且貼近實盤，但更新慢、覆蓋偏因子、難獲取。
**知識星球 / 社群**：一手實操經驗與真實參數，但零散、搜索困難、質量參差。

**選 Trading-Handbook**：需要**系統化的方法對比 + 失效模式 + 五軸導航**，而且每天自動增長、永久可 grep。

| 維度 | 讀 arXiv 原文 | 量化公眾號 | 券商研報 | 知識星球 | **Trading-Handbook** |
|---|---|---|---|---|---|
| **最擅長** | 最權威一手 | 可讀中文導讀 | 貼近實盤 | 真實參數/踩坑 | 系統化方法地圖 + 每日自動 |
| **失效模式點破** | ⚠️ 自己讀出 | ❌ 只講亮點 | ⚠️ 偏正面 | ⚠️ 零散 | ✅ 每頁 §6 隱含假設 + 何時崩 |
| **方法間系統對比** | ❌ 一篇篇看 | ❌ | ⚠️ 偏因子 | ❌ | ✅ 五軸 + 7 張力圖 + 6 方法族綜述 |
| **一手 vs 二手** | ✅ 一手 | ❌ 二手摘要 | ⚠️ 混合 | ⚠️ 混雜 | ✅ 導讀 ＋ arXiv 一手全文解構 |
| **更新頻率** | 實時但海量 | 不定期 | 月 / 季 | 實時但難搜 | 每日自動＋週度三路雷達＋工程層 |
| **歷史可查 / grep** | ✅ arXiv | ❌ 90 天限流 | ❌ 難獲取 | ❌ 帖子易沉 | ✅ Git 永久 + 全文 grep |
| **數字可信** | ✅ 原文 | ⚠️ 轉述易錯 | ✅ | ⚠️ 參差 | 機械數字檢查＋來源邊界標示，仍需語義複核 |

## 先看這幾篇（30 分鐘建立框架）

按依賴順序——每一篇回答上一篇讀完後自然產生的問題。

**① [五軸速查](cheat-sheet/ontology.md)** `5 min`
先建座標系：任意兩個方法都投到這五軸上比。讀完你有了看整本書的透鏡。

**② [張力圖：預測驅動 vs 策略驅動](crossing/supervised-vs-rl/overview.md)** `10 min`
①給你座標，這篇教你用座標：Alpha 該長在**信號**裡（監督預測）還是**策略**裡（RL）？讀完你會用「誰持續付錢」的角度拆方法。

**③ 選一篇[深度綜述](guides/overview.md)** `15 min`
挑你當前最近的一族（因子挖掘 / 時序基座 / LLM-agentic / 執行RL…），一篇看懂整族的演進主線 + 核心張力 + 失效合集。

**④ 順著綜述的 reading path 進任意單頁**
看一頁解構怎麼把方法拆成「架構 → 數學 → 數據 → 評測 → **失效模式** → 怎麼組合」。準備動手時再深入。

## 從研究問題走到最小驗證

1. **研究問題**：先用[五軸速查](cheat-sheet/ontology.md)限定資料、頻率與決策接口，再選一張[Crossing 張力圖](crossing/overview.md)。
2. **方法比較**：沿張力圖的代表方法進[方法族目錄](foundations/overview.md)與單頁，對照 §5 評測條件、§6 失效假設及 §7 對手差異。
3. **原文證據**：核對單頁的原文連結、版本與閱讀範圍，再查[勘誤與證據限制](cheat-sheet/evidence-notes.md)。只找到導讀或元資料時，保留未核實狀態。
4. **最小驗證**：依[研究流程指南](guides/autoresearch-loop.md)先固定問題、基線、成本與樣本外判準，記下已試配置，再做一個能否定假說的小實驗。手冊中的績效不能代替這一步。

---

## ⚔️ 七個策略問題（張力圖 · 靈感從這裡來）

每張張力圖不是「介紹兩類方法」，而是逼你回答一個真實的設計選擇——並點出**誰因為結構性理由持續付錢**。

| 張力 | 它逼你回答的問題 |
|---|---|
| [預測驅動 vs 策略驅動](crossing/supervised-vs-rl/overview.md) | Alpha 該長在**信號**裡（監督預測）還是**策略**裡（RL）？交易成本內化在哪？ |
| [可解釋因子 vs 端到端黑盒](crossing/explicit-factors-vs-e2e/overview.md) | 因子要**看得懂、能歸因**，還是**榨乾非線性**？擁擠與沉默退化怎麼防？ |
| [大模型邏輯 vs 專用時序基座](crossing/llm-reasoning-vs-ts-baselines/overview.md) | 讀**敘事**還是算**數值**？LLM 的幻覺與延遲關在哪一層？ |
| [靜態關聯 vs 動態微觀流](crossing/static-graph-vs-dynamic-flow/overview.md) | 用**慢的關係圖**還是**快的訂單流**？圖定權重、流定時機的接縫在哪？ |
| [兩步法 vs 聯合優化](crossing/predict-then-optimize-vs-end-to-end/overview.md) | 先預測再優化（模組可單測）還是端到端（全局最優但梯度塌縮）？ |
| [人機協同 vs 全自動智能體](crossing/human-in-loop-vs-autonomous-agent/overview.md) | co-pilot 可問責 vs 全自治更快——護欄放哪、誰扛責？ |
| [自動化搜索 vs 預註冊驗證](crossing/autoresearch-vs-preregistration/overview.md) | 搜索嘗試怎麼記帳，驗證資料與判準如何隔離？ |

> 全部入口與代表方法見 [Crossing 總覽](crossing/overview.md)。

## 🧭 深度綜述（吃透一整族）

單頁教你拆一個方法；**綜述教你看懂一整族在賭什麼**——演進主線、核心張力、什麼在持續有效 vs 什麼被擁擠掉、失效模式合集，最後給一條有序讀法。每篇基於該族既有解構寫成（下表為撰寫時底盤頁數），論斷可追溯到頁面、數字逐字引原頁。

| 綜述 | 底盤 | 一句話 |
|---|--:|---|
| [時序基礎模型全景](guides/time-series-forecasting.md) | 88 頁 | 通用時序模型移植到金融，什麼移得動、什麼移不動 |
| [因子挖掘全景](guides/factor-mining.md) | 62 頁 | 護城河不是更高 IC 的單因子，而是抗衰減的因子生產線 |
| [LLM-Agentic 交易全景](guides/llm-agentic.md) | 49 頁 | 哪幾層 alpha 是真的，哪幾層是包裝洩漏的 demo |
| [執行與組合 RL 全景](guides/reinforcement-learning.md) | 42 頁 | RL 的真戰場是執行/對沖，不是端到端選股 |
| [組合優化全景](guides/portfolio-optimization.md) | 36 頁 | 護城河是把預測誤差關進籠子的工序，不是更準的預測 |
| [市場微結構全景](guides/market-microstructure.md) | 28 頁 | 毫秒到日內：扣掉延遲與成本，這條 alpha 你來得及吃嗎 |

> 以上六篇是方法族綜述；第七篇[自動化研究迴圈建造指南](guides/autoresearch-loop.md)討論研究流程，涵蓋試驗記帳與驗證隔離。索引與讀法見[指南總覽](guides/overview.md)。底盤頁數保留各篇撰寫時的範圍，不代表已納入其後所有新頁；論斷仍須回原文核對。

## 五軸本體論（手冊的靈魂）

任意兩個方法都能投到這五軸上做對比——這是全書的座標系：

| 軸 | 兩端 |
|---|---|
| **數據模態** | 量價/表格 ↔ 另類/文本/圖/微觀盤口 |
| **時間尺度** | 高頻/日內 ↔ 日頻/波段 ↔ 宏觀/長週期 |
| **學習範式** | 監督回歸 ↔ 強化學習 ↔ 生成式/大模型 ↔ 因果/結構 |
| **Alpha 機制** | 顯式因子 ↔ 端到端表徵 ↔ 組合/執行優化 ↔ 多智能體博弈 |
| **人機協作** | 全自動黑盒 ↔ 人機協同/可解釋 ↔ Agent/自主演進 |

詳見 [五軸速查](cheat-sheet/ontology.md) · 時間維度看 [兩年演進 timeline](cheat-sheet/timeline.md) · 溯源看 [祖先論文正典](cheat-sheet/seminal-canon.md)（本冊引文圖裡的開山之作：ARCH / EMH / LSTM / Fama-French / LOBSTER…，Crossref 機械統計）。

## 📂 10 方法族地圖（482 篇方法文件；2026-11-30 快照）

| 方法族 Zone | 頁數 | 焦點 |
|---|--:|---|
| [時序預測](foundations/time-series-forecasting/overview.md) `time-series-forecasting` | 99 | 預測基座/基礎模型 |
| [因子挖掘](foundations/factor-mining/overview.md) `factor-mining` | 71 | Alpha 因子/擁擠度 |
| [LLM 智能體](foundations/llm-agentic/overview.md) `llm-agentic` | 63 | 大模型/多智能體交易 |
| [強化學習](foundations/reinforcement-learning/overview.md) `reinforcement-learning` | 52 | 執行/做市/組合 RL |
| [組合優化](foundations/portfolio-optimization/overview.md) `portfolio-optimization` | 59 | 配置/端到端優化 |
| [市場微結構](foundations/market-microstructure/overview.md) `market-microstructure` | 51 | 訂單流/LOB/日內 |
| [圖網絡](foundations/graph-networks/overview.md) `graph-networks` | 28 | 關係圖/動態圖 |
| [評測基準](foundations/evaluation-benchmarks/overview.md) `evaluation-benchmarks` | 40 | 基準/打假/穩健性 |
| [因果結構](foundations/causal-structural/overview.md) `causal-structural` | 10 | 機制/regime/定價 |
| [數據生成](foundations/data-generation-augmentation/overview.md) `data-generation-augmentation` | 9 | 合成/增強/模擬 |

> 各族按現有方法檔案計數；overview 的 registry 列也可能包含未成頁條目或同頁的不同來源，不能直接相加作方法文件數。zone 按**方法族**切；跨族比較由五軸 + tags 承載，在上面的張力圖撈出。

## 📡 三路雷達（多源前瞻情報）

除 QuantML 策展外，每週自動掃三層來源、依十區分類，只出「標題＋鏈接＋一句話機制解讀」；`⚡` 命中會被**抓全文一手解構成新頁**（arXiv 走 ar5iv/PDF、頂刊走 Unpaywall 開放取用副本）：

- [頂刊雷達](radar/journals/overview.md) — **JF / JFE / RFS / JFQA / Management Science / Quantitative Finance 等 12 本金融頂刊**（Crossref 註冊流輪詢，補上 arXiv 之外真正的金融文獻主戰場）
- [arXiv q-fin 雷達](radar/arxiv/overview.md) — q-fin.* ＋ cs.LG/stat.ML 量化新論文
- [實踐者雷達](radar/practitioner/overview.md) — Quantocracy / Alpha Architect / Quantpedia / CXO 等從業者博客 ＋ **NBER / Fed / BIS 機構工作論文**

## 🔧 工程經驗（論文不會告訴你的事）

[GitHub 工程經驗筆記](deployment/github_engineering_notes.md) — **11 個核心 quant 開源庫**（qlib / FinRL / vectorbt / nautilus_trader / LEAN / backtesting.py / pysystemtrade / freqtrade / hummingbot / ML4T / OpenBB）的高互動 issues，蒸餾成「坑 → 解法」，逐條帶原 issue 連結可追溯，每週增量。方法為什麼崩看 [綜述](guides/overview.md)；**工程**為什麼崩看這裡。

## 更新與維護

內容由[照見 Pulsar](https://github.com/sou350121/Pulsar-KenVersion)驅動，每日同步語料、每週更新雷達與工程筆記。候選未通過來源與內容檢查時不應視為完成解構；排程不等於每次來源均成功。維護入口見[MAINTAINER](MAINTAINER.md)。

## 狀態（誠實）

**v0.5 · 每日排程更新。** 2026-11-30 快照為 482 篇方法文件（歷史 2026-10-20 快照為 378 篇）。結構稽核與來源／內容品質需分開查看；結構通過不代表所有來源正常或全文論斷均核實。內容是對公開論文的**二階分析**（多數已回鏈原文、約 1/4 帶被引數），另有由 arXiv／頂刊 OA 全文**一手解構**——是一張**強地圖**，不是逐頁核過原文的權威參考；未驗證細節標 `TBD`（設計特性，不假裝確定）。頂刊雷達／工程筆記層 2026-W30 剛上線（首週數據，長期價值看累積）。

<details>
<summary><b>怎麼建的 · 版權</b></summary>

來源涵蓋 QuantML 導讀與可讀的 arXiv／頂刊開放全文；每頁應標示實際閱讀範圍。建置與發布檢查見[維護說明](MAINTAINER.md)。

- 抓來的原文正文（版權屬原作者 / QuantML）**不入庫**（`data/raw`、`data/distill` 已 gitignore）；庫內只有解構頁與公開元數據。
</details>

## 姊妹手冊（照見四冊）

| 冊 | 視角 |
|---|---|
| [VLA-Handbook](https://github.com/sou350121/VLA-Handbook) | Action 端 |
| [Spatial-Intelligence-Handbook](https://github.com/sou350121/Spatial-Intelligence-Handbook) | Perception 端 |
| [Physics-Controllable-Generation-Handbook](https://github.com/sou350121/Physics-Controllable-Generation-Handbook) | Generation 端 |
| **Trading-Handbook**（本冊） | **Decision / Trading 端** |

## 致謝 & License

選題與發現源：[QuantML 公眾號](https://mp.weixin.qq.com/) 的策展。解構為對公開論文的二手分析（另含 arXiv 一手全文解構），CC-BY-4.0；版權歸原論文與 QuantML 所有。由 [照見 Pulsar](https://github.com/sou350121/Pulsar-KenVersion) 系統自動驅動。

## 本地搜尋（主機端）

本地離線搜尋只收已提交 Markdown。使用方式、索引檢查與故障排查見[維護說明](MAINTAINER.md)。
