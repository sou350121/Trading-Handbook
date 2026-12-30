<!-- markdownlint-disable MD033 MD041 -->
<p align="center"><img src="docs/readme-cover.svg" width="100%" alt="Trading-Handbook 量化交易手冊"></p>

<a name="這是什麼"></a>

# 成交後，優勢還剩多少？

這本手冊寫給做過回測或實盤的量化研究員與機器學習工程師。你可以對照不同論文採用的資料、基準與交易假設，找出值得重跑的實驗。

**[交易研究實驗室](benchmarks/lab.md) · [方法目錄](foundations/overview.md) · [策略取捨](crossing/overview.md) · [深度綜述](guides/overview.md) · [證據與勘誤](cheat-sheet/evidence-notes.md)**

## 先試一個會翻轉的結果

同一批 16 筆訂單，GRPO 改善了 11 筆。你會換掉原來的執行器嗎？[把成本加回去](benchmarks/execution.md)，會發現三筆惡化就抵銷了其他訂單的節省。這是按論文原表重建的模型成本。

**[第二輯 · 換個基準，結論還成立嗎？](benchmarks/evidence.md)**　從 2,166 日的[淨值帳本](benchmarks/trust.md)看懂「落後基準不到 0.16%，帳戶卻回撤 37.26%」。另有 [TimesFM 漲跌預測](benchmarks/baserate.md)與[日本國債新聞的年份線索](benchmarks/dating.md)。三篇共 12 組對照。

**[第一輯 · 四篇論文的 18 組對照](benchmarks/lab.md)**　試著改變 [QBX 的搜尋配對](benchmarks/qbx.md)、[訂單流的成交延遲](benchmarks/latency.md)或[風控的覆蓋目標](benchmarks/risk.md)。兩輯都有離線互動圖和重算命令，原表與合成案例分開標記。

<a name="先看這幾篇30-分鐘建立框架"></a>
<a name="從研究問題走到最小驗證"></a>

## 換個指標，為何排名反轉？

打開 [FactorBench](foundations/evaluation-benchmarks/factorbench.md) 的 §5。看風格殘差 IC，Alpha101 領先 R&D-Agent。改看扣費後的多空夏普比率，兩者的排名就反過來了。

1. **查訊號。** 扣除市場貝塔、波動率、動量、短期反轉與流動性後，因子和未來報酬還有多少相關性？風格殘差 IC 回答這個問題。
2. **查組合。** 對照兩組因子的配置方式、換手率與借券成本。光看排名，還無法判斷是哪一項拉開了差距。
3. **試著推翻結果。** 讀 §6 的固定成分股與線性成本假設。先固定樣本外期間和基準，再逐步提高交易成本，觀察排名是否改變。

**[動手算一次 → 交易成本與換手率實驗](benchmarks/overview.md)**　同樣寫 10 bp，換一百萬元的股票，會扣一千元還是兩千元？先看作者程式怎麼扣，再用四天合成帳本改費率。你也可以換成自己的成交紀錄，離線比較淨收益和 Sharpe。

用 Codex 查資料時，可安裝 [Trading Expert](https://github.com/sou350121/Trading-expert-skill)，再問 `$trading-expert FactorBench 的風格殘差 IC 衡量什麼？請列出來源與限制。`

<a name="三個理由選它"></a>

## 換一個研究問題

- **反覆挖因子，怎麼區分訊號和運氣？** 先用 [QBX 編譯器](foundations/factor-mining/qbx.md)查語法、型別和前視問題，再看 [QBX 實證評測](foundations/evaluation-benchmarks/qbx.md)如何比對相同預算下的搜尋結果。對照[研究流程指南](guides/autoresearch-loop.md)，檢查搜尋過程能否接觸最終測試集。
- **預測方向對了，來得及成交嗎？** [訂單流模型微調](foundations/market-microstructure/fine-tuning-an-order-flow-foundation-model-for-sub-second-forecasting.md) 把預測幅度、推論延遲與單邊交易成本放在一起看。
- **逐筆平均分數變好，整批訂單的成本也會下降嗎？** [GRPO 與 Almgren–Chriss](foundations/reinforcement-learning/grpo-almgren-chriss.md) 用合成訂單拆解獎勵正規化如何改變大小單的權重。
- **模型提出調倉，風控何時介入？** [Gated-CSRC](foundations/portfolio-optimization/gated-conformal-semantic-risk-control-gated-csrc.md) 示範如何在下單前審查風險預算。讀時留意公告時點、校準條件與未計入的市場衝擊。

<a name="五軸本體論手冊的靈魂"></a>
<a name="-深度綜述吃透一整族"></a>
<a name="-10-方法族地圖482-篇方法文件2026-11-30-快照"></a>

## 十個方法族與六篇綜述

從左欄找論文，從右欄看一整族方法的演進與失效條件。跨族比較時，用[五軸速查](cheat-sheet/ontology.md)對齊**資料模態、時間尺度、學習範式、Alpha 生成機制、人機協作度**。

| 方法目錄 | 研究焦點與延伸閱讀 |
| --- | --- |
| [因子挖掘](foundations/factor-mining/overview.md) | [從因子發現、篩選到組合](guides/factor-mining.md) |
| [時序預測](foundations/time-series-forecasting/overview.md) | [通用時序模型能否遷移到金融資料](guides/time-series-forecasting.md) |
| [大模型與智能體](foundations/llm-agentic/overview.md) | [文本訊號、前瞻偏差與決策權限](guides/llm-agentic.md) |
| [組合優化](foundations/portfolio-optimization/overview.md) | [預測誤差如何傳到持倉權重](guides/portfolio-optimization.md) |
| [強化學習](foundations/reinforcement-learning/overview.md) | [執行、對沖與組合決策](guides/reinforcement-learning.md) |
| [市場微結構](foundations/market-microstructure/overview.md) | [訂單簿、流動性與執行延遲](guides/market-microstructure.md) |
| [評測基準](foundations/evaluation-benchmarks/overview.md) | 樣本外穩定性、資料洩漏與過擬合 |
| [圖網路](foundations/graph-networks/overview.md) | 資產關係與動態網路 |
| [因果與結構模型](foundations/causal-structural/overview.md) | 定價機制與市場狀態切換 |
| [資料生成與增強](foundations/data-generation-augmentation/overview.md) | 合成資料、模擬與壓力測試 |

查方法的來歷，可沿[研究時間軸](cheat-sheet/timeline.md)回看演進，再到[經典論文索引](cheat-sheet/seminal-canon.md)追溯原文。

<a name="-七個策略問題張力圖--靈感從這裡來"></a>

## 七個策略取捨

**這筆超額報酬由誰支付？對方為何願意持續交易？** 先寫下假設，再選一組對照，找出能推翻假設的市場條件。

- [監督預測與強化學習](crossing/supervised-vs-rl/overview.md) · 交易成本在哪一步進入決策？
- [顯式因子與端到端模型](crossing/explicit-factors-vs-e2e/overview.md) · 訊號衰退時，能追到原因嗎？
- [語言模型與時序模型](crossing/llm-reasoning-vs-ts-baselines/overview.md) · 新聞敘事能在量價基準之外增加資訊嗎？
- [關係圖與訂單流](crossing/static-graph-vs-dynamic-flow/overview.md) · 哪些資訊用來定權重，哪些用來選時點？
- [先預測再優化與聯合訓練](crossing/predict-then-optimize-vs-end-to-end/overview.md) · 把組合目標傳回模型，還能分開檢驗各環節嗎？
- [人機協作與自主智能體](crossing/human-in-loop-vs-autonomous-agent/overview.md) · 誰能否決下單，事後如何追查？
- [自動搜尋與預註冊驗證](crossing/autoresearch-vs-preregistration/overview.md) · 試了多少組設定，何時鎖定評測標準？

<a name="和這些方式相比"></a>
<a name="狀態誠實"></a>

## 讀到績效數字時

> **先核對來源與版本，再看結果。** [FinAgent](foundations/llm-agentic/finagent.md) 的[人工勘誤](cheat-sheet/evidence-notes.md)示範了怎麼查表頭。原論文表 4 的 TSLA 欄列出年化報酬率，直接把它當成測試期累計報酬，會改變解讀。

方法頁會標示資料來自導讀、論文全文或程式碼。核對原文只能確認作者報告了什麼。要比較績效，仍需對齊資產池、資訊可用時點、樣本外期間、成本與資金容量，並獨立重跑。手冊供研究參考，不構成投資建議。

<a name="-三路雷達多源前瞻情報"></a>
<a name="-工程經驗論文不會告訴你的事"></a>

## 追蹤新文與工程問題

**文獻雷達**　[金融期刊](radar/journals/overview.md) · [arXiv 量化論文](radar/arxiv/overview.md) · [從業者與機構研究](radar/practitioner/overview.md)

**[GitHub 工程筆記](deployment/github_engineering_notes.md)**　從 Qlib、FinRL、vectorbt 等開源專案的原始 issue，查找資料處理、回測失真與成交模擬問題。

<a name="更新與維護"></a>
<a name="本地搜尋主機端"></a>
<a name="致謝--license"></a>

<details>
<summary><b>收錄範圍、更新與授權</b></summary>

- **收錄口徑**　[2026-12-12 快照](https://github.com/sou350121/Trading-Handbook/tree/0dcf944470cf31d6d9e3964625643ed7df1c1058/foundations)有 496 份方法文件。只計 `foundations/*/*.md`，排除 `overview.md`。目錄可能收錄尚未成頁或共用一頁的來源，不能直接加總。
- **來源與版本**　選題起於 QuantML 公眾號的策展，另參照 arXiv 與期刊開放全文。請以各頁標示的閱讀範圍與人工更正為準。`v0.5` 是頁面版本，`TBD` 表示細節待核。
- **更新與搜尋**　在 GitHub 閱讀每日收錄和每週研究雷達，引用時請核對資料涵蓋的日期與缺口。離線搜尋只索引已提交的 Markdown，操作見[維護說明](MAINTAINER.md)。
- **授權**　手冊解構採 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原論文與 QuantML 文章的版權歸原權利人所有，原文正文不入庫。詳見 [LICENSE](LICENSE)。

</details>

<a name="姊妹手冊照見四冊"></a>

**[照見系列](https://sou350121.github.io/pulsar-web/)**　[感知 · Spatial Intelligence](https://github.com/sou350121/Spatial-Intelligence-Handbook) ｜ [生成 · Physics](https://github.com/sou350121/Physics-Controllable-Generation-Handbook) ｜ [行動 · VLA](https://github.com/sou350121/VLA-Handbook) ｜ **決策 · Trading**
