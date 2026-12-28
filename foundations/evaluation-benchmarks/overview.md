# 评测基准与失效分析

> **收錄**：回测防穿越、样本外稳定性、过拟合检测、鲁棒性量化、公开基准(TFB/QuantBench)与模型衰减归因
> **五軸**：数据模态 · 时间尺度 · 学习范式 · Alpha生成机制 · 人机协作度
> **本 zone 現有**：54 篇（48 篇成解構頁）

## 解構清單

| 方法 | 評級 | 來源 | TL;DR |
|---|---|---|---|
| [Do Time-Series Foundation Mode](do-time-series-foundation-models-forecast-index-futures-returns-a-preregistered-evaluation-of-models-metrics-and-input-representations.md) | ⚡ | [arXiv](https://arxiv.org/abs/2611.12141) | 预注册盲测六类时序基础模型对NQ/ES期货5-120分钟收益的零样本预测，160格无一胜过不变化 |
| [FinCosmos](fincosmos.md) | ⚡ | [arXiv](https://arxiv.org/abs/2611.07464) | 提出FinCosmos开放世界金融智能体评测，隐藏意图+Web取数+时点回测，150会话无一通过 |
| [One Fabrication Is Enough: A F](one-fabrication-is-enough-a-fake-news-article-changes-the-forecasts-of-llm-forecasting-systems.md) | ⚡ | [arXiv](https://arxiv.org/abs/2611.15102) | 单篇伪造新闻即可让检索增强式LLM预测系统在74%–82%的反向预测上翻转，检索是攻击入口。 |
| [Autonomous Quant Researcher](autonomous-quant-researcher.md) | ⚡ | [arXiv](https://arxiv.org/abs/2611.06607) | 受限LLM自主量化研究闭环：假设只用JSON声明、一次性holdout加绝对门禁验收，公开全部c |
| [Calibration Mirage（校准幻象）](calibration-mirage.md) | ⚡ | Calibration Mirage（校准幻象） | 用15万篇财经新闻检验四款大模型：概率校准极好却几乎无判别力，排序Alpha集中在隔夜，延迟一期 |
| [Reasoning-budget value framework](reasoning-budget-value-framework.md) | ⚡ | ICAIF 2026 Workshop (Best Paper) | 用合成订单簿证明AI交易智能体多推理提高准确率但延迟侵蚀执行价值，提出联合评估框架。 |
| [The Information Content of News Embeddings（内容/时间正交分解 + 截止日切片）](the-information-content-of-news-embeddings.md) | ⚡ | The Information Content of News Embeddings（内容/时间正交分解 + 截止日切片） | 把LLM新闻嵌入的收益预测力正交拆成事件类别、公司身份、当期偏离与历史水平，并做预训练截止日切片 |
| [为什么大模型量化论文难复现](art-444.md) | ⚡ | — | 预注册审计91篇大模型交易论文，75篇含交易测试中仅7%同时扣成本、控泄漏并报告试验次数 |
| [FactorBench](factorbench.md) | ⚡ | FactorBench | FactorBench 在五大市场统一评测九种自动因子挖掘方法共约五千个因子，检验风格剥离与交易 |
| [AI 对冲基金的Alpha为何消失？](ai-alpha.md) | ⚡ | — | 基于SEC披露与HFR数据，实证发现AI对冲基金早期月超额约50bp，2018年后消失并持续衰减 |
| [Bayes-Stein Shrinkage](bayes-stein-shrinkage.md) | ⚡ | Bayes-Stein Shrinkage | 基于流动性过滤与贝叶斯收缩，验证2006年后经典学术Alpha在大盘股中收益趋零，揭示回测与实盘 |
| [非对称可解释性原则](art-408.md) | ⚡ | 非对称可解释性原则 | 提出非对称可解释性原则，将透明度要求从特征层后移至决策与监控层，构建六层架构防过拟合与可审计。 |
| [KTD-FIN](ktd-fin.md) | ⚡ | KTD-FIN | 提出KTD-FIN基准，通过数据掩码与Barra归因剥离记忆与风格，证明主流LLM交易收益实为风 |
| [FinStressTS](finstressts.md) | ⚡ | FinStressTS | 构建参数可控的金融时序合成基准FinStressTS，系统诊断深度模型在低信噪比与机制切换下的失 |
| [深度优于广度：线性模型样本外衰减](art-337.md) | ⚡ | — | 推导线性模型样本外夏普衰减解析公式，量化过拟合惩罚，证明强信号优于弱信号堆砌。 |
| [盈亏平衡夏普比率](art-279.md) | ⚡ | JFE | 揭示多因子模型高样本内夏普比率的陷阱，量化估计风险导致的样本外衰减，并提出考虑估计风险的盈亏平衡 |
| [大语言模型在时间序列预测中真的有效吗？](art-33.md) | ⚡ | — | 通过系统消融证明LLM在时序预测中无性能优势且计算昂贵，简单注意力模型即可替代，呼吁转向LLM+ |
| [Base-Rate-Honest Benchmark](base-rate-honest-benchmark.md) | 🔧 | [arXiv](https://arxiv.org/abs/2607.12248) | 本文指出股票方向预测中原始准确率易受牛市基线率误导，提出基于滚动验证与诚实基线的可复现评测协议， |
| [A Methodologically Rigorous Be](a-methodologically-rigorous-benchmark-of-linear-regression-rnn-and-lstm-for-s-p-500-forecasting-identifying-sources-of-performance-inflation-in-financial-deeplearning.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.27978) | 在统一预处理与时间序评估下,对比线性回归、RNN、LSTM 预测标普500次日收盘,并审计文献中 |
| [TabFM (Google Research)](tabfm-google-research.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.13550) | 把表格基础模型TabFM引入会计盈余方向预测，免训练免调参的上下文学习，AUC超过微调Llama |
| [d^E](d-e.md) | 🔧 | [arXiv](https://arxiv.org/abs/2612.38230) | 提出修正的预测涵盖检验，解决自回归基准下高维预测样本外检验的偏误，在S&P 500已实现方差中区 |
| [Rare replay / SMSCP](rare-replay-smscp.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.04223) | 固定记忆预算下比较共形校准的残差保留策略，发现FIFO聚合覆盖近名义但压力态严重欠覆盖，提出状态 |
| [Retrospective Analysis of Team](retrospective-analysis-of-team-following-trading-profitability-in-pumpfun-meme-coins-using-funding-networks.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.11436) | 用有向资金网络聚类出 Pump.fun 发币“团队”，在有限资金账户中复算事后跟随交易收益，并逐 |
| [DeepCreditBench / TriCredit](deepcreditbench-tricredit.md) | 🔧 | [arXiv](https://arxiv.org/abs/2612.39317) | 提出DeepCreditBench企业信用风险基准，用TriCredit三层框架评测违约预测、跨 |
| [NoLBERT](nolbert.md) | 🔧 | [arXiv](https://arxiv.org/abs/2610.22745) | 构建时点NoLBERT新闻主题，严格样本外比较文本因子；最佳验证实验亏钱，组合未胜价格基准。 |
| [QBX](qbx.md) | 🔧 | [arXiv](https://arxiv.org/abs/2612.10760) | 用类型化研究 API QBX 把 LLM 挖因子的每一步都记为可验证记录，提出过程、完整性和结果 |
| [Measure, Then Decide](measure-then-decide.md) | 🔧 | [arXiv](https://arxiv.org/abs/2612.40490) | 让9–12B小VLM只读图测量价格位，再由代码套用固定交易规则，日内图表决策macro-F1达. |
| [RCRT (Resolution-Calibrated Recall Test)](rcrt-resolution-calibrated-recall-test.md) | 🔧 | [arXiv](https://arxiv.org/abs/2612.27852) | 提出RCRT方法，用残差回归斜率测量LLM回溯历史国债收益率时的“时间分辨率”，揭示相同数值误差 |
| [Prospective multi-channel wallet-group discovery](prospective-multi-channel-wallet-group-discovery.md) | 🔧 | [arXiv](https://arxiv.org/abs/2610.39458) | 用88小时pump.fun全量链上数据，前瞻性识别2.3万个钱包协同群组，验证其对价格路径与跟单 |
| [Hybrid Quantum TCN](hybrid-quantum-tcn.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.10801) | 用六条件消融与等价检验审计混合量子TCN，发现量子层对日频选股无增益。 |
| [Point-in-Time Encoders](point-in-time-encoders.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.14325) | 构建财报电话会的时点编码器，按年截断训练并对比学习，消除回测中检索端前视偏差。 |
| [Undated but Datable: Masked Bo](undated-but-datable-masked-bond-market-news-and-the-limits-of-llm-backtests.md) | 🔧 | [arXiv](https://arxiv.org/abs/2612.28838) | 该文通过让多个LLM自行推断去日期债券评论的发表年份，检验LLM新闻回测中残留的日期穿越，发现预 |
| [ModernFinBERT + HAR-X](modernfinbert-har-x.md) | 🔧 | [arXiv](https://arxiv.org/abs/2610.39636) | 检验ModernFinBERT新闻变量能否提升11只美股HAR波动率预测，结果多数不敌VIX与朴 |
| [LiveOption / QFinZero](liveoption-qfinzero.md) | 🔧 | NeurIPS26 | 提出 LiveOption 基准，基于 QFinZero 交易模拟器评测 8 个大模型在组合覆盖 |
| [比过拟合更隐蔽：一套日内系统逐单对账挖出的六类系统缺陷](art-436.md) | 🔧 | [arXiv](https://arxiv.org/abs/2610.21846) | 作者把实盘成交与离线重放逐笔核对一致，定位出数据源默认参数、复权、时区、配置链路等六类隐蔽工程缺 |
| [FinAutoRubric](finautorubric.md) | 🔧 | FinAutoRubric | 提出FinAutoRubric，用专家原则库＋异构双模型沙盒交叉验算，自动生成带数值锚定的金融研 |
| [Cost-Aware Execution Filter](cost-aware-execution-filter.md) | 🔧 | Cost-Aware Execution Filter | 揭示高频交易中预测精度与实盘收益的割裂，提出交易成本感知过滤器，证明执行端纪律比复杂模型更关键。 |
| [LightQuant](lightquant.md) | 🔧 | LightQuant | 构建中国股市多模态数据集CSMD与轻量级回测框架LightQuant，结合LLM因子提取提升股价 |
| [Walk-Forward Analysis / 分层验证框架](walk-forward-analysis.md) | 🔧 | Walk-Forward Analysis / 分层验证框架 | 本文系统剖析传统回测过拟合风险，详解Walk-Forward分析原理、WFE指标及分层验证框架， |
| [FinSearchComp](finsearchcomp.md) | 🔧 | FinSearchComp | 提出开源金融搜索推理基准FinSearchComp，含635题三档任务，系统评测21款LLM代理 |
| [AlphaEval](alphaeval.md) | 🔧 | AlphaEval | 提出免回测的AlphaEval框架，从预测、稳定、鲁棒、逻辑、多样性五维评估Alpha挖掘模型， |
| [RobustiPy](robustipy.md) | 🔧 | RobustiPy | 提出RobustiPy框架，通过多元宇宙样分析与设定曲线，系统化量化模型设定不确定性，提升实证研 |
| [QuantBench](quantbench.md) | 🔧 | QuantBench | 提出QuantBench工业级基准平台，覆盖因子挖掘至订单执行全流程，系统评估AI模型在量化投资 |
| [LOBCAST](lobcast.md) | 🔧 | LOBCAST | 全面对比15个基于LOB的深度学习趋势预测模型，发现其在FI-2010上过拟合，跨市场泛化与鲁棒 |
| [FinTSB](fintsb.md) | 🔧 | [arXiv](https://arxiv.org/abs/2502.18834) | 提出FinTSB金融时序评测基准，涵盖多元波动模式数据集、统一多维指标框架与真实交易约束，填补学 |
| [FinTSBridge](fintsbridge.md) | 🔧 | FinTSBridge | 提出FinTSBridge框架，构建三类金融时序数据集与msIC/msIR评估指标，系统评测十余 |
| [LOB-Bench](lob-bench.md) | 🔧 | LOB-Bench | 提出LOB-Bench基准框架，通过分布差异、市场影响响应与对抗判别器，定量评估生成式模型在限价 |
| [TFB](tfb.md) | 🔧 | TFB | 提出TFB基准测试，涵盖10领域8000+数据集，系统评估35种时序预测方法，提供统一流水线与公 |
| Academic Alpha 实现框架（AQR 白皮书） | 📖 | Academic Alpha 实现框架（AQR 白皮书） | 解读AQR白皮书：学术Alpha变实盘Alpha要过数据时点、中性化、成本容量、持有期四道损耗。 |
| [AI时代的Alpha衰减](ai-alpha.md) | 📖 | — | 解读纽大论文：AI普及使量化因子半衰期从五年压缩到18个月，算法同质化与反身性数据污染是主因。 |
| ICML 2026 量化论文合集 | 📖 | ICML 2026 | 系统梳理ICML 2026量化核心论文，涵盖组合优化、LLM金融评估、市场模拟、强化学习与高频时 |
| Prospectus-based AI identification | 📖 | HKMA Working Paper | 基于全球1.9万只AI基金披露文本与持仓数据，实证检验AI选股是否加剧策略拥挤与顺周期踩踏。 |
| KDD 2026 量化论文合集 | 📖 | KDD 2026 | 系统梳理KDD 2026量化金融论文，覆盖LLM策略、组合管理、宏观预测、风控反欺诈与交易自动化 |
| 机器学习在金融市场中的应用：何时有效，何时无效 | 📖 | — | 系统梳理ML在金融市场的适用场景与核心瓶颈（数据噪声、黑箱、过拟合、市场非平稳），并探讨相对价值 |

> 點方法名可開啟已有的解構頁。解構頁按連結指向的檔案去重計數。
