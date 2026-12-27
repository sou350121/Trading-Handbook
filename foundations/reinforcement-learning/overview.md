# 强化学习与策略搜索

> **收錄**：DRL/MARL在选股、调仓、做市、执行与对冲中的应用，涵盖PPO/SAC/分布RL、奖励函数设计与环境模拟
> **五軸**：数据模态 · 时间尺度 · 学习范式 · Alpha生成机制 · 人机协作度
> **本 zone 現有**：59 篇（55 篇成解構頁）

## 解構清單

| 方法 | 評級 | 來源 | TL;DR |
|---|---|---|---|
| [Distributional Deep Hedging](distributional-deep-hedging.md) | ⚡ | [arXiv](https://arxiv.org/abs/2611.26652) | 提出分布深度对冲：学习P&L分位数分布，训练后按风险偏好加权，单一critic支持多种风险偏好。 |
| [Sinkhorn-based Robust RL for Market Making](sinkhorn-based-robust-rl-for-market-making.md) | ⚡ | [arXiv](https://arxiv.org/abs/2607.08291) | 提出基于Sinkhorn模糊集的高频做市鲁棒RL框架，解耦不确定性容忍与动作鲁棒性两维度，揭示流 |
| [GRPO / Almgren-Chriss](grpo-almgren-chriss.md) | ⚡ | Agenthon 2026 [arXiv](https://arxiv.org/abs/2612.09851) | 在Almgren-Chriss执行模型下精确证明GRPO奖励归一化使每单等权，导致执行成本上升。 |
| [AllocFlow](allocflow.md) | ⚡ | [arXiv](https://arxiv.org/abs/2611.19937) | 提出AllocFlow，用跨资产流匹配Transformer从原始行情直接生成联合仓位，并以模仿 |
| [Distributional TD3 (quantile critics) + empirical replay environment](distributional-td3-quantile-critics-empirical-replay-environment.md) | ⚡ | [arXiv](https://arxiv.org/abs/2611.10956) | 用1996–2017标普500期权数据搭建历史回放环境，训练分布式TD3做市对冲代理，2018– |
| [PLPG-MC / PPO+HMM](plpg-mc-ppo-hmm.md) | ⚡ | ICAIF26 [arXiv](https://arxiv.org/abs/2611.17329) | 提出PLPG-MC，用重参数化蒙特卡洛将制度约束内化到连续动作PPO组合配置中，违规率降至4.8 |
| [LeJEPA-WM](lejepa-wm.md) | ⚡ | [arXiv](https://arxiv.org/abs/2612.41421) | 先学市场表征世界模型、再用轻量策略头最大化净成本Sharpe，算力远低于直接监督与收益预测基线。 |
| [PPO + Differential Information Ratio](ppo-differential-information-ratio.md) | ⚡ | PPO + Differential Information Ratio | 贝莱德把PPO动作空间改为相对动态基准的主动权重，用差分信息比率作奖励，11只行业ETF上跑赢M |
| [ReCAP](recap.md) | ⚡ | KDD26 | 提出ReCAP持续学习框架，通过CUSUM自适应切分市场制度、存储策略差异向量与动态网关融合，解 |
| [OPHR](ophr.md) | ⚡ | OPHR | 提出OPHR多智能体强化学习框架，通过OP-Agent择时与HR-Agent路由对冲，在加密货币 |
| [JaxMARL-HFT](jaxmarl-hft.md) | ⚡ | JaxMARL-HFT | 提出首个GPU加速的HFT多智能体强化学习框架JaxMARL-HFT，基于JAX实现异构智能体并 |
| [AlphaQuanter](alphaquanter.md) | ⚡ | AlphaQuanter | 提出AlphaQuanter单Agent框架，用RL端到端优化LLM工具调用与交易决策，实现高收 |
| [MetaTrader](metatrader.md) | ⚡ | MetaTrader | 提出MetaTrader双层强化学习框架，通过数据变换与保守TD目标解决金融非平稳性下的OOD泛 |
| [MacroHFT](macrohft.md) | ⚡ | KDD'24 | 提出MacroHFT框架，通过市场分解训练子代理，并用记忆增强超代理混合决策，提升加密货币高频交 |
| [Reinforcement Learning for Exe](reinforcement-learning-for-execution-under-dynamic-fees-in-a-closed-loop-dex-simulator.md) | 🔧 | [arXiv](https://arxiv.org/abs/2607.10960) | 构建闭环DEX模拟器，用DQN在动态费率环境下优化交易执行，相比调优启发式策略显著降低实现缺口。 |
| [Optimal execution in a fractio](optimal-execution-in-a-fractional-setting-with-reinforcement-learning.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.11373) | 在分数布朗运动下用策略梯度强化学习求解线性冲击最优清算，直接最大化CARA效用，超越确定性Alm |
| [Agentic RL 三原型框架（DQN+REINFORCE+SHAP）](agentic-rl-dqn-reinforce-shap.md) | 🔧 | [arXiv](https://arxiv.org/abs/2610.22522) | 用DQN与REINFORCE训练套利者、操纵者、跟风者三类交易者原型，在加密小时数据上比较其对压 |
| [PPO + Heston](ppo-heston.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.32790) | 用PPO同时交易标的与长期期权，在Heston仿真中训练、在真实S&P500期权数据上做Delt |
| [SCP](scp.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.33652) | 提出SCP框架，用自监督裁剪目标强化学习融合日内微观与日频宏观特征做风险感知组合配置。 |
| [NeuralChaos](neuralchaos.md) | 🔧 | [arXiv](https://arxiv.org/abs/2607.14361) | 提出NeuralChaos神经算子，用有限布朗运动采样逼近可预测平方可积过程，理论证明最优逼近率 |
| [Elicit-to-Optimize Framework](elicit-to-optimize-framework.md) | 🔧 | IJOC [arXiv](https://arxiv.org/abs/2607.14373) | 提出噪声鲁棒的偏好推断与策略优化框架，用贝叶斯IRL从噪声决策中提取风险偏好，结合分位数PPO优 |
| [FRPO](frpo.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.07750) | 用未来相对收益预测做辅助监督头，配合同路径组相对策略优化，联合训练组合管理策略。 |
| [HRT](hrt.md) | 🔧 | HRT | 提出HRT双层强化学习框架，上层PPO做离散方向决策，下层TD3结合硬约束层做连续仓位微调，解决 |
| [PPO策略自适应选择框架](ppo-hedge-fund-strategy-selection.md) | 🔧 | PPO策略自适应选择框架 | 提出基于PPO的强化学习框架，动态切换动量与均值回归策略，以夏普比率为奖励优化对冲基金风险调整后 |
| [FNN+DRL组合框架](fnn-drl.md) | 🔧 | FNN+DRL组合框架 | 结合FNN基本面选股与PPO-CTCN周度调仓，引入相对收益奖励与湍流风控，实现稳健跑赢基准的组 |
| [贝莱德 ｜ 深度强化学习在最优订单执行中的应用](art-359.md) | 🔧 | — | 提出基于Actor-Critic的DRL模型解决日内最优订单执行，通过收益与冲击惩罚平衡，显著优 |
| [ProtoHedge](protohedge.md) | 🔧 | ProtoHedge | 提出ProtoHedge可解释对冲框架，通过原型相似度加权生成决策，在保持完全透明的同时实现与黑 |
| [中国科学院大学 ｜ LLM x 强化学习：从新闻中学习交易](llm-x.md) | 🔧 | — | 利用LLM提取新闻情绪，结合原始量价数据输入RL智能体，实现无手工特征的端到端加密货币交易。 |
| [DeepAries](deeparies.md) | 🔧 | DeepAries | 提出DeepAries框架，将调仓间隔作为离散动作与权重联合优化，结合Transformer与P |
| [TD3](td3.md) | 🔧 | TD3 | 基于TD3算法训练DRL智能体对冲标普500期权，在17年样本外数据上验证其优于传统Delta对 |
| [TINs](tins.md) | 🔧 | TINs | 提出TINs框架，将MACD等传统指标重构为可解释神经网络，并用强化学习动态优化参数以提升交易收 |
| [R²-SAC](r-sac.md) | 🔧 | R²-SAC | 提出R²-SAC框架，将SAC策略解耦为“松弛”生成个股粗略动作与“精炼”融合拐点择时及图谱选股 |
| [QTMRL](qtmrl.md) | 🔧 | QTMRL | 提出QTMRL框架，将多维技术指标与A2C强化学习结合，实现自适应投资组合管理与交易决策。 |
| [Stock-Evol-Instruct](stock-evol-instruct.md) | 🔧 | Stock-Evol-Instruct | 结合DQN/DDQN与LLM，提出Stock-Evol-Instruct指令演进算法微调大模型， |
| [混合量子-经典PPO框架](quantum-ppo-sector-rotation.md) | 🔧 | 混合量子-经典PPO框架 | 构建混合量子-经典RL框架用于台股市行业轮动，发现量子模型虽训练奖励高，但因奖励设计错位，实盘回 |
| [IaC-MARL](iac-marl.md) | 🔧 | IaC-MARL | 提出多智能体强化学习框架解决多订单执行问题，设计意图感知通信协议与价值归因方法实现智能体协同与现 |
| [iRDPG](irdpg.md) | 🔧 | iRDPG | 提出iRDPG模型，将交易建模为POMDP，结合RDPG与模仿学习（示范回放+行为克隆），在股指 |
| [Logic-Q](logic-q.md) | 🔧 | Logic-Q | 提出Logic-Q框架，用轻量级程序草图嵌入专家趋势知识，后验调整DRL策略动作分布，提升订单执 |
| [DQN](dqn.md) | 🔧 | DQN | 基于DQN构建多资产期货交易的MDP框架，利用波动率标准化回报作为状态，通过真实与模拟数据训练全 |
| [深度强化学习在期权对冲中的应用](art-187.md) | 🔧 | — | 本文系统对比8种DRL算法在动态期权对冲中的表现，发现MCPG与PPO在稀疏奖励环境下显著优于传 |
| [强化学习新突破：集成方法+GPU并行模拟用于交易](ensemble-rl-gpu-sim.md) | 🔧 | — | 结合集成学习与GPU大规模并行模拟，解决金融强化学习中的策略不稳定与采样瓶颈，提升交易收益与稳定 |
| [Auto.gov](auto-gov.md) | 🔧 | Auto.gov | 提出Auto.gov框架，用DQN强化学习动态调整DeFi借贷协议抵押因子，提升治理效率与抗攻击 |
| [FinRL-DeepSeek](finrl-deepseek.md) | 🔧 | FinRL-DeepSeek | 结合LLM新闻评分扰动PPO/CVaR-PPO策略，实现风险与推荐双维度的强化学习自动化交易。 |
| [NEAT-Python](neat-python.md) | 🔧 | NEAT-Python | 结合NEAT算法与多技术指标，设计多目标适应度函数与渐进训练，实现低回撤、高稳定性的日频波段交易 |
| [DeepScalper](deepscalper.md) | 🔧 | DeepScalper | 提出DeepScalper框架，融合分支对抗Q网络、Hindsight奖励与多模态市场嵌入，实现 |
| [TradeMaster](trademaster.md) | 🔧 | NeurIPS22 [arXiv](https://arxiv.org/abs/2201.01901) | 南洋理工大学开源的强化学习量化交易平台，集成数据预处理、Gym环境、主流RL算法与多维评估，助力 |
| [FinRL](finrl.md) | 🔧 | FinRL | 介绍FinRL开源DRL框架，提供数据-环境-代理三层架构与模块化设计，支持股票交易与组合管理的 |
| [TRIALS](trials.md) | 🔧 | TRIALS | 提出分层强化学习框架，将配对选择与交易统一优化，在美股与A股数据上实现更优的风险收益比。 |
| [HRT](hrt.md) | 🔧 | HRT | 提出分层强化学习框架HRT，用PPO选股、DDPG调仓，通过交替训练优化股票选择与执行，提升夏普 |
| [深度强化学习应对加密货币交易过拟合](art-88.md) | 🔧 | — | 提出基于假设检验与组合交叉验证的过拟合概率估计方法，有效筛选并拒绝DRL交易代理，提升加密货币实 |
| [TF-Agents](tf-agents.md) | 🔧 | TF-Agents | 基于TF-Agents构建DQN交易智能体，融合量价与技术宏观特征，通过自定义环境学习多空持有策 |
| [Model A](model-a.md) | 🔧 | Model A | 提出多智能体DNN+强化学习模型，仅用开盘价与成交量预测标普500期货日频方向，通过动态仓位控制 |
| [SAC-CNN-MHA](sac-cnn-mha.md) | 🔧 | SAC-CNN-MHA | 提出基于SAC与CNN-MHA的RL组合管理模型，引入借贷机制与PnL奖励函数，在加密市场实现高 |
| [强化学习在配对交易中的应用与优化](art-32.md) | 🔧 | — | 将强化学习引入加密货币配对交易，通过自定义观察/行动空间与多部分奖励塑形，优化开平仓时机与仓位比 |
| [JAX-LOB](jax-lob.md) | 🔧 | [arXiv](https://arxiv.org/abs/2308.13289) | 提出基于JAX的GPU加速LOB模拟器JAX-LOB，集成GYMNAX环境，实现RL交易训练5- |
| [FinRL-Meta](finrl-meta.md) | 🔧 | FinRL-Meta | 介绍FinRL-Meta开源框架，通过DataOps自动化数据管理与Gym环境构建，支持DRL代 |
| 弱形式近优控制 | 📖 | Mathematical Finance [arXiv](https://arxiv.org/abs/2506.11778) | 研究部分观测下随机线性二次控制问题，通过限制控制域与Girsanov变换结合条件Novikov条 |
| 从做市到资管：金融强化学习落地全景 | 📖 | — | 基于PRISMA综述167篇文献，构建合成数据集元分析金融RL绩效，揭示做市技术溢出与工程实现优 |
| gym-anytrading | 📖 | gym-anytrading | 本文探讨强化学习在量化交易中的应用，对比DQN/PPO/A2C算法，分析技术指标输入、归一化方法 |

> 點方法名可開啟已有的解構頁。解構頁按連結指向的檔案去重計數。
