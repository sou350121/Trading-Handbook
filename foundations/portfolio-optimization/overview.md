# 组合优化与资产配置

> **收錄**：均值方差/风险平价/Black-Litterman、稀疏优化、执行算法(VWAP/冲击成本)、多资产轮动与战术配置
> **五軸**：数据模态 · 时间尺度 · 学习范式 · Alpha生成机制 · 人机协作度
> **本 zone 現有**：70 篇（66 篇成解構頁）

## 解構清單

| 方法 | 評級 | 來源 | TL;DR |
|---|---|---|---|
| [LPAS](lpas.md) | ⚡ | [arXiv](https://arxiv.org/abs/2607.09820) | 提出学习预测模糊集(LPAS)，用深度模型输出场景分布与状态依赖Wasserstein半径，实现 |
| [Gated Conformal Semantic Risk Control (Gated-CSRC)](gated-conformal-semantic-risk-control-gated-csrc.md) | ⚡ | [arXiv](https://arxiv.org/abs/2611.14699) | 用LLM把公告映射为语义风险态，经共形校准得到因子冲击不确定集，再用二阶锥门控PPO组合提案，实 |
| [异质性信念均衡模型](art-399.md) | ⚡ | 异质性信念均衡模型 | 重构70年机构预期数据，验证异质性信念模型，证明机构逆周期预期对中长期市场回报与波动率具强预测力 |
| [STABLE](stable.md) | ⚡ | ICLR26 | 用条件扩散模型生成多路径收益率作为BL主观观点，结合卡尔曼动态敏感度与历史先验贝叶斯融合，实现稳 |
| [DeePM](deepm.md) | ⚡ | DeePM | 提出DeePM框架，通过定向延迟、宏观图谱先验与SoftMin-EVaR目标，实现端到端宏观资产 |
| [RTS-PnO](rts-pno.md) | ⚡ | KDD25 | 提出RTS-PnO框架，通过端到端PnO范式与自适应不确定性约束对齐预测与决策目标，实盘降低8. |
| [BPQP](bpqp.md) | ⚡ | NeurIPS24 | 提出BPQP框架，将可微分凸优化的反向传播重构为二次规划问题，实现前后向分离，大幅提升端到端投资 |
| [Scrambling Convex Network](a-new-input-convex-neural-network-with.md) | 🔧 | Quantitative Finance [arXiv](https://arxiv.org/abs/2411.12854) | 提出一种无需权重非负约束的输入凸神经网络，用于高效定价具有凸收益的期权。 |
| [谱去噪相关性网络](art-100011.md) | 🔧 | [arXiv](https://arxiv.org/abs/2607.10297) | 基于随机矩阵理论对资产相关性矩阵进行谱去噪，提取核心-边缘网络结构，并据此构建外围资产组合以提升 |
| [Convex Variational Theory of Worst-Case Risk (quantile/distribution representation principle)](convex-variational-theory-of-worst-case-risk-quantile-distribution-representation-principle.md) | 🔧 | [arXiv](https://arxiv.org/abs/2610.29652) | 以谱风险度量为统一底座，提出凸变分理论：按模糊集凸性选分位数或分布表示，给出最坏情况风险的闭式解 |
| [Semivariance/Semivolatility Unified Downside-Risk Framework](semivariance-semivolatility-unified-downside-risk-framework.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.32638) | 按风险度分类下行风险组合，统一风险平价、最大分散与Sortino并做样本外实证。 |
| [CVaR-regret DFL (SPO+ 风险厌恶变体)](cvar-regret-dfl-spo.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.19575) | 从CVaR(regret)的熵正则对偶构造平滑代理，按样本风险重加权小批量，把SPO+等DFL升 |
| [AGCA](agca.md) | 🔧 | [arXiv](https://arxiv.org/abs/2607.13112) | 提出锚定测地线成分分析(AGCA)，将多元极值降维转化为特征分解，高效模拟组合尾部风险与VaR。 |
| [DRP-ES (Diversified-Risk-Perception Expected Shortfall)](drp-es-diversified-risk-perception-expected-shortfall.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.11803) | 提出融合资产分散与风险模型分散的DRP风险度量框架，给出DRP-ES并用于组合选择。 |
| [Structural Reinforcement Learn](structural-reinforcement-learning-for-continuous-time-mean-variance-portfolio-selection-with-latent-volatility.md) | 🔧 | [arXiv](https://arxiv.org/abs/2612.36300) | 提出结构化连续时间强化学习，用固定窗口平滑工具变量消除潜波动率下均值方差策略评估偏差，并联合更新 |
| [Pauli Correlation Encoding (PCE / dPCE)](pauli-correlation-encoding-pce-dpce.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.32769) | 把Pauli关联编码(PCE)图割选股从单次静态快照推进到滚动重估的流式调仓，并在数千资产上对比 |
| [Objective Diversification + ExtraTrees 排序组合](objective-diversification-extratrees.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.10333) | 用最小方差、LAD、下行半方差、分位数与ES五种目标各自的滚动对冲比率作为候选，再用多输出Ext |
| [Signed Trust (Safe/Follow/Reverse) Controller](signed-trust-safe-follow-reverse-controller.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.04826) | 用 Safe/Follow/Reverse 三动作在线学习控制器安全使用不可信预测，配双重证书， |
| [Isotropic-Mean / IRMV (Basis Immunity 框架)](isotropic-mean-irmv-basis-immunity.md) | 🔧 | [arXiv](https://arxiv.org/abs/2612.26674) | 在白化坐标下用一个矩阵统一均值方差、特征风险平价、主组合与各向同性配置，构建二者之间可调的风险— |
| [G-PWNPM](g-pwnpm.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.29552) | 提出门控收益加权净收益最大化，在线组合选择中按预测可靠性调仓并集成专家，降低交易成本。 |
| [NC-Sinkhorn](nc-sinkhorn.md) | 🔧 | [arXiv](https://arxiv.org/abs/2612.40052) | 提出NC-Sinkhorn，首个可扩展非保守最优传输求解器，处理边相关质量耗散，并用于含税费的组 |
| [ST-GAT-NCO](st-gat-nco.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.19903) | 将动态时空图注意力网络与下行NCO结合，用于多资产战术配置。 |
| [Asym-Sticky-NCO](asym-sticky-nco.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.05310) | 提出非对称下行风险NCO+粘性HMM的行业轮动框架，降低回撤与换手。 |
| [Wasserstein DRO penalised mean–variance](wasserstein-dro-penalised-mean-variance.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.30046) | 证明长仓惩罚型Wasserstein稳健均值方差中，半径在单纯形上只等价于有效持仓数（宽度），并 |
| [Reparameterized Neural Network Dual Bounds (artificial market)](reparameterized-neural-network-dual-bounds-artificial-market.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.06495) | 在两因子市场下求解含一般凸交易约束的DC养老最优投资与寿险需求，用重参数化神经网络求原始值函数上 |
| [Jev + Markov-switching + PostGIS/GDELT](jev-markov-switching-postgis-gdelt.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.26716) | 检验Jev决策模型对纳斯达克100下跌概率的校准，并与Markov切换、地理新闻及Kelly配置 |
| [RNN operator map](rnn-operator-map.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.14245) | 用RNN学习带瞬态价格冲击的最优清算策略对核参数的解映射，并量化核误设成本。 |
| [SciPhyRL](sciphyrl.md) | 🔧 | [arXiv](https://arxiv.org/abs/2607.15195) | 提出基于SciPhyRL的连续时间组合优化框架，通过PINN离线求解路径HJB方程，结合微观结构 |
| [Pretrain-Then-Calibrate](pretrain-then-calibrate.md) | 🔧 | [arXiv](https://arxiv.org/abs/2612.37981) | 提出先预训练后校准框架：对任意启发式决策规则做低维插值校准，获得可证明的概率可行性保证，在库存与 |
| [Risk-weighted Procrustes / geometric-mean alignment transport](risk-weighted-procrustes-geometric-mean-alignment-transport.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.20911) | 提出二阶几何传输格式，在变动风险度量下把组合暴露在滚动子空间间搬运，消除加权Procrustes |
| [Black–Litterman 框架](black-litterman.md) | 🔧 | [arXiv](https://arxiv.org/abs/2610.31074) | 证明方向正确的专家观点可单调提升夏普比率，并给出融入Markowitz与端到端组合模型的方法。 |
| [Fusion DRO with affine decision rules](fusion-dro-with-affine-decision-rules.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.34495) | 将多源歧义集交集的数据融合DRO转化为可解上界，用仿射决策规则得到紧且可扩展的鲁棒优化。 |
| [Maximum Variance estimator (MaxVar)](maximum-variance-estimator-maxvar.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.30843) | 用资产类别/地区等外部分组构造最大方差组合作为约束特征向量，提出 MaxVar 相关矩阵清洗法， |
| [Higher-Order Average Oracle / Tensor Nonlinear Shrinkage](higher-order-average-oracle-tensor-nonlinear-shrinkage.md) | 🔧 | [arXiv](https://arxiv.org/abs/2611.27274) | 将交叉验证谱滤波与Average Oracle推广到四阶协峰度张量，在Russell 1000上 |
| [CAST](cast.md) | 🔧 | ICDM 2026 [arXiv](https://arxiv.org/abs/2609.14205) | 用多阶卡尔曼滤波在线预测价格路径，MPC把不确定性转为风险惩罚，控制回撤。 |
| [微观执行模型 + 部分调整](art-442.md) | 🔧 | 微观执行模型 + 部分调整 | 用纽交所逐笔数据估计非线性冲击成本，测算35种异象的真实资金容量，并发现部分调整可大幅扩容。 |
| [MINGLE](mingle.md) | 🔧 | MINGLE | 提出MINGLE联合估计因子暴露与暴露相似图，用于组合分散化与谱聚类配置。 |
| [Regime-Aware Multiaxial Signal Meta-Layer / Signal EV Ledger](regime-aware-multiaxial-signal-meta-layer-signal-ev-ledger.md) | 🔧 | Regime-Aware Multiaxial Signal Meta-Layer / Signal EV Ledger | 在多轴市场状态的软后验下，按Wasserstein距离对信号结果分布做聚类并维护EV账簿，再据此 |
| [偏度组合管理：如何系统性提升经典因子的收益？](art-409.md) | 🔧 | — | 提出基于预期偏度预测与顺序双重排序的偏度管理框架，系统性修复去极值对经典因子尾部收益的破坏。 |
| [RIEnet](rienet.md) | 🔧 | RIEnet | 提出RIEnet神经网络，通过时滞变换、BiLSTM清洗特征值与MLP估计波动率，端到端最小化样 |
| [拒绝先预测再优化：将 Sharpe/Omega/CVaR塞入](sharpe-omega-cvar.md) | 🔧 | — | 提出端到端可微组合优化框架，将Sharpe/Omega/CVaR平滑为损失函数，直接输出权重并优 |
| [YAND](yand.md) | 🔧 | YAND | 提出YAND算法，利用微分几何仿射正规方向与精确线搜索，在千级资产规模上高效求解含偏度峰度的组合 |
| [DAR4020](dar4020.md) | 🔧 | DAR4020 | 基于220年数据提出DAR4020策略，通过因子相关性动态多空配置，结合趋势跟踪有效对冲60/4 |
| [cGAN策略克隆框架](cgan.md) | 🔧 | cGAN策略克隆框架 | 提出条件GAN框架，无需预设效用函数即可从持仓数据中学习基金经理策略的潜在表征并生成投资组合。 |
| [LLM-BLM框架](llm-blm.md) | 🔧 | LLM-BLM框架 | 将LLM预测均值与方差系统转化为BL模型的观点向量与置信矩阵，实现LLM驱动的组合优化，并揭示L |
| [AlphaGAT](alphagat.md) | 🔧 | IJCAI 25 | 提出两阶段AlphaGAT框架：先用CATimeMixer挖掘低相关Alpha因子，再用PPO+ |
| [Signature-Informed Transformer (SIT)](signature-informed-transformer-sit.md) | 🔧 | Signature-Informed Transformer (SIT) | 提出SIT框架，将路径特征融入Transformer注意力，端到端直接优化CVaR实现稳健资产配 |
| [STRAPSim](strapsim.md) | 🔧 | STRAPSim | 提出STRAPSim方法，通过语义匹配、动态权重转移与残差感知，精准度量投资组合相似性，优于传统 |
| [MoEDRLPM](moedrlpm.md) | 🔧 | MoEDRLPM | 提出MoEDRLPM模型，结合时空Transformer与混合专家机制，通过DRL实现股票权重分 |
| [将利润作为损失函数构造端到端交易模型](art-272.md) | 🔧 | — | 提出四种利润导向损失函数，使时序模型无需RL即可端到端输出组合仓位决策，回测显著跑赢RL基准。 |
| [HARLF](harlf.md) | 🔧 | HARLF | 提出HARLF分层框架，结合FinBERT情感分析与DRL，通过三层智能体融合多模态信号实现月度 |
| [DSL](dsl.md) | 🔧 | DSL | 提出DSL框架，将组合优化转化为监督学习任务，直接预测最优权重，结合深度集成显著降低方差并提升风 |
| [DiT-LSTM-SVAR](dit-lstm-svar.md) | 🔧 | DiT-LSTM-SVAR | 结合DiT数据增强、LSTM预测与SVAR噪声过滤，构建剔除随机游走股票的高频投资组合。 |
| [2024 JFQA 夏普奖出炉! 为何1/N分散化组合难以被](2024-jfqa-1-n.md) | 🔧 | JFQA | 解析2024 JFQA夏普奖论文，揭示1/N组合因估计风险与单因子分散优势难以被击败，并提出结合 |
| [DGT](dgt.md) | 🔧 | DGT | 提出动态网格策略(DGT)，以“重置”替代“终止”机制，在加密市场实现正期望与更低回撤。 |
| [Grid-FW](grid-fw.md) | 🔧 | Grid-FW | 提出基于布尔松弛与可调参数的连续优化框架，用改进Frank-Wolfe算法高效求解稀疏最小方差组 |
| [基于机器学习及宏观经济状态检测的战术资产配置](art-201.md) | 🔧 | — | 结合宏观数据与K-means聚类检测经济状态，将其作为概率条件输入预测模型，优化战术资产配置策略 |
| [LLM-BL](llm-bl.md) | 🔧 | LLM-BL | 利用LLM预测股票收益及方差构建观点，融入Black-Litterman模型进行双周调仓组合优化 |
| [TLN-VWAP](tln-vwap.md) | 🔧 | TLN-VWAP | 提出基于深度学习的VWAP执行框架，绕过成交量预测，直接优化滑点损失，在加密货币市场实现更低执行 |
| [改进CTGAN与CVaR组合优化](ctgan-cvar.md) | 🔧 | 改进CTGAN与CVaR组合优化 | 用改进CTGAN生成合成收益场景，结合CVaR线性规划优化资产配置，提升收益与风控。 |
| [SDFL](sdfl.md) | 🔧 | SDFL | 提出半决策导向学习(SDFL)结合深度集成，将组合优化转化为监督学习，提升深度学习调仓的稳定性与 |
| skfolio | 🔧 | skfolio | 介绍基于scikit-learn的Python库skfolio，演示均值方差优化、有效前沿绘制及 |
| [排名空间统计套利](art-78.md) | 🔧 | 排名空间统计套利 | 提出基于市值排名的统计套利框架，利用残差收益的强均值回归特性，结合神经网络与日内再平衡机制实现高 |
| [MASA](masa.md) | 🔧 | AAMAS 24 | 提出MASA多智能体框架，结合TD3强化学习与约束求解器及市场观察者，实现动态投资组合的风险与回 |
| [GAT](gat.md) | 🔧 | GAT | 本文利用GAT结合距离相关性与TMFG图滤波，以负对数夏普比率为损失函数，实现大规模时变投资组合 |
| [DeepUnifiedMom](deepunifiedmom.md) | 🔧 | [arXiv](https://arxiv.org/abs/2406.08742) | 提出DeepUnifiedMom框架，结合多任务学习与MoE统一捕捉多周期动量，通过软截断夏普损 |
| [DSPO](dspo.md) | 🔧 | DSPO | 提出DSPO端到端框架，融合高频与日频数据，通过单调逻辑回归损失直接优化股票排序组合构建。 |
| Return Stacking（收益叠加）/ 便携式Alpha | 📖 | Return Stacking（收益叠加）/ 便携式Alpha | 复盘Cliff Asness访谈：因子回撤期的二元决断、瓦肯人悖论、2008年便携式Alpha清 |
| 宏观动量策略 | 📖 | 宏观动量策略 | 本文系统阐述基于宏观基本面趋势的动量策略，论证其跨资产低相关性、熊市对冲优势及与趋势跟踪的互补性 |
| 随机投资组合理论(SPT) | 📖 | 随机投资组合理论(SPT) | 系统梳理美股宏观特性（资本分布、多样性、内在波动与排名动态），为SPT与主动组合管理提供实证基础 |

> 點方法名可開啟已有的解構頁。解構頁按連結指向的檔案去重計數。
