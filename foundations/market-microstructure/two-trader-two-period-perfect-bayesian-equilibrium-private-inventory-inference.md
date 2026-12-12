<!-- ontology-5axis data=量价表格 horizon=日频波段 paradigm=因果结构 alpha=多智能体博弈 autonomy=人机协同可解释 -->

# Two-trader two-period perfect Bayesian equilibrium (private inventory inference) 解構（Two-trader two-period perfect Bayesian equilibrium (private inventory inference)）

> **來源發布**：2026-12-07 · （無 venue） · arXiv [2612.11507](https://arxiv.org/abs/2612.11507)
> **arXiv 原文**：[Forecasting Index Rebalancing with Private Inventories](https://arxiv.org/abs/2612.11507v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落在「量價表格 × 日頻波段 × 因果結構 × 多智能體博弈 × 可解釋人機協同」。它把 index-rebalancing 的預測誤差從「統計 MSE」搬到「保留對手推斷規則下的單邊偏離收益（Regret）」，補上「策略性庫存推斷如何改變預測價值」這個 prior gap。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `日频波段` | `因果结构` | `多智能体博弈` | `人机协同可解释` |

**Status:** v0.5 — 基於arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** ①建構兩名套利者、兩個自由裁量執行塊、末端強制平倉的兩期完美貝葉斯均衡，把「修正錯誤 membership 預測的收益」定義為對手交易與庫存推斷規則不變下的單邊偏離收益；②核心 trick 是把預測誤差的成本係數寫成均衡剖面曲率 $H_s$：shallow branch 上 $H_s\to0$，最優首筆修正隨 $1/H_s$ 放大，steep branch 無此效應，且兩人共同重算預測時平均訂單仍平滑；③價值在可解釋的失效邊界——execution costs 未與市場資料校準，MSCI 對照是 retrospective；④MSCI 流量加權十五個週期路徑 RMSE 為 2.045／1.983，對比 zero 4.289，但同一來源的 scaled 日頻 RMSE 1.526／1.543 高於 zero 1.113（逐字）。

**X-Ray.** 這篇的 Pareto 位移不是「更好的指數調整預測器」，而是把預測評估放進一個有對手的訊號賽局：你改第一筆訂單，對手用 $\widehat{\theta}_i=m_i+(a_i-c_i)/s$ 反推你的私有庫存，再改他的第二筆訂單；因此 forecast loss 的係數含推斷導數 $\ell/s$，不是外生 loss 參數。它解掉一個舊工程坑：決策導向預測（predict-then-optimize、finite-horizon LQG forecast-error cost）只給無對手的決策損失，這裡把「對手如何解讀你的偏離」寫進 $r_s,\tau_s,H_s$，得到閉式 regret。**打不開的 envelope**：$H_s$ 真的到 $0$ 時，unrestricted fixed-rule regret 無界；Theorem 5 又顯示小 inventory penalty 只移動臨界面，不恢復一致曲率下界。但 §7.2 明文承認 basket return 不必等於模型的 benchmark component，basket squared error 不鑑別絕對 regret、私庫存或均衡分支——所以這不是可直接實盤的 alpha 論文，而是「策略性市場裡預測評估會被誰吃掉」的方法論論文。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 維度 | 前作（lineage 抽取） | 本作 |
|---|---|---|
| 決策者與時序 | Qureshi [22]：承諾再平衡下，庫存供給方可選擇是否參與；Fiechtner & Blanchet [7]：連續時間多資產閉環均衡 | 兩名套利者、$t_0<t_1<t_2$、$t_2$ 強制平倉；比較時固定參與與對手評估 |
| 庫存推斷 | Moallemi–Park–Van Roy [13]：從價格變動推斷清算頭寸；Chen et al. [4]：私目標下學習聚合交易需求 | 從觀測到的訂單精確推斷（separating family）；Gaussian execution noise 只作局部擴展（Prop. 12） |
| 預測損失 | Noorian & Leong [19]：有限時域 LQ control 的 forecast-error cost；Elmachtoub & Grigas [6]：predict-then-optimize 決策損失 | 對手保規則下的 unilateral regret；成本係數由均衡分支 $H_s$ 決定，含推斷回饋 $\ell/s$ |

第三個改動的關鍵不是「預測誤差有成本」——這條早有人做——而是**預測誤差的成本係數由均衡分支決定**。Shallow branch 上 $H_s\to0$，同一 $\delta_0$ 的 regret 從二次變線性（有限修正上限 $B$ 時）；steep branch 則保持嚴格。

### 1.2 ⚡ Eureka 一句話 trick + 直覺

**Trick**：把當期公開預測 $\alpha_0$、後期條件均值 $\bar\alpha_1=\mathbb{E}[\alpha_1\mid\mathcal F_0]$、條件律誤差 $\omega$ 合併成一階殘差 $e_0=-\delta_0+(\tau_s-1)\mathbb{E}[\delta_1\mid\mathcal F_0]+F_s\omega$，再配 $H_s$ 做平方完成；預測修正與庫存推斷共用同一個二次型。

**直覺**：你第一筆訂單偏離最優點，對手用 inverse rule 反推你的庫存，於是他的第二筆也動。這個「被反推」的敏感度 $\ell/s$ 進入 $r_s$，再進入 $f_s,\tau_s,H_s$。當 $H_s\to0$，你的偏離收益曲線變平；平到極致時，固定修正上限下的 gain 由二次轉線性，而共同重算預測的平均訂單仍以有限速率 $1/M_+$ 調整。**兩個均衡的差別不在平均行為，而在這條曲率是否嚴格**——這正是同一份 forecast 在 steep/shallow 兩支上可能排出不同方法的原因（§6.4）。

### 1.3 信息流 ASCII 圖

```
public capitalization F_t,K_t --(Φ(·), Eq.2)--> p_t=E[I|F_t] (martingale)
                                             │
                                             v
θ_i ~ independent full-support prior     α_0=q_0 p_0
   │ private to i                       α_1=q_1 p_1 或 revealed I
   v
t0: a_i=c_i+s(θ_i-m_i) ──┐
                          ├─> public orders a_1,a_2
rival: θ̂_j=m_j+(a_j-c_j)/s
                          │
                          v
t1: u_i,1=k x̂_i+ℓ x̂_j+gY+β α_1 -(d/h)(θ_i+a_i-x̂_i)
                          │   ↑ own actual holding vs rival inferred
                          v
t2: forced liquidation -x_i,T
    cost=-x_T y_T+(λ/2)x_TΣx_T+(η^L/2)x_T²
```

時間軸是 $t_0<R<t_1<A<E<t_2$：$t_0$ 用 membership forecast；$t_1$ 在 reference 後、announcement 前，selection rule 與 reference close 已可定 membership；$t_2$ 在 implementation 後平倉。**不要把 $t_1$ 說成 post-announcement**。

## §2 · 數學層

📌 **Napkin Formula**

$$
L_{i,t}=\frac{\eta_{i,t}}{2}u_{i,t}^2+u_{i,t}y_t+\frac{\lambda}{2}u_{i,t}\Big(\sum_j u_{j,t}+v_t^C\Big)+\frac{\phi_{i,t}}{2}(x_{i,t}+u_{i,t})^2-\alpha_t(x_{i,t}+u_{i,t})
$$

$$
\Psi(s,\rho)=sH_s+A_s=0,\qquad H_s\ge 0,\qquad M_+M_-\neq 0
$$

$$
\operatorname{Reg}_i(\widetilde U\mid\mathcal I_{i,0})=\frac{e_0^2}{2H_s}+\frac{\mathbb{E}[\delta_1^2\mid\mathcal F_0]}{2h}
$$

**複雜度**：分離族下係數為閉式代數（Eq. 16、18、66），驗證 equilibrium 是檢查 $s\neq0$、$\Psi=0$、$H_s\ge0$、$M_+M_-\neq0$；$H_s>0$ 才是 strict，$H_s=0$ 是非 strict，$H_s<0$ 在 unrestricted orders 下不能驗證。**注意**：Prop. 2 的條件是 $M_+M_-\neq0$，不是要求兩個特徵值都為正；Theorem 4 的兩個 branch 另有 $M_\pm>0$，不要把 branch 性質誤寫成一般驗證條件。

**直覺**：$H_s$ 是「對手推斷規則不動下，你把第一筆訂單偏離最優點的剖面成本曲率」。$H_s>0$ 給二次、有界；$H_s=0$ 給一次、在 $B=\infty$ 時無界。$e_0$ 是合併當期誤差、後期誤差條件均值、條件律誤差後的一階殘差。最優首筆訂單為 $a_i^{\rm BR}=\widetilde a_i-e_0/H_s$；僅當期誤差 $\delta_0$ 時 $e_0=-\delta_0$，才得到 $\Delta a_i=\delta_0/H_s$。

**loss/訓練細節**：模型部分無訓練，為封閉式均衡與解析靈敏度；實證部分用 2020–2022 訓練週期估輸出乘數，評估期凍結。乘數 5.84401 與 5.11263 是 output-only scale，不回饋 state update。

## §2.5 · 帶數字走一遍（Worked Example）

> 以下數字逐字取自原文 §6.3 的 constructed illustration，不是本頁新算，也不是 MSCI 實證；用途是手算理解機制。

1. 取 reference costs (22)：$\lambda=\eta_0=\eta_1=1$、$L=2$、$\phi_0=\phi_1=0$；再取 $\sigma_i=1$、$\delta_0=0.01$、$\rho-\rho_c=10^{-8}$。
2. 公式是 $\mid \Delta a_i \mid /\sigma_i= \mid \delta_0 \mid /(H_s\sigma_i)$。Shallow branch 上 $H_s$ 隨 $\rho-\rho_c$ 趨零，原文報告 unrestricted correction 約 311,621 inventory standard deviations。
3. Gain 公式是 $\operatorname{Reg}_i\sim\delta_0^2/(2H_s)$；原文報告 gain 1,558.1。
4. 加上修正上限 $B=0.25$，原文報告 gain 約 0.0025，但 inferred inventory 仍移動 11.68 standard deviations。
5. 讀法：近邊界的大 gain 對應大倉位；上限把二次變線性，gain 不再由 $1/H_s$ 主宰，而由 $B \mid e_0 \mid$ 主宰。這就是 §5.3 的 sharp bound 與 §6.3 的 capacity 警示。

## §3 · 數據層

| 面向 | 內容 |
|---|---|
| 市場 | MSCI US Standard／Small Cap review baskets；transfer 對照 Nasdaq-100 與 S&P 500 |
| 頻率 | 日頻 sessions；MSCI 流量加權 15 個 review cycles，February 2023 through August 2026；訓練 12 個 cycles 2020–2022 |
| 樣本單位 | 每次 review 一個 basket：additions、deletions、continuing members 的 index weight changes；price-only 為 pure additions 減 pure deletions 等權多空 |
| 流量與正規化 | signed flow estimates capped at \$500 million per stock，scaled to one unit each of long and short exposure；pre-event SPY beta hedges 固定 |
| 風險視窗 | 固定 pre-event basket variance；price-only 用 $[A_e-80,A_e-21]$ 共同日期估 beta，至少 50 個觀測、11 個 warmup returns、至少 30 個共同完整 pre-event 日期 |
| 樣本外 | 預測只用 origin 前觀測；但 flow 與完整成分報酬為 retrospective，作者自述 |
| 容量 | §6.2 明言 execution costs 未與市場資料校準；所讀文本未見 capacity、borrow、bid-ask 的實證估計 |

## §4 · 代碼層

| 項目 | 內容 |
|---|---|
| Repo | 所讀文本未見 |
| Checkpoint | 不適用（解析均衡，無訓練權重）；乘數 5.84401／5.11263 只在文中 |
| License | CC BY 4.0 |
| 複現難度 | 中高：均衡係數鏈可代數復現；實證需 MSCI 分類、flow estimates、成分報酬與 volume |
| 數據可得性 | MSCI review 結果公開；signed flow 是 estimate，原始估法所讀文本未見，圖表／附件待核 |

## §5 · 評測 / Benchmark

> 下表「前SOTA」欄實際填 **zero forecast**——它是論文明示的 baseline，不是 SOTA；論文沒有與 ML baseline 對打，本頁不合成假 SOTA 區間。Δ 只放「本方法 − zero」的算術差，且只在表中出現。

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---:|---:|---:|
| MSCI flow-weighted，15 cycles | Path RMSE，phase-aware | 4.289 | 2.045 | -2.244 |
| MSCI flow-weighted，15 cycles | Path RMSE，latent return | 4.289 | 1.983 | -2.306 |
| MSCI flow-weighted，15 cycles | Daily RMSE，phase-aware | 1.113 | 1.526 | +0.413 |
| MSCI flow-weighted，15 cycles | Daily RMSE，latent return | 1.113 | 1.543 | +0.430 |
| MSCI price-only，13 cycles | Daily normalized RMSE，phase clock | 0.980 | 0.992 | +0.012 |
| MSCI price-only，13 cycles | Daily normalized RMSE，AR(1) | 0.980 | 0.982 | +0.002 |
| MSCI price-only，13 cycles | Daily normalized RMSE，return filter | 0.980 | 0.987 | +0.007 |
| MSCI price-only，13 cycles | Fixed-origin endpoint normalized RMSE，phase clock | 5.912 | 5.813 | -0.099 |
| MSCI price-only，13 cycles | Fixed-origin endpoint normalized RMSE，AR(1) | 5.912 | 5.938 | +0.026 |
| MSCI price-only，13 cycles | Fixed-origin endpoint normalized RMSE，return filter | 5.912 | 5.943 | +0.031 |
| Nasdaq-100，3 cycles | Daily RMSE，phase-aware | 1.286 | 1.532 | +0.246 |
| S&P 500，12 cycles | Daily RMSE，phase-aware | 1.193 | 1.643 | +0.450 |

**解讀**：真 capability 在 flow-weighted MSCI 的**累積路徑追蹤**——path RMSE 2.045／1.983 對比 zero 4.289，endpoint correlations 0.964／0.982，cumulative path MSE 低於 zero 77.3%／78.6%（逐字）。但同一組 forecast 的 scaled daily RMSE 1.526／1.543 高於 zero 1.113；price-only 表也顯示 zero 的 daily loss 最小，phase clock 只在 fixed-origin endpoint 改善 5.813 vs 5.912，AR(1) 與 return filter 的 endpoint 反而較差。作者自己的 filter identity 解釋：responding to previous returns can track cumulative movement without predicting next increment accurately。這是**路徑追蹤**，不是日頻增量預測能力。

**可能 overfit／前視**：§7.1 明言 final flows 與完整成分報酬使 exercise retrospective；§7.2 明言 basket return 不必等於 game 的 benchmark component，squared error 不鑑別 absolute regret、private inventories 或 equilibrium branch。**成本未計**：§6.2 明言 execution costs 未與市場資料校準；表中 Δ 全未扣成本、impact、borrow。**跨家族不穩**：S&P 500 path MSE 高於 zero 47.0%（逐字），Nasdaq-100 endpoint RMSE 2.707 高於 MSCI 的 1.390；§J.6 說兩個 transfer family 均未滿足全部 archived thresholds（path RMSE ≤2.0151、endpoint RMSE ≤1.1913、path-MSE reduction ≥80.45%）。這不足以宣稱規格普遍無效，但足以否定「universal phase clock」的強主張。IR／Sharpe／AR／MDD／換手／成本後 PnL 所讀文本未見。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations（可定位至章節）

- §6.1：Figure 2 的 capitalization uncertainty 用 constructed parameters；「All parameters are illustrative」。
- §6.2：「Execution costs in these experiments are not calibrated to market data.」
- §7.1：final review flows 與完整成分報酬使 exercise retrospective。
- §7.2：basket return 不必等於 exogenous benchmark component；squared error 不鑑別 absolute regret、private inventories、equilibrium branch；substituting realized future returns 也不恢復 two-date certificate。
- §8：MSCI forecasts track cumulative returns closely，但 daily errors exceed zero-return forecast；study 未 fit membership prior 或 private holdings／order noise 的 variances；「Which equilibrium traders use remains an open question.」
- §8.2：需找 larger noise 的 full set of branches、root merge point、specified regions 的 positive curvature lower bounds；估兩個 variance 需 observation model；price-impact retention 須在 trade-date gap 上測量。
- §J.6：neither transfer family satisfies all three thresholds；不同 constituents、flow definitions、sample sizes、window lengths 限制 absolute RMSE 跨家族比較。

### 6.2 推斷的隱含假設（本頁推斷，非作者自述）

- **Regime 依賴**：$H_s\to0$ 的放大只在 $\rho$ 靠近 $\rho_c=2-\sqrt{2}$ 時顯著；若真實 price-impact persistence 遠離此區，機制退化為一般二次 forecast loss。原文的 cost perturbation 只證明局部臨界面，不是全域穩定。
- **容量與市場結構**：模型是兩名交易者、對稱成本、線性 transient impact；多交易者、內生 $\lambda$、或不同 observation rule 需重算均衡與信念。§4.6 明言 alternative observation rule 要 recompute strategies and beliefs。
- **成本**：execution、borrow、bid-ask、capacity 的實證校準缺失；所有 benchmark Δ 都不是可交易 PnL。
- **數據泄漏／前視**：flow estimates、review classifications、完整成分報酬皆 retrospective；這是「已知答案回推特徵」的風險，不是已證實的偏差量。
- **Sample selection**：price-only 要求每 review 至少兩個 eligible pure additions 與兩個 pure deletions；完整報酬與流量快照造成樣本選擇。這不是自動的 survivorship bias，但需另驗其對 RMSE 的影響。
- **均衡選擇與共存條件**：在 reference costs (22) 下，steep 分支在整個 $\rho\in[0,1]$ 都給 separating equilibrium；shallow 分支則在 $0\le\rho<\rho_c$ 且 $\rho\neq\rho_0$ 時 $H_s<0$、不構成該族均衡，在 $\rho_c$ 為 non-strict，只有 $\rho_c<\rho\le1$ 才給第二個 strict separating equilibrium。因此「兩個 strict separating equilibria 共存」只發生在 $\rho_c<\rho\le1$；$\rho=\rho_c$ 是 strict steep + non-strict shallow；$\rho<\rho_c$ 在該分離族內只有 steep。作者明言交易者使用哪支是 open question。若真實 $\rho$ 落在共存區間，只 fit 一支的實證校準可能低估另一支的 forecast loss；但在 $\rho<\rho_c$ 區間，不能把 shallow 分支當成可選均衡。
- **物理機率**：$p_t$ 是 physical measure 下的 inclusion probability，不是 risk-neutral；對 alpha 研究可接受，對期權複製或風險溢價分解不可直接套用。
- **對稱成本**：Theorem 4、5 主要在 symmetric cost 下；不對稱成本的完整 equilibrium classification 所讀文本未見。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Qureshi [22] | 對手是 inventory supplier、可退出；本作對手是固定套利者、推斷庫存 | 未見 code | arXiv:2611.25762 |
| Fiechtner & Blanchet [7] | 連續時間多資產閉環均衡；本作離散兩期分離族 | 未見 code | arXiv:2609.15901 |
| Moallemi–Park–Van Roy [13] | 從價格變動推斷清算頭寸；本作從觀測訂單精確推斷 | — | J. Financial Markets 2012 |
| Chen–Choi–Larsen–Seppi [4] | 學習 latent dynamic trading demand；本作 exact separating | — | Math. & Fin. Econ. 2022 |
| Elmachtoub & Grigas [6] | predict-then-optimize 決策損失、無對手；本作把對手推斷寫進損失係數 | — | Management Science 2022 |
| Noorian & Leong [19] | 有限時域 LQG forecast-error cost；本作加策略性庫存推斷 | — | IEEE TCST 2017 |
| Schied & Zhang [23] / Obizhaeva & Wang [20] | 瞬態價格衝擊下的執行博弈；本作沿用 impact 形式但目標是 membership forecast | — | MOR 2019 / JFM 2013 |

🎤 **Interview Tip**

- **正確答**：「關鍵不是 MSCI path RMSE 2.045，而是同一份 forecast 在兩個 PBE 下的 regret 由均衡曲率 $H_s$ 決定；shallow branch 的 $H_s\to0$ 讓單邊修正爆走，但共同重算時平均訂單仍以 $1/M_+$ 平滑調整。所以 forecast evaluation 的 MSE 在策略性市場裡不 identification。還要注意這兩個 strict separating equilibria 只在 $\rho_c<\rho\le1$ 共存。」
- **錯答 1**：「MSCI 十五個週期證明預測打敗 zero benchmark。」錯在：日頻 RMSE 全部劣於 zero；作者自承 retrospective；basket squared error 不鑑別 regret 或分支。
- **錯答 2**：「Prop. 2 的驗證要求 $M_\pm>0$。」錯：Prop. 2 只要求 $M_+M_-\neq0$；$M_\pm>0$ 是 Theorem 4 兩個 branch 的額外性質，不是一般驗證條件。
- **錯答 3**：「$t_1$ 是 post-announcement 窗口。」錯：時間軸是 $t_0<R<t_1<A<E<t_2$，$t_1$ 在 announcement 前。

### 7.1 可證偽預測帶日期

- 若真實 MSCI basket 的 price-impact retention 在 2026-12-07 之後的 review 中可測，且落在 $\rho_c=2-\sqrt{2}$ 附近，則 shallow branch 下 gain／$\delta_0^2$ 應隨 $\rho\downarrow\rho_c$ 上升；若測得的 $\rho$ 顯著遠離該區，本機制在該樣本上不被支持。此預測尚待驗證，因為原文未給實證 $\rho$。
- §7.1 的 5.84401／5.11263 由 2020–2022 訓練週期凍結；在 2026-08 之後新增的 MSCI 週期上，若 endpoint correlation 仍達 0.964／0.982 且 path RMSE 仍不差於 2.045／1.983，frozen specification 跨時間外推成立；若退化到與 zero 不可區分，§7.1 的 capability 主張被證偽。
- §J.6 已顯示 S&P 500 path MSE 高於 zero 47.0%、Nasdaq-100 endpoint RMSE 2.707 高於 MSCI 1.390；若 2026-09 之後新增的 cross-family 樣本仍不能勝過 zero，「universal phase clock」假說被證偽。此為本頁推斷，尚待驗證。

## §8 · For the Reader

- **因子研究員**：把 membership forecast 從 feature engineering 轉成「策略性 inference」的框架可搬；但不要把 path RMSE 2.045／1.983 當 IR 代理。若要延伸，先量真實 $\rho$ 與 $\lambda$，並把 basket return 與 model benchmark component 的落差寫進評估。
- **高頻執行**：$t_0<R<t_1<A<E<t_2$ 對應 pre-reference／post-reference pre-announcement／post-implementation 三個窗口；$t_1$ 不是 post-announcement。可操作的是 announcement 前流動性供給與庫存推斷；不可直接操作的是 $H_s$ 爆走本身，因它需要 $\rho$ 精準貼近 $\rho_c$ 或 $B=\infty$。
- **組合配置／風控**：本文最重要的是**分支風險**：在 $\rho_c<\rho\le1$ 的共存區間，同一成本、同一 $\rho$ 有兩個 strict separating equilibria，其 forecast-loss loading 可有實質差異——§6.4 例子中 method A 在 full retention 的 loss 為 steep 0.1433、shallow 0.4567，method B 為 0.2065、0.2935（逐字）；作者明言交易者使用哪支是 open question。$\rho_c$ 處 shallow 僅 non-strict、$\rho<\rho_c$ 時 shallow 在該分離族內不成均衡。把模型當 single-regime 風險模型會低估共存區間內的尾部。
- **LLM-agent／RL 策略**：可把 $\rho_c=2-\sqrt{2}$ 當 bifurcation point；multi-agent 模擬若含訂單推斷，這是一個天然壓力測試點。§8.1 的 Gaussian execution noise 顯示 $K_n=1/s_c$ 保留臨界 retention；對充分小 $\varepsilon$，原文證明 $\rho_c$ 上方有 strict PBE、$\rho_c$ 處 non-strict、原 steep branch 附近的 strict equilibrium 也持續，但未量化 strict 區域寬度，也未給較大 $\varepsilon$ 下曲率的正下界。
- **研究學生**：entry point 是 §5.3 的 $G_B(e,H)$ 與 Corollary 10 的 sampling rate：fixed curvature 下 $n^{-1}$，near-critical uniform 下 $n^{-1/2}$。開放問題是 larger noise 的 full branch set、root merge、以及 specified regions 的 positive curvature lower bound。
- **實盤從業者**：這不是可直接實盤的 alpha 模型；輸出是 forecast-loss 結構，不是 PnL。實盤化需真實 $\rho$、衝擊／成本校準、交易上限 $B$ 的風控參數——這三項所讀文本未給完整實證。

## References

- **原論文**：Qureshi, K. & Blanchet, J. (2026). *Forecasting Index Rebalancing with Private Inventories.* arXiv:2612.11507v1 [q-fin.MF], 07 Dec 2026. https://arxiv.org/abs/2612.11507v1（CC BY 4.0）
- **Lineage（策略性執行／impact）**：Obizhaeva & Wang (2013) *JFM*；Schied & Zhang (2019) *MOR*；Campbell & Nutz (2026) *Math. Finance*；Neuman & Voß (2023) *Math. Finance*。
- **Lineage（庫存推斷）**：Moallemi, Park & Van Roy (2012) *JFM*；Chen, Choi, Larsen & Seppi (2022) *Math. & Fin. Econ.*；van Kervel, Kwan & Westerholm (2023) *JFM*。
- **Lineage（決策導向預測／預測誤差成本）**：Noorian & Leong (2017) *IEEE TCST*；Elmachtoub & Grigas (2022) *Management Science*；de Chalendar & Glynn (2021) *Phil. Trans. R. Soc. A*；Gneiting (2011) *JASA*。
- **Lineage（指數再平衡）**：Greenwood (2005) *JFE*；Petajisto (2011) *JEF*；Qureshi (2026) arXiv:2611.25762；Fiechtner & Blanchet (2026) arXiv:2609.15901。
- **方法工具**：Vasal & Anastasopoulos (2021) *IEEE TCNS*；Hoeffding (1963) *JASA*；Glynn & Whitt (1992) *Operations Research*。
- **市場資料來源（論文揭露）**：MSCI GIMI methodology [17]；MSCI 2026-08 review press release [16]；Bloomberg News 2026-07-08 轉載 [2]。