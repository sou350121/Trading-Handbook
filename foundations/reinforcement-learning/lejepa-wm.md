<!-- ontology-5axis data=量价表格 horizon=高频日内 paradigm=强化学习 alpha=端到端表征 autonomy=全自动黑盒 -->

# LeJEPA-WM 解構（LeJEPA-WM）

> **來源發布**：2026-12-24 · （無 venue） · arXiv [2612.41421](https://arxiv.org/abs/2612.41421)
> **arXiv 原文**：[Learning to Trade Efficiently with Financial World Models](https://arxiv.org/abs/2612.41421v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：量价表格 × 高頻日內 × RL × 端到端表徵 × 全自動黑盒的「世界模型三明治」——解的是「下游目標已知、監督充足、交易不影響市場dynamics」時，**為何還要把算力花在預測世界**這個 prior gap；答案不是 SNR 更好，而是**有限的算力被放在更乾淨的梯度估計上**。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `高频日内` | `强化学习` | `端到端表征` | `全自动黑盒` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** ①三階段全凍結流水線：LeJEPA 編碼器（沿用 Merchant et al., 2026）→ 在其凍結表徵上訓練 causal Transformer 做自回歸潛空間預測 → 凍結預測器後只用兩隱層 MLP 最大化淨成本 Sharpe。②核心 trick 是**解耦 + 凍結**：噪聲極大的任務監督只流過一個輕量 head，且理論上用 SNR/c 導出第一階段該吃多少算力（Eq. 4-6）。③對端到端表徵這條軸★的意義是：在 1 Hz/15 分鐘噪聲場裡，表徵學習不必由交易目標驅動，也能比直接監督更算力有效。④十個測試年、三種子均值下 Liquid 淨 Sharpe 為 8.55，對比論文列出的兩個 baseline 7.43（Supervised (Sharpe)）與 6.81（Frozen Return），而訓練 FLOPs 分別是 3.8×10^17與 1.4×10^18、1.2×10^18。

**X-Ray.** 這篇的真正貢獻不在 Sharpe 數字，而在**把「世界模型為什麼有用」從認識論改成算力會計**：§3 用 local gradient SNR 導出 Eq. 5，證明即使 head 的 SNR 不比直接監督高，只要 $S_f \gg S_s$ 且 $c_h \ll c_s$，分層學習在等算力下就更好。這個框架同時限定了它的 envelope——它只管梯度估計精度，不管泛化、不管收斂速度、不管策略誤差（作者 §3 自述）。對量化讀者的殘酷處在於實驗可比性：三個方法共享同一凍結 encoder、同一 predictor 架構、同一交易目標，唯一差異是**預測器被監督的目標**（潛空間 MSE / 報酬 learning-to-rank / 無預測直接訓練），這是一次罕見的乾淨控制實驗；但也因此，結果只在「LeJEPA 表徵 + 15 分鐘 + EFQ 價差成本 + 做市對沖」這個格子內有效。最該被記住的不是榜首，而是組合層級 Table 4 裡 Frozen Return 的 daily-return Sharpe 6.84 **高於** World Model 的 5.93——優勢是頻率與目標定義的產物，不是普適支配。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 維度 | 前作 / 基線（Merchant et al., 2026；Supervised (Sharpe)） | LeJEPA-WM | 為什麼重要 |
|---|---|---|---|
| 表徵學習 | LeJEPA encoder，時間扭曲為唯一增強，凍結 | 沿用且凍結；作者觀察到解凍 jointly train 會壓掉價格變動資訊、偏向 spread/volatility | 避免「預測目標自己會被自己改寫」的塌縮 |
| 時序預測器 | 無獨立時序預測階段（基線直接把 Transformer 輸出餵給 trade head 端到端訓練） | Causal Transformer 自回歸預測**下一個視窗的表徵**，MSE 算在 embedding 的 64 個 leading whitened principal components 上 | 監督訊號從「雜訊主導的報酬」換成「更密集的表徵」 |
| 決策頭 | 同架構 Transformer 輸出取代 ẑ，一起被 Sharpe 目標訓練 | 預測器凍結後，只訓練兩隱層 MLP head；輸入 ẑ + spread／trailing vol／time of day／cost level | 把低 SNR 監督侷限在 $\phi$，讓大模型跑在高 SNR 目標上 |
| 決策目標 | 同為淨交易成本後的組合 Sharpe（窗口內跨股聚合） | 同 | 對比不是目標差異，而是**預測目標差異** |
| 算力分配 | 單一目標、單一預算 | 分兩段，用 Eq. 4/5/6 決定第一階段份額 | 理論與實作互相印證（Table 1） |

### 1.2 ⚡ Eureka 一句話

**「不要把大模型押在 Sharpe 上；把它押在預測下一個表徵上，讓 Sharpe 只訓練一個 MLP，然後證明前者梯度有多乾淨（$S_f$ 大）、後者評估有多便宜（$c_h$ 小），兩者相乘就足以否決端到端監督。」**

直覺：實驗註冊在 Eq. 5——$V_{hier}/V_s = \left(\sqrt{\frac{c_f}{c_s}\frac{S_s}{S_f}} + \sqrt{\frac{c_h}{c_s}\frac{S_s}{S_h}}\right)^2$。就算 $S_h = S_s$（head 沒有更乾淨的監督），只要 $S_f \gg S_s$、$c_h \ll c_s$，括號內兩項仍能之和 < 1。論文 Figure 3 的實測正是這個 regime：預測學習的 gradient SNR 顯著較高，而 policy head **並未**一致地優於直接監督的 SNR。

### 1.3 信息流

```
[raw quotes & trades, 15-min view, ~1 Hz]
        │  time warping（唯一增強；平均每 token 至少聚合 2 秒）
        ▼
  ┌──────────────────────┐   Stage 1：LeJEPA encoder E（前作，凍結）
  │   ViT-style encoder  │   per-view 獨立正規化；embedding z
  └──────────────────────┘
        │  z（取 64 leading whitened PCs 當預測目標）
        ▼
  ┌──────────────────────┐   Stage 2：Causal Transformer f_θ（凍結）
  │  day t 之前視窗 +    │   自回歸 → ẑ_{k+1}；MSE on whitened PCs
  │  前兩個交易日        │   非 action-conditioned（交易不影響 dynamics）
  └──────────────────────┘
        │  ẑ_i
        ▼
  ┌──────────────────────┐   Stage 3：MLP h_φ（兩隱層，唯一可訓練的東西）
  │  (ẑ_i, a_i) →        │   a_i = quoted spread、trailing vol、
  │  (u_i,v_i,s_i) → w_i │   time-of-day、cost level
  └──────────────────────┘   損失 = −μ̂/σ̂（batch 內整日、22 個窗口）
        │
        ▼
  net-of-cost portfolio Sharpe；每步 128 whole trading days
  （對照：Supervised 每步 16 whole trading days、讀 38 份時間位移拷貝）
```

## §2 · 數學層

📌 **Napkin Formula**

$$\mathrm{SNR}=\frac{\|g\|^2}{\operatorname{tr}(\Sigma)},\qquad V=\frac{1}{N\,\mathrm{SNR}},\qquad \alpha^{*}=\frac{1}{1+\sqrt{\frac{c_h}{c_f}\frac{S_f}{S_h}}}$$

$$\frac{N_h^{*}}{N_f^{*}}=\sqrt{\frac{c_f}{c_h}\frac{S_f}{S_h}},\qquad \frac{V_{hier}(\alpha^{*})}{V_s}=\left(\sqrt{\frac{c_f}{c_s}\frac{S_s}{S_f}}+\sqrt{\frac{c_h}{c_s}\frac{S_s}{S_h}}\right)^2$$

複雜度：每次梯度評估 $c_i$ FLOPs，總預算 $C$ 給出 $N=C/c$ 次評估；$V$ 只是一個局部（local）估計量，**不是**策略誤差、收斂時間或樣本外 Sharpe 的界（§3 原文自述）。政策頭本身是 Eq. 7：$(u_i,v_i,s_i)=\mathrm{MLP}_\theta(\hat z_i,a_i)$，$w_i=\kappa e^{s_i}\frac{(1+u_i)\beta^{\top}\hat z_i+\sigma_\beta v_i}{\tilde\sigma_i}$，其中 $\beta$ 由「報酬對 ẑ 的 ridge 回歸」初始化、MLP 末層為零，故訓練起點是「報酬預測／波動度」。

直覺 2-3 句：$V$ 隨 $1/N$ 下降，而 $N$ 受 $c$ 與 SNR 夾擊。若監督很吵（$S$ 小）或模型很貴（$c$ 大），你買不到精確梯度——那就換個目標買；分層的價值是**把粗略的任務監督放到便宜的子模型上**，不是讓任務監督變乾淨。

Loss / 訓練細節： policymaking 的損失是 Eq. 16 的 $-\hat\mu/\hat\sigma$（batch 內整交易日、22 窗口的淨利潤組合 Sharpe），非可分離，故梯度不是逐筆交易的獨立平均（Appendix A.3 明確要求以 whole-batch 梯度、K≥2 個診斷 batch 估 SNR）；成本以線性 ramp 從 0 加到全額，policy heads 用前 10% 訓練、supervised 用 50%，兩者覆蓋的訓練天數相當（原文稱 about 25,000）。世界模型與 frozen return 的 head 讀 10 份時間位移拷貝，supervised 讀 38 份（Appendix A.4）。

## §2.5 · 帶數字走一遍（示意）

> **以下全部為假設示意值，只為展示 Eq. 4-6 的算術形狀，不是論文實證數據；論文真實數字只在 §5。**

1. 設總預算 $C=100$（示意），$c_f=10$、$c_h=1$、$S_f=100$、$S_h=1$（皆示意）。
2. 代入 Eq. 4：$\alpha^{*}=1/(1+\sqrt{(1/10)\times(100/1)})=1/(1+\sqrt{10})\approx 0.24$（示意）。
3. 代入 Eq. 6：$N_h^{*}/N_f^{*}=\sqrt{(10/1)(100/1)}=\sqrt{1000}\approx 31.6$（示意）——第一階段只拿約四分之一算力，但 head 的評估次數是預測器的 30 倍級，因為它每次評估便宜 10 倍。**這正是論文 Table 1 的定性形狀**：實測第一階段份額 0.98，卻有 20 次 head 評估／每次預測器評估（理論 end-of-stage 統計給出 0.95 與 47）。
4. 檢查 Eq. 5 在 $S_h=S_s$ 的退化情形：取 $c_s=10$、$S_s=1$（示意），比值 $=(\sqrt{1\times 0.01}+\sqrt{0.1})^2\approx 0.17<1$（示意）→ 等算力下分層的梯度估計誤差較低，**即使 head 的監督沒有更乾淨**。
5. 反向壓力測試（何時失效）：把 head SNR 壓到 $S_h=0.1$（示意），第二項變 $\sqrt{(0.1)(10)}=1$，比值 $=(0.1+1)^2\approx 1.21>1$（示意）→ 優勢消失。**結論：分層的效用對 $c_h/c_s$ 與 $S_f/S_s$ 的比值極度敏感，不是架的構性優勢。**

## §3 · 數據層

- **語料/頻率**：Market-1T（Merchant et al., 2026），1 Hz top-of-book 與 candlestick；股票視窗 = 15 分鐘；encoder 輸入為每檔股票的 quotes & trades，「time warping 為唯一增強」，並要求平均每 token 至少聚合 2 秒。
- **universe**：主樣本限定 NYSE、NYSE American、Nasdaq 上市普通股且價格 \$5 以上；liquid 子集要求過去 20 個交易日平均日成交金額至少 \$10M、且在至少 20% 的一分鐘 bar 中有成交，前收市值至少 \$1B。主文報 liquid、Appendix C 報全市場；**每個模型只在全樣本訓練一次**，liquid 結果是把同一批部位在 liquid 股票－日上重新評分（非重訓）。
- **決策格**：每個交易日 22 個可交易窗口（前三個 15 分鐘僅作 context、最後一個不決策）；每筆倉 15 分鐘後平倉、以市場 ETF 對沖；**進場在窗口開始後 10 秒**，作者明說是為避免模型學到 trivial quote-bouncing。
- **成本模型**：每筆交易按該股當日的 EFQ（WRDS Intraday Indicators，由毫秒 TAQ 算出的 effective spread / time-weighted quoted spread 比值）乘上該窗口自身 quoted spread，進場與出場各收一次；EFQ 只用於收費、**從不作為模型輸入**。所讀文本未見市場衝擊／庫存費用的另行建模（§6.2 推斷）。
- **樣本外協議**：測試年 2015–2024，每個測試年用前五個日曆年訓練；超參（訓練長度、學習率、batch）在 2014 上以三個種子選定後跨折固定；2014 驗證折雖出現在逐年圖中，但**不是獨立測試年**。最小部位門檻取該模型自己訓練年份部位大小的 RMS，在 2014 上選定後套用到所有模型／年份／樣本（Appendix C）。
- **規模**：組合層級回歸用 2,516 個交易日；逐窗統計 54,673 個 15 分鐘窗口；Liquid 交易股票數 3,014、全市場 5,644（Table 4/5）。容量以 % traded 表示（Liquid：World Model 0.35／Frozen Return 0.28／Concatenated 0.44，Table 2）。
- **數據洩漏面**：訓練資料是訓練年份的時間位移拷貝，每日隨機位移 1 到 899 秒、當日跨股票共用；head 讀 10 份、supervised 讀 38 份。作者另於 §5.1 點名 technological look-ahead bias（見 §6）。

## §4 · 代碼層

| 項目 | 狀態 |
|---|---|
| Repo | 所讀文本未見 → TBD |
| Checkpoint | 所讀文本未見釋出說明 → TBD |
| License | 論文頁標示 CC BY 4.0；代碼授權未見 → TBD |
| 複現難度 | 高：需先取得並凍結 LeJEPA 編碼器（其訓練約 10^17 FLOPs），再訓世界模型 3.8×10^17 FLOPs；十折逐年重訓、3 種子、世界模型與 frozen return 各 3 個 policy head |
| 數據可得性 | Market-1T 未見公開下載說明；EFQ 需 WRDS Intraday Indicators（毫秒 TAQ）→ TBD |
| 理論可複現性 | 高：Eq. 1-6、13-17 與 SNR 估計法（Appendix A.3）皆明寫，可在自有資料上獨立驗證「SNR regime」而非復刻績效 |

## §5 · 評測 / Benchmark

**表 A｜論文明列的兩個 baseline 與本法（淨 Sharpe，逐年 15 分鐘窗、2015–2024 十個測試年、三種子均值；來源 Table 2/Table 3）。前 SOTA 欄名沿用模板，此處填的是論文所稱的 baseline，並非文獻 SOTA。**

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---|---|---|
| Liquid stocks（vs Frozen Return 基線） | 淨 Sharpe | 6.81 | 8.55 | +1.74 |
| Liquid stocks（vs Supervised (Sharpe) 基線） | 淨 Sharpe | 7.43 | 8.55 | +1.12 |
| Full stock sample（vs Frozen Return 基線） | 淨 Sharpe | 8.71 | 11.86 | +3.15 |
| Full stock sample（vs Supervised (Sharpe) 基線） | 淨 Sharpe | 9.43 | 11.86 | +2.43 |

**表 B｜訓練算力腳印（來源 Table 3；本表不含 Δ，因兩者僅為量級對照）**

| 方法 | 訓練 FLOPs（不含共享 encoder 訓練） | 淨 Sharpe | % traded |
|---|---|---|---|
| World Model | 3.8×10^17 | 8.55 | 0.353 |
| Frozen Return | 1.2×10^18 | 6.81 | 0.285 |
| Supervised (Sharpe) | 1.4×10^18 | 7.43 | 0.211 |

**表 C｜組合層級（來源 Table 4，Liquid、2015–2024、日報酬串接十年；caption 明言此 Sharpe 與逐年 15 分鐘淨 Sharpe 不同）。MDD 未披露——原文只給 Worst day (%) 與 Worst month (%)，且兩者皆非回撤深度，故不列 MDD 列。**

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---|---|---|
| Liquid 組合（vs Frozen Return 基線） | Sharpe (daily returns) | 6.84 | 5.93 | -0.91 |
| Liquid 組合（vs Supervised (Sharpe) 基線） | Sharpe (daily returns) | 2.54 | 5.93 | +3.39 |
| Liquid 組合（vs Frozen Return 基線） | Return (% a year) | 10.49 | 14.25 | +3.76pp |
| Liquid 組合（vs Supervised (Sharpe) 基線） | Return (% a year) | 11.43 | 14.25 | +2.82pp |
| Liquid 組合（vs Frozen Return 基線） | Volatility (% a year) | 1.53 | 2.40 | +0.87pp |
| Liquid 組合（vs Supervised (Sharpe) 基線） | Volatility (% a year) | 4.50 | 2.40 | -2.10pp |
| Liquid 組合（vs Frozen Return 基線） | Six-factor α (% a year) | 8.83 | 12.59 | +3.76pp |
| Liquid 組合（vs Supervised (Sharpe) 基線） | Six-factor α (% a year) | 9.71 | 12.59 | +2.88pp |
| Liquid 組合（vs Frozen Return 基線） | Worst month (%) | -0.67 | -0.46 | +0.21pp |
| Liquid 組合（vs Supervised (Sharpe) 基線） | Worst month (%) | -7.23 | -0.46 | +6.77pp |
| Liquid 組合（vs Frozen Return 基線） | Ten best stocks (% of profit) | 6.0 | 4.2 | -1.8pp |

**哪部分是 capability。** 表 A 是**受控對比**：三個方法共用同一凍結 encoder、同一 predictor 架構、同一交易目標與同一成本模型，唯一替換的是「預測器被什麼監督」——潛空間 MSE vs 報酬 learning-to-rank vs 無預測。加上 Table 2 的拼接實驗（Liquid：World Model 8.55、Frozen Return 6.81、Concatenated 9.61，且 % traded 0.44 高於任兩者），可以支持一個較強的判斷：**潛空間預測與報酬預測捕捉的是不同特徵，前者不是後者的劣化替身**。Table 3 的消融更硬：直接拿凍結 encoder embedding 餵同一 head，最好的變體（+ mean of all earlier embeddings，38 copies）只有 3.22（Liquid），而從未預測報酬的 World Model 是 8.55——**encoder 本身不夠，優勢確實來自「從序列預測下一個 embedding」**。

**哪部分可能不是。** 三個扣分項：

1. **頻率／指標選擇**：表 C 的 Frozen Return daily-return Sharpe 6.84 **高於** World Model 5.93，而 World Model 的波動度 2.40 遠高於 1.53、最差月 -0.46 也優於 -0.67 但月勝率 92.5 低於 93.3。投資人視角與逐年 15 分鐘視角給不同勝者；本頁不認為應只引用表 A。作者對 Figure 5 的說明也坦白：目標不是打敗 S&P 500，而是報酬不依賴市場。
2. **方法之間的預算不對稱**：World Model 3.8×10^17 FLOPs、兩個 baseline 在 1.2×10^18 與 1.4×10^18——論文主張「以更少算力勝過 baseline 的最大預算」，但 Appendix A.4 自承實作對 policy learning **更保守**（head 只讀 10 份 views，而 supervised 讀 38 份）。也就是說，分層方省下的 FLOPs 有一部分是靠少看資料換的。
3. **前瞻偏差與未收斂**：§5.1 自述早期年份的高絕對 Sharpe「most likely reflect technological look-ahead bias」，且跌幅在 2021 年（ViT 於 late 2020 發表後）最明顯；Appendix A.4 指出 frozen return 的 end-of-stage SNR 在 eleven folds 中五個仍 at or above one，**可能未完全收斂**。作者據此僅提示任一 baseline 在足夠算力下可能追平或超越；所讀文本未把表 A 對 Frozen Return 的領先拆分為欠訓練所致，本頁不代為歸因。

**尚未量化的部分。** Figure 2 的 compute-Sharpe 曲線、Figure 4 的逐年 Sharpe 與 % traded、Figure 9 的 in-sample 對照、Figure 10/12 的全樣本版本，其具體數值在所讀文本中僅以圖形呈現，**數值待核**；本頁不代為內插。此外，論文未給兩兩方法 Sharpe 差的顯著性檢驗（只有組合 α 的 Newey–West t：六因子 α t 值分別為 9.4、12.3、6.1）。

## §6 · 失效與隱含假設

### 6.1 論文自述限制（可定位）

- **有限算力 vs 漸近表現（§6）**：理論與實驗都只談有限預算下的相對效率。作者明說 supervised baseline 在最大預算下「continues to improve sharply」，frozen return 的 SNR 顯示尚未收斂，故任一 baseline 在足夠算力下可能追平或超越。
- **設計空間與 compute-optimality（§6）**：架構、預測目標、訓練策略的空間遠大於所探索；共享架構利於受控比較，但各目標的最佳設計可能差異很大，因此「誰更算力有效」在更廣搜索後是否成立仍未定。
- **端到端世界模型訓練（§6）**：jointly 訓練 encoder 與 dynamics 可能更好，但 encoder 同時定義預測目標，模型可以靠丟掉「難預測但對交易有用」的資訊來降低 loss；其實驗觀察是聯合訓練偏向 persistent features（spread、volatility）而犧牲價格變動資訊。
- **因果不可分解（§5.1）**：逐年衰退的兩個解釋（2014 選定超參隨市場演化失配 vs 技術進步與市場效率上升）作者明說「cannot disentangle」。
- **理論準則的邊界（§3）**：local criterion「is not a bound on policy error, convergence time, or out-of-sample Sharpe」，且不捕捉預測表徵改善如何影響決策品質與泛化；重複 epoch 只提供經驗目標的額外梯度評估，不是額外獨立市場觀測。
- **交易外生性假設（§3）**：$p(Y\mid X,w)=p(Y\mid X)$，即交易付成本但不改變未來市場分布；預測器因此不做 action-conditioned。
- **未收斂（Appendix A.4）**：frozen return 的 end-of-stage SNR 在 eleven folds 中五個 at or above one。
- **batch 目標偏誤（§3、Figure 6）**：nonseparable 目標下 mini-batch Sharpe ≠ population Sharpe，且小 batch 會高估 Sharpe 幅度（原文 Fig. 6 caption 稱 one-day batch 約報告 population 水印的 1.4 倍（無成本）與 1.7 to 1.9 倍（含成本））。

### 6.2 本頁推斷的隱含假設（非作者斷言）

1. **regime 依賴**（推斷）：超參在 2014 一次選定後跨十折固定，若市場微結構改變（價差、tick、MSG 下單規則），最優 α* 的輸入 $c_h/c_f$、$S_f/S_h$ 也會漂移；Eq. 4 是一次性快照，不是隨 regime 更新的控制律。
2. **容量**（推斷）：% traded 0.35 對比 supervised 0.211 意味策略在高參與率下運作，而成本只收 quoted spread 的 EFQ 分文；當部位規模大到自己的成交推寬價差時，成本模型會低估負擔——所讀文本未見市場衝擊或規模彈性的實證，屬待驗證風險。
3. **成本模型的樂觀面**（推斷）：EFQ 是該股當日成交實際支付比例，屬事後實現量；用事後 EFQ 對進出各收一次比用事前估計更接近實現值，但也依賴「該股當日成交特徵在 15 分鐘前可知」的隱含假設。原文說 EFQ 從不進模型輸入，這是好事，但收費與評分皆用同一實現量，仍帶事後資訊。
4. **樣本選擇與倖存者**（推斷，且不作斷言）：所讀文本描述的是「listed on NYSE, NYSE American, and Nasdaq」的 common stocks 與逐年前五訓練年協議，但**未見**退市股票處理、指數成分重構、或股票池逐年維護的明文；此處標「所讀文本未見，待核」，不因此推論存在倖存者偏差。
5. **多頭市場依賴**（推斷）：§5 自述 World Model 的波動主要來自 March 2020 三次單日 2.5–3.4% 的漲幅；2021 後成長趨平。若樣本外止於 2024，任何關於「regime 中立」的主張都是外推。
6. **凍結 encoder 是可移植性檸檬**（推斷）：凍結換來梯度 SNR 與穩定性，代價是整个流水線綁在一個前作的表徵上；若該表徵在某資產類別失衡，Eq. 5 中 $S_f$ 會下降，正是 §2.5 步驟 5 所列的失效模式。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Frozen Return（本文基線） | 同樣「先預測後決策」，但預測目標是報酬（learning-to-rank softplus）而非潛空間 embedding | 未見（TBD） | 表 A 遜於本法；但表 C 的 daily-return Sharpe 6.84 高於本法 5.93，並列為選模型證據 |
| Supervised (Sharpe) | 端到端把 Transformer 輸出直接接 trade head、只被 Sharpe 目標訓練 | 未見（TBD） | 在最大預算下仍 sharp 改善（§6）；尾部明顯更寬（Worst month -7.23 vs 本法 -0.46；Ten best stocks 25.8 vs 4.2） |
| Merchant et al. (2026) 表徵（無 dynamics） | 只有凍結 encoder embedding，不做序列預測 | 同前作（TBD） | Table 3 最佳變體 3.22，遠低於 8.55；作者稱「encoder alone is therefore not enough」 |
| DINO-WM / V-JEPA 2 | 同為「在凍結預訓練表徵上學 dynamics」，但任務未知、以 planning 重用為動機 | 未見（TBD） | 本文立場相反：任務已知、監督充足，head 學在預測器輸出上而非用它模擬假設動作 |
| Dreamer / MuZero | 學 dynamics 以推理動作後果 | 未見（TBD） | 本文假設 $p(Y\mid X,w)=p(Y\mid X)$，交易無影響力，故 object 不同 |
| Moody & Saffell (2001) / Zhang et al. (2020) | 直接優化風險調整績效、不做預測階段 | 未見（TBD） | 本文的對照組血統；差異在於監督訊噪與梯度估計的算力經濟學 |

🎤 **Interview Tip**

- **正確答**：「它的主張是 compute-allocation，不是 representation superiority。Eq. 5 在 $S_h=S_s$ 下仍可小於一；實驗真正隔離的是『預測器的監督目標』，因為 encoder、架構、目標、成本模型全鎖死的。實證上 Figure 3 顯示 $S_f$ 高於 $S_s$、而 $S_h$ 並未穩定高於 $S_s$，這正是理論預測的 regime。風險是 local criterion 不管泛化，且兩個 baseline 在最大預算下都還未收斂。」
- **錯答（會被釘）**：「世界模型因為能理解市場dynamics所以 Sharpe 更高」——論文從未給機制證明，§3 明說準則不捕捉表徵改善如何影響決策品質；「Frozen Return 完敗」——表 C 的 6.84 比 5.93 高，且它未收斂；「8.55 是絕對常態」——它與 daily-return Sharpe 5.93 是兩個不同量，不可互換；「成本已完整計入」——只有 quote spread × EFQ 的區間成本。

### 7.1 可證偽預測（帶日期）

1. **2027-06 前**：若作者或第三方把 Supervised (Sharpe) 的預算推到超過 1.4×10^18 並繪製 compute 曲線（依 §6 自述其仍在 sharp 改善），**預期出現交叉或差距顯著收窄**；若曲線在超出現有最大預算後仍平台且落後，則「優勢僅為有限算力現象」的自我陳述被部分否證。目前圖形數值待核，故本預測為本頁推斷。
2. **2027-12 前**：若把 policy head 的 SNR（$S_h$）用更乾淨的成本／batch 估計提高到接近甚至超過 $S_s$，依 Eq. 4 應觀察到第一階段份額 $\alpha^*$ **上升**；依 Eq. 6，$N_h^*/N_f^*$ **下降**（head 相對評估次數下降）。若不同，則 Eq. 4 的固定統計假設在真實 pipeline 中不成立（Appendix A.2 已預告）。
3. **2027-12 前**：把同一流水線搬到日頻或不同資產類別（其中 $c_h/c_f$ 或 $S_f/S_h$ 結構改變）時，本法相對 baseline 的差距應縮小或反轉；這是本文框架的自殺預測。
4. **2027-12 前**：若解凍 encoder 並 jointly 訓練（§6 明列方向），預期表徵向 spread/volatility 傾斜、交易參與與價格變動資訊下降——可由特徵重要性或 price-change 預測力檢驗。

## §8 · For the Reader

- **因子研究員**：把 Eq. 5 當體檢表而不是配方。先在自有資料上估 $S_f$、$S_s$、$c_h/c_s$（Appendix A.3 已給估法），若 $S_h$ 沒輸、$c_h/c_s$ 夠小，分層就有機會；不要先抄三階段架構。另外，Table 2 的拼接結果比榜首名次更有用：潛空間預測與報酬預測捕到不同特徵，兩種表徵並存是有價值的方向。
- **高頻執行**：本文的成本是 quote spread × 事後 EFQ、進場延遲 10 秒、15 分鐘平倉、以市場 ETF 對沖。若你的執行環境衝擊不可忽略、或 taker 手續費非價差函數，Table B 的 % traded 0.353 帶來的容量折損會直接吞掉優勢；把 §6.2 的成本與容量假設列為你的第一道檢查。
- **組合配置**：看表 C 而不是表 A。daily-return Sharpe、Volatility、Worst month、Ten best stocks 的分布顯示 World Model 更穩、Supervised 尾部更寬；但別忽略 §5 自述 2020 年 3 月三次 2.5–3.4% 日漲貢獻了大部分波動，以及 2021 後的成長平坦。
- **RL / 表徵學習研究者**：這是一個反主流設定——任務已知、監督充足、動作無影響，世界模型仍然勝出。真正可帶走的是「把低 SNR 任務監督下放到小模型」的算力核算，以及 §6 指出的一條開放難題：如何寫出「能區分不可預測雜訊與經濟有用變異」的預測目標。
- **研究學生**：讀 §3 與 Appendix A.1-A.3 而非 §5；這段推導把「warm-start 沒用怎麼辦」翻譯成「何時驗證集不值得花算力」，是很好的「把工程直覺寫成可證明條件」的範本，同時也是一個警示：local 準則與樣本外績效之間的缺口，作者自己都不敢填。
- **LLM-agent / 系統工程**：三階段全凍結 + 每階段固定診斷點設計，本質上是一個版本化數據流；若要上線，注意 §5 的 staleness（Figure 8 顯示不重訓時 Performance 顯著衰退，而 direct supervision 反而撐更久），重訓排程與版本鎖定比模型選擇更決定生死。

## References

- 原論文：Merchant, H., Levy, B., & Balestriero, R. (2026). *Learning to Trade Efficiently with Financial World Models*. arXiv:2612.41421 — https://arxiv.org/abs/2612.41421v1
- 表徵前作（Stage 1 來源）：Merchant et al. (2026), *Towards Financial World Modeling*, NeurIPS — 見原文 References
- LeJEPA：Balestriero & LeCun (2025), *LeJEPA: provable and scalable self-supervised learning without the heuristics*, arXiv:2511.08544
- JEPA 系譜：Assran et al. (2023), arXiv:2301.08243；Assran et al. (2025), *V-JEPA 2*, arXiv:2506.09985；Zhou et al. (2025), *DINO-WM*, arXiv:2411.04983
- 直接強化學習交易：Moody & Saffell (2001), *Learning to trade via direct reinforcement*；Zhang, Zohren & Roberts (2020), *Deep learning for portfolio optimization*
- 決策導向學習對照：Donti et al. (2019), arXiv:1703.04529；Elmachtoub & Grigas (2020), arXiv:1710.08005；Elmachtoub et al. (2025), arXiv:2304.06833
- 成本模型 EFQ：Levy (2022), *Price improvement and payment for order flow*（資料來源 WRDS Intraday Indicators／毫秒 TAQ）
- 世界模型背景：Ha & Schmidhuber (2018)；Hafner et al. (2020), *Dreamer*；Schrittwieser et al. (2020), *MuZero*；LeCun (2022)
- 待核項：Figure 2/4/5/7/8/9/10/12/13/15 之具體數值；代碼、checkpoint 與授權狀態（所讀文本未見）