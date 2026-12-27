<!-- ontology-5axis data=量价表格 horizon=日频波段 paradigm=监督回归 alpha=风险择时 autonomy=人机协同可解释 -->

# d^E 解構（d^E）

> **來源發布**：2026-12-23 · （無 venue） · arXiv [2612.38230](https://arxiv.org/abs/2612.38230)
> **arXiv 原文**：[Testing High-Dimensional Forecasts against Autoregressive Benchmarks](https://arxiv.org/abs/2612.38230v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：五軸落點在「量價表格／日頻波段／監督回歸／風險擇時／人機協同可解釋」。它解掉的 prior gap 是：在 AR/HAR benchmark 下，高維增量的 out-of-sample 檢定會被 estimation-noise credit 誤置中，從而把「帶有 HAR 未用信息」的特徵判成無用。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `日频波段` | `监督回归` | `风险择时` | `人机协同可解释` |

**Status:** v0.5 — 基於arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** ① 提出修正型 forecast-encompassing 統計量 d^E，處理 HAR/AR benchmark 下高維增量預測的樣本外檢定偏誤；② 核心 trick 是對 GARCH-t 遞迴的 standardised shocks 做分部積分（Stein kernel τ(x)=1+(x²−1)/(ν−1)），得到條件均值為零的涵蓋統計量，而不是對 innovations 本身積分；③ 這在「風險擇時 + 可解釋協同」軸上關鍵，因為它把「特徵是否帶 HAR 未用信息」與「擴大模型是否預測更準」拆開，兩者在實證上可以反號；④ 關鍵實證：S&P 500 ETF 日度已實現變異數、隱含變異數 P=5,z̃=1 時 d^E 的 t 為 6.75，而 ΔMSE 為 21.53（擴大模型更差）、d^τ 的 t 為 −1.52；Clark–West 的 t 為 9.15，但其 null 是 equal population accuracy，不能與 d^E 共用 sharp-null 量綱。

**X-Ray.** 它坐在五軸的「量價表格／日頻波段／監督回歸／風險擇時／可解釋協同」格，不是新 alpha，而是 nested model comparison 的推論地基。舊坑很具體：companion paper 的固定權重 credit σ²‖a‖² 只在權重給定設計時精確；HAR 把目標對自身落後值回歸，權重 a 因此是它所乘新息的函數，credit 失效。本文以 standardised shocks 做分部積分，精確補上 divergence 與 trace，得到每個 origin 條件均值為零的 d^E。它的 envelope 也明確：精確置中只在 sharp null；離 null 後均值是 encompassing covariance 減 signal–noise interaction，不能讀成 accuracy gain；penalty 必須事先固定；score 的動差條件仍是假設。對量化讀者的意義是：這是「別用 MSPE 差判特徵好壞」的正式版本，也提醒同一資料上「有信息」與「預測更準」可以反向。

## §1 · 架構 / Core Mechanism

### 1.1 · 三大改動 vs 前作

| 維度 | 前作／既有做法 | 本文 d^E |
|---|---|---|
| 權重假設 | 權重 a、q 給定 design；companion paper 在此設定檢定 accuracy null | 權重為 E 的函數，顯式引入 J_a=∂a/∂E、J_q=∂q/∂E 與 divergence/trace 修正 |
| 噪聲與波動結構 | Gaussian、固定變異數下的 Stein 恆等式 | 以 standardised shocks u 為積分變數；heavy-tailed Student kernel；GARCH feedback Γ |
| 統計量形式 | 平方誤差差含 noise credit；d^τ 保留 mean-zero noise penalty N | encompassing 形式 d^E 直接去掉 N，只留下 covariance 修正項 |
| 推論 | 點態或 estimation error 消失下的極限 | 每個 origin 精確置中 → expanding pilot → 在 GARCH-t class 上均勻漸近常態 |

### 1.2 · ⚡ Eureka

不變數是 E→u 的三角映射：ε_t=σ_t u_t，且 σ_t 只依賴 u_1,…,u_{t-1}。對 E 做分部積分會撞上「變異數自己依賴過去衝擊」；改對 u 做就乾淨，代價是多出兩個 Jacobian 與一個 Stein kernel 權重。kernel 的導數在二階恆等式裡互相抵消，所以任何可微 kernel 都行，(4) 式的二次式只為動差界。一句話：把「credit 該給多少」從假設 σ²‖a‖² 換成由資料與 ν 算出的封閉解。

### 1.3 · 信息流 ASCII

過去資料（pilot，R_t 日，遞增）
      │ OLS：β̂（HAR）、response r̂_p；Gaussian QMLE：GARCH(1,1)；Student-t MLE：ν̂
      │ θ̂_t 對該 origin 的 F_0 可測
      ▼
窗口 T 日 ──► a, q（ridge on benchmark residuals）、σ_s²、u_s、Γ
      │
      ├─► J_a, J_q（封閉解，Toeplitz 響應）；J^u_f = D_σ J_f Λ + diag(f) Γ
      ├─► τ(u_s)=1+(u_s²−1)/(ν−1)，D_τ=diag{τ(u_s)}
      ▼
tr(D_τ J^u_q)、tr(D_τ J^u_a) ──► 中心化預測 ŷ_1^τ、ŷ_2^τ
      ▼
d_t^E = 2(y_{T+1}−ŷ_1^τ)(ŷ_2^τ−ŷ_1^τ) + 2Σ τ_t σ_t² q_t a_t + 2tr(D_τJ^u_qD_τJ^u_a)
      ▼ n 個 origins 平均
calendar-time 級數 w_i（含 pilot 影響 ζ̂_s 與 Ĝ）
      ▼
V̂ = Bartlett(b_n=2T) ──► sqrt(n)·d̄/V̂^{1/2} 對 1.645（單尾 5%）

## §2 · 數學層

📌 **Napkin Formula**

- Stein kernel：τ(x)=1+(x²−1)/(ν−1)（standardised t_ν；(4)）。
- 標準化衝擊下的二階恆等式（Lemma 1）：
  E[(E′f−tr(D_τJ^u_f))(E′g−tr(D_τJ^u_g))] = E[f′D_τD_σ²g] + E tr(D_τJ^u_fD_τJ^u_g)
  其中 J^u_f = D_σ J_f Λ + diag(f)Γ。
- 主統計量 (6)：d^E = 2(y_{T+1}−ŷ_1^τ)(ŷ_2^τ−ŷ_1^τ) + 2Σ_t τ_tσ_t²q_ta_t + 2tr(D_τJ^u_qD_τJ^u_a)。

直覺：第一項是 benchmark 誤差乘上增量預測；後兩項不是修飾而是補償，因為權重對自身新息的依賴會讓乘積的條件均值不為零。負載模型是 GARCH(1,1)-t：σ_t²=ω+(αu_{t-1}²+β)σ_{t-1}²，u_t 為 standardised Student t_ν。

複雜度／訓練細節：每 origin 的 Γ 由 GARCH 參數上的遞迴取得，O(T²)；Jacobian 之 trace 成本 O(T²(k_f+P_f)(k+P))。無梯度下降、無 checkpoint 訓練：benchmark 與 response 用 OLS、GARCH 用 Gaussian QMLE、ν 用 Student-t MLE，皆在窗口之前的 pilot 上估；penalty z=z̃P/T、z̃ 事先固定；bandwidth b_n=2T。

## §2.5 · 帶數字走一遍（Worked Example）

> **以下全為示意／假設玩具設定，不是論文實證結果。** 用意是把 Lemma 1 的第二個恆等式手算一次；論文真實數字一律見 §5。

1. **假設**：T=2 的窗口、σ_1=σ_2=1、τ≡1（Gaussian、無反饋 Γ=0，故 Λ=σI、J^u_f=J_f）、benchmark 僅截距；特徵令權重 a(E)=(ε_1,0)′，q(E)=0。
2. **增量預測**：a′E=ε_1·ε_1=ε_1²。
3. **未修正 credit 的錯**：σ²‖a‖²=ε_1²，但 E[a′E]=E[ε_1²]=1≠0。Stein 第一恆等式正好說 E[E′f]=σ²E div f=1。
4. **中心化**：V_a=a′E−tr(D_τJ^u_a)=ε_1²−1，條件均值為 0；這就是 d^E 中的 divergence 修正。
5. **補齊變異數**：E[V_a²]=E[(ε_1²−1)²]=2；以 (f,g)=(a,a) 套 Lemma 1 第二式得 E[‖a‖²]+tr(J_a²)=1+1=2，兩邊相等。
6. **結論**：trace 修正項不是可有可無；少了它，E[(a′E)²] 會被低估，也就是 credit 該補的那塊在固定權重假設下被系統性漏掉。

## §3 · 數據層

| 項目 | 內容（原文 §6.1） |
|---|---|
| 主資料 | SPDR S&P 500 ETF 日度已實現變異數，Risk Lab（Dacheng Xiu）維護；五分鐘 subsampled、trades 構建的測度 |
| 樣本 | 7,711 trading days，2 January 1996 至 9 October 2026 |
| 頻率／目標 | 日頻；target 為次日 log realised variance |
| Benchmark | Corsi (2009) HAR：截距 + y_{t−1} + \bar{y}_{t−5:t−1} + \bar{y}_{t−22:t−1}，窗口內 OLS |
| 特徵組 | ① 自有滯後 lags 2 到 P+1，P=25 及 P∈{9,49,99}；② 另外五個 Risk Lab 同日變異數估計器各 lags 1–5（P=25）；③ log squared VIX lags 1–5（P=5；CBOE daily close、FRED series VIXCLS 對齊到 Risk Lab 交易日） |
| 前處理規則 | 當 Risk Lab QMLE 標準誤大於估計值十倍、且其對數距當日四個 subsampled 測度中位數超過 2 時視為缺失並前值遞補；該規則改動 trades 序列 4 天、quotes 序列 7 天，其中除一天外都在 1996 與 1997 |
| 窗口／滾動 | T=250，逐日滾動；特徵以窗口內動差標準化後對 HAR 殘差做 ridge；z=z̃P/T，z̃∈{0.1,1,10} 事先固定 |
| 樣本外／pilot | recursive pilot 自首個窗口前 800 日起；約 6,600 個 forecasts，April 2000 至 October 2026，π≈8；Student 自由度約 10 |
| 容量／成本假設 | 所讀文本未見任何交易成本、換手或容量假設：全文是統計檢定，目標是已實現變異數預測而非可交易 P&L |

## §4 · 代碼層

| 項目 | 內容 |
|---|---|
| Repo | https://github.com/hfallahgoul/ar-benchmark-forecast-tests（原文 §Supplementary materials 稱可重現所有表圖並附資料取得說明） |
| Checkpoint | 不適用／所讀文本未見（方法為統計檢定，無學習權重） |
| License | arXiv 頁面標示 CC BY-NC-SA 4.0；repo 授權 TBD（所讀文本未見） |
| 複現難度 | 中高：需自實作 J_a、J_q、J^u、Γ 與 calendar-time 級數 w_i；封閉解在 Lemma S.11／S.12，工程量大；實際秒數 TBD |
| 數據可得性 | Risk Lab 公開（原文致謝）；VIXCLS 來自 FRED；對齊與前值遞補規則 §6.1 有明文 |
| 依賴風險 | GARCH(1,1) 之 Gaussian QMLE、ν 之 Student-t MLE 需自行實作；ν̄ 具體數值未披露（TBD） |

## §5 · 評測 / Benchmark

> 原文未稱任何既有檢定為 SOTA；下表沿用模板欄名。Clark–West 與 d^E 的 null 不同，故拆成不同 Metric 列，且不互相計算 Δ；d^τ 是同篇平方誤差形式，d^NC 是固定權重 credit 對照。不同 null 的 t 統計量不可共用 sharp-null 量綱。

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---|---|---|
| S&P 500 ETF 日度 log RV；隱含變異數，P=5, z̃=1 | d^E t（sharp null of no incremental signal；5% critical value 1.645） | 未披露 | 6.75 | — |
| S&P 500 ETF 日度 log RV；隱含變異數，P=5, z̃=1 | Clark–West t（equal population accuracy null） | 9.15 | 未披露 | — |
| S&P 500 ETF 日度 log RV；隱含變異數，P=5, z̃=1 | d^τ t（同篇平方誤差形式；同 sharp null） | 未披露 | −1.52 | — |
| S&P 500 ETF 日度 log RV；隱含變異數，P=5, z̃=1 | ΔMSE (%)（擴大模型相對 HAR；正=更差） | 未披露 | 21.53 | — |
| S&P 500 ETF 日度 log RV；五個其他 Risk Lab 估計器，P=25, z̃=1 | d^E t（sharp null） | 未披露 | 0.46 | — |
| S&P 500 ETF 日度 log RV；五個其他 Risk Lab 估計器，P=25, z̃=1 | Clark–West t（equal population accuracy null） | 2.89 | 未披露 | — |
| S&P 500 ETF 日度 log RV；自有滯後，P=99, z̃=1 | d^E t（sharp null） | 未披露 | −1.25 | — |
| S&P 500 ETF 日度 log RV；自有滯後，P=99, z̃=1 | d^NC t（固定權重 credit，Newey–West） | −3.11 | 未披露 | — |
| 校準 GARCH-t 模擬；Estimators 設計（T=250，約 6,600 origins，200 replications） | 單尾 size 拒絕率 (%)，名目 5%（前SOTA 欄：d^NC, Newey–West；本方法欄：d^E） | 19.0 | 4.0 | −15.0pp |
| 校準 GARCH-t 模擬；Estimators 設計，λ=0.40 | 單尾 power，5% level（拒絕率；前SOTA 欄：同篇 d^τ，非 SOTA；本方法欄：d^E） | 0.00 | 1.00 | +1.00 |

**解讀。** 隱含變異數組是本方法的核心展示：z̃=0.1／1／10 下 d^E 的 t 為 6.98、6.75、6.00，對照校準 null 的 95% 分位數 1.60；同組 d^τ 的 t 為 −1.66、−1.52、−1.01，ΔMSE 為 25.65、21.53、6.41（擴大模型更差），Clark–West 的 t 為 9.63、9.15、7.89。這不是矛盾：encompassing covariance 為正，但 ridge 在 250 日上擬合的 noise penalty 更大；原文指向 2008 秋與 2020 年三月的跳升。這正是 Corollary 2 的配置。Clark–West 的 9.15 屬於 equal population accuracy null，不能拿來與 d^E 的 6.75 相減當成改善量。

五個其他 Risk Lab 估計器上，d^E 的 t 為 0.06 到 0.92 不拒絕，Clark–West 為 2.58 到 3.17 拒絕。原文把差異定位在修正項本身（z̃=1 時資料上均值 0.017，對照校準設計 0.0001、標準差 0.003、最大 0.011）。可能的干擾源（response 投影設定誤差）被 §5.5 的模擬設計壓到修正項低於 0.009；所讀文本未見其他已排除的解釋。

自有滯後方面，修正統計量都不拒絕，d^E 的 t 落在 −1.25 到 1.13；只有 d^NC 在 P=99 拒絕（−3.11），而其校準 null 均值為 −2.37，這是 Proposition 1 的偏誤而非證據。過擬合／數據泄漏風險評估（本頁推斷）：特徵全部至少落後一期，penalty 與窗口事先固定，pilot 嚴格在窗口之前，泄漏面確實被設計壓住；但 Table 5 共十二組比較，所讀文本未見多重比較調整。null 也是聯合的（HAR 條件均值正確設定 + 無增量信息），d^E 不區分兩者；自有滯後到 99 期都不拒絕只對前者提供間接證據。**成本未計**：全文無交易成本、無換手；從「日度 RV 的信息增量」到可交易 alpha 的橋樑，本頁判為未驗證。

## §6 · 失效與隱含假設

### 6.1 · 論文自述限制

| 限制 | 原文位置 |
|---|---|
| 只檢定 sharp null；離 null 後修正後差分混合 encompassing covariance 與 signal–noise interaction，只有在 predictors span the signal 時才能移除 | §7 Conclusion；§4.2、§S5（Proposition S.4、S.5） |
| penalty 必須事先固定；窗內調參（含 CV）會引入權重的額外新息依賴，超出現有理論覆蓋 | §7 Conclusion；§6.1 |
| score 的 2+δ 動差條件是假設（Assumption 4(ii)）；Lemma S.5 顯示需要超過 eight moments of the shocks，且 reduction to primitives 未完成（§S2.5 明說兩個 bound 留白） | §7 Conclusion；§4.1；§S2.5 |
| null 是聯合的（HAR 正確設定 + 增量無信息），檢定不區分兩者 | §6.1 |
| 極限固定窗口長度 T 與特徵數 P；讓 T 或 P 隨 n 成長需要 Assumption 4 未提供的維度一致界 | §4.1 |
| block bootstrap 需要 ν>24+4δ，落在 class 之外，故實務上不用 | §4.1；§S6 |
| 修正用的 response 線性投影（Assumption 3(iv)）在資料中不成立（誤差落後二階 t 在 8 到 26、對目標平方新息 t 到 5.2；log squared VIX 為 |t| 3.2 到 14.7）；校準設計中 d^E 仍近名目水準，但精確置中在真實 DGP 下不再保證 | §5.5 |
| 兩成分 GARCH（Engle and Lee, 1999）對 HAR 殘差提升 log-likelihood 為 18、標準化殘差偏態 0.40（標準誤 0.03）、峰度 4.1 → 真實波動遞迴與衝擊對稱性都在 GARCH(1,1)-t class 之外 | §5.5 |
| 資料前處理規則（前值遞補）改動 trades 4 天、quotes 7 天 | §6.1 |

### 6.2 · 推斷的隱含假設（明標本頁推斷）

1. **Regime 依賴**：結論建立在 1996–2026 全樣本平穩性與 GARCH(1,1)-t 遞迴上。原文自己指出 noise penalty 集中在 2008 秋與 2020 年三月的少數跳升；換 regime 或換波動遞迴（兩成分、偏態、無密度殘差）時精確置中只對「程序所估的那個遞迴」成立。→ 限制：跨 regime 的穩健性未經檢定。
2. **容量／成本**：全頁為統計推論，無執行面。本頁推斷：即使 d^E 拒絕，也不構成可實現策略的充分條件；反之 d^τ 非正也不構成「無信息」的證據。
3. **數據泄漏**：lag≥1 與 pilot 先行是結構性防護，但假設特徵本身的「發布延遲」與資料廠商的時間戳一致——這是任何使用 Risk Lab 與 VIX 序列的研究共同的隱含假設（本頁推斷）。
4. **Survivorship／單一資產**：目標是 SPDR S&P 500 ETF，全程存續、單一市場、單一資料源；ETF 本身不構成生存者偏差的明顯來源，但把結論外推到個股或新興市場屬未驗證（本頁推斷）。輔助資料缺失（4 天／7 天）不是生存者偏差。
5. **多重比較**：所讀文本未見對十二組比較的 family-wise 調整；「隱含變異數拒絕」是其中最強的結果，但家族整體的錯誤率未報（本頁標記）。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Clark and West (2007) | 檢定 equal population accuracy；不含 weights–innovations 依賴的 Stein 修正 | 公開文獻 | 業界標準；本文定位為檢定不同 null |
| d^NC（Fallahgoul, 2026 companion） | 固定權重 credit σ²‖a‖²；僅對外生特徵／無落後目標 bench 精確 | Working paper | 本文顯示其在 AR bench 下偏誤 |
| Harvey, Leybourne and Newbold (1998) | encompassing 統計量 e_1(e_1−e_2)；Gaussian、固定權重下 d^E 為其兩倍 | 公開文獻 | 本文是其在 GARCH-t、dependent weights 下的推廣 |
| d^τ（本文另一形式） | 同一置中、多一個 mean-zero noise penalty N | 同篇論文 | 資料上耗長跑變異數；本文建議用 d^E |
| Clark and McCracken (2001, 2015) | 嵌套比較、估計誤差消失下的非標準極限；power 優勢由模擬發現 | 公開文獻 | 本文以 Proposition 2／Corollary 2 給出解析帳 |
| Giacomini and White (2006) | 把 null 改寫成關於 forecasting method | 公開文獻 | 檢定對象不同（條件預測能力） |
| Escanciano and Parra (2026) | ML 方法下的預測能力推論，需 zero-mean score／估計風險可忽略 | 公開文獻 | 本文設定恰好相反：估計誤差不消失、score 非 martingale difference |
| Bellec and Zhang (2021) | 二階 Stein／SURE 需獨立 Gaussian 噪聲 | 公開文獻 | 本文把 kernel 形式搬進波動反饋窗口 |
| Fathi et al. (2022) | 以一階 Stein kernel 推廣至非 Gaussian 噪聲 | 公開文獻 | 未處理 GARCH feedback 與 autoregressive weights；本文的 Lemma 1 針對此點 |

🎤 **Interview Tip**

- **問：d^E 顯著，能否說「加大模型預測更準」？** 正確答：不能。d^E 的 drift 是 encompassing covariance 減 signal–noise interaction，不是 accuracy gain；原文實證裡隱含變異數組 d^E 的 t 為 6.75，同組 d^τ 為 −1.52、ΔMSE 為 21.53（模型更差）。錯答：把拒絕讀成 MSE 顯著改善，或進一步讀成可交易 alpha。
- **問：Clark–West 和 d^E 差在哪？** 正確答：只差 Stein 修正項（divergence、trace、cross-credit），但足以反轉結論：其他五個估計器組，Clark–West 為 2.58 到 3.17 拒絕，d^E 為 0.06 到 0.92 不拒絕；資料上修正項均值 0.017 對照校準 null 的 0.0001。錯答：說前者是後者的「近似」或「檢定力較低版本」，或把不同 null 的 t 直接相減。
- **問：為什麼不對 innovations E 做 Stein 積分？** 正確答：GARCH 下 E 的新息互相依賴（σ_t 依賴 u_1,…,u_{t-1}），變異數回應過去衝擊；改對標準化衝擊 u 積分才可用獨立性，代價是 Λ 與 Γ 兩個 Jacobian。錯答：說「E 不是 Gaussian 所以不能用 Stein」——重尾只是第一層障礙，kernel 可修；真正第二層障礙是波動反饋。

### 7.1 · 可證偽預測（本頁推斷，帶日期，非論文數據）

- 至 **2027-06-30** 前：若有人把 ridge penalty 在窗內用 CV 選（打破「事先固定」），本頁預測 d^E 的 size 會明顯偏離名目水準，且偏離幅度隨 P/T 增大。
- 至 **2027-06-30** 前：若把 d^E 移植到 EGARCH 或非 Student kernel 而未重算 kernel 與 Γ，本頁預測拒絕率會系統性偏離名目水準（Lemma 1 的 kernel 條件是結構性的，不是調參）。
- 至 **2027-12-31** 前：若同一套建構放到個股或非美股日度 RV，本頁預測「同日多個估計器無增量信息」的結果未必複製（目前只有 SPDR S&P 500 ETF 一組樣本）。

## §8 · For the Reader

- **因子研究員**：把 d^E 當成「特徵集篩選的最後一關」。它與 MSE 差可以反號，所以流程上應先問信息增量、再問淨 accuracy；同時記得 null 是聯合的，拒絕後仍需自己排除 HAR 設定誤差。
- **高頻執行／microstructure**：五個同日估計器的案例（P=25，d^E 不拒絕）對你的意義是：多測度同日變異數彼此高度冗餘，HAR 已吸收；別指望把 5 分鐘／15 分鐘、trades／quotes 全塞進去會生出 alpha。此結論僅覆蓋日度 RV 目標與所讀樣本。
- **組合配置／風險擇時**：d^E 拒絕隱含變異數那組，是「風險擇時可用信息」的統計許可，不是倉位規則。d^τ 為負提醒你：任何以平方誤差選模型的流程會把 VIX² 這類特徵砍掉。
- **RL 策略／LLM-agent**：這套檢定的價值在於可作為 reward 設計前的診斷層——先確認特徵對 AR/HAR 有無增量信息，再決定是否投入學習；同時注意 penalty 事先固定這條排除了「讓 agent 自動調參」的空間。
- **研究學生／方法論讀者**：這是「一個推論漏洞如何反轉實證結論」的教科書案例。值得照抄的寫作範式：把公分母（sharp null）講清楚、把修正量與 null 變異數並列報（0.017 對 0.0001）、把 misspecification 設計單獨做一張表。

## References

- Fallahgoul, H. (2026). *Testing High-Dimensional Forecasts against Autoregressive Benchmarks.* arXiv:2612.38230v1 [econ.EM], 23 Dec 2026. https://arxiv.org/abs/2612.38230v1 ／ 代碼 https://github.com/hfallahgoul/ar-benchmark-forecast-tests
- Fallahgoul, H. (2026). *Noise-corrected tests for high-dimensional forecasting models.* Working paper, Monash University.（companion paper，d^NC 的來源）
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *J. Financial Econometrics.*（HAR benchmark）
- Clark, T. E. and West, K. D. (2006, 2007).（平方誤差差與其近似常態調整）
- Harvey, D. I., Leybourne, S. J. and Newbold, P. (1998).（forecast encompassing）
- Clark, T. E. and McCracken, M. W. (2001, 2015).（嵌套比較的模擬與極限）
- West, K. D. (1996).（recursive 估計對 out-of-sample 統計量的影響）
- Stein, C. M. (1981)；Bellec, P. C. and Zhang, C.-H. (2021)；Fathi, M. et al. (2022).（Stein 恆等式／second-order SURE／Stein kernel）
- Giacomini, R. and White, H. (2006)；Escanciano, J. C. and Parra, R. (2026)；Hansen, P. R. and Timmermann, A. (2015)；Calhoun, G. (2014).（預測能力推論的相關文獻）
- Andrews, D. W. K. and Cheng, X. (2012)；Andrews, D. W. K., Cheng, X. and Guggenberger, P. (2020).（弱識別與均勻推論）
- Engle, R. F. and Lee, G. G. J. (1999).（兩成分 GARCH，§5.5 誤設設計）
- Da, R. and Xiu, D. (2021)；Xiu, D. (2010).（Risk Lab 資料與 QMLE 測度）
- 來源鏈接：https://arxiv.org/abs/2612.38230v1 。圖片／附件（Figure 1、Figure 2、Table S.1–S.3 之細節）本次輸入未提取，相關細節待核。