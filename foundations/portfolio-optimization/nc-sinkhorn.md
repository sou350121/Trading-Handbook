<!-- ontology-5axis data=量价表格 horizon=中长周期 paradigm=监督回归 alpha=组合执行优化 autonomy=全自动黑盒 -->

# NC-Sinkhorn 解構（NC-Sinkhorn）

> **來源發布**：2026-12-23 · （無 venue） · arXiv [2612.40052](https://arxiv.org/abs/2612.40052)
> **arXiv 原文**：[Non-Conservative Sinkhorn: Optimal Transport with Dissipation](https://arxiv.org/abs/2612.40052v1)　·　_本頁依據已取得的 arXiv 可讀全文文本；圖片／附件未核_
> **核心定位**：作者宣稱的首個可擴展 NC-OT（邊相關質量耗散）Sinkhorn 型求解器，落點最貼「組合執行優化／全自動黑盒」；補的 prior gap 是 Kováčová et al. (2025) 只證存在性／強對偶、沒有算法，且既有 U-OT / partial transport 都不編碼「哪條邊漏」。

**五軸座標**

| 數據模態 | 時間尺度 | 學習範式 | Alpha機制 | 人機協作 |
|:-:|:-:|:-:|:-:|:-:|
| `量价表格` | `中长周期` | `监督回归` | `组合执行优化` | `全自动黑盒` |

**Status:** v0.5 — 基於 arXiv 原文（有原文則以原文為準）。細節待升 v1。
**TL;DR:** ①對 Sinkhorn 型 OT 加上邊相關保留圖 m_ij≤1、維持**硬**邊際但總保留質量 S 內生，做成首個可擴展 NC-OT 求解器；②關鍵 trick 是辨識出 balanced OT 沒有的對偶一致性約束 Σ_j ν_j log v_j = 0，用耦合列 Newton 步＋Sherman–Morrison 在 O(NM) 迭代成本內強制它（丟掉它會收斂到錯誤固定點）；③對「組合執行優化」軸的意義是：spread/tax 這類摩擦寫進 m_ij 與 c_ij 而非 λ penalty 權重，到達形狀約束是硬的，因此決策量（arrived shape）與正則化誤差解耦；④Portfolio tax 實例 N=5,000 在 1%／0.1% 成本 gap 下對 HiGHS 快 36×／12×，但在 MoE 的預設設定下與 Balanced OT 統計上不可分（tuned 才 148.5 對 150.9）。

**X-Ray.** 這是一篇**優化算法論文**，不是因子論文：五軸裡的「量價表格／中长周期／监督回归」是鬆的（portfolio 部分是合成 Dirichlet marginals＋bid–ask＋稅屬性，無行情面板、無時間頻率；只有 MoE 的 LM 訓練算監督學習），真正的軸向吻合在 alpha=組合執行優化：它把再平衡寫成**到達質量形狀**而非最小化懲罰的損失最小化問題，這是實務上 portfolio manager 真正執行的東西（tracking error 在機器精度、與 ε 無關）。它解掉的工程棘手处是：m_ij 破壞 rank-one 因子分解，以及 ΣF_j≡0 造成的 Jacobian 奇異——兩者用同一個結構化消去一起修掉。它打不開的 envelope 很清楚：m 必須已知、entropic plan 是稠密的、Theorem 2 的線性率常數 problem-dependent 且無 ε 顯式界、真實單筆（single-token）服務下 batch 級約束未定義；實驗證據來自單一作者群、單一合成生成器（seed=42）、無公開代碼。對量化讀者的意義：把「交易成本」從目標函數裡的 penalty 搬到**約束的質量映射**上，是一個可移植的建模思路——但它的費用水位直接決定 S，而 S 內生會讓最優解主動犧牲保留質量去避稅，這種行為只有在你真的把稅放進 c 才看得到。

## §1 · 架構 / Core Mechanism

### 1.1 三大改動 vs 前作

| 軸 | 前作 | NC-Sinkhorn 的改動 | 代價／限制 |
|---|---|---|---|
| 質量變化建模 | U-OT（Liero 2018; Chizat 2018b; Séjourné 2023）：軟邊際、全域 penalty 權重、**不指定哪條邊漏**；Partial transport：總質量是外生參數 | 硬邊際（π1=μ、mπ=νS），S(π) **內生**，邊相關 m_ij | 需事先給定已知 m；U-OT 調 λ 無法複製（§E.4） |
| 算法核心 | Balanced Sinkhorn（Cuturi 2013）：rank-one π∝uKv，行列更新解耦 | m_ij 進指數 π_ij=u_i K_ij v_j^{m_ij}，破壞 rank-one；加入**對偶一致性** Σ_j ν_j log v_j = 0 | 無一致性約束 → 收斂到錯 fixed point（Fig.3） |
| 列求解 | 閉式除法 | 耦合列 Newton（Sherman–Morrison），O(M) 純量操作＋O(NM) 迭代 | 一般 m 必需；separable 也仍需 Newton（Table 1） |
| 退化情形 | m≡1 回到經典 Sinkhorn | m_ij=m_j（destination-only）閉式 power law；separable/general 需 Newton；c=1−m 時 LP 塌成 O(N+M) 門檻問題 | c=1−m 幾乎不實用（多數應用 c 與 m 獨立，§E.5） |

### 1.2 ⚡ Eureka 一句話 trick + 直覺

**trick**：NC-OT 的列方程組 Σ_j F_j ≡ 0 恆等（秩只 M−1），把最後一條方程換成 Σ_j ν_j ℓ_j = 0，就能用 O(M) 的 rank-one 消去（Sherman–Morrison）解出 M×M 方向，而不是去反演那個奇異的 D−νφ′ᵀ。
**直覺**：balanced Sinkhorn 可以把 log v 平移 δ、由 u 乘 e^{−δ} 吸收，所以那是一個無害的 gauge；在 NC-OT，因為 π_ij = u_i K_ij v_j^{m_ij} 且 sink 邊不吃 m，平移會把真實邊質量乘上 e^{m_ij δ} 而 sink 不動，任何 u 縮放都不保 plan（Lemma 3）。所以「ℓ 必須落在 ν-加權零和超平面上」是一個**綁定約束**，不是規範選擇；不強制它，方程組缺一個方向，迭代會漂向高 m、高成本的路徑。

### 1.3 信息流 ASCII 圖

```
μ, ν, K=e^{-c/ε}, m, K_i0 (sink)
        │
        ├─► [Row update 閉式]  u_i ← μ_i / ( Σ_j K_ij e^{m_ij ℓ_j} + K_i0 )     ← I-projection 到 R
        │
        ├─► [Coupled column Newton, ℓ ∈ H={νᵀℓ=0}]
        │       C_j=Σ_i m_ij u_i K_ij e^{m_ij ℓ_j} ;  S=Σ_j C_j
        │       F_j = C_j − ν_j S           (Σ_j F_j ≡ 0 → 秩 M−1)
        │       φ′_j = Σ_i m_ij² u_i K_ij e^{m_ij ℓ_j}
        │       Λ = [Σ_j ν_j F_j/φ′_j − Σ_j ν_j ℓ_j] / [Σ_j ν_j²/φ′_j]
        │       Δℓ_j = (−F_j + ν_j Λ)/φ′_j   →  νᵀΔℓ = 0 自動保持
        │       Armijo 回溯 (β=1/2, σ=10^{-4}) 於對偶 𝒟
        │
        └─► [Outer check] max(‖π1−μ‖_∞, max_j|C_j−ν_j S|) ≤ τ  → π, S
```

## §2 · 數學層

📌 **Napkin Formula**

- Plan：`π_ij = u_i K_ij v_j^{m_ij}`，`u_i = e^{f_i/ε}`，`v_j = e^{(g_j−G)/ε}`，`G = Σ_l g_l ν_l`；sink `π_i0 = u_i K_i0`。G 由鏈式法則產生（π_ij 同時影響所有 ν_j S）。
- 對偶一致性：`Σ_j ν_j log v_j = (G−G)/ε = 0`（構造產生的必要條件，非 gauge）。
- Newton 步：`Δℓ_j = (−F_j + ν_j Λ)/φ′_j`，`φ′_j = Σ_i m_ij² u_i K_ij e^{m_ij ℓ_j}`。
- 複雜度：每輪 **O(NM)**（主導是 M 個列殘差各對 N 求和）＋ O(M) 純量；每個 Armijo 試步多一次 O(NM) 對偶評估。Sequential variant 有 O(δ^{-2}) 界（Theorem 8）——**不**適用於 Algorithm 1。

**直覺 2–3 句**：目標等價於 min ε·KL(π‖ξ) s.t. π∈R∩C，R、C 都由**線性等式**定義（S 本身是 π 的線性函數，所以 ν_j S 不生非線性），因此 R 的 I-projection 是閉式的行縮放，C 的 I-projection 因為 π 對 ℓ_j 超線性而必須牛頓。λ 項（一致性）的物理角色就是補回被 Σ_j F_j≡0 吃掉的那一個自由度：若停在 δ≠0，π 其實是**擾動成本** c′_ij = c_ij − εδ m_ij 下的最優解（Proposition 5），不是原問題的最優解。

**Loss / 訓練細節**：entropic 正則化為 `ε Σ_ij π_ij(log π_ij − 1)`（含 sink）；Algorithm 1 預設 (β,σ)=(1/2, 10^{-4})、Armijo 保證、內層 cap T；warm start 後單一 Newton 步即達機器精度（Table 6），Armijo 在軌跡上幾乎不觸發（除 1 次外的所有 run 都接受單位步長，迭代數變化至多 2%）。MoE 端的求解器**detached**：梯度走選中 expert 的 softmax dispatch 權重，不穿過 OT。

## §2.5 · 帶數字走一遍（Worked Example）

> ⚠️ 以下全是**示意假設的玩具數字**（為手算方便而設，非論文實證；論文真實數字全在 §5）。

設定：N=2 來源、M=2 目的地、**無** sink 以簡化（原算法有 sink，見 §1.3）；示意取 μ=(0.6, 0.4)、ν=(0.5, 0.5)、ε=1、所有成本 0 故 K≡1；保留圖 m = [[1.0, 0.8],[0.8, 1.0]]（對角 1、跨邊 0.8）。初始 ℓ=(0,0)。

1. **行更新（閉式）**：u_i = μ_i / Σ_j v_j^{m_ij} = μ_i/2，得 u_1=0.3、u_2=0.2（無 sink 之示意算式）。
2. **算列殘差**：C_1 = 1.0·0.3 + 0.8·0.2 = 0.46；C_2 = 0.8·0.3 + 1.0·0.2 = 0.44；S = 0.90；ν_j S = 0.45。→ F_1 = +0.01、F_2 = −0.01。**Σ_j F_j = 0，正是原文的恆等秩缺**：兩條方程只有一條獨立。
3. **算 φ′**：φ′_1 = 1.0²·0.3 + 0.8²·0.2 = 0.428；φ′_2 = 0.8²·0.3 + 1.0²·0.2 = 0.392。
4. **一致性行補回方向**：Λ = [0.5·(0.01/0.428) + 0.5·(−0.01/0.392) − 0] / [0.25/0.428 + 0.25/0.392] ≈ (0.011682 − 0.012755)/(0.584112 + 0.637755) ≈ −0.000878。
5. **方向 Δℓ**：Δℓ_1 = (−0.01 + 0.5·(−0.000878))/0.428 ≈ −0.0244；Δℓ_2 = (+0.01 − 0.000439)/0.392 ≈ +0.0244。檢查：νᵀΔℓ = 0.5(−0.0244) + 0.5(+0.0244) = 0 ✅（**迭代永遠待在 H 內**，這正是獨立列更新做不到的）。
6. **若把一致性那一行拿掉**（獨立列更新）：第 2 步的方程組缺一個方向、ΣF_j≡0 不給新信息，S 於是被前一步的 S 凍住，迭代可以 F→0 但停在 δ≠0 的點——依 Proposition 5，那等價於在成本被 εδ m_ij 擾動的問題上最優，也就是**保質量保太多、成本偏高**。原文在 N=15 實例量到這個現象（§5、§6）。

## §3 · 數據層

- **Portfolio（合成，非真實行情）**：μ,ν ~ Dirichlet(5·1_N)；m_ij = m′_i·m_j，m′_i、m_j ~ Uniform(0.92, 1.0)，來回損失 1−m_ij ∈ [0.003, 0.154]（中位 ~7%）；對角 override m_ii = 1（**破壞純乘積**，故用全矩陣解）；成本 c_ij = (1−m_ij) + τ_i，τ_i = 0.20·max(g_i, 0)，g_i ~ Uniform(−0.10, 0.30)，c_ii = 0；sink 成本 0.05；seed=42。多 lot 細化（§E.5）：K_i=5 lots、n_ik ~ Uniform(0,1)、g_ik ~ Uniform(−0.15, 0.35)、L_i(u) 分段線性（先賣虧損 lot）。
- **規模／量測**：N 從 5 到 5,000 為實測，N=10,000 為外推（原文標 †）；scaling benchmark 用 c = max(1−m,0)、無稅、無對角 override，與稅務實例是**不同實驗**（原文 §B.2 明確警告 Table 7 與 Table 9 的 N=5,000 格不可互換）。
- **MoE**：WikiText-103（119M train tokens）、GPT-2 BPE（50,257）、4 層 Transformer-MoE（hidden 256、4 heads、FFN 128）、層 2／4 為 top-2 MoE、序列長 256、batch 32、AdamW lr 3×10^{-4}、1,000-step warmup、3,000 steps、3 seeds、NVIDIA A100-SXM4-40GB；參數 15.2M（E=8）到 31.1M（E=128）。
- **頻率／時段**：**未披露**——本文無時間序列、無交易日曆；多階段實驗（Appendix D）是 K 期離散再平衡而非日頻回測。
- **樣本外／容量假設**：MoE 報 validation PPL；所讀文本未見獨立 test set 評估。Portfolio 無樣本外概念（合成生成器）。容量上，路由約束是 **batch 級**性質：原文自述真實 single-token serving 下約束未定義，退回學到的 top-k gate。

## §4 · 代碼層

| 項目 | 內容 |
|---|---|
| Repo | **未披露**（所讀文本未見鏈接；AI Use Statement 僅說明用生成式 AI 協助實作與除錯） |
| Checkpoint | **未披露**（無模型權重釋出說明） |
| License | **未披露** |
| 複現難度 | 高：需自寫 coupled column Newton＋Sherman–Morrison 消去＋Armijo；MoE 端需 3,000 步 LM 訓練（3 seeds × E∈{8,32,128…}） |
| 數據可得性 | WikiText-103 公開；portfolio／synthetic routing 生成器在 §B.1、§C.2 有文字描述（Dirichlet(5·1_N)、Uniform(0.92,1.0)、seed=42），但**無程式碼** |
| 依賴 | HiGHS（LP 基線）、CVXPY/Clarabel（精確 LP 憑證）、scipy HIGHS（§B.5） |

## §5 · 評測 / Benchmark

> 「前SOTA」為模板欄名：本表基線是 **HiGHS LP 求解器**與 **Balanced OT router**，並非宣稱的 SOTA。Δ 一律定義為 **本法 − 基線**。所有 Δ 由同列兩個逐字數字算術相減得出。

| 數據集/市場 | Metric | 前SOTA | 本方法 | Δ |
|---|---|---|---|---|
| 合成 scaling（c=max(1−m,0)，ε=0.01，tol 10^{-9}），N=5,000 | 求解 wall-clock | HiGHS LP >3 hr（上限截斷） | 2.6 s（general m） | 留空（基線為截斷值，不可算差） |
| Portfolio tax 實例（Table 8），N=5,000 | CPU 時間 (s)，1% 目標 | 1974.4042 | 54.2235 | −1920.1807 |
| Portfolio tax 實例（Table 8），N=5,000 | CPU 時間 (s)，0.1% 目標 | 1974.4042 | 159.1656 | −1815.2386 |
| Portfolio separable（Table 8），N=2,000 | CPU 時間 (s)，0.1% 目標 | 52.4611 | 4.9374 | −47.5237 |
| WikiText-103，E=128（tuned，Table 5） | PPL ↓ | 150.9（Balanced OT tuned） | 148.5（NC-OT tuned） | 留空 |
| WikiText-103，E=128（default α=1−2/E，Table 3） | PPL ↓ | 152.0 | 151.5 | −0.5 |
| WikiText-103，E=256（固定 α=0.8 對照） | PPL ↓ | 156.24 | 153.63 | −2.61 |
| WikiText-103，E=8（固定 α=0.8 對照） | PPL ↓ | 163.15 | 164.53 | +1.38 |
| 合成 MoE routing（128 token types, 16 experts, 20 seeds，Table 11） | worst-expert accuracy ↑ | 0.896（Balanced OT） | 0.983 | +0.087 |
| 同上 | 相對 QW imbalance ↓ | 0.034 | 0.000 | −0.034 |

**哪些 Δ 是真 capability、哪些不是**

- **Portfolio 時間 Δ**：屬於「實作＋問題結構」的合併效果，不是單一因素的因果。Table 8 是 matched-accuracy 比較，但原文自述其停止規則是「用已知 LP 參考**事後**挑第一個合格的 continuation level」，不是自主停止憑證；HiGHS 也可能 oversolve。原文明確說這是「instance- and accuracy-dependent advantage…not a universal scaling law」。另 607×（1968 s vs 3.2 s at N=5,000）是**固定 ε=0.01 的計時**，與 matched accuracy 無關（該輸入下 LP 最優成本 2.70×10^{-5}，而 ε=0.01 的 plan 成本 9.98×10^{-3}）——不可與上表的 Δ 混讀。scaling 指數（NC Θ(N^{1.5}) general／Θ(N^{2.0}) separable vs LP-simplex Θ(N^{3.2})、LP-IPM Θ(N^{2.6})）只在 N∈[100,1000] 的共測區間擬合。
- **MoE PPL Δ**：分辨率低。default 設定下作者自己說兩者「statistically indistinguishable…within 0.5 PPL, inside seed error」；tuned-vs-tuned 的差值（原文稱 2.4 PPL lower）是**不等預算**比較（NC-OT 搜 α＋warmup，Balanced OT 只搜 ε∈{0.05,0.10,0.20}），作者在 §C.3 明確撤回早先「3.5-point improvement」的框架（那是拿 tuned NC-OT 對 default Balanced OT）。較乾淨的證據是 **α 固定的對照表**：α=0.8 下 E≤64 為負、E=128 為 +0.5、E=256 為 **+2.6**（原文以 Bal−NC 定義，符號與本頁 Δ 相反），且 seed 變異同時收窄。但這仍是**單一任務（WikiText-103）、單一規模檔次、3 seeds**，不能寫成「NC-OT 在所有 MoE 上都更好」。
- **Synthetic routing 的 0.000 imbalance**：作者自述「we treat the exact balance as a guarantee of the constrained solve, not an empirical result」——它是**可行解性質**而非經驗勝出；但 **executed Top-2 routing 不滿足它**（Table 5 caption：10 次迭代的 router 留殘差），這是最容易被誤讀的一格。Training 端實測 CV：token count 0.361、quality-weighted executed load 0.379（E=128, α=0.95, 無 warmup, 3 seeds），同期 PPL 151.43 vs 152.17。
- **成本／前瞻偏差**：portfolio 完全是合成資料（無成交、無市場衝擊、無手續費之外的費用），sink 成本 0.05 是硬編碼；MoE 端 routing 有 25–35% wall-clock overhead（作者稱在更大 FFN 下會攤薄，屬推斷）。

## §6 · 失效與隱含假設

### 6.1 論文自述 limitations（可定位）

- **§5 Limitations and future work**：①框架假設 **m 已知**，不確定下學習 m 仍 open；②entropic plan 稠密，二次正則化可給稀疏 plan 且保留同一列耦合（§E.7）；③Theorem 2 的線性率常數 problem-dependent，**ε, N, M 的顯式界 open**（對照 balanced Sinkhorn 的 \tilde{O}(n²/δ³)）。
- **§3.2 Scope**：Theorem 1 假設每輪列解**精確**；Theorem 2 不覆蓋 unsafeguarded 或近似 Newton 方向，也未刻畫經驗收斂率對 ε 的依賴；O(δ^{-2}) 界只屬 sequential variant，**不屬 Algorithm 1**。
- **§A.3**：Table 6 的內層二次收斂是「empirical accuracy observation, not an exact-projection guarantee for other instances」。
- **§B.2 / §B.3**：matched-accuracy 比較依賴已知 LP 參考做事後選級，非自主憑證；607× 是 fixed-ε 計時；兩張 scaling 表不可互換引用。
- **§4.2 / §C.3**：真實 single-token serving 下 QW 約束**未定義**；訓練用 10 次外層迭代，plan 有殘差，executed Top-2 不保證平衡；routing overhead 25–35%。
- **§C.3**：tuned-vs-tuned 是**不等搜索預算**比較；早先的「3.5-point」說法作者自行撤回。
- **Remark 12 / §E.6.4**：Theorem 2 要求無 coordinate-wise clipping 的 Armijo 版本；clipped 版只在 N≤200 與 N∈{1,000,2,000} 上經驗對照（ℓ₁ 差 2×10^{-10}、外層迭代至多 2.71% 差）。

### 6.2 推斷的隱含假設（本頁推斷，非作者陳述）

- **m 的外生性**：全篇把 m 當已知輸入；實務上 bid–ask 半價差、稅、滑價都是估的，m 低估會系統性偏向高保留路徑、m 高估會偏向低成本路徑（**推斷**；本文未做 m 擾動敏感度）。
- **ν 是確定目標**：到達形狀是**硬**約束，意味著若 ν 來自 α 預測，預測誤差不會被軟化吸收，而是直接變成必須匹配的形狀（**推斷**；本文 ν 為 Dirichlet 抽樣或均勻 1/E）。
- **sink 成本的雙重角色**：c_sink=0.05 同時是「留現金」的價格與 S 的下界調節器；改這個數等於改風險偏好，本文未做敏感度（**推斷**）。
- **regime 依賴**：m 的結構決定算法成本——m≡1 與 m_ij=m_j 有閉式，separable/general 需 Newton；c=1−m 才塌成 O(N+M) 門檻問題，而原文自己也說多數應用 c 與 m 獨立（§E.5、Remark 6）。任何「可擴展到任意 m」的推廣都尚未測試（**未驗證**）。
- **容量／硬件相依**：「LP 超過 3 小時上限」是單機、單一生成器的右截斷觀測（N=10,000 的 LP 值 n/r），不可外推為 LP 複雜度的實測確認。
- **過擬合與前瞻**：portfolio 為合成 Dirichlet，無真實委託簿、無部分成交、無 market impact；多 lot 稅務只在 §E.5 分析、scaling 基準用單 lot 線性近似 τ_i（兩者結果不可互換）。
- **survivorship 類比**：MoE 的「alive」定義為 >0.1/E token share；Balanced OT 同樣達 8/8、32/32、128/128，故 alive 數不能當成 NC-OT 的差異化證據。
- **多階段／MPC**：joint vs myopic 的 81% 與 MPC(5) 的 79% 是 K=4、N=5 與 K=8、N=5 的小規模合成例（30 Monte Carlo paths、2-state Markov、persistence p=0.7），屬玩具設定下的假設性結果，不是大組合實證。
- **metadata 待核**：arXiv 標 2026-12-23，首頁另標「August 2026」；本文表格交叉參照有誤（正文把 fixed-α 對照表引為 Table 5，實際編號為 Table 4；§C.3 寫「Tables 3, 5 and 5」）。以上為文字層不一致，圖表／附件待核。

## §7 · 對比 & 面試 Tip

| 同軸對手 | 關鍵差異軸 | Open? | Status |
|---|---|---|---|
| Unbalanced OT（Liero 2018; Chizat 2018b; Séjourné 2023） | 軟邊際＋全域 penalty、**邊際無關**的質量變化；無法編碼哪條邊漏 | 是（文獻公開） | 已發表；本文 §E.4 主張無法由調 λ 復現 NC-OT |
| Partial transport（Caffarelli & McCann 2010; Chapel 2020; Bonneel & Coeurjolly 2019） | 總質量外生、無損或全有全無、點態界取代比例形狀約束 | 是 | 已發表 |
| LP / simplex / IPM（HiGHS） | 直接解 NC-OT 但 Θ(N^{2.6})–Θ(N^{3.2})，N=5,000 超 3 小時上限 | 是 | 基線 |
| Min-cost flow with gain factors（Ahuja 1993） | 需 unit gain 且依賴 flow-conservation 局部性；NC-OT 的 S 造成全域耦合 | 是 | 不適用（作者論證） |
| Balanced Sinkhorn / BASE layers（Cuturi 2013; Lewis 2021） | m≡1、只平衡 raw mass，忽略質量保留 | 是 | 本文主要 ablation |
| Independent column Newton（自然首試） | 丟掉 Σ_j ν_j ℓ_j = 0，Jacobian 秩缺未補 | — | 收斂到錯 fixed point（N=15：S=0.914 vs 0.861、成本高 18%） |
| Sequential I-projection variant | 有 O(δ^{-2}) 顯式界，但非 Algorithm 1 | — | 只作理論對照 |
| 本作 NC-Sinkhorn | 硬邊際＋邊相關耗散＋對偶一致性＋O(NM)/iter | **否**（未見 repo） | arXiv preprint，無 venue |

**🎤 Interview Tip**

- ❌ 錯答：「NC-OT 就是 unbalanced OT 換一組 penalty，調 λ 就行。」→ ✅ 正確：U-OT 軟化兩個邊際、質量可在**任何地方**出現或消失，不含「哪條邊造成損失」的信息；NC-OT 邊際是硬的、S 內生、損失由 m_ij 逐邊指定，兩個 U-OT 邊際違反相同的 plan 可以有完全不同的 S（§E.4）。
- ❌ 錯答：「把 Sinkhorn 的更新照抄，指數換成 m_ij 就好。」→ ✅ 正確：m_ij 破壞 rank-one，行更新仍是閉式但列方程組 Σ_j F_j ≡ 0 秩缺，必須加上 Σ_j ν_j log v_j = 0 這條一致性行，再用 Sherman–Morrison 做 O(M) 消去；不加會停在 Proposition 5 的**擾動成本**最優點上。
- ❌ 錯答：「他們報了 PPL 提升 3.5 點。」→ ✅ 正確：那是 tuned NC-OT 對 default Balanced OT，作者在 §C.3 自行撤回；tuned-vs-tuned 是 2.4 PPL 且**搜索預算不等**；default 設定下「statistically indistinguishable」。最乾淨的證據是固定 α=0.8、E=256 的 +2.6。
- ❌ 錯答：「607× 是 matched-accuracy 加速。」→ ✅ 正確：那是固定 ε=0.01 的計時（LP 最優成本 2.70×10^{-5} vs ε=0.01 的 9.98×10^{-3}）；matched accuracy 的數字是 36×／12×（1%／0.1% gap，tax 實例）。

### 7.1 可證偽預測（帶日期，尚待驗證）

1. **2027-06-30 前**若仍無第三方公開重現（含代碼或獨立生成器）的「c≠1−m、N≥5,000、matched-accuracy 對 HiGHS」比較，則 36×／12× 與 >600× 仍屬單一作者群、單一硬件的證據等級（本頁判為 **待驗證**）。
2. **2027-12-31 前**可證偽：把 unbalanced OT 的 λ₁、λ₂ 做**不限預算**的網格搜索，能否在 tax 實例上同時達到 tracking error ≤ 10^{-14} 且成本 gap 收斂？原文 §E.4 預測不能；若有人做到，該主張即被否證。
3. **2027-12-31 前**可證偽：在 E≥256 且 α 固定的條件下重跑 NC-OT vs Balanced OT（更多 seeds、第二個語料庫），若 Δ 不在 E=256 的 **+2.6**（原文符號）方向重現，則「優勢隨 E 單調增長」屬單一任務假象。
4. **2027-12-31 前**可證偽：對 m 加入估計誤差（例如 m 乘上一個有偏噪聲）後，NC-OT 的 arrived-shape 硬約束是否仍給出比 Balanced OT／U-OT 更好的實際組合結果——本文全篇假設 m 已知，此實驗尚不存在（**未驗證**）。

## §8 · For the Reader

- **組合／因子研究員**：值得偷的是\textbf{建模語法}而非速度：把 spread 寫進 m_ij、把稅寫進 c_ij（稅是 source-only 且與 c 分離），arrived shape 成為硬約束，於是「決策量」與「ε 的目標值誤差」解耦（TE 在各 N、各 ε 皆 10^{-14} 級）。但請注意 m 必須先給定，且稅的多 lot 分段線性 L_i(u) 只在 §E.5 分析，scaling 實驗用單 lot 線性近似——不要把兩者混用。
- **高頻執行**：此方法不屬於 HFT：無時序、無頻率、無部分成交／市場衝擊建模；routing 端還有 25–35% overhead。可借用的只有「摩擦→質量映射」與「硬到達形狀」的表述方式。
- **組合配置／MPC**：Appendix D 提供多階段再平衡的 joint vs myopic 框架（K=4、N=5 達 81% 成本下降；K=8 的 MPC(5) 捕捉 79% oracle 節省、MPC(2) 僅 19%、MPC(3) 53%）——是玩具規模下的可行動模板，**不是**可直接上線的配置引擎；ε=0.5 時 joint 改善消失（<0.01%）。
- **LLM-agent／MoE 研究者**：quality-weighted 平衡是一個可寫進約束的結構性憑證（合成例 0.000 imbalance、worst-expert 0.983 vs 0.896），但別把它讀成「執行時就平衡了」：training 端 executed Top-2 的 CV 是 0.361／0.379，plan 有殘差；而且 PPL 證據只在 WikiText-103、E≤256、3 seeds 上成立。
- **RL／策略研究學生**：論文最有教學價值的是\textbf{秩缺＋奇異 rank-one Jacobian 的標準處理}（一致性行補自由度 → Sherman–Morrison → 每步保持 νᵀΔℓ=0），以及「若停在超平面外，你其實在解一個擾動成本問題」（Prop. 5）這種診斷思維。可直接拿當課程習題：在 §2.5 的玩具例上示範獨立列更新如何 drift。
- **量化風控／模型驗證**：把 §6 清單當 checklist 用——已知 m、硬 ν、sink 成本 0.05、單機 3 小時截斷、oracle 式停止規則、或不等預算的超參比較。任何對外的「加速 ×倍」或「PPL 提升」主張，都應追問三件事：matched accuracy 還是 fixed ε？同 setup 還是跨表混引？tuned 對 tuned 還是 tuned 對 default？

## References

- **本作**：Acharya, Sun, Raymond, Lopez-Piqueres, Augustino, Chakrabarti, Kim, Che. *Non-Conservative Sinkhorn: Optimal Transport with Dissipation*. arXiv:2612.40052v1 (23 Dec 2026). Global Technology Applied Research, JPMorganChase. — [arxiv.org/abs/2612.40052](https://arxiv.org/abs/2612.40052)
- **理論 lineage**：Kováčová, Menz, Patel (2025) *Non-conservative optimal transport* [arXiv:2510.03332]（存在性／最優性／強對偶，無算法）；Monge (1781)；Kantorovich (1942); Villani (2009); Peyré & Cuturi (2019)。
- **Sinkhorn / entropic 正則化**：Sinkhorn (1964); Cuturi (2013); Altschuler, Weed, Rigollet (2017); Dvurechensky et al. (2018); Csiszár (1975); Bregman (1967)（交替 I-projection）；Cuturi & Peyré (2018)、Blondel et al. (2018)（semi-dual）。
- **競爭框架**：Liero et al. (2018)、Chizat et al. (2018a, 2018b)、Séjourné et al. (2023)（unbalanced OT）；Caffarelli & McCann (2010)、Chapel et al. (2020)、Bonneel & Coeurjolly (2019)（partial transport）；Ahuja et al. (1993)（network flows）。
- **求解器／實現**：Huangfu & Hall (2018)（HiGHS）；Fedus et al. (2022)（Switch）；Lepikhin et al. (2021)（GShard）；Zhou et al. (2022)（Expert Choice）；Lewis et al. (2021)（BASE layers，balanced Sinkhorn）；Merity et al. (2017)（WikiText-103）；Beck & Tetruashvili (2013)、Luo & Tseng (1992)（block coordinate ascent）。
- **來源鏈接**：https://arxiv.org/abs/2612.40052v1（本頁事實來源為該原文的可讀全文文本；圖片／附件及 §D、§E 的部分表格呈現未核）。