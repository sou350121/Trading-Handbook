# Signed Trust 實驗｜只落後 Safe 16 bp，帳戶仍會回撤多少？

**公開帳本的答案是 37.26%。** 帳戶從 2020-02-11 的 1.501495 跌到 2020-03-20 的 0.942044。完整控制器相對 Safe 落後最遠的一天卻是 2025-09-09，差距只有 **15.9367 bp**。回撤以帳戶先前的高點為分母，相對落後則以當天的 Safe 淨值為分母。

[第二輯](evidence.md) · [程式](trust.py) · [公開帳本的四欄摘錄](trust.csv) · [獨立驗算與反例](test_trust.py) · [手冊解構](../foundations/portfolio-optimization/signed-trust-safe-follow-reverse-controller.md)

## 證據可以走到哪裡

核對版本為 [arXiv 2611.04826v1，2026-11-03](https://arxiv.org/abs/2611.04826v1)。附件內的目錄名稱是 `v2_reproduction`，協議名稱是 `paired_safety_v2`；它們不是 arXiv v2。本頁使用附件中 `clean_full_raw` 訊號的完整控制器每日帳本，全數 **2,166 日，2017-02-07 至 2025-09-18**，沒有按結果刪日期。[原始每日 CSV](https://arxiv.org/src/2611.04826v1/anc/v2_reproduction/results/real_clean_full_raw_full_daily.csv)

這是 **82 檔股票、事後探索性控制器** 的已發布輸出。凍結的跨股票池實驗與後續 Signed Trust 分析必須分開；本頁不把後者升格為獨立 alpha 驗證。[原文 §4–5](https://arxiv.org/html/2611.04826v1#S4)

作者以 80% 核心追蹤 Safe，20% 衛星執行學習後的動作。Safe 是投資組合，不是現金。原文的相對財富下限為 $W_t/S_t\geq0.8$；它容許相對 Safe 短缺 2,000 bp，不能拿樣本內約 16 bp 替代這個下限。[原文 §2.5、Remark 1](https://arxiv.org/html/2611.04826v1#S2.SS5)

實際可取得的附件包含完整控制器的 daily／episodes 帳本與七種變體彙總。附件 README 列出的 `original_engine.py`、`experiment_engine.py`、輸入包與其他變體逐日檔，未在本次取得的來源封裝中找到；檔名清單及雜湊清單不能代替檔案。這裡沒有重訓 Ridge、重跑 Fixed-Share／Hedge、gate、延遲 cohort 或成交模型。[附件 README](https://arxiv.org/src/2611.04826v1/anc/v2_reproduction/README.md)

## 先跑四個預先定義的對照

在手冊根目錄，以 Python 3.10 以上執行；全程離線、僅用標準函式庫。`--json` 輸出完整指標；再加 `--series` 輸出逐日值。

```sh
python -B benchmarks/trust.py --json
python -B benchmarks/trust.py --rho 0 --json
python -B benchmarks/trust.py --rho .95 --json
python -B benchmarks/trust.py --safe-shock .4 --shock-row 700 --json
python -B -m unittest discover -s benchmarks -p test_trust.py
```

| 實驗 | 期末相對 Safe（bp） | 最大相對短缺（bp） | 帳戶最大回撤 | 最低財富，起始為 1 |
| --- | ---: | ---: | ---: | ---: |
| 原帳本，核心 80% | −15.9367 | 15.9367 | 37.2596% | 0.942044 |
| 固定路徑重配，核心 0% | −79.6834 | 79.6836 | 37.2826% | 0.942316 |
| 固定路徑重配，核心 95% | −3.9842 | 3.9842 | 37.2552% | 0.941994 |
| 核心 80%，兩帳戶共同減值 40% | −15.9367 | 15.9367 | 60.0701% | 0.565227 |

只有第一列是原帳本重算。第二、三列是原生 split-account 公式的固定路徑重配；第四列另外加入**人造共同衝擊**。四列都是教學對照，不是四次策略回測，也沒有用其中的最佳結果選參數。

相對短缺最大的日期為 **2025-09-09**，與最大回撤谷底不同。程式回傳兩組日期及峰谷財富，避免用期末差值代替整條路徑的最大損失。初始財富 1 也納入回撤的高水位。

## 動手檢查原生帳戶公式

原始帳本給出 $S_t$、已配置 20% 資本的衛星財富 $V_t$、以及總財富 $W_t$。先檢查

$$W_t=0.8S_t+V_t.$$

本頁保留逐日原始數值；最大浮點殘差約 $2.22\times10^{-16}$。把衛星換成每單位初始資本的路徑 $U_t=V_t/0.2$，可按事先選定的核心比例 $\rho$ 重配：

$$W_t(\rho)=\rho S_t+(1-\rho)U_t,\qquad
\frac{W_t(\rho)}{S_t}-1=(1-\rho)\left(\frac{U_t}{S_t}-1\right).$$

因此，把核心從 80% 改成 95%，同一條路徑的相對差距縮為四分之一。這個恒等式不預測新的交易、容量、成本或適應速度。原路徑已含作者的比例成本；本頁不把摘要換手率代入費率後偽造新淨值，也不另扣一次成本。原附件保留首日加法比例成本的會計慣例，忽略市場衝擊。[附件結果與限制](https://arxiv.org/src/2611.04826v1/anc/v2_reproduction/RESULTS_README.md)

`--safe-shock .4 --shock-row 700` 從零起算的第 700 列開始，把 **Safe 與衛星兩者** 同乘 0.6。衝擊不只施加於 Safe；兩條路徑共同減值，所以相對比值保持不變。這個構造可直接推翻「相對 Safe 安全就代表絕對保本」的說法。它沒有估計衝擊發生機率，也沒有模擬衝擊後重新交易。

每一日重配只用該日已記錄的帳戶值，沒有依未來收益改選方向。測試修改後半段資料，核對前半段輸出完全不變。這只驗證本頁會計重放的因果性；原控制器是否嚴守到期後更新，仍須原始特徵時間戳、完整引擎與交易事件另行稽核。

## Gate 的價值也要分開檢查

以下數字來自**另外發布的彙總表**，不是本頁逐日重跑。全部使用原核心比例 80%，比較基準為 induced Safe；它們不隨 CLI 參數改變。JSON 的 `published_ablation` 單獨標記證據種類。[原始彙總 CSV](https://arxiv.org/src/2611.04826v1/anc/v2_reproduction/results/real_ablation_summary.csv)

| 變體 | 期末相對 Safe（bp） | 最大相對短缺（bp） |
| --- | ---: | ---: |
| Full | −15.9367 | 15.9367 |
| No gate | −10.6157 | 10.6178 |
| No budget | −16.4568 | 16.4568 |
| Neither | −26.7683 | 26.7731 |
| Always Safe | 約 0 | 約 0 |
| Always Follow | +13.4287 | 18.1842 |
| Always Reverse | −45.8745 | 57.3226 |

此路徑移除 gate 後，最大短缺反而少 **5.3189 bp**。這已否定「多一層 gate 必然降低每條路徑損失」；不能據此判定其他訊號或市場也應移除 gate。Always Follow 的正值只表示贏過這個 Safe 帳戶；不能換成贏過 Equal Weight 的 alpha 結論。

## 換你的資料，先寫撤回條件

CSV 必須使用 `date,safe_wealth,satellite_wealth,protected_wealth`，日期唯一且遞增。財富以整個帳戶的初始資本 1 計價；`satellite_wealth` 已含其初始配置比例，不是先正規化為 1 的衛星淨值。Safe 必須為正，其他財富不得為負，且每列通過 split-account 恒等式。

```sh
python -B benchmarks/trust.py --data /path/outside/repo/accounts.csv --recorded-rho .8 --rho .95 --json
```

自訂檔一律標為 `custom_unverified_daily_ledger`，即使內容與隨書 CSV 相同。工具會拒絕 NaN／無窮、缺欄、額外欄位、重複或倒序日期、不一致帳戶、非法比例，以及超出序列的衝擊位置。原 fixture 被改寫時，預設模式會因雜湊不符停止。

實盤研究可依序驗收三項：

1. **安全命題。** 逐日對帳核心、衛星與總額。若 Safe 失去正值、衛星負資產或恒等式失敗，撤回該筆路徑的相對財富保證；不能只靠 gate 通過。
2. **機制命題。** 在未碰過的訊號與期間凍結 Full／No gate／No budget 比較。若 Full 的短缺優勢排序反轉，撤回「每層都有普遍經濟收益」的主張。
3. **投資命題。** 另外固定現金、Equal Weight、Safe 三個比較基準，加入可成交價、延遲、衝擊成本與資本規模。未完成這些檢驗前，本頁結果只支持帳戶會計與已知路徑的損害量測。

## 重建摘錄與核對版本

`trust.csv` 只摘錄上述公開結果帳本的日期、Safe、衛星及總財富；不包含供應商行情、特徵或私人資料。下載原始每日 CSV 到工作目錄後，下列程式會核對來源，再建立同格式摘錄。輸出預設另存檔案，能直接交給 `--data`。

```python
import csv, hashlib
from pathlib import Path
source = Path("real_clean_full_raw_full_daily.csv")
expected = "5a850786078e1f052e77a08bd15577446b729c60836c5067b69bbc4d70c8f7bd"
assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
with source.open(encoding="utf8", newline="") as src:
    rows = list(csv.DictReader(src))
with Path("trust-extracted.csv").open("x", encoding="utf8", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["date", "safe_wealth", "satellite_wealth", "protected_wealth"])
    for row in rows:
        writer.writerow([row["date"], row["safe_benchmark_wealth"],
                         row["satellite_wealth"], row["total_protected_wealth"]])
assert len(rows) == 2166
assert hashlib.sha256(Path("trust-extracted.csv").read_bytes()).hexdigest() == (
    "59d39008b45cef8bcb0e989c21c39b7f070c11e950c9479e5634506cf5cb6fc7")
```

原始每日檔與彙總表的 SHA-256 均核對作者的 [results_hashes.json](https://arxiv.org/src/2611.04826v1/anc/v2_reproduction/results/results_hashes.json)；彙總表為 `649c97eb1276db8c5afe4243ed91ffd6e43a0082beb75cd8ac5611f89736cf5f`。隨書 fixture 以 LF 換行計雜湊，可容許 Git 改成 CRLF。

本頁的十三項測試涵蓋 Decimal 獨立算術、原帳本與彙總一致、保護比例端點、共同衝擊反例、未來資料隔離及錯誤輸入。零次 floor violation 是這批帳本符合帳戶條件的檢查，不能單獨證明新市場的預測品質或普遍安全。
