# TimesFM 方向準確率實驗｜拿掉最後一段，優勢還在嗎？

**NASDAQ 的 2 日預測，超額準確率從 +3.6012 個百分點變成 −2.9315。** 只移除 2024–2026 的最後一折，模型與 always-up 同時移除相同期間。這個反例檢查「優勢不依賴單一期」；它不能證明剩下兩折代表未來。

[手冊章節](../foundations/evaluation-benchmarks/base-rate-honest-benchmark.md) · [第二輯](evidence.md) · [程式](baserate.py) · [資料](baserate.csv)

## 先辨認證據

本頁固定核對 [arXiv 2607.12248v1 的表 5、§6.2](https://arxiv.org/html/2607.12248v1#S6.SS2)。主要計算使用作者公開結果的 `tables.A`，限定 `held_out`、`stock`；隨書 CSV 收錄兩市場 pooled，以及 S&P 500 per-sector 的 63 個折別／週期彙總。這些是作者結果，不是本頁重新訓練的 TimesFM，也不是逐筆預測。

來源固定在作者倉庫 commit `3c5179a5133bb244f4fba14c05a6f5ef2de608db`：

- [NASDAQ 原始結果](https://github.com/taizhenC/when-directional-accuracy-lies/blob/3c5179a5133bb244f4fba14c05a6f5ef2de608db/results/benchmark/nasdaq100_2005-01-01_2026-01-01_f2026-06-16/raw.json)，SHA-256 `78657f6e21c7266a793fbb97c6ce9ed1752aecfb1d12959fb4632aaed1a8933f`。
- [S&P 原始結果](https://github.com/taizhenC/when-directional-accuracy-lies/blob/3c5179a5133bb244f4fba14c05a6f5ef2de608db/results/benchmark/sp500_2005-01-01_2026-01-01_f2026-06-04/raw.json)，SHA-256 `0ffea7327735a009e2d64c6dbe9954a11f7b632c2c4b6f38ecd0f98d2313cb34`。

保留來源小數字串與 `n_windows`、`n_trades`。程式要求 `accuracy × n_windows` 距最近整數不超過 `1e-9`，再以整數正確數和有理數運算重算；這不會重建預測序列或配對交叉表。隨書 CSV 經標準化換行後核對 SHA-256，任何內容變更都會拒絕。使用者資料只走另一種 schema，不會取得作者結果標記。

## 實驗一 · 同一個模型，換期間與分母

在手冊根目錄執行；只需 Python 3.10+ 標準函式庫，執行時不連網。

~~~sh
python -B benchmarks/baserate.py --horizon 2
python -B benchmarks/baserate.py --horizon 2 --omit-fold 2
python -B benchmarks/baserate.py
python -B benchmarks/baserate.py --universe sp500
~~~

NASDAQ，pooled，h=2 的可核對分母如下。測試期間由原始結果的 `folds` 欄位提供；區間末端不包含在當折內。2024–2026 表示從 2024-01-01 到 2026-01-01 之前，不包含 2026 年的交易日。

| 折 | 測試期間 | 方向視窗數 | 模型正確數 | always-up 正確數 | 差／視窗數 |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 2020–2022 | 66 | 41 | 42 | −1/66 |
| 1 | 2022–2024 | 69 | 31 | 34 | −3/69 |
| 2 | 2024–2026 | 72 | 27 | 15 | +12/72 |

預設先在各折計算兩者差值，再對保留折等權平均。完整三折為 `(-1/66 - 3/69 + 12/72)/3`；拿掉第 2 折後為 `(-1/66 - 3/69)/2`。三折合計 207 個視窗，刪除後為 135。**207 不是折等權均值的單一分母，也不是獨立樣本數。**

### 換一個同樣簡單的對手

在同一批方向視窗，永遠猜漲得到 **44.58%**，模型得到 **48.18%**。如果每次都猜跌呢？用各期下跌數 `24/66、35/69、57/72` 等權平均，得到 **55.42%**。模型對猜漲領先 3.60 個百分點，對猜跌卻落後 7.24 個百分點。這是額外的對稱性檢查。事後挑出分數較高的方向，不代表能事前選對交易方向。

為什麼可以取補數？作者的[方向計分函式](https://github.com/taizhenC/when-directional-accuracy-lies/blob/3c5179a5133bb244f4fba14c05a6f5ef2de608db/finetune/metrics.py#L76-L113)先排除「沒有方向預測」和「實際持平」的視窗，餘下只有漲跌兩類。[呼叫處](https://github.com/taizhenC/when-directional-accuracy-lies/blob/3c5179a5133bb244f4fba14c05a6f5ef2de608db/finetune/benchmark.py#L280-L316)取每條預測路徑的第 h 步。這裡的 2 日結果不代表每兩天重新建倉一次。

### 對期間等權和對視窗等權，差多少？

~~~sh
python -B benchmarks/baserate.py --horizon 32
python -B benchmarks/baserate.py --horizon 32 --weighting window
python -B benchmarks/baserate.py --universe sp500 --method per_sector
~~~

NASDAQ h=32 的折差為 `0/66、+5/69、−5/72`。折等權平均為 **+0.100644 pp**；視窗等權把正確數相加後除以 207，結果**恰好為零**。兩者回答不同問題：典型期間的平均差，或整批視窗的平均差。事先選定，不能看完結果再挑較漂亮的口徑。

`n_windows` 才是此處方向分母。例如 NASDAQ h=8 最後一折有 71 個方向視窗、72 筆交易；三折為 206 與 207。不得拿交易數乘方向準確率。完整 h=128 兩市場每折的超額準確率均為負，提供不靠單一正折的對照。論文表 5 顯示 NASDAQ −0.081；直接拿文中捨入後的 0.630−0.710 只能得到 −0.080。本頁用未捨入折值重算，不把差異藏掉。

## 實驗二 · 基準測試真的能識別改善嗎？

三個完全合成的 20 視窗控制；沒有模型推論，也不是作者歷史結果。

~~~sh
python -B benchmarks/baserate.py --scenario drift
python -B benchmarks/baserate.py --scenario balanced
python -B benchmarks/baserate.py --scenario skill
~~~

| 控制 | 模型準確率 | always-up | 差 | 用途 |
| --- | ---: | ---: | ---: | --- |
| drift | 80% | 80% | 0 pp | 16 漲、4 跌；永遠猜漲不能取得超額分 |
| balanced | 50% | 50% | 0 pp | 只把漲跌改成各 10；原始分數下降不等於能力退步 |
| skill | 95% | 80% | +15 pp | 保持 drift 標籤，只修正最後 3 個跌向預測；驗證能檢出真改善 |

## 換成你的逐筆預測

CSV 放在倉庫外。先固定標的、單一預測週期、測試期間、模型與平手規則，逐筆保存**預測時已可取得**的訊號。每列代表一個資產的一個報酬區間，`start` 是預測起點，`end` 是實現端點。

這個 schema 沒有模型建立時間、資料可得時間或不可變預測紀錄，程式無法驗證 point-in-time 來源或排除前瞻偏差。這項驗證由資料提供者負責；JSON 明示 `point_in_time_provenance: "not_verified"`。

~~~csv
asset,start,end,actual,prediction
DEMO,2026-01-02,2026-01-05,1,1
DEMO,2026-01-05,2026-01-06,-1,1
DEMO,2026-01-06,2026-01-07,-1,-1
~~~

~~~sh
python -B benchmarks/baserate.py --csv /path/outside-repo/predictions.csv --json
~~~

- `actual`、`prediction` 只接受 `-1、0、1` 或空值。NaN、無窮、其他數字、無效日期、多欄和重複資產／起訖區間都拒絕。
- 實際持平的視窗從雙方分母排除並計數。自有視窗預設把棄權當作未命中，避免靠棄權提高分數。要對齊原文的方向計分，加入 `--abstention exclude`，雙方一起排除預測為零的視窗。輸出保留棄權筆數及非持平視窗的出手率 `call_rate_nonflat`。這個開關只改自訂 CSV 的計分。
- 缺值預設拒絕。明示 `--missing drop` 才整對排除並報覆蓋率；不能只刪模型失敗的視窗，再宣稱與完整基準可比。
- 同資產報酬區間重疊預設拒絕；端點相接不算重疊。`--overlap report` 保留並計數，只作描述。不同資產同期報酬也可能相關；不重疊仍不表示獨立。
- 輸出 `wins` 是只有模型答對，`losses` 是只有 always-up 答對。`excess_accuracy = (wins-losses)/n_scored`。`balanced_accuracy` 為兩類召回率均值，缺任一真實類別時為 `null`。

JSON 的 `paper_audit` 與 `paired` 只有一個非空；`evidence_kind` 區分作者彙總、合成控制、自有視窗。準確率皆為 0–1 比率，`excess_accuracy` 為差值；乘 100 才是百分點。程式不輸出私人路徑或逐列資產資料。

## 如何推翻本頁的說法

~~~sh
python -B -m unittest discover -s benchmarks -p test_baserate.py
~~~

測試另以手算正確數驗算期間反例，檢查精確抵銷、方向與交易分母、缺值／平手／重疊，以及偽造來源檔。

若原始折值無法重算表 5 的三位小數，或任一隨書分母不能還原整數正確數，撤回來源重算結論。若移除最後一折後仍為正，撤回上述期間敏感反例。若三個合成控制不分別得到 0、0、+15 pp，先修正計分器。

本頁不計算 p 值或信賴區間。折彙總沒有逐筆配對、時間索引與跨資產依賴，不能產生新的 McNemar 或 bootstrap 推論；移除折是事後敏感度分析。將來要主張預測能力，必須以預先凍結的比較方案、完整逐筆資料和適合依賴結構的檢定另行驗收。勝過 always-up 也不保證勝過 always-down、持續性或其他基準，更不表示扣成本後可交易。

作者的當前成分股快照及單一訓練種子仍限制外推。本頁只重算固定研究結果與檢查計分流程，不升級原章節的證據狀態。[返回第二輯](evidence.md)。
