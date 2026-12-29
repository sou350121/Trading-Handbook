<a name="評測基準"></a>

# 交易成本與換手率（Transaction Cost & Turnover）

**成交後，優勢還剩多少？** 把一百萬元的甲股全部換成乙股，費率 10 bp，該扣一千元還是兩千元？按單邊換手計，計費基礎是一百萬元。買入和賣出各收一次，計費基礎是兩百萬元。比兩份回測前，先把這一筆交易算對。1 bp 等於 0.01%。

[看原論文](https://arxiv.org/html/2610.06947v1) · [看手冊解構](../foundations/evaluation-benchmarks/factorbench.md) · [看四天合成帳本](example.csv) · [跳到離線試算](#動手試一次借券和成交成本怎樣影響名次)

## FactorBench 的排名為什麼會翻轉？

[論文 v1 表 2](https://arxiv.org/html/2610.06947v1) 裡，Alpha101 的風格殘差 IC 高於 R&D-Agent（0.0237 對 0.0011），多空組合的淨 Sharpe 卻落後。這裡同時換了衡量對象和指標。若想問「同樣看組合，拿掉已知風格後誰領先」，直接看附錄 E.2 表 8。

![表 8 多空淨 Sharpe。中性化前 R&D-Agent 以 0.679 領先 Alpha101 的 0.319。中性化後 Alpha101 為 0.540，R&D-Agent 為負 0.449。](factorbench.svg)

**作者報告，手冊重繪。** 兩端使用同一批可估計風格的測試日。市場貝塔需要 252 個交易日暖機，別拿全期表 6 拼接另一端。作者先在各市場內平均不同隨機種子的結果，再等權平均五個市場。圖中數字不能當成單一全球帳戶的 Sharpe。

兩者的差距用 R&D-Agent 減 Alpha101，從 **+0.360** 變成 **−0.989**。這削弱了「R&D-Agent 的領先能穿過這組風格控制」的說法。中性化同時改變持倉，R&D-Agent 的年換手也從 7.84 倍升到 9.81 倍。光靠這張表，無法拆出交易費造成多少差距，也無法推算兩者在哪個費率打平。

## 交易成本與換手率怎麼對帳？

對照 [作者的交易設定](https://github.com/ZhuoHan1998/FactorBench-Release/blob/936595160bd75a2924aebcb792d96624d88e1ce8/README.md#L206-L211)、[主實驗入口](https://github.com/ZhuoHan1998/FactorBench-Release/blob/936595160bd75a2924aebcb792d96624d88e1ce8/factor_bench/portfolio/run_backtests.py#L46-L52)和[實際扣費程式](https://github.com/ZhuoHan1998/FactorBench-Release/blob/936595160bd75a2924aebcb792d96624d88e1ce8/factor_bench/portfolio/backtest.py#L89-L130)。主實驗設 20 日調倉、費率 10 bp。程式以目標權重和價格漂移後權重的差額絕對值加總，再取一半。現金不列入。

| 同樣標 10 bp | 程式的半換手 | 按每筆買賣金額 |
| --- | ---: | ---: |
| 現金建倉，買入 100% 淨值 | 5 bp | 10 bp |
| 全部換股，賣 100% 再買 100% | 10 bp | 20 bp |

上表「程式的半換手」欄可用作者程式重現。若成交額正好等於非現金權重變動絕對值的總和，**每筆買賣收 10 bp 等價於半換手收 20 bp**。若日內來回交易互相抵消、買賣稅率不同或部分成交，請直接用成交明細對帳。把同一數字填進兩個欄位，等於改變了實際費率。

<details>
<summary>檢驗作者程式的六個小案例，包括成交延遲與多空持倉漂移</summary>

從[固定版本](https://github.com/ZhuoHan1998/FactorBench-Release/blob/936595160bd75a2924aebcb792d96624d88e1ce8/factor_bench/portfolio/backtest.py)下載原始 <code>backtest.py</code> 到手冊目錄以外。已有 NumPy 和 pandas 的環境可在手冊根目錄執行下列命令。[檢驗程式](../scripts/check_factorbench.py)只執行指定 SHA-256 的來源，容許換行符轉換。測試資料全部合成。

~~~sh
python scripts/check_factorbench.py ../backtest.py
~~~

- 建倉與換股見上表。另設空頭占淨值 50%、年借券費 50 bp，每日扣 0.099206 bp。收盤日 t 的訊號在延遲一天時，首筆計入的報酬是 t+2。
- 兩股各占一半的純多頭，只有第一股連漲兩天、每天 10%。不調倉，第二天組合賺 5.2381%。
- 多空各半，兩股先同漲 10%，淨值不變。隔天只有多頭再漲 10%。若固定股數，多頭占淨值 55%，這天賺 **5.5%**。作者程式把多空絕對權重之和調回 1，這天賺 **5.0%**，當天記錄的換手為零。比較前要先說清維持槓桿需要哪些成交。

[論文 v1 §5](https://arxiv.org/html/2610.06947v1) 說明了固定成分股限制。[這版作者程式](https://github.com/ZhuoHan1998/FactorBench-Release/blob/936595160bd75a2924aebcb792d96624d88e1ce8/README.md#L158) 已按各日成分股選樣。這六項只驗記帳規則，沒有用新版股票池重跑論文。

</details>

## 動手試一次，借券和成交成本怎樣影響名次？

下面換用[四天合成帳本](example.csv)。**A、B 是虛構策略**，和上面的兩組論文方法沒有對應關係。先猜哪個策略的日均收益較高，再猜哪個日 Sharpe 較高。

在手冊根目錄用 Python 3.10 以上執行[試算程式](../scripts/cost_replay.py)，標準函式庫即可。第一行印結果。第二行用[圖表模板](../scripts/cost_replay.html)另存離線互動圖，瀏覽器打開後可切換口徑和費率。請指定新檔名，程式會保留原檔。

~~~sh
python scripts/cost_replay.py
python scripts/cost_replay.py --bps 12 --borrow 50 --html ../lab.html
~~~

| 費率與計費基礎 | A 淨均值 | B 淨均值 | 日 Sharpe 較高 |
| --- | ---: | ---: | --- |
| 10 bp × 買賣總額 | 3.901 | 3.901 | A |
| 12 bp × 買賣總額 | 1.901 | 3.101 | A |
| 15 bp × 買賣總額 | −1.099 | 1.901 | B |
| 12 bp × 半換手 | 7.901 | 5.501 | A |

淨均值的單位是每天幾個 bp。按買賣總額收費，A 每天平均多賺 6 bp 毛收益，也多交易 0.6 倍淨值。兩者空頭相同，借券費相抵，所以 **6 ÷ 0.6 = 10 bp** 時日均收益相等。切換成半換手，交點移到 20 bp。這兩個交點都只適用於本例的均值。

**為什麼 12 bp 時 B 賺得較多，A 的日 Sharpe 卻較高？** A 在毛收益較高的日子交易更多，費用也壓低了波動。A 的四天淨收益約為 3.501、0.301、−4.499、8.301 bp，日 Sharpe 為 0.353。B 每天成交一樣多，費用不改變波動，日 Sharpe 為 0.297。只扣掉平均費用再沿用原波動，會算錯 A。

## 換成自己的成交紀錄

把私有帳本和產出的圖表放在倉庫外。照抄 CSV 表頭，用兩個策略都有紀錄的同一批交易日。沒有交易的日子也要記，漏掉的交易日先回查，別直接取交集。程式能發現 A、B 缺日不一致，無法發現兩邊同時漏掉的日期。

| 欄位 | 每天填什麼 |
| --- | --- |
| `date`、`strategy` | YYYY-MM-DD，每天各一行 A 和 B，至少兩天 |
| `gross_bp` | 扣交易費和借券費之前的當日報酬，1% 填 100 |
| `buy_nav`、`sell_nav` | 買、賣金額各除以當日期初淨值，都填非負數，20% 填 0.2 |
| `short_nav` | 計息空頭市值的絕對值除以當日期初淨值，無空頭填 0 |

~~~sh
python scripts/cost_replay.py ../my.csv --bps 12 --borrow 50 --html ../my-lab.html
~~~

逐日淨收益（bp）= 毛收益 − 費率 × 計費成交比例 − 年借券費 × 空頭比例 ÷ 252。交易成本（transaction cost）與換手率（turnover）的單位先對齊。這裡把買賣總額除以二當作半換手對照，未從持倉反推成交。基準收益設為零，[日 Sharpe](https://web.stanford.edu/~wfsharpe/art/sr/SR.htm) 用淨收益均值除以樣本標準差，未年化。標準差為零時無定義。

**什麼會推翻結論？** 先寫下要比較的指標、樣本外期間、可交易股票池與費率範圍。若排名在合理費率內互換，就撤回「領先對費率穩健」的判斷。若改變費率會改變下單、借券有上限、或成交衝擊隨規模變化，固定成交帳本無法回答容量問題，要重跑[執行模型](../guides/market-microstructure.md)。四天的例子只夠驗算，無法判定統計顯著性。

[回到研究問題](../README.md) · [更多評測基準](../foundations/evaluation-benchmarks/overview.md) · [檢視算例測試](../scripts/test_cost_replay.py)
