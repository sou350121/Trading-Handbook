# 日本國債新聞實驗｜猜中年份，能證明回測洩漏嗎？

**不能只靠年份分組下結論。** 試跑 `content-control`，年份猜對組的平衡準確率比猜錯組高 **30 個百分點**，但同一批 80 筆觀察改日期後，**沒有任何預測改變**。這是本頁構造的反例，預測器只讀內容訊號。

[第二輯](evidence.md) · [第一輯實驗室](lab.md) · [既有手冊解構](../foundations/evaluation-benchmarks/undated-but-datable-masked-bond-market-news-and-the-limits-of-llm-backtests.md)

在手冊根目錄執行，僅需 Python 3.10+ 標準函式庫；不連網、不呼叫模型。

~~~sh
python -B benchmarks/dating.py --preset opus-primary --json
python -B benchmarks/dating.py --preset opus-strong --json
python -B benchmarks/dating.py --preset gpt-strong --json
python -B benchmarks/dating.py --preset content-control --json
python -B -m unittest discover -s benchmarks -p test_dating.py -v
~~~

| 情境 | 年份組差距 pp | following pp | 根據分組資料推導的整體 BA 範圍 % |
| --- | ---: | ---: | ---: |
| Opus，基本遮罩 | 30.8 | 28.4 | 71.3273–79.6532 |
| Opus，強遮罩 | 20.7 | 43.8 | 24.6167–90.8495 |
| GPT，強遮罩 | 7.3 | 37.1 | 27.9060–87.2303 |
| 內容品質反例，構造資料 | 30.0 | 0.0 | 65.0000–65.0000，直接逐筆計分 |

前兩個數值欄的前三列轉錄自論文表 6、表 9、§5.3；最後一欄是本實驗新算的結果。GPT 強遮罩的年份差距原報區間包含零，following 區間則不包含零。兩個診斷測量的事情不同。[原文 v1](https://arxiv.org/html/2612.28838v1)

## 證據到哪裡？

來源為 Yuki Oda、Kiyoshi Izumi，*Undated but Datable*，arXiv:2612.28838v1，2026-12-17。已核對版本頁、全文表格及作者附件。新聞與含新聞的原始回答不可再散布；附件是檢定彙總，沒有逐事件配對紀錄。因此本頁**沒有重現作者的模型請求、月群集 bootstrap 或因果識別**。[版本及附件入口](https://arxiv.org/abs/2612.28838v1)

[dating.csv](dating.csv) 只含三筆 JGB 彙總。樣本數為整數；BA、差距與區間均為一位小數轉錄。表 6 提供年份組，§4.2 提供強遮罩整體 BA，表 9／§5.3 提供 following。主樣本上漲／下跌數為 142／158，可由補充 S7 的兩期間計數相加核對。移動日期為提前 250 個交易日。[原文](https://arxiv.org/html/2612.28838v1)

[作者檢定附件](https://arxiv.org/src/2612.28838v1/anc/supplementary-data-tests.csv) 的 Opus、first、Following、balanced、F3 列為 28.36 pp，家族 Holm p=0.0056；它們分別捨入為正文的 28.4 與 0.006。附件 SHA-256：`84d156408e77480bfaf337196afddaed210fd606d408ede0d999ed015904e77c`。這是來源交叉核對，不是重新估計檢定。

## 分母實驗：為何不能按文章數加權？

令 `TP` 是上漲命中數，`TN` 是下跌命中數；`U,D` 是各自總數：

~~~text
BA = 50 × (TP/U + TN/D)
year_gap = BA(correct year) − BA(wrong year)
following = BA(shifted prediction, shifted outcome)
          − BA(undated prediction, shifted outcome)
~~~

每個年份組有自己的 `U,D`。無法解析的方向答案仍留在分母並計錯；無法解析年份的觀察只排除於年份分組。following 按假日期結果重新平衡，主樣本該結果的漲跌數是 133／167，不可套用真實結果的 142／158。[原文 §3.4、表 6、表 S17](https://arxiv.org/html/2612.28838v1)

文章數加權忽略了組內漲跌比。Opus 強遮罩的錯誤算法算得 **62.4077%**；作者報整體 **61.6%**。這不構成論文算錯的證據。

程式枚舉各組所有整數漲跌分母、命中數，保留距轉錄 BA 不超過 **0.05 pp** 的組合。再要求三組的漲跌數合計為 142／158；第三組是無法解析年份者。端點允許這組全部答錯或全部答對。JSON 的 `bound_witnesses` 給出達到兩個端點的整數計數。

這些界限在上述**包含捨入端點**的假設下可達。它們只約束分組 BA、各組樣本數及總漲跌數，**刻意不將已報整體 BA、差距欄或其他表格加入約束**。所以區間寬度是在量測分組摘要缺少多少資訊；不是作者整體分數的信賴區間，也不是洩漏貢獻的界限。中間每個實數未必都可達。

加入每組的上漲／下跌分母，界限通常會收窄；加入完整逐筆配對及月份，才可進一步重算 paired following 與群集區間。缺少這些資料時，不能把分組文章數當作獨立 Bernoulli 試驗來補造標準誤。

## 反例與撤回條件

構造反例有兩種內容品質，各 40 筆。先固定每組各 20 筆看漲、20 筆看跌的內容訊號，預測器直接沿用訊號，完全不讀日期。接著指定易辨識組每方向命中 16 筆，另一組每方向命中 10 筆。日期辨識也由內容品質決定。每筆的假日期結果設為真實結果的相反方向，改日期後仍沿用原預測。因此 30 pp 分組差距與 0 pp following 同時成立。這個例子只檢查推論邏輯，沒有擬合作者模型或歷史報酬。

**可推翻的說法**：「只要存在正的年份組差距，就已證明預測器使用未來資訊。」上述可執行反例已推翻此充分條件。相反地，反例不能推翻論文的日期干預結果，也不能證明真實模型沒有洩漏。

對新模型先凍結以下比較：同一批事件的無日期、真日期、假日期預測；日期單獨輸入；假日期對應的已實現結果；短期目標與跨模型內容難度對照。若假日期只降低準確率，卻沒有增加對假日期結果的吻合，撤回「模型跟隨假日期」的解釋。若兩種結果方向相同，該事件的準確率變化不能區分是否跟隨日期。對難度、制度與答案截斷分組後，若年份差距消失，也應縮小原來的因果解釋。

## 換成自己的彙總

複製 CSV 到倉庫外，保留完整欄位；以 `preset` 選取列：

~~~sh
python -B benchmarks/dating.py --csv /path/to/my-dating.csv --preset my-model --json
~~~

`sample_n,up_n,correct_year_n,wrong_year_n` 是整數；BA 與 pp 欄位只能有一位小數。樣本數限 4–1000，以控制枚舉成本。兩年份組各需至少兩筆，且每組需有兩種實際方向，否則 BA 不具定義。`source` 填自有資料的識別字串即可。此介面接收彙總，不假裝能由彙總重建逐筆 pairing。

程式拒絕重複列識別字、缺欄、多欄、非有限數字、不可能的分母、反向區間及不存在相容整數命中數的整體分數（包含端點之間的離散空隙）。內建 CSV 以標準化換行後的 SHA-256 鎖定；修改內建檔會失敗。明確傳入修改檔時標記 `user_data_not_paper_reproduction`；它的來源字串不能覆蓋此標記。`undated_year_n` 指「年份答案無法解析」的數量，不是沒有日期的文章數。

測試另外用六筆事件的所有標籤／預測組合暴力窮舉，獨立核對分母界限；並逐一驗證論文摘要端點證人、四個 CLI、來源標籤與錯誤輸入。
