# 合成数据验收

以下文件均由固定随机种子 42 的合成样本生成。52 个测试工作日，59 组组合口径，共 3,068 行日收益。运行环境为 Python 3.12、NumPy 2.3.5、pandas 2.2.3、scikit-learn 1.8.0、LightGBM 4.7.0、CatBoost 1.2.10、XGBoost 3.5.0。不同依赖版本的训练结果可能变化。

| 文件 | 核对方法 |
|---|---|
| [summary.csv](demo/summary.csv) | 年化、累计、夏普、回撤、日胜率、平均资金使用比例 |
| [daily.csv](demo/daily.csv) | 组合每日的持股目标数、使用比例、净收益 |
| [monthly.csv](demo/monthly.csv) | 按年月汇总日净收益 |
| [ranker_orders.csv](demo/ranker_orders.csv) | 按日期和模式加总 contribution，应等于 Ranker Top3 日净收益 |
| [rank_ic.csv](demo/rank_ic.csv) | 每天 14 个因子及模型分数的截面秩相关 |
| [events.csv](demo/events.csv) | 事件数、封板比例与每事件平均净基点 |

收益和比例用小数表示，net_bp 使用基点。open 为开盘，vwap10 / vwap30 为全额均价，cap10 / cap30 为对应容量限制。历史行情实验见[档案](../docs/archive.md)。
