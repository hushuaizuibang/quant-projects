# 数据说明

本项目不附带任何真实行情。默认用 `data/synthetic.py` 生成固定随机种子的合成市场，只用于验证流程。

## 使用自己的分钟线

把分钟线整理成“每个交易日一个 parquet”，文件名 `YYYYMMDD.parquet`，放在同一个目录，然后运行：

```bash
python main.py --source local --min1-dir /path/to/min1 --theme-file /path/to/themes.parquet
```

每个文件需要的列：

| 列 | 类型 | 说明 |
|---|---|---|
| hhmm | int | 这根 1 分钟 bar 的结束时间，例如 931 表示 09:30–09:31；上午 931–1130，下午 1301–1500 |
| instrument | str | 股票代码 |
| board | str | 板块；只用“主板”（涨跌幅 10%） |
| open / high / low / close | float | 不复权价格 |
| volume | float | 成交量（股） |
| amount | float | 成交额（元） |
| adjfactor | float | 后复权因子，复权价 = 原始价 × adjfactor |

涨停价按“昨收 × 1.1，四舍五入到分”计算。涨跌幅 5% 的股票涨不到 95% 的买点，不会触发。

## 题材名单（可选）

`themes.parquet`：`date`（名单日期）、`instrument`、`theme` 三列，一只股票可以属于多个题材。
程序对每个交易日只用**这一天以前**最近一次的名单。没有这个文件时，9 个题材特征为空，其他照常运行。

## 缓存

`data/cache/` 保存算好的候选买点，已在 `.gitignore` 中排除。改了触发、特征或卖法以后，用 `--rebuild` 重新计算。
