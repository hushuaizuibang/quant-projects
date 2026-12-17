# 数据说明

本项目不附带任何真实行情。默认用 `data/synthetic.py` 生成固定随机种子的合成分钟线，只用于验证流程。

## 使用自己的分钟线

把分钟线整理成“每个交易日一个 parquet”，文件名 `YYYYMMDD.parquet`，放在同一个目录，然后运行：

```bash
python main.py --source local --min1-dir /path/to/min1 --start 20230101 --end 20261231
```

每个文件需要的列：

| 列 | 类型 | 说明 |
|---|---|---|
| date | int | 交易日，例如 20240102 |
| hhmm | int | 这根 1 分钟 bar 的结束时间，例如 931 表示 09:30-09:31；上午 931-1130，下午 1301-1500 |
| instrument | str | 股票代码 |
| board | str | 板块，例如“主板”；只保留 `config.DataConfig.boards` 里的板块 |
| open / high / low / close | float | 不复权价格 |
| volume | int | 成交量（股） |
| amount | float | 成交额（元） |
| vwap | float | 这根 bar 的成交均价 |
| adjfactor | float | 后复权因子，复权价 = 原始价 × adjfactor |

可选：`data/cache/stocks.parquet`（instrument, board, is_st），用于给 ST 股票按 5% 计算涨停价；没有这个文件时全部按非 ST 处理。

## 缓存

`data/cache/` 下会生成日度表、触发事件和决策时刻状态的缓存（已在 `.gitignore` 中排除）。改了触发参数后用 `--rebuild` 重新计算。
