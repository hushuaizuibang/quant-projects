"""读取分钟线，构造每天的日度表（昨收、涨停价、收盘、次日开盘/收盘）。

分钟线格式：每个交易日一个 parquet，文件名为 YYYYMMDD.parquet，列：
  date, hhmm, instrument, board, open, high, low, close, volume, amount, vwap, adjfactor
  - hhmm：这根 1 分钟 bar 的结束时间，例如 931 表示 09:30-09:31
  - 价格为不复权价，adjfactor 为后复权因子；复权价 = 原始价 × adjfactor
  - volume 单位为股，amount 单位为元
可选：data/cache/stocks.parquet（instrument, board, is_st），没有就当作全部非 ST。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

EPS = 1e-6


def list_days(min1_dir: Path, start: int | None = None, end: int | None = None) -> list[int]:
    days = sorted(int(p.stem) for p in Path(min1_dir).glob("*.parquet") if p.stem.isdigit())
    return [d for d in days if (start is None or d >= start) and (end is None or d <= end)]


def read_day(min1_dir: Path, d: int, columns: list[str] | None = None, boards: tuple[str, ...] | None = None) -> pl.DataFrame:
    cols = None if columns is None else list(dict.fromkeys(columns + (["board"] if boards else [])))
    df = pl.read_parquet(Path(min1_dir) / f"{d}.parquet", columns=cols)
    if boards:
        df = df.filter(pl.col("board").is_in(list(boards)))
    return df


def load_stocks(cache_dir: Path) -> pl.DataFrame | None:
    p = Path(cache_dir) / "stocks.parquet"
    return pl.read_parquet(p) if p.exists() else None


def limit_price(pre_close: pl.Expr, pct: pl.Expr) -> pl.Expr:
    """交易所口径的涨停价：昨收 × (1 + 涨跌幅)，四舍五入到分。"""
    return ((pre_close * (1 + pct) * 100 + 0.5 + EPS).floor() / 100)


def day_summary(min1_dir: Path, d: int, boards: tuple[str, ...]) -> pl.DataFrame:
    g = "instrument"
    m = read_day(min1_dir, d, ["instrument", "hhmm", "open", "high", "low", "close", "volume", "amount", "adjfactor"], boards)
    return (m.sort([g, "hhmm"]).group_by(g).agg(
        pl.col("board").first(), pl.col("adjfactor").first().alias("af"),
        pl.col("open").first().alias("open_raw"), pl.col("close").last().alias("close_raw"),
        pl.col("high").max().alias("high_raw"), pl.col("amount").sum().alias("day_amount"),
        pl.col("volume").sum().alias("day_volume"))
        .with_columns(pl.lit(d).cast(pl.Int64).alias("date")))


def build_daily(min1_dir: Path, days: list[int], boards: tuple[str, ...], limit_pct: dict, st_limit: float,
                stocks: pl.DataFrame | None = None, n_jobs: int = 4) -> pl.DataFrame:
    """每天每只股票一行：昨收（复权一致）、涨停价、是否尾盘封板、下一个有交易的日子的开盘/收盘（复权）。"""
    from joblib import Parallel, delayed
    parts = Parallel(n_jobs=n_jobs)(delayed(day_summary)(min1_dir, d, boards) for d in days)
    s = pl.concat(parts).sort(["instrument", "date"])
    g = "instrument"
    s = s.with_columns(
        pl.col("close_raw").shift(1).over(g).alias("_pc"), pl.col("af").shift(1).over(g).alias("_paf"),
        pl.col("date").shift(1).over(g).alias("prev_date"))
    # 停牌后复牌的第一天也用上一次有交易那天的收盘作为昨收（按复权因子换算到今天的口径）
    s = s.with_columns((pl.col("_pc") * pl.col("_paf") / pl.col("af")).alias("pre_close"))
    if stocks is not None:
        s = s.join(stocks.select(g, "is_st"), on=g, how="left").with_columns(pl.col("is_st").fill_null(0))
    else:
        s = s.with_columns(pl.lit(0).cast(pl.Int8).alias("is_st"))
    s = s.with_columns(
        pl.when(pl.col("is_st") == 1).then(pl.lit(st_limit))
        .otherwise(pl.col("board").replace_strict(limit_pct, default=0.10, return_dtype=pl.Float64)).alias("limit"))
    s = s.with_columns(limit_price(pl.col("pre_close"), pl.col("limit")).alias("up_price"))
    s = s.with_columns(
        (pl.col("close_raw") >= pl.col("up_price") - 0.005).cast(pl.Int8).alias("seal_close"),
        (pl.col("open_raw") * pl.col("af")).alias("open_adj"), (pl.col("close_raw") * pl.col("af")).alias("close_adj"))
    # 次日（停牌则复牌日）的价格：同一只股票下一行
    s = s.with_columns(pl.col("date").shift(-1).over(g).alias("label_date"),
                       pl.col("open_adj").shift(-1).over(g).alias("next_open_adj"),
                       pl.col("close_adj").shift(-1).over(g).alias("next_close_adj"))
    return s.drop("_pc", "_paf").drop_nulls("pre_close")


def finite(cols: list[str]) -> list[pl.Expr]:
    return [pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c) for c in cols]


def minute_index(hhmm: pl.Expr) -> pl.Expr:
    """hhmm → 交易分钟序号（去掉 11:30-13:00 午休），用于计算“撑了多少分钟”。"""
    m = (hhmm // 100) * 60 + hhmm % 100
    return pl.when(hhmm >= 1300).then(m - 90).otherwise(m)


def minute_index_np(hhmm):
    hhmm = np.asarray(hhmm)
    m = (hhmm // 100) * 60 + hhmm % 100
    return np.where(hhmm >= 1300, m - 90, m)
