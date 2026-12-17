"""日内强势股的“触发”事件。

一只股票在 [t_start, t_end] 内第一次同时满足：
  相对昨收涨幅 > ret_th，量比 > vol_ratio_th（截至此刻累计成交量 / 过去 N 天同一时刻累计量的平均），
  截至此刻累计成交额 > min_amount，此刻不在涨停价上（封死的买不到）
的那一分钟记为触发。每只股票每天最多触发一次。全部计算只用这一分钟及以前的数据。
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from data.loader import read_day


def cum_volume_by_minute(min1_dir: Path, d: int, boards) -> pl.DataFrame:
    m = read_day(min1_dir, d, ["instrument", "hhmm", "volume"], boards).sort(["instrument", "hhmm"])
    return m.select("instrument", "hhmm", pl.col("volume").cum_sum().over("instrument").alias("cv"))


def minute_panel(min1_dir: Path, d: int, hist_days: list[int], day_info: pl.DataFrame, boards) -> pl.DataFrame:
    """当天每只股票每分钟：涨幅、累计成交量/额、量比、是否在涨停价上。day_info: instrument, pre_close, up_price, limit。"""
    g = "instrument"
    m = (read_day(min1_dir, d, ["instrument", "hhmm", "open", "high", "low", "close", "volume", "amount", "vwap",
                                "adjfactor"], boards)
         .sort([g, "hhmm"]).join(day_info, on=g, how="inner"))
    hist = None
    if hist_days:
        hist = (pl.concat([cum_volume_by_minute(min1_dir, h, boards) for h in hist_days])
                .group_by([g, "hhmm"]).agg(pl.col("cv").mean().alias("hist_cv"), pl.len().alias("n_hist")))
    m = m.with_columns(pl.col("volume").cum_sum().over(g).alias("cum_vol"),
                       pl.col("amount").cum_sum().over(g).alias("cum_amt"))
    if hist is not None:
        m = m.join(hist, on=[g, "hhmm"], how="left")
    else:
        m = m.with_columns(pl.lit(None, dtype=pl.Float64).alias("hist_cv"), pl.lit(0).alias("n_hist"))
    return m.with_columns(
        (pl.col("close") / pl.col("pre_close") - 1).alias("ret_pre"),
        (pl.col("cum_vol") / pl.col("hist_cv")).alias("vol_ratio"),
        (pl.col("close") >= pl.col("up_price") - 0.005).cast(pl.Int8).alias("at_limit"))


def first_trigger(panel: pl.DataFrame, t_start: int, t_end: int, ret_th: float, vol_ratio_th: float,
                  min_amount: float, min_hist: int = 3) -> pl.DataFrame:
    cand = panel.filter((pl.col("hhmm") >= t_start) & (pl.col("hhmm") <= t_end)
                        & (pl.col("ret_pre") > ret_th) & (pl.col("vol_ratio") > vol_ratio_th)
                        & (pl.col("n_hist") >= min_hist) & (pl.col("cum_amt") > min_amount)
                        & (pl.col("at_limit") == 0))
    return (cand.sort(["instrument", "hhmm"]).group_by("instrument").first()
            .select("instrument", pl.col("hhmm").alias("trig"), pl.col("ret_pre").alias("trig_ret"),
                    pl.col("vol_ratio").alias("trig_vol_ratio"), pl.col("cum_amt").alias("trig_amt")))


def day_events(min1_dir: Path, d: int, hist_days: list[int], day_info: pl.DataFrame, tcfg, boards) -> pl.DataFrame:
    panel = minute_panel(min1_dir, d, hist_days, day_info, boards)
    ev = first_trigger(panel, tcfg.t_start, tcfg.t_end, tcfg.ret_th, tcfg.vol_ratio_th, tcfg.min_amount,
                       min_hist=min(3, len(hist_days)))
    return ev.with_columns(pl.lit(d).cast(pl.Int64).alias("date"))


def build_events(min1_dir: Path, days: list[int], daily: pl.DataFrame, tcfg, boards, n_jobs: int = 4) -> pl.DataFrame:
    from joblib import Parallel, delayed
    jobs = []
    for i, d in enumerate(days):
        if i < tcfg.hist_days:
            continue
        info = daily.filter(pl.col("date") == d).select("instrument", "pre_close", "up_price", "limit")
        jobs.append((d, days[i - tcfg.hist_days:i], info))
    parts = Parallel(n_jobs=n_jobs)(delayed(day_events)(min1_dir, d, h, info, tcfg, boards) for d, h, info in jobs)
    parts = [p for p in parts if p.height]
    return pl.concat(parts).sort(["date", "trig", "instrument"]) if parts else pl.DataFrame()
