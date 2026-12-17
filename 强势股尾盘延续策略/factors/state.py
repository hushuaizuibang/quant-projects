"""决策时刻 T 的“状态”：给已触发的股票计算规则 B 需要的量、几种买入价，以及模型分支用的日内特征。

严格不看未来：
  - 回落、撑的时间、是否摸过涨停、全部日内特征 —— 只用 hhmm <= T 的 bar；
  - 买入价 —— 只用 T 之后的 bar（下单之后的成交），这是回测的成交假设，不进入选股；
  - low_after（T 之后到 14:56 的最低价）只用于“涨停排队”成交模型判断有没有开板，同样不进入选股。

回落的定义：峰值 P 从触发那根 bar 的收盘价开始，之后用每根 bar 的最高价不断刷新（先用上一根结束时的 P 判断，
再更新）；某根 bar 最低价 <= P × (1 − x) − 0.01 元，就算从高点回落了 x。mdd = 到 T 为止 (P − low − 0.01) / P 的最大值。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from data.loader import minute_index, read_day

LAST_BAR = 1456


def post_trigger_drawdown(m: pl.DataFrame) -> pl.DataFrame:
    """m: 已按 instrument, hhmm 排序、带 trig 和触发 bar 收盘价 _tc 的分钟线。返回触发之后每根 bar 的累计最大回落 mdd。"""
    g = "instrument"
    return (m.filter(pl.col("hhmm") > pl.col("trig"))
            .with_columns(pl.col("high").cum_max().shift(1).over(g).alias("_pm"))
            .with_columns(pl.max_horizontal(pl.col("_pm").fill_null(pl.col("_tc")), pl.col("_tc")).alias("_P"))
            .with_columns(((pl.col("_P") - pl.col("low") - 0.01) / pl.col("_P")).fill_nan(None).alias("_dd"))
            .with_columns(pl.col("_dd").fill_null(-1.0).cum_max().over(g).alias("mdd")))


def day_state(min1_dir: Path, d: int, ev: pl.DataFrame, decision_times: list[int], boards=None) -> pl.DataFrame:
    """ev: 当天的触发事件（instrument, trig, up_price, pre_close）。每个 (instrument, T) 一行。"""
    g = "instrument"
    m = (read_day(min1_dir, d, [g, "hhmm", "open", "high", "low", "close", "volume", "amount", "vwap", "adjfactor"], boards)
         .filter(pl.col(g).is_in(ev[g].to_list())).sort([g, "hhmm"])
         .join(ev.select(g, "trig", "up_price", "pre_close"), on=g)
         .with_columns((pl.col("vwap") * pl.col("adjfactor")).alias("adjvwap"),
                       (pl.col("close") * pl.col("adjfactor")).alias("adjclose"),
                       (pl.col("high") * pl.col("adjfactor")).alias("adjhigh"),
                       pl.col("volume").cum_sum().over(g).alias("cum_vol"),
                       pl.col("amount").cum_sum().over(g).alias("cum_amt"),
                       ((pl.col("vwap") * pl.col("volume")).cum_sum().over(g)
                        / pl.col("volume").cum_sum().over(g)).alias("day_vwap"),
                       pl.col("high").cum_max().over(g).alias("day_high"),
                       pl.col("low").cum_min().over(g).alias("day_low"),
                       (pl.col("close") / pl.col("close").shift(1).over(g)).log().alias("_lr")))
    m = m.with_columns((pl.col("close") > pl.col("day_vwap")).cast(pl.Float64).alias("_above"))
    tc = m.filter(pl.col("hhmm") == pl.col("trig")).select(g, pl.col("close").alias("_tc"))
    a = post_trigger_drawdown(m.join(tc, on=g))
    traded = (pl.col("volume") > 0) & pl.col("adjvwap").is_not_nan()
    out = []
    for T in decision_times:
        upto = m.filter(pl.col("hhmm") <= T)
        s = (a.filter(pl.col("hhmm") <= T).group_by(g).agg(pl.col("mdd").last()))
        f = upto.group_by(g).agg(
            pl.col("close").last().alias("cT"), pl.col("adjclose").last().alias("adjcT"),
            pl.col("high").max().alias("high_to_T"),
            pl.col("cum_amt").last().alias("cum_amt_T"), pl.col("cum_vol").last().alias("cum_vol_T"),
            pl.col("day_vwap").last().alias("vwap_T"), pl.col("day_high").last().alias("dayhigh_T"),
            pl.col("day_low").last().alias("daylow_T"), pl.col("_above").mean().alias("above_vwap_frac"),
            pl.col("_lr").tail(30).std().alias("rv_30"),
            (pl.col("close").last() / pl.col("close").tail(6).first() - 1).alias("ret_5m"),
            (pl.col("close").last() / pl.col("close").tail(31).first() - 1).alias("ret_30m"),
            pl.col("volume").filter(pl.col("hhmm") > 1300).sum().alias("_vpm"),
            pl.col("volume").tail(30).sum().alias("_v30"))
        after = m.filter(pl.col("hhmm") > T)
        first = after.group_by(g).agg(
            pl.col("adjvwap").filter(traded).first().alias("_fv"), pl.col("adjclose").first().alias("_fc"),
            pl.col("volume").first().alias("vol_next"), pl.col("amount").first().alias("amt_1m"),
            pl.col("high").first().alias("nh"), pl.col("low").first().alias("nl"), pl.col("close").first().alias("nc"),
            pl.col("adjfactor").first().alias("af"))
        w5 = after.filter(pl.col("hhmm").rank("ordinal").over(g) <= 5)
        five = w5.group_by(g).agg(
            pl.col("amount").sum().alias("amt_5m"),
            ((pl.col("adjvwap") * pl.col("volume")).filter(traded).sum()
             / pl.col("volume").filter(traded).sum()).alias("e_vwap_5m"),
            pl.col("adjhigh").filter(traded).max().alias("e_high_5m"))
        lo = after.filter(pl.col("hhmm") <= LAST_BAR).group_by(g).agg(pl.col("low").min().alias("low_after"))
        r = (f.join(s, on=g, how="left").join(first, on=g, how="inner").join(five, on=g, how="left")
             .join(lo, on=g, how="left").with_columns(pl.lit(T).alias("T")))
        out.append(r)
    st = pl.concat(out).join(ev.select(g, "trig", "up_price", "pre_close"), on=g)
    st = st.with_columns(
        pl.col("mdd").fill_null(0.0),
        (minute_index(pl.col("T")) - minute_index(pl.col("trig"))).alias("held"),
        (pl.col("cT") >= pl.col("up_price") - 0.005).alias("at_lim"),
        (pl.col("high_to_T") >= pl.col("up_price") - 0.005).alias("touched"),
        ((pl.col("nh") - pl.col("nl") < 1e-6) & (pl.col("nc") >= pl.col("up_price") - 0.005)).alias("yizi"),
        (pl.col("low_after") < pl.col("up_price") - 0.005).fill_null(False).alias("opened"),
        pl.col("_fv").fill_nan(None).fill_null(pl.col("_fc")).alias("e_vwap_1m"),
        pl.col("e_vwap_5m").fill_nan(None),
        (pl.col("up_price") * pl.col("af")).alias("e_limit"),
        # ---- 模型分支用的日内特征（全部只用 T 及以前）----
        (pl.col("cT") / pl.col("pre_close") - 1).alias("ret_pre_T"),
        (pl.col("cT") / pl.col("vwap_T") - 1).alias("vs_vwap"),
        (pl.col("cT") / pl.col("dayhigh_T") - 1).alias("near_high"),
        (pl.col("dayhigh_T") / pl.col("daylow_T") - 1).alias("range_T"),
        (pl.col("up_price") / pl.col("cT") - 1).alias("dist_limit"),
        (pl.col("_vpm") / pl.col("cum_vol_T")).alias("pm_vol_share"),
        (pl.col("_v30") / pl.col("cum_vol_T")).alias("last30_share"),
        pl.col("cum_amt_T").log().alias("log_amt"),
    ).with_columns(pl.lit(d).cast(pl.Int64).alias("date"))
    return st.drop("_fv", "_fc", "_vpm", "_v30")


STATE_FEATURES = ["ret_pre_T", "vs_vwap", "near_high", "range_T", "dist_limit", "pm_vol_share", "last30_share",
                  "log_amt", "above_vwap_frac", "rv_30", "ret_5m", "ret_30m", "mdd", "held", "touched",
                  "trig_ret", "trig_vol_ratio"]


def build_state(min1_dir: Path, events: pl.DataFrame, daily: pl.DataFrame, decision_times: list[int],
                boards=None, n_jobs: int = 4) -> pl.DataFrame:
    from joblib import Parallel, delayed
    ev = events.join(daily.select("date", "instrument", "up_price", "pre_close"), on=["date", "instrument"])
    ev = ev.filter(pl.col("trig") < max(decision_times))
    parts = Parallel(n_jobs=n_jobs)(delayed(day_state)(min1_dir, d, g, decision_times, boards)
                                    for (d,), g in ev.partition_by("date", as_dict=True).items())
    st = pl.concat([p for p in parts if p.height]).filter(pl.col("trig") < pl.col("T"))
    st = st.join(events.select("date", "instrument", "trig_ret", "trig_vol_ratio"), on=["date", "instrument"], how="left")
    lab = daily.select("date", "instrument", "next_open_adj", "next_close_adj", "seal_close", "label_date")
    return st.join(lab, on=["date", "instrument"], how="left").sort(["date", "T", "trig", "instrument"])
