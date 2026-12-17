"""Lv2 盘口和逐笔成交特征（研究中用过的定义，数据源无关）。

快照表（每只股票按时间排序）需要的列：
  instrument, ts（毫秒）, last, high_limit,
  bid_px1..bid_px10, bid_vol1..bid_vol10, ask_px1..ask_px10, ask_vol1..ask_vol10,
  total_bid_vol, total_ask_vol, wavg_bid_px, wavg_ask_px
逐笔成交表需要的列：instrument, ts（毫秒）, price, volume, side（"B" 主动买 / "S" 主动卖）

所有特征在决策时刻 T 计算，只使用 ts <= T 的快照和成交。
在合成数据上无法验证这些特征的效果，tests/ 里只检查公式和“不看未来”。
"""

from __future__ import annotations

import polars as pl

LV = range(1, 11)
BIG_TRADE = 2e5       # 单笔成交额 >= 20 万元记为大单


def _sum(cols):
    out = pl.lit(0.0)
    for c in cols:
        out = out + pl.col(c).cast(pl.Float64)
    return out


def snapshot_features(snap: pl.DataFrame) -> pl.DataFrame:
    """逐行计算盘口特征。"""
    b5, a5 = _sum([f"bid_vol{i}" for i in range(1, 6)]), _sum([f"ask_vol{i}" for i in range(1, 6)])
    b10, a10 = _sum([f"bid_vol{i}" for i in LV]), _sum([f"ask_vol{i}" for i in LV])
    mid = (pl.col("bid_px1") + pl.col("ask_px1")) / 2
    return snap.select(
        "instrument", "ts",
        ((pl.col("bid_vol1") - pl.col("ask_vol1")) / (pl.col("bid_vol1") + pl.col("ask_vol1"))).alias("l2_imb1"),
        ((b5 - a5) / (b5 + a5)).alias("l2_imb5"),
        ((b10 - a10) / (b10 + a10)).alias("l2_imb10"),
        pl.when((pl.col("bid_px1") > 0) & (pl.col("ask_px1") > 0))
          .then((pl.col("ask_px1") - pl.col("bid_px1")) / mid).alias("l2_spread"),
        ((pl.col("total_bid_vol") - pl.col("total_ask_vol"))
         / (pl.col("total_bid_vol") + pl.col("total_ask_vol"))).alias("l2_tot_imb"),
        # 全部委买的加权均价离最新价有多远（越大说明买盘挂得越低、越不坚决）
        pl.when(pl.col("last") > 0).then(1 - pl.col("wavg_bid_px") / pl.col("last")).alias("l2_wbb"),
        pl.when(pl.col("last") > 0).then(pl.col("wavg_ask_px") / pl.col("last") - 1).alias("l2_wab"),
        # 十档卖盘里，价格低于涨停价的挂单量占比
        (_sum([f"_al{i}" for i in LV]) / (b10 + a10)).alias("l2_ask_below_lim")
        if all(f"_al{i}" in snap.columns for i in LV) else pl.lit(None, dtype=pl.Float64).alias("l2_ask_below_lim"),
    )


def add_ask_below_limit(snap: pl.DataFrame) -> pl.DataFrame:
    return snap.with_columns([pl.when((pl.col(f"ask_px{i}") > 0) & (pl.col(f"ask_px{i}") < pl.col("high_limit")))
                              .then(pl.col(f"ask_vol{i}")).otherwise(0).alias(f"_al{i}") for i in LV])


def snapshot_at(snap: pl.DataFrame, pairs: pl.DataFrame) -> pl.DataFrame:
    """pairs: instrument, T（毫秒）。取每个 (instrument, T) 在 T 及以前的最后一张快照的特征。"""
    f = snapshot_features(add_ask_below_limit(snap)).sort("ts")
    p = pairs.sort("T")
    return p.join_asof(f, left_on="T", right_on="ts", by="instrument", strategy="backward") \
        .with_columns(((pl.col("T") - pl.col("ts")) / 1000).alias("l2_snap_age"))


def trade_features(trades: pl.DataFrame, pairs: pl.DataFrame) -> pl.DataFrame:
    """主动买入占比、大单净买入占比（最近 5 分钟 / 30 分钟 / 开盘至今），只用 ts <= T 的成交。"""
    t = trades.join(pairs, on="instrument").filter(pl.col("ts") <= pl.col("T")).with_columns(
        (pl.col("price") * pl.col("volume")).alias("amt"), (pl.col("side") == "B").alias("buy"))
    t = t.with_columns((pl.col("amt") >= BIG_TRADE).alias("big"))
    w5 = pl.col("ts") > pl.col("T") - 300_000
    w30 = pl.col("ts") > pl.col("T") - 1_800_000
    signed_big = pl.when(pl.col("big")).then(pl.when(pl.col("buy")).then(pl.col("amt")).otherwise(-pl.col("amt"))).otherwise(0.0)
    return t.group_by(["instrument", "T"]).agg(
        (pl.col("amt").filter(w5 & pl.col("buy")).sum() / pl.col("amt").filter(w5).sum()).alias("l2_act_buy_5m"),
        (pl.col("amt").filter(w30 & pl.col("buy")).sum() / pl.col("amt").filter(w30).sum()).alias("l2_act_buy_30m"),
        (pl.col("amt").filter(pl.col("buy")).sum() / pl.col("amt").sum()).alias("l2_act_buy_day"),
        (signed_big.filter(w5).sum() / pl.col("amt").filter(w5).sum()).alias("l2_big_net_5m"),
        (signed_big.sum() / pl.col("amt").sum()).alias("l2_big_net_day"),
        (pl.col("amt").filter(pl.col("big")).sum() / pl.col("amt").sum()).alias("l2_big_share_day"))


def ask_fill_cost(snap_row: dict, qty: int, levels: int = 5) -> tuple[float | None, int]:
    """按卖一到卖 N 档的挂单逐档吃进 qty 股，返回 (平均成交价, 实际成交股数)。用于确认冷门票的真实买入成本。"""
    left, cost = qty, 0.0
    for i in range(1, levels + 1):
        px, vol = snap_row.get(f"ask_px{i}", 0), snap_row.get(f"ask_vol{i}", 0)
        if not px or not vol:
            continue
        take = min(left, vol)
        cost += take * px
        left -= take
        if left == 0:
            break
    filled = qty - left
    return (cost / filled if filled else None), filled
