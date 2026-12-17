"""日度回测：每天在候选里按指定顺序挑前 K 只，每只 1/K 资金，次日卖出，扣往返成本。

没买满 K 只的日子，剩余资金空着（收益为 0），这样“每天最多 K 只”和“每天固定资金”是同一个口径。
注意：不要用“所有事件一起平均”的收益代替这个回测——热门日子事件多、次日也普遍好，事件平均会被它们带偏。
"""

from __future__ import annotations

import polars as pl


def pick(c: pl.DataFrame, k: int, order: tuple[str, ...] = ("trig",), descending: tuple[bool, ...] | None = None) -> pl.DataFrame:
    desc = list(descending) if descending else [False] * len(order)
    c = c.drop_nulls(["e", "y"])
    return (c.sort(["date", *order, "instrument"], descending=[False, *desc, False], nulls_last=True)
            .group_by("date", maintain_order=True).head(k))


def daily_returns(picks: pl.DataFrame, days: pl.DataFrame, k: int, cost: float) -> pl.DataFrame:
    """days: 回测区间内全部交易日（一列 date）。返回 date, r（当天组合收益）, n（买了几只）。"""
    d = picks.group_by("date").agg(((pl.col("y") - cost).sum() / k).alias("r"), pl.len().alias("n"))
    return days.select("date").join(d, on="date", how="left").fill_null(0).sort("date")


def run(c: pl.DataFrame, days: pl.DataFrame, k: int, cost: float, order=("trig",), descending=None):
    p = pick(c, k, order, descending)
    return daily_returns(p, days, k, cost), p
