"""规则 B 的选股条件（B1 / B2）。输入是 factors/state.py 生成的决策时刻状态表。"""

from __future__ import annotations

import polars as pl


def rule_b(state: pl.DataFrame, decision_time: int = 1430, max_pullback: float = 0.01, min_held: int = 60,
           exclude_at_limit: bool = True, exclude_touched_limit: bool = False) -> pl.DataFrame:
    """
    B1：T 时刻从触发后最高点的回落从未超过 max_pullback、已撑 >= min_held 分钟、T 时刻不在涨停价、下一分钟不是一字板
    B2：B1 + 当天 T 以前摸过涨停的不买（exclude_touched_limit=True）
    """
    c = state.filter((pl.col("T") == decision_time) & (pl.col("mdd") < max_pullback)
                     & (pl.col("held") >= min_held) & ~pl.col("yizi"))
    if exclude_at_limit:
        c = c.filter(~pl.col("at_lim"))
    if exclude_touched_limit:
        c = c.filter(~pl.col("touched"))
    return c


def control_all(state: pl.DataFrame, decision_time: int = 1430) -> pl.DataFrame:
    """对照组：T 时刻所有已触发、可以买的票，不管有没有回落。"""
    return state.filter((pl.col("T") == decision_time) & ~pl.col("yizi") & ~pl.col("at_lim"))
