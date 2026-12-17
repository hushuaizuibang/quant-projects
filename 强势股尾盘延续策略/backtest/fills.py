"""买入价（成交）模型。研究中发现收益集中在冷门票，买入价假设对结论影响很大，所以单独成模块。

vwap_1m     T 的下一分钟成交均价；那一分钟没成交就用最近一笔成交价（最乐观，原始回测用的口径）
vwap_5m     T 之后 5 分钟里有成交的 bar 的成交均价；5 分钟都没成交就不买
high_5m     T 之后 5 分钟里有成交的 bar 的最高价（最保守：相当于每次都买在最贵的成交价）
limit_queue T 时刻在涨停价上的，挂涨停价排队，之后开过板才算买到（按涨停价）；其余按 vwap_1m
"""

from __future__ import annotations

import polars as pl

ENTRY_COLUMNS = {"vwap_1m": "e_vwap_1m", "vwap_5m": "e_vwap_5m", "high_5m": "e_high_5m"}


def apply_entry(c: pl.DataFrame, entry: str) -> pl.DataFrame:
    """给候选加上买入价 e；买不到的行 e 为空，回测时会被丢弃。"""
    if entry in ENTRY_COLUMNS:
        return c.with_columns(pl.col(ENTRY_COLUMNS[entry]).alias("e"))
    if entry == "limit_queue":
        return c.with_columns(
            pl.when(pl.col("at_lim") & pl.col("opened")).then(pl.col("e_limit"))
            .when(pl.col("at_lim")).then(None)
            .otherwise(pl.col("e_vwap_1m")).alias("e"))
    raise ValueError(f"未知的买入价模型：{entry}")


def add_returns(c: pl.DataFrame, sell: str = "next_open") -> pl.DataFrame:
    col = {"next_open": "next_open_adj", "next_close": "next_close_adj"}[sell]
    return c.with_columns((pl.col(col) / pl.col("e") - 1).alias("y"))
