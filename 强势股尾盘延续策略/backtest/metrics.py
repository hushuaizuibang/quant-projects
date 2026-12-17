"""绩效指标。"""

from __future__ import annotations

import numpy as np
import polars as pl


def nav(r: np.ndarray) -> np.ndarray:
    return np.cumprod(1 + np.asarray(r, dtype=float))


def max_drawdown(r) -> float:
    v = nav(r)
    if len(v) == 0:
        return float("nan")
    return float((v / np.maximum.accumulate(v) - 1).min())


def sharpe(r, days_per_year: int = 244) -> float:
    r = np.asarray(r, dtype=float)
    if len(r) < 2 or r.std() == 0:
        return float("nan")
    return float(r.mean() / r.std() * np.sqrt(days_per_year))


def annualized(r, days_per_year: int = 244) -> float:
    r = np.asarray(r, dtype=float)
    if len(r) == 0:
        return float("nan")
    return float(nav(r)[-1] ** (days_per_year / len(r)) - 1)


def summary(daily: pl.DataFrame, picks: pl.DataFrame, cost: float, days_per_year: int = 244) -> dict:
    r = daily["r"].to_numpy()
    y = picks["y"].to_numpy() - cost if picks.height else np.array([])
    return {
        "日均": float(r.mean()) if len(r) else float("nan"),
        "年化": annualized(r, days_per_year),
        "夏普": sharpe(r, days_per_year),
        "最大回撤": max_drawdown(r),
        "累计": float(nav(r)[-1] - 1) if len(r) else float("nan"),
        "交易天占比": float((daily["n"] > 0).mean()) if len(r) else float("nan"),
        "日均只数": float(daily["n"].mean()) if len(r) else float("nan"),
        "笔数": int(picks.height),
        "每笔(扣成本)": float(y.mean()) if len(y) else float("nan"),
        "胜率": float((y > 0).mean()) if len(y) else float("nan"),
    }


def by_period(daily: pl.DataFrame, picks: pl.DataFrame, cost: float, period: str = "year", days_per_year: int = 244) -> pl.DataFrame:
    """period: year / half / month。"""
    def key(df):
        y, m = df["date"] // 10000, df["date"] // 100 % 100
        if period == "year":
            return y.cast(pl.Utf8)
        if period == "half":
            return y.cast(pl.Utf8) + pl.Series(np.where(m.to_numpy() <= 6, "H1", "H2"))
        return (df["date"] // 100).cast(pl.Utf8)
    d = daily.with_columns(key(daily).alias("p"))
    p = picks.with_columns(key(picks).alias("p")) if picks.height else picks.with_columns(pl.lit("").alias("p"))
    rows = []
    for k in sorted(d["p"].unique().to_list()):
        s = summary(d.filter(pl.col("p") == k), p.filter(pl.col("p") == k), cost, days_per_year)
        rows.append({"区间": k, **s})
    return pl.DataFrame(rows)
