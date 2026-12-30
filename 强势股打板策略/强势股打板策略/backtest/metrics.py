"""账户表现。每年（或每个时期）收益率 = 当期赚的钱 / 期初的钱。"""

from __future__ import annotations

import numpy as np


def periods(days: list[int], mode: str) -> tuple[np.ndarray, list[str]]:
    """把交易日分成几个时期。year：按年；thirds：平均分三段（合成数据用）。返回每天属于第几期和名字。"""
    d = np.asarray(days)
    if mode == "year":
        y = np.unique(d // 10000)
        return np.searchsorted(y, d // 10000), [str(v) for v in y]
    k = np.minimum(np.arange(len(d)) * 3 // len(d), 2)
    return k, ["第一段", "第二段", "第三段"]


def summary(res: dict, date, sold, days: list[int], per: np.ndarray, names: list[str], cash: float) -> dict:
    t, pnl = res["trades"], res["pnl"]
    p = per[np.searchsorted(days, date[t])] if len(t) else np.zeros(0, int)
    gain = np.array([pnl[p == k].sum() for k in range(len(names))])
    cnt = np.array([(p == k).sum() for k in range(len(names))])
    r = gain / np.maximum(cash + np.cumsum(gain) - gain, 1.0)
    eq = cash + np.cumsum(np.bincount(np.searchsorted(days, sold[t]), pnl, len(days))) if len(t) else np.full(len(days), cash)
    dd = (eq / np.maximum.accumulate(np.maximum(eq, cash)) - 1).min()
    return dict(ret=r, count=cnt, total=pnl.sum() / cash, drawdown=float(dd), win=float((pnl > 0).mean()) if len(t) else np.nan, per_trade=float(res["ret"].mean()) if len(t) else np.nan, equity=eq)
