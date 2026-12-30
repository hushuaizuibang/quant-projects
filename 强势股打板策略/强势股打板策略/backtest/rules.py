"""从候选里选出要买的：大盘开关 + 预期收益大于 0 + 在过去一段时间排前几。"""

from __future__ import annotations

import numpy as np


def rolling_top(date: np.ndarray, score: np.ndarray, share: float, window: int, min_days: int) -> np.ndarray:
    """分数在“今天以前 window 个有分数的日子”里排前 share。门槛只用以前的分数。date 从小到大。"""
    out, ok = np.zeros(len(score), bool), np.isfinite(score)
    ds = np.unique(date[ok])
    a, b = np.searchsorted(date, ds, "left"), np.searchsorted(date, ds, "right")
    for i in range(min_days, len(ds)):
        h = score[a[max(i - window, 0)]:b[i - 1]]
        out[a[i]:b[i]] = ok[a[i]:b[i]] & (score[a[i]:b[i]] >= np.quantile(h[np.isfinite(h)], 1 - share))
    return out


def select(date, ev, wide, prev_now, breadth: float, need_prev: bool, share: float, window: int, min_days: int, start: int) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        sw = (wide >= breadth) if breadth > 0 else np.ones(len(ev), bool)
        if need_prev:
            sw = sw & (prev_now > 0)
        return rolling_top(date, np.where(sw, ev, np.nan), share, window, min_days) & (ev > 0) & (date >= start)
