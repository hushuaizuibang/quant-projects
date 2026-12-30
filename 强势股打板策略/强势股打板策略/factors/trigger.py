"""打板触发：盘中第一次涨到涨停价的 level 倍，下一分钟买入。"""

from __future__ import annotations

import numpy as np

from config import EntryConfig
from data.loader import DayData


def first_touch(day: DayData, level: float, cfg: EntryConfig) -> tuple[np.ndarray, np.ndarray]:
    """返回 (股票编号, 触发的那根 bar)。每只股票每天最多一次；太早就冲过去的整天不买。"""
    with np.errstate(invalid="ignore"):
        hit = day.high >= day.up[:, None] * level - 1e-6
    m = np.where(hit.any(1), hit.argmax(1), 999)
    s = np.nonzero((m >= cfg.first_minute) & (m < cfg.last_minute) & np.isfinite(day.pre))[0]
    o = np.argsort(m[s], kind="stable")
    return s[o], m[s][o]


def entry_price(day: DayData, s: np.ndarray, m: np.ndarray, level: float, cfg: EntryConfig):
    """下一分钟开盘价买。返回 (买价, 能不能买, 下一分钟成交额)。已经一下冲过去的不追，涨停价上的买不到。"""
    p = day.open[s, m + 1]
    with np.errstate(invalid="ignore"):
        ok = (p <= day.up[s] * (level + cfg.chase_band) + 1e-6) & (p < day.up[s] - 0.005) & (day.volume[s, m + 1] > 0)
    return p, ok, day.amount[s, m + 1]
