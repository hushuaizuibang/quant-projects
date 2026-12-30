"""次日怎么卖。"tail" 次日 14:55，"open" 次日开盘，其余是看次日情况的规则。

看次日情况：封着涨停不卖，打开就卖；高开 3% 以上按设置开盘卖或继续拿；其余高开从最高点回落 trail 就卖，最晚 14:55；
低开拿到第 low_end 分钟，期间比开盘价再跌 low_stop 就先卖。
"""

from __future__ import annotations

import itertools

import numpy as np

from config import ExitConfig


def exit_rules(cfg: ExitConfig) -> list:
    return ["tail", "open"] + [(h, t, a, b) for h, t, (a, b) in itertools.product(cfg.high_open, cfg.trail, cfg.low_open)]


def rule_name(r) -> str:
    if isinstance(r, str):
        return {"tail": "次日尾盘卖", "open": "次日开盘卖"}[r]
    h, t, a, b = r
    low = "开盘卖" if a == 0 else f"第 {a} 分钟卖（再跌 {b:.0%} 先卖）"
    return f"高开 3% {'开盘卖' if h == 'open' else '继续拿'}，回落 {t:.0%} 卖；低开{low}"


def sell_minute(rule, o: np.ndarray, h: np.ndarray, c: np.ndarray, pre: float, up: float, cfg: ExitConfig, first: bool = True):
    """返回在第几根 bar 的开盘卖出；None 表示今天一直封着涨停，留到下一天。首日没卖掉的，之后开盘就卖。"""
    sealed = c >= up - 0.005
    if o[0] >= up - 0.005 and sealed[0]:                                           # 开盘封着：打开才卖
        k = np.nonzero(~sealed[:cfg.tail_minute])[0]
        return int(k[0]) + 1 if len(k) else None
    if rule == "open" or not first:
        return 0
    if rule == "tail":
        return cfg.tail_minute
    high, trail, low_end, low_stop = rule
    gap = o[0] / pre - 1
    if (gap >= cfg.gap_high and high == "open") or (gap < 0 and low_end == 0):
        return 0
    if gap >= 0:
        end, stop = cfg.tail_minute, c <= np.maximum.accumulate(h) * (1 - trail) + 1e-9
    else:
        end, stop = low_end, c <= o[0] * (1 - low_stop) + 1e-9
    k = np.nonzero(stop[:end - 1])[0]
    return int(k[0]) + 1 if len(k) else end                                        # 看到以后下一分钟才卖
