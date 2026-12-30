"""需要 Lv2 数据的部分：4 个盘口特征，以及用逐笔成交证明一笔买单能不能全部成交。

合成数据没有逐笔，所以主流程不调用；真实数据上的结果见 docs/research_log.md。
"""

from __future__ import annotations

import numpy as np


def quote_features(bid: float, bid_vol: float, ask: float, ask_vol: float, shares: float) -> dict[str, float]:
    """价差、卖一够几笔、买一够几笔、买卖力量。"""
    return dict(spread=ask / bid - 1, ask_depth=float(np.log(ask_vol / shares)), bid_depth=float(np.log(bid_vol / shares)),
                imbalance=(bid_vol - ask_vol) / (bid_vol + ask_vol))


def prove_fill(limit: float, shares: float, quote_time: int, ask_vol: float, send_time: int, trades: dict, quotes: dict,
               delay: int = 250, live: int = 15_000, eps: float = 0.005) -> str:
    """限价买单能不能全成。时间都是毫秒。

    trades：time, price, volume, sell_cancel（卖方撤单为 True）；quotes：time, ask, ask_vol。都按时间排好。
    返回 "filled"（能证明全成）、"missed"（能证明没全成）、"unknown"（证明不了，不能当成买到）。
    """
    arrive, end = send_time + delay, send_time + delay + live
    t, p, v, c = (np.asarray(trades[k]) for k in ("time", "price", "volume", "sell_cancel"))
    c = c.astype(bool)
    i, j, k = np.searchsorted(t, quote_time, "left"), np.searchsorted(t, arrive, "right"), np.searchsorted(t, end, "right")
    gone = v[i:j][c[i:j] | (np.abs(p[i:j] - limit) < eps)].sum()                   # 下单前卖一已经被买走、撤走多少
    if ask_vol - gone >= shares:
        return "filled"
    x = ~c[j:k] & (p[j:k] > 0)
    pp, vv = p[j:k][x], v[j:k][x]
    q, a, av = (np.asarray(quotes[z]) for z in ("time", "ask", "ask_vol"))
    w = (q > arrive) & (q <= end) & (a > 0) & (a <= limit + eps / 2)
    if vv[pp < limit - eps / 2].sum() >= shares or (w.any() and av[w].max() >= shares):
        return "filled"                                                            # 之后有更低价成交够量，或盘口又出现够量的卖盘
    left = max(ask_vol - gone, 0.0)
    total = vv[pp <= limit + eps / 2].sum() + (av[w].max() if w.any() else 0.0) + left
    return "missed" if total < shares else "unknown"
