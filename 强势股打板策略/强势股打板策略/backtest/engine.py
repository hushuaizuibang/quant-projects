"""连续账户：固定初始资金，最多同时拿几只，每只固定金额，不逐年重置。谁先触发先买谁，满了就不买。"""

from __future__ import annotations

import numpy as np

from backtest.fills import fee


def run(date, minute, code, price, shares, sold, sell_minute, sell_price, priority, pick, cash: float = 200_000.0, slots: int = 5) -> dict:
    """pick 是买入信号（布尔）。同一分钟先卖后买，同一分钟的信号先买 priority 大的。已经拿着的不重复买。

    返回 trades（实际买入并且卖掉的行号）、pnl（每笔赚亏元）、bought（买入笔数）。
    """
    ix = np.nonzero(pick)[0]
    ix = ix[np.argsort(-np.nan_to_num(priority[ix], nan=-1e9), kind="stable")]
    pay = shares * price
    cost = pay + fee(date, pay, False)
    with np.errstate(invalid="ignore"):
        back = shares * sell_price
        back = back - fee(np.where(sold < 99999999, sold, 20240101), back, True)
    ev = [(int(date[i]) * 1000 + int(minute[i]), 1, r, i) for r, i in enumerate(ix)]
    ev += [(int(sold[i]) * 1000 + int(sell_minute[i]), 0, r, i) for r, i in enumerate(ix) if np.isfinite(sell_price[i])]
    ev.sort()
    held, done, bought = {}, [], 0
    for _, buy, _, i in ev:
        c = code[i]
        if buy:
            if c in held or len(held) >= slots or cash < cost[i]:
                continue
            held[c], cash, bought = i, cash - cost[i], bought + 1
        elif held.get(c) == i:
            del held[c]
            cash += back[i]
            done.append(i)
    t = np.array(done, int)
    return dict(trades=t, pnl=back[t] - cost[t], ret=(back[t] / cost[t] - 1) * 100, bought=bought)
