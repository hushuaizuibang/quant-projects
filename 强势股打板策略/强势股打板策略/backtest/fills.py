"""成交假设和费用。单独成模块，因为打板策略的结论对买价非常敏感。"""

from __future__ import annotations

import numpy as np


def fee(date, value, sell: bool):
    """佣金万 2.5（最低 5 元）、过户费十万分之一、卖出印花税（2023-08-28 起减半）。"""
    v = np.asarray(value, float)
    tax = np.where(np.asarray(date) < 20230828, 0.001, 0.0005) if sell else 0.0
    return np.maximum(v * 0.00025, 5.0) + v * 0.00001 + v * tax


def shares(price, budget: float):
    return np.floor(budget / np.asarray(price, float) / 100 + 1e-9) * 100


def net_pct(date, price, n, sell_date, sell_price):
    """每笔净收益（%），买卖费用都扣掉。sell_price 已换算到买入日口径。"""
    price, n, sell_price = (np.asarray(v, float) for v in (price, n, sell_price))
    with np.errstate(all="ignore"):
        pay = n * price + fee(date, n * price, False)
        return ((n * sell_price - fee(sell_date, n * sell_price, True)) / pay - 1) * 100
