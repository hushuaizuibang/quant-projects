import numpy as np

from backtest.exits import sell_minute
from config import ExitConfig

C = ExitConfig()
RULE = ("hold", 0.02, 120, 0.04)


def bars(v=10.0):
    return np.full(240, v), np.full(240, v), np.full(240, v)


def test_open_high_trailing_stop():
    o, h, c = bars(10.2)
    h[30], c[30], c[31] = 10.6, 10.5, 10.38                        # 从最高 10.6 回落 2.08%
    assert sell_minute(RULE, o, h, c, 10, 11, C) == 32
    c[31:] = 10.45                                    # 没到 2%，拿到 14:55
    assert sell_minute(RULE, o, h, c, 10, 11, C) == 235


def test_open_low_waits_until_noon_or_stop():
    o, h, c = bars(9.9)
    assert sell_minute(RULE, o, h, c, 10, 11, C) == 120
    c[20] = 9.9 * 0.96
    assert sell_minute(RULE, o, h, c, 10, 11, C) == 21


def test_limit_up_open_holds_until_broken():
    o, h, c = bars(11.0)
    assert sell_minute(RULE, o, h, c, 10, 11, C) is None        # 封一整天，留到下一天
    c[40] = 10.9
    assert sell_minute(RULE, o, h, c, 10, 11, C) == 41


def test_sell_after_seeing_it():
    """卖出永远在看到条件的下一分钟；条件之后的价格不影响决定。"""
    o, h, c = bars(10.2)
    c[31] = 9.9
    k = sell_minute(RULE, o, h, c, 10, 11, C)
    h[k:], c[k:] = 20, 20
    assert sell_minute(RULE, o, h, c, 10, 11, C) == k == 32
