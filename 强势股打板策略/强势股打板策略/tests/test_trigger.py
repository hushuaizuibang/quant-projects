import numpy as np

from config import EntryConfig
from factors.trigger import entry_price, first_touch
from helpers import flat_day

CFG = EntryConfig()


def test_first_touch_once_and_time_limits():
    d = flat_day(n=4)
    d.high[0, [50, 90]] = 10.45                       # 涨停 11.00，95% = 10.45；只取第一次
    d.high[1, 0] = 10.50                              # 开盘第一分钟就冲过去：整天不买
    d.high[2, 235] = 10.60                            # 太晚
    d.high[3, 60] = 10.44                             # 差一分钱
    s, m = first_touch(d, 0.95, CFG)
    assert s.tolist() == [0] and m.tolist() == [50]


def test_entry_next_minute_and_no_chasing():
    d = flat_day(n=3)
    d.high[:, 50] = 10.45
    d.open[:, 51] = [10.46, 10.57, 11.00]             # 96% = 10.56，超过就不追；涨停价上买不到
    p, ok, _ = entry_price(d, np.arange(3), np.full(3, 50), 0.95, CFG)
    assert p[0] == 10.46 and ok.tolist() == [True, False, False]
