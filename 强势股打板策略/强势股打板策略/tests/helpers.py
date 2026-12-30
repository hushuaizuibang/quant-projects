import numpy as np

from data.loader import DayData, round_cent


def flat_day(date=20240102, n=1, pre=10.0, vol=1000.0):
    """所有价格都等于昨收的一天，测试里再改需要的地方。"""
    p, c = np.full(n, pre), np.full((n, 240), pre)
    return DayData(date, p, round_cent(p * 1.1), c.copy(), c.copy(), c.copy(), c.copy(), np.full((n, 240), vol), np.full((n, 240), vol * pre))
