"""最重要的测试：触发以后的数据怎么改，特征都不能变。"""

import copy

import numpy as np

from config import EntryConfig
from data.synthetic import SyntheticMarket
from factors import features
from factors.history import History
from factors.trigger import first_touch


def _setup(n=90, t=40):
    mk = SyntheticMarket(120, n, 8, seed=5)
    days = list(mk)
    h = History(n, 120)
    for d in days[:t]:
        h.append(d)
    return mk, days, h


def test_features_ignore_everything_after_trigger():
    mk, days, h = _setup()
    day, n = days[40], 0
    s, m = first_touch(day, 0.95, EntryConfig())
    assert len(s) >= 3
    A = features.build(day, h, mk.themes(0), s, m)
    r = np.random.default_rng(0)
    for i in range(len(s)):                           # 把每个触发之后的行情全部改乱
        b = copy.deepcopy(day)
        for k in ("open", "high", "low", "close", "volume", "amount"):
            getattr(b, k)[:, m[i] + 1:] *= r.uniform(0.5, 1.5, (120, 239 - m[i]))
        q = m <= m[i]
        B = features.build(b, h, mk.themes(0), s[q], m[q])
        for k in features.ALL:
            np.testing.assert_allclose(A[k][i], B[k][i], rtol=1e-9, err_msg=k)
            n += 1
    assert n >= 3 * len(features.ALL)


def test_features_use_only_past_days():
    mk, days, h = _setup()
    s, m = first_touch(days[40], 0.95, EntryConfig())
    A = features.build(days[40], h, mk.themes(0), s, m)
    h2 = copy.deepcopy(h)
    for k in ("lc", "lh", "lv", "amt", "ret", "gain", "fade"):
        getattr(h2, k)[40:] = 99.0                    # 今天及以后的历史全部填成错的
    h2.next[39:] = 99.0                               # 昨天买的要今天收盘才知道结果，也不能用
    B = features.build(days[40], h2, mk.themes(0), s, m)
    for k in features.ALL:
        np.testing.assert_allclose(A[k], B[k], err_msg=k)


def test_theme_excludes_self():
    """自己涨多少，不影响题材涨幅。"""
    mk, days, h = _setup()
    day = days[40]
    s, m = first_touch(day, 0.95, EntryConfig())
    A = features.build(day, h, np.ones((120, 1), bool), s[:1], m[:1])
    g = day.close[:, m[0]] / day.pre - 1
    others = np.delete(g, s[0])
    np.testing.assert_allclose(A["cex"][0], others.mean() - g.mean(), atol=1e-12)
