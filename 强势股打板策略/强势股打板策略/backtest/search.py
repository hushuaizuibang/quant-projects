"""找组合，以及最重要的两道检验：先选后考、打乱分数再找一遍。"""

from __future__ import annotations

import itertools

import numpy as np

from backtest import engine, metrics, rules


class Book:
    """一个买点、一个训练目标的全部数组。"""

    def __init__(self, x, ev, n_rules: int):
        g = lambda k: x[k].to_numpy()
        self.date, self.minute, self.code, self.price, self.shares = g("date"), g("minute"), np.array(x["code"].to_list()), g("price"), g("shares")
        self.wide, self.prev, self.ev = g("wide"), g("prev_now"), ev
        self.d, self.t, self.p = ([g(f"{a}{k}") for k in range(n_rules)] for a in "dtp")

    def run(self, pick, k: int, cash: float, slots: int, ev=None, price=None, minute=None, shares=None):
        price, minute, shares = self.price if price is None else price, self.minute if minute is None else minute, self.shares if shares is None else shares
        return engine.run(self.date, minute, self.code, price, shares, self.d[k], self.t[k], self.p[k], self.ev if ev is None else ev, pick, cash, slots)


def grid(books: dict, cfg, n_rules: int, days, per, names, start: int, shuffle: int | None = None):
    """返回 (组合列表, 每期收益, 每期笔数)。shuffle 给了就把同一天的分数随便换给别的票。"""
    keys, R, N = [], [], []
    s, a, r = cfg.search, cfg.account, cfg.rule
    for (lv, tg), b in books.items():
        ev = b.ev
        if shuffle is not None:
            q = np.random.default_rng([shuffle, int(lv * 100), len(tg)])
            ev = ev[np.lexsort((q.random(len(ev)), b.date))]
        for br, nd, sh in itertools.product(s.breadths, s.need_prev, s.shares):
            pick = rules.select(b.date, ev, b.wide, b.prev, br, nd, sh, r.window, r.min_days, start)
            for k in range(n_rules):
                z = metrics.summary(b.run(pick, k, a.cash, a.slots, ev), b.date, b.d[k], days, per, names, a.cash)
                keys.append((lv, tg, br, nd, sh, k))
                R.append(z["ret"])
                N.append(z["count"])
    return keys, np.array(R), np.array(N)


def score(R, N, weights, min_trades: int):
    return np.where((N >= min_trades).all(1), (R * np.asarray(weights)).sum(1), -9.0)


def select_then_test(R, N, names, min_trades: int, top: int = 20) -> list[dict]:
    """只用前面的时期挑，看后面没见过的时期。"""
    ok = np.nonzero((N >= min_trades).all(1))[0]
    out = []
    for k in range(1, len(names)):
        w = np.arange(1, k + 1) / np.arange(1, k + 1).sum()
        o = ok[np.argsort(-(R[ok, :k] * w).sum(1), kind="stable")]
        out.append({"用来挑的时期": "、".join(names[:k]), "考试的时期": names[k], "第一名": float(R[o[0], k]) if len(o) else np.nan,
                    f"前 {top} 名平均": float(R[o[:top], k].mean()) if len(o) else np.nan, "不挑，全部平均": float(R[ok, k].mean()) if len(ok) else np.nan})
    return out
