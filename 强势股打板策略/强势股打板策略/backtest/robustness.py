"""规则定死以后的检查：买贵一点、晚一分钟、单个种子、换一批买、资金变大。"""

from __future__ import annotations

import numpy as np

from backtest import metrics
from backtest.fills import shares


def _row(name, z, names):
    return {"做法": name, **{f"{n} 收益": float(z["ret"][i]) for i, n in enumerate(names)}, "累计": float(z["total"]), "最大回撤": z["drawdown"], "笔数": int(z["count"].sum()), "赚的占比": z["win"], "每笔净(%)": z["per_trade"]}


def variants(b, pick, k, picker, seed_evs, late, cfg, days, per, names) -> list[dict]:
    a = cfg.account
    f = lambda name, res, d=b.d[k], c=a.cash: _row(name, metrics.summary(res, b.date, d, days, per, names, c), names)
    out = [f("定死的规则", b.run(pick, k, a.cash, a.slots))]
    for s in (0.1, 0.2):
        out.append(f(f"每只买贵 {s}%", b.run(pick, k, a.cash, a.slots, price=b.price * (1 + s / 100))))
    out.append(f("晚一分钟买", b.run(pick & np.isfinite(late), k, a.cash, a.slots, price=late, minute=b.minute + 1, shares=shares(late, a.per_trade))))
    for i, ev in enumerate(seed_evs):
        out.append(f(f"只用种子 {cfg.model.seeds[i]}", b.run(picker(ev), k, a.cash, a.slots, ev)))
    for n in (3, 4):
        out.append(f(f"最多拿 {n} 只", b.run(pick, k, a.cash, n)))
    return out


def random_order(b, pick, k, cfg, days, per, names, times: int = 300, keep: int = 5) -> dict:
    """每天从全部信号里随便留 keep 个再买，看是不是碰巧先买到了好的。"""
    a, r, R = cfg.account, np.random.default_rng(11), []
    ix = np.nonzero(pick)[0]
    for _ in range(times):
        o = ix[np.lexsort((r.random(len(ix)), b.date[ix]))]
        rank = np.arange(len(o)) - np.searchsorted(b.date[o], b.date[o], "left")
        p = np.zeros(len(pick), bool)
        p[o[rank < keep]] = True
        R.append(metrics.summary(b.run(p, k, a.cash, a.slots), b.date, b.d[k], days, per, names, a.cash)["ret"])
    R = np.array(R)
    return {"次数": times, "每期都赚的占比": float((R > 0).all(1).mean()), **{f"{n} 赚钱的占比": float((R[:, i] > 0).mean()) for i, n in enumerate(names)}, **{f"{n} 中位数": float(np.median(R[:, i])) for i, n in enumerate(names)}}


def rank_in_day(b, pick, y, per_row, names) -> list[dict]:
    """当天第几个出现，和每笔收益的关系。"""
    ix = np.nonzero(pick & np.isfinite(y))[0]
    ix = ix[np.lexsort((-b.ev[ix], b.minute[ix], b.date[ix]))]
    rk = np.arange(len(ix)) - np.searchsorted(b.date[ix], b.date[ix], "left") + 1
    out = []
    for lab, lo, hi in (("第 1–5 个", 1, 5), ("第 6–10 个", 6, 10), ("第 11–20 个", 11, 20), ("第 21 个以后", 21, 10 ** 9)):
        g = (rk >= lo) & (rk <= hi)
        if g.any():
            out.append({"当天第几个": lab, "信号数": int(g.sum()), **{f"{n} 每笔(%)": float(y[ix[g & (per_row[ix] == i)]].mean()) if (g & (per_row[ix] == i)).any() else None for i, n in enumerate(names)}, "每笔平均(%)": float(y[ix[g]].mean())})
    return out


def capital(b, pick, k, next_amount, cfg, days, per, names, eat: float = 0.10) -> list[dict]:
    """资金变大：每只金额不能超过买入那一分钟成交额的 eat，超过的不买。"""
    out = []
    for cash, slots in ((2e5, 5), (5e5, 10), (5e5, 5), (1e6, 10), (1e6, 5), (2e6, 20), (2e6, 10), (3e6, 30), (3e6, 10)):
        per_trade = cash / slots
        n = shares(b.price, per_trade)
        ok = pick & (n * b.price <= next_amount * eat) & (n >= 100)
        z = metrics.summary(b.run(ok, k, cash, slots, shares=np.maximum(n, 100)), b.date, b.d[k], days, per, names, cash)
        out.append({**_row(f"{cash / 1e4:.0f} 万：{slots} 只 × {per_trade / 1e4:g} 万", z, names), "赚多少(万元)": float(z["total"] * cash / 1e4), "买得进的信号": float(ok.sum() / max(pick.sum(), 1))})
    return out
