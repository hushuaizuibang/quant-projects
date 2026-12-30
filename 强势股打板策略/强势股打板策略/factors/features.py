"""触发那一刻的特征。只用触发 bar 走完以前的数据（含触发 bar），买入发生在下一根 bar。

一共 52 个，分四类：价格量能、市场、题材、个股历史与套牢盘。盘口的 4 个见 lv2_features.py（需要 Lv2 快照）。
"""

from __future__ import annotations

import numpy as np

from data.loader import DayData
from factors.history import History

PRICE = ["gain", "gap", "r1", "r5", "r10", "r30", "rng10", "low", "over", "vw", "turn", "burst", "tod", "px"]
MARKET = ["nb", "nlim", "broken", "mk", "wide", "yseal_n", "yperf"]
STOCK = ["streak", "vol20", "d1", "d5", "d20", "hi20", "nup", "nbrk", "dq", "size"]
NEW_MARKET = ["prev_now", "m5", "nseal"]
THEME = ["cex", "cbr", "clim", "clr", "c5", "cy", "cld", "crk", "cn"]
HISTORY = ["hn", "hfade", "hseal", "hret", "oup", "onear", "ovol", "h60", "l60"]
OLD = PRICE + MARKET + STOCK
ALL = OLD + NEW_MARKET + THEME + HISTORY


def build(day: DayData, hist: History, theme: np.ndarray, s: np.ndarray, m: np.ndarray) -> dict[str, np.ndarray]:
    """s、m：股票编号和触发 bar，按 m 从小到大排好。"""
    n, H = len(s), hist.stock()
    F = {k: np.full(n, np.nan) for k in ALL}
    pre, up = day.pre, day.up
    with np.errstate(all="ignore"):
        G = day.close / pre[:, None] - 1
        cv, ca = np.nancumsum(day.volume, 1), np.nancumsum(day.amount, 1)
        hh, ll = np.maximum.accumulate(day.high, 1), np.minimum.accumulate(day.low, 1)
        lim = hh >= up[:, None] - 0.005                                          # 到这一刻碰过涨停
        now = day.close >= up[:, None] - 0.005                                   # 这一刻封着涨停
        p = day.close[s, m]
        back = lambda k: np.where(m >= k, p / day.close[s, np.maximum(m - k, 0)] - 1, np.nan)
        F.update(gain=G[s, m], gap=day.open[s, 0] / pre[s] - 1, r1=back(1), r5=back(5), r10=back(10), r30=back(30), low=p / ll[s, m] - 1, over=p / hh[s, m] - 1, vw=p / (ca[s, m] / cv[s, m]) - 1,
                 turn=np.log(ca[s, m] / H["m5amt"][s]), tod=m + 1.0, px=np.log(p))
        for i in range(n):
            a, b = s[i], m[i]
            w = slice(max(b - 9, 0), b + 1)
            F["rng10"][i] = day.high[a, w].max() / day.low[a, w].min() - 1
            if b >= 10:
                v5 = day.volume[a, b - 4:b + 1].mean()
                F["burst"][i] = np.log((v5 + 1) / (cv[a, b - 5] / (b - 4) + 1))
        for k in STOCK + ["hn", "hfade", "hseal", "hret", "m5"]:
            F[k] = H[k][s].astype(float)
        F.update({k: v.astype(float) for k, v in hist.overhead(s, F["gain"]).items()})
        F["nb"] = np.searchsorted(m, m, "left").astype(float)                      # 前面（更早的分钟）已经触发了几只
        F["yseal_n"][:] = H["yseal"].sum()

        size = theme.sum(0)
        for j in np.unique(m):
            r = np.nonzero(m == j)[0]
            g = G[:, j]
            ok = np.isfinite(g)
            mk = g[ok].mean()
            F["mk"][r], F["wide"][r] = mk, (g[ok] > 0).mean()
            nl, ns = (lim[:, j] & ok).sum(), (now[:, j] & ok).sum()
            F["nlim"][r], F["nseal"][r], F["broken"][r] = nl, ns, 1 - ns / nl if nl else np.nan
            y = H["yseal"] & ok
            F["yperf"][r] = g[y].mean() if y.any() else np.nan
            y = np.isfinite(H["ygain"]) & ok
            F["prev_now"][r] = (H["ygain"][y] * (1 + g[y]) - 1).mean() if y.any() else np.nan    # 昨天触发价买的，现在赚多少
            if not size.any():
                continue
            r5 = np.where(ok, day.close[:, j] / day.close[:, max(j - 5, 0)] - 1, 0.0)
            T = theme & ok[:, None]
            ex = np.where(ok, g - mk, 0.0)
            C = [v @ T for v in (np.ones(len(g)), ex, (ex > 0).astype(float), now[:, j].astype(float), r5, H["yseal"].astype(float))]
            avg = np.where(C[0] >= 6, C[1] / C[0], np.nan)
            rank = np.sort(avg[np.isfinite(avg)])
            for i in r:
                a = s[i]
                cs = np.nonzero(T[a] & (C[0] - 1 >= 5))[0]
                F["cn"][i] = len(cs)
                if not len(cs):
                    continue
                n1 = C[0][cs] - 1                                                  # 全部去掉自己再算
                pe = (C[1][cs] - ex[a]) / n1
                b = int(pe.argmax())                                               # 最强的那个题材
                c, k = cs[b], n1[b]
                F["cex"][i], F["cbr"][i], F["c5"][i] = pe[b], (C[2][c] - (ex[a] > 0)) / k, (C[4][c] - r5[a]) / k
                F["clim"][i], F["clr"][i] = C[3][c] - now[a, j], ((C[3][cs] - now[a, j]) / n1).max()
                F["cy"][i] = C[5][c] - H["yseal"][a]
                F["cld"][i] = (g[T[:, c]] > g[a]).sum() / k                          # 题材里涨得比自己多的占几成
                F["crk"][i] = np.searchsorted(rank, pe[b]) / max(len(rank), 1)
    return F
