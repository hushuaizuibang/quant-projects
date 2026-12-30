"""每只股票“到昨天为止”的历史。只追加已经收盘的日子，取数时只看今天以前，天然不会用到未来。"""

from __future__ import annotations

import numpy as np

from data.loader import DayData


class History:
    WIN = 60

    def __init__(self, n_days: int, n_stocks: int, level: float = 0.95):
        z = lambda: np.full((n_days, n_stocks), np.nan, np.float32)
        self.t, self.level = 0, level
        self.lc, self.lh, self.lv, self.amt = z(), z(), z(), z()               # 复权对数收盘、最高、均价；成交额
        self.ret, self.gain, self.fade = z(), z(), z()                          # 日涨幅；按触发价买到收盘；从最高回落
        self.seal, self.brk, self.hit = (np.zeros((n_days, n_stocks), bool) for _ in range(3))
        self.next = z()                                                         # 触发价买、次日收盘的涨幅，次日收盘后才写入
        self.adj, self._l = np.ones((n_days, n_stocks)), np.zeros(n_stocks)
        self._last, self._a = np.full(n_stocks, np.nan), np.ones(n_stocks)

    def adj_today(self, day: DayData) -> np.ndarray:
        with np.errstate(all="ignore"):
            r = self._last / day.pre
        return self._a * np.where(np.isfinite(r), r, 1.0)

    def append(self, day: DayData) -> None:
        t, c = self.t, day.close[:, -1]
        hi = np.nanmax(np.where(np.isfinite(day.high), day.high, -np.inf), 1)
        with np.errstate(all="ignore"):
            ok = np.isfinite(c) & np.isfinite(day.pre)
            r = np.where(ok, np.log(c / day.pre), 0.0)
            vol, amt = np.nansum(day.volume, 1), np.nansum(day.amount, 1)
            self._l = self._l + r
            self.lc[t] = np.where(ok, self._l, np.nan)
            self.lh[t] = np.where(ok, self._l - r + np.log(hi / day.pre), np.nan)
            self.lv[t] = np.where(ok & (vol > 0), self._l - r + np.log(amt / vol / day.pre), np.nan)
            self.amt[t], self.ret[t] = np.where(ok, amt, np.nan), np.where(ok, c / day.pre - 1, np.nan)
            self.seal[t] = ok & (c >= day.up - 0.005)
            self.brk[t] = ok & (hi >= day.up - 0.005) & ~self.seal[t]
            self.hit[t] = ok & (hi >= day.up * self.level - 1e-6)
            self.gain[t] = np.where(self.hit[t], c / (day.up * self.level), np.nan)
            self.fade[t] = np.where(self.hit[t], c / hi - 1, np.nan)
            if t:
                self.next[t - 1] = self.gain[t - 1] * np.exp(r) - 1
        self.adj[t] = self._a = self.adj_today(day)
        self._last = np.where(np.isfinite(c), c, self._last)
        self.t += 1

    def stock(self) -> dict[str, np.ndarray]:
        """每只股票一个数，全部是昨天收盘以后就知道的。"""
        t = self.t
        a20, a60 = max(t - 20, 0), max(t - self.WIN, 0)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m5 = np.nanmean(self.amt[max(t - 5, 0):t], 0)
                n = self.hit[a60:t].sum(0)
                st = np.zeros(self.ret.shape[1])
                run = np.ones(self.ret.shape[1], bool)
                for k in range(t - 1, max(t - 11, -1), -1):
                    run &= self.seal[k]
                    st += run
                dt = [np.nanmean(self.next[k]) if np.isfinite(self.next[k]).any() else np.nan for k in range(max(t - 6, 0), t - 1)]
                return dict(
                    streak=st, vol20=np.nanstd(self.ret[a20:t], 0), d1=self.ret[t - 1], d5=self.lc[t - 1] - self.lc[max(t - 6, 0)], d20=self.lc[t - 1] - self.lc[max(t - 21, 0)],
                    hi20=self.lc[t - 1] - np.nanmax(self.lh[a20:t], 0), nup=self.seal[a20:t].sum(0), nbrk=self.brk[a20:t].sum(0), dq=self.amt[t - 1] / m5, size=np.log(m5), m5amt=m5,
                    hn=n, hfade=np.nanmean(self.fade[a60:t], 0), hseal=np.where(n > 0, (self.seal & self.hit)[a60:t].sum(0) / np.maximum(n, 1), np.nan),
                    hret=np.nanmean(self.next[a60:max(t - 1, a60 + 1)], 0), ygain=self.gain[t - 1], yseal=self.seal[t - 1],
                    m5=np.full(self.ret.shape[1], np.nanmean(dt) if len(dt) and np.isfinite(dt).any() else np.nan))

    def overhead(self, s: np.ndarray, gain: np.ndarray) -> dict[str, np.ndarray]:
        """套牢盘：过去 60 天有多少成交额发生在现在价格的上方。s 是股票编号，gain 是现在的涨幅。"""
        t, a = self.t, max(self.t - self.WIN, 0)
        rel, am = self.lv[a:t][:, s] - self.lc[t - 1][s], np.nan_to_num(self.amt[a:t][:, s])
        p = np.log1p(gain)
        with np.errstate(all="ignore"):
            tot, up = am.sum(0), np.where(rel > p, am, 0).sum(0)
            near = np.where((rel > p) & (rel <= p + np.log(1.1)), am, 0).sum(0)
            return dict(oup=up / tot, onear=near / tot, ovol=np.log1p(up / am[-5:].mean(0)),
                        h60=p - np.nanmax(self.lh[a:t][:, s] - self.lc[t - 1][s], 0), l60=p - np.nanmin(self.lc[a:t][:, s] - self.lc[t - 1][s], 0))
