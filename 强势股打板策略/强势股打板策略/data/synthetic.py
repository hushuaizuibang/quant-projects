"""固定随机种子的合成市场，用于离线验证完整流程。

合成市场里刻意埋入的规律：
  真拉升：当天热点题材里的票，拉升时放量大，容易封板，次日倾向高开；
  假拉升：跟风的票，拉升时放量小，冲高后回落，次日倾向低开；
  大盘很差的日子，假拉升更多。
这样能检验流程能不能把它找出来。合成结果只用于验收流程，不代表真实市场。
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from data.loader import DayData, round_cent

NB = 240


def trading_days(start: int, n: int) -> list[int]:
    d, out = date(start // 10000, start // 100 % 100, start % 100), []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.year * 10000 + d.month * 100 + d.day)
        d += timedelta(days=1)
    return out


class SyntheticMarket:
    def __init__(self, n_stocks: int = 400, n_days: int = 480, n_themes: int = 24, start: int = 20230103, seed: int = 42):
        self.codes = np.array([f"SYN{i:04d}" for i in range(n_stocks)])      # 合成代码，避免和真实股票混淆
        self.days = trading_days(start, n_days)
        self.seed, self.k = seed, n_themes
        r = np.random.default_rng(seed)
        self.theme = np.zeros((n_stocks, n_themes), bool)
        for i in range(n_stocks):
            self.theme[i, r.choice(n_themes, 2, replace=False)] = True

    def themes(self, d: int) -> np.ndarray:
        return self.theme

    def __iter__(self):
        r = np.random.default_rng(self.seed + 1)
        n = len(self.codes)
        liq = np.exp(r.normal(np.log(900), 0.7, n))                             # 每分钟平均成交手数
        sig = r.uniform(0.012, 0.022, n)
        prof = 1 + 1.5 * np.exp(-np.arange(NB) / 15) + 0.8 * np.exp(-(NB - 1 - np.arange(NB)) / 10)
        prof /= prof.mean()
        pre, carry = r.uniform(5, 40, n).round(2), np.zeros(n)
        for d in self.days:
            up, dn = round_cent(pre * 1.1), round_cent(pre * 0.9)
            mk = r.normal(0.0, 0.009)                                          # 当天大盘
            hot = r.choice(self.k, 2, replace=False)
            inhot = self.theme[:, hot].any(1)
            real = r.random(n) < np.where(inhot, 0.050, 0.020)
            fake = ~real & (r.random(n) < (0.040 if mk > -0.006 else 0.075))
            s = sig / np.sqrt(NB)
            x = r.normal(0, 1, (n, NB)) * s[:, None] + mk / NB + np.where(inhot, 0.006, 0)[:, None] / NB
            vm = np.ones((n, NB))
            for i in np.nonzero(real | fake)[0]:
                a, k = int(r.integers(6, 190)), int(r.integers(8, 20))
                a = min(a, NB - k - 5)
                x[i, a:a + k] += (r.uniform(0.045, 0.085) if real[i] else r.uniform(0.042, 0.078)) / k
                vm[i, a:a + k] *= r.uniform(2.5, 8) if real[i] else r.uniform(2, 7)
                x[i, a + k:] += (r.uniform(-0.045, 0.032) if real[i] else -r.uniform(0.008, 0.055)) / (NB - a - k)
            o0 = np.clip(pre * (1 + carry + mk * 0.3 + r.normal(0, 0.005, n)), dn, up)
            c = np.clip(o0[:, None] * np.exp(np.cumsum(x, 1)), dn[:, None], up[:, None])
            hitn = np.maximum.accumulate(c >= up[:, None] - 0.005, 1) & real[:, None] & (r.random(n) < 0.5)[:, None]
            c = np.where(hitn, up[:, None], c).round(2)                           # 真拉升碰到涨停后多半封住
            o = np.concatenate([o0[:, None], c[:, :-1]], 1).round(2)
            w = np.abs(r.normal(0, 1, (n, NB))) * s[:, None] * 0.5
            h = np.minimum((np.maximum(o, c) * (1 + w)).round(2), up[:, None])
            lo = np.maximum((np.minimum(o, c) * (1 - w)).round(2), dn[:, None])
            v = r.poisson(liq[:, None] * prof * vm * np.exp(r.normal(0, 0.3, (n, NB)))) * 100.0
            sealed = (o >= up[:, None] - 0.005) & (lo >= up[:, None] - 0.005)
            v = np.where(sealed, v * 0.05, v)
            yield DayData(d, pre.copy(), up, o, h, lo, c, v, v * (o + h + lo + c) / 4)
            end = c[:, -1] >= up - 0.005
            carry = np.where(real, r.normal(np.where(end, 0.008, -0.004), 0.032), np.where(fake, r.normal(-0.006, 0.024, n), 0.0))
            pre = c[:, -1].copy()
