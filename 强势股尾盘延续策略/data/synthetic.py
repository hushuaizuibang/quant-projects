"""固定随机种子的合成分钟线，用于离线验证完整流程。

合成市场里刻意埋入了一个“规律”：一部分股票上午放量拉升（触发强势），之后分成两类——
  hold：下午缩量、贴着高点横盘，次日倾向高开；
  fade：冲高后回落，次日倾向低开。
这样能检验整条流程（触发 → 规则 → 回测 → 稳健性）能否把它找出来。
合成结果只用于验收流程，不能当作真实市场的结论。
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

BARS = [h * 100 + m for h in (9, 10, 11) for m in range(60) if 931 <= h * 100 + m <= 1130] + \
       [h * 100 + m for h in (13, 14, 15) for m in range(60) if 1301 <= h * 100 + m <= 1500]


def trading_days(start: int, n: int) -> list[int]:
    d = date(start // 10000, start // 100 % 100, start % 100)
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.year * 10000 + d.month * 100 + d.day)
        d += timedelta(days=1)
    return out


def _round_up(x):
    return np.floor(x * 100 + 0.5 + 1e-6) / 100


def generate(out_dir: Path, n_stocks: int = 400, n_days: int = 360, start: int = 20230103, seed: int = 42,
             p_strong: float = 0.06, p_hold: float = 0.4) -> list[int]:
    """生成 n_days 个交易日的分钟线，每天一个 parquet；另存 stocks.parquet（板块、是否 ST）。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    nb = len(BARS)
    codes = [f"SYN{i:04d}" for i in range(n_stocks)]          # 合成代码，避免和真实股票混淆
    is_st = rng.random(n_stocks) < 0.03
    limit = np.where(is_st, 0.05, 0.10)
    liq = np.exp(rng.normal(np.log(300), 0.9, n_stocks))          # 每分钟平均成交手数
    sig = rng.uniform(0.015, 0.03, n_stocks)                         # 日内波动率
    prof = 1.0 + 1.5 * np.exp(-np.arange(nb) / 15) + 0.8 * np.exp(-(nb - 1 - np.arange(nb)) / 10)
    prof = prof / prof.mean()
    pl.DataFrame({"instrument": codes, "board": ["主板"] * n_stocks, "is_st": is_st.astype(np.int8)}) \
        .write_parquet(out_dir.parent / "stocks.parquet")

    days = trading_days(start, n_days)
    pre = rng.uniform(5, 40, n_stocks)
    carry = np.zeros(n_stocks)                                        # 昨天的状态带来的今天开盘缺口
    for d in days:
        up, dn = _round_up(pre * (1 + limit)), _round_up(pre * (1 - limit))
        g0 = carry + rng.normal(0, 0.008, n_stocks)
        o0 = np.clip(pre * (1 + g0), dn, up)
        smin = sig / np.sqrt(nb)
        r = rng.normal(0, 1, (n_stocks, nb)) * smin[:, None] + rng.normal(0, 0.0004, nb)[None, :]
        vm = np.ones((n_stocks, nb))
        strong = rng.random(n_stocks) < p_strong
        state = np.zeros(n_stocks, dtype=np.int8)                     # 0 普通，1 hold，2 fade
        for i in np.where(strong)[0]:
            tm = rng.integers(20, 170)
            k = 15
            push = rng.uniform(0.045, 0.075)
            r[i, tm - k:tm] += push / k
            vm[i, tm - k:tm + 5] *= rng.uniform(4, 8)
            if rng.random() < p_hold:
                state[i] = 1
                r[i, tm:] = r[i, tm:] * 0.3 + 0.004 / (nb - tm)
                vm[i, tm + 5:] *= 0.25
            else:
                state[i] = 2
                r[i, tm:] += -rng.uniform(0.02, 0.05) / (nb - tm)
                vm[i, tm + 5:] *= 1.5
        c = o0[:, None] * np.exp(np.cumsum(r, axis=1))
        c = np.clip(c, dn[:, None], up[:, None])
        c = np.round(c, 2)
        o = np.concatenate([o0[:, None], c[:, :-1]], axis=1)
        o = np.round(o, 2)
        wig = np.abs(rng.normal(0, 1, (n_stocks, nb))) * smin[:, None] * 0.5
        h = np.minimum(np.round(np.maximum(o, c) * (1 + wig), 2), up[:, None])
        lo = np.maximum(np.round(np.minimum(o, c) * (1 - wig), 2), dn[:, None])
        sealed = (c >= up[:, None] - 1e-9) & (o >= up[:, None] - 1e-9)
        lo = np.where(sealed, up[:, None], lo)
        lam = liq[:, None] * prof[None, :] * vm * np.exp(rng.normal(0, 0.3, (n_stocks, nb)))
        lam = np.where(sealed, lam * 0.1, lam)
        vol = rng.poisson(lam) * 100
        vwap = np.round((o + h + lo + c) / 4, 4)
        amt = vol * vwap
        df = pl.DataFrame({
            "date": np.full(n_stocks * nb, d, dtype=np.int64),
            "hhmm": np.tile(np.array(BARS, dtype=np.int64), n_stocks),
            "instrument": np.repeat(codes, nb),
            "board": np.repeat(["主板"] * n_stocks, nb),
            "open": o.ravel(), "high": h.ravel(), "low": lo.ravel(), "close": c.ravel(),
            "volume": vol.ravel().astype(np.int64), "amount": amt.ravel(), "vwap": vwap.ravel(),
            "adjfactor": np.ones(n_stocks * nb)})
        df.write_parquet(out_dir / f"{d}.parquet")
        # 次日开盘缺口：hold 倾向高开，fade 倾向低开
        carry = np.where(state == 1, rng.normal(0.006, 0.02, n_stocks),
                         np.where(state == 2, rng.normal(-0.004, 0.02, n_stocks), 0.0))
        pre = c[:, -1]
    return days
