"""Small synthetic business-day panel. No exchange data or external downloads."""
import numpy as np
import pandas as pd
from config import SEED, FEATURES
from factors.auction import build


def sample():
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range("2025-09-01", periods=140)
    s = 60
    n = len(dates) * s
    x = pd.DataFrame({"date": dates.repeat(s),
                      "symbol": np.tile([f"S{i:03d}" for i in range(s)], len(dates))})
    x["prev"] = np.tile(rng.uniform(6, 45, s), len(dates))
    gap = rng.normal(0, .022, n)
    x["open"] = x.prev * (1 + gap)
    x["p20"] = x.prev * (1 + gap * .5 + rng.normal(0, .02, n))
    x["day_amt"] = rng.lognormal(19, .6, n)
    x["auction_amt"] = rng.lognormal(15, .7, n)
    for name in ("w15", "w20", "w25"):
        x[name] = rng.uniform(-1, 1, n)
    x["up1"] = rng.binomial(1, .04, n)
    x["up2"] = rng.binomial(1, .03, n)
    x["rising"] = (x.open > x.p20) & (rng.random(n) < .12)
    x["mean2"] = (x.open + x.p20) / 2
    x["max2"] = np.maximum(x.open, x.p20) * 1.002
    x["min2"] = np.minimum(x.open, x.p20) * .998
    x["last2"] = x.open * (1 + rng.normal(0, .001, n))
    x["close"] = x.open * (1 - .08 * gap + .003 * x.w25 + rng.normal(0, .021, n))
    x = build(x).dropna(subset=FEATURES).sort_values(["date", "symbol"])
    keys = ["date", "symbol"]
    ticks = x[keys + ["open"]].loc[x.date.dt.year == 2026]
    ticks = ticks.loc[ticks.index.repeat(7)].reset_index(drop=True)
    ticks["ms"] = np.tile([0, 2, 10, 3200, 9200, 18000, 28000], len(ticks)//7)
    ticks["price"] = ticks.pop("open") * (1 + rng.normal(.0007, .002, len(ticks)))
    ticks["volume"] = rng.integers(10000, 650000, len(ticks))
    events = x.loc[rng.random(len(x)) < .18, keys + FEATURES].copy()
    events["exit_date"] = events.date.map(dict(zip(dates[:-1], dates[1:])))
    events = events.dropna().copy()
    events["sealed"] = rng.binomial(1, np.clip(.45 + 5*events.F01, .1, .9))
    events["premium"] = .05*events.sealed - .027 + rng.normal(0, .04, len(events))
    return x[keys + ["open", "close"] + FEATURES], ticks, events
