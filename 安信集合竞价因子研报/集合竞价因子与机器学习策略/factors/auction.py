"""Compute the permitted columns from pre-aggregated auction observations."""
import numpy as np
import pandas as pd
from config import FEATURES


def build(raw):
    x = raw.sort_values(["symbol", "date"]).copy()
    x["F01"] = x.open / x.prev - 1
    x["F02"] = x.p20 / x.prev - 1
    x["F03"] = x.open / x.p20 - 1
    trailing = x.groupby("symbol").day_amt.transform(lambda v: v.shift().rolling(5).mean())
    x["F04"] = x.auction_amt / trailing
    for i, col in enumerate(["up1", "up2", "rising"], 5):
        x[f"F{i:02d}"] = x[col]
    x["F08"] = x.w20 / x.w15 - 1
    x["F09"] = x.w25 / x.w20 - 1
    x["F11"], x["F12"], x["F13"] = x.mean2, x.max2, x.min2
    x["F14"] = x.last2 - x.p20
    x["F15"] = x.last2 / x.p20 - 1
    return x.replace([np.inf, -np.inf], np.nan)


def daily_ic(frame, col):
    ranks = frame.groupby("date")[[col, "target"]].rank()
    return ranks.groupby(frame.date).apply(
        lambda r: r.corr().iloc[0, 1], include_groups=False
    )
