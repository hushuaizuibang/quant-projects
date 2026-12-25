"""Fixed-notional V1 with fractional shares and uninvested cash."""
import numpy as np
import pandas as pd
from config import CAPITAL, COST, DELAY_MS, PARTICIPATION, TOPS


def execution(tape, window, budget, limited):
    spent = shares = 0.
    for ms, price, volume in tape:
        if ms >= window:
            break
        if limited and ms < DELAY_MS:
            continue
        qty = min(volume * PARTICIPATION, (budget-spent)/price) if limited else volume
        spent += qty * price
        shares += qty
        if limited and spent >= budget - 1e-8:
            break
    if not shares:
        return np.nan, 0.
    return spent/shares, spent/budget if limited else 1.


def portfolios(day, names):
    ranked = {key: day.sort_values([key, "symbol"], ascending=[False, True]) for key in names}
    for key, rows in ranked.items():
        for k in TOPS:
            yield key, str(k), rows.head(k), k
    size = max(1, int(np.ceil(.02 * len(day))))
    a, b = [ranked[key].head(size) for key in ("XGB_reg", "XGB_cls")]
    common = a[a.symbol.isin(b.symbol)]
    yield "XGB_intersection", "2pct", common, max(1, len(common))


def replay(test, ticks, names):
    tapes = {(d, s): list(g[["ms", "price", "volume"]].itertuples(index=False, name=None))
             for (d, s), g in ticks.sort_values("ms", kind="stable").groupby(["date", "symbol"])}
    records, orders = [], []
    for date, day in test.groupby("date"):
        cache = {}
        for name, top, picks, k in portfolios(day, names):
            modes = ["open", "vwap10", "vwap30"]
            if name == "Ranker" and top == "3":
                modes += ["cap10", "cap30"]
            for mode in modes:
                ret = used = 0.
                for row in picks.itertuples():
                    key = row.symbol, mode, k
                    if key not in cache:
                        tape = tapes.get((date, row.symbol), [])
                        cache[key] = ((row.open, 1.) if mode == "open" else
                                      execution(tape, int(mode[-2:])*1000, CAPITAL/k,
                                                mode.startswith("cap")))
                    price, fraction = cache[key]
                    pnl = fraction * (row.close/price - 1 - COST) if fraction else 0.
                    ret += pnl/k
                    used += fraction/k
                    if name == "Ranker" and top == "3":
                        orders.append((date, row.symbol, mode, price, fraction, pnl/k))
                records.append((date, name, top, mode, len(picks), used, ret))
    return (pd.DataFrame(records, columns="date model top mode picks used net".split()),
            pd.DataFrame(orders, columns="date symbol mode price fill contribution".split()))
