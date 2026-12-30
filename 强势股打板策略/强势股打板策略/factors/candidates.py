"""把行情变成“候选买点”明细：每一行是一次触发，带特征、买价和每一种卖法的卖出时间、价格。

逐日往前走：先用昨天为止的历史和今天已走完的分钟算特征，再把今天收盘后的数据加入历史。
"""

from __future__ import annotations

import numpy as np
import polars as pl

from backtest.exits import exit_rules, sell_minute
from backtest.fills import net_pct, shares
from config import ProjectConfig
from factors import features
from factors.history import History
from factors.trigger import entry_price, first_touch


def build_candidates(market, cfg: ProjectConfig, log=lambda *_: None) -> pl.DataFrame:
    rules = exit_rules(cfg.exit)
    hist = History(len(market.days), len(market.codes), cfg.rule.level)
    out, wait = [], []                                                             # wait：还没卖掉的
    budget = cfg.account.per_trade
    for di, day in enumerate(market):
        adj = hist.adj_today(day)
        keep = []
        for e in wait:                                                             # 先处理以前买的，今天卖
            s = e["s"]
            if not np.isfinite(day.close[s, 0]):
                keep.append(e)                                                      # 停牌，顺延
                continue
            for k, r in enumerate(rules):
                if np.isfinite(e["row"][f"p{k}"]):
                    continue
                j = sell_minute(r, day.open[s], day.high[s], day.close[s], day.pre[s], day.up[s], cfg.exit, e["first"])
                if j is not None:
                    e["row"].update({f"d{k}": day.date, f"t{k}": j, f"p{k}": day.open[s, j] * adj[s] / e["adj"]})
            e["first"] = False
            if any(not np.isfinite(e["row"][f"p{k}"]) for k in range(len(rules))):
                keep.append(e)
        wait = keep
        if di >= 21:                                                               # 至少 20 天历史才开始
            th = market.themes(day.date)
            for lv in cfg.entry.levels:
                s, m = first_touch(day, lv, cfg.entry)
                if not len(s):
                    continue
                F = features.build(day, hist, th, s, m)
                p, ok, amt = entry_price(day, s, m, lv, cfg.entry)
                late, n = day.open[s, np.minimum(m + 2, 239)], shares(p, budget)
                seal = day.close[s, -1] >= day.up[s] - 0.005
                for i in range(len(s)):
                    if not ok[i] or n[i] < 100:
                        continue
                    row = dict(level=lv, date=day.date, code=str(market.codes[s[i]]), minute=int(m[i]) + 1, price=float(p[i]), late=float(late[i]), shares=float(n[i]), next_amount=float(amt[i]),
                               seal=bool(seal[i]), **{k: float(v[i]) for k, v in F.items()})
                    for k in range(len(rules)):
                        row.update({f"d{k}": 99999999, f"t{k}": 0, f"p{k}": np.nan})
                    out.append(row)
                    wait.append(dict(s=int(s[i]), adj=float(adj[s[i]]), first=True, row=row))
        hist.append(day)
        if (di + 1) % 60 == 0:
            log(f"  {di + 1}/{len(market.days)} 天，候选 {len(out):,} 个")
    x = pl.DataFrame(out, infer_schema_length=None).sort("level", "date", "minute", "code")
    return x.with_columns([pl.Series(f"y{k}", net_pct(x["date"].to_numpy(), x["price"].to_numpy(), x["shares"].to_numpy(), x[f"d{k}"].to_numpy(), x[f"p{k}"].to_numpy())) for k in range(len(rules))])
