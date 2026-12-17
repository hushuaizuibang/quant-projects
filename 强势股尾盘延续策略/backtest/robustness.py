"""稳健性实验：涨停成交方式、参数网格、每天只数、挑选顺序、买入价模型、流动性分组、资金容量、评估口径陷阱。"""

from __future__ import annotations

import numpy as np
import polars as pl

from backtest import engine, metrics
from backtest.fills import add_returns, apply_entry
from backtest.rules import control_all, rule_b


def _row(label: str, c: pl.DataFrame, days, k, cost, order=("trig",), desc=None, **extra) -> dict:
    d, p = engine.run(c, days, k, cost, order, desc)
    return {"做法": label, **extra, **metrics.summary(d, p, cost)}


def limit_variants(state, days, times, cost, k=5, sell="next_open") -> pl.DataFrame:
    """T 时刻在涨停价上的票怎么处理：买（乐观）/ 不买 / 离涨停不到 1% 也不买 / 挂涨停价排队。"""
    rows = []
    for T in times:
        base = rule_b(state, T, exclude_at_limit=False)
        variants = {
            "涨停的也买(乐观)": apply_entry(base, "vwap_1m"),
            "涨停的不买": apply_entry(base.filter(~pl.col("at_lim")), "vwap_1m"),
            "离涨停<1%也不买": apply_entry(base.filter(pl.col("cT") < pl.col("up_price") * 0.99 - 1e-9), "vwap_1m"),
            "挂涨停价排队": apply_entry(base, "limit_queue"),
        }
        for lab, c in variants.items():
            rows.append(_row(lab, add_returns(c, sell), days, k, cost, 决策时刻=T))
    return pl.DataFrame(rows)


def param_grid(state, days, cost, pullbacks, helds, ks=(5,), T=1430, sell="next_open", b2=False) -> pl.DataFrame:
    rows = []
    for k in ks:
        for x in pullbacks:
            for h in helds:
                c = add_returns(apply_entry(rule_b(state, T, x, h, exclude_touched_limit=b2), "vwap_1m"), sell)
                rows.append(_row(f"回落<{x:.1%} 撑>={h}分钟", c, days, k, cost, 每天最多=k, 回落门槛=x, 撑的分钟=h))
    return pl.DataFrame(rows)


def ordering(state, days, cost, T=1430, sell="next_open", seed=0, b2=False) -> pl.DataFrame:
    c = add_returns(apply_entry(rule_b(state, T, exclude_touched_limit=b2), "vwap_1m"), sell)
    c = c.with_columns(pl.Series("_rnd", np.random.default_rng(seed).random(c.height)))
    rows = [_row(f"每天最多{k}只，触发越早越优先", c, days, k, cost) for k in (3, 5, 10)]
    for lab, order, desc in [("触发越晚越优先", ("trig",), (True,)), ("随机挑", ("_rnd",), (False,)),
                             ("离高点越近越优先", ("mdd",), (False,)), ("回落越多越优先(反着挑)", ("mdd",), (True,))]:
        rows.append(_row(f"每天最多5只，{lab}", c, days, 5, cost, order, desc))
    return pl.DataFrame(rows)


def entry_models(state, days, cost, entries, T=1430, sell="next_open", b2=True, min_amt_wan=(0, 50, 100)) -> pl.DataFrame:
    rows = []
    base = rule_b(state, T, exclude_touched_limit=b2)
    for e in entries:
        for a in min_amt_wan:
            c = base.filter(pl.col("amt_5m") >= a * 1e4) if a else base
            c = add_returns(apply_entry(c, e), sell)
            rows.append(_row(f"{e}" + (f" + 五分钟成交>={a}万" if a else ""), c, days, 5, cost, 买入价=e, 最低成交额_万=a))
    return pl.DataFrame(rows)


def liquidity_buckets(state, cost, bins_wan, entries=("vwap_1m", "vwap_5m", "high_5m"), T=1430, sell="next_open", b2=True) -> pl.DataFrame:
    """所有符合规则的候选（不截断到 K 只），按 T 之后 5 分钟成交额分组，看不同买入价下的每笔收益。"""
    base = rule_b(state, T, exclude_touched_limit=b2).with_columns((pl.col("amt_5m") / 1e4).alias("_a"))
    rows = []
    for lo, hi in zip(bins_wan[:-1], bins_wan[1:]):
        g = base.filter((pl.col("_a") >= lo) & (pl.col("_a") < hi))
        row = {"五分钟成交额(万)": f"{lo:g}-{hi:g}" if hi < 1e11 else f">={lo:g}", "个数": g.height}
        for e in entries:
            y = add_returns(apply_entry(g, e), sell).drop_nulls("y")["y"]
            row[f"每笔_{e}"] = float((y - cost).mean()) if len(y) else float("nan")
        rows.append(row)
    return pl.DataFrame(rows)


def capacity(picks: pl.DataFrame, share: float = 0.10) -> pl.DataFrame:
    """每只最多吃掉 T 之后 5 分钟成交额的 share，估算每天能放的总金额（万元）。"""
    if picks.height == 0:
        return pl.DataFrame()
    per = picks.with_columns((pl.col("amt_5m") * share / 1e4).alias("cap_wan"))
    day = per.group_by("date").agg(pl.col("cap_wan").sum().alias("day_cap"))
    q = lambda s, x: float(s.quantile(x))
    rows = []
    for lab, s in [("T后1分钟成交额(万)", per["amt_1m"] / 1e4), ("T后5分钟成交额(万)", per["amt_5m"] / 1e4),
                   ("单只可买(万)", per["cap_wan"]), ("每天合计可买(万)", day["day_cap"])]:
        rows.append({"项目": lab, "10%分位": q(s, .1), "25%分位": q(s, .25), "中位数": q(s, .5), "均值": float(s.mean())})
    return pl.DataFrame(rows)


def evaluation_pitfall(state, days, cost, T=1430, sell="next_open") -> pl.DataFrame:
    """同一批候选：“所有事件一起平均”和“每天固定资金的回测”给出的结论可能相反。"""
    rows = []
    for lab, c in [("对照：所有可买的已触发股", control_all(state, T)), ("规则 B1", rule_b(state, T))]:
        c = add_returns(apply_entry(c, "vwap_1m"), sell).drop_nulls("y")
        ev = float((c["y"] - cost).mean()) if c.height else float("nan")
        dd = c.group_by("date").agg((pl.col("y") - cost).mean().alias("r"))
        dd = days.select("date").join(dd, on="date", how="left").fill_null(0)
        rows.append({"股票集合": lab, "事件平均(每笔)": ev, "按天等权(日均)": float(dd["r"].mean()), "事件数": c.height})
    return pl.DataFrame(rows)
