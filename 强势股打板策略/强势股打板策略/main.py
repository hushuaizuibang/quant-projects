"""强势股打板策略：完整研究流程入口。

示例：
  python main.py                                   # 合成数据跑完整流程（离线验收）
  python main.py --skip-search                     # 不搜索组合，只跑定死的规则和稳健性
  python main.py --source local --min1-dir /path/to/min1 --theme-file /path/to/themes.parquet
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

import reporting as rp
from backtest import metrics, robustness, rules, search
from backtest.exits import exit_rules, rule_name
from config import ROOT, ProjectConfig
from data.loader import LocalMarket
from data.synthetic import SyntheticMarket
from factors import features
from factors.candidates import build_candidates
from model.two_step import auc, ensemble, rank_corr


def log(*a):
    print(*a, flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["synthetic", "local"])
    p.add_argument("--min1-dir", type=Path)
    p.add_argument("--theme-file", type=Path)
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--n-jobs", type=int)
    p.add_argument("--shuffles", type=int, help="打乱分数的检验做多少遍")
    p.add_argument("--skip-search", action="store_true", help="跳过组合搜索、先选后考和打乱检验")
    p.add_argument("--rebuild", action="store_true", help="忽略缓存，重新计算候选")
    return p.parse_args(argv)


def config_from(a) -> ProjectConfig:
    c = ProjectConfig()
    for k, v in (("source", a.source), ("min1_dir", a.min1_dir), ("theme_file", a.theme_file), ("start_date", a.start), ("end_date", a.end)):
        if v is not None:
            setattr(c.data, k, v)
    if a.n_jobs:
        c.model.n_jobs = a.n_jobs
    if a.output_dir:
        c.output_dir = a.output_dir
    if a.shuffles is not None:
        c.search.shuffles = a.shuffles
    return c


def make_market(c: ProjectConfig):
    d = c.data
    return SyntheticMarket(d.synthetic_symbols, d.synthetic_days, d.synthetic_themes, d.start_date, d.seed) if d.source == "synthetic" \
        else LocalMarket(d.min1_dir, d.theme_file, d.start_date, d.end_date)


def predict(x: pl.DataFrame, c: ProjectConfig, rs: list, start: int):
    """每个买点、每个训练目标各做一遍两步预测。"""
    books, single, layer = {}, {}, []
    targets = {"tail": 0, "state": next(i for i, r in enumerate(rs) if r == c.rule.exit)}
    lv0 = c.rule.level
    for lv in c.entry.levels:
        z = x.filter(pl.col("level") == lv)
        X, seal, date = z.select(features.ALL).to_numpy(), z["seal"].to_numpy(), z["date"].to_numpy()
        for tg in c.search.targets:
            k = targets[tg]
            y = z[f"y{k}"].to_numpy()
            o, evs = ensemble(X, seal, y, date, z[f"d{k}"].to_numpy(), start, c.model)
            books[(lv, tg)] = search.Book(z, o["ev"], len(rs))
            ok = np.isfinite(o["ev"]) & np.isfinite(y)
            layer.append({"买点": f"{lv:.0%}", "训练目标": {"tail": "次日尾盘卖", "state": "看次日情况卖"}[tg], "样本": int(ok.sum()), "封板 AUC": auc(o["p"][ok], seal[ok]),
                          "封住的里面排序相关": rank_corr(o["g"][ok & seal], y[ok & seal]), "没封住的里面排序相关": rank_corr(o["l"][ok & ~seal], y[ok & ~seal]), "综合排序相关": rank_corr(o["ev"][ok], y[ok])})
            if (lv, tg) == (lv0, c.rule.target):
                single = dict(z=z, evs=evs, y=y, ok=ok)
            log(f"  {lv:.0%} 买、{tg} 训练完成")
    return books, single, layer


def main(argv=None) -> dict:
    a = parse_args(argv)
    c = config_from(a)
    out = Path(c.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    c.data.cache_dir.mkdir(parents=True, exist_ok=True)
    t0, rs = time.time(), exit_rules(c.exit)

    log("[1/5] 行情 → 触发、特征、每种卖法的结果")
    mk = make_market(c)
    f = c.data.cache_dir / f"candidates_{c.data.source}_{mk.days[0]}_{mk.days[-1]}_{len(mk.codes)}.parquet"
    if f.exists() and not a.rebuild:
        x = pl.read_parquet(f)
    else:
        x = build_candidates(mk, c, log)
        x.write_parquet(f)
    days = [int(d) for d in mk.days]
    p0, t_day = days[c.model.predict_from_day], days[c.model.trade_from_day]
    if c.data.source == "synthetic":
        per, names = metrics.periods([d for d in days if d >= t_day], "thirds")
    else:
        per, names = metrics.periods([d for d in days if d >= t_day], "year")
    per = np.r_[np.zeros(len(days) - len(per), int), per]
    log(f"  {len(days)} 个交易日，候选 {x.height:,} 个（{'、'.join(f'{v:.0%}' for v in c.entry.levels)} 三个买点）")

    log("[2/5] 两步预测，每月滚动训练")
    books, s, layer = predict(x, c, rs, p0)
    r, b = c.rule, books[(c.rule.level, c.rule.target)]
    k = rs.index(r.exit)

    log("[3/5] 定死的规则")
    picker = lambda ev, sh=r.share, br=r.breadth: rules.select(b.date, ev, b.wide, b.prev, br, r.need_prev, sh, r.window, r.min_days, t_day)
    pick, a0 = picker(b.ev), c.account
    everything = (b.date >= t_day) & np.isfinite(b.ev)
    z = metrics.summary(b.run(pick, k, a0.cash, a0.slots), b.date, b.d[k], days, per, names, a0.cash)
    rnd = np.random.default_rng(3).random(len(b.ev))
    nosw = metrics.summary(b.run(picker(b.ev, br=0.0), k, a0.cash, a0.slots), b.date, b.d[k], days, per, names, a0.cash)
    zall = metrics.summary(b.run(everything, k, a0.cash, a0.slots, rnd), b.date, b.d[k], days, per, names, a0.cash)
    main_rows = [robustness._row("定死的规则", z, names), robustness._row("不看大盘开关", nosw, names), robustness._row("对照：触发就买，随便挑", zall, names)]
    y = s["y"]
    use = np.nonzero(s["ok"] & everything)[0]
    use = use[np.argsort(b.ev[use], kind="stable")]
    groups = [{"预期收益": f"第 {i + 1} 组", "笔数": len(g), "模型说(%)": float(b.ev[g].mean()), "实际每笔(%)": float(y[g].mean()), "真的封住": float(s["z"]["seal"].to_numpy()[g].mean())} for i, g in enumerate(np.array_split(use, 10))]

    parts = [("主结果", f"{r.level:.0%} 买，{rule_name(r.exit)}；{a0.cash / 1e4:g} 万元，最多 {a0.slots} 只", main_rows), ("模型准不准（全部是没见过的月份）", "", layer), ("预期收益分 10 组", "", groups)]
    found = {}
    if not a.skip_search:
        n = len(books) * len(c.search.breadths) * len(c.search.need_prev) * len(c.search.shares) * len(rs)
        log(f"[4/5] 搜索 {n:,} 种组合，再把分数打乱同样搜 {c.search.shuffles} 遍")
        keys, R, N = search.grid(books, c, len(rs), days, per, names, t_day)
        w = c.search.weights if len(names) == len(c.search.weights) else np.arange(1, len(names) + 1) / np.arange(1, len(names) + 1).sum()
        sc = search.score(R, N, w, c.search.min_trades)
        o = np.argsort(-sc, kind="stable")
        rows = [{"名次": j + 1, "买点": f"{keys[i][0]:.0%}", "训练目标": keys[i][1], "上涨不少于": f"{keys[i][2]:.0%}", "昨天触发的要赚": keys[i][3], "只买前": f"{keys[i][4]:.0%}", "卖法": rule_name(rs[keys[i][5]]),
                 **{f"{v} 收益": float(R[i, q]) for q, v in enumerate(names)}, "笔数": int(N[i].sum()), "加权分": float(sc[i])} for j, i in enumerate(o) if sc[i] > -9]
        test = search.select_then_test(R, N, names, c.search.min_trades)
        fake = []
        for q in range(c.search.shuffles):
            _, R1, N1 = search.grid(books, c, len(rs), days, per, names, t_day, shuffle=q)
            fake.append(float(search.score(R1, N1, w, c.search.min_trades).max()))
        best = float(sc[o[0]])
        found = dict(best=best, fake=fake)
        sh = [{"真实分数最好的加权分": best, "打乱后最好成绩的中位数": float(np.median(fake)) if fake else None, "打乱后不比真实差的占比": float(np.mean(np.array(fake) >= best)) if fake else None}]
        rp.save(rows, out, "search")
        rp.save(test, out, "select_then_test")
        if fake:
            rp.save([{"第几遍": i + 1, "最好的加权分": v} for i, v in enumerate(fake)], out, "shuffle")
            rp.plot_shuffle(best, fake, out)
        pos = [i for i in range(len(R)) if sc[i] > -9]
        parts += [("组合搜索：前 10 名", f"一共 {n:,} 种，{len(pos):,} 种每期笔数够；其中每期都赚的占 {np.mean((R[pos] > 0).all(1)):.0%}", rows[:10]), ("先选后考：只用前面挑，看后面", "", test), ("打乱分数再搜一遍", "分数打乱以后也能搜出好成绩，说明单看“搜出来的最好成绩”没有意义", sh)]
    else:
        log("[4/5] 跳过组合搜索")

    log("[5/5] 稳健性检查和报告")
    var = robustness.variants(b, pick, k, picker, s["evs"], s["z"]["late"].to_numpy(), c, days, per, names)
    per_row = per[np.searchsorted(days, b.date)]
    yk = s["z"][f"y{k}"].to_numpy()
    luck = robustness.random_order(b, pick, k, c, days, per, names)
    order = robustness.rank_in_day(b, pick, yk, per_row, names)
    cap = robustness.capital(b, pick, k, s["z"]["next_amount"].to_numpy(), c, days, per, names)
    parts += [("规则定死，换条件", "", var), ("当天第几个出现", "", order), (f"换一批买：每天从全部信号里随便留 5 个，{luck['次数']} 次", "", [luck]), ("资金变大", "每只不超过买入那一分钟成交额的 10%，超过就不买；没有算自己买单推高价格", cap)]
    for nm, rows in (("main", main_rows), ("model_layers", layer), ("groups", groups), ("variants", var), ("rank_in_day", order), ("random_order", [luck]), ("capital", cap)):
        rp.save(rows, out, nm)
    tr = b.run(pick, k, a0.cash, a0.slots)["trades"]
    rp.save(pl.DataFrame({"date": b.date[tr], "minute": b.minute[tr], "code": b.code[tr], "price": b.price[tr], "shares": b.shares[tr], "sell_date": b.d[k][tr], "sell_minute": b.t[k][tr], "ev_pct": b.ev[tr], "net_pct": yk[tr]}), out, "trades")
    rp.plot_nav({"定死的规则": z["equity"], "不看大盘开关": nosw["equity"], "对照：触发就买，随便挑": zall["equity"]}, days, t_day, a0.cash, out)
    rp.plot_groups(groups, out)
    syn = c.data.source == "synthetic"
    head = "> **这份结果来自合成数据，只用来验证代码能跑通、流程没有错，不代表真实市场。** 真实数据的结论见 `docs/research_log.md`。" if syn else "> 本地真实数据。"
    rp.write_summary(out, head, parts)

    def rel(v):
        if isinstance(v, dict):
            return {q: rel(w) for q, w in v.items()}
        if isinstance(v, Path):
            return str(v.relative_to(ROOT)) if v.is_relative_to(ROOT) else "<外部路径>"
        return v
    rp.write_metadata(out, dict(note="synthetic 数据只用于验证流程，不代表真实市场" if syn else "local data", trading_days=len(days), first_trade_day=t_day, candidates=x.height, runtime_min=round((time.time() - t0) / 60, 2), config=rel(asdict(c))))
    log(rp.to_markdown(main_rows))
    log(f"全部完成，用时 {(time.time() - t0) / 60:.1f} 分钟；汇总见 {out / 'summary.md'}")
    return dict(main=main_rows, books=books, x=x, found=found)


if __name__ == "__main__":
    main()
