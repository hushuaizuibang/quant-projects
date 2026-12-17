"""日内强势股尾盘延续策略：完整研究流程入口。

示例：
  python main.py                                   # 合成数据跑完整流程（离线验收）
  python main.py --skip-model                      # 跳过模型分支，只跑规则 B 和稳健性
  python main.py --source local --min1-dir /path/to/min1 --start 20230101 --end 20261231
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import polars as pl

import reporting as rp
from backtest import engine, metrics, robustness
from backtest.fills import add_returns, apply_entry
from backtest.rules import control_all, rule_b
from config import ProjectConfig
from data import synthetic
from data.loader import build_daily, list_days, load_stocks
from factors.state import build_state
from factors.trigger import build_events


def log(*a):
    print(*a, flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["synthetic", "local"], default=None)
    p.add_argument("--min1-dir", type=Path, default=None)
    p.add_argument("--start", type=int, default=None)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--n-jobs", type=int, default=None)
    p.add_argument("--skip-model", action="store_true", help="跳过 LightGBM 模型分支")
    p.add_argument("--rebuild", action="store_true", help="忽略缓存，重新计算事件和状态")
    return p.parse_args()


def stage_data(cfg: ProjectConfig, rebuild: bool):
    dc = cfg.data
    if dc.source == "synthetic" and (rebuild or not list_days(dc.min1_dir)):
        log(f"生成合成分钟线：{dc.synthetic_symbols} 只股票 × {dc.synthetic_days} 天 → {dc.min1_dir}")
        synthetic.generate(dc.min1_dir, dc.synthetic_symbols, dc.synthetic_days, dc.start_date, dc.seed)
    days = list_days(dc.min1_dir, None if dc.source == "synthetic" else dc.start_date,
                     None if dc.source == "synthetic" else dc.end_date)
    if not days:
        raise SystemExit(f"{dc.min1_dir} 下没有分钟线文件")
    cache = dc.cache_dir / f"daily_{days[0]}_{days[-1]}.parquet"
    if cache.exists() and not rebuild:
        daily = pl.read_parquet(cache)
    else:
        daily = build_daily(dc.min1_dir, days, dc.boards, dc.limit_pct, dc.st_limit_pct, load_stocks(dc.cache_dir), dc.n_jobs)
        daily.write_parquet(cache)
    log(f"日度表：{daily.height} 行，{len(days)} 个交易日（{days[0]} - {days[-1]}）")
    return days, daily


def stage_events_state(cfg: ProjectConfig, days, daily, rebuild: bool):
    dc = cfg.data
    tag = f"{days[0]}_{days[-1]}"
    fe, fs = dc.cache_dir / f"events_{tag}.parquet", dc.cache_dir / f"state_{tag}.parquet"
    if fe.exists() and not rebuild:
        events = pl.read_parquet(fe)
    else:
        events = build_events(dc.min1_dir, days, daily, cfg.trigger, dc.boards, dc.n_jobs)
        events.write_parquet(fe)
    n_ev_days = events["date"].n_unique()
    log(f"触发事件：{events.height} 个，平均每天 {events.height / max(1, n_ev_days):.1f} 个")
    times = sorted(set(cfg.robustness.decision_times) | {cfg.rule.decision_time})
    if fs.exists() and not rebuild:
        state = pl.read_parquet(fs)
    else:
        state = build_state(dc.min1_dir, events, daily, times, dc.boards, dc.n_jobs)
        state.write_parquet(fs)
    log(f"决策时刻状态：{state.height} 行（时刻 {times}）")
    return events, state


def main() -> None:
    a = parse_args()
    cfg = ProjectConfig()
    if a.source:
        cfg.data.source = a.source
    if a.min1_dir:
        cfg.data.min1_dir = a.min1_dir
    if a.start:
        cfg.data.start_date = a.start
    if a.end:
        cfg.data.end_date = a.end
    if a.n_jobs:
        cfg.data.n_jobs = a.n_jobs
    if a.output_dir:
        cfg.output_dir = a.output_dir
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.data.cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---------- 1-3 数据、事件、决策时刻状态 ----------
    days_all, daily = stage_data(cfg, a.rebuild)
    events, state = stage_events_state(cfg, days_all, daily, a.rebuild)
    # 回测日历：有事件以后、且次日价格已知的交易日
    first_ev = events["date"].min()
    days = pl.DataFrame({"date": [d for d in days_all[:-1] if d >= first_ev]})
    cost, T, K = cfg.backtest.cost, cfg.rule.decision_time, cfg.rule.top_k
    sell = cfg.rule.sell

    # ---------- 4 规则 B1 / B2 主回测 ----------
    log("\n[规则 B 主回测]")
    variants = {
        "对照：所有可买的已触发股": control_all(state, T),
        "B1": rule_b(state, T, cfg.rule.max_pullback, cfg.rule.min_held_minutes),
        "B2（B1 + 摸过涨停不买）": rule_b(state, T, cfg.rule.max_pullback, cfg.rule.min_held_minutes, exclude_touched_limit=True),
    }
    main_rows, curves, picks_map = [], {}, {}
    for lab, c in variants.items():
        d, p = engine.run(add_returns(apply_entry(c, cfg.rule.entry), sell), days, K, cost)
        main_rows.append({"策略": lab, **metrics.summary(d, p, cost)})
        curves[lab], picks_map[lab] = d, p
        rp.save_csv(d, out, f"daily_{'control' if lab.startswith('对照') else lab[:2]}")
    main_tbl = pl.DataFrame(main_rows)
    log(main_tbl.select("策略", "日均", "年化", "夏普", "最大回撤", "每笔(扣成本)", "胜率"))
    b2d, b2p = curves["B2（B1 + 摸过涨停不买）"], picks_map["B2（B1 + 摸过涨停不买）"]
    yearly = pl.concat([metrics.by_period(curves[k], picks_map[k], cost, "year").with_columns(pl.lit(k).alias("策略"))
                        for k in ("B1", "B2（B1 + 摸过涨停不买）")])
    half = metrics.by_period(b2d, b2p, cost, "half")
    monthly = metrics.by_period(b2d, b2p, cost, "month")
    b2p.select("date", "instrument", "trig", "e", "y", "amt_5m").write_csv(out / "picks_B2.csv")

    # ---------- 5 稳健性 ----------
    log("\n[稳健性实验]")
    rc = cfg.robustness
    lim = robustness.limit_variants(state, days, rc.decision_times, cost, K, sell)
    grid = robustness.param_grid(state, days, cost, rc.pullbacks, rc.held_minutes, (5, 10), T, sell)
    order = robustness.ordering(state, days, cost, T, sell)
    entries = robustness.entry_models(state, days, cost, rc.entries, T, sell)
    liq = robustness.liquidity_buckets(state, cost, rc.liquidity_bins_wan, T=T, sell=sell)
    cap = robustness.capacity(b2p, cfg.backtest.capacity_share)
    pit = robustness.evaluation_pitfall(state, days, cost, T, sell)
    for name, df in [("main", main_tbl), ("yearly", yearly), ("half_year", half), ("monthly_B2", monthly),
                     ("limit_variants", lim), ("param_grid", grid), ("ordering", order), ("entry_models", entries),
                     ("liquidity", liq), ("capacity", cap), ("evaluation_pitfall", pit)]:
        rp.save_csv(df, out, name)

    # ---------- 6 模型分支（可选） ----------
    model_tbl, model_note = pl.DataFrame(), "已跳过（--skip-model）"
    if not a.skip_model:
        log("\n[模型分支：两步预测 + 择时]")
        from model.two_step import prepare, rank_ic, seal_auc, walk_forward
        d = prepare(state, T)
        pred = walk_forward(d, cfg.model)
        if pred.height:
            rp.save_csv(pred, out, "model_predictions")
            dd = d.join(pred.select("date", "instrument", *[c for c in pred.columns if "|" in c or c == "p_seal"]),
                        on=["date", "instrument"])
            dd = add_returns(apply_entry(dd, "vwap_1m"), sell)
            mdays = days.join(pred.select("date").unique(), on="date")
            rows = []
            for k, y in [("溢价", "y_open"), ("涨幅", "y_close")]:
                for s in ("回归", "两步"):
                    rows.append({"做法": f"{s}|{k} RankIC", "日均": rank_ic(pred, d, f"{s}|{k}", y)})
            rows.append({"做法": "封板 AUC", "日均": seal_auc(pred, d)})
            perf = []
            gk = "gate|溢价" if sell == "next_open" else "gate|涨幅"
            sk = "回归|溢价" if sell == "next_open" else "回归|涨幅"
            b2 = add_returns(apply_entry(rule_b(state, T, exclude_touched_limit=True), "vwap_1m"), sell) \
                .join(pred.select("date", "instrument", sk, gk), on=["date", "instrument"], how="left").join(mdays, on="date")
            for lab, c, order_, desc in [
                ("模型前5（全部候选）", dd, (sk,), (True,)),
                ("模型前5 + 择时", dd.filter(pl.col(gk) > 0), (sk,), (True,)),
                ("规则 B2（同样的日子）", b2, ("trig",), None),
                ("规则 B2 + 择时", b2.filter(pl.col(gk) > 0), ("trig",), None),
                ("规则 B2，按模型分数挑", b2, (sk, "trig"), (True, False))]:
                ddd, pp = engine.run(c, mdays, K, cost, order_, desc)
                perf.append({"做法": lab, **metrics.summary(ddd, pp, cost)})
            model_tbl = pl.DataFrame(perf)
            ic_tbl = pl.DataFrame(rows).rename({"日均": "数值"})
            rp.save_csv(model_tbl, out, "model_backtest")
            rp.save_csv(ic_tbl, out, "model_ic")
            model_note = "预测层：" + "；".join(f"{r['做法']} {r['数值']:.3f}" for r in ic_tbl.iter_rows(named=True))
            log(model_note)
        else:
            model_note = "样本太少，模型没有可预测的月份"

    # ---------- 7 报告 ----------
    rp.plot_nav({k: v for k, v in curves.items()}, out)
    rp.plot_monthly(monthly, out)
    rp.plot_grid(grid, out, 5)
    rp.plot_liquidity(liq, out)
    from config import ROOT

    def _rel(v):
        if isinstance(v, dict):
            return {k: _rel(x) for k, x in v.items()}
        if isinstance(v, Path):
            try:
                return str(v.resolve().relative_to(ROOT))
            except ValueError:
                return "<外部路径>"
        return v
    meta = {"config": _rel(asdict(cfg)), "trading_days": len(days_all), "backtest_days": days.height,
            "events": events.height, "runtime_min": round((time.time() - t0) / 60, 2),
            "note": "synthetic 数据只用于验证流程，不代表真实市场" if cfg.data.source == "synthetic" else "local data"}
    rp.write_metadata(out, meta)
    sel = ["策略", "日均", "年化", "夏普", "最大回撤", "累计", "交易天占比", "日均只数", "每笔(扣成本)", "胜率"]
    rp.write_summary(out, [
        ("主结果", f"{T // 100}:{T % 100:02d} 决策，每天最多 {K} 只，{'次日开盘' if sell == 'next_open' else '次日收盘'}卖，扣往返成本 {cost:.2%}",
         main_tbl.select(sel)),
        ("分年度", "", yearly.select(["策略", "区间", "日均", "年化", "夏普", "最大回撤", "每笔(扣成本)", "胜率"])),
        ("分半年（B2）", "", half.select(["区间", "日均", "夏普", "最大回撤", "每笔(扣成本)", "胜率"])),
        ("涨停的处理方式", "", lim.select(["决策时刻", "做法", "日均", "夏普", "每笔(扣成本)"])),
        ("参数网格（每天最多 5 / 10 只）", "", grid.select(["每天最多", "做法", "日均", "夏普", "日均只数", "每笔(扣成本)", "胜率"])),
        ("每天只数与挑选顺序", "", order.select(["做法", "日均", "夏普", "每笔(扣成本)", "胜率"])),
        ("买入价模型", "", entries.select(["做法", "日均", "夏普", "最大回撤", "每笔(扣成本)", "胜率"])),
        ("流动性分组", "所有符合 B2 的候选，按 T 之后 5 分钟成交额分组的每笔收益", liq),
        ("资金容量（B2 实际买入的票）", f"每只最多吃掉 T 之后 5 分钟成交额的 {cfg.backtest.capacity_share:.0%}", cap),
        ("评估口径陷阱", "同一批股票，事件平均和按天等权给出的结论可能相反", pit),
        ("模型分支", model_note, model_tbl if model_tbl.height else ""),
    ])
    log(f"\n全部完成，用时 {(time.time() - t0) / 60:.1f} 分钟；结果在 {out}")


if __name__ == "__main__":
    main()
