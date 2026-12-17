"""模型分支：决策时刻 T 的两步预测 + 日级择时（研究中用来和规则 B 对比）。

第一步：P(尾盘封板)，LightGBM 二分类；
第二步：把第一步的样本外概率当特征，分别预测次日溢价（开盘卖）和次日涨幅（收盘卖），标签按天去均值；
       训练集里的封板概率用窗口内按月份分组的交叉预测（OOF），避免把训练集拟合值当特征；
择时：用 T 时刻的市场状态（候选数、平均涨幅等）预测当天候选整体收益，> 0 才交易。

Walk-forward：每个月重新训练，只用过去 train_months 个月、且卖出日（label_date）早于本月第一天的样本。
"""

from __future__ import annotations

import numpy as np
import polars as pl

from factors.state import STATE_FEATURES

TARGETS = {"溢价": "y_open", "涨幅": "y_close"}
MKT = ["n_cand", "mkt_ret", "mkt_touched", "mkt_mdd", "mkt_near_high"]


def prepare(state: pl.DataFrame, T: int) -> pl.DataFrame:
    d = (state.filter((pl.col("T") == T) & ~pl.col("yizi") & ~pl.col("at_lim"))
         .with_columns((pl.col("next_open_adj") / pl.col("e_vwap_1m") - 1).alias("y_open"),
                       (pl.col("next_close_adj") / pl.col("e_vwap_1m") - 1).alias("y_close"),
                       pl.col("touched").cast(pl.Int8), (pl.col("date") // 100).alias("ym"))
         .drop_nulls(["y_open", "y_close", "seal_close", "label_date"]))
    mk = d.group_by("date").agg(pl.len().alias("n_cand"), pl.col("ret_pre_T").mean().alias("mkt_ret"),
                                pl.col("touched").mean().alias("mkt_touched"), pl.col("mdd").mean().alias("mkt_mdd"),
                                pl.col("near_high").mean().alias("mkt_near_high"))
    d = d.join(mk, on="date")
    for y in TARGETS.values():
        d = d.with_columns((pl.col(y) - pl.col(y).mean().over("date")).alias(f"{y}_dm"))
    return d.with_columns([pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
                           for c in STATE_FEATURES + MKT if d.schema[c] in (pl.Float64, pl.Float32)])


def _fit(kind, tr, te, feats, y, params, seed):
    import lightgbm as lgb
    X, Xt = tr.select(feats).to_numpy().astype(float), te.select(feats).to_numpy().astype(float)
    if kind == "clf":
        yv = tr[y].to_numpy().astype(int)
        if len(np.unique(yv)) < 2:
            return np.full(len(Xt), yv.mean())
        return lgb.LGBMClassifier(random_state=seed, **params).fit(X, yv).predict_proba(Xt)[:, 1]
    return lgb.LGBMRegressor(random_state=seed, **params).fit(X, tr[y].to_numpy()).predict(Xt)


def walk_forward(d: pl.DataFrame, mcfg) -> pl.DataFrame:
    feats = STATE_FEATURES + MKT
    months = sorted(d["ym"].unique().to_list())
    day = (d.group_by("date").agg([pl.col(c).first() for c in MKT] + [pl.col(y).mean().alias(f"day_{y}") for y in TARGETS.values()]
                                  + [pl.col("label_date").max(), pl.col("ym").first()]))
    out = []
    for i in range(mcfg.train_months, len(months)):
        te = d.filter(pl.col("ym") == months[i])
        start = te["date"].min()
        win = months[i - mcfg.train_months:i]
        tr = d.filter(pl.col("ym").is_in(win) & (pl.col("label_date") < start))
        if tr.height < mcfg.min_train or te.height == 0:
            continue
        r = te.select("date", "instrument", "T", "trig")
        r = r.with_columns(pl.Series("p_seal", _fit("clf", tr, te, feats, "seal_close", mcfg.params, mcfg.seed)))
        tm = sorted(tr["ym"].unique().to_list())
        oof = []
        for j in range(mcfg.oof_folds):
            fm = tm[j::mcfg.oof_folds]
            a, b = tr.filter(~pl.col("ym").is_in(fm)), tr.filter(pl.col("ym").is_in(fm))
            if a.height and b.height:
                oof.append(b.select("date", "instrument").with_columns(
                    pl.Series("p_seal", _fit("clf", a, b, feats, "seal_close", mcfg.params, mcfg.seed))))
        tr2 = tr.join(pl.concat(oof), on=["date", "instrument"])
        te2 = te.join(r.select("date", "instrument", "p_seal"), on=["date", "instrument"])
        dtr = day.filter(pl.col("ym").is_in(win) & (pl.col("label_date") < start))
        dte = day.filter(pl.col("ym") == months[i])
        for k, y in TARGETS.items():
            r = r.with_columns(pl.Series(f"回归|{k}", _fit("reg", tr, te, feats, f"{y}_dm", mcfg.params, mcfg.seed)),
                               pl.Series(f"两步|{k}", _fit("reg", tr2, te2, feats + ["p_seal"], f"{y}_dm", mcfg.params, mcfg.seed)))
            g = dte.select("date").with_columns(
                pl.Series(f"gate|{k}", _fit("reg", dtr, dte, MKT, f"day_{y}", mcfg.gate_params, mcfg.seed)))
            r = r.join(g, on="date", how="left")
        out.append(r)
    return pl.concat(out) if out else pl.DataFrame()


def rank_ic(pred: pl.DataFrame, d: pl.DataFrame, score: str, y: str) -> float:
    x = pred.join(d.select("date", "instrument", y), on=["date", "instrument"])
    ic = x.group_by("date").agg(pl.corr(score, y, method="spearman").alias("ic")).drop_nans("ic").drop_nulls("ic")
    return float(ic["ic"].mean()) if ic.height else float("nan")


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC（Mann-Whitney 形式，处理并列）。"""
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pl.Series(s).rank("average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def seal_auc(pred: pl.DataFrame, d: pl.DataFrame) -> float:
    x = pred.join(d.select("date", "instrument", "seal_close"), on=["date", "instrument"])
    return auc(x["seal_close"].to_numpy(), x["p_seal"].to_numpy())
