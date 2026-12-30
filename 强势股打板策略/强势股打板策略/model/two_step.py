"""两步预测，合成一笔买单的预期净收益。

第一步  封板概率 p
第二步  封住的话赚多少 g（只用封住的样本训练）；没封住的话赚亏多少 l（只用没封住的样本训练）
综合    预期收益 = p × g + (1 − p) × l

每月滚动训练一次，只用月初以前就已经卖掉、知道结果的样本。概率和收益都用“以前月份对没见过的样本的预测”做校准。
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np

from config import ModelConfig


def platt(p: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """概率校准 logit(真实) = a + b × logit(模型)。样本太少时不动。"""
    if len(p) < 500 or min(s.sum(), len(s) - s.sum()) < 30:
        return 0.0, 1.0
    z = np.log(p / (1 - p))
    X, w = np.stack([np.ones_like(z), z], 1), np.array([0.0, 1.0])
    for _ in range(50):
        q = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        d = np.linalg.solve((X * (q * (1 - q))[:, None]).T @ X + 1e-6 * np.eye(2), X.T @ (s - q))
        w = w + d
        if np.abs(d).max() < 1e-8:
            break
    return (float(w[0]), float(w[1])) if np.isfinite(w).all() and 0 < w[1] < 3 else (0.0, 1.0)


def shrink(v: np.ndarray, y: np.ndarray, base: float) -> tuple[float, float]:
    """收益校准：模型说的差别只保留过去证明过的那部分，证明不了就退回平均。"""
    if len(v) < 300 or v.std() < 1e-9:
        return base, 0.0
    b = float(np.clip(np.cov(v, y)[0, 1] / v.var(ddof=1), 0, 1))
    return float(y.mean() - b * v.mean()), b


def walk_forward(X: np.ndarray, seal: np.ndarray, y: np.ndarray, date: np.ndarray, sold: np.ndarray, start: int, cfg: ModelConfig, seed: int) -> dict[str, np.ndarray]:
    """返回每一行的 p（校准后的封板概率）、g、l、ev。start 以前没有预测，是 nan。"""
    warnings.simplefilter("ignore")
    base = dict(feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, max_bin=127, num_threads=cfg.n_jobs, seed=seed, verbose=-1, deterministic=True, force_col_wise=True)
    leaf = lambda n: max(min(n // 40, 500), 20)
    cls = lambda a, b: lgb.train(dict(base, objective="binary", learning_rate=0.04, num_leaves=31, max_depth=6, min_data_in_leaf=200 if len(b) >= 5000 else 20, lambda_l2=5.0), lgb.Dataset(a, b), 200)
    reg = lambda a, b: lgb.train(dict(base, objective="regression", learning_rate=0.03, num_leaves=15, max_depth=5, min_data_in_leaf=leaf(len(b)), lambda_l2=20.0), lgb.Dataset(a, np.clip(b, -cfg.clip, cfg.clip)), 150)
    n = len(y)
    raw = {k: np.full(n, np.nan) for k in "pgl"}
    out = {k: np.full(n, np.nan) for k in ("p", "g", "l", "ev")}
    for m in np.unique(date[date >= start] // 100):
        first = max(m * 100 + 1, start)
        known = (sold < first) & np.isfinite(y)                                     # 已经卖掉、知道结果
        tr, te = np.nonzero(known)[0], np.nonzero((date >= first) & (date // 100 == m))[0]
        a, b = tr[seal[tr]], tr[~seal[tr]]
        if len(tr) < cfg.min_train or len(a) < 30 or len(b) < 30 or not len(te):
            continue
        raw["p"][te] = np.clip(cls(X[tr], seal[tr].astype(float)).predict(X[te]), 1e-4, 1 - 1e-4)
        raw["g"][te], raw["l"][te] = reg(X[a], y[a]).predict(X[te]), reg(X[b], y[b]).predict(X[te])
        old = np.nonzero(known & np.isfinite(raw["p"]) & (date < first))[0]           # 以前月份的样本外预测
        ka, kb = platt(raw["p"][old], seal[old].astype(float))
        z = np.log(raw["p"][te] / (1 - raw["p"][te]))
        out["p"][te] = 1 / (1 + np.exp(-(ka + kb * z)))
        for k, q in (("g", seal[old]), ("l", ~seal[old])):
            ref = a if k == "g" else b
            c, d = shrink(raw[k][old[q]], y[old[q]], float(np.clip(y[ref], -cfg.clip, cfg.clip).mean()))
            out[k][te] = c + d * raw[k][te]
        out["ev"][te] = out["p"][te] * out["g"][te] + (1 - out["p"][te]) * out["l"][te]
    return out


def ensemble(X, seal, y, date, sold, start: int, cfg: ModelConfig) -> tuple[dict[str, np.ndarray], list[np.ndarray]]:
    """多个随机种子取平均；同时返回每个种子单独的 ev，用来检查稳不稳。"""
    rs = [walk_forward(X, seal, y, date, sold, start, cfg, s) for s in cfg.seeds]
    return {k: np.mean([r[k] for r in rs], 0) for k in rs[0]}, [r["ev"] for r in rs]


def auc(p: np.ndarray, s: np.ndarray) -> float:
    r = np.argsort(np.argsort(p, kind="stable"), kind="stable") + 1.0
    a, b = s.sum(), (~s).sum()
    return float((r[s].sum() - a * (a + 1) / 2) / (a * b)) if a and b else np.nan


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    r = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable")
    return float(np.corrcoef(r(a), r(b))[0, 1]) if len(a) > 10 else np.nan
