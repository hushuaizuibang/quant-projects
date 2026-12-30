import numpy as np
import polars as pl

from backtest.exits import exit_rules
from config import ProjectConfig
from data.loader import HHMM, LocalMarket
from data.synthetic import SyntheticMarket
from factors.candidates import build_candidates


def small():
    c = ProjectConfig()
    c.entry.levels = (0.95,)
    return c


def test_candidates_are_t_plus_1_and_prices_valid():
    c = small()
    x = build_candidates(SyntheticMarket(120, 60, 8, seed=3), c)
    assert x.height > 100
    for k in range(len(exit_rules(c.exit))):
        z = x.filter(pl.col(f"p{k}").is_finite())
        assert (z[f"d{k}"] > z["date"]).all()                       # 最早次日才能卖
        assert z.height > x.height * 0.8
    assert x.group_by("date", "code").len()["len"].max() == 1


def test_local_files_give_same_result(tmp_path):
    """同一份行情，写成本地 parquet 再读回来，候选必须一样（第一天没有昨收，所以只比 20 天以内的特征）。"""
    c, mk = small(), SyntheticMarket(60, 45, 6, seed=9)
    for i, d in enumerate(mk):
        n = len(mk.codes)
        pl.DataFrame({"date": np.full(n * 240, d.date), "hhmm": np.tile(HHMM, n), "instrument": np.repeat(mk.codes, 240), "board": ["主板"] * (n * 240),
                      **{k: getattr(d, k).ravel() for k in ("open", "high", "low", "close", "volume", "amount")}, "adjfactor": np.ones(n * 240)}).write_parquet(tmp_path / f"{d.date}.parquet")
    loc = LocalMarket(tmp_path, None, 20230101, 20261231)
    a = build_candidates(mk, c)
    b = build_candidates(loc, c)
    j = a.join(b, on=["date", "code"], suffix="_b")
    assert j.height == a.height == b.height
    for k in ("price", "gain", "hi20", "vol20", "dq", "y0"):
        np.testing.assert_allclose(j[k].to_numpy(), j[f"{k}_b"].to_numpy(), rtol=1e-5, atol=1e-5, err_msg=k)


def test_adjustment_factor(tmp_path):
    """除权日：价格减半、复权因子翻倍，昨收要换算成一半，收益不能凭空少掉。"""
    p = [10.0, 10.0, 5.0, 5.0]
    for i, v in enumerate(p):
        pl.DataFrame({"date": [20240102 + i] * 240, "hhmm": HHMM, "instrument": ["A"] * 240, "board": ["主板"] * 240, **{k: [v] * 240 for k in ("open", "high", "low", "close")},
                      "volume": [1000.0] * 240, "amount": [1000 * v] * 240, "adjfactor": [1.0 if i < 2 else 2.0] * 240}).write_parquet(tmp_path / f"{20240102 + i}.parquet")
    pre = [d.pre[0] for d in LocalMarket(tmp_path, None, 20240101, 20241231)]
    assert np.isnan(pre[0]) and pre[1:] == [10.0, 5.0, 5.0]
