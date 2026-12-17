import numpy as np
import polars as pl
import pytest

from backtest import engine, metrics
from backtest.fills import apply_entry


def test_top_k_first_come_and_idle_cash():
    c = pl.DataFrame({"date": [1, 1, 1, 2], "instrument": ["a", "b", "c", "d"], "trig": [1000, 930, 1100, 1000],
                      "e": [1.0] * 4, "y": [0.02, 0.01, -0.5, 0.03]})
    days = pl.DataFrame({"date": [1, 2, 3]})
    d, p = engine.run(c, days, k=2, cost=0.001)
    assert sorted(p.filter(pl.col("date") == 1)["instrument"].to_list()) == ["a", "b"]   # 触发早的先买
    r = dict(zip(d["date"].to_list(), d["r"].to_list()))
    assert r[1] == pytest.approx((0.02 - 0.001 + 0.01 - 0.001) / 2)
    assert r[2] == pytest.approx((0.03 - 0.001) / 2)        # 只有 1 只，另一半资金空着
    assert r[3] == 0                                           # 没有候选的日子收益为 0


def test_metrics():
    r = np.array([0.01, -0.02, 0.01])
    assert metrics.max_drawdown(r) == pytest.approx(-0.02)
    assert metrics.annualized(np.full(244, 0.001)) == pytest.approx(1.001 ** 244 - 1)


def test_limit_queue_entry():
    c = pl.DataFrame({"at_lim": [True, True, False], "opened": [True, False, False],
                      "e_limit": [11.0, 11.0, 11.0], "e_vwap_1m": [10.9, 10.9, 10.5]})
    e = apply_entry(c, "limit_queue")["e"].to_list()
    assert e == [11.0, None, 10.5]
