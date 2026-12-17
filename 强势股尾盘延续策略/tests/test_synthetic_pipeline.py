import polars as pl

from config import TriggerConfig
from data.loader import build_daily, list_days
from data.synthetic import generate
from factors.state import build_state
from factors.trigger import build_events


def test_end_to_end_small(tmp_path):
    days = generate(tmp_path / "min1", n_stocks=60, n_days=12, seed=1, p_strong=0.3)
    assert list_days(tmp_path / "min1") == days
    daily = build_daily(tmp_path / "min1", days, ("主板",), {"主板": 0.1}, 0.05, n_jobs=1)
    assert daily.filter(pl.col("up_price") <= pl.col("pre_close")).height == 0
    ev = build_events(tmp_path / "min1", days, daily, TriggerConfig(min_amount=1e6), ("主板",), n_jobs=1)
    assert ev.height > 0
    st = build_state(tmp_path / "min1", ev, daily, [1430], ("主板",), n_jobs=1)
    assert (st["trig"] < st["T"]).all()
