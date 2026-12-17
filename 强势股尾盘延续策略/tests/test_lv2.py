import polars as pl
import pytest

from factors.lv2_features import ask_fill_cost, trade_features


def test_ask_fill_cost_walks_the_book():
    row = {"ask_px1": 10.05, "ask_vol1": 500, "ask_px2": 10.08, "ask_vol2": 3000}
    px, filled = ask_fill_cost(row, 1000)
    assert filled == 1000
    assert px == pytest.approx((500 * 10.05 + 500 * 10.08) / 1000)
    px, filled = ask_fill_cost(row, 10000)
    assert filled == 3500


def test_trade_features_ignore_future_trades():
    tr = pl.DataFrame({"instrument": ["A"] * 3, "ts": [1_000, 2_000, 9_999_999], "price": [10.0] * 3,
                       "volume": [100, 100, 100000], "side": ["B", "S", "B"]})
    f = trade_features(tr, pl.DataFrame({"instrument": ["A"], "T": [5_000]})).row(0, named=True)
    assert f["l2_act_buy_day"] == pytest.approx(0.5)
