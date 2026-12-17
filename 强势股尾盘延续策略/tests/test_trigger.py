import polars as pl

from factors.trigger import first_trigger


def _panel(rows):
    return pl.DataFrame(rows, schema=["instrument", "hhmm", "ret_pre", "vol_ratio", "cum_amt", "at_limit", "n_hist"], orient="row")


def test_first_minute_that_meets_all_conditions():
    p = _panel([
        ("A", 931, 0.05, 3.0, 5e7, 0, 5),    # 早于 09:35，不算
        ("A", 1000, 0.02, 3.0, 5e7, 0, 5),   # 涨幅不够
        ("A", 1001, 0.04, 3.0, 5e7, 0, 5),   # 第一次满足
        ("A", 1002, 0.05, 3.0, 5e7, 0, 5),
        ("B", 1010, 0.05, 1.5, 5e7, 0, 5),   # 量比不够
        ("B", 1011, 0.06, 2.5, 1e7, 0, 5),   # 成交额不够
        ("C", 1020, 0.10, 5.0, 5e7, 1, 5),   # 在涨停价上，买不到
    ])
    ev = first_trigger(p, 935, 1450, 0.03, 2.0, 2e7)
    assert ev["instrument"].to_list() == ["A"]
    assert ev["trig"].to_list() == [1001]


def test_needs_enough_history():
    p = _panel([("A", 1001, 0.04, 3.0, 5e7, 0, 1)])
    assert first_trigger(p, 935, 1450, 0.03, 2.0, 2e7, min_hist=3).height == 0
