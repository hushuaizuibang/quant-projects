import numpy as np

from backtest import engine, rules, search
from backtest.fills import fee, net_pct


def book(n):
    d = np.array([20240102] * n)
    return dict(date=d, minute=np.arange(1, n + 1), code=np.array([f"S{i}" for i in range(n)]), price=np.full(n, 10.0), shares=np.full(n, 1000.0), sold=np.full(n, 20240103), sell_minute=np.full(n, 235), sell_price=np.full(n, 11.0), priority=np.zeros(n), pick=np.ones(n, bool))


def test_fee_minimum_and_stamp_change():
    assert np.isclose(fee(20240102, 10_000, False), 5 + 0.1)
    assert np.isclose(fee(20240102, 100_000, True), 25 + 1 + 50)
    assert np.isclose(fee(20230801, 100_000, True), 25 + 1 + 100)


def test_first_come_first_served_and_slots():
    r = engine.run(**book(8), cash=1e6, slots=5)
    assert sorted(r["trades"].tolist()) == [0, 1, 2, 3, 4]


def test_cash_limit_and_no_same_day_reuse():
    r = engine.run(**book(8), cash=20_100, slots=5)      # 只够两只；T+1，当天不会再有钱
    assert r["bought"] == 1 or r["bought"] == 2
    assert r["bought"] == int(20_100 // (10_000 + fee(20240102, 10_000, False)))


def test_same_minute_buys_higher_score_first():
    b = book(3)
    b["minute"][:] = 5
    b["priority"] = np.array([0.1, 0.9, 0.5])
    assert sorted(engine.run(**b, slots=2)["trades"].tolist()) == [1, 2]


def test_net_matches_account():
    b = book(1)
    r = engine.run(**b)
    np.testing.assert_allclose(r["ret"], net_pct(b["date"], b["price"], b["shares"], b["sold"], b["sell_price"]))


def test_threshold_uses_only_past():
    r = np.random.default_rng(0)
    d = np.repeat(np.arange(100), 20)
    s = r.normal(size=2000)
    a = rules.rolling_top(d, s, 0.05, 60, 20)
    s2 = s.copy()
    s2[d > 70] += 100                                  # 改后面的分数，前面选了谁不能变
    assert (a[d <= 70] == rules.rolling_top(d, s2, 0.05, 60, 20)[d <= 70]).all()
    assert not a[d < 20].any() and 0.02 < a[d >= 20].mean() < 0.09


def test_select_then_test_never_looks_at_exam():
    r = np.random.default_rng(1)
    R, N = r.normal(size=(50, 3)), np.full((50, 3), 99)
    a = search.select_then_test(R, N, ["a", "b", "c"], 10)
    best = np.argmax(R[:, 0])
    assert a[0]["第一名"] == R[best, 1]
    assert a[1]["第一名"] == R[np.argmax(R[:, 0] / 3 + R[:, 1] * 2 / 3), 2]
