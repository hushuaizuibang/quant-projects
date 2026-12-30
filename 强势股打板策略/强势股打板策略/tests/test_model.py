import numpy as np

from config import ModelConfig
from model.two_step import platt, shrink, walk_forward

CFG = ModelConfig(seeds=(1,), n_jobs=1)


def data(n_days=200, per=30):
    from data.synthetic import trading_days
    r = np.random.default_rng(0)
    ds = np.array(trading_days(20230103, n_days + 1))
    d = np.repeat(np.arange(n_days), per)
    X = r.normal(size=(len(d), 4))
    seal = r.random(len(d)) < 1 / (1 + np.exp(1.2 - 1.2 * X[:, 0]))
    y = np.where(seal, 5 + X[:, 1], -2 + X[:, 2]) + r.normal(size=len(d))
    return X, seal, y, ds[d], ds[d + 1]


def test_walk_forward_ignores_future_results():
    X, seal, y, date, sold = data()
    a = walk_forward(X, seal, y, date, sold, 20230601, CFG, 1)["ev"]
    m = 20230800
    y2, s2 = y.copy(), seal.copy()
    y2[date > m], s2[date > m] = -99, ~seal[date > m]   # 八月以后的结果全部改掉
    b = walk_forward(X, s2, y2, date, sold, 20230601, CFG, 1)["ev"]
    q = (date > 20230601) & (date < m)
    np.testing.assert_allclose(a[q], b[q])
    assert np.isnan(a[date < 20230601]).all()


def test_two_step_learns_planted_signal():
    X, seal, y, date, sold = data()
    o = walk_forward(X, seal, y, date, sold, 20230601, CFG, 1)
    ok = np.isfinite(o["ev"])
    assert np.corrcoef(o["ev"][ok], y[ok])[0, 1] > 0.3
    assert abs(o["p"][ok].mean() - seal[ok].mean()) < 0.05
    np.testing.assert_allclose(o["ev"][ok], (o["p"] * o["g"] + (1 - o["p"]) * o["l"])[ok])


def test_calibration():
    r = np.random.default_rng(2)
    p = r.uniform(0.05, 0.95, 20000)
    z = np.log(p / (1 - p))
    s = (r.random(20000) < 1 / (1 + np.exp(-(0.5 * z - 0.3)))).astype(float)
    a, b = platt(p, s)
    assert abs(a + 0.3) < 0.06 and abs(b - 0.5) < 0.05
    noise = r.normal(size=5000)
    assert shrink(noise, r.normal(size=5000), 0.0)[1] < 0.05    # 没用的预测会被压到接近平均
