import unittest
import numpy as np
import pandas as pd
from config import FEATURES, COST
from data.sample import sample
from data.load import validate
from model.train import event_scores
from backtest.engine import execution, portfolios, replay
from reporting import metrics
from main import run


class ResearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = sample()
        cls.start, cls.end = pd.Timestamp("2026-01-01"), pd.Timestamp("2027-01-01")

    def test_features(self):
        self.assertEqual(len(FEATURES), 14)
        self.assertFalse({"F10", "close", "volume", "premium"} & set(FEATURES))

    def test_latency_and_right_edge(self):
        tape = [(2, 1, 1000), (3, 10, 10), (9999, 20, 10), (10000, 50, 500)]
        self.assertEqual(execution(tape, 10000, 100, True), (15., .3))

    def test_vwap(self):
        self.assertEqual(execution([(0, 10, 1), (10, 14, 3)], 10000, 1, False), (13., 1.))

    def test_budget(self):
        self.assertEqual(execution([(4, 100, 10000), (5, 90, 1000)], 10000, 10, True),
                         (100., 1.))

    def test_duplicate(self):
        x, ticks, events = self.inputs
        with self.assertRaises(ValueError):
            validate(pd.concat([x, x.iloc[:1]]), ticks, events)

    def test_no_fill(self):
        daily, ticks, _ = self.inputs
        day = daily[daily.date == daily.date.max()].assign(Ranker=1, XGB_cls=1, XGB_reg=1)
        r, orders = replay(day, ticks.iloc[:0], ["Ranker", "XGB_cls", "XGB_reg"])
        self.assertTrue((r.loc[r["mode"] != "open", ["used", "net"]] == 0).all().all())
        self.assertEqual(orders.symbol.nunique(), 3)

    def test_intersection(self):
        df = pd.DataFrame(dict(symbol=list("ABC"), XGB_reg=[1, 2, 3], XGB_cls=[3, 2, 1]))
        self.assertTrue(list(portfolios(df, ["XGB_cls", "XGB_reg"]))[-1][2].empty)

    def test_event_leakage(self):
        e = self.inputs[2].copy()
        def predict():
            return event_scores(e, self.start, self.end, self.start)[["p", "ev"]]
        old = predict()
        mask = e.exit_date >= self.start
        e.loc[mask, "sealed"] = 1 - e.loc[mask, "sealed"]
        e.loc[mask, "premium"] = 10.
        pd.testing.assert_frame_equal(old, predict())

    def test_initial_drawdown(self):
        self.assertAlmostEqual(metrics(pd.DataFrame(dict(net=[-.1, .1], used=[1, 1]))).drawdown, .1)

    def test_end_to_end(self):
        result = run(self.inputs, self.start, self.end, self.start)
        self.assertEqual(len(result["summary"]), 59)
        fills = result["ranker_orders"]
        self.assertTrue(fills.fill.between(0, 1.000001).all())
        daily = result["daily"].query("model == 'Ranker' and top == '3'")
        np.testing.assert_allclose(daily.set_index(["date","mode"]).net.sort_index(),
                                   fills.groupby(["date","mode"]).contribution.sum(), atol=1e-10)
