import polars as pl
import pytest

from data.loader import minute_index_np
from factors.state import day_state

BARS = [1000 + i for i in range(30)] + [1100 + i for i in range(30)] + [1300 + i for i in range(60)] + \
       [1400 + i for i in range(57)]


def _write_day(tmp, closes, d=20240102, highs=None, vols=None):
    n = len(BARS)
    highs = highs or closes
    vols = vols or [1000] * n
    df = pl.DataFrame({"date": [d] * n, "hhmm": BARS, "instrument": ["A"] * n, "board": ["主板"] * n,
                       "open": closes, "high": highs, "low": closes, "close": closes, "volume": vols,
                       "amount": [c * v for c, v in zip(closes, vols)], "vwap": closes, "adjfactor": [1.0] * n})
    df.write_parquet(tmp / f"{d}.parquet")
    return d


def _ev(trig=1001):
    return pl.DataFrame({"instrument": ["A"], "trig": [trig], "up_price": [11.0], "pre_close": [10.0]})


def test_drawdown_and_held_minutes(tmp_path):
    closes = [10.4] * len(BARS)
    i = BARS.index(1310)
    closes[i] = 10.4 * 0.985                      # 13:10 回落 1.5%
    d = _write_day(tmp_path, closes)
    st = day_state(tmp_path, d, _ev(), [1430])
    r = st.row(0, named=True)
    assert r["mdd"] == pytest.approx((10.4 - closes[i] - 0.01) / 10.4, rel=1e-6)
    assert r["held"] == minute_index_np(1430) - minute_index_np(1001)   # 午休不计
    assert r["held"] == 89 + 90          # 10:01-11:30 加 13:00-14:30


def test_no_lookahead(tmp_path):
    """改动 T 之后的价格，T 时刻用来选股的量不能变。"""
    base = [10.4] * len(BARS)
    d1 = _write_day(tmp_path, base, d=20240102)
    later = list(base)
    for j, h in enumerate(BARS):
        if h > 1430:
            later[j] = 9.0
    d2 = _write_day(tmp_path, later, d=20240103)
    a = day_state(tmp_path, d1, _ev(), [1430]).row(0, named=True)
    b = day_state(tmp_path, d2, _ev(), [1430]).row(0, named=True)
    for k in ["mdd", "held", "cT", "touched", "at_lim", "ret_pre_T", "vs_vwap", "near_high", "above_vwap_frac", "pm_vol_share"]:
        assert a[k] == b[k], k
    assert a["e_vwap_1m"] != b["e_vwap_1m"]       # 买入价来自 T 之后，可以不同


def test_touched_limit(tmp_path):
    closes = [10.5] * len(BARS)
    highs = list(closes)
    highs[BARS.index(1100)] = 11.0
    d = _write_day(tmp_path, closes, highs=highs)
    r = day_state(tmp_path, d, _ev(), [1430]).row(0, named=True)
    assert r["touched"] and not r["at_lim"]
