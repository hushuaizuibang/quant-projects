"""端到端测试：合成数据上跑第 3 步（因子）和第 4 步（回测），检查输出和关键口径。

运行：pytest -q tests
"""
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'data')]
import config      # noqa: E402
import reporting   # noqa: E402
import synthetic   # noqa: E402


@pytest.fixture(scope='module')
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp('cancel')
    work, xq = synthetic.make(str(root))
    env = config.env(CANCEL_WORK=work, XQ_DATA=xq)
    f = subprocess.run([sys.executable, '-u', str(config.SCRIPTS['factor'])], env=env, capture_output=True, text=True)
    assert f.returncode == 0, f.stdout + f.stderr
    b = subprocess.run([sys.executable, '-u', str(config.SCRIPTS['bt']), '20'], env=env, capture_output=True, text=True)
    assert b.returncode == 0, b.stdout + b.stderr
    return Path(work), f.stdout, b.stdout


def test_factor_outputs(demo):
    work, out, _ = demo
    fac = pl.read_parquet(work / 'factors.parquet')
    assert fac.height > 0
    for k in ('gf_cnt_per_min', 'kf_auc_sell_ma5', 'base_cancel_ratio', 'xb_babr'):
        assert k in fac.columns
    assert (work / 'ic_summary.csv').exists()
    assert '与研报对照' in out


def test_rolling_features_are_not_future(demo):
    """cpm_ma20 用 shift(1)，第一个有值的日期不能早于第 11 个交易日（min_samples=10）。"""
    work, _, _ = demo
    fac = pl.read_parquet(work / 'factors.parquet').sort('instrument', 'date')
    first = fac.filter(pl.col('gf_rel_cnt_per_min_ts').is_not_null()).group_by('instrument').agg(pl.col('date').min())
    days = sorted(fac['date'].unique().to_list())
    assert first['date'].min() >= days[10]


def test_backtest_starts_when_all_factors_available(demo):
    _, _, out = demo
    assert '回测起点' in out and '跳过前' in out
    for name in ('合成 A', '合成 B', '合成 C'):
        assert name in out


def test_nav_table_and_plot(demo, tmp_path):
    work, _, out = demo
    log = tmp_path / 'bt.log'
    log.write_text(out, encoding='utf-8')
    nav = reporting.read_nav(log)
    assert {'date', 'EW', 'combo_C_Q1'} <= set(nav.columns)
    assert nav['EW'].gt(0).all()
    png = reporting.plot_q1_excess(nav, tmp_path / 'nav.png')
    assert Path(png).stat().st_size > 10_000
    assert (work / 'bt_nav.csv').exists()
