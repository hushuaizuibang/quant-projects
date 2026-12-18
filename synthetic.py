#!/usr/bin/env python3
"""合成数据：只用来跑通流程和测试，不代表真实市场。

生成内容（目录结构与真实服务器一致）：
  {root}/work/feat/{日期}.parquet                       第 2 步的日度撤单特征（跳过第 1、2 步）
  {root}/xq/MarketData/vwap_daily/{YYYYMM}.csv          日度 VWAP（已复权口径）
  {root}/xq/xqf/data/...                                 Wind 风格的市值、日行情、ST、上市日、中信行业表

300 只股票、330 个交易日，其中 120 天有撤单特征。开盘撤单笔数里埋了一点未来收益信息，
所以开盘撤单占比这类因子在合成数据上会有 IC，其余大多是噪声。

用法: python3 data/synthetic.py /tmp/cancel_demo
"""
import os
import sys
import datetime as dt

import numpy as np
import polars as pl


def make(root):
    xq = os.path.join(root, 'xq')
    work = os.path.join(root, 'work')
    vdir = os.path.join(xq, 'MarketData', 'vwap_daily')
    fdir = os.path.join(work, 'feat')
    wind = os.path.join(xq, 'xqf', 'data')
    for d in (vdir, fdir):
        os.makedirs(d, exist_ok=True)

    # ---------- 价格与撤单特征 ----------
    rng = np.random.default_rng(0)
    days, d = [], dt.date(2025, 1, 2)
    while len(days) < 330:
        if d.weekday() < 5:
            days.append(int(d.strftime('%Y%m%d')))
        d += dt.timedelta(1)
    insts = [f'{i:06d}.SZ' for i in range(1, 301)]
    P = np.exp(np.cumsum(rng.normal(0, 0.02, (len(days), 300)), 0)) * np.linspace(5, 80, 300)
    P[:, 0] *= 100                                   # 000001.SZ 价格放大，模拟后复权价
    rows = [(dd, s, P[i, j]) for i, dd in enumerate(days) for j, s in enumerate(insts)]
    v = (pl.DataFrame(rows, schema=['date', 'instrument', 'vwap30min'], orient='row')
         .with_columns(pl.lit(1.0).alias('vwap60min'), (pl.col('date') // 100).alias('m')))
    for (m,), g in v.group_by('m'):
        g.drop('m').write_csv(os.path.join(vdir, f'{m}.csv'))

    fut = np.vstack([np.log(P[1:] / P[:-1]), np.zeros((1, 300))])
    for i, dd in enumerate(days[200:320]):
        ii = i + 200
        n = rng.integers(10, 5000, 300)
        sig = -fut[ii + 1]
        cols = {
            'date': [dd] * 300, 'instrument': insts, 'n_order': n * 3, 'n_order_min': rng.integers(100, 237, 300),
            'n_trade': n * 2, 'v_trade': n * 1000, 'n': n, 'v': n * 900, 'n_B': n // 2, 'v_B': n * 450,
            'n_part': n // 30, 'v_part': n * 10, 'n_act_min': rng.integers(50, 237, 300),
            'n_open': (n * (0.2 + 0.5 * sig.clip(-0.3, 0.3))).astype(int), 'v_open': n * 100,
            'n_close': n // 10, 'v_close': n * 90, 'n_pm': n // 2, 'v_pm': n * 400,
            'n_algo': n // 15, 'v_algo': n * 50, 'n_algo_B': n // 30, 'n_le5s': n // 4, 'n_le30s': n // 2,
            'dur_med': rng.random(300) * 1e5,
            **{f'{a}{k}': n // (3 + i2) for k in (1000, 3000, 5000)
               for i2, a in enumerate(['n_fast', 'v_fast', 'runs_fast', 'runs_norm', 'n_spec'])},
            'part_min_entropy': rng.random(300) * 5, 'n_auc_S': n // 100, 'v_auc_S': n * 5,
            'n_auc_B': n // 100, 'v_auc_B': n * 5,
        }
        df = pl.DataFrame(cols).with_columns(pl.col('n', 'n_B', 'n_order', 'n_trade', 'n_algo', 'n_algo_B').cast(pl.UInt32))
        df.write_parquet(os.path.join(fdir, f'{dd}.parquet'))

    # ---------- Wind 风格的基础表 ----------
    rng = np.random.default_rng(1)
    for t in ['ASHAREEODDERIVATIVEINDICATOR', 'ASHAREEODPRICES', 'ASHAREINDUSTRIESCLASSCITICS', 'ASHAREST']:
        os.makedirs(os.path.join(wind, t), exist_ok=True)
    mv = {s: float(rng.uniform(2e5, 5e7)) for s in insts}
    ind = {s: f'{rng.integers(101, 130)}000000000000' for s in insts}
    for (m,), g in v.group_by('m'):
        k = g.height
        g.select('date', 'instrument').with_columns(
            pl.col('instrument').alias('S_INFO_WINDCODE'), pl.col('date').alias('TRADE_DT'), pl.lit('CNY').alias('CRNCY_CODE'),
            pl.col('instrument').replace_strict(mv).alias('S_VAL_MV'), pl.lit(1.0).alias('S_DQ_MV'),
            pl.lit(50000.0).alias('FLOAT_A_SHR_TODAY'),
            pl.Series(rng.choice([0] * 18 + [1, -1], k)).alias('UP_DOWN_LIMIT_STATUS'),
        ).write_csv(os.path.join(wind, 'ASHAREEODDERIVATIVEINDICATOR', f'{m}.csv'))
        o = rng.uniform(9, 11, k)
        g.select('date', 'instrument').with_columns(
            pl.col('instrument').alias('S_INFO_WINDCODE'), pl.col('date').alias('TRADE_DT'),
            pl.Series(o).alias('S_DQ_OPEN'), pl.Series(o + 0.5).alias('S_DQ_HIGH'), pl.Series(o - 0.5).alias('S_DQ_LOW'),
            pl.lit(11.0).alias('S_DQ_LIMIT'),
            pl.Series(rng.choice(['交易', '交易', '交易', '停牌'], k)).alias('S_DQ_TRADESTATUS'),
        ).write_csv(os.path.join(wind, 'ASHAREEODPRICES', f'{m}.csv'))
        g.select('date', 'instrument').with_columns(
            pl.col('date').alias('TRADE_DT'), pl.col('instrument').alias('S_INFO_WINDCODE'),
            pl.col('instrument').replace_strict(ind).alias('CODELV1'), pl.lit('x').alias('CODELV2'), pl.lit('x').alias('CODELV3'),
        ).write_csv(os.path.join(wind, 'ASHAREINDUSTRIESCLASSCITICS', f'{m}.csv'))
    with open(os.path.join(wind, 'ASHAREST', 'st.csv'), 'w') as fh:
        fh.write('S_INFO_WINDCODE, S_TYPE_ST, ENTRY_DT, REMOVE_DT\n')
        for s in insts[:10]:
            fh.write(f'{s}, S, 20250101, \n')
        for s in insts[10:15]:
            fh.write(f'{s}, S, 20200101, 20210101\n')
    with open(os.path.join(wind, 'ASHAREDESCRIPTION.csv'), 'w') as fh:
        fh.write('OBJECT_ID,S_INFO_WINDCODE,S_INFO_NAME,S_INFO_LISTDATE\n')
        for i, s in enumerate(insts):
            fh.write(f'x,{s},n,{"20251001" if i >= 290 else "20100104"}\n')
    return work, xq


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else '/tmp/cancel_demo'
    w, x = make(root)
    print(f'合成数据已生成：CANCEL_WORK={w}  XQ_DATA={x}')
