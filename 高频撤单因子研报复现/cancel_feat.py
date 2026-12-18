#!/usr/bin/env python3
"""撤单因子复现 第 2 步：日度特征（因子原料）

只读 /data/l2；每天写一个 ~/work/cancel/feat/{日期}.parquet（沪深合并，每只股票一行）。
已存在的日期自动跳过，可以随时中断后重跑续上。
用法:
  python3 -u cancel_feat.py 20261215 20261215              # 单日试跑
  python3 -u cancel_feat.py 20220104 20261216 --workers 6   # 全样本并行

撤单口径（第 1 步验收得出）：成交表里只有一边委托号的行 = 撤单记录，撤单时间和撤单量都取它；
委托表只取挂单(A)的时间。只看股票：沪 60/68，深 00/30。
列名约定：n_ = 笔数，v_ = 股数；不带时段说明的都是连续竞价(9:30-14:57)内发生的撤单。
"""
import os
import sys
import time
import argparse
from pathlib import Path

SRC = Path(os.environ.get('L2_SRC', '/data/l2'))
OUT = Path(os.environ.get('CANCEL_FEAT_OUT', Path.home() / 'work' / 'cancel' / 'feat'))
PREFIX = {'SH': ['60', '68'], 'SZ': ['00', '30']}
KEY = ['instrument', 'Order']
FAST = [1000, 3000, 5000]          # 快撤阈值（毫秒），研报没给，三个都算


def to_ms(c):
    return (c // 10_000_000) * 3_600_000 + (c // 100_000 % 100) * 60_000 + c % 100_000


def day_ex(date, ex):
    import polars as pl
    stock = pl.col('instrument').str.slice(0, 2).is_in(PREFIX[ex])
    e = (pl.scan_parquet(SRC / 'l2_entrust' / date / f'entrust_{ex}_{date}.parquet')
         .select('instrument', 'TradeTime', 'Order', 'OrderKind').filter(stock & (pl.col('OrderKind') == 'A')))
    t = (pl.scan_parquet(SRC / 'l2_trades' / date / f'LV2_{ex}.parquet')
         .select('instrument', 'TradeTime', 'Volume', 'BidOrder', 'AskOrder').filter(stock))
    bid, ask = pl.col('BidOrder').fill_null(0), pl.col('AskOrder').fill_null(0)
    cont = lambda c: pl.col(c).is_between(93000000, 145700000)

    # 撤单记录（成交表单边行）
    cans = (t.filter((bid > 0) != (ask > 0))
            .select('instrument', pl.when(bid > 0).then(bid).otherwise(ask).alias('Order'),
                    pl.when(bid > 0).then(pl.lit('B')).otherwise(pl.lit('S')).alias('side'),
                    pl.col('TradeTime').alias('t_cancel'), pl.col('Volume').alias('v'))
            .group_by(KEY).agg(pl.col('side').first(), pl.col('t_cancel').min(), pl.col('v').sum()))
    ckeys = cans.select(KEY)
    adds = e.join(ckeys, on=KEY, how='semi').group_by(KEY).agg(pl.col('TradeTime').min().alias('t_add'))
    tt = t.filter((bid > 0) & (ask > 0))
    fills = (pl.concat([tt.select('instrument', bid.alias('Order'), 'Volume'),
                        tt.select('instrument', ask.alias('Order'), 'Volume')])
             .join(ckeys, on=KEY, how='semi').group_by(KEY).agg(pl.col('Volume').sum().alias('v_fill')))
    c = (cans.join(adds, on=KEY, how='left').join(fills, on=KEY, how='left')
         .with_columns(pl.col('v_fill').fill_null(0),
                       (to_ms(pl.col('t_cancel')) - to_ms(pl.col('t_add'))).alias('dur'),
                       (pl.col('t_cancel') // 100000).alias('minute'))
         .collect())

    # 集合竞价 9:15-9:20 撤单（开源三小将用）
    auc = (c.filter(pl.col('t_cancel').is_between(91500000, 91959999)).group_by('instrument').agg(
        (pl.col('side') == 'S').sum().alias('n_auc_S'), pl.col('v').filter(pl.col('side') == 'S').sum().alias('v_auc_S'),
        (pl.col('side') == 'B').sum().alias('n_auc_B'), pl.col('v').filter(pl.col('side') == 'B').sum().alias('v_auc_B')))

    d = pl.col('dur')
    near = lambda x: (d - x).abs() <= 20
    algo = (near(1000) | near(5000) | ((d >= 2980) & (d <= 60020) & ((d - (d / 3000).round(0) * 3000).abs() <= 20)))
    cc = (c.filter(cont('t_cancel') & d.is_not_null()).sort('instrument', 't_cancel', 'Order')
          .with_columns(algo.alias('algo'), (pl.col('v_fill') > 0).alias('part'),
                        (pl.col('instrument') != pl.col('instrument').shift(1)).fill_null(True).alias('new_stk')))
    run_cols = []
    for k in FAST:
        f = d <= k
        start = pl.col('new_stk') | (f != f.shift(1)).fill_null(True)
        run_cols += [f.sum().alias(f'n_fast{k}'), pl.col('v').filter(f).sum().alias(f'v_fast{k}'),
                     (start & f).sum().alias(f'runs_fast{k}'), (start & ~f).sum().alias(f'runs_norm{k}'),
                     (pl.col('algo') & ~f).sum().alias(f'n_spec{k}')]
    T = pl.col('t_cancel')
    feat = cc.group_by('instrument').agg(
        pl.len().alias('n'), pl.col('v').sum(),
        (pl.col('side') == 'B').sum().alias('n_B'), pl.col('v').filter(pl.col('side') == 'B').sum().alias('v_B'),
        pl.col('part').sum().alias('n_part'), pl.col('v').filter(pl.col('part')).sum().alias('v_part'),
        pl.col('minute').n_unique().alias('n_act_min'),
        (T < 100000000).sum().alias('n_open'), pl.col('v').filter(T < 100000000).sum().alias('v_open'),
        (T >= 143000000).sum().alias('n_close'), pl.col('v').filter(T >= 143000000).sum().alias('v_close'),
        (T >= 130000000).sum().alias('n_pm'), pl.col('v').filter(T >= 130000000).sum().alias('v_pm'),
        pl.col('algo').sum().alias('n_algo'), pl.col('v').filter(pl.col('algo')).sum().alias('v_algo'),
        (pl.col('algo') & (pl.col('side') == 'B')).sum().alias('n_algo_B'),
        (d <= 5000).sum().alias('n_le5s'), (d <= 30000).sum().alias('n_le30s'),
        d.median().alias('dur_med'), *run_cols)
    pm = (cc.filter(pl.col('part')).group_by('instrument', 'minute').len()
          .with_columns((pl.col('len') / pl.col('len').sum().over('instrument')).alias('p'))
          .group_by('instrument').agg((-(pl.col('p') * pl.col('p').log())).sum().alias('part_min_entropy')))
    orders = (e.filter(cont('TradeTime')).group_by('instrument').agg(
        pl.len().alias('n_order'), (pl.col('TradeTime') // 100000).n_unique().alias('n_order_min')))
    trd = (tt.filter(cont('TradeTime')).group_by('instrument').agg(
        pl.len().alias('n_trade'), pl.col('Volume').sum().alias('v_trade')))
    base = pl.concat([orders.select('instrument'), trd.select('instrument')]).unique().collect()
    out = (base.join(orders.collect(), on='instrument', how='left').join(trd.collect(), on='instrument', how='left')
           .join(feat, on='instrument', how='left').join(pm, on='instrument', how='left')
           .join(auc, on='instrument', how='left'))
    return out


def run_day(date):
    import polars as pl
    f = OUT / f'{date}.parquet'
    if f.exists():
        return date, 'skip', 0
    t0 = time.time()
    try:
        df = pl.concat([day_ex(date, ex) for ex in ('SH', 'SZ')], how='diagonal_relaxed')
        df = df.with_columns(pl.lit(int(date)).alias('date')).select('date', pl.exclude('date'))
        tmp = f.with_suffix('.tmp')
        df.write_parquet(tmp)
        tmp.rename(f)
        return date, f'ok {df.height} 只', time.time() - t0
    except Exception as ex:
        return date, f'ERROR {type(ex).__name__}: {ex}', time.time() - t0


def days_between(a, b):
    ds = sorted(x.name for x in (SRC / 'l2_entrust').iterdir() if x.name.isdigit() and a <= x.name <= b)
    return [x for x in ds if (SRC / 'l2_trades' / x / 'LV2_SZ.parquet').exists()
            and (SRC / 'l2_trades' / x / 'LV2_SH.parquet').exists()]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('start'); ap.add_argument('end')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--threads', type=int, default=0, help='每个进程的 polars 线程数，默认 48/workers')
    a = ap.parse_args()
    th = a.threads or max(2, 48 // a.workers)
    os.environ['POLARS_MAX_THREADS'] = str(th)
    OUT.mkdir(parents=True, exist_ok=True)
    days = days_between(a.start, a.end)
    todo = [x for x in days if not (OUT / f'{x}.parquet').exists()]
    print(f'{a.start}-{a.end}: {len(days)} 个交易日，待算 {len(todo)}；{a.workers} 进程 × {th} 线程；输出 {OUT}', flush=True)
    t0, done = time.time(), 0
    if a.workers == 1:
        it = map(run_day, todo)
    else:
        import multiprocessing as mp
        pool = mp.get_context('spawn').Pool(a.workers)
        it = pool.imap_unordered(run_day, todo)
    for date, msg, sec in it:
        done += 1
        el = time.time() - t0
        eta = el / done * (len(todo) - done) / 60
        print(f'[{done}/{len(todo)}] {date} {msg} {sec:.0f}s | 已用 {el / 60:.1f} 分，预计还要 {eta:.0f} 分', flush=True)
    print('全部完成', flush=True)
