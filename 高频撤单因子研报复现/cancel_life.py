#!/usr/bin/env python3
"""撤单因子复现 第 1 步：委托生命周期表 + 数据校验

只读 /data/l2 的原始逐笔数据；结果只写到 ~/work/cancel/life/{日期}_{交易所}.parquet
用法: python3 -u cancel_life.py 20261215 20220104

生命周期表每个委托一行：
  instrument, Order, side(B/S), price, t_add, t_cancel(HHMMSSmmm)
  vol_orig  原始委托量（沪市 = 委托表里的剩余量 + 委托时刻之前/同时的即时成交量）
  vol_fill  成交量    vol_cancel 撤单量    vol_rest = 原始 - 成交 - 撤单（收盘时仍挂着的量）
  dur_ms    撤单时间 - 委托时间（毫秒）
  cancel_type  none / full（未成交即撤）/ partial（部分成交后撤）
  cancel_sess  auction(9:15-9:25) / continuous(9:30-14:57) / other
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

SRC = Path(os.environ.get('L2_SRC', '/data/l2'))
OUT = Path(os.environ.get('CANCEL_OUT', Path.home() / 'work' / 'cancel' / 'life'))
PREFIX = {'SH': ['60', '68'], 'SZ': ['00', '30']}
KEY = ['instrument', 'Order']
AUC0, AUC1 = 91500000, 92500000
CON0, CON1 = 93000000, 145700000


def to_ms(c):
    """HHMMSSmmm 整数 -> 当日毫秒数"""
    return (c // 10_000_000) * 3_600_000 + (c // 100_000 % 100) * 60_000 + c % 100_000


def is_stock(ex):
    return pl.col('instrument').str.slice(0, 2).is_in(PREFIX[ex])


def scan_trades(date, ex):
    return (pl.scan_parquet(SRC / 'l2_trades' / date / f'LV2_{ex}.parquet')
            .select('instrument', 'TradeTime', 'Price', 'Volume', 'BidOrder', 'AskOrder')
            .filter(is_stock(ex)))


def build_life(date, ex):
    e = (pl.scan_parquet(SRC / 'l2_entrust' / date / f'entrust_{ex}_{date}.parquet')
         .select('instrument', 'TradeTime', 'Order', 'BSFlag', 'OrderKind', 'Price', 'Volume')
         .filter(is_stock(ex)))
    adds = (e.filter(pl.col('OrderKind') == 'A').group_by(KEY).agg(
        pl.col('BSFlag').first().alias('side_a'),
        pl.col('TradeTime').min().alias('t_add'),
        pl.col('Price').first().alias('price'),
        pl.col('Volume').sum().alias('vol_add'),
        pl.len().alias('n_add')))
    cans = (e.filter(pl.col('OrderKind') == 'D').group_by(KEY).agg(
        pl.col('BSFlag').first().alias('side_d'),
        pl.col('TradeTime').min().alias('t_cancel_e'),
        pl.col('Volume').sum().alias('vol_cancel_e'),
        pl.len().alias('n_cancel')))
    # 成交表里混有撤单记录：只有一边委托号（另一边沪市为 null、深市为 0）。真成交两边都有委托号。
    t = scan_trades(date, ex)
    bid, ask = pl.col('BidOrder').fill_null(0), pl.col('AskOrder').fill_null(0)
    tt = t.filter((bid > 0) & (ask > 0))
    cans_t = (t.filter((bid > 0) != (ask > 0))
              .select('instrument', pl.when(bid > 0).then(bid).otherwise(ask).alias('Order'), 'TradeTime', 'Volume')
              .group_by(KEY).agg(pl.col('TradeTime').min().alias('t_cancel_t'),
                                 pl.col('Volume').sum().alias('vol_cancel_t'),
                                 pl.len().alias('n_cancel_t')))
    fills = pl.concat([
        tt.filter(pl.col('BidOrder') > 0).select(
            'instrument', pl.col('BidOrder').alias('Order'), 'TradeTime', 'Volume', pl.lit('B').alias('side_f')),
        tt.filter(pl.col('AskOrder') > 0).select(
            'instrument', pl.col('AskOrder').alias('Order'), 'TradeTime', 'Volume', pl.lit('S').alias('side_f')),
    ])
    fagg = (fills.join(adds.select(*KEY, 't_add'), on=KEY, how='left').group_by(KEY).agg(
        pl.col('side_f').first(),
        pl.col('Volume').sum().alias('vol_fill'),
        pl.col('Volume').filter(pl.col('TradeTime') <= pl.col('t_add')).sum().alias('vol_fill_at_add'),
        pl.col('TradeTime').min().alias('t_fill_first'),
        pl.col('TradeTime').max().alias('t_fill_last'),
        pl.len().alias('n_fill')))

    life = (adds.join(fagg, on=KEY, how='full', coalesce=True)
                .join(cans, on=KEY, how='full', coalesce=True)
                .join(cans_t, on=KEY, how='full', coalesce=True))
    # 撤单时间：深市委托表里 D 的时间被填成了原委托时间，只能用成交表里撤单记录的时间；沪市用委托表 D 的时间
    t_cancel = (pl.coalesce('t_cancel_t', 't_cancel_e') if ex == 'SZ'
                else pl.coalesce('t_cancel_e', 't_cancel_t'))
    life = life.with_columns(t_cancel.alias('t_cancel'),
                             pl.coalesce('vol_cancel_e', 'vol_cancel_t').alias('vol_cancel'))
    zero = ['vol_add', 'vol_fill', 'vol_fill_at_add', 'vol_cancel', 'n_add', 'n_fill', 'n_cancel', 'n_cancel_t']
    life = life.with_columns(pl.col(zero).fill_null(0))
    has_add = pl.col('n_add') > 0
    base = pl.col('vol_add') + pl.col('vol_fill_at_add') if ex == 'SH' else pl.col('vol_add')
    orig = pl.when(has_add).then(base).otherwise(pl.col('vol_fill'))
    life = (life.with_columns(pl.coalesce('side_a', 'side_d', 'side_f').alias('side'), orig.alias('vol_orig'))
            .with_columns(
                (pl.col('vol_orig') - pl.col('vol_fill') - pl.col('vol_cancel')).alias('vol_rest'),
                (to_ms(pl.col('t_cancel')) - to_ms(pl.col('t_add'))).alias('dur_ms'),
                pl.when(pl.col('vol_cancel') == 0).then(pl.lit('none'))
                  .when(pl.col('vol_fill') == 0).then(pl.lit('full'))
                  .otherwise(pl.lit('partial')).alias('cancel_type'),
                pl.when(pl.col('t_cancel').is_null()).then(pl.lit(None, dtype=pl.String))
                  .when(pl.col('t_cancel').is_between(AUC0, AUC1)).then(pl.lit('auction'))
                  .when(pl.col('t_cancel').is_between(CON0, CON1)).then(pl.lit('continuous'))
                  .otherwise(pl.lit('other')).alias('cancel_sess'))
            .drop('side_a', 'side_d', 'side_f')
            .sort(KEY))
    return life.collect()


def pct(a, b):
    return f'{a / b:.2%}' if b else 'nan'


def report(date, ex, life):
    n = life.height
    print(f'\n######## {date} {ex}  股票委托 {n:,} 笔')
    print('  [重复] 同一委托号多条 A:', life.filter(pl.col('n_add') > 1).height,
          ' 多条 D:', life.filter(pl.col('n_cancel') > 1).height)
    noadd = life.filter(pl.col('n_add') == 0)
    print(f'  [缺委托] 没有 A 记录的委托 {noadd.height:,}（{pct(noadd.height, n)}），其中带撤单的',
          noadd.filter(pl.col('vol_cancel') > 0).height, '（只有成交的 = 即时全部成交的单，沪市正常，深市应接近 0）')
    t = scan_trades(date, ex)
    bid, ask = pl.col('BidOrder').fill_null(0), pl.col('AskOrder').fill_null(0)
    nt = t.select(pl.len()).collect().item()
    nc = t.filter((bid > 0) != (ask > 0)).select(pl.len()).collect().item()
    n0 = t.filter((bid == 0) & (ask == 0)).select(pl.len()).collect().item()
    print(f'  [成交表] 共 {nt:,} 行：只有一边委托号（视为撤单记录）{nc:,}，两边都没有 {n0:,}，'
          f'价格<=0 {t.filter(pl.col("Price") <= 0).select(pl.len()).collect().item():,}')
    ce, ct = pl.col('n_cancel') > 0, pl.col('n_cancel_t') > 0
    both = life.filter(ce & ct)
    print(f'  [撤单对照] 委托表有 D {life.filter(ce).height:,}；成交表有撤单记录 {life.filter(ct).height:,}；'
          f'两边都有 {both.height:,}；只在委托表 {life.filter(ce & ~ct).height:,}；只在成交表 {life.filter(~ce & ct).height:,}')
    if both.height:
        print(f"      两边撤单量一致 {pct(both.filter(pl.col('vol_cancel_e') == pl.col('vol_cancel_t')).height, both.height)}；"
              f"委托表 D 时间 = 委托时间 {pct(both.filter(pl.col('t_cancel_e') == pl.col('t_add')).height, both.height)}；"
              f"两表撤单时间一致 {pct(both.filter(pl.col('t_cancel_e') == pl.col('t_cancel_t')).height, both.height)}")
        gap = (to_ms(both['t_cancel_e']) - to_ms(both['t_cancel_t'])).abs().to_numpy()
        print('      两表撤单时间差(ms) 50/90/99 分位:', np.percentile(gap, [50, 90, 99]).astype(int).tolist())
    bad = life.filter(pl.col('vol_rest') < 0)
    print(f'  [守恒] 成交+撤单 > 原始量的委托 {bad.height:,}（{pct(bad.height, n)}）')
    if ex == 'SH':
        print(f"  [沪市还原] 有即时成交（成交时间<=委托时间）的委托 {life.filter(pl.col('vol_fill_at_add') > 0).height:,}")
    if bad.height:
        print(bad.select(*KEY, 'side', 't_add', 't_cancel', 'vol_add', 'vol_fill', 'vol_fill_at_add',
                         'vol_cancel', 'vol_orig').head(6))

    c = life.filter(pl.col('cancel_sess') == 'continuous')
    tvol = (t.filter((bid > 0) & (ask > 0) & pl.col('TradeTime').is_between(CON0, CON1))
            .select(pl.col('Volume').sum()).collect().item())
    cv = c['vol_cancel'].sum()
    print(f'  [连续竞价撤单] {c.height:,} 笔；撤单量/成交量 = {cv / tvol:.2f}（研报：2024 年后略高于 1）')
    for k in ['full', 'partial']:
        s = c.filter(pl.col('cancel_type') == k)
        print(f'      {k:8s} 笔数占比 {pct(s.height, c.height):>7}  量占比 {pct(s["vol_cancel"].sum(), cv):>7}')
    print('      买撤 / 卖撤 笔数:', c.filter(pl.col('side') == 'B').height, '/', c.filter(pl.col('side') == 'S').height)
    print('  [其他时段撤单] 集合竞价', life.filter(pl.col('cancel_sess') == 'auction').height,
          ' 其他', life.filter(pl.col('cancel_sess') == 'other').height)

    d = c['dur_ms'].drop_nulls().to_numpy()
    print('  [撤单时长] 为负:', int((d < 0).sum()), ' 缺委托时间:', c['dur_ms'].null_count())
    d = d[d >= 0]
    if d.size == 0:
        return
    print('    分位数(ms) 10/25/50/75/90:', np.percentile(d, [10, 25, 50, 75, 90]).astype(int).tolist())
    print('    累计占比:', '  '.join(f'<={x}ms {np.mean(d <= x):.1%}' for x in [0, 100, 1000, 5000, 60000]))
    cnt = np.bincount(np.clip(d, 0, 60000).astype(np.int64), minlength=60001)[:60000]
    print('    脉冲检查：k 秒 ±20ms 内的密度 / 两侧 60–200ms 的密度（西部报告说 1、3、5 秒有脉冲）')
    for k in [1, 2, 3, 4, 5, 6, 9, 10, 15, 30]:
        m = k * 1000
        center = cnt[m - 20:m + 21].sum() / 41
        side = (cnt[m - 200:m - 60].sum() + cnt[m + 61:m + 201].sum()) / 280
        print(f'      {k:>2}s  中心 {center:9.1f}/ms  两侧 {side:9.1f}/ms  倍数 {center / side if side else float("nan"):5.1f}')
    b10 = cnt.reshape(-1, 10).sum(1)
    top = np.argsort(b10)[::-1][:12]
    print('    撤单最多的 10ms 区间（起点ms:笔数）:', [(int(i * 10), int(b10[i])) for i in top])
    top2 = 20 + np.argsort(b10[20:])[::-1][:12]
    print('    同上，只看 >=200ms:', [(int(i * 10), int(b10[i])) for i in top2])


if __name__ == '__main__':
    dates = sys.argv[1:] or ['20261215']
    OUT.mkdir(parents=True, exist_ok=True)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(200)
    for date in dates:
        for ex in ['SZ', 'SH']:
            t0 = time.time()
            life = build_life(date, ex)
            f = OUT / f'{date}_{ex}.parquet'
            life.write_parquet(f)
            report(date, ex, life)
            print(f'  用时 {time.time() - t0:.0f}s，已存 {f}')
