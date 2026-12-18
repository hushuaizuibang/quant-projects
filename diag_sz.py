import sys, numpy as np, polars as pl
from pathlib import Path
f = Path.home() / 'work/cancel/life' / f'{sys.argv[1] if len(sys.argv) > 1 else "20261215"}_SZ.parquet'
d = pl.read_parquet(f).filter(pl.col('n_cancel_t') > 0).with_columns(
    pl.when(pl.col('n_cancel') > 0).then(pl.lit('both')).otherwise(pl.lit('trade_only')).alias('g'),
    pl.col('instrument').str.slice(0, 3).alias('board'))
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(250)
print(f, d.height)
print(d.group_by('board', 'g').len().sort('board', 'g'))
print(d.group_by('g').agg(pl.col('instrument').n_unique().alias('股票数'), pl.len().alias('笔数'),
      (pl.col('price') == 0).mean().alias('价格为0'), (pl.col('cancel_type') == 'partial').mean().alias('部撤'),
      (pl.col('vol_rest') == 0).mean().alias('撤后无剩余'), pl.col('vol_cancel_t').mean().alias('平均撤单量'),
      (pl.col('side') == 'B').mean().alias('买单占比'), (pl.col('cancel_sess') == 'continuous').mean().alias('连续竞价'),
      (pl.col('dur_ms') <= 0).mean().alias('时长<=0')))
for g in ['both', 'trade_only']:
    x = d.filter((pl.col('g') == g) & (pl.col('dur_ms') >= 0))['dur_ms'].to_numpy()
    if x.size == 0: print(g, '无'); continue
    c = np.bincount(np.clip(x, 0, 60000), minlength=60001)
    r = lambda m: c[m - 20:m + 21].sum() / 41 / ((c[m - 200:m - 60].sum() + c[m + 61:m + 201].sum()) / 280 + 1e-9)
    print(g, '时长分位(ms) 10/50/90:', np.percentile(x, [10, 50, 90]).astype(int).tolist(),
          ' 脉冲倍数 1s/3s/5s:', [round(float(r(k * 1000)), 1) for k in (1, 3, 5)])
s = d.filter(pl.col('g') == 'trade_only').group_by('instrument').len().sort('len', descending=True)
print('trade_only 最多的股票:', s.head(5).rows())
if s.height:
  one = s.row(0)[0]
  print(d.filter((pl.col('instrument') == one)).sort('t_cancel').select(
    'Order', 'g', 'side', 'price', 't_add', 't_cancel', 'vol_orig', 'vol_fill', 'vol_cancel_t', 'dur_ms').head(12))
