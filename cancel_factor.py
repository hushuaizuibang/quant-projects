#!/usr/bin/env python3
"""第 3 步（v2）：从日度撤单特征（feat/*.parquet）构建因子并做 RankIC 检验。

用法: python3 -u cancel_factor.py            # 用 feat/ 里已有的全部日期
      python3 -u cancel_factor.py 20260101 20261216

标签：t 日收盘后得到因子，t+1 日开盘 30 分钟 VWAP 买入，t+1+h 日开盘 30 分钟 VWAP 卖出，h = 1/5/10/20。
筛选（研报口径）：剔除 t 日 ST/*ST/退市整理、上市不满 365 天、t 日收盘涨停或跌停、t+1 日一字涨停（买不进）、
      t+1 日停牌；另要求当天撤单笔数 >= 20。
中性化：每天把因子去极值（中位数 ± 5 倍 MAD）、标准化后，对 log(总市值) + 中信一级行业哑变量回归取残差。
数据：xqf/data 下 Wind 表 ASHAREEODDERIVATIVEINDICATOR（市值、流通股本、涨跌停状态）、ASHAREEODPRICES
      （开高低、涨停价、交易状态）、ASHAREST/st.csv、ASHAREDESCRIPTION.csv（上市日）、ASHAREINDUSTRIESCLASSCITICS。
输出：~/work/cancel/factors.parquet、~/work/cancel/ic_summary.csv，屏幕打印汇总。
"""
import os, sys, glob, re, time
from pathlib import Path
import numpy as np
import polars as pl

WORK = Path(os.environ.get('CANCEL_WORK', Path.home() / 'work' / 'cancel'))
FEAT = WORK / 'feat'
XQ = Path(os.environ.get('XQ_DATA', '/data/xq'))
VWAP_DIR = XQ / 'MarketData' / 'vwap_daily'
WIND = XQ / 'xqf' / 'data'
HORIZONS = [1, 5, 10, 20]
K = 3000          # 快撤门槛（毫秒），用于广发的 spec/switch/runlen 因子
MIN_N = 20        # 当天撤单笔数下限
EPS = 1e-12
c = pl.col
t0 = time.time()


def log(*a):
    print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)


def ym_range(d0, d1):
    """d0..d1（含）之间的年月列表，如 202512, 202601 ..."""
    y, m = divmod(d0 // 100, 100)
    out = []
    while y * 100 + m <= d1 // 100:
        out.append(y * 100 + m)
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return out


def add_months(d, k):
    """日期 d（YYYYMMDD）往后推 k 个月，返回该月 1 日。"""
    y, m = divmod(d // 100, 100)
    m += k
    y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
    return y * 10000 + m * 100 + 1


def read_monthly(dirname, cols, d0, d1):
    """读 Wind 按月表，全部按字符串读，再由调用方转类型。"""
    parts = []
    for ym in ym_range(d0, d1):
        f = WIND / dirname / f'{ym}.csv'
        if not f.exists():
            continue
        try:
            df = pl.read_csv(f, columns=cols, infer_schema_length=0)
            parts.append(df)
        except Exception as e:
            log(f'  读 {dirname}/{ym}.csv 失败：{type(e).__name__}: {str(e)[:120]}')
    if not parts:
        raise SystemExit(f'{dirname} 在 {d0}-{d1} 没读到任何文件')
    return pl.concat(parts).with_columns(c('date').cast(pl.Int64))


def num(x):
    return c(x).str.strip_chars().cast(pl.Float64, strict=False)


# ---------------- 1. 读日度特征 ----------------
files = sorted(FEAT.glob('*.parquet'))
if len(sys.argv) >= 3:
    lo, hi = sys.argv[1], sys.argv[2]
    files = [f for f in files if lo <= f.stem <= hi]
if not files:
    sys.exit('feat/ 里没有可用的日期')
feat = pl.concat([pl.read_parquet(f) for f in files], how='diagonal_relaxed')
feat = feat.with_columns(c('date').cast(pl.Int64)).sort('instrument', 'date')
dates = sorted(feat['date'].unique().to_list())
D0, D1 = dates[0], dates[-1]
log(f'特征：{len(dates)} 天（{D0}-{D1}），{feat.height:,} 行')

# ---------------- 2. VWAP 标签 ----------------
vfiles = [VWAP_DIR / f'{ym}.csv' for ym in ym_range(D0, add_months(D1, 3))]
vfiles = [f for f in vfiles if f.exists()]
parts = []
for f in vfiles:
    try:
        parts.append(pl.read_csv(f, columns=['date', 'instrument', 'vwap30min'],
                                 schema_overrides={'date': pl.Int64, 'instrument': pl.Utf8, 'vwap30min': pl.Float64}))
    except Exception as e:
        log('跳过', f.name, type(e).__name__)
vw = (pl.concat(parts).filter(c('vwap30min') > 0)
      .unique(['date', 'instrument'], keep='last').sort('instrument', 'date'))
pa = vw.filter(c('instrument') == '000001.SZ')['vwap30min']
if pa.len() == 0 or float(pa.median()) < 40:
    sys.exit('vwap30min 看起来不是复权价（000001.SZ 中位数 < 40），停止，避免收益算错')
log(f'VWAP：{len(vfiles)} 个月文件，{vw.height:,} 行，{vw["date"].min()}-{vw["date"].max()}（已复权）')

cal = pl.DataFrame({'date': sorted(vw['date'].unique().to_list())}).with_row_index('pos').with_columns(
    c('pos').cast(pl.Int64))
nxt = cal.select(c('date'), c('date').shift(-1).alias('date1'))       # 下一个交易日
px = vw.join(cal, on='date').select('instrument', 'pos', c('vwap30min').alias('p'))
lab = feat.select('date', 'instrument').join(cal, on='date', how='left')
lab = (lab.with_columns((c('pos') + 1).alias('k'))
       .join(px.rename({'pos': 'k', 'p': 'p_in'}), on=['instrument', 'k'], how='left').drop('k'))
for h in HORIZONS:
    lab = (lab.with_columns((c('pos') + 1 + h).alias('k'))
           .join(px.rename({'pos': 'k', 'p': f'p_out{h}'}), on=['instrument', 'k'], how='left').drop('k'))
lab = lab.with_columns(*[(c(f'p_out{h}') / c('p_in') - 1).alias(f'ret{h}') for h in HORIZONS])
lab = lab.join(nxt, on='date', how='left').select('date', 'date1', 'instrument', *[f'ret{h}' for h in HORIZONS])
r1 = lab['ret1'].drop_nulls()
log(f'标签检查：ret1 有值 {r1.len():,}，中位数 {float(r1.median()):+.4%}，|ret1|>25% 占 {float((r1.abs() > 0.25).mean()):.4%}')

# ---------------- 3. Wind 数据：市值、涨跌停、停牌、ST、上市日、行业 ----------------
der = read_monthly('ASHAREEODDERIVATIVEINDICATOR',
                   ['date', 'instrument', 'S_VAL_MV', 'FLOAT_A_SHR_TODAY', 'UP_DOWN_LIMIT_STATUS'], D0, add_months(D1, 1))
der = der.select('date', 'instrument', num('S_VAL_MV').alias('mv'), num('FLOAT_A_SHR_TODAY').alias('float_shr'),
                 num('UP_DOWN_LIMIT_STATUS').alias('lim')).unique(['date', 'instrument'], keep='last')
eod = read_monthly('ASHAREEODPRICES', ['date', 'instrument', 'S_DQ_OPEN', 'S_DQ_HIGH', 'S_DQ_LOW', 'S_DQ_LIMIT',
                                       'S_DQ_TRADESTATUS'], D0, add_months(D1, 1))
eod = eod.select('date', 'instrument',
                 ((num('S_DQ_OPEN') >= num('S_DQ_LIMIT') - 1e-6) & (num('S_DQ_HIGH') == num('S_DQ_LOW'))).alias('yizi_up'),
                 c('S_DQ_TRADESTATUS').str.contains('停牌').fill_null(False).alias('halt')
                 ).unique(['date', 'instrument'], keep='last')
log(f'市值/涨跌停：{der.height:,} 行；日行情：{eod.height:,} 行；'
    f'涨跌停状态非 0 占 {float((der["lim"].fill_null(0) != 0).mean()):.2%}')

st = pl.read_csv(WIND / 'ASHAREST' / 'st.csv', infer_schema_length=0)
st = st.rename({k: k.strip() for k in st.columns}).select(
    c('S_INFO_WINDCODE').str.strip_chars().alias('instrument'),
    c('S_TYPE_ST').str.strip_chars().alias('typ'),
    c('ENTRY_DT').str.strip_chars().cast(pl.Int64, strict=False).alias('st_in'),
    c('REMOVE_DT').str.strip_chars().cast(pl.Int64, strict=False).fill_null(99999999).alias('st_out'))
st = st.filter(c('st_in').is_not_null())
log(f'ST 记录：{st.height:,} 条，类型 {sorted(st["typ"].unique().to_list())}')

desc = pl.read_csv(WIND / 'ASHAREDESCRIPTION.csv', infer_schema_length=0)
code_col = next(k for k in desc.columns if 'WINDCODE' in k.upper())
list_col = next(k for k in desc.columns if 'LISTDATE' in k.upper())
desc = desc.select(c(code_col).str.strip_chars().alias('instrument'),
                   c(list_col).str.strip_chars().str.slice(0, 8).cast(pl.Int64, strict=False).alias('list_dt')
                   ).filter(c('list_dt').is_not_null()).unique('instrument', keep='last')
log(f'上市日：{desc.height:,} 只（字段 {list_col}）')

ind = read_monthly('ASHAREINDUSTRIESCLASSCITICS', ['date', 'instrument', 'CODELV1'], D0, D1)
ind = ind.select('date', 'instrument', c('CODELV1').str.strip_chars().str.slice(0, 3).alias('ind')
                 ).unique(['date', 'instrument'], keep='last')
log(f'中信行业：{ind["ind"].n_unique()} 个一级行业')

# ---------------- 4. 构建因子 ----------------
vn = c('v') - c(f'v_fast{K}')                      # 普通撤单量
nn = c('n') - c(f'n_fast{K}')                      # 普通撤单笔数
rn = c(f'runs_norm{K}')
rf = c(f'runs_fast{K}')
daily = {
    # 广发（研报未给公式，按名字推断；_v2/_cnt 等是备选写法）
    'gf_cnt_per_min': c('n') / c('n_act_min'),
    'gf_rel_cnt_per_min': (c('n') / c('n_act_min')) / (c('n_order') / c('n_order_min') + EPS),
    'gf_rel_cnt_per_min_ts': (c('n') / c('n_act_min')) / (c('cpm_ma20') + EPS),   # 相对自身过去 20 天
    'gf_open_share': c('n_open') / c('n'),
    'gf_close_minus_open': (c('n_close') - c('n_open')) / c('n'),
    'gf_pm_vol_share': c('v_pm') / c('v'),
    'gf_spec_in_normal': c(f'n_spec{K}') / (nn + EPS),
    'gf_switch_diff_vol': rf / (c(f'v_fast{K}') + EPS) - rn / (vn + EPS),
    'gf_switch_diff_cnt': rf / (c(f'n_fast{K}') + EPS) - rn / (nn + EPS),
    'gf_runlen_diff_vol': c(f'v_fast{K}') / (rf + EPS) - vn / (rn + EPS),
    'gf_runlen_diff_cnt': c(f'n_fast{K}') / (rf + EPS) - nn / (rn + EPS),
    'gf_part_min_entropy': c('part_min_entropy'),
    'gf_part_min_entropy_norm': c('part_min_entropy') / (pl.min_horizontal(c('n_part'), pl.lit(237)).cast(pl.Float64).log() + EPS),
    # 开源
    'kf_tox': c('n_le5s') / (c('n_le30s') + EPS),
    'kf_auc_sell': c('v_auc_S') / (c('float_shr') * 1e4 + EPS),     # 三小将：竞价卖撤量 / 流通 A 股（万股）
    # 基准：撤单量 / 成交量
    'base_cancel_ratio': c('v') / (c('v_trade') + EPS),
}
f = (feat.join(der.select('date', 'instrument', 'float_shr'), on=['date', 'instrument'], how='left')
     .sort('instrument', 'date')
     .with_columns((c('n') / c('n_act_min')).rolling_mean(20, min_samples=10).shift(1).over('instrument').alias('cpm_ma20')))
f = f.with_columns(**{k: e.cast(pl.Float64) for k, e in daily.items()})
f = f.with_columns([c(k).fill_nan(None) for k in daily])
f = f.with_columns(pl.when(c('n_part') < 2).then(None).otherwise(c('gf_part_min_entropy_norm')).alias('gf_part_min_entropy_norm'))
smooth = []
for k in daily:
    smooth += [c(k).rolling_mean(5, min_samples=3).over('instrument').alias(f'{k}_ma5'),
               c(k).rolling_mean(20, min_samples=10).over('instrument').alias(f'{k}_ma20')]
f = f.with_columns(smooth)
s10 = lambda x: c(x).cast(pl.Float64).rolling_sum(10, min_samples=6).over('instrument')
p = s10('n_algo_B') / (s10('n_algo') + EPS)
f = f.with_columns(
    (s10('n_algo') / s10('n')).alias('xb_accr'),
    (s10('n_algo_B') / s10('n')).alias('xb_babr'),
    (s10('n_algo_B') / s10('n_B')).alias('xb_babr_b'),
    (s10('v_algo') / s10('v')).alias('xb_acvr'),
    (-(p * (p + EPS).log()) - (1 - p) * ((1 - p) + EPS).log()).alias('xb_ace'))
FACT = [k for k in daily] + [f'{k}_ma{w}' for k in daily for w in (5, 20)] + \
       ['xb_accr', 'xb_babr', 'xb_babr_b', 'xb_acvr', 'xb_ace']
f = f.select('date', 'instrument', 'n', *FACT)
f.write_parquet(WORK / 'factors.parquet')
log(f'因子：{len(FACT)} 个（含平滑版本），已存 {WORK / "factors.parquet"}')

# ---------------- 5. 样本筛选 ----------------
df = (f.join(lab, on=['date', 'instrument'], how='left')
      .join(der.select('date', 'instrument', 'mv', 'lim'), on=['date', 'instrument'], how='left')
      .join(eod.rename({'date': 'date1', 'yizi_up': 'yizi1', 'halt': 'halt1'}), on=['date1', 'instrument'], how='left')
      .join(desc, on='instrument', how='left')
      .join(ind, on=['date', 'instrument'], how='left'))
# ST：t 日处于任一 ST 区间
st_hit = (df.select('date', 'instrument').join(st, on='instrument', how='inner')
          .filter((c('date') >= c('st_in')) & (c('date') < c('st_out')))
          .select('date', 'instrument').unique().with_columns(pl.lit(True).alias('is_st')))
df = df.join(st_hit, on=['date', 'instrument'], how='left').with_columns(c('is_st').fill_null(False))
age_ok = (c('date').cast(pl.Utf8).str.to_date('%Y%m%d') - c('list_dt').cast(pl.Utf8).str.to_date('%Y%m%d', strict=False)
          ).dt.total_days() >= 365
steps = [('全部', pl.lit(True)), ('撤单>=20笔', c('n') >= MIN_N), ('非ST', ~c('is_st')),
         ('上市满1年', age_ok.fill_null(False)), ('t日未涨跌停', c('lim').fill_null(0) == 0),
         ('t+1非一字涨停', ~c('yizi1').fill_null(False)), ('t+1未停牌', ~c('halt1').fill_null(False)),
         ('t+1有价格', c('ret1').is_not_null()), ('有市值行业', c('mv').is_not_null() & (c('mv') > 0) & c('ind').is_not_null())]
cond = pl.lit(True)
nd = df['date'].n_unique()
msg = []
for name, e in steps:
    cond = cond & e
    msg.append(f'{name} {df.filter(cond).height / nd:.0f}')
log('样本逐步筛选（平均每天只数）：' + ' → '.join(msg))
df = df.filter(cond).with_columns(c('mv').log().alias('lmv')).sort('date', 'instrument')
log(f'检验样本：{df.height:,} 行')

# ---------------- 6. 市值 + 行业中性化 ----------------
dnum = df['date'].to_numpy()
starts = np.r_[0, np.flatnonzero(dnum[1:] != dnum[:-1]) + 1, len(dnum)]
lmv = df['lmv'].to_numpy()
dum = df.select(c('ind').fill_null('NA')).to_dummies().to_numpy().astype(np.float64)


def zs(a):
    med = np.nanmedian(a)
    mad = np.nanmedian(np.abs(a - med)) * 1.4826
    if mad > 0:
        a = np.clip(a, med - 5 * mad, med + 5 * mad)
    s = np.nanstd(a)
    return (a - np.nanmean(a)) / s if s > 0 else a * np.nan


neu = {}
for x in FACT:
    y = df[x].to_numpy().astype(np.float64)
    out = np.full_like(y, np.nan)
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        yy = y[a:b]
        ok = np.isfinite(yy) & np.isfinite(lmv[a:b])
        if ok.sum() < 100:
            continue
        X = np.column_stack([zs(lmv[a:b][ok]), dum[a:b][ok]])
        X = X[:, X.std(0) > 0]
        X = np.column_stack([np.ones(ok.sum()), X])
        z = zs(yy[ok])
        beta, *_ = np.linalg.lstsq(X, z, rcond=None)
        out[a:b][ok] = z - X @ beta
    neu[x + '__n'] = out
df = df.with_columns([pl.Series(k, v) for k, v in neu.items()])
log('中性化完成（log 总市值 + 中信一级行业）')

# ---------------- 7. 检验 ----------------
mid = sorted(df['date'].unique().to_list())
mid = mid[len(mid) // 2]


def ic_stats(x, rcol):
    d = df.select('date', c(x).alias('x'), c(x + '__n').alias('xn'), c(rcol).alias('r')).drop_nulls()
    if d.height == 0:
        return None
    g = (d.group_by('date').agg(pl.corr('x', 'r', method='spearman').alias('ic'),
                                pl.corr('xn', 'r', method='spearman').alias('ic_n'), pl.len().alias('cnt'))
         .filter(c('cnt') >= 100).sort('date'))
    out = {}
    for col in ('ic', 'ic_n'):
        a = g[col].drop_nulls().to_numpy()
        if a.size < 2:
            return None
        m, s = a.mean(), a.std(ddof=1)
        out[col] = m
        out[col + '_ir'] = m / s if s > 0 else np.nan
        out[col + '_win'] = (np.sign(a) == np.sign(m)).mean()
    out['days'] = g.height
    out['ic_h1'] = g.filter(c('date') < mid)['ic'].mean()
    out['ic_h2'] = g.filter(c('date') >= mid)['ic'].mean()
    # 十分组（按中性化后因子）：各组平均收益，多空 = 第 10 组 - 第 1 组
    q = (d.with_columns(((c('xn').rank() / c('xn').count()).over('date') * 10).ceil().clip(1, 10).cast(pl.Int8).alias('g'))
         .group_by('date', 'g').agg(c('r').mean()).group_by('g').agg(c('r').mean()).sort('g'))
    gr = dict(zip(q['g'].to_list(), q['r'].to_list()))
    out['g1'], out['g10'] = gr.get(1, np.nan), gr.get(10, np.nan)
    out['ls'] = out['g10'] - out['g1']
    ks = sorted(gr)
    out['mono'] = float(np.corrcoef(np.argsort(np.argsort([gr[k] for k in ks])), ks)[0, 1]) if len(ks) >= 5 else np.nan
    return out


res = []
for x in FACT:
    for h in HORIZONS:
        s = ic_stats(x, f'ret{h}')
        if s:
            res.append({'factor': x, 'h': h, **s})
R = pl.DataFrame(res)
R.write_csv(WORK / 'ic_summary.csv')
log(f'检验完成，已存 {WORK / "ic_summary.csv"}')

# ---------------- 8. 打印 ----------------
pl.Config.set_tbl_rows(300)
pl.Config.set_tbl_cols(30)
pl.Config.set_tbl_width_chars(250)
pl.Config.set_float_precision(2)
pl.Config.set_tbl_hide_dataframe_shape(True)
pl.Config.set_tbl_hide_column_data_types(True)
show = lambda t: print(t, flush=True)

print('\n================ 一、RankIC%（每格：原始 / 市值行业中性），按 h=20 中性 |IC| 排序 ================')
piv = R.select('factor', 'h', ((c('ic') * 100).round(2).cast(pl.Utf8) + ' / ' + (c('ic_n') * 100).round(2).cast(pl.Utf8)).alias('v')
               ).pivot(on='h', index='factor', values='v')
order = R.filter(c('h') == 20).select('factor', c('ic_n').abs().alias('k'))
piv = piv.join(order, on='factor', how='left').sort('k', descending=True, nulls_last=True).drop('k')
show(piv.rename({str(h): f'{h}日' for h in HORIZONS if str(h) in piv.columns}))

print('\n================ 二、h=20（广发口径）明细，按中性 |IC| 排序；十分组按中性因子 ================')
show(R.filter(c('h') == 20).sort(c('ic_n').abs(), descending=True)
     .select('factor', (c('ic') * 100).alias('IC%'), (c('ic_n') * 100).alias('中性IC%'), c('ic_n_ir').alias('中性ICIR'),
             c('ic_n_win').alias('胜率'), (c('ic_h1') * 100).alias('前半IC%'), (c('ic_h2') * 100).alias('后半IC%'),
             (c('g1') * 100).alias('G1%'), (c('g10') * 100).alias('G10%'), (c('ls') * 100).alias('多空%'),
             c('mono').alias('单调性'), 'days'))

print('\n================ 三、h=10（西部口径）西部因子 ================')
show(R.filter((c('h') == 10) & c('factor').str.starts_with('xb_'))
     .select('factor', (c('ic') * 100).alias('IC%'), (c('ic_n') * 100).alias('中性IC%'), c('ic_n_ir').alias('中性ICIR'),
             c('ic_n_win').alias('胜率'), (c('ls') * 100).alias('多空%'), c('mono').alias('单调性')))

print('\n================ 四、与研报对照（h=20；研报为其全样本，我们只是本次区间） ================')
ref = [('gf_rel_cnt_per_min', -9.19), ('gf_open_share_ma20', -5.79), ('gf_close_minus_open_ma5', 5.43),
       ('gf_pm_vol_share_ma20', 3.89), ('gf_spec_in_normal', 5.44), ('gf_switch_diff_vol_ma20', -4.33),
       ('gf_runlen_diff_vol_ma20', 6.59), ('gf_part_min_entropy_ma5', 8.70)]
alts = {'gf_rel_cnt_per_min': ['gf_cnt_per_min', 'gf_rel_cnt_per_min_ts'],
        'gf_switch_diff_vol_ma20': ['gf_switch_diff_cnt_ma20'], 'gf_runlen_diff_vol_ma20': ['gf_runlen_diff_cnt_ma20'],
        'gf_part_min_entropy_ma5': ['gf_part_min_entropy_norm_ma5']}


def get(k, col):
    r = R.filter((c('factor') == k) & (c('h') == 20))
    return round(float(r[col][0]) * 100, 2) if r.height else float('nan')


rows = []
for k, rp in ref:
    for kk in [k] + alts.get(k, []):
        v, vn_ = get(kk, 'ic'), get(kk, 'ic_n')
        rows.append({'因子': kk, '研报IC%': rp if kk == k else None, '原始IC%': v, '中性IC%': vn_,
                     '方向一致(原始/中性)': '/'.join('—' if np.isnan(t) else ('是' if np.sign(t) == np.sign(rp) else '否')
                                              for t in (v, vn_))})
show(pl.DataFrame(rows))
print(f'\n全部完成，用时 {(time.time() - t0) / 60:.1f} 分钟')
