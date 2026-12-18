#!/usr/bin/env python3
"""第 4 步（v3）：按研报口径做分组回测 + 因子合成 + 净值曲线（只读 factors.parquet，不改单因子）。

用法: python3 -u cancel_bt.py                 # 默认每 20 个交易日调仓
      python3 -u cancel_bt.py 5               # 每 5 个交易日调仓

口径：
- 调仓日 t 收盘后用因子排序（市值 + 中信一级行业中性化后），按研报方向取前 10% 为 Q1、后 10% 为 Q10，
  t+1 日开盘 30 分钟 VWAP 等权买入，持有到下一次调仓（买入后不再调权重，随价格漂移）。
- 可选股票池与第 3 步相同：非 ST、上市满 365 天、t 日未涨跌停、t+1 非一字涨停、t+1 未停牌、当天撤单 >= 20 笔。
- 基准：同一股票池等权（同样调仓），以及中证全指 000985.CSI（若 AINDEXEODPRICES 里有）。
- 成本：单边 0.15%，按换手扣；换手 = 调仓时 0.5 × Σ|新权重 - 旧权重(漂移后)|。
- 夏普无风险利率 2%，一年按 244 个交易日。
合成因子（等权）：每个成分因子先按方向乘 ±1、做市值行业中性化并标准化，再取平均（至少一半成分有值）。
- combo_A：三小将 ma5、撤单量/成交量、正常撤单中算法占比、开盘撤单占比 ma20、TOX
- combo_B：combo_A 再加 每活跃分钟撤单数、尾盘减开盘 ma5、下午撤单量占比 ma20（研报方向、IC 显著的 3 个）
- combo_C：combo_B 去掉 下午撤单量占比 ma20（它和开盘撤单占比 ma20 相关 0.70，信息重复）
  v3：回测统一从"所有因子都有值"的第一个调仓日开始（v2 首期 ma 类因子无值，等于空仓，不公平）。
  注意：combo_A 的成分是看 2026 年回测结果挑的，有样本内偏差，要用 2022-2025 年检验。
输出：屏幕汇总表；~/work/cancel/bt_nav.csv（每日净值）；~/work/cancel/bt_nav.png（若装了 matplotlib）。
"""
import os, sys, time
from pathlib import Path
import numpy as np
import polars as pl

WORK = Path(os.environ.get('CANCEL_WORK', Path.home() / 'work' / 'cancel'))
XQ = Path(os.environ.get('XQ_DATA', '/data/xq'))
VWAP_DIR = XQ / 'MarketData' / 'vwap_daily'
WIND = XQ / 'xqf' / 'data'
REB = int(sys.argv[1]) if len(sys.argv) > 1 else 20
COST = 0.0015          # 单边
RF = 0.02
YEAR = 244
MIN_N = 20
c = pl.col
t0 = time.time()

# (因子列, 方向, 说明)。方向：研报 IC 为负则 -1（因子越小越好）；研报没给的按我们 2026 年 IC 的方向。
FACTORS = [
    ('gf_cnt_per_min', -1, '每活跃分钟撤单数'),
    ('gf_open_share_ma20', -1, '开盘撤单占比 ma20'),
    ('gf_close_minus_open_ma5', 1, '尾盘减开盘 ma5'),
    ('gf_pm_vol_share_ma20', 1, '下午撤单量占比 ma20'),
    ('gf_spec_in_normal', 1, '正常撤单中算法占比'),
    ('gf_switch_diff_vol_ma20', -1, '切换率差 ma20'),
    ('gf_runlen_diff_vol_ma20', 1, '平均段长差 ma20'),
    ('gf_part_min_entropy_ma5', 1, '部撤分钟熵 ma5'),
    ('kf_auc_sell_ma5', -1, '三小将 ma5'),
    ('kf_tox', 1, 'TOX'),
    ('xb_babr', 1, '西部 BABR'),
    ('base_cancel_ratio', 1, '撤单量/成交量'),
]
COMBOS = {
    'combo_A': ['kf_auc_sell_ma5', 'base_cancel_ratio', 'gf_spec_in_normal', 'gf_open_share_ma20', 'kf_tox'],
    'combo_B': ['kf_auc_sell_ma5', 'base_cancel_ratio', 'gf_spec_in_normal', 'gf_open_share_ma20', 'kf_tox',
                'gf_cnt_per_min', 'gf_close_minus_open_ma5', 'gf_pm_vol_share_ma20'],
    'combo_C': ['kf_auc_sell_ma5', 'base_cancel_ratio', 'gf_spec_in_normal', 'gf_open_share_ma20', 'kf_tox',
                'gf_cnt_per_min', 'gf_close_minus_open_ma5'],
}
COMBO_NAME = {'combo_A': '合成 A（5 个）', 'combo_B': '合成 B（8 个）', 'combo_C': '合成 C（7 个）'}


def log(*a):
    print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)


def ym_range(d0, d1):
    y, m = divmod(d0 // 100, 100)
    out = []
    while y * 100 + m <= d1 // 100:
        out.append(y * 100 + m)
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return out


def add_months(d, k):
    y, m = divmod(d // 100, 100)
    m += k
    y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
    return y * 10000 + m * 100 + 1


def read_monthly(dirname, cols, d0, d1, must=True):
    parts = []
    for ym in ym_range(d0, d1):
        f = WIND / dirname / f'{ym}.csv'
        if not f.exists():
            continue
        try:
            parts.append(pl.read_csv(f, columns=cols, infer_schema_length=0))
        except Exception as e:
            log(f'  读 {dirname}/{ym}.csv 失败：{type(e).__name__}: {str(e)[:120]}')
    if not parts:
        if must:
            raise SystemExit(f'{dirname} 在 {d0}-{d1} 没读到任何文件')
        return None
    return pl.concat(parts).with_columns(c('date').cast(pl.Int64))


def num(x):
    return c(x).str.strip_chars().cast(pl.Float64, strict=False)


# ---------------- 1. 因子 ----------------
fp = WORK / 'factors.parquet'
cols = ['date', 'instrument', 'n'] + [k for k, _, _ in FACTORS]
have = pl.read_parquet_schema(fp)
miss = [k for k in cols if k not in have]
if miss:
    sys.exit(f'factors.parquet 缺少列 {miss}，请先用 v2 的 cancel_factor.py 生成')
fac = pl.read_parquet(fp, columns=cols).with_columns(c('date').cast(pl.Int64))
dates = sorted(fac['date'].unique().to_list())
D0, D1 = dates[0], dates[-1]
log(f'因子：{len(dates)} 天（{D0}-{D1}），{fac.height:,} 行；调仓周期 {REB} 个交易日')

# ---------------- 2. 价格（开盘 30 分钟 VWAP，已复权） ----------------
parts = []
for ym in ym_range(D0, add_months(D1, 2)):
    f = VWAP_DIR / f'{ym}.csv'
    if f.exists():
        parts.append(pl.read_csv(f, columns=['date', 'instrument', 'vwap30min'],
                                 schema_overrides={'date': pl.Int64, 'instrument': pl.Utf8, 'vwap30min': pl.Float64}))
vw = pl.concat(parts).filter(c('vwap30min') > 0).unique(['date', 'instrument'], keep='last')
cal = sorted(vw['date'].unique().to_list())
cal = [d for d in cal if d >= D0]
pos = {d: i for i, d in enumerate(cal)}
insts = sorted(vw['instrument'].unique().to_list())
iid = {s: j for j, s in enumerate(insts)}
P = np.full((len(cal), len(insts)), np.nan)
v2 = vw.filter(c('date') >= D0)
P[[pos[d] for d in v2['date'].to_list()], [iid[s] for s in v2['instrument'].to_list()]] = v2['vwap30min'].to_numpy()
log(f'价格矩阵：{len(cal)} 天 × {len(insts)} 只（{cal[0]}-{cal[-1]}）')

# ---------------- 3. 可选股票池（与第 3 步相同的筛选） ----------------
der = read_monthly('ASHAREEODDERIVATIVEINDICATOR', ['date', 'instrument', 'S_VAL_MV', 'UP_DOWN_LIMIT_STATUS'], D0, add_months(D1, 1))
der = der.select('date', 'instrument', num('S_VAL_MV').alias('mv'), num('UP_DOWN_LIMIT_STATUS').alias('lim')
                 ).unique(['date', 'instrument'], keep='last')
eod = read_monthly('ASHAREEODPRICES', ['date', 'instrument', 'S_DQ_OPEN', 'S_DQ_HIGH', 'S_DQ_LOW', 'S_DQ_LIMIT',
                                       'S_DQ_TRADESTATUS'], D0, add_months(D1, 1))
eod = eod.select('date', 'instrument',
                 ((num('S_DQ_OPEN') >= num('S_DQ_LIMIT') - 1e-6) & (num('S_DQ_HIGH') == num('S_DQ_LOW'))).alias('yizi1'),
                 c('S_DQ_TRADESTATUS').str.contains('停牌').fill_null(False).alias('halt1')
                 ).unique(['date', 'instrument'], keep='last')
st = pl.read_csv(WIND / 'ASHAREST' / 'st.csv', infer_schema_length=0)
st = st.rename({k: k.strip() for k in st.columns}).select(
    c('S_INFO_WINDCODE').str.strip_chars().alias('instrument'),
    c('ENTRY_DT').str.strip_chars().cast(pl.Int64, strict=False).alias('st_in'),
    c('REMOVE_DT').str.strip_chars().cast(pl.Int64, strict=False).fill_null(99999999).alias('st_out')
).filter(c('st_in').is_not_null())
desc = pl.read_csv(WIND / 'ASHAREDESCRIPTION.csv', infer_schema_length=0)
code_col = next(k for k in desc.columns if 'WINDCODE' in k.upper())
list_col = next(k for k in desc.columns if 'LISTDATE' in k.upper())
desc = desc.select(c(code_col).str.strip_chars().alias('instrument'),
                   c(list_col).str.strip_chars().str.slice(0, 8).cast(pl.Int64, strict=False).alias('list_dt')
                   ).filter(c('list_dt').is_not_null()).unique('instrument', keep='last')
ind = read_monthly('ASHAREINDUSTRIESCLASSCITICS', ['date', 'instrument', 'CODELV1'], D0, D1)
ind = ind.select('date', 'instrument', c('CODELV1').str.strip_chars().str.slice(0, 3).alias('ind')
                 ).unique(['date', 'instrument'], keep='last')

# 调仓日：因子日期里每隔 REB 个交易日取一天，且 t+1 在价格日历里
alld = [d for d in dates if d in pos and pos[d] + 1 < len(cal)]
rebs = alld[::REB]
nxt = pl.DataFrame({'date': alld, 'date1': [cal[pos[d] + 1] for d in alld]})
df = (fac.join(nxt, on='date', how='inner')
      .join(der, on=['date', 'instrument'], how='left')
      .join(eod.rename({'date': 'date1'}), on=['date1', 'instrument'], how='left')
      .join(desc, on='instrument', how='left')
      .join(ind, on=['date', 'instrument'], how='left'))
st_hit = (df.select('date', 'instrument').join(st, on='instrument', how='inner')
          .filter((c('date') >= c('st_in')) & (c('date') < c('st_out'))).select('date', 'instrument').unique()
          .with_columns(pl.lit(True).alias('is_st')))
df = df.join(st_hit, on=['date', 'instrument'], how='left').with_columns(c('is_st').fill_null(False))
age_ok = (c('date').cast(pl.Utf8).str.to_date('%Y%m%d') - c('list_dt').cast(pl.Utf8).str.to_date('%Y%m%d', strict=False)
          ).dt.total_days() >= 365
df = df.filter((c('n') >= MIN_N) & ~c('is_st') & age_ok.fill_null(False) & (c('lim').fill_null(0) == 0)
               & ~c('yizi1').fill_null(False) & ~c('halt1').fill_null(False)
               & c('mv').is_not_null() & (c('mv') > 0) & c('ind').is_not_null())
df = df.filter(c('instrument').is_in(insts)).sort('date', 'instrument')
log(f'调仓 {len(rebs)} 次（{rebs[0]} 起），每天可选平均 {df.height / max(len(alld), 1):.0f} 只')

# ---------------- 4. 中性化（与第 3 步相同） ----------------
dnum = df['date'].to_numpy()
starts = np.r_[0, np.flatnonzero(dnum[1:] != dnum[:-1]) + 1, len(dnum)]
lmv = np.log(df['mv'].to_numpy())
dum = df.select(c('ind')).to_dummies().to_numpy().astype(np.float64)


def zs(a):
    med = np.nanmedian(a)
    mad = np.nanmedian(np.abs(a - med)) * 1.4826
    if mad > 0:
        a = np.clip(a, med - 5 * mad, med + 5 * mad)
    s = np.nanstd(a)
    return (a - np.nanmean(a)) / s if s > 0 else a * np.nan


for k, _, _ in FACTORS:
    y = df[k].to_numpy().astype(np.float64)
    out = np.full_like(y, np.nan)
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        ok = np.isfinite(y[a:b])
        if ok.sum() < 100:
            continue
        X = np.column_stack([zs(lmv[a:b][ok]), dum[a:b][ok]])
        X = np.column_stack([np.ones(ok.sum()), X[:, X.std(0) > 0]])
        z = zs(y[a:b][ok])
        beta, *_ = np.linalg.lstsq(X, z, rcond=None)
        out[a:b][ok] = z - X @ beta
    df = df.with_columns(pl.Series(k + '__n', out).fill_nan(None))
SGN = {k: s for k, s, _ in FACTORS}
for name, comp in COMBOS.items():
    m = np.column_stack([df[k + '__n'].to_numpy() * SGN[k] for k in comp])
    cnt = np.isfinite(m).sum(1)
    with np.errstate(all='ignore'):
        v = np.where(cnt >= (len(comp) + 1) // 2, np.nanmean(m, 1), np.nan)
    df = df.with_columns(pl.Series(name + '__n', v).fill_nan(None))
log('中性化、合成完成')

# ---------------- 4b. 合成成分的相关性、20 日 RankIC（每天，中性化后） ----------------
ent = np.array([pos[d] + 1 for d in df['date'].to_list()])
col = np.array([iid[x] for x in df['instrument'].to_list()])
ex = ent + 20
okx = ex < len(cal)
r20 = np.full(len(ent), np.nan)
r20[okx] = P[ex[okx], col[okx]] / P[ent[okx], col[okx]] - 1
df = df.with_columns(pl.Series('r20', r20).fill_nan(None))
allk = list(COMBOS['combo_B']) + list(COMBOS)
icrows = []
for k in allk:
    s = SGN.get(k, 1)
    g = (df.select('date', (c(k + '__n') * s).alias('x'), 'r20').drop_nulls()
         .group_by('date').agg(pl.corr('x', 'r20', method='spearman').alias('ic'), pl.len().alias('cnt'))
         .filter(c('cnt') >= 100).sort('date'))
    a = g['ic'].drop_nulls().to_numpy()
    if a.size > 1:
        half = a.size // 2
        icrows.append({'因子': COMBO_NAME.get(k, dict((kk, nn) for kk, _, nn in FACTORS).get(k, k)), '列名': k,
                       '按方向IC%': a.mean() * 100, 'ICIR': a.mean() / a.std(ddof=1), '胜率': (a > 0).mean(),
                       '前半IC%': a[:half].mean() * 100, '后半IC%': a[half:].mean() * 100, 'days': a.size})
comp = COMBOS['combo_B']
cm = np.full((len(comp), len(comp)), np.nan)
sub = df.select('date', *[(c(k + '__n') * SGN[k]).alias(k) for k in comp])
for i, a in enumerate(comp):
    for j, b in enumerate(comp):
        if j < i:
            cm[i, j] = cm[j, i]
            continue
        if j == i:
            cm[i, j] = 1.0
            continue
        g = sub.select('date', a, b).drop_nulls().group_by('date').agg(pl.corr(a, b, method='spearman').alias('r'))
        cm[i, j] = g['r'].mean()

# ---------------- 5. 回测 ----------------
# 回测起点：第一个"每个因子都有至少一半股票有值"的调仓日
ALLF = FACTORS + [(k, 1, COMBO_NAME[k]) for k in COMBOS]
cov = (df.filter(c('date').is_in(rebs)).group_by('date')
       .agg(pl.len().alias('cnt'), *[c(k + '__n').is_not_null().sum().alias(k) for k, _, _ in ALLF]).sort('date'))
okd = cov.filter(pl.all_horizontal([c(k) >= c('cnt') * 0.5 for k, _, _ in ALLF]))['date'].to_list()
if not okd:
    raise SystemExit('没有一个调仓日所有因子都有值，检查数据')
skipped = [d for d in rebs if d < okd[0]]
rebs = [d for d in rebs if d >= okd[0]]
log(f'回测起点 {rebs[0]}（跳过前 {len(skipped)} 次调仓 {skipped}，因为那时 ma 类因子还没值）；共 {len(rebs)} 次调仓')
Pf = P.copy()
for i in range(1, len(cal)):                        # 停牌：沿用前一天价格（净值不动）
    m = np.isnan(Pf[i])
    Pf[i, m] = Pf[i - 1, m]
entry = [pos[d] + 1 for d in rebs]                  # 买入日（t+1）在日历中的位置
end = len(cal) - 1
seg = list(zip(entry, entry[1:] + [end]))           # 每段持有 [买入日, 下次买入日]
days = cal[entry[0]:end + 1]


def run(groups):
    """groups[k] = 第 k 次调仓买入的股票列号数组。返回 (每日收益, 每次调仓单边换手)。"""
    rets, turns = [], []
    w_old = np.zeros(len(insts))
    for (a, b), sel in zip(seg, groups):
        w_new = np.zeros(len(insts))
        if len(sel):
            w_new[sel] = 1.0 / len(sel)
        to = 0.5 * np.abs(w_new - w_old).sum()
        turns.append(to)
        if len(sel) == 0:
            rets += [0.0] * (b - a)
            w_old = w_new
            continue
        base = Pf[a, sel]
        ok = np.isfinite(base)
        sel, base = sel[ok], base[ok]
        rel = Pf[a:b + 1, sel] / base               # 相对买入日的价格
        rel = np.where(np.isfinite(rel), rel, np.nan)
        rel = np.where(np.isnan(rel), np.nanmean(rel, axis=1, keepdims=True), rel)
        nav = rel.mean(1)                           # 等权买入后漂移
        r = nav[1:] / nav[:-1] - 1
        r[0] -= 2 * to * COST                       # 成本在第一天扣
        rets += list(r)
        w_old = np.zeros(len(insts))
        w_old[sel] = rel[-1] / rel[-1].sum()
    return np.array(rets), np.array(turns)


def stats(r, bench=None):
    if len(r) == 0:
        return {}
    nav = np.cumprod(1 + r)
    ann = nav[-1] ** (YEAR / len(r)) - 1
    vol = r.std(ddof=1) * np.sqrt(YEAR)
    dd = (nav / np.maximum.accumulate(nav) - 1).min()
    out = {'年化%': ann * 100, '波动%': vol * 100, '夏普': (ann - RF) / vol if vol > 0 else np.nan, '最大回撤%': dd * 100}
    if bench is not None:
        ex = r - bench
        enav = np.cumprod(1 + ex)
        out['超额年化%'] = (enav[-1] ** (YEAR / len(ex)) - 1) * 100
        te = ex.std(ddof=1) * np.sqrt(YEAR)
        out['信息比'] = ex.mean() * YEAR / te if te > 0 else np.nan
        out['超额回撤%'] = (enav / np.maximum.accumulate(enav) - 1).min() * 100
    return out


# 等权基准：所有可选股票
g_all = []
for d in rebs:
    s = df.filter(c('date') == d)['instrument'].to_list()
    g_all.append(np.array([iid[x] for x in s], dtype=int))
r_ew, t_ew = run(g_all)

# 中证全指
r_csi = None
idx = read_monthly('AINDEXEODPRICES', ['date', 'instrument', 'S_DQ_CLOSE'], D0, add_months(D1, 2), must=False)
if idx is not None:
    idx = idx.filter(c('instrument').str.strip_chars() == '000985.CSI').select('date', num('S_DQ_CLOSE').alias('cl')).unique('date').sort('date')
    m = dict(zip(idx['date'].to_list(), idx['cl'].to_list()))
    cl = np.array([m.get(d, np.nan) for d in days])
    if np.isfinite(cl).sum() > len(days) * 0.9:
        cl = pl.Series(cl).fill_nan(None).forward_fill().to_numpy()
        r_csi = cl[1:] / cl[:-1] - 1
log('中证全指：' + ('已读到' if r_csi is not None else '没找到 000985.CSI，只用等权基准'))

rows, yrows, navs = [], [], {'date': days[1:], 'EW': np.cumprod(1 + r_ew)}
if r_csi is not None:
    navs['CSI'] = np.cumprod(1 + r_csi)
years = np.array([d // 10000 for d in days[1:]])
for k, sgn, name in ALLF:
    q1, q10 = [], []
    for d in rebs:
        s = df.filter((c('date') == d) & c(k + '__n').is_not_null()).select('instrument', (c(k + '__n') * sgn).alias('x'))
        nq = max(int(round(s.height * 0.1)), 1) if s.height >= 100 else 0
        s = s.sort('x', descending=True)
        q1.append(np.array([iid[x] for x in s['instrument'][:nq].to_list()], dtype=int))
        q10.append(np.array([iid[x] for x in s['instrument'][s.height - nq:].to_list()], dtype=int) if nq else np.array([], int))
    r1, t1 = run(q1)
    r10, _ = run(q10)
    navs[k + '_Q1'] = np.cumprod(1 + r1)
    navs[k + '_Q10'] = np.cumprod(1 + r10)
    navs[k + '_LS'] = np.cumprod(1 + r1 - r10)
    a = stats(r1, r_ew)
    row = {'因子': name, '列名': k, '方向': '+' if sgn > 0 else '-', **{kk: a[kk] for kk in
           ['年化%', '最大回撤%', '夏普', '超额年化%', '信息比', '超额回撤%']}}
    if r_csi is not None:
        row['对中证全指超额%'] = stats(r1, r_csi)['超额年化%']
    row['年化换手(单边)'] = t1[1:].sum() / (len(r1) / YEAR) if len(t1) > 1 else np.nan
    ls = stats(r1 - r10)
    row['多空年化%'], row['多空夏普'] = ls['年化%'], (ls['年化%'] / ls['波动%'] if ls['波动%'] > 0 else np.nan)
    rows.append(row)
    for y in sorted(set(years)):
        mk = years == y
        yy = stats(r1[mk], r_ew[mk])
        yrows.append({'因子': name, '年份': int(y), 'Q1收益%': (np.prod(1 + r1[mk]) - 1) * 100,
                      '等权收益%': (np.prod(1 + r_ew[mk]) - 1) * 100,
                      '超额%': (np.prod(1 + r1[mk] - r_ew[mk]) - 1) * 100, '最大回撤%': yy['最大回撤%']})

pl.DataFrame({k: np.asarray(v) for k, v in navs.items()}).write_csv(WORK / 'bt_nav.csv')
pl.Config.set_tbl_rows(100)
pl.Config.set_tbl_cols(30)
pl.Config.set_tbl_width_chars(250)
pl.Config.set_float_precision(2)
pl.Config.set_tbl_hide_dataframe_shape(True)
pl.Config.set_tbl_hide_column_data_types(True)

b = stats(r_ew)
print(f'\n区间 {days[0]}-{days[-1]}，{len(days) - 1} 个交易日；每 {REB} 个交易日调仓，单边成本 {COST:.2%}')
print(f'等权基准：年化 {b["年化%"]:.2f}%，最大回撤 {b["最大回撤%"]:.2f}%，夏普 {b["夏普"]:.2f}', end='')
if r_csi is not None:
    cs = stats(r_csi)
    print(f'；中证全指：年化 {cs["年化%"]:.2f}%，最大回撤 {cs["最大回撤%"]:.2f}%', end='')
print()
print('\n================ 〇、合成成分之间的相关性（按方向、中性化后，每天截面 Spearman 的平均） ================')
print(pl.DataFrame({'因子': comp, **{f'f{i + 1}': cm[:, i] for i in range(len(comp))}}))
print('  f1..f8 依次为：' + '，'.join(f'f{i + 1}={k}' for i, k in enumerate(comp)))
print('\n================ 〇b、20 日 RankIC（按方向、中性化后；正数 = 方向正确） ================')
print(pl.DataFrame(icrows))
print('\n================ 一、Q1 多头组合（扣成本），超额相对同股票池等权；按超额年化排序 ================')
print(pl.DataFrame(rows).sort('超额年化%', descending=True, nulls_last=True))
print('\n================ 二、分年度 ================')
print(pl.DataFrame(yrows))
# ---------------- 6. 净值曲线 ----------------
nv = pl.DataFrame({k: np.asarray(v) for k, v in navs.items()})
show_cols = ['EW'] + (['CSI'] if 'CSI' in nv.columns else []) + ['combo_A_Q1', 'combo_B_Q1', 'combo_C_Q1', 'kf_auc_sell_ma5_Q1',
             'base_cancel_ratio_Q1', 'combo_A_LS', 'combo_B_LS', 'combo_C_LS']
step = max(len(nv) // 40, 1)
pick = sorted(set(list(range(0, len(nv), step)) + [len(nv) - 1]))
print('\n================ 三、净值（每隔约 5 天一行；Q1 = 多头，LS = 多空），整段贴给我可画图 ================')
print('NAV_BEGIN')
print(','.join(['date'] + show_cols))
for i in pick:
    print(','.join([str(nv['date'][i])] + [f'{nv[k][i]:.4f}' for k in show_cols]))
print('NAV_END')
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = [str(d) for d in nv['date'].to_list()]
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for k in show_cols[:-3]:
        ax[0].plot(x, nv[k].to_numpy(), label=k, lw=1.4 if k.startswith('combo') else 1.0)
    ax[0].set_title('Q1 NAV vs benchmarks')
    ax[0].legend(fontsize=8)
    for k in show_cols[-3:]:
        ax[1].plot(x, nv[k].to_numpy(), label=k)
    ax[1].set_title('Long-short (Q1-Q10) NAV')
    ax[1].legend(fontsize=8)
    ax[1].set_xticks(x[::max(len(x) // 10, 1)])
    plt.setp(ax[1].get_xticklabels(), rotation=45)
    fig.tight_layout()
    fig.savefig(WORK / 'bt_nav.png', dpi=120)
    print(f'图已存 {WORK / "bt_nav.png"}')
except ImportError:
    print('服务器没装 matplotlib，没出图；把上面 NAV_BEGIN 到 NAV_END 贴给我画')
print(f'\n每日净值已存 {WORK / "bt_nav.csv"}；用时 {(time.time() - t0) / 60:.1f} 分钟')
