#!/usr/bin/env python3
"""净值图。数据来自回测日志里 NAV_BEGIN…NAV_END 之间的表，或者同样列名的 csv。

列名约定：date, EW（同股票池等权）, CSI（中证全指，可缺）, {因子}_Q1（多头净值）, {因子}_LS（Q1−Q10，参考用）

  python reporting.py                       # 重画 outputs/real_2026 下的两张图
  python reporting.py backtest.log out.png  # 由任意回测日志画 Q1 净值 + 累计超额
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

ROOT = Path(__file__).resolve().parent
NAMES = {
    'base_cancel_ratio': '撤单量/成交量', 'kf_auc_sell_ma5': '三小将 ma5', 'combo_A': '合成 A（5 个）',
    'combo_B': '合成 B（8 个）', 'combo_C': '合成 C（7 个）',
}
COLORS = {'base_cancel_ratio': '#2a9d8f', 'kf_auc_sell_ma5': '#e9c46a', 'combo_A': '#457b9d',
          'combo_B': '#f4a261', 'combo_C': '#d62828'}
WIDTH = {'combo_A': 1.8, 'combo_B': 1.8, 'combo_C': 2.4}


def _font():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('Noto Sans CJK SC', 'Noto Sans CJK TC', 'Source Han Sans SC', 'SimHei', 'Microsoft YaHei',
                 'PingFang SC', 'WenQuanYi Micro Hei'):
        if name in have:
            plt.rcParams['font.family'] = name
            break
    plt.rcParams['axes.unicode_minus'] = False


def read_nav(path):
    """读回测日志（取最后一段 NAV 表）或 csv，返回 DataFrame，date 为日期类型。"""
    lines = Path(path).read_text(encoding='utf-8').splitlines()
    if lines and lines[0].startswith('date,'):
        rows = lines
    else:
        b = max(i for i, s in enumerate(lines) if s.startswith('NAV_BEGIN'))
        e = next(i for i in range(b, len(lines)) if lines[i].startswith('NAV_END'))
        rows = lines[b + 1:e]
    from io import StringIO
    d = pd.read_csv(StringIO('\n'.join(rows)), dtype={'date': str})
    d['date'] = pd.to_datetime(d['date'], format='%Y%m%d')
    return d


def _style(ax):
    for a in ax:
        a.grid(alpha=.25)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)


def _benchmarks(ax, d):
    ax.plot(d['date'], d['EW'], '--', color='#777', lw=1.4, label=f"等权基准（同股票池）  {d['EW'].iloc[-1]:.3f}")
    if 'CSI' in d:
        ax.plot(d['date'], d['CSI'], ':', color='#aaa', lw=1.8, label=f"中证全指  {d['CSI'].iloc[-1]:.3f}")


def plot_q1_excess(d, out, title=None, note=None):
    """上：Q1 净值 vs 基准；下：相对等权基准的累计超额。"""
    _font()
    keys = [c[:-3] for c in d.columns if c.endswith('_Q1')]
    fig, ax = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True, gridspec_kw={'height_ratios': [3, 2]})
    _benchmarks(ax[0], d)
    for k in keys:
        n, c, w = NAMES.get(k, k), COLORS.get(k), WIDTH.get(k, 1.3)
        ax[0].plot(d['date'], d[k + '_Q1'], color=c, lw=w, label=f'{n} Q1  {d[k + "_Q1"].iloc[-1]:.3f}')
        ex = (d[k + '_Q1'] / d['EW'] - 1) * 100
        ax[1].plot(d['date'], ex, color=c, lw=w, label=f'{n}  {ex.iloc[-1]:+.1f}%')
    ax[0].axhline(1, color='k', lw=.5)
    ax[0].set_ylabel('净值')
    ax[0].set_title(title or 'Q1 多头组合净值', loc='left')
    ax[0].legend(fontsize=9, loc='lower left', frameon=False)
    ax[1].axhline(0, color='k', lw=.5)
    ax[1].set_ylabel('累计超额 %')
    ax[1].set_title('相对等权基准的累计超额（Q1 净值 / 等权净值 − 1）', loc='left')
    ax[1].legend(fontsize=9, loc='upper left', frameon=False)
    _style(ax)
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color='#666')
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_q1_ls(d, out, title=None, note=None, shade_until=None):
    """上：Q1 净值 vs 基准；下：合成因子多空净值（多空只是区分度指标，不是可实现收益）。"""
    _font()
    keys = [c[:-3] for c in d.columns if c.endswith('_Q1')]
    fig, ax = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True, gridspec_kw={'height_ratios': [3, 2]})
    _benchmarks(ax[0], d)
    for k in keys:
        ax[0].plot(d['date'], d[k + '_Q1'], color=COLORS.get(k), lw=WIDTH.get(k, 1.2),
                   label=f'{NAMES.get(k, k)} Q1  {d[k + "_Q1"].iloc[-1]:.3f}')
    for c in [c for c in d.columns if c.endswith('_LS')]:
        k = c[:-3]
        ax[1].plot(d['date'], d[c], color=COLORS.get(k), lw=2, label=f'{NAMES.get(k, k)} 多空（Q1−Q10）  {d[c].iloc[-1]:.3f}')
    ax[0].axhline(1, color='k', lw=.5)
    ax[0].set_ylabel('净值')
    ax[0].set_title(title or 'Q1 多头组合 vs 基准', loc='left')
    ax[0].legend(fontsize=9, loc='lower left', frameon=False)
    ax[1].axhline(1, color='k', lw=.5)
    ax[1].set_ylabel('净值')
    ax[1].set_title('合成因子多空净值（理论区分度，不可直接实现）', loc='left')
    ax[1].legend(fontsize=9, loc='upper left', frameon=False)
    if shade_until is not None:
        ax[0].axvspan(d['date'].iloc[0], pd.Timestamp(shade_until), color='#f4a261', alpha=.12)
        ax[0].text(d['date'].iloc[0], ax[0].get_ylim()[1], ' 首期：ma 类因子无值，三小将空仓', fontsize=8,
                   color='#b5651d', va='top')
    _style(ax)
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color='#666')
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def real_2026():
    o = ROOT / 'outputs' / 'real_2026'
    plot_q1_ls(read_nav(o / 'nav_v2.csv'), o / 'nav_v2_q1_ls.png',
               title='v2：Q1 多头组合 vs 基准（2026-01-06 起，20 日调仓，单边 0.15% 成本）', shade_until='2026-02-03',
               note='数据：自有 Level 2 逐笔，2026-01-06 至 2026-12-17；中性化：log 总市值 + 中信一级行业；样本内（合成成分按 2026 结果选取）')
    plot_q1_excess(read_nav(o / 'nav_v3.csv'), o / 'nav_v3_q1_excess.png',
                   title='v3：Q1 多头组合净值（2026-02-05 起，20 日调仓，单边 0.15% 成本）',
                   note='数据：自有 Level 2 逐笔，2026-02-05 至 2026-12-17，10 次调仓；中性化：log 总市值 + 中信一级行业；合成因子成分按 2026 结果选取（样本内）')
    print('已重画', o / 'nav_v2_q1_ls.png', o / 'nav_v3_q1_excess.png')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        real_2026()
    else:
        out = sys.argv[2] if len(sys.argv) > 2 else str(Path(sys.argv[1]).with_suffix('.png'))
        print(plot_q1_excess(read_nav(sys.argv[1]), out))
