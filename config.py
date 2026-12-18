"""路径与参数。所有脚本都通过环境变量读路径，这里集中说明，并给 main.py 用。

环境变量                默认值                     含义
L2_SRC                  /data/l2                   原始逐笔数据根目录：
                                                     l2_entrust/{日期}/entrust_{SH|SZ}_{日期}.parquet
                                                     l2_trades/{日期}/LV2_{SH|SZ}.parquet
CANCEL_WORK             ~/work/cancel              工作目录：feat/、factors.parquet、ic_summary.csv、bt_nav.csv
CANCEL_FEAT_OUT         $CANCEL_WORK/feat          第 2 步日度特征输出目录
CANCEL_OUT              $CANCEL_WORK/life          第 1 步生命周期表输出目录
XQ_DATA                 /data/xq                   日度数据根目录：
                                                     MarketData/vwap_daily/{YYYYMM}.csv（已复权 VWAP）
                                                     xqf/data/ 下 Wind 表（市值、日行情、ST、上市日、中信行业、指数行情）

研究口径（写在各脚本里，这里只列出来方便查阅）：
  标签        t 日收盘后出因子，t+1 日开盘 30 分钟 VWAP 买入，t+1+h 日同口径卖出，h = 1/5/10/20
  过滤        剔除 ST、上市不满 365 天、t 日涨跌停、t+1 一字涨停、t+1 停牌；当天撤单笔数 >= 20
  中性化      每天 MAD 去极值（±5×1.4826×MAD）→ 标准化 → 对 log 总市值 + 中信一级行业回归取残差
  回测        每 20 个交易日调仓，Q1 = 中性化后按方向排名前 10%，等权买入后漂移，单边成本 0.15%
              基准：同股票池等权、中证全指 000985.CSI；无风险利率 2%，一年 244 个交易日
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
L2_SRC = Path(os.environ.get('L2_SRC', '/data/l2'))
CANCEL_WORK = Path(os.environ.get('CANCEL_WORK', Path.home() / 'work' / 'cancel'))
XQ_DATA = Path(os.environ.get('XQ_DATA', '/data/xq'))

SCRIPTS = {
    'life': ROOT / 'data' / 'cancel_life.py',
    'feat': ROOT / 'factors' / 'cancel_feat.py',
    'factor': ROOT / 'factors' / 'cancel_factor.py',
    'bt': ROOT / 'backtest' / 'cancel_bt.py',
}


def env(**over):
    """子进程用的环境变量（默认值 + 覆盖）。"""
    e = dict(os.environ)
    e.setdefault('L2_SRC', str(L2_SRC))
    e.setdefault('CANCEL_WORK', str(CANCEL_WORK))
    e.setdefault('XQ_DATA', str(XQ_DATA))
    e.setdefault('CANCEL_FEAT_OUT', str(Path(e['CANCEL_WORK']) / 'feat'))
    e.setdefault('CANCEL_OUT', str(Path(e['CANCEL_WORK']) / 'life'))
    e.update({k: str(v) for k, v in over.items()})
    return e
