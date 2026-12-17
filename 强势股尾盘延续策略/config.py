"""项目的全部参数集中在这里。所有模块读取同一份配置，避免各自维护隐含参数。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(slots=True)
class DataConfig:
    # "synthetic"：用固定随机种子生成分钟线，离线验证全流程
    # "local"：读取 min1_dir 下每天一个 parquet 的真实分钟线（格式见 data/README.md）
    source: str = "synthetic"
    min1_dir: Path = ROOT / "data" / "cache" / "min1"
    cache_dir: Path = ROOT / "data" / "cache"
    start_date: int = 20230103
    end_date: int = 20241231
    synthetic_symbols: int = 400
    synthetic_days: int = 360
    seed: int = 42
    boards: tuple[str, ...] = ("主板",)
    limit_pct: dict = field(default_factory=lambda: {"主板": 0.10, "创业板": 0.20})
    st_limit_pct: float = 0.05            # 规则变更前 ST 按 5% 涨跌幅
    n_jobs: int = 4


@dataclass(slots=True)
class TriggerConfig:
    """日内强势股的“触发”定义：第一次同时满足下列条件的那一分钟。"""
    t_start: int = 935                    # 避开开盘头 5 分钟
    t_end: int = 1450                     # 收盘前留出买入时间
    ret_th: float = 0.03                  # 相对昨收涨幅 > 3%
    vol_ratio_th: float = 2.0             # 截至此刻累计成交量 / 过去 5 天同一时刻平均 > 2
    min_amount: float = 2e7               # 截至此刻累计成交额 > 2000 万元
    hist_days: int = 5


@dataclass(slots=True)
class RuleConfig:
    """规则 B：T 时刻仍贴近触发后高点、已经撑了足够久、不在涨停。"""
    decision_time: int = 1430
    max_pullback: float = 0.01            # 从触发后最高点回落从未超过 1%
    min_held_minutes: int = 60            # 触发后至少撑了 60 个交易分钟（午休不计）
    exclude_touched_limit: bool = False   # B2 = True：当天摸过涨停的不买
    top_k: int = 5
    order_by: str = "trig"                # 触发越早越优先
    entry: str = "vwap_1m"                # 买入价模型，见 backtest/fills.py
    sell: str = "next_open"               # next_open / next_close


@dataclass(slots=True)
class ModelConfig:
    """可选的模型分支：在决策时刻用 LightGBM 做两步预测（封板 → 溢价/涨幅）。"""
    train_months: int = 12
    min_train: int = 500
    oof_folds: int = 3
    params: dict = field(default_factory=lambda: dict(
        n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1))
    gate_params: dict = field(default_factory=lambda: dict(
        n_estimators=100, learning_rate=0.05, num_leaves=7, min_child_samples=20, verbose=-1))
    seed: int = 42


@dataclass(slots=True)
class BacktestConfig:
    cost: float = 0.0015                  # 往返成本：佣金 + 卖出印花税 + 滑点
    trading_days: int = 244
    capacity_share: float = 0.10          # 估算容量时，每只最多吃掉 14:31-14:35 成交额的 10%


@dataclass(slots=True)
class RobustnessConfig:
    pullbacks: tuple[float, ...] = (0.005, 0.01, 0.015, 0.02, 0.03)
    held_minutes: tuple[int, ...] = (0, 30, 60, 90, 120)
    top_ks: tuple[int, ...] = (3, 5, 10)
    decision_times: tuple[int, ...] = (1400, 1430, 1450)
    entries: tuple[str, ...] = ("vwap_1m", "vwap_5m", "high_5m", "limit_queue")
    liquidity_bins_wan: tuple[float, ...] = (0, 20, 50, 100, 300, 1000, 1e12)


@dataclass(slots=True)
class ProjectConfig:
    data: DataConfig = field(default_factory=DataConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    rule: RuleConfig = field(default_factory=RuleConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    robustness: RobustnessConfig = field(default_factory=RobustnessConfig)
    output_dir: Path = ROOT / "outputs"
