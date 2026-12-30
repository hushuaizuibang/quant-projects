"""项目的全部参数集中在这里。所有模块读取同一份配置，避免各自维护隐含参数。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass
class DataConfig:
    # "synthetic"：固定随机种子的合成市场，离线验证全流程；"local"：读取自己的分钟线（格式见 data/README.md）
    source: str = "synthetic"
    min1_dir: Path = ROOT / "data" / "min1"
    theme_file: Path = ROOT / "data" / "themes.parquet"
    cache_dir: Path = ROOT / "data" / "cache"
    start_date: int = 20230103
    end_date: int = 20261231
    synthetic_symbols: int = 400
    synthetic_days: int = 480
    synthetic_themes: int = 24
    seed: int = 42


@dataclass
class EntryConfig:
    """打板触发：盘中第一次涨到涨停价的某个比例，下一分钟买入。"""
    levels: tuple = (0.94, 0.95, 0.96)
    first_minute: int = 2                 # 开盘第 1 分钟就冲过去的不算
    last_minute: int = 230                # 14:50 以后不买
    chase_band: float = 0.01              # 买价不超过（买点 + 1%）× 涨停价，一下冲过去的不追


@dataclass
class ExitConfig:
    """次日怎么卖。每一种 = (高开 3% 以上怎么办, 从最高点回落多少卖, 低开拿到第几分钟, 低开再跌多少先卖)。"""
    high_open: tuple = ("open", "hold")
    trail: tuple = (0.02, 0.04)
    low_open: tuple = ((0, 0.0), (30, 0.02), (120, 0.04), (235, 0.04))
    gap_high: float = 0.03
    tail_minute: int = 235                # 14:55


@dataclass
class ModelConfig:
    seeds: tuple = (1, 2, 3)              # 多个随机种子取平均，减少靠运气
    min_train: int = 300
    clip: float = 25.0                    # 训练时把每笔收益（%）截到 ±25
    predict_from_day: int = 100           # 第几个交易日起开始滚动预测（前面只训练）
    trade_from_day: int = 160             # 第几个交易日起才买（中间只用来校准和定门槛）
    n_jobs: int = min(os.cpu_count() or 1, 8)


@dataclass
class RuleConfig:
    """最终定死的规则。合成数据和真实数据用同一套。"""
    level: float = 0.95
    target: str = "tail"                  # 训练目标：次日尾盘卖的净收益
    breadth: float = 0.40                 # 大盘开关：上涨股票不少于 40%
    need_prev: bool = False               # 要不要求昨天的触发股今天平均是赚的
    share: float = 0.05                   # 预期收益在过去 window 天排前 5%
    window: int = 120
    min_days: int = 40
    exit: tuple = ("hold", 0.02, 120, 0.04)


@dataclass
class AccountConfig:
    cash: float = 200_000.0
    slots: int = 5
    per_trade: float = 40_000.0


@dataclass
class SearchConfig:
    targets: tuple = ("tail", "state")
    breadths: tuple = (0.0, 0.40, 0.50)
    need_prev: tuple = (False, True)
    shares: tuple = (0.02, 0.05, 0.10)
    weights: tuple = (0.2, 0.3, 0.5)      # 三个时期的权重，越近越大
    min_trades: int = 15
    shuffles: int = 20                    # 打乱分数后同样搜索多少遍


@dataclass
class ProjectConfig:
    data: DataConfig = field(default_factory=DataConfig)
    entry: EntryConfig = field(default_factory=EntryConfig)
    exit: ExitConfig = field(default_factory=ExitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    rule: RuleConfig = field(default_factory=RuleConfig)
    account: AccountConfig = field(default_factory=AccountConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    output_dir: Path = ROOT / "outputs"
