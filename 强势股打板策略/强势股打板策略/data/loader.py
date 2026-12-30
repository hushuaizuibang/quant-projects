"""统一的数据接口：每次给出一天的分钟矩阵（股票 × 240 根 1 分钟 bar）。

`LocalMarket` 读取自己的分钟线，`data/synthetic.py::SyntheticMarket` 生成合成数据，两者用法完全一样。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

HHMM = np.array([h * 100 + m for h in (9, 10, 11) for m in range(60) if 931 <= h * 100 + m <= 1130] +
                [h * 100 + m for h in (13, 14, 15) for m in range(60) if 1301 <= h * 100 + m <= 1500])


def round_cent(x):
    """交易所口径：四舍五入到分。"""
    return np.floor(np.asarray(x, float) * 100 + 0.5 + 1e-6) / 100


@dataclass
class DayData:
    """一天。没有交易的股票整行是 nan。价格不复权，pre 是换算到当天口径的昨收。"""
    date: int
    pre: np.ndarray
    up: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    amount: np.ndarray


class LocalMarket:
    def __init__(self, min1_dir: Path, theme_file: Path | None, start: int, end: int, board: str = "主板"):
        self.dir, self.board = Path(min1_dir), board
        self.days = sorted(int(f.stem) for f in self.dir.glob("*.parquet") if f.stem.isdigit() and start <= int(f.stem) <= end)
        if not self.days:
            raise SystemExit(f"{self.dir} 下没有分钟线文件")
        s = [pl.scan_parquet(self.dir / f"{d}.parquet").filter(pl.col("board") == board).select(pl.col("instrument").unique()) for d in self.days]
        self.codes = np.array(sorted(pl.concat(s).unique().collect()["instrument"].to_list()))
        self._ix = {c: i for i, c in enumerate(self.codes)}
        self._th = pl.read_parquet(theme_file) if theme_file and Path(theme_file).exists() else None
        self._names = sorted(self._th["theme"].unique().to_list()) if self._th is not None else []

    def themes(self, d: int) -> np.ndarray:
        """严格使用 d 之前（不含当天）最近一次的题材名单。"""
        m = np.zeros((len(self.codes), max(len(self._names), 1)), bool)
        if self._th is None:
            return m
        x = self._th.filter(pl.col("date") < d)
        if x.height:
            x = x.filter(pl.col("date") == x["date"].max())
            pos = {t: i for i, t in enumerate(self._names)}
            for c, t in zip(x["instrument"], x["theme"]):
                if c in self._ix:
                    m[self._ix[c], pos[t]] = True
        return m

    def __iter__(self):
        n, last, adj = len(self.codes), np.full(len(self.codes), np.nan), np.full(len(self.codes), np.nan)
        for d in self.days:
            x = pl.read_parquet(self.dir / f"{d}.parquet").filter(pl.col("board") == self.board)
            i = np.array([self._ix[c] for c in x["instrument"]])
            j = np.searchsorted(HHMM, x["hhmm"].to_numpy())
            a = {}
            for k in ("open", "high", "low", "close", "volume", "amount"):
                a[k] = np.full((n, 240), np.nan)
                a[k][i, j] = x[k].to_numpy()
            af = np.full(n, np.nan)
            af[i] = x["adjfactor"].to_numpy()
            c = a["close"]                                                       # 没成交的分钟沿用上一根收盘
            idx = np.maximum.accumulate(np.where(np.isfinite(c), np.arange(240), 0), 1)
            fc = np.take_along_axis(c, idx, 1)
            for k in ("open", "high", "low", "close"):
                a[k] = np.where(np.isfinite(a[k]), a[k], fc)
            for k in ("volume", "amount"):
                a[k] = np.where(np.isfinite(fc), np.nan_to_num(a[k]), np.nan)
            pre = last * adj / af
            yield DayData(d, pre, round_cent(pre * 1.1), a["open"], a["high"], a["low"], a["close"], a["volume"], a["amount"])
            ok = np.isfinite(fc[:, -1])
            last, adj = np.where(ok, fc[:, -1], last), np.where(ok, af, adj)
