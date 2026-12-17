"""把结果写成 CSV、PNG 和一份 Markdown 汇总。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "SimHei", "Microsoft YaHei", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PCT_COLS = {"日均", "年化", "最大回撤", "累计", "交易天占比", "每笔(扣成本)", "胜率", "事件平均(每笔)", "按天等权(日均)",
            "回落门槛"}


def _fmt(col: str, v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    if col in PCT_COLS or col.startswith("每笔_"):
        digits = 3 if col in {"日均", "按天等权(日均)"} else 2
        return f"{v:+.{digits}%}" if col not in {"交易天占比", "胜率", "回落门槛"} else f"{v:.1%}"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def to_markdown(df: pl.DataFrame) -> str:
    if df.height == 0:
        return "（无数据）\n"
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.iter_rows(named=True):
        lines.append("| " + " | ".join(_fmt(c, row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def save_csv(df: pl.DataFrame, out: Path, name: str) -> None:
    df.write_csv(out / f"{name}.csv")


def plot_nav(curves: dict[str, pl.DataFrame], out: Path, name: str = "nav.png") -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for lab, d in curves.items():
        x = [str(v) for v in d["date"].to_list()]
        ax.plot(range(len(x)), np.cumprod(1 + d["r"].to_numpy()), label=lab, lw=1.4)
        ticks = list(range(0, len(x), max(1, len(x) // 8)))
        ax.set_xticks(ticks, [x[i] for i in ticks], rotation=30, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("净值（对数坐标）")
    ax.set_title("规则 B 与对照组净值（扣往返成本）")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / name, dpi=130)
    plt.close(fig)


def plot_monthly(monthly: pl.DataFrame, out: Path, name: str = "monthly.png") -> None:
    if monthly.height == 0:
        return
    fig, ax = plt.subplots(figsize=(11, 4))
    v = monthly["日均"].to_numpy()
    ax.bar(range(len(v)), v * 100, color=np.where(v >= 0, "#c0392b", "#27ae60"))
    ax.set_xticks(range(len(v)), monthly["区间"].to_list(), rotation=60, fontsize=7)
    ax.set_ylabel("日均收益 %")
    ax.set_title("规则 B2 分月日均收益")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(out / name, dpi=130)
    plt.close(fig)


def plot_grid(grid: pl.DataFrame, out: Path, k: int = 5, name: str = "param_grid.png") -> None:
    g = grid.filter(pl.col("每天最多") == k)
    if g.height == 0:
        return
    xs = sorted(g["回落门槛"].unique().to_list())
    hs = sorted(g["撑的分钟"].unique().to_list())
    z = np.full((len(xs), len(hs)), np.nan)
    for r in g.iter_rows(named=True):
        z[xs.index(r["回落门槛"]), hs.index(r["撑的分钟"])] = r["日均"] * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    lim = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 1
    im = ax.imshow(z, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(hs)), [str(h) for h in hs])
    ax.set_yticks(range(len(xs)), [f"{x:.1%}" for x in xs])
    ax.set_xlabel("触发后至少撑的分钟")
    ax.set_ylabel("回落门槛")
    for i in range(len(xs)):
        for j in range(len(hs)):
            if np.isfinite(z[i, j]):
                ax.text(j, i, f"{z[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, label="日均收益 %")
    ax.set_title(f"参数网格（14:30，每天最多 {k} 只）")
    fig.tight_layout()
    fig.savefig(out / name, dpi=130)
    plt.close(fig)


def plot_liquidity(liq: pl.DataFrame, out: Path, name: str = "liquidity.png") -> None:
    if liq.height == 0:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    cols = [c for c in liq.columns if c.startswith("每笔_")]
    w = 0.8 / len(cols)
    for i, c in enumerate(cols):
        ax.bar(np.arange(liq.height) + i * w, liq[c].fill_nan(0).to_numpy() * 100, w, label=c.replace("每笔_", ""))
    ax.set_xticks(np.arange(liq.height) + w * (len(cols) - 1) / 2, liq["五分钟成交额(万)"].to_list())
    ax.set_xlabel("T 之后 5 分钟成交额（万元）")
    ax.set_ylabel("每笔收益 %（扣成本）")
    ax.axhline(0, color="k", lw=.8)
    ax.legend()
    ax.set_title("流动性分组 × 买入价模型")
    fig.tight_layout()
    fig.savefig(out / name, dpi=130)
    plt.close(fig)


def write_metadata(out: Path, meta: dict) -> None:
    (out / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_summary(out: Path, sections: list[tuple[str, str, pl.DataFrame | str]]) -> None:
    lines = ["# 运行结果汇总\n", "> 本文件由 `main.py` 自动生成。数据来源见 `run_metadata.json`。\n"]
    for title, note, body in sections:
        lines.append(f"\n## {title}\n")
        if note:
            lines.append(note + "\n")
        lines.append(to_markdown(body) if isinstance(body, pl.DataFrame) else str(body) + "\n")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
