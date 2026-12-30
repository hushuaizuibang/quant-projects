"""把结果写成 CSV、PNG 和一份 Markdown 汇总。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "SimHei", "Microsoft YaHei", "PingFang SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
INK, GRID, BLUE, ORANGE, GRAY = "#333333", "#e3e3e3", "#2f6db3", "#d9822b", "#9a9a9a"

SHARE = ("占比", "占几成", "封住", "买得进", "打乱后")
PCT = ("收益", "累计", "最大回撤", "第一名", "平均", "中位数", "分")


def _fmt(col: str, v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    if isinstance(v, bool):
        return "✓" if v else "✗"
    if isinstance(v, float):
        if "相关" in col or "AUC" in col:
            return f"{v:.3f}"
        if "万元" in col:
            return f"{v:+.1f}"
        if "%" in col:
            return f"{v:+.2f}%"
        if any(k in col for k in SHARE):
            return f"{v:.1%}"
        if any(k in col for k in PCT):
            return f"{v:+.1%}"
        return f"{v:.3f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def to_markdown(rows) -> str:
    rows = rows.to_dicts() if isinstance(rows, pl.DataFrame) else rows
    if not rows:
        return "（无数据）\n"
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    return "\n".join(out + ["| " + " | ".join(_fmt(c, r.get(c)) for c in cols) + " |" for r in rows]) + "\n"


def save(rows, out: Path, name: str) -> None:
    (rows if isinstance(rows, pl.DataFrame) else pl.DataFrame(rows, infer_schema_length=None)).write_csv(out / f"{name}.csv")


def _axes(title, ylabel, size=(10, 4.6)):
    f, a = plt.subplots(figsize=size)
    a.set_title(title, loc="left", color=INK, fontsize=13)
    a.set_ylabel(ylabel, color=INK)
    a.grid(axis="y", color=GRID, lw=.8)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    return f, a


def _done(f, out, name):
    f.tight_layout()
    f.savefig(out / name, dpi=130)
    plt.close(f)


def plot_nav(curves: dict, days, start: int, cash: float, out: Path) -> None:
    f, a = _axes("账户净值（合成数据，不代表真实市场）", "净值")
    d = np.asarray(days)
    k = np.nonzero(d >= start)[0]
    for (n, e), c in zip(curves.items(), (BLUE, ORANGE, GRAY)):
        a.plot(range(len(k)), e[k] / cash, color=c, lw=1.8, label=n)
    t = np.linspace(0, len(k) - 1, 7).astype(int)
    a.set_xticks(t, [str(d[k[i]]) for i in t], fontsize=9)
    a.axhline(1, color=INK, lw=.8)
    a.legend(frameon=False)
    _done(f, out, "nav.png")


def plot_shuffle(real: float, fake, out: Path) -> None:
    f, a = _axes("打乱分数后同样搜索一遍，最好成绩能有多高（合成数据）", "次数")
    a.hist(np.asarray(fake) * 100, bins=12, color=GRAY, edgecolor="white", label="分数打乱以后的最好成绩")
    a.axvline(real * 100, color=ORANGE, lw=2.4, label="真实分数的最好成绩")
    a.set_xlabel("加权收益（%）")
    a.legend(frameon=False)
    _done(f, out, "shuffle.png")


def plot_groups(rows, out: Path) -> None:
    f, a = _axes("预期收益从低到高分 10 组，实际每笔收益（合成数据）", "每笔净收益（%）")
    x = np.arange(len(rows))
    v = [r["实际每笔(%)"] for r in rows]
    a.bar(x, v, color=BLUE, width=.7)
    a.axhline(0, color=INK, lw=.8)
    a.set_xticks(x, [f"第 {i + 1} 组" for i in x])
    _done(f, out, "groups.png")


def write_summary(out: Path, head: str, parts) -> None:
    b = ["# 运行结果汇总", "", head, ""]
    for t, note, rows in parts:
        b += [f"## {t}", "", *([note, ""] if note else []), to_markdown(rows)]
    (out / "summary.md").write_text("\n".join(b), encoding="utf-8")


def write_metadata(out: Path, meta: dict) -> None:
    (out / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
