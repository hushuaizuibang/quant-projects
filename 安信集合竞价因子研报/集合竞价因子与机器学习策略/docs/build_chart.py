"""Rebuild the historical plot directly from the archived monthly table."""
from pathlib import Path
import csv
import numpy as np

root = Path(__file__).parent
lines = (root / "archive.md").read_text(encoding="utf-8").split("### 逐月净收益")[1].split("## 7.")[0]
rows = [[s.strip() for s in line.split("|")[1:-1]] for line in lines.splitlines() if line.startswith("| 2026")]
assert len(rows) == 11
with (root/"historical_monthly.csv").open("w", newline="", encoding="utf-8") as out:
    writer = csv.writer(out)
    writer.writerow("month open_pct vwap10_pct cap10_pct vwap30_pct cap30_pct".split())
    writer.writerows(rows)
parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 408" font-family="Arial,sans-serif" fill="#183044">',
         '<rect width="960" height="408" fill="#f6f8fb" rx="14"/>',
         '<text x="42" y="39" font-size="21" font-weight="bold">Ranker Top 3  /  2026</text>',
         '<text x="42" y="65" font-size="15">Cumulative simple return (%)  ·  Jan 05 – Nov 23</text>']
for i in range(0,101,20):
    y = 350 - 2.5*i
    parts += [f'<path d="M70 {y} H890" stroke="#d6dfe7"/>',
              f'<text x="52" y="{y+5}" text-anchor="end">{i}</text>']
for i in range(12):
    parts.append(f'<text x="{70+i*69}" y="380" text-anchor="middle">{i or "Start"}</text>')
for j,(col,name,color) in enumerate([(1,"Open","#64748b"),(2,"10s VWAP","#1264bb"),(3,"10s cap","#bf5320"),(5,"30s cap","#00806a")]):
    x = 438 + j*122
    parts += [f'<rect x="{x}" y="34" width="14" height="14" fill="{color}"/>',
              f'<text x="{x+20}" y="47" font-size="15">{name}</text>']
    values = np.cumsum([0]+[float(row[col]) for row in rows])
    points = " ".join(f"{70+i*69},{350-2.5*v:.2f}" for i,v in enumerate(values))
    parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="3.5" points="{points}"/>')
    parts.append(f'<text fill="{color}" x="842" y="{355-2.5*values[-1]:.2f}" font-weight="bold">{values[-1]:.1f}%</text>')
(root/"images"/"returns.svg").write_text("\n".join(parts+["</svg>"]), encoding="utf-8")
