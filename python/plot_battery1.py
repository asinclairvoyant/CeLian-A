#!/usr/bin/env python3
"""从 cycle_train.csv 中绘制 battery_id=1 的三张循环曲线图（SVG）。"""

import csv
import html
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "cycle_train.csv"
BATTERY_ID = "1"


def load_rows():
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["battery_id"] == BATTERY_ID]
    rows.sort(key=lambda r: float(r["cycle"]))
    if not rows:
        raise ValueError(f"未找到 battery_id={BATTERY_ID} 的数据")
    return rows


def nice_ticks(low, high, count=6):
    """生成等间距刻度；数据范围外留出 5% 余量。"""
    span = high - low
    if span == 0:
        span = abs(high) or 1.0
    low -= span * 0.05
    high += span * 0.05
    return low, high, [low + (high - low) * i / count for i in range(count + 1)]


def fmt(value, span):
    if span < 0.3:
        return f"{value:.3f}"
    if span < 3:
        return f"{value:.2f}"
    return f"{value:.0f}"


def plot_svg(filename, title, ylabel, series):
    width, height = 1200, 720
    left, right, top, bottom = 105, 45, 72, 90
    pw, ph = width - left - right, height - top - bottom
    all_points = [p for item in series for p in item["points"]]
    xmin, xmax = min(p[0] for p in all_points), max(p[0] for p in all_points)
    ymin0, ymax0 = min(p[1] for p in all_points), max(p[1] for p in all_points)
    ymin, ymax, yticks = nice_ticks(ymin0, ymax0)
    xticks = [xmin + (xmax - xmin) * i / 5 for i in range(6)]

    def sx(x):
        return left + (x - xmin) / (xmax - xmin) * pw

    def sy(y):
        return top + (ymax - y) / (ymax - ymin) * ph

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",Arial,sans-serif;fill:#263238}</style>',
        f'<text x="{width/2}" y="38" text-anchor="middle" font-size="25" font-weight="600">{html.escape(title)}</text>',
    ]

    # 水平网格和 Y 轴刻度
    for y in yticks:
        py = sy(y)
        out.append(f'<line x1="{left}" y1="{py:.2f}" x2="{left+pw}" y2="{py:.2f}" stroke="#dfe5e8" stroke-width="1"/>')
        out.append(f'<text x="{left-13}" y="{py+5:.2f}" text-anchor="end" font-size="15">{fmt(y, ymax-ymin)}</text>')

    # X 轴刻度
    for x in xticks:
        px = sx(x)
        out.append(f'<line x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{top+ph}" stroke="#eef1f3" stroke-width="1"/>')
        out.append(f'<text x="{px:.2f}" y="{top+ph+30}" text-anchor="middle" font-size="15">{x:.0f}</text>')

    out.extend([
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" stroke="#455a64" stroke-width="1.5"/>',
        f'<line x1="{left}" y1="{top+ph}" x2="{left+pw}" y2="{top+ph}" stroke="#455a64" stroke-width="1.5"/>',
        f'<text x="{left+pw/2}" y="{height-25}" text-anchor="middle" font-size="18">循环次数 (Cycle)</text>',
        f'<text x="28" y="{top+ph/2}" text-anchor="middle" font-size="18" transform="rotate(-90 28 {top+ph/2})">{html.escape(ylabel)}</text>',
    ])

    # 数据曲线
    for item in series:
        points = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in item["points"])
        out.append(
            f'<polyline points="{points}" fill="none" stroke="{item["color"]}" '
            f'stroke-width="{item.get("width", 2.5)}" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    # 图例
    legend_x, legend_y = left + 22, top + 25
    for i, item in enumerate(series):
        ly = legend_y + i * 29
        out.append(f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x+38}" y2="{ly}" stroke="{item["color"]}" stroke-width="4"/>')
        out.append(f'<text x="{legend_x+49}" y="{ly+5}" font-size="16">{html.escape(item["label"])}</text>')

    out.append('</svg>')
    (ROOT / filename).write_text("\n".join(out), encoding="utf-8")


def main():
    rows = load_rows()
    points = lambda key: [(float(r["cycle"]), float(r[key])) for r in rows]

    # cycle=12 的 capacity 和 SOH 同时出现显著异常尖峰。
    # 仅在新图的绘图数据中排除，不修改原始 CSV。
    outlier_cycles = {12.0}
    clean_rows = [r for r in rows if float(r["cycle"]) not in outlier_cycles]
    clean_points = lambda key: [(float(r["cycle"]), float(r[key])) for r in clean_rows]
    # Smooth SOH 受 cycle=12 异常值影响，在 cycle 10–14 形成异常高平台。
    smooth_outlier_cycles = {10.0, 11.0, 12.0, 13.0, 14.0}
    clean_smooth_points = [
        (float(r["cycle"]), float(r["SOH_smooth"]))
        for r in rows
        if float(r["cycle"]) not in smooth_outlier_cycles
    ]

    plot_svg(
        "battery_1_SOH.svg", "Battery 1 - SOH 曲线", "SOH",
        [
            {"label": "原始 SOH", "points": points("SOH"), "color": "#90a4ae", "width": 2},
            {"label": "Smooth SOH", "points": points("SOH_smooth"), "color": "#e64a19", "width": 3},
        ],
    )
    plot_svg(
        "battery_1_capacity.svg", "Battery 1 - Capacity 曲线", "Capacity (Ah)",
        [{"label": "Capacity", "points": points("capacity"), "color": "#1976d2", "width": 2.5}],
    )
    plot_svg(
        "battery_1_chargetime.svg", "Battery 1 - 充电时间曲线", "充电时间 (min)",
        [{"label": "Charge time", "points": points("chargetime"), "color": "#388e3c", "width": 2.5}],
    )
    plot_svg(
        "battery_1_SOH_no_outlier.svg", "Battery 1 - SOH 曲线（已去除离群点）", "SOH",
        [
            {"label": "原始 SOH", "points": clean_points("SOH"), "color": "#90a4ae", "width": 2},
            {"label": "Smooth SOH", "points": clean_smooth_points, "color": "#e64a19", "width": 3},
        ],
    )
    plot_svg(
        "battery_1_capacity_no_outlier.svg", "Battery 1 - Capacity 曲线（已去除离群点）", "Capacity (Ah)",
        [{"label": "Capacity", "points": clean_points("capacity"), "color": "#1976d2", "width": 2.5}],
    )
    print("已生成原始图和去除 cycle=12 离群点的新图")


if __name__ == "__main__":
    main()
