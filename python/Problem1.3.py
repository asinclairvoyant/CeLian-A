"""问题一：拟合 40 块验证电池第 151—200 循环的 SOH 斜率。"""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "csv" / "cycle_train.csv"
SUMMARY = ROOT / "csv" / "battery_summary.csv"
OUTPUT = ROOT / "csv" / "validation_40_batteries_slope_151_200.csv"


data = pd.read_csv(SOURCE)
summary = pd.read_csv(SUMMARY)
window = data.loc[data["cycle"].between(151, 200)].copy()

coverage = window.groupby("battery_id").agg(
    point_count=("cycle", "size"),
    unique_cycle_count=("cycle", "nunique"),
    first_cycle=("cycle", "min"),
    last_cycle=("cycle", "max"),
)
complete_ids = coverage.index[
    coverage["point_count"].eq(50)
    & coverage["unique_cycle_count"].eq(50)
    & coverage["first_cycle"].eq(151)
    & coverage["last_cycle"].eq(200)
]
if len(complete_ids) != 40:
    raise ValueError(f"Expected 40 complete batteries, found {len(complete_ids)}")

rows = []
for battery_id in complete_ids:
    group = window.loc[window["battery_id"].eq(battery_id)].sort_values("cycle")
    x = group["cycle"].to_numpy(dtype=float)
    y = group["SOH_smooth"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    residual_sum_squares = np.sum((y - fitted) ** 2)
    total_sum_squares = np.sum((y - y.mean()) ** 2)
    r_squared = 1 - residual_sum_squares / total_sum_squares
    rows.append(
        {
            "battery_id": battery_id,
            "slope_SOH_smooth_per_cycle": slope,
            "intercept": intercept,
            "r_squared": r_squared,
            "point_count": len(group),
            "first_cycle": int(x.min()),
            "last_cycle": int(x.max()),
        }
    )

result = pd.DataFrame(rows).merge(
    summary[["battery_id", "policy"]], on="battery_id", validate="one_to_one"
)
result = result[
    [
        "battery_id",
        "policy",
        "slope_SOH_smooth_per_cycle",
        "intercept",
        "r_squared",
        "point_count",
        "first_cycle",
        "last_cycle",
    ]
].sort_values("battery_id")
result.to_csv(OUTPUT, index=False, float_format="%.12f")
print(f"Created {OUTPUT} with {len(result)} batteries")
