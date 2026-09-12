"""问题三：绘制 40 块验证电池第 151—200 循环预测与实测对比。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "q3_results" / "feature_ablation_cv_predictions.csv"
OUTPUT = ROOT / "q3_results" / "validation_40_batteries_predicted_vs_actual.png"
MODEL = "P_rho_strategy"

data = pd.read_csv(INPUT)
data = data.loc[data["model"].eq(MODEL)].sort_values(["battery_id", "cycle"])

if data["battery_id"].nunique() != 40 or len(data) != 40 * 50:
    raise ValueError("Expected 40 batteries with 50 validation cycles each")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

fig, axes = plt.subplots(5, 8, figsize=(22, 15), sharex=True, sharey=True)
ids = sorted(data["battery_id"].unique())

for ax, battery_id in zip(axes.flat, ids):
    group = data.loc[data["battery_id"].eq(battery_id)]
    actual = group["actual_SOH"].to_numpy()
    predicted = group["predicted_SOH"].to_numpy()
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    ax.plot(
        group["cycle"], predicted,
        color="#2F6FB0", linewidth=1.7, label="Predicted curve", zorder=2,
    )
    ax.scatter(
        group["cycle"], actual,
        color="#E45756", s=12, alpha=0.70, edgecolors="none",
        label="Observed points", zorder=3,
    )
    ax.set_title(f"Battery {battery_id}  RMSE={rmse:.4f}", fontsize=9)
    ax.grid(alpha=0.20, linestyle="--")
    ax.set_xlim(149, 202)

for ax in axes[-1, :]:
    ax.set_xlabel("Cycle")
for ax in axes[:, 0]:
    ax.set_ylabel("SOH_smooth")

handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 0.967))
fig.suptitle(
    "Cycles 151–200: leave-one-battery-out prediction versus observation "
    "(P + rho + charging strategy)",
    fontsize=16, weight="bold", y=0.993,
)
fig.tight_layout(rect=[0, 0, 1, 0.945])
fig.savefig(OUTPUT, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"Created {OUTPUT}")
