"""问题二：绘制标准化高、低 SOC 区间倍率暴露效应。"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "q2_results"
COEFFICIENTS = OUT / "standardized_exposure_coefficients.csv"
FIGURE = OUT / "q2_standardized_soc_interval_effects.png"


table = pd.read_csv(COEFFICIENTS).set_index("term")
terms = ["E_low_z", "E_high_z"]
point = table.loc[terms, "standardized_coefficient"]
ci_low = table.loc[terms, "HC3_CI_low"]
ci_high = table.loc[terms, "HC3_CI_high"]
ratio = point["E_high_z"] / point["E_low_z"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, ax = plt.subplots(figsize=(7.4, 5.5), constrained_layout=True)
ax.errorbar(
    [0, 1],
    point,
    yerr=[point - ci_low, ci_high - point],
    fmt="o",
    markersize=7,
    capsize=5,
    linewidth=1.5,
)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks([0, 1], ["Low-SOC exposure", "High-SOC exposure"])
ax.set_ylabel("Standardized coefficient (HC3 95% CI)")
ax.set_title("Standardized SOC-interval effects")
ax.grid(axis="y", alpha=0.25)

labels = [
    rf"$\beta^*_{{\mathrm{{low}}}}={point['E_low_z']:.3f}$",
    rf"$\beta^*_{{\mathrm{{high}}}}={point['E_high_z']:.3f}$",
]
for x, y, label in zip([0, 1], point, labels):
    ax.annotate(label, (x, y), xytext=(10, 8), textcoords="offset points")

ax.text(
    0.72,
    0.06,
    rf"$\dfrac{{\beta^*_{{\mathrm{{high}}}}}}{{\beta^*_{{\mathrm{{low}}}}}}={ratio:.2f}$",
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontsize=14,
    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2},
)

fig.savefig(FIGURE, dpi=300, bbox_inches="tight")
plt.close(fig)
print(FIGURE)
