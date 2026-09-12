"""问题一：验证早期 rho 与第 151—200 循环 SOH 斜率的一致性。"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
SLOPE_INPUT = ROOT / "csv" / "validation_40_batteries_slope_151_200.csv"
RHO_INPUT = ROOT / "csv" / "dSOH_49_batteries_window130_150.csv"
POLICY_INPUT = ROOT / "csv" / "dSOH_rho_by_policy_window130_150.csv"
MERGED_OUTPUT = ROOT / "csv" / "validation_40_batteries_rho_and_slope.csv"
PLOT_OUTPUT = ROOT / "validation_battery_rho_vs_slope.png"
CORRELATION_OUTPUT = ROOT / "csv" / "validation_battery_rho_slope_correlations.csv"


slopes = pd.read_csv(SLOPE_INPUT)
rho = pd.read_csv(RHO_INPUT)
policy_summary = pd.read_csv(POLICY_INPUT)
merged = slopes.merge(
    rho[["battery_id", "rho", "dSOH"]],
    on="battery_id",
    how="left",
    validate="one_to_one",
)
if len(merged) != 40 or merged[["rho", "slope_SOH_smooth_per_cycle"]].isna().any().any():
    raise ValueError("Expected 40 batteries with matched rho and slope values")

policy_order = policy_summary["policy"].tolist()
policy_labels = {policy: f"P{i}" for i, policy in enumerate(policy_order, start=1)}
merged["policy_label"] = merged["policy"].map(policy_labels)
merged.to_csv(MERGED_OUTPUT, index=False, float_format="%.12f")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, ax = plt.subplots(figsize=(10, 7))
colors = plt.get_cmap("tab10").colors

for i, policy in enumerate(policy_order):
    group = merged.loc[merged["policy"].eq(policy)]
    label = policy_labels[policy]
    ax.scatter(
        group["rho"],
        group["slope_SOH_smooth_per_cycle"],
        s=65,
        color=colors[i % len(colors)],
        edgecolor="black",
        linewidth=0.5,
        alpha=0.85,
        label=f"{label}: {policy} (n={len(group)})",
        zorder=3,
    )

# Overall ordinary least-squares fit across all 40 validation batteries.
x_fit_data = merged["rho"].to_numpy(dtype=float)
y_fit_data = merged["slope_SOH_smooth_per_cycle"].to_numpy(dtype=float)
fit_slope, fit_intercept = np.polyfit(x_fit_data, y_fit_data, 1)
y_predicted = fit_slope * x_fit_data + fit_intercept
residual_ss = np.sum((y_fit_data - y_predicted) ** 2)
total_ss = np.sum((y_fit_data - y_fit_data.mean()) ** 2)
r_squared = 1 - residual_ss / total_ss
pearson_r, pearson_p = stats.pearsonr(x_fit_data, y_fit_data)
spearman_rho, spearman_p = stats.spearmanr(x_fit_data, y_fit_data)
pd.DataFrame(
    [
        {"method": "Pearson", "coefficient": pearson_r, "p_value": pearson_p, "n": len(merged)},
        {"method": "Spearman", "coefficient": spearman_rho, "p_value": spearman_p, "n": len(merged)},
    ]
).to_csv(CORRELATION_OUTPUT, index=False, float_format="%.12g")

x_line = np.linspace(x_fit_data.min(), x_fit_data.max(), 300)
ax.plot(
    x_line,
    fit_slope * x_line + fit_intercept,
    color="black",
    linewidth=1.8,
    linestyle="--",
    label="Overall linear fit",
    zorder=2,
)

fit_text = (
    "$y = a\\rho + b$\n"
    f"$a = {fit_slope:.4f}$\n"
    f"$b = {fit_intercept:.3e}$\n"
    f"$R^2 = {r_squared:.4f}$\n"
    f"Pearson $r = {pearson_r:.4f}$, $p = {pearson_p:.2e}$\n"
    f"Spearman $\\rho_s = {spearman_rho:.4f}$, $p = {spearman_p:.2e}$\n"
    f"$n = {len(merged)}$"
)
ax.text(
    0.97,
    0.97,
    fit_text,
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=10,
    bbox={"boxstyle": "round,pad=0.5", "facecolor": "white", "edgecolor": "black", "alpha": 0.9},
    zorder=4,
)

ax.axhline(0, color="black", linewidth=0.8, alpha=0.7)
ax.set_title("Validation batteries: rho vs. slope", fontsize=14, weight="bold")
ax.set_xlabel("Battery rho (cycles 130–150 mean definition)")
ax.set_ylabel("SOH_smooth slope per cycle (cycles 151–200)")
ax.grid(alpha=0.25, linestyle="--")
ax.set_axisbelow(True)

for axis in (ax.xaxis, ax.yaxis):
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, 3))
    axis.set_major_formatter(formatter)

ax.legend(
    loc="upper left",
    bbox_to_anchor=(1.02, 1.0),
    borderaxespad=0,
    fontsize=8,
    frameon=False,
)
fig.savefig(PLOT_OUTPUT, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"Created {MERGED_OUTPUT}")
print(f"Created {CORRELATION_OUTPUT}")
print(f"Created {PLOT_OUTPUT}")
