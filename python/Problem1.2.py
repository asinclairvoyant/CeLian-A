"""问题一：按第 130—150 循环窗口计算逐电池与逐策略衰减指标。"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "csv" / "cycle_train.csv"
SUMMARY = ROOT / "csv" / "battery_summary.csv"
BATTERY_OUTPUT = ROOT / "csv" / "dSOH_49_batteries_window130_150.csv"
POLICY_OUTPUT = ROOT / "csv" / "dSOH_rho_by_policy_window130_150.csv"
PLOT_OUTPUT = ROOT / "dSOH_rho_by_policy_window130_150.png"


data = pd.read_csv(SOURCE)
summary = pd.read_csv(SUMMARY)

# Bat1 cycles 10--14 are excluded from peak detection as requested.
valid_for_peak = data.loc[
    ~(data["battery_id"].eq(1) & data["cycle"].between(10, 14))
].copy()

peak_rows = valid_for_peak.loc[
    valid_for_peak.groupby("battery_id")["SOH_smooth"].idxmax(),
    ["battery_id", "cycle", "SOH_smooth"],
].rename(columns={"cycle": "n_peak", "SOH_smooth": "max_SOH_smooth"})

window = data.loc[data["cycle"].between(130, 150)]
window_stats = (
    window.groupby("battery_id", as_index=False)
    .agg(
        SOH_smooth_mean_cycle130_150=("SOH_smooth", "mean"),
        SOH_smooth_std_cycle130_150=("SOH_smooth", "std"),
        window_cycle_count=("cycle", "size"),
    )
)

battery = peak_rows.merge(window_stats, on="battery_id", validate="one_to_one")
if len(battery) != 49 or not battery["window_cycle_count"].eq(21).all():
    raise ValueError("Expected 49 batteries with exactly 21 cycles in the 130--150 window")

battery["dSOH"] = (
    battery["max_SOH_smooth"] - battery["SOH_smooth_mean_cycle130_150"]
)
battery["rho"] = battery["dSOH"] / (150 - battery["n_peak"])
if not np.isfinite(battery["rho"]).all():
    raise ValueError("rho contains a non-finite value; check n_peak")

battery = battery.sort_values("battery_id")
battery.to_csv(BATTERY_OUTPUT, index=False, float_format="%.12f")
battery.to_csv(ROOT / BATTERY_OUTPUT.name, index=False, float_format="%.12f")

merged = summary[["battery_id", "policy"]].merge(
    battery[["battery_id", "dSOH", "rho"]], on="battery_id", validate="one_to_one"
)
policy = (
    merged.groupby("policy", sort=False)
    .agg(
        battery_count=("battery_id", "size"),
        dSOH_mean=("dSOH", "mean"),
        dSOH_std=("dSOH", "std"),
        dSOH_sem=("dSOH", "sem"),
        rho_mean=("rho", "mean"),
        rho_std=("rho", "std"),
        rho_sem=("rho", "sem"),
    )
    .reset_index()
)
policy.to_csv(POLICY_OUTPUT, index=False, float_format="%.12f")
policy.to_csv(ROOT / POLICY_OUTPUT.name, index=False, float_format="%.12f")

labels = [f"P{i}" for i in range(1, len(policy) + 1)]
x = np.arange(len(policy))
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)

panels = [
    ("dSOH_mean", "dSOH_sem", "Mean dSOH by policy", "dSOH", "#4C78A8"),
    ("rho_mean", "rho_sem", "Mean rho by policy", "rho", "#F58518"),
]

for ax, (mean_col, sem_col, title, ylabel, color) in zip(axes, panels):
    means = policy[mean_col].to_numpy()
    sems = policy[sem_col].to_numpy()
    bars = ax.bar(
        x,
        means,
        yerr=sems,
        capsize=4,
        color=color,
        alpha=0.88,
        edgecolor="black",
        linewidth=0.5,
        error_kw={"elinewidth": 1.2, "capthick": 1.2},
    )
    ax.set_title(title, fontsize=13, weight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    ax.margins(x=0.04)

    upper = np.max(means + sems)
    ax.set_ylim(0, upper * 1.30)
    for bar, mean, sem in zip(bars, means, sems):
        if mean_col == "rho_mean":
            text = f"{mean:.2e}\n±{sem:.1e}"
        else:
            text = f"{mean:.4f}\n±{sem:.4f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean + sem + upper * 0.025,
            text,
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

formatter = ScalarFormatter(useMathText=True)
formatter.set_powerlimits((-3, 3))
axes[1].yaxis.set_major_formatter(formatter)

mapping = "\n".join(
    f"P{i}: {name} (n={count})"
    for i, (name, count) in enumerate(
        zip(policy["policy"], policy["battery_count"]), start=1
    )
)
fig.text(
    0.5,
    -0.02,
    "Error bars: SEM (standard error of the mean)\n" + mapping,
    ha="center",
    va="top",
    fontsize=9,
    linespacing=1.35,
)
fig.savefig(PLOT_OUTPUT, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"Created {BATTERY_OUTPUT}")
print(f"Created {POLICY_OUTPUT}")
print(f"Created {PLOT_OUTPUT}")
