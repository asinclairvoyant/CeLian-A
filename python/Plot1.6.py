"""问题一：绘制九种策略的 dSOH 与 rho 均值及 SEM。"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "csv" / "dSOH_rho_by_policy.csv"
OUTPUT = ROOT / "dSOH_rho_by_policy.png"


def main() -> None:
    df = pd.read_csv(INPUT)
    x = np.arange(len(df))
    labels = [f"P{i}" for i in range(1, len(df) + 1)]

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
        means = df[mean_col].to_numpy()
        sems = df[sem_col].to_numpy()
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
        f"P{i}: {policy} (n={count})"
        for i, (policy, count) in enumerate(
            zip(df["policy"], df["battery_count"]), start=1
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
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
