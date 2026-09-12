"""问题一：绘制逐电池平均充电时间及 SEM 误差棒。"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "csv" / "cycle_train_chargetime_sem_by_battery.csv"
PNG_PATH = ROOT / "chargetime_mean_sem_by_battery.png"
PDF_PATH = ROOT / "chargetime_mean_sem_by_battery.pdf"


def main() -> None:
    data = pd.read_csv(DATA_PATH).sort_values("battery_id")

    fig, ax = plt.subplots(figsize=(15, 6.5))
    ax.bar(
        data["battery_id"],
        data["mean"],
        yerr=data["sem"],
        width=0.78,
        color="#4C78A8",
        edgecolor="#2F4B66",
        linewidth=0.5,
        error_kw={
            "ecolor": "#D62728",
            "elinewidth": 1.1,
            "capsize": 2.5,
            "capthick": 1.1,
        },
    )

    ax.set_xlabel("Battery ID")
    ax.set_ylabel("Mean charging time")
    ax.set_title("Mean Charging Time by Battery (error bars: SEM)")
    ax.set_xticks(data["battery_id"])
    ax.tick_params(axis="x", labelrotation=90, labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.margins(x=0.01)

    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=300, bbox_inches="tight")
    fig.savefig(PDF_PATH, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
