"""问题一：统计并绘制逐策略平均充电时间及 SEM 误差棒。"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "csv" / "cycle_train.csv"
SUMMARY_PATH = ROOT / "csv" / "cycle_train_chargetime_sem_by_policy.csv"
PNG_PATH = ROOT / "chargetime_mean_sem_by_policy.png"
PDF_PATH = ROOT / "chargetime_mean_sem_by_policy.pdf"


def main() -> None:
    data = pd.read_csv(
        SOURCE_PATH, usecols=["battery_id", "policy", "chargetime"]
    ).dropna(subset=["policy", "chargetime"])

    summary = (
        data.groupby("policy", sort=True)
        .agg(
            battery_count=("battery_id", "nunique"),
            n=("chargetime", "count"),
            mean=("chargetime", "mean"),
            std=("chargetime", "std"),
            sem=("chargetime", "sem"),
        )
        .reset_index()
    )
    summary.to_csv(
        SUMMARY_PATH, index=False, encoding="utf-8-sig", float_format="%.10g"
    )

    # Horizontal bars keep the long policy labels legible.
    summary = summary.sort_values("mean", ascending=True)
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(
        summary["policy"],
        summary["mean"],
        xerr=summary["sem"],
        height=0.68,
        color="#4C78A8",
        edgecolor="#2F4B66",
        linewidth=0.6,
        error_kw={
            "ecolor": "#D62728",
            "elinewidth": 1.4,
            "capsize": 4,
            "capthick": 1.4,
        },
    )
    ax.set_xlabel("Mean charging time")
    ax.set_ylabel("Charging policy")
    ax.set_title("Mean Charging Time by Policy (error bars: SEM)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.margins(y=0.06)

    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=300, bbox_inches="tight")
    fig.savefig(PDF_PATH, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
