"""问题一：计算逐电池充电时间趋势指标并绘制 49 块电池轨迹图。"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import linregress, spearmanr


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "csv" / "cycle_train.csv"
METRICS_PATH = ROOT / "csv" / "chargetime_trend_metrics_by_battery.csv"
FIGURE_PATH = ROOT / "chargetime_trends_49_batteries.png"


def main() -> None:
    data = pd.read_csv(
        SOURCE_PATH, usecols=["battery_id", "cycle", "chargetime", "policy"]
    ).dropna()
    records = []

    fig, axes = plt.subplots(7, 7, figsize=(18, 16), sharex=False, sharey=False)
    for ax, (battery_id, group) in zip(axes.flat, data.groupby("battery_id")):
        group = group.sort_values("cycle")
        n = len(group)
        window = min(30, n // 4)
        linear = linregress(group["cycle"], group["chargetime"])
        rho, rho_p = spearmanr(group["cycle"], group["chargetime"])
        first_mean = group["chargetime"].iloc[:window].mean()
        last_mean = group["chargetime"].iloc[-window:].mean()
        rolling = group["chargetime"].rolling(15, center=True, min_periods=5).median()

        records.append(
            {
                "battery_id": battery_id,
                "policy": group["policy"].iloc[0],
                "n": n,
                "mean": group["chargetime"].mean(),
                "std": group["chargetime"].std(ddof=1),
                "slope_per_cycle": linear.slope,
                "linear_r2": linear.rvalue**2,
                "linear_p": linear.pvalue,
                "spearman_rho": rho,
                "spearman_p": rho_p,
                "first_window_mean": first_mean,
                "last_window_mean": last_mean,
                "last_minus_first": last_mean - first_mean,
            }
        )

        ax.plot(
            group["cycle"], group["chargetime"],
            color="#9ECAE1", linewidth=0.7, alpha=0.75,
        )
        ax.plot(group["cycle"], rolling, color="#D62728", linewidth=1.6)
        ax.set_title(f"Battery {int(battery_id)}", fontsize=9)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.2, linestyle="--")

    fig.supxlabel("Cycle", fontsize=12)
    fig.supylabel("Charging time (panel-specific y scale)", fontsize=12)
    fig.suptitle(
        "Charging-time trajectories of 49 batteries\n"
        "blue: raw values; red: centered 15-cycle rolling median",
        fontsize=15,
    )
    fig.tight_layout(rect=(0.025, 0.025, 1, 0.955))
    fig.savefig(FIGURE_PATH, dpi=250, bbox_inches="tight")
    plt.close(fig)

    metrics = pd.DataFrame(records).sort_values("battery_id")
    metrics.to_csv(METRICS_PATH, index=False, encoding="utf-8-sig", float_format="%.10g")


if __name__ == "__main__":
    main()
