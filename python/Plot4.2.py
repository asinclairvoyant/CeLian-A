"""问题四：绘制实证 Pareto 与膝点 Bootstrap 选择稳定性。"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "q4_results" / "empirical_policy_bootstrap_stability.csv"
MAPPING = ROOT / "q4_results" / "empirical_figure_policy_mapping.csv"
OUTPUT = ROOT / "Chinese_pic" / "empirical_pareto_bootstrap_stability.png"

ZH_FONT = "Droid Sans Fallback"
for font_path in (
    Path("/mnt/c/Windows/Fonts/simhei.ttf"),
    Path("/mnt/c/Windows/Fonts/msyh.ttc"),
):
    if font_path.exists():
        font_manager.fontManager.addfont(font_path)
        ZH_FONT = font_manager.FontProperties(fname=font_path).get_name()
        break


def main() -> None:
    stability = pd.read_csv(INPUT)
    mapping = pd.read_csv(MAPPING)[["code", "policy"]]
    candidate_order = [
        "5C_67PER_4C_NEWSTRUCTURE",
        "5_3C_54PER_4C_NEWSTRUCTURE",
        "4_8C_80PER_4_8C_NEWSTRUCTURE",
    ]
    data = mapping.merge(stability, on="policy", how="inner").set_index("policy")
    data = data.loc[candidate_order].reset_index().set_index("code")

    labels = data.index.to_list()
    pareto = data["p_pareto"].to_numpy() * 100
    knee = data["p_knee"].to_numpy() * 100
    x = np.arange(len(labels))
    width = 0.34

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", ZH_FONT],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
    })
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=200)
    bars_pareto = ax.bar(
        x - width / 2, pareto, width,
        label="进入 Pareto 前沿概率", color="#4C78A8", edgecolor="white",
    )
    bars_knee = ax.bar(
        x + width / 2, knee, width,
        label="被选为膝点概率", color="#F58518", edgecolor="white",
    )

    ax.set_xticks(x, labels)
    ax.set_ylabel("Probability (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    legend = ax.legend(loc="upper right", frameon=True)
    for item in legend.get_texts():
        item.set_fontfamily(ZH_FONT)

    for bars in (bars_pareto, bars_knee):
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.5,
                f"{value:.2f}%",
                ha="center", va="bottom", fontsize=10,
            )

    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Created {OUTPUT}")


if __name__ == "__main__":
    main()
