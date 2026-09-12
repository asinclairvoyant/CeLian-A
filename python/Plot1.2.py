#!/usr/bin/env python3
"""问题一：绘制 49 块电池及九种策略的平滑 SOH 曲线。"""

from pathlib import Path
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "csv" / "cycle_train.csv"
OUTPUT = ROOT / "SOH_smooth"
# 完整主控默认重建 49 张单电池图；中文批量重绘时跳过，避免图集重复。
GENERATE_INDIVIDUAL_PLOTS = (
    os.environ.get("GENERATE_INDIVIDUAL_PLOTS", "1") == "1"
    and os.environ.get("LOCALIZE_MODE") != "1"
)


def outlier_mask(values: pd.Series) -> pd.Series:
    """
    以 21 点局部中位数作为趋势，再用 MAD 估计残差尺度。

    0.005 的下限用于保护正常的局部波动和衰减拐点；该方法会识别
    battery 1 中由原始异常值扩散而成的 cycle 10–14 平台。
    """
    y = values.astype(float)
    trend = y.rolling(window=21, center=True, min_periods=5).median()
    residual = (y - trend).abs()
    residual_median = float(np.median(residual))
    mad = float(np.median(np.abs(residual - residual_median)))
    threshold = max(0.005, 8.0 * 1.4826 * mad)
    return residual > threshold


def plot_individual_batteries(data: pd.DataFrame) -> None:
    """单独生成 battery 1–49 的 SOH_smooth 散点图。"""
    individual_output = OUTPUT / "49bats"
    individual_output.mkdir(parents=True, exist_ok=True)
    for battery_id, group in data.groupby("battery_id", sort=True):
        clean = group.loc[~outlier_mask(group["SOH_smooth"])]
        fig, ax = plt.subplots(figsize=(10, 7), dpi=180)
        ax.scatter(
            clean["cycle"], clean["SOH_smooth"],
            s=13, c="red", marker="o", edgecolors="none", label="SOH_smooth",
        )
        ax.set_title(f"Battery {int(battery_id)} - SOH_smooth", fontsize=16)
        ax.set_xlabel("Cycle", fontsize=13)
        ax.set_ylabel("SOH_smooth", fontsize=13)
        ax.legend(loc="best", frameon=True, fontsize=11)
        ax.tick_params(axis="both", labelsize=11)
        ax.margins(x=0.025, y=0.08)
        fig.tight_layout()
        fig.savefig(
            individual_output / f"battery_{int(battery_id)}_SOH_smooth.png",
            bbox_inches="tight",
        )
        plt.close(fig)


def main() -> None:
    data = pd.read_csv(INPUT).sort_values(["battery_id", "cycle"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    removed = []

    for battery_id, group in data.groupby("battery_id", sort=True):
        group = group.copy()
        mask = outlier_mask(group["SOH_smooth"])

        for row in group.loc[mask, ["cycle", "SOH_smooth"]].itertuples(index=False):
            removed.append(
                {
                    "battery_id": int(battery_id),
                    "cycle": int(row.cycle),
                    "SOH_smooth": float(row.SOH_smooth),
                }
            )


    if GENERATE_INDIVIDUAL_PLOTS:
        plot_individual_batteries(data)

    pd.DataFrame(
        removed, columns=["battery_id", "cycle", "SOH_smooth"]
    ).to_csv(OUTPUT / "removed_outliers.csv", index=False)

    # 49 条曲线同图，按 9 种充电策略上色。
    policies = sorted(data["policy"].unique())
    colors = plt.get_cmap("tab10").colors
    policy_colors = {policy: colors[i] for i, policy in enumerate(policies)}

    fig, ax = plt.subplots(figsize=(15, 9), dpi=200)
    for battery_id, group in data.groupby("battery_id", sort=True):
        group = group.copy()
        clean = group.loc[~outlier_mask(group["SOH_smooth"])]
        policy = str(group["policy"].iloc[0])
        ax.plot(
            clean["cycle"], clean["SOH_smooth"],
            color=policy_colors[policy], linewidth=1.25, alpha=0.72,
        )

    legend_handles = [
        Line2D([0], [0], color=policy_colors[policy], lw=2.8, label=policy)
        for policy in policies
    ]
    ax.set_title("SOH_smooth Curves of 49 Batteries by Policy", fontsize=18)
    ax.set_xlabel("Cycle", fontsize=14)
    ax.set_ylabel("SOH_smooth", fontsize=14)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.28)
    ax.legend(
        handles=legend_handles, title="Charging policy", loc="center left",
        bbox_to_anchor=(1.01, 0.5), frameon=True, fontsize=9, title_fontsize=11,
    )
    ax.margins(x=0.015, y=0.06)
    fig.tight_layout()
    combined_path = OUTPUT / "all_49_batteries_SOH_smooth_by_policy.png"
    fig.savefig(combined_path, bbox_inches="tight")
    plt.close(fig)

    # 新图：排除 battery 1，以及整条曲线中曾出现 SOH_smooth < 0.99 的电池。
    battery_min = data.groupby("battery_id")["SOH_smooth"].min()
    excluded_ids = sorted({1} | set(battery_min[battery_min < 0.99].index))
    filtered = data.loc[~data["battery_id"].isin(excluded_ids)]
    retained_policies = sorted(filtered["policy"].unique())

    fig, ax = plt.subplots(figsize=(15, 9), dpi=200)
    for battery_id, group in filtered.groupby("battery_id", sort=True):
        clean = group.loc[~outlier_mask(group["SOH_smooth"])]
        policy = str(group["policy"].iloc[0])
        ax.plot(
            clean["cycle"], clean["SOH_smooth"],
            color=policy_colors[policy], linewidth=1.35, alpha=0.75,
        )

    filtered_handles = [
        Line2D([0], [0], color=policy_colors[policy], lw=2.8, label=policy)
        for policy in retained_policies
    ]
    ax.set_title("SOH_smooth Curves (Battery 1 and Curves Below 0.99 Removed)", fontsize=18)
    ax.set_xlabel("Cycle", fontsize=14)
    ax.set_ylabel("SOH_smooth", fontsize=14)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.28)
    ax.legend(
        handles=filtered_handles, title="Policy", loc="center left",
        bbox_to_anchor=(1.01, 0.5), frameon=True, fontsize=9, title_fontsize=11,
    )
    ax.margins(x=0.015, y=0.06)
    fig.tight_layout()
    filtered_path = OUTPUT / "SOH_smooth_by_policy_above_0.99_without_b1.png"
    fig.savefig(filtered_path, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame({
        "battery_id": excluded_ids,
        "minimum_SOH_smooth": [float(battery_min.loc[i]) for i in excluded_ids],
        "reason": ["battery 1" if i == 1 else "SOH_smooth below 0.99" for i in excluded_ids],
    }).to_csv(OUTPUT / "excluded_batteries_below_0.99.csv", index=False)

    # 全部 49 块电池：先去除已识别的点离群值，再按 policy-cycle 求均值。
    mean_source_parts = []
    for _, group in data.groupby("battery_id", sort=True):
        mean_source_parts.append(group.loc[~outlier_mask(group["SOH_smooth"])])
    mean_source = pd.concat(mean_source_parts, ignore_index=True)
    policy_mean = (
        mean_source.groupby(["policy", "cycle"], as_index=False)
        .agg(mean_SOH_smooth=("SOH_smooth", "mean"), battery_count=("battery_id", "nunique"))
    )

    fig, ax = plt.subplots(figsize=(15, 9), dpi=200)
    for policy in policies:
        group = policy_mean.loc[policy_mean["policy"] == policy].sort_values("cycle")
        ax.plot(
            group["cycle"], group["mean_SOH_smooth"],
            color=policy_colors[policy], linewidth=2.4, alpha=0.95, label=policy,
        )
    ax.set_title("Mean SOH_smooth Curves of 9 Policies (49 Batteries)", fontsize=18)
    ax.set_xlabel("Cycle", fontsize=14)
    ax.set_ylabel("Mean SOH_smooth", fontsize=14)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.3)
    ax.legend(
        title="Policy", loc="center left", bbox_to_anchor=(1.01, 0.5),
        frameon=True, fontsize=9, title_fontsize=11,
    )
    ax.margins(x=0.015, y=0.06)
    fig.tight_layout()
    policy_mean_path = OUTPUT / "mean_SOH_smooth_9_policies_all_49_batteries.png"
    fig.savefig(policy_mean_path, bbox_inches="tight")
    plt.close(fig)
    policy_mean.to_csv(OUTPUT / "mean_SOH_smooth_9_policies.csv", index=False)

    # 同一策略均值数据，仅展示 cycle 0–150。
    policy_mean_150 = policy_mean.loc[policy_mean["cycle"].between(0, 150)]
    fig, ax = plt.subplots(figsize=(15, 9), dpi=200)
    for policy in policies:
        group = policy_mean_150.loc[
            policy_mean_150["policy"] == policy
        ].sort_values("cycle")
        ax.plot(
            group["cycle"], group["mean_SOH_smooth"],
            color=policy_colors[policy], linewidth=2.4, alpha=0.95, label=policy,
        )
    ax.set_title("Mean SOH_smooth Curves of 9 Policies (Cycle 0-150)", fontsize=18)
    ax.set_xlabel("Cycle", fontsize=14)
    ax.set_ylabel("SOH_smooth", fontsize=14)
    ax.set_xlim(0, 150)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.3)
    ax.legend(
        title="Charging policy", loc="center left", bbox_to_anchor=(1.01, 0.5),
        frameon=True, fontsize=9, title_fontsize=11,
    )
    ax.margins(y=0.06)
    fig.tight_layout()
    policy_mean_150_path = OUTPUT / "mean_SOH_smooth_9_policies_cycle_0_150.png"
    fig.savefig(policy_mean_150_path, bbox_inches="tight")
    plt.close(fig)

    # 在 cycle 0–150 平均图基础上删除 cycle 0–20，仅绘制 cycle 21–150。
    policy_mean_21_150 = policy_mean.loc[policy_mean["cycle"].between(21, 150)]
    fig, ax = plt.subplots(figsize=(15, 9), dpi=200)
    for policy in policies:
        group = policy_mean_21_150.loc[
            policy_mean_21_150["policy"] == policy
        ].sort_values("cycle")
        ax.plot(
            group["cycle"], group["mean_SOH_smooth"],
            color=policy_colors[policy], linewidth=2.4, alpha=0.95, label=policy,
        )
    ax.set_title("Mean SOH_smooth Curves of 9 Policies (Cycle 21-150)", fontsize=18)
    ax.set_xlabel("Cycle", fontsize=14)
    ax.set_ylabel("Mean SOH_smooth", fontsize=14)
    ax.set_xlim(21, 150)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.3)
    ax.legend(
        title="Policy", loc="center left", bbox_to_anchor=(1.01, 0.5),
        frameon=True, fontsize=9, title_fontsize=11,
    )
    ax.margins(y=0.06)
    fig.tight_layout()
    policy_mean_21_150_path = OUTPUT / "mean_SOH_smooth_9_policies_cycle_21_150.png"
    fig.savefig(policy_mean_21_150_path, bbox_inches="tight")
    plt.close(fig)

    # 仅使用原始数据中完整具有 cycle 1–200 的电池，再求策略内均值。
    cycle_coverage = data.groupby("battery_id")["cycle"].agg(["nunique", "min", "max"])
    complete_ids = cycle_coverage.index[
        (cycle_coverage["nunique"] == 200)
        & (cycle_coverage["min"] == 1)
        & (cycle_coverage["max"] == 200)
    ]
    complete_parts = []
    for battery_id, group in data.loc[data["battery_id"].isin(complete_ids)].groupby(
        "battery_id", sort=True
    ):
        complete_parts.append(group.loc[~outlier_mask(group["SOH_smooth"])])
    complete_source = pd.concat(complete_parts, ignore_index=True)
    complete_policy_mean = (
        complete_source.groupby(["policy", "cycle"], as_index=False)
        .agg(mean_SOH_smooth=("SOH_smooth", "mean"), battery_count=("battery_id", "nunique"))
    )

    fig, ax = plt.subplots(figsize=(15, 9), dpi=200)
    for policy in policies:
        group = complete_policy_mean.loc[
            complete_policy_mean["policy"] == policy
        ].sort_values("cycle")
        ax.plot(
            group["cycle"], group["mean_SOH_smooth"],
            color=policy_colors[policy], linewidth=2.4, alpha=0.95, label=policy,
        )
    ax.set_title("Mean SOH_smooth by Policy (Only Batteries with 200 Cycles)", fontsize=18)
    ax.set_xlabel("Cycle", fontsize=14)
    ax.set_ylabel("Mean SOH_smooth", fontsize=14)
    ax.set_xlim(0, 200)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.3)
    ax.legend(
        title="Policy", loc="center left", bbox_to_anchor=(1.01, 0.5),
        frameon=True, fontsize=9, title_fontsize=11,
    )
    ax.margins(y=0.06)
    fig.tight_layout()
    complete_mean_path = OUTPUT / "mean_SOH_smooth_9_policies_complete_200_cycle_batteries.png"
    fig.savefig(complete_mean_path, bbox_inches="tight")
    plt.close(fig)
    complete_policy_mean.to_csv(
        OUTPUT / "mean_SOH_smooth_9_policies_complete_200_cycle_batteries.csv",
        index=False,
    )

    complete_summary = (
        data.loc[data["battery_id"].isin(complete_ids)]
        .groupby("policy")["battery_id"]
        .agg(battery_count="nunique", battery_ids=lambda x: ",".join(map(str, sorted(x.unique()))))
        .reset_index()
    )
    complete_summary.to_csv(
        OUTPUT / "complete_200_cycle_batteries_by_policy.csv", index=False
    )

    # 在完整 200-cycle 电池基础上额外排除 battery 1，重新计算策略均值。
    complete_without_b1_ids = complete_ids[complete_ids != 1]
    complete_without_b1 = data.loc[data["battery_id"].isin(complete_without_b1_ids)]
    complete_without_b1_mean = (
        complete_without_b1.groupby(["policy", "cycle"], as_index=False)
        .agg(mean_SOH_smooth=("SOH_smooth", "mean"), battery_count=("battery_id", "nunique"))
    )

    fig, ax = plt.subplots(figsize=(15, 9), dpi=200)
    for policy in policies:
        group = complete_without_b1_mean.loc[
            complete_without_b1_mean["policy"] == policy
        ].sort_values("cycle")
        ax.plot(
            group["cycle"], group["mean_SOH_smooth"],
            color=policy_colors[policy], linewidth=2.4, alpha=0.95, label=policy,
        )
    ax.set_title(
        "Mean SOH_smooth by Policy (200-Cycle Batteries, Battery 1 Removed)",
        fontsize=18,
    )
    ax.set_xlabel("Cycle", fontsize=14)
    ax.set_ylabel("Mean SOH_smooth", fontsize=14)
    ax.set_xlim(0, 200)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.3)
    ax.legend(
        title="Policy", loc="center left", bbox_to_anchor=(1.01, 0.5),
        frameon=True, fontsize=9, title_fontsize=11,
    )
    ax.margins(y=0.06)
    fig.tight_layout()
    complete_without_b1_path = (
        OUTPUT / "mean_SOH_smooth_9_policies_complete_200_cycle_without_battery_1.png"
    )
    fig.savefig(complete_without_b1_path, bbox_inches="tight")
    plt.close(fig)
    complete_without_b1_mean.to_csv(
        OUTPUT / "mean_SOH_smooth_9_policies_complete_200_cycle_without_battery_1.csv",
        index=False,
    )

    # 在“完整 200-cycle 且排除 battery 1”的均值图基础上，
    # 删除 cycle 0–20，仅绘制 cycle 21–200。
    complete_without_b1_21_200 = complete_without_b1_mean.loc[
        complete_without_b1_mean["cycle"].between(21, 200)
    ]
    fig, ax = plt.subplots(figsize=(15, 9), dpi=200)
    for policy in policies:
        group = complete_without_b1_21_200.loc[
            complete_without_b1_21_200["policy"] == policy
        ].sort_values("cycle")
        ax.plot(
            group["cycle"], group["mean_SOH_smooth"],
            color=policy_colors[policy], linewidth=2.4, alpha=0.95, label=policy,
        )
    ax.set_title(
        "Mean SOH_smooth by Policy (200-Cycle Batteries, Battery 1 Removed, Cycle 21-200)",
        fontsize=18,
    )
    ax.set_xlabel("Cycle", fontsize=14)
    ax.set_ylabel("Mean SOH_smooth", fontsize=14)
    ax.set_xlim(21, 200)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.3)
    ax.legend(
        title="Policy", loc="center left", bbox_to_anchor=(1.01, 0.5),
        frameon=True, fontsize=9, title_fontsize=11,
    )
    ax.margins(y=0.06)
    fig.tight_layout()
    complete_without_b1_21_200_path = (
        OUTPUT / "mean_SOH_smooth_9_policies_complete_200_cycle_without_battery_1_cycle_21_200.png"
    )
    fig.savefig(complete_without_b1_21_200_path, bbox_inches="tight")
    # 兼容早期版本已用于论文的文件名。
    fig.savefig(
        OUTPUT / "mean_SOH_smooth_9_policies_cycle_21_200(del1).png",
        bbox_inches="tight",
    )
    plt.close(fig)

    if GENERATE_INDIVIDUAL_PLOTS:
        print(f"已生成 {data['battery_id'].nunique()} 张单电池图到: {OUTPUT}")
    print(f"49 条曲线的策略分色合并图: {combined_path}")
    print(f"排除 battery 1 和低于 0.99 曲线后的新图: {filtered_path}")
    print(f"新图保留 {filtered['battery_id'].nunique()} 条曲线，排除 battery: {excluded_ids}")
    print(f"9 种 policy 的平均曲线图: {policy_mean_path}")
    print(f"9 种 policy 平均曲线 cycle 0-150 新图: {policy_mean_150_path}")
    print(f"删除 cycle 0-20 后的策略平均图: {policy_mean_21_150_path}")
    print(f"仅完整 200-cycle 电池的策略均值图: {complete_mean_path}")
    print(f"纳入完整 200-cycle 电池数: {len(complete_ids)}")
    print(f"完整 200-cycle 且排除 battery 1 的均值图: {complete_without_b1_path}")
    print(f"上述均值图删除 cycle 0-20 后: {complete_without_b1_21_200_path}")
    print(f"删除离群点 {len(removed)} 个")
    if removed:
        print(pd.DataFrame(removed).to_string(index=False))


if __name__ == "__main__":
    main()
