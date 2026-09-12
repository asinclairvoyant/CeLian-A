"""问题一：恢复基础派生数据并绘制 Battery 1 平滑 SOH 散点图。

该脚本对应仓库中曾只有结果、没有生产程序的四组产物：
逐循环充电时间、逐电池充电时间 SEM、单点定义的 dSOH/rho，以及
根目录的 Battery 1 平滑 SOH 散点图。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from init import DATA_DIR, ROOT, data_file, ensure_output_dirs


def export_chargetime_tables(data: pd.DataFrame) -> None:
    """导出逐循环充电时间及逐电池均值、标准差和 SEM。"""
    charge = data[["battery_id", "cycle", "chargetime"]].copy()
    charge.to_csv(DATA_DIR / "cycle_train_chargetime.csv", index=False)
    summary = (
        charge.groupby("battery_id", as_index=False)["chargetime"]
        .agg(n="count", mean="mean", std="std", sem="sem")
        .sort_values("battery_id")
    )
    summary.to_csv(
        DATA_DIR / "cycle_train_chargetime_sem_by_battery.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.10g",
    )


def calculate_point_dsoh(data: pd.DataFrame, battery_summary: pd.DataFrame) -> None:
    """以峰值至第 150 循环单点的降幅计算早期 dSOH 与 rho。"""
    valid_peak = data.loc[
        ~(data["battery_id"].eq(1) & data["cycle"].between(10, 14))
    ]
    peaks = valid_peak.loc[
        valid_peak.groupby("battery_id")["SOH_smooth"].idxmax(),
        ["battery_id", "cycle", "SOH_smooth"],
    ].rename(columns={"cycle": "n_peak", "SOH_smooth": "max_SOH_smooth"})
    cycle150 = data.loc[
        data["cycle"].eq(150), ["battery_id", "SOH_smooth"]
    ].rename(columns={"SOH_smooth": "SOH_smooth_cycle150"})
    battery = peaks.merge(cycle150, on="battery_id", validate="one_to_one")
    if len(battery) != 49:
        raise ValueError(f"应有 49 块电池的第 150 循环数据，实际为 {len(battery)}")
    battery["dSOH"] = battery["max_SOH_smooth"] - battery["SOH_smooth_cycle150"]
    battery["rho"] = battery["dSOH"] / (150 - battery["n_peak"])
    if not np.isfinite(battery["rho"]).all():
        raise ValueError("rho 含非有限值，请检查峰值循环")
    # 保持历史结果的五列结构；n_peak 可由输入数据重新计算。
    columns = ["battery_id", "max_SOH_smooth", "SOH_smooth_cycle150", "dSOH", "rho"]
    battery.sort_values("battery_id")[columns].to_csv(
        DATA_DIR / "dSOH_49_batteries.csv", index=False, float_format="%.12f"
    )

    merged = battery_summary[["battery_id", "policy"]].merge(
        battery[["battery_id", "dSOH", "rho"]],
        on="battery_id",
        validate="one_to_one",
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
    policy.to_csv(DATA_DIR / "dSOH_rho_by_policy.csv", index=False, float_format="%.12f")


def plot_battery1_smooth(data: pd.DataFrame) -> None:
    """复原 Battery 1 去除 cycle 10—14 异常平台后的平滑 SOH 散点图。"""
    battery = data.loc[
        data["battery_id"].eq(1) & ~data["cycle"].between(10, 14)
    ].sort_values("cycle")
    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
    ax.scatter(
        battery["cycle"], battery["SOH_smooth"],
        s=13, color="red", edgecolors="none", label="SOH_smooth",
    )
    ax.set_xlabel("cycle")
    ax.set_ylabel("SOH_smooth")
    ax.legend(loc="upper right", frameon=True)
    ax.margins(x=0.025, y=0.08)
    fig.tight_layout()
    fig.savefig(ROOT / "battery_1_SOH_smooth.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_output_dirs()
    data = pd.read_csv(data_file("cycle_train.csv")).sort_values(["battery_id", "cycle"])
    battery_summary = pd.read_csv(data_file("battery_summary.csv"))
    export_chargetime_tables(data)
    calculate_point_dsoh(data, battery_summary)
    plot_battery1_smooth(data)
    print("问题一基础派生数据与 Battery 1 平滑 SOH 图已生成。")


if __name__ == "__main__":
    main()
