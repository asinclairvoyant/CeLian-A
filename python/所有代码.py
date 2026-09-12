"""附录：全部代码。"""

from __future__ import annotations

from pathlib import Path


PYTHON_DIR = Path(__file__).resolve().parent
ROOT = PYTHON_DIR.parent
DATA_DIR = ROOT / "csv"
SOH_DIR = ROOT / "SOH_smooth"
Q2_DIR = ROOT / "q2_results"
Q3_DIR = ROOT / "q3_results"
Q4_DIR = ROOT / "q4_results"
CHINESE_FIGURE_DIR = ROOT / "Chinese_pic"


def ensure_output_dirs() -> None:
    """创建输出目录。"""
    for path in (DATA_DIR, SOH_DIR, Q2_DIR, Q3_DIR, Q4_DIR, CHINESE_FIGURE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def data_file(name: str) -> Path:
    """获取数据路径。"""
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"缺少数据文件：{path}")
    return path


ensure_output_dirs()


def run_problem_1_1() -> None:
    """问题一：整理基础数据。"""


    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd



    def export_chargetime_tables(data: pd.DataFrame) -> None:
        """汇总充电时间。"""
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
        """计算早期衰减。"""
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
        # 保留历史列。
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
        """绘制电池1平滑健康状态。"""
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


def run_plot_1_1() -> None:
    """问题一：绘制电池1曲线。"""

    import csv
    import html
    from pathlib import Path


    ROOT = Path(__file__).resolve().parents[1]
    CSV_PATH = ROOT / "csv" / "cycle_train.csv"
    BATTERY_ID = "1"


    def load_rows():
        with CSV_PATH.open(newline="", encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r["battery_id"] == BATTERY_ID]
        rows.sort(key=lambda r: float(r["cycle"]))
        if not rows:
            raise ValueError(f"未找到 battery_id={BATTERY_ID} 的数据")
        return rows


    def nice_ticks(low, high, count=6):
        """生成等距刻度。"""
        span = high - low
        if span == 0:
            span = abs(high) or 1.0
        low -= span * 0.05
        high += span * 0.05
        return low, high, [low + (high - low) * i / count for i in range(count + 1)]


    def fmt(value, span):
        if span < 0.3:
            return f"{value:.3f}"
        if span < 3:
            return f"{value:.2f}"
        return f"{value:.0f}"


    def plot_svg(filename, title, ylabel, series):
        width, height = 1200, 720
        left, right, top, bottom = 105, 45, 72, 90
        pw, ph = width - left - right, height - top - bottom
        all_points = [p for item in series for p in item["points"]]
        xmin, xmax = min(p[0] for p in all_points), max(p[0] for p in all_points)
        ymin0, ymax0 = min(p[1] for p in all_points), max(p[1] for p in all_points)
        ymin, ymax, yticks = nice_ticks(ymin0, ymax0)
        xticks = [xmin + (xmax - xmin) * i / 5 for i in range(6)]

        def sx(x):
            return left + (x - xmin) / (xmax - xmin) * pw

        def sy(y):
            return top + (ymax - y) / (ymax - ymin) * ph

        out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",Arial,sans-serif;fill:#263238}</style>',
            f'<text x="{width/2}" y="38" text-anchor="middle" font-size="25" font-weight="600">{html.escape(title)}</text>',
        ]

        # 横向网格与纵轴刻度
        for y in yticks:
            py = sy(y)
            out.append(f'<line x1="{left}" y1="{py:.2f}" x2="{left+pw}" y2="{py:.2f}" stroke="#dfe5e8" stroke-width="1"/>')
            out.append(f'<text x="{left-13}" y="{py+5:.2f}" text-anchor="end" font-size="15">{fmt(y, ymax-ymin)}</text>')

        # 横轴刻度
        for x in xticks:
            px = sx(x)
            out.append(f'<line x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{top+ph}" stroke="#eef1f3" stroke-width="1"/>')
            out.append(f'<text x="{px:.2f}" y="{top+ph+30}" text-anchor="middle" font-size="15">{x:.0f}</text>')

        out.extend([
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" stroke="#455a64" stroke-width="1.5"/>',
            f'<line x1="{left}" y1="{top+ph}" x2="{left+pw}" y2="{top+ph}" stroke="#455a64" stroke-width="1.5"/>',
            f'<text x="{left+pw/2}" y="{height-25}" text-anchor="middle" font-size="18">循环次数 (Cycle)</text>',
            f'<text x="28" y="{top+ph/2}" text-anchor="middle" font-size="18" transform="rotate(-90 28 {top+ph/2})">{html.escape(ylabel)}</text>',
        ])

        # 曲线
        for item in series:
            points = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in item["points"])
            out.append(
                f'<polyline points="{points}" fill="none" stroke="{item["color"]}" '
                f'stroke-width="{item.get("width", 2.5)}" stroke-linejoin="round" stroke-linecap="round"/>'
            )

        # 图例
        legend_x, legend_y = left + 22, top + 25
        for i, item in enumerate(series):
            ly = legend_y + i * 29
            out.append(f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x+38}" y2="{ly}" stroke="{item["color"]}" stroke-width="4"/>')
            out.append(f'<text x="{legend_x+49}" y="{ly+5}" font-size="16">{html.escape(item["label"])}</text>')

        out.append('</svg>')
        (ROOT / filename).write_text("\n".join(out), encoding="utf-8")


    def main():
        rows = load_rows()
        points = lambda key: [(float(r["cycle"]), float(r[key])) for r in rows]

        # 第12循环为异常点。

        outlier_cycles = {12.0}
        clean_rows = [r for r in rows if float(r["cycle"]) not in outlier_cycles]
        clean_points = lambda key: [(float(r["cycle"]), float(r[key])) for r in clean_rows]
        # 第10—14循环受异常点影响。
        smooth_outlier_cycles = {10.0, 11.0, 12.0, 13.0, 14.0}
        clean_smooth_points = [
            (float(r["cycle"]), float(r["SOH_smooth"]))
            for r in rows
            if float(r["cycle"]) not in smooth_outlier_cycles
        ]

        plot_svg(
            "battery_1_SOH.svg", "Battery 1 - SOH 曲线", "SOH",
            [
                {"label": "原始 SOH", "points": points("SOH"), "color": "#90a4ae", "width": 2},
                {"label": "Smooth SOH", "points": points("SOH_smooth"), "color": "#e64a19", "width": 3},
            ],
        )
        plot_svg(
            "battery_1_capacity.svg", "Battery 1 - Capacity 曲线", "Capacity (Ah)",
            [{"label": "Capacity", "points": points("capacity"), "color": "#1976d2", "width": 2.5}],
        )
        plot_svg(
            "battery_1_chargetime.svg", "Battery 1 - 充电时间曲线", "充电时间 (min)",
            [{"label": "Charge time", "points": points("chargetime"), "color": "#388e3c", "width": 2.5}],
        )
        plot_svg(
            "battery_1_SOH_no_outlier.svg", "Battery 1 - SOH 曲线（已去除离群点）", "SOH",
            [
                {"label": "原始 SOH", "points": clean_points("SOH"), "color": "#90a4ae", "width": 2},
                {"label": "Smooth SOH", "points": clean_smooth_points, "color": "#e64a19", "width": 3},
            ],
        )
        plot_svg(
            "battery_1_capacity_no_outlier.svg", "Battery 1 - Capacity 曲线（已去除离群点）", "Capacity (Ah)",
            [{"label": "Capacity", "points": clean_points("capacity"), "color": "#1976d2", "width": 2.5}],
        )
        print("已生成原始图和去除 cycle=12 离群点的新图")


    if __name__ == "__main__":
        main()


def run_plot_1_2() -> None:
    """问题一：绘制健康状态曲线。"""

    from pathlib import Path
    import os

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    import pandas as pd


    ROOT = Path(__file__).resolve().parents[1]
    INPUT = ROOT / "csv" / "cycle_train.csv"
    OUTPUT = ROOT / "SOH_smooth"
    # 中文重绘时跳过单电池图。
    GENERATE_INDIVIDUAL_PLOTS = (
        os.environ.get("GENERATE_INDIVIDUAL_PLOTS", "1") == "1"
        and os.environ.get("LOCALIZE_MODE") != "1"
    )


    def outlier_mask(values: pd.Series) -> pd.Series:
        """识别健康状态离群点。"""
        y = values.astype(float)
        trend = y.rolling(window=21, center=True, min_periods=5).median()
        residual = (y - trend).abs()
        residual_median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - residual_median)))
        threshold = max(0.005, 8.0 * 1.4826 * mad)
        return residual > threshold


    def plot_individual_batteries(data: pd.DataFrame) -> None:
        """绘制单电池健康状态。"""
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

        # 按策略上色。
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

    # 排除电池1和低健康状态电池。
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

        # 去除离群点后按策略求均值。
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

        # 绘制第0—150循环。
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

        # 绘制第21—150循环。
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

        # 仅保留完整200循环电池。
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

        # 排除电池1后重算。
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

        # 绘制第21—200循环。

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
        # 保留旧文件名。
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


def run_plot_1_3() -> None:
    """问题一：绘制电池充电时间。"""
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


def run_plot_1_4() -> None:
    """问题一：绘制策略充电时间。"""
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

        # 横向条形图便于显示策略名。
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


def run_plot_1_5() -> None:
    """问题一：分析充电时间趋势。"""
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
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


def run_problem_1_2() -> None:
    """问题一：计算窗口衰减。"""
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

    # 排除电池1第10—14循环。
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


def run_plot_1_6() -> None:
    """问题一：绘制策略衰减。"""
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


def run_problem_1_3() -> None:
    """问题一：拟合后期健康状态斜率。"""
    from pathlib import Path

    import numpy as np
    import pandas as pd


    ROOT = Path(__file__).resolve().parents[1]
    SOURCE = ROOT / "csv" / "cycle_train.csv"
    SUMMARY = ROOT / "csv" / "battery_summary.csv"
    OUTPUT = ROOT / "csv" / "validation_40_batteries_slope_151_200.csv"


    data = pd.read_csv(SOURCE)
    summary = pd.read_csv(SUMMARY)
    window = data.loc[data["cycle"].between(151, 200)].copy()

    coverage = window.groupby("battery_id").agg(
        point_count=("cycle", "size"),
        unique_cycle_count=("cycle", "nunique"),
        first_cycle=("cycle", "min"),
        last_cycle=("cycle", "max"),
    )
    complete_ids = coverage.index[
        coverage["point_count"].eq(50)
        & coverage["unique_cycle_count"].eq(50)
        & coverage["first_cycle"].eq(151)
        & coverage["last_cycle"].eq(200)
    ]
    if len(complete_ids) != 40:
        raise ValueError(f"Expected 40 complete batteries, found {len(complete_ids)}")

    rows = []
    for battery_id in complete_ids:
        group = window.loc[window["battery_id"].eq(battery_id)].sort_values("cycle")
        x = group["cycle"].to_numpy(dtype=float)
        y = group["SOH_smooth"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        fitted = slope * x + intercept
        residual_sum_squares = np.sum((y - fitted) ** 2)
        total_sum_squares = np.sum((y - y.mean()) ** 2)
        r_squared = 1 - residual_sum_squares / total_sum_squares
        rows.append(
            {
                "battery_id": battery_id,
                "slope_SOH_smooth_per_cycle": slope,
                "intercept": intercept,
                "r_squared": r_squared,
                "point_count": len(group),
                "first_cycle": int(x.min()),
                "last_cycle": int(x.max()),
            }
        )

    result = pd.DataFrame(rows).merge(
        summary[["battery_id", "policy"]], on="battery_id", validate="one_to_one"
    )
    result = result[
        [
            "battery_id",
            "policy",
            "slope_SOH_smooth_per_cycle",
            "intercept",
            "r_squared",
            "point_count",
            "first_cycle",
            "last_cycle",
        ]
    ].sort_values("battery_id")
    result.to_csv(OUTPUT, index=False, float_format="%.12f")
    print(f"Created {OUTPUT} with {len(result)} batteries")


def run_plot_1_7() -> None:
    """问题一：验证衰减指标。"""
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

    # 拟合40块验证电池。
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


def run_problem_2_1() -> None:
    """问题二：分析策略衰减。"""

    from pathlib import Path
    import itertools

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy import stats
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor


    SEED = 20260814
    N_BOOT = 10000
    N_CLUSTER_BOOT = 10000
    ROOT = Path(__file__).resolve().parents[1]
    OUT = ROOT / "q2_results"
    OUT.mkdir(exist_ok=True)


    def holm_adjust(pvalues):
        p = np.asarray(pvalues, dtype=float)
        order = np.argsort(p)
        adjusted_sorted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
        adjusted = np.empty_like(p)
        adjusted[order] = np.minimum(adjusted_sorted, 1.0)
        return adjusted


    def dunn_holm(frame):
        """执行邓恩–霍尔姆检验。"""
        x = frame["rho"].to_numpy()
        ranks = stats.rankdata(x)
        n = len(x)
        _, counts = np.unique(x, return_counts=True)
        tie_term = np.sum(counts**3 - counts) / (12 * (n - 1))
        variance = n * (n + 1) / 12 - tie_term
        work = frame.assign(rank=ranks)
        groups = {
            name: (len(g), g["rank"].mean()) for name, g in work.groupby("policy", sort=False)
        }
        rows = []
        for a, b in itertools.combinations(groups, 2):
            na, ra = groups[a]
            nb, rb = groups[b]
            z = (ra - rb) / np.sqrt(variance * (1 / na + 1 / nb))
            rows.append({"policy_a": a, "policy_b": b, "z": z,
                         "p_raw": 2 * stats.norm.sf(abs(z))})
        ans = pd.DataFrame(rows)
        ans["p_holm"] = holm_adjust(ans["p_raw"])
        ans["significant_0.05"] = ans["p_holm"] < 0.05
        return ans.sort_values("p_holm")


    def fit_ols(frame, columns):
        X = sm.add_constant(frame[columns], has_constant="add")
        return sm.OLS(frame["rho5"], X).fit(cov_type="HC3")


    def coef_table(model):
        ci = model.conf_int()
        return pd.DataFrame({
            "term": model.params.index,
            "coefficient_rho_x1e5": model.params.values,
            "HC3_se": model.bse.values,
            "HC3_p": model.pvalues.values,
            "HC3_CI_low": ci[0].values,
            "HC3_CI_high": ci[1].values,
        })


    def stratified_bootstrap(frame, columns, derived=None):
        rng = np.random.default_rng(SEED)
        groups = [g.reset_index(drop=True) for _, g in frame.groupby("policy", sort=False)]
        records = []
        for _ in range(N_BOOT):
            sample = pd.concat(
                [g.iloc[rng.integers(0, len(g), len(g))] for g in groups], ignore_index=True
            )
            X = np.column_stack([np.ones(len(sample))] + [sample[c].to_numpy() for c in columns])
            beta, *_ = np.linalg.lstsq(X, sample["rho5"].to_numpy(), rcond=None)
            row = dict(zip(["const"] + columns, beta))
            if derived:
                row.update(derived(row))
            records.append(row)
        boot = pd.DataFrame(records)
        summary = []
        for col in boot:
            summary.append({
                "term": col,
                "bootstrap_mean": boot[col].mean(),
                "bootstrap_CI_low": boot[col].quantile(0.025),
                "bootstrap_CI_high": boot[col].quantile(0.975),
                "bootstrap_P_gt_0": (boot[col] > 0).mean(),
            })
        return pd.DataFrame(summary), boot


    def policy_cluster_bootstrap(frame, columns, derived=None):
        """按策略整组自助抽样。"""
        rng = np.random.default_rng(SEED + 1)
        names = frame["policy"].drop_duplicates().tolist()
        records, attempts = [], 0
        while len(records) < N_CLUSTER_BOOT and attempts < 20 * N_CLUSTER_BOOT:
            attempts += 1
            chosen = rng.choice(names, len(names), replace=True)
            sample = pd.concat([frame.loc[frame.policy.eq(p)] for p in chosen], ignore_index=True)
            X = np.column_stack([np.ones(len(sample))] + [sample[c].to_numpy() for c in columns])
            if np.linalg.matrix_rank(X) < X.shape[1]:
                continue
            beta, *_ = np.linalg.lstsq(X, sample["rho5"].to_numpy(), rcond=None)
            row = dict(zip(["const"] + columns, beta))
            if derived:
                row.update(derived(row))
            records.append(row)
        if len(records) < N_CLUSTER_BOOT:
            raise RuntimeError("Too few full-rank policy bootstrap draws")
        boot = pd.DataFrame(records)
        rows = []
        for col in boot:
            rows.append({"term": col, "cluster_bootstrap_mean": boot[col].mean(),
                         "cluster_bootstrap_CI_low": boot[col].quantile(.025),
                         "cluster_bootstrap_CI_high": boot[col].quantile(.975),
                         "cluster_bootstrap_P_gt_0": (boot[col] > 0).mean()})
        return pd.DataFrame(rows)


    summary = pd.read_csv(ROOT / "csv" / "battery_summary.csv")
    rho = pd.read_csv(ROOT / "csv" / "dSOH_49_batteries_window130_150.csv")
    keep = ["battery_id", "policy", "C1", "Q1", "C2"]
    data = summary[keep].merge(rho[["battery_id", "rho"]], on="battery_id", validate="one_to_one")

    # 单阶段3.6倍率策略。

    single_rate = data["policy"].eq("80PER_3_6C") & data["C1"].isna()
    data.loc[single_rate, "C1"] = data.loc[single_rate, "C2"]
    if data[["C1", "Q1", "C2", "rho"]].isna().any().any():
        raise ValueError("Unexpected missing model input")
    data["q"] = data["Q1"] / 100
    data["S_new"] = data["policy"].str.contains("NEWSTRUCTURE").astype(int)
    data["E_low"] = data["C1"] * data["q"]
    data["E_high"] = data["C2"] * (0.8 - data["q"])
    data["rho5"] = 1e5 * data["rho"]
    data.to_csv(OUT / "q2_model_data.csv", index=False)

    # 1. 策略差异检验
    # 策略编号按首次出现顺序。
    policy_order = data["policy"].drop_duplicates().tolist()
    samples = [data.loc[data["policy"].eq(p), "rho"] for p in policy_order]
    H, p_kw = stats.kruskal(*samples)
    eps2 = max(0, (H - len(samples) + 1) / (len(data) - len(samples)))
    dunn = dunn_holm(data)
    dunn.to_csv(OUT / "dunn_holm.csv", index=False)

    # 绘制邓恩–霍尔姆热力图。

    policy_labels = {p: f"P{i+1}" for i, p in enumerate(policy_order)}
    dunn_p = pd.DataFrame(np.nan, index=policy_order, columns=policy_order)
    for row in dunn.itertuples(index=False):
        dunn_p.loc[row.policy_a, row.policy_b] = row.p_holm
        dunn_p.loc[row.policy_b, row.policy_a] = row.p_holm
    for policy in policy_order:
        dunn_p.loc[policy, policy] = 1.0
    dunn_p.rename(index=policy_labels, columns=policy_labels).to_csv(
        OUT / "dunn_holm_p_matrix.csv"
    )

    score = -np.log10(dunn_p.to_numpy(dtype=float))
    fig_dunn, ax_dunn = plt.subplots(figsize=(10, 8))
    image_dunn = ax_dunn.imshow(score, cmap="YlOrRd", vmin=0, vmax=max(2, np.nanmax(score)))
    short_labels = [policy_labels[p] for p in policy_order]
    ax_dunn.set_xticks(np.arange(len(policy_order)), short_labels, rotation=45, ha="right")
    ax_dunn.set_yticks(np.arange(len(policy_order)), short_labels)
    for i in range(len(policy_order)):
        for j in range(len(policy_order)):
            if i == j:
                label = "—"
            else:
                p_adj = dunn_p.iat[i, j]
                label = f"{p_adj:.3f}" + ("*" if p_adj < 0.05 else "")
            ax_dunn.text(j, i, label, ha="center", va="center", fontsize=8,
                         color="white" if score[i, j] > 1.25 else "black")
    ax_dunn.set_title("Dunn pairwise comparisons with Holm adjustment")
    ax_dunn.set_xlabel("Charging policy")
    ax_dunn.set_ylabel("Charging policy")
    cbar_dunn = fig_dunn.colorbar(image_dunn, ax=ax_dunn, fraction=.046, pad=.04)
    cbar_dunn.set_label(r"$-\log_{10}(p_{Holm})$")
    fig_dunn.text(.5, .01, "Cell value: Holm-adjusted p; * p < 0.05",
                  ha="center", fontsize=9)
    fig_dunn.tight_layout(rect=[0, .035, 1, 1])
    fig_dunn.savefig(OUT / "dunn_holm_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig_dunn)

    policy_stats = data.groupby("policy", sort=False).agg(
        n=("rho", "size"), rho_mean=("rho", "mean"), rho_median=("rho", "median"),
        rho_std=("rho", "std"), rho_q1=("rho", lambda x: x.quantile(.25)),
        rho_q3=("rho", lambda x: x.quantile(.75)), C1=("C1", "first"),
        Q1=("Q1", "first"), C2=("C2", "first"), S_new=("S_new", "first"),
    ).reset_index()
    policy_stats.to_csv(OUT / "policy_rho_statistics.csv", index=False)
    pd.DataFrame({"plot_label": [f"P{i+1}" for i in range(len(policy_order))],
                  "policy": policy_order}).to_csv(OUT / "figure_policy_mapping.csv", index=False)

    # 2. 斯皮尔曼相关
    spearman_rows = []
    for level, frame in [("battery (n=49)", data), ("policy mean (n=9)", policy_stats)]:
        for col in ["C1", "Q1", "C2"]:
            rr, pp = stats.spearmanr(frame[col], frame["rho"] if "rho" in frame else frame["rho_mean"])
            spearman_rows.append({"level": level, "parameter": col, "spearman_r": rr, "p": pp})
    pd.DataFrame(spearman_rows).to_csv(OUT / "spearman.csv", index=False)

    # 3. 参数模型
    param_cols = ["C1", "q", "C2", "S_new"]
    param_model = fit_ols(data, param_cols)
    param_coefs = coef_table(param_model)
    param_boot_summary, param_boot = stratified_bootstrap(data, param_cols)
    param_cluster_boot = policy_cluster_bootstrap(data, param_cols)
    param_coefs.merge(param_boot_summary, on="term", how="left").merge(
        param_cluster_boot, on="term", how="left").to_csv(
        OUT / "parameter_model_coefficients.csv", index=False
    )
    X_vif = sm.add_constant(data[param_cols], has_constant="add")
    pd.DataFrame({
        "term": X_vif.columns,
        "VIF": [variance_inflation_factor(X_vif.to_numpy(), i) for i in range(X_vif.shape[1])]
    }).to_csv(OUT / "parameter_model_vif.csv", index=False)

    # 4. 荷电状态区间暴露模型
    exposure_cols = ["E_low", "E_high", "S_new"]
    exposure_model = fit_ols(data, exposure_cols)
    exp_coefs = coef_table(exposure_model)
    exp_boot_summary, exp_boot = stratified_bootstrap(
        data, exposure_cols,
        derived=lambda b: {"E_high_minus_E_low": b["E_high"] - b["E_low"]},
    )
    exp_cluster_boot = policy_cluster_bootstrap(
        data, exposure_cols,
        derived=lambda b: {"E_high_minus_E_low": b["E_high"] - b["E_low"]},
    )
    exp_coefs.merge(exp_boot_summary, on="term", how="left").merge(
        exp_cluster_boot, on="term", how="left").to_csv(
        OUT / "exposure_model_coefficients.csv", index=False
    )
    exp_boot_summary.merge(exp_cluster_boot, on="term", how="left").to_csv(
        OUT / "exposure_bootstrap_contrast.csv", index=False)

    # 用标准化系数比较影响。


    standardized = data.copy()
    standardized["rho5"] = (data["rho5"] - data["rho5"].mean()) / data["rho5"].std(ddof=1)
    for source, target in [("E_low", "E_low_z"), ("E_high", "E_high_z")]:
        standardized[target] = (data[source] - data[source].mean()) / data[source].std(ddof=1)
    std_cols = ["E_low_z", "E_high_z", "S_new"]
    std_model = fit_ols(standardized, std_cols)
    std_coefs = coef_table(std_model).rename(
        columns={"coefficient_rho_x1e5": "standardized_coefficient"}
    )
    std_derived = lambda b: {
        "abs_beta_high_minus_abs_beta_low": abs(b["E_high_z"]) - abs(b["E_low_z"])
    }
    std_boot_summary, _ = stratified_bootstrap(standardized, std_cols, derived=std_derived)
    std_cluster_boot = policy_cluster_bootstrap(standardized, std_cols, derived=std_derived)
    std_coefs.merge(std_boot_summary, on="term", how="left").merge(
        std_cluster_boot, on="term", how="left"
    ).to_csv(OUT / "standardized_exposure_coefficients.csv", index=False)
    std_boot_summary.merge(std_cluster_boot, on="term", how="left").to_csv(
        OUT / "standardized_exposure_contrast.csv", index=False
    )

    # 绘制论文主图。
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    ordered = policy_stats.set_index("policy").loc[policy_order].reset_index()
    axes[0].boxplot([data.loc[data.policy.eq(p), "rho5"] for p in policy_order],
                    tick_labels=[f"P{i+1}" for i in range(9)], showmeans=True)
    axes[0].set_ylabel("Degradation metric 10⁵ρ")
    axes[0].set_xlabel("Charging policy")
    axes[0].set_title(f"Policy comparison: Kruskal-Wallis p={p_kw:.3g}")
    axes[0].grid(axis="y", alpha=.25)

    terms = ["E_low_z", "E_high_z"]
    point = std_model.params[terms]
    ci = std_model.conf_int().loc[terms]
    axes[1].errorbar([0, 1], point, yerr=[point-ci[0], ci[1]-point], fmt="o", capsize=5)
    axes[1].axhline(0, color="black", lw=.8)
    axes[1].set_xticks([0, 1], ["Low-SOC exposure", "High-SOC exposure"])
    axes[1].set_ylabel("Standardized coefficient (HC3 95% CI)")
    axes[1].set_title("Standardized SOC-interval effects")
    axes[1].grid(axis="y", alpha=.25)
    fig.savefig(OUT / "q2_policy_and_exposure.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 导出核心结果。
    contrast = exp_boot_summary.loc[exp_boot_summary.term.eq("E_high_minus_E_low")].iloc[0]
    cluster_contrast = exp_cluster_boot.loc[
        exp_cluster_boot.term.eq("E_high_minus_E_low")].iloc[0]
    std_contrast = std_boot_summary.loc[
        std_boot_summary.term.eq("abs_beta_high_minus_abs_beta_low")].iloc[0]
    std_cluster_contrast = std_cluster_boot.loc[
        std_cluster_boot.term.eq("abs_beta_high_minus_abs_beta_low")].iloc[0]
    headlines = pd.DataFrame([
        {"metric": "Kruskal_Wallis_H", "value": H},
        {"metric": "Kruskal_Wallis_p", "value": p_kw},
        {"metric": "Kruskal_epsilon_squared", "value": eps2},
        {"metric": "significant_Dunn_Holm_pairs", "value": dunn["significant_0.05"].sum()},
        {"metric": "exposure_contrast_point", "value": exposure_model.params["E_high"]-exposure_model.params["E_low"]},
        {"metric": "exposure_contrast_boot_CI_low", "value": contrast["bootstrap_CI_low"]},
        {"metric": "exposure_contrast_boot_CI_high", "value": contrast["bootstrap_CI_high"]},
        {"metric": "exposure_contrast_boot_P_gt_0", "value": contrast["bootstrap_P_gt_0"]},
        {"metric": "exposure_contrast_policy_boot_CI_low", "value": cluster_contrast["cluster_bootstrap_CI_low"]},
        {"metric": "exposure_contrast_policy_boot_CI_high", "value": cluster_contrast["cluster_bootstrap_CI_high"]},
        {"metric": "exposure_contrast_policy_boot_P_gt_0", "value": cluster_contrast["cluster_bootstrap_P_gt_0"]},
        {"metric": "standardized_beta_low", "value": std_model.params["E_low_z"]},
        {"metric": "standardized_beta_high", "value": std_model.params["E_high_z"]},
        {"metric": "standardized_abs_contrast", "value": abs(std_model.params["E_high_z"])-abs(std_model.params["E_low_z"])},
        {"metric": "standardized_abs_contrast_boot_CI_low", "value": std_contrast["bootstrap_CI_low"]},
        {"metric": "standardized_abs_contrast_boot_CI_high", "value": std_contrast["bootstrap_CI_high"]},
        {"metric": "standardized_abs_contrast_policy_boot_CI_low", "value": std_cluster_contrast["cluster_bootstrap_CI_low"]},
        {"metric": "standardized_abs_contrast_policy_boot_CI_high", "value": std_cluster_contrast["cluster_bootstrap_CI_high"]},
        {"metric": "parameter_model_R2", "value": param_model.rsquared},
        {"metric": "exposure_model_R2", "value": exposure_model.rsquared},
    ])
    headlines.to_csv(OUT / "headline_results.csv", index=False)

    print(headlines.to_string(index=False))
    print(f"Results written to {OUT}/")


def run_plot_2_1() -> None:
    """问题二：绘制荷电状态区间效应。"""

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


def run_problem_3_1() -> None:
    """问题三：预测健康状态与寿命。"""

    from pathlib import Path
    import json

    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.preprocessing import StandardScaler


    ROOT = Path(__file__).resolve().parents[1]
    OUT = ROOT / "q3_results"
    OUT.mkdir(exist_ok=True)
    DATA = pd.read_csv(ROOT / "csv" / "cycle_train.csv")
    SUMMARY = pd.read_csv(ROOT / "csv" / "battery_summary.csv")
    TRAIN_IDS = SUMMARY.loc[SUMMARY.prediction_test.eq(0), "battery_id"].tolist()
    TEST_IDS = SUMMARY.loc[SUMMARY.prediction_test.eq(1), "battery_id"].tolist()
    B_GRID = np.round(np.arange(0.40, 1.81, 0.05), 2)
    ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
    TARGET_CACHE = {}

    ZH_FONT = "Droid Sans Fallback"
    for font_path in (
        Path("/mnt/c/Windows/Fonts/simhei.ttf"),
        Path("/mnt/c/Windows/Fonts/msyh.ttc"),
    ):
        if font_path.exists():
            font_manager.fontManager.addfont(font_path)
            ZH_FONT = font_manager.FontProperties(fname=font_path).get_name()
            break


    def row_at(group, cycle, col):
        return float(group.loc[group.cycle.eq(cycle), col].iloc[0])


    def extract_features(battery_id, cutoff):
        g = DATA.loc[(DATA.battery_id.eq(battery_id)) & (DATA.cycle.le(cutoff))].sort_values("cycle")
        if len(g) != cutoff:
            raise ValueError(f"Battery {battery_id}: expected {cutoff} early cycles, got {len(g)}")
        s = SUMMARY.loc[SUMMARY.battery_id.eq(battery_id)].iloc[0]
    # 单阶段3.6倍率策略
        q = s.Q1 / 100
        # 按问题三定义端点。
        dq = g.capacity.max() - row_at(g, cutoff, "capacity")
        dir_ = row_at(g, cutoff, "IR") - row_at(g, 1, "IR")
        dt = (row_at(g, cutoff, "chargetime") - row_at(g, 1, "chargetime")) / row_at(g, 1, "chargetime")
        peak_idx = g.SOH_smooth.idxmax()
        n_peak = int(g.loc[peak_idx, "cycle"])
        dsoh = float(g.loc[peak_idx, "SOH_smooth"] - row_at(g, cutoff, "SOH_smooth"))
        rho = dsoh / max(cutoff - n_peak, 1)
        return {
            "battery_id": battery_id, "cutoff": cutoff, "dQ": dq, "dIR": dir_, "dt": dt,
            "rho_early": rho, "SOH_cutoff": row_at(g, cutoff, "SOH_smooth"),
            "C1": c1, "q": q, "C2": s.C2,
            "S_new": int("NEWSTRUCTURE" in s.policy), "policy": s.policy,
        }


    def feature_frame(ids, cutoff):
        return pd.DataFrame([extract_features(i, cutoff) for i in ids])


    def target_amplitude(battery_id, cutoff, b):
        """拟合非负衰减幅度。"""
        key = (int(battery_id), int(cutoff), float(b))
        if key in TARGET_CACHE:
            return TARGET_CACHE[key]
        g = DATA.loc[(DATA.battery_id.eq(battery_id)) & (DATA.cycle.gt(cutoff)) &
                     (DATA.cycle.le(200))].sort_values("cycle")
        soh0 = row_at(DATA.loc[DATA.battery_id.eq(battery_id)], cutoff, "SOH_smooth")
        x = (g.cycle.to_numpy() - cutoff) ** b
        y = soh0 - g.SOH_smooth.to_numpy()
        value = max(float(np.dot(x, y) / np.dot(x, x)), 1e-10)
        TARGET_CACHE[key] = value
        return value


    def estimate_global_b():
        """估计全局幂指数。"""
        scores = []
        cutoff = 50
        for b in B_GRID:
            squared_error, count = 0.0, 0
            for bid in TRAIN_IDS:
                g = DATA.loc[DATA.battery_id.eq(bid)].sort_values("cycle")
                future = g.loc[g.cycle.gt(cutoff)]
                soh0 = row_at(g, cutoff, "SOH_smooth")
                x = (future.cycle.to_numpy() - cutoff) ** b
                y = soh0 - future.SOH_smooth.to_numpy()
                a = max(float(np.dot(x, y) / np.dot(x, x)), 0)
                squared_error += float(np.sum((y - a * x) ** 2))
                count += len(y)
            scores.append({"b": b, "trajectory_RMSE": np.sqrt(squared_error / count)})
        table = pd.DataFrame(scores)
        table.to_csv(OUT / "global_b_estimation.csv", index=False)
        return float(table.loc[table.trajectory_RMSE.idxmin(), "b"])


    GLOBAL_B = estimate_global_b()


    def design_columns(feature_set):
        base = {"capacity": ["dQ"], "capacity_IR": ["dQ", "dIR"],
                "capacity_IR_time": ["dQ", "dIR", "dt"]}
        if feature_set == "all_plus_strategy":
            return ["dQ", "dIR", "dt", "C1", "q", "C2", "S_new"]
        if feature_set == "P_plus_rho":
            return ["dQ", "dIR", "dt", "rho_early"]
        if feature_set == "P_rho_strategy":
            return ["dQ", "dIR", "dt", "rho_early", "C1", "q", "C2", "S_new"]
        return base[feature_set]


    def fit_predict_amplitude(train, test, columns, b, alpha=None):
        y = np.asarray([target_amplitude(int(i), int(train.cutoff.iloc[0]), b)
                        for i in train.battery_id])
        scaler = StandardScaler().fit(train[columns])
        X = scaler.transform(train[columns])
        Xt = scaler.transform(test[columns])
        if alpha is None:
            # 非负系数保证权重非负。
            model = LinearRegression(positive=True).fit(X, y)
        else:
            model = Ridge(alpha=alpha).fit(X, y)
        # 限制外推幅度。


        prediction = np.clip(model.predict(Xt), y.min() / 3, 3 * y.max())
        return prediction, model, scaler


    def validation_predictions(cutoff, feature_set, b, alpha=None):
        features = feature_frame(TRAIN_IDS, cutoff)
        rows = []
        columns = design_columns(feature_set)
        for held_id in TRAIN_IDS:
            tr = features.loc[features.battery_id.ne(held_id)].reset_index(drop=True)
            te = features.loc[features.battery_id.eq(held_id)].reset_index(drop=True)
            a, _, _ = fit_predict_amplitude(tr, te, columns, b, alpha)
            actual = DATA.loc[(DATA.battery_id.eq(held_id)) & DATA.cycle.gt(cutoff)].sort_values("cycle")
            pred = te.SOH_cutoff.iloc[0] - a[0] * (actual.cycle.to_numpy() - cutoff) ** b
            for cycle, yt, yp in zip(actual.cycle, actual.SOH_smooth, pred):
                rows.append({"battery_id": held_id, "cutoff": cutoff, "cycle": cycle,
                             "actual_SOH": yt, "predicted_SOH": yp})
        return pd.DataFrame(rows)


    def metrics(pred):
        y, yp = pred.actual_SOH, pred.predicted_SOH
        return {"MAE": mean_absolute_error(y, yp), "RMSE": mean_squared_error(y, yp) ** .5,
                "R2": r2_score(y, yp)}


    def select_model(cutoff, feature_set):
        candidates = []
        alphas = ALPHA_GRID if feature_set in ["all_plus_strategy", "P_rho_strategy"] else [None]
        # 固定幂指数，仅选择特征和正则项。


        for b in [GLOBAL_B]:
            for alpha in alphas:
                pred = validation_predictions(cutoff, feature_set, b, alpha)
                candidates.append({"b": b, "alpha": alpha, **metrics(pred)})
        table = pd.DataFrame(candidates).sort_values(["RMSE", "MAE"])
        best = table.iloc[0]
        alpha = None if pd.isna(best.alpha) else float(best.alpha)
        pred = validation_predictions(cutoff, feature_set, float(best.b), alpha)
        return best.to_dict(), pred, table


    # 一、早期窗口比较
    window_rows, window_predictions = [], []
    best_by_window = {}
    for cutoff in [50, 100, 150]:
        best, pred, tuning = select_model(cutoff, "capacity_IR_time")
        best_by_window[cutoff] = best
        window_rows.append({"cutoff": cutoff, "train_cycles": f"1-{cutoff}",
                            "prediction_cycles": f"{cutoff+1}-200", **best})
        pred["model"] = "capacity_IR_time"
        window_predictions.append(pred)
        tuning.to_csv(OUT / f"tuning_window_{cutoff}.csv", index=False)
    pd.DataFrame(window_rows).to_csv(OUT / "early_window_comparison.csv", index=False)
    pd.concat(window_predictions).to_csv(OUT / "early_window_cv_predictions.csv", index=False)

    # 二、特征消融
    ablation_rows, ablation_predictions = [], []
    best_models = {}
    for feature_set in ["capacity", "capacity_IR", "capacity_IR_time", "P_plus_rho",
                        "all_plus_strategy", "P_rho_strategy"]:
        best, pred, tuning = select_model(150, feature_set)
        best_models[feature_set] = best
        ablation_rows.append({"feature_set": feature_set, **best})
        pred["model"] = feature_set
        ablation_predictions.append(pred)
        tuning.to_csv(OUT / f"tuning_{feature_set}.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(OUT / "feature_ablation.csv", index=False)
    pd.concat(ablation_predictions).to_csv(OUT / "feature_ablation_cv_predictions.csv", index=False)

    # 选择留一交叉验证误差最小模型。
    ablation = pd.DataFrame(ablation_rows).sort_values(["RMSE", "MAE"])
    chosen_set = str(ablation.iloc[0].feature_set)
    chosen_b = float(ablation.iloc[0].b)
    chosen_alpha = None if pd.isna(ablation.iloc[0].alpha) else float(ablation.iloc[0].alpha)
    train_features = feature_frame(TRAIN_IDS, 150)
    test_features = feature_frame(TEST_IDS, 150)
    columns = design_columns(chosen_set)
    a_test, final_model, final_scaler = fit_predict_amplitude(
        train_features, test_features, columns, chosen_b, chosen_alpha
    )

    # 自助法估计预测不确定性。


    rng = np.random.default_rng(20260814)
    bootstrap_a = []
    for _ in range(2000):
        sampled = train_features.iloc[rng.integers(0, len(train_features), len(train_features))]
        a_draw, _, _ = fit_predict_amplitude(sampled, test_features, columns, chosen_b, chosen_alpha)
        bootstrap_a.append(a_draw)
    bootstrap_a = np.asarray(bootstrap_a)

    # 归一化正系数得到综合权重。

    coefs = final_model.coef_.copy()
    weight_rows = []
    if chosen_alpha is None:
        positive_sum = coefs.sum()
        weights = coefs / positive_sum if positive_sum > 0 else np.repeat(1 / len(coefs), len(coefs))
        weight_rows = [{"feature": c, "standardized_coefficient": v, "P_weight": w}
                       for c, v, w in zip(columns, coefs, weights)]
    else:
        weight_rows = [{"feature": c, "standardized_coefficient": v, "P_weight": np.nan}
                       for c, v in zip(columns, coefs)]
    pd.DataFrame(weight_rows).to_csv(OUT / "final_model_coefficients.csv", index=False)

    # 预测未来健康状态和80%寿命。
    prediction_rows, life_rows = [], []
    for test_position, ((_, feat), a) in enumerate(zip(test_features.iterrows(), a_test)):
        bid = int(feat.battery_id)
        for cycle in range(151, 201):
            draw_soh = feat.SOH_cutoff - bootstrap_a[:, test_position] * (cycle - 150) ** chosen_b
            prediction_rows.append({"battery_id": bid, "policy": feat.policy, "cycle": cycle,
                                    "predicted_SOH_smooth": feat.SOH_cutoff - a * (cycle - 150) ** chosen_b,
                                    "bootstrap_CI_low": np.quantile(draw_soh, .025),
                                    "bootstrap_CI_high": np.quantile(draw_soh, .975)})
        remaining = max(float(feat.SOH_cutoff - .8), 0)
        life = 150 + (remaining / a) ** (1 / chosen_b) if a > 0 else np.inf
        life_draws = 150 + (remaining / bootstrap_a[:, test_position]) ** (1 / chosen_b)
        life_rows.append({"battery_id": bid, "policy": feat.policy, "SOH_150": feat.SOH_cutoff,
                          "predicted_a": a, "power_b": chosen_b,
                          "predicted_cycle_at_80pct_SOH": life,
                          "bootstrap_lifetime_CI_low": np.quantile(life_draws, .025),
                          "bootstrap_lifetime_CI_high": np.quantile(life_draws, .975)})
    predictions = pd.DataFrame(prediction_rows)
    lifetimes = pd.DataFrame(life_rows)
    predictions.to_csv(OUT / "test_batteries_SOH_151_200.csv", index=False)
    lifetimes.to_csv(OUT / "test_batteries_predicted_lifetime.csv", index=False)
    pd.concat([train_features.assign(split="train"), test_features.assign(split="test")]).to_csv(
        OUT / "features_cutoff150.csv", index=False
    )

    # 逐电池验证与相关诊断。
    chosen_cv = pd.concat(ablation_predictions)
    chosen_cv = chosen_cv.loc[chosen_cv.model.eq(chosen_set)]
    per_battery = chosen_cv.groupby("battery_id").apply(
        lambda g: pd.Series(metrics(g)), include_groups=False
    ).reset_index()
    per_battery.to_csv(OUT / "validation_metrics_by_battery.csv", index=False)
    future_a = np.asarray([target_amplitude(i, 150, chosen_b) for i in TRAIN_IDS])
    proxy = train_features[["battery_id", "rho_early", "dQ", "dIR", "dt"]].copy()
    proxy["fitted_future_amplitude_a"] = future_a
    proxy.to_csv(OUT / "rho_proxy_and_future_amplitude.csv", index=False)
    proxy.corr(numeric_only=True, method="spearman").to_csv(OUT / "proxy_spearman_matrix.csv")

    # 三、绘图
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharex=True, sharey=True, constrained_layout=True)
    for ax, bid in zip(axes.flat, TEST_IDS):
        observed = DATA.loc[DATA.battery_id.eq(bid)].sort_values("cycle")
        forecast = predictions.loc[predictions.battery_id.eq(bid)]
        ax.plot(observed.cycle, observed.SOH_smooth, color="#4C78A8", lw=1.5, label="Observed 1-150")
        ax.plot(forecast.cycle, forecast.predicted_SOH_smooth, color="#E45756", lw=1.7,
                ls="--", label="Predicted 151-200")
        ax.fill_between(forecast.cycle, forecast.bootstrap_CI_low, forecast.bootstrap_CI_high,
                        color="#E45756", alpha=.16, linewidth=0, label="95% bootstrap CI")
        ax.axvline(150, color="gray", lw=.8, ls=":")
        ax.axhline(.8, color="black", lw=.7, alpha=.5)
        ax.set_title(f"Battery {bid}")
        ax.grid(alpha=.2)
    for ax in axes[-1]: ax.set_xlabel("Cycle")
    for ax in axes[:, 0]: ax.set_ylabel("SOH_smooth")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Nine test batteries: power-law forecast ({chosen_set}, b={chosen_b:.2f})")
    fig.savefig(OUT / "test_batteries_forecast.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    wc = pd.DataFrame(window_rows)
    axes[0].plot(wc.cutoff, wc.MAE, "o-", label="平均绝对误差 MAE")
    axes[0].plot(wc.cutoff, wc.RMSE, "s-", label="均方根误差 RMSE")
    axes[0].set_xlabel("早期循环截断点 N", fontfamily=ZH_FONT)
    axes[0].set_ylabel("SOH预测误差", fontfamily=ZH_FONT)
    left_legend = axes[0].legend()
    for item in left_legend.get_texts():
        item.set_fontfamily(ZH_FONT)
    axes[0].grid(alpha=.25)
    ab = pd.DataFrame(ablation_rows)
    axes[1].bar(np.arange(len(ab)), ab.RMSE, color="#4C78A8")
    axes[1].set_xticks(np.arange(len(ab)), ["Q", "Q+IR", "P: Q+IR+t", "P+rho",
                                                "P+strategy", "P+rho+strategy"], rotation=25)
    axes[1].set_ylabel("留一交叉验证均方根误差 LOOCV-RMSE", fontfamily=ZH_FONT)
    axes[1].grid(axis="y", alpha=.25)
    fig.savefig(OUT / "validation_and_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    metadata = {"chosen_feature_set": chosen_set, "chosen_b": chosen_b,
                "chosen_alpha": chosen_alpha, "training_batteries": len(TRAIN_IDS),
                "test_batteries": len(TEST_IDS), "selection": "minimum battery-LOOCV RMSE"}
    (OUT / "model_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Chosen model:", metadata)
    print("\nWindow comparison:\n", pd.DataFrame(window_rows).to_string(index=False))
    print("\nFeature ablation:\n", pd.DataFrame(ablation_rows).to_string(index=False))
    print("\nTest lifetime predictions:\n", lifetimes.to_string(index=False))


def run_plot_3_1() -> None:
    """问题三：绘制预测验证。"""

    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd


    ROOT = Path(__file__).resolve().parents[1]
    INPUT = ROOT / "q3_results" / "feature_ablation_cv_predictions.csv"
    OUTPUT = ROOT / "q3_results" / "validation_40_batteries_predicted_vs_actual.png"
    MODEL = "P_rho_strategy"

    data = pd.read_csv(INPUT)
    data = data.loc[data["model"].eq(MODEL)].sort_values(["battery_id", "cycle"])

    if data["battery_id"].nunique() != 40 or len(data) != 40 * 50:
        raise ValueError("Expected 40 batteries with 50 validation cycles each")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(5, 8, figsize=(22, 15), sharex=True, sharey=True)
    ids = sorted(data["battery_id"].unique())

    for ax, battery_id in zip(axes.flat, ids):
        group = data.loc[data["battery_id"].eq(battery_id)]
        actual = group["actual_SOH"].to_numpy()
        predicted = group["predicted_SOH"].to_numpy()
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))

        ax.plot(
            group["cycle"], predicted,
            color="#2F6FB0", linewidth=1.7, label="Predicted curve", zorder=2,
        )
        ax.scatter(
            group["cycle"], actual,
            color="#E45756", s=12, alpha=0.70, edgecolors="none",
            label="Observed points", zorder=3,
        )
        ax.set_title(f"Battery {battery_id}  RMSE={rmse:.4f}", fontsize=9)
        ax.grid(alpha=0.20, linestyle="--")
        ax.set_xlim(149, 202)

    for ax in axes[-1, :]:
        ax.set_xlabel("Cycle")
    for ax in axes[:, 0]:
        ax.set_ylabel("SOH_smooth")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.967))
    fig.suptitle(
        "Cycles 151–200: leave-one-battery-out prediction versus observation "
        "(P + rho + charging strategy)",
        fontsize=16, weight="bold", y=0.993,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Created {OUTPUT}")


def run_problem_4_1() -> None:
    """问题四：优化充电策略。"""
    from pathlib import Path
    import json

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    from scipy.spatial import Delaunay
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    ROOT = Path(__file__).resolve().parents[1]
    OUT = ROOT / "q4_results"
    OUT.mkdir(exist_ok=True)
    RNG = np.random.default_rng(20260815)

    summary = pd.read_csv(ROOT / "csv/battery_summary.csv")
    initial_policy_order = summary["policy"].drop_duplicates().tolist()
    summary["C1"] = summary.C1.fillna(summary.C2)
    summary["q"] = summary.Q1 / 100
    summary["S_new"] = summary.policy.str.contains("NEWSTRUCTURE").astype(int)
    summary["t1"] = 60 * summary.q / summary.C1
    summary["t2"] = 60 * (.8 - summary.q) / summary.C2

    rho = pd.read_csv(ROOT / "csv/dSOH_49_batteries_window130_150.csv")
    # 相关系数已为正值。
    dat = summary.merge(rho[["battery_id", "rho"]], on="battery_id", validate="one_to_one")
    dat["D"] = dat.rho

    def robust_fit(y, cols):
        return sm.OLS(y, sm.add_constant(dat[cols], has_constant="add")).fit(cov_type="HC3")

    time_cols = ["t1", "t2", "S_new"]
    degA_cols = ["C1", "q", "C2", "S_new"]
    dat["E_low"] = dat.C1 * dat.q
    dat["E_high"] = dat.C2 * (.8 - dat.q)
    degB_cols = ["E_low", "E_high", "S_new"]
    fit_T = robust_fit(dat.mean_chargetime, time_cols)
    fit_A = robust_fit(dat.D, degA_cols)
    fit_B = robust_fit(dat.D, degB_cols)

    # 留一策略验证。
    lop_rows = []
    for held_policy in sorted(dat.policy.unique()):
        tr = dat.loc[dat.policy.ne(held_policy)]
        te = dat.loc[dat.policy.eq(held_policy)]
        mt = sm.OLS(tr.mean_chargetime, sm.add_constant(tr[time_cols], has_constant="add")).fit()
        md = sm.OLS(tr.D, sm.add_constant(tr[degA_cols], has_constant="add")).fit()
        pt = mt.predict(sm.add_constant(te[time_cols], has_constant="add"))
        pd_ = md.predict(sm.add_constant(te[degA_cols], has_constant="add"))
        lop_rows.append({"policy": held_policy, "n": len(te),
                         "T_observed": te.mean_chargetime.mean(), "T_predicted": pt.mean(),
                         "D_observed": te.D.mean(), "D_predicted": pd_.mean()})
    lop = pd.DataFrame(lop_rows)
    lop.to_csv(OUT / "leave_one_policy_out_predictions.csv", index=False)
    lop_metrics = pd.DataFrame([
        {"target":"T_min", "MAE":mean_absolute_error(lop.T_observed,lop.T_predicted),
         "RMSE":mean_squared_error(lop.T_observed,lop.T_predicted)**.5},
        {"target":"D", "MAE":mean_absolute_error(lop.D_observed,lop.D_predicted),
         "RMSE":mean_squared_error(lop.D_observed,lop.D_predicted)**.5},
        {"target":"D_x1e5", "MAE":1e5*mean_absolute_error(lop.D_observed,lop.D_predicted),
         "RMSE":1e5*mean_squared_error(lop.D_observed,lop.D_predicted)**.5}])
    lop_metrics.to_csv(OUT / "leave_one_policy_out_metrics.csv", index=False)

    def coef_table(model, scale=1):
        ci = model.conf_int()
        return pd.DataFrame({"term": model.params.index, "coefficient": model.params.values*scale,
                             "HC3_se": model.bse.values*scale, "p_value": model.pvalues.values,
                             "CI_low": ci[0].values*scale, "CI_high": ci[1].values*scale})

    coef_table(fit_T).to_csv(OUT / "charging_time_model.csv", index=False)
    coef_table(fit_A, 1e5).to_csv(OUT / "degradation_model_A_rho_x1e5.csv", index=False)
    coef_table(fit_B, 1e5).to_csv(OUT / "degradation_model_B_rho_x1e5.csv", index=False)

    # 关联早期衰减与未来幅度。
    proxy = pd.read_csv(ROOT / "q3_results/rho_proxy_and_future_amplitude.csv")
    link = dat[["battery_id", "D"]].merge(proxy[["battery_id", "fitted_future_amplitude_a"]], on="battery_id")
    link_fit = sm.OLS(link.fitted_future_amplitude_a, sm.add_constant(link[["D"]])).fit(cov_type="HC3")
    coef_table(link_fit).to_csv(OUT / "D_to_future_amplitude.csv", index=False)

    feat = pd.read_csv(ROOT / "q3_results/features_cutoff150.csv")
    feat_train = feat.loc[feat.split.eq("train"), ["battery_id", "SOH_cutoff"]]
    soh_link = link.merge(feat_train, on="battery_id")
    soh_fit = LinearRegression().fit(soh_link[["D"]], soh_link.SOH_cutoff)
    b = json.loads((ROOT / "q3_results/model_metadata.json").read_text())["chosen_b"]

    def predictions(frame, modelA=True):
        z = frame.copy()
        z["t1"] = 60*z.q/z.C1
        z["t2"] = 60*(.8-z.q)/z.C2
        z["E_low"] = z.C1*z.q
        z["E_high"] = z.C2*(.8-z.q)
        z["T"] = fit_T.predict(sm.add_constant(z[time_cols], has_constant="add"))
        m, cols = (fit_A, degA_cols) if modelA else (fit_B, degB_cols)
        z["D"] = m.predict(sm.add_constant(z[cols], has_constant="add"))
        a = link_fit.predict(sm.add_constant(z[["D"]], has_constant="add"))
        soh150 = soh_fit.predict(z[["D"]])
        z["a"] = np.maximum(a, 1e-10)
        z["SOH150"] = soh150
        z["L80"] = 150 + (np.maximum(soh150-.8, 0)/z.a)**(1/b)
        return z

    policies = (dat.groupby(["policy", "C1", "q", "C2", "S_new"], as_index=False)
                .agg(T_observed=("mean_chargetime", "mean"), D_observed=("D", "mean"), n=("battery_id", "size")))
    predictions(policies).to_csv(OUT / "observed_policy_comparison.csv", index=False)

    # 在已观测策略凸包内搜索。
    newp = policies.loc[policies.S_new.eq(1), ["C1", "q", "C2"]].drop_duplicates()
    pts = newp.to_numpy()
    grid = pd.MultiIndex.from_product([
        np.round(np.arange(pts[:,0].min(), pts[:,0].max()+.001, .05), 2),
        np.round(np.arange(pts[:,1].min(), pts[:,1].max()+.0001, .01), 2),
        np.round(np.arange(pts[:,2].min(), pts[:,2].max()+.001, .05), 2)],
        names=["C1", "q", "C2"]).to_frame(index=False)
    inside = Delaunay(pts, qhull_options="QJ").find_simplex(grid.to_numpy()) >= 0
    grid = grid.loc[inside & grid.C1.ge(grid.C2)].assign(S_new=1).reset_index(drop=True)

    def pareto(frame):
        s = frame.sort_values(["T", "D"]).copy()
        return s.loc[s.D.lt(s.D.cummin().shift(fill_value=np.inf))].reset_index(drop=True)

    def knee(front):
        f = front.copy()
        if len(f) == 1:
            return 0
        tn = (f["T"]-f["T"].min())/(f["T"].max()-f["T"].min())
        dn = (f.D-f.D.min())/(f.D.max()-f.D.min())
        if len(f) == 2:
            return int(np.argmin(np.sqrt(tn**2+dn**2)))
        a0 = np.array([tn.iloc[0], dn.iloc[0]]); b0 = np.array([tn.iloc[-1], dn.iloc[-1]])
        xy = np.c_[tn, dn]
        direction = b0-a0
        dist = np.abs(direction[0]*(xy[:,1]-a0[1])-direction[1]*(xy[:,0]-a0[0]))/np.linalg.norm(direction)
        return int(np.argmax(dist))

    # 基于实测策略构造帕累托前沿。
    emp = policies.rename(columns={"T_observed":"T", "D_observed":"D"}).copy()
    emp_front = pareto(emp)
    emp_front["is_empirical_knee"] = False
    if len(emp_front) > 2:
        emp_front.loc[knee(emp_front), "is_empirical_knee"] = True
    emp_front.to_csv(OUT / "observed_policy_pareto.csv", index=False)

    # 策略内自助法。
    N_EMP_BOOT = 5000
    emp_boot_rows, membership = [], []
    for draw_id in range(N_EMP_BOOT):
        draw_rows=[]
        for policy, g in dat.groupby("policy"):
            bg=g.iloc[RNG.integers(0,len(g),len(g))]
            first=g.iloc[0]
            draw_rows.append({"policy":policy,"C1":first.C1,"q":first.q,"C2":first.C2,
                              "S_new":first.S_new,"T":bg.mean_chargetime.mean(),"D":bg.D.mean()})
        ep=pd.DataFrame(draw_rows)
        ef=pareto(ep)
        selected=ef.iloc[knee(ef)]
        emp_boot_rows.extend([{ "draw":draw_id,"policy":r.policy,"T":r.T,"D":r.D,
                                "is_pareto":r.policy in set(ef.policy),
                                "is_knee":r.policy==selected.policy} for r in ep.itertuples()])
    emp_boot=pd.DataFrame(emp_boot_rows)
    emp_stability=(emp_boot.groupby("policy",as_index=False)
                   .agg(p_pareto=("is_pareto","mean"),p_knee=("is_knee","mean")))
    emp_stability.to_csv(OUT/"empirical_policy_bootstrap_stability.csv",index=False)

    rec="5C_67PER_4C_NEWSTRUCTURE"
    fast="5_3C_54PER_4C_NEWSTRUCTURE"
    low="4_8C_80PER_4_8C_NEWSTRUCTURE"
    wide=emp_boot.loc[emp_boot.policy.isin([rec,fast,low])].pivot(index="draw",columns="policy",values=["T","D"])
    contrasts=pd.DataFrame({
        "delta_T_rec_minus_fast":wide["T",rec]-wide["T",fast],
        "delta_D_rec_minus_fast":wide["D",rec]-wide["D",fast],
        "delta_T_rec_minus_lowD":wide["T",rec]-wide["T",low],
        "delta_D_rec_minus_lowD":wide["D",rec]-wide["D",low]})
    contrast_summary=pd.DataFrame({"estimate":contrasts.mean(),"CI_low":contrasts.quantile(.025),
                                   "CI_high":contrasts.quantile(.975),
                                   "P_gt_0":contrasts.gt(0).mean()}).rename_axis("contrast").reset_index()
    contrast_summary.to_csv(OUT/"empirical_recommendation_contrasts.csv",index=False)

    results = {}
    for label, useA in [("A", True), ("B", False)]:
        cand = predictions(grid, useA)
        front = pareto(cand)
        ki = knee(front)
        front["is_knee"] = False
        front.loc[ki, "is_knee"] = True
        cand.to_csv(OUT / f"grid_candidates_model_{label}.csv", index=False)
        front.to_csv(OUT / f"pareto_front_model_{label}.csv", index=False)
        results[label] = front.loc[ki].to_dict()

    # 权重敏感性分析。
    cand = predictions(grid, True)
    tn = (cand["T"]-cand["T"].min())/(cand["T"].max()-cand["T"].min())
    dn = (cand.D-cand.D.min())/(cand.D.max()-cand.D.min())
    rows=[]
    for lam in np.linspace(0,1,11):
        j = lam*tn+(1-lam)*dn; row=cand.loc[j.idxmin()].copy()
        rows.append({"lambda":lam, **row.to_dict(), "J":j.min()})
    pd.DataFrame(rows).to_csv(OUT / "lambda_sensitivity.csv", index=False)

    # 自助法重拟合并优化。
    boots=[]
    for _ in range(1000):
        # 分策略重采样。
        bd = pd.concat([g.iloc[RNG.integers(0, len(g), len(g))]
                        for _, g in dat.groupby("policy")], ignore_index=True)
        mt = sm.OLS(bd.mean_chargetime, sm.add_constant(bd[time_cols],has_constant="add")).fit()
        md = sm.OLS(bd.D, sm.add_constant(bd[degA_cols],has_constant="add")).fit()
        bl = link.iloc[RNG.integers(0,len(link),len(link))]
        ml = sm.OLS(bl.fitted_future_amplitude_a,sm.add_constant(bl[["D"]],has_constant="add")).fit()
        draw = cand.copy()
        draw["T"] = mt.predict(sm.add_constant(draw[time_cols],has_constant="add"))
        draw["D"] = md.predict(sm.add_constant(draw[degA_cols],has_constant="add"))
        draw_front = pareto(draw)
        selected = draw_front.iloc[knee(draw_front)]
        T=float(selected["T"]); D=float(selected["D"])
        aa=max(float(ml.predict(pd.DataFrame({"const":[1.],"D":[D]})).iloc[0]),1e-10)
        ss=float(soh_fit.predict(pd.DataFrame({"D":[D]}))[0])
        boots.append((selected.C1,selected.q,selected.C2,T,D,150+(max(ss-.8,0)/aa)**(1/b)))
    boot=pd.DataFrame(boots,columns=["C1","q","C2","T","D","L80"])
    boot.describe(percentiles=[.025,.5,.975]).to_csv(OUT / "recommended_uncertainty.csv")
    boot.value_counts(["C1","q","C2"]).rename("count").reset_index().to_csv(
        OUT / "bootstrap_strategy_frequencies.csv", index=False)

    # 绘制实测帕累托前沿。
    plot_emp=emp.set_index("policy").loc[initial_policy_order].reset_index()
    plot_emp["code"]=[f"P{i+1}" for i in range(len(plot_emp))]
    plot_emp[["code","policy","C1","q","C2"]].to_csv(OUT/"empirical_figure_policy_mapping.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,5.6))
    ax.scatter(plot_emp["T"],plot_emp.D*1e5,s=48,color="#4C78A8",label="observed policies")
    for r in plot_emp.itertuples(): ax.annotate(r.code,(r.T,r.D*1e5),xytext=(4,4),textcoords="offset points",fontsize=8)
    ef=emp_front.sort_values("T"); ax.plot(ef["T"],ef.D*1e5,"o-",color="#F58518",lw=2,label="empirical Pareto front")
    marks=[(rec,"*",180,"preferred compromise"),(fast,"^",95,"fastest"),(low,"s",85,"lowest degradation")]
    for pol,mk,size,label in marks:
        r=emp.loc[emp.policy.eq(pol)].iloc[0]
        ax.scatter(r["T"],r.D*1e5,marker=mk,s=size,edgecolor="black",linewidth=.8,label=label,zorder=5)
    ax.set(xlabel="Observed mean charge time (min)",ylabel=r"Observed degradation $D\times10^5$",
           title="Observed charging policies: Pareto frontier and compromise candidate")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT/"empirical_policy_pareto.png",dpi=240); plt.close(fig)

    # 绘制连续模型帕累托前沿。
    front=pd.read_csv(OUT/"pareto_front_model_A.csv"); allc=predictions(grid,True)
    fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(allc["T"],allc.D*1e5,s=5,alpha=.12,label="feasible grid")
    ax.plot(front["T"],front.D*1e5,"o-",ms=3,label="Pareto front")
    k=front.loc[front.is_knee.astype(bool)].iloc[0]; ax.scatter(k["T"],k.D*1e5,s=100,marker="*",label="knee")
    ax.set(xlabel="Predicted charge time (min)",ylabel=r"Degradation $D\times10^5$",title="Time–degradation Pareto frontier")
    ax.legend(); fig.tight_layout()
    fig.savefig(OUT/"continuous_model_pareto_auxiliary.png",dpi=220)
    # 保留旧文件名。
    fig.savefig(OUT/"pareto_front.png",dpi=220)
    plt.close(fig)

    metrics = {"time_R2":fit_T.rsquared,"time_RMSE":float(np.sqrt(np.mean(fit_T.resid**2))),
               "model_A_R2":fit_A.rsquared,"model_B_R2":fit_B.rsquared,
               "LOPOCV_T_MAE":lop_metrics.loc[lop_metrics.target.eq("T_min"),"MAE"].iloc[0],
               "LOPOCV_T_RMSE":lop_metrics.loc[lop_metrics.target.eq("T_min"),"RMSE"].iloc[0],
               "LOPOCV_D_MAE":lop_metrics.loc[lop_metrics.target.eq("D"),"MAE"].iloc[0],
               "LOPOCV_D_RMSE":lop_metrics.loc[lop_metrics.target.eq("D"),"RMSE"].iloc[0],
               "D_to_a_R2":link_fit.rsquared,"power_b":b,"grid_size":len(grid),"recommendations":results}
    (OUT/"summary.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
    print(json.dumps(metrics,ensure_ascii=False,indent=2))


def run_plot_4_1() -> None:
    """问题四：绘制帕累托放大图。"""
    from pathlib import Path

    import matplotlib.pyplot as plt
    import pandas as pd

    ROOT = Path(__file__).resolve().parents[1]
    OUT = ROOT / "q4_results"

    policies = pd.read_csv(OUT / "observed_policy_comparison.csv").rename(
        columns={"T_observed": "T", "D_observed": "D"})
    front = pd.read_csv(OUT / "observed_policy_pareto.csv")
    mapping = pd.read_csv(OUT / "empirical_figure_policy_mapping.csv")[["code", "policy"]]
    policies = policies.merge(mapping, on="policy", validate="one_to_one")

    rec = "5C_67PER_4C_NEWSTRUCTURE"
    fast = "5_3C_54PER_4C_NEWSTRUCTURE"
    low = "4_8C_80PER_4_8C_NEWSTRUCTURE"

    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    ax.scatter(policies["T"], policies.D * 1e5, s=65, color="#4C78A8",
               label="observed policies", zorder=2)
    for r in policies.itertuples():
        ax.annotate(r.code, (r.T, r.D * 1e5), xytext=(6, 6),
                    textcoords="offset points", fontsize=10)

    front = front.sort_values("T")
    ax.plot(front["T"], front.D * 1e5, "o-", color="#F58518", lw=2.5,
            ms=5, label="empirical Pareto front", zorder=3)

    # 用同心标记区分重合点。

    for policy, marker, size, label, face in [
        (rec, "*", 320, "preferred compromise", "#4C78A8"),
        (fast, "^", 105, "fastest", "none"),
        (low, "s", 110, "lowest degradation", "#2CA02C"),
    ]:
        r = policies.loc[policies.policy.eq(policy)].iloc[0]
        ax.scatter(r["T"], r.D * 1e5, marker=marker, s=size, facecolor=face,
                   edgecolor="black", linewidth=1.2, label=label, zorder=6)

    ax.set_xlim(10.10, 11.22)
    ax.set_ylim(1.78, 2.65)
    ax.set_xlabel("Observed mean charge time (min)")
    ax.set_ylabel(r"Observed degradation $D\times10^5$")
    ax.set_title("Enlarged lower-left region of empirical Pareto frontier")
    ax.grid(alpha=.2)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "empirical_policy_pareto_zoom.png", dpi=260)
    plt.close(fig)
    print(OUT / "empirical_policy_pareto_zoom.png")


def run_plot_4_2() -> None:
    """问题四：绘制自助法稳定性。"""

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
        ax.set_title(
            "实测 Pareto 候选的 Bootstrap 选择稳定性",
            fontfamily=ZH_FONT, fontsize=16, pad=14,
        )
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


def run_plot_all() -> None:
    """生成中文图集。"""

    import re
    import shutil
    import os
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import pandas as pd
    from matplotlib.figure import Figure
    from matplotlib.text import Text
    from matplotlib.axes import Axes

    PYTHON_DIR = Path(__file__).resolve().parent
    ROOT = PYTHON_DIR.parent
    OUT = ROOT / "Chinese_pic"
    OUT.mkdir(exist_ok=True)

    ZH_FONT = "Droid Sans Fallback"
    for font_path in (
        Path("/mnt/c/Windows/Fonts/simhei.ttf"),
        Path("/mnt/c/Windows/Fonts/msyh.ttc"),
    ):
        if font_path.exists():
            font_manager.fontManager.addfont(font_path)
            ZH_FONT = font_manager.FontProperties(fname=font_path).get_name()
            break

    EXACT = {
        "Cycle": "循环次数", "Battery ID": "电池编号", "Battery": "电池",
        "Charging policy": "充电策略", "Policy": "策略", "Observed points": "实测点",
        "Predicted curve": "预测曲线", "Overall linear fit": "总体线性拟合",
        "Mean charging time": "平均充电时间（分钟）", "Mean charge time": "平均充电时间（分钟）",
        "Observed mean charge time (min)": "实测平均充电时间（分钟）",
        "Predicted charge time (min)": "预测充电时间（分钟）",
        "Mean SOH_smooth": "平均平滑健康状态", "SOH_smooth": "平滑后SOH",
        "MAE": "平均绝对误差", "RMSE": "均方根误差", "LOOCV RMSE": "留一交叉验证均方根误差",
        "Observed 1-150": "第1–150循环实测值", "Predicted 151-200": "第151–200循环预测值",
        "95% bootstrap CI": "95% Bootstrap置信区间", "observed policies": "实测策略",
        "empirical Pareto front": "实证Pareto前沿", "feasible grid": "可行解网格",
        "Pareto front": "Pareto前沿", "knee": "膝点",
        "fastest observed": "实测最快策略", "minimum degradation": "最低衰减策略",
        "recommended compromise": "推荐折中策略", "model-based knee": "模型膝点",
        "preferred compromise": "首选折中方案", "fastest": "最快策略",
        "lowest degradation": "最低衰减策略",
        r"Observed degradation $D\times10^5$": "实测衰减 D×10⁵",
        r"Degradation $D\times10^5$": "衰减 D×10⁵",
        "Degradation metric 10⁵ρ": "衰减指标10⁵ρ",
        "Policy (ordered by mean degradation)": "充电策略（按平均衰减排序）",
        "Charging-time trajectories of 49 batteries\nblue: raw values; red: centered 15-cycle rolling median":
            "49块电池的充电时间变化轨迹\n蓝色：原始值；红色：居中15循环滚动中位数",
        "Low-SOC exposure": "低SOC区间暴露", "High-SOC exposure": "高SOC区间暴露",
        "Cycles 151–200: leave-one-battery-out prediction versus observation (P + rho + charging strategy)":
            "第151–200循环：逐电池留一法预测值与实测值对比（P + ρ + 充电策略）",
    }

    REPLACEMENTS = [
        ("Mean Charging Time by Battery", "各电池平均充电时间"),
        ("Mean Charging Time by Policy", "各策略平均充电时间"),
        ("Error bars: SEM (standard error of the mean)", "误差棒:均值标准误差SEM"),
        ("error bars: SEM", "误差棒:均值标准误差SEM"),
        ("Charging time", "充电时间"), ("charging time", "充电时间"),
        ("panel-specific y scale", "各子图纵轴独立缩放"),
        ("Curves of 49 Batteries by Policy", "49块电池按策略分组曲线"),
        ("Curves", "曲线"), ("Mean", "平均"),
        ("Battery 1 and Curves Below 0.99 Removed", "已移除电池1及低于0.99的曲线"),
        ("9 Policies", "9种策略"), ("49 Batteries", "49块电池"),
        ("Only Batteries with 200 Cycles", "仅含完成200次循环的电池"),
        ("Cycle 0-150", "第0–150循环"), ("Cycle 21-150", "第21–150循环"),
        ("Cycle 21-200", "第21–200循环"),
        ("Validation batteries", "验证集电池"), ("test batteries", "测试集电池"),
        ("Nine test batteries", "9块测试电池"), ("power-law forecast", "幂律预测"),
        ("Predicted vs. actual", "预测值与实测值"), ("Predicted", "预测"), ("Actual", "实测"),
        ("Effect of early-data length", "早期数据长度的影响"),
        ("Early-cycle cutoff N", "早期循环截止点 N"), ("SOH error", "健康状态误差"),
        ("Feature ablation at N=150", "N=150时的特征消融"),
        ("Standardized coefficient", "标准化系数"), ("HC3 95% CI", "HC3 95%置信区间"),
        ("Standardized SOC-interval effects", "标准化SOC区间效应"),
        ("Dunn pairwise comparisons with Holm adjustment", "经Holm校正的Dunn两两比较"),
        ("Cell value: Holm-adjusted p", "单元格数值：Holm校正后的p值"),
        ("Policy comparison", "策略比较"), ("ordered by mean degradation", "按平均衰减排序"),
        ("Observed degradation", "实测衰减"), ("Degradation", "衰减"),
        ("Observed charging policies", "实测充电策略"),
        ("Pareto frontier and compromise candidate", "Pareto前沿与折中候选方案"),
        ("Time–degradation Pareto frontier", "时间–衰减Pareto前沿"),
        ("Enlarged lower-left region of empirical Pareto frontier", "实证Pareto前沿左下区域放大图"),
        ("empirical Pareto frontier", "实证Pareto前沿"),
        ("rho vs. slope", "ρ与斜率的关系"), ("Battery rho", "电池ρ"),
        ("cycles", "循环"), ("mean definition", "均值定义"), ("slope per cycle", "每循环斜率"),
        ("Observed", "实测"), ("Policy", "策略"),
    ]

    def zh(value):
        if not isinstance(value, str) or not value:
            return value
        if value in EXACT:
            return EXACT[value]
        s = value
        s = re.sub(r"Battery\s+(\d+)", r"电池\1", s)
        for a, b in REPLACEMENTS:
            s = s.replace(a, b)
        s = re.sub(
            r"Nine 测试集电池: 幂律预测 \(P_rho_strategy, b=([0-9.]+)\)",
            r"9块测试电池：幂律预测（P、ρ及充电策略，b=\1）", s,
        )
        return s

    _set_text = Text.set_text
    def set_text(self, s):
        return _set_text(self, zh(s))
    Text.set_text = set_text

    # 去除整图标题。
    _axes_set_title = Axes.set_title
    def _keep_axes_title(self, label, *args, **kwargs):
        return _axes_set_title(self, zh(label), *args, **kwargs)
    Axes.set_title = _keep_axes_title

    def _no_suptitle(self, t, **kwargs):
        if getattr(self, "_suptitle", None) is not None:
            self._suptitle.set_text("")
        return getattr(self, "_suptitle", None)
    Figure.suptitle = _no_suptitle

    _fig_savefig = Figure.savefig
    def savefig(self, fname, *args, **kwargs):
        target = OUT / Path(str(fname)).name
        if target.suffix.lower() != ".png":
            return None
        for item in self.findobj(match=Text):
            # 中文用黑体，英文用无衬线体。
            if re.search(r"[\u3400-\u9fff]", item.get_text()):
                item.set_fontfamily([ZH_FONT, "DejaVu Sans"])
            else:
                item.set_fontfamily(["DejaVu Sans", ZH_FONT])
        kwargs.setdefault("facecolor", "white")
        return _fig_savefig(self, target, *args, **kwargs)
    Figure.savefig = savefig

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", ZH_FONT],
        "axes.unicode_minus": False,
    })

    _read_csv = pd.read_csv
    def read_csv(path, *args, **kwargs):
        p = Path(path)
        candidates = [p, ROOT / p, ROOT / "csv" / p.name, ROOT / "q2_results" / p.name,
                      ROOT / "q3_results" / p.name, ROOT / "q4_results" / p.name]
        for candidate in candidates:
            if candidate.exists():
                return _read_csv(candidate, *args, **kwargs)
        return _read_csv(path, *args, **kwargs)
    pd.read_csv = read_csv

    # 直接调用内置实现。
    os.environ["LOCALIZE_MODE"] = "1"
    for runner in CORE_RUNNERS:
        print(f"正在生成中文图：{runner.__name__}", flush=True)
        runner()

    # 汇集已有中文或无文字图片。
    for source in ROOT.rglob("*.png"):
        if OUT in source.parents:
            continue
        if source.name.startswith("微信图片_") or re.fullmatch(r"battery_\d+_SOH_smooth\.png", source.name):
            continue
        target = OUT / source.name
        if not target.exists():
            shutil.copy2(source, target)

    print(f"完成：{len(list(OUT.glob('*.png')))} 张图片 -> {OUT}")


CORE_RUNNERS = (
    run_problem_1_1,
    run_plot_1_1,
    run_plot_1_2,
    run_plot_1_3,
    run_plot_1_4,
    run_plot_1_5,
    run_problem_1_2,
    run_plot_1_6,
    run_problem_1_3,
    run_plot_1_7,
    run_problem_2_1,
    run_plot_2_1,
    run_problem_3_1,
    run_plot_3_1,
    run_problem_4_1,
    run_plot_4_1,
    run_plot_4_2,
)


def main() -> None:
    """依次执行全部任务。"""
    for runner in CORE_RUNNERS:
        runner()
    run_plot_all()


if __name__ == "__main__":
    main()
