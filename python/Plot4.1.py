"""问题四：绘制实证 Pareto 前沿左下区域放大图。"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "q4_results"

# 结果表同时含有实测列 T_observed/D_observed 和模型预测列 T/D。
# 先显式选取实测列再重命名，避免重名列被 Matplotlib 一并绘制成额外点。
policies = (
    pd.read_csv(OUT / "observed_policy_comparison.csv")
    [["policy", "T_observed", "D_observed"]]
    .rename(columns={"T_observed": "T", "D_observed": "D"})
)
front = pd.read_csv(OUT / "observed_policy_pareto.csv")
mapping = pd.read_csv(OUT / "empirical_figure_policy_mapping.csv")[["code", "policy"]]
policies = policies.merge(mapping, on="policy", validate="one_to_one")

rec = "5C_67PER_4C_NEWSTRUCTURE"
fast = "5_3C_54PER_4C_NEWSTRUCTURE"
low = "4_8C_80PER_4_8C_NEWSTRUCTURE"

# 完整视图：保持修改前的九个实测点和 Pareto 前沿，只更新策略编号。
fig, ax = plt.subplots(figsize=(8, 5.6))
ax.scatter(policies["T"], policies.D * 1e5, s=48, color="#4C78A8",
           label="observed policies")
for r in policies.itertuples():
    ax.annotate(r.code, (r.T, r.D * 1e5), xytext=(4, 4),
                textcoords="offset points", fontsize=8)

front = front.sort_values("T")
ax.plot(front["T"], front.D * 1e5, "o-", color="#F58518", lw=2,
        label="empirical Pareto front")
for policy, marker, size, label in [
    (rec, "*", 180, "preferred compromise"),
    (fast, "^", 95, "fastest"),
    (low, "s", 85, "lowest degradation"),
]:
    r = policies.loc[policies.policy.eq(policy)].iloc[0]
    ax.scatter(r["T"], r["D"] * 1e5, marker=marker, s=size,
               edgecolor="black", linewidth=.8, label=label, zorder=5)

ax.set_xlabel("Observed mean charge time (min)")
ax.set_ylabel(r"Observed degradation $D\times10^5$")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "empirical_policy_pareto.png", dpi=240)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8.2, 6.2))
ax.scatter(policies["T"], policies.D * 1e5, s=65, color="#4C78A8",
           label="observed policies", zorder=2)
for r in policies.itertuples():
    ax.annotate(r.code, (r.T, r.D * 1e5), xytext=(6, 6),
                textcoords="offset points", fontsize=10)

ax.plot(front["T"], front.D * 1e5, "o-", color="#F58518", lw=2.5,
        ms=5, label="empirical Pareto front", zorder=3)

# The first two points are only 0.0026 min apart. Use concentric markers so
# both categories remain visible without changing their coordinates.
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
ax.grid(alpha=.2)
ax.legend(fontsize=9, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "empirical_policy_pareto_zoom.png", dpi=260)
plt.close(fig)
print(OUT / "empirical_policy_pareto_zoom.png")
