"""Question 2: charging-policy parameters versus battery degradation rho.

Inputs
------
battery_summary.csv
dSOH_49_batteries_window130_150.csv

The response is rho supplied by the user.  For readable coefficients it is
reported as rho5 = 1e5 * rho.  Bootstrap resampling is stratified by policy,
so the experimental design (the nine policies) is held fixed while replicate
battery uncertainty is propagated.
"""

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
OUT = Path("q2_results")
OUT.mkdir(exist_ok=True)


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def dunn_holm(frame):
    """Dunn rank-sum pairwise test with tie correction and Holm adjustment."""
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
    """Resample whole policies; reject draws that cannot identify the model."""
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


summary = pd.read_csv("battery_summary.csv")
rho = pd.read_csv("dSOH_49_batteries_window130_150.csv")
keep = ["battery_id", "policy", "C1", "Q1", "C2"]
data = summary[keep].merge(rho[["battery_id", "rho"]], on="battery_id", validate="one_to_one")

# 80PER_3_6C is a single-rate 3.6C-to-80% protocol.  Express it in the
# two-stage parameterization as C1=C2=3.6; the second interval has zero width.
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

# 1. Omnibus policy test and pairwise post-hoc comparisons.
policy_order = data.groupby("policy", sort=False)["rho"].mean().sort_values().index.tolist()
samples = [data.loc[data["policy"].eq(p), "rho"] for p in policy_order]
H, p_kw = stats.kruskal(*samples)
eps2 = max(0, (H - len(samples) + 1) / (len(data) - len(samples)))
dunn = dunn_holm(data)
dunn.to_csv(OUT / "dunn_holm.csv", index=False)

# Dunn-Holm pairwise-difference heatmap.  The colors encode -log10(adjusted p),
# so darker cells provide stronger evidence of a between-policy difference.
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

# 2. Spearman trends at battery level and policy-mean level.
spearman_rows = []
for level, frame in [("battery (n=49)", data), ("policy mean (n=9)", policy_stats)]:
    for col in ["C1", "Q1", "C2"]:
        rr, pp = stats.spearmanr(frame[col], frame["rho"] if "rho" in frame else frame["rho_mean"])
        spearman_rows.append({"level": level, "parameter": col, "spearman_r": rr, "p": pp})
pd.DataFrame(spearman_rows).to_csv(OUT / "spearman.csv", index=False)

# 3. Multivariable parameter model, VIF, conditional-design bootstrap.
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

# 4. Low/high-SOC C-rate exposure model and alpha_high-alpha_low contrast.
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

# Compare influence magnitude with standardized coefficients. E_low and E_high
# share units but not empirical scale/variance, so raw alpha values are not a
# rigorous measure of relative importance.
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

# Compact figure for direct use in the paper.
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
ordered = policy_stats.set_index("policy").loc[policy_order].reset_index()
axes[0].boxplot([data.loc[data.policy.eq(p), "rho5"] for p in policy_order],
                tick_labels=[f"P{i+1}" for i in range(9)], showmeans=True)
axes[0].set_ylabel("Degradation metric 10⁵ρ")
axes[0].set_xlabel("Policy (ordered by mean degradation)")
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

# Machine-readable headline results.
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
