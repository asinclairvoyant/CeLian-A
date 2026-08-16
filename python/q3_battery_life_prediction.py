"""Question 3 battery SOH and 80%-SOH lifetime prediction.

Implements the workflow in 问题3.pdf:
early degradation features -> standardized health index P -> rho/amplitude proxy
-> power-law future SOH model. Model choices are evaluated by leave-one-battery-
out validation on the 40 batteries with cycles 1--200. The nine held-out
batteries are used only for final cycle 151--200 and EOL predictions.
"""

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
    c1 = s.C2 if pd.isna(s.C1) else s.C1  # single-rate 3.6C protocol
    q = s.Q1 / 100
    # Exact endpoint definitions specified in 问题3.pdf.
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
    """Nonnegative LS amplitude for SOH(N)-SOH(t) = a*(t-N)^b."""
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
    """Estimate curvature from complete cycle 50--200 training trajectories."""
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
        # Positive coefficients implement w_j >= 0 in the composite indicator.
        model = LinearRegression(positive=True).fit(X, y)
    else:
        model = Ridge(alpha=alpha).fit(X, y)
    # The target is physically nonnegative. Limiting a prediction to three
    # times the largest training amplitude prevents unsupported fold-wise
    # extrapolation while retaining separation of fast-aging batteries.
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
    # b is estimated once from complete training trajectories; validation here
    # selects feature weights / regularization without re-tuning curvature to a
    # short forecast window.
    for b in [GLOBAL_B]:
        for alpha in alphas:
            pred = validation_predictions(cutoff, feature_set, b, alpha)
            candidates.append({"b": b, "alpha": alpha, **metrics(pred)})
    table = pd.DataFrame(candidates).sort_values(["RMSE", "MAE"])
    best = table.iloc[0]
    alpha = None if pd.isna(best.alpha) else float(best.alpha)
    pred = validation_predictions(cutoff, feature_set, float(best.b), alpha)
    return best.to_dict(), pred, table


# A. Required early-window comparison, using all three degradation features.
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

# B. Feature ablation at the actual test cutoff N=150.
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

# Choose the lowest-LOOCV-RMSE candidate for the nine test batteries.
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

# Battery bootstrap uncertainty for the nine forecasts. This reflects finite
# training-battery uncertainty, not uncertainty from changing the power-law
# functional form, so very long EOL extrapolations remain intrinsically risky.
rng = np.random.default_rng(20260814)
bootstrap_a = []
for _ in range(2000):
    sampled = train_features.iloc[rng.integers(0, len(train_features), len(train_features))]
    a_draw, _, _ = fit_predict_amplitude(sampled, test_features, columns, chosen_b, chosen_alpha)
    bootstrap_a.append(a_draw)
bootstrap_a = np.asarray(bootstrap_a)

# Composite P weights are normalized positive standardized coefficients when
# the selected early-feature model has the PDF's constrained form.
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

# Final 151--200 predictions and analytic 80%-SOH crossing.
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

# Per-battery validation and proxy association diagnostics.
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

# C. Figures.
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
axes[0].set_title("(a) Effect of early-data length")
left_legend = axes[0].legend()
for item in left_legend.get_texts():
    item.set_fontfamily(ZH_FONT)
axes[0].grid(alpha=.25)
ab = pd.DataFrame(ablation_rows)
axes[1].bar(np.arange(len(ab)), ab.RMSE, color="#4C78A8")
axes[1].set_xticks(np.arange(len(ab)), ["Q", "Q+IR", "P: Q+IR+t", "P+rho",
                                            "P+strategy", "P+rho+strategy"], rotation=25)
axes[1].set_ylabel("留一交叉验证均方根误差 LOOCV-RMSE", fontfamily=ZH_FONT)
axes[1].set_title("(b) Feature ablation at N=150")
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
