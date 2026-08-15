"""Question 4: charging-time/degradation multi-objective optimization.

All models are descriptive inside the experimental design region.  The continuous
search is restricted to the convex hull of the five observed new-structure
protocols, which is safer than searching the full parameter bounding box.
"""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.spatial import Delaunay
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "q4_results"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(20260815)

summary = pd.read_csv(ROOT / "csv/battery_summary.csv")
summary["C1"] = summary.C1.fillna(summary.C2)
summary["q"] = summary.Q1 / 100
summary["S_new"] = summary.policy.str.contains("NEWSTRUCTURE").astype(int)
summary["t1"] = 60 * summary.q / summary.C1
summary["t2"] = 60 * (.8 - summary.q) / summary.C2

rho = pd.read_csv(ROOT / "csv/dSOH_49_batteries_window130_150.csv")
# The supplied rho is already positive: (SOH_peak-SOH_130:150)/(150-n_peak).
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

def coef_table(model, scale=1):
    ci = model.conf_int()
    return pd.DataFrame({"term": model.params.index, "coefficient": model.params.values*scale,
                         "HC3_se": model.bse.values*scale, "p_value": model.pvalues.values,
                         "CI_low": ci[0].values*scale, "CI_high": ci[1].values*scale})

coef_table(fit_T).to_csv(OUT / "charging_time_model.csv", index=False)
coef_table(fit_A, 1e5).to_csv(OUT / "degradation_model_A_rho_x1e5.csv", index=False)
coef_table(fit_B, 1e5).to_csv(OUT / "degradation_model_B_rho_x1e5.csv", index=False)

# Link the supplied window-130--150 D to Q3's future power-law amplitude.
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

# Grid within convex hull of observed new-structure protocols.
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
    tn = (f["T"]-f["T"].min())/(f["T"].max()-f["T"].min())
    dn = (f.D-f.D.min())/(f.D.max()-f.D.min())
    a0 = np.array([tn.iloc[0], dn.iloc[0]]); b0 = np.array([tn.iloc[-1], dn.iloc[-1]])
    xy = np.c_[tn, dn]
    direction = b0-a0
    dist = np.abs(direction[0]*(xy[:,1]-a0[1])-direction[1]*(xy[:,0]-a0[0]))/np.linalg.norm(direction)
    return int(np.argmax(dist))

# Data-first Pareto comparison required by the question: use observed policy means.
emp = policies.rename(columns={"T_observed":"T", "D_observed":"D"}).copy()
emp_front = pareto(emp)
emp_front["is_empirical_knee"] = False
if len(emp_front) > 2:
    emp_front.loc[knee(emp_front), "is_empirical_knee"] = True
emp_front.to_csv(OUT / "observed_policy_pareto.csv", index=False)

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

# Lambda sensitivity uses min-max normalization over Model-A candidates.
cand = predictions(grid, True)
tn = (cand["T"]-cand["T"].min())/(cand["T"].max()-cand["T"].min())
dn = (cand.D-cand.D.min())/(cand.D.max()-cand.D.min())
rows=[]
for lam in np.linspace(0,1,11):
    j = lam*tn+(1-lam)*dn; row=cand.loc[j.idxmin()].copy()
    rows.append({"lambda":lam, **row.to_dict(), "J":j.min()})
pd.DataFrame(rows).to_csv(OUT / "lambda_sensitivity.csv", index=False)

# Battery bootstrap: refit the models and re-optimize the Model-A knee.
boots=[]
for _ in range(1000):
    # Stratify by policy so every bootstrap design retains all nine protocols.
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

# Compact Pareto figure.
front=pd.read_csv(OUT/"pareto_front_model_A.csv"); allc=predictions(grid,True)
fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(allc["T"],allc.D*1e5,s=5,alpha=.12,label="feasible grid")
ax.plot(front["T"],front.D*1e5,"o-",ms=3,label="Pareto front")
k=front.loc[front.is_knee.astype(bool)].iloc[0]; ax.scatter(k["T"],k.D*1e5,s=100,marker="*",label="knee")
ax.set(xlabel="Predicted charge time (min)",ylabel=r"Degradation $D\times10^5$",title="Time–degradation Pareto frontier")
ax.legend(); fig.tight_layout(); fig.savefig(OUT/"pareto_front.png",dpi=220); plt.close(fig)

metrics = {"time_R2":fit_T.rsquared,"time_RMSE":float(np.sqrt(np.mean(fit_T.resid**2))),
           "model_A_R2":fit_A.rsquared,"model_B_R2":fit_B.rsquared,
           "D_to_a_R2":link_fit.rsquared,"power_b":b,"grid_size":len(grid),"recommendations":results}
(OUT/"summary.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
print(json.dumps(metrics,ensure_ascii=False,indent=2))
