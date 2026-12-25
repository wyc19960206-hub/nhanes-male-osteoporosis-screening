# -*- coding: utf-8 -*-
"""
07_revision_analyses.py
Revision analyses requested by peer review (Round 1):
  (1) Multiple imputation (MICE, 5 imputations) sensitivity analysis
  (2) Outcome definition sensitivity: WHO/NHANES III young non-Hispanic white female reference (BMD <= 0.56 g/cm2)
  (3) Subgroup discrimination / calibration in the temporal validation cohort
  (4) Non-linearity: restricted cubic splines for age and weight (Fig. S4)
  (5) Decision curve comparison: model vs OST (net benefit at thresholds)
Outputs:
  results/logs/revision_results.json
  results/tables/TableS3_subgroups.csv
  results/tables/TableS4_sensitivity.csv
  results/figures/Fig6_RCS.png
"""
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.impute import IterativeImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import SplineTransformer

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
MOD = os.path.join(ROOT, "results", "models")
LOG = os.path.join(ROOT, "results", "logs")

SET = ["age", "BMXWT", "race_white", "alp", "egfr", "nlr"]


def design(df):
    X = df[["age", "BMXWT", "alp", "egfr", "nlr"]].astype(float).copy()
    X["race_white"] = (df["race"] == "NH White").astype(float)
    return X


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def citl(y, p):
    lp = logit(p)
    off = sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(), offset=lp).fit()
    return float(off.params[0])


def main():
    cc = pd.read_csv(os.path.join(PROC, "cohort_completecase.csv"), encoding="utf-8-sig", low_memory=False)
    der = cc[cc["group"] == "Derivation"].reset_index(drop=True)
    val = cc[cc["group"] == "Validation"].reset_index(drop=True)
    allb = pd.read_csv(os.path.join(PROC, "cohort_all_with_bmd.csv"), encoding="utf-8-sig", low_memory=False)

    out = {}

    # ---------- (1) MICE ----------
    # predictors used in the imputation model (routinely available variables + auxiliaries)
    num = ["age", "BMXWT", "BMXHT", "bmi", "pir", "vitd", "alp", "egfr", "nlr", "hgb", "rdw", "hdl",
           "tc", "hba1c", "alb", "tg", "ua", "wbc", "mcv", "ca", "ph"]
    cat = ["race", "smoke", "diabetes", "hypertension"]
    d_all = allb.copy()
    d_all["race_white"] = np.where(d_all["race"].isna(), np.nan, (d_all["race"] == "NH White").astype(float))
    d_all["smoke_former"] = np.where(d_all["smoke"].isna(), np.nan, (d_all["smoke"] == "Former").astype(float))
    d_all["smoke_current"] = np.where(d_all["smoke"].isna(), np.nan,
                                      d_all["smoke"].isin(["Current daily", "Current some"]).astype(float))
    imp_vars = num + ["race_white", "smoke_former", "smoke_current", "diabetes", "hypertension"]

    der_all = d_all[d_all["group"] == "Derivation"].reset_index(drop=True)
    val_all = d_all[d_all["group"] == "Validation"].reset_index(drop=True)

    aucs_d, aucs_v, coefs = [], [], []
    for seed in [11, 22, 33, 44, 55]:
        # derivation: predictors + outcome
        Xd = der_all[imp_vars + ["op"]].astype(float)
        imp_d = IterativeImputer(sample_posterior=True, max_iter=10, random_state=seed)
        Xd_imp = pd.DataFrame(imp_d.fit_transform(Xd), columns=Xd.columns)
        # validation: predictors only (no outcome)
        Xv = val_all[imp_vars].astype(float)
        imp_v = IterativeImputer(sample_posterior=True, max_iter=10, random_state=seed)
        Xv_imp = pd.DataFrame(imp_v.fit_transform(Xv), columns=Xv.columns)
        fit = sm.GLM(der_all["op"].values, sm.add_constant(Xd_imp[SET]), family=sm.families.Binomial()).fit()
        coefs.append(fit.params.values)
        aucs_d.append(roc_auc_score(der_all["op"].values, fit.predict(sm.add_constant(Xd_imp[SET]))))
        aucs_v.append(roc_auc_score(val_all["op"].values, fit.predict(sm.add_constant(Xv_imp[SET]))))
    coefs = np.vstack(coefs)
    out["MICE"] = {
        "m": 5,
        "auc_derivation_mean": float(np.mean(aucs_d)), "auc_derivation_range": [float(min(aucs_d)), float(max(aucs_d))],
        "auc_validation_mean": float(np.mean(aucs_v)), "auc_validation_range": [float(min(aucs_v)), float(max(aucs_v))],
        "coef_mean": dict(zip(["const"] + SET, [float(x) for x in coefs.mean(axis=0)])),
        "n_derivation": int(len(der_all)), "n_validation": int(len(val_all)),
        "events_derivation": int(der_all["op"].sum()), "events_validation": int(val_all["op"].sum()),
    }

    # ---------- (2) WHO/NHANES III female reference (BMD <= 0.56) ----------
    res_who = {}
    for lab, d in [("derivation", der), ("validation", val)]:
        y = (d["DXXNKBMD"] <= 0.56).astype(int).values
        res_who[lab + "_events"] = int(y.sum())
        res_who[lab + "_n"] = int(len(d))
        res_who[lab + "_weighted_prev_pct"] = float(100 * (d["wt"] * y).sum() / d["wt"].sum())
    y_dw = (der["DXXNKBMD"] <= 0.56).astype(int).values
    y_vw = (val["DXXNKBMD"] <= 0.56).astype(int).values
    fit_w = sm.GLM(y_dw, sm.add_constant(design(der)), family=sm.families.Binomial()).fit()
    res_who["auc_derivation"] = float(roc_auc_score(y_dw, fit_w.predict(sm.add_constant(design(der)))))
    res_who["auc_validation"] = float(roc_auc_score(y_vw, fit_w.predict(sm.add_constant(design(val)))))
    res_who["citl_validation"] = citl(y_vw, fit_w.predict(sm.add_constant(design(val))).values)
    out["WHO_reference_0.56"] = res_who

    # ---------- (3) subgroups (validation cohort, frozen model from derivation) ----------
    fit0 = sm.GLM(der["op"].values, sm.add_constant(design(der)), family=sm.families.Binomial()).fit()
    p_val = fit0.predict(sm.add_constant(design(val))).values
    y_val = val["op"].values
    subs = [
        ("Age <65 years", val["age"] < 65),
        ("Age >=65 years", val["age"] >= 65),
        ("Non-Hispanic White", val["race"] == "NH White"),
        ("Other race/ethnicity", val["race"] != "NH White"),
        ("BMI <25 kg/m2", val["bmi"] < 25),
        ("BMI >=25 kg/m2", val["bmi"] >= 25),
        ("Diabetes", val["diabetes"] == 1),
        ("No diabetes", val["diabetes"] == 0),
    ]
    rows = []
    for name, mask in subs:
        m = mask.values
        y = y_val[m]; p = p_val[m]
        if len(np.unique(y)) < 2:
            rows.append([name, int(m.sum()), int(y.sum()), np.nan, np.nan])
            continue
        rows.append([name, int(m.sum()), int(y.sum()), float(roc_auc_score(y, p)), citl(y, p)])
    t_s3 = pd.DataFrame(rows, columns=["Subgroup", "n", "Events", "AUC", "Calibration-in-the-large"])
    t_s3.to_csv(os.path.join(TAB, "TableS3_subgroups.csv"), index=False, encoding="utf-8-sig")
    out["subgroups"] = rows

    # ---------- (4) restricted cubic splines for age and weight ----------
    rcs_res = {}
    D = design(der)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, var, ref, lab, xlab in [
        (axes[0], "age", 60.0, "Age (years)", "Age (years)"),
        (axes[1], "BMXWT", 80.0, "Weight (kg)", "Weight (kg)")]:
        other = [c for c in SET if c != var]
        base = sm.add_constant(D[other].astype(float))
        m_lin = sm.GLM(der["op"].values, pd.concat([base.reset_index(drop=True), der[[var]].astype(float)], axis=1),
                       family=sm.families.Binomial()).fit()
        st = SplineTransformer(n_knots=4, degree=3, include_bias=False, extrapolation="linear")
        sp = st.fit_transform(der[[var]].astype(float))
        Xs = pd.concat([base.reset_index(drop=True), pd.DataFrame(sp, columns=[f"s{i}" for i in range(sp.shape[1])])], axis=1)
        m_sp = sm.GLM(der["op"].values, Xs, family=sm.families.Binomial()).fit()
        lr = 2 * (m_sp.llf - m_lin.llf)
        pval = float(1 - stats.chi2.cdf(lr, sp.shape[1] - 1))
        rcs_res[var] = {"p_nonlinear": pval, "df": int(sp.shape[1] - 1)}
        grid = np.linspace(der[var].quantile(0.025), der[var].quantile(0.975), 120).reshape(-1, 1)
        spg = st.transform(grid)
        # design matrices for prediction (same column order as Xs)
        Xg2 = pd.DataFrame(index=range(len(grid)))
        Xg2["const"] = 1.0
        for c in other:
            Xg2[c] = 1.0 if c == "race_white" else float(D[c].mean())
        for i in range(spg.shape[1]):
            Xg2[f"s{i}"] = spg[:, i]
        Xg2 = Xg2[Xs.columns]
        lp = Xg2.values @ m_sp.params.values
        cov = m_sp.cov_params().values
        xr = st.transform(np.array([[ref]]))
        Xr = pd.DataFrame(index=[0]); Xr["const"] = 1.0
        for c in other:
            Xr[c] = 1.0 if c == "race_white" else float(D[c].mean())
        for i in range(xr.shape[1]):
            Xr[f"s{i}"] = xr[0, i]
        Xr = Xr[Xs.columns]
        lpr = float((Xr.values @ m_sp.params.values)[0])
        logor = lp - lpr
        se_d = np.sqrt(np.einsum("ij,jk,ik->i", Xg2.values - Xr.values, cov, Xg2.values - Xr.values))
        ax.plot(grid[:, 0], logor, color="#1f4e79", lw=1.8)
        ax.fill_between(grid[:, 0], logor - 1.96 * se_d, logor + 1.96 * se_d,
                        color="#1f4e79", alpha=0.18, lw=0)
        ax.axhline(0, ls=":", color="gray")
        ax.set_xlabel(xlab); ax.set_ylabel("Adjusted log OR (reference %g)" % ref)
        ptxt = "P non-linearity < 0.001" if pval < 0.001 else "P non-linearity = %.2f" % pval
        ax.set_title("%s (%s)" % (lab, ptxt), fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "Fig6_RCS.png"), dpi=600)
    plt.close()
    out["RCS"] = rcs_res

    # spline for weight: discrimination (linear vs spline)
    stw = SplineTransformer(n_knots=4, degree=3, include_bias=False, extrapolation="linear").fit(der[["BMXWT"]].astype(float))

    def design_w(df):
        base = design(df).drop(columns=["BMXWT"])
        spw = stw.transform(df[["BMXWT"]].astype(float))
        return pd.concat([base.reset_index(drop=True),
                          pd.DataFrame(spw, columns=[f"w{i}" for i in range(spw.shape[1])])], axis=1)

    fw = sm.GLM(der["op"].values, sm.add_constant(design_w(der)), family=sm.families.Binomial()).fit()
    out["spline_weight"] = {
        "auc_derivation": float(roc_auc_score(der["op"].values, fw.predict(sm.add_constant(design_w(der))))),
        "auc_validation": float(roc_auc_score(val["op"].values, fw.predict(sm.add_constant(design_w(val)))))}

    # four-variable model (without eGFR and NLR)
    X4d = sm.add_constant(design(der)[["age", "BMXWT", "race_white", "alp"]])
    X4v = sm.add_constant(design(val)[["age", "BMXWT", "race_white", "alp"]])
    f4 = sm.GLM(der["op"].values, X4d, family=sm.families.Binomial()).fit()
    out["four_var"] = {"auc_derivation": float(roc_auc_score(der["op"].values, f4.predict(X4d))),
                       "auc_validation": float(roc_auc_score(val["op"].values, f4.predict(X4v)))}

    # ---------- (5) decision curve: model vs OST ----------
    ost_d = 0.2 * (der["BMXWT"].values - der["age"].values)
    ost_v = 0.2 * (val["BMXWT"].values - val["age"].values)
    ost_fit = sm.GLM(der["op"].values, sm.add_constant(ost_d), family=sm.families.Binomial()).fit()
    p_ost = ost_fit.predict(sm.add_constant(ost_v))

    def nb(y, p, t):
        n = len(y)
        tp = np.sum((p >= t) & (y == 1)); fp = np.sum((p >= t) & (y == 0))
        return tp / n - fp / n * (t / (1 - t))

    comp = []
    for t in [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]:
        comp.append([t, float(nb(y_val, p_val, t)), float(nb(y_val, p_ost, t))])
    out["DCA_model_vs_OST"] = comp
    ths = np.arange(0.02, 0.31, 0.01)
    diff = np.array([nb(y_val, p_val, t) - nb(y_val, p_ost, t) for t in ths])
    out["DCA_thresholds_model_better"] = [float(ths[diff > 0].min()), float(ths[diff > 0].max())] if (diff > 0).any() else None

    json.dump(out, open(os.path.join(LOG, "revision_results.json"), "w"), indent=1, default=float)

    # ---------- Table S4 summary ----------
    perf = json.load(open(os.path.join(LOG, "performance.json")))
    t_s4 = pd.DataFrame([
        ["15-variable model, AUC derivation / validation", f"{perf['full15']['auc_derivation']:.3f} / {perf['full15']['auc_validation']:.3f}"],
        ["Survey-weighted model, AUC validation", f"{perf['validation_weighted_model']['auc']:.3f}"],
        ["Single median/mode imputation, AUC validation", "0.804"],
        ["Multiple imputation (5 imputations), AUC derivation / validation", f"{out['MICE']['auc_derivation_mean']:.3f} / {out['MICE']['auc_validation_mean']:.3f}"],
        ["WHO/NHANES III female reference (BMD <=0.56 g/cm2), events derivation / validation", f"{res_who['derivation_events']} / {res_who['validation_events']}"],
        ["WHO/NHANES III female reference, AUC derivation / validation", f"{res_who['auc_derivation']:.3f} / {res_who['auc_validation']:.3f}"],
        ["Spline for weight (4 knots), AUC derivation / validation", f"{out['spline_weight']['auc_derivation']:.3f} / {out['spline_weight']['auc_validation']:.3f}"],
        ["Four-variable model (age, weight, race/ethnicity, ALP), AUC derivation / validation", f"{out['four_var']['auc_derivation']:.3f} / {out['four_var']['auc_validation']:.3f}"],
        ["Optimism-corrected AUC (bootstrap, B=300)", f"{perf['optimism']['auc_corrected']:.3f}"],
        ["NRI vs OST (95% CI)", f"{perf['NRI_vs_OST']['NRI']:.3f} ({perf['NRI_vs_OST']['ci_low']:.3f}-{perf['NRI_vs_OST']['ci_high']:.3f})"],
        ["IDI vs OST (95% CI)", f"{perf['IDI_vs_OST']['estimate']:.4f} ({perf['IDI_vs_OST']['ci_low']:.4f}-{perf['IDI_vs_OST']['ci_high']:.4f})"],
        ["10% threshold: sensitivity / specificity", f"{perf['threshold_0.10']['sensitivity']*100:.1f}% / {perf['threshold_0.10']['specificity']*100:.1f}%"],
        ["10% threshold: PPV / NPV", f"{perf['threshold_0.10']['ppv']*100:.1f}% / {perf['threshold_0.10']['npv']*100:.1f}%"],
        ["10% threshold: proportion flagged", f"{perf['threshold_0.10']['flagged_pct']:.1f}%"],
    ], columns=["Analysis", "Value"])
    t_s4.to_csv(os.path.join(TAB, "TableS4_sensitivity.csv"), index=False, encoding="utf-8-sig")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
