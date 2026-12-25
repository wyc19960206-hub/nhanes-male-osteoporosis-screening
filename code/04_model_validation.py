# -*- coding: utf-8 -*-
"""
04_model_validation.py
主分析：预先设定的 15 个预测变量 → 非加权 logistic（预测模型）+ 加权敏感性
→ 时间外部验证（2013–2018）→ 与 OST 对比（DeLong）→ Bootstrap 乐观校正
→ 留一周期交叉验证（IECV）
输出：模型系数、验证性能、预测值、ROC/校准/DCA/森林图。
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
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
MOD = os.path.join(ROOT, "results", "models")
LOG = os.path.join(ROOT, "results", "logs")
for p in [TAB, FIG, MOD, LOG]:
    os.makedirs(p, exist_ok=True)

SET = ["age", "BMXWT", "race_white", "alp", "egfr", "nlr"]
FULL_SET = ["age", "BMXWT", "BMXHT", "race_white", "smoke_former", "smoke_current",
            "diabetes", "hypertension", "vitd", "alp", "egfr", "nlr", "hgb", "rdw", "hdl"]
LABELS = {"age": "Age (per year)", "BMXWT": "Weight (per kg)", "BMXHT": "Height (per cm)",
          "race_white": "NH White vs other", "smoke_former": "Former smoker",
          "smoke_current": "Current smoker", "diabetes": "Diabetes",
          "hypertension": "Hypertension", "vitd": "25(OH)D (per nmol/L)",
          "alp": "ALP (per U/L)", "egfr": "eGFR (per mL/min/1.73m2)",
          "nlr": "NLR (per unit)", "hgb": "Hemoglobin (per g/dL)",
          "rdw": "RDW (per %)", "hdl": "HDL-C (per mg/dL)"}


def make_X(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    X = df[["age", "BMXWT", "BMXHT", "vitd", "alp", "egfr", "nlr", "hgb", "rdw", "hdl"]].astype(float).copy()
    X["race_white"] = (df["race"] == "NH White").astype(float)
    X["smoke_former"] = (df["smoke"] == "Former").astype(float)
    X["smoke_current"] = df["smoke"].isin(["Current daily", "Current some"]).astype(float)
    X["diabetes"] = df["diabetes"].astype(float)
    X["hypertension"] = df["hypertension"].astype(float)
    return X[cols] if cols is not None else X[SET]


def delong_test(y, p1, p2):
    y = np.asarray(y); p1 = np.asarray(p1); p2 = np.asarray(p2)
    pos = y == 1; neg = y == 0
    m, n = pos.sum(), neg.sum()
    preds = np.vstack([p1, p2])
    aucs = np.array([roc_auc_score(y, pr) for pr in preds])
    v10 = np.zeros((2, m)); v01 = np.zeros((2, n))
    for k in range(2):
        pr = preds[k]
        v10[k] = (pr[pos][:, None] > pr[neg][None, :]).mean(axis=1) + 0.5 * (pr[pos][:, None] == pr[neg][None, :]).mean(axis=1)
        v01[k] = (pr[pos][:, None] > pr[neg][None, :]).mean(axis=0) + 0.5 * (pr[pos][:, None] == pr[neg][None, :]).mean(axis=0)
    cov = np.cov(v10) / m + np.cov(v01) / n
    se = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    z = (aucs[0] - aucs[1]) / se
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return aucs, float(z), float(p)


def calibration(y, p):
    """Calibration slope (logistic model with free slope) and calibration-in-the-large
    (intercept of a logistic model with the linear predictor as an offset, slope fixed at 1)."""
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    m = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    slope = float(m.params.iloc[1])
    off = sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(), offset=lp).fit()
    return slope, float(off.params[0])


def dca(y, p, thresholds=np.arange(0.01, 0.61, 0.01)):
    y = np.asarray(y); p = np.asarray(p); n = len(y)
    out = []
    for t in thresholds:
        tp = np.sum((p >= t) & (y == 1)); fp = np.sum((p >= t) & (y == 0))
        out.append([t, tp / n - fp / n * (t / (1 - t))])
    return pd.DataFrame(out, columns=["threshold", "net_benefit"])


def main():
    cc = pd.read_csv(os.path.join(PROC, "cohort_completecase.csv"), encoding="utf-8-sig", low_memory=False)
    der = cc[cc["group"] == "Derivation"].reset_index(drop=True)
    val = cc[cc["group"] == "Validation"].reset_index(drop=True)

    Xd = sm.add_constant(make_X(der))
    Xv = sm.add_constant(make_X(val))
    y_d, y_v = der["op"].values, val["op"].values
    w_d, w_v = der["wt"].values, val["wt"].values

    fit = sm.GLM(y_d, Xd, family=sm.families.Binomial()).fit(cov_type="HC0")
    fit_w = sm.GLM(y_d, Xd, family=sm.families.Binomial(), var_weights=w_d).fit(
        cov_type="cluster", cov_kwds={"groups": der["SDMVPSU"].values})

    coef = pd.DataFrame({
        "variable": [LABELS.get(v, v) for v in fit.params.index],
        "beta": fit.params.values, "se": fit.bse.values,
        "OR": np.exp(fit.params.values),
        "OR_low": np.exp(fit.params.values - 1.96 * fit.bse.values),
        "OR_high": np.exp(fit.params.values + 1.96 * fit.bse.values),
        "p": fit.pvalues.values,
        "beta_weighted": fit_w.params.values, "se_weighted": fit_w.bse.values,
    })
    coef.to_csv(os.path.join(TAB, "Table2_model_coefficients.csv"), index=False, encoding="utf-8-sig")

    p_d = fit.predict(Xd); p_v = fit.predict(Xv)
    p_dw = fit_w.predict(Xd); p_vw = fit_w.predict(Xv)

    def perf(y, p, w=None):
        s, itl = calibration(y, p)
        return {"auc": float(roc_auc_score(y, p)),
                "auc_weighted": float(roc_auc_score(y, p, sample_weight=w)) if w is not None else None,
                "cal_slope": float(s), "cal_intercept": itl,
                "brier": float(np.mean((y - p) ** 2)),
                "mean_pred": float(np.mean(p)), "observed": float(np.mean(y))}

    res = {"derivation": perf(y_d, p_d, w_d), "validation": perf(y_v, p_v, w_v)}
    res["derivation_weighted_model"] = perf(y_d, p_dw, w_d)
    res["validation_weighted_model"] = perf(y_v, p_vw, w_v)

    # 截距更新（recalibration-in-the-large）
    logit = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))
    delta = float(sm.GLM(y_v, np.ones(len(y_v)), family=sm.families.Binomial(),
                         offset=logit(p_v)).fit().params[0])
    p_vr = 1 / (1 + np.exp(-(logit(p_v) + delta)))
    res["validation_recalibrated"] = {"delta_intercept": float(delta), "auc": float(roc_auc_score(y_v, p_vr)),
                                      "mean_pred": float(np.mean(p_vr)), "observed": float(np.mean(y_v)),
                                      "brier": float(np.mean((y_v - p_vr) ** 2))}

    ost_d = 0.2 * (der["BMXWT"].values - der["age"].values)
    ost_v = 0.2 * (val["BMXWT"].values - val["age"].values)
    res["OST_derivation_auc"] = float(roc_auc_score(y_d, -ost_d))
    res["OST_validation_auc"] = float(roc_auc_score(y_v, -ost_v))
    aucs, z, pval = delong_test(y_v, p_v, -ost_v)
    res["delong_validation"] = {"auc_model": float(aucs[0]), "auc_ost": float(aucs[1]), "z": z, "p": pval}

    # 敏感性：15 变量全模型
    Xf_d = sm.add_constant(make_X(der, FULL_SET)); Xf_v = sm.add_constant(make_X(val, FULL_SET))
    ff = sm.GLM(y_d, Xf_d, family=sm.families.Binomial()).fit()
    res["full15"] = {"auc_derivation": float(roc_auc_score(y_d, ff.predict(Xf_d))),
                     "auc_validation": float(roc_auc_score(y_v, ff.predict(Xf_v)))}

    # NRI / IDI vs OST（验证集，非加权）
    ost_fit = sm.GLM(y_d, sm.add_constant(ost_d), family=sm.families.Binomial()).fit()
    p_ost = ost_fit.predict(sm.add_constant(ost_v))
    ev = y_v == 1; ne = y_v == 0
    nri_ev = np.mean((p_v[ev] > p_ost[ev]).astype(float)) - np.mean((p_v[ev] < p_ost[ev]).astype(float))
    nri_ne = np.mean((p_v[ne] < p_ost[ne]).astype(float)) - np.mean((p_v[ne] > p_ost[ne]).astype(float))
    res["NRI_vs_OST"] = {"events": float(nri_ev), "nonevents": float(nri_ne), "NRI": float(nri_ev + nri_ne)}
    idi = (np.mean(p_v[ev]) - np.mean(p_v[ne])) - (np.mean(p_ost[ev]) - np.mean(p_ost[ne]))

    # NRI / IDI 的 bootstrap 95% CI（验证集，B=1000）
    rng_ci = np.random.default_rng(2027)
    b_nri, b_idi = [], []
    for _ in range(1000):
        idx = rng_ci.integers(0, len(y_v), len(y_v))
        yb = y_v[idx]; pb = p_v[idx]; pob = p_ost[idx]
        eb = yb == 1; nb = yb == 0
        if eb.sum() < 5 or nb.sum() < 5:
            continue
        b_nri.append(np.mean((pb[eb] > pob[eb]).astype(float)) - np.mean((pb[eb] < pob[eb]).astype(float))
                     + np.mean((pb[nb] < pob[nb]).astype(float)) - np.mean((pb[nb] > pob[nb]).astype(float)))
        b_idi.append((np.mean(pb[eb]) - np.mean(pb[nb])) - (np.mean(pob[eb]) - np.mean(pob[nb])))
    res["NRI_vs_OST"]["ci_low"] = float(np.percentile(b_nri, 2.5))
    res["NRI_vs_OST"]["ci_high"] = float(np.percentile(b_nri, 97.5))
    res["IDI_vs_OST"] = {"estimate": float(idi), "ci_low": float(np.percentile(b_idi, 2.5)),
                         "ci_high": float(np.percentile(b_idi, 97.5))}

    # 验证集校准斜率 / CITL 的 bootstrap 95% CI
    rng_c = np.random.default_rng(2028)
    bs, bi = [], []
    for _ in range(500):
        idx = rng_c.integers(0, len(y_v), len(y_v))
        if len(np.unique(y_v[idx])) < 2:
            continue
        s_b, c_b = calibration(y_v[idx], p_v[idx])
        bs.append(s_b); bi.append(c_b)
    res["validation"]["cal_slope_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    res["validation"]["cal_intercept_ci"] = [float(np.percentile(bi, 2.5)), float(np.percentile(bi, 97.5))]

    # 阈值 10% 的分类表现
    thr = 0.10
    tp = np.sum((p_v >= thr) & (y_v == 1)); fp = np.sum((p_v >= thr) & (y_v == 0))
    tn = np.sum((p_v < thr) & (y_v == 0)); fn = np.sum((p_v < thr) & (y_v == 1))
    res["threshold_0.10"] = {"sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
                             "ppv": float(tp / max(tp + fp, 1)), "npv": float(tn / max(tn + fn, 1)),
                             "flagged_pct": float((tp + fp) / len(y_v) * 100)}

    rng = np.random.default_rng(2026)
    opt = []
    for b in range(300):
        idx = rng.integers(0, len(der), len(der))
        yb = y_d[idx]
        if len(np.unique(yb)) < 2:
            continue
        try:
            fb = sm.GLM(yb, Xd.iloc[idx], family=sm.families.Binomial()).fit()
            opt.append(roc_auc_score(yb, fb.predict(Xd.iloc[idx])) - roc_auc_score(y_d, fb.predict(Xd)))
        except Exception:
            continue
    res["optimism"] = {"auc_apparent": res["derivation"]["auc"], "optimism_mean": float(np.mean(opt)),
                       "auc_corrected": res["derivation"]["auc"] - float(np.mean(opt)), "B": len(opt)}

    iecv = []
    for cyc in sorted(cc["cycle"].unique()):
        tr = cc[cc["cycle"] != cyc].reset_index(drop=True)
        te = cc[cc["cycle"] == cyc].reset_index(drop=True)
        f = sm.GLM(tr["op"].values, sm.add_constant(make_X(tr)), family=sm.families.Binomial()).fit()
        p = f.predict(sm.add_constant(make_X(te)))
        iecv.append([cyc, len(te), int(te["op"].sum()), float(roc_auc_score(te["op"].values, p)),
                     calibration(te["op"].values, p)[0]])
    iecv = pd.DataFrame(iecv, columns=["held_out_cycle", "n", "events", "auc", "cal_slope"])
    iecv.to_csv(os.path.join(TAB, "Table4_IECV.csv"), index=False, encoding="utf-8-sig")

    json.dump(res, open(os.path.join(LOG, "performance.json"), "w"), indent=1, default=float)
    pd.DataFrame({"SEQN": der["SEQN"], "y": y_d, "p": p_d, "wt": w_d, "cycle": der["cycle"]}).to_csv(
        os.path.join(MOD, "pred_derivation.csv"), index=False)
    pd.DataFrame({"SEQN": val["SEQN"], "y": y_v, "p": p_v, "wt": w_v, "cycle": val["cycle"]}).to_csv(
        os.path.join(MOD, "pred_validation.csv"), index=False)

    plt.figure(figsize=(6, 5.5))
    for y, p, lab, c in [(y_d, p_d, "Derivation (AUC %.3f)" % res["derivation"]["auc"], "#1f4e79"),
                         (y_v, p_v, "Temporal validation (AUC %.3f)" % res["validation"]["auc"], "#c00000")]:
        fpr, tpr, _ = roc_curve(y, p)
        plt.plot(fpr, tpr, lw=2, label=lab, color=c)
    fpr, tpr, _ = roc_curve(y_v, -ost_v)
    plt.plot(fpr, tpr, lw=1.2, ls="--", label="OST (AUC %.3f)" % res["OST_validation_auc"], color="gray")
    plt.plot([0, 1], [0, 1], ls=":", color="black", lw=1)
    plt.xlabel("1 - Specificity"); plt.ylabel("Sensitivity")
    plt.legend(frameon=False, fontsize=9); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "Fig1_ROC.png"), dpi=600); plt.close()

    plt.figure(figsize=(5.5, 5.5))
    for y, p, lab, c in [(y_d, p_d, "Derivation", "#1f4e79"), (y_v, p_v, "Validation", "#c00000")]:
        bins = pd.qcut(p, 10, duplicates="drop")
        g = pd.DataFrame({"p": p, "y": y, "b": bins}).groupby("b", observed=True).agg(p=("p", "mean"), y=("y", "mean"))
        plt.plot(g["p"], g["y"], "o-", color=c, lw=1.2, ms=4, label=lab)
    plt.plot([0, 1], [0, 1], ls=":", color="black")
    plt.xlim(0, 1); plt.ylim(0, 1)
    plt.xlabel("Predicted risk"); plt.ylabel("Observed proportion")
    plt.legend(frameon=False, fontsize=9); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "Fig2_Calibration.png"), dpi=600); plt.close()

    plt.figure(figsize=(6, 5))
    for y, p, lab, c in [(y_d, p_d, "Derivation", "#1f4e79"), (y_v, p_v, "Validation", "#c00000")]:
        dd = dca(y, p)
        plt.plot(dd.threshold, dd.net_benefit, lw=1.8, color=c, label=lab)
    dd_ost = dca(y_v, p_ost)
    plt.plot(dd_ost.threshold, dd_ost.net_benefit, lw=1.6, ls="--", color="#2ca02c", label="OST (validation)")
    prev = np.mean(y_v); th = np.arange(0.01, 0.61, 0.01)
    plt.plot(th, prev - (1 - prev) * th / (1 - th), ls="--", color="gray", lw=1, label="Treat all")
    plt.plot(th, np.zeros_like(th), ls=":", color="black", lw=1, label="Treat none")
    plt.ylim(-0.01, 0.10); plt.xlim(0, 0.4)
    plt.xlabel("Threshold probability"); plt.ylabel("Net benefit")
    plt.legend(frameon=False, fontsize=9); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "Fig3_DCA.png"), dpi=600); plt.close()

    # 森林图：连续变量按 1 SD 展示
    cc_ = coef[coef["variable"] != "const"].copy()
    sd_map = {}
    for v in SET:
        if v in ["race_white", "smoke_former", "smoke_current", "diabetes", "hypertension"]:
            sd_map[v] = 1.0
        else:
            sd_map[v] = float(der[v].std(ddof=0))
    units = {"age": 5, "BMXWT": 5, "BMXHT": 5, "vitd": 10, "alp": 10, "egfr": 10,
             "nlr": 1, "hgb": 1, "rdw": 1, "hdl": 10}
    rows_plot = []
    for v in SET:
        b = float(fit.params[v]); se = float(fit.bse[v])
        u = units.get(v, 1)
        base = LABELS.get(v, v).split(" (per")[0]
        rows_plot.append([base + (f" (per {u})" if u != 1 else ""),
                          np.exp(b * u), np.exp((b - 1.96 * se) * u), np.exp((b + 1.96 * se) * u)])
    fp = pd.DataFrame(rows_plot, columns=["lab", "or", "lo", "hi"]).iloc[::-1]
    plt.figure(figsize=(6.5, max(3.5, 0.42 * len(fp))))
    ypos = np.arange(len(fp))
    plt.errorbar(fp["or"], ypos, xerr=[fp["or"] - fp["lo"], fp["hi"] - fp["or"]],
                 fmt="o", color="#1f4e79", ecolor="#1f4e79", ms=4, lw=1.2)
    plt.axvline(1, ls=":", color="gray")
    plt.yticks(ypos, fp["lab"])
    plt.xscale("log"); plt.xlabel("Adjusted OR (95% CI, log scale)")
    plt.xticks([0.5, 0.75, 1, 1.5, 2, 3], ["0.5", "0.75", "1", "1.5", "2", "3"])
    plt.gca().xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "Fig4_Forest.png"), dpi=600); plt.close()

    plt.figure(figsize=(5.5, 4))
    plt.bar(iecv["held_out_cycle"], iecv["auc"], color="#1f4e79", alpha=0.85)
    plt.ylim(0.5, 1.0); plt.ylabel("AUC in held-out cycle")
    for i, v in enumerate(iecv["auc"]):
        plt.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "Fig5_IECV.png"), dpi=600); plt.close()

    print(json.dumps(res, indent=1, default=float))
    print(iecv.to_string(index=False))


if __name__ == "__main__":
    main()
