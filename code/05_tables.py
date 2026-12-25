# -*- coding: utf-8 -*-
"""05_tables.py：整理 Table 3（模型性能）与补充表。"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "results", "tables")
LOG = os.path.join(ROOT, "results", "logs")
MOD = os.path.join(ROOT, "results", "models")


def auc_ci(y, p, n_boot=1000, seed=2026):
    rng = np.random.default_rng(seed)
    auc = roc_auc_score(y, p)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return auc, lo, hi


def main():
    r = json.load(open(os.path.join(LOG, "performance.json")))
    der = pd.read_csv(os.path.join(MOD, "pred_derivation.csv"))
    val = pd.read_csv(os.path.join(MOD, "pred_validation.csv"))

    rows = []
    a, lo, hi = auc_ci(der.y.values, der.p.values)
    rows.append(["Derivation (2005-2010)", len(der), int(der.y.sum()),
                 f"{a:.3f} ({lo:.3f}-{hi:.3f})", f"{r['derivation']['cal_slope']:.2f}",
                 f"{r['derivation']['cal_intercept']:.2f}", f"{r['derivation']['brier']:.4f}",
                 f"{r['derivation']['mean_pred']*100:.1f} / {r['derivation']['observed']*100:.1f}"])
    a, lo, hi = auc_ci(val.y.values, val.p.values)
    sc_lo, sc_hi = r["validation"].get("cal_slope_ci", [np.nan, np.nan])
    ic_lo, ic_hi = r["validation"].get("cal_intercept_ci", [np.nan, np.nan])
    rows.append(["Temporal validation (2013-2018)", len(val), int(val.y.sum()),
                 f"{a:.3f} ({lo:.3f}-{hi:.3f})",
                 f"{r['validation']['cal_slope']:.2f} ({sc_lo:.2f}-{sc_hi:.2f})",
                 f"{r['validation']['cal_intercept']:.2f} ({ic_lo:.2f}-{ic_hi:.2f})",
                 f"{r['validation']['brier']:.4f}",
                 f"{r['validation']['mean_pred']*100:.1f} / {r['validation']['observed']*100:.1f}"])
    rows.append(["Validation, weighted model", len(val), int(val.y.sum()),
                 f"{r['validation_weighted_model']['auc']:.3f}", f"{r['validation_weighted_model']['cal_slope']:.2f}",
                 f"{r['validation_weighted_model']['cal_intercept']:.2f}",
                 f"{r['validation_weighted_model']['brier']:.4f}", ""])
    rows.append(["Validation, after intercept update", len(val), int(val.y.sum()),
                 f"{r['validation_recalibrated']['auc']:.3f}", f"{r['validation']['cal_slope']:.2f}",
                 "0.00 (by design)", f"{r['validation_recalibrated']['brier']:.4f}",
                 f"{r['validation_recalibrated']['mean_pred']*100:.1f} / {r['validation_recalibrated']['observed']*100:.1f}"])
    rows.append(["OST (validation)", len(val), int(val.y.sum()),
                 f"{r['OST_validation_auc']:.3f}", "", "", "", ""])

    t3 = pd.DataFrame(rows, columns=["Set", "n", "Events", "AUC (95% CI)", "Calibration slope",
                                     "Calibration intercept", "Brier score", "Mean predicted / observed (%)"])
    t3.to_csv(os.path.join(TAB, "Table3_performance.csv"), index=False, encoding="utf-8-sig")

    extra = pd.DataFrame([
        ["Optimism-corrected AUC (bootstrap, B=300)", f"{r['optimism']['auc_corrected']:.3f}"],
        ["DeLong test vs OST (validation)", f"z={r['delong_validation']['z']:.2f}, p={r['delong_validation']['p']:.4f}"],
        ["NRI vs OST (validation)", f"{r['NRI_vs_OST']['NRI']:.3f} ({r['NRI_vs_OST']['ci_low']:.3f} to {r['NRI_vs_OST']['ci_high']:.3f})"],
        ["IDI vs OST (validation)", f"{r['IDI_vs_OST']['estimate']:.4f} ({r['IDI_vs_OST']['ci_low']:.4f} to {r['IDI_vs_OST']['ci_high']:.4f})"],
        ["Sensitivity at 10% threshold", f"{r['threshold_0.10']['sensitivity']*100:.1f}%"],
        ["Specificity at 10% threshold", f"{r['threshold_0.10']['specificity']*100:.1f}%"],
        ["PPV / NPV at 10% threshold", f"{r['threshold_0.10']['ppv']*100:.1f}% / {r['threshold_0.10']['npv']*100:.1f}%"],
        ["Proportion flagged at 10% threshold", f"{r['threshold_0.10']['flagged_pct']:.1f}%"],
        ["Full 15-variable model AUC (derivation / validation)", f"{r['full15']['auc_derivation']:.3f} / {r['full15']['auc_validation']:.3f}"],
    ], columns=["Metric", "Value"])
    extra.to_csv(os.path.join(TAB, "Table3b_additional_metrics.csv"), index=False, encoding="utf-8-sig")
    print(t3.to_string(index=False))
    print(extra.to_string(index=False))


if __name__ == "__main__":
    main()
