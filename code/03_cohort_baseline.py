# -*- coding: utf-8 -*-
"""
03_cohort_baseline.py
构建队列（男性、≥50 岁、股骨颈 BMD 有效），计算 T 值、定义骨质疏松，
输出 Table 1（加权基线特征）与队列流程图数据。
"""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
TAB = os.path.join(ROOT, "results", "tables")
LOG = os.path.join(ROOT, "results", "logs")
os.makedirs(TAB, exist_ok=True)

LABELS = {"age": "Age, years", "BMXWT": "Weight, kg", "BMXHT": "Height, cm", "bmi": "BMI, kg/m2",
          "pir": "Poverty income ratio", "vitd": "25(OH)D, nmol/L", "alb": "Albumin, g/dL",
          "alp": "ALP, U/L", "egfr": "eGFR, mL/min/1.73m2", "hba1c": "HbA1c, %", "nlr": "NLR",
          "hgb": "Hemoglobin, g/dL", "rdw": "RDW, %", "tc": "Total cholesterol, mg/dL", "hdl": "HDL-C, mg/dL"}
BINARY = {"diabetes": "Diabetes", "hypertension": "Hypertension"}

PREDICTORS = ["age", "race", "educ3", "pir", "bmi", "smoke", "diabetes", "hypertension",
              "vitd", "alb", "alp", "egfr", "hba1c", "nlr", "hgb", "rdw", "tc", "hdl"]
CONT = ["age", "BMXWT", "BMXHT", "bmi", "pir", "vitd", "alb", "alp", "egfr", "hba1c", "nlr", "hgb", "rdw", "tc", "hdl"]
CAT = ["race", "educ3", "smoke", "diabetes", "hypertension"]


def wmean(x, w):
    x = np.asarray(x, float); w = np.asarray(w, float)
    ok = ~np.isnan(x) & ~np.isnan(w)
    return np.sum(w[ok] * x[ok]) / np.sum(w[ok])


def wprop(x, w):
    x = np.asarray(x, float); w = np.asarray(w, float)
    ok = ~np.isnan(x) & ~np.isnan(w)
    return np.sum(w[ok] * (x[ok] == 1)) / np.sum(w[ok]) * 100


def main():
    d = pd.read_csv(os.path.join(PROC, "merged_raw.csv"), encoding="utf-8-sig", low_memory=False)
    # 参考人群：2005-2010 年 20-29 岁男性
    ref = d[(d["male"] == 1) & (d["age"].between(20, 29)) & d["cycle"].isin(["2005-06", "2007-08", "2009-10"])].dropna(subset=["DXXNKBMD"])
    mu, sd = ref["DXXNKBMD"].mean(), ref["DXXNKBMD"].std()
    print("young male reference: mean %.4f sd %.4f n %d" % (mu, sd, len(ref)))

    m = d[(d["male"] == 1) & (d["age"] >= 50) & d["DXXNKBMD"].notna()].copy()
    m["tscore"] = (m["DXXNKBMD"] - mu) / sd
    m["op"] = (m["tscore"] <= -2.5).astype(int)
    m["lowbmd"] = (m["tscore"] <= -1.0).astype(int)
    m["group"] = np.where(m["cycle"].isin(["2005-06", "2007-08", "2009-10"]), "Derivation", "Validation")
    m["wt"] = np.where(m["group"] == "Derivation", m["WTMEC2YR"] / 3, m["WTMEC2YR"] / 2)

    flow = {
        "men_ge50_with_bmd": int(len(m)),
        "derivation_n": int((m["group"] == "Derivation").sum()),
        "validation_n": int((m["group"] == "Validation").sum()),
        "derivation_events": int(m.loc[m["group"] == "Derivation", "op"].sum()),
        "validation_events": int(m.loc[m["group"] == "Validation", "op"].sum()),
        "derivation_complete": int(m.loc[m["group"] == "Derivation"].dropna(subset=PREDICTORS).shape[0]),
        "validation_complete": int(m.loc[m["group"] == "Validation"].dropna(subset=PREDICTORS).shape[0]),
        "derivation_complete_events": int(m.loc[m["group"] == "Derivation"].dropna(subset=PREDICTORS)["op"].sum()),
        "validation_complete_events": int(m.loc[m["group"] == "Validation"].dropna(subset=PREDICTORS)["op"].sum()),
    }
    print(flow)
    json.dump(flow, open(os.path.join(LOG, "flow_counts.json"), "w"), indent=1)

    # 完整病例主分析集
    cc = m.dropna(subset=PREDICTORS).copy()
    cc.to_csv(os.path.join(PROC, "cohort_completecase.csv"), index=False, encoding="utf-8-sig")
    m.to_csv(os.path.join(PROC, "cohort_all_with_bmd.csv"), index=False, encoding="utf-8-sig")

    # Table 1：derivation，按骨质疏松分组，加权
    der = cc[cc["group"] == "Derivation"].copy()
    rows = []
    for v in CONT:
        a = der.loc[der["op"] == 0, v]; b = der.loc[der["op"] == 1, v]
        wa = der.loc[der["op"] == 0, "wt"]; wb = der.loc[der["op"] == 1, "wt"]
        p = stats.ttest_ind(a.dropna(), b.dropna(), equal_var=False).pvalue
        rows.append([LABELS.get(v, v), "mean (SE)", f"{wmean(a, wa):.3f} ({a.std()/np.sqrt(a.notna().sum()):.3f})",
                     f"{wmean(b, wb):.3f} ({b.std()/np.sqrt(b.notna().sum()):.3f})",
                     f"{wmean(der[v], der['wt']):.3f}", f"{p:.4f}"])
    for v in CAT:
        if v in BINARY:
            a = (der.loc[der["op"] == 0, v] == 1).astype(float); b = (der.loc[der["op"] == 1, v] == 1).astype(float)
            wa = der.loc[der["op"] == 0, "wt"]; wb = der.loc[der["op"] == 1, "wt"]
            tab = pd.crosstab(der[v], der["op"])
            p = stats.chi2_contingency(tab)[1] if tab.shape[0] > 1 else np.nan
            rows.append([BINARY[v], "n (%)", f"{wprop(a, wa):.1f}", f"{wprop(b, wb):.1f}",
                         f"{wprop((der[v] == 1).astype(float), der['wt']):.1f}", f"{p:.4f}"])
            continue
        cats = [c for c in der[v].dropna().unique()]
        for c in cats:
            a = (der.loc[der["op"] == 0, v] == c).astype(float); b = (der.loc[der["op"] == 1, v] == c).astype(float)
            wa = der.loc[der["op"] == 0, "wt"]; wb = der.loc[der["op"] == 1, "wt"]
            tab = pd.crosstab(der[v], der["op"])
            try:
                p = stats.chi2_contingency(tab)[1]
            except Exception:
                p = np.nan
            rows.append([f"{v}={c}", "n (%)", f"{wprop(a, wa):.1f}", f"{wprop(b, wb):.1f}",
                         f"{wprop((der[v] == c).astype(float), der['wt']):.1f}", f"{p:.4f}"])
    t1 = pd.DataFrame(rows, columns=["Characteristic", "Statistic", "No osteoporosis", "Osteoporosis", "Overall", "P"])
    t1.to_csv(os.path.join(TAB, "Table1_baseline_derivation.csv"), index=False, encoding="utf-8-sig")
    print(t1.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
