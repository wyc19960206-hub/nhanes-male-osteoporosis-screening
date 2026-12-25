# -*- coding: utf-8 -*-
"""
02_clean_merge.py
读取 data/raw 下五个周期的 XPT，按 SEQN 合并为分析数据集，并派生变量。
输出：
  data/processed/merged_raw.csv
  results/logs/missingness.csv
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
LOG = os.path.join(ROOT, "results", "logs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(LOG, exist_ok=True)

CYCLES = [("2005", "D"), ("2007", "E"), ("2009", "F"), ("2013", "H"), ("2017", "J")]
CYCLE_LABEL = {"D": "2005-06", "E": "2007-08", "F": "2009-10", "H": "2013-14", "J": "2017-18"}


def rd(cyc_dir: str, name: str, suf: str, cols: list[str]) -> pd.DataFrame:
    f = os.path.join(cyc_dir, f"{name}_{suf}.xpt")
    d = pd.read_sas(f, format="xport", encoding="latin1")
    d.columns = [c.upper() for c in d.columns]
    keep = ["SEQN"] + [c for c in cols if c in d.columns]
    missing = [c for c in cols if c not in d.columns]
    if missing:
        print(f"  WARN {name}_{suf} missing cols: {missing}")
    return d[keep].copy()


def clean_num(s: pd.Series) -> pd.Series:
    """NHANES 7/9/77/99 等拒绝/不知道编码转缺失。"""
    x = pd.to_numeric(s, errors="coerce")
    x = x.where(~x.isin([7, 9, 77, 99, 777, 999, 7777, 9999]))
    return x


def main():
    frames = []
    for year, suf in CYCLES:
        cyc_dir = os.path.join(RAW, f"{year}_{suf}")
        print("cycle", year, suf)
        demo = rd(cyc_dir, "DEMO", suf, ["RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2",
                                         "INDFMPIR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"])
        bmx = rd(cyc_dir, "BMX", suf, ["BMXBMI", "BMXWT", "BMXHT", "BMXWAIST"])
        fem = rd(cyc_dir, "DXXFEM", suf, ["DXXNKBMD", "DXXOFBMD", "DXXTRBMD", "DXXINBMD", "DXXWDBMD"])
        bio = rd(cyc_dir, "BIOPRO", suf, ["LBXSAL", "LBXSAPSI", "LBXSCR", "LBXSCA", "LBXSPH",
                                          "LBXSUA", "LBXSGL"])
        cbc = rd(cyc_dir, "CBC", suf, ["LBXWBCSI", "LBXLYPCT", "LBXNEPCT", "LBXMCVSI",
                                       "LBXRDW", "LBXHGB"])
        ghb = rd(cyc_dir, "GHB", suf, ["LBXGH"])
        hdl = rd(cyc_dir, "HDL", suf, ["LBDHDD"])
        trg = rd(cyc_dir, "TRIGLY", suf, ["LBXTR", "LBDTRSI"])
        tch = rd(cyc_dir, "TCHOL", suf, ["LBXTC"])
        vid_cols = ["LBDVIDMS", "LBXVIDMS"]
        vid = rd(cyc_dir, "VID", suf, vid_cols)
        diq = rd(cyc_dir, "DIQ", suf, ["DIQ010"])
        smq = rd(cyc_dir, "SMQ", suf, ["SMQ020", "SMQ040"])
        alq = rd(cyc_dir, "ALQ", suf, ["ALQ130"])
        bpx = rd(cyc_dir, "BPX", suf, ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4",
                                       "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"])
        bpq = rd(cyc_dir, "BPQ", suf, ["BPQ020", "BPQ050A"])

        d = demo
        for x in [bmx, fem, bio, cbc, ghb, hdl, trg, tch, vid, diq, smq, alq, bpx, bpq]:
            d = d.merge(x, on="SEQN", how="left")
        d["cycle"] = CYCLE_LABEL[suf]
        d["suffix"] = suf
        frames.append(d)

    df = pd.concat(frames, ignore_index=True)

    # ---- 派生 ----
    df["age"] = clean_num(df["RIDAGEYR"])
    df["male"] = (df["RIAGENDR"] == 1).astype(int)
    df["race"] = df["RIDRETH1"].map({1: "Mexican American", 2: "Other Hispanic",
                                     3: "NH White", 4: "NH Black", 5: "Other"})
    df["educ"] = df["DMDEDUC2"].map({1: "<9th", 2: "9-11th", 3: "HS/GED",
                                     4: "Some college", 5: "College grad"})
    df["educ3"] = df["DMDEDUC2"].map({1: "<HS", 2: "<HS", 3: "HS/GED",
                                      4: ">HS", 5: ">HS"})
    df["pir"] = clean_num(df["INDFMPIR"])
    df["bmi"] = clean_num(df["BMXBMI"])
    df["waist"] = clean_num(df["BMXWAIST"])

    # 血压：可用的 1-4 次读数的均值
    sbp_cols = ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"]
    dbp_cols = ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]
    for c in sbp_cols + dbp_cols:
        df[c] = clean_num(df[c])
        df.loc[(df[c] <= 0) | (df[c] > 300), c] = np.nan
    df["sbp"] = df[sbp_cols].mean(axis=1, skipna=True)
    df["dbp"] = df[dbp_cols].mean(axis=1, skipna=True)

    # 吸烟
    df["smoke"] = np.select(
        [(df["SMQ020"] == 1) & (df["SMQ040"] == 1),
         (df["SMQ020"] == 1) & (df["SMQ040"] == 2),
         (df["SMQ020"] == 1) & (df["SMQ040"] == 3),
         df["SMQ020"] == 2],
        ["Current daily", "Current some", "Former", "Never"], default="Missing")
    df["smoke"] = df["smoke"].replace("Missing", np.nan)

    # 糖尿病
    df["hba1c"] = clean_num(df["LBXGH"])
    df["diq010"] = clean_num(df["DIQ010"])
    df["diabetes"] = np.where((df["diq010"] == 1) | (df["hba1c"] >= 6.5), 1,
                              np.where(df["diq010"] == 2, 0, np.nan))

    # 高血压
    df["bpq020"] = clean_num(df["BPQ020"])
    df["bpq050a"] = clean_num(df["BPQ050A"])
    df["hypertension"] = np.where((df["bpq020"] == 1) | (df["sbp"] >= 140) |
                                  (df["dbp"] >= 90) | (df["bpq050a"] == 1), 1,
                                  np.where(df["bpq020"] == 2, 0, np.nan))

    # 实验室
    df["alb"] = clean_num(df["LBXSAL"])
    df["alp"] = clean_num(df["LBXSAPSI"])
    df["scr"] = clean_num(df["LBXSCR"])
    df["ca"] = clean_num(df["LBXSCA"])
    df["ph"] = clean_num(df["LBXSPH"])
    df["ua"] = clean_num(df["LBXSUA"])
    df["glu"] = clean_num(df["LBXSGL"])
    df["wbc"] = clean_num(df["LBXWBCSI"])
    df["lympct"] = clean_num(df["LBXLYPCT"])
    df["neupct"] = clean_num(df["LBXNEPCT"])
    df["hgb"] = clean_num(df["LBXHGB"])
    df["mcv"] = clean_num(df["LBXMCVSI"])
    df["rdw"] = clean_num(df["LBXRDW"])
    df["tc"] = clean_num(df["LBXTC"])
    df["hdl"] = clean_num(df["LBDHDD"])
    df["tg"] = clean_num(df["LBXTR"])
    if "LBDVIDMS" in df.columns and "LBXVIDMS" in df.columns:
        df["vitd"] = clean_num(df["LBDVIDMS"].fillna(df["LBXVIDMS"]))
    elif "LBDVIDMS" in df.columns:
        df["vitd"] = clean_num(df["LBDVIDMS"])
    else:
        df["vitd"] = clean_num(df["LBXVIDMS"])

    # eGFR CKD-EPI 2021 (race-free), male only formula; female kept for completeness
    scr = df["scr"].astype(float)
    k = np.where(df["male"] == 1, 0.9, 0.7)
    alpha = np.where(df["male"] == 1, -0.302, -0.241)
    df["egfr"] = 142 * np.minimum(scr / k, 1) ** alpha * np.maximum(scr / k, 1) ** -1.200 \
                 * 0.9938 ** df["age"] * np.where(df["male"] == 1, 1.0, 1.012)

    # 炎症与代谢比值
    df["neut"] = df["wbc"] * df["neupct"] / 100
    df["lymph"] = df["wbc"] * df["lympct"] / 100
    df["nlr"] = df["neut"] / df["lymph"]
    df["tyg"] = np.log(df["tg"] * df["glu"] / 2)
    df["nonhdl"] = df["tc"] - df["hdl"]

    # 权重：pooled 5 cycles (2005-2018)
    df["wt_pool5"] = df["WTMEC2YR"] / 5.0
    df["wt_deriv"] = df["WTMEC2YR"] / 3.0   # 2005-2010
    df["wt_valid"] = df["WTMEC2YR"] / 2.0   # 2013-2018

    df.to_csv(os.path.join(OUT, "merged_raw.csv"), index=False, encoding="utf-8-sig")
    print("merged:", df.shape)

    # 缺失率：男性≥50 且股骨颈 BMD 有效
    m = df[(df["male"] == 1) & (df["age"] >= 50) & df["DXXNKBMD"].notna()].copy()
    vars_ = ["age", "race", "educ3", "pir", "bmi", "smoke", "diabetes", "hypertension",
             "vitd", "alb", "alp", "scr", "egfr", "ca", "ph", "ua", "glu", "hba1c",
             "wbc", "lympct", "neupct", "nlr", "hgb", "mcv", "rdw", "tc", "hdl", "tg", "tyg"]
    miss = []
    for v in vars_:
        miss.append([v, len(m), int(m[v].isna().sum()), round(m[v].isna().mean() * 100, 1)])
    pd.DataFrame(miss, columns=["variable", "n", "missing", "pct_missing"]).to_csv(
        os.path.join(LOG, "missingness.csv"), index=False, encoding="utf-8-sig")
    print(m.groupby("cycle").size())
    print(pd.DataFrame(miss, columns=["var", "n", "miss", "pct"]).to_string(index=False))


if __name__ == "__main__":
    main()
