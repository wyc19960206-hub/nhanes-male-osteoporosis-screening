# -*- coding: utf-8 -*-
"""
01_download.py
从 CDC NHANES 官网下载五个周期（2005-06, 2007-08, 2009-10, 2013-14, 2017-18）
的原始 XPT 数据文件到 data/raw/<cycle>/，并记录下载日志。

说明：1999-2004 年只有全身 DXA（DXX），没有股骨颈 BMD 文件（DXXFEM）；
      股骨颈 BMD 仅 2005-06 起提供，故建模周期从 2005-06 开始。
"""
import csv
import os
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
LOG = os.path.join(ROOT, "results", "logs", "download_log.csv")

CYCLES = {"D": "2005", "E": "2007", "F": "2009", "H": "2013", "J": "2017"}
FILES = ["DEMO", "BMX", "DXXFEM", "BIOPRO", "CBC", "GHB", "HDL", "TRIGLY",
         "TCHOL", "VID", "DIQ", "SMQ", "ALQ", "PAQ", "BPX", "BPQ", "OSQ"]


def download(url: str, dst: str) -> tuple[bool, str]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        with open(dst, "wb") as f:
            f.write(data)
        return True, str(len(data))
    except Exception as e:  # noqa
        return False, repr(e)


def main():
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    rows = []
    for suf, year in CYCLES.items():
        cyc_dir = os.path.join(RAW, f"{year}_{suf}")
        os.makedirs(cyc_dir, exist_ok=True)
        for name in FILES:
            fn = f"{name}_{suf}.xpt"
            dst = os.path.join(cyc_dir, fn)
            url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{fn}"
            if os.path.exists(dst) and os.path.getsize(dst) > 1000:
                rows.append([f"{year}_{suf}", fn, "cached", os.path.getsize(dst), ""])
                continue
            ok, info = download(url, dst)
            rows.append([f"{year}_{suf}", fn, "ok" if ok else "fail", info if ok else "", "" if ok else info])
            print(("OK  " if ok else "FAIL"), fn, info)
            time.sleep(0.2)
    with open(LOG, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cycle", "file", "status", "size_or_error", "note"])
        w.writerows(rows)
    print("done, log:", LOG)


if __name__ == "__main__":
    main()
