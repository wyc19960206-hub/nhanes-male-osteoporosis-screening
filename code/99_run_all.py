# -*- coding: utf-8 -*-
"""99_run_all.py：按顺序运行全部分析脚本。"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
for s in ["01_download.py", "02_clean_merge.py", "03_cohort_baseline.py",
          "04_model_validation.py", "05_tables.py", "06_flow_figure.py",
          "07_revision_analyses.py"]:
    print("\n=== RUN", s, "===")
    r = subprocess.run([sys.executable, str(HERE / s)], cwd=str(HERE))
    if r.returncode != 0:
        print("FAILED:", s)
        sys.exit(r.returncode)
print("\nALL DONE")
