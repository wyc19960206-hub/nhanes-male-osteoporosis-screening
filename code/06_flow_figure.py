# -*- coding: utf-8 -*-
"""06_flow_figure.py：绘制队列流程图 Figure S1。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "results", "figures")
f = json.load(open(os.path.join(ROOT, "results", "logs", "flow_counts.json")))


def box(ax, x, y, w, h, text, fc="#eef3f9", ec="#1f4e79", fs=10):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.2))


fig, ax = plt.subplots(figsize=(9, 7))
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

box(ax, 5, 9.2, 6.4, 0.9,
    f"NHANES 2005–2018 participants\n(n = 50,463)", fs=10)
arrow(ax, 5, 8.75, 5, 8.3)
box(ax, 5, 7.85, 6.6, 0.9,
    f"Men aged ≥50 years with valid femoral neck BMD\n(n = {f['men_ge50_with_bmd']:,})", fs=10)

# split
arrow(ax, 3.2, 7.4, 2.5, 6.9)
arrow(ax, 6.8, 7.4, 7.5, 6.9)
box(ax, 2.5, 6.3, 4.2, 1.0,
    f"Derivation: 2005–2010\n(n = {f['derivation_n']:,}; osteoporosis {f['derivation_events']})", fs=10)
box(ax, 7.5, 6.3, 4.2, 1.0,
    f"Temporal validation: 2013–2018\n(n = {f['validation_n']:,}; osteoporosis {f['validation_events']})", fs=10)

arrow(ax, 2.5, 5.8, 2.5, 5.2)
arrow(ax, 7.5, 5.8, 7.5, 5.2)
box(ax, 2.5, 4.6, 4.4, 0.95,
    f"Excluded for missing predictors\n(n = {f['derivation_n'] - f['derivation_complete']})", fc="#f7f7f7", ec="#777777", fs=9)
box(ax, 7.5, 4.6, 4.4, 0.95,
    f"Excluded for missing predictors\n(n = {f['validation_n'] - f['validation_complete']})", fc="#f7f7f7", ec="#777777", fs=9)

arrow(ax, 2.5, 4.1, 2.5, 3.5)
arrow(ax, 7.5, 4.1, 7.5, 3.5)
box(ax, 2.5, 2.8, 4.4, 1.0,
    f"Derivation cohort\n(n = {f['derivation_complete']:,}; osteoporosis {f['derivation_complete_events']})", fs=10)
box(ax, 7.5, 2.8, 4.4, 1.0,
    f"Validation cohort\n(n = {f['validation_complete']:,}; osteoporosis {f['validation_complete_events']})", fs=10)

ax.text(5, 0.6, "Osteoporosis: femoral neck T-score ≤ −2.5 (WHO criterion; young-adult male reference 20–29 y, mean 0.973 g/cm², SD 0.144)",
        ha="center", fontsize=8.5, color="#444444")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "FigS1_Flow.png"), dpi=600)
print("saved FigS1_Flow.png")
