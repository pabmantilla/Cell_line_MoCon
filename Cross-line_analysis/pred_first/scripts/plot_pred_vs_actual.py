#!/usr/bin/env python3
"""Plot predicted vs actual activity for each cell-line model."""

import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "joint_results"
CSV = RESULTS_DIR / "joint_library_predictions.csv"

MODELS = [
    {"pred": "k562_pred",  "actual": "K562_log2FC",  "label": "K562"},
    {"pred": "hepg2_pred", "actual": "HepG2_log2FC", "label": "HepG2"},
    {"pred": "wtc11_pred", "actual": "WTC11_log2FC", "label": "WTC11"},
]

df = pd.read_csv(CSV)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, m in zip(axes, MODELS):
    mask = df[m["pred"]].notna() & df[m["actual"]].notna()
    x = df.loc[mask, m["actual"]].values
    y = df.loc[mask, m["pred"]].values

    r, _ = pearsonr(x, y)
    rho, _ = spearmanr(x, y)

    ax.scatter(x, y, alpha=0.05, s=1, rasterized=True)
    lims = [min(x.min(), y.min()), max(x.max(), y.max())]
    ax.plot(lims, lims, "r--", linewidth=0.8)
    ax.set_xlabel("Actual log2(RNA/DNA)")
    ax.set_ylabel("Predicted")
    ax.set_title(f"{m['label']} (r={r:.3f}, ρ={rho:.3f})")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.text(0.05, 0.95, f"n={mask.sum():,}", transform=ax.transAxes,
            va="top", fontsize=8, color="gray")

plt.suptitle("AlphaGenome FT: Predicted vs Actual (Joint Library)", fontsize=13)
plt.tight_layout()
out = RESULTS_DIR / "pred_vs_actual.png"
plt.savefig(out, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")
