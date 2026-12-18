#!/usr/bin/env python3
"""The two matrix figures, in the matlab_fig_1 house style.

matlab_fig_1 draws line, marker and bar panels; a matrix of values is not one of
those, so these two are drawn with matplotlib and matched to the same look:
Arial (Liberation Sans is metric-compatible), 8 pt axes / 7 pt annotations,
0.6 pt black box, ticks inside, no chart junk. Sizes are the `col` and
`pair` boxes so they sit beside the generated panels without rescaling.
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_matlab_json import (METRICS, METHODS, BASELINES, ORDER, SHORT, DS, BB,
                                to_unit, composite_per_image, load)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "Nimbus Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
# Target the *whole* figure, colour bar included, at the shared box widths, so
# the PDF drops into a column beside the generated panels without stretching.
COL, PAIR = (3.44, 3.00), (3.44, 2.50)


def fig_heatmap(df, out):
    """Composite faithfulness for every map in every configuration."""
    cfgs = sorted({(d, b) for d, b in zip(df.dataset, df.backbone)})
    names = [m for m in ORDER if (df.attribution == m).any()]
    M = np.full((len(names), len(cfgs)), np.nan)
    for j, (d, b) in enumerate(cfgs):
        g = df[(df.dataset == d) & (df.backbone == b)]
        for i, m in enumerate(names):
            M[i, j] = g[g.attribution == m]["composite"].mean()
    fig, ax = plt.subplots(figsize=COL, layout="constrained")
    im = ax.imshow(M, cmap="cividis", aspect="auto")
    ax.set_xticks(range(len(cfgs)))
    ax.set_xticklabels([f"{DS[d]}\n{BB[b]}" for d, b in cfgs], fontsize=6.6)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([SHORT[m] for m in names], fontsize=7)
    ax.axhline(len(METHODS) - 0.5, color="w", lw=1.2)
    lo, hi = np.nanmin(M), np.nanmax(M)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = (M[i, j] - lo) / (hi - lo + 1e-12)
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.6,
                    color="black" if v > 0.55 else "white")
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Composite FEF", fontsize=8)
    cb.ax.tick_params(labelsize=7, direction="in")
    cb.outline.set_linewidth(0.6)
    fig.savefig(f"{out}/fig_heatmap.pdf", bbox_inches=None)
    plt.close(fig)
    print("   fig_heatmap")


def fig_metric_correlation(df, out):
    """Spearman correlations between the five metrics, attribution methods only."""
    for ds, g in df[~df.is_baseline].groupby("dataset"):
        U = pd.DataFrame({m: to_unit(m, g[m].to_numpy()) for m in METRICS})
        C = U.corr(method="spearman").to_numpy()
        fig, ax = plt.subplots(figsize=PAIR, layout="constrained")
        im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(METRICS)))
        ax.set_xticklabels(METRICS, rotation=35, ha="right", fontsize=7)
        ax.set_yticks(range(len(METRICS)))
        ax.set_yticklabels(METRICS, fontsize=7)
        for i in range(len(METRICS)):
            for j in range(len(METRICS)):
                ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=6.6,
                        color="white" if abs(C[i, j]) > 0.6 else "black")
        for s in ax.spines.values():
            s.set_linewidth(0.6)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Spearman $\\rho$", fontsize=8)
        cb.ax.tick_params(labelsize=7, direction="in")
        cb.outline.set_linewidth(0.6)
        fig.savefig(f"{out}/fig_metric_correlation_{ds}.pdf", bbox_inches=None)
        plt.close(fig)
        print(f"   fig_metric_correlation_{ds}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load(a.results)
    print("writing matrix figures:")
    fig_heatmap(df, a.out)
    fig_metric_correlation(df, a.out)
