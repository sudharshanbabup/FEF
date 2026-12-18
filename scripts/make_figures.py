#!/usr/bin/env python3
"""Regenerate every figure in the paper as a vector PDF from the result files.

Style: Okabe-Ito colour-blind-safe palette, sans-serif labels, IEEE
single-column widths, no chart junk.  Nothing here reads a hand-written value.
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from fef.metrics import METRICS
from fef.attributions import METHODS
from fef.baselines import BASELINES
from fef.composite import composite_per_image, to_unit
from fef.stats import bca_ci

OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9",
         "#F0E442", "#999999"]
CMETHOD = dict(zip(METHODS, OKABE))
CBASE = dict(zip(BASELINES, ["#BBBBBB", "#999999", "#777777"]))
SHORT = {"Grad-CAM": "Grad-CAM", "HiResCAM": "HiResCAM", "Grad-CAM++": "Grad-CAM++",
         "Score-CAM": "Score-CAM", "Integrated Gradients": "Int. Gradients",
         "GradientSHAP": "GradientSHAP", "Random": "Random",
         "Centre bias": "Centre bias", "Sobel edge": "Sobel edge"}
DSNAME = {"cxr": "ChestX-Det (radiography)", "isic": "ISIC 2017 (dermoscopy)"}
BBNAME = {"resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0"}
COL, DBL = 3.45, 7.16                     # IEEE column / double-column width (in)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


def save(fig, out, name):
    fig.savefig(f"{out}/{name}.pdf")
    plt.close(fig)
    print("  wrote", name + ".pdf")


def load(results):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{results}/*_per_instance.csv"))],
                   ignore_index=True)
    df = df.rename(columns={"map": "attribution"})
    df["composite"] = composite_per_image(df[list(METRICS)].to_dict("records"))
    return df


# --------------------------------------------------------------------------- #
def fig_leaderboard(df, out):
    ds_list = sorted(df.dataset.unique())
    fig, axes = plt.subplots(1, len(ds_list), figsize=(DBL, 2.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, ds_list):
        g = df[df.dataset == ds]
        names = [m for m in list(METHODS) + list(BASELINES) if (g.attribution == m).any()]
        stats = [bca_ci(g[g.attribution == m]["composite"].to_numpy()) for m in names]
        mean = np.array([s[0] for s in stats])
        err = np.array([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]])
        cols = [CMETHOD.get(m, CBASE.get(m)) for m in names]
        ax.bar(range(len(names)), mean, yerr=err, color=cols, edgecolor="black",
               linewidth=0.6, capsize=2.5, error_kw=dict(lw=0.8))
        ax.axvline(len(METHODS) - 0.5, color="black", ls=":", lw=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([SHORT[m] for m in names], rotation=38, ha="right")
        ax.set_title(DSNAME[ds])
        ax.set_ylim(0, max(mean) * 1.25)
    axes[0].set_ylabel("Composite FEF")
    fig.text(0.5, -0.28, "Attribution methods (left of the dotted line) versus "
             "attribution-free controls (right). Bars are means over all instances "
             "and both backbones; whiskers are 95 % BCa bootstrap intervals.",
             ha="center", fontsize=6.6, style="italic")
    save(fig, out, "fig_leaderboard")


def fig_metric_panels(df, out):
    ds_list = sorted(df.dataset.unique())
    fig, axes = plt.subplots(len(ds_list), len(METRICS),
                             figsize=(DBL, 1.5 * len(ds_list) + 0.9), sharex="col")
    axes = np.atleast_2d(axes)
    for i, ds in enumerate(ds_list):
        g = df[df.dataset == ds]
        for j, met in enumerate(METRICS):
            ax = axes[i, j]
            names = [m for m in list(METHODS) + list(BASELINES) if (g.attribution == m).any()]
            vals = [g[g.attribution == m][met].mean() for m in names]
            cols = [CMETHOD.get(m, CBASE.get(m)) for m in names]
            ax.barh(range(len(names))[::-1], vals, color=cols, edgecolor="black", linewidth=0.5)
            ax.set_title(met + ("\n(lower is better)" if met == "Deletion AUC" else ""),
                         fontsize=7)
            ax.set_yticks(range(len(names))[::-1])
            ax.set_yticklabels([SHORT[m] for m in names] if j == 0 else [], fontsize=6.4)
        axes[i, 0].set_ylabel(DSNAME[ds].split(" (")[0], fontsize=7.5)
    save(fig, out, "fig_metric_panels")


def fig_heatmap(df, out):
    configs = sorted({(d, b) for d, b in zip(df.dataset, df.backbone)})
    names = list(METHODS) + list(BASELINES)
    M = np.full((len(names), len(configs)), np.nan)
    for j, (d, b) in enumerate(configs):
        g = df[(df.dataset == d) & (df.backbone == b)]
        for i, m in enumerate(names):
            if (g.attribution == m).any():
                M[i, j] = g[g.attribution == m]["composite"].mean()
    fig, ax = plt.subplots(figsize=(COL + 0.55, 2.9))
    im = ax.imshow(M, cmap="cividis", aspect="auto")
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels([f"{DSNAME[d].split(' (')[0]}\n{BBNAME[b]}" for d, b in configs],
                       fontsize=6.4)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([SHORT[m] for m in names], fontsize=6.8)
    ax.axhline(len(METHODS) - 0.5, color="white", lw=1.4)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                lum = (M[i, j] - np.nanmin(M)) / (np.nanmax(M) - np.nanmin(M) + 1e-9)
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.4,
                        color="black" if lum > 0.55 else "white")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03).set_label("Composite FEF", fontsize=7)
    save(fig, out, "fig_heatmap")


def fig_curves(results, out):
    files = sorted(glob.glob(f"{results}/*_curves.npz"))
    fig, axes = plt.subplots(1, 2, figsize=(DBL, 2.4))
    acc = {}
    for f in files:
        z = np.load(f)
        for k in z.files:
            name, field = k.split("|")
            acc.setdefault((name, field), []).append(z[k])
    grid = np.mean(acc[(METHODS[0], "grid")], axis=0)
    for ax, field, ttl in zip(axes, ["deletion", "insertion"],
                              ["Deletion (remove most-attributed first)",
                               "Insertion (restore most-attributed first)"]):
        for m in list(METHODS) + list(BASELINES):
            if (m, field) not in acc:
                continue
            y = np.mean(acc[(m, field)], axis=0)
            ax.plot(grid, y, lw=1.8 if m in METHODS else 1.0,
                    ls="-" if m in METHODS else "--",
                    color=CMETHOD.get(m, CBASE.get(m)), label=SHORT[m])
        ax.set_xlabel("Fraction of image area perturbed")
        ax.set_title(ttl, fontsize=7.5)
    axes[0].set_ylabel("Predicted probability")
    axes[1].legend(ncol=2, fontsize=6, frameon=False, loc="lower right")
    save(fig, out, "fig_curves")


def fig_metric_correlation(df, out):
    ds_list = sorted(df.dataset.unique())
    fig, axes = plt.subplots(1, len(ds_list), figsize=(DBL, 2.6))
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, ds_list):
        g = df[(df.dataset == ds) & (~df.is_baseline)]
        U = pd.DataFrame({m: to_unit(m, g[m].to_numpy()) for m in METRICS})
        C = U.corr(method="spearman").to_numpy()
        im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(METRICS)))
        ax.set_xticklabels(METRICS, rotation=42, ha="right", fontsize=6.4)
        ax.set_yticks(range(len(METRICS)))
        ax.set_yticklabels(METRICS if ax is axes[0] else [], fontsize=6.4)
        for i in range(len(METRICS)):
            for j in range(len(METRICS)):
                ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(C[i, j]) > 0.6 else "black")
        ax.set_title(DSNAME[ds], fontsize=7.5)
        ax.grid(False)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02).set_label("Spearman $\\rho$", fontsize=7)
    save(fig, out, "fig_metric_correlation")


def fig_cfs_ablations(df, out):
    taus = sorted([c for c in df.columns if c.startswith("CFS@tau=")],
                  key=lambda c: float(c.split("=")[1]))
    tvals = [float(c.split("=")[1]) for c in taus]
    ctrl = [c for c in df.columns if c.startswith("CFS_") and c.endswith("_mask")]
    fig, axes = plt.subplots(1, 2, figsize=(DBL, 2.4))
    for m in METHODS:
        g = df[df.attribution == m]
        axes[0].plot(tvals, [g[c].mean() for c in taus], "o-", ms=3.5, lw=1.6,
                     color=CMETHOD[m], label=SHORT[m])
    for m in BASELINES:
        g = df[df.attribution == m]
        axes[0].plot(tvals, [g[c].mean() for c in taus], "s--", ms=2.6, lw=0.9,
                     color=CBASE[m], label=SHORT[m])
    axes[0].set_xlabel(r"Fixed binarisation threshold $\tau$ (fraction of pixels)")
    axes[0].set_ylabel("CFS")
    axes[0].legend(ncol=2, fontsize=5.8, frameon=False)
    axes[0].set_title("Threshold sensitivity", fontsize=7.5)

    labels = ["expert\nannotation"] + [c.replace("CFS_", "").replace("_mask", "") for c in ctrl]
    w = 0.8 / len(METHODS)
    for k, m in enumerate(METHODS):
        g = df[df.attribution == m]
        vals = [g["CFS"].mean()] + [g[c].mean() for c in ctrl]
        axes[1].bar(np.arange(len(vals)) + k * w - 0.4, vals, w, color=CMETHOD[m],
                    edgecolor="black", linewidth=0.4, label=SHORT[m])
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, fontsize=6.4)
    axes[1].set_ylabel("CFS")
    axes[1].set_title("Reference-mask robustness", fontsize=7.5)
    save(fig, out, "fig_cfs_ablations")


def fig_runtime(df, out):
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for m in METHODS:
        g = df[df.attribution == m]
        ax.scatter(np.median(g["attr_ms"]), g["composite"].mean(), s=42,
                   color=CMETHOD[m], edgecolor="black", linewidth=0.6, zorder=3)
        ax.annotate(SHORT[m], (np.median(g["attr_ms"]), g["composite"].mean()),
                    textcoords="offset points", xytext=(5, 3), fontsize=6.4)
    ax.set_xscale("log")
    ax.set_xlabel("Attribution time per image (ms, log scale, 2-thread CPU)")
    ax.set_ylabel("Composite FEF")
    save(fig, out, "fig_runtime")


def fig_sanity(results, out):
    fs = sorted(glob.glob(f"{results}/*_sanity_maps.csv"))
    if not fs:
        return
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    canon = {"intact": "intact", "logits+stage4": "output block",
             "logits+stage8": "output block", "\u2026+stage3": "+ upper stage",
             "\u2026+stage5": "+ upper stage", "\u2026+stage1": "+ lower stage",
             "all layers": "all layers"}
    d["depth"] = d["depth"].map(lambda x: canon.get(x, x))
    order = [x for x in ["intact", "output block", "+ upper stage", "+ lower stage",
                         "all layers"] if (d.depth == x).any()]
    fig, axes = plt.subplots(1, 2, figsize=(DBL, 2.4))
    for m in METHODS:
        g = d[d.method == m].groupby("depth")
        axes[0].plot(range(len(order)), [g.get_group(o)["spearman"].mean() for o in order],
                     "o-", ms=3.5, lw=1.6, color=CMETHOD[m], label=SHORT[m])
        axes[1].plot(range(len(order)), [g.get_group(o)["cfs"].mean() for o in order],
                     "o-", ms=3.5, lw=1.6, color=CMETHOD[m])
    for ax, yl, ttl in zip(axes, ["Spearman $\\rho$ with the intact map", "CFS"],
                           ["Do the maps change?", "Does the metric notice?"]):
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=25, ha="right", fontsize=6.4)
        ax.set_ylabel(yl)
        ax.set_title(ttl, fontsize=7.5)
        ax.axhline(0, color="black", lw=0.6)
    axes[0].legend(ncol=2, fontsize=6, frameon=False)
    fig.text(0.5, -0.12, "Cascading weight randomisation, output layer first.",
             ha="center", fontsize=6.6, style="italic")
    save(fig, out, "fig_sanity")


def fig_sensn_sweep(results, out):
    fs = sorted(glob.glob(f"{results}/*_sensn_sweep.csv"))
    if not fs:
        return
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for m in METHODS:
        g = d[d.method == m].groupby("n_frac")["sensitivity_n"]
        x = np.array(sorted(d.n_frac.unique()))
        mu = np.array([g.mean()[v] for v in x])
        se = np.array([g.sem()[v] for v in x])
        ax.plot(x * 100, mu, "o-", ms=3.5, lw=1.8, color=CMETHOD[m], label=SHORT[m])
        ax.fill_between(x * 100, mu - se, mu + se, color=CMETHOD[m], alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel("Subset size $n$ (% of image area, log scale)")
    ax.set_ylabel("Sensitivity-$n$ (Pearson $r$)")
    ax.legend(ncol=2, fontsize=6, frameon=False)
    save(fig, out, "fig_sensn_sweep")


def fig_cam_layer(results, out):
    fs = sorted(glob.glob(f"{results}/*_cam_layer.csv"))
    if not fs:
        return
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    cams = [m for m in METHODS if m in set(d.method)]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    x = np.arange(len(cams))
    ax.bar(x - 0.2, [d[d.method == m]["cfs_final"].mean() for m in cams], 0.38,
           color="#0072B2", edgecolor="black", lw=0.5, label="final conv. layer")
    ax.bar(x + 0.2, [d[d.method == m]["cfs_penultimate"].mean() for m in cams], 0.38,
           color="#E69F00", edgecolor="black", lw=0.5, label="penultimate stage")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m] for m in cams], rotation=25, ha="right", fontsize=6.6)
    ax.set_ylabel("CFS")
    ax.legend(fontsize=6.5, frameon=False)
    save(fig, out, "fig_cam_layer")


def fig_quality_sweep(results, out, pattern="*_quality_sweep.csv",
                      name="fig_quality_sweep", xlabel="Test macro AUROC"):
    fs = sorted(glob.glob(f"{results}/{pattern}"))
    if pattern == "*_quality_sweep.csv":
        fs = [f for f in fs if "_independent_" not in f]
    if not fs:
        return
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    agg = (d.groupby(["method", "is_control", "dataset", "backbone", "checkpoint"],
                     as_index=False)
             .agg(cfs=("cfs", "mean"), auroc=("test_auroc", "first")))
    cfgs = sorted({(r.dataset, r.backbone) for r in agg.itertuples()})
    fig, axes = plt.subplots(1, len(cfgs), figsize=(DBL, 2.4), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, (ds, bb) in zip(axes, cfgs):
        g = agg[(agg.dataset == ds) & (agg.backbone == bb)]
        for m in list(METHODS) + list(BASELINES):
            gm = g[g.method == m].sort_values("auroc")
            if gm.empty:
                continue
            ax.plot(gm["auroc"], gm["cfs"], "o-" if m in METHODS else "s--",
                    ms=3.6 if m in METHODS else 2.8,
                    lw=1.9 if m in METHODS else 1.0,
                    color=CMETHOD.get(m, CBASE.get(m)), label=SHORT[m])
        ax.set_xlabel(xlabel, fontsize=7)
        ax.set_title(f"{DSNAME[ds].split(' (')[0]} / {BBNAME[bb]}", fontsize=7)
        ax.tick_params(labelsize=6.2)
    axes[0].set_ylabel("CFS")
    axes[-1].legend(ncol=1, fontsize=5.2, frameon=False, loc="upper left")
    fig.text(0.5, -0.16, "Each panel is one configuration; points are training "
             "snapshots. Solid: attribution methods. Dashed: attribution-free controls, "
             "which never query the network and are exactly flat.",
             ha="center", fontsize=6.4, style="italic")
    save(fig, out, name)


def fig_cfs_margin(df, out):
    ds_list = sorted(df.dataset.unique())
    fig, axes = plt.subplots(1, len(ds_list), figsize=(DBL, 2.3))
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, ds_list):
        g = df[df.dataset == ds]
        ctrl = max(BASELINES, key=lambda m: g[g.attribution == m]["CFS"].mean())
        cv = g[g.attribution == ctrl].sort_values(["backbone", "instance"])["CFS"].to_numpy()
        names, mus, errs = [], [], [[], []]
        for m in METHODS:
            mv = g[g.attribution == m].sort_values(["backbone", "instance"])["CFS"].to_numpy()
            n = min(len(mv), len(cv))
            mu, lo, hi = bca_ci(mv[:n] - cv[:n])
            names.append(SHORT[m]); mus.append(mu)
            errs[0].append(mu - lo); errs[1].append(hi - mu)
        ax.barh(range(len(names))[::-1], mus, xerr=errs, color=[CMETHOD[m] for m in METHODS],
                edgecolor="black", linewidth=0.6, capsize=2.5, error_kw=dict(lw=0.8))
        ax.axvline(0, color="black", lw=0.9)
        ax.set_yticks(range(len(names))[::-1])
        ax.set_yticklabels(names if ax is axes[0] else [], fontsize=6.8)
        ax.set_xlabel(f"CFS margin over the {SHORT[ctrl].lower()} control")
        ax.set_title(DSNAME[ds], fontsize=7.5)
    save(fig, out, "fig_cfs_margin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load(a.results)
    fig_leaderboard(df, a.out)
    fig_metric_panels(df, a.out)
    fig_heatmap(df, a.out)
    fig_curves(a.results, a.out)
    fig_metric_correlation(df, a.out)
    fig_cfs_ablations(df, a.out)
    fig_runtime(df, a.out)
    fig_sanity(a.results, a.out)
    fig_sensn_sweep(a.results, a.out)
    fig_cam_layer(a.results, a.out)
    fig_quality_sweep(a.results, a.out)
    fig_quality_sweep(a.results, a.out, pattern="*_quality_independent_sweep.csv",
                      name="fig_quality_independent",
                      xlabel="Test macro AUROC (independent classifiers)")
    fig_cfs_margin(df, a.out)


if __name__ == "__main__":
    main()
