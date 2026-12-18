#!/usr/bin/env python3
"""Export every plotted figure of the paper as matlab_fig_1 panel JSON.

One JSON per panel in matlab/data/; `matlab_fig_1.m` turns each into a vector
PDF in the MATLAB letter style. Nothing here invents a number: every value is
aggregated from codes_5/results/*.csv with the same code the paper's tables use.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd

from scipy import stats

# Mirrors of fef.metrics / fef.attributions / fef.baselines / fef.composite /
# fef.stats, inlined so this exporter runs without torch. `tests/test_export.py`
# asserts they agree with the toolkit's own implementations.
METRICS = ("AOPC", "Deletion AUC", "Insertion AUC", "Sensitivity-n", "CFS")
METHODS = ("Grad-CAM", "HiResCAM", "Grad-CAM++", "Score-CAM",
           "Integrated Gradients", "GradientSHAP")
BASELINES = ("Random", "Centre bias", "Sobel edge")


def to_unit(metric, value):
    v = np.asarray(value, dtype=float)
    if metric in ("AOPC", "Sensitivity-n"):
        return np.clip((v + 1.0) / 2.0, 0.0, 1.0)
    if metric == "Deletion AUC":
        return np.clip(1.0 - v, 0.0, 1.0)
    return np.clip(v, 0.0, 1.0)


def composite_per_image(rows):
    return np.array([float(np.mean([to_unit(m, r[m]) for m in METRICS
                                    if m in r and np.isfinite(r[m])]))
                     for r in rows])


def bca_ci(x, n_boot=5000, ci=0.95, rng=None):
    """Bias-corrected and accelerated bootstrap CI for the mean."""
    rng = rng or np.random.default_rng(42)
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        m = float(np.mean(x)) if n else float("nan")
        return m, m, m
    theta = x.mean()
    boot = rng.choice(x, size=(n_boot, n), replace=True).mean(axis=1)
    prop = np.clip((boot < theta).mean(), 1e-6, 1 - 1e-6)
    z0 = stats.norm.ppf(prop)
    tot = x.sum()
    jack = (tot - x) / (n - 1)
    jm = jack.mean()
    num = ((jm - jack) ** 3).sum()
    den = 6.0 * (((jm - jack) ** 2).sum() ** 1.5)
    a = num / den if den > 0 else 0.0
    zl, zu = stats.norm.ppf((1 - ci) / 2), stats.norm.ppf((1 + ci) / 2)

    def adj(z):
        return float(np.clip(stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))), 0, 1))

    lo, hi = np.quantile(boot, [adj(zl), adj(zu)])
    return float(theta), float(lo), float(hi)

ORDER = list(METHODS) + list(BASELINES)
# Okabe-Ito, in the matlab_fig_1 order. One colour per map, fixed for the
# whole paper so a method looks the same in every figure.
PAL = {
    "Grad-CAM":             [0.000, 0.447, 0.698],   # blue
    "HiResCAM":             [0.835, 0.369, 0.000],   # vermillion
    "Grad-CAM++":           [0.000, 0.620, 0.451],   # bluish green
    "Score-CAM":            [0.482, 0.196, 0.580],   # purple
    "Integrated Gradients": [0.800, 0.475, 0.655],   # pink
    "GradientSHAP":         [0.902, 0.624, 0.000],   # amber
    "Random":               [0.600, 0.600, 0.600],
    "Centre bias":          [0.450, 0.450, 0.450],
    "Sobel edge":           [0.300, 0.300, 0.300],
}
MARK = {"Grad-CAM": "o", "HiResCAM": "s", "Grad-CAM++": "d", "Score-CAM": "^",
        "Integrated Gradients": "v", "GradientSHAP": "p",
        "Random": "none", "Centre bias": "none", "Sobel edge": "none"}
LINE = {"Grad-CAM": "-", "HiResCAM": "--", "Grad-CAM++": "-.", "Score-CAM": ":",
        "Integrated Gradients": "-", "GradientSHAP": "--",
        "Random": ":", "Centre bias": "--", "Sobel edge": "-."}
SHORT = {"Grad-CAM": "Grad-CAM", "HiResCAM": "HiResCAM", "Grad-CAM++": "Grad-CAM++",
         "Score-CAM": "Score-CAM", "Integrated Gradients": "Int. Grad.",
         "GradientSHAP": "GradSHAP", "Random": "Noise",
         "Centre bias": "Center prior", "Sobel edge": "Sobel"}
DS = {"cxr": "ChestX-Det", "isic": "ISIC 2017"}
BB = {"resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0"}
OUT = None


def w(panel):
    with open(f"{OUT}/{panel['name']}.json", "w") as f:
        json.dump(panel, f, indent=1)
    print("  ", panel["name"])



def grouped(name, groups, maps, vals, ylabel, layout="col", errs=None,
            legend_cols=3, ylim=None, xlabel="", hline=None, vsep=None,
            ytickformat="%.2f", title=""):
    """Grouped dot-and-whisker: few categories on x, the maps in the legend.

    Two reasons this is not a bar chart. Nine map names on a categorical axis
    crowd the tick labels at IEEE column width, so the factor with few levels
    goes on x and the maps carry the legend. And markers with whiskers show the
    interval directly, in the marker-and-line idiom of the rest of the figures.
    """
    S, G = len(maps), len(groups)
    span = 0.80
    ser = []
    for k, m in enumerate(maps):
        off = (k - (S - 1) / 2.0) * (span / max(S - 1, 1))
        xs = [g + 1 + off for g in range(G)]
        y = [float(v) for v in vals[m]]
        if errs:
            ser.append(dict(kind="errorbar", label=SHORT[m], x=xs, y=y,
                            err_lo=[float(v) for v in errs[m][0]],
                            err_hi=[float(v) for v in errs[m][1]],
                            color=PAL[m], marker=MARK[m] if MARK[m] != "none" else "o",
                            line="none"))
        else:
            ser.append(dict(label=SHORT[m], x=xs, y=y, color=PAL[m],
                            marker=MARK[m] if MARK[m] != "none" else "o",
                            line="none"))
    if hline is not None:
        ser.append(dict(kind="hline", y=hline, line="-", color=[0, 0, 0]))
    if vsep is not None:
        ser.append(dict(kind="vline", x=vsep, line="--"))
    p = dict(name=name, layout=layout, width_in=3.44 if layout == "col" else None,
             xlabel=xlabel, ylabel=ylabel,
             xlim=[0.40, G + 0.60], xticks=list(range(1, G + 1)),
             xticklabels=groups, ytickformat=ytickformat,
             legend_cols=legend_cols, series=ser)
    if p["width_in"] is None:
        del p["width_in"]
    if ylim:
        p["ylim"] = ylim
    if title:
        p["title"] = title
    w(p)


def series(m, x, y, **kw):
    s = dict(label=SHORT[m], x=list(map(float, x)), y=list(map(float, y)),
             color=PAL[m], marker=MARK[m], line=LINE[m])
    s.update(kw)
    return s


def load(results):
    df = pd.concat([pd.read_csv(f) for f in
                    sorted(glob.glob(f"{results}/*_per_instance.csv"))], ignore_index=True)
    df = df.rename(columns={"map": "attribution"})
    df["composite"] = composite_per_image(df[list(METRICS)].to_dict("records"))
    return df


# --------------------------------------------------------------------- panels
def p_leaderboard(df):
    """Composite per map, bars with 95 % BCa intervals; corpora on the x axis."""
    dss = sorted(df.dataset.unique())
    names = [m for m in ORDER if (df.attribution == m).any()]
    vals = {m: [] for m in names}
    errs = {m: ([], []) for m in names}
    for ds in dss:
        g = df[df.dataset == ds]
        for m in names:
            a, b, c = bca_ci(g[g.attribution == m]["composite"].to_numpy())
            vals[m].append(a); errs[m][0].append(a - b); errs[m][1].append(c - a)
    top = max(max(np.array(vals[m]) + np.array(errs[m][1])) for m in names)
    grouped("fig_leaderboard", [DS[d] for d in dss], names, vals,
            "Composite FEF", layout="col", errs=errs, legend_cols=3,
            ylim=[0.38, top * 1.10])


def p_curves(results):
    """Mean deletion and insertion curves, pooled over configurations."""
    acc = {}
    for f in sorted(glob.glob(f"{results}/*_curves.npz")):
        z = np.load(f)
        for k in z.files:
            name, field = k.split("|")
            acc.setdefault((name, field), []).append(z[k])
    grid = np.mean(acc[(METHODS[0], "grid")], axis=0)
    for field, lab in (("deletion", "Deletion"), ("insertion", "Insertion")):
        ser = [series(m, grid, np.mean(acc[(m, field)], axis=0))
               for m in ORDER if (m, field) in acc]
        w(dict(name=f"fig_{field}", layout="pair",
               xlabel="Fraction of image area perturbed",
               ylabel="Predicted probability", xlim=[0, 1],
               xticks=[0, 0.25, 0.5, 0.75, 1.0], xtickformat="%.2f",
               ytickformat="%.2f", legend_cols=2,
               title=f"{lab} (most attributed first)", series=ser))


def p_cfs_tau(df):
    """CFS under a fixed binarisation threshold, pooled over corpora."""
    cols = sorted([c for c in df.columns if c.startswith("CFS@tau=")],
                  key=lambda c: float(c.split("=")[1]))
    tau = [float(c.split("=")[1]) for c in cols]
    for ds, g in df.groupby("dataset"):
        ser = [series(m, tau, [g[g.attribution == m][c].mean() for c in cols])
               for m in ORDER if (g.attribution == m).any()]
        w(dict(name=f"fig_cfs_tau_{ds}", layout="pair",
               xlabel="Binarization threshold {\\it\\tau} (fraction of pixels)",
               ylabel="CFS", xticks=tau, xtickformat="%.2f", ytickformat="%.2f",
               legend_cols=2, title=DS[ds], series=ser))


def p_cfs_masks(df):
    """CFS against the expert annotation and three degraded references."""
    ctrl = [c for c in df.columns if c.startswith("CFS_") and c.endswith("_mask")]
    labs = ["expert"] + [c.replace("CFS_", "").replace("_mask", "") for c in ctrl]
    for ds, g in df.groupby("dataset"):
        vals = {m: [g[g.attribution == m]["CFS"].mean()] +
                   [g[g.attribution == m][c].mean() for c in ctrl] for m in METHODS}
        grouped(f"fig_cfs_masks_{ds}", labs, list(METHODS), vals, "CFS",
                layout="pair", legend_cols=2, xlabel="Reference mask",
                title=DS[ds])


def p_runtime(df):
    """Faithfulness against attribution cost."""
    ser, ann = [], []
    for m in METHODS:
        g = df[df.attribution == m]
        x, y = float(np.median(g["attr_ms"])), float(g["composite"].mean())
        ser.append(dict(label=SHORT[m], x=[x], y=[y], color=PAL[m],
                        marker=MARK[m], line="none"))
    w(dict(name="fig_runtime", layout="col", width_in=3.44, xscale="log",
           xlabel="Attribution time per image (ms)", ylabel="Composite FEF",
           xticks=[50, 100, 300, 1000, 3000],
           xticklabels=["50", "100", "300", "1000", "3000"],
           ytickformat="%.2f", legend_cols=2, series=ser))


def p_sanity(results):
    """Cascading weight randomisation: map similarity and metric response."""
    canon = {"intact": "intact", "logits+stage4": "output", "logits+stage8": "output",
             "…+stage3": "+upper", "…+stage5": "+upper",
             "…+stage1": "+lower", "all layers": "all"}
    order = ["intact", "output", "+upper", "+lower", "all"]
    d = pd.concat([pd.read_csv(f) for f in
                   sorted(glob.glob(f"{results}/*_sanity_maps.csv"))], ignore_index=True)
    d["depth"] = d["depth"].map(lambda x: canon.get(x, x))
    xs = list(range(1, len(order) + 1))
    for field, ylab, ttl in (("spearman", "Spearman {\\it\\rho} with intact map",
                              "Do the maps change?"),
                             ("cfs", "CFS", "Does the metric notice?")):
        ser = [series(m, xs, [d[(d.method == m) & (d.depth == o)][field].mean()
                              for o in order]) for m in METHODS]
        w(dict(name=f"fig_sanity_{field}", layout="pair",
               xlabel="Randomized blocks (output layer first)", ylabel=ylab,
               xlim=[0.8, len(order) + 0.2], xticks=xs, xticklabels=order,
               ytickformat="%.2f", legend_cols=2, title=ttl, series=ser))


def p_sensn(results):
    """Sensitivity-n against subset size, with +/- 1 s.e. bands."""
    d = pd.concat([pd.read_csv(f) for f in
                   sorted(glob.glob(f"{results}/*_sensn_sweep.csv"))], ignore_index=True)
    x = np.array(sorted(d.n_frac.unique())) * 100
    ser = []
    for m in METHODS:
        g = d[d.method == m].groupby("n_frac")["sensitivity_n"]
        mu = np.array([g.mean()[v / 100] for v in x])
        se = np.array([g.sem()[v / 100] for v in x])
        ser.append(series(m, x, mu, kind="errorbar",
                          err_lo=list(se), err_hi=list(se)))
    w(dict(name="fig_sensn", layout="col", width_in=3.44, xscale="log",
           xlabel="Subset size {\\itn} (% of image area)",
           ylabel="Sensitivity-{\\itn} (Pearson {\\itr})",
           xticks=list(x), xticklabels=[f"{v:g}" for v in x],
           ytickformat="%.2f", legend_cols=2, series=ser))


def p_cam_layer(results):
    """CAM target layer: terminal convolution versus penultimate stage."""
    d = pd.concat([pd.read_csv(f) for f in
                   sorted(glob.glob(f"{results}/*_cam_layer.csv"))], ignore_index=True)
    cams = [m for m in METHODS if m in set(d.method)]
    vals = {m: [d[d.method == m]["cfs_final"].mean(),
                d[d.method == m]["cfs_penultimate"].mean()] for m in cams}
    grouped("fig_cam_layer", ["final conv. layer", "penultimate stage"], cams, vals,
            "CFS", layout="col", legend_cols=2)


def p_quality(results, pattern, prefix, layout, xlab):
    """CFS against classifier quality, one panel per configuration."""
    fs = sorted(glob.glob(f"{results}/{pattern}"))
    if pattern.endswith("_quality_sweep.csv"):
        fs = [f for f in fs if "_independent_" not in f]
    if not fs:
        return
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    agg = (d.groupby(["dataset", "backbone", "checkpoint", "method", "is_control"],
                     as_index=False).agg(cfs=("cfs", "mean"), auroc=("test_auroc", "first")))
    for (ds, bb), g in agg.groupby(["dataset", "backbone"]):
        ser = []
        for m in ORDER:
            gm = g[g.method == m].sort_values("auroc")
            if gm.empty:
                continue
            sr = series(m, gm["auroc"], gm["cfs"])
            if m in BASELINES:          # flat by construction; styled by harmonize_figures.py
                sr["control"] = True
            ser.append(sr)
        w(dict(name=f"{prefix}_{ds}_{bb}", layout=layout, xlabel=xlab, ylabel="CFS",
               xtickformat="%.2f", ytickformat="%.2f", legend_cols=2,
               legend="northwest",
               title=f"{DS[ds]} / {BB[bb]}", series=ser))


def p_margin(df):
    """Paired CFS margin over the strongest attribution-free control."""
    dss = sorted(df.dataset.unique())
    vals = {m: [] for m in METHODS}
    errs = {m: ([], []) for m in METHODS}
    ctrls = []
    for ds in dss:
        g = df[df.dataset == ds]
        ctrl = max(BASELINES, key=lambda m: g[g.attribution == m]["CFS"].mean())
        ctrls.append(ctrl)
        cv = g[g.attribution == ctrl].sort_values(["backbone", "instance"])["CFS"].to_numpy()
        for m in METHODS:
            mv = g[g.attribution == m].sort_values(["backbone", "instance"])["CFS"].to_numpy()
            n = min(len(mv), len(cv))
            a, b, c = bca_ci(mv[:n] - cv[:n])
            vals[m].append(a); errs[m][0].append(a - b); errs[m][1].append(c - a)
    grouped("fig_margin", [DS[d] for d in dss], list(METHODS), vals,
            f"CFS margin over {ctrls[0].lower()}", layout="col", errs=errs,
            legend_cols=3, hline=0.0)


def p_granularity(results, df):
    """Patch versus single-pixel perturbation units on the same instances."""
    gf = sorted(glob.glob(f"{results}/granularity/*_per_instance.csv"))
    if not gf:
        return
    gd = pd.concat([pd.read_csv(f) for f in gf], ignore_index=True)
    gd = gd.rename(columns={"map": "attribution"})
    gd["composite"] = composite_per_image(gd[list(METRICS)].to_dict("records"))
    ref = df[(df.dataset == gd.dataset.iloc[0]) & (df.backbone == gd.backbone.iloc[0]) &
             (df.instance < gd.instance.nunique())]
    names = [m for m in ORDER if (gd.attribution == m).any()]
    vals = {m: [ref[ref.attribution == m]["AOPC"].mean(),
                gd[gd.attribution == m]["AOPC"].mean()] for m in names}
    grouped("fig_granularity", ["16$\\times$16 patch units", "single-pixel units"],
            names, vals, "AOPC", layout="col", legend_cols=3)


def p_removal(results, df):
    """Corpus-mean versus blur removal operator."""
    rf = sorted(glob.glob(f"{results}/removal/*_per_instance.csv"))
    if not rf:
        return
    rd = pd.concat([pd.read_csv(f) for f in rf], ignore_index=True)
    rd = rd.rename(columns={"map": "attribution"})
    rd["composite"] = composite_per_image(rd[list(METRICS)].to_dict("records"))
    ref = df[(df.dataset == rd.dataset.iloc[0]) & (df.backbone == rd.backbone.iloc[0]) &
             (df.instance < rd.instance.nunique())]
    names = [m for m in ORDER if (rd.attribution == m).any()]
    vals = {m: [ref[ref.attribution == m]["composite"].mean(),
                rd[rd.attribution == m]["composite"].mean()] for m in names}
    grouped("fig_removal", ["corpus-mean removal", "blur removal"], names, vals,
            "Composite FEF", layout="col", legend_cols=3, ylim=[0.38, 0.53])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    df = load(a.results)
    print("writing matlab_fig_1 panels:")
    p_leaderboard(df)
    p_curves(a.results)
    p_cfs_tau(df)
    p_cfs_masks(df)
    p_runtime(df)
    p_sanity(a.results)
    p_sensn(a.results)
    p_cam_layer(a.results)
    p_quality(a.results, "*_quality_sweep.csv", "fig_quality", "pair",
              "Test macro AUROC")
    p_quality(a.results, "*_quality_independent_sweep.csv", "fig_qualind", "pair",
              "Test macro AUROC (independent models)")
    p_margin(df)
    p_granularity(a.results, df)
    p_removal(a.results, df)
    json.dump({k: PAL[k] for k in ORDER}, open(f"{os.path.dirname(OUT)}/palette.json", "w"),
              indent=1)
    print("palette.json written")
