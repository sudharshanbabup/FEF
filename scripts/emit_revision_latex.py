#!/usr/bin/env python3
"""Emit the LaTeX macros and tables of the version_8 revision.

Reads (all under --results):
    revision_summary.json          scripts/run_revision_analyses.py
    reliability_summary.json       scripts/run_reliability.py
    spatial_priors_summary.json    scripts/run_spatial_priors.py
    spatial_priors_per_instance.csv
    v8_runs/*_per_instance.csv     scripts/run_evaluation.py on the revision models
    v8_runs/revision_metrics.json  scripts/train_revision_models.py
and the main per-instance score files. Writes numbers_revision.tex and the
tab_*.tex files into --out. No number in the revision text is typed by hand.
"""
from __future__ import annotations
import re
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from scipy import stats

from scripts.run_revision_analyses import (load_main, cluster_index, cluster_boot_mean,
                                           image_level, wilcoxon_p, holm, METHODS, MAPS)

DISP = {"Grad-CAM": "Grad-CAM", "HiResCAM": "HiResCAM", "Grad-CAM++": "Grad-CAM{+}{+}",
        "Score-CAM": "Score-CAM", "Integrated Gradients": "Integrated Gradients",
        "GradientSHAP": "GradientSHAP", "Random": "Uniform noise",
        "Centre bias": "Center prior", "Sobel edge": "Sobel edges"}
PRIOR_DISP = {"Centre, sigma 0.125": "Center, $\\sigma=0.125$",
              "Centre, sigma 0.25 (protocol)": "Center, $\\sigma=0.25$ (protocol)",
              "Centre, sigma 0.5": "Center, $\\sigma=0.5$",
              "Horizontal band": "Horizontal anisotropic",
              "Vertical band": "Vertical anisotropic",
              "Training prior, pooled": "Training annotations, pooled",
              "Training prior, class": "Training annotations, same class",
              "Random rectangle, area matched": "Random rectangle, class area",
              "Image intensity": "Gray level intensity",
              "Inverted intensity": "Inverted gray level",
              "Sobel edge": "Sobel edges"}
PRIOR_SHORT = {"Training prior, class": "the class prior from training annotations",
               "Training prior, pooled": "the pooled prior from training annotations",
               "Centre, sigma 0.25 (protocol)": "the center prior",
               "Centre, sigma 0.125": "the center prior", "Centre, sigma 0.5": "the center prior",
               "Vertical band": "the vertical anisotropic prior",
               "Horizontal band": "the horizontal anisotropic prior"}
DS = {"cxr": "Cxr", "isic": "Isic"}
SHORTM = {"Grad-CAM": "GC", "HiResCAM": "HiRes", "Grad-CAM++": "GC{+}{+}", "Score-CAM": "Score",
          "Integrated Gradients": "IG", "GradientSHAP": "SHAP"}
DSNAME = {"cxr": "ChestX-Det", "isic": "ISIC 2017"}


def f3(x):
    return f"{x:.3f}"


def s3(x):
    """signed, with a real minus sign in math mode"""
    return f"${x:+.3f}$".replace("-", "-")


def m(name, val):
    val = str(val)
    if re.match(r"-\d", val):  # a true minus sign in text and math mode
        val = "\\ensuremath{-}" + val[1:]
    return f"\\newcommand{{\\{name}}}{{{val}}}\n"


def pfmt(p):
    if p >= 0.001:
        return f"{p:.3f}"
    e = int(np.floor(np.log10(p)))
    return f"${p / 10 ** e:.1f}\\times10^{{{e}}}$"


def ci(lo, hi):
    return f"[${lo:+.3f}$, ${hi:+.3f}$]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = json.load(open(os.path.join(a.results, "revision_summary.json")))
    S = json.load(open(os.path.join(a.results, "reliability_summary.json")))
    os.makedirs(a.out, exist_ok=True)
    T = ""
    rng = np.random.default_rng(42)

    # ------------------------------------------------ clustered inference
    C = R["clustered"]
    for ds, D in DS.items():
        c = C[ds]
        T += m(f"ClNImg{D}", c["n_images"])
        T += m(f"ClNRows{D}", c["n_rows"])
        T += m(f"ClWidth{D}", f"{c['ci_width_ratio_mean']:.2f}")
        T += m(f"ClNSig{D}", c["n_sig_pairs"])
        cm = c["cfs_margin"]
        best = max(METHODS, key=lambda k: cm[k]["mean"])
        T += m(f"ClBestMargin{D}", DISP[best])
        T += m(f"ClBestMarginVal{D}", f"{cm[best]['mean']:+.3f}")
        T += m(f"ClBestMarginLo{D}", f"{cm[best]['lo']:+.3f}")
        T += m(f"ClBestMarginHi{D}", f"{cm[best]['hi']:+.3f}")
        T += m(f"ClBestMarginP{D}", pfmt(cm[best]["p_holm"]))
        T += m(f"ClNNeg{D}", sum(cm[k]["hi"] < 0 for k in METHODS))
        T += m(f"ClNPos{D}", sum(cm[k]["lo"] > 0 for k in METHODS))
        fm = c["fef_margin"]
        T += m(f"ClNCompAbove{D}", sum(fm[k]["lo"] > 0 for k in METHODS))
        T += m(f"ClNCompBelow{D}", sum(fm[k]["hi"] < 0 for k in METHODS))

    # ------------------------------------------------ leaderboard, clustered
    d = load_main(a.results)
    L = ["\\begin{tabular}{@{}l" + "ccccc" * 2 + "@{}}", "\\toprule",
         "& \\multicolumn{5}{c}{ChestX-Det} & \\multicolumn{5}{c}{ISIC 2017} \\\\",
         "\\cmidrule(lr){2-6}\\cmidrule(l){7-11}",
         "Map & AOPC$\\uparrow$ & Del.$\\downarrow$ & Ins.$\\uparrow$ & Sens.$\\uparrow$ & CFS$\\uparrow$ "
         "& AOPC$\\uparrow$ & Del.$\\downarrow$ & Ins.$\\uparrow$ & Sens.$\\uparrow$ & CFS$\\uparrow$ \\\\",
         "\\midrule"]
    for mp in MAPS:
        cells = []
        for ds in DS:
            s = d[(d.dataset == ds) & (d["map"] == mp)]
            for col in ["AOPC", "Deletion AUC", "Insertion AUC", "Sensitivity-n", "CFS"]:
                cells.append(f"{s[col].mean():.3f}")
        if mp == "Random":
            L.append("\\midrule")
        L.append(DISP[mp] + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(a.out, "tab_components.tex"), "w").write("\n".join(L) + "\n")

    # ------------------------------------------------ margins table (main)
    P = None
    pp = os.path.join(a.results, "spatial_priors_summary.json")
    if os.path.exists(pp):
        P = json.load(open(pp))
    L = ["\\begin{tabular}{@{}l" + "rcc" * (2 if P else 1) * 1 + "@{}}"]
    # columns: per corpus: vs center prior (mean [CI], p) and vs strongest prior (mean [CI], p)
    L = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
         "& \\multicolumn{2}{c}{ChestX-Det} & \\multicolumn{2}{c}{ISIC 2017} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
         "Method & vs center prior & vs class prior & vs center prior & vs class prior \\\\",
         "\\midrule"]
    for mp in METHODS:
        row = [DISP[mp]]
        for ds in DS:
            r = C[ds]["cfs_margin"][mp]
            row.append(f"${r['mean']:+.3f}$ {ci(r['lo'], r['hi'])}")
            if P:
                q = [x for x in P[ds]["margins_vs_strongest"] if x["map"] == mp][0]
                row.append(f"${q['mean']:+.3f}$ {ci(q['lo'], q['hi'])}")
            else:
                row.append("n/a")
        L.append(" & ".join(row) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(a.out, "tab_margins.tex"), "w").write("\n".join(L) + "\n")

    # ------------------------------------------------ spatial priors
    if P:
        pi = pd.read_csv(os.path.join(a.results, "spatial_priors_per_instance.csv"))
        L = ["\\begin{tabular}{@{}lcc@{}}", "\\toprule",
             "Control (no attribution) & ChestX-Det & ISIC 2017 \\\\", "\\midrule"]
        order = list(PRIOR_DISP)
        for pr in order:
            cells = []
            for ds in DS:
                s = pi[(pi.dataset == ds) & (pi.prior == pr)]
                _, g = cluster_index((ds + "/" + s.image_id.astype(str)).values)
                mu, lo, hi = cluster_boot_mean(s.CFS.values, g, rng, n=2000)
                bold = pr == P[ds]["strongest"]
                v = f"{mu:.3f}"
                cells.append(f"\\textbf{{{v}}}" if bold else v)
            L.append(PRIOR_DISP[pr] + " & " + " & ".join(cells) + " \\\\")
        L.append("\\midrule")
        for ds_ in ["Best method"]:
            cells = []
            for ds in DS:
                cells.append(f"{max(d[(d.dataset == ds) & (d['map'] == k)]['CFS'].mean() for k in METHODS):.3f}")
            L.append("Best attribution method & " + " & ".join(cells) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(a.out, "tab_priors.tex"), "w").write("\n".join(L) + "\n")
        for ds, D in DS.items():
            st = P[ds]["strongest"]
            T += m(f"PrStrong{D}", PRIOR_SHORT.get(st, PRIOR_DISP[st]))
            T += m(f"PrStrongCFS{D}", f"{P[ds]['prior_means'][st]:.3f}")
            T += m(f"PrCenterCFS{D}", f"{P[ds]['prior_means']['Centre, sigma 0.25 (protocol)']:.3f}")
            T += m(f"PrIntensityCFS{D}", f"{P[ds]['prior_means']['Image intensity']:.3f}")
            T += m(f"PrInvIntensityCFS{D}", f"{P[ds]['prior_means']['Inverted intensity']:.3f}")
            T += m(f"PrPooledCFS{D}", f"{P[ds]['prior_means']['Training prior, pooled']:.3f}")
            T += m(f"PrBestMethodCFS{D}", f"{max(d[(d.dataset == ds) & (d['map'] == k)]['CFS'].mean() for k in METHODS):.3f}")
            T += m(f"PrRectCFS{D}", f"{P[ds]['prior_means']['Random rectangle, area matched']:.3f}")
            mg = P[ds]["margins_vs_strongest"]
            T += m(f"PrNPos{D}", sum(x["lo"] > 0 for x in mg))
            T += m(f"PrNNeg{D}", sum(x["hi"] < 0 for x in mg))
            b = max(mg, key=lambda x: x["mean"])
            T += m(f"PrBest{D}", DISP[b["map"]])
            T += m(f"PrBestVal{D}", f"{b['mean']:+.3f}")
            T += m(f"PrBestLo{D}", f"{b['lo']:+.3f}")
            T += m(f"PrBestHi{D}", f"{b['hi']:+.3f}")
            nb = sum(v >= max(d[(d.dataset == ds) & (d['map'] == k)]['CFS'].mean() for k in METHODS)
                     for v in P[ds]["prior_means"].values())
            T += m(f"PrNAboveBest{D}", nb)
        iso = max(P[ds]["isotropic_max_abs_diff"] for ds in DS)
        e = int(np.floor(np.log10(iso)))
        T += m("PrIsoDiff", f"{iso / 10 ** e:.0f}\\times10^{{{e}}}")
        T += m("PrNControls", len(PRIOR_DISP) + 1)

    # ------------------------------------------------ weighting
    W = R["weighting"]
    L = ["\\begin{tabular}{@{}ccccccc@{}}", "\\toprule",
         "& \\multicolumn{3}{c}{ChestX-Det} & \\multicolumn{3}{c}{ISIC 2017} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
         "$\\alpha$ & Top map & Prior rank & $n$ above & Top map & Prior rank & $n$ above \\\\",
         "\\midrule"]
    for al in ["0.0", "0.25", "0.5", "0.75", "0.8", "1.0"]:
        row = [al if al != "0.8" else "0.8 (equal)"]
        for ds in DS:
            w = W[ds][al]
            row += [DISP[w["top"]], str(w["centre_rank"]), str(w["n_methods_sig_above_centre"])]
        L.append(" & ".join(row) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(a.out, "tab_weighting.tex"), "w").write("\n".join(L) + "\n")
    for ds, D in DS.items():
        taus = [W[ds][al]["kendall_vs_equal"] for al in W[ds]]
        T += m(f"WtMinTau{D}", f"{min(taus):.2f}")
        T += m(f"WtNSigQuarter{D}", W[ds]["0.25"]["n_methods_sig_above_centre"])
        T += m(f"WtNSigEqual{D}", W[ds]["0.8"]["n_methods_sig_above_centre"])
        T += m(f"WtNSigFid{D}", W[ds]["1.0"]["n_methods_sig_above_centre"])
        T += m(f"WtTopZero{D}", DISP[W[ds]["0.0"]["top"]])
        T += m(f"WtTopFid{D}", DISP[W[ds]["1.0"]["top"]])

    # ------------------------------------------------ per finding
    pf = R["per_finding"]
    T += m("PfNTests", pf["n_tests"]); T += m("PfNClasses", pf["n_classes"])
    T += m("PfNSigPos", pf["n_sig_holm_pos"]); T += m("PfNSigNeg", pf["n_sig_holm_neg"])
    T += m("PfNCIPos", pf["n_ci_above_zero"]); T += m("PfNBestPos", pf["n_classes_best_mean_pos"])
    T += m("PfInSample", f"{pf['split_half']['insample_margin']:+.3f}")
    T += m("PfHeldOut", f"{pf['split_half']['heldout_margin']:+.3f}")
    T += m("PfFracPos", f"{100 * pf['split_half']['frac_heldout_positive']:.0f}")
    rows = sorted(pf["rows"], key=lambda r: (r["cls"], METHODS.index(r["map"])))
    L = ["\\begin{tabular}{@{}l" + "c" * 6 + "@{}}", "\\toprule",
         "Finding ($n$ images) & " + " & ".join(DISP[k] for k in METHODS) + " \\\\", "\\midrule"]
    for cls in sorted({r["cls"] for r in rows}):
        rr = [r for r in rows if r["cls"] == cls]
        cells = []
        for r in rr:
            star = "$^{*}$" if r["p_holm"] < 0.05 else ""
            cells.append(f"${r['mean']:+.3f}${star}")
        L.append(f"{cls} ({rr[0]['n_images']}) & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(a.out, "tab_perfinding.tex"), "w").write("\n".join(L) + "\n")

    # ------------------------------------------------ pairwise, clustered (both datasets side by side)
    SH = {"Grad-CAM": "GC", "HiResCAM": "HiRes", "Grad-CAM++": "GC{+}{+}", "Score-CAM": "Score",
          "Integrated Gradients": "IG", "GradientSHAP": "SHAP"}
    L = ["\\begin{tabular}{@{}l" + "cccc" * 2 + "@{}}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{DSNAME[ds]}}}" for ds in DS) + " \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
         "Pair" + " & Mean diff. [95\\% CI] & Median & $r_{rb}$ & $p_{\\mathrm{Holm}}$" * 2 + " \\\\",
         "\\midrule"]
    P = {ds: {(r["a"], r["b"]): r for r in C[ds]["pairs"]} for ds in DS}
    for (ka, kb) in [(r["a"], r["b"]) for r in C["cxr"]["pairs"]]:
        cells = []
        for ds in DS:
            r = P[ds][(ka, kb)]
            cells.append(f"${r['mean']:+.3f}$ {ci(r['lo'], r['hi'])} & ${r['median']:+.3f}$ "
                         f"& ${r['r_rb']:+.2f}$ & {pfmt(r['p_holm'])}")
        L.append(f"{SH[ka]} vs {SH[kb]} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(a.out, "tab_pairs_clustered.tex"), "w").write("\n".join(L) + "\n")

    # ------------------------------------------------ seeds
    SD = R["seeds"]
    for ds, D in DS.items():
        t = SD[ds]["kendall_between_seeds"]
        T += m(f"SdTauMin{D}", f"{min(t):.2f}"); T += m(f"SdTauMax{D}", f"{max(t):.2f}")
        T += m(f"SdNSig{D}", sum(v["n_sig_above"] for v in SD[ds]["seeds"].values()))
        T += m(f"SdNInst{D}", SD[ds]["seeds"]["seed 104"]["n"])

    # ------------------------------------------------ reliability gate (extended)
    Wn = S["within"]; X = S["transfer"]
    sm = "Single map (no agreement)"
    for ds, D in DS.items():
        w = Wn[sm][ds]
        T += m(f"RelSingleAuc{D}", f3(w["auroc"]))
        T += m(f"RelSingleLo{D}", f3(w["auroc_ci"][0])); T += m(f"RelSingleHi{D}", f3(w["auroc_ci"][1]))
        T += m(f"RelBrier{D}", f3(w["brier"])); T += m(f"RelBrierRef{D}", f3(w["brier_ref"]))
        T += m(f"RelEce{D}", f3(w["ece"])); T += m(f"RelSlope{D}", f"{w['cal_slope']:.2f}")
        T += m(f"RelSens{D}", f"{w['sens']:.2f}"); T += m(f"RelSpec{D}", f"{w['spec']:.2f}")
        T += m(f"RelFidMethAuc{D}", f3(Wn["Fidelity + method identity"][ds]["auroc"]))
    for k, D in [("cxr->isic", "CtoI"), ("isic->cxr", "ItoC")]:
        t = X[sm][k]
        T += m(f"RelSingleTr{D}", f3(t["auroc"]))
        T += m(f"RelSingleTrLo{D}", f3(t["auroc_ci"][0])); T += m(f"RelSingleTrHi{D}", f3(t["auroc_ci"][1]))
        T += m(f"RelTrBrier{D}", f3(t["brier"])); T += m(f"RelTrBrierRef{D}", f3(t["brier_ref"]))
        T += m(f"RelTrSlope{D}", f"{t['cal_slope']:.2f}"); T += m(f"RelTrEce{D}", f3(t["ece"]))
        T += m(f"RelTrRev{D}", f3(t["auroc_reversed"]))
    sets = ["Fidelity", "Method identity", "Fidelity + method identity", sm,
            "All annotation-free"]
    names = {"Fidelity": "Fidelity scores (4)", "Method identity": "Method identity (6)",
             "Fidelity + method identity": "Fidelity and identity (10)",
             sm: "Single map: fidelity, margins, identity (14)",
             "All annotation-free": "All, with agreement across methods (18)"}
    L = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule",
         "& \\multicolumn{4}{c}{Within dataset, grouped CV} & \\multicolumn{4}{c}{Across datasets} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
         "& \\multicolumn{2}{c}{ChestX-Det} & \\multicolumn{2}{c}{ISIC 2017} & "
         "\\multicolumn{2}{c}{CXR to ISIC} & \\multicolumn{2}{c}{ISIC to CXR} \\\\",
         "Features (number) & AUROC & Brier & AUROC & Brier & AUROC & Brier & AUROC & Brier \\\\",
         "\\midrule"]
    maj = S["majority"]
    L.append(f"Constant training prevalence & 0.500 & {f3(maj['cxr']['brier'])} & 0.500 & {f3(maj['isic']['brier'])} & "
             f"0.500 & {f3(X[sm]['cxr->isic']['brier_ref'])} & 0.500 & {f3(X[sm]['isic->cxr']['brier_ref'])} \\\\")
    for k in sets:
        w, x = Wn[k], X[k]
        cells = [f3(w["cxr"]["auroc"]), f3(w["cxr"]["brier"]), f3(w["isic"]["auroc"]), f3(w["isic"]["brier"]),
                 f3(x["cxr->isic"]["auroc"]), f3(x["cxr->isic"]["brier"]),
                 f3(x["isic->cxr"]["auroc"]), f3(x["isic->cxr"]["brier"])]
        L.append(names[k] + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(a.out, "tab_gate.tex"), "w").write("\n".join(L) + "\n")
    # supplementary: full gate metrics
    L = ["\\begin{tabular}{@{}llccccccc@{}}", "\\toprule",
         "Data & Features & AUROC [95\\% CI] & AUPRC & Brier (ref.) & ECE & Slope & Sens. & Spec. \\\\", "\\midrule"]
    for ds in DS:
        for k in sets:
            w = Wn[k][ds]
            L.append(f"{DSNAME[ds]} & {names[k]} & {f3(w['auroc'])} [{w['auroc_ci'][0]:.2f}, {w['auroc_ci'][1]:.2f}] & "
                     f"{f3(w['auprc'])} & {f3(w['brier'])} ({f3(w['brier_ref'])}) & {f3(w['ece'])} & "
                     f"{w['cal_slope']:.2f} & {w['sens']:.2f} & {w['spec']:.2f} \\\\")
        L.append("\\midrule")
    for key, lab in [("cxr->isic", "CXR to ISIC"), ("isic->cxr", "ISIC to CXR")]:
        for k in sets:
            w = X[k][key]
            L.append(f"{lab} & {names[k]} & {f3(w['auroc'])} [{w['auroc_ci'][0]:.2f}, {w['auroc_ci'][1]:.2f}] & "
                     f"{f3(w['auprc'])} & {f3(w['brier'])} ({f3(w['brier_ref'])}) & {f3(w['ece'])} & "
                     f"{w['cal_slope']:.2f} & {w['sens']:.2f} & {w['spec']:.2f} \\\\")
        if key == "cxr->isic":
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(a.out, "tab_gate_full.tex"), "w").write("\n".join(L) + "\n")
    # cost of the agreement features: all six maps versus one
    rt = d[d["map"].isin(METHODS)].groupby("map")["attr_ms"].median()
    T += m("GateCostAllMs", f"{rt.sum():.0f}")
    T += m("RelAgreeGain", f"{max(abs(Wn['All annotation-free'][q]['auroc'] - Wn[sm][q]['auroc']) for q in DS):.3f}")
    T += m("GateCostGradCAMMs", f"{rt['Grad-CAM']:.0f}")

    # ------------------------------------------------ revision runs
    T += emit_runs(a, d, rng)
    T += emit_v9(a)
    open(os.path.join(a.out, "numbers_revision.tex"), "w").write(T)
    print(T)


def emit_runs(a, d, rng):
    """Robustness table: seeds, architectures, resolution, rerun."""
    T = ""
    run_dir = os.path.join(a.results, "v8_runs")
    R = json.load(open(os.path.join(a.results, "revision_summary.json")))["seeds"]
    met_main = json.load(open("checkpoints/classification_metrics.json"))
    lad = json.load(open("checkpoints/ladder_metrics.json"))
    revm = {}
    if os.path.exists(os.path.join(run_dir, "revision_metrics.json")):
        revm = json.load(open(os.path.join(run_dir, "revision_metrics.json")))
    rows = []

    def margins(sub, ds):
        Cw = sub.pivot_table(index="instance", columns="map", values="CFS")
        cl = (ds + "/" + sub.drop_duplicates("instance").set_index("instance")["image_id"].astype(str)
              ).reindex(Cw.index).values
        _, g = cluster_index(cl)
        out = {}
        r_ = np.random.default_rng(2026)  # fixed per row, so adding a run leaves other rows unchanged
        for mp in METHODS:
            out[mp] = cluster_boot_mean((Cw[mp] - Cw["Centre bias"]).values, g, r_, n=2000)
        return out, len(Cw)

    for ds in DS:
        for bb, lab, auc in [("resnet18", "ResNet-18, seed 42", met_main[f"{ds}_resnet18"]["macro_auroc"]),
                             ("efficientnet_b0", "EfficientNet-B0, seed 42", met_main[f"{ds}_efficientnet_b0"]["macro_auroc"])]:
            sub = d[(d.dataset == ds) & (d.backbone == bb)]
            mg, n = margins(sub, ds)
            rows.append((ds, lab, auc, n, mg))
        full_seeds = [sd for sd in ["43", "44"]
                      if os.path.exists(os.path.join(run_dir, f"{ds}_resnet18_s{sd}_per_instance.csv"))]
        if full_seeds:   # version_9: new seeds scored on all 150 instances replace the 50 instance rows
            for sd in full_seeds:
                sub = pd.read_csv(os.path.join(run_dir, f"{ds}_resnet18_s{sd}_per_instance.csv"))
                sub = sub[sub["map"].isin(MAPS)]
                mg, n = margins(sub, ds)
                rows.append((ds, f"ResNet-18, seed {sd}", revm[f"{ds}_resnet18_s{sd}"]["macro_auroc"], n, mg))
        else:
            for sd in ["104", "105"]:
                v = R[ds]["seeds"][f"seed {sd}"]
                mg = {k: (q["mean"], q["lo"], q["hi"]) for k, q in v["margins"].items()}
                rows.append((ds, f"ResNet-18, seed {sd}", lad[f"{ds}_resnet18_f100_s{sd}"]["macro_auroc"], v["n"], mg))
        for tag, lab in [(f"{ds}_resnet18_rerun", "ResNet-18, seed 42 rerun"),
                         (f"{ds}_vit_tiny", "ViT-Tiny, seed 42"),
                         (f"{ds}_resnet18_224", "ResNet-18, $224\\times224$")]:
            f = os.path.join(run_dir, f"{tag}_per_instance.csv")
            if not os.path.exists(f):
                continue
            sub = pd.read_csv(f)
            sub = sub[sub["map"].isin(MAPS)]
            ck = {"rerun": f"{ds}_resnet18_s42", "vit_tiny": f"{ds}_vit_tiny_s42",
                  "224": f"{ds}_resnet18_s42_224"}[tag.split("_", 1)[1].replace("resnet18_", "")]
            auc = revm.get(ck, {}).get("macro_auroc", float("nan"))
            mg, n = margins(sub, ds)
            rows.append((ds, lab, auc, n, mg))
    L = ["\\begin{tabular}{@{}llccc@{}}", "\\toprule",
         "Data & Classifier & AUROC & Best: margin [95\\% CI] & $n_{>0}$ \\\\", "\\midrule"]
    nsig_total, nconf = 0, 0
    for i, (ds, lab, auc, n, mg) in enumerate(rows):
        best = max(METHODS, key=lambda k: mg[k][0])
        nsig = sum(mg[k][1] > 0 for k in METHODS)
        nsig_total += nsig; nconf += 1
        if i and rows[i - 1][0] != ds:
            L.append("\\midrule")
        L.append(f"{'CXR' if ds == 'cxr' else 'ISIC'} & {lab} & {auc:.3f} & {SHORTM[best]}: ${mg[best][0]:+.3f}$ "
                 f"{ci(mg[best][1], mg[best][2])} & {nsig} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(a.out, "tab_robustness.tex"), "w").write("\n".join(L) + "\n")
    T += m("RbNConfigs", nconf); T += m("RbNSigTotal", nsig_total)
    # extra numbers for the text, when runs exist
    fe = lambda q: ((q["AOPC"] + 1) / 2 + (1 - q["Deletion AUC"]) + q["Insertion AUC"]
                    + (q["Sensitivity-n"] + 1) / 2 + q["CFS"]) / 5
    for ds, D in DS.items():
        f = os.path.join(run_dir, f"{ds}_resnet18_rerun_per_instance.csv")
        if os.path.exists(f):
            new = pd.read_csv(f)
            old = d[(d.dataset == ds) & (d.backbone == "resnet18")]
            new["FEF"] = fe(new)
            a_ = old[old["map"].isin(METHODS)].groupby("map")["FEF"].mean()
            b_ = new[new["map"].isin(METHODS)].groupby("map")["FEF"].mean()
            tau = stats.kendalltau([a_[k] for k in METHODS], [b_[k] for k in METHODS]).statistic
            T += m(f"RrTau{D}", f"{tau:.2f}")
            T += m(f"RrMaxDiff{D}", f"{np.max(np.abs(a_.values - b_[a_.index].values)):.3f}")
            ca = old[old["map"].isin(METHODS)].groupby("map")["CFS"].mean()
            cb = new[new["map"].isin(METHODS)].groupby("map")["CFS"].mean()
            T += m(f"RrMaxDiffCFS{D}", f"{np.max(np.abs(ca.values - cb[ca.index].values)):.3f}")
            T += m(f"RrAuroc{D}", f"{revm.get(f'{ds}_resnet18_s42', {}).get('macro_auroc', float('nan')):.3f}")
            T += m(f"RrAurocOrig{D}", f"{met_main[f'{ds}_resnet18']['macro_auroc']:.3f}")
        f = os.path.join(run_dir, f"{ds}_vit_tiny_per_instance.csv")
        if os.path.exists(f):
            v = pd.read_csv(f)
            T += m(f"VitAuroc{D}", f"{revm.get(f'{ds}_vit_tiny_s42', {}).get('macro_auroc', float('nan')):.3f}")
            cm = v[v["map"].isin(METHODS)].groupby("map")["CFS"].mean()
            T += m(f"VitBestCFS{D}", f"{cm.max():.3f}"); T += m(f"VitBest{D}", DISP[cm.idxmax()])
            T += m(f"VitCenterCFS{D}", f"{v[v['map'] == 'Centre bias']['CFS'].mean():.3f}")
            v["FEF"] = fe(v)
            fm = v.groupby("map")["FEF"].mean()
            T += m(f"VitTop{D}", DISP[fm[METHODS].idxmax()])
            T += m(f"VitNAboveCenterFEF{D}", int(sum(fm[k] > fm["Centre bias"] for k in METHODS)))
    f = os.path.join(run_dir, "cxr_resnet18_224_per_instance.csv")
    if os.path.exists(f):
        h = pd.read_csv(f)
        T += m("HrAuroc", f"{revm.get('cxr_resnet18_s42_224', {}).get('macro_auroc', float('nan')):.3f}")
        ch = h[h["map"].isin(METHODS)].groupby("map")["CFS"].mean()
        old = d[(d.dataset == "cxr") & (d.backbone == "resnet18") & (d["map"].isin(METHODS))].groupby("map")["CFS"].mean()
        T += m("HrBestCFS", f"{ch.max():.3f}"); T += m("HrBest", DISP[ch.idxmax()])
        T += m("HrBestCFSLow", f"{old.max():.3f}")
        T += m("HrCenterCFS", f"{h[h['map'] == 'Centre bias']['CFS'].mean():.3f}")
        # smallest findings: instances whose annotation covers less than 1% of the image
        hs = h[(h["map"].isin(METHODS)) & (h["cfs_tau"] < 0.01)]
        ls_ = d[(d.dataset == "cxr") & (d.backbone == "resnet18") & (d["map"].isin(METHODS)) & (d["cfs_tau"] < 0.01)]
        T += m("HrNSmall", hs["instance"].nunique())
        T += m("HrSmallCFS", f"{hs['CFS'].mean():.3f}"); T += m("HrSmallCFSLow", f"{ls_['CFS'].mean():.3f}")
    # version_9: agreement between seeds 42, 43, 44 (all 150 instances)
    for ds, D in DS.items():
        fs = [os.path.join(run_dir, f"{ds}_resnet18_s{sd}_per_instance.csv") for sd in ["43", "44"]]
        if not all(os.path.exists(f) for f in fs):
            continue
        runs = [d[(d.dataset == ds) & (d.backbone == "resnet18")].copy()] + [pd.read_csv(f) for f in fs]
        fefs, cfss = [], []
        for r in runs:
            r = r[r["map"].isin(METHODS)].copy(); r["FEF"] = fe(r)
            fefs.append(r.groupby("map")["FEF"].mean()[METHODS].values)
            cfss.append(r.groupby("map")["CFS"].mean()[METHODS].values)
        taus = [stats.kendalltau(fefs[i], fefs[j]).statistic for i in range(3) for j in range(i + 1, 3)]
        T += m(f"SfTauMin{D}", f"{min(taus):.2f}"); T += m(f"SfTauMax{D}", f"{max(taus):.2f}")
        ctaus = [stats.kendalltau(cfss[i], cfss[j]).statistic for i in range(3) for j in range(i + 1, 3)]
        T += m(f"SfCTauMin{D}", f"{min(ctaus):.2f}"); T += m(f"SfCTauMax{D}", f"{max(ctaus):.2f}")
        T += m(f"SfMaxDiffCFS{D}", f"{np.max(np.ptp(np.array(cfss), axis=0)):.3f}")
        T += m(f"SfAurocs{D}", ", ".join(f"{revm[f'{ds}_resnet18_s{sd}']['macro_auroc']:.3f}" for sd in ["43", "44"]))
    # signed versus magnitude attribution, every run that scored the variants
    for f in sorted(glob.glob(os.path.join(run_dir, "*_per_instance.csv"))):
        r = pd.read_csv(f)
        if not (r["map"] == "Integrated Gradients (positive)").any():
            continue
        key = {"cxr_resnet18_rerun": "CxrRn", "cxr_vit_tiny": "CxrVit", "isic_vit_tiny": "IsicVit"}.get(
            os.path.basename(f).replace("_per_instance.csv", ""))
        if key is None:
            continue
        r["FEF"] = fe(r)
        for meth, k2 in [("Integrated Gradients", "IG"), ("GradientSHAP", "Shap")]:
            q, p = r[r["map"] == meth], r[r["map"] == meth + " (positive)"]
            T += m(f"Sg{k2}AbsCFS{key}", f"{q['CFS'].mean():.3f}")
            T += m(f"Sg{k2}PosCFS{key}", f"{p['CFS'].mean():.3f}")
            T += m(f"Sg{k2}AbsFEF{key}", f"{q['FEF'].mean():.3f}")
            T += m(f"Sg{k2}PosFEF{key}", f"{p['FEF'].mean():.3f}")
    return T


def emit_v9(a):
    """version_9: prespecified gate variants and the split by annotation area."""
    T = ""
    f = os.path.join(a.results, "gate_improvements.json")
    if os.path.exists(f):
        g = json.load(open(f))
        names = {"V1 center margins": "Cm", "V2 domain scaling": "Ds", "V3 boosting": "Bo",
                 "V4 center margins + domain scaling": "Cd"}
        wmax = max(g[k]["within"][ds]["auroc"] for k in names for ds in DS)
        wmin = min(g[k]["within"][ds]["auroc"] for k in names for ds in DS)
        T += m("GiWithinMin", f"{wmin:.2f}"); T += m("GiWithinMax", f"{wmax:.2f}")
        tmax, tkey = max((g[k]["transfer"][t]["auroc"], (k, t)) for k in names for t in ["cxr->isic", "isic->cxr"])
        T += m("GiTrMax", f"{tmax:.3f}")
        T += m("GiTrMaxHi", f"{g[tkey[0]]['transfer'][tkey[1]]['auroc_ci'][1]:.3f}")
        T += m("GiTrMaxName", {"Cm": "margins over the center prior", "Ds": "scaling within each dataset",
                               "Bo": "gradient boosting", "Cd": "margins with scaling"}[names[tkey[0]]])
        nabove = sum(g[k]["transfer"][t]["auroc_ci"][0] > 0.5 for k in names for t in ["cxr->isic", "isic->cxr"])
        T += m("GiNTrAbove", nabove)
    f = os.path.join(a.results, "size_split.csv")
    if os.path.exists(f):
        o = pd.read_csv(f)
        o["sig"] = (o.lo > 0) & (o.p_holm < 0.05)
        T += m("SzMedCxr", f"{100 * o[o.dataset == 'cxr'].median_area.iloc[0]:.1f}")
        T += m("SzMedIsic", f"{100 * o[o.dataset == 'isic'].median_area.iloc[0]:.1f}")
        T += m("SzNTests", len(o))
        sm = o[(o.dataset == "cxr") & (o.half == "small") & (o.ref == "center")]
        T += m("SzNSigSmallCxr", int(sm.sig.sum()))
        T += m("SzSigSmallCxrNames", " and ".join(DISP[k] for k in sm[sm.sig].method))
        T += m("SzSmallCxrCenter", f"{sm.ref_cfs.iloc[0]:.3f}")
        T += m("SzSmallCxrBestCFS", f"{sm.cfs.max():.3f}")
        T += m("SzNSigOther", int(o[~((o.dataset == "cxr") & (o.half == "small") & (o.ref == "center"))].sig.sum()))
        lg = o[(o.dataset == "cxr") & (o.half == "large") & (o.ref == "center")]
        b = lg.loc[lg.margin.idxmax()]
        T += m("SzLargeCxrBest", f"{b.margin:+.3f}"); T += m("SzLargeCxrLo", f"{b.lo:+.3f}"); T += m("SzLargeCxrHi", f"{b.hi:+.3f}")
        T += m("SzLargeCxrCenter", f"{lg.ref_cfs.iloc[0]:.3f}")
        lc = o[(o.dataset == "cxr") & (o.half == "large") & (o.ref == "class")]
        T += m("SzLargeCxrClass", f"{lc.ref_cfs.iloc[0]:.3f}")
    f = os.path.join(a.results, "size_replication.csv")
    if os.path.exists(f):
        r = pd.read_csv(f)
        rep = r[r.role == "replication"]
        hi, sc = rep[rep.method == "HiResCAM"], rep[rep.method == "Score-CAM"]
        T += m("SrNRep", int(len(hi)))
        T += m("SrHiPos", int((hi.margin > 0).sum())); T += m("SrHiCI", int((hi.lo > 0).sum()))
        T += m("SrHiHolm", int((hi.p_holm < 0.05).sum()))
        T += m("SrHiMin", f"{hi.margin.min():+.4f}"); T += m("SrHiMax", f"{hi.margin.max():+.4f}")
        T += m("SrScPos", int((sc.margin > 0).sum())); T += m("SrScCI", int((sc.lo > 0).sum()))
        T += m("SrCenter", f"{rep.center.max():.4f}")
    return T


def _no_negative_zero(out):
    """Rewrite rounded negative zeros (-0.000, $-0.00$) as unsigned zeros in every fragment."""
    import glob, re
    for f in glob.glob(os.path.join(out, "*.tex")):
        s = open(f).read()
        t = re.sub(r"(?<![0-9.])-(0\.0+)(?![0-9])", r"\1", s)
        if t != s:
            open(f, "w").write(t)


if __name__ == "__main__":
    main()
    _ap = argparse.ArgumentParser(add_help=False); _ap.add_argument("--out", default="results/tex")
    _no_negative_zero(_ap.parse_known_args()[0].out)
