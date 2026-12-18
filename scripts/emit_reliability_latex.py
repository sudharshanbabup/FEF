#!/usr/bin/env python3
"""Emit the LaTeX macros and table for the per-case reliability audit.

Reads results/reliability_summary.json (primary label) and
results/reliability_summary_strictly_worse.json (sensitivity label), both
written by scripts/run_reliability.py, and writes
    <out>/numbers_reliability.tex
    <out>/table_reliability.tex
No number in the manuscript's reliability section is typed by hand.
"""
import re
import argparse
import json
import os

SETS = ["Fidelity", "Fidelity + margins", "Fidelity + margins + agreement",
        "Method identity", "All annotation-free"]
SETNAME = {"Fidelity": "Fidelity metrics (4)",
           "Fidelity + margins": "\\,+ margin over random control (8)",
           "Fidelity + margins + agreement": "\\,+ cross-method agreement (12)",
           "Method identity": "Method identity only (6)",
           "All annotation-free": "All annotation-free features (18)"}


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def m(name, val):
    val = str(val)
    if re.match(r"-\d", val):  # a true minus sign in text and math mode
        val = "\\ensuremath{-}" + val[1:]
    return f"\\newcommand{{\\{name}}}{{{val}}}\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.results, "reliability_summary.json")))
    S2 = json.load(open(os.path.join(a.results, "reliability_summary_strictly_worse.json")))
    C = json.load(open(os.path.join(a.results, "reliability_curves.json")))
    os.makedirs(a.out, exist_ok=True)

    T = ""
    T += m("RelNRows", f"{S['n_rows']:,}".replace(",", "\\,"))
    T += m("RelBaseCxr", f"{100 * S['base_fail']['cxr']:.0f}")
    T += m("RelBaseIsic", f"{100 * S['base_fail']['isic']:.0f}")
    T += m("RelTieCxr", f"{100 * S['tie_rate']['cxr']:.0f}")
    bm = S["base_fail_by_method"]
    T += m("RelGradCAMFailCxr", f"{100 * bm['cxr']['Grad-CAM']:.0f}")
    T += m("RelGradCAMFailIsic", f"{100 * bm['isic']['Grad-CAM']:.0f}")
    lo_c = min(bm['cxr'].values()); hi_c = max(bm['cxr'].values())
    lo_i = min(bm['isic'].values()); hi_i = max(bm['isic'].values())
    T += m("RelMethFailCxrLo", f"{100 * lo_c:.0f}"); T += m("RelMethFailCxrHi", f"{100 * hi_c:.0f}")
    T += m("RelMethFailIsicLo", f"{100 * lo_i:.0f}"); T += m("RelMethFailIsicHi", f"{100 * hi_i:.0f}")
    W, X = S["within"], S["transfer"]
    for key, nm in [("Fidelity", "Fid"), ("Method identity", "Meth"),
                    ("All annotation-free", "All"),
                    ("Fidelity + margins + agreement", "FMA")]:
        for ds, D in [("cxr", "Cxr"), ("isic", "Isic")]:
            T += m(f"Rel{nm}Auc{D}", f3(W[key][ds]["auroc"]))
            T += m(f"Rel{nm}Lo{D}", f3(W[key][ds]["auroc_ci"][0]))
            T += m(f"Rel{nm}Hi{D}", f3(W[key][ds]["auroc_ci"][1]))
        T += m(f"Rel{nm}CtoI", f3(X[key]["cxr->isic"]["auroc"]))
        T += m(f"Rel{nm}ItoC", f3(X[key]["isic->cxr"]["auroc"]))
    for ds, D in [("cxr", "Cxr"), ("isic", "Isic")]:
        a_ = W["All annotation-free"][ds]
        T += m(f"RelRiskHalf{D}", f"{100 * a_['risk_at_50']:.0f}")
        T += m(f"RelAurc{D}", f3(a_["aurc"]))
        T += m(f"RelAurcOracle{D}", f3(a_["aurc_oracle"]))
        T += m(f"RelAurcRandom{D}", f3(a_["base"]))
    # transfer extremes over the annotation-free *metric* sets (not identity)
    xs = [X[k][d]["auroc"] for k in SETS[:3] for d in ["cxr->isic", "isic->cxr"]]
    T += m("RelTransferMin", f3(min(xs))); T += m("RelTransferMax", f3(max(xs)))
    # sign flips of standardised coefficients between corpora
    cc, ci = S["coefficients_fail"]["cxr"], S["coefficients_fail"]["isic"]
    flips = [k for k in cc if cc[k] * ci[k] < 0]
    T += m("RelNFlip", str(len(flips))); T += m("RelNCoef", str(len(cc)))
    T += m("RelDelCoefCxr", f2(cc["Deletion AUC"])); T += m("RelDelCoefIsic", f2(ci["Deletion AUC"]))
    # sensitivity label
    T += m("RelStrictBaseCxr", f"{100 * S2['base_fail']['cxr']:.0f}")
    T += m("RelStrictAllCxr", f3(S2["within"]["All annotation-free"]["cxr"]["auroc"]))
    T += m("RelStrictAllIsic", f3(S2["within"]["All annotation-free"]["isic"]["auroc"]))
    T += m("RelStrictFidCxr", f3(S2["within"]["Fidelity"]["cxr"]["auroc"]))
    T += m("RelStrictFidIsic", f3(S2["within"]["Fidelity"]["isic"]["auroc"]))
    xs2 = [S2["transfer"][k][d]["auroc"] for k in SETS[:3] for d in ["cxr->isic", "isic->cxr"]]
    T += m("RelStrictTransferMax", f3(max(xs2)))

    # ---- corrections audited in v6 (computed from paper_numbers.json) ---- #
    P = json.load(open(os.path.join(a.results, "paper_numbers.json")))
    pts = P["quality_independent"]["points"]
    for ds, D in [("cxr", "Cxr"), ("isic", "Isic")]:
        au = sorted({round(q["test_auroc"], 6) for q in pts if q["dataset"] == ds})
        T += m(f"IndAurocMin{D}", f3(au[0])); T += m(f"IndAurocMax{D}", f3(au[-1]))
    au = [q["test_auroc"] for q in pts]
    T += m("IndAurocMinAll", f3(min(au))); T += m("IndAurocMaxAll", f3(max(au)))
    meths = ["Grad-CAM", "HiResCAM", "Grad-CAM++", "Score-CAM",
             "Integrated Gradients", "GradientSHAP"]
    nb = 0
    for tag, cfg in P["configs"].items():
        r = sorted(meths, key=lambda q: cfg[q]["composite"]["mean"])
        nb += set(r[:2]) == {"Integrated Gradients", "GradientSHAP"}
    T += m("NCfgGradLast", str(nb)); T += m("NCfg", str(len(P["configs"])))
    # mean annotated area of the scored instances (cfs_tau = G/N)
    import glob
    import pandas as pd
    fs = [f for f in glob.glob(os.path.join(a.results, "*_per_instance.csv"))
          if os.path.basename(f).count("_") >= 3]
    d = pd.concat(pd.read_csv(f) for f in fs)
    d = d[d["map"] == "Grad-CAM"]
    for ds, D in [("cxr", "Cxr"), ("isic", "Isic")]:
        T += m(f"AreaMean{D}", f"{100 * d[d.dataset == ds]['cfs_tau'].mean():.1f}")
    open(os.path.join(a.out, "numbers_reliability.tex"), "w").write(T)

    # ------------------------------ table ------------------------------ #
    L = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
         "& \\multicolumn{2}{c}{Within corpus (5-fold, image-grouped)} & "
         "\\multicolumn{2}{c}{Across corpora} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
         "Annotation-free features (no.) & ChestX-Det & ISIC 2017 & "
         "CXR$\\to$ISIC & ISIC$\\to$CXR \\\\", "\\midrule"]
    for k in SETS:
        w, x = W[k], X[k]
        cells = [f"{f3(w[d]['auroc'])} [{f2(w[d]['auroc_ci'][0])}, {f2(w[d]['auroc_ci'][1])}]"
                 for d in ["cxr", "isic"]]
        cells += [f3(x["cxr->isic"]["auroc"]), f3(x["isic->cxr"]["auroc"])]
        if k == "Method identity":
            L.append("\\midrule")
        L.append(SETNAME[k] + " & " + " & ".join(cells) + " \\\\")
    L += ["\\midrule",
          f"Failure prevalence & {f2(S['base_fail']['cxr'])} & {f2(S['base_fail']['isic'])} & "
          f"{f2(S['base_fail']['isic'])} & {f2(S['base_fail']['cxr'])} \\\\",
          "\\bottomrule", "\\end{tabular}"]
    open(os.path.join(a.out, "table_reliability.tex"), "w").write("\n".join(L) + "\n")
    print(T)


if __name__ == "__main__":
    main()
