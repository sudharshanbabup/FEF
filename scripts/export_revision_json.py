#!/usr/bin/env python3
"""matlab_fig_1 panel data for the version_8 figures.

    fig_margin_cxr / fig_margin_isic      CFS margin of each method over the
                                          protocol center prior and over the
                                          strongest spatial prior (image clustered
                                          95% CI)
    fig_weighting_cxr / _isic             FEF_alpha against alpha
    fig_calibration                       reliability diagram of the single map gate
Values are plotted exactly as computed; nothing is smoothed or interpolated.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scripts.run_revision_analyses import load_main, wide, METHODS

SHORT = {"Grad-CAM": "Grad-CAM", "HiResCAM": "HiResCAM", "Grad-CAM++": "Grad-CAM++",
         "Score-CAM": "Score-CAM", "Integrated Gradients": "Int. Grad.",
         "GradientSHAP": "GradSHAP", "Centre bias": "Center prior"}
TICK = ["GC", "HiRes", "GC++", "Score", "IG", "SHAP"]
BLUE, VERM, GREEN, GREY = [0, 0.447, 0.698], [0.835, 0.369, 0], [0, 0.62, 0.451], [0.35, 0.35, 0.35]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--palette", required=True)
    a = ap.parse_args()
    pal = json.load(open(a.palette))
    R = json.load(open(os.path.join(a.results, "revision_summary.json")))
    P = json.load(open(os.path.join(a.results, "spatial_priors_summary.json")))
    S = json.load(open(os.path.join(a.results, "reliability_summary.json")))
    os.makedirs(a.out, exist_ok=True)
    w = lambda p: json.dump(p, open(os.path.join(a.out, p["name"] + ".json"), "w"), indent=1)

    # ---------------------------------------------------------- margins
    for ds in ["cxr", "isic"]:
        x = list(range(1, 7))
        c = R["clustered"][ds]["cfs_margin"]
        s = {q["map"]: q for q in P[ds]["margins_vs_strongest"]}
        y1 = [c[k]["mean"] for k in METHODS]
        y2 = [s[k]["mean"] for k in METHODS]
        ser = [dict(kind="errorbar", label="vs center prior", x=[v - 0.12 for v in x], y=y1,
                    err_lo=[c[k]["mean"] - c[k]["lo"] for k in METHODS],
                    err_hi=[c[k]["hi"] - c[k]["mean"] for k in METHODS],
                    color=BLUE, marker="o", line="none", proposed=True),
               dict(kind="errorbar", label="vs class prior", x=[v + 0.12 for v in x], y=y2,
                    err_lo=[s[k]["mean"] - s[k]["lo"] for k in METHODS],
                    err_hi=[s[k]["hi"] - s[k]["mean"] for k in METHODS],
                    color=VERM, marker="s", line="none"),
               dict(kind="hline", y=0.0, line="-", color=GREY, label="")]
        lo = min(min(c[k]["lo"] for k in METHODS), min(s[k]["lo"] for k in METHODS))
        hi = max(max(c[k]["hi"] for k in METHODS), max(s[k]["hi"] for k in METHODS))
        pad = 0.15 * (hi - lo)
        w(dict(name=f"fig_margin_{ds}", layout="pair", xlabel="Attribution method",
               ylabel="CFS margin (method minus prior)", xlim=[0.4, 6.6], xticks=x,
               xticklabels=TICK, ylim=[lo - pad, max(hi, 0) + 3.2 * pad], ytickformat="%.2f",
               legend="auto", legend_cols=1, series=ser))

    # ---------------------------------------------------------- weighting
    # FEF_alpha of each method minus FEF_alpha of the center prior, so the
    # prior sits on the zero line and the dependence on alpha is visible.
    d = load_main(a.results)
    alphas = [0.0, 0.25, 0.5, 0.75, 0.8, 1.0]
    for ds in ["cxr", "isic"]:
        sub = d[d.dataset == ds]
        Fp, C = wide(sub, "F_pred"), wide(sub, "CFS")
        ser = []
        for mp in METHODS:
            y = [float((al * (Fp[mp] - Fp["Centre bias"]) + (1 - al) * (C[mp] - C["Centre bias"])).mean())
                 for al in alphas]
            ser.append(dict(label=SHORT[mp], x=alphas, y=y, color=pal[mp]))
        ser.append(dict(kind="hline", y=0.0, line="-", color=GREY, label="Center prior"))
        ser.append(dict(kind="vline", x=0.8, line=":", color=GREY, label=""))
        w(dict(name=f"fig_weighting_{ds}", layout="pair", xlabel="Weight on prediction fidelity {\\it\\alpha}",
               ylabel="FEF margin over center prior", xlim=[-0.04, 1.04], xticks=[0, 0.25, 0.5, 0.75, 1.0],
               xtickformat="%.2f", ytickformat="%.2f", legend="auto", legend_cols=2, series=ser))

    # ---------------------------------------------------------- calibration
    sm = "Single map (no agreement)"
    ser = [dict(kind="ref", x=[0, 1], y=[0, 1], label="")]
    spec = [("Within ChestX-Det", S["within"][sm]["cxr"], BLUE, "o", "-"),
            ("Within ISIC 2017", S["within"][sm]["isic"], VERM, "s", "-"),
            ("CXR to ISIC", S["transfer"][sm]["cxr->isic"], GREEN, "d", "--"),
            ("ISIC to CXR", S["transfer"][sm]["isic->cxr"], [0.482, 0.196, 0.58], "^", "--")]
    for lab, v, col, mk, ls in spec:
        dg = [b for b in v["diagram"] if b[2] >= 20]          # bins with at least 20 rows
        ser.append(dict(label=lab, x=[b[0] for b in dg], y=[b[1] for b in dg], color=col,
                        marker=mk, line=ls, proposed=lab.startswith("Within ChestX")))
    w(dict(name="fig_calibration", layout="pair", xlabel="Predicted probability of failure",
           ylabel="Observed failure rate", xlim=[0.2, 1.0], ylim=[0.2, 1.0],
           xticks=[0.2, 0.4, 0.6, 0.8, 1.0], yticks=[0.2, 0.4, 0.6, 0.8, 1.0], xtickformat="%.1f",
           ytickformat="%.1f", legend="southeast", series=ser))
    print("wrote revision panels")


if __name__ == "__main__":
    main()
