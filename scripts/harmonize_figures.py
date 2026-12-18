#!/usr/bin/env python3
"""Give every figure panel one look before matlab_fig_1 draws it.

Run after the export_*_json.py scripts:
    python3 scripts/harmonize_figures.py ../matlab/data

What it changes (the plotted values are never touched):
  * method and control names: the short tokens used in the text and tables
    (GC, HiRes, GC++, Score, IG, SHAP), each with one fixed color, marker and
    line style in every figure; controls are gray lines without markers
  * layout: panels shown side by side use "pair", single figures use "col",
    with no per figure width overrides, so all plot boxes match
  * legend: always at the top of the axes ("north"), in as many columns as fit,
    with the y range extended by a computed amount so the legend never covers
    data; y ticks stay inside the data range
"""
import glob
import json
import math
import os
import sys

PAL = {"GC": [0.000, 0.447, 0.698], "HiRes": [0.835, 0.369, 0.000],
       "GC++": [0.000, 0.620, 0.451], "Score": [0.482, 0.196, 0.580],
       "IG": [0.800, 0.475, 0.655], "SHAP": [0.902, 0.624, 0.000]}
MARK = {"GC": "o", "HiRes": "s", "GC++": "d", "Score": "^", "IG": "v", "SHAP": "p"}
LINE = {"GC": "-", "HiRes": "--", "GC++": "-.", "Score": ":", "IG": "-", "SHAP": "--"}
ALIAS = {"Grad-CAM": "GC", "HiResCAM": "HiRes", "Grad-CAM++": "GC++", "Score-CAM": "Score",
         "Int. Grad.": "IG", "Integrated Gradients": "IG", "GradSHAP": "SHAP",
         "GradientSHAP": "SHAP"}
CTRL = {"Center prior": ([0.25, 0.25, 0.25], "--"), "Noise": ([0.62, 0.62, 0.62], ":"),
        "Sobel": ([0.45, 0.45, 0.45], "-."), "Controls": ([0.55, 0.55, 0.55], ":")}
SINGLE = {"fig_sensn", "fig_cam_layer", "fig_runtime", "fig_granularity", "fig_removal"}
TOKEN_IN = 0.24        # legend token plus gap, inches
CHAR_IN = 0.048        # 7 pt Arial, average character width, inches
ROW_FRAC = 0.085       # share of the axis height taken by one legend row
PLOT_W = {"pair": 2.89, "col": 2.94}


def nice_step(span, target=5):
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * mag >= raw:
            return m * mag
    return 10 * mag


def decimals(step):
    return max(0, -int(math.floor(math.log10(step) + 1e-9))) + (1 if round(step / 10 ** math.floor(math.log10(step)), 3) == 2.5 else 0)


def harmonize(path):
    P = json.load(open(path))
    name = P["name"]
    P.pop("width_in", None)
    P.pop("title", None)
    P["layout"] = "col" if name in SINGLE else "pair"
    for k in ("xticklabels",):
        if k in P:
            P[k] = [t.replace("$\\times$", "\\times") for t in P[k]]
    P["font"] = "Times New Roman"            # the body font of the paper
    trend = name.startswith(("fig_qualind", "fig_quality"))
    first_ctrl = True
    for s in P["series"]:
        if trend and s.get("control"):
            # quality panels: center prior named, the two weak controls share one entry
            lab = s.get("label", "")
            s.update(marker="none", color=[0.25, 0.25, 0.25], line="--") if lab == "Center prior" else \
                s.update(marker="none", color=[0.62, 0.62, 0.62], line=":",
                         label="Noise, edges" if lab.startswith("Noise") else "")
            continue                         # "control" stays, so a second run changes nothing
        lab = s.get("label", "")
        kind = s.get("kind", "line")
        scatter = s.get("line") == "none"
        if lab in ALIAS:
            t = ALIAS[lab]
            s["label"] = t
            s["color"] = PAL[t]
            s["marker"] = MARK[t]
            if not scatter:
                s["line"] = LINE[t]
            if trend:
                s["fit"] = "linear"       # least squares line through the measured points
        elif kind == "line" and (lab in CTRL or lab == "") and s.get("marker", "o") == "none":
            # unlabeled gray control curves: one legend entry for the group
            if lab == "":
                s["label"] = "Controls" if first_ctrl else ""
                first_ctrl = False
                lab = "Controls"
            c, ls = CTRL[lab]
            s["color"], s["line"] = c, ls
        elif lab in CTRL and scatter:
            s["color"] = CTRL[lab][0]
            s["marker"] = {"Noise": "o", "Center prior": "s", "Sobel": "d"}.get(lab, "o")
            s["open"] = True
    # ------------------------------------------------------------- y range
    lo, hi = math.inf, -math.inf
    for s in P["series"]:
        kind = s.get("kind", "line")
        if kind in ("vline", "band"):
            continue
        ys = s["y"] if isinstance(s["y"], list) else [s["y"]]
        el = s.get("err_lo", s.get("err", [0] * len(ys)))
        eh = s.get("err_hi", s.get("err", [0] * len(ys)))
        if kind == "ref":
            continue
        for y, a, b in zip(ys, el if isinstance(el, list) else [el], eh if isinstance(eh, list) else [eh]):
            if y is None:
                continue
            lo, hi = min(lo, y - (a if kind == "errorbar" else 0)), max(hi, y + (b if kind == "errorbar" else 0))
    if P.get("harmonized"):                    # a rerun starts from the exporter's range
        P.pop("ylim", None)
        if "ylim_data" in P:
            P["ylim"] = P["ylim_data"]
    elif "ylim" in P:
        P["ylim_data"] = P["ylim"]
    if "ylim" in P and name in ("fig_calibration",):
        lo, hi = P["ylim"]
    span = hi - lo if hi > lo else 1.0
    step = nice_step(span)
    tlo = math.floor((lo - 0.02 * span) / step) * step
    thi = math.ceil((hi + 0.02 * span) / step) * step
    if "ylim" in P and name in ("fig_calibration", "fig_reliability"):
        tlo, thi = P["ylim"]
        step = 0.2
    # legend geometry
    labs = [s["label"] for s in P["series"] if s.get("label")]
    n = len(labs)
    if n:
        width = PLOT_W[P["layout"]] - 0.1
        longest = max(len(l) for l in labs)
        cols = max(1, min(n, int(width // (TOKEN_IN + CHAR_IN * longest))))
        if n == 4 and cols == 3:
            cols = 2
        rows = math.ceil(n / cols)
        frac = ROW_FRAC * rows + 0.05
        top = thi + (thi - tlo) * frac / (1 - frac)
        P["legend"] = "north"
        P["legend_cols"] = cols
        P["lock_ylim"] = True
    else:
        top = thi
    bottom = tlo
    P["ylim"] = [bottom, top]
    nt = int(round((thi - tlo) / step))
    P["yticks"] = [round(tlo + i * step, 10) for i in range(nt + 1)]
    P["ytickformat"] = f"%.{decimals(step)}f"
    P.pop("yticklabels", None)
    # x ranges that leave room around single points on log axes
    if name == "fig_sensn":
        P["xlim"] = [4, 62]
    if name == "fig_runtime":
        P["xlim"] = [45, 2200]
        P["xticks"], P["xticklabels"] = [50, 100, 300, 1000], ["50", "100", "300", "1000"]
    if name.startswith("fig_weighting"):
        # name the dotted line at alpha = 0.8 inside the axes
        P["annotations"] = [{"x": 0.785, "y": round(thi - 0.5 * step, 10), "text": "equal weights",
                             "italic": True, "halign": "right"}]
    P["harmonized"] = True
    json.dump(P, open(path, "w"), indent=1)
    return name, P["layout"], P.get("legend_cols"), round(bottom, 3), round(top, 3)


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "../matlab/data"
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        print(*harmonize(f))
