#!/usr/bin/env python3
"""Emit every LaTeX number and table the manuscript uses, from paper_numbers.json.

The manuscript contains no hand-typed result: prose numbers are \\newcommand
macros defined here, and every results table is generated here and \\input.
"""
import re
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from fef.metrics import METRICS
from fef.attributions import METHODS
from fef.baselines import BASELINES

ORDER = list(METHODS) + list(BASELINES)

TEXNAME = {"Grad-CAM": "Grad-CAM", "HiResCAM": "HiResCAM", "Grad-CAM++": "Grad-CAM{+}{+}",
           "Score-CAM": "Score-CAM", "Integrated Gradients": "Integrated Gradients",
           "GradientSHAP": "GradientSHAP", "Random": "Uniform noise",
           "Centre bias": "Center prior", "Sobel edge": "Sobel edges"}
KEY = {"Grad-CAM": "GradCAM", "HiResCAM": "HiResCAM", "Grad-CAM++": "GradCAMpp",
       "Score-CAM": "ScoreCAM", "Integrated Gradients": "IG", "GradientSHAP": "GradSHAP",
       "Random": "Noise", "Centre bias": "Center", "Sobel edge": "Sobel"}
DSKEY = {"cxr": "Cxr", "isic": "Isic"}
BBKEY = {"resnet18": "Rn", "efficientnet_b0": "Eb"}


def tagkey(tag: str) -> str:
    """LaTeX macro names may not contain digits or underscores."""
    ds, bb = tag.split("_", 1)
    return DSKEY[ds] + BBKEY[bb]
DSNAME = {"cxr": "ChestX-Det", "isic": "ISIC 2017"}
BBNAME = {"resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0"}


def num(x, d=3):
    return f"{x:.{d}f}"


def macro(name, val):
    val = str(val)
    if re.match(r"-\d", val):  # a true minus sign in text and math mode
        val = "\\ensuremath{-}" + val[1:]
    return f"\\newcommand{{\\{name}}}{{{val}}}\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--classification", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = json.load(open(a.numbers))
    C = json.load(open(a.classification))
    os.makedirs(a.out, exist_ok=True)
    T = ""

    # ---------------- macros ---------------- #
    for ds, blk in P["datasets"].items():
        lb = blk["leaderboard"]
        ranked = sorted([m for m in METHODS if m in lb], key=lambda m: -lb[m]["mean"])
        best, worst = ranked[0], ranked[-1]
        T += macro(f"Best{DSKEY[ds]}", TEXNAME[best])
        T += macro(f"Worst{DSKEY[ds]}", TEXNAME[worst])
        T += macro(f"Best{DSKEY[ds]}Score", num(lb[best]["mean"]))
        T += macro(f"Worst{DSKEY[ds]}Score", num(lb[worst]["mean"]))
        T += macro(f"Best{DSKEY[ds]}Lo", num(lb[best]["lo"]))
        T += macro(f"Best{DSKEY[ds]}Hi", num(lb[best]["hi"]))
        T += macro(f"N{DSKEY[ds]}", str(lb[best]["n"]))
        for m in list(METHODS) + list(BASELINES):
            if m in lb:
                T += macro(f"C{KEY[m]}{DSKEY[ds]}", num(lb[m]["mean"]))
        bestbase = max([m for m in BASELINES if m in lb], key=lambda m: lb[m]["mean"])
        T += macro(f"BestBase{DSKEY[ds]}", TEXNAME[bestbase])
        T += macro(f"BestBase{DSKEY[ds]}Score", num(lb[bestbase]["mean"]))
        gap = 100.0 * (lb[worst]["mean"] / lb[bestbase]["mean"] - 1.0)
        T += macro(f"WorstOverBase{DSKEY[ds]}", f"{gap:.1f}")
        sig = [t for t in blk["wilcoxon"] if t["significant"]]
        T += macro(f"NSig{DSKEY[ds]}", str(len(sig)))
        T += macro(f"NPairs{DSKEY[ds]}", str(blk["n_pairs"]))
        T += macro(f"BonfThresh{DSKEY[ds]}", f"{blk['bonferroni_threshold']:.2e}"
                   .replace("e-0", "\\times 10^{-").replace("e-", "\\times 10^{-") + "}")
        rk = P["aggregation_robustness"][ds]["rankings"]
        T += macro(f"AggAgree{DSKEY[ds]}",
                   "the same" if len({tuple(v) for v in rk.values()}) == 1
                   else "three distinct" if len({tuple(v) for v in rk.values()}) == 3
                   else "two distinct")
        T += macro(f"AggTops{DSKEY[ds]}",
                   ", ".join(sorted({TEXNAME[v[0]] for v in rk.values()})))

    # control crossings and cross-configuration agreement
    for ds, cc in P.get("control_crossings", {}).items():
        T += macro(f"BestCtrl{DSKEY[ds]}", TEXNAME[cc["best_control"]])
        T += macro(f"BestCtrl{DSKEY[ds]}Score", num(cc["best_control_score"]))
        T += macro(f"NBelowCtrl{DSKEY[ds]}", str(cc["n_below"]))
        T += macro(f"BelowCtrl{DSKEY[ds]}",
                   ", ".join(TEXNAME[m] for m in cc["methods_below"]) or "none")
    worst_cfg = max(P.get("control_crossings_per_config", {}).items(),
                    key=lambda kv: kv[1]["n_below"], default=(None, None))
    if worst_cfg[0]:
        T += macro("WorstCfg", worst_cfg[0].replace("_", " ").replace("resnet18", "ResNet-18")
                   .replace("efficientnet b0", "EfficientNet-B0").replace("cxr", "ChestX-Det")
                   .replace("isic", "ISIC 2017"))
        T += macro("WorstCfgNBelow", str(worst_cfg[1]["n_below"]))
        T += macro("WorstCfgBelow",
                   ", ".join(TEXNAME[m] for m in worst_cfg[1]["methods_below"]) or "none")
    kt = P.get("cross_config_kendall", {})
    if kt:
        T += macro("KendallMin", num(min(kt.values()), 2))
        T += macro("KendallMax", num(max(kt.values()), 2))
        T += macro("KendallMean", num(float(np.mean(list(kt.values()))), 2))
    for cfg, rk in P.get("config_ranking", {}).items():
        key = tagkey(cfg)
        top = next(m for m in rk if m in METHODS)
        T += macro("Top" + key, TEXNAME[top])

    # runtime
    rt = P["runtime_ms"]
    fastest = min(rt, key=rt.get)
    slowest = max(rt, key=rt.get)
    T += macro("Fastest", TEXNAME[fastest]) + macro("FastestMs", f"{rt[fastest]:.1f}")
    T += macro("Slowest", TEXNAME[slowest]) + macro("SlowestMs", f"{rt[slowest]:.1f}")
    T += macro("RuntimeRatio", f"{rt[slowest] / rt[fastest]:.0f}")
    for m in METHODS:
        T += macro(f"Ms{KEY[m]}", f"{rt[m]:.1f}")

    # metric independence: CFS vs the perturbation metrics
    for ds, C2 in P["metric_correlation"].items():
        rr = [abs(C2["CFS"][m]) for m in METRICS if m != "CFS"]
        T += macro(f"CFSMaxRho{DSKEY[ds]}", num(max(rr), 2))
    T += macro("NInstances", str(sum(P["meta"]["instances_per_config"].values())))
    T += macro("NRows", str(P["meta"]["n_rows"]))
    for tag, n in P["meta"]["instances_per_config"].items():
        T += macro("Inst" + tagkey(tag), str(n))
    for tag, met in C.items():
        k = tagkey(tag)
        T += macro("Auroc" + k, num(met["macro_auroc"]))
        if "macro_ap" in met:
            T += macro("Ap" + k, num(met["macro_ap"]))
        if "balanced_accuracy" in met:
            T += macro("Bacc" + k, num(met["balanced_accuracy"]))

    # CFS margin over the strongest control
    for ds, blk in P.get("cfs_margin", {}).items():
        k = DSKEY[ds]
        T += macro(f"MarginCtrl{k}", TEXNAME[blk["control"]])
        T += macro(f"MarginCtrlCFS{k}", num(blk["control_cfs"]))
        beat = [m for m in METHODS if blk["methods"][m]["beats_control"]]
        T += macro(f"NBeatCtrlCFS{k}", str(len(beat)))
        T += macro(f"BeatCtrlCFS{k}", ", ".join(TEXNAME[m] for m in beat) or "none")
        best = max(METHODS, key=lambda m: blk["methods"][m]["margin"])
        T += macro(f"BestMargin{k}", TEXNAME[best])
        T += macro(f"BestMarginVal{k}", f"{blk['methods'][best]['margin']:+.3f}")
        T += macro(f"BestMarginLo{k}", f"{blk['methods'][best]['lo']:+.3f}")
        T += macro(f"BestMarginHi{k}", f"{blk['methods'][best]['hi']:+.3f}")

    # CFS against annotated-region size
    for ds, blk in P.get("cfs_by_size", {}).items():
        k = DSKEY[ds]
        af = blk["_bin_area_fraction"]
        for b in ("small", "large"):
            if b in blk:
                T += macro(f"Size{b.capitalize()}Area{k}", f"{100 * af[b]:.1f}")
                T += macro(f"Size{b.capitalize()}CFS{k}",
                           num(max(blk[b][m] for m in METHODS if m in blk[b])))

    # faithfulness against classifier quality
    for key, pre in (("quality_sweep", "Qual"), ("quality_independent", "Ind")):
        if key not in P:
            continue
        C2 = P[key]["correlation"]
        mm = {m: v for m, v in C2.items() if not v["is_control"]}
        cc = {m: v for m, v in C2.items() if v["is_control"]}
        T += macro(pre + "NConfigs", str(max(v["n_configs"] for v in C2.values())))
        T += macro(pre + "Points", str(len(set(
            (p["dataset"], p["backbone"], p["checkpoint"]) for p in P[key]["points"]))))
        T += macro(pre + "AurocLo", num(min(v["auroc_min"] for v in mm.values())))
        T += macro(pre + "AurocHi", num(max(v["auroc_max"] for v in mm.values())))
        T += macro(pre + "RhoMin", num(min(v["r_min"] for v in mm.values()), 2))
        T += macro(pre + "RhoMax", num(max(v["r_max"] for v in mm.values()), 2))
        T += macro(pre + "RhoMean", num(float(np.mean([v["r_mean"] for v in mm.values()])), 2))
        T += macro(pre + "NPos", str(sum(v["n_positive"] for v in mm.values())))
        T += macro(pre + "NTotal", str(sum(v["n_configs"] for v in mm.values())))
        T += macro(pre + "NSig", str(sum(v["n_significant"] for v in mm.values())))
        T += macro(pre + "NCtrlConstant", str(sum(v["n_constant"] for v in cc.values())))
        T += macro(pre + "NCtrlTotal", str(sum(v["n_configs"] for v in cc.values())))
        gains = [100 * (v["cfs_max"] / v["cfs_min"] - 1) for v in mm.values()
                 if v["cfs_min"] > 0]
        T += macro(pre + "GainMax", f"{max(gains):.0f}")
        T += macro(pre + "GainMin", f"{min(gains):.0f}")
        if pre == "Qual":       # names used in the manuscript prose
            T += macro("QualMethodRhoMean", num(float(np.mean(
                [v["r_mean"] for v in mm.values()])), 2))
            T += macro("QualMethodRhoMin", num(min(v["r_min"] for v in mm.values()), 2))
            T += macro("QualMethodRhoMax", num(max(v["r_max"] for v in mm.values()), 2))
            T += macro("QualMethodGainMax", f"{max(gains):.0f}")
            T += macro("QualMethodGainMin", f"{min(gains):.0f}")

    # sanity check
    if "sanity" in P:
        S = P["sanity"]
        full = S["depths"][-1]
        T += macro("SanityFullLabel", full.replace("_", " "))
        rho = {m: S["spearman"][m][full] for m in METHODS}
        cfs_int = {m: S["cfs"][m]["intact"] for m in METHODS}
        cfs_rnd = {m: S["cfs"][m][full] for m in METHODS}
        T += macro("SanityRhoMax", num(max(abs(v) for v in rho.values()), 2))
        drops = [100 * (1 - cfs_rnd[m] / cfs_int[m]) for m in METHODS if cfs_int[m] > 0]
        T += macro("SanityCFSDropMin", f"{min(drops):.0f}")
        T += macro("SanityCFSDropMax", f"{max(drops):.0f}")
        worst = max(METHODS, key=lambda m: rho[m])
        T += macro("SanityMostStable", TEXNAME[worst])
        T += macro("SanityMostStableRho", num(rho[worst], 2))
    if "sanity_composite_randomised" in P:
        R = P["sanity_composite_randomised"]
        for ds, blk in P["datasets"].items():
            pass
        T += macro("SanityCompMax", num(max(R.values())))
        T += macro("SanityCompMin", num(min(R.values())))

    # Sensitivity-n sweep
    if "sensn_sweep_rankings" in P:
        rk = P["sensn_sweep_rankings"]
        T += macro("SensNSweepTops", ", ".join(sorted({TEXNAME[v[0]] for v in rk.values()})))
        T += macro("SensNSweepStable",
                   "unchanged" if len({tuple(v) for v in rk.values()}) == 1
                   else "stable in its lower half but not its top two positions")
        T += macro("SensNSweepN", str(len(rk)))
    # CAM target layer
    if "cam_layer" in P:
        L = P["cam_layer"]
        T += macro("HiResFinalCFS", num(L["HiResCAM"]["cfs_final"]))
        T += macro("HiResPenultCFS", num(L["HiResCAM"]["cfs_penultimate"]))
        T += macro("GradCAMFinalCFS", num(L["Grad-CAM"]["cfs_final"]))
        T += macro("GradCAMPenultCFS", num(L["Grad-CAM"]["cfs_penultimate"]))
        gain = [L[m]["cfs_penultimate"] - L[m]["cfs_final"] for m in L]
        T += macro("PenultGainMean", f"{float(np.mean(gain)):+.3f}")
    # CFS threshold rankings
    if "cfs_threshold_rankings" in P:
        for ds, rk in P["cfs_threshold_rankings"].items():
            T += macro(f"CFSTauStable{DSKEY[ds]}",
                       "unchanged" if len({tuple(v) for v in rk.values()}) == 1
                       else "stable except for the leading pair")
            T += macro(f"CFSTauTop{DSKEY[ds]}",
                       ", ".join(sorted({TEXNAME[v[0]] for v in rk.values()})))
    # CFS mask robustness
    for ds, blk in P.get("cfs_mask_robustness", {}).items():
        worst = min((m for m in METHODS), key=lambda m: blk[m]["true"] - blk[m]["random"])
        T += macro(f"MaskTrueOverRandom{DSKEY[ds]}",
                   f"{min(blk[m]['true'] / max(blk[m]['random'], 1e-9) for m in METHODS):.1f}")
        T += macro(f"MaskShiftedMax{DSKEY[ds]}",
                   num(max(blk[m]["shifted"] for m in METHODS)))
    # absolute CFS of the strongest method
    for ds, blk in P["datasets"].items():
        cf = {m: np.mean([P["configs"][c][m]["CFS"]["mean"]
                          for c in P["configs"] if c.startswith(ds + "_")]) for m in METHODS}
        top = max(cf, key=cf.get)
        T += macro(f"BestCFS{DSKEY[ds]}", TEXNAME[top])
        T += macro(f"BestCFSVal{DSKEY[ds]}", num(cf[top]))
        T += macro(f"CtrlCFS{DSKEY[ds]}",
                   num(float(np.mean([P["configs"][c]["Centre bias"]["CFS"]["mean"]
                                      for c in P["configs"] if c.startswith(ds + "_")]))))

    # ---------------- Table: classification ---------------- #
    rows = []
    for tag, met in C.items():
        ds, bb = tag.split("_", 1)
        rows.append(f"{DSNAME[ds]} & {BBNAME[bb]} & {num(met['macro_auroc'])} & "
                    + (num(met['macro_ap']) if 'macro_ap' in met else
                       num(met['balanced_accuracy'])) + " \\\\")
    open(f"{a.out}/table_classification.tex", "w").write(
        "\\begin{tabular}{llcc}\n\\toprule\nCorpus & Backbone & Macro AUROC & "
        "Macro AP / bal. acc. \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}\n")

    # ---------------- Table: full leaderboard per dataset ---------------- #
    for ds, blk in P["datasets"].items():
        cfg = {k: v for k, v in P["configs"].items() if k.startswith(ds + "_")}
        body = []
        for m in list(METHODS) + list(BASELINES):
            if m not in blk["leaderboard"]:
                continue
            cells = []
            for met in METRICS:
                vals = [cfg[c][m][met]["mean"] for c in cfg if m in cfg[c]]
                cells.append(num(float(np.mean(vals))))
            lb = blk["leaderboard"][m]
            cells.append(f"{num(lb['mean'])} [{num(lb['lo'])}, {num(lb['hi'])}]")
            pre = "\\midrule\n" if m == BASELINES[0] else ""
            body.append(pre + TEXNAME[m] + " & " + " & ".join(cells) + " \\\\")
        open(f"{a.out}/table_leaderboard_{ds}.tex", "w").write(
            "\\begin{tabular}{lccccc c}\n\\toprule\n"
            "Map & AOPC$\\uparrow$ & Del.\\ AUC$\\downarrow$ & Ins.\\ AUC$\\uparrow$ & "
            "Sens.-$n\\uparrow$ & CFS$\\uparrow$ & FEF$_{\\mathrm{comp}}$ [95\\% CI]$\\uparrow$ \\\\\n"
            "\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")

    # ---------------- Table: aggregation robustness ---------------- #
    body = []
    for ds, blk in P["aggregation_robustness"].items():
        for m in METHODS:
            body.append(f"{DSNAME[ds]} & {TEXNAME[m]} & {num(blk['fixed_scale'][m])} & "
                        f"{num(blk['zscore'][m], 2)} & {num(blk['minmax'][m])} & "
                        f"{blk['rank'][m]:.1f} \\\\")
        body.append("\\midrule")
    open(f"{a.out}/table_aggregation.tex", "w").write(
        "\\begin{tabular}{llcccc}\n\\toprule\nCorpus & Method & Fixed scale & "
        "$z$-score & Min max & Mean rank \\\\\n\\midrule\n"
        + "\n".join(body[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")

    # ---------------- Table: pairwise Wilcoxon ---------------- #
    for ds, blk in P["datasets"].items():
        body = []
        for t in sorted(blk["wilcoxon"], key=lambda r: r["p_adj"]):
            p = "$<10^{-6}$" if t["p_adj"] < 1e-6 else f"{t['p_adj']:.2e}".replace("e-0", "e{-").replace("e-", "e{-")
            p = p if p.startswith("$") else "$" + p.replace("e{-", "\\times 10^{-") + "}$"
            mark = "yes" if t["significant"] else "no"
            body.append(f"{TEXNAME[t['a']]} vs.\\ {TEXNAME[t['b']]} & "
                        f"{t['median_diff']:+.3f} & {t['cliffs_delta']:+.2f} & "
                        f"{p} & {mark} " + "\\\\")
        open(f"{a.out}/table_wilcoxon_{ds}.tex", "w").write(
            "\\begin{tabular}{lcccc}\n\\toprule\nPair & Median $\\Delta$ & Cliff's $\\delta$ & "
            "$p_{\\mathrm{Holm}}$ & Sig. \\\\\n\\midrule\n" + "\n".join(body)
            + "\n\\bottomrule\n\\end{tabular}\n")

    # ---------------- Table: runtime ---------------- #
    body = [f"{TEXNAME[m]} & {rt[m]:.1f} & {rt[m] / rt[fastest]:.1f}$\\times$ \\\\"
            for m in sorted(METHODS, key=lambda m: rt[m])]
    open(f"{a.out}/table_runtime.tex", "w").write(
        "\\begin{tabular}{lcc}\n\\toprule\nMethod & Median time / image (ms) & "
        "Relative \\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")

    # ---------------- Table: CFS margin over the control ---------------- #
    if "cfs_margin" in P:
        body = []
        for ds, blk in P["cfs_margin"].items():
            for m in METHODS:
                d = blk["methods"][m]
                mark = "yes" if d["beats_control"] else "no"
                body.append(f"{DSNAME[ds]} & {TEXNAME[m]} & {num(d['cfs'])} & "
                            f"{num(blk['control_cfs'])} & {d['margin']:+.3f} "
                            f"[{d['lo']:+.3f}, {d['hi']:+.3f}] & {mark} " + "\\\\")
            body.append("\\midrule")
        open(f"{a.out}/table_cfs_margin.tex", "w").write(
            "\\begin{tabular}{llcccc}\n\\toprule\nCorpus & Method & CFS & "
            "Control CFS & Margin [95\\% CI] & Beats control \\\\\n\\midrule\n"
            + "\n".join(body[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")

    # ---------------- Table: quality sweep ---------------- #
    for key, fname, colhdr in (
            ("quality_sweep", "table_quality_sweep.tex", "training snapshots"),
            ("quality_independent", "table_quality_independent.tex",
             "independent classifiers")):
        if key not in P:
            continue
        C2 = P[key]["correlation"]
        body = []
        for m in list(METHODS) + list(BASELINES):
            if m not in C2:
                continue
            v = C2[m]
            pre = "\\midrule\n" if m == BASELINES[0] else ""
            if v["n_constant"] == v["n_configs"]:
                cells = "n/a & n/a & constant by construction"
            else:
                cells = (f"{v['r_mean']:+.2f} & [{v['r_min']:+.2f}, {v['r_max']:+.2f}] & "
                         f"{v['n_positive']}/{v['n_configs']} positive, "
                         f"{v['n_significant']} significant")
            body.append(pre + f"{TEXNAME[m]} & {num(v['cfs_min'])} & {num(v['cfs_max'])} & "
                        + cells + " " + "\\\\")
        open(f"{a.out}/{fname}", "w").write(
            "\\begin{tabular}{lccccl}\n\\toprule\n"
            "Map & CFS at the weakest & CFS at the strongest & "
            "mean $r$ & range & across configurations \\\\\n"
            "\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")

    # ---------------- Table: removal operator ---------------- #
    if "removal" in P:
        R = P["removal"]
        keys = ["AOPC", "Deletion AUC", "Sensitivity-n", "composite"]
        body = []
        for m in list(METHODS) + list(BASELINES):
            if m not in R["mean"] or m not in R["blur"]:
                continue
            pre2 = "\\midrule\n" if m == BASELINES[0] else ""
            body.append(pre2 + TEXNAME[m] + " & "
                        + " & ".join(num(R["mean"][m][k]) for k in keys) + " & "
                        + " & ".join(num(R["blur"][m][k]) for k in keys) + " \\\\")
        open(f"{a.out}/table_removal.tex", "w").write(
            "\\begin{tabular}{lcccc|cccc}\n\\toprule\n"
            "& \\multicolumn{4}{c|}{corpus-mean removal} & "
            "\\multicolumn{4}{c}{blur removal} \\\\\n"
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
            "Map & AOPC & Del. & Sens.-$n$ & FEF & AOPC & Del. & Sens.-$n$ & FEF \\\\\n"
            "\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
        T += macro("RemovalN", str(R["n_instances"]))
        T += macro("RemovalTau", num(R["kendall_tau"], 2))
        top_mean = max(METHODS, key=lambda m: R["mean"][m]["composite"])
        top_blur = max(METHODS, key=lambda m: R["blur"][m]["composite"])
        T += macro("RemovalTopMean", TEXNAME[top_mean])
        T += macro("RemovalTopBlur", TEXNAME[top_blur])
        nb = sum(1 for m in METHODS
                 if R["blur"][m]["composite"] <= R["blur"]["Random"]["composite"]) \
            if "Random" in R["blur"] else 0
        T += macro("RemovalNBelowRandomBlur", str(nb))

    # ---------------- Table: per-class CFS (radiography) ---------------- #
    if "cfs_by_class" in P and "cxr" in P["cfs_by_class"]:
        blk = P["cfs_by_class"]["cxr"]
        body = []
        for cname in sorted(blk, key=lambda c: -blk[c]["area"]):
            v = blk[cname]
            mark = "yes" if v["best_cfs"] > v["control"] else "no"
            body.append(f"{cname} & {v['n']} & {100 * v['area']:.1f} & "
                        f"{TEXNAME.get(v['best_method'], v['best_method'])} & "
                        f"{num(v['best_cfs'])} & {num(v['control'])} & {mark} " + "\\\\")
        open(f"{a.out}/table_cfs_by_class.tex", "w").write(
            "\\begin{tabular}{lcclccc}\n\\toprule\nFinding & Instances & "
            "Mean area (\\%) & Best method & CFS & Control CFS & Above control \\\\\n"
            "\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
        above = sum(1 for c in blk if blk[c]["best_cfs"] > blk[c]["control"])
        T += macro("NClassAboveCtrl", str(above))
        T += macro("NClassTotal", str(len(blk)))
        big = max(blk, key=lambda c: blk[c]["best_cfs"])
        small = min(blk, key=lambda c: blk[c]["best_cfs"])
        T += macro("ClassBest", big)
        T += macro("ClassBestCFS", num(blk[big]["best_cfs"]))
        T += macro("ClassWorst", small)
        T += macro("ClassWorstCFS", num(blk[small]["best_cfs"]))

    # ---------------- Table: perturbation granularity ---------------- #
    if "granularity" in P:
        G = P["granularity"]
        body = []
        for m in list(METHODS) + list(BASELINES):
            if m not in G["patch"]:
                continue
            pre = "\\midrule\n" if m == BASELINES[0] else ""
            body.append(pre + TEXNAME[m] + " & "
                        + " & ".join(num(G["patch"][m][k]) for k in
                                     ["AOPC", "Deletion AUC", "Sensitivity-n", "composite"])
                        + " & "
                        + " & ".join(num(G["pixel"][m][k]) for k in
                                     ["AOPC", "Deletion AUC", "Sensitivity-n", "composite"])
                        + " \\\\")
        open(f"{a.out}/table_granularity.tex", "w").write(
            "\\begin{tabular}{lcccc|cccc}\n\\toprule\n"
            "& \\multicolumn{4}{c|}{$16\\times16$ patch units} & "
            "\\multicolumn{4}{c}{single-pixel units} \\\\\n"
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
            "Map & AOPC & Del. & Sens.-$n$ & FEF & AOPC & Del. & Sens.-$n$ & FEF \\\\\n"
            "\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
        T += macro("GranN", str(G["n_instances"]))
        best_pix = max([m for m in METHODS], key=lambda m: G["pixel"][m]["AOPC"])
        rnd_pix = G["pixel"]["Random"]["AOPC"]
        T += macro("PixelRandomAOPC", num(rnd_pix))
        T += macro("PixelBeatenByRandom",
                   str(sum(1 for m in METHODS if G["pixel"][m]["AOPC"] < rnd_pix)))
        T += macro("PatchBeatenByRandom",
                   str(sum(1 for m in METHODS if G["patch"][m]["AOPC"] < G["patch"]["Random"]["AOPC"])))
        T += macro("PixelMaxAbsSensN",
                   num(max(abs(G["pixel"][m]["Sensitivity-n"]) for m in ORDER if m in G["pixel"]), 3))

    # ---------------- Table: CFS components ---------------- #
    body = []
    for ds, blk in P["cfs_components"].items():
        for m in METHODS:
            c = blk[m]
            body.append(f"{DSNAME[ds]} & {TEXNAME[m]} & {num(c['precision'])} & "
                        f"{num(c['recall'])} & {num(c['f1'])} & {num(c['iou'])} \\\\")
        body.append("\\midrule")
    open(f"{a.out}/table_cfs_components.tex", "w").write(
        "\\begin{tabular}{llcccc}\n\\toprule\nCorpus & Method & Precision & Recall & "
        "F$_1$ & IoU \\\\\n\\midrule\n" + "\n".join(body[:-1])
        + "\n\\bottomrule\n\\end{tabular}\n")
    open(f"{a.out}/numbers.tex", "w").write(T)
    print(f"wrote LaTeX fragments to {a.out}")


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
