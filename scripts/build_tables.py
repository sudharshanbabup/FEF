#!/usr/bin/env python3
"""Aggregate the per-instance CSVs into every table and number the paper prints.

Nothing downstream of this file is entered by hand: ``results/paper_numbers.json``
is the single source of truth that ``scripts/check_paper.py`` audits the
manuscript against.
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from fef.metrics import METRICS
from fef.attributions import METHODS
from fef.baselines import BASELINES
from fef.composite import (composite_per_image, aggregate_zscore, aggregate_rank,
                           aggregate_minmax, to_unit)
from fef.stats import bca_ci, pairwise_wilcoxon

ORDER = list(METHODS) + list(BASELINES)

# The two backbones name their stages differently; map both onto the cascade
# position so the depths can be averaged and plotted together.
DEPTH_CANON = {"intact": "intact",
               "logits+stage4": "output block", "logits+stage8": "output block",
               "\u2026+stage3": "+ upper stage", "\u2026+stage5": "+ upper stage",
               "\u2026+stage1": "+ lower stage", "all layers": "all layers"}
DEPTH_ORDER = ["intact", "output block", "+ upper stage", "+ lower stage", "all layers"]



def _quality_block(P, results, pattern, key):
    """Within-configuration CFS-versus-AUROC correlation for one sweep mode."""
    from scipy import stats as _s
    fs = sorted(glob.glob(f"{results}/{pattern}"))
    if pattern == "*_quality_sweep.csv":
        fs = [f for f in fs if "_independent_" not in f]
    if not fs:
        return
    qdf = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    agg = (qdf.groupby(["dataset", "backbone", "checkpoint", "method", "is_control"],
                       as_index=False)
              .agg(cfs=("cfs", "mean"), test_auroc=("test_auroc", "first")))
    per_cfg, corr = {}, {}
    for (ds, bb), gc in agg.groupby(["dataset", "backbone"]):
        cfg = f"{ds}_{bb}"
        per_cfg[cfg] = {}
        for m, gm in gc.groupby("method"):
            gm = gm.sort_values("test_auroc")
            constant = float(gm["cfs"].std()) < 1e-12
            if constant or len(gm) < 3:
                rr, pp = float("nan"), float("nan")
            else:
                r = _s.pearsonr(gm["test_auroc"], gm["cfs"])
                rr, pp = float(r.statistic), float(r.pvalue)
            per_cfg[cfg][m] = dict(pearson_r=rr, p=pp, constant=bool(constant),
                                   n=int(len(gm)),
                                   cfs_min=float(gm["cfs"].iloc[0]),
                                   cfs_max=float(gm["cfs"].iloc[-1]),
                                   auroc_min=float(gm["test_auroc"].min()),
                                   auroc_max=float(gm["test_auroc"].max()),
                                   is_control=bool(gm["is_control"].iloc[0]))
    for m in list(METHODS) + list(BASELINES):
        vals = [per_cfg[c][m] for c in per_cfg if m in per_cfg[c]]
        if not vals:
            continue
        rs = [v["pearson_r"] for v in vals if np.isfinite(v["pearson_r"])]
        corr[m] = dict(is_control=vals[0]["is_control"], n_configs=len(vals),
                       n_constant=sum(v["constant"] for v in vals),
                       n_positive=sum(r > 0 for r in rs),
                       n_significant=sum(v["p"] < 0.05 and v["pearson_r"] > 0
                                         for v in vals if np.isfinite(v["p"])),
                       r_mean=float(np.mean(rs)) if rs else float("nan"),
                       r_min=float(np.min(rs)) if rs else float("nan"),
                       r_max=float(np.max(rs)) if rs else float("nan"),
                       cfs_min=float(np.mean([v["cfs_min"] for v in vals])),
                       cfs_max=float(np.mean([v["cfs_max"] for v in vals])),
                       auroc_min=float(np.mean([v["auroc_min"] for v in vals])),
                       auroc_max=float(np.mean([v["auroc_max"] for v in vals])))
    P[key] = {"points": agg.to_dict("records"), "per_config": per_cfg,
              "correlation": corr}


def load(results: str) -> pd.DataFrame:
    fs = sorted(glob.glob(f"{results}/*_per_instance.csv"))   # top level only
    if not fs:
        raise SystemExit(f"no per-instance files in {results}")
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df = df.rename(columns={"map": "attribution"})
    df["composite"] = composite_per_image(df[list(METRICS)].to_dict("records"))
    return df


def config_table(df, ds, backbone):
    sub = df[(df.dataset == ds) & (df.backbone == backbone)]
    out = {}
    for name, g in sub.groupby("attribution"):
        rec = {}
        for m in list(METRICS) + ["composite"]:
            mean, lo, hi = bca_ci(g[m].to_numpy())
            rec[m] = dict(mean=mean, lo=lo, hi=hi)
        rec["attr_ms"] = float(np.median(g["attr_ms"]))
        rec["n"] = int(len(g))
        out[name] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = load(a.results)
    P = {"configs": {}, "meta": {}}

    P["meta"]["n_rows"] = int(len(df))
    P["meta"]["instances_per_config"] = {
        f"{d}_{b}": int(g.instance.nunique())
        for (d, b), g in df.groupby(["dataset", "backbone"])}

    # ---- per-configuration tables --------------------------------------- #
    for (ds, bb), _ in df.groupby(["dataset", "backbone"]):
        P["configs"][f"{ds}_{bb}"] = config_table(df, ds, bb)

    # ---- pooled per-dataset leaderboard --------------------------------- #
    P["datasets"] = {}
    for ds, g in df.groupby("dataset"):
        per_method = {m: g[g.attribution == m].sort_values(["backbone", "instance"])["composite"].to_numpy()
                      for m in ORDER if (g.attribution == m).any()}
        lb = {}
        for m, v in per_method.items():
            mean, lo, hi = bca_ci(v)
            lb[m] = dict(mean=mean, lo=lo, hi=hi, n=int(len(v)))
        tests, thresh, npairs = pairwise_wilcoxon(
            {m: per_method[m] for m in METHODS if m in per_method}, alpha=0.05)
        P["datasets"][ds] = dict(leaderboard=lb, wilcoxon=tests,
                                 alpha=0.05, n_pairs=npairs,
                                 bonferroni_threshold=0.05 / npairs)

    # ---- per-configuration composite ranking + cross-config agreement ----- #
    from scipy import stats as _st
    P["config_ranking"] = {}
    for cfg, tbl in P["configs"].items():
        P["config_ranking"][cfg] = [m for m, _ in sorted(
            ((m, tbl[m]["composite"]["mean"]) for m in tbl), key=lambda kv: -kv[1])]
    cfgs = sorted(P["configs"])
    P["cross_config_kendall"] = {}
    for i in range(len(cfgs)):
        for j in range(i + 1, len(cfgs)):
            a_, b_ = cfgs[i], cfgs[j]
            common = [m for m in METHODS if m in P["configs"][a_] and m in P["configs"][b_]]
            va = [P["configs"][a_][m]["composite"]["mean"] for m in common]
            vb = [P["configs"][b_][m]["composite"]["mean"] for m in common]
            P["cross_config_kendall"][f"{a_}|{b_}"] = float(_st.kendalltau(va, vb).statistic)

    # ---- how many methods fall below the strongest control ----------------- #
    P["control_crossings"] = {}
    for ds, blk in P["datasets"].items():
        lb = blk["leaderboard"]
        best_ctrl = max((m for m in BASELINES if m in lb), key=lambda m: lb[m]["mean"])
        below = [m for m in METHODS if m in lb and lb[m]["mean"] <= lb[best_ctrl]["mean"]]
        P["control_crossings"][ds] = dict(best_control=best_ctrl,
                                          best_control_score=lb[best_ctrl]["mean"],
                                          methods_below=below, n_below=len(below))
    P["control_crossings_per_config"] = {}
    for cfg, tbl in P["configs"].items():
        bc = max((m for m in BASELINES if m in tbl),
                 key=lambda m: tbl[m]["composite"]["mean"])
        below = [m for m in METHODS if m in tbl and
                 tbl[m]["composite"]["mean"] <= tbl[bc]["composite"]["mean"]]
        P["control_crossings_per_config"][cfg] = dict(best_control=bc, n_below=len(below),
                                                      methods_below=below)

    # ---- aggregation robustness ----------------------------------------- #
    P["aggregation_robustness"] = {}
    for ds, g in df.groupby("dataset"):
        table = {m: {meth: float(g[g.attribution == meth][m].mean()) for meth in METHODS}
                 for m in METRICS}
        fixed = {meth: float(np.nanmean(g[g.attribution == meth]["composite"])) for meth in METHODS}
        P["aggregation_robustness"][ds] = dict(
            fixed_scale=fixed, zscore=aggregate_zscore(table),
            rank=aggregate_rank(table), minmax=aggregate_minmax(table),
            rankings={k: [m for m, _ in sorted(v.items(),
                          key=lambda kv: kv[1], reverse=(k != "rank"))]
                      for k, v in dict(fixed_scale=fixed,
                                       zscore=aggregate_zscore(table),
                                       rank=aggregate_rank(table),
                                       minmax=aggregate_minmax(table)).items()})

    # ---- CFS threshold and mask-robustness ablations --------------------- #
    tau_cols = [c for c in df.columns if c.startswith("CFS@tau=")]
    P["cfs_threshold"] = {ds: {m: {c: float(g[g.attribution == m][c].mean()) for c in tau_cols}
                               for m in ORDER if (g.attribution == m).any()}
                          for ds, g in df.groupby("dataset")}
    ctrl_cols = [c for c in df.columns if c.startswith("CFS_") and c.endswith("_mask")]
    P["cfs_mask_robustness"] = {ds: {m: dict({"true": float(g[g.attribution == m]["CFS"].mean())},
                                             **{c.replace("CFS_", "").replace("_mask", ""):
                                                float(g[g.attribution == m][c].mean()) for c in ctrl_cols})
                                     for m in ORDER if (g.attribution == m).any()}
                                for ds, g in df.groupby("dataset")}

    # ---- metric correlation --------------------------------------------- #
    xai = df[~df.is_baseline]
    P["metric_correlation"] = {
        ds: pd.DataFrame(g[list(METRICS)].apply(lambda c: to_unit(c.name, c)))
              .corr(method="spearman").round(4).to_dict()
        for ds, g in xai.groupby("dataset")}

    # ---- perturbation granularity ---------------------------------------- #
    gdir = f"{a.results}/granularity"
    if os.path.isdir(gdir):
        gf = sorted(glob.glob(f"{gdir}/*_per_instance.csv"))
        if gf:
            gdf = pd.concat([pd.read_csv(f) for f in gf], ignore_index=True)
            gdf = gdf.rename(columns={"map": "attribution"})
            gdf["composite"] = composite_per_image(gdf[list(METRICS)].to_dict("records"))
            ref = df[(df.dataset == gdf.dataset.iloc[0]) &
                     (df.backbone == gdf.backbone.iloc[0]) &
                     (df.instance < gdf.instance.nunique())]
            P["granularity"] = {
                "n_instances": int(gdf.instance.nunique()),
                "config": f"{gdf.dataset.iloc[0]}_{gdf.backbone.iloc[0]}",
                "pixel": {m: {k: float(gdf[gdf.attribution == m][k].mean())
                              for k in list(METRICS) + ["composite"]}
                          for m in ORDER if (gdf.attribution == m).any()},
                "patch": {m: {k: float(ref[ref.attribution == m][k].mean())
                              for k in list(METRICS) + ["composite"]}
                          for m in ORDER if (ref.attribution == m).any()}}

    # ---- removal operator (mean vs blur) ----------------------------------- #
    rdir = f"{a.results}/removal"
    if os.path.isdir(rdir):
        rf = sorted(glob.glob(f"{rdir}/*_per_instance.csv"))
        if rf:
            rdf = pd.concat([pd.read_csv(f) for f in rf], ignore_index=True)
            rdf = rdf.rename(columns={"map": "attribution"})
            rdf["composite"] = composite_per_image(rdf[list(METRICS)].to_dict("records"))
            ref = df[(df.dataset == rdf.dataset.iloc[0]) &
                     (df.backbone == rdf.backbone.iloc[0]) &
                     (df.instance < rdf.instance.nunique())]
            keys = ["AOPC", "Deletion AUC", "Insertion AUC", "Sensitivity-n", "composite"]
            P["removal"] = {
                "n_instances": int(rdf.instance.nunique()),
                "config": f"{rdf.dataset.iloc[0]}_{rdf.backbone.iloc[0]}",
                "blur": {m: {k: float(rdf[rdf.attribution == m][k].mean()) for k in keys}
                         for m in ORDER if (rdf.attribution == m).any()},
                "mean": {m: {k: float(ref[ref.attribution == m][k].mean()) for k in keys}
                         for m in ORDER if (ref.attribution == m).any()}}
            from scipy import stats as _s2
            a_ = [P["removal"]["mean"][m]["composite"] for m in METHODS]
            b_ = [P["removal"]["blur"][m]["composite"] for m in METHODS]
            P["removal"]["kendall_tau"] = float(_s2.kendalltau(a_, b_).statistic)

    # ---- runtime --------------------------------------------------------- #
    P["runtime_ms"] = {m: float(np.median(df[df.attribution == m]["attr_ms"])) for m in METHODS}

    # ---- CFS components --------------------------------------------------- #
    P["cfs_components"] = {ds: {m: {k: float(g[g.attribution == m][f"cfs_{k}"].mean())
                                    for k in ("precision", "recall", "f1", "iou", "tau")}
                                for m in ORDER if (g.attribution == m).any()}
                           for ds, g in df.groupby("dataset")}

    # ---- CFS margin over the strongest control ----------------------------- #
    P["cfs_margin"] = {}
    for ds, g in df.groupby("dataset"):
        ctrl = max(BASELINES, key=lambda m: g[g.attribution == m]["CFS"].mean())
        cv = g[g.attribution == ctrl].sort_values(["backbone", "instance"])["CFS"].to_numpy()
        blk = {"control": ctrl, "control_cfs": float(cv.mean()), "methods": {}}
        for m in METHODS:
            mv = g[g.attribution == m].sort_values(["backbone", "instance"])["CFS"].to_numpy()
            n = min(len(mv), len(cv))
            d = mv[:n] - cv[:n]
            mean, lo, hi = bca_ci(d)
            blk["methods"][m] = dict(cfs=float(mv.mean()), margin=mean, lo=lo, hi=hi,
                                     beats_control=bool(lo > 0))
        P["cfs_margin"][ds] = blk

    # ---- CFS against annotated-region size --------------------------------- #
    P["cfs_by_size"] = {}
    for ds, g in df.groupby("dataset"):
        q = pd.qcut(g["cfs_tau"], 3, labels=["small", "medium", "large"],
                    duplicates="drop")
        P["cfs_by_size"][ds] = {
            str(b): {m: float(g[(q == b) & (g.attribution == m)]["CFS"].mean())
                     for m in ORDER if (g.attribution == m).any()}
            for b in q.cat.categories}
        P["cfs_by_size"][ds]["_bin_area_fraction"] = {
            str(b): float(g[q == b]["cfs_tau"].mean()) for b in q.cat.categories}

    # ---- faithfulness against classifier quality --------------------------- #
    # The correlation must be computed WITHIN a configuration.  Pooling the two
    # corpora mixes CFS scales that differ by an order of magnitude with AUROC
    # ranges that also differ, which manufactures a positive correlation even
    # for the controls, whose CFS is constant by construction.
    for key, pattern in (("quality_sweep", "*_quality_sweep.csv"),
                         ("quality_independent", "*_quality_independent_sweep.csv")):
        _quality_block(P, a.results, pattern, key)

    # ---- per-class CFS ------------------------------------------------------ #
    P["cfs_by_class"] = {}
    for ds, g in df.groupby("dataset"):
        P["cfs_by_class"][ds] = {}
        for cname, gc in g.groupby("class_name"):
            P["cfs_by_class"][ds][cname] = dict(
                n=int(gc.instance.nunique()),
                area=float(gc["cfs_tau"].mean()),
                best_method=max(METHODS, key=lambda m: gc[gc.attribution == m]["CFS"].mean()),
                best_cfs=float(max(gc[gc.attribution == m]["CFS"].mean() for m in METHODS)),
                control=float(gc[gc.attribution == "Centre bias"]["CFS"].mean()))

    # ---- sanity check ------------------------------------------------------ #
    sf = sorted(glob.glob(f"{a.results}/*_sanity_maps.csv"))
    if sf:
        sdf = pd.concat([pd.read_csv(f) for f in sf], ignore_index=True)
        sdf["depth"] = sdf["depth"].map(lambda d: DEPTH_CANON.get(d, d))
        depths = [d for d in DEPTH_ORDER if (sdf.depth == d).any()]
        P["sanity"] = {
            "depths": depths,
            "spearman": {m: {d: float(sdf[(sdf.method == m) & (sdf.depth == d)]["spearman"].mean())
                             for d in depths} for m in METHODS},
            "cfs": {m: {d: float(sdf[(sdf.method == m) & (sdf.depth == d)]["cfs"].mean())
                        for d in depths} for m in METHODS}}
    mf = sorted(glob.glob(f"{a.results}/*_sanity_metrics.csv"))
    if mf:
        mdf = pd.concat([pd.read_csv(f) for f in mf], ignore_index=True)
        mdf = mdf.rename(columns={"map": "attribution"})
        mdf["composite"] = composite_per_image(mdf[list(METRICS)].to_dict("records"))
        P["sanity_composite_randomised"] = {
            m: float(mdf[mdf.attribution == m]["composite"].mean()) for m in METHODS
            if (mdf.attribution == m).any()}

    # ---- Sensitivity-n sweep and CAM target layer --------------------------- #
    nf = sorted(glob.glob(f"{a.results}/*_sensn_sweep.csv"))
    if nf:
        ndf = pd.concat([pd.read_csv(f) for f in nf], ignore_index=True)
        P["sensn_sweep"] = {m: {str(v): float(ndf[(ndf.method == m) & (ndf.n_frac == v)]
                                              ["sensitivity_n"].mean())
                                for v in sorted(ndf.n_frac.unique())} for m in METHODS}
        P["sensn_sweep_rankings"] = {
            str(v): [m for m, _ in sorted(
                ((m, float(ndf[(ndf.method == m) & (ndf.n_frac == v)]["sensitivity_n"].mean()))
                 for m in METHODS), key=lambda kv: -kv[1])]
            for v in sorted(ndf.n_frac.unique())}
    lf = sorted(glob.glob(f"{a.results}/*_cam_layer.csv"))
    if lf:
        ldf = pd.concat([pd.read_csv(f) for f in lf], ignore_index=True)
        P["cam_layer"] = {m: {k: float(ldf[ldf.method == m][k].mean())
                              for k in ("cfs_final", "cfs_penultimate",
                                        "corr_final_vs_penult")}
                          for m in ldf.method.unique()}

    # ---- CFS threshold ranking stability ------------------------------------ #
    P["cfs_threshold_rankings"] = {
        ds: {c: [m for m, _ in sorted(((m, float(g[g.attribution == m][c].mean()))
                                       for m in METHODS), key=lambda kv: -kv[1])]
             for c in tau_cols + ["CFS"]}
        for ds, g in df.groupby("dataset")}

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(P, open(a.out, "w"), indent=2, default=float)
    print(f"wrote {a.out}")
    for ds in P["datasets"]:
        lb = P["datasets"][ds]["leaderboard"]
        print(f"\n{ds} leaderboard (composite FEF, 95 % BCa CI):")
        for m, v in sorted(lb.items(), key=lambda kv: -kv[1]["mean"]):
            print(f"  {m:22s} {v['mean']:.4f}  [{v['lo']:.4f}, {v['hi']:.4f}]  n={v['n']}")


if __name__ == "__main__":
    main()
