#!/usr/bin/env python3
"""Coverage-risk panel of the per-case reliability audit -> matlab_fig_1 JSON.

Reads results/reliability_curves.json (scripts/run_reliability.py) and writes
<out>/fig_reliability.json. Values are plotted exactly as computed; nothing is
smoothed or interpolated.
"""
import argparse, json, os

BLUE, VERM, GREY = [0.0, 0.447, 0.698], [0.835, 0.369, 0.0], [0.40, 0.40, 0.40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C = json.load(open(os.path.join(a.results, "reliability_curves.json")))
    cov = [round(100 * c, 1) for c in C["coverage"]]
    sel = list(range(0, len(cov), 2))            # every other grid point as a marker
    pick = lambda v: [v[i] for i in sel]
    S = [
        dict(label="ChestX-Det, gate", x=pick(cov), y=pick(C["cxr_gate"]), color=BLUE,
             marker="o", line="-", proposed=True),
        dict(label="ChestX-Det, oracle", x=pick(cov), y=pick(C["cxr_oracle"]), color=BLUE,
             marker="o", line=":", open=True),
        dict(label="ISIC 2017, gate", x=pick(cov), y=pick(C["isic_gate"]), color=VERM,
             marker="s", line="-"),
        dict(label="ISIC 2017, oracle", x=pick(cov), y=pick(C["isic_oracle"]), color=VERM,
             marker="s", line=":", open=True),
        dict(kind="hline", y=C["cxr_random"][0], line="--", color=BLUE, label=""),
        dict(kind="hline", y=C["isic_random"][0], line="--", color=VERM, label=""),
    ]
    P = dict(name="fig_reliability", layout="col", width_in=3.44,
             xlabel="Coverage: explanations shown (%)",
             ylabel="Failure rate among shown",
             xlim=[5, 105], ylim=[0, 1.0], xticks=[10, 30, 50, 70, 90],
             yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], ytickformat="%.1f",
             legend="auto", lock_ylim=False, series=S,
             annotations=[dict(x=30, y=C["isic_random"][0] + 0.045,
                               text="no gate (prevalence)", italic=True)])
    os.makedirs(a.out, exist_ok=True)
    json.dump(P, open(os.path.join(a.out, "fig_reliability.json"), "w"), indent=1)
    print("wrote fig_reliability.json")


if __name__ == "__main__":
    main()
