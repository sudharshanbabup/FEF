#!/usr/bin/env python3
"""Merge the generated granularity and removal tables into one set of rows.

Both tables score the same instances; their first block (16x16 patch units,
corpus-mean removal) is the same protocol and must agree exactly, which this
script asserts before writing <out>/table_protocol_rows.tex.
"""
import argparse, os, re


def rows(path):
    out = {}
    for ln in open(path):
        ln = ln.strip()
        if ln.count("&") == 8 and ln.endswith("\\\\") and not ln.startswith("Map"):
            cells = [c.strip() for c in ln[:-2].split("&")]
            out[cells[0]] = cells[1:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", required=True, help="directory with the generated tables")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = rows(os.path.join(a.tex, "table_granularity.tex"))
    r = rows(os.path.join(a.tex, "table_removal.tex"))
    assert list(g) == list(r), "row order differs"
    L = []
    for i, k in enumerate(g):
        assert g[k][:4] == r[k][:4], f"patch/mean block differs for {k}"
        L.append(" & ".join([k] + g[k][:4] + g[k][4:] + r[k][4:]) + " \\\\")
        if k == "GradientSHAP":
            L.append("\\midrule")
    open(os.path.join(a.out, "table_protocol_rows.tex"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
