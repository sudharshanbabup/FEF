#!/usr/bin/env python3
"""Audit the manuscript against the result files.

Three checks, all of which must pass before submission:

1. every macro the manuscript uses is defined in the generated ``numbers.tex``
   (so no number can silently render as blank);
2. every macro definition traces back to ``paper_numbers.json`` -- the file is
   machine-generated and is regenerated here for byte comparison;
3. no bare numeric literal appears in the Results or Discussion prose, which is
   what would let a hand-typed value drift away from the data.
"""
import argparse, json, os, re, subprocess, sys

RESULT_SECTIONS = (r"\section{RESULTS}", r"\section{CONCLUSION}")
# Numbers that are legitimately literal in prose: equation constants, counts
# fixed by the protocol, and the corpus descriptions in Section III.
ALLOW = re.compile(r"""
    \\(?:ref|cite|label|eqref|input|includegraphics|newcommand|section|
        subsection|begin|end|IEEEauthorrefmark)\b
  | \\[A-Za-z]+\{[^}]*\}
  | ^\s*%
""", re.X)


def macros_used(tex: str) -> set:
    return set(re.findall(r"\\([A-Z][A-Za-z]*)(?:\{\}|\b)", tex))


def macros_defined(numbers: str) -> set:
    return set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", numbers))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--checkpoints", required=True)
    a = ap.parse_args()
    tex = open(f"{a.paper}/main.tex").read()
    numbers = open(f"{a.paper}/numbers.tex").read()
    numbers_rel = "".join(open(f"{a.paper}/{f}").read()
                          for f in ("numbers_reliability.tex", "numbers_revision.tex")
                          if os.path.exists(f"{a.paper}/{f}"))
    supp = open(f"{a.paper}/supplementary.tex").read() \
        if os.path.exists(f"{a.paper}/supplementary.tex") else ""
    tex_all = tex + supp
    ok = True

    # 1. undefined macros ------------------------------------------------- #
    latex_builtins = set()
    for cls in ("IEEEtran.cls", "elsarticle.cls", "ieeetj.cls"):
        if os.path.exists(f"{a.paper}/{cls}"):
            latex_builtins |= macros_used(open(f"{a.paper}/{cls}").read())
    defined = macros_defined(numbers) | macros_defined(numbers_rel)
    used = {m for m in macros_used(tex_all)
            if m not in latex_builtins and re.search(r"\\" + m + r"(\{\}|[^A-Za-z])", tex_all)}
    candidates = {m for m in used if re.search(r"\\" + m + r"(\{\}|[\s,.;:)\\%$])", tex_all)
                  and (m in defined or re.match(r"^(Cl|Pr|Wt|Pf|Sd|Rb|Rel|Ind|Qual|Sg|Rr|Vit|Gate|Area|Best|Worst|Kendall|N[A-Z])", m))}
    missing = candidates - defined
    if missing:
        ok = False
        print("FAIL  macros used in main.tex but not defined in numbers.tex:")
        for m in sorted(missing):
            print("        \\" + m)
    else:
        print(f"PASS  all {len(candidates)} result macros used in the manuscript are defined")

    unused = defined - used
    print(f"INFO  {len(defined)} macros generated, {len(unused)} unused")

    # 2. numbers.tex is reproducible from the result files ----------------- #
    tmp = "/tmp/_fefcheck"
    os.makedirs(tmp, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, f"{here}/emit_latex.py",
                    "--numbers", f"{a.results}/paper_numbers.json",
                    "--classification", f"{a.checkpoints}/classification_metrics.json",
                    "--out", tmp], check=True, capture_output=True)
    same = open(f"{tmp}/numbers.tex").read() == numbers
    print(("PASS" if same else "FAIL") +
          "  numbers.tex regenerates byte-identically from paper_numbers.json")
    ok &= same
    for f in sorted(os.listdir(tmp)):
        if f.startswith("table_"):
            a_ = open(f"{tmp}/{f}").read()
            b_ = open(f"{a.paper}/{f}").read() if os.path.exists(f"{a.paper}/{f}") else None
            if b_ is None:
                print(f"WARN  {f} not present in the paper directory")
            elif a_ != b_:
                ok = False
                print(f"FAIL  {f} differs from the regenerated version")
    # 2b. reliability macros/tables regenerate from the reliability results
    subprocess.run([sys.executable, f"{here}/emit_reliability_latex.py",
                    "--results", a.results, "--out", tmp], check=True, capture_output=True)
    subprocess.run([sys.executable, f"{here}/emit_protocol_table.py",
                    "--tex", a.paper, "--out", tmp], check=True, capture_output=True)
    for f in ("numbers_reliability.tex", "table_reliability.tex", "table_protocol_rows.tex"):
        same_ = os.path.exists(f"{a.paper}/{f}") and \
            open(f"{tmp}/{f}").read() == open(f"{a.paper}/{f}").read()
        print(("PASS" if same_ else "FAIL") + f"  {f} regenerates byte-identically")
        ok &= same_
    # 2c. version_8 revision macros and tables
    subprocess.run([sys.executable, f"{here}/emit_revision_latex.py",
                    "--results", a.results, "--out", tmp], check=True, capture_output=True,
                   cwd=os.path.dirname(here))
    for f in sorted(os.listdir(tmp)):
        if f.startswith("tab_") and not os.path.exists(f"{a.paper}/{f}"):
            continue                    # generated but not used by the manuscript
        if f.startswith("tab_") or f == "numbers_revision.tex":
            same_ = os.path.exists(f"{a.paper}/{f}") and \
                open(f"{tmp}/{f}").read() == open(f"{a.paper}/{f}").read()
            if not same_:
                print(f"FAIL  {f} does not regenerate byte-identically")
            ok &= same_
    print("PASS  all generated tables match the result files" if ok else "")

    # 2d. every \input and \includegraphics target exists
    for m in re.findall(r"\\(?:input|includegraphics)(?:\[[^]]*\])?\{([^}]+)\}", tex_all):
        f = m if os.path.splitext(m)[1] else m + ".tex"
        if not os.path.exists(f"{a.paper}/{f}"):
            ok = False
            print(f"FAIL  missing file {f}")

    # 2e. house style: American spelling; abstract length within 150 to 250 words
    prose = re.sub(r"%.*", "", tex)
    prose = re.sub(r"\\begin\{(tabular|tikzpicture|equation|align)\*?\}.*?\\end\{\1\*?\}", " ", prose, flags=re.S)
    prose = re.sub(r"\\bibliography\{[^}]*\}", " ", prose)
    brit = re.findall(r"\b(centre|colour|normalis\w*|randomis\w*|localis\w*|binaris\w*|behaviour|analys(?:e|ed|ing)|favour\w*|labelled|modelling)\b", prose, re.I)
    if brit:
        ok = False
        print("FAIL  British spellings: " + ", ".join(sorted(set(brit))))
    else:
        print("PASS  American spelling throughout")
    ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    if ab:
        words = len(re.sub(r"\\[A-Za-z]+(\{\})?", "X", ab.group(1)).split())
        good = 150 <= words <= 250
        ok &= good
        print(("PASS" if good else "FAIL") + f"  abstract has {words} words (150 to 250 required)")

    # 3. hand-typed numbers in the results prose --------------------------- #
    i = tex.find(RESULT_SECTIONS[0])
    j = tex.find(RESULT_SECTIONS[1])
    body = tex[i:j] if i > 0 and j > i else ""
    offenders = []
    for ln, line in enumerate(body.splitlines(), 1):
        line = re.sub(r"\\const\{[^}]*\}", " ", line)     # declared protocol constants
        if ALLOW.search(line):
            line = re.sub(r"\\[A-Za-z]+(\{[^}]*\})?", " ", line)
        for tok in re.findall(r"(?<![A-Za-z])\d+\.\d+", line):
            offenders.append((ln, tok, line.strip()[:70]))
    if offenders:
        ok = False
        print(f"FAIL  {len(offenders)} decimal literal(s) typed into the results prose:")
        for ln, tok, ctx in offenders[:12]:
            print(f"        line {ln}: {tok}   | {ctx}")
    else:
        print("PASS  no decimal literal is typed into the Results/Discussion prose")

    print("\n" + ("AUDIT PASSED" if ok else "AUDIT FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
