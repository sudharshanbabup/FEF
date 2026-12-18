#!/usr/bin/env bash
# Regenerate every number, table and figure of the CMPB manuscript from the
# released per-instance score files only (no data download, no GPU, no training).
#   bash scripts/reproduce_from_scores.sh
set -e
RES=results
python3 scripts/run_reliability.py --results $RES
python3 scripts/run_reliability.py --results $RES --label strictly_worse
python3 scripts/emit_latex.py --numbers $RES/paper_numbers.json \
    --classification checkpoints/classification_metrics.json --out $RES/tex
python3 scripts/emit_reliability_latex.py --results $RES --out $RES/tex
python3 scripts/emit_protocol_table.py --tex $RES/tex --out $RES/tex
cp $RES/tex/*.tex ../paper_6/
bash scripts/make_all_figures.sh $RES ../matlab
python3 scripts/check_paper.py --paper ../paper_6 --results $RES --checkpoints checkpoints
( cd ../paper_6 && latexmk -pdf -interaction=nonstopmode main.tex && \
  latexmk -pdf -interaction=nonstopmode supplementary.tex )
