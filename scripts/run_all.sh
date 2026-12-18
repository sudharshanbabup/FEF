#!/usr/bin/env bash
# Full reproduction: prepare -> train -> evaluate -> ablate -> tables -> figures.
set -e
PREP=${PREP:-../prepared}; CK=${CK:-../checkpoints}; RES=${RES:-../results}
FIG=${FIG:-../figures}; N=${N:-120}; NAB=${NAB:-40}; NSAN=${NSAN:-30}; SIZE=${SIZE:-176}
SNAP=${SNAP:-../snapshots}; NQ=${NQ:-60}; LAD=${LAD:-../ladder}

for ds in cxr isic; do for bb in resnet18 efficientnet_b0; do
  python scripts/run_evaluation.py --prepared $PREP --ckpt $CK --ds $ds \
      --backbone $bb --size $SIZE --n-instances $N --out $RES
done; done

# Perturbation-granularity ablation: the same protocol with single-pixel units.
python scripts/run_evaluation.py --prepared $PREP --ckpt $CK --ds cxr \
    --backbone resnet18 --size $SIZE --n-instances $NAB --patch 1 \
    --suffix _pixel --out $RES/granularity

for ds in cxr isic; do for bb in resnet18 efficientnet_b0; do
  python scripts/run_sanity_check.py --prepared $PREP --ckpt $CK --ds $ds \
      --backbone $bb --size $SIZE --n-instances $NSAN --out $RES
  python scripts/run_ablations.py --prepared $PREP --ckpt $CK --ds $ds \
      --backbone $bb --size $SIZE --n-instances $NAB --out $RES
done; done

for ds in cxr isic; do for bb in resnet18 efficientnet_b0; do
  python scripts/run_quality_sweep.py --prepared $PREP --snapshots $SNAP --ckpt $CK \
      --ds $ds --backbone $bb --size $SIZE --n-instances $NQ --out $RES
done; done

# Independent classifiers spanning a quality range (not snapshots of one run).
for ds in cxr isic; do
  python scripts/run_quality_sweep.py --prepared $PREP --ladder $LAD --mode independent \
      --ds $ds --backbone resnet18 --size $SIZE --n-instances $NQ --out $RES
done

# Second removal operator: replace a perturbed region with a blurred copy.
python scripts/run_evaluation.py --prepared $PREP --ckpt $CK --ds cxr \
    --backbone resnet18 --size $SIZE --n-instances $NAB --removal blur \
    --suffix _blur --out $RES/removal

python scripts/build_tables.py --results $RES --out $RES/paper_numbers.json
python scripts/emit_latex.py --numbers $RES/paper_numbers.json \
    --classification $CK/classification_metrics.json --out $RES/tex
python scripts/make_figures.py --results $RES --out $FIG
python scripts/make_qualitative.py --prepared $PREP --ckpt $CK --out $FIG

# ---- version_6 additions: per-case reliability audit, CMPB tables, figures ----
python scripts/run_reliability.py --results $RES
python scripts/run_reliability.py --results $RES --label strictly_worse
python scripts/emit_reliability_latex.py --results $RES --out $RES/tex
python scripts/emit_protocol_table.py --tex $RES/tex --out $RES/tex
bash scripts/make_all_figures.sh $RES ../matlab
