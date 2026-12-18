# FEF — Faithfulness Evaluation Framework

Code and per-instance evaluation results for *Separating Prediction Fidelity From Annotation Alignment in Medical Image Explanation*.

## Structure

- `fef/` — Core toolkit (corpora/masks, models, attributions, baselines, metrics, composite scoring, stats, evaluation runner, training)
- `scripts/` — Data preparation, training, evaluation, revision/reliability analyses, LaTeX table generation, and verification scripts
- `tests/` — Unit tests (`test_metrics.py`, `test_attributions.py`, `test_revision.py`)
- `results/` — Per-instance score CSVs/NPZs, summary JSONs, and generated LaTeX tables (`results/tex/`)
- `checkpoints/` — Classification and capacity-ladder metrics (`classification_metrics.json`, `ladder_metrics.json`)
- `requirements.txt` — Python dependencies

## Setup & Tests

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/
```

## Regenerating Analyses and Tables

The stored score files in `results/` are sufficient to regenerate the reported analyses and LaTeX tables on CPU:

```bash
python3 scripts/run_revision_analyses.py --results results
python3 scripts/run_reliability.py --results results
python3 scripts/run_gate_improvements.py --results results
python3 scripts/run_size_split.py results
python3 scripts/run_size_replication.py results
python3 scripts/emit_latex.py --numbers results/paper_numbers.json --classification checkpoints/classification_metrics.json --out results/tex
python3 scripts/emit_reliability_latex.py --results results --out results/tex
python3 scripts/emit_revision_latex.py --results results --out results/tex
python3 scripts/emit_protocol_table.py --tex results/tex --out results/tex
```

## Data

ChestX-Det and ISIC 2017 are public datasets and are not redistributed here. Use `scripts/prepare_data.py --size 224` when running training or image-level evaluation scripts (`scripts/train_models.py`, `scripts/train_revision_models.py`, `scripts/run_evaluation.py`, `scripts/run_spatial_priors.py`).
