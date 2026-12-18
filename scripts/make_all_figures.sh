#!/usr/bin/env bash
# Export every figure's data and render it with matlab_fig_1.
#   bash scripts/make_all_figures.sh [results_dir] [matlab_dir]
# Rendering: run `matlab_fig_1` inside MATLAB in the matlab folder (the
# reference). Without MATLAB, the script falls back to GNU Octave.
set -e
RES=${1:-results}; MAT=${2:-../matlab}
python3 scripts/export_matlab_json.py --results "$RES" --out "$MAT/data"
python3 scripts/export_reliability_json.py --results "$RES" --out "$MAT/data"
python3 scripts/export_revision_json.py --results "$RES" --out "$MAT/data" --palette "$MAT/palette.json"
rm -f "$MAT/data/fig_leaderboard.json" "$MAT/data/fig_margin.json"   # superseded by the paired panels
python3 scripts/harmonize_figures.py "$MAT/data"                 # one look for every panel
if command -v matlab >/dev/null 2>&1; then
  ( cd "$MAT" && matlab -batch "matlab_fig_1" )
elif command -v octave >/dev/null 2>&1; then
  ( cd "$MAT" && xvfb-run -a -s "-screen 0 1920x1200x24 -dpi 72" \
      octave --no-gui --eval "graphics_toolkit('qt'); matlab_fig_1" )
else
  echo "No MATLAB or Octave here: open MATLAB, cd to $MAT and run matlab_fig_1"
fi
