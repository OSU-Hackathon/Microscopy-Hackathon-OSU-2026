#!/bin/bash
# MgO_cubes_on_lacey on several seeds with the predicted pivot-point method (pivot_wrapper.py).
# Prepares the shared twin for each run.
# Settings (environment): UPSTREAM = MLM3_Challenges clone (with the scorer), EDMORE = EDMORE clone, PY = python
# with AutoScript, OUT = output folder (outside OneDrive), SEEDS, PIVOT (unset = predicted, orig, paired).
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${UPSTREAM:?set UPSTREAM to the MLM3_Challenges clone}"
: "${EDMORE:?set EDMORE to the EDMORE clone}"
PY="${PY:-python}"
OUT="${OUT:-$HOME/mlm3/runs/pivot_time_save}"
SEEDS="${SEEDS:-2027 27 42 31 11}"
TAG="${PIVOT:-predicted}"
mkdir -p "$OUT"
cd "$UPSTREAM"
for seed in $SEEDS; do
  EDMORE="$EDMORE" PYTHONUNBUFFERED=1 "$PY" -m mlm3.zone_axis "$HERE/pivot_wrapper.py" \
    --samples MgO_cubes_on_lacey --seed "$seed" --out "$OUT/${TAG}_s$seed" > "$OUT/${TAG}_s$seed.log" 2>&1
  echo "seed $seed: $(grep -E '^\{' "$OUT/${TAG}_s$seed.log" | grep -oE '"(score|seconds|misorientation_mrad)": [0-9.]+' | tr '\n' ' ')"
done
