#!/bin/zsh
# batch.sh "<samples>" "<seeds>" [tag]: dev runs (changes the twin: za.prepare for every run), one summary line each.
# TWIN=headless uses the second twin (port 7525). Logs in ~/mlm3/runs/dev/batch/<tag>/<sample>_s<seed>.log
cd "$(dirname "$0")/../../.." && source zone_axis/env.sh ${TWIN:-app} >/dev/null
tag=${3:-b}; out=~/mlm3/runs/dev/batch/$tag; mkdir -p $out
for smp in ${=1}; do for seed in ${=2}; do
  L=$out/${smp}_s$seed.log
  $PY zone_axis/dev_run.py --sample $smp --seed $seed --fast --out ~/mlm3/runs/dev > $L 2>&1
  echo "$smp s$seed: $(grep -E '^SCORE' $L | grep -oE '"found": [a-z]+|"centre_offset_fraction": [0-9.]+|"misorientation_mrad": [0-9.a-z]+|"focus": [0-9.]+|"camera": [0-9.]+|"seconds": [0-9.]+|"score": [0-9.]+' | sed -E 's/"//g; s/centre_offset_fraction/off/; s/misorientation_mrad/mis/; s/([0-9]\.[0-9]{3})[0-9]+/\1/' | tr '\n' ' ') | $(grep -c 'particle given up' $L) given up, $(grep -cE 'Traceback|stage failed' $L) errors"
done; done
