#!/bin/zsh
# Start Josh's own copy of the TEM twin (EDMORE main, ~/mlm3/EDMORE), independent of the Microscopy Hackathon 3 app.
#
#   ~/mlm3/start_twin.sh            # Titan 300 kV, AutoScript on 127.0.0.1:7525
#   ~/mlm3/start_twin.sh --fast     # no atoms anywhere (TEM_TWIN_FAST=1), for quick development
#
# Separate from the app's twin (7524) in every way:
#   code     ~/mlm3/EDMORE (git clone; edit freely, `git diff` / `git checkout .` to see or undo changes)
#   python   conda env "mlm3"
#   ports    AutoScript 7525, page link 8797, workbench http://127.0.0.1:8790, page http://127.0.0.1:8771
#   data     HOME=~/mlm3/twin_home for this process, so ~/tem_twin_data (exit waves, alignments, logs) is its own
# Stop it with Ctrl-C, or: kill $(lsof -t -iTCP:7525 -sTCP:LISTEN)

set -e
PY="$HOME/Documents/miniconda3/envs/mlm3/bin/python"
TWIN="$HOME/mlm3/EDMORE/vendor/talos-twin"
TWIN_HOME="$HOME/mlm3/twin_home"
mkdir -p "$TWIN_HOME"

if [[ "$1" == "--fast" ]]; then export TEM_TWIN_FAST=1; shift; fi
export TEM_TWIN_LEAN=1                     # never compute atoms in parallel on the live page (memory)
export NUMBA_CACHE_DIR="$HOME/mlm3/.numba_cache"

cd "$TWIN"
exec env HOME="$TWIN_HOME" "$PY" -m tem_twin3 --engine python --no-browser \
  --port 7525 --link-port 8797 --workbench-port 8790 --page-port 8771 \
  --instrument titan_3217 "$@"
