# Source this before running anything for challenge 3.11:
#
#   source zone_axis/env.sh          # own twin (default): EDMORE main in ~/mlm3, port 7525
#   source zone_axis/env.sh app      # the Microscopy Hackathon 3 app's twin, port 7524 (older build)
#
# Sets:
#   PY         a Python with the AutoScript client, numpy and EDMORE's tem_twin3
#   EDMORE     the EDMORE folder MLM3_Challenges/mlm3/edmore.py expects (vendor/emtwin, vendor/talos-twin, ...)
#   TWIN_PORT  the AutoScript port of the chosen twin (pass --port $TWIN_PORT to `python -m mlm3.zone_axis`)
#   MLM3       the challenge repo; PYTHONPATH includes it so `from mlm3 import zone_axis as za` works
#
# Own twin: start it first with ~/mlm3/start_twin.sh (see docs/zone_axis_plan.md, section 2).

JOSH="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")/.." && pwd)"
export MLM3="$JOSH/MLM3_Challenges"
TARGET="${1:-own}"

if [ "$TARGET" = "app" ]; then
  RT_BASE="$HOME/Library/Application Support/Microscopy Hackathon 3/runtime"
  RT="$(ls -dt "$RT_BASE"/*/ 2>/dev/null | while read -r d; do [ -d "$d/twin/tem_twin3" ] && echo "${d%/}" && break; done)"
  if [ -z "$RT" ]; then
    echo "env.sh: no Microscopy Hackathon 3 app runtime found under $RT_BASE" >&2
    return 1 2>/dev/null || exit 1
  fi
  export PY="$RT/venv/bin/python"
  # shim (outside OneDrive): the app's bundled twin code in the layout mlm3/edmore.py expects
  export EDMORE="$HOME/.mlm3/EDMORE"
  mkdir -p "$EDMORE/vendor"
  ln -sfn "$RT/emtwin" "$EDMORE/vendor/emtwin"
  ln -sfn "$RT/twin"   "$EDMORE/vendor/talos-twin"
  ln -sfn "$RT/sem"    "$EDMORE/vendor/sem-twin"
  export TWIN_PORT=7524
else
  export PY="$HOME/Documents/miniconda3/envs/mlm3/bin/python"   # conda env "mlm3"
  export EDMORE="$HOME/mlm3/EDMORE"                              # git clone of EDMORE main
  export TWIN_PORT=7525
  if ! lsof -nP -iTCP:7525 -sTCP:LISTEN >/dev/null 2>&1; then
    echo "env.sh: own twin is not running; start it with ~/mlm3/start_twin.sh" >&2
  fi
fi

export PYTHONPATH="$MLM3${PYTHONPATH:+:$PYTHONPATH}"
echo "twin=$TARGET  port=$TWIN_PORT"
echo "PY=$PY"
echo "EDMORE=$EDMORE"
