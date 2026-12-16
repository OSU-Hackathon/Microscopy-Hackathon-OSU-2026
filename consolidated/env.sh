# Source this before running anything for challenge 3.11:
#
#   source zone_axis/env.sh            # the app's twin (port 7524), which runs our EDMORE clone's code
#   source zone_axis/env.sh headless   # a second, window-less twin from the clone (port 7525; ~/mlm3/start_twin.sh)
#
# Both use the twin code in ~/mlm3/EDMORE (git clone of EDMORE main). The app runs it because
# ~/mlm3/app_twin_source.sh clone links the app's runtime twin/emtwin folders to the clone (see docs/zone_axis_plan.md).
#
# Sets:
#   PY         conda env "mlm3": AutoScript client, numpy, EDMORE's tem_twin3
#   EDMORE     ~/mlm3/EDMORE, the folder MLM3_Challenges/mlm3/edmore.py expects
#   TWIN_PORT  AutoScript port of the chosen twin (pass --port $TWIN_PORT to `python -m mlm3.zone_axis`)
#   MLM3       the challenge repo; PYTHONPATH includes it so `from mlm3 import zone_axis as za` works

JOSH="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")/.." && pwd)"
export MLM3="$JOSH/MLM3_Challenges"
export PY="$HOME/Documents/miniconda3/envs/mlm3/bin/python"
export EDMORE="$HOME/mlm3/EDMORE"

if [ "${1:-app}" = "headless" ]; then
  export TWIN_PORT=7525
  lsof -nP -iTCP:7525 -sTCP:LISTEN >/dev/null 2>&1 || echo "env.sh: headless twin not running; start it with ~/mlm3/start_twin.sh" >&2
else
  export TWIN_PORT=7524
  lsof -nP -iTCP:7524 -sTCP:LISTEN >/dev/null 2>&1 || echo "env.sh: app twin not running; open Microscopy Hackathon 3" >&2
  [ -x "$HOME/mlm3/app_twin_source.sh" ] && "$HOME/mlm3/app_twin_source.sh" status | grep -q "(clone)" \
    || echo "env.sh: the app's twin is NOT using the clone; run ~/mlm3/app_twin_source.sh clone (app quit first)" >&2
fi

export PYTHONPATH="$MLM3${PYTHONPATH:+:$PYTHONPATH}"
echo "twin port=$TWIN_PORT  PY=$PY  EDMORE=$EDMORE"
