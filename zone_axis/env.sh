# Source this before running anything for challenge 3.11:   source zone_axis/env.sh
#
# Sets up three things:
#   PY       the Python of the Microscopy Hackathon 3 app (has the AutoScript client, numpy, tem_twin3, AutoAligner)
#   EDMORE   a small shim folder (~/.mlm3/EDMORE, outside OneDrive) that links the app's bundled twin code into the
#            layout MLM3_Challenges/mlm3/edmore.py expects (vendor/emtwin, vendor/talos-twin, vendor/sem-twin)
#   MLM3     the challenge repo, so `import mlm3.zone_axis` works
# The app's runtime folder has a hash in its name and can change after an app update; this picks the newest one.

JOSH="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")/.." && pwd)"
export MLM3="$JOSH/MLM3_Challenges"

RT_BASE="$HOME/Library/Application Support/Microscopy Hackathon 3/runtime"
RT="$(ls -dt "$RT_BASE"/*/ 2>/dev/null | while read -r d; do [ -d "$d/twin/tem_twin3" ] && echo "${d%/}" && break; done)"
if [ -z "$RT" ]; then
  echo "env.sh: no Microscopy Hackathon 3 app runtime found under $RT_BASE" >&2
  return 1 2>/dev/null || exit 1
fi
export PY="$RT/venv/bin/python"

export EDMORE="$HOME/.mlm3/EDMORE"
mkdir -p "$EDMORE/vendor"
ln -sfn "$RT/emtwin" "$EDMORE/vendor/emtwin"
ln -sfn "$RT/twin"   "$EDMORE/vendor/talos-twin"
ln -sfn "$RT/sem"    "$EDMORE/vendor/sem-twin"

export PYTHONPATH="$MLM3${PYTHONPATH:+:$PYTHONPATH}"
echo "PY=$PY"
echo "EDMORE=$EDMORE -> $RT"
