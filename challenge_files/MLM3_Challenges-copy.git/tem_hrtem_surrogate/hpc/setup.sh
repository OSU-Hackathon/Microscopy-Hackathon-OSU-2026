#!/bin/bash
# One-time setup on the cluster: EDMORE (the TEM twin's multiscale engine) and a Python environment.
#   bash setup.sh [install_dir]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${1:-$HERE}"
if [ ! -d "$DEST/EDMORE" ]; then
  git clone --depth 1 https://github.com/ben-mengz/EDMORE "$DEST/EDMORE"
fi
python3 -m venv "$DEST/venv"
"$DEST/venv/bin/pip" install --upgrade pip
"$DEST/venv/bin/pip" install -r "$HERE/requirements.txt"
cat > "$HERE/env.sh" <<EOT
export EDMORE="$DEST/EDMORE"
source "$DEST/venv/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
EOT
source "$HERE/env.sh"
python "$HERE/generate_training.py" --list | head -3
echo "ready: sbatch slurm_array.sh   (or: source env.sh; python generate_training.py --samples Au_on_holey_carbon --seeds 1 --fields 1)"
