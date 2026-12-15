#!/bin/bash
# Pack this folder with the challenge code it needs into hrtem_desc_hpc.tar.gz, to copy to a cluster.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
TMP="$(mktemp -d)"; P="$TMP/hrtem_desc_hpc"
mkdir -p "$P/mlm3_src/mlm3"
cp "$HERE"/{README.md,generate_training.py,read_patch.py,requirements.txt,setup.sh,slurm_array.sh} "$P/"
cp "$ROOT"/mlm3/{__init__.py,edmore.py,hrtem_desc.py,hrtem_nxs.py} "$P/mlm3_src/mlm3/"
tar czf "$HERE/hrtem_desc_hpc.tar.gz" -C "$TMP" hrtem_desc_hpc
rm -rf "$TMP"; echo "$HERE/hrtem_desc_hpc.tar.gz"
