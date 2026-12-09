#!/bin/bash
# Adds full-resolution registered thermal to one recording's cache from its bag, then deletes the bag.
# Submitted by run_ablations.sh (rgbview ablation) with REC=<recording>. Reads only the thermal topic.
#SBATCH --job-name=reg_thermal
#SBATCH --partition=gpu2
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --nodelist=deepnet2
#SBATCH --time=03:00:00
#SBATCH --mem=16G
set -euo pipefail
source "$E1_HOME/config.sh"
BAG="$RUN/bags/$REC.bag"
trap 'rm -f "$BAG"' EXIT
cd "$RUN/code"
$PY add_registered_thermal.py "$BAG" --cache "$RUN/cache/$REC" --rig m2dgr_rgbview
echo "$(date) REGISTERED $REC"
