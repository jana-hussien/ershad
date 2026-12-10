#!/bin/bash
# E2 round 2 (after the first E2 run): three runs, each 3 seeds in parallel, then a report.
#   1. fixed_n_200k, E1 CNN   -> same folder as round 1: only the new thermal_matched row trains
#   2. count_40_norm, E1 CNN  -> Rawan's best E1 CNN input (density-normalised counts)
#   3. mnv3s_count_40_norm, MobileNetV3-Small event network (Rawan's E1 run B), --event-net mnv3
#   cd ~/ershad/thermal_event/deepnet && git pull && bash run_e2_round2.sh
set -uo pipefail
export E1_HOME="$(cd "$(dirname "$0")" && pwd)"
source "$E1_HOME/config.sh"
mkdir -p "$RUN/logs" "$RESULTS"
cp "$E1_HOME"/../*.py "$RUN/code/"
$PY -c "import scipy" 2>/dev/null || $PIP install -q scipy
$PY -c "import torchvision" 2>/dev/null || $PIP install -q torchvision
# MobileNetV3's ImageNet weights, downloaded here on the login node (the GPU nodes may have no internet)
$PY -c "from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights as W; mobilenet_v3_small(weights=W.IMAGENET1K_V1)" \
  && echo "MobileNetV3 weights: OK" || { echo "could not download MobileNetV3 weights"; exit 1; }
export NAME="" MODELS="" SMOKE=0 ONLY_SEED="" REC="" EV_INPUT="" OUTNAME="" E2_ARGS=""
sub() { local name=$1 file=$2; shift 2
  sbatch --parsable --export=ALL --mcs-label="$MCS_LABEL" --job-name="$name" \
    --output="$RUN/logs/$name-%j.out" --error="$RUN/logs/$name-%j.err" "$@" "$E1_HOME/$file"; }
EV_INPUT=mnv3s_count_40_norm E2_ARGS="--event-net mnv3" SMOKE=1
S=$(sub e2r2_smoke e2.sbatch --time=01:00:00) || exit 1
SMOKE=0
for run in "fixed_n_200k|e2_fixed_n_200k|" "count_40_norm|e2_count_40_norm|" "mnv3s_count_40_norm|e2_mnv3s_count_40_norm|--event-net mnv3"; do
  IFS='|' read -r EV_INPUT OUTNAME E2_ARGS <<< "$run"
  SEEDS=()
  for s in 0 1 2; do ONLY_SEED=$s; id=$(sub "${OUTNAME}_s$s" e2.sbatch --dependency="afterok:$S") && SEEDS+=("$id"); done
  ONLY_SEED=""
  R=$(sub "${OUTNAME}_report" e2.sbatch --time=03:00:00 --dependency="afterok:$(IFS=:; echo "${SEEDS[*]}")")
  echo "$OUTNAME: seeds ${SEEDS[*]}, report $R  -> $RESULTS/$OUTNAME/summary.md"
done
echo "smoke test (MobileNetV3) $S. Watch: squeue -u $USER"
