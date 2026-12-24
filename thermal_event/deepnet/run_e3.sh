#!/bin/bash
# E3 (fusion method): smoke test, then 3 seeds in parallel, then the report. Same layout as run_e2_round2.sh.
# Before running: set the winners in e3_fusion.py (PLUG IN THE WINNERS), or pass them here, e.g.
#   E3_ARGS="--event-input fixed_n_200k --e2-approach learned_down" bash run_e3.sh
#   cd ~/ershad/thermal_event/deepnet && git pull && bash run_e3.sh        # inside tmux
set -uo pipefail
export E1_HOME="$(cd "$(dirname "$0")" && pwd)"
source "$E1_HOME/config.sh"
mkdir -p "$RUN/logs" "$RESULTS"
cp "$E1_HOME"/../*.py "$RUN/code/"
$PY -c "import scipy" 2>/dev/null || $PIP install -q scipy
$PY -c "import torchvision" 2>/dev/null || $PIP install -q torchvision
# MobileNetV3 weights on the login node, in case the winner uses it (the GPU nodes may have no internet)
$PY -c "from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights as W; mobilenet_v3_small(weights=W.IMAGENET1K_V1)" \
  >/dev/null 2>&1 || echo "note: could not download MobileNetV3 weights (only matters for --event-net mnv3)"
grep -q "^WINNERS_CONFIRMED = True" "$RUN/code/e3_fusion.py" || echo "WARNING: e3_fusion.py still has PLACEHOLDER WINNERS"
export E3_ARGS="${E3_ARGS:-}" SMOKE=0 ONLY_SEED=""
sub() { local name=$1; shift
  sbatch --parsable --export=ALL --mcs-label="$MCS_LABEL" --job-name="$name" \
    --output="$RUN/logs/$name-%j.out" --error="$RUN/logs/$name-%j.err" "$@" "$E1_HOME/e3.sbatch"; }
SMOKE=1
S=$(sub e3_smoke --time=01:00:00) || exit 1
SMOKE=0
SEEDS=()
for s in 0 1 2; do ONLY_SEED=$s; id=$(sub "e3_s$s" --dependency="afterok:$S") && SEEDS+=("$id"); done
ONLY_SEED=""
R=$(sub e3_report --time=03:00:00 --dependency="afterok:$(IFS=:; echo "${SEEDS[*]}")")
echo "E3: smoke $S, seeds ${SEEDS[*]}, report $R  -> $RESULTS/e3/summary.md. Watch: squeue -u $USER"
