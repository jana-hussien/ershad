#!/bin/bash
# Reruns E1 and runs E2 with registration (registration.py) on the recordings the E1 run already built.
# No downloads: thermal stays as stored, events stay native. On the gpujobs login node:
#   cd ershad/thermal_event/deepnet && git pull && bash run_registered.sh
# Submits: E1 smoke -> E1 training groups -> E1 merge, and E2 smoke -> 3 E2 seeds in parallel -> E2 report.
# Results in $RESULTS (results_registered), never mixed with the old runs. Safe to run again.
# E2_ONLY=1 bash run_registered.sh: skip E1 (e.g. when run_all.sh is already training it).
set -uo pipefail
export E1_HOME="$(cd "$(dirname "$0")" && pwd)"
source "$E1_HOME/config.sh"
mkdir -p "$RUN/logs" "$RESULTS"
cp "$E1_HOME"/../*.py "$RUN/code/"
$PY -c "import scipy" 2>/dev/null || $PIP install -q scipy   # registration.py needs it
missing=""; for rec in $OLD $NEW; do [ -f "$RUN/e1/$rec/meta.json" ] || missing="$missing $rec"; done
[ -z "$missing" ] || { echo "E1 inputs not built for:$missing. Run run_all.sh first."; exit 1; }
export NAME="" MODELS="" SMOKE=0 EV_INPUT=${EV_INPUT:-fixed_n_200k} OUTNAME="" ONLY_SEED="" E2_ARGS=""
sub() {  # sub LOGNAME SBATCH_FILE [sbatch options...] -> job id
  local name=$1 file=$2; shift 2
  sbatch --parsable --export=ALL --mcs-label="$MCS_LABEL" --job-name="$name" \
    --output="$RUN/logs/$name-%j.out" --error="$RUN/logs/$name-%j.err" "$@" "$E1_HOME/$file"
}
if [ "${E2_ONLY:-0}" = 1 ]; then
  SMOKE_ID=""; TRAINS=(); MERGE="(skipped)"
else
  NAME=smoke MODELS=all SMOKE=1
  SMOKE_ID=$(sub e1_smoke train.sbatch --time=02:00:00) || exit 1
  SMOKE=0; TRAINS=()
  for g in "${TRAIN_GROUPS[@]}"; do
    NAME=${g%%:*} MODELS=${g#*:}
    id=$(sub "e1_$NAME" train.sbatch --dependency="afterok:$SMOKE_ID") && TRAINS+=("$id")
  done
  MERGE=$(sub e1_merge merge.sbatch --dependency="afterany:$(IFS=:; echo "${TRAINS[*]}")")
fi
SMOKE=1; S2=$(sub e2_smoke e2.sbatch --time=01:00:00 ${SMOKE_ID:+--dependency=afterok:$SMOKE_ID}); SMOKE=0
OUTNAME="e2_$EV_INPUT"; SEEDS=()
for s in 0 1 2; do ONLY_SEED=$s; id=$(sub "e2_seed$s" e2.sbatch --dependency="afterok:$S2") && SEEDS+=("$id"); done
ONLY_SEED=""
REPORT=$(sub e2_report e2.sbatch --time=06:00:00 --dependency="afterok:$(IFS=:; echo "${SEEDS[*]}")")
echo "$(date) E1: smoke $SMOKE_ID, training ${TRAINS[*]}, merge $MERGE"
echo "        E2: smoke $S2, seeds ${SEEDS[*]}, report $REPORT"
echo "E1: $RESULTS/e1_all/summary.md   E2: $RESULTS/$OUTNAME/summary.md"
echo "Then: MODEL=<best E2 model> bash run_ablations.sh. If E1 picks another winner: EV_INPUT=<it> bash run_registered.sh"
