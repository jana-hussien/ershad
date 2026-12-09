#!/bin/bash
# One E2 job. Submitted by run_registered.sh / run_ablations.sh with (environment):
#   EV_INPUT  event input (default fixed_n_200k)     OUTNAME   folder under $RESULTS
#   ONLY_SEED train just this seed (parallel jobs)   E2_ARGS   extra flags (--models, --register, --join)
#   SMOKE=1   24 samples of the 3 old recordings, 1 epoch
# Finished (model, place, seed) runs are saved in $RESULTS/$OUTNAME/runs and skipped if resubmitted.
#SBATCH --job-name=e2_train
#SBATCH --partition=gpu2
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --nodelist=deepnet2
#SBATCH --time=47:00:00
#SBATCH --mem=64G
set -euo pipefail
source "$E1_HOME/config.sh"
cd "$RUN/code"
EV=${EV_INPUT:-fixed_n_200k}
if [ "${SMOKE:-0}" = 1 ]; then
  $PY e2_resolution.py --cache "$RUN/cache" --e1-cache "$RUN/e1" --out "$RESULTS/e2_smoke" \
    --event-input "$EV" --smoke --recordings "${OLD// /,}" ${E2_ARGS:-}
  echo "$(date) E2 SMOKE OK"; exit 0
fi
echo "$(date) E2 $OUTNAME seed ${ONLY_SEED:-all} on $(hostname), event input $EV, ${E2_ARGS:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
$PY e2_resolution.py --cache "$RUN/cache" --e1-cache "$RUN/e1" --out "$RESULTS/$OUTNAME" \
  --event-input "$EV" --split place --every "$EVERY" --seeds 3 ${ONLY_SEED:+--only-seed $ONLY_SEED} ${E2_ARGS:-}
echo "$(date) E2 OK: $RESULTS/$OUTNAME"
