#!/bin/bash
# One E3 job (copy of e2.sbatch for e3_fusion.py). Submitted by run_e3.sh with (environment):
#   ONLY_SEED train just this seed (parallel jobs)    E3_ARGS  extra flags (--event-input, --e2-approach, ...)
#   SMOKE=1   24 samples of the 3 old recordings, 1 epoch
# Winners come from the PLUG IN THE WINNERS block in e3_fusion.py unless E3_ARGS overrides them.
#SBATCH --job-name=e3_train
#SBATCH --partition=gpu2
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --nodelist=deepnet2
#SBATCH --time=47:00:00
#SBATCH --mem=64G
set -euo pipefail
source "$E1_HOME/config.sh"
cd "$RUN/code"
if [ "${SMOKE:-0}" = 1 ]; then
  $PY e3_fusion.py --cache "$RUN/cache" --e1-cache "$RUN/e1" --out "$RESULTS/e3_smoke" \
    --smoke --recordings "${OLD// /,}" ${E3_ARGS:-}
  echo "$(date) E3 SMOKE OK"; exit 0
fi
echo "$(date) E3 seed ${ONLY_SEED:-all} on $(hostname), ${E3_ARGS:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
$PY e3_fusion.py --cache "$RUN/cache" --e1-cache "$RUN/e1" --out "$RESULTS/e3" \
  --split place --every "$EVERY" --seeds 3 ${ONLY_SEED:+--only-seed $ONLY_SEED} ${E3_ARGS:-}
echo "$(date) E3 OK: $RESULTS/e3"
