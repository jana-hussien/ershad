#!/bin/bash
# The three E2 ablations, on the best E2 model (after run_registered.sh), each with thermal and the event
# input alone retrained under the same setting, 3 seeds:
#   no_registration  --register none          (does registration matter?)
#   join_12x16       --join 12x16             (join earlier: single-join models only)
#   rgbview          --register m2dgr_rgbview (thermal cut to the label view: does the thermal context help?)
#                    needs full-resolution thermal in that view, so it downloads each bag once more
#                    (add_registered_thermal.py) before training.
#   cd ershad/thermal_event/deepnet && git pull && MODEL=e2_learned_down bash run_ablations.sh
set -uo pipefail
export E1_HOME="$(cd "$(dirname "$0")" && pwd)"
source "$E1_HOME/config.sh"
[ -n "${MODEL:-}" ] || { echo "set MODEL=<best E2 model>, e.g. MODEL=e2_learned_down bash run_ablations.sh"; exit 1; }
cp "$E1_HOME"/../*.py "$RUN/code/"
$PY -c "import scipy" 2>/dev/null || $PIP install -q scipy   # registration.py needs it
export NAME="" MODELS="" SMOKE=0 EV_INPUT=${EV_INPUT:-fixed_n_200k} OUTNAME="" ONLY_SEED="" E2_ARGS="" REC=""
sub() { local name=$1 file=$2; shift 2
  sbatch --parsable --export=ALL --mcs-label="$MCS_LABEL" --job-name="$name" \
    --output="$RUN/logs/$name-%j.out" --error="$RUN/logs/$name-%j.err" "$@" "$E1_HOME/$file"; }
M="--models thermal,$EV_INPUT,$MODEL"
OUTNAME="abl_no_registration_$MODEL" E2_ARGS="$M --register none";   a=$(sub abl_noreg e2.sbatch)
OUTNAME="abl_join_12x16_$MODEL"     E2_ARGS="$M --join 12x16";       b=$(sub abl_join e2.sbatch)
echo "submitted no_registration $a, join_12x16 $b"
has_reg() { $PY -c "import numpy as np,sys; z=np.load('$RUN/cache/$1/samples.npz'); sys.exit(0 if 'thermal_reg' in z.files and str(z['thermal_reg_rig'])=='m2dgr_rgbview@2m' else 1)"; }
JOBS=()
for rec in $OLD $NEW; do
  has_reg "$rec" && continue
  bag="$RUN/bags/$rec.bag"
  while [ "$(ls "$RUN"/bags/*.bag 2>/dev/null | wc -l)" -ge "$MAX_BAGS" ]; do sleep 60; done
  echo "$(date) downloading $rec for the rgbview ablation ..."
  "$RCLONE" copyto "$REMOTE:sequences/$rec.bag" "$bag.part" --multi-thread-streams 8 -v \
    > "$RUN/logs/download_$rec.log" 2>&1 || { echo "download of $rec failed; run again later"; rm -f "$bag.part"; continue; }
  mv "$bag.part" "$bag"; REC=$rec
  id=$(sub "thermal_$rec" register.sbatch) && JOBS+=("$id")
done
DEP=""; [ ${#JOBS[@]} -gt 0 ] && DEP="--dependency=afterok:$(IFS=:; echo "${JOBS[*]}")"
OUTNAME="abl_rgbview_$MODEL" E2_ARGS="$M --register m2dgr_rgbview"; c=$(sub abl_rgbview e2.sbatch $DEP)
echo "submitted rgbview $c. Results: $RESULTS/abl_*_$MODEL/summary.md"
