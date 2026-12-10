#!/bin/bash
# Quick start: E2 on the 3 recordings whose exact-timing E1 inputs are already on Kaggle
# (janahussien90/dalilsense-e1-{room-01,hall-02,door-02}), so no bags and no build are needed.
# Needs: bash setup.sh run once (it may stop at the OneDrive step; that is fine for this script),
#        and your Kaggle API key at /data1/$USER/kaggle.json (or ~/.kaggle/kaggle.json).
#   cd ~/ershad/thermal_event/deepnet && bash run_e2_3rec.sh
# Downloads ~2.5 GB into $RUN/e1 (run_all.sh later skips these 3 recordings), then submits the E2 smoke
# test, 3 seeds in parallel and the report, holding out one recording (= one place type) at a time.
# Results: $RESULTS/e2_3rec_<input>/summary.md
set -uo pipefail
export E1_HOME="$(cd "$(dirname "$0")" && pwd)"
source "$E1_HOME/config.sh"
mkdir -p "$RUN"/{code,cache,e1,logs} "$RESULTS"
cp "$E1_HOME"/../*.py "$RUN/code/"
for rec in $OLD; do [ -f "$RUN/cache/$rec/meta.json" ] || cp -r "$E1_HOME/../cache/$rec" "$RUN/cache/"; done
$PY -c "import scipy" 2>/dev/null || $PIP install -q scipy
$PY -c "import kaggle" 2>/dev/null || $PIP install -q kaggle
mkdir -p ~/.kaggle
[ -f ~/.kaggle/kaggle.json ] || cp "/data1/$USER/kaggle.json" ~/.kaggle/ 2>/dev/null \
  || { echo "no Kaggle key: put kaggle.json in ~/.kaggle/"; exit 1; }
chmod 600 ~/.kaggle/kaggle.json
KAGGLE="$(dirname "$PY")/kaggle"
for rec in $OLD; do
  if [ -f "$RUN/e1/$rec/meta.json" ]; then echo "$rec: E1 inputs already here"; continue; fi
  echo "$(date) downloading E1 inputs for $rec from Kaggle ..."
  "$KAGGLE" datasets download -d "janahussien90/dalilsense-e1-${rec//_/-}" -p "$RUN/e1/$rec" --unzip -q \
    || { echo "download of $rec failed"; exit 1; }
  [ -f "$RUN/e1/$rec/meta.json" ] || { echo "$rec: no meta.json after download"; ls "$RUN/e1/$rec"; exit 1; }
  echo "$rec: $(ls "$RUN/e1/$rec" | wc -l) files"
done

export NAME="" MODELS="" SMOKE=0 EV_INPUT=${EV_INPUT:-fixed_n_200k} ONLY_SEED="" REC=""
export OUTNAME="e2_3rec_$EV_INPUT" E2_ARGS="--recordings ${OLD// /,}"
sub() { local name=$1 file=$2; shift 2
  sbatch --parsable --export=ALL --mcs-label="$MCS_LABEL" --job-name="$name" \
    --output="$RUN/logs/$name-%j.out" --error="$RUN/logs/$name-%j.err" "$@" "$E1_HOME/$file"; }
SMOKE=1; S=$(sub e2q_smoke e2.sbatch --time=01:00:00) || exit 1; SMOKE=0
SEEDS=(); for s in 0 1 2; do ONLY_SEED=$s; id=$(sub "e2q_seed$s" e2.sbatch --dependency="afterok:$S") && SEEDS+=("$id"); done
ONLY_SEED=""
R=$(sub e2q_report e2.sbatch --time=03:00:00 --dependency="afterok:$(IFS=:; echo "${SEEDS[*]}")")
echo "$(date) E2 (3 recordings): smoke $S, seeds ${SEEDS[*]}, report $R"
echo "Watch: squeue -u $USER      Results: $RESULTS/$OUTNAME/summary.md"
