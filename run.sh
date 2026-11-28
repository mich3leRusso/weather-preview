#!/bin/bash
# Single entry point for the whole pipeline.
#
#   1. edit the OPTIONS block below (at least VENV)
#   2. ./run.sh
#
# Any option can also be set on the command line, e.g.
#   STEPS="posttrain figures" PT_SEEDS="0" ./run.sh
#
# Steps run in this order (only the ones listed in STEPS):
#   hpo        hyperparameter search for the deterministic model        -> ray_results/o48_hpo
#   det        train the deterministic model (my_o48_best.yaml)         -> checkpoint/<run_id>/
#   hpo_ens    hyperparameter search for the ensemble noise settings    -> ray_results/o48_ens_hpo
#   ens        train the CRPS ensemble from the deterministic model     -> checkpoint/<run_id>/, ensemble/eval_ens.json
#   posttrain  GRPO post-training (+ control runs) and evaluation       -> rl/runs/, rl/eval.json
#   inference  forecasts of Storm Barra and Hurricane Ida               -> output/*.nc
#   figures    all figures that the available results allow             -> plots/
#
# Trained checkpoints (and the noise settings of the ensemble) are recorded in runs.env. A later invocation
# reuses them: det and ens are skipped when runs.env already has their checkpoint (RETRAIN=1 trains again),
# so re-running ./run.sh after an interruption continues where it stopped.
set -euo pipefail

# ================================ OPTIONS ================================
VENV=${VENV:-/path/to/venvs/anemoi312}            # python venv with Anemoi (see make_venv.sh)
STEPS=${STEPS:-"det ens posttrain inference figures"}

# deterministic model (architecture and lr: configs/anemoi312/my_o48_best.yaml)
DET_MAX_STEPS=${DET_MAX_STEPS:-6000}
HPO_SAMPLES=${HPO_SAMPLES:-20}                    # trials of the search
HPO_EPOCHS=${HPO_EPOCHS:-5}                       # epochs per trial
HPO_TRAIN_BATCHES=${HPO_TRAIN_BATCHES:-}          # training batches per trial epoch, both searches (empty = 300 det, 200 ens)

# CRPS ensemble
ENS_HPO_SAMPLES=${ENS_HPO_SAMPLES:-12}
ENS_HPO_EPOCHS=${ENS_HPO_EPOCHS:-6}
ENS_MAX_STEPS=${ENS_MAX_STEPS:-6000}
ENS_LR=${ENS_LR:-4.5106e-5}
ENS_NOISE_L=${ENS_NOISE_L:-600}                   # noise correlation length [km]: 300, 600 or 1200
ENS_NOISE_CH=${ENS_NOISE_CH:-16}                  # noise channels
ENS_NOISE_GAIN=${ENS_NOISE_GAIN:-0.5}             # initial weight of the noise
ENS_EVAL_MEMBERS=${ENS_EVAL_MEMBERS:-8}           # members used in the evaluation

# GRPO post-training
PT_SEEDS=${PT_SEEDS:-"0 1"}
PT_UPDATES=${PT_UPDATES:-300}
PT_CONTROL=${PT_CONTROL:-1}                       # 1 = also run the control (same training, no RL reward)

RETRAIN=${RETRAIN:-0}                             # 1 = train det/ens even if runs.env already has a checkpoint

# checkpoints to use when their training step is not run (empty = take them from runs.env)
DET_CKPT=${DET_CKPT:-}                            # e.g. checkpoint/<run_id>/last.ckpt
ENS_CKPT=${ENS_CKPT:-}
# =========================================================================

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
./set_paths.sh   # repository path into the yaml configs (stops if the path contains spaces)
[ -d "$VENV" ] || { echo "VENV not found: $VENV (set it in the OPTIONS block)"; exit 1; }
source "$VENV/bin/activate"
export ANEMOI_BASE_SEED=10000 MLFLOW_ALLOW_FILE_STORE=true HYDRA_FULL_ERROR=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$REPO/ensemble${PYTHONPATH:+:$PYTHONPATH}"   # ens_noise.IdentityNoiseInjector for Hydra

# checkpoints from earlier invocations. A checkpoint set in the options takes precedence; the noise
# settings recorded with the ensemble checkpoint describe that checkpoint, so they replace the options
# unless the ensemble is trained again in this invocation.
USER_NOISE=("$ENS_NOISE_L" "$ENS_NOISE_CH" "$ENS_NOISE_GAIN")
if [ -f runs.env ]; then
  DET_SET=$DET_CKPT ENS_SET=$ENS_CKPT
  source runs.env
  DET_CKPT=${DET_SET:-${DET_CKPT:-}} ENS_CKPT=${ENS_SET:-${ENS_CKPT:-}}
  [ -n "$ENS_SET" ] && { ENS_NOISE_L=${USER_NOISE[0]} ENS_NOISE_CH=${USER_NOISE[1]} ENS_NOISE_GAIN=${USER_NOISE[2]}; }
fi
abspath() { case "$1" in "" | /*) echo "$1" ;; *) echo "$REPO/$1" ;; esac; }
DET_CKPT=$(abspath "$DET_CKPT") ENS_CKPT=$(abspath "$ENS_CKPT")
save_runs() {
  printf 'DET_CKPT=%s\nENS_CKPT=%s\nENS_NOISE_L=%s\nENS_NOISE_CH=%s\nENS_NOISE_GAIN=%s\n' \
    "$DET_CKPT" "$ENS_CKPT" "$ENS_NOISE_L" "$ENS_NOISE_CH" "$ENS_NOISE_GAIN" > runs.env
}
need() { [ -n "${!1}" ] && [ -f "${!1}" ] || { echo "step '$2' needs $1 (run its training step or set $1)"; exit 1; }; }
want() { [[ " $STEPS " == *" $1 "* ]]; }
# a training step runs if it is in STEPS and its checkpoint is missing (or RETRAIN=1)
to_train() { want "$1" && { [ "$RETRAIN" = 1 ] || [ -z "${!2}" ] || [ ! -f "${!2}" ]; }; }
log() { echo; echo "=== $* ($(date +%H:%M))"; }
mkdir -p checkpoint

# train with anemoi-training (its output goes to stderr) and print the new checkpoint/<run_id>/last.ckpt
train() {
  local before after
  before=$(ls checkpoint)
  # errexit is off inside $(...), so a failed training must stop the script explicitly (otherwise the
  # last.ckpt written at the previous checkpoint event would be taken as the finished model)
  (cd configs/anemoi312 && anemoi-training train "$@") >&2 || { echo "training failed" >&2; exit 1; }
  after=$(comm -13 <(echo "$before" | sort) <(ls checkpoint | sort) | head -1)
  [ -n "$after" ] && [ -f "checkpoint/$after/last.ckpt" ] || { echo "no new checkpoint found" >&2; exit 1; }
  echo "$REPO/checkpoint/$after/last.ckpt"
}

if want hpo; then
  log "hpo: deterministic search, $HPO_SAMPLES trials x $HPO_EPOCHS epochs"
  python hpo/tune_o48.py --num-samples "$HPO_SAMPLES" --max-epochs "$HPO_EPOCHS" \
    ${HPO_TRAIN_BATCHES:+--train-batches "$HPO_TRAIN_BATCHES"}
fi

if to_train det DET_CKPT; then
  log "det: training the deterministic model ($DET_MAX_STEPS steps)"
  DET_CKPT=$(train --config-name=my_o48_best "training.max_steps=$DET_MAX_STEPS")
  ENS_CKPT=""   # an ensemble warm-started from the previous deterministic model no longer matches
  save_runs
  echo "deterministic checkpoint: $DET_CKPT"
elif want det; then
  log "det: using the recorded checkpoint $DET_CKPT (RETRAIN=1 to train again)"
fi

# noise settings of the ensemble: the options if it is trained now, else those recorded with ENS_CKPT
if to_train ens ENS_CKPT; then ENS_NOISE_L=${USER_NOISE[0]} ENS_NOISE_CH=${USER_NOISE[1]} ENS_NOISE_GAIN=${USER_NOISE[2]}
elif [ -n "$ENS_CKPT" ] && [ "${USER_NOISE[*]}" != "$ENS_NOISE_L $ENS_NOISE_CH $ENS_NOISE_GAIN" ]; then
  echo "note: using the noise settings recorded with $ENS_CKPT (L=$ENS_NOISE_L, channels=$ENS_NOISE_CH, gain=$ENS_NOISE_GAIN)"
fi
NOISE_OV=("model.noise_injector.noise_matrix=$REPO/graphs/noise_L${ENS_NOISE_L}.npz"
          "model.noise_injector.noise_channels_dim=$ENS_NOISE_CH" "model.noise_injector.init_noise_gain=$ENS_NOISE_GAIN")
export ENS_NOISE_L ENS_NOISE_CH ENS_NOISE_GAIN   # read by ensemble/ens_config.py
export HPO_EPOCHS                                 # read by plots/make_slide_figures.py

if want hpo_ens || to_train ens ENS_CKPT; then
  need DET_CKPT ens
  for L in 300 600 1200; do [ -f "graphs/noise_L$L.npz" ] || python ensemble/make_noise_matrix.py "$L"; done
  python ensemble/make_ens_init.py "$DET_CKPT" checkpoint/ens_init/last.ckpt
fi

if want hpo_ens; then
  log "hpo_ens: ensemble search, $ENS_HPO_SAMPLES trials x $ENS_HPO_EPOCHS epochs"
  python hpo/tune_o48_ens.py --num-samples "$ENS_HPO_SAMPLES" --max-epochs "$ENS_HPO_EPOCHS" \
    ${HPO_TRAIN_BATCHES:+--train-batches "$HPO_TRAIN_BATCHES"}
fi

export DET_CKPT ENS_CKPT   # read by rl/common.py and ensemble/ens_config.py

if want ens && ! to_train ens ENS_CKPT; then
  log "ens: using the recorded checkpoint $ENS_CKPT (RETRAIN=1 to train again)"
elif want ens; then
  log "ens: training the CRPS ensemble ($ENS_MAX_STEPS steps)"
  ENS_CKPT=$(train --config-name=my_o48_ens "${NOISE_OV[@]}" \
    "training.optimization.lr=$ENS_LR" training.optimization.lr_scheduler.warmup_t=100 \
    "training.max_steps=$ENS_MAX_STEPS" training.max_epochs=10 training.ensemble_size_per_device=2 \
    model.processor.num_chunks=8 model.encoder.num_chunks=4 model.decoder.num_chunks=4 \
    "training.submodules_to_freeze=[encoder]" dataloader.limit_batches.validation=200 \
    diagnostics.checkpoint.every_n_train_steps.save_frequency=1000 \
    diagnostics.checkpoint.every_n_train_steps.num_models_saved=-1)
  export ENS_CKPT
  save_runs
  log "ens: evaluation ($ENS_EVAL_MEMBERS members)"
  python ensemble/eval_ens.py --members "$ENS_EVAL_MEMBERS" \
    --model "ens_crps=$ENS_CKPT:$(IFS=,; echo "${NOISE_OV[*]}")"
fi

if want posttrain; then
  need DET_CKPT posttrain
  runs=()
  for seed in $PT_SEEDS; do
    for kind in grpo $([ "$PT_CONTROL" = 1 ] && echo control); do
      name=pt_${kind}_s${seed}
      runs+=("rl/runs/$name.pt")
      # a finished or interrupted run must come from the same deterministic checkpoint
      base=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('det_ckpt', ''))" \
               "rl/runs/$name/args.json" 2>/dev/null || true)
      if [ -n "$base" ] && [ "$base" != "$DET_CKPT" ]; then
        echo "rl/runs/$name was trained from $base, not from $DET_CKPT: delete rl/runs/$name* or set DET_CKPT"; exit 1
      fi
      if [ -f "rl/runs/$name.pt" ]; then echo "skip $name (done)"; continue; fi
      log "posttrain: $name"
      python rl/posttrain.py --name "$name" --alpha "$([ $kind = grpo ] && echo 1 || echo 0)" \
        --seed "$seed" --updates "$PT_UPDATES" --resume
    done
  done
  log "posttrain: evaluation"
  python rl/posttrain.py --eval "${runs[@]}"
fi

if want inference; then
  need DET_CKPT inference
  INF_CKPT="$(dirname "$DET_CKPT")/inference-last.ckpt"
  mkdir -p output
  for spec in "2021120600 48 barra" "2021082700 72 ida"; do
    set -- $spec
    log "inference: $3 from $1, $2 h"
    (cd configs/anemoi312 && anemoi-inference run o48_inference.yaml "checkpoint=$INF_CKPT" \
      "date=${1:0:4}-${1:4:2}-${1:6:2}T${1:8:2}:00:00" "lead_time=$2" "output.netcdf.path=$REPO/output/${3}_${1}_best.nc")
  done
fi

if want figures; then
  log "figures"
  [ -f rl/eval.json ] && [ -f ensemble/eval_ens.json ] && python plots/make_posttrain_figure.py
  [ -f rl/eval.json ] && ls rl/runs/*/log.json >/dev/null 2>&1 && python plots/make_posttrain_training.py
  if [ -n "$DET_CKPT" ] && [ -n "$ENS_CKPT" ] && [ -f "$ENS_CKPT" ]; then python plots/dump_ens_storms.py; fi
  [ -f ensemble/eval_ens.json ] && [ -f plots/slides/ens_storms.npz ] && python plots/make_ens_figures.py
  python plots/make_slide_figures.py
fi
log "done"
