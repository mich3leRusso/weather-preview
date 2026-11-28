# Anemoi o48: deterministic model, CRPS ensemble and GRPO post-training

Experiments with [Anemoi](https://anemoi.readthedocs.io/) on ERA5 at o48 resolution (about 2°, 6-hourly, 2020–2021),
run on a single 8 GB laptop GPU. Three stages, each building on the previous one:

1. **Deterministic model**: a graph neural network (encoder, processor, decoder), architecture and learning
   rate chosen with a hyperparameter search.
2. **CRPS ensemble**: the same network made stochastic (noise injected into the latent state) and fine-tuned
   with a CRPS loss, so that it produces an ensemble of forecasts.
3. **GRPO post-training**: reinforcement learning (Group Relative Policy Optimization) on the last processor
   layers of the deterministic model, to penalise forecast trajectories that drift from the truth and
   storms that are too shallow.

Each model is evaluated on 40 validation starts (Jan–Jun 2021, up to +48 h) and on two storms from the held-out
half of 2021: **Storm Barra** (2021-12-06) and **Hurricane Ida** (2021-08-27).

## Data split

| Split | Period | Used for |
|---|---|---|
| training | 2020-01-01 → 2020-12-31 | all weight updates (deterministic, ensemble, GRPO) |
| validation | 2021-01-01 → 2021-06-30 | model selection (hyperparameter searches) and the 40-start scores |
| test | 2021-07-01 → 2021-12-31 | the two storm cases (Ida, Barra) |

## Results in short

- **The CRPS ensemble is the clearest improvement.** Its CRPS is about 30% lower than the deterministic model's
  at every lead time, and it is well calibrated (spread/skill close to 1).
- **GRPO post-training gives a small, consistent gain in average error** (MSE about 1% lower at +48 h) without
  damaging the model. However, a control run with the same training but no RL reward does as well or better,
  so the gain comes from training on the model's own forecasts, not from the reward.
- **No model reaches the observed storm depth.** All of them underestimate the deepening of Barra and Ida, and the
  ensemble mean is the shallowest because averaging members fills in the low. The coarse resolution, the MSE loss
  (which favours smooth forecasts) and only one year of training data all contribute.
- **Why GRPO struggles here:** the forecasts in a group differ only by small noise, so the reward can barely
  rank them and the gradient is mostly noise. The model already learns from an exact point-by-point error
  (MSE), which the reward only summarises into one number per forecast.

Main figures (produced by the `figures` step, not tracked in git): `plots/rl/posttrain_vs_ensemble.png` (GRPO vs
ensemble, validation and storms), `plots/slides/ens_scores.png` (ensemble vs deterministic) and
`plots/rl/rl_det_grpo.png` (GRPO training and its control).

## Repository layout

```
run.sh                               runs the whole pipeline; all options in one block at the top
make_venv.sh, patch_python_venv.sh   install everything: Python venv, Anemoi (pinned commits), Ray Tune, Optuna
requirements-lock.txt                exact package versions of the environment used for the results
set_paths.sh                         put the repository path into the yaml configs (called by run.sh)

configs/anemoi312/
  o48_template.yaml                  base o48 setup: data, graph, paths
  my_o48.yaml                        data split and training settings
  my_o48_best.yaml                   best architecture from the search (384 channels, 8 layers, lr 2e-4)
  my_o48_ens.yaml                    CRPS ensemble (noise injector, ensemble training, warm start); run.sh
                                     overrides some of its values with the settings of the results
  o48_inference.yaml                 inference
  data/ dataloader/ model/ ...       Anemoi config groups used by the files above

hpo/
  tune_o48.py                        search for the deterministic model (Ray Tune + Optuna + ASHA)
  tune_o48_ens.py                    search for the ensemble noise settings (correlation length, channels, lr)
  ray_report_callback.py             reports Anemoi validation loss to Ray

ensemble/
  make_noise_matrix.py               spatially correlated noise: coarse grid -> hidden mesh (graphs/noise_L*.npz)
  ens_noise.py                       noise injector that starts as an exact copy of the deterministic model
  make_ens_init.py                   warm-start checkpoint (adds the extra input channel of the ensemble)
  eval_ens.py                        evaluation of ensembles vs the deterministic model -> eval_ens.json
  ens_config.py                      checkpoint and noise settings of the ensemble (set by run.sh)

rl/
  common.py                          shared code: model building, data batches, latent noise policy, evaluation
  posttrain.py                       GRPO post-training (and the control run with --alpha 0), evaluation

plots/                               figure scripts (see "Figures" below); figures in plots/, plots/slides/, plots/rl/
```

## How GRPO post-training works

For each update ([rl/posttrain.py](rl/posttrain.py)):

1. Pick a 2020 start date (half of the time a stormy one) and run the model for 0–3 steps.
2. From that state, create a group of 8 slightly different forecasts by adding spatially correlated noise to
   the latent state, then continue each one for 24 h.
3. Score each forecast on its error and on the error of the storm depth (minimum pressure in the
   North Atlantic). Each forecast's *advantage* is its score relative to the group.
4. Update only the last 2 processor layers so that better-than-average forecasts become more likely. A
   constraint keeps the normal 1-step loss within 0.5% of the starting model's, so the model is not damaged.

The **control** (`--alpha 0`) is identical (same dates, layers, learning rate and number of updates) but has no
RL term. Comparing the two isolates the effect of the reward.

## Reproducing

1. **Environment:** create two directories (one for the venv, one for the Anemoi git clones), set them as
   `VENV_DIR` and `GIT_DIR` at the top of [make_venv.sh](make_venv.sh) and run it (Python 3.12). It installs PyTorch, Anemoi at fixed commits, Ray Tune and Optuna. The exact
   versions used for the results are in [requirements-lock.txt](requirements-lock.txt). The o48 configs are already
   in `configs/anemoi312/`.
2. **Data:** place `era5-o48-2020-2021-6h-v1.zarr` in the repository root. It is a ready-made anemoi-datasets zarr
   (ERA5, o48 grid, 6-hourly, 2020–2021) that was provided with the original task. It is not redistributed here;
   ask the repository owner for a copy.
3. **Run:** set `VENV` (and any other option) in the OPTIONS block of [run.sh](run.sh), then
   ```bash
   ./run.sh
   ```
   Options can also be given on the command line, for example
   `STEPS="posttrain figures" PT_SEEDS="0" PT_UPDATES=100 ./run.sh`.

`run.sh` runs the steps listed in `STEPS`, in this order:

| Step | What it does | Main options | Time on an 8 GB GPU |
|---|---|---|---|
| `hpo` | search for the deterministic model (Ray Tune + Optuna + ASHA) | `HPO_SAMPLES`, `HPO_EPOCHS`, `HPO_TRAIN_BATCHES` | several hours |
| `det` | train the deterministic model (`my_o48_best.yaml`) | `DET_MAX_STEPS` | about 2 h |
| `hpo_ens` | search for the ensemble noise settings | `ENS_HPO_SAMPLES`, `ENS_HPO_EPOCHS`, `HPO_TRAIN_BATCHES` | several hours |
| `ens` | train the CRPS ensemble from the deterministic model, then evaluate it | `ENS_MAX_STEPS`, `ENS_LR`, `ENS_NOISE_L`, `ENS_NOISE_CH`, `ENS_NOISE_GAIN`, `ENS_EVAL_MEMBERS` | about 2 h |
| `posttrain` | GRPO post-training and its control, then evaluation | `PT_SEEDS`, `PT_UPDATES`, `PT_CONTROL` | about 30 min per run |
| `inference` | forecasts of Barra (48 h) and Ida (72 h) | | minutes |
| `figures` | every figure the available results allow | | minutes |

The default is `STEPS="det ens posttrain inference figures"`; the two searches are optional, because their best
settings are already in `my_o48_best.yaml` and in the ensemble options. Notes:

- The repository path is filled into the yaml configs automatically (`set_paths.sh`). It must not contain spaces.
- **Re-running continues where it stopped.** Each training step records its checkpoint in `runs.env` (the ensemble
  also records its noise settings). A later `./run.sh` reuses them: `det` and `ens` are skipped when their checkpoint
  exists, interrupted post-training runs resume with their saved settings, and finished ones are skipped. To train
  again set `RETRAIN=1`; to use another checkpoint set `DET_CKPT` or `ENS_CKPT`. Retraining the deterministic model
  also invalidates the ensemble, and post-training runs from an older deterministic checkpoint stop the script
  (delete `rl/runs/<run>*` to redo them).
- A training that fails stops the script; its partial checkpoint is not recorded.
- The `figures` step draws what the available results allow and says what it skips. Results are kept between
  invocations, so, for example, `STEPS="posttrain figures"` compares new GRPO runs with the last ensemble evaluated.

## Figures

| Script | Output | Needs |
|---|---|---|
| `plots/make_posttrain_figure.py` | `plots/rl/posttrain_vs_ensemble.png` | `rl/eval.json`, `ensemble/eval_ens.json` |
| `plots/make_posttrain_training.py` | `plots/rl/rl_det_grpo.png` | `rl/runs/*/log.json`, `rl/eval.json` |
| `plots/make_ens_figures.py` | `plots/slides/ens_*.png` | `ensemble/eval_ens.json`, `plots/slides/ens_storms.npz`; `ens_training.png` also needs `ray_results/` and MLflow logs |
| `plots/dump_ens_storms.py` | `plots/slides/ens_storms.npz` | both checkpoints, data, GPU |
| `plots/make_slide_figures.py` | `plots/slides/{training,hpo,barra_maps,ida_maps,persistence}.png` | MLflow logs, `ray_results/o48_hpo`, the two forecast NetCDFs, data |

When the scripts are run outside `run.sh` without `DET_CKPT`/`ENS_CKPT`, they fall back to the run ids of the original
experiment (`c817f7ef…` deterministic, `9e87b029…` ensemble). The training-curve figures find the MLflow metrics of
the same runs in `logs/mlflow/`.

## Not included

Only what is needed to install and run the pipeline is tracked. Not in git (see `.gitignore`): the ERA5 data
(about 2.5 GB), checkpoints, MLflow logs, Ray Tune results, forecast NetCDF files, and everything `run.sh` produces:
`ensemble/eval_ens.json`, `rl/eval.json`, `rl/runs/`, the noise matrices `graphs/noise_L*.npz`, the graph
`graphs/first_graph_o48.pt` (built by the first training) and all figures.
