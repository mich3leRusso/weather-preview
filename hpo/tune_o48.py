"""Hyperparameter search for the o48 Anemoi model with Ray Tune + Optuna.

Each trial builds the normal Anemoi config from configs/anemoi312/o48_template.yaml,
applies the trial's hyperparameters as Hydra overrides, and trains with AnemoiTrainer.
Optuna (TPE) proposes the hyperparameters; ASHA stops trials that look worse than
others at the same point in training.

Run:
    source /path/to/venvs/anemoi312/bin/activate
    python hpo/tune_o48.py --num-samples 20

Quick test (2 tiny trials, ~2 min):
    python hpo/tune_o48.py --num-samples 2 --max-epochs 2 --train-batches 20 --val-batches 10 --grace-epochs 1
"""

import argparse
import os
from pathlib import Path

from ray import tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from anemoi.training.train.train import AnemoiTrainer


ROOT = Path(__file__).resolve().parents[1]  # repository root
CONFIG_DIR = ROOT / "configs" / "anemoi312"
CONFIG_NAME = "my_o48"

# ---------------------------------------------------------------- search space
SEARCH_SPACE = {
    "lr": tune.loguniform(1e-5, 1e-3),
    "num_channels": tune.choice([128, 256, 384]),
    "num_layers": tune.choice([8, 12, 16]),
}

# ---------------------------------------------------------------- training budget
# One "epoch" here = TRAIN_BATCHES_PER_EPOCH training steps followed by a validation
# over VAL_BATCHES samples. Short epochs give ASHA frequent checkpoints to compare.
TRAIN_BATCHES_PER_EPOCH = 300  # ~2.5-3 min on the RTX 5060 at 256 channels
VAL_BATCHES = 100
MAX_EPOCHS = 10  # -> at most 3000 steps per trial
GRACE_EPOCHS = 2  # every trial gets at least this many epochs before it can be stopped


def trial_overrides(cfg: dict, trial_name: str) -> list[str]:
    return [
        f"training.optimization.lr={cfg['lr']}",
        f"model.num_channels={cfg['num_channels']}",
        f"model.processor.num_layers={cfg['num_layers']}",
        f"training.max_epochs={cfg['max_epochs']}",
        f"training.max_steps={cfg['max_epochs'] * cfg['train_batches']}",
        f"dataloader.limit_batches.training={cfg['train_batches']}",
        f"dataloader.limit_batches.validation={cfg['val_batches']}",
        "training.num_sanity_val_steps=0",
        "diagnostics.print_memory_summary=False",
        "diagnostics.enable_progress_bar=False",
        # keep only the latest checkpoint per trial to save disk
        "diagnostics.checkpoint.every_n_epochs.num_models_saved=1",
        "diagnostics.log.mlflow.experiment_name=o48_hpo",
        f"diagnostics.log.mlflow.run_name={trial_name}",
        "+diagnostics.callbacks=[{_target_: ray_report_callback.RayReportCallback}]",
        # optional extra Hydra overrides for a trial (e.g. memory-saving num_chunks)
        *cfg.get("extra_overrides", []),
    ]


def train_trial(cfg: dict) -> None:
    """One Ray Tune trial: an Anemoi training with the sampled settings (runs in a Ray worker)."""
    import sys

    sys.path.insert(0, str(ROOT / "hpo"))  # so Hydra can import ray_report_callback
    os.environ.setdefault("ANEMOI_BASE_SEED", "10000")
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.chdir(CONFIG_DIR)

    trial_name = tune.get_context().get_trial_name()
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name=CONFIG_NAME, overrides=trial_overrides(cfg, trial_name))
    AnemoiTrainer(config).train()


def main() -> None:
    """Run the search and print the best trial."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=20, help="number of trials")
    parser.add_argument("--gpus-per-trial", type=float, default=1.0,
                        help="1.0 = one trial at a time; 0.5 = two trials share the GPU")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--train-batches", type=int, default=TRAIN_BATCHES_PER_EPOCH)
    parser.add_argument("--val-batches", type=int, default=VAL_BATCHES)
    parser.add_argument("--grace-epochs", type=int, default=GRACE_EPOCHS)
    args = parser.parse_args()

    # fixed (non-searched) budget values travel to the trials through the config
    param_space = {**SEARCH_SPACE, "max_epochs": args.max_epochs,
                   "train_batches": args.train_batches, "val_batches": args.val_batches}

    tuner = tune.Tuner(
        tune.with_resources(train_trial, {"cpu": 4, "gpu": args.gpus_per_trial}),
        param_space=param_space,
        tune_config=tune.TuneConfig(
            metric="val_loss",
            mode="min",
            search_alg=OptunaSearch(),
            scheduler=ASHAScheduler(time_attr="training_iteration", max_t=args.max_epochs,
                                    grace_period=min(args.grace_epochs, args.max_epochs), reduction_factor=2),
            num_samples=args.num_samples,
        ),
        run_config=tune.RunConfig(name="o48_hpo", storage_path=str(ROOT / "ray_results")),
    )
    results = tuner.fit()

    best = results.get_best_result()
    print("\nBest trial config :", best.config)
    print("Best val_loss     :", best.metrics["val_loss"])
    df = results.get_dataframe()
    cols = ["trial_id", "val_loss", "training_iteration"] + [f"config/{k}" for k in SEARCH_SPACE]
    print(df[cols].sort_values("val_loss").to_string(index=False))


if __name__ == "__main__":
    main()
