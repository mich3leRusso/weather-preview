"""Hyperparameter search for the CRPS ensemble (noise injection) fine-tuned from the o48 best model.

Same machinery as tune_o48.py, but on configs/anemoi312/my_o48_ens.yaml (transfer learning from
the deterministic checkpoint, 2 members, frozen encoder). Searched: learning rate, correlation
length of the noise (graphs/noise_L<km>.npz), number of noise channels, initial gain of the noise
columns of the projection. Metric: validation CRPS (val_multi_dataset_loss).

    python hpo/tune_o48_ens.py --num-samples 12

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
CONFIG_NAME = "my_o48_ens"

# ---------------------------------------------------------------- search space
SEARCH_SPACE = {
    "lr": tune.loguniform(5e-6, 2e-4),
    "noise_L": tune.choice([300, 600, 1200]),
    "noise_channels": tune.choice([4, 8, 16]),
    "init_noise_gain": tune.choice([0.1, 0.5]),
}

# ---------------------------------------------------------------- training budget
# One "epoch" here = TRAIN_BATCHES_PER_EPOCH training steps followed by a validation
# over VAL_BATCHES samples. Short epochs give ASHA frequent checkpoints to compare.
TRAIN_BATCHES_PER_EPOCH = 200  # ~3 min at 2 members (1.1 it/s)
VAL_BATCHES = 100
MAX_EPOCHS = 6  # -> at most 1200 steps per trial
GRACE_EPOCHS = 2  # every trial gets at least this many epochs before it can be stopped


def trial_overrides(cfg: dict, trial_name: str) -> list[str]:
    return [
        f"training.optimization.lr={cfg['lr']}",
        f"model.noise_injector.noise_matrix={ROOT}/graphs/noise_L{cfg['noise_L']}.npz",
        f"model.noise_injector.noise_channels_dim={cfg['noise_channels']}",
        f"model.noise_injector.init_noise_gain={cfg['init_noise_gain']}",
        "training.optimization.lr_scheduler.warmup_t=50",
        # memory: 2 members fit in 8 GB only with 1 processor layer per checkpoint chunk and frozen encoder
        "training.ensemble_size_per_device=2",
        "model.processor.num_chunks=8", "model.encoder.num_chunks=4", "model.decoder.num_chunks=4",
        "training.submodules_to_freeze=[encoder]",
        f"training.max_epochs={cfg['max_epochs']}",
        f"training.max_steps={cfg['max_epochs'] * cfg['train_batches']}",
        f"dataloader.limit_batches.training={cfg['train_batches']}",
        f"dataloader.limit_batches.validation={cfg['val_batches']}",
        "training.num_sanity_val_steps=0",
        "diagnostics.print_memory_summary=False",
        "diagnostics.enable_progress_bar=False",
        # keep only the latest checkpoint per trial to save disk
        "diagnostics.checkpoint.every_n_epochs.num_models_saved=1",
        "diagnostics.log.mlflow.experiment_name=o48_ens_hpo",
        f"diagnostics.log.mlflow.run_name={trial_name}",
        "+diagnostics.callbacks=[{_target_: ray_report_callback.RayReportCallback}]",
        # optional extra Hydra overrides for a trial (e.g. memory-saving num_chunks)
        *cfg.get("extra_overrides", []),
    ]


def train_trial(cfg: dict) -> None:
    """One Ray Tune trial: an Anemoi training with the sampled settings (runs in a Ray worker)."""
    import sys

    sys.path.insert(0, str(ROOT / "hpo"))  # so Hydra can import ray_report_callback
    sys.path.insert(0, str(ROOT / "ensemble"))  # ens_noise.IdentityNoiseInjector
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
        run_config=tune.RunConfig(name="o48_ens_hpo", storage_path=str(ROOT / "ray_results")),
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
