"""Lightning callback that forwards Anemoi's validation loss to Ray Tune.

Anemoi instantiates anything listed under `diagnostics.callbacks` in the config,
so tune_o48.py adds this class there for every trial.
"""

import pytorch_lightning as pl
from ray import tune

# Anemoi logs the validation loss as "val_<loss name>_loss" with on_epoch=True,
# which Lightning stores under the "_epoch" suffix.
VAL_KEY = "val_multi_dataset_loss_epoch"


class RayReportCallback(pl.Callback):
    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking:  # skip the short sanity check run before training
            return
        metrics = trainer.callback_metrics
        if VAL_KEY not in metrics:
            raise KeyError(f"{VAL_KEY} not logged; available: {sorted(metrics)}")
        report = {"val_loss": float(metrics[VAL_KEY]), "step": trainer.global_step}
        for key in ("val_z_500", "val_t_850"):  # headline scores, logged if present
            if key in metrics:
                report[key] = float(metrics[key])
        tune.report(report)
