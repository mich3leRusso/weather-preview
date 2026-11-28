"""Slide-sized figures (16:9) of the deterministic model.

Writes to plots/slides/:
  training.png            train / validation loss + learning rate of the final run
  hpo.png                 learning curves of every trial of the 5-epoch Ray/Optuna search
  <storm>_maps.png        forecast vs ERA5 msl maps at 4 lead times
  persistence.png         RMSE vs lead time, model vs persistence (both storms)

Run:
    source /path/to/venvs/anemoi312/bin/activate
    python plots/make_slide_figures.py
"""

import json
import os
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from anemoi.datasets import open_dataset

ROOT = Path(__file__).resolve().parents[1]  # repository root
OUT = ROOT / "plots" / "slides"
RUN = None  # set in main()
HPO = ROOT / "ray_results" / "o48_hpo"
HPO_EPOCHS = int(os.environ.get("HPO_EPOCHS", 5))  # epochs per trial of the search (set by run.sh)
DATASET = ROOT / "era5-o48-2020-2021-6h-v1.zarr"
STORMS = {
    "barra": ("barra_2021120600_best.nc", (-22, 8, 44, 64), "Storm Barra, init 2021-12-06 00 UTC"),
    "ida": ("ida_2021082700_best.nc", (-100, -75, 18, 38), "Hurricane Ida, init 2021-08-27 00 UTC"),
}
C_MODEL, C_PERS, C_VAL = "#1f5fa8", "#e07b1a", "#e07b1a"

plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 18, "figure.dpi": 120})



def mlflow_metrics_dir(ckpt_env: str, default_run: str) -> Path:
    """logs/mlflow/<experiment>/<run_id>/metrics of the run whose checkpoint is in $ckpt_env."""
    run_id = Path(os.environ[ckpt_env]).parent.name if os.environ.get(ckpt_env) else default_run
    return next(iter(sorted(ROOT.glob(f"logs/mlflow/*/{run_id}/metrics"))), ROOT / "logs/mlflow/missing")

def mlflow_metric(name: str) -> tuple[np.ndarray, np.ndarray]:
    rows = np.loadtxt(RUN / name, ndmin=2)  # timestamp value step
    return rows[:, 2], rows[:, 1]


def training() -> None:
    fig, ax = plt.subplots(figsize=(14, 7.2))
    s, v = mlflow_metric("train_multi_dataset_loss_step")
    ax.plot(s, v, color=C_MODEL, lw=2, alpha=0.85, label="training loss")
    s, v = mlflow_metric("val_multi_dataset_loss_epoch")
    ax.plot(s, v, "o-", color=C_VAL, lw=3, ms=11, label="validation loss (Jan–Jun 2021)")
    for x, y in zip(s, v):
        ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 12), ha="center",
                    color=C_VAL, fontsize=14)
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("loss (MSE, normalised)")
    ax.grid(alpha=0.3, which="both")
    ax2 = ax.twinx()
    s, v = mlflow_metric("lr-AdamW")
    ax2.plot(s, v, color="grey", lw=1.5, ls="--", label="learning rate")
    ax2.set_ylabel("learning rate", color="grey")
    ax2.tick_params(axis="y", colors="grey")
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False)
    ax.set_title("Final model: 384 channels × 8 layers, lr 2e-4, 6000 steps on 2020")
    fig.tight_layout()
    fig.savefig(OUT / "training.png")
    plt.close(fig)


def hpo() -> None:
    fig, ax = plt.subplots(figsize=(14, 7.2))
    trials = []
    for d in sorted(HPO.glob("train_trial_*")):
        if f"max_epochs={HPO_EPOCHS}" not in d.name or not (d / "result.json").exists() or not (d / "result.json").stat().st_size:
            continue
        res = [json.loads(line) for line in open(d / "result.json")]
        cfg = res[0]["config"]
        trials.append((res[-1]["val_loss"], [r["val_loss"] for r in res], cfg))
    trials.sort(key=lambda t: t[0])
    cmap = plt.get_cmap("viridis")
    for k, (last, curve, cfg) in enumerate(trials):
        best = k == 0
        ax.plot(range(1, len(curve) + 1), curve, "o-", lw=4 if best else 2, ms=9 if best else 6,
                color="#c0392b" if best else cmap(k / max(1, len(trials) - 1)), alpha=1 if best else 0.8,
                label=f"{cfg['num_channels']}ch × {cfg['num_layers']}L, lr {cfg['lr']:.1e}"
                      + ("" if len(curve) == HPO_EPOCHS else "  (stopped by ASHA)"))
    ax.set_yscale("log")
    ax.set_xticks(range(1, HPO_EPOCHS + 1))
    ax.set_xlabel("epoch (300 steps each)")
    ax.set_ylabel("validation loss")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=12, frameon=False, loc="upper right")
    ax.set_title("Ray Tune + Optuna (TPE) + ASHA: completed trials")
    fig.tight_layout()
    fig.savefig(OUT / "hpo.png")
    plt.close(fig)


def storm_data(name):
    """Forecast NetCDF and ERA5 msl [hPa] of one storm, plus coordinates, box and lead times."""
    nc, extent, title = STORMS[name]
    fc = xr.open_dataset(ROOT / "output" / nc)
    lat, lon = fc.latitude.values, (fc.longitude.values + 180) % 360 - 180
    box = (lon >= extent[0]) & (lon <= extent[1]) & (lat >= extent[2]) & (lat <= extent[3])
    ds = open_dataset(DATASET)
    times = fc.time.values
    era = np.stack([ds[int(np.where(ds.dates == t)[0][0]), ds.name_to_index["msl"], 0, :] for t in times]) / 100
    pred = fc["msl"].values / 100
    lead = ((times - times[0]) / np.timedelta64(1, "h")).astype(int)
    return lat, lon, box, extent, title, times, lead, pred, era


def storm_maps(name: str) -> None:
    lat, lon, box, extent, title, times, lead, pred, era = storm_data(name)
    steps = [int(lead[-1] * k / 4) // 6 * 6 for k in (1, 2, 3, 4)]
    vmin, vmax = np.percentile(era[:, box], [1, 99])
    fig, axes = plt.subplots(2, 4, figsize=(16, 9), subplot_kw={"projection": ccrs.PlateCarree()})
    for c, step in enumerate(steps):
        i = int(np.where(lead == step)[0][0])
        for r, (field, label) in enumerate([(pred[i], "forecast"), (era[i], "ERA5")]):
            ax = axes[r, c]
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            sc = ax.scatter(lon[box], lat[box], c=field[box], s=95, cmap="viridis", vmin=vmin, vmax=vmax,
                            transform=ccrs.PlateCarree())
            ax.coastlines(resolution="50m", linewidth=0.9)
            j = np.flatnonzero(box)[np.argmin(field[box])]
            ax.plot(lon[j], lat[j], "x", color="#e0301e", ms=13, mew=3, transform=ccrs.PlateCarree())
            ax.set_title(f"{label} +{step}h  ·  min {field[j]:.0f} hPa", fontsize=14)
    fig.colorbar(sc, ax=axes, orientation="horizontal", shrink=0.5, pad=0.04, label="mean sea level pressure [hPa]")
    fig.suptitle(title, fontsize=18, y=0.97)
    fig.savefig(OUT / f"{name}_maps.png", bbox_inches="tight")
    plt.close(fig)


def persistence() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2))
    for ax, name in zip(axes, STORMS):
        lat, lon, box, extent, title, times, lead, pred, era = storm_data(name)
        rm = np.sqrt(((pred - era)[:, box] ** 2).mean(axis=1))
        rp = np.sqrt(((era[0] - era)[:, box] ** 2).mean(axis=1))
        ax.plot(lead, rp, "s--", color=C_PERS, lw=3, ms=9, label="persistence")
        ax.plot(lead, rm, "o-", color=C_MODEL, lw=3, ms=9, label="Anemoi GNN")
        ax.fill_between(lead, rm, rp, color=C_MODEL, alpha=0.08)
        ax.set_xticks(lead[::2] if len(lead) > 9 else lead)
        ax.set_xlabel("lead time [h]")
        ax.set_ylabel("msl RMSE in window [hPa]")
        ax.grid(alpha=0.3)
        ax.set_title(title, fontsize=16)
        ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "persistence.png")
    plt.close(fig)


def main() -> None:
    global RUN
    OUT.mkdir(parents=True, exist_ok=True)
    RUN = mlflow_metrics_dir("DET_CKPT", "c817f7ef7dc148a9808072a4e61ce80f")
    if all((RUN / m).exists() for m in ("train_multi_dataset_loss_step", "val_multi_dataset_loss_epoch")):
        training()
    else:
        print("skipping training.png (no MLflow loss metrics for the deterministic run)")
    if HPO.exists():
        hpo()
    else:
        print("skipping hpo.png (no ray_results/o48_hpo)")
    if all((ROOT / "output" / STORMS[s][0]).exists() for s in STORMS):
        for s in STORMS:
            storm_maps(s)
        persistence()
    else:
        print("skipping storm maps and persistence.png (run the inference step first)")
    print("\n".join(str(p) for p in sorted(OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
