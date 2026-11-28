"""Slide figures (16:9) for the CRPS ensemble, same style as plots/make_slide_figures.py.

Writes to plots/slides/:
  ens_training.png  noise-conditioning search (Ray/Optuna/ASHA, val CRPS) + final ensemble training
  ens_scores.png    validation (40 starts, Jan-Jun 2021): CRPS, ensemble-mean MSE, spread/skill vs lead
  ens_barra.png     Barra +30 h: ERA5, deterministic, ensemble mean, spread, deepest members
  ens_depth.png     storm depth vs lead: member minima, ensemble mean, deterministic, ERA5 (Barra, Ida)

Needs ensemble/eval_ens.json (ensemble/eval_ens.py) and plots/slides/ens_storms.npz (plots/dump_ens_storms.py).
"""

import json
import os
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # repository root
OUT = ROOT / "plots" / "slides"
HPO = ROOT / "ray_results" / "o48_ens_hpo"
RUN = None  # set in main()
C_DET, C_ENS, C_ERA = "#e07b1a", "#1f5fa8", "#222222"
BOXES = {"barra": (-22, 8, 44, 64), "ida": (-100, -75, 18, 38)}

plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 18, "figure.dpi": 120})



def mlflow_metrics_dir(ckpt_env: str, default_run: str) -> Path:
    """logs/mlflow/<experiment>/<run_id>/metrics of the run whose checkpoint is in $ckpt_env."""
    run_id = Path(os.environ[ckpt_env]).parent.name if os.environ.get(ckpt_env) else default_run
    return next(iter(sorted(ROOT.glob(f"logs/mlflow/*/{run_id}/metrics"))), ROOT / "logs/mlflow/missing")

def mlflow_metric(name):
    rows = np.loadtxt(RUN / name, ndmin=2)
    return rows[:, 2], rows[:, 1]


def training():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7.2))
    trials = []
    for d in sorted(HPO.glob("train_trial_*")):
        f = d / "result.json"
        if not f.exists() or not f.stat().st_size:
            continue
        res = [json.loads(line) for line in open(f)]
        trials.append((min(r["val_loss"] for r in res), [r["val_loss"] for r in res], res[0]["config"]))
    trials.sort(key=lambda t: t[0])
    cmap = plt.get_cmap("viridis")
    for k, (_, curve, c) in enumerate(trials):
        best = k == 0
        a1.plot(range(1, len(curve) + 1), curve, "o-", lw=4 if best else 2, ms=9 if best else 6,
                color="#c0392b" if best else cmap(k / max(1, len(trials) - 1)), alpha=1 if best else 0.8,
                label=f"L {c['noise_L']} km, {c['noise_channels']} ch, gain {c['init_noise_gain']}, lr {c['lr']:.1e}"
                      + ("" if len(curve) == 6 else " (ASHA stop)"))
    a1.set_xlabel("epoch (200 steps each)")
    a1.set_ylabel("validation CRPS")
    a1.set_ylim(top=min(a1.get_ylim()[1], 0.09))
    a1.grid(alpha=0.3)
    a1.legend(fontsize=11, frameon=False, loc="upper right")
    a1.set_title("Noise-conditioning search (Ray + Optuna + ASHA)")

    s, v = mlflow_metric("train_multi_dataset_loss_step")
    k = 5
    a2.plot(s[k - 1:], np.convolve(v, np.ones(k) / k, "valid"), color=C_ENS, lw=2, label="training CRPS (mean of 5 logs, every 100 steps)")
    s, v = mlflow_metric("val_multi_dataset_loss_epoch")
    a2.plot(s, v, "o-", color=C_DET, lw=3, ms=11, label="validation CRPS (Jan–Jun 2021)")
    for x, y in zip(s, v):
        a2.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 12), ha="center", color=C_DET, fontsize=13)
    a2.set_xlabel("training step")
    a2.set_ylabel("CRPS (normalised)")
    a2.grid(alpha=0.3)
    a2.legend(frameon=False, loc="upper right")
    a2.set_title("Final ensemble training: 6000 steps, 2 members")
    fig.tight_layout()
    fig.savefig(OUT / "ens_training.png")
    plt.close(fig)


def scores():
    r = json.load(open(ROOT / "ensemble/eval_ens.json"))
    det, ens = r["baseline"], r["ens_crps"]
    lead = 6 * np.arange(1, 9)
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.4))
    ax = axes[0]
    ax.plot(lead, det["crps"], "o-", color=C_DET, lw=3, ms=8, label="deterministic (MAE)")
    ax.plot(lead, ens["crps"], "o-", color=C_ENS, lw=3, ms=8, label="ensemble, 8 members")
    for x, a, b in zip(lead[1::2], det["crps"][1::2], ens["crps"][1::2]):
        ax.annotate(f"{100 * (b / a - 1):.0f}%", (x, b), textcoords="offset points", xytext=(0, -24),
                    ha="center", color=C_ENS, fontsize=14)
    ax.set_title("CRPS (lower is better)")
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1]
    ax.plot(lead, det["mse"], "o-", color=C_DET, lw=3, ms=8, label="deterministic")
    ax.plot(lead, ens["mse"], "o-", color=C_ENS, lw=3, ms=8, label="ensemble mean")
    ax.set_title("MSE of the (mean) forecast")
    ax.legend(frameon=False, loc="upper left")
    ax = axes[2]
    ax.axhline(1, color="grey", ls="--", lw=1.5)
    ax.plot(lead, ens["ss"], "o-", color=C_ENS, lw=3, ms=8)
    ax.set_ylim(0, 1.3)
    ax.set_title("Spread / skill, msl (1 = calibrated)")
    for ax in axes:
        ax.set_xlabel("lead time [h]")
        ax.set_xticks(lead[1::2])
        ax.grid(alpha=0.3)
    fig.suptitle("Validation: 40 starts Jan–Jun 2021, normalised prognostic variables", fontsize=18)
    fig.tight_layout()
    fig.savefig(OUT / "ens_scores.png")
    plt.close(fig)


def barra_maps(z, step=4):  # step index 4 = +30 h
    lat, lon = z["lat"], z["lon"]
    ext = BOXES["barra"]
    box = (lon >= ext[0]) & (lon <= ext[1]) & (lat >= ext[2]) & (lat <= ext[3])
    era, det, ens = z["barra_era5"][step], z["barra_det"][step, 0], z["barra_ens"][step]
    order = np.argsort(ens[:, box].min(1))
    panels = [(era, "ERA5"), (det, "deterministic"), (ens.mean(0), "ensemble mean")] + \
             [(ens[i], f"member {i + 1}") for i in order[:4]]
    vmin, vmax = np.percentile(era[box], [1, 99])
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6), subplot_kw={"projection": ccrs.PlateCarree()})
    axes = axes.ravel()
    flat_order = [0, 1, 2, 4, 5, 6, 7]
    for (field, label), a in zip(panels, flat_order):
        ax = axes[a]
        ax.set_extent(ext, crs=ccrs.PlateCarree())
        sc = ax.scatter(lon[box], lat[box], c=field[box], s=80, cmap="viridis", vmin=vmin, vmax=vmax,
                        transform=ccrs.PlateCarree())
        ax.coastlines(resolution="50m", linewidth=0.9)
        j = np.flatnonzero(box)[np.argmin(field[box])]
        ax.plot(lon[j], lat[j], "x", color="#e0301e", ms=12, mew=3, transform=ccrs.PlateCarree())
        ax.set_title(f"{label} · min {field[j]:.0f} hPa", fontsize=14)
    ax = axes[3]
    ax.set_extent(ext, crs=ccrs.PlateCarree())
    sp = ax.scatter(lon[box], lat[box], c=ens.std(0, ddof=1)[box], s=80, cmap="magma_r", vmin=0,
                    transform=ccrs.PlateCarree())
    ax.coastlines(resolution="50m", linewidth=0.9)
    ax.set_title("ensemble spread (std)", fontsize=14)
    fig.colorbar(sc, ax=axes[[0, 1, 2, 4, 5, 6, 7]].tolist(), orientation="horizontal", shrink=0.45, pad=0.04,
                 label="mean sea level pressure [hPa]")
    fig.colorbar(sp, ax=axes[3], orientation="vertical", shrink=0.8, label="hPa")
    fig.suptitle(f"Storm Barra, init 2021-12-06 00 UTC, +{6 * (step + 1)} h: top row mean fields, bottom row the 4 deepest of 8 members",
                 fontsize=16, y=0.97)
    fig.savefig(OUT / "ens_barra.png", bbox_inches="tight")
    plt.close(fig)


def depth(z):
    lat, lon = z["lat"], z["lon"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8))
    for ax, (storm, title) in zip(axes, [("barra", "Storm Barra"), ("ida", "Hurricane Ida")]):
        ext = BOXES[storm]
        box = (lon >= ext[0]) & (lon <= ext[1]) & (lat >= ext[2]) & (lat <= ext[3])
        era, det, ens = z[f"{storm}_era5"][:, box], z[f"{storm}_det"][:, 0][:, box], z[f"{storm}_ens"][:, :, box]
        lead = 6 * np.arange(1, len(era) + 1)
        for i in range(ens.shape[1]):
            ax.plot(lead, ens[:, i].min(-1), color=C_ENS, lw=1.2, alpha=0.45, label="ensemble members" if i == 0 else None)
        ax.plot(lead, ens.mean(1).min(-1), color=C_ENS, lw=3.5, label="ensemble mean")
        ax.plot(lead, det.min(-1), color=C_DET, lw=3.5, label="deterministic")
        ax.plot(lead, era.min(-1), "o-", color=C_ERA, lw=3, ms=7, label="ERA5")
        ax.set_title(f"{title}: minimum msl in the box")
        ax.set_xlabel("lead time [h]")
        ax.set_xticks(lead[1::2] if len(lead) <= 8 else lead[1::3])
        ax.set_ylabel("hPa")
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "ens_depth.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    global RUN
    z = np.load(OUT / "ens_storms.npz")
    RUN = mlflow_metrics_dir("ENS_CKPT", "9e87b0291dca4071b9565adddd450c84")
    if HPO.exists() and all((RUN / m).exists() for m in ("train_multi_dataset_loss_step", "val_multi_dataset_loss_epoch")):
        training()
    else:
        print("skipping ens_training.png (needs ray_results/ and logs/mlflow/)")
    scores()
    barra_maps(z)
    depth(z)
    print("\n".join(str(p) for p in sorted(OUT.glob("ens_*.png"))))


if __name__ == "__main__":
    main()
