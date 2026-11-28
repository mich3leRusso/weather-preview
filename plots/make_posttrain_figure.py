"""Post-training GRPO vs the CRPS ensemble:
validation scores (40 starts, Jan-Jun 2021) and the two storm cases. Writes plots/rl/posttrain_vs_ensemble.png

    python plots/make_posttrain_figure.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # repository root
OUT = ROOT / "plots" / "rl"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 14, "figure.dpi": 120})

post = json.load(open(ROOT / "rl/eval.json"))
ens = json.load(open(ROOT / "ensemble/eval_ens.json"))["ens_crps"]
GRPO = sorted(k for k in post if k.startswith("pt_grpo"))  # every GRPO run in rl/eval.json (one per seed)
BLUES = ["#1f5fa8", "#5aa9e6", "#0b3d70", "#8cc8f0"]
RUNS = [("CRPS ensemble (8-member mean)", "#8a8a8a", "-", 3)] + [  # label, colour, linestyle, width
    (f"Post-train GRPO {k.split('_')[-1]}", BLUES[i % 4], "-" if i % 2 == 0 else "--", 2) for i, k in enumerate(GRPO)]
VAL = [dict(mse=ens["mse"], rmse=ens["rmse"], dmin=ens["dmin_mean"])] + [
    dict(mse=post[k]["val_mse"], rmse=post[k]["val_msl_rmse"], dmin=post[k]["val_dmin"]) for k in GRPO]


def storm(name):
    """Storm curves (ensemble first, then each GRPO run) and the ERA5 minimum msl."""
    d = []
    d.append(dict(rmse=ens[name]["rmse_mean"], min=ens[name]["min_mean"],
                  lo=[min(m) for m in ens[name]["min_members"]], hi=[max(m) for m in ens[name]["min_members"]]))
    d += [dict(rmse=post[k][name]["rmse"], min=post[k][name]["min"]) for k in GRPO]
    return d, post["baseline"][name]["era5_min"]


def main():
    fig, ax = plt.subplots(2, 4, figsize=(22, 10))
    lead = 6 * np.arange(1, 9)
    for (lab, c, ls, lw), v in zip(RUNS, VAL):
        kw = dict(color=c, ls=ls, lw=lw, marker="o", ms=4, label=lab)
        ax[0, 0].plot(lead, v["mse"], **kw)
        ax[0, 1].plot(lead, v["rmse"], **kw)
        ax[0, 2].plot(lead, v["dmin"], **kw)
    for a, t in zip(ax[0, :3], ["MSE, normalised prognostic variables", "msl RMSE [hPa]", "storm-depth error [hPa]"]):
        a.set(title=f"validation: {t}\n(lower = better)", xlabel="lead time [h]")
        a.set_xticks(lead[1::2])
        a.grid(alpha=0.3)

    for col, (name, title) in enumerate([("barra", "Storm Barra"), ("ida", "Hurricane Ida")]):
        d, era = storm(name)
        L = 6 * np.arange(1, len(era) + 1)
        a_min, a_rmse = ax[1, 2 * col], ax[1, 2 * col + 1]
        a_min.fill_between(L, d[0]["lo"], d[0]["hi"], color="#8a8a8a", alpha=0.2, label="ensemble members (range)")
        for (lab, c, ls, lw), s in zip(RUNS, d):
            kw = dict(color=c, ls=ls, lw=lw, marker="o", ms=4)
            a_min.plot(L, s["min"], **kw)
            a_rmse.plot(L, s["rmse"], **kw)
        a_min.plot(L, era, "s-", color="#c0392b", lw=2.5, ms=6, label="ERA5")
        a_min.set(title=f"{title}: minimum msl [hPa]", xlabel="lead time [h]")
        a_rmse.set(title=f"{title}: msl RMSE in the box [hPa]\n(lower = better)", xlabel="lead time [h]")
        for a in (a_min, a_rmse):
            a.set_xticks(L[1::2] if len(L) <= 8 else L[1::3])
            a.grid(alpha=0.3)
        a_min.legend(frameon=False, fontsize=11, loc="lower left")

    ax[0, 3].axis("off")
    h, l = ax[0, 0].get_legend_handles_labels()
    ax[0, 3].legend(h, l, frameon=False, fontsize=14, loc="center left")
    fig.suptitle("Post-training GRPO vs CRPS ensemble: validation (40 starts, Jan–Jun 2021) and the two storms",
                 fontsize=16)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "posttrain_vs_ensemble.png")
    print(OUT / "posttrain_vs_ensemble.png")


if __name__ == "__main__":
    main()
