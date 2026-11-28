"""Training curves and validation scores of the GRPO post-training runs vs their control (rl/posttrain.py).
Writes plots/rl/rl_det_grpo.png

    python plots/make_posttrain_training.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # repository root
LEAD = 6 * np.arange(1, 9)
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 14, "figure.dpi": 120})


def style(name):
    color = "#222222" if name == "baseline" else "#1f5fa8" if "grpo" in name else "#e07b1a"
    return dict(color=color, ls="--" if name.endswith("s1") else "-", lw=2.5 if name == "baseline" else 2)


def roll(x, k=25):
    k = max(1, min(k, len(x)))  # short runs: window no longer than the log
    return np.convolve(np.asarray(x, float), np.ones(k) / k, "valid"), np.arange(k - 1, len(x))


def main():
    ev = json.load(open(ROOT / "rl/eval.json"))
    runs = [n for n in ev if n != "baseline" and (ROOT / "rl/runs" / n / "log.json").exists()]
    logs = {n: json.load(open(ROOT / "rl/runs" / n / "log.json")) for n in runs}
    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    for n, log in logs.items():
        y, x = roll([r["anchor"] / r["anchor_ref"] for r in log])
        ax[0, 0].plot(x, y, label=n, **style(n))
        if "grpo" in n:
            ax[0, 1].plot([r["lam"] for r in log], label=n, **style(n))
    ax[0, 0].axhline(1, color="grey", lw=1)
    ax[0, 0].set(title="training: 1-step loss / loss of the starting model (25-update mean)", xlabel="update")
    ax[0, 1].set(title="training: Lagrange multiplier λ (weight of the constraint)", xlabel="update")
    base = np.array(ev["baseline"]["val_mse"])
    for n, r in ev.items():
        ax[1, 0].plot(LEAD, 100 * (np.array(r["val_mse"]) / base - 1), marker="o", label=n, **style(n))
        ax[1, 1].plot(LEAD, r["val_dmin"], marker="o", label=n, **style(n))
    ax[1, 0].axhline(0, color="grey", lw=1)
    ax[1, 0].set(title="validation: MSE vs baseline [%] (+ = worse)", xlabel="lead time [h]")
    ax[1, 1].set(title="validation: |min msl error| [hPa] (lower = better)", xlabel="lead time [h]")
    for a in ax.ravel():
        a.grid(alpha=0.3)
        a.legend(frameon=False, fontsize=11)
    fig.suptitle("Post-training (last 2 processor layers): GRPO vs control", fontsize=16)
    fig.tight_layout()
    (ROOT / "plots/rl").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "plots/rl/rl_det_grpo.png")
    print(ROOT / "plots/rl/rl_det_grpo.png")


if __name__ == "__main__":
    main()
