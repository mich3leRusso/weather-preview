"""Evaluate CRPS-ensemble checkpoints against the deterministic baseline.

Same 40 validation starts (Jan-Jun 2021, 8 steps = 48 h), Barra (8 steps) and Ida (12 steps) as
rl/common.py evaluate(), with M members per start (all members in one forward, E = M).
Scores per lead time:
  mse     normalised MSE of the ensemble mean (prognostic variables)
  crps    fair CRPS, normalised units, mean over prognostic variables and grid (= MAE for M = 1)
  rmse    msl RMSE of the ensemble mean [hPa]
  ss      msl spread/skill ratio  sqrt((M+1)/M) * spread / RMSE(mean)   (1 = calibrated)
  dmin    |min msl error| in the N-Atlantic box: ensemble mean / best member [hPa]

    python ensemble/eval_ens.py --members 8 \
        --model ens_best=checkpoint/<run>/last.ckpt:"model.noise_injector.noise_matrix=...npz,model.noise_injector.noise_channels_dim=16"
"""

import argparse
import os
import json
import sys
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))  # common.py
import common as gl  # noqa: E402
from anemoi.training.train.train import AnemoiTrainer  # noqa: E402

DS, N_IN, DEV = gl.DS, gl.N_IN, gl.DEV
OUT = Path(os.environ.get("EVAL_OUT", gl.ROOT / "ensemble" / "eval_ens.json")).resolve()


def build_ens(ckpt: str, overrides: list[str]):
    """Ensemble model from my_o48_ens.yaml with the weights of ckpt; overrides set the noise injector."""
    os.chdir(gl.CFG_DIR)
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(gl.CFG_DIR), version_base=None):
        cfg = compose("my_o48_ens", overrides=["diagnostics.log.mlflow.enabled=False", "task.rollout.start=1",
                                             f"task.rollout.maximum={gl.MAX_STEPS}"] + overrides)
    m = AnemoiTrainer(cfg).model
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"])
    m = m.to(DEV).eval()
    m._prepare_loss_scalers()
    return m


class Runner:
    """Rollout of M members from one start; returns per-step model outputs (M, G, V_out)."""

    def __init__(self, m, members: int, ens: bool):
        self.m, self.M, self.ens = m, members, ens

    @torch.no_grad()
    def rollout(self, b, K):
        """K forecast steps from batch b, all M members in one forward pass."""
        m = self.m
        bM = {DS: b[DS].expand(-1, -1, self.M, -1, -1).contiguous()}
        x = m.task.get_inputs(bM, data_indices=m.data_indices)
        ys = []
        with torch.autocast("cuda", dtype=torch.float16):
            for k in range(K):
                y = m(x, rollout_step=0) if self.ens else m(x)  # fcstep conditioning was trained at 0 only
                x = m.task.advance_input(x, y, bM, rollout_step=k, data_indices=m.data_indices,
                                         output_mask=m.output_mask, grid_shard_slice=m.grid_shard_slice)
                ys.append(y[DS][0, 0].float())  # (M, G, V_out)
        return ys


def fair_crps(p, t):
    """p: (M, ...), t: (...). Fair CRPS averaged over all remaining dims (MAE if M == 1)."""
    M = p.shape[0]
    skill = (p - t).abs().mean(0)
    if M == 1:
        return float(skill.mean())
    spread = (p.unsqueeze(0) - p.unsqueeze(1)).abs().sum((0, 1)) / (2 * M * (M - 1))
    return float((skill - spread).mean())


def evaluate(models: dict, members: int):
    """Score every model (validation and storms, see the module docstring) and write OUT."""
    results = {}
    for name, (kind, ckpt, ov) in models.items():
        if kind == "det":
            m = gl.build(None).eval()
            run = Runner(m, 1, ens=False)
        else:
            m = build_ens(ckpt, ov)
            run = Runner(m, members, ens=True)
        data = gl.Data(m)
        di = m.data_indices[DS]
        po, pd = di.model.output.prognostic, di.data.output.prognostic
        i_msl = data.ds.name_to_index["msl"]
        msl = lambda y: (y[..., di.model.output.name_to_index["msl"]] - data.msl_add) / data.msl_mul / 100.0
        tmsl = lambda b, k: (b[DS][0, N_IN + k, 0, :, i_msl] - data.msl_add) / data.msl_mul / 100.0
        d = data.dates
        val = np.where((d >= np.datetime64("2021-01-01")) & (d <= np.datetime64("2021-06-25")))[0]
        starts = val[:: max(1, len(val) // 40)][:40] - (N_IN - 1)
        K = 8
        acc = {k: np.zeros(K) for k in ("mse", "crps", "rmse", "spread2", "dmin_mean", "dmin_best")}
        for i0 in starts:
            b = data.batch(int(i0), K)
            for k, y in enumerate(run.rollout(b, K)):
                t = b[DS][0, N_IN + k, 0]
                p, tt = y[..., po], t[..., pd].float()
                acc["mse"][k] += float(((p.mean(0) - tt) ** 2).mean())
                acc["crps"][k] += fair_crps(p, tt)
                pm, tm = msl(y), tmsl(b, k)  # (M, G), (G,)
                acc["rmse"][k] += float(((pm.mean(0) - tm) ** 2).mean())
                acc["spread2"][k] += float(pm.var(0, unbiased=True).mean()) if pm.shape[0] > 1 else 0.0
                box = data.storm_box
                tmin = tm[box].min()
                acc["dmin_mean"][k] += float((pm.mean(0)[box].min() - tmin).abs())
                acc["dmin_best"][k] += float((pm[:, box].amin(1) - tmin).abs().min())
        n, M = len(starts), run.M
        rmse = np.sqrt(acc["rmse"] / n)
        spread = np.sqrt(acc["spread2"] / n)
        res = {"members": M, "mse": (acc["mse"] / n).tolist(), "crps": (acc["crps"] / n).tolist(),
               "rmse": rmse.tolist(), "ss": (np.sqrt((M + 1) / M) * spread / rmse).tolist(),
               "dmin_mean": (acc["dmin_mean"] / n).tolist(), "dmin_best": (acc["dmin_best"] / n).tolist()}
        for storm, init, K in [("barra", "2021-12-06T00", 8), ("ida", "2021-08-27T00", 12)]:
            i0 = int(np.where(d == np.datetime64(init))[0][0]) - (N_IN - 1)
            b = data.batch(i0, K)
            box = data.box(gl.EVAL_BOXES[storm])
            r = {"rmse_mean": [], "min_mean": [], "min_members": [], "era5_min": []}
            for k, y in enumerate(run.rollout(b, K)):
                pm, tm = msl(y), tmsl(b, k)
                r["rmse_mean"].append(float(((pm.mean(0) - tm)[box] ** 2).mean().sqrt()))
                r["min_mean"].append(float(pm.mean(0)[box].min()))
                r["min_members"].append(pm[:, box].amin(1).tolist())
                r["era5_min"].append(float(tm[box].min()))
            res[storm] = r
        results[name] = res
        del m, run
        torch.cuda.empty_cache()
    json.dump(results, open(OUT, "w"), indent=1)
    report(results)
    return results


def report(results):
    """Print the scores as tables."""
    names = list(results)
    print("\nValidation (40 starts, Jan-Jun 2021)")
    hdr = f"{'mse':>8}{'crps':>8}{'rmse':>7}{'ss':>6}{'dmin m/b':>12}"
    print("lead " + "".join(f"{n:>41}" for n in names))
    print("     " + "".join(f"{hdr:>41}" for _ in names))
    for k in range(8):
        print(f"+{6 * (k + 1):2d}h" + "".join(
            f"{r['mse'][k]:8.4f}{r['crps'][k]:8.4f}{r['rmse'][k]:7.2f}{r['ss'][k]:6.2f}"
            f"{r['dmin_mean'][k]:6.2f}/{r['dmin_best'][k]:5.2f}" for r in results.values()))
    for storm in ("barra", "ida"):
        print(f"\n{storm}: ens-mean RMSE [hPa] / ens-mean min / deepest member min   (ERA5 min last)")
        K = len(results[names[0]][storm]["rmse_mean"])
        for k in range(K):
            print(f"+{6 * (k + 1):2d}h" + "".join(
                f"{r[storm]['rmse_mean'][k]:8.2f}/{r[storm]['min_mean'][k]:7.1f}/{min(r[storm]['min_members'][k]):7.1f}"
                for r in results.values()) + f"   {results[names[0]][storm]['era5_min'][k]:7.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", type=int, default=8, help="ensemble members per start")
    ap.add_argument("--model", action="append", default=[],
                    help='name=ckpt[:override1,override2,...]  (ensemble checkpoints from my_o48_ens)')
    args = ap.parse_args()
    models = {"baseline": ("det", None, [])}
    for spec in args.model:
        name, rest = spec.split("=", 1)
        ckpt, _, ov = rest.partition(":")
        ckpt = str(Path(ckpt).resolve())
        models[name] = ("ens", ckpt, [o for o in ov.split(",") if o])
    evaluate(models, args.members)


if __name__ == "__main__":
    main()
