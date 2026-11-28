"""Shared code for the RL post-training (rl/posttrain.py) and the ensemble evaluation (ensemble/eval_ens.py).

  build()        the deterministic o48 model (configs/anemoi312/my_o48_best.yaml) with the trained weights
  Data           batches straight from the zarr, storm boxes, msl normalisation
  LatentPolicy   Gaussian noise on the processor output (the latent state on the mesh nodes), used by
                 GRPO to sample a group of slightly different forecasts from the same state
  step, prog_mse one forecast step and the normalised MSE over the prognostic variables
  evaluate()     40 validation starts (Jan-Jun 2021, 48 h) + Storm Barra and Hurricane Ida -> rl/eval.json
"""

import json
import os
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("ANEMOI_BASE_SEED", "10000")
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from anemoi.datasets import open_dataset  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

from anemoi.training.train.train import AnemoiTrainer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]  # repository root
CFG_DIR = ROOT / "configs" / "anemoi312"
CKPT = Path(os.environ.get("DET_CKPT") or ROOT / "checkpoint/c817f7ef7dc148a9808072a4e61ce80f/last.ckpt").resolve()
ZARR = ROOT / "era5-o48-2020-2021-6h-v1.zarr"
DEV = "cuda"
DS = "data"
N_IN = 2  # input steps (-6h, 0h)
MAX_STEPS = 12
AMP = torch.bfloat16  # autocast dtype; posttrain.py switches it to float16 (as in the original training)
STORM_BOX = (-80, 40, 30, 75)  # lon_min, lon_max, lat_min, lat_max: N Atlantic + Europe
EVAL_BOXES = {"barra": (-22, 8, 44, 64), "ida": (-100, -75, 18, 38)}


# ----------------------------------------------------------------------------- setup
def build(weights: Path | None = None):
    """The deterministic model with the DET_CKPT weights, optionally overwritten by a post-trained state dict."""
    os.chdir(CFG_DIR)
    with initialize_config_dir(config_dir=str(CFG_DIR), version_base=None):
        cfg = compose("my_o48_best", overrides=[
            "task.rollout.start=1", f"task.rollout.maximum={MAX_STEPS}",
            "diagnostics.log.mlflow.enabled=False"])
    m = AnemoiTrainer(cfg).model
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
    m.load_state_dict(sd)
    if weights is not None:
        m.load_state_dict(torch.load(weights, map_location="cpu"))
    m = m.to(DEV)
    m._prepare_loss_scalers()
    return m


class Data:
    """Batches straight from the zarr: (1, N_IN+K, 1, grid, vars), raw units, dataset order."""

    def __init__(self, m):
        self.ds = open_dataset(ZARR)
        di = m.data_indices[DS]
        assert list(self.ds.variables) == list(di.data.input.name_to_index.keys())
        self.dates = self.ds.dates
        lat, lon = self.ds.latitudes, (self.ds.longitudes + 180) % 360 - 180
        self.lat, self.lon = lat, lon
        self.box = lambda b: torch.tensor((lon >= b[0]) & (lon <= b[1]) & (lat >= b[2]) & (lat <= b[3]), device=DEV)
        self.storm_box = self.box(STORM_BOX)
        i_msl = self.ds.name_to_index["msl"]
        self.msl_raw = self.ds.data[:, i_msl, 0, :] / 100.0  # hPa, all times (2924 x 10944)
        norm = m.model.pre_processors[DS].processors["normalizer"]
        self.msl_mul = float(norm._norm_mul[i_msl])
        self.msl_add = float(norm._norm_add[i_msl])
        self.m = m

    def batch(self, i0: int, k: int) -> dict:
        """Normalised batch of N_IN input times starting at index i0, plus k target times."""
        x = torch.from_numpy(np.asarray(self.ds[i0:i0 + N_IN + k])).float()  # (T, V, E, G)
        x = x.permute(0, 2, 3, 1).unsqueeze(0).contiguous().to(DEV)  # (1, T, E, G, V)
        raw_msl = x[0, :, 0, :, self.ds.name_to_index["msl"]].clone() / 100.0
        b = self.m._normalize_batch({DS: x})
        # check the msl de-normalisation we use for rewards
        back = (b[DS][0, :, 0, :, self.ds.name_to_index["msl"]] - self.msl_add) / self.msl_mul / 100.0
        assert torch.allclose(back, raw_msl, atol=0.05), "msl de-normalisation mismatch"
        return b

    def msl_hpa(self, y_model_out: torch.Tensor, m) -> torch.Tensor:
        """Mean sea-level pressure in hPa from a normalised model output, shape (B, grid)."""
        j = m.data_indices[DS].model.output.name_to_index["msl"]
        return (y_model_out[:, 0, 0, :, j] - self.msl_add) / self.msl_mul / 100.0  # (B, grid)

    def train_starts(self) -> tuple[np.ndarray, np.ndarray]:
        """Valid 2020 start indices, and the subset with a storm (min msl < 980 hPa in STORM_BOX)."""
        last = int(np.where(self.dates < np.datetime64("2021-01-01"))[0][-1])
        idx = np.arange(0, last - (N_IN + 8) + 1)
        box = self.storm_box.cpu().numpy()
        depth = self.msl_raw[idx + N_IN - 1][:, box].min(axis=1)
        return idx, idx[depth < 980.0]


# ----------------------------------------------------------------------------- latent noise hook
class LatentPolicy:
    """Forward hook on the processor: adds sigma_c * eps (sample mode) or records h (capture mode)."""

    def __init__(self, m, sigma_rel: float, smooth_passes: int = 6, k: int = 7):
        self.mode, self.eps, self.h = None, None, None
        self.sigma_rel = sigma_rel
        self.sigma_c = None  # per-channel noise scale, set by calibrate()
        m.model.model.processor.register_forward_hook(self._hook)
        # k nearest mesh neighbours (~ 1 mesh spacing, ~250 km) for smoothing the noise
        from scipy.spatial import cKDTree
        g = torch.load(ROOT / "graphs" / "first_graph_o48.pt", weights_only=False, map_location="cpu")
        lat, lon = g["hidden"].x[:, 0].numpy(), g["hidden"].x[:, 1].numpy()
        xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
        _, nbr = cKDTree(xyz).query(xyz, k=k)  # includes the node itself
        self.nbr = torch.from_numpy(nbr).to(DEV)
        self.smooth_passes = smooth_passes
        self.n_nodes = len(lat)

    def sample_eps(self, n: int, antithetic: bool = True) -> torch.Tensor:
        """Spatially correlated unit-variance noise on the mesh, shape (n * nodes, C).

        White noise smoothed by repeated neighbour averaging: correlation length
        ~ sqrt(passes) mesh spacings (~600 km for 6 passes), i.e. synoptic-scale perturbations."""
        C = self.sigma_c.shape[1]
        n_draw = n // 2 if antithetic else n
        out = []
        for _ in range(n_draw):
            e = torch.randn(self.n_nodes, C, device=DEV)
            for _ in range(self.smooth_passes):
                e = e[self.nbr].mean(1)
            out.append(e / e.std(dim=0, keepdim=True))
        e = torch.stack(out)
        if antithetic:
            e = torch.cat([e, -e])
        return e.reshape(n * self.n_nodes, C)

    def _hook(self, _mod, _inp, out):
        # capture: keep the latent (with grad) for the policy gradient; sample: add the noise;
        # stats: keep a detached copy for calibrate()
        if self.mode == "capture":
            self.h = out
        elif self.mode == "sample":
            return out + (self.sigma_c * self.eps).to(out.dtype)
        elif self.mode == "stats":
            self.h = out.detach()
        return None

    def calibrate(self, m, x):
        """Set the per-channel noise scale to sigma_rel x the std of the latent state on one batch."""
        self.mode = "stats"
        with torch.no_grad(), torch.autocast("cuda", dtype=AMP):
            m(x)
        self.sigma_c = self.sigma_rel * self.h.float().std(dim=0, keepdim=True)  # (1, C)
        self.mode = None


def step(m, x, batch, k):
    """One 6 h forecast step: prediction y and the next input (prediction appended, forcings from batch)."""
    y = m(x)
    x = m.task.advance_input(x, y, batch, rollout_step=k, data_indices=m.data_indices,
                             output_mask=m.output_mask, grid_shard_slice=m.grid_shard_slice)
    return y, x


def prog_mse(m, y, batch, k) -> torch.Tensor:
    """Per-sample normalised MSE over prognostic variables, vs ERA5 at rollout step k."""
    di = m.data_indices[DS]
    t = batch[DS][:, N_IN + k]  # (B, E, G, V)
    p = y[DS][:, 0][..., di.model.output.prognostic]
    t = t[..., di.data.output.prognostic]
    return ((p.float() - t.float()) ** 2).mean(dim=(1, 2, 3))


# ----------------------------------------------------------------------------- evaluation
def evaluate(paths: list[str]):
    """Deterministic 8-step rollouts from 40 validation starts (Jan-Jun 2021) + Barra (8 steps) + Ida (12).

    Same starts, boxes and aggregation as ensemble/eval_ens.py (msl RMSE = sqrt of the mean over starts
    of the squared error), so the two result files can be compared directly."""
    results = {}
    for name, w in [("baseline", None)] + [(Path(p).stem, Path(p)) for p in paths]:
        m = build(w)
        m.eval()
        data = Data(m)
        d = data.dates
        val = np.where((d >= np.datetime64("2021-01-01")) & (d <= np.datetime64("2021-06-25")))[0]
        starts = val[:: max(1, len(val) // 40)][:40] - (N_IN - 1)
        K = 8
        mse = np.zeros(K)
        msl_rmse = np.zeros(K)
        dmin = np.zeros(K)
        for i0 in starts:
            b = data.batch(int(i0), K)
            x = m.task.get_inputs(b, data_indices=m.data_indices)
            with torch.autocast("cuda", dtype=AMP):
                for k in range(K):
                    y, x = step(m, x, b, k)
                    mse[k] += float(prog_mse(m, y, b, k)[0])
                    p = data.msl_hpa(y[DS], m)[0]
                    t = (b[DS][0, N_IN + k, 0, :, data.ds.name_to_index["msl"]] - data.msl_add) / data.msl_mul / 100
                    msl_rmse[k] += float(((p - t) ** 2).mean())  # squared error; RMSE taken after the mean
                    dmin[k] += float((p[data.storm_box].min() - t[data.storm_box].min()).abs())
        n = len(starts)
        res = {"val_mse": (mse / n).tolist(), "val_msl_rmse": np.sqrt(msl_rmse / n).tolist(),
               "val_dmin": (dmin / n).tolist()}
        for storm, init, K in [("barra", "2021-12-06T00", 8), ("ida", "2021-08-27T00", 12)]:
            i0 = int(np.where(d == np.datetime64(init))[0][0]) - (N_IN - 1)
            b = data.batch(i0, K)
            x = m.task.get_inputs(b, data_indices=m.data_indices)
            box = data.box(EVAL_BOXES[storm])
            rm, mins, tmins = [], [], []
            with torch.autocast("cuda", dtype=AMP):
                for k in range(K):
                    y, x = step(m, x, b, k)
                    p = data.msl_hpa(y[DS], m)[0]
                    t = (b[DS][0, N_IN + k, 0, :, data.ds.name_to_index["msl"]] - data.msl_add) / data.msl_mul / 100
                    rm.append(float(((p - t)[box] ** 2).mean().sqrt()))
                    mins.append(float(p[box].min()))
                    tmins.append(float(t[box].min()))
            res[storm] = {"rmse": rm, "min": mins, "era5_min": tmins}
        results[name] = res
        del m
        torch.cuda.empty_cache()
    json.dump(results, open(ROOT / "rl" / "eval.json", "w"), indent=1)
    names = list(results)
    print("\nValidation (40 starts, Jan-Jun 2021), mean over starts")
    print("lead  " + "".join(f"{n:>26}" for n in names))
    print("      " + "".join(f"{'mse   msl_rmse  |dmin|':>26}" for _ in names))
    for k in range(8):
        print(f"+{6 * (k + 1):2d}h " + "".join(
            f"{results[n]['val_mse'][k]:10.4f}{results[n]['val_msl_rmse'][k]:8.2f}{results[n]['val_dmin'][k]:8.2f}"
            for n in names))
    for storm in ("barra", "ida"):
        print(f"\n{storm}: msl RMSE in window [hPa] / min msl [hPa] (ERA5 in last column)")
        K = len(results[names[0]][storm]["rmse"])
        for k in range(K):
            print(f"+{6 * (k + 1):2d}h " + "".join(
                f"{results[n][storm]['rmse'][k]:8.2f}/{results[n][storm]['min'][k]:7.1f}" for n in names)
                  + f"   {results[names[0]][storm]['era5_min'][k]:7.1f}")
