"""Dump msl fields [hPa] of the 8-member CRPS ensemble and the deterministic model for Barra and Ida,
for the ensemble slides (plots/make_ens_figures.py). Output: plots/slides/ens_storms.npz

    python plots/dump_ens_storms.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]  # repository root
sys.path.insert(0, str(ROOT / "rl"))
sys.path.insert(0, str(ROOT / "ensemble"))
import eval_ens as ee  # noqa: E402
import common as gl  # noqa: E402
from ens_config import ENS_CKPT, ENS_OVERRIDES  # noqa: E402

DS, N_IN = gl.DS, gl.N_IN
STORMS = {"barra": ("2021-12-06T00", 8), "ida": ("2021-08-27T00", 12)}


def run(m, members, ens, out, tag):
    """msl forecasts [hPa] of model m for both storms into out[<storm>_<tag>] (and ERA5 once, with the deterministic run)."""
    data = gl.Data(m)
    di = m.data_indices[DS]
    j = di.model.output.name_to_index["msl"]
    i_msl = data.ds.name_to_index["msl"]
    torch.manual_seed(0)
    for storm, (init, K) in STORMS.items():
        i0 = int(np.where(data.dates == np.datetime64(init))[0][0]) - (N_IN - 1)
        b = data.batch(i0, K)
        ys = ee.Runner(m, members, ens).rollout(b, K)
        out[f"{storm}_{tag}"] = np.stack([((y[..., j] - data.msl_add) / data.msl_mul / 100.0).cpu().numpy() for y in ys])
        if tag == "det":
            out[f"{storm}_era5"] = np.stack([((b[DS][0, N_IN + k, 0, :, i_msl] - data.msl_add) / data.msl_mul / 100.0)
                                             .float().cpu().numpy() for k in range(K)])
    out["lat"], out["lon"] = data.lat, data.lon


def main():
    out = {}
    run(gl.build(None).eval(), 1, False, out, "det")
    torch.cuda.empty_cache()
    run(ee.build_ens(str(ENS_CKPT), ENS_OVERRIDES), 8, True, out, "ens")
    np.savez_compressed(ROOT / "plots" / "slides" / "ens_storms.npz", **out)
    print({k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
