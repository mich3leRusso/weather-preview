"""Sparse projection matrix (hidden nodes x coarse noise nodes) for spatially correlated noise.

Noise is drawn i.i.d. on N_c roughly uniform points (Fibonacci sphere) and spread to the 10242
hidden-mesh nodes with Gaussian weights exp(-d^2 / 2L^2) over the k nearest coarse points
(rows normalised to unit L2 norm, so every hidden node keeps unit noise variance).
The coarse spacing is set to ~L, so L is the only parameter (correlation length in km).

    python ensemble/make_noise_matrix.py 600      -> graphs/noise_L600.npz
"""

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.spatial import cKDTree

R = 6371.0
ROOT = Path(__file__).resolve().parents[1]


def xyz(lat, lon):
    """Unit-sphere Cartesian coordinates from latitude and longitude in radians."""
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def build(L_km: float, k: int = 16) -> Path:
    """Build and save the projection matrix for correlation length L_km (k nearest coarse points per node)."""
    g = torch.load(ROOT / "graphs/first_graph_o48.pt", weights_only=False)
    ll = g["hidden"].x.cpu().numpy()  # (lat, lon) in radians
    h = xyz(ll[:, 0], ll[:, 1])
    n_c = int(round(4 * np.pi * R ** 2 / L_km ** 2))  # one coarse point per L x L cell
    i = np.arange(n_c) + 0.5
    lat_c, lon_c = np.arcsin(1 - 2 * i / n_c), np.pi * (1 + 5 ** 0.5) * i
    c = xyz(lat_c, lon_c)
    d, j = cKDTree(c).query(h, k=min(k, n_c))
    d = 2 * R * np.arcsin(np.clip(d / 2, 0, 1))  # chord -> great-circle km
    w = np.exp(-0.5 * (d / L_km) ** 2)
    w /= np.sqrt((w ** 2).sum(1, keepdims=True))
    m = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(len(h)), j.shape[1]), j.ravel())), shape=(len(h), n_c))
    out = ROOT / f"graphs/noise_L{int(L_km)}.npz"
    sp.save_npz(out, m)
    print(f"L={L_km} km: {n_c} coarse nodes -> {out}")
    return out


if __name__ == "__main__":
    for L in sys.argv[1:] or ["600"]:
        build(float(L))
