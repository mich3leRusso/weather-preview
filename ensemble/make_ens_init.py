"""Warm-start checkpoint for the CRPS ensemble (configs/anemoi312/my_o48_ens.yaml).

The ensemble model gets one extra input channel (the forecast-step conditioning), so the first layer of
the encoder embedding has 95 instead of 94 input columns. This copies the deterministic checkpoint and
appends a zero column to that weight: the ensemble starts as an exact copy of the deterministic model.

    python ensemble/make_ens_init.py checkpoint/<deterministic_run>/last.ckpt checkpoint/ens_init/last.ckpt
"""

import sys
from pathlib import Path

import torch

KEY = "model.model.encoder.data.emb_nodes_src.mlp.0.weight"


def main(src: str, dst: str) -> None:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    w = ckpt["state_dict"][KEY]
    ckpt["state_dict"][KEY] = torch.cat([w, torch.zeros(w.shape[0], 1, dtype=w.dtype)], dim=1)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, dst)
    print(f"{KEY}: {tuple(w.shape)} -> {tuple(ckpt['state_dict'][KEY].shape)}, saved {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
