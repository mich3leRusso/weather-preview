"""RL post-training of the o48 Anemoi model (step-wise GRPO with latent-noise sampling).

Sampling from rl/common.py (LatentPolicy) (branch once at step t with spatially correlated latent
noise, deterministic 24 h continuation, group-normalised advantage), but run as a careful
post-training stage so the base model is not damaged:

  * small learning rate (default 2e-6) and float16 autocast, as in the original training
  * only the last `--train-layers` processor layers are trainable (default 2 of 8, ~2.7M of 16.5M
    parameters); encoder, decoder and the first processor layers stay frozen
  * constrained objective instead of a fixed weighted sum:
        maximise storm/rollout reward   subject to   anchor_loss <= (1 + delta) * anchor_loss_ref
    where anchor_ref is the 1-step Anemoi loss of the frozen starting model on the same sample.
    The Lagrange multiplier `lam` grows when the constraint is violated and shrinks otherwise.
  * checkpoints: the model every `--save-every` updates in rl/runs/<name>/model_stepXXXX.pt,
    a resumable state (model + optimiser + lam + rng) in rl/runs/<name>/state.pt,
    and the final model in rl/runs/<name>.pt

Control run: --alpha 0 (no RL term, lam fixed to 1): same data, layers, lr and number of steps.

Run:
    source /path/to/venvs/anemoi312/bin/activate
    python rl/posttrain.py --name pt_grpo_s0 --alpha 1 --seed 0
    python rl/posttrain.py --name pt_control_s0 --alpha 0 --seed 0
    python rl/posttrain.py --name pt_grpo_s0 --resume          (continue an interrupted run)
    python rl/posttrain.py --eval rl/runs/pt_grpo_s0.pt rl/runs/pt_control_s0.pt
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import common as gl  # noqa: E402
from anemoi.training.utils.index_space import IndexSpace  # noqa: E402

gl.AMP = torch.float16
RUNS = gl.ROOT / "rl" / "runs"
DS, N_IN, DEV = gl.DS, gl.N_IN, gl.DEV


def anchor_loss(m, y, batch, t0):
    """The normal Anemoi training loss of a 1-step forecast y from rollout step t0 (the 'anchor')."""
    loss, _, _ = m.compute_loss_metrics(y, m.task.get_targets(batch, rollout_step=t0), rollout_step=t0,
                                        pred_layout=IndexSpace.MODEL_OUTPUT, target_layout=IndexSpace.DATA_FULL)
    return loss


def train(args):
    """GRPO post-training (or the control with --alpha 0). Saves to rl/runs/<name>/ and rl/runs/<name>.pt."""
    assert args.group % 2 == 0, "--group must be even (antithetic noise: each draw is used with + and -)"
    run_dir = RUNS / args.name
    if args.resume and (run_dir / "args.json").exists():  # a resumed run keeps its original settings
        saved = json.load(open(run_dir / "args.json"))
        if saved.get("det_ckpt", str(gl.CKPT)) != str(gl.CKPT):
            raise SystemExit(f"{run_dir} was trained from {saved['det_ckpt']}, not from {gl.CKPT}")
        for k in vars(args):
            if k not in ("resume", "eval", "updates", "save_every") and k in saved:
                setattr(args, k, saved[k])
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    m = gl.build()
    ref = copy.deepcopy(m).eval()  # frozen starting model (copied before the noise hook exists)
    for p in ref.parameters():
        p.requires_grad_(False)

    # only the last --train-layers processor layers are trained
    n_layers = len(m.model.model.processor.proc)
    train_prefixes = tuple(f"model.model.processor.proc.{i}." for i in range(n_layers - args.train_layers, n_layers))
    for name, p in m.named_parameters():
        p.requires_grad_(name.startswith(train_prefixes))
    params = [p for p in m.parameters() if p.requires_grad]
    print(f"trainable: {sum(p.numel() for p in params) / 1e6:.2f}M of "
          f"{sum(p.numel() for p in m.parameters()) / 1e6:.2f}M parameters ({train_prefixes})")

    data = gl.Data(m)
    pol = gl.LatentPolicy(m, args.sigma)
    all_idx, storm_idx = data.train_starts()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    # lam: Lagrange multiplier of the constraint; ratio_ema: smoothed anchor / anchor_ref;
    # loss_scale: manual fp16 loss scaling (halved when a gradient overflows)
    lam, ratio_ema, loss_scale, start_it, log = 1.0, 1.0, 2.0 ** 12, 0, []

    run_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and (run_dir / "state.pt").exists():
        st = torch.load(run_dir / "state.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        lam, ratio_ema, loss_scale, start_it, log = st["lam"], st["ratio_ema"], st["loss_scale"], st["it"] + 1, st["log"]
        rng.bit_generator.state = st["rng"]
        if st.get("sigma_c") is not None:  # same noise scale as before the interruption
            pol.sigma_c = st["sigma_c"].to(gl.DEV)
        torch.set_rng_state(st["torch_rng"])
        torch.cuda.set_rng_state(st["cuda_rng"])
        print(f"resumed from update {start_it}")
    json.dump({**vars(args), "det_ckpt": str(gl.CKPT)}, open(run_dir / "args.json", "w"), indent=1)

    def save(it, final=False):
        """Resumable state + model weights (intermediate, or the final rl/runs/<name>.pt) + training log."""
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "lam": lam, "ratio_ema": ratio_ema,
                    "loss_scale": loss_scale, "it": it, "log": log, "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(), "sigma_c": pol.sigma_c},
                   run_dir / "state.pt")
        torch.save(m.state_dict(), (RUNS / f"{args.name}.pt") if final else (run_dir / f"model_step{it + 1:04d}.pt"))
        json.dump(log, open(run_dir / "log.json", "w"))

    G, H = args.group, args.horizon  # forecasts per group, continuation steps (4 x 6 h = 24 h)
    t_start = time.time()
    for it in range(start_it, args.updates):
        # ---- 1. a 2020 start date (half of the time a stormy one) and a branch step t0 in 0-3
        i0 = int(rng.choice(storm_idx if rng.random() < 0.5 else all_idx))
        t0 = int(rng.integers(0, 4))
        batch = data.batch(i0, t0 + 1 + H)
        x = m.task.get_inputs(batch, data_indices=m.data_indices)
        if pol.sigma_c is None:
            pol.calibrate(m, x)

        m.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=gl.AMP):
            for k in range(t0):  # trunk (current model, no noise)
                _, x = gl.step(m, x, batch, k)
            x_t = {DS: x[DS].clone()}
            anchor_ref = float(anchor_loss(ref, ref({DS: x_t[DS].clone()}), batch, t0))

            # ---- 2. a group of G forecasts: latent noise at step t0, then H deterministic steps
            if args.alpha > 0:
                eps = pol.sample_eps(G)
                pol.eps, pol.mode = eps, "sample"
                bG = {DS: batch[DS].expand(G, *batch[DS].shape[1:])}
                xG = {DS: x_t[DS].expand(G, *x_t[DS].shape[1:]).clone()}
                yG, xG = gl.step(m, xG, bG, t0)
                pol.mode = None
                i_msl = data.ds.name_to_index["msl"]
                tmin = lambda k: (bG[DS][:, N_IN + k, 0, :, i_msl][:, data.storm_box].amin(1)
                                  - data.msl_add) / data.msl_mul / 100.0
                mse = gl.prog_mse(m, yG, bG, t0)
                dmin = (data.msl_hpa(yG[DS], m)[:, data.storm_box].amin(1) - tmin(t0)).abs()
                for k in range(t0 + 1, t0 + 1 + H):
                    yG, xG = gl.step(m, xG, bG, k)
                    mse = mse + gl.prog_mse(m, yG, bG, k)
                    dmin = dmin + (data.msl_hpa(yG[DS], m)[:, data.storm_box].amin(1) - tmin(k)).abs()
                # ---- 3. reward = - (summed MSE) and - (storm-depth error); advantage = reward
                #         standardised within the group (better than the group average -> positive)
                z = lambda r: (r - r.mean()) / (r.std() + 1e-8)
                adv = (z(-mse) + args.storm_weight * z(-dmin)).float()

        # ---- 4. gradient step on the state at t0: lam * anchor gradient + policy gradient. The policy
        #         gradient raises the log-probability of the noise of forecasts with positive advantage
        #         and is rescaled to alpha times the norm of the anchor gradient.
        m.train()
        pol.mode = "capture"
        with torch.autocast("cuda", dtype=gl.AMP):
            y = m(x_t)
        pol.mode = None
        anchor = anchor_loss(m, y, batch, t0)
        g_anchor = torch.autograd.grad(anchor * loss_scale, params, retain_graph=args.alpha > 0, allow_unused=True)
        g_anchor = [None if g is None else g.float() / loss_scale for g in g_anchor]
        grads = [None if g is None else lam * g for g in g_anchor]
        if args.alpha > 0:
            h = pol.h.float()
            h_tilde = h.detach().unsqueeze(0) + pol.sigma_c * eps.reshape(G, -1, eps.shape[-1])
            logp = -(((h_tilde - h.unsqueeze(0)) / pol.sigma_c) ** 2).mean(dim=(1, 2)) / 2
            pg_loss = -(adv * logp).mean()
            g_pg = torch.autograd.grad(pg_loss * loss_scale, params, allow_unused=True)
            g_pg = [None if g is None else g.float() / loss_scale for g in g_pg]
            na = torch.sqrt(sum((g ** 2).sum() for g in g_anchor if g is not None))
            npg = torch.sqrt(sum((g ** 2).sum() for g in g_pg if g is not None))
            scale = args.alpha * na / (npg + 1e-12)
            grads = [a if b is None else (b * scale if a is None else a + b * scale) for a, b in zip(grads, g_pg)]

        finite = all(g is None or torch.isfinite(g).all() for g in grads)
        if finite:
            for p, g in zip(params, grads):
                p.grad = g
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        else:  # fp16 overflow: skip the step and lower the loss scale
            loss_scale /= 2

        # ---- constraint: anchor loss must stay within (1 + delta) of the frozen starting model
        ratio = float(anchor) / max(anchor_ref, 1e-12)
        ratio_ema = 0.9 * ratio_ema + 0.1 * ratio
        if args.alpha > 0:
            lam = float(np.clip(lam * np.exp(args.dual_lr * (ratio_ema - (1 + args.delta))), 0.1, 100.0))

        rec = dict(it=it, t0=t0, date=str(data.dates[i0 + N_IN - 1])[:13], anchor=float(anchor),
                   anchor_ref=anchor_ref, ratio_ema=ratio_ema, lam=lam, skipped=not finite)
        if args.alpha > 0:
            rec.update(mse_spread=float(mse.std()), dmin_mean=float(dmin.mean()), dmin_spread=float(dmin.std()))
        log.append(rec)
        if it % 10 == 0 or it == args.updates - 1:
            el = (time.time() - t_start) / (it - start_it + 1)
            extra = f" |dmin|={rec['dmin_mean']:.1f}±{rec['dmin_spread']:.1f}" if args.alpha > 0 else ""
            print(f"[{it:4d}] {rec['date']} t0={t0} anchor={rec['anchor']:.4f} ref={anchor_ref:.4f} "
                  f"ratio_ema={ratio_ema:.3f} lam={lam:.2f}{extra}{' SKIP' if not finite else ''} ({el:.1f}s/it)",
                  flush=True)
        if (it + 1) % args.save_every == 0 and it + 1 < args.updates:
            save(it)

    save(args.updates - 1, final=True)
    print("saved", RUNS / f"{args.name}.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pt_grpo", help="run name: rl/runs/<name>/")
    ap.add_argument("--alpha", type=float, default=1.0, help="RL gradient norm relative to the anchor; 0 = control")
    ap.add_argument("--updates", type=int, default=300, help="number of updates")
    ap.add_argument("--group", type=int, default=8, help="forecasts per group (G, even)")
    ap.add_argument("--horizon", type=int, default=4, help="6 h steps after the branch (H)")
    ap.add_argument("--sigma", type=float, default=2.0, help="latent noise std, relative to the latent std of each channel")
    ap.add_argument("--storm-weight", type=float, default=1.0, help="weight of the storm-depth reward vs the MSE reward")
    ap.add_argument("--lr", type=float, default=2e-6, help="learning rate")
    ap.add_argument("--train-layers", type=int, default=2, help="trainable processor layers (the last ones)")
    ap.add_argument("--delta", type=float, default=0.005, help="allowed relative increase of the 1-step loss")
    ap.add_argument("--dual-lr", type=float, default=5.0, help="step size of the Lagrange multiplier")
    ap.add_argument("--save-every", type=int, default=50, help="updates between intermediate checkpoints")
    ap.add_argument("--seed", type=int, default=0, help="random seed (dates, noise)")
    ap.add_argument("--resume", action="store_true", help="continue from rl/runs/<name>/state.pt with the settings saved in args.json")
    ap.add_argument("--eval", nargs="*", help="evaluate these .pt files and the baseline -> rl/eval.json")
    args = ap.parse_args()
    if args.eval is not None:
        gl.evaluate([str(Path(p).resolve()) for p in args.eval])
    else:
        train(args)


if __name__ == "__main__":
    main()
