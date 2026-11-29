"""Train the JEPA world model from pixels.

    python -m brain.train --memory none --out checkpoints/wm_none.pt

Samples windows of ``L`` steps (plus one history frame before the window) from
``data/train.npz``, optimises next-latent MSE + a short rollout term + SIGReg
(+ ``--w-content`` times the per-cell mean-colour content term, DECISIONS D9), and
writes the final checkpoint and ``results/train_<memory>.json`` (loss curves,
wall-clock, parameter count, config, peak memory).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time

import numpy as np

from brain.device import get_device  # sets OMP / MPS-fallback env vars before torch import

import torch  # noqa: E402

from brain.encoder import Z_DIM  # noqa: E402
from brain.memory import batched_episodic_tokens, build_memory, episodic_slots, last_visit_table  # noqa: E402
from brain.world_model import WorldModel  # noqa: E402


DEFAULT_STEPS = {"none": 6000, "episodic": 3800}


def load_split(path: str, device: torch.device, memory: str = "none") -> dict:
    d = np.load(path)
    out = {
        "obs": torch.from_numpy(d["obs"]).to(device),                         # uint8
        "actions": torch.from_numpy(d["actions"].astype(np.int64)).to(device),
        "agent_pos": torch.from_numpy(d["agent_pos"].astype(np.int64)).to(device),  # oracle pose (M3)
    }
    if memory == "episodic":
        # Built from the oracle pose only (the one piece of ground truth the brain may use).
        out["last_visit"] = last_visit_table(out["agent_pos"])                # [N, T+1, G*G] int16
    return out


def window_memory(z_ep: torch.Tensor, lv: torch.Tensor, pos: torch.Tensor, s: torch.Tensor, L: int,
                  rollout_k: int):
    """Episodic-memory reads for one batch of windows (see ``WorldModel.sequence_loss``).

    Window frame ``f_k`` is episode step ``s - 1 + k``. Teacher-forced position i
    predicts ``f_{i+2}`` from now = episode step ``t = s + i``: memory holds the
    frames ``<= t`` and is read at the true pose of step t. The rollout from
    ``f_j`` (j = 1..S) has its last real frame at episode step ``t0 = s - 1 + j``;
    its imagined step k predicts ``f_{j+2+k}`` from imagined "now" at episode step
    ``t = s + j + k``: memory is frozen at ``t0`` (no later frame), read at the
    *true* pose of step t (oracle pose during training), age measured from t.

    Args:
        z_ep: ``[B, T+1, D]`` no-grad latents of each window's whole episode.
        lv: ``[B, T+1, G*G]`` last-visit tables of those episodes.
        pos: ``[B, T+1, 2]`` poses.
        s: ``[B]`` window starts.
    Returns:
        (tokens ``[B, L, 13, Dm]``, mask ``[B, L, 13]``,
         roll tokens ``[B, S, K-1, 13, Dm]``, roll mask ``[B, S, K-1, 13]``)
    """
    B = z_ep.shape[0]
    dev = z_ep.device
    b = torch.arange(B, device=dev)
    t = s[:, None] + torch.arange(L, device=dev)[None]                        # [B, L]
    eb = b[:, None].expand_as(t)
    tok, mask = batched_episodic_tokens(z_ep, lv, eb, t, pos[eb, t], t)
    K = rollout_k
    S = L - K + 1
    if K < 2 or S < 1:
        return tok, mask, None, None
    j = torch.arange(1, S + 1, device=dev)
    k = torch.arange(K - 1, device=dev)
    t0 = (s[:, None, None] - 1 + j[None, :, None]).expand(B, S, K - 1)
    tq = s[:, None, None] + j[None, :, None] + k[None, None, :]                # [B, S, K-1]
    eb3 = b[:, None, None].expand_as(tq)
    rtok, rmask = batched_episodic_tokens(z_ep, lv, eb3, t0, pos[eb3, tq], tq)
    return tok, mask, rtok, rmask


def window_slot_frames(lv: torch.Tensor, pos: torch.Tensor, s: torch.Tensor, L: int, rollout_k: int) -> torch.Tensor:
    """``[B, T+1]`` bool: the frames any memory read of these windows refers to
    (same queries as :func:`window_memory`). Only these need encoding."""
    B, Tp1 = lv.shape[:2]
    dev = lv.device
    b = torch.arange(B, device=dev)
    t = s[:, None] + torch.arange(L, device=dev)[None]
    eb = b[:, None].expand_as(t)
    need = torch.zeros(B, Tp1 + 1, dtype=torch.bool, device=dev)       # last column absorbs empty slots
    e1, st1, _ = episodic_slots(lv, eb, t, pos[eb, t])
    need[e1.reshape(-1), st1.reshape(-1).clamp(min=-1) % (Tp1 + 1)] = True
    K = rollout_k
    S = L - K + 1
    if K >= 2 and S >= 1:
        j = torch.arange(1, S + 1, device=dev)
        k = torch.arange(K - 1, device=dev)
        t0 = (s[:, None, None] - 1 + j[None, :, None]).expand(B, S, K - 1)
        tq = s[:, None, None] + j[None, :, None] + k[None, None, :]
        eb3 = b[:, None, None].expand_as(tq)
        e2, st2, _ = episodic_slots(lv, eb3, t0, pos[eb3, tq])
        need[e2.reshape(-1), st2.reshape(-1) % (Tp1 + 1)] = True
    return need[:, :Tp1]


def episode_memory(z_ep: torch.Tensor, lv: torch.Tensor, pos: torch.Tensor):
    """Teacher-forced episodic reads along whole episodes: entry t (0..T-1) reads
    the frames ``<= t`` at the pose of step t. Returns ``[B, T, 13, Dm]``, ``[B, T, 13]``."""
    B, Tp1 = z_ep.shape[:2]
    dev = z_ep.device
    t = torch.arange(Tp1 - 1, device=dev)[None].expand(B, -1)
    eb = torch.arange(B, device=dev)[:, None].expand_as(t)
    return batched_episodic_tokens(z_ep, lv, eb, t, pos[eb, t], t)


def sample_windows(data: dict, B: int, L: int, gen: torch.Generator, return_index: bool = False):
    """Return obs ``[B, L+2, ...]``, actions ``[B, L+1]``, prev_valid ``[B]``
    (and the episode indices and window starts when ``return_index``).

    Window frames are ``s .. s+L`` with ``s`` uniform in ``[0, T-L]``; frame 0 of the
    returned block is ``s-1`` (history only), clamped to 0 and flagged invalid when
    ``s == 0``.
    """
    N, Tp1 = data["obs"].shape[:2]
    T = Tp1 - 1
    dev = data["obs"].device
    ep = torch.randint(0, N, (B,), generator=gen).to(dev)
    s = torch.randint(0, T - L + 1, (B,), generator=gen).to(dev)
    idx = (s - 1)[:, None] + torch.arange(L + 2, device=dev)[None]          # [B, L+2]
    prev_valid = s > 0
    idx = idx.clamp(min=0)
    obs = data["obs"][ep[:, None], idx]
    # actions[:, j] is taken at frame idx[:, j]; the last frame needs none.
    act = data["actions"][ep[:, None], idx[:, :L + 1]]
    if return_index:
        return obs, act, prev_valid, ep, s
    return obs, act, prev_valid


@torch.no_grad()
def evaluate(model: WorldModel, data: dict, B: int = 16) -> dict:
    """Teacher-forced one-step MSE vs copy-last on whole episodes (H = 2)."""
    model.eval()
    N = data["obs"].shape[0]
    se_model = se_copy = n = 0.0
    zs = []
    for i in range(0, N, B):
        obs = data["obs"][i:i + B]
        act = data["actions"][i:i + B]
        z = model.encode(obs)                                                # [b, T+1, D]
        b, Tp1, D = z.shape
        T = Tp1 - 1
        mem = mm = None
        if "last_visit" in data:
            mem, mm = episode_memory(z, data["last_visit"][i:i + B], data["agent_pos"][i:i + B])
        pred = model.predict_episodes(z, act, mem, mm)
        se_model += (pred - z[:, 1:]).pow(2).mean(-1).sum().item()
        se_copy += (z[:, :T] - z[:, 1:]).pow(2).mean(-1).sum().item()
        n += b * T
        zs.append(z.reshape(-1, D))
    z = torch.cat(zs)
    std = z.std(0)
    cov = torch.cov(z.T.float().cpu())
    ev = torch.linalg.eigvalsh(cov).clamp(min=0)
    model.train()
    return {"mse_model": se_model / n, "mse_copy_last": se_copy / n,
            "z_std_min": std.min().item(), "z_std_median": std.median().item(),
            "eff_rank": (ev.sum() ** 2 / (ev ** 2).sum()).item()}


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3   # bytes on macOS, KB on Linux


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--memory", default="none")
    ap.add_argument("--out", default="checkpoints/wm_none.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--steps", type=int, default=None,
                    help="default: 6000 for --memory none; 3800 for episodic, which costs ~0.19 s/step vs ~0.087 "
                         "on an M1 Air (13 memory tokens per predictor call), so 6000 steps would break the "
                         "15-minute budget (M3 report). The LR schedule spans whatever step count is used.")
    ap.add_argument("--batch", type=int, default=64, help="windows per step (frames = batch*(L+2))")
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--sigreg-lambda", type=float, default=0.1)
    ap.add_argument("--n-proj", type=int, default=256)
    ap.add_argument("--rollout-k", type=int, default=3)
    ap.add_argument("--w-roll", type=float, default=0.5)
    # Tuned in M2b (see the M2b report): at z=48, w=1/10 left content out of z and
    # no weight passed both the content and position bars; z=64 with w=200 and a
    # one-hidden-layer head passes all of them (w=300 pushed position over its bar).
    ap.add_argument("--w-content", type=float, default=200.0,
                    help="weight of the content term (D9); 0 builds no content head = pure JEPA recipe")
    ap.add_argument("--content-head", default="mlp", choices=["linear", "mlp"])
    ap.add_argument("--z-dim", type=int, default=Z_DIM, help="latent size (CLAUDE.md allows 32-64)")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--max-minutes", type=float, default=13.0, help="hard wall-clock guard")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--results", default=None,
                    help="default results/train_<memory>.json, or results/train_<prefix name><memory>.json with "
                         "--data-prefix (e.g. results/train_light_episodic.json)")
    ap.add_argument("--data-prefix", default=None,
                    help="M6: read <prefix>train.npz / <prefix>val.npz instead of <data>/train.npz, val.npz "
                         "(e.g. data/light_)")
    args = ap.parse_args(argv)

    build_memory(args.memory)   # raises NotImplementedError for memories not built yet
    if args.steps is None:
        args.steps = DEFAULT_STEPS.get(args.memory, 6000)
    if args.memory not in ("none", "episodic"):
        raise NotImplementedError(f"training with memory {args.memory!r} is not wired up")
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    device = get_device(args.device)
    t_start = time.time()

    prefix = args.data_prefix if args.data_prefix is not None else os.path.join(args.data, "")
    train = load_split(f"{prefix}train.npz", device, args.memory)
    val = load_split(f"{prefix}val.npz", device, args.memory)
    print(f"device={device} train={tuple(train['obs'].shape)} val={tuple(val['obs'].shape)} "
          f"(load {time.time() - t_start:.1f}s)")

    model = WorldModel(z_dim=args.z_dim, memory=args.memory,
                       content_head=args.content_head if args.w_content > 0 else None).to(device)
    n_params = model.n_params()
    print(f"params: total={n_params:,} encoder={sum(p.numel() for p in model.encoder.parameters()):,} "
          f"predictor={sum(p.numel() for p in model.predictor.parameters()):,} "
          f"content_head={0 if model.content is None else sum(p.numel() for p in model.content.parameters()):,}")
    assert args.batch <= 256

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        p = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

    curves = {"step": [], "loss": [], "pred": [], "roll": [], "sigreg": [], "content": [], "lr": [], "time_s": []}
    evals = []
    acc = {"loss": 0.0, "pred": 0.0, "roll": 0.0, "sigreg": 0.0, "content": 0.0}
    n_acc = 0
    t_train = time.time()
    step = 0
    stopped_early = False
    mem_time = 0.0      # wall-clock spent building memory reads (async on MPS: a lower bound)
    n_mem_frames = 0    # frames encoded (no grad) for memory
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        obs, act, pv, ep, s0 = sample_windows(train, args.batch, args.L, gen, return_index=True)
        mem_kw = {}
        if args.memory == "episodic":
            # Memory needs frames from the episode start. Encode, without gradient
            # (stored latents are detached anyway) and with the current encoder (so
            # memory is never stale), exactly the frames some memory slot of these
            # windows refers to; the rest of z_ep stays zero and is never read.
            t_mem0 = time.time()
            lv_b, pos_b = train["last_visit"][ep], train["agent_pos"][ep]
            need = window_slot_frames(lv_b, pos_b, s0, args.L, args.rollout_k)
            nb, nt = need.nonzero(as_tuple=True)
            n = int(nb.numel())
            n_pad = -(-n // 256) * 256 - n        # fixed-size buckets: MPS re-plans kernels for every new shape
            with torch.no_grad():
                z_ep = torch.zeros(args.batch, need.shape[1], model.config["z_dim"], device=device)
                fb = torch.cat([nb, nb.new_zeros(n_pad)])
                ft = torch.cat([nt, nt.new_zeros(n_pad)])
                z_ep[nb, nt] = model.encode(train["obs"][ep[fb], ft])[:n]
            n_mem_frames += n
            tok, msk, rtok, rmsk = window_memory(z_ep, lv_b, pos_b, s0, args.L, args.rollout_k)
            mem_kw = dict(mem_tokens=tok, mem_mask=msk, roll_mem_tokens=rtok, roll_mem_mask=rmsk)
            mem_time += time.time() - t_mem0
        out = model.sequence_loss(obs, act, pv, rollout_k=args.rollout_k, w_roll=args.w_roll,
                                  sigreg_lambda=args.sigreg_lambda, n_proj=args.n_proj,
                                  w_content=args.w_content, **mem_kw)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for k in acc:
            acc[k] += float(out[k].detach())
        n_acc += 1
        if (step + 1) % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t_train
            for k in acc:
                curves[k].append(acc[k] / n_acc)
            curves["step"].append(step + 1)
            curves["lr"].append(lr_at(step))
            curves["time_s"].append(el)
            print(f"step {step + 1:5d}  loss {acc['loss'] / n_acc:.4f}  pred {acc['pred'] / n_acc:.4f}  "
                  f"roll {acc['roll'] / n_acc:.4f}  sigreg {acc['sigreg'] / n_acc:.3f}  "
                  f"content {acc['content'] / n_acc:.4f}  "
                  f"lr {lr_at(step):.2e}  {el:6.1f}s", flush=True)
            acc = {k: 0.0 for k in acc}
            n_acc = 0
            if not math.isfinite(curves["loss"][-1]):
                raise RuntimeError("non-finite loss")
        if (step + 1) % args.eval_every == 0:
            ev = evaluate(model, val)
            ev["step"] = step + 1
            evals.append(ev)
            print(f"  [val] mse_model {ev['mse_model']:.4f}  copy_last {ev['mse_copy_last']:.4f}  "
                  f"z_std min/med {ev['z_std_min']:.3f}/{ev['z_std_median']:.3f}  eff_rank {ev['eff_rank']:.1f}",
                  flush=True)
        if (time.time() - t_start) / 60 > args.max_minutes:
            print(f"wall-clock guard hit at step {step + 1}; stopping")
            stopped_early = True
            break

    train_s = time.time() - t_train
    final = evaluate(model, val)
    final["step"] = step + 1
    total_s = time.time() - t_start
    mps_mb = None
    if device.type == "mps":
        mps_mb = torch.mps.driver_allocated_memory() / 1e6
    print(f"[final val] mse_model {final['mse_model']:.4f}  copy_last {final['mse_copy_last']:.4f}  "
          f"z_std min/med {final['z_std_min']:.3f}/{final['z_std_median']:.3f}  eff_rank {final['eff_rank']:.1f}")
    print(f"train time {train_s / 60:.2f} min, total wall-clock {total_s / 60:.2f} min, "
          f"peak RSS {peak_rss_mb():.0f} MB, MPS driver alloc {mps_mb if mps_mb is None else round(mps_mb)} MB")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save(args.out, extra={"train_args": vars(args)})
    tag = "" if args.data_prefix is None else os.path.basename(args.data_prefix)
    res_path = args.results or os.path.join("results", f"train_{tag}{args.memory}.json")
    os.makedirs(os.path.dirname(res_path) or ".", exist_ok=True)
    with open(res_path, "w") as f:
        json.dump({
            "memory": args.memory, "params": n_params, "device": str(device),
            "train_minutes": train_s / 60, "total_minutes": total_s / 60,
            "steps_done": step + 1, "stopped_early": stopped_early,
            "memory_read_seconds_lower_bound": mem_time,
            "memory_frames_encoded_per_step": n_mem_frames / max(1, step + 1),
            "peak_rss_mb": peak_rss_mb(), "mps_driver_alloc_mb": mps_mb,
            "anti_collapse": "sigreg", "config": vars(args), "model_config": model.config,
            "curves": curves, "val_evals": evals, "final_val": final,
        }, f, indent=1)
    print(f"saved {args.out} and {res_path}")


if __name__ == "__main__":
    main()
