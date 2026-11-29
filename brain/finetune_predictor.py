"""M6b: fine-tune only the predictor of the light model on cached, frozen latents.

    python -m brain.finetune_predictor
        -> checkpoints/wm_light_episodic_ft.pt   (gitignored)
           results/finetune_light.json            (curve, data check, wall clock)
           scratch/light_latents.npz              (latent cache, gitignored)

Question (plans/m6b-predictor-finetune.md): M6's predictor does not move the light
although the light's next cell is decodable from its own inputs. Was it
under-trained (training stopped at step 3088 of 3800 and was still improving), or
is it a limit of the objective / data / architecture?

What this does, all fixed before the run:

1. Encode ``data/light_train.npz`` and ``data/light_val.npz`` once with the frozen
   encoder of ``checkpoints/wm_light_episodic.pt`` (float32 cache in ``scratch/``).
2. Count, on the training split, the steps with the light in view at t-1, t and
   t+1, split by the action at t (STAY or a move) and by whether the agent's
   position changed (data check; memory slots are stepped with STAY).
3. Train only ``model.predictor``, starting from its trained weights, with the
   prediction part of the M3/M6 loss on the cached latents: teacher-forced
   one-step MSE + 0.5 x 3-step open-loop rollout MSE, with the same episodic
   memory reads as ``brain.train`` (``brain.train.window_memory``; memory latents
   are the cached ones, i.e. exactly what the frozen encoder gives, so they are
   never stale). SIGReg and the content term act only on the encoder (the
   predictor does not enter them), so with the encoder frozen they are constants
   and drop out. AdamW (as ``brain.train``), 256 windows of L = 8 per step,
   peak LR 3e-4 after a 100-step warm-up, cosine to 5% of peak, weight decay
   1e-4, gradient clip 1.0. The encoder and the content head are not in the
   optimiser and are asserted byte-identical afterwards.
4. Curve: at step 0 and at 6 further evenly spaced points (the last at the final
   step), on the whole val split (200 episodes, a fixed set): teacher-forced
   one-step MSE with memory, and the M6 "predictor next light" check with the
   M6 light probe (``checkpoints/light_probe_episodic.pt``, loaded, never refit):
   with the light in view at t-1, t and t+1, does the probe on the predicted next
   latent put the light in its true next cell, in its old cell (its cell at t),
   or say no light; split by agent stayed / moved (position unchanged / changed,
   as in M6). Step 0 must reproduce ``results/light.json``
   (``predictor_next_light``); if it does not, the script stops before training.
5. Wall-clock guard: training stops when the run's total wall clock passes
   ``--max-minutes`` (13 by default); whether it fired is recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

from brain.device import get_device  # sets OMP / MPS-fallback env vars before torch import

import torch  # noqa: E402

from brain.light import NO_LIGHT, LightProbe, offset_xy  # noqa: E402
from brain.memory import STAY_ACTION, last_visit_table  # noqa: E402
from brain.train import episode_memory, peak_rss_mb, sample_windows, window_memory  # noqa: E402
from brain.world_model import WorldModel  # noqa: E402

M6_CKPT = "checkpoints/wm_light_episodic.pt"
M6_PROBE = "checkpoints/light_probe_episodic.pt"
M6_RESULTS = "results/light.json"
CHECK_ROWS = ("in_view_t-1_t_t+1", "in_view_t-1_t_t+1, agent moved", "in_view_t-1_t_t+1, agent stayed")
CHECK_KEYS = ("probe_on_predicted_hits_true_cell", "probe_on_predicted_at_cell_of_t",
              "probe_on_predicted_says_no_light")


# --------------------------------------------------------------------------- #
def state_sha(module: torch.nn.Module) -> str:
    """sha256 over a module's state_dict (names, dtypes, shapes, raw bytes)."""
    h = hashlib.sha256()
    for k, v in module.state_dict().items():
        t = v.detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def encode_obs(model: WorldModel, obs: np.ndarray, device, B: int = 8192) -> torch.Tensor:
    """``[N, T+1, 20, 20, 3]`` uint8 -> ``[N, T+1, D]`` float32 on CPU (same batching as eval.light)."""
    flat = obs.reshape(-1, *obs.shape[-3:])
    out = [model.encode(torch.from_numpy(flat[i:i + B]).to(device)).cpu() for i in range(0, len(flat), B)]
    return torch.cat(out).reshape(*obs.shape[:-3], -1)


def latent_sequence_loss(model: WorldModel, z: torch.Tensor, actions: torch.Tensor, prev_valid: torch.Tensor,
                         rollout_k: int = 3, w_roll: float = 0.5, mem_tokens=None, mem_mask=None,
                         roll_mem_tokens=None, roll_mem_mask=None) -> dict:
    """The prediction part of :meth:`WorldModel.sequence_loss` on given latents ``z`` ``[B, L+2, D]``
    (one-step MSE + ``w_roll`` x rollout MSE; same indexing, same memory reads). ``tests/test_m6b.py``
    checks it equals ``sequence_loss`` with ``sigreg_lambda = w_content = 0``."""
    B, Lp2, D = z.shape
    L = Lp2 - 2
    dev = z.device
    z_hist = torch.stack([z[:, 0:L], z[:, 1:L + 1]], 2)
    a_hist = torch.stack([actions[:, 0:L], actions[:, 1:L + 1]], 2)
    valid = torch.ones(B, L, 2, dtype=torch.bool, device=dev)
    valid[:, 0, 0] = prev_valid
    mem = mm = None
    if mem_tokens is not None:
        mem = mem_tokens.reshape(B * L, *mem_tokens.shape[2:])
        mm = None if mem_mask is None else mem_mask.reshape(B * L, -1)
    pred = model.predict(z_hist.reshape(B * L, 2, D), a_hist.reshape(B * L, 2),
                         valid.reshape(B * L, 2), mem, mm).reshape(B, L, D)
    pred_loss = (pred - z[:, 2:]).pow(2).mean()
    roll_loss = torch.zeros((), device=dev)
    K = rollout_k
    if K >= 2 and w_roll > 0 and L >= K:
        S = L - K + 1
        z_ctx = torch.stack([z[:, 1:S + 1], pred[:, 0:S]], 2).reshape(B * S, 2, D)
        a_ctx = actions[:, 1:S + 1].reshape(B * S, 1)
        fut = torch.stack([actions[:, 2 + k:S + 2 + k] for k in range(K - 1)], 2).reshape(B * S, K - 1)
        mem_fn = None
        if mem_tokens is not None:
            rm = roll_mem_tokens.reshape(B * S, K - 1, *roll_mem_tokens.shape[3:])
            rmm = None if roll_mem_mask is None else roll_mem_mask.reshape(B * S, K - 1, -1)

            def mem_fn(k, z_now):
                return rm[:, k], (None if rmm is None else rmm[:, k])
        imag = model.rollout(z_ctx, a_ctx, fut, mem_fn=mem_fn).reshape(B, S, K - 1, D)
        tgt = torch.stack([z[:, 3 + k:S + 3 + k] for k in range(K - 1)], 2)
        roll_loss = (imag - tgt).pow(2).mean()
    return {"loss": pred_loss + w_roll * roll_loss, "pred": pred_loss.detach(), "roll": roll_loss.detach()}


def sample_latent_windows(split: dict, B: int, L: int, gen: torch.Generator):
    """Same sampling as :func:`brain.train.sample_windows`, on cached latents instead of frames."""
    zs, act, pv, ep, s = sample_windows({"obs": split["z"], "actions": split["actions"]}, B, L, gen,
                                        return_index=True)
    return zs, act, pv, ep, s


# --------------------------------------------------------------------------- #
def selection_masks(vis: np.ndarray, pos: np.ndarray):
    """M6 selection (eval/light.py, stage 2), indexed by t = 0..T-1 (the step that predicts t+1):
    light in view at t-1, t, t+1, and whether the agent's position at t+1 equals that at t."""
    twice = np.zeros_like(vis[:, 1:])
    twice[:, 1:] = vis[:, :-2] & vis[:, 1:-1] & vis[:, 2:]
    stayed = (pos[:, 1:] == pos[:, :-1]).all(-1)
    return twice, stayed


def data_check(d: dict) -> dict:
    """Steps with the light in view at t-1, t and t+1, by the action at t and by agent stayed / moved."""
    vis = d["light_visible"]
    pos = d["agent_pos"].astype(np.int64)
    act = d["actions"].astype(np.int64)
    twice, stayed = selection_masks(vis, pos)
    stay_a = act == STAY_ACTION
    n_steps = int(act.size)
    return {
        "n_steps_total": n_steps,
        "n_stay_action_total": int(stay_a.sum()),
        "n_light_in_view_t-1_t_t+1": int(twice.sum()),
        "action_at_t_is_STAY": int((twice & stay_a).sum()),
        "action_at_t_is_a_move": int((twice & ~stay_a).sum()),
        "agent_position_unchanged": int((twice & stayed).sum()),
        "agent_position_changed": int((twice & ~stayed).sum()),
        "STAY_action_and_position_unchanged": int((twice & stay_a & stayed).sum()),
        "move_action_but_position_unchanged (bumped a wall)": int((twice & ~stay_a & stayed).sum()),
        "frac_STAY_action_among_light_in_view_3": float((twice & stay_a).sum() / max(twice.sum(), 1)),
    }


@torch.no_grad()
def curve_point(model: WorldModel, va: dict, probe: LightProbe, device, B: int = 50) -> dict:
    """Val one-step MSE (teacher-forced, with memory) and the M6 probe check on the predicted next latent."""
    model.eval()
    z_va = va["z"]
    preds, se, n = [], 0.0, 0
    for i in range(0, z_va.shape[0], B):
        z = z_va[i:i + B].to(device)
        a = va["actions"][i:i + B].to(device)
        p_ = va["agent_pos"][i:i + B].to(device)
        mem, mm = episode_memory(z, last_visit_table(p_), p_)
        pr = model.predict_episodes(z, a, mem, mm)
        se += (pr - z[:, 1:]).pow(2).mean(-1).sum().item()
        n += pr.shape[0] * pr.shape[1]
        preds.append(pr.cpu())
    model.train()
    zp = torch.cat(preds)
    N, T, D = zp.shape
    vis = va["np_light_visible"]
    pos = va["np_agent_pos"]
    lpos = va["np_light_pos"]
    prob = probe.prob(zp.reshape(-1, D)).numpy().reshape(N, T, NO_LIGHT + 1)
    c = prob.argmax(-1)
    cell = np.where((c != NO_LIGHT)[..., None], pos[:, 1:] + offset_xy(np.minimum(c, NO_LIGHT - 1)), -99)
    hit = (cell == lpos[:, 1:]).all(-1)
    old = (cell == lpos[:, :-1]).all(-1)
    none = c == NO_LIGHT
    twice, stayed = selection_masks(vis, pos)
    out = {"val_one_step_mse": se / n}
    for name, m in zip(CHECK_ROWS, (twice, twice & ~stayed, twice & stayed)):
        out[name] = {"n": int(m.sum()), "probe_on_predicted_hits_true_cell": float(hit[m].mean()),
                     "probe_on_predicted_at_cell_of_t": float(old[m].mean()),
                     "probe_on_predicted_says_no_light": float(none[m].mean())}
    return out


def compare_to_m6(point: dict, m6: dict) -> dict:
    """Step 0 vs results/light.json. Tolerance: at most one example per row may differ (MPS float noise)."""
    rows, ok = {}, True
    for r in CHECK_ROWS:
        e, ref = point[r], m6[r]
        n_ok = e["n"] == ref["n"]
        tol = 1.0 / max(ref["n"], 1) + 1e-9
        diffs = {k: e[k] - ref[k] for k in CHECK_KEYS}
        r_ok = n_ok and all(abs(v) <= tol for v in diffs.values())
        rows[r] = {"n_match": n_ok, "abs_diff_max": max(abs(v) for v in diffs.values()), "tolerance": tol, "ok": r_ok}
        ok &= r_ok
    return {"ok": bool(ok), "rows": rows}


def print_point(step: int, p: dict) -> None:
    s = [f"step {step:5d}  val one-step MSE {p['val_one_step_mse']:.4f}"]
    for r in CHECK_ROWS:
        e = p[r]
        s.append(f"    {r:34s} n={e['n']:5d}  true {e['probe_on_predicted_hits_true_cell']:.3f}  "
                 f"old {e['probe_on_predicted_at_cell_of_t']:.3f}  none {e['probe_on_predicted_says_no_light']:.3f}")
    print("\n".join(s), flush=True)


def load_split_cached(path: str, model: WorldModel, device, cache: dict | None, key: str) -> dict:
    with np.load(path) as f:
        d = {k: f[k] for k in ("actions", "agent_pos", "light_pos", "light_visible")}
        if cache is not None and key in cache:
            z = torch.from_numpy(cache[key])
        else:
            z = encode_obs(model, f["obs"], device)
    return {"z": z, "actions": torch.from_numpy(d["actions"].astype(np.int64)),
            "agent_pos": torch.from_numpy(d["agent_pos"].astype(np.int64)),
            "np_light_visible": d["light_visible"], "np_agent_pos": d["agent_pos"].astype(np.int64),
            "np_light_pos": d["light_pos"].astype(np.int64), "np_actions": d["actions"]}


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default=M6_CKPT)
    ap.add_argument("--probe", default=M6_PROBE)
    ap.add_argument("--m6-results", default=M6_RESULTS, help="step 0 must reproduce its predictor_next_light")
    ap.add_argument("--data-prefix", default="data/light_")
    ap.add_argument("--out", default="checkpoints/wm_light_episodic_ft.pt")
    ap.add_argument("--results", default="results/finetune_light.json")
    ap.add_argument("--cache", default="scratch/light_latents.npz")
    ap.add_argument("--steps", type=int, default=1200,
                    help="~0.5 s/step at batch 256 on an M1 Air (timed on 60 steps): ~10 min of training")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--rollout-k", type=int, default=3)
    ap.add_argument("--w-roll", type=float, default=0.5)
    ap.add_argument("--n-curve", type=int, default=6, help="curve points after step 0 (evenly spaced)")
    ap.add_argument("--max-minutes", type=float, default=13.0, help="hard wall-clock guard (whole run)")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-m6-check", action="store_true", help="tests only (synthetic data)")
    args = ap.parse_args(argv)
    assert args.batch <= 256
    if os.path.abspath(args.out) == os.path.abspath(args.ckpt):
        raise SystemExit("refusing to overwrite the base checkpoint")

    t_start = time.time()
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    device = get_device(args.device)
    model = WorldModel.load(args.ckpt).to(device)
    base = WorldModel.load(args.ckpt)                       # CPU reference copy for the byte-identity check
    enc_sha0, pred_sha0 = state_sha(model.encoder), state_sha(model.predictor)
    content_sha0 = None if model.content is None else state_sha(model.content)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.predictor.parameters():
        p.requires_grad_(True)
    probe = LightProbe()
    probe.load_state_dict(torch.load(args.probe, weights_only=True)["state_dict"])
    probe.eval()

    # ---------------- 1. latent cache ----------------
    cache = None
    if args.cache and os.path.exists(args.cache):
        with np.load(args.cache) as f:
            if str(f["encoder_sha"]) == enc_sha0:
                cache = {"train": f["train"], "val": f["val"]}
    t_enc = time.time()
    tr = load_split_cached(f"{args.data_prefix}train.npz", model, device, cache, "train")
    va = load_split_cached(f"{args.data_prefix}val.npz", model, device, cache, "val")
    if cache is None and args.cache:
        os.makedirs(os.path.dirname(args.cache) or ".", exist_ok=True)
        np.savez(args.cache, train=tr["z"].numpy(), val=va["z"].numpy(), encoder_sha=enc_sha0)
    enc_s = time.time() - t_enc
    print(f"device={device} latents train {tuple(tr['z'].shape)} val {tuple(va['z'].shape)} "
          f"({'cache' if cache is not None else 'encoded'} in {enc_s:.1f}s)", flush=True)
    tr["z"] = tr["z"].to(device)
    tr["actions"] = tr["actions"].to(device)
    tr["agent_pos"] = tr["agent_pos"].to(device)
    tr["last_visit"] = last_visit_table(tr["agent_pos"])

    # ---------------- 2. data check ----------------
    dcheck = {"light_train": data_check({"light_visible": tr["np_light_visible"], "agent_pos": tr["np_agent_pos"],
                                         "actions": tr["np_actions"]}),
              "light_val": data_check({"light_visible": va["np_light_visible"], "agent_pos": va["np_agent_pos"],
                                       "actions": va["np_actions"]})}
    print("data check:", json.dumps(dcheck, indent=1), flush=True)

    # ---------------- 3. step 0 + reproduction of M6 ----------------
    n_params = sum(p.numel() for p in model.predictor.parameters())
    curve_steps = sorted({0} | {round(args.steps * i / args.n_curve) for i in range(1, args.n_curve + 1)})
    curve = []
    p0 = curve_point(model, va, probe, device)
    p0["step"] = 0
    p0["time_s"] = time.time() - t_start
    curve.append(p0)
    print_point(0, p0)
    repro = None
    if not args.skip_m6_check:
        with open(args.m6_results) as f:
            m6 = json.load(f)["predictor_next_light"]
        repro = compare_to_m6(p0, m6)
        print("step 0 vs results/light.json:", json.dumps(repro), flush=True)
        if not repro["ok"]:
            print("STOP: step 0 does not reproduce the M6 predictor check; not training.", flush=True)
            return 2

    # ---------------- 4. fine-tune the predictor ----------------
    opt = torch.optim.AdamW(model.predictor.parameters(), lr=args.lr, weight_decay=args.wd)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        q = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * q)))

    log = {"step": [], "loss": [], "pred": [], "roll": [], "lr": [], "time_s": []}
    acc = {"loss": 0.0, "pred": 0.0, "roll": 0.0}
    n_acc = 0
    guard_fired = False
    t_train = time.time()
    eval_s = 0.0
    step = 0
    model.train()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        zw, act, pv, ep, s0 = sample_latent_windows(tr, args.batch, args.L, gen)
        tok, msk, rtok, rmsk = window_memory(tr["z"][ep], tr["last_visit"][ep], tr["agent_pos"][ep], s0,
                                             args.L, args.rollout_k)
        out = latent_sequence_loss(model, zw, act, pv, args.rollout_k, args.w_roll, tok, msk, rtok, rmsk)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), 1.0)
        opt.step()
        for k in acc:
            acc[k] += float(out[k].detach())
        n_acc += 1
        done = step + 1
        if done % args.log_every == 0 or done == args.steps:
            el = time.time() - t_train
            for k in acc:
                log[k].append(acc[k] / n_acc)
            log["step"].append(done)
            log["lr"].append(lr_at(step))
            log["time_s"].append(el)
            print(f"step {done:5d}  loss {acc['loss'] / n_acc:.4f}  pred {acc['pred'] / n_acc:.4f}  "
                  f"roll {acc['roll'] / n_acc:.4f}  lr {lr_at(step):.2e}  {el:6.1f}s", flush=True)
            if not math.isfinite(log["loss"][-1]):
                raise RuntimeError("non-finite loss")
            acc = {k: 0.0 for k in acc}
            n_acc = 0
        guard = (time.time() - t_start) / 60 > args.max_minutes
        if done in curve_steps or guard:
            te = time.time()
            p = curve_point(model, va, probe, device)
            p["step"] = done
            p["time_s"] = time.time() - t_start
            curve.append(p)
            print_point(done, p)
            eval_s += time.time() - te
        if guard:
            print(f"wall-clock guard hit at step {done}; stopping", flush=True)
            guard_fired = True
            break
    train_s = time.time() - t_train
    steps_done = step + 1

    # ---------------- 5. checks + save ----------------
    model = model.cpu()
    assert state_sha(model.encoder) == enc_sha0, "encoder changed during fine-tuning"
    for (k, a), (_, b) in zip(model.encoder.state_dict().items(), base.encoder.state_dict().items()):
        assert torch.equal(a, b), f"encoder tensor {k} changed"
    if model.content is not None:
        assert state_sha(model.content) == content_sha0, "content head changed during fine-tuning"
    pred_sha1 = state_sha(model.predictor)
    total_s = time.time() - t_start
    res = {
        "question": "does more predictor-only training on frozen latents make the light move? (M6b)",
        "base_ckpt": args.ckpt, "out_ckpt": args.out, "probe": args.probe, "device": str(device),
        "loss": "one-step MSE + w_roll x 3-step rollout MSE on cached frozen latents, episodic memory reads as "
                "brain.train; SIGReg and the content term act on the encoder only and drop out",
        "config": vars(args),
        "predictor_params": int(n_params),
        "encoder_sha256_before": enc_sha0, "encoder_sha256_after": state_sha(model.encoder),
        "encoder_unchanged": True,
        "predictor_sha256_before": pred_sha0, "predictor_sha256_after": pred_sha1,
        "steps_planned": args.steps, "steps_done": steps_done, "wall_clock_guard_fired": guard_fired,
        "encode_seconds": enc_s, "train_minutes": train_s / 60, "curve_eval_seconds": eval_s,
        "total_minutes": total_s / 60, "peak_rss_mb": peak_rss_mb(),
        "mps_driver_alloc_mb": torch.mps.driver_allocated_memory() / 1e6 if device.type == "mps" else None,
        "curve_set": "whole light_val split (200 episodes x 100 steps), the same frames as M6",
        "step0_reproduces_m6": repro,
        "data_check": dcheck,
        "curve": curve,
        "train_log": log,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save(args.out, extra={"train_args": getattr(base, "extra", {}).get("train_args"),
                                "finetune": {"base_ckpt": args.ckpt, "results": args.results,
                                             "steps_done": steps_done, "total_minutes": total_s / 60}})
    os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
    with open(args.results, "w") as f:
        json.dump(res, f, indent=1)
    print(f"train {train_s / 60:.2f} min (of which curve evals {eval_s:.0f}s), total {total_s / 60:.2f} min, "
          f"guard fired: {guard_fired}, peak RSS {peak_rss_mb():.0f} MB")
    print(f"saved {args.out} and {args.results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
