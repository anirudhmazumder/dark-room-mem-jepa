"""M6 stretch eval: does predictive memory know where the moving light is *now*?

    python -m eval.light     ->  results/light.json   (+ checkpoints/light_probe_episodic.pt, light_decoder_episodic.pt)
    python -m eval.light --ckpt checkpoints/wm_light_episodic_ft.pt --out results/light_ft.json     (M6b)

With a checkpoint other than the default (M6b: the same frozen encoder with a
fine-tuned predictor), ``--readouts auto`` loads the M6 light probe and decoder
instead of refitting them, after checking that the checkpoint's encoder is
byte-identical to the one they were fitted on, and never writes them; metrics,
bins, bootstrap and bars are unchanged.

Model: ``checkpoints/wm_light_episodic.pt`` (the episodic recipe trained on
``data/light_train.npz``). Two memories built from the same weights and the same
frames: ``static`` (:class:`brain.memory.EpisodicMemory`) and ``predictive``
(:class:`brain.memory.PredictiveMemory`, slots advanced by the predictor with
STAY while unseen). No retraining.

Stages (all readouts are on frozen latents; ground truth is used only for labels
and for selecting steps):

1. **Content probe**: a linear 26-way light probe (25 view offsets + no light)
   fitted on ``light_train`` latents, scored on ``light_val``. Also a per-cell
   light decoder (8 classes) for the drift measurement.
2. **Predictor check**: with the light in view at t-1, t and t+1, does the
   probe on the predicted ``z_hat_{t+1}`` put the light where it really is at t+1?
3. **Drift, and the choice of ``step_mem``** on the first ``--dev-episodes``
   *training* episodes (never the val split): light-free slots (whose 5x5 view
   contains no track cell, so their true view never changes) should not change
   when stepped. Rule fixed before running: choose the ``step_mem`` variant with
   the higher mean in-slot light-state accuracy over steps 1..10, among variants
   whose light-free decoder accuracy after 40 steps is >= 0.95 of its value at 0;
   if none qualifies, report and fall back to remedy (a) (``--step-only-light``).
   The same drift tables are reported on val.
4. **Where is the light now?** For every val step where the light has been seen
   and is now out of view (and, for the agreement check, steps where it is in
   view), each memory's belief = the most confident probe vote among the latents
   it holds (context frames t-1, t + every memory slot, each voting at its own
   pose + offset), exactly the key-horizon rule. ``static`` holds the stored
   latents, ``predictive`` the advanced ones. References: ``last_seen`` (the true
   cell where the light was last in view) and ``oracle_dynamics`` (that cell and
   the true direction then, advanced with the true rule; evaluation only).
   Secondary: the ``newest`` rule (the light-showing vote that stands for the
   latest time wins).
5. **Revisit memory gain** (M3 definitions, ``eval.memory_gain``) on all steps
   (with the M3 sanity gate: copy-last and oracle) and on steps whose target
   cell's view contains a track cell, static vs predictive in the same latent
   space.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from brain.device import get_device

import torch  # noqa: E402

from brain.light import (CELL_LIGHT, NO_LIGHT, LightDecoder, LightProbe, R, VIEW, current_view_labels,  # noqa: E402
                         episode_codes, light_offset_labels, light_view_labels, offset_xy)
from brain.memory import EpisodicMemory, PredictiveMemory  # noqa: E402
from brain.world_model import WorldModel  # noqa: E402
from eval import memory_gain as MGm  # noqa: E402

S_BINS = ((0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, None))
DRIFT_K = (0, 1, 2, 3, 5, 10, 20, 40)
G = 12
DEFAULT_CKPT = "checkpoints/wm_light_episodic.pt"
BAR_BINS = ("3-5", "6-10")


def bin_label(lo, hi):
    return f"{lo}+" if hi is None else (str(lo) if lo == hi else f"{lo}-{hi}")


def load_npz(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


@torch.no_grad()
def encode(model, obs, device, B=8192):
    flat = obs.reshape(-1, *obs.shape[-3:])
    out = [model.encode(torch.from_numpy(flat[i:i + B]).to(device)).cpu() for i in range(0, len(flat), B)]
    return torch.cat(out).reshape(*obs.shape[:-3], -1)


def view_has_track(track: np.ndarray) -> np.ndarray:
    """``[N, G*G]`` bool: does the 5x5 view from each cell contain a track cell?"""
    N = track.shape[0]
    out = np.zeros((N, G * G), bool)
    xs, ys = np.meshgrid(np.arange(G), np.arange(G))
    for i in range(N):
        m = np.zeros((G, G), bool)
        for x, y in track[i]:
            m |= (np.abs(xs - x) <= R) & (np.abs(ys - y) <= R)
        out[i] = m.ravel()
    return out


def oracle_dynamics(d: dict) -> np.ndarray:
    """``[N, T+1, 2]``: last seen light cell advanced by the true rule (period 1, turn at ends) for the
    steps since; -1 where never seen. Evaluation-only reference."""
    N, T1 = d["light_pos"].shape[:2]
    out = np.full((N, T1, 2), -1, np.int64)
    for i in range(N):
        tr = [tuple(c) for c in d["light_track"][i]]
        n = len(tr)
        last = None
        for t in range(T1):
            if d["light_visible"][i, t]:
                p = tuple(int(v) for v in d["light_pos"][i, t])
                idx = tr.index(p)
                dv = tuple(int(v) for v in d["light_dir"][i, t])
                step = (1 if (dv[0] + dv[1]) > 0 else -1)
                # direction along the track index: track is listed in +x / +y order
                last = (idx, step, t)
            if last is None:
                continue
            idx, s, t0 = last
            for _ in range(t - t0):
                idx += s
                if idx == 0 or idx == n - 1:
                    s = -s
            out[i, t] = tr[idx]
    return out


def last_seen_cell(d: dict) -> np.ndarray:
    N, T1 = d["light_pos"].shape[:2]
    out = np.full((N, T1, 2), -1, np.int64)
    for i in range(N):
        cur = None
        for t in range(T1):
            if d["light_visible"][i, t]:
                cur = d["light_pos"][i, t].astype(np.int64)
            if cur is not None:
                out[i, t] = cur
    return out


def binned(values: dict, since: np.ndarray, n_boot: int, seed: int, extra: np.ndarray | None = None) -> dict:
    """Mean of each ``[N, T+1]`` float array per steps-since-seen bin; cluster bootstrap over episodes."""
    N = since.shape[0]
    rng = np.random.default_rng(seed)
    W = rng.multinomial(N, np.full(N, 1.0 / N), size=n_boot).astype(np.float64)
    out = {}
    for lo, hi in S_BINS:
        m = (since >= lo) & ((since <= hi) if hi is not None else True) & (since >= 0)
        if extra is not None:
            m &= extra
        cnt = m.sum(1).astype(np.float64)
        e = {"n": int(m.sum()), "n_episodes": int((cnt > 0).sum())}
        for name, v in values.items():
            s = np.where(m, v, 0.0).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                b = (W @ s) / (W @ cnt)
            e[name] = {"mean": float(s.sum() / max(cnt.sum(), 1)),
                       "ci": [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]}
        out[bin_label(lo, hi)] = e
    return out


# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_memories(model, d, z, probe, dec, codes, device, step_mem="none", step_only_light=False,
                 collect_beliefs=True, collect_errors=True):
    """Run static and predictive memory online over every episode of ``d`` at once.

    Returns beliefs / errors / drift statistics (see the module doc)."""
    N, T1 = d["agent_pos"].shape[:2]
    T = T1 - 1
    D = z.shape[-1]
    zd = z.to(device)
    pos = torch.from_numpy(d["agent_pos"].astype(np.int64)).to(device)
    act = torch.from_numpy(d["actions"].astype(np.int64)).to(device)
    em = EpisodicMemory()
    em.reset(N, device)
    pm = PredictiveMemory(step_mem=step_mem)
    pm.reset(N, device)
    track_view = view_has_track(d["light_track"])                              # [N, C]
    cells = np.arange(G * G)
    cell_xy = np.stack([cells % G, cells // G], 1)                             # [C, 2]
    lp = d["light_pos"].astype(np.int64)
    light_vis = d["light_visible"]
    # True light offset class of the view from every cell at every step: [N, T1, C].
    off = lp[:, :, None, :] - cell_xy[None, None]
    inside = (np.abs(off) <= R).all(-1)
    true_cls = np.where(inside, (off[..., 1] + R) * VIEW + (off[..., 0] + R), NO_LIGHT)
    # Light-free cells and a static per-cell true view (light-free cells' views never change).
    static_view = np.zeros((N, G * G, VIEW, VIEW), np.int64)
    for i in range(N):
        for c in range(G * G):
            static_view[i, c] = codes[i][cell_xy[c, 1]:cell_xy[c, 1] + VIEW, cell_xy[c, 0]:cell_xy[c, 0] + VIEW]
    Kmax = max(DRIFT_K)
    drift = {"free_mse": np.zeros(Kmax + 1), "free_dec_pred": np.zeros(Kmax + 1), "free_dec_static": np.zeros(Kmax + 1),
             "free_n": np.zeros(Kmax + 1), "free_norm2": np.zeros(Kmax + 1)}
    # In-slot light state for track-view slots, split by what the slot saw when written.
    groups = ("saw_twice", "saw_once", "not_at_write", "all")
    for g_ in groups:
        drift[f"slot_{g_}_pred"] = np.zeros(Kmax + 1)
        drift[f"slot_{g_}_static"] = np.zeros(Kmax + 1)
        drift[f"slot_{g_}_n"] = np.zeros(Kmax + 1)
    for key in ("shown_n", "shown_same", "shown_gone", "shown_true", "shown_other"):
        drift[key] = np.zeros(Kmax + 1)
    write_group = np.zeros((N, G * G), np.int64)                               # 0 twice, 1 once, 2 none
    t_written = np.full((N, G * G), -1, np.int64)
    belief = {k: np.full((N, T1, 2), -1, np.int64) for k in ("static", "predictive", "static_newest",
                                                             "predictive_newest", "context_only")}
    err = {k: np.zeros((N, T)) for k in ("static", "predictive", "copy_last", "oracle")}
    nb = torch.arange(N, device=device)
    prev_vis_from = None
    for t in range(T1):
        if t > 0:
            pm.step(model, act[:, t - 1])
        if step_only_light:
            pass                                                                # set below after write
        em.write(zd[:, t], pos[:, t], t)
        pm.write(zd[:, t], pos[:, t], t)
        p_np = d["agent_pos"][:, t].astype(np.int64)
        c_now = p_np[:, 1] * G + p_np[:, 0]
        t_written[np.arange(N), c_now] = t
        # what the slot saw at write: light visible in this frame / in the previous frame
        vis_now = light_vis[:, t]
        vis_prev = light_vis[:, t - 1] if t > 0 else np.zeros(N, bool)
        write_group[np.arange(N), c_now] = np.where(vis_now & vis_prev, 0, np.where(vis_now, 1, 2))
        if step_only_light:
            # Remedy (a): step only slots whose stored latent shows the light (probe on the stored latent).
            pr = probe.prob(em.z.reshape(-1, D).cpu()).reshape(N, G * G, -1)
            pm.step_only = (pr.argmax(-1) != NO_LIGHT).to(device)
        written = t_written >= 0
        k = np.where(written, t - t_written, -1)                               # steps each slot was advanced
        zs_static = em.z.cpu()
        zs_pred = pm.z.cpu()
        # ---------- drift ----------
        sel_k = written & (k <= Kmax)
        if sel_k.any():
            ii, cc = np.nonzero(sel_k)
            kk = k[ii, cc]
            a = zs_pred[ii, cc]
            b = zs_static[ii, cc]
            free = ~track_view[ii, cc]
            mse = ((a - b) ** 2).mean(-1).numpy()
            dp = dec.decode(a).numpy()
            ds = dec.decode(b).numpy()
            tv = static_view[ii, cc]
            accp = (dp == tv).mean((1, 2))
            accs = (ds == tv).mean((1, 2))
            np.add.at(drift["free_mse"], kk[free], mse[free])
            np.add.at(drift["free_norm2"], kk[free], (b[free] ** 2).mean(-1).numpy())
            np.add.at(drift["free_dec_pred"], kk[free], accp[free])
            np.add.at(drift["free_dec_static"], kk[free], accs[free])
            np.add.at(drift["free_n"], kk[free], 1)
            tvw = ~free
            if tvw.any():
                cp = probe.prob(a[tvw]).argmax(-1).numpy()
                cs = probe.prob(b[tvw]).argmax(-1).numpy()
                truth = true_cls[ii[tvw], t, cc[tvw]]
                grp = write_group[ii[tvw], cc[tvw]]
                for gi, gname in enumerate(groups):
                    m = (grp == gi) if gname != "all" else np.ones_like(grp, bool)
                    np.add.at(drift[f"slot_{gname}_pred"], kk[tvw][m], (cp == truth)[m])
                    np.add.at(drift[f"slot_{gname}_static"], kk[tvw][m], (cs == truth)[m])
                    np.add.at(drift[f"slot_{gname}_n"], kk[tvw][m], 1)
                # Slots whose stored latent shows the light: is it still in the stored cell, gone, or moved
                # to its true current cell after k steps?
                sh = cs != NO_LIGHT
                if sh.any():
                    k_sh = kk[tvw][sh]
                    same = cp[sh] == cs[sh]
                    gone = cp[sh] == NO_LIGHT
                    true_ = (cp[sh] == truth[sh]) & ~gone
                    np.add.at(drift["shown_n"], k_sh, 1)
                    np.add.at(drift["shown_same"], k_sh, same)
                    np.add.at(drift["shown_gone"], k_sh, gone)
                    np.add.at(drift["shown_true"], k_sh, true_)
                    np.add.at(drift["shown_other"], k_sh, ~same & ~gone & ~true_)
        # ---------- beliefs ----------
        if collect_beliefs:
            ctx_z = [zd[:, t].cpu()]
            ctx_pose = [p_np]
            ctx_time = [np.full(N, t)]
            if t > 0:
                ctx_z.insert(0, zd[:, t - 1].cpu())
                ctx_pose.insert(0, d["agent_pos"][:, t - 1].astype(np.int64))
                ctx_time.insert(0, np.full(N, t - 1))
            ctx_prob = [probe.prob(zc).numpy() for zc in ctx_z]                    # each [N, 26]
            for name, zs, slot_time in (("static", zs_static, t_written), ("predictive", zs_pred,
                                                                          np.where(written, t, -1))):
                pr = probe.prob(zs.reshape(-1, D)).numpy().reshape(N, G * G, -1)
                probs = np.concatenate([pr] + [cp_[:, None] for cp_ in ctx_prob], 1)        # [N, C+h, 26]
                poses = np.concatenate([np.broadcast_to(cell_xy, (N, G * G, 2))] +
                                       [cp_[:, None] for cp_ in ctx_pose], 1)
                times = np.concatenate([slot_time] + [ct[:, None] for ct in ctx_time], 1)
                valid = np.concatenate([written] + [np.ones((N, 1), bool)] * len(ctx_prob), 1)
                offp = probs[..., :NO_LIGHT]
                best = offp.argmax(-1)
                conf = np.take_along_axis(offp, best[..., None], -1)[..., 0]
                cell = poses + offset_xy(best)
                conf = np.where(valid, conf, -np.inf)
                s_best = conf.argmax(1)
                belief[name][:, t] = cell[np.arange(N), s_best]
                shows = valid & (probs.argmax(-1) != NO_LIGHT)
                score = np.where(shows, times * 10.0 + conf, -np.inf)
                s_new = np.where(shows.any(1), score.argmax(1), s_best)
                belief[name + "_newest"][:, t] = cell[np.arange(N), s_new]
                if name == "static":
                    cconf = conf[:, G * G:]
                    belief["context_only"][:, t] = cell[:, G * G:][np.arange(N), cconf.argmax(1)]
        # ---------- next-latent errors for t+1 ----------
        if collect_errors and t < T:
            zh = torch.stack([zd[:, max(t - 1, 0)], zd[:, t]], 1)
            ah = torch.stack([act[:, max(t - 1, 0)], act[:, t]], 1)
            v = torch.ones(N, 2, dtype=torch.bool, device=device)
            v[:, 0] = t > 0
            tgt = zd[:, t + 1]
            for name, mem in (("static", em), ("predictive", pm)):
                tok, mm = mem.read_with_mask(zd[:, t], pos[:, t], t)
                pred = model.predict(zh, ah, v, tok, mm)
                err[name][:, t] = (pred - tgt).pow(2).mean(-1).cpu().numpy()
            err["copy_last"][:, t] = (zd[:, t] - tgt).pow(2).mean(-1).cpu().numpy()
            nxt = pos[:, t + 1]
            cn = nxt[:, 1] * G + nxt[:, 0]
            stored = em.t_written[nb, cn] >= 0
            orc = torch.where(stored[:, None], em.z[nb, cn], zd[:, t])
            err["oracle"][:, t] = (orc - tgt).pow(2).mean(-1).cpu().numpy()
    return {"belief": belief, "err": err, "drift": drift, "track_view": track_view}


def drift_table(dr: dict) -> dict:
    out = {}
    for k in DRIFT_K:
        n = dr["free_n"][k]
        e = {"light_free_slots_n": int(n)}
        if n:
            e.update({"light_free_latent_mse": dr["free_mse"][k] / n,
                      "light_free_latent_mean_sq_norm": dr["free_norm2"][k] / n,
                      "light_free_decoder_acc_predictive": dr["free_dec_pred"][k] / n,
                      "light_free_decoder_acc_static": dr["free_dec_static"][k] / n})
        for g in ("saw_twice", "saw_once", "not_at_write", "all"):
            m = dr[f"slot_{g}_n"][k]
            e[f"track_slots_{g}"] = {"n": int(m),
                                     "light_state_acc_predictive": (dr[f"slot_{g}_pred"][k] / m) if m else None,
                                     "light_state_acc_static": (dr[f"slot_{g}_static"][k] / m) if m else None}
        out[str(k)] = e
    return out


def stepped_light_table(dr: dict, ks=(0, 1, 2, 3, 5, 10, 20, 40)) -> dict:
    """Slots whose stored latent shows the light (light probe), after k steps: where does the probe on the
    stepped latent put it? ``still_in_stored_cell`` counts a light that has not moved even when the true light
    happens to be back in that cell."""
    out = {}
    for k in ks:
        n = dr["shown_n"][k]
        out[str(k)] = {"n": int(n)} | ({"still_in_stored_cell": dr["shown_same"][k] / n, "gone": dr["shown_gone"][k] / n,
                                        "at_true_current_cell": dr["shown_true"][k] / n,
                                        "elsewhere": dr["shown_other"][k] / n} if n else {})
    return out


def mean_slot_acc(dr: dict, ks=range(1, 11)) -> float:
    n = sum(dr["slot_all_n"][k] for k in ks)
    return float(sum(dr["slot_all_pred"][k] for k in ks) / max(n, 1))


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--ref-ckpt", default="checkpoints/wm_episodic.pt",
                    help="reference encoder trained without the light (content probe comparison only)")
    ap.add_argument("--data-prefix", default="data/light_")
    ap.add_argument("--out", default="results/light.json")
    ap.add_argument("--probe-out", default="checkpoints/light_probe_episodic.pt")
    ap.add_argument("--decoder-out", default="checkpoints/light_decoder_episodic.pt")
    ap.add_argument("--dev-episodes", type=int, default=150)
    ap.add_argument("--step-mem", default="auto", choices=["auto", "none", "self"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--readouts", default="auto", choices=["auto", "fit", "load"],
                    help="fit the light probe/decoder and write them to --probe-out/--decoder-out (M6), or load them "
                         "from those paths without writing (M6b); auto = fit for the default checkpoint, else load")
    return ap


def resolve_readouts(args) -> str:
    if args.readouts != "auto":
        return args.readouts
    return "fit" if os.path.abspath(args.ckpt) == os.path.abspath(DEFAULT_CKPT) else "load"


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    device = get_device(args.device)
    readouts = resolve_readouts(args)
    model = WorldModel.load(args.ckpt).to(device).eval()
    finetune = getattr(model, "extra", {}).get("finetune")
    for p in model.parameters():
        p.requires_grad_(False)
    tr = load_npz(f"{args.data_prefix}train.npz")
    va = load_npz(f"{args.data_prefix}val.npz")
    z_tr = encode(model, tr["obs"], device)
    z_va = encode(model, va["obs"], device)
    D = z_tr.shape[-1]
    print(f"encoded train {tuple(z_tr.shape)} val {tuple(z_va.shape)} ({time.time() - t0:.0f}s)")

    # ---------------- 1. content probe + decoder ----------------
    y_tr = light_offset_labels(tr["light_pos"], tr["agent_pos"])
    y_va = light_offset_labels(va["light_pos"], va["agent_pos"])
    assert np.array_equal(y_tr != NO_LIGHT, tr["light_visible"])

    def probe_scores(pr, y):
        pred = pr.argmax(-1)
        inv = y != NO_LIGHT
        rec = [float((pred[y == c] == c).mean()) for c in range(NO_LIGHT) if (y == c).any()]
        bal = 0.5 * ((pred[inv] != NO_LIGHT).mean() + (pred[~inv] == NO_LIGHT).mean())
        return {"acc_26way": float((pred == y).mean()), "acc_given_light_in_view": float((pred == y)[inv].mean()),
                "light_in_view_bal_acc": float(bal), "per_offset_recall_mean": float(np.mean(rec)),
                "per_offset_recall_min": float(np.min(rec)), "majority_baseline": float((y == NO_LIGHT).mean()),
                "n_frames": int(y.size), "n_light_in_view": int(inv.sum())}

    if readouts == "load":
        # M6b: the readouts fitted on the frozen M6 encoder, unchanged. Only valid if this checkpoint's encoder is
        # byte-identical to the encoder they were fitted on.
        pck = torch.load(args.probe_out, weights_only=True)
        dck = torch.load(args.decoder_out, weights_only=True)
        for src in {pck["world_model"], dck["world_model"]}:
            ref_enc = WorldModel.load(src).encoder.state_dict()
            mine = model.encoder.state_dict()
            assert ref_enc.keys() == mine.keys() and all(torch.equal(ref_enc[k], mine[k].cpu()) for k in mine), \
                f"encoder of {args.ckpt} differs from {src}, on which the readouts were fitted"
        probe = LightProbe(D)
        probe.load_state_dict(pck["state_dict"])
        probe.eval()
        dec_loaded = LightDecoder(**dck["config"])
        dec_loaded.load_state_dict(dck["state_dict"])
        dec_loaded.eval()
        print(f"readouts loaded (not refit): {args.probe_out}, {args.decoder_out}")
    else:
        probe = LightProbe.fit(z_tr.reshape(-1, D), y_tr.ravel())
    content = {"wm_light_episodic": probe_scores(probe.prob(z_va.reshape(-1, D)).numpy(), y_va.ravel())}
    if args.ref_ckpt and os.path.exists(args.ref_ckpt):
        ref = WorldModel.load(args.ref_ckpt).to(device).eval()
        rz_tr, rz_va = encode(ref, tr["obs"], device), encode(ref, va["obs"], device)
        rp = LightProbe.fit(rz_tr.reshape(-1, D), y_tr.ravel())
        content["wm_episodic_trained_without_light (reference)"] = probe_scores(rp.prob(rz_va.reshape(-1, D)).numpy(),
                                                                                y_va.ravel())
        del ref, rz_tr, rz_va
    print("content probe:", json.dumps(content, indent=1))
    codes_tr = episode_codes(tr)
    codes_va = episode_codes(va)
    lab_tr = light_view_labels(tr, codes_tr)
    lab_va = light_view_labels(va, codes_va)
    dec = dec_loaded if readouts == "load" else LightDecoder.fit(z_tr.reshape(-1, D), lab_tr.reshape(-1, VIEW, VIEW))
    dv = dec.decode(z_va.reshape(-1, D)).numpy()
    lv_ = lab_va.reshape(-1, VIEW, VIEW)
    decoder_scores = {"per_cell_acc": float((dv == lv_).mean()),
                      "light_cell_recall": float((dv == lv_)[lv_ == CELL_LIGHT].mean()),
                      "light_cell_precision": float((lv_[dv == CELL_LIGHT] == CELL_LIGHT).mean())}
    print("light decoder (val):", decoder_scores)
    if readouts == "fit":
        os.makedirs(os.path.dirname(args.probe_out) or ".", exist_ok=True)
        torch.save({"state_dict": probe.state_dict(), "world_model": args.ckpt}, args.probe_out)
        torch.save({"config": dec.config, "state_dict": dec.state_dict(), "world_model": args.ckpt}, args.decoder_out)

    # ---------------- 2. predictor: next light position ----------------
    from brain.memory import last_visit_table
    from brain.train import episode_memory
    preds = []
    with torch.no_grad():
        for i in range(0, len(va["obs"]), 50):
            z = z_va[i:i + 50].to(device)
            a = torch.from_numpy(va["actions"][i:i + 50].astype(np.int64)).to(device)
            p_ = torch.from_numpy(va["agent_pos"][i:i + 50].astype(np.int64)).to(device)
            mem, mm = episode_memory(z, last_visit_table(p_), p_)
            preds.append(model.predict_episodes(z, a, mem, mm).cpu())
    zp = torch.cat(preds)                                                     # [N, T, D] predicts t+1
    vis = va["light_visible"]
    pos = va["agent_pos"].astype(np.int64)
    lpos = va["light_pos"].astype(np.int64)

    def cell_from(prob, pose):
        c = prob.argmax(-1)
        return np.where((c != NO_LIGHT)[..., None], pose + offset_xy(np.minimum(c, NO_LIGHT - 1)), -99)

    T = zp.shape[1]
    prob_p = probe.prob(zp.reshape(-1, D)).numpy().reshape(-1, T, NO_LIGHT + 1)
    cp = cell_from(prob_p, pos[:, 1:])
    pred_none = prob_p.argmax(-1) == NO_LIGHT
    pred_old = (cp == lpos[:, :-1]).all(-1)                                   # light left where it was at t
    ct = cell_from(probe.prob(z_va[:, 1:].reshape(-1, D)).numpy().reshape(-1, T, NO_LIGHT + 1), pos[:, 1:])
    hit_pred = (cp == lpos[:, 1:]).all(-1)
    hit_true = (ct == lpos[:, 1:]).all(-1)
    stay_base = (lpos[:, :-1] == lpos[:, 1:]).all(-1)                          # "light stays where it was at t"
    twice = np.zeros_like(vis[:, 1:])
    twice[:, 1:] = vis[:, :-2] & vis[:, 1:-1] & vis[:, 2:]
    once = np.zeros_like(twice)
    once[:, 1:] = ~vis[:, :-2] & vis[:, 1:-1] & vis[:, 2:]
    # Light-decoder readout of the predicted latent (cells relative to the pose at t+1).
    dpred = dec.decode(zp.reshape(-1, D)).numpy().reshape(*zp.shape[:2], VIEW, VIEW)
    any_light = (dpred == CELL_LIGHT).any((-1, -2))

    def dec_at(cells):
        off = cells - pos[:, 1:]
        ins = (np.abs(off) <= R).all(-1)
        oy = np.clip(off[..., 1] + R, 0, VIEW - 1)
        ox = np.clip(off[..., 0] + R, 0, VIEW - 1)
        val = np.take_along_axis(dpred.reshape(*dpred.shape[:2], -1), (oy * VIEW + ox)[..., None], -1)[..., 0]
        return ins & (val == CELL_LIGHT)
    dec_true = dec_at(lpos[:, 1:])
    dec_old = dec_at(lpos[:, :-1])
    stayed = (pos[:, 1:] == pos[:, :-1]).all(-1)
    predictor_check = {}
    for name, m in (("in_view_t-1_t_t+1", twice), ("in_view_t-1_t_t+1, agent moved", twice & ~stayed),
                    ("in_view_t-1_t_t+1, agent stayed", twice & stayed), ("in_view_t_t+1_only (seen once)", once)):
        predictor_check[name] = {"n": int(m.sum()), "probe_on_predicted_hits_true_cell": float(hit_pred[m].mean()),
                                 "decoder_on_predicted_light_anywhere": float(any_light[m].mean()),
                                 "decoder_on_predicted_light_at_true_cell": float(dec_true[m].mean()),
                                 "decoder_on_predicted_light_at_cell_of_t": float(dec_old[m].mean()),
                                 "probe_on_real_next_frame (ceiling)": float(hit_true[m].mean()),
                                 "light_stays_put_baseline": float(stay_base[m].mean()),
                                 "probe_on_predicted_says_no_light": float(pred_none[m].mean()),
                                 "probe_on_predicted_at_cell_of_t": float(pred_old[m].mean())}
    print("predictor check:", json.dumps(predictor_check, indent=1))

    # Context decodability reference: is the light's next cell recoverable from what the predictor is given
    # (z_{t-1}, z_t, a_{t-1}, a_t)? Probes fitted on light_train, scored on light_val (same selection as above).
    import torch.nn.functional as Fnn

    def ctx_xy(dd, Z):
        v = dd["light_visible"]
        sel = np.zeros(v[:, 1:].shape, bool)
        sel[:, 1:] = v[:, :-2] & v[:, 1:-1] & v[:, 2:]
        a_, b_ = np.nonzero(sel)
        acts = torch.from_numpy(dd["actions"].astype(np.int64))
        X = torch.cat([Z[a_, b_ - 1], Z[a_, b_], Fnn.one_hot(acts[a_, b_ - 1], 5).float(),
                       Fnn.one_hot(acts[a_, b_], 5).float()], 1)
        y = torch.from_numpy(light_offset_labels(dd["light_pos"][a_, b_ + 1], dd["agent_pos"][a_, b_ + 1]))
        return X, y
    Xc_tr, yc_tr = ctx_xy(tr, z_tr)
    Xc_va, yc_va = ctx_xy(va, z_va)
    mu_c, sd_c = Xc_tr.mean(0), Xc_tr.std(0) + 1e-6
    context_probe = {"inputs": "z_{t-1}, z_t, one-hot a_{t-1}, a_t (what the predictor sees, without memory)",
                     "target": "light offset class at t+1 (26-way)", "selection": "light in view at t-1, t, t+1",
                     "n_train": int(len(yc_tr)), "n_val": int(len(yc_va)), "epochs": 60}
    for pname, hidden in (("linear", None), ("mlp", 256)):
        torch.manual_seed(0)
        gq = torch.Generator().manual_seed(0)
        net = (torch.nn.Linear(Xc_tr.shape[1], NO_LIGHT + 1) if hidden is None else
               torch.nn.Sequential(torch.nn.Linear(Xc_tr.shape[1], hidden), torch.nn.GELU(),
                                   torch.nn.Linear(hidden, NO_LIGHT + 1)))
        opt = torch.optim.Adam(net.parameters(), 2e-3)
        Xn = (Xc_tr - mu_c) / sd_c
        for _ in range(60):
            perm = torch.randperm(len(Xn), generator=gq)
            for i0 in range(0, len(Xn), 256):
                j = perm[i0:i0 + 256]
                loss = Fnn.cross_entropy(net(Xn[j]), yc_tr[j])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            context_probe[f"{pname}_val_acc"] = float((net((Xc_va - mu_c) / sd_c).argmax(-1) == yc_va).float().mean())
    print("context decodability:", context_probe)

    # ---------------- 3. drift + step_mem choice on training episodes ----------------
    ndev = args.dev_episodes
    dev_d = {k: v[:ndev] for k, v in tr.items()}
    variants = ("none", "self") if args.step_mem == "auto" else (args.step_mem,)
    dev = {}
    for vname in variants:
        tv0 = time.time()
        r = run_memories(model, dev_d, z_tr[:ndev], probe, dec, codes_tr[:ndev], device, step_mem=vname,
                         collect_beliefs=False, collect_errors=False)
        tab = drift_table(r["drift"])
        dev[vname] = {"drift": tab, "mean_slot_light_acc_k1_10": mean_slot_acc(r["drift"]),
                      "free_dec_acc_ratio_k40_vs_k0": tab["40"].get("light_free_decoder_acc_predictive", float("nan")) /
                      tab["0"]["light_free_decoder_acc_predictive"], "seconds": time.time() - tv0}
        print(f"dev step_mem={vname}: mean in-slot light acc k1-10 {dev[vname]['mean_slot_light_acc_k1_10']:.3f}, "
              f"light-free decoder acc ratio k40/k0 {dev[vname]['free_dec_acc_ratio_k40_vs_k0']:.3f}")
    ok = [v for v in variants if dev[v]["free_dec_acc_ratio_k40_vs_k0"] >= 0.95]
    remedy = None
    if ok:
        chosen = max(ok, key=lambda v: dev[v]["mean_slot_light_acc_k1_10"])
    else:
        chosen = max(variants, key=lambda v: dev[v]["mean_slot_light_acc_k1_10"])
        remedy = "a"
    print(f"chosen step_mem={chosen}; remedy={remedy}")

    # ---------------- 4/5. val: beliefs, drift, revisit gain ----------------
    r = run_memories(model, va, z_va, probe, dec, codes_va, device, step_mem=chosen, step_only_light=remedy == "a")
    since = va["steps_since_light_seen"].astype(np.int64)
    truth = lpos
    ls = last_seen_cell(va)
    od = oracle_dynamics(va)
    beliefs = dict(r["belief"])
    beliefs["last_seen"] = ls
    beliefs["oracle_dynamics"] = od
    acc = {k: (b == truth).all(-1).astype(np.float64) for k, b in beliefs.items()}
    dist = {k: np.abs(b - truth).sum(-1).astype(np.float64) for k, b in beliefs.items()}
    where_acc = binned(acc, since, args.n_boot, args.seed)
    where_dist = binned(dist, since, args.n_boot, args.seed)
    diff = {}
    Nv = since.shape[0]
    rng = np.random.default_rng(args.seed)
    W = rng.multinomial(Nv, np.full(Nv, 1.0 / Nv), size=args.n_boot).astype(np.float64)
    for lo, hi in S_BINS:
        m = (since >= lo) & ((since <= hi) if hi is not None else True) & (since >= 0)
        cnt = m.sum(1).astype(np.float64)
        dd = np.where(m, acc["predictive"] - acc["static"], 0).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            b = (W @ dd) / (W @ cnt)
        diff[bin_label(lo, hi)] = {"diff": float(dd.sum() / max(cnt.sum(), 1)),
                                   "ci": [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]}

    err = r["err"]
    sets = MGm.step_sets(va["visit_gap"], va["agent_pos"])
    nxt = va["agent_pos"][:, 1:].astype(np.int64)
    tv_cell = r["track_view"][np.arange(Nv)[:, None], nxt[..., 1] * G + nxt[..., 0]]   # [N, T]
    mg_all = MGm.memory_gain_table(err, sets, n_boot=args.n_boot, seed=args.seed)
    gate = MGm.sanity_gate(mg_all)
    mg_track = MGm.memory_gain_table(err, sets, extra_mask=tv_cell, n_boot=args.n_boot, seed=args.seed)
    mg_diff_track = MGm.paired_difference(mg_track, "predictive", "static", "MG")
    mg_diff_all = MGm.paired_difference(mg_all, "predictive", "static", "MG")

    # ---------------- bars ----------------
    beat = {b: {"predictive": where_acc[b]["predictive"], "static": where_acc[b]["static"],
                "pass": where_acc[b]["predictive"]["ci"][0] > where_acc[b]["static"]["ci"][1]} for b in BAR_BINS}
    a0p, a0s = where_acc["0"]["predictive"], where_acc["0"]["static"]
    agree0 = (a0p["ci"][0] <= a0s["ci"][1]) and (a0s["ci"][0] <= a0p["ci"][1])
    trj = None
    tr_path = os.path.join(os.path.dirname(args.out) or "results", "train_light_episodic.json")
    if os.path.exists(tr_path):
        trj = json.load(open(tr_path))
    ftj = None
    if finetune and finetune.get("results") and os.path.exists(finetune["results"]):
        ftj = json.load(open(finetune["results"]))
    beats_in = [b for b, e in where_acc.items() if b != "0" and e["predictive"]["ci"][0] > e["static"]["ci"][1]]
    bars = {
        "predictive_beats_static_3_5_and_6_10": {
            "pass": bool(all(v["pass"] for v in beat.values())),
            "rule": "light-cell accuracy: predictive 95% CI lower bound > static 95% CI upper bound in bins 3-5 and 6-10",
            "values": {b: {"predictive": v["predictive"]["mean"], "static": v["static"]["mean"]} for b, v in beat.items()}},
        "static_and_predictive_agree_at_0": {
            "pass": bool(agree0), "rule": "bin 0 (light in view): the two 95% CIs overlap",
            "values": {"predictive": a0p["mean"], "static": a0s["mean"]}},
        "train_under_15_min": {
            "pass": bool(trj is not None and trj["total_minutes"] < 15 and
                         (not finetune or (ftj is not None and ftj["total_minutes"] < 15))),
            "value": None if trj is None else trj["total_minutes"]} |
        ({"finetune_value": None if ftj is None else ftj["total_minutes"],
          "rule": "each run (M6 training; M6b predictor fine-tune) under 15 minutes"} if finetune else {}),
        "sanity_gate": {"pass": gate["pass"], "rule": gate["rule"]},
    }
    out = {
        "config": {"ckpt": args.ckpt, "data_prefix": args.data_prefix, "val_episodes": int(Nv),
                   "steps_per_episode": int(va["actions"].shape[1]), "n_boot": args.n_boot, "seed": args.seed,
                   "dev_episodes_for_step_mem_choice": ndev, "dev_split": "light_train (first episodes)",
                   "s_bins": [bin_label(*b) for b in S_BINS], "drift_k": list(DRIFT_K),
                   "light": "track of 5 plain floor cells (row or column segment in one room), drawn as a rail; "
                            "the light moves 1 cell per step and turns round at the track ends",
                   "belief_rule": "most confident probe vote among held latents (context t-1, t + every memory "
                                  "slot), at the latent's pose + probed offset (key-horizon rule)",
                   "newest_rule": "secondary: among held latents whose probe argmax is a light offset, the one "
                                  "standing for the latest time (static: write time; predictive: now) wins; falls "
                                  "back to the most confident vote",
                   "probe": "linear multinomial logistic, 26 classes (25 offsets + no light), fit on all "
                            "light_train frames, standardised with train statistics",
                   "bootstrap": "cluster bootstrap over val episodes, 95% percentile intervals",
                   "step_mem_rule": "choose the variant with the higher mean in-slot light-state accuracy over "
                                    "k = 1..10 among variants whose light-free decoder accuracy at k=40 is >= 0.95 "
                                    "x its value at k=0 (dev episodes from the training split); else remedy (a)",
                   "step_mem_chosen": chosen, "remedy": remedy,
                   "training": None if trj is None else {k: trj.get(k) for k in (
                       "params", "train_minutes", "total_minutes", "steps_done", "stopped_early", "peak_rss_mb")},
                   } |
                  ({"readouts": readouts} if readouts != "fit" else {}) |
                  ({"finetune": None if ftj is None else {k: ftj.get(k) for k in (
                      "base_ckpt", "steps_planned", "steps_done", "wall_clock_guard_fired", "train_minutes",
                      "total_minutes", "peak_rss_mb", "encoder_unchanged")}} if finetune else {}),
        "content_probe": content,
        "light_decoder_val": decoder_scores,
        "predictor_next_light": predictor_check,
        "context_decodability": context_probe,
        "stepped_light_slots_val": stepped_light_table(r["drift"]),
        "dev_step_mem_choice": dev,
        "drift_val": drift_table(r["drift"]),
        "where_is_light_acc": where_acc,
        "where_is_light_dist": where_dist,
        "predictive_minus_static_acc": diff,
        "bins_where_predictive_beats_static_nonoverlap": beats_in,
        "revisit_gain_all": MGm.strip_boot(mg_all),
        "revisit_gain_track_visible": MGm.strip_boot(mg_track),
        "mg_predictive_minus_static_track_visible": mg_diff_track,
        "mg_predictive_minus_static_all": mg_diff_all,
        "sanity_gate": gate,
        "overall_mean_error": {k: float(v.mean()) for k, v in err.items()},
        "bars": bars,
        "seconds": time.time() - t0,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)

    # ---------------- report ----------------
    names = ("static", "predictive", "last_seen", "oracle_dynamics", "static_newest", "predictive_newest",
             "context_only")
    print("\nWHERE IS THE LIGHT NOW? exact-cell accuracy [95% CI] by steps since seen")
    for b, e in where_acc.items():
        print(f"{b:>6} n={e['n']:5d} | " + " | ".join(f"{n} {e[n]['mean']:.3f} [{e[n]['ci'][0]:.3f},{e[n]['ci'][1]:.3f}]"
                                                    for n in names))
    print("\nmean cell distance")
    for b, e in where_dist.items():
        print(f"{b:>6} | " + " | ".join(f"{n} {e[n]['mean']:.2f}" for n in names))
    print("\nVAL DRIFT")
    for k, e in out["drift_val"].items():
        print(k, json.dumps(e))
    print("\nREVISIT GAIN (target view contains the track)")
    for b, e in mg_track.items():
        print(f"{b:>6} n_rev {e['n_rev']} | " + " | ".join(
            f"{n} {e[n]['E_rev']:.3f}/{e[n]['E_ctrl']:.3f} MG {e[n]['MG']:+.3f}" for n in err) +
              f" | pred-static MG {mg_diff_track[b]['diff']:+.4f} {mg_diff_track[b]['ci']}")
    print(f"sanity gate {'PASS' if gate['pass'] else 'FAIL'}")
    for k, b in bars.items():
        print(f"BAR {k:44s} {'PASS' if b['pass'] else 'FAIL'}")
    print(f"wrote {args.out} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
