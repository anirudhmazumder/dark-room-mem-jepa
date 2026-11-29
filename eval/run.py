"""Mini-eval (M3): revisit memory gain, sanity gate, memory horizon.

    python -m eval.run      ->  results/sanity.json, results/memory_gain.json, results/memory_horizon.json

Loads ``checkpoints/wm_none.pt`` and ``checkpoints/wm_episodic.pt`` and
``data/val.npz``. Four predictors of the next latent:

* ``none``      the no-memory world model (its own encoder's latent space);
* ``episodic``  the episodic-memory world model (its own latent space), memory
                read at the oracle pose of step t, holding frames <= t;
* ``copy_last`` ``z_hat_{t+1} = z_t`` (episodic model's encoder);
* ``oracle``    ``z_hat_{t+1}`` = the latent stored the last time (<= t) the agent
                stood on the cell it is about to enter; copy-last on first visits
                (episodic model's encoder). It peeks at the true next pose, which is
                what makes it an oracle.

The sanity gate (copy-last MG ~ 0, oracle MG clearly > 0) must pass before any
other number counts; this script exits with status 1 if it fails. Definitions:
``eval/memory_gain.py`` and ``eval/horizon.py``. Ground truth (visit gaps, key
position, view contents) is used only to select steps and as probe targets.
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

from brain.memory import K_EPISODIC, READ_OFFSETS, last_visit_table  # noqa: E402
from brain.train import episode_memory  # noqa: E402
from brain.world_model import WorldModel  # noqa: E402
from eval import horizon as H  # noqa: E402
from eval import memory_gain as MGm  # noqa: E402
from eval.probes import CELL_KEY, RUG_CLASSES, view_cell_labels  # noqa: E402

PREDICTORS = ("none", "episodic", "copy_last", "oracle")


@torch.no_grad()
def encode_predict(model: WorldModel, d: dict, device, use_memory: bool, B: int = 50):
    zs, preds = [], []
    N = len(d["obs"])
    for i in range(0, N, B):
        o = torch.from_numpy(d["obs"][i:i + B]).to(device)
        a = torch.from_numpy(d["actions"][i:i + B].astype(np.int64)).to(device)
        z = model.encode(o)
        mem = mm = None
        if use_memory:
            pos = torch.from_numpy(d["agent_pos"][i:i + B].astype(np.int64)).to(device)
            lv = last_visit_table(pos)
            mem, mm = episode_memory(z, lv, pos)
        preds.append(model.predict_episodes(z, a, mem, mm).cpu())
        zs.append(z.cpu())
    return torch.cat(zs).numpy().astype(np.float64), torch.cat(preds).numpy().astype(np.float64)


def oracle_prediction(z: np.ndarray, agent_pos: np.ndarray, lv: np.ndarray, grid: int = 12) -> np.ndarray:
    """``[N, T, D]``: the stored latent of the cell entered at t+1 (memory <= t), else ``z_t``."""
    N, T1, D = z.shape
    T = T1 - 1
    nxt = agent_pos[:, 1:].astype(np.int64)
    cell = nxt[..., 1] * grid + nxt[..., 0]                                 # [N, T]
    n = np.arange(N)[:, None]
    t = np.arange(T)[None]
    s = lv[n, t, cell].astype(np.int64)                                     # last visit <= t
    assert (s <= t).all()
    src = np.where(s >= 0, s, t)
    return z[n, src]


def train_info(path: str) -> dict:
    if not os.path.exists(path):
        return {"missing": path}
    with open(path) as f:
        tj = json.load(f)
    return {k: tj.get(k) for k in ("params", "train_minutes", "total_minutes", "steps_done", "stopped_early",
                                   "peak_rss_mb", "memory_read_seconds_lower_bound")} | {"source": path}


def fmt_ci(ci) -> str:
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def print_mg(title: str, table: dict, names=PREDICTORS):
    print(f"\n{title}")
    print(f"{'bin g':>7} {'n_rev':>6} {'n_ctrl':>6} | " + " | ".join(f"{n:^38}" for n in names))
    for lab, e in table.items():
        cells = []
        for n in names:
            x = e[n]
            cells.append(f"Er {x['E_rev']:.3f} Ec {x['E_ctrl']:.3f} MG {x['MG']:+.3f} {fmt_ci(x['MG_ci'])}")
        flag = "" if e["enough"] else "  (few samples)"
        print(f"{lab:>7} {e['n_rev']:6d} {e['n_ctrl']:6d} | " + " | ".join(cells) + flag)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--none-ckpt", default="checkpoints/wm_none.pt")
    ap.add_argument("--episodic-ckpt", default="checkpoints/wm_episodic.pt")
    ap.add_argument("--data", default="data/val.npz")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    device = get_device(args.device)
    d = dict(np.load(args.data))
    N, T1 = d["obs"].shape[:2]
    T = T1 - 1
    pos = d["agent_pos"].astype(np.int64)

    models = {"none": WorldModel.load(args.none_ckpt).to(device).eval(),
              "episodic": WorldModel.load(args.episodic_ckpt).to(device).eval()}
    assert models["none"].config["memory"] == "none" and models["episodic"].config["memory"] == "episodic"
    z, pred = {}, {}
    for name, m in models.items():
        z[name], pred[name] = encode_predict(m, d, device, use_memory=(name == "episodic"))
    lv = last_visit_table(torch.from_numpy(pos)).numpy()                    # [N, T+1, 144]
    # Leak guard: memory at step t only holds frames written at steps <= t.
    assert (lv.astype(np.int64) <= np.arange(T1)[None, :, None]).all()

    ze = z["episodic"]
    err = {
        "none": ((pred["none"] - z["none"][:, 1:]) ** 2).mean(-1),
        "episodic": ((pred["episodic"] - ze[:, 1:]) ** 2).mean(-1),
        "copy_last": ((ze[:, :-1] - ze[:, 1:]) ** 2).mean(-1),
        "oracle": ((oracle_prediction(ze, pos, lv) - ze[:, 1:]) ** 2).mean(-1),
    }
    sets = MGm.step_sets(d["visit_gap"], d["agent_pos"])

    # ---------------- revisit memory gain + sanity gate ----------------
    table = MGm.memory_gain_table(err, sets, n_boot=args.n_boot, seed=args.seed)
    gate = MGm.sanity_gate(table)
    # Secondary breakdown (evaluation-only ground truth): does a rug or the key
    # enter the flashlight at t+1? Labels rebuilt from each episode's seed.
    lab, mism = view_cell_labels(d)
    content_enters = MGm.entering_edge_has(lab, d["agent_pos"], tuple(RUG_CLASSES) + (CELL_KEY,))
    t_content = MGm.memory_gain_table(err, sets, extra_mask=content_enters, n_boot=args.n_boot, seed=args.seed)
    t_plain = MGm.memory_gain_table(err, sets, extra_mask=~content_enters, n_boot=args.n_boot, seed=args.seed)
    diff_main = MGm.paired_difference(table, "episodic", "none", "MG_rel")
    diff_content = MGm.paired_difference(t_content, "episodic", "none", "MG_rel")

    # ---------------- memory horizon ----------------
    n_fit = N // 2
    y = H.key_offset_labels(d["key_pos"], d["agent_pos"], d["key_visible"])
    since = d["steps_since_key_seen"].astype(np.int64)
    test = slice(n_fit, N)
    held_ctx = H.held_frames("context", None, T1)
    held_epi = H.held_frames("episodic", lv[test], T1)
    correct, probe_acc = {}, {}
    for name in ("none", "episodic"):
        D = z[name].shape[-1]
        prob = H.fit_key_probe(z[name][:n_fit].reshape(-1, D), y[:n_fit].ravel(),
                               z[name][test].reshape(-1, D)).reshape(N - n_fit, T1, -1)
        probe_acc[name] = {"frame_acc_26way": float((prob.argmax(-1) == y[test]).mean()),
                           "frame_acc_given_key_in_view": float((prob.argmax(-1) == y[test])[y[test] != H.NO_KEY].mean())}
        if name == "none":
            correct["none"] = H.belief_correct(prob, pos[test], d["key_pos"][test], held_ctx)
        else:
            correct["episodic"] = H.belief_correct(prob, pos[test], d["key_pos"][test], held_epi)
            correct["episodic_context_only"] = H.belief_correct(prob, pos[test], d["key_pos"][test], held_ctx)
    # Chance reference: always guess the most common key cell of the fit split.
    kp = d["key_pos"].astype(np.int64)
    cells, counts = np.unique(kp[:n_fit, 0], axis=0, return_counts=True)
    prior_cell = cells[counts.argmax()]
    correct["chance_prior_cell"] = (kp[test] == prior_cell).all(-1)
    hz = H.horizon_table(correct, since[test], n_boot=args.n_boot, seed=args.seed)

    # ---------------- bars (operationalised; see the JSON 'rule' strings) ----------------
    from_3 = [lab for lab in table if lab not in ("1-2",)]
    ep_pos = all(table[b]["episodic"]["MG_ci"][0] > 0 for b in from_3)
    none_small = all(table[b]["none"]["MG_rel"] < 0.25 * table[b]["episodic"]["MG_rel"] for b in from_3)
    none_below = all(diff_main[b]["ci"][0] > 0 for b in from_3)
    ep0 = hz["0"]["episodic"]["acc"]
    epi_high = all(hz[b]["episodic"]["acc"] >= 0.75 * ep0 for b in ("21-40", "41+"))
    none_chance = all(hz[b]["none"]["acc"] <= hz[b]["chance_prior_cell"]["acc"] + 0.05
                      for b in ("3-5", "6-10", "11-20", "21-40", "41+"))
    bars = {
        "sanity_gate": {"pass": gate["pass"], "rule": gate["rule"]},
        "episodic_MG_ci_excludes_0_from_3_5": {
            "pass": bool(ep_pos), "rule": "episodic MG 95% CI lower bound > 0 in every bin from 3-5 up (incl. 41+)",
            "values": {b: [table[b]["episodic"]["MG"], table[b]["episodic"]["MG_ci"]] for b in from_3}},
        "none_MG_near_0_and_far_below_episodic": {
            "pass": bool(none_small and none_below),
            "rule": "for every bin from 3-5 up: none MG_rel < 0.25 * episodic MG_rel (MG_rel = MG / E_ctrl, scale-free "
                    "since the two models have different latent spaces) and the paired bootstrap CI of "
                    "episodic MG_rel - none MG_rel excludes 0",
            "values": {b: {"none_MG_rel": table[b]["none"]["MG_rel"], "episodic_MG_rel": table[b]["episodic"]["MG_rel"],
                           "diff_ci": diff_main[b]["ci"]} for b in from_3}},
        "horizon_episodic_high_late": {
            "pass": bool(epi_high), "rule": "episodic belief accuracy at 21-40 and 41+ >= 0.75 x its accuracy at 0",
            "values": {b: hz[b]["episodic"]["acc"] for b in ("0", "21-40", "41+")}},
        "horizon_none_at_chance_beyond_context": {
            "pass": bool(none_chance),
            "rule": "none belief accuracy <= chance (most common key cell) + 0.05 in every bin from 3-5 up",
            "values": {b: [hz[b]["none"]["acc"], hz[b]["chance_prior_cell"]["acc"]]
                       for b in ("3-5", "6-10", "11-20", "21-40", "41+")}},
    }

    config = {
        "data": args.data, "episodes": N, "steps_per_episode": T, "n_boot": args.n_boot, "seed": args.seed,
        "bootstrap": "cluster bootstrap over episodes, 95% percentile intervals, same resamples for all predictors",
        "checkpoints": {"none": args.none_ckpt, "episodic": args.episodic_ckpt},
        "params": {k: m.n_params() for k, m in models.items()},
        "training": {k: train_info(os.path.join(args.out_dir, f"train_{k}.json")) for k in models},
        "memory": {"kind": "episodic, one slot per grid cell, overwrite", "read": "Manhattan <= 2 of the oracle pose",
                   "K": K_EPISODIC, "offsets": READ_OFFSETS, "contents_when_predicting_t+1": "frames written at steps <= t"},
        "g_bins": [MGm.bin_label(*b) for b in MGm.G_BINS], "t_stratum": MGm.T_STRATUM, "min_n_per_bin": MGm.MIN_N,
        "error": "mean over latent dims of squared error, per step",
        "revisit": "moving step whose target cell was last occupied g >= 2 steps earlier",
        "control": "moving step whose target cell was never visited before; matched on target-step strata of width "
                   f"{MGm.T_STRATUM}",
    }
    step_counts = {"moving_steps": int(sets["moved"].sum()), "revisit_steps": int(sets["revisit"].sum()),
                   "control_steps": int(sets["control"].sum()),
                   "content_enters_steps": int((content_enters & sets["moved"]).sum()),
                   "label_crop_mismatches": int(mism)}
    os.makedirs(args.out_dir, exist_ok=True)
    mg_json = {
        "config": config, "step_counts": step_counts,
        "overall_mean_error": {k: float(v.mean()) for k, v in err.items()},
        "main": MGm.strip_boot(table),
        "paired_diff_MG_rel_episodic_minus_none": diff_main,
        "secondary_content_enters_view": {
            "note": "SECONDARY breakdown. Both revisit and control steps restricted to moving steps where a rug or "
                    "the key is in the row/column of cells entering the flashlight at t+1 (ground truth used for "
                    "evaluation only).",
            "table": MGm.strip_boot(t_content),
            "paired_diff_MG_rel_episodic_minus_none": diff_content},
        "secondary_plain_enters_view": {
            "note": "SECONDARY breakdown: complement of the above (only floor / wall / outside enters view).",
            "table": MGm.strip_boot(t_plain)},
        "bars": bars,
    }
    sanity_json = {"config": config, "gate": gate, "pass": gate["pass"],
                   "table": {lab: {k: e[k] for k in ("n_rev", "n_ctrl", "n_rev_dropped", "enough")}
                             | {p: e[p] for p in ("copy_last", "oracle")} for lab, e in MGm.strip_boot(table).items()}}
    hz_json = {"config": config | {"probe": "linear multinomial logistic (26 classes: 25 key offsets + no key), "
                                            "fit on the first half of val episodes, scored on the second half",
                                   "fit_episodes": n_fit, "test_episodes": N - n_fit,
                                   "s_bins": [H.bin_label(*b) for b in H.S_BINS],
                                   "beliefs": {"none": "context latents (t-1, t)",
                                               "episodic": "context + every memory slot at step t",
                                               "episodic_context_only": "extra: episodic encoder, context latents only",
                                               "chance_prior_cell": "always the most common key cell of the fit split"}},
               "probe_frame_accuracy": probe_acc, "table": hz,
               "bars": {k: bars[k] for k in ("horizon_episodic_high_late", "horizon_none_at_chance_beyond_context")}}
    for fn, obj in (("sanity.json", sanity_json), ("memory_gain.json", mg_json), ("memory_horizon.json", hz_json)):
        with open(os.path.join(args.out_dir, fn), "w") as f:
            json.dump(obj, f, indent=1)

    # ---------------- report ----------------
    print(f"val: {N} episodes x {T} steps; params none {config['params']['none']:,} "
          f"episodic {config['params']['episodic']:,}; steps: {step_counts}")
    print("overall one-step error: " + "  ".join(f"{k} {v.mean():.4f}" for k, v in err.items()))
    print_mg("REVISIT MEMORY GAIN (MG = E_ctrl - E_rev, 95% CI)", table)
    print_mg("SECONDARY: a rug or the key enters view at t+1 (evaluation-only ground truth)", t_content)
    print_mg("SECONDARY: only floor/wall enters view at t+1", t_plain)
    print("\nMG_rel (MG / E_ctrl): episodic - none, paired 95% CI")
    for b, v in diff_main.items():
        print(f"  {b:>6}: none {table[b]['none']['MG_rel']:+.3f}  episodic {table[b]['episodic']['MG_rel']:+.3f}  "
              f"diff {v['diff']:+.3f} {fmt_ci(v['ci'])}")
    print("\nMEMORY HORIZON (belief accuracy on held-out episodes, 95% CI)")
    print(f"  probe frame accuracy: {probe_acc}")
    names = list(correct)
    print(f"{'since':>6} {'n':>6} | " + " | ".join(f"{n:^28}" for n in names))
    for b, e in hz.items():
        print(f"{b:>6} {e['n']:6d} | " + " | ".join(f"{e[n]['acc']:.3f} [{e[n]['ci'][0]:.3f}, {e[n]['ci'][1]:.3f}]"
                                               .center(28) for n in names))
    print("\nSANITY GATE")
    for b, v in gate["per_bin"].items():
        if v["checked"]:
            print(f"  {b:>6}: copy-last MG {v['copy_last_MG']:+.4f} {fmt_ci(v['copy_last_MG_ci'])}  "
                  f"oracle MG {v['oracle_MG']:+.4f} {fmt_ci(v['oracle_MG_ci'])}  -> {'PASS' if v['pass'] else 'FAIL'}")
        else:
            print(f"  {b:>6}: not checked ({v['reason']})")
    for k, b in bars.items():
        print(f"BAR {k:42s} {'PASS' if b['pass'] else 'FAIL'}")
    print(f"wrote {args.out_dir}/sanity.json, memory_gain.json, memory_horizon.json ({time.time() - t0:.0f}s)")
    if not gate["pass"]:
        print("\n" + "!" * 72 + "\nSANITY GATE FAILED: copy-last / oracle memory gain is not as required. "
              "No other number in this run counts.\n" + "!" * 72, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
