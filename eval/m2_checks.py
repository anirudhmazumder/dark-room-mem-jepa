"""Milestone 2 checks on frozen validation latents.

    python -m eval.m2_checks --ckpt checkpoints/wm_none.pt   ->  results/m2_checks.json

* collapse: per-dimension std of z, effective rank (participation ratio of the
  covariance eigenvalues);
* linear probes, fitted on one half of the validation episodes and scored on the
  other half: agent (x, y) [R^2, MAE in cells], room id (3 classes) accuracy,
  key-in-view balanced accuracy, each next to a trivial baseline;
* one-step prediction MSE vs the copy-last-latent baseline, overall and split by
  first-visit / revisit target steps (a revisit is a *moving* re-entry with gap
  >= 2; a stay is not a revisit), by whether the agent moved, and on wall bumps
  (move action into a wall: the agent stays, so copy-last is exact there);
* content probes (M2b), linear and small-MLP, same episode split, balanced
  accuracy: key under agent / in inner 3x3 / anywhere in view; rug present, wall
  and key per view cell averaged over centre / inner 8 / outer 16; rug colour
  among true rug cells. Labels are rebuilt from each episode's seed.

Ground truth (agent position, room, key visibility, visit gaps, view-cell
contents) is used here only as probe targets and to split metrics; it never
enters the world model.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from brain.device import get_device

import torch  # noqa: E402

from brain.world_model import WorldModel  # noqa: E402
from eval.probes import (KEY_AGGREGATES, content_probe, logistic_probe, ridge_probe,  # noqa: E402
                         score_content, view_cell_labels)


@torch.no_grad()
def encode_and_predict(model: WorldModel, obs: np.ndarray, actions: np.ndarray, device, B: int = 16):
    zs, preds = [], []
    for i in range(0, len(obs), B):
        o = torch.from_numpy(obs[i:i + B]).to(device)
        a = torch.from_numpy(actions[i:i + B].astype(np.int64)).to(device)
        z = model.encode(o)
        zs.append(z.cpu())
        preds.append(model.predict_episodes(z, a).cpu())
    return torch.cat(zs).numpy().astype(np.float64), torch.cat(preds).numpy().astype(np.float64)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default="checkpoints/wm_none.pt")
    ap.add_argument("--data", default="data/val.npz")
    ap.add_argument("--out", default="results/m2_checks.json")
    ap.add_argument("--device", default=None)
    ap.add_argument("--probe-epochs", type=int, default=40, help="epochs for the content probes")
    args = ap.parse_args(argv)

    device = get_device(args.device)
    model = WorldModel.load(args.ckpt).to(device).eval()
    d = np.load(args.data)
    N, Tp1 = d["obs"].shape[:2]
    T = Tp1 - 1
    z, pred = encode_and_predict(model, d["obs"], d["actions"], device)     # [N,T+1,D], [N,T,D]
    D = z.shape[-1]

    # ---------------- collapse ----------------
    zf = z.reshape(-1, D)
    std = zf.std(0)
    ev = np.clip(np.linalg.eigvalsh(np.cov(zf.T)), 0, None)
    eff_rank = float(ev.sum() ** 2 / (ev ** 2).sum())
    collapse = {
        "z_std_per_dim": std.round(4).tolist(),
        "z_std_min": float(std.min()), "z_std_median": float(np.median(std)),
        "z_std_min_over_median": float(std.min() / np.median(std)),
        "effective_rank": eff_rank, "z_dim": D,
        "z_mean_abs_max": float(np.abs(zf.mean(0)).max()),
    }

    # ---------------- probes (episode split) ----------------
    n_fit = N // 2
    fit, test = slice(0, n_fit), slice(n_fit, N)
    Xf, Xt = z[fit].reshape(-1, D), z[test].reshape(-1, D)
    pos = d["agent_pos"].astype(np.float64)
    pp = ridge_probe(Xf, pos[fit].reshape(-1, 2), Xt, pos[test].reshape(-1, 2))
    err = np.abs(pp["pred"] - pos[test].reshape(-1, 2))
    base_err = np.abs(pos[fit].reshape(-1, 2).mean(0) - pos[test].reshape(-1, 2))
    pos_probe = {
        "r2_x": pp["r2"][0], "r2_y": pp["r2"][1],
        "mae_x": pp["mae"][0], "mae_y": pp["mae"][1],
        "mae_cells": float(err.mean()),                       # mean over x and y
        "mean_euclid_err_cells": float(np.sqrt((err ** 2).sum(1)).mean()),
        "frac_rounded_exact": float((np.round(pp["pred"]) == pos[test].reshape(-1, 2)).all(1).mean()),
        "baseline_mae_cells": float(base_err.mean()),
        "baseline_r2": pp["baseline_r2"],
    }
    room = d["room_id"].astype(np.int64)
    assert room.min() >= 0, "agent is never on a wall"
    rp = logistic_probe(Xf, room[fit].ravel(), Xt, room[test].ravel(), n_classes=3)
    kv = d["key_visible"].astype(np.int64)
    kp = logistic_probe(Xf, kv[fit].ravel(), Xt, kv[test].ravel(), n_classes=2, balanced=True)
    probes = {
        "split": {"fit_episodes": n_fit, "test_episodes": N - n_fit, "fit_frames": len(Xf), "test_frames": len(Xt)},
        "agent_pos": pos_probe,
        "room_id": {k: rp[k] for k in ("accuracy", "balanced_accuracy", "baseline_accuracy", "baseline_balanced_accuracy")},
        "key_visible": {k: kp[k] for k in ("accuracy", "balanced_accuracy", "baseline_accuracy", "baseline_balanced_accuracy")},
    }

    # ---------------- one-step prediction vs copy-last ----------------
    tgt = z[:, 1:]
    e_model = ((pred - tgt) ** 2).mean(-1)                    # [N, T]
    e_copy = ((z[:, :-1] - tgt) ** 2).mean(-1)
    gap = d["visit_gap"][:, 1:]
    moved = np.any(d["agent_pos"][:, 1:] != d["agent_pos"][:, :-1], axis=-1)
    move_act = d["actions"] < 4                               # up/down/left/right
    masks = {
        "all": np.ones_like(moved),
        "moved": moved,
        "not_moved": ~moved,
        "first_visit": gap < 0,
        "revisit": (gap >= 2) & moved,                        # moving re-entry; a stay is not a revisit
        "stay_action": d["actions"] == 4,
        "wall_bump": move_act & ~moved,                       # move action into a wall: nothing changes
        "t_ge_1": np.broadcast_to(np.arange(T) >= 1, moved.shape),   # full H=2 history
    }
    z_var = float(zf.var(0).mean())
    one_step = {"latent_var_per_dim": z_var}
    for k, m in masks.items():
        if m.sum() == 0:
            continue
        em, ec = float(e_model[m].mean()), float(e_copy[m].mean())
        one_step[k] = {"n": int(m.sum()), "mse_model": em, "mse_copy_last": ec,
                       "ratio_model_over_copy": (em / ec) if ec > 0 else None, "frac_steps_model_better": float((e_model[m] < e_copy[m]).mean())}

    # ---------------- content probes (M2b) ----------------
    lab, mism = view_cell_labels(d)
    Lf, Lt = lab[fit].reshape(-1, 5, 5), lab[test].reshape(-1, 5, 5)
    content = {"label_crop_mismatches": mism, "probe_epochs": args.probe_epochs}
    for kind in ("linear", "mlp"):
        prob, agg = content_probe(Xf, Lf, Xt, kind=kind, epochs=args.probe_epochs)
        content[kind] = score_content(prob, agg, Lt)

    def best(get):
        vals = {k: get(content[k]) for k in ("linear", "mlp")}
        k = max(vals, key=lambda q: vals[q])
        return vals[k], k, vals

    bars = {
        "params_lt_2M": {"value": model.n_params(), "bar": "< 2,000,000", "pass": model.n_params() < 2_000_000},
        "no_dead_dim": {"value": collapse["z_std_min_over_median"], "bar": "min/median per-dim std > 0.1",
                        "pass": collapse["z_std_min_over_median"] > 0.1},
        "effective_rank": {"value": eff_rank, "bar": f">= 10 of {D}", "pass": eff_rank >= 10},
        "pos_mae_cells": {"value": pos_probe["mae_cells"], "baseline": pos_probe["baseline_mae_cells"],
                          "bar": "< 1.0 cell and clearly better than baseline",
                          "pass": pos_probe["mae_cells"] < 1.0 and pos_probe["mae_cells"] < 0.5 * pos_probe["baseline_mae_cells"]},
        "room_accuracy": {"value": rp["accuracy"], "baseline": rp["baseline_accuracy"], "bar": "> 0.95",
                          "pass": rp["accuracy"] > 0.95},
        "one_step_below_copy_last": {"value": one_step["all"]["mse_model"], "copy_last": one_step["all"]["mse_copy_last"],
                                     "bar": "model MSE < copy-last MSE",
                                     "pass": one_step["all"]["mse_model"] < one_step["all"]["mse_copy_last"]},
        "one_step_below_copy_last_on_moved": {"value": one_step["moved"]["mse_model"],
                                              "copy_last": one_step["moved"]["mse_copy_last"],
                                              "bar": "model MSE < copy-last MSE on steps where the agent moved (extra)",
                                              "pass": one_step["moved"]["mse_model"] < one_step["moved"]["mse_copy_last"]},
    }
    for name, get, thr in (
            ("content_key_inner3x3", lambda r: r["key_inner3x3"]["bal_acc"], 0.90),
            ("content_key_in_view", lambda r: r["key_in_view"]["bal_acc"], 0.90),
            ("content_rug_present_inner8", lambda r: r["inner8"]["rug_present_bal_acc"], 0.90)):
        v, k, vals = best(get)
        bars[name] = {"value": v, "probe": k, "linear": vals["linear"], "mlp": vals["mlp"],
                      "bar": f">= {thr} balanced accuracy (best of linear / MLP probe)", "pass": bool(v >= thr)}
    train_json = os.path.join(os.path.dirname(args.out) or ".", f"train_{model.config.get('memory', 'none')}.json")
    if os.path.exists(train_json):
        with open(train_json) as f:
            tj = json.load(f)
        bars["train_minutes_lt_15"] = {"value": tj["train_minutes"], "total_minutes": tj["total_minutes"],
                                       "source": train_json, "bar": "< 15 min", "pass": tj["total_minutes"] < 15}
    else:
        bars["train_minutes_lt_15"] = {"value": None, "status": "missing", "source": train_json,
                                       "bar": "< 15 min (read from the training results file)", "pass": False}

    out = {"ckpt": args.ckpt, "data": args.data, "bars": bars, "all_pass": all(b["pass"] for b in bars.values()),
           "collapse": collapse, "probes": probes, "content_probes": content, "one_step": one_step}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)

    print(f"checkpoint {args.ckpt}: params {model.n_params():,}")
    print(f"collapse: per-dim std min {collapse['z_std_min']:.3f} median {collapse['z_std_median']:.3f} "
          f"(ratio {collapse['z_std_min_over_median']:.3f}); effective rank {eff_rank:.1f}/{D}")
    print(f"agent pos probe: MAE {pos_probe['mae_cells']:.3f} cells (baseline {pos_probe['baseline_mae_cells']:.3f}); "
          f"R2 x {pos_probe['r2_x']:.3f} y {pos_probe['r2_y']:.3f}; rounded exact {pos_probe['frac_rounded_exact']:.3f}")
    print(f"room probe: acc {rp['accuracy']:.4f} (majority {rp['baseline_accuracy']:.4f})")
    print(f"key-in-view probe: balanced acc {kp['balanced_accuracy']:.4f} (baseline {kp['baseline_balanced_accuracy']:.2f})")
    print(f"content probes (labels rebuilt from seeds, crop mismatches {mism}):")
    for kind in ("linear", "mlp"):
        r = content[kind]
        print(f"  [{kind:6s}] " + "  ".join(f"{a} {r[a]['bal_acc']:.3f}" for a in KEY_AGGREGATES))
        for g in ("centre", "inner8", "outer16"):
            x = r[g]
            print(f"  [{kind:6s}] {g:8s} rug {x['rug_present_bal_acc']:.3f}  colour|rug {x['rug_colour_acc_given_rug']:.3f}  "
                  f"wall {x['wall_bal_acc']:.3f}  key {x['key_bal_acc']:.3f}")
    for k in masks:
        if k in one_step:
            s = one_step[k]
            print(f"one-step [{k:>13}] n={s['n']:6d}  model {s['mse_model']:.4f}  copy-last {s['mse_copy_last']:.4f}  "
                  f"ratio {s['ratio_model_over_copy'] if s['ratio_model_over_copy'] is None else round(s['ratio_model_over_copy'], 3)}  model better on {s['frac_steps_model_better']:.1%}")
    for k, b in bars.items():
        val = "missing" if b["value"] is None else f"{b['value']:.4g}"
        extra = f" [{b['probe']}]" if "probe" in b else ""
        print(f"BAR {k:36s} {'PASS' if b['pass'] else 'FAIL'}  value={val}{extra}  ({b['bar']})")
    print(f"all bars pass: {out['all_pass']}  -> wrote {args.out}")


if __name__ == "__main__":
    main()
