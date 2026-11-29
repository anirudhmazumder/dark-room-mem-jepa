"""M3 ablation: pure JEPA (``--w-content 0``) trained with episodic memory from the start.

    python -m brain.train --memory episodic --w-content 0 --out checkpoints/ablate_pure_episodic.pt \
        --results results/train_ablate_pure_episodic.json
    python -m eval.ablation      ->  results/ablation_pure_jepa_memory.json

Question (DECISIONS D9): does having memory make per-episode content worth
encoding on its own, without the content term? Runs the M2b content probes
(linear and MLP, episode split, labels rebuilt from seeds) on the frozen latents
of: the ablation checkpoint, the main episodic checkpoint (w_content 200), the
no-memory checkpoint (w_content 200), and a randomly initialised encoder
(reference: what pixels give with no training at all). The pure-JEPA no-memory
numbers from D9 (48-dim model, M2 review) are quoted for context only; there is
no 64-dim pure no-memory checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from brain.device import get_device

import torch  # noqa: E402

from brain.world_model import WorldModel  # noqa: E402
from eval.probes import KEY_AGGREGATES, content_probe, score_content, view_cell_labels  # noqa: E402

D9_PURE_NO_MEMORY = {"source": "DECISIONS.md D9 (M2 review, 48-dim model, pure JEPA, no memory)",
                     "key_in_view_bal_acc": 0.65, "rug_bal_acc_range": [0.59, 0.68],
                     "random_init_encoder": "0.97+"}


@torch.no_grad()
def encode(model: WorldModel, obs: np.ndarray, device, B: int = 50) -> np.ndarray:
    return torch.cat([model.encode(torch.from_numpy(obs[i:i + B]).to(device)).cpu()
                      for i in range(0, len(obs), B)]).numpy().astype(np.float64)


def summary(r: dict) -> dict:
    return {"key_in_view": r["key_in_view"]["bal_acc"], "key_inner3x3": r["key_inner3x3"]["bal_acc"],
            "key_under_agent": r["key_under_agent"]["bal_acc"],
            "rug_present_inner8": r["inner8"]["rug_present_bal_acc"],
            "rug_present_outer16": r["outer16"]["rug_present_bal_acc"],
            "rug_colour_inner8": r["inner8"]["rug_colour_acc_given_rug"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ablation-ckpt", default="checkpoints/ablate_pure_episodic.pt")
    ap.add_argument("--episodic-ckpt", default="checkpoints/wm_episodic.pt")
    ap.add_argument("--none-ckpt", default="checkpoints/wm_none.pt")
    ap.add_argument("--data", default="data/val.npz")
    ap.add_argument("--train-json", default="results/train_ablate_pure_episodic.json")
    ap.add_argument("--out", default="results/ablation_pure_jepa_memory.json")
    ap.add_argument("--probe-epochs", type=int, default=40)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    device = get_device(args.device)
    d = dict(np.load(args.data))
    N = len(d["obs"])
    n_fit = N // 2
    lab, mism = view_cell_labels(d)
    Lf, Lt = lab[:n_fit].reshape(-1, 5, 5), lab[n_fit:].reshape(-1, 5, 5)

    models = {}
    for name, path in (("pure_jepa_episodic (ablation, w_content 0)", args.ablation_ckpt),
                       ("episodic (w_content 200)", args.episodic_ckpt),
                       ("none (w_content 200)", args.none_ckpt)):
        if os.path.exists(path):
            models[name] = WorldModel.load(path)
    torch.manual_seed(0)
    models["random_init_encoder (reference)"] = WorldModel()
    res = {}
    for name, m in models.items():
        m = m.to(device).eval()
        z = encode(m, d["obs"], device)
        D = z.shape[-1]
        Xf, Xt = z[:n_fit].reshape(-1, D), z[n_fit:].reshape(-1, D)
        res[name] = {}
        for kind in ("linear", "mlp"):
            prob, agg = content_probe(Xf, Lf, Xt, kind=kind, epochs=args.probe_epochs)
            res[name][kind] = summary(score_content(prob, agg, Lt))
        print(name)
        for kind in ("linear", "mlp"):
            print(f"  [{kind:6s}] " + "  ".join(f"{k} {v:.3f}" for k, v in res[name][kind].items()))
    train = None
    if os.path.exists(args.train_json):
        with open(args.train_json) as f:
            tj = json.load(f)
        train = {k: tj.get(k) for k in ("params", "train_minutes", "total_minutes", "steps_done", "final_val")}
    out = {"question": "Does memory make content worth encoding without the content term (D9)?",
           "config": {"data": args.data, "fit_episodes": n_fit, "test_episodes": N - n_fit,
                      "probe_epochs": args.probe_epochs, "label_crop_mismatches": int(mism),
                      "metric": "balanced accuracy (rug colour: accuracy among true rug cells)",
                      "checkpoints": {"ablation": args.ablation_ckpt, "episodic": args.episodic_ckpt,
                                      "none": args.none_ckpt}},
           "ablation_training": train, "content_probes": res, "d9_reference": D9_PURE_NO_MEMORY,
           "key_aggregates": list(KEY_AGGREGATES)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
