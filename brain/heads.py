"""Offline readout heads on a frozen world model's latents (M4).

    python -m brain.heads --ckpt checkpoints/wm_episodic.pt   ->  checkpoints/heads_episodic.pt
    python -m brain.heads --ckpt checkpoints/wm_none.pt       ->  checkpoints/heads_none.pt

Both heads are trained on latents the frozen encoder produces from
``data/train.npz`` (no gradient ever reaches the world model: the latents are
computed under ``torch.no_grad`` and stored as plain tensors first) and scored on
``data/val.npz``. Labels come from the game's ground truth, which is fine for an
offline readout (like a reward head); the planner only ever applies the heads to
latents, never to ground truth.

* **Key detector** ``z -> 26 logits``: where the key is in the 5x5 view (offset
  class ``(dy+2)*5 + (dx+2)``, same as ``eval.horizon``) or class 25 = "not in
  view". :func:`goal_score` turns it into the planner's goal score: the
  probability that the key is under the agent, plus a smaller shaped term for
  the key being close.
* **Moved head** ``z -> 4 logits``: for each move action (up, down, left, right),
  does the agent's cell change if it takes that action now? (``stay`` never moves
  by definition.) Lets the planner dead-reckon imagined poses without a map.

``results/heads_<model>.json`` records the held-out accuracies.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from brain.device import get_device  # sets OMP / MPS-fallback env vars before torch import

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from brain.world_model import WorldModel  # noqa: E402

VIEW = 5
R = VIEW // 2
N_OFFSETS = VIEW * VIEW
NO_KEY = N_OFFSETS              # class 25
CENTRE = R * VIEW + R           # class 12: key under the agent
N_MOVES = 4                     # up, down, left, right (stay never moves)

# Manhattan distance of each offset class from the agent (classes 0..24).
_OFF_D = np.array([abs(c % VIEW - R) + abs(c // VIEW - R) for c in range(N_OFFSETS)], np.float32)


def key_offset_labels(key_pos: np.ndarray, agent_pos: np.ndarray) -> np.ndarray:
    """``[...]`` class of the key's offset in the 5x5 view (0..24) or ``NO_KEY``."""
    d = key_pos.astype(np.int64) - agent_pos.astype(np.int64)
    inside = (np.abs(d) <= R).all(-1)
    return np.where(inside, (d[..., 1] + R) * VIEW + (d[..., 0] + R), NO_KEY)


def mlp(d_in: int, d_out: int, hidden: int = 128) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                         nn.Linear(hidden, d_out))


class Heads(nn.Module):
    """Key detector + moved head on (standardised) latents of one world model."""

    def __init__(self, z_dim: int = 64, hidden: int = 128, near_weight: float = 0.3):
        super().__init__()
        self.config = dict(z_dim=z_dim, hidden=hidden, near_weight=near_weight)
        self.register_buffer("mu", torch.zeros(z_dim))
        self.register_buffer("sd", torch.ones(z_dim))
        self.key = mlp(z_dim, N_OFFSETS + 1, hidden)
        self.moved = mlp(z_dim, N_MOVES, hidden)
        near = torch.zeros(N_OFFSETS + 1)
        near[:N_OFFSETS] = torch.from_numpy(np.clip(1.0 - _OFF_D / 5.0, 0.0, None))
        near[CENTRE] = 0.0
        self.register_buffer("near", near)       # shaped weight per class (0 for centre and no-key)
        self.near_weight = near_weight

    def _n(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.mu) / self.sd

    def key_logits(self, z: torch.Tensor) -> torch.Tensor:
        """``[..., D] -> [..., 26]``."""
        return self.key(self._n(z))

    def moved_logits(self, z: torch.Tensor) -> torch.Tensor:
        """``[..., D] -> [..., 4]``: logit that each move action (0..3) changes the cell."""
        return self.moved(self._n(z))

    def p_moved(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """``[..., D], [...] long -> [...]`` probability that ``action`` changes the agent's cell (0 for stay)."""
        lg = self.moved_logits(z)
        a = action.long()
        p = torch.sigmoid(lg.gather(-1, a.clamp(max=N_MOVES - 1)[..., None])[..., 0])
        return torch.where(a < N_MOVES, p, torch.zeros_like(p))

    def goal_score(self, z: torch.Tensor) -> torch.Tensor:
        """``[..., D] -> [...]``: P(key under agent) + near_weight * sum_o P(key at o) * (1 - |o|_1 / 5)."""
        p = self.key_logits(z).softmax(-1)
        return p[..., CENTRE] + self.near_weight * (p * self.near).sum(-1)

    def save(self, path: str, extra: dict | None = None) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict(), "extra": extra or {}}, path)

    @classmethod
    def load(cls, path: str, map_location="cpu") -> "Heads":
        ck = torch.load(path, map_location=map_location, weights_only=True)
        h = cls(**ck["config"])
        h.load_state_dict(ck["state_dict"])
        h.extra = ck.get("extra", {})
        return h


def default_heads_path(ckpt: str) -> str:
    """``checkpoints/wm_episodic.pt -> checkpoints/heads_episodic.pt``."""
    d, b = os.path.split(ckpt)
    name = b[3:] if b.startswith("wm_") else b
    return os.path.join(d, "heads_" + name)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
@torch.no_grad()
def encode_split(model: WorldModel, obs: np.ndarray, device, chunk: int = 4096) -> torch.Tensor:
    """Frozen latents ``[N, T+1, D]`` (CPU float32) of a uint8 obs array ``[N, T+1, 20, 20, 3]``."""
    model.eval()
    N, T1 = obs.shape[:2]
    flat = obs.reshape(N * T1, *obs.shape[2:])
    out = [model.encode(torch.from_numpy(flat[i:i + chunk]).to(device)).cpu() for i in range(0, len(flat), chunk)]
    return torch.cat(out).reshape(N, T1, -1)


def split_labels(d) -> dict:
    """Ground-truth labels for one split (evaluation/readout targets only)."""
    pos = d["agent_pos"].astype(np.int64)
    key_cls = key_offset_labels(d["key_pos"], pos)                       # [N, T+1]
    a = d["actions"].astype(np.int64)                                    # [N, T]
    moved = np.any(pos[:, 1:] != pos[:, :-1], -1)                        # [N, T]
    return {"key": key_cls, "action": a, "moved": moved}


def fit_heads(z_fit: torch.Tensor, lab: dict, z_dim: int, epochs: int = 12, seed: int = 0,
              batch: int = 512, near_weight: float = 0.3, log=print) -> Heads:
    """Train both heads on frozen latents ``z_fit [N, T+1, D]`` with labels from :func:`split_labels`."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    heads = Heads(z_dim, near_weight=near_weight)
    zf = z_fit.reshape(-1, z_dim)
    heads.mu.copy_(zf.mean(0))
    heads.sd.copy_(zf.std(0) + 1e-6)
    # Key detector: every frame.
    yk = torch.from_numpy(lab["key"].reshape(-1)).long()
    # Moved head: frames 0..T-1 with a move action (stay never moves, not a training target).
    z_now = z_fit[:, :-1].reshape(-1, z_dim)
    a = torch.from_numpy(lab["action"].reshape(-1)).long()
    mv = torch.from_numpy(lab["moved"].reshape(-1)).float()
    sel = a < N_MOVES
    z_now, a, mv = z_now[sel], a[sel], mv[sel]
    n_block = float((mv == 0).sum())
    # Balance the rare wall bumps against free moves (they are ~3% of move actions).
    w_block = float(mv.sum()) / max(n_block, 1.0)
    log(f"  key frames {len(yk):,} (key in view {float((yk != NO_KEY).float().mean()):.3f}); "
        f"move samples {len(a):,}, blocked {int(n_block):,} (weight {w_block:.1f})")
    params = list(heads.key.parameters()) + list(heads.moved.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    nk, nm = len(yk), len(a)
    steps_per_epoch = max(1, nk // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps_per_epoch)
    for ep in range(epochs):
        pk = torch.randperm(nk, generator=g)
        pm = torch.randint(0, nm, (steps_per_epoch * batch,), generator=g)
        tot_k = tot_m = 0.0
        for i in range(steps_per_epoch):
            ik = pk[i * batch:(i + 1) * batch]
            im = pm[i * batch:(i + 1) * batch]
            lk = F.cross_entropy(heads.key_logits(zf[ik]), yk[ik])
            lg = heads.moved_logits(z_now[im]).gather(1, a[im][:, None])[:, 0]
            wt = torch.where(mv[im] > 0, torch.ones_like(lg), torch.full_like(lg, w_block))
            lm = (F.binary_cross_entropy_with_logits(lg, mv[im], reduction="none") * wt).sum() / wt.sum()
            loss = lk + lm
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot_k += float(lk.detach())
            tot_m += float(lm.detach())
        log(f"  epoch {ep + 1:2d}  key CE {tot_k / steps_per_epoch:.4f}  moved BCE {tot_m / steps_per_epoch:.4f}")
    heads.eval()
    return heads


@torch.no_grad()
def score_heads(heads: Heads, z: torch.Tensor, lab: dict) -> dict:
    """Held-out accuracies of both heads on latents ``z [N, T+1, D]``."""
    D = z.shape[-1]
    zf = z.reshape(-1, D)
    yk = lab["key"].reshape(-1)
    pk = heads.key_logits(zf).argmax(-1).numpy()
    inview = yk != NO_KEY
    under = yk == CENTRE
    pred_under = pk == CENTRE
    key = {
        "acc_26way": float((pk == yk).mean()),
        "acc_given_key_in_view": float((pk == yk)[inview].mean()),
        "acc_given_no_key": float((pk == yk)[~inview].mean()),
        "key_in_view_detect_bal_acc": float(0.5 * ((pk != NO_KEY)[inview].mean() + (pk == NO_KEY)[~inview].mean())),
        "under_agent_recall": float(pred_under[under].mean()) if under.any() else float("nan"),
        "under_agent_precision": float(under[pred_under].mean()) if pred_under.any() else float("nan"),
        "n_frames": int(len(yk)), "n_key_in_view": int(inview.sum()), "n_under_agent": int(under.sum()),
        "majority_baseline_acc": float((yk == NO_KEY).mean()),
    }
    a = lab["action"].reshape(-1)
    mv = lab["moved"].reshape(-1)
    zn = z[:, :-1].reshape(-1, D)
    sel = a < N_MOVES
    pm = (heads.p_moved(zn[sel], torch.from_numpy(a[sel])) > 0.5).numpy()
    y = mv[sel]
    bump = ~y
    moved = {
        "acc_move_actions": float((pm == y).mean()),
        "acc_free_moves": float((pm == y)[y].mean()),
        "acc_wall_bumps": float((pm == y)[bump].mean()) if bump.any() else float("nan"),
        "bal_acc": float(0.5 * ((pm == y)[y].mean() + (pm == y)[bump].mean())) if bump.any() else float("nan"),
        "n_move_actions": int(sel.sum()), "n_wall_bumps": int(bump.sum()),
        "always_moves_baseline_acc": float(y.mean()),
    }
    return {"key_detector": key, "moved_head": moved}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None, help="default: checkpoints/heads_<model>.pt")
    ap.add_argument("--results", default=None, help="default: results/heads_<model>.json")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    model = WorldModel.load(args.ckpt).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mem = model.config["memory"]
    out = args.out or default_heads_path(args.ckpt)
    res = args.results or os.path.join("results", f"heads_{mem}.json")
    tr = np.load(os.path.join(args.data, "train.npz"))
    va = np.load(os.path.join(args.data, "val.npz"))
    z_tr = encode_split(model, tr["obs"], device)
    z_va = encode_split(model, va["obs"], device)
    print(f"model {args.ckpt} (memory={mem}); encoded train {tuple(z_tr.shape)} val {tuple(z_va.shape)} "
          f"on {device} in {time.time() - t0:.1f}s")
    lab_tr, lab_va = split_labels(tr), split_labels(va)
    heads = fit_heads(z_tr, lab_tr, z_tr.shape[-1], epochs=args.epochs, seed=args.seed)
    sc_va = score_heads(heads, z_va, lab_va)
    sc_tr = score_heads(heads, z_tr, lab_tr)
    n_params = sum(p.numel() for n, p in heads.named_parameters())
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    heads.save(out, extra={"world_model": args.ckpt, "args": vars(args)})
    obj = {"world_model": args.ckpt, "memory": mem, "heads_ckpt": out, "params": n_params,
           "train_split": os.path.join(args.data, "train.npz"), "heldout_split": os.path.join(args.data, "val.npz"),
           "inputs": "frozen encoder latents (no gradient into the world model)",
           "labels": "game ground truth (offline readout targets only)",
           "heldout": sc_va, "train": sc_tr, "seconds": time.time() - t0}
    os.makedirs(os.path.dirname(res) or ".", exist_ok=True)
    with open(res, "w") as f:
        json.dump(obj, f, indent=1)
    k, m = sc_va["key_detector"], sc_va["moved_head"]
    print(f"held-out key detector: 26-way acc {k['acc_26way']:.4f} (majority {k['majority_baseline_acc']:.3f}); "
          f"given key in view {k['acc_given_key_in_view']:.4f}; key-in-view bal acc {k['key_in_view_detect_bal_acc']:.4f}; "
          f"under-agent recall {k['under_agent_recall']:.4f} precision {k['under_agent_precision']:.4f}")
    print(f"held-out moved head: move actions {m['acc_move_actions']:.4f} (always-moves {m['always_moves_baseline_acc']:.3f}); "
          f"free moves {m['acc_free_moves']:.4f}; wall bumps {m['acc_wall_bumps']:.4f} (n={m['n_wall_bumps']}); "
          f"bal acc {m['bal_acc']:.4f}")
    print(f"heads params {n_params:,}; saved {out} and {res} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
