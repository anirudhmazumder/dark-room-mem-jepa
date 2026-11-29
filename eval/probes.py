"""Linear probes on frozen features (no gradients ever reach the world model).

All probes standardise features with statistics from the fit split only.
"""

from __future__ import annotations

import numpy as np
import torch


def _standardise(X_fit: np.ndarray, X_test: np.ndarray):
    mu = X_fit.mean(0)
    sd = X_fit.std(0) + 1e-6
    return (X_fit - mu) / sd, (X_test - mu) / sd


def ridge_probe(X_fit, Y_fit, X_test, Y_test, alpha: float = 1e-2) -> dict:
    """Closed-form ridge regression ``Y ~ X`` (with bias). Returns predictions, R^2 and MAE."""
    Xf, Xt = _standardise(np.asarray(X_fit, np.float64), np.asarray(X_test, np.float64))
    Yf = np.asarray(Y_fit, np.float64)
    Yt = np.asarray(Y_test, np.float64)
    Xf1 = np.hstack([Xf, np.ones((len(Xf), 1))])
    Xt1 = np.hstack([Xt, np.ones((len(Xt), 1))])
    reg = alpha * len(Xf) * np.eye(Xf1.shape[1])
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Xf1.T @ Xf1 + reg, Xf1.T @ Yf)
    pred = Xt1 @ W
    base = np.broadcast_to(Yf.mean(0), Yt.shape)
    ss_res = ((Yt - pred) ** 2).sum(0)
    ss_tot = ((Yt - Yt.mean(0)) ** 2).sum(0)
    return {
        "pred": pred,
        "r2": (1 - ss_res / ss_tot).tolist(),
        "mae": np.abs(Yt - pred).mean(0).tolist(),
        "baseline_r2": (1 - ((Yt - base) ** 2).sum(0) / ss_tot).tolist(),
        "baseline_mae": np.abs(Yt - base).mean(0).tolist(),
    }


def logistic_probe(X_fit, y_fit, X_test, y_test, n_classes: int, balanced: bool = False,
                   l2: float = 1e-4, iters: int = 200) -> dict:
    """Multinomial logistic regression trained with L-BFGS on CPU.

    Returns accuracy, balanced accuracy, and the majority-class baseline for both.
    """
    Xf, Xt = _standardise(np.asarray(X_fit, np.float64), np.asarray(X_test, np.float64))
    Xf = torch.tensor(Xf, dtype=torch.float32)
    Xt = torch.tensor(Xt, dtype=torch.float32)
    yf = torch.tensor(np.asarray(y_fit), dtype=torch.long)
    yt = np.asarray(y_test).astype(np.int64)
    counts = torch.bincount(yf, minlength=n_classes).float()
    weight = (counts.sum() / (n_classes * counts.clamp(min=1))) if balanced else None
    lin = torch.nn.Linear(Xf.shape[1], n_classes)
    opt = torch.optim.LBFGS(lin.parameters(), lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lin(Xf), yf, weight=weight) + l2 * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        pred = lin(Xt).argmax(1).numpy()
    majority = int(torch.bincount(yf, minlength=n_classes).argmax())
    base = np.full_like(yt, majority)
    return {
        "accuracy": float((pred == yt).mean()),
        "balanced_accuracy": balanced_accuracy(yt, pred, n_classes),
        "baseline_accuracy": float((base == yt).mean()),
        "baseline_balanced_accuracy": balanced_accuracy(yt, base, n_classes),
        "majority_class": majority,
    }


def balanced_accuracy(y, pred, n_classes: int) -> float:
    recalls = [float((pred[y == c] == c).mean()) for c in range(n_classes) if (y == c).any()]
    return float(np.mean(recalls))


# --------------------------------------------------------------------------- #
# Content probes: what per-episode content (key, rugs, walls) a frozen latent keeps
# --------------------------------------------------------------------------- #
# Per view-cell classes. Labels come from the game (rebuilt from each episode's
# seed) and are probe targets only; they never reach the world model.
CELL_FLOOR, CELL_WALL, CELL_RUG_A, CELL_RUG_B, CELL_RUG_C, CELL_KEY, CELL_OUTSIDE = range(7)
N_CELL_CLASSES = 7
RUG_CLASSES = (CELL_RUG_A, CELL_RUG_B, CELL_RUG_C)
VIEW = 5
CENTRE_CELLS = [12]
INNER8_CELLS = [r * VIEW + c for r in range(1, 4) for c in range(1, 4) if (r, c) != (2, 2)]
OUTER16_CELLS = [r * VIEW + c for r in range(VIEW) for c in range(VIEW) if r in (0, 4) or c in (0, 4)]
CELL_GROUPS = {"centre": CENTRE_CELLS, "inner8": INNER8_CELLS, "outer16": OUTER16_CELLS}
KEY_AGGREGATES = ("key_under_agent", "key_inner3x3", "key_in_view")


def view_cell_labels(d) -> tuple[np.ndarray, int]:
    """True 5x5 view-cell classes ``[N, T+1, 5, 5]`` for a collected dataset.

    Rebuilds each episode's map from its seed and reads the cells around the
    recorded agent position. Returns the labels and the number of frames whose
    re-rendered crop does not match the stored observation (should be 0).
    """
    from game import render as R
    from game.dark_room import DarkRoom

    N, Tp1 = d["obs"].shape[:2]
    lab = np.zeros((N, Tp1, VIEW, VIEW), np.int64)
    mismatches = 0
    for i in range(N):
        env = DarkRoom(seed=int(d["seeds"][i]), spawn_near_key=bool(d["spawn_near_key"][i]),
                       max_steps=Tp1 + 1, pickup_enabled=False)
        env.reset()
        g = env.grid_size
        r = VIEW // 2
        code = np.full((g + 2 * r, g + 2 * r), CELL_OUTSIDE, np.int64)
        c = env.cells.astype(np.int64)
        m = np.full_like(c, CELL_FLOOR)
        m[c == R.WALL] = CELL_WALL
        m[c == R.RUG_A] = CELL_RUG_A
        m[c == R.RUG_B] = CELL_RUG_B
        m[c == R.RUG_C] = CELL_RUG_C
        m[c == R.KEY] = CELL_KEY
        code[r:-r, r:-r] = m
        padded = R.pad_map(env.base_map())
        for t in range(Tp1):
            x, y = (int(v) for v in d["agent_pos"][i, t])
            lab[i, t] = code[y:y + VIEW, x:x + VIEW]
            if not np.array_equal(R.crop_view(padded, (x, y)), d["obs"][i, t]):
                mismatches += 1
    return lab, mismatches


def key_aggregates(lab: np.ndarray) -> np.ndarray:
    """``[..., 5, 5]`` cell labels -> ``[M, 3]`` float: key under agent / in inner 3x3 / anywhere in view."""
    f = lab.reshape(-1, VIEW, VIEW)
    return np.stack([f[:, 2, 2] == CELL_KEY,
                     (f[:, 1:4, 1:4] == CELL_KEY).any((1, 2)),
                     (f == CELL_KEY).any((1, 2))], 1).astype(np.float32)


def _bal_acc_binary(pred: np.ndarray, y: np.ndarray) -> float:
    y = y.astype(bool)
    pred = pred.astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    return float(0.5 * (pred[y].mean() + (~pred[~y]).mean()))


def content_probe(X_fit, lab_fit, X_test, kind: str = "linear", epochs: int = 40, seed: int = 0,
                  hidden: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Joint probe on frozen features: 25 per-cell 7-way softmax heads + 3 binary key aggregates.

    Class-balanced cross-entropy per cell (weights capped at 50) and
    positive-weighted BCE for the aggregates, Adam on CPU. ``kind`` is ``linear``
    or ``mlp`` (two hidden layers of ``hidden``). Returns per-cell class
    probabilities ``[M, 25, 7]`` and aggregate logits ``[M, 3]`` on ``X_test``.
    """
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    Xf, Xt = _standardise(np.asarray(X_fit, np.float64), np.asarray(X_test, np.float64))
    Xf = torch.tensor(Xf, dtype=torch.float32)
    Xt = torch.tensor(Xt, dtype=torch.float32)
    L = torch.from_numpy(np.asarray(lab_fit).reshape(len(Xf), VIEW * VIEW)).long()
    A = torch.from_numpy(key_aggregates(np.asarray(lab_fit)))
    nc = VIEW * VIEW
    nout = nc * N_CELL_CLASSES + A.shape[1]
    F = Xf.shape[1]
    if kind == "linear":
        net = torch.nn.Linear(F, nout)
    elif kind == "mlp":
        net = torch.nn.Sequential(torch.nn.Linear(F, hidden), torch.nn.GELU(),
                                  torch.nn.Linear(hidden, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, nout))
    else:
        raise ValueError(kind)
    W = torch.zeros(nc, N_CELL_CLASSES)
    for h in range(nc):
        cnt = torch.bincount(L[:, h], minlength=N_CELL_CLASSES).float()
        present = cnt > 0
        W[h, present] = (cnt.sum() / (present.sum() * cnt[present])).clamp(max=50.0)
    prev = A.mean(0)
    pos_w = ((1 - prev) / prev.clamp(min=1e-4)).clamp(max=50.0)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3 if kind == "linear" else 1e-3, weight_decay=1e-4)
    n, bs = len(Xf), 512
    nb = max(1, n // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * nb)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for b in range(nb):
            idx = perm[b * bs:(b + 1) * bs]
            out = net(Xf[idx])
            lg = out[:, :nc * N_CELL_CLASSES].reshape(-1, nc, N_CELL_CLASSES)
            yy = L[idx]
            ce = sum(torch.nn.functional.cross_entropy(lg[:, h], yy[:, h], weight=W[h]) for h in range(nc)) / nc
            bce = torch.nn.functional.binary_cross_entropy_with_logits(out[:, nc * N_CELL_CLASSES:], A[idx],
                                                                       pos_weight=pos_w)
            loss = ce + bce
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        out = net(Xt)
        prob = out[:, :nc * N_CELL_CLASSES].reshape(-1, nc, N_CELL_CLASSES).softmax(-1).numpy()
        agg = out[:, nc * N_CELL_CLASSES:].numpy()
    return prob, agg


def score_content(prob: np.ndarray, agg: np.ndarray, lab_test: np.ndarray) -> dict:
    """Balanced accuracies of a content probe on held-out frames.

    * key aggregates (under agent, inner 3x3, anywhere in view): logit > 0;
    * per group (centre / inner8 / outer16): rug-present and wall balanced
      accuracy computed per cell (argmax over the 7 classes falls in that class
      set) and averaged over the group's cells; key per cell likewise; rug colour
      accuracy among true rug cells (3-way argmax over the rug classes), pooled.
    """
    Lc = np.asarray(lab_test).reshape(len(prob), VIEW * VIEW)
    A = key_aggregates(np.asarray(lab_test))
    pred = prob.argmax(-1)
    res = {}
    for j, name in enumerate(KEY_AGGREGATES):
        res[name] = {"bal_acc": _bal_acc_binary(agg[:, j] > 0, A[:, j]), "prevalence": float(A[:, j].mean())}
    for gname, cells in CELL_GROUPS.items():
        r = {}
        for name, cls in (("rug_present", RUG_CLASSES), ("wall", (CELL_WALL,)), ("key", (CELL_KEY,))):
            per = [_bal_acc_binary(np.isin(pred[:, c], cls), np.isin(Lc[:, c], cls)) for c in cells]
            per = [v for v in per if np.isfinite(v)]
            r[f"{name}_bal_acc"] = float(np.mean(per)) if per else float("nan")
            r[f"{name}_prevalence"] = float(np.isin(Lc[:, cells], cls).mean())
        yr = Lc[:, cells].ravel()
        m = np.isin(yr, RUG_CLASSES)
        pc = prob[:, cells][..., list(RUG_CLASSES)].reshape(-1, len(RUG_CLASSES)).argmax(-1) + RUG_CLASSES[0]
        r["rug_colour_acc_given_rug"] = float((pc[m] == yr[m]).mean()) if m.any() else float("nan")
        res[gname] = r
    return res
