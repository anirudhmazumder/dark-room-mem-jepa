"""Memory horizon: does the model still "have" the key's position k steps after it
last saw it? (definition: plans/m3-memory.md)

* One linear probe per model, on that model's frozen latents: latent -> 26 classes
  (key at one of the 25 view offsets, or "no key in view"). Fitted on one split of
  episodes, applied to the held-out split. Labels come from the game's ground
  truth (key position, agent position); probe targets only.
* The model's key belief at step t is the probe applied to every latent the model
  still has: for ``none``, the H = 2 latents of its context (steps t-1, t); for
  ``episodic``, the context plus every slot of its memory at step t (the latest
  latent per visited cell, written at steps <= t). Each latent votes for an
  absolute cell = its pose + its most probable key offset; the most confident vote
  wins.
* Score: predicted cell == true key cell, binned by steps since the key was last
  seen, over steps where the key has been seen at least once.
"""

from __future__ import annotations

import numpy as np
import torch

from eval.probes import _standardise

VIEW = 5
R = VIEW // 2
N_OFFSETS = VIEW * VIEW
NO_KEY = N_OFFSETS
S_BINS = ((0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, None))


def bin_label(lo, hi) -> str:
    if hi is None:
        return f"{lo}+"
    return str(lo) if lo == hi else f"{lo}-{hi}"


def key_offset_labels(key_pos: np.ndarray, agent_pos: np.ndarray, key_visible: np.ndarray) -> np.ndarray:
    """``[N, T+1]`` class: ``(dy+2)*5 + (dx+2)`` for the key's offset in view, else ``NO_KEY``."""
    d = key_pos.astype(np.int64) - agent_pos.astype(np.int64)
    inside = (np.abs(d) <= R).all(-1)
    assert np.array_equal(inside, key_visible.astype(bool)), "key_visible disagrees with the 5x5 window"
    cls = (d[..., 1] + R) * VIEW + (d[..., 0] + R)
    return np.where(inside, cls, NO_KEY)


def offset_xy(cls: np.ndarray) -> np.ndarray:
    """Offset class (0..24) -> ``(dx, dy)``."""
    return np.stack([cls % VIEW - R, cls // VIEW - R], -1)


def fit_key_probe(X_fit: np.ndarray, y_fit: np.ndarray, X_all: np.ndarray, l2: float = 1e-4,
                  iters: int = 300) -> np.ndarray:
    """Multinomial logistic regression (linear, L-BFGS, CPU, unweighted so the
    probabilities stay calibrated for the "most confident vote"). Returns class
    probabilities ``[M, 26]`` on ``X_all``."""
    Xf, Xa = _standardise(np.asarray(X_fit, np.float64), np.asarray(X_all, np.float64))
    Xf = torch.tensor(Xf, dtype=torch.float32)
    Xa = torch.tensor(Xa, dtype=torch.float32)
    yf = torch.tensor(np.asarray(y_fit), dtype=torch.long)
    torch.manual_seed(0)
    lin = torch.nn.Linear(Xf.shape[1], N_OFFSETS + 1)
    opt = torch.optim.LBFGS(lin.parameters(), lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lin(Xf), yf) + l2 * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return lin(Xa).softmax(-1).numpy()


def frame_votes(prob: np.ndarray, agent_pos: np.ndarray):
    """Per frame: confidence and absolute cell of its best key vote.

    Args:
        prob: ``[N, T+1, 26]`` probe probabilities.
        agent_pos: ``[N, T+1, 2]`` the pose at which each latent was seen (the
            stored pose for a memory slot).
    Returns:
        conf ``[N, T+1]``, cell ``[N, T+1, 2]``.
    """
    off = prob[..., :N_OFFSETS]
    best = off.argmax(-1)
    conf = np.take_along_axis(off, best[..., None], -1)[..., 0]
    cell = agent_pos.astype(np.int64) + offset_xy(best)
    return conf, cell


def held_frames(kind: str, last_visit: np.ndarray | None, T1: int) -> np.ndarray:
    """``[N, T+1 (step t), T+1 (frame s)]`` bool: which frames' latents the model holds at step t.

    ``context``: s in {t-1, t}. ``episodic``: context plus every memory slot at
    step t (``last_visit[n, t, cell]`` for written cells), all ``<= t``.
    """
    if kind == "context":
        tt = np.arange(T1)
        h = (tt[None, :] == tt[:, None]) | (tt[None, :] == tt[:, None] - 1)
        return h[None]
    assert kind == "episodic"
    N = last_visit.shape[0]
    h = np.zeros((N, T1, T1), bool)
    lv = last_visit.astype(np.int64)
    n_idx, t_idx, _ = np.nonzero(lv >= 0)
    h[n_idx, t_idx, lv[lv >= 0]] = True
    tt = np.arange(T1)
    h |= ((tt[None, :] == tt[:, None]) | (tt[None, :] == tt[:, None] - 1))[None]
    assert not (h & (tt[None, :] > tt[:, None])[None]).any(), "a model must not hold future frames"
    return h


def belief_correct(prob: np.ndarray, agent_pos: np.ndarray, key_pos: np.ndarray, held: np.ndarray) -> np.ndarray:
    """``[N, T+1]`` bool: the most confident vote among held latents hits the true key cell."""
    conf, cell = frame_votes(prob, agent_pos)
    N, T1 = conf.shape
    held = np.broadcast_to(held, (N, T1, T1))
    c = np.where(held, conf[:, None, :], -np.inf)          # [N, t, s]
    s_best = c.argmax(-1)                                   # [N, t]
    pred = np.take_along_axis(cell, s_best[..., None].repeat(2, -1), 1)   # [N, t, 2]
    return (pred == key_pos.astype(np.int64)).all(-1)


def horizon_table(correct: dict, since_seen: np.ndarray, n_boot: int = 1000, seed: int = 0,
                  s_bins=S_BINS) -> dict:
    """Accuracy per steps-since-seen bin for each belief in ``correct`` (name -> ``[N, T+1]`` bool),
    over steps where the key has been seen (``since_seen >= 0``). Bootstrap CIs over episodes."""
    N = since_seen.shape[0]
    rng = np.random.default_rng(seed)
    W = rng.multinomial(N, np.full(N, 1.0 / N), size=n_boot).astype(np.float64)
    out = {}
    for lo, hi in s_bins:
        m = (since_seen >= lo) & ((since_seen <= hi) if hi is not None else True) & (since_seen >= 0)
        cnt = m.sum(1).astype(np.float64)
        e = {"n": int(m.sum()), "n_episodes": int((cnt > 0).sum())}
        for name, corr in correct.items():
            hits = (corr & m).sum(1).astype(np.float64)
            acc = hits.sum() / max(cnt.sum(), 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                b = (W @ hits) / (W @ cnt)
            e[name] = {"acc": float(acc), "ci": [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]}
        out[bin_label(lo, hi)] = e
    return out
