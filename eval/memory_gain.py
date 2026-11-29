"""Revisit memory gain ``MG = E_ctrl - E_rev`` (definition: plans/00-design.md).

Step convention: entry ``t`` (0..T-1) of an error array ``err[N, T]`` is the error
of predicting frame ``t+1`` from frames ``<= t``. The *target step* is ``t+1``.

* A **revisit** step re-enters, by actually moving, a cell last occupied ``g``
  steps ago with ``g >= 2`` (``visit_gap[t+1] >= 2`` and the pose changed). A stay
  is not a revisit; ``g = 1`` cannot happen on a moving step.
* A **control** step enters, by actually moving, a cell never visited before in
  the episode (``visit_gap[t+1] == -1``).
* Matching on time index: for each detour bin, control steps are reweighted so
  their distribution over target-step strata (``T_STRATUM`` steps wide) equals
  that of the revisit steps in the bin; revisit steps are averaged with the same
  stratum weights. Strata without any control step are dropped from both sides
  (counted in ``n_rev_dropped``). So ``E_rev`` and ``E_ctrl`` are compared at the
  same time-into-episode distribution, i.e. a gap-``g`` revisit (which needs
  ``t+1 >= g``) is compared to first visits equally deep into the episode.
* CIs: cluster bootstrap over episodes (steps within an episode are correlated);
  the same resamples are used for every predictor so differences are paired.

Ground truth (``visit_gap``, poses, view contents) is used here only to select
and split steps. It never enters a model.
"""

from __future__ import annotations

import numpy as np

G_BINS = ((1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, None))
T_STRATUM = 10
MIN_N = 30          # a bin "has enough samples" with >= MIN_N revisit and control steps


def bin_label(lo: int, hi: int | None) -> str:
    return f"{lo}+" if hi is None else f"{lo}-{hi}"


def step_sets(visit_gap: np.ndarray, agent_pos: np.ndarray) -> dict:
    """Per-step selections for target steps 1..T.

    Args:
        visit_gap: ``[N, T+1]`` steps since the cell was last occupied (-1 = first visit).
        agent_pos: ``[N, T+1, 2]``.
    Returns:
        dict of ``[N, T]`` arrays: ``gap``, ``moved``, ``revisit``, ``control``,
        ``t_target`` (= t+1).
    """
    gap = visit_gap[:, 1:].astype(np.int64)
    moved = np.any(agent_pos[:, 1:] != agent_pos[:, :-1], axis=-1)
    N, T = gap.shape
    return {
        "gap": gap,
        "moved": moved,
        "revisit": moved & (gap >= 2),
        "control": moved & (gap < 0),
        "t_target": np.broadcast_to(np.arange(1, T + 1), (N, T)),
    }


def _in_bin(gap, lo, hi):
    return (gap >= lo) & (gap <= hi) if hi is not None else (gap >= lo)


def _per_episode_sums(err: np.ndarray, sel: np.ndarray, strata: np.ndarray, n_strata: int):
    """Sum of ``err`` and count over selected steps, per episode and stratum: ``[N, S]`` each."""
    N = err.shape[0]
    s = np.zeros((N, n_strata))
    c = np.zeros((N, n_strata))
    for k in range(n_strata):
        m = sel & (strata == k)
        s[:, k] = np.where(m, err, 0.0).sum(1)
        c[:, k] = m.sum(1)
    return s, c


def _matched(rs, rc, cs, cc):
    """Stratum-matched E_rev, E_ctrl from aggregated sums/counts ``[..., S]``.

    Weights = revisit counts per stratum, restricted to strata that have control
    steps. Returns ``E_rev, E_ctrl, n_rev_used`` (arrays over the leading dims).
    """
    keep = (cc > 0) & (rc > 0)
    w = np.where(keep, rc, 0.0)
    wsum = w.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rev_mean = np.where(keep, rs / np.where(rc > 0, rc, 1), 0.0)
        ctrl_mean = np.where(keep, cs / np.where(cc > 0, cc, 1), 0.0)
        e_rev = (w * rev_mean).sum(-1) / wsum
        e_ctrl = (w * ctrl_mean).sum(-1) / wsum
    return e_rev, e_ctrl, wsum


def memory_gain_table(errors: dict, sets: dict, extra_mask: np.ndarray | None = None, n_boot: int = 1000,
                      seed: int = 0, g_bins=G_BINS, t_stratum: int = T_STRATUM, min_n: int = MIN_N) -> dict:
    """MG per detour bin for every predictor in ``errors`` (name -> ``[N, T]``).

    ``extra_mask`` (``[N, T]`` bool) further restricts both revisit and control
    steps (e.g. "a rug or the key enters view at t+1").
    Returns ``{bin_label: {"n_rev", "n_ctrl", "n_rev_dropped", "enough", <pred>: {...}}}``
    where each predictor entry has ``E_rev``, ``E_ctrl``, ``MG``, ``MG_rel`` (= MG / E_ctrl)
    and bootstrap 95% CIs ``*_ci``.
    """
    names = list(errors)
    N, T = next(iter(errors.values())).shape
    strata = (sets["t_target"] // t_stratum).astype(np.int64)
    n_strata = int(strata.max()) + 1
    rev_all = sets["revisit"].copy()
    ctrl = sets["control"].copy()
    if extra_mask is not None:
        rev_all &= extra_mask
        ctrl &= extra_mask
    rng = np.random.default_rng(seed)
    # Bootstrap weights: how many times each episode is drawn, [R, N].
    W = rng.multinomial(N, np.full(N, 1.0 / N), size=n_boot).astype(np.float64)
    out = {}
    for lo, hi in g_bins:
        rev = rev_all & _in_bin(sets["gap"], lo, hi)
        entry = {"n_rev": int(rev.sum()), "n_ctrl": int(ctrl.sum())}
        ent_ok = True
        for name in names:
            e = errors[name]
            rs, rc = _per_episode_sums(e, rev, strata, n_strata)
            cs, cc = _per_episode_sums(e, ctrl, strata, n_strata)
            er, ec, nused = _matched(rs.sum(0), rc.sum(0), cs.sum(0), cc.sum(0))
            ber, bec, _ = _matched(W @ rs, W @ rc, W @ cs, W @ cc)
            bmg = bec - ber
            with np.errstate(invalid="ignore", divide="ignore"):
                brel = bmg / bec
            ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]  # noqa: E731
            entry[name] = {
                "E_rev": float(er), "E_ctrl": float(ec), "MG": float(ec - er),
                "MG_rel": float((ec - er) / ec) if ec > 0 else float("nan"),
                "E_rev_ci": ci(ber), "E_ctrl_ci": ci(bec), "MG_ci": ci(bmg), "MG_rel_ci": ci(brel),
                "_boot_mg": bmg, "_boot_rel": brel,
            }
            entry["n_rev_used"] = int(nused)
            entry["n_rev_dropped"] = int(rev.sum() - nused)
        ent_ok = entry["n_rev"] >= min_n and entry["n_ctrl"] >= min_n
        entry["enough"] = bool(ent_ok)
        out[bin_label(lo, hi)] = entry
    return out


def paired_difference(table: dict, a: str, b: str, key: str = "MG_rel") -> dict:
    """Per bin: ``key[a] - key[b]`` with a paired bootstrap CI (same episode resamples)."""
    boot = {"MG": "_boot_mg", "MG_rel": "_boot_rel"}[key]
    res = {}
    for lab, e in table.items():
        d = e[a][boot] - e[b][boot]
        res[lab] = {"diff": float(e[a][key] - e[b][key]),
                    "ci": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]}
    return res


def strip_boot(table: dict) -> dict:
    """Drop the raw bootstrap arrays (for JSON)."""
    return {lab: {k: ({kk: vv for kk, vv in v.items() if not kk.startswith("_")} if isinstance(v, dict) else v)
                  for k, v in e.items()} for lab, e in table.items()}


def sanity_gate(table: dict, copy_name: str = "copy_last", oracle_name: str = "oracle") -> dict:
    """Gate: in every bin with enough samples, copy-last MG is ~0 (CI contains 0, or
    |MG| < 10% of the oracle's MG) and oracle MG is clearly positive (CI excludes 0)."""
    per_bin = {}
    ok = True
    n_checked = 0
    for lab, e in table.items():
        if not e["enough"]:
            per_bin[lab] = {"checked": False, "reason": f"fewer than {MIN_N} revisit or control steps"}
            continue
        n_checked += 1
        c, o = e[copy_name], e[oracle_name]
        copy_ci_has_0 = c["MG_ci"][0] <= 0 <= c["MG_ci"][1]
        copy_small = abs(c["MG"]) < 0.1 * o["MG"] if o["MG"] > 0 else False
        copy_ok = bool(copy_ci_has_0 or copy_small)
        oracle_ok = bool(o["MG_ci"][0] > 0)
        per_bin[lab] = {"checked": True, "copy_last_MG": c["MG"], "copy_last_MG_ci": c["MG_ci"],
                        "copy_last_ci_contains_0": bool(copy_ci_has_0),
                        "copy_last_abs_lt_10pct_oracle": bool(copy_small),
                        "oracle_MG": o["MG"], "oracle_MG_ci": o["MG_ci"],
                        "copy_ok": copy_ok, "oracle_ok": oracle_ok, "pass": copy_ok and oracle_ok}
        ok &= copy_ok and oracle_ok
    return {"pass": bool(ok and n_checked > 0), "bins_checked": n_checked, "per_bin": per_bin,
            "rule": "every bin with >= %d revisit and control steps: copy-last MG CI contains 0 or |MG| < 0.1 * "
                    "oracle MG; oracle MG 95%% CI excludes 0" % MIN_N}


def entering_edge_has(labels: np.ndarray, agent_pos: np.ndarray, classes) -> np.ndarray:
    """``[N, T]``: on a moving step t -> t+1, does the row/column of view cells that
    newly enters the flashlight at t+1 contain any of ``classes``?

    ``labels``: ``[N, T+1, 5, 5]`` view-cell classes (row = y, col = x, from
    ``eval.probes.view_cell_labels``). False on steps where the agent did not move.
    """
    d = agent_pos[:, 1:].astype(np.int64) - agent_pos[:, :-1].astype(np.int64)     # [N, T, 2]
    nxt = np.isin(labels[:, 1:], list(classes))                                     # [N, T, 5, 5]
    out = np.zeros(d.shape[:2], bool)
    out |= (d[..., 0] == 1) & nxt[..., :, 4].any(-1)
    out |= (d[..., 0] == -1) & nxt[..., :, 0].any(-1)
    out |= (d[..., 1] == 1) & nxt[..., 4, :].any(-1)
    out |= (d[..., 1] == -1) & nxt[..., 0, :].any(-1)
    return out
