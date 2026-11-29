"""Collect exploratory Dark Room trajectories with frequent revisits.

``python -m data.collect`` writes ``data/train.npz`` and ``data/val.npz`` (disjoint
seed ranges). Each file holds:

* ``obs``                 uint8 ``[N, T+1, 20, 20, 3]``  flashlight views
* ``actions``             int8  ``[N, T]``                action taken after obs t
* ``agent_pos``           int8  ``[N, T+1, 2]``           (x, y)  -- oracle pose (brain may use)
* ``key_pos``             int8  ``[N, T+1, 2]``           evaluation only
* ``key_visible``         bool  ``[N, T+1]``              evaluation only
* ``steps_since_key_seen`` int16 ``[N, T+1]``             evaluation only (-1 = never seen)
* ``room_id``             int8  ``[N, T+1]``              evaluation only (0 left, 1 right, 2 door)
* ``visit_gap``           int16 ``[N, T+1]``              steps since this cell was last
  occupied (-1 on a first visit); evaluation only
* ``seeds``               int64 ``[N]``,  ``spawn_near_key`` bool ``[N]``

Policy (data collection only; the brain never sees the true grid): a momentum
random walk, and with some probability per step a "return" segment that walks the
BFS shortest path on the true grid back to a cell occupied ``g`` steps ago, with
``g`` drawn uniformly from 5..80. With probability ``p_random`` per step the
policy instead takes a uniformly random action out of all five, so some moves run
into walls and fail (DECISIONS D10); a return segment interrupted this way replans
from wherever the agent ends up. ``p_random`` defaults to 0.15: the brief's 0.05
gave only ~0.75% wall-bump steps, 0.15 gives ~2.3% with the revisit-gap
distribution nearly unchanged. The key cannot be picked up
(``pickup_enabled=False``), so every episode lasts exactly ``T`` steps.

M6 stretch: ``python -m data.collect --moving-light --out-prefix data/light_``
writes ``data/light_train.npz`` / ``data/light_val.npz`` with the same seeds, sizes
and policy, in ``DarkRoom(moving_light=True)``. The light is placed after every
other draw and the policy never looks at it, so each episode has the same room
and the same agent path as the default dataset's episode with that seed; only
the light (and its rail) differ. Extra arrays (evaluation only): ``light_pos``
int8 ``[N, T+1, 2]``, ``light_visible`` bool, ``steps_since_light_seen`` int16,
``light_dir`` int8 ``[N, T+1, 2]``, ``light_track`` int8 ``[N, 5, 2]``.
Without ``--moving-light`` nothing changes.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import deque

import numpy as np

from game.dark_room import ACTION_DELTAS, N_ACTIONS, STAY, DarkRoom

TRAIN_SEED0 = 0
VAL_SEED0 = 1_000_000          # disjoint from any train seed range used here
POLICY_SEED_OFFSET = 7_919     # policy RNG is seeded separately from the env

MOVES = (0, 1, 2, 3)           # up, down, left, right
P_RANDOM = 0.15                # per-step prob. of a uniformly random action (wall bumps, D10)


def _bfs_dist(walkable: np.ndarray, target: tuple[int, int]) -> np.ndarray:
    """Grid distance from every cell to ``target`` (inf where unreachable)."""
    dist = np.full(walkable.shape, np.inf)
    tx, ty = target
    dist[ty, tx] = 0
    q = deque([(tx, ty)])
    while q:
        x, y = q.popleft()
        d = dist[y, x] + 1
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nx, ny = x + dx, y + dy
            if walkable[ny, nx] and dist[ny, nx] > d:
                dist[ny, nx] = d
                q.append((nx, ny))
    return dist


def _path_actions(walkable: np.ndarray, start: tuple[int, int], target: tuple[int, int]) -> list[int]:
    dist = _bfs_dist(walkable, target)
    x, y = start
    acts = []
    while (x, y) != tuple(target):
        for a in MOVES:
            dx, dy = ACTION_DELTAS[a]
            nx, ny = x + int(dx), y + int(dy)
            if dist[ny, nx] == dist[y, x] - 1:
                acts.append(a)
                x, y = nx, ny
                break
        else:  # pragma: no cover - grid is connected (tested in M1)
            break
    return acts


class ExplorePolicy:
    """Momentum random walk with occasional shortest-path returns to old cells."""

    def __init__(self, rng: np.random.Generator, p_keep: float = 0.75, p_stay: float = 0.04,
                 p_return: float = 0.07, gap_range: tuple[int, int] = (5, 80), p_random: float = P_RANDOM):
        self.rng = rng
        self.p_keep, self.p_stay, self.p_return = p_keep, p_stay, p_return
        self.gap_range = gap_range
        self.p_random = p_random

    def reset(self):
        self.last = int(self.rng.choice(MOVES))
        self.queue: list[int] = []
        self.target: tuple[int, int] | None = None
        self.replan = False

    def act(self, env: DarkRoom, history: list[tuple[int, int]]) -> int:
        t = len(history) - 1
        pos = history[-1]
        walk = env.walkable()
        if self.rng.random() < self.p_random:
            # Uniform over all five actions, walls included (wall bumps, D10). If a
            # return segment was running, replan it from the new position next step.
            a = int(self.rng.integers(0, N_ACTIONS))
            if self.queue:
                self.queue = []
                self.replan = True
            return a
        if self.replan:
            self.replan = False
            if self.target is not None and tuple(pos) != tuple(self.target):
                self.queue = _path_actions(walk, pos, self.target)
        if not self.queue and t >= self.gap_range[0] and self.rng.random() < self.p_return:
            g = int(self.rng.integers(self.gap_range[0], min(self.gap_range[1], t) + 1))
            target = history[t - g]
            if abs(target[0] - pos[0]) + abs(target[1] - pos[1]) >= 2:
                self.queue = _path_actions(walk, pos, target)
                self.target = target
        if self.queue:
            a = self.queue.pop(0)
            if a != STAY:
                self.last = a
            return a

        if self.rng.random() < self.p_stay:
            return STAY

        def free(a):
            dx, dy = ACTION_DELTAS[a]
            return bool(walk[pos[1] + int(dy), pos[0] + int(dx)])

        if self.rng.random() < self.p_keep and free(self.last):
            return self.last
        options = [a for a in MOVES if free(a)]
        # Prefer turning over reversing so the walk does not dither in place.
        reverse = {0: 1, 1: 0, 2: 3, 3: 2}[self.last]
        if len(options) > 1 and reverse in options and self.rng.random() < 0.7:
            options.remove(reverse)
        self.last = int(self.rng.choice(options))
        return self.last


LIGHT_KEYS = ("light_pos", "light_visible", "steps_since_light_seen", "light_dir")


def collect_episode(seed: int, T: int, spawn_near_key: bool, p_random: float = P_RANDOM,
                    moving_light: bool = False) -> dict:
    kw = {"moving_light": True} if moving_light else {}
    env = DarkRoom(seed=seed, spawn_near_key=spawn_near_key, max_steps=T + 1, pickup_enabled=False, **kw)
    policy = ExplorePolicy(np.random.default_rng(seed + POLICY_SEED_OFFSET), p_random=p_random)
    policy.reset()
    obs, info = env.reset()
    out = {k: [] for k in ("obs", "agent_pos", "key_pos", "key_visible", "steps_since_key_seen",
                           "room_id", "visit_gap") + (LIGHT_KEYS if moving_light else ())}
    actions = []
    last_seen: dict[tuple[int, int], int] = {}
    history = []

    def record(o, inf):
        t = inf["t"]
        p = tuple(inf["agent_pos"])
        out["obs"].append(o)
        out["agent_pos"].append(p)
        out["key_pos"].append(inf["key_pos"])
        out["key_visible"].append(inf["key_visible"])
        out["steps_since_key_seen"].append(inf["steps_since_key_seen"])
        out["room_id"].append(inf["room_id"])
        out["visit_gap"].append(t - last_seen[p] if p in last_seen else -1)
        if moving_light:
            for k in LIGHT_KEYS:
                out[k].append(inf[k])
        last_seen[p] = t
        history.append(p)

    record(obs, info)
    for _ in range(T):
        a = policy.act(env, history)
        obs, _, term, trunc, info = env.step(a)
        assert not term, "pickup is disabled; episodes must not terminate early"
        actions.append(a)
        record(obs, info)
    ep = {k: np.asarray(v) for k, v in out.items()}
    ep["actions"] = np.asarray(actions)
    if moving_light:
        ep["light_track"] = np.asarray(env.light_track)
    return ep


def collect(seeds, T: int = 100, near_key_frac: float = 0.5, p_random: float = P_RANDOM,
            moving_light: bool = False) -> dict:
    """Collect one episode per seed. ``spawn_near_key`` is drawn per seed."""
    seeds = np.asarray(seeds, dtype=np.int64)
    eps = []
    near = np.zeros(len(seeds), bool)
    for i, s in enumerate(seeds):
        near[i] = np.random.default_rng(int(s) + 2 * POLICY_SEED_OFFSET).random() < near_key_frac
        eps.append(collect_episode(int(s), T, bool(near[i]), p_random, moving_light))
    stack = lambda k: np.stack([e[k] for e in eps])  # noqa: E731
    extra = {}
    if moving_light:
        extra = {"light_pos": stack("light_pos").astype(np.int8),
                 "light_visible": stack("light_visible").astype(bool),
                 "steps_since_light_seen": stack("steps_since_light_seen").astype(np.int16),
                 "light_dir": stack("light_dir").astype(np.int8),
                 "light_track": stack("light_track").astype(np.int8)}
    return extra | {
        "obs": stack("obs").astype(np.uint8),
        "actions": stack("actions").astype(np.int8),
        "agent_pos": stack("agent_pos").astype(np.int8),
        "key_pos": stack("key_pos").astype(np.int8),
        "key_visible": stack("key_visible").astype(bool),
        "steps_since_key_seen": stack("steps_since_key_seen").astype(np.int16),
        "room_id": stack("room_id").astype(np.int8),
        "visit_gap": stack("visit_gap").astype(np.int16),
        "seeds": seeds,
        "spawn_near_key": near,
    }


def light_stats(d: dict) -> dict:
    """M6: how often the light is in view and how long it stays out of view."""
    vis = d["light_visible"]
    since = d["steps_since_light_seen"].astype(np.int64)
    out_seen = since[since > 0]
    bins = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, None)]
    hist = {}
    for lo, hi in bins:
        m = (out_seen >= lo) & ((out_seen <= hi) if hi is not None else True)
        hist[f"{lo}-{hi}" if hi is not None else f"{lo}+"] = int(m.sum())
    return {"frac_light_visible": float(vis.mean()),
            "frac_never_seen_yet": float((since < 0).mean()),
            "frac_episodes_light_ever_seen": float(vis.any(1).mean()),
            "steps_since_light_seen_hist_out_of_view": hist,
            "median_steps_since_seen_out_of_view": float(np.median(out_seen)) if out_seen.size else None}


def stats(d: dict) -> dict:
    gap = d["visit_gap"][:, 1:]                 # obs 0 is always a first visit
    moved = np.any(d["agent_pos"][:, 1:] != d["agent_pos"][:, :-1], axis=-1)
    rev = gap > 0
    rev_moved = rev & moved                      # re-entering a cell after leaving it
    move_act = d["actions"] < STAY
    bump = move_act & ~moved                     # move action into a wall: nothing changes
    edges = [1, 2, 5, 10, 20, 40, 60, 80, 101]
    hist, _ = np.histogram(gap[rev_moved], bins=edges)
    return {
        "episodes": int(d["obs"].shape[0]),
        "steps": int(gap.size),
        "frac_revisit_any": float(rev.mean()),
        "frac_revisit_after_moving": float(rev_moved.mean()),
        "frac_moved": float(moved.mean()),
        "frac_wall_bump": float(bump.mean()),
        "frac_wall_bump_of_move_actions": float(bump.sum() / max(1, move_act.sum())),
        "revisit_gap_hist": {f"{edges[i]}-{edges[i + 1] - 1}": int(hist[i]) for i in range(len(hist))},
        "frac_key_visible": float(d["key_visible"].mean()),
        "frac_spawn_near_key": float(d["spawn_near_key"].mean()),
        "action_counts": np.bincount(d["actions"].ravel(), minlength=N_ACTIONS).tolist(),
    }


def print_stats(name: str, s: dict) -> None:
    print(f"[{name}] episodes={s['episodes']} transitions={s['steps']}")
    print(f"  moved on {s['frac_moved']:.3f} of steps; revisit (any) {s['frac_revisit_any']:.3f}; "
          f"revisit after moving {s['frac_revisit_after_moving']:.3f}")
    print(f"  wall bumps (move action, did not move): {s['frac_wall_bump']:.4f} of steps "
          f"({s['frac_wall_bump_of_move_actions']:.4f} of move actions)")
    print(f"  key visible on {s['frac_key_visible']:.3f} of frames; spawn_near_key {s['frac_spawn_near_key']:.2f}")
    print(f"  action counts (up,down,left,right,stay): {s['action_counts']}")
    print("  revisit gap histogram (moving steps):")
    tot = max(1, sum(s["revisit_gap_hist"].values()))
    for k, v in s["revisit_gap_hist"].items():
        print(f"    {k:>7}: {v:7d} ({v / tot:5.1%}) " + "#" * int(60 * v / tot))


def save(path: str, d: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, **d)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--p-random", type=float, default=P_RANDOM,
                    help="per-step probability of a uniformly random action (wall bumps)")
    ap.add_argument("--moving-light", action="store_true", help="M6 stretch: DarkRoom(moving_light=True)")
    ap.add_argument("--out-prefix", default=None,
                    help="write <prefix>train.npz / <prefix>val.npz (default: <out-dir>/train.npz, val.npz)")
    args = ap.parse_args(argv)
    prefix = args.out_prefix if args.out_prefix is not None else os.path.join(args.out_dir, "")

    t0 = time.time()
    for name, seed0, n in (("train", TRAIN_SEED0, args.n_train), ("val", VAL_SEED0, args.n_val)):
        d = collect(np.arange(seed0, seed0 + n), T=args.T, p_random=args.p_random, moving_light=args.moving_light)
        path = f"{prefix}{name}.npz"
        save(path, d)
        print_stats(name, stats(d))
        if args.moving_light:
            ls = light_stats(d)
            print(f"  light visible on {ls['frac_light_visible']:.3f} of frames; seen at least once in "
                  f"{ls['frac_episodes_light_ever_seen']:.3f} of episodes; not seen yet on {ls['frac_never_seen_yet']:.3f}")
            print(f"  steps since light seen, out-of-view frames: {ls['steps_since_light_seen_hist_out_of_view']} "
                  f"(median {ls['median_steps_since_seen_out_of_view']})")
        print(f"  wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    print(f"collection took {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
