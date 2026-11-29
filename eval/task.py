"""Task success (M4): does the agent get back to a key it saw earlier?

    python -m eval.task      ->  results/task_success.json

Task episode (plans/00-design.md, DECISIONS D6), for each seed and detour length N:

1. ``DarkRoom(seed, spawn_near_key=True)`` with pickup switched off: the agent
   starts with the key in view.
2. **Detour**: a momentum random walk (``data.collect.ExplorePolicy`` with the
   shortest-path "return" segments disabled; seeded by (seed, N), identical for
   every agent) runs for at least N steps and until the key has been out of view
   for at least 5 consecutive steps. The agent observes every step (and writes
   memory, if it has memory switched on). This is an exploration policy outside
   the agent; it never aims at the key.
3. **Return**: pickup is switched on and the agent acts for up to 40 steps.
   Success = key picked up.

Agents (same seeds, same detours): ``episodic`` model with memory on;
``none`` model; ``episodic`` model with memory emptied and writes disabled
(the "toggle off" case); a uniform random policy. For reference only, the BFS
shortest-path length from the detour's end to the key on the true grid
(evaluation code, never inside an agent).

Seeds: a fixed block of val-range seeds (``TEST_SEED0 + i``, i < 100) for every N,
disjoint from training (0..1499) and from the dev block the planner was tuned on
(``DEV_SEED0``). All are reported; none are dropped.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from brain.device import get_device  # sets OMP / MPS-fallback env vars before torch import

import torch  # noqa: E402

from brain.agent import Agent  # noqa: E402
from brain.planner import PlannerConfig  # noqa: E402
from data.collect import ExplorePolicy, _bfs_dist  # noqa: E402
from game.dark_room import DarkRoom  # noqa: E402

TEST_SEED0 = 1_200_000        # task eval block (val range; training seeds are 0..1499)
DEV_SEED0 = 1_100_000         # planner tuning / diagnostics block (never used for the reported table)
N_SEEDS = 100
DETOURS = (10, 20, 40)
OUT_OF_VIEW_MIN = 5
DETOUR_CAP = 300              # safety cap on detour length (never reached in practice; recorded)
RETURN_STEPS = 40
DETOUR_RNG_OFFSET = 31_337
RANDOM_RNG_OFFSET = 4_242

AGENTS = ("episodic_mem_on", "none", "episodic_mem_off", "random")


@dataclass
class Situation:
    seed: int
    N: int
    env: DarkRoom                      # state at the end of the detour (pickup off)
    obs: list = field(default_factory=list)       # detour views, obs[0] = spawn view
    poses: list = field(default_factory=list)
    actions: list = field(default_factory=list)   # actions[j] led from obs[j] to obs[j+1]
    detour_len: int = 0
    capped: bool = False
    dist: int = 0                      # BFS shortest path from the detour end to the key (reference only)


def run_detour(seed: int, N: int) -> Situation:
    env = DarkRoom(seed=seed, spawn_near_key=True, pickup_enabled=False, max_steps=10 ** 6)
    pol = ExplorePolicy(np.random.default_rng([seed, N, DETOUR_RNG_OFFSET]), p_return=0.0)
    pol.reset()
    obs, info = env.reset()
    assert info["key_visible"]
    sit = Situation(seed, N, env)
    sit.obs.append(obs)
    sit.poses.append(info["agent_pos"])
    hist = [info["agent_pos"]]
    t = out = 0
    while t < N or out < OUT_OF_VIEW_MIN:
        if t >= DETOUR_CAP:
            sit.capped = True
            break
        a = pol.act(env, hist)
        obs, _, term, _, info = env.step(a)
        assert not term
        hist.append(info["agent_pos"])
        sit.obs.append(obs)
        sit.poses.append(info["agent_pos"])
        sit.actions.append(int(a))
        t += 1
        out = 0 if info["key_visible"] else out + 1
    sit.detour_len = t
    d = _bfs_dist(env.walkable(), env.key_pos)
    x, y = env.agent_pos
    sit.dist = int(d[y, x])
    return sit


def make_situations(seed0: int, n_seeds: int, detours=DETOURS) -> list[Situation]:
    return [run_detour(seed0 + i, N) for N in detours for i in range(n_seeds)]


def feed_detours(agent: Agent, sits: list[Situation]) -> None:
    """Reset ``agent`` for these episodes and let it observe each detour (batched, ragged lengths)."""
    agent.reset(seeds=[s.seed * 1000 + s.N for s in sits])
    B = len(sits)
    L = max(len(s.obs) for s in sits)
    for j in range(L):
        act = np.array([j < len(s.obs) for s in sits])
        obs = np.stack([s.obs[min(j, len(s.obs) - 1)] for s in sits])
        pose = np.array([s.poses[min(j, len(s.poses) - 1)] for s in sits])
        a = None if j == 0 else np.array([s.actions[min(j, len(s.obs) - 1) - 1] for s in sits])
        agent.observe(obs, pose, a, active=act if not act.all() else None)
    assert B == agent.B


def run_returns(agent: Agent | None, sits: list[Situation], steps: int = RETURN_STEPS, random_policy: bool = False):
    """Return phase for every situation at once. ``agent=None`` with ``random_policy`` = uniform random actions.

    Returns per-episode ``success [B] bool``, ``steps_to_key [B]`` (-1 on failure), and timing.
    """
    B = len(sits)
    envs = [copy.deepcopy(s.env) for s in sits]
    for e in envs:
        e.set_pickup(True)
    done = np.zeros(B, bool)
    succ = np.zeros(B, bool)
    n_steps = np.full(B, -1)
    first_seen = np.full(B, -1)       # return step (1-based) at which the key first entered the real view
    rngs = [np.random.default_rng([s.seed, s.N, RANDOM_RNG_OFFSET]) for s in sits]
    plan_time = 0.0
    episode_steps = 0
    if agent is not None:
        feed_detours(agent, sits)
    for k in range(steps):
        active = ~done
        if not active.any():
            break
        if random_policy:
            acts = np.array([int(r.integers(0, 5)) for r in rngs])
        else:
            t0 = time.perf_counter()
            acts = agent.act(active=active)
            plan_time += time.perf_counter() - t0
            episode_steps += int(active.sum())
        obs_all, pose_all = [], []
        for i, e in enumerate(envs):
            if active[i]:
                obs, _, term, trunc, info = e.step(int(acts[i]))
                if info["key_visible"] and first_seen[i] < 0:
                    first_seen[i] = k + 1
                if info["got_key"]:
                    succ[i] = True
                    n_steps[i] = k + 1
                    done[i] = True
                obs_all.append(obs)
                pose_all.append(info["agent_pos"])
            else:
                obs_all.append(e.observation())
                pose_all.append(e.agent_pos)
        if agent is not None:
            agent.observe(np.stack(obs_all), np.array(pose_all), acts, active=active)
    return {"success": succ, "steps_to_key": n_steps, "key_first_seen": first_seen, "plan_seconds": plan_time, "episode_steps": episode_steps}


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def summarise(succ: np.ndarray, steps: np.ndarray) -> dict:
    k, n = int(succ.sum()), int(len(succ))
    st = steps[succ]
    return {"success": k / n if n else float("nan"), "ci95": wilson(k, n), "n_success": k, "n": n,
            "median_steps_success": float(np.median(st)) if len(st) else None}


def load_agents(device, cfg: PlannerConfig, none_ckpt: str, epi_ckpt: str) -> dict:
    return {
        "episodic_mem_on": Agent.from_checkpoints(epi_ckpt, planner_cfg=cfg, use_memory=True, device=device),
        "none": Agent.from_checkpoints(none_ckpt, planner_cfg=cfg, use_memory=False, device=device),
        "episodic_mem_off": Agent.from_checkpoints(epi_ckpt, planner_cfg=cfg, use_memory=False,
                                                   write_memory=False, device=device),
    }


def single_episode_timing(agent: Agent, sits: list[Situation], max_steps: int = RETURN_STEPS) -> dict:
    """Wall-clock of ``act()`` with one episode at a time (what the live demo does)."""
    per_step = []
    succ = []
    for s in sits:
        r = run_returns(agent, [s], max_steps)
        per_step += agent.plan_seconds[-r["episode_steps"]:] if r["episode_steps"] else []
        succ.append(bool(r["success"][0]))
    return {"mean_ms": 1000 * float(np.mean(per_step)), "median_ms": 1000 * float(np.median(per_step)),
            "p95_ms": 1000 * float(np.percentile(per_step, 95)), "n_steps": len(per_step),
            "n_episodes": len(sits), "success": succ}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--none-ckpt", default="checkpoints/wm_none.pt")
    ap.add_argument("--episodic-ckpt", default="checkpoints/wm_episodic.pt")
    ap.add_argument("--seed0", type=int, default=TEST_SEED0)
    ap.add_argument("--n-seeds", type=int, default=N_SEEDS)
    ap.add_argument("--out", default="results/task_success.json")
    ap.add_argument("--device", default=None)
    ap.add_argument("--timing-episodes", type=int, default=10,
                    help="episodes re-run one at a time (memory-on agent, N=20) to time act() as the demo would")
    ap.add_argument("--timing-only", action="store_true",
                    help="only run the one-episode timing (prints it; writes nothing)")
    ap.add_argument("--timing-device", default="cpu",
                    help="device for the one-episode timing run (CPU: ~2.5x faster than MPS at batch 1)")
    for k, v in PlannerConfig().to_dict().items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    args = ap.parse_args(argv)
    t_start = time.time()
    device = get_device(args.device)
    cfg = PlannerConfig(**{k: getattr(args, k) for k in PlannerConfig().to_dict()})
    torch.manual_seed(0)

    sits = make_situations(args.seed0, args.n_seeds)
    print(f"{len(sits)} task episodes ({args.n_seeds} seeds x N in {DETOURS}); seeds {args.seed0}.."
          f"{args.seed0 + args.n_seeds - 1}; detours built in {time.time() - t_start:.1f}s; device {device}; "
          f"planner {cfg.to_dict()}", flush=True)
    # Single-episode timing (the live demo's case) on the first few N=20 seeds. Run first,
    # before the batched GPU work, the way the demo runs: in its own process, not after ten
    # minutes of sustained load on a fanless laptop.
    tsits = [s for s in sits if s.N == 20][:args.timing_episodes]
    t_agent = Agent.from_checkpoints(args.episodic_ckpt, planner_cfg=cfg, use_memory=True, device=args.timing_device)
    single = single_episode_timing(t_agent, tsits)
    single["device"] = args.timing_device
    single["measured"] = "before the batched eval, same process"
    print(f"  single-episode act() on {args.timing_device}: mean {single['mean_ms']:.1f} ms, median "
          f"{single['median_ms']:.1f}, p95 {single['p95_ms']:.1f} ms over {single['n_steps']} steps", flush=True)
    if args.timing_only:
        return 0
    agents = load_agents(device, cfg, args.none_ckpt, args.episodic_ckpt)
    res = {}
    timing = {}
    for name in AGENTS:
        t0 = time.time()
        if name == "random":
            r = run_returns(None, sits, random_policy=True)
        else:
            r = run_returns(agents[name], sits)
            timing[name] = {"batched_ms_per_episode_step": 1000 * r["plan_seconds"] / max(1, r["episode_steps"]),
                            "batched_wall_s": r["plan_seconds"], "episode_steps": r["episode_steps"]}
        res[name] = r
        print(f"  {name:18s} success {r['success'].mean():.3f}  ({time.time() - t0:.0f}s)", flush=True)

    batched_succ = [bool(res["episodic_mem_on"]["success"][sits.index(s)]) for s in tsits]
    single["same_outcome_as_batched"] = float(np.mean([a == b for a, b in zip(single["success"], batched_succ)]))

    Ns = np.array([s.N for s in sits])
    dist = np.array([s.dist for s in sits])
    table = {}
    for lab, m in [(str(N), Ns == N) for N in DETOURS] + [("pooled", np.ones(len(sits), bool))]:
        e = {name: summarise(res[name]["success"][m], res[name]["steps_to_key"][m]) for name in AGENTS}
        e["shortest_path"] = {"median": float(np.median(dist[m])), "mean": float(dist[m].mean()),
                              "max": int(dist[m].max())}
        e["detour_len"] = {"median": float(np.median([s.detour_len for s, mm in zip(sits, m) if mm])),
                           "max": int(max(s.detour_len for s, mm in zip(sits, m) if mm))}
        table[lab] = e

    on, offs = table["pooled"]["episodic_mem_on"], [table["pooled"]["none"], table["pooled"]["episodic_mem_off"]]
    total_min = (time.time() - t_start) / 60
    bars = {
        "memory_on_pooled_ge_0.70": {"pass": on["success"] >= 0.70, "value": on["success"]},
        "memory_on_beats_both_off_by_0.30_nonoverlapping_ci": {
            "pass": all(on["success"] - o["success"] >= 0.30 and on["ci95"][0] > o["ci95"][1] for o in offs),
            "values": {"on": on["success"], "none": offs[0]["success"], "episodic_mem_off": offs[1]["success"]}},
        "planner_ms_per_step_le_150_single_episode": {"pass": single["mean_ms"] <= 150, "value": single["mean_ms"]},
        "eval_task_under_15_min": {"pass": total_min < 15, "value": total_min},
    }
    per_episode = [{"seed": s.seed, "N": s.N, "detour_len": s.detour_len, "detour_capped": s.capped,
                    "shortest_path": s.dist,
                    **{f"{n}_success": bool(res[n]["success"][i]) for n in AGENTS},
                    **{f"{n}_steps": int(res[n]["steps_to_key"][i]) for n in AGENTS},
                    # Additive (M4 review): did the key enter the agent's real view during the return
                    # before the pickup step, and at which return step it first did (-1: never).
                    **{f"{n}_key_seen_in_return": bool(0 < res[n]["key_first_seen"][i] and
                                                       (res[n]["steps_to_key"][i] < 0 or
                                                        res[n]["key_first_seen"][i] < res[n]["steps_to_key"][i]))
                       for n in AGENTS},
                    **{f"{n}_key_first_seen_step": int(res[n]["key_first_seen"][i]) for n in AGENTS}}
                   for i, s in enumerate(sits)]
    obj = {
        "config": {
            "seeds": [args.seed0, args.seed0 + args.n_seeds - 1], "n_seeds_per_detour": args.n_seeds,
            "detours_N": list(DETOURS), "out_of_view_min": OUT_OF_VIEW_MIN, "return_steps": RETURN_STEPS,
            "detour_policy": "data.collect.ExplorePolicy(p_return=0): momentum random walk, seeded by (seed, N)",
            "planner": cfg.to_dict(), "device": str(device),
            "checkpoints": {"none": args.none_ckpt, "episodic": args.episodic_ckpt},
            "heads": {"none": "checkpoints/heads_none.pt", "episodic": "checkpoints/heads_episodic.pt"},
            "agents": {"episodic_mem_on": "episodic model, memory read and written",
                       "none": "no-memory model",
                       "episodic_mem_off": "episodic model, memory emptied and writes disabled (toggle off)",
                       "random": "uniform random action each step"},
            "ci": "Wilson 95% interval", "dev_seed_block_used_for_tuning": DEV_SEED0,
        },
        "table": table, "timing": {"batched": timing, "single_episode": single}, "bars": bars,
        "total_minutes": total_min, "per_episode": per_episode,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    print(f"\n{'N':>7} | " + " | ".join(f"{n:^28}" for n in AGENTS) + " | shortest path med")
    for lab, e in table.items():
        cells = [f"{e[n]['success']:.2f} [{e[n]['ci95'][0]:.2f},{e[n]['ci95'][1]:.2f}] med {e[n]['median_steps_success']}"
                 for n in AGENTS]
        print(f"{lab:>7} | " + " | ".join(f"{c:^28}" for c in cells) + f" | {e['shortest_path']['median']}")
    for k, b in bars.items():
        print(f"BAR {k:55s} {'PASS' if b['pass'] else 'FAIL'}  {b.get('value', b.get('values'))}")
    print(f"wrote {args.out} ({total_min:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
