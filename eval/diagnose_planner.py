"""Planner diagnostics on the dev seed block (M4). Evaluation code only.

    python -m eval.diagnose_planner      ->  results/planner_diagnostic.json

Situations: task episodes (``eval.task``) on the *dev* seeds ``DEV_SEED0 + i``
(disjoint from the reported test block): after the detour the key is in memory
but out of view.

1. **Open-loop imagination of the true shortest path.** The BFS shortest action
   sequence from the detour's end to the key (ground truth, used here only to
   build the probe sequence) is imagined with the agent's own machinery
   (``brain.planner.imagine``: dead-reckoned poses, memory read at imagined
   poses). Measured per agent: does the key detector say "key under agent" at the
   imagined arrival step; how often the dead-reckoned pose equals the true pose;
   the detector's view of the key at every imagined step vs. the truth at the
   true pose; and imagined-latent error against the true latent of the frame
   the agent would see.
2. **Planner, open loop**: one ``plan()`` call per situation: is the first action
   on a shortest path, does the best plan's imagined path end on the key.
3. **Closed loop** (``--closed-loop``): the full return phase on the dev block.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np

from brain.device import get_device

import torch  # noqa: E402

from brain.heads import CENTRE, NO_KEY, key_offset_labels  # noqa: E402
from brain.planner import PlannerConfig, imagine, sequence_scores  # noqa: E402
from data.collect import _bfs_dist, _path_actions  # noqa: E402
from eval.task import DETOURS, DEV_SEED0, load_agents, feed_detours, make_situations, run_returns, summarise  # noqa: E402

STAY = 4


def true_paths(sits, S_max: int):
    """Shortest action sequences to the key (padded with stay), true poses, obs and key classes along them."""
    acts, poses, obs, kcls, L = [], [], [], [], []
    for s in sits:
        env = copy.deepcopy(s.env)
        a = _path_actions(env.walkable(), env.agent_pos, env.key_pos)[:S_max]
        a = a + [STAY] * (S_max - len(a))
        p, o = [], []
        for ai in a:
            ob, _, _, _, info = env.step(ai)
            p.append(info["agent_pos"])
            o.append(ob)
        acts.append(a)
        poses.append(p)
        obs.append(np.stack(o))
        kcls.append(key_offset_labels(np.broadcast_to(np.array(env.key_pos), (S_max, 2)), np.array(p)))
        L.append(min(s.dist, S_max))
    return np.array(acts), np.array(poses), np.stack(obs), np.array(kcls), np.array(L)


@torch.no_grad()
def open_loop(agent, sits, acts, tposes, tobs, kcls, L, device):
    mem = agent.memory if agent.use_memory else None
    B, S = acts.shape
    idx = torch.arange(B, device=device)
    a = torch.as_tensor(acts, device=device)
    z_im, p_im = imagine(agent.wm, agent.heads, agent.z_hist, agent.a_prev, agent.valid, agent.pose, agent.t, a,
                         mem, idx)
    z_true = agent.wm.encode(torch.as_tensor(tobs, device=device))                     # [B, S, D]
    pred = agent.heads.key_logits(z_im).argmax(-1).cpu().numpy()                       # [B, S]
    goal = agent.heads.goal_score(z_im).cpu().numpy()
    pose_ok = (p_im[:, 1:].cpu().numpy() == tposes).all(-1)                            # [B, S]
    err = (z_im - z_true).pow(2).mean(-1).cpu().numpy()
    true_inview = kcls != NO_KEY
    pred_inview = pred != NO_KEY
    b = np.arange(B)
    arr = L - 1
    out = {
        "arrival_detector_under_agent": float((pred[b, arr] == CENTRE).mean()),
        "arrival_goal_score_mean": float(goal[b, arr].mean()),
        "arrival_pose_correct": float(pose_ok[b, arr].mean()),
        "arrival_hit_given_pose_correct": float((pred[b, arr] == CENTRE)[pose_ok[b, arr]].mean())
        if pose_ok[b, arr].any() else None,
        "pose_correct_all_steps_to_arrival": float(np.mean([pose_ok[i, :L[i]].all() for i in range(B)])),
    }
    by_L = {}
    for lo, hi in ((1, 4), (5, 8), (9, 12), (13, 16), (17, 99)):
        m = (L >= lo) & (L <= hi)
        if m.any():
            by_L[f"{lo}-{hi}"] = {"n": int(m.sum()), "arrival_hit": float((pred[b, arr] == CENTRE)[m].mean()),
                                  "arrival_pose_correct": float(pose_ok[b, arr][m].mean())}
    out["arrival_hit_by_path_length"] = by_L
    # Per imagined step k (1-based), only steps up to arrival.
    per_k = {}
    for k in range(S):
        m = k < L
        if m.sum() < 5:
            continue
        ti, pi = true_inview[m, k], pred_inview[m, k]
        per_k[k + 1] = {
            "n": int(m.sum()), "pose_correct": float(pose_ok[m, k].mean()),
            "latent_mse": float(err[m, k].mean()),
            "key_in_view_true": float(ti.mean()),
            "detector_hit_when_key_in_view": float(pi[ti].mean()) if ti.any() else None,
            "detector_false_alarm_when_not": float(pi[~ti].mean()) if (~ti).any() else None,
            "exact_offset_acc_when_in_view": float((pred[m, k] == kcls[m, k])[ti].mean()) if ti.any() else None,
        }
    out["per_imagined_step"] = per_k
    # By steps to go before arrival (does the shaped signal appear early?).
    to_go = {}
    for g in range(0, 9):
        m = (L - 1 - g) >= 0
        if m.sum() < 5:
            continue
        k = (L - 1 - g)[m]
        bb = b[m]
        to_go[g] = {"n": int(m.sum()), "goal_score_mean": float(goal[bb, k].mean()),
                    "detector_says_key_in_view": float(pred_inview[bb, k].mean()),
                    "key_truly_in_view": float(true_inview[bb, k].mean())}
    out["by_steps_before_arrival"] = to_go
    out["true_path_score_mean"] = float(sequence_scores(agent.heads, z_im, agent.planner.cfg.discount)[0].mean())
    return out


@torch.no_grad()
def planner_open_loop(agent, sits, device):
    B = len(sits)
    mem = agent.memory if agent.use_memory else None
    gens = [torch.Generator().manual_seed(s.seed * 1000 + s.N) for s in sits]
    idx = torch.arange(B, device=device)
    out = agent.planner.plan(agent.z_hist, agent.a_prev, agent.valid, agent.pose, agent.t, mem, idx, gens)
    a0 = out["action"].cpu().numpy()
    first_ok, end_on_key, end_dist = [], [], []
    deltas = np.array([(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)])
    for i, s in enumerate(sits):
        d = _bfs_dist(s.env.walkable(), s.env.key_pos)
        x, y = s.env.agent_pos
        nx, ny = x + deltas[a0[i]][0], y + deltas[a0[i]][1]
        if not s.env.walkable()[ny, nx]:
            nx, ny = x, y
        first_ok.append(d[ny, nx] < d[y, x])
        # Execute the whole best plan on a copy of the true env to see where it really ends.
        e = copy.deepcopy(s.env)
        seen = False
        for a in out["plan"][i].tolist():
            e.step(a)
            seen |= e.agent_pos == e.key_pos
        end_on_key.append(seen)
        end_dist.append(d[e.agent_pos[1], e.agent_pos[0]])
    dist = np.array([s.dist for s in sits])
    reach = dist <= agent.planner.cfg.steps
    return {"first_action_on_shortest_path": float(np.mean(first_ok)),
            "first_action_on_shortest_path_within_reach": float(np.mean(np.array(first_ok)[reach])),
            "best_plan_passes_key_when_executed": float(np.mean(end_on_key)),
            "best_plan_passes_key_within_reach": float(np.mean(np.array(end_on_key)[reach])),
            "frac_within_reach": float(reach.mean()), "best_score_mean": float(out["score"].mean())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--s-max", type=int, default=24)
    ap.add_argument("--closed-loop", action="store_true")
    ap.add_argument("--out", default="results/planner_diagnostic.json")
    ap.add_argument("--device", default=None)
    ap.add_argument("--agents", default="episodic_mem_on,none,episodic_mem_off")
    for k, v in PlannerConfig().to_dict().items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    args = ap.parse_args(argv)
    t0 = time.time()
    device = get_device(args.device)
    cfg = PlannerConfig(**{k: getattr(args, k) for k in PlannerConfig().to_dict()})
    sits = make_situations(DEV_SEED0, args.n_seeds)
    acts, tposes, tobs, kcls, L = true_paths(sits, args.s_max)
    agents = load_agents(device, cfg, "checkpoints/wm_none.pt", "checkpoints/wm_episodic.pt")
    res = {"config": {"dev_seeds": [DEV_SEED0, DEV_SEED0 + args.n_seeds - 1], "detours": list(DETOURS),
                      "planner": cfg.to_dict(), "s_max": args.s_max, "device": str(device),
                      "path_length_median": float(np.median(L)), "path_length_max": int(L.max())}}
    for name in args.agents.split(","):
        ag = agents[name]
        feed_detours(ag, sits)
        r = {"open_loop_true_path": open_loop(ag, sits, acts, tposes, tobs, kcls, L, device)}
        feed_detours(ag, sits)
        r["planner_open_loop"] = planner_open_loop(ag, sits, device)
        if args.closed_loop:
            cl = run_returns(ag, sits)
            r["closed_loop"] = summarise(cl["success"], cl["steps_to_key"]) | {
                "ms_per_episode_step_batched": 1000 * cl["plan_seconds"] / max(1, cl["episode_steps"])}
            for N in DETOURS:
                m = np.array([s.N == N for s in sits])
                r["closed_loop"][f"N{N}"] = summarise(cl["success"][m], cl["steps_to_key"][m])["success"]
        res[name] = r
        o, p = r["open_loop_true_path"], r["planner_open_loop"]
        print(f"[{name}] arrival hit {o['arrival_detector_under_agent']:.3f}  pose ok at arrival "
              f"{o['arrival_pose_correct']:.3f}  hit|pose ok {o['arrival_hit_given_pose_correct']}  "
              f"pose ok all steps {o['pose_correct_all_steps_to_arrival']:.3f}  true-path score {o['true_path_score_mean']:.3f}")
        print(f"   by path length: {o['arrival_hit_by_path_length']}")
        print("   per step k: " + "  ".join(
            f"{k}:pose {v['pose_correct']:.2f} hit {v['detector_hit_when_key_in_view'] if v['detector_hit_when_key_in_view'] is None else round(v['detector_hit_when_key_in_view'], 2)} "
            f"fa {v['detector_false_alarm_when_not'] if v['detector_false_alarm_when_not'] is None else round(v['detector_false_alarm_when_not'], 2)} "
            f"mse {v['latent_mse']:.3f}" for k, v in o["per_imagined_step"].items()))
        print("   steps before arrival: " + "  ".join(
            f"{g}:goal {v['goal_score_mean']:.2f} det {v['detector_says_key_in_view']:.2f}/true {v['key_truly_in_view']:.2f}"
            for g, v in o["by_steps_before_arrival"].items()))
        print(f"   planner open loop: {p}")
        if args.closed_loop:
            print(f"   closed loop: {r['closed_loop']}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"wrote {args.out} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
