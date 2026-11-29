"""One task episode for the demo, run exactly as ``eval/task.py`` runs it.

* The situation (spawn with the key in view, then the detour) comes from
  ``eval.task.run_detour(seed, N)``: the same exploration policy, seeded the same
  way, as the task eval. The demo replays the detour's recorded actions on a
  fresh copy of the same environment (checking every view matches) only so it can
  draw each step; nothing about the agent's path is scripted by the demo.
* Two agents watch the whole episode: the episodic model with memory on
  (``"on"``) and the no-memory model (``"off"``), built like ``eval.task``'s
  ``episodic_mem_on`` and ``none`` agents (same class, same default planner
  settings), and reset with the same per-episode seed (``seed * 1000 + N``).
  Both are fed every observation, pose and executed action from the start, so
  each holds exactly what it would legitimately hold. The executed action is
  always passed explicitly to both, so the one that did not choose it does not
  keep a stale last-action input (M4 review).
* In the return phase the agent selected by ``memory_on`` plans and acts. The
  ``M`` key flips ``memory_on``: it switches which agent is in control and whose
  belief map is shown. No state is copied between them.
"""

from __future__ import annotations

import os

import numpy as np

from brain.agent import Agent
from brain.belief import BeliefDecoder, assemble_belief, default_belief_path, held_entries
from brain.heads import default_heads_path
from brain.planner import PlannerConfig
from eval.task import DETOURS, RETURN_STEPS, TEST_SEED0, run_detour
from game.dark_room import DarkRoom

CKPTS = {"on": "checkpoints/wm_episodic.pt", "off": "checkpoints/wm_none.pt"}
DEFAULT_N = 20


def required_files(ckpts: dict = CKPTS) -> list[str]:
    out = []
    for p in ckpts.values():
        out += [p, default_heads_path(p), default_belief_path(p)]
    return out


def missing_message(missing: list[str]) -> str:
    return ("Missing checkpoint files:\n" + "".join(f"  {m}\n" for m in missing) +
            "\nTrained models are normally included in the repo (checkpoints/). To rebuild everything\n"
            "from scratch (about 30 minutes on an M1 Air; overwrites the included files):\n"
            "  bash scripts/run_all.sh\n"
            "\nOr only what the demo needs, step by step (about 22 minutes):\n"
            "  uv run python -m data.collect\n"
            "  uv run python -m brain.train --memory none --out checkpoints/wm_none.pt\n"
            "  uv run python -m brain.train --memory episodic --out checkpoints/wm_episodic.pt\n"
            "  uv run python -m brain.heads --ckpt checkpoints/wm_none.pt\n"
            "  uv run python -m brain.heads --ckpt checkpoints/wm_episodic.pt\n"
            "  uv run python -m brain.belief --ckpt checkpoints/wm_none.pt\n"
            "  uv run python -m brain.belief --ckpt checkpoints/wm_episodic.pt\n")


def load_agents(ckpts: dict = CKPTS, planner_cfg: PlannerConfig | None = None) -> tuple[dict, dict]:
    """The two agents (as in ``eval.task.load_agents``, on CPU for one episode) and their belief decoders."""
    cfg = planner_cfg or PlannerConfig()
    agents = {"on": Agent.from_checkpoints(ckpts["on"], planner_cfg=cfg, use_memory=True, device="cpu"),
              "off": Agent.from_checkpoints(ckpts["off"], planner_cfg=cfg, use_memory=False, device="cpu")}
    assert agents["on"].has_memory and agents["on"].use_memory and agents["on"].write_memory
    assert not agents["off"].has_memory
    decoders = {k: BeliefDecoder.load(default_belief_path(p)) for k, p in ckpts.items()}
    return agents, decoders


class DemoEpisode:
    def __init__(self, agents: dict, decoders: dict, seed: int, N: int = DEFAULT_N, memory_on: bool = True,
                 return_steps: int = RETURN_STEPS):
        self.agents, self.decoders = agents, decoders
        self.seed, self.N = int(seed), int(N)
        self.memory_on = bool(memory_on)
        self.return_steps = return_steps
        self.sit = run_detour(self.seed, self.N)
        self.env = DarkRoom(seed=self.seed, spawn_near_key=True, pickup_enabled=False, max_steps=10 ** 6)
        obs, info = self.env.reset()
        assert np.array_equal(obs, self.sit.obs[0])
        for a in agents.values():
            a.reset(seed=self.seed * 1000 + self.N)          # same per-episode stream as eval.task
            a.observe(obs, info["agent_pos"])
        self.obs = obs
        self.poses = [tuple(info["agent_pos"])]
        self.actor = [None]                                   # who chose the step that led to poses[i]
        self.actions = []                                     # every executed action, in order
        self.phase = "detour"
        self.j = 0                                            # detour steps done
        self.k = 0                                            # return steps done
        self.success = None
        self.plan_poses = None                                # imagined path of the last plan (display)
        if len(self.sit.actions) == 0:
            self._start_return()

    # ------------------------------------------------------------------ #
    @property
    def who(self) -> str:
        return "on" if self.memory_on else "off"

    @property
    def done(self) -> bool:
        return self.phase == "done"

    def toggle(self) -> None:
        self.memory_on = not self.memory_on
        self.plan_poses = None

    def _start_return(self) -> None:
        self.phase = "return"
        self.env.set_pickup(True)

    def _feed(self, obs, pose, action: int) -> None:
        # Every agent gets the executed action explicitly (never the stale default).
        for a in self.agents.values():
            a.observe(obs, pose, action=int(action))

    def step(self) -> None:
        if self.phase == "detour":
            a = self.sit.actions[self.j]
            obs, _, term, _, info = self.env.step(a)
            assert not term and np.array_equal(obs, self.sit.obs[self.j + 1]), "detour replay diverged"
            self._feed(obs, info["agent_pos"], a)
            self.actions.append(int(a))
            self.j += 1
            self.actor.append("detour")
            if self.j == len(self.sit.actions):
                self._start_return()
        elif self.phase == "return":
            agent = self.agents[self.who]
            a = agent.act()
            lp = agent.last_plan
            self.plan_poses = None if lp is None else lp["poses"][0].numpy()
            obs, _, term, trunc, info = self.env.step(a)
            self._feed(obs, info["agent_pos"], a)
            self.actions.append(int(a))
            self.k += 1
            self.actor.append(self.who)
            if info["got_key"]:
                self.success = True
                self.phase = "done"
            elif self.k >= self.return_steps:
                self.success = False
                self.phase = "done"
        else:
            return
        self.obs = obs
        self.poses.append(tuple(info["agent_pos"]))

    def belief(self) -> dict:
        """The belief map of the agent currently in control (only what it holds)."""
        agent = self.agents[self.who]
        prev = self.poses[-2] if len(self.poses) >= 2 else None
        held = held_entries(agent, prev_pose=prev)
        b = assemble_belief(self.decoders[self.who], held, self.env.grid_size, heads=agent.heads)
        b["source"] = held.source
        return b


def checkpoints_present(ckpts: dict = CKPTS) -> list[str]:
    """Return the list of missing files (empty if all present)."""
    return [p for p in required_files(ckpts) if not os.path.exists(p)]


__all__ = ["DemoEpisode", "load_agents", "required_files", "missing_message", "checkpoints_present",
           "CKPTS", "DEFAULT_N", "TEST_SEED0", "DETOURS", "RETURN_STEPS"]
