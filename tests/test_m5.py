"""M5 tests: belief-map assembly paints only what the agent holds, the decoder cannot
train the world model, the passive demo agent stays in sync, and the demo/recorder
run end to end on tiny untrained checkpoints."""

import copy
import json
import os

import numpy as np
import pytest
import torch

from brain.agent import Agent
from brain.belief import (UNKNOWN, BeliefDecoder, assemble_belief, default_belief_path, fit_decoder,
                          held_entries)
from brain.encoder import Z_DIM
from brain.heads import Heads, default_heads_path
from brain.planner import PlannerConfig
from brain.world_model import WorldModel
from eval.task import TEST_SEED0
from game.dark_room import DarkRoom

SMALL_CFG = PlannerConfig(horizon=3, repeat=2, population=16, iters=2, elites=4)


def tiny_agent(memory="episodic", use_memory=True, write_memory=None, seed=0):
    torch.manual_seed(seed)
    wm = WorldModel(memory=memory)
    torch.nn.init.normal_(wm.predictor.out.weight, std=0.05)
    return Agent(wm, Heads(Z_DIM), SMALL_CFG, use_memory=use_memory, write_memory=write_memory, device="cpu")


def walk(agent, env, actions):
    obs, info = env.reset()
    agent.reset(seed=1)
    agent.observe(obs, info["agent_pos"])
    poses = [info["agent_pos"]]
    for a in actions:
        obs, _, term, _, info = env.step(a)
        agent.observe(obs, info["agent_pos"], action=a)
        poses.append(info["agent_pos"])
    return poses


def window(pose, G=12):
    m = np.zeros((G, G), bool)
    x, y = pose
    m[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = True
    return m


ACTIONS = [3, 3, 1, 1, 1, 2, 2, 0, 3, 1, 1, 3, 3, 3]


def test_empty_memory_shows_only_current_view():
    agent = tiny_agent(use_memory=True, write_memory=False)        # reads on, nothing ever written
    env = DarkRoom(seed=5, pickup_enabled=False)
    poses = walk(agent, env, ACTIONS)
    held = held_entries(agent, prev_pose=poses[-2])
    assert held.source == "memory" and len(held.t) == 1
    b = assemble_belief(BeliefDecoder(Z_DIM), held, heads=agent.heads)
    painted = b["grid"] != UNKNOWN
    assert painted.any()
    assert not (painted & ~window(poses[-1])).any()


def test_no_memory_model_shows_only_its_two_frame_context():
    agent = tiny_agent(memory="none", use_memory=False)
    env = DarkRoom(seed=6, pickup_enabled=False)
    poses = walk(agent, env, ACTIONS)
    held = held_entries(agent, prev_pose=poses[-2])
    assert held.source == "context" and len(held.t) == 2
    b = assemble_belief(BeliefDecoder(Z_DIM), held)
    painted = b["grid"] != UNKNOWN
    assert not (painted & ~(window(poses[-1]) | window(poses[-2]))).any()


def test_memory_belief_paints_only_visited_windows_newest_on_top():
    agent = tiny_agent()
    env = DarkRoom(seed=7, pickup_enabled=False)
    poses = walk(agent, env, ACTIONS)
    held = held_entries(agent)
    assert len(held.t) == len(set(poses))                           # one slot per visited cell, no duplicate
    assert np.all(np.diff(held.t) >= 0)
    b = assemble_belief(BeliefDecoder(Z_DIM), held, heads=agent.heads)
    allowed = np.zeros((12, 12), bool)
    for p in poses:
        allowed |= window(p)
    painted = b["grid"] != UNKNOWN
    assert painted.sum() > 25 and not (painted & ~allowed).any()
    # The cells around the current pose were painted by the newest entry.
    x, y = poses[-1]
    assert b["age"][y, x] == int(agent.t[0])


def test_decoder_cannot_send_gradients_into_world_model():
    torch.manual_seed(0)
    wm = WorldModel(memory="episodic", content_head="mlp")
    before = {k: v.clone() for k, v in wm.state_dict().items()}
    obs = torch.randint(0, 255, (64, 20, 20, 3), dtype=torch.uint8)
    z = wm.encode(obs)                                   # grad-tracking on purpose
    assert z.requires_grad
    labels = torch.randint(0, 7, (64, 5, 5))
    dec = fit_decoder(z, labels, epochs=2, batch=16, log=lambda *a: None)
    assert all(p.grad is None for p in wm.parameters())
    for k, v in wm.state_dict().items():
        assert torch.equal(v, before[k]), k
    # The decoder holds no reference to the world model's parameters.
    wm_ids = {id(p) for p in wm.parameters()}
    assert not any(id(p) in wm_ids for p in dec.parameters())


def _tiny_episode_agents():
    a = tiny_agent(seed=3)
    return {"on": a, "off": copy.deepcopy(a)}, {"on": BeliefDecoder(Z_DIM), "off": BeliefDecoder(Z_DIM)}


def test_passive_agent_matches_driving_agent():
    """M4 review: the agent that did not choose an action must still get it (no stale a_prev)."""
    from demo.episode import DemoEpisode

    agents, decs = _tiny_episode_agents()
    ep = DemoEpisode(agents, decs, TEST_SEED0, 10, memory_on=True, return_steps=8)
    while not ep.done:
        ep.step()
        drv, pas = agents["on"], agents["off"]
        assert pas.a_prev[0, 0].item() == ep.actions[-1]
        for k in ("z_hist", "a_prev", "valid", "pose", "t"):
            assert torch.equal(getattr(drv, k), getattr(pas, k)), k
        assert torch.equal(drv.memory.z, pas.memory.z) and torch.equal(drv.memory.t_written, pas.memory.t_written)
    assert ep.k > 0 and ep.actor.count("on") == ep.k
    # Toggling hands control over without copying state.
    agents, decs = _tiny_episode_agents()
    ep = DemoEpisode(agents, decs, TEST_SEED0, 10, memory_on=False, return_steps=4)
    while not ep.done:
        ep.step()
        if ep.phase == "return" and ep.k == 2:
            ep.toggle()
    acts = ep.actor[-ep.k:]
    assert acts[:2] == ["off", "off"] and acts[2] == "on" and set(acts) == {"on", "off"}
    assert torch.equal(agents["on"].a_prev, agents["off"].a_prev)


def _state_equal(a, b):
    ok = all(torch.equal(getattr(a, k), getattr(b, k)) for k in ("z_hist", "a_prev", "valid", "pose", "t"))
    if a.memory is not None:
        ok = ok and torch.equal(a.memory.z, b.memory.z) and torch.equal(a.memory.t_written, b.memory.t_written)
    return ok


@pytest.mark.skipif(not all(os.path.exists(p) for p in ("checkpoints/wm_episodic.pt", "checkpoints/wm_none.pt",
                                                         "checkpoints/belief_episodic.pt", "checkpoints/belief_none.pt")),
                    reason="trained checkpoints not present")
def test_real_agents_after_mid_return_toggles_equal_replicas():
    """Episodic and no-memory agents, with control switched twice mid-return: each one's state
    equals a fresh replica fed the same observation / pose / executed-action stream."""
    from demo.episode import CKPTS, DemoEpisode, load_agents

    agents, decs = load_agents()
    seed, N = TEST_SEED0 + 3, 20
    ep = DemoEpisode(agents, decs, seed, N, memory_on=True, return_steps=12)
    log = [(ep.obs.copy(), ep.poses[0], None)]
    while not ep.done:
        if ep.phase == "return" and ep.k in (1, 5):
            ep.toggle()
        ep.step()
        log.append((ep.obs.copy(), ep.poses[-1], ep.actions[-1]))
    acts = ep.actor[-ep.k:]
    assert {"on", "off"} <= set(acts), acts
    for who, use_memory in (("on", True), ("off", False)):
        r = Agent.from_checkpoints(CKPTS[who], planner_cfg=PlannerConfig(), use_memory=use_memory, device="cpu")
        r.reset(seed=seed * 1000 + N)
        for o, p, a in log:
            r.observe(o, p, action=a)
        assert _state_equal(r, agents[who]), who


@pytest.fixture(scope="module")
def tiny_ckpts(tmp_path_factory):
    d = tmp_path_factory.mktemp("ckpt")
    paths = {}
    for k, mem in (("on", "episodic"), ("off", "none")):
        torch.manual_seed(1)
        p = str(d / f"wm_{mem}.pt")
        WorldModel(memory=mem).save(p)
        Heads(Z_DIM).save(default_heads_path(p))
        BeliefDecoder(Z_DIM).save(default_belief_path(p))
        paths[k] = p
    res = d / "task_success.json"
    pooled = {k: {"success": v, "n": 3} for k, v in
              (("episodic_mem_on", 0.67), ("none", 0.33), ("episodic_mem_off", 0.33), ("random", 0.0))}
    res.write_text(json.dumps({"table": {"pooled": pooled}, "per_episode": [
        {"seed": TEST_SEED0, "N": 10, "episodic_mem_on_success": False, "none_success": False},
        {"seed": TEST_SEED0 + 1, "N": 10, "episodic_mem_on_success": True, "none_success": False}]}))
    paths["results"] = str(res)
    paths["dir"] = d
    return paths


def test_demo_run_headless_smoke_tiny(tiny_ckpts):
    from demo import run

    out = str(tiny_ckpts["dir"] / "smoke.png")
    rc = run.main(["--headless-smoke", "40", "--detour", "10", "--out", out,
                   "--ckpt-on", tiny_ckpts["on"], "--ckpt-off", tiny_ckpts["off"]])
    assert rc == 0 and os.path.getsize(out) > 1000


def test_demo_record_tiny(tiny_ckpts, capsys):
    from demo import record

    out = str(tiny_ckpts["dir"] / "demo.gif")
    rc = record.main(["--out", out, "--results", tiny_ckpts["results"], "--return-steps", "3",
                      "--ckpt-on", tiny_ckpts["on"], "--ckpt-off", tiny_ckpts["off"]])
    assert rc == 0 and os.path.getsize(out) > 1000
    text = capsys.readouterr().out
    assert f"seed {TEST_SEED0 + 1}" in text                        # the rule skips the first entry


def test_missing_checkpoints_print_commands(tmp_path, capsys):
    from demo import run

    rc = run.main(["--ckpt-on", str(tmp_path / "wm_episodic.pt"), "--ckpt-off", str(tmp_path / "wm_none.pt")])
    assert rc == 0
    assert "scripts/run_all.sh" in capsys.readouterr().out
