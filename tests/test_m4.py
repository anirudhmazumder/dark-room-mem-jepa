"""M4 tests: shared memory read, heads, planner determinism and correctness on a
stub world model, the agent never using ground truth, and the pickup switch."""

import copy
import inspect

import numpy as np
import pytest
import torch

from brain.agent import Agent
from brain.encoder import Z_DIM
from brain.heads import CENTRE, N_OFFSETS, NO_KEY, Heads, key_offset_labels
from brain.memory import EpisodicMemory
from brain.planner import CEMPlanner, PlannerConfig, imagine
from brain.world_model import WorldModel
from eval import task as T
from game.dark_room import DarkRoom


def tiny_agent(memory="episodic", use_memory=True, cfg=None, seed=0):
    torch.manual_seed(seed)
    wm = WorldModel(memory=memory)
    torch.nn.init.normal_(wm.predictor.out.weight, std=0.05)     # out layer starts at zero
    heads = Heads(Z_DIM)
    return Agent(wm, heads, cfg or PlannerConfig(horizon=3, repeat=2, population=16, iters=2, elites=4),
                 use_memory=use_memory, device="cpu")


# --------------------------------------------------------------------------- #
def test_read_shared_matches_per_item_read():
    rng = np.random.default_rng(0)
    E, D = 3, Z_DIM
    mem = EpisodicMemory()
    mem.reset(E)
    for t in range(30):
        mem.write(torch.randn(E, D), torch.from_numpy(rng.integers(0, 12, (E, 2))), t)
    index = torch.tensor([0, 2, 2, 1, 0, 1, 2])
    pose = torch.from_numpy(rng.integers(-1, 13, (len(index), 2)))
    t_q = torch.from_numpy(rng.integers(30, 60, len(index)))
    tok, mask = mem.read_shared(pose, t_q, index)
    big = EpisodicMemory()
    big.reset(len(index))
    big.z = mem.z[index].clone()
    big.t_written = mem.t_written[index].clone()
    tok2, mask2 = big.read_with_mask(torch.zeros(len(index), D), pose, t_q)
    assert torch.equal(mask, mask2)
    torch.testing.assert_close(tok, tok2)
    assert mask.any()
    # Scalar t works too.
    tok3, _ = mem.read_shared(pose, 40, index)
    tok4, _ = big.read_with_mask(torch.zeros(len(index), D), pose, 40)
    torch.testing.assert_close(tok3, tok4)


def test_heads_shapes_and_scores():
    h = Heads(Z_DIM)
    z = torch.randn(7, 3, Z_DIM)
    assert h.key_logits(z).shape == (7, 3, N_OFFSETS + 1)
    assert h.moved_logits(z).shape == (7, 3, 4)
    a = torch.randint(0, 5, (7, 3))
    p = h.p_moved(z, a)
    assert p.shape == (7, 3) and ((p >= 0) & (p <= 1)).all()
    assert (p[a == 4] == 0).all()                       # stay never moves
    g = h.goal_score(z)
    assert g.shape == (7, 3) and (g >= 0).all() and (g <= 1 + h.near_weight).all()
    # Key-offset labels: centre, a corner, out of view.
    lab = key_offset_labels(np.array([[5, 5], [3, 3], [9, 9]]), np.array([[5, 5], [5, 5], [5, 5]]))
    assert lab.tolist() == [CENTRE, 0, NO_KEY]


def test_goal_score_prefers_under_agent():
    h = Heads(Z_DIM)
    for layer in h.key:
        if isinstance(layer, torch.nn.Linear):
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
    last = h.key[-1]
    z = torch.zeros(3, Z_DIM)
    scores = []
    for cls in (CENTRE, CENTRE + 1, NO_KEY):     # under agent, one cell right, not in view
        last.bias.data.zero_()
        last.bias.data[cls] = 50.0
        scores.append(float(h.goal_score(z)[0].detach()))
    assert scores[0] > scores[1] > scores[2] == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# Stub world model: the latent's first two dims are the (x, y) position; the
# goal score peaks at a fixed cell. The best plan is known.
# --------------------------------------------------------------------------- #
class StubWM:
    deltas = torch.tensor([(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)], dtype=torch.float32)

    def rollout(self, z_ctx, a_ctx, actions, ctx_valid=None, mem_fn=None):
        z = z_ctx[:, -1].clone()
        outs = []
        for k in range(actions.shape[1]):
            if mem_fn is not None:
                mem_fn(k, z)
            z = z.clone()
            z[:, :2] = z[:, :2] + self.deltas[actions[:, k]]
            outs.append(z)
        return torch.stack(outs, 1)


class StubHeads:
    def __init__(self, goal):
        self.goal = torch.tensor(goal, dtype=torch.float32)

    def p_moved(self, z, a):
        return torch.where(a < 4, torch.ones_like(a, dtype=torch.float32), torch.zeros_like(a, dtype=torch.float32))

    def goal_score(self, z):
        d = (z[..., :2] - self.goal).abs().sum(-1)
        return torch.where(d == 0, torch.ones_like(d), 0.2 * torch.exp(-d))


@pytest.mark.parametrize("goal,first", [((3.0, 0.0), 3), ((0.0, -2.0), 0), ((-2.0, 0.0), 2)])
def test_planner_finds_known_best_sequence(goal, first):
    cfg = PlannerConfig(horizon=4, repeat=1, population=256, iters=5, elites=24)
    pl = CEMPlanner(StubWM(), StubHeads(goal), cfg)
    z = torch.zeros(1, 2, 8)
    gens = [torch.Generator().manual_seed(1)]
    out = pl.plan(z, torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 2, dtype=torch.bool),
                  torch.tensor([[5, 5]]), torch.tensor([10]), None, None, gens)
    assert int(out["action"][0]) == first
    # The best plan reaches the goal in the minimum number of steps and stays there.
    n = int(abs(goal[0]) + abs(goal[1]))
    assert float(out["goal"][0, n - 1]) == 1.0
    # Its score is within 5% of the known optimum (go straight there, then stay).
    best = sum(cfg.discount ** k for k in range(n - 1, cfg.steps))
    assert float(out["score"][0]) >= 0.95 * best
    end = torch.tensor([5, 5]) + torch.tensor(goal).long()
    assert torch.equal(out["poses"][0, n], end)


def test_planner_flat_scores_give_random_first_actions():
    cfg = PlannerConfig(horizon=3, repeat=2, population=32, iters=2, elites=4)

    class Flat(StubHeads):
        def goal_score(self, z):
            return torch.zeros(z.shape[:-1])

    pl = CEMPlanner(StubWM(), Flat((0.0, 0.0)), cfg)
    firsts = []
    for s in range(200):
        out = pl.plan(torch.zeros(1, 2, 8), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 2, dtype=torch.bool),
                      torch.tensor([[5, 5]]), torch.tensor([0]), None, None, [torch.Generator().manual_seed(s)])
        firsts.append(int(out["action"][0]))
    counts = np.bincount(firsts, minlength=5)
    assert (counts > 20).all(), counts


def test_planner_deterministic_and_batch_independent():
    ag = tiny_agent()
    rng = np.random.default_rng(0)
    obs = rng.integers(0, 255, (3, 6, 20, 20, 3), dtype=np.uint8)
    poses = rng.integers(1, 11, (3, 6, 2))

    def run(seeds, rows):
        ag.reset(seeds=seeds)
        for j in range(6):
            ag.observe(obs[rows, j], poses[rows, j], None if j == 0 else np.zeros(len(rows), int))
        return ag.act(), ag.last_plan["plan"].clone()

    a1, p1 = run([7, 8, 9], [0, 1, 2])
    a2, p2 = run([7, 8, 9], [0, 1, 2])
    assert np.array_equal(a1, a2) and torch.equal(p1, p2)
    a3, p3 = run([8], [1])                                # same episode alone in the batch
    assert a3[0] == a1[1] and torch.equal(p3[0], p1[1])
    _, p4 = run([1, 2, 3], [0, 1, 2])                     # other seeds: other random streams
    assert not torch.equal(p4, p1)


def test_imagine_reads_memory_at_dead_reckoned_poses():
    ag = tiny_agent()
    ag.reset(seeds=[0])
    calls = []
    orig = ag.memory.read_shared

    def spy(pose, t, index):
        calls.append((pose.clone(), torch.as_tensor(t).clone()))
        return orig(pose, t, index)

    ag.observe(np.zeros((1, 20, 20, 3), np.uint8), np.array([[5, 5]]))
    ag.memory.read_shared = spy

    class AlwaysMoves(Heads):
        def p_moved(self, z, a):
            return (a < 4).float()

    h = AlwaysMoves(Z_DIM)
    acts = torch.tensor([[3, 3, 1, 4, 2]])                # right, right, down, stay, left
    _, poses = imagine(ag.wm, h, ag.z_hist, ag.a_prev, ag.valid, ag.pose, ag.t, acts, ag.memory,
                       torch.tensor([0]))
    expect = [(5, 5), (6, 5), (7, 5), (7, 6), (7, 6), (6, 6)]
    assert [tuple(p) for p in poses[0].tolist()] == expect
    assert [tuple(c[0][0].tolist()) for c in calls] == expect[:5]
    assert [int(c[1][0]) for c in calls] == [0, 1, 2, 3, 4]       # ages measured from imagined time


# --------------------------------------------------------------------------- #
# The agent never sees ground truth
# --------------------------------------------------------------------------- #
class PoisonedRoom(DarkRoom):
    """Same world, but ``info`` lies about everything the agent must not use."""

    def _info(self, got_key):
        info = super()._info(got_key)
        info["key_pos"] = (1, 1)
        info["key_visible"] = not info["key_visible"]
        info["steps_since_key_seen"] = 999
        info["room_id"] = 7
        info["has_key"] = True
        return info


def test_agent_api_takes_no_info():
    for fn in (Agent.observe, Agent.act, Agent.reset):
        names = set(inspect.signature(fn).parameters)
        assert not names & {"info", "key_pos", "env", "map", "walkable"}, names


def test_agent_behaviour_identical_with_poisoned_info():
    sits = T.make_situations(T.DEV_SEED0, 3, detours=(10,))
    poisoned = []
    for s in sits:
        ps = copy.deepcopy(s)
        env = PoisonedRoom(seed=s.seed, spawn_near_key=True, pickup_enabled=False, max_steps=10 ** 6)
        env.__dict__.update(copy.deepcopy(s.env.__dict__))
        ps.env = env
        poisoned.append(ps)
    ag = tiny_agent()
    r1 = T.run_returns(ag, sits, steps=6)
    acts1 = ag.last_plan["plan"].clone()
    r2 = T.run_returns(ag, poisoned, steps=6)
    acts2 = ag.last_plan["plan"].clone()
    assert np.array_equal(r1["success"], r2["success"]) and np.array_equal(r1["steps_to_key"], r2["steps_to_key"])
    assert torch.equal(acts1, acts2)
    _, info = poisoned[0].env.reset()
    assert info["key_pos"] == (1, 1)                      # the poison is real


def test_observe_active_mask_leaves_rows_untouched():
    ag = tiny_agent()
    ag.reset(seeds=[0, 1])
    o = np.random.default_rng(0).integers(0, 255, (2, 20, 20, 3), dtype=np.uint8)
    ag.observe(o, np.array([[3, 3], [4, 4]]))
    z0, t0, mem0 = ag.z_hist.clone(), ag.t.clone(), ag.memory.z.clone()
    ag.observe(o[::-1].copy(), np.array([[3, 4], [5, 4]]), np.array([1, 3]), active=np.array([True, False]))
    assert torch.equal(ag.z_hist[1], z0[1]) and int(ag.t[1]) == int(t0[1]) and ag.pose[1].tolist() == [4, 4]
    assert torch.equal(ag.memory.z[1], mem0[1])
    assert ag.pose[0].tolist() == [3, 4] and int(ag.t[0]) == 1 and int(ag.a_prev[0, 0]) == 1


def test_memory_off_agent_reads_nothing_and_writes_nothing():
    ag = tiny_agent(use_memory=False)
    ag.reset(seeds=[0])
    ag.observe(np.zeros((1, 20, 20, 3), np.uint8), np.array([[5, 5]]))
    assert not ag.write_memory and (ag.memory.t_written < 0).all()
    ag.act()


# --------------------------------------------------------------------------- #
def test_set_pickup_switch():
    env = DarkRoom(seed=3, spawn_near_key=True, pickup_enabled=False)
    _, info = env.reset()
    from tests.test_pickup_flag import path_to
    path = path_to(env, info["agent_pos"], info["key_pos"])
    for a in path:
        _, r, term, _, info = env.step(a)
    assert info["agent_pos"] == info["key_pos"] and not term and not info["got_key"]
    back = {0: 1, 1: 0, 2: 3, 3: 2}[path[-1]]
    env.step(back)
    env.set_pickup(True)
    _, r, term, _, info = env.step(path[-1])
    assert term and info["got_key"] and r == 1.0


def test_detour_rules():
    for s in T.make_situations(T.DEV_SEED0, 5, detours=(10, 20)):
        assert s.detour_len >= s.N and not s.capped
        env = DarkRoom(seed=s.seed, spawn_near_key=True, pickup_enabled=False)
        _, info = env.reset()
        assert info["key_visible"]
        vis = []
        for a in s.actions:
            _, _, _, _, info = env.step(a)
            vis.append(info["key_visible"])
        assert not any(vis[-T.OUT_OF_VIEW_MIN:])
        assert env.agent_pos == s.env.agent_pos


def test_wilson_interval():
    lo, hi = T.wilson(70, 100)
    assert 0.60 < lo < 0.70 < hi < 0.79
    assert T.wilson(0, 10)[0] == 0.0 and T.wilson(10, 10)[1] == pytest.approx(1.0)


def test_fully_masked_memory_read_equals_no_memory():
    torch.manual_seed(0)
    wm = WorldModel(memory="episodic")
    torch.nn.init.normal_(wm.predictor.out.weight, std=0.05)
    z = torch.randn(4, 2, Z_DIM)
    a = torch.randint(0, 5, (4, 2))
    mem = torch.randn(4, 13, Z_DIM + 3)
    mask = torch.zeros(4, 13, dtype=torch.bool)
    torch.testing.assert_close(wm.predict(z, a, None, mem, mask), wm.predict(z, a), atol=1e-5, rtol=1e-5)


def test_memory_off_plan_equals_plan_reading_an_empty_memory():
    ag = tiny_agent(use_memory=False)
    ag.reset(seeds=[3, 4])
    o = np.random.default_rng(1).integers(0, 255, (2, 20, 20, 3), dtype=np.uint8)
    ag.observe(o, np.array([[3, 3], [6, 7]]))
    empty = EpisodicMemory()
    empty.reset(2)
    args = (ag.z_hist, ag.a_prev, ag.valid, ag.pose, ag.t)
    idx = torch.arange(2)
    p1 = ag.planner.plan(*args, None, idx, [torch.Generator().manual_seed(s) for s in (3, 4)])
    p2 = ag.planner.plan(*args, empty, idx, [torch.Generator().manual_seed(s) for s in (3, 4)])
    assert torch.equal(p1["plan"], p2["plan"])
    torch.testing.assert_close(p1["score"], p2["score"])


def test_dropping_slots_empty_for_every_row_is_exact():
    torch.manual_seed(1)
    wm = WorldModel(memory="episodic")
    torch.nn.init.normal_(wm.predictor.out.weight, std=0.05)
    z = torch.randn(6, 2, Z_DIM)
    a = torch.randint(0, 5, (6, 2))
    mem = torch.randn(6, 13, Z_DIM + 3)
    mask = torch.rand(6, 13) > 0.5
    mask[:, [0, 4, 7, 12]] = False                      # empty for every row
    used = mask.any(0)
    torch.testing.assert_close(wm.predict(z, a, None, mem, mask), wm.predict(z, a, None, mem[:, used], mask[:, used]),
                               atol=1e-5, rtol=1e-5)
