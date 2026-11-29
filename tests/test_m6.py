"""M6 stretch: moving light, PredictiveMemory, light eval helpers."""

import hashlib
import os

import numpy as np
import pytest
import torch

from brain.light import NO_LIGHT, LightProbe, light_offset_labels
from brain.memory import EpisodicMemory, PredictiveMemory, STAY_ACTION
from data.collect import collect_episode
from game import render as R
from game.dark_room import DarkRoom

# sha256 of default-game episodes, computed with the M5 code before the M6 change.
DEFAULT_HASH = "cb5c1df4fa574a69ce58ddc5ee135e3cc4ea0b884c4bbc59020fbc4ff5ecee0b"


def test_flag_off_matches_recorded_hash():
    h = hashlib.sha256()
    for s in [0, 1, 2, 3, 1_000_000, 1_000_001, 1_200_000]:
        for near in (False, True):
            ep = collect_episode(s, 60, near)
            for k in ("obs", "actions", "agent_pos", "key_pos", "key_visible", "steps_since_key_seen", "room_id"):
                h.update(np.ascontiguousarray(ep[k]).astype(np.int64 if k != "obs" else np.uint8).tobytes())
    assert h.hexdigest() == DEFAULT_HASH


@pytest.mark.skipif(not os.path.exists("data/val.npz"), reason="data/val.npz not present")
def test_flag_off_matches_stored_dataset():
    with np.load("data/val.npz") as f:
        d = {k: f[k] for k in ("obs", "agent_pos", "actions", "seeds", "spawn_near_key")}
    for i in (0, 57, 199):
        ep = collect_episode(int(d["seeds"][i]), 100, bool(d["spawn_near_key"][i]))
        assert np.array_equal(ep["obs"], d["obs"][i])
        assert np.array_equal(ep["agent_pos"], d["agent_pos"][i])
        assert np.array_equal(ep["actions"], d["actions"][i])


def test_flag_off_info_has_no_light_keys():
    env = DarkRoom(seed=3)
    _, info = env.reset()
    assert not any(k.startswith("light") for k in info)


@pytest.mark.parametrize("seed", [0, 7, 1_000_003])
def test_light_does_not_change_base_layout_or_path(seed):
    a = collect_episode(seed, 80, True)
    b = collect_episode(seed, 80, True, moving_light=True)
    for k in ("actions", "agent_pos", "key_pos", "key_visible", "visit_gap"):
        assert np.array_equal(a[k], b[k]), k
    track = {tuple(c) for c in b["light_track"]}
    diff = (a["obs"] != b["obs"]).any(-1)
    for t in np.unique(np.nonzero(diff)[0]):
        ax, ay = a["agent_pos"][t]
        ys, xs = np.nonzero(diff[t])
        for cy, cx in set(zip(ys // 4, xs // 4)):
            assert (ax - 2 + cx, ay - 2 + cy) in track


@pytest.mark.parametrize("seed", range(6))
def test_light_motion_rule_and_determinism(seed):
    def run():
        env = DarkRoom(seed=seed, moving_light=True, pickup_enabled=False)
        obs, info = env.reset()
        rng = np.random.default_rng(seed)
        out = [(info, obs)]
        for _ in range(60):
            obs, _, _, _, info = env.step(int(rng.integers(0, 5)))
            out.append((info, obs))
        return env, out

    env, a = run()
    _, b = run()
    assert [x[0]["light_pos"] for x in a] == [x[0]["light_pos"] for x in b]
    track = [tuple(c) for c in env.light_track]
    assert len(track) == 5 and len(set(track)) == 5
    xs, ys = zip(*track)
    assert len(set(xs)) == 1 or len(set(ys)) == 1
    for (x, y) in track:                                  # plain floor inside one room
        assert env.cells[y, x] == R.FLOOR and env.rooms[y, x] in (R.ROOM_LEFT, R.ROOM_RIGHT)
    idx = [track.index(tuple(x[0]["light_pos"])) for x in a]
    for t in range(1, len(idx)):
        assert abs(idx[t] - idx[t - 1]) == 1             # one cell per step (light_period = 1)
        prev_dir = a[t - 1][0]["light_dir"]
        moved = np.subtract(a[t][0]["light_pos"], a[t - 1][0]["light_pos"])
        assert tuple(moved) == tuple(prev_dir)            # light_dir = direction of the next move
        if idx[t] in (0, 4):                              # turns round only at the ends
            assert tuple(a[t][0]["light_dir"]) == tuple(-moved)
        else:
            assert tuple(a[t][0]["light_dir"]) == tuple(moved)
    since = -1
    for info, obs in a:
        lx, ly = info["light_pos"]
        ax, ay = info["agent_pos"]
        vis = abs(lx - ax) <= 2 and abs(ly - ay) <= 2
        assert info["light_visible"] == vis
        since = 0 if vis else (since + 1 if since >= 0 else -1)
        assert info["steps_since_light_seen"] == since
        if vis:                                           # drawn at the right place in the view
            px, py = (lx - ax + 2) * 4, (ly - ay + 2) * 4
            assert (obs[py:py + 4, px:px + 4] == R.LIGHT_RGB).all()
        else:
            assert not (obs == R.LIGHT_RGB).all(-1).any()


def _random_episode(B=3, T=12, D=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(B, T, D, generator=g)
    pos = torch.randint(1, 11, (B, T, 2), generator=g)
    return z, pos


def test_predictive_equals_episodic_without_step():
    z, pos = _random_episode()
    B, T, _ = z.shape
    em, pm = EpisodicMemory(), PredictiveMemory()
    em.reset(B)
    pm.reset(B)
    for t in range(T):
        em.write(z[:, t], pos[:, t], t)
        pm.write(z[:, t], pos[:, t], t)
        a, ma = em.read_with_mask(z[:, t], pos[:, t], t)
        b, mb = pm.read_with_mask(z[:, t], pos[:, t], t)
        assert torch.equal(a, b) and torch.equal(ma, mb)


class _AddOne(torch.nn.Module):
    """Fake predictor: z_hat = z_now + 1; records its inputs."""

    def forward(self, z_hist, a_hist, hist_valid=None, mem=None, mem_mask=None):
        self.last = (z_hist.clone(), a_hist.clone(), hist_valid.clone())
        return z_hist[:, -1] + 1.0


def test_predictive_step_mechanics():
    B, D = 1, 64
    pm = PredictiveMemory()
    pm.reset(B)
    f = _AddOne()
    z0, z1 = torch.zeros(B, D), torch.full((B, D), 5.0)
    pm.write(z0, torch.tensor([[2, 2]]), 0)
    pm.step(f, torch.tensor([3]))                        # agent moves right
    pm.write(z1, torch.tensor([[3, 2]]), 1)
    c0, c1 = 2 * 12 + 2, 2 * 12 + 3
    assert torch.equal(pm.z[0, c0], z0[0] + 1)           # unseen slot advanced once
    assert torch.equal(pm.z[0, c1], z1[0])               # current cell freshly written
    assert torch.equal(pm.z_prev[0, c1], z0[0]) and int(pm.a_prev[0, c1]) == 3 and bool(pm.prev_valid[0, c1])
    assert not bool(f.last[2][0, 0])                     # first slot had no previous frame
    pm.step(f, torch.tensor([STAY_ACTION]))
    zh, ah, v = f.last
    # the slot written at t=1 is stepped with context [(z0, right), (z1, stay)]
    row = [i for i in range(zh.shape[0]) if torch.equal(zh[i, 1], z1[0])][0]
    assert torch.equal(zh[row, 0], z0[0]) and ah[row].tolist() == [3, STAY_ACTION] and v[row].all()
    assert int(pm.n_stepped[0, c0]) == 2 and int(pm.n_stepped[0, c1]) == 1
    # reads use the advanced latents with the real write time for the age
    tok, m = pm.read_with_mask(z1, torch.tensor([[3, 2]]), 2)
    assert m.sum() == 2


def test_light_labels_and_probe_toy():
    agent = np.array([[5, 5], [5, 5], [1, 1]])
    light = np.array([[5, 5], [7, 3], [9, 9]])
    y = light_offset_labels(light, agent)
    assert y.tolist() == [12, 4, NO_LIGHT]
    g = torch.Generator().manual_seed(0)
    zc = torch.randn(26, 8, generator=g) * 4
    lab = np.repeat(np.arange(26), 20)
    z = zc[lab] + 0.1 * torch.randn(len(lab), 8, generator=g)
    p = LightProbe.fit(z, lab)
    assert (p.prob(z).argmax(-1).numpy() == lab).mean() > 0.99


def test_eval_metrics_toy():
    from eval.light import binned, last_seen_cell, oracle_dynamics

    track = np.array([[[2, 3], [3, 3], [4, 3], [5, 3], [6, 3]]], np.int8)
    # light starts at index 1 moving right; seen at t = 0 only
    idx, s, i = [], 1, 1
    for t in range(12):
        idx.append(i)
        i += s
        if i in (0, 4):
            s = -s
    lp = track[0][idx]
    # light_dir = direction of the next move
    nd = np.zeros((12, 2), np.int8)
    for t in range(11):
        nd[t] = lp[t + 1] - lp[t]
    nd[11] = nd[10] if idx[11] not in (0, 4) else -nd[10]
    vis = np.zeros((1, 12), bool)
    vis[0, 0] = True
    d = {"light_pos": lp[None].astype(np.int8), "light_visible": vis, "light_dir": nd[None], "light_track": track}
    od = oracle_dynamics(d)
    assert (od[0] == lp).all()                            # true rule reproduces the truth exactly
    ls = last_seen_cell(d)
    assert (ls[0] == lp[0]).all()
    since = np.arange(12)[None]
    acc = (ls == lp[None]).all(-1).astype(float)
    tab = binned({"last_seen": acc}, since, n_boot=50, seed=0)
    assert tab["0"]["last_seen"]["mean"] == 1.0
    # index sequence 1,2,3,4,3,2,1,0,1,2,3,4: back at index 1 at t = 6 and t = 8 (bin 6-10 has t=6..10)
    assert tab["6-10"]["last_seen"]["mean"] == pytest.approx(2 / 5)
    assert tab["1-2"]["last_seen"]["mean"] == 0.0


CKPT = "checkpoints/wm_light_episodic.pt"
PROBE = "checkpoints/light_probe_episodic.pt"


@pytest.mark.skipif(not (os.path.exists(CKPT) and os.path.exists(PROBE)), reason="M6 checkpoint/probe not present")
@pytest.mark.xfail(strict=True, reason="M6 negative result (RESULTS.md, M6): the trained predictor does not move the "
                   "light; on this constructed case the stepped slot keeps it in place (0/10). Strict: if a future "
                   "model passes, this XPASS fails and the marker must be removed.")
def test_stepping_moves_believed_light_right():
    from brain.world_model import WorldModel

    model = WorldModel.load(CKPT).eval()
    probe = LightProbe()
    probe.load_state_dict(torch.load(PROBE, weights_only=True)["state_dict"])
    n_cases = n_right = 0
    for seed in range(200):
        env = DarkRoom(seed=seed, moving_light=True, pickup_enabled=False)
        env.reset()
        if not env.light_horizontal:
            continue
        tr = env.light_track
        # Agent stands two cells below the track centre, light at index 0 about to move right.
        cx, cy = tr[2]
        if not env.walkable()[cy + 1, cx]:
            continue
        env.agent_pos = (cx, cy + 1)
        env._light_i, env._light_d = 0, 1
        frames = [env.observation()]
        env.step(4)                                       # light -> index 1
        frames.append(env.observation())
        with torch.no_grad():
            z = model.encode(torch.from_numpy(np.stack(frames)))
        pm = PredictiveMemory()
        pm.reset(1)
        pose = torch.tensor([[cx, cy + 1]])
        pm.write(z[0:1], pose, 0)
        pm.step(model, torch.tensor([STAY_ACTION]))
        pm.write(z[1:2], pose, 1)
        c = (cy + 1) * 12 + cx
        before = int(probe.prob(pm.z[0, c][None]).argmax(-1))
        pm.step(model, torch.tensor([STAY_ACTION]))
        after = int(probe.prob(pm.z[0, c][None]).argmax(-1))
        n_cases += 1
        # offset class of index 1 is dx = -1, dy = -1 -> (1)*5 + 1 = 6; index 2 -> dx = 0 -> 7
        n_right += before == 6 and after == 7
        if n_cases == 10:
            break
    assert n_cases >= 5
    assert n_right / n_cases >= 0.8, f"stepped slot moved the light right in {n_right}/{n_cases} cases"
