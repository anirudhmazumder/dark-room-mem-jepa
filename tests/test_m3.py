"""M3 tests: episodic memory semantics, batched == online, no leak of the target
frame, memory-aware loss/eval paths, and the metric code on hand-built cases."""

import json

import numpy as np
import pytest
import torch

from brain.encoder import Z_DIM
from brain.memory import (K_EPISODIC, MEM_TOKEN_DIM, READ_OFFSETS, EpisodicMemory, batched_episodic_tokens,
                          build_memory, last_visit_table)
from brain.train import episode_memory, window_memory
from brain.world_model import WorldModel
from eval import horizon as H
from eval import memory_gain as MG


def random_walk(B, T1, rng, G=12):
    """Poses on the 10x10 interior with stays and back-and-forth (frequent revisits)."""
    pos = np.zeros((B, T1, 2), np.int64)
    pos[:, 0] = rng.integers(1, G - 1, (B, 2))
    moves = np.array([[0, -1], [0, 1], [-1, 0], [1, 0], [0, 0]])
    for t in range(1, T1):
        p = pos[:, t - 1] + moves[rng.integers(0, 5, B)]
        pos[:, t] = np.clip(p, 1, G - 2)
    return torch.from_numpy(pos)


# --------------------------------------------------------------------------- #
# Memory semantics
# --------------------------------------------------------------------------- #
def test_read_offsets():
    assert K_EPISODIC == 13 and len(set(READ_OFFSETS)) == 13
    assert READ_OFFSETS[0] == (0, 0)
    assert all(abs(dx) + abs(dy) <= 2 for dx, dy in READ_OFFSETS)


def test_episodic_write_read_semantics():
    mem = build_memory("episodic")
    assert isinstance(mem, EpisodicMemory)
    mem.reset(1)
    D = Z_DIM
    za, zb, zc, zfar = (torch.full((1, D), v) for v in (1.0, 2.0, 3.0, 9.0))
    mem.write(za, torch.tensor([[5, 5]]), 0)
    mem.write(zb, torch.tensor([[6, 5]]), 1)
    mem.write(zc, torch.tensor([[5, 5]]), 2)        # same cell again: overwrites za
    mem.write(zfar, torch.tensor([[9, 9]]), 3)      # distance 8: never read from (5, 5)
    tok, mask = mem.read_with_mask(za, torch.tensor([[5, 5]]), 4)
    assert tok.shape == (1, 13, MEM_TOKEN_DIM) and mask.shape == (1, 13)
    assert mask.sum() == 2
    i0, i1 = READ_OFFSETS.index((0, 0)), READ_OFFSETS.index((1, 0))
    assert mask[0, i0] and mask[0, i1]
    torch.testing.assert_close(tok[0, i0, :D], zc[0])              # latest write wins
    torch.testing.assert_close(tok[0, i0, D:], torch.tensor([0.0, 0.0, 2 / 100]))     # dx, dy, age = 4 - 2
    torch.testing.assert_close(tok[0, i1, D:], torch.tensor([1 / 10, 0.0, 3 / 100]))  # stored (6,5) - query (5,5)
    assert (tok[0, ~mask[0]] == 0).all()
    # read() follows the Protocol (tokens only) and leaves the mask behind.
    assert torch.equal(mem.read(za, torch.tensor([[5, 5]]), 4), tok)
    assert torch.equal(mem.last_mask, mask)
    # Off-grid offsets near the border are masked, never wrapped.
    mem.reset(1)
    mem.write(za, torch.tensor([[11, 11]]), 0)
    _, m2 = mem.read_with_mask(za, torch.tensor([[11, 10]]), 1)
    assert m2.sum() == 1


def test_stored_latents_are_detached():
    mem = EpisodicMemory()
    mem.reset(2)
    z = torch.randn(2, Z_DIM, requires_grad=True)
    mem.write(z * 2, torch.tensor([[3, 3], [4, 4]]), 0)
    tok, _ = mem.read_with_mask(z, torch.tensor([[3, 3], [4, 4]]), 1)
    assert not tok.requires_grad


def test_batched_equals_online_on_random_episodes():
    rng = np.random.default_rng(0)
    B, T1, D = 5, 40, Z_DIM
    pos = random_walk(B, T1, rng)
    z = torch.randn(B, T1, D)
    lv = last_visit_table(pos)
    tok_b, mask_b = episode_memory(z, lv, pos)                     # [B, T, 13, Dm]
    mem = EpisodicMemory()
    mem.reset(B)
    snapshots = []
    for t in range(T1 - 1):
        mem.write(z[:, t], pos[:, t], t)
        tok, mask = mem.read_with_mask(z[:, t], pos[:, t], t)
        torch.testing.assert_close(tok, tok_b[:, t])
        assert torch.equal(mask, mask_b[:, t])
        snapshots.append((mem.z.clone(), mem.t_written.clone()))
    # Rollout reads: memory frozen at t0, read at later (true) poses with later ages.
    for t0 in (0, 7, 20):
        mem.z, mem.t_written = snapshots[t0]
        for tq in (t0 + 1, t0 + 2, t0 + 5):
            tok, mask = mem.read_with_mask(z[:, 0], pos[:, tq], tq)
            e = torch.arange(B)
            tb, mb = batched_episodic_tokens(z, lv, e, torch.full((B,), t0), pos[e, tq], torch.full((B,), tq))
            torch.testing.assert_close(tok, tb)
            assert torch.equal(mask, mb)


def test_memory_never_contains_the_target_frame():
    """Tokens used to predict step t+1 must not change when frames > t change,
    and must never contain the frame t+1 itself. Fails if the target leaks in."""
    rng = np.random.default_rng(1)
    B, T1, D = 4, 30, Z_DIM
    pos = random_walk(B, T1, rng)
    lv = last_visit_table(pos)
    z = torch.randn(B, T1, D)
    tok, _ = episode_memory(z, lv, pos)
    for t in range(T1 - 1):
        z2 = z.clone()
        z2[:, t + 1:] = 1e3                                    # poison every frame after t
        tok2, _ = episode_memory(z2, lv, pos)
        assert torch.equal(tok2[:, t], tok[:, t]), f"memory for predicting step {t + 1} saw a later frame"
        assert (tok2[:, t, :, :D].abs() < 1e3).all()
    # Same for training windows (teacher-forced positions and rollout reads).
    L, K = 8, 3
    s = torch.tensor([0, 5, 12, 21])
    tw, _, rw, _ = window_memory(z, lv, pos, s, L, K)
    for b in range(B):
        for i in range(L):
            t = int(s[b]) + i
            z2 = z.clone()
            z2[b, t + 1:] = 1e3
            tw2, _, _, _ = window_memory(z2, lv, pos, s, L, K)
            assert torch.equal(tw2[b, i], tw[b, i])
        for j in range(1, L - K + 2):
            t0 = int(s[b]) - 1 + j                 # last real frame of this rollout
            z2 = z.clone()
            z2[b, t0 + 1:] = 1e3
            _, _, rw2, _ = window_memory(z2, lv, pos, s, L, K)
            assert torch.equal(rw2[b, j - 1], rw[b, j - 1])


def test_window_memory_matches_episode_memory():
    rng = np.random.default_rng(2)
    B, T1, D = 3, 30, Z_DIM
    pos = random_walk(B, T1, rng)
    lv = last_visit_table(pos)
    z = torch.randn(B, T1, D)
    full, fm = episode_memory(z, lv, pos)
    s = torch.tensor([0, 4, 19])
    tw, mw, _, _ = window_memory(z, lv, pos, s, 8, 3)
    for b in range(B):
        torch.testing.assert_close(tw[b], full[b, s[b]:s[b] + 8])
        assert torch.equal(mw[b], fm[b, s[b]:s[b] + 8])


def test_sequence_loss_with_memory_reads_memory_in_rollouts():
    torch.manual_seed(0)
    m = WorldModel(memory="episodic")
    torch.nn.init.normal_(m.predictor.out.weight, std=0.1)
    B, L, K, T1 = 2, 6, 3, 20
    rng = np.random.default_rng(3)
    pos = random_walk(B, T1, rng)
    obs_ep = torch.randint(0, 256, (B, T1, 20, 20, 3), dtype=torch.uint8)
    act_ep = torch.randint(0, 5, (B, T1 - 1))
    s = torch.tensor([3, 9])
    idx = (s - 1)[:, None] + torch.arange(L + 2)[None]
    b = torch.arange(B)[:, None]
    obs, act = obs_ep[b, idx], act_ep[b, idx[:, :L + 1]]
    pv = torch.ones(B, dtype=torch.bool)
    with torch.no_grad():
        z_ep = m.encode(obs_ep)
    tok, msk, rtok, rmsk = window_memory(z_ep, last_visit_table(pos), pos, s, L, K)
    out = m.sequence_loss(obs, act, pv, rollout_k=K, mem_tokens=tok, mem_mask=msk,
                          roll_mem_tokens=rtok, roll_mem_mask=rmsk)
    assert torch.isfinite(out["loss"])
    with pytest.raises(AssertionError):
        m.sequence_loss(obs, act, pv, rollout_k=K, mem_tokens=tok, mem_mask=msk)
    # The rollout term really depends on the rollout memory.
    out2 = m.sequence_loss(obs, act, pv, rollout_k=K, mem_tokens=tok, mem_mask=msk,
                           roll_mem_tokens=torch.randn_like(rtok), roll_mem_mask=rmsk)
    assert out2["roll"] != out["roll"] and out2["pred"] == out["pred"]


def test_predict_episodes_with_memory_matches_manual():
    torch.manual_seed(0)
    m = WorldModel(memory="episodic")
    torch.nn.init.normal_(m.predictor.out.weight, std=0.1)
    rng = np.random.default_rng(4)
    pos = random_walk(2, 10, rng)
    z = torch.randn(2, 10, Z_DIM)
    a = torch.randint(0, 5, (2, 9))
    tok, msk = episode_memory(z, last_visit_table(pos), pos)
    pred = m.predict_episodes(z, a, tok, msk)
    t = 5
    torch.testing.assert_close(pred[:, t], m.predict(z[:, t - 1:t + 1], a[:, t - 1:t + 1], None, tok[:, t], msk[:, t]))
    assert not torch.allclose(pred, m.predict_episodes(z, a))


def test_train_episodic_smoke(tmp_path):
    from brain import train
    from data import collect as C
    C.main(["--n-train", "4", "--n-val", "2", "--T", "20", "--out-dir", str(tmp_path / "data")])
    ck, res = tmp_path / "wm_e.pt", tmp_path / "train_e.json"
    train.main(["--data", str(tmp_path / "data"), "--memory", "episodic", "--steps", "2", "--L", "6",
                "--batch", "4", "--warmup", "1", "--eval-every", "1", "--log-every", "1", "--device", "cpu",
                "--out", str(ck), "--results", str(res)])
    m = WorldModel.load(str(ck))
    assert m.config["memory"] == "episodic"
    assert json.load(open(res))["steps_done"] == 2


def test_same_init_with_and_without_memory():
    torch.manual_seed(0)
    a = WorldModel(memory="none", content_head="mlp")
    torch.manual_seed(0)
    b = WorldModel(memory="episodic", content_head="mlp")
    assert a.n_params() == b.n_params()
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert ka == kb and torch.equal(va, vb)


# --------------------------------------------------------------------------- #
# Metric code on hand-built cases
# --------------------------------------------------------------------------- #
def toy_episodes():
    """Agent walks right along a corridor and comes back, 3 identical episodes.

    x: 1..8 then back 7..1: steps 1..7 enter new cells, steps 8..14 re-enter
    cells left 2, 4, 6, ... steps earlier.
    """
    xs = list(range(1, 9)) + list(range(7, 0, -1))
    T1 = len(xs)
    pos = np.array([[x, 5] for x in xs])[None].repeat(3, 0)
    last, gap = {}, np.zeros((3, T1), np.int64)
    for t, x in enumerate(xs):
        gap[:, t] = t - last[x] if x in last else -1
        last[x] = t
    return pos, gap


def test_step_sets_on_toy():
    pos, gap = toy_episodes()
    s = MG.step_sets(gap, pos)
    assert s["control"][0].tolist() == [True] * 7 + [False] * 7
    assert s["revisit"][0].tolist() == [False] * 7 + [True] * 7
    assert s["gap"][0, 7:].tolist() == [2, 4, 6, 8, 10, 12, 14]
    # A stay is not a revisit, even though its gap is 1.
    pos2 = pos.copy()
    pos2[:, 3] = pos2[:, 2]
    gap2 = gap.copy()
    gap2[:, 3] = 1
    s2 = MG.step_sets(gap2, pos2)
    assert not s2["revisit"][:, 2].any() and not s2["control"][:, 2].any()


def test_perfect_memory_gets_positive_mg_copy_last_zero():
    pos, gap = toy_episodes()
    s = MG.step_sets(gap, pos)
    N, T = s["gap"].shape
    rng = np.random.default_rng(0)
    move_err = 1.0 + 0.0 * rng.random((N, T))       # every move changes the view by the same amount
    errors = {"copy_last": move_err, "perfect": np.where(s["revisit"], 0.0, move_err)}
    tab = MG.memory_gain_table(errors, s, n_boot=200, t_stratum=100, min_n=1,
                               g_bins=((1, 2), (3, 5), (6, 10), (11, None)))
    for lab, e in tab.items():
        assert e["copy_last"]["MG"] == pytest.approx(0.0)
        assert e["perfect"]["MG"] == pytest.approx(1.0)
        assert e["perfect"]["MG_ci"][0] > 0


def test_time_matching_removes_a_pure_time_effect():
    """Error that depends only on time, revisits late, first visits mostly early:
    unmatched MG would be non-zero, the matched MG must be ~0."""
    rng = np.random.default_rng(0)
    N, T1 = 200, 101
    pos = np.zeros((N, T1, 2), np.int64)
    pos[:, :, 0] = np.arange(T1)[None]                  # always moving
    gap = np.full((N, T1), -1, np.int64)
    late = rng.random((N, T1)) < (np.arange(T1) / T1)[None]     # revisits more likely later
    gap[late] = 5
    s = MG.step_sets(gap, pos)
    t = s["t_target"]
    err = 0.5 + t / 100.0 + 0.01 * rng.standard_normal(t.shape)
    tab = MG.memory_gain_table({"m": err}, s, n_boot=200, t_stratum=1, g_bins=((3, 5),), min_n=1)
    naive = err[s["control"]].mean() - err[s["revisit"]].mean()
    assert naive < -0.1
    assert abs(tab["3-5"]["m"]["MG"]) < 0.01
    lo, hi = tab["3-5"]["m"]["MG_ci"]
    assert lo <= 0 <= hi or abs(tab["3-5"]["m"]["MG"]) < 0.01


def test_sanity_gate_logic():
    def entry(cmg, cci, omg, oci, enough=True):
        return {"enough": enough, "copy_last": {"MG": cmg, "MG_ci": cci}, "oracle": {"MG": omg, "MG_ci": oci}}
    ok = {"a": entry(0.01, [-0.02, 0.04], 1.0, [0.8, 1.2]), "b": entry(0.5, [0.4, 0.6], 1.0, [0.8, 1.2], False)}
    assert MG.sanity_gate(ok)["pass"]
    bad_copy = {"a": entry(0.3, [0.2, 0.4], 1.0, [0.8, 1.2])}
    assert not MG.sanity_gate(bad_copy)["pass"]
    bad_oracle = {"a": entry(0.0, [-0.1, 0.1], 0.1, [-0.05, 0.2])}
    assert not MG.sanity_gate(bad_oracle)["pass"]


def test_entering_edge():
    lab = np.zeros((1, 3, 5, 5), np.int64)
    lab[0, 1, 2, 4] = 9          # in the right column at step 1
    lab[0, 2, 0, 1] = 9          # in the top row at step 2 (not an entering edge for a right move)
    pos = np.array([[[3, 3], [4, 3], [5, 3]]])
    e = MG.entering_edge_has(lab, pos, (9,))
    assert e.tolist() == [[True, False]]
    pos_up = np.array([[[3, 3], [4, 3], [4, 2]]])
    assert MG.entering_edge_has(lab, pos_up, (9,)).tolist() == [[True, True]]


def test_horizon_labels_and_beliefs():
    # Key at (5, 5); agent sees it at t=0 from (4, 5), walks away to x=9, memory keeps the t=0 latent.
    T1 = 6
    pos = np.array([[[4 + t, 5] for t in range(T1)]])
    key = np.array([[[5, 5]] * T1])
    vis = (np.abs(key - pos) <= 2).all(-1)
    y = H.key_offset_labels(key, pos, vis)
    assert y[0, 0] == 2 * 5 + 3 and y[0, 5] == H.NO_KEY
    prob = np.full((1, T1, 26), 0.01)
    prob[0, np.arange(T1), y[0]] = 0.9          # a perfect probe
    lv = last_visit_table(torch.from_numpy(pos)).numpy()
    held_e = H.held_frames("episodic", lv, T1)
    held_c = H.held_frames("context", None, T1)
    ce = H.belief_correct(prob, pos, key, held_e)
    cc = H.belief_correct(prob, pos, key, held_c)
    assert ce[0].all()
    assert cc[0].tolist() == [True, True, True, True, True, False]    # last seen at t=3; context (t-1, t) forgets at t=5


@pytest.mark.parametrize("K", [1, 6, 13, 14])
def test_fast_memory_path_equals_reference_transformer(K):
    """The hand-written attention path (padding to 16 tokens, last-layer queries
    for history only) must compute exactly what nn.TransformerEncoder computes."""
    from brain.predictor import Predictor
    torch.manual_seed(K)
    p = Predictor()
    for prm in p.parameters():
        torch.nn.init.normal_(prm, std=0.2)
    B = 7
    z = torch.randn(B, 2, Z_DIM)
    a = torch.randint(0, 5, (B, 2))
    valid = torch.tensor([[False, True]] + [[True, True]] * (B - 1))
    mem = torch.randn(B, K, MEM_TOKEN_DIM)
    mask = torch.rand(B, K) < 0.6
    mask[:, 0] = True
    fast = p(z, a, valid, mem, mask)
    p.reference_path = True
    ref = p(z, a, valid, mem, mask)
    torch.testing.assert_close(fast, ref, rtol=1e-4, atol=1e-5)
    # Gradients agree too.
    p.reference_path = False
    g_fast = torch.autograd.grad(p(z, a, valid, mem, mask).sum(), p.mem_proj.weight)[0]
    p.reference_path = True
    g_ref = torch.autograd.grad(p(z, a, valid, mem, mask).sum(), p.mem_proj.weight)[0]
    torch.testing.assert_close(g_fast, g_ref, rtol=1e-4, atol=1e-5)


def test_window_slot_frames_cover_every_read():
    """Encoding only the needed frames gives exactly the tokens of encoding all frames."""
    from brain.train import window_slot_frames
    rng = np.random.default_rng(5)
    B, T1, D = 4, 40, Z_DIM
    pos = random_walk(B, T1, rng)
    lv = last_visit_table(pos)
    z = torch.randn(B, T1, D)
    s = torch.tensor([0, 3, 17, 31])
    need = window_slot_frames(lv, pos, s, 8, 3)
    z_part = torch.where(need[..., None], z, torch.zeros_like(z))
    full = window_memory(z, lv, pos, s, 8, 3)
    part = window_memory(z_part, lv, pos, s, 8, 3)
    for a, b in zip(full, part):
        assert torch.equal(a, b)
    assert need.sum() < need.numel()
