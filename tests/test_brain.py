"""M2 tests: shapes, parameter budget, SIGReg behaviour, NoMemory, dataset schema."""

import numpy as np
import pytest
import torch

from brain.encoder import Z_DIM, Encoder
from brain.memory import MEM_TOKEN_DIM, NoMemory, build_memory, make_memory_tokens
from brain.predictor import Predictor
from brain.world_model import WorldModel, sigreg
from data import collect as C


def test_encoder_shapes():
    enc = Encoder()
    obs = torch.randint(0, 256, (2, 3, 20, 20, 3), dtype=torch.uint8)
    assert enc(obs).shape == (2, 3, Z_DIM)
    assert enc(obs[0, 0]).shape == (Z_DIM,)


def test_world_model_param_budget():
    m = WorldModel()
    assert m.n_params() < 2_000_000


def test_predictor_shapes_with_and_without_memory():
    p = Predictor()
    B = 4
    z = torch.randn(B, 2, Z_DIM)
    a = torch.randint(0, 5, (B, 2))
    valid = torch.tensor([[False, True]] * B)
    assert p(z, a).shape == (B, Z_DIM)
    assert p(z, a, valid).shape == (B, Z_DIM)
    mem = torch.randn(B, 8, MEM_TOKEN_DIM)
    mask = torch.ones(B, 8, dtype=torch.bool)
    mask[:, 5:] = False
    assert p(z, a, valid, mem, mask).shape == (B, Z_DIM)
    assert p(z, a, valid, torch.zeros(B, 0, MEM_TOKEN_DIM)).shape == (B, Z_DIM)


def test_predictor_ignores_invalid_history_values():
    torch.manual_seed(0)
    p = Predictor()
    torch.nn.init.normal_(p.out.weight, std=0.1)   # out layer starts at zero
    z = torch.randn(3, 2, Z_DIM)
    a = torch.randint(0, 5, (3, 2))
    valid = torch.tensor([[False, True]] * 3)
    z2 = z.clone()
    z2[:, 0] = torch.randn(3, Z_DIM)
    a2 = a.clone()
    a2[:, 0] = (a[:, 0] + 1) % 5
    torch.testing.assert_close(p(z, a, valid), p(z2, a2, valid))


def test_rollout_and_sequence_loss_shapes():
    torch.manual_seed(0)
    m = WorldModel()
    B, L = 3, 6
    z_ctx = torch.randn(B, 2, Z_DIM)
    out = m.rollout(z_ctx, torch.randint(0, 5, (B, 1)), torch.randint(0, 5, (B, 4)))
    assert out.shape == (B, 4, Z_DIM)
    # Rollout step 0 equals a single predict call.
    a0 = torch.randint(0, 5, (B, 1))
    acts = torch.randint(0, 5, (B, 2))
    r = m.rollout(z_ctx, a0, acts)
    one = m.predict(z_ctx, torch.cat([a0, acts[:, :1]], 1))
    torch.testing.assert_close(r[:, 0], one)
    obs = torch.randint(0, 256, (B, L + 2, 20, 20, 3), dtype=torch.uint8)
    act = torch.randint(0, 5, (B, L + 1))
    res = m.sequence_loss(obs, act, torch.tensor([True, False, True]))
    assert set(res) >= {"loss", "pred", "roll", "sigreg"}
    res["loss"].backward()
    assert all(p.grad is not None for p in m.encoder.parameters())


def test_predict_episodes_matches_manual():
    torch.manual_seed(0)
    m = WorldModel()
    torch.nn.init.normal_(m.predictor.out.weight, std=0.1)
    z = torch.randn(2, 6, Z_DIM)
    a = torch.randint(0, 5, (2, 5))
    pred = m.predict_episodes(z, a)
    assert pred.shape == (2, 5, Z_DIM)
    t = 3
    manual = m.predict(z[:, t - 1:t + 1], a[:, t - 1:t + 1])
    torch.testing.assert_close(pred[:, t], manual)


def test_sigreg_small_on_gaussian_large_on_collapsed():
    torch.manual_seed(0)
    N, D = 1024, Z_DIM
    g = sigreg(torch.randn(N, D))
    collapsed = sigreg(torch.zeros(N, D))
    low_rank = sigreg(torch.randn(N, 1) @ torch.randn(1, D) / D ** 0.5)
    shrunk = sigreg(0.1 * torch.randn(N, D))
    assert g < 3.0
    assert collapsed > 50 * g and shrunk > 50 * g and low_rank > 10 * g


def test_sigreg_has_gradient():
    z = (0.1 * torch.randn(256, Z_DIM)).requires_grad_()
    sigreg(z).backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


def test_no_memory_interface():
    mem = build_memory("none")
    assert isinstance(mem, NoMemory)
    mem.reset(4)
    z = torch.randn(4, Z_DIM)
    pose = torch.zeros(4, 2, dtype=torch.long)
    assert mem.write(z, pose, 0) is None
    r = mem.read(z, pose, 1)
    assert r.shape == (4, 0, MEM_TOKEN_DIM)
    mem.step(None, None)
    with pytest.raises(NotImplementedError):
        build_memory("predictive")      # M6; 'episodic' exists since M3 (tests/test_m3.py)


def test_make_memory_tokens_layout():
    tok = make_memory_tokens(torch.randn(2, 8, Z_DIM), torch.ones(2, 8, 2), torch.full((2, 8), 50))
    assert tok.shape == (2, 8, MEM_TOKEN_DIM)


def test_dataset_schema(tmp_path):
    C.main(["--n-train", "6", "--n-val", "3", "--T", "30", "--out-dir", str(tmp_path)])
    tr = np.load(tmp_path / "train.npz")
    va = np.load(tmp_path / "val.npz")
    for d, n in ((tr, 6), (va, 3)):
        assert d["obs"].shape == (n, 31, 20, 20, 3) and d["obs"].dtype == np.uint8
        assert d["actions"].shape == (n, 30) and d["actions"].min() >= 0 and d["actions"].max() < 5
        for k in ("agent_pos", "key_pos"):
            assert d[k].shape == (n, 31, 2)
        for k in ("key_visible", "steps_since_key_seen", "room_id", "visit_gap"):
            assert d[k].shape == (n, 31)
        assert d["seeds"].shape == (n,) and d["spawn_near_key"].shape == (n,)
        assert (d["visit_gap"][:, 0] == -1).all()
        assert set(np.unique(d["room_id"])) <= {0, 1, 2}
    assert not set(tr["seeds"]) & set(va["seeds"])
    # Recorded observations and positions replay exactly in the env.
    from game.dark_room import DarkRoom
    env = DarkRoom(seed=int(tr["seeds"][0]), spawn_near_key=bool(tr["spawn_near_key"][0]),
                   max_steps=31, pickup_enabled=False)
    obs, info = env.reset()
    np.testing.assert_array_equal(obs, tr["obs"][0, 0])
    for t, a in enumerate(tr["actions"][0]):
        obs, *_, info = env.step(int(a))
        np.testing.assert_array_equal(obs, tr["obs"][0, t + 1])
        assert tuple(info["agent_pos"]) == tuple(tr["agent_pos"][0, t + 1])
    # visit_gap is consistent with the positions.
    pos = [tuple(p) for p in tr["agent_pos"][0]]
    for t in range(1, len(pos)):
        prev = [s for s in range(t) if pos[s] == pos[t]]
        assert tr["visit_gap"][0, t] == (t - prev[-1] if prev else -1)
