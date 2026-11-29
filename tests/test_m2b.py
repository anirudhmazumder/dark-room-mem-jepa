"""M2b tests: content targets, the pure-JEPA switch, wall bumps, content-probe labels, check fixes."""

import json

import numpy as np
import torch

from brain.encoder import Z_DIM
from brain.world_model import N_CONTENT, WorldModel, content_targets
from data import collect as C
from eval import probes as P


def test_content_targets_from_pixels_hand_made_image():
    img = np.zeros((20, 20, 3), np.uint8)
    img[0:4, 0:4] = [255, 0, 0]                 # cell (row 0, col 0) solid red
    img[8:12, 12:16, 2] = 255                    # cell (row 2, col 3) blue ...
    img[8:10, 12:16, 2] = 0                      # ... top half black -> mean 0.5
    img[16:20, 4:8, 1] = 51                      # cell (row 4, col 1) green 51/255 = 0.2
    t = content_targets(torch.from_numpy(img))
    assert t.shape == (N_CONTENT,)
    grid = t.reshape(5, 5, 3).numpy()
    np.testing.assert_allclose(grid[0, 0], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(grid[2, 3], [0.0, 0.0, 0.5], atol=1e-6)
    np.testing.assert_allclose(grid[4, 1], [0.0, 0.2, 0.0], atol=1e-6)
    mask = np.ones((5, 5), bool)
    mask[0, 0] = mask[2, 3] = mask[4, 1] = False
    assert (grid[mask] == 0).all()
    # Leading dims are kept and every value is in [0, 1].
    batch = torch.randint(0, 256, (2, 3, 20, 20, 3), dtype=torch.uint8)
    tb = content_targets(batch)
    assert tb.shape == (2, 3, N_CONTENT) and tb.min() >= 0 and tb.max() <= 1
    manual = batch[1, 2].float().reshape(5, 4, 5, 4, 3).mean((1, 3)).reshape(-1) / 255
    torch.testing.assert_close(tb[1, 2], manual)


def _batch(B=3, L=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randint(0, 256, (B, L + 2, 20, 20, 3), dtype=torch.uint8, generator=g)
    act = torch.randint(0, 5, (B, L + 1), generator=g)
    return obs, act, torch.tensor([True, False, True][:B])


def test_w_content_zero_is_the_pure_recipe():
    torch.manual_seed(0)
    old = WorldModel()                                  # pure recipe: no content head at all
    assert old.content is None
    torch.manual_seed(0)
    new = WorldModel(content_head="linear")
    # The content head is built last, so encoder/predictor init is unchanged...
    for (k, a), (k2, b) in zip(old.state_dict().items(), new.state_dict().items()):
        assert k == k2
        torch.testing.assert_close(a, b)
    assert new.n_params() == old.n_params() + Z_DIM * N_CONTENT + N_CONTENT
    obs, act, pv = _batch()
    torch.manual_seed(1)
    l_old = old.sequence_loss(obs, act, pv)
    torch.manual_seed(1)
    l_new0 = new.sequence_loss(obs, act, pv, w_content=0.0)
    assert l_new0["loss"].item() == l_old["loss"].item()
    assert l_new0["content"].item() == 0.0
    torch.manual_seed(1)
    l_new1 = new.sequence_loss(obs, act, pv, w_content=1.0)
    assert l_new1["content"].item() > 0
    torch.testing.assert_close(l_new1["loss"], l_old["loss"] + l_new1["content"])
    l_new1["loss"].backward()
    assert all(p.grad is not None for p in new.content.parameters())
    assert all(p.grad is not None for p in new.encoder.parameters())


def test_train_builds_no_content_head_when_weight_zero(tmp_path, monkeypatch):
    C.main(["--n-train", "4", "--n-val", "2", "--T", "20", "--out-dir", str(tmp_path / "data")])
    from brain import train
    for w, has_head in (("0", False), ("1.0", True)):
        ck = tmp_path / f"wm_{w}.pt"
        res = tmp_path / f"train_{w}.json"
        train.main(["--data", str(tmp_path / "data"), "--steps", "2", "--L", "4", "--batch", "4",
                    "--warmup", "1", "--eval-every", "1000", "--log-every", "1", "--device", "cpu",
                    "--w-content", w, "--out", str(ck), "--results", str(res)])
        m = WorldModel.load(str(ck))
        assert (m.content is not None) == has_head
        assert "content" in json.load(open(res))["curves"]


def test_collector_produces_wall_bumps():
    d = C.collect(np.arange(0, 30), T=60)
    s = C.stats(d)
    moved = np.any(d["agent_pos"][:, 1:] != d["agent_pos"][:, :-1], axis=-1)
    bumps = (d["actions"] < 4) & ~moved
    assert bumps.sum() > 0
    assert s["frac_wall_bump"] == bumps.mean() > 0
    # With random actions switched off the policy only ever picks free moves.
    d0 = C.collect(np.arange(0, 30), T=60, p_random=0.0)
    moved0 = np.any(d0["agent_pos"][:, 1:] != d0["agent_pos"][:, :-1], axis=-1)
    assert ((d0["actions"] < 4) & ~moved0).sum() == 0


def test_view_cell_labels_match_observations():
    d = C.collect(np.arange(5, 9), T=25)
    lab, mism = P.view_cell_labels(d)
    assert mism == 0 and lab.shape == (4, 26, 5, 5)
    agg = P.key_aggregates(lab)
    np.testing.assert_array_equal(agg[:, 2].astype(bool), d["key_visible"].ravel())
    # The cell under the agent is never a wall or outside the grid.
    assert not np.isin(lab[:, :, 2, 2], [P.CELL_WALL, P.CELL_OUTSIDE]).any()
    # Key cells are drawn gold in the observation.
    i, t, r, c = np.argwhere(lab == P.CELL_KEY)[0]
    cell = d["obs"][i, t, r * 4:(r + 1) * 4, c * 4:(c + 1) * 4]
    assert (cell == [246, 204, 28]).all(-1).sum() >= 8


def test_content_probe_recovers_labels_from_pixels():
    # Features that plainly contain the content (per-cell mean colours) must probe well.
    d = C.collect(np.arange(0, 60), T=60)
    lab, _ = P.view_cell_labels(d)
    X = content_targets(torch.from_numpy(d["obs"].reshape(-1, 20, 20, 3))).numpy().astype(np.float64)
    n = 40 * 61
    prob, agg = P.content_probe(X[:n], lab[:40].reshape(-1, 5, 5), X[n:], kind="linear", epochs=150)
    r = P.score_content(prob, agg, lab[40:].reshape(-1, 5, 5))
    assert r["inner8"]["wall_bal_acc"] > 0.95
    assert r["inner8"]["rug_present_bal_acc"] > 0.9
    assert r["key_under_agent"]["bal_acc"] > 0.9   # (in-view is an OR over cells: not linear)
