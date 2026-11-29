"""M6b: predictor-only fine-tune on cached frozen latents, and the eval.light flags."""

import json
import os

import numpy as np
import torch

from brain.light import LightProbe
from brain.world_model import WorldModel


def _tiny_model(seed=0):
    torch.manual_seed(seed)
    return WorldModel(memory="episodic", content_head="mlp")


def test_latent_loss_matches_sequence_loss():
    from brain.finetune_predictor import latent_sequence_loss

    m = _tiny_model()
    # Non-zero output layer so the predictor is not the identity.
    torch.nn.init.normal_(m.predictor.out.weight, std=0.05)
    g = torch.Generator().manual_seed(1)
    B, L, K, Km = 3, 8, 3, 13
    S = L - K + 1
    obs = torch.randint(0, 256, (B, L + 2, 20, 20, 3), generator=g, dtype=torch.uint8)
    act = torch.randint(0, 5, (B, L + 1), generator=g)
    pv = torch.tensor([True, False, True])
    tok = torch.randn(B, L, Km, 67, generator=g)
    msk = torch.rand(B, L, Km, generator=g) > 0.3
    rtok = torch.randn(B, S, K - 1, Km, 67, generator=g)
    rmsk = torch.rand(B, S, K - 1, Km, generator=g) > 0.3
    with torch.no_grad():
        ref = m.sequence_loss(obs, act, pv, rollout_k=K, w_roll=0.5, sigreg_lambda=0.0, w_content=0.0,
                              mem_tokens=tok, mem_mask=msk, roll_mem_tokens=rtok, roll_mem_mask=rmsk)
        out = latent_sequence_loss(m, m.encode(obs), act, pv, K, 0.5, tok, msk, rtok, rmsk)
    assert torch.allclose(out["pred"], ref["pred"], rtol=1e-5, atol=1e-7)
    assert torch.allclose(out["roll"], ref["roll"], rtol=1e-5, atol=1e-7)


def _synthetic_light_split(path, N, T, seed):
    rng = np.random.default_rng(seed)
    pos = rng.integers(1, 11, (N, T + 1, 2)).astype(np.int8)
    lpos = rng.integers(1, 11, (N, T + 1, 2)).astype(np.int8)
    vis = (np.abs(lpos.astype(int) - pos.astype(int)) <= 2).all(-1)
    np.savez(path, obs=rng.integers(0, 256, (N, T + 1, 20, 20, 3), dtype=np.uint8),
             actions=rng.integers(0, 5, (N, T)).astype(np.int8), agent_pos=pos, light_pos=lpos, light_visible=vis)


def test_finetune_leaves_encoder_byte_identical(tmp_path):
    from brain.finetune_predictor import main, state_sha

    prefix = str(tmp_path / "light_")
    _synthetic_light_split(prefix + "train.npz", 6, 20, 0)
    _synthetic_light_split(prefix + "val.npz", 3, 20, 1)
    base = _tiny_model()
    ck = str(tmp_path / "wm.pt")
    base.save(ck, extra={"train_args": {}})
    probe = str(tmp_path / "probe.pt")
    torch.save({"state_dict": LightProbe(64).state_dict(), "world_model": ck}, probe)
    out, res = str(tmp_path / "ft.pt"), str(tmp_path / "ft.json")
    rc = main(["--ckpt", ck, "--probe", probe, "--data-prefix", prefix, "--out", out, "--results", res,
               "--cache", str(tmp_path / "cache.npz"), "--steps", "4", "--warmup", "1", "--batch", "4",
               "--n-curve", "2", "--lr", "1e-2", "--device", "cpu", "--skip-m6-check"])
    assert rc == 0
    ft = WorldModel.load(out)
    b = WorldModel.load(ck)
    assert state_sha(ft.encoder) == state_sha(b.encoder)
    for k, v in b.encoder.state_dict().items():
        assert torch.equal(v, ft.encoder.state_dict()[k])
    assert state_sha(ft.content) == state_sha(b.content)
    assert state_sha(ft.predictor) != state_sha(b.predictor)        # the predictor did train
    r = json.load(open(res))
    assert r["encoder_unchanged"] and r["encoder_sha256_before"] == r["encoder_sha256_after"]
    assert [p["step"] for p in r["curve"]] == [0, 2, 4]
    assert ft.extra["finetune"]["results"] == res
    assert os.path.exists(ck)


def test_finetune_refuses_to_overwrite_base(tmp_path):
    import pytest

    from brain.finetune_predictor import main

    with pytest.raises(SystemExit):
        main(["--ckpt", str(tmp_path / "wm.pt"), "--out", str(tmp_path / "wm.pt")])


def test_eval_light_flags_keep_default_paths():
    from eval.light import build_parser, resolve_readouts

    d = build_parser().parse_args([])
    assert d.ckpt == "checkpoints/wm_light_episodic.pt" and d.out == "results/light.json"
    assert resolve_readouts(d) == "fit"                                # M6 behaviour: fit and write the readouts
    f = build_parser().parse_args(["--ckpt", "checkpoints/wm_light_episodic_ft.pt", "--out", "results/light_ft.json"])
    assert f.out == "results/light_ft.json"
    assert resolve_readouts(f) == "load"                               # M6b: load the M6 readouts, never write
    assert f.probe_out == d.probe_out and f.decoder_out == d.decoder_out
