"""The trained models shipped in checkpoints/ (DECISIONS D16) match their manifest and the
current code: right bytes, loadable with weights_only, configs the code expects."""

import json
import os

import pytest

from brain.belief import VIEW, BeliefDecoder, N_CLASSES
from brain.encoder import Z_DIM
from brain.heads import Heads
from brain.world_model import WorldModel
from scripts.make_manifest import CKPT_DIR, SHIPPED, sha256

MANIFEST = os.path.join(CKPT_DIR, "MANIFEST.json")
present = all(os.path.exists(os.path.join(CKPT_DIR, n)) for n in SHIPPED)
pytestmark = pytest.mark.skipif(not present, reason="trained checkpoints not present")


def test_manifest_matches_files_on_disk():
    assert os.path.exists(MANIFEST), "checkpoints/MANIFEST.json missing: run scripts/make_manifest.py"
    man = json.load(open(MANIFEST))
    assert set(man["files"]) == set(SHIPPED)
    for name, e in man["files"].items():
        p = os.path.join(CKPT_DIR, name)
        assert os.path.getsize(p) == e["bytes"], name
        assert sha256(p) == e["sha256"], f"{name} differs from the manifest (stale or retrained without updating it)"


@pytest.mark.parametrize("memory", ["none", "episodic"])
def test_checkpoints_load_and_match_code(memory):
    wm = WorldModel.load(os.path.join(CKPT_DIR, f"wm_{memory}.pt"))          # weights_only=True, strict state dict
    assert wm.config["memory"] == memory
    assert wm.config["z_dim"] == Z_DIM
    assert wm.config["content_head"] == "mlp"                                   # D9/D11 recipe
    assert wm.n_params() < 2_000_000
    h = Heads.load(os.path.join(CKPT_DIR, f"heads_{memory}.pt"))
    assert h.config["z_dim"] == Z_DIM
    assert h.extra.get("world_model", "").endswith(f"wm_{memory}.pt")
    b = BeliefDecoder.load(os.path.join(CKPT_DIR, f"belief_{memory}.pt"))
    assert b.config["z_dim"] == Z_DIM
    assert b.net[-1].out_features == VIEW * VIEW * N_CLASSES
    assert b.extra.get("world_model", "").endswith(f"wm_{memory}.pt")
