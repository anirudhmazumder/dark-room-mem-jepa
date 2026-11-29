"""Device selection: MPS if available, else CPU."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import torch  # noqa: E402


def get_device(prefer: str | None = None) -> torch.device:
    """Return ``torch.device('mps')`` when available, otherwise CPU.

    ``prefer`` ("cpu"/"mps") overrides the automatic choice when given.
    """
    if prefer == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
