"""Small CNN encoder: 20x20x3 uint8 flashlight view -> latent z (64 dims; 48 until M2b)."""

from __future__ import annotations

import torch
from torch import nn

Z_DIM = 64   # M2b: 48 could not hold content and a linear position code at once


class Encoder(nn.Module):
    """``[..., 20, 20, 3]`` uint8 (or float in 0..255) -> ``[..., z_dim]``.

    The view is a 5x5 grid of 4x4-pixel cells, so the first layer is a
    cell-aligned 4x4/stride-4 "patchify" conv (one feature vector per cell),
    then a 1x1 conv (per-cell MLP), one 3x3 conv (neighbouring cells), and an MLP
    over the flattened 5x5 map. The output is a raw linear projection (no
    normalisation): SIGReg shapes its distribution.

    Full-resolution 3x3 convs were ~6x slower to train on MPS (conv backward is
    the bottleneck there) for no benefit at this cell-aligned resolution.
    """

    def __init__(self, z_dim: int = Z_DIM, width: int = 64, hidden: int = 256, img: int = 20, cell: int = 4):
        super().__init__()
        self.z_dim = z_dim
        self.conv = nn.Sequential(
            nn.Conv2d(3, width, cell, stride=cell), nn.GELU(),
            nn.Conv2d(width, width, 1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
        )
        side = img // cell
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width * side * side, hidden), nn.GELU(),
            nn.Linear(hidden, z_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        lead = obs.shape[:-3]
        x = obs.reshape(-1, *obs.shape[-3:]).permute(0, 3, 1, 2).float() / 255.0
        z = self.head(self.conv(x))
        return z.reshape(*lead, self.z_dim)
