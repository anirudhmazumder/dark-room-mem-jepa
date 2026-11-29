"""Predictor: 2-layer transformer over recent (z, action) pairs plus memory tokens.

Tokens:
* H history tokens, oldest first: ``z_proj(z_i) + act_emb(a_i) + pos_emb(i)``.
  The last one is the "now" token ``(z_t, a_t)``: the latent now and the action
  about to be taken. A history slot with no frame (start of episode) uses a
  learned pad vector and a pad action.
* K memory tokens ``mem_proj(m_k) + mem_type`` (``m_k`` laid out as in
  ``brain.memory.make_memory_tokens``); K = 0 for ``memory=none``.

Output: ``z_hat_{t+1} = z_t + out(LN(h_now))`` (residual on the current latent).

Two code paths, same parameters, same maths:
* K = 0 (``memory=none``): ``nn.TransformerEncoder`` as in M2 (unchanged).
* K > 0: :meth:`Predictor._forward_fast` runs the same pre-norm layers by hand
  with ``F.scaled_dot_product_attention``. It (a) pads the token sequence with
  masked dummy tokens to a multiple of 8 (MPS attention kernels are ~3x faster
  on 16 tokens than on 15) and (b) in the last layer computes queries only for
  the H history tokens, because only the "now" token's output is read. Both are
  exact: a masked key gets zero attention weight, and no other output depends on
  the skipped queries. ``tests/test_m3.py`` checks it against the
  ``nn.TransformerEncoder`` path. This made the episodic model fit the 15-minute
  training budget (M3 report).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from brain.encoder import Z_DIM
from brain.memory import MEM_TOKEN_DIM

N_ACTIONS = 5


class Predictor(nn.Module):
    def __init__(self, z_dim: int = Z_DIM, d_model: int = 128, n_layers: int = 2, n_heads: int = 4,
                 d_ff: int = 256, history: int = 2, mem_dim: int = MEM_TOKEN_DIM):
        super().__init__()
        self.z_dim, self.history, self.mem_dim = z_dim, history, mem_dim
        self.z_proj = nn.Linear(z_dim, d_model)
        self.pad_z = nn.Parameter(torch.zeros(d_model))
        self.act_emb = nn.Embedding(N_ACTIONS + 1, d_model)      # index N_ACTIONS = pad
        self.pos_emb = nn.Parameter(torch.zeros(history, d_model))
        self.mem_proj = nn.Linear(mem_dim, d_model)
        self.mem_type = nn.Parameter(torch.zeros(d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, z_dim)
        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.mem_type, std=0.02)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z_hist: torch.Tensor, a_hist: torch.Tensor, hist_valid: torch.Tensor | None = None,
                mem: torch.Tensor | None = None, mem_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Predict the next latent.

        Args:
            z_hist: ``[B, H, z_dim]`` latents, oldest first; ``z_hist[:, -1]`` is ``z_t``.
            a_hist: ``[B, H]`` long, action taken after each history frame
                (``a_hist[:, -1]`` is the action about to be taken).
            hist_valid: ``[B, H]`` bool, False where a history slot has no frame.
                The last slot must always be valid.
            mem: ``[B, K, mem_dim]`` memory tokens or None.
            mem_mask: ``[B, K]`` bool, True for real entries (default: all real).
        Returns:
            ``[B, z_dim]`` predicted ``z_{t+1}``.
        """
        B, H, _ = z_hist.shape
        assert H == self.history, f"expected {self.history} history slots, got {H}"
        zt = self.z_proj(z_hist)
        a = a_hist.long()
        if hist_valid is not None:
            v = hist_valid[..., None]
            zt = torch.where(v, zt, self.pad_z.expand_as(zt))
            a = torch.where(hist_valid, a, torch.full_like(a, N_ACTIONS))
        tokens = zt + self.act_emb(a) + self.pos_emb
        if mem is not None and mem.shape[1] > 0 and not getattr(self, "reference_path", False):
            return self._forward_fast(z_hist, tokens, mem, mem_mask)
        pad_mask = None
        if mem is not None and mem.shape[1] > 0:
            m = self.mem_proj(mem) + self.mem_type
            tokens = torch.cat([tokens, m], dim=1)
            if mem_mask is not None:
                hist_ok = torch.ones(B, H, dtype=torch.bool, device=z_hist.device)
                pad_mask = ~torch.cat([hist_ok, mem_mask.bool()], dim=1)   # True = ignore
        h = self.blocks(tokens, src_key_padding_mask=pad_mask)
        return z_hist[:, -1] + self.out(self.norm(h[:, H - 1]))

    def _forward_fast(self, z_hist: torch.Tensor, hist_tokens: torch.Tensor, mem: torch.Tensor,
                      mem_mask: torch.Tensor | None, multiple: int = 8) -> torch.Tensor:
        """Same computation as the ``nn.TransformerEncoder`` path for K > 0 (see module doc)."""
        B, H, d = hist_tokens.shape
        K = mem.shape[1]
        m = self.mem_proj(mem) + self.mem_type
        valid = torch.ones(B, H + K, dtype=torch.bool, device=mem.device)
        if mem_mask is not None:
            valid[:, H:] = mem_mask.bool()
        x = torch.cat([hist_tokens, m], 1)
        pad = (-(H + K)) % multiple
        if pad:
            x = torch.cat([x, x.new_zeros(B, pad, d)], 1)
            valid = torch.cat([valid, valid.new_zeros(B, pad)], 1)
        attn_mask = valid[:, None, None, :]                          # [B, 1, 1, Tk], True = attend
        layers = self.blocks.layers
        for li, layer in enumerate(layers):
            assert layer.norm_first
            sa = layer.self_attn
            nh = sa.num_heads
            dh = d // nh
            y = layer.norm1(x)
            q_in = y if li < len(layers) - 1 else y[:, :H]           # last layer: only history queries
            Wq, Wk, Wv = sa.in_proj_weight.chunk(3, 0)
            bq, bk, bv = sa.in_proj_bias.chunk(3, 0)
            q = F.linear(q_in, Wq, bq).view(B, -1, nh, dh).transpose(1, 2)
            k = F.linear(y, Wk, bk).view(B, -1, nh, dh).transpose(1, 2)
            v = F.linear(y, Wv, bv).view(B, -1, nh, dh).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            a = sa.out_proj(a.transpose(1, 2).reshape(B, -1, d))
            x = (x if li < len(layers) - 1 else x[:, :H]) + a
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
        return z_hist[:, -1] + self.out(self.norm(x[:, H - 1]))
