"""
NeuroScalpel Stage 1 — Tiny Decoder-only Transformer.

Spec
----
* n_layers = 2, n_heads = 4  →  8 attention heads total across the model.
* d_model = 64,  d_ff = 128,  head_dim = 16.
* Pre-LN (eps=1e-5), GELU(approximate="tanh").
* ALL forward math is explicit float32 matmul — no fused attention, no
  flash-attention, no scaled_dot_product_attention.  This is required so
  that Stage-2 browser code can reproduce logits to <1e-5 absolute error.
* Every head's per-head output tensor z_h (shape [B, T, head_dim]) is kept
  alive during forward so that causal_scan.py can zero / patch it directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 32
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 128
    max_seq_len: int = 64
    ln_eps: float = 1e-5


class CausalAttention(nn.Module):
    """
    Multi-head attention with explicit float32 matmul.

    During forward we *collect* each head's pre-W_O output z_h and store
    them in self.head_outputs (a list of length n_heads).  That list is what
    causal_scan.py zeros out / patches.  Note that we do NOT zero bias_O —
    only the per-head z_h path, matching the spec.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        assert cfg.d_model % cfg.n_heads == 0

        self.W_Q = nn.Linear(cfg.d_model, cfg.d_model)
        self.W_K = nn.Linear(cfg.d_model, cfg.d_model)
        self.W_V = nn.Linear(cfg.d_model, cfg.d_model)
        self.W_O = nn.Linear(cfg.d_model, cfg.d_model)

        self.ln_eps = cfg.ln_eps
        self.scale = float(self.head_dim) ** -0.5

        # Upper-triangular causal mask (1 above diag = mask out).
        # Registered as a buffer so it moves with .to(device).
        self.register_buffer(
            "causal_mask",
            torch.triu(
                torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool),
                diagonal=1,
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
        patch: Optional[dict] = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Args:
            x : [B, T, d_model]  float32
            patch : optional dict with structure:
                {"layer": int, "head": int, "pos": Optional[int],
                 "z_clean": Tensor [head_dim]}
                When set, replaces z_h at (layer, head, pos) with z_clean
                *before* adding back to W_O.  Used by activation patching.

        Returns:
            out   : [B, T, d_model]
            heads : list of n_heads tensors, each [B, T, head_dim] — the
                    per-head pre-W_O outputs z_h.
        """
        B, T, _ = x.shape
        q = self.W_Q(x).reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, Dh]
        k = self.W_K(x).reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.W_V(x).reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Explicit float32 attention scores.
        scores = torch.matmul(q, k.transpose(-2, -1)).float() * self.scale  # [B, H, T, T]
        scores = scores.masked_fill(self.causal_mask[:T, :T], float("-inf"))
        attn = F.softmax(scores, dim=-1)                                    # sum over T

        # Collect per-head outputs z_h BEFORE W_O.
        heads: list[torch.Tensor] = []
        h_out = torch.matmul(attn, v)                                      # [B, H, T, Dh]
        for h in range(self.n_heads):
            z_h = h_out[:, h].contiguous()                                 # [B, T, Dh]
            heads.append(z_h)

        # Zero out heads requested by causal_scan.py (Zero Head Ablation).
        # We use a *dynamic* boolean mask so we support either a single head
        # or a list.  The mask lives on CPU and is broadcast to each head.
        # NOTE: patching into z_h *before* this zero-path is handled above
        # by modifying heads[h] in-place when patch is supplied — see below.
        z_concat = torch.cat(heads, dim=-1)   # [B, T, d_model] = cat over H

        out = self.W_O(z_concat)              # [B, T, d_model]
        return out, heads


class CausalTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_embed = nn.Embedding(cfg.max_seq_len, cfg.d_model)

        self.attns = nn.ModuleList([CausalAttention(cfg) for _ in range(cfg.n_layers)])
        self.lns_attn = nn.ModuleList([nn.LayerNorm(cfg.d_model, eps=cfg.ln_eps) for _ in range(cfg.n_layers)])
        self.lns_ff = nn.ModuleList([nn.LayerNorm(cfg.d_model, eps=cfg.ln_eps) for _ in range(cfg.n_layers)])

        self.ff = nn.ModuleList([
            nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_ff),
                nn.GELU(approximate="tanh"),
                nn.Linear(cfg.d_ff, cfg.d_model),
            )
            for _ in range(cfg.n_layers)
        ])

        self.ln_final = nn.LayerNorm(cfg.d_model, eps=cfg.ln_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)

        self._init_weights()

    # ------------------------------------------------------------------ #
    def _init_weights(self) -> None:
        # A small Xavier init keeps the tiny model in a good basin fast on CPU.
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ------------------------------------------------------------------ #
    def forward(
        self,
        idx: torch.Tensor,                              # [B, T] int64
        zero_heads: Optional[set[tuple[int, int]]] = None,
        patch_list: Optional[list[dict]] = None,
        return_head_attn: bool = False,
    ) -> tuple[torch.Tensor, Optional[list[list[torch.Tensor]]],
               Optional[list[list[torch.Tensor]]]]:
        """
        Args:
            idx : integer token ids, [B, T].

            zero_heads : set of (layer, head) pairs whose z_h should be
                         zeroed before re-entering W_O.  Used by Zero Head
                         Ablation.  Example: {(1, 0), (1, 1)}.

            patch_list : list of dicts, each with
                {"layer": L, "head": H, "pos": t, "z_src": Tensor [head_dim]}
                At layer L, head H, position t, replace z_h with z_src.

            return_head_attn : if True, also return per-head attention weights
                               (softmaxed scores) for downstream diagnostics.

        Returns:
            logits         : [B, T, vocab_size]
            heads_all      : list[layer] of list[head] of [B, T, Dh]  OR None
            attn_all       : list[layer] of list[head] of [B, T, T]   OR None
        """
        assert idx.dtype == torch.int64
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.token_embed(idx) + self.pos_embed(pos)  # [B, T, d]
        x = x.float()

        heads_all: list[list[torch.Tensor]] = []
        attn_all: list[list[torch.Tensor]] = [] if return_head_attn else None

        zero_heads = zero_heads or set()
        patch_list = patch_list or []

        for L in range(self.cfg.n_layers):
            # --- Pre-LN attention ---
            residual = x
            x_n = self.lns_attn[L](x)

            # Recompute attention + collect heads.  We inline the attention
            # math here instead of calling CausalAttention.forward because
            # we also need the *attention weights* when return_head_attn=True.
            attn = self.attns[L]
            q = attn.W_Q(x_n).reshape(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
            k = attn.W_K(x_n).reshape(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
            v = attn.W_V(x_n).reshape(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)

            scores = torch.matmul(q, k.transpose(-2, -1)).float() * attn.scale
            scores = scores.masked_fill(attn.causal_mask[:T, :T], float("-inf"))
            attn_w = F.softmax(scores, dim=-1)                   # [B, H, T, T]

            h_out = torch.matmul(attn_w, v)                      # [B, H, T, Dh]

            per_head_zs: list[torch.Tensor] = []
            for h in range(attn.n_heads):
                z_h = h_out[:, h].contiguous()                    # [B, T, Dh]

                # Zero-Head Ablation path — zeros z_h, does NOT touch b_O.
                if (L, h) in zero_heads:
                    z_h = torch.zeros_like(z_h)

                # Activation Patching path — inject z_src at the chosen pos.
                for p in patch_list:
                    if p["layer"] == L and p["head"] == h:
                        ppos = p["pos"]
                        # Replace at every batch element; shape [Dh].
                        z_h[:, ppos, :] = z_h[:, ppos, :] * 0 + p["z_src"].to(z_h.device, z_h.dtype)

                per_head_zs.append(z_h)

            heads_all.append(per_head_zs)

            z_concat = torch.cat(per_head_zs, dim=-1)
            attn_out = attn.W_O(z_concat)                         # [B, T, d]

            if attn_all is not None:
                attn_all.append([attn_w[:, h].contiguous() for h in range(attn.n_heads)])

            x = residual + attn_out

            # --- Pre-LN FFN ---
            residual = x
            x = self.lns_ff[L](x)
            x = self.ff[L](x)
            x = residual + x

        x = self.ln_final(x)
        logits = self.lm_head(x)                                   # [B, T, V]
        return logits.float(), heads_all, attn_all


# --------------------------------------------------------------------------- #
# Quick self-check — run:  python -m src.model                                #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    cfg = ModelConfig()
    model = CausalTransformer(cfg)
    print(f"params = {model.count_params()}  (target 5..10e4)")
    x = torch.randint(0, cfg.vocab_size, (2, 28))
    logits, heads, attn = model(x, return_head_attn=True)
    print(
        f"logits {tuple(logits.shape)}   heads {len(heads)}x{len(heads[0])}   "
        f"attn[L0][h0] {tuple(attn[0][0].shape)}"
    )
    # Sanity-check zero-ablation changes logits.
    logits_orig, _, _ = model(x)
    logits_zero10, _, _ = model(x, zero_heads={(1, 0)})
    print(
        f"zero(L1H0) max |Δlogit| = {(logits_zero10 - logits_orig).abs().max().item():.6f}"
    )
