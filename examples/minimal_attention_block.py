#!/usr/bin/env python3
"""Minimal self-contained GQA attention block example using `fused_rope_qknorm` + `torch.compile`."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb10_rope_qknorm import build_rope_cache, fused_rope_qknorm


class GQAAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 512, n_q_heads: int = 8, n_kv_heads: int = 2) -> None:
        super().__init__()
        assert d_model % n_q_heads == 0
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_q_heads
        qkv_out = (n_q_heads + 2 * n_kv_heads) * self.head_dim
        self.w_qkv = nn.Linear(d_model, qkv_out, bias=False)
        self.w_out = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm = nn.Parameter(torch.ones(self.head_dim))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q_dim = self.n_q_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        q, k, v = self.w_qkv(x).split([q_dim, kv_dim, kv_dim], dim=-1)
        q = q.view(b, t, self.n_q_heads, self.head_dim)
        k = k.view(b, t, self.n_kv_heads, self.head_dim)
        v = v.view(b, t, self.n_kv_heads, self.head_dim)

        q, k = fused_rope_qknorm(
            q,
            k,
            self.q_norm.to(q.dtype),
            self.k_norm.to(k.dtype),
            cos,
            sin,
            eps=1e-6,
            allow_fallback=not x.is_cuda,
        )
        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            enable_gqa=(self.n_q_heads != self.n_kv_heads),
        )
        return x + self.w_out(attn.transpose(1, 2).contiguous().view(b, t, d))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    block = GQAAttentionBlock(d_model=512, n_q_heads=8, n_kv_heads=2).to(device=device, dtype=dtype)
    cos, sin = build_rope_cache(seq_len=256, head_dim=64, device=device, dtype=dtype)
    x = torch.randn((2, 256, 512), device=device, dtype=dtype, requires_grad=True)

    fn = torch.compile(block, fullgraph=True) if device.type == "cuda" else block
    out = fn(x, cos, sin)
    loss = out.float().pow(2).mean()
    loss.backward()
    print(f"device={device}, dtype={dtype}, loss={loss.item():.6f}, q_norm.grad_norm={block.q_norm.grad.float().norm().item():.6f}")


if __name__ == "__main__":
    main()
