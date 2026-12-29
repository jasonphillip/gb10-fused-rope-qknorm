"""Compiler-traceable fused Q/K RMSNorm + NeoX half-split RoPE Triton kernel."""
from .kernel import (
    HAS_TRITON,
    HAS_TRITON_OP,
    MAX_TILE_ELEMS,
    SUPPORTED_DTYPES,
    SUPPORTED_HALF_DS,
    SUPPORTED_HEAD_DIMS,
    build_rope_cache,
    eager_rope_qknorm,
    fp32_reference_rope_qknorm,
    fused_rope_qknorm,
    is_triton_k1_supported,
)

__all__ = [
    "HAS_TRITON",
    "HAS_TRITON_OP",
    "MAX_TILE_ELEMS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_HALF_DS",
    "SUPPORTED_HEAD_DIMS",
    "build_rope_cache",
    "eager_rope_qknorm",
    "fp32_reference_rope_qknorm",
    "fused_rope_qknorm",
    "is_triton_k1_supported",
]
