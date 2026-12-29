# gb10-fused-rope-qknorm

Compiler-traceable fused Q/K RMSNorm + NeoX half-split Rotary Position Embedding (RoPE) Triton kernel (`forward` + wave-aligned persistent `backward`) verified on NVIDIA GB10 (`sm_121`).

## Overview

Modern GQA/MQA Transformers apply per-head RMSNorm to queries (`[B, T, Hq, D]`) and keys (`[B, T, Hkv, D]`) immediately before RoPE. Standard eager execution materializes intermediate BF16 normalized tensors before rotation and accumulates `dw` with BF16 rounding error; wrapping a custom `torch.autograd.Function` in `@torch.compiler.disable` breaks `torch.compile` into per-layer subgraphs and triggers extra `.contiguous()` copies on packed `w_qkv.split(...)` views.

`gb10_rope_qknorm.fused_rope_qknorm`:
1. Fuses asymmetric GQA (`Hq != Hkv`) Q/K RMSNorm + NeoX half-split RoPE into a single forward launch and a wave-aligned persistent backward launch accumulating `dwq` and `dwk` in FP32 registers without global atomics.
2. Accepts arbitrary 4D `(B, T, H, D)` strides whenever `stride(-1) == 1` (eliminating `.contiguous()` copies after packed QKV projections and attention transposes).
3. Integrates with `torch.compile(fullgraph=True)` via `torch.library.triton_op` + `wrap_triton` + `register_autograd` (`0` graph breaks).

## Supported Inputs & Fallback Policy

| Parameter | Requirement | Unsupported Input Behavior |
| :--- | :--- | :--- |
| `q`, `k` | 4D `[B, T, Hq, D]` and `[B, T, Hkv, D]` on same device/dtype (`Hq` and `Hkv` may differ) | Rank/shape/device mismatch always raises `ValueError` |
| Head dim `D` | `D in {16, 32, 64, 128, 256, 512}` (`D // 2 in {8, 16, 32, 64, 128, 256}`) | Odd `D <= 0` raises `ValueError`; other even `D` (e.g. `96`) falls back to PyTorch when `allow_fallback=True` or raises `RuntimeError` when `allow_fallback=False` |
| Head tile | `next_pow2(max(Hq, Hkv)) * (D // 2) <= 16384` | Falls back when `allow_fallback=True`; raises `RuntimeError` when `allow_fallback=False` |
| `dtype` | `torch.bfloat16`, `torch.float16`, `torch.float32` | Other floating dtypes fall back (`allow_fallback=True`) or raise `RuntimeError` |
| `wq`, `wk` | 1D `[D]` floating-point scale weights | Wrong shape raises `ValueError` |
| `cos`, `sin` | 2D `[>=T, D // 2]` RoPE tables | Wrong shape raises `ValueError` |
| Device | CUDA with Triton + `torch.library.triton_op` (`torch>=2.6`) | CPU tensors cleanly use `eager_rope_qknorm` when `allow_fallback=True` |

## Quickstart, Tests & Reproducible Benchmarks

```bash
# Run unit tests (works on CPU or CUDA with stdlib unittest or pytest)
PYTHONPATH=. python3 -m unittest discover -s tests -v

# Minimal GQA attention block example (torch.compile(fullgraph=True) on CUDA)
PYTHONPATH=. python3 examples/minimal_attention_block.py

# Recompute 5-shape Fwd+Bwd microbenchmark (hot-queued and 32 MiB L2-flushed) on CUDA
PYTHONPATH=. python3 benchmarks/reproduce_benchmark.py --suite shapes

# Standalone A vs C compiled Transformer training comparison (fresh subprocesses + empty caches)
PYTHONPATH=. python3 benchmarks/reproduce_benchmark.py --suite train --reps 3 --steps 100
```

## Measured Results on NVIDIA GB10 (`sm_121`, PyTorch 2.15.0a0, CUDA 13.4, Triton 3.8.0)

### 1. Full 22.55M-Parameter Transformer Training (Controlled A / B / C Comparison)

6-layer Transformer (`22,551,808` parameters, `d_model=512, n_heads=8, head_dim=64, d_ff=1536, vocab_size=2048, seq_len=512, batch_size=12`, BF16 compute + FP32 master weights, `FlexAttention`, compiled Muon NS-5 + fused AdamW) trained for `200` updates (`10` warmup + `190` steady = `1,228,800` tokens) on real BPE-2048 tokenized Python code across 3 Latin-square rotated repetitions in fresh subprocesses with empty compiler caches per trial (`results/gb10_sm121_training_summary.json`):

| Configuration | Warm `tok/s` Median (Min–Max) | Mean Warm Step `ms` Median | Cold Compile Overhead Median | 200-Step Total Elapsed (Incl. Cold Compile) Median | Peak VRAM | Held-Out Val BPB Median |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A:** Standard `torch.compile` PyTorch | `172,697` (`172,674–173,263`) | `35.575 ms` | `22.534 s` | `29.496 s` (`29.439–29.538`) | `991.0 MiB` | `1.65683` |
| **B:** Only K1 (`@torch.compiler.disable`) | `170,512` (`168,988–171,449`) | `36.031 ms` | `11.895 s` | `19.015 s` (`18.907–19.057`) | `1,061.0 MiB` | `1.65639` |
| **C:** Only K1 (`triton_op` verified) | **`178,222`** (`178,141–178,740`) | **`34.471 ms`** | `20.667 s` | `27.389 s` (`27.248–27.556`) | `993.0 MiB` | `1.65662` |

- **Primary comparison (C vs A):** Verified K1 increases warm steady training throughput by **`+3.17%` median** (`[+3.16%, +3.20%]`, spread `0.04%`), cuts mean warm step time by **`-3.07%` (`-1.10 ms/step`)**, reduces cold compile overhead by **`-8.15%` (`-1.87 s`)**, and cuts cold-cache 200-step total elapsed time by **`-6.96%` (`-2.11 s`)** with `+2.0 MiB` (`+0.20%`) peak VRAM and matching validation BPB (`|Δ| <= 0.00050` BPB).
- **Integration tradeoff (C vs B):** Removing `@torch.compiler.disable` and 4D `.contiguous()` copies improves warm throughput by **`+4.52%`** and saves **`68.0 MiB` (`-6.41%`)** peak VRAM, whereas `@torch.compiler.disable` (B) compiles faster on cold empty caches (`11.90 s` vs `20.67 s`) because Dynamo deduplicates broken per-layer subgraphs across identical blocks (Run C overtakes Run B's cold-compile shortcut after `~5,620` updates, and beats both A and B immediately when persistent compiler caches are enabled).

### 2. Five-Shape Forward + Backward Microbenchmarks (`results/gb10_sm121_5shapes.json`)

New verified `triton_op` measurements under `torch.compile(fullgraph=True)` with a **32 MiB L2 flush** (`> 24 MiB` GB10 unified L2) before every timed call, shown strictly separated from historical archived hot-L2 `autograd.Function` timings:

| Shape `(B, T, Hq, Hkv, D)` | New `32 MiB` L2-Flushed Eager `p50` | New `32 MiB` L2-Flushed `compile` `p50` | New `32 MiB` L2-Flushed K1 `p50` (vs `compile`) | New Hot-Queued K1 `p50` (vs `compile`) | Historical Archived Hot-L2 (`compile` -> `custom`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `(4, 1024, 8, 8, 64)` | `2.421 ms` | `0.976 ms` | **`0.725 ms` (`1.35x`)** | `0.166 ms` (`4.75x`) | `0.322 -> 0.165 ms` (`1.95x`; fwd-only `0.59x`) |
| `(2, 2048, 16, 2, 128)` | `2.361 ms` | `1.118 ms` | **`0.676 ms` (`1.65x`)** | `0.920 ms` (`1.01x`) | `0.995 -> 0.432 ms` (`2.30x`) |
| `(2, 2048, 32, 8, 128)` | `5.167 ms` | `2.058 ms` | **`1.420 ms` (`1.45x`)** | `1.089 ms` (`1.57x`) | `2.300 -> 1.011 ms` (`2.27x`) |
| `(1, 4096, 32, 4, 128)` | `4.798 ms` | `1.863 ms` | **`1.239 ms` (`1.50x`)** | `1.327 ms` (`1.13x`) | `2.019 -> 0.868 ms` (`2.33x`) |
| `(1, 2048, 32, 16, 256)` | `6.335 ms` | `2.405 ms` | **`1.486 ms` (`1.62x`)** | `1.231 ms` (`1.65x`) | `2.647 -> 1.291 ms` (`2.05x`) |

Across all 5 shapes, `fused_rope_qknorm` achieves `0.007812–0.007813` forward/input-gradient max abs error (`0.5` BF16 ULP) and `0.00364–0.00388` scale-normalized `dw` error against an independent FP64/FP32 reference (vs `0.061–0.338` `dw` error in unfused BF16 eager PyTorch).

## Provenance, Attribution & License

First-party Triton and PyTorch operator implementation released under the [MIT License](LICENSE). Runtime dependencies are PyTorch (BSD-3-Clause) and Triton (MIT). Mathematical formulations follow RMSNorm (Zhang & Sennrich, 2019), RoFormer rotary embeddings (Su et al., 2021), and QK-Norm attention stabilization (Henry et al., 2020; Dehghani et al., 2023).
