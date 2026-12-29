# gb10-fused-rope-qknorm

Compiler-traceable fused Q/K RMSNorm + NeoX half-split Rotary Position Embedding (RoPE) Triton operator (`forward` + wave-aligned persistent `backward`) and NVIDIA GB10 (`sm_121`) `torch.compile` training case study.

See [**CASE_STUDY.md**](CASE_STUDY.md) for the complete nine-trial training report, timing boundaries, TorchDynamo/Inductor trace analysis, `D=96` fallback rounding audit, and separated five-shape microbenchmarks.

## Overview

Modern GQA/MQA Transformers apply per-head RMSNorm to queries (`[B, T, Hq, D]`) and keys (`[B, T, Hkv, D]`) immediately before RoPE. Wrapping a custom `torch.autograd.Function` in `@torch.compiler.disable` forces per-layer Dynamo graph breaks (`gb0098`), while calling `.contiguous()` on packed `w_qkv.split(...)` views and transposed attention gradients launches extra device-to-device copy kernels.

`gb10_rope_qknorm.fused_rope_qknorm` ([gb10_rope_qknorm/kernel.py](gb10_rope_qknorm/kernel.py)) combines two changes:
1. **Traceable `torch.library.triton_op` integration:** Registers forward (`gb10_rope_qknorm::fwd`) and persistent-CTA backward (`gb10_rope_qknorm::bwd`) via `triton_op` + `wrap_triton` + `register_autograd` so `torch.compile(fullgraph=True)` traces into the operator wrapper (`0` graph breaks) rather than breaking the graph or treating it as an opaque `custom_op`.
2. **Zero-copy 4D-strided indexing:** Reads arbitrary 4D `(stride_b, stride_t, stride_h)` views whenever `stride(-1) == 1` and accumulates `dwq`, `dwk` in FP32 registers across wave-aligned persistent CTAs without global atomics.

## Dependencies

- **CPU table verification ([benchmarks/verify_case_study_table.py](benchmarks/verify_case_study_table.py)):** Python `>= 3.10` standard library only.
- **Package import, CPU fallback & CPU unit tests:** Python `>= 3.10`, `torch >= 2.6` (BSD-3-Clause); optional `pytest >= 7.0` (MIT) or stdlib `unittest`.
- **Fused CUDA kernel & `torch.compile(fullgraph=True)`:** CUDA GPU, `torch >= 2.6` (`torch.library.triton_op` + `wrap_triton`), `triton >= 3.2` (MIT). NVIDIA GB10 (`sm_121`) requires an `sm_121`-capable CUDA + Triton build (measured stack: PyTorch `2.15.0a0+875d815502.nv26.10`, CUDA `13.4`, Triton `3.8.0`).

## Supported Inputs, Fallback Policy & Precision Guarantee

| Parameter | Fused Triton Kernel Requirement (`is_triton_k1_supported == True`) | Fallback / Error Behavior |
| :--- | :--- | :--- |
| `q`, `k` | 4D `[B, T, Hq, D]` and `[B, T, Hkv, D]` on same CUDA device & dtype (`Hq != Hkv` allowed) | Rank/shape/device/dtype mismatch always raises `ValueError` |
| Head dim `D` | `D in {16, 32, 64, 128, 256, 512}` (`D // 2 in {8, 16, 32, 64, 128, 256}`) | Odd `D <= 0` raises `ValueError`; unsupported even `D` (e.g. `D=96`) uses `eager_rope_qknorm` when `allow_fallback=True` or raises `RuntimeError` when `allow_fallback=False` |
| Head tile | `next_pow2(max(Hq, Hkv)) * (D // 2) <= 16384` | Falls back (`allow_fallback=True`) or raises `RuntimeError` (`allow_fallback=False`) |
| `dtype` | `torch.bfloat16`, `torch.float16`, `torch.float32` (for `q, k, wq, wk, cos, sin`) | Other floating dtypes fall back (`allow_fallback=True`) or raise `RuntimeError` |
| `wq`, `wk` | 1D `[D]` floating-point scale weights | Wrong shape raises `ValueError` |
| `cos`, `sin` | 2D `[>=T, D // 2]` floating-point RoPE caches | Wrong shape raises `ValueError` |
| Precision rule | **Fused CUDA kernel only:** single-rounding FP32-register precision (`<= 0.01` BF16 fwd, `<= 0.015` `dx`, `<= 0.01` scaled `dw` on tested benchmark distributions) | **Fallback (`eager_rope_qknorm`):** bit-identical to unfused PyTorch, which rounds 4 times in BF16 (`~0.021–0.024` BF16 fwd error vs FP64, e.g. `0.020615` on `D=96` `randn`). Pass `allow_fallback=False` to enforce fused precision. |

## Verification & Benchmark Commands

### 1. CPU Validation (No GPU Required)

```bash
# Rebuild and audit the 9-trial case-study tables and paired deltas directly from results/gb10_sm121_training_trials.jsonl
python3 benchmarks/verify_case_study_table.py

# Run CPU unit tests strictly on CPU (6 tests collected: 5 run, 1 CUDA test skipped cleanly)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python3 -m unittest discover -s tests -v

# Run minimal GQA attention block strictly on CPU (exercises FP32 eager fallback)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python3 examples/minimal_attention_block.py
```

### 2. GPU Kernel Tests & 5-Shape Operator Microbenchmark (CUDA + Triton Required)

```bash
# Run all unit tests including CUDA triton_op + torch.compile(fullgraph=True) parity (0 skips on CUDA)
PYTHONPATH=. python3 -m unittest discover -s tests -v

# Run minimal GQA attention block under torch.compile(fullgraph=True)
PYTHONPATH=. python3 examples/minimal_attention_block.py

# Establish the 5-shape Fwd+Bwd operator microbenchmark ONLY (hot-queued and 32 MiB L2-flushed)
PYTHONPATH=. python3 benchmarks/reproduce_benchmark.py --suite shapes
```

### 3. Full Training Comparison (Standalone Substitute Fixture vs Case-Study Scope)

```bash
# Self-contained synthetic 2-arm (A vs C) training fixture (SDPA + AdamW + random tokens)
PYTHONPATH=. python3 benchmarks/reproduce_benchmark.py --suite train --reps 3 --steps 200
```

> **Scope note:** `--suite train` runs a self-contained synthetic substitute workload (`F.scaled_dot_product_attention` + fused `AdamW` on random token IDs, without Arm `B` or a validation corpus) and is **not** an exact reproduction of the nine-trial case study below. The exact nine-trial experiment ran in an external private training caller (`BenchmarkCausalLM` with `FlexAttention` + compiled Muon NS-5 + fused AdamW, patched with a 3-mode K1 switch) driven by a private subprocess harness over a local pre-tokenized BPE-2048 Python dataset; those external files are intentionally not distributed here. All nine trial records and paired calculations are auditable on CPU via `benchmarks/verify_case_study_table.py`.

## Summary of GB10 (`sm_121`) Case-Study Results

### 1. Nine-Trial 22.55M Transformer Training (`200` Updates = `10` Warmup + `190` Steady, `3x3` Latin Square)

All trials ran in fresh subprocesses with separate empty Triton/Inductor caches ([results/gb10_sm121_training_trials.jsonl](results/gb10_sm121_training_trials.jsonl), [CASE_STUDY.md](CASE_STUDY.md)):

| Arm | Warm `tok/s` Median (Range) | Mean Warm Step Median (Range) | Cold Warmup `0..9` Median (Derived Compile Ovh) | Steady `10..199` Median | 200-Step Elapsed Median (Range) | Peak VRAM | Val BPB Median |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`A`:** Compiled PyTorch | `172,696.83` (`172,674–173,263`) | `35.5746 ms` (`35.458–35.579`) | `22.7351 s` (`22.5339 s`) | `6.7596 s` | `29.4956 s` (`29.439–29.538`) | `991.04 MiB` | `1.656834` |
| **`B`:** Only K1 (`@compiler.disable`) | `170,511.52` (`168,988–171,449`) | `36.0312 ms` (`35.834–36.357`) | `12.1072 s` (`11.8952 s`) | `6.8462 s` | `19.0151 s` (`18.907–19.057`) | `1,061.04 MiB` | `1.656389` |
| **`C`:** Only K1 (`triton_op` + 4D strided) | **`178,221.97`** (`178,141–178,740`) | **`34.4710 ms`** (`34.371–34.487`) | `20.8583 s` (`20.6669 s`) | **`6.5500 s`** | `27.3894 s` (`27.248–27.556`) | `993.04 MiB` | `1.656623` |

- **Primary paired comparison (`C - A` across seeds `101, 102, 103`):**
  - **Warm steady throughput (`steps 10..199`):** **`+3.166%` median paired** (`[+3.161%, +3.199%]`; **`+5,476.49 tok/s`** median paired vs `+5,525.14 tok/s` difference of arm medians), cutting mean warm step time by **`-1.0923 ms/step`** median paired (`[-1.1036, -1.0872] ms`, `-3.070%`; `-1.1036 ms` difference of arm medians).
  - **200-step total elapsed (`cold_warmup + steady_wall`):** **`-2.0499 s` (`-2.05 s`) median paired** (`[-2.2476, -1.9816] s`, **`-6.963%`** median paired, `[-7.620%, -6.709%]`), vs `-2.1062 s` (`-2.11 s`) difference of arm medians. Roughly `90%` of this 200-step wall-time saving comes from shorter cold compilation (`-1.8435 s` median paired `cold_warmup_sec`, `-1.8327 s` median paired derived compile overhead) and `10%` from faster warm execution (`-0.2075 s` over 190 steps).
  - **Memory & endpoint validation:** `+2.00 MiB` (`+0.202%`) peak VRAM; paired validation differences are `[-0.000438, +0.000548, -0.001042]` nats (`[-0.000211, +0.000264, -0.000501]` BPB).
- **Joint integration revision (`C - B`):** Together, replacing `@torch.compiler.disable` with `triton_op` and removing 4D `.contiguous()` copies improves warm throughput by **`+4.522%` median paired** (`-1.5602 ms/step`) and saves **`-68.00 MiB` (`-6.409%`)** peak VRAM, whereas under empty cold caches `B`'s per-layer graph breaks compile `8.7605 s` faster (`C - B` 200-step elapsed `+8.4828 s` median paired; linear extrapolation beyond the measured 200 steps puts cold-start break-even near `~5,615` warm steps).

### 2. Current Five-Shape Forward + Backward Microbenchmarks ([results/gb10_sm121_5shapes.json](results/gb10_sm121_5shapes.json))

Measured on `gb10_rope_qknorm` under `torch.compile(fullgraph=True)` (kept separate from historical archived `autograd.Function` timings documented in [CASE_STUDY.md §5.2](CASE_STUDY.md#52-historical-archived-five-shape-timings-prior-autogradfunction-hot-l2-queued-only)):

| Shape `(B, T, Hq, Hkv, D)` | `32 MiB` L2-Flushed Eager `p50` | `32 MiB` L2-Flushed `compile` `p50` | `32 MiB` L2-Flushed K1 `p50` (vs `compile`) | Hot-Queued `compile -> K1` `p50` (vs `compile`) |
| :--- | ---: | ---: | ---: | ---: |
| `(4, 1024, 8, 8, 64)` | `2.4205 ms` | `0.9761 ms` | **`0.7246 ms` (`1.35x`)** | `0.7889 -> 0.1661 ms` (`4.75x`) |
| `(2, 2048, 16, 2, 128)` | `2.3611 ms` | `1.1175 ms` | **`0.6758 ms` (`1.65x`)** | `0.9281 -> 0.9201 ms` (`1.01x` tie) |
| `(2, 2048, 32, 8, 128)` | `5.1670 ms` | `2.0578 ms` | **`1.4197 ms` (`1.45x`)** | `1.7082 -> 1.0887 ms` (`1.57x`) |
| `(1, 4096, 32, 4, 128)` | `4.7981 ms` | `1.8632 ms` | **`1.2385 ms` (`1.50x`)** | `1.4958 -> 1.3269 ms` (`1.13x`) |
| `(1, 2048, 32, 16, 256)` | `6.3347 ms` | `2.4045 ms` | **`1.4861 ms` (`1.62x`)** | `2.0271 -> 1.2306 ms` (`1.65x`) |

## Provenance, Attribution & License

First-party Triton and PyTorch operator implementation released under the [MIT License](LICENSE) (developed with AI coding-agent assistance under human specification and hardware verification). Runtime dependencies are PyTorch (BSD-3-Clause) and Triton (MIT). Mathematical formulations follow RMSNorm (Zhang & Sennrich, 2019), RoFormer rotary embeddings (Su et al., 2021), and QK-Norm attention stabilization (Henry et al., 2020; Dehghani et al., 2023).
