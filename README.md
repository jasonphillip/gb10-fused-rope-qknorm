# Faster Transformer training on DGX Spark with a fused Triton kernel

Our first fused QK normalization and RoPE kernel ran fast in isolation but slowed sustained training. After we changed how PyTorch compiled the operation and removed unnecessary tensor copies, a 22.55M-parameter Transformer processed **3.17% more tokens per second** than the standard `torch.compile` baseline on one DGX Spark. That was the median paired gain across three seeds.

- **Full benchmark report:** [CASE_STUDY.md](CASE_STUDY.md)
- **Sanitized nine-trial log:** [results/gb10_sm121_training_trials.jsonl](results/gb10_sm121_training_trials.jsonl)
- **Audit and rebuild the training tables on any CPU** (`Python >= 3.10` standard library only; no GPU or PyTorch install required):
  ```bash
  python3 benchmarks/verify_case_study_table.py
  ```

## Key Findings & What Changed

- **What failed in the old integration (`B`):** Wrapping our custom `torch.autograd.Function` in `@torch.compiler.disable` caused **five graph breaks** per step across the 6-layer model, and calling `.contiguous()` on packed-QKV views and transposed attention gradients launched **30 `direct_copy_kernel_cuda` copy kernels per measured step** (`12` in forward, `18` in backward) while adding `+70.00 MiB` peak VRAM. In sustained post-warmup training (`steps 10..199`), it ran **1.27% slower** than standard compiled PyTorch (`-1.265%` median paired).
- **What changed in the revised integration (`C`):** Registering the forward and wave-aligned persistent-CTA backward kernels via traceable `torch.library.triton_op` + `torch.library.wrap_triton` and reading 4D `(stride_b, stride_t, stride_h)` views directly (`stride(-1) == 1`) removed **all five graph breaks (`0` breaks) and all 30 copy launches (`0` copies)** ([gb10_rope_qknorm/kernel.py](gb10_rope_qknorm/kernel.py)).
- **Sustained throughput (`steps 10..199`):** The revised integration (`C`) achieved a **+3.17% median paired gain** (`+3.166%`, range `+3.161%` to `+3.199%`, `+5,476.49 tok/s`, `-1.0923 ms/step`) **against standard compiled PyTorch (`A`)**, and a **+4.52% median paired gain** (`+4.522%`, range `+4.253%` to `+5.417%`, `+7,710.45 tok/s`, `-1.5602 ms/step`, `-68.00 MiB` peak VRAM) **over the old integration (`B`)**.
- **Cold-start 200-step elapsed time (`steps 0..199`, fresh empty compiler caches per trial):** The revised run (`C`) took **2.05 seconds less** than standard compiled PyTorch (`A`), a **6.96% median paired reduction** (`-2.0499 s`, range `-2.2476` to `-1.9816 s`; `-6.963%`, range `-7.620%` to `-6.709%`). Most of that saving occurred during the first ten steps (`-1.8435 s` median paired in `steps 0..9` from shorter whole-graph compilation, plus `-0.2075 s` across the `190` warm steps). **The old integration (`B`) finished the short 200-step cold runs fastest overall** (`19.0151 s` median vs `27.3894 s` for `C` and `29.4956 s` for `A`) because breaking all six identical layers at the same line let TorchDynamo compile smaller deduplicated per-layer subgraphs (`12.11 s` median 10-step cold warmup; `11.90 s` estimated compilation overhead).
- **Scope limits:** Endpoint validation loss at step `200` matched across all configurations (`C - A` paired differences: `-0.000211, +0.000264, -0.000501` bits per UTF-8 byte). We do **not** infer time to reach a target quality or larger-model performance from this 200-step `22.55M`-parameter experiment.

---

## Nine-Trial Training Summary on NVIDIA DGX Spark (`GB10`, `sm_121`)

6-layer causal Transformer (`22,551,808` parameters, `d_model=512, n_heads=8, head_dim=64, d_ff=1536, vocab_size=2048, seq_len=512, batch_size=12`, BF16 compute + FP32 master weights, `FlexAttention`, compiled Muon NS-5 + fused AdamW) trained for `200` updates (`10` warmup + `190` steady = `1,228,800` tokens) in a `3x3` Latin square across seeds `101, 102, 103` with fresh subprocesses and empty Triton/Inductor caches per trial ([CASE_STUDY.md §2](CASE_STUDY.md#2-controlled-9-trial-training-results-a-b-c)):

| Configuration | Warm `tok/s` Median (Range) | Mean Warm Step Median (Range) | Cold Warmup `0..9` Median (Derived Compile Ovh) | Steady `10..199` Median | 200-Step Elapsed Median (Range) | Peak VRAM | Val BPB Median |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`A`:** Standard `torch.compile` PyTorch | `172,696.83` (`172,674–173,263`) | `35.5746 ms` (`35.458–35.579`) | `22.7351 s` (`22.5339 s`) | `6.7596 s` | `29.4956 s` (`29.439–29.538`) | `991.04 MiB` | `1.656834` |
| **`B`:** Old fused integration (`@compiler.disable` + copies) | `170,511.52` (`168,988–171,449`) | `36.0312 ms` (`35.834–36.357`) | `12.1072 s` (`11.8952 s`) | `6.8462 s` | `19.0151 s` (`18.907–19.057`) | `1,061.04 MiB` | `1.656389` |
| **`C`:** Revised fused integration (`triton_op` + 4D strided) | **`178,221.97`** (`178,141–178,740`) | **`34.4710 ms`** (`34.371–34.487`) | `20.8583 s` (`20.6669 s`) | **`6.5500 s`** | `27.3894 s` (`27.248–27.556`) | `993.04 MiB` | `1.656623` |

> **Paired vs marginal note:** Across seeds `101, 102, 103`, the `C - A` paired 200-step savings are `[-2.0499, -2.2476, -1.9816] s` (**median paired saving `-2.0499 s` / `2.05 s`**, `-6.963%`), whereas subtracting `A`’s marginal median (`29.4956 s`, seed `102`) from `C`’s marginal median (`27.3894 s`, seed `101`) yields `-2.1062 s` (`2.11 s`). Full per-seed paired tables are in [CASE_STUDY.md §2.3](CASE_STUDY.md#23-paired-across-seed-changes-vs-difference-of-marginal-arm-medians).

---

## Current Five-Shape Operator Microbenchmarks ([results/gb10_sm121_5shapes.json](results/gb10_sm121_5shapes.json))

Forward + backward timings of `gb10_rope_qknorm.fused_rope_qknorm` under `torch.compile(fullgraph=True)` on GB10 (`sm_121`, BF16), kept separate from historical archived `autograd.Function` timings documented in [CASE_STUDY.md §5.2](CASE_STUDY.md#52-historical-archived-five-shape-timings-prior-autogradfunction-hot-l2-queued-only):

| Shape `(B, T, Hq, Hkv, D)` | `32 MiB` L2-Flushed Eager `p50` | `32 MiB` L2-Flushed `compile` `p50` | `32 MiB` L2-Flushed Fused `p50` (vs `compile`) | Hot-Queued `compile -> Fused` `p50` (vs `compile`) |
| :--- | ---: | ---: | ---: | ---: |
| `(4, 1024, 8, 8, 64)` | `2.4205 ms` | `0.9761 ms` | **`0.7246 ms` (`1.35x`)** | `0.7889 -> 0.1661 ms` (`4.75x`) |
| `(2, 2048, 16, 2, 128)` | `2.3611 ms` | `1.1175 ms` | **`0.6758 ms` (`1.65x`)** | `0.9281 -> 0.9201 ms` (`1.01x` tie) |
| `(2, 2048, 32, 8, 128)` | `5.1670 ms` | `2.0578 ms` | **`1.4197 ms` (`1.45x`)** | `1.7082 -> 1.0887 ms` (`1.57x`) |
| `(1, 4096, 32, 4, 128)` | `4.7981 ms` | `1.8632 ms` | **`1.2385 ms` (`1.50x`)** | `1.4958 -> 1.3269 ms` (`1.13x`) |
| `(1, 2048, 32, 16, 256)` | `6.3347 ms` | `2.4045 ms` | **`1.4861 ms` (`1.62x`)** | `2.0271 -> 1.2306 ms` (`1.65x`) |

---

## What You Can Run & Scope Boundaries

### 1. CPU Audit & Unit Tests (No GPU Required)

```bash
# Rebuild and validate all nine trial records, timing identities, and paired deltas (Python >= 3.10 stdlib only)
python3 benchmarks/verify_case_study_table.py

# Run CPU unit tests (8 tests collected: 5 run on CPU, 3 CUDA tests skipped cleanly)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python3 -m unittest discover -s tests -v

# Run the minimal synthetic GQA attention block example on CPU (FP32 eager fallback)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python3 examples/minimal_attention_block.py
```

*(Note: GitHub Actions runs only the standard-library `verify_case_study_table.py` audit on CPU — it is not GPU CI.)*

### 2. GPU Operator Tests & Five-Shape Microbenchmark (CUDA + Triton Required)

```bash
# Run full unit test suite including CUDA triton_op + D=96 fallback + torch.compile(fullgraph=True) tests (8 tests, 0 skips on CUDA)
PYTHONPATH=. python3 -m unittest discover -s tests -v

# Run the minimal synthetic GQA attention block compiled with torch.compile(fullgraph=True) on CUDA
PYTHONPATH=. python3 examples/minimal_attention_block.py

# Run the 5-shape Fwd+Bwd operator microbenchmark ONLY (hot-queued and 32 MiB L2-flushed)
PYTHONPATH=. python3 benchmarks/reproduce_benchmark.py --suite shapes
```

### 3. Training Reproduction Boundary vs Synthetic Companion Fixture

- **Exact nine-trial training experiment:** The nine records in [results/gb10_sm121_training_trials.jsonl](results/gb10_sm121_training_trials.jsonl) came from an external private training caller (`BenchmarkCausalLM` with `FlexAttention`, compiled Muon Newton-Schulz-5, and fused AdamW), a private subprocess harness, and a local pre-tokenized BPE-2048 permissive-Python dataset. Those private materials are not distributed here; readers can audit all nine trial rows and paired calculations via `python3 benchmarks/verify_case_study_table.py`.
- **Separate synthetic training fixture (`--suite train`):**
  ```bash
  PYTHONPATH=. python3 benchmarks/reproduce_benchmark.py --suite train --reps 3 --steps 200
  ```
  `--suite train` runs a self-contained **synthetic random-token 2-arm (`A` vs `C`) substitute fixture** (`F.scaled_dot_product_attention` + single fused `AdamW`, without Arm `B` or a validation corpus) to exercise the operator inside a compiled training loop. It is not an exact reproduction of the nine-trial case study.

---

## Dependencies, Supported Inputs & `D=96` Fallback Limitations

### Dependencies ([pyproject.toml](pyproject.toml))

- **9-row table validator ([benchmarks/verify_case_study_table.py](benchmarks/verify_case_study_table.py)):** Python `>= 3.10` standard library only.
- **Package import, CPU fallback & CPU unit tests:** Python `>= 3.10`, `torch >= 2.6` (BSD-3-Clause); optional `pytest >= 7.0` (MIT) or stdlib `unittest`.
- **Fused CUDA kernel & `torch.compile(fullgraph=True)`:** CUDA GPU, `torch >= 2.6` (`torch.library.triton_op` + `wrap_triton`), `triton >= 3.2` (MIT). NVIDIA GB10 (`sm_121`) requires an `sm_121`-capable CUDA + Triton build (measured stack: PyTorch `2.15.0a0+875d815502.nv26.10`, CUDA `13.4`, Triton `3.8.0`).

### Supported Inputs & Fallback Precision Rule

| Parameter | Fused CUDA Triton Kernel (`is_triton_k1_supported == True`) | Fallback / Error Behavior |
| :--- | :--- | :--- |
| `q`, `k` | 4D `[B, T, Hq, D]` and `[B, T, Hkv, D]` on same CUDA device & dtype (`Hq != Hkv` allowed) | Rank/shape/device/dtype mismatch always raises `ValueError` |
| Head dim `D` | `D in {16, 32, 64, 128, 256, 512}` (`D // 2 in {8, 16, 32, 64, 128, 256}`) | Any odd `D` or `D <= 0` raises `ValueError`; unsupported positive even `D` (e.g. `D=96`, which remains a fallback case) uses `eager_rope_qknorm` when `allow_fallback=True` or raises `RuntimeError` when `allow_fallback=False` |
| Head tile | `next_pow2(max(Hq, Hkv)) * (D // 2) <= 16384` | Falls back (`allow_fallback=True`) or raises `RuntimeError` (`allow_fallback=False`) |
| `dtype` | `torch.bfloat16`, `torch.float16`, `torch.float32` (for `q, k, wq, wk, cos, sin`) | Other floating dtypes fall back (`allow_fallback=True`) or raise `RuntimeError` |
| `wq`, `wk`, `cos`, `sin` | `wq, wk` 1D `[D]`; `cos, sin` 2D `[>=T, D // 2]` floating-point | Wrong shape/dtype raises `ValueError` |
| Precision & `D=96` fallback | **Fused CUDA kernel:** single-rounding FP32-register precision (`<= 0.01` BF16 fwd, `<= 0.015` `dx`, `<= 0.01` scaled `dw` on tested distributions) | **Fallback (`D=96`, verified on NVIDIA GB10 `sm_121`, PyTorch `2.15.0a0+875d815502.nv26.10`, CUDA `13.4`, Triton `3.8.0`):** Eager BF16 fallback matches unfused PyTorch (`0.0` diff across `yq, yk, dq, dk, dwq, dwk`; `~0.019–0.021` fwd and `0.046` scaled `dw` vs FP64 due to 4-step BF16 rounding). Under `torch.compile(fullgraph=True)`, Inductor captures the fallback with `0` graph breaks and fuses it in FP32 (`0.00781` fwd, `0.00781` `dx`, `0.00379` scaled `dw` vs FP32). Pass `allow_fallback=False` to require the custom Triton kernel. |

## Provenance, Attribution & License

First-party Triton and PyTorch operator implementation released under the [MIT License](LICENSE) (developed with AI coding-agent assistance under human specification and hardware verification). Runtime dependencies are PyTorch (BSD-3-Clause) and Triton (MIT). Mathematical formulations follow RMSNorm (Zhang & Sennrich, 2019), RoFormer rotary embeddings (Su et al., 2021), and QK-Norm attention stabilization (Henry et al., 2020; Dehghani et al., 2023).
