# DGX Spark (`GB10`, `sm_121`) Training Case Study: Compiler-Traceable Fused QK-RMSNorm + RoPE

This report documents the controlled training experiment, compiler trace analysis, numerical validation, and five-shape operator microbenchmarks for `gb10_rope_qknorm.fused_rope_qknorm` on one NVIDIA DGX Spark (`GB10`, `sm_121`). All training summary tables in Section 2 rebuild directly on any CPU from the nine sanitized trial records ([results/gb10_sm121_training_trials.jsonl](results/gb10_sm121_training_trials.jsonl)) via [benchmarks/verify_case_study_table.py](benchmarks/verify_case_study_table.py).

---

## 1. Experimental Setup & What Actually Ran

### 1.1 Hardware, Software & Dependencies

- **Measured hardware:** Single NVIDIA DGX Spark (`GB10`, `sm_121`, 48 SMs, 24 MiB unified L2 cache, unified LPDDR5X memory).
- **Measured container stack:** PyTorch `2.15.0a0+875d815502.nv26.10`, CUDA `13.4`, Triton `3.8.0`.
- **Package dependency matrix ([pyproject.toml](pyproject.toml)):**
  - **9-row case-study table verification ([benchmarks/verify_case_study_table.py](benchmarks/verify_case_study_table.py)):** Python `>= 3.10` standard library only.
  - **Package import, CPU fallback & CPU tests:** Python `>= 3.10`, `torch >= 2.6` (BSD-3-Clause); optional `pytest >= 7.0` (MIT) or stdlib `unittest`.
  - **Fused CUDA kernel & `torch.compile(fullgraph=True)`:** CUDA GPU, `torch >= 2.6` (for `torch.library.triton_op` and `torch.library.wrap_triton`), and `triton >= 3.2` (MIT; `sm_121` requires a Blackwell/GB10-capable CUDA + Triton build such as CUDA `13.4` + Triton `3.8.0`).

### 1.2 Shared Training Workload & Single-Switch Configurations (`A`, `B`, `C`)

Earlier exploratory runs had swapped four custom kernels together (either in eager mode without `torch.compile` or wrapped together under `@torch.compiler.disable`), preventing isolation of the fused query/key RMSNorm + rotary position embedding (RoPE) kernel. Because custom operators interact inside compiled FX graphs, we do not allocate those earlier multi-kernel numbers to individual operations.

Instead, we added a single three-mode QK-RMSNorm + RoPE switch to the 6-layer `BenchmarkCausalLM` training caller while holding every other layer, tensor layout, compiler setting, and optimizer identical across three configurations *(note: in the raw JSONL schema, the field `k1_mode` and `arm` identifiers `B_k1_original_disable` / `C_k1_verified_triton_op` retain the benchmark harness's `k1` label for this QK-RMSNorm + RoPE operation)*:

- **Shared invariants across all nine trials:**
  - **Model:** 6-layer causal Transformer (`22,551,808` parameters, `d_model=512`, `n_heads=8` multi-head attention with `Hq=Hkv=8`, `head_dim=64`, `d_ff=1536`, `vocab_size=2048`, `seq_len=512`), `BF16` forward/backward compute with `FP32` master parameters, packed `w_qkv` (`512 -> 1536`) and `w_gate_up` (`512 -> 3072`) projections, `torch.nn.functional.rms_norm` block norms, `FlexAttention` causal block mask, standard PyTorch SwiGLU, and standard PyTorch cross-entropy.
  - **Compiler & optimizers:** `torch.compile(base_model, mode="default")`, `MuonOptimizer` backed by `torch.compile(muon_newton_schulz5, mode="default")` (`lr=0.01`, `momentum=0.95`) on 2D transformer block matrices, and `torch.optim.AdamW(..., lr=2.5e-3, betas=(0.9, 0.95), weight_decay=0.01, fused=True)` on embeddings, RMSNorm weights, and LM head, with identical cosine learning-rate decay over `200` steps.
  - **Data & validation:** `4,096` non-overlapping `513`-token training windows (`2,097,152` tokens) of BPE-2048 tokenized permissive Python source across 20 repositories, staged in CPU RAM and copied each step through a pinned `[12, 513]` host buffer (`batch_size=12`, `seq_len=512`, `6,144` target tokens/step, `1,228,800` total tokens over `200` steps). Held-out validation evaluated `256` non-overlapping `513`-token windows (`131,072` target tokens = `393,465` UTF-8 bytes across 3 disjoint repositories) in `@torch.no_grad()` after training completed.
  - **Schedule & isolation:** `3x3` Latin-square execution order across three seeds (`Rep 1 / seed 101: A -> B -> C`; `Rep 2 / seed 102: B -> C -> A`; `Rep 3 / seed 103: C -> A -> B`). Each of the nine trials ran in a fresh Python subprocess with newly created, verified-empty `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` (`TORCHINDUCTOR_FX_GRAPH_CACHE=1`), resetting RNG seeds and CUDA peak-memory counters before model initialization.

- **Single-operation differences across configurations:**
  - **Arm `A` (Standard compiled PyTorch, `A_compiled_pytorch`, `k1_mode="baseline"`):** Unfused PyTorch `F.rms_norm` on `q` and `k` followed by NeoX half-split RoPE tensor slicing, multiplication, and `torch.cat`, compiled within the whole-model `torch.compile` graph.
  - **Arm `B` (Old fused integration, `B_k1_original_disable`, `k1_mode="original", allow_fallback=False`):** The prior custom integration wrapping `_TritonRopeQKNormFn(torch.autograd.Function)` in `@torch.compiler.disable` and calling `.contiguous()` on 4D `q, k` views in forward and transposed `dyq, dyk` cotangents in backward before launching 3D-flattened forward and persistent-CTA backward Triton kernels.
  - **Arm `C` (Revised fused integration, `C_k1_verified_triton_op`, `k1_mode="verified", allow_fallback=False`):** A joint two-part integration revision ([gb10_rope_qknorm/kernel.py](gb10_rope_qknorm/kernel.py)):
    1. Replaced `@torch.compiler.disable` + `autograd.Function` with traceable `@torch.library.triton_op` + `torch.library.wrap_triton` + `register_autograd` (`gb10_rope_qknorm::fwd` and `gb10_rope_qknorm::bwd`), and
    2. Generalized the forward and persistent-CTA backward Triton kernels to index arbitrary 4D `(stride_b, stride_t, stride_h)` views directly whenever `stride(-1) == 1`, removing `.contiguous()` copies on packed `w_qkv.split` outputs and transposed attention gradients.
    Because these two changes were implemented and measured together without an intermediate single-change arm, all timed `C vs B` differences measure their **combined effect**.

### 1.3 Timing Boundaries, Warmup & Startup Accounting

Each worker subprocess recorded CUDA-synchronized `time.perf_counter()` boundaries with diagnostic profiling completely disabled:

1. **`setup_before_step0_sec`** (`~0.149–0.155 s`): Model allocation, deterministic weight initialization, RoPE cache creation, lazy `torch.compile(...)` wrapping, and optimizer construction prior to step `0` (dataset loading and pinned buffer allocation happen before this timer).
2. **`cold_warmup_sec`** (steps `0..9`, `10` updates = `61,440` tokens): Raw CUDA-synchronized elapsed time for the first 10 steps. Every step includes CPU minibatch index selection into pinned memory, async H2D copy, `.contiguous()` input/target slicing, LR schedule update, `zero_grad`, forward, loss, backward, `muon_opt.step()`, `adam_opt.step()`, and `torch.cuda.synchronize()`. Lazy compilation occurs during **step `0` and step `1`**:
   - In `A`, `step 0` takes `14.82–14.89 s` and `step 1` takes `7.56–7.65 s` (compiling the gradient-populated step-1 frame); steps `2..9` are already warm (`~0.285 s` total across 8 steps).
   - In `C`, `step 0` takes `13.68–13.82 s` and `step 1` takes `6.75–6.91 s`; steps `2..9` take `~0.275 s`.
   - In `B`, `step 0` takes `11.77–11.88 s` and `step 1` takes `41.4–42.6 ms`; steps `2..9` take `~0.288 s`.
3. **`steady_wall_sec`** (steps `10..199`, `190` updates = `1,167,360` tokens): CUDA-synchronized steady window after resetting peak-memory counters at step `10`. `warm_tokens_per_sec = 1,167,360 / steady_wall_sec`.
4. **`total_200step_elapsed_sec`**: `cold_warmup_sec + steady_wall_sec` (all `200` updates = `1,228,800` tokens).
5. **`full_trial_incl_setup_sec`**: `setup_before_step0_sec + total_200step_elapsed_sec`.
6. **`startup_compile_overhead_sec`** *(derived accounting estimate)*: `setup_before_step0_sec + cold_warmup_sec - 10 * (steady_wall_sec / 190)`, estimating one-time setup and compilation time above 10 steady-rate steps. Both raw `cold_warmup_sec` and derived `startup_compile_overhead_sec` are reported below.
7. **`eval_wall_sec`** (`0.321–0.553 s`): Post-training `@torch.no_grad()` validation pass on the uncompiled `base_model` over all `256` held-out windows (`batch_size=8`), excluded from training timers. `val_bpb = (val_nll_nats / ln(2)) * (131,072 / 393,465)`.

---

## 2. Controlled 9-Trial Training Results (`A`, `B`, `C`)

### 2.1 All Nine Trial Records ([results/gb10_sm121_training_trials.jsonl](results/gb10_sm121_training_trials.jsonl))

| Rep / Seed (Order) | Arm | Slot | Warm `tok/s` | Mean Warm Step (`p50`) | Cold Warmup `0..9` (Derived Compile Ovh) | Steady `10..199` | 200-Step Elapsed | Full Trial (Incl. Setup) | Peak VRAM | Val NLL (nats) | Val BPB |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Rep 1 / `101`** (`A -> B -> C`) | `A` (`baseline`) | `0` | `173,263.27` | `35.4582 ms` (`35.4548`) | `22.7018 s` (`22.4996 s`) | `6.7375 s` | `29.4393 s` | `29.5917 s` | `991.04 MiB` | `3.447471` | `1.656834` |
| | `B` (`original`) | `1` | `171,448.80` | `35.8343 ms` (`35.7748`) | `12.0978 s` (`11.8885 s`) | `6.8088 s` | `18.9066 s` | `19.0557 s` | `1,061.04 MiB` | `3.446206` | `1.656226` |
| | `C` (`verified`) | `2` | `178,739.76` | `34.3710 ms` (`34.3364`) | `20.8583 s` (`20.6669 s`) | `6.5311 s` | `27.3894 s` | `27.5417 s` | `993.04 MiB` | `3.447033` | `1.656623` |
| **Rep 2 / `102`** (`B -> C -> A`) | `A` (`baseline`) | `2` | `172,674.24` | `35.5791 ms` (`35.5166`) | `22.7351 s` (`22.5339 s`) | `6.7605 s` | `29.4956 s` | `29.6502 s` | `991.04 MiB` | `3.448501` | `1.657329` |
| | `B` (`original`) | `0` | `168,987.57` | `36.3568 ms` (`36.3568`) | `12.1072 s` (`11.8952 s`) | `6.9080 s` | `19.0151 s` | `19.1668 s` | `1,061.04 MiB` | `3.450398` | `1.658241` |
| | `C` (`verified`) | `1` | `178,141.47` | `34.4868 ms` (`34.5534`) | `20.6950 s` (`20.5039 s`) | `6.5530 s` | `27.2480 s` | `27.4017 s` | `993.04 MiB` | `3.449049` | `1.657593` |
| **Rep 3 / `103`** (`C -> A -> B`) | `A` (`baseline`) | `1` | `172,696.83` | `35.5746 ms` (`35.5515`) | `22.7781 s` (`22.5753 s`) | `6.7596 s` | `29.5376 s` | `29.6906 s` | `991.04 MiB` | `3.447082` | `1.656647` |
| | `B` (`original`) | `2` | `170,511.52` | `36.0312 ms` (`36.1179`) | `12.2109 s` (`12.0026 s`) | `6.8462 s` | `19.0571 s` | `19.2092 s` | `1,061.04 MiB` | `3.446546` | `1.656389` |
| | `C` (`verified`) | `0` | `178,221.97` | `34.4710 ms` (`34.4996`) | `21.0059 s` (`20.8121 s`) | `6.5500 s` | `27.5560 s` | `27.7069 s` | `993.04 MiB` | `3.446040` | `1.656146` |

### 2.2 Per-Arm Marginal Medians & Ranges (`Seeds 101–103`)

| Configuration | Warm `tok/s` Median (Range) | Mean Warm Step Median (Range) | Cold Warmup `0..9` Median (Range) | Derived Compile Ovh Median (Range) | Steady `10..199` Median (Range) | 200-Step Elapsed Median (Range) | Peak VRAM | Val BPB Median (Range) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`A`:** Standard compiled PyTorch | `172,696.83` (`172,674.24–173,263.27`) | `35.5746 ms` (`35.4582–35.5791`) | `22.7351 s` (`22.7018–22.7781`) | `22.5339 s` (`22.4996–22.5753`) | `6.7596 s` (`6.7375–6.7605`) | `29.4956 s` (`29.4393–29.5376`) | `991.04 MiB` | `1.656834` (`1.656647–1.657329`) |
| **`B`:** Old fused integration (`@compiler.disable` + copies) | `170,511.52` (`168,987.57–171,448.80`) | `36.0312 ms` (`35.8343–36.3568`) | `12.1072 s` (`12.0978–12.2109`) | `11.8952 s` (`11.8885–12.0026`) | `6.8462 s` (`6.8088–6.9080`) | `19.0151 s` (`18.9066–19.0571`) | `1,061.04 MiB` | `1.656389` (`1.656226–1.658241`) |
| **`C`:** Revised fused integration (`triton_op` + 4D strided) | **`178,221.97`** (`178,141.47–178,739.76`) | **`34.4710 ms`** (`34.3710–34.4868`) | `20.8583 s` (`20.6950–21.0059`) | `20.6669 s` (`20.5039–20.8121`) | **`6.5500 s`** (`6.5311–6.5530`) | `27.3894 s` (`27.2480–27.5560`) | `993.04 MiB` | `1.656623` (`1.656146–1.657593`) |

### 2.3 Paired Across-Seed Changes vs Difference of Marginal Arm Medians

Because each seed pairs identical initial weights, minibatch token sequences, and Latin-square rotation slots across configurations, **paired per-seed differences** (`X_s - Y_s` for `s in {101, 102, 103}`) are the primary estimator. Note that the **median paired difference** (`median_s(X_s - Y_s)`) differs slightly from the **difference of marginal arm medians** (`median_s(X_s) - median_s(Y_s)`) whenever two arms attain their marginal medians on different seeds (for example, on `200`-step elapsed time, `C`’s marginal median `27.3894 s` occurs on seed `101` while `A`’s marginal median `29.4956 s` occurs on seed `102`, making the difference of marginal medians `-2.1062 s` / `-2.11 s`, whereas the actual paired savings `[-2.0499, -2.2476, -1.9816] s` have a **median paired saving of `-2.0499 s` / `-2.05 s`**). Both quantities are reported consistently below:

| Contrast | Metric | Paired Per-Seed (`101, 102, 103`) | Median Paired Δ (Min to Max) | Diff of Arm Medians | Median Paired Δ% (Min to Max) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **`C - A` (Primary: Revised vs Compiled PyTorch)** | Warm `tok/s` | `+5476.49, +5467.23, +5525.14` | **`+5,476.49 tok/s`** (`+5,467.23` to `+5,525.14`) | `+5,525.14 tok/s` | **`+3.166%`** (`+3.161%` to `+3.199%`) |
| | Mean warm step | `-1.0872, -1.0923, -1.1036` | **`-1.0923 ms`** (`-1.1036` to `-1.0872`) | `-1.1036 ms` | **`-3.070%`** (`-3.102%` to `-3.066%`) |
| | `p50` warm step | `-1.1184, -0.9632, -1.0519` | **`-1.0519 ms`** (`-1.1184` to `-0.9632`) | `-1.0170 ms` | **`-2.959%`** (`-3.154%` to `-2.712%`) |
| | Cold warmup (`steps 0..9`) | `-1.8435, -2.0401, -1.7722` | **`-1.8435 s`** (`-2.0401` to `-1.7722`) | `-1.8768 s` | **`-8.120%`** (`-8.973%` to `-7.780%`) |
| | Derived compile overhead | `-1.8327, -2.0300, -1.7632` | **`-1.8327 s`** (`-2.0300` to `-1.7632`) | `-1.8670 s` | **`-8.146%`** (`-9.009%` to `-7.810%`) |
| | Steady wall (`steps 10..199`) | `-0.2064, -0.2075, -0.2096` | **`-0.2075 s`** (`-0.2096` to `-0.2064`) | `-0.2096 s` | **`-3.069%`** (`-3.101%` to `-3.063%`) |
| | 200-step total elapsed | `-2.0499, -2.2476, -1.9816` | **`-2.0499 s`** (`-2.2476` to `-1.9816`) | `-2.1062 s` | **`-6.963%`** (`-7.620%` to `-6.709%`) |
| | Full trial incl. setup | `-2.0500, -2.2485, -1.9837` | **`-2.0500 s`** (`-2.2485` to `-1.9837`) | `-2.1085 s` | **`-6.928%`** (`-7.583%` to `-6.681%`) |
| | Peak VRAM | `+2.00, +2.00, +2.00` | `+2.00 MiB` (`+2.00` to `+2.00`) | `+2.00 MiB` | `+0.202%` (`+0.202%` to `+0.202%`) |
| | Held-out Val NLL | `-0.000438, +0.000548, -0.001042` | `-0.000438 nats` (`-0.001042` to `+0.000548`) | `-0.000438 nats` | `-0.013%` (`-0.030%` to `+0.016%`) |
| | Held-out Val BPB | `-0.000211, +0.000264, -0.000501` | `-0.000211 BPB` (`-0.000501` to `+0.000264`) | `-0.000211 BPB` | `-0.013%` (`-0.030%` to `+0.016%`) |
| **`B - A` (Old Integration vs Compiled PyTorch)** | Warm `tok/s` | `-1814.47, -3686.67, -2185.31` | `-2,185.31 tok/s` (`-3,686.67` to `-1,814.47`) | `-2,185.31 tok/s` | `-1.265%` (`-2.135%` to `-1.047%`) |
| | Mean warm step | `+0.3761, +0.7777, +0.4566` | `+0.4566 ms` (`+0.3761` to `+0.7777`) | `+0.4566 ms` | `+1.284%` (`+1.061%` to `+2.186%`) |
| | Cold warmup (`steps 0..9`) | `-10.6040, -10.6279, -10.5672` | `-10.6040 s` (`-10.6279` to `-10.5672`) | `-10.6279 s` | `-46.710%` (`-46.747%` to `-46.392%`) |
| | Derived compile overhead | `-10.6111, -10.6387, -10.5727` | `-10.6111 s` (`-10.6387` to `-10.5727`) | `-10.6387 s` | `-47.161%` (`-47.212%` to `-46.833%`) |
| | Steady wall (`steps 10..199`) | `+0.0713, +0.1475, +0.0866` | `+0.0866 s` (`+0.0713` to `+0.1475`) | `+0.0866 s` | `+1.281%` (`+1.058%` to `+2.182%`) |
| | 200-step total elapsed | `-10.5327, -10.4805, -10.4805` | `-10.4805 s` (`-10.5327` to `-10.4805`) | `-10.4805 s` | `-35.532%` (`-35.778%` to `-35.482%`) |
| | Peak VRAM | `+70.00, +70.00, +70.00` | `+70.00 MiB` (`+70.00` to `+70.00`) | `+70.00 MiB` | `+7.063%` (`+7.063%` to `+7.063%`) |
| | Held-out Val NLL | `-0.001265, +0.001897, -0.000536` | `-0.000536 nats` (`-0.001265` to `+0.001897`) | `-0.000925 nats` | `-0.015%` (`-0.037%` to `+0.055%`) |
| | Held-out Val BPB | `-0.000608, +0.000912, -0.000258` | `-0.000258 BPB` (`-0.000608` to `+0.000912`) | `-0.000445 BPB` | `-0.016%` (`-0.037%` to `+0.055%`) |
| **`C - B` (Joint Revision: Revised vs Old)** | Warm `tok/s` | `+7290.96, +9153.90, +7710.45` | **`+7,710.45 tok/s`** (`+7,290.96` to `+9,153.90`) | `+7,710.45 tok/s` | **`+4.522%`** (`+4.253%` to `+5.417%`) |
| | Mean warm step | `-1.4633, -1.8700, -1.5602` | **`-1.5602 ms`** (`-1.8700` to `-1.4633`) | `-1.5602 ms` | **`-4.330%`** (`-5.144%` to `-4.083%`) |
| | Cold warmup (`steps 0..9`) | `+8.7605, +8.5878, +8.7950` | `+8.7605 s` (`+8.5878` to `+8.7950`) | `+8.7511 s` | `+72.026%` (`+70.931%` to `+72.414%`) |
| | Derived compile overhead | `+8.7784, +8.6087, +8.8095` | `+8.7784 s` (`+8.6087` to `+8.8095`) | `+8.7717 s` | `+73.397%` (`+72.371%` to `+73.839%`) |
| | Steady wall (`steps 10..199`) | `-0.2777, -0.3550, -0.2962` | **`-0.2962 s`** (`-0.3550` to `-0.2777`) | `-0.2962 s` | **`-4.327%`** (`-5.139%` to `-4.079%`) |
| | 200-step total elapsed | `+8.4828, +8.2329, +8.4989` | `+8.4828 s` (`+8.2329` to `+8.4989`) | `+8.3743 s` | `+44.597%` (`+43.297%` to `+44.867%`) |
| | Peak VRAM | `-68.00, -68.00, -68.00` | **`-68.00 MiB`** (`-68.00` to `-68.00`) | `-68.00 MiB` | **`-6.409%`** (`-6.409%` to `-6.409%`) |
| | Held-out Val NLL | `+0.000827, -0.001349, -0.000506` | `-0.000506 nats` (`-0.001349` to `+0.000827`) | `+0.000487 nats` | `-0.015%` (`-0.039%` to `+0.024%`) |
| | Held-out Val BPB | `+0.000397, -0.000648, -0.000243` | `-0.000243 BPB` (`-0.000648` to `+0.000397`) | `+0.000234 BPB` | `-0.015%` (`-0.039%` to `+0.024%`) |

### 2.4 Startup vs Steady-Execution Tradeoff & Scope Limits

1. **`C` vs `A` (Primary Baseline Comparison):**
   - `C` improves steady warm throughput on all three rotated repetitions (`+3.161%`, `+3.166%`, `+3.199%`; median paired `+5,476.49 tok/s`, `-1.0923 ms/step`) and reduces cold-cache `200`-step elapsed time by `-2.0499 s` median paired (`-6.963%`).
   - Decomposing each paired `200`-step saving (`total = cold_warmup + steady_wall`) shows most of the saving occurs during the first ten steps: on seed `101`, `-1.8435 s` (`90.0%`) comes from shorter cold warmup/compilation in `steps 0..9` and `-0.2064 s` (`10.0%`) comes from faster steady execution across the `190` warm steps (similarly `-2.0401 s` + `-0.2075 s = -2.2476 s` on seed `102`, and `-1.7722 s` + `-0.2096 s = -1.9818 s` on seed `103`).
2. **`C` vs `B` (Startup vs Steady Tradeoff Under Empty Compiler Caches):**
   - In warm steady execution, `B` (`@torch.compiler.disable` + `.contiguous()`) is `1.265%` slower than `A` (`+0.4566 ms/step`) and allocates `+70.00 MiB` extra peak VRAM, whereas `C`’s joint revision (`triton_op` + zero-copy 4D strides) is **`+4.522%` faster than `B`** (`-1.5602 ms/step` median paired) and reduces peak VRAM by **`-68.00 MiB`**.
   - Over the short `200`-step cold-start runs with fresh empty caches, **`B` finished fastest overall** (`19.0151 s` median; `-10.4805 s` median paired vs `A` and `-8.4828 s` median paired vs `C`). Breaking all six identical Transformer layers at the same line (`graph_count=6`, `graph_break_count=5`) allowed TorchDynamo to capture `390` calls across smaller deduplicated per-layer subgraphs (`841` Triton cache files, `12.1072 s` first 10 steps) instead of compiling `C`’s single whole-model graph (`887` captured calls, `985` Triton cache files, `20.8583 s` first 10 steps). Longer multi-thousand-step horizons and warm persistent-cache startups were not measured.
3. **No Time-to-Quality or Larger-Model Extrapolation:**
   - Final held-out validation differences at step `200` between `C` and `A` are `-0.000438`, `+0.000548`, and `-0.001042` nats (`-0.000211`, `+0.000264`, and `-0.000501` BPB), changing sign across seeds well inside the pre-registered `0.010` BPB equivalence band. Because validation was evaluated only at the fixed 200-step endpoint on a single `22.55M`-parameter MHA model, we do **not** infer time to reach a target quality or end-to-end training speedups for larger models.

---

## 3. Compiler Mechanics & Untimed Profiler Traces

### 3.1 Why `torch.library.triton_op` Is Traceable (Not Opaque)

In PyTorch `2.6+` (and the measured `2.15.0a0` build), PyTorch’s Triton integration guide distinguishes two `torch.library` operator wrappers:
- `torch.library.custom_op` treats an operator as **opaque**: `torch.compile` and `torch.export` never trace inside its Python body.
- `torch.library.triton_op` paired with `torch.library.wrap_triton` is **traceable (non-opaque)**: TorchDynamo, AOTAutograd, and TorchInductor trace *into* the Python implementation, capturing tensor allocations (`torch.empty`), functionalized Triton kernel nodes (`triton_kernel_wrapper_mutation` -> `triton_kernel_wrapper_functional`), and surrounding PyTorch tensor ops directly inside the compiled FX graph.

### 3.2 Untimed Trace Comparison (`A` vs `B` vs `C`)

Separate untimed 4-step diagnostic traces (`torch._dynamo.explain`, Dynamo frame counters, and step-3 `torch.profiler` CUDA kernel inventories) verified what executed in each configuration:

| Trace Metric (Untimed Diagnostic Run) | Arm `A` (Compiled PyTorch) | Arm `B` (Old Integration) | Arm `C` (Revised Integration) |
| :--- | ---: | ---: | ---: |
| `torch._dynamo.explain` `graph_count` | `1` | `6` | **`1`** |
| `torch._dynamo.explain` `graph_break_count` | `0` | `5` (`gb0098`) | **`0`** |
| `torch._dynamo.explain` FX `op_count` | `331` | `115` *(first subgraph)* | **`229`** |
| Captured Dynamo calls (`step 0 -> step 1 -> step 2`) | `727 -> 1139 -> 1139` | `390 -> 390 -> 390` | `601 -> 887 -> 887` |
| Compiled Dynamo frames (`step 0 -> step 1 -> step 2`) | `5 -> 6 -> 6` | `10 -> 11 -> 11` | `5 -> 6 -> 6` |
| Steady recompilations (`step 1 -> step 2`) | `0` | `0` | **`0`** |
| Triton / Inductor cache files written (timed trials) | `1,041` / `149` | `841` / `143` | `985` / `144` |
| Custom fused forward CUDA kernel launches / step | `0` *(Inductor fused kernel, `6` calls)* | `6` (`_fused_rope_qknorm_fwd_kernel`) | **`6`** (`_fused_rope_qknorm_fwd_strided_kernel`) |
| Custom fused backward CUDA kernel launches / step | `0` *(Inductor multi-kernel bwd)* | `6` (`_fused_rope_qknorm_bwd_persistent_kernel`) | **`6`** (`_fused_rope_qknorm_bwd_strided_kernel`) |
| `at::native::direct_copy_kernel_cuda` launches / step (`fwd` + `bwd`) | `0` (`0` + `0`) | `30` (`12` + `18`) | **`0` (`0` + `0`)** |

**Trace evidence vs causal attribution:**
- In `C`, Inductor’s backward kernel inventory contains `triton_red_fused_sum_18` (`12` calls) and `triton_per_fused__to_copy_sum_19` (`12` calls), which are Inductor-generated kernels for `dwq_part.sum(dim=0).to(wq.dtype)` and `dwk_part.sum(dim=0).to(wk.dtype)` *inside* `_rope_qknorm_bwd_op` — directly confirming that `torch.compile` traced into the `triton_op` Python body rather than treating it as opaque. Replacing 6 layers of decomposed ATen RMSNorm + RoPE subgraphs (`331` FX ops, `1,139` captured calls in `A`) with 6 `triton_op` invocations (`229` FX ops, `887` captured calls in `C`) also reduces cold compilation work (`-1.8327 s` median paired derived compile overhead vs `A`).
- In `B`, five `gb0098` graph breaks force layer-0 token embedding forward/backward (`vectorized_gather_kernel`, `compute_grad_weight`, `DeviceScanKernel`) and residual additions (`CUDAFunctor_add`) out of whole-graph fusion, while `.contiguous()` calls on non-contiguous `w_qkv.split` views (`stride=(1536*512, 1536, 64, 1)`) and transposed attention cotangents (`stride=(8*512*64, 64, 512*64, 1)`) launch **30 `direct_copy_kernel_cuda` kernels per step** (`12` in forward totaling `689–922 us` under profiler; `18` in backward totaling `849–1,058 us` under profiler).
- Single-step `torch.profiler` kernel durations are **profiler observations** subject to CUPTI instrumentation overhead and run-to-run jitter, not additive causal decompositions. The causal end-to-end latency and memory impacts of the joint revision (`C vs B` and `C vs A`) come strictly from the unprofiled nine-trial experiment in Section 2.

---

## 4. Numerical Correctness & Analysis of the `D=96` Fallback Result

### 4.1 Fused Triton Kernel Accuracy Against Independent FP64 -> FP32 Reference

Precision thresholds were fixed before evaluating the fused Triton kernel based on floating-point unit roundoff (`BF16` `1 ULP = 0.0078125` on `[1, 2)` and `0.015625` on `[2, 4)`):
- `BF16`: `fwd_atol = 0.01`, `dx_atol = 0.015`, `dw_scaled_rtol = 0.01` (`|dw - dw_ref| / max(1, |dw_ref|)`).
- `FP16`: `fwd_atol = 0.002`, `dx_atol = 0.003`, `dw_scaled_rtol = 0.002`.
- `FP32`: `fwd_atol = 1e-5`, `dx_atol = 2e-5`, `dw_scaled_rtol = 5e-5`.

Across nine CUDA test configurations covering MHA (`8/8`), asymmetric GQA (`16/2`, `32/8`, `32/4`, `32/16`, `12/3`, `12/4`), MQA (`16/1`), `D in {64, 128, 256}`, non-contiguous packed QKV views, transposed backward cotangents, and `torch.compile(fullgraph=True)`:
- **BF16 fused kernel:** `fwd_max_abs_err = 0.0078123–0.0078127` (`0.5` ULP), `dx_max_abs_err = 0.0078123–0.0078127`, `dw_scaled_err = 0.00350–0.00378`.
- **FP16 fused kernel:** `fwd = 0.000977`, `dx = 0.000977`, `dw_scaled = 0.000478`.
- **FP32 fused kernel:** `fwd = 5.0e-7`, `dx = 5.0e-7`, `dw_scaled = 4.5e-6`.
- **Negative controls:** Deliberately flipping RoPE rotation sign (`max_abs_err = 3.9604`) or swapping `cos` and `sin` (`max_abs_err = 5.5137`) fails loudly; malformed odd `D=63` raises `ValueError` even when `allow_fallback=True`.
- **15-step full-model parity (`seed 101`, `C` vs `A`):** Step-0 loss differed by `2.2e-5` nats, step-0 QK-norm weight gradients differed by `<= 2.0e-5`, minimum parameter-gradient cosine similarity was `0.999926`, minimum updated-weight cosine similarity after 15 updates was `0.999812`, and 15-step validation BPB differed by `0.000176`.

### 4.2 Why the `D=96` Fallback Reported `0.020615` Error (Exceeding `0.01`)

In the frozen correctness harness, an unsupported non-power-of-two head dimension `D=96` (`HALF_D=48`, outside `SUPPORTED_HALF_DS = (8, 16, 32, 64, 128, 256)`) was tested on `torch.randn((2, 32, 8, 96), dtype=torch.bfloat16)` and `torch.randn((2, 32, 2, 96), dtype=torch.bfloat16)`:
- With `allow_fallback=False`, `fused_rope_qknorm` raised `RuntimeError` as intended.
- With `allow_fallback=True`, `fused_rope_qknorm` delegated to unfused PyTorch `eager_rope_qknorm` and produced `max_abs_err = 0.020615` against the FP64 -> FP32 reference (`fp32_reference_rope_qknorm`), which the harness accepted under a separate `fb_err <= 2.5e-2` (`0.025`) assertion — exceeding the `0.01` threshold quoted for BF16 fused-kernel forward tests.

**Root cause verified from code and five-shape eager measurements ([tests/test_rope_qknorm.py](tests/test_rope_qknorm.py), [results/gb10_sm121_5shapes.json](results/gb10_sm121_5shapes.json)):**
1. **Single-rounding FP32 registers vs four-step unfused BF16 rounding:** The fused Triton kernel computes `q * rrms * w` and `u1 * cos - u2 * sin` entirely in FP32 registers and rounds to BF16 **once** on store (`<= 0.007813`, even on `D=96` `randn` tensors where single-rounding of the FP32 reference to BF16 is `0.007806 <= 0.01`). By contrast, `eager_rope_qknorm` executes unfused PyTorch ops in `q.dtype` (`BF16`):
   - `qn = F.rms_norm(q, (d,), wq.to(q.dtype), eps)` rounds the normalized intermediate tensor to BF16;
   - `q1 * c` and `q2 * s` perform two BF16 multiplications, each rounded to BF16;
   - `q1 * c - q2 * s` and `q2 * c + q1 * s` perform BF16 subtraction/addition, rounded to BF16.
   Across all five benchmark shapes in [results/gb10_sm121_5shapes.json](results/gb10_sm121_5shapes.json), unfused `eager_pytorch` exhibits this exact same `0.022588–0.023747` BF16 forward error (and `0.061377–0.337967` BF16 `dw` scaled error), whereas both `compiled_pytorch` (fused by Inductor in FP32) and `fused_k1_compiled` achieve `0.007812–0.007813` forward error and `0.003635–0.003875` `dw` error.
2. **Narrowed accuracy claim (no threshold relaxation; `D=96` remains a fallback case):** We keep the `0.01` BF16 forward tolerance unchanged:
   - **Fused custom Triton kernel (`is_triton_k1_supported(...) == True`, enforced via `allow_fallback=False`):** Guarantees single-rounding FP32-register precision (`<= 0.01` BF16 forward, `<= 0.015` `dx`, `<= 0.01` scaled `dw` on tested bounded distributions) for `CUDA`, `HAS_TRITON_OP`, `dtype in {bfloat16, float16, float32}`, `D in {16, 32, 64, 128, 256, 512}`, and `next_pow2(max(Hq, Hkv)) * (D // 2) <= 16384`.
   - **Unfused eager fallback (`allow_fallback=True` without `torch.compile`, e.g. `D=96` or CPU):** Executes `eager_rope_qknorm` (standard unfused PyTorch semantics), which carries multi-rounding BF16 error (`~0.019–0.024` forward, `~0.022–0.338` scaled `dw` vs FP64) unless compiled by TorchInductor.
3. **Verified CUDA `D=96` fallback regression checks (NVIDIA GB10 `sm_121`, PyTorch `2.15.0a0+875d815502.nv26.10`, CUDA `13.4`, Triton `3.8.0`):**
   Both regression checks in [tests/test_rope_qknorm.py](tests/test_rope_qknorm.py) run on deterministic CUDA `bfloat16` tensors (`B=2, T=32, Hq=8, Hkv=2, D=96`, nontrivial weights and upstream gradients, separate leaf tensors) and skip cleanly on CPU:
   - **Eager CUDA fallback gradients (`test_cuda_d96_fallback_outputs_and_gradients`):** Confirms `allow_fallback=False` raises `RuntimeError`, verifies via `TorchDispatchMode` that no `gb10_rope_qknorm` custom Triton op is dispatched while `aten._fused_rms_norm.default` runs, and matches an independent unfused BF16 PyTorch calculation with **`0.0` maximum absolute error across `yq`, `yk`, `dq`, `dk`, `dwq`, and `dwk`** (versus FP64/FP32 ground truth on the same inputs, unfused BF16 eager exhibits `yq = 0.019412`, `yk = 0.016370`, `dq = 0.019090`, `dk = 0.014592`, `dwq_scaled = 0.045585`, `dwk_scaled = 0.022500`).
   - **Compiled CUDA fallback (`test_cuda_d96_compiled_fullgraph_fallback_outputs_and_gradients`, `torch.compile(..., fullgraph=True)`):**
     - *Forward capture established:* With `torch._dynamo.config.suppress_errors == False`, TorchDynamo captures the fallback into **`1` forward FX graph (`22` ops) with `0` graph breaks** (`unique_graphs == 1`, `aot_autograd["ok"] == 1`, `torch.rms_norm` present and `gb10_rope_qknorm` absent), attaches `CompiledFunctionBackward` to both outputs, and generates forward Inductor CUDA kernel(s) (`generated_kernel_count >= 1`).
     - *Backward differentiation tested:* Because the fallback uses standard ATen ops rather than a Python `autograd.Function.backward`, Dynamo does not re-trace Python bytecode during `.backward()`; calling `torch.autograd.backward` executes `CompiledFunctionBackward`, triggering lazy TorchInductor compilation and CUDA execution of AOTAutograd's ahead-of-time backward graph (`kernels_after_bwd > kernels_after_fwd`, `0` post-backward graph breaks). Because Inductor fuses the fallback in FP32 registers, outputs and all four gradients meet the unloosened single-rounding BF16 thresholds against the independent FP32 reference (`yq = 0.007810`, `yk = 0.007810 <= 0.01`; `dq = 0.007807`, `dk = 0.007606 <= 0.015`; `dwq_scaled = 0.003787`, `dwk_scaled = 0.003629 <= 0.01`), while differing from uncompiled BF16 eager by `0.015625` (`2` BF16 ULPs) on `yq, yk, dq, dk` and `0.25` / `0.125` abs (`0.0500` / `0.0234` scaled) on `dwq, dwk`.

---

## 5. Five-Shape Operator Microbenchmarks (Current vs Historical Kept Separate)

### 5.1 Current Measurements of Extracted `gb10_rope_qknorm` (`triton_op`, `torch.compile(fullgraph=True)`)

Measured via [benchmarks/reproduce_benchmark.py](benchmarks/reproduce_benchmark.py) (`--suite shapes`) on NVIDIA GB10 (`sm_121`, BF16, forward + backward) under two timing protocols ([results/gb10_sm121_5shapes.json](results/gb10_sm121_5shapes.json)):
- **`32 MiB` L2-flushed (`> 24 MiB` GB10 unified L2):** Flushes L2 and synchronizes before each timed forward+backward event pair (`15` timed iterations after `3` warmup).
- **Hot-queued:** Records back-to-back CUDA event pairs without flushing L2 (`40` timed iterations after `10` warmup). Note that on `qwen_1p5b`, hot-queued `compiled_pytorch` (`0.9281 ms`) and the fused kernel (`0.9201 ms`) are a `1.01x` tie, whereas under `32 MiB` L2-flushed timing the fused kernel wins `1.65x` (`0.6758 ms` vs `1.1175 ms`).

| Shape Name & `(B, T, Hq, Hkv, D)` | `32 MiB` L2-Flushed Eager `p50` | `32 MiB` L2-Flushed `compile` `p50` | `32 MiB` L2-Flushed Fused `p50` (`p95`) | L2-Flushed Speedup vs `compile` (`eager`) | Hot-Queued `compile` `p50` | Hot-Queued Fused `p50` (vs `compile`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `small_14m` `(4, 1024, 8, 8, 64)` | `2.4205 ms` | `0.9761 ms` | **`0.7246 ms`** (`1.0137`) | **`1.35x`** (`3.34x`) | `0.7889 ms` | `0.1661 ms` (`4.75x`) |
| `qwen_1p5b` `(2, 2048, 16, 2, 128)` | `2.3611 ms` | `1.1175 ms` | **`0.6758 ms`** (`1.1864`) | **`1.65x`** (`3.49x`) | `0.9281 ms` | `0.9201 ms` (`1.01x` tie) |
| `llama_8b` `(2, 2048, 32, 8, 128)` | `5.1670 ms` | `2.0578 ms` | **`1.4197 ms`** (`1.6284`) | **`1.45x`** (`3.64x`) | `1.7082 ms` | `1.0887 ms` (`1.57x`) |
| `qwen_35b_a3b` `(1, 4096, 32, 4, 128)` | `4.7981 ms` | `1.8632 ms` | **`1.2385 ms`** (`1.5276`) | **`1.50x`** (`3.87x`) | `1.4958 ms` | `1.3269 ms` (`1.13x`) |
| `gemma_27b` `(1, 2048, 32, 16, 256)` | `6.3347 ms` | `2.4045 ms` | **`1.4861 ms`** (`1.5902`) | **`1.62x`** (`4.26x`) | `2.0271 ms` | `1.2306 ms` (`1.65x`) |

### 5.2 Historical Archived Five-Shape Timings (Prior `autograd.Function`, Hot-L2 Queued Only)

Recomputed directly from the earlier archived benchmark logs (contiguous 3D-flattened `autograd.Function` without `triton_op` or L2 cache flushing; not directly comparable to the L2-flushed `triton_op` table above):

| Shape Name & `(B, T, Hq, Hkv, D)` | Historical Eager Fwd+Bwd `p50` | Historical `compile` Fwd+Bwd `p50` | Historical Custom Fwd+Bwd `p50` | Historical Speedup vs `compile` (`eager`) | Historical Unfavorable / Protocol Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `small_14m` `(4, 1024, 8, 8, 64)` | `1.3364 ms` | `0.3217 ms` | `0.1650 ms` | `1.95x` (`8.10x`) | Hot-L2 queued; **forward-only custom (`0.0433 ms`) lost to `compile` (`0.0257 ms`, `0.594x`)**. |
| `qwen_1p5b` `(2, 2048, 16, 2, 128)` | `2.2328 ms` | `0.9949 ms` | `0.4318 ms` | `2.30x` (`5.17x`) | Hot-L2 queued (`1.88 MiB` working set fits inside `24 MiB` L2). |
| `llama_8b` `(2, 2048, 32, 8, 128)` | `5.0525 ms` | `2.2995 ms` | `1.0110 ms` | `2.27x` (`5.00x`) | Hot-L2 queued (`4.19 MiB` working set fits inside `24 MiB` L2). |
| `qwen_35b_a3b` `(1, 4096, 32, 4, 128)` | `4.6200 ms` | `2.0185 ms` | `0.8679 ms` | `2.33x` (`5.32x`) | Hot-L2 queued (`3.77 MiB` working set fits inside `24 MiB` L2). |
| `gemma_27b` `(1, 2048, 32, 16, 256)` | `6.1548 ms` | `2.6473 ms` | `1.2906 ms` | `2.05x` (`4.77x`) | Hot-L2 queued (`6.29 MiB` working set fits inside `24 MiB` L2). |

---

## 6. Reproducibility Guide: What This Repository Runs vs External Case-Study Inputs

### 6.1 CPU Validation & Case-Study Table Audit (No GPU Required)

```bash
# 1. Rebuild and verify all 9-trial training tables, timing identities, and paired deltas (Python >= 3.10 stdlib only)
python3 benchmarks/verify_case_study_table.py

# 2. Run CPU unit tests strictly on CPU (CPU fallback, input validation, wrong-rotation negative control, D=96 BF16 fallback, 9-row table audit)
# Note: collects 8 tests and preserves 3 skipped CUDA tests on CPU
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python3 -m unittest discover -s tests -v

# 3. Run minimal synthetic GQA attention block example strictly on CPU (exercises eager_rope_qknorm fallback in FP32)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python3 examples/minimal_attention_block.py
```

### 6.2 GPU Kernel Verification & Five-Shape Microbenchmark (CUDA + Triton Required)

```bash
# 1. Run full unit test suite including CUDA triton_op + CUDA D=96 eager/compiled fallback tests (8 tests, 0 skips on CUDA)
PYTHONPATH=. python3 -m unittest discover -s tests -v

# 2. Run minimal synthetic GQA attention block compiled with torch.compile(fullgraph=True) on CUDA
PYTHONPATH=. python3 examples/minimal_attention_block.py

# 3. Establish the 5-shape Fwd+Bwd operator microbenchmark (hot-queued and 32 MiB L2-flushed) ONLY
PYTHONPATH=. python3 benchmarks/reproduce_benchmark.py --suite shapes --out /tmp/shapes_repro.json
```

### 6.3 Full Training Comparison: Separate Synthetic Fixture vs Exact 9-Trial Case Study

- **External dependencies of the exact nine-trial case study (intentionally excluded):**
  Exact execution of the nine rows in [results/gb10_sm121_training_trials.jsonl](results/gb10_sm121_training_trials.jsonl) depended on an external private training caller (`BenchmarkCausalLM`: 6-layer 22.55M causal Transformer with `FlexAttention`, compiled Muon Newton-Schulz-5, and fused AdamW, patched with a three-mode QK-RMSNorm + RoPE switch), a private subprocess orchestration harness, and a local pre-tokenized BPE-2048 permissive-Python corpus (`4,096` training windows + `256` held-out validation windows). Those private caller, harness, and dataset files are not distributed in this package; instead, [results/gb10_sm121_training_trials.jsonl](results/gb10_sm121_training_trials.jsonl) and [benchmarks/verify_case_study_table.py](benchmarks/verify_case_study_table.py) make every reported number and paired calculation directly auditable on CPU.
- **Separate synthetic training fixture distributed in this repository (`--suite train`):**
  ```bash
  PYTHONPATH=. python3 benchmarks/reproduce_benchmark.py --suite train --reps 3 --steps 200 --out /tmp/train_fixture.json
  ```
  `--suite train` runs a **self-contained synthetic 2-arm (`A` vs `C`) companion fixture** (`_BenchLM`: 6-layer MHA Transformer using `F.scaled_dot_product_attention`, a single fused `AdamW` optimizer, and synthetic uniform random token IDs, without Arm `B` or a held-out validation corpus). It is **not** an exact reproduction of the nine-trial case study in Section 2.

---

## 7. Provenance, Attribution & License

- **License & provenance:** First-party PyTorch and Triton implementation distributed under the [MIT License](LICENSE), developed with AI coding-agent assistance under human engineering specification and hardware verification. Contains zero lines derived from third-party Apache-2.0 GB10 CUDA kernel repositories.
- **Runtime dependencies:** PyTorch (BSD-3-Clause) and Triton (MIT).
- **Mathematical attribution:** Root Mean Square Layer Normalization (Zhang & Sennrich, 2019), RoFormer Rotary Position Embedding (Su et al., 2021), and Query-Key Normalization for Transformer attention (Henry et al., 2020; Dehghani et al., 2023).
