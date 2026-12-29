#!/usr/bin/env python3
"""Standalone 5-shape operator microbenchmark and synthetic 2-arm training companion fixture.

Scope note:
  - `--suite shapes` reproduces the 5-shape forward+backward operator microbenchmark (hot-queued and 32 MiB L2-flushed).
  - `--suite train` runs a self-contained synthetic 2-arm (`A` vs `C`) Transformer fixture (`F.scaled_dot_product_attention`,
    single fused `AdamW`, synthetic random token IDs). It does NOT reproduce the 9-trial `BenchmarkCausalLM`
    (`FlexAttention` + `Muon` + real BPE-2048 Python dataset) case study; use `benchmarks/verify_case_study_table.py`
    to verify and rebuild the 9-trial case-study tables from `results/gb10_sm121_training_trials.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gb10_rope_qknorm import (
    build_rope_cache,
    eager_rope_qknorm,
    fp32_reference_rope_qknorm,
    fused_rope_qknorm,
)

BENCHMARK_SHAPES = [
    {"name": "small_14m", "B": 4, "T": 1024, "Hq": 8, "Hkv": 8, "D": 64},
    {"name": "qwen_1p5b", "B": 2, "T": 2048, "Hq": 16, "Hkv": 2, "D": 128},
    {"name": "llama_8b", "B": 2, "T": 2048, "Hq": 32, "Hkv": 8, "D": 128},
    {"name": "qwen_35b_a3b", "B": 1, "T": 4096, "Hq": 32, "Hkv": 4, "D": 128},
    {"name": "gemma_27b", "B": 1, "T": 2048, "Hq": 32, "Hkv": 16, "D": 256},
]

L2_FLUSH_BYTES = 32 * 1024 * 1024  # 32 MiB (> 24 MiB GB10 unified L2)


def _quantile(vals: list[float], q: float) -> float:
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def run_shapes_suite() -> list[dict[str, Any]]:
    if not torch.cuda.is_available():
        raise SystemExit("--suite shapes requires a CUDA GPU")
    device = torch.device("cuda")
    flush_buf = torch.ones((L2_FLUSH_BYTES // 4,), dtype=torch.int32, device=device)

    def time_queued_fn(fn, warmup: int, iters: int) -> tuple[float, float]:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        stops = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            starts[i].record()
            fn()
            stops[i].record()
        stops[-1].synchronize()
        samples = [float(starts[i].elapsed_time(stops[i])) for i in range(iters)]
        return _quantile(samples, 0.50), _quantile(samples, 0.95)

    def time_l2_flushed_fn(fn, warmup: int, iters: int) -> tuple[float, float]:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        samples: list[float] = []
        for _ in range(iters):
            flush_buf.add_(1)
            torch.cuda.synchronize(device)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            e1.synchronize()
            samples.append(float(e0.elapsed_time(e1)))
        return _quantile(samples, 0.50), _quantile(samples, 0.95)

    rows: list[dict[str, Any]] = []
    for sh in BENCHMARK_SHAPES:
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        b, t, hq, hkv, d = sh["B"], sh["T"], sh["Hq"], sh["Hkv"], sh["D"]
        gen = torch.Generator(device=device).manual_seed(42)
        q0 = torch.empty((b, t, hq, d), device=device, dtype=torch.float32).uniform_(-1.25, 1.25, generator=gen).to(torch.bfloat16)
        k0 = torch.empty((b, t, hkv, d), device=device, dtype=torch.float32).uniform_(-1.25, 1.25, generator=gen).to(torch.bfloat16)
        wq0 = torch.empty((d,), device=device, dtype=torch.float32).uniform_(0.8, 1.2, generator=gen).to(torch.bfloat16)
        wk0 = torch.empty((d,), device=device, dtype=torch.float32).uniform_(0.8, 1.2, generator=gen).to(torch.bfloat16)
        dyq0 = torch.empty((b, t, hq, d), device=device, dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen).to(torch.bfloat16)
        dyk0 = torch.empty((b, t, hkv, d), device=device, dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen).to(torch.bfloat16)
        cos, sin = build_rope_cache(t, d, device=device, dtype=torch.bfloat16)

        qr = q0.float().detach().requires_grad_(True)
        kr = k0.float().detach().requires_grad_(True)
        wqr = wq0.float().detach().requires_grad_(True)
        wkr = wk0.float().detach().requires_grad_(True)
        yqr, ykr = fp32_reference_rope_qknorm(qr, kr, wqr, wkr, cos.float(), sin.float())
        torch.autograd.backward([yqr, ykr], [dyq0.float(), dyk0.float()])

        eager_fn = lambda qt, kt_in, wqt, wkt: eager_rope_qknorm(qt, kt_in, wqt, wkt, cos, sin)
        compiled_eager = torch.compile(eager_fn, mode="default")
        k1_fn = lambda qt, kt_in, wqt, wkt: fused_rope_qknorm(qt, kt_in, wqt, wkt, cos, sin, allow_fallback=False)
        compiled_k1 = torch.compile(k1_fn, mode="default", fullgraph=True)

        arm_res: dict[str, Any] = {}
        for name, fn in (
            ("eager_pytorch", eager_fn),
            ("compiled_pytorch", compiled_eager),
            ("fused_k1_compiled", compiled_k1),
        ):
            q = q0.detach().clone().requires_grad_(True)
            k = k0.detach().clone().requires_grad_(True)
            wq = wq0.detach().clone().requires_grad_(True)
            wk = wk0.detach().clone().requires_grad_(True)
            yq, yk = fn(q, k, wq, wk)
            torch.autograd.backward([yq, yk], [dyq0, dyk0])

            fwd_err = max(float((yq.float() - yqr).abs().max().item()), float((yk.float() - ykr).abs().max().item()))
            dx_err = max(float((q.grad.float() - qr.grad).abs().max().item()), float((k.grad.float() - kr.grad).abs().max().item()))
            dw_err = max(
                float(((wq.grad.float() - wqr.grad).abs() / wqr.grad.abs().clamp(min=1.0)).max().item()),
                float(((wk.grad.float() - wkr.grad).abs() / wkr.grad.abs().clamp(min=1.0)).max().item()),
            )

            def _step():
                q.grad = None
                k.grad = None
                wq.grad = None
                wk.grad = None
                oq, ok = fn(q, k, wq, wk)
                torch.autograd.backward([oq, ok], [dyq0, dyk0])

            hot_p50, hot_p95 = time_queued_fn(_step, warmup=10, iters=40)
            l2_p50, l2_p95 = time_l2_flushed_fn(_step, warmup=3, iters=15)
            arm_res[name] = {
                "hot_queued_fwdbwd_p50_ms": round(hot_p50, 4),
                "hot_queued_fwdbwd_p95_ms": round(hot_p95, 4),
                "l2_flushed_fwdbwd_p50_ms": round(l2_p50, 4),
                "l2_flushed_fwdbwd_p95_ms": round(l2_p95, 4),
                "fwd_max_abs_err": round(fwd_err, 6),
                "dx_max_abs_err": round(dx_err, 6),
                "dw_scaled_err": round(dw_err, 6),
            }

        rows.append(
            {
                "name": sh["name"],
                "shape": {k: sh[k] for k in ("B", "T", "Hq", "Hkv", "D")},
                "arms": arm_res,
                "hot_queued_speedup_vs_eager": round(
                    arm_res["eager_pytorch"]["hot_queued_fwdbwd_p50_ms"]
                    / arm_res["fused_k1_compiled"]["hot_queued_fwdbwd_p50_ms"],
                    3,
                ),
                "hot_queued_speedup_vs_compile": round(
                    arm_res["compiled_pytorch"]["hot_queued_fwdbwd_p50_ms"]
                    / arm_res["fused_k1_compiled"]["hot_queued_fwdbwd_p50_ms"],
                    3,
                ),
                "l2_flushed_speedup_vs_eager": round(
                    arm_res["eager_pytorch"]["l2_flushed_fwdbwd_p50_ms"]
                    / arm_res["fused_k1_compiled"]["l2_flushed_fwdbwd_p50_ms"],
                    3,
                ),
                "l2_flushed_speedup_vs_compile": round(
                    arm_res["compiled_pytorch"]["l2_flushed_fwdbwd_p50_ms"]
                    / arm_res["fused_k1_compiled"]["l2_flushed_fwdbwd_p50_ms"],
                    3,
                ),
            }
        )
    return rows


class _BenchBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, use_k1: bool) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff
        self.use_k1 = use_k1
        self.attn_norm = nn.Parameter(torch.ones(d_model))
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm = nn.Parameter(torch.ones(self.head_dim))
        self.ffn_norm = nn.Parameter(torch.ones(d_model))
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        dt = x.dtype
        h = F.rms_norm(x, (d,), self.attn_norm.to(dt), 1e-6)
        q, k, v = F.linear(h, self.w_qkv.weight.to(dt)).split(d, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim)
        k = k.view(b, t, self.n_heads, self.head_dim)
        v = v.view(b, t, self.n_heads, self.head_dim)
        if self.use_k1:
            q, k = fused_rope_qknorm(
                q, k, self.q_norm.to(dt), self.k_norm.to(dt), cos, sin, eps=1e-6, allow_fallback=False
            )
        else:
            q, k = eager_rope_qknorm(q, k, self.q_norm.to(dt), self.k_norm.to(dt), cos, sin, eps=1e-6)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + F.linear(attn.transpose(1, 2).contiguous().view(b, t, d), self.wo.weight.to(dt))
        h2 = F.rms_norm(x, (d,), self.ffn_norm.to(dt), 1e-6)
        gate, up = F.linear(h2, self.w_gate_up.weight.to(dt)).split(self.d_ff, dim=-1)
        return x + F.linear(F.silu(gate) * up, self.w_down.weight.to(dt))


class _BenchLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, d_ff: int, use_k1: bool) -> None:
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_BenchBlock(d_model, n_heads, d_ff, use_k1) for _ in range(n_layers)])
        self.final_norm = nn.Parameter(torch.ones(d_model))
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, inp: torch.Tensor, tgt: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = self.embed(inp).to(torch.bfloat16)
        for blk in self.layers:
            x = blk(x, cos, sin)
        x = F.rms_norm(x, (self.d_model,), self.final_norm.to(torch.bfloat16), 1e-6)
        logits = F.linear(x.reshape(-1, self.d_model), self.lm_head.weight.to(torch.bfloat16))
        return F.cross_entropy(logits.float(), tgt.reshape(-1))


def _train_worker(arm: str, seed: int, steps: int, warmup: int, out_path: Path) -> int:
    device = torch.device("cuda")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch._dynamo.reset()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    vocab_size, d_model, n_layers, n_heads, d_ff, batch_size, seq_len = 2048, 512, 6, 8, 1536, 12, 512
    gen_data = torch.Generator(device="cpu").manual_seed(2026)
    tokens_cpu = torch.randint(0, vocab_size, (1024, seq_len + 1), generator=gen_data, dtype=torch.long)
    batch_pinned = torch.empty((batch_size, seq_len + 1), dtype=torch.long, pin_memory=True)

    torch.cuda.synchronize(device)
    t_full0 = time.perf_counter()
    model = _BenchLM(vocab_size, d_model, n_layers, n_heads, d_ff, use_k1=(arm == "C_k1_verified")).to(device)
    cos, sin = build_rope_cache(seq_len, d_model // n_heads, device=device, dtype=torch.bfloat16)
    compiled = torch.compile(model, mode="default")
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    torch.cuda.synchronize(device)
    t_steps0 = time.perf_counter()
    t_steady0 = t_steps0
    warm_ms: list[float] = []
    losses = torch.empty((steps,), device=device, dtype=torch.float32)

    for step in range(steps):
        if step == warmup:
            torch.cuda.synchronize(device)
            t_steady0 = time.perf_counter()
        st0 = time.perf_counter()
        idx = (torch.arange(batch_size) + step * batch_size + seed) % tokens_cpu.size(0)
        torch.index_select(tokens_cpu, 0, idx, out=batch_pinned)
        batch_gpu = batch_pinned.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        loss = compiled(batch_gpu[:, :-1].contiguous(), batch_gpu[:, 1:].contiguous(), cos, sin)
        loss.backward()
        opt.step()
        losses[step] = loss.detach().float()
        torch.cuda.synchronize(device)
        st1 = time.perf_counter()
        if step >= warmup:
            warm_ms.append((st1 - st0) * 1000.0)

    t_end = time.perf_counter()
    steady_sec = t_end - t_steady0
    total_sec = t_end - t_steps0
    steady_steps = steps - warmup
    tok_per_step = batch_size * seq_len
    rec = {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "warmup_steps": warmup,
        "total_elapsed_sec": round(total_sec, 4),
        "full_incl_setup_sec": round(t_end - t_full0, 4),
        "steady_wall_sec": round(steady_sec, 4),
        "warm_tokens_per_sec": round((steady_steps * tok_per_step) / steady_sec, 2),
        "p50_warm_step_ms": round(statistics.median(warm_ms), 4),
        "peak_mem_mib": round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2),
        "final_loss": round(float(losses[-1].item()), 6),
    }
    out_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return 0


def run_train_suite(reps: int, steps: int, warmup: int) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise SystemExit("--suite train requires a CUDA GPU")
    tmp_root = Path(tempfile.mkdtemp(prefix="gb10_k1_bench_"))
    try:
        trials: list[dict[str, Any]] = []
        for r in range(reps):
            seed = 101 + r
            order = ["A_compiled_pytorch", "C_k1_verified"] if r % 2 == 0 else ["C_k1_verified", "A_compiled_pytorch"]
            for arm in order:
                uid = f"rep{r+1}_{arm}_seed{seed}"
                tc = tmp_root / uid / "triton"
                ic = tmp_root / uid / "inductor"
                tc.mkdir(parents=True)
                ic.mkdir(parents=True)
                out_f = tmp_root / f"{uid}.json"
                env = dict(os.environ)
                env["TRITON_CACHE_DIR"] = str(tc)
                env["TORCHINDUCTOR_CACHE_DIR"] = str(ic)
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--train-worker",
                        "--arm",
                        arm,
                        "--seed",
                        str(seed),
                        "--steps",
                        str(steps),
                        "--warmup",
                        str(warmup),
                        "--worker-out",
                        str(out_f),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr)
                trials.append(json.loads(out_f.read_text(encoding="utf-8")))
        return {
            "workload_type": "synthetic_substitute_fixture_not_case_study_reproduction",
            "note": (
                "Self-contained synthetic random-token 2-arm (A vs C) companion fixture using "
                "F.scaled_dot_product_attention + AdamW. Not an exact reproduction of the 9-trial "
                "FlexAttention + Muon + BPE-2048 Python case study in CASE_STUDY.md."
            ),
            "trials": trials,
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Standalone GB10 K1 5-shape operator microbenchmark and synthetic A/C training fixture."
    )
    ap.add_argument(
        "--suite",
        choices=("shapes", "train"),
        default="shapes",
        help="'shapes' runs the 5-shape Fwd+Bwd operator microbenchmark; 'train' runs a synthetic A/C substitute fixture.",
    )
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--train-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--arm", default="A_compiled_pytorch", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=101, help=argparse.SUPPRESS)
    ap.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.train_worker:
        assert args.worker_out is not None
        return _train_worker(args.arm, args.seed, args.steps, args.warmup, args.worker_out)

    result: Any = run_shapes_suite() if args.suite == "shapes" else run_train_suite(args.reps, args.steps, args.warmup)
    txt = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
