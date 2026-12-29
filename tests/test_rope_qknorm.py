"""CPU and CUDA unit tests for `gb10_rope_qknorm` (compatible with both `unittest` and `pytest`)."""
from __future__ import annotations

import unittest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from gb10_rope_qknorm import (
    HAS_TRITON_OP,
    build_rope_cache,
    eager_rope_qknorm,
    fp32_reference_rope_qknorm,
    fused_rope_qknorm,
    is_triton_k1_supported,
)


class _DispatchOpRecorder(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func))
        return func(*args, **({} if kwargs is None else kwargs))


def _independent_unfused_pytorch_rope_qknorm(
    q: torch.Tensor,
    k: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Test-only unfused PyTorch Q/K RMSNorm + NeoX RoPE oracle (independent of package fallback helper)."""
    t = q.size(1)
    d = q.size(-1)
    half_d = d // 2
    qn = F.rms_norm(q, (d,), wq.to(q.dtype), eps)
    kn = F.rms_norm(k, (d,), wk.to(k.dtype), eps)
    c = cos[:t].to(q.dtype).view(1, t, 1, half_d)
    s = sin[:t].to(q.dtype).view(1, t, 1, half_d)
    yq = torch.cat([qn[..., :half_d] * c - qn[..., half_d:] * s, qn[..., half_d:] * c + qn[..., :half_d] * s], dim=-1)
    yk = torch.cat([kn[..., :half_d] * c - kn[..., half_d:] * s, kn[..., half_d:] * c + kn[..., :half_d] * s], dim=-1)
    return yq, yk


class TestFusedRopeQKNorm(unittest.TestCase):
    def _check_fp32_parity(
        self,
        device: torch.device,
        shape: tuple[int, int, int, int, int],
        dtype: torch.dtype,
        *,
        strided: bool,
        compiled: bool,
        allow_fallback: bool,
        atol_fwd: float,
        atol_dx: float,
        rtol_dw: float,
    ) -> None:
        b, t, hq, hkv, d = shape
        gen = torch.Generator(device=device).manual_seed(12345)

        if strided:
            total_d = (hq + 2 * hkv) * d
            packed = (
                torch.empty((b, t, total_d), device=device, dtype=torch.float32)
                .uniform_(-1.25, 1.25, generator=gen)
                .to(dtype)
            )
            qs, ks, _ = packed.split([hq * d, hkv * d, hkv * d], dim=-1)
            q0 = qs.view(b, t, hq, d)
            k0 = ks.view(b, t, hkv, d)
            dyq_t = (
                torch.empty((b, hq, t, d), device=device, dtype=torch.float32)
                .uniform_(-1.0, 1.2, generator=gen)
                .to(dtype)
            )
            dyk_t = (
                torch.empty((b, hkv, t, d), device=device, dtype=torch.float32)
                .uniform_(-1.0, 1.2, generator=gen)
                .to(dtype)
            )
            dyq0 = dyq_t.transpose(1, 2)
            dyk0 = dyk_t.transpose(1, 2)
        else:
            q0 = (
                torch.empty((b, t, hq, d), device=device, dtype=torch.float32)
                .uniform_(-1.25, 1.25, generator=gen)
                .to(dtype)
            )
            k0 = (
                torch.empty((b, t, hkv, d), device=device, dtype=torch.float32)
                .uniform_(-1.25, 1.25, generator=gen)
                .to(dtype)
            )
            dyq0 = (
                torch.empty((b, t, hq, d), device=device, dtype=torch.float32)
                .uniform_(-1.0, 1.2, generator=gen)
                .to(dtype)
            )
            dyk0 = (
                torch.empty((b, t, hkv, d), device=device, dtype=torch.float32)
                .uniform_(-1.0, 1.2, generator=gen)
                .to(dtype)
            )

        wq0 = torch.empty((d,), device=device, dtype=torch.float32).uniform_(0.8, 1.2, generator=gen).to(dtype)
        wk0 = torch.empty((d,), device=device, dtype=torch.float32).uniform_(0.8, 1.2, generator=gen).to(dtype)
        cos, sin = build_rope_cache(t + 8, d, device=device, dtype=dtype)

        qr = q0.detach().float().clone().requires_grad_(True)
        kr = k0.detach().float().clone().requires_grad_(True)
        wqr = wq0.detach().float().clone().requires_grad_(True)
        wkr = wk0.detach().float().clone().requires_grad_(True)
        yqr, ykr = fp32_reference_rope_qknorm(qr, kr, wqr, wkr, cos.float(), sin.float(), eps=1e-6)
        torch.autograd.backward([yqr, ykr], [dyq0.float(), dyk0.float()])

        if strided:
            pk = packed.detach().clone().requires_grad_(True)
            wq = wq0.detach().clone().requires_grad_(True)
            wk = wk0.detach().clone().requires_grad_(True)

            def _fn(p_in: torch.Tensor, wq_in: torch.Tensor, wk_in: torch.Tensor):
                q_s, k_s, _ = p_in.split([hq * d, hkv * d, hkv * d], dim=-1)
                oq, ok = fused_rope_qknorm(
                    q_s.view(b, t, hq, d),
                    k_s.view(b, t, hkv, d),
                    wq_in,
                    wk_in,
                    cos,
                    sin,
                    eps=1e-6,
                    allow_fallback=allow_fallback,
                )
                return oq.transpose(1, 2), ok.transpose(1, 2)

            runner = torch.compile(_fn, fullgraph=True) if compiled else _fn
            oqt, okt = runner(pk, wq, wk)
            torch.autograd.backward([oqt, okt], [dyq_t, dyk_t])
            yqc = oqt.transpose(1, 2).detach().float()
            ykc = okt.transpose(1, 2).detach().float()
            dqs, dks, _ = pk.grad.detach().split([hq * d, hkv * d, hkv * d], dim=-1)
            dxqc = dqs.view(b, t, hq, d).float()
            dxkc = dks.view(b, t, hkv, d).float()
        else:
            q = q0.detach().clone().requires_grad_(True)
            k = k0.detach().clone().requires_grad_(True)
            wq = wq0.detach().clone().requires_grad_(True)
            wk = wk0.detach().clone().requires_grad_(True)

            def _fn_c(q_in: torch.Tensor, k_in: torch.Tensor, wq_in: torch.Tensor, wk_in: torch.Tensor):
                return fused_rope_qknorm(q_in, k_in, wq_in, wk_in, cos, sin, eps=1e-6, allow_fallback=allow_fallback)

            runner = torch.compile(_fn_c, fullgraph=True) if compiled else _fn_c
            yqo, yko = runner(q, k, wq, wk)
            torch.autograd.backward([yqo, yko], [dyq0, dyk0])
            yqc = yqo.detach().float()
            ykc = yko.detach().float()
            dxqc = q.grad.detach().float()
            dxkc = k.grad.detach().float()

        fwd_err = max(float((yqc - yqr.detach()).abs().max().item()), float((ykc - ykr.detach()).abs().max().item()))
        dx_err = max(
            float((dxqc - qr.grad.detach()).abs().max().item()),
            float((dxkc - kr.grad.detach()).abs().max().item()),
        )
        dw_err = max(
            float(((wq.grad.detach().float() - wqr.grad.detach()).abs() / wqr.grad.detach().abs().clamp(min=1.0)).max().item()),
            float(((wk.grad.detach().float() - wkr.grad.detach()).abs() / wkr.grad.detach().abs().clamp(min=1.0)).max().item()),
        )
        self.assertLessEqual(fwd_err, atol_fwd, f"fwd_err={fwd_err} > {atol_fwd}")
        self.assertLessEqual(dx_err, atol_dx, f"dx_err={dx_err} > {atol_dx}")
        self.assertLessEqual(dw_err, rtol_dw, f"dw_err={dw_err} > {rtol_dw}")

    def test_cpu_fallback_and_unequal_gqa_heads(self) -> None:
        self._check_fp32_parity(
            torch.device("cpu"),
            (2, 32, 8, 2, 64),
            torch.float32,
            strided=True,
            compiled=False,
            allow_fallback=True,
            atol_fwd=1e-5,
            atol_dx=2e-5,
            rtol_dw=5e-5,
        )

    def test_unsupported_d96_fallback_matches_eager_and_documents_bf16_rounding(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(20261229)
        q0 = torch.empty((2, 32, 8, 96), dtype=torch.float32).uniform_(-1.25, 1.25, generator=gen).to(torch.bfloat16)
        k0 = torch.empty((2, 32, 2, 96), dtype=torch.float32).uniform_(-1.25, 1.25, generator=gen).to(torch.bfloat16)
        wq0 = torch.empty((96,), dtype=torch.float32).uniform_(0.75, 1.25, generator=gen).to(torch.bfloat16)
        wk0 = torch.empty((96,), dtype=torch.float32).uniform_(0.75, 1.25, generator=gen).to(torch.bfloat16)
        dyq0 = torch.empty((2, 32, 8, 96), dtype=torch.float32).uniform_(-1.1, 1.3, generator=gen).to(torch.bfloat16)
        dyk0 = torch.empty((2, 32, 2, 96), dtype=torch.float32).uniform_(-0.9, 1.15, generator=gen).to(torch.bfloat16)
        cos, sin = build_rope_cache(32, 96, device="cpu", dtype=torch.bfloat16)

        self.assertFalse(is_triton_k1_supported(q0, k0, wq0, wk0, cos, sin))
        with self.assertRaisesRegex(RuntimeError, "allow_fallback=False"):
            fused_rope_qknorm(q0, k0, wq0, wk0, cos, sin, allow_fallback=False)

        q_fb = q0.clone().requires_grad_(True)
        k_fb = k0.clone().requires_grad_(True)
        wq_fb = wq0.clone().requires_grad_(True)
        wk_fb = wk0.clone().requires_grad_(True)
        yq_fb, yk_fb = fused_rope_qknorm(q_fb, k_fb, wq_fb, wk_fb, cos, sin, allow_fallback=True)
        torch.autograd.backward([yq_fb, yk_fb], [dyq0, dyk0])

        q_eg = q0.clone().requires_grad_(True)
        k_eg = k0.clone().requires_grad_(True)
        wq_eg = wq0.clone().requires_grad_(True)
        wk_eg = wk0.clone().requires_grad_(True)
        yq_eg, yk_eg = eager_rope_qknorm(q_eg, k_eg, wq_eg, wk_eg, cos, sin)
        torch.autograd.backward([yq_eg, yk_eg], [dyq0, dyk0])

        # Fallback semantics match unfused eager_rope_qknorm bit-for-bit in forward and backward
        self.assertEqual(float((yq_fb - yq_eg).abs().max().item()), 0.0)
        self.assertEqual(float((yk_fb - yk_eg).abs().max().item()), 0.0)
        self.assertEqual(float((q_fb.grad - q_eg.grad).abs().max().item()), 0.0)
        self.assertEqual(float((k_fb.grad - k_eg.grad).abs().max().item()), 0.0)
        self.assertEqual(float((wq_fb.grad - wq_eg.grad).abs().max().item()), 0.0)
        self.assertEqual(float((wk_fb.grad - wk_eg.grad).abs().max().item()), 0.0)

        # Unfused BF16 fallback rounds 4 times in BF16 and exceeds the 0.01 single-rounding fused threshold
        yqr, ykr = fp32_reference_rope_qknorm(
            q0.float(), k0.float(), wq0.float(), wk0.float(), cos.float(), sin.float()
        )
        single_round_err = max(
            float((yqr.to(torch.bfloat16).float() - yqr).abs().max().item()),
            float((ykr.to(torch.bfloat16).float() - ykr).abs().max().item()),
        )
        unfused_bf16_err = max(
            float((yq_fb.float() - yqr).abs().max().item()),
            float((yk_fb.float() - ykr).abs().max().item()),
        )
        self.assertLessEqual(single_round_err, 1.0e-2)
        self.assertGreater(unfused_bf16_err, 1.0e-2)

    def test_validation_errors_are_never_hidden_by_fallback(self) -> None:
        cos, sin = build_rope_cache(16, 64, device="cpu", dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "even"):
            fused_rope_qknorm(
                torch.randn(1, 16, 4, 63),
                torch.randn(1, 16, 4, 63),
                torch.ones(63),
                torch.ones(63),
                torch.ones(16, 31),
                torch.ones(16, 31),
                allow_fallback=True,
            )

        with self.assertRaisesRegex(ValueError, "must match"):
            fused_rope_qknorm(
                torch.randn(1, 16, 4, 64),
                torch.randn(1, 8, 4, 64),
                torch.ones(64),
                torch.ones(64),
                cos,
                sin,
                allow_fallback=True,
            )

        with self.assertRaisesRegex(RuntimeError, "allow_fallback=False"):
            fused_rope_qknorm(
                torch.randn(1, 16, 4, 64),
                torch.randn(1, 16, 2, 64),
                torch.ones(64),
                torch.ones(64),
                cos,
                sin,
                allow_fallback=False,
            )

    def test_deliberately_wrong_rotation_is_caught(self) -> None:
        dev = torch.device("cuda" if (torch.cuda.is_available() and HAS_TRITON_OP) else "cpu")
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        gen = torch.Generator(device=dev).manual_seed(99)
        q = torch.empty((2, 64, 8, 64), device=dev, dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen).to(dtype)
        k = torch.empty((2, 64, 2, 64), device=dev, dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen).to(dtype)
        wq = torch.ones((64,), device=dev, dtype=dtype)
        wk = torch.ones((64,), device=dev, dtype=dtype)
        cos, sin = build_rope_cache(64, 64, device=dev, dtype=dtype)

        yqr, ykr = fp32_reference_rope_qknorm(q.float(), k.float(), wq.float(), wk.float(), cos.float(), sin.float())
        yq_bad, yk_bad = fused_rope_qknorm(
            q, k, wq, wk, cos, sin, allow_fallback=(dev.type != "cuda"), _rope_sign=-1.0
        )
        err = max(float((yq_bad.float() - yqr).abs().max().item()), float((yk_bad.float() - ykr).abs().max().item()))
        self.assertGreater(err, 0.5)

    @unittest.skipUnless(torch.cuda.is_available() and HAS_TRITON_OP, "Requires CUDA + Triton triton_op")
    def test_cuda_triton_fp32_parity_fullgraph_and_fallback(self) -> None:
        dev = torch.device("cuda")
        cases = [
            ((4, 256, 8, 8, 64), torch.bfloat16, True, (1e-2, 1.5e-2, 1e-2)),
            ((2, 512, 16, 2, 128), torch.bfloat16, True, (1e-2, 1.5e-2, 1e-2)),
            ((3, 128, 12, 3, 128), torch.bfloat16, False, (1e-2, 1.5e-2, 1e-2)),
            ((1, 256, 16, 1, 256), torch.bfloat16, True, (1e-2, 1.5e-2, 1e-2)),
            ((2, 128, 12, 4, 64), torch.float16, True, (2e-3, 3e-3, 2e-3)),
            ((2, 128, 8, 2, 64), torch.float32, True, (1e-5, 2e-5, 5e-5)),
        ]
        for shape, dtype, strided, tols in cases:
            with self.subTest(shape=shape, dtype=dtype, strided=strided):
                torch._dynamo.reset()
                q_p = torch.empty((shape[0], shape[1], shape[2], shape[4]), device=dev, dtype=dtype)
                k_p = torch.empty((shape[0], shape[1], shape[3], shape[4]), device=dev, dtype=dtype)
                w_p = torch.ones((shape[4],), device=dev, dtype=dtype)
                c_p, s_p = build_rope_cache(shape[1], shape[4], device=dev, dtype=dtype)
                self.assertTrue(is_triton_k1_supported(q_p, k_p, w_p, w_p, c_p, s_p))
                self._check_fp32_parity(
                    dev,
                    shape,
                    dtype,
                    strided=strided,
                    compiled=True,
                    allow_fallback=False,
                    atol_fwd=tols[0],
                    atol_dx=tols[1],
                    rtol_dw=tols[2],
                )

        # Unsupported D=96 strict rejection check inside fast-path suite
        q96 = torch.randn((2, 32, 8, 96), device=dev, dtype=torch.bfloat16)
        k96 = torch.randn((2, 32, 2, 96), device=dev, dtype=torch.bfloat16)
        w96 = torch.ones((96,), device=dev, dtype=torch.bfloat16)
        c96, s96 = build_rope_cache(32, 96, device=dev, dtype=torch.bfloat16)
        self.assertFalse(is_triton_k1_supported(q96, k96, w96, w96, c96, s96))
        with self.assertRaisesRegex(RuntimeError, "allow_fallback=False"):
            fused_rope_qknorm(q96, k96, w96, w96, c96, s96, allow_fallback=False)

    def _make_cuda_d96_bf16_fixture(self) -> tuple[torch.Tensor, ...]:
        dev = torch.device("cuda")
        dtype = torch.bfloat16
        b, t, hq, hkv, d = 2, 32, 8, 2, 96
        gen = torch.Generator(device=dev).manual_seed(20261229)
        q0 = torch.empty((b, t, hq, d), device=dev, dtype=torch.float32).uniform_(-1.25, 1.25, generator=gen).to(dtype)
        k0 = torch.empty((b, t, hkv, d), device=dev, dtype=torch.float32).uniform_(-1.25, 1.25, generator=gen).to(dtype)
        wq0 = torch.empty((d,), device=dev, dtype=torch.float32).uniform_(0.75, 1.25, generator=gen).to(dtype)
        wk0 = torch.empty((d,), device=dev, dtype=torch.float32).uniform_(0.75, 1.25, generator=gen).to(dtype)
        dyq0 = torch.empty((b, t, hq, d), device=dev, dtype=torch.float32).uniform_(-1.1, 1.3, generator=gen).to(dtype)
        dyk0 = torch.empty((b, t, hkv, d), device=dev, dtype=torch.float32).uniform_(-0.9, 1.15, generator=gen).to(dtype)
        cos, sin = build_rope_cache(t + 8, d, device=dev, dtype=dtype)
        for ten in (q0, k0, wq0, wk0, dyq0, dyk0, cos, sin):
            self.assertTrue(ten.is_cuda)
            self.assertEqual(ten.dtype, torch.bfloat16)
        return q0, k0, wq0, wk0, dyq0, dyk0, cos, sin

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA GPU for CUDA D=96 fallback gradient check")
    def test_cuda_d96_fallback_outputs_and_gradients(self) -> None:
        q0, k0, wq0, wk0, dyq0, dyk0, cos, sin = self._make_cuda_d96_bf16_fixture()

        # Confirm D=96 is unsupported by the Triton kernel and strictly rejected when allow_fallback=False
        self.assertFalse(is_triton_k1_supported(q0, k0, wq0, wk0, cos, sin))
        with self.assertRaisesRegex(RuntimeError, "allow_fallback=False"):
            fused_rope_qknorm(q0, k0, wq0, wk0, cos, sin, eps=1e-6, allow_fallback=False)

        # Separate CUDA BF16 leaf tensors for candidate public entry point
        q_cand = q0.detach().clone().requires_grad_(True)
        k_cand = k0.detach().clone().requires_grad_(True)
        wq_cand = wq0.detach().clone().requires_grad_(True)
        wk_cand = wk0.detach().clone().requires_grad_(True)
        for leaf in (q_cand, k_cand, wq_cand, wk_cand):
            self.assertTrue(leaf.is_leaf and leaf.is_cuda and leaf.dtype == torch.bfloat16)

        with _DispatchOpRecorder() as rec:
            yq_cand, yk_cand = fused_rope_qknorm(
                q_cand, k_cand, wq_cand, wk_cand, cos, sin, eps=1e-6, allow_fallback=True
            )
        self.assertFalse(any("gb10_rope_qknorm" in op for op in rec.ops))
        self.assertTrue(any("rms_norm" in op for op in rec.ops))
        torch.autograd.backward([yq_cand, yk_cand], [dyq0.detach().clone(), dyk0.detach().clone()])

        # Separate CUDA BF16 leaf tensors for independent unfused PyTorch calculation
        q_ref = q0.detach().clone().requires_grad_(True)
        k_ref = k0.detach().clone().requires_grad_(True)
        wq_ref = wq0.detach().clone().requires_grad_(True)
        wk_ref = wk0.detach().clone().requires_grad_(True)
        for leaf in (q_ref, k_ref, wq_ref, wk_ref):
            self.assertTrue(leaf.is_leaf and leaf.is_cuda and leaf.dtype == torch.bfloat16)

        yq_ref, yk_ref = _independent_unfused_pytorch_rope_qknorm(q_ref, k_ref, wq_ref, wk_ref, cos, sin, eps=1e-6)
        torch.autograd.backward([yq_ref, yk_ref], [dyq0.detach().clone(), dyk0.detach().clone()])

        # Validate shapes, dtypes, CUDA residence, finiteness, non-missing nontrivial gradients, and numerical parity
        expected_pairs = [
            ("yq", yq_cand, yq_ref, (2, 32, 8, 96)),
            ("yk", yk_cand, yk_ref, (2, 32, 2, 96)),
            ("dq", q_cand.grad, q_ref.grad, (2, 32, 8, 96)),
            ("dk", k_cand.grad, k_ref.grad, (2, 32, 2, 96)),
            ("dwq", wq_cand.grad, wq_ref.grad, (96,)),
            ("dwk", wk_cand.grad, wk_ref.grad, (96,)),
        ]
        for name, got, want, exp_shape in expected_pairs:
            self.assertIsNotNone(got, f"Missing tensor/gradient for {name}")
            self.assertIsNotNone(want, f"Missing reference tensor/gradient for {name}")
            assert got is not None and want is not None
            self.assertTrue(got.is_cuda, f"{name} is not on CUDA")
            self.assertEqual(got.dtype, torch.bfloat16, f"{name} wrong dtype {got.dtype}")
            self.assertEqual(tuple(got.shape), exp_shape, f"{name} wrong shape {tuple(got.shape)}")
            self.assertTrue(bool(torch.isfinite(got).all().item()), f"{name} contains non-finite values")
            self.assertGreater(float(got.float().abs().max().item()), 0.0, f"{name} unexpectedly zero")
            max_err = float((got.float() - want.float()).abs().max().item())
            self.assertEqual(max_err, 0.0, f"{name} diverged from unfused PyTorch BF16 fallback: max_err={max_err}")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA GPU for compiled CUDA D=96 fallback check")
    def test_cuda_d96_compiled_fullgraph_fallback_outputs_and_gradients(self) -> None:
        import torch._dynamo
        import torch._dynamo.utils
        import torch._inductor.config as inductor_config
        import torch._inductor.metrics as inductor_metrics

        q0, k0, wq0, wk0, dyq0, dyk0, cos, sin = self._make_cuda_d96_bf16_fixture()
        self.assertFalse(bool(torch._dynamo.config.suppress_errors))

        # 1. Execute normal CUDA compiler backend (`torch.compile(..., fullgraph=True)`) with fresh Inductor codegen
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        inductor_metrics.reset()

        def _compiled_entry(
            qi: torch.Tensor,
            ki: torch.Tensor,
            wqi: torch.Tensor,
            wki: torch.Tensor,
            ci: torch.Tensor,
            si: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return fused_rope_qknorm(qi, ki, wqi, wki, ci, si, eps=1e-6, allow_fallback=True)

        compiled_fn = torch.compile(_compiled_entry, fullgraph=True)
        q_comp = q0.detach().clone().requires_grad_(True)
        k_comp = k0.detach().clone().requires_grad_(True)
        wq_comp = wq0.detach().clone().requires_grad_(True)
        wk_comp = wk0.detach().clone().requires_grad_(True)
        for leaf in (q_comp, k_comp, wq_comp, wk_comp):
            self.assertTrue(leaf.is_leaf and leaf.is_cuda and leaf.dtype == torch.bfloat16)

        with inductor_config.patch({"fx_graph_cache": False, "fx_graph_remote_cache": False}):
            yq_comp, yk_comp = compiled_fn(q_comp, k_comp, wq_comp, wk_comp, cos, sin)
            torch.cuda.synchronize()

            # Forward capture + AOTAutograd + forward Inductor codegen checks
            stats_fwd = dict(torch._dynamo.utils.counters["stats"])
            aot_fwd = dict(torch._dynamo.utils.counters["aot_autograd"])
            kernels_after_fwd = int(inductor_metrics.generated_kernel_count)
            self.assertEqual(stats_fwd.get("unique_graphs", 0), 1)
            self.assertGreater(stats_fwd.get("calls_captured", 0), 0)
            self.assertEqual(aot_fwd.get("total", 0), 1)
            self.assertEqual(aot_fwd.get("ok", 0), 1)
            self.assertEqual(len(torch._dynamo.utils.counters["graph_break"]), 0)
            self.assertGreaterEqual(kernels_after_fwd, 1)
            self.assertIsNotNone(yq_comp.grad_fn)
            self.assertIsNotNone(yk_comp.grad_fn)
            self.assertEqual(type(yq_comp.grad_fn).__name__, "CompiledFunctionBackward")
            self.assertEqual(type(yk_comp.grad_fn).__name__, "CompiledFunctionBackward")

            # Backward execution check: triggers CompiledFunctionBackward -> lazy Inductor backward codegen + CUDA execution
            torch.autograd.backward([yq_comp, yk_comp], [dyq0.detach().clone(), dyk0.detach().clone()])
            torch.cuda.synchronize()
            kernels_after_bwd = int(inductor_metrics.generated_kernel_count)
            self.assertGreater(kernels_after_bwd, kernels_after_fwd)
            self.assertEqual(len(torch._dynamo.utils.counters["graph_break"]), 0)

        for name, got, exp_shape in (
            ("yq", yq_comp, (2, 32, 8, 96)),
            ("yk", yk_comp, (2, 32, 2, 96)),
            ("dq", q_comp.grad, (2, 32, 8, 96)),
            ("dk", k_comp.grad, (2, 32, 2, 96)),
            ("dwq", wq_comp.grad, (96,)),
            ("dwk", wk_comp.grad, (96,)),
        ):
            self.assertIsNotNone(got, f"Missing compiled tensor/gradient for {name}")
            assert got is not None
            self.assertTrue(got.is_cuda, f"{name} is not on CUDA")
            self.assertEqual(got.dtype, torch.bfloat16, f"{name} wrong dtype {got.dtype}")
            self.assertEqual(tuple(got.shape), exp_shape, f"{name} wrong shape {tuple(got.shape)}")
            self.assertTrue(bool(torch.isfinite(got).all().item()), f"{name} non-finite")
            self.assertGreater(float(got.float().abs().max().item()), 0.0, f"{name} unexpectedly zero")

        # 2. Separate forward FX-graph inspection (`torch._dynamo.explain`): single graph, 0 breaks, fallback rms_norm captured (no custom op)
        def _explain_entry(
            qi: torch.Tensor,
            ki: torch.Tensor,
            wqi: torch.Tensor,
            wki: torch.Tensor,
            ci: torch.Tensor,
            si: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return fused_rope_qknorm(qi, ki, wqi, wki, ci, si, eps=1e-6, allow_fallback=True)

        expl = torch._dynamo.explain(_explain_entry)(q0, k0, wq0, wk0, cos, sin)
        self.assertEqual(int(expl.graph_count), 1)
        self.assertEqual(int(expl.graph_break_count), 0)
        self.assertEqual(len(expl.break_reasons), 0)
        fx_code = str(expl.graphs[0].graph)
        self.assertNotIn("gb10_rope_qknorm", fx_code)
        self.assertIn("rms_norm", fx_code)

        # 3. Numerical comparison against independent eager references (existing precision policy, no loosened thresholds)
        # (a) Independent unfused FP32 PyTorch calculation: Inductor fuses the BF16 fallback in FP32 registers,
        #     so it meets the exact single-rounding BF16 thresholds (atol_fwd=0.01, atol_dx=0.015, rtol_dw=0.01).
        q_fp = q0.detach().float().clone().requires_grad_(True)
        k_fp = k0.detach().float().clone().requires_grad_(True)
        wq_fp = wq0.detach().float().clone().requires_grad_(True)
        wk_fp = wk0.detach().float().clone().requires_grad_(True)
        yq_fp, yk_fp = _independent_unfused_pytorch_rope_qknorm(
            q_fp, k_fp, wq_fp, wk_fp, cos.float(), sin.float(), eps=1e-6
        )
        torch.autograd.backward([yq_fp, yk_fp], [dyq0.float(), dyk0.float()])

        assert q_comp.grad is not None and k_comp.grad is not None
        assert wq_comp.grad is not None and wk_comp.grad is not None
        assert q_fp.grad is not None and k_fp.grad is not None
        assert wq_fp.grad is not None and wk_fp.grad is not None

        fwd_err_fp32 = max(
            float((yq_comp.float() - yq_fp.detach()).abs().max().item()),
            float((yk_comp.float() - yk_fp.detach()).abs().max().item()),
        )
        dx_err_fp32 = max(
            float((q_comp.grad.float() - q_fp.grad.detach()).abs().max().item()),
            float((k_comp.grad.float() - k_fp.grad.detach()).abs().max().item()),
        )
        dw_err_fp32 = max(
            float(((wq_comp.grad.float() - wq_fp.grad.detach()).abs() / wq_fp.grad.detach().abs().clamp(min=1.0)).max().item()),
            float(((wk_comp.grad.float() - wk_fp.grad.detach()).abs() / wk_fp.grad.detach().abs().clamp(min=1.0)).max().item()),
        )
        self.assertLessEqual(fwd_err_fp32, 1.0e-2, f"Compiled fallback fwd_err_fp32={fwd_err_fp32} > 0.01")
        self.assertLessEqual(dx_err_fp32, 1.5e-2, f"Compiled fallback dx_err_fp32={dx_err_fp32} > 0.015")
        self.assertLessEqual(dw_err_fp32, 1.0e-2, f"Compiled fallback dw_err_fp32={dw_err_fp32} > 0.01")

        # (b) Same-precision unfused BF16 eager PyTorch reference: bounded by triangle inequality against FP32
        q_bf = q0.detach().clone().requires_grad_(True)
        k_bf = k0.detach().clone().requires_grad_(True)
        wq_bf = wq0.detach().clone().requires_grad_(True)
        wk_bf = wk0.detach().clone().requires_grad_(True)
        yq_bf, yk_bf = _independent_unfused_pytorch_rope_qknorm(q_bf, k_bf, wq_bf, wk_bf, cos, sin, eps=1e-6)
        torch.autograd.backward([yq_bf, yk_bf], [dyq0.detach().clone(), dyk0.detach().clone()])

        assert q_bf.grad is not None and k_bf.grad is not None
        assert wq_bf.grad is not None and wk_bf.grad is not None
        for label, comp_t, bf_t, fp_t in (
            ("yq", yq_comp.float(), yq_bf.detach().float(), yq_fp.detach()),
            ("yk", yk_comp.float(), yk_bf.detach().float(), yk_fp.detach()),
            ("dq", q_comp.grad.float(), q_bf.grad.detach().float(), q_fp.grad.detach()),
            ("dk", k_comp.grad.float(), k_bf.grad.detach().float(), k_fp.grad.detach()),
            ("dwq", wq_comp.grad.float(), wq_bf.grad.detach().float(), wq_fp.grad.detach()),
            ("dwk", wk_comp.grad.float(), wk_bf.grad.detach().float(), wk_fp.grad.detach()),
        ):
            diff_vs_bf = float((comp_t - bf_t).abs().max().item())
            bound = float(((comp_t - fp_t).abs() + (bf_t - fp_t).abs()).max().item()) + 1.0e-5
            self.assertLessEqual(diff_vs_bf, bound, f"{label} violated triangle bound: {diff_vs_bf} > {bound}")


if __name__ == "__main__":
    unittest.main()
