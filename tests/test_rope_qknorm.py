"""CPU and CUDA unit tests for `gb10_rope_qknorm` (compatible with both `unittest` and `pytest`)."""
from __future__ import annotations

import unittest
import torch

from gb10_rope_qknorm import (
    HAS_TRITON_OP,
    build_rope_cache,
    eager_rope_qknorm,
    fp32_reference_rope_qknorm,
    fused_rope_qknorm,
    is_triton_k1_supported,
)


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
        torch.manual_seed(0)
        q0 = torch.randn((2, 32, 8, 96), dtype=torch.bfloat16)
        k0 = torch.randn((2, 32, 2, 96), dtype=torch.bfloat16)
        wq0 = torch.ones((96,), dtype=torch.bfloat16)
        wk0 = torch.ones((96,), dtype=torch.bfloat16)
        dyq0 = torch.randn((2, 32, 8, 96), dtype=torch.bfloat16)
        dyk0 = torch.randn((2, 32, 2, 96), dtype=torch.bfloat16)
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

        # Unsupported D=96 fallback vs strict mode
        q96 = torch.randn((2, 32, 8, 96), device=dev, dtype=torch.bfloat16)
        k96 = torch.randn((2, 32, 2, 96), device=dev, dtype=torch.bfloat16)
        w96 = torch.ones((96,), device=dev, dtype=torch.bfloat16)
        c96, s96 = build_rope_cache(32, 96, device=dev, dtype=torch.bfloat16)
        self.assertFalse(is_triton_k1_supported(q96, k96, w96, w96, c96, s96))
        with self.assertRaisesRegex(RuntimeError, "allow_fallback=False"):
            fused_rope_qknorm(q96, k96, w96, w96, c96, s96, allow_fallback=False)
        yq_fb, _ = fused_rope_qknorm(q96, k96, w96, w96, c96, s96, allow_fallback=True)
        yq_ref, _ = eager_rope_qknorm(q96, k96, w96, w96, c96, s96)
        self.assertTrue(torch.allclose(yq_fb, yq_ref))


if __name__ == "__main__":
    unittest.main()
