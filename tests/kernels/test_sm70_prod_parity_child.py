# SPDX-License-Identifier: Apache-2.0
"""Child-process harness for test_sm70_prod_parity.py.

Loads ONE library (either the tree's vllm with the vendored _sm70_prod_C
fragment, or the 1Cat prebuilt _C via torch.ops.load_library) and runs the
same deterministic cases, dumping JSON to disk. Kept separate so the parent
test module's module-level `import torch` + capability skip never runs
against the wrong library.
"""

def block_fp8(w: torch.Tensor):
    n, k = w.shape
    wf = w.float().reshape(n // 128, 128, k // 128, 128)
    s = wf.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0
    q = (wf / s[:, None, :, None]).clamp(-448, 448).reshape(n, k)
    return q.to(torch.float8_e4m3fn), s.float()


def tm_layer(ops, n: int, k: int, seed: int):
    torch.manual_seed(seed)
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
    q, s = block_fp8(w)
    packed = ops.fp8_sm70_prepare(q.contiguous(), s.contiguous(), 128, False)
    return SimpleNamespace(
        weight=packed[0],
        weight_scale_inv=packed[1],
        meta=packed[2],
        k_ld=int(packed[2][0].item()),
        q_ld=int(packed[2][1].item()),
        n=n,
        k=k,
    )


def fp8_gemm_case(ops, which: str, seed: int, m: int) -> dict:
    n, k = (2 * 17408, 5120) if which == "gate_up" else (5120, 17408)
    lay = tm_layer(ops, n, k, seed)
    torch.manual_seed(seed + 1)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    out = torch.empty(m, n, device="cuda", dtype=torch.float16)
    ops.fp8_gemm_sm70_out(
        out, x, lay.weight, lay.weight_scale_inv, 128, lay.k_ld, lay.q_ld, False
    )
    return {
        "k_ld": lay.k_ld,
        "q_ld": lay.q_ld,
        "out": out.cpu(),
        "packed_w": lay.weight.cpu(),
    }


def f16_gemm_case(ops, seed: int, m: int) -> dict:
    n, k = 5120, 5120
    torch.manual_seed(seed)
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
    prepared = ops.sm70_f16_prepare(w)
    tw, k_ld = prepared[0], int(prepared[1][0].item())
    torch.manual_seed(seed + 1)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    out = torch.empty(m, n, device="cuda", dtype=torch.float16)
    ops.sm70_f16_gemm_out(out, x, tw, k_ld, False)
    return {"k_ld": k_ld, "out": out.cpu()}


