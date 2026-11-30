"""Correctness + performance for the V100 WMMA attention kernel.

Run with ComfyUI's python:
    & C:\\Users\\Administrator\\comfyui\\Scripts\\python.exe tests\\test_kernel.py
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wmma_kernel  # noqa: E402

DEV = "cuda:0"
HD = 128


def ref(q4, k4, v4, scale):
    q = q4.float()
    k = k4.float()
    v = v4.float()
    s = torch.matmul(q, k.transpose(-1, -2)) * scale
    p = torch.softmax(s, dim=-1)
    return torch.matmul(p, v)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9)).item()


def check_layout():
    lib = wmma_kernel.load()
    assert lib is not None, wmma_kernel.load_error()
    out = torch.zeros(32 * 8, dtype=torch.float32, device=DEV)
    rc = lib.probe_launch(out.data_ptr(), torch.cuda.current_stream().cuda_stream)
    assert rc == 0, rc
    torch.cuda.synchronize()
    got = out.view(32, 8).cpu()
    bad = 0
    for lane in range(32):
        for i in range(8):
            r = (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4 + ((i >> 1) & 1) * 2
            c = ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8 + (i & 1) + ((i >> 2) & 1) * 4
            if abs(got[lane, i].item() - (100 * r + c)) > 1e-3:
                bad += 1
    print("布局校验：%s（%d/256 不符）" % ("通过" if bad == 0 else "失败", bad))
    return bad == 0


def check_contiguous(variant=1):
    print("\n--- 连续布局正确性 v%d ---" % variant)
    ok = True
    for BH, N in [(2, 256), (3, 1000), (2, 4096), (2, 5000)]:
        torch.manual_seed(0)
        q = torch.randn(BH, N, HD, device=DEV, dtype=torch.float16)
        k = torch.randn(BH, N, HD, device=DEV, dtype=torch.float16)
        v = torch.randn(BH, N, HD, device=DEV, dtype=torch.float16)
        o = torch.empty_like(q)
        scale = 1.0 / math.sqrt(HD)
        rc = wmma_kernel.launch_contiguous(q, k, v, o, BH, N, scale, variant)
        torch.cuda.synchronize()
        r = rel(o.view(1, BH, N, HD), ref(q.view(1, BH, N, HD), k.view(1, BH, N, HD), v.view(1, BH, N, HD), scale))
        good = rc == 0 and r < 2e-3 and torch.isfinite(o).all().item()
        ok &= good
        print("  BH=%d N=%-6d rc=%d rel=%.2e %s" % (BH, N, rc, r, "OK" if good else "FAIL"))
    return ok


def check_strided(variant=1):
    """Reproduce ComfyUI's real memory layout: one fused QKV buffer, sliced and
    transposed, so Q/K/V are non-contiguous. The kernel must read them in place
    and write the output already fused as [B, N, H*D]."""
    print("\n--- 非连续（ComfyUI 真实布局）正确性 v%d ---" % variant)
    ok = True
    for B, H, N in [(1, 4, 512), (1, 8, 1000), (2, 4, 2048), (1, 8, 5000)]:
        torch.manual_seed(1)
        inner = H * HD
        qkv = torch.randn(B, N, 3 * inner, device=DEV, dtype=torch.float16)
        q, k, v = qkv.split(inner, dim=-1)
        q4 = q.view(B, N, H, HD).transpose(1, 2)
        k4 = k.view(B, N, H, HD).transpose(1, 2)
        v4 = v.view(B, N, H, HD).transpose(1, 2)
        assert not q4.is_contiguous()
        out = torch.empty(B, N, inner, device=DEV, dtype=torch.float16)
        scale = 1.0 / math.sqrt(HD)
        rc = wmma_kernel.launch_strided(q4, k4, v4, out, H, scale, variant)
        torch.cuda.synchronize()
        r = rel(out.view(B, N, H, HD).transpose(1, 2), ref(q4, k4, v4, scale))
        good = rc == 0 and r < 2e-3 and torch.isfinite(out).all().item()
        ok &= good
        print("  B=%d H=%d N=%-6d rc=%d rel=%.2e %s" % (B, H, N, rc, r, "OK" if good else "FAIL"))
    return ok


def bench(variant=1):
    print("\n--- 性能：mem-efficient vs WMMA v%d ---" % variant)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    for BH, N in [(8, 8192), (8, 32768), (8, 55685), (56, 74008)]:
        torch.manual_seed(2)
        q = torch.randn(1, BH, N, HD, device=DEV, dtype=torch.float16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        o = torch.empty_like(q)
        scale = 1.0 / math.sqrt(HD)
        flops = 4.0 * BH * N * N * HD

        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            for _ in range(2):
                torch.nn.functional.scaled_dot_product_attention(q, k, v)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            for _ in range(5):
                torch.nn.functional.scaled_dot_product_attention(q, k, v)
            e1.record()
            torch.cuda.synchronize()
            t_ref = e0.elapsed_time(e1) / 5

        for _ in range(2):
            wmma_kernel.launch_contiguous(q, k, v, o, BH, N, scale, variant)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(5):
            wmma_kernel.launch_contiguous(q, k, v, o, BH, N, scale, variant)
        e1.record()
        torch.cuda.synchronize()
        t_w = e0.elapsed_time(e1) / 5

        print("  BH=%2d N=%6d | mem-eff %8.2fms %5.1fTF | WMMA %8.2fms %5.1fTF | %.2fx"
              % (BH, N, t_ref, flops / t_ref / 1e9, t_w, flops / t_w / 1e9, t_ref / t_w))
        del q, k, v, o
        torch.cuda.empty_cache()


if __name__ == "__main__":
    print("设备:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    print("shared memory:", wmma_kernel.load().attn_smem_bytes(), "bytes")
    a = check_layout()
    b = check_contiguous(1)
    c = check_strided(1)
    d = check_strided(2)
    if a and b and c and d:
        bench(1)
    else:
        print("\n有正确性用例未通过，跳过性能测试")
