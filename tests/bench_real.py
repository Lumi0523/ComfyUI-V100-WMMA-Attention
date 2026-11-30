"""Real-shape baseline: BH=56, contiguous vs ComfyUI's strided QKV layout."""
import math
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wmma_kernel  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

DEV, HD = "cuda:0", 128


def timeit(fn, iters=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def run(H, N, strided):
    inner = H * HD
    scale = 1.0 / math.sqrt(HD)
    flops = 4.0 * H * N * N * HD
    if strided:
        qkv = torch.randn(1, N, 3 * inner, device=DEV, dtype=torch.float16)
        q, k, v = qkv.split(inner, dim=-1)
        q4 = q.view(1, N, H, HD).transpose(1, 2)
        k4 = k.view(1, N, H, HD).transpose(1, 2)
        v4 = v.view(1, N, H, HD).transpose(1, 2)
    else:
        q4 = torch.randn(1, H, N, HD, device=DEV, dtype=torch.float16)
        k4 = torch.randn_like(q4)
        v4 = torch.randn_like(q4)
    out = torch.empty(1, N, inner, device=DEV, dtype=torch.float16)

    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        t_mem = timeit(lambda: torch.nn.functional.scaled_dot_product_attention(q4, k4, v4))
    t_w = timeit(lambda: wmma_kernel.launch_strided(q4, k4, v4, out, H, scale, 1))
    tag = "非连续(真实)" if strided else "连续      "
    print("H=%2d N=%6d %s | mem-eff %8.2fms %5.1fTF | WMMA %8.2fms %5.1fTF | %.2fx"
          % (H, N, tag, t_mem, flops / t_mem / 1e9, t_w, flops / t_w / 1e9, t_mem / t_w))
    del q4, k4, v4, out
    if strided:
        del qkv, q, k, v
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print(torch.cuda.get_device_name(0))
    for N in (44352, 55685, 74008):
        run(56, N, False)
        run(56, N, True)
