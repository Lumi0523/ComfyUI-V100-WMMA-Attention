"""Integration check: does the patch actually reach the model's attention?

Loads comfy's attention module and the MiniMax H3 model module the same way
ComfyUI does, then imports this custom node and verifies that the reference
held by comfy.ldm.minimax.model was rewritten, and that a real-shaped call
goes through the kernel and matches the original implementation.

    & C:\\Users\\Administrator\\comfyui\\Scripts\\python.exe tests\\test_integration.py
"""
import importlib.util
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
COMFY = os.path.abspath(os.path.join(ROOT, "..", ".."))
sys.path.insert(0, COMFY)

import torch  # noqa: E402


def load_plugin():
    spec = importlib.util.spec_from_file_location(
        "ComfyUI_V100_WMMA_Attention", os.path.join(ROOT, "__init__.py"),
        submodule_search_locations=[ROOT])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    import comfy.ldm.modules.attention as am
    import comfy.ldm.minimax.model as mm

    before = am.optimized_attention
    held_by_model = mm.optimized_attention
    print("挂载前 minimax 与 attention 指向同一对象:", held_by_model is before)

    plug = load_plugin()
    after = am.optimized_attention
    print("挂载后 attention 模块已替换:", after is not before)
    print("挂载后 minimax 本地引用已替换:", mm.optimized_attention is after)
    print("带 _wmma_attention 标记:", getattr(mm.optimized_attention, "_wmma_attention", False))
    print()
    print(plug.status())
    print()

    dev = "cuda:0"
    H, D = 56, 128
    for N in (4096, 55685):
        inner = H * D
        torch.manual_seed(3)
        qkv = torch.randn(1, N, 3 * inner, device=dev, dtype=torch.float16)
        q, k, v = qkv.split(inner, dim=-1)
        q4 = q.view(1, N, H, D).transpose(1, 2)
        k4 = k.view(1, N, H, D).transpose(1, 2)
        v4 = v.view(1, N, H, D).transpose(1, 2)

        out_new = mm.optimized_attention(q4, k4, v4, H, mask=None, skip_reshape=True)
        out_old = before(q4, k4, v4, H, mask=None, skip_reshape=True)
        torch.cuda.synchronize()
        r = ((out_new.float() - out_old.float()).norm()
             / out_old.float().norm().clamp_min(1e-9)).item()
        print("N=%-6d 形状 %s vs %s  rel=%.2e  %s"
              % (N, tuple(out_new.shape), tuple(out_old.shape), r,
                 "OK" if r < 2e-3 else "FAIL"))
        del qkv, q, k, v, q4, k4, v4, out_new, out_old
        torch.cuda.empty_cache()

    # unsupported shapes must fall back, not crash
    q = torch.randn(1, 8, 3000, 64, device=dev, dtype=torch.float16)
    o = mm.optimized_attention(q, q, q, 8, mask=None, skip_reshape=True)
    print("head_dim=64 回退:", tuple(o.shape))
    m = torch.zeros(1, 1, 3000, 3000, device=dev, dtype=torch.float16)
    q = torch.randn(1, 8, 3000, 128, device=dev, dtype=torch.float16)
    o = mm.optimized_attention(q, q, q, 8, mask=m, skip_reshape=True)
    print("带 mask 回退:", tuple(o.shape))
    q = torch.randn(1, 8, 512, 128, device=dev, dtype=torch.float16)
    o = mm.optimized_attention(q, q, q, 8, mask=None, skip_reshape=True)
    print("短序列回退:", tuple(o.shape))
    print()
    print(plug.status())


if __name__ == "__main__":
    main()
