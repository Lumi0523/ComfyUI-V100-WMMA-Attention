"""ComfyUI-V100-WMMA-Attention

Hand-written CUDA WMMA FlashAttention-2 forward for Tesla V100 (sm_70).
Replaces ComfyUI's attention entry point with a kernel that runs ~1.8x faster
than PyTorch's mem-efficient SDPA on long video sequences, and falls back to
the original implementation whenever the shape is not supported.

Copyright (C) 2026  GPL-3.0-or-later.  See LICENSE.

Environment switches
--------------------
  WMMA_ATTN          1 (default) / 0        master switch
  WMMA_ATTN_VARIANT  1 (default) / 2        kernel variant
  WMMA_ATTN_MIN_N    2048 (default)         below this, keep the original path
  WMMA_ATTN_STATS    0 (default) / 1        CUDA-event timing + periodic report
  WMMA_ATTN_REPORT   200 (default)          report every N accelerated calls
"""
import logging
import math
import os
import sys

import torch

try:
    from . import wmma_kernel
except ImportError:  # loaded as a plain module rather than a package
    import importlib.util as _ilu
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wmma_kernel.py")
    _spec = _ilu.spec_from_file_location("wmma_kernel", _p)
    wmma_kernel = _ilu.module_from_spec(_spec)
    sys.modules["wmma_kernel"] = wmma_kernel
    _spec.loader.exec_module(wmma_kernel)

log = logging.getLogger("wmma_attn")

ENABLED = os.environ.get("WMMA_ATTN", "1") != "0"
VARIANT = 2 if os.environ.get("WMMA_ATTN_VARIANT", "1") == "2" else 1
MIN_N = int(os.environ.get("WMMA_ATTN_MIN_N", "2048"))
STATS = os.environ.get("WMMA_ATTN_STATS", "0") == "1"
REPORT_EVERY = max(1, int(os.environ.get("WMMA_ATTN_REPORT", "200")))

_ORIG = None            # the attention entry we replaced (also our fallback)
_ORIG_FOR_DEVICE = None
_INSTALLED = False
_DEAD = False           # permanently disabled after repeated kernel failures

_stat = {
    "calls": 0, "fallback": 0, "errors": 0, "tokens": 0,
    "reasons": {}, "events": [], "ms": 0.0, "flops": 0.0, "since": 0,
    "logged_fb": 0, "logged_hit": 0, "patched": 0,
}
_dev_ok = {}


def _reason(why):
    _stat["fallback"] += 1
    _stat["reasons"][why] = _stat["reasons"].get(why, 0) + 1


def _usable_device(t):
    if t.device.type != "cuda":
        return False
    idx = t.device.index
    if idx is None:
        idx = torch.cuda.current_device()
    if idx not in _dev_ok:
        try:
            _dev_ok[idx] = (torch.cuda.get_device_capability(idx) == (7, 0)
                            and wmma_kernel.device_ok(idx))
        except Exception:
            _dev_ok[idx] = False
    return _dev_ok[idx]


def _aligned(t):
    """float4 loads need 16B alignment on the base pointer and on every stride."""
    if t.data_ptr() % 16:
        return False
    for s in t.stride()[:-1]:
        if s % 8:
            return False
    return t.stride()[-1] == 1


def _attention(q, k, v, heads, mask=None, attn_precision=None,
               skip_reshape=False, skip_output_reshape=False, **kwargs):
    """Drop-in replacement for comfy.ldm.modules.attention.optimized_attention.

    Receives plain tensors (wrap_attn already unwrapped AttentionTensorContainer
    and honoured preferred_attention / optimized_attention_override).
    """
    global _DEAD

    def fallback(why):
        _reason(why)
        if _stat["logged_fb"] < 3:
            _stat["logged_fb"] += 1
            log.warning("[WMMA] 回退(%s) q.shape=%s dtype=%s stride=%s ptr%%16=%d",
                        why, tuple(q.shape), q.dtype, q.stride(), q.data_ptr() % 16)
        return _ORIG(q, k, v, heads, mask=mask, attn_precision=attn_precision,
                     skip_reshape=skip_reshape,
                     skip_output_reshape=skip_output_reshape, **kwargs)

    if _DEAD or not ENABLED:
        return fallback("disabled")
    if mask is not None:
        return fallback("mask")
    if kwargs.get("is_causal", False) or kwargs.get("enable_gqa", False):
        return fallback("causal/gqa")
    if q.dtype != torch.float16 or k.dtype != torch.float16 or v.dtype != torch.float16:
        return fallback("dtype")
    if not _usable_device(q):
        return fallback("device")

    try:
        if skip_reshape:
            if q.ndim != 4:
                return fallback("ndim")
            b, h, n, d = q.shape
            q4, k4, v4 = q, k, v
        else:
            if q.ndim != 3:
                return fallback("ndim")
            b, n, hd = q.shape
            d = hd // heads
            q4 = q.view(b, n, heads, d).transpose(1, 2)
            k4 = k.view(b, n, heads, d).transpose(1, 2)
            v4 = v.view(b, n, heads, d).transpose(1, 2)
    except Exception:
        return fallback("reshape")

    if d != wmma_kernel.HEAD_DIM:
        return fallback("head_dim")
    if k4.shape[1] != q4.shape[1] or v4.shape[1] != q4.shape[1]:
        return fallback("gqa")
    if k4.shape[2] != n or v4.shape[2] != n:
        return fallback("cross")
    if k4.shape[0] != b or v4.shape[0] != b:
        return fallback("batch")
    if n < MIN_N:
        return fallback("short")
    if not (_aligned(q4) and _aligned(k4) and _aligned(v4)):
        return fallback("align")
    if k4.device != q4.device or v4.device != q4.device:
        return fallback("device")

    scale = kwargs.get("scale", None)
    if scale is None:
        scale = 1.0 / math.sqrt(d)

    try:
        out = torch.empty((b, n, heads * d), dtype=q.dtype, device=q.device)
    except torch.cuda.OutOfMemoryError:
        return fallback("oom")

    ev0 = ev1 = None
    if STATS:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()

    rc = wmma_kernel.launch_strided(q4, k4, v4, out, q4.shape[1], scale, VARIANT)

    if STATS:
        ev1.record()
        _stat["events"].append((ev0, ev1))

    if rc != 0:
        _stat["errors"] += 1
        if _stat["errors"] >= 3:
            _DEAD = True
            log.error("[WMMA] 内核连续失败（rc=%d），已永久回退到原注意力", rc)
        else:
            log.warning("[WMMA] 内核返回 rc=%d，本次回退", rc)
        return fallback("kernel_rc")

    _stat["calls"] += 1
    _stat["tokens"] += n
    _stat["flops"] += 4.0 * b * q4.shape[1] * n * n * d
    if _stat["logged_hit"] < 3:
        _stat["logged_hit"] += 1
        log.warning("[WMMA] 命中内核 B=%d H=%d N=%d D=%d stride=%s",
                    b, q4.shape[1], n, d, q4.stride())
    if STATS:
        _stat["since"] += 1
        if _stat["since"] >= REPORT_EVERY:
            _report()

    if skip_output_reshape:
        return out.view(b, n, heads, d).transpose(1, 2)
    return out


def _report():
    if not _stat["events"]:
        return
    torch.cuda.synchronize()
    ms = sum(a.elapsed_time(b) for a, b in _stat["events"])
    _stat["ms"] += ms
    n = _stat["since"]
    tf = _stat["flops"] / 1e12
    total_s = _stat["ms"] / 1000.0
    log.warning("[WMMA] 最近 %d 次注意力 %.1f ms | 累计 %.2f s，平均 %.1f TFLOPS",
                n, ms, total_s, (tf / total_s) if total_s > 0 else 0.0)
    _stat["events"].clear()
    _stat["since"] = 0


def status():
    lines = [
        "ComfyUI-V100-WMMA-Attention",
        "  已安装        : %s" % _INSTALLED,
        "  开关          : %s" % ("开" if ENABLED and not _DEAD else "关"),
        "  内核变体      : v%d" % VARIANT,
        "  最小序列长度  : %d" % MIN_N,
        "  DLL           : %s" % wmma_kernel.DLL_PATH,
        "  DLL 状态      : %s" % ("已加载" if wmma_kernel.load() else wmma_kernel.load_error()),
        "  加速调用      : %d" % _stat["calls"],
        "  回退调用      : %d" % _stat["fallback"],
        "  内核错误      : %d" % _stat["errors"],
    ]
    if _stat["reasons"]:
        lines.append("  回退原因      : " + ", ".join(
            "%s=%d" % kv for kv in sorted(_stat["reasons"].items(), key=lambda x: -x[1])))
    if _stat["ms"] > 0:
        lines.append("  内核累计耗时  : %.2f s（%.1f TFLOPS）"
                     % (_stat["ms"] / 1000.0, _stat["flops"] / 1e12 / (_stat["ms"] / 1000.0)))
    return "\n".join(lines)


def _patch_refs(new_func, new_for_device):
    """Many files do `from ...attention import optimized_attention`, so replacing
    the module attribute alone is not enough - every already-imported module
    holding the old object has to be rewritten too.

    This MUST scan every module, not just `comfy.*`: custom nodes bind their own
    reference at import time (e.g. KJNodes' minimax_attn_lowmem_forward), and
    missing those silently leaves the whole model on the original path.
    Our own module is skipped, otherwise _ORIG would be overwritten and the
    fallback would recurse into itself."""
    skip = {__name__, wmma_kernel.__name__}
    n = 0
    for name, mod in list(sys.modules.items()):
        if mod is None or name in skip:
            continue
        try:
            for attr, val in list(vars(mod).items()):
                if val is _ORIG:
                    setattr(mod, attr, new_func)
                    n += 1
                elif _ORIG_FOR_DEVICE is not None and val is _ORIG_FOR_DEVICE:
                    setattr(mod, attr, new_for_device)
                    n += 1
        except Exception:
            continue
    return n


_last_module_count = [0]


def _install():
    global _ORIG, _ORIG_FOR_DEVICE, _INSTALLED
    if _INSTALLED:
        return
    import comfy.ldm.modules.attention as am

    if wmma_kernel.load() is None:
        log.warning("[WMMA] %s —— 插件未生效，注意力保持原样。", wmma_kernel.load_error())
        log.warning("[WMMA] 编译命令： pwsh -File \"%s\\build.ps1\"",
                    os.path.dirname(os.path.abspath(__file__)))
        return

    _ORIG = am.optimized_attention
    _ORIG_FOR_DEVICE = am.optimized_attention_for_device
    new_func = am.wrap_attn(_attention)
    new_func._wmma_attention = True

    def for_device(device, mask=False, small_input=False):
        # late-imported model modules bind the old object at import time; rescan
        # whenever new modules showed up since the last pass
        if len(sys.modules) != _last_module_count[0]:
            _last_module_count[0] = len(sys.modules)
            _patch_refs(new_func, for_device)
        f = _ORIG_FOR_DEVICE(device, mask, small_input)
        return new_func if f is _ORIG else f

    n = _patch_refs(new_func, for_device)
    _stat["patched"] = n
    _last_module_count[0] = len(sys.modules)

    try:
        am.register_attention_function("wmma_v100", new_func)
    except Exception:
        pass

    _INSTALLED = True
    log.warning("[WMMA] V100 手写 WMMA 注意力已挂载：v%d，替换 %d 处引用，最小 N=%d%s",
                VARIANT, n, MIN_N, "，统计已开" if STATS else "")


class WMMAAttentionStatus:
    """Tiny read-only node so the graph can show whether the kernel is live."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "run"
    CATEGORY = "utils/v100"
    OUTPUT_NODE = True

    def run(self):
        s = status()
        print(s)
        return (s,)


NODE_CLASS_MAPPINGS = {"WMMAAttentionStatus": WMMAAttentionStatus}
NODE_DISPLAY_NAME_MAPPINGS = {"WMMAAttentionStatus": "V100 WMMA 注意力状态"}

try:
    _install()
except Exception as e:  # never break ComfyUI startup
    log.warning("[WMMA] 挂载失败，注意力保持原样：%s", e)


def _add_route():
    """GET /wmma_attn/status - read the counters from a running server without
    having to put a node in the graph."""
    from server import PromptServer
    from aiohttp import web

    @PromptServer.instance.routes.get("/wmma_attn/status")
    async def _status_route(request):
        return web.json_response({
            "installed": _INSTALLED, "enabled": ENABLED and not _DEAD,
            "variant": VARIANT, "min_n": MIN_N, "patched_refs": _stat["patched"],
            "calls": _stat["calls"], "fallback": _stat["fallback"],
            "errors": _stat["errors"], "reasons": _stat["reasons"],
            "kernel_seconds": _stat["ms"] / 1000.0,
            "tflops": (_stat["flops"] / 1e12 / (_stat["ms"] / 1000.0)) if _stat["ms"] else 0.0,
            "text": status(),
        })


try:
    _add_route()
except Exception:
    pass
