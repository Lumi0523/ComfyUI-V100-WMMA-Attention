"""ctypes binding for attn_wmma.dll (hand-written Volta WMMA attention).

Kept separate from the ComfyUI patch so the tests can import it on their own.
No torch.utils.cpp_extension involved: rebuilding the kernel only needs
`build.ps1`, never a Python restart.
"""
import ctypes
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DLL_NAME = "attn_wmma.dll" if sys.platform == "win32" else "attn_wmma.so"
DLL_PATH = os.path.join(HERE, DLL_NAME)

HEAD_DIM = 128

_lib = None
_load_error = None


def load():
    """Load the DLL once. Returns the handle or None (with _load_error set)."""
    global _lib, _load_error
    if _lib is not None:
        return _lib
    if _load_error is not None:
        return None
    if not os.path.isfile(DLL_PATH):
        _load_error = "未找到 %s，请先运行 build.ps1" % DLL_PATH
        return None
    try:
        lib = ctypes.CDLL(DLL_PATH)
    except OSError as e:
        _load_error = "加载 DLL 失败：%s" % e
        return None

    lib.attn_smem_bytes.restype = ctypes.c_int
    lib.attn_smem_bytes.argtypes = []
    lib.attn_head_dim.restype = ctypes.c_int
    lib.attn_head_dim.argtypes = []
    lib.attn_device_ok.restype = ctypes.c_int
    lib.attn_device_ok.argtypes = [ctypes.c_int]

    lib.attn_launch_strided.restype = ctypes.c_int
    lib.attn_launch_strided.argtypes = (
        [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_longlong] * 12
        + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
    )
    lib.attn_launch.restype = ctypes.c_int
    lib.attn_launch.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
                                + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p])
    lib.probe_launch.restype = ctypes.c_int
    lib.probe_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

    if lib.attn_head_dim() != HEAD_DIM:
        _load_error = "DLL head_dim=%d，与绑定不符" % lib.attn_head_dim()
        return None
    _lib = lib
    return _lib


def load_error():
    return _load_error


def device_ok(dev_index):
    lib = load()
    if lib is None:
        return False
    return lib.attn_device_ok(int(dev_index)) == 1


def launch_strided(q, k, v, out, H, scale, variant=1):
    """q/k/v are 4-D [B, H, N, 128] views (any strides, last dim contiguous).

    out is a 3-D [B, N, H*128] contiguous tensor: the kernel writes head h at
    column offset h*128, so the result is already fused, no transpose needed.
    Returns the CUDA error code (0 = ok).
    """
    lib = load()
    if lib is None:
        return -100
    B, _, N, D = q.shape
    qs, ks, vs = q.stride(), k.stride(), v.stride()
    os_ = out.stride()
    import torch
    stream = torch.cuda.current_stream(q.device).cuda_stream
    return lib.attn_launch_strided(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
        B, H, N, D,
        qs[0], qs[1], qs[2],
        ks[0], ks[1], ks[2],
        vs[0], vs[1], vs[2],
        os_[0], HEAD_DIM, os_[1],   # out is [B, N, H*D]: sb, head offset = D, row stride = H*D
        float(scale), int(variant), stream,
    )


def launch_contiguous(q, k, v, out, BH, N, scale, variant=1):
    """[BH, N, 128] contiguous convenience path, used by the tests."""
    lib = load()
    if lib is None:
        return -100
    import torch
    stream = torch.cuda.current_stream(q.device).cuda_stream
    return lib.attn_launch(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
                           BH, N, HEAD_DIM, float(scale), int(variant), stream)
