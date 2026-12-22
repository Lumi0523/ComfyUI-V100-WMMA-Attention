# ComfyUI-V100-WMMA-Attention

给 **Tesla V100（sm_70）** 手写的 CUDA WMMA FlashAttention-2 前向，直接替换 ComfyUI 的注意力出口。

在 MiniMax H3 的真实视频形状上，比 PyTorch mem-efficient SDPA **快 2.0–2.4 倍**（序列越长差距越大），数值误差 rel ≈ 1e-4。
不依赖 Triton、不依赖 flash-attn、不依赖 CUTLASS，只需要 CUDA 12.x 的 nvcc。

> [!IMPORTANT]
> **必须配合 [ComfyUI-H3-V100-FP16-Fix](https://github.com/Lumi0523/ComfyUI-H3-V100-FP16-Fix) 一起使用。**
>
> 本插件只负责把注意力算快，**不处理 fp16 数值溢出**。在 V100 上跑 MiniMax-H3 时，
> adaln 调制在 sigma≈1 的头几步会把个别层的幅值顶破 fp16 上限（65504）。
> 一旦溢出成 inf 再传成 NaN，整段 latent 会被归零，出来的就是黑屏、花屏，
> 或者从第 0 帧到最后一帧全是暗灰噪点的废片。
>
> 这跟注意力内核无关——换回原生 mem-efficient SDPA 也一样会坏。
> 两个插件是配套的：**这个负责快，FP16-Fix 负责不出废片。**

---

## 为什么要有这个东西

V100 是 Volta，`sm_70`。现在主流的注意力加速方案基本都用不了：

| 方案 | 在 V100 上的结果 |
|---|---|
| FlashAttention-2 / 3 | 官方不支持 sm_70 |
| Triton 手写 | `tl.dot` 在 sm_70 上不生成 MMA，降级成 FMA，实测 **0.2 TFLOPS**，1456 个寄存器溢出 |
| PyTorch mem-efficient | 能跑，但只有 **~30 TFLOPS** |
| cuBLAS fp16 GEMM（同机天花板） | **90 TFLOPS** |

中间那 3 倍的差距就是这块卡上白白扔掉的性能。这个插件把它捡回来一部分。

---

## 实测数据

同一台机器（V100-PCIE-32GB，torch 2.8.0+cu129），fp16 输入 / fp32 累加，非因果，D=128，H=56：

| 序列长度 | 布局 | mem-efficient | 本内核 v1 | 加速 |
|---|---|---|---|---|
| N=44352（175f） | 连续 | 1824 ms / 30.9 TF | 1062 ms / 53.1 TF | 1.72x |
| N=44352（175f） | **非连续（真实）** | 2119 ms / 26.6 TF | 1064 ms / 53.0 TF | **1.99x** |
| N=55685（208f） | 连续 | 2950 ms / 30.1 TF | 1677 ms / 53.0 TF | 1.76x |
| N=55685（208f） | **非连续（真实）** | 3594 ms / 24.7 TF | 1680 ms / 52.9 TF | **2.14x** |
| N=74008（288f） | 连续 | 5281 ms / 29.7 TF | 2979 ms / 52.7 TF | 1.77x |
| N=74008（288f） | **非连续（真实）** | 7126 ms / 22.0 TF | 2989 ms / 52.5 TF | **2.38x** |

**真实布局那一行才是实际收益。** ComfyUI 的 Q/K/V 是从融合 QKV buffer 上切片转置来的，
行距 21504 而不是 128，mem-efficient 在这种 stride 下会掉到 22–27 TF；
本内核直接吃 stride，吞吐不受影响，稳定 53 TF。序列越长，差距越大。

注：sm_70 上 FlashAttention 与 cuDNN attention 后端都不可用
（`can_use_flash_attention` / `can_use_cudnn_attention` 均为 False），
所以 ComfyUI 的后台优先级列表实际只会落到 mem-efficient，上表就是真实基线。

v2（warp 配对）只比 v1 快 1%，但寄存器少 8 个，默认仍用 v1。

---

## 安装

```powershell
cd ComfyUI\custom_nodes
git clone https://github.com/Lumi0523/ComfyUI-V100-WMMA-Attention.git ComfyUI-V100-WMMA-Attention
cd ComfyUI-V100-WMMA-Attention
pwsh -File build.ps1
```

然后重启 ComfyUI。启动日志里会出现：

```
[WMMA] V100 手写 WMMA 注意力已挂载：v1，替换 N 处引用，最小 N=2048
```

没有这行就是没生效，看日志里的 `[WMMA]` 警告。

图里可以放一个 **V100 WMMA 注意力状态** 节点（`utils/v100`），直接打印当前是否命中、
加速了多少次、回退了多少次、回退原因分布。

### 编译环境的两个坑（build.ps1 已经处理）

1. **必须 CUDA 12.x**。CUDA 13 已经移除 sm_70 的离线编译支持。
   脚本会自动挑本机最高的 12.x，忽略 `CUDA_PATH`（它可能指向一个空壳目录）。
2. **必须 `vcvars64.bat -vcvars_ver=14.44`**（或任何 ≤ 14.44 的 MSVC）。
   VS18 默认的 MSVC 14.51 会让 nvcc 12.9 的 `cudafe++` 直接
   `ACCESS_VIOLATION (0xC0000005)`，连一行空内核都编不过。
   **只加 `-ccbin` 没用**——头文件搜索路径是 vcvars 决定的。

手工覆盖：`$env:WMMA_NVCC` / `$env:WMMA_VCVARS` / `$env:WMMA_MSCVER`。

---

## 开关

全部通过环境变量，不用改任何启动参数。

| 变量 | 默认 | 说明 |
|---|---|---|
| `WMMA_ATTN` | `1` | 设 `0` 完全关闭，回到原注意力 |
| `WMMA_ATTN_VARIANT` | `1` | 设 `2` 用 warp 配对版 |
| `WMMA_ATTN_MIN_N` | `2048` | 序列短于这个值就走原路（短序列手写内核不划算） |
| `WMMA_ATTN_STATS` | `0` | 设 `1` 打开 CUDA Event 计时并周期性打印 TFLOPS |
| `WMMA_ATTN_REPORT` | `200` | 每多少次加速调用打印一次统计 |

统计默认关，因为它需要 `synchronize()`，会轻微打断流水线。

---

## 什么时候会自动回退

内核只处理 **非因果、self-attention、head_dim=128、fp16、sm_70**。
下面任何一种情况都会原样调用 ComfyUI 原来的注意力，不会报错也不会算错：

- 带 `attn_mask`
- `is_causal=True` 或 `enable_gqa=True`
- head_dim ≠ 128
- Q 和 K/V 的序列长度不同（cross-attention）
- K/V 头数与 Q 不同（GQA / MQA）
- dtype 不是 fp16
- 设备不是 CUDA，或算力不是 (7, 0)
- 序列长度 < `WMMA_ATTN_MIN_N`
- 张量基址或 stride 不满足 16 字节对齐
- 显存不足以分配输出
- 内核返回非 0（连续 3 次后永久回退，并打日志）

`transformer_options` 里的 `optimized_attention_override` 和模型自带的
`preferred_attention` 都仍然优先生效——本插件用 ComfyUI 自己的 `wrap_attn` 包装，
所以其它注意力插件（例如分块 / 稀疏注意力）不会被绕过。

---

## 零拷贝

ComfyUI 里 H3 的 Q/K/V 是从一块融合 QKV buffer 上切出来再转置的，**不连续**。
常规做法要 `.contiguous()`，在 N=74008、hidden=7168 下那是 3 GB 级的额外拷贝和显存峰值。

本内核直接接受 **batch / head / row 三个 stride**，原地读非连续张量；
输出也直接写成已经融合好的 `[B, N, H*D]` 连续布局，省掉返回时的转置拷贝。
**整条路径零拷贝、零额外显存**（除了必须的那份输出）。

---

## 内核设计

- FA2 前向，Br=128 query 行 / CTA，Bc=64 key 行 / 步，8 warp（256 线程），1 CTA/SM
- 共享内存 94208 B（Volta 上限 98304，需 `cudaFuncSetAttribute` 打开）
- Q/K/V 共享行距 **144 half**（288 B = 72 word → 每行错开 8 个 bank，无冲突）
  —— 单这一项就把吞吐从 45 TF 抬到 53 TF
- K/V 两级流水：global→寄存器预取，寄存器→shared 提交
- online softmax 全程在寄存器里，每行只要 2 次 warp 内 shuffle，无跨 warp 归约
- `exp2` 代替 `exp`，把 `log2(e)` 折进 scale
- 行最大值没变时整块 O 跳过 rescale
- 寄存器 217，**零溢出**

### Volta 的累加器布局（实测，不是抄的）

`m16n16k16` fp32 累加器，lane 的第 `i` 个元素：

```
row = (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4 + ((i >> 1) & 1) * 2
col = ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8 + (i & 1) + ((i >> 2) & 1) * 4
```

同一行的 4 条 lane 相差 **bit1 和 bit3**，所以行归约要用 `__shfl_xor` 掩码 **2 和 8**。
网上常见的「掩码 1 和 2」是 Ampere 的布局，照抄到 Volta 上会直接算错。
`layout_probe` 内核会把这个映射实测出来，测试每次先验证再跑。

元素对 (0,1)(2,3)(4,5)(6,7) 列相邻，可以直接 half2 存。

### 试过但没用的

- **warp 配对减半共享读取（v2）**：只 +1%。说明瓶颈不在共享带宽。
- **去掉整个 softmax 的对照版**：58.4 TF，只比完整版高 8%。

也就是说剩下那截差距是 Volta HMMA 本身的发射与依赖 stall，
不是 softmax、不是共享内存、不是显存带宽。53 TF ≈ 峰值 112 的 48%，
和公开的 Volta FMHA 水平接近，再往上要动 SASS 级调度。

---

## 测试

```powershell
& <comfyui-python> tests\test_kernel.py        # 布局校验 + 正确性 + 性能
& <comfyui-python> tests\test_integration.py   # 补丁是否真的到达模型侧 + 回退分支
```

`test_integration.py` 会按 ComfyUI 的方式加载 `comfy.ldm.minimax.model`，
确认它 import 时绑定的本地 `optimized_attention` 引用确实被改写了
（只改模块属性是不够的，几十个模型文件都是 `from ... import optimized_attention`）。

`bench_real.py` 用真实的 H=56 和真实的非连续 QKV 布局量基线，
不要用 BH=8 外推——mem-efficient 在 stride 布局下会额外掉速，外推会低估收益。

### 一个真实踩过的坑：不能只扫 `comfy.*`

第一版的引用替换只扫描了 `comfy.` 开头的模块，结果**整条链路一次都没命中**，
速度和没装一样。原因是 KJNodes 的 `minimax_attn_lowmem_forward` 在
`custom_nodes.ComfyUI-KJNodes.nodes.minimax_nodes` 里也
`from comfy.ldm.modules.attention import optimized_attention`，
它不在 `comfy.*` 命名空间下，引用没被换掉，模型走的一直是旧函数。

现在扫描**全部** `sys.modules`（只跳过本插件自身，否则 `_ORIG` 被覆盖会导致回退递归）。

排查手段：
- 启动日志会打印前 3 次命中和前 3 次回退的具体原因与张量信息
- `GET /wmma_attn/status` 直接读运行中服务器的计数，不用往图里塞节点
- 如果 H3FIX 的 `sdpa 分布` 还在记录大 N 的调用，说明根本没命中——
  本内核的快路径完全不经过 `scaled_dot_product_attention`

---

## 已知限制

- 只支持 sm_70。sm_75（Turing）及以后的 WMMA 累加器布局不同，会直接回退。
- 只做前向，不能训练。
- 不支持 causal / mask / GQA / cross-attention。
- head_dim 固定 128。
- DLL 是 Windows 构建；Linux 需要把 `build.ps1` 换成等价的 nvcc 命令，
  代码本身有 `H3EXPORT` 宏，跨平台可编。

---

## 许可

GPL-3.0-or-later，见 `LICENSE`。
