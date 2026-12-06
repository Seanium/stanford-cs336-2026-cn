本精学指南从**硬件剖析与系统工程**视角深度拆解 Stanford CS336 Lecture 6（`lecture_06.py`）。如果说 Lecture 5 建立了 GPU/TPU 的“天花板模型”（峰值算力与 HBM 带宽的 Roofline 边界），那么 Lecture 6 回答的是工程师每天面对的实战命题：**如何用仪器精确测量当前程序撞在了哪面墙上（Benchmarking & Profiling），以及如何通过算子融合（Kernel Fusion）与块级编程（Triton / CUDA）把内存墙彻底击穿**——这同时也是 Assignment 2（`nsys` 剖析与手写 Triton FlashAttention-2）的直接技术前哨。

---

## 一、全课程技术栈定位与学习地图

在训练与推理的底层系统栈中，高阶框架（PyTorch）与底层芯片（SM / Tensor Core / HBM）之间存在四层核心映射关系：

```text
[高层算子图] PyTorch Eager  ──(torch.compile / TorchInductor)──►  自动生成 Triton Kernel
     │                                                                    │
     │ (手写高性能内核)                                                   ▼
     ├──► Triton DSL (@triton.jit: Thread Block 级 SPMD) ──► LLVM NVPTX ──► PTX ──► SASS
     └──► CUDA C++ (load_inline: Thread 级细粒度控制)    ──► NVCC       ──► PTX ──► SASS
```

本讲贯穿三条主线：
1. **测量纪律与剖析方法**：以 `torch.cuda.Event`、`torch.profiler` 与 `nsys` 分离“CPU Python 调度开销”与“GPU 真实核函数执行”。
2. **微架构约束与性能调优**：从 Warps、寄存器占用率（Occupancy）、Shared Memory Bank Conflict、HBM 合并访存与波次量化（Wave Quantization）解释为什么同样算力下耗时可相差 $10\times$。
3. **四大递增难度的 Triton 实战模式**：逐元素融合（GeLU）$\to$ 单块行内归约（Softmax）$\to$ 跨分块迭代归约（Row Sum）$\to$ 二维共享内存分块与 Epilogue 融合（MatMul + ReLU）。

---

## 二、GPU 计时纪律与 Profiler / Nsight 时间线解剖

### 2.1 为什么 `time.time()` 测 GPU 几乎必然出错？

在 PyTorch 中，几乎所有 CUDA 操作都是**异步入队（Asynchronous Enqueue）**的：当 Python 执行 `c = a @ b` 时，CPU 仅向 CUDA Stream 写入一条 Launch 指令便立即返回继续执行下一行 Python 代码，GPU 计算可能尚未开始或仍在队列中排队。

因此，规范的 GPU 微基准测试（Microbenchmarking）必须严格遵守三步纪律：
1. **Warmup（预热）**：消除首次运行时的 CUDA Context 初始化、cuBLAS 句柄创建、Triton JIT 编译与显存池（Caching Allocator）冷启动抖动。
2. **`torch.cuda.synchronize()`（主从同步）**：在预热后与计时结束点强制宿主端等待设备端完成全部排队的流任务。
3. **`torch.cuda.Event(enable_timing=True)`（硬件时间戳）**：在 GPU 命令流内部插入 `start_event` 与 `end_event`，由 GPU 硬件计数器直接记录核函数起止时刻，`elapsed_time` 返回精确的毫秒（`ms`）耗时，完全排除 Python 解释器测量开销。

### 2.2 读懂 `torch.profiler` 与 Nsight：分离 CPU 发射瓶颈与 GPU 计算气泡

结合 `lecture_06.py` 在 NVIDIA B200 上的实测缩放数据与 Profiler 表，我们可以看到两个极易混淆的瓶颈形态：

| 现象类别 | `lecture_06.py` 实测证据 | 硬件时间线特征（CPU Stream vs GPU Stream） | 工程根因与对策 |
| :--- | :--- | :--- | :--- |
| **Launch-Bound（发射/框架开销主导）** | `matmul` 在 `dim=256, 512, 1024, 2048` 耗时几乎持平于 `0.70–0.76 ms`；`matmul(dim=128)` GPU 仅执行 `4.54 us`，CPU `cuLaunchKernelEx` + Profiler 采样却耗去 `1.82 ms` | GPU 核函数极短，大量时间处于空闲气泡（Bubbles），CPU 来不及喂入下一个核函数 | 算子太碎、矩阵太小。对策：**算子融合**、**CUDA Graphs** 打包整图发射、增大 Batch/Tile 规模 |
| **Memory-Bound（HBM 带宽受限）** | `naive_gelu(dim=16384)` 触发 9 次内核，CUDA 总耗时 `3.384 ms`；`builtin_gelu` 单内核仅 `304.64 us` | GPU 持续处于活跃状态，但 SM 算术单元大概率空转等待 HBM 128B 缓存行返回 | 算术强度（AI）过低。对策：**Kernel Fusion** 消除中间张量 HBM 往返，提高片上数据复用 |
| **Compute-Bound（算力受限）** | `matmul(dim=4096 -> 8192)` 耗时从 `2.629 ms` 跃升至 `17.651 ms`（约 $6.7\times \sim 8\times$ 立方增长） | GPU Tensor Core / SIMT 管线长期满载，耗时随 $2N^3$ 线性增长 | 已进入健康的高效计算区。进一步优化靠混合精度（BF16/FP8 Tensor Core）与更优 Tiling |

下面通过两条对比时间线直观理解 **Unfused（CPU 发射气泡 + HBM 往返）** 与 **Fused（单次发射 + 单次往返）** 在 Nsight Systems（`nsys`）视角下的本质差异：

```text
[情形 A：未融合 naive_gelu —— CPU 密集发射 + GPU 9 次 HBM 往返与间隙气泡]
CPU Thread: [Launch k1][Launch k2][Launch k3]...[Launch k9]───► cudaDeviceSynchronize (阻塞等待 2.88ms)
                │          │          │             │
GPU Stream:     ▼          ▼          ▼             ▼
            [k1: mul]─gap─[k2: mul]─gap─[k3: mul]..[k9: mul]  (总 CUDA: 3.384 ms, 端到端: 3.833 ms)

[情形 B：融合 builtin_gelu / compiled_gelu —— 单次发射 + 连续片上计算]
CPU Thread: [Launch 1 fused kernel]───► cudaDeviceSynchronize (几乎无等待气泡)
                │
GPU Stream:     ▼
            [======== triton_poi_fused_add_mul_tanh_0 (342 us) ========]  (端到端: 0.73–1.08 ms)
```

<div class="callout" markdown="1">
<strong>Profiler 读表避坑指南：区分“Profiler 自身观测开销”与“真实调度耗时”</strong><br/>
观察前文 `torch.profiler` 原表会发现每张表中都有一行 <code>Activity Buffer Request</code>（占 CPU 时间的 84%–98%，约 <code>1.4–1.9 ms</code>）。这是 PyTorch CUPTI Profiler 在第一次分配 GPU 活动追踪缓冲区时的<strong>观测仪器自身开销</strong>，真实线上运行并不存在！分析时应重点盯住两点：(1) <strong><code>Self CUDA</code> / <code>CUDA total</code> 与调用次数 <code># of Calls</code></strong>（核函数是否碎片化、是否选用了期望的 Tensor Core/CUTLASS 核）；(2) <strong><code>cudaLaunchKernel</code> 累计次数</strong>（9 次 vs 1 次）。要获得无 CUPTI 缓冲抖动的真实时间线，生产与作业（Assignment 2）中应使用 <code>nsys profile --trace=cuda,nvtx</code> 并在预热之后再开启 NVTX Range 采集。
</div>

---

## 三、硬件-编程模型耦合：决定性能的三大定量公式

![GPU 存储层次与 SM 架构示意：SM 内寄存器（Reg）与 L1+Shared Memory 带宽高达数十至数百 TB/s，片外 HBM 带宽高出数量级延迟](/assets/images/gpu-hardware.png)

### 3.1 寄存器限制下的 Warp Occupancy 推导

单个 SM 能够同时驻留的 Thread Block 数量，受限于四项硬资源上限的最小值（寄存器、共享内存、最大并发 Warp 数、最大并发 Block 数）：

$$N_{\text{blocks/SM}} = \min\!\left( \left\lfloor \frac{R_{\text{SM}}}{T_{\text{block}} \cdot R_{\text{thread}}} \right\rfloor,\; \left\lfloor \frac{S_{\text{SM}}}{S_{\text{block}}} \right\rfloor,\; \left\lfloor \frac{W_{\max}}{T_{\text{block}} / 32} \right\rfloor,\; B_{\max} \right)$$

代入 `lecture_06.py` 给出的参数（$R_{\text{SM}} = 65536$ 个 32 位寄存器，$W_{\max} = 64$ 个 Warp，$T_{\text{block}} = 128$ 线程，$R_{\text{thread}} = 160$ 寄存器，假设 $S_{\text{block}} = 0$）：
1. 每个 Block 消耗寄存器：$128 \times 160 = 20480$；
2. SM 可容纳 Block 数：$\lfloor 65536 / 20480 \rfloor = 3$ 个 Block（剩余 $4096$ 个寄存器无法再塞入第 4 个 Block）；
3. 并发 Warp 数：$3 \times (128 / 32) = 12$ 个 Warp；
4. **Warp Occupancy** $= 12 / 64 = 0.1875\;(18.75\%)$。

虽然 Occupancy 只有 $18.75\%$，但若每个线程借助 **Thread Coarsening（线程粗化）** 在寄存器内同时独立推进 4–8 个元素的计算（例如后文 PTX 中的 8 路展开），硬件指令流照样能掩盖延迟、跑满带宽。

### 3.2 Shared Memory Bank Conflict 与 XOR Swizzling 数学原理

Shared Memory 由 $32$ 个宽 $4\text{ bytes}$ 的物理 Bank 组成。字节地址 `addr` 所属的 Bank 编号为：

$$\text{Bank}(\text{addr}) = \left\lfloor \frac{\text{addr}}{4} \right\rfloor \bmod 32$$

若一个 $32 \times 32$ 的 `float32` 矩阵按行优先存入共享内存，第 $r$ 行第 $c$ 列元素的逻辑偏移为 `32 * r + c`，则：

$$\text{Bank}(r, c) = (32r + c) \bmod 32 = c \bmod 32$$

可见**同一列 $c$ 的所有行元素全部落在同一个 Bank $c$ 中**。当一个 Warp 的 32 个线程同时按列读取第 $0$ 列时（如 GEMM 读取右矩阵 $B$ 的一列），32 个请求同时撞向 `Bank 0`，触发 **32-way Bank Conflict**，吞吐骤降至 $1/32$！

**工程消除手段——XOR Swizzling（交错重排）**：
在写入与读取共享内存时，用行号对列号做按位异或映射：

$$c_{\text{phys}} = c \oplus (r \bmod 32)$$

由于对固定列 $c$，当 $r \in [0, 31]$ 取遍 $0\dots 31$ 时，$c \oplus r$ 也严格一一对应地取遍 $0\dots 31$（异或构成群上的双射），因此同一列 $c$ 的 32 个行元素被精确分散到全部 32 个不同 Bank，实现**零冲突（1-way, Conflict-Free）**并发读取！

### 3.3 Wave Quantization（波次量化）利用率公式

设 GPU 共有 $N_{\text{SM}}$ 个流式多处理器，每个 SM 可并发驻留 $N_{\text{blocks/SM}}$ 个 Thread Block，整个 Grid 启动 $N_{\text{blocks}}$ 个 Block，则总波次数与硬件有效波次利用率为：

$$N_{\text{waves}} = \left\lceil \frac{N_{\text{blocks}}}{N_{\text{SM}} \cdot N_{\text{blocks/SM}}} \right\rceil, \qquad \eta_{\text{wave}} = \frac{N_{\text{blocks}}}{N_{\text{waves}} \cdot N_{\text{SM}} \cdot N_{\text{blocks/SM}}}$$

以 B200（$N_{\text{SM}} = 148$）且每 SM 驻留 $1$ 个 Block 为例：若启动 $N_{\text{blocks}} = 160$，则 $N_{\text{waves}} = \lceil 160 / 148 \rceil = 2$，利用率 $\eta_{\text{wave}} = 160 / (2 \times 148) = 54.05\%$——接近一半的计算资源在第二波白白闲置。合理设计切分粒度（如使 $N_{\text{blocks}}$ 为 $148$ 或 $296$ 的整数倍），可直接消除尾部气泡。

---

## 四、量化 Memory-Bound GeLU 与算子融合收益

### 4.1 逐操作拆解 `naive_gelu` 为何精确触发 9 个 CUDA Kernel

对照 `lecture_06.py` 第 698 行的表达式：

```python
0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))
```

按 Python 运算符优先级，PyTorch Eager 模式**逐个算子独立发射核函数**，且每次计算都将临时结果完整写回 HBM，供下一个核函数重新读出：

```text
[Unfused PyTorch Eager (naive_gelu) —— 9 次 Kernel Launch，总计 13 次读 + 9 次写 HBM]
  x ──(Op1: 0.044715*x [1R,1W])──► t1 ──(Op2: t1*x [2R,1W])──► t2 ──(Op3: t2*x [2R,1W])──► t3
  ──(Op4: x+t3 [2R,1W])──► t4 ──(Op5: 0.79788456*t4 [1R,1W])──► t5 ──(Op6: tanh [1R,1W])──► t6
  ──(Op7: 1+t6 [1R,1W])──► t7;   x ──(Op8: 0.5*x [1R,1W])──► t8;   (t8*t7 [2R,1W]) ──► y

  对照 B200 Profiler 实测统计:
  • AUnaryFunctor         × 3 次 (Op1, Op5, Op8)
  • BinaryFunctor         × 3 次 (Op2, Op3, Op9)
  • CUDAFunctor_add       × 1 次 (Op4)
  • tanh_kernel_cuda      × 1 次 (Op6)
  • CUDAFunctorOnSelf_add × 1 次 (Op7)
  合计 = 9 个 Kernel! 总访存 = (13R + 9W) × 4 Bytes = 88 Bytes / 元素

[Fused Kernel (builtin / torch.compile / triton_gelu) —— 1 次 Kernel Launch，仅 1R + 1W]
  HBM (x) ──(1 次向量化 Read: ld.global.v4)──► SM 寄存器内流水完成全部 9 步算术
                                                  └──(1 次向量化 Write: st.global.v4)──► HBM (y)
  合计 = 1 个 Kernel! 总访存 = (1R + 1W) × 4 Bytes = 8 Bytes / 元素  (访存缩减 11×!)
```

### 4.2 Roofline 定量验算：为什么理论计算完美吻合 B200 实测耗时？

在基准测试中，输入张量形状为 `16384 x 16384`（`float32`），总元素数 $N = 2^{28} \approx 2.684 \times 10^8$，单张量体积 $S = 2^{28} \times 4\text{ B} = 1.074\text{ GB}$。B200 HBM 峰值带宽为 $BW = 8\text{ TB/s} = 8000\text{ GB/s}$：

1. **融合实现（`1R + 1W`）理论 HBM 下界**：
   - 搬运总量：$2 \times 1.074\text{ GB} = 2.147\text{ GB}$；
   - 算术强度：GeLU 约 $12\text{ FLOPs/elem}$，总访存 $8\text{ B/elem}$，故 $AI \approx 1.5\text{ FLOP/Byte}$，远低于 B200 脊点（Ridge Point $> 200\text{ FLOP/Byte}$），**绝对受限于内存带宽（Memory-Bound）**；
   - 理论耗时下界：$T_{\min} = \frac{2.147\text{ GB}}{8000\text{ GB/s}} \approx 268.4\text{ }\mu\text{s}$。
   - **对比 B200 实测 CUDA 时间**：`builtin_gelu` 为 **$304.64\text{ }\mu\text{s}$**（跑出 $88\%$ 硬件理论峰值！），`compiled_gelu` 为 **$342.18\text{ }\mu\text{s}$**（跑出 $78\%$ 峰值！）。

2. **未融合实现（`13R + 9W = 22` 趟）理论 HBM 下界**：
   - 搬运总量：$22 \times 1.074\text{ GB} = 23.62\text{ GB}$；
   - 理论耗时下界：$T_{\text{unfused}} = \frac{23.62\text{ GB}}{8000\text{ GB/s}} \approx 2.95\text{ ms}$；
   - **对比 B200 实测 CUDA 时间**：`naive_gelu` 为 **$3.384\text{ ms}$**（加上 CPU 发射总延迟端到端达 $3.833\text{ ms}$）。

理论与实测误差不到 $15\%$，完全印证了**逐元素复杂算子的瓶颈在 HBM 搬运趟数而非计算本身**。

---

## 五、四大编程范式深度对比：Eager vs `torch.compile` vs CUDA C++ vs Triton

在 GPU 算子开发中，工程师通常有四条实现路径。为了直观对比，下表与代码展示了如何用手写 **CUDA C++（`torch.utils.cpp_extension.load_inline`）** 实现与 `triton_gelu_kernel` 等价的融合核函数，并与其它三种方案并列比较：

{% details 工程扩展对比：手写 CUDA C++ (load_inline) 实现 cuda_gelu 完整代码示意 %}

在需要极致控制共享内存、Warp 原语或底层指令时，可通过 PyTorch 的 `load_inline` 在 Python 中即时编译一段 CUDA C++ 核函数：

```python
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void cuda_gelu_kernel(const float* __restrict__ x, float* __restrict__ y, int num_elements) {
    // 1. Thread 级视角：计算当前单个线程负责的全局元素下标
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = x[idx];
        float inner = 0.79788456f * (val + 0.044715f * val * val * val);
        y[idx] = 0.5f * val * (1.0f + tanhf(inner));
    }
}

torch::Tensor cuda_gelu(torch::Tensor x) {
    auto y = torch::empty_like(x);
    int n = x.numel();
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    cuda_gelu_kernel<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    return y;
}
"""

cpp_source = "torch::Tensor cuda_gelu(torch::Tensor x);"
# module = load_inline(name="cuda_gelu_ext", cpp_sources=cpp_source, cuda_sources=cuda_source, functions=["cuda_gelu"])
```

**对比要点**：上面这段 CUDA 代码必须手动写 `blockIdx.x * blockDim.x + threadIdx.x` 与 `if (idx < num_elements)`；若想进一步开启 `float4` 向量化读写，还必须手动强转 `reinterpret_cast<const float4*>(x)` 并处理非 4 对齐尾部边界。而在 **Triton** 中，你只需按块写 `tl.arange(0, BLOCK_SIZE)` 与 `mask`，编译器会自动将其降阶为 `ld.global.v4.b32` 向量化加载和 8 路线程粗化！
{% enddetails %}

| 对比维度 | PyTorch Eager | `torch.compile` (TorchInductor) | 手写 CUDA C++ (`load_inline`) | 手写 Triton (`@triton.jit`) |
| :--- | :--- | :--- | :--- | :--- |
| **编程抽象单位** | 算子张量（Tensor Op） | 算子张量（自动图捕获与融合） | **单个 Thread**（SIMT 细粒度） | **整个 Thread Block**（SPMD 块级） |
| **算子融合机制** | 无融合，逐算子写回 HBM | **自动融合**，生成 `triton_poi_fused_*` 核 | 手动在单个 `__global__` 函数中融合 | 手动在单个 `@triton.jit` 块内融合 |
| **向量化与合并访存** | PyTorch 内置向量化核，但跨算子断流 | 自动生成向量化 Triton 核 | 需手动写 `float4` 与对齐逻辑 | **自动合并访存与向量化**（如 `v4.b32`） |
| **Shared Memory 管理** | 不透明 | 编译器自动调度 | 需手动 `__shared__`、Swizzle 与 `__syncthreads()` | 编译器自动分配 SMEM 与消除 Bank Conflict |
| **典型适用场景** | 原型开发、已有大算子组合 | 80% 常规模型加速的首选方案 | 极限挤压 SASS/TMA/WMMA（如 cuBLAS/FA-3） | 自定义融合算子（FlashAttention-2、自定义 Norm/RoPE） |

---

## 六、Triton PTX 汇编解剖：读懂编译器在底层做了什么

从 `lecture_06.py` 导出的真实 PTX 文件 `var/triton_gelu-ptx.txt` 中，我们可以直接验证 Triton 编译器的两项关键黑魔法：

1. **为什么 `BLOCK_SIZE = 1024` 却只启动了 `128` 个线程？**
   PTX 头部指令 `.reqntid 128` 明确规定每个 Thread Block 仅分配 $128$ 个物理线程（即 $4$ 个 Warp）。但每个 Block 要处理 $1024$ 个 `float32` 元素，因此编译器自动执行了 **$1024 / 128 = 8\times$ 线程粗化（Thread Coarsening）**。
2. **向量化加载与寻址映射如何完成？**
   观察地址生成指令：
   ```ptx
   mov.u32 %r17, %ctaid.x;        // Block ID (pid)
   shl.b32 %r18, %r17, 10;        // pid * 1024
   mov.u32 %r20, %tid.x;          // Thread ID (0..127)
   shl.b32 %r21, %r20, 2;         // tid * 4（每个线程步进 4 个 float）
   and.b32 %r22, %r21, 508;       // (tid * 4) & 0x1FC -> 覆盖前 512 个元素的偏移
   or.b32  %r23, %r22, %r18;      // 第一组 float4 起始下标: pid*1024 + tid*4
   or.b32  %r24, %r23, 512;       // 第二组 float4 起始下标: pid*1024 + tid*4 + 512
   ```
   紧接着一条 `@%p1 ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];` 便在**单条指令**中为该线程加载 $4$ 个连续 `float32`（16 字节），两条 `ld.global.v4.b32` 共读取 $8$ 个元素。对一个 Warp（32 线程）而言，第一组 `v4` 恰好读取 $32 \times 16 = 512$ 字节（4 条连续 128B 缓存行），实现了**100% 合并访存与 128-bit 宽位加载**！

---

## 七、三大进阶 Triton 模式精解：Softmax、Row Sum 与 Tiled MatMul

### 7.1 Fused Row Softmax：为什么一次整行加载带来 $4\times$ 带宽收益？

![Triton 融合 Softmax 单程序实例处理单行的流水线示意](/assets/images/triton-softmax.png)

我们来逐行精算 `naive_softmax`（输入矩阵 $X \in \mathbb{R}^{M \times N}$）的 HBM 访存账本：

| 步骤 | PyTorch 语句 | HBM 读取次数 | HBM 写入次数 | 原因 |
| :--- | :--- | :---: | :---: | :--- |
| 1 | `x_max = x.max(dim=1)[0]` | $MN$ | $M$ | 扫描整张 $X$，写出长度 $M$ 的行最大值 |
| 2 | `x = x - x_max[:, None]` | $MN + M$ | $MN$ | 读 $X$ 与 `x_max`，写出偏移后矩阵 |
| 3 | `numerator = torch.exp(x)` | $MN$ | $MN$ | 读矩阵计算 $\exp$，写出分子矩阵 |
| 4 | `denominator = numerator.sum(dim=1)` | $MN$ | $M$ | 读分子矩阵求行和，写出分母向量 |
| 5 | `y = numerator / denominator[:, None]` | $MN + M$ | $MN$ | 读分子与分母，写出最终结果 $Y$ |
| **合计** | **`naive_softmax` 总计** | **$5MN + 2M$** | **$3MN + 2M$** | 注：若不计复用或广播缓存，讲义简化记作 $5MN+M$ 读 / $3MN+2M$ 写 |

而 `triton_softmax_kernel` 将每行交由一个 Program Instance（`row_idx = tl.program_id(0)`），在片上寄存器/共享内存内一次完成全部 5 步，仅产生 **$MN$ 次读 + $MN$ 次写**（总流量 $2MN$ vs 约 $8MN$，**$4\times$ 理论带宽节省**）。

### 7.2 Tiled Row Sum：当单行无法放入一个 Block 时的分块循环

![Triton Row Sum 跨 Tile 分块累加与最终树形归约示意](/assets/images/triton-row-sum.png)

当矩阵列数 $N > \text{BLOCK\_SIZE}$（或大到无法放入单 SM 的寄存器/共享内存）时，不再一次性 `tl.load` 整行，而是引入沿列方向的循环：
- 每个线程在寄存器 `acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)` 中维护自己的局部累加和；
- 通过 `for start in range(0, N, BLOCK_SIZE):` 跨多个 Tile 滑动读取；
- 对尾部不完整 Tile 用 `mask = cols < N` 与 `other = 0.0` 确保越界位置加 $0$ 不污染结果；
- 循环结束后仅执行**一次**跨线程树形归约 `tl.sum(acc, axis=0)` 写回标量。

> **与 Assignment 2（FlashAttention-2）的桥梁**：`triton_softmax` 假设整行能装进一个 Block，而当注意力序列长度 $N$ 极长（如 $4096 \sim 128\text{K}$）时，不能一次性装入行内所有 $Q_i K_j^T$ 分数。此时就需要结合 `row_sum_kernel` 的**跨 Tile 循环思想** + **Online Softmax 动态重缩放技巧**，这正是 FlashAttention-2 的核心设计！

### 7.3 Tiled MatMul + ReLU：二维分块与算术强度跃迁

![分块矩阵乘法 GEMM Tiling 访问模式与局部性示意](/assets/images/gemm_tiled.png)

对于 $C = A \cdot B$（$A \in \mathbb{R}^{M \times K}, B \in \mathbb{R}^{K \times N}$），总浮点计算量为 $2MNK$ FLOPs：
- **朴素逐点法**：每个输出元素遍历 $K$，总读取 $2MNK$ 个元素（不计缓存复用），写出 $MN$ 个元素，算术强度 $AI = O(1)$，严重 Memory-Bound。
- **二维分块 Tiling（块大小 $B_M \times B_N \times B_K$）**：
  - 输出矩阵 $C$ 共划分为 $\lceil M / B_M \rceil \times \lceil N / B_N \rceil$ 个独立的 Output Tile，每个 Tile 对应一个 Block；
  - 对于给定的 $(m, n)$ 分块，需要沿着 $K$ 维依次读取 $A$ 的 $(B_M \times B_K)$ 子块与 $B$ 的 $(B_K \times B_N)$ 子块，共 $K / B_K$ 步；
  - 整个计算过程中，每个 $A$ 子块被重复用于计算 $B_N$ 个输出列（复用率 $N / B_N$ 降为仅加载 $\lceil N / B_N \rceil$ 次），每个 $B$ 子块仅加载 $\lceil M / B_M \rceil$ 次！
  - 因此全矩阵总 HBM 读写元素数为：
    $$\text{HBM 访问元素数} \approx \frac{N}{B_N} M K + \frac{M}{B_M} K N + M N$$
  - 若取方形分块 $B_M = B_N = T$，且采用 `float32`（每元素 $4$ 字节），忽略输出写回项，分块 GEMM 的算术强度为：
    $$AI = \frac{2MNK}{4 \cdot \left(\frac{N}{T} MK + \frac{M}{T} KN + MN\right)} \approx \frac{2MNK}{4 \cdot \frac{2MNK}{T}} = \frac{T}{4} = O(T)$$
  - 当 $T$ 从 $1$ 扩大到 $64$ 或 $128$ 时，算术强度直接放大 $64\times \sim 128\times$，使矩阵乘顺利跨过硬件 Roofline 脊点进入 **Compute-Bound** 区间，同时顺手把 `acc = tl.maximum(acc, 0.0)` 融合在写回前的 Epilogue 阶段！

<div class="callout" markdown="1">
<strong>二维指针矩阵的广播算术技巧（<code>matmul_relu_kernel</code> 必考模板）</strong><br/>
在 Triton 中没有 C++ 二维数组下标 <code>a[i][j]</code>，取而代之的是广播生成二维指针块：
<code>a_ptrs = a_ptr + indices_m[:, None] * stride_am + indices_k[None, :] * stride_ak</code>
这里 <code>indices_m[:, None]</code> 形状为 <code>[BLOCK_M, 1]</code>，<code>indices_k[None, :]</code> 形状为 <code>[1, BLOCK_K]</code>，广播相加后精确构造出形状为 <code>[BLOCK_M, BLOCK_K]</code> 的地址矩阵。在沿 $K$ 维推进时，只需简单执行 <code>a_ptrs += BLOCK_K * stride_ak</code> 即可整块平移指针窗口，配合二维边界掩码 <code>(indices_m[:, None] < M) & (indices_k[None, :] + k < K)</code> 与 <code>other=0.0</code> 即可安全处理任意非整除矩阵尺寸！
</div>

---

## 八、深度推导与自测思考题（含完整解析）

{% details 自测题 1：寄存器占用率、Wave Quantization 与 B200 吞吐联合核算 %}

**题目**：假设你在 NVIDIA B200（$148$ 个 SM，每 SM 最多 $65536$ 个 32 位寄存器、最大并发 $64$ 个 Warp、最大并发 $32$ 个 Block）上运行一个手写核函数。每个 Thread Block 包含 $256$ 个线程，编译器报告每个线程消耗 $96$ 个寄存器，未使用 Shared Memory。现需处理长度为 $N = 100{,}000$ 的任务，每个 Block 处理 $512$ 个元素。
1. 计算该核函数在单个 SM 上的最大并发 Block 数与 Warp Occupancy；
2. 计算整个 Grid 需要启动多少个 Block，一共需要多少个 Wave 执行完毕？尾部 Wave 浪费了多少比例的 SM 计算槽位？
3. 若想把总 Wave 数降低并消除末尾浪费，最直接的参数调整方向是什么？

**完整解析**：
1. **单 SM 并发度与占用率**：
   - 每个 Block 占用寄存器数：$256 \times 96 = 24{,}576$；
   - 受限于寄存器上限的 Block 数：$\lfloor 65536 / 24576 \rfloor = 2$ 个 Block（消耗 $49{,}152$ 寄存器，剩余 $16{,}384$ 不足以放第 3 个）；
   - 每个 Block 含 Warp 数：$256 / 32 = 8$ 个 Warp；
   - 单 SM 并发 Warp 数：$2 \times 8 = 16$ 个 Warp（未触发 $64$ Warp 上限与 $32$ Block 上限）；
   - **Warp Occupancy** $= 16 / 64 = 25\%$。
2. **Wave Quantization 分析**：
   - 总启动 Block 数：$N_{\text{blocks}} = \lceil 100{,}000 / 512 \rceil = 196$ 个 Block；
   - 全卡单 Wave 可同时容纳的 Block 总容量：$148 \times 2 = 296$ 个 Block！
   - 注意！因为单波容量 $296 > 196$，所以实际上只需 **$1$ 个 Wave** 即可装下全部 $196$ 个 Block，此时总共有 $296 - 196 = 100$ 个 Block 槽位空闲（占整卡单波容量的 $100 / 296 \approx 33.78\%$），等效于平均每卡仅有 $196 / 148 \approx 1.32$ 个 Block（96 个 SM 跑 1 个 Block、48 个 SM 跑 2 个 Block？精确地说是 $48$ 个 SM 跑 2 个 Block、$100$ 个 SM 跑 1 个 Block！）。
   - 若将单个 Block 处理元素数改为 $256$（即每个线程仍处理 1 个或减少粗化），则 $N_{\text{blocks}} = \lceil 100{,}000 / 256 \rceil = 391$，此时 $N_{\text{waves}} = \lceil 391 / 296 \rceil = 2$，第二波仅运行 $95$ 个 Block，浪费用时更高！
3. **优化方向**：适当调整每个 Block 负责的元素数（例如令 $N_{\text{blocks}} = 296$，即每 Block 约 $338$ 个元素，若对齐 2 的幂或采用 Persistent Kernel / Grid-Stride Loop 固定启动 `296` 个常驻 Block 循环消费全部 $100{,}000$ 个元素），可让全部 $148$ 个 SM 均严格运行满 $2$ 个 Block，实现 $100\%$ 波次负载均衡！

{% enddetails %}

{% details 自测题 2：Triton Softmax 中的掩码陷阱与超越单块长度限制的扩展 %}

**题目**：在 `triton_softmax_kernel` 中：
1. 若某同学将第 474 行的 `tl.load(x_ptrs, mask=col_offsets < num_cols, other=float("-inf"))` 误写为 `other=0.0`，当矩阵某一行的所有真实元素均为负数（例如 `[-10.0, -20.0, -30.0]`）且 `num_cols = 3, BLOCK_SIZE = 4` 时，输出结果会发生什么严重错误？
2. 若遇到超长序列（如 `num_cols = 65536`），`triton.next_power_of_2(65536)` 会导致单个 Block 寄存器/共享内存溢出，无法使用单块全加载的 `triton_softmax_kernel`。简述应如何结合 `row_sum_kernel` 的分块循环思想来解决？

**完整解析**：
1. **错误后果精确追踪**：
   - 当 `col_offsets = [0, 1, 2, 3]` 且 `other=0.0` 时，加载进片上的向量变为 `x_row = [-10.0, -20.0, -30.0, 0.0]`；
   - 第一步求最大值：`tl.max(x_row, axis=0)` 会错误地取到填充值 **`0.0`**（而不是真实最大值 `-10.0`）；
   - 第二步求分子：`exp([-10, -20, -30, 0]) = [4.54e-5, 2.06e-9, 9.36e-14, 1.0]`；
   - 第三步求分母：`tl.sum(numerator, axis=0)` 把无效第 3 列的 **`1.0`** 也加了进去！于是分母变成了 $1.0 + 4.54\times 10^{-5} \approx 1.0000454$，导致最终输出和远小于 $1$（真实输出第 0 项本应接近 `0.99995`，却错误输出 `0.000045`）！
   - 相反，若设 `other=float("-inf")`，则 `max` 不会受影响，且 `exp(-inf) = 0.0` 不污染分母求和。
2. **超长行分块 Softmax 解法（Two-Pass Tiled 或 Online Softmax）**：
   - **方法 A（Two-Pass Tiled Softmax）**：模仿 `row_sum_kernel` 对列进行 `for start in range(0, N, BLOCK_SIZE)` 分块遍历：第 1 遍遍历归约求全局行最大值 $m$ 与全局分母和 $d = \sum_j e^{x_j - m}$；第 2 遍再次遍历所有 Tile 读取 $x_j$ 写出 $e^{x_j - m} / d$（代价是需要读 2 遍 HBM）。
   - **方法 B（Online Softmax，单遍读 HBM）**：在分块循环中同时维护滚动最大值 $m_{\text{new}} = \max(m_{\text{old}}, m_{\text{tile}})$ 与动态重缩放累加和 $d_{\text{new}} = d_{\text{old}} \cdot e^{m_{\text{old}} - m_{\text{new}}} + \sum_{j \in \text{tile}} e^{x_j - m_{\text{new}}}$，仅需 1 遍分块读求全局状态、1 遍写回归一化结果（若与矩阵乘融合如 FlashAttention-2，连写回中间分数矩阵都彻底省略）。

{% enddetails %}

{% details 自测题 3：GEMM 分块的 Shared Memory 容量上限与算术强度权衡 %}

**题目**：在 `matmul_relu_kernel` 中，设输入矩阵 $A, B$ 为 `float16`（每个元素 $2$ 字节），每个 SM 的 Shared Memory 最大可用容量为 $192\text{ KB}$（如 A100）。如果一个 Thread Block 在片上使用双缓冲（Double Buffering，即需要同时驻留 2 份当前 $A$ Tile 与 $B$ Tile 缓冲来掩盖异步拷贝延迟），块尺寸取方形 $B_M = B_N = T$，且 $B_K = 32$。
1. 写出单个 Block 所需的总 Shared Memory 字节数关于 $T$ 的表达式；
2. 求满足 $192\text{ KB}$ 硬件约束的最大 $2$ 的幂次 $T$；
3. 计算当 $M = N = K = 4096$ 且取该最大 $T$ 时（假设不计缓存及双缓冲复用，按标准单步加载估算总 HBM 读写），该分块策略的算术强度（FLOP/Byte）是多少？能否跑满 A100 FP16 Tensor Core（$312\text{ TFLOPS}$ vs HBM $2\text{ TB/s}$，脊点 $= 156\text{ FLOP/Byte}$）？

**完整解析**：
1. **Shared Memory 占用公式**：
   - 单份 $A$ Tile 大小：$T \times B_K \times 2\text{ B} = 64 T\text{ B}$；
   - 单份 $B$ Tile 大小：$B_K \times T \times 2\text{ B} = 64 T\text{ B}$；
   - 开启双缓冲（$\times 2$）：
     $$\text{SMEM}(T) = 2 \times (64T + 64T) = 256 T\text{ bytes}$$
2. **最大可行 $T$**：
   - 令 $256 T \le 192 \times 1024 = 196{,}608\text{ bytes}$，解得 $T \le 768$。
   - 实际受限于每个 Block 最大线程数与寄存器文件容量（输出累加器 `acc` 占 $T^2 \times 4\text{ bytes}$ FP32 寄存器！若单个 SM 寄存器总量为 $256\text{ KB}$，则 $T^2 \times 4 \le 256 \times 1024 \implies T \le 256$；考虑并发与中间变量，常见最大方形分块取 **$T = 128$** 或 **$T = 256$**）。
   - 仅从 SMEM 公式来看最大 $2$ 的幂是 $512$，但联立寄存器容量约束（$T^2 \cdot 4\text{ B} \le 256\text{ KB}$）后实际最大 $2$ 的幂通常为 **$T = 128$**（此时寄存器 `acc` 占 $128^2 \times 4 = 64\text{ KB}$，占 SM 寄存器 $25\%$，SMEM 仅占 $32\text{ KB}$，允许单 SM 并发多个 Block！）。
3. **算术强度验算（取 $T = 128, M=N=K=4096$）**：
   - 总浮点计算量：$2 \times 4096^3 = 1.374 \times 10^{11}\text{ FLOPs}$；
   - 总 HBM 访问字节数（`float16` 输入与输出均按 $2\text{ B}$ 计）：
     $$\text{Bytes} = 2 \times \left( \frac{4096}{128} \cdot 4096^2 + \frac{4096}{128} \cdot 4096^2 + 4096^2 \right) = 2 \times (32 + 32 + 1) \times 4096^2 \approx 2.18 \times 10^9\text{ Bytes}$$
   - 算术强度：
     $$AI = \frac{1.374 \times 10^{11}}{2.18 \times 10^9} \approx 63.0\text{ FLOP/Byte}$$
   - **结论**：$63.0 < 156$（A100 脊点）！这意味着即使把矩阵分块做到 $128 \times 128$，若没有 L2 Cache 在多个相邻 Block 间的复用（Swizzled Block 调度，即 Triton 教程中的 **Group Ordering / L2 Cache Tiling**），单靠 SMEM 分块仍会略微受限于 HBM 带宽！这正是工业级 GEMM（如 CUTLASS 与 Triton MatMul 进阶版）必须结合 **2D Block Swizzling（提升 L2 命中率）** 与更大 $B_M \times B_N$（如 $256 \times 128$）的原因。

{% enddetails %}
