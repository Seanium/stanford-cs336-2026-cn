承接 [Lecture 5 GPU 与 TPU 微架构](../lec05-gpus-tpus/) 建立的硬件算力与带宽天花板模型，本讲（完整对应官方讲义 [`lecture_06.py`](https://github.com/stanford-cs336/lectures/blob/main/lecture_06.py) 与 B200 实测 Trace）解决深度学习系统工程师每天面对的两个落地问题：**如何科学测量程序究竟撞在了哪一面硬件墙上（Benchmarking & Profiling）**，以及**如何用算子融合（Kernel Fusion）与块级编程（Triton / CUDA）击穿 HBM 内存墙**。本讲也是 [Assignment 2 系统剖析与 FlashAttention-2](../asst2-systems/) 的直接技术前置，并为下一讲 [Lecture 7 多卡集合通信与 DDP/ZeRO](../lec07-parallelism-collectives/) 打下底层单卡性能基线。

高层深度学习框架与底层硅片之间存在四层核心编译与执行映射：

```text
[高层算子图] PyTorch Eager  ──(torch.compile / TorchInductor)──►  自动生成 Triton Kernel
     │                                                                    │
     │ (手写高性能内核)                                                   ▼
     ├──► Triton DSL (@triton.jit: Thread Block 级 SPMD) ──► LLVM NVPTX ──► PTX ──► SASS
     └──► CUDA C++ (load_inline: Thread 级细粒度控制)    ──► NVCC       ──► PTX ──► SASS
```

<div class="intuition-box">
<div class="box-label">本讲三条核心工程主线（lecture_06.py）</div>

1. **硬件与编程模型耦合**：理解 Grid / Thread Block / Thread 如何映射到 HBM / Shared Memory / Registers，并定量掌握 **Warps**、**Occupancy**、**Bank Conflicts**、**Memory Coalescing** 与 **Wave Quantization** 五大微架构性能杠杆；
2. **测量与剖析纪律**：以 `Warmup` + `torch.cuda.synchronize()` + `torch.cuda.Event` 消除异步入队偏差，结合 `torch.profiler` 与 `nsys` 精准区分 **Launch-Bound**、**Memory-Bound** 与 **Compute-Bound** 三类瓶颈；
3. **四类递增难度的 Triton 实战模式**：逐元素算子融合（**GeLU** + PTX 汇编解剖）$\to$ 单块行内归约（**Softmax**）$\to$ 跨块循环归约（**Row Sum**，直通 Online Softmax / FlashAttention-2）$\to$ 二维分块与 Epilogue 融合（**Tiled MatMul + ReLU**）。

</div>

---

## 1. GPU 硬件层次与编程模型耦合（`review_of_gpus`）

### 1.1 三代旗舰 GPU 存储层级与带宽鸿沟

GPU 性能优化的第一性原理是 **存储层级间的容量—带宽倒挂**：离计算单元越近的片上存储速度越快但容量越小，片外 HBM 容量大但带宽比片上寄存器低两个数量级。

![GPU 存储层次与 SM 架构示意：多个流式多处理器（SM）各自拥有寄存器文件与 L1 缓存/共享内存，共享片上 L2 缓存，并通过高带宽内存总线连接片外 HBM](/assets/images/gpu-hardware.png)

下表完整对照 `lecture_06.py` 给出的三代 NVIDIA 数据中心旗舰 GPU 关键硬件规格：

| 硬件指标 / Accelerator | A100 | H100 | B200 |
| :--- | :---: | :---: | :---: |
| **SM 数量（`# SMs`）** | 108 | 132 | 148 |
| **寄存器容量（每 SM）** | 256 KB | 256 KB | 256 KB |
| **L1 缓存 + 共享内存（每 SM）** | 192 KB | 256 KB | 256 KB |
| **L2 缓存容量（全卡共享）** | 40 MB | 50 MB | 96–126 MB |
| **HBM 显存容量** | 80 GB | 80 GB | 192 GB |
| **寄存器带宽（估算）** | ~116 TB/s | ~401 TB/s | ~447 TB/s |
| **L1 缓存 + 共享内存带宽（估算）** | ~19 TB/s | ~33 TB/s | ~40 TB/s |
| **L2 缓存带宽（估算）** | ~5–8 TB/s | ~12 TB/s | ~17 TB/s |
| **HBM 显存带宽** | 2 TB/s | 3.35 TB/s | 8 TB/s |

> **硬件规格注记**：L1 与 L2 缓存带宽为公开资料综合估算值（不同测试口径略有差异）。此外，**B200** 在寄存器与共享内存之间还为 Tensor Core 增设了专属片上 **Tensor Memory（TMEM）**，但该层级在常规高级编程模型中对程序员透明，不可直接显式寻址。

### 1.2 三层编程模型：Grid、Thread Block 与 Thread

CUDA 与 PTX 编程模型用三层并发结构抽象物理硬件（参见 [NVIDIA PTX Grid with CTAs 官方图解](https://docs.nvidia.com/cuda/parallel-thread-execution/_images/grid-with-CTAs.png)）：

```text
Grid（对应一次 Kernel Launch，访问全局 HBM）
 ├── Thread Block 0 / CTA 0 ──► 完整调度至单个 SM，块内线程共享同一块 Shared Memory
 │    ├── Warp 0（32 个连续线程，锁步执行）──► 每个 Thread 独享 Registers
 │    └── Warp 1（32 个连续线程，锁步执行）
 ├── Thread Block 1 / CTA 1 ──► 调度至某个 SM
 └── ...
```

| 编程抽象层 | 物理硬件映射 | 访问的典型存储层 | 核心工程职责 |
| :--- | :--- | :--- | :--- |
| **Thread（线程）** | SM 内单条标量/向量执行通道 | 私有 **Registers** | 执行单个或少量元素（粗化后）的计算逻辑 |
| **Thread Block / CTA（线程块）** | 绑定至 **单个 SM** 调度执行 | 块内共享 **Shared Memory** | 承载需要相互通信的线程组（H100/B200 还支持 **Thread Block Clusters** 实现跨块分布式共享内存） |
| **Grid（网格）** | 横跨全卡全部 **SM** 按波次调度 | 全局 **HBM** | 切分整张输入/输出张量的并行作业空间 |

**为什么必须引入“线程块（Thread Block）”这一中间抽象？**
- 对于**逐元素操作（Elementwise）**（如 GeLU：对 $i = 0, \dots, N-1$ 独立计算 $f(i)$），线程间毫无依赖，按 Thread 思考最为自然；
- 对于 **Softmax**（行内求最大值与求和）或 **矩阵乘法（MatMul）**（复用同一行 $A$ 与同一列 $B$），线程之间**必须交换中间数据**。若经由 HBM 通信会遭遇数量级带宽瓶颈，因此必须借助隶属于单个 SM 的高速 **Shared Memory**；
- **Thread Block** 在语义上正是“共享同一块 Shared Memory 的线程集合”，这也决定了单个 Thread Block 必然被整体调度到同一个 SM 上。在后文的 Triton 编程中，我们将直接以 Thread Block 为原生编程单位。

### 1.3 决定实测性能的五大微架构机制

遵循编程模型即可保证计算**正确性（Correctness）**，但 GPU 实测吞吐对底层微架构极度敏感。以下五个硬件交互机制直接决定核函数能否跑满硬件峰值。

#### （1）Warps（线程束）与控制分歧（Control Divergence）

- 在 Thread Block 内部，硬件按每 **32 个连续线程** 为一组打包成一个 **Warp**。例如 64 线程的 Block 由 2 个 Warp 组成：

```text
| TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT | TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT |
| <----------- Warp 0 -----------> | <----------- Warp 1 -----------> |
```

- 同一 Warp 内全部 32 个线程在 SM 上以 **锁步**（Lockstep）方式执行完全相同的指令。
- **控制分歧（Control Divergence）**：若同一 Warp 内的线程遇到条件分支 `if A else B` 且走向不同，SM 无法并发执行两条路径，只能用执行掩码**串行**先跑 `A`、再跑 `B`，造成算力槽位空转：

```text
| AAAAAAAAA....................... |  <-- 第 1 阶段：仅满足 A 的线程执行，其余掩码静默
| .........BBBBBBBBBBBBBBBBBBBBBBB |  <-- 第 2 阶段：仅满足 B 的线程执行，其余掩码静默
```

- **零开销 Warp 切换（Zero-Cost Context Switch）**：一个 SM 同时驻留多个活跃 Warp（所有线程上下文常驻寄存器文件，无需保存/恢复栈帧）。当某 Warp 因等待 HBM 访存而阻塞时，SM 调度器可在**零时钟周期开销**下立即切换到另一就绪 Warp 执行算术指令，从而掩盖片外访存延迟。

#### （2）Warp Occupancy（线程束占用率）与寄存器约束

每个线程可使用 $0 \sim 255$ 个 32 位寄存器。单线程消耗的寄存器越多，受限于 SM 寄存器文件总量（$256\text{ KB} = 65{,}536$ 个 32 位寄存器），同 SM 上可同时驻留的 Block 与 Warp 数量就越少。

<div class="formula-card">
<div class="box-label">单 SM 并发 Block 数与 Warp Occupancy 定量公式</div>

单个 SM 上可并发驻留的 Thread Block 数受限于四项硬资源上限的最小值：

$$N_{\text{blocks/SM}} = \min\!\left( \left\lfloor \frac{R_{\text{SM}}}{T_{\text{block}} \cdot R_{\text{thread}}} \right\rfloor,\; \left\lfloor \frac{S_{\text{SM}}}{S_{\text{block}}} \right\rfloor,\; \left\lfloor \frac{W_{\max}}{T_{\text{block}} / 32} \right\rfloor,\; B_{\max} \right)$$

其中 $R_{\text{SM}}$ 为 SM 寄存器总数（典型值 $65{,}536$），$S_{\text{SM}}$ 为 SM 共享内存容量，$W_{\max}$ 为 SM 最大并发 Warp 数（典型值 $64$），$B_{\max}$ 为 SM 最大并发 Block 数（典型值 $32$）。由此得到线程束占用率：

$$\text{Occupancy} = \frac{N_{\text{blocks/SM}} \cdot (T_{\text{block}} / 32)}{W_{\max}}$$

</div>

代入 `lecture_06.py` 的具体代码与实测 `@inspect` 结果（注：讲义注释先以 64 线程口述示例，紧随其后的可执行代码取 `num_threads_per_block = 128`、`num_registers_per_thread = 160`）：

```python
# What we want to run
num_threads_per_block = 128
num_registers_per_thread = 160

# What hardware offers
max_registers = 65536  # Registers allowed per SM
max_warps = 64         # Concurrent warps allowed per SM

# What we can run at once
assert num_registers_per_thread <= 255
num_registers_per_block = num_threads_per_block * num_registers_per_thread  # 20480
num_blocks = max_registers // num_registers_per_block                       # 3 (受限于寄存器上限)
num_warps = num_blocks * num_threads_per_block / 32                         # 12.0
occupancy = num_warps / max_warps                                           # 0.1875 (18.75%)
```

逐项验证中间步骤：
1. 每 Block 寄存器消耗：$128 \times 160 = 20{,}480$；
2. 寄存器约束下的最大 Block 数：$\lfloor 65{,}536 / 20{,}480 \rfloor = 3$（剩余 $65{,}536 - 61{,}440 = 4{,}096$ 个寄存器不足以容纳第 4 个 Block）；
3. 并发 Warp 数：$3 \times (128 / 32) = 12$；
4. 最终占用率：$\text{Occupancy} = 12 / 64 = 0.1875\;(18.75\%)$。

**重要工程认知**：低 Occupancy **并不必然等于低性能**。如果通过 **线程粗化（Thread Coarsening）** 让每个线程在寄存器内同时持有并处理多个数据元素（例如第 4.3 节 PTX 汇编中单线程并行展开 8 个元素），靠 **指令级并行**（ILP）同样可以填满硬件流水线、跑满 HBM 带宽。

#### （3）Shared Memory Bank Conflicts 与 XOR Swizzling

Shared Memory 在物理上被切分为 **32 个独立存储体（Banks）**，每个 Bank 宽度为 **4 字节（32 bits）**，连续的 4 字节字按模 32 轮询分布：

```text
B00 B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B13 B14 B15 B16 B17 B18 B19 B20 B21 B22 B23 B24 B25 B26 B27 B28 B29 B30 B31
... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ...
... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ...
... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ...
```

每个时钟周期，单个 Bank 只能响应 **一个** 访存地址（同一 Warp 多线程读完全相同的地址会触发免费广播 Broadcast，不构成冲突）。若多个线程同时访问 **同一 Bank 的不同地址**，硬件被迫将这些请求串行化，即发生 **Bank Conflict**。

<div class="formula-card">
<div class="box-label">Bank 映射公式与 XOR Swizzling 无冲突证明</div>

字节地址 $\text{addr}$ 所属的 Bank 编号为：

$$\text{Bank}(\text{addr}) = \left\lfloor \frac{\text{addr}}{4} \right\rfloor \bmod 32$$

对行优先存储的 $32 \times 32$ `float32` 矩阵，元素 $(r, c)$ 的字偏移为 $32r + c$，对应 Bank 为：

$$\text{Bank}(r, c) = (32r + c) \bmod 32 = c \bmod 32$$

- **冲突根源**：同一列 $c$ 的全部 32 行元素都落在同一个 Bank $c$。在矩阵乘 $A @ B$ 中，必须按行读 $A$ 且按列读 $B$；当 Warp 的 32 个线程并发读第 0 列时，全部撞向 `B00`，触发最坏情况 **32-way Bank Conflict**（共享内存有效带宽暴跌至 $1/32$）。
- **XOR Swizzling 解决方案**：存储与读取元素 $(r, c)$ 时，将物理列号映射为按位异或：

$$c_{\text{phys}}(r, c) = c \oplus (r \bmod 32)$$

</div>

{% details 展开证明：为什么 XOR Swizzling 同时保证“按行读”与“按列读”均为零冲突？ %}

集合 $G = \{0, 1, \dots, 31\}$ 在 5 位按位异或运算 $\oplus$ 下构成阿贝尔群（任意元素 $a$ 满足 $a \oplus a = 0$，且平移映射 $x \mapsto x \oplus k$ 是 $G \to G$ 的严格双射）：

1. **按行读取（固定 $r$，$c$ 取遍 $0 \dots 31$）**：
   物理 Bank 为 $(c \oplus (r \bmod 32)) \bmod 32$。由于固定 $r \bmod 32$ 时 $c \mapsto c \oplus (r \bmod 32)$ 是双射，32 个线程精确访问 32 个互不相同的 Bank $\implies$ **零冲突（1-way）**。
2. **按列读取（固定 $c$，$r$ 取遍 $0 \dots 31$）**：
   物理 Bank 为 $(c \oplus r) \bmod 32$。由于固定 $c$ 时 $r \mapsto c \oplus r$ 同样是双射，同列 32 个元素也被精确分散到全部 32 个互不相同的 Bank $\implies$ **零冲突（1-way）**。
3. **对比 Padding（列宽补 1 列，即存成 $32 \times 33$）**：Padding 虽能使同列 Bank 错开为 $(33r + c) \bmod 32 = (r + c) \bmod 32$，但会额外消耗显存/SMEM 容量并破坏 16 字节向量化对齐；而 **XOR Swizzling 零额外空间开销且保持 128-bit 对齐**，因此被 CUTLASS、FlashAttention 与 Triton 编译器广泛采用。

{% enddetails %}

#### （4）Memory Coalescing（HBM 合并访存）

当一个 Warp 的 32 个线程访问 HBM 时，内存控制器会将同一条 **128 字节缓存行（Cache Line）** 内的请求合并为单次显存事务：

```text
M00 M01 M02 M03 M04 M05 M06 M07 M08 M09 M10 M11 M12 M13 M14 M15 M16 M17 M18 M19 M20 M21 M22 M23 M24 M25 M26 M27 M28 M29 M30 M31
M32 M33 M34 M35 M36 M37 M38 M39 M40 M41 M42 M43 M44 M45 M46 M47 M48 M49 M50 M51 M52 M53 M54 M55 M56 M57 M58 M59 M60 M61 M62 M63
```

- **完全合并（Full Coalescing）**：32 个线程读取连续的 32 个 `float32`（$32 \times 4\text{ B} = 128\text{ B}$），恰好命中 1 条 128B 缓存行，**1 次事务**完成，有效带宽利用率 $100\%$。
- **跨步访存代价**：若相邻线程访问步长为 $s$ 个 `float32`（例如按列遍历行主序矩阵），则 32 个线程散布在最多 $\min(s, 32)$ 条不同缓存行中，需发起 $\min(s, 32)$ 次事务，有效 HBM 带宽按 $1/\min(s, 32)$ 比例衰减。

#### （5）Block Occupancy 与波次量化（Wave Quantization）

Grid 中的 Thread Block 按 **波次（Waves）** 调度至全卡所有 SM（参见 [NVIDIA 开发者博客 Wave Quantization 图示](https://developer-blogs.nvidia.com/wp-content/uploads/2019/06/pasted-image-0.png)）。

<div class="formula-card">
<div class="box-label">波次量化（Wave Quantization）与硬件利用率公式</div>

设全卡有 $N_{\text{SM}}$ 个 SM，每个 SM 可并发驻留 $N_{\text{blocks/SM}}$ 个 Block，全 Grid 共启动 $N_{\text{blocks}}$ 个 Block，则单波容量 $C_{\text{wave}} = N_{\text{SM}} \cdot N_{\text{blocks/SM}}$，所需波次数与全卡有效利用率分别为：

$$N_{\text{waves}} = \left\lceil \frac{N_{\text{blocks}}}{C_{\text{wave}}} \right\rceil, \qquad \eta_{\text{wave}} = \frac{N_{\text{blocks}}}{N_{\text{waves}} \cdot C_{\text{wave}}}$$

</div>

代入讲义 B200 示例（$N_{\text{SM}} = 148$，设 $N_{\text{blocks/SM}} = 1$）：若核函数启动 $N_{\text{blocks}} = 160$ 个 Block，第 1 波运行 148 个 Block（全卡满载），剩下 12 个 Block 落入第 2 波，导致其余 **136 个 SM 空转**，波次利用率跌至：

$$\eta_{\text{wave}} = \frac{160}{2 \times 148} \approx \mathbf{54.05\%}$$

**工程对策**：切分 Grid 时尽量让 $N_{\text{blocks}}$ 成为 $N_{\text{SM}}$（或 $C_{\text{wave}}$）的整数倍，或在工业内核中采用 **Persistent Kernel**（固定启动 $C_{\text{wave}}$ 个常驻 Block 循环领取任务块）消除尾部气泡。

---

## 2. 基准测试与性能剖析纪律（`benchmarking_and_profiling`）

任何性能优化都必须严格闭环执行三步曲：
1. **Benchmark & Profile**（先量化端到端耗时与底层耗时分布）；
2. **Make changes**（针对真实瓶颈实施改动）；
3. **Benchmark & Profile again**（复测验证收益并排查回归）。

### 2.1 Benchmarking：精确测量 GPU 端到端耗时与缩放规律

Benchmarking 测量操作的端到端挂钟时间（Wall-clock time），用于回答两个问题：**不同实现谁更快**，以及**耗时如何随张量维度缩放**。除 PyTorch 官方 [`torch.utils.benchmark`](https://pytorch.org/tutorials/recipes/recipes/benchmark.html) 外，`lecture_06.py` 编写了透明的 `benchmark()` 函数并在矩阵乘法上测试维度缩放：

```python
def benchmarking():
    # Benchmark matrix multiplication
    matmul = run_operation2(dim=1024, operation=lambda a, b: a @ b)
    result = benchmark(matmul)  # @inspect result

    # See how timing scales with dimension
    results = {}
    for dim in [256, 512, 1024, 2048, 4096, 8192]:
        results[dim] = benchmark(run_operation2(dim=dim, operation=lambda a, b: a @ b))


def benchmark(run: Callable, num_warmups: int = 1, num_trials: int = 3) -> float:
    """Benchmark `func` by running it `num_trials`.  Return the average time."""
    # Warmup: first times might be slower due to compilation, etc.
    # Since we will run the kernel multiple times, the timing that matters is steady state.
    for _ in range(num_warmups):
        run()
    torch.cuda.synchronize()  # Wait for CUDA threads to finish (important!)

    # Time it for real now!
    times: list[float] = []
    for trial in range(num_trials):  # Do it multiple times to capture variance
        # Use CUDA events for accurate GPU timing (avoid capturing CPU overhead)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()  # Start timing
        run()  # Actually perform computation
        end_event.record()  # End timing

        torch.cuda.synchronize()  # Wait for CUDA threads to finish

        times.append((start_event.elapsed_time(end_event)))

    mean_time = mean(times)
    return mean_time
```

**GPU 微基准测试的三条铁律**：
1. **必须预热（Warmup）**：首次执行掺杂 CUDA Context 初始化、cuBLAS 句柄创建、Triton JIT 编译与显存池冷启动；工程关注的是稳态（Steady-State）性能。
2. **必须显式同步（`torch.cuda.synchronize()`）**：PyTorch CUDA 算子全部**异步入队**——CPU 向 CUDA Stream 压入启动命令即刻返回。若不同步，普通计时器测到的只是微秒级的 Python 派发延迟。
3. **使用 `torch.cuda.Event(enable_timing=True)`**：在 GPU 命令流中插入硬件时间戳，由设备端计数器直接计算起止间隔（`elapsed_time` 返回毫秒 `ms`），避免将宿主端 Python 调度开销混入 GPU 耗时。

**`lecture_06.py` 在 NVIDIA B200 上的实测数据**（`dim=1024` 首次三轮试验 `[0.967 ms, 0.841 ms, 0.910 ms]`，均值 `0.906 ms`）：

| 方阵维度 `dim` | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **平均耗时（ms）** | 0.744 | 0.699 | 0.708 | 0.756 | 2.629 | 17.651 |
| **相邻尺寸倍率** | — | $0.94\times$ | $1.01\times$ | $1.07\times$ | $3.48\times$ | **$6.71\times$** |
| **所处性能区间** | 固定开销平台期 | 固定开销平台期 | 固定开销平台期 | 固定开销平台期 | 过渡区 | **$O(\text{dim}^3)$ 算力主导区** |

当 `dim` 处于 $256 \sim 2048$ 时，端到端耗时几乎恒定在 $0.7\text{ ms}$ 左右（受限于发射与框架固定开销，GPU 远未打满）；当维度从 `4096` 翻倍至 `8192` 时，计算量 $2N^3$ 增长 $8\times$，耗时从 `2.629 ms` 跃升至 `17.651 ms`（约 $6.7\times \sim 8\times$ 立方缩放）。

### 2.2 Profiling：使用 `torch.profiler` 与 Nsight 定位底层内核

Benchmarking 只给“总耗时”，**Profiling（性能剖析）** 揭示“时间具体花在哪个核函数上”以及“框架在底层究竟调用了什么内核”。PyTorch 内置 [PyTorch Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)；而在课程作业 [Assignment 2](../asst2-systems/) 中，将进一步使用 **NVIDIA Nsight Systems（`nsys`）** 观测无观测抖动的完整 CPU/GPU 时间线。

```python
def profiling():
    add_profile = profile(run_operation2(dim=2048, operation=lambda a, b: a + b))
    matmul_profile = profile(run_operation2(dim=2048, operation=lambda a, b: a @ b))
    matmul_profile = profile(run_operation2(dim=128, operation=lambda a, b: a @ b))


def profile(run: Callable, num_warmups: int = 1):
    # Warmup
    for _ in range(num_warmups):
        run()
    torch.cuda.synchronize()

    # Run the code with the profiler
    with torch.profiler.profile(activities=[ProfilerActivity.CUDA],
            experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True)) as prof:
        run()
        torch.cuda.synchronize()

    # Print out table
    table = prof.key_averages().table(sort_by="cuda_time_total",
                                      max_name_column_width=100,
                                      row_limit=10)

    # Append to profiles.txt
    with open("var/profiles.txt", "a") as f:
        f.write(f"Profile at {time.ctime()}:\n")
        f.write(table)
        f.write("\n\n")
    return table
```

三组操作在 B200 上的实测关键核函数与耗时对比如下：

| 测试算子 | 底层实际调用的 CUDA 核函数 | Self CUDA 耗时 | 关键观察 |
| :--- | :--- | :---: | :--- |
| **`add(dim=2048)`** | `at::native::vectorized_elementwise_kernel<4, CUDAFunctor_add<float>, ...>` | `4.833 us` | 4 路向量化逐元素核函数 |
| **`matmul(dim=2048)`** | `cutlass3x_sm100_simt_sgemm_f32_..._64x64x16_1x1x1_3_nnn_align1_bias_f32_relu` | `330.366 us` | 选用 `64x64x16` 大分块 Tile |
| **`matmul(dim=128)`** | `cutlass3x_sm100_simt_sgemm_f32_..._32x32x16_1x1x1_3_nnn_align1_bias_f32_relu` | `4.544 us` | 小矩阵自动路由至 `32x32x16` 小 Tile |

**如何像系统工程师一样解码核函数名称？** 以 `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x64x16_1x1x1_3_nnn_align1_bias_f32_relu` 为例：
- `cutlass3x`：NVIDIA 官方高性能线性代数模板库 CUTLASS 3.x；
- `sm100`：目标架构为 **NVIDIA Blackwell（B200）**；
- `simt_sgemm` / `f32`：FP32 单精度 SIMT 矩阵乘；
- `64x64x16`：Thread Block 所采用的 $(B_M, B_N, B_K)$ 分块（Tile）尺寸（小矩阵 `dim=128` 自动切换为 `32x32x16` 以增加 Block 数、减轻波次量化）。

{% details 展开查看 B200 实测三份完整 torch.profiler 原表（add / matmul 2048 / matmul 128） %}

**1. `add(dim=2048)`**

```text
----------------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                                                                                Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls  
----------------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<...         0.00%       0.000us         0.00%       0.000us       0.000us       4.833us       100.00%       4.833us       4.833us             1  
                                                                             Activity Buffer Request        97.09%       1.961ms        97.09%       1.961ms       1.961ms       0.000us         0.00%       0.000us       0.000us             1  
                                                                                    cudaLaunchKernel         2.19%      44.216us         2.19%      44.216us      44.216us       0.000us         0.00%       0.000us       0.000us             1  
                                                                               cudaDeviceSynchronize         0.72%      14.478us         0.72%      14.478us       7.239us       0.000us         0.00%       0.000us       0.000us             2  
----------------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 2.019ms
Self CUDA time total: 4.833us
```

**2. `matmul(dim=2048)`**

```text
--------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                                                                        Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls  
--------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
    cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x64x16_1x1x1_3_nnn_align1_bias_f32_relu         0.00%       0.000us         0.00%       0.000us       0.000us     330.366us       100.00%     330.366us     330.366us             1  
                                                                            cuLaunchKernelEx         1.30%      24.828us        99.23%       1.896ms       1.896ms       0.000us         0.00%       0.000us       0.000us             1  
                                                                     Activity Buffer Request        97.93%       1.871ms        97.93%       1.871ms       1.871ms       0.000us         0.00%       0.000us       0.000us             1  
                                                                       cudaDeviceSynchronize         0.77%      14.746us         0.77%      14.746us       7.373us       0.000us         0.00%       0.000us       0.000us             2  
--------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 1.910ms
Self CUDA time total: 330.366us
```

**3. `matmul(dim=128)`**

```text
--------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                                                                        Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls  
--------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
    cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_32x32x16_1x1x1_3_nnn_align1_bias_f32_relu         0.00%       0.000us         0.00%       0.000us       0.000us       4.544us       100.00%       4.544us       4.544us             1  
                                                                            cuLaunchKernelEx         1.48%      27.125us        99.19%       1.822ms       1.822ms       0.000us         0.00%       0.000us       0.000us             1  
                                                                     Activity Buffer Request        97.72%       1.795ms        97.72%       1.795ms       1.795ms       0.000us         0.00%       0.000us       0.000us             1  
                                                                       cudaDeviceSynchronize         0.81%      14.796us         0.81%      14.796us       7.398us       0.000us         0.00%       0.000us       0.000us             2  
--------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 1.837ms
Self CUDA time total: 4.544us
```

{% enddetails %}

<div class="intuition-box">
<div class="box-label">Profiler 读表排雷与三类瓶颈诊断</div>

观察上述原表会发现每张表都有一行占 CPU 时间 $84\% \sim 98\%$（约 `1.4–1.9 ms`）的 `Activity Buffer Request`。这是 PyTorch CUPTI Profiler 首次申请追踪缓冲区的 **观测仪器自身开销**，生产运行并不存在！分析时应直接盯住 **核函数名称、`Self CUDA` 耗时与 `# of Calls`（调用次数）**，按三类瓶颈归因：

| 瓶颈形态 | 实测特征 | GPU 时间线表现 | 工程对策 |
| :--- | :--- | :--- | :--- |
| **Launch-Bound（发射受限）** | `matmul(dim=128)` 仅执行 `4.54 us`，小维度耗时平直在 `0.7 ms` | 核函数极短、GPU 流中充斥空闲气泡，CPU 发射跟不上 | 算子融合、CUDA Graphs 整图捕获、增大 Batch |
| **Memory-Bound（带宽受限）** | `naive_gelu` 发射 9 个核、`3.384 ms` vs 融合版 `304.64 us` | GPU 持续忙碌，但 SM 算术管线空等 HBM 128B 缓存行 | **Kernel Fusion** 消除中间结果 HBM 往返、提高数据复用 |
| **Compute-Bound（算力受限）** | `matmul(4096 -> 8192)` 呈 $6.7\times \sim 8\times$ 立方增长 | Tensor Core / SIMT 持续满载 | 低精度（BF16/FP8）Tensor Core + 更优 Tiling |

</div>

---

## 3. 算子融合解剖：GeLU 基准对比与 Roofline 验算（`naive_vs_builtin_vs_compiled_gelu`）

我们用 [GeLU 激活函数](https://pytorch.org/docs/stable/generated/torch.nn.GELU.html) 的 `tanh` 近似形式检验算子融合的真实收益：

$$\mathrm{GeLU}(x) \approx 0.5 \cdot x \cdot \left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\, x^3\right)\right)\right), \qquad \sqrt{\frac{2}{\pi}} \approx 0.79788456$$

对比三种实现：（1）PyTorch 原生运算符逐项拼接的 `naive_gelu`；（2）PyTorch 内置融合核 `builtin_gelu`；（3）对朴素实现套用 `torch.compile` 得到的 `compiled_gelu`：

```python
def naive_gelu(x: torch.Tensor):
    # tanh approximation to the gelu activation function
    return 0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))


def builtin_gelu(x: torch.Tensor):
    # PyTorch's built-in GeLU with the tanh approximation
    return torch.nn.functional.gelu(x, approximate="tanh")


def naive_vs_builtin_vs_compiled_gelu():
    x = torch.tensor([1.])  # y1 = y2 = y3 = tensor([0.84119201])

    # 1. Implementation naively from scratch in PyTorch (non-fused)
    y1 = naive_gelu(x)

    # 2. Built-in PyTorch implementation (fused)
    y2 = builtin_gelu(x)
    check_equal_1d(naive_gelu, builtin_gelu)  # Check it works

    # 3. Use PyTorch compiler on the naive implementation
    compiled_gelu = torch.compile(naive_gelu)
    y3 = compiled_gelu(x)
    check_equal_1d(naive_gelu, compiled_gelu)  # Compilation shouldn't change semantics

    # Benchmarking (dim = 16384 -> 16384 x 16384 tensor)
    naive_time = benchmark(run_operation1(dim=16384, operation=naive_gelu))
    builtin_time = benchmark(run_operation1(dim=16384, operation=builtin_gelu))
    compiled_time = benchmark(run_operation1(dim=16384, operation=compiled_gelu))

    # Profiling
    naive_gelu_profile = profile(run_operation1(dim=16384, operation=naive_gelu))
    builtin_gelu_profile = profile(run_operation1(dim=16384, operation=builtin_gelu))
    compiled_gelu_profile = profile(run_operation1(dim=16384, operation=compiled_gelu))
```

### 3.1 B200 实测基准与 Profiler 对比（`16384 x 16384`, FP32）

| 实现方式 | 端到端基准耗时 | Profiler Self CUDA 耗时 | 发射 CUDA 核数 | 底层核心核函数 | 相对 `naive` CUDA 加速 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **`naive_gelu`** | `3.833 ms` | **`3.384 ms`** | **9 次** | 5 类分散逐元素核函数 | $1.0\times$ |
| **`builtin_gelu`** | `0.731 ms` | **`304.640 us`** | **1 次** | `GeluCUDAKernelImpl` | **$11.1\times$** |
| **`compiled_gelu`** | `1.083 ms` | **`342.178 us`** | **1 次** | `triton_poi_fused_add_mul_tanh_0` | **$9.9\times$** |

注意 `compiled_gelu` 底层生成的核函数名 **`triton_poi_fused_add_mul_tanh_0`** —— `torch.compile`（TorchInductor 后端）正是通过自动编译出一个 **Triton 融合核函数** 实现了近 $10\times$ 提速！

{% details 展开查看 B200 实测三份完整 torch.profiler 原表（naive_gelu / builtin_gelu / compiled_gelu） %}

**1. `naive_gelu`**

```text
----------------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                                                                                Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls  
----------------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<float, float, float, ...         0.00%       0.000us         0.00%       0.000us       0.000us       1.378ms        40.71%       1.378ms     459.243us             3  
void at::native::vectorized_elementwise_kernel<4, at::native::AUnaryFunctor<float, float, float, ...         0.00%       0.000us         0.00%       0.000us       0.000us     926.785us        27.39%     926.785us     308.928us             3  
void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<...         0.00%       0.000us         0.00%       0.000us       0.000us     460.800us        13.62%     460.800us     460.800us             1  
void at::native::vectorized_elementwise_kernel<4, at::native::tanh_kernel_cuda(at::TensorIterator...         0.00%       0.000us         0.00%       0.000us       0.000us     309.632us         9.15%     309.632us     309.632us             1  
void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add<float>, std::...         0.00%       0.000us         0.00%       0.000us       0.000us     309.280us         9.14%     309.280us     309.280us             1  
                                                                             Activity Buffer Request        24.65%       1.372ms        24.65%       1.372ms       1.372ms       0.000us         0.00%       0.000us       0.000us             1  
                                                                                    cudaLaunchKernel        23.63%       1.315ms        23.63%       1.315ms     146.136us       0.000us         0.00%       0.000us       0.000us             9  
                                                                               cudaDeviceSynchronize        51.72%       2.879ms        51.72%       2.879ms       1.439ms       0.000us         0.00%       0.000us       0.000us             2  
----------------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 5.566ms
Self CUDA time total: 3.384ms
```

**2. `builtin_gelu`**

```text
----------------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                                                                                                Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls  
----------------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
void at::native::vectorized_elementwise_kernel<4, at::native::GeluCUDAKernelImpl(at::TensorIterat...         0.00%       0.000us         0.00%       0.000us       0.000us     304.640us       100.00%     304.640us     304.640us             1  
                                                                             Activity Buffer Request        84.27%       1.618ms        84.27%       1.618ms       1.618ms       0.000us         0.00%       0.000us       0.000us             1  
                                                                                    cudaLaunchKernel        15.15%     291.008us        15.15%     291.008us     291.008us       0.000us         0.00%       0.000us       0.000us             1  
                                                                               cudaDeviceSynchronize         0.57%      10.983us         0.57%      10.983us       5.492us       0.000us         0.00%       0.000us       0.000us             2  
----------------------------------------------------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 1.920ms
Self CUDA time total: 304.640us
```

**3. `compiled_gelu`**

```text
-----------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                               Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls  
-----------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
    triton_poi_fused_add_mul_tanh_0         0.00%       0.000us         0.00%       0.000us       0.000us     342.178us       100.00%     342.178us     342.178us             1  
            Activity Buffer Request        87.65%       1.652ms        87.65%       1.652ms       1.652ms       0.000us         0.00%       0.000us       0.000us             1  
                     cuLaunchKernel        11.77%     221.966us        11.77%     221.966us     221.966us       0.000us         0.00%       0.000us       0.000us             1  
              cudaDeviceSynchronize         0.58%      10.907us         0.58%      10.907us       5.454us       0.000us         0.00%       0.000us       0.000us             2  
-----------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 1.885ms
Self CUDA time total: 342.178us
```

{% enddetails %}

### 3.2 逐操作追踪：为什么 `naive_gelu` 精确发射 9 个核函数？

在 PyTorch Eager 模式下，表达式 `0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))` 按运算符求值顺序逐个发射 CUDA 核，且每一步都把中间张量写回 HBM、下一步再从 HBM 读出：

| 步序 | 子表达式 | 触发的 CUDA Kernel 类型 | HBM 读次数 | HBM 写次数 | B200 单次实测均值 |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | `t1 = 0.044715 * x` | `AUnaryFunctor`（第 1 次） | 1 | 1 | ~309 us |
| 2 | `t2 = t1 * x` | `BinaryFunctor`（第 1 次） | 2 | 1 | ~459 us |
| 3 | `t3 = t2 * x` | `BinaryFunctor`（第 2 次） | 2 | 1 | ~459 us |
| 4 | `t4 = x + t3` | `CUDAFunctor_add` | 2 | 1 | 461 us |
| 5 | `t5 = 0.79788456 * t4` | `AUnaryFunctor`（第 2 次） | 1 | 1 | ~309 us |
| 6 | `t6 = torch.tanh(t5)` | `tanh_kernel_cuda` | 1 | 1 | 310 us |
| 7 | `t7 = 1 + t6` | `CUDAFunctorOnSelf_add` | 1 | 1 | 309 us |
| 8 | `t8 = 0.5 * x` | `AUnaryFunctor`（第 3 次） | 1 | 1 | ~309 us |
| 9 | `y = t8 * t7` | `BinaryFunctor`（第 3 次） | 2 | 1 | ~459 us |
| **合计** | **未融合 `naive_gelu`** | **9 个独立核函数** | **13 次读** | **9 次写** | **`3.384 ms`** |
| **对比** | **融合核函数** | **1 个融合核函数** | **1 次读** | **1 次写** | **`0.305–0.342 ms`** |

观察表中的单次耗时规律：**1 读 + 1 写**（2 趟 HBM）的核函数统一耗时 **`~309 us`**，**2 读 + 1 写**（3 趟 HBM）的核函数统一耗时 **`~460 us`**（精确为 $3/2 \times 309\ \mu\text{s} = 463.5\ \mu\text{s}$）——甚至复杂的超越函数 `tanh` 也和最简单的 `+ 1` 一样都是 `309 us`！这铁证如山地说明算术指令在片上几乎免费，耗时完全被 HBM 读写趟数锁定。

```text
[情形 A：未融合 naive_gelu —— 9 次发射 + 22 趟 HBM 搬运与发射间隙]
CPU Thread: [Launch k1][Launch k2]...[Launch k9]───► cudaDeviceSynchronize (阻塞等待 2.88 ms)
                │          │             │
GPU Stream:     ▼          ▼             ▼
            [k1:309us]─[k2:459us]─...─[k9:459us]  (Self CUDA: 3.384 ms, 端到端: 3.833 ms)

[情形 B：融合 builtin / compiled —— 1 次发射 + 2 趟 HBM 搬运]
CPU Thread: [Launch 1 fused kernel]───► cudaDeviceSynchronize
                │
GPU Stream:     ▼
            [==== 1R -> 寄存器内完成全部 9 步 -> 1W (305–342 us) ====]
```

### 3.3 Roofline 定量验算

<div class="formula-card">
<div class="box-label">GeLU 在 B200（HBM = 8 TB/s）上的理论耗时下界推导</div>

输入张量为 `16384 x 16384` 的 `float32` 矩阵，元素总数 $N = 2^{28} = 268{,}435{,}456$，单张量体积：

$$S = 2^{28} \times 4\text{ bytes} = 1.0737 \times 10^9\text{ bytes} \approx 1.074\text{ GB}$$

1. **融合实现（`1R + 1W = 2` 趟，8 字节/元素）**：
   - 总 HBM 流量：$2 \times 1.074\text{ GB} = 2.147\text{ GB}$；
   - 算术强度：GeLU 约 $12\text{ FLOPs/elem}$，故 $\text{AI} \approx 12 / 8 = 1.5\text{ FLOP/Byte}$，远低于 B200 脊点（$> 200\text{ FLOP/Byte}$），绝对处于 **Memory-Bound**；
   - 理论耗时下界：
     $$T_{\min}^{\text{fused}} = \frac{2.147\text{ GB}}{8000\text{ GB/s}} \approx \mathbf{268.4\ \mu\text{s}}$$
   - **实测对比**：`builtin_gelu` 跑出 `304.64 us`（达到硬件理论极限的 **$88.1\%$**），`compiled_gelu` 跑出 `342.18 us`（达到 **$78.4\%$**）。

2. **未融合实现（`13R + 9W = 22` 趟，88 字节/元素，流量放大 $11\times$）**：
   - 总 HBM 流量：$22 \times 1.074\text{ GB} = 23.62\text{ GB}$；
   - 理论耗时下界：
     $$T_{\min}^{\text{unfused}} = \frac{23.62\text{ GB}}{8000\text{ GB/s}} \approx \mathbf{2.953\text{ ms}}$$
   - **实测对比**：`naive_gelu` 的 Self CUDA 耗时 `3.384 ms`（有效带宽利用率 $87.3\%$），理论预测与实测吻合度极高。

</div>

---

## 4. GPU 编程范式对比与手写 Triton GeLU + PTX 解剖（`triton_introduction` & `triton_gelu_example`）

### 4.1 四大开发路径全景对比

理解 `torch.compile` 后端为何生成 Triton 之后，我们从编程粒度与硬件控制成本对比四条 GPU 开发路线：

| 对比维度 | PyTorch Eager | `torch.compile`（TorchInductor） | 手写 CUDA C++（`load_inline`） | 手写 Triton（`@triton.jit`） |
| :--- | :--- | :--- | :--- | :--- |
| **编程抽象单位** | 张量算子（Tensor Op） | 自动捕获算子图并融合 | **单个 Thread**（细粒度 SIMT） | **整个 Thread Block**（块级 SPMD） |
| **算子融合方式** | 无融合，中间结果落 HBM | 自动生成 `triton_poi_fused_*` | 在单 `__global__` 核内手动融合 | 在单 `@triton.jit` 块内手动融合 |
| **访存合并与向量化** | 仅单算子内部向量化 | 编译器自动向量化 | 需手写 `float4` 强转与尾部对齐 | **自动合并访存与向量化**（`v4.b32`） |
| **Shared Memory 管理** | 不透明 | 编译器自动调度 | 需手写 `__shared__`、Swizzle 与 `__syncthreads()` | 编译器自动管理 SMEM 与消除冲突 |
| **心智模型与适用场景** | 原型开发、直接调用 cuBLAS | 80% 常规模型加速首选 | 榨干 SASS / TMA / WMMA（如 cuBLAS、FA-3） | 自定义融合算子（FlashAttention-2、Norm、RoPE） |

{% details 工程对照：手写 CUDA C++ (load_inline) 实现等价 cuda_gelu 完整代码 %}

使用 PyTorch 的 `torch.utils.cpp_extension.load_inline` 可在 Python 中即时编译手写 CUDA C++ 核函数，直观感受 **Thread 级编程** 与 **Triton 块级编程** 的差异：

```python
from torch.utils.cpp_extension import load_inline

cuda_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void cuda_gelu_kernel(const float* __restrict__ x, float* __restrict__ y, int num_elements) {
    // Thread 级视角：显式计算单个物理线程对应的全局下标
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

CUDA 版本中若要开启 `float4` 向量化读写和 8 路线程粗化，开发者必须手动处理指针 16 字节对齐、`reinterpret_cast<const float4*>` 与尾部余数分支；而下面的 Triton 仅需 15 行块级代码即可由编译器全自动生成同等质量的向量化 PTX。

{% enddetails %}

### 4.2 手写 Triton GeLU：块级切分、掩码与 `tanh` 展开

Triton 的统一心智模型非常清晰：**以 Thread Block 为单位，从 HBM 载入一个数据块到片上 $\to$ 完成全部融合计算 $\to$ 一次性写回 HBM**。

将长度为 `num_elements` 的连续一维张量按 `BLOCK_SIZE = 1024` 切块（对 `num_elements = 8192`，`num_blocks = triton.cdiv(8192, 1024) = 8`）：

```text
| T T T T T T T T | T T T T T T T T | T T T T T T T T | T T T T T T T T |
|    Block 0      |    Block 1      |     Block 2     |     Block 3     |
```

完整实现（对应 `lecture_06.py` 第 318–390 行）：

```python
def triton_gelu_example():
    x = torch.randn(8192, device=cuda_if_available())
    y = triton_gelu(x)

    check_equal_1d(triton_gelu, naive_gelu)  # Check for correctness


def triton_gelu(x: torch.Tensor):
    # Check input
    assert x.is_cuda
    assert x.is_contiguous()

    # Allocate output tensor
    y = torch.empty_like(x)

    # Determine grid (elements divided into blocks)
    num_elements = x.numel()  # 8192
    BLOCK_SIZE = 1024         # Number of elements per block
    num_blocks = triton.cdiv(num_elements, BLOCK_SIZE)  # 8

    # Launch the kernel
    kernel = triton_gelu_kernel[(num_blocks,)](x, y, num_elements, BLOCK_SIZE=BLOCK_SIZE)

    # Write out PTX (look at this later)
    output_ptx("triton_gelu", kernel)

    return y


@triton.jit
def triton_gelu_kernel(x_ptr, y_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    # Input starts at `x_ptr`
    # Output starts at `y_ptr`

    pid = tl.program_id(axis=0)      # Identifies the block
    start = pid * BLOCK_SIZE         # Starting index of this block

    # Indices where this thread block should operate
    offsets = start + tl.arange(0, BLOCK_SIZE)

    # Don't read/write past the end of the tensor
    mask = offsets < num_elements

    # Read
    x = tl.load(x_ptr + offsets, mask=mask)

    # Approx gelu is 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # Compute (tl.tanh doesn't exist, use tanh(a) = (exp(2a) - 1) / (exp(2a) + 1))
    a = 0.79788456 * (x + 0.044715 * x * x * x)
    exp = tl.exp(2 * a)
    tanh = (exp - 1) / (exp + 1)
    y = 0.5 * x * (1 + tanh)

    # Store
    tl.store(y_ptr + offsets, y, mask=mask)
```

**数学细节说明**：由于基础 `triton.language` 模块没有内置 `tl.tanh`，讲义利用双曲正切定义做分子分母同乘 $e^a$ 展开：

$$\tanh(a) = \frac{e^{a} - e^{-a}}{e^{a} + e^{-a}} = \frac{e^{2a} - 1}{e^{2a} + 1}$$

> **数值稳定性提示**：该教学展开式在常规激活值范围内精度完好，但当 $x > 10.1$ 时 $2a > 88.72$ 会令 FP32 `tl.exp(2 * a)` 上溢为 `inf`，触发 `(inf - 1) / (inf + 1) = NaN`（第 8 节自测题 4 给出了零溢出的生产改写式）。

### 4.3 逐行解剖 Triton 生成的 PTX 汇编（`var/triton_gelu-ptx.txt`）

Triton 经由 LLVM NVPTX 后端将 `@triton.jit` 编译为虚拟汇编 **PTX（Parallel Thread Execution）**，再由 NVIDIA 驱动进一步编译为芯片原生 SASS 机器码。查看本讲导出的真实 [`var/triton_gelu-ptx.txt`](https://github.com/stanford-cs336/lectures/blob/main/var/triton_gelu-ptx.txt)（目标架构 Blackwell `sm_100a`），可以看到编译器在背后自动施加的硬件级优化：

```ptx
.version 8.8
.target sm_100a
.address_size 64

.visible .entry triton_gelu_kernel(
    .param .u64 .ptr .global .align 1 triton_gelu_kernel_param_0,  // x_ptr
    .param .u64 .ptr .global .align 1 triton_gelu_kernel_param_1,  // y_ptr
    .param .u32 triton_gelu_kernel_param_2,                        // num_elements
    ...
)
.reqntid 128                                // 每 Block 仅启动 128 个物理线程（4 个 Warp）！
{
    .reg .pred  %p<3>;                      // 谓词寄存器（用于边界 mask）
    .reg .b32   %r<121>;                    // 32 位通用/浮点寄存器
    .reg .b64   %rd<8>;                     // 64 位全局指针地址寄存器

    ld.param.b64    %rd5, [triton_gelu_kernel_param_0];
    ld.param.b64    %rd6, [triton_gelu_kernel_param_1];
    mov.u32         %r17, %ctaid.x;         // pid = tl.program_id(axis=0)
    shl.b32         %r18, %r17, 10;         // start = pid * 1024 (左移 10 位)
    ld.param.b32    %r19, [triton_gelu_kernel_param_2];
    mov.u32         %r20, %tid.x;           // 物理线程号 tid ∈ [0, 127]
    shl.b32         %r21, %r20, 2;          // tid * 4
    and.b32         %r22, %r21, 508;        // (tid * 4) & 0x1FC，步进覆盖 [0..511]
    or.b32          %r23, %r22, %r18;       // 第 1 组 float4 起始下标: pid*1024 + tid*4
    or.b32          %r24, %r23, 512;        // 第 2 组 float4 起始下标: pid*1024 + tid*4 + 512
    setp.lt.s32     %p1, %r23, %r19;        // mask 1: offsets_1 < num_elements
    setp.lt.s32     %p2, %r24, %r19;        // mask 2: offsets_2 < num_elements
    mul.wide.s32    %rd7, %r23, 4;          // 字节偏移 = 元素下标 * 4
    add.s64         %rd1, %rd5, %rd7;       // 第 1 组地址 x_ptr + byte_offset
    add.s64         %rd2, %rd1, 2048;       // 第 2 组地址 (+ 512 * 4 = +2048 字节)

    // 1. 向量化全局内存读取：单线程两条指令读入 8 个 float32（32 字节）
    @%p1 ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];
    @%p2 ld.global.v4.b32 { %r5, %r6, %r7, %r8 }, [ %rd2 + 0 ];

    // 2. 8 路完全展开的寄存器内算术流水线（以下列出第 1 路，%r2..%r8 完全镜像展开）
    mul.f32         %r25, %r1, 0f3D372713;  // 0.044715f * x
    mul.f32         %r33, %r25, %r1;        // 0.044715f * x^2
    fma.rn.f32      %r41, %r33, %r1, %r1;   // x + 0.044715f * x^3（单条 FMA 融合乘加）
    mul.f32         %r49, %r41, 0f3F4C422A; // a = 0.79788456f * (...)
    fma.rn.f32      %r57, %r41, 0f3F4C422A, %r49; // 2 * a
    mul.f32         %r65, %r57, 0f3FB8AA3B; // (2 * a) * log2(e)，0x3FB8AA3B ≈ 1.442695f
    ex2.approx.f32  %r66, %r65;             // 硬件特殊函数单元计算 2^(2a * log2(e)) = exp(2a)
    add.f32         %r81, %r66, 0fBF800000; // exp - 1.0f
    add.f32         %r89, %r66, 0f3F800000; // exp + 1.0f
    div.full.f32    %r97, %r81, %r89;       // tanh = (exp - 1) / (exp + 1)
    mul.f32         %r105, %r1, 0f3F000000; // 0.5f * x
    add.f32         %r113, %r97, 0f3F800000;// 1.0f + tanh
    mul.f32         %r9, %r105, %r113;      // y = 0.5f * x * (1 + tanh)

    // 3. 向量化全局内存写回：8 个输出元素两次 v4 写回 HBM
    add.s64         %rd3, %rd6, %rd7;
    add.s64         %rd4, %rd3, 2048;
    @%p1 st.global.v4.b32 [ %rd3 + 0 ], { %r9, %r10, %r11, %r12 };
    @%p2 st.global.v4.b32 [ %rd4 + 0 ], { %r13, %r14, %r15, %r16 };
    ret;
}
```

<div class="formula-card">
<div class="box-label">PTX 汇编印证的四项底层编译器机制</div>

1. **自动 8 路线程粗化（Thread Coarsening）**：虽然代码设置了 `BLOCK_SIZE = 1024`，但 PTX 头部 `.reqntid 128` 仅分配 128 个物理线程（4 个 Warp），因此每个线程同时处理 $1024 / 128 = \mathbf{8}$ 个元素（寄存器 `%r1..%r8` 8 路并行流水），大幅提升指令级并行度并摊薄地址计算开销。
2. **128-bit 宽位向量化与 100% 合并访存**：每个线程通过两条 `ld.global.v4.b32` 分别加载 4 个连续 `float32`（16 字节）。对单个 Warp（32 线程）而言，第一条 `v4` 恰好读取连续的 $32 \times 16 = 512$ 字节（精准对齐 4 条 128B 缓存行），零带宽浪费。
3. **寄存器与索引映射**：`%ctaid.x` 对应 `tl.program_id(0)`，`%tid.x` 为块内物理线程序号，`%r*` / `%f*` 承载标量数据，`%p*` 谓词寄存器无分支地实现边界 `mask` 保护（不产生控制分歧）。
4. **超越函数硬件降阶**：NVIDIA GPU 特殊函数单元（SFU）原生提供以 2 为底的快速指数指令 `ex2.approx.f32`，因此编译器自动用 IEEE-754 常量 `0f3FB8AA3B`（$\log_2 e \approx 1.44269504$）完成换底：$e^{2a} = 2^{(2a) \cdot \log_2 e}$。

</div>

---

## 5. 归约算子实战：Triton Softmax 与 Tiled Row Sum

GeLU 属于零通信的逐元素算子；从本节开始，我们进入需要 **跨元素聚合（Reduction）** 的两大基础模式：整行可放入单块的 **Fused Softmax**，以及整行超出单块容量的 **Tiled Row Sum**。

### 5.1 单块融合 Softmax（`triton_softmax_example`）

在注意力权重归一化与词表概率分布输出中，Softmax 对二维矩阵 $X \in \mathbb{R}^{M \times N}$ 的每一行独立做指数化与归一化（参考 [Triton 官方 Fused Softmax 教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)）：

```text
[0  0  0   ]   =>   [1/3  1/3  1/3]
[1  1  -inf]   =>   [1/2  1/2  0  ]
```

#### 数值稳定性与平移不变性推导

对于任意一行向量 $x = (x_1, \dots, x_N)$，令行最大值 $m = \max_j x_j$，直接计算 $e^{x_i}$ 极易发生 FP32 上溢（$\max \text{FP32} \approx 3.40 \times 10^{38} \approx e^{88.72}$）。利用指数函数的平移不变性：

$$\mathrm{softmax}(x)_i = \frac{e^{x_i}}{\sum_{j=1}^N e^{x_j}} = \frac{e^{-m} \cdot e^{x_i}}{e^{-m} \cdot \sum_{j=1}^N e^{x_j}} = \frac{e^{x_i - m}}{\sum_{j=1}^N e^{x_j - m}}$$

因为 $x_i - m \le 0$，所有指数项严格落在 $(0, 1]$ 区间内，且至少有一项等于 $e^0 = 1$，彻底杜绝上溢与分母下溢归零。以 `lecture_06.py` 测试样本 `[[5., 5, 5], [0, 0, 100]]` 为例：
- 若不减最大值，第二行 $e^{100} \approx 2.69 \times 10^{43} > 3.40 \times 10^{38}$，直接上溢为 `inf / inf = NaN`；
- 减去最大值 $100$ 后变为 `[-100, -100, 0]`，$e^{-100} \approx 3.72 \times 10^{-44}$ 落在 FP32 次正规数区间（量化为 `3.78350585e-44`），输出精确为 `[[0.33333334, 0.33333334, 0.33333334], [3.78350585e-44, 3.78350585e-44, 1.0]]`。

#### 朴素 PyTorch 实现的 HBM 访存账本

```python
def naive_softmax(x: torch.Tensor):
    # M: number of rows, N: number of columns
    M, N = x.shape

    # Compute the max of each row (MN reads, M writes)
    x_max = x.max(dim=1)[0]

    # Subtract off the max (MN + M reads, MN writes)
    x = x - x_max[:, None]

    # Exponentiate (MN reads, MN writes)
    numerator = torch.exp(x)

    # Compute normalization constant (MN reads, M writes)
    denominator = numerator.sum(dim=1)

    # Normalize (MN reads, MN writes)
    y = numerator / denominator[:, None]

    # Total: 5MN + M reads, 3MN + 2M writes
    # In principle, should have MN reads, MN writes (speedup of 4x!)
    return y
```

逐行核对 HBM 读写流量：

| 步骤 | PyTorch 语句 | HBM 读元素数 | HBM 写元素数 | 说明 |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `x_max = x.max(dim=1)[0]` | $MN$ | $M$ | 扫描 $X$，写出长度 $M$ 的行最大值 |
| 2 | `x = x - x_max[:, None]` | $MN + M$ | $MN$ | 读 $X$ 与 `x_max`，写出偏移矩阵 |
| 3 | `numerator = torch.exp(x)` | $MN$ | $MN$ | 读矩阵求指数，写出分子矩阵 |
| 4 | `denominator = numerator.sum(dim=1)` | $MN$ | $M$ | 读分子矩阵求行和，写出分母向量 |
| 5 | `y = numerator / denominator[:, None]` | $MN + M$ | $MN$ | 读分子与分母（讲义注释略去该步 $+M$），写出结果 |
| **合计** | **`naive_softmax`（未融合）** | **$5MN + 2M$**（讲义简记 $5MN+M$） | **$3MN + 2M$** | **总流量 $\approx 8MN$** |
| **对比** | **`triton_softmax`（单块融合）** | **$MN$** | **$MN$** | **总流量 $= 2MN$（$4\times$ 带宽收益！）** |

#### 单块整行融合核函数 `triton_softmax_kernel`

当列数 $N$ 可以放入单个 Thread Block 时，启动 `num_blocks = M` 个程序实例，让第 `row_idx` 个 Block 负责完整载入并处理第 `row_idx` 行：

![Triton 融合 Softmax 单程序实例处理单行的流水线示意：每个程序实例处理一行，经 tl.load 载入片上完成减最大值、指数与求和归约后单次 tl.store 写回 HBM](/assets/images/triton-softmax.png)

```python
def triton_softmax_example():
    x = torch.tensor([
        [5., 5, 5],
        [0, 0, 100],
    ], device=cuda_if_available())
    y1 = naive_softmax(x)
    y2 = triton_softmax(x)

    # Check our implementations are correct
    check_equal_2d(pytorch_softmax, naive_softmax)
    check_equal_2d(pytorch_softmax, triton_softmax)


def triton_softmax(x: torch.Tensor):
    # Allocate output tensor
    y = torch.empty_like(x)

    # Determine grid
    M, N = x.shape                          # Number of rows x number of columns
    block_size = triton.next_power_of_2(N)  # Each block contains all the columns
    num_blocks = M                          # Each block is a row

    # Launch kernel
    triton_softmax_kernel[(M,)](
        x_ptr=x, y_ptr=y,
        x_row_stride=x.stride(0), y_row_stride=y.stride(0),
        num_cols=N, BLOCK_SIZE=block_size
    )

    return y


@triton.jit
def triton_softmax_kernel(x_ptr, y_ptr, x_row_stride, y_row_stride, num_cols, BLOCK_SIZE: tl.constexpr):
    assert num_cols <= BLOCK_SIZE

    # Process each row independently
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)

    # Read from global memory
    x_start_ptr = x_ptr + row_idx * x_row_stride
    x_ptrs = x_start_ptr + col_offsets
    x_row = tl.load(x_ptrs, mask=col_offsets < num_cols, other=float("-inf"))

    # Compute
    x_row = x_row - tl.max(x_row, axis=0)
    numerator = tl.exp(x_row)
    denominator = tl.sum(numerator, axis=0)
    y_row = numerator / denominator

    # Write back to global memory
    y_start_ptr = y_ptr + row_idx * y_row_stride
    y_ptrs = y_start_ptr + col_offsets
    tl.store(y_ptrs, y_row, mask=col_offsets < num_cols)
```

**两处必须写对的边界细节**：
1. **`triton.next_power_of_2(N)`**：Triton 要求 `tl.arange(0, BLOCK_SIZE)` 的长度为 2 的幂次；当 $N$ 不是 2 的幂（如 $N = 3 \implies \text{BLOCK\_SIZE} = 4$）时，多出的越界槽位必须靠 `mask = col_offsets < num_cols` 屏蔽。
2. **`other=float("-inf")` 的不可替代性**：填充值必须取 $-\infty$，因为 $-\infty$ 既是 `max` 运算的单位元（不拉高全负行的最大值），又满足 $e^{-\infty} = 0$，是求和 `sum` 的单位元（不污染归一化分母）。

### 5.2 超长行跨块归约：Tiled Row Sum 与 Online Softmax 桥梁（`triton_row_sum_example`）

如果一行非常长（例如 `4096` 列甚至 `128K` 上下文），远超单个 Block 可容纳的 `BLOCK_SIZE = 1024`，无法一次性 `tl.load` 整行，该如何完成归约？

**分块归约三步策略（Baby Tiling）**：
1. 将整行按 `BLOCK_SIZE` 切分为 $\lceil N / \text{BLOCK\_SIZE} \rceil$ 个连续分块（上例中 $4096 / 1024 = 4$ 个 Tile）；
2. 在寄存器中分配长度为 `BLOCK_SIZE` 的局部累加器 `acc`，通过 `for start in range(0, N, BLOCK_SIZE):` 逐块滑过整行并累加到各线程私有寄存器；
3. 循环结束后，在片上执行**唯一一次**跨线程树形归约 `tl.sum(acc, axis=0)`（底层经由 Warp Shuffles 与 Shared Memory 完成）并写回标量结果。

![Triton Row Sum 跨 Tile 分块累加与最终树形归约示意：Block 内各线程维护私有寄存器累加器 acc，沿列方向循环滑过所有 Tile，最终执行一次 tl.sum 写回标量](/assets/images/triton-row-sum.png)

完整代码（在样本 `x = [[1., 2, 3, 4], [5, 6, 7, 8]]` 上，`y1` 与 `y2` 均为 `[10., 26.]`）：

```python
def triton_row_sum_example():
    x = torch.tensor([[1., 2, 3, 4], [5, 6, 7, 8]], device=cuda_if_available())
    y1 = builtin_row_sum(x)
    y2 = triton_row_sum(x)


def builtin_row_sum(x: torch.Tensor):
    return x.sum(dim=1)


def triton_row_sum(x: torch.Tensor, BLOCK_SIZE: int = 1024) -> torch.Tensor:
    M, N = x.shape
    y = torch.empty(M, device=x.device, dtype=x.dtype)
    row_sum_kernel[(M,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
    return y


@triton.jit
def row_sum_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)  # Which row are we processing?

    # Accumulator for each thread
    # One row: T1 T2 T3 T4 | T1 T2 T3 T4 | T1 T2 T3 T4 (N = 12, BLOCK_SIZE = 4)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    # Loop over tiles
    for start in range(0, N, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
        acc += x

    # Final reduction from BLOCK_SIZE (all threads) to a scalar
    result = tl.sum(acc, axis=0)

    tl.store(out_ptr + row, result)
```

<div class="intuition-box">
<div class="box-label">通往 Assignment 2（FlashAttention-2）的核心桥梁：Online Softmax</div>

`row_sum_kernel` 演示了 **可结合归约**（求和）的跨 Tile 迭代。但在超长序列注意力中，对分数行 $S_{i,:} = Q_i K^\top$ 做 Softmax 时，前面 Tile 的指数依赖于尚未读取的全局最大值 $m$。将分块循环与 **Online Softmax 动态重缩放恒等式** 结合即可单遍完成分块归约：

每滑过一个新分块 $x^{(t)}$，先算当前块最大值 $m^{(t)} = \max(x^{(t)})$，更新滚动全局最大值 $m_{\text{new}} = \max(m_{\text{old}}, m^{(t)})$，并对旧分母和做指数重缩放：

$$d_{\text{new}} = d_{\text{old}} \cdot e^{\,m_{\text{old}} - m_{\text{new}}} + \sum_{j \in \text{tile } t} e^{\,x_j - m_{\text{new}}}$$

同理同步重缩放未归一化输出累加器 $O_{\text{new}} = O_{\text{old}} \cdot e^{\,m_{\text{old}} - m_{\text{new}}} + \sum_{j \in \text{tile } t} e^{\,x_j - m_{\text{new}}} V_j$，循环结束再除以最终 $d$ —— 这正是 [Assignment 2 FlashAttention-2](../asst2-systems/) 彻底消灭 $O(N^2)$ 注意力矩阵 HBM 读写的数学基石！

</div>

---

## 6. 二维分块矩阵乘与 Epilogue 融合：Tiled MatMul + ReLU（`triton_matmul_relu_example`）

矩阵乘法是深度学习计算量的绝对核心。考虑 $C = A \cdot B$，其中 $A \in \mathbb{R}^{M \times K}$、$B \in \mathbb{R}^{K \times N}$、$C \in \mathbb{R}^{M \times N}$：

```text
|        k                  n                     
|   [ A1 A2 A3 ]       [ B1 B2 B3 ]   [ C1 C2 C3 ]
| m [ A4 A5 A6 ]  *  k [ B4 B5 B6 ] = [ C4 C5 C6 ]
|   [ A7 A8 A9 ]       [ B7 B8 B9 ]   [ C7 C8 C9 ]
```

### 6.1 三阶段算术强度演进推导：Naive $\to$ Idealized $\to$ Tiled

总浮点运算量为 $2MNK\text{ FLOPs}$（每个输出元素执行 $K$ 次乘法与 $K$ 次加法）。观察上式：计算 $C_4$ 与 $C_5$ 都要用到同一行 $A_4, A_5, A_6$ —— 复用这批片上数据正是将 GEMM 从 Memory-Bound 推向 Compute-Bound 的关键。

![分块矩阵乘法 GEMM Tiling 访问模式与局部性示意：按输出 Tile 划分 Thread Block，沿 K 维迭代载入 A 行分块与 B 列分块至片上共享内存复用，最后写回 C](/assets/images/gemm_tiled.png)

<div class="formula-card">
<div class="box-label">三种矩阵乘策略的 HBM 访存量与算术强度精确推导（设每元素 $b$ 字节）</div>

1. **朴素逐点法（Naive Approach）**：
   固定每个输出位置 $(m, n)$，沿 $k = 0 \dots K-1$ 逐次从 HBM 读取 $A[m, k]$ 与 $B[k, n]$（共 $MNK$ 对读 = $2MNK$ 次标量读；讲义简述为 $MKN$ reads、$MN$ writes），最后写入 $MN$ 个输出元素：
   $$\text{AI}_{\text{naive}} = \frac{2MNK}{b\,(2MNK + MN)} \approx \frac{1}{b} = O(1)$$
   在 FP32（$b = 4$）下仅 $0.25\text{ FLOP/Byte}$，严重受限于 HBM 带宽。

2. **理想化全载入（Idealized Approach）**：
   假设整张 $A$ 与 $B$ 均能一次性塞入 Shared Memory，则仅需读 $MK + KN$ 个元素、写 $MN$ 个元素。对 $M = N = K$ 的方阵：
   $$\text{AI}_{\text{ideal}} = \frac{2N^3}{b\,(N^2 + N^2 + N^2)} = \frac{2N}{3b} = O(N)$$
   现实瓶颈：单 SM 共享内存仅 192–256 KB，无法装下大尺寸完整矩阵。

3. **二维分块 Tiling（块尺寸 $B_M \times B_N \times B_K$）**：
   将 $C$ 划分为 $\frac{M}{B_M} \times \frac{N}{B_N}$ 个独立 Output Tile（每个 Tile 绑定一个 Thread Block）。每个 Block 沿公共维 $K$ 迭代 $\frac{K}{B_K}$ 步，每步从 HBM 加载一个 $(B_M \times B_K)$ 的 $A$ 子块与一个 $(B_K \times B_N)$ 的 $B$ 子块至片上，做局部矩阵乘并累加到片上累加器 `acc`：
   $$\text{Reads}_A = \left(\frac{M}{B_M} \cdot \frac{N}{B_N}\right) \cdot \frac{K}{B_K} \cdot (B_M B_K) = \frac{N}{B_N} MK$$
   $$\text{Reads}_B = \left(\frac{M}{B_M} \cdot \frac{N}{B_N}\right) \cdot \frac{K}{B_K} \cdot (B_K B_N) = \frac{M}{B_M} KN$$
   注意 **$B_K$ 在全矩阵总 HBM 读取量中精确约去**（$B_K$ 决定单步片上 SMEM 占用与流水线深度，而 $B_M, B_N$ 直接决定复用倍数）！加上 $MN$ 次输出写回，当取方形输出分块 $B_M = B_N = T$ 且忽略相对极小的 $MN$ 项时：
   $$\text{AI}_{\text{tiled}} = \frac{2MNK}{b\left(\frac{N}{T}MK + \frac{M}{T}KN + MN\right)} \approx \frac{2MNK}{b \cdot \frac{2MNK}{T}} = \frac{T}{b} = O(T)$$

</div>

三种策略的定量对比一目了然：

| 策略 | HBM 读取元素数 | HBM 写入元素数 | 算术强度（FP32, $b=4$） | 硬件可行性 |
| :--- | :---: | :---: | :---: | :--- |
| **朴素逐点法** | $2MNK$（$MKN$ 对） | $MN$ | $\approx 0.25 = O(1)$ | 可行但极度 Memory-Bound |
| **理想全载入** | $MK + KN$ | $MN$ | $\frac{N}{6} = O(N)$ | 不可行（SMEM 容量远不足） |
| **二维分块 Tiling** | $\frac{N}{B_N}MK + \frac{M}{B_M}KN$ | $MN$ | $\approx \frac{T}{4} = O(T)$ | **最优折中**：增大 $T$ 即可跨过 Roofline 脊点 |

**额外工程红利（Epilogue 算子融合）**：深层网络中矩阵乘后往往紧接逐元素激活（如 $\mathrm{ReLU}(A @ B)$ 或 $\mathrm{GeLU}(A @ B)$）。在分块循环结束、累加器 `acc` 仍驻留在寄存器中时，直接执行 `acc = tl.maximum(acc, 0.0)` 再写回 HBM，可**零额外 HBM 往返**地把激活函数融进 GEMM 的 Epilogue 阶段！

### 6.2 多维张量的线性内存步长（Stride）与指针矩阵广播

物理显存本质上是一维连续字节数组。二维矩阵通过行步长 `stride_row` 与列步长 `stride_col` 映射到一维下标：

```python
x = torch.tensor([[0., 1, 2, 3], [4, 5, 6, 7]])
stride_row, stride_col = x.stride()          # (4, 1)
row, col = 1, 2
index = row * stride_row + col * stride_col  # 1 * 4 + 2 * 1 = 6（对应元素 6.0）
```

在 Triton 中没有 C++ 风格的二维索引 `a[i][j]`，而是用 **NumPy 广播语义直接构造二维指针块**：
- `indices_m[:, None]` 形状 `[BLOCK_M, 1]`，`indices_k[None, :]` 形状 `[1, BLOCK_K]`；
- 相加后 `a_ptrs = a_ptr + indices_m[:, None] * stride_am + indices_k[None, :] * stride_ak` 精确构成形状为 **`[BLOCK_M, BLOCK_K]`** 的二维内存地址矩阵；
- 沿 $K$ 维前进一步时，只需整块平移指针窗口：`a_ptrs += BLOCK_K * stride_ak`、`b_ptrs += BLOCK_K * stride_bk`；
- 配合二维边界掩码 `(indices_m[:, None] < M) & (indices_k[None, :] + k < K)` 与 `other=0.0`，越界位置自动填 $0$，在矩阵乘累加中贡献为 $0$，无需矩阵维度整除分块尺寸。

### 6.3 完整 Triton Tiled MatMul + ReLU 实现与工具函数

完整实现如下（对应 `lecture_06.py` 第 603–676 行，采用 `BLOCK_M=64, BLOCK_N=64, BLOCK_K=32` 二维 Grid）：

```python
def naive_matmul_relu(x: torch.Tensor, y: torch.Tensor):
    # Matmul followed by ReLU
    return torch.nn.functional.relu(x @ y)


def triton_matmul_relu(a: torch.Tensor, b: torch.Tensor):
    assert a.is_cuda and b.is_cuda
    assert a.is_contiguous() and b.is_contiguous()
    assert a.shape[1] == b.shape[0]

    # A is M x K, B is K x N
    M, K = a.shape
    K, N = b.shape

    # Allocate output tensor
    c = torch.empty((M, N), device=a.device)

    # Determine grid
    BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

    matmul_relu_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M, BLOCK_N, BLOCK_K,
    )

    return c


@triton.jit
def matmul_relu_kernel(
    a_ptr, b_ptr, c_ptr,    # Compute c = a @ b
    M, N, K,                # a is M x K, b is K x N, c is M x N
    stride_am, stride_ak,   # How to navigate a
    stride_bk, stride_bn,   # How to navigate b
    stride_cm, stride_cn,   # How to navigate c
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # We are working on the (m, n)-th tile
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Indices
    indices_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # Row indices of a [BLOCK_M]
    indices_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # Column indices of b [BLOCK_N]
    indices_k = tl.arange(0, BLOCK_K)                    # Col indices of a = row indices of b [BLOCK_K]

    # Initial matrix of pointers of a and b
    a_ptrs = a_ptr + indices_m[:, None] * stride_am + indices_k[None, :] * stride_ak  # [BLOCK_M, BLOCK_K]
    b_ptrs = b_ptr + indices_k[:, None] * stride_bk + indices_n[None, :] * stride_bn  # [BLOCK_K, BLOCK_N]

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    # Move along row tiles of a, column tiles of b
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=(indices_m[:, None] < M) & (indices_k[None, :] + k < K), other=0.0)
        b = tl.load(b_ptrs, mask=(indices_k[:, None] + k < K) & (indices_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak  # Advance to the next row tile of a
        b_ptrs += BLOCK_K * stride_bk  # Advance to the next column tile of b

    # Apply activation function (e.g., ReLU)
    acc = tl.maximum(acc, 0.0)

    # Write output tile
    c_ptrs = c_ptr + indices_m[:, None] * stride_cm + indices_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(indices_m[:, None] < M) & (indices_n[None, :] < N))
```

{% details 完整附注：lecture_06.py 实验辅助、数值校验与 PTX 导出工具函数 %}

```python
def run_operation1(dim: int, operation: Callable) -> Callable:
    # Setup: create one random dim x dim matrix
    x = torch.randn(dim, dim, device=cuda_if_available())
    # Return a function to perform the operation
    return lambda : operation(x)


def run_operation2(dim: int, operation: Callable) -> Callable:
    # Setup: create two random dim x dim matrices
    x = torch.randn(dim, dim, device=cuda_if_available())
    y = torch.randn(dim, dim, device=cuda_if_available())
    # Return a function to perform the operation
    return lambda : operation(x, y)


def pytorch_softmax(x: torch.Tensor):
    return torch.nn.functional.softmax(x, dim=-1)


def check_equal_1d(f1, f2):
    x = torch.randn(2048, device=cuda_if_available())
    y1 = f1(x)
    y2 = f2(x)
    assert torch.allclose(y1, y2, atol=1e-6)


def check_equal_2d(f1, f2):
    x = torch.randn(2048, 2048, device=cuda_if_available())
    y1 = f1(x)
    y2 = f2(x)
    assert torch.allclose(y1, y2, atol=1e-6)


def check_equal_2d_2d(f1, f2):
    x1 = torch.randn(2048, 2048, device=cuda_if_available())
    x2 = torch.randn(2048, 2048, device=cuda_if_available())
    y1 = f1(x1, x2)
    y2 = f2(x1, x2)
    assert torch.allclose(y1, y2, atol=1e-6)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def output_ptx(name: str, kernel):
    """Print out the PTX code generated by Triton for the given `kernel`."""
    ptx_path = f"var/{name}-ptx.txt"
    with open(ptx_path, "w") as f:
        ptx = kernel.asm["ptx"]
        f.write(ptx)
```

{% enddetails %}

---

## 7. 工程速查清单与核心结论

<div class="takeaway">

**Lecture 6 核心法则速查（`lecture_06.py` 全景总结）**

1. **正确性靠编程模型，性能靠硬件认知**：掌握 PyTorch $\to$ Triton $\to$ PTX 抽象即可保证正确性，而榨干吞吐必须盯紧 **SMs、Warps（锁步与控制分歧）、Occupancy、Shared Memory Bank Conflicts（XOR Swizzling）、HBM 128B 合并访存与 Wave Quantization**。
2. **先测再改的纪律**：Benchmark 必须包含 **Warmup + `torch.cuda.synchronize()` + `torch.cuda.Event`** 以看清缩放曲线；Profile 必须用 `torch.profiler` 或 `nsys` 核对实际调用的核函数与次数，过滤 CUPTI 自身缓冲区开销。
3. **算子融合的定量威力**：`naive_gelu` 触发 9 个核、22 趟 HBM 搬运（`3.384 ms`）；`builtin_gelu` 与 `torch.compile` 自动生成的 Triton 核压缩至 1 个核、2 趟 HBM 搬运（`0.305–0.342 ms`），实测达 B200 带宽峰值的 $78\% \sim 88\%$。
4. **Triton 块级心智模型**：以 **Thread Block** 思考——经掩码 `tl.load` 载入片上 $\to$ 寄存器/SMEM 内完成融合运算与归约 $\to$ 单次 `tl.store` 写回 HBM；编译器自动施加 **Thread Coarsening** 与 **`ld.global.v4.b32` 向量化**。
5. **四大核心模式演进**：GeLU（逐元素融合）$\to$ Softmax（行内单块归约，$4\times$ 带宽收益）$\to$ Row Sum（跨块分块归约，Online Softmax / FlashAttention-2 原型）$\to$ MatMul + ReLU（二维 Tiling 将算术强度从 $O(1)$ 推升至 $O(T)$，并零代价融合 Epilogue）。

</div>

单卡核函数优化告一段落后，下一讲 [Lecture 7 集合通信与 DDP / ZeRO](../lec07-parallelism-collectives/) 将把系统视野扩展到 **多 GPU 互联与分布式训练**；同时建议结合 [Assignment 2 系统剖析与 FlashAttention-2](../asst2-systems/) 上手 `nsys` 与手写 Triton FlashAttention-2 核函数。

---

## 8. 深度自测与工程推导题

{% details 自测题 1：寄存器占用率、Wave Quantization 与 B200 负载均衡联合核算 %}

**题目**：假设你在 NVIDIA B200（$N_{\text{SM}} = 148$，每 SM 最多 $65{,}536$ 个 32 位寄存器、最大并发 $64$ 个 Warp、最大并发 $32$ 个 Block）上运行一个手写核函数。每个 Thread Block 包含 $256$ 个线程，编译器报告每线程消耗 $96$ 个寄存器，未使用 Shared Memory。现需处理长度 $N = 100{,}000$ 的一维数组，每个 Block 处理 $512$ 个元素。
1. 计算单 SM 最大并发 Block 数与 Warp Occupancy；
2. 计算整个 Grid 需启动多少个 Block、需要几个 Wave，以及硬件槽位浪费比例；
3. 若改为每 Block 处理 $256$ 个元素，Wave 数量与尾部浪费如何变化？如何设计才能逼近 $100\%$ 波次利用？

**完整解析**：
1. **单 SM 并发度与占用率**：
   - 单 Block 寄存器消耗：$256 \times 96 = 24{,}576$；
   - 寄存器上限约束的并发 Block 数：$\lfloor 65{,}536 / 24{,}576 \rfloor = \mathbf{2}$ 个 Block（共占 $49{,}152$ 个寄存器，余量 $16{,}384$ 不足以容纳第 3 个）；
   - 单 Block 含 Warp 数：$256 / 32 = 8$；单 SM 并发 Warp 数：$2 \times 8 = 16 \le 64$，且 $2 \le 32$；
   - **Warp Occupancy** $= 16 / 64 = \mathbf{25\%}$。
2. **Wave Quantization 核算（每 Block 处理 512 元素）**：
   - 全 Grid 启动 Block 数：$N_{\text{blocks}} = \lceil 100{,}000 / 512 \rceil = \mathbf{196}$；
   - 全卡单 Wave 总容量：$C_{\text{wave}} = 148 \times 2 = \mathbf{296}$ 个 Block；
   - 波次数：$N_{\text{waves}} = \lceil 196 / 296 \rceil = \mathbf{1}$ 个 Wave；
   - 全卡槽位利用率：$\eta_{\text{wave}} = 196 / 296 \approx \mathbf{66.22\%}$（即有 $100$ 个 Block 槽位闲置、浪费 **$33.78\%$**；具体分布为 $48$ 个 SM 跑满 $2$ 个 Block，其余 $100$ 个 SM 仅跑 $1$ 个 Block）。
3. **对比每 Block 处理 256 元素与优化方向**：
   - 若缩至每 Block $256$ 元素，则 $N_{\text{blocks}} = \lceil 100{,}000 / 256 \rceil = 391$，跨过 $296$ 阈值变为 $N_{\text{waves}} = \lceil 391 / 296 \rceil = \mathbf{2}$ 个 Wave，第 2 波仅运行 $95$ 个 Block，总波次利用率反降至 $391 / 592 \approx 66.05\%$ 且执行两轮长尾。
   - **最优策略**：采用 **Persistent Kernel / Grid-Stride Loop**，固定启动 $296$ 个常驻 Block（每 SM 严格跑满 2 个 Block），在核内循环步进消费全部 $100{,}000$ 个元素，将波次利用率拉至接近 $100\%$。

{% enddetails %}

{% details 自测题 2：Triton Softmax 越界填充陷阱与超长行 Online Softmax 改写 %}

**题目**：考察 `triton_softmax_kernel`：
1. 若将第 474 行的 `tl.load(x_ptrs, mask=col_offsets < num_cols, other=float("-inf"))` 误写成 `other=0.0`，当矩阵某一行全为负数 `[-10.0, -20.0, -30.0]` 且 `num_cols = 3, BLOCK_SIZE = 4` 时，逐项算出错误输出并与真实值对比；
2. 当列数达到 `num_cols = 65536` 导致单 Block 寄存器/SMEM 溢出时，给出 Two-Pass Tiled 与 Online Softmax 两种改写思路及各自 HBM 访问次数。

**完整解析**：
1. **错误后果精确追踪**：
   - 载入片上的 4 元向量变为 `x_row = [-10.0, -20.0, -30.0, 0.0]`；
   - `tl.max(x_row, axis=0)` 误取填充位 **`0.0`**（真实最大值为 `-10.0`）；
   - 分子 `tl.exp(x_row - 0.0)` $= [e^{-10}, e^{-20}, e^{-30}, e^{0}] \approx [4.540 \times 10^{-5},\; 2.061 \times 10^{-9},\; 9.358 \times 10^{-14},\; \mathbf{1.0}]$；
   - 分母 `tl.sum(numerator, axis=0)` 把越界项 `1.0` 计入总和，得到 $d \approx 1.0000454$；
   - 最终写回前 3 列的错误结果为 **`[4.540e-5, 2.061e-9, 9.358e-14]`**（三项之和不到 `0.00005`！），而真实 Softmax 输出应为 **`[0.9999546, 4.5398e-5, 2.0611e-9]`**，彻底失真。
   - 设为 `other=float("-inf")` 后，最大值正确取到 `-10.0`，且 `exp(-inf) = 0.0` 对分母零污染。
2. **超长行分块解法对比**：
   - **Two-Pass Tiled Softmax**：第 1 遍 `for start in range(0, N, BLOCK_SIZE)` 分块扫行求全局 $m$（或用 Online 技巧同步求 $m, d$）；第 2 遍再读一遍 $X$ 写出 $e^{x_j - m} / d$。纯独立 Softmax 算子需 **$2MN$ 读 + $MN$ 写**（总 $3MN$，若无 Online 合并则需 $3MN$ 读 + $MN$ 写 = $4MN$）。
   - **融合 Online Softmax（FlashAttention-2）**：若上游分数 $Q_i K_j^\top$ 在片上动态生成且下游紧接乘以 $V_j$，维护滚动 $(m, d, O)$ 并在每次新分块到达时按 $e^{m_{\text{old}} - m_{\text{new}}}$ 重缩放，整个 $N \times N$ 分数矩阵**零 HBM 读写**。

{% enddetails %}

{% details 自测题 3：GEMM 分块的 SMEM + 寄存器双重约束与 A100 Roofline 算术强度权衡 %}

**题目**：在 `matmul_relu_kernel` 中，设输入与输出均为 `float16`（$b = 2\text{ B}$），累加器 `acc` 使用 `float32`（$4\text{ B}$）。硬件为 NVIDIA A100（单 SM 共享内存上限 $192\text{ KB}$、单 SM 寄存器总量 $256\text{ KB}$、FP16 Tensor Core 峰值 $312\text{ TFLOPS}$、HBM 带宽 $2\text{ TB/s}$，脊点 $I_{\text{hw}} = 156\text{ FLOP/Byte}$）。采用方形输出分块 $B_M = B_N = T$、$B_K = 32$，并启用双缓冲（Double Buffering，同时驻留 2 份 $A$ Tile 与 $B$ Tile）。
1. 写出单 Block 所需的 Shared Memory 与 `acc` 寄存器字节数表达式；
2. 联合两项硬件上限，求出允许单 SM 并发多个 Block 的典型最大 2 的幂次 $T$；
3. 取 $M = N = K = 4096$ 及该 $T$，计算分块 GEMM 的精确算术强度，判断单靠 SMEM 分块能否跑满 A100 Tensor Core，并说明工业级 GEMM 缺失的最后一块拼图。

**完整解析**：
1. **双资源占用公式**：
   - 单份 $A$ Tile 占 $T \times 32 \times 2 = 64T\text{ B}$，单份 $B$ Tile 占 $32 \times T \times 2 = 64T\text{ B}$；双缓冲总 SMEM 占用：
     $$\text{SMEM}(T) = 2 \times (64T + 64T) = \mathbf{256T\text{ bytes}}$$
   - 输出累加器 `acc` 驻留于寄存器，占用：
     $$\text{Reg}_{\text{acc}}(T) = T^2 \times 4 = \mathbf{4T^2\text{ bytes}}$$
2. **硬件约束求解**：
   - 仅看 SMEM：$256T \le 192 \times 1024 \implies T \le 768$（最大 2 的幂为 $512$）；
   - 联立寄存器上限：$4T^2 \le 256 \times 1024 = 262{,}144 \implies T^2 \le 65{,}536 \implies T \le 256$；
   - 若取 $T = 256$，仅 `acc` 就耗尽全 SM 100% 寄存器，无法容纳循环变量、指针与多 Block 并发；因此工程中典型最大方形 2 的幂为 **$T = 128$**（此时 `acc` 占 $64\text{ KB}$ 即 $25\%$ 寄存器，SMEM 仅占 $32\text{ KB}$，允许单 SM 并发驻留 2–3 个 Block 隐藏访存延迟）。
3. **精确算术强度与 Roofline 对比（$T = 128, M=N=K=4096$）**：
   - 总计算量：$F = 2 \times 4096^3 \approx 1.374 \times 10^{11}\text{ FLOPs}$；
   - 总 HBM 流量（含读写）：
     $$Q = 2 \times \left(\frac{4096}{128} \cdot 4096^2 + \frac{4096}{128} \cdot 4096^2 + 4096^2\right) = 2 \times 65 \times 4096^2 \approx 2.181 \times 10^9\text{ bytes}$$
   - 算术强度：
     $$\text{AI} = \frac{2 \times 4096^3}{2 \times 65 \times 4096^2} = \frac{4096}{65} \approx \mathbf{63.02\text{ FLOP/Byte}} < 156\text{ FLOP/Byte}$$
   - **关键结论**：单靠 SMEM 一级分块仍低于 A100 脊点！工业级内核（CUTLASS 与 Triton MatMul 进阶版）必须引入 **2D Block Swizzling（Group Ordering / L2 Cache Tiling）**——按“小矩形组”调度相邻输出 Block，让多个 SM 共享的 **40 MB L2 缓存** 承担二级复用，把实际 HBM 读流量再压低 $3\times \sim 4\times$，从而跨过脊点跑满 Tensor Core。

{% enddetails %}

{% details 自测题 4：三段 GPU 基准测试与 Triton 核函数隐藏 Bug 诊断 %}

**题目**：排查以下三段代码各自隐藏的严重工程缺陷并给出修复方案：

```python
# 片段 A：不带同步的微基准测试
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
start.record()
y = triton_gelu(x)
end.record()
ms = start.elapsed_time(end)

# 片段 B：对转置后的非连续张量调用 triton_row_sum
x = torch.randn(4096, 1024, device="cuda").T  # shape = (1024, 4096), 非连续
y = triton_row_sum(x)

# 片段 C：lecture_06.py 中 triton_gelu_kernel 遇到大输入 x = torch.tensor([12.0], device="cuda")
a = 0.79788456 * (x + 0.044715 * x * x * x)
exp = tl.exp(2 * a)
tanh = (exp - 1) / (exp + 1)
y = 0.5 * x * (1 + tanh)
```

**完整解析**：
- **片段 A（未等待事件完成即读取 `elapsed_time`）**：虽然使用了 `torch.cuda.Event`，但在 `end.record()` 后未调用 `torch.cuda.synchronize()`（或 `end.synchronize()`），GPU 尚未执行到 `end` 事件，`elapsed_time` 会直接抛出 `RuntimeError`（事件未就绪），且缺少 Warmup 会把 Triton JIT 编译时间混入测量值。**修复**：先做 Warmup 并同步，在 `end.record()` 之后调用 `torch.cuda.synchronize()` 再读取 `elapsed_time`。
- **片段 B（隐含连续步长假设导致错读数据）**：`row_sum_kernel` 第 530 行写死了 `x_ptr + row * N + cols`（默认行步长为 `N`、列步长为 `1`），且 `triton_row_sum` 启动器未检查 `x.is_contiguous()`。对转置矩阵 `x`（`stride = (1, 1024)`）直接运行不会报错，但会读出完全错误的错位内存数据。**修复**：在启动器中显式 `assert x.is_contiguous()`，或像 `matmul_relu_kernel` 一样向核函数传入 `stride_row = x.stride(0)` 与 `stride_col = x.stride(1)`，以 `x_ptr + row * stride_row + cols * stride_col` 寻址。
- **片段 C（极大正数导致 `exp(2a)` 上溢产生 `NaN`）**：当 $x = 12.0$ 时，$a \approx 0.7979 \times (12 + 0.044715 \times 1728) \approx 71.23$，$2a \approx 142.46 > \ln(3.40 \times 10^{38}) \approx 88.72$，导致 FP32 `tl.exp(2 * a)` 上溢为 `inf`，进而 `(inf - 1) / (inf + 1) = NaN`（而真实 $\mathrm{GeLU}(12.0) = 12.0$）。**修复**：利用奇偶对称性改写为非正指数形式：
  $$\tanh(a) = \mathrm{sign}(a) \cdot \frac{1 - e^{-2|a|}}{1 + e^{-2|a|}}$$
  因为 $-2|a| \le 0$，$e^{-2|a|} \in [0, 1]$ 永不上溢；或直接调用 Triton 的 `tl.extra.cuda.libdevice.tanh(a)`。

{% enddetails %}
