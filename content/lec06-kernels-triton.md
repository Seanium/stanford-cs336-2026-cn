承接上一讲对 GPU 硬件微架构与性能模型的宏观梳理，本讲（对应 `lecture_06.py`）聚焦两大工程核心：**如何科学地进行基准测试与性能剖析（Benchmarking & Profiling）**，以及**如何从零编写高性能 GPU 核函数（Triton / CUDA Kernels）**。全讲遵循“定位瓶颈 $\to$ 消除冗余访存 $\to$ 验证收益”的闭环，依次以 **GeLU**（逐元素操作与算子融合）、**Softmax**（单线程块行内归约）、**Row Sum**（跨线程块分块归约）和 **MatMul + ReLU**（共享内存分块与 Epilogue 融合）为实战案例，最终抵达 PTX 汇编级硬件洞察。

本讲核心学习目标如下：

1. **掌握编程模型与硬件的交互机制**：理解 Thread / Thread Block (CTA) / Grid 抽象如何映射到 SM、Warp、寄存器、Shared Memory 与 HBM，以及 Warp 控制分歧、占用率（Occupancy）、Bank Conflict、合并访存（Coalescing）与波次量化（Wave Quantization）对实测性能的决定性影响。
2. **建立严谨的 GPU 计时与剖析纪律**：学会使用 Warmup、`torch.cuda.synchronize()`、`torch.cuda.Event` 进行高精度 GPU 计时，并通过 `torch.profiler` 与 Nsight Systems 识别“多核启动开销”与“未融合 HBM 往返”瓶颈。
3. **理解算子融合（Kernel Fusion）的威力**：通过基准测试与 Profiler 对比 PyTorch Eager 朴素 GeLU、PyTorch 内置融合 GeLU 与 `torch.compile` 自动生成的 Triton 核函数。
4. **从零编写四类典型 Triton 核函数并读懂 PTX**：掌握 `tl.program_id`、`tl.arange`、边界 `mask`、行步长（Stride）指针算术、分块循环累加与 `tl.dot` 矩阵分块，并能读懂 Triton 编译出的 PTX 汇编中的向量化访存与线程粗化（Thread Coarsening）。

---

## 一、GPU 硬件与编程模型回顾（`review_of_gpus`）

### 1.1 GPU 存储层次与三代旗舰硬件规格

在编写或优化任何 GPU 核函数之前，必须牢记计算单元与各级存储之间的容量和带宽鸿沟。

![GPU 存储层次与 SM 架构示意：多个流式多处理器（SM）各自拥有寄存器文件（Reg）与 L1 缓存/共享内存（L1+shmem），共享片上 L2 缓存，并通过高带宽内存总线连接片外 HBM](/assets/images/gpu-hardware.png)

下表完整对比了 NVIDIA 三代数据中心旗舰 GPU（**A100**、**H100**、**B200**）的关键存储容量与带宽参数：

| 硬件指标 / Accelerator | A100 | H100 | B200 |
| :--- | :---: | :---: | :---: |
| **SM 数量（# SMs）** | 108 | 132 | 148 |
| **寄存器容量（每 SM）** | 256 KB | 256 KB | 256 KB |
| **L1 缓存 + 共享内存（每 SM）** | 192 KB | 256 KB | 256 KB |
| **L2 缓存容量（全卡共享）** | 40 MB | 50 MB | 96–126 MB |
| **HBM 显存容量** | 80 GB | 80 GB | 192 GB |
| **寄存器带宽（估算）** | ~116 TB/s | ~401 TB/s | ~447 TB/s |
| **L1 + 共享内存带宽（估算）** | ~19 TB/s | ~33 TB/s | ~40 TB/s |
| **L2 缓存带宽（估算）** | ~5–8 TB/s | ~12 TB/s | ~17 TB/s |
| **HBM 显存带宽** | 2 TB/s | 3.35 TB/s | 8 TB/s |

> **补充说明**：上表中的 L1 与 L2 缓存带宽为估算值（不同公开资料口径略有差异）。此外，**B200** 在寄存器与共享内存之间还为 Tensor Core 引入了专属的 **Tensor Memory（TMEM）**，但该硬件层对高级编程模型透明、程序员无法直接显式寻址。

### 1.2 GPU 编程模型：Thread、Thread Block 与 Grid

CUDA 与 PTX 编程模型通过三层并发粒度抽象底层硬件（参考官方 [NVIDIA PTX Grid with CTAs 图解](https://docs.nvidia.com/cuda/parallel-thread-execution/_images/grid-with-CTAs.png)）：

```text
Grid (对应一次 Kernel Launch，访问全局 HBM)
 ├── Thread Block 0 (CTA 0) ──► 调度至某个 SM，内部线程共享同一块 Shared Memory
 │    ├── Warp 0 (32 Threads 锁步执行) ──► 每个 Thread 独享 Registers
 │    └── Warp 1 (32 Threads 锁步执行)
 ├── Thread Block 1 (CTA 1) ──► 调度至某个 SM
 └── ...
```

- **Thread（线程）**：在单个数据切片上执行核函数代码的最基本执行单元，拥有私有寄存器。
- **Thread Block / CTA（线程块 / 协同线程阵列）**：由一组线程构成（在 H100 和 B200 上还进一步引入了 **Thread Block Clusters**，允许跨 Block 访问分布式共享内存 Distributed Shared Memory）。
- **Grid（网格）**：一次核函数启动所调度的全部 Thread Block 的集合。

**为什么需要“线程块（Thread Block）”这一层级？**
- 对于**逐元素操作（Elementwise）**（例如 GeLU，即对 $i = 0, \dots, N-1$ 计算 $f(i)$），线程彼此独立，只需按 Thread 视角思考即可。
- 然而对于 **Softmax** 或 **矩阵乘法（MatMul）** 等非逐元素操作，线程之间**必须交换中间数据**。反复读写片外 HBM 代价极高，因此必须借助片上高速的 **Shared Memory（共享内存，隶属于单个 SM）**。
- **Thread Block 正是“共享同一片 Shared Memory 的一组线程”**，也正因如此，**单个 Thread Block 会被完整调度到同一个 SM 上执行**。在后续的 Triton 编程中，我们将直接以 Thread Block 为第一性抽象单元来思考问题。

### 1.3 编程模型与硬件的交互：决定性能的五大微架构细节

从原理上讲，只要遵循编程模型就能保证计算**正确性（Correctness）**；但在工程实践中，**性能（Performance）对底层硬件极度敏感**，必须深入理解以下五大硬件交互细节。

#### （1）Warps（线程束）与控制分歧（Control Divergence）

- 在 Thread Block 内部，每 **32 个连续线程** 被硬件打包为一个 **Warp（线程束）**。例如，一个包含 64 个线程的 Thread Block 由 2 个 Warp 组成：

```text
| TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT | TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT |
| <----------- Warp 0 -----------> | <----------- Warp 1 -----------> |
```

- 同一个 Warp 内的所有 32 个线程在 SM 上必须以**锁步（Lockstep）**方式执行完全相同的指令。
- **控制分歧（Control Divergence）**：如果同一个 Warp 内的不同线程需要走不同的条件分支（`if A else B`），硬件无法同时执行两条路径，只能通过执行掩码**串行**完成先执行 `A`、再执行 `B`，导致吞吐直接减半甚至更低：

```text
| AAAAAAAAA....................... |  <-- 第 1 阶段：仅满足 A 的线程激活，其余掩码静默
| .........BBBBBBBBBBBBBBBBBBBBBBB |  <-- 第 2 阶段：仅满足 B 的线程激活，其余掩码静默
```

- **零开销 Warp 切换**：一个 SM 会同时驻留并管理多个 Warp。当某个 Warp 因等待 HBM 读写而阻塞时，SM 调度器可以在**零时钟周期开销**下立即切换到另一个就绪 Warp 执行计算，从而隐藏访存延迟。

#### （2）Warp Occupancy（线程束占用率）

- 每个线程可以使用 $0$ 到 $255$ 个 32 位寄存器。
- 单个线程消耗的寄存器越多，受限于 SM 寄存器总量，能够同时驻留在同一个 SM 上的线程/Warp 数量就越少，即 **Warp Occupancy 降低**。
- **注意**：低占用率并不必然导致低性能——如果每个线程通过**线程粗化（Thread Coarsening）**一次处理多个数据元素，指令级并行（ILP）同样可以打满计算管线或隐藏延迟。

下面代码演示了在 SM 拥有 $65536$ 个寄存器、最大并发 $64$ 个 Warp 的硬件约束下，当每个 Block 有 $128$ 个线程且每个线程占用 $160$ 个寄存器时的占用率计算（附 `lecture_06.py` 实测变量检视结果）：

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

#### （3）Bank Conflicts（共享内存存储体冲突）

- Shared Memory 在硬件上被划分为 **32 个独立的 Bank（存储体）**，每个 Bank 宽度为 **4 字节（32 bits）**，连续的 4 字节字按模 32 轮询映射到各个 Bank：

```text
B00 B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B13 B14 B15 B16 B17 B18 B19 B20 B21 B22 B23 B24 B25 B26 B27 B28 B29 B30 B31
... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ...
... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ...
... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ...
```

- 在每个时钟周期内，每个 Bank 只能服务于**一个**访存地址（除非同一 Warp 内多个线程读取完全相同的地址，此时触发广播 Broadcast）。
- 如果多个线程同时访问**同一个 Bank 的不同地址**，硬件必须将这些访问**串行化**，即发生 **Bank Conflict**。
- **最坏情况**：若一个二维矩阵的每一行恰好横跨全部 32 个 Bank，当一个 Warp 的 32 个线程同时按列读取第 0 列时，32 个请求全部落入 `B00`，触发 **32-way Bank Conflict**（性能暴跌至 1/32）。
- **在矩阵乘 $A @ B$ 中不可避免的矛盾**：计算矩阵乘需要同时读取 $A$ 的行与 $B$ 的列。
- **工程解法——Swizzling（交错重排）**：通过异或映射（例如用 `row xor col` 计算共享内存列偏移），打破同列元素落在同一个 Bank 的规律，彻底消除 Bank Conflict。

#### （4）Memory Coalescing（HBM 合并访存）

- 当一个 Warp 内的 32 个线程同时访问 HBM 时，硬件内存控制器会将这些访存请求合并为以 **128 字节缓存行（Cache Line）** 为粒度的事务：

```text
M00 M01 M02 M03 M04 M05 M06 M07 M08 M09 M10 M11 M12 M13 M14 M15 M16 M17 M18 M19 M20 M21 M22 M23 M24 M25 M26 M27 M28 M29 M30 M31
M32 M33 M34 M35 M36 M37 M38 M39 M40 M41 M42 M43 M44 M45 M46 M47 M48 M49 M50 M51 M52 M53 M54 M55 M56 M57 M58 M59 M60 M61 M62 M63
```

- **最佳情形（完全合并访存 Full Coalescing）**：32 个线程读取连续的 32 个 FP32（$32 \times 4\text{ bytes} = 128\text{ bytes}$），恰好命中**同一条 128 字节 Cache Line**，仅需 1 次内存事务即可完成。

#### （5）Block Occupancy 与波次量化（Wave Quantization）

- Grid 中的 Thread Block 是按**波次（Waves）**被调度到所有 SM 上并发执行的（参考 [NVIDIA 开发者博客 Wave Quantization 图示](https://developer-blogs.nvidia.com/wp-content/uploads/2019/06/pasted-image-0.png)）。
- **波次量化问题（Wave Quantization）**：B200 拥有 **148 个 SM**。假设每个 SM 一次运行 1 个 Block，而我们的核函数启动了 **160 个 Thread Block**：第 1 波调度 148 个 Block（100% SM 满载）；剩下的 **12 个 Block** 被迫进入第 2 波，导致其余 **136 个 SM 完全闲置**（Block Occupancy 暴跌，整体耗时直接翻倍）。
- **工程准则**：尽可能使启动的 Thread Block 总数成为 SM 数量的整数倍（或匹配每个 SM 并发驻留数 $\times$ SM 数），避免尾部残余波次。

**小结**：
- **编程模型抽象层级**：Grid（HBM）$\to$ Thread Block（Shared Memory）$\to$ Thread（Registers）。
- **性能决定因素**：Warps、Bank Conflicts、Memory Coalescing 与 Occupancy 等硬件细节共同决定最终吞吐。

---

## 二、基准测试与性能剖析（`benchmarking_and_profiling`）

在任何系统优化中，成功的工程闭环永远是：

1. **Benchmark & Profile** 你的代码（先量化，后剖析）；
2. **实施改动**；
3. **再次 Benchmark & Profile**（验证真实收益与副作用）。

### 2.1 Benchmarking：精确测量 GPU 端到端耗时

Benchmarking 用于测量某一操作的**端到端挂钟耗时（Wall-clock time）**，虽然不能告诉我们时间具体花在哪个子步骤（那是 Profiling 的任务），但它能可靠地回答两个问题：
1. 不同实现之间**谁更快**；
2. 性能如何随问题规模（例如矩阵维度 `dim`）**缩放（Scaling）**。

PyTorch 提供了官方工具 [`torch.utils.benchmark`](https://pytorch.org/tutorials/recipes/recipes/benchmark.html)，但为了保持测量机制完全透明，我们在本讲中手写基准测试函数 `benchmark()`，并演示二维矩阵乘法的维度缩放实验：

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

**计时纪律的三大要点**：
1. **必须预热（Warmup）**：首次执行往往包含 CUDA 上下文初始化、JIT/Triton 编译、cuBLAS 句柄创建与内存分配，稳定态（Steady State）性能必须经过 Warmup 后再测。
2. **必须同步（`torch.cuda.synchronize()`）**：PyTorch 中的 CUDA 操作是**异步入队**的，CPU 发出启动指令后立即返回。若不同步，测到的只是极短的 Python/CUDA 发射延迟而非 GPU 实际算完的耗时。
3. **使用 `torch.cuda.Event` 记录设备端时间**：通过 `start_event.record()` 与 `end_event.record()` 在 GPU 流中插入硬件时间戳，调用 `elapsed_time`（返回单位为毫秒 `ms`），可避免掺杂宿主端 CPU 测量开销。

**`lecture_06.py` 在 NVIDIA B200 上的实测结果**：
- 单次 `dim=1024` 矩阵乘三次试验：`[0.967 ms, 0.841 ms, 0.910 ms]`，均值 `0.906 ms`。
- 不同矩阵维度 `dim` 下的均值耗时缩放结果：

| 方阵维度 `dim` | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **平均耗时（ms）** | 0.744 | 0.699 | 0.708 | 0.756 | 2.629 | 17.651 |

**关键观察**：当 `dim` 较小（$256 \sim 2048$）时，端到端时间几乎恒定在 $0.7\text{ ms}$ 左右（受限于框架/内核发射固定开销且 GPU 未打满）；当维度进一步增大（$4096 \to 8192$，$2\times$ 边长），耗时呈**立方级缩放（Cubic Scaling，$O(\text{dim}^3)$）**（$2.629\text{ ms} \to 17.651\text{ ms}$，约 $6.7\times \sim 8\times$）。

### 2.2 Profiling：使用 `torch.profiler` 与 Nsight 定位底层内核

Benchmarking 给出“总时间”，而 **Profiling（性能剖析）** 揭示“时间到底花在哪里”以及“底层实际调用了什么核函数”。PyTorch 内置了 [PyTorch Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)；而在课程作业（Assignment 2）中，你还会使用 **NVIDIA Nsight Systems（`nsys`）** 获取完整的 CPU/GPU 时间线与硬件级视图。

下面是在 `lecture_06.py` 中对 `add(dim=2048)`、`matmul(dim=2048)` 与 `matmul(dim=128)` 进行剖析的代码：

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

#### Profiler 实测输出与逐项解读（B200 Trace 原表）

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

**Profiler 核心发现**：
- 你可以清晰看到底层真正被调度的 CUDA 核函数名称；
- 张量维度不同时，PyTorch / cuBLAS 会自动路由到**不同的** CUDA 核函数（`dim=2048` 选用 `64x64x16` Tile，而 `dim=128` 选用更小的 `32x32x16` Tile）；
- **核函数命名自带实现档案**：以 `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x64x16_1x1x1_3_nnn_align1_bi...` 为例：
  - `cutlass`：NVIDIA 官方高性能线性代数模板库；
  - `sm100`：面向 **NVIDIA Blackwell 架构（B200）** 编译；
  - `f32`：`float32` 精度（SIMT 单精度 SGEMM）；
  - `64x64x16`：Thread Block 所使用的分块（Tile）形状（第 8 节将深入拆解 Tiling）。

---

## 三、算子融合实战：GeLU 对比剖析（`naive_vs_builtin_vs_compiled_gelu`）

我们以 [GeLU 激活函数](https://pytorch.org/docs/stable/generated/torch.nn.GELU.html)（`tanh` 近似形式）作为算子融合的第一道试金石：

$$\mathrm{GeLU}(x) \approx 0.5 \cdot x \cdot \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right), \quad \sqrt{\frac{2}{\pi}} \approx 0.79788456$$

下面对比三种实现方式：
1. `naive_gelu`：直接用 PyTorch 原生运算符从零拼接（**无融合**）；
2. `builtin_gelu`：PyTorch 内置 `F.gelu(x, approximate="tanh")`（**手写融合 CUDA 核**）；
3. `compiled_gelu = torch.compile(naive_gelu)`：使用 PyTorch 编译器对朴素代码自动编译融合。

```python
def naive_gelu(x: torch.Tensor):
    # tanh approximation to the gelu activation function
    return 0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))


def builtin_gelu(x: torch.Tensor):
    # PyTorch's built-in GeLU with the tanh approximation
    return torch.nn.functional.gelu(x, approximate="tanh")


def naive_vs_builtin_vs_compiled_gelu():
    x = torch.tensor([1.])  # y1 = y2 = y3 = tensor([0.8412])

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

### 3.1 实测基准耗时与 Profiler 深度对比（B200, `dim=16384`）

| 实现方式 | 端到端基准耗时（ms） | Profiler CUDA 耗时（us） | 启动 CUDA Kernel 数 | 是否融合 |
| :--- | :---: | :---: | :---: | :---: |
| **`naive_gelu`** | **3.833 ms** | 3,384 us (`3.384 ms`) | **9 次** | 否（大量 HBM 往返） |
| **`builtin_gelu`** | **0.731 ms** | 304.640 us | **1 次** | 是（内置融合核） |
| **`compiled_gelu`** | **1.083 ms** | 342.178 us | **1 次** | 是（自动生成 Triton 核） |

三份真实的 `torch.profiler` 输出表清楚揭示了速度差距的根源：

**1. `naive_gelu` Profiler 输出**：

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

**2. `builtin_gelu` Profiler 输出**：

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

**3. `compiled_gelu` Profiler 输出**：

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

**核心结论**：
- **`naive_gelu`**：拆分成 9 次独立的 CUDA 核函数调用（`BinaryFunctor` $\times 3$、`AUnaryFunctor` $\times 3$、`CUDAFunctor_add`、`tanh_kernel_cuda`、`CUDAFunctorOnSelf_add`），每次中间结果都要写入 HBM、下一步再从 HBM 读出，**无算子融合（No Fusion）**。
- **`builtin_gelu` 与 `compiled_gelu`**：全部算术步骤被合并进**单一核函数（Kernel Fusion）**，整个激活计算只需**从 HBM 读 1 次、向 HBM 写 1 次**，CUDA 执行耗时从 `3.384 ms` 骤降至 `0.305–0.342 ms`（约 **$10\times$ 加速**）。
- 注意 `compiled_gelu` 底层生成的核函数名称 `triton_poi_fused_add_mul_tanh_0`——它正是一个由 PyTorch 编译器自动生成的 **Triton 核函数**！

---

## 四、Triton 编程模型与 CUDA 对比（`triton_introduction`）

理解为什么 `torch.compile` 后端选择生成 Triton 代码后，我们来亲自对比 **CUDA** 与 **Triton** 的编程范式（参考 [NVIDIA PTX Grid with CTAs 图解](https://docs.nvidia.com/cuda/parallel-thread-execution/_images/grid-with-CTAs.png)）：

| 对比维度 | NVIDIA CUDA C++（如通过 `torch.utils.cpp_extension.load_inline` 编译） | OpenAI Triton（Python DSL + `@triton.jit`） |
| :--- | :--- | :--- |
| **编程抽象粒度** | **Thread 级（线程级）**：必须显式指定**单个线程**做什么（索引 `blockIdx.x * blockDim.x + threadIdx.x`） | **Thread Block 级（块级）**：指定**整个线程块**在一个数据块（Tile）上做什么 |
| **核心优势** | 极致的细粒度硬件控制（寄存器、Warp Shuffle、异步 TMA、手动 Shared Memory 调度） | 上手门槛低、开发效率高，对绝大多数算子已足够强大；自动生成合并访存、Shared Memory 管理与向量化 |
| **工程代价** | 需要手动管理共享内存分配、同步栅栏（`__syncthreads()`）、Bank Conflict 与边界处理 | 极少数极致微调场景（如自定义 TMEM/异步流水线细节）不如手写 SASS/CUDA 灵活 |
| **心智模型** | 单线程顺序逻辑 + 多线程显式协作与同步 | **加载数据块到片上缓存/共享内存 $\to$ 融合算子运算 $\to$ 写回全局 HBM** |

---

## 五、手写 Triton GeLU 核函数与 PTX 汇编解析（`triton_gelu_example`）

### 5.1 Triton GeLU 启动器与核函数实现

在 Triton 中，我们将长度为 `num_elements` 的连续一维张量切分为若干长度为 `BLOCK_SIZE = 1024` 的块，每个 `triton_gelu_kernel` 实例处理其中一个块：

```text
| T T T T T T T T | T T T T T T T T | T T T T T T T T | T T T T T T T T |
|    Block 0      |    Block 1      |     Block 2     |    Block 3      |
```

完整实现如下（对应 `lecture_06.py` 第 318–390 行）：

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
    # Compute (tl.tanh doesn't exist, use tanh(a) = (exp(2a) - 1) / (exp(2a) + 1)
    a = 0.79788456 * (x + 0.044715 * x * x * x)
    exp = tl.exp(2 * a)
    tanh = (exp - 1) / (exp + 1)
    y = 0.5 * x * (1 + tanh)

    # Store
    tl.store(y_ptr + offsets, y, mask=mask)
```

### 5.2 检查 Triton 生成的 PTX 汇编代码（`var/triton_gelu-ptx.txt`）

Triton 会将 `@triton.jit` 函数编译为 **PTX（Parallel Thread Execution）**——NVIDIA GPU 的虚拟汇编指令集（最终由驱动进一步编译为硬件原生 SASS 机器码）。下面是本讲生成并保存的 [`var/triton_gelu-ptx.txt`](https://github.com/stanford-cs336/lectures/blob/main/var/triton_gelu-ptx.txt) 核心指令摘录（面向 Blackwell `sm_100a`）：

```ptx
.version 8.8
.target sm_100a
.address_size 64

.visible .entry triton_gelu_kernel(
	.param .u64 .ptr .global .align 1 triton_gelu_kernel_param_0,
	.param .u64 .ptr .global .align 1 triton_gelu_kernel_param_1,
	.param .u32 triton_gelu_kernel_param_2,
...
)
.reqntid 128
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<121>;
	.reg .b64 	%rd<8>;

	ld.param.b64 	%rd5, [triton_gelu_kernel_param_0];
	ld.param.b64 	%rd6, [triton_gelu_kernel_param_1];
	mov.u32 	%r17, %ctaid.x;              // pid = tl.program_id(axis=0)
	shl.b32 	%r18, %r17, 10;              // start = pid * 1024 (BLOCK_SIZE)
	ld.param.b32 	%r19, [triton_gelu_kernel_param_2];
	mov.u32 	%r20, %tid.x;                // 线程块内线程索引 (0..127)
	shl.b32 	%r21, %r20, 2;
	and.b32 	%r22, %r21, 508;
	or.b32 	%r23, %r22, %r18;
	or.b32 	%r24, %r23, 512;
	setp.lt.s32 	%p1, %r23, %r19;         // mask 谓词 1: 前 4 个元素是否越界
	setp.lt.s32 	%p2, %r24, %r19;         // mask 谓词 2: 后 4 个元素是否越界
	mul.wide.s32 	%rd7, %r23, 4;
	add.s64 	%rd1, %rd5, %rd7;
	add.s64 	%rd2, %rd1, 2048;

	// 向量化全局内存读取：每个线程一次性读取两组 float4（共 8 个元素！）
	@%p1 ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];
	@%p2 ld.global.v4.b32 { %r5, %r6, %r7, %r8 }, [ %rd2 + 0 ];

	// 8 路展开的 GeLU 算术流水线（以 %r1..%r8 计算 0.044715*x^3 + x 等）
	mul.f32 	%r25, %r1, 0f3D372713;       // 0.044715f
	...
	fma.rn.f32 	%r41, %r33, %r1, %r1;        // x + 0.044715 * x^3
	...
	ex2.approx.f32 	%r66, %r65;              // 快速硬件 2^x 近似实现 exp(2a)
	...
	div.full.f32 	%r97, %r81, %r89;        // (exp - 1) / (exp + 1)

	// 向量化全局内存写回：将 8 个输出写回 HBM
	@%p1 st.global.v4.b32 [ %rd3 + 0 ], { %r9, %r10, %r11, %r12 };
	@%p2 st.global.v4.b32 [ %rd4 + 0 ], { %r13, %r14, %r15, %r16 };
	ret;
}
```

结合这段真实 PTX 输出，印证本讲对 PTX 汇编的四条核心观察：
1. `ld.global.v4.b32` 与 `st.global.v4.b32` 分别执行从全局显存（HBM）的向量化读取与写回（每次加载/写入 128 位 = 4 个 `float32`）；
2. `%ctaid.x` 是线程块索引（CTA ID，对应 `tl.program_id(0)`），`%tid.x` 是块内线程索引（`0..127`，由 `.reqntid 128` 指定每块 128 线程）；
3. `%f*` / `%r*` 寄存器承载浮点与通用 32 位寄存器数据（本例中以 `.b32` 通用寄存器 `%r1`–`%r120` 配合 `.f32` 指令处理）；
4. **线程粗化（Thread Coarsening）**：虽然 `BLOCK_SIZE = 1024`，但编译器自动只启动了 `128` 个线程，因此**单个线程同时处理 8 个元素**（两组 `v4` 向量化读写 + 8 路展开的算术计算）。

---

## 六、Triton 融合 Softmax：单块行内归约（`triton_softmax_example`）

前面讨论的 GeLU 是纯粹的逐元素算子；接下来我们将视线转向需要**跨元素聚合（Reduction）**的操作——**Softmax**（参考 [Triton 官方 Fused Softmax 教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)）。在注意力机制与概率分布输出中，Softmax 对矩阵的每一行做指数化并归一化：

```text
[0  0  0   ]   =>   [1/3  1/3  1/3]
[1  1  -inf]   =>   [1/2  1/2  0  ]
```

### 6.1 朴素 PyTorch 实现的 HBM 访存账本

对于形状为 $(M, N)$ 的二维输入矩阵，我们先逐行统计朴素 PyTorch 实现 `naive_softmax` 的全局显存读写次数：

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

- **朴素实现总计**：需要 **$5MN + M$ 次读** 与 **$3MN + 2M$ 次写**（总计 $8MN + 3M$ 次 HBM 访问）。
- **理想融合下界**：只需 **$MN$ 次读** 与 **$MN$ 次写**（总计 $2MN$ 次 HBM 访问），仅靠减少显存往返即可带来**约 $4\times$ 的理论加速**！

### 6.2 单块整行融合核函数 `triton_softmax_kernel`

当列数 $N$ 可以放入单个 Thread Block 时，我们可以为矩阵的每一行分配一个 Program Instance（`pid = row_idx`），一次性将整行读入片上，完成“求最大值 $\to$ 减最大值 $\to$ 求指数 $\to$ 求和 $\to$ 归一化”全部步骤，最后写回结果。

![Triton 融合 Softmax 单程序实例处理单行的流水线示意：每个程序实例（pid = row_idx）通过 tl.load 加载整行至片上，依次完成减最大值、指数与求和归约，最后通过 tl.store 写回 HBM](/assets/images/triton-softmax.png)

完整代码与验证如下（在测试样本 `x = [[5., 5, 5], [0, 0, 100]]` 上，`y1` 与 `y2` 均精确等于 `[[0.33333334, 0.33333334, 0.33333334], [3.78350585e-44, 3.78350585e-44, 1.0]]`）：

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

> **边界填充关键细节**：由于 `BLOCK_SIZE = triton.next_power_of_2(N)` 可能大于实际列数 `num_cols`，在 `tl.load` 中必须传入 `other=float("-inf")`——这样越界填充位置既不会抬高 `tl.max`，在求 `tl.exp(-inf)` 时又恰好变成 `0.0`，对 `tl.sum` 没有任何污染。

---

## 七、Triton Row Sum：超长行的分块归约（`triton_row_sum_example`）

在上面的 Softmax 例子中，整个一行都能装进一个 Block，因此块内归约可直接交由 Triton 处理。**但如果一行无法装进单个 Block 怎么办？** 例如：矩阵有 `4096` 列，而设定的 `BLOCK_SIZE` 仅为 `1024`。

**解决策略（分块归约 Tiled Reduction）**：
1. 将超长行切分为若干个长度为 `BLOCK_SIZE` 的分块（Tile，上例中共 $4096 / 1024 = 4$ 个 Tile）；
2. 块内每个线程维护一个局部寄存器累加器 `acc`，循环遍历所有 Tile 并向累加器累加；
3. 循环结束后，通过 Shared Memory 或 Warp Shuffle 在 `BLOCK_SIZE` 维度上做最终归约求和（`tl.sum(acc, axis=0)`）。

![Triton Row Sum 跨 Tile 分块累加与最终树形归约示意：Block 1（pid=1）通过 for 循环按步长 BLOCK_SIZE 依次读取 tile 0、tile 1 与带 mask 的 tile 2 累加到各线程私有寄存器 acc 中，最后经 tl.sum(acc) 完成树形归约写回 out[1]](/assets/images/triton-row-sum.png)

下面以简化的行求和 `row_sum` 为例给出完整代码（测试样本 `x = [[1., 2, 3, 4], [5, 6, 7, 8]]` 输出 `y1 = y2 = [10., 26.]`）：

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

---

## 八、Triton 矩阵乘与 ReLU 融合：二维分块（`triton_matmul_relu_example`）

矩阵乘法是深度学习的基石（Bread and butter）。给定 $A \in \mathbb{R}^{M \times K}$ 与 $B \in \mathbb{R}^{K \times N}$，计算 $C = A \cdot B \in \mathbb{R}^{M \times N}$：

```text
|        k                  n                     
|   [ A1 A2 A3 ]       [ B1 B2 B3 ]   [ C1 C2 C3 ]
| m [ A4 A5 A6 ]  *  k [ B4 B5 B6 ] = [ C4 C5 C6 ]
|   [ A7 A8 A9 ]       [ B7 B8 B9 ]   [ C7 C8 C9 ]
```

### 8.1 从朴素实现、理想模型到分块 Tiling 的算术强度演进

1. **朴素方案（Naive approach）**：
   - 固定输出位置 $(m, n)$，对每个 $k$ 从 HBM 读取 $A[m, k]$ 与 $B[k, n]$ 并乘累加，最后写入 $C[m, n]$。
   - **瓶颈**：需要 $M K N$ 次读、$M N$ 次写；**算术强度（Arithmetic Intensity）仅为 $O(1)$**。
   - **冗余观察**：计算 $C_4$ 与 $C_5$ 都要用到 $A_4, A_5, A_6$——我们可以把 $A_4, A_5, A_6$ 从 HBM 读入 **Shared Memory** 一次并重复复用！

2. **理想化方案（Idealized approach）**：
   - 将整张 $A$ 和 $B$ 全部载入 Shared Memory 再计算 $C$。
   - 访存降为 $M K + K N$ 次读、$M N$ 次写，达到理想的 **$O(N)$ 算术强度**。
   - **现实限制**：实际矩阵 $A$ 和 $B$ 通常远超单个 SM 的 256 KB Shared Memory 容量，无法整张装入。

3. **工程正解——分块 Tiling**：

![分块矩阵乘法 GEMM Tiling 访问模式与局部性示意：外层循环遍历 A 的行分块与 B 的列分块载入片上共享内存，内层循环复用分块元素完成乘累加，最终将输出 Tile 写回 C 的 HBM](/assets/images/gemm_tiled.png)

   - 将输出矩阵 $C$ 划分为若干个输出分块（Output Tiles，每个 Tile 对应一个 Thread Block）；
   - 固定 $C$ 中的某个输出分块，沿公共维 $K$ 迭代遍历每对 **（$A$ 的行 Tile，$B$ 的列 Tile）**：
     - 将当前 $A$ Tile 与 $B$ Tile 从 HBM 载入 Shared Memory；
     - 在片上对两个 Tile 执行局部矩阵乘；
     - 将结果累加到片上部分和累加器（`acc`）中；
   - 沿 $K$ 迭代完毕后，将最终输出 Tile 写回 HBM。
   - **算术强度**：提升至 **$O(\text{tile\_size})$**！
   - **额外红利（Bonus — Kernel Fusion）**：当需要紧接逐元素激活函数（如 $\mathrm{ReLU}(A @ B)$ 或 $\mathrm{GeLU}(A @ B)$）时，只需在写回 HBM 前直接在片上寄存器里对 `acc` 施加激活，完全省去一次额外的 HBM 读写往返！

### 8.2 多维张量的线性内存布局与步长（Stride）

回顾二维张量在物理一维内存中的线性寻址方式：

```python
x = torch.tensor([[0., 1, 2, 3], [4, 5, 6, 7]])
stride_row, stride_col = x.stride()  # (4, 1)
row = 1
col = 2
index = row * stride_row + col * stride_col  # 1 * 4 + 2 * 1 = 6
```

### 8.3 Triton 分块 MatMul + ReLU 完整实现

下面完整保留 `lecture_06.py` 中的 `naive_matmul_relu`、`triton_matmul_relu` 与 `matmul_relu_kernel` 实现（使用 `BLOCK_M=64, BLOCK_N=64, BLOCK_K=32` 二维网格分块与指针矩阵广播算术）：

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
    indices_k = tl.arange(0, BLOCK_K)                    # Row indices of a = column indices of b [BLOCK_K]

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

---

## 九、实验辅助工具函数与全讲总结

### 9.1 讲义测试与 PTX 导出工具函数

以下是 `lecture_06.py` 末尾提供的基准构造、正确性校验与 PTX 导出辅助代码：

```python
def run_operation1(dim: int, operation: Callable) -> Callable:
    # Setup: create one random dim x dim matrices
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

### 9.2 全讲核心总结

- **保证正确性靠编程模型**：熟悉 PyTorch、Triton 与 PTX 的分层抽象；
- **榨取高性能靠硬件认知**：深入理解 SMs、Warps、Occupancy、Bank Conflicts、Memory Coalescing 与 Wave Quantization；
- **用 Benchmarking 看清缩放规律**：通过预热 + 同步 + CUDA Events 识别发射固定开销区与立方计算增长区；
- **用 Profiling 定位真实瓶颈**：使用 `torch.profiler` 与 Nsight 看清究竟调用了哪些核函数及各阶段耗时；
- **Triton 的核心心智模型**：站在 Thread Block 视角思考——将 HBM 数据读入片上共享内存，在片上完成融合计算（Fusion），再一次性写回 HBM；
- **四大经典案例演进**：GeLU（逐元素融合）$\to$ Softmax（行内单块归约）$\to$ Row Sum（跨块分块归约）$\to$ MatMul + ReLU（二维分块 Tiling + Epilogue 融合）。

下一讲（Lecture 7）将从单卡核函数走向**多 GPU 集合通信与分布式数据并行训练（DDP / ZeRO / FSDP）**！
