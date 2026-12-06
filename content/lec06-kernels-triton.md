上一讲（[Lecture 5](../lec05-gpus-tpus/)）从宏观视角梳理了 GPU 硬件微架构与性能模型；本讲对应 `lecture_06.py`，转入单卡系统优化的两项核心工程实践：**基准测试与性能剖析**（Benchmarking & Profiling），以及**从零编写高性能 GPU 核函数**（Kernels）。

全讲按以下主流程展开（`lecture_06.py` 入口函数 `main`）：

```python
def main():
    text("Last lecture: high-level overview of GPUs and performance")
    text("This lecture: benchmarking/profiling + writing kernels")

    review_of_gpus()
    benchmarking_and_profiling()           # Where are the bottlenecks?
    naive_vs_builtin_vs_compiled_gelu()    # Apply it to the GeLU example

    # Write Triton kernels
    triton_introduction()
    triton_gelu_example()      # Elementwise operation
    triton_softmax_example()   # Reduction (row fits in a block)
    triton_row_sum_example()   # Reduction (row doesn't fit in block)
    triton_matmul_relu_example()    # Tiling: use shared memory
```

---

## 一、GPU 硬件与编程模型回顾

### 1.1 硬件规格与存储层次

编写高性能核函数的首要前提，是清楚计算单元与各级存储之间的容量与带宽差距。

![GPU 硬件存储层次与流式多处理器架构示意：多个 SM 各自配备片上寄存器与 L1 缓存/共享内存，共享片上 L2 缓存，并通过高带宽显存总线访问片外 HBM](/assets/images/gpu-hardware.png)

下表完整汇总了三代 NVIDIA 数据中心旗舰加速器（A100、H100、B200）的关键计算与存储参数：

| 加速器指标（Accelerator） | A100 | H100 | B200 |
| :--- | :---: | :---: | :---: |
| SM 数量（`# SMs`） | 108 | 132 | 148 |
| 寄存器容量（每 SM） | 256 KB | 256 KB | 256 KB |
| L1 缓存 + 共享内存容量（每 SM） | 192 KB | 256 KB | 256 KB |
| L2 缓存容量（全卡共享） | 40 MB | 50 MB | 96–126 MB |
| HBM 显存容量 | 80 GB | 80 GB | 192 GB |
| 寄存器带宽 | ~116 TB/s | ~401 TB/s | ~447 TB/s |
| L1 缓存 + 共享内存带宽 | ~19 TB/s | ~33 TB/s | ~40 TB/s |
| L2 缓存带宽 | ~5–8 TB/s | ~12 TB/s | ~17 TB/s |
| HBM 显存带宽 | 2 TB/s | 3.35 TB/s | 8 TB/s |

> 说明：上表中的 L1 与 L2 缓存带宽为粗略估算值（不同公开资料数据略有差异）。此外，B200 在寄存器与共享内存之间还为张量核心（Tensor Cores）配备了专用的张量内存（Tensor Memory, TMEM），但该层级对程序员不可见。

### 1.2 编程模型：Thread、Thread Block 与 Grid

CUDA 与 PTX 编程模型以三层层级结构抽象并发执行（参见官方图解：[NVIDIA PTX Grid with CTAs](https://docs.nvidia.com/cuda/parallel-thread-execution/_images/grid-with-CTAs.png)）：

- **Thread**（线程）：在一小部分数据上执行代码的基本单元。
- **Thread block**（线程块，又称协同线程阵列 Concurrent Thread Array, CTA）：一组线程的集合。
- **Grid**（网格）：全部线程块的集合。

此外，H100 与 B200 架构还引入了**线程块簇**（Thread Block Clusters），支持跨线程块访问分布式共享内存（Distributed Shared Memory）。

**为什么必须引入线程块层级？**

- 对于**逐元素操作**（Elementwise Operations，例如 GeLU），按线程建模最为自然：每个线程独立计算单个元素，即对 $i = 0, \dots, N-1$ 计算 $f(i)$。
- 对于 **Softmax** 或 **矩阵乘法**（Matrix Multiplication）等非逐元素操作，不同线程之间**必须通信**。
- 直接通过高带宽显存（High Bandwidth Memory, HBM）读写代价高昂，因此需要借助隶属于单个流式多处理器（Streaming Multiprocessor, SM）的片上**共享内存**（Shared Memory）。
- **线程块的定义本质上是访问同一块共享内存的一组线程**；正因如此，单个线程块会被完整调度到同一个 SM 上执行。在后文的 Triton 编程中，我们将直接以线程块为原生心智模型。

### 1.3 编程模型与硬件的交互

编程模型是对底层硬件的抽象：从原理上讲，仅靠编程模型即可保证计算**正确性**；但在工程实践中，**性能对底层硬件极度敏感**，必须理解以下五个硬件交互维度。

#### 1. 线程束与控制分歧

- 在线程块内部，线程按每组 32 个划分为**线程束**（Warp）。例如，一个包含 64 个线程的线程块由 2 个 Warp 组成：

```text
| TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT | TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT |
```

- 同一个 Warp 内的所有 32 个线程必须在 SM 上以**锁步**（Lockstep）方式执行完全相同的指令。
- **控制分歧**（Control Divergence）：如果同一 Warp 内的不同线程需要执行不同分支（`if A, else B`），硬件无法并行执行两条路径，只能将两条分支**串行化**执行（吞吐显著受损）：

```text
| AAAAAAAAA....................... |
| .........BBBBBBBBBBBBBBBBBBBBBBB |
```

- SM 会同时运行多个 Warp，并在某个 Warp 因等待 HBM 读写而阻塞时，以**零切换开销**切换到另一个就绪 Warp 执行，从而隐藏访存延迟。

#### 2. 线程束占用率

- 每个线程可使用 $0$ 到 $255$ 个寄存器。
- 单个线程消耗的寄存器越多，受 SM 寄存器总量限制，能够同时调度到该 SM 上的线程数就越少，即 **Warp 占用率**（Warp Occupancy）越低。
- 低占用率未必意味着低性能——如果每个线程承担了更多工作量，依然能打满算力或隐藏延迟；典型手段是**线程粗化**（Thread Coarsening），即让每个线程一次处理多个元素。

讲义先以“每块 64 线程、每线程 160 个寄存器、SM 共 65536 个寄存器”引入寄存器瓶颈直觉，随后用每块 128 线程的参数实际计算占用率（`lecture_06.py` 原代码与 B200 Trace 检视值如下）：

```python
# What we want to run
num_threads_per_block = 128
num_registers_per_thread = 160

# What hardware offers
max_registers = 65536  # Registers allowed per SM
max_warps = 64         # Concurrent warps allowed per SM

# What we can run at once
assert num_registers_per_thread <= 255
num_registers_per_block = num_threads_per_block * num_registers_per_thread  # @inspect num_registers_per_block
num_blocks = max_registers // num_registers_per_block  # Limited by registers @inspect num_blocks
num_warps = num_blocks * num_threads_per_block / 32  # @inspect num_warps
occupancy = num_warps / max_warps  # @inspect occupancy
```

上述计算的运行期检视结果：

- `num_registers_per_block = 20480`（$128 \times 160$）
- `num_blocks = 3`（$\lfloor 65536 / 20480 \rfloor$，受寄存器总量封顶）
- `num_warps = 12.0`（$3 \times 128 / 32$）
- `occupancy = 0.1875`（$12 / 64 = 18.75\%$）

#### 3. 共享内存存储体冲突

- 共享内存被划分为 **32 个存储体**（Bank），每个 Bank 宽度为 **4 字节**（连续 4 字节字按模 32 分布）：

```text
B00 B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B13 B14 B15 B16 B17 B18 B19 B20 B21 B22 B23 B24 B25 B26 B27 B28 B29 B30 B31
... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ...
... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ...
... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ... ...
```

- 每个时钟周期内，每个 Bank 只能响应一个线程的访问请求（除非多个线程读取完全相同的内存地址，此时硬件会触发广播）。
- 若多个线程同时访问同一 Bank 内的不同地址，访问会被强制串行化，即发生**存储体冲突**（Bank Conflict）。
- **最坏情形**：若一个矩阵的每一行恰好横跨全部 32 个 Bank，当 32 个线程同时按列读取第 0 列时，所有请求都会撞在 `B00` 上，触发 **32 路 Bank Conflict**。
- **矩阵乘中的必然矛盾**：计算 $A \cdot B$ 时需要同时按行访问 $A$、按列访问 $B$，冲突天然存在。
- **解法**：采用**交错重排**（Swizzling），例如利用 `row xor col` 重新映射共享内存布局，打散同列元素所在的 Bank 编号以消除冲突。

#### 4. HBM 合并访存

- 当一个 Warp 内的 32 个线程访问 HBM 时，内存控制器会将访问请求合并为以 **128 字节缓存行**（Cache Line）为单位的内存事务（Memory Coalescing）：

```text
M00 M01 M02 M03 M04 M05 M06 M07 M08 M09 M10 M11 M12 M13 M14 M15 M16 M17 M18 M19 M20 M21 M22 M23 M24 M25 M26 M27 M28 M29 M30 M31
M32 M33 M34 M35 M36 M37 M38 M39 M40 M41 M42 M43 M44 M45 M46 M47 M48 M49 M50 M51 M52 M53 M54 M55 M56 M57 M58 M59 M60 M61 M62 M63
```

- **最优情形（完全合并访存）**：Warp 内 32 个线程读取连续地址，全部落在同一条缓存行中（$32 \text{ threads} \times 4 \text{ bytes} = 128 \text{ bytes}$），仅触发一次全局显存事务。

#### 5. 块占用率与波次量化

线程块按**波次**（Waves）被调度到各个 SM 上执行（参见图解：[NVIDIA Developer Blog — Wave Quantization](https://developer-blogs.nvidia.com/wp-content/uploads/2019/06/pasted-image-0.png)）：

- 以拥有 **148 个 SM** 的 B200 为例，若核函数启动了 **160 个线程块**（假设每 SM 并发 1 块），第 1 波会填满全部 148 个 SM，而第 2 波仅有 12 个线程块在运行，其余 136 个 SM 处于空转状态。
- 这种最后一个波次线程块数量不足、导致部分 SM 闲置并拉低**块占用率**（Block Occupancy）的现象，称为**波次量化**（Wave Quantization）。
- **解法**：尽量使启动的线程块数量与 SM 数量整除对齐（典型地设为 SM 数量的整数倍）。

#### 小结

- **编程模型映射**：Grid（HBM）→ Thread Block（Shared Memory）→ Thread（Registers）。
- **性能决定因素**：Warps、Bank Conflicts、Memory Coalescing 与 Occupancy 等底层硬件细节直接决定最终执行效率。

---

## 二、基准测试与性能剖析

性能优化的标准工作流包含三个循环步骤：

1. 对当前代码进行 **Benchmark**（基准测试）与 **Profile**（性能剖析）；
2. 实施针对性修改；
3. 再次 **Benchmark** 与 **Profile**，验证真实收益。

其中，Benchmarking 回答“总耗时多久”，Profiling 回答“时间究竟花在哪里”。

### 2.1 Benchmarking：测量端到端耗时与维度缩放

基准测试测量某项操作的端到端挂钟耗时（Wall-clock time）。尽管它无法拆解内部子阶段开销，但在两件事上不可替代：

- 横向对比不同实现（哪种更快）；
- 刻画性能随输入规模（如矩阵维度）的变化规律。

工程中可以直接使用官方工具 [`torch.utils.benchmark`](https://pytorch.org/tutorials/recipes/recipes/benchmark.html)；本讲手写计时器以完整暴露每个底层细节：

```python
def benchmarking():
    text("Benchmarking measures the wall-clock time of performing some operation.")
    text("It only gives you end-to-end time, not where time is spent (profiling).")

    text("It is still useful for:")
    text("- comparing different implementations (which is faster?), and")
    text("- understanding how performance scales (e.g., with dimension).")

    text("You can use [`torch.utils.benchmark`](https://pytorch.org/tutorials/recipes/recipes/benchmark.html).")
    text("We will roll our own to make benchmarking more transparent.")

    # Benchmark matrix multiplication
    matmul = run_operation2(dim=1024, operation=lambda a, b: a @ b)
    result = benchmark(matmul)  # @inspect result

    # See how timing scales with dimension
    results = {}
    for dim in [256, 512, 1024, 2048, 4096, 8192]:
         results[dim] = benchmark(run_operation2(dim=dim, operation=lambda a, b: a @ b))  # @inspect results @stepover

    text("Note: time is roughly constant when dimension is small, then cubic scaling.")


def benchmark(run: Callable, num_warmups: int = 1, num_trials: int = 3) -> float:
    """Benchmark `func` by running it `num_trials`.  Return the average time."""
    # Warmup: first times might be slower due to compilation, etc.
    # Since we will run the kernel multiple times, the timing that matters is steady state.
    for _ in range(num_warmups):
        run()
    torch.cuda.synchronize()  # Wait for CUDA threads to finish (important!)

    # Time it for real now!
    times: list[float] = [] # @inspect times
    for trial in range(num_trials):  # Do it multiple times to capture variance
        # Use CUDA events for accurate GPU timing (avoid capturing CPU overhead)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()  # Start timing
        run()  # Actually perform computation
        end_event.record()  # End timing

        torch.cuda.synchronize()  # Wait for CUDA threads to finish

        times.append((start_event.elapsed_time(end_event)))  # @inspect times

    mean_time = mean(times)   # @inspect mean_time @stepover
    return mean_time
```

上述实现体现了 GPU 基准计时的三项铁律：

1. **预热**（Warmup）：首次执行包含 JIT 编译、上下文初始化等冷启动开销；工程关心的是稳态（Steady-state）性能。
2. **显式同步**（`torch.cuda.synchronize()`）：CUDA 核函数调用对 CPU 而言是异步入队的，不加同步测到的只是主机端发射时间而非 GPU 实际执行完的时间。
3. **使用 CUDA Events 计时**：通过 `torch.cuda.Event(enable_timing=True)` 在 GPU 流内记录设备端时间戳，再以 `elapsed_time`（毫秒）计算间隔，避免把 CPU 调度抖动混入计时；同时多次试验取均值以捕捉方差。

`lecture_06.py` 在 NVIDIA B200 上的实际运行记录如下：

- 单次 `dim = 1024` 三轮试验耗时：`[0.9670, 0.8406, 0.9104] ms`，均值 `0.9060 ms`。
- 矩阵乘随方阵维度 `dim` 变化的均值耗时：

| 矩阵维度 `dim` | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 平均耗时（ms） | 0.744 | 0.699 | 0.708 | 0.756 | 2.629 | 17.651 |

可见：当维度较小（$256 \sim 2048$）时，耗时近似恒定在 $0.7\text{ ms}$ 附近（固定开销主导且未打满算力）；当维度继续增大（$4096 \to 8192$，边长翻倍），耗时进入**立方级缩放**（Cubic Scaling，$O(N^3)$，$2.629\text{ ms} \to 17.651\text{ ms}$）。

### 2.2 Profiling：定位底层 CUDA 核函数与耗时分布

性能剖析不仅能定位耗时热点，还能揭示 PyTorch 高层 API 之下究竟执行了哪些底层 CUDA 核函数。PyTorch 内置了 [PyTorch Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)；在课程作业（[Assignment 2](../asst2-systems/)）中，还将使用 NVIDIA Nsight 获取更细粒度的硬件级时间线。

以下为 `lecture_06.py` 对 `add(dim=2048)`、`matmul(dim=2048)` 与 `matmul(dim=128)` 进行剖析的完整代码：

```python
def profiling():
    text("While benchmarking looks at end-to-end time, profiling looks at where time is spent.")
    text("Independent of time, profiling also helps you understand what's going under the hood.")

    text("PyTorch has a built-in [profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html).")
    text("In your assignment, you will use nsight to get more details.")

    text("## add(dim=2048)")
    add_profile = profile(run_operation2(dim=2048, operation=lambda a, b: a + b))
    text(add_profile, verbatim=True)

    text("## matmul(dim=2048)")
    matmul_profile = profile(run_operation2(dim=2048, operation=lambda a, b: a @ b)) # @stepover
    text(matmul_profile, verbatim=True)

    text("## matmul(dim=128)")
    matmul_profile = profile(run_operation2(dim=128, operation=lambda a, b: a @ b)) # @stepover
    text(matmul_profile, verbatim=True)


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

#### B200 实测 Profiler 输出表

1. `add(dim=2048)`：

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

2. `matmul(dim=2048)`：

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

3. `matmul(dim=128)`：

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

#### 核心观察

- 从表格中可以直接看到实际被调用的底层 CUDA 核函数名称。
- 张量维度变化时，底层会自动派发不同的 CUDA 核函数（例如 `dim=2048` 选用 `64x64x16` 分块，而 `dim=128` 选用 `32x32x16` 分块）。
- 核函数名称本身就透露了大量实现信息。以 `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x64x16_1x1x1_3_nnn_align1_bi...` 为例：
  - `cutlass`：NVIDIA 官方 CUDA 线性代数库；
  - `sm100`：对应 NVIDIA Blackwell 架构（B200）；
  - `f32`：`float32` 单精度浮点数；
  - `64x64x16`：分块（Tile）形状（将在第八节详细展开）。

---

## 三、算子融合实战：GeLU 对比剖析

将上述基准测试与剖析方法应用到 [GeLU 激活函数](https://pytorch.org/docs/stable/generated/torch.nn.GELU.html)（`tanh` 近似形式）：

$$\mathrm{GeLU}(x) \approx 0.5 \cdot x \cdot \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right), \qquad \sqrt{\frac{2}{\pi}} \approx 0.79788456$$

以下对比三种实现：

1. `naive_gelu`：在 PyTorch 中按公式逐步拼接（未融合）；
2. `builtin_gelu`：调用 PyTorch 内置 `torch.nn.functional.gelu(..., approximate="tanh")`（内置融合）；
3. `compiled_gelu`：使用 `torch.compile(naive_gelu)` 编译朴素实现。

```python
def naive_gelu(x: torch.Tensor):
    # tanh approximation to the gelu activation function
    # https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html
    return 0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))


def builtin_gelu(x: torch.Tensor):
    # PyTorch's built-in GeLU with the tanh approximation
    return torch.nn.functional.gelu(x, approximate="tanh")


def naive_vs_builtin_vs_compiled_gelu():
    text("Let's benchmark and profile the [GeLU activation function](https://pytorch.org/docs/stable/generated/torch.nn.GELU.html).")

    x = torch.tensor([1.])  # @inspect x

    # 1. Implementation naively from scratch in PyTorch (non-fused)
    y1 = naive_gelu(x)  # @inspect y1

    # 2. Built-in PyTorch implementation (fused)
    y2 = builtin_gelu(x)  # @inspect y2
    check_equal_1d(naive_gelu, builtin_gelu)  # Check it works

    # 3. Use PyTorch compiler on the naive implementation
    compiled_gelu = torch.compile(naive_gelu)  # @stepover
    y3 = compiled_gelu(x)  # @inspect y3 @stepover
    check_equal_1d(naive_gelu, compiled_gelu)  # Check it works (compilation shouldn't change semantics) @stepover

    # Benchmarking
    naive_time = benchmark(run_operation1(dim=16384, operation=naive_gelu)) # @inspect naive_time @stepover
    builtin_time = benchmark(run_operation1(dim=16384, operation=builtin_gelu)) # @inspect builtin_time @stepover
    compiled_time = benchmark(run_operation1(dim=16384, operation=compiled_gelu)) # @inspect compiled_time @stepover
    text("The builtin and compiled versions are significantly faster!")

    text("To understand why, let's look at the profiler to see where time is being spent.")

    text("## naive_gelu")
    naive_gelu_profile = profile(run_operation1(dim=16384, operation=naive_gelu))  # @stepover
    text(naive_gelu_profile, verbatim=True)

    text("## builtin_gelu")
    builtin_gelu_profile = profile(run_operation1(dim=16384, operation=builtin_gelu))  # @stepover
    text(builtin_gelu_profile, verbatim=True)

    text("## compiled_gelu")
    compiled_gelu_profile = profile(run_operation1(dim=16384, operation=compiled_gelu))  # @stepover
    text(compiled_gelu_profile, verbatim=True)
```

### 3.1 基准测试与 Profiler 对比结果

在输入 `x = torch.tensor([1.])` 上，三种实现的输出均一致为 `tensor([0.8412])`（精确值 `0.8411920070648193`），且全部通过 `check_equal_1d`（`atol=1e-6`）。在 $16384 \times 16384$ 矩阵上的 B200 实测对比如下：

| 实现方式 | 端到端基准耗时（ms） | Profiler CUDA 总耗时 | 启动 CUDA 核函数次数 | 是否算子融合 |
| :--- | :---: | :---: | :---: | :---: |
| `naive_gelu` | 3.833 | 3.384 ms | 9 | 否（无融合） |
| `builtin_gelu` | 0.731 | 304.640 us | 1 | 是（内置融合核） |
| `compiled_gelu` | 1.083 | 342.178 us | 1 | 是（自动生成 Triton 核） |

内置版本与编译版本显著快于朴素版本。以下是三份完整的 Profiler 输出表：

1. `naive_gelu`：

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

2. `builtin_gelu`：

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

3. `compiled_gelu`：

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

**结论要点**：

- **朴素实现**：拆分为 9 次独立的 CUDA 核函数启动，每步中间张量都要往返 HBM，没有任何融合（**no fusion**）。
- **内置版本与编译版本**：全部运算合并为单个核函数（**kernel fusion**），整个过程只需从 HBM 读 1 次、向 HBM 写 1 次，设备端计算耗时缩短约 $10\times$。
- 观察 `compiled_gelu` 的核函数名 `triton_poi_fused_add_mul_tanh_0`——`torch.compile` 底层生成的正是一个 **Triton 核函数**。

---

## 四、Triton 编程模型与 CUDA 对比

回顾 GPU 的三层网格抽象（[NVIDIA PTX Grid with CTAs](https://docs.nvidia.com/cuda/parallel-thread-execution/_images/grid-with-CTAs.png)），CUDA 与 Triton 的核心区别在于程序员所编写代码对应的抽象层级：

| 对比维度 | CUDA（NVIDIA 开发） | Triton（OpenAI 开发） |
| :--- | :--- | :--- |
| 编程粒度 | 指定**每个线程**（Thread）执行的操作 | 指定**每个线程块**（Thread Block）执行的操作 |
| 核心优势 | 具备最细粒度的底层硬件控制能力 | 通用场景下已足够强大，尤其是入门与快速开发阶段 |
| 主要代价 | 需要手动管理更多细节（例如共享内存布局与同步） | 隐藏线程级调度细节，由编译器自动优化 |
| 核心概念框架 | 单线程索引逻辑与显式线程协作 | 将数据加载至片上共享内存 → 在片上完成融合计算 → 写回全局内存 |

---

## 五、Triton GeLU 核函数与 PTX 汇编解析

### 5.1 块划分与核函数实现

在 Triton 中，我们将长度为 `num_elements` 的连续一维张量按 `BLOCK_SIZE = 1024` 划分为多个块，每个程序实例负责一个块：

```text
| T T T T T T T T | T T T T T T T T | T T T T T T T T | T T T T T T T T |
|    Block 0      |    Block 1      |     Block 2     |    Block 3     |
```

完整实现如下（在 `x = torch.randn(8192)` 上，`num_elements = 8192`，`num_blocks = 8`）：

```python
def triton_gelu_example():
    text("Let's write the Triton kernel for GeLU.")

    x = torch.randn(8192, device=cuda_if_available())
    y = triton_gelu(x)

    check_equal_1d(triton_gelu, naive_gelu)  # Check for correctness @stepover


def triton_gelu(x: torch.Tensor):
    # Check input
    assert x.is_cuda
    assert x.is_contiguous()

    # Allocate output tensor
    y = torch.empty_like(x)

    # Determine grid (elements divided into blocks)
    # | T T T T T T T T | T T T T T T T T | T T T T T T T T | T T T T T T T T |
    # |    Block 0      |    Block 1      |     Block 2     |    Block 3     |
    num_elements = x.numel()  # @inspect num_elements
    BLOCK_SIZE = 1024  # Number of threads
    num_blocks = triton.cdiv(num_elements, BLOCK_SIZE)  # @inspect num_blocks

    # Launch the kernel
    kernel = triton_gelu_kernel[(num_blocks,)](x, y, num_elements, BLOCK_SIZE=BLOCK_SIZE)

    # Write out PTX (look at this later)
    output_ptx("triton_gelu", kernel)  # @stepover

    return y


@triton.jit
def triton_gelu_kernel(x_ptr, y_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    # Input starts at `x_ptr`
    # Output starts at `y_ptr`

    # | T T T T T T T T | T T T T T T T T | T T T T T T T T | T T T T T T T T |
    # |    Block 0      |    Block 1      |     Block 2     |    Block 3     |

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

实现要点说明：

- `triton.cdiv(num_elements, BLOCK_SIZE)` 执行向上取整除法，确保即使 `num_elements` 不是 `BLOCK_SIZE` 的整数倍也能完整覆盖尾部元素；
- `mask = offsets < num_elements` 同时传入 `tl.load` 与 `tl.store`，防止越界读写全局内存；
- 由于 `triton.language` 未直接提供 `tl.tanh`，这里利用恒等式 $\tanh(a) = \frac{e^{2a} - 1}{e^{2a} + 1}$ 用 `tl.exp(2 * a)` 完成等价计算；
- `BLOCK_SIZE: tl.constexpr` 声明编译期常量，使编译器得以在生成 PTX 时静态展开循环并选择最优向量化宽度。

### 5.2 生成的 PTX 汇编剖析

Triton 会将核函数编译为 **PTX**（Parallel Thread Execution）——一种面向 GPU 的虚拟汇编语言。以下为 `output_ptx("triton_gelu", kernel)` 在 B200（`sm_100a`）上生成的完整 `triton_gelu_kernel` PTX 函数体（源文件：[var/triton_gelu-ptx.txt](https://github.com/stanford-cs336/lectures/blob/main/var/triton_gelu-ptx.txt)）：

```ptx
//
// Generated by LLVM NVPTX Back-End
//

.version 8.8
.target sm_100a
.address_size 64

	// .globl	triton_gelu_kernel      // -- Begin function triton_gelu_kernel
                                        // @triton_gelu_kernel
.visible .entry triton_gelu_kernel(
	.param .u64 .ptr .global .align 1 triton_gelu_kernel_param_0,
	.param .u64 .ptr .global .align 1 triton_gelu_kernel_param_1,
	.param .u32 triton_gelu_kernel_param_2,
	.param .u64 .ptr .global .align 1 triton_gelu_kernel_param_3,
	.param .u64 .ptr .global .align 1 triton_gelu_kernel_param_4
)
.reqntid 128
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<121>;
	.reg .b64 	%rd<8>;
	.loc	1 363 0                         // lecture_06.py:363:0
$L__func_begin0:
	.loc	1 363 0                         // lecture_06.py:363:0

// %bb.0:
	ld.param.b64 	%rd5, [triton_gelu_kernel_param_0];
	ld.param.b64 	%rd6, [triton_gelu_kernel_param_1];
$L__tmp0:
	.loc	1 370 24                        // lecture_06.py:370:24
	mov.u32 	%r17, %ctaid.x;
	.loc	1 371 18                        // lecture_06.py:371:18
	shl.b32 	%r18, %r17, 10;
	ld.param.b32 	%r19, [triton_gelu_kernel_param_2];
	.loc	1 374 35                        // lecture_06.py:374:35
	mov.u32 	%r20, %tid.x;
	shl.b32 	%r21, %r20, 2;
	and.b32 	%r22, %r21, 508;
	.loc	1 374 22                        // lecture_06.py:374:22
	or.b32 	%r23, %r22, %r18;
	or.b32 	%r24, %r23, 512;
	.loc	1 377 21                        // lecture_06.py:377:21
	setp.lt.s32 	%p1, %r23, %r19;
	setp.lt.s32 	%p2, %r24, %r19;
	.loc	1 380 24                        // lecture_06.py:380:24
	mul.wide.s32 	%rd7, %r23, 4;
	add.s64 	%rd1, %rd5, %rd7;
	add.s64 	%rd2, %rd1, 2048;
	.loc	1 380 16                        // lecture_06.py:380:16
	// begin inline asm
	mov.u32 %r1, 0x0;
	mov.u32 %r2, 0x0;
	mov.u32 %r3, 0x0;
	mov.u32 %r4, 0x0;
	@%p1 ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];
	// end inline asm
	// begin inline asm
	mov.u32 %r5, 0x0;
	mov.u32 %r6, 0x0;
	mov.u32 %r7, 0x0;
	mov.u32 %r8, 0x0;
	@%p2 ld.global.v4.b32 { %r5, %r6, %r7, %r8 }, [ %rd2 + 0 ];
	// end inline asm
	.loc	1 384 37                        // lecture_06.py:384:37
	mul.f32 	%r25, %r1, 0f3D372713;
	mul.f32 	%r26, %r2, 0f3D372713;
	mul.f32 	%r27, %r3, 0f3D372713;
	mul.f32 	%r28, %r4, 0f3D372713;
	mul.f32 	%r29, %r5, 0f3D372713;
	mul.f32 	%r30, %r6, 0f3D372713;
	mul.f32 	%r31, %r7, 0f3D372713;
	mul.f32 	%r32, %r8, 0f3D372713;
	.loc	1 384 41                        // lecture_06.py:384:41
	mul.f32 	%r33, %r25, %r1;
	mul.f32 	%r34, %r26, %r2;
	mul.f32 	%r35, %r27, %r3;
	mul.f32 	%r36, %r28, %r4;
	mul.f32 	%r37, %r29, %r5;
	mul.f32 	%r38, %r30, %r6;
	mul.f32 	%r39, %r31, %r7;
	mul.f32 	%r40, %r32, %r8;
	.loc	1 384 26                        // lecture_06.py:384:26
	fma.rn.f32 	%r41, %r33, %r1, %r1;
	fma.rn.f32 	%r42, %r34, %r2, %r2;
	fma.rn.f32 	%r43, %r35, %r3, %r3;
	fma.rn.f32 	%r44, %r36, %r4, %r4;
	fma.rn.f32 	%r45, %r37, %r5, %r5;
	fma.rn.f32 	%r46, %r38, %r6, %r6;
	fma.rn.f32 	%r47, %r39, %r7, %r7;
	fma.rn.f32 	%r48, %r40, %r8, %r8;
	.loc	1 384 22                        // lecture_06.py:384:22
	mul.f32 	%r49, %r41, 0f3F4C422A;
	mul.f32 	%r50, %r42, 0f3F4C422A;
	mul.f32 	%r51, %r43, 0f3F4C422A;
	mul.f32 	%r52, %r44, 0f3F4C422A;
	mul.f32 	%r53, %r45, 0f3F4C422A;
	mul.f32 	%r54, %r46, 0f3F4C422A;
	mul.f32 	%r55, %r47, 0f3F4C422A;
	mul.f32 	%r56, %r48, 0f3F4C422A;
	.loc	1 385 21                        // lecture_06.py:385:21
	fma.rn.f32 	%r57, %r41, 0f3F4C422A, %r49;
	fma.rn.f32 	%r58, %r42, 0f3F4C422A, %r50;
	fma.rn.f32 	%r59, %r43, 0f3F4C422A, %r51;
	fma.rn.f32 	%r60, %r44, 0f3F4C422A, %r52;
	fma.rn.f32 	%r61, %r45, 0f3F4C422A, %r53;
	fma.rn.f32 	%r62, %r46, 0f3F4C422A, %r54;
	fma.rn.f32 	%r63, %r47, 0f3F4C422A, %r55;
	fma.rn.f32 	%r64, %r48, 0f3F4C422A, %r56;
	.loc	1 385 17                        // lecture_06.py:385:17
	mul.f32 	%r65, %r57, 0f3FB8AA3B;
	ex2.approx.f32 	%r66, %r65;
	mul.f32 	%r67, %r58, 0f3FB8AA3B;
	ex2.approx.f32 	%r68, %r67;
	mul.f32 	%r69, %r59, 0f3FB8AA3B;
	ex2.approx.f32 	%r70, %r69;
	mul.f32 	%r71, %r60, 0f3FB8AA3B;
	ex2.approx.f32 	%r72, %r71;
	mul.f32 	%r73, %r61, 0f3FB8AA3B;
	ex2.approx.f32 	%r74, %r73;
	mul.f32 	%r75, %r62, 0f3FB8AA3B;
	ex2.approx.f32 	%r76, %r75;
	mul.f32 	%r77, %r63, 0f3FB8AA3B;
	ex2.approx.f32 	%r78, %r77;
	mul.f32 	%r79, %r64, 0f3FB8AA3B;
	ex2.approx.f32 	%r80, %r79;
	.loc	1 386 18                        // lecture_06.py:386:18
	add.f32 	%r81, %r66, 0fBF800000;
	add.f32 	%r82, %r68, 0fBF800000;
	add.f32 	%r83, %r70, 0fBF800000;
	add.f32 	%r84, %r72, 0fBF800000;
	add.f32 	%r85, %r74, 0fBF800000;
	add.f32 	%r86, %r76, 0fBF800000;
	add.f32 	%r87, %r78, 0fBF800000;
	add.f32 	%r88, %r80, 0fBF800000;
	.loc	1 386 30                        // lecture_06.py:386:30
	add.f32 	%r89, %r66, 0f3F800000;
	add.f32 	%r90, %r68, 0f3F800000;
	add.f32 	%r91, %r70, 0f3F800000;
	add.f32 	%r92, %r72, 0f3F800000;
	add.f32 	%r93, %r74, 0f3F800000;
	add.f32 	%r94, %r76, 0f3F800000;
	add.f32 	%r95, %r78, 0f3F800000;
	add.f32 	%r96, %r80, 0f3F800000;
	.loc	1 386 24                        // lecture_06.py:386:24
	div.full.f32 	%r97, %r81, %r89;
	div.full.f32 	%r98, %r82, %r90;
	div.full.f32 	%r99, %r83, %r91;
	div.full.f32 	%r100, %r84, %r92;
	div.full.f32 	%r101, %r85, %r93;
	div.full.f32 	%r102, %r86, %r94;
	div.full.f32 	%r103, %r87, %r95;
	div.full.f32 	%r104, %r88, %r96;
	.loc	1 387 14                        // lecture_06.py:387:14
	mul.f32 	%r105, %r1, 0f3F000000;
	mul.f32 	%r106, %r2, 0f3F000000;
	mul.f32 	%r107, %r3, 0f3F000000;
	mul.f32 	%r108, %r4, 0f3F000000;
	mul.f32 	%r109, %r5, 0f3F000000;
	mul.f32 	%r110, %r6, 0f3F000000;
	mul.f32 	%r111, %r7, 0f3F000000;
	mul.f32 	%r112, %r8, 0f3F000000;
	.loc	1 387 23                        // lecture_06.py:387:23
	add.f32 	%r113, %r97, 0f3F800000;
	add.f32 	%r114, %r98, 0f3F800000;
	add.f32 	%r115, %r99, 0f3F800000;
	add.f32 	%r116, %r100, 0f3F800000;
	add.f32 	%r117, %r101, 0f3F800000;
	add.f32 	%r118, %r102, 0f3F800000;
	add.f32 	%r119, %r103, 0f3F800000;
	add.f32 	%r120, %r104, 0f3F800000;
	.loc	1 387 19                        // lecture_06.py:387:19
	mul.f32 	%r9, %r105, %r113;
	mul.f32 	%r10, %r106, %r114;
	mul.f32 	%r11, %r107, %r115;
	mul.f32 	%r12, %r108, %r116;
	mul.f32 	%r13, %r109, %r117;
	mul.f32 	%r14, %r110, %r118;
	mul.f32 	%r15, %r111, %r119;
	mul.f32 	%r16, %r112, %r120;
	.loc	1 390 21                        // lecture_06.py:390:21
	add.s64 	%rd3, %rd6, %rd7;
	add.s64 	%rd4, %rd3, 2048;
	.loc	1 390 30                        // lecture_06.py:390:30
	// begin inline asm
	@%p1 st.global.v4.b32 [ %rd3 + 0 ], { %r9, %r10, %r11, %r12 };
	// end inline asm
	// begin inline asm
	@%p2 st.global.v4.b32 [ %rd4 + 0 ], { %r13, %r14, %r15, %r16 };
	// end inline asm
	.loc	1 390 4                         // lecture_06.py:390:4
	ret;
$L__tmp1:
$L__func_end0:
                                        // -- End function
}
```

从这段 PTX 汇编中可以读出四条关键观察：

1. `ld.global.*` 与 `st.global.*`（此处向量化为 `ld.global.v4.b32` 与 `st.global.v4.b32`）负责从全局显存读取与写回数据；
2. `%ctaid.x` 是线程块索引（对应 `tl.program_id(0)`），`%tid.x` 是块内线程索引（由 `.reqntid 128` 指定每块 128 个线程）；
3. PTX 中通常以 `%f*` 表示浮点寄存器、以 `%r*` 表示整数或 32 位通用寄存器（本版 NVPTX 后端统一将 32 位寄存器声明为 `.reg .b32 %r<121>`，并通过 `.f32` 指令解释其中的浮点值）；
4. **线程粗化**（Thread Coarsening）：虽然每个块处理 `BLOCK_SIZE = 1024` 个元素，但硬件仅启动 `128` 个线程，**单个线程同时处理 8 个元素**（两条 `v4` 128 位向量化加载 + 8 路展开的乘加与 `ex2.approx.f32` 流水线 + 两条 `v4` 向量化写回）。

---

## 六、Triton 融合 Softmax：单块行内归约

前述 GeLU 属于逐元素算子；接下来转向需要跨元素聚合的**归约操作**（Reduction），以 Softmax 为例（大致遵循官方教程 [Triton Fused Softmax Tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)）。

Softmax 广泛用于注意力机制与概率分布生成，其作用是对矩阵每一行求指数并归一化：

```text
[0 0 0]      =>   [1/3 1/3 1/3]
[1 1 -inf]        [1/2 1/2 0  ]
```

### 6.1 朴素实现与 HBM 访存核算

对于 $M \times N$ 矩阵，先看朴素 PyTorch 实现 `naive_softmax`，逐行统计全局显存读写次数：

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

- 朴素实现累计产生 $5MN + M$ 次读与 $3MN + 2M$ 次写，总访存量为 $8MN + 3M$；
- 理论上，只需 $MN$ 次读与 $MN$ 次写（总访存量 $2MN$），通过融合即可获得约 $4\times$ 的访存带宽加速。

### 6.2 单块整行融合核函数

当单行能够完整放进一个线程块时，只需为每一行分配一个程序实例（`row_idx = tl.program_id(0)`），一次性将整行读入片上，完成全部数值稳定 Softmax 计算后再写回 HBM。

![Triton 融合 Softmax 示意图：每个程序实例处理矩阵的一整行，通过一次全局加载将整行读入片上完成求最大值、减最大值、指数与求和归约，再一次写回全局显存](/assets/images/triton-softmax.png)

完整代码如下：

```python
def triton_softmax_example():
    text("So far, we've looked at elementwise operations in Triton (e.g., GeLU).")
    text("Now let us look at operations that aggregate over multiple values.")

    text("We will roughly follow the Triton fused softmax tutorial: "), link("https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html")

    text("Recall the softmax operation is used in attention and generating probabilities.")
    text("Exponentiate and normalize each row of a matrix:")
    text("[0 0 0]      =>   [1/3 1/3 1/3]", verbatim=True)
    text("[1 1 -inf]        [1/2 1/2 0  ]", verbatim=True)

    text("Let's first start with the naive implementation and keep track of reads/writes.")
    x = torch.tensor([
        [5., 5, 5],
        [0, 0, 100],
    ], device=cuda_if_available())
    y1 = naive_softmax(x) # @inspect y1

    text("Now let us write the Triton kernel.")
    image("images/triton-softmax.png", width=600)
    y2 = triton_softmax(x)  # @inspect y2

    # Check our implementations are correct
    check_equal_2d(pytorch_softmax, naive_softmax) # @stepover
    check_equal_2d(pytorch_softmax, triton_softmax) # @stepover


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

实现细节与实测验证：

- Triton 要求 `tl.arange(0, BLOCK_SIZE)` 的长度为 2 的幂，因此宿主端通过 `triton.next_power_of_2(N)` 计算 `block_size`；
- 当 `col_offsets >= num_cols` 时，加载掩码填充 `other=float("-inf")`：负无穷既不会影响 `tl.max`，经 `tl.exp` 后又恰好变为 `0.0`，不污染分母 `tl.sum`；
- 在测试矩阵 `[[5., 5, 5], [0, 0, 100]]` 上，`y1` 与 `y2` 均输出 `[[0.33333334, 0.33333334, 0.33333334], [3.78350585e-44, 3.78350585e-44, 1.0]]`，并通过 $2048 \times 2048$ 随机矩阵的 `check_equal_2d` 校验。

---

## 七、Triton Row Sum：超长行的分块归约

在 Softmax 示例中，整行能放进单个线程块，块内归约完全由 Triton 自动完成。但如果一行放不进单个块——例如矩阵有 `4096` 列，而 `BLOCK_SIZE` 为 `1024`——就需要引入**分块归约**策略：

1. 将一整行切分为若干分块（Tile，上例中为 $4096 / 1024 = 4$ 个 Tile）；
2. 每个线程在循环中依次遍历各个 Tile，将元素累加到自己的局部累加器中；
3. 遍历结束后，再对块内所有线程的累加器执行一次最终归约求和（由底层共享内存或 Warp Shuffle 完成）。

![Triton Row Sum 分块归约示意：每个线程块负责一行，通过循环依次读取各列分块并累加到块内累加器，最后调用 tl.sum 归约为标量写回输出](/assets/images/triton-row-sum.png)

以更简洁的行求和（Row Sum）为例，完整实现如下（输入 `[[1., 2, 3, 4], [5, 6, 7, 8]]` 时，`y1` 与 `y2` 均返回 `[10., 26.]`）：

```python
def triton_row_sum_example():
    text("In the softmax example, an entire row fits in a block, so the reduction happens within a block (handled by Triton).")
    text("What if the row doesn't fit in a block?")
    text("Example: 4096 columns, but block size is 1024...")

    text("Strategy:")
    text("- Break up row into tiles (4 in the example above)")
    text("- Each thread iterates over tiles and accumulates a sum")
    text("- Do final reduction (sum) over accumulators of each thread (shared memory or warp shuffles)")

    text("Consider the simpler example (row sum instead of softmax):")
    x = torch.tensor([[1., 2, 3, 4], [5, 6, 7, 8]], device=cuda_if_available())  # @inspect x
    y1 = builtin_row_sum(x)  # @inspect y1

    image("images/triton-row-sum.png", width=600)

    y2 = triton_row_sum(x)  # @inspect y2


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

## 八、Triton 矩阵乘与 ReLU 融合：二维分块

矩阵乘法是深度学习最核心的计算原语。考虑 $A \in \mathbb{R}^{M \times K}$ 与 $B \in \mathbb{R}^{K \times N}$ 相乘得到 $C \in \mathbb{R}^{M \times N}$：

```text
|        k                  n                     
|   [ A1 A2 A3 ]       [ B1 B2 B3 ]   [ C1 C2 C3 ]
| m [ A4 A5 A6 ]  *  k [ B4 B5 B6 ] = [ C4 C5 C6 ]
|   [ A7 A8 A9 ]       [ B7 B8 B9 ]   [ C7 C8 C9 ]
```

### 8.1 访存复杂度与算术强度演进

1. **朴素方案**（Naive Approach）：
   - 固定任意输出坐标 $(m, n)$，遍历每个 $k$ 从 HBM 读取 $A[m, k]$ 与 $B[k, n]$ 并乘累加，最终写回 $C[m, n]$。
   - **瓶颈**：需要 $M K N$ 次读、$M N$ 次写，**算术强度**（Arithmetic Intensity）仅为 $O(1)$。
   - **数据复用机会**：计算 $C_4$ 与 $C_5$ 都需要读取 $A_4, A_5, A_6$——借助**共享内存**，完全可以从 HBM 只读一次并复用于多个输出元素。

2. **理想化方案**（Idealized Approach）：
   - 将整个 $A$ 和 $B$ 全部加载进共享内存后再计算 $C$。
   - 访存降为 $M K + K N$ 次读、$M N$ 次写，达到理想的 $O(N)$ 算术强度。
   - **现实限制**：$A$ 与 $B$ 通常远超单个 SM 的共享内存容量，无法整张装入。

3. **分块方案**（Tiling）：

![分块矩阵乘法 GEMM Tiling 访问模式示意：将输出矩阵 C 划分为若干输出分块，沿公共维 K 迭代加载 A 的行分块与 B 的列分块至共享内存，在片上完成局部矩阵乘并累加部分和，最终写回 C](/assets/images/gemm_tiled.png)

   - 核心思想：将输出矩阵 $C$ 划分为若干**输出分块**（Output Tiles），每个输出分块对应一个线程块。
   - 固定 $C$ 中的一个输出分块，沿共享维 $K$ 迭代遍历每一对（$A$ 的行分块，$B$ 的列分块）：
     - 将对应的 $A$ 分块与 $B$ 分块从 HBM 加载至共享内存；
     - 在片上对两个分块执行局部矩阵乘法；
     - 将乘积累加到片上部分和累加器中。
   - 循环结束后，将最终输出分块一次性写回 HBM。
   - **算术强度**：提升至 $O(\text{tile\_size})$。
   - **额外收益（Kernel Fusion）**：当矩阵乘后需要紧接逐元素激活函数（如 $\mathrm{GeLU}(A \cdot B)$ 或 $\mathrm{ReLU}(A \cdot B)$）时，只需在写回 HBM 前直接在片上对累加器施加激活，无需任何额外显存往返。

### 8.2 线性内存布局与 Stride 寻址

实现二维分块核函数前，回顾多维张量在物理内存中的线性化索引规则：

```python
x = torch.tensor([[0., 1, 2, 3], [4, 5, 6, 7]])  # @inspect x
stride_row, stride_col = x.stride()  # @inspect stride_row stride_col
row = 1
col = 2
index = row * stride_row + col * stride_col  # @inspect index
```

运行期检视值：`stride_row = 4`，`stride_col = 1`，`index = 1 * 4 + 2 * 1 = 6`（恰好对应元素 `6.0`）。

### 8.3 分块 MatMul + ReLU 完整实现

以下保留 `lecture_06.py` 中 `triton_matmul_relu_example`、`naive_matmul_relu`、`triton_matmul_relu` 与 `matmul_relu_kernel` 的完整代码：

```python
a = torch.randn(1024, 1024, device=cuda_if_available())
b = torch.randn(1024, 1024, device=cuda_if_available())
c = naive_matmul_relu(a, b)
c = triton_matmul_relu(a, b)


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

核函数逐行要点解析：

- **二维程序网格**：`grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))`，每个程序实例由 `(pid_m, pid_n)` 定位输出矩阵 $C$ 中尺寸为 `BLOCK_M x BLOCK_N`（$64 \times 64$）的一个分块；
- **二维指针矩阵广播**：利用 `[:, None]` 与 `[None, :]` 广播，构造形状为 `[BLOCK_M, BLOCK_K]` 的 `a_ptrs` 与 `[BLOCK_K, BLOCK_N]` 的 `b_ptrs`（注：代码注释中 `indices_k` 实际对应 $A$ 的列索引与 $B$ 的行索引，即公共收缩维 $K$）；
- **沿 $K$ 维步进与边界填充**：每步以 `mask` 保护非整除边界并用 `other=0.0` 填充（乘以 0 不影响点积累加），通过 `tl.dot(a, b)` 执行片上分块矩阵乘（由 Triton 自动映射到共享内存与 Tensor Cores），再将 `a_ptrs` 与 `b_ptrs` 分别推进 `BLOCK_K * stride_ak` 与 `BLOCK_K * stride_bk`；
- **Epilogue 融合**：循环结束后，直接在片上累加器上执行 `acc = tl.maximum(acc, 0.0)` 完成 ReLU 激活，最后通过一次 `tl.store` 写回 $C$。

---

## 九、实验辅助函数与全讲总结

### 9.1 依赖导入、测试构造与 PTX 导出工具

以下为 `lecture_06.py` 顶部依赖与末尾全部辅助函数（原样保留）：

```python
import os
import time
from typing import Callable
import torch
from torch.profiler import ProfilerActivity
import triton
import triton.language as tl
from edtrace import text, link, image
from lecture_util import get_local_url
from gpu_util import cuda_if_available
```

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
    y1 = f1(x)  # @stepover
    y2 = f2(x)  # @stepover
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


if __name__ == "__main__":
    main()
```

### 9.2 核心要点总结

- **掌握编程模型保证正确性**：熟悉 PyTorch、Triton 与 PTX 的分层抽象；
- **理解底层硬件优化性能**：明确 SM、Warp、Occupancy、Bank Conflicts、Memory Coalescing 与 Wave Quantization 对执行效率的影响；
- **用 Benchmark 理解缩放规律**：测量不同输入规模下的端到端耗时曲线；
- **用 Profile 定位真实执行细节**：看清实际调用了哪些 CUDA 核函数以及各自耗时；
- **Triton 的核心编程范式**：以线程块为单位思考——将数据从 HBM 读入片上共享内存，在片上完成融合计算（Fusion），最后写回 HBM；
- **四类递进实战案例**：GeLU（逐元素融合）、Softmax（单块行内归约）、Row Sum（基础一维分块归约）与 MatMul + ReLU（二维分块 Tiling 与激活融合）。

下一讲（[Lecture 7](../lec07-parallelism-collectives/)）将从单卡核函数扩展到多 GPU 集合通信与分布式训练。
