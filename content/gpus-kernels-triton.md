---
title: L5–L6：GPU/TPU 硬件微架构、Profiling 与 Triton 核函数
---

大语言模型的训练与推理吞吐量高度受限于底层加速器的微架构特征与存储层级。本讲义完整涵盖 Stanford CS336 (Spring 2026) 的 **Lecture 5（Tatsunori Hashimoto：GPUs & TPUs）** 与 **Lecture 6（Percy Liang：Benchmarking, Profiling & Kernels in CUDA/Triton）**，并结合 **Assignment 2（Systems）** 中的 Nsight Systems 性能剖析、`weighted_sum` 块指针（Block Pointer）核函数与 FlashAttention-2 实现模式，系统阐述从硬件执行模型、Roofline 性能分析到自定义 GPU 核函数工程落地的全链路技术。

---

## 一、计算扩展、内存墙与 GPU/TPU 硬件微架构（Lecture 5）

### 1.1 从 Dennard 缩放到并行算力扩展

神经缩放定律（Neural Scaling Laws, Kaplan et al.）表明，在足够的数据与模型规模下，有效算力的增长可以带来高度可预测的语言模型损失下降。然而，20 世纪 80 年代至 2000 年代主导单核性能提升的 **Dennard Scaling（登纳德缩放定律，即晶体管尺寸缩小同时保持单位面积功耗恒定）** 已经触及物理瓶颈。过去十年间，大模型所需的算力扩展主要依靠 GPU 的大规模并行架构实现——正如 Bill Dally 在 HotChips 主题演讲中指出的，GPU 并行算力在十年内提升了超过 $1000\times$。

CPU 与 GPU 在晶体管面积分配上采取了截然不同的设计哲学：
- **CPU（面向延迟优化，Latency-Optimized）**：将大量片上面积用于大容量多级缓存（L1/L2/L3 Cache）、复杂的分支预测器（Branch Predictor）与乱序执行控制逻辑，目标是让**少量复杂线程**以最低延迟完成任务。
- **GPU（面向吞吐优化，Throughput-Optimized）**：大幅削减复杂控制流与单线程缓存面积，将晶体管密集排布为海量轻量级算术逻辑单元（ALU）与专用矩阵乘单元（Tensor Core），通过同时驻留并切换成千上万个线程来隐藏访存延迟，追求单位时间内的**总数据处理吞吐量**。

![CPU 与 GPU 微架构面积分配对比：CPU 侧重控制逻辑与大容量缓存以降低单线程延迟，GPU 将大量片上面积投入并行计算单元以最大化吞吐量](/assets/images/cpu-gpu.png)

### 1.2 GPU 硬件解剖与多级存储层级

现代 NVIDIA GPU 的计算主体由大量 **SM（Streaming Multiprocessor，流多处理器）** 构成；每个 SM 内部进一步包含多个 **SP（Streaming Processor / CUDA Core）**、**Tensor Core（张量核心）**、寄存器文件（Register File）以及片上共享内存与 L1 缓存。所有 SM 共享片上的 **L2 缓存**，并通过高带宽显存总线访问片外的 **HBM（High Bandwidth Memory / Global Memory，全局显存）**。

存储层级遵循严格的物理权衡：**距离计算单元越近，带宽越高、延迟越低，但容量越小、单位字节成本越高**。片上 **SRAM**（Register File、Shared Memory/L1、L2）的单位字节制造成本约为片外 **DRAM（HBM）** 的 $100\times$，但其访问带宽高出约 $8\times\sim 50\times$。

![现代 GPU 硬件执行单元与多级存储层级：每个 SM 独占寄存器文件与 L1/共享内存（SRAM），所有 SM 共享片上 L2 缓存，最外层连接大容量但低带宽的片外 HBM 全局显存](/assets/images/gpu-hardware.png)

下表汇总了课程 Lecture 6 给出的三代主力数据中心 GPU（A100、H100、B200）的核心微架构与存储带宽参数：

| 硬件指标 | NVIDIA A100 (SM80) | NVIDIA H100 (SM90) | NVIDIA B200 (SM100) |
| :--- | :---: | :---: | :---: |
| **SM 数量（# SMs）** | 108 | 132 | 148 |
| **寄存器容量（每 SM）** | 256 KB | 256 KB | 256 KB |
| **L1 缓存 + 共享内存（每 SM）** | 192 KB | 256 KB | 256 KB |
| **L2 缓存总容量** | 40 MB | 50 MB | 96–126 MB |
| **HBM 显存容量** | 80 GB | 80 GB | 192 GB |
| **寄存器总带宽（估算）** | ~116 TB/s | ~401 TB/s | ~447 TB/s |
| **L1 + 共享内存总带宽（估算）** | ~19 TB/s | ~33 TB/s | ~40 TB/s |
| **L2 缓存带宽（估算）** | ~5–8 TB/s | ~12 TB/s | ~17 TB/s |
| **HBM 显存带宽** | 2.0 TB/s | 3.35 TB/s | 8.0 TB/s |

> **架构演进补充**：
> 1. **H100 与 B200 引入线程块簇（Thread Block Clusters）**：允许跨 SM 的线程块直接访问彼此的共享内存（Distributed Shared Memory），并配合硬件 **TMA（Tensor Memory Accelerator）** 引擎异步搬运多维张量块。
> 2. **B200 新增 Tensor Memory（TMEM）**：在寄存器文件与共享内存之间为 Blackwell Tensor Core 增设专用片上存储（对普通 CUDA 程序员不可见，由底层编译与指令集调度），用于承载更高吞吐的矩阵累加器。

### 1.3 GPU 编程模型与执行模型

CUDA/Triton 将硬件抽象为三级执行层次，并精准映射到三级存储层次：

| 编程抽象层级 | 英文术语 | 物理映射与作用域 | 可直接访问的存储 |
| :--- | :--- | :--- | :--- |
| **网格（Grid）** | Grid | 一次内核启动的全部工作，分布于全部 SM | 全局显存（HBM） |
| **线程块（Thread Block）** | CTA（Concurrent Thread Array） | 一组协同工作的线程，被整体调度到**单个 SM** 上执行 | 块内共享内存（Shared Memory）+ HBM |
| **线程束（Warp）** | Warp | 块内连续编号的 **32 个线程**，硬件调度的最小单位 | 锁步执行（SIMT Lockstep） |
| **线程（Thread）** | Thread | 执行单个标量/向量化指令流的最小逻辑单元 | 私有寄存器（最多 255 个 32-bit 寄存器） |

```text
Grid (全局显存 HBM 作用域)
 ├── Thread Block / CTA (0,0)  ──▶ 调度至单个 SM，共享 L1/Shared Memory
 │    ├── Warp 0 : [ T0  T1  ... T31 ]  ──▶ 32 线程 SIMT 锁步执行
 │    ├── Warp 1 : [ T32 T33 ... T63 ]
 │    └── ...
 ├── Thread Block / CTA (0,1)  ──▶ 跨块通信必须经由 HBM（或 Hopper/Blackwell 簇内 DSMEM）
 └── ...
```

**为什么必须引入线程块（Thread Block）抽象？**
- 对于逐元素算子（如 ReLU、GeLU），每个线程处理独立元素 $f(i)$，线程间无需通信。
- 但对于归约算子（如 Softmax、LayerNorm）或矩阵乘法（GEMM），多个输出依赖相同的输入元素。若每次复用都读写 HBM 会极其缓慢；将协同线程组织为线程块，即可把输入数据一次性载入 SM 内的**共享内存（Shared Memory）**并高速复用。

### 1.4 硬件与编程模型的深度交互

理论上仅需理解 Grid/Block/Thread 编程模型即可写出**正确**的核函数；但在实践中，以下五项底层硬件机制直接决定实际运行性能。

#### （1）Warp 调度与控制分歧（Control Divergence）
每个 SM 同时驻留多个 Warp，且在 Warp 之间切换几乎是**零开销（zero-cost context switching）**的——当一个 Warp 因等待 HBM 访存而停顿时，SM 调度器立即在下一个时钟周期切换执行就绪的另一个 Warp，从而隐藏数百周期的 DRAM 延迟。

然而，在单个 Warp 内部，32 个线程以 **SIMT（Single Instruction, Multiple Threads）** 模式锁步执行同一条指令。若代码中存在分支条件 `if (cond) A else B`，且同一 Warp 内部分线程走分支 A、另一部分走分支 B，硬件必须**串行执行两个分支**，并在执行 A 时屏蔽 B 分支的线程（反之亦然）：

```text
分支执行阶段 1 (执行 A，屏蔽其余线程): | AAAAAAAAA....................... |
分支执行阶段 2 (执行 B，屏蔽其余线程): | .........BBBBBBBBBBBBBBBBBBBBBBB |
```

这会导致显著的算力浪费，称为**控制分歧（Control Divergence）**。在设计 GPU 核函数时，应尽量保证同一个 Warp 内的 32 个线程沿相同控制路径执行（例如将条件判断对齐到 Warp 边界或使用无分支掩码运算）。

#### （2）寄存器压力与 Warp 占用率（Warp Occupancy）
每个线程最多使用 255 个 32-bit 寄存器，而单个 SM 的寄存器总数有限（如 65,536 个 32-bit 寄存器，即 256 KB）。单个线程占用寄存器越多，单个 SM 上可并发驻留的线程块和 Warp 就越少，即**占用率（Occupancy）**越低。Lecture 6 给出了具体的占用率核算代码：

```python
# 核函数配置
num_threads_per_block = 128
num_registers_per_thread = 160

# 硬件限制（单 SM）
max_registers = 65536   # 每 SM 最多 65,536 个 32-bit 寄存器 (256 KB)
max_warps = 64          # 每 SM 最多并发 64 个 Warp

assert num_registers_per_thread <= 255
num_registers_per_block = num_threads_per_block * num_registers_per_thread  # 20,480
num_blocks = max_registers // num_registers_per_block                        # 3 个 Block/SM
num_warps = num_blocks * num_threads_per_block / 32                          # 12.0 个 Warp/SM
occupancy = num_warps / max_warps                                            # 0.1875 (18.75%)
```

> **工程权衡**：低占用率并不总是坏事。若通过**线程粗化（Thread Coarsening）**让每个线程处理多个元素（例如 Triton 编译 GeLU 时自动让单线程处理 8 个元素），虽然寄存器占用增加、占用率降低，但指令级并行度（ILP）和寄存器内数据复用提升，端到端性能反而可能更高。

#### （3）共享内存存储体冲突（Bank Conflicts）
GPU 的共享内存被划分为 **32 个存储体（Banks）**，每个存储体宽度为 **4 字节（32 bit）**，连续的 4 字节字按循环方式依次映射到 `Bank 0` 至 `Bank 31`：

```text
Bank: B00 B01 B02 B03 ... B31
Row0:  0   1   2   3  ...  31
Row1: 32  33  34  35  ...  63
```

每个时钟周期，每个 Bank 只能响应一个线程的访存请求（除非多个线程读取**完全相同的地址**，此时触发硬件广播）。若同一 Warp 内的多个线程访问同一 Bank 中的**不同地址**，这些访问将被硬件串行化，称为 **Bank Conflict**。
- **最坏情况**：在行主序存储且列宽为 32 的矩阵中，若 32 个线程同时按列读取第 0 列元素（地址偏移 `0, 32, 64, ...`），全部 32 个地址均落在 `B00`，产生 **32-way Bank Conflict**，吞吐骤降至 $1/32$。
- **解决方案**：矩阵乘法 $A \times B$ 天然需要按行读 $A$、按列读 $B$。实践中通常采用 **Swizzling（地址混淆/重排，例如列索引与行索引异或 `col ^ row`）** 或在共享内存每行末尾追加 1 个元素的 Padding，将列访问均匀分散到 32 个 Bank 中。

#### （4）DRAM 突发传输与显存合并访问（Memory Coalescing）
HBM/DRAM 物理上按行存储，每次访问需要将一整行电荷复制到感测放大器（Sense Amplifier），因此采用 **Burst Mode（突发模式）**，一次读取即返回连续的多个字节。当一个 Warp 的 32 个线程同时访问 HBM 时，硬件内存控制器会将它们合并为以 **128 字节（缓存行，Cache Line）** 为单位的访存事务。
- **理想合并（Full Coalescing）**：32 个线程访问连续的 32 个 FP32 元素（$32 \times 4\text{ B} = 128\text{ B}$），恰好落在同一个 128 字节缓存行内，仅需 **1 次**显存事务。
- **非合并访问（Uncoalesced）**：在行主序矩阵中，若同一个 Warp 内的相邻线程沿列方向跨步访问，每个线程落入不同的 128 B 缓存行，导致最多 32 倍的冗余带宽浪费。

#### （5）波次量化与块占用率（Wave Quantization & Block Occupancy）
SM 以**波次（Waves）**调度线程块。例如 B200 有 148 个 SM，若某个核函数启动 160 个线程块（假设每 SM 并发 1 块）：
- 第 1 波次运行 148 个块（SM 利用率 100%）；
- 第 2 波次仅剩 12 个块运行，其余 136 个 SM 全部空转（SM 利用率仅 $8.1\%$）。

这种由于网格块数未能整除 SM 数目（或并发槽位总数）引发的尾部空转现象称为 **Wave Quantization（波次量化）**。Lecture 5 引用了 Horace He 的著名现象——“矩阵尺寸之谜（Matrix Mystery）”：在 A100（108 SMs）上使用 $256 \times 128$ 的分块尺寸做方阵乘法时：
- 当矩阵维度为 $1792 \times 1792$ 时，总块数为 $\frac{1792}{256} \times \frac{1792}{128} = 7 \times 14 = 98 \le 108$，**1 个波次**即可全部算完；
- 当维度仅增加 1 变为 $1793 \times 1793$ 时，总块数跳增为 $\lceil\frac{1793}{256}\rceil \times \lceil\frac{1793}{128}\rceil = 8 \times 15 = 120 > 108$，被迫拆分为 **2 个波次**（第二波仅 12 块），导致运行时间出现断崖式翻倍！因此工程上应使张量维度尽量对齐到 8/16/64/128 的倍数（兼顾内存突发对齐与波次整除）。

### 1.5 TPU 架构及与 GPU 的核心权衡

除了 GPU，Google 的 **TPU（Tensor Processing Unit）** 同样是大语言模型预训练的核心加速器（参见 JAX Scaling Book）。两者在顶层目标上高度一致——轻量级控制流 + 超大规模矩阵乘单元 + 高速片上 SRAM——但在微架构与互联拓扑上存在本质差异：

- **TPU TensorCore（TC）微架构**：核心是一个超大规模的二维**脉动阵列矩阵乘单元（Systolic Array MXU，如 $128 \times 128$ 或 $256 \times 256$）**、用于逐元素与归约运算的**向量处理单元（VPU）**、大容量片上向量内存（**VMEM**，类似于可显式软件管理的 SRAM）以及标量单元（SMEM）。
- **互联网络（ICI Torus）**：TPU 芯片之间原生通过高速 **ICI（Inter-Chip Interconnect）** 构成 2D/3D 环面（Torus）网络，无需昂贵的外部光交换机即可扩展至数千芯片的 Pod 集群。

| 对比维度 | NVIDIA GPU（如 H100/B200） | Google TPU（如 v5p / v6e） |
| :--- | :--- | :--- |
| **核心计算组织** | 大量独立 SM（108–148 个），内置小型 Tensor Core 与大量 CUDA Core | 少量超大型 TensorCore（每芯片 1–2 个），内置巨型脉动阵列 MXU |
| **执行粒度** | SIMT Warp（32 线程锁步），支持细粒度线程级动态调度 | 无 Warp 概念，完全以大块张量（Block/Vector）为单位静态流水执行 |
| **非 Matmul 算子灵活性** | 极高，对稀疏、分支、不规则计算和自定义 CUDA 核函数友好 | 相对受限，高度依赖 XLA 编译器将计算静态融合并映射到 VPU/MXU |
| **矩阵乘能效与面积比** | 极高（Tensor Core 占比持续上升） | 脉动阵列省去大量指令发射与寄存器读写，面积与能效比极具优势 |
| **集群互联拓扑** | 节点内 NVLink/NVSwitch + 节点间 InfiniBand/RoCE Fat-Tree | 芯片间原生 ICI 2D/3D Torus 互联，集合通信延迟与成本极低 |

---

## 二、内存墙、Roofline 模型与 GPU 性能优化六大法则

### 2.1 内存墙与 Roofline 模型

近二十年来，AI 硬件的峰值计算能力（FLOP/s）增长速度远超显存带宽（Memory Bandwidth）的增长速度——这一剪刀差被称为 **Memory Wall（内存墙）**。硬件升级使得 Tensor Core 的矩阵乘算力比普通浮点指令快出 $>10\times$，导致绝大多数非矩阵乘算子严重处于“算力饥饿”状态。

![算力与显存带宽的剪刀差（Memory Wall）：硬件峰值 FLOP/s 的年化增速远高于 HBM 内存带宽增速，数据搬运而非计算本身成为现代大模型系统的核心瓶颈](/assets/images/compute-memory.png)

评估算子是否吃满硬件算力的标准工具是 **Roofline 模型**。定义算子的**算术强度（Arithmetic Intensity, $I$）**为总浮点运算量与 HBM 访存字节数之比：

$$I = \frac{\text{FLOPs}}{\text{Bytes transferred from/to HBM}} \quad (\text{FLOP/Byte})$$

设硬件峰值算力为 $P_{\text{peak}}$（FLOP/s），HBM 峰值带宽为 $B_{\text{HBM}}$（Byte/s），则该硬件的**拐点 / 脊点（Ridge Point）**为：

$$I^* = \frac{P_{\text{peak}}}{B_{\text{HBM}}}$$

算子的理论可达性能 $P_{\text{att}}$ 受限于屋顶线的最小值：

$$P_{\text{att}}(I) = \min\left(P_{\text{peak}},\; I \cdot B_{\text{HBM}}\right)$$

- 当 $I < I^*$ 时，算子处于**内存受限区（Memory-Bound）**：运行时间完全由 HBM 搬运时间决定，提升算力无济于事，唯一出路是**减少 HBM 读写或提高算术强度**。
- 当 $I \ge I^*$ 时，算子处于**计算受限区（Compute-Bound）**：计算单元被充分喂饱，性能逼近硬件峰值算力。

### 2.2 提升 GPU 性能的六大核心技术

Lecture 5 系统总结了让机器学习负载在 GPU 上高速运行的六大手段（其中除控制分歧外，其余五项全部围绕突破内存墙展开）：

1. **避免控制分歧（Control Divergence）**：消除同一 Warp 内的条件分支串行化，保持 SIMT 满载执行。
2. **低精度计算与 Tensor Core（Low Precision Computation）**：
   - **减少搬运字节数，直接翻倍算术强度**：以向量逐元素 ReLU $x \leftarrow \max(0, x)$ 为例，FP32 下需 1 次读（4 B）+ 1 次写（4 B）对应 1 次比较操作，访存强度为 **8 Bytes/FLOP**（即 $I=0.125\text{ FLOP/B}$）；改用 FP16 后每次读写各 2 B，降至 **4 Bytes/FLOP**（$I=0.25\text{ FLOP/B}$），直接提速 $2\times$。
   - **激活专用 Tensor Core**：FP16/BF16 与 FP8 混合精度训练不仅减半显存占用与流量，还解锁比标量 FP32 快 $>10\times$ 的矩阵乘电路。
   - **2026 前沿超低精度格式（Blackwell MXFP8 与 MXFP4）**：
     - **MXFP8（Microscaling FP8）**：采用 **E4M3**（4 位指数、3 位尾数）保留更高精度，每 32 个连续元素共享一个 **FP8（E8M0，纯指数）缩放因子**。由于缩放因子沿特定维度分组，反向传播中对权重/激活矩阵做**转置（Transpose）时需要沿新维度重新量化**，不再是零成本操作。
     - **MXFP4**：每 16 个元素共享一个 E4M3 缩放因子，进一步将每个权重压缩至 4 bit，逼近信息表示极限。
3. **算子融合（Operator Fusion）**：
   - 将多个连续的逐元素/归约操作合并到**单个 CUDA/Triton 核函数**中：数据只需从 HBM 读入片上寄存器/共享内存一次，完成全部中间计算后再写回 HBM 一次，彻底消除中间张量的反复落盘。
   - 典型案例：计算 $\sin^2 x + \cos^2 x$ 若采用朴素逐算子执行，需要启动 5 个独立 CUDA 核函数（`sin`, `pow`, `cos`, `pow`, `add`），发生多轮 HBM 往返；融合后合并为 1 个核函数，这类逐点融合目前已可由 `torch.compile` 自动完成。
4. **重计算 / 激活检查点（Recomputation / Activation Checkpointing）**：
   - 反向传播通常需要保存前向激活值以计算 Jacobian。但对于算术强度极低的非线性层（例如堆叠 3 层 `sigmoid`），朴素实现需在前向写出中间激活、在反向再读回，累计产生 **8 次 HBM 读写**。
   - 主动丢弃中间激活、在反向传播时从输入重新前向计算，虽然增加了廉价的片上算术指令，但将 HBM 访存从 8 次降至 **5 次（减少 $3/8$ 带宽消耗）**，在内存受限场景下反而实现**同时省显存且提速**！PyTorch `AOTAutograd` 通过最小割算法（Min-Cut Optimal Recomputation）自动寻找最优重计算边界。
5. **内存合并访问（Memory Coalescing）**：组织线程索引使同一 Warp 的 32 个线程连续读取 128 B 缓存行，吃满 DRAM 突发带宽。
6. **分块计算（Tiling）**：
   - 朴素矩阵乘法 $C = A B$（$N \times N$）为每个输出元素单独从 HBM 读取 $A$ 的一行与 $B$ 的一列，每个输入元素被重复从 HBM 读取 $N$ 次，总读量 $2N^3$，算术强度仅 $O(1)$。
   - **分块（Tiling）**将输出矩阵 $C$ 划分为 $T \times T$ 的小块，每个线程块分阶段将 $A$ 的行块与 $B$ 的列块（大小为 $T \times T$）加载进 SM 的共享内存，在片上完成子矩阵乘累加后再加载下一阶段。此时每个输入元素仅从 HBM 读取 $N/T$ 次，HBM 访存量降低为原来的 **$1/T$**，算术强度提升至 $O(T)$，成功跨过 Roofline 拐点进入计算受限区。

![分块矩阵乘法（Tiled GEMM）数据流：每个线程块负责计算输出矩阵 C 的一个子块，沿 K 维度循环将 A 和 B 的子块载入片上共享内存复用，将 HBM 全局访存量缩减为原来的 1/T](/assets/images/gemm_tiled.png)

---

## 三、综合实战：解构 FlashAttention 的 IO 感知算法（Lecture 5 Part 3）

标准缩放点积注意力（Scaled Dot-Product Attention）包含两次矩阵乘法及夹在中间的行级 Softmax：

$$S = \frac{QK^\top}{\sqrt{d}} \in \mathbb{R}^{N \times N}, \qquad P = \text{softmax}(S) \in \mathbb{R}^{N \times N}, \qquad O = PV \in \mathbb{R}^{N \times d}$$

在长序列场景下（$N \gg d$），标准实现的致命瓶颈在于**必须将 $N \times N$ 的中间矩阵 $S$ 与 $P$ 显式物化（Materialize）并反复读写 HBM**：
1. 读取 $Q, K$，写出 $S$（$O(N^2)$ HBM 写）；
2. 读取 $S$ 做 Softmax（甚至多趟读写），写出 $P$（$O(N^2)$ HBM 读+写）；
3. 读取 $P, V$，写出 $O$（$O(N^2)$ HBM 读）。

**FlashAttention（Dao et al.）** 本质上是将前述的**分块（Tiling）+ 算子融合（Fusion）+ 重计算（Recomputation）**三项技术推向极致的典范：

1. **QKV 矩阵乘分块与算子融合**：将 $Q$ 按行切分为块 $Q_i$（大小 $B_r \times d$），将 $K, V$ 按行切分为块 $K_j, V_j$（大小 $B_c \times d$）。外层/内层循环将块载入片上 SRAM，在片上直接计算局部得分块 $S_{ij} = Q_i K_j^\top / \sqrt{d}$、即时融合指数运算并直接与 $V_j$ 相乘累加，**全程从不将 $N \times N$ 的 $S$ 或 $P$ 写入 HBM**。
2. **Online Softmax（在线增量 Softmax）**：传统 Softmax 需要先遍历整行求出全局最大值 $m$ 和分母 $l = \sum_k e^{x_k - m}$，似乎阻断了按块流式计算。借助 Milakov & Gimelshein (2018) 提出的 **Online Softmax 伸缩重缩放（Telescoping Rescaling）**技巧，只需为每行维护两个动态统计量——当前块为止的局部最大值 $m^{(j)}$ 与归一化分母 $l^{(j)}$：

$$m^{(j)} = \max\left(m^{(j-1)},\; \text{rowmax}(S_{ij})\right)$$

$$l^{(j)} = e^{m^{(j-1)} - m^{(j)}} l^{(j-1)} + \text{rowsum}\left(\exp(S_{ij} - m^{(j)})\right)$$

$$O_i^{(j)} = \operatorname{diag}\!\left(e^{m^{(j-1)} - m^{(j)}}\right) O_i^{(j-1)} + \exp(S_{ij} - m^{(j)}) V_j$$

遍历完所有 $K_j, V_j$ 块后，最后一步只需除以最终分母 $O_i \leftarrow \operatorname{diag}(l^{(T_c)})^{-1} O_i^{(T_c)}$，其结果与标准全局 Softmax **数学上完全等价**（仅存在浮点舍入误差）。

3. **反向传播分块重计算**：前向传播仅额外向 HBM 保存每行的 log-sum-exp 统计量 $L_i = m_i + \log l_i \in \mathbb{R}^N$（仅占 $O(N)$ 空间而非 $O(N^2)$）。反向传播时重新在 SRAM 内分块重算 $S_{ij}$ 与 $P_{ij}$，尽管总 FLOPs 略微增加，但由于消除了 $O(N^2)$ 的 HBM 访存，端到端训练速度反而提升 $2\times\sim 4\times$，且显存占用从 $O(N^2)$ 降至 $O(N)$。

---

## 四、GPU 基准测试（Benchmarking）与性能剖析（Profiling）（Lecture 6）

Lecture 6 开篇确立了系统优化的黄金迭代闭环：
1. **基准测试与性能剖析**（建立基线，定位真正瓶颈）；
2. **实施针对性改动**（算子融合、分块、改写核函数等）；
3. **重新基准测试与性能剖析**（量化收益，防止负优化）。

### 4.1 严谨的 GPU 基准测试方法

在 PyTorch 中直接使用 Python `time.time()` 测量 GPU 代码极易得出完全错误的数字，原因在于 **CUDA 核函数启动是异步的（Asynchronous Execution）**：CPU 将核函数推入 CUDA Stream 后立即返回，此时 GPU 可能尚未开始执行。正确的 GPU 基准测试必须满足三大要素：
1. **预热（Warmup）**：首次运行会包含 JIT 编译、CUDA 上下文初始化、内存池分配等一次性开销，必须先运行若干次预热以测量稳态性能；
2. **显式同步（`torch.cuda.synchronize()`）**：确保所有已提交的 CUDA 核函数真正执行完毕；
3. **使用 CUDA Event 精确计时**：使用 `torch.cuda.Event(enable_timing=True)` 在 GPU 硬件流上打点，剔除 Python/CPU 调度噪声，并多次采样取均值与方差。

```python
import torch
from typing import Callable

def benchmark(run: Callable, num_warmups: int = 1, num_trials: int = 3) -> float:
    """使用 CUDA Event 对 GPU 操作进行稳态基准测试，返回平均耗时（毫秒）"""
    # 1. 预热阶段
    for _ in range(num_warmups):
        run()
    torch.cuda.synchronize()  # 必须等待 GPU 完成全部预热工作

    # 2. 正式多次计时
    times: list[float] = []
    for _ in range(num_trials):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        run()
        end_event.record()

        torch.cuda.synchronize()  # 等待 GPU 完成后再读取 elapsed_time
        times.append(start_event.elapsed_time(end_event))  # 单位：ms

    return sum(times) / len(times)
```

在课程 Spring 2026 的 **NVIDIA B200** 实测环境中，对两个 `dim × dim` FP32 方阵执行 `a @ b` 的缩放基准测试结果（来自 `lecture_06.json` 真实运行记录）如下：

| 矩阵维度 `dim` | 计算量 $2 \cdot \text{dim}^3$ | B200 实测平均耗时 (ms) | 瓶颈特征分析 |
| :---: | :---: | :---: | :--- |
| `256` | $3.36 \times 10^7$ | **0.744 ms** | 启动开销与小矩阵固定开销主导（耗时几乎恒定） |
| `512` | $2.68 \times 10^8$ | **0.699 ms** | 仍受限于框架/内核发射开销 |
| `1024` | $2.15 \times 10^9$ | **0.708 ms** | SM 尚未完全饱和 |
| `2048` | $1.72 \times 10^{10}$ | **0.756 ms** | 临近饱和拐点 |
| `4096` | $1.37 \times 10^{11}$ | **2.629 ms** | 进入计算受限区，耗时显著爬升 |
| `8192` | $1.10 \times 10^{12}$ | **17.651 ms** | 维度翻倍耗时约增 $6.7\times \to 8\times$，呈现典型 $O(N^3)$ 立方扩展 |

### 4.2 使用 `torch.profiler` 与 Nsight Systems 透视底层核函数

基准测试只给出端到端总时间，**性能剖析（Profiling）**则揭示时间究竟花在哪些具体 CUDA 核函数上。PyTorch 内置的 `torch.profiler` 用法如下：

```python
from torch.profiler import ProfilerActivity

def profile(run: Callable, num_warmups: int = 1) -> str:
    for _ in range(num_warmups):
        run()
    torch.cuda.synchronize()

    with torch.profiler.profile(
        activities=[ProfilerActivity.CUDA],
        experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True),
    ) as prof:
        run()
        torch.cuda.synchronize()

    return prof.key_averages().table(
        sort_by="cuda_time_total",
        max_name_column_width=100,
        row_limit=10,
    )
```

课程在 NVIDIA B200 上对不同算子执行上述 Profiler，暴露出 PyTorch 在底层动态调度的真实 CUDA 内核名称：

1. **`add(dim=2048)`**：调用 `vectorized_elementwise_kernel<4, CUDAFunctor_add<float>>`（单次调用向量化处理 4 个 float，Self CUDA 耗时仅 **4.833 μs**）。
2. **`matmul(dim=2048)`**：调用 `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x64x16_1x1x1_3_nnn_align1_bias_f32_relu`（Self CUDA 耗时 **330.366 μs**）。核函数名本身就包含了完整实现信息：
   - `cutlass3x`：NVIDIA CUTLASS 3.x 线性代数模板库；
   - `sm100`：针对 NVIDIA Blackwell 架构（B200）编译；
   - `f32`：FP32 精度（`sgemm`）；
   - `64x64x16`：分块尺寸 $(B_M, B_N, B_K) = (64, 64, 16)$。
3. **`matmul(dim=128)`**：当矩阵尺寸缩小时，底层库自动切换至小分块核函数 `cutlass3x_sm100_simt_sgemm_..._32x32x16_...`（Self CUDA 耗时 **4.544 μs**），以防过大 Tile 导致 SM 严重闲置。

在更复杂的完整 Transformer 训练剖析（如 Assignment 2）中，需要使用 **NVIDIA Nsight Systems (`nsys`)** 联合观测 CPU 端 CUDA API 调用、GPU 硬件时间线、NVTX 自定义区间标签与显存生命周期：

```bash
# 基础剖析命令
uv run nsys profile -- python benchmark.py

# 完整剖析命令（采集 CUDA/cuBLAS/cuDNN/NVTX 及 PyTorch 模块与 Autograd 标签）
uv run nsys profile \
  --trace=cuda,cudnn,cublas,osrt,nvtx \
  --pytorch=functions-trace,autograd-shapes-nvtx \
  --gpu-metrics-devices=0 \
  -- python benchmark.py
```

在代码中使用 `torch.cuda.nvtx.range("forward")` 标注前向、反向与优化器步，即可在 Nsight Systems GUI 中精确对齐每个 Python 模块与其在 GPU 上触发的全部核函数队列，识别 CPU 发射瓶颈（Kernel Launch Overhead）或通信/计算未重叠空隙。

### 4.3 算子融合实证：`naive_gelu` vs `builtin_gelu` vs `torch.compile`

考虑 tanh 近似版的 GeLU 激活函数：

$$\operatorname{GeLU}(x) \approx 0.5 x \left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right)$$

比较三种 PyTorch 实现对 `16384 × 16384` FP32 矩阵（共 $2.68 \times 10^8$ 个元素，约 1.07 GB）的执行性能：

```python
def naive_gelu(x: torch.Tensor):
    return 0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))

def builtin_gelu(x: torch.Tensor):
    return torch.nn.functional.gelu(x, approximate="tanh")

compiled_gelu = torch.compile(naive_gelu)
```

在 B200 上的实测基准与 Profiler 剖析结果（来自 `lecture_06.json`）对比如下：

| 实现方式 | 端到端 Benchmark (ms) | Profiler Self CUDA 总耗时 | 启动的 CUDA 核函数数量与名称 | 内存访存分析 |
| :--- | :---: | :---: | :--- | :--- |
| **`naive_gelu`** | **3.833 ms** | **3.384 ms** | **9 次启动**（3 次二元算子 + 3 次一元算子 + 2 次加法 + 1 次 `tanh`） | 无融合：每个中间张量都反复写入再读出 HBM，严重受限于带宽 |
| **`builtin_gelu`** | **0.731 ms** (5.2×) | **304.64 μs** (11.1×) | **1 次启动**：手写融合 CUDA 核 `GeluCUDAKernelImpl` | 仅 1 次 HBM 读 + 1 次 HBM 写，全部计算在寄存器内完成 |
| **`torch.compile(naive_gelu)`** | **1.083 ms** (3.5×) | **342.18 μs** (9.9×) | **1 次启动**：自动生成 Triton 核 `triton_poi_fused_add_mul_tanh_0` | 仅 1 次 HBM 读 + 1 次 HBM 写，无需手写底层代码即可逼近原生融合速度 |

**`torch.compile` 内部编译栈工作原理**：
1. **TorchDynamo（图捕获）**：在 Python 字节码层面拦截执行，将张量操作安全地捕获为静态 FX 计算图，遇到动态控制流时自动插入 Graph Break。
2. **AOTAutograd（联合前反向图与重计算）**：提前追踪生成前向与反向计算图，并自动应用最小割算法决策最优激活重计算策略。
3. **TorchInductor（代码生成后端）**：自动识别连续的逐元素与归约子图，将其编译为高度优化的融合 **Triton GPU 核函数**（正如上方 Profiler 中出现的 `triton_poi_fused_add_mul_tanh_0`）。

---

## 五、编写自定义 GPU 核函数：CUDA C++ 扩展与 Triton 实战（Lecture 6）

当内置算子与 `torch.compile` 仍无法表达复杂的内存访问模式（如 FlashAttention-2 的片上 Online Softmax 分块）时，工程师需要直接编写自定义 GPU 核函数。目前主要有两条技术路线：
- **CUDA C++**：以**单个线程（Thread）**为编程视角，赋予最细粒度的硬件控制力（手控共享内存、Warp Shuffle、Tensor Core MMA 指令与异步流水线），但代码冗长且极易引入同步与 Bank Conflict 错误。
- **OpenAI Triton**：以**线程块（Thread Block）**为编程视角，开发者只需编写“从 HBM 载入一个块 $\to$ 对块张量做向量化融合运算 $\to$ 写回 HBM”的 Python 代码，编译器自动接管共享内存布局、内存合并、线程粗化与 Bank Conflict 优化，极大降低开发门槛。

### 5.1 PyTorch 内联 CUDA C++ 扩展（`load_inline`）

在 PyTorch 中可以通过 `torch.utils.cpp_extension.load_inline` 在 Python 脚本内即时编译并绑定原生 CUDA C++ 核函数，无需手动配置 `setup.py`：

```python
import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void gelu_cuda_kernel(const float* __restrict__ x,
                                 float* __restrict__ y,
                                 int num_elements) {
    // 1. 计算当前线程对应的全局一维索引
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // 2. 边界检查：防止最后一个 Block 越界访问
    if (i < num_elements) {
        float v = x[i];
        float inner = 0.79788456f * (v + 0.044715f * v * v * v);
        y[i] = 0.5f * v * (1.0f + tanhf(inner));
    }
}

torch::Tensor cuda_gelu(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "x must be contiguous CUDA tensor");
    auto y = torch::empty_like(x);
    int n = x.numel();
    const int threads = 1024;
    const int blocks = (n + threads - 1) / threads;
    gelu_cuda_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), n
    );
    return y;
}
"""

cpp_header = "torch::Tensor cuda_gelu(torch::Tensor x);"

gelu_ext = load_inline(
    name="cuda_gelu_ext",
    cpp_sources=cpp_header,
    cuda_sources=cuda_src,
    functions=["cuda_gelu"],
    with_cuda=True,
)
```

可以看到，CUDA 要求开发者显式按线程索引 `blockIdx.x * blockDim.x + threadIdx.x` 拆解任务；当扩展到带共享内存分块的 Softmax 或 Matmul 时，还需要手写 `__shared__` 声明、`__syncthreads()` 栅栏同步与手调向量化 `float4` 访存。下面我们转向 Triton，用五个由浅入深的实战案例掌握现代 GPU 核函数编程。

---

### 5.2 Triton 实战 1：逐元素算子 `triton_gelu` 与 PTX 汇编透视

在 Triton 中，一个程序实例（Program Instance）对应一个线程块，通过 `tl.program_id(axis)` 获取当前块编号，通过 `tl.arange(0, BLOCK_SIZE)` 构造块内偏移向量，并使用布尔掩码 `mask` 防止越界访存：

```python
import torch
import triton
import triton.language as tl

@triton.jit
def triton_gelu_kernel(x_ptr, y_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)                  # 当前线程块 ID
    start = pid * BLOCK_SIZE                     # 当前块起始元素下标
    offsets = start + tl.arange(0, BLOCK_SIZE)   # 块内全部元素下标向量 [BLOCK_SIZE]
    mask = offsets < num_elements                # 越界保护掩码

    # 从 HBM 载入一个块
    x = tl.load(x_ptr + offsets, mask=mask)

    # 在片上寄存器融合计算 tanh 近似 GeLU（使用 (exp(2a)-1)/(exp(2a)+1) 构造 tanh）
    a = 0.79788456 * (x + 0.044715 * x * x * x)
    exp_val = tl.exp(2 * a)
    tanh_val = (exp_val - 1) / (exp_val + 1)
    y = 0.5 * x * (1 + tanh_val)

    # 一次性写回 HBM
    tl.store(y_ptr + offsets, y, mask=mask)

def triton_gelu(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and x.is_contiguous()
    y = torch.empty_like(x)
    num_elements = x.numel()
    BLOCK_SIZE = 1024
    num_blocks = triton.cdiv(num_elements, BLOCK_SIZE)
    kernel = triton_gelu_kernel[(num_blocks,)](x, y, num_elements, BLOCK_SIZE=BLOCK_SIZE)
    return y
```

**透视 Triton 生成的底层 PTX 汇编代码**：
通过访问 `kernel.asm["ptx"]`，可以查看 Triton 经由 LLVM NVPTX 后端生成的真实 GPU 虚拟汇编（以下是课程 `var/triton_gelu-ptx.txt` 在 B200 `sm_100a` 上的真实编译输出片段）：

```ptx
.version 8.8
.target sm_100a
.visible .entry triton_gelu_kernel(...)
.reqntid 128                                    // 仅启动 128 个线程处理 BLOCK_SIZE=1024！
{
    mov.u32     %r17, %ctaid.x;                 // 块索引 pid = tl.program_id(0)
    shl.b32     %r18, %r17, 10;                 // start = pid * 1024
    mov.u32     %r20, %tid.x;                   // 线程索引 tid (0..127)
    ...
    setp.lt.s32 %p1, %r23, %r19;                // mask 谓词寄存器 %p1
    setp.lt.s32 %p2, %r24, %r19;                // mask 谓词寄存器 %p2
    // 向量化全局显存加载：单条指令一次载入 4 个 32-bit float（128 bit）
    @%p1 ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];
    @%p2 ld.global.v4.b32 { %r5, %r6, %r7, %r8 }, [ %rd2 + 0 ];
    // 融合乘加 (FMA) 与硬件快速以 2 为底指数指令 ex2.approx.f32（8路展开）
    fma.rn.f32  %r41, %r33, %r1, %r1;
    ...
    ex2.approx.f32 %r66, %r65;
    ...
    // 向量化写回全局显存
    @%p1 st.global.v4.b32 [ %rd3 + 0 ], { %r9, %r10, %r11, %r12 };
    @%p2 st.global.v4.b32 [ %rd4 + 0 ], { %r13, %r14, %r15, %r16 };
    ret;
}
```

这段 PTX 揭示了 Triton 编译器在幕后自动完成的四项高级优化：
1. **自动线程粗化（Thread Coarsening）**：虽然设置了 `BLOCK_SIZE=1024`，但编译器通过 `.reqntid 128` 仅分配 128 个物理线程，让**每个线程同时处理 8 个元素**（2 组 `v4` 向量），大幅提高指令级并行度；
2. **128-bit 向量化访存**：自动生成 `ld.global.v4.b32` / `st.global.v4.b32` 合并指令，单条指令吞吐 16 字节；
3. **无分支谓词执行（Predication）**：用 `@%p1` 谓词掩码替代 `if` 跳转，零控制分歧；
4. **融合指令选择**：将 `x + 0.044715 * x^3` 编译为单周期 `fma.rn.f32`，并将 $e^{2a}$ 转换为硬件加速的 $2^{2a \cdot \log_2 e}$（`ex2.approx.f32`）。

---

### 5.3 Triton 实战 2：整行可容纳的归约算子 `triton_softmax`

对于 $M \times N$ 的矩阵按行求 Softmax，先看朴素 PyTorch 实现的 HBM 访存账本：

```python
def naive_softmax(x: torch.Tensor):
    # M 行, N 列
    x_max = x.max(dim=1)[0]           # 读 MN, 写 M
    x = x - x_max[:, None]            # 读 MN + M, 写 MN
    numerator = torch.exp(x)          # 读 MN, 写 MN
    denominator = numerator.sum(dim=1)# 读 MN, 写 M
    y = numerator / denominator[:, None]  # 读 MN + M, 写 MN
    return y
    # 总计约 5MN + 2M 次读 + 3MN + 2M 次写 ≈ 8MN 次 HBM 元素读写！
```

当整行长度 $N$ 能够放入单个线程块的片上存储时，我们为**每一行分配一个线程块（Grid 大小为 `M`）**，一次性将整行读入片上 SRAM/寄存器，在片上完成最大值、指数、求和与归一化，最后写回 HBM——总 HBM 流量仅为 $MN$ 读 + $MN$ 写 $= 2MN$，带来**理论 $4\times$ 的内存带宽加速**！

![Triton 融合行级 Softmax 调度示意：每一行由一个独立线程块（Program）负责，通过步长 row_stride 定位行首地址，在片上完成 max/exp/sum 归约后一次性写回](/assets/images/triton-softmax.png)

```python
@triton.jit
def triton_softmax_kernel(
    x_ptr, y_ptr, x_row_stride, y_row_stride, num_cols, BLOCK_SIZE: tl.constexpr
):
    assert num_cols <= BLOCK_SIZE
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)

    # 越界位置必须填充 -inf，确保不影响 tl.max 且 exp(-inf) = 0 不影响 tl.sum！
    x_ptrs = x_ptr + row_idx * x_row_stride + col_offsets
    x_row = tl.load(x_ptrs, mask=col_offsets < num_cols, other=float("-inf"))

    # 全部归约在片上完成
    x_row = x_row - tl.max(x_row, axis=0)
    numerator = tl.exp(x_row)
    denominator = tl.sum(numerator, axis=0)
    y_row = numerator / denominator

    y_ptrs = y_ptr + row_idx * y_row_stride + col_offsets
    tl.store(y_ptrs, y_row, mask=col_offsets < num_cols)

def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    M, N = x.shape
    block_size = triton.next_power_of_2(N)  # Triton 要求块大小为 2 的幂次
    triton_softmax_kernel[(M,)](
        x_ptr=x, y_ptr=y,
        x_row_stride=x.stride(0), y_row_stride=y.stride(0),
        num_cols=N, BLOCK_SIZE=block_size,
    )
    return y
```

> **关键细节**：
> 1. Triton 要求 `tl.arange(0, BLOCK_SIZE)` 中的 `BLOCK_SIZE` 必须是 **2 的幂次**，因此需使用 `triton.next_power_of_2(N)` 向上取整。
> 2. 越界填充值 `other=float("-inf")` 至关重要：若误填 `0.0`，当整行元素全为负数时 `tl.max` 会错取 `0.0`，且 `exp(0.0) = 1.0` 会污染归一化分母！

---

### 5.4 Triton 实战 3：超长行分块归约 `triton_row_sum`

如果列数 $N$ 极大（例如 $N=4096$ 或长上下文序列），单行无法塞入单个 `BLOCK_SIZE=1024` 时，需要采用**分块循环归约（Baby Tiling）**：每个线程块仍负责一行，在寄存器中维护大小为 `BLOCK_SIZE` 的部分累加器 `acc`，循环遍历整行的各个分段并累加，循环结束后再对 `acc` 执行一次块内归约 `tl.sum(acc, axis=0)`。

![Triton 分块行求和（Row Sum）归约示意：当单行长度超过 BLOCK_SIZE 时，线程块沿列方向循环步进加载每个 Tile 并累加至局部向量 acc，最终做一次块内归约](/assets/images/triton-row-sum.png)

```python
@triton.jit
def row_sum_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # 块内局部累加器，用 FP32 保障累加数值精度
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for start in range(0, N, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        # 求和归约的越界填充值必须是加法单位元 0.0
        x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
        acc += x

    # 将 [BLOCK_SIZE] 向量归约至单个标量并写回
    result = tl.sum(acc, axis=0)
    tl.store(out_ptr + row, result)

def triton_row_sum(x: torch.Tensor, BLOCK_SIZE: int = 1024) -> torch.Tensor:
    M, N = x.shape
    y = torch.empty(M, device=x.device, dtype=x.dtype)
    row_sum_kernel[(M,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
    return y
```

---

### 5.5 Triton 实战 4：2D 块指针（Block Pointer）与前反向 Autograd 集成（`weighted_sum`）

在 Assignment 2 的 `weighted_sum` 示例中（计算 $y_i = \sum_{j=0}^{D-1} x_{ij} w_j$），CS336 进一步引入了现代 Triton 推荐的 **Block Pointer（`tl.make_block_ptr`）** 抽象以及 `torch.autograd.Function` 前反向完整封装。使用 `tl.make_block_ptr` 有两大优势：
1. 免去手动构造 2D 偏移矩阵与复杂边界掩码的繁琐易错代码，只需调用 `.advance((delta_r, delta_d))` 推进窗口；
2. 显式提供张量主次维度内存顺序 `order=(1, 0)`，允许编译器在 Hopper（H100）和 Blackwell（B200）架构上自动下发硬件 **TMA（Tensor Memory Accelerator）** 异步块搬运指令。

```python
import torch
import triton
import triton.language as tl
from einops import rearrange

@triton.jit
def weighted_sum_fwd(
    x_ptr, weight_ptr, output_ptr,
    x_stride_row, x_stride_dim,
    weight_stride_dim, output_stride_row,
    NUM_ROWS, D,
    ROWS_TILE_SIZE: tl.constexpr, D_TILE_SIZE: tl.constexpr,
):
    row_tile_idx = tl.program_id(0)

    x_block_ptr = tl.make_block_ptr(
        x_ptr,
        shape=(NUM_ROWS, D),
        strides=(x_stride_row, x_stride_dim),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0),
        block_shape=(ROWS_TILE_SIZE, D_TILE_SIZE),
        order=(1, 0),  # 列维度（dim 1）在内存中连续（stride=1）
    )
    weight_block_ptr = tl.make_block_ptr(
        weight_ptr,
        shape=(D,), strides=(weight_stride_dim,),
        offsets=(0,), block_shape=(D_TILE_SIZE,), order=(0,),
    )
    output_block_ptr = tl.make_block_ptr(
        output_ptr,
        shape=(NUM_ROWS,), strides=(output_stride_row,),
        offsets=(row_tile_idx * ROWS_TILE_SIZE,),
        block_shape=(ROWS_TILE_SIZE,), order=(0,),
    )

    output = tl.zeros((ROWS_TILE_SIZE,), dtype=tl.float32)
    for _ in range(tl.cdiv(D, D_TILE_SIZE)):
        row = tl.load(x_block_ptr, boundary_check=(0, 1), padding_option="zero")
        weight = tl.load(weight_block_ptr, boundary_check=(0,), padding_option="zero")
        output += tl.sum(row * weight[None, :], axis=1)
        x_block_ptr = x_block_ptr.advance((0, D_TILE_SIZE))
        weight_block_ptr = weight_block_ptr.advance((D_TILE_SIZE,))

    tl.store(output_block_ptr, output, boundary_check=(0,))
```

**反向传播与避免跨块原子竞争的二阶段归约设计**：
由链式法则，给定上游梯度 $g_i = (\nabla_y \mathcal{L})_i$，输入与权重的梯度分别为：

$$(\nabla_x \mathcal{L})_{ij} = g_i \cdot w_j, \qquad (\nabla_w \mathcal{L})_j = \sum_{i=0}^{N-1} x_{ij} \cdot g_i$$

计算 $\nabla_x$ 对每个行块独立，可直接写出；但计算 $\nabla_w$ 需要跨所有行块累加。为了避免成百上千个线程块对同一全局内存地址调用高竞争的 `tl.atomic_add`，标准工程做法是**二阶段归约**：
1. 在 `weighted_sum_backward` 核函数内，每个行块先在块内沿行维归约出局部梯度 `partial_grad_weight[row_tile_idx, :]`（形状为 `(n_row_tiles, D)`）并无锁写入；
2. 返回 PyTorch 后，对 `partial_grad_weight` 执行一次极轻量的 `partial_grad_weight.sum(dim=0)` 完成最终跨块归约。

```python
@triton.jit
def weighted_sum_backward(
    x_ptr, weight_ptr, grad_output_ptr,
    grad_x_ptr, partial_grad_weight_ptr,
    stride_xr, stride_xd, stride_wd, stride_gr,
    stride_gxr, stride_gxd, stride_gwb, stride_gwd,
    NUM_ROWS, D,
    ROWS_TILE_SIZE: tl.constexpr, D_TILE_SIZE: tl.constexpr,
):
    row_tile_idx = tl.program_id(0)
    n_row_tiles = tl.num_programs(0)

    grad_out_ptr = tl.make_block_ptr(
        grad_output_ptr, shape=(NUM_ROWS,), strides=(stride_gr,),
        offsets=(row_tile_idx * ROWS_TILE_SIZE,), block_shape=(ROWS_TILE_SIZE,), order=(0,),
    )
    x_bptr = tl.make_block_ptr(
        x_ptr, shape=(NUM_ROWS, D), strides=(stride_xr, stride_xd),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0), block_shape=(ROWS_TILE_SIZE, D_TILE_SIZE), order=(1, 0),
    )
    w_bptr = tl.make_block_ptr(
        weight_ptr, shape=(D,), strides=(stride_wd,),
        offsets=(0,), block_shape=(D_TILE_SIZE,), order=(0,),
    )
    gx_bptr = tl.make_block_ptr(
        grad_x_ptr, shape=(NUM_ROWS, D), strides=(stride_gxr, stride_gxd),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0), block_shape=(ROWS_TILE_SIZE, D_TILE_SIZE), order=(1, 0),
    )
    pgw_bptr = tl.make_block_ptr(
        partial_grad_weight_ptr, shape=(n_row_tiles, D), strides=(stride_gwb, stride_gwd),
        offsets=(row_tile_idx, 0), block_shape=(1, D_TILE_SIZE), order=(1, 0),
    )

    grad_output = tl.load(grad_out_ptr, boundary_check=(0,), padding_option="zero")
    for _ in range(tl.cdiv(D, D_TILE_SIZE)):
        weight = tl.load(w_bptr, boundary_check=(0,), padding_option="zero")
        grad_x_tile = grad_output[:, None] * weight[None, :]
        tl.store(gx_bptr, grad_x_tile, boundary_check=(0, 1))

        row = tl.load(x_bptr, boundary_check=(0, 1), padding_option="zero")
        grad_w_tile = tl.sum(row * grad_output[:, None], axis=0, keep_dims=True)
        tl.store(pgw_bptr, grad_w_tile, boundary_check=(1,))

        x_bptr = x_bptr.advance((0, D_TILE_SIZE))
        w_bptr = w_bptr.advance((D_TILE_SIZE,))
        gx_bptr = gx_bptr.advance((0, D_TILE_SIZE))
        pgw_bptr = pgw_bptr.advance((0, D_TILE_SIZE))

class WeightedSumFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        D, output_dims = x.shape[-1], x.shape[:-1]
        input_shape = x.shape
        x_2d = rearrange(x, "... d -> (...) d").contiguous()
        ctx.save_for_backward(x_2d, weight)
        ctx.D_TILE_SIZE = max(16, triton.next_power_of_2(D) // 16)
        ctx.ROWS_TILE_SIZE = 16
        ctx.input_shape = input_shape

        y = torch.empty(output_dims, device=x.device, dtype=x.dtype)
        n_rows = y.numel()
        weighted_sum_fwd[(triton.cdiv(n_rows, ctx.ROWS_TILE_SIZE),)](
            x_2d, weight, y.view(-1),
            x_2d.stride(0), x_2d.stride(1), weight.stride(0), 1,
            NUM_ROWS=n_rows, D=D,
            ROWS_TILE_SIZE=ctx.ROWS_TILE_SIZE, D_TILE_SIZE=ctx.D_TILE_SIZE,
        )
        return y.view(input_shape[:-1])

    @staticmethod
    def backward(ctx, grad_out):
        x_2d, weight = ctx.saved_tensors
        n_rows, D = x_2d.shape
        n_row_tiles = triton.cdiv(n_rows, ctx.ROWS_TILE_SIZE)
        grad_out_1d = grad_out.reshape(-1).contiguous()
        grad_x = torch.empty_like(x_2d)
        partial_grad_w = torch.empty((n_row_tiles, D), device=x_2d.device, dtype=torch.float32)

        weighted_sum_backward[(n_row_tiles,)](
            x_2d, weight, grad_out_1d, grad_x, partial_grad_w,
            x_2d.stride(0), x_2d.stride(1), weight.stride(0), grad_out_1d.stride(0),
            grad_x.stride(0), grad_x.stride(1), partial_grad_w.stride(0), partial_grad_w.stride(1),
            NUM_ROWS=n_rows, D=D,
            ROWS_TILE_SIZE=ctx.ROWS_TILE_SIZE, D_TILE_SIZE=ctx.D_TILE_SIZE,
        )
        return grad_x.view(ctx.input_shape), partial_grad_w.sum(dim=0).to(weight.dtype)
```

---

### 5.6 Triton 实战 5：2D 分块矩阵乘法融合 ReLU（`triton_matmul_relu`）

Lecture 6 的压轴案例是带有激活函数融合的 2D 分块矩阵乘法 $C = \operatorname{ReLU}(A B)$（$A \in \mathbb{R}^{M \times K},\; B \in \mathbb{R}^{K \times N}$）。其核心思想是将输出矩阵 $C$ 划分为 `(BLOCK_M, BLOCK_N)` 网格，每个二维线程块 `(pid_m, pid_n)` 沿公共维度 $K$ 以步长 `BLOCK_K` 步进：
1. 使用二维广播指针算术加载子块 `a`（`[BLOCK_M, BLOCK_K]`）与 `b`（`[BLOCK_K, BLOCK_N]`）至片上存储；
2. 调用 `tl.dot(a, b)` 触发硬件 Tensor Core 执行子矩阵乘并累加至 FP32 累加器 `acc`；
3. 在写回 HBM 之前，直接在寄存器中执行 `acc = tl.maximum(acc, 0.0)` 融合 ReLU，彻底省去单独启动 ReLU 核函数的 $2MN$ 显存读写！

```python
@triton.jit
def matmul_relu_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # 当前线程块负责输出矩阵 C 的第 (pid_m, pid_n) 个分块
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    indices_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # [BLOCK_M]
    indices_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # [BLOCK_N]
    indices_k = tl.arange(0, BLOCK_K)                    # [BLOCK_K]

    # 二维广播生成初始指针矩阵
    a_ptrs = a_ptr + indices_m[:, None] * stride_am + indices_k[None, :] * stride_ak  # [BLOCK_M, BLOCK_K]
    b_ptrs = b_ptr + indices_k[:, None] * stride_bk + indices_n[None, :] * stride_bn  # [BLOCK_K, BLOCK_N]

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    # 沿 K 维度分块累加
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=(indices_m[:, None] < M) & (indices_k[None, :] + k < K), other=0.0)
        b = tl.load(b_ptrs, mask=(indices_k[:, None] + k < K) & (indices_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak  # 前进到 A 的下一个列块
        b_ptrs += BLOCK_K * stride_bk  # 前进到 B 的下一个行块

    # 融合逐元素 ReLU 激活函数（零额外 HBM 流量）
    acc = tl.maximum(acc, 0.0)

    # 写回输出分块
    c_ptrs = c_ptr + indices_m[:, None] * stride_cm + indices_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(indices_m[:, None] < M) & (indices_n[None, :] < N))

def triton_matmul_relu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.is_cuda and b.is_cuda
    assert a.is_contiguous() and b.is_contiguous()
    assert a.shape[1] == b.shape[0]
    M, K = a.shape
    K, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

    matmul_relu_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M, BLOCK_N, BLOCK_K,
    )
    return c
```

---

## 六、本讲核心工程总结

1. **编程模型决定正确性，硬件微架构决定性能**：理解 Grid/Block/Thread 与 HBM/SMEM/Register 的一一映射，即可写出正确的核函数；但要逼近硬件 Roofline 峰值，必须同时驾驭 Warp 锁步执行、Occupancy、共享内存 Bank Conflict、128 B 合并访存与 SM 波次量化。
2. **现代大模型系统优化的本质是减少 HBM 数据搬运**：算子融合（Fusion）、低精度量化（BF16/FP8/MXFP8）、重计算（Activation Checkpointing）与片上分块（Tiling），以及三者合体的 FlashAttention，均指向同一核心目标——最大化算术强度 $I = \text{FLOPs}/\text{Bytes}$。
3. **先 Profiling 再优化，优先编译后手写**：遵循 `Benchmark (CUDA Event + sync) → Profile (torch.profiler / nsys) → torch.compile → 手写 Triton / CUDA` 的工程阶梯，仅在编译器无法自动生成高效分块策略（如 FlashAttention、自定义融合量化核）时投入底层核函数开发。
