本讲围绕 **GPU 与 TPU 硬件微架构、屋顶线（Roofline）性能模型以及 FlashAttention 的访存优化原理** 展开。课程由浅入深拆解流式多处理器（SM）、Warp 调度、片上存储层次与 DRAM 突发传输机制，并进一步横向对比 Google TPU 的脉动阵列（MXU）设计，最终将低精度计算（含 Blackwell MXFP8 / MXFP4）、算子融合、重计算、合并访存与分块（Tiling）等技术串联起来，完整揭示现代大模型训练与推理在硬件层面的性能本质。

---

## 开篇与课程导论（Slide 01–04）

### Slide 01：Lecture 5 — GPUs

![Slide 01](/assets/slides/lec05/slide-01.jpg)

**课程主题**：Stanford CS336 第五讲——GPU 硬件体系结构与高性能计算原理（主讲人：Tatsunori Hashimoto）。本讲上承 Transformer 现代架构与注意力变体，下接 Triton 核函数编写与分布式并行扩展，旨在打通算法张量运算与底层硅片执行之间的鸿沟。

---

### Slide 02：课程大纲与核心目标

![Slide 02](/assets/slides/lec05/slide-02.jpg)

**核心目标：让 CUDA 与 GPU 不再显得像"黑魔法"（Make CUDA and GPUs less magic）**

1. **理解 GPU 何时会变慢（Understand when GPUs get slow）**：左图（引自 Horace He / *thonking.ai* 对方阵乘法实测吞吐 `TF/s` 的剖析）展示了即便是最简单的方阵乘法 $N \times N$，其实际算力随维度 $N$ 的变化也呈现出剧烈的阶梯跳变与锯齿周期。这背后受三大硬件效应支配：
   - **算术强度（Compute Intensity）**：小矩阵阶段受限于显存带宽，吞吐随 $N$ 爬坡；
   - **分块对齐（Tiling!）**：维度是否被 8、16、32 等分块边界整除，决定了性能所处的不同水平分层；
   - **波次量化（Wave Quantization）**：当分块总数刚好超过 GPU 的 SM 总数整数倍时，多出的少量分块会触发额外一轮调度波次，导致定期性能骤降。
2. **理解如何构建高速算法（Understand how to make fast algorithms）**：右图（引自 Dao et al., *FlashAttention*）展示了通过分块（Tiling）与片上 SRAM 计算，将 GPT-2 注意力机制中原本多次往返 HBM 的 Matmul、Mask、Softmax、Dropout 融合为单一 Fused Kernel，从而将耗时从约 $17\text{ ms}$ 压缩至约 $2\text{ ms}$。

- 参考来源：[What Shapes Do Matrix Multiplications Have?](https://www.thonking.ai/p/what-shapes-do-matrix-multiplications)、Dao et al., *FlashAttention*。

---

### Slide 03：致谢与核心参考资料

![Slide 03](/assets/slides/lec05/slide-03.jpg)

本讲大量借鉴并整合了社区与工业界最优质的 ML 系统工程资料：

- **Horace He 的技术博客（Thonk From First Principles）**：从第一性原理剖析 ML 系统与 GPU 瓶颈（`horace.io` / `thonking.ai`）；
- **CUDA Mode 开源社区**：专注于 CUDA 核函数编写与性能剖析的工程研读小组（`github.com/cuda-mode`）；
- **TPU（现已拓展至 GPU）系统扩展专著（*How to Scale Your Model: A Systems View of LLMs on TPUs*）**：Google DeepMind 团队编著的硬件与分布式训练圣经；
- 其他参考来源：`https://nichijou.co/`、`https://jonathan-hui.medium.com/`。

---

### Slide 04：本讲三大组成部分

![Slide 04](/assets/slides/lec05/slide-04.jpg)

本讲内容按以下三部分层层递进：

- **Part 1：深入 GPU 内部（GPUs in depth）**——硬件执行单元、存储层次、SIMT 执行模型与 TPU 横向对比；
- **Part 2：理解 GPU 性能（Understanding GPU performance）**——Roofline 模型与六大加速核心法则（控制流发散、低精度、算子融合、重计算、合并访存、分块）；
- **Part 3：融会贯通（Putting it together）**——利用上述硬件原则完整拆解 FlashAttention。

---

## Part 1：GPU 与 TPU 硬件微架构深度剖析（Slide 05–19）

### Slide 05：背景铺垫——算力带来可预测的模型性能提升

![Slide 05](/assets/slides/lec05/slide-05.jpg)

**算力扩展与可预测收益**：在语言模型预训练中，投入更多有效算力往往能带来高度可预测的性能提升（Kaplan et al., *Neural Scaling Laws*）。

图中展示了验证集损失（Validation Loss）与计算量（Compute, $\text{PetaFLOP/s-days}$）之间的幂律包络线：

$$L(C) = 2.57 \cdot C^{-0.048}$$

其中不同颜色曲线代表参数量从 $10^5$ 到 $10^{11}$ 的不同规模模型。结论非常明确：**仅仅依靠更快的硬件、更高的硬件利用率（MFU）以及更优秀的并行化策略，本身就能持续驱动模型能力向前演进（至少在当前阶段如此）**。

---

### Slide 06：算力增长从何而来？早期的登纳德缩放定律（Dennard Scaling）

![Slide 06](/assets/slides/lec05/slide-06.jpg)

图中引用了 Hennessy 与 Patterson 2018 年图灵奖演讲的经典图表《42 Years of Processor Data》（数据由 Horowitz 等人与 Karl Rupp 整理）：

- 纵轴（对数坐标）展示了 1970 至 2020 年间**晶体管数量（橙色三角）**、**单线程性能 SpecINT（蓝色圆点）**、**主频 MHz（绿色方块）**、**典型功耗 Watts（红色倒三角）**与**逻辑核心数（黑色菱形）**的演化趋势；
- 在 1980–2000 年代，晶体管尺寸缩小伴随着电压与电容等比例下降，使得主频指数级攀升而芯片功耗密度保持恒定，即**登纳德缩放定律（Dennard Scaling）**；
- 然而在 2005 年前后（图中标注 *End of Dennard Scaling* 与 Herb Sutter 名言 *"Free Lunch is Over"*），受限于漏电流与散热墙，单核主频停滞在 $3\text{–}4\text{ GHz}$ 附近，单线程性能增长随之放缓，处理器被迫转向多核（Multi-core）与阿姆达尔定律（Amdahl's Law）博弈；
- **核心问题**：既然传统的频率与单线程缩放已经枯竭，我们该如何喂饱大语言模型对算力永无止境的胃口？

---

### Slide 07：并行计算接棒——GPU 在十年间实现超过 1000 倍缩放

![Slide 07](/assets/slides/lec05/slide-07.jpg)

引自 NVIDIA 首席科学家 Bill Dally 的 HotChips 主题演讲（*Single-Chip Inference Performance - 1000X in 10 years*）：

- **GPU 并行性能的十年千倍跃迁**（以 Int8 TOPS 衡量的单芯片推理峰值）：
  - `K20X` (2012, Scalar FP32)：$3.94$
  - `M40`：$6.84$
  - `P100` (2016, FP16/DP4A)：$21.20$
  - `V100` (2017, HMMA Tensor Cores)：$125.00$
  - `Q8000` (2019, IMMA Int8 Tensor Cores)：$261.00$
  - `A100` (2020, Structured Sparsity)：$1248.00$
  - `H100` (2022, FP8 Transformer Engine)：$4000.00$
- **这 $>1000\times$ 算力增益的四大来源拆解**：
  1. **数值表示降位宽（Number Representation）**：从 FP32 到 FP16、Int8、TF32、BF16、FP8，贡献约 **$\sim 16\times$**；
  2. **复杂矩阵指令（Complex Instructions）**：DP4、HMMA（半精度矩阵乘加）、IMMA（整数矩阵乘加）等专用指令，贡献约 **$\sim 12.5\times$**；
  3. **半导体工艺微缩（Process）**：从 $28\text{ nm} \to 16\text{ nm} \to 7\text{ nm} \to 5\text{ nm}$，仅贡献约 **$\sim 2.5\times$**；
  4. **结构化稀疏（Sparsity，如 2:4 稀疏）**：贡献约 **$\sim 2\times$**。
- **核心论断**：没有 GPU 的并行扩展，就没有大语言模型的规模化演进（*There is no LLM scaling without GPU scaling*）。

---

### Slide 08：GPU 与 CPU 的根本架构差异

![Slide 08](/assets/slides/lec05/slide-08.jpg)

**CPU 面向少数高速线程优化，GPU 面向海量并发线程优化**（引自 NVIDIA CUDA Refresher 博客）：

- **晶体管面积分配对比**（左图）：
  - **CPU**：将大量硅片面积投入巨大的**控制单元（Control）**（分支预测、乱序执行、投机执行）和大容量**多级缓存（Cache）**，仅保留少数强大的算术逻辑单元（ALU）；
  - **GPU**：大幅削减分支预测与复杂控制逻辑、缩小单核缓存，将绝大多数芯片面积用于堆叠密密麻麻的小型计算单元（ALU）。
- **时间轴调度对比**（右图）：
  - **CPU（低延迟处理器，Low Latency）**：力求让单个线程 $T_1 \to T_2 \to T_3 \to T_4$ 尽快完成；当某个线程遭遇缓存未命中而等待数据时，依赖大缓存减少停顿；
  - **GPU（高吞吐处理器，High Throughput）**：每个线程（Warp）在等待显存数据时存在漫长的空白期（白色 *Waiting for data*），但 GPU 调度器会零开销地瞬间切换至另一组已就绪的线程（棕色 *Ready to be processed* $\to$ 绿色 *Processing*），通过海量线程交错隐藏访存延迟，最大化单位时间内处理的数据总量。

---

### Slide 09：GPU 的硬件解剖（计算执行单元）

![Slide 09](/assets/slides/lec05/slide-09.jpg)

以 NVIDIA **GA100 完整芯片（128 个 SM）** 为例展示 GPU 计算单元的层次结构：

- **芯片级（Full GPU）**：整块 GPU 芯片包含大量彼此独立的**流式多处理器（SM, Streaming Multiprocessor）**，不同 SM 并行独立地执行各自被分派的线程块（Blocks / Jobs）。
- **SM 内部微架构（左图放大）**：
  - 顶部为共享的 L1 指令缓存（L1 Instruction Cache）；
  - 内部通常划分为 4 个对称的处理分区（Sub-partitions / Processing Blocks），每个分区包含：
    - L0 指令缓存、**Warp 调度器（Warp Scheduler, 32 threads/clk）**与指令分派单元（Dispatch Unit）；
    - **寄存器文件（Register File, $16{,}384 \times 32\text{-bit}$）**（即每个 SM 总计 $256\text{ KB}$ 寄存器文件）；
    - 大量标量/向量**流式处理器（SP, Streaming Processor / CUDA Core）**（包含 INT32、FP32、FP64 单元），并行执行线程；
    - 专用的 **Tensor Core**（张量核心，用于高速矩阵乘加）；
    - 加载/存储单元（LD/ST）与特殊函数单元（SFU，负责 `sin`、`cos`、`exp`、`rsqrt` 等超越函数）。
  - 底部为该 SM 内部所有分区共享的 **192 KB L1 数据缓存 / 共享内存（L1 Data Cache / Shared Memory）** 与纹理单元（Tex）。

---

### Slide 10：GPU 的硬件解剖（存储层次与延迟）

![Slide 10](/assets/slides/lec05/slide-10.jpg)

**越靠近 SM 的存储越快、越昂贵；越远离 SM 的存储容量越大、延迟越高**：

- **各级存储物理位置**：
  - **L1 缓存与共享内存（Shared Memory）**：位于每个 SM 芯片内部（片上 SRAM）；
  - **L2 缓存**：位于 GPU 裸片（Die）中央，由全芯片所有 SM 共享（如 GA100 配备 $48\text{ MB}$ L2 Cache，分为两个 $24\text{ MiB}$ 分区，图中蓝色部分）；
  - **全局显存（Global Memory / HBM）**：位于 GPU 核心旁边的独立高带宽内存堆叠芯片（图中四周的 HBM2e PHY 与内存控制器，TSMC 7nm GA100 裸片面积约 $826\text{ mm}^2$，含划片道 $836.66\text{ mm}^2$）。左下角展示了板级互联（GPU 核心、紧邻的 VRAM、供电 VRM、PCIe 主板接口、NVLink 互联接口、DPU 与网络接口）。
- **访存延迟实测表（Table IV: Memory Accesses Latencies, CPI cycles）**：

| 存储层级 | 访问延迟（时钟周期 cycles） |
| --- | --- |
| 全局内存（Global Memory / HBM） | $290$ |
| L2 缓存（L2 Cache） | $200$ |
| L1 缓存（L1 Cache） | $33$ |
| 共享内存（Shared Memory, ld/st） | $23 / 19$ |

- **经济与性能权衡**：片上 SRAM（Shared Memory / Cache）单位容量的造价约为片外 DRAM（Global Memory / HBM）的 **$100\times$**，但访问速度大约快 **$8\times$** 以上（延迟低一个数量级，带宽高一个数量级）。

---

### Slide 11：GPU 的软件执行模型（Threads / Blocks / Warps）

![Slide 11](/assets/slides/lec05/slide-11.jpg)

GPU 的并行执行抽象由三大核心实体构成：

1. **线程（Threads）**：并行执行实际计算任务的基本单元——所有线程执行相同的指令流但处理不同的输入数据，即 **SIMT（Single Instruction, Multiple Threads，单指令多线程）** 模型。
2. **线程块（Blocks）**：由若干线程组成的逻辑组（例如图中一个 CUDA 程序包含 Block 0..Block 4095，每个 Block 含 $256$ 个线程）。每个 Block 被整体调度并驻留在一个 SM 上运行，Block 内部的所有线程共享同一块片上 Shared Memory 并可同步。
3. **线程束（Warp）**：硬件调度与执行的最小物理粒度——线程始终以 **32 个连续编号的线程** 为一组构成一个 Warp 同步执行。例如 256 线程的 Block 会被拆分为 8 个 Warp（Warp 0..Warp 7），由 SM 内的 4 个 Warp 调度器在就绪时分派至流水线（INT32/FP32 等核心）执行。

---

### Slide 12：GPU 的逻辑内存模型

![Slide 12](/assets/slides/lec05/slide-12.jpg)

在 CUDA 编程模型中，不同存储空间具有严格的作用域与生命周期边界：

- **设备端代码（Device Code）可读写范围**：
  - **每线程私有（Per-thread）**：**寄存器（Registers）** 与 **本地内存（Local Memory，实质是寄存器溢出到片外 DRAM 的区域）**；
  - **每线程块共享（Per-block）**：**共享内存（Shared Memory）**，Block 内各线程可通过它高速协作；
  - **全网格共享（Per-grid）**：**全局内存（Global Memory）**（可读写）与 **常量内存（Constant Memory，设备端只读）**。
- **主机端（Host Code）**：负责在 Host 内存与 Device 端的 Global / Constant Memory 之间传输数据。
- **核心推论**：每个线程访问自己的寄存器和块内 Shared Memory 极快；但**任何需要跨 Block 传递的信息，都必须写回并读取慢速的 Global Memory**（这意味着跨 Block 通信不仅延迟高，还常伴随着 Kernel 边界同步）。

---

### Slide 13：支线对比——Google TPU 的架构有何不同？

![Slide 13](/assets/slides/lec05/slide-13.jpg)

从宏观顶层架构来看，GPU、TPU 及其他现代 AI 加速器非常相似：**核心结构 = 轻量级控制单元 + 高速（大型）矩阵乘法单元 + 高速片上/片外存储**。

图中展示了 **TPU TensorCore 的抽象架构（引自 *How to Scale Your Model*）**：
- **标量单元（Scalar Unit）+ SMEM**：充当轻量级控制"CPU"，负责向 VPU 和 MXU 分派指令；
- **向量处理单元（VPU, Vector Unit）+ 向量内存（VMEM, Vector Memory）**：执行逐元素（elementwise）向量操作（如激活函数、Softmax 归约），并负责将数据装入 MXU；
- **矩阵乘法单元（MXU, Matrix Multiply Unit）**：基于大型脉动阵列（Systolic Array）执行矩阵乘法，是芯片绝对的 FLOP/s 引擎；
- **HBM（高带宽内存）**：存储权重、激活值、优化器状态与新批次数据；HBM 带宽决定了数据往返计算单元的速度上限。

**GPU 与 TPU 的关键设计差异**：
1. **片间互联方式**：多芯片如何组网（将在并行计算章节详述，TPU 采用 2D/3D Torus ICI 直连，GPU 采用 NVLink + NVSwitch）；
2. **无 Warp 调度机制（No warps, just blocks）**：TPU 抛弃了 GPU 细粒度多线程与硬件 Warp 上下文切换，改为面向大块数据的静态编译器调度（XLA），由此带来**矩阵乘（matmul）与非矩阵乘（non-matmul）之间截然不同的硅片权衡**：**GPU 拥有大量较小的 SM，而 TPU 拥有极少但规模巨大的 TensorCore（但两者总矩阵乘峰值算力相近）**。

---

### Slide 14：GPU vs TPU 组件与硬件规格对照表

![Slide 14](/assets/slides/lec05/slide-14.jpg)

本页直接给出了 **NVIDIA H100 与 Google TPU v5p 的微架构组件映射与量化规格对比**（引自 `https://jax-ml.github.io/scaling-book/gpus/`）：

**组件功能映射表**：

| GPU 组件 | TPU 组件 | 核心定位 |
| --- | --- | --- |
| Streaming Multiprocessor (SM) | Tensor Core | 包含其余子单元的基础计算核"单元" |
| Warp Scheduler | VPU (Vector Processing Unit) | 向量/SIMD 算术控制与执行单元 |
| CUDA Core | VPU ALU | 通用标量/向量算术逻辑单元（SIMD ALU） |
| SMEM (L1 Cache) | VMEM | 紧贴计算单元的高速片上缓存/暂存器 |
| Tensor Core | MXU (Matrix Multiply Unit) | 专用矩阵乘法加速器 |
| HBM (aka GMEM) | HBM | 高带宽、大容量的片外主存 |

**H100 vs TPU v5p 规模数量对比**：

| GPU / TPU 维度 | H100 规格 | TPU v5p 规格 |
| --- | --- | --- |
| SM / Tensor Core 数量 | $132$ | $2$ |
| Warp Scheduler / VPU slots | $528$ | $8$ |
| SMEM (L1 cache) / VMEM 总容量 | $32\text{ MB}$ | $128\text{ MB}$ |
| Registers / Vector Registers (VRegs) | $32\text{ MB}$ | $256\text{ kB}$ |
| Tensor Core / MXU 数量 | $528$ | $8$ |

> 注：尽管 H100 的 SM 与 Tensor Core 数量在"个数"上远多于 TPU v5p，但 TPU 的单个 MXU（$128 \times 128$ 脉动阵列）体积庞大且 VMEM 充裕（$128\text{ MB}$ 显式可控片上内存），两者最终都遵循"轻量控制 + 大型矩阵乘 + 高速内存"的共同设计哲学。

---

### Slide 15：GPU 模型的核心优势

![Slide 15](/assets/slides/lec05/slide-15.jpg)

尽管 TPU 面向规整矩阵运算极为纯粹，GPU 模型凭借以下三大特性在通用性与生态上占据统治地位：

1. **极佳的可扩展性**：通过向芯片上增加更多相互独立的 SM，就能直接对高难度并行负载实现性能扩展；
2. **SIMT 编程模型相对"直观"（Easy (?) to program）**：开发者只需以单个线程（Thread）的视角编写标量逻辑（配合指令解码器与 Warp 调度器映射到多个 CUDA Core 与对应寄存器），硬件自动完成数据并行分发；
3. **线程极其"轻量级"（Lightweight）**：所有活跃 Warp 的上下文（寄存器状态）均常驻片上寄存器文件中，硬件可以零代价地随时暂停等待内存的线程、瞬间切换至其他就绪线程执行，完美隐藏长访存延迟。

---

### Slide 16：历史渊源——早期 GPU 作为矩阵乘法加速器

![Slide 16](/assets/slides/lec05/slide-16.jpg)

在 CUDA 和深度学习兴起之前，早期 NVIDIA GPU 仅提供面向图形渲染的可编程着色器（Programmable Shaders）。研究者们为了利用 GPU 做科学计算，不得不以各种"黑客式（hack）"手段将矩阵乘法伪装成图形渲染流程。

图中展示了 E. Scott Larsen 与 David McAllister（UNC Chapel Hill）的经典论文 *Fast Matrix Multiplies using Graphics Hardware* 实现细节：
- **Refresh Rate**：把显示器刷新率调到最低以减少开销，竟能换来约 $10\%$ 的边缘性能提升；
- **RGBA**：将 4 个浮点数打包进单个像素的 R/G/B/A 通道并行计算；
- **Texture Format**：在 OpenGL 中将纹理格式从 `RGBA` 改为硬件原生 `ABGR_EXT`，避免驱动层反复做数据格式重排，带来约 $40\%$ 的巨大提速；
- **Full Screen**：全屏渲染比窗口模式更快。

这段历史说明：**现代 GPU 的矩阵乘统治力并非与生俱来，而是软件需求倒逼硬件不断演进的结果**。

---

### Slide 17：专用矩阵硬件登场——矩阵乘法变得极快且特殊

![Slide 17](/assets/slides/lec05/slide-17.jpg)

自 Volta（V100）和 Turing 系列起，NVIDIA 引入了**张量核心（Tensor Cores）**——专门用于执行矩阵乘加运算的专用硬件电路。

图中对比了从 `K80`、`M80`、`P100` 到 `V100`、`A100`、`H100` 的 **矩阵乘（matmul, 橙线）与非矩阵乘（non-matmul, 蓝线）TFLOP/s 演进曲线（对数坐标）**：
- 在 `P100` 之前，两者处于同一水平（约 $10\text{ TFLOP/s}$）；
- 从 `V100`（$>100\text{ TFLOP/s}$）、`A100`（$\sim 312\text{ TFLOP/s}$）到 `H100`（$\sim 989\text{ TFLOP/s}$），Tensor Core 的矩阵乘算力呈陡峭上升；而普通 FP32/非矩阵乘算力（如 `exp`、`layernorm`、逐元素操作）在 `H100` 上仅约 $60\text{ TFLOP/s}$；
- **核心结论**：**现代 GPU 上矩阵乘法比普通浮点运算快 $10\times$ 以上！** 这决定了现代模型与核函数优化的核心法则：尽量把工作转化成 Tensor Core 友好的矩阵乘，避免被非矩阵乘算子拖慢（即所谓的 *Amdahl's Law for non-matmul ops*）。

---

### Slide 18：算力扩展速度远超内存扩展速度（内存墙）

![Slide 18](/assets/slides/lec05/slide-18.jpg)

引自 RISELab 经典分析 *AI and Memory Wall*（`medium.com/riselab/ai-and-memory-wall-2cb4265cb0b8`）：

图中以 1996 年为基准，绘制了过去 20 多年间三大硬件指标的归一化缩放曲线：
- **硬件峰值算力（HW FLOPS）**：20 年增长 **$60{,}000\times$**（每两年 **$3.0\times$**），覆盖从 R10000、GTX 580、K40、KNL、TPUv3、A100、TPUv4 到 H100；
- **片外显存带宽（DRAM BW）**：20 年仅增长 **$100\times$**（每两年 **$1.6\times$**），从 GDDR3/4/5 到 HBM/HBM2/HBM2E；
- **芯片间互联带宽（Interconnect BW）**：20 年仅增长 **$30\times$**（每两年 **$1.4\times$**），从 PCIe 1.0a–5.0 到 NVLink 1.0–4.0。

**核心矛盾**：算力增长速度比内存带宽快出几个数量级——**最难的不是算得快，而是如何以足够快的速度把数据喂给计算单元！**

---

### Slide 19：Part 1 小结——GPU 的本质与工作法则

![Slide 19](/assets/slides/lec05/slide-19.jpg)

1. **大规模并行**：GPU 采用 SIMT 架构，将相同的指令广播到海量工作线程并行执行；
2. **算力与内存的严重剪刀差**：算力（尤其是专用矩阵乘 Tensor Core）的增长速度远超显存和互联带宽；
3. **敬畏存储层次**：想要程序跑得快，必须顺应存储层次结构（寄存器 $\to$ Shared Memory / L1 $\to$ L2 $\to$ HBM），尽量减少低速全局访存。

---

## Part 2：理解 GPU 性能与优化原则（Slide 20–49）

### Slide 20：Part 2 引言——GPU 上的性能远比直觉复杂

![Slide 20](/assets/slides/lec05/slide-20.jpg)

即便是像**方阵乘法（$N \times N$ @ $N \times N$）**这样最基础的运算，在 GPU 上的实测性能曲线也充满了令人费解的现象：
- 在 $N < 512$ 的左侧区域，吞吐随尺寸增长缓慢爬升（受**算术强度 Compute Intensity** 限制）；
- 在 $N > 1024$ 之后，数据点竟分裂成多条截然不同的水平带宽层级（受**分块对齐 Tiling** 影响）；
- 而在同一层级内部，曲线又呈现出周期性的锯齿上升与突然跌落（受**波次量化 Wave Quantization** 影响）。

Part 2 将逐一揭开这些现象背后的底层硬件机理。

---

### Slide 21：什么决定了 ML 负载的运行速度？——屋顶线（Roofline）模型

![Slide 21](/assets/slides/lec05/slide-21.jpg)

**屋顶线模型（Roofline Model）** 将任意算子在硬件上的可执行吞吐上限表示为两个物理边界的最小值：

$$\text{Attainable Throughput} = \min\big(\text{Peak Compute},\; \text{Operational Intensity} \times \text{Memory Bandwidth}\big)$$

- **横轴**：**算术强度（Operational Intensity, $\text{FLOPs/byte}$）**——每从内存搬运 1 字节数据，能执行多少次浮点运算；
- **纵轴**：**计算吞吐（Throughput, $\text{GFLOP/s}$ 或 $\text{TFLOP/s}$）**；
- **斜坡区（Memory-Bound，访存受限）**：左侧斜线由不同存储层级的带宽决定（自下而上依次为 CPU 主存 < GPU 主存/HBM < GPU 共享内存 < GPU 寄存器）。例如**稀疏矩阵乘（蓝色圆点）**算术强度较低（$< 1\text{ FLOP/byte}$），落在斜坡下方，性能完全卡在内存带宽上；
- **平顶区（Compute-Bound，计算受限）**：右侧水平线由 ALU / Tensor Core 峰值算力决定。例如**密集大矩阵乘（蓝色菱形）**算术强度极高（$\sim 1000\text{ FLOP/byte}$），越过了脊点（Ridge Point），能够触及计算天花板。

**Part 2 的核心问题：我们如何避免落入 Memory-Bound 区域？**

---

### Slide 22：让 GPU 飞起来的六大核心手段

![Slide 22](/assets/slides/lec05/slide-22.jpg)

本节将依次剖析决定 GPU 实际性能的 6 个关键维度：

1. **控制流发散（Control divergence）**（属于执行效率问题，而非访存瓶颈）；
2. **低精度计算（Low precision computation）**；
3. **算子融合（Operator fusion）**；
4. **重计算（Recomputation）**；
5. **合并访存（Coalescing memory）**；
6. **分块（Tiling）**。

---

### Slide 23：控制流发散（Control Divergence）

![Slide 23](/assets/slides/lec05/slide-23.jpg)

由于 GPU 采用 SIMT 执行模型，**同一个 Warp 内的 32 个线程在每个时钟周期必须执行同一条指令**。

- 当代码中出现依赖线程 ID 或数据的条件分支（例如 `if (threadIdx.x < 4) { A; B; } else { X; Y; } Z;`）时，硬件虽然允许条件分支存在，但必须将两个分支**串行执行（Serialize）**：
  - 第一阶段激活满足 `if` 的线程执行 `A;`（其余线程被屏蔽掩码静默空闲）；
  - 第二阶段切换掩码激活 `else` 线程执行 `X;`；
  - 接着同样串行完成 `B;` 与 `Y;`；
  - 直至分支重新汇聚（Reconverge）才共同执行 `Z;`。
- **性能代价**：Warp 内只要发生线程分歧，有效计算吞吐直接打对折甚至降至 $1/32$。在编写自定义 CUDA/Triton 核函数时，应尽量以 Warp（32 线程）为粒度对齐条件判断或使用无分支算术掩码。

---

### Slide 24：技巧 1——低精度计算（Low Precision Computation）

![Slide 24](/assets/slides/lec05/slide-24.jpg)

回顾 Bill Dally 的十年千倍加速分解图（Slide 07），其中单靠**数值格式降位宽**就贡献了约 $16\times$ 的提升。

**核心直觉：如果你用更少的比特表示数据，你需要搬运的比特数就更少（If you have fewer bits, you have fewer bits to move）**——这同时直接缓解了内存带宽压力并成倍提升了专用低精度矩阵乘法电路的密度与吞吐。

---

### Slide 25：低精度直接改善算术强度（以 ReLU 为例）

![Slide 25](/assets/slides/lec05/slide-25.jpg)

考虑对长度为 $n$ 的向量执行逐元素 $\text{ReLU}(x) = \max(0, x)$ 运算（倒数意义下的字节/FLOP 消耗分析）：

- **Float32（FP32）情形**：
  - 内存访问：1 次读（$x$）+ 1 次写（输出），每个元素 $4\text{ bytes}$，共读写 $8\text{ bytes}$；
  - 计算操作：1 次比较操作，记作 $1\text{ FLOP}$；
  - 访存强度比：**$8\text{ bytes / FLOP}$**（即算术强度 $0.125\text{ FLOP/byte}$）。
- **Float16（FP16）情形**：
  - 内存访问：1 次读 + 1 次写，每个元素 $2\text{ bytes}$，共读写 $4\text{ bytes}$；
  - 计算操作：同样是 $1\text{ FLOP}$；
  - 访存强度比：**$4\text{ bytes / FLOP}$**（算术强度翻倍至 $0.25\text{ FLOP/byte}$）。

因此，即便在纯粹 Memory-Bound 的逐元素算子上，将精度从 FP32 降至 FP16 也能因为减半数据搬运量而直接获得近 $2\times$ 的加速。

---

### Slide 26：混合精度与低精度驱动高速矩阵乘法

![Slide 26](/assets/slides/lec05/slide-26.jpg)

现代 GPU 上的大量深度学习算子都通过**低精度存储 + 混合精度累加（Mixed Precision）**在 Tensor Core 上加速（引自 NVIDIA ECCV 2020 混合精度教程）：

- **Tensor Core 混合精度数据流**（左图）：两个 **16-bit 输入**送入乘法器产生全精度中间乘积，随后在 **FP32 累加器（FP32 Accumulator）**中不断累加多个乘积，最终以 FP32（或降回 BF16/FP16）输出。这样可以兼顾 16-bit 访存带宽优势与 32-bit 累加数值稳定性。
- **不同算子的精度需求分类**（右图）：
  - **可使用 16-bit 存储/计算的算子（FP16/BF16）**：矩阵乘法（Matmul）以及绝大多数逐元素操作（`relu`、`tanh`、`add`、`sub`、`mul`）；
  - **需要更高精度（Precision，尾数位）的算子（FP32/FP16）**：将小数值累加到大和上会产生舍入误差（大数吃小数），如归约操作（`sum`、`softmax`、`normalization`）；
  - **需要更大动态范围（Range，指数位）的算子（FP32/BF16）**：满足 $|f(x)| \gg |x|$ 的逐元素运算（`exp`、`log`、`pow`）以及损失函数（Loss functions）。

---

### Slide 27：低精度前沿——FP8 与 Blackwell 的 MXFP8（微缩块浮点）

![Slide 27](/assets/slides/lec05/slide-27.jpg)

当精度进一步下探至 8-bit（FP8）时，指数（Exponent）与尾数（Mantissa）的权衡变得极为苛刻：

- **浮点位宽对比**（左图）：
  - `FP16`：1 符号位 + 5 指数位 + 10 尾数位（精度高但动态范围有限）；
  - `BF16`：1 符号位 + 8 指数位 + 7 尾数位（动态范围与 FP32 相同）；
  - `FP8 E4M3`：1 符号 + 4 指数 + 3 尾数（精度相对较高，适合前向激活与权重）；
  - `FP8 E5M2`：1 符号 + 5 指数 + 2 尾数（动态范围大，传统 FP8 训练中常用于梯度）。
- **Blackwell 架构的多缩放因子微缩格式 MXFP8**（右图）：
  - 传统 Per-tensor FP8 对整张矩阵仅使用 1 个 FP32 缩放因子（Scaling factor），极易受单个离群值（Outlier）挤压导致其余数值下溢；
  - **MXFP8** 为每 **32 个连续元素** 分配 1 个独立的缩放因子，且缩放因子本身采用 8-bit 纯指数格式 **E8M0**（即 $2^k$ 幂次缩放）；
  - 由于拥有细粒度的每 32 元素缩放因子，MXFP8 得以全程使用尾数更丰富的 **E4M3** 格式；
  - **关键工程难题：转置不再平凡（Transposes are now nontrivial）！** 因为前向计算按行（rowwise）每 32 个元素共享 1 个缩放因子，而反向传播计算权重梯度（`wgrad`）或数据梯度（`dgrad`）时需要矩阵转置并按列（columnwise）做点积——原先按行分组的缩放因子在转置后不再与内积方向对齐，必须重新按列分组量化！

---

### Slide 28：MXFP8 混合精度训练的工程实战流

![Slide 28](/assets/slides/lec05/slide-28.jpg)

引自 Blackwell MXFP8 预训练实证研究（`arxiv.org/html/2506.08027v2`）：

- **Transformer 块内的精度异构分布**（上图）：
  - **绿色（MXFP8）**：仅计算最密集的线性投影层（$Q, K, V$ 投影、Attention Output `Projection`、MLP `FC1` 与 `FC2`）使用 MXFP8；
  - **白色（BF16）**：LayerNorm、BMM1（$QK^\top$）、Softmax、BMM2（$PV$）、残差加法 `Add` 以及激活函数 `Act Func` 仍保留在 BF16。
- **前向与反向中独立的量化与转置管线**（下图）：
  - **前向 `FPROP`**：Weight 和 Activation 各自从 BF16 `quantize` 为 MXFP8 送入 `FPROP`，输出 BF16 到下一层；
  - **数据梯度 `DGRAD`**：上游 Gradient 经 `quantize` 转为 MXFP8，Weight 需单独执行 **`transpose & quantize`**（按列缩放）转为 MXFP8，算出 BF16 梯度；
  - **权重梯度 `WGRAD`**：Activation 与 Gradient 各自都需要执行 **`transpose & quantize`** 转为 MXFP8 后送入 `WGRAD`，并以 FP32 精度输出送往优化器更新 Master Weights。

---

### Slide 29：低精度前沿——MXFP4（4-bit 微缩浮点）

![Slide 29](/assets/slides/lec05/slide-29.jpg)

进一步推向极限的 **MXFP4（E2M1 格式：1 位符号 + 2 位指数 + 1 位尾数）**：

- 4 个比特总共只能编码 **16 个离散数值**：
  - 正数：$0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0$；
  - 负数：$-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0$。
- 为了让如此稀疏的 16 个离散刻度仍能逼近神经网络权重与激活分布，MXFP4（NVFP4）采用更细的分组粒度：**每 16 个元素共享 1 个缩放因子**，且缩放因子使用更高精度的 **E4M3** 格式。

---

### Slide 30：技巧 2——算子融合（Operator Fusion）

![Slide 30](/assets/slides/lec05/slide-30.jpg)

引自 Horace He 经典博文 *Making Deep Learning Go Brrrr From First Principles*（`horace.io/brrr_intro.html`）：

**工厂与仓库类比**：把 GPU 的计算单元想象成一座工厂（Compute），把显存 HBM 想象成远处的仓库（Memory），数据总线则是连接两者的传送带。
- 当硬件升级时（从左图到右图），工厂规模（算力）成倍扩建（双倍烟囱与车间），但传送带宽度（显存带宽）几乎没有变宽；
- 结果导致新增的工厂车间只能空转等待原料运来——这就是算力扩展而内存带宽滞后带来的系统瓶颈。

---

### Slide 31：通过算子融合最小化显存往返

![Slide 31](/assets/slides/lec05/slide-31.jpg)

如果连续执行多个计算步骤（例如先算正方形变换 $\to$ 三角形 $\to$ 圆形 $\to$ 矩形）：

- **朴素（非融合，Naïve non-fused）执行**（左图）：每个算子作为独立的 CUDA Kernel 启动。每完成一步，中间结果就必须通过狭窄的内存总线写回全局显存，下一个 Kernel 再重新从全局显存读入。大量带宽被白白浪费在无意义的中间张量往返搬运上；
- **融合核函数（Fused kernel）**（右图）：将多个连续操作合并进同一个 Kernel 中，输入只需从全局显存读入片上寄存器/SRAM 一次，所有中间步骤全部在片上直接串联完成，最后仅将最终结果写回全局显存一次。

---

### Slide 32：算子融合案例——计算 $\sin^2 x + \cos^2 x$

![Slide 32](/assets/slides/lec05/slide-32.jpg)

以 PyTorch 中计算 `sin(x)**2 + cos(x)**2` 为例（引自 PyTorch 2.0 算子融合解析文章）：

在 PyTorch FX Graph IR 与 GraphViz 可视化计算图中，该表达式被拆解为 5 个独立的逐点节点：
1. `sin = torch.sin(x)`
2. `pow_1 = sin ** 2`
3. `cos = torch.cos(x)`
4. `pow_2 = cos ** 2`
5. `add = pow_1 + pow_2`

若不进行算子融合（Eager 模式），这会触发 **5 次独立的 CUDA Kernel 启动**，伴随着大量冗余的中间数组显存读写以及 Kernel Launch 开销。

---

### Slide 33：编译器自动融合示例（`torch.compile` / TorchInductor）

![Slide 33](/assets/slides/lec05/slide-33.jpg)

如图所示，在融合前（*Before Operator Fusion*）红框内包含 5 个独立算子；经过 **TorchInductor** 优化后（*TorchInductor Operator Fusion*），所有 5 个逐点（pointwise）操作被自动合并为单个融合节点（Single CUDA Kernel Call）。

像这类规整的逐元素算子融合，现代编译器（如 `torch.compile`）已经能够全自动完成代码生成；而像注意力机制那样跨矩阵乘与 Softmax 归约的复杂融合，则仍需算法与系统级重构（即 Part 3 的 FlashAttention）。

---

### Slide 34：技巧 3——重计算（Recomputation）

![Slide 34](/assets/slides/lec05/slide-34.jpg)

回顾反向传播算法（引自 Stanford CS221）：
- **前向传播（Forward pass）**：从叶节点到根节点依次计算并**存储各个中间激活值 $f_i$（黄色标注）**，例如 $\text{Loss}(x, y, \mathbf{w}) = (\mathbf{w} \cdot \phi(x) - y)^2$ 中的 `score = 5`、`residual = 3`、`loss = 9`；
- **反向传播（Backward pass）**：从根节点到叶节点，利用**已存储的前向激活值**与各步局部雅可比（绿色标注，如 $2(\text{residual})$）按链式法则计算梯度 $g_i = \frac{\partial \text{loss}}{\partial f_i}$。

---

### Slide 35：存储与读取中间激活值的巨大访存代价

![Slide 35](/assets/slides/lec05/slide-35.jpg)

假设我们将 3 层 `sigmoid` 串联堆叠（引自 PyTorch AOTAutograd 最小割最优重计算讨论贴）：

- **传统前向过程（Old Fwd pass）**：读入 `x`（**1 mem read**），为了给反向传播使用，必须把每层中间激活 `s2`、`s1` 以及最终输出 `out` 全部写回显存（**3 mem writes**）；
- **传统反向过程（Old Bwd pass）**：为了计算梯度，反向图必须从显存重新读回 `s2`、`s1` 和 `dout`（**3 mem reads**），再写出 `dx`（**1 mem write**）；
- **总代价**：整个前反向过程共消耗 **8 次显存读写**，而 Sigmoid 本身计算量极小，导致算术强度极其低下，性能严重受制于显存带宽。

---

### Slide 36：丢弃激活值并在反向时重算它们！

![Slide 36](/assets/slides/lec05/slide-36.jpg)

与其把廉价算出来的中间激活写入昂贵的显存再读出来，不如直接**丢弃中间激活，并在反向传播时原地重新计算**（即激活检查点 / Activation Checkpointing 与算子融合的结合）：

- **新前向过程（New Fwd pass）**：仅从显存读取 `x`（**1 mem read**），在片上连续算完 3 次 sigmoid，只写出最终 `out`（**1 mem write**）；
- **新反向过程（New Bwd pass）**：只需读入原始输入 `x` 与上游梯度 `dout`（**2 mem reads**），在片上寄存器/SRAM 内瞬间重算出 `s2`、`s1` 并直接馈送给反向图，最后写出 `dx`（**1 mem write**）；
- **总代价**：显存读写次数从 8 次下降至 **5 次（减少至原来的 $5/8$）**，同时省去了全部中间激活的显存占用！在算力过剩而带宽稀缺的现代 GPU 上，"扔掉算力换访存"往往反而是运行速度更快的全局最优解。

---

### Slide 37：技巧（？）4——合并访存与 DRAM 突发模式

![Slide 37](/assets/slides/lec05/slide-37.jpg)

要写出高效的 GPU 核函数，必须理解片外 **DRAM（全局显存）的物理读取机制**：

- **突发模式（Burst Mode）**：DRAM 并非每次只读取单个字节，整个地址空间被划分为连续的**突发段（Burst Sections）**（图中简化示例为 4 字节一段；**实际现代 GPU 硬件中突发段 / 缓存行粒度通常为 $128\text{ bytes}$ 或更大**）。只要访问其中一个位置，同一突发段内的所有字节都会被一并送往处理器；
- **物理根源**（左下角 DRAM 阵列结构图）：DRAM 内部先通过行地址译码器选中整行存储电容，耗费较长延迟将整行电荷拷贝到**读出放大器（Sense Amplifier）**中，随后列多路复用器就能顺势高速连续输出该行内的相邻数据。因此"顺手多读相邻字节"几乎是免费的，而随机跨行跳跃读取则会浪费掉大部分突发带宽。

---

### Slide 38：合并访存（Memory Coalescing）

![Slide 38](/assets/slides/lec05/slide-38.jpg)

**定义：如果一个 Warp 内的所有线程访问的内存地址恰好落在同一个 DRAM 突发段内，那么这些访存请求就会被硬件合并（Coalesced）为单次 DRAM 事务。**

- 图中展示了 `T0, T1, T2, T3` 四个连续线程同时读取连续地址 `0, 1, 2, 3`（或 `8, 9, 10, 11`），它们完全落入同一个 Burst Section，硬件仅需发出 1 次 DRAM 请求即可服务全部线程；
- **回顾执行模型**：Warp 由 32 个连续编号的线程组成且在硬件上同时执行同一条访存指令，因此确保相邻线程读取相邻内存地址（即 `threadIdx.x` 对应最内层连续维度）是释放 HBM 峰值带宽的前提。

---

### Slide 39：矩阵乘法中的合并访存方向

![Slide 39](/assets/slides/lec05/slide-39.jpg)

对于按**行优先（Row-major）**存储的矩阵（即同一行的元素在内存中连续排列）：

- **未合并访存（图 A, not coalesced）**：如果让不同线程负责不同行、且每个线程沿行方向步进，那么在同一步迭代中，`Thread 1` 和 `Thread 2` 访问的是不同行的元素（例如 $M_{0,0}$ 和 $M_{1,0}$），它们在物理内存中相距一整行的跨度（Stride = Width），落在完全不同的 Burst Section 中，导致每次迭代都要发出大量分散请求；
- **合并访存（图 B, coalesced）**：如果让 `T0, T1, T2, T3` 对应连续列或在同一迭代内读取同一行连续内存向量（右图展示了 `Load iteration 0` 时 `T0..T3` 各自读取 `M_{0,0}, M_{1,0}, ...` 若按列存储，或者在行优先下连续线程读取同一行 `M_{0,0..0,3}`），使得同一步中整个 Warp 读取一整段连续向量，即可实现 100% 合并访存。

---

### Slide 40：技巧 5（重头戏）——分块（Tiling）

![Slide 40](/assets/slides/lec05/slide-40.jpg)

**分块（Tiling）的核心思想：对线程进行分组与排序，利用片上共享内存复用数据，从而最小化全局显存访问次数。**

回到朴素矩阵乘法 $P = M \times N$：
- 计算 $P_{0,0}, P_{0,1}, P_{1,0}, P_{1,1}$ 的 4 个线程按右图访问顺序读取全局显存；
- 可以清楚地看到两个严重低效之处：
  1. **访存未合并**（如沿 $M$ 的某列或跨行跳读）；
  2. **极度冗余的重复读取**：`thread_{0,0}` 和 `thread_{0,1}` 都要从慢速全局显存读取 $M_{0,0}$；`thread_{0,0}` 和 `thread_{1,0}` 都要重复读取 $N_{1,0}$。对于 $N \times N$ 矩阵，这种重复读取会被放大 $N$ 倍！

---

### Slide 41：分块策略——在共享内存中存储并复用数据

![Slide 41](/assets/slides/lec05/slide-41.jpg)

将大矩阵切分为若干个尺寸较小的**分块（Tiles）**，并按"阶段（Phases）"把分块载入 SM 内部的共享内存（SHM）：

1. **阶段 1**：线程块协作将子块 $M_{0,0}$ 和 $N_{0,0}$ 从全局显存**合并读取**并写入 Shared Memory；
2. **阶段 2**：块内线程在极快的 Shared Memory 上完成该分块对部分和 $P$ 的乘加计算；
3. **阶段 3**：推进到下一个沿 $K$ 维度的子块，载入 $M_{0,1}$（或如图所示下一阶段块）与 $N_{2,0}$ 到 SHM 继续累加；
4. 如此循环直至累加完整个内积维度。

**两大核心收益**：
1. 原本需要反复前往全局显存的重复读取，现在全部转化为访问高速片上 **Shared Memory**；
2. 线程块在协作搬运 Tile 数据时可以自由重排线程映射，确保对全局显存的读取完全满足**合并访存**。

---

### Slide 42：分块的数学收益推导

![Slide 42](/assets/slides/lec05/slide-42.jpg)

考虑两个 $N \times N$ 方阵相乘 $C = A \cdot B$，假设采用大小为 $T \times T$ 的正方形 Tile：

- **非分块（Non-tiled）矩阵乘**：输出矩阵有 $N^2$ 个元素，每个元素需要读入一行 $N$ 个 $A$ 元素和一列 $N$ 个 $B$ 元素，因此**每个输入元素都要从全局显存被重复读取 $N$ 次**（总访存量 $2N^3$）；
- **分块（Tiled）矩阵乘**：在共享内存的保护下，每个输入元素只需从全局显存被读取 **$\frac{N}{T}$ 次**（因为外层循环每切换一个 $T \times T$ 输出块组，输入块仅加载 1 次，块内复用 $T$ 次！）；
- **加速效果**：**全局显存访问总量直接下降了 $T$ 倍！** 算术强度从受限的 $O(1)$ 直接提升为 $O(T)$，从而轻易越过 Roofline 脊点。

---

### Slide 43：分块的现实复杂性 1——分块量化（Tile Quantization）

![Slide 43](/assets/slides/lec05/slide-43.jpg)

现实中的矩阵尺寸并不总是能被分块大小整除，这会导致严重的利用率损失（引自 NVIDIA 深度学习矩阵乘法性能指南）：

- 图中展示使用 $128 \times 128$ 的线程块分块（Thread Block Tiles）：
  - **(a) 最佳情形（$256 \times 256$）**：维度恰好被 $128$ 整除，启动 $2 \times 2 = 4$ 个线程块，利用率 $100\%$；
  - **(b) 恶劣情形（$256 \times 257$）**：列数仅仅多出 1 列，迫使调度器启动 $2 \times 3 = 6$ 个线程块，其中多出来的 2 个线程块几乎把绝大部分计算资源浪费在无用填充边缘上！
- **制约 Tile 尺寸选择的三要素**：
  1. 必须能支持**合并访存（Coalesced memory access）**；
  2. 受限于 SM 内有限的 **Shared Memory 容量**；
  3. 需要尽可能满足**矩阵维度的整除性（Divisibility）**。

---

### Slide 44：分块的现实复杂性 2——内存对齐（Memory Alignment）

![Slide 44](/assets/slides/lec05/slide-44.jpg)

由于 DRAM 总是以突发段（Burst Sections / 缓存行）为单位传输数据，**分块能否高效读取还取决于矩阵行宽是否与突发边界对齐**：

- **对齐布局（Aligned Layout）**：如果矩阵每行长度是突发段/对齐颗粒度的整数倍，那么切出的 Tile 刚好完整覆盖整齐的突发段（*"One Nice Tile :)"*），零浪费；
- **非对齐布局（Unaligned Layout）**：如果行宽未对齐，Tile 的边界就会撕裂多个突发段（*"Two Bad Tiles :("*），不仅无法实现完美合并访存，硬件还被迫额外搬运跨界突发段里的无关字节；
- **工程对策**：如果矩阵维度无法对齐，往往需要在底层做**填充（Padding）**！

---

### Slide 45：综合案例——揭开一个著名的"矩阵神秘加速"现象

![Slide 45](/assets/slides/lec05/slide-45.jpg)

2023 年 2 月，Andrej Karpathy 在开发 `nanoGPT` 时发布了一条广为流传的推文：
> *"到目前为止，对 nanoGPT 最戏剧性的加速优化（约 $\sim 25\%$ 提速），仅仅是把词表大小（vocab size）从 `50257` 增加到 `50304`（最接近的 64 的倍数）。这虽然增加了无用的计算维度，却让内核走上了占用率高得多的另一条执行路径。务必小心你的 2 的幂次倍数。"*

**为什么矩阵变大了，算得反而更快了？**

---

### Slide 46：重温方阵乘法实测曲线之谜

![Slide 46](/assets/slides/lec05/slide-46.jpg)

回到开篇的方阵乘法实测图（引自 `thonking.ai/p/what-shapes-do-matrix-multiplications`），利用 Part 2 已经学到的知识，我们可以把图中的三大特征拆解得一清二楚：
1. **粉色箭头（Compute Intensity）**：小尺寸区间由内存带宽向计算上限过渡；
2. **黄色双向箭头（Tiling!）**：为什么存在多条平行的性能带？
3. **绿色圆圈（Wave Quantization）**：为什么每条带内部会出现周期性的锯齿跳水？

---

### Slide 47：揭秘第一部分——分块与对齐（Tiling & Alignment）

![Slide 47](/assets/slides/lec05/slide-47.jpg)

左图将不同矩阵尺寸 $N$ 按照**能否被 $K \in \{2, 8, 16, 32\}$ 整除**进行了着色标注：
- 蓝色底线（$K=2$ 仅能被 2 整除或奇数）：只能落入最慢、未对齐的通用回退路径（$<100\text{ TF/s}$）；
- 橙色带（$K=8$）：性能抬升至 $100\text{–}150\text{ TF/s}$ 区间；
- 绿色带（$K=16$）：跃升至 $180\text{–}240\text{ TF/s}$；
- 紫色顶部点阵（$K=32$）：完整满足对齐与向量化指令（如 `128-bit` / Tensor Core 对齐要求），得以跑出最高的 $>250\text{ TF/s}$ 性能！

右图直观呼应了这背后的物理原因：只有对齐的尺寸才能触发 *"One Nice Tile"*，避免 *"Two Bad Tiles"* 引起的缓存行分裂与回退核函数（如 `nanoGPT` 中把 `50257` 补齐到 `50304` 使其成为 64 的倍数，正是跨过了 Tensor Core 最优对齐门槛）。

---

### Slide 48：揭秘第二部分——波次量化（Wave Quantization）

![Slide 48](/assets/slides/lec05/slide-48.jpg)

为什么同一条曲线每隔固定区间就会发生一次性能断崖下跌（例如图中恰好发生在矩阵大小从 `1792` 变为 `1793` 的瞬间）？

**定量计算（以配备 108 个 SM 的 A100 为例，选用 $256 \times 128$ 的输出 Tile）**：
- 当矩阵大小为 **$1792 \times 1792$** 时，切分出的 Tile 总数为：

$$\frac{1792}{256} \times \frac{1792}{128} = 7 \times 14 = 98\text{ tiles}$$

  由于 $98 \le 108$，A100 的 108 个 SM 可以在 **1 个执行波次（1 Wave）** 内同时装下并算完所有 98 个 Tile；
- 当矩阵大小仅仅增加 1 变成 **$1793 \times 1793$** 时，Tile 总数骤增至：

$$\lceil 1793/256 \rceil \times \lceil 1793/128 \rceil = 8 \times 15 = 120\text{ tiles}$$

  由于 $120 > 108$，A100 无法在 1 个波次内执行完所有 120 个分块！前 108 个分块占用第一波次，剩下的 **12 个分块被迫开启第二个完整波次**（期间 96 个 SM 处于完全闲置状态！），导致整体耗时瞬间接近翻倍、吞吐腰斩。

---

### Slide 49：Part 2 小结——GPU 性能优化三大纲领

![Slide 49](/assets/slides/lec05/slide-49.jpg)

让深度学习负载在 GPU 上高速运行的全部秘诀，可浓缩为三大原则：

1. **减少显存访问次数**：**合并访存（Coalescing）** + **算子融合（Fusion）**；
2. **将数据保留在片上共享内存**：**分块（Tiling）**；
3. **以计算或可控精度换取访存带宽**：**量化（Quantization）** + **重计算（Recomputation）**。

---

## Part 3：融会贯通——解剖 FlashAttention（Slide 50–55）

### Slide 50：Part 3 引言——FlashAttention 如何加速注意力计算？

![Slide 50](/assets/slides/lec05/slide-50.jpg)

FlashAttention（Dao et al.）对注意力机制实现了数倍端到端加速，其数据对比令人震撼（GPT-2 注意力实测）：

| 指标 | 标准 PyTorch Attention | FlashAttention |
| --- | --- | --- |
| 总计算量（GFLOPs） | $66.6$ | **$75.2$（反而略高！）** |
| HBM 显存读写量（GB） | $40.3$ | **$4.4$（暴降近 $10\times$！）** |
| 运行耗时（ms） | $41.7$ | **$7.3$（提速 $5.7\times$！）** |

- 左图柱状图：PyTorch 实现中 `Matmul` 本身耗时很少，绝大部分时间消耗在 `Mask`、`Softmax`、`Dropout` 多次读写 HBM 上；FlashAttention 将它们融合为单一 Fused Kernel；
- 右图（Block Size 影响）：随着片上 SRAM 分块尺寸从 64 增至 256/512，HBM 访问量持续下降，前向耗时随之下探并趋稳；
- **论文原话揭示核心技术**：*"We apply two established techniques (**tiling**, **recomputation**) to overcome the technical challenge of computing exact attention in sub-quadratic HBM accesses."*——**分块 + 重计算，以略微增加 FLOPs 为代价，换取 HBM 访存的量级骤降！**

---

### Slide 51：回顾标准注意力计算流程

![Slide 51](/assets/slides/lec05/slide-51.jpg)

标准自注意力计算可看作 **夹杂着 Softmax 的 3 步核心张量投影与乘积**：

1. 计算 $Q = X W_Q$、$K = X W_K$、$V = X W_V$（图中简写为 $XQ$、$K^\top X^\top$、$XV$）；
2. 计算注意力得分矩阵 $S = QK^\top \in \mathbb{R}^{n \times n}$（若是多头则为多组 $n \times n$ 矩阵）；
3. 对得分矩阵做行级 $\text{softmax}(S)$ 并与 $V$ 相乘得到输出 $O \in \mathbb{R}^{n \times d}$。

**性能死穴**：传统实现必须将维度为 $n \times n$ 的庞大中间矩阵 $S$ 和概率矩阵 $P = \text{softmax}(S)$ 完整**物化（Materialize）在 HBM 显存中**，造成 $\Theta(n^2)$ 级别的 HBM 读写风暴。

---

### Slide 52：FlashAttention 分块第一步——对 QKV 矩阵乘进行分块

![Slide 52](/assets/slides/lec05/slide-52.jpg)

左图展示了标准 GPU 机器的三级存储金字塔（A100 规格）：
- **GPU 片上 SRAM**：$19\text{ TB/s}$ 带宽，容量仅 $20\text{ MB}$；
- **GPU 片外 HBM**：$1.5\text{ TB/s}$ 带宽，容量 $40\text{ GB}$；
- **主机端主存（CPU DRAM）**：$12.8\text{ GB/s}$ 带宽，容量 $>1\text{ TB}$。

右图是 FlashAttention 论文 Figure 1：外层循环遍历 $K^\top, V$ 的分块并载入 SRAM，内层循环遍历 $Q$ 的分块并载入 SRAM（注：FlashAttention-2 调换了内外层循环顺序以进一步减少对输出 $O$ 的 HBM 读写），整个 $QK^\top$ 与 $\text{softmax}(\cdot)V$ 的计算块都在高速 **SRAM** 上完成，最终只把结果写回 HBM。

**关键难点**：矩阵乘法的分块很容易理解（因为加法具有结合律），**但夹在中间的 Softmax 需要整行的全局最大值与全局求和归一化，怎么分块计算？**

---

### Slide 53：FlashAttention 分块第二步——增量式（在线）Softmax

![Slide 53](/assets/slides/lec05/slide-53.jpg)

这一关键数学突破来自 Milakov & Gimelshein (2018) 的 **Online Softmax（在线归一化计算）**：

- **传统安全 Softmax（Normal / Safe Softmax, Algorithm 2）**：为了防止 $\exp(x_i)$ 数值溢出，需要先减去整行最大值 $m_V = \max_{k=1}^V x_k$，因此必须对整行进行 **3 遍遍历（3-pass）**：
  1. 第 1 遍扫描整行求全局最大值 $m_V$；
  2. 第 2 遍扫描整行累加归一化分母 $d_V = \sum_{j=1}^V e^{x_j - m_V}$；
  3. 第 3 遍扫描整行输出 $y_i = \frac{e^{x_i - m_V}}{d_V}$。
- **在线 Softmax（Online Softmax, Algorithm 3）**：通过**动态追踪当前所见局部最大值，并利用指数缩并求和（Telescoping sum / Rescaling）消除依赖**，将第 1、2 遍合并为单遍流式更新：
  - 初始化 $m_0 \gets -\infty, \; d_0 \gets 0$；
  - 遍历分块或元素 $j = 1 \dots V$：
    $$m_j \gets \max(m_{j-1}, x_j)$$
    $$d_j \gets d_{j-1} \cdot e^{m_{j-1} - m_j} + e^{x_j - m_j}$$
- 当新来的数据块刷新了最大值 $m_j > m_{j-1}$ 时，只需给历史累积和 $d_{j-1}$ 乘上修正系数 $e^{m_{j-1} - m_j}$ 即可保证数学上**完全精确等价**——这使得 Softmax 可以彻底做到**逐块（Tile-by-tile）独立计算**！

---

### Slide 54：融会贯通——FlashAttention 前向传播全流程

![Slide 54](/assets/slides/lec05/slide-54.jpg)

将前两部分的所有硬件技巧整合到一起，便构成了 **FlashAttention（Dao et al., 2022/2023）的前向计算流程**：

图中蓝色虚线框代表存储在慢速 **HBM** 中的张量（仅 $Q, K, V$ 和最终 $O$），橙色虚线框代表完全在片上 **SRAM** 中计算、**绝不物化回 HBM** 的中间结果：

1. **按块计算内积得分（Tiling）**：在 SRAM 内将 $Q$ 块与 $K^{(1)}, K^{(2)}$ 块相乘得到局部得分 $S^{(1)} = Q(K^{(1)})^\top$ 与 $S^{(2)} = Q(K^{(2)})^\top$；
2. **融合指数算子（Operator Fusion）**：直接在 SRAM 寄存器内对局部得分执行减去局部最大值后的 $\exp$ 运算，得到未归一化权重 $A^{(1)} = \exp(S^{(1)})$（含局部最大值偏移）并累加局部和 $l^{(1)}$；
3. **基于在线缩并求和的逐块输出重缩放（Online Softmax + Output Rescaling）**：
   - 算完第 1 块 $V^{(1)}$ 时，暂定输出 $O^{(1)} = \frac{A^{(1)}}{l^{(1)}} \cdot V^{(1)}$；
   - 算完第 2 块 $V^{(2)}$ 并更新分母 $l^{(2)} = l^{(1)}\text{（经最大值修正）} + \sum_i \exp(S^{(2)})_i$ 后，直接对旧输出进行重缩放并与新块累加：
     $$O^{(2)} = \frac{l^{(1)}}{l^{(2)}} O^{(1)} + \frac{A^{(2)}}{l^{(2)}} \cdot V^{(2)}$$
     （若最大值发生更新，同时在分子乘以对应的 $e^{m^{(1)} - m^{(2)}}$ 校正项）。
- **反向传播提示**：虽然本讲未展开反向传播推导，但 FlashAttention 在反向传播中直接丢弃了巨大的 $N \times N$ 矩阵 $S$ 与 $P$，仅在 HBM 中保存长度仅为 $N$ 的逐行统计量 $(m, l)$，并在反向核函数内**在片上 SRAM 中逐块重计算（Recomputation）** $S_{ij}$ 与 $P_{ij}$，彻底消除了注意力层的二次显存瓶颈。

---

### Slide 55：全讲总结

![Slide 55](/assets/slides/lec05/slide-55.jpg)

1. **硬件驱动规模，底层决定上限**：算力支撑大模型缩放，而硬件底层细节决定了哪些算法能够真正扩展、哪些会在内存墙前停滞；
2. **以"矩阵乘 + 数据搬运"为核心思维**：当前基于 GPU（及 TPU）的算力体系强烈要求开发者围绕 **Tensor Core 矩阵乘密度** 与 **最小化数据移动** 来设计算法；
3. **系统级硬件直觉铸就极致性能**：从第一性原理出发，结合**合并访存（Coalescing）**、**分块（Tiling）** 与 **算子融合（Fusion）**，就能写出比肩甚至超越原生库（如 FlashAttention）的高性能系统代码。
