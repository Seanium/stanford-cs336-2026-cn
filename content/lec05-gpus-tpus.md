本讲系统剖析 GPU 与 TPU 的底层硬件架构、屋顶线（Roofline）性能模型以及 FlashAttention 的访存优化原理。全文严格对应 Stanford CS336（2026 春季）Lecture 5 全部 55 页讲义，依次拆解 GPU 执行与存储层次、六大性能优化法则（控制流发散、低精度与 MXFP8/MXFP4、算子融合、激活重计算、合并访存、分块与波次量化）以及 FlashAttention 的完整前向设计。

---

## 开篇与课程目标（Slide 01–04）

### Slide 01 · Lecture 5：GPUs

![Slide 01：Lecture 5 GPUs 封面](/assets/slides/lec05/slide-01.jpg)

- **课程编号**：CS336
- **讲次与主题**：Lecture 5 — GPUs（图形处理器体系结构与高性能计算）
- **主讲人**：Tatsu H（Tatsunori Hashimoto）

---

### Slide 02 · 课程大纲与核心目标

![Slide 02：课程大纲与核心目标](/assets/slides/lec05/slide-02.jpg)

**核心目标**：消除 CUDA 与 GPU 的神秘感（Make CUDA and GPUs less magic）。

本页通过左右两张对照图概括本讲要解决的两大核心问题：

1. **理解 GPU 何时会变慢**（Understand when GPUs get slow，左图引自 [thonking.ai](https://www.thonking.ai/p/what-shapes-do-matrix-multiplications)）：
   - 纵轴为实测算力吞吐（$\text{TF/s}$），横轴为方阵乘法维度（$0$ 至 $4096$，网格间隔为 $128$）。
   - 图中手写标注了支配 GPU 矩阵乘法性能的三大现象：
     - **计算强度**（Compute Intensity，粉色上升箭头）：矩阵维度较小时受显存带宽限制，随维度增大吞吐快速爬坡；
     - **分块效应**（Tiling!，黄色双向箭头）：吞吐曲线分裂为多条离散水平分层，取决于矩阵维度是否对齐分块边界；
     - **波次量化**（Wave Quantization，绿色圆圈）：局部呈现规律的锯齿状周期跃降。
2. **理解如何设计高速算法**（Understand how to make fast algorithms，右图引自 Dao et al., *FlashAttention*）：
   - 左侧示意图展示 FlashAttention 的双层循环与片上计算流：外循环（Outer Loop）遍历 $K^\top \in \mathbb{R}^{d \times N}$ 与 $V \in \mathbb{R}^{N \times d}$ 的分块并复制至片上 SRAM，内循环（Inner Loop）遍历 $Q \in \mathbb{R}^{N \times d}$ 的分块，在 SRAM 中直接完成局部计算（Compute Block on SRAM），仅将最终结果 $\operatorname{sm}(QK^\top)V \in \mathbb{R}^{N \times d}$ 写回 HBM。
   - 右侧柱状图对比 GPT-2 注意力机制（Attention on GPT-2）耗时（单位：$\text{ms}$）：标准 PyTorch 实现依次执行 Matmul、Mask、Softmax、Dropout、Matmul，总耗时约 $17\text{ ms}$；FlashAttention 通过单一**融合核函数**（Fused Kernel）将总耗时压缩至约 $2\text{ ms}$。

---

### Slide 03 · 致谢与核心参考资料

![Slide 03：致谢与核心参考资料](/assets/slides/lec05/slide-03.jpg)

在正式开始之前，本讲内容很大程度上归功于以下几份重要资料：

- **Horace He 的博客**（Horace He's blog）：图中展示其博客 *Thonk From First Principles*（“从第一性原理剖析机器学习系统，力求比 ChatGPT 总结更深入”）。
- **CUDA Mode 社区**（CUDA Mode group）：图中展示其 YouTube 频道与开源研读社区（`github.com/cuda-mode`、`discord.gg/cudamode`）。
- **TPU（如今亦涵盖 GPU）扩展指南专著**（TPU (and now GPU) book (!!)）：图中展示 Google DeepMind 团队（Jacob Austin、Sholto Douglas、Roy Frostig、Anselm Levskaya、Charlie Chen、Sharad Vikram、Federico Lebron、Peter Choy、Vinay Ramasesh、Albert Webson、Reiner Pope 等，2025 年 2 月 4 日发布）编著的在线书 *How to Scale Your Model: A Systems View of LLMs on TPUs*，旨在揭开大规模训练与推理系统的“炼丹”面纱。
- **其他参考来源**：`https://nichijou.co/`、`https://jonathan-hui.medium.com/`。

---

### Slide 04 · 本讲内容组织

![Slide 04：本讲三大组成部分](/assets/slides/lec05/slide-04.jpg)

今日课程分为三个部分：

- **Part 1**：深入 GPU 内部——工作原理与核心硬件组件（GPUs in depth – how they work and important parts）
- **Part 2**：理解 GPU 性能（Understanding GPU performance）
- **Part 3**：融会贯通——深度拆解 FlashAttention（Putting it together – unpacking FlashAttention）

---

## Part 1：深入 GPU 与 TPU 硬件微架构（Slide 05–19）

### Slide 05 · 背景铺垫：算力带来可预测的性能提升

![Slide 05：算力与语言模型性能的幂律缩放](/assets/slides/lec05/slide-05.jpg)

在语言模型训练中，投入更多计算量往往能够带来高度可预测的性能收益（Often times, compute leads to predictable performance gains for language models）。

- **图示解析**（引自 Kaplan et al., *Neural Scaling Laws*）：
  - 横轴为训练计算量 Compute（单位：$\text{PetaFLOP/s-days}$，对数刻度 $10^{-6}$ 至 $10^4$），纵轴为验证集损失 Validation Loss（$1.5$ 至 $6$），右侧色条表示模型参数量 Parameters（从深紫 $10^5$ 到亮黄 $10^{11}$）。
  - 所有不同规模模型的训练曲线共同勾勒出一条清晰的幂律下包络线：
    $$L = 2.57 \cdot C^{-0.048}$$
- **核心结论**：单靠更快的硬件、更高的硬件利用率以及更好的并行化策略，本身就足以持续推动语言模型进步（至少目前如此）。

---

### Slide 06 · 算力缩放的由来：早期的登纳德缩放定律

![Slide 06：42年处理器演进数据与登纳德缩放终结](/assets/slides/lec05/slide-06.jpg)

我们如何获得持续的算力增长？早期依赖的是**登纳德缩放定律**（Dennard scaling）。

- **图示解析**（*42 Years of Processor Data*，Hennessy 与 Patterson 2018 年图灵奖演讲叠加在 M. Horowitz 等人与 Karl Rupp 整理的 1970–2020 年微处理器数据之上）：
  - 五条对数坐标趋势线分别追踪：**晶体管数**（Transistors，千个，橙色三角）、**单线程性能**（Single-Thread Performance，$\text{SpecINT} \times 10^3$，蓝色圆点）、**主频**（Frequency，$\text{MHz}$，绿色方块）、**典型功耗**（Typical Power，$\text{Watts}$，红色倒三角）与**逻辑核心数**（Number of Logical Cores，黑色菱形）。
  - 历史演进阶段划分为 CISC、RISC 与 Multi-core，图中标出了关键里程碑：摩尔定律（Moore's Law）、F. Brooks 的“没有银弹”（No Silver Bullet）、首次可重构浪潮（First Reconfigurable Wave）、Herb Sutter 2005 年宣告“免费午餐结束了”（Free Lunch is Over）、**登纳德缩放终结**（End of Dennard Scaling）、**阿姆达尔定律**（Amdahl's Law）限制以及 Hennessy 与 Patterson 提出的体系结构“新黄金时代”（A New Golden Age）。
  - 2005 年后，单核主频停滞在数千 $\text{MHz}$ 平台，功耗封顶在百瓦级，单线程性能增长明显趋缓，芯片转向堆叠多核。
- **核心问题**：1980–2000 年代的传统缩放方式（登纳德缩放）已经枯竭，我们该如何满足大语言模型永无止境的算力胃口？

---

### Slide 07 · 并行缩放持续演进：GPU 十年千倍跃迁

![Slide 07：GPU单芯片十年千倍推理性能跃迁](/assets/slides/lec05/slide-07.jpg)

基于 GPU 的并行缩放仍在高速演进，在过去 10 年间实现了超过 **1000 倍** 的算力提升（Parallel scaling with GPUs has scaled > 1000x in 10 years）。

- **图示解析**（引自 NVIDIA 首席科学家 Bill Dally 的 HotChips 主题演讲，*Single-Chip Inference Performance - 1000X in 10 years*）：
  - **右侧折线图**（横轴为年份 2012–2023，纵轴为 $\text{Int8 TOPS}$）：
    - `K20X`（Scalar FP32）：$3.94$
    - `M40`：$6.84$
    - `P100`（FP16 / DP4A）：$21.20$
    - `V100`（HMMA Tensor Cores）：$125.00$
    - `Q8000`（IMMA Int8 Tensor Cores）：$261.00$
    - `A100`（Structured Sparsity）：$1248.00$
    - `H100`（FP8 Transformer Engine）：$4000.00$
  - **左侧增益来源拆解**（Gains from）：
    1. **数值表示**（Number Representation）：FP32、FP16、Int8 及 TF32、BF16，贡献约 **$\sim 16\times$**；
    2. **复杂指令**（Complex Instructions）：DP4、HMMA、IMMA 等矩阵/点积指令，贡献约 **$\sim 12.5\times$**；
    3. **半导体工艺**（Process）：$28\text{ nm} \to 16\text{ nm} \to 7\text{ nm} \to 5\text{ nm}$，仅贡献约 **$\sim 2.5\times$**；
    4. **稀疏化**（Sparsity）：贡献约 **$\sim 2\times$**；
    5. 结合模型效率提升，整体增益超过 $1000\times$。
- **核心论断**：*没有 GPU 的规模化演进，就没有大语言模型的规模化演进*（There is no LLM scaling without GPU scaling）。

---

### Slide 08 · GPU 与 CPU 的根本架构差异

![Slide 08：CPU与GPU芯片面积分配及线程调度对比](/assets/slides/lec05/slide-08.jpg)

CPU 针对少量高速线程进行优化，而 GPU 针对海量并发线程进行优化（CPUs optimize for a few, fast threads while GPUs optimize for many many threads）。

- **芯片晶体管面积对比**（左图）：
  - **CPU**：大面积的**控制单元**（Control）与**缓存**（Cache），配少量大型**算术逻辑单元**（ALU）与外部 DRAM。
  - **GPU**：大量微小计算单元（ALU）密集排布，每排仅配极简的控制逻辑与小缓存，对分支预测、复杂控制与大缓存的支持大幅缩减（Many tiny compute units (ALUs). Much less support for branching (control, cache)）。
- **执行延迟与吞吐对比**（右图，图例：绿色 `Processing` 执行计算、白色 `Waiting for data` 等待数据、棕色 `Ready to be processed` 就绪等待调度）：
  - **CPU 核心——低延迟处理器**（Low Latency Processor）：针对延迟优化，力求每个线程（$T_1, T_2, T_3, T_4$）尽快独立执行完毕。
  - **GPU——高吞吐处理器**（High Throughput Processor）：针对总吞吐量（单位时间处理的总数据量）优化。当线程 $T_1$ 等待显存数据时，硬件立刻切走执行 $T_2, T_3, T_4$ 等已就绪线程，以海量并发隐藏访存延迟。
- **参考来源**：[CUDA Refresher: Reviewing the Origins of GPU Computing](https://developer.nvidia.com/blog/cuda-refresher-reviewing-the-origins-of-gpu-computing/)。

---

### Slide 09 · GPU 硬件剖析：执行单元

![Slide 09：GA100流式多处理器SM与全芯片执行单元剖析](/assets/slides/lec05/slide-09.jpg)

本页以 NVIDIA GA100 架构图为例，展示 GPU 执行单元的两级层级结构：

- **右图（GA100 完整 GPU，含 128 个 SM）**：GPU 内部包含大量**流式多处理器**（SM，Streaming Multiprocessors），每个 SM 能够独立执行**线程块**（blocks / jobs）；芯片中部蓝色区域为共享的 L2 缓存，顶部为 PCIe 4.0 主机接口，底部为 NVLink 接口，左右两侧为 HBM2 显存控制器。
- **左图（单个 SM 内部放大结构）**：每个 SM 划分为 4 个处理子分区（Sub-partition），每个子分区包含 L0 指令缓存、Warp 调度器（Warp Scheduler，32 线程/周期）、分派单元（Dispatch Unit）、寄存器文件（Register File，$16{,}384 \times 32\text{-bit}$）、大量 INT32/FP32/FP64 计算核心（SP，Streaming Processors）、一个 Tensor Core、多个加载/存储单元（LD/ST）与特殊函数单元（SFU）；底部共享 $192\text{ KB}$ 的 L1 数据缓存/共享内存与纹理单元（Tex）。
- **核心总结**：
  - GPU 拥有大量**流式多处理器**（SM），相互独立地执行**线程块**（blocks / jobs）。
  - 每个 SM 内部进一步包含大量**流式处理器**（SP，Streaming Processor），能够并行执行**线程**（threads）。

---

### Slide 10 · GPU 硬件剖析：存储层次

![Slide 10：GPU存储层次延迟表与GA100芯片晶圆实拍标注](/assets/slides/lec05/slide-10.jpg)

**核心原则**：存储器距离 SM 越近，速度就越快——L1 缓存与共享内存位于 SM **内部**，L2 缓存在芯片晶圆上（on die），而全局显存（Global memory）则是紧邻 GPU 芯片的独立存储颗粒。

- **左上表格（Table IV：各存储层次访存延迟，单位：时钟周期 CPI）**：

| 存储类型（Memory type） | 延迟周期（CPI / cycles） |
| :--- | :---: |
| 全局内存（Global memory） | 290 |
| L2 缓存（L2 cache） | 200 |
| L1 缓存（L1 cache） | 33 |
| 共享内存（Shared Memory, ld/st） | 23 / 19 |

- **左下插图**：加速卡硬件实物剖面标注，展示 GPU 芯片居中，显存颗粒（VRAM）紧贴 GPU 芯片旁布局，周围分布供电模块（VRM）、DPU、互联接口、网络接口与主板接口。
- **右图（NVIDIA GA100 7nm TSMC 晶圆实拍与 Locuza 2021 年 6 月标注）**：
  - 完整配置：`8x GPC`、`64x TPC`、`128x SM`、`8192 FP32 Units`、`4096 FP64 Units`、`48MB L2 Cache`（由中央左右两个 $24\text{ MiB}$ L2 分区组成，每侧含 $24 \times 0.5\text{ MiB} = 12\text{ MiB}$ 上下块）、`6144-Bit HBM2(e)`（位于芯片上下边缘的 HBM2(e) PHY 与 $3 \times 512\text{-Bit}$ 显存控制器）；晶圆面积含切割道为 $836.66\text{ mm}^2$（不含切割道约 $826\text{ mm}^2$）。
- **底部要点**：SRAM（共享内存/缓存）的单位面积成本比 DRAM（全局显存）昂贵得多（约 **100 倍**），但速度也快了约 **8 倍**（按延迟更是快一个数量级）。

---

### Slide 11 · GPU 的执行模型

![Slide 11：CUDA线程、线程块与Warp执行模型示意图](/assets/slides/lec05/slide-11.jpg)

GPU 的执行模型中有三个核心角色（There are 3 important players in the execution model）：

- **线程**（Threads）：实际并行干活的最小单元——所有线程执行相同的指令，但处理不同的输入数据，即**单指令多线程**（SIMT）。
- **线程块**（Blocks）：由一组线程构成的集合。每个线程块被分派到某一个 SM 上运行，并独占该块专属的共享内存（Shared Memory）。
- **线程束**（Warp）：线程始终以 32 个连续编号的线程为一组，构成一个 Warp 同步调度执行。

**上方图示流程解析**：

1. 左侧蓝框表示一个 CUDA 程序（配置为每块 256 个线程，共 `Block 0` 至 `Block 4095`），调度器将各个线程块分派（assign to an SM）到芯片上的不同 SM；
2. 中间黄框展示单个 `Block i` 被划分为 8 个 Warp（`Warp 0` 至 `Warp 7`，每个 Warp 含 32 个线程）；
3. 右侧展示单个 SM 内的 4 个 Warp 调度器（`Warp Scheduler 0` 至 `3`）：当 `Warp 1` 就绪（ready）时，由 `Warp Scheduler 0` 将其第 10 条指令发射到下方的 INT32/FP32 执行单元阵列表上并行执行。

---

### Slide 12 · GPU 的存储模型

![Slide 12：CUDA设备端与主机端存储模型层级图](/assets/slides/lec05/slide-12.jpg)

每个线程都可以访问自己的私有寄存器，以及所在线程块内部的共享内存；而**需要跨线程块传递的信息，则必须通过全局内存进行读写，速度极慢**（Information that goes across blocks need to be read/written to global memory (slow)）。

**图示内容完整译文**：

- **设备端代码**（Device code）可以：
  - 读写每线程私有的**寄存器**（R/W per-thread registers）
  - 读写每线程私有的**局部内存**（R/W per-thread local memory）
  - 读写每线程块共享的**共享内存**（R/W per-block shared memory）
  - 读写整个网格共享的**全局内存**（R/W per-grid global memory）
  - 只读整个网格共享的**常量内存**（Read only per-grid constant memory）
- **主机端代码**（Host code）可以：
  - 在主机（Host）与设备端网格的全局内存、常量内存之间传输数据（Transfer data to/from per grid global and constant memories）。
- **右侧结构图**：一个网格（Grid）内包含多个线程块（如 `Block (0, 0)`、`Block (0, 1)`）；块内线程（如 `Thread (0, 0)`、`Thread (1, 0)`）各自拥有独立寄存器，共同读写本块的 `Shared Memory`，并均可访问底部的 `Global Memory` 与 `Constant Memory`。

---

### Slide 13 · 延伸对比：Google TPU 架构概览

![Slide 13：TPU TensorCore抽象布局与GPU架构共性差异](/assets/slides/lec05/slide-13.jpg)

从高层架构来看，GPU、TPU 以及众多其他 AI 加速器本质上是相似的（GPUs, TPUs, and many other accelerators are at a high level, similar）。

- **图示解析**（*Abstract layout of a TPU TensorCore*）：
  - **标量单元**（Scalar Unit）：类似精简 CPU，负责向 VPU 和 MXU 派发指令，连接标量内存（Smem）。
  - **向量处理单元**（VPU，Vector Unit）：执行逐元素运算（例如激活函数），并负责将数据送入 MXU；直连片上**向量内存**（Vmem，Vector Memory）。
  - **矩阵乘法单元**（MXU，Matrix Multiply Unit）：专门执行大规模矩阵乘法，是整颗芯片 FLOP/s 算力的核心引擎。
  - **高带宽显存**（HBM，High Bandwidth Memory）：存放模型权重、激活值、优化器状态及新批次数据等；Vmem 与 HBM 之间的红箭头标示 **HBM 带宽**，决定了数据进出计算单元的速率上限。
- **右侧对比注解**：GPU 拥有**更多数量**的 SM，而 TPU 拥有**更少数量**的 Tensor Core（TC），但两者具备相近的总体矩阵乘法算力。
- **核心共同结构**（Core structure）：轻量级控制单元 + 极快（且庞大）的矩阵乘法单元 + 高速片上与片外存储。
- **主要差异**（Differences）：
  1. 加速器之间的互联组网方式不同（将在并行计算一讲中详述）；
  2. TPU 没有 Warp 概念，仅以粗粒度向量/矩阵块运作——这带来了矩阵乘法与非矩阵乘法算子之间的工程权衡。

---

### Slide 14 · 延伸对比：GPU 与 TPU 硬件规格对照

![Slide 14：GPU与TPU概念映射表及H100与TPU v5p数量对比](/assets/slides/lec05/slide-14.jpg)

本页引用自 [How to Scale Your Model: GPUs](https://jax-ml.github.io/scaling-book/gpus/)，用两张表格给出 GPU（NVIDIA H100）与 TPU（Google TPU v5p）的精确组件映射与规模对照：

**表 1：GPU 与 TPU 架构概念一一映射**

| GPU 组件 | TPU 组件 | 功能说明（What is it?） |
| :--- | :--- | :--- |
| Streaming Multiprocessor (SM) | Tensor Core | 包含其他计算与存储子单元的核心“计算细胞” |
| Warp Scheduler | VPU | SIMD 向量算术调度/执行单元 |
| CUDA Core | VPU ALU | SIMD 算术逻辑单元 |
| SMEM (L1 Cache) | VMEM | 高速片上缓存/暂存器内存 |
| Tensor Core | MXU | 专用矩阵乘法单元 |
| HBM (aka GMEM) | HBM | 高带宽、大容量的主显存 |

**表 2：NVIDIA H100 与 TPU v5p 硬件规格数量对比**

| GPU 组件 | TPU 组件 | H100 数量/容量 | TPU v5p 数量/容量 |
| :--- | :--- | :---: | :---: |
| SM（流式多处理器） | Tensor Core | 132 | 2 |
| Warp Scheduler | VPU slots | 528 | 8 |
| SMEM（L1 缓存） | VMEM | 32 MB | 128 MB |
| Registers（寄存器） | Vector Registers (VRegs) | 32 MB | 256 kB |
| Tensor Core | MXU | 528 | 8 |

- **核心结论**：尽管物理拆分粒度迥异（H100 是“细粒度多核心 + 大寄存器文件”，TPU v5p 是“极少大核心 + 超大 VMEM 与巨型脉动阵列 MXU”），其**核心结构**依然是统一的——轻量控制、高速大型矩阵乘单元与高速存储层次。

---

### Slide 15 · GPU 模型的三大核心优势

![Slide 15：GPU架构模型的三大核心优势](/assets/slides/lec05/slide-15.jpg)

- **易于扩展高负载任务**：只需在硅片上增加更多 SM 即可平滑扩展算力（Easily scales up hard workloads by adding more SMs）。
- **得益于 SIMT 模型而相对容易编程**（Easy (?) to program due to the SIMT model）：
  - 中间示意图展示了 SIMT（1 条指令驱动多个线程）的硬件实现：顶部一个**指令译码器与 Warp 调度器**（Instruction Decoder and Warp Scheduler）向下方一排绿色 CUDA 核心广播同一条指令，每个核心连接各自的私有寄存器（registers），构成独立线程（thread）。开发者只需编写单线程视角的代码即可映射到成千上万个线程。
- **线程极其轻量，可随时暂停与恢复**（Threads are 'lightweight' and can be stopped and started）：
  - 底部复用高吞吐调度时间轴图：由于每个线程的状态完整驻留在片上寄存器文件中，Warp 之间切换几乎零开销，可充分利用线程等待数据的空窗期保持计算单元满载。

---

### Slide 16 · GPU 作为高速矩阵乘法器的起源

![Slide 16：2001年利用图形硬件加速矩阵乘法的早期论文节选](/assets/slides/lec05/slide-16.jpg)

在 NVIDIA GPU 的早期阶段，硬件仅提供**可编程着色器**（programmable shaders）。研究人员通过“硬核魔改”图形渲染管线来执行矩阵乘法（Early days of NVIDIA GPUs – programmable shaders. Researchers hacked this to do matmuls）。

**图示文献节选译文**（E. Scott Larsen & David McAllister，北卡罗来纳大学教堂山分校，*Fast Matrix Multiplies using Graphics Hardware*）：

- **实现观察与调优细节**（Implementation）：
  - **刷新率**（Refresh Rate）：将显示器刷新率调至最低可带来边际性能提升（约 $10\%$）；
  - **RGBA 打包**（RGBA）：将红、绿、蓝与透明通道设为不同数值，可把 4 个浮点数打包进单个像素中同时计算；
  - **纹理格式**（Texture Format）：在 OpenGL 中将纹理创建与回读格式从 `RGBA` 改为 `ABGR_EXT`，在目标硬件上带来约 $40\%$ 的加速——原因是驱动无需在应用格式与显卡原生格式之间反复重排数据；
  - **全屏模式**（Full Screen）：全屏运行比窗口化运行具备更高性能；
  - 其他多项杂项优化带来不足 $1\%$ 的微弱增益。

---

### Slide 17 · 专用矩阵硬件：Tensor Core 让矩阵乘法快十倍以上

![Slide 17：历代GPU矩阵乘法与非矩阵乘法FLOP/s对比曲线](/assets/slides/lec05/slide-17.jpg)

专用矩阵乘法硬件的出现，使矩阵乘法成为 GPU 上速度极快且地位特殊的运算（New matmul hardware means matmuls are fast and special）。

- **图示解析**（*Matmul vs. non-matmul FLOPS across GPUs*）：
  - 横轴依次为历代 GPU：`K80`、`M80`、`P100`、`V100`、`A100`、`H100`；纵轴为对数刻度的吞吐量（$\text{TFLOP/s}$，从 $10^1$ 到 $10^3$）。
  - 在 `P100` 之前，橙线（`matmul`）与蓝线（`non-matmul`）完全重合，徘徊在 $10\text{ TFLOP/s}$ 附近。
  - 自 `V100` 引入 Tensor Core 起，橙线陡然跃升至超过 $100\text{ TFLOP/s}$，到 `A100` 突破 $300\text{ TFLOP/s}$，到 `H100` 接近 $1000\text{ TFLOP/s}$；同期蓝线（非矩阵乘浮点算力）仅缓慢增长至数十 $\text{TFLOP/s}$。
- **核心结论**：
  - **Tensor Core**（最早引入于 Volta/V 系列与 Turing/T 系列）是专为矩阵乘法打造的硬件电路。
  - **矩阵乘法比其他普通浮点运算快 10 倍以上**（Matmuls are >10x faster than other floating point ops!）。

---

### Slide 18 · 内存墙：算力增速远超显存与互联带宽

![Slide 18：20年间峰值算力、DRAM带宽与互联带宽增长对比](/assets/slides/lec05/slide-18.jpg)

算力（FLOPs）的扩展速度远远超过内存带宽——如何持续给计算单元“喂饱”数据变得极其困难（FLOPs scale faster than memory – it's hard to keep our compute units fed with data!）。

- **图示解析**（*Scaling of Peak hardware FLOPS, and Memory/Interconnect Bandwidth*，1996–2023 年归一化增长倍数，引自 [RISELab: AI and Memory Wall](https://medium.com/riselab/ai-and-memory-wall-2cb4265cb0b8)）：
  - **硬件峰值算力**（HW FLOPS，黑色散点与灰线，标注 `R10000`、`Pentium II Xeon`、`Itanium 2`、`GTX 580`、`K40`、`KNL`、`TPUv3`、`A100`、`TPUv4`、`H100`）：**20 年增长 $60{,}000\times$**（每 2 年增长 $3.0\times$）。
  - **显存带宽**（DRAM BW，绿色散点与绿线，从 `GDDR3`、`GDDR4`、`GDDR5` 到 `HBM`、`HBM2`、`HBM2E`）：**20 年仅增长 $100\times$**（每 2 年增长 $1.6\times$）。
  - **芯片互联带宽**（Interconnect BW，蓝色散点与蓝线，从 `PCIe 1.0a`、`2.0`、`3.0` 到 `NVLink 1.0`、`PCIe 5.0`、`NVLink 4.0`）：**20 年仅增长 $30\times$**（每 2 年增长 $1.4\times$）。

---

### Slide 19 · Part 1 小结：GPU 的本质与工作方式

![Slide 19：Part 1 GPU微架构核心要点回顾](/assets/slides/lec05/slide-19.jpg)

Part 1 的三点核心总结（右侧附对应缩略图：GA100 SM 布局图、算力与带宽剪刀差图、存储延迟表）：

1. **大规模并行**：GPU 本质上是高度并行的机器——将同一套指令施加到成千上万个工作单元上执行（GPUs are massively parallel – same instructions applied across many workers）。
2. **算力增速远超内存**：硬件算力（尤其是矩阵乘法算力）的扩张速度大幅领先于内存带宽（Compute (and esp matmuls) have scaled faster than memory）。
3. **敬畏存储层次**：唯有尊重并顺应片上/片外存储层次结构，算法才能在 GPU 上真正跑得快（We have to respect the memory hierarchy to make things go fast）。

---

## Part 2：GPU 性能模型与加速核心法则（Slide 20–49）

### Slide 20 · Part 2 引言：在 GPU 上加速机器学习负载

![Slide 20：方阵乘法实测FLOP/s曲线展示GPU性能复杂性](/assets/slides/lec05/slide-20.jpg)

**Part 2：让机器学习负载在 GPU 上高速运行**（Making ML workloads fast on a GPU）。

即便对于像方阵乘法这样简单的运算，GPU 上的实际性能表现也异常复杂（Performance on a GPU can be complex, even for something as simple as a square matmul）。图中再次展示了方阵乘法在 $N \in [0, 4096]$ 范围内的实测吞吐曲线（$\text{TF/s}$），引出后续对**计算强度**（Compute Intensity）、**分块**（Tiling!）与**波次量化**（Wave Quantization）三大机制的系统拆解。

---

### Slide 21 · 屋顶线模型与避免内存受限

![Slide 21：CPU与GPU多级存储屋顶线模型示意图](/assets/slides/lec05/slide-21.jpg)

什么决定了机器学习负载的运行速度？答案是**屋顶线模型**（The roofline model）。

- **图示解析**：
  - 横轴为**操作强度 / 算术强度**（Operational Intensity，单位：$\text{flops/byte}$，对数刻度 $0.01$ 至 $1000$），纵轴为**实测吞吐量**（Throughput，单位：$\text{gflops}$，对数刻度 $1$ 至 $>1000$）。
  - 倾斜的屋檐代表不同存储层级的**带宽瓶颈**（由高到低依次为：GPU 寄存器 `GPU registers`、GPU 共享内存 `GPU shared memory`、GPU 主显存 `GPU main memory`、CPU 主内存 `CPU main memory`）；水平的屋顶代表计算单元的**峰值算力上限**（`GPU ALU throughput` 与 `CPU ALU throughput`）。
  - **蓝色菱形**（Dense matrix multiply，稠密矩阵乘法）位于高算术强度区（约 $1000\text{ flops/byte}$），触顶算力天花板，属于**计算受限**（Compute bound）；
  - **蓝色圆点**（Sparse matrix multiply，稀疏矩阵乘法）位于低算术强度区（约 $0.5\text{ flops/byte}$），被压在显存/内存带宽斜坡之下，属于**内存受限**（Memory bound）。
- **本节核心主线**：**我们如何避免陷入内存受限？**（Key to this section: how do we avoid being memory bound?）

---

### Slide 22 · GPU 性能优化的六大核心抓手

![Slide 22：GPU加速六大核心技术清单](/assets/slides/lec05/slide-22.jpg)

如何让 GPU 跑得更快？本讲依次介绍六项关键技术：

1. **控制流发散**（Control divergence，注：并非内存瓶颈，而是 SIMT 执行模型瓶颈）
2. **低精度计算**（Low precision computation）
3. **算子融合**（Operator fusion）
4. **重计算**（Recomputation）
5. **合并访存**（Coalescing memory）
6. **分块计算**（Tiling）

---

### Slide 23 · 控制流发散（非内存瓶颈）

![Slide 23：SIMT架构与Warp内分支发散串行化执行示意](/assets/slides/lec05/slide-23.jpg)

GPU 采用 SIMT 执行模型——同一个 Warp 中的所有线程必须同步执行相同的指令（GPUs operate in a SIMT model – every thread in a warp is executing the same instruction）。

虽然代码里完全可以写条件分支，但受限于执行模型，分支会带来显著的性能开销（Conditionals are fine, but lead to significant overhead from the execution model）。

**底部代码示例**：

```cuda
if (threadIdx.x < 4) {
    A;
    B;
} else {
    X;
    Y;
}
Z;
```

**右侧时间轴解析**：当同一个 Warp 中既有满足 `threadIdx.x < 4` 的线程，又有不满足该条件的线程时，Warp 发生**发散**（diverge）：硬件必须将两个分支**串行执行**——先屏蔽其余线程执行下半组的 `A;`、`B;`（与此同时另一半线程闲置），再切换掩码执行上半组的 `X;`、`Y;`（下半组闲置），最后在 `Z;` 处重新汇合（reconverge），导致有效计算吞吐直接腰斩。

---

### Slide 24 · 技巧 1：低精度计算

![Slide 24：低精度数值表示推动GPU十年算力暴涨](/assets/slides/lec05/slide-24.jpg)

**技巧 1：低精度计算**（Trick 1: Low precision computation）。

核心直觉非常朴素：**只要每个数值占用的比特更少，需要搬运的比特总数也就更少**（If you have fewer bits, you have fewer bits to move）。

图中再次回扣 Bill Dally 的 HotChips 统计图表，突出“数值表示（FP32 $\to$ FP16 / BF16 / Int8 / FP8）”这一项单独贡献了约 $16\times$ 的算力提升，是过去十年单芯片推理吞吐暴增 $1000\times$ 的最大单一推动力。

---

### Slide 25 · 低精度如何改善算术强度

![Slide 25：ReLU算子在FP32与FP16下的访存与算术强度对比](/assets/slides/lec05/slide-25.jpg)

**示例**：对长度为 $n$ 的向量执行逐元素 ReLU 运算，$x = \max(0, x)$。

- **Float 32 情形**：
  - **内存访问**：每个元素 1 次读（$x$）、1 次写（当 $x < 0$ 或写回结果时），FP32 每次访存占 $4\text{ bytes}$，共 $8\text{ bytes}$；
  - **计算操作**：1 次比较运算，记为 $1\text{ FLOP}$；
  - **强度**（原讲义以字节/算力比衡量）：$8\text{ bytes / FLOP}$（等价于算术强度 $0.125\text{ FLOP/byte}$）。
- **Float 16 情形**：
  - **内存访问**：同样为 1 次读、1 次写，FP16 每次访存仅占 $2\text{ bytes}$，共 $4\text{ bytes}$；
  - **计算操作**：1 次比较运算，记为 $1\text{ FLOP}$；
  - **强度**：$4\text{ bytes / FLOP}$（等价于算术强度翻倍至 $0.25\text{ FLOP/byte}$）。

在内存带宽受限的逐元素算子中，仅将精度从 FP32 降至 FP16，就能直接把数据搬运量减半、吞吐翻倍。

---

### Slide 26 · 低精度与混合精度驱动高速矩阵乘法

![Slide 26：Tensor Core混合精度乘加单元与不同算子精度需求分类](/assets/slides/lec05/slide-26.jpg)

现代 GPU 上的大量运算都通过低精度或**混合精度**（low / mixed precision）获得加速（引自 [ECCV 2020 Mixed Precision Tutorial](https://nvlabs.github.io/eccv2020-mixed-precision-tutorial/files/dusan_stosic-training-neural-networks-with-tensor-cores.pdf)）。

- **左图（Tensor Core 硬件数据流）**：接收两个 16 位输入（`16-bit input`），乘法器产出全精度乘积（`Full precision product`），随后连同其他乘积项一并送入 **FP32 累加器**（`Sum with FP32 accumulator`）求和，最终输出高精度 `FP32` 结果，兼顾速度与数值稳定性。
- **右图（各类深度学习算子的精度需求分类）**：
  - **可使用 16 位存储的算子**（FP16 / BF16）：
    - 矩阵乘法（Matrix multiplications）
    - 大多数逐点算子（如 `relu`、`tanh`、`add`、`sub`、`mul`）
  - **需要更高精度的算子**（FP32 / FP16）：
    - 将极小数值累加到极大求和结果中易引发舍入误差（Rounding errors）
    - 归约算子（Reduction operations，如 `sum`、`softmax`、`normalization`）
  - **需要更大动态范围的算子**（FP32 / BF16）：
    - 输出幅值远大于输入幅值（$|f(x)| \gg |x|$）的逐点算子（如 `exp`、`log`、`pow`）
    - 损失函数（Loss functions）

---

### Slide 27 · 低精度前沿：FP8 与 Blackwell MXFP8

![Slide 27：FP16/BF16/FP8位宽对比及Blackwell MXFP8微缩放架构](/assets/slides/lec05/slide-27.jpg)

极低精度浮点格式（FP8）在指数位（动态范围）与尾数位（数值精度）之间存在不同权衡：

- **左上（四种浮点格式表示同一数值的位宽对比）**：
  - `FP16`（1 符号位 + 5 指数位 + 10 尾数位）：`0 | 01101 | 1001010011` $= 0.395264$
  - `BF16`（1 符号位 + 8 指数位 + 7 尾数位）：`0 | 01111101 | 1001010` $= 0.394531$
  - `FP8 E4M3`（1 符号位 + 4 指数位 + 3 尾数位）：`0 | 0101 | 101` $= 0.40625$
  - `FP8 E5M2`（1 符号位 + 5 指数位 + 2 尾数位）：`0 | 01101 | 10` $= 0.375$
- **右上（常规 FP8 与 Blackwell MXFP8 的多缩放因子对比）**：
  - 常规 **FP8** 对整个张量只共享 1 个 FP32 缩放因子（Scaling factor）；
  - Blackwell 引入的 **MXFP8**（Microscaling FP8）将张量切分为细粒度微块（图中以不同颜色标示每组元素），为每组独立配备一个 `E8M0` 缩放因子。
- **左下（MXFP8 的核心工程特性）**：
  - 由于拥有密集的局部缩放因子来吸收动态范围变化，元素本身可以直接采用尾数更多的 **E4M3** 格式；
  - 缩放因子本身为 FP8 的纯指数格式 **E8M0**，每 **32 个元素**共享 1 个缩放因子；
  - **矩阵转置变得不再平凡**（Transposes are now nontrivial!）：如右下前向/反向数据流图所示，由于缩放因子绑定在特定的 32 元素连续分组方向上，前向传播（`fwd`）需要按行（`rowwise`）转换权重与激活，而反向传播求输入梯度（`dgrad`）与权重梯度（`wgrad`）时，权重、激活与梯度则必须分别沿行或沿列（`columnwise`）重新量化转置。

---

### Slide 28 · MXFP8 工程训练实践

![Slide 28：Transformer块中BF16与MXFP8混合训练数据流图](/assets/slides/lec05/slide-28.jpg)

引自 [arXiv:2506.08027v2](https://arxiv.org/html/2506.08027v2)，展示实际大规模训练中 MXFP8 的落地方式。需要特别注意：**并非所有权重和算子都使用 MXFP8，且反向传播所需的转置矩阵必须单独重新量化**（Notice – not all weights in MXFP8, transposes also separately quantized）。

- **上半图（Transformer Block 精度划分）**：
  - 绿色模块采用 **MXFP8** 计算：线性投影层 `Q`、`K`、`V`、注意力输出投影 `Projection`、MLP 中的 `FC1` 与 `FC2`（共享底部绿色 `Weights`）；
  - 白色模块保留 **BF16** 精度：`Layer Norm`、注意力批量矩阵乘 `BMM 1`、`Softmax`、`BMM 2`、残差加法 `Add` 以及非线性激活函数 `Act Func`。
- **下半图（单层线性算子前向与反向的三路量化流水线）**：
  - **前向传播**（`FPROP`）：`Weight`（BF16）经 `quantize` 转为 MXFP8，`Activation`（BF16）经 `quantize` 转为 MXFP8，两者相乘后输出 BF16 传给下一层（`To next layer`）。
  - **输入梯度**（`DGRAD`）：`Weight`（BF16）需经过 **`transpose & quantize`** 转为 MXFP8，与经过 `quantize` 的 `Gradient`（BF16 $\to$ MXFP8）相乘，输出 BF16 梯度继续反传。
  - **权重梯度**（`WGRAD`）：`Activation`（BF16）与 `Gradient`（BF16）**两者均需经过 `transpose & quantize`** 转为 MXFP8 后相乘，结果以 **FP32** 输出并送往优化器更新主权重（`To optimizer for master-weights update`）。

---

### Slide 29 · 低精度前沿：MXFP4 的全部可表示数值

![Slide 29：MXFP4 E2M1全部16种4比特编码与对应实数值](/assets/slides/lec05/slide-29.jpg)

极低精度进一步推向 4 比特浮点格式（讲义标题标注 `MXFP4..`）。下表列出图中展示的 1 位符号 + 2 位指数 + 1 位尾数（E2M1）**全部 16 种**可表示数值：

| 正数编码（`sign \| exp \| mantissa`） | 数值 | 负数编码（`sign \| exp \| mantissa`） | 数值 |
| :---: | :---: | :---: | :---: |
| `0 \| 00 \| 0` | $0.0$ | `1 \| 00 \| 0` | $-0.0$ |
| `0 \| 00 \| 1` | $0.5$ | `1 \| 00 \| 1` | $-0.5$ |
| `0 \| 01 \| 0` | $1.0$ | `1 \| 01 \| 0` | $-1.0$ |
| `0 \| 01 \| 1` | $1.5$ | `1 \| 01 \| 1` | $-1.5$ |
| `0 \| 10 \| 0` | $2.0$ | `1 \| 10 \| 0` | $-2.0$ |
| `0 \| 10 \| 1` | $3.0$ | `1 \| 10 \| 1` | $-3.0$ |
| `0 \| 11 \| 0` | $4.0$ | `1 \| 11 \| 0` | $-4.0$ |
| `0 \| 11 \| 1` | $6.0$ | `1 \| 11 \| 1` | $-6.0$ |

- **底部要点**：这 16 个离散值就是该 4 比特格式能表示的全部数值！为了保留精度，需配合更细粒度的块缩放——每 **16 个元素**共享 1 个 **E4M3** 缩放因子（1 per 16 scaling, E4M3 scaling factors；对应 Blackwell NVFP4 方案）。

---

### Slide 30 · 技巧 2：算子融合与工厂仓库类比

![Slide 30：仓库与工厂类比说明算力扩张与显存带宽失衡](/assets/slides/lec05/slide-30.jpg)

**技巧 2：算子融合**（Trick 2: Operator fusion）。

可以将 GPU 想象成一座加工厂：原材料从**仓库**（Memory，显存）通过传送带运出，送到**工厂**（Compute，计算单元）完成加工后再运回仓库（引自 [Horace He: Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)）。

- **左右手绘图对比**：
  - 左图：早期硬件中，工厂（Compute）规模较小，仓库运送原材料的速率勉强跟得上加工需求（6 格工位中有 5 格满载，1 格空闲）。
  - 右图（底部箭头标注 *Compute scales up, memory doesn't*）：随着硬件演进，工厂面积翻倍扩建（12 格工位），但仓库到工厂的道路宽度几乎没有变宽，导致新增的半座工厂几乎全部闲置（5 格空闲），系统严重受限于数据搬运。

---

### Slide 31 · 通过算子融合最小化显存访存

![Slide 31：未融合算子往返搬运与融合核函数单次搬运对比](/assets/slides/lec05/slide-31.jpg)

如果我们需要对数据连续执行多个操作，每做一步就把半成品运回仓库再运回来，显然非常愚蠢（What if we have to do many operations? Shipping back and forth is somewhat silly）。

- **左图——朴素未融合实现**（Naïve / non-fused）：
  - 读入方块 $\to$ 加工成三角 $\to$ 写回显存；
  - 再读出三角 $\to$ 加工成圆圈 $\to$ 写回显存；
  - 再读出圆圈 $\to$ 加工成竖条 $\to$ 写回显存。
  - 总计产生 **3 次读 + 3 次写**显存往返。
- **右图——融合核函数**（Fused kernel）：
  - 一次性从显存读入方块，直接在计算单元的片上寄存器内连续完成“方块 $\to$ 三角 $\to$ 圆圈 $\to$ 竖条”全部变换，最后仅将最终结果写回显存。
  - 总计仅 **1 次读 + 1 次写**，彻底省去所有中间张量的显存往返。

---

### Slide 32 · 算子融合案例：正弦平方加余弦平方

![Slide 32：sin²x + cos²x的FX Graph IR与计算图示意](/assets/slides/lec05/slide-32.jpg)

朴素地计算 $\sin^2 x + \cos^2 x$ 会依次启动 **5 个独立的 CUDA 核函数**，反复在显存与计算单元之间来回搬运中间结果（引自 [Towards Data Science: PyTorch 2.0 Operator Fusion](https://towardsdatascience.com/how-pytorch-2-0-accelerates-deep-learning-with-operator-fusion-and-cpu-gpu-code-generation-35132a85bd26)）。

**左图（PyTorch FX Graph IR 完整代码）**：

```python
class GraphModule(torch.nn.Module):
    def forward(self, x : torch.Tensor):
        # File: /tmp/ipykernel_2583/1502985755.py:2, code:
        sin = torch.sin(x)
        pow_1 = sin ** 2;  sin = None
        cos = torch.cos(x);  x = None
        pow_2 = cos ** 2;  cos = None
        add = pow_1 + pow_2;  pow_1 = pow_2 = None
        return (add,)
```

**右图（Graphviz 计算图）**：输入占位节点 `%x` 分叉进入 `%sin`（`torch.sin`）与 `%cos`（`torch.cos`），随后各自进入 `%pow_1` 与 `%pow_2`（`_operator.pow(..., 2)`），最终在 `%add`（`_operator.add`）处汇合并输出到 `%output`，共对应 5 次独立核函数调用。

---

### Slide 33 · TorchInductor 自动算子融合效果

![Slide 33：TorchInductor将5个逐点算子自动融合为单一核函数](/assets/slides/lec05/slide-33.jpg)

上述全部 5 个逐点操作（pointwise operations）可以完全融合进**单个 CUDA 核函数调用**（a single CUDA kernel call）中。像这类相对“简单”的逐点算子融合，现代深度学习编译器（如 `torch.compile` 及其后端 `TorchInductor`）已经能够全自动完成。

**图示对比**：

- **左侧（Before Operator Fusion）**：红框圈出融合前的 5 个离散算子节点（`sin`、`cos`、`pow_1`、`pow_2`、`add`），彼此通过全局显存传递张量。
- **右侧（TorchInductor Operator Fusion）**：编译器自动将红框内全部节点折叠为单一橙色融合算子节点（`fused_...`），输入只需读取一次，中间结果全部驻留寄存器，计算完毕直接写回 `%output`。

---

### Slide 34 · 技巧 3：激活重计算与反向传播机制

![Slide 34：CS221反向传播计算图与前向激活、局部雅可比定义](/assets/slides/lec05/slide-34.jpg)

**技巧 3：重计算**（Trick 3: recomputation）。

在标准反向传播中，我们需要在前向阶段保存所有中间**激活值**（图中黄色标注），以便反向阶段结合局部**雅可比导数**（图中绿色标注）计算梯度（图示引自 Stanford CS221）。

- **计算图示例**：损失函数为 $\operatorname{Loss}(x, y, \mathbf{w}) = (\mathbf{w} \cdot \phi(x) - y)^2$，给定参数 $\mathbf{w} = [3, 1]$、特征 $\phi(x) = [1, 2]$、标签 $y = 2$：
  - **前向值（黄色）**：从叶节点到根节点依次算出 $\text{score} = 5$、$\text{residual} = 3$、$\text{loss} = 9$；
  - **局部导数（绿色边权）**：$\frac{\partial \text{loss}}{\partial \text{residual}} = 2(\text{residual}) = 6$、$\frac{\partial \text{residual}}{\partial \text{score}} = 1$、$\frac{\partial \text{score}}{\partial \mathbf{w}} = \phi(x) = [1, 2]$；
  - **反向梯度（紫色）**：从根节点回传至叶节点，依次得到 $1 \to 6 \to 6 \to \nabla_{\mathbf{w}}\operatorname{Loss}(x, y, \mathbf{w}) = [6, 12]$。
- **定义框**：
  - 前向（Forward）：$f_i$ 是以节点 $i$ 为根的子表达式求值结果；
  - 反向（Backward）：$g_i = \frac{\partial \text{loss}}{\partial f_i}$ 表示 $f_i$ 对最终损失的影响程度。
- **反向传播算法框**：
  - 前向过程（Forward pass）：从叶到根依次计算每个 $f_i$；
  - 反向过程（Backward pass）：从根到叶依次计算每个 $g_i$。

---

### Slide 35 · 保存与读取中间激活的高昂访存代价

![Slide 35：三层Sigmoid堆叠保存中间激活导致的8次显存读写](/assets/slides/lec05/slide-35.jpg)

保存并在反向传播时重新读取中间激活值，代价往往极其昂贵（Storing (and retrieving) activations can be expensive!）。

假设我们将 **3 个 `sigmoid` 算子**纵向堆叠在一起（引自 [PyTorch Dev Discuss: Min-Cut Optimal Recomputation / AOTAutograd](https://dev-discuss.pytorch.org/t/min-cut-optimal-recomputation-i-e-activation-checkpointing-with-aotautograd/467)）：

- **传统前向过程**（Old Fwd pass）：
  - 读入输入 `x`（1 次显存读）；
  - 除输出 `out` 外，还必须将中间激活 `s2` 与 `s1` 写入显存以备反向使用（共 **3 次显存写**）。
- **传统反向过程**（Old Bwd pass）：
  - 必须从显存读回 `s2`、`s1` 以及上游梯度 `dout`（共 **3 次显存读**）；
  - 算出输入梯度 `dx` 并写回显存（1 次显存写）。
- **性能评估**：前后向合计产生 **8 次显存读写**（4 读 + 4 写），而每个 `sigmoid` 的计算量微乎其微，算术强度极低，性能非常糟糕。

---

### Slide 36 · 丢弃激活并重计算：以算力换显存带宽

![Slide 36：激活重计算将显存读写次数从8次降至5次](/assets/slides/lec05/slide-36.jpg)

**直接丢弃中间激活，在反向传播时重新计算它们！**（Throw away the activations, re-compute them!）

在 GPU 算力充裕、显存带宽紧缺的现实约束下，“浪费”一部分计算去重算激活反而可能是全局最优策略——本例中显存访问总量直接缩减至原来的 **$5/8$**（引自同上 PyTorch AOTAutograd 讨论）：

- **新前向过程**（New Fwd pass）：
  - 仅读入 `x`（1 次显存读），连续算完三层 `sigmoid` 后只写回最终结果 `out`（1 次显存写），不保存 `s1`、`s2`。
- **新反向过程**（New Bwd pass）：
  - 仅读入原始输入 `x` 与上游梯度 `dout`（**2 次显存读**），在片上寄存器内现场重算三层 `sigmoid` 激活并立刻馈入 `Original Backward graph`，最终写回 `dx`（1 次显存写）。
- **访存对比**：总显存读写次数从 $4 + 4 = 8$ 次降至 $2 + 3 = 5$ 次（即原来的 $5/8$），在显著节约显存容量的同时，反而**加快了端到端运行速度**。

---

### Slide 37 · 技巧 4：合并访存与 DRAM 突发传输模式

![Slide 37：DRAM突发传输区间与行拷贝至敏感放大器原理](/assets/slides/lec05/slide-37.jpg)

**技巧（？）4：合并访存与 DRAM**（Trick (?) 4: Memory coalescing and DRAM）。

**核心物理机制**：DRAM（全局显存）以**突发模式**（burst mode）读取——每次读取都会一次性返回一大段连续字节（each read gives you many bytes!）。

- **主图要点**（引自 CSDN 博客图示）：
  - 整个地址空间被划分为若干连续的**突发区间**（Burst section，图中用黄、红、蓝、绿四色示意 16 字节空间中的 4 个 4 字节突发区间：`0–3`、`4–7`、`8–11`、`12–15`）。
  - 每当处理器访问某一地址时，**同一突发区间内的所有其他地址数据也会一并送往处理器**。
  - 教学示例为 16 字节地址空间与 4 字节突发区间；在实际 GPU 系统中，地址空间至少 4 GB 以上，突发区间（事务粒度）通常为 **128 字节或更大**。
- **左下硬件原理图**（引自 [YouTube DRAM 机制讲解](https://www.youtube.com/watch?v=9BjVUmaXaCQ)）：
  - 突发模式源于 DRAM 芯片内部物理结构：行地址译码器（Row Address Decoder）每次必须将整行电容单元缓慢拷贝到下方的**敏感放大器**（Sense Amplifier / 行缓冲）中，再通过列多路选择器（Column Multiplexer）连续高速吐出数据。

---

### Slide 38 · Warp 级内存合并机制

![Slide 38：Warp内连续线程命中同一突发区间的合并加载示意](/assets/slides/lec05/slide-38.jpg)

如果同一个 Warp 中的所有线程所访问的内存地址恰好落在同一个突发区间内，那么这次内存访问就是**合并访存**（Memory accesses are coalesced if all the threads (in a warp) fall within the same burst）。

- **主图解析**：
  - 线程 $T_0, T_1, T_2, T_3$ 同时分别加载地址 `0, 1, 2, 3`（全部落在黄色突发区间），或同时加载地址 `8, 9, 10, 11`（全部落在蓝色突发区间）。
  - 图注原文：**当一个 Warp 中的所有线程共同执行一条加载指令时，只要所有被访问的地址都落入同一个突发区间，硬件只需发起一次 DRAM 请求，此时的访存即为完全合并的**（only one DRAM request will be made and the access is fully coalesced）。
- **底部提示**（Reminder）：回顾 Warp 是线程块内 32 个连续编号、步调一致执行的线程集合——它们的内存访问请求也是**同步一并发起**的。

---

### Slide 39 · 矩阵乘法中的行主序合并访存分析

![Slide 39：行主序矩阵沿行遍历非合并与沿列遍历合并对比](/assets/slides/lec05/slide-39.jpg)

对于**行主序**（row-major）存储的矩阵，**沿着行方向前进的相邻线程无法实现合并访存**（For row-major matrices – threads that move along rows are not coalesced）。

- **左侧 `(A)` 非合并访问**（`not coalesced`，矩阵 `d_M`）：
  - `Thread 1` 与 `Thread 2` 各自负责矩阵中相邻的两行并水平向右推进。在任意同一迭代步，相邻线程访问的是同一列、不同行的元素，它们在行主序一维内存中彼此相隔一整行跨度（`WIDTH`），落在完全不同的突发区间。
  - **右侧详细展开图**印证了这一点：`Load iteration 0` 时，$T_0$ 读 $M_{0,0}$、$T_1$ 读 $M_{1,0}$、$T_2$ 读 $M_{2,0}$、$T_3$ 读 $M_{3,0}$，4 个线程跨过了黄、红、蓝、绿全部 4 个突发区间——相当于**每一步都被迫把整个矩阵向量白白读了一遍**（Note how the second diagram reads the entire vector at each step!）。
- **中间 `(B)` 合并访问**（`coalesced`，矩阵 `d_N`）：
  - 相邻线程各自负责相邻的两列并垂直向下推进。在任意同一迭代步，相邻线程读取的是**同一行中相邻列**的元素，在行主序内存中紧密相邻，恰好落入同一突发区间，实现完全合并加载。

---

### Slide 40 · 技巧 5（核心）：分块计算与朴素矩阵乘法瓶颈

![Slide 40：朴素矩阵乘法线程访存顺序与重复非合并读取分析](/assets/slides/lec05/slide-40.jpg)

**技巧 5（压轴大招）：分块计算**（Trick 5 (the big one): tiling）。

**分块**（Tiling）的核心思想是对线程进行分组并编排执行顺序，从而将全局显存的访问量压至最低（Tiling is the idea of grouping and ordering threads to minimize global memory access）。

回到矩阵乘法 $P = M \times N$ 的朴素实现（假设 4 个线程 $\text{thread}_{0,0}, \text{thread}_{0,1}, \text{thread}_{1,0}, \text{thread}_{1,1}$ 分别计算输出子块 $P_{0,0}, P_{0,1}, P_{1,0}, P_{1,1}$）：

**右侧访存顺序表**（Access order $\rightarrow$）：

| 线程 | 第 1 步 | 第 2 步 | 第 3 步 | 第 4 步 |
| :--- | :---: | :---: | :---: | :---: |
| `thread(0,0)` | **$M_{0,0}$** $\cdot N_{0,0}$ | $M_{0,1} \cdot$ **$N_{1,0}$** | $M_{0,2} \cdot N_{2,0}$ | $M_{0,3} \cdot N_{3,0}$ |
| `thread(0,1)` | **$M_{0,0}$** $\cdot N_{0,1}$ | $M_{0,1} \cdot N_{1,1}$ | $M_{0,2} \cdot N_{2,1}$ | $M_{0,3} \cdot N_{3,1}$ |
| `thread(1,0)` | $M_{1,0} \cdot N_{0,0}$ | $M_{1,1} \cdot$ **$N_{1,0}$** | $M_{1,2} \cdot N_{2,0}$ | $M_{1,3} \cdot N_{3,0}$ |
| `thread(1,1)` | $M_{1,0} \cdot N_{0,1}$ | $M_{1,1} \cdot N_{1,1}$ | $M_{1,2} \cdot N_{2,1}$ | $M_{1,3} \cdot N_{3,1}$ |

- **暴露的两大问题**：内存访问不仅**未合并**，而且存在大量**重复读取**（例如红框标出的 $M_{0,0}$ 被第 0 行所有输出线程重复读取，蓝框标出的 $N_{1,0}$ 被第 0 列所有输出线程重复读取）。

---

### Slide 41 · 分块计算：利用共享内存缓存与复用数据

![Slide 41：分阶段将矩阵子块加载至共享内存并累加部分和](/assets/slides/lec05/slide-41.jpg)

**分块的核心做法**：把大矩阵切分成更小的**子块**（tiles），成块加载进高速片上**共享内存**（Shared Memory，SHM）中反复复用（Cut up the matrix into smaller 'tiles', and load this into shared memory）。

**分阶段计算矩阵乘法**（Compute the matrix multiply in 'phases'，以图中 $2 \times 2$ 分块计算 $P$ 左上角 $2 \times 2$ 子块为例）：

1. 将 $M_{0,0}$ 子块（含 $M_{0,0}, M_{0,1}, M_{1,0}, M_{1,1}$）和 $N_{0,0}$ 子块（含 $N_{0,0}, N_{0,1}, N_{1,0}, N_{1,1}$）加载进共享内存（SHM）；
2. 在共享内存内计算并累加输出 $P$ 对应位置的部分和（完成第一个分块阶段）；
3. 将下一对子块 $M_{0,0}$ 与 $N_{2,0}$ 加载进共享内存（注：原讲义此处笔误写为 $M_{0,0}$，实际为该行右侧相邻子块 $M_{0,2}$）；
4. 依此类推，循环累加完所有阶段即可得到最终的 $P$ 子块。

- **两大核心优势**（Advantages）：
  1. 原本反复冲击慢速全局显存的重复读取，如今全部命中高速**共享内存**；
  2. 线程块内的线程可以协同按行连续加载子块，使全局显存读取实现**完全合并访存**。

---

### Slide 42 · 分块计算的访存复杂度分析

![Slide 42：矩阵规模N与分块尺寸T的全局显存访存次数推导](/assets/slides/lec05/slide-42.jpg)

假设两个 $N \times N$ 矩阵 $A$ 与 $B$ 相乘得到 $C$，采用尺寸为 $T \times T$ 的分块（tile size $T$，matrix size $N$）：

- **图示图例**：
  - 浅紫色：外层分块循环覆盖的整条带（Outer loop over tiles）；深紫色：外层循环当前正在处理的子块（Current tile in outer loop）；
  - 浅绿色：内层元素循环（Inner loop over elements）；亮绿色：内层循环当前计算的元素（Current element in inner loop）；
  - 橙色：输出矩阵 $C$ 中正在累加的临时结果分块（Temporary result tile）。
- **访存定量对比**：
  - **未分块矩阵乘法**（Non-tiled matrix multiply）：每个输入元素必须从全局显存中被读取 **$N$ 次**；
  - **分块矩阵乘法**（Tiled matrix multiply）：每个输入元素仅从全局显存中被读取 **$\frac{N}{T}$ 次**，然后在共享内存的每个分块内部被复用读取 $T$ 次。
  - **结论**：全局显存访存量严格降低了 **$T$ 倍**（a factor of $T$ reduction in global memory access）！

---

### Slide 43 · 分块的工程复杂性 1：维度不可整除与块量化

![Slide 43：矩阵维度256与257在128x128分块下的块量化浪费对比](/assets/slides/lec05/slide-43.jpg)

在实际工程中，**分块尺寸可能无法整除矩阵维度，从而导致硬件利用率大幅下降**（Tile sizes may not divide the matrix size and lead to low utilization，引自 [NVIDIA DL Performance Guide: Tile Quantization](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html#tile-quant)）。

- **图示解析**（Figure 6：采用 $128 \times 128$ 线程块分块的示例）：
  - **(a) 最佳情形**（$256 \times 256$）：矩阵维度恰好被 $128$ 整除，仅需启动 $2 \times 2 = 4$ 个满载线程块；
  - **(b) 较差情形**（$256 \times 257$）：宽度仅增加了 1 列，却因**块量化**（Tile Quantization）被迫启动 $2 \times 3 = 6$ 个线程块——其中多出的 2 个线程块绝大部分算力都在空转浪费（每块 128 列中仅 1 列有效）。
- **决定分块尺寸的三大因素**（Factors affecting tile sizes）：
  - 合并内存访问要求（Coalesced memory access）；
  - 共享内存容量上限（Shared memory size）；
  - 矩阵维度的可整除性（Divisibility of the matrix dim）。

---

### Slide 44 · 分块的工程复杂性 2：内存对齐与填充

![Slide 44：对齐布局与未对齐布局对DRAM突发读取的影响](/assets/slides/lec05/slide-44.jpg)

根据矩阵的具体维度，**合并访存有时甚至在物理上变得不可能实现，必须依靠维度填充来解决**（Coalesced accesses may be impossible depending on the dimension of the matrix.. have to do padding，引自 [thonking.ai](https://www.thonking.ai/p/what-shapes-do-matrix-multiplications)）。

- **原理与图示解析**：
  - 显存数据按连续的**突发区间**（Burst section）批量交付；
  - **左图——对齐布局**（Aligned Layout）：当突发区间边界恰好与矩阵行/分块边界对齐时，加载一个分块干脆利落（标注 `One Nice Tile :)`），带宽利用率极高；
  - **右图——未对齐布局**（Unaligned Layout）：当矩阵每行元素数不是突发粒度的整数倍时，下一行起始位置发生错位（图中不同颜色条带代表各行，斜线阴影区代表跨界读取的无效字节），原本一次能取完的分块裂变成跨多个突发区间的糟糕访存（标注 `Two Bad Tiles :(`），迫使核函数回退到低效的细粒度加载路径。

---

### Slide 45 · 融会贯通：为什么更大的矩阵反而算得更快？

![Slide 45：Andrej Karpathy关于nanoGPT词表扩充至50304提速25%的推文](/assets/slides/lec05/slide-45.jpg)

下面用前面学到的全部硬件知识，破解一个著名的工程谜题（本节内容均取材自 [thonking.ai](https://www.thonking.ai/p/what-shapes-do-matrix-multiplications)）：**为什么把矩阵变大，计算速度反而变得更快？**（Why is it *faster* to have bigger matrices?）

**图中 Andrej Karpathy 推文原文译文**（2023 年 2 月 3 日，120 万浏览）：

> “迄今为止对 nanoGPT 最戏剧性的一项优化（带来约 $25\%$ 加速），仅仅是把词表大小从 `50257` 增加到 `50304`（最接近的 64 的倍数）。虽然这多算了一些无用的维度，但它让底层走上了一条线程占用率（occupancy）高得多的核函数执行路径。务必小心你的 2 的幂次倍数！”

---

### Slide 46 · 矩阵乘法性能之谜拆解

![Slide 46：方阵乘法实测吞吐曲线三大效应标注回放](/assets/slides/lec05/slide-46.jpg)

再次回到这幅方阵乘法实测算力图（$N \times N$ 矩阵乘法在 $N \in [0, 4096]$ 间的实测 $\text{TF/s}$）。

如今我们已经理解了其中相当一部分规律——左侧的爬坡源于**计算强度**（Compute Intensity），中间的阶梯分层源于**分块与对齐**（Tiling!），下面我们把镜头拉近，逐一拆解“分块分层”与右侧绿色圆圈标出的**波次量化**（Wave Quantization）。

---

### Slide 47 · 谜底一：分块与内存对齐决定性能分层

![Slide 47：按维度能否被K=2/8/16/32整除着色的方阵乘法吞吐分层图](/assets/slides/lec05/slide-47.jpg)

**第一部分：分块效应通过内存对齐产生巨大影响**（Tiling has a major impact through alignment）。

- **左图解析**（*FLOPs achieved for square matmuls, color coded by whether a shape is divisible by K*，横轴 $N$ 为 $N \times N \mathbin{@} N \times N$ 矩阵乘法维度，纵轴为 $\text{TF/s}$）：
  - **紫色点**（$N$ 能被 $K = 32$ 整除）与**红色点**（$K = 16$）：稳居最顶层性能带（接近 $250\text{ TF/s}$）；
  - **绿色点**（$K = 8$）：位于次高层性能带（约 $180\text{–}240\text{ TF/s}$）；
  - **橙色点**（$K = 2$）：骤降至中低层性能带（约 $100\text{–}150\text{ TF/s}$）；
  - **蓝色点**（奇数维度，甚至不能被 $2$ 整除）：跌落至最底层性能带（仅约 $70\text{–}90\text{ TF/s}$），性能与最优对齐相差超过 **3 倍**！
- **右图对照**：正是因为能否被 2 的幂次整除直接决定了加载路径落入**对齐布局**（`One Nice Tile :)`）还是**未对齐布局**（`Two Bad Tiles :(`），从而使 cuBLAS 在不同对齐粒度下切换至吞吐天差地别的核函数实现。

---

### Slide 48 · 谜底二：波次量化导致周期性性能骤降

![Slide 48：矩阵维度从1792增至1793触发A100波次量化的局部放大图与计算](/assets/slides/lec05/slide-48.jpg)

**第二部分：波次量化**（Part 2: wave quantization）——每一条分层曲线上那些极具规律的周期性锯齿跃降是怎么回事？

- **左图局部放大**：在横轴 `1536` 与 `2048` 之间，精确地在维度从 **$1792$ 变为 $1793$** 时，橙线与蓝线的吞吐量同时发生断崖式暴跌。
- **数学根因**：
  - 假设核函数采用 $256 \times 128$ 的输出分块尺寸（Tile size）：
  - 当矩阵维度为 $1792 \times 1792$ 时，总共需要执行的输出分块数为：
    $$\frac{1792}{256} \times \frac{1792}{128} = 7 \times 14 = 98\text{ 个分块}$$
  - 当维度仅仅增加 1 变成 $1793 \times 1793$ 时，两个方向都必须向上取整各多切出一块，总分块数瞬间跳升至：
    $$8 \times 15 = 120\text{ 个分块}$$
  - **一颗 NVIDIA A100 只有 108 个 SM，因此无法在一个波次内同时执行全部 120 个分块**（An A100 has 108 SMs, so it cannot execute all 120）。前 98 块可以在 **1 个波次**内由 108 个 SM 一次性消化；而 120 块不得不拆成 **2 个波次**（第一波跑 108 块，第二波只剩 12 块，其余 96 个 SM 全程空等），耗时近乎翻倍，有效算力瞬间腰斩！

---

### Slide 49 · Part 2 小结：机器学习负载的 GPU 加速方法论

![Slide 49：Part 2 机器学习负载GPU加速三大维度归纳](/assets/slides/lec05/slide-49.jpg)

Part 2 的核心优化手段可归纳为三大支柱（右侧附合并访存、分块矩阵乘与激活重计算三张示意图）：

1. **减少显存访问次数**（Reduce memory accesses）：
   - **合并访存**（Coalescing）
   - **算子融合**（Fusion）
2. **将数据搬移至高速共享内存复用**（Move memory to shared memory）：
   - **分块计算**（Tiling）
3. **以计算或精度换取更低的显存访问量**（Trade memory for compute/accuracy）：
   - **低精度量化**（Quantization）
   - **激活重计算**（Recomputation）

---

## Part 3：综合实战——解构 FlashAttention（Slide 50–55）

### Slide 50 · Part 3 引言：FlashAttention 的加速效果与核心思路

![Slide 50：FlashAttention耗时对比表、块大小影响曲线及论文核心方法摘录](/assets/slides/lec05/slide-50.jpg)

**Part 3：运用已学知识彻底理解 FlashAttention**（Using what we know to understand Flash Attention）。

FlashAttention（Dao et al.）极大地加速了注意力机制计算——它究竟是如何做到的？

- **左图（GPT-2 注意力耗时柱状图）**：标准 PyTorch 依次执行 Matmul、Mask、Softmax、Dropout、Matmul 耗时约 $17\text{ ms}$；FlashAttention 融合核函数仅耗时约 $2\text{ ms}$。
- **中间核心性能对比表**：

| 指标（Attention） | 标准实现（Standard） | FlashAttention |
| :--- | :---: | :---: |
| 计算量（GFLOPs） | $66.6$ | $75.2$ |
| HBM 读写总量（HBM R/W, GB） | $40.3$ | $4.4$ |
| 运行耗时（Runtime, ms） | $41.7$ | $7.3$ |

  注意一个极为反直觉的亮点：FlashAttention 的**实际浮点计算量反而更高**（$75.2$ vs $66.6\text{ GFLOPs}$，源于反向重计算与缩放开销），但因为将慢速 **HBM 读写量砍掉了近 90%**（从 $40.3\text{ GB}$ 降至 $4.4\text{ GB}$），总运行时间骤降近 **6 倍**（$41.7\text{ ms} \to 7.3\text{ ms}$）！
- **右图（块大小的影响，Effect of Block Size）**：横轴为 Block Size（$64, 128, 256, 512$），左纵轴（绿线）为 HBM 访问量（$\text{GB}$），右纵轴（蓝线）为前向运行时间（$\text{ms}$）。随分块尺寸增大，HBM 读写量单调大幅下降，前向耗时随之显著降低并在 $256$ 以上趋于平缓。
- **底部论文核心技术摘录**（Technique from paper）：
  > “我们应用了两项成熟技术（**分块 Tiling、重计算 Recomputation**），克服了在亚二次级 HBM 访存复杂度下计算精确注意力的技术挑战。我们在 Algorithm 1 中描述了这一方法。”

---

### Slide 51 · 标准注意力计算流程回顾

![Slide 51：多头注意力三次矩阵乘法与中间Softmax流程图](/assets/slides/lec05/slide-51.jpg)

**注意力计算回顾**：本质上是 3 组矩阵运算（涉及 $K, Q, V$），中间夹着一个逐行 Softmax（Attention computation: 3 matrix multiplies (K, Q, V) with a softmax in between）。

- **图示张量流转**（以 3 个注意力头为例）：
  1. 将查询投影 $XQ$ 与键投影转置 $K^\top X^\top$ 相乘，生成 3 组全对全注意力得分矩阵：$XQ K^\top X^\top \in \mathbb{R}^{3 \times n \times n}$（标注 `3 sets of all pairs of attention scores!`）；
  2. 对该 $n \times n$ 得分矩阵施加逐行 $\operatorname{softmax}$，再与值投影 $XV$ 相乘，经输出混合矩阵 $P$（`mix`）投影后，得到最终输出 $\text{output} \in \mathbb{R}^{n \times d}$。
- **瓶颈所在**：标准实现必须把庞大的 $n \times n$ 得分矩阵和 Softmax 概率矩阵完整写出到慢速 HBM，再反复读回，导致显存占用与访存带宽均呈序列长度平方级 $O(n^2)$ 爆炸。

---

### Slide 52 · 分块第一部分：KQV 矩阵乘法的 SRAM 分块

![Slide 52：GPU存储金字塔带宽容量参数与FlashAttention分块数据流](/assets/slides/lec05/slide-52.jpg)

论文中的 Figure 1，**本质上就是针对 KQV 矩阵乘法的标准分块**（This figure 1 from the paper is literally just tiling for a KQV matrix multiply..）。

- **左图（GPU 存储层次金字塔：带宽与容量）**：
  - 塔尖 **GPU SRAM**：带宽 **$19\text{ TB/s}$**，容量 **$20\text{ MB}$**（A100 典型值）；
  - 中层 **GPU HBM**：带宽 **$1.5\text{ TB/s}$**，容量 **$40\text{ GB}$**；
  - 底层 **主内存（CPU DRAM）**：带宽 **$12.8\text{ GB/s}$**，容量 **$>1\text{ TB}$**。
  - 片上 SRAM 带宽比 HBM 高出一个数量级以上，但容量小三个数量级。
- **右图（FlashAttention 分块循环图）**：
  - 外层循环（Outer Loop）沿列分块加载 $K^\top \in \mathbb{R}^{d \times N}$ 与 $V \in \mathbb{R}^{N \times d}$ 到片上 SRAM；
  - 内层循环（Inner Loop）沿行分块加载 $Q \in \mathbb{R}^{N \times d}$ 到 SRAM，在 SRAM 内局部计算（Compute Block on SRAM），绝不把完整的 $N \times N$ 矩阵 $QK^\top$ 物化回 HBM，只将最终输出 $\operatorname{sm}(QK^\top)V \in \mathbb{R}^{N \times d}$ 写回 HBM。
- **关键难题**：矩阵乘法本身天然适合分块累加，**但夹在中间的 Softmax 怎么办？**（But what do we do about the softmax?）因为 Softmax 的分母依赖整行所有元素！

---

### Slide 53 · 分块第二部分：Online Softmax 增量计算

![Slide 53：传统三遍安全Softmax与两遍Online Softmax算法对比](/assets/slides/lec05/slide-53.jpg)

解决 Softmax 分块依赖的关键工具来自 Milakov & Gimelshein（2018，原讲义拼作 Mikailov and Gimelshein 2018）提出的**在线 Softmax**（Online softmax）。

**左侧：普通安全 Softmax**（Normal softmax）

为防止指数运算上溢，主流深度学习框架（如 TensorFlow、PyTorch）统一采用减去整行最大值的安全形式：

$$y_i = \frac{e^{x_i - \max_{k=1}^V x_k}}{\sum_{j=1}^V e^{x_j - \max_{k=1}^V x_k}} \qquad (2)$$

对应 **Algorithm 2（Safe softmax）**，需要对输入向量执行 **3 遍完整遍历**：

```text
Algorithm 2 Safe softmax
1: m_0 <- -infinity
2: for k <- 1, V do
3:     m_k <- max(m_{k-1}, x_k)
4: end for
5: d_0 <- 0
6: for j <- 1, V do
7:     d_j <- d_{j-1} + exp(x_j - m_V)
8: end for
9: for i <- 1, V do
10:    y_i <- exp(x_i - m_V) / d_V
11: end for
```

**右侧：在线 Softmax**（Online softmax）

对应 **Algorithm 3（Safe softmax with online normalizer calculation）**，将前两遍循环合二为一：

```text
Algorithm 3 Safe softmax with online normalizer calculation
1: m_0 <- -infinity
2: d_0 <- 0
3: for j <- 1, V do
4:     m_j <- max(m_{j-1}, x_j)
5:     d_j <- d_{j-1} * exp(m_{j-1} - m_j) + exp(x_j - m_j)
6: end for
7: for i <- 1, V do
8:     y_i <- exp(x_i - m_V) / d_V
9: end for
```

- **核心数学原理**：持续追踪当前所见的最大值 $m_j$，每次最大值更新时用修正因子 $e^{m_{j-1} - m_j}$ 对历史归一化分母 $d_{j-1}$ 构造**缩并求和**（telescoping sum）。当整行扫描完毕，所有历史指数项的基准都自动对齐至全局最大值 $m_V$。**这一技巧使得 Softmax 得以逐块增量计算**（This lets you compute the softmax tile-by-tile）！

---

### Slide 54 · 融会贯通：FlashAttention 前向传播完整流程

![Slide 54：FlashAttention前向传播SRAM分块计算与输出重缩放图解](/assets/slides/lec05/slide-54.jpg)

综合上述全部组件，我们便完整读懂了 FlashAttention（Dao, 2023 / FlashAttention-2 示意图）的前向传播机制：

- **图示解析**（蓝色虚线填充框 = 存储在 HBM 中；橙色虚线空心框 = 仅在片上 SRAM 中计算，**绝不物化至 HBM**）：
  - 输入 $Q$ 与分块后的 $(K^{(1)})^\top, (K^{(2)})^\top$、$V^{(1)}, V^{(2)}$ 存放于 HBM。
  - **第一块**（在 SRAM 中）：计算局部内积 $S^{(1)} = Q(K^{(1)})^\top$，融合求指数得 $A^{(1)} = \exp(S^{(1)})$（实际工程中减去当前块最大值以保证数值稳定），累加局部分母 $l^{(1)} = \sum_i \exp(S^{(1)})_i$，并得出暂定输出：
    $$O^{(1)} = \frac{A^{(1)}}{l^{(1)}} \cdot V^{(1)}$$
  - **第二块**（在 SRAM 中）：计算 $S^{(2)} = Q(K^{(2)})^\top$ 与 $A^{(2)} = \exp(S^{(2)})$，增量更新分母 $l^{(2)} = l^{(1)} + \sum_i \exp(S^{(2)})_i$（若最大值更新则乘以对应指数重缩放系数），随后直接对先前暂定输出 $O^{(1)}$ 进行**分母校正重缩放**（Rescaling to correct denominator）并加上新块贡献：
    $$O^{(2)} = \frac{l^{(1)}}{l^{(2)}} O^{(1)} + \frac{A^{(2)}}{l^{(2)}} \cdot V^{(2)}$$
- **三大核心技巧汇聚**（From Dao 2023, we see）：
  1. **按块计算内积得分** $S$（Tile-wise computation of the inner products, $S$）；
  2. **融合指数算子**（Fusion of the exponential operator）；
  3. **利用在线缩并求和技巧逐块计算 Softmax**（Tile-wise computation of the softmax via the online, telescoping sum trick）。
- **关于反向传播的补充**：本讲不展开推导反向传播，但原理一脉相承——前向不保存 $N \times N$ 注意力矩阵，反向阶段在片上 SRAM 中**逐块重计算**（recompute tile-by-tile）。

---

### Slide 55 · 全讲核心总结

![Slide 55：Lecture 5全讲核心要点总结](/assets/slides/lec05/slide-55.jpg)

全讲三条纲领性结论（右侧附全讲三幅标志性插图：Matmul vs. non-matmul 算力差、算力与内存带宽剪刀差、FlashAttention 存储金字塔与分块图）：

1. **硬件驱动规模，底层决定上限**：硬件能力是模型规模化演进的引擎，而底层微架构细节决定了哪些算法能够真正扩展、哪些会在瓶颈前停滞（Hardware powers scale, and low-level details determine what scales or doesnt）。
2. **以“矩阵乘 + 数据搬运”为核心思维**：当前基于 GPU 的计算生态强烈要求开发者始终围绕**矩阵乘法算力**与**数据搬运成本**来思考算法设计（Current GPU based compute strongly encourages thinking about matmul + data movement）。
3. **顺应 GPU 特性铸就高性能**：深入思考并善用 GPU 底层规律（合并访存、分块计算、算子融合），是通往极致系统性能的必由之路（Thinking carefully about the GPU (coalescing, tiling, fusion) leads us to good performance）。
