**Stanford CS336（Spring 2026）第 5 讲交互精学指南**，对应主讲人 Tatsunori Hashimoto 的讲义 `lecture_05.pdf`（共 55 页）。本讲从硅片微架构与存储层次的第一性原理出发，系统拆解 GPU 与 TPU 的硬件执行机制、Roofline 性能模型、六大访存与计算优化法则，并最终将全部原理汇流到 **FlashAttention** 的算法与 I/O 复杂度证明中。

在全课程体系中，本讲承接 [Lecture 2 PyTorch 与资源核算](../lec02-pytorch-accounting/) 的宏观 `6ND` 算力账本与 [Lecture 4 注意力变体与 MoE](../lec04-attention-moe/) 的模型结构，直接回答**为什么看似廉价的算子在真实硬件上极慢、以及把词表从 `50257` 补齐到 `50304` 为何反而提速约 25%**，并为 [Lecture 6 Profiling 与 Triton 核函数](../lec06-kernels-triton/)、[Lecture 7 集合通信与 DDP/ZeRO](../lec07-parallelism-collectives/) 与 [Assignment 2 系统优化与 FlashAttention-2](../asst2-systems/) 奠定底层硬件坐标。

<div class="intuition-box">
<div class="box-label">本讲核心目标与三段式路线（Slide 01–04）</div>

本讲致力于消除 CUDA 与 GPU 的“黑魔法”感（Make CUDA and GPUs less magic），围绕两个核心工程问题展开：

1. **理解 GPU 何时变慢**：解析方阵乘法实测吞吐曲线为何出现爬坡（算术强度）、平行分层（分块对齐）与周期性骤降（波次量化）；
2. **理解如何构建高速算法**：以 FlashAttention 将 GPT-2 注意力耗时从约 `17 ms` 压至 `2 ms` 级为例，将硬件约束转化为算法设计原则。

全文对应讲义三大板块：**Part 1 硬件微架构（GPU 与 TPU）** $\to$ **Part 2 Roofline 与六大性能优化法则** $\to$ **Part 3 融会贯通拆解 FlashAttention**。讲义核心参考来源包括 Horace He 技术博客（[`horace.io`](https://horace.io/brrr_intro.html)、[`thonking.ai`](https://www.thonking.ai/p/what-shapes-do-matrix-multiplications)）、CUDA Mode 社区、Google DeepMind 扩展专著 [*How to Scale Your Model*（TPU & GPU Book）](https://jax-ml.github.io/scaling-book/gpus/)，以及 `nichijou.co` 与 `jonathan-hui.medium.com`。

</div>

---

## 1. 硬件缩放背景：登纳德终结、GPU 千倍跃迁与内存墙

### 1.1 算力扩展驱动可预测的模型性能

在语言模型预训练中，投入更多有效算力可带来高度可预测的验证集损失下降（Kaplan et al., *Neural Scaling Laws*，Slide 05）。在最优模型规模包络线上，验证集损失 $L(C)$ 与总计算量 $C$（单位 $\text{PetaFLOP/s-days}$）服从幂律关系：

$$L(C) = 2.57 \cdot C^{-0.048}$$

这意味着在相当长的阶段内，**更快的硬件、更高的模型算力利用率（MFU）以及更高效的并行化**本身就是推动模型能力上限的核心引擎。

### 1.2 从登纳德缩放枯竭到 GPU 十年千倍并行扩展

![42 年处理器演进数据与登纳德缩放终结](/assets/slides/lec05/slide-06.jpg)

Hennessy 与 Patterson 整理的《42 Years of Processor Data》（1970–2020，Slide 06）揭示了传统通用处理器缩放路径的终结：

- **1980–2005 年（登纳德缩放期）**：晶体管尺寸缩小伴随供电电压与寄生电容同步下降，芯片功耗密度维持恒定，单核主频与单线程性能（SpecINT）呈指数飙升；
- **2005 年之后（End of Dennard Scaling）**：受限于漏电流与散热墙，单核主频停滞在 $3\text{–}4\text{ GHz}$ 附近，单线程性能增速骤降（Herb Sutter 所称 *“The Free Lunch is Over”*），CPU 被迫转向多核并受限于阿姆达尔定律。

接棒算力增长的是面向大规模数据并行的 GPU。NVIDIA 首席科学家 Bill Dally 在 HotChips 主题演讲（Slide 07）中总结了 GPU 单芯片推理峰值（以 Int8 TOPS 计）在十年间实现**超过 $1000\times$ 缩放**的真实轨迹：

| 发布年份 | GPU 型号 | 关键架构特性 | 单芯片推理算力指标（TOPS） | 相对 K20X 倍率 |
| :---: | :--- | :--- | :---: | :---: |
| 2012 | **K20X** | 标量 FP32 | $3.94$ | $1.0\times$ |
| 2015 | **M40** | Maxwell 标量优化 | $6.84$ | $1.7\times$ |
| 2016 | **P100** | FP16 / DP4A 点积指令 | $21.20$ | $5.4\times$ |
| 2017 | **V100** | 首代 Tensor Core（HMMA） | $125.00$ | $31.7\times$ |
| 2019 | **Q8000** | Int8 Tensor Core（IMMA） | $261.00$ | $66.2\times$ |
| 2020 | **A100** | 2:4 结构化稀疏 Tensor Core | $1248.00$ | $316.8\times$ |
| 2022 | **H100** | FP8 Transformer Engine | $4000.00$ | **$1015.2\times$** |

<div class="formula-card">
<div class="box-label">Bill Dally 千倍算力增益的四因子乘积拆解（Slide 07）</div>

半导体工艺微缩（从 $28\text{ nm} \to 16\text{ nm} \to 7\text{ nm} \to 5\text{ nm}$）在十年间仅贡献了约 $2.5\times$ 增益，真正撑起千倍跃迁的是体系结构与数值格式协同设计：

$$\underbrace{16\times}_{\text{低精度数值格式}} \times \underbrace{12.5\times}_{\text{专用矩阵指令 (DP4/HMMA/IMMA)}} \times \underbrace{2.5\times}_{\text{制程微缩}} \times \underbrace{2\times}_{\text{2:4 结构化稀疏}} = \mathbf{1000\times}$$

结论明确：**没有 GPU 的架构级并行扩展，就没有大语言模型的规模化演进**（There is no LLM scaling without GPU scaling）。

</div>

### 1.3 专用矩阵硬件与内存墙的双重剪刀差

![计算算力、DRAM 带宽与片间互联的二十年剪刀差](/assets/slides/lec05/slide-18.jpg)

现代 GPU 的演化进一步制造了两条极度悬殊的性能鸿沟（Slide 16–18）：

1. **矩阵乘（Matmul）vs 非矩阵乘（Non-matmul）的 $10\times$ 以上算力鸿沟（Slide 16–17）**：
   - 早期研究者（如 Larsen & McAllister 的 *Fast Matrix Multiplies using Graphics Hardware*）只能通过把 4 个浮点数塞进像素 `RGBA` 通道、将纹理格式改为硬件原生 `ABGR_EXT`（提速约 $40\%$）、全屏渲染甚至调低显示器刷新率（提速约 $10\%$）等图形学 hack 在着色器上跑矩阵乘；
   - 自 Volta（V100）与 Turing 起，NVIDIA 引入专用矩阵乘加电路 **Tensor Core**。在 `P100` 之前，矩阵乘与普通浮点运算均处于 $\sim 10\text{ TFLOP/s}$ 同一水平；到 `H100` 上，Tensor Core BF16 稠密算力飙升至 **$989\text{ TFLOP/s}$**，而普通 FP32/非矩阵乘算力仅约 **$60\text{–}67\text{ TFLOP/s}$**，两者拉开**超过 $10\times$ 差距**（`Matmul` 极快，`exp` / `LayerNorm` / 逐元素算子极慢）。
2. **算力 vs 显存带宽的“内存墙”（RISELab *AI and Memory Wall*，Slide 18）**：
   - 1996–2023 年间，**硬件峰值算力**（HW FLOPS）暴涨 **$60{,}000\times$**（每两年 $3.0\times$）；
   - **片外显存带宽**（DRAM / HBM BW）仅增长 **$100\times$**（每两年 $1.6\times$）；
   - **芯片间互联带宽**（Interconnect BW）仅增长 **$30\times$**（每两年 $1.4\times$）。

<div class="formula-card">
<div class="box-label">补全推导 · 非矩阵乘算子的阿姆达尔瓶颈（Amdahl's Law for Non-Matmul Ops）</div>

假设某层神经网络的总浮点运算量中，矩阵乘占比例 $1 - \alpha$，非矩阵乘算子（Softmax、Norm、激活）仅占极小比例 $\alpha$。若 Tensor Core 相对标量/向量 ALU 的加速比为 $S = \frac{P_{\text{matmul}}}{P_{\text{non-matmul}}}$（在 H100 BF16 上 $S \approx \frac{989}{67} \approx 14.8$），则非矩阵乘算子在**总执行时间**中的实际占比为：

$$f_{\text{time, non-matmul}} = \frac{\alpha / P_{\text{non-matmul}}}{(1-\alpha)/P_{\text{matmul}} + \alpha / P_{\text{non-matmul}}} = \frac{S \cdot \alpha}{(1 - \alpha) + S \cdot \alpha}$$

代入 $S = 15$ 与看似微不足道的 $\alpha = 5\%$：

$$f_{\text{time, non-matmul}} = \frac{15 \times 0.05}{0.95 + 0.75} = \frac{0.75}{1.70} \approx \mathbf{44.1\%}$$

仅占 **5% FLOPs** 的非矩阵乘算子，即便完全不考虑 HBM 带宽瓶颈，单靠算力剪刀差就会吞噬 **44%** 的运行时间！若再叠加上低算术强度导致的显存受限，占比将超过 80%。

</div>

### 交互实验：将硬件规格映射至真实训练集群账本

下面的交互账本基于 H100 SXM5（BF16 稠密峰值 `989 TFLOP/s`、`80 GB` HBM3、设定 `45% MFU`）实时核算训练耗时与显存墙边界：

<div class="interactive-widget" data-widget="cs336-accounting"></div>

<div class="intuition-box">
<div class="box-label">动手实验：观察算力利用率与 HBM 容量墙的真实代价</div>

1. **定位单卡 HBM 容量临界点**：固定 Token 量为 `1.0 T`，将参数量从 `4 B` 拖到 `5 B`。按生产级混合精度 `16 B/参数` 计算，4B 占 `64 GB` 尚可装入单卡 80GB HBM（预留激活值空间），到 `5 B` 即触达 `80 GB` 物理天花板，必须切分到多卡（参见 [Lecture 7 ZeRO/FSDP](../lec07-parallelism-collectives/)）；
2. **体会集群吞吐扩展**：固定参数量 `70 B`、Token 量 `15.0 T`，将卡数从 `64 卡` 拉升至 `2048 卡`，观察训练时长如何按卡数反比压缩，并思考若因未做分块/融合导致 MFU 从 45% 跌至 15%，同等时间需多投入 **3 倍 GPU 集群成本**。

</div>

---

## 2. GPU 与 TPU 微架构深度解剖

### 2.1 CPU 与 GPU 的根本设计分野

![CPU 低延迟架构 vs GPU 高吞吐架构](/assets/slides/lec05/slide-08.jpg)

CPU 与 GPU 面对的物理硅片面积预算相同，但优化目标截然相反（Slide 08）：

| 对比维度 | CPU（低延迟处理器） | GPU（高吞吐处理器） |
| :--- | :--- | :--- |
| **优化目标** | **Latency（低延迟）**：让单个线程尽可能快地结束 | **Throughput（高吞吐）**：最大化单位时间处理的数据总量 |
| **晶体管面积分配** | 大量面积投入复杂控制逻辑（分支预测、乱序执行、投机执行）与大容量多级缓存，仅配置少量强 ALU | 大幅精简分支预测与单核缓存，将绝大多数硅片面积铺满海量小型 ALU 与专用矩阵单元 |
| **隐藏访存延迟的手段** | 依靠超大片上 Cache 尽量**避免**主存未命中 | 允许单线程承受数百周期显存等待，靠**海量常驻线程零开销切换**填满计算流水线 |

### 2.2 GPU 执行单元与 SIMT 线程调度模型

![GPU 计算执行单元解剖：GA100 与 SM 内部结构](/assets/slides/lec05/slide-09.jpg)

以讲义展示的 **NVIDIA GA100 完整芯片（7nm TSMC，裸片面积约 $826\text{ mm}^2$，含划片道 $836.66\text{ mm}^2$）** 为例，整块 GPU 芯片包含 **8 个 GPC、64 个 TPC、128 个 SM**（商用 A100 启用其中 **108 个 SM**），全片具备 8192 个 FP32 单元、4096 个 FP64 单元与 48 MB L2 缓存（分两个 24 MiB 分区，连接 6144-bit HBM2e 总线）。

深入单个 **流式多处理器（SM, Streaming Multiprocessor）** 内部（Slide 09），它包含 4 个对称处理分区（Sub-partitions）：
- **前端与调度**：共享 L1 指令缓存 $\to$ 每分区独立 L0 指令缓存 + **Warp 调度器（Warp Scheduler）** + 指令分派单元；
- **寄存器文件（Register File）**：每分区 $16{,}384 \times 32\text{-bit} = 64\text{ KB}$，单个 SM 总计 **$256\text{ KB}$**，所有活跃线程上下文直接常驻其中；
- **计算管线**：大量标量 **流式处理器（SP / CUDA Core）**（INT32、FP32、FP64）、专用 **Tensor Core**（矩阵乘加）、**LD/ST 单元**（访存）与 **SFU（Special Function Unit）**（执行 `sin`、`cos`、`exp`、`rsqrt` 等超越函数）；
- **片上高速存储**：底部为 4 个分区共享的可配置 **L1 数据缓存 / 共享内存（Shared Memory）**（GA100 为 $192\text{ KB/SM}$，Hopper H100 增至 $256\text{ KB/SM}$）。

![GPU 软件执行模型：Thread、Block 与 Warp](/assets/slides/lec05/slide-11.jpg)

软件执行抽象与硬件执行单元之间存在精确的三层映射（Slide 11, 15）：

1. **线程（Thread）**：执行计算的基本逻辑单元。所有线程运行相同指令流、处理不同数据，即 **SIMT（Single Instruction, Multiple Threads）** 模型；
2. **线程束（Warp）**：硬件调度与执行的最小物理粒度——始终由 **32 个连续编号的线程** 组成。同一 Warp 内 32 个线程按锁步方式执行同一条指令；
3. **线程块（Block / CTA）**：由若干线程组成的协作组（例如 256 线程的 Block 拆分为 8 个 Warp）。每个 Block 被整体调度并绑定在**同一个 SM** 上直至执行结束，块内线程共享同一块片上 Shared Memory 并支持栅栏同步（`__syncthreads()`）。

**GPU 模型的三大工程优势（Slide 15）**：
- **天然横向扩展**：对计算密集型并行负载，只需在芯片上堆叠更多相互独立的 SM 即可线性扩算力；
- **相对直观的 SIMT 编程抽象**：开发者以单线程标量视角编写逻辑，由硬件指令解码器与 Warp 调度器自动映射到海量核心；
- **极轻量级线程切换**：所有驻留 Warp 的寄存器上下文均保存在片上 Register File 中（无需像 CPU 那样把上下文压栈到内存），当某 Warp 发起 HBM 读取停顿时，Warp 调度器在**单周期内零开销切换**到其他已就绪 Warp 执行。

### 2.3 存储层次、物理延迟与逻辑作用域

![GPU 存储层次与实测周期延迟表](/assets/slides/lec05/slide-10.jpg)

GPU 的存储体系严格遵循“越靠近 SM 越快且越贵，越远离 SM 容量越大且越慢”的物理层级（Slide 10, 12）。片上 **SRAM**（Shared Memory / Cache）单位字节造价约是片外 **DRAM**（Global Memory / HBM）的 **$100\times$**，但访问速度快约 **$8\times$** 以上（延迟与带宽均领先一个数量级）：

| 存储层级 | 物理位置 | 典型延迟（Table IV, cycles） | CUDA 逻辑作用域 | 硬件管理特征 |
| :--- | :--- | :---: | :--- | :--- |
| **寄存器（Registers）** | SM 分区内部 | $\sim 1$ | **每线程私有（Per-thread）** | 编译器静态分配；超量会溢出至慢速 Local Memory（实为 DRAM） |
| **共享内存（Shared Memory）** | SM 内部 SRAM | **$23$（Load）/ $19$（Store）** | **每线程块共享（Per-block）** | 程序员显式可控的片上暂存器（Scratchpad） |
| **L1 缓存（L1 Cache）** | SM 内部 SRAM（与 SMEM 共池） | **$33$** | SM 局部硬件透明缓存 | 硬件自动缓存全局/本地访存 |
| **L2 缓存（L2 Cache）** | GPU 裸片中央（全芯片共享） | **$200$** | 全芯片所有 SM 共享 | 硬件一致；A100 为 40–48 MB，H100 为 50 MB |
| **全局显存（Global Memory / HBM）** | 紧邻 GPU 裸片的堆叠内存芯片 | **$290$** | **全网格共享（Per-grid）** + Host 通信 | 大容量（80–192 GB），但带宽相对算力极度稀缺 |

<div class="intuition-box">
<div class="box-label">跨 Block 通信铁律（Slide 12）</div>

线程访问私有寄存器与块内 Shared Memory 极快，但 **Shared Memory 对其他 Block 不可见**。任何需要跨 Block 传递或归约的数据，都必须写回并重新读取慢速的 Global Memory（且通常需要跨越 Kernel 启动边界或借助 L2/原子操作完成同步）。因此，设计高性能算法的核心就是尽可能让数据复用封闭在单个 Block 的寄存器与 Shared Memory 生命周期内。

</div>

### 2.4 横向对比：NVIDIA GPU vs Google TPU

![H100 与 TPU v5p 微架构组件映射与规模对比](/assets/slides/lec05/slide-14.jpg)

从顶层系统视角看，GPU、TPU 及其他 AI 加速器遵循完全相同的核心结构：**轻量级控制单元 + 巨型高速矩阵乘法单元 + 高速分层存储**（Slide 13–14）。两者的根本差异在于**控制调度哲学**与**芯片粒度权衡**：

```text
+------------------------------------------+     +------------------------------------------+
|     NVIDIA GPU (H100 / B200)             |     |      Google TPU (v5p / v6e Trillium)     |
|   海量独立 SM · SIMT 硬件 Warp 实时切换    |     |  极少巨型核心 · XLA 静态编译器确定性流水线   |
+------------------------------------------+     +------------------------------------------+
|  全芯片: 132 SM (H100) / 148+ SM (B200)   |     |  全芯片: 2 TensorCores (v5p)              |
|  +------------------------------------+  |     |  +------------------------------------+  |
|  | 单个 SM (4 个对称子分区):            |  |     |  | 单个 TPU TensorCore:               |  |
|  | [Warp Scheduler x4] (零开销硬件切换) |  |     |  | [Scalar Unit] + [SMEM]             |  |
|  |   每 SM 驻留高达 64 Warps (2048 线程) |  |     |  |   (轻量级控制"CPU", 无硬件 Warp 切换) |  |
|  |   每 Warp = 32 线程 SIMT 锁步执行   |  |     |  |                                    |  |
|  | [Register File: 256 KB/SM]         |  |     |  | [VPU (Vector Unit)]                |  |
|  | [CUDA Cores + SFU]                 |  |     |  |   SIMD 向量 ALU + VRegs (256 KB)    |  |
|  | [Tensor Core x4] (WGMMA / tcgen05) |  |     |  |   执行激活/Softmax 并给 MXU 喂数     |  |
|  | * B200 新增 [TMEM: 256 KB/SM]       |  |     |  | [MXU x4 per TC] (128x128 / 256x256)|  |
|  |   专用张量累加内存, 缓解寄存器压力    |  |     |  |   巨型脉动阵列 (Systolic Array)      |  |
|  | [L1 Cache / SMEM: 256 KB (H100)]   |  |     |  | [VMEM Scratchpad: 128 MB (v5p)]    |  |
|  +------------------------------------+  |     |  +------------------------------------+  |
|                   |                      |     |                   |                      |
|         [L2 Cache: 50+ MB 硬件一致]       |     |       (无硬件透明 L1/L2, 全显式 DMA)     |
|                   |                      |     |                   |                      |
|         [HBM3 / HBM3e] (3.35 - 8.0 TB/s) |     |         [HBM] (高带宽片外主存)           |
|  互联: NVLink 4/5 (0.9-1.8 TB/s)+NVSwitch|     |  互联: 2D/3D Torus ICI (片间直连无交换机) |
+------------------------------------------+     +------------------------------------------+
```

**组件功能映射与 H100 vs TPU v5p 精确硬件参数对比**（引自 Slide 14 / [`jax-ml.github.io/scaling-book/gpus/`](https://jax-ml.github.io/scaling-book/gpus/)）：

| GPU 组件 | TPU 组件 | 核心定位 | H100 全芯片规格 | TPU v5p 全芯片规格 |
| :--- | :--- | :--- | :---: | :---: |
| **Streaming Multiprocessor (SM)** | **Tensor Core** | 容纳各子单元的基础计算核 | $132$ | $2$ |
| **Warp Scheduler** | **VPU (Vector Unit)** | 向量/SIMD 控制与算术发射槽 | $528$ | $8$ |
| **CUDA Core** | **VPU ALU** | 通用标量/SIMD 算术逻辑单元 | 高度分散于 132 SM | 集中于 VPU 向量阵列 |
| **SMEM (L1 Cache)** | **VMEM** | 紧贴计算单元的高速片上存储 | $32\text{ MB}$ | **$128\text{ MB}$** |
| **Registers** | **Vector Registers (VRegs)** | 紧贴 ALU 的寄存器容量 | **$32\text{ MB}$** | $256\text{ kB}$ |
| **Tensor Core** | **MXU (Matrix Multiply Unit)** | 专用矩阵乘法引擎 | $528$（小型分散） | $8$（$128\times 128$ 巨型脉动阵列） |
| **HBM (aka GMEM)** | **HBM** | 高带宽、大容量片外主存 | $80\text{ GB}$ / $3.35\text{ TB/s}$ | $95\text{ GB}$ / $2.76\text{ TB/s}$ |

**两大深层设计权衡**：
1. **无 Warp，纯块级静态流水线（No warps, just blocks）**：GPU 靠海量 SM 和硬件 Warp 调度器在运行期动态隐藏延迟，适合动态路由（如不均衡 MoE）、变长序列与复杂自定义控制流；TPU 彻底移除 Warp 调度器与硬件缓存一致性电路，省出的硅片面积全部投入巨型 **MXU 脉动阵列**（v4/v5p 为 $128\times 128$，v6e Trillium 扩至 $256\times 256$）与高达 $128\text{ MB}$ 的软件显式暂存器 **VMEM**，由 **XLA 编译器**在编译期静态对齐 DMA 预取与 MXU/VPU 流水线，在大 Batch 规整矩阵乘上具备极高确定性与性价比，但对碎片化非矩阵算子更敏感；
2. **多芯片组网架构**：GPU 采用 **NVLink + NVSwitch** 构成胖树/全互联高带宽域（B200 NVLink 5 双向带宽达 $1.8\text{ TB/s}$，支持 NVL72 全域互联）；TPU 将 **ICI 片间高速链路** 集成在芯片内直接连成 **2D / 3D Torus 环面拓扑**（无需昂贵外置交换机），天然适配 Ring/Torus AllReduce 与流水线并行（详见 [Lecture 7–8 分布式并行](../lec07-parallelism-collectives/)）。

<div class="takeaway">

**Part 1 核心结论（Slide 19）**：GPU 依靠 SIMT 大规模并行扩展算力，且矩阵乘算力的增长速度远超显存带宽与普通标量算力。一切高性能算法与核函数设计的起点，都是**敬畏存储层次**——将热点计算锁在寄存器与片上 SRAM 中复用，最大限度减少对 HBM 的往返搬运。

</div>

---

## 3. 屋顶线模型与代际脊点精确核算

### 3.1 方阵乘法的反直觉性能曲线

![方阵乘法在 GPU 上的实测吞吐曲线与三大悬念](/assets/slides/lec05/slide-20.jpg)

即便是形式最简单的方阵乘法 $C = A B$（$A, B \in \mathbb{R}^{N \times N}$），在真实 GPU 上的实测算力（`TF/s`）随边长 $N$ 变化的曲线（Slide 20，引自 `thonking.ai`）也呈现出三个反直觉特征：
1. **左侧缓慢爬坡（$N < 512$）**：矩阵越大，实测吞吐越高——由 **算术强度**（Compute Intensity）主导；
2. **中右侧分裂为多条平行分层带**：相邻整数维度（如 $N=2047$ 与 $N=2048$）性能竟可相差数倍——由 **分块对齐**（Tiling & Alignment）主导；
3. **每条带内部存在周期性锯齿骤降**：尺寸刚好加 1（如 $1792 \to 1793$）吞吐瞬间暴跌——由 **波次量化**（Wave Quantization）主导。

### 3.2 Roofline 模型与脊点（Ridge Point）数学推导

![屋顶线模型：访存受限斜坡区与计算受限平顶区](/assets/slides/lec05/slide-21.jpg)

**屋顶线模型（Roofline Model，Slide 21）** 将任意算子在硬件上的可达吞吐上界表示为计算天花板与带宽天花板的最小值：

<div class="formula-card">
<div class="box-label">Roofline 性能上界与脊点（Ridge Point）定义</div>

设算子的总浮点运算量为 $F$（FLOPs），片外显存（HBM）总读写字节数为 $B_{\text{mem}}$（Bytes），硬件峰值算力为 $P_{\text{peak}}$（FLOP/s），片外显存带宽为 $\beta_{\text{mem}}$（Byte/s）。

1. **算术强度（Operational / Arithmetic Intensity, AI）**：每从片外显存搬运 1 字节数据所执行的浮点运算次数：
   $$\text{AI} = \frac{F}{B_{\text{mem}}} \quad [\text{FLOP/B}]$$
2. **执行时间下界与可达吞吐**：
   $$T_{\min} = \max\left(\frac{F}{P_{\text{peak}}},\; \frac{B_{\text{mem}}}{\beta_{\text{mem}}}\right) \implies \text{Perf}_{\max} = \frac{F}{T_{\min}} = \min\Big(P_{\text{peak}},\; \text{AI} \times \beta_{\text{mem}}\Big)$$
3. **脊点（Ridge Point, $I_{\text{ridge}}$）**：计算时间恰好等于访存时间时的临界算术强度：
   $$\frac{F}{P_{\text{peak}}} = \frac{B_{\text{mem}}}{\beta_{\text{mem}}} \iff I_{\text{ridge}} = \frac{P_{\text{peak}}}{\beta_{\text{mem}}} \quad [\text{FLOP/B}]$$

- 当 $\text{AI} < I_{\text{ridge}}$ 时，算子落在左侧斜坡，处于 **访存受限（Memory-Bound）** 状态（如稀疏矩阵乘、逐元素激活、单样本自回归 Decode）；
- 当 $\text{AI} \ge I_{\text{ridge}}$ 时，算子越过脊点进入右侧平顶，处于 **计算受限（Compute-Bound）** 状态（如大 Batch 稠密 GEMM）。

</div>

### 3.3 主流芯片各精度代际脊点精确对照

将各代 NVIDIA GPU 的稠密峰值算力与 HBM 带宽代入 $I_{\text{ridge}} = P_{\text{peak}} / \beta_{\text{HBM}}$，可得工程选型与优化的硬基准：

| GPU 型号 | HBM 带宽 $\beta_{\text{HBM}}$ | BF16 稠密峰值 / 脊点 $I_{\text{ridge}}$ | FP8 稠密峰值 / 脊点 $I_{\text{ridge}}$ | MXFP4 稠密峰值 / 脊点 $I_{\text{ridge}}$ |
| :--- | :---: | :---: | :---: | :---: |
| **A100 SXM4 (80GB)** | $2.039\text{ TB/s}$ | $312\text{ TFLOP/s}$ / **$153.0\text{ FLOP/B}$** | — | — |
| **H100 SXM5 (80GB)** | $3.35\text{ TB/s}$ | $989.5\text{ TFLOP/s}$ / **$295.4\text{ FLOP/B}$** | $1979\text{ TFLOP/s}$ / **$590.7\text{ FLOP/B}$** | — |
| **B200 (Blackwell)** | $8.0\text{ TB/s}$ | $2250\text{ TFLOP/s}$ / **$281.3\text{ FLOP/B}$** | $4500\text{ TFLOP/s}$ / **$562.5\text{ FLOP/B}$** | $9000\text{ TFLOP/s}$ / **$1125.0\text{ FLOP/B}$** |

> **关键硬件洞见**：从 A100 到 H100，BF16 脊点几乎翻倍（$153 \to 295\text{ FLOP/B}$）；Blackwell B200 凭借 $8.0\text{ TB/s}$ HBM3e 将 BF16 脊点小幅回拉至 $281.3\text{ FLOP/B}$，但一旦开启 **FP8** 或 **MXFP4**，脊点立即飙升至 **$562.5$** 与 **$1125\text{ FLOP/B}$**。同样地，开启 **2:4 结构化稀疏**会使峰值算力翻倍而 HBM 权重读写减半不完全对等，脊点进一步抬高——因此低精度与稀疏性**仅对重度 Compute-Bound 的大矩阵乘有效**。

<div class="formula-card">
<div class="box-label">补全推导 · 矩阵乘法何时 Compute-Bound？为什么自回归 Decode 必然 Memory-Bound？</div>

考虑线性层矩阵乘 $C = A B$，其中输入激活 $A \in \mathbb{R}^{M \times K}$（$M$ 为总 Token 数 = Batch $\times$ SeqLen），权重 $B \in \mathbb{R}^{K \times N}$，输出 $C \in \mathbb{R}^{M \times N}$，每个元素占 $b$ 字节（BF16 下 $b = 2$）。

- **总计算量**：$F = 2 M N K\text{ FLOPs}$；
- **最低 HBM 访存量（读 $A, B$ 写 $C$ 各一次）**：$B_{\text{mem}} = b (MK + KN + MN)\text{ Bytes}$；
- **宏观算术强度**：
  $$\text{AI}_{\text{GEMM}} = \frac{2 M N K}{b(MK + KN + MN)} = \frac{2}{b} \cdot \frac{1}{\frac{1}{N} + \frac{1}{M} + \frac{1}{K}}$$

检验两种极端工况（以 BF16 $b=2$ 为例，$\frac{2}{b} = 1$）：
1. **大方阵 / 训练与 Prefill 阶段（$M = N = K$）**：
   $$\text{AI} = \frac{N}{3b} = \frac{N}{6}$$
   要越过 H100 的 BF16 脊点 $295.4\text{ FLOP/B}$，单是宏观尺寸就要求 $N \ge 6 \times 295.4 \approx \mathbf{1772}$！这就是 Slide 20 中 $N < 512$ 处于爬坡区的数学根源。
2. **单请求自回归 Decode 阶段（$M = 1$，且 $K, N \gg 1$，即 GEMV）**：
   $$\text{AI} = \frac{2}{b} \cdot \frac{1}{1 + \frac{1}{N} + \frac{1}{K}} \approx \frac{2}{b} = \mathbf{1\text{ FLOP/B}} \ll 295.4\text{ FLOP/B}$$
   在 H100 上，单请求 Decode 的算术强度仅 $1\text{ FLOP/B}$，算力利用率不足 $1 / 295.4 \approx \mathbf{0.34\%}$，必须靠增大 Batch Size（使 $M \gtrsim b \cdot I_{\text{ridge}} / 2 \approx 295$）或权重量化（降低 $b$）才能拉升吞吐（详见 [Lecture 10 LLM 推理系统](../lec10-inference/)）。

</div>

---

## 4. GPU 性能优化六大核心法则与底层访存数学

Slide 22 确立了决定 GPU 性能的 6 个核心机制：**控制流发散、低精度计算、算子融合、重计算、合并访存、分块**。除第 1 项属于 SIMT 执行流水线效率外，其余 5 项全部直指同一目标——**把算子推过 Roofline 脊点，彻底摆脱 Memory-Bound**。

### 4.1 法则 1：控制流发散（Control Divergence）

![Warp 内条件分支导致的 SIMT 串行执行开销](/assets/slides/lec05/slide-23.jpg)

由于同一个 Warp 内的 32 个线程在每个时钟周期必须发射同一条指令（Slide 23），一旦代码中出现依赖线程 ID 或输入数据的分支分歧（例如 `if (threadIdx.x < 4) { A; B; } else { X; Y; } Z;`）：

1. 硬件必须激活 `if` 分支线程掩码执行 `A; B;`，同时强制其余 28 个线程静默空转；
2. 再翻转掩码激活 `else` 分支线程执行 `X; Y;`，先前 4 个线程静默空转；
3. 直到所有线程在分支终点重新汇聚（Reconverge），才恢复全 Warp 并行执行 `Z;`。

**工程准则**：控制流发散会导致有效吞吐直接减半甚至暴跌至 $1/32$。编写 CUDA / Triton 核函数时，应尽量让条件判断以 **Warp（32 线程）为整数倍对齐**，或使用无分支的算术掩码（如 `pred * val` / `tl.where`）替代深层嵌套分支。

### 4.2 法则 2：低精度计算与混合精度前沿（FP16 / BF16 / MXFP8 / MXFP4）

**核心第一性原理（Slide 24）**：数据位宽越窄，需要从 HBM 搬运的比特数越少，且同面积硅片可容纳更多倍的低精度乘加电路。

#### （1）逐元素算子的算术强度定量对比：ReLU（Slide 25）

对长度为 $n$ 的向量计算 $\text{ReLU}(x) = \max(0, x)$：
- **FP32（4 Bytes/elem）**：每次操作 1 次读（$x$）+ 1 次写（输出）= $8\text{ Bytes}$，1 次比较运算（$1\text{ FLOP}$）$\implies$ 访存开销 **$8\text{ Bytes/FLOP}$**（$\text{AI} = 0.125\text{ FLOP/B}$）；
- **FP16 / BF16（2 Bytes/elem）**：1 次读 + 1 次写 = $4\text{ Bytes}$，仍为 $1\text{ FLOP}$ $\implies$ 访存开销 **$4\text{ Bytes/FLOP}$**（$\text{AI} = 0.25\text{ FLOP/B}$）。

即便对纯 Memory-Bound 的逐元素算子，仅将存储精度减半即可直接带来接近 **$2\times$** 的实测提速。

#### （2）Tensor Core 混合精度数据流与算子精度三分法（Slide 26）

![Tensor Core 混合精度累加与各算子精度需求分类](/assets/slides/lec05/slide-26.jpg)

现代混合精度训练在 Tensor Core 内部采用 **16-bit 输入乘法 $\to$ FP32 累加器（FP32 Accumulator）$\to$ FP32 / 16-bit 输出** 的数据流，兼顾 16-bit 带宽优势与 32-bit 累加稳定性。不同算子对数值位宽的敏感度分为三类：

| 算子类别 | 代表算子 | 核心数值需求 | 推荐计算精度 |
| :--- | :--- | :--- | :--- |
| **矩阵乘与有界逐元素** | `Matmul`, `relu`, `tanh`, `add`, `sub`, `mul` | 高吞吐、低带宽 | **FP16 / BF16（或 FP8）** |
| **大尺度归约（Reduction）** | `sum`, `softmax`, `LayerNorm`, `RMSNorm` | **高尾数精度（Precision）**，防止大数吃小数产生舍入漂移 | **FP32 累加** |
| **指数级放大算子与损失** | `exp`, `log`, `pow`, `Loss`（满足 $\lvert f(x)\rvert \gg \lvert x\rvert$） | **宽动态范围（Range / 指数位）**，防止上溢 `Inf` 或下溢归零 | **FP32（至少 BF16）** |

#### （3）低精度前沿：FP8、Blackwell MXFP8 与 MXFP4（Slide 27–29）

![FP8 位宽权衡与 Blackwell MXFP8 微缩块浮点](/assets/slides/lec05/slide-27.jpg)

当位宽压缩至 8-bit 乃至 4-bit 时，指数位（动态范围）与尾数位（精度）的权衡极为苛刻。以讲义 Slide 27 中对实数 $\approx 0.395$ 的真实二进制编码为例：

| 格式 | 位宽布局 `(S, E, M)` | 示例二进制位串 | 解码实数值 | 缩放机制与工程定位 |
| :--- | :---: | :--- | :---: | :--- |
| **FP16** | `(1, 5, 10)` | `0 \| 01101 \| 1001010011` | `0.395264` | 尾数精、动态范围窄，易溢出 |
| **BF16** | `(1, 8, 7)` | `0 \| 01111101 \| 1001010` | `0.394531` | 与 FP32 同动态范围，常规混合精度主力 |
| **FP8 E4M3** | `(1, 4, 3)` | `0 \| 0101 \| 101` | `0.40625` | 尾数更丰富，传统用于前向激活与权重 |
| **FP8 E5M2** | `(1, 5, 2)` | `0 \| 01101 \| 10` | `0.375` | 指数更宽，传统 Per-tensor FP8 用于梯度 |
| **MXFP8**（Blackwell） | 数据 `E4M3` + 缩放 `E8M0` | 每 **32 个连续元素**共享 1 个 `E8M0` 缩放因子 | $2^{k} \cdot v_{\text{E4M3}}$ | 细粒度块缩放吸收离群值，使前反向均可使用高精度 **E4M3** |
| **MXFP4 / NVFP4**（Slide 29） | 数据 `E2M1` + 缩放 `E4M3` | 每 **16 个连续元素**共享 1 个 `E4M3` 缩放因子 | 仅 **16 个离散值**：$\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$ | 极低比特推理与前沿训练，靠 16-elem 高精度 `E4M3` 缩放因子维持分布逼近 |

![MXFP8 生产级训练中的异构精度分布与转置重量化流水线](/assets/slides/lec05/slide-28.jpg)

**Blackwell MXFP8 的核心工程难题：转置不再平凡（Transposes are now nontrivial，Slide 27–28）**。
- 在传统 Per-tensor 量化中，整张矩阵共享单一标量缩放因子，转置 $X^\top$ 无需重新量化；
- 但在 MXFP8 中，每 32 个沿**内积归约方向**连续的元素共享一个 `E8M0` 缩放因子：
  - **前向 `FPROP`**（$Y = X W^\top$）：激活 $X$ 与权重 $W$ 均按行（rowwise）每 32 元素量化为 MXFP8，输出 BF16；
  - **数据梯度 `DGRAD`**（$dX = dY \cdot W$）：上游梯度 $dY$ 按行量化，但权重 $W$ 必须沿列方向做内积，因此需要单独执行 **`transpose & quantize`**（按列重新分组量化）；
  - **权重梯度 `WGRAD`**（$dW = dY^\top X$）：激活 $X$ 与上游梯度 $dY$ **两者都必须单独执行 `transpose & quantize`** 按列重分组量化，并以 FP32 输出送往优化器更新 Master Weights；
- 此外，如 Slide 28（[`arxiv.org/html/2506.08027v2`](https://arxiv.org/html/2506.08027v2)）所示，并非整个 Transformer 块都跑在 MXFP8 上：**仅 $Q/K/V$ 投影、Output `Projection`、MLP `FC1`/`FC2` 使用 MXFP8**；而 `LayerNorm`、`BMM1`（$QK^\top$）、`Softmax`、`BMM2`（$PV$）、残差 `Add` 与激活函数 `Act Func` 仍保留在 **BF16**。工程上必须将 `transpose & quantize` 融合进前序算子的 Epilogue 中以掩盖额外读写开销。

### 4.3 法则 3：算子融合（Operator Fusion）

![未融合内核反复往返 HBM vs 融合内核单次读写](/assets/slides/lec05/slide-31.jpg)

当计算速度远高于数据搬运带宽时（Slide 30 引自 Horace He `horace.io/brrr_intro.html` 的算力扩增而带宽不变示意图），如果对同一批数据连续施加多个逐点操作，朴素（Eager）执行会为每个操作启动独立 CUDA Kernel，将中间结果反复写回 HBM 再读回（Slide 31）。

**定量案例：计算 $y = \sin^2 x + \cos^2 x$（Slide 32–33）**。
在 PyTorch Eager 模式下，FX 计算图将其拆为 5 个独立逐点 Kernel：`sin = sin(x)` $\to$ `p1 = sin**2` $\to$ `cos = cos(x)` $\to$ `p2 = cos**2` $\to$ `y = p1 + p2`。

<div class="formula-card">
<div class="box-label">补全推导 · 非融合 5 Kernel vs TorchInductor 融合 1 Kernel 的 HBM 访存量</div>

设输入向量 $x$ 长度为 $N$、每元素占 $b$ 字节：

1. **朴素非融合执行（5 次 Kernel 启动）**：
   - `sin(x)`：读 $x$、写 `sin`（$2Nb$）；
   - `sin**2`：读 `sin`、写 `p1`（$2Nb$）；
   - `cos(x)`：读 $x$、写 `cos`（$2Nb$）；
   - `cos**2`：读 `cos`、写 `p2`（$2Nb$）；
   - `p1 + p2`：读 `p1, p2`、写 `y`（$3Nb$）；
   - **总 HBM 搬运量**：$(2 + 2 + 2 + 2 + 3) Nb = \mathbf{11 Nb\text{ Bytes}}$（若某实现缓存 `x` 在 L2 命中一次仍需 $10 Nb$），外加 5 次 Kernel Launch 开销。
2. **`torch.compile` / TorchInductor 自动融合（1 次 Kernel 启动，Slide 33）**：
   - 每个线程将 `x[i]` 读入寄存器一次，连续算完 `sin`, `pow2`, `cos`, `pow2`, `add`，仅将最终结果 `y[i]` 写回 HBM 一次；
   - **总 HBM 搬运量**：$\mathbf{2 Nb\text{ Bytes}}$。

算子融合使 HBM 搬运量直降 **$5.5\times$**（在纯 Memory-Bound 区间直接换来近 **$5.5\times$ 端到端提速**）。规整的逐元素融合可由编译器 `torch.compile` 自动完成；但跨越矩阵乘与归约的复杂融合（如 FlashAttention），则需算法级重构。

</div>

### 4.4 法则 4：重计算（Recomputation / Activation Checkpointing）

![堆叠三层 Sigmoid：丢弃中间激活并在反向重算，将 HBM 读写从 8 次压至 5 次](/assets/slides/lec05/slide-36.jpg)

在反向传播（Slide 34，CS221 计算图示例 $\text{Loss}(x, y, \mathbf{w}) = (\mathbf{w}\cdot\phi(x) - y)^2$）中，常规做法是在前向传播中缓存全部中间激活值（如 `score`、`residual`），供反向链式法则计算局部雅可比。

但在 Memory-Bound 算子上，**缓存并读回中间激活的 HBM 代价远高于重新计算它**。以 Slide 35–36（引自 PyTorch AOTAutograd 最小割最优重计算）中**串联堆叠 3 层 `sigmoid`** 为例：

| 执行策略 | 前向 HBM 读写 | 反向 HBM 读写 | 总 HBM 读写次数 | 中间激活显存 |
| :--- | :--- | :--- | :---: | :---: |
| **传统缓存激活（Slide 35）** | 读 `x`（1）+ 写 `s2, s1, out`（3）= **4** | 读 `s2, s1, dout`（3）+ 写 `dx`（1）= **4** | **$8$ 次** | 需存 `s2, s1` |
| **丢弃激活 + 反向重算（Slide 36）** | 读 `x`（1）+ 写 `out`（1）= **2** | 读 `x, dout`（2），片上重算 `s2, s1` + 写 `dx`（1）= **3** | **$5$ 次（降至 $5/8$）** | **$0$** |

<div class="formula-card">
<div class="box-label">补全推导 · 一般 $k$ 层串行逐元素链的重计算访存比</div>

将上述分析推广至 $k$ 层串联的廉价逐元素算子（如 $k$ 层 `sigmoid` / `gelu` 链，$k \ge 2$）：
- **传统缓存方案**：前向读 1 次写 $k$ 次（$k-1$ 个中间激活 + 1 个最终输出），反向读 $k$ 次写 1 次，合计 HBM 访存 **$2k + 2$ 次**；
- **融合重计算方案**：前向读 1 次写 1 次（2 次），反向读输入与上游梯度共 2 次、片上重算全部 $k-1$ 个中间激活、写输入梯度 1 次（3 次），合计 HBM 访存恒为 **$5$ 次**！

两者访存量之比为 $\frac{5}{2k + 2}$：当 $k = 3$ 时为 $5/8$；当 $k = 10$ 时降至 $5/22 \approx 22.7\%$。在 FLOPs 过剩而 HBM 带宽稀缺的现代 GPU 上，**扔掉廉价算力来换取减少昂贵访存，不仅省显存，反而跑得更快**。

</div>

### 4.5 法则 5：DRAM 突发模式、全局合并访存与片上 Bank 冲突

![DRAM 突发段机制与 Warp 内 32 线程合并访存](/assets/slides/lec05/slide-38.jpg)

#### （1）DRAM 突发模式与全局合并访存（Slide 37–39）

片外 DRAM / HBM 并非按单字节随机寻址返回数据，而是由物理电容阵列按整行激活并拷贝至 **读出放大器**（Sense Amplifier），再以连续的 **突发段**（Burst Sections）高速送出（Slide 37）。在现代 NVIDIA GPU 上，全局显存与 L2 缓存之间以 **$128\text{ B}$ 缓存行**（由 4 个 **$32\text{ B}$ 扇区 Sector** 构成）为粒度传输。

因为同一个 Warp 的 32 个连续编号线程在硬件上**同时发射同一条加载指令**（Slide 38）：
- **完全合并访存（Coalesced）**：若 32 个线程读取连续的 `float32`（$4\text{ B}$）地址，总计 $32 \times 4\text{ B} = 128\text{ B}$，恰好对齐 **1 个 $128\text{ B}$ 缓存行**，硬件仅发出 **1 次内存事务**，带宽利用率 **$100\%$**；
- **非合并跨步访存（Uncoalesced，Slide 39）**：对按 **行优先**（Row-major）存储的矩阵，若同一 Warp 内不同线程负责不同行并沿行步进（相邻线程地址间距 Stride $= N \ge 32$），则 32 个线程落入 **32 个互不相同的缓存行**。硬件被迫发起 **32 次独立事务**，从显存搬运 $32 \times 128\text{ B} = 4096\text{ B}$ 却仅使用其中 $128\text{ B}$，**有效带宽暴跌至 $1/32$**（$3.125\%$）！

**编程铁律**：始终让最内层连续线程索引 `threadIdx.x` 对应张量在内存中**最内层步长为 1 的连续维度**。

#### （2）深度扩展：Shared Memory 32-Bank 冲突数学推导与消除

数据进入片上 Shared Memory 后，同样存在并行访存陷阱。为支持一个 Warp 内 32 个线程同周期并发读写，Shared Memory 在物理上被切分为 **32 个独立存储体（Banks）**，以连续 **$4\text{ Bytes}$（32-bit 字）** 轮询交错映射：

$$\text{Bank ID} = \left\lfloor \frac{\text{Byte Address}}{4} \right\rfloor \bmod 32$$

- **0 冲突（Conflict-Free）**：同一周期内 32 个线程落在 32 个不同 Bank，或多线程访问完全相同的地址（触发硬件广播 Broadcast），仅需 **1 拍**完成；
- **$k$-路冲突（$k$-way Bank Conflict）**：若 $k$ 个线程命中同一 Bank 的**不同地址**，控制器必须将其**串行化为 $k$ 个连续周期**，片上带宽跌至 $1/k$。

**典型陷阱（列读取 / 矩阵转置）**：在 Shared Memory 中声明 `float tile[32][32];`：
- **按行读** `tile[r][threadIdx.x]`：相邻线程地址差 $4\text{ B}$，命中 Bank `0, 1, ..., 31`，**0 冲突**；
- **按列读** `tile[threadIdx.x][c]`：相邻两行同一列相距 $32 \times 4 = 128\text{ B}$，即 $\Delta\text{Bank} = 32 \equiv 0 \pmod{32}$——32 个线程**全部撞进同一个 Bank**，触发最恶劣的 **32-way Bank Conflict**！

**两种工业级消除方案**：
1. **Padding 填充**：声明 `float tile[32][33];`，每行多补 1 个 `float`（$4\text{ B}$），行跨度变为 $33 \equiv 1 \pmod{32}$，列读取的 32 个线程均匀散落至全部 32 个 Bank，实现 **0 冲突**；
2. **XOR 异或交织（Swizzle）**：CUTLASS 与 Triton 在配合 Tensor Core / TMA `128 B` 向量化布局时，不浪费额外 SRAM 空间，而是通过 `col_swizzled = col ^ (row & mask)` 对地址高位进行异或重映射，同时保持 16B 对齐并彻底消除 Bank 冲突。

### 4.6 法则 6：分块（Tiling）、内存对齐与波次量化

![分块矩阵乘法：将数据载入共享内存按阶段复用](/assets/slides/lec05/slide-41.jpg)

#### （1）分块原理与数学收益推导（Slide 40–42）

朴素矩阵乘 $P = M \cdot N$（$M, N \in \mathbb{R}^{N \times N}$）存在双重浪费（Slide 40）：访存不合并，且每个输入元素会被不同线程从全局显存**重复读取 $N$ 次**（总全局读取 $2N^3$ 个元素）。

**分块（Tiling，Slide 41）** 将大矩阵切分为尺寸为 $T \times T$ 的子块，每个线程块负责计算一个 $T \times T$ 的输出分块，沿内积维度分阶段（Phases）推进：
1. 线程块内全部线程协作将当前阶段子块 $M_{i,k}$ 与 $N_{k,j}$ 以**完全合并访存**的方式读入 Shared Memory；
2. 栅栏同步后，所有线程直接在片上 Shared Memory 中完成该子块对应的乘加并累加到局部寄存器 $P_{i,j}$；
3. 循环加载下一阶段子块 $k+1$，直至遍历完整个内积维度后将最终 $P_{i,j}$ 写回 HBM。

<div class="formula-card">
<div class="box-label">补全推导 · 分块矩阵乘的全局访存缩减倍率与单块算术强度（Slide 42）</div>

1. **方阵分块（$N \times N$ 矩阵，采用 $T \times T$ Tile）**：
   - **非分块版本**：输出有 $N^2$ 个元素，每个元素需读 $N$ 个 $M$ 元素与 $N$ 个 $N$ 元素，每个输入元素从 HBM 被读 **$N$ 次**，总全局读取元素数 $= 2N^3$；
   - **分块版本**：共有 $(N/T)^2$ 个输出块，每个输出块沿 $K$ 维经历 $N/T$ 个阶段，每阶段从 HBM 读入 $2T^2$ 个输入元素，因此总全局读取元素数为：
     $$\left(\frac{N}{T}\right)^2 \cdot \frac{N}{T} \cdot 2T^2 = \frac{2N^3}{T}$$
     每个输入元素仅从 HBM 被读取 **$\frac{N}{T}$ 次**（块内在 Shared Memory 中复用 $T$ 次），**全局显存访问量直接缩减 $T$ 倍！**
2. **一般矩形分块（CTA 输出块尺寸 $B_M \times B_N$，内积步长 $B_K$，每元素 $b$ 字节）**：
   - 每个内积阶段从 HBM/L2 加载 $A$ 块（$B_M B_K$）与 $B$ 块（$B_K B_N$），搬运字节数 $b(B_M + B_N)B_K$；
   - 该阶段产出 $2 B_M B_N B_K$ 次浮点运算；
   - **单分块算术强度**为（$B_K$ 恰好消去）：
     $$\text{AI}_{\text{tile}} = \frac{2 B_M B_N B_K}{b (B_M + B_N) B_K} = \frac{2 B_M B_N}{b (B_M + B_N)}$$
   - 当取正方形分块 $B_M = B_N = T$ 时，$\text{AI}_{\text{tile}} = \mathbf{\frac{T}{b}}$。例如 $T = 256$、BF16（$b=2$）给出单块 $\text{AI}_{\text{tile}} = 128\text{ FLOP/B}$；再叠加 **L2 Cache 跨 SM 复用（Threadblock Swizzling / TMA Multicast）** 带来 $2\text{–}4\times$ 的外部 Tile 共享，即可稳稳跨越 H100（`295 FLOP/B`）与 B200（`281 FLOP/B`）的脊点！

</div>

#### （2）揭秘方阵乘法曲线与 `nanoGPT` 提速 25% 之谜（Slide 43–48）

2023 年 2 月，Andrej Karpathy 在优化 `nanoGPT` 时发现（Slide 45）：仅仅把词表大小从 `50257` 增大到 `50304`（最接近的 64 的倍数），虽然增加了无用维度，却带来了 **约 25% 的端到端提速**。结合 Slide 43–48，我们可以彻底拆解这背后的三大现实约束：

![按维度整除性 K 分层的方阵乘法吞吐与对齐/非对齐 Tile 布局](/assets/slides/lec05/slide-47.jpg)

1. **分块量化（Tile Quantization，Slide 43）**：
   - 假设核函数使用 $128 \times 128$ 线程块分块。当矩阵为 $256 \times 256$ 时，启动 $2 \times 2 = 4$ 个块，有效计算占比 $100\%$；当列数仅多出 1 列变成 $256 \times 257$ 时，硬件被迫启动 $2 \times 3 = 6$ 个块，额外 2 个块的 $127/128$ 算力全部空耗在越界填充区，有效计算率瞬间跌至 $\frac{256 \times 257}{256 \times 384} \approx 66.9\%$；
   - 制约 Tile 尺寸选择的三要素：**合并访存要求、SM 有限的 Shared Memory 容量、矩阵维度整除性**。
2. **内存对齐（Memory Alignment，Slide 44, 47）**：
   - DRAM 以突发段传输，当矩阵维度无法被对齐粒度整除时，Tile 边界会撕裂突发段（*“Two Bad Tiles”*），无法走入 `128-bit` 向量化与最高占有率的 Tensor Core 核函数路径，只能回退到慢速非对齐内核；
   - Slide 47 左图清晰展示了这一分层：仅被 $K=2$ 整除的尺寸被锁死在 $<100\text{ TF/s}$ 的底线；$K=8$ 抬升至 $100\text{–}150\text{ TF/s}$；$K=16$ 跃升至 $180\text{–}240\text{ TF/s}$；只有满足 $K=32$（以及 Tensor Core 偏好的 $64/128$ 倍数，如 `50257 -> 50304`）才能命中顶部 $>250\text{ TF/s}$ 的 *“One Nice Tile”* 快速路径。
3. **波次量化（Wave Quantization，Slide 48）**：

![A100 上 1792 到 1793 触发的波次量化断崖](/assets/slides/lec05/slide-48.jpg)

   - 为什么同一分层带内会在 $N = 1792 \to 1793$ 出现断崖下跌？以配备 **$108$ 个 SM** 的 A100 与 **$256 \times 128$ 输出 Tile** 为例（假设每 SM 同时驻留 1 个 Tile）：
     - **$N = 1792$**：$\frac{1792}{256} \times \frac{1792}{128} = 7 \times 14 = \mathbf{98\text{ tiles}} \le 108\text{ SMs}$ $\implies$ 全部 98 个 Tile 在 **1 个波次（1 Wave）** 内同时算完；
     - **$N = 1793$**：$\lceil 1793/256 \rceil \times \lceil 1793/128 \rceil = 8 \times 15 = \mathbf{120\text{ tiles}} > 108\text{ SMs}$ $\implies$ 前 108 个 Tile 占满第 1 波，剩余仅 **12 个 Tile** 强行拉起第 2 个完整波次（期间 **96 个 SM 完全空转**，第 2 波利用率仅 $12 / 108 = 11.1\%$），总耗时瞬间接近翻倍！

<div class="intuition-box">
<div class="box-label">工程实战检查表（Shape & Layout Checklist）</div>

1. **维度对齐**：词表大小 `vocab_size`、隐藏维度 `d_model`、MLP 宽度与 Batch 尺寸优先补齐为 **64 或 128 的倍数**（如 `50257 -> 50304`），确保命中最高吞吐的向量化 Tensor Core 路径；
2. **波次满载**：估算 $\lceil M/B_M \rceil \times \lceil N/B_N \rceil$ 是否略微溢出目标 GPU 的 SM 数整数倍（A100 为 `108`、H100 为 `132`）；若出现严重尾部波次浪费，可调整 Tile 形状或采用 Split-K / Persistent Kernel 填平空闲 SM；
3. **消除片上冲突**：Shared Memory 存在列读取或转置时，使用 Padding 或 XOR Swizzle 避免 32-way Bank Conflict。

</div>

<div class="takeaway">

**Part 2 优化三大纲领（Slide 49）**：让深度学习负载在 GPU 上高速运行的全部技术可归结为三条主线——① **减少显存访问次数**（合并访存 Coalescing + 算子融合 Fusion）；② **把数据复用留在片上共享内存**（分块 Tiling）；③ **用充裕算力或可控精度换取稀缺带宽**（低精度量化 Quantization + 重计算 Recomputation）。

</div>

---

## 5. 融会贯通：FlashAttention 的算法与系统全拆解

### 5.1 实测悖论：多算 13% FLOPs，为何端到端快 5.7 倍？

![FlashAttention 实测对比：GPT-2 注意力耗时、FLOPs 与 HBM 读写量](/assets/slides/lec05/slide-50.jpg)

Dao et al. 提出的 **FlashAttention**（Slide 50）完美印证了 Part 1 与 Part 2 的全部法则。下表为 GPT-2 注意力层在 A100 上的实测对比：

| 指标 | 标准 PyTorch Attention | FlashAttention | 变化倍数 |
| :--- | :---: | :---: | :---: |
| **总计算量（GFLOPs）** | $66.6$ | **$75.2$** | 反而增加 $+12.9\%$ |
| **HBM 显存读写量（GB）** | $40.3$ | **$4.4$** | **暴降 $9.2\times$** |
| **运行耗时（ms）** | $41.7$ | **$7.3$** | **端到端提速 $5.7\times$** |

从 Slide 50 左侧耗时柱状图可见：标准 PyTorch 实现中，两次 `Matmul`（$QK^\top$ 与 $PV$）本身耗时极短，**绝大部分时间都被 `Mask`、`Softmax`、`Dropout` 反复读写 HBM 所吞噬**。FlashAttention 论文一语道破核心手法：*“We apply two established techniques (**tiling**, **recomputation**) to overcome the technical challenge of computing exact attention in sub-quadratic HBM accesses.”*——**用略微增加的片上重计算 FLOPs，换取 HBM 访存量近一个数量级的骤降**。

### 5.2 标准 Attention 的 $\Theta(N^2)$ 显存墙

![A100 三级存储金字塔与 FlashAttention QKV 分块示意图](/assets/slides/lec05/slide-52.jpg)

在 A100 存储金字塔中（Slide 52），带宽与容量呈剧烈反比：**片上 SRAM**（$19\text{ TB/s}$，$20\text{ MB}$）$\gg$ **片外 HBM**（$1.5\text{ TB/s}$，$40\text{ GB}$）$\gg$ **CPU DRAM**（$12.8\text{ GB/s}$，$>\!1\text{ TB}$）。

设单头注意力输入 $Q, K, V \in \mathbb{R}^{N \times d}$（序列长度 $N$，每头维度 $d$）。标准注意力（Slide 51）按三步启动独立 Kernel，并将 $N \times N$ 中间矩阵完整物化（Materialize）在 HBM 中：

1. 读 $Q, K$（$2Nd$），算 $S = QK^\top \in \mathbb{R}^{N \times N}$，**写 $S$ 回 HBM**（$N^2$）；
2. **读回 $S$**（$N^2$），算 $P = \text{softmax}(S) \in \mathbb{R}^{N \times N}$，**写 $P$ 回 HBM**（$N^2$）；
3. **读回 $P$ 与 $V$**（$N^2 + Nd$），算 $O = PV$，写 $O$ 回 HBM（$Nd$）。

合计 HBM 读写元素总量高达：

$$\text{HBM IO}_{\text{standard}} = 4N^2 + 4Nd = \Theta(N^2)$$

矩阵乘法本身很容易通过 Tiling 消除中间落盘，但**真正的算法障碍在于夹在两次矩阵乘之间的行级 Softmax**：为了数值稳定减去整行最大值并除以整行指数和，它看似依赖整行所有 $N$ 个元素，如何做到逐块（Tile-by-tile）独立计算？

### 5.3 在线 Softmax 与输出重缩放的严格代数证明

![传统安全 Softmax（3 遍扫描）vs 在线 Softmax（2 遍流式更新）](/assets/slides/lec05/slide-53.jpg)

突破口来自 Milakov & Gimelshein (2018) 提出的 **Online Softmax（在线归一化计算，Slide 53）**：

- **传统安全 Softmax（Algorithm 2，3 遍遍历）**：
  1. 第 1 遍扫描求全局最大值 $m_V = \max_{k=1}^V x_k$；
  2. 第 2 遍扫描累加归一化分母 $d_V = \sum_{j=1}^V e^{x_j - m_V}$；
  3. 第 3 遍扫描逐元素输出 $y_i = e^{x_i - m_V} / d_V$。
- **在线 Softmax（Algorithm 3，合并前两遍）**：初始化 $m_0 \gets -\infty, \; d_0 \gets 0$，单遍遍历 $j = 1 \dots V$：
  $$m_j \gets \max(m_{j-1}, x_j), \qquad d_j \gets d_{j-1} \cdot e^{m_{j-1} - m_j} + e^{x_j - m_j}$$

<div class="formula-card">
<div class="box-label">补全证明 · 在线 Softmax 缩并递推与 FlashAttention 分块输出重缩放的代数精确性</div>

**第一步：数学归纳证明在线分母 $d_j = \sum_{k=1}^{j} e^{x_k - m_j}$**。
- 基础情形 $j = 1$：$m_1 = x_1$，$d_1 = 0 \cdot e^{-\infty} + e^{x_1 - m_1} = e^{x_1 - m_1}$，成立。
- 归纳假设对 $j - 1$ 有 $d_{j-1} = \sum_{k=1}^{j-1} e^{x_k - m_{j-1}}$。则第 $j$ 步更新满足（利用指数缩并 Telescoping Sum）：
  $$d_j = \left(\sum_{k=1}^{j-1} e^{x_k - m_{j-1}}\right) e^{m_{j-1} - m_j} + e^{x_j - m_j} = \sum_{k=1}^{j-1} e^{x_k - m_j} + e^{x_j - m_j} = \sum_{k=1}^{j} e^{x_k - m_j}$$
  且由于 $m_j \ge m_{j-1}$，修正因子 $e^{m_{j-1} - m_j} \in (0, 1]$，全程**绝不发生指数上溢**！

**第二步：推广至分块注意力输出重缩放（Slide 54）**。
将某一行查询向量 $q$ 与键分块 $K^{(1)}, K^{(2)}$ 的局部内积得分记为 $S^{(1)}, S^{(2)}$，对应值分块为 $V^{(1)}, V^{(2)}$。
- 算完第 1 块后，记局部最大值 $m^{(1)} = \max(S^{(1)})$，未归一化权重 $\tilde{P}^{(1)} = \exp(S^{(1)} - m^{(1)})$，局部和 $l^{(1)} = \sum \tilde{P}^{(1)}$，当前暂定输出为：
  $$O^{(1)} = \frac{1}{l^{(1)}} \tilde{P}^{(1)} V^{(1)}$$
- 读入第 2 块，算得块局部最大值 $m_{\text{blk}}^{(2)} = \max(S^{(2)})$，块内未归一化权重 $\tilde{P}^{(2)} = \exp(S^{(2)} - m_{\text{blk}}^{(2)})$ 与局部和 $l_{\text{blk}}^{(2)} = \sum \tilde{P}^{(2)}$。更新运行最大值 $m_{\text{new}} = \max(m^{(1)}, m_{\text{blk}}^{(2)})$，全局精确分母为：
  $$l_{\text{new}} = e^{m^{(1)} - m_{\text{new}}} l^{(1)} + e^{m_{\text{blk}}^{(2)} - m_{\text{new}}} l_{\text{blk}}^{(2)}$$
- 合并两块的精确全局输出为：
  $$\begin{aligned} O_{\text{new}} &= \frac{1}{l_{\text{new}}} \Big( \exp(S^{(1)} - m_{\text{new}}) V^{(1)} + \exp(S^{(2)} - m_{\text{new}}) V^{(2)} \Big) \\ &= \frac{1}{l_{\text{new}}} \Big( e^{m^{(1)} - m_{\text{new}}} \underbrace{\tilde{P}^{(1)} V^{(1)}}_{=\, l^{(1)} O^{(1)}} + e^{m_{\text{blk}}^{(2)} - m_{\text{new}}} \tilde{P}^{(2)} V^{(2)} \Big) \\ &= \frac{e^{m^{(1)} - m_{\text{new}}} l^{(1)}}{l_{\text{new}}} O^{(1)} + \frac{e^{m_{\text{blk}}^{(2)} - m_{\text{new}}}}{l_{\text{new}}} \tilde{P}^{(2)} V^{(2)} \end{aligned}$$

（注：Slide 54 配图中略写了最大值偏移项 $e^{m^{(1)} - m_{\text{new}}}$ 以突出分母重缩放结构 $O^{(2)} = \frac{l^{(1)}}{l^{(2)}} O^{(1)} + \frac{A^{(2)}}{l^{(2)}} V^{(2)}$；在 **FlashAttention-2** 实现中，内层循环甚至不每次除以 $l_{\text{new}}$，而是持续维护未归一化分子 $\tilde{O}_{\text{new}} = e^{m^{(1)} - m_{\text{new}}} \tilde{O}^{(1)} + e^{m_{\text{blk}}^{(2)} - m_{\text{new}}} \tilde{P}^{(2)} V^{(2)}$，**直到全部内层分块算完、写回 HBM 前才做一次最终除法 $\tilde{O}_{\text{final}} / l_{\text{final}}$**，进一步省去内层循环的标量除乘开销。）

</div>

### 5.4 FlashAttention 全流程与 HBM I/O 复杂度严格证明

![FlashAttention 前向传播全流程：HBM 仅存 QKV 与 O，中间矩阵全留在 SRAM](/assets/slides/lec05/slide-54.jpg)

将 Tiling（分块）、Operator Fusion（片上融合 `exp`）与 Online Softmax（缩并重缩放）合而为一，便得到完整的 FlashAttention 前向算法（Slide 54）。所有 $S^{(j)}, A^{(j)}, l^{(j)}$ 均留在橙色 **SRAM** 中瞬时计算与消耗，**绝不落盘 HBM**。

<div class="formula-card">
<div class="box-label">定理证明 · FlashAttention 的 HBM I/O 复杂度为 $\Theta(N^2 d^2 / M)$</div>

设片上 SRAM 容量为 $M$（以元素个数计），且满足典型硬件条件 $d \ll M \ll Nd$。

1. **分块尺寸设定（验证 SRAM 容量约束）**：
   - 将 $K, V$ 沿序列维切分为大小 $B_c = \left\lceil \frac{M}{4d} \right\rceil$ 的列块：$K_j, V_j \in \mathbb{R}^{B_c \times d}$ 共占 $2 B_c d \approx \frac{M}{2}$；
   - 将 $Q, O$ 沿序列维切分为大小 $B_r = \min\left(\left\lceil \frac{M}{4d} \right\rceil,\; d\right)$ 的行块：$Q_i, O_i \in \mathbb{R}^{B_r \times d}$ 共占 $\le \frac{M}{2}$，同时片上局部得分矩阵 $S_{ij} \in \mathbb{R}^{B_r \times B_c}$ 占 $B_r B_c \le d \cdot \frac{M}{4d} = \frac{M}{4}$。
   - 全部活跃工作集之和均安全容纳于 SRAM 容量 $M$ 内。
2. **HBM 访存量精确统计（FlashAttention-1 外层 $K,V$ / 内层 $Q,O$）**：
   - 外层循环遍历 $T_c = \left\lceil \frac{N}{B_c} \right\rceil$ 个 $K_j, V_j$ 块，整个过程读完 $K, V$ 各 1 次，消耗 $2Nd$；
   - 每轮外层循环中，内层循环遍历全部 $T_r = \left\lceil \frac{N}{B_r} \right\rceil$ 个 $Q_i, O_i$ 块，对每个块读入 $Q_i, O_i$ 并写回更新后的 $O_i$（忽略 $\Theta(N)$ 的统计量 $m, l$），单轮内层循环合计访问 $\Theta(Nd)$；
   - 外层共执行 $T_c$ 轮，因此总 HBM 读写元素数为：
     $$\text{HBM IO}_{\text{FA}} = \Theta\big(T_c \cdot Nd\big) = \Theta\left(\frac{N}{B_c} \cdot Nd\right) = \Theta\left(\frac{N^2 d}{M / (4d)}\right) = \mathbf{\Theta\left(\frac{N^2 d^2}{M}\right)}$$
3. **数量级验证**：取常见头维度 $d = 64$、有效片上 SRAM 容量 $M \approx 10^5$ 元素，则相对标准 Attention $\Theta(N^2)$ 的系数缩减为 $\frac{d^2}{M} \approx \frac{4096}{100000} \approx \mathbf{0.04}$，与 Slide 50 实测 HBM 读写从 $40.3\text{ GB}$ 骤降至 $4.4\text{ GB}$（缩小 $9.2\times$）高度吻合！

</div>

**反向传播机制（Slide 54 补充）**：FlashAttention 在前向传播中彻底丢弃了 $\Theta(N^2)$ 的 $S$ 与 $P$ 矩阵，仅向 HBM 保存长度仅为 $\Theta(N)$ 的逐行归一化对数分母统计量 $L_i = m_i + \log l_i$；反向核函数通过 **逐块重计算**（Tile-by-tile Recomputation）在 SRAM 内现场还原 $S_{ij}$ 与 $P_{ij}$ 并完成梯度累加，使前反向全程保持 $\Theta(N)$ 显存占用与 $\Theta(N^2 d^2 / M)$ 访存复杂度。

### 5.5 从 FlashAttention-1 到 FlashAttention-4 的硬件协同演进

| 代际 | 目标硬件 | 核心算法与微架构突破 |
| :--- | :--- | :--- |
| **FlashAttention-1** (2022) | Ampere (A100) | 首创 SRAM 分块 + Online Softmax + 反向重计算，将 HBM I/O 降至 $\Theta(N^2 d^2 / M)$；外层循环 $K, V$，内层循环 $Q, O$ |
| **FlashAttention-2** (2023) | Ampere (A100) | **调换循环顺序（外层 $Q$、内层 $K, V$）**，使输出 $O_i$ 全程驻留寄存器仅写回 HBM 一次，消除 $T_c$ 倍输出读写；延迟除以 $l$ 减少非矩阵乘 FLOPs；沿序列维并行提升低头数 SM 占用率 |
| **FlashAttention-3** (2024) | Hopper (H100) | 结合 **WGMMA** 异步矩阵指令与 **TMA** 硬件张量搬运引擎，实现 **Producer / Consumer Warp 特化**（异步取数与 WGMMA + Softmax 重叠流水）；引入块量化与非相干处理（Incoherent Processing）原生支持 **FP8** |
| **FlashAttention-4** (2025/2026) | Blackwell (B200) | 针对 B200 矩阵乘算力翻倍而 SFU 超越函数（`exp2`）吞吐未同步翻倍的新剪刀差：采用 **`tcgen05` + `TMEM`** 将 $P, O$ 累加器卸出通用寄存器，并用 FMA 单元软件多项式模拟部分 `exp2`，重新打平 Tensor Core 与 Softmax 流水线 |

<div class="takeaway">

**全讲总结（Slide 55）**：硬件驱动大模型规模扩展，而底层硅片与存储层次细节决定了哪些算法能真正扩展、哪些会卡死在内存墙前。围绕 **Tensor Core 矩阵乘密度** 与 **最小化数据搬运**，系统性地运用合并访存、分块、算子融合、低精度与重计算，就能构建出比肩甚至超越原生库的高性能算子。下一步可进入 [Lecture 6：Profiling 与 Triton 核函数](../lec06-kernels-triton/) 亲手剖析与编写融合核，或在 [Assignment 2](../asst2-systems/) 中实现完整的 FlashAttention-2。

</div>

---

## 6. 深度推导与硬件工程自测题

{% details 自测题 1：B200 Roofline 脊点与单分块最小边长下限核算 %}
**问题**：已知 NVIDIA B200 的 BF16 稠密峰值算力为 $2250\text{ TFLOP/s}$，FP8 稠密峰值算力为 $4500\text{ TFLOP/s}$，HBM3e 带宽为 $8.0\text{ TB/s}$。
1. 分别计算 B200 在 BF16 与 FP8 下的 Roofline 脊点 $I_{\text{ridge}}$（单位 `FLOP/B`）。
2. 假设某矩阵乘核函数将 $T \times T$ 的正方形输入分块载入片上共享内存（暂不计输出写回与跨 SM 的 L2 缓存复用）。要使单分块自身算术强度达到 Roofline 脊点，在 BF16 与 FP8 下所需的最小分块边长 $T$ 各是多少？为什么现实中单个 SM 无法直接将 $T$ 设得如此之大？工程上如何解决？

**解答**：
1. **脊点计算**：
   - BF16：$I_{\text{ridge}}(\text{BF16}) = \frac{2250 \times 10^{12}}{8.0 \times 10^{12}} = \mathbf{281.25\text{ FLOP/B}}$；
   - FP8：$I_{\text{ridge}}(\text{FP8}) = \frac{4500 \times 10^{12}}{8.0 \times 10^{12}} = \mathbf{562.5\text{ FLOP/B}}$。
2. **最小分块边长 $T$**：
   - 由第 4.6 节推导，正方形分块 $B_M = B_N = T$ 的单块算术强度为 $\text{AI}_{\text{tile}} = \frac{T}{b}$：
   - **BF16（$b = 2$）**：$\frac{T}{2} \ge 281.25 \implies T \ge \mathbf{562.5}$（对齐至 64 倍数需 $T = 576$）；
   - **FP8（$b = 1$）**：$\frac{T}{1} \ge 562.5 \implies T \ge \mathbf{562.5}$（算力翻倍使脊点翻倍，但每元素字节数减半，两者恰好抵消，所需元素级边长 $T$ 保持不变！）。
   - **物理上限与工程解法**：若取 $T = 576$，单个 $576 \times 576$ 的 FP32 输出累加分块就需 $576^2 \times 4\text{ B} \approx 1.33\text{ MB}$，远超单个 SM 的寄存器文件（$256\text{ KB}$）与 Shared Memory 容量。工业界通过三项手段协同突破：
     1. 单个 CTA 取 SM 可容纳上限（如 $128 \times 256$），利用 **L2 Cache 跨 SM 复用**（通过 Threadblock Swizzling 与 Hopper/Blackwell CTA Cluster TMA Multicast 使同一输入块被多个 SM 共享，将真实 HBM 访存再降 $4\text{–}8\times$）；
     2. 在 B200 上利用 **2-SM CTA Pair（双 SM 协同 `tcgen05`）** 与每 SM $256\text{ KB}$ 专用 **TMEM** 承载大尺寸累加器；
     3. 确保全局矩阵维度 $M, N, K$ 足够大以维持宏观算术强度远高于脊点。
{% enddetails %}

{% details 自测题 2：Shared Memory 32-Bank 冲突（half 精度）与 A100 波次量化计算 %}
**问题**：
1. 某 CUDA 核函数在 Shared Memory 中声明半精度数组 `__shared__ half smem[32][64];`（`half` 占 $2\text{ Bytes}$）。当一个 Warp（32 个线程 `tid = 0..31`）同时读取 `smem[tid][0]` 时，会发生几路 Bank 冲突？若改为 `smem[32][65]`、`smem[32][66]`、`smem[32][72]` 分别会发生几路冲突？
2. 在拥有 $108$ 个 SM 的 A100 上采用 $128 \times 256$ 输出 Tile（每 SM 同驻 1 个 CTA），计算方阵乘法 $N \times N$ 在 $N = 1536, 1537, 1792, 1793$ 下的 Tile 总数、波次数及最后一波 SM 利用率。

**解答**：
1. **Bank 冲突精确计算**：Shared Memory 共 32 个 Bank，每个 Bank 宽 **$4\text{ Bytes}$**（每 2 个相邻 `half` 共享 1 个 Bank），地址映射为 $\text{Bank} = \lfloor \text{byte\_addr} / 4 \rfloor \bmod 32$：
   - **`smem[32][64]`**：行跨度 $64 \times 2 = 128\text{ B} = 32$ 个 4B-word，相邻两行跨度 $32 \equiv 0 \pmod{32}$，全部 32 线程撞入 Bank 0 $\implies$ **32-way Bank Conflict**；
   - **`smem[32][65]`**：行跨度 $65 \times 2 = 130\text{ B}$，$\lfloor 130 \cdot \text{tid} / 4 \rfloor = \lfloor 32.5 \cdot \text{tid} \rfloor$：`tid = 0, 1` 同落 Bank 0，`tid = 2, 3` 同落 Bank 1，……，`tid = 30, 31` 同落 Bank 15 $\implies$ **2-way Bank Conflict**，且破坏了 4B/16B 对齐（无法执行向量化加载或 `ldmatrix`）；
   - **`smem[32][66]`**：行跨度 $66 \times 2 = 132\text{ B} = 33$ 个 4B-word，$33 \equiv 1 \pmod{32}$，32 个线程依次命中 Bank `0..31` $\implies$ **0 冲突（Conflict-Free）**（但仅 4B 对齐，不满足 16B 对齐）；
   - **`smem[32][72]`**（补 8 个 `half` = 16B 保持 `float4` 向量化对齐）：行跨度 $72 \times 2 = 144\text{ B} = 36$ 个 4B-word，$\gcd(36, 32) = 4 \implies$ 仍有 **4-way Bank Conflict**。这正是现代 CUTLASS / Triton 核函数放弃单纯 Padding、转用 **XOR Swizzle** 布局的根本原因。
2. **波次量化核算**（Tile 尺寸 $128 \times 256$）：
   - **$N = 1536$**：Tile 数 $= 12 \times 6 = 72 \le 108 \implies$ **1 Wave**，SM 利用率 $= 72/108 = \mathbf{66.7\%}$；
   - **$N = 1537$**：Tile 数 $= \lceil 1537/128 \rceil \times \lceil 1537/256 \rceil = 13 \times 7 = 91 \le 108 \implies$ 仍为 **1 Wave**，SM 利用率升至 $84.3\%$，但 **Tile Quantization 无用填充占比** 从 $0\%$ 跃升至 $1 - \frac{1537^2}{91 \times 128 \times 256} \approx \mathbf{20.8\%}$；
   - **$N = 1792$**：Tile 数 $= 14 \times 7 = 98 \le 108 \implies$ **1 Wave**，SM 利用率 $= 98/108 = \mathbf{90.7\%}$；
   - **$N = 1793$**：Tile 数 $= 15 \times 8 = 120 > 108 \implies$ **2 Waves**，第 2 波仅运行 $120 - 108 = 12$ 个 Tile，最后一波 SM 利用率暴跌至 $12/108 = \mathbf{11.1\%}$，总耗时接近翻倍。
{% enddetails %}

{% details 自测题 3：算子融合与重计算的精确 HBM 访存优化核算 %}
**问题**：考虑一段包含 $k$ 个连续逐元素非线性层的残差前导网络 $h_0 = x, \; h_i = \sigma(h_{i-1})\;(i = 1, \dots, k)$，张量元素总数为 $N$，精度为 BF16（每元素 $2\text{ B}$）。假设所有算子均完全受限于 HBM 带宽（$\beta = 3.35\text{ TB/s}$），忽略核函数启动延迟。
1. 在 PyTorch Eager 模式（不融合、缓存全部中间激活）下，完成 1 次前向 + 1 次反向共需搬运多少字节 HBM 数据？
2. 若对前向与反向分别实施算子融合（保留全部中间激活），搬运量降为多少？
3. 若进一步开启**激活重计算**（仅在 HBM 保存输入 $x$ 与输出 $h_k$，反向时在寄存器/SRAM 中重算 $h_1, \dots, h_{k-1}$），搬运量降为多少？在 $k = 4$ 时相比 Eager 模式的理论加速比是多少？

**解答**：
1. **Eager 不融合 + 缓存激活**：
   - 前向 $k$ 个 Kernel，每个读 1 写 1 $\implies 2k \cdot (2N) = 4kN\text{ Bytes}$；
   - 反向 $k$ 个 Kernel，每个读激活 $h_{i-1}$（或 $h_i$）与上游梯度 `dh_i` 共 2 次、写 `dh_{i-1}` 1 次，共 3 次读写 $\implies 3k \cdot (2N) = 6kN\text{ Bytes}$；
   - **合计**：$\mathbf{10kN\text{ Bytes}}$（$5k$ 次张量读写）。
2. **前后向分别融合 + 仍缓存中间激活（Slide 35 模型）**：
   - 前向 1 个融合 Kernel：读 `x`（1）+ 写 $h_1, \dots, h_k$（$k$）$= k + 1$ 次；
   - 反向 1 个融合 Kernel：读 $h_1, \dots, h_{k-1}, dh_k$（$k$）+ 写 `dx`（1）$= k + 1$ 次；
   - **合计**：$(2k + 2) \cdot 2N = \mathbf{(4k + 4)N\text{ Bytes}}$（在 $k=3$ 时恰为 Slide 35 的 $8$ 次读写）。
3. **融合 + 激活重计算（Slide 36 模型）**：
   - 前向融合 Kernel：读 `x`（1）+ 写 `h_k`（1）$= 2$ 次；
   - 反向融合 Kernel：读 `x, dh_k`（2）+ 写 `dx`（1）$= 3$ 次；
   - **合计**：$5 \cdot 2N = \mathbf{10N\text{ Bytes}}$（恒为 $5$ 次张量读写，与层数 $k$ 无关！）。
   - 当 $k = 4$ 时，Eager 搬运 $40N\text{ B}$，融合+重计算仅搬运 $10N\text{ B}$，**理论带宽加速比高达 $4.0\times$**（相比仅融合缓存的 $20N\text{ B}$ 仍再提速 **$2.0\times$**）。
{% enddetails %}

{% details 自测题 4：FlashAttention-2 循环序优势与在线 Softmax 手算数值验算 %}
**问题**：
1. 在 FlashAttention-2 中，外层循环改为遍历 $Q_i$（共 $T_r = \lceil N / B_r \rceil$ 块），内层循环遍历 $K_j, V_j$（共 $T_c = \lceil N / B_c \rceil$ 块）。试写出 FlashAttention-2 前向传播的 HBM 读写元素总量表达式（忽略 $\Theta(N)$ 的统计量 $m, l$），并说明为何比 FlashAttention-1（外层 $K, V$ / 内层 $Q, O$）更快。
2. 设某一行注意力局部得分为两块：$S^{(1)} = [100, 102]$，$S^{(2)} = [104, 100]$，对应值向量 $V^{(1)} = [1, 3]^\top$，$V^{(2)} = [2, 4]^\top$。手算验证 FlashAttention-2 未归一化累加 + 最终一次性除法所得结果与全局 Safe Softmax 精确相等。

**解答**：
1. **FlashAttention-2 访存量与并行优势**：
   - 外层循环共 $T_r$ 轮：每轮开头读取一次 $Q_i$（$B_r d$），全程将输出累加器 $\tilde{O}_i$ 锁在 SM 寄存器中，循环结束归一化后仅写回 HBM 一次 $O_i$（$B_r d$）$\implies$ 读写 $Q, O$ 合计 **$2Nd$**；
   - 每轮内层循环读取全部 $K, V$ 一遍（$2Nd$），跨 $T_r = N / B_r$ 轮合计读取 **$T_r \cdot 2Nd = \frac{2N^2 d}{B_r}$**；
   - **总 HBM 访问量**：$2Nd + \frac{2N^2 d}{B_r}$。
   - **为何显著优于 FA-1**：FA-1 每轮外层循环都必须对 $O \in \mathbb{R}^{N \times d}$ 执行一次 HBM 读与一次 HBM 写（共 $2 T_c Nd$ 昂贵写流量）；FA-2 将 $O_i$ 彻底留在片上寄存器直到最终写回一次，不仅大幅削减 HBM 写压力，而且不同 $Q_i$ 块之间完全无写冲突、无需任何跨块同步，天然支持沿序列维切分到不同 SM 满载并行。
2. **数值验算**：
   - **第 1 块**：$m^{(1)} = \max(100, 102) = 102$；
     - $\tilde{P}^{(1)} = [e^{100-102}, e^{102-102}] = [e^{-2}, 1]$；
     - $l^{(1)} = e^{-2} + 1$；
     - 未归一化输出分子 $\tilde{O}^{(1)} = \tilde{P}^{(1)} V^{(1)} = 1 \cdot e^{-2} + 3 \cdot 1 = 3 + e^{-2}$。
   - **第 2 块**：局部最大值 $m_{\text{blk}}^{(2)} = \max(104, 100) = 104$；
     - $\tilde{P}^{(2)} = [e^{104-104}, e^{100-104}] = [1, e^{-4}]$；
     - $l_{\text{blk}}^{(2)} = 1 + e^{-4}$；
     - 局部未归一化贡献 $\tilde{P}^{(2)} V^{(2)} = 2 \cdot 1 + 4 \cdot e^{-4} = 2 + 4e^{-4}$。
   - **在线重缩放合并**：全局最大值 $m_{\text{new}} = \max(102, 104) = 104$；
     - 修正分母：$l_{\text{new}} = e^{102-104} l^{(1)} + e^{104-104} l_{\text{blk}}^{(2)} = e^{-2}(e^{-2}+1) + (1+e^{-4}) = 1 + e^{-2} + 2e^{-4}$；
     - 修正分子：$\tilde{O}_{\text{new}} = e^{102-104} \tilde{O}^{(1)} + e^{104-104} \tilde{P}^{(2)} V^{(2)} = e^{-2}(3+e^{-2}) + (2+4e^{-4}) = 2 + 3e^{-2} + 5e^{-4}$；
     - 循环结束执行唯一一次除法：
       $$O_{\text{final}} = \frac{\tilde{O}_{\text{new}}}{l_{\text{new}}} = \frac{2 + 3e^{-2} + 5e^{-4}}{1 + e^{-2} + 2e^{-4}}$$
   - **全局 Safe Softmax 核对**：拼接得分 $[100, 102, 104, 100]$，全局最大值为 $104$，偏移后指数向量为 $[e^{-4}, e^{-2}, 1, e^{-4}]$，分母为 $1 + e^{-2} + 2e^{-4}$，与 $V = [1, 3, 2, 4]^\top$ 点积得分子 $1e^{-4} + 3e^{-2} + 2 + 4e^{-4} = 2 + 3e^{-2} + 5e^{-4}$。**两者代数完全精确相等，且全过程无指数溢出！**
{% enddetails %}
