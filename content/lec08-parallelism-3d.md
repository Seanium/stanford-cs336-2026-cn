本讲（Stanford CS336 Lecture 8）由 Tatsunori Hashimoto 主讲，聚焦大规模语言模型训练中的**并行计算基础与分布式系统扩展**。内容涵盖数据中心级互联拓扑与集合通信原语、数据并行与 ZeRO/FSDP 显存切分、流水线并行与张量并行、激活显存分析与序列/专家/上下文并行，以及 3D/4D 并行组合准则与前沿大模型真实训练配置。

## 课程导入与大纲

### Slide 01 · Lecture 8：并行计算基础

![Slide 01：Lecture 8 课程标题页](/assets/slides/lec08/slide-01.jpg)

- **课程标题**：Lecture 8 — 并行计算基础（Parallelism basics）
- **课程编号**：CS336
- **主讲人**：Tatsu H（Tatsunori Hashimoto）

### Slide 02 · 大纲与学习目标

![Slide 02：课程大纲与学习目标](/assets/slides/lec08/slide-02.jpg)

**大纲与目标**（Outline and goals）：

- 理解训练超大规模模型所面临的**系统级复杂度**（systems complexities）。
- 掌握不同的**并行化范式**（parallelization paradigms），以及为何人们往往需要同时组合使用多种并行策略。
- 了解真实世界中的**大规模训练任务**（large scale training runs）通常长什么样。

### Slide 03 · 今日课程结构

![Slide 03：今日课程组织结构](/assets/slides/lec08/slide-03.jpg)

**今日课程安排**（Organization today）：

- **Part 1**：面向大语言模型训练的网络互联基础（Basics of networking for LLMs）
- **Part 2**：不同形式的大语言模型并行训练方法（Different forms of parallel LLM training）
- **Part 3**：利用并行策略缩放并训练大型语言模型（Scaling and training big LMs with parallelism）

---

## Part 1：大模型训练的网络与集合通信基础

### Slide 04 · 单 GPU 缩放的极限——算力

![Slide 04：单 GPU 缩放的算力极限](/assets/slides/lec08/slide-04.jpg)

- 单卡 GPU 的缩放存在物理与工程极限。
- 全球最快的超级计算机已拥有 **exaflops**（百亿亿次浮点运算/秒，$10^{18}\text{ FLOP/s}$）级别的算力。

**图示解析**：

- **左图（单芯片推理性能——10 年提升 1000 倍）**：引用 NVIDIA 首席科学家 Bill Dally 的演讲图，拆解了 2012–2023 年单芯片性能跨越 3 个数量级的主要来源（以 INT8 TOPS 计，从 K20X 标量 FP32 的 $3.94$、M40 的 $6.84$、P100 的 $21.20$、V100 的 $125.00$、Q8000 的 $261.00$、A100 结构化稀疏的 $1248.00$ 跃升至 H100 FP8 Transformer Engine 的 $4000.00$）：
  - **数值表示**（Number Representation）：FP32、FP16、Int8（及 TF32、BF16），带来约 $16\times$ 增益；
  - **复杂指令**（Complex Instructions）：DP4、HMMA、IMMA 矩阵指令，带来约 $12.5\times$ 增益；
  - **制程工艺**（Process）：28nm、16nm、7nm、5nm，带来约 $2.5\times$ 增益；
  - **稀疏化**（Sparsity）：结构化稀疏带来约 $2\times$ 增益；
  - 此外模型效率本身也有提升，综合收益超过 $1000\times$。但这些低精度与架构红利正逼近物理极限。
- **右图（Projected Performance Development，Top500 性能演进预测）**：展示 1990–2025 年超算集群性能的对数增长趋势——绿色圆点为 Top500 总和（已接近 $10\text{ EFlop/s}$），橙色三角为全球第 1 名超算（已突破 $1\text{ EFlop/s}$），蓝色方块为第 500 名超算（近年增速明显放缓）。

### Slide 05 · 单 GPU 缩放的极限——显存

![Slide 05：单 GPU 缩放的显存极限](/assets/slides/lec08/slide-05.jpg)

- 模型规模正变得极其庞大。
- **核心结论**：单张 GPU 根本装不下绝大多数此类大模型！

**图示解析**：

纵轴为模型参数量（十亿参数，对数刻度 $0.01$ 至 $1000$），横轴为年份（2018–2022），红色虚线为指数增长拟合趋势，依次标注了代表性模型参数规模的跃升：

- ELMo（94M）→ BERT-Large（340M）→ GPT-2（1.5B）→ Megatron-LM（8.3B）→ T5（11B）→ Turing-NLG（17.2B）→ GPT-3（175B）→ **Megatron-Turing NLG（530B）**。

### Slide 06 · 应对之道：多 GPU、多机并行

![Slide 06：多 GPU 与多机互联架构](/assets/slides/lec08/slide-06.jpg)

将显存与计算需求切分到多张 GPU 和多台机器上，依托两个不同层级的网络互联：

- **节点内并行**（Intra-node parallelism）：通过高带宽、低延迟的节点内高速互联实现。
- **节点间并行**（High-speed inter-node parallelism）：通过高速跨节点网络交换互联实现。

**硬件拓扑图详解**（典型 8 卡 GPU 服务器节点）：

- **互联链路规格图例**：
  - **HDR InfiniBand**（紫色双向箭头）：每通道 $50\text{ GT/s}$（$4\times$ 链路对外连接交换机 $\text{Switch}_0$、$\text{Switch}_1$）；
  - **PCI Express 4.0**（黑色双向箭头）：每通道 $16\text{ GT/s}$（$16\times$ 链路连接 CPU、PLX 交换芯片、网卡 HCA 与 GPU）；
  - **xGMI-2**（蓝色双向箭头）：每通道 $16\text{ GT/s}$（$16\times$ 链路互联 $\text{CPU}_0$ 与 $\text{CPU}_1$）；
  - **NVLink 3.0**（绿色连线）：每通道 $400\text{ GT/s}$（$2\times$ 链路将 $\text{GPU}_0$–$\text{GPU}_7$ 全互联至 6 颗 $\text{NVSwitch}_0$–$\text{NVSwitch}_5$）。
- **层次不对称性**：节点内 8 张 GPU 通过 NVLink + NVSwitch 实现超高带宽全互联；跨节点通信则需经由 PCIe PLX 与 4 张 InfiniBand 网卡（$\text{HCA}_0$–$\text{HCA}_3$）走外部网络交换机，带宽显著低于节点内互联。

### Slide 07 · 集合通信原语基础

![Slide 07：五种集合通信原语示意图](/assets/slides/lec08/slide-07.jpg)

在展开并行算法之前，先掌握分布式系统中五种最基础的**集合通信**（Collective Communication）原语（图示均以 4 个进程 rank 0–rank 3 为例）：

1. **All-Reduce（全归约）**：每个 rank 持有各自的完整输入张量（$\text{in0}, \text{in1}, \text{in2}, \text{in3}$），归约求和后每个 rank 都获得相同的完整输出：
   $$\text{out}[i] = \sum_{X} \text{inX}[i]$$
2. **Broadcast（广播）**：指定的根节点（如图中 rank 2 作为 root）将其输入 $\text{in}$ 分发给所有 rank，最终所有 rank 均获得相同副本：
   $$\text{out}[i] = \text{in}[i]$$
3. **Reduce（归约）**：将所有 rank 的输入按元素归约求和，仅将结果汇集到指定的根节点（图中为 rank 2）：
   $$\text{out}[i] = \sum_{X} \text{inX}[i]$$
4. **All-Gather（全收集）**：每个 rank 仅持有整体数据的一个分片（rank 0 持蓝色 $\text{in0}$、rank 1 持红色 $\text{in1}$、rank 2 持绿色 $\text{in2}$、rank 3 持黄色 $\text{in3}$），通信后每个 rank 都收集并拼接得到完整张量：
   $$\text{out}[Y \cdot \text{count} + i] = \text{inY}[i]$$
5. **Reduce-Scatter（归约散播）**：每个 rank 持有被划为 4 块的完整张量，跨 rank 对每一块分别求和，并将第 $Y$ 块的求和结果仅发送给 rank $Y$：
   $$\text{outY}[i] = \sum_{X} \text{inX}[Y \cdot \text{count} + i]$$

### Slide 08 · 关键细节：All-Reduce 与 Reduce-Scatter + All-Gather 的等价性

![Slide 08：All-Reduce 分解为 Reduce-Scatter 加 All-Gather](/assets/slides/lec08/slide-08.jpg)

- **核心等价性**：一次 **All-Reduce**（幻灯片原文简写为 Reduce）可以精确实现为两个连续步骤：**Reduce-Scatter** 加上 **All-Gather**。
- **图示拆解**（4 张 GPU 分别持有向量 $A, B, C, D$）：
  - **直接视图（All-Reduce）**：每张 GPU 从各自持有的 $A, B, C, D$ 出发，最终全部得到 $A+B+C+D$。
  - **第一步（Reduce-Scatter）**：将每个向量切分为 4 份（$A_0\text{–}A_3$ 等），归约散播后 GPU 0 仅保留 $A_0+B_0+C_0+D_0$，GPU 1 保留 $A_1+B_1+C_1+D_1$，GPU 2 保留 $A_2+B_2+C_2+D_2$，GPU 3 保留 $A_3+B_3+C_3+D_3$。
  - **第二步（All-Gather）**：各 GPU 广播自己持有的已归约分片并拼接，最终所有 GPU 均恢复完整结果。
- **核心结论**：尤为重要的是，在**带宽受限**（bandwidth-limited）体制下，这种两阶段拆解已经达到了所能做到的理论最优通信量。

### Slide 09 · TPU 与 GPU 在通信层面的设计差异

![Slide 09：TPU 环形网格与 GPU 全互联网络对比](/assets/slides/lec08/slide-09.jpg)

- **TPU 网络拓扑**：**环形网格**（Toroidal Mesh）。上方示意图中 16 颗芯片排成 $4\times 4$ 网格，芯片仅与上下左右近邻直连，边界首尾相连构成环形（Torus），无需中心级高阶交换机。
- **GPU 网络拓扑**：**全互联**（All-to-All，NVLink 域可扩展至 256 卡）。下方左右对比了两种 256 卡 SuperPOD 架构：
  - **DGX A100 256 SuperPOD**：32 个节点（256 块 GPU）通过两层 **IB HDR Leaf / Spine 交换机**互联。
  - **DGX H100 256 SuperPOD**：32 个节点（256 块 GPU）引入全新 **NVLink Switch（NVS）** 实现跨节点全 NVLink 互联（Fully NVLink-connected），提供巨大的对分带宽（Massive bisection bandwidth）。

**A100 SuperPOD 与 H100 SuperPOD 性能规格表**：

| 规模配置 | A100 Dense PFLOP/s | A100 Bisection (GB/s) | A100 Reduce (GB/s) | H100 Dense PFLOP/s | H100 Bisection (GB/s) | H100 Reduce (GB/s) | Bisection 加速比 | Reduce 加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 DGX / 8 GPUs | 2.5 | 2,400 | 150 | 16 | 3,600 | 450 | **1.5x** | **3x** |
| 32 DGXs / 256 GPUs | 80 | 6,400 | 100 | 512 | 57,600 | 450 | **9x** | **4.5x** |

### Slide 10 · 网格（Mesh）与树形（Tree）拓扑的权衡

![Slide 10：Mesh 与 Tree 网络拓扑权衡及 Bill Dally 与 Jeff Dean 访谈摘录](/assets/slides/lec08/slide-10.jpg)

**为何选 Mesh？为何选 Tree？**

- **Mesh 的优势**：运营成本更低，在局部通信场景下可以做到极快（只需配合纯张量并行即可跑出高效率）。
- **Tree / All-to-All（A2A）的优势**：更适合非结构化的通信模式，例如**专家并行**（expert parallel）。

**幻灯片嵌入访谈摘录完整翻译**（来源：`taekim.substack.com/p/nvidias-bill-dally-and-googles-jeff`）：

> **Dally 与 Dean 谈 Google TPU 对比 NVIDIA GPU：GPU 擅长混合专家（MoE）模型，TPU 擅长局部性工作负载**
>
> **Bill Dally**：“不能一概而论地说哪一种更好，因为这真正取决于你的工作负载是什么以及流量模式是什么。如果你的工作负载局部性非常强，那么像 3D Torus 这样基数（radix）较低的直连网络就非常理想，因为你可以把问题直接映射到拓扑上——问题的一部分在这颗 TPU 上，另一部分在相邻 TPU 上，只需跳一跳（one hop）就能把数据传过去。但在另一些场景中，比如你有一个 MoE（Mixture of Experts）模型，有很多专家分散在各处，此时为了到达指定专家不得不经过很多跳。这种情况下，向上跳一跳到交换机、再向下跳一跳直达目标专家会高效得多。给定一种流量模式，你总能设计出对应的最优网络，但不存在一种对所有流量模式都最优的网络。”
>
> **Jeff Dean**：“我完全同意，这完全取决于你的具体工作负载是什么。”

### Slide 11 · 趋势演变：TPU8i 与 TPU8t 的网络转向

![Slide 11：TPU8i 类树形全连接分组拓扑与 TPU8t Virgo 交换网络架构](/assets/slides/lec08/slide-11.jpg)

然而硬件演进正在打破旧有分野——Google 新一代 TPU 也开始向交换式/高连通拓扑演进：

- **TPU8i 网络互联**：更接近树形/层次化全连接拓扑（或许正是为了更好地支持 MoE 模型？）。
- **TPU8t 横向扩展网络**（scale-out networking）：采用名为 **Virgo** 的交换式网络。

**图示详解**：

- **左图（层次化全互联分组拓扑）**：
  - 每块主板（machine）上 4 颗 TPU 全互联（Fully-connected 4 TPUs on each board）；
  - 每个机架分组（rack / group）内 8 块主板全互联（Fully connected 8 boards in each group）；
  - 每个 Pod 内 36 个分组全互联，总计 **1152 颗芯片**（Fully-connected 36 groups in each pod, total 1152 chips）。
- **右图（Virgo + Jupiter 数据中心网络架构）**：
  - **Virgo Network** 连接各加速器机架（Accelerator racks），核心特性标注为：
    1. 两层全无阻塞交换（2 layer switching, fully non-blocking）；
    2. 具备独立平面的弹性互联织网（Resilient fabric with independent planes）；
    3. 可扩展至多数据中心园区（Expandable to multi-datacenter sites）。
  - 向上经由 **Jupiter Network**（含 Apollo 光路交换机 Optical Circuit Switch 及汇聚模块 Aggregation blocks）接入分布式全球广域网（Distributed Global WAN）。

### Slide 12 · 为什么不把所有芯片都全互联起来？

![Slide 12：华为 CloudMatrix 384 与 NVIDIA GB200 NVL72 规格对比](/assets/slides/lec08/slide-12.jpg)

**互联域规模**（Domain sizes）——为什么不干脆把整个集群的所有芯片都用超高速网络连成一个域？答案在于功耗、光模块数量与成本的急剧膨胀。

**左表完整翻译**（SemiAnalysis：华为昇腾 910C CloudMatrix 384 vs NVIDIA GB200 NVL72 关键能力对比）：

**芯片与封装级（Chip and Package Level）**

| 指标 | 单位 | GB200 | Ascend 910C | 华为 / NVIDIA 比值 |
| :--- | :---: | :---: | :---: | :---: |
| BF16 稠密算力 | TFLOPS | 2,500 | 780 | 0.3x |
| HBM 容量 | GB | 192 | 128 | 0.7x |
| HBM 带宽 | TB/s | 8.0 | 3.2 | 0.4x |
| Scale-Up 纵向互联带宽 | Gb/s（单向） | 7,200 | 2,800 | 0.4x |
| Scale-Out 横向互联带宽 | Gb/s（单向） | 400 | 400 | 1.0x |

**系统级（System Level）**

| 指标 | 单位 | NVIDIA GB200 NVL72 | CloudMatrix CM384 | 华为 / NVIDIA 比值 |
| :--- | :---: | :---: | :---: | :---: |
| BF16 稠密算力 | PFLOPS | 180 | 300 | 1.7x |
| HBM 容量 | TB | 13.8 | 49.2 | 3.6x |
| HBM 带宽 | TB/s | 576 | 1,229 | 2.1x |
| Scale-Up 纵向互联带宽 | Gb/s（单向） | 518,400 | 1,075,200 | 2.1x |
| Scale-Up 互联域规模 | GPUs / NPUs | 72 | 384 | 5.3x |
| Scale-Out 横向互联带宽 | Gb/s（单向） | 28,800 | 153,600 | 5.3x |
| 系统总功耗¹（All-In System Power） | W | 145,000 | 599,821 | 4.1x |
| 单位 BF16 算力功耗 | W/TFLOP | 0.81 | 2.00 | 2.5x |
| 单位显存带宽功耗 | W per TB/s | 251.7 | 488.1 | 1.9x |
| 单位显存容量功耗 | kW/TB | 10.5 | 12.2 | 1.2x |

- **脚注 1**：系统总功耗（All-in System Power）为包含横向扩展网络、存储等在内的整个集群总功耗。
- **右图（CloudMatrix 384 机柜架构示意）**：左右为昇腾服务器，中间为超节点网络交换机；标注包含 **3168 根光纤**、**6912 个 400G 光模块**、**2.8 Tbps 卡间互联带宽**、**内存池化与统一编址**及 **UB 统一通信协议**。通过激进的光互联堆叠，将超节点 Scale-Up 域扩大至 384 颗芯片，但系统功耗和每 TFLOP 能耗也随之大幅上升（$2.5\times$）。
- **参考链接**：`https://newsletter.semianalysis.com/p/huawei-ai-cloudmatrix-384-chinas-answer-to-nvidia-gb200-nvl72`

### Slide 13 · Part 1 小结

![Slide 13：Part 1 知识回顾](/assets/slides/lec08/slide-13.jpg)

- **全新的计算单元**：整个**数据中心**（the datacenter）已成为新的基本计算单元。
- **我们对多机扩展的核心诉求**：
  - **线性显存扩展**（Linear memory scaling）：可容纳的最大模型参数量随 GPU 数量线性增长；
  - **线性算力扩展**（Linear compute scaling）：实际有效模型 FLOPs 随 GPU 数量线性增长。
- **简洁的集合通信原语**：All-Reduce、Broadcast、Reduce、All-Gather、Reduce-Scatter 构成了上层并行算法的统一抽象。

---

## Part 2A：数据并行与 ZeRO / FSDP 显存切分

### Slide 14 · Part 2：标准大语言模型并行化原语

![Slide 14：标准大模型并行原语分类](/assets/slides/lec08/slide-14.jpg)

我们如何对大语言模型进行并行化？核心归纳为三大思路：

- **数据并行**（Data parallelism）
  - 朴素数据并行（Naïve data parallel）
  - ZeRO 阶段 1–3（ZeRO levels 1-3）
- **模型并行**（Model parallelism）
  - 流水线并行（Pipeline parallel）
  - 张量并行（Tensor parallel）
- **激活并行**（Activation parallelism）
  - 序列并行（Sequence parallel）

### Slide 15 · 朴素数据并行（Naïve Data Parallelism）

![Slide 15：朴素数据并行公式与性能评估](/assets/slides/lec08/slide-15.jpg)

- **出发点**：假设我们在执行朴素随机梯度下降（naïve SGD）：
  $$\theta_{t+1} = \theta_t - \eta \sum_{i=1}^{B} \nabla f(x_i)$$
- **朴素数据并行做法**：将大小为 $B$ 的批次样本切分到 $M$ 台机器上，各自前反向计算局部梯度后，通过交换梯度完成同步。
- **效果评估**（How does this do?）：
  - **算力扩展**：每张 GPU 仅需处理 $B / M$ 个样本；
  - **通信开销**：每个批次需传输 $2 \times \#\text{params}$ 的通信量（一次 All-Reduce），只要批次足够大即可摊薄；
  - **显存扩展**：**零扩展（none）**——每张 GPU 至少需要存下完整的模型参数（$\#\text{params}$）。

### Slide 16 · 朴素数据并行的问题出在哪里？

![Slide 16：朴素数据并行在每张 GPU 上复制完整模型副本](/assets/slides/lec08/slide-16.jpg)

- 图示展示数据集（dataset）分发给 GPU 0、GPU 1、GPU 2、GPU 3，而每张 GPU 上都保存着一份完整的**模型副本**（Model Copy）。
- 显存看起来会成为瓶颈——因为我们把模型参数完整复制到了每一张 GPU 上。让我们进一步细看具体开销。

### Slide 17 · 朴素数据并行的显存灾难

![Slide 17：混合精度训练每参数 16 字节显存占用明细](/assets/slides/lec08/slide-17.jpg)

我们的显存处境实际上**非常糟糕**（terrible）。取决于所选精度配置：

> **每个参数我们需要维护 5 份权重级别的数据，共计 16 字节/参数（16 bytes per param）！**

具体明细如下：

- **2 字节**：FP16 / BF16 模型参数；
- **2 字节**：FP16 / BF16 梯度；
- **4 字节**：FP32 主权重（master weights，即 SGD/Adam 中用于高精度累加更新的副本）——*以下三项统称为“优化器状态”（Optimizer state）*；
- **4 字节（或 2 字节）**：FP32 / BF16 Adam 一阶矩估计（first moment estimates）；
- **4 字节（或 2 字节）**：FP32 / BF16 Adam 二阶矩估计（second moment estimates）。

### Slide 18 · ZeRO：解决数据并行的显存冗余问题

![Slide 18：ZeRO 三阶段显存切分对比图](/assets/slides/lec08/slide-18.jpg)

- **核心思想**：将显存开销最大的部分（各类状态）切分到不同 GPU 上，并充分利用 **All-Reduce = Reduce-Scatter + All-Gather** 的等价性。

**图示显存消耗公式与算例**（取 $K = 12$ 字节优化器状态、模型参数量 $\Psi = 7.5\text{B}$、数据并行度 $N_d = 64$；蓝色为 Parameters，橙色为 Gradients，绿色为 Optimizer States）：

| 方案 | 单卡显存占用公式 | 算例单卡显存（$\Psi=7.5\text{B}, N_d=64$） |
| :--- | :--- | :---: |
| **Baseline（朴素 DDP）** | $(2 + 2 + K)\cdot \Psi$ | **120 GB** |
| **$P_{os}$（ZeRO Stage 1）** | $2\Psi + 2\Psi + \dfrac{K \cdot \Psi}{N_d}$ | **31.4 GB** |
| **$P_{os+g}$（ZeRO Stage 2）** | $2\Psi + \dfrac{(2 + K)\cdot \Psi}{N_d}$ | **16.6 GB** |
| **$P_{os+g+p}$（ZeRO Stage 3）** | $\dfrac{(2 + 2 + K)\cdot \Psi}{N_d}$ | **1.9 GB** |

### Slide 19 · ZeRO Stage 1：优化器状态切分

![Slide 19：ZeRO Stage 1 优化器状态切分示意图](/assets/slides/lec08/slide-19.jpg)

**高层思路**（High level idea）：

- 将**优化器状态**（一阶矩 + 二阶矩，及 FP32 主权重）均匀切分到所有 GPU 上；
- 每张 GPU 仍然持有完整的参数和梯度；
- 每个工作进程（worker）只负责更新与其所持分片对应的那一部分参数。

如图所示，在 $\Psi=7.5\text{B}, K=12, N_d=64$ 下，单卡显存从 Baseline 的 $120\text{ GB}$ 骤降至 $P_{os}$ 的 $31.4\text{ GB}$。

### Slide 20 · ZeRO Stage 1 的工作流程

![Slide 20：ZeRO Stage 1 四步执行流程与通信原语](/assets/slides/lec08/slide-20.jpg)

- **Step 1**：每张 GPU 在自己分到的批次子集上计算完整的梯度。
- **Step 2**：对梯度执行 **Reduce-Scatter**（如图中 4 个 rank 归约后各自只保留自己负责的 $\text{out0}$–$\text{out3}$）——产生 $1 \times \#\text{params}$ 的通信量。
- **Step 3**：每台机器仅利用自己分到的梯度分片与本地优化器状态，更新自己所负责的那部分参数。
- **Step 4**：对更新后的参数执行 **All-Gather**（如图中 4 个 rank 将各自更新好的分片汇聚还原为完整参数）——产生 $1 \times \#\text{params}$ 的通信量。

### Slide 21 · 对比 ZeRO Stage 1 与朴素数据并行

![Slide 21：Naïve DDP 与 ZeRO Stage 1 对比表](/assets/slides/lec08/slide-21.jpg)

| 对比维度 | Naïve DDP（朴素数据并行） | ZeRO Stage 1 |
| :--- | :--- | :--- |
| **通信原语** | 1 次 All-Reduce（同步梯度） | 1 次 Reduce-Scatter（分发梯度）+ 1 次 All-Gather（收集参数） |
| **通信总量** | $2 \times \#\text{params}$ | $2 \times \#\text{params}$ |
| **单卡显存** | $(4 + K) \times \#\text{params}$ | $(4 + K / N_{\text{gpu}}) \times \#\text{params}$ |

- **结论**：在带宽受限体制下，**ZeRO Stage 1 是完全免费（free）的显存收益**。

### Slide 22 · ZeRO Stage 2：向梯度切分的自然延伸

![Slide 22：ZeRO Stage 2 梯度切分示意图](/assets/slides/lec08/slide-22.jpg)

受 Stage 1 成功的鼓舞，我们继续把更多数据切分出去（如图所示，$P_{os+g}$ 的单卡显存进一步降至 $2\Psi + \frac{(2+K)\Psi}{N_d} = 16.6\text{ GB}$）：

- **高层思路**：
  - 将**梯度**（图中粉色/橙色薄条）也切分存储在各台机器上；
  - 复用与 Stage 1 大致相同的切分与通信技巧。
- **新增复杂度**：任何时刻我们都不能在单卡上实例化完整的梯度向量，但因为仍处于数据并行范式下，每个 worker 又必须对所有层计算出完整的梯度。

### Slide 23 · ZeRO Stage 2 的工作流程

![Slide 23：ZeRO Stage 2 逐层反向归约与释放流程](/assets/slides/lec08/slide-23.jpg)

- **Step 1**：所有进程沿计算图**增量式（逐层）反向传播**：
  - **Step 1a**：刚算完某一层的梯度，立刻执行 **Reduce**（如图所示将 4 个 rank 该层梯度归约发送至对应的负责 worker，如 rank 2）；
  - **Step 1b**：一旦该层梯度在反向计算图中不再需要，立即释放其显存。
- **Step 2**：每台机器使用自己归约得到的梯度分片与优化器状态，更新各自负责的参数分片。
- **Step 3**：对更新后的参数执行 **All-Gather**（如图所示将各 rank 更新后的分片重新汇聚为完整参数）。

### Slide 24 · ZeRO Stage 3（又称 FSDP）：切分一切

![Slide 24：ZeRO Stage 3 全量切分显存示意图](/assets/slides/lec08/slide-24.jpg)

到目前为止，我们几乎是免费拿到了所有显存收益……现在让我们尝试彻底解决所有显存瓶颈（如图所示，$P_{os+g+p}$ 将单卡显存压低至 $\frac{(2+2+K)\Psi}{N_d} = 1.9\text{ GB}$）：

- **高层思路**：
  - 切分**一切**——包括**模型参数**本身！
  - 沿用相同的“增量式通信与计算”（incremental communication / computation）思想；
  - 在遍历计算图的过程中，按需请求并发送当前层所需的参数。
- **关键问题**：能否以足够低的开销实现这一点？

### Slide 25 · ZeRO Stage 3（FSDP）的工作原理（简化版）

![Slide 25：PyTorch FSDP 教程执行流程图](/assets/slides/lec08/slide-25.jpg)

图示来自 PyTorch 官方 FSDP 教程（`https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html`），展示了两个 FSDP rank 协同执行各 FSDP 实例（每个实例封装若干层）的完整闭环：

1. **前向阶段**：加载本卡模型参数分片（若启用 CPU Offload 则从 CPU 加载）→ 执行 **All-Gather** 聚合当前模块的完整权重 → 在本地数据分片上执行 **Forward（Local）** → 立刻 **Free Full Weights** 释放非本卡负责的参数。
2. **反向阶段**：再次执行 **All-Gather** 重新获取当前模块的完整权重 → 执行 **Backward（Local）** 计算局部梯度 → 执行 **Reduce-Scatter** 同步并切分梯度 → 立刻 **Free Full Weights**（若启用 CPU Offload 则将梯度卸载至 CPU）。
3. **参数更新**：遍历完所有 FSDP 实例后，各 rank 在本地执行 **Update Weights（Local）**。

- **通信总开销**：**2 次 All-Gather**（前向一次、反向一次，各约 $\#\text{params}$）+ **1 次 Reduce-Scatter**（同步梯度，约 $\#\text{params}$），总计约 $3 \times \#\text{params}$。

### Slide 26 · FSDP / ZeRO Stage 3 的真实运行图景

![Slide 26：FSDP 计算与通信流重叠时间线图](/assets/slides/lec08/slide-26.jpg)

通过一个具体的 FSDP 计算图样例 $(W_1 W_0 + W_2 W_0)x = y$，观察实际系统中的两大核心机制（来源：`https://arxiv.org/pdf/2304.11277.pdf`）：

- **增量式计算与通信**（Incremental computation / communication）：参数与梯度按需请求/发送，用完即刻释放（图中黄色竖条标注 `Parameter Free`）。
- **计算与通信重叠**（Overlapping communication and computation）：CPU 提前向 GPU 的独立计算流（GPU Comp. Stream）与通信流（GPU Comm. Stream）下发任务——在前向计算 `FWD0` 进行的同时，通信流并行预取下一单元的 `AG1`、`AG2`，反向阶段则在 `BWD2`、`BWD1`、`BWD0` 执行间隙并行穿插 `RS2`、`AG1`、`RS1`、`RS0`，从而将通信延迟掩盖在计算时间之后。

### Slide 27 · ZeRO 各阶段小结：核心价值何在？

![Slide 27：DDP 与 ZeRO 1-3 通信开销总结](/assets/slides/lec08/slide-27.jpg)

传统分布式数据并行（DDP）的通信开销为 $2 \times \#\text{params}$。那么 ZeRO 各阶段如何？

- **ZeRO Stage 1**：通信量 $2 \times \#\text{params}$ —— **完全免费！** 你几乎随时都应该开启它。
- **ZeRO Stage 2**：通信量 $2 \times \#\text{params}$ —— **几乎免费**（忽略少量调度开销）。
- **ZeRO Stage 3**：通信量 $3 \times \#\text{params}$ —— 仅为 $1.5\times$ 通信量，代价完全可以接受（忽略小张量延迟问题）。
- **工程简洁性**：FSDP 在概念上非常清晰，只需为模型块编写一个 FSDP 包装器（block wrapper）即可接入。

### Slide 28 · ZeRO 实战测算：模型能装下吗？

![Slide 28：8 卡 A100 80GB 下 ZeRO 各阶段最大可训练模型规模表](/assets/slides/lec08/slide-28.jpg)

采用纯 BF16 训练（配合 Kahan 求和补偿精度）在工程上可行，且优化器状态占用更轻。假设除 FP32 主权重外其余全部采用 BF16，即每个参数总共占 **12 字节**（2 字节 BF16 参数 + 2 字节 BF16 梯度 + 8 字节优化器状态，其中含 4 字节 FP32 主权重与各 2 字节的 BF16 一、二阶矩）。

在单台 **8 × A100 80GB** 机器（单卡 80 GB）上，不计激活显存时各方案可容纳的最大参数规模如下：

| 方案 | 最大参数规模（params） | 单卡每参数字节数公式（B/param） |
| :--- | :---: | :--- |
| **Baseline** | $6.66\dots\text{ B}$ | $12$ |
| **ZeRO Stage 1** | $16\text{ B}$ | $5$（即 $2 + 2 + 8/8$） |
| **ZeRO Stage 2** | $24.62\text{ B}$ | $2\text{ (param)} + (10\text{ (grad+state)}) / 8 = 3.25$ |
| **ZeRO Stage 3** | $53.33\text{ B}$ | $12 / 8 = 1.5$ |

### Slide 29 · 数据并行的遗留问题（一）：算力扩展与批大小瓶颈

![Slide 29：临界批大小与训练速度收益递减曲线](/assets/slides/lec08/slide-29.jpg)

- 在纯数据并行下，必须满足 **$\#\text{machines} < \text{batch size}$**（且当机器数逼近批大小时，每卡仅分得极少样本，通信开销占比急剧升高）。
- 与此同时，增大批大小存在**收益递减**（diminishing returns）。
- **图示解析（Predicted Training Speed）**：纵轴为最优有效训练速度归一化值 $\epsilon_{\text{opt}}(B) / \epsilon_{\max}$，横轴为批大小与梯度噪声尺度之比 $B / \mathcal{B}$（临界批大小比率），虚线位于 $B / \mathcal{B} = 10^0 = 1$：
  - 虚线左侧（$B \ll \mathcal{B}$）：处于**完美扩展区**（Perfect scaling），加大批大小可近线性加速训练；
  - 虚线右侧（$B \gg \mathcal{B}$）：进入**低效扩展区**（Ineffective scaling），继续放大全局批大小几乎不再加快收敛，导致算力浪费。

### Slide 30 · 数据并行的遗留问题（二）：超大模型依然装不下且扩展退化

![Slide 30：ZeRO-3 与 PTD-P 在 175B 和 530B 模型上的单卡算力吞吐对比](/assets/slides/lec08/slide-30.jpg)

- **ZeRO Stage 1 和 Stage 2** 无法让参数显存随 GPU 数量无限扩展。
- **ZeRO Stage 3** 原则上能切分静态参数，但**无法减少激活值显存**（does not reduce activation memory），且在超大规模固定全局批大小下通信开销会拖垮效率。
- **图示解析**：横轴为 GPU 数量（768 至超过 1920），纵轴为单卡实测算力（Achieved teraFLOP/s per GPU）：
  - 橙色曲线（**PTD-P**，即流水线 + 张量 + 数据 3D 并行）在 175B 与 530B 模型上均保持平坦高位（约 140–170 TFLOP/s）；
  - 蓝色曲线（纯 **ZeRO-3**）随 GPU 数量增加急剧下滑，从约 145 TFLOP/s 暴跌至不足 50 TFLOP/s。
- **结论**：我们需要更好的模型切分方法。

---

## Part 2B：模型并行——流水线并行与张量并行

### Slide 31 · 超越数据并行：模型并行概览

![Slide 31：模型并行定义与三种切分方式](/assets/slides/lec08/slide-31.jpg)

利用**模型并行**（model parallelism）在不改变全局批大小的前提下扩展显存容量：

- **什么是模型并行？**
  - 它同样把模型参数切分到多张 GPU 上（这一点与 ZeRO-3 相似）；
  - 但它在设备间通信的是**激活值**（activations），而 ZeRO-3 传输的是**模型参数**（params）。
- 本讲覆盖三种模型并行方式，分别对应三种不同的模型切分维度：
  1. **流水线并行**（Pipeline parallel）
  2. **张量并行**（Tensor parallel）+ **序列并行**（Sequence parallel）
  3. **专家并行**（Expert parallel）

### Slide 32 · 按层切分并行（Layer-wise Parallel）

![Slide 32：按层切分并行的前反向激活与梯度传递示意图](/assets/slides/lec08/slide-32.jpg)

- **按层并行**（Layer-wise parallel）沿网络深度切分各层，将连续的若干层子集分别分配给不同 GPU（如图所示，Layer 0 分配给 GPU 0，Layer 1 给 GPU 1，Layer 2 给 GPU 2，Layer 3 给 GPU 3）。
- 前向传播时将激活值（forward，红色箭头）顺序向右传递；反向传播时将局部激活梯度（backward，蓝色箭头）逆序向左传回。

### Slide 33 · 按层切分并行的致命缺陷

![Slide 33：朴素按层并行的极低硬件利用率时间线](/assets/slides/lec08/slide-33.jpg)

按层并行的硬件利用率**极其糟糕**（terrible）：

- 在 $n$ 张 GPU 上，每张 GPU 只有 $\dfrac{1}{n}$ 的时间处于活跃计算状态。
- 如图所示（4 张 GPU 从下至上依次执行 $F_0$ 前向，再从顶层 GPU 依次执行 $B_0$ 反向，最后同步 `Update`），任意时刻只有一张 GPU 在干活，其余 GPU 绝大多数时间都在空转等待反向传播回传。

### Slide 34 · 解决方案：流水线并行（Pipeline Parallel）

![Slide 34：基于微批次的 GPipe 流水线并行时间线与气泡比率](/assets/slides/lec08/slide-34.jpg)

- **解决方案**：流水线并行（Pipeline-parallel）。
- 将一个批次进一步拆分为多个**微批次**（micro-batches，如图所示拆分为 4 个微批次 $0,1,2,3$）。
- 每张 GPU 算完第一个微批次并发送给下一阶段后，立刻开始计算第二个微批次（例如 Stage 0 连续执行 $F_{0,0}, F_{0,1}, F_{0,2}, F_{0,3}$，反向依次执行 $B_{0,3}, B_{0,2}, B_{0,1}, B_{0,0}$，最后所有阶段统一 `Update`）。
- **流水线气泡**（Bubble）占比公式——空闲气泡时间与有效计算时间之比为：
  $$\frac{n_{\text{stages}} - 1}{n_{\text{micro}}}$$
- 因此为了压低气泡比例，流水线并行需要足够大的批大小（从而切分出足够多的微批次 $n_{\text{micro}}$）。

### Slide 35 · 为什么要用流水线并行？

![Slide 35：使用流水线并行的两大核心理由](/assets/slides/lec08/slide-35.jpg)

流水线并行看起来既复杂又有气泡，那我们为什么还要用它？

1. **节省显存**（相比 DDP）：模型参数、梯度和优化器状态按阶段数线性切分。
2. **极佳的通信特性**（相比 FSDP）：通信量仅取决于边界层激活值大小 $b \times s \times h$，且属于简单的**点对点通信**（point to point），无需全局集合通信。

- **工程定位**：通常在**较慢的网络链路**（即跨节点 inter-node）上部署流水线并行，以此获取更优的显存扩展性。

### Slide 36 · 流水线性能高度依赖批大小

![Slide 36：不同批大小下流水线并行单卡算力变化曲线](/assets/slides/lec08/slide-36.jpg)

- 批大小是隐藏流水线气泡的关键——若批大小不足，流水线并行性能会迅速恶化。
- **图示解析**：横轴为流水线并行度（Pipeline-parallel size：1、2、4、8），纵轴为单卡实测算力（Achieved teraFLOP/s per GPU）：
  - **Batch size = 128**（橙色菱形）：当 PP 从 1 增至 8 时，单卡吞吐几乎保持水平（从约 175 缓降至约 160 TFLOP/s）；
  - **Batch size = 8**（蓝色圆点）：当 PP 从 1 增至 8 时，受严重气泡拖累，单卡吞吐从约 165 断崖式跌至约 85 TFLOP/s（几乎腰斩）。

### Slide 37 · 以通信带宽换取设备利用率：1F1B 与交错调度

![Slide 37：1F1B 调度与交错式多阶段虚拟流水线调度对比](/assets/slides/lec08/slide-37.jpg)

一些更激进的流水线调度模式可以进一步压低气泡、提升设备利用率，但代价是增加了跨阶段通信带宽需求：

- **上图（1F1B 调度）**：Device 1–4 在预热阶段后交替执行 1 次前向（蓝色）和 1 次反向（绿色），不仅相比 GPipe 大幅降低了峰值激活显存，还紧凑排布了执行序列。
- **下图（交错式 1F1B / 虚拟流水线阶段）**：如中间箭头标注 **Assign multiple stages to each device**（为每张设备分配多个非连续的虚拟阶段，图中用深浅蓝/绿区分不同虚拟阶段）。每个虚拟阶段计算粒度变小，将流水线气泡时间缩小为原来的 $1/v$（$v$ 为单卡虚拟阶段数），但跨设备点对点通信次数也相应增加 $v$ 倍。

### Slide 38 · “零气泡”（Zero Bubble）流水线调度

![Slide 38：Zero Bubble 流水线将反向拆分为 B 与 W 的原理和调度图](/assets/slides/lec08/slide-38.jpg)

**核心洞见**：将反向传播显式拆分为两个独立部分：

1. **激活梯度反向传播（B）**：计算对中间激活与输入 $z, x$ 的梯度（Backpropagating activations）；
2. **权重梯度计算（W）**：计算对参数权重 $W$ 的梯度（Computing weight gradients）。

由于上游阶段的反向传播只依赖第 1 部分（B），**第 2 部分（W）可以在后续任意空闲时段灵活调度**，从而填满流水线气泡。

**图示解析**：

- **Figure 1（MLP 计算图拆分）**：
  - **F（前向）**：$z = Wx$，$y = \sigma(z)$；
  - **B（激活反向）**：接收 $\nabla_y L \to \nabla_z L = \frac{d\sigma(z)}{dz}\nabla_y L \to \nabla_x L = W^\top \nabla_z L$；
  - **W（权重梯度）**：利用 $\nabla_z L$ 与前向保存的 $x$ 计算 $\nabla_W L = \nabla_z L \cdot x^\top$。
- **Figure 2**：传统 1F1B 流水线调度图，尾部仍有明显空白气泡。
- **Figure 3**：手工构造的零气泡调度方案——上方为 **ZB-H1**（显存与 1F1B 持平，大幅压缩尾部气泡），下方为 **ZB-H2**（进一步利用 $W$ 块完全填平时间线间隙，几乎实现零气泡）。

### Slide 39 · 沿宽度维度的模型并行

![Slide 39：分块矩阵乘法拆分与局部求和示意](/assets/slides/lec08/slide-39.jpg)

**问题**：是否存在硬件利用率更高的模型并行方案？我们可以把流水线并行理解为沿**深度**（depth）切分模型，那么沿**宽度**（width）切分呢？

- **简单的矩阵乘法观察**：将大矩阵乘法分解为子矩阵乘法，再对局部和相加即可等价还原。
- **图示数值示例**：
  $$X \cdot A = \begin{bmatrix} 0 & 1 & 2 & 3 \\ 4 & 5 & 6 & 7 \end{bmatrix} \begin{bmatrix} 10 & 14 \\ 11 & 15 \\ 12 & 16 \\ 13 & 17 \end{bmatrix} = \begin{bmatrix} 74 & 98 \\ 258 & 346 \end{bmatrix} = Y$$
  拆分为两对子矩阵分别计算再求和：
  $$Y_1 = X_1 A_1 = \begin{bmatrix} 0 & 1 \\ 4 & 5 \end{bmatrix}\begin{bmatrix} 10 & 14 \\ 11 & 15 \end{bmatrix} = \begin{bmatrix} 11 & 15 \\ 95 & 131 \end{bmatrix}, \quad Y_2 = X_2 A_2 = \begin{bmatrix} 2 & 3 \\ 6 & 7 \end{bmatrix}\begin{bmatrix} 12 & 16 \\ 13 & 17 \end{bmatrix} = \begin{bmatrix} 63 & 83 \\ 163 & 215 \end{bmatrix}$$
  $$Y = Y_1 + Y_2 = \begin{bmatrix} 74 & 98 \\ 258 & 346 \end{bmatrix}$$

### Slide 40 · 张量并行（Tensor Parallel）：各 GPU 持有子矩阵

![Slide 40：Megatron-LM MLP 层张量并行列切加行切数据流图](/assets/slides/lec08/slide-40.jpg)

以两层 MLP 块 $Y = \text{GeLU}(XA)$、$Z = \text{Dropout}(YB)$ 为例，将第一个权重矩阵按**列**切分 $A = [A_1, A_2]$、第二个权重矩阵按**行**切分 $B = \begin{bmatrix} B_1 \\ B_2 \end{bmatrix}$，分配给不同 GPU：

- 各 GPU 本地独立计算 $Y_i = \text{GeLU}(XA_i)$（由于 GeLU 为逐元素算子，无需通信），再直接计算局部矩阵乘 $Z_i = Y_i B_i$；
- 图中共轭算子 $f$ 与 $g$ 的行为定义如下：
  - **前向传播**：$f$ 是恒等映射（identity），$g$ 是一次 **All-Reduce**（将 $Z_1 + Z_2$ 求和）；
  - **反向传播**：$f$ 是一次 **All-Reduce**，$g$ 是恒等映射（identity）。

### Slide 41 · 行切分与列切分在 Transformer 块中的应用

![Slide 41：MLP 与自注意力层的张量并行切分结构图](/assets/slides/lec08/slide-41.jpg)

如何在一个完整的 Transformer 块中配置张量并行？如图所示（左侧 **(a) MLP**，右侧 **(b) Self-Attention**，将多头注意力按头切分为 $Q=[Q_1, Q_2], K=[K_1, K_2], V=[V_1, V_2]$，输出投影矩阵 $B$ 按行切分）：

- **按列切分**（Columnwise）：QKV 投影矩阵、MLP 升维投影（up-projection）；
- **按行切分**（Rowwise）：注意力输出投影（Attention output）、MLP 降维投影（down-projection）；
- **保持复制**（Replicated）：归一化层（norms）、MoE 路由器（routers）等小参数模块。

这种“先列切、后行切”的配对设计，使得整个 Self-Attention 子层与 MLP 子层在前向和反向中各自只需 **1 次 All-Reduce**（每个 Transformer 层共 2 次前向 + 2 次反向 All-Reduce）。

### Slide 42 · 何时使用张量并行？

![Slide 42：3B 模型在不同张量并行度下的单卡吞吐衰减柱状图](/assets/slides/lec08/slide-42.jpg)

- 在 GPU 集群上，通常**仅在单个节点内部（最多 8 张 GPU）使用张量并行**，以依托节点内高速 NVLink 互联。
- **图示解析（Throughput Scaling with TP, 3B Model）**：纵轴为每张 GPU 每秒处理的 token 数（Tokens/sec/GPU），横轴为张量并行度 TP = 2, 4, 8, 16, 32：
  - TP 从 2 增至 4：单卡吞吐下降 **-10.8%**；
  - TP 从 4 增至 8：单卡吞吐下降 **-12.2%**（仍在单节点 NVLink 内，损耗温和）；
  - TP 从 8 增至 16（跨越节点边界进入低速跨机网络）：单卡吞吐暴跌 **-42.7%**；
  - TP 从 16 增至 32：单卡吞吐再暴跌 **-65.6%**。

### Slide 43 · 张量并行与流水线并行的优缺点对比

![Slide 43：张量并行与流水线并行优劣及通信公式对比](/assets/slides/lec08/slide-43.jpg)

与流水线并行相比，张量并行表现如何？

- **优点（Pros）**：
  - **无气泡**（no bubble）：只要网络足够快，不存在等待其他设备的流水线空转；
  - **低工程复杂度**：易于通过封装模型层直接接入，无需大改训练基础设施；
  - **不依赖大 batch size** 就能高效工作。
- **缺点（Cons）**：
  - 通信量**远大于**流水线并行：
    - **流水线并行**：每个微批次在阶段边界仅需 $bsh$ 的点对点通信；
    - **张量并行**：**每一层**都需要进行如下通信量的 **All-Reduce** 集合通信：
      $$8 b s h \left(\frac{n_{\text{devices}} - 1}{n_{\text{devices}}}\right)$$
      （每层 2 个子层 × 前反向共 4 次 All-Reduce × 每次环状 All-Reduce 因子 $2 \cdot \frac{n-1}{n}$）。
- **使用原则**：只要拥有**低延迟、高带宽互联**（如节点内 NVLink），就应优先使用张量并行。

---

## Part 2C：激活显存、序列并行、专家并行与上下文并行

### Slide 44 · 最后一层复杂性：显存是动态的！

![Slide 44：PyTorch 训练步内动态显存分配时间曲线](/assets/slides/lec08/slide-44.jpg)

- 显存占用绝不仅仅是静态部分（参数与优化器状态），还包括动态的**激活值**（activations）！而且激活显存可以非常庞大。
- **图示解析**（PyTorch Memory Profiler 显存时间线，横轴 Time 0–270 ms，纵轴 Memory GB，峰值分配 `Max memory allocated: 0.53 GB`，峰值预留 `Max memory reserved: 0.59 GB`）：
  - **PARAMETER**（绿色底部）：恒定不变的参数显存；
  - **OPTIMIZER_STATE**（黄色块）：第一步优化器更新后分配并常驻的优化器状态；
  - **ACTIVATION**（红色拱形波峰）：每个训练步前向传播期间持续攀升、反向传播期间逐步释放；
  - **GRADIENT**（蓝色波峰）：反向传播期间累加产生并在更新后清空；
  - 此外图例还包含 `INPUT`、`TEMPORARY`、`AUTOGRAD_DETAIL` 与灰色尖峰 `Unknown`（临时缓冲区与框架开销）。

### Slide 45 · 激活显存的规模瓶颈

![Slide 45：不同参数规模模型在传统并行下激活显存突破 80GB 红线柱状图](/assets/slides/lec08/slide-45.jpg)

- 至此我们主要讨论的都是参数显存。张量并行与流水线并行可以线性削减参数显存……**但激活值怎么办？**
- **图示解析**（来源：[Korthikanti et al. 2022]）：对比了 22B、175B、530B 与 1T 四种规模模型在 `baseline`（常规 3D 并行）与 `present work`（引入序列并行与选择性激活重计算）下的单卡显存组成，蓝色为参数与优化器状态显存，绿色为激活显存，红色虚线标出 **80 GB**（单张 A100 显存上限）：
  - 在 `baseline` 下，尽管蓝色静态显存已被模型并行压缩到 30–45 GB，但绿色激活显存随模型规模急剧膨胀，1T 模型总显存突破 160 GB（远超 80 GB 显存墙）；
  - 采用新方案后，所有规模的激活显存均被大幅压低，总显存全部回落至 60 GB 以下。

### Slide 46 · 单层 Transformer 的激活显存公式

![Slide 46：未并行时单层 Transformer 激活显存公式与符号表](/assets/slides/lec08/slide-46.jpg)

- **出发点**：如果保存前向传播中的所有中间激活值，单层 Transformer 所需激活显存（单位：字节，BF16/FP16 存储）为：
  $$\text{Activations memory per layer} = sbh \left(34 + 5\frac{as}{h}\right)$$
- 其中 $5\dfrac{as}{h}$ 项（即 $5as^2b$）源自与序列长度呈二次方关系的自注意力矩阵（包括 attention dropout）。
- 与 FlashAttention 的思路一致，我们可以通过**激活重计算**（recomputation）消去这一二次项。

**符号定义表**（幻灯片右下角图例）：

| 符号 | 含义 | 符号 | 含义 |
| :---: | :--- | :---: | :--- |
| $a$ | 注意力头数（number of attention heads） | $p$ | 流水线并行度（pipeline parallel size） |
| $b$ | 微批大小（microbatch size） | $s$ | 序列长度（sequence length） |
| $h$ | 隐藏层维度（hidden dimension size） | $t$ | 张量并行度（tensor parallel size） |
| $L$ | Transformer 层数（number of transformer layers） | $v$ | 词表大小（vocabulary size） |

### Slide 47 · 张量并行下的激活显存

![Slide 47：张量并行下仍残留 10sbh 未切分激活显存公式](/assets/slides/lec08/slide-47.jpg)

启用张量并行（并行度为 $t$）后，单层激活显存变为：

$$\text{Activations memory per layer} = sbh \left(10 + \frac{24}{t} + 5\frac{as}{ht}\right)$$

- **张量并行**切分了自注意力与 MLP 中的矩阵乘法中间激活（将 $24$ 和 $5\frac{as}{h}$ 除以 $t$）。
- 但仍然残留着一项无法随 $t$ 缩小的 **$10sbh$**，它来自：
  - **LayerNorm**（$4sbh$）；
  - **Dropout**（$2sbh$）；
  - **Attention 与 MLP 的输入激活**（$4sbh$）。
- 单靠这些未被切分的复制激活项，显存就会随模型与序列长度持续膨胀，无法实现真正的线性缩减。

### Slide 48 · 让显存真正线性扩展：序列并行（Sequence Parallel）

![Slide 48：张量并行与序列并行交替协作的 Transformer 层架构图](/assets/slides/lec08/slide-48.jpg)

- **核心观察**：上述残留的 $10sbh$ 项对应的全部算子（LayerNorm、Dropout、残差加法）在序列维度上都是**逐位置独立运算**（pointwise ops over the sequence）。
- 因此，只需在张量并行组内，沿**序列维度**（sequence axis）将 LayerNorm / Dropout / 残差连接区域切分到各张 GPU 上，即可将 $10sbh$ 也除以 $t$。
- **通信算子设计**（充分利用 All-Reduce = Reduce-Scatter + All-Gather 的零额外通信等价性）：
  - **前向传播**：算子 $g$ 为 **All-Gather**（进入 Tensor Parallel 区域前拼回完整序列），算子 $\bar{g}$ 为 **Reduce-Scatter**（离开 Tensor Parallel 区域后按序列切分同时完成归约）；
  - **反向传播**：两者互换（$g$ 为 Reduce-Scatter，$\bar{g}$ 为 All-Gather）。
- **图示数据流**：`Transformer Layer Input` → `[Sequence Parallel: LayerNorm]` → `$g$` → `[Tensor Parallel: Self Attention + Linear]` → `$\bar{g}$` → `[Sequence Parallel: Dropout + 残差相加 + LayerNorm]` → `$g$` → `[Tensor Parallel: Linear + GeLU + Linear]` → `$\bar{g}$` → `[Sequence Parallel: Dropout + 残差相加]` → `Transformer Layer Output`。

### Slide 49 · 组合拳实现激活显存随设备数完全线性缩减

![Slide 49：五种配置下单层 Transformer 激活显存公式汇总表](/assets/slides/lec08/slide-49.jpg)

将张量并行、序列并行与选择性激活重计算组合起来，即可实现激活显存的完全线性扩展（$1/t$）：

| 并行与优化配置（Configuration） | 单层 Transformer 激活显存（Activations Memory Per Transformer Layer） |
| :--- | :--- |
| 无并行（no parallelism） | $sbh \left(34 + 5\dfrac{as}{h}\right)$ |
| 仅张量并行（tensor parallel, baseline） | $sbh \left(10 + \dfrac{24}{t} + 5\dfrac{as}{ht}\right)$ |
| 张量并行 + 序列并行（tensor + sequence parallel） | $sbh \left(\dfrac{34}{t} + 5\dfrac{as}{ht}\right)$ |
| 张量并行 + 选择性激活重计算（tensor parallel + selective activation recomputation） | $sbh \left(10 + \dfrac{24}{t}\right)$ |
| **张量并行 + 序列并行 + 选择性激活重计算** | **$sbh \left(\dfrac{34}{t}\right)$** |

### Slide 50 · 专家并行（Expert Parallelism）

![Slide 50：MoE Transformer 专家并行跨设备放置与 All-to-All 路由图](/assets/slides/lec08/slide-50.jpg)

- **核心思想**：对于混合专家模型（MoE），与其把单个矩阵乘法拆碎（张量并行），不如直接**把不同的专家（experts）拆分到不同设备上，并将 token 激活值动态路由过去**。
- **图示详解**：
  - 左侧为标准 MoE Transformer 编码器结构，其中部分层的 FFN 被替换为含门控路由（Gating）与多个专家（$\text{FFN}_1 \dots \text{FFN}_E$）的 MoE 层。
  - 右侧为带设备放置（device placement）的专家并行架构：Device 1 至 Device $E$ 各自保存常规的注意力层与标准 FFN 层副本（处理各自的数据分片 shard 1 … shard $E$），而在 MoE 层中，每台设备仅存放对应专家（如 Device 1 存 $\text{FFN}_1$，Device $E$ 存 $\text{FFN}_E$）。经过门控计算后，通过一次 **All-to-All Dispatch** 将各 token 发送至目标专家所在设备计算，算完后再通过一次 **All-to-All Combine** 将结果送回原设备。

### Slide 51 · 为什么选择专家并行（EP）？

![Slide 51：Megatron 准则 4——专家层优先使用 EP 而非 TP](/assets/slides/lec08/slide-51.jpg)

- 对于 MoE 的 MLP 专家层而言，EP 在系统行为上大致类似 TP——都需要高通信带宽，且都能分摊显存。
- 然而与路由激活值（EP）相比，强行切分矩阵乘法（TP）会降低单个矩阵尺寸从而损害计算效率。

**幻灯片嵌入 Megatron Core 文档准则 4 完整翻译**（Guideline 4: Prefer EP over TP for Expert Layers）：

| EP 优势（EP Advantages） | 详细说明（Details） |
| :--- | :--- |
| **更高的 GEMM 效率**（Better GEMM efficiency） | 更大的本地矩阵尺寸显著提升 GPU 利用率 |
| **更低的通信开销**（Lower communication） | 在 MoE 层上，EP 的通信量低于 TP |
| **更简洁的计算图**（Simpler computation graph） | 更易于实现通信与计算重叠 |
| **消除本地 Token 重排**（Token permutation） | 当 `EP = num_experts` 时，可完全消除本地 token 重排开销 |

- **示例**：在 Mixtral 8x7B 上，`EP8×TP1` 的性能优于 `EP4×TP2`。

### Slide 52 · 组合复杂性：EP 与其他并行策略的协同

![Slide 52：MoE 与 DP/TP/PP 组合的四种并行架构示意图](/assets/slides/lec08/slide-52.jpg)

- 朴素地看，我们可以将 EP 与其他所有并行策略自由正交组合。
- **但有两个重要实践注意事项**：
  - 数据并行（DP）通常与专家并行（EP）共享同一组设备维度（即复用 DP 副本组来切分专家，因此通常满足 $\text{EP} \le \text{DP}$）；
  - DP 与 TP 的混用可能产生不良交互，反而拉低硬件利用率。

**图示解析（Fig. 8：MoE 多种并行策略组合示意图）**：

- **(a) Data + Expert Parallelism**：GPU 1 与 GPU 2 各自处理输入 $X_1, X_2$ 的 Self-Attention，随后经 Gate、Encode 与 `All-to-All Dispatch` 分别路由至 GPU 1 的 FFN1 与 GPU 2 的 FFN2，再经 `All-to-All Combine` 与 Decode 返回。
- **(b) Data + Expert + Tensor Parallelism**：GPU 1–2 与 GPU 3–4 构成两个 DP 副本，每组内跨 2 张卡做 TP（Self-Attention 与 FFN 权重横向跨卡切分），同时在专家维度跨卡分布 FFN1–FFN4。
- **(c) Data + Expert + Pipeline Parallelism**：纵向划分为两个流水线阶段（下方 GPU 1–2 负责第 1 层 SA1 + FFN11/12，上方 GPU 3–4 负责第 2 层 SA2 + FFN21/22），每阶段内结合 DP 与 EP。
- **(d) Expert + Tensor Parallelism**：单份输入 $X_1$ 在 GPU 1–2 间对 Self-Attention 做 TP，同时将 4 个专家（FFN1–2 在 GPU 1，FFN3–4 在 GPU 2）按 EP 切分。
- **图注说明**：为保持清晰简洁，子图 (b)、(c)、(d) 省略了部分并行组内的 All-to-All、All-Reduce、点对点通信以及 Normalization、Encode、Decode、Gate 模块。

### Slide 53 · 复杂性进阶：解耦注意力层与专家层的并行策略

![Slide 53：Megatron Core MoE Parallel Folding 解耦注意力与 MoE 并行维度](/assets/slides/lec08/slide-53.jpg)

- **回顾**：MoE 通常仅作用于 MLP 层，而不作用于 Attention 层（除少数特殊变体外）。
- 这导致 Attention 层与 MLP 层在并行策略需求上存在天然失衡：
  - **高 TP** 对 Attention 层的并行化很有用（因为 Attention 无法使用 EP）；
  - **低 TP** 对 MLP 层的并行化更有利（我们宁愿用 EP 而不是 TP）。
- **应对方案**：采用更灵活的解耦并行策略（例如 NVIDIA Megatron Core 中的 **MoE Parallel Folding**）：

| 并行组（Parallelism Group） | 注意力层（Attention Layers） | MoE 层（MoE Layers） |
| :--- | :--- | :--- |
| **并行维度（Dimensions）** | $\text{TP} \times \text{CP} \times \text{DP} \times \text{PP}$ | $\text{ETP} \times \text{EP} \times \text{EDP} \times \text{PP}$ |

- 该机制将用于注意力的 `TP/CP/DP` 与用于 MoE MLP 的 `ETP/EP/EDP` 彻底分离。
- **参考链接**：`https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html`

### Slide 54 · 其他并行策略：上下文并行 / Ring Attention

![Slide 54：Context Parallel / Ring Attention 跨设备环形传递 KV 块示意图](/assets/slides/lec08/slide-54.jpg)

- **上下文并行 / 环形注意力**（Context parallel / Ring attention）：针对超长序列训练，将长序列的激活值沿序列维度切分到多张 GPU 上。
- **图示解析**：Device 1 与 Device 2 各自常驻本地的 `query block`；在执行 `Blockwise Attention` 时，各设备以环形流水方式向左/右循环传递 `Key Value Block`（键值块），一边计算当前 Q 块与本地 KV 块的注意力，一边异步通信下一轮所需的 KV 块；完成全序列注意力聚合后，再独立执行本地的 `Blockwise FeedForward`。

### Slide 55 · Part 2 总结：大语言模型并行方法全景对比表

![Slide 55：六大类大模型并行策略全方位对比表](/assets/slides/lec08/slide-55.jpg)

| 方法（Method） | 通信与同步特征（Comm/Sync） | 单卡参数显存（Param memory per rank） | 单卡激活/KV 显存（Activation / KV memory per rank） | 主要带宽开销（Main bandwidth cost） | 是否放大全局批大小？（Scales global batch?） | 易用性（Easy to use?） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DDP / ZeRO-1** | 每步梯度 All-Reduce | **无参数缩减**（ZeRO-1 仅切分优化器状态） | **无**（None） | 梯度流量 $\sim O(\text{params})$ | **是，随 DP 线性增长** | 非常容易（Very） |
| **FSDP / ZeRO-3** | 梯度与参数集合通信——可与计算重叠 | 参数/梯度/优化器状态均约 $\sim 1/\text{DP}$ | **无**（None） | 参数流量 $\sim O(\text{params})$，高于 DDP，支持重叠 | **是，随 DP 线性增长** | 中等（Moderate） |
| **Pipeline parallel（流水线并行）** | 层间激活点对点传输，存在**流水线气泡** | $\sim 1/\text{PP}$ | 取决于流水线微批缓冲数 | 阶段间激活传输流量 | **否**，但需要多个微批次 | **困难**（Hard） |
| **Tensor parallel（张量并行）** | **阻塞式激活通信** | 被 TP 切分的权重约 $\sim 1/\text{TP}$ | 配合 SP 后相关矩阵乘激活约 $\sim 1/\text{TP}$ | **每个模块均有激活规模的集合通信** | **否** | 困难（Hard） |
| **Sequence / Context parallel（序列/上下文并行）** | 每层进行序列分片交换 | **无**（None） | 序列侧激活 / KV 约 $\sim 1/\text{SP}$ 或 $1/\text{CP}$ | 激活 / KV 通信 | **否** | 困难（Hard） |
| **Expert parallel (MoE)（专家并行）** | **每个 MoE 层执行 token 分发 All-to-All** | 仅专家权重约 $\sim 1/\text{EP}$ | **无**（None） | **Token 路由 All-to-All** | **否**，但需保证每个专家有足够 token | 困难（Hard） |

---

## Part 3：3D/4D 并行组合准则与前沿大模型实践

### Slide 56 · FSDP 与张量（模型）并行的理论对比（TPU Scaling Book）

![Slide 56：TPU Scaling Book 算力与通信解析式及 4x4x4 网格批大小扩展相图](/assets/slides/lec08/slide-56.jpg)

- **决定并行模式优劣的关键物理量**：**每卡全局批大小**（Global batch size divided by GPU，即 $B / N$）。

**左表：各策略单层计算量与通信量解析式**（$B$ 为批大小，$D$ 为模型隐藏维度，$F$ 为前馈层中间维度，$X$ 为 FSDP/DP 轴芯片数，$Y$ 为 MP/TP 轴芯片数）：

| 策略（Strategy） | 单层计算量（Compute per layer，忽略门控 einsum） | 单层通信量（Comms per layer，字节，前向 + 反向） |
| :--- | :--- | :--- |
| **DP** | $4BDF/X + 8BDF/X$ | $0 + 8DF$ |
| **FSDP** | $4BDF/X + 8BDF/X$ | $4DF + 8DF$ |
| **MP** | $4BDF/Y + 8BDF/Y$ | $4BD + 4BD$ |
| **FSDP + MP** | $4BDF/(XY) + 8BDF/(XY)$ | $(4BD/X + 4DF/Y) + (8BD/X + 8DF/Y)$ |

**右图解析**（$4\times 4\times 4$ 网格上不同并行策略的批大小扩展行为）：

- 横轴为每芯片分摊的批大小 $B/N$（0 至 2000），纵轴为计算时间与通信时间之比（FLOPS time / Comms time，对数坐标）；水平虚线 $10^0 = 1$ 以上为**计算受限区**（Computation bound，高效率），以下为**通信受限区**（Communication bound，带宽瓶颈）。
- 三条曲线分别代表纯 FSDP（蓝）、纯 MP（橙，与 $B/N$ 无关的水平线，全程低于 $1$）和混合 **FSDP + MP**（绿）：
  - **$B < 400$**：所有方案均落在通信受限区（No scheme works when $B < 400$）；
  - **$400 < B < 850$**：只有混合 **FSDP + MP** 能进入计算受限区（Only mixed FSDP + MP works when $B < 850$）；
  - **$B > 850$**：混合 FSDP + MP 与纯 FSDP 均能进入计算受限区（Both mixed FSDP + MP and pure FSDP work when $B > 850$）。

### Slide 57 · “3D（4D）并行”：将全部原语融会贯通

![Slide 57：3D/4D 并行经验法则与多维拓扑映射示意图](/assets/slides/lec08/slide-57.jpg)

文献与大规模训练实践总结出的简洁经验法则（Simple rules of thumb）：

1. **第一步：直到模型能装进显存为止（Until your model fits in memory）**
   - 先使用**张量并行 / 专家并行**，上限设为**单机 GPU 数**（GPUs / machine）；
   - 再跨机器使用**流水线并行**（或视网络带宽情况改用 ZeRO-3 / FSDP）。
2. **第二步：接着填满剩余所有 GPU（Then until you run out of GPUs）**
   - 剩余全部 GPU 规模用**数据并行**（DP）横向扩展。
- **批大小不足时的补充**：如果你的批大小偏小，使用**梯度累积**（gradient accumulate），通过增大有效批大小换取更高的通信效率。

**右图解析**（DeepSpeed 3D 并行架构示意）：

- 外层纵向划分为两个数据并行副本（Data Parallel Rank 0 与 Rank 1），同位置分片间通过 `ZeRO` 双向箭头同步优化器状态与梯度；
- 每个副本内部横向切分为多个流水线阶段（Pipeline Stage 0：第 0–7 层；Stage 1：第 8–15 层；Stage 2：第 16–23 层），阶段间通过彩色箭头点对点传递激活值；
- 每个流水线阶段内部再沿模型宽度切分为 4 路张量并行（MP-0、MP-1、MP-2、MP-3）。

### Slide 58 · NVIDIA Megatron Core 官方配置建议范例

![Slide 58：Megatron Core 五条并行配置最佳实践指南](/assets/slides/lec08/slide-58.jpg)

幻灯片整理了 NVIDIA Megatron Core 文档中的五条核心配置指南（原文链接：`https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html`；标题中原拼写为 Metagron，实指 Megatron）：

**左侧：基础准则（The "basics"）**

- **准则 1：最小化模型并行，最大化数据并行**（Minimize Model Parallelism, Maximize Data Parallelism）
  - **目标（Goal）**：在不发生显存溢出（OOM）的前提下，尽量保持 TP / EP / PP 越小越好。
  - **原因（Why）**：模型并行会引入通信开销，损害整体训练吞吐。
  - **做法（How）**：启用分布式优化器（`--use-distributed-optimizer`）在 DP ranks 之间切分优化器状态，释放显存以支持更大的 DP 规模。
- **准则 2：将 EP 与 TP 通信限制在 NVLink 互联域内**（Keep EP and TP Communication Within NVLink Domain）
  - **目标（Goal）**：确保 $\text{EP} \times \text{TP}$ 容纳在单节点内（通常为 8 张 GPU）。
  - **原因（Why）**：EP 与 TP 均属通信密集型操作；NVLink 带宽远高于跨节点网络。
  - **扩展方式（Scaling）**：当需要跨越多节点扩展时，优先引入 PP，而不是把 TP / EP 扩出节点边界。
  - **注记（Note）**：对于像 DeepSeek-V3 这类超大规模 MoE 模型，EP 通信可能超出单机 NVLink 范围；此时应考虑采用 **1F1B A2A Overlap** 将 EP 通信与计算重叠。
- **准则 3：利用流水线并行实现多节点扩展**（Use Pipeline Parallelism (PP) for Multi-Node Scaling）
  - **目标（Goal）**：用 PP 将网络层分布到多台节点上，同时将 $\text{EP} \times \text{TP}$ 保持在 NVLink 域内。
  - **虚拟流水线（VPP）**：当 `PP >= 2` 时启用虚拟流水线并行（Virtual Pipeline Parallelism）以降低流水线气泡。
  - **配置参数（Config）**：通过 `--num-layers-per-virtual-pipeline-stage` 控制 VPP 粒度。

**右侧：进阶“加分项”（Plus more advanced "extras"）**

- **准则 4：专家层优先使用 EP 而非 TP**（Prefer EP over TP for Expert Layers）
  - 更高的 GEMM 效率（更大的本地矩阵尺寸提升 GPU 利用率）；
  - 更低的通信量（MoE 层中 EP 通信开销低于 TP）；
  - 更简洁的计算图（更容易重叠通信与计算）；
  - Token 重排优化（当 `EP = num_experts` 时消除本地 token 重排）。
  - 示例：对于 Mixtral 8x7B，`EP8×TP1` 优于 `EP4×TP2`。
- **准则 5：长序列场景启用上下文并行**（Enable Context Parallelism (CP) for Long Sequences）
  - **何时使用（When to use）**：序列长度 $\ge 8\text{K}$ tokens。
  - **关键因素（Key factor）**：CP 效率取决于通信与计算的重叠程度。
  - **配置参数（Config）**：设置 `--context-parallel-size` 沿多张 GPU 切分序列。

### Slide 59 · Narayanan et al. (2021) 的规模扩展策略实证表

![Slide 59：Megatron-LM 从 1.7B 到 1T 参数的 3D 并行配置与算力利用率完整实验表](/assets/slides/lec08/slide-59.jpg)

引自经典论文 *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*（Narayanan et al., 2021），完整展示了模型从 1.7B 扩展至 1 万亿参数（1008B）的 3D 并行配比与实测效率：

| 参数量（B） | 注意力头数 | 隐藏维度 | 层数 | 张量并行度（TP） | 流水线并行度（PP） | 总 GPU 数 | 批大小 | 单卡实测 TFLOP/s | 理论峰值占比 | 集群总算力（PFLOP/s） | 数据并行度（DP） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1.7 | 24 | 2304 | 24 | 1 | 1 | 32 | 512 | 137 | 44% | 4.4 | **32** |
| 3.6 | 32 | 3072 | 30 | 2 | 1 | 64 | 512 | 138 | 44% | 8.8 | **32** |
| 7.5 | 32 | 4096 | 36 | 4 | 1 | 128 | 512 | 142 | 46% | 18.2 | **32** |
| 18.4 | 48 | 6144 | 40 | 8 | 1 | 256 | 1024 | 135 | 43% | 34.6 | **32** |
| 39.1 | 64 | 8192 | 48 | 8 | 2 | 512 | 1536 | 138 | 44% | 70.8 | **32** |
| 76.1 | 80 | 10240 | 60 | 8 | 4 | 1024 | 1792 | 140 | 45% | 143.8 | **32** |
| 145.6 | 96 | 12288 | 80 | 8 | 8 | 1536 | 2304 | 148 | 47% | 227.1 | **24** |
| 310.1 | 128 | 16384 | 96 | 8 | 16 | 1920 | 2160 | 155 | 50% | 297.4 | **15** |
| 529.6 | 128 | 20480 | 105 | 8 | 35 | 2520 | 2520 | 163 | 52% | 410.2 | **9** |
| 1008.0 | 160 | 25600 | 128 | 8 | 64 | 3072 | 3072 | 163 | 52% | 502.0 | **6** |

**核心观察（Notes）**：

- 张量并行度（TP）先一路升至 8，随后封顶停在 **8**（单机 NVLink 边界）；
- 流水线并行度（PP）随之持续递增（1 → 2 → 4 → 8 → 16 → 35 → 64），确保超大模型能装入显存；
- 数据并行度（DP，幻灯片原文笔误为 Dara parallel）随模型规模增大逐步缩减，在最大的 1T 模型上降至 $\text{DP} = 6$，同时集群实测峰值利用率反而稳步攀升至 **52%**（总有效算力达 $502\text{ PFLOP/s}$）。

### Slide 60 · 精心设计的“3D”并行带来近线性扩展收益

![Slide 60：PTD-P 与纯 ZeRO-3 扩展至两千卡的单卡吞吐对比图](/assets/slides/lec08/slide-60.jpg)

- **核心结论**：GPU 数量成倍增加，单卡利用率却依然保持平坦高位（More GPUs, same, flat utilization!）！
- **图注完整翻译**（Figure 10）：展示了 PTD-P（流水线 + 张量 + 数据 3D 并行）与纯 ZeRO-3 在两个不同 GPT 模型上的单卡吞吐量对比（虚线为 175B GPT-3 模型，实线为 530B 模型）。实验中全局批大小固定，且 ZeRO-3 未搭配任何模型并行。可以看到 PTD-P 在两千卡规模上依然稳定在 150–170 TFLOP/s，而纯 ZeRO-3 随卡数增加单卡吞吐跌破 50 TFLOP/s。

### Slide 61 · 张量并行度等于 8 往往是最优解

![Slide 61：64 卡 A100 训练 162.2B 模型不同 PP 与 TP 组合吞吐曲线](/assets/slides/lec08/slide-61.jpg)

- 当在 64 张 GPU 上并行训练时，最佳配置往往是 **$8 \times 8$**（$\text{PP}=8, \text{TP}=8$）。
- **图注完整翻译**（Figure 13）：展示了在 64 张 A100 GPU 上训练 162.2B 参数 GPT 模型时，不同 `(Pipeline-parallel size, Tensor-parallel size)` 组合——`(2, 32)`、`(4, 16)`、`(8, 8)`、`(16, 4)`、`(32, 2)`——在 Batch size = 32（蓝线）与 Batch size = 128（橙线）下的单卡实测 TFLOP/s：
  - 左侧 $\text{TP} > 8$（如 16、32）因 TP 跨出节点导致跨机 All-Reduce 瓶颈；
  - 右侧 $\text{PP} > 8$（如 16、32）因流水线过深导致气泡比例增大；
  - 中间点 **$(8, 8)$** 恰好在两种开销间达到全局峰值（Batch size = 128 时约 165 TFLOP/s）。

### Slide 62 · 激活重计算能通过释放显存“赚回本钱”

![Slide 62：开启与关闭激活重计算在不同批大小下的吞吐对比曲线](/assets/slides/lec08/slide-62.jpg)

- **核心现象**：激活重计算（Activation recomputation）虽然引入了一次额外的前向计算开销，但通过大幅节省显存，**允许训练使用远更大的批大小，最终反而显著提升了整体吞吐量**（配置为 $t=8, p=16$）。
- **图示解析**：横轴为 Batch size（1 至 256），纵轴为吞吐量（sequences/second）：
  - **关闭激活重计算**（W/o act. recomputation，橙色菱形）：在相同小批大小（1–8）下略快，但批大小超过 8 即发生 OOM，最高吞吐止步于约 $3.9\text{ seq/s}$；
  - **开启激活重计算**（Act. recomputation，蓝色圆点）：批大小可一路扩展至 256，充分填满流水线与硬件算力，最终吞吐飙升至约 **$7.8\text{ seq/s}$**（接近关闭重计算极限的 2 倍）。

### Slide 63 · 前沿大模型实践：Dolma / OLMo

![Slide 63：OLMo/Dolma 分布式训练框架原文摘录](/assets/slides/lec08/slide-63.jpg)

- **幻灯片批注**：**Dolma**（论文实际对应 AllenAI 同团队的 OLMo 系列）—— 7B 模型采用 **FSDP**（大致可在节点内或中小规模直接跑通）。
- **嵌入论文摘录完整翻译（3.1 Distributed Training Framework）**：
  > 我们通过 PyTorch 的 FSDP 框架（Zhao et al., 2023）采用 ZeRO 优化器策略（Rajbhandari et al., 2019）来训练模型，通过跨 GPU 切分模型权重及其对应的优化器状态降低显存消耗。在 7B 规模上，这使我们能够在现有硬件上以每 GPU $4096$ tokens 的微批大小进行训练（见 Section 3.4）。对于 OLMo-1B 和 OLMo-7B 模型，我们采用恒定约 $4\text{M}$ tokens 的全局批大小（$2048$ 个样本，每个样本序列长度为 $2048$ tokens）。对于正在训练中的 OLMo-65B 模型，我们采用批大小预热策略：从约 $2\text{M}$ tokens（$1024$ 个样本）起步，每训练 $100\text{B}$ tokens 翻倍一次，直至达到约 $16\text{M}$ tokens（$8192$ 个样本）。
  >
  > 为提升吞吐量，我们结合 FSDP 内置配置与 PyTorch 的 `amp` 模块实施混合精度训练（Micikevicius et al., 2017）。后者确保 softmax 等特定算子始终以全精度运行以提升稳定性，其余算子则采用 `bfloat16` 半精度执行。在我们的具体配置中，每张 GPU 本地持有的已切分模型权重与优化器状态均以全精度保存；每个 Transformer 块内的权重仅在前向和反向传播期间于单卡上物化为完整参数时才转换为 `bfloat16`。跨 GPU 的梯度归约同样以全精度完成。

### Slide 64 · 前沿大模型实践：DeepSeek 与 DeepSeek-V3

![Slide 64：DeepSeek 基础设施原文摘录与 DeepSeek-V3 并行配置](/assets/slides/lec08/slide-64.jpg)

- **幻灯片总结**：
  - **DeepSeek（早期稠密模型）**：ZeRO Stage 1 + 张量并行 + 序列并行 + 流水线并行。
  - **DeepSeek-V3**：$\text{PP} = 16$，**$\text{EP} = 64$（跨 8 个节点）**，ZeRO Stage 1；其专家并行采用 **1F1B A2A Overlap**（DualPipe / 双向流水线通信计算重叠）隐藏跨节点 All-to-All 开销。
- **嵌入论文摘录完整翻译（2.4. Infrastructures）**：
  > 我们使用名为 HAI-LLM（High-flyer, 2023）的高效轻量级训练框架来训练和评估大语言模型。该框架参照 Megatron（Korthikanti et al., 2023; Narayanan et al., 2021; Shoeybi et al., 2019）集成了数据并行、张量并行、序列并行以及 1F1B 流水线并行。我们还利用 FlashAttention（Dao, 2023; Dao et al., 2022）提升硬件利用率，并使用 ZeRO-1（Rajbhandari et al., 2020）在数据并行 ranks 间切分优化器状态。同时我们也着力将计算与通信重叠以最小化额外等待开销，包括将最后一个微批次的反向传播与 ZeRO-1 中的 reduce-scatter 重叠，以及将 GEMM 计算与序列并行中的 all-gather / reduce-scatter 重叠。部分层与算子经过融合以加速训练，包括 LayerNorm、尽可能融合的 GEMM 以及 Adam 参数更新。为提升训练稳定性，我们在 bf16 精度下训练模型，但以 fp32 精度累加梯度。此外我们实现了原位交叉熵（in-place cross-entropy）以减少 GPU 显存消耗：即在交叉熵 CUDA kernel 中实时将 bf16 logits 转为 fp32（而非预先在 HBM 中整体转换），计算对应的 bf16 梯度，并用梯度直接覆写原 logits 显存。

### Slide 65 · 前沿大模型实践：Yi 与 Yi-Lightning

![Slide 65：Yi 技术报告性能与成本效率原文摘录及 Yi-Lightning 演进](/assets/slides/lec08/slide-65.jpg)

- **幻灯片总结**：
  - **Yi**：ZeRO Stage 1 + 张量并行 + 流水线并行。
  - **Yi-Lightning（2025）**：用**专家并行**（Expert parallelism）取代了张量并行。
- **嵌入论文摘录完整翻译（Performance and Cost Efficiency）**：
  > *显存*与*通信*受限是大规模模型训练面临的两大核心技术挑战，单靠堆砌更多 GPU 无法解决，需要综合方案。我们采用并改进了以下四项技术来攻克显存与通信瓶颈：(1) 采用 ZeRO-1 跨数据并行进程切分优化器状态以消除显存冗余；(2) 在计算节点内部结合张量并行与流水线并行以规避跨节点通信瓶颈，精心设计与优化的 3D 并行策略得以避免使用激活检查点（activation checkpointing）并将流水线气泡降至最低；(3) 采用 FlashAttention 与 JIT 算子融合技术，减少冗余全局显存访问与消耗；(4) 采用拓扑感知的资源分配（rank 排布策略），最小化跨越 Fat-Tree 典型网络中不同交换机层级的通信流量。

### Slide 66 · 前沿大模型实践：Llama 3 405B 并行配置

![Slide 66：Llama 3 405B 三阶段 4D 并行配置表与网络感知排布原文](/assets/slides/lec08/slide-66.jpg)

**Llama 3 405B 三阶段 4D 并行配置表**（依次对应：Stage 1 小批大小/半规模预训练、Stage 2 全规模预训练、Stage 3 长上下文扩展）：

| GPUs | TP | CP | PP | DP | 序列长度（Seq. Len.） | 每 DP 批大小（Batch size/DP） | 每步总 Token 数（Tokens/Batch） | TFLOPs/GPU | BF16 MFU |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8,192 | 8 | 1 | 16 | 64 | 8,192 | 32 | 16M | 430 | 43% |
| 16,384 | 8 | 1 | 16 | 128 | 8,192 | 16 | 16M | 400 | 41% |
| 16,384 | 8 | 16 | 16 | 8 | 131,072 | 16 | 16M | 380 | 38% |

**嵌入论文摘录完整翻译（Network-aware parallelism configuration）**：

> **网络感知的并行配置**：并行维度的嵌套顺序 `[TP, CP, PP, DP]` 针对网络通信特性进行了专门优化。最内层的并行需要最高的网络带宽和最低的延迟，因此通常被约束在同一台服务器内部；最外层的并行可能会跨越一个多跳网络（multi-hop network），因此必须能容忍更高的网络延迟。基于对网络带宽与延迟的不同需求，我们按 `[TP, CP, PP, DP]` 的顺序排布并行维度。DP（即 FSDP）位于最外层，因为它能够通过异步预取切分权重与归约梯度来容忍较长的网络延迟。如何在避免 GPU 显存溢出的同时找到通信开销最小的并行配置极具挑战性。我们开发了一套显存消耗估算器与性能预测工具，帮助团队高效探索不同并行组合、预测整体训练性能并定位显存缺口。

### Slide 67 · Llama 3 405B 旁注：万卡规模下的高频硬件故障

![Slide 67：Llama 3 405B 54 天预训练意外中断根因统计表](/assets/slides/lec08/slide-67.jpg)

- **旁注**：在 16,384 卡的超大规模下，GPU 与硬件故障成为常态！
- **Table 5 完整翻译**（Llama 3 405B 预训练 54 天内意外中断的根因分类——**约 78% 的意外中断归因于已确认或疑似的硬件问题**）：

| 故障组件（Component） | 类别（Category） | 中断次数（Interruption Count） | 中断占比（% of Interruptions） |
| :--- | :--- | :---: | :---: |
| 故障 GPU（Faulty GPU） | GPU | 148 | 30.1% |
| GPU HBM3 显存（GPU HBM3 Memory） | GPU | 72 | 17.2% |
| 软件缺陷（Software Bug） | Dependency | 54 | 12.9% |
| 网络交换机/线缆（Network Switch/Cable） | Network | 35 | 8.4% |
| 主机非计划维护（Host Maintenance） | Unplanned Maintenance | 32 | 7.6% |
| GPU SRAM 内存（GPU SRAM Memory） | GPU | 19 | 4.5% |
| GPU 系统处理器（GPU System Processor） | GPU | 17 | 4.1% |
| 网卡（NIC） | Host | 7 | 1.7% |
| NCCL 看门狗超时（NCCL Watchdog Timeouts） | Unknown | 7 | 1.7% |
| 静默数据损坏（Silent Data Corruption） | GPU | 6 | 1.4% |
| GPU 导热界面与传感器（GPU Thermal Interface + Sensor） | GPU | 6 | 1.4% |
| 固态硬盘（SSD） | Host | 3 | 0.7% |
| 电源（Power Supply） | Host | 3 | 0.7% |
| 服务器机箱（Server Chassis） | Host | 2 | 0.5% |
| IO 扩展板（IO Expansion Board） | Host | 2 | 0.5% |
| 软件依赖（Dependency） | Dependency | 2 | 0.5% |
| CPU | Host | 2 | 0.5% |
| 系统内存（System Memory） | Host | 2 | 0.5% |

### Slide 68 · 前沿大模型实践：Gemma 2（TPU 集群）

![Slide 68：Gemma 2 计算基础设施原文摘录](/assets/slides/lec08/slide-68.jpg)

- **幻灯片总结**：针对 2B、9B、27B 模型，采用 **ZeRO-3 + MP（= TP + SP）+ DP**（完全不使用 PP）。
- **嵌入论文摘录完整翻译（3.3. Compute Infrastructure）**：
  > 我们使用 TPUv4、TPUv5e 和 TPUv5p 训练模型（如 Table 3 所列）。对于 **2B 模型**，我们在 $2\times 16\times 16$ 配置的 TPUv5e 上训练，共 $512$ 颗芯片，采用 $512$ 路数据复制和 $1$ 路模型切分。对于 **9B 模型**，我们在 $8\times 16\times 32$ 配置的 TPUv4 上训练，共 $4096$ 颗芯片，采用 $1024$ 路数据复制和 $4$ 路模型切分。对于 **27B 模型**，我们在 $8\times 24\times 32$ 配置的 TPUv5p 上训练，共 $6144$ 颗芯片，采用 $768$ 路数据复制和 $8$ 路模型切分。
  >
  > 优化器状态进一步使用类似 ZeRO-3（Ren et al., 2021）的技术进行切分。对于超出单个 Pod 的规模，我们采用 Pathways 方法（Barham et al., 2022）在数据中心网络上执行数据副本间的梯度归约。我们还使用 JAX（Roberts et al., 2023）与 Pathways 的“单控制器”（single controller）编程范式。与 Gemma 1 一致，我们采用 GSPMD 分区器（Xu et al., 2021）编排训练步计算，并使用 MegaScale XLA 编译器（XLA, 2019）。

### Slide 69 · 前沿大模型实践：Mixtral 8x22B（Megatron 参考配置）

![Slide 69：Megatron 文档中 MoE 模型并行配置参考表](/assets/slides/lec08/slide-69.jpg)

- **幻灯片批注**：来自 Megatron 文档——Mixtral 8x22B 配置为 `TP / PP / CP / EP = 4 / 4 / 1 / 8`，由此推算 DP 大概率为 **2**（因为 $4 \times 4 \times 1 \times 8 \times 2 = 256$ GPUs，若按未折叠组计）。

**嵌入表格完整翻译（Mixture-of-Experts Models）**：

| 模型（Model） | 规模（Size） | GPUs | TP | PP | CP | EP | 配置说明（Configuration Notes） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Mixtral** | 8x7B | 64 | 1 | 4 | 1 | 8 | 8 个专家配 `EP=8` |
| **Mixtral** | 8x22B | 256 | 4 | 4 | 1 | 8 | 大型 MoE 采用 `TP+PP+EP` |
| **DeepSeek-V3** | 671B | 1024 | 2 | 16 | 1 | 64 | 含 256 个专家的超大规模 MoE |

### Slide 70 · 前沿大模型实践：Nemotron 3 Super 120B-A12B（长上下文阶段）

![Slide 70：Nemotron 3 Super 120B-A12B 长上下文扩展原文摘录](/assets/slides/lec08/slide-70.jpg)

- **幻灯片摘要**：摘自长上下文扩展章节——并行配置为 **`TP / PP / CP / EP = 2 / 0 / 64 / 64`**（即无 PP，采用 2 路 TP、64 路 CP、64 路 EP）。
- **嵌入论文摘录完整翻译**：
  > 与 Nemotron 3 Nano 类似，我们在预训练末尾增加了一个长上下文阶段（LC-Phase）。在 LC-Phase 中，我们通过持续预训练（CPT）赋予基座模型长上下文能力。我们采用恒定学习率 $4.5 \times 10^{-6}$ 和大小为 $16$ 的全局批大小，在 **GB200 GPU** 上使用 **64 路上下文并行、2 路张量并行和 64 路专家并行**进行训练。我们复用了来自 Nemotron 2 与 3 Nano 的长上下文文档问答数据集，将其在 LC 阶段数据配比中设为 $20\%$，其余 $80\%$ 为按比例缩减的 Phase 2 数据。我们首先在 **$1,048,576$（1M）** 上下文长度上执行持续预训练，该阶段持续了 $34\text{B}$ tokens。随后我们增加了第二个阶段，交替在 1M 与 4K 序列上进行训练，以缓解我们观察到的对数学类基准测试的轻微负面影响；第二阶段持续了 $17\text{B}$ tokens。

### Slide 71 · 前沿大模型实践：Qwen 3（235B-A22B 与 30B-A3B）

![Slide 71：Qwen 3 并行配置表与跨硬件平台 MoE 性能参考表](/assets/slides/lec08/slide-71.jpg)

- **幻灯片摘要**：针对 **Qwen 3 235B-A22B**（幻灯片副标题笔误作 225B-A22B）与 **30B-A3B**——小模型在 8 张 GPU 内主要依靠**专家并行（EP=8）**，大模型则采用 **TP=2 / PP=8 / EP=32** 并行组合。

**左表：并行配置表（Parallelism Configuration）**

| 模型（Model） | 模式（Mode） | TP | PP | EP | 总 GPU 数 | 使用场景（Use Case） |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen3-30B-A3B** | Pretrain | 1 | 1 | 8 | 8 | 预训练（单节点） |
| **Qwen3-30B-A3B** | Full SFT | 1 | 1 | 8 | 8 | 全参数有监督微调 |
| **Qwen3-30B-A3B** | LoRA/DoRA | 1 | 1 | 8 | 8 | 参数高效微调（单节点） |
| **Qwen3-235B-A22B** | Pretrain | 2 | 8 | 32 | 512 | 预训练（64 节点） |
| **Qwen3-235B-A22B** | Full SFT | 2 | 8 | 32 | 512 | 全参数有监督微调（64 节点） |
| **Qwen3-235B-A22B** | LoRA/DoRA | 2 | 8 | 32 | 512 | 参数高效微调（64 节点） |

**右表：主流大规模 MoE 跨硬件实测吞吐与典型并行形态**

| 工作负载族（Workload family） | 硬件（Hardware） | 典型吞吐与 MFU 区间（Typical band） | 代表性并行形态（Representative shape） |
| :--- | :--- | :--- | :--- |
| DSV3, large-scale | H100 | 100–500 TFLOPS/GPU 中低段，15%–20% MFU | `TP2, EP64, PP8, DeepEP` |
| DSV3, large-scale | B200 | 高数百 TFLOPS/GPU，约 15% MFU | `TP1, EP32, PP8, DeepEP` |
| DSV3, large-scale | GB200 | 约 1K TFLOPS/GPU，20% 出头 MFU | `TP1, EP64, PP4, HybridEP` |
| DSV3, large-scale | GB300 | 高于 GB200 区间，常见 25% 左右 MFU | `TP1, EP64, PP4, HybridEP` |
| Qwen3 235B | H100 | 300+ TFLOPS/GPU，约 30% MFU | `TP2, EP32, PP8, DeepEP` |
| Qwen3 235B | GB200 | 调优后达高数百 TFLOPS/GPU | `TP1 or TP2, EP32-64, PP4, HybridEP` |
| Qwen3 30B | H100 | 200+ TFLOPS/GPU | `TP1, EP8, PP1, DeepEP` |
| Qwen3-Next 80B | GB200 | BF16 级别任务达 300+ TFLOPS/GPU | `TP1, EP32, PP2, HybridEP` |

### Slide 72 · 前沿模型并行配置总览表

![Slide 72：八大前沿模型 5D 并行配置横向总览表](/assets/slides/lec08/slide-72.jpg)

| 模型 | DP | TP / SP | EP | PP | CP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek** | ??（ZeRO-1） | 1 | 8 | 16 | ?? |
| **DeepSeek-V3** | ??（ZeRO-1） | 1 | 64 | 16 | ?? |
| **Yi** | ??（ZeRO-1） | >0 | 1 | >0 | ?? |
| **Llama 3 405B** | 128 | 8 | 0 | 16 | 1 |
| **Gemma 2** | 768 | 8 | 0 | 0 | 0 |
| **Mixtral 8x22B（Megatron）** | 2 | 4 | 8 | 4 | 1 |
| **Nemotron 3 120B（长上下文）** | ?? | 2 | 64 | ?? | 64 |
| **Qwen 3（Megatron）** | ?? | 2 | 32 | 8 | 1 |

- **共同规律（Patterns）**：**TP 通常 $\le 8$**（受限于单机高速互联域）；**EP 可以做到很大**（如 32 或 64，但通信重叠与负载均衡极具挑战）；**长上下文训练阶段则使用大规模 CP**（如 16 至 64）。

### Slide 73 · 全讲总结

![Slide 73：Lecture 8 全讲核心要点回顾](/assets/slides/lec08/slide-73.jpg)

- 超越单卡极限后，模型扩展必然需要**多 GPU、多节点并行**（multi-gpu, multi-node parallelism）。
- 并行问题没有“一招鲜”的单一解法——现实大规模训练通常需要**同时组合三大类方法**（数据并行、模型并行、激活/序列并行）。
- 尽管底层系统复杂，但将不同并行维度映射到集群硬件拓扑上，遵循的仍是**简洁、可解释的经验法则**（simple, interpretable rules of thumb）。
