**Stanford CS336（Spring 2026）第 8 讲交互精学指南**，对应主讲人 Tatsunori Hashimoto 的讲义 `lecture_08.pdf`（共 73 页）。本讲系统拆解超大规模语言模型训练的并行计算体系：从数据中心互联拓扑与集合通信理论下界出发，逐层剖析数据并行（DDP / ZeRO-1/2/3 / FSDP）的显存与批大小极限，完整推导 **流水线并行（PP）**、**张量并行与序列并行（TP + SP）**、**专家并行（EP）** 与 **上下文并行（CP）** 的显存、通信与调度数学模型，并最终落脚到 3D/4D/5D 设备网格拓扑映射法则与前沿万卡集群的真实配置全景。

在全课程体系中，本讲承接 [Lecture 5 GPU 与 TPU 微架构](../lec05-gpus-tpus/) 的单卡算力与存储层次、[Lecture 6 Profiling 与 Triton 核函数](../lec06-kernels-triton/) 的核内融合优化，以及 [Lecture 7 集合通信与 DDP/ZeRO](../lec07-parallelism-collectives/) 的基础通信机制，为 [Assignment 2 系统剖析与分布式训练](../asst2-systems/) 提供完整的多卡工程坐标，并衔接后续 [Lecture 9 缩放定律与 IsoFLOP](../lec09-scaling-laws-isoflop/) 的宏观算力分配框架。

<div class="intuition-box">
<div class="box-label">本讲三大核心目标与三段式路线（Slide 01–03）</div>

本讲围绕三个系统级工程命题展开：

1. **理解超大规模训练的系统复杂度**：显存墙、通信带宽墙、批大小缩放天花板与万卡级硬件容错；
2. **掌握各类并行范式及其组合必然性**：为何没有单一策略能解决全部瓶颈，必须同时组合数据并行、模型并行与激活并行；
3. **拆解真实世界的前沿训练集群配置**：从硬件拓扑出发推演可解释的 3D/4D/5D 组合经验法则，并对照 Llama 3 405B、DeepSeek-V3、Gemma 2、Qwen 3 等真实账本。

全文对应讲义三大板块：**Part 1 集群网络与集合通信基础（Slide 04–13）** $\to$ **Part 2 标准 LLM 并行训练原语（Slide 14–55）** $\to$ **Part 3 3D/4D/5D 扩展法则与前沿模型实战（Slide 56–73）**。

</div>

---

## 1. 集群网络基础与集合通信下界（Slide 04–13）

### 1.1 单卡缩放的双重物理极限：算力与显存

前沿语言模型训练撞上的第一道硬约束，是单张 GPU 在 **算力** 与 **显存容量** 上同时触顶（Slide 04–05）：

- **算力极限（Slide 04）**：尽管单芯片推理算力在十年间实现了超过 $1000\times$ 的飞跃（NVIDIA 数据：低精度数值格式 $16\times$、专用矩阵指令 DP4/HMMA/IMMA $12.5\times$、制程从 $28\text{ nm}$ 演进至 $5\text{ nm}$ 贡献 $2.5\times$、2:4 结构化稀疏贡献 $2\times$，使单芯片峰值从 K20X 的 `3.94 TOPS` 跃升至 H100 FP8 的 `4000 TOPS`），但单芯片性能仍远低于前沿模型 $10^{24}\text{–}10^{26}\text{ FLOPs}$ 的训练总算力需求。Top500 超算性能趋势图显示，全球最快超算已跨越 **$1\text{ EFlop/s}$**（百亿亿次/秒）并迈向 $10\text{ EFlop/s}$，唯有把整个集群组织成一台统一计算机器，才能承载这种量级的计算。
- **显存极限（Slide 05）**：模型参数量在 2018–2022 年间呈指数膨胀——从 **ELMo（94M）**、**BERT-Large（340M）**、**GPT-2（1.5B）**、**Megatron-LM（8.3B）**、**T5（11B）**、**Turing-NLG（17.2B）**、**GPT-3（175B）** 一路飙升至 **Megatron-Turing NLG（530B）**。单张 80GB A100/H100 甚至装不下纯权重，更遑论训练所需的梯度、优化器状态与动态激活值。

![单卡 GPU 缩放的显存极限与大模型参数增长曲线](/assets/slides/lec08/slide-05.jpg)

### 1.2 节点内与节点间的硬件带宽鸿沟

跨越单卡极限的路径是在多 GPU 与多机器间切分计算与显存，但现代 GPU 集群的网络带宽高度不对称（Slide 06）：

![8 卡服务器节点的机内 NVLink 与机间 InfiniBand 双层互联拓扑](/assets/slides/lec08/slide-06.jpg)

以讲义展示的 8 卡服务器节点架构为例，集群物理互联严格划分为两个层级：

| 互联层级 | 物理拓扑与代表硬件 | 典型单卡带宽与延迟特征 | 适配的并行维度 |
| :--- | :--- | :--- | :--- |
| **节点内 Scale-Up 域（Intra-node）** | 8 块 GPU（$\text{GPU}_0\text{–}\text{GPU}_7$）经 **NVLink 3.0**（每通道 $400\text{ GT/s}$）与 6 颗 **NVSwitch** 全互联；H100 HGX 升级至 NVLink 4.0，GB200 NVL72 将该域扩展至 72 卡机柜 | 8×H100 单卡双向 **$900\text{ GB/s}$**（单向 $450\text{ GB/s}$），微秒级延迟 | **张量并行（TP）**、**序列并行（SP）**、单机内 **专家并行（EP）** |
| **节点间 Scale-Out 域（Inter-node）** | 双路 CPU（$16\times$ xGMI-2，每通道 $16\text{ GT/s}$）与 PCIe 4.0 PLX 交换芯片挂载 4 张 **HDR InfiniBand 网卡（HCA0–HCA3）**，以 $4\times 50\text{ GT/s}$ 链路连至外部 $\text{Switch}_0/\text{Switch}_1$；H100 节点通常配 8×400 Gbps NDR IB / RoCEv2 | 每 GPU 对应 $400\text{ Gbps}$ = **$50\text{ GB/s}$** 单向带宽，需经多级 Leaf/Spine 交换机 | **流水线并行（PP）**、**数据并行（DP / FSDP）**、长序列 **上下文并行（CP）** |

**核心硬件不对称性**：节点内 Scale-Up 带宽比跨节点 Scale-Out 高出 **$9\times\text{–}18\times$**，延迟低一个数量级。这一物理鸿沟是后文一切并行拓扑排布的根本出发点。

### 1.3 五大集合通信原语与 Ring 带宽下界推导

分布式训练中的同步操作统一抽象为五种标准集合通信原语（Collective Communication，Slide 07）：

![五大标准集合通信原语示意图](/assets/slides/lec08/slide-07.jpg)

设参与通信的进程组共有 $N$ 个 Rank（编号 $0, 1, \dots, N-1$），每个 Rank 持有长度为 $M$ 字节的数据张量（或长度为 $M/N$ 的分片）：

| 集合原语 | 输入分布 | 输出结果与语义（以求和归约为例） | 典型使用场景 |
| :--- | :--- | :--- | :--- |
| **All-Reduce** | 每 Rank 持完整向量 $\mathbf{x}^{(r)}$ | 每 Rank 均得完整归约和 $\mathbf{y}[i] = \sum_{r=0}^{N-1} \mathbf{x}^{(r)}[i]$ | DDP 梯度同步、标准 TP 层内激活归约 |
| **Broadcast** | 仅 root Rank 持向量 $\mathbf{x}$ | 所有 Rank 均得 $\mathbf{y}[i] = \mathbf{x}[i]$ | 初始化权重分发、主节点同步配置 |
| **Reduce** | 每 Rank 持完整向量 $\mathbf{x}^{(r)}$ | 仅 root Rank 得到 $\mathbf{y}[i] = \sum_{r=0}^{N-1} \mathbf{x}^{(r)}[i]$ | Loss / 监控指标汇总、逐层梯度定点归约 |
| **All-Gather** | 每 Rank 仅持第 $r$ 个分片 $\mathbf{x}_r$ | 所有 Rank 拼接得到完整向量 $\mathbf{y}[r \cdot c + i] = \mathbf{x}_r[i]$ | ZeRO-1/2/3 参数收集、SP 进入 TP 区前拼接序列 |
| **Reduce-Scatter** | 每 Rank 持完整向量（含 $N$ 分片） | 第 $r$ 个 Rank 仅获得第 $r$ 分片的归约和 $\mathbf{y}_r[i] = \sum_{k=0}^{N-1} \mathbf{x}^{(k)}[r \cdot c + i]$ | ZeRO-1/2/3 梯度归约并切分、SP 离开 TP 区后切回序列 |

![All-Reduce 等价拆解为 Reduce-Scatter 紧接 All-Gather](/assets/slides/lec08/slide-08.jpg)

<div class="formula-card">
<div class="box-label">补全推导 · Ring 算法的带宽下界与 All-Reduce 等价分解（Slide 08）</div>

将 $N$ 张 GPU 排成逻辑环（$0 \to 1 \to \dots \to N-1 \to 0$），每个节点单向发送带宽为 $\beta$，待归约张量总大小为 $M$ 字节，均匀切分为 $N$ 块，每块大小 $\frac{M}{N}$ 字节。

1. **阶段一：Ring Reduce-Scatter**
   - 第 1 步，每张卡把各自负责起始偏移的 1 个数据块发送给右侧邻居，并接收左侧邻居发来的数据块与本地对应块累加；
   - 重复执行 **$N - 1$ 步**，每步所有链路同时满载发送 $\frac{M}{N}$ 字节。第 $N-1$ 步结束后，每张卡上恰好有 1 个数据块集齐了全部 $N$ 张卡的累加和；
   - **每卡总发送字节数**：
     $$V_{\text{RS}} = (N - 1) \cdot \frac{M}{N} = \frac{N - 1}{N} M$$
2. **阶段二：Ring All-Gather**
   - 每张卡将阶段一得到的完整归约分片沿环继续接力传递 **$N - 1$ 步**，每步发送 $\frac{M}{N}$ 字节（仅拷贝不再累加），完成后每张卡均集齐全部 $N$ 块；
   - **每卡总发送字节数**：
     $$V_{\text{AG}} = (N - 1) \cdot \frac{M}{N} = \frac{N - 1}{N} M$$
3. **总通信量与信息论下界验证**：
   - 将两步串联即完成一次精确的 **All-Reduce**：
     $$V_{\text{AR}} = V_{\text{RS}} + V_{\text{AG}} = \mathbf{2 \frac{N - 1}{N} M}$$
   - **为何在带宽受限体制下这是最优下界**？在 `All-Reduce` 中，任意一张卡上最终输出的 $M$ 字节里，有 $\frac{N-1}{N} M$ 字节包含其他 $N-1$ 张卡的原始贡献，且每张卡本地持有的原始数据也必须把 $\frac{N-1}{N} M$ 字节送出才能被他人归约并汇聚回全组。由全系统总输入/输出端口流量守恒，每卡至少需送出 $\frac{N-1}{N} M$ 完成归约（Reduce-Scatter 下界）、再至少接收/广播 $\frac{N-1}{N} M$ 完成结果分发（All-Gather 下界），因此在大消息带宽受限体制（Bandwidth-limited regime，忽略 $\alpha$ 延迟项）下，**理论时间下界即为**：
     $$T_{\text{AR, min}} = \frac{2(N-1)}{N} \cdot \frac{M}{\beta}$$

这一恒等式 $\text{All-Reduce} \equiv \text{Reduce-Scatter} + \text{All-Gather}$ 是整讲最核心的数学杠杆——**ZeRO-1 优化器状态切分** 与 **序列并行（SP）** 能够以“零额外通信字节”换取巨额显存缩减，全部直接源于此。

</div>

### 1.4 集群拓扑博弈：TPU 环形网格 vs GPU 交换网络与 Scale-Up 域边界

两大主流 AI 加速器生态在集群互联上选择了不同的底层拓扑哲学（Slide 09–12）：

![TPU 环形网格与 NVIDIA DGX A100/H100 256 SuperPOD 网络对比](/assets/slides/lec08/slide-09.jpg)

1. **TPU 环形网格（Toroidal Mesh）vs GPU 交换式全互联（Switched All-to-All，Slide 09）**：
   - **TPU**：芯片在 2D/3D 空间内与物理紧邻芯片直连，首尾环绕组成 Torus 网格，省去了昂贵的高基数中心交换机；
   - **GPU SuperPOD**：DGX A100 256 SuperPOD 通过两级 IB HDR Leaf/Spine 交换机互联 32 台节点（256 卡），而 **DGX H100 256 SuperPOD** 进一步通过跨节点 **NVLink Switch（NVS）** 实现 256 卡高速全互联：

| 集群规模 | 对比指标 | DGX A100 SuperPOD | DGX H100 SuperPOD | H100 相对增益 |
| :--- | :--- | :---: | :---: | :---: |
| **单台 DGX（8 GPUs）** | 稠密算力 / 对分带宽 / 归约带宽 | `2.5 PFLOP/s` / `2,400 GB/s` / `150 GB/s` | `16 PFLOP/s` / `3,600 GB/s` / `450 GB/s` | $6.4\times$ / $1.5\times$ / $3.0\times$ |
| **32 台 DGX（256 GPUs）** | 稠密算力 / 对分带宽 / 归约带宽 | `80 PFLOP/s` / `6,400 GB/s` / `100 GB/s` | `512 PFLOP/s` / `57,600 GB/s` / `450 GB/s` | $6.4\times$ / **$9.0\times$** / **$4.5\times$** |

2. **Mesh vs Tree 的工作负载权衡（Slide 10）**：
   - **Mesh（环形网格）优势**：硬件与运维成本更低，对高度局部化的稠密通信（如规则张量并行、流水线）仅需 1 跳即可做到极速；
   - **Tree / All-to-All 优势**：更适合非结构化、任意点对点的稀疏通信（如 **MoE 专家并行** 中的动态 Token 路由）。如 Bill Dally 与 Jeff Dean 的经典讨论所指：在 3D Torus 上跨芯片路由专家需要多跳传输，而树形交换网络只需“1 跳上行至交换机 + 1 跳下行至目标专家”；没有放之四海而皆准的最优拓扑，一切取决于目标工作负载。
3. **TPU 拓扑演进（Slide 11）**：随着 MoE 成为主流，新一代 **TPU8i** 网络已明显向树形/全互联交换靠拢（每主板 4 芯全互联 $\times$ 每机架分组 8 板全互联 $\times$ 每 Pod 36 组全互联 = $1,152$ 芯片）；**TPU8t** 的 Scale-Out 扩展网络则采用 **Virgo** 双层无阻塞 Fat-Tree 交换网络，向上衔接配备 Apollo 光路交换机（OCS）的 **Jupiter** 汇聚层与跨数据中心全局 WAN。
4. **为什么不把所有 GPU 都接入同一个超高速 Scale-Up 域？（Slide 12）**：

![Nvidia GB200 NVL72 与 Huawei Ascend 910C CloudMatrix 384 的 Scale-Up 域代价对比](/assets/slides/lec08/slide-12.jpg)

引用 SemiAnalysis 对 **Nvidia GB200 NVL72** 与 **Huawei Ascend 910C CloudMatrix 384（CM384）** 的系统级实测对比，可以清晰看到盲目拉大 Scale-Up 域的物理与功耗代价：

| 层级 | 关键指标 | Nvidia GB200 NVL72 | Huawei CM384 (Ascend 910C) | CM384 / GB200 比值 |
| :--- | :--- | :---: | :---: | :---: |
| **芯片/封装级** | 单芯 BF16 稠密算力 | `2,500 TFLOPS` | `780 TFLOPS` | $0.3\times$ |
| **芯片/封装级** | 单芯 HBM 容量 / 带宽 | `192 GB` / `8.0 TB/s` | `128 GB` / `3.2 TB/s` | $0.7\times$ / $0.4\times$ |
| **芯片/封装级** | Scale-Up / Scale-Out 单向带宽 | `7,200 Gb/s` / `400 Gb/s` | `2,800 Gb/s` / `400 Gb/s` | $0.4\times$ / $1.0\times$ |
| **系统级** | **Scale-Up 域大小（GPUs）** | **72 卡** | **384 卡** | **$5.3\times$** |
| **系统级** | 系统总 BF16 稠密算力 | `180 PFLOPS` | `300 PFLOPS` | $1.7\times$ |
| **系统级** | 系统总 HBM 容量 / 带宽 | `13.8 TB` / `576 TB/s` | `49.2 TB` / `1,229 TB/s` | $3.6\times$ / $2.1\times$ |
| **系统级** | 总 Scale-Up / Scale-Out 单向带宽 | `518,400 Gb/s` / `28,800 Gb/s` | `1,075,200 Gb/s` / `153,600 Gb/s` | $2.1\times$ / $5.3\times$ |
| **系统级** | **整机系统功耗（All-in Power）** | **`145,000 W`** | **`599,821 W`** | **$4.1\times$** |
| **系统级** | **单位算力功耗（W / TFLOP）** | **`0.81 W/TFLOP`** | **`2.00 W/TFLOP`** | **$2.5\times$** |
| **系统级** | 单位带宽 / 容量功耗 | `251.7 W/(TB/s)` / `10.5 kW/TB` | `488.1 W/(TB/s)` / `12.2 kW/TB` | $1.9\times$ / $1.2\times$ |

强行用全光互联把 Scale-Up 域扩大 $5.3\times$ 至 384 卡（需动用 `6,912` 个 400G 光模块与 `3,168` 根光纤），虽以多芯片堆叠换取了 $1.7\times$ 系统总算力与 $3.6\times$ 内存池，却导致整机功耗暴涨 $4.1\times$、每 TFLOP 能效劣化 $2.5\times$。正因高速全互联域存在物理与成本上限，软件层必须面向多级带宽拓扑设计分层并行策略。

<div class="intuition-box">
<div class="box-label">Part 1 核心小结（Slide 13）</div>

- **新的计算基本单元**：不再是单颗 GPU，而是整个 **数据中心（The Datacenter）**；
- **多机扩展的两大理想目标**：**线性显存缩放**（可训练最大参数量随 GPU 数线性增长）与 **线性算力缩放**（有效 FLOP/s 随 GPU 数线性增长）；
- **极简通信底座**：几乎所有分布式训练策略都构建在五种基础集合通信原语与点对点 `Send/Recv` 之上。

</div>

---

## 2. 数据并行与 ZeRO/FSDP：压榨静态显存的极限与天花板（Slide 14–30）

并行化大语言模型围绕三大核心思想展开（Slide 14）：**数据并行**（朴素 DDP、ZeRO 1–3）、**模型并行**（流水线并行、张量并行、专家并行）以及 **激活并行**（序列并行、上下文并行）。我们先从最简单的数据并行出发，精确看清它能解决什么、又在哪两面墙前彻底失效。

### 2.1 朴素数据并行（DDP）与“16 字节/参数”显存危机

考虑标准批随机梯度下降（SGD）更新规则（Slide 15）：

$$\theta_{t+1} = \theta_t - \eta \sum_{i=1}^{B} \nabla f(x_i)$$

**朴素数据并行（Naïve Data Parallelism / DDP）** 将大小为 $B$ 的批数据均分给 $M$ 张 GPU，每张卡持有完整模型副本（Slide 16）并在各自的 $B/M$ 个样本上独立算梯度，随后执行一次 `All-Reduce` 同步梯度并各自更新权重：

- **算力缩放**：每张卡计算量降为 $1/M$；
- **通信开销**：每步需通过 `All-Reduce` 传输约 $2\Psi$（$\Psi$ 为模型参数量，以参数字节计），只要单卡 Batch 足够大，通信就能被计算掩盖；
- **显存缩放**：**完全没有（None）**。

在混合精度 AdamW 训练下，静态显存冗余远比直观想象严重——**每个参数需要 5 份副本、合计 16 字节**（Slide 17）：

| 静态显存项 | 精度格式 | 每参数字节数 | 归属类别 |
| :--- | :---: | :---: | :--- |
| **模型参数（Parameters）** | FP16 / BF16 | `2 Bytes` | 模型状态 |
| **梯度（Gradients）** | FP16 / BF16 | `2 Bytes` | 模型状态 |
| **主权重副本（FP32 Master Weights）** | FP32 | `4 Bytes` | **优化器状态**（共 $K=12\text{ B}$） |
| **Adam 一阶动量 $m$** | FP32（或 BF16） | `4（或 2）Bytes` | **优化器状态** |
| **Adam 二阶动量 $v$** | FP32（或 BF16） | `4（或 2）Bytes` | **优化器状态** |

仅优化器状态（$K = 12\text{ B/param}$）就吞噬了 **75%** 的静态显存。一个仅 `7.5B` 参数的模型在 DDP 下静态显存高达 $16 \times 7.5\text{B} = \mathbf{120\text{ GB}}$，直接超出单卡 80GB HBM 容量。

### 2.2 ZeRO-1 / ZeRO-2 / ZeRO-3 (FSDP)：以集合通信等价性切分一切静态状态

**ZeRO（Zero Redundancy Optimizer）** 的核心洞察是：既然数据并行组内 $N_d$ 张卡的静态状态完全重复，就将这些冗余状态切分到 $N_d$ 张卡上，并借用 $\text{All-Reduce} \equiv \text{Reduce-Scatter} + \text{All-Gather}$ 避免引入额外通信（Slide 18–27）。

![ZeRO 三阶段切分对 7.5B 模型在 64 卡下静态显存的逐级压缩](/assets/slides/lec08/slide-18.jpg)

#### （1）ZeRO Stage 1（$P_{os}$）：优化器状态切分（Slide 19–21）

- **状态分布**：每张卡保留完整 BF16 参数与梯度，但只保存 $1/N_d$ 的优化器状态，并只负责更新对应的 $1/N_d$ 参数子集。
- **四步执行流（Slide 20）**：
  1. 每张卡在局部微批上独立前反向算出完整梯度；
  2. 对梯度执行 **`Reduce-Scatter`**（通信量 $\Psi$），每张卡只收到自己负责那一段的全局归约梯度；
  3. 每张卡用局部梯度分片与局部优化器状态更新自己负责的 $1/N_d$ 参数；
  4. 对更新后的参数执行 **`All-Gather`**（通信量 $\Psi$），使所有卡重新持有最新完整参数。
- **代价与收益（Slide 21）**：总通信量 $= \Psi + \Psi = \mathbf{2\Psi}$，与朴素 DDP 的一次 `All-Reduce` 完全相等；在带宽受限的大模型体制下，ZeRO-1 是**纯粹免费的显存红利**，任何分布式训练几乎都应默认开启。

#### （2）ZeRO Stage 2（$P_{os+g}$）：梯度同步切分（Slide 22–23）

- **状态分布**：在 Stage 1 基础上连同梯度（$2\Psi$）一并切分，显存降至 $2\Psi + \frac{(2+K)\Psi}{N_d}$。
- **增量归约与即时释放**：由于数据并行仍需逐层算出完整梯度，不能在显存中同时实例化全量梯度张量。Stage 2 沿计算图逐层反向传播：某层梯度刚算完，立即将其 `Reduce` / `Reduce-Scatter` 发送给负责该层的目标 Rank；一旦该层梯度不再被反向图依赖，**立刻释放非本卡负责的梯度显存**；最后更新局部参数并 `All-Gather` 同步参数。
- **通信量**：仍为 **$2\Psi$**（忽略细粒度通信调度开销外几乎免费）。

#### （3）ZeRO Stage 3 / FSDP（$P_{os+g+p}$）：全状态切分与双流重叠（Slide 24–27）

- **状态分布**：将模型参数本身也切分为 $1/N_d$，单卡静态显存压缩至理论极限 $\frac{(4+K)\Psi}{N_d}$。
- **按需物化与即时释放（Slide 25）**：
  - **前向**：对当前 FSDP 块执行 `All-Gather` 凑齐完整参数 $\to$ 局部前向计算 $\to$ **立即释放**非本卡权重分片；
  - **反向**：再次 `All-Gather` 凑齐该块完整参数 $\to$ 局部反向计算激活梯度与权重梯度 $\to$ `Reduce-Scatter` 归约切分梯度 $\to$ **立即释放**完整权重；
  - **更新**：各自在 $1/N_d$ 本地切片上完成优化器更新。
- **通信量与双流异步重叠（Slide 26–27）**：共包含 **2 次 `All-Gather` + 1 次 `Reduce-Scatter`**，总通信量为 **$3\Psi$**（仅为 DDP 的 $1.5\times$）。如图（PyTorch FSDP 论文 `arXiv:2304.11277`，三层网络 $(W_1 W_0 + W_2 W_0)x = y$），通过独立的 **计算流（Comp. Stream）** 与 **通信流（Comm. Stream）** 异步协同——计算 `FWD0` 时提前预取 `AG1`、计算 `FWD1` 时预取 `AG2`，反向算完 `BWD2` 立即异步发起 `RS2` 并预取 `AG1`——可将绝大部分通信耗时掩盖在矩阵乘之后。

![PyTorch FSDP 双流异步重叠执行时间线](/assets/slides/lec08/slide-26.jpg)

| 阶段 | 切分对象 | 单卡静态显存公式（默认 $K=12$） | 7.5B 模型 @ $N_d=64$ 单卡显存 | 每步通信原语 | 通信总量（参数元素倍数） |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **朴素 DDP** | 无 | $(4 + K)\Psi = 16\Psi$ | `120.0 GB` | $1 \times \text{All-Reduce}$ | $2\Psi$ |
| **ZeRO Stage 1** | 优化器状态 | $\left(4 + \frac{K}{N_d}\right)\Psi$ | `31.4 GB` | $1 \times \text{RS} + 1 \times \text{AG}$ | **$2\Psi$**（免费） |
| **ZeRO Stage 2** | 优化器 + 梯度 | $\left(2 + \frac{2+K}{N_d}\right)\Psi$ | `16.6 GB` | 逐层 $\text{RS} + 1 \times \text{AG}$ | **$2\Psi$**（近似免费） |
| **ZeRO Stage 3 / FSDP** | 优化器 + 梯度 + 参数 | $\frac{4+K}{N_d}\Psi$ | **`1.9 GB`** | 逐层 $2 \times \text{AG} + 1 \times \text{RS}$ | **$3\Psi$**（$1.5\times$ DDP） |

### 2.3 实战测算与交互实验：8×A100 80GB 究竟能装多大模型？

在现代纯 BF16 训练（配合 Kahan 求和消除低精度累加误差，Slide 28）中，若除 `4 Bytes` 的 FP32 主权重外，参数（`2 B`）、梯度（`2 B`）以及 Adam 一二阶动量（`2 B + 2 B`）均采用 BF16，则总静态显存降至 **$12\text{ B/param}$**（其中优化器状态 $K = 4 + 2 + 2 = 8\text{ B/param}$）。在单机 **8×A100 80GB**（每卡 80GB，暂不计激活值）上，四档策略的最大参数容量逐级跃迁如下：

| 策略 | 单卡每参数静态字节公式（$N_d = 8, K = 8$） | 单卡每参数字节数 | 8×A100 80GB 理论最大参数量 |
| :--- | :--- | :---: | :---: |
| **Baseline (DDP)** | $2(\text{param}) + 2(\text{grad}) + 8(\text{state})$ | `12.00 B/param` | $80 / 12 \approx \mathbf{6.66\text{ B}}$ |
| **ZeRO Stage 1** | $2(\text{param}) + 2(\text{grad}) + \frac{8(\text{state})}{8}$ | `5.00 B/param` | $80 / 5 = \mathbf{16.00\text{ B}}$ |
| **ZeRO Stage 2** | $2(\text{param}) + \frac{2(\text{grad}) + 8(\text{state})}{8}$ | `3.25 B/param` | $80 / 3.25 \approx \mathbf{24.62\text{ B}}$ |
| **ZeRO Stage 3** | $\frac{12}{8}$ | `1.50 B/param` | $80 / 1.5 \approx \mathbf{53.33\text{ B}}$ |

下面通过交互账本（按标准生产混合精度 `16 B/param` 口径）实时调节参数量 $\Psi$ 与数据并行度 $N_d$，观察静态显存的相变边界：

<div data-widget="cs336-parallel-mem"></div>

<div class="intuition-box">
<div class="box-label">动手实验：观察 ZeRO 三阶段的显存收益与下界瓶颈</div>

1. **验证 80GB HBM 撞墙点**：保持 $N_d = 8$ 卡，将参数量 $\Psi$ 拖动至 `7 B`——DDP 需 `112.0 GB` 直接 OOM，而开启免费的 ZeRO-1 立即可压至 `38.5 GB` 装入单机；
2. **观察 ZeRO-1/2 的渐近下界**：将参数量拉到 `40 B`，再把数据并行度 $N_d$ 从 `8 卡` 一直拉升到 `64 卡`——你会发现即便扩到 64 卡，ZeRO-1 仍死死卡在 `167.5 GB`（无法突破 $4\Psi = 160\text{ GB}$ 下界），ZeRO-2 仍卡在 `88.8 GB`（无法突破 $2\Psi = 80\text{ GB}$ 下界）；唯有 ZeRO-3 随 $N_d$ 线性降至 `10.0 GB`；
3. **思考静态之外的隐形杀手**：当上表显示的静态显存只剩 `10.0 GB` 时，模型真的安全了吗？答案在下一节的“两堵高墙”中。

</div>

### 2.4 纯数据并行的两堵不可逾越的高墙

即便启用 ZeRO-3 / FSDP，纯数据并行在超大规模集群下仍会撞上两堵刚性高墙（Slide 29–30）：

![批大小临界点与纯 ZeRO-3 在千卡规模下的算力利用率崩塌](/assets/slides/lec08/slide-30.jpg)

1. **高墙一：批大小缩放天花板（Critical Batch Size Wall，Slide 29）**
   - 数据并行要求 **并行卡数必须严格小于全局批大小**（$N_d < B$），且当 $N_d$ 逼近 $B$ 时每张卡分到的局部样本极少，计算时间远短于通信时间；
   - 根据 McCandlish et al. 的 **梯度噪声尺度（Gradient Noise Scale, $\mathcal{B}$）** 曲线：在 $B \ll \mathcal{B}$ 区间处于 **Perfect Scaling**（算力与收敛速度线性扩展），但一旦 $B > \mathcal{B}$ 便落入 **Ineffective Scaling**（无效缩放区）——盲目堆大 Batch Size 对降低验证损失的边际收益趋近于零，纯粹浪费算力。
2. **高墙二：激活显存墙与跨机参数搬运雪崩（Slide 30）**
   - ZeRO-1/2 无法随 GPU 数量线性扩展最大模型参数量；
   - **ZeRO-3 虽然切分了静态权重，但完全不减少一字节的激活值显存**；
   - 当集群扩至数千卡且全局 Batch Size 被临界点锁死时，单卡局部微批 $b_{\text{local}}$ 极小，但纯 ZeRO-3 每步仍须跨慢速网络搬运 $3\Psi$ 全量权重。Megatron-LM 在 175B 与 530B 模型从 `768` 卡扩至 `2000+` 卡的实测证明：纯 **ZeRO-3** 单卡算力从 $\sim 140\text{ TFLOP/s}$ 暴跌至不足 `50 TFLOP/s`，而结合模型并行的 **3D 并行（PTD-P）** 全程稳居 `150–170 TFLOP/s`。

<div class="intuition-box">
<div class="box-label">第一性原理反转：模型并行 vs ZeRO-3 的通信对象切换（Slide 31）</div>

- **ZeRO-3 / FSDP**：在卡间切分静态权重，但在计算时 **通信模型参数**（通信量 $\propto \Psi$，与 Batch Size 无关）；
- **模型并行（Model Parallelism）**：同样把权重切分并永久驻留在不同卡上，但在计算时 **通信层间或矩阵边界的激活值**（通信量 $\propto b \cdot s \cdot h$，与总参数量 $\Psi$ 解耦）。

当模型极大（$\Psi$ 巨大）而单卡分摊微批极小（$b$ 很小）时，反复跨机搬运权重是灾难，**固定权重、搬运激活** 才是唯一出路。按切分轴向，模型并行分为三大范式：**沿深度切分（流水线并行 PP）**、**沿宽度切分（张量并行 TP + 序列并行 SP）** 与 **按路由切分（专家并行 EP）**。

</div>

---

## 3. 流水线并行（PP）：按深度切分与气泡消除演进（Slide 31–38）

### 3.1 从朴素逐层执行到 GPipe 微批流水线

最直接的模型切分是将模型的 $L$ 层沿 **深度（Depth）** 划分为 $p = n_{\text{stages}}$ 个连续阶段（Stage $0, 1, \dots, p-1$），分别放到 $p$ 组设备上（Slide 32）：

- **朴素逐层并行（$m = 1$，Slide 33）**：同一时刻全集群只有 1 个 Stage 在工作，其余 $p-1$ 个 Stage 干等前向传到底再等反向传回。每张卡利用率仅为 $1/p$，气泡占比高达 $\frac{p-1}{p}$（当 $p=8$ 时浪费 **87.5%** 算力）。
- **GPipe 微批流水线（All-Forward-All-Backward, AFAB，Slide 34）**：将一个全局 Batch 拆为 $m = n_{\text{micro}}$ 个微批（Micro-batches）。Stage 0 算完微批 0 的前向 $F_{0,0}$ 后立刻发给 Stage 1，自己紧接着算微批 1 的前向 $F_{0,1}$，待全部 $m$ 个微批前向结束后统一转入反向。

![GPipe 流水线并行微批调度与气泡时间示意图](/assets/slides/lec08/slide-34.jpg)

<div class="formula-card">
<div class="box-label">补全推导 · GPipe 气泡时间占比与 Slide 34 口径的精确换算</div>

设共 $p = n_{\text{stages}}$ 个阶段、$m = n_{\text{micro}}$ 个微批；每个微批在单个 Stage 上的前向耗时为 $t_F$、反向耗时为 $t_B$（通常反向含激活梯度与权重梯度两次矩阵乘，故 $t_B \approx 2 t_F$）。观察任意一个 Stage（例如最直观的 Stage 0）：

1. **有效计算耗时**：执行 $m$ 次前向与 $m$ 次反向，
   $$T_{\text{comp}} = m(t_F + t_B)$$
2. **流水线填充与排空导致的总气泡耗时**：
   - 最后一个微批 $m-1$ 离开 Stage 0 后，还需顺次经过后续 $p-1$ 个 Stage 的前向（耗时 $(p-1)t_F$）与这 $p-1$ 个 Stage 的反向（耗时 $(p-1)t_B$），梯度才回到 Stage 0 启动反向；
   - 因此单个步长内每个 Stage 的总闲置气泡耗时恒为：
     $$T_{\text{bubble}} = (p - 1)(t_F + t_B)$$
3. **两种常见气泡指标的精确换算**：
   - **气泡与有效计算时间之比（Slide 34 讲义公式）**：
     $$\frac{T_{\text{bubble}}}{T_{\text{comp}}} = \frac{(p - 1)(t_F + t_B)}{m(t_F + t_B)} = \mathbf{\frac{p - 1}{m}} = \frac{n_{\text{stages}} - 1}{n_{\text{micro}}}$$
   - **气泡占单步总耗时比例（Fraction of Total Time）**：
     $$f_{\text{GPipe}} = \frac{T_{\text{bubble}}}{T_{\text{comp}} + T_{\text{bubble}}} = \mathbf{\frac{p - 1}{m + p - 1}}$$

**GPipe 的显存死锁**：要把气泡压低到 $10\%$ 以下，需要 $m \ge 9(p-1)$（工程上常取 $m \ge 4p$）；但在 GPipe 的 AFAB 调度下，Stage 0 必须把全部 **$m$ 个微批的激活值** 全部囤在显存里，直到所有前向结束才开始反向释放。增大 $m$ 压气泡与显存容量之间形成尖锐矛盾。

</div>

**为什么尽管有气泡、工业界依然重度依赖流水线并行？（Slide 35–36）**
1. **线性削减静态显存**：参数与优化器状态按 $1/p$ 均摊至各 Stage；
2. **极度优雅的跨机通信特性**：相邻 Stage 间只需传输单层边界的激活张量（前向 $bsh$、反向 $bsh$，仅 **点对点 P2P `Send/Recv`**，无需全集群集合同步），因此极度适合部署在带宽较慢的 **跨节点（Inter-node）** 网络上。
3. **对 Batch Size 的强敏感性（Slide 36 实测）**：在 `PP = 1, 2, 4, 8` 扩展曲线上，当 `Batch size = 128` 时单卡算力仅从 $\sim 175$ 缓降至 $\sim 160\text{ TFLOP/s}$；而 `Batch size = 8` 时因 $m$ 过小气泡膨胀，`PP = 8` 下单卡算力暴跌至不足 `90 TFLOP/s`（接近腰斩）。

### 3.2 调度算法演进：1F1B、交错 1F1B（VPP）与 Zero-Bubble

为同时击破 GPipe 的 **激活显存死锁** 与 **气泡损耗**，流水线调度经历了三代关键演进（Slide 37–38）：

![1F1B 与交错 1F1B 虚拟流水线调度对比](/assets/slides/lec08/slide-37.jpg)

#### （1）标准 1F1B（One-Forward-One-Backward）：彻底解耦显存与微批数 $m$

1F1B 让最早抵达末级 Stage 的微批 **立即启动反向传播** 并尽早释放其激活显存，全过程分为 **Warm-up（预热） $\to$ Steady State（1 前向 + 1 反向稳态） $\to$ Cooldown（排空）** 三阶段：

```text
时间槽 ──▶   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18
Stage 0:    F1  F2  F3  F4  B1  F5  B2  F6  B3  [ ] [ ] [ ] B4  [ ] B5  [ ] B6
Stage 1:    [ ] F1  F2  F3  F4  B1  F5  B2  F6  B3  [ ] B4  [ ] B5  [ ] B6  [ ]
Stage 2:    [ ] [ ] F1  F2  F3  F4  B1  F5  B2  F6  B3  B4  B5  B6  [ ] [ ] [ ]
Stage 3:    [ ] [ ] [ ] F1  B1  F2  B2  F3  B3  F4  B4  F5  B5  F6  B6  [ ] [ ]
            |◄─ Warm-up ─►|◄───── Steady State (1F1B) ────►|◄── Cooldown ──►|
```

- **气泡占比不变**：仍为 $f_{\text{1F1B}} = \frac{p - 1}{m + p - 1}$；
- **峰值在飞微批数与 $m$ 彻底解耦**：Stage $i$ 在进入稳态前最多堆积 $p - i$ 个微批的前向激活（最重负载的 **Stage 0 最多仅存 $p$ 份微批激活**）。无论为了压低气泡把 $m$ 放大到 64 还是 256，单卡峰值激活显存恒定锁死在 $p$ 份，彻底打破 GPipe 死锁。

#### （2）交错 1F1B（Interleaved 1F1B / Virtual Pipeline Parallelism, VPP，Slide 37）

- **用带宽换利用率**：将每个物理设备不再只分配 1 段连续层，而是分配 **$v$ 个不连续的模型块（Virtual Stages）**，全模型共 $v \cdot p$ 块，每块仅含 $L / (vp)$ 层（例如 Device 1 负责块 1 与块 5）。
- **气泡率精确缩减至 $1/v$**：单个模型块的前反向耗时缩为 $t_F / v$ 与 $t_B / v$，总气泡耗时缩为 $(p-1)\frac{t_F + t_B}{v}$，从而：
  $$\frac{T_{\text{bubble}}}{T_{\text{comp}}} = \frac{p - 1}{v \cdot m}, \qquad f_{\text{Interleaved}} = \mathbf{\frac{p - 1}{v \cdot m + p - 1}}$$
- **通信与显存代价**：每个微批要在 $p$ 台设备的逻辑环上多绕行 $v$ 圈，**跨阶段 P2P 通信量放大 $v\times$**；在飞激活峰值微增至约 $(1 + \frac{p-1}{vp}) p$ 同阶（仍与 $m$ 解耦）。

#### （3）Zero-Bubble 流水线（ZB-H1 / ZB-H2，Qi et al., 2024，Slide 38）

![Zero-Bubble 流水线拆分激活梯度 B 与权重梯度 W 填满气泡](/assets/slides/lec08/slide-38.jpg)

传统 1F1B 将反向传播视作黑盒整块，而 Zero-Bubble 将线性层 $z = W x$ 的反向拆解为两个独立子任务：
1. **激活梯度反向传播 $B$**：$\nabla_x L = W^\top \nabla_z L$，处于层间串行依赖链上，必须第一时间算完并传回上一 Stage；
2. **权重梯度计算 $W$**：$\nabla_W L = \nabla_z L \cdot x^\top$，仅写入本卡局部梯度缓冲区，**完全无跨 Stage 依赖，可延迟到任意空闲时隙执行**！

借助自由调度的绿色 $W$ 块去填补尾部 Cooldown 与头部空隙，**ZB-H1** 在维持与 1F1B 相同显存上限下大幅压缩气泡，而 **ZB-H2** 在允许约 $2p$ 份在飞激活缓存（延迟算 $W$ 需多留存部分输入 $x$）与微调优化器同步策略下，可将气泡率压至接近 **0%**。

| 流水线调度范式 | 气泡 / 计算比 | 气泡占总步时间 $f_{\text{bubble}}$ | Stage 0 在飞微批激活峰值 | P2P 跨阶段通信量 |
| :--- | :---: | :---: | :---: | :---: |
| **朴素逐层（$m=1$）** | $p - 1$ | $\frac{p - 1}{p}$ | $1$ | $1\times$ |
| **GPipe（AFAB）** | $\frac{p - 1}{m}$ | $\frac{p - 1}{m + p - 1}$ | **$m$（随微批数线性爆炸）** | $1\times$ |
| **标准 1F1B** | $\frac{p - 1}{m}$ | $\frac{p - 1}{m + p - 1}$ | **$p$（与 $m$ 完全解耦）** | $1\times$ |
| **交错 1F1B（$v$ 虚拟段）** | $\frac{p - 1}{v \cdot m}$ | **$\frac{p - 1}{v \cdot m + p - 1}$** | $\approx p$（略大于标准 1F1B） | **$v\times$** |
| **Zero-Bubble（ZB-H2）** | $\approx 0$ | **$\approx 0$** | $\approx 2p$（延迟 $W$ 需缓存 $x$） | $1\times$ |

---

## 4. 张量并行（TP）与序列并行（SP）：按宽度切分与激活显存线性化（Slide 39–49）

### 4.1 Megatron-LM 列并行 + 行并行矩阵拆解与共轭算子证明

流水线并行沿 **深度** 切分，但不可避免地受制于批大小与微批流水气泡；**张量并行（Tensor Parallelism, TP）** 则基于分块矩阵乘法恒等式，沿 **宽度（隐藏维度 $h$）** 切分单个权重矩阵（Slide 39–41）：

![Megatron-LM MLP 列切分与行切分及共轭算子 f 和 g](/assets/slides/lec08/slide-40.jpg)

![Transformer 块中 MLP 与 Self-Attention 的列并行与行并行对称结构](/assets/slides/lec08/slide-41.jpg)

设张量并行度为 $t = n_{\text{devices}}$，输入激活 $X \in \mathbb{R}^{(b \cdot s) \times h}$：

1. **MLP 块（$Y = \text{GeLU}(XA)$，$Z = \text{Dropout}(YB)$，$A \in \mathbb{R}^{h \times 4h}, B \in \mathbb{R}^{4h \times h}$）**：
   - **第一层 ColumnParallel（按列切分 $A$）**：将 $A = [A_1, A_2, \dots, A_t]$ 均分到 $t$ 张卡，每卡持有 $A_i \in \mathbb{R}^{h \times \frac{4h}{t}}$。输入 $X$ 经前向算子 $f$（恒等映射）复制到所有卡，各卡独立算 $Y_i = \text{GeLU}(XA_i)$。因 $\text{GeLU}$ 为逐元素非线性函数，满足 $\text{GeLU}([XA_1, \dots, XA_t]) = [\text{GeLU}(XA_1), \dots, \text{GeLU}(XA_t)]$，**层间零通信**；
   - **第二层 RowParallel（按行切分 $B$）**：将 $B = \begin{bmatrix} B_1 \\ \vdots \\ B_t \end{bmatrix}$ 均分，每卡持有 $B_i \in \mathbb{R}^{\frac{4h}{t} \times h}$。各卡计算局部矩阵乘 $Z_i = Y_i B_i \in \mathbb{R}^{(b \cdot s) \times h}$，最后经算子 $g$ 执行一次 **`All-Reduce`** 汇总得完整输出 $Z = \sum_{i=1}^t Z_i$。
2. **Self-Attention 块**：与 MLP 完全同构，按注意力头数 $a$ 切分（要求 $a$ 及 GQA 的 KV 头数能被 $t$ 整除，或复制 KV 头）：
   - $W_Q, W_K, W_V$ 采用 **ColumnParallel**，每卡独立完成 $a/t$ 个头的 $QK^\top$、Softmax 与乘以 $V$，得到局部输出 $Y_i \in \mathbb{R}^{(b \cdot s) \times \frac{h}{t}}$；
   - 输出投影 $W_O$ 采用 **RowParallel**，各卡算出部分和后通过算子 $g$ 执行一次 **`All-Reduce`** 汇总；
   - **复制层（Replicated）**：LayerNorm / RMSNorm、残差连接、Dropout 与 MoE Router 在开启序列并行前均在各卡上完整复制。

<div class="formula-card">
<div class="box-label">补全推导 · 共轭算子 $f, g$ 的反向链式法则证明与单层通信量公式（Slide 40, 43）</div>

1. **前反向算子共轭性证明**：
   - **入口算子 $f$**：前向把同一输入 $X$ 分叉（Fan-out）送往 $t$ 张卡，每卡产出 $U_i = X A_i$，即前向为 **Identity**。由多元微积分链式法则，损失 $L$ 对共享输入 $X$ 的总梯度等于全部 $t$ 条分支回传梯度之和：
     $$\frac{\partial L}{\partial X} = \sum_{i=1}^{t} \frac{\partial L}{\partial U_i} A_i^\top$$
     其中第 $i$ 项仅在 Rank $i$ 本地算出，因此 **$f$ 的反向传播必须执行一次 `All-Reduce`**；
   - **出口算子 $g$**：前向执行求和 $Z = \sum_{i=1}^{t} Z_i$（即 **`All-Reduce`**）。由于上游已将完整 $\frac{\partial L}{\partial Z}$ 同步至所有卡，且 $\frac{\partial Z}{\partial Z_i} = I$，每张卡本地直接有 $\frac{\partial L}{\partial Z_i} = \frac{\partial L}{\partial Z}$，无需通信，故 **$g$ 的反向传播为 Identity**。
2. **单层 Transformer 的 TP 通信量精确核算**：
   - 每个 Transformer 层（1 个 Attention + 1 个 MLP）包含 **前向 2 次 `All-Reduce`**（Attention 与 MLP 出口的 $g$）+ **反向 2 次 `All-Reduce`**（MLP 与 Attention 入口的 $f$），共 **4 次 `All-Reduce`**；
   - 每次 `All-Reduce` 的张量元素数为 $b s h$，代入第 1.3 节 Ring 下界系数 $2 \frac{t-1}{t}$，单层通信总元素数为：
     $$\text{Comm}_{\text{TP, elems/layer}} = 4 \times 2 \frac{t - 1}{t} b s h = \mathbf{8 b s h \left(\frac{t - 1}{t}\right)}$$
   - 在 BF16（每元素 `2 Bytes`）下，每张卡每层必须完成的阻塞集合通信字节数为 **$16 b s h \frac{t-1}{t}\text{ Bytes}$**。

</div>

### 4.2 为什么 TP 必须锁死在节点内？（Slide 42–43）

![3B 模型跨节点扩展 TP 导致吞吐断崖式下跌实测](/assets/slides/lec08/slide-42.jpg)

将 TP 与 PP 进行定量对照（Slide 42–43）：

- **TP 优势**：**无流水线气泡**；**不依赖大 Batch Size**（极小 Batch 也能满载）；模型代码改造轻量（线性层套壳包装即可）；
- **TP 致命短板**：每经过 **1 层** 就必须执行 **4 次阻塞主路径的 `All-Reduce`**（80 层模型整步高达 `320` 次全局阻塞同步），每层传输 $8bsh\frac{t-1}{t}$ 元素；反观 PP 跨多个层组成的 Stage 边界才传 1 次点对点 $bsh$ 激活。
- **3B 模型实测跨节点断崖（Slide 42）**：
  - `TP 2 → 4`（单机 NVLink 内）：单卡吞吐下降 `-10.8%`；
  - `TP 4 → 8`（单机 NVLink 内）：再降 `-12.2%`，仍在可接受区间；
  - `TP 8 → 16`（**一旦跨出节点撞上 InfiniBand**）：单卡吞吐断崖式暴跌 **`-42.7%`**；
  - `TP 16 → 32`：继续暴跌 **`-65.6%`**。

**铁律**：只要拥有低延迟、高带宽 Scale-Up 互联，就优先用 TP；但除非使用 GB200 NVL72 等超大 Scale-Up 域，在传统 8 卡节点上 **TP 严格封顶于 $t \le 8$**。

### 4.3 动态激活显存账本与每层 $sbh(34 + 5\frac{as}{h})$ 精确推导

前面聚焦的都是权重、梯度与优化器等静态显存，但在真实训练中（PyTorch Memory Profiler 曲线，Slide 44），每次前反向迭代都会隆起巨大的动态 **激活值（Activation）** 山峰。NVIDIA Megatron-LM 团队 Korthikanti et al. (2022) 对 22B、175B、530B、1T 模型的剖析显示（Slide 45）：即便标准 TP + PP 已把静态显存压到 40GB 左右，未优化的激活显存仍高达 **60–130 GB**，导致全系列模型轻松冲破 80GB HBM 红线（1T 模型逼近 170GB）。

![Korthikanti et al. 2022：22B 至 1T 模型的激活显存突破 80GB 显存红线](/assets/slides/lec08/slide-45.jpg)

<div class="formula-card">
<div class="box-label">补全推导 · 每层 Transformer 激活显存 $sbh\left(34 + 5\frac{as}{h}\right)$ 逐项拆解（Slide 46–47）</div>

符号定义：$a$ 为注意力头数，$b$ 为微批大小，$h$ 为隐藏层维数，$s$ 为序列长度，$t$ 为张量并行度；假设激活按 **BF16（2 Bytes）** 存储、Dropout 二值掩码按 **1 Byte** 存储（Korthikanti et al., 2022 标准口径）。反向计算线性层权重梯度 $\nabla_W L = \nabla_Y L \cdot X^\top$ 时必须保存该层输入 $X$：

1. **Self-Attention 子块**：
   - $Q, K, V$ 投影共享的输入激活：$2 s b h$；
   - 计算 $Q K^\top$ 需保存 $Q$ 与 $K$（各 $2 s b h$）：$4 s b h$；
   - Softmax 输入（注意力得分矩阵 $[b, a, s, s]$）：$2 a b s^2$；
   - Attention Dropout 的输入（Softmax 输出）与二值 mask：$2 a b s^2 + a b s^2 = 3 a b s^2$；
   - 与 $V$ 相乘需保存 $V$：$2 s b h$；
   - 输出投影 $W_O$ 的输入：$2 s b h$；
   - 残差前 Attention Dropout 的 mask：$1 s b h$；
   - **Attention 合计**：$11 s b h + 5 a b s^2$。
2. **MLP 子块（假设中间维为 $4h$）**：
   - 第一层升维投影 $A$ 的输入：$2 s b h$；
   - GeLU 的输入（尺寸 $[b, s, 4h]$）：$8 s b h$；
   - 第二层降维投影 $B$ 的输入（尺寸 $[b, s, 4h]$）：$8 s b h$；
   - 残差前 MLP Dropout 的 mask：$1 s b h$；
   - **MLP 合计**：$19 s b h$。
3. **两个 LayerNorm 输入**（Pre-Attn 与 Pre-MLP 各 $2 s b h$）：$4 s b h$。
4. **单层总激活显存（无并行，Slide 46）**：
   $$M_{\text{act, base}} = (11 + 19 + 4) s b h + 5 a b s^2 = \mathbf{s b h \left(34 + 5\frac{a s}{h}\right)\text{ Bytes}}$$
5. **开启标准张量并行（并行度 $t$，Slide 47）**：
   - 注意力与 MLP 内部的宽矩阵与头维度激活（$4 + 2 + 2 + 8 + 8 = 24 sbh$ 以及 $5 a b s^2$）全部按 $1/t$ 缩减；
   - 但 **非 TP 区域** 的激活在每张卡上仍完全重复保存：**2 个 LayerNorm 输入（$4 sbh$）+ 2 个残差 Dropout（$2 sbh$）+ Attention 与 MLP 入口输入（$4 sbh$）= $10 sbh$**！因此：
     $$M_{\text{act, TP}} = \mathbf{s b h \left(10 + \frac{24}{t} + 5\frac{a s}{h t}\right)\text{ Bytes}}$$

</div>

### 4.4 序列并行（SP）与选择性激活重计算（SAR）：零额外通信实现完全 $1/t$ 缩放

观察上面顽固残留的 **$10 sbh$**：LayerNorm、Dropout 与残差加法虽然在隐藏维 $h$ 上跨特征耦合，但在 **序列长度维 $s$ 上彼此完全独立（Pointwise over sequence）**！

**序列并行（Sequence Parallelism, SP，Slide 48）** 在这些非 TP 区域把激活张量沿序列轴切分到 $t$ 张卡上（每卡形状为 $[b, s/t, h]$），并用 **`All-Gather`（$g$）+ `Reduce-Scatter`（$\bar{g}$）** 替换掉原本标准 TP 的 **`Identity`（$f$）+ `All-Reduce`（$g$）**：

![TP 与 SP 结合的 Transformer 块：以 All-Gather 与 Reduce-Scatter 替换 All-Reduce](/assets/slides/lec08/slide-48.jpg)

```text
【标准 TP（每子块 1 次 All-Reduce，非 TP 区 $10 sbh$ 激活冗余 $t$ 倍）】
输入 X [b,s,h] ──► LayerNorm ──(f: Identity)──► ColParallel ──► RowParallel ──(g: All-Reduce)──► Dropout+Res [b,s,h]
  (反向)        ◄──           ◄──(f': All-Reduce)──          ◄──           ◄──(g': Identity)──

【TP + SP（通信总字节完全守恒，非 TP 区激活降至 $1/t$）】
输入 X_i [b,s/t,h] ─► LayerNorm ─(g: All-Gather)─► ColParallel ─► RowParallel ─(ḡ: Reduce-Scatter)─► Dropout+Res [b,s/t,h]
  (反向)           ◄─          ◄─(g': Reduce-Scatter)─         ◄─           ◄─(ḡ': All-Gather)────
```

- **通信总量严格守恒**：前向 `All-Gather`（$\frac{t-1}{t}bsh$）+ `Reduce-Scatter`（$\frac{t-1}{t}bsh$）$= 2\frac{t-1}{t}bsh$；反向互换后同样为 $2\frac{t-1}{t}bsh$——与标准 TP 的单次 `All-Reduce` **一字不差，零额外通信代价**；
- **叠加选择性激活重计算（SAR / FlashAttention）**：丢弃随序列平方爆炸但计算极廉价的注意力分数中间项 $5\frac{as}{ht}$，反向现场重算，最终获得 **严格 $1/t$ 线性缩放** 的每层激活显存（Slide 49）：

| 并行与激活优化组合 | 每层 Transformer 单卡激活显存（Bytes） | 缩放性质 |
| :--- | :---: | :--- |
| **无并行（Baseline）** | $s b h \left(34 + 5\frac{a s}{h}\right)$ | 随 $s^2$ 二次方爆炸 |
| **仅张量并行（TP）** | $s b h \left(10 + \frac{24}{t} + 5\frac{a s}{h t}\right)$ | 残留 $10 sbh$ 常数下界 + 注意力二次项 |
| **张量并行 + 序列并行（TP + SP）** | $s b h \left(\frac{34}{t} + 5\frac{a s}{h t}\right)$ | 消除常数冗余，仍含注意力二次项 |
| **张量并行 + 选择性重计算（TP + SAR）** | $s b h \left(10 + \frac{24}{t}\right)$ | 消除二次项，仍受限于 $10 sbh$ |
| **TP + SP + 选择性重计算 / FlashAttention** | **$s b h \left(\frac{34}{t}\right)$** | **完全按 $1/t$ 严格线性缩放** |

下面给出 TP 与 TP+SP 核心自定义 `torch.autograd.Function` 通信算子的 PyTorch 实现骨架：

```python
import torch
import torch.distributed as dist

class _CopyToModelParallelRegion(torch.autograd.Function):
    """标准 TP 入口算子 f：前向 Identity，反向 All-Reduce。"""
    @staticmethod
    def forward(ctx, x, tp_group):
        ctx.tp_group = tp_group
        return x

    @staticmethod
    def backward(ctx, grad_output):
        dist.all_reduce(grad_output, op=dist.ReduceOp.SUM, group=ctx.tp_group)
        return grad_output, None

class _ReduceFromModelParallelRegion(torch.autograd.Function):
    """标准 TP 出口算子 g：前向 All-Reduce，反向 Identity。"""
    @staticmethod
    def forward(ctx, x, tp_group):
        dist.all_reduce(x, op=dist.ReduceOp.SUM, group=ctx.tp_group)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None

class _GatherFromSequenceParallelRegion(torch.autograd.Function):
    """TP+SP 入口算子 g：前向沿序列维 All-Gather，反向 Reduce-Scatter。"""
    @staticmethod
    def forward(ctx, x_shard, tp_group):
        ctx.tp_group = tp_group
        t = dist.get_world_size(tp_group)
        shards = [torch.empty_like(x_shard) for _ in range(t)]
        dist.all_gather(shards, x_shard.contiguous(), group=tp_group)
        return torch.cat(shards, dim=1)  # [b, s/t, h] -> [b, s, h]

    @staticmethod
    def backward(ctx, grad_full):
        t = dist.get_world_size(ctx.tp_group)
        chunks = [c.contiguous() for c in grad_full.chunk(t, dim=1)]
        grad_shard = torch.empty_like(chunks[0])
        dist.reduce_scatter(grad_shard, chunks, group=ctx.tp_group)
        return grad_shard, None

class _ReduceScatterToSequenceParallelRegion(torch.autograd.Function):
    """TP+SP 出口算子 g_bar：前向 Reduce-Scatter 切回序列维，反向 All-Gather。"""
    @staticmethod
    def forward(ctx, x_full, tp_group):
        ctx.tp_group = tp_group
        t = dist.get_world_size(tp_group)
        chunks = [c.contiguous() for c in x_full.chunk(t, dim=1)]
        out_shard = torch.empty_like(chunks[0])
        dist.reduce_scatter(out_shard, chunks, group=tp_group)
        return out_shard  # [b, s, h] -> [b, s/t, h]

    @staticmethod
    def backward(ctx, grad_shard):
        t = dist.get_world_size(ctx.tp_group)
        shards = [torch.empty_like(grad_shard) for _ in range(t)]
        dist.all_gather(shards, grad_shard.contiguous(), group=ctx.tp_group)
        return torch.cat(shards, dim=1), None
```

---

## 5. 专家并行（EP）、上下文并行（CP）与六大并行原语总览（Slide 50–55）

### 5.1 专家并行（EP）与 MoE Parallel Folding

对于混合专家模型（MoE），每层 FFN 包含 $E$ 个稀疏专家子网络。**专家并行（Expert Parallelism, EP，Slide 50）** 不去切碎单个专家的权重矩阵，而是将不同专家 $\text{FFN}_1, \dots, \text{FFN}_E$ 分配到不同设备上：门控路由器算出目标专家后，经 **`All-to-All Dispatch`** 把各 Token 的激活向量路由至对应专家所在卡计算，算完再经 **`All-to-All Combine`** 按原位置汇回。

![MoE 专家并行与跨卡 All-to-All 路由机制](/assets/slides/lec08/slide-50.jpg)

**为什么 MoE 层应优先使用 EP 而非 TP？（Slide 51，Megatron Core Guideline 4）**

| EP 相对 TP 的四大工程优势 | 底层硬件与系统原因 |
| :--- | :--- |
| **更高的 GEMM 矩阵效率** | 不沿隐藏维切碎专家权重，保留更大的局部矩阵尺寸，维持高 Tensor Core 算术强度与占用率 |
| **更低的通信开销** | 对稀疏激活的 MoE 层，Token 路由的 `All-to-All` 通信量低于 TP 的全层 `All-Reduce` |
| **更简洁的计算图** | `All-to-All` 与专家计算边界清晰，更易做异步流水线通信—计算重叠 |
| **消除局部 Token 重排** | 当 `EP = num_experts`（每卡恰放 1 个专家）时，无需在单卡本地对 Token 做二次分组重排（Token permutation） |

典型实证：在 Mixtral 8x7B 上，**`EP8 × TP1` 吞吐显著优于 `EP4 × TP2`**。

**EP 组合复杂性与并行折叠（MoE Parallel Folding，Slide 52–53）**：

![Megatron Core MoE Parallel Folding：解耦 Attention 与 MoE 的并行网格](/assets/slides/lec08/slide-53.jpg)

- **组合制约（Slide 52）**：虽然 EP 可与 DP/TP/PP 组合，但常规实现下 DP 往往与 EP 切分共享设备副本域（常见约束 $EP \le DP$），且同时拉高 TP 与 EP 会将每个专家分到的矩阵宽与 Token 数切得过碎，导致 DP 与 TP/EP 不良交互、利用率下滑。
- **核心矛盾与解耦方案（Slide 53）**：MoE 只替换了 MLP 而非 Attention——**Attention 层渴望高 TP / CP**（无法用 EP），而 **MoE MLP 层渴望高 EP、低 TP**（常设 `ETP = 1`）。Megatron Core 引入 **MoE Parallel Folding**，把网络两类模块解耦到两套独立进程组网格：
  $$\text{Attention 网格} = \text{TP} \times \text{CP} \times \text{DP} \times \text{PP}, \qquad \text{MoE 网格} = \text{ETP} \times \text{EP} \times \text{EDP} \times \text{PP}$$
  其中 ETP、EP、EDP 分别表示专家专属的张量并行、专家并行与专家数据并行，满足 $\text{TP} \times \text{CP} \times \text{DP} = \text{ETP} \times \text{EP} \times \text{EDP}$。

### 5.2 上下文并行（CP / Ring Attention，Slide 54）

当训练进入 `128K–1M` 超长上下文阶段时，单机内 $t \le 8$ 的 TP + SP 已不足以消化单卡序列长度 $s / 8$ 的激活与 KV 缓存。**上下文并行（Context Parallelism, CP / Ring Attention）** 将整条序列在 **所有层（含 Attention 与 MLP）** 沿序列维均匀切分至 $cp$ 张 GPU（每卡持有 $s / cp$）：

![Ring Attention / 上下文并行：各卡驻留本地 Query 块并环形接力消费 KV 块](/assets/slides/lec08/slide-54.jpg)

- **MLP、LayerNorm、残差**：天然无序列跨位置耦合，各卡独立本地计算；
- **Self-Attention**：每张卡固定持有本地 `Query Block` $Q_i \in \mathbb{R}^{b \times \frac{s}{cp} \times h}$，在 $cp$ 张卡组成的逻辑环上分 $cp - 1$ 步异步收发其他卡的 `(Key, Value)` 块；利用与 FlashAttention 完全同构的 **在线 Softmax（Online Softmax）** 边计算当前块的局部注意力、边异步传输下一份 KV 块，将通信完全掩盖在二次方注意力计算背后；
- **GQA 带宽红利**：现代模型普遍采用 Grouped-Query Attention（如 8 个 KV 头配 64 个 Q 头），环上传递的 $(K_j, V_j)$ 体积仅为全维激活的 $\frac{n_{\text{kv}}}{n_q} = \frac{1}{8}$，使得 CP 可以轻松跨节点扩展至 `CP = 16`（Llama 3）乃至 `CP = 64`（Nemotron 3）。

### 5.3 六大 LLM 并行原语全维对比总表（Slide 55）

| 并行方法 | 通信 / 同步特征 | 每卡参数显存 | 每卡激活 / KV 显存 | 主要带宽消耗 | 能否缩放全局 Batch？ | 工程易用性 |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **DDP / ZeRO-1** | 每步梯度 `All-Reduce`（ZeRO-1 为 RS+AG） | **无参数缩放**（ZeRO-1 仅切分优化器状态） | 无缩减 | 梯度流量 $\sim O(\Psi)$ | **是（随 DP 线性）** | 非常高 |
| **FSDP / ZeRO-3** | 逐层参数/梯度增量通信，可与计算重叠 | **$\sim 1/\text{DP}$**（参数/梯度/优化器全切分） | 无缩减 | 参数流量 $\sim O(\Psi)$，高于 DDP（$1.5\times$），可重叠 | **是（随 DP 线性）** | 中等 |
| **流水线并行（PP）** | 阶段间激活传递，存在 **流水线气泡** | **$\sim 1/\text{PP}$** | 取决于在飞微批缓存（1F1B 锁死为 $p$ 份） | 阶段间点对点（P2P）激活通信 | 否，但需足够微批 | 困难 |
| **张量并行（TP）** | **阻塞式** 激活集合通信 | **$\sim 1/\text{TP}$**（针对 TP 切分权重） | 配合 SP 时对应激活按 **$\sim 1/\text{TP}$** 缩减 | 每个 Block 均触发激活尺寸级集合通信 | 否 | 困难 |
| **序列 / 上下文并行（SP / CP）** | 每层交换序列分片或环形 KV 块 | 无缩减 | 序列侧激活与 KV 按 **$\sim 1/\text{SP}$** 或 **$1/\text{CP}$** 缩减 | 激活 / KV 通信 | 否 | 困难 |
| **专家并行（MoE EP）** | 每层 MoE 执行 Token 分发 `All-to-All` | **$\sim 1/\text{EP}$**（仅限专家权重） | 无缩减 | Token 路由 `All-to-All` | 否，且需每专家有足够 Token | 困难 |

---

## 6. 3D/4D/5D 并行扩展法则与前沿模型实战全景（Slide 56–73）

### 6.1 临界批大小相图：FSDP vs 模型并行 vs 混合并行（TPU Scaling Book）

在给定 $N$ 张芯片的集群上，何时该用纯 FSDP、何时必须引入模型并行（MP / TP）？《TPU Scaling Book》（Slide 56）指出，**唯一核心决定量是单芯片平均分摊到的批大小 $B / N$（Global batch size divided by total number of chips）**。

![TPU Scaling Book：不同并行策略的计算/通信公式与 4x4x4 Mesh 上的 B/N 相图](/assets/slides/lec08/slide-56.jpg)

设全局批 Token 数为 $B$、隐藏维 $D$、FFN 中间维 $F$，数据并行度为 $X$、模型并行度为 $Y$（满足总芯片数 $N = X \cdot Y$），忽略门控 einsum，两层标准 MLP 在单层前向 + 反向中的 **单芯片计算量（FLOPs）** 与 **通信字节数（Bytes）** 如下表：

| 策略 | 单层计算量（前向 + 反向，FLOPs） | 单层通信量（前向 + 反向，Bytes） | 计算通信比 $T_{\text{comp}} / T_{\text{comm}}$ 缩放规律 |
| :--- | :---: | :---: | :--- |
| **DP** | $\frac{4BDF}{X} + \frac{8BDF}{X}$ | $0 + 8DF$ | $\propto \frac{B}{X}$（与 $F, D$ 无关） |
| **FSDP** | $\frac{4BDF}{X} + \frac{8BDF}{X}$ | $4DF + 8DF$ | $\propto \frac{B}{X}$ |
| **MP（TP）** | $\frac{4BDF}{Y} + \frac{8BDF}{Y}$ | $4BD + 4BD$ | $\propto \frac{F}{Y}$（**与批大小 $B$ 无关！**） |
| **FSDP + MP** | $\frac{4BDF}{XY} + \frac{8BDF}{XY}$ | $\left(\frac{4BD}{X} + \frac{4DF}{Y}\right) + \left(\frac{8BD}{X} + \frac{8DF}{Y}\right)$ | 同时平衡 $B/X$ 与 $F/Y$，突破单维瓶颈 |

<div class="formula-card">
<div class="box-label">补全推导 · 为何相图在 $B/N = 400$ 与 $850$ 处发生三次体制相变（Slide 56）</div>

设单芯片算力为 $C$（FLOP/s）、单芯片跨片互联带宽为 $W$（Bytes/s），定义集群的 **通信算术强度临界点** $\alpha_{\text{ici}} = \frac{C}{W}$（单位 $\text{FLOP/Byte}$）。进入 **计算受限（Computation Bound）** 高效区的充要条件是 $\frac{T_{\text{comp}}}{T_{\text{comm}}} \ge 1$：

1. **纯 FSDP（$X = N, Y = 1$）**：
   $$\frac{T_{\text{comp}}}{T_{\text{comm}}} = \frac{12 B D F / N}{12 D F} \cdot \frac{W}{C} = \frac{B / N}{\alpha_{\text{ici}}} \ge 1 \iff \mathbf{\frac{B}{N} \ge \alpha_{\text{ici}}}$$
   可见纯 FSDP 的计算通信比与 $B/N$ 呈严格正比（右图蓝色曲线）；在 $4 \times 4 \times 4$（64 芯片）Mesh 实测中，$\alpha_{\text{ici}}$ 对应阈值约 **$B/N \approx 850$**。
2. **纯 MP（$X = 1, Y = N$）**：
   $$\frac{T_{\text{comp}}}{T_{\text{comm}}} = \frac{12 B D F / N}{8 B D} \cdot \frac{W}{C} = \frac{1.5 F / N}{\alpha_{\text{ici}}}$$
   分子分母中的 $B$ 彻底消去！因此右图中纯 MP 是一条 **完全水平、不随 $B/N$ 变化的橙色直线**。当 $N=64$ 远超模型宽度 $F$ 的承载能力时，这条水平线被永久压在 $10^0$ 下方的通信受限区。
3. **混合 FSDP + MP（$X \cdot Y = N$）**：
   - 将前反向 FSDP 通信（$12 DF / Y$）与 MP 通信（$12 BD / X$）分别映射到正交的网络轴上并发传输（总通信瓶颈由两者之和或最大值决定）：
     $$\frac{T_{\text{comp}}}{T_{\text{comm, FSDP}}} = \frac{B / X}{\alpha_{\text{ici}}}, \qquad \frac{T_{\text{comp}}}{T_{\text{comm, MP}}} \propto \frac{F / Y}{\alpha_{\text{ici}}}$$
   - 因为 $X = N / Y$ 缩小了 $Y$ 倍，FSDP 轴所需的最小全局批大小阈值同步降低 $Y$ 倍，同时 $Y$ 又足够小保证 MP 轴不跌穿 $10^0$！因此如图绿色曲线所示，三段相区精确浮现：
     - **$B/N < 400$**：所有策略全部落入通信受限区（No scheme works）；
     - **$400 < B/N < 850$**：**唯有混合 FSDP + MP** 能够跨过 $10^0$ 红线实现算力受限；
     - **$B/N > 850$**：混合 FSDP + MP 与纯 FSDP 均可稳定运行于算力受限区。

</div>

### 6.2 3D/4D 并行组合法则、Megatron 五大准则与设备网格映射

结合硬件拓扑与相图分析，工业界沉淀出一套极简、可解释的 **3D / 4D 并行组合经验法则**（Slide 57–58）：

![3D 并行结构总览：DP、PP 与 MP/TP 在三维网格中的正交嵌套](/assets/slides/lec08/slide-57.jpg)

1. **第一步——扩充模型并行，直到整个模型（含激活）装入显存**：
   - 优先在 **节点内** 使用 **TP / EP**，最高用满单机 GPU 数（通常 $t \le 8$）；
   - 单机装不下时，**跨节点** 使用 **流水线并行（PP）**（或视互联带宽与模型体量改用 ZeRO-3 / FSDP）。
2. **第二步——将集群所有剩余 GPU 全部投入数据并行（DP）**：
   - 用 **DP（配合 ZeRO-1 或 FSDP）** 线性吃满集群算力；
   - 若单卡有效批大小过小，通过 **梯度累积（Gradient Accumulation）** 增大局部计算量，换取更高的计算通信比。

NVIDIA **Megatron Core 官方五大工程准则**（Slide 58）进一步将上述直觉固化为可执行的调优清单：

| 分组 | 准则 | 核心操作建议与关键配置项 |
| :--- | :--- | :--- |
| **基础原则** | **Guideline 1：最小化模型并行，最大化数据并行** | 在不 OOM 前提下尽量压低 TP/EP/PP；开启 `--use-distributed-optimizer`（ZeRO-1）切分优化器状态，把显存腾给更大 DP |
| **基础原则** | **Guideline 2：将 EP 与 TP 锁死在 NVLink 域内** | 确保 `EP × TP` 落在单台 8 卡节点内；跨机优先加 PP 而非跨机拉 TP/EP（除非如 DeepSeek-V3 专门实现 `1F1B A2A Overlap` 掩盖跨机 EP） |
| **基础原则** | **Guideline 3：跨节点扩展使用流水线并行（PP）** | 当 `PP >= 2` 时务必开启虚拟流水线并行（VPP / 交错 1F1B），通过 `--num-layers-per-virtual-pipeline-stage` 压低气泡 |
| **进阶原则** | **Guideline 4：MoE 专家层优先用 EP 而非 TP** | 更优 GEMM、更低通信、更易重叠，`EP = num_experts` 消除本地 Token 重排（Mixtral 8x7B：`EP8×TP1` 胜过 `EP4×TP2`） |
| **进阶原则** | **Guideline 5：长序列训练开启上下文并行（CP）** | 当序列长度 $\ge 8\text{K}$ tokens 时启用 `--context-parallel-size`，效率关键在于 KV 环通信与注意力计算重叠 |

**网络感知的设备网格轴序法则（Device Mesh Order，Slide 66）**：在物理集群上排布 Rank 编号时，必须遵循 **“通信越频繁、阻塞越强、带宽需求越高的维度放最内层（连续 Rank）”** 的嵌套规则：

$$\text{由内到外（Rank 步长由小到大）} = \big[\;\underbrace{\text{TP}}_{\text{步长 } 1\text{，单机 NVLink}},\;\underbrace{\text{CP}}_{\text{步长 } \text{TP}\text{，少量邻近节点}},\;\underbrace{\text{PP}}_{\text{步长 } \text{TP}\times\text{CP}\text{，跨机 P2P}},\;\underbrace{\text{DP / FSDP}}_{\text{最外层，全集群异步 Fat-Tree}}\;\big]$$

若错误地将 DP 放最内层、TP 放最外层，则每层 4 次阻塞式 `All-Reduce` 全都要穿过数据中心核心 Spine 交换机，而本可异步隐藏的 DP 却白白占用了单机 NVLink，会导致吞吐暴跌 $50\%$ 以上。

### 6.3 经典大规模实证：从 1.7B 到 1T 的线性扩展与激活重计算“赚回本”

Narayanan et al. (2021)（Megatron-LM，Slide 59–62）给出了 3D 并行从 `1.7B` 扩展至 `1008B（1T）` 的完整实测账本：

| 参数量 (B) | 头数 $a$ | 隐藏维 $h$ | 层数 $L$ | TP | PP | DP | 总 GPU 数 | Batch Size | 单卡算力 (TFLOP/s) | 理论峰值占比 | 集群总算力 (PFLOP/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1.7 | 24 | 2304 | 24 | 1 | 1 | 32 | 32 | 512 | 137 | 44% | 4.4 |
| 3.6 | 32 | 3072 | 30 | 2 | 1 | 32 | 64 | 512 | 138 | 44% | 8.8 |
| 7.5 | 32 | 4096 | 36 | 4 | 1 | 32 | 128 | 512 | 142 | 46% | 18.2 |
| 18.4 | 48 | 6144 | 40 | **8** | 1 | 32 | 256 | 1024 | 135 | 43% | 34.6 |
| 39.1 | 64 | 8192 | 48 | **8** | 2 | 32 | 512 | 1536 | 138 | 44% | 70.8 |
| 76.1 | 80 | 10240 | 60 | **8** | 4 | 32 | 1024 | 1792 | 140 | 45% | 143.8 |
| 145.6 | 96 | 12288 | 80 | **8** | 8 | 24 | 1536 | 2304 | 148 | 47% | 227.1 |
| 310.1 | 128 | 16384 | 96 | **8** | 16 | 15 | 1920 | 2160 | 155 | 50% | 297.4 |
| 529.6 | 128 | 20480 | 105 | **8** | 35 | 9 | 2520 | 2520 | 163 | 52% | 410.2 |
| **1008.0** | 160 | 25600 | 128 | **8** | **64** | **6** | **3072** | 3072 | **163** | **52%** | **502.0** |

![64 张 A100 训练 162.2B 模型：(PP=8, TP=8) 为实测吞吐最优甜点](/assets/slides/lec08/slide-61.jpg)

表与配套实验（Slide 59–62）共同验证了四条极具指导意义的量化规律：

1. **TP 先升后封顶、PP 接棒扩容、DP 随卡数上限收敛（Slide 59）**：TP 随模型变宽一路涨到 `8` 后严格封顶；随后不断拉高 PP（直至 `64`）装下万亿参数；总卡数预算下 DP 逐步缩至 `6`，但因大矩阵算术强度更高，单卡硬件利用率反从 `44%` 攀升至 **`52%`**；
2. **平坦的线性扩展曲线（Slide 60）**：调校得当的 3D 并行（PTD-P）从 `700` 卡扩至 `2000+` 卡时，单卡利用率保持近乎水平直线，实现接近理想的线性加速；
3. **`TP = 8` 是 64 卡规模的最优甜点（Slide 61）**：在 64 张 A100 上训练 `162.2B` GPT，遍历 `(PP, TP) = (2,32), (4,16), (8,8), (16,4), (32,2)`，无论 Batch Size 为 32 还是 128，最高吞吐均落在 **`(PP=8, TP=8)`**（`TP > 8` 撞穿 InfiniBand 带宽墙，`TP < 8` 则放大 PP 气泡与单卡切分不足）；
4. **激活重计算通过释放显存“赚回本”（Slide 62）**：在 $t=8, p=16$ 配置下，开启激活重计算虽多出约 $33\%$ 的前向重算工作量，但不开重计算在 `Batch = 8` 时即 OOM；开启后省下的显存允许将 Batch 拉高至 **`256`** 彻底打平流水线气泡，**整体吞吐量（sequences/s）反增至不开重计算上限的 $2\times$**！

### 6.4 前沿大模型实战配置全景与万卡故障现实（Slide 63–72）

将上述原理映射到 8 个代表性开源/前沿大模型训练系统中，可以看到清晰的架构演进轨迹：

1. **Dolma / OLMo（7B & 65B，Slide 63）**：采用 **PyTorch FSDP（ZeRO-3）**。7B 模型单卡微批达 `4,096` tokens、全局 Batch 约 `4M` tokens（$2048 \times 2048$）；65B 采用 Batch Size Warmup（`2M → 16M` tokens）。主计算用 BF16，Softmax 等敏感算子保 FP32，分片主权重与梯度归约保留全精度。**定位**：7B 级别单机或少节点靠 FSDP 即可优雅解决，无需复杂 TP/PP。
2. **DeepSeek 与 DeepSeek-V3（671B MoE，Slide 64）**：
   - 早期 DeepSeek（自研框架 **HAI-LLM**）：`DP + TP + SP + 1F1B PP + ZeRO-1` + FlashAttention，实现最后微批反向与 ZeRO-1 `Reduce-Scatter` 重叠、GEMM 与 SP 通信重叠、BF16 计算 / FP32 梯度累加以及 CUDA 核内原位（in-place）Cross-Entropy 防止大词表 Logits 爆显存；
   - **DeepSeek-V3**：彻底取消 TP（**`TP = 1`**），采用 **`PP = 16`、`EP = 64`（跨 8 节点）与 `ZeRO-1`**，并首创 **DualPipe / `1F1B A2A Overlap`**，将跨节点 `All-to-All` 路由通信深度隐藏在双微批交错计算中。
3. **Yi 与 Yi-Lightning（2025，Slide 65）**：早期 Yi 采用 **`ZeRO-1 + TP + PP`**（3D 并行规避激活重计算与气泡）配合算子融合与拓扑感知排布（Topology-aware ranking）减少 Fat-Tree 跨层流量；**Yi-Lightning（2025）** 切换 MoE 后直接以 **EP 替代 TP**。
4. **Llama 3 405B（最高 16,384 张 H100，Slide 66–67）**：

![Llama 3 405B 三阶段 4D 并行配置与网络感知排布说明](/assets/slides/lec08/slide-66.jpg)

| 训练阶段 | GPU 总数 | TP | CP | PP | DP (FSDP) | 序列长度 | Batch/DP | Tokens/Batch | 单卡 TFLOP/s | BF16 MFU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1（小 Batch 起步）** | 8,192 | 8 | 1 | 16 | 64 | 8,192 | 32 | 16M | 430 | **43%** |
| **Stage 2（主预训练）** | 16,384 | 8 | 1 | 16 | 128 | 8,192 | 16 | 16M | 400 | **41%** |
| **Stage 3（128K 长上下文）** | 16,384 | 8 | **16** | 16 | **8** | **131,072** | 16 | 16M | 380 | **38%** |

注意 Stage 2 $\to$ Stage 3 的教科书级资源置换：总卡数恒定 `16,384`（$8 \times 16 \times 16 \times 8$），序列长度暴增 $16\times$ 后，精准用 DP 的 $16\times$ 预算换取 **`CP = 16`**，使每卡有效处理序列长度恒定维持在 $131,072 / 16 = 8,192$ tokens，完美复用原显存预算。

![Llama 3 405B 万卡集群 54 天预训练意外中断根因分布表](/assets/slides/lec08/slide-67.jpg)

**万卡级工程现实——高频硬件故障（Slide 67，Llama 3 Table 5）**：在 16,384 卡跑满 54 天期间，**约 78% 的训练意外中断源于确认或疑似硬件故障**——包括故障 GPU（`148` 次，`30.1%`）、GPU HBM3 显存故障（`72` 次，`17.2%`）、软件 Bug（`54` 次，`12.9%`）、网络交换机/线缆（`35` 次，`8.4%`）、宿主机非计划维护（`32` 次，`7.6%`）、GPU SRAM（`19` 次，`4.5%`）、GPU 系统处理器（`17` 次，`4.1%`）、网卡 NIC（`7` 次，`1.7%`）、NCCL 看门狗超时（`7` 次，`1.7%`）、静默数据损坏 Silent Data Corruption（`6` 次，`1.4%`）、散热接口/传感器（`6` 次，`1.4%`）以及 SSD / 电源 / 机箱 / CPU / 内存等。万卡集群必须配套秒级自动故障检测、节点摘除与异步 Checkpoint 热恢复基础设施。

5. **Gemma 2（2B / 9B / 27B，TPU Pod，Slide 68）**：采用 **`ZeRO-3 + MP (TP+SP) + DP`**，依托 **JAX 单控制器 + GSPMD 自动分区器 + MegaScale XLA + Pathways** 跨 Pod 归约——
   - **2B**：TPUv5e $2 \times 16 \times 16$（`512` 芯），`512` 路数据复制 $\times$ `1` 路模型切分；
   - **9B**：TPUv4 $8 \times 16 \times 32$（`4,096` 芯），`1,024` 路数据复制 $\times$ `4` 路模型切分；
   - **27B**：TPUv5p $8 \times 24 \times 32$（`6,144` 芯），`768` 路数据复制 $\times$ `8` 路模型切分。
6. **Mixtral 8x7B & 8x22B（Megatron Core 官方配置，Slide 69）**：`Mixtral 8x7B`（64 卡）：`TP=1, PP=4, CP=1, EP=8, DP=2`；`Mixtral 8x22B`（256 卡）：`TP=4, PP=4, CP=1, EP=8, DP=2`（同期 Megatron 文档对 DeepSeek-V3 1024 卡示例为 `TP=2, PP=16, CP=1, EP=64`）。
7. **Nemotron 3 Super 120B-A12B（长上下文扩展阶段，Slide 70）**：在 `1M`（$1,048,576$）上下文连续预训练（先 1M 训 34B tokens，再 1M 与 4K 交替训 17B tokens，学习率 $4.5\times 10^{-6}$，全局 BS=16），依托 **GB200** 超大 Scale-Up 域跑出 **`TP=2, PP=0(1), CP=64, EP=64`**。
8. **Qwen 3（30B-A3B & 235B-A22B，Slide 71）**：（注：原讲义标题笔误为 `225B-A22B`，配表实为 `235B-A22B`）`Qwen3-30B-A3B` 仅需单机 8 卡 **`TP=1, PP=1, EP=8`** 即可覆盖 Pretrain / SFT / LoRA；`Qwen3-235B-A22B` 在 512 卡（64 节点）上采用 **`TP=2, PP=8, EP=32`**；在 GB200 / GB300 平台上借助 HybridEP 可进一步将 TP 压至 `1` 并拉高至 `EP=32–64, PP=2–4`。

**代表性大模型并行配置全景总表（Slide 72）**：

| 模型 | DP | TP / SP | EP | PP | CP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek** | ??（ZeRO-1） | `1` | `8` | `16` | ?? |
| **DeepSeek-V3** | ??（ZeRO-1） | `1` | **`64`** | `16` | ?? |
| **Yi** | ??（ZeRO-1） | $>0$ | `1` | $>0$ | ?? |
| **Llama 3 405B** | `128`（长文本 `8`） | `8` | `0` | `16` | `1`（长文本 **`16`**） |
| **Gemma 2（27B）** | `768` | `8` | `0` | `0` | `0` |
| **Mixtral 8x22B（Megatron）** | `2` | `4` | `8` | `4` | `1` |
| **Nemotron 3 120B（长上下文）** | ?? | `2` | **`64`** | ??（1） | **`64`** |
| **Qwen 3（235B-A22B, Megatron）** | ?? | `2` | **`32`** | `8` | `1` |

跨模型三大共性铁律（Slide 72）：
1. **TP 几乎永远 $\le 8$**（严格留在高速 Scale-Up 域内，现代 MoE 甚至普遍压低至 `TP = 1` 或 `2`）；
2. **EP 可扩展到很大（`32–64`）**，但跨节点 `All-to-All` 通信重叠工程难度极高；
3. **长上下文阶段必然依赖大 CP**（如 Llama 3 的 `CP = 16` 与 Nemotron 3 的 `CP = 64`）。

<div class="takeaway">

**全讲总结（Slide 73）**：跨越单卡算力与显存极限，必须将整个数据中心组织为多卡、多节点的统一计算体。没有任何单一并行原语能独立满足所有约束——前沿大模型必须协同编排 **数据并行（DDP / ZeRO / FSDP）**、**模型并行（PP / TP / EP）** 与 **激活并行（SP / CP）**。紧扣硬件带宽层级（Scale-Up vs Scale-Out）、通信下界（$\text{AR} = \text{RS} + \text{AG}$）与单卡批大小相图，就能推导出简洁、可解释的 3D/4D/5D 并行配比。下一步可进入 [Lecture 9 缩放定律与 IsoFLOP](../lec09-scaling-laws-isoflop/) 衔接宏观算力预算分配，或在 [Assignment 2](../asst2-systems/) 中亲手验证分布式通信与显存优化。

</div>

---

## 7. 深度推导与工程自测题

{% details 自测题 1：Llama 3 405B 单层在 TP=8 下的激活显存与 NVLink vs IB 通信耗时核算 %}
**问题**：设模型规格近似 Llama 3 405B：隐藏维 $h = 16{,}384$，注意力头数 $a = 128$，微批大小 $b = 1$，序列长度 $s = 8{,}192$，张量并行度 $t = 8$。单机 8×H100 NVLink 有效集合带宽取 $B_{\text{NVLink}} = 350\text{ GB/s}$，跨节点 InfiniBand 单向有效带宽取 $B_{\text{IB}} = 50\text{ GB/s}$。
1. 分别计算 **仅 TP** 与 **TP + SP + 选择性激活重计算（FlashAttention）** 下，单个 Transformer 层每张 GPU 需保存的激活显存（单位 GB，按 $1\text{ GB} = 10^9\text{ B}$）。
2. 计算单层在前向 + 反向过程中，**TP + SP** 每张卡的阻塞集合通信总字节数，以及跑在 NVLink 与强行跨节点跑在 InfiniBand 上的理论通信耗时（单位 ms）。

**解答**：
1. **单层激活显存**：
   先算基础乘积 $s b h = 8192 \times 1 \times 16384 = 1.342 \times 10^8$，以及注意力系数 $\frac{a s}{h t} = \frac{128 \times 8192}{16384 \times 8} = 8$。
   - **仅 TP（无 SP、无 FlashAttention）**：
     $$M_{\text{TP}} = s b h \left(10 + \frac{24}{8} + 5 \times 8\right) = 1.342 \times 10^8 \times 53 \approx \mathbf{7.11\text{ GB/层}}$$
     二次注意力项（$40 sbh$）与未切分的非 TP 区冗余（$10 sbh$）共占了超过 $94\%$！
   - **TP + SP + 选择性激活重计算**：
     $$M_{\text{TP+SP+SAR}} = s b h \left(\frac{34}{8}\right) = 1.342 \times 10^8 \times 4.25 \approx \mathbf{0.57\text{ GB/层}}$$
     显存暴降 **$12.5\times$**！按 126 层、$PP = 16$（每 Stage 约 8 层）计算，单微批每 Stage 激活仅约 `4.56 GB`，配合 1F1B 与虚拟流水线即可安全容纳于 80GB HBM 内。
2. **单层通信量与耗时对比**：
   - 由第 4.1 节与 4.4 节，SP 不改变总通信字节数，BF16 下每层每卡发送：
     $$\text{Bytes} = 16 \cdot b \cdot s \cdot h \cdot \frac{t - 1}{t} = 16 \times 1.342 \times 10^8 \times \frac{7}{8} \approx \mathbf{1.88\text{ GB}}$$
   - **机内 NVLink 耗时**：$T_{\text{NVLink}} = \frac{1.88\text{ GB}}{350\text{ GB/s}} \approx \mathbf{5.37\text{ ms/层}}$；
   - **跨节点 InfiniBand 耗时**：$T_{\text{IB}} = \frac{1.88\text{ GB}}{50\text{ GB/s}} \approx \mathbf{37.6\text{ ms/层}}$（恶化 **$7\times$**，全模型 126 层光阻塞通信就多浪费超过 `4 秒/步`）。这定量解释了 Slide 42 中 `TP > 8` 吞吐崩塌的物理原因。
{% enddetails %}

{% details 自测题 2：GPipe vs 1F1B vs 交错 1F1B 的气泡率与 Stage 0 峰值显存计算 %}
**问题**：某集群采用流水线并行 $p = 8$，微批数量 $m = 32$。单个微批在单个 Stage 上所需的激活显存缓存合计为 `1.2 GB`。
1. 分别计算 **GPipe**、**标准 1F1B** 与 **交错 1F1B（$v = 4$ 个虚拟阶段）** 的气泡占总步时间比例 $f_{\text{bubble}}$ 以及 Slide 34 口径的气泡/计算比。
2. 分别计算 GPipe 与标准 1F1B 下 **Stage 0** 的峰值激活显存，并说明交错 1F1B 用什么代价换取了更低的气泡率。

**解答**：
1. **气泡指标核算**：
   - **GPipe**：气泡/计算比 $= \frac{8-1}{32} = 21.88\%$；占总步时间 $f_{\text{GPipe}} = \frac{7}{32 + 7} = \frac{7}{39} \approx \mathbf{17.95\%}$；
   - **标准 1F1B**：气泡总量与 GPipe 严格相同，$f_{\text{1F1B}} = \frac{7}{39} \approx \mathbf{17.95\%}$；
   - **交错 1F1B（$v = 4$，注意 $m=32$ 为 $p=8$ 整数倍）**：气泡/计算比 $= \frac{7}{4 \times 32} = 5.47\%$；占总步时间：
     $$f_{\text{Interleaved}} = \frac{p - 1}{v \cdot m + p - 1} = \frac{7}{4 \times 32 + 7} = \frac{7}{135} \approx \mathbf{5.19\%}$$
2. **峰值激活显存与通信代价**：
   - **GPipe Stage 0**：全部 32 个微批前向跑完才开始释放，峰值 $= 32 \times 1.2 = \mathbf{38.4\text{ GB}}$；
   - **标准 1F1B Stage 0**：Warm-up 最多堆积 $p = 8$ 个微批即进入稳态边算边释，峰值 $= 8 \times 1.2 = \mathbf{9.6\text{ GB}}$（节省 **$4\times$** 显存）；
   - **交错 1F1B 代价**：微批需在设备环上多绕行 $v = 4$ 圈，**跨 Stage 的 P2P 激活通信量放大为 $4\times$**，属于典型的“以网络带宽换取计算利用率”。
{% enddetails %}

{% details 自测题 3：基于 TPU Scaling Book 模型解析推导临界批大小与混合并行甜点 %}
**问题**：考虑 $N = 64$ 张芯片组成的集群，每张芯片 BF16 算力 $C = 989\text{ TFLOP/s}$，单向跨芯片通信带宽 $W = 200\text{ GB/s}$。现训练隐藏维 $D = 8{,}192$、FFN 维 $F = 32{,}768$ 的模型，按照 Slide 56 的两层 MLP 算力与通信模型（数据并行度 $X$，模型并行度 $Y$，$X \cdot Y = 64$）：
1. 计算该集群的通信算术强度临界点 $\alpha_{\text{ici}} = C / W$，并求 **纯 FSDP（$X=64, Y=1$）** 达到计算受限所需的最小单芯片批 Token 数 $B/N$。
2. 验证 **纯 MP（$X=1, Y=64$）** 在此硬件上能否进入计算受限区。
3. 若改为 **混合 FSDP + MP（$X=8, Y=8$）** 且假设两正交通信轴异步并发（分别各自满足 $T_{\text{comp}} \ge T_{\text{comm}}$），计算进入计算受限区所需的最小单芯片批 Token 数 $B/N$ 相比纯 FSDP 降低了多少倍？

**解答**：
1. **临界点与纯 FSDP 阈值**：
   - 通信算术强度脊点：
     $$\alpha_{\text{ici}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{200 \times 10^{9}\text{ B/s}} = \mathbf{4{,}945\text{ FLOP/B}}$$
   - 纯 FSDP 满足 $\frac{12 B D F / N}{12 D F} \ge \alpha_{\text{ici}} \implies \frac{B}{N} \ge \mathbf{4{,}945\text{ tokens/chip}}$（即全局批大小至少 $B \ge 64 \times 4945 \approx 3.16 \times 10^5$ tokens）。
2. **纯 MP 检验（$Y = 64$）**：
   - 计算通信比：
     $$\frac{T_{\text{comp}}}{T_{\text{comm}}} = \frac{1.5 F / Y}{\alpha_{\text{ici}}} = \frac{1.5 \times 32{,}768 / 64}{4{,}945} = \frac{768}{4{,}945} \approx \mathbf{0.155 < 1}$$
   - 因与 $B$ 无关，无论把全局批大小开多大，纯 MP 在 64 卡上都永久锁死在通信受限区！
3. **混合 FSDP + MP（$X = 8, Y = 8$）**：
   - 检验 MP 轴：$\frac{1.5 F / Y}{\alpha_{\text{ici}}} = \frac{1.5 \times 32{,}768 / 8}{4{,}945} = \frac{6{,}144}{4{,}945} \approx \mathbf{1.24 > 1}$（顺利进入计算受限！）；
   - 检验 FSDP 轴：需满足 $\frac{B}{X} \ge \alpha_{\text{ici}} \implies B \ge 8 \times 4{,}945 = 39{,}560$ tokens，折合单芯片批大小仅需：
     $$\frac{B}{N} \ge \frac{\alpha_{\text{ici}}}{Y} = \frac{4{,}945}{8} \approx \mathbf{618.1\text{ tokens/chip}}$$
   - 相比纯 FSDP，混合并行将进入高算力利用区所需的最小批大小门槛直接压低了 **$8\times$**（与 Slide 56 绿线大幅左移的现象完全吻合）。
{% enddetails %}

{% details 自测题 4：为 1024 卡 H100 集群设计 200B 稠密模型 128K 长上下文的 4D 并行设备网格 %}
**问题**：现有 128 台服务器，每台配 8 张 H100 80GB GPU（总计 $1{,}024$ GPUs），机内 NVLink 900 GB/s，机间 IB 400 Gbps（50 GB/s）。需在 **128K（$131{,}072$）长上下文** 下训练 **200B 稠密模型**（104 层，$h = 12{,}288$，BF16 + ZeRO-1，要求每卡静态模型切片 $\le 3.2\text{ B}$ 参数以留足激活显存）。全局 Batch Size 为 `16M` tokens（即 `128` 条 128K 序列）。请给出最优的 `[TP, CP, PP, DP]`（由内到外）配置方案与完整核算依据。

**解答**：
1. **锁定最内层 `TP = 8`**：模型极宽（$h = 12{,}288$），优先吃满单机 8 卡 NVLink，Rank 步长为 1，严格不跨节点。此时每 Stage 剩余 $200 / 8 = 25\text{ B}$ 参数。
2. **确定 `PP = 8`**：要使单卡静态切片 $\le 3.2\text{ B}$，需 $PP \ge 25 / 3.2 = 7.81$；取对齐 2 的幂次且整除 104 层的 **`PP = 8`**（每 Stage 13 层，单卡持 $200 / 64 = \mathbf{3.125\text{ B}}$ 参数；在 ZeRO-1 下权重 + 梯度约 `12.5 GB`，分片优化器状态 $< 6\text{ GB}$，留出 $> 60\text{ GB}$ 给激活值）。
3. **权衡剩余 $1024 / (8 \times 8) = 16$ 路预算（`CP` vs `DP`）**：
   - 在 128K 长序列下，若设 `CP = 1`，即便开启 `TP = 8 + SP`，单卡每微批仍要承接 $131{,}072 / 8 = 16{,}384$ tokens 的 13 层激活，叠加 $p = 8$ 份在飞微批极易 OOM；
   - **推荐方案：`CP = 8, DP = 2`**（即由内到外 **`[TP=8, CP=8, PP=8, DP=2]`**）：
     - 单条 128K 序列先经 `CP = 8` 切分为 `16K` 并在机内叠加 `TP = 8 + SP`，每卡有效序列长度仅 `2K` tokens，彻底消除激活 OOM 风险，且 GQA 让环形 KV 通信极轻；
     - 每个 DP 组获得 $128 / 2 = \mathbf{64}$ 条序列作为 $m = 64$ 个微批喂给 `PP = 8`：标准 1F1B 气泡率为 $\frac{7}{64 + 7} \approx 9.86\%$，开启 `v = 2` 交错 1F1B 后进一步压至 $\frac{7}{128 + 7} \approx \mathbf{5.19\%}$；
   - 若开启局部重计算使激活显存充裕，次选为 `[TP=8, CP=4, PP=8, DP=4]`（$m = 32$，开 `v = 2` 气泡 `9.86%`，减少一半跨机 CP 环跳数），最终以 Memory Profiler 实测确定。
4. **物理设备网格映射（由内到外）**：
   每台 8 卡节点内部独立构成 **`TP = 8`** 组 $\to$ 每 8 台相邻同交换机节点构成 **`CP = 8`** Ring Attention 组 $\to$ 跨越 8 个 CP 域串联 **`PP = 8`** 点对点流水线 $\to$ 最外层 **`DP = 2`** 跑异步 ZeRO-1 梯度归约与参数收集。
{% enddetails %}
