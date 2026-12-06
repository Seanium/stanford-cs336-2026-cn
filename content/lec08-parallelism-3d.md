本讲（CS336 Lecture 8）由 Tatsunori Hashimoto 主讲，聚焦大语言模型训练中的**并行计算基础与大规模集群扩展（Parallelism Basics & 3D/ND Parallelism）**。课程从数据中心级互联拓扑与集合通信原语出发，系统剖析数据并行（DDP / ZeRO-1/2/3 / FSDP）的显存与批大小瓶颈，深入展开突破显存墙与规模天花板的模型并行技术——**流水线并行（Pipeline Parallelism：GPipe、1F1B、交错调度与 Zero-Bubble）**、**张量并行（Tensor Parallelism）**、**序列并行（Sequence Parallelism）与激活重计算**、**专家并行（Expert Parallelism, MoE）**以及**上下文并行（Context Parallelism / Ring Attention）**，最终给出 3D/4D/5D 并行拓扑映射的工程准则与前沿大模型（Dolma、DeepSeek-V3、Yi、Llama 3 405B、Gemma 2、Mixtral 8x22B、Nemotron 3、Qwen 3）真实训练配置全景。

以下严格按原讲义顺序，逐页呈现 **全部 73 页幻灯片（Slide 01 – Slide 73）** 的完整中文精译与技术解析。

---

## 课程导入与大纲（Slide 01–03）

### Slide 01：Lecture 8 课程标题页

![Slide 01](/assets/slides/lec08/slide-01.jpg)

- **课程信息**：Stanford CS336，Lecture 8 — **并行计算基础（Parallelism Basics）**。
- **主讲人**：Tatsunori Hashimoto（Tatsu H）。

### Slide 02：课程大纲与学习目标

![Slide 02](/assets/slides/lec08/slide-02.jpg)

本讲核心目标包括三点：
- 理解训练超大规模语言模型时所面临的**系统级复杂度**（显存容量、通信带宽、硬件互联与容错）。
- 掌握不同的**并行化范式（Parallelization Paradigms）**，以及为何现代大模型训练必须同时组合使用多种并行策略。
- 了解真实世界中的**大规模训练任务（Large-scale Training Runs）**是如何配置并行维度与硬件集群的。

### Slide 03：今日课程组织结构

![Slide 03](/assets/slides/lec08/slide-03.jpg)

本讲分为三个主要部分：
- **Part 1**：面向大语言模型训练的网络与硬件互联基础（Basics of networking for LLMs）。
- **Part 2**：大模型并行训练的各类标准范式（Different forms of parallel LLM training）。
- **Part 3**：利用复合并行策略缩放并训练大型语言模型（Scaling and training big LMs with parallelism）。

---

## Part 1：大模型训练的网络与硬件互联基础（Slide 04–13）

### Slide 04：单 GPU 缩放的算力极限

![Slide 04](/assets/slides/lec08/slide-04.jpg)

- 单卡 GPU 的算力缩放存在物理与工艺极限。尽管过去十年单芯片推理算力实现了超 1000 倍的飞跃（图中左侧来自 NVIDIA 展示：数值表示从 FP32 到 FP16/Int8/TF32/BF16 带来约 $16\times$ 提升，复杂指令如 DP4/HMMA/IMMA 带来约 $12.5\times$ 提升，制程工艺从 28nm 演进至 5nm 带来约 $2.5\times$ 提升，结构化稀疏带来约 $2\times$ 提升；图中从 K20X 的 3.94 TOPS 攀升至 H100 FP8 Transformer Engine 的 4000 TOPS），但单卡依然无法满足前沿大模型动辄 $10^{24}$–$10^{26}$ FLOPs 的训练总计算量。
- 右侧《Projected Performance Development》折线图展示了自 1990 年至 2025 年超算集群峰值的指数级增长趋势：全球最快的超级计算机（绿色圆点代表 Top500 榜首系统性能演进）已经跨越 **1 EFlop/s（百亿亿次浮点运算/秒）** 甚至迈向 10 EFlop/s 门槛，而单节点/单一计算单元的增速明显趋缓。训练前沿大模型必须依靠多卡、多机组成的超大规模集群。

### Slide 05：单 GPU 缩放的显存极限

![Slide 05](/assets/slides/lec08/slide-05.jpg)

- 除了算力，模型规模本身的增长也远远超出了单张 GPU 的显存上限。
- 图中（纵轴为十亿参数规模的对数坐标，横轴为 2018–2022 年份）展示了从 ELMo（94M）、BERT-Large（340M）、GPT-2（1.5B）、Megatron-LM（8.3B）、T5（11B）、Turing-NLG（17.2B）、GPT-3（175B）一路飙升至 Megatron-Turing NLG（530B）的指数增长曲线（红色虚线拟合趋势）。
- **核心结论**：单张 GPU（例如 80GB A100/H100）根本无法容纳绝大部分此类大模型，更不用说训练时所需的梯度、优化器状态与激活值显存。

### Slide 06：应对之道——多 GPU、多机并行与节点内/节点间互联拓扑

![Slide 06](/assets/slides/lec08/slide-06.jpg)

为了跨越单卡瓶颈，必须在多 GPU 与多机器之间切分显存与计算需求。典型的多 GPU 服务器节点架构（如图所示为 8 卡节点拓扑）区分了两个截然不同的通信层级：
- **节点内高速互联并行（Intra-node parallelism via high-speed interconnects）**：节点底部 8 块 GPU（$\text{GPU}_0$ – $\text{GPU}_7$）通过 **NVLink 3.0**（每通道 400 GT/s）与 6 颗 **NVSwitch**（$\text{NVSwitch}_0$ – $\text{NVSwitch}_5$）实现全互联（每块 GPU 以多条高速链路直连 NVSwitch），提供极高带宽与超低延迟。
- **节点间高速互联并行（High-speed inter-node parallelism）**：节点上方由两颗 CPU（$\text{CPU}_0, \text{CPU}_1$，之间通过 16x xGMI-2，16 GT/s per lane 相连）及 PCIe 4.0 PLX 交换芯片挂载 4 张 **HDR InfiniBand 网卡（HCA0–HCA3）**，通过 4x 链路（每通道 50 GT/s）连接到外部 $\text{Switch}_0$ 与 $\text{Switch}_1$ 网络交换机。
- 节点内 NVLink 带宽比跨节点 InfiniBand 高出一个数量级，这一硬件不对称性直接决定了后续各类并行策略的拓扑放置规则。

### Slide 07：集合通信原语基础（Collective Communication）

![Slide 07](/assets/slides/lec08/slide-07.jpg)

在多卡分布式训练中，通信通常抽象为五种标准集合通信原语（图中均以 4 个 rank 为例）：
1. **All-Reduce（全归约）**：每个 rank 持有输入向量（$\text{in0}, \text{in1}, \text{in2}, \text{in3}$），归约求和后每个 rank 都得到完整的相同输出 $\text{out}[i] = \sum_X \text{inX}[i]$。
2. **Broadcast（广播）**：指定的 root rank（如图中 rank 2）将其输入 $\text{in}$ 发送给所有 rank，最终所有 rank 都得到 $\text{out}[i] = \text{in}[i]$。
3. **Reduce（归约）**：将所有 rank 的数据按元素求和并仅汇集到指定的 root rank（如图中 rank 2），即 $\text{out}[i] = \sum_X \text{inX}[i]$。
4. **All-Gather（全收集）**：每个 rank 仅持有完整张量的一个分片（如 rank 0 持有蓝块 $\text{in0}$，rank 1 持有红块 $\text{in1}$ 等），执行后所有 rank 均收集并拼接得到完整向量 $\text{out}[Y \cdot \text{count} + i] = \text{inY}[i]$。
5. **Reduce-Scatter（归约散播）**：每个 rank 均持有完整长度的向量（4 个分块），先按分块在所有 rank 间求和，再将第 $Y$ 块的结果仅分发给 rank $Y$，即 $\text{outY}[i] = \sum_X \text{inX}[Y \cdot \text{count} + i]$。

### Slide 08：关键细节——All-Reduce 与 Reduce-Scatter + All-Gather 的等价性

![Slide 08](/assets/slides/lec08/slide-08.jpg)

- **核心等价分解**：一次 **All-Reduce** 在数学与工程实现上都可以精确拆分为两个连续步骤：**Reduce-Scatter** 紧接着 **All-Gather**。
- 如图中 4 张 GPU（各自持有 $A, B, C, D$ 向量，每条向量切分为 $0,1,2,3$ 四段）所示：
  1. 首先执行 **Reduce-Scatter**：GPU 0 聚合得到第 0 段的和 $A_0+B_0+C_0+D_0$，GPU 1 得到第 1 段的和 $A_1+B_1+C_1+D_1$，以此类推。
  2. 接着执行 **All-Gather**：4 张 GPU 交换各自持有的已归约分片，最终每张 GPU 都获得了完整的 $A+B+C+D$。
- **重要性质**：在**带宽受限（Bandwidth-limited）**体制下（消息体量较大时），这种两步拆解已经达到了理论通信下界——总通信量约为 $2 \times \frac{N-1}{N} \times \text{size}$，是所能做到的最优方案。这正是 ZeRO 优化器状态切分与 Sequence Parallelism（序列并行）能够“零额外通信代价”成立的数学基石。

### Slide 09：TPU 与 GPU 的通信网络设计差异

![Slide 09](/assets/slides/lec08/slide-09.jpg)

两大主流 AI 加速器生态在集群网络拓扑上选择了截然不同的设计哲学：
- **TPU 网络——环形网格（Toroidal Mesh）**：如上部示意图所示，芯片在 2D/3D 空间内仅与紧邻芯片直连，首尾环绕构成 Torus 网格（如 2D/3D Torus），无需昂贵的中心高阶交换机。
- **GPU 网络——全互联（All-to-All，最多 256 卡及更高）**：如图所示，对比 **DGX A100 256 SuperPOD**（32 节点共 256 GPU 通过两级 IB HDR Leaf/Spine 交换机互联）与 **DGX H100 256 SuperPOD**（32 节点通过 **NVLink Switch (NVS)** 实现跨节点全 NVLink 互连，提供巨大的对分带宽）。
- 下方规格对比表（A100 SuperPOD vs H100 SuperPOD）：
  - **单台 DGX（8 GPUs）**：A100 稠密算力 2.5 PFLOP/s，对分带宽（Bisection）2,400 GB/s，归约带宽 150 GB/s；H100 稠密算力 16 PFLOP/s，对分带宽 3,600 GB/s（$1.5\times$），归约带宽 450 GB/s（$3\times$）。
  - **32 台 DGX（256 GPUs）**：A100 稠密算力 80 PFLOP/s，对分带宽 6,400 GB/s，归约带宽 100 GB/s；H100 稠密算力 512 PFLOP/s，对分带宽跃升至 57,600 GB/s（$9\times$），归约带宽 450 GB/s（$4.5\times$）。

### Slide 10：Mesh vs Tree（全互联交换网络）的权衡

![Slide 10](/assets/slides/lec08/slide-10.jpg)

为什么 Google 选 Mesh 而 NVIDIA 选 Tree / Switched All-to-All？
- **Mesh（环形网格）优势**：运维与硬件成本更低（无昂贵交换机芯片与海量长距光模块），对局部性强的通信可以做到极快（非常适合纯粹的**张量并行**与规则流水线）。
- **Tree / All-to-All 优势**：更擅长处理非结构化、任意点对点的稀疏通信模式，例如 **MoE 专家并行（Expert Parallel）** 中的动态 token 路由。
- 图中摘录了 Bill Dally（NVIDIA 首席科学家）与 Jeff Dean（Google 首席科学家）的经典对话：
  - Dally 指出：如果流量模式高度局部化（如稠密矩阵切分），低基数直连网络（如 3D Torus）最为理想，通信只需 1 跳；但在 **MoE 模型**中，专家分散在集群各处，在 Torus 上需要多跳路由，而树形交换网络只需“1 跳上行至交换机 + 1 跳下行至目标专家”。没有任何一种网络对所有流量模式都是最优的。
  - Dean 表示完全赞同：“这完全取决于你的工作负载（workload）是什么。”

### Slide 11：拓扑演进趋势——TPU8i / TPU8t 的改变

![Slide 11](/assets/slides/lec08/slide-11.jpg)

- 随着 MoE 等非结构化工作负载成为主流，TPU 的网络设计也在向交换式拓扑靠拢：
  - **TPU8i 网络（左侧拓扑图）**：展示出更接近树形/全互联交换的层级结构——每块主板（machine）内 4 颗 TPU 全互联，每个机架分组（rack）内 8 块主板全互联，每个 Pod 内 36 个分组全互联（共 $4 \times 8 \times 36 = 1152$ 颗芯片），推测正是为了更好地支持 MoE 路由通信。
  - **TPU8t 扩展网络（右侧架构图）**：展示 Google 数据中心内的 **Virgo Network**（两层全无阻塞 Fat-Tree 交换网络，具备独立弹性平面）衔接 **Jupiter Network**（含 Apollo 光路交换机 OCS 的汇聚模块）以及跨数据中心的分布式全局广域网（Distributed Global WAN）。

### Slide 12：为什么不把所有 GPU 都直接全互联起来？

![Slide 12](/assets/slides/lec08/slide-12.jpg)

既然高速全互联（Scale-Up Domain）这么好用，为什么不建一个几万卡的超大 NVLink 域？核心受限于**物理、功耗与系统级成本**：
- 图中引用 SemiAnalysis 对 **Huawei Ascend 910C CloudMatrix 384** 与 **Nvidia GB200 NVL72** 的深度对比表：
  - **芯片/封装级**：GB200 单芯 BF16 稠密算力 2,500 TFLOPS、HBM 192 GB（带宽 8.0 TB/s）、Scale-Up 单向带宽 7,200 Gb/s、Scale-Up 域 72 卡；Ascend 910C 单芯 780 TFLOPS、HBM 128 GB（3.2 TB/s）、Scale-Up 2,800 Gb/s。
  - **系统级（System Level）**：GB200 NVL72 总计 180 PFLOPS、13.8 TB HBM、576 TB/s HBM 带宽、Scale-Up 域 72 卡、整机系统功耗 **145,000 W**（每 BF16 稠密 TFLOP 功耗 **0.81 W/TFLOP**）；而 CloudMatrix CM384 将 Scale-Up 域强行扩大到 **384 卡**（$5.3\times$），总计 300 PFLOPS、49.2 TB HBM，但付出了整机系统功耗 **599,821 W**（$4.1\times$）以及 **2.00 W/TFLOP**（能效比劣化 $2.5\times$）和 6,912 个 400G 光模块的高昂代价。
- **结论**：盲目扩大高速全互联域（Scale-Up Domain）会导致光互连、交换机与供电散热成本呈超线性暴涨。

### Slide 13：Part 1 小结

![Slide 13](/assets/slides/lec08/slide-13.jpg)

- **全新的计算单元**：不再是单颗芯片，而是整个**数据中心（The Datacenter）**。
- **多机多卡扩展的两大理想目标**：
  - **线性显存缩放（Linear memory scaling）**：可训练模型的最大参数量随 GPU 数量线性增长。
  - **线性算力缩放（Linear compute scaling）**：模型实际有效 FLOPs 随 GPU 数量线性增长。
- **通信原语极简**：大部分分布式训练都建立在几个简单的集合通信原语（All-Reduce、Reduce-Scatter、All-Gather、All-to-All 与点对点 Send/Recv）之上。

---

## Part 2：标准 LLM 并行原语——数据并行与 ZeRO（Slide 14–30）

### Slide 14：如何并行化 LLM？三大核心思想

![Slide 14](/assets/slides/lec08/slide-14.jpg)

并行训练大语言模型的标准原语围绕三大方向展开：
- **数据并行（Data Parallelism）**：
  - 朴素数据并行（Naïve Data Parallel / DDP）
  - ZeRO 第 1–3 阶段（ZeRO levels 1–3 / FSDP）
- **模型并行（Model Parallelism）**：
  - 流水线并行（Pipeline Parallel）
  - 张量并行（Tensor Parallel）
- **激活并行（Activation Parallelism）**：
  - 序列并行（Sequence Parallel）

### Slide 15：朴素数据并行（Naïve Data Parallelism）

![Slide 15](/assets/slides/lec08/slide-15.jpg)

- **出发点**：考虑朴素随机梯度下降（SGD）更新规则：
  $$\theta_{t+1} = \theta_t - \eta \sum_{i=1}^{B} \nabla f(x_i)$$
- **朴素并行策略**：将大小为 $B$ 的批数据（Batch）均匀拆分到 $M$ 台机器/GPU 上，每张卡独立计算局部梯度，随后通过集合通信交换并汇总梯度以保持权重同步。
- **效果评估**：
  - **算力缩放**：每张 GPU 处理 $B/M$ 个样本，实现计算切分。
  - **通信开销**：每一步（Batch）需传输约 $2 \times \#\text{params}$ 的数据量（一次 All-Reduce）；只要 Batch 足够大，通信可以被分摊或掩盖。
  - **显存缩放**：**无（None）**。每张 GPU 都必须完整存储整套模型参数（以及梯度和优化器状态）。

### Slide 16：朴素数据并行的缺陷直观示意

![Slide 16](/assets/slides/lec08/slide-16.jpg)

- 如图所示，在 4 卡朴素数据并行中，数据集（dataset）按样本分片送往 GPU 0–3，但每张 GPU 内部都必须保存一份完全相同的 **Model Copy**（模型完整副本）。
- 显存冗余问题远比表面看起来更严重，需要进一步拆解单卡显存的精确构成。

### Slide 17：朴素数据并行的显存账本——“16 字节/参数”危机

![Slide 17](/assets/slides/lec08/slide-17.jpg)

- 实际混合精度训练下的显存状况非常糟糕。在标准混合精度 AdamW 训练中，**每个参数需要占用 5 份副本、共 16 字节（16 bytes per param）**！
  - **2 bytes**：FP16 / BF16 模型参数（用于前向/反向矩阵乘）。
  - **2 bytes**：FP16 / BF16 梯度（反向传播产生）。
  - **4 bytes**：FP32 主权重副本（Master weights，用于高精度累加更新）。
  - **4 (或 2) bytes**：FP32/BF16 Adam 一阶动量估计（First moment estimates，$m$）。
  - **4 (或 2) bytes**：FP32/BF16 Adam 二阶动量估计（Second moment estimates，$v$）。
- 后三项（FP32 主权重 + Adam 一阶/二阶动量，共 $K=12$ 字节/参数）统称为 **“优化器状态（Optimizer state）”**，占据了静态显存的 75%！

### Slide 18：ZeRO——消除数据并行的冗余显存开销

![Slide 18](/assets/slides/lec08/slide-18.jpg)

- **ZeRO（Zero Redundancy Optimizer）核心思想**：将显存中最昂贵的状态（Optimizer States、Gradients、Parameters）在数据并行卡之间**切分（Shard）**，并利用 **All-Reduce = Reduce-Scatter + All-Gather** 的等价性来避免增加通信量。
- 图中对比了在 $K=12$、模型参数量 $\Psi=7.5\text{B}$、数据并行度 $N_d=64$ 时的单卡静态显存消耗：
  - **Baseline（DDP）**：$(2 + 2 + K)\Psi = 16\Psi = \mathbf{120\text{ GB}}$（单卡 80GB H100 直接爆显存）。
  - **$P_{os}$（ZeRO Stage 1，切分优化器状态）**：$2\Psi + 2\Psi + \frac{K\Psi}{N_d} = \mathbf{31.4\text{ GB}}$。
  - **$P_{os+g}$（ZeRO Stage 2，再切分梯度）**：$2\Psi + \frac{(2+K)\Psi}{N_d} = \mathbf{16.6\text{ GB}}$。
  - **$P_{os+g+p}$（ZeRO Stage 3，全切分含参数）**：$\frac{(2+2+K)\Psi}{N_d} = \mathbf{1.9\text{ GB}}$。

### Slide 19：ZeRO Stage 1——优化器状态切分（Optimizer State Sharding）

![Slide 19](/assets/slides/lec08/slide-19.jpg)

- **高层思想**：
  - 将优化器状态（FP32 主权重 + 一阶/二阶动量）均匀切分到 $N_d$ 张 GPU 上。
  - 每张 GPU 仍然保留完整的 BF16 参数与梯度副本。
  - 每个 worker 仅负责更新与自己所持有的那一段优化器状态相对应的**参数子集（1/$N_d$）**。
- 显存公式：$2\Psi + 2\Psi + \frac{K\Psi}{N_d}$（7.5B 模型在 64 卡下从 120GB 降至 31.4GB）。

### Slide 20：ZeRO Stage 1 的四步执行流程

![Slide 20](/assets/slides/lec08/slide-20.jpg)

ZeRO Stage 1 的单步训练精确分为以下四步：
- **Step 1**：每张 GPU 在各自的局部微批（subset of the batch）上独立执行前向与反向传播，算出完整的局部梯度。
- **Step 2**：对梯度执行 **Reduce-Scatter**——每张 GPU 仅接收属于自己负责的那 $1/N_d$ 段参数的归约求和梯度。此步通信量为 $\#\text{params}$（即 $\Psi$）。
- **Step 3**：每张 GPU 仅使用自己持有的梯度分片与优化器状态分片，就地更新自己负责的那部分参数。
- **Step 4**：对更新后的参数执行 **All-Gather**——每张 GPU 将自己更新好的参数分片广播收集给全组，恢复完整参数副本。此步通信量同样为 $\#\text{params}$（$\Psi$）。

### Slide 21：ZeRO Stage 1 与朴素 DDP 的对比

![Slide 21](/assets/slides/lec08/slide-21.jpg)

| 对比维度 | 朴素 DDP (Naïve DDP) | ZeRO Stage 1 |
| :--- | :--- | :--- |
| **通信原语** | 1 次 `All-Reduce`（梯度） | 1 次 `Reduce-Scatter`（发送归约梯度）+ 1 次 `All-Gather`（收集参数） |
| **总通信量** | $2 \times \#\text{params}$ | $2 \times \#\text{params}$ |
| **静态显存** | $(4 + K) \times \#\text{params}$ | $(4 + K / N_{\text{gpu}}) \times \#\text{params}$ |

- **核心结论**：在带宽受限（Bandwidth-limited）的大模型体制下，ZeRO Stage 1 几乎是**免费的显存红利（Free memory wins）**——通信量与 DDP 完全一致，却白白省下了绝大部分优化器状态显存。

### Slide 22：ZeRO Stage 2——向梯度切分的自然延伸

![Slide 22](/assets/slides/lec08/slide-22.jpg)

- 既然 Stage 1 如此成功，可以进一步把**梯度（图中橙色/粉色条块）**也切分到各台机器上，不保留完整梯度向量：
  - 显存占用从 $2\Psi + 2\Psi + \frac{K\Psi}{N_d}$ 降至 $2\Psi + \frac{(2+K)\Psi}{N_d}$（7.5B 模型 64 卡下从 31.4GB 降至 **16.6GB**）。
- **实现复杂度**：不能在显存中一次性实例化完整的梯度向量，但因为仍是数据并行，每个 worker 在反向传播过程中又必须逐层算出全模型梯度（compute a full gradient）。

### Slide 23：ZeRO Stage 2 的增量归约与即时释放机制

![Slide 23](/assets/slides/lec08/slide-23.jpg)

为在不实例化全量梯度的前提下完成更新，ZeRO Stage 2 采用逐层增量通信：
- **Step 1**：所有 GPU 沿着计算图逐层反向传播（go backward incrementally）：
  - **Step 1a**：一旦算出某一层的梯度，立刻执行 **Reduce**（或针对该层参数桶的 Reduce-Scatter）将梯度累加发送到负责该层的对应 worker。
  - **Step 1b**：一旦该层梯度在反向传播中不再被下游依赖，**立刻释放（immediately free）** 非本卡负责的梯度显存。
- **Step 2**：每张 GPU 利用归约后的本卡梯度分片与优化器状态分片更新参数。
- **Step 3**：执行 **All-Gather** 同步最新完整参数。

### Slide 24：ZeRO Stage 3（即 FSDP）——切分一切（Shard Everything）

![Slide 24](/assets/slides/lec08/slide-24.jpg)

- **高层思想**：把**所有静态状态——包括模型参数本身（蓝色条块）**全部切分！每张卡静态只保存 $\frac{(2+2+K)\Psi}{N_d}$（7.5B 模型 64 卡下仅需 **1.9GB**）。
- 沿用“增量通信与计算重叠”的核心思想：在沿着计算图前向和反向步进时，**按需请求（All-Gather）**当前层的完整参数，算完立刻释放，再请求下一层。
- **核心问题**：这样频繁地拉取和释放参数，能否做到低开销（low overhead）？

### Slide 25：ZeRO Stage 3 / FSDP 工作流程（简化版）

![Slide 25](/assets/slides/lec08/slide-25.jpg)

- 图中展示了 PyTorch FSDP（Fully Sharded Data Parallel）教程的经典执行流：
  - **前向阶段（每个 FSDP Instance / 层块）**：`LOAD-MODEL SHARD` $\rightarrow$ `ALL-GATHER`（聚合当前块完整权重）$\rightarrow$ `FORWARD (LOCAL)` $\rightarrow$ `FREE FULL WEIGHTS`（算完立即释放非本卡权重分片）。
  - **反向阶段**：再次 `ALL-GATHER` 聚合当前块完整权重 $\rightarrow$ `BACKWARD (LOCAL)` 计算激活梯度与权重梯度 $\rightarrow$ `REDUCE-SCATTER`（同步并切分梯度）$\rightarrow$ `FREE FULL WEIGHTS`。
  - **更新阶段**：仅在各自保留的 $1/N_d$ 局部权重、梯度和优化器分片上执行 `UPDATE WEIGHTS (LOCAL)`。
- **通信代价**：总共包含 **2 次 All-Gather（前向 1 次 + 反向 1 次）** 和 **1 次 Reduce-Scatter（反向 1 次）**，总通信量从 $2\Psi$ 上升至 **$3\Psi$**（即 DDP 的 $1.5\times$）。

### Slide 26：FSDP / ZeRO Stage 3 的真实执行时间线——计算与通信重叠

![Slide 26](/assets/slides/lec08/slide-26.jpg)

以三层简单网络 $(W_1 W_0 + W_2 W_0)x = y$ 为例（引自 PyTorch FSDP 论文 `arXiv:2304.11277`），真实 GPU 流调度包含两个关键工程机制：
- **增量计算/通信与即时释放**：参数与梯度用完即释，仅在计算流当前 FSDP Unit 窗口内短暂存在全量权重。
- **双流异步重叠（Overlapping communication and computation）**：GPU 维护独立的**计算流（GPU Comp. Stream）**与**通信流（GPU Comm. Stream）**：
  - 在计算 `FWD0` 的同时，通信流提前预取（`AG1`）下一单元权重；计算 `FWD1` 时预取 `AG2`；
  - 反向计算 `BWD2` 结束后立即发起 `RS2`，同时预取下一段所需的 `AG1`，从而将通信开销几乎完全掩盖在矩阵计算背后。

### Slide 27：ZeRO 系列总结——通信开销与工程简洁性

![Slide 27](/assets/slides/lec08/slide-27.jpg)

- 朴素 DDP 的通信开销为 $2 \times \#\text{params}$。
- **ZeRO 各阶段对比**：
  - **ZeRO Stage 1**：$2 \times \#\text{params}$——完全“免费”的显存收益，几乎任何分布式训练都应该开启。
  - **ZeRO Stage 2**：$2 \times \#\text{params}$——忽略微小调度开销外几乎“免费”。
  - **ZeRO Stage 3（FSDP）**：$3 \times \#\text{params}$——仅增加 $1.5\times$ 通信量（忽略小张量延迟），依然非常划算！
- 工程实现上概念极简：只需给模型各子模块套一层 FSDP Block Wrapper 即可。

### Slide 28：ZeRO 实战测算——8×A100 80GB 究竟能塞下多大参数模型？

![Slide 28](/assets/slides/lec08/slide-28.jpg)

- 如果采用纯 BF16 训练（配合 Kahan 求和消除低精度累加误差），优化器状态显存可以进一步瘦身。假设除 4 字节主权重外全部使用 BF16（即每参数共 $2(\text{param}) + 2(\text{grad}) + 4(\text{master}) + 2(m) + 2(v) = \mathbf{12\text{ bytes/param}}$，注：幻灯片上按 $2(\text{param}) + 10(\text{grad+state})$ 记为 12 B/param，若为 8×A100 80GB，总显存 640GB、单卡 80GB）：

| 方法 | 单机 8×A100 80GB 可容纳最大参数量 | 每参数单卡显存公式（B/param） |
| :--- | :--- | :--- |
| **Baseline (DDP)** | $80 / 12 \approx \mathbf{6.66\text{ B}}$ | $12$ |
| **ZeRO Stage 1** | $80 / 5 = \mathbf{16\text{ B}}$（注：表内按 $2(\text{p}) + 2(\text{g}) + 8/8 = 5$ B/param 计，对应 FP32 master+m+v 共 8B 切分 8 卡） | $5$（按表内估算：$2+2+8/8$） |
| **ZeRO Stage 2** | $80 / 3.25 \approx \mathbf{24.62\text{ B}}$ | $2\text{ (param)} + \frac{10\text{ (grad+state)}}{8} = 3.25$ |
| **ZeRO Stage 3** | $80 / 1.5 \approx \mathbf{53.33\text{ B}}$ | $\frac{12}{8} = 1.5$ |

*(注：幻灯片表格第 2 行“5 B/param”与第 3 行“2 + 10/8”在原课件估算时分别取了不同的 optimizer 字节基准，核心传达的是从 6.6B $\rightarrow$ 16B $\rightarrow$ 24.6B $\rightarrow$ 53.3B 的逐级容量跃迁；真实训练还必须为激活值预留大量显存！)*

### Slide 29：数据并行的遗留难题一——算力缩放上限与临界 Batch Size

![Slide 29](/assets/slides/lec08/slide-29.jpg)

即便加上 ZeRO-3，纯数据并行依然存在两大硬伤。首先是**算力缩放瓶颈**：
- 数据并行要求 **机器/卡数必须严格小于全局 Batch Size**（$\#\text{machines} < B$），且当卡数逼近 $B$ 时每卡分摊到的样本过少，通信开销占比急剧飙升。
- **大 Batch Size 的边际收益递减**：图中引用 McCandlish et al. 的梯度噪声尺度（Gradient Noise Scale, $\mathcal{B}$）曲线（横轴 $B/\mathcal{B}$，纵轴相对训练速度 $\epsilon_{\text{opt}}(B)/\epsilon_{\max}$）：
  - 当 $B \ll \mathcal{B}$ 时处于 **Perfect scaling**（线性加速区）；
  - 当 $B > \mathcal{B}$ 时进入 **Ineffective scaling**（无效缩放区）——继续增大全局 Batch Size 并不会加速收敛，只会白白浪费算力。

### Slide 30：数据并行的遗留难题二——模型与激活值依然塞不下

![Slide 30](/assets/slides/lec08/slide-30.jpg)

第二个硬伤是**显存与扩展效率**：
- ZeRO Stage 1 和 Stage 2 无法让最大参数量随集群无限线性缩放。
- **ZeRO Stage 3 虽然切分了静态参数，但完全不减少激活值显存（Activation memory）**！随着批大小或序列长度增长，激活值会迅速撑爆显存；同时在千卡规模、固定全局 Batch Size 下，纯 ZeRO-3 需要频繁跨机拉取全量权重，通信无法被极小的局部微批计算掩盖。
- 图中（来自 Megatron-LM 论文）对比了 175B 与 530B 模型从 768 卡扩至 2000+ 卡的单卡实测算力：纯 **ZeRO-3** 随卡数增加单卡吞吐从 ~140 TFLOP/s 暴跌至 <50 TFLOP/s；而结合模型并行的 **PTD-P（3D 并行）** 始终保持 ~150–170 TFLOP/s 的平稳高利用率。因此必须引入更好的模型切分方式！

---

## Part 2（续）：模型并行——流水线、张量与序列并行（Slide 31–49）

### Slide 31：超越数据并行——模型并行（Model Parallelism）

![Slide 31](/assets/slides/lec08/slide-31.jpg)

- **核心目标**：在不改变（不盲目扩大）全局 Batch Size 的前提下，按模型结构本身切分显存与算力。
- **什么是模型并行？**
  - 它同样把模型参数切分到多张 GPU 上（与 ZeRO-3 相似）；
  - **本质区别**：模型并行在机器间**通信的是激活值（Activations）**，而 ZeRO-3 通信的是模型参数（Parameters）。
- 本讲涵盖三种截然不同的模型切分方式：
  1. **流水线并行（Pipeline Parallel）**——按“深度（层数）”切分。
  2. **张量并行 + 序列并行（Tensor Parallel + Sequence Parallel）**——按“宽度（矩阵维度）”切分。
  3. **专家并行（Expert Parallel）**——按 MoE“专家模块”路由切分。

### Slide 32：朴素逐层并行（Layer-wise Parallel）

![Slide 32](/assets/slides/lec08/slide-32.jpg)

- 最直观的切分是**按层切分（Layer-wise parallel）**：将模型第 0、1、2、3 层分别放置在 GPU 0、GPU 1、GPU 2、GPU 3 上。
- 前向传播时，GPU 0 算完 Layer 0 后将输出激活值发送给 GPU 1，依次向后传递；反向传播时，梯度再沿反方向从 GPU 3 逐级传回 GPU 0。

### Slide 33：逐层并行的致命缺陷——严重的气泡闲置

![Slide 33](/assets/slides/lec08/slide-33.jpg)

- 朴素逐层并行的硬件利用率极其惨烈：在 $n$ 张 GPU 上，每张 GPU 只有 **$1/n$ 的时间处于工作状态**。
- 如图中时间轴所示：GPU 0 执行完 $F_0$ 后，必须干等 $F_1 \rightarrow F_2 \rightarrow F_3 \rightarrow B_3 \rightarrow B_2 \rightarrow B_1$ 全部依次走完，才能执行 $B_0$ 并与大家同步 `Update`。绝大多数时间内，其余 $n-1$ 张卡都在空转等待（Idle）。

### Slide 34：解决方案——流水线并行（Pipeline Parallelism / GPipe）

![Slide 34](/assets/slides/lec08/slide-34.jpg)

- **核心解法**：将一个 Batch 进一步切分为多个更小的**微批（Micro-batches）**（图中以 $n_{\text{micro}} = 4$ 个微批、$n_{\text{stages}} = 4$ 个流水线阶段为例）。
- Stage 0 算完第 0 个微批 $F_{0,0}$ 后立刻发送给 Stage 1，自己紧接着开始计算第 1 个微批 $F_{0,1}$，无需等待后续阶段完成，使各阶段流水线重叠并行。
- **气泡时间（Bubble）分析**：在前向末尾与反向开头之间仍有一段斜坡式的等待空隙（Bubble）。气泡时间与有效计算时间的比值为：
  $$\frac{\text{Bubble Time}}{\text{Compute Time}} = \frac{n_{\text{stages}} - 1}{n_{\text{micro}}}$$
  （注：若定义为气泡占总训练步时间的比例，则为 $\frac{n_{\text{stages}}-1}{n_{\text{micro}} + n_{\text{stages}} - 1}$）。要让气泡占比足够小，就必须保证微批数量 $n_{\text{micro}}$ 远大于流水线级数 $n_{\text{stages}}$，因此流水线并行需要较大的全局 Batch Size！

### Slide 35：为什么还要用流水线并行？

![Slide 35](/assets/slides/lec08/slide-35.jpg)

既然流水线既有气泡又依赖大 Batch Size，为什么大模型训练仍广泛采用它？核心优势有两点：
1. **显著节省显存**（相比 DDP，参数与激活分布到各阶段，每卡只存 $1/p$ 层）。
2. **极佳的通信特性**（相比 FSDP）：通信量只取决于单层边界的激活值张量大小（$b \times s \times h$），并且只是**点对点（Point-to-Point, Send/Recv）**相邻通信，不需要跨节点全组集合通信。
- **工程放置准则**：通常将流水线并行部署在**较慢的网络链路上（即跨节点 Inter-node InfiniBand/Ethernet）**，以最低的带宽代价换取模型的跨机显存扩展能力。

### Slide 36：流水线性能对 Batch Size 的高度敏感性

![Slide 36](/assets/slides/lec08/slide-36.jpg)

- 图表（横轴为流水线并行度 Pipeline-parallel size $1, 2, 4, 8$，纵轴为单卡实测 TFLOP/s）展示了批大小对气泡掩盖的决定性影响：
  - 当 **Batch size = 128**（橙色菱形线）时，随 PP 从 1 扩到 8，单卡算力仅微弱下降（从 ~175 降至 ~160 TFLOP/s），气泡被充分隐藏；
  - 当 **Batch size = 8**（蓝色圆点线）时，由于 $n_{\text{micro}}$ 太小，气泡急剧膨胀，PP=8 时单卡算力几乎腰斩至 <90 TFLOP/s。

### Slide 37：用通信带宽换取利用率——交错流水线调度（Interleaved 1F1B）

![Slide 37](/assets/slides/lec08/slide-37.jpg)

- 可以通过更精巧的调度模式压低气泡占比，但代价是增加阶段间通信量：
  - 上图是标准 **1F1B（One-Forward-One-Backward）** 调度：每个设备只负责连续的一组层（1 个 stage），在前向热身（Warm-up）后进入“1 次前向 + 1 次反向”的稳态交替。1F1B 的气泡率与 GPipe 相同，但**大幅降低了同时驻留在显存中的在飞微批激活值上限**（从 $m$ 降至 $p$）。
  - 下图是 Megatron-LM 提出的 **交错 1F1B（Interleaved 1F1B / Virtual Pipeline Parallelism）**：给每个设备分配**多个不连续的模型块（Multiple virtual stages, $v$ chunks）**（例如 Device 1 负责第 1 块和第 5 块）。气泡时间缩短为原来的 $1/v$（比值降至 $\frac{p-1}{v \cdot m}$），但微批激活需要在设备环上多绕行 $v$ 圈，通信量放大为 $v$ 倍。

### Slide 38：“零气泡”流水线并行（Zero-Bubble Pipelining, ZB-H1 / ZB-H2）

![Slide 38](/assets/slides/lec08/slide-38.jpg)

- **核心洞察（Qi et al., 2024）**：传统反向传播被当作一个不可分割的黑盒，实际上反向计算包含两个截然不同的部分（见左下角 MLP 计算图）：
  1. **激活梯度反向传播（$B$）**：计算 $\nabla_x L = W^T \nabla_z L$，它处在层间关键依赖链上，必须尽快传给上一层。
  2. **权重梯度计算（$W$）**：计算 $\nabla_W L = \nabla_z L \cdot x^T$，**它只依赖本层的 $\nabla_z L$ 和缓存输入 $x$，完全不阻塞任何其他流水线阶段**，因此 **“可以随时择机执行（can be done whenever）”**！
- **调度效果（右侧 Figure 2 & 3）**：相比传统 1F1B（橙色整块 Backward），**ZB-H1 / ZB-H2** 把 $B$（青色）和 $W$（绿色）解耦，用自由调度的 $W$ 任务精准填满尾部的流水线气泡，甚至在允许微调优化器同步时序下实现理论上的 **零气泡（Zero-Bubble）** 满载运行！

### Slide 39：沿着“宽度”轴的模型并行

![Slide 39](/assets/slides/lec08/slide-39.jpg)

- 流水线并行相当于沿着模型的**深度（层数）**切分，且不可避免地存在依赖等待；如果沿着矩阵的**宽度（隐藏维度）**切分呢？
- **基本矩阵乘法分块观察**：给定矩阵乘 $Y = X \cdot A$，若将 $X$ 按列分块为 $[X_1, X_2]$、将 $A$ 按行分块为 $\begin{bmatrix} A_1 \\ A_2 \end{bmatrix}$（或对应另一组维度的分块），则：
  $$Y = X_1 A_1 + X_2 A_2 = Y_1 + Y_2$$
  两张卡各自独立算出局部和 $Y_1, Y_2$，最后只需一次求和即可得到精确的完整矩阵 $Y$。

### Slide 40：张量并行（Tensor Parallelism）——Megatron-LM 子矩阵切分

![Slide 40](/assets/slides/lec08/slide-40.jpg)

为了避免每一层线性层都做一次昂贵的同步，Megatron-LM 采用经典的**先列切分（Column-wise）再行切分（Row-wise）**的配对策略：
- **第一层（列并行）**：$Y = \text{GeLU}(XA)$，将权重矩阵按列切分为 $A = [A_1, A_2]$ 分给两张 GPU。两张 GPU 均持有完整输入 $X$（前向算子 $f$ 为**恒等映射 Identity**），各自独立算出 $XA_1$ 与 $XA_2$；由于 $\text{GeLU}$ 是逐元素（Element-wise）非线性函数，可以直接在分片上各自计算得到 $Y_1 = \text{GeLU}(XA_1)$ 与 $Y_2 = \text{GeLU}(XA_2)$，**无需通信**！
- **第二层（行并行）**：$Z = \text{Dropout}(YB)$，将权重矩阵按行切分为 $B = \begin{bmatrix} B_1 \\ B_2 \end{bmatrix}$ 分给两张 GPU。两张 GPU 直接把局部 $Y_1, Y_2$ 乘以 $B_1, B_2$ 得到局部和 $Z_1 = Y_1 B_1$、$Z_2 = Y_2 B_2$，随后在算子 $g$ 处做一次 **All-Reduce** 求和即得到完整的 $Z$（之后再执行 Dropout）。
- **前反向共轭性质**：
  - **前向传播**：$f$ 是 Identity，$g$ 是 **All-Reduce**。
  - **反向传播**：梯度回传共轭翻转，$g$ 是 Identity，$f$ 是 **All-Reduce**。

### Slide 41：Transformer 块中的行并行与列并行划分

![Slide 41](/assets/slides/lec08/slide-41.jpg)

在一个标准 Transformer 层中，**（a）MLP** 与 **（b）Self-Attention** 共享完全同构的“列切分 $\rightarrow$ 行切分”设计：
- **列切分（Column-wise）**：
  - 注意力层中的 $Q, K, V$ 投影矩阵（等价于按注意力头 Head 切分，$Q = [Q_1, Q_2], K = [K_1, K_2], V = [V_1, V_2]$，各 GPU 独立算完对应 Head 的 Softmax 与注意力加权和）；
  - MLP 中的升维投影（Up-projection / Gate-projection）。
- **行切分（Row-wise）**：
  - 注意力输出投影矩阵 $W_O$；
  - MLP 中的降维投影（Down-projection）。
- **复制（Replicated）**：LayerNorm / RMSNorm、残差连接、MoE Router 门控等轻量级/跨特征维度的操作在各卡上保持复制（在开启序列并行前）。
- 因此，**每个 Transformer 层在前向包含 2 次 All-Reduce（Attention 后 + MLP 后），反向也包含 2 次 All-Reduce，每层合计 4 次 All-Reduce**。

### Slide 42：什么时候使用张量并行？——节点内极限（$TP \le 8$）

![Slide 42](/assets/slides/lec08/slide-42.jpg)

- 在 GPU 集群上，由于张量并行的每次集合通信都**直接阻塞前反向主计算路径**，通常**仅在单机节点内部使用（最多 8 卡）**，依靠超高带宽、超低延迟的 NVLink/NVSwitch 完成同步。
- 图中柱状图《Throughput Scaling with TP (3B Model)》展示了跨节点强行拉大 TP 的灾难性衰减：
  - TP 从 2 扩到 4：单卡吞吐下降 **-10.8%**；
  - TP 从 4 扩到 8（仍在单机 NVLink 域内）：下降 **-12.2%**，尚可接受；
  - TP 从 8 扩到 16（一旦跨越 InfiniBand 节点边界）：单卡吞吐断崖式暴跌 **-42.7%**；
  - TP 扩到 32：继续暴跌 **-65.6%**，集群几乎全耗在等待通信上。

### Slide 43：张量并行 vs 流水线并行——优缺点量化对比

![Slide 43](/assets/slides/lec08/slide-43.jpg)

- **张量并行优势（Pros）**：
  - **无气泡（No bubble）**：只要互联网络足够快，各卡同步推进，没有空转等待。
  - **框架改动较轻量**：可作为模块包装器（wrapper）嵌入线性层，无需重构复杂的全局微批调度器。
  - **不依赖大 Batch Size**：即使全局 Batch 很小也能维持满载计算效率。
- **张量并行劣势（Cons）**：通信量**远高于**流水线并行：
  - **流水线并行**：每个微批在跨阶段边界仅需传递 $bsh$ 个元素的**点对点（P2P）**激活通信。
  - **张量并行**：每层包含 4 次全组 **All-Reduce**，按环形算法传输量约为：
    $$8 b s h \left(\frac{n_{\text{devices}} - 1}{n_{\text{devices}}}\right)$$
    （注：4 次 All-Reduce $\times$ 每次 $2 \frac{n-1}{n} bsh$ 元素 = $8 bsh \frac{n-1}{n}$）。
- **结论**：只要拥有低延迟、高带宽互联（如单节点 NVLink / NVL72），就优先用张量并行；跨节点则严格克制。

### Slide 44：最后的复杂性——显存是动态的（Activation Memory）

![Slide 44](/assets/slides/lec08/slide-44.jpg)

- 前面的讨论大多聚焦于权重/梯度/优化器等**静态显存**，但实际训练中显存占用是剧烈动态波动的！
- 图中展示了 PyTorch Memory Profiler 绘出的真实训练显存随时间（ms）变化曲线：底部的绿色（`PARAMETER`）和黄色（`OPTIMIZER_STATE`）是平坦不变的基线，但每一次前向–反向迭代都会隆起巨大的红色（`ACTIVATION`）与蓝色（`GRADIENT`）山峰。如果不对激活显存做切分或重计算，这些动态峰值照样会引发 OOM。

### Slide 45：激活显存的真实体量（Korthikanti et al. 2022）

![Slide 45](/assets/slides/lec08/slide-45.jpg)

- 张量并行和流水线并行能够线性削减参数显存，但**激活值显存呢**？
- 图中引用 NVIDIA Megatron-LM 团队 Korthikanti et al. (2022)《Reducing Activation Recomputation in Large Transformer Models》的经典柱状图（覆盖 22B、175B、530B、1T 参数模型，红色虚线为 80GB A100 显存红线）：
  - 在仅使用标准 TP+PP 的基线配置（`baseline`）下，蓝色部分（参数+优化器）已经被压缩到 40GB 左右，但绿色的**激活显存（activation memory）**却高达 60–130 GB，总显存全面突破 80GB 红线（1T 模型逼近 170GB）！
  - 引入本文后续介绍的优化（`present work`）后，激活显存被大幅砍掉，全系列模型总显存稳定压在 60GB 以下。

### Slide 46：每层 Transformer 的激活显存精确核算

![Slide 46](/assets/slides/lec08/slide-46.jpg)

定义符号：$a$ 为注意力头数，$b$ 为微批大小，$h$ 为隐藏层维度，$L$ 为层数，$p$ 为流水线并行度，$s$ 为序列长度，$t$ 为张量并行度，$v$ 为词表大小。如果保存前向过程中的全部中间激活（以 BF16 2 字节存储计）：
$$\text{Activations memory per layer} = sbh \left(34 + 5\frac{as}{h}\right)\text{ bytes}$$
- 其中 **$5\frac{as}{h}$ 项** 来自注意力分数矩阵 $QK^T$ 相关的二次方项（即 $5 a b s^2$ 字节：Softmax 输入/输出、Attention Dropout mask 等，随序列长度 $s$ 呈平方级增长！）。
- 与 **FlashAttention** 或**选择性激活重计算（Selective Activation Recomputation）**一样，这部分计算便宜但极其占显存的 $5\frac{as}{h}$ 项可以直接通过反向时重算来彻底消去，不予保存。

### Slide 47：常规张量并行下的激活显存瓶颈——残留的 $10 sbh$

![Slide 47](/assets/slides/lec08/slide-47.jpg)

在标准张量并行（并行度 $t$）下，注意力与 MLP 内部的矩阵乘中间激活成功缩小为原来的 $1/t$，公式变为：
$$\text{Activations memory per layer} = sbh \left(10 + \frac{24}{t} + 5\frac{as}{ht}\right)$$
- **关键问题**：公式里依然顽固地留着一个**不随 $t$ 缩放的常数项 $10 sbh$**！它来自：
  - 两个 LayerNorm 的输入（共 $4 sbh$）；
  - 两个残差后的 Dropout（共 $2 sbh$）；
  - 注意力层与 MLP 层的输入张量（共 $4 sbh$）。
- 由于这 $10 sbh$ 在所有 TP 卡上**完全冗余复制**，当模型规模与并发增大时，单卡激活显存仍会不断膨胀。

### Slide 48：实现真正的线性显存缩放——序列并行（Sequence Parallelism, SP）

![Slide 48](/assets/slides/lec08/slide-48.jpg)

- **核心观察**：导致那 $10 sbh$ 冗余的算子——LayerNorm、Dropout 以及残差加法——全部都是**沿序列长度维度彼此独立（Pointwise ops over the sequence）**的操作，在 $h$ 维度耦合但在 $s$ 维度毫无耦合！
- **解法（Sequence Parallelism）**：在 LayerNorm 与 Dropout 区域，将激活张量沿**序列轴 $s$** 切分到 $t$ 张 GPU 上（每卡只存 $s/t$ 长度的激活），而在 Attention 与 MLP 区域保持标准的张量并行（切分 $h$ 维度）！
- **零额外通信代价的算子替换**：
  - 把原本标准 TP 在前向的 `Identity` ($f$) + `All-Reduce` ($g$)，替换为 **All-Gather ($g$)**（在进入 TP 区前沿序列维收集齐整段输入）和 **Reduce-Scatter ($\bar{g}$)**（在离开 TP 区后归约并立即按序列维切分回各卡）；
  - 反向传播时两者恰好互换（$\bar{g}$ 变为 All-Gather，$g$ 变为 Reduce-Scatter）。
  - 因为 $\text{All-Reduce} = \text{Reduce-Scatter} + \text{All-Gather}$，**SP 与原始 TP 的总通信字节数完全相同，没有增加哪怕 1 字节的额外通信**！

### Slide 49：激活显存完全随机器数线性缩放的最终公式表

![Slide 49](/assets/slides/lec08/slide-49.jpg)

将张量并行、序列并行与选择性激活重计算（Selective Activation Recomputation，只重算注意力的 $5\frac{as}{ht}$ 部分）组合起来，每层 Transformer 激活显存的演进如下表：

| 并行与优化配置 | 每层 Transformer 激活显存（Bytes） |
| :--- | :--- |
| **无并行（No parallelism）** | $sbh\left(34 + 5\frac{as}{h}\right)$ |
| **张量并行（TP baseline）** | $sbh\left(10 + \frac{24}{t} + 5\frac{as}{ht}\right)$ |
| **张量并行 + 序列并行（TP + SP）** | $sbh\left(\frac{34}{t} + 5\frac{as}{ht}\right)$ |
| **张量并行 + 选择性重计算** | $sbh\left(10 + \frac{24}{t}\right)$ |
| **张量并行 + 序列并行 + 选择性重计算** | $sbh\left(\frac{34}{t}\right)$ |

最终实现了每层激活显存严格按 $1/t$ **完全线性缩放（Full linear scaling）**！

---

## Part 2（续）：专家并行、上下文并行与并行原语总表（Slide 50–55）

### Slide 50：专家并行（Expert Parallelism, EP）

![Slide 50](/assets/slides/lec08/slide-50.jpg)

- 对于混合专家模型（MoE），与其像 TP 那样把单个庞大的矩阵乘法切碎，不如直接把**不同的专家网络（$\text{FFN}_1, \dots, \text{FFN}_E$）分散放置到不同的设备上，通过路由（Route）移动激活值**。
- 如图右侧所示：Device 1 至 Device $E$ 上复制相同的 Attention 与 Norm 层，但每个设备只持有部分专家（如 Device 1 持 $\text{FFN}_1$，Device $E$ 持 $\text{FFN}_E$）。门控（Gating）算出路由目标后，通过一次 **All-to-All Dispatch** 将对应 Token 发送到目标专家所在卡计算，再通过 **All-to-All Combine** 将专家输出按原序汇回各卡继续后续层。

### Slide 51：为什么 MoE 优先选专家并行（EP）而非张量并行（TP）？

![Slide 51](/assets/slides/lec08/slide-51.jpg)

- 针对 MoE 中的 MLP 层，EP 的作用在宏观上类似 TP（都能切分权重与激活，均需要高带宽网络），但 EP 具备四项决定性工程优势（图中引用 NVIDIA Megatron Core 文档 *Guideline 4: Prefer EP over TP for Expert Layers*）：
  1. **更高的 GEMM 矩阵计算效率（Better GEMM efficiency）**：不切分单个专家的权重矩阵，保留更大的局部矩阵尺寸，显著提升 Tensor Core 利用率。
  2. **更低的通信开销（Lower communication）**：对 MoE 层而言，EP 的点对点/All-to-All token 路由通信量低于 TP 的层内 All-Reduce。
  3. **更简单的计算图（Simpler computation graph）**：更容易将专家通信与计算流水线重叠。
  4. **消除局部 Token 重排（Token permutation）**：当设置 `EP = num_experts`（每卡正好放 1 个专家）时，本地不再需要额外的 token 重排开销。
- **实例**：对于 Mixtral 8x7B 模型，实测 **`EP8 × TP1` 显著优于 `EP4 × TP2`**。

### Slide 52：EP 与其他并行策略组合时的复杂性

![Slide 52](/assets/slides/lec08/slide-52.jpg)

- 从理论上，EP 可以与 DP、TP、PP 任意正交组合（如图中来自论文的 4 种组合模式：（a）DP+EP，（b）DP+EP+TP，（c）DP+EP+PP，（d）EP+TP）。
- 但实战中有两个重要制约：
  - DP 通常与 EP 共享副本维度或存在映射约束（常规设置下需协调 token 分组，如共享并行域或保持 $EP$ 与 $DP$ 拓扑对齐，幻灯片指出常见约束中 DP 往往与 EP 切分共享设备组）。
  - **DP 与 TP 之间可能发生不良交互导致利用率下降**（若同时拉高 TP 和 EP 会把每个专家分到的 token 数与矩阵宽度切得太碎）。

### Slide 53：进阶方案——解耦注意力层与专家层的并行度（MoE Parallel Folding）

![Slide 53](/assets/slides/lec08/slide-53.jpg)

- **矛盾根源**：MoE 只替换了 MLP 层，并没有替换 Attention 层（极少数实验架构除外）。这就导致了注意力层与 MLP 层对并行策略的**天然需求冲突**：
  - **Attention 层希望高 TP**（因为 Attention 不能用 EP 切分，长序列或大 KV 只能靠 TP/CP 分摊）；
  - **MoE MLP 层希望低 TP**（宁可用 EP 也不愿把专家矩阵切碎）。
- **解决方案**：Megatron Core 推出了更灵活的 **MoE Parallel Folding（并行折叠）**机制：将网络的两类层解耦为两套独立的进程组网格：
  - **Attention 层**：使用 $\text{TP} \times \text{CP} \times \text{DP} \times \text{PP}$；
  - **MoE 层**：使用 $\text{ETP} \times \text{EP} \times \text{EDP} \times \text{PP}$（独立的专家张量并行 ETP、专家并行 EP 与专家数据并行 EDP）。

### Slide 54：上下文并行 / 环形注意力（Context Parallelism / Ring Attention）

![Slide 54](/assets/slides/lec08/slide-54.jpg)

- 当训练超长上下文（例如 128K 到 1M tokens）时，即便是切分后的序列激活与 KV 缓存依然极其庞大。
- **上下文并行（CP / Ring Attention）**直接沿**长序列维度**将所有激活（包括 Q, K, V 与前馈层中间激活）切分到多张 GPU 上：
  - 如示意图所示，Device 1 与 Device 2 各自仅保存一段 `query block`，并在设备环（Ring）上轮流传递与接力消费 `Key Value Block`；
  - 前向与反向时利用在线 Softmax（类似 FlashAttention 的分块归约），一边用局部 Query 对当前抵达的 KV 块算 Blockwise Attention，一边异步传输下一份 KV 块，实现长文本内存线性切分与通信计算重叠。

### Slide 55：六大 LLM 并行范式全维对比总表

![Slide 55](/assets/slides/lec08/slide-55.jpg)

| 并行方法 | 通信/同步特征 | 每卡参数显存 | 每卡激活/KV 显存 | 主要带宽消耗 | 能否缩放全局 Batch? | 工程易用性 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DDP / ZeRO-1** | 每步梯度 All-Reduce | **无参数缩放**（ZeRO-1 仅分片优化器状态） | 无缩减 | 梯度通信量 $\sim O(\text{params})$ | **是（随 DP 线性）** | 非常高 |
| **FSDP / ZeRO-3** | 梯度/参数增量通信，可与计算重叠 | **$\sim 1/\text{DP}$**（参数/梯度/优化器全切分） | 无缩减 | 参数通信量 $\sim O(\text{params})$，高于 DDP，可重叠 | **是（随 DP 线性）** | 中等 |
| **流水线并行 (PP)** | 层间激活传递，存在**流水线气泡** | **$\sim 1/\text{PP}$** | 取决于流水线在飞微批缓存 | 阶段间点对点激活通信 | 否，但需要足够微批 | 困难 |
| **张量并行 (TP)** | **阻塞式**激活集合通信 | **$\sim 1/\text{TP}$**（针对 TP 切分权重） | 配合 SP 时对应激活按 **$\sim 1/\text{TP}$** 缩减 | 每个 Block 都要做激活尺寸级集合通信 | 否 | 困难 |
| **序列/上下文并行 (SP/CP)** | 每层交换序列分片 / KV 块 | 无缩减 | 序列侧激活与 KV 按 **$\sim 1/\text{SP}$ 或 $1/\text{CP}$** 缩减 | 激活 / KV 通信 | 否 | 困难 |
| **专家并行 (MoE EP)** | 每层 MoE 执行 Token 分发 **All-to-All** | **$\sim 1/\text{EP}$**（仅限专家权重） | 无缩减 | Token 路由 All-to-All | 否，且需每个专家有足够 Token | 困难 |

---

## Part 3：大规模集群上的 3D/4D/5D 并行扩展与前沿模型实战（Slide 56–73）

### Slide 56：模型并行 vs 数据并行的临界点分析（来自 TPU Scaling Book）

![Slide 56](/assets/slides/lec08/slide-56.jpg)

- **关键决定量**：**单卡平均分摊到的全局批大小（Global batch size divided by number of GPUs, $B/N$）**。
- 左下角《TPU Scaling Book》公式表对比了 4 种策略（假设数据并行度 $X$、模型并行度 $Y$，特征维 $D$，FFN 维 $F$）的每层计算量与前反向通信字节数：
  - **DP**：计算 $4BDF/X + 8BDF/X$，通信 $0 + 8DF$（权重梯度）。
  - **FSDP**：计算 $4BDF/X + 8BDF/X$，通信 $4DF + 8DF$。
  - **MP（张量模型并行）**：计算 $4BDF/Y + 8BDF/Y$，通信 $4BD + 4BD$（激活通信，与权重大小 $F$ 无关，只与 $B \cdot D$ 成正比！）。
  - **FSDP + MP**：计算 $4BDF/(XY) + 8BDF/(XY)$，通信 $(4BD/X + 4DF/Y) + (8BD/X + 8DF/Y)$。
- 右侧在 $4 \times 4 \times 4$（64 芯片）Mesh 上的实测性能相图（横轴 $B/N$，纵轴 $\text{FLOPs time} / \text{Comms time}$，$10^0$ 以上为算力受限的计算高效区）：
  - 当 **$B < 400$** 时：任何方案都处于通信瓶颈（No scheme works）；
  - 当 **$400 < B < 850$** 时：**只有混合 FSDP + MP** 能够跨过 $10^0$ 成为算力受限；
  - 当 **$B > 850$** 时：混合 FSDP+MP 与纯 FSDP 均能进入计算高效区。

### Slide 57：“3D（4D）并行”——将所有范式组合起来的黄金法则

![Slide 57](/assets/slides/lec08/slide-57.jpg)

文献与工业界总结出的极简组合经验法则（Rules of thumb）：
1. **首先，扩充模型并行直到整个模型（含激活）能塞进显存**：
   - 在**单机节点内**使用 **张量并行 / 专家并行**（最多用到单机 GPU 数，如 8 卡）；
   - 若单机仍装不下，**跨节点**使用 **流水线并行**（或者视网络带宽情况改用 ZeRO-3 / FSDP）。
2. **然后，把剩余的所有 GPU 全部用来做数据并行**：
   - 用 **Data Parallel（配合 ZeRO-1 或 FSDP）** 吃满整个集群的剩余显卡以扩展算力；
   - 如果单卡批大小太小，通过**梯度累积（Gradient Accumulation）**在本地多跑几个微批再同步，以增大有效 Batch Size 换取更高的通信计算比。
- 右侧 3D 并行结构图直观展示了 2 个 DP Rank（Rank 0 与 Rank 1）内部各含 3 个跨节点的 Pipeline Stage（Stage 0/1/2，分别负责网络第 0–7、8–15、16–23 层），每个 Stage 内部再按 MP-0~MP-3 做 4 路张量并行，而两个 DP Rank 之间对应的 MP 切片通过垂直的 ZeRO 通道同步梯度与优化器。

### Slide 58：NVIDIA Megatron Core 当前官方推荐准则

![Slide 58](/assets/slides/lec08/slide-58.jpg)

幻灯片整理了 NVIDIA Megatron Core 文档的五大工程指南（分为基础三原则与进阶两原则）：
- **基础原则（The "basics"）**：
  - **Guideline 1：最小化模型并行，最大化数据并行**——在避免 OOM 的前提下尽量压低 TP/EP/PP；开启 `--use-distributed-optimizer`（即 ZeRO-1）切分优化器状态以释放更多显存给 DP。
  - **Guideline 2：将 EP 与 TP 通信限制在 NVLink 域内**——确保 $EP \times TP$ 落入单节点（通常 8 GPU）；超过单机规模时优先加 PP 而非跨节点拉大 TP/EP（除非像 DeepSeek-V3 那样专门设计 `1F1B A2A Overlap` 掩盖跨节点 EP 通信）。
  - **Guideline 3：使用流水线并行（PP）进行多节点扩展**——当 $PP \ge 2$ 时开启虚拟流水线并行（VPP / 交错 1F1B，`--num-layers-per-virtual-pipeline-stage`）以压低气泡。
- **进阶原则（Plus more advanced "extras"）**：
  - **Guideline 4：在专家层优先使用 EP 而非 TP**（更优 GEMM 效率、更低通信、更易重叠，且 `EP = num_experts` 时消除局部 token 重排）。
  - **Guideline 5：长序列训练开启上下文并行（CP）**——当序列长度 $\ge 8\text{K}$ tokens 时启用 `--context-parallel-size`，关键在于通信与计算的重叠。

### Slide 59：Megatron-LM 经典扩缩配置表（Narayanan et al., 2021）

![Slide 59](/assets/slides/lec08/slide-59.jpg)

来自经典论文《Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM》的 1.7B 到 1T（1008B）参数模型缩放实验表（最右侧手动标注了对应的 DP Size）：

| 参数量 (B) | 头数 | 隐藏维 $h$ | 层数 $L$ | TP | PP | DP | 总 GPU 数 | Batch Size | 单卡算力 (TFLOP/s) | 理论峰值占比 | 总算力 (PFLOP/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1.7 | 24 | 2304 | 24 | 1 | 1 | 32 | 32 | 512 | 137 | 44% | 4.4 |
| 3.6 | 32 | 3072 | 30 | 2 | 1 | 32 | 64 | 512 | 138 | 44% | 8.8 |
| 7.5 | 32 | 4096 | 36 | 4 | 1 | 32 | 128 | 512 | 142 | 46% | 18.2 |
| 18.4 | 48 | 6144 | 40 | 8 | 1 | 32 | 256 | 1024 | 135 | 43% | 34.6 |
| 39.1 | 64 | 8192 | 48 | 8 | 2 | 32 | 512 | 1536 | 138 | 44% | 70.8 |
| 76.1 | 80 | 10240 | 60 | 8 | 4 | 32 | 1024 | 1792 | 140 | 45% | 143.8 |
| 145.6 | 96 | 12288 | 80 | 8 | 8 | 24 | 1536 | 2304 | 148 | 47% | 227.1 |
| 310.1 | 128 | 16384 | 96 | 8 | 16 | 15 | 1920 | 2160 | 155 | 50% | 297.4 |
| 529.6 | 128 | 20480 | 105 | 8 | 35 | 9 | 2520 | 2520 | 163 | 52% | 410.2 |
| 1008.0 | 160 | 25600 | 128 | 8 | 64 | 6 | 3072 | 3072 | 163 | 52% | 502.0 |

- **规律总结**：TP 首先随模型增大升至 8，随后封顶在 8（节点内卡数上限）；接着通过不断拉大 PP 使大模型装入显存；在总 GPU 上限下，最大模型对应的 DP 逐渐缩减至 $DP=6$，但单卡硬件利用率反而因大矩阵高算术强度而从 44% 稳步提升至 **52%**！

### Slide 60：精心调校的 3D 并行实现接近线性的算力扩展

![Slide 60](/assets/slides/lec08/slide-60.jpg)

- 再次回顾 Megatron-LM 论文 Figure 10：在固定全局 Batch Size 下扩展 GPU 数量（从 ~700 扩至 >2000 GPU），采用 3D 并行（**PTD-P**，橙色线）的单卡吞吐量几乎保持水平一条直线（flat utilization），实现了近似完美的**线性加速比**；而无模型并行的纯 **ZeRO-3**（蓝色线）单卡吞吐大幅下滑。

### Slide 61：64 卡规模下 $TP = 8$ 往往是最优甜点

![Slide 61](/assets/slides/lec08/slide-61.jpg)

- 图中展示 Megatron-LM 论文 Figure 13（在 64 张 A100 GPU 上训练 162.2B 参数 GPT 模型，横轴为 `(PP, TP)` 组合 `(2, 32), (4, 16), (8, 8), (16, 4), (32, 2)`）：
  - 无论在 Batch size = 32 还是 128 下，单卡吞吐都在 **`(PP=8, TP=8)`**（即 8 个跨节点流水线阶段 $\times$ 单机内部 8 路张量并行）处达到最高峰值！
  - `TP > 8` 会因跨节点 All-Reduce 撞上 InfiniBand 带宽墙而暴跌；`TP < 8` 则导致单阶段 PP 过多、气泡率上升且单卡权重切分不足。

### Slide 62：激活重计算能通过释放显存“赚回本”

![Slide 62](/assets/slides/lec08/slide-62.jpg)

- 尽管激活重计算（Activation Recomputation / Checkpointing）在反向传播时会多出约 33% 的前向重算工作量，但图的对比显示（$t=8, p=16$ 配置）：
  - 不开激活重计算（橙色线）虽然在相同小 Batch（1–8）下速度略快，但 Batch 刚到 **8** 就直接 OOM 无法继续增大；
  - 开启激活重计算（蓝色线）省出的大量显存使得微批/全局 Batch Size 可以一直拉高到 **256**，最终将流水线气泡充分打平，整体吞吐量（sequences/second）飙升至不开重计算上限的 **2 倍**！

### Slide 63：前沿模型实战案例 1——Dolma / OLMo（7B 与 65B）

![Slide 63](/assets/slides/lec08/slide-63.jpg)

- 节选自 OLMo/Dolma 论文第 3.1 节《Distributed Training Framework》：
  - 使用 PyTorch **FSDP（ZeRO-3）**，在 7B 规模上每卡微批达 4096 tokens，全局批大小约 4M tokens（2048 样本 $\times$ 2048 序列长度）；OLMo-65B 采用 Batch Size Warmup（从 2M tokens 逐步翻倍至 16M tokens）。
  - 混合精度设置：除 Softmax 等数值敏感算子保持 FP32 外，主计算使用 `bfloat16`；分片权重与局部优化器状态保留全精度（FP32），仅在前向/反向物化整块参数时转为 BF16，梯度在全精度下归约。
- **简评**：对于 7B 级别的模型，单机或少量节点通过 FSDP 即可轻松容纳，无需复杂 PP/TP。

### Slide 64：前沿模型实战案例 2——DeepSeek 与 DeepSeek-V3

![Slide 64](/assets/slides/lec08/slide-64.jpg)

- **早期 DeepSeek（图中截自 DeepSeek 论文 2.4 节 Infrastructures）**：基于幻方自研轻量框架 **HAI-LLM**，集成了 DP + TP + SP + 1F1B PP，配合 FlashAttention 与 **ZeRO-1**（仅切分优化器状态），并将最后微批的反向计算与 ZeRO-1 Reduce-Scatter 重叠，以及 GEMM 与 SP 的 All-Gather/Reduce-Scatter 重叠；BF16 计算、FP32 梯度累加，并通过 CUDA 核内原位（in-place）Cross-Entropy 避免大词表 logits 爆显存。
- **DeepSeek-V3（671B MoE）**：采用 **PP=16**、**EP=64（跨 8 个节点）** 与 **ZeRO-1**（**完全不使用 TP，TP=1**）；针对跨节点 EP 巨大的 All-to-All 通信，首创 **DualPipe / 1F1B A2A Overlap** 将调度通信与前反向计算深度重叠。

### Slide 65：前沿模型实战案例 3——Yi 与 Yi-Lightning

![Slide 65](/assets/slides/lec08/slide-65.jpg)

- **Yi 系列（截自论文 Performance and Cost Efficiency）**：采用 **ZeRO-1 + TP + PP**（3D 并行组合）以完全规避激活重计算带来的额外算力损耗并压低流水线气泡；同时结合 FlashAttention/JIT 算子融合减少全局访存，并采用拓扑感知资源分配（Topology-aware ranking）减少 Fat-Tree 交换机跨层通信。
- **Yi-Lightning (2025)**：演进为 MoE 架构后，用 **专家并行（EP）** 替代了传统的张量并行（TP）。

### Slide 66：前沿模型实战案例 4——Llama 3 405B（最高 16,384 张 H100）

![Slide 66](/assets/slides/lec08/slide-66.jpg)

图表展示 Meta **Llama 3.1 405B** 预训练三阶段的精确 4D 并行配置：

| 训练阶段 | GPUs | TP | CP | PP | DP | 序列长度 | Batch/DP | Tokens/Batch | 单卡 TFLOP/s | BF16 MFU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 1 (小 Batch 起步) | 8,192 | 8 | 1 | 16 | 64 | 8,192 | 32 | 16M | 430 | **43%** |
| Stage 2 (主预训练) | 16,384 | 8 | 1 | 16 | 128 | 8,192 | 16 | 16M | 400 | **41%** |
| Stage 3 (长上下文 128K) | 16,384 | 8 | **16** | 16 | **8** | **131,072** | 16 | 16M | 380 | **38%** |

- **网络感知维度排列规则（Network-aware parallelism configuration）**：Llama 3 论文明确提出将并行维度严格按 **`[TP, CP, PP, DP]`** 由内向外排列：
  - 最内层（**TP**）要求最高带宽与最低延迟，因此严格约束在同一台 8 卡服务器（NVLink 域）内部；
  - 次内层（**CP**）在 128K 长上下文阶段开启（$CP=16$），跨越少量高带宽互联节点；
  - 较外层（**PP**）跨越较多节点但仅做点对点通信；
  - 最外层（**DP / FSDP**）容忍多跳网络高延迟，因为可通过异步预取权重与梯度归约将通信掩盖在计算之后。

### Slide 67：Llama 3 405B 万卡集群工程现实——高频硬件故障

![Slide 67](/assets/slides/lec08/slide-67.jpg)

- **重要工程旁注**：在 16,384 卡规模下，硬件故障不再是偶发异常，而是日常常态！
- 图中（Llama 3 论文 Table 5）统计了 54 天预训练期间导致训练意外中断的根因分布（约 **78%** 的中断归因于确认或疑似硬件问题）：
  - 故障 GPU（Faulty GPU）：148 次（30.1%）
  - GPU HBM3 显存故障：72 次（17.2%）
  - 软件 Bug：54 次（12.9%）
  - 网络交换机/线缆：35 次（8.4%）
  - 宿主机非计划维护：32 次（7.6%）
  - 其余还包括 GPU SRAM（19 次）、GPU 系统处理器（17 次）、网卡 NIC（7 次）、NCCL 看门狗超时（7 次）、静默数据损坏 Silent Data Corruption（6 次）等。万卡训练必须配套极快速的自动化故障隔离、健康检查与异步 Checkpoint 恢复系统。

### Slide 68：前沿模型实战案例 5——Gemma 2（2B / 9B / 27B，TPU 训练）

![Slide 68](/assets/slides/lec08/slide-68.jpg)

- Google **Gemma 2** 在 TPU Pod（TPUv4 / v5e / v5p）上训练，使用 **ZeRO-3 + MP（TP+SP）+ DP**：
  - **2B 模型**：TPUv5e $2 \times 16 \times 16$（512 芯片），512 路数据复制，1 路模型切分。
  - **9B 模型**：TPUv4 $8 \times 16 \times 32$（4,096 芯片），1024 路数据复制，4 路模型切分。
  - **27B 模型**：TPUv5p $8 \times 24 \times 32$（6,144 芯片），768 路数据复制，8 路模型切分。
- 同时结合类似 ZeRO-3 的优化器状态切分；超出单 Pod 规模时通过 **Pathways** 在数据中心网络上完成数据副本归约，并基于 **JAX 单控制器（Single controller）+ GSPMD 自动分区器 + MegaScale XLA 编译器** 完成全自动并行切分。

### Slide 69：前沿模型实战案例 6——Mixtral 8x22B（Megatron 文档配置）

![Slide 69](/assets/slides/lec08/slide-69.jpg)

来自 NVIDIA Megatron Core 文档的 MoE 典型配置表：
- **Mixtral 8x7B**（64 GPUs）：`TP=1, PP=4, CP=1, EP=8`（$EP=8$ 正好对应 8 个专家），推测 $DP=2$。
- **Mixtral 8x22B**（256 GPUs）：`TP=4, PP=4, CP=1, EP=8`，因此推测 $DP = 256 / (4 \times 4 \times 8) = 2$（注：幻灯片上计算组合共 256 GPU）。
- **DeepSeek-V3**（671B，1024 GPUs 配置示例）：`TP=2, PP=16, CP=1, EP=64`（覆盖 256 个专家的大规模 MoE）。

### Slide 70：前沿模型实战案例 7——Nemotron 3 Super 120B-A12B（长上下文扩展阶段）

![Slide 70](/assets/slides/lec08/slide-70.jpg)

- 节选自 **Nemotron 3 Super 120B-A12B** 技术报告的长上下文扩展（Long-Context Phase, LC-Phase）部分：
  - 在 1M（$1,048,576$）上下文长度上进行连续预训练（CPT，先在 1M 训 34B tokens，再在 1M 与 4K 交替训 17B tokens），学习率恒定 $4.5 \times 10^{-6}$，全局 Batch Size 为 16。
  - 运行在 **GB200** 集群上，采用 **`TP=2, PP=0(1), CP=64, EP=64`**。由于 GB200 NVL72 拥有 72 卡高带宽 NVLink 域以及巨大的长文本激活显存压力，该阶段动用了高达 **64 路上下文并行（CP=64）** 与 **64 路专家并行（EP=64）**，而 TP 仅保持为 2。

### Slide 71：前沿模型实战案例 8——Qwen 3（235B-A22B 与 30B-A3B）

![Slide 71](/assets/slides/lec08/slide-71.jpg)

- 左侧表格（Megatron 官方配置）与右侧硬件性能参考表展示了 **Qwen 3** 两大 MoE 模型的典型并行配比：
  - **Qwen3-30B-A3B**（Pretrain / Full SFT / LoRA）：`TP=1, PP=1, EP=8`，总计 **8 GPUs**（单机节点内即可完成全流程，主要依靠 EP=8）。
  - **Qwen3-235B-A22B**（Pretrain / Full SFT / LoRA）：`TP=2, PP=8, EP=32`，总计 **512 GPUs（64 节点）**（注：按 `TP=2, PP=8, EP=32` 乘积正好 $2 \times 8 \times 32 = 512$，或视 DP/EDP 折叠而定）。
  - 右侧表格补充了 DeepSeek-V3 与 Qwen3 在 H100 / B200 / GB200 / GB300 上的典型配置与 MFU 表现（例如 GB200/GB300 上可压低 TP 至 1、依靠 HybridEP 做 EP32–64 与 PP2–4）。

### Slide 72：代表性大模型并行配置全景总表

![Slide 72](/assets/slides/lec08/slide-72.jpg)

| 模型 | DP | TP / SP | EP | PP | CP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek** | ?? (ZeRO-1) | 1 | 8 | 16 | ?? |
| **DeepSeek-V3** | ?? (ZeRO-1) | 1 | 64 | 16 | ?? |
| **Yi** | ?? (ZeRO-1) | $>0$ | 1 | $>0$ | ?? |
| **Llama 3 405B** | 128 | 8 | 0 | 16 | 1 (长文本阶段为 16) |
| **Gemma 2** | 768 | 8 | 0 | 0 | 0 |
| **Mixtral 8x22B (Megatron)** | 2 | 4 | 8 | 4 | 1 |
| **Nemotron 3 120B (长上下文)** | ?? | 2 | 64 | ?? | 64 |
| **Qwen 3 (Megatron)** | ?? | 2 | 32 | 8 | 1 |

- **三大通用规律（Patterns）**：
  1. **TP 几乎总是 $\le 8$**（严格锁死在节点内高速 NVLink 域，MoE 模型甚至压缩至 TP=1 或 2）。
  2. **EP 可以扩展到很大（如 32–64）**，但工程调度与通信重叠（如 1F1B A2A Overlap）实现难度高。
  3. **长上下文阶段依赖大 CP**（如 Llama 3 的 CP=16、Nemotron 3 的 CP=64）。

### Slide 73：全讲总结

![Slide 73](/assets/slides/lec08/slide-73.jpg)

- 超越单机单卡算力与显存极限，必须依靠**多 GPU、多节点（Multi-GPU, Multi-node）**分布式并行。
- 没有任何单一策略能够独立解决所有瓶颈，前沿大模型训练往往**需要同时组合数据并行、流水线并行、张量/序列并行（以及 MoE 专家并行 / 长上下文并行）**。
- 只要紧扣硬件互联拓扑与计算/通信比，就能总结出**简洁、可解释的经验法则**来精准设计 3D/4D/5D 并行配比。
