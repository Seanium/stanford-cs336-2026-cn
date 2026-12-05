---
title: L7–L8：集合通信与分布式并行训练（DDP/ZeRO/TP/PP）
---

当单张 GPU 的算力与 HBM 容量撞上千亿参数模型的双墙时，分布式并行训练成为唯一出路。本精学版将 Lecture 7（集合通信与分布式原语实战）与 Lecture 8（多维并行系统理论与前沿集群拓扑）拆解为 **5 个递进模块**：先建立硬件带宽层级与集合通信代数，再通过公式推导与交互实验吃透 DDP/ZeRO/FSDP、TP/SP、PP 与 EP/CP，最终掌握为真实 GPU 集群设计 3D/4D/5D 并行拓扑的量化方法。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 硬件层级与集合通信</div>
    <p>从 HBM (8 TB/s) → NVLink (1.8 TB/s) → InfiniBand (50 GB/s)，理解为何 AllReduce = ReduceScatter + AllGather 是带宽下界。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. DDP 与 ZeRO 1–3 / FSDP</div>
    <p>拆解 16 B/参数静态显存账本，量化对比 DDP/ZeRO-1/2 (2Ψ 通信) 与 ZeRO-3/FSDP (3Ψ 通信) 的显存压缩收益。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. TP/SP、PP、EP 与 CP</div>
    <p>按宽度、深度、专家与序列维度切分模型：推导 TP 通信临界点、SP 零增量激活压缩、PP 气泡占比与 Zero-Bubble 调度。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 3D/4D/5D 集群实战</div>
    <p>掌握先装入显存（机内 TP/EP + 跨机 PP/CP）再扩 DP 的两步法则，拆解 Llama 3 405B 与 DeepSeek-V3 真实拓扑。</p>
  </div>
</div>

---

## 模块一：硬件带宽层级与集合通信的带宽下界

<div markdown="1" class="intuition-box">
<div class="box-label">核心系统直觉</div>

L5–L6（单卡优化）与 L7–L8（多卡并行）面对的是同一个物理约束：**计算单元（ALU / Tensor Core）远快于数据搬运通道**。

- **芯片内**：L1/SRAM → HBM（B200 为 8 TB/s），靠算子融合（Fusion）与分块（Tiling）降低访存；
- **单机多卡**：NVLink / NVSwitch（8 卡全互联，B200 NVLink 5.0 达 1.8 TB/s；GB200 NVL72 将全互联域扩展至 72 卡）；
- **跨机多节点**：InfiniBand / RoCE 通过 **RDMA 绕开 CPU 内核**，单链路约 50 GB/s（比机内 NVLink 慢一个数量级以上）。

因此，**任何高频率、阻塞式的集合通信（TP / EP）必须锁在机内高速域，而低频或点对点通信（PP / DP）才适合跨越机间网络。**
</div>

![现代 GPU 节点与多机集群互联层级：机内 NVLink/NVSwitch 全互联域与机间 InfiniBand/RDMA 交换网络](/assets/images/gpu-node-overview.png)

### <span class="step-badge">Step 1</span> 集合通信原语与 `AllReduce = ReduceScatter + AllGather`

在分布式进程组中，共有 `world_size` $= W$ 个设备，编号为 `rank` $\in \{0, \dots, W-1\}$。

![分布式进程组中的 Rank 与 World Size 拓扑模型](/assets/images/ranks.png)

除基础单端原语（`Broadcast`、`Scatter`、`Gather`、`Reduce`）外，大语言模型分布式训练的四大主力原语是：
- **`AllGather`**：将每张卡上的 $1/W$ 分片收集并拼接，使**所有卡**获得完整张量（用于 FSDP 收集权重、TP/SP 拼回完整序列）。
- **`ReduceScatter`**：对每张卡上完整的局部张量按分片求和，并只将第 $r$ 个分片的规约结果存入 Rank $r$（用于 ZeRO/FSDP 梯度归约并直接分片）。
- **`AllReduce`**：所有卡获得完全相同的全局规约结果，**严格等价于先做 `ReduceScatter` 再做 `AllGather`**。
- **`AllToAll`**：每张卡向其他每张卡发送各自专属分片（负载均衡时即全局矩阵转置），是 MoE 专家并行（EP）路由 Token 的专用原语。

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · Ring-Collective 通信量与总线带宽（Bus Bandwidth）</div>

假设每张卡持有大小为 $S$ 字节的张量，将 $W$ 张卡连成单向逻辑环（Ring），并把张量均分为 $W$ 个块（每块大小 $S/W$）：

1. **阶段一（Ring ReduceScatter）**：经过 $W - 1$ 步，每步每张卡向下一个邻居发送 1 块并接收上一邻居的 1 块同时累加。第 $W-1$ 步结束时，每张卡恰好持有 1 块完整的全局求和结果。单卡发送字节数为：

$$
V_{\text{RS}} = (W - 1) \cdot \frac{S}{W} = \frac{W - 1}{W} S
$$

2. **阶段二（Ring AllGather）**：同样经过 $W - 1$ 步，每张卡把自己那块完整求和结果沿环转发 $W-1$ 次，使所有卡拿到全部 $W$ 块。单卡发送字节数同样为：

$$
V_{\text{AG}} = \frac{W - 1}{W} S
$$

3. **Ring AllReduce 总通信量**：两阶段串联，每张卡发送的总字节数为：

$$
V_{\text{AR}} = V_{\text{RS}} + V_{\text{AG}} = 2 \cdot \frac{W - 1}{W} S
$$

当 $W$ 较大时，$\frac{W-1}{W} \to 1$，意味着无论集群扩大到多少张卡，在带宽受限区（消息足够大）每张卡执行一次 AllReduce 的传输量恒趋近于 **$2S$**（发送 $2S$、接收 $2S$）。因此 NCCL 基准测试定义实测总线带宽为：

$$
\text{BusBW}_{\text{AR}} = \frac{2(W - 1) S}{W \cdot t_{\text{AR}}}, \qquad \text{BusBW}_{\text{RS}} = \frac{(W - 1) S}{W \cdot t_{\text{RS}}}
$$

在 Lecture 7 的 Modal 4-GPU NVLink 实测中，对 $400\text{ MiB}$ 张量执行 `all_reduce` 耗时 `1.38–1.60 ms`，代入上式测得 **366–426 GB/s**；对 $1.6\text{ GiB}$ 输入执行 `reduce_scatter` 耗时 `2.39–2.61 ms`，测得 **450–490 GB/s**。
</div>

---

## 模块二：数据并行（DDP）与 ZeRO 1–3 / FSDP 显存通信推导

数据并行沿 **Batch 维度**将 $B$ 个样本均分给 $N_d$ 张卡。每卡独立执行前向与反向计算，再同步梯度。

![数据并行（Data Parallelism）：Batch 切分与跨卡梯度同步](/assets/images/data-parallelism.png)

### <span class="step-badge">Step 2</span> 静态显存 $16\Psi$ 账本与 DDP → ZeRO 1–3 演进

在标准混合精度 AdamW 训练中（参数量为 $\Psi$），若不切分状态，单卡必须同时保存 5 份张量，共 **$16\Psi$ 字节**：
- BF16 权重：$2\Psi$；
- BF16 梯度：$2\Psi$；
- FP32 主权重副本（Master Weights）：$4\Psi$；
- FP32 Adam 一阶矩 $m_t$ 与二阶矩 $v_t$：$4\Psi + 4\Psi = 8\Psi$（与 Master Weights 合称优化器状态 $K\Psi$，$K=12$）。

*（注：若采用纯 BF16 训练配 Kahan Summation，仅保留 FP32 Master Weights，则总静态显存降至 $12\Psi$ 字节：2B 权重 + 2B 梯度 + 8B 优化器状态。）*

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · DDP / ZeRO-1 / ZeRO-2 / ZeRO-3 静态显存与通信量（$2\Psi$ vs $3\Psi$）</div>

设数据并行度为 $N_d$，忽略 $\frac{N_d-1}{N_d} \approx 1$ 边缘因子，记单次完整参数（BF16，大小 $2\Psi$ 字节）的半步集合通信（`ReduceScatter` 或 `AllGather`）为 **$\Psi$ 单位参数量**（即 $2\Psi$ 字节流量）：

1. **Naïve DDP**：
   - 每卡存储：完整权重 + 完整梯度 + 完整优化器状态 $= 16\Psi$ 字节。
   - 每步通信：反向完成后对梯度执行 1 次 `AllReduce` $= \text{RS}(\Psi) + \text{AG}(\Psi) = \mathbf{2\Psi}$。
2. **ZeRO Stage 1（优化器状态分片 $P_{os}$）**：
   - 仅将 $12\Psi$ 优化器状态切分给 $N_d$ 卡：每卡静态显存 $= \left(4 + \frac{12}{N_d}\right)\Psi$。
   - 每步通信：梯度 `ReduceScatter`（$\Psi$）$\to$ 本地更新 $1/N_d$ 参数 $\to$ 参数 `AllGather`（$\Psi$），合计 **$\mathbf{2\Psi}$**。**与 DDP 通信量完全相等，属于“零通信增量”的免费显存优化！**
3. **ZeRO Stage 2（优化器状态 + 梯度分片 $P_{os+g}$）**：
   - 反向逐层计算，算完一层梯度即 `ReduceScatter` 给目标 Rank 并立即释放非本卡梯度分片：每卡静态显存 $= \left(2 + \frac{14}{N_d}\right)\Psi$。
   - 每步通信：梯度逐层 `ReduceScatter`（合计 $\Psi$）+ 参数 `AllGather`（$\Psi$）$= \mathbf{2\Psi}$。
4. **ZeRO Stage 3 / FSDP（全状态分片 $P_{os+g+p}$）**：
   - 连同权重一起按 $1/N_d$ 分片：每卡静态显存实现完美线性压缩 $= \mathbf{\frac{16\Psi}{N_d}}$。
   - 每步通信：
     - 前向逐层 `AllGather` 收集权重（合计 $\Psi$），算完立即释放非本卡权重；
     - 反向逐层**再次 `AllGather`** 收集权重（合计 $\Psi$），算完梯度立即 `ReduceScatter`（合计 $\Psi$）并释放；
     - 本地更新本卡 $1/N_d$ 参数（无需额外同步）。
     - 总通信量 $= \Psi + \Psi + \Psi = \mathbf{3\Psi}$（仅为 DDP 的 **$1.5\times$**，且可通过双流预取 Prefetch 与计算高度重叠）。
</div>

### 交互实验：实时对比 DDP / ZeRO 1–3 单卡静态显存与通信量

拖动下方模型参数量 $\Psi$ 与数据并行卡数 $N_d$，观察在标准 16 B/param 混合精度下，四档数据并行策略的单卡显存变化与 $N_d$ 增大时的边际收益（特别注意 ZeRO-1 与 ZeRO-2 存在 $4\Psi$ 和 $2\Psi$ 的下界平台，唯有 ZeRO-3 随 $N_d$ 线性归零）：

<div class="interactive-widget" data-widget="cs336-parallel-mem"></div>

### <span class="step-badge">Step 3</span> DDP 通信隐藏：从朴素同步到分桶异步重叠

即便总通信量固定为 $2\Psi$，工程实现方式也会带来数倍的步耗时差异：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Naïve DDP（逐参数同步）</h4>
    <p>反向全部结束后，循环对每个参数单独调用 <code>all_reduce(..., async_op=False)</code>。存在数百次小包通信延迟且通信完全暴露在关键路径上。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>Bucketed Overlapped DDP（工业标配）</h4>
    <p>按反向就绪顺序将参数打成 25 MB 连续梯度桶；通过 <code>register_post_accumulate_grad_hook</code> 在每个桶满时立即发起 <code>async_op=True</code> 异步 <code>all_reduce</code>，将前序桶的通信完全隐藏在浅层反向计算之下。</p>
  </div>
</div>

---

## 模块三：张量并行（TP）与序列并行（SP）的通信临界与激活压缩

数据并行有两道硬边界：（1）数据并行度不能无限增大全局 Batch Size（超过 Critical Batch Size 后收敛效率骤降）；（2）哪怕使用 FSDP，单卡仍必须容纳完整单样本的**激活显存**。模型并行通过切分权重并通信激活突破这两道墙。

![张量并行（Tensor Parallelism）：沿矩阵宽度切分并同步局部输出](/assets/images/tensor-parallelism.png)

### <span class="step-badge">Step 4</span> Megatron-LM 列并行 + 行并行与计算-通信阈值推导

Megatron-LM 在每个 Attention 和 MLP 块内采用**列并行（Column-Parallel）接行并行（Row-Parallel）**配对：
- **列并行**：$W_Q, W_K, W_V$ 与 MLP Up/Gate 矩阵按列切分，由于非线性激活 $\sigma$ 逐元素可分，中间**零通信**；
- **行并行**：$W_O$ 与 MLP Down 矩阵按行切分，局部乘加结果通过一次 `AllReduce` 求和。

每个 Transformer 层在前向包含 2 次 `AllReduce`（Attention 后 1 次 + MLP 后 1 次），反向包含 2 次 `AllReduce`，合计每层 **4 次 `AllReduce`**。

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · TP 的计算-通信比与 NVLink 约束阈值</div>

考虑单个标准 Transformer 块（隐藏维度 $h$，MLP 中间维度 $4h$，BF16 精度每元素 2 字节，局部批大小 $b$、序列长度 $s$，设总 Token 数 $T = b \cdot s$），使用 $N_{tp}$ 路张量并行：

1. **单层前向矩阵乘计算量（单卡）**：
   - Attention 投影（$Q, K, V, O$ 共 4 个 $h \times h$ 矩阵）：$4 \times 2 T h^2 = 8 T h^2$ FLOPs；
   - MLP 投影（$h \to 4h \to h$）：$2 \times (2 T \cdot 4 h^2) = 16 T h^2$ FLOPs；
   - 忽略注意力点积项，每层前向总计算约 $24 T h^2$，均分到每卡为：

$$
\text{FLOPs}_{\text{fwd, per-GPU}} = \frac{24 \, T h^2}{N_{tp}}
$$

   若硬件有效算力为 $F$（FLOPs/s），则单层前向计算耗时 $t_{\text{comp}} = \frac{24 \, T h^2}{N_{tp} F}$。

2. **单层前向通信耗时（2 次 AllReduce）**：
   每次 `AllReduce` 输入张量字节数为 $2 T h$（BF16），由模块一的 Ring 公式，单次传输字节数为 $2 \cdot \frac{N_{tp}-1}{N_{tp}} \cdot (2Th)$；2 次 `AllReduce` 总计每卡传输 $8 T h \frac{N_{tp}-1}{N_{tp}}$ 字节（注意：前向+反向 4 次合计 $16 T h \frac{N_{tp}-1}{N_{tp}}$ 字节，对应 Lecture 8 中以元素数记的 $8 b s h \frac{N_{tp}-1}{N_{tp}}$）。设单向互联带宽为 $B_{\text{link}}$，则单层前向通信耗时为：

$$
t_{\text{comm}} = \frac{8 T h}{B_{\text{link}}} \cdot \frac{N_{tp}-1}{N_{tp}}
$$

3. **计算-通信时间比（关键判据）**：
   注意 $T = b \cdot s$ 在带宽受限项中竟然**分子分母约去**！

$$
\frac{t_{\text{comp}}}{t_{\text{comm}}} = \frac{24 T h^2 / (N_{tp} F)}{8 T h (N_{tp}-1) / (N_{tp} B_{\text{link}})} = \frac{3 \, h}{N_{tp} - 1} \cdot \frac{B_{\text{link}}}{F}
$$

   **代入 H100 真实硬件参数检验**（设有效 BF16 算力 $F \approx 500\text{ TFLOPS}$，Llama-3 70B 隐藏维 $h = 8192$）：
   - **机内 NVLink**（单向 $B_{\text{link}} \approx 450\text{ GB/s}$），取 $N_{tp} = 8$：

   $$
   \frac{t_{\text{comp}}}{t_{\text{comm}}} = \frac{3 \times 8192}{7} \times \frac{450 \times 10^9}{500 \times 10^{12}} \approx 3.16
   $$

   通信开销约占计算的 $1/3.16 \approx 32\%$（再结合异步重叠可进一步压缩），仍可高效运行。
   - **跨机 InfiniBand**（单向 $B_{\text{link}} \approx 50\text{ GB/s}$），若盲目扩到 $N_{tp} = 16$：

   $$
   \frac{t_{\text{comp}}}{t_{\text{comm}}} = \frac{3 \times 8192}{15} \times \frac{50 \times 10^9}{500 \times 10^{12}} \approx 0.164
   $$

   **通信耗时变成计算的 $6\times$ 以上**，集群利用率暴跌至不足 15%！

4. **为什么 $B \cdot S$（Token 数）依然存在下界门槛？**
   上述带宽公式假设消息足够大、处于带宽受限区。若考虑固定网络延迟 $\alpha$ 与 GPU Tensor Core 饱和所需的算术强度（Roofline 拐点），当微批次 Token 数 $T = b \cdot s$ 过小时（例如 $b \cdot s < 256$）：（a）单卡矩阵维度 $T \times (h/N_{tp})$ 落入 HBM 访存受限区，有效算力 $F$ 暴跌；（b）`AllReduce` 退化为延迟受限（$\alpha$-bound），必须保证 $2 T h \gg \alpha \cdot B_{\text{link}}$ 且 $T$ 足以打满 Tensor Core，TP 才能发挥预期效率。
</div>

### <span class="step-badge">Step 5</span> 激活显存拆解与序列并行（SP）的零增量压缩

仅开启 TP 无法线性压缩所有激活显存。结合 Korthikanti et al. (2022) 与 FlashAttention：

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · 从 $sbh(34 + 5as/h)$ 到全线性 $34sbh/t$</div>

1. **原始 Transformer 单层激活（BF16，字节）**：

$$
M_{\text{full}} = s b h \left(34 + \frac{5 a s}{h}\right)
$$

   其中 $5 a s^2 b$ 源自显式存储 $Q K^\top$ 注意力矩阵、Softmax 输出与 Attention Dropout 掩码。
2. **引入 FlashAttention**：片上 SRAM 分块计算且反向重算注意力权重，彻底消除二次项 $\frac{5as}{h}$：

$$
M_{\text{Flash}} = 34 s b h
$$

3. **仅开启 $t$-路张量并行（TP）**：
   Attention 和 MLP 矩阵乘内部激活（$24 s b h$）按 $1/t$ 切分，但 **LayerNorm（$4sbh$）、Dropout（$2sbh$）与两个子块入口激活（$4sbh$）** 在每卡完整冗余：

$$
M_{\text{TP}} = s b h \left(10 + \frac{24}{t}\right)
$$

4. **开启 TP + 序列并行（SP）**：
   这 $10sbh$ 全是沿序列维度独立的逐点操作。将它们沿序列维切分为 $s/t$，并把原来 TP 块出口的 `AllReduce` 拆分为：
   - 离开 TP 块时做 **`ReduceScatter`**（规约并沿序列切分回 $s/t$）；
   - 进入下一个 TP 块前做 **`AllGather`**（恢复完整序列 $s$）。
   由于 $\text{RS} + \text{AG} = \text{AllReduce}$，**通信总量严格不变**，而每卡激活显存降至完美线性缩放：

$$
M_{\text{TP+SP}} = \frac{34 s b h}{t}
$$
</div>

---

## 模块四：流水线并行（PP）气泡推导与 EP / CP 扩展

![流水线并行（Pipeline Parallelism）：按层切分并采用微批次重叠各 Stage 计算](/assets/images/pipeline-parallelism.png)

流水线并行沿**模型深度**切分为 $P$ 个 Stage，仅在 Stage 边界通过点对点通信传递大小仅 $2 b_{\text{micro}} s h$ 字节的激活张量——带宽消耗极低，非常适合**跨节点 InfiniBand / RoCE 链路**。但它的核心系统挑战是**流水线气泡（Bubble）**。

### <span class="step-badge">Step 6</span> GPipe / 1F1B / Interleaved / Zero-Bubble 气泡公式推导

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · 流水线气泡占比（Bubble Fraction）</div>

设流水线共有 $P$ 个 Stage，每个全局 Batch 切分为 $M$ 个微批次。记单个微批次在单个 Stage 上的前向时间为 $t_f$、反向时间为 $t_b$（通常 $t_b \approx 2 t_f$）。

1. **GPipe 与标准 1F1B 的气泡占比**：
   - 每个微批次在单张卡上的有效计算时间为 $t_f + t_b$，因此单卡总有效计算时间为 $T_{\text{ideal}} = M (t_f + t_b)$。
   - **启动阶段（Warmup）**：第 $P-1$ 号 Stage 必须等待第 1 个微批次穿过前 $P-1$ 个 Stage，产生 $(P-1) t_f$ 的空闲；
   - **排空阶段（Cooldown）**：最后一个微批次的反向梯度从 Stage $P-1$ 传回 Stage 0，使 Stage $P-1$ 等设备额外等待 $(P-1) t_b$ 的空闲；
   - 因此每个训练步的总气泡时间为 $T_{\text{bubble}} = (P-1)(t_f + t_b)$，总墙钟时间为 $T_{\text{total}} = (M + P - 1)(t_f + t_b)$。
   - 气泡占总时间比例（Bubble Fraction）与气泡/有效计算比分别为：

$$
f_{\text{bubble}} = \frac{T_{\text{bubble}}}{T_{\text{total}}} = \frac{P - 1}{M + P - 1}, \qquad \frac{T_{\text{bubble}}}{T_{\text{ideal}}} = \frac{P - 1}{M}
$$

   *推论*：要将气泡控制在 $20\%$ 以下，必须满足 $\frac{P-1}{M+P-1} \le 0.2 \implies M \ge 4(P-1)$。
   *1F1B 相对 GPipe 的收益*：两者气泡占比完全相同，但 GPipe 需缓存全部 $M$ 个微批的激活，而 **1F1B 在稳态严格交替执行 1 次前向 + 1 次反向，将单卡峰值在途微批激活数从 $M$ 压降至 $P$**（与 $M$ 解耦！）。

2. **Interleaved 1F1B（每卡 $v$ 个虚拟阶段）**：
   将模型切分为 $v \cdot P$ 个更小的块，循环分配给 $P$ 张卡（每卡持 $v$ 块不连续层）。单块计算时间缩小为 $(t_f + t_b)/v$，因此总有效计算时间仍为 $M(t_f + t_b)$，但启动/排空气泡缩短 $v\times$ 至 $\frac{P-1}{v}(t_f + t_b)$：

$$
f_{\text{bubble}}^{\text{interleaved}} = \frac{(P - 1)/v}{M + (P - 1)/v} = \frac{P - 1}{v M + P - 1}
$$

   代价是微批次需在卡间多穿梭 $v\times$ 次，**点对点激活通信量增加 $v\times$**（典型的以带宽换利用率）。

3. **Zero-Bubble Pipelining（ZB-H1 / ZB-H2）**：
   反向传播对矩阵 $Y = X W$ 的梯度实际包含两个独立步骤：
   - **$B$（激活梯度）**：$\nabla_X L = \nabla_Y L \cdot W^\top$，位于跨 Stage 关键路径上，必须尽快传给上游 Stage；
   - **$W$（权重梯度）**：$\nabla_W L = X^\top \cdot \nabla_Y L$，**没有任何跨 Stage 依赖**，只需在本卡参数更新前算完即可！
   因此调度器优先推进所有 $F$ 和 $B$ 以打通关键路径，将 $W$ 动态填入原本的 Warmup/Cooldown 气泡空隙中，理论上可将流水线气泡压降至 **接近 0**。
</div>

### <span class="step-badge">Step 7</span> MoE 专家并行（EP）、上下文并行（CP）与激活重计算

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>专家并行（EP）与注意力解耦</h4>
    <p>MoE 将不同专家分散在 $N_{ep}$ 卡上，用 <code>All-to-All</code> 路由 Token，避免高 TP 将稀疏专家切碎为低效 Skinny GEMM。Megatron-Core 将 Attention 网格 <code>(TP, CP, DP)</code> 与 MoE 网格 <code>(ETP, EP, EDP)</code> 解耦；DeepSeek-V3 直接采用 <code>TP=1, EP=64, PP=16</code> 并通过 DualPipe 将跨节点 All-to-All 完全隐藏。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>上下文并行（CP / Ring Attention）</h4>
    <p>长上下文扩窗阶段（64K–1M）沿序列维全层切分，Attention 计算时采用 Ring Attention 在环上传递 KV 块并与 FlashAttention 重叠，激活与 KV 显存按 $1/N_{cp}$ 线性下降（如 Llama 3 Stage 3 与 Nemotron 3 <code>CP=64</code>）。</p>
  </div>
</div>

> **激活重计算（Activation Checkpointing）的反直觉收益**：全重计算以约 $33\%$ 额外 FLOPs 换取每层仅存输入激活（$2sbh$）；选择性重计算仅重算高显存低 FLOPs 算子（Softmax/Dropout/Norm/激活函数）。在多维并行中，重计算腾出的显存往往允许大幅提高 Micro-batch Size，反而使 GEMM 利用率上升、PP 气泡骤降，实现**净吞吐不降反升**。

---

## 模块五：3D / 4D / 5D 拓扑设计法则与前沿集群蓝图

<div markdown="1" class="takeaway">
**集群拓扑设计两步黄金法则（Lecture 8）**

1. **先装进显存（Fit Memory）**：
   - **机内 NVLink 域优先用 TP+SP（或 MoE 用 EP）**，上限通常锁死在单机卡数（$\text{TP} \le 8$）；
   - 单机装不下时，**跨节点加 PP**（慢速网络首选）或 **FSDP/ZeRO-3**（中等规模/高带宽集群）；
   - 超长上下文阶段加 **CP**；激活紧张时加**选择性重计算**。
2. **再吃满集群（Scale Out）**：
   - 将剩余所有 GPU 交给 **DP（默认至少开启 ZeRO-1）**；
   - 若单卡微批次偏小导致气泡或通信占比高，使用**梯度累积**拉大有效全局 Batch Size。
</div>

### 真实万卡集群配置速查

| 前沿模型 | 集群 / 架构 | 核心并行配方（DP / TP / EP / PP / CP） | 关键设计启示 |
| --- | --- | --- | --- |
| **Llama 3 405B** | 16,384× H100 (Dense) | `DP=128 (FSDP), TP=8, PP=16, CP=1→16` | 机内锁死 TP=8，跨机 PP=16；长上下文阶段动态切大 CP；万卡高频故障容错至关重要 |
| **DeepSeek-V3** | H800 集群 (MoE 671B-A37B) | `ZeRO-1, TP=1, EP=64 (8节点), PP=16` | 彻底放弃 TP，用 64 路跨节点 EP + DualPipe 1F1B 隐藏 All-to-All 通信 |
| **Nemotron 3 120B** | 长上下文 MoE | `TP=2, EP=64, CP=64` | 超长上下文 MoE 同时将 CP 与 EP 拉到 64，极低 TP |
| **Qwen 3 235B-A22B** | MoE | `TP=2, PP=8, EP=32` | 轻量 TP 配合大 EP + 中等 PP |

---

## 定量自测思考题

{% details 思考题 1：8× A100 80 GB 节点上 13B 模型的 ZeRO 显存与单步通信耗时核算 %}
假设我们在单机 **8× A100 80 GB**（NVLink 单向有效总线带宽 $B_{\text{bus}} = 250\text{ GB/s}$）上使用标准混合精度 AdamW（**16 B/参数**）训练一个 $\Psi = 13\text{ B}$ 参数的稠密模型，分别采用 Naïve DDP、ZeRO-1、ZeRO-2 与 ZeRO-3 (FSDP)：
1. 计算四种方案下每张卡的**静态显存**（单位 GB，采用 $1\text{ GB} = 10^9\text{ B}$），哪些方案连静态状态都装不下？
2. 分别估算 DDP/ZeRO-1 与 ZeRO-3 每训练步的**纯通信耗时**（假设权重与梯度均以 BF16 即 2 B/参数通信，忽略延迟项与计算重叠）。

**参考解答**：
1. **单卡静态显存**（$N_d = 8$，$\Psi = 13 \times 10^9$）：
   - **Naïve DDP**：$16\Psi = 16 \times 13 = \mathbf{208\text{ GB}}$（远超 80 GB，OOM）；
   - **ZeRO-1**：$(4 + 12/8)\Psi = 5.5 \times 13 = \mathbf{71.5\text{ GB}}$（勉强装下静态状态，但仅剩 ~8.5 GB 给激活与碎片，极易 OOM）；
   - **ZeRO-2**：$(2 + 14/8)\Psi = 3.75 \times 13 = \mathbf{48.75\text{ GB}}$（可留出 ~31 GB 给激活）；
   - **ZeRO-3 / FSDP**：$(16/8)\Psi = 2.0 \times 13 = \mathbf{26.0\text{ GB}}$（留出 ~54 GB 给大微批次激活，最充裕）。
2. **每步纯通信耗时**（BF16 参数张量大小 $S = 2\Psi = 26\text{ GB}$，环因子 $\frac{N_d-1}{N_d} = \frac{7}{8} = 0.875$）：
   - **DDP / ZeRO-1 / ZeRO-2**（$2\Psi$ 通信，即 $2 \times \frac{7}{8} \times 26 = 45.5\text{ GB}$）：

$$
t_{\text{DDP/Z1}} = \frac{45.5\text{ GB}}{250\text{ GB/s}} = \mathbf{182\text{ ms}}
$$

   - **ZeRO-3 / FSDP**（$3\Psi$ 通信，即 $3 \times \frac{7}{8} \times 26 = 68.25\text{ GB}$）：

$$
t_{\text{FSDP}} = \frac{68.25\text{ GB}}{250\text{ GB/s}} = \mathbf{273\text{ ms}}
$$

   在实际训练中，FSDP 通过前向/反向逐层异步预取（Prefetch）可将绝大部分 273 ms 隐藏在计算时间之下。
{% enddetails %}

{% details 思考题 2：张量并行跨节点为何崩溃？定量对比 TP=8（机内）与 TP=16（跨机） %}
考虑一个隐藏维度 $h = 8192$、MLP 中间维度 $4h$ 的稠密 Transformer 层，在 H100 上以有效算力 $F = 500\text{ TFLOPS}$ 执行前向计算。已知机内 NVLink 有效带宽为 $400\text{ GB/s}$，跨节点 InfiniBand 有效带宽为 $50\text{ GB/s}$。
1. 利用模块三推导的公式 $\frac{t_{\text{comp}}}{t_{\text{comm}}} = \frac{3 h}{N_{tp}-1} \cdot \frac{B_{\text{link}}}{F}$，分别计算机内 $N_{tp}=8$ 与跨机 $N_{tp}=16$ 时的计算-通信比；
2. 通信占总时间（无重叠情形下 $\frac{t_{\text{comm}}}{t_{\text{comp}} + t_{\text{comm}}}$）的比例分别是多少？如果把隐藏维翻倍到 $h = 16384$，跨机 $N_{tp}=16$ 是否依然严重受限于通信？

**参考解答**：
1. **计算-通信时间比**：
   - **机内 $N_{tp}=8$**（$B_{\text{link}} = 400\text{ GB/s}$）：

$$
\frac{t_{\text{comp}}}{t_{\text{comm}}} = \frac{3 \times 8192}{7} \times \frac{400 \times 10^9}{500 \times 10^{12}} \approx 3510.9 \times 0.0008 = \mathbf{2.81}
$$

   - **跨机 $N_{tp}=16$**（$B_{\text{link}} = 50\text{ GB/s}$）：

$$
\frac{t_{\text{comp}}}{t_{\text{comm}}} = \frac{3 \times 8192}{15} \times \frac{50 \times 10^9}{500 \times 10^{12}} \approx 1638.4 \times 0.0001 = \mathbf{0.164}
$$
2. **无重叠通信占比**：
   - 机内 $N_{tp}=8$：$\frac{1}{1 + 2.81} \approx \mathbf{26.2\%}$（结合 async TP/GEMM-RS 重叠后可压至 10% 以内）；
   - 跨机 $N_{tp}=16$：$\frac{1}{1 + 0.164} \approx \mathbf{85.9\%}$（绝大部分时间在等网络！）；
   - 即使将 $h$ 翻倍至 $16384$，跨机 $N_{tp}=16$ 的计算-通信比也仅升至 $0.328$，通信占比仍高达 **75.3%**。这从数学上严格解释了为何工业界（包括 Llama 3 405B）几乎总是把 $\text{TP}$ 限制在单机 NVLink 域内（除非使用 GB200 NVL72 这类大 NVLink 域）。
{% enddetails %}

{% details 思考题 3：16-Stage 流水线并行气泡核算（GPipe/1F1B vs Interleaved 1F1B） %}
参考 Llama 3 405B 的流水线深度 $P = 16$：
1. 在标准 1F1B 调度下，分别计算微批次数 $M = 16$ 与 $M = 64$ 时的气泡占比 $f_{\text{bubble}}$；
2. 若在 $M = 16$ 的较小批次下改用虚拟阶段数 $v = 4$ 的 **Interleaved 1F1B**，气泡占比降至多少？它付出什么系统代价？
3. 如果想在标准 1F1B 下把气泡占比严格压到 $\le 10\%$，最少需要多少个微批次 $M$？

**参考解答**：
1. **标准 1F1B 气泡占比** $f_{\text{bubble}} = \frac{P-1}{M + P - 1}$：
   - 当 $M = 16$ 时：$f_{\text{bubble}} = \frac{15}{16 + 15} = \frac{15}{31} \approx \mathbf{48.4\%}$（将近一半算力浪费！）；
   - 当 $M = 64$ 时：$f_{\text{bubble}} = \frac{15}{64 + 15} = \frac{15}{79} \approx \mathbf{19.0\%}$。
2. **Interleaved 1F1B**（$v = 4, M = 16$）：

$$
f_{\text{bubble}}^{\text{interleaved}} = \frac{P - 1}{v M + P - 1} = \frac{15}{4 \times 16 + 15} = \frac{15}{79} \approx \mathbf{19.0\%}
$$

   在保持小批次 $M=16$ 不变的前提下，气泡占比直接等效于将微批数扩大 $4\times$！代价是：（a）跨 Stage 的点对点激活通信量增加 **$4\times$**；（b）峰值激活缓存略高于标准 1F1B（约增至 $P(1 + 1/v)$）。
3. **压至 $\le 10\%$ 所需最小微批数**：

$$
\frac{15}{M + 15} \le 0.10 \implies M + 15 \ge 150 \implies M \ge \mathbf{135}
$$
   这也是为何超大规模流水线训练必须配合大全局 Batch Size（或改用 Interleaved / Zero-Bubble / DualPipe）的根本原因。
{% enddetails %}

{% details 思考题 4：为 64 张 H100 80 GB 集群设计 70B 稠密模型的 3D 并行拓扑 %}
你拥有一个 **8 节点 × 8 卡 H100 80 GB（共 64 卡）** 的集群（机内 NVLink，机间 InfiniBand），需要以 BF16 混合精度（16 B/参数）训练一个 **70B 稠密 Transformer**（$L = 80$ 层，$h = 8192$，序列长度 $s = 8192$），全局 Batch Size 为 512 条序列（4M tokens/step）。
1. 按照两步黄金法则设计合理的 $(N_{tp}, N_{pp}, N_{dp})$ 组合（说明是否开启 SP 与 ZeRO-1）；
2. 核算你所选方案下每张卡的**静态显存**（含 ZeRO-1 切分）与 **1F1B 流水线气泡占比**（假设每卡微批次大小 $b_{\text{micro}} = 1$）。

**参考解答**：
1. **拓扑设计**：
   - 模型总静态显存为 $70 \times 16 = 1120\text{ GB}$。单机 8 卡总显存仅 $640\text{ GB}$，无法单机容纳，必须跨节点切分。
   - **机内优先 TP+SP**：设 $N_{tp} = 8$（吃满单机 NVLink 域，且同步开启 **SP** 线性压缩激活显存）。
   - **跨节点选 PP**：还剩 8 个节点。由于 $L = 80$ 层可被 $4$ 或 $8$ 整除，且单卡显存 80 GB 需要为激活预留充足空间：
     - 若选 $N_{pp} = 4$，则剩 $N_{dp} = \frac{64}{8 \times 4} = 2$（配合 **ZeRO-1**）。每 Stage 负责 $80/4 = 20$ 层。
     - *(备选对比：若选 $N_{pp} = 8, N_{dp} = 1$，气泡更大；若选 $N_{pp} = 2, N_{dp} = 4$ 配 ZeRO-1，静态显存 $= \frac{70}{16}(4 + 12/4) = 30.6\text{ GB}$，同样极具竞争力，实际中需比较 $N_{pp}=2$ 与 $N_{pp}=4$ 的激活峰值。下面以 **TP=8, PP=4, DP=2 + SP + ZeRO-1** 为例核算。)*
2. **显存与气泡核算（TP=8, PP=4, DP=2 + SP + ZeRO-1）**：
   - **每卡模型分片参数量**：$\Psi_{\text{local}} = \frac{70\text{ B}}{N_{tp} \cdot N_{pp}} = \frac{70}{32} = 2.1875\text{ B}$。
   - **每卡静态显存（开启 ZeRO-1，$N_d = 2$）**：

$$
M_{\text{static}} = \Psi_{\text{local}} \left(4 + \frac{12}{N_d}\right) = 2.1875 \times (4 + 6) = \mathbf{21.88\text{ GB}}
$$

     单卡 80 GB 显存还剩余约 **58 GB** 供激活显存使用（开启选择性激活重计算后，每层仅需极小激活，1F1B 下 4 个在途微批次轻松装下）。
   - **每个 DP 副本的微批次数 $M$**：全局 Batch 512 均分给 $N_{dp} = 2$ 份副本，每份需处理 256 条序列；在 $b_{\text{micro}} = 1$ 时，$M = 256$。
   - **1F1B 流水线气泡占比**：

$$
f_{\text{bubble}} = \frac{P - 1}{M + P - 1} = \frac{4 - 1}{256 + 4 - 1} = \frac{3}{259} \approx \mathbf{1.16\%}
$$
   气泡几乎可以忽略不计，同时 TP 严格锁在机内 NVLink、PP 仅在 4 节点间做 P2P 通信、DP=2 在 256 微批次梯度累积后仅同步一次梯度，是一个高度均衡的高 MFU 3D 并行方案。
{% enddetails %}
