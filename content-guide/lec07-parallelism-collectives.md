Lecture 7 是整个 CS336 系统模块（Unit 2）从**单卡微架构（L05–L06）跃迁至大规模多机集群训练（L07–L08）**的关键枢纽。本精学指南从硬件存储/互联带宽金字塔出发，严格推导 $\alpha\text{–}\beta$ 通信模型下的 Ring AllReduce 带宽利用率公式 $2\frac{P-1}{P}$，证明 DDP **梯度分桶（Gradient Bucketing）** 如何同时消除 $O(L \cdot \alpha)$ 延迟与暴露通信时间，并以 $16\Psi$ 静态显存账本为核心，逐项推演 **ZeRO-1 / ZeRO-2 / ZeRO-3（FSDP）** 的显存压缩比、$2\Psi$ 与 $3\Psi$ 通信代价、Prefetch 流水线调度以及 `cpu_offload` 的 PCIe 带宽陷阱。

---

## 知识定位与硬件互联金字塔

无论是单卡内的 Triton 算子融合，还是跨越数百个机柜的集合通信，大模型系统性能分析始终围绕同一组物理约束展开：**算力核心（Tensor Core）与数据存储位置之间的带宽与延迟落差**。

![现代数据中心 GPU 节点与集群互联架构](/assets/images/gpu-node-overview.png)

将单卡片上存储与多机集群网络并置对比，可以量化出跨越不同拓扑边界时的**带宽悬崖（Bandwidth Cliff）**：

| 硬件层级 | 通信域 | 代表介质 / 协议 | 典型单卡有效带宽 | 典型延迟 ($\alpha$) | 适用的主要并行策略 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L1 / SMEM** | SM 内部 | 片上 SRAM | $\sim 30\text{–}60\text{ TB/s}$ | $\sim 20\text{–}30\text{ ns}$ | Triton Tiling / FlashAttention |
| **HBM** | 单卡内部 | HBM3e（B200 / H100） | $8\text{ TB/s}$（B200） / $3.35\text{ TB/s}$（H100） | $\sim 100\text{–}200\text{ ns}$ | 算子融合、Activation Checkpoint |
| **节点内互联** | 8 卡/节点（NVL72 为 72 卡） | **NVLink 5.0 + NVSwitch** | **$1.8\text{ TB/s}$ 双向**（$900\text{ GB/s}$ 单向） | $\sim 1\text{–}3\;\mu\text{s}$ | **张量并行（TP）**、节点内 FSDP |
| **PCIe 总线** | GPU ↔ CPU / NIC | PCIe 5.0 / 7.0 x16 | $64\text{ GB/s}$（Gen5） / $242\text{ GB/s}$（Gen7） | $\sim 1\text{–}5\;\mu\text{s}$ | CPU Offload（极易成为瓶颈） |
| **Pod 内跨节点** | 256 节点/Pod | **InfiniBand NDR / RoCEv2 (RDMA)** | $\sim 50\text{ GB/s}$（400 Gbps） | $\sim 2\text{–}10\;\mu\text{s}$ | **数据并行（DDP / ZeRO）**、流水线并行（PP） |
| **跨 Pod 以太网** | 跨集群/数据中心 | 标准 TCP/IP Ethernet | $\sim 0.2\text{–}12.5\text{ GB/s}$ | $> 50\text{–}200\;\mu\text{s}$ | 慢速跨地域同步（经由 CPU 内核协议栈） |

### 为什么 RDMA（InfiniBand / RoCE）是跨节点训练的硬性前提？

```text
传统以太网 TCP/IP 路径（每次传输均需经过双端 CPU 内核）：
  GPU_0 HBM ──PCIe──▶ CPU_0 Kernel Socket Buffer ──CPU组TCP包──▶ NIC_0 Ring Buffer
                                                                       │ (Ethernet)
  GPU_1 HBM ◀─PCIe── CPU_1 Kernel Socket Buffer ◀──CPU解TCP包── NIC_1 Ring Buffer

GPUDirect RDMA 路径（InfiniBand / RoCEv2，完全旁路 CPU 与 OS 内核）：
  GPU_0 HBM ◀════PCIe════▶ HCA / RDMA NIC_0 ◀═══IB / RoCE═══▶ HCA / RDMA NIC_1 ◀════PCIe════▶ GPU_1 HBM
```

<div class="callout" markdown="1">
<strong>核心系统定律（计算-显存-通信三元权衡）：</strong>
从 HBM（$8\text{ TB/s}$）到 NVLink（$1.8\text{ TB/s}$）再到跨节点 InfiniBand（$0.05\text{ TB/s}$），每跨出一级拓扑边界，可用带宽便骤降 $4\times$ 到 $36\times$。因此分布式并行设计的第一铁律是<strong>拓扑感知映射（Topology-Aware Mapping）</strong>：通信最频繁、张量粒度最细、且处于关键路径上的并行维度（如张量并行 TP）必须锁死在 NVLink 域内；通信仅发生在步末或微批次边界的维度（如 DDP / ZeRO / PP）才可外溢至 InfiniBand。
</div>

---

## 集合通信原语与 α–β 性能模型推导

![分布式进程 Rank 与 World Size 拓扑示意](/assets/images/ranks.png)

在软件层，`torch.distributed` 通过 `Rank`（设备索引 $0, \dots, P-1$）与 `World Size`（设备总数 $P$）组织集合通信。理解性能上限的标准数学工具是 **Hockney $\alpha\text{–}\beta$ 通信模型**：单次发送 $m$ 字节消息的耗时为：

$$
T_{\text{msg}}(m) = \alpha + \frac{m}{\beta}
$$

其中 $\alpha$ 为端到端启动与传输延迟（Latency，单位 $\text{s}$），$\beta$ 为单向链路带宽（Bandwidth，单位 $\text{Bytes/s}$）。

### Ring AllReduce 数学推导与 $2\frac{P-1}{P}$ 带宽效率证明

设集群有 $P$ 张 GPU 组成逻辑环（Rank $r$ 向 Rank $(r+1) \bmod P$ 发送数据，同时从 Rank $(r-1) \bmod P$ 接收数据），每张 GPU 持有待归约张量 $X^{(r)}$，总大小为 $M$ 字节。将其均分为 $P$ 个连续切片（Chunk），每个切片大小为 $M / P$ 字节。

**第一阶段：Ring Reduce-Scatter（共 $P-1$ 步）**
- 在第 $k \in \{0, \dots, P-2\}$ 步中，Rank $r$ 将自己当前正在累加的第 $(r - k) \bmod P$ 号切片发送给下游邻居 $(r+1) \bmod P$，同时接收上游邻居 $(r-1) \bmod P$ 发来的第 $(r - k - 1) \bmod P$ 号切片，并在本地执行规约累加（`+=`）。
- 经过 $P - 1$ 步后，每张 GPU 都**精确拥有某一个切片的完整全局求和结果**（例如 Rank $r$ 拥有切片 $(r + 1) \bmod P$ 的最终和），且该切片大小为 $M / P$ 字节。
- **阶段耗时**：
  $$
  T_{\text{RS}}(M, P) = (P - 1)\left(\alpha + \frac{M}{P\beta}\right) = (P - 1)\alpha + \frac{P - 1}{P} \cdot \frac{M}{\beta}
  $$

**第二阶段：Ring All-Gather（共 $P-1$ 步）**
- 每张 GPU 将自己持有的那份已完成归约的切片（$M / P$ 字节）沿环传递 $P - 1$ 跳，直接覆盖写入下游邻居的对应切片槽位（无需加法运算）。
- 经过 $P - 1$ 步后，所有 $P$ 张 GPU 均获得全部 $P$ 个完整归约切片，即完成全量 `AllReduce`。
- **阶段耗时**：
  $$
  T_{\text{AG}}(M, P) = (P - 1)\left(\alpha + \frac{M}{P\beta}\right) = (P - 1)\alpha + \frac{P - 1}{P} \cdot \frac{M}{\beta}
  $$

**合并总耗时与关键恒等式**：

$$
T_{\text{AllReduce}}(M, P) = T_{\text{RS}} + T_{\text{AG}} = 2(P - 1)\alpha + \mathbf{2 \cdot \frac{P - 1}{P}} \cdot \frac{M}{\beta}
$$

由此可严密推导出 `lecture_07.py` 中 `all_reduce()` 基准测试脚本（第 324–328 行）的带宽计算公式：
1. **单卡发送量（也是单卡接收量）**：$2 \cdot \frac{P - 1}{P} M$ 字节；
2. **全集群 $P$ 条链路累计搬运字节数**：$P \times 2 \cdot \frac{P - 1}{P} M = 2(P - 1)M$ 字节，对应源码 `sent_bytes = size_bytes * 2 * (world_size - 1)`；
3. **除以全集群总链路时间** `total_duration = world_size * duration`，即得到单卡物理链路的**有效总线带宽（Bus Bandwidth, `busbw`）**：
   $$
   \text{BW}_{\text{bus}} = \frac{2(P - 1)M}{P \cdot \Delta t} = 2\frac{P - 1}{P} \cdot \underbrace{\frac{M}{\Delta t}}_{\text{algbw}}
   $$

### 为什么大张量看 Ring，中小张量看 Tree？

- **大张量区（Bandwidth-bound，$M \gg 2 P^2 \alpha \beta$）**：延迟项 $2(P-1)\alpha$ 可忽略，Ring AllReduce 的链路带宽利用率为理想渐近值 $\frac{P-1}{P} \to 1$（例如 $P=8$ 时达 $87.5\%$）。此时不论 $P$ 如何增大，物理瓶颈完全由单卡出口链路带宽 $\beta$ 决定。
- **中小张量区（Latency-bound）**：Ring 算法需要串行执行 $2(P-1)$ 跳，延迟项随 $P$ 线性膨胀（$O(P\alpha)$），在百卡/千卡规模下延迟灾难性恶化；而 **Double Binary Tree（双二叉树）** 算法将树高压缩为 $O(\log P)$，把延迟降至 $O(\alpha \log P)$，同时通过两棵互补二叉树实现全双工带宽利用。因此 NCCL 会在运行期根据张量大小与集群规模动态切换 Tree 与 Ring。

---

## DDP 梯度分桶与反向计算重叠的延迟分析

![数据并行（Data Parallelism）沿 Batch 维度切分示意](/assets/images/data-parallelism.png)

设神经网络包含 $L$ 个参数张量，总梯度字节数为 $M$（BF16 下 $M = 2\Psi$），第 $l$ 层的反向传播算力耗时为 $t_{\text{bwd}, l}$，全模型反向传播总计算时间为 $T_{\text{bwd}} = \sum_{l=1}^L t_{\text{bwd}, l}$。我们来对比四种 DDP 同步架构在 $\alpha\text{–}\beta$ 模型下的端到端步长耗时。

### 四种 DDP 通信调度架构的数学对比

1. **Naïve 逐张量同步 DDP（`lecture_07.py` 原型逻辑）**
   - 等 `loss.backward()` 全部结束后，循环对每个参数调用同步 `dist.all_reduce(p.grad)`：
     $$
     T_{\text{step}}^{\text{naive}} = T_{\text{fwd}} + T_{\text{bwd}} + \underbrace{L \cdot 2(P-1)\alpha}_{\text{O(L·}\alpha\text{) 延迟惩罚}} + \frac{2(P-1)}{P} \cdot \frac{M}{\beta}
     $$
   - 致命缺陷：既有 $L$ 次网络与 Kernel 启动延迟（对现代 Transformer 上百个 RMSNorm/Bias 小张量极其致命），又完全没有与反向计算重叠。

2. **Flat Gradients 展平 DDP**
   - 反向结束后用 `torch._utils._flatten_dense_tensors` 将 $L$ 个梯度拷贝拼成 1 个大张量后同步：
     $$
     T_{\text{step}}^{\text{flat}} = T_{\text{fwd}} + T_{\text{bwd}} + 2(P-1)\alpha + \frac{2(P-1)}{P} \cdot \frac{M}{\beta} + T_{\text{flatten/unflatten}}
     $$
   - 消除了 $O(L \cdot \alpha)$ 延迟，但整个通信过程依然完全暴露在 `backward()` 之后。

3. **逐张量异步 Hook 重叠（Per-Tensor Async Overlap）**
   - 注册 `register_post_accumulate_grad_hook`，第 $l$ 层梯度一旦就绪立即在 NCCL Stream 发起 `async_op=True` 的异步 `all_reduce`，使其与第 $l-1$ 层的反向计算并发执行。
   - **隐藏隐患**：虽然实现了计算-通信重叠，但恢复了 $L$ 次独立小通信的 $O(L \cdot \alpha)$ 启动延迟；更糟的是，小张量处于 $\alpha\text{–}\beta$ 曲线的延迟主导区，远不能吃满 NVLink / IB 带宽，导致通信队列排队堵塞并拖累流同步。

4. **梯度分桶（Gradient Bucketing，PyTorch `DDP` 标准解）**
   - 将 $L$ 个参数按**反向传播触发顺序（即网络从深层到浅层的逆序）**划分为 $K = \lceil M / B \rceil$ 个连续桶（典型容量 $B = 25\text{ MB}$），使得 $K \ll L$（例如 7B 模型 $M=14\text{ GB}$、$L \approx 300$ 个张量，若 $B=25\text{ MB}$，仅分桶为，准确地说若设 $B=25\text{ MB}$ 则 $K=560$ 反而大？注意对 7B 模型 $14\text{ GB} / 25\text{ MB} = 560$ 个桶大于 $L=300$！这里正说明**单个大矩阵如 `MLP up_proj` 若大于 $B$ 会单独成桶，而数百个零碎的 LayerNorm/Bias/小矩阵才会被合并成少数大桶**，实际总桶数 $K \le L$ 且所有零碎小包全部被合并消除！）。
   - **重叠与隐藏条件证明**：当桶 $k$ 的最后一个参数梯度算完时，NCCL Stream 启动该桶的异步 `AllReduce`；与此同时 Compute Stream 继续执行桶 $k+1$ 对应浅层的反向计算。只要对每一段满足：
     $$
     T_{\text{AR}}(B_k) = 2(P-1)\alpha + \frac{2(P-1)}{P} \cdot \frac{B_k}{\beta} \;\le\; \sum_{l \in \text{bucket } k+1} t_{\text{bwd}, l}
     $$
     桶 $k$ 的通信就会**完全被隐藏**！最终暴露在关键路径上的仅剩**最后一个桶 $K$**（靠近输入层 / Embedding，其后已无更多反向算子可隐藏）：
     $$
     T_{\text{exposed}}^{\text{bucket}} \approx T_{\text{AR}}(B_K) = 2(P-1)\alpha + \frac{2(P-1)}{P} \cdot \frac{B_K}{\beta}
     $$

<div class="callout" markdown="1">
<strong>工程直觉：为什么第一个桶（<code>bucket_cap_mb</code>）调太小或太大都会掉速？</strong>
<ul>
<li><strong>桶太小</strong>：小张量无法合并，重新退化为 $O(L \cdot \alpha)$ 启动开销且达不到硬件带宽饱和点；</li>
<li><strong>桶太大</strong>：不仅拖慢第一个桶的发车时间（必须等桶内所有大层算完才开始通信），更会导致<strong>最后一个桶 $B_K$ 体积过大</strong>，在 <code>backward()</code> 结束时留下漫长的未隐藏尾延迟 $T_{\text{AR}}(B_K)$。因此 PyTorch DDP 默认采用 <code>25 MB</code>，并在第一个桶触发后支持基于实际反向顺序动态重建分桶（<code>rebuild_buckets</code>）。</li>
</ul>
</div>

---

## ZeRO-1/2/3 (FSDP) 显存压缩与通信代价精确核算

<div data-widget="cs336-parallel-mem"></div>

使用上方交互计算器调节参数量 $\Psi$ 与数据并行度 $N_d$，即可直观看到一个关键规律：**ZeRO-1 与 ZeRO-2 在不增加任何额外通信字节数（维持 $2\Psi$）的前提下，将绝大部分优化器与梯度显存压低了 $N_d$ 倍；但它们各自撞上了 $4\Psi$ 和 $2\Psi$ 的线性副本下限，只有 ZeRO-3（FSDP）以 $1.5\times$ 通信量（$3\Psi$）为代价彻底打破单卡显存墙。**

### 每卡静态显存公式逐项证明

设模型总参数量为 $\Psi$，采用 BF16 混合精度 + AdamW 优化器，全模型静态状态共占用 **$16\Psi$ 字节**：
- BF16 权重 $W_{\text{bf16}}$：$2\Psi$
- BF16 梯度 $\nabla W_{\text{bf16}}$：$2\Psi$
- FP32 主权重 $W_{\text{fp32}}$ + 一阶动量 $m_{\text{fp32}}$ + 二阶动量 $v_{\text{fp32}}$：$4\Psi + 4\Psi + 4\Psi = 12\Psi$

| 切分级别 | 权重 $W_{\text{bf16}}$ | 梯度 $\nabla W_{\text{bf16}}$ | 优化器状态 ($W_{\text{fp32}}, m, v$) | 每卡常驻静态显存合计 |
| :--- | :--- | :--- | :--- | :--- |
| **DDP** | $2\Psi$ | $2\Psi$ | $12\Psi$ | **$16\Psi$** |
| **ZeRO-1** | $2\Psi$ | $2\Psi$ | $\frac{12\Psi}{N_d}$ | **$(4 + \frac{12}{N_d})\Psi$** |
| **ZeRO-2** | $2\Psi$ | $\frac{2\Psi}{N_d}$ | $\frac{12\Psi}{N_d}$ | **$(2 + \frac{14}{N_d})\Psi$** |
| **ZeRO-3 / FSDP** | $\frac{2\Psi}{N_d}$ | $\frac{2\Psi}{N_d}$ | $\frac{12\Psi}{N_d}$ | **$\frac{16\Psi}{N_d}$** |

### 为什么 DDP / ZeRO-1 / ZeRO-2 通信量同为 $2\Psi$，而 ZeRO-3 变为 $3\Psi$？

这里严格以**单卡向网络发送/接收的渐近数据量**（即当 $N_d \gg 1$ 时 $\frac{N_d - 1}{N_d} \to 1$ 的传输量）来度量：
- 在 BF16（2 字节/元素）下，全模型权重或全模型梯度的总字节数为 $M = 2\Psi$ 字节。
- 在 Ring 拓扑下，单次 `ReduceScatter(M)` 或 `AllGather(M)` 的单卡发送量均为 $\frac{N_d - 1}{N_d} M \approx M = 2\Psi$ 字节；为与业界（DeepSpeed ZeRO 论文惯例）统一，常记作 **通信原语数据规模 $\Psi$ 个 BF16 元素（即 $1\times$ 模型参数量，$2\Psi$ 字节）**。按元素规模计：
  1. **DDP**：反向同步梯度执行 1 次 `AllReduce(∇W)` = `ReduceScatter(Ψ)` + `AllGather(Ψ)` = **$2\Psi$**（即 $4\Psi$ 字节）。
  2. **ZeRO-1**：反向同步梯度执行 1 次 `ReduceScatter(∇W)`（规模 $\Psi$）；各自更新完 $1/N_d$ 的参数分片后，再执行 1 次 `AllGather(W)`（规模 $\Psi$）将更新后的 BF16 权重广播给全集群 $\rightarrow$ 总计 $\Psi + \Psi = \mathbf{2\Psi}$！**用同等 $2\Psi$ 通信量白白省掉 $(1 - 1/N_d) \cdot 12\Psi$ 优化器显存**，这就是为什么现代框架中 ZeRO-1 几乎全面取代了纯 DDP。
  3. **ZeRO-2**：通信原语与规模与 ZeRO-1 完全相同（$1\times$ `ReduceScatter(∇W)` + $1\times$ `AllGather(W)` $= \mathbf{2\Psi}$），唯一区别是把梯度同步从“步末统一做”改为“反向每层算完立即 `ReduceScatter` 并销毁非本地分片”。
  4. **ZeRO-3 / FSDP**：模型权重本身也被切分，因此单步训练中必须完成三次全量通信：
     - **前向传播（Forward）**：逐层 `AllGather(W)` 聚合完整权重用于矩阵乘，算完即释放非本卡分片 $\rightarrow$ **$\Psi$**；
     - **反向传播（Backward）**：为了计算激活梯度 $\nabla X = \nabla Y \cdot W^\top$ 与权重梯度 $\nabla W = X^\top \cdot \nabla Y$，必须**再次逐层 `AllGather(W)`** 拿回完整权重，算完即释放 $\rightarrow$ **$\Psi$**；
     - **梯度规约（Grad Sync）**：对刚算出的权重梯度立即执行 **`ReduceScatter(∇W)`**，只保留自己负责的 $1/N_d$ 梯度分片 $\rightarrow$ **$\Psi$**；
     - **总通信量**：$\Psi + \Psi + \Psi = \mathbf{3\Psi}$（恰好是 DDP / ZeRO-1 / ZeRO-2 的 **$1.5\times$**）。

### ASCII 图解：ZeRO-1/2/3 分片状态与 FSDP Prefetch 重叠流水线

```text
═══════════════════════════════════════════════════════════════════════════════════
[A] 4 卡集群 (N_d = 4) 下各卡常驻静态显存布局对比（每块代表 1/4 分片）
═══════════════════════════════════════════════════════════════════════════════════

DDP (16Ψ / 卡):
  GPU 0..3 均保存: [ W0 W1 W2 W3 ] [ dW0 dW1 dW2 dW3 ] [ OS0 OS1 OS2 OS3 ]

ZeRO-1 ((4 + 12/4)Ψ = 7Ψ / 卡):
  GPU 0: [ W0 W1 W2 W3 ] [ dW0 dW1 dW2 dW3 ] [ OS0 ]
  GPU 1: [ W0 W1 W2 W3 ] [ dW0 dW1 dW2 dW3 ] [ OS1 ]   ──▶ 通信: RS(dW) + AG(W) = 2Ψ
  GPU 2: [ W0 W1 W2 W3 ] [ dW0 dW1 dW2 dW3 ] [ OS2 ]
  GPU 3: [ W0 W1 W2 W3 ] [ dW0 dW1 dW2 dW3 ] [ OS3 ]

ZeRO-2 ((2 + 14/4)Ψ = 5.5Ψ / 卡):
  GPU 0: [ W0 W1 W2 W3 ] [ dW0 ]             [ OS0 ]
  GPU 1: [ W0 W1 W2 W3 ] [ dW1 ]             [ OS1 ]   ──▶ 通信: RS(dW) + AG(W) = 2Ψ
  GPU 2: [ W0 W1 W2 W3 ] [ dW2 ]             [ OS2 ]       (反向算完一层即 RS 并释放)
  GPU 3: [ W0 W1 W2 W3 ] [ dW3 ]             [ OS3 ]

ZeRO-3 / FSDP (16/4 Ψ = 4Ψ / 卡):
  GPU 0: [ W0 ]          [ dW0 ]             [ OS0 ]
  GPU 1: [ W1 ]          [ dW1 ]             [ OS1 ]   ──▶ 通信: AG_fwd(W) + AG_bwd(W)
  GPU 2: [ W2 ]          [ dW2 ]             [ OS2 ]             + RS(dW) = 3Ψ
  GPU 3: [ W3 ]          [ dW3 ]             [ OS3 ]

═══════════════════════════════════════════════════════════════════════════════════
[B] FSDP 双流重叠与预取流水线（Forward Prefetch + BACKWARD_PRE）
═══════════════════════════════════════════════════════════════════════════════════

──▶ Forward Pass (时间轴从左到右):
  NCCL Stream   : [ AG(L0) ] [ AG(L1) ]       [ AG(L2) ]       (Free L0/L1/L2 非本地权重)
  Compute Stream:            [  Fwd(L0)  ]    [  Fwd(L1)  ]    [  Fwd(L2)  ]

◀── Backward Pass (BACKWARD_PRE，在算 L2 反向前提前发 AG(L1)):
  NCCL Stream   : [ AG(L2) ] [ AG(L1) ]       [ RS(dW2) | AG(L0) ] [ RS(dW1) ] [ RS(dW0) ]
  Compute Stream:            [  Bwd(L2)  ]    [    Bwd(L1)       ] [  Bwd(L0)  ]
                                              ▲ 计算与两项通信完美重叠
```

---

## FSDP 工程实战陷阱：Sharding 粒度、Prefetch 与 CPU Offload

理论公式 $16\Psi / N_d$ 与 $3\Psi$ 通信量能否转化为接近线性的加速比，完全取决于工程实现中的三个核心配置：

### 1. Sharding 粒度（`auto_wrap_policy`）的两端陷阱

- **粒度过细（如按每个 `nn.Linear` 切分）**：每层 Transformer Block 被拆为 7 个极小通信单元（`Q/K/V/O/gate/up/down`），触发大量小包 `AllGather`/`ReduceScatter`（产生严重的 $O(L \cdot \alpha)$ 延迟与 CUDA Event 同步开销），且单次 `Linear` 的计算时间太短，根本无法覆盖跨节点通信时间，GPU 沦为“等网络卡”。
- **粒度过粗（如整个模型仅包裹 1 个顶层 FSDP 单元）**：计算前必须一次性 `AllGather` 全量 $2\Psi$ 权重，导致显存峰值直接退化回 DDP/ZeRO-2 水平而瞬间 OOM。
- **黄金甜点（Transformer Block 粒度）**：以单个 `TransformerDecoderLayer` 作为 FSDP 包装单元（典型 70B 模型的单层参数量约 $\sim 0.8\text{–}1\text{B}$）。此时单层权重临时开销仅 $\sim 1.6\text{–}2\text{ GB}$，且单层前/反向计算时长足够完全掩盖下一层的 `AllGather` 与上一层的 `ReduceScatter`。

### 2. 反向预取模式（`backward_prefetch`）的选择

- **`BACKWARD_PRE`（推荐默认）**：在当前层 $L$ 开始反向计算**之前**，提前发起下一待算层 $L-1$ 的 `AllGather(W_{L-1})`。优点是通信与计算实现**最大程度重叠**；代价是峰值时需要同时在 HBM 中容纳 2 个未切分层的权重（$L$ 与 $L-1$）。
- **`BACKWARD_POST`**：等层 $L$ 反向算完之后才发 $L-1$ 的 `AllGather`，虽然峰值临时权重减少一半，但 `AG(W_{L-1})` 直接串行暴露在计算关键路径上，通常造成明显吞吐下降。
- **常见 Bug 陷阱**：如果在 `forward()` 中存在依赖输入数据的动态控制流（使得某些 FSDP 子模块在部分步跳过），`forward_prefetch` / `backward_prefetch` 发出错误顺序的 `AllGather` 会直接导致多卡 **NCCL 集体死锁（Deadlock）**。

### 3. `cpu_offload` 的 PCIe 带宽墙

当 GPU HBM 即使切分到 $16\Psi / N_d$ 仍不够用时（例如单机 8×24GB 卡硬塞大模型），FSDP 允许将未使用的参数或 FP32 优化器状态卸载（Offload）至主机 CPU 内存。**但在追求高吞吐的集群训练中，这是最危险的性能陷阱**：

- **带宽悬崖**：PCIe Gen4/Gen5 x16 的单向有效带宽仅约 `25–50 GB/s`，比 HBM3e（`3.35–8 TB/s`）慢 **$60\times\text{–}300\times$**；
- **CPU 算力瓶颈**：一旦将优化器状态卸载至 CPU DRAM，每步的 AdamW 参数更新必须在 CPU 上执行（即使使用多线程 SIMD 优化，更新几十 GB FP32 状态仍需数百毫秒）；
- **阻塞关键路径**：每一步训练都必须把梯度 D2H 拷回主机、在 CPU 跑 AdamW、再把更新后的参数 H2D 拷回 GPU，极易让昂贵的 Tensor Core 利用率跌破 $20\%$。仅在极限显存受限的微调/科研场景下权衡使用。

---

## 延伸预览：张量并行（TP）与流水线并行（PP）的通信边界

![张量并行（Tensor Parallelism）沿宽度维度切分示意](/assets/images/tensor-parallelism.png)

![流水线并行（Pipeline Parallelism）沿深度维度切分示意](/assets/images/pipeline-parallelism.png)

`lecture_07.py` 末尾演示了当数据并行（包括 FSDP）遇到 **Batch Size 上限**或**单层激活值显存溢出**时的另外两条并行维度（将在 **Lecture 8** 展开完整推导）：
- **张量并行（TP，沿宽度切分）**：每一层（甚至是每个 Attention/MLP 块）内部都要通过 `AllReduce` 或 `AllGather` 同步完整激活张量，通信处于前/反向计算的**严格串行关键路径上**，因此 TP 几乎**必须限制在单机 8 卡 NVLink 域内**（或 GB200 NVL72 机柜域内）。
- **流水线并行（PP，沿深度切分）**：仅在 Stage 边界通过点对点 `send/recv` 传递激活值（通信量远小于 TP，且与模型参数量 $\Psi$ 无关），可在跨节点 InfiniBand 上良好运行，但需通过 **Micro-batching** 与 **1F1B（One-Forward-One-Backward）** 调度来压缩流水线气泡（Pipeline Bubble）。

---

## 深度推导与自测思考题

{% details 自测思考题 1：还原 lecture_07.py 基准测试中的 Ring AllReduce 与 ReduceScatter 实测带宽 %}
**题目**：在 `lecture_07.py` 的 Modal CUDA 13.2 实测日志（`lecture_07_stdout.txt`）中，4 卡执行 `num_elements = 100 * 1024**2` 的 `float32` 张量基准测试得到以下结果：
- `all_reduce`: Rank 3 耗时 `1.38ms`，打印 `measured bandwidth = 425 GB/s`。
- `reduce_scatter`: 输入形状 `(4, 100 * 1024**2)`，Rank 3 耗时 `2.39ms`，打印 `measured bandwidth = 490 GB/s`。

请回答：
1. 根据源码中的 `sent_bytes` 公式，精确验算上述两个带宽数字（$1\text{ GB/s}$ 在代码中按 $1024^3\text{ B/s}$ 即 $\text{GiB/s}$ 换算），并区分算法带宽（`algbw`）与总线带宽（`busbw`）。
2. 为什么在本次测试中 `reduce_scatter` 的绝对耗时（`2.39ms`）反而接近 `all_reduce`（`1.38ms`）的两倍，而不是更短？

---

**参考解答**：

1. **精确数值验算**：
   - `all_reduce` 的单个输入张量字节数为：
     $$
     M = 100 \times 1024^2 \times 4\text{ Bytes} = 419,430,400\text{ Bytes} = 400\text{ MiB} \approx 0.390625\text{ GiB}
     $$
   - **算法带宽（`algbw`）**：仅用张量大小除以时间，
     $$
     \text{algbw} = \frac{0.390625\text{ GiB}}{0.00138\text{ s}} \approx 283.06\text{ GiB/s}
     $$
   - **总线带宽（`busbw`，源码测度）**：代入 `world_size` $P = 4$ 的 Ring 效率因子 $2\frac{P-1}{P} = 2 \times \frac{3}{4} = 1.5$：
     $$
     \text{busbw} = \frac{2(P - 1)M}{P \cdot \Delta t} = 1.5 \times 283.06\text{ GiB/s} \approx 424.59\text{ GiB/s} \xrightarrow{\text{round}} \mathbf{425\text{ GB/s}}
     $$
     （Rank 2 实际精确耗时约为 `1.376ms`，显示为 `1.38ms`，对应四舍五入后 `426 GB/s`，与日志完全吻合。）
   - 对于 `reduce_scatter`：每张卡的输入矩阵为 `(4, 100 * 1024**2)`，即 $M_{\text{in}} = 4 \times 400\text{ MiB} = 1600\text{ MiB} = 1.5625\text{ GiB}$。单阶段 $P-1=3$ 步下效率因子为 $\frac{P-1}{P} = 0.75$：
     $$
     \text{busbw}_{\text{RS}} = \frac{0.75 \times 1.5625\text{ GiB}}{0.00239\text{ s}} \approx 490.32\text{ GiB/s} \xrightarrow{\text{round}} \mathbf{490\text{ GB/s}}
     $$

2. **耗时差异原因**：
   - 在 `all_reduce` 中，每张卡的输入张量是 `400 MiB`，Ring 两阶段每卡总发送量为 $1.5 \times 400\text{ MiB} = \mathbf{600\text{ MiB}}$；
   - 而在 `reduce_scatter` 测试函数中，输入张量形状被设为 `(world_size, num_elements)`，即每张卡输入 `1600 MiB`（比 `all_reduce` 大 $4\times$），因此每卡实际发送量为 $0.75 \times 1600\text{ MiB} = \mathbf{1200\text{ MiB}}$——恰好是 `all_reduce` 发送数据量的 **$2\times$**！所以耗时从 `1.38ms` 增加到 `2.39ms`（且因单包更大，流水线预热比例更低，测得总线带宽进一步爬升至 `490 GB/s`）。
{% enddetails %}

{% details 自测思考题 2：DDP 梯度分桶的 α–β 性能建模与桶大小（bucket_size_mb）权衡 %}
**题目**：某 7B 参数模型（BF16 梯度总计 $M = 14\text{ GB}$，共有 $L = 400$ 个独立参数张量）运行在 8 卡（$P = 8$）NVLink 集群上，单向链路带宽 $\beta = 450\text{ GB/s}$，单次集合通信启动延迟 $\alpha = 15\;\mu\text{s}$。假设全模型反向传播总计算时间 $T_{\text{bwd}} = 45\text{ ms}$（近似均匀分布在模型各层）。请计算：
1. 若采用 **Naïve 逐张量同步 DDP**（无重叠，400 次同步 `all_reduce`），梯度通信共需多少时间？占反向+通信总时间的比例是多少？
2. 若采用 **Flat Gradients 展平 DDP**（仅 1 次大 `all_reduce`，无重叠），通信时间降至多少？
3. 若启用 **梯度分桶 DDP**，设定 `bucket_size_mb = 25 MB` 与 `bucket_size_mb = 2000 MB`（假设每层算力足够覆盖除最后一桶外的通信），试对比两者的**暴露尾通信时间**与**总延迟开销**！

---

**参考解答**：

先计算物理传输项（与分桶数量无关）：8 卡 Ring AllReduce 的带宽倍率系数为 $2\frac{P-1}{P} = 2 \times \frac{7}{8} = 1.75$，仅带宽传输全量 $M = 14\text{ GB}$ 梯度所需时间下限为：
$$
T_{\text{bw}} = \frac{1.75 \times 14\text{ GB}}{450\text{ GB/s}} \approx 0.05444\text{ s} = \mathbf{54.44\text{ ms}}
$$
单次 Ring AllReduce 的固定延迟项为：$2(P-1)\alpha = 14 \times 15\;\mu\text{s} = 210\;\mu\text{s} = \mathbf{0.21\text{ ms}}$。

1. **Naïve 逐张量同步 DDP**：
   - 发起 $L = 400$ 次通信，总延迟高达 $400 \times 0.21\text{ ms} = \mathbf{84.0\text{ ms}}$（甚至远高于传输 $14\text{ GB}$ 数据的纯带宽耗时！）。
   - 总通信时间：$T_{\text{comm}}^{\text{naive}} = 84.0 + 54.44 = \mathbf{138.44\text{ ms}}$。
   - 占 `backward + comm` 时间比：$\frac{138.44}{45 + 138.44} \approx \mathbf{75.5\%}$，绝大部分时间浪费在小张量网络握手与同步上！

2. **Flat Gradients 展平 DDP**：
   - 仅发起 1 次通信，延迟骤降至 $0.21\text{ ms}$，总通信时间 $T_{\text{comm}}^{\text{flat}} = 0.21 + 54.44 = \mathbf{54.65\text{ ms}}$，直接省去 $83.79\text{ ms}$！但因为无重叠，`backward + comm` 仍耗时 $45 + 54.65 = \mathbf{99.65\text{ ms}}$。

3. **梯度分桶 DDP（对比 `25 MB` vs `2000 MB`）**：
   - 此时注意一个关键物理事实：**全模型总传输下限 $T_{\text{bw}} = 54.44\text{ ms}$ 本身已经略大于 $T_{\text{bwd}} = 45\text{ ms}$**（即通信是 Bandwidth-bound，即使完美重叠也无法低于 $\max(45, 54.44) = 54.44\text{ ms}$）。在此之上观察桶尺寸差异：
     - **当 `bucket_size = 2000 MB`（$2\text{ GB}$）时**：总共划分为 $K = 14 / 2 = 7$ 个大桶。第一个桶要等反向跑完 $\frac{1}{7} \times 45 \approx 6.43\text{ ms}$ 后才能启动通信；而最后一个 $2\text{ GB}$ 桶在 `backward()` 彻底结束时才刚触发或刚传一部分，**尾部暴露至少 $T_{\text{AR}}(2\text{ GB}) = 0.21 + \frac{1.75 \times 2}{450} \times 1000 \approx 7.99\text{ ms}$**，总耗时约 $6.43 + 54.44 + 0.21\times 7 \approx 62.3\text{ ms}$。
     - **当 `bucket_size = 25 MB` 时**：当 $T_{\text{bwd}}$ 在各层均匀展开时，第一个桶仅需 $\frac{0.025}{14} \times 45 \approx 0.08\text{ ms}$ 即可发车！若单桶触发次数控制在合并大矩阵后的约 $K \approx 300$ 次以内，延迟总开销为 $300 \times 0.21\text{ ms}$？注意！若所有桶都在异步 Stream 排队发车且每次支付 $0.21\text{ ms}$ Ring 延迟，若 $K=560$ 次反而会累积 $560 \times 0.21 = 117.6\text{ ms}$ 延迟！**这也深刻揭示了为什么在超大集群（$P$ 很大）或高延迟网络（InfiniBand $\alpha$ 较高）中，若单纯固定 25 MB 桶会产生过多小桶从而被 $\alpha$ 击穿，工程上需要根据 $2(P-1)\alpha$ 与 $\beta$ 适当调大 `bucket_cap_mb`（如 $100\text{–}250\text{ MB}$）**，使每桶处于带宽主导区（$\frac{2(P-1)}{P}\frac{B}{\beta} \gg 2(P-1)\alpha \implies B \gg P\alpha\beta$）！
     - 验证转折阈值：$B_{\text{crit}} = P \cdot \alpha \cdot \beta = 8 \times 15\;\mu\text{s} \times 450\text{ GB/s} = \mathbf{54\text{ MB}}$。只有当桶容量 $B \gtrsim 54\text{ MB}$（例如 $100\text{–}200\text{ MB}$）时，通信效率才能超过 $50\%$ 并有效压低总步长！
{% enddetails %}

{% details 自测思考题 3：70B 模型集群选型核算与 FSDP cpu_offload PCIe 瓶颈量化 %}
**题目**：计划训练一个 70B 参数的 Transformer 模型（$\Psi = 70 \times 10^9$），共 80 层 Decoder Block，采用 BF16 混合精度 + AdamW。假设单卡为 80GB H100，除了静态模型状态外，每卡至少需要预留 $20\text{ GB}$ 显存用于前向激活值（配合 Activation Checkpointing）与通信临时缓冲区（即静态显存上限为 $60\text{ GB}$/卡）。
1. 仅从**静态显存**角度出发，分别计算在 **ZeRO-1**、**ZeRO-2** 和 **ZeRO-3（FSDP）** 下，单卡静态显存能否满足 $\le 60\text{ GB}$ 限制？如果能，最少需要多少张 80GB H100（$N_d$ 取 2 的幂次）？
2. 若在 64 卡集群上运行 FSDP，每步额外增加的 $1\Psi$ 权重 `AllGather` 通信量是多少字节？在 $400\text{ Gbps}$ ($50\text{ GB/s}$) InfiniBand 网络下，不计重叠与延迟的纯传输耗时约为多少？
3. 假设在资源极端受限的 8 卡 H100 节点上强行开启 FSDP `cpu_offload`（将切分后的 $12\Psi / 8$ 优化器状态 + 参数卸载到 CPU，仅 PCIe Gen5 x16 有效双向按单向 $50\text{ GB/s}$ 算），单步仅权重与梯度的 PCIe 往返搬运至少消耗多少时间？

---

**参考解答**：

1. **静态显存约束与最少卡数计算**：
   - 全模型静态状态总需求：$16\Psi = 16 \times 70\text{ GB} = \mathbf{1120\text{ GB}}$。
   - **ZeRO-1**：单卡静态显存 $(4 + \frac{12}{N_d})\Psi \ge 4\Psi = 4 \times 70 = \mathbf{280\text{ GB}}$。无论 $N_d$ 增加到多少万张卡，单卡下限永远是 $280\text{ GB} > 60\text{ GB}$，**绝对无法装下！**
   - **ZeRO-2**：单卡静态显存 $(2 + \frac{14}{N_d})\Psi \ge 2\Psi = 2 \times 70 = \mathbf{140\text{ GB}}$。同样受限于 $140\text{ GB} > 60\text{ GB}$ 的线性下限，**绝对无法装下！**
   - **ZeRO-3 / FSDP**：单卡静态显存 $\frac{16\Psi}{N_d} = \frac{1120\text{ GB}}{N_d} \le 60\text{ GB} \implies N_d \ge \frac{1120}{60} \approx 18.67$。取 2 的幂次，**至少需要 $N_d = 32$ 张 80GB H100**（此时每卡静态显存为 $1120 / 32 = \mathbf{35\text{ GB}}$，外加当前正在计算的 1 层未切分权重临时缓冲 $\frac{140}{80} \approx 1.75\text{ GB}$，完美留出 $43\text{ GB}$ 给激活值与通信桶；$N_d = 64$ 时静态显存进一步降至 $\mathbf{17.5\text{ GB}}$）。

2. **64 卡 FSDP 额外通信量与耗时**：
   - BF16 下每 $1\Psi$ 参数占 $2\Psi = 2 \times 70\text{ GB} = \mathbf{140\text{ GB}}$ 字节。
   - Ring 因子 $\frac{64 - 1}{64} \approx 0.984$，因此额外 $1\Psi$ 的前向/反向第二次 `AllGather` 单卡通信量为 $0.984 \times 140\text{ GB} \approx \mathbf{137.8\text{ GB}}$。
   - 若直接跨 $50\text{ GB/s}$ InfiniBand 传输，纯带宽耗时约为 $\frac{137.8\text{ GB}}{50\text{ GB/s}} \approx \mathbf{2.76\text{ s}}$（注：实际工程中会用 Hybrid Sharding 即节点内 NVLink 做全切分 + 节点间做副本复制，或通过计算重叠将其隐藏在几十 GB/s 计算流水中）。

3. **8 卡节点开启 `cpu_offload` 的 PCIe 墙**：
   - 若将参数/梯度/优化器状态卸载至 CPU 内存，在单机 8 卡上每张卡负责的权重与梯度分片大小为 $\frac{2\Psi}{8} = 17.5\text{ GB}$。
   - 前向/反向需要把全模型 BF16 权重从 CPU 经 PCIe 拉入 GPU（即便只按 1 次完整 H2D 权重读取 $140\text{ GB}$ 汇总、均摊到 8 张卡上再经 NVLink 广播，或每张卡各自负责拉取 $17.5\text{ GB}$ 权重后再在卡间 `AllGather`）：每张卡至少产生 $17.5\text{ GB}$ 参数 H2D + $17.5\text{ GB}$ 梯度 D2H + $17.5\text{ GB}$ 更新后权重 H2D（如果前向反向都重新拉取且逐卡独立不复用甚至更高），总 PCIe 流量至少 $3 \times 17.5 = \mathbf{52.5\text{ GB/卡}}$。
   - 按 PCIe Gen5 x16 实际有效带宽 $50\text{ GB/s}$ 计，**仅 PCIe 搬运就至少强行停顿 $\frac{52.5}{50} = \mathbf{1.05\text{ s/step}}$**——这还未计入 CPU 单节点更新 $8 \times 12\Psi/8 = 840\text{ GB}$ FP32 AdamW 状态所需的数秒级 CPU 内存带宽耗时（DDR5 仅约 200–400 GB/s）！因此生产级大规模训练应坚决通过增加卡数或结合 3D 并行解决显存问题，避免对主训练循环使用 `cpu_offload`。
{% enddetails %}
