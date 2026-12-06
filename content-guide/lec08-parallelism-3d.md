在 Lecture 5–7 中，我们依次打通了单卡算术强度与存储层次（L05）、算子融合与 Triton 核（L06）以及集合通信与数据并行 DDP / ZeRO（L07）。**Lecture 8** 要解决的是所有前沿大模型最终都会撞上的**两堵系统高墙**：

1. **批大小缩放天花板（Critical Batch Size Wall）**：纯数据并行要求全局批大小 $B \gg N_d$，否则每张卡分摊到的微批过小，通信时间无法被计算掩盖，且超出梯度噪声尺度 $\mathcal{B}$ 后增大 Batch Size 对收敛毫无帮助。
2. **激活显存墙（Activation Memory Wall）**：ZeRO-3 / FSDP 虽然把静态权重与优化器状态从 $16\Psi$ 压缩到了 $16\Psi / N_d$，但**完全不减少任何激活值显存**。在长序列或大模型下，每层 $sbh(34 + 5\frac{as}{h})$ 的激活值照样会让单卡 HBM 瞬间溢出。

本精学指南将完整推导 **Megatron-LM 张量并行与序列并行（TP + SP）的通信与激活公式**、**流水线并行（GPipe / 1F1B / 交错 1F1B / Zero-Bubble）的气泡率与在飞显存上限**，以及 **4D/5D 设备网格（Device Mesh）从 NVLink 到 InfiniBand 的拓扑映射法则**。

---

## 1. 从 DDP/ZeRO 到模型并行：为什么静态切分不够用？

在 L07 与本讲前半部分（Slide 17–30）中，混合精度 AdamW 训练的静态显存为每参数 $16$ 字节（2B BF16 参数 + 2B BF16 梯度 + 4B FP32 主权重 + 8B Adam 一二阶动量）。利用集合通信等价分解 $\text{All-Reduce} \equiv \text{Reduce-Scatter} + \text{All-Gather}$，ZeRO 三阶段逐步将静态显存压缩至 $1/N_d$。

下面通过交互账本直观对比不同数据并行度 $N_d$ 与模型参数量 $\Psi$ 下 DDP 与 ZeRO-1/2/3 的单卡静态显存与通信倍数：

<div data-widget="cs336-parallel-mem"></div>

然而，只要把“激活值显存”放入账本，纯数据并行立刻失效：
- **单卡动态峰值** = $\text{静态分片显存} + \text{在飞微批激活显存}$。
- 若使用 ZeRO-3 且把卡数扩到千卡（如 175B/530B 模型在 1536 卡上固定全局 Batch Size），每张卡分到的局部样本数 $b_{\text{local}}$ 极小，但每步前向和反向仍需跨机全量 `All-Gather` 全部权重（总通信量 $3\Psi$），**计算耗时短于通信耗时**，单卡算力利用率（MFU）直接雪崩。

<div class="callout" markdown="1">
<strong>系统设计第一性原理：模型并行 vs ZeRO-3 的通信对象反转</strong>
ZeRO-3（FSDP）在卡间**保存静态权重分片、传输全量权重**（通信量 $\propto \Psi$，与 Batch Size 无关）；而模型并行（TP / PP）在卡间**固定保留各自负责的权重子集、只传输层间或矩阵边界的激活张量**（通信量 $\propto b \cdot s \cdot h$）。当 $\Psi$ 极大而单卡微批 $b$ 较小时，传输激活值的代价远低于反复搬运参数！
</div>

---

## 2. 集群互联拓扑不对称性：Scale-Up 域 vs Scale-Out 域

理解多维并行配置的物理前提，是看清现代 GPU 节点内与节点间的硬件带宽鸿沟（Slide 06、09、12）：

![Slide 06](/assets/slides/lec08/slide-06.jpg)

以典型的 8×H100 HGX 服务器为例：
- **节点内 Scale-Up 域（NVLink 4.0 + NVSwitch）**：8 张 GPU 全互联，单卡双向带宽达 **900 GB/s**（单向 450 GB/s），延迟在微秒级；GB200 NVL72 则将这一高带宽域扩展至 72 卡机柜。
- **节点间 Scale-Out 域（InfiniBand NDR / RoCEv2）**：每张 GPU 配套 1 张 400 Gbps（**50 GB/s** 单向）网卡（HCA），跨节点通信往往还要经过 Leaf/Spine 多级 Fat-Tree 交换机。**节点内带宽比跨节点高出约 $9\times$–$18\times$**。

![Slide 08](/assets/slides/lec08/slide-08.jpg)

同时牢记集合通信的带宽下界（Ring 算法，大规模张量体积为 $M$ 字节，参与卡数 $t$）：
- `Reduce-Scatter` 传输量：$\frac{t-1}{t} M$
- `All-Gather` 传输量：$\frac{t-1}{t} M$
- `All-Reduce` 传输量：$\text{Reduce-Scatter} + \text{All-Gather} = 2\frac{t-1}{t} M$

这个精确系数 $2\frac{t-1}{t}$ 是下面推导 TP 与 SP 通信开销的直接依据。

---

## 3. 张量并行（TP）与序列并行（SP）的数学推导

### 3.1 Megatron-LM 列并行 + 行并行矩阵拆解

![Slide 41](/assets/slides/lec08/slide-41.jpg)

考虑标准 Transformer 块的 **MLP** 与 **Self-Attention**（张量并行度为 $t$）：

1. **MLP 块**：$Y = \text{GeLU}(XA)$，$Z = \text{Dropout}(YB)$，其中输入 $X \in \mathbb{R}^{(b \cdot s) \times h}$，$A \in \mathbb{R}^{h \times 4h}$，$B \in \mathbb{R}^{4h \times h}$。
   - **第一层 ColumnParallel（按列切分 $A$）**：将 $A = [A_1, A_2, \dots, A_t]$ 切分，每个 rank $i$ 持有 $A_i \in \mathbb{R}^{h \times \frac{4h}{t}}$。输入 $X$ 经过前向恒等算子 $f$ 复制到所有卡上，各卡独立计算 $Y_i = \text{GeLU}(X A_i) \in \mathbb{R}^{(b \cdot s) \times \frac{4h}{t}}$。**因为 GeLU 是逐元素运算，$\text{GeLU}([XA_1, XA_2]) = [\text{GeLU}(XA_1), \text{GeLU}(XA_2)]$，无需通信！**
   - **第二层 RowParallel（按行切分 $B$）**：将 $B = \begin{bmatrix} B_1 \\ \vdots \\ B_t \end{bmatrix}$ 切分，rank $i$ 持有 $B_i \in \mathbb{R}^{\frac{4h}{t} \times h}$。各卡用局部 $Y_i$ 计算局部部分和 $Z_i = Y_i B_i \in \mathbb{R}^{(b \cdot s) \times h}$，随后通过算子 $g$ 执行一次 **`All-Reduce`** 求和得到完整输出 $Z = \sum_{i=1}^t Z_i$。

2. **Self-Attention 块**：按注意力头数 $a$ 切分（要求 $a$ 能被 $t$ 整除，且 GQA 下 $a_{\text{kv}}$ 也能被 $t$ 整除或复制）：
   - $W_Q, W_K, W_V$ 采用 **ColumnParallel**，每卡独立算出 $a/t$ 个头的 Attention 输出 $Y_i \in \mathbb{R}^{(b \cdot s) \times \frac{h}{t}}$；
   - 输出投影 $W_O$ 采用 **RowParallel**，各卡算出部分和后通过一次 **`All-Reduce`** 汇总。

3. **前反向算子 $f$ 与 $g$ 的共轭性**：
   - 在前向传播中：$f$ 是**恒等映射（Identity）**，$g$ 是 **`All-Reduce`**。
   - 在反向传播中，链式法则使共轭算子对调：$g$ 的反向是**恒等映射**，而 $f$ 处因为输入 $X$ 曾被广播分叉给 $t$ 张卡，反向传播必须把各卡传回的 $\nabla_X^{(i)} L = \nabla_{XA_i} L \cdot A_i^T$ 求和汇总，因此 $f$ 的反向是 **`All-Reduce`**！

### 3.2 通信量精确核算：为什么 TP 必须锁死在节点内？

每层 Transformer（1 个 Attention + 1 个 MLP）包含：
- **前向**：2 次 `All-Reduce`（Attention 后 1 次 + MLP 后 1 次），每次张量元素数为 $b \cdot s \cdot h$；
- **反向**：2 次 `All-Reduce`（MLP 入口 $f$ 反向 1 次 + Attention 入口 $f$ 反向 1 次）。
- **每层总通信元素数**（共 4 次 `All-Reduce`）：
  $$\text{Comm}_{\text{TP, elems/layer}} = 4 \times 2 \frac{t-1}{t} b s h = 8 b s h \left(\frac{t-1}{t}\right)$$
  （以 BF16 占 2 字节计算，每层字节数为 **$16 b s h \frac{t-1}{t}$ bytes**！）

对比流水线并行（PP）：PP 每经过 $L/p$ 层才在相邻两个 stage 间传递 1 次点对点边界激活（前向 $bsh$ 元素 + 反向 $bsh$ 元素，合计仅 $2 b s h$ 元素 = $4 b s h$ 字节，且没有 $(t-1)/t$ 集合扇出）。**对于一个 80 层模型，PP=8 时整趟前反向仅跨界 7 次；而 TP=8 每经过 1 层就要阻塞同步 4 次 `All-Reduce`，总阻塞通信次数高达 $80 \times 4 = 320$ 次！** 因此 TP 必须严格限制在节点内 NVLink 域（$t \le 8$，或 GB200 NVL72）。

### 3.3 序列并行（Sequence Parallelism, SP）与激活显存线性化

在没有 SP 的标准 TP 下（Korthikanti et al. 2022，Slide 46–49），每层 BF16 激活显存为：
$$M_{\text{act, TP}} = sbh \left(10 + \frac{24}{t} + 5\frac{as}{ht}\right) \text{ bytes}$$
其中未除以 $t$ 的 **$10 sbh$** 来自各卡完全重复计算的序列级逐点操作：
- 两个 LayerNorm / RMSNorm 的输入：$2 \times (2 sbh) = 4 sbh$
- 两个残差 Dropout（保存输入与 mask 或输出）：$2 sbh$
- Attention 与 MLP 的输入张量（用于权重梯度计算）：$4 sbh$

![Slide 48](/assets/slides/lec08/slide-48.jpg)

**SP 的核心变换**：LayerNorm、Dropout、残差加法在隐藏维 $h$ 上互相耦合，但在**序列维 $s$ 上完全独立**！于是在这些“非 TP 区”里把张量按序列长度切分到 $t$ 张卡上（形状变为 $[b, s/t, h]$），并用 **`All-Gather` ($g$) + `Reduce-Scatter` ($\bar{g}$)** 替换掉原本的 **`Identity` + `All-Reduce`**：

```
【标准 TP（每块 1 次 All-Reduce，非 TP 区激活冗余 t 倍）】
输入 X [b,s,h] ──▶ LayerNorm ──(f: Identity)──▶ ColParallel ──▶ RowParallel ──(g: All-Reduce)──▶ Dropout+Res [b,s,h]
  (反向)        ◀──           ◀──(f': All-Reduce)──          ◀──           ◀──(g': Identity)──

【TP + SP（相同通信总量，非 TP 区激活降至 1/t）】
输入 X_i [b,s/t,h] ─▶ LayerNorm ─(g: All-Gather)─▶ ColParallel ─▶ RowParallel ─(ḡ: Reduce-Scatter)─▶ Dropout+Res [b,s/t,h]
  (反向)           ◀─          ◀─(g': Reduce-Scatter)─         ◀─           ◀─(ḡ': All-Gather)────
```

验证总通信量完全守恒：
- 前向：`All-Gather`（$\frac{t-1}{t} bsh$）+ `Reduce-Scatter`（$\frac{t-1}{t} bsh$）= $2\frac{t-1}{t} bsh$（与 1 次 `All-Reduce` 一字不差！）。
- 反向：`All-Gather` + `Reduce-Scatter` = $2\frac{t-1}{t} bsh$。
- **不仅零额外通信代价，还可以把每层激活里的 $10 sbh$ 压缩为 $\frac{10}{t} sbh$**！再配合 FlashAttention / 选择性重计算消除 $5\frac{as}{ht}$ 二次注意力缓存，每层激活显存最终达到理想的严格 $1/t$ 线性缩放：
  $$M_{\text{act, TP+SP+SAR}} = sbh \left(\frac{34}{t}\right) \text{ bytes}$$

下面用 PyTorch 风格伪代码展示 `ColumnParallelLinear`、`RowParallelLinear` 与 SP 下自定 `autograd.Function` 的精确实现逻辑：

```python
import torch
import torch.distributed as dist

class _CopyToModelParallelRegion(torch.autograd.Function):
    """标准 TP 的算子 f：前向 Identity，反向 All-Reduce。"""
    @staticmethod
    def forward(ctx, x, tp_group):
        ctx.tp_group = tp_group
        return x

    @staticmethod
    def backward(ctx, grad_output):
        dist.all_reduce(grad_output, op=dist.ReduceOp.SUM, group=ctx.tp_group)
        return grad_output, None

class _ReduceFromModelParallelRegion(torch.autograd.Function):
    """标准 TP 的算子 g：前向 All-Reduce，反向 Identity。"""
    @staticmethod
    def forward(ctx, x, tp_group):
        dist.all_reduce(x, op=dist.ReduceOp.SUM, group=ctx.tp_group)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None

class _GatherFromSequenceParallelRegion(torch.autograd.Function):
    """TP+SP 的算子 g：前向沿序列维 All-Gather，反向 Reduce-Scatter。"""
    @staticmethod
    def forward(ctx, x_shard, tp_group):
        ctx.tp_group = tp_group
        world_size = dist.get_world_size(tp_group)
        shards = [torch.empty_like(x_shard) for _ in range(world_size)]
        dist.all_gather(shards, x_shard.contiguous(), group=tp_group)
        return torch.cat(shards, dim=1)  # 沿 seq_len 维拼接 [b, s/t, h] -> [b, s, h]

    @staticmethod
    def backward(ctx, grad_full):
        world_size = dist.get_world_size(ctx.tp_group)
        chunks = list(grad_full.chunk(world_size, dim=1))
        grad_shard = torch.empty_like(chunks[0])
        dist.reduce_scatter(grad_shard, [c.contiguous() for c in chunks], group=ctx.tp_group)
        return grad_shard, None
```

---

## 4. 流水线并行（PP）：气泡时间占比与在飞微批显存推导

当模型大到单机 8 卡装不下（例如 70B–405B 模型），我们就需要沿**深度（层数 $L$）**将模型切分到 $p$ 个流水线阶段（Stages）跨越 InfiniBand 扩展。

### 4.1 四种调度范式对比与气泡公式推导

设一个全局 Step 包含 $m$ 个微批（Microbatches），共 $p$ 个阶段（Stage $0, 1, \dots, p-1$）。令每个微批在单个 Stage 上的前向耗时为 $t_F$、反向耗时为 $t_B$（通常反向算力是前向的 2 倍，即 $t_B \approx 2 t_F$；下面先按统一时隙单元 $(t_F + t_B)$ 或对齐时间槽推导气泡率）。

![Slide 34](/assets/slides/lec08/slide-34.jpg)

#### (1) 朴素逐层执行（Naive Layer-wise，$m=1$）
- 全程同一时刻只有 1 张 GPU 在工作，其余 $p-1$ 张全部空闲。
- 有效计算时间：$t_{\text{comp}} = t_F + t_B$；总耗时长：$t_{\text{total}} = p(t_F + t_B)$。
- **气泡时间占比**：$f_{\text{naive}} = \frac{p-1}{p}$（当 $p=8$ 时高达 **87.5%** 的算力被浪费！）。

#### (2) GPipe（All-Forward-All-Backward, AFAB）
- Stage 0 连续执行完所有 $m$ 个微批的前向 $F_{0,0}\dots F_{0,m-1}$，随后等待同步再执行 $B_{0,m-1}\dots B_{0,0}$。
- **总时间拆解**（观察任一 Stage，例如 Stage 0 或最后一级 Stage $p-1$）：
  - 有效计算耗时：$t_{\text{comp}} = m(t_F + t_B)$；
  - 流水线填充与排空导致的前向气泡 + 反向气泡总计：$t_{\text{bubble}} = (p - 1)(t_F + t_B)$；
  - 单步总耗时：$t_{\text{total}} = (m + p - 1)(t_F + t_B)$。
- **气泡时间占总时间比例**：
  $$f_{\text{GPipe}} = \frac{p - 1}{m + p - 1}$$
  *(注：Slide 34 给出的是“气泡时间 / 有效计算时间”之比 $\frac{p-1}{m}$；当气泡较小时两者近似，精确换算关系为 $f_{\text{bubble}} = \frac{\text{ratio}}{1 + \text{ratio}} = \frac{p-1}{m+p-1}$。)*
- **激活显存代价**：在第一个反向开始前，Stage 0 已经把全部 $m$ 个微批的激活值攒在显存里，因此**峰值在飞微批激活数 $= m$**！要压低气泡必须增大 $m$（如 $m \ge 4p$），但增大 $m$ 又会直接撑爆显存，形成死锁。

#### (3) 1F1B（One-Forward-One-Backward）
为了打破 GPipe“压气泡就爆激活显存”的困境，**1F1B** 让微批一到达最后一个 Stage 就立刻开始反向释放激活：

```
时间槽 ──▶  1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18
Stage 0:   F1  F2  F3  F4  B1  F5  B2  F6  B3  [ ] [ ] [ ] B4  [ ] B5  [ ] B6
Stage 1:   [ ] F1  F2  F3  F4  B1  F5  B2  F6  B3  [ ] B4  [ ] B5  [ ] B6  [ ]
Stage 2:   [ ] [ ] F1  F2  F3  F4  B1  F5  B2  F6  B3  B4  B5  B6  [ ] [ ] [ ]
Stage 3:   [ ] [ ] [ ] F1  B1  F2  B2  F3  B3  F4  B4  F5  B5  F6  B6  [ ] [ ]
           |◄─ Warm-up ─►|◄────── Steady State (1F1B) ─────►|◄─ Cooldown ─►|
```
*(注：上图为 $p=4, m=6$ 时考虑 $t_B \approx 2 t_F$ 或等宽时隙抽象下的 1F1B 调度示意，可见 Stage 0 最多同时缓存 $p=4$ 个微批的激活 F1–F4，一旦执行完 F4 紧接着做 B1 就能立即释放微批 1 的激活！)*

- **气泡时间占比**：与 GPipe **完全相同**，$f_{\text{1F1B}} = \frac{p - 1}{m + p - 1}$。
- **峰值在飞微批激活数**：Stage $i$ 在 Warm-up 阶段最多前向堆积 **$p - i$** 个微批（Stage 0 最多 **$p$** 个），与微批总数 $m$ **彻底解耦**！只要 $p$ 固定，哪怕把 $m$ 开到 128 来压低气泡，单卡激活显存上限也锁死在 $p$ 份微批。

#### (4) 交错 1F1B（Interleaved 1F1B / Virtual Pipeline Parallelism）
- 将每个物理设备分配 $v$ 个虚拟阶段（Virtual Stages，总计 $v \cdot p$ 个模型块，每块仅含 $L / (v \cdot p)$ 层）。
- 单个模型块的耗时缩小为 $t_F / v$ 与 $t_B / v$，因此流水线填充与排空的单步气泡也缩小为原来的 $1/v$：
  $$f_{\text{Interleaved}} = \frac{\frac{p - 1}{v}}{m + \frac{p - 1}{v}} = \frac{p - 1}{v \cdot m + p - 1}$$
- **通信与显存代价**：微批激活要在 $p$ 个设备环上绕行 $v$ 圈，**点对点 P2P 通信量放大 $v$ 倍**；在飞微批峰值显存也会略增为 $(1 + \frac{p-1}{v \cdot p}) \dots$ 约与 $p$ 同阶（微批块更小但跨轮次留存）。

#### (5) Zero-Bubble（ZB-H1 / ZB-H2）

![Slide 38](/assets/slides/lec08/slide-38.jpg)

将传统 Backward 拆解为：
- **$B$（Activation Gradient）**：$\nabla_x L = W^T \nabla_z L$，必须串行传给上一级 Stage；
- **$W$（Weight Gradient）**：$\nabla_W L = \nabla_z L \cdot x^T$，只写本地权重梯度缓冲区，**完全无阶段间依赖**。
利用自由悬浮的 $W$ 任务填满尾部与头部气泡（Slide 38），在可容纳约 $2p$ 份激活缓存的条件下（ZB-H2）可将气泡率压至接近 **0%**。

| 流水线调度算法 | 气泡占比 $f_{\text{bubble}}$ | Stage 0 在飞微批激活峰值 | P2P 跨阶段通信量 |
| :--- | :---: | :---: | :---: |
| **朴素逐层** | $\frac{p-1}{p}$ | $1$ | $1\times$ |
| **GPipe (AFAB)** | $\frac{p-1}{m+p-1}$ | **$m$（随微批线性爆炸）** | $1\times$ |
| **标准 1F1B** | $\frac{p-1}{m+p-1}$ | **$p$（与 $m$ 解耦）** | $1\times$ |
| **交错 1F1B ($v$ 块)** | **$\frac{p-1}{v \cdot m + p - 1}$** | $\approx p$（略大于 1F1B） | **$v\times$** |
| **Zero-Bubble (ZB-H2)** | **$\approx 0$** | $\approx 2p$（延迟调度 $W$ 需多存 $x$） | $1\times$ |

---

## 5. 上下文并行（CP）与专家并行（EP）的工程要点

### 5.1 上下文并行（CP / Ring Attention）
当序列长度达到 $128\text{K}$–$1\text{M}$ 时，即便开启 TP+SP（最多 $t=8$），单卡序列长度 $S/8$ 依然高达 $16\text{K}$–$128\text{K}$，FSDP/TP 无法继续扩展序列维。**Context Parallelism（CP）** 将输入序列在所有层（包括 Attention 与 MLP）按 $S \to S/cp$ 切分：
- **MLP 与 Norm 层**：天然无序列耦合，各卡独立计算。
- **Self-Attention 层**：各卡持有局部 $Q_i \in \mathbb{R}^{b \times \frac{S}{cp} \times h}$，在 $cp$ 张卡组成的逻辑环上用 $cp - 1$ 步异步发送/接收 $(K_j, V_j)$ 块，利用在线 Softmax（与 FlashAttention 完全相同的统计量重缩放）逐步累加局部注意力输出。
- **GQA 红利**：由于现代大模型普遍采用 Grouped-Query Attention（如 8 个 KV 头对应 64 个 Q 头），环形传递的 $(K_j, V_j)$ 张量体积仅为完整激活的 $\frac{n_{\text{kv}}}{n_q} = \frac{1}{8}$，因此 CP 可以轻松跨出单机扩展到 16–64 卡（如 Llama 3 长文本阶段的 `CP=16`，Nemotron 3 的 `CP=64`）。

### 5.2 专家并行（EP）与 MoE Parallel Folding

![Slide 53](/assets/slides/lec08/slide-53.jpg)

对于 MoE 模型，每层 FFN 由 $E$ 个稀疏专家组成。为什么 Megatron Core 强调 **Guideline 4（MoE 优先用 EP 而非 TP）**？
- 设输入 token 数为 $T$，Top-$k$ 路由，隐藏维 $h \to d_{\text{ffn}}$。若用 TP切分专家，每个专家本地 GEMM 尺寸缩水为 $\frac{d_{\text{ffn}}}{t}$，容易掉入算术强度不足的访存瓶颈；而 **EP 把完整专家矩阵留在单卡，通过 `All-to-All Dispatch / Combine` 仅传输激活向量的路由副本**。
- **并行折叠（Parallel Folding）**：由于 Attention 没有专家概念（渴望大 TP/CP），而 MoE MLP 渴望大 EP、小 ETP（常设 $\text{ETP}=1$），Megatron Core 将两组并行网解耦：
  $$\text{Attention 网格} = \text{TP} \times \text{CP} \times \text{DP} \times \text{PP}, \qquad \text{MoE 网格} = \text{ETP} \times \text{EP} \times \text{EDP} \times \text{PP}$$
- **前沿重叠技巧（DeepSeek-V3）**：DeepSeek-V3 在跨 8 个节点的 64 卡上跑 `EP=64` 而不设 `TP`（$TP=1$），为了掩盖跨节点 `All-to-All` 的巨大开销，把单个微批的计算拆分为两个半微批交错跑在 DualPipe / 1F1B 调度上（`1F1B A2A Overlap`），让微批 A 的 `All-to-All` 与微批 B 的 Attention/MLP GEMM 并行。

---

## 6. 4D/5D 设备网格映射规则与前沿实战解剖

![Slide 66](/assets/slides/lec08/slide-66.jpg)

当同时开启 TP、CP、PP、DP（以及 MoE 的 EP）时，**物理集群上的 Rank 编号顺序决定了哪一维吃高速 NVLink，哪一维吃慢速 InfiniBand**。

### 6.1 设备网格（Device Mesh）嵌套黄金法则

PyTorch `DeviceMesh` 与 Megatron-LM 统一遵循**“通信越频繁、阻塞越强、带宽要求越高的维度放最内层（连续 Rank）”**的嵌套规则：

$$\text{Device Mesh 轴序（由外到内）} = [\text{DP / FSDP}] \times [\text{PP}] \times [\text{CP}] \times [\text{TP}]$$

在 8 卡单机节点 + InfiniBand 集群中，Rank 步长（Stride）与物理链路的映射关系如下：
1. **最内层 `TP`（步长 = 1，Rank 0–7）**：严格锁在**同一台服务器内部**，独享 900 GB/s NVLink/NVSwitch。
2. **次内层 `CP`（步长 = TP）**：若 $TP \times CP \le 8$ 仍在机内；若长文本需要 $CP=16$，则仅跨相邻少数交换机端口（如 2 台或 16 台机器的一小段子域），且依靠在线 Softmax 计算掩盖环形 KV 传递。
3. **次外层 `PP`（步长 = TP × CP）**：跨多台机器，但只有紧邻 Stage 间存在微弱的**点对点 P2P** 边界通信（$2bsh$ bytes），对跨节点交换机对分带宽毫无压力。
4. **最外层 `DP / FSDP`（步长 = TP × CP × PP）**：跨越整个数据中心多级 Fat-Tree 网络，但梯度 `All-Reduce` / `Reduce-Scatter` 只在局部微批全部累积完之后才触发一次（或通过计算流/通信流异步预取），最能容忍高延迟与多跳网络。

<div class="callout" markdown="1">
<strong>为什么绝不能把 DP 放最内层、把 TP 放最外层？</strong>
若把 TP 放在最外层（步长 = 集群总卡数 / 8），那么每一次 Attention 和 MLP 的阻塞式 <code>All-Reduce</code> 都必须穿过整个数据中心的 Spine 核心交换机；而原本完全可以靠异步预取隐藏的 DP 通信却占用了宝贵的机内 NVLink，导致训练吞吐直接暴跌 50% 以上！
</div>

### 6.2 真实万卡集群账本：Llama 3.1 405B

对照 Slide 66 的 Llama 3.1 405B 预训练第二阶段（16,384 张 H100，序列长度 8,192，全局 16M tokens）：
- 总卡数验证：$TP \times CP \times PP \times DP = 8 \times 1 \times 16 \times 128 = \mathbf{16,384\text{ GPUs}}$。
- 为什么 $PP=16$？405B 参数在 BF16+ZeRO-1 下的权重（$2\Psi \approx 810\text{ GB}$）与优化器分片跨 `TP=8, PP=16` 后，每张卡仅需存放 $405\text{B} / (8 \times 16) \approx \mathbf{3.16\text{B}}$ 参数（权重仅 6.3 GB），彻底留出空间容纳激活值并允许更大的微批/DP 并发。
- 为什么长上下文阶段（131,072 tokens）改为 `TP=8, CP=16, PP=16, DP=8`？总卡数依然是 $8 \times 16 \times 16 \times 8 = 16,384$，但序列暴增 $16\times$ 后，用 `DP` 的 16 倍预算换取 `CP=16`，使每张卡处理的有效序列长度恒定维持在 $131,072 / 16 = 8,192$ tokens，完美复用了原有显存预算！

---

## 7. 深度推导与工程自测题

{% details 自测题 1：计算 Llama 3 405B 单层在 TP=8 下的激活显存与 NVLink 通信时间 %}
**题目**：设模型配置近似 Llama 3 405B：$h = 16384$，注意力头数 $a = 128$，微批大小 $b = 1$，序列长度 $s = 8192$，张量并行度 $t = 8$（跑在单机 8×H100 NVLink 上，单向有效集合带宽约为 $B_{\text{NVLink}} = 350\text{ GB/s}$）。
1. 分别计算开启 **仅 TP** 与 **TP + SP + 选择性激活重计算（FlashAttention）** 时，**单个 Transformer 层**每张 GPU 需保存的激活显存大小（单位：GB，按 $1\text{ GB} = 10^9\text{ B}$）。
2. 计算该层在前向 + 反向过程中，**TP+SP** 每张 GPU 经历的集合通信总传输字节数与通信耗时（单位：ms）。

**解答**：
1. **单层激活显存**：
   先算基础乘积 $s \cdot b \cdot h = 8192 \times 1 \times 16384 = 1.342 \times 10^8$。
   注意计算 $\frac{as}{ht} = \frac{128 \times 8192}{16384 \times 8} = 8$。
   - **仅 TP（无 SP、无 FlashAttention）**：
     $$M_{\text{TP}} = sbh\left(10 + \frac{24}{8} + 5 \times 8\right) = 1.342 \times 10^8 \times (10 + 3 + 40) = 1.342 \times 10^8 \times 53 \approx \mathbf{7.11\text{ GB/层}}$$
     （可见二次注意力项 $40 sbh$ 与冗余的 $10 sbh$ 占据了绝对大头！）
   - **TP + SP + 选择性激活重计算（FlashAttention）**：
     $$M_{\text{TP+SP+SAR}} = sbh\left(\frac{34}{8}\right) = 1.342 \times 10^8 \times 4.25 \approx \mathbf{0.57\text{ GB/层}}$$
     激活显存直接暴降 **$12.5\times$**！如果该 Stage 负责 $L/p = 126 / 16 \approx 8$ 层且在飞微批上限为 $p = 16$，则总激活峰值仅 $0.57 \times 8 \times 16 \approx 73\text{ GB}$（还可通过虚拟流水线与局部微批进一步压至 80GB HBM 安全线内）。

2. **单层通信量与 NVLink 耗时**：
   - 无论是否开启 SP，每层（1 次 Attn + 1 次 MLP）共等价于 4 次 `All-Reduce`（即 4 组 `All-Gather + Reduce-Scatter`），在 BF16（2 字节）下每卡实际发送字节数为：
     $$\text{Bytes} = 16 \cdot b \cdot s \cdot h \cdot \frac{t-1}{t} = 16 \times 1.342 \times 10^8 \times \frac{7}{8} \approx \mathbf{1.88\text{ GB}}$$
   - 在 $350\text{ GB/s}$ 有效 NVLink 带宽下，理论通信耗时：
     $$T_{\text{comm}} = \frac{1.88\text{ GB}}{350\text{ GB/s}} \approx \mathbf{5.37\text{ ms/层}}$$
   - 若把这 $1.88\text{ GB}$ 放到跨节点 InfiniBand（$50\text{ GB/s}$）上，单层光通信就要耗时 **$37.6\text{ ms}$**（$7\times$ 恶化），这从定量上解释了为何 TP 绝不能跨出高带宽节点域！
{% enddetails %}

{% details 自测题 2：GPipe vs 1F1B vs 交错 1F1B 的气泡率与显存峰值计算 %}
**题目**：某集群采用流水线并行 $p = 8$，微批数量 $m = 32$。已知在无并行切分约束下，单个微批的单层前反向激活缓存合计为 $1.2\text{ GB}$/stage。
1. 分别计算 **GPipe**、**标准 1F1B** 与 **交错 1F1B（$v = 4$ 个虚拟阶段）** 的流水线气泡时间占总步时间的比例 $f_{\text{bubble}}$。
2. 分别计算 GPipe 与标准 1F1B 下，**Stage 0** 在单卡上所需的峰值激活显存总量。

**解答**：
1. **气泡时间占比**：
   - **GPipe**：
     $$f_{\text{GPipe}} = \frac{p - 1}{m + p - 1} = \frac{8 - 1}{32 + 8 - 1} = \frac{7}{39} \approx \mathbf{17.95\%}$$
   - **标准 1F1B**：气泡形态与总槽位数与 GPipe 严格一致，因此：
     $$f_{\text{1F1B}} = \frac{7}{39} \approx \mathbf{17.95\%}$$
   - **交错 1F1B（$v = 4$）**：每个物理阶段拆成 4 块交错运行（注意 $m = 32$ 为 $p = 8$ 的整数倍）：
     $$f_{\text{Interleaved}} = \frac{p - 1}{v \cdot m + p - 1} = \frac{7}{4 \times 32 + 7} = \frac{7}{135} \approx \mathbf{5.19\%}$$
     气泡率从近 18% 直接压低到 5% 左右（代价是阶段间点对点激活通信量变成 $4\times$）。

2. **Stage 0 峰值激活显存**：
   - **GPipe**：Stage 0 必须跑完所有 32 个微批的前向才会迎来第一个反向释放，因此峰值缓存 $= 32 \times 1.2\text{ GB} = \mathbf{38.4\text{ GB}}$。
   - **标准 1F1B**：Stage 0 在 Warm-up 跑完 $p = 8$ 个微批后即进入稳态 1F1B 边算边释放，因此峰值缓存 $= 8 \times 1.2\text{ GB} = \mathbf{9.6\text{ GB}}$（节省 **$4\times$** 激活显存！）。
{% enddetails %}

{% details 自测题 3：为 1024 卡 H100 集群设计 4D 并行设备网格（200B Dense 模型，128K 长上下文） %}
**题目**：你拥有 128 台服务器，每台配 8 张 H100 80GB GPU（总计 $128 \times 8 = 1024$ GPUs），机内 NVLink 900 GB/s，机间 IB 400 Gbps（50 GB/s）。现需在 **128K（$131,072$）长上下文**下训练一个 **200B 稠密模型**（约 100 层，$h=12288$，BF16 + ZeRO-1 优化器，每卡最大允许约 3.2B 参数静态模型切片以留足激活空间）。全局 Batch Size 为 $16\text{M}$ tokens（即 $128$ 条 128K 序列）。请给出最优的 `[DP, PP, CP, TP]` 维度组合与物理拓扑排布理由。

**解答**：
1. **确定 `TP`**：由于机内正好有 8 卡 NVLink，且 $200\text{B}$ 模型极宽（$h=12288$），优先吃满节点内高带宽域，取 **`TP = 8`**（Rank 步长 1，完全留在单机内）。
2. **确定 `PP`**：按静态显存预算，总参数 200B，经过 `TP=8` 后剩余 $200/8 = 25\text{B}$/stage。若要每卡静态参数切片 $\le 3.2\text{B}$，至少需要 $PP \ge 25 / 3.2 \approx 7.8$，取对齐 2 的幂次 **`PP = 8`**（或若层数允许取 10/8；假设 96–104 层取 $PP = 8$，每卡持 $200 / (8 \times 8) \approx 3.125\text{B}$ 参数，在 ZeRO-1 下静态权重+梯度约 $12.5\text{ GB}$ + 分片优化器状态 $< 6\text{ GB}$）。
3. **权衡 `CP` 与 `DP`**：
   - 剩余可用并行度预算 $= 1024 / (TP \times PP) = 1024 / 64 = \mathbf{16}$。
   - 因为序列长达 **128K**，若 $CP = 1$，单卡在 TP=8+SP 下每层激活仍需处理 $131072 / 8 = 16384$ tokens/微批，且跨 $PP=8$ 在飞 $p=8$ 份微批叠加，极易 OOM；此外全局序列数共有 128 条。
   - 若将剩余 16 拆分为 **`CP = 4, DP = 4`** 或 **`CP = 8, DP = 2`**：
     - 选 **`CP = 8, DP = 2`** 时：每条 128K 序列先经过 $CP=8$ 切分成 $16\text{K}$，再经由节点内 $TP=8+SP$ 切分，激活显存彻底安全；同时每个 DP 组分配到 $128 / 2 = 64$ 条序列，正好作为 $m = 64$ 个微批喂给 $PP = 8$ 的流水线（$f_{\text{1F1B}} = \frac{7}{64+7} \approx 9.9\%$，若再开 $v=2$ 交错 1F1B 可压至 **$5.2\%$**！）。
     - 若选 **`CP = 4, DP = 4`**（配合局部选择性重计算）：每个 DP 组分配 $m = 128/4 = 32$ 个微批（1F1B 气泡 $7/39 \approx 18\%$，交错 $v=2$ 后为 $9.9\%$），在激活显存允许的前提下有更大的 DP 与更少 CP 跨机环通信。实际工程中通常取 **`[DP=2, PP=8, CP=8, TP=8]`** 或 **`[DP=4, PP=8, CP=4, TP=8]`** 并通过显存分析器实测确定。
4. **物理设备网格排布（由内到外）**：
   `Mesh = [DP, PP, CP, TP]`，即每台 8 卡机器内部构成完整的 `TP=8` 组；每 4 或 8 台相邻节点构成 `CP` 环形注意力组；再往上跨越 8 个 `CP` 域串联 `PP=8` 点对点流水线；最后最外层通过 `DP` 组跑异步 ZeRO-1 `Reduce-Scatter + All-Gather`。
{% enddetails %}
