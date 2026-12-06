承接 [Lecture 5 GPU 与 TPU 微架构](../lec05-gpus-tpus/) 与 [Lecture 6 核函数剖析与 Triton 实战](../lec06-kernels-triton/) 对单卡存储层次的剖析，本讲（完整对应官方讲义 [`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/main/lecture_07.py) 与 Modal CUDA 13.2 实测日志 `lecture_07_stdout.txt`）将系统边界从**单卡片上存储**扩展至**多卡与多节点集群互联**。无论是在单卡内还是跨数百台机器，底层物理瓶颈始终一致：**算术逻辑单元（ALU / Tensor Core）远离数据（Data）**。单卡内靠 **算子融合与分块**（Fusion / Tiling）压缩 HBM 访存；多卡间靠 **副本复制与分片**（Replication / Sharding）压缩跨卡通信。

<div class="intuition-box">
<div class="box-label">本讲两条核心主线与多卡训练的两大动因（lecture_07.py）</div>

**为什么必须走向多卡训练？**
1. **突破单卡显存容量上限**：模型权重、梯度、优化器状态与前向激活值之和超出单张 GPU 的 HBM 容量；
2. **获取更高聚合算力（FLOPs）**：即便模型装得下单卡，仍需汇集更多 GPU 并行加速训练收敛。

**全文知识架构**：
- **Part 1（分布式通信基石）**：硬件互联带宽金字塔与 RDMA / NCCL 机制 $\to$ 八大集合通信原语与 `All-Reduce = Reduce-Scatter + All-Gather` 分解 $\to$ `torch.distributed` 实战与 Hockney $\alpha\text{–}\beta$ 带宽基准推导；
- **Part 2（分布式训练范式）**：以 Transformer 计算主力**深度 MLP** 为载体，逐行解剖 **数据并行（DDP）与梯度分桶**、**ZeRO-1 / ZeRO-2 / ZeRO-3（FSDP）** 静态显存与通信账本，以及 **张量并行（TP）** 与 **流水线并行（PP）** 的核心实现与数学边界。

</div>

---

## 1. 统一视角与多机硬件互联金字塔

### 1.1 从单卡存储墙到集群带宽悬崖

将单卡内部的片上存储与现代数据中心的多机网络放在同一坐标系下，可以看到清晰的**广义存储与通信层级（Generalized Hierarchy）**：从最快的单卡 L1 / 共享内存，到 HBM，再到单机多卡 NVLink / NVSwitch，最后到跨节点 InfiniBand 与跨 Pod 以太网。

![现代数据中心 GPU 节点与集群互联架构示意：单节点内 8 卡经 NVLink 接入 NVSwitch，跨节点经 PCIe 与 HCA 网卡接入 InfiniBand，跨 Pod 经 CPU 与以太网互联](/assets/images/gpu-node-overview.png)

下表完整汇总 `lecture_07.py` 给出的家庭/经典环境与现代数据中心硬件互联规格，量化跨越每一级拓扑边界时的**带宽悬崖（Bandwidth Cliff）**：

| 硬件层级 | 通信域规模 | 代表介质 / 协议 | 典型有效带宽 | 典型延迟（$\alpha$） | 主导并行与优化手段 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L1 / Shared Memory** | 单卡 SM 内部 | 片上 SRAM | $\sim 30\text{–}60\text{ TB/s}$ | $\sim 20\text{–}30\text{ ns}$ | Triton Tiling、FlashAttention |
| **HBM 显存** | 单卡内部 | HBM3e（B200 / H100） | **$8\text{ TB/s}$**（B200） / $3.35\text{ TB/s}$（H100） | $\sim 100\text{–}200\text{ ns}$ | 算子融合、Activation Checkpointing |
| **单节点多卡互联** | 8 卡/节点（**GB200/GB300 NVL72** 扩至 **72 卡**） | **NVLink 5.0 + NVSwitch** | **$1.8\text{ TB/s}$** 双向（B200；$900\text{ GB/s}$ 单向） | $\sim 1\text{–}3\;\mu\text{s}$ | **张量并行（TP）**、节点内 FSDP |
| **经典单机总线** | 单节点 GPU ↔ CPU / NIC | **PCIe x16**（Gen5 / Gen7） | $64\text{ GB/s}$（Gen5） / **$242\text{ GB/s}$**（Gen7） | $\sim 1\text{–}5\;\mu\text{s}$ | 主机数据加载、CPU Offload（带宽墙） |
| **Pod 内跨节点** | 典型 **256 节点 / Pod** | **InfiniBand**（PCIe $\to$ HCA $\to$ IB） / **RoCE** | **$\sim 0.05\text{ TB/s}$**（$50\text{ GB/s}$，400 Gbps） | $\sim 2\text{–}10\;\mu\text{s}$ | **数据并行（DDP / ZeRO）**、**流水线并行（PP）** |
| **跨 Pod / 经典多机** | $N$ 个 Pod / 家庭多机 | 标准 TCP/IP **Ethernet**（经 PCIe $\to$ CPU） | $\sim 200\text{ MB/s}$（经典/家庭）至 $12.5\text{ GB/s}$ | $> 50\text{–}200\;\mu\text{s}$ | 跨集群低频同步、离线数据拉取 |

> **前沿机柜演进（Scale-Up 域扩张）**：传统单机 NVLink 域上限为 8 张 GPU；NVIDIA **GB200 / GB300 NVL72** 通过每托盘 8 卡、每机柜 9 托盘的铜缆背板互联，将 **72 张 GPU** 纳入同一个全互联 NVLink 域内，把原本必须跨 InfiniBand 的张量并行与专家并行（EP）重新拉回 TB/s 级高速域。

### 1.2 旁路 CPU：为什么 RDMA 是跨节点训练的硬性前提

标准以太网（Ethernet）与 InfiniBand / RoCE 的核心分水岭不在于线缆本身，而在于**数据传输路径是否需要经过操作系统内核与 CPU**：

```text
标准以太网 TCP/IP 路径（双端 CPU 深度介入，多次内存拷贝）：
  GPU_0 HBM ──PCIe──▶ CPU_0 Kernel Socket Buffer ──CPU构建TCP包──▶ NIC_0 Ring Buffer
                                                                          │ (Ethernet)
  GPU_1 HBM ◀─PCIe── CPU_1 Kernel Socket Buffer ◀──CPU解析TCP包── NIC_1 Ring Buffer

GPUDirect RDMA 路径（InfiniBand / RoCE，完全旁路 CPU 与内核协议栈）：
  GPU_0 HBM ◀════PCIe════▶ HCA / RDMA NIC_0 ◀═══IB / RoCE═══▶ HCA / RDMA NIC_1 ◀════PCIe════▶ GPU_1 HBM
```

- **传统以太网开销**：数据必须从 GPU 拷贝至主机内核态 Socket 缓冲区，由 CPU 封装 TCP/IP 报文，再写入网卡环形缓冲区（Ring Buffer），对端反向解包，带来极高的软件延迟与 CPU 算力消耗。
- **RDMA（Remote Direct Memory Access）**：允许一台机器上的 GPU 直接读写远端机器 GPU 的显存，全程零 CPU 介入、零内核拷贝。
- **InfiniBand vs RoCE**：InfiniBand 原生支持 RDMA 且拥塞控制极佳，是超算与前沿大模型集群的主力；**RoCE（RDMA over Converged Ethernet）** 在以太网链路层实现旁路 CPU 的 RDMA，成本更低但无损流控与尾延迟通常略弱于 InfiniBand（例如 Meta 在大规模 Llama 训练集群中广泛采用 RoCE）。

### 1.3 NCCL 的底层职责

硬件互联之上，**NCCL（NVIDIA Collective Communication Library）**（参见 [NVIDIA GTC Spring 21 NCCL 架构解析](https://www.nvidia.com/en-us/on-demand/session/gtcspring21-s31880/)）负责将高层集合通信语义编译为底层硬件数据包传输：

1. **硬件拓扑自动探测**：启动时探测节点数、GPU 编号、PCIe 交换树、NVLink / NVSwitch 与 InfiniBand HCA 亲和性；
2. **通信路径优化**：根据张量大小与集群拓扑自动选择最优逻辑路由（例如小张量走 **Double Binary Tree**，大张量走 **Ring**）；
3. **启动 GPU 收发内核**：在 CUDA Stream 上直接发射 GPU 内核完成显存读写、规约算术与跨卡数据收发，尽量避免主机 CPU 串行干预。

---

## 2. 集合通信原语全景（`collective_operations`）

### 2.1 Rank、World Size 与集合通信抽象

**集合通信（Collective Operations）** 源自 1980 年代的经典并行计算体系（参见 [Wikipedia: Collective operation](https://en.wikipedia.org/wiki/Collective_operation)）。相比手动编写零散的点对点（Point-to-Point）收发逻辑，集合通信声明的是**跨越全部参与设备的全局通信模式**，从而允许底层通信库（如 NCCL / MPI）针对硬件拓扑进行流水线与路由全局优化。

![分布式集群中的 Rank 与 World Size 概念示意：4 张 GPU 组成 World Size = 4 的通信域，每张卡拥有唯一编号 Rank 0 至 Rank 3](/assets/images/ranks.png)

- **Rank**：通信组内单个设备/进程的唯一整型编号，范围为 $0, 1, \dots, P - 1$（例如 `0, 1, 2, 3`）；
- **World Size（记作 $P$）**：参与当前通信域的设备总数（例如 `4`）。

### 2.2 八大集合原语输入输出矩阵与工程用途

下表完整还原 `lecture_07.py` 中 4 卡（`world_size = 4`）示例的全部 8 种原语（分为**四大基础原语**、**三大主力原语**与 **MoE 通用原语**），展示精确的张量输入输出变换与训练场景：

| 分类 | 原语名称 | 4 卡输入（`Rank 0` ~ `Rank 3`） | 4 卡输出（`Rank 0` ~ `Rank 3`） | 核心语义与大模型训练用途 |
| :--- | :--- | :--- | :--- | :--- |
| **基础** | **Broadcast** | `R0: [0,1,2,3]` | `R0..R3: [0,1,2,3]` | 将 `Rank 0` 张量完整复制给所有 Rank。**场景**：`Rank 0` 加载初始 Checkpoint 后同步给全集群 |
| **基础** | **Scatter** | `R0: [0,1,2,3]` | `R0:[0]`, `R1:[1]`, `R2:[2]`, `R3:[3]` | 将 `Rank 0` 张量切分并分发至各 Rank。**定位**：理解 `Reduce-Scatter` 的垫脚石 |
| **基础** | **Gather** | `R0:[0]`, `R1:[1]`, `R2:[2]`, `R3:[3]` | `R0: [0,1,2,3]` | `Scatter` 的逆操作，将各卡分片汇聚到 `Rank 0`。**定位**：理解 `All-Gather` 的垫脚石 |
| **基础** | **Reduce** | `R0:[0]`, `R1:[1]`, `R2:[2]`, `R3:[3]` | `R0: [6]`（`0+1+2+3`） | 对各卡张量执行结合律/交换律规约（`sum`/`min`/`max`）并汇至 `Rank 0`。**定位**：理解 `All-Reduce` 的垫脚石 |
| **主力** | **All-Gather** | `R0:[0]`, `R1:[1]`, `R2:[2]`, `R3:[3]` | `R0..R3: [0,1,2,3]` | 向**所有 Rank** 执行 Gather。**场景**：每卡仅存参数分片（FSDP），前向计算前拼接出完整权重 |
| **主力** | **Reduce-Scatter** | `R0:[0,1,2,3]`<br>`R1:[1,2,3,4]`<br>`R2:[2,3,4,5]`<br>`R3:[3,4,5,6]` | `R0:[6]`（dim 0 和）<br>`R1:[10]`（dim 1 和）<br>`R2:[14]`（dim 2 和）<br>`R3:[18]`（dim 3 和） | 按切片维度分别规约后，将第 $r$ 份结果仅存放在 `Rank r`。**场景**：反向传播后求和梯度并**分片存储**（ZeRO / FSDP） |
| **主力** | **All-Reduce** | `R0:[0,1,2,3]`<br>`R1:[1,2,3,4]`<br>`R2:[2,3,4,5]`<br>`R3:[3,4,5,6]` | `R0..R3: [6,10,14,18]` | 对所有 Rank 对应位置执行规约，并将完整结果分发给所有 Rank。**场景**：DDP 反向同步梯度并保持完整副本 |
| **MoE** | **All-to-All** | `R0:[0,1,2,3]`<br>`R1:[4,5,6,7]`<br>`R2:[8,9,10,11]`<br>`R3:[12,13,14,15]` | `R0:[0,4,8,12]`<br>`R1:[1,5,9,13]`<br>`R2:[2,6,10,14]`<br>`R3:[3,7,11,15]` | 最通用的通信模式：每个 Rank 向每个其他 Rank 发送各自专属张量。**场景**：MoE 专家并行中将 Token 路由至对应 Expert 所在卡 |

关于 **All-to-All** 的两个关键性质：
1. 当各卡向目标卡发送的数据切分**均衡（Balanced Splits）** 时，把 4 个 Rank 的输入按行排成 $4 \times 4$ 矩阵，All-to-All 的输出精确等价于**矩阵转置（Matrix Transpose）**；
2. All-to-All 同样支持**非均衡切分（Unbalanced Splits）**（对应 MoE 中路由器对不同专家分配的 Token 数不等），但为避免长尾木桶效应与显存溢出，MoE 训练必须通过负载均衡损失尽量维持切分均衡。

**快速记忆法则（Terminology Mnemonic）**：
- **Reduce**：执行满足结合律与交换律的规约运算（如 `sum`、`min`、`max`）；
- **Scatter / Gather**：互为逆操作（一拆多 vs 多拼一）；
- **All-**：前缀 `All` 表示**目标接收方是全部设备**（而不只是 `Rank 0`）。

### 2.3 核心代数等价：`All-Reduce = Reduce-Scatter + All-Gather`

<div class="formula-card">
<div class="box-label">分布式训练第一代数恒等式</div>

$$\operatorname{AllReduce}(X^{(0)}, \dots, X^{(P-1)}) \;\equiv\; \operatorname{AllGather}\!\Big(\operatorname{ReduceScatter}(X^{(0)}, \dots, X^{(P-1)})\Big)$$

- **为什么这一分解至关重要？**
  1. **通信算法层面**：Ring All-Reduce 在物理上就是先做一轮 Ring Reduce-Scatter、再做一轮 Ring All-Gather，两阶段耗时完全对称；
  2. **系统架构层面**：把 `All-Reduce` 拆成两半后，就可以在 `Reduce-Scatter`（得到分片梯度）与 `All-Gather`（广播更新后的权重）之间**插入优化器更新步骤**——这正是 **ZeRO-1 / ZeRO-2 / ZeRO-3（FSDP）** 在几乎不增加或仅增加少量通信代价下大幅削减显存的数学根源。

</div>

---

## 3. `torch.distributed` 实战与 NCCL 带宽基准推导

### 3.1 进程组初始化与多进程骨架

PyTorch 通过 [`torch.distributed`](https://pytorch.org/docs/stable/distributed.html) 提供统一的集合通信接口（如 `dist.all_reduce`、`dist.reduce_scatter_tensor`、`dist.all_gather_into_tensor`），并支持不同硬件后端：CPU 上使用 **`gloo`**，NVIDIA GPU 上使用 **`nccl`**。虽然 PyTorch 也封装了 `FullyShardedDataParallel` 等高层算法，但本讲直接从底层原语写起以看清每一个字节的流向。

以下是 `lecture_07.py` 中用于拉起多进程分布式环境的完整基础设施代码：

```python
def setup(rank: int, world_size: int):
    """在每个工作进程启动时初始化分布式通信组。"""
    # 指定主协调节点（Rank 0）的地址与端口，仅用于握手协调；
    # 真正的张量通信流量全部经由 NCCL（NVLink / InfiniBand）直接传输。
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "15623"

    if torch.cuda.is_available():
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    else:
        dist.init_process_group("gloo", rank=rank, world_size=world_size)


def cleanup():
    """退出前销毁进程组，释放 NCCL 通信上下文与显存缓冲区。"""
    torch.distributed.destroy_process_group()


def spawn(func: Callable, world_size: int, *args, **kwargs):
    """启动 world_size 个异步进程分别执行 func(rank, world_size, ...)。"""
    if not sys.gettrace():
        args = (world_size,) + args + tuple(kwargs.values())
        mp.spawn(func, args=args, nprocs=world_size, join=True)
    else:
        # 教学 edtrace 单进程跟踪模式下禁用分布式通信（替换为 no-op）
        with DisableDistributed():
            args = (0, world_size,) + args + tuple(kwargs.values())
            func(*args)
```

> **工程细节**：`MASTER_ADDR` / `MASTER_PORT` 仅构成 TCP Rendezvous（集合点），供各进程在 `init_process_group` 时交换 NCCL Unique ID 并建链；建立通信器后，所有梯度和激活数据走 GPU 间高速互联，不经过该 TCP 端口。

### 3.2 集合原语代码与 Modal CUDA 13.2 实测日志核验

`collective_operations_main` 在 4 张 GPU 上顺序验证 `all_reduce`、`reduce_scatter_tensor` 与 `all_gather_into_tensor`：

```python
def collective_operations_main(rank: int, world_size: int):
    """每个进程 (rank = 0, ..., world_size - 1) 异步并发执行本函数。"""
    setup(rank, world_size)

    ### 1. All-reduce（原地修改张量）
    dist.barrier()  # 同步所有进程，保证打印输出按阶段对齐
    data = tensor([0., 1, 2, 3], device=cuda_if_available(rank)) + rank
    print(f"Rank {rank} [before all-reduce]: {data}", flush=True)
    dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)
    print(f"Rank {rank} [after all-reduce]: {data}", flush=True)

    ### 2. Reduce-scatter（输入长度 world_size，输出长度 1）
    dist.barrier()
    input = torch.arange(world_size, dtype=torch.float32, device=cuda_if_available(rank)) + rank
    output = torch.empty(1, device=cuda_if_available(rank))
    print(f"Rank {rank} [before reduce-scatter]: input = {input}, output = {output}", flush=True)
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    print(f"Rank {rank} [after reduce-scatter]: input = {input}, output = {output}", flush=True)

    ### 3. All-gather（将 reduce-scatter 的输出拼回完整张量）
    dist.barrier()
    input = output
    output = torch.empty(world_size, device=cuda_if_available(rank))
    print(f"Rank {rank} [before all-gather]: input = {input}, output = {output}", flush=True)
    dist.all_gather_into_tensor(output_tensor=output, input_tensor=input, async_op=False)
    print(f"Rank {rank} [after all-gather]: input = {input}, output = {output}", flush=True)

    cleanup()
```

对照官方实测日志 `lecture_07_stdout.txt`（CUDA 13.2，4 卡）：

```text
Rank 3 [before all-reduce]: tensor([3., 4., 5., 6.], device='cuda:3')
Rank 1 [before all-reduce]: tensor([1., 2., 3., 4.], device='cuda:1')
Rank 2 [before all-reduce]: tensor([2., 3., 4., 5.], device='cuda:2')
Rank 0 [before all-reduce]: tensor([0., 1., 2., 3.], device='cuda:0')
Rank 0 [after all-reduce]:  tensor([ 6., 10., 14., 18.], device='cuda:0')
... (Rank 1, 2, 3 均得到 tensor([ 6., 10., 14., 18.]))

Rank 0 [after reduce-scatter]: input = tensor([0., 1., 2., 3.]), output = tensor([6.])
Rank 1 [after reduce-scatter]: input = tensor([1., 2., 3., 4.]), output = tensor([10.])
Rank 3 [after reduce-scatter]: input = tensor([3., 4., 5., 6.]), output = tensor([18.])
Rank 2 [after reduce-scatter]: input = tensor([2., 3., 4., 5.]), output = tensor([14.])

Rank 0 [before all-gather]: input = tensor([6.]),  output = tensor([ 0., 10., 14., 18.])  # torch.empty 复用未清零显存
Rank 0 [after all-gather]:  input = tensor([6.]),  output = tensor([ 6., 10., 14., 18.])
... (Rank 1, 2, 3 均得到 tensor([ 6., 10., 14., 18.]))
```

日志中两个值得留意的底层现象：
1. **多进程异步交错输出**：即使前有 `dist.barrier()`，各进程打印顺序仍是非确定性的（如 `Rank 3, 1, 2, 0`）；
2. **显存分配器复用未清零内存**：`before all-gather` 打印的 `torch.empty(world_size)` 出现了前一步残留的数值（`[0., 10., 14., 18.]`），因为 PyTorch CUDA Caching Allocator 会直接复归刚释放的显存块而不做清零；经过 `all_gather_into_tensor` 覆盖写入后，4 张卡精确复现 `[6., 10., 14., 18.]`，实验验证了 `All-Reduce = Reduce-Scatter + All-Gather`。

### 3.3 Hockney $\alpha\text{–}\beta$ 模型与 Ring All-Reduce 完整数学推导

要定量评估集合通信的实测效率，必须引入分布式系统最核心的 **Hockney $\alpha\text{–}\beta$ 通信模型**：单次点对点发送大小为 $m$ 字节的消息，耗时为

$$T_{\text{msg}}(m) = \alpha + \frac{m}{\beta}$$

其中 $\alpha$ 为单次消息启动与传输固定延迟（Latency，单位 $\text{s}$），$\beta$ 为单向链路有效带宽（Bandwidth，单位 $\text{Bytes/s}$）。

<div class="formula-card">
<div class="box-label">Ring Reduce-Scatter / All-Gather / All-Reduce 耗时与总线带宽严格推导</div>

设 $P$ 张 GPU 组成逻辑单向环（Rank $r$ 向 $(r+1)\bmod P$ 发送，同时从 $(r-1)\bmod P$ 接收），每张卡持有总大小为 $M$ 字节的张量，均分为 $P$ 个连续切片（Chunk），每个切片大小为 $m = M / P$ 字节。

**步骤 1：Ring Reduce-Scatter（共 $P - 1$ 跳）**
- 在第 $k \in \{0, 1, \dots, P-2\}$ 跳中，Rank $r$ 发送切片 $(r - k)\bmod P$ 给下游邻居，同时接收上游邻居发来的切片 $(r - k - 1)\bmod P$ 并原地累加（`+=`）。
- 经过 $P - 1$ 跳后，每张卡精确持有某 1 个切片的完整全局求和结果（共 $M / P$ 字节）。
- **单卡发送量**与**阶段耗时**：
  $$V_{\text{RS}}^{\text{per-rank}} = (P - 1)\cdot \frac{M}{P} = \frac{P - 1}{P}\,M, \qquad T_{\text{RS}}(M, P) = (P - 1)\left(\alpha + \frac{M}{P\beta}\right) = (P - 1)\alpha + \frac{P - 1}{P}\cdot\frac{M}{\beta}$$

**步骤 2：Ring All-Gather（共 $P - 1$ 跳）**
- 每张卡将手中已归约完成的切片（$M / P$ 字节）沿环传递 $P - 1$ 跳，直接覆盖写入邻居对应槽位（无需加法）。
- 经过 $P - 1$ 跳后，所有 $P$ 张卡均恢复完整的 $M$ 字节归约结果。
- **单卡发送量**与**阶段耗时**与 Reduce-Scatter 完全对称：
  $$V_{\text{AG}}^{\text{per-rank}} = \frac{P - 1}{P}\,M, \qquad T_{\text{AG}}(M, P) = (P - 1)\alpha + \frac{P - 1}{P}\cdot\frac{M}{\beta}$$

**步骤 3：合并 Ring All-Reduce 总耗时**
$$T_{\text{AR}}(M, P) = T_{\text{RS}} + T_{\text{AG}} = 2(P - 1)\alpha + \mathbf{2\frac{P - 1}{P}}\cdot\frac{M}{\beta}$$

**步骤 4：算法带宽（`algbw`）与总线带宽（`busbw`）换算**
- 实测墙钟耗时记为 $\Delta t$。定义**算法带宽**为有效数据规模与耗时之比：$\text{algbw} = \dfrac{M}{\Delta t}$；
- 全集群 $P$ 条链路累计搬运字节数为 $P \times 2\frac{P-1}{P}M = 2(P-1)M$，除以总链路时间 $P\cdot \Delta t$，即得单卡物理链路的**有效总线带宽（Bus Bandwidth）**：
  $$\text{busbw}_{\text{AR}} = \frac{2(P - 1)M}{P \cdot \Delta t} = 2\frac{P - 1}{P}\cdot \text{algbw}, \qquad \text{busbw}_{\text{RS}} = \frac{(P - 1)M_{\text{in}}}{P \cdot \Delta t} = \frac{P - 1}{P}\cdot \text{algbw}$$

</div>

上述公式立即揭示了 `lecture_07.py` 注释中的三个关键系统结论：
1. **大张量区带宽与卡数 $P$ 无关**：当 $M \gg 2 P^2 \alpha \beta$ 时，延迟项可忽略，令 $T_{\text{AR}} \approx 2\frac{P-1}{P}\frac{M}{\beta}$，则 $\text{busbw}_{\text{AR}} \approx \beta$——只要单卡出口链路带宽 $\beta$ 固定，从 8 卡扩到 1024 卡，Ring All-Reduce 的单卡吞吐上限依然逼近 $2\frac{P-1}{P} \to 2\times$ 有效流量下的物理峰值 $\beta$；
2. **与逻辑拓扑（Ring 或 Tree）无关**：`busbw` 衡量的是硬件链路被驱动到多接近物理上限的标准标尺，因此 `nccl-tests` 统一以 `busbw` 跨规模对比集群健康度；
3. **中小张量区为何切换 Double Binary Tree**：Ring 的延迟项 $2(P-1)\alpha$ 随卡数 $P$ **线性膨胀**，在百卡/千卡规模下传输小张量（如 LayerNorm 梯度）会被延迟击穿；**双二叉树（Double Binary Tree）** 将通信树高压缩至 $O(\log P)$，延迟降至 $O(\alpha \log P)$ 且双树互补跑满全双工带宽。NCCL 会在运行期根据张量大小与 $P$ 自动在 Tree 与 Ring 间切换。

### 3.4 NCCL 带宽基准测试代码与 Modal 实测验算

`lecture_07.py` 通过 `all_reduce()` 与 `reduce_scatter()` 两个基准函数实测 NCCL 有效总线带宽（参考官方推荐阅读：[NVIDIA nccl-tests PERFORMANCE.md#allreduce](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#allreduce) 与 [stas00/ml-engineering `all_reduce_bench.py`](https://github.com/stas00/ml-engineering/blob/master/network/benchmarks/all_reduce_bench.py)）：

```python
def all_reduce(rank: int, world_size: int, num_elements: int):
    setup(rank, world_size)
    data = torch.randn(num_elements, device=cuda_if_available(rank))

    # Warmup（预热 NCCL 通信缓冲区与 CUDA 上下文）
    dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)
    torch.cuda.synchronize()  # 等待 GPU 核函数执行完毕
    dist.barrier()            # 等待所有进程站在同一起跑线

    # 正式计时
    start_time = time.time()
    dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)
    torch.cuda.synchronize()
    dist.barrier()
    end_time = time.time()

    duration = end_time - start_time
    dist.barrier()
    size_bytes = data.element_size() * data.numel()
    sent_bytes = size_bytes * 2 * (world_size - 1)  # 全集群总搬运量：2(P-1)M
    total_duration = world_size * duration          # 全集群总链路时间：P * dt
    bandwidth = sent_bytes / total_duration         # 等价于 2(P-1)/P * M / dt (busbw)
    print(f"[all_reduce] Rank {rank}: all_reduce measured bandwidth = {round(bandwidth / 1024**3)} GB/s", flush=True)
    cleanup()
```

对照 `reduce_scatter()` 的关键差异：

```python
def reduce_scatter(rank: int, world_size: int, num_elements: int):
    setup(rank, world_size)
    # 注意！每张卡的输入形状为 (world_size, num_elements)，总大小是 all_reduce 输入的 4 倍
    input = torch.randn(world_size, num_elements, device=cuda_if_available(rank))
    output = torch.empty(num_elements, device=cuda_if_available(rank))

    # Warmup + synchronize + barrier ...
    # 正式计时 dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False) ...

    data_bytes = input.element_size() * input.numel()
    sent_bytes = data_bytes * (world_size - 1)  # 无 2x 因子：仅有 Reduce-Scatter 一阶段
    total_duration = world_size * duration
    bandwidth = sent_bytes / total_duration
    cleanup()
```

以下汇总 `lecture_07_stdout.txt` 在 4 卡（`num_elements = 100 * 1024**2 = 104,857,600`，`float32`）下的完整实测数据：

| 基准测试 | 每卡输入张量大小 | 单卡实际发送量（$P=4$） | Rank 0 耗时 / 带宽 | Rank 1 耗时 / 带宽 | Rank 2 耗时 / 带宽 | Rank 3 耗时 / 带宽 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`all_reduce`** | $400\text{ MiB}$ | $\frac{2\times 3}{4}\times 400 = \mathbf{600\text{ MiB}}$ | `1.60 ms` / `366 GB/s` | `1.50 ms` / `390 GB/s` | `1.38 ms` / `426 GB/s` | `1.38 ms` / `425 GB/s` |
| **`reduce_scatter`** | $1600\text{ MiB}$ | $\frac{3}{4}\times 1600 = \mathbf{1200\text{ MiB}}$ | `2.61 ms` / `450 GB/s` | `2.47 ms` / `475 GB/s` | `2.39 ms` / `490 GB/s` | `2.39 ms` / `490 GB/s` |

> **关键现象解读**：
> 1. **为何 `reduce_scatter` 耗时（`2.39 ms`）接近 `all_reduce`（`1.38 ms`）的两倍？** 因为 `reduce_scatter` 的输入形状设成了 `(world_size, num_elements)`（$1600\text{ MiB}$，是 `all_reduce` 输入的 $4\times$），导致单卡实际发送数据量达到 $1200\text{ MiB}$（恰好是 `all_reduce` 的 $2\times$）。由于单包更大、固定启动开销占比更低，测得总线带宽也进一步爬升至 `490 GB/s`（按 $1024^3$ 即 GiB/s 换算）。
> 2. **为何各 Rank 测得耗时略有差异（如 Rank 0 为 `1.60 ms`，Rank 2/3 为 `1.38 ms`）？** 代码用主机 CPU 墙钟 `time.time()` 包裹了 `dist.barrier()`，不同进程从 Barrier 唤醒回到 Python 解释器的时间存在数十至百微秒级调度抖动；严谨基准测试应多次迭代取中位数并在 `barrier()` 后用 `torch.cuda.Event` 计时。

---

## 4. 数据并行（DDP）与梯度分桶重叠（`data_parallelism`）

进入 Part 2 后，`lecture_07.py` 在**深度 MLP** 上从零实现三种核心分布式策略。之所以选用深度 MLP 而非完整 Transformer，是因为在大模型中 **MLP（FFN）承担了绝大多数矩阵乘 FLOPs**，最能剥离无关细节、直击并行切分的数学本质。

### 4.1 深度 MLP 基准环境与最小可运行 DDP

数据并行沿 **Batch 维度** 切分输入数据，每张卡持有完整模型参数与独立优化器状态：

![数据并行（Data Parallelism）沿 Batch 维度切分示意：全局 Batch 均分至各张 GPU，每卡独立保存完整模型权重并在反向后同步梯度](/assets/images/data-parallelism.png)

`lecture_07.py` 统一使用以下数据与初始化辅助函数（`batch_size = 128`，`num_dim = 1024`，`num_layers = 4`）：

```python
def generate_sample_data():
    batch_size = 128
    num_dim = 1024
    return torch.randn(batch_size, num_dim)

def get_init_params(num_inputs: int, num_outputs: int, rank: int) -> nn.Parameter:
    torch.random.manual_seed(0)  # 所有 Rank 使用相同随机种子，保证初始权重一致
    return nn.Parameter(
        torch.randn(num_inputs, num_outputs, device=cuda_if_available(rank)) / math.sqrt(num_outputs)
    )
```

以下为 `data_parallelism_main` 的完整实现逻辑：

```python
def data_parallelism_main(rank: int, world_size: int, data: tensor, num_layers: int, num_steps: int):
    setup(rank, world_size)

    # 1. 沿 Batch 维度切分数据（生产中每卡应直接从磁盘流式读取各自切片）
    batch_size, num_dim = data.size(0), data.size(1)
    local_batch_size = int_divide(batch_size, world_size)  # 128 // 4 = 32
    start_index = rank * local_batch_size
    end_index = start_index + local_batch_size
    data = data[start_index:end_index].to(cuda_if_available(rank))

    # 2. 每张卡构造完整参数副本与独立优化器状态
    params = [get_init_params(num_dim, num_dim, rank) for layer in range(num_layers)]
    optimizer = torch.optim.AdamW(params, lr=1e-3)

    for step in range(num_steps):
        # 前向传播（注意：若 num_steps > 1，循环开头必须调用 optimizer.zero_grad()！）
        x = data
        for param in params:
            x = F.gelu(x @ param)
        loss = x.square().mean()

        # 反向传播（计算局部 micro-batch 梯度）
        loss.backward()

        # 跨卡同步梯度（这是与单卡标准训练的唯一代码差异！）
        for param in params:
            dist.all_reduce(tensor=param.grad, op=dist.ReduceOp.AVG, async_op=False)

        # 各卡独立执行相同的优化器更新
        optimizer.step()

        print(f"[data_parallelism] Rank {rank}: step = {step}, loss = {loss.item()}, "
              f"params = {[summarize_tensor(params[l]) for l in range(num_layers)]}", flush=True)
    cleanup()
```

**数学等价性证明**：设全局批大小为 $B = P \cdot b$，全局平均损失为 $\mathcal{L}(\theta) = \frac{1}{B}\sum_{i=1}^{B} \ell(x_i; \theta)$，第 $r$ 张卡的局部损失为 $\mathcal{L}_r(\theta) = \frac{1}{b}\sum_{i \in \mathcal{B}_r} \ell(x_i; \theta)$。由求导线性性立得：

$$\nabla_\theta \mathcal{L}(\theta) = \frac{1}{P \cdot b} \sum_{r=0}^{P-1} \sum_{i \in \mathcal{B}_r} \nabla_\theta \ell(x_i; \theta) = \frac{1}{P} \sum_{r=0}^{P-1} \nabla_\theta \mathcal{L}_r(\theta) = \operatorname{AllReduce}_{\text{AVG}}\!\big(\nabla_\theta \mathcal{L}_r(\theta)\big)$$

查看 `lecture_07_stdout.txt` 的 4 卡运行实测输出，完美印证上述结论：
- **各卡局部 Loss 互不相同**：Rank 0 = `0.01151`，Rank 1 = `0.01212`，Rank 2 = `0.01199`，Rank 3 = `0.01276`；
- **同步梯度并更新后，4 卡全部 4 层参数逐比特一致**：均为 `['1024x1024[-0.0299...]', '1024x1024[-0.0299...]', '1024x1024[-0.0279...]', '1024x1024[-0.0299...]']`。

> **代码细节提醒**：上述教学脚本仅运行 `num_steps = 1`，故省略了 `optimizer.zero_grad()`；在实际多步训练中若忘记清零梯度，每步都会累加旧梯度并叠加反复平均，导致优化轨迹彻底发散。

### 4.2 四种 DDP 通信调度架构的 $\alpha\text{–}\beta$ 定量对比

`data_parallelism_main` 虽然逻辑正确，但直接用于大模型训练会遭遇灾难性的通信开销。设模型共有 $L$ 个参数张量，梯度总字节数为 $M$（BF16 下 $M = 2\Psi$），第 $l$ 层反向计算耗时为 $t_{\text{bwd}, l}$，总反向计算时间为 $T_{\text{bwd}} = \sum_{l=1}^{L} t_{\text{bwd}, l}$。我们在 $\alpha\text{–}\beta$ 模型下逐级演进四种 DDP 架构：

| DDP 调度策略 | 单步关键路径耗时 $T_{\text{step}}$ | 核心改进 | 残留性能瓶颈 |
| :--- | :--- | :--- | :--- |
| **1. Naïve 逐张量同步**（讲义原型） | $T_{\text{fwd}} + T_{\text{bwd}} + \mathbf{L \cdot 2(P-1)\alpha} + \dfrac{2(P-1)}{P}\dfrac{M}{\beta}$ | 实现最简 | $L$ 次小张量启动延迟（如数百个 RMSNorm/Bias）+ 通信与计算完全串行 |
| **2. Flat Gradients 展平同步** | $T_{\text{fwd}} + T_{\text{bwd}} + 2(P-1)\alpha + \dfrac{2(P-1)}{P}\dfrac{M}{\beta} + T_{\text{copy}}$ | 将 $L$ 个梯度拼接为 1 个连续大张量，消除 $O(L\alpha)$ 延迟 | 全量通信依然完全暴露在 `backward()` 之后，零重叠 |
| **3. 逐张量异步 Hook 重叠** | $\approx T_{\text{fwd}} + \max(T_{\text{bwd}},\; \text{碎片化队列耗时})$ | 通过 `register_post_accumulate_grad_hook` 异步边算边传 | 恢复 $O(L\alpha)$ 启动开销；小包处于延迟主导区吃不满带宽且堵塞 NCCL 队列 |
| **4. 梯度分桶（Gradient Bucketing）** | $T_{\text{fwd}} + T_{\text{bwd}} + T_{\text{exposed}}^{\text{bucket}}$（理想重叠下仅暴露尾桶 $B_K$） | 按反向逆序合并小张量成大桶，**同时消除小包延迟与实现计算-通信重叠** | 桶容量 $B$ 需与硬件 $\alpha, \beta, P$ 匹配（过小被 $\alpha$ 击穿，过大暴露尾桶） |

<div class="formula-card">
<div class="box-label">梯度分桶隐藏条件与临界桶容量 $B_{\text{crit}}$ 推导</div>

按反向传播触发顺序（从深层到浅层）将参数划分为连续的桶 $B_1, B_2, \dots, B_K$。当桶 $k$ 内最后一个参数的梯度算完时，NCCL Stream 立即启动该桶的异步 `AllReduce`，与此同时 Compute Stream 计算桶 $k+1$ 对应的浅层反向。

1. **完全隐藏条件**：桶 $k$ 的通信时间不超过下一桶对应层的反向算力耗时，即
   $$T_{\text{AR}}(B_k) = 2(P - 1)\alpha + \frac{2(P - 1)}{P}\cdot \frac{B_k}{\beta} \;\le\; \sum_{l \in \text{bucket } k+1} t_{\text{bwd}, l}$$
   满足该条件时，前 $K-1$ 个桶的通信全部被反向计算遮盖，关键路径上仅暴露**最后一个桶 $B_K$**（紧邻输入 Embedding 层，之后已无更多反向算子）：
   $$T_{\text{exposed}}^{\text{bucket}} \approx T_{\text{AR}}(B_K) = 2(P - 1)\alpha + \frac{2(P - 1)}{P}\cdot \frac{B_K}{\beta}$$

2. **单桶进入带宽主导区的临界容量 $B_{\text{crit}}$**：令单桶传输的带宽项等于固定延迟项，
   $$\frac{2(P - 1)}{P}\cdot \frac{B_{\text{crit}}}{\beta} = 2(P - 1)\alpha \;\implies\; \mathbf{B_{\text{crit}} = P \cdot \alpha \cdot \beta}$$
   - 当 $B \ll B_{\text{crit}}$ 时，通信被固定延迟主导，带宽利用率远低于 $50\%$；
   - 当 $B \gg B_{\text{crit}}$ 时，硬件链路效率趋近饱和，但过大的 $B$ 会推迟首个桶发车时间并放大尾桶暴露耗时 $T_{\text{AR}}(B_K)$。

</div>

> **PyTorch DDP 工程实践**：PyTorch `DistributedDataParallel` 默认设置 `bucket_cap_mb = 25`（且单个大于 25 MB 的超大权重矩阵会直接独立成桶，仅把数百个零碎 LayerNorm / Bias / 小矩阵打包合并）。首步反向完成后，DDP 会依据真实梯度就绪次序执行 `rebuild_buckets` 动态重排分桶。在百卡以上或高延迟 InfiniBand 集群上，由于 $B_{\text{crit}} = P\alpha\beta$ 随卡数与延迟线性上升，工程上常需将 `bucket_cap_mb` 上调至 `100–250 MB`。

---

## 5. 打破 $16\Psi$ 显存墙：ZeRO-1 / ZeRO-2 / ZeRO-3（FSDP）

纯 DDP 的根本痛点在于**冗余存储**：集群内 $N_d$ 张卡各自保存了完全一模一样的模型参数、梯度与 AdamW 优化器状态。正如第 2.3 节所揭示的——将 `All-Reduce` 拆解为 `Reduce-Scatter + All-Gather`，即可逐步消除这些冗余副本。

### 5.1 交互实验：DDP 与 ZeRO 三阶段显存与通信实时对比

<div data-widget="cs336-parallel-mem"></div>

**动手探索指南**：
1. 将模型参数量 $\Psi$ 拉至 **`70 B`**，把数据并行度 $N_d$ 从 `8 卡` 逐步拖到 `64 卡`：观察 **ZeRO-1** 无论增加多少卡始终被钉死在 **`280 GB`** 下限（$4\Psi$）之上、**ZeRO-2** 始终被钉死在 **`140 GB`** 下限（$2\Psi$）之上；唯有 **ZeRO-3 / FSDP** 从 `140.0 GB` 一路线性压缩至 **`17.5 GB`**（64× 压缩），使单张 80GB H100 也能从容容纳 70B 静态状态。
2. 将 $\Psi$ 设为 **`7 B`**、$N_d$ 设为 **`8 卡`**：对比 DDP（`112.0 GB`，80GB 单卡直接 OOM）与 ZeRO-1（`38.5 GB`）——**零额外通信量（同为 $2\Psi$）** 即可砍掉 $65.6\%$ 的静态显存，直观理解为什么现代训练框架中 ZeRO-1 几乎全面取代了纯 DDP。

### 5.2 $16\Psi$ 静态显存账本与 $2\Psi$ / $3\Psi$ 通信量严格推导

设模型总参数量为 $\Psi$，采用标准 **BF16 混合精度 + AdamW** 训练，全模型静态状态精确占用 **$16\Psi$ 字节**：
- **BF16 参数 $W_{\text{bf16}}$**：$2\Psi$ 字节；
- **BF16 梯度 $\nabla W_{\text{bf16}}$**：$2\Psi$ 字节；
- **FP32 优化器状态**：FP32 主权重 $W_{\text{fp32}}$（$4\Psi$）+ 一阶动量 $m_{\text{fp32}}$（$4\Psi$）+ 二阶动量 $v_{\text{fp32}}$（$4\Psi$）= **$12\Psi$ 字节**。

| 切分策略 | 权重 $W_{\text{bf16}}$ | 梯度 $\nabla W_{\text{bf16}}$ | 优化器状态（$W_{\text{fp32}}, m, v$） | 每卡常驻静态显存 | 渐近通信量（BF16 元素规模） | 对应单卡渐近通信字节数（$N_d \gg 1$） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DDP** | $2\Psi$ | $2\Psi$ | $12\Psi$ | **$16\Psi$** | **$2\Psi$**（`AR(∇W)`） | $4\Psi$ 字节 |
| **ZeRO-1（$P_{\text{os}}$）** | $2\Psi$ | $2\Psi$ | $\dfrac{12\Psi}{N_d}$ | **$\left(4 + \dfrac{12}{N_d}\right)\Psi$** | **$2\Psi$**（`RS(∇W) + AG(W)`） | $4\Psi$ 字节 |
| **ZeRO-2（$P_{\text{os+g}}$）** | $2\Psi$ | $\dfrac{2\Psi}{N_d}$ | $\dfrac{12\Psi}{N_d}$ | **$\left(2 + \dfrac{14}{N_d}\right)\Psi$** | **$2\Psi$**（`RS(∇W) + AG(W)`） | $4\Psi$ 字节 |
| **ZeRO-3 / FSDP（$P_{\text{os+g+p}}$）** | $\dfrac{2\Psi}{N_d}$ | $\dfrac{2\Psi}{N_d}$ | $\dfrac{12\Psi}{N_d}$ | **$\dfrac{16\Psi}{N_d}$** | **$3\Psi$**（`AG_fwd + AG_bwd + RS`） | $6\Psi$ 字节（DDP 的 **$1.5\times$**） |

<div class="formula-card">
<div class="box-label">为什么 DDP / ZeRO-1 / ZeRO-2 同为 $2\Psi$ 通信，而 ZeRO-3 精确变为 $3\Psi$？</div>

按 Ring 拓扑单卡发送量公式，对总大小为 $M = 2\Psi$ 字节（$\Psi$ 个 BF16 元素）的张量执行一次 `Reduce-Scatter` 或 `All-Gather`，单卡需发送 $\frac{N_d - 1}{N_d} \cdot 2\Psi$ 字节（在 DeepSpeed ZeRO 论文惯例中，按 $N_d \gg 1$ 时的 **BF16 参数元素规模** 简记为 **$1\Psi$**）：

1. **DDP**：反向后执行 1 次 `AllReduce(∇W)` $=$ `ReduceScatter(∇W)`（$1\Psi$）$+$ `AllGather(∇W)`（$1\Psi$）$= \mathbf{2\Psi}$。
2. **ZeRO-1**：
   - 反向后只执行 `ReduceScatter(∇W)`（$1\Psi$），每张卡仅保留自己负责的那 $1/N_d$ 参数的完整梯度；
   - 各卡用本地 $1/N_d$ 的 FP32 优化器状态更新自己负责的 $1/N_d$ 权重分片；
   - 更新完毕后执行 1 次 `AllGather(W)`（$1\Psi$），将最新 BF16 权重汇聚给全集群 $\implies$ 总计 $1\Psi + 1\Psi = \mathbf{2\Psi}$！
3. **ZeRO-2**：与 ZeRO-1 通信原语与总量完全一致（`RS(∇W) + AG(W)` $= \mathbf{2\Psi}$），区别在于反向每算完一层立即触发该层梯度的 `ReduceScatter` 并立刻释放非本卡梯度分片，不等待整个反向结束。
4. **ZeRO-3 / FSDP**：权重 $W_{\text{bf16}}$ 本身也按 $1/N_d$ 切分，单步必须发生**三次**全模型级通信：
   - **前向传播**：逐层 `AllGather(W)` 凑齐完整权重算完即释放非本卡分片 $\to \mathbf{1\Psi}$；
   - **反向传播**：计算激活梯度 $\nabla X = \nabla Y \cdot W^\top$ 与权重梯度 $\nabla W = X^\top \cdot \nabla Y$ 均需完整权重，故必须**再次逐层 `AllGather(W)`**，算完即释放 $\to \mathbf{1\Psi}$；
   - **梯度规约**：反向每层算完 $\nabla W$ 立刻执行 `ReduceScatter(∇W)`，每卡仅留 $1/N_d$ 梯度分片给本地优化器更新（更新后的权重本身就是分片态，**不再需要**步末 `AllGather(W)`！）$\to \mathbf{1\Psi}$；
   - **总通信量**：$1\Psi + 1\Psi + 1\Psi = \mathbf{3\Psi}$（严格为 DDP / ZeRO-1 / ZeRO-2 的 **$1.5\times$**）。

</div>

下面用 ASCII 图清晰对照 4 卡集群下四套方案的常驻显存布局，以及 FSDP 如何用双流预取把 $3\Psi$ 通信隐藏在计算背后：

```text
═══════════════════════════════════════════════════════════════════════════════════
[A] 4 卡集群 (N_d = 4) 各卡常驻静态显存布局对比（每块代表 1/4 分片）
═══════════════════════════════════════════════════════════════════════════════════

DDP (16Ψ / 卡):
  GPU 0..3 均常驻: [ W0 W1 W2 W3 ] [ dW0 dW1 dW2 dW3 ] [ OS0 OS1 OS2 OS3 ]

ZeRO-1 ((4 + 12/4)Ψ = 7Ψ / 卡):
  GPU 0: [ W0 W1 W2 W3 ] [ dW0 dW1 dW2 dW3 ] [ OS0 ]
  GPU 1: [ W0 W1 W2 W3 ] [ dW0 dW1 dW2 dW3 ] [ OS1 ]  ──▶ 通信: RS(dW) + AG(W) = 2Ψ
  GPU 2: [ W0 W1 W2 W3 ] [ dW0 dW1 dW2 dW3 ] [ OS2 ]
  GPU 3: [ W0 W1 W2 W3 ] [ dW0 dW1 dW2 dW3 ] [ OS3 ]

ZeRO-2 ((2 + 14/4)Ψ = 5.5Ψ / 卡):
  GPU 0: [ W0 W1 W2 W3 ] [ dW0 ]             [ OS0 ]
  GPU 1: [ W0 W1 W2 W3 ] [ dW1 ]             [ OS1 ]  ──▶ 通信: RS(dW) + AG(W) = 2Ψ
  GPU 2: [ W0 W1 W2 W3 ] [ dW2 ]             [ OS2 ]      (反向算完一层即 RS 并释放)
  GPU 3: [ W0 W1 W2 W3 ] [ dW3 ]             [ OS3 ]

ZeRO-3 / FSDP (16/4 Ψ = 4Ψ / 卡):
  GPU 0: [ W0 ]          [ dW0 ]             [ OS0 ]
  GPU 1: [ W1 ]          [ dW1 ]             [ OS1 ]  ──▶ 通信: AG_fwd(W) + AG_bwd(W)
  GPU 2: [ W2 ]          [ dW2 ]             [ OS2 ]            + RS(dW) = 3Ψ
  GPU 3: [ W3 ]          [ dW3 ]             [ OS3 ]

═══════════════════════════════════════════════════════════════════════════════════
[B] FSDP 双流重叠与预取流水线（Forward Prefetch + BACKWARD_PRE）
═══════════════════════════════════════════════════════════════════════════════════

──▶ Forward Pass (时间轴从左到右):
  NCCL Stream   : [ AG(L0) ] [ AG(L1) ]       [ AG(L2) ]       (用完立即 Free 非本地分片)
  Compute Stream:            [  Fwd(L0)  ]    [  Fwd(L1)  ]    [  Fwd(L2)  ]

◀── Backward Pass (BACKWARD_PRE，算 L2 反向前提前发 AG(L1)):
  NCCL Stream   : [ AG(L2) ] [ AG(L1) ]       [ RS(dW2) | AG(L0) ] [ RS(dW1) ] [ RS(dW0) ]
  Compute Stream:            [  Bwd(L2)  ]    [    Bwd(L1)       ] [  Bwd(L0)  ]
                                              ▲ 反向计算同时重叠上层 RS 与下层 AG
```

### 5.3 FSDP 生产工程三大实战陷阱

1. **Sharding 粒度（`auto_wrap_policy`）的两端失衡**
   - **过细（按每个 `nn.Linear` 切分）**：单个 Transformer Block 拆出 7 个微小通信单元（`Q/K/V/O/gate/up/down`），触发高频小包 `AllGather` / `ReduceScatter` 导致严重 $O(L\alpha)$ 延迟与 CUDA Event 同步开销，且单个矩阵乘算力太短根本盖不住通信耗时；
   - **过粗（整模型仅 1 个顶层 FSDP 单元）**：前向计算前必须一次性拉取全量 $2\Psi$ 权重，显存峰值直接退化回 DDP / ZeRO-2 而 OOM；
   - **黄金甜点（Transformer Block 粒度）**：以单个 `TransformerDecoderLayer` 作为包装单元（70B 模型单层约 $0.8\text{–}1.0\text{ B}$ 参数、BF16 临时权重仅 $1.6\text{–}2.0\text{ GB}$），单层计算时长恰好足以完全遮盖下一层的 `AllGather` 与上一层的 `ReduceScatter`。
2. **反向预取策略（`backward_prefetch`）与死锁风险**
   - **`BACKWARD_PRE`（推荐默认）**：在当前层 $L$ 启动反向计算**之前**提前发出层 $L-1$ 的 `AllGather`，通信与计算重叠度最高，代价是峰值需同时暂存 2 个未切分层的权重；
   - **`BACKWARD_POST`**：等层 $L$ 反向算完才发层 $L-1$ 的 `AllGather`，虽省一半临时权重显存，但会把 `AllGather` 直接暴露在计算关键路径上；
   - **动态控制流死锁**：若 `forward()` 中存在依赖输入数据的条件分支导致各卡跳过的子模块不一致，预取器发出的 `AllGather` 序列不匹配会直接触发多卡 **NCCL 集体死锁（Deadlock）**。
3. **`cpu_offload` 的 PCIe 与 CPU 内存带宽墙**
   - 将未用参数或 FP32 优化器状态卸载至主机内存时，PCIe Gen4/Gen5 x16 有效单向带宽仅约 `25–50 GB/s`，比 HBM3e（`3.35–8 TB/s`）慢 **$60\times\text{–}300\times$**；
   - 更致命的是，优化器状态卸载后 AdamW 参数更新被迫退回 CPU（受限于主机 DDR5 带宽仅 `200–400 GB/s`），单步更新数百 GB FP32 状态即可耗时数秒，令 Tensor Core 利用率跌破 $20\%$。仅在极端显存受限的微调或实验环境下作为兜底手段使用。

---

## 6. 模型并行基础：张量并行（TP）与流水线并行（PP）

当单卡显存被**激活值**撑爆，或集群卡数超出**临界批大小（Critical Batch Size）** 时，单纯切分 Batch（DDP / FSDP）不再奏效，必须沿**模型结构本身**进行切分：`lecture_07.py` 末尾完整演示了沿**宽度切分（张量并行）** 与沿**深度切分（流水线并行）** 的最小可运行原型。

### 6.1 张量并行（TP）：沿宽度切分与块矩阵前后向推导

![张量并行（Tensor Parallelism）沿网络宽度维度切分示意：每张 GPU 持有每一层权重矩阵的一组列切片，各卡计算局部激活后通过集合通信拼接](/assets/images/tensor-parallelism.png)

`tensor_parallelism_main` 将每一层形状为 $(d, d)$ 的权重矩阵 $W$ 沿输出维度（列）均分为 $P$ 份，每张卡仅存 $(d, d/P)$ 的权重分片，并在每层之后通过 `dist.all_gather` 还原完整激活张量：

```python
def tensor_parallelism_main(rank: int, world_size: int, data: tensor, num_layers: int):
    setup(rank, world_size)

    data = data.to(cuda_if_available(rank))  # 所有 Rank 接收完整输入 (batch_size x num_dim)
    batch_size, num_dim = data.size(0), data.size(1)
    local_num_dim = int_divide(num_dim, world_size)  # 沿宽度切分：1024 // 4 = 256

    # 每张卡仅保存每层 1/world_size 的列分片参数：W = [W0 | W1 | W2 | W3]
    params = [get_init_params(num_dim, local_num_dim, rank) for layer in range(num_layers)]

    x = data
    for layer in range(num_layers):
        # 1. 局部矩阵乘与逐元素非线性激活：(B, d) @ (d, d/P) -> (B, d/P)
        x = x @ params[layer]
        x = F.gelu(x)

        # 2. 通过 All-Gather 收集各卡局部激活并沿特征维拼接回 (B, d)
        activations = [
            torch.empty(batch_size, local_num_dim, device=cuda_if_available(rank))
            for _ in range(world_size)
        ]
        dist.all_gather(tensor_list=activations, tensor=x, async_op=False)
        x = torch.cat(activations, dim=1)

    print(f"[tensor_parallelism] Rank {rank}: forward pass produced activations {summarize_tensor(x)}", flush=True)
    # 反向传播留作课后练习（见下方完整推导与自测题 4）
    cleanup()
```

对照 `lecture_07_stdout.txt` 实测输出：全部 4 张卡在前向结束后输出逐元素一致的激活张量 `128x1024[4.0669...]`。

<div class="formula-card">
<div class="box-label">块矩阵前向等价性、课后反向传播推导与 Megatron 列-行配对优化</div>

将单层权重按列分块记为 $W = [W_0 \mid W_1 \mid \dots \mid W_{P-1}]$，其中 $W_r \in \mathbb{R}^{d \times (d/P)}$，输入 $X \in \mathbb{R}^{B \times d}$：

1. **前向传播（Column-Parallel）**：因为 $\operatorname{GELU}$ 是**逐元素（Elementwise）** 非线性算子，与列拼接可交换：
   $$Y = \operatorname{GELU}(X W) = \operatorname{GELU}\!\big([X W_0 \mid \dots \mid X W_{P-1}]\big) = \big[\underbrace{\operatorname{GELU}(X W_0)}_{Y_0} \;\big|\; \dots \;\big|\; \underbrace{\operatorname{GELU}(X W_{P-1})}_{Y_{P-1}}\big]$$
   每张卡只需本地计算 $Y_r = \operatorname{GELU}(X W_r)$，再做一次 `AllGather` 即可拼出完整 $Y$。

2. **反向传播（补全 `lecture_07.py` 课后练习）**：设后一层传回的完整输出梯度为 $\nabla Y = [\nabla Y_0 \mid \dots \mid \nabla Y_{P-1}]$（与 $Y_r$ 同形状）。记激活前数值 $Z_r = X W_r$，则局部激活前梯度 $\nabla Z_r = \nabla Y_r \odot \operatorname{GELU}'(Z_r)$：
   - **权重分片梯度**（纯本地计算，零通信）：
     $$\nabla W_r = X^\top \nabla Z_r \in \mathbb{R}^{d \times (d/P)}$$
   - **输入梯度**（各卡算出偏和，必须 **`AllReduce(SUM)`**）：
     $$\nabla X = \nabla Z \cdot W^\top = \sum_{r=0}^{P-1} \underbrace{\nabla Z_r \, W_r^\top}_{\nabla X^{(r)} \text{（本地计算）}} = \operatorname{AllReduce}_{\text{SUM}}\!\big(\nabla Z_r \, W_r^\top\big)$$

3. **进阶工程优化（Megatron-LM 列并行 + 行并行配对）**：
   上述教学原型每经过 **1 层**就要执行一次 `AllGather`，通信量偏高。对于 Transformer 中的双层 MLP（`Up -> GELU -> Down`），工业界将第一层 $W^{(1)}$ 按**列切分**，紧接着将第二层 $W^{(2)}$ 按**行切分**（$W^{(2)} = [W_0^{(2)}; \dots; W_{P-1}^{(2)}]^\top$）：
   $$Y_{\text{MLP}} = \operatorname{GELU}(X W^{(1)}) W^{(2)} = \sum_{r=0}^{P-1} \operatorname{GELU}(X W_r^{(1)}) \, W_r^{(2)}$$
   中间激活 $Y_r$ **完全无需 `AllGather`**，直接送入行切分的 $W_r^{(2)}$，最终只在双层出口做 **1 次 `AllReduce(SUM)`**——直接将前向通信次数砍半！

</div>

> **源码审读细节**：在 `tensor_parallelism_main` 的极简演示里，`get_init_params(num_dim, local_num_dim, rank)` 在每个 Rank 上都固定了 `manual_seed(0)` 且除以 $\sqrt{d/P}$ 而非 $\sqrt{d}$。在真实模型初始化中，各分片必须使用与 Rank 绑定的不同随机种子（或从完整权重切分）并按全局输出维度缩放，否则 4 份列切片会完全相同导致表示退化。
>
> **硬件边界**：TP 的 `AllGather` / `AllReduce` 位于每一层前向与反向计算的**严格串行关键路径上**，每层传输量为 $\frac{P-1}{P} \cdot B \cdot d \cdot 2\text{ B}$（BF16）。因此 TP 几乎必须限制在**单机 8 卡 NVLink 域**或 **NVL72 机柜域**内。

### 6.2 流水线并行（PP）：沿深度切分、微批次与气泡率推导

![流水线并行（Pipeline Parallelism）沿网络深度维度切分示意：不同层段分配到不同 GPU 阶段（Stage），相邻阶段间通过点对点 send/recv 传递激活值](/assets/images/pipeline-parallelism.png)

当模型极深或需要跨节点切分权重时，流水线并行沿**深度（层数）维度**将网络切成 $P$ 个连续阶段（Stage），仅在相邻 Stage 边界使用点对点 `dist.send` / `dist.recv` 传递激活值。为减少流水线空闲等待（Bubble），必须将一个全局 Batch 拆分为 $M$ 个**微批次（Micro-batches）** 接力注入：

```python
def pipeline_parallelism_main(rank: int, world_size: int, data: tensor, num_layers: int, num_micro_batches: int):
    setup(rank, world_size)

    data = data.to(cuda_if_available(rank))
    batch_size, num_dim = data.size(0), data.size(1)

    # 1. 沿深度均分层数：world_size=2, num_layers=4 -> 每卡 2 层
    local_num_layers = int_divide(num_layers, world_size)
    local_params = [get_init_params(num_dim, num_dim, rank) for layer in range(local_num_layers)]

    # 2. 将 Batch 拆分为微批次以压缩流水线气泡：128 // 4 = 32
    micro_batch_size = int_divide(batch_size, num_micro_batches)
    if rank == 0:
        micro_batches = data.chunk(chunks=num_micro_batches, dim=0)
    else:
        micro_batches = [
            torch.empty(micro_batch_size, num_dim, device=cuda_if_available(rank))
            for _ in range(num_micro_batches)
        ]

    # 3. 逐微批次接力前向传播
    for x in micro_batches:
        if rank - 1 >= 0:
            dist.recv(tensor=x, src=rank - 1)  # 从上一阶段接收激活
        for param in local_params:
            x = F.gelu(x @ param)
        if rank + 1 < world_size:
            print(f"[pipeline_parallelism] Rank {rank}: sending {summarize_tensor(x)} to rank {rank + 1}", flush=True)
            dist.send(tensor=x, dst=rank + 1)  # 向下一阶段发送激活

    # 注：尚未实现通信/计算重叠（dist.isend/irecv）与反向传播（见 Lecture 8）
    cleanup()
```

`lecture_07_stdout.txt` 实测输出（`world_size = 2`，`num_micro_batches = 4`）：Rank 0 依次向 Rank 1 发送 4 个形状为 `32x1024` 的微批次激活张量（首元素分别为 `0.2459...`、`0.1663...`、`0.7809...`、`-0.1654...`）。

下面直观画出 $P = 2$ 阶段、$M = 4$ 微批次下的前向-反向流水线时间轴（GPipe 风格，假设前向耗时 $F$、反向耗时 $B$）：

```text
时间槽 t :   1      2      3      4      5      6      7      8      9     10
Stage 0  : [ F0 ] [ F1 ] [ F2 ] [ F3 ] [空闲] [空闲] [ B3 ] [ B2 ] [ B1 ] [ B0 ]
Stage 1  : [空闲] [ F0 ] [ F1 ] [ F2 ] [ F3 ] [ B3 ] [ B2 ] [ B1 ] [ B0 ] [空闲]
           ▲ 填充气泡（Warmup）        ▲ 排空气泡（Cooldown）
```

<div class="formula-card">
<div class="box-label">流水线气泡率（Pipeline Bubble Fraction）严格推导</div>

设流水线共有 $P$ 个阶段（Stage），单个全局 Batch 切分为 $M$ 个微批次，每个微批次单阶段前向耗时为 $t_F$、反向耗时为 $t_B$：

1. **前向阶段**：第 1 个微批次经过全部 $P$ 个阶段需 $P \cdot t_F$，随后其余 $M - 1$ 个微批次每隔 $t_F$ 完成一个，总前向窗口 $= (M + P - 1) t_F$；
2. **反向阶段**（对称）：总反向窗口 $= (M + P - 1) t_B$；
3. **总有效计算时间**（每张卡实际忙碌时长）$= M(t_F + t_B)$；
4. **总挂钟窗口** $= (M + P - 1)(t_F + t_B)$，其中每张卡累计空闲（气泡）时长为 $(P - 1)(t_F + t_B)$。

由此得到经典的**流水线气泡率公式**：

$$f_{\text{bubble}} = \frac{(P - 1)(t_F + t_B)}{(M + P - 1)(t_F + t_B)} = \mathbf{\frac{P - 1}{M + P - 1}}$$

- **不切微批次（$M = 1$）**：$P = 2$ 时气泡高达 $50\%$，$P = 4$ 时高达 $75\%$，绝大多数算力白白空转；
- **增大微批次数（$M \gg P$）**：当 $M = 4P$ 时气泡降至 $\frac{P-1}{5P-1} < 20\%$；当 $M = 8P$ 时降至 $< 11\%$。
- **显存代价与 1F1B 演进**：在朴素 GPipe 调度中，Stage 0 必须等所有 $M$ 个微批次前向全跑完才能开始反向，导致在飞激活显存正比于 **$O(M)$**；通过 **1F1B（One-Forward-One-Backward）** 调度，Stage 0 在前向填满 $P$ 个微批次后立即交替执行 1 次反向与 1 次前向，在保持相同气泡率的前提下把峰值激活显存压缩至 **$O(P)$**（完整推导与 Interleaved 1F1B / Zero-Bubble 调度详见 [Lecture 8 3D 并行与多维设备网格](../lec08-parallelism-3d/)）。

</div>

### 6.3 全并行维度总览与 PyTorch 原语 vs JAX/TPU 范式对比

将本讲涉及及延伸提及的所有并行维度置于同一对比矩阵中：

| 并行维度 | 切分轴 | 通信原语 | 通信对象与单步特征 | 通信频率 | 推荐硬件拓扑域 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DDP（数据并行）** | Batch | `All-Reduce` | 全量梯度（$2\Psi$ 元素），可与反向分桶重叠 | 每步 1 次 | 跨节点 InfiniBand / RoCE |
| **ZeRO-3 / FSDP** | Batch + 参数/梯度/优化器 | `All-Gather` + `Reduce-Scatter` | 全量权重与梯度（$3\Psi$ 元素），双流预取重叠 | 每层前/反向 | 节点内 NVLink + 跨节点 IB（Hybrid Sharding） |
| **TP（张量并行）** | 宽度（隐藏维 / 头数） | `All-Reduce` / `All-Gather` | 激活张量（$\propto B \cdot s \cdot d$），位于关键路径 | 每层（每块 2 次） | **必须锁死在 NVLink / NVL72 域** |
| **PP（流水线并行）** | 深度（层数） | 点对点 `Send` / `Recv` | Stage 边界激活张量（极小，与 $\Psi$ 无关） | 每微批次在 Stage 边界 | 跨节点 InfiniBand（甚至较慢网络） |
| **SP（序列并行）** | 序列长度（Length） | `All-Gather` / `Reduce-Scatter` | LayerNorm/Dropout 激活分片（与 TP 配套） | 与 TP 合并（零新增总流量） | 节点内 NVLink（见 Lecture 8） |
| **EP（专家并行）** | 宽度（MoE 专家集合） | `All-to-All` | 被路由至远端专家的 Token 激活 | 每 MoE 层前/反向各 2 次 | 节点内 NVLink / NVL72 / 高速 IB |

**本讲刻意留白并将在后续补齐的四大工程拼图**：
1. **通信与计算深度重叠**：如异步 `async_op=True`、FSDP 双流预取、PP 异步 `batch_isend_irecv`；
2. **更通用的模型结构**：将深度 MLP 扩展到包含 Multi-Head / Grouped-Query Attention、RMSNorm、Rotary Embedding 与词表并行（Vocab Parallel）的完整 Transformer；
3. **复合并行维度**：Sequence Parallelism、Expert Parallelism 以及 3D / 4D / 5D 混合网格编排（[Lecture 8](../lec08-parallelism-3d/) 核心主题）；
4. **编程范式对比（PyTorch 手动原语 vs JAX / TPU 编译器自动分片）**：在 JAX / TPU 生态（例如 Stanford CRFM 开源的 [Levanter](https://crfm.stanford.edu/2023/06/16/levanter-1_0-release.html) 框架）中，开发者只需声明数学模型与张量分片标注（Sharding Spec），XLA / GSPMD 编译器会自动插入最优的集合通信算子与重叠调度；本课程坚持用 PyTorch 底层原语手动搭建，目的正是让你彻底掌握编译器与分布式框架背后真实的通信物理代价。

---

## 7. 核心系统法则速查

<div class="takeaway">

**Lecture 7 分布式训练第一性原理（`lecture_07.py` 全景浓缩）**

1. **计算—显存—通信三元权衡**：大模型系统中一切优化最终都是三种资源的互相置换——**重计算（Recompute）**、**本地显存驻留（Store in Memory）**，或者**存到另一张卡并跨互联通信（Store Remotely & Communicate）**。硬件会持续升级，但模型规模永远跑在单卡容量前面，因此这套层次化并行结构将长期存在。
2. **拓扑感知映射铁律**：从 HBM（$8\text{ TB/s}$）到 NVLink 5.0（$1.8\text{ TB/s}$）再到 InfiniBand（$50\text{ GB/s}$），每跨出一级拓扑边界带宽便跌落一个量级；高频且位于关键路径上的 **TP** 必须锁死在 NVLink / NVL72 内，**DDP / ZeRO / PP** 才适合外溢至跨节点 InfiniBand（依托 RDMA 旁路 CPU）。
3. **Ring 效率与带宽标尺**：`All-Reduce = Reduce-Scatter + All-Gather`，Ring 模式下耗时 $T_{\text{AR}} = 2(P-1)\alpha + 2\frac{P-1}{P}\frac{M}{\beta}$，大张量总线带宽 `busbw` 渐近独立于卡数 $P$ 与逻辑拓扑；中小张量则依赖 Double Binary Tree 将延迟从 $O(P\alpha)$ 降至 $O(\alpha \log P)$。
4. **DDP 梯度分桶与临界容量**：梯度分桶同时消除 $O(L\alpha)$ 小包启动延迟并实现计算-通信重叠，单桶须跨过 $B_{\text{crit}} = P\alpha\beta$ 才能进入带宽主导区。
5. **ZeRO / FSDP 显存—通信阶梯**：基于 $16\Psi$ 静态显存账本，ZeRO-1 与 ZeRO-2 以**零额外通信量（维持 $2\Psi$）** 分别将显存压至 $(4 + 12/N_d)\Psi$ 与 $(2 + 14/N_d)\Psi$；ZeRO-3（FSDP）以 **$1.5\times$ 通信量（$3\Psi$）** 实现 $16\Psi / N_d$ 线性缩放，配合 Transformer Block 粒度与 `BACKWARD_PRE` 预取逼近满吞吐。

</div>

掌握底层集合通信与各并行维度原型后，下一讲 [Lecture 8 3D 并行与多维设备网格](../lec08-parallelism-3d/) 将进一步展开 Megatron TP+SP、1F1B / Zero-Bubble 流水线及大规模 4D/5D 集群拓扑编排；同时建议在 [Assignment 2 系统剖析与分布式实现](../asst2-systems/) 中亲手实现 DDP 分桶、分片优化器并实测 NCCL 带宽曲线。

---

## 8. 深度推导与工程自测题

{% details 自测题 1：精确验算 lecture_07.py 的 Ring AllReduce 与 ReduceScatter 实测带宽与耗时差异 %}

**题目**：在 `lecture_07.py` 的 Modal CUDA 13.2 实测日志（`lecture_07_stdout.txt`）中，4 卡执行 `num_elements = 100 * 1024**2` 的 `float32` 张量基准测试得到：
- `all_reduce`：Rank 3 耗时 `1.38ms`，打印 `measured bandwidth = 425 GB/s`。
- `reduce_scatter`：输入形状 `(4, 100 * 1024**2)`，Rank 3 耗时 `2.39ms`，打印 `measured bandwidth = 490 GB/s`。

请完成：
1. 依据源码中的 `sent_bytes` 与 `total_duration` 公式，精确验算两个实测带宽数字（源码中按 $1024^3\text{ B/s}$ 即 GiB/s 换算），并区分 `algbw` 与 `busbw`；
2. 解释为何单阶段的 `reduce_scatter` 实测耗时（`2.39ms`）反而比双阶段的 `all_reduce`（`1.38ms`）长了近一倍。

**完整解析**：

1. **逐项数值验算**：
   - `all_reduce` 单卡输入张量字节数：
     $$M = 100 \times 1024^2 \times 4\text{ B} = 419{,}430{,}400\text{ B} = 400\text{ MiB} = 0.390625\text{ GiB}$$
   - **算法带宽（`algbw`）**：
     $$\text{algbw}_{\text{AR}} = \frac{0.390625\text{ GiB}}{0.00138\text{ s}} \approx 283.06\text{ GiB/s}$$
   - **总线带宽（`busbw`，对应源码公式）**：$P = 4$ 时 Ring 倍率因子为 $2\frac{P-1}{P} = 2 \times \frac{3}{4} = 1.5$，
     $$\text{busbw}_{\text{AR}} = \frac{2(P-1)M}{P\cdot \Delta t} = 1.5 \times 283.06\text{ GiB/s} \approx 424.59\text{ GiB/s} \xrightarrow{\text{round}} \mathbf{425\text{ GB/s}}$$
     （Rank 2 精确耗时约 `1.376ms`，显示为 `1.38ms`，四舍五入后对应日志中的 `426 GB/s`。）
   - `reduce_scatter` 每卡输入为 `(4, 100 * 1024**2)`，即 $M_{\text{in}} = 4 \times 400\text{ MiB} = 1600\text{ MiB} = 1.5625\text{ GiB}$。单阶段效率因子 $\frac{P-1}{P} = 0.75$：
     $$\text{algbw}_{\text{RS}} = \frac{1.5625\text{ GiB}}{0.00239\text{ s}} \approx 653.77\text{ GiB/s}, \qquad \text{busbw}_{\text{RS}} = 0.75 \times 653.77 \approx 490.32\text{ GiB/s} \xrightarrow{\text{round}} \mathbf{490\text{ GB/s}}$$

2. **耗时反直觉的原因**：
   - `all_reduce` 每卡输入 `400 MiB`，两阶段每卡总发送量 $= 1.5 \times 400 = \mathbf{600\text{ MiB}}$；
   - `reduce_scatter` 代码中把输入形状设成了 `(world_size, num_elements)` 即 `1600 MiB`（$4\times$ 大输入），单阶段每卡实际发送量 $= 0.75 \times 1600 = \mathbf{1200\text{ MiB}}$——恰好是 `all_reduce` 实际网络流量的 **$2\times$**！因此耗时由 `1.38ms` 增至 `2.39ms`，且更大消息量摊薄了启动延迟，把总线带宽推升至 `490 GB/s`。

{% enddetails %}

{% details 自测题 2：DDP 梯度分桶的 α–β 性能建模与临界桶容量 $B_{\text{crit}}$ 核算 %}

**题目**：某 7B 参数模型（BF16 梯度总计 $M = 14\text{ GB}$，共 $L = 400$ 个独立参数张量）在 8 卡（$P = 8$）NVLink 节点上训练，单向链路带宽 $\beta = 450\text{ GB/s}$，单次通信启动延迟 $\alpha = 15\;\mu\text{s}$。假设全模型反向计算总耗时 $T_{\text{bwd}} = 45\text{ ms}$（近似均匀分布在各层）。请计算：
1. **Naïve 逐张量同步 DDP** 的梯度通信总耗时及其占 `backward + comm` 时间的比例；
2. **Flat Gradients 展平 DDP** 的通信时间与 `backward + comm` 总耗时；
3. **梯度分桶 DDP** 的临界桶容量 $B_{\text{crit}}$，并对比 `bucket_size = 25 MB` 与 `bucket_size = 2000 MB` 的利弊。

**完整解析**：

先算与分桶数无关的纯带宽传输下限与单次固定延迟：
- 8 卡 Ring 倍率因子 $2\frac{P-1}{P} = 2 \times \frac{7}{8} = 1.75$；
- 全量梯度纯带宽耗时：$T_{\text{bw}} = \dfrac{1.75 \times 14\text{ GB}}{450\text{ GB/s}} \approx \mathbf{54.44\text{ ms}}$；
- 单次 Ring AllReduce 固定延迟：$T_{\text{lat}} = 2(P-1)\alpha = 14 \times 15\;\mu\text{s} = \mathbf{0.21\text{ ms}}$。

1. **Naïve 逐张量同步 DDP**：
   - 400 次独立通信的总延迟 $= 400 \times 0.21\text{ ms} = \mathbf{84.0\text{ ms}}$（甚至超过纯传输 14 GB 数据的耗时）；
   - 总通信时间 $= 84.0 + 54.44 = \mathbf{138.44\text{ ms}}$；
   - 占 `backward + comm` 比例 $= \dfrac{138.44}{45 + 138.44} \approx \mathbf{75.5\%}$。

2. **Flat Gradients 展平 DDP**：
   - 仅发起 1 次通信，延迟降至 $0.21\text{ ms}$，通信耗时 $= 0.21 + 54.44 = \mathbf{54.65\text{ ms}}$（直省 $83.79\text{ ms}$）；
   - 因零重叠，`backward + comm` 仍耗时 $45 + 54.65 = \mathbf{99.65\text{ ms}}$。

3. **梯度分桶 DDP 与临界桶容量**：
   - 临界桶容量：
     $$B_{\text{crit}} = P \cdot \alpha \cdot \beta = 8 \times (15 \times 10^{-6}\text{ s}) \times 450\text{ GB/s} = \mathbf{54\text{ MB}}$$
   - 注意此处 $T_{\text{bw}} = 54.44\text{ ms} > T_{\text{bwd}} = 45\text{ ms}$，即通信本身处于 Bandwidth-bound，即使完美重叠下限也是 $54.44\text{ ms}$；
   - **若设 `bucket_size = 2000 MB`**：划分为 $K = 7$ 个大桶。首桶需等待 $\frac{1}{7}\times 45 \approx 6.43\text{ ms}$ 才发车，尾桶暴露至少 $0.21 + \frac{1.75 \times 2}{450}\times 1000 \approx \mathbf{7.99\text{ ms}}$，总耗时约 $6.43 + 54.44 + 7 \times 0.21 \approx \mathbf{62.3\text{ ms}}$；
   - **若机械固定 `bucket_size = 25 MB`**：因为 $25\text{ MB} < B_{\text{crit}} = 54\text{ MB}$，若全模型被切成 $K = 560$ 个小桶，累积固定延迟高达 $560 \times 0.21 = \mathbf{117.6\text{ ms}}$，反而把通信队列拖入延迟瓶颈！合理取值应在 **$100\text{–}200\text{ MB}$**（$2\text{–}4\times B_{\text{crit}}$），既让首桶在 $< 0.6\text{ ms}$ 内迅速发车，又将总延迟压在 $15\text{–}30\text{ ms}$ 以内并减小尾桶暴露。

{% enddetails %}

{% details 自测题 3：70B 模型集群卡数核算与 FSDP cpu_offload PCIe 带宽墙量化 %}

**题目**：训练 70B 参数 Transformer（$\Psi = 70 \times 10^9$，80 层 Decoder Block，BF16 混合精度 + AdamW）。单卡为 80GB H100，需至少预留 $20\text{ GB}$ 给前向激活值（配合重计算）与通信缓冲（即静态显存预算上限为 $60\text{ GB}$/卡）。请回答：
1. 在 **ZeRO-1**、**ZeRO-2** 与 **ZeRO-3（FSDP）** 下，各自能否满足 $\le 60\text{ GB}$ 限制？若能，最少需要多少张卡（取 2 的幂次）？
2. 在 64 卡集群运行 FSDP 时，相比 ZeRO-2 额外多出的 $1\Psi$ 权重 `AllGather` 通信量是多少字节？在 $400\text{ Gbps}$（$50\text{ GB/s}$）InfiniBand 上纯传输耗时约为多少？
3. 若在 8 卡 H100 单机上强行开启 FSDP `cpu_offload`（PCIe Gen5 x16 有效单向按 $50\text{ GB/s}$ 计），单步仅权重与梯度的 PCIe 搬运至少造成多长停顿？

**完整解析**：

1. **静态显存约束与最少卡数**：
   - 全模型静态总状态：$16\Psi = 16 \times 70\text{ GB} = \mathbf{1120\text{ GB}}$。
   - **ZeRO-1**：单卡静态显存 $(4 + 12/N_d)\Psi > 4\Psi = \mathbf{280\text{ GB}} > 60\text{ GB}$，无论多少卡都**无法装下**；
   - **ZeRO-2**：单卡静态显存 $(2 + 14/N_d)\Psi > 2\Psi = \mathbf{140\text{ GB}} > 60\text{ GB}$，同样**无法装下**；
   - **ZeRO-3 / FSDP**：$\dfrac{1120\text{ GB}}{N_d} \le 60\text{ GB} \implies N_d \ge 18.67$，取 2 的幂次**至少需要 $N_d = 32$ 卡**（此时每卡静态显存 $35\text{ GB}$，叠加单层未切分临时权重 $140 / 80 = 1.75\text{ GB}$，剩余 $43.25\text{ GB}$ 给激活与通信缓冲；$N_d = 64$ 时静态显存降至 $17.5\text{ GB}$）。

2. **64 卡 FSDP 额外 $1\Psi$ 通信量与纯带宽耗时**：
   - BF16 下 $1\Psi$ 权重大小 $= 2\Psi = 140\text{ GB}$；
   - 计入 Ring 因子 $\frac{64 - 1}{64} \approx 0.9844$，单卡额外通信量 $= 0.9844 \times 140\text{ GB} \approx \mathbf{137.8\text{ GB}}$；
   - 若直接跨 $50\text{ GB/s}$ InfiniBand 传输，纯带宽耗时 $\approx \dfrac{137.8}{50} \approx \mathbf{2.76\text{ s}}$（因此实际多机集群常采用 **Hybrid Sharding（HSDP）**——节点内 8 卡 NVLink 做 ZeRO-3 全切分，节点间 IB 仅做低频梯度归约）。

3. **8 卡单机开启 `cpu_offload` 的 PCIe 墙**：
   - 8 卡节点上每卡负责的分片权重与梯度大小均为 $2\Psi / 8 = \mathbf{17.5\text{ GB}}$；
   - 每步至少发生：前向权重分片 H2D（$17.5\text{ GB}$）+ 反向权重分片再次 H2D（若显存装不下已释放权重，另计 $17.5\text{ GB}$）+ 梯度分片 D2H（$17.5\text{ GB}$），单卡 PCIe 流量至少 $3 \times 17.5 = \mathbf{52.5\text{ GB}}$（即便前向反向复用，含更新后权重回写也至少 $3 \times 17.5 = 52.5\text{ GB}$）；
   - 按 PCIe Gen5 x16 有效 $50\text{ GB/s}$ 算，**仅 PCIe 搬运就至少强行停顿 $52.5 / 50 = \mathbf{1.05\text{ s/step}}$**；此外 CPU 需在每步读写 $12\Psi = 840\text{ GB}$ FP32 AdamW 状态（DDR5 带宽仅 $200\text{–}400\text{ GB/s}$），光 CPU 侧更新就会再拖慢 $2\text{–}4\text{ s}$。

{% enddetails %}

{% details 自测题 4：课后练习补全——张量并行反向传播与流水线并行微批次显存/气泡权衡 %}

**题目**：对应 `lecture_07.py` 中留作课后练习的两处代码（`tensor_parallelism_main` 第 479 行与 `pipeline_parallelism_main` 第 534 行）：
1. 在 `tensor_parallelism_main`（4 层列切分 MLP，每层后接 `AllGather`）中，若用自定义 `torch.autograd.Function` 实现其精确反向传播，每一层的 `backward` 需要哪些本地矩阵乘与哪一种集合通信原语？总通信量相比前向是相同还是加倍？
2. 在 `pipeline_parallelism_main`（$P = 4$ 阶段，每层隐藏维 $d = 4096$，微批总样本数 $B = 256$，BF16 精度）中，若分别设微批次数 $M = 4$ 与 $M = 16$，试比较两者的 **GPipe 气泡率**、**Stage 0 峰值边界激活显存**，以及引入 **1F1B** 调度后 Stage 0 激活显存的变化。

**完整解析**：

1. **张量并行反向传播实现与通信量核算**：
   - 前向算子 $Y = \operatorname{AllGather}\!\big(\operatorname{GELU}(X W_r)\big)$ 拆成两个可微步骤：
     - **步骤 A（`AllGather` 的反向 = `ReduceScatter` 或直接切片）**：在 `lecture_07.py` 中，前向 `AllGather` 把各卡局部激活 $Y_r \in \mathbb{R}^{B \times (d/P)}$ 拼接成 $Y \in \mathbb{R}^{B \times d}$ 并**广播给所有 Rank**。反向时每个 Rank $j$ 都会算出自己对上游完整 $Y$ 的局部梯度 $\nabla Y^{(j)} \in \mathbb{R}^{B \times d}$（来自 Rank $j$ 上下一层的列分片 $W_j^{(l+1)}$），而真实全梯度为 $\nabla Y = \sum_{j=0}^{P-1} \nabla Y^{(j)}$；又因为本层 Rank $r$ 只需要第 $r$ 块列切片 $\nabla Y_r$，所以对 `AllGather` 求伴随（Adjoint）算子恰好是一次 **`ReduceScatter(SUM)`**（输入 $\nabla Y^{(j)} \in \mathbb{R}^{B \times d}$，输出 $\nabla Y_r \in \mathbb{R}^{B \times (d/P)}$）！
     - **步骤 B（局部 `GELU` 与矩阵乘的反向）**：
       - 本地逐元素求导：$\nabla Z_r = \nabla Y_r \odot \operatorname{GELU}'(X W_r)$；
       - 本地权重梯度（零通信）：$\nabla W_r = X^\top \nabla Z_r$；
       - 传向上一层的局部输入梯度：$\nabla X^{(r)} = \nabla Z_r W_r^\top$——它正好充当上一层步骤 A 的输入 $\nabla Y^{(r)}$，由上一层的 `ReduceScatter` 顺势规约！
   - **通信量对比**：前向每层 1 次 `AllGather`（单卡发送量 $\frac{P-1}{P} M_{\text{act}}$）；反向每层 1 次 `ReduceScatter`（单卡发送量同为 $\frac{P-1}{P} M_{\text{act}}$）。**反向通信量与前向严格相等（$1\times$）**，而非加倍！
   - 若最后一层输入 $X$ 无需再分片，则在第一层入口只需对 $\nabla X^{(r)}$ 做一次 `AllReduce(SUM)` 或 `ReduceScatter` 即可。

2. **流水线并行 $M = 4$ vs $M = 16$ 权衡（$P = 4$）**：
   - **GPipe 气泡率** $f_{\text{bubble}} = \dfrac{P - 1}{M + P - 1}$：
     - $M = 4$：$f_{\text{bubble}} = \dfrac{3}{4 + 3} = \mathbf{42.86\%}$；
     - $M = 16$：$f_{\text{bubble}} = \dfrac{3}{16 + 3} = \mathbf{15.79\%}$（气泡率压低近 $3\times$）。
   - **Stage 0 峰值输入激活缓存（按 $B = 256$ 固定总批大小）**：
     - 单个微批次大小为 $b = B / M$，总计需要缓存 $M$ 个微批次的中间激活，因此在 **固定全局 Batch Size $B$** 时，GPipe 下 Stage 0 缓存的全部 $M$ 个微批激活总样本数始终为 $M \times (B/M) = B = 256$；
     - 但若是在**固定微批大小 $b$**（扩大 $M$ 以压低气泡）的场景下，GPipe 的激活显存会随 $M$ 线性暴涨 $4\times$；
     - 引入 **1F1B 调度**后，Stage 0 最多同时保留 $P = 4$ 个在飞微批次的激活：
       - $M = 4$ 时在飞样本数为 $4 \times (256/4) = 256$；
       - $M = 16$ 时在飞样本数骤降至 $4 \times (256/16) = \mathbf{64}$——**在保持 $15.79\%$ 低气泡率的同时，将 Stage 0 峰值激活显存直接压低为原来的 $1/4$！**

{% enddetails %}
