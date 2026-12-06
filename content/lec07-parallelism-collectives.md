上一讲（[Lecture 6](../lec06-kernels-triton/)）聚焦于**单张 GPU 内部**的并行与优化——通过算子融合（Fusion）与分块（Tiling）减少高带宽显存（HBM）的访问次数；本讲对应源码 `lecture_07.py`，转向**跨越多个 GPU 与多个计算节点**的并行与通信——通过**副本复制**（Replication）与**切分**（Sharding）减少跨 GPU、跨节点的数据传输。

---

## 一、并行计算全景：从单卡访存到多卡通信

![多 GPU 节点与集群硬件互联总览](/assets/images/gpu-node-overview.png)

无论是单卡内部还是多卡集群，系统性能面临的根本矛盾完全一致：**计算单元**（算术逻辑单元，Arithmetic Logic Units / ALU）在物理上远离输入与输出**数据**（Data）。贯穿这两讲的统一主线，是**编排计算以规避数据传输瓶颈**（orchestrate computation to avoid data transfer bottlenecks）。

将单卡与多卡的存储及互联媒介放入同一个广义存储与通信层次结构（Generalized Hierarchy）中，按访问速度从快到慢依次为：

| 层级 | 作用范围 | 物理介质 | 速度定位 |
| :--- | :--- | :--- | :--- |
| L1 | 单节点、单 GPU | L1 缓存 / 共享内存（L1 Cache / Shared Memory） | 最快 |
| L2 | 单节点、单 GPU | 高带宽显存（HBM） | 快（如 B200 为 `8 TB/s`） |
| L3 | 单节点、多 GPU | NVLink / NVSwitch | 较快（如 B200 NVLink 5.0 为 `1.8 TB/s`） |
| L4 | 多节点、多 GPU | InfiniBand / 以太网（Ethernet） | 最慢（如 IB 约 `0.05 TB/s`，普通以太网更慢） |

两讲优化手段的对称性：

- **上一讲**（单卡）：通过**算子融合**（Fusion）与**分块**（Tiling）减少显存访问次数。
- **本讲**（多卡）：通过**副本复制**（Replication）与**切分**（Sharding）减少跨 GPU / 跨节点通信量。

### 为什么要使用多 GPU 训练？

驱动多 GPU 分布式训练的根本原因只有两条：

1. **显存容量不足**：模型参数（连同优化器状态、梯度与前向激活值）无法全部装入单张 GPU。
2. **算力吞吐需求**：希望调用更多 GPU（提供更多 FLOPs）以加快训练速度。

### 源码结构与执行模式

`lecture_07.py` 顶部导入分布式与多进程依赖，并在无 CUDA 环境下将 `torch.cuda.synchronize` 退化为空操作（No-op），随后在 `main()` 中按两部分推进全讲内容：

```python
import torch
import time
import math
import sys
import os
from inspect import isfunction
from typing import Callable
from torch import nn, tensor
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from edtrace import text, image, link
from gpu_util import cuda_if_available
from lecture_util import article_link

if not torch.cuda.is_available():
    torch.cuda.synchronize = lambda: None  # No-op if CUDA is not available
```

```python
def main():
    # Part 1: building blocks of distributed communication/computation
    collective_operations()    # Programming model
    hardware()                 # Hardware: how GPUs are connected
    torch_distributed()        # How this is implemented in NCCL/PyTorch
    benchmarking()             # Measure actual NCCL bandwidth

    # Part 2: distributed training
    # Walk through bare-bones implementations of each strategy on deep MLPs.
    # Recall that MLPs are the compute bottleneck in Transformers, so this is representative.
    data_parallelism()         # Cut up along the batch dimension
    tensor_parallelism()       # Cut up along the width dimension
    pipeline_parallelism()     # Cut up along the depth dimension
```

> 执行说明：直接运行 `python lecture_07.py` 时，脚本通过多进程（`torch.multiprocessing`）启动多个并发进程并打印各 Rank 输出；而在使用 `edtrace` 单步追踪讲义（`python -m edtrace.execute -m lecture_07`）时，脚本会自动关闭多进程并将分布式通信替换为无操作桩函数。本讲在 Modal 4 卡 CUDA 13.2 环境下的完整多进程运行日志位于上游 `var/traces/lecture_07_stdout.txt`，后文各节均附对应实测输出。

---

## 二、第一部分：分布式通信与计算的构建基元

### 2.1 集合通信原语（Collective Operations）

**集合通信原语**（Collective Operations，参见 [Wikipedia: Collective operation](https://en.wikipedia.org/wiki/Collective_operation)）是分布式编程的核心概念基元：

- 这些原语源自 20 世纪 80 年代的经典并行编程文献。
- “集合”（*Collective*）的含义是：由程序员直接声明跨越大量设备的全局通用通信模式。
- 相比手动编排点对点（Point-to-Point）收发，使用集合通信原语通常更简洁、更不容易出错，底层通信库也能将其优化得更快。

#### 基本设定

![分布式进程 Rank 与 World Size 拓扑示意](/assets/images/ranks.png)

- **Rank**：指代某一个具体的设备或 GPU 进程（例如 `0, 1, 2, 3`）。
- **World size**：参与当前通信组的设备总数（例如 `4`）。

常用集合通信原语按职责可分为三类：

- **基础原语**（Foundations）：Broadcast、Scatter、Gather、Reduce。
- **主力原语**（Workhorse）：All-gather、Reduce-scatter、All-reduce。
- **混合专家路由原语**（for MoEs）：All-to-all。

#### 八大集合通信原语逐一解析

以下以 `world_size = 4` 为例，给出 `lecture_07.py` 中各原语的输入输出张量语义与典型用途。

##### 1. Broadcast（广播）

将 `rank 0` 上的张量完整复制到所有 Rank：

```python
# Input
rank0 = tensor([0., 1, 2, 3])

# Output
rank0 = tensor([0., 1, 2, 3])
rank1 = tensor([0., 1, 2, 3])
rank2 = tensor([0., 1, 2, 3])
rank3 = tensor([0., 1, 2, 3])
```

- **常见次要用例**：由 `rank 0` 加载初始检查点（Checkpoint），然后通过 Broadcast 分发给全部其他 Rank，保证各卡起点一致。

##### 2. Scatter（散射）

将 `rank 0` 上的张量切分后分发至所有 Rank：

```python
# Input
rank0 = tensor([0., 1, 2, 3])

# Output
rank0 = tensor([0.])
rank1 = tensor([1.])
rank2 = tensor([2.])
rank3 = tensor([3.])
```

- **说明**：Scatter 是理解 Reduce-scatter 的重要垫脚石。

##### 3. Gather（聚集）

将所有 Rank 上的张量片段收集汇总至 `rank 0`（恰好是 Scatter 的逆操作）：

```python
# Input
rank0 = tensor([0.])
rank1 = tensor([1.])
rank2 = tensor([2.])
rank3 = tensor([3.])

# Output
rank0 = tensor([0., 1, 2, 3])
```

- **说明**：Gather 是理解 All-gather 的重要垫脚石。

##### 4. Reduce（归约）

将所有 Rank 上的张量片段收集到 `rank 0`，同时施加某种归约运算（例如 `sum`、`min`、`max`）：

```python
# Input
rank0 = tensor([0.])
rank1 = tensor([1.])
rank2 = tensor([2.])
rank3 = tensor([3.])

# Output
rank0 = tensor([6.])  # Sum of all ranks (0 + 1 + 2 + 3)
```

- **说明**：Reduce 是理解 All-reduce 的重要垫脚石。

##### 5. All-gather（全聚集）

将 Gather 的结果汇聚到**所有 Rank**，而不仅仅是 `rank 0`：

```python
# Input
rank0 = tensor([0.])
rank1 = tensor([1.])
rank2 = tensor([2.])
rank3 = tensor([3.])

# Output
rank0 = tensor([0., 1, 2, 3])
rank1 = tensor([0., 1, 2, 3])
rank2 = tensor([0., 1, 2, 3])
rank3 = tensor([0., 1, 2, 3])
```

- **核心用例**：当每个 Rank 仅持有模型参数的一个分片（Parameter Shard）时，在前向传播前通过 All-gather 汇总出完整参数用于计算。

##### 6. Reduce-scatter（归约散射）

沿每个维度（切片位置）对所有 Rank 的张量执行归约运算，并将归约结果散射至对应的 Rank：

```python
# Input
rank0 = tensor([0., 1, 2, 3])
rank1 = tensor([1., 2, 3, 4])
rank2 = tensor([2., 3, 4, 5])
rank3 = tensor([3., 4, 5, 6])

# Output
rank0 = tensor([6.])  # Sum along dim 0 (0 + 1 + 2 + 3)
rank1 = tensor([10.]) # Sum along dim 1 (1 + 2 + 3 + 4)
rank2 = tensor([14.]) # Sum along dim 2 (2 + 3 + 4 + 5)
rank3 = tensor([18.]) # Sum along dim 3 (3 + 4 + 5 + 6)
```

- **核心用例**：反向传播结束后，需要对来自不同数据分片（Data Shards）的梯度求和，同时将求和后的梯度分布式存储到各个 Rank 上，避免每张卡都保存全量梯度。

##### 7. All-reduce（全归约）

在逻辑与算法上，All-reduce 等价于先执行一次 Reduce-scatter，再执行一次 All-gather：

$$
\text{All-reduce} = \text{Reduce-scatter} + \text{All-gather}
$$

```python
# Input
rank0 = tensor([0., 1, 2, 3])
rank1 = tensor([1., 2, 3, 4])
rank2 = tensor([2., 3, 4, 5])
rank3 = tensor([3., 4, 5, 6])

# Output
rank0 = tensor([6., 10, 14, 18])
rank1 = tensor([6., 10, 14, 18])
rank2 = tensor([6., 10, 14, 18])
rank3 = tensor([6., 10, 14, 18])
```

- **核心用例**：反向传播结束后，对不同数据分片算出的梯度求和，并让每个 Rank 都持有完整的梯度副本以更新各自的完整参数副本。
- **分解的价值**：将 All-reduce 拆解为 Reduce-scatter + All-gather 为系统调度带来了极大灵活性，这正是 **ZeRO / FSDP** 得以切分参数与优化器状态的基础。

##### 8. All-to-all（全对全）

每个 Rank 分别向其他所有 Rank 发送不同的张量切片，是最通用的一类集合通信原语：

```python
# Input
rank0 = tensor([0., 1, 2, 3])      # send  0 to rank 0,  1 to rank 1,  2 to rank 2,  3 to rank 3
rank1 = tensor([4., 5, 6, 7])      # send  4 to rank 0,  5 to rank 1,  6 to rank 2,  7 to rank 3
rank2 = tensor([8., 9, 10, 11])    # send  8 to rank 0,  9 to rank 1, 10 to rank 2, 11 to rank 3
rank3 = tensor([12., 13, 14, 15])  # send 12 to rank 0, 13 to rank 1, 14 to rank 2, 15 to rank 3

# Output
rank0 = tensor([0, 4, 8, 12])
rank1 = tensor([1, 5, 9, 13])
rank2 = tensor([2, 6, 10, 14])
rank3 = tensor([3, 7, 11, 15])
```

- **关键要点**：
  - **适用于 MoE**（Mixture of Experts）：每个 Rank 持有输入数据的一个切分以及全部专家（Experts）的一个子集，需要通过 All-to-all 将数据路由到对应的专家所在设备。
  - 在切分均衡（Balanced Splits）时，All-to-all 在形式上等价于一次跨设备的**矩阵转置**（Transpose）。
  - All-to-all 同样支持非均衡切分，但在工程实践中仍希望切分尽可能均衡以避免负载倾斜。

#### 术语记忆法则与速查

- **Reduce**：执行某种满足结合律与交换律的运算（`sum`、`min`、`max`）。
- **Scatter** 是 **Gather** 的逆操作。
- **All**：表示目标接收方是**所有设备**（而不仅是 `rank 0`）。

| 原语 | 分类 | 目标设备 | 典型训练场景 |
| :--- | :--- | :--- | :--- |
| `Broadcast` | 基础 | 所有 Rank | `rank 0` 加载初始 Checkpoint 并广播至全局 |
| `Scatter` | 基础 | 所有 Rank（各得一片） | 理解 `Reduce-scatter` 的前置原语 |
| `Gather` | 基础 | 仅 `rank 0` | 理解 `All-gather` 的前置原语 |
| `Reduce` | 基础 | 仅 `rank 0` | 理解 `All-reduce` 的前置原语 |
| `All-gather` | 主力 | 所有 Rank | FSDP / ZeRO-3 前向聚合分片权重；TP 聚合局部激活 |
| `Reduce-scatter` | 主力 | 所有 Rank（各得一片） | FSDP / ZeRO 反向归约并分布式保存梯度分片 |
| `All-reduce` | 主力 | 所有 Rank | DDP 同步全局平均梯度 |
| `All-to-all` | MoE | 所有 Rank（互发不同切片） | MoE 路由中将 Token 分发到对应专家所在 GPU |

---

### 2.2 硬件互联拓扑与 NCCL

集合通信的实测性能直接取决于底层物理互联架构。我们可以对比家用/经典单机拓扑与现代数据中心拓扑。

#### 经典环境（Classic in the home）

![经典单机多卡 PCIe 总线与以太网互联拓扑](https://media.springernature.com/lw685/springer-static/image/art%3A10.1186%2Fs42774-021-00098-3/MediaObjects/42774_2021_98_Fig1_HTML.png?as=webp)

- **同节点 GPU 通信**：同一台机器上的多张 GPU 通过 **PCIe 总线**通信（参见 [PCI Express](https://en.wikipedia.org/wiki/PCI_Express)；PCIe v7.0、16 通道带宽可达 `242 GB/s`）。
- **跨节点 GPU 通信**：不同机器上的 GPU 通过普通**以太网**（Ethernet）通信，带宽仅约 `200 MB/s`。

#### 现代数据中心环境（Modern in the data center）

![现代数据中心 GPU 节点与集群互联架构](/assets/images/gpu-node-overview.png)

典型的大规模 AI 集群呈现三层网络拓扑：

- **节点内**：每节点 8 张 GPU，通过 **NVLink** 连接到 **NVSwitch**（NVIDIA B200 的 NVLink 5.0 带宽达 `1.8 TB/s`；作为对照，B200 的 HBM 带宽为 `8 TB/s`）。
- **Pod 内**：每个 Pod 包含 256 个节点，通过 **InfiniBand** 互联（数据通路为 `PCIe -> HCA / InfiniBand NIC -> InfiniBand 光缆`），单卡跨节点带宽约 `0.05 TB/s`。
- **集群 / 数据中心级**：$N$ 个 Pod 组成集群或数据中心，Pod 之间通过以太网互联（数据通路为 `PCIe -> CPU`）。

#### 绕过 CPU：RDMA 的关键作用

- **标准以太网瓶颈**：数据必须经由 CPU 中转——先将数据拷贝至内核态 Socket 缓冲区（Kernel Socket Buffer），由 CPU 封装构建 TCP 数据包，再拷贝到网卡环形缓冲区（NIC Ring Buffer）发出，开销高昂。
- **远程直接内存访问**（Remote Direct Memory Access, RDMA）：允许一张 GPU 直接读写另一张 GPU 的显存，完全不经过 CPU。
- **硬件支持差异**：InfiniBand 原生支持 RDMA，而标准以太网不支持。

#### 前沿互联演进

- **GB200 / GB300 NVL72**：每个计算托盘（Tray）集成 8 张 GPU，每个机柜（Rack）部署 9 个托盘 $\rightarrow$ **72 张 GPU 共处同一个 NVLink 域**（NVLink Domain）内，大幅扩大超高带宽直连规模。
- **融合以太网上的 RDMA**（RDMA over Converged Ethernet, RoCE）：让以太网同样能够绕过 CPU 执行 RDMA；其机制与 InfiniBand 类似，性能略弱但成本显著更低，已被 Meta 广泛采用。

#### NVIDIA Collective Communication Library (NCCL)

**NCCL** 负责将抽象的集合通信原语翻译为 GPU 之间实际发送的底层数据包（参见 [NVIDIA GTC Spring 2021 演讲](https://www.nvidia.com/en-us/on-demand/session/gtcspring21-s31880/)）：

- **拓扑探测**：自动探测集群硬件拓扑（节点数、交换机、NVLink / PCIe 连接关系等）。
- **路径优化**：在多张 GPU 之间规划最优传输路径与算法（如 Ring、Tree 等）。
- **核函数直驱**：直接发射 GPU 核函数（Kernels）完成显存数据的发送与接收。

---

### 2.3 PyTorch 分布式库（`torch.distributed`）实战

PyTorch 分布式模块 `torch.distributed`（参见 [官方文档](https://pytorch.org/docs/stable/distributed.html)）向上层提供了统一的编程接口：

- 为各类集合通信原语提供简洁 API（例如 `all_gather_into_tensor`）。
- 针对不同硬件支持多种通信后端：`gloo`（CPU）与 `nccl`（GPU）。
- 同时提供更高层的分布式训练算法封装（例如 `FullyShardedDataParallel`），但本课程刻意不使用这些高层封装，而是从底层原语亲手搭建，以彻底理解其工作机制。

#### 源码逐行解析：验证 $\text{All-reduce} = \text{Reduce-scatter} + \text{All-gather}$

以下为 `lecture_07.py` 中 `torch_distributed` 与 `collective_operations_main` 的完整源码：

```python
def torch_distributed():
    text("PyTorch distributed library (`torch.distributed`) "), link(title="documentation", url="https://pytorch.org/docs/stable/distributed.html")
    text("- Provides clean interface for collective operations (e.g., `all_gather_into_tensor`)")
    text("- Supports multiple backends for different hardware: gloo (CPU), nccl (GPU)")
    text("- Also supports higher-level algorithms (e.g., `FullyShardedDataParallel`) [not used in this course]")

    text("Let's walk through some examples.")
    spawn(collective_operations_main, world_size=4)


def collective_operations_main(rank: int, world_size: int):  # @inspect rank world_size
    """This function is running asynchronously for each process (rank = 0, ..., world_size - 1)."""
    setup(rank, world_size)

    ### All-reduce (dist = torch.distributed)
    dist.barrier()  # Waits for all processes to get to this point (in this case, for print statements)

    data = tensor([0., 1, 2, 3], device=cuda_if_available(rank)) + rank  # Both input and output

    print(f"Rank {rank} [before all-reduce]: {data}", flush=True)
    dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)  # Modifies tensor in place
    print(f"Rank {rank} [after all-reduce]: {data}", flush=True)

    ### Reduce-scatter
    dist.barrier()

    input = torch.arange(world_size, dtype=torch.float32, device=cuda_if_available(rank)) + rank  # Input
    output = torch.empty(1, device=cuda_if_available(rank))  # Allocate output

    print(f"Rank {rank} [before reduce-scatter]: input = {input}, output = {output}", flush=True)
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    print(f"Rank {rank} [after reduce-scatter]: input = {input}, output = {output}", flush=True)

    ### All-gather
    dist.barrier()

    input = output  # Input is the output of reduce-scatter
    output = torch.empty(world_size, device=cuda_if_available(rank))  # Allocate output

    print(f"Rank {rank} [before all-gather]: input = {input}, output = {output}", flush=True)
    dist.all_gather_into_tensor(output_tensor=output, input_tensor=input, async_op=False)
    print(f"Rank {rank} [after all-gather]: input = {input}, output = {output}", flush=True)

    text("Indeed, all-reduce = reduce-scatter + all-gather!")

    cleanup()
```

代码细节说明：

- `collective_operations_main` 在 4 个进程（`rank = 0, 1, 2, 3`，`world_size = 4`）中异步并发执行；`dist.barrier()` 用于同步所有进程，保证每个阶段打印整齐分界。
- `dist.all_reduce` 是**原地修改**（in-place）输入张量 `data`；`dist.reduce_scatter_tensor` 与 `dist.all_gather_into_tensor` 则需要显式预分配输出张量 `output`。
- `async_op=False` 表示同步阻塞等待通信完成再继续执行后续语句。

#### 4 卡实测输出（`var/traces/lecture_07_stdout.txt`）

```text
Rank 3 [before all-reduce]: tensor([3., 4., 5., 6.], device='cuda:3')
Rank 1 [before all-reduce]: tensor([1., 2., 3., 4.], device='cuda:1')
Rank 2 [before all-reduce]: tensor([2., 3., 4., 5.], device='cuda:2')
Rank 0 [before all-reduce]: tensor([0., 1., 2., 3.], device='cuda:0')
Rank 0 [after all-reduce]: tensor([ 6., 10., 14., 18.], device='cuda:0')
Rank 3 [after all-reduce]: tensor([ 6., 10., 14., 18.], device='cuda:3')
Rank 1 [after all-reduce]: tensor([ 6., 10., 14., 18.], device='cuda:1')
Rank 2 [after all-reduce]: tensor([ 6., 10., 14., 18.], device='cuda:2')
Rank 0 [before reduce-scatter]: input = tensor([0., 1., 2., 3.], device='cuda:0'), output = tensor([0.], device='cuda:0')
Rank 1 [before reduce-scatter]: input = tensor([1., 2., 3., 4.], device='cuda:1'), output = tensor([0.], device='cuda:1')
Rank 2 [before reduce-scatter]: input = tensor([2., 3., 4., 5.], device='cuda:2'), output = tensor([0.], device='cuda:2')
Rank 3 [before reduce-scatter]: input = tensor([3., 4., 5., 6.], device='cuda:3'), output = tensor([0.], device='cuda:3')
Rank 0 [after reduce-scatter]: input = tensor([0., 1., 2., 3.], device='cuda:0'), output = tensor([6.], device='cuda:0')
Rank 1 [after reduce-scatter]: input = tensor([1., 2., 3., 4.], device='cuda:1'), output = tensor([10.], device='cuda:1')
Rank 3 [after reduce-scatter]: input = tensor([3., 4., 5., 6.], device='cuda:3'), output = tensor([18.], device='cuda:3')
Rank 2 [after reduce-scatter]: input = tensor([2., 3., 4., 5.], device='cuda:2'), output = tensor([14.], device='cuda:2')
Rank 0 [before all-gather]: input = tensor([6.], device='cuda:0'), output = tensor([ 0., 10., 14., 18.], device='cuda:0')
Rank 2 [before all-gather]: input = tensor([14.], device='cuda:2'), output = tensor([2., 3., 4., 5.], device='cuda:2')
Rank 1 [before all-gather]: input = tensor([10.], device='cuda:1'), output = tensor([1., 2., 3., 4.], device='cuda:1')
Rank 3 [before all-gather]: input = tensor([18.], device='cuda:3'), output = tensor([3., 4., 5., 6.], device='cuda:3')
Rank 0 [after all-gather]: input = tensor([6.], device='cuda:0'), output = tensor([ 6., 10., 14., 18.], device='cuda:0')
Rank 2 [after all-gather]: input = tensor([14.], device='cuda:2'), output = tensor([ 6., 10., 14., 18.], device='cuda:2')
Rank 1 [after all-gather]: input = tensor([10.], device='cuda:1'), output = tensor([ 6., 10., 14., 18.], device='cuda:1')
Rank 3 [after all-gather]: input = tensor([18.], device='cuda:3'), output = tensor([ 6., 10., 14., 18.], device='cuda:3')
```

实验结果精确验证了恒等式：`all-reduce` 直接产出的 `[6., 10., 14., 18.]`，与先 `reduce-scatter`（各卡分别得到 `[6.]`、`[10.]`、`[14.]`、`[18.]`）再 `all-gather` 拼回 `[6., 10., 14., 18.]` 的结果完全一致。

---

### 2.4 集合通信带宽基准测试（Benchmarking）

实际 GPU 间的通信究竟有多快？本节在 4 张 GPU 上以 `num_elements = 100 * 1024**2`（即 $104{,}857{,}600$ 个 `float32` 元素，单张量约 `400 MiB`）为负载，实测 `all_reduce` 与 `reduce_scatter` 的耗时与有效带宽。

参考资料：

- [How to reason about collective operations（NVIDIA nccl-tests 性能建模文档）](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#allreduce)
- [Sample benchmarking code（ml-engineering `all_reduce_bench.py`）](https://github.com/stas00/ml-engineering/blob/master/network/benchmarks/all_reduce_bench.py)

#### 完整基准测试源码

```python
def benchmarking():
    text("How fast does communication happen?")

    # All-reduce
    spawn(all_reduce, world_size=4, num_elements=100 * 1024**2)

    # Reduce-scatter
    spawn(reduce_scatter, world_size=4, num_elements=100 * 1024**2)

    text("References:")
    link(title="How to reason about collective operations", url="https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#allreduce")
    link(title="Sample benchmarking code", url="https://github.com/stas00/ml-engineering/blob/master/network/benchmarks/all_reduce_bench.py")


def all_reduce(rank: int, world_size: int, num_elements: int):
    setup(rank, world_size)  # @stepover

    # Create tensor
    data = torch.randn(num_elements, device=cuda_if_available(rank))

    # Warmup
    dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)
    torch.cuda.synchronize()  # Wait for CUDA kernels to finish
    dist.barrier()            # Wait for all the processes to get here

    # Perform all-reduce
    start_time = time.time()
    dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)
    torch.cuda.synchronize()  # Wait for CUDA kernels to finish
    dist.barrier()            # Wait for all the processes to get here
    end_time = time.time()

    duration = end_time - start_time
    print(f"[all_reduce] Rank {rank}: all_reduce(world_size={world_size}, num_elements={num_elements}) took {render_duration(duration)}", flush=True)  # @stepover

    # Measure the effective bandwidth
    dist.barrier()
    size_bytes = data.element_size() * data.numel()
    sent_bytes = size_bytes * 2 * (world_size - 1)  # 2x because send + receive, world_size-1 steps in all-reduce
    total_duration = world_size * duration
    bandwidth = sent_bytes / total_duration
    print(f"[all_reduce] Rank {rank}: all_reduce measured bandwidth = {round(bandwidth / 1024**3)} GB/s", flush=True)

    # Notes:
    # - Effective bandwidth ~ 2 * size_bytes / total_duration
    # - Independent of world_size
    # - Independent of topology (ring or tree)

    cleanup()  # @stepover


def reduce_scatter(rank: int, world_size: int, num_elements: int):
    setup(rank, world_size)  # @stepover

    # Create input and outputs
    input = torch.randn(world_size, num_elements, device=cuda_if_available(rank))  # Each rank has a matrix
    output = torch.empty(num_elements, device=cuda_if_available(rank))

    # Warmup
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    torch.cuda.synchronize()  # Wait for CUDA kernels to finish
    dist.barrier()            # Wait for all the processes to get here

    # Perform reduce-scatter
    start_time = time.time()
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    torch.cuda.synchronize()  # Wait for CUDA kernels to finish
    dist.barrier()            # Wait for all the processes to get here
    end_time = time.time()

    duration = end_time - start_time
    print(f"[reduce_scatter] Rank {rank}: reduce_scatter(world_size={world_size}, num_elements={num_elements}) took {render_duration(duration)}", flush=True)  # @stepover

    # Measure the effective bandwidth
    dist.barrier()
    data_bytes = input.element_size() * input.numel()  # How much data in the input
    sent_bytes = data_bytes * (world_size - 1)  # How much needs to be sent (no 2x here)
    total_duration = world_size * duration  # Total time for transmission
    bandwidth = sent_bytes / total_duration
    print(f"[reduce_scatter] Rank {rank}: reduce_scatter measured bandwidth = {round(bandwidth / 1024**3)} GB/s", flush=True)

    # Notes:
    # - all-reduce = reduce-scatter + all-gather
    # - all-reduce moves 2x the data in 2x the time compared to reduce-scatter, so similar bandwidth

    cleanup()  # @stepover
```

#### 计时纪律与有效总线带宽推导

1. **计时纪律**：
   - 先执行一次预热（Warmup），完成 NCCL 通信器初始化与显存分配。
   - 预热后与计时结束前都必须依次调用 `torch.cuda.synchronize()`（等待异步 CUDA 核函数全部执行完毕）与 `dist.barrier()`（等待所有进程齐步），否则 CPU 端 `time.time()` 测得的只是内核发射开销或单个最快进程的耗时。
2. **All-reduce 有效总线带宽**（Bus Bandwidth）：
   设单张 GPU 的张量字节数为 $S = \text{size\_bytes}$，总卡数为 $P = \text{world\_size}$，单次操作耗时为 $\Delta t = \text{duration}$。All-reduce 包含归约散射与全聚集两个阶段（$2\times$ 因子：发送与接收双向搬运），每阶段需要 $P - 1$ 步，因此整个通信组传输的总字节数为 $2(P - 1)S$，跨 $P$ 张卡的总传输时间预算为 $P \cdot \Delta t$：
   $$
   \text{BW}_{\text{all\_reduce}} = \frac{2(P - 1) S}{P \cdot \Delta t} = 2 \cdot \frac{P - 1}{P} \cdot \frac{S}{\Delta t}
   $$
   当 $P$ 较大时，$\frac{P - 1}{P} \to 1$，单卡有效总线带宽渐近于 $2S / \Delta t$（源码注释中简写为 `~ 2 * size_bytes / total_duration`，此处指单次通信的总耗时 $\Delta t$）。这一公式**与 `world_size` 无关**，也**与底层通信拓扑**（Ring 环形或 Tree 树形）**无关**，直接反映底层互联链路的硬件带宽上限。
3. **Reduce-scatter 有效总线带宽**：
   Reduce-scatter 仅包含一个阶段、共 $P - 1$ 步（不含 $2\times$ 因子）。设每卡输入矩阵总字节数为 $S_{\text{input}} = \text{data\_bytes}$：
   $$
   \text{BW}_{\text{reduce\_scatter}} = \frac{(P - 1) S_{\text{input}}}{P \cdot \Delta t} = \frac{P - 1}{P} \cdot \frac{S_{\text{input}}}{\Delta t}
   $$
   由于 $\text{All-reduce} = \text{Reduce-scatter} + \text{All-gather}$，在同等输入规模下，All-reduce 搬运了 $2\times$ 的数据、花费了 $2\times$ 的时间，因此两者的有效带宽基本相当。

#### 4 卡实测输出与数值分析

```text
[all_reduce] Rank 0: all_reduce(world_size=4, num_elements=104857600) took 1.60ms
[all_reduce] Rank 2: all_reduce(world_size=4, num_elements=104857600) took 1.38ms
[all_reduce] Rank 1: all_reduce(world_size=4, num_elements=104857600) took 1.50ms
[all_reduce] Rank 3: all_reduce(world_size=4, num_elements=104857600) took 1.38ms
[all_reduce] Rank 1: all_reduce measured bandwidth = 390 GB/s
[all_reduce] Rank 2: all_reduce measured bandwidth = 426 GB/s
[all_reduce] Rank 0: all_reduce measured bandwidth = 366 GB/s
[all_reduce] Rank 3: all_reduce measured bandwidth = 425 GB/s
[reduce_scatter] Rank 0: reduce_scatter(world_size=4, num_elements=104857600) took 2.61ms
[reduce_scatter] Rank 1: reduce_scatter(world_size=4, num_elements=104857600) took 2.47ms
[reduce_scatter] Rank 2: reduce_scatter(world_size=4, num_elements=104857600) took 2.39ms
[reduce_scatter] Rank 3: reduce_scatter(world_size=4, num_elements=104857600) took 2.39ms
[reduce_scatter] Rank 1: reduce_scatter measured bandwidth = 475 GB/s
[reduce_scatter] Rank 0: reduce_scatter measured bandwidth = 450 GB/s
[reduce_scatter] Rank 2: reduce_scatter measured bandwidth = 490 GB/s
[reduce_scatter] Rank 3: reduce_scatter measured bandwidth = 490 GB/s
```

注意上述两个测试的输入形状差异：

- `all_reduce` 每卡输入形状为 `(100M,)`（`400 MiB`），每卡有效发送量为 $400 \times 2 \times \frac{3}{4} = 600\text{ MiB}$，耗时约 `1.38–1.60 ms`，实测有效带宽 `366–426 GB/s`。
- `reduce_scatter` 每卡输入形状为 `(4, 100M)`（`1600 MiB`，为前者的 $4\times$），每卡有效发送量为 $1600 \times \frac{3}{4} = 1200\text{ MiB}$（恰好是前者的 $2\times$），耗时 `2.39–2.61 ms` 同样约为前者的 $2\times$；更大的消息体积进一步吃满了互联带宽，有效带宽达到 `450–490 GB/s`。

---

## 三、第二部分：深层 MLP 上的分布式训练原型

掌握集合通信原语与底层带宽特性后，我们在深层多层感知机（Deep MLP）上从零实现三种基础分布式训练策略。回顾课程前半段的计算量分析：**MLP 是 Transformer 架构中的主要计算瓶颈**，因此以深层 MLP 作为实验载体具有充分代表性。

三种策略分别沿三个正交维度切分计算图：

- **数据并行**（Data Parallelism）：沿**批大小**（Batch）维度切分。
- **张量并行**（Tensor Parallelism）：沿**宽度**（Width / 特征维度）切分。
- **流水线并行**（Pipeline Parallelism）：沿**深度**（Depth / 网络层数）切分。

三者共享同一份合成输入数据（`batch_size = 128`，`num_dim = 1024`）：

```python
def generate_sample_data():
    batch_size = 128
    num_dim = 1024
    data = torch.randn(batch_size, num_dim)
    return data
```

---

### 3.1 数据并行（Data Parallelism）

![数据并行沿 Batch 维度切分示意](/assets/images/data-parallelism.png)

**切分策略**：沿 Batch 维度切分输入数据，每个 Rank 获取全量 Batch 中的一个独立切片（在实际生产中，每个 Rank 应直接仅从磁盘读取属于自己的那份数据切片），同时每个 Rank 持有**全部模型参数**与**各自的优化器状态**。

#### 完整源码

```python
def data_parallelism():
    image("images/data-parallelism.png", width=300)
    text("Sharding strategy: each rank gets a slice of the data")

    data = generate_sample_data()
    spawn(data_parallelism_main, world_size=4, data=data, num_layers=4, num_steps=1)

    text("Notes:")
    text("- Losses are different across ranks (computed on local data)")
    text("- Gradients are all-reduced to be the same across ranks")
    text("- Therefore, parameters remain the same across ranks")

    text("Next time: FSDP/ZeRO: use all-gather and reduce-scatter to avoid holding all parameters in memory")


def data_parallelism_main(rank: int, world_size: int, data: tensor, num_layers: int, num_steps: int):
    setup(rank, world_size)  # @stepover

    # Get the slice of data for this rank (in practice, each rank should load only its own data)
    # --- B0 ---
    # --- B1 ---
    # --- B2 ---
    # --- B3 ---
    batch_size = data.size(0)  # @inspect batch_size
    num_dim = data.size(1)  # @inspect num_dim
    local_batch_size = int_divide(batch_size, world_size)  # @inspect local_batch_size @stepover
    start_index = rank * local_batch_size  # @inspect start_index
    end_index = start_index + local_batch_size  # @inspect end_index
    data = data[start_index:end_index].to(cuda_if_available(rank))

    # Create MLP parameters params[0], ..., params[num_layers - 1] (each rank has all parameters)
    params = [get_init_params(num_dim, num_dim, rank) for layer in range(num_layers)]
    optimizer = torch.optim.AdamW(params, lr=1e-3)  # Each rank has own optimizer state

    for step in range(num_steps):
        # Forward pass
        x = data
        for param in params:
            x = x @ param
            x = F.gelu(x)
        loss = x.square().mean()  # Loss function is average squared magnitude

        # Backward pass
        loss.backward()

        # Sync gradients across workers (ONLY difference between standard training and DDP)
        for param in params:
            dist.all_reduce(tensor=param.grad, op=dist.ReduceOp.AVG, async_op=False)

        # Update parameters
        optimizer.step()

        print(f"[data_parallelism] Rank {rank}: step = {step}, loss = {loss.item()}, params = {[summarize_tensor(params[layer]) for layer in range(num_layers)]}", flush=True)  # @stepover

    cleanup()  # @stepover
```

#### 运行参数与 4 卡实测输出

- 运行期张量切分：`batch_size = 128`，`num_dim = 1024`，`world_size = 4`，`local_batch_size = 32`；四个 Rank 分别处理切片 `[0:32]`、`[32:64]`、`[64:96]`、`[96:128]`。
- 标准单卡训练与分布数据并行（DDP）之间的**唯一代码差异**，就是反向传播后对所有参数梯度调用 `dist.all_reduce(tensor=param.grad, op=dist.ReduceOp.AVG, async_op=False)`。

```text
[data_parallelism] Rank 2: step = 0, loss = 0.011991873383522034, params = ['1024x1024[-0.0299...]', '1024x1024[-0.0299...]', '1024x1024[-0.0279...]', '1024x1024[-0.0299...]']
[data_parallelism] Rank 0: step = 0, loss = 0.01151061337441206, params = ['1024x1024[-0.0299...]', '1024x1024[-0.0299...]', '1024x1024[-0.0279...]', '1024x1024[-0.0299...]']
[data_parallelism] Rank 3: step = 0, loss = 0.012755745090544224, params = ['1024x1024[-0.0299...]', '1024x1024[-0.0299...]', '1024x1024[-0.0279...]', '1024x1024[-0.0299...]']
[data_parallelism] Rank 1: step = 0, loss = 0.012116298079490662, params = ['1024x1024[-0.0299...]', '1024x1024[-0.0299...]', '1024x1024[-0.0279...]', '1024x1024[-0.0299...]']
```

关键结论：

- 各 Rank 的 `loss` 互不相同（分别在各自的本地 32 条样本上计算）。
- 经过 `all_reduce(..., op=dist.ReduceOp.AVG)` 后，所有 Rank 拿到完全一致的平均梯度。
- 因此，在相同初始参数与优化器配置下，执行 `optimizer.step()` 后各 Rank 的模型参数始终完全同步（全部更新为 `['1024x1024[-0.0299...]', '1024x1024[-0.0299...]', '1024x1024[-0.0279...]', '1024x1024[-0.0299...]']`）。
- **下节延伸**：下一讲（[Lecture 8](../lec08-parallelism-3d/)）将深入 **FSDP / ZeRO**，通过将 `all-reduce` 拆解为 `all-gather` 与 `reduce-scatter`，彻底消除每张 GPU 重复持有全量参数、梯度和优化器状态的显存开销（工程实现见 [Assignment 2](../asst2-systems/)）。

---

### 3.2 张量并行（Tensor Parallelism）

![张量并行沿宽度维度切分示意](/assets/images/tensor-parallelism.png)

**切分策略**：沿模型宽度（隐藏层特征维度 `num_dim`）切分参数矩阵，每个 Rank 仅持有每一层权重矩阵的 $1 / \text{world\_size}$；输入数据与完整激活值则在各卡之间同步传输。

#### 完整源码

```python
def tensor_parallelism():
    image("images/tensor-parallelism.png", width=300)
    text("Sharding strategy: each rank gets part of each layer, transfer all data/activations")

    data = generate_sample_data()
    spawn(tensor_parallelism_main, world_size=4, data=data, num_layers=4)


def tensor_parallelism_main(rank: int, world_size: int, data: tensor, num_layers: int):
    setup(rank, world_size)  # @stepover

    data = data.to(cuda_if_available(rank))  # All ranks get the data (batch_size x num_dim)
    batch_size = data.size(0)  # @inspect batch_size
    num_dim = data.size(1)  # @inspect num_dim
    local_num_dim = int_divide(num_dim, world_size)  # Shard `num_dim`  @inspect local_num_dim @stepover

    # Create model (each rank gets 1/world_size of the parameters)
    #  |  |  |  |
    # W0 W1 W2 W3
    #  |  |  |  |
    params = [get_init_params(num_dim, local_num_dim, rank) for layer in range(num_layers)]

    # Forward pass
    x = data
    for layer in range(num_layers):
        # Compute activations (batch_size x local_num_dim)
        x = x @ params[layer]  # Note: this is only on a slice of the parameters
        x = F.gelu(x)

        # Allocate memory for activations (world_size x batch_size x local_num_dim)
        activations = [torch.empty(batch_size, local_num_dim, device=cuda_if_available(rank)) for _ in range(world_size)]

        # Send activations via all gather
        dist.all_gather(tensor_list=activations, tensor=x, async_op=False)

        # Concatenate them to get batch_size x num_dim
        x = torch.cat(activations, dim=1)

    print(f"[tensor_parallelism] Rank {rank}: forward pass produced activations {summarize_tensor(x)}", flush=True)  # @stepover

    # Backward pass: homework exercise

    cleanup()  # @stepover
```

#### 运行参数与 4 卡实测输出

- 运行期张量切分：`batch_size = 128`，`num_dim = 1024`，`world_size = 4`，`local_num_dim = 256`。每层权重按列切分为 4 块形状为 `1024 x 256` 的子矩阵 $W_0, W_1, W_2, W_3$，每张卡本地算出形状为 `128 x 256` 的局部激活后，通过 `dist.all_gather` 收集全部 4 块并在特征维（`dim=1`）拼接还原为 `128 x 1024`，供下一层输入使用。
- 反向传播留作课后练习（Homework exercise）。

```text
[tensor_parallelism] Rank 0: forward pass produced activations 128x1024[4.0669...]
[tensor_parallelism] Rank 1: forward pass produced activations 128x1024[4.0669...]
[tensor_parallelism] Rank 2: forward pass produced activations 128x1024[4.0669...]
[tensor_parallelism] Rank 3: forward pass produced activations 128x1024[4.0669...]
```

四个 Rank 均输出完全相同的最终激活张量 `128x1024[4.0669...]`。由于**每一层**前向传播都必须执行一次跨卡激活同步，张量并行对互联带宽和延迟极其敏感，通常仅部署在具备 NVLink / NVSwitch 的单个节点（或单一 NVLink 域）内部。

---

### 3.3 流水线并行（Pipeline Parallelism）

![流水线并行沿深度维度切分示意](/assets/images/pipeline-parallelism.png)

**切分策略**：沿模型深度（网络层数 `num_layers`）切分，每个 Rank 仅持有连续的一段网络层子集，只在相邻阶段（Stage）的边界通过点对点通信传递激活值。

#### 完整源码

```python
def pipeline_parallelism():
    image("images/pipeline-parallelism.png", width=300)
    text("Sharding strategy: each rank gets subset of layers, transfer all data/activations")

    data = generate_sample_data()
    spawn(pipeline_parallelism_main, world_size=2, data=data, num_layers=4, num_micro_batches=4)


def pipeline_parallelism_main(rank: int, world_size: int, data: tensor, num_layers: int, num_micro_batches: int):
    setup(rank, world_size)  # @stepover

    # Use all the data
    data = data.to(cuda_if_available(rank))
    batch_size = data.size(0)  # @inspect batch_size
    num_dim = data.size(1)  # @inspect num_dim

    # Split up layers
    local_num_layers = int_divide(num_layers, world_size)  # @inspect local_num_layers @stepover

    # Each rank gets a subset of layers
    local_params = [get_init_params(num_dim, num_dim, rank) for layer in range(local_num_layers)]  # @stepover

    # Forward pass

    # Break up into micro batches to minimize the bubble
    micro_batch_size = int_divide(batch_size, num_micro_batches)  # @inspect micro_batch_size @stepover
    if rank == 0:
        # The data
        micro_batches = data.chunk(chunks=num_micro_batches, dim=0)
    else:
        # Allocate memory for activations
        micro_batches = [torch.empty(micro_batch_size, num_dim, device=cuda_if_available(rank)) for _ in range(num_micro_batches)]

    for x in micro_batches:
        # Get activations from previous rank
        if rank - 1 >= 0:
            dist.recv(tensor=x, src=rank - 1)

        # Compute layers assigned to this rank
        for param in local_params:
            x = x @ param
            x = F.gelu(x)

        # Send to the next rank
        if rank + 1 < world_size:
            print(f"[pipeline_parallelism] Rank {rank}: sending {summarize_tensor(x)} to rank {rank + 1}", flush=True)  # @stepover
            dist.send(tensor=x, dst=rank + 1)

    text("Not handled: overlapping communication/computation to eliminate pipeline bubbles")

    # Backward pass: homework exercise

    cleanup()  # @stepover
```

#### 运行参数与 2 卡实测输出

- 运行期切分：`world_size = 2`，`num_layers = 4`，`local_num_layers = 2`（Rank 0 负责前 2 层，Rank 1 负责后 2 层）；将 `batch_size = 128` 切分为 `num_micro_batches = 4` 个微批次（Micro-batches），每个 `micro_batch_size = 32`，以降低流水线气泡（Pipeline Bubble）。
- Rank 0 对每个微批次完成前 2 层计算后调用 `dist.send` 发往 Rank 1；Rank 1 调用 `dist.recv` 接收后继续完成剩余 2 层计算。
- 尚未处理的部分：通过通信与计算重叠以及更精细的流水线调度来消除气泡；反向传播同样留作课后练习。

```text
[pipeline_parallelism] Rank 0: sending 32x1024[0.2459...] to rank 1
[pipeline_parallelism] Rank 0: sending 32x1024[0.1663...] to rank 1
[pipeline_parallelism] Rank 0: sending 32x1024[0.7809...] to rank 1
[pipeline_parallelism] Rank 0: sending 32x1024[-0.1654...] to rank 1
```

#### 三种基础并行策略对照

| 策略 | 切分维度 | 每卡持有参数 | 核心通信操作 | 通信频率与特征 | 适用互联条件 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 数据并行（DDP） | Batch（样本维） | 完整参数副本 | `dist.all_reduce`（梯度） | 每训练步同步一次梯度 | 节点内 NVLink 或跨节点 InfiniBand |
| 张量并行（TP） | Width（特征维） | 每层的 $1/P$ | `dist.all_gather`（激活） | 每一层前向/反向均需同步 | 必须使用极高速互联（如 NVLink） |
| 流水线并行（PP） | Depth（网络层） | 连续 $L/P$ 层 | `dist.send` / `dist.recv`（激活） | 仅在阶段边界按微批次点对点传输 | 可容忍较慢跨节点互联，但需压低气泡 |

---

## 四、分布式运行基础设施与辅助函数

`lecture_07.py` 下半部分及 `gpu_util.py` 提供了支撑上述全部多进程实验与单步追踪演示的底层工具函数。

### 4.1 设备选择（`gpu_util.py`）

```python
def cuda_if_available(index: int = 0) -> torch.device:
    """Try to use the GPU if possible, otherwise, use CPU."""
    if torch.cuda.is_available():
        return torch.device(f"cuda:{index}")
    else:
        return torch.device("cpu")
```

### 4.2 进程组初始化、多进程启动与追踪兼容（`lecture_07.py`）

```python
def setup(rank: int, world_size: int):
    """Initializes the distributed environment (called at start of process)."""
    # Specify where master lives (rank 0), used to coordinate (actual data goes through NCCL)
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "15623"

    if torch.cuda.is_available():
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    else:
        dist.init_process_group("gloo", rank=rank, world_size=world_size)


def cleanup():
    """Cleans up the distributed environment (called at end of process)."""
    torch.distributed.destroy_process_group()


class DisableDistributed:
    """
    Context manager that temporarily disables distributed functions (replaces with no-ops).
    This is for when we're tracing the lecture, since we can't trace through
    multiprocessing, so we just want to run the function directly without
    distributed communication.
    """
    def __enter__(self):
        self.old_functions = {}
        for name in dir(dist):
            value = getattr(dist, name, None)
            if isfunction(value):
                self.old_functions[name] = value
                setattr(dist, name, lambda *args, **kwargs: None)

    def __exit__(self, exc_type, exc_value, traceback):
        for name in self.old_functions:
            setattr(dist, name, self.old_functions[name])


def spawn(func: Callable, world_size: int, *args, **kwargs):
    """
    Launches `world_size` processes that each calls `func` on world_size, args, kwargs.
    Note: if we are being traced (inside edtrace), we just run the function directly without multiprocessing and disable distributed functions.
    """
    # Note: assume kwargs are in the same order as what main needs
    if not sys.gettrace():
        # This is the normal code path for multiprocessing
        args = (world_size,) + args + tuple(kwargs.values())
        mp.spawn(func, args=args, nprocs=world_size, join=True)
    else:
        # If we're being traced (inside edtrace), just run the function directly.
        with DisableDistributed():  # @stepover
            args = (0, world_size,) + args + tuple(kwargs.values())
            func(*args)


def get_init_params(num_inputs: int, num_outputs: int, rank: int) -> nn.Parameter:
    """Create parameters and put them on the `rank`-th GPU."""
    torch.random.manual_seed(0)  # For reproducibility
    return nn.Parameter(torch.randn(num_inputs, num_outputs, device=cuda_if_available(rank)) / math.sqrt(num_outputs))


def int_divide(a: int, b: int):
    """Return a / b and throw an error if there's a remainder."""
    assert a % b == 0
    return a // b


def summarize_tensor(tensor: tensor) -> str:
    return "x".join(map(str, tensor.shape)) + "[" + str(round(tensor.view(-1)[0].item(), 4)) + "...]"


def render_duration(duration: float) -> str:
    if duration < 1e-3:
        return f"{duration * 1e6:.2f}us"
    if duration < 1:
        return f"{duration * 1e3:.2f}ms"
    return f"{duration:.2f}s"


if __name__ == "__main__":
    main()
```

核心工程细节：

- **控制面与数据面分离**：`MASTER_ADDR` 与 `MASTER_PORT` 仅用于 `rank 0` 协调进程组握手建连（控制面）；实际的张量数据传输由 NCCL 直接经由 NVLink / InfiniBand 完成（数据面）。
- **追踪模式兼容**：由于 Python 调试器 / `edtrace` 无法跨多进程追踪，`spawn` 通过检查 `sys.gettrace()` 自动切换路径——在追踪环境下借由 `DisableDistributed` 将 `torch.distributed` 全部函数暂时替换为无操作函数，并在单进程中以 `rank = 0` 直接执行目标函数。
- **确定性初始化**：`get_init_params` 显式固定 `torch.random.manual_seed(0)` 并按 $1 / \sqrt{\text{num\_outputs}}$ 缩放方差，保证 DDP 中不同 Rank 初始化出完全一致的权重矩阵，且深层前向传播数值不发散。

---

## 五、未涵盖议题与全讲总结

### 本讲尚未涵盖的内容

为了突出核心机制，上述极简实现有意省略了生产级分布式训练框架中的若干关键要素：

- **通信与计算的重叠**（Communication / computation overlap）：将异步通信隐藏在反向传播或前向矩阵乘计算中。
- **更通用的模型架构**：引入注意力机制（Attention）、归一化层、嵌入层等完整 Transformer 组件。
- **其他并行形态及其组合**：例如序列并行（Sequence Parallelism）、专家并行（Expert Parallelism），以及将多种并行维度混合编排（3D / ND Parallelism）。
- **JAX / TPU 声明式并行范式**：在 JAX / TPU 生态（例如 Stanford CRFM 发布的 [Levanter](https://crfm.stanford.edu/2023/06/16/levanter-1_0-release.html)）中，开发者只需定义模型结构与切分策略（Sharding Strategy），底层集合通信的插入与调度完全交给 JAX 编译器自动完成。本课程选用 PyTorch 从原语写起，目的是让开发者清晰看见分布式系统的每一层内部机制。

### 全讲核心总结

- **多维度并行谱系**：可以沿多个维度实施并行——数据并行（Batch）、张量与专家并行（Width）、流水线并行（Depth）、序列并行（Length）。
- **数据并行的两种形态**：DDP 使用 `all-reduce` 同步梯度；FSDP / ZeRO 将其拆解为 `all-gather` + `reduce-scatter` 以消除显存冗余。
- **张量并行的硬件前提**：由于每层都需要同步激活，张量并行必须运行在极高速的互联之上（例如 NVLink）。
- **流水线并行的权衡**：可以在较慢的互联上运行，但必须通过微批次与高级调度策略减少流水线气泡。
- **系统设计的三元权衡**：面对算力与显存限制，本质上只有三种选择——**重计算**（re-compute）、保存在本地**显存**（memory）中，或存放在另一张 GPU 的显存中并在需要时**通信**（communicate）。
- **长期演进趋势**：硬件互联速度会持续提升，但模型规模的需求永远会同步增长，因此这种多级分层的并行系统架构将长期存在。

> 延伸阅读：下一讲（[Lecture 8](../lec08-parallelism-3d/)）将系统展开 ZeRO / FSDP 显存与通信分析、流水线调度（GPipe / 1F1B / Zero-Bubble）、张量/序列/专家/上下文并行以及前沿大模型集群配置；工程落地则对应 [Assignment 2](../asst2-systems/) 中的分布式数据并行与优化器状态分片实现。
