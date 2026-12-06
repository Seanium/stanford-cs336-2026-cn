本讲（Percy Liang 主讲，对应源码 `lecture_07.py`）从单卡 GPU 内的算子融合与存储层次优化出发，正式迈入**多卡与多节点分布式并行训练**的世界。无论是单卡还是多卡集群，核心矛盾始终一致：**计算单元（ALU / Tensor Core）与输入输出数据在物理空间上分离**，因此分布式系统设计的统一主线就是**编排计算与通信，规避跨设备数据传输瓶颈**。本讲涵盖硬件互联拓扑（NVLink / NVSwitch / InfiniBand / RDMA / RoCE）、NCCL 集合通信原语、`torch.distributed` 编程接口与真实 B200 集群基准测试、数据并行（DDP）及其梯度分桶/计算通信重叠工程优化、**ZeRO Stage 1 / 2 / 3（FSDP）** 显存与通信权衡，以及张量并行（TP）与流水线并行（PP）的极简实现。

---

## 课程全景：从单卡访存瓶颈到多卡分布式通信

上周（Lecture 6）聚焦于**单张 GPU 内部**的并行与优化——通过算子融合（Fusion）与分块（Tiling）减少 HBM 访存次数；本周（Lecture 7）则聚焦于**跨越多个 GPU 与多个计算节点**的并行与优化——通过**副本复制（Replication）**与**切分（Sharding）**减少跨 GPU / 跨节点的通信量。

![多 GPU 节点与集群硬件互联总览](/assets/images/gpu-node-overview.png)

将单卡与多卡的存储及互联媒介放在同一个广义层次结构（Generalized Hierarchy）中，可以清晰看到带宽与延迟的逐级衰减：

| 层级 | 范围 | 物理介质 | 典型特点 |
| :--- | :--- | :--- | :--- |
| **L1** | 单节点，单 GPU | L1 Cache / Shared Memory（SRAM） | 速度最快，容量极小（KB 级） |
| **L2** | 单节点，单 GPU | HBM（高带宽显存） | B200 达 $8\text{ TB/s}$，容量数十至上百 GB |
| **L3** | 单节点，多 GPU | **NVLink / NVSwitch** | B200 NVLink 5.0 达 $1.8\text{ TB/s}$ |
| **L4** | 多节点，多 GPU | **InfiniBand / Ethernet** | 速度最慢（IB 约 $0.05\text{ TB/s}$，普通以太网更慢） |

### 为什么要使用多 GPU 训练？

驱动分布式训练的根本原因只有两条：

1. **显存容量限制（Memory Wall）**：模型参数（连同优化器状态、梯度和前向激活值）无法全部装入单张 GPU 的显存中。
2. **算力吞吐限制（Compute Wall）**：需要调用更多 GPU（提供更多的 FLOPs）以缩短端到端训练时间。

本讲结构分为两部分（在直接执行 `python lecture_07.py` 时，会通过多进程启动多个 Rank 并打印每个进程的输出；在 `edtrace` 追踪模式下则关闭多进程，官方测试日志参见 `var/traces/lecture_07_stdout.txt`）：

- **第一部分：分布式通信与计算的构建基元**——集合通信原语（编程模型）、GPU 硬件互联拓扑、`torch.distributed` / NCCL 实现、实测通信带宽基准测试（Benchmarking）。
- **第二部分：分布式训练策略**——在深层 MLP 上逐步演进极简实现（MLP 是 Transformer 中的主要计算瓶颈，因此具有充分代表性），包括**数据并行（DDP）与梯度分桶/重叠**、**ZeRO-1/2/3（FSDP）**，以及**张量并行（TP）**与**流水线并行（PP）**。

---

## 第一部分：集合通信原语（Collective Operations）

**集合通信原语（Collective Operations）** 是分布式并行编程的概念基石，源自 20 世纪 80 年代的经典并行计算文献。“集合（Collective）”意味着程序员在多台设备之间指定一种**全局性的统一通信模式**，而不必手工编写繁琐且容易死锁的点对点（Point-to-Point）收发逻辑——由底层通信库统一调度通常也更快、更高效。

![分布式进程 Rank 与 World Size 拓扑示意](/assets/images/ranks.png)

### 基本设定与术语体系

- **Rank**：指代集群中的某一个特定设备或进程（例如 `0, 1, 2, 3`）。
- **World Size**：参与当前通信组的设备总数（例如 `4`）。

核心原语分为三个层次：

- **基础原语**：Broadcast（广播）、Scatter（散射）、Gather（聚集）、Reduce（归约）。
- **主力原语（Workhorse）**：All-gather（全聚集）、Reduce-scatter（归约散射）、All-reduce（全归约）。
- **稀疏路由原语**：All-to-all（全对全，常用于 MoE 混合专家模型）。

### 八大集合通信原语详解

以下以 `world_size = 4` 为例，给出每个原语精确的张量输入与输出语义：

#### 1. Broadcast（广播）

将 `rank 0` 上的张量完整复制到所有其他 Ranks。

```python
# Input
rank0 = tensor([0., 1, 2, 3])

# Output
rank0 = tensor([0., 1, 2, 3])
rank1 = tensor([0., 1, 2, 3])
rank2 = tensor([0., 1, 2, 3])
rank3 = tensor([0., 1, 2, 3])
```

- **典型用例**：训练开始时，仅由 `rank 0` 从磁盘读取初始模型权重（Checkpoint），然后通过 `Broadcast` 同步给所有其他 Ranks，确保初始参数一致。

#### 2. Scatter（散射）

将 `rank 0` 上的张量切分后，按顺序分发给各个 Rank。

```python
# Input
rank0 = tensor([0., 1, 2, 3])

# Output
rank0 = tensor([0.])
rank1 = tensor([1.])
rank2 = tensor([2.])
rank3 = tensor([3.])
```

- **说明**：`Scatter` 是理解 `Reduce-scatter` 的重要垫脚石。

#### 3. Gather（聚集）

从所有 Ranks 收集各自持有的片段，汇总到 `rank 0` 上（恰好是 `Scatter` 的逆操作）。

```python
# Input
rank0 = tensor([0.])
rank1 = tensor([1.])
rank2 = tensor([2.])
rank3 = tensor([3.])

# Output
rank0 = tensor([0., 1, 2, 3])
```

- **说明**：`Gather` 是理解 `All-gather` 的重要垫脚石。

#### 4. Reduce（归约）

从所有 Ranks 收集片段到 `rank 0`，并在收集过程中执行某种满足结合律和交换律的规约运算（例如 `sum`、`min`、`max`）。

```python
# Input
rank0 = tensor([0.])
rank1 = tensor([1.])
rank2 = tensor([2.])
rank3 = tensor([3.])

# Output
rank0 = tensor([6.])  # Sum of all ranks (0 + 1 + 2 + 3)
```

- **说明**：`Reduce` 是理解 `All-reduce` 的重要垫脚石。

#### 5. All-gather（全聚集）

对**所有 Ranks** 执行 Gather，使得每个 Rank 最终都拥有拼接后的完整张量（而不仅仅是 `rank 0`）。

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

- **典型用例**：在 ZeRO-3 / FSDP 中，每个 Rank 平时仅持有模型参数的一个分片（Shard），在前向计算某层之前通过 `All-gather` 聚合出该层的完整参数。

#### 6. Reduce-scatter（归约散射）

在每个维度（切片位置）上对所有 Ranks 的输入执行归约运算（如求和），并将不同位置的结果散射到对应的 Rank 上。

```python
# Input
rank0 = tensor([0., 1, 2, 3])
rank1 = tensor([1., 2, 3, 4])
rank2 = tensor([2., 3, 4, 5])
rank3 = tensor([3., 4, 5, 6])

# Output
rank0 = tensor([6.])   # Sum along dim 0 (0 + 1 + 2 + 3)
rank1 = tensor([10.])  # Sum along dim 1 (1 + 2 + 3 + 4)
rank2 = tensor([14.])  # Sum along dim 2 (2 + 3 + 4 + 5)
rank3 = tensor([18.])  # Sum along dim 3 (3 + 4 + 5 + 6)
```

- **典型用例**：反向传播完成后，需要将来自不同数据分片（Data Shards）的梯度求和，但只让每个 Rank 分布式保存自己负责的那 $1/P$ 梯度分片，避免每张卡存储全量同步梯度。

#### 7. All-reduce（全归约）

对所有 Ranks 的输入执行归约运算，并让所有 Ranks 都拿到完整的归约结果。核心恒等式如下：

$$
\text{All-reduce} \;=\; \text{Reduce-scatter} \;+\; \text{All-gather}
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

- **典型用例**：标准数据并行（DDP）在反向传播后，对各个数据分片上的梯度求和，并使所有 Ranks 保留完整且一致的梯度以更新各自的完整参数副本。
- **架构意义**：将 `All-reduce` 拆解为 `Reduce-scatter + All-gather` 带来了极大的调度与显存释放灵活性——这正是 **ZeRO / FSDP** 能够消除参数与优化器冗余的数学根基。

#### 8. All-to-all（全对全）

每个 Rank 向其他所有 Rank 发送不同的数据切片（最为通用的集合原语）。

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

- **关键注释**：
  - **核心用于 MoE（Mixture of Experts）**：每个 Rank 持有输入 Batch 的一部分数据切片以及全模型专家（Experts）的一个子集；在路由阶段需要通过 `All-to-all` 将 Token 路由发送给对应的专家所在 GPU。
  - 在切分均衡（Balanced Splits）的情况下，`All-to-all` 在结构上等价于一次**分布式矩阵转置**。
  - `All-to-all` 也支持非均衡切分（如动态路由导致的负载倾斜），但系统工程上应尽量保证各路切分均衡以避免木桶效应。

### 术语记忆法则

- **Reduce**：执行某种满足结合律与交换律的聚合运算（如 `sum`、`min`、`max`）。
- **Scatter**：`Gather` 的逆操作（分发切片 vs 收集切片）。
- **All-**：表示目标设备覆盖**全部** Ranks（而不仅是 `rank 0`）。

---

## 硬件互联拓扑与 NCCL 通信栈

软件原语的最终执行速度完全受限于底层硬件互联架构。我们需要区分**消费级/桌面工作站拓扑**与**现代 AI 数据中心拓扑**。

### 经典桌面/工作站级拓扑（Classic in the home）

![经典单机多卡 PCIe 总线与以太网互联拓扑](https://media.springernature.com/lw685/springer-static/image/art%3A10.1186%2Fs42774-021-00098-3/MediaObjects/42774_2021_98_Fig1_HTML.png?as=webp)

- **节点内 GPU 通信**：同一台主机内的多张 GPU 通过 **PCIe 总线**通信（例如 PCIe v7.0 x16 通道理论单向带宽可达 `242 GB/s`，常见服务器多为 PCIe 4.0/5.0 x16，约 32–64 GB/s）。
- **跨节点 GPU 通信**：不同主机上的 GPU 通过普通**以太网（Ethernet）**通信，带宽仅约 `200 MB/s` 量级（千兆/万兆普通网口），延迟极高。

### 现代数据中心级拓扑（Modern in the data center）

![现代数据中心 GPU 节点与集群互联架构](/assets/images/gpu-node-overview.png)

现代大模型训练集群采用严格分层的网络架构：

1. **节点内（Intra-node）**：典型配置为 **每节点 8 张 GPU**，通过高速 **NVLink** 互联并接入 **NVSwitch** 全互联交换芯片。例如 NVIDIA B200 的 **NVLink 5.0 双向总带宽达 `1.8 TB/s`**（作为参照，B200 单卡 HBM 显存带宽为 `8 TB/s`）。
2. **Pod 内（Intra-pod）**：通常 **256 个节点**组成一个 Pod，通过 **InfiniBand（IB）** 网络互联（数据路径为 `GPU -> PCIe -> HCA / InfiniBand NIC -> InfiniBand 光缆`），单卡跨节点带宽约 **`0.05 TB/s`**（约 `50 GB/s`，即 400 Gbps NDR InfiniBand）。
3. **跨 Pod / 数据中心级（Inter-pod）**：$N$ 个 Pod 之间通过以太网（Ethernet）互联（数据路径为 `GPU -> PCIe -> CPU`）。

### 绕过 CPU：RDMA 与 RoCE 的核心价值

- **传统以太网的瓶颈**：数据通信必须经过主机 CPU——需要将显存数据拷贝至内核态 Socket 缓冲区（Kernel Socket Buffer），由 CPU 构造 TCP/IP 数据包，再拷贝至网卡环形缓冲区（NIC Ring Buffer）发送，带来巨大的 CPU 开销与微秒级延迟。
- **RDMA（Remote Direct Memory Access，远程直接内存访问）**：允许一台机器上的 GPU **直接读写另一台机器上 GPU 的显存**，完全绕过双方 CPU 与操作系统内核协议栈。**InfiniBand 原生支持 RDMA**，而标准以太网不支持。

### 前沿硬件互联演进

- **GB200 / GB300 NVL72**：每个计算托盘（Tray）集成 8 张 GPU，每个机柜（Rack）部署 9 个托盘 $\rightarrow$ **72 张 GPU 被统一纳入同一个 NVLink 域（NVLink Domain）**，无需通过 PCIe 或 InfiniBand 即可实现机柜级超高带宽全互联。
- **RoCE（RDMA over Converged Ethernet）**：融合以太网上的 RDMA 技术，同样能够绕过 CPU 直接访问远端显存；其延迟与性能表现略弱于 InfiniBand，但成本显著更低，被 Meta 等超大规模集群广泛采用。

### NVIDIA Collective Communication Library (NCCL)

**NCCL** 是将上层集合通信原语翻译为 GPU 间底层传输数据包的核心通信库：

- **自动拓扑探测**：探测主机内与集群的物理硬件拓扑（节点数、NVSwitch、PCIe Switch、NIC 亲和性等）。
- **通信路径优化**：根据数据量与拓扑自动选择最优算法（如 Ring、Double Binary Tree、NVLS 等）并规划传输路径。
- **GPU 内核直驱**：直接发射轻量级 GPU Kernel 完成 GPU 显存间或 GPUDirect RDMA 的数据收发与规约计算。

---

## `torch.distributed` 编程接口与实战演练

PyTorch 的分布式通信模块 `torch.distributed` 为上述原语提供了统一的 Python 接口（如 `dist.all_gather_into_tensor`、`dist.reduce_scatter_tensor`、`dist.all_reduce`）：

- **多后端支持**：支持 `gloo`（CPU 后端，常用于无 GPU 本地调试或控制面通信）与 `nccl`（NVIDIA GPU 后端，生产训练主力）。
- **高层算法封装**：也提供如 `FullyShardedDataParallel` 等高层封装（注：本讲旨在从零剖析底层原理，因此手写原语而不直接调用高层封装）。

### 集合通信代码实战与恒等式验证

以下为 `lecture_07.py` 中 `collective_operations_main` 及完整进程启动与分布式辅助设施源码（支持直接多进程运行与单步追踪模式）：

```python
def torch_distributed():
    text("PyTorch distributed library (`torch.distributed`) ")
    # Supports multiple backends: gloo (CPU), nccl (GPU)
    spawn(collective_operations_main, world_size=4)


def collective_operations_main(rank: int, world_size: int):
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

    # Indeed, all-reduce = reduce-scatter + all-gather!
    cleanup()
```

#### 分布式环境初始化与辅助基础设施（`lecture_07.py` & `gpu_util.py`）

```python
def cuda_if_available(index: int = 0) -> torch.device:
    """Try to use the GPU if possible, otherwise, use CPU."""
    if torch.cuda.is_available():
        return torch.device(f"cuda:{index}")
    else:
        return torch.device("cpu")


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
```

#### Modal CUDA 13.2 实测输出（摘自 `var/traces/lecture_07_stdout.txt`）

在 4 张 GPU 上运行上述代码，精确验证了 $\text{All-reduce} = \text{Reduce-scatter} + \text{All-gather}$：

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

---

## 集合通信带宽基准测试（NCCL Benchmarking）

实际通信速度有多快？下面在 4 张 GPU 上针对 `100 * 1024**2`（104,857,600 个 `float32` 元素，即 `400 MiB`）的大张量测量 `all_reduce` 与 `reduce_scatter` 的有效总线带宽（参考 `NVIDIA/nccl-tests` 性能模型与 `all_reduce_bench.py`）。

```python
def benchmarking():
    # All-reduce
    spawn(all_reduce, world_size=4, num_elements=100 * 1024**2)

    # Reduce-scatter
    spawn(reduce_scatter, world_size=4, num_elements=100 * 1024**2)


def all_reduce(rank: int, world_size: int, num_elements: int):
    setup(rank, world_size)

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
    print(f"[all_reduce] Rank {rank}: all_reduce(world_size={world_size}, num_elements={num_elements}) took {render_duration(duration)}", flush=True)

    # Measure the effective bandwidth
    dist.barrier()
    size_bytes = data.element_size() * data.numel()
    sent_bytes = size_bytes * 2 * (world_size - 1)  # 2x because send + receive, world_size-1 steps in all-reduce
    total_duration = world_size * duration
    bandwidth = sent_bytes / total_duration
    print(f"[all_reduce] Rank {rank}: all_reduce measured bandwidth = {round(bandwidth / 1024**3)} GB/s", flush=True)

    # Notes:
    # - Effective bandwidth ~ 2 * size_bytes / duration (for large world_size)
    # - Independent of world_size
    # - Independent of topology (ring or tree)

    cleanup()


def reduce_scatter(rank: int, world_size: int, num_elements: int):
    setup(rank, world_size)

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
    print(f"[reduce_scatter] Rank {rank}: reduce_scatter(world_size={world_size}, num_elements={num_elements}) took {render_duration(duration)}", flush=True)

    # Measure the effective bandwidth
    dist.barrier()
    data_bytes = input.element_size() * input.numel()  # How much data in the input
    sent_bytes = data_bytes * (world_size - 1)  # How much needs to be sent (no 2x here)
    total_duration = world_size * duration  # Total time for transmission
    bandwidth = sent_bytes / total_duration
    print(f"[reduce_scatter] Rank {rank}: reduce_scatter measured bandwidth = {round(bandwidth / 1024**3)} GB/s", flush=True)

    # Notes:
    # - all-reduce = reduce-scatter + all-gather
    # - all-reduce moves 2x the data in 2x the time compared to reduce-scatter (for same input size), so similar bandwidth

    cleanup()
```

### 基准测试要点与 Modal 实测数据

1. **计时纪律**：必须先执行一次 Warmup（触发 NCCL 通信器初始化、显存池分配与链路建连），并且计时前后均须同时调用 `torch.cuda.synchronize()`（等待异步 CUDA Kernel 完成）与 `dist.barrier()`（等待所有 Rank 齐步）。
2. **有效总线带宽公式（Bus Bandwidth）**：
   - 对于 `All-reduce`（每卡输入大小 $S$ 字节，$P = \text{world\_size}$）：Ring 算法共分两阶段共 $2(P-1)$ 步，集群总传输字节数为 $2(P-1)S$，总耗时资源量为 $P \cdot \Delta t$，因此有效单卡链路带宽为：
     $$
     \text{BW}_{\text{bus, AllReduce}} = \frac{2(P-1)}{P} \cdot \frac{S}{\Delta t}
     $$
     当 $P$ 较大时，$\frac{P-1}{P} \to 1$，有效带宽近似为 $2S / \Delta t$，且与具体 `world_size` 及物理拓扑（Ring 或 Tree）基本无关。
   - 对于 `Reduce-scatter`：只需一阶段 $P-1$ 步，没有 $2\times$ 因子：$\text{BW}_{\text{bus, RS}} = \frac{P-1}{P} \cdot \frac{S_{\text{input}}}{\Delta t}$。在同等输入张量大小下，`All-reduce` 搬运 $2\times$ 数据耗时约为 `Reduce-scatter` 的 $2\times$，两者测得的硬件有效带宽处于同一量级。
3. **Modal 4 卡实测输出（`lecture_07_stdout.txt` 第 48–63 行）**：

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

注意上述输出中 `reduce_scatter` 的输入形状为 `(4, 100M)`（每卡 `1600 MiB` 输入，比 `all_reduce` 的 `400 MiB` 大 $4\times$），因此每卡发送量为 $1600 \times \frac{3}{4} = 1200\text{ MiB}$（恰好是 `all_reduce` 的 $400 \times 2 \times \frac{3}{4} = 600\text{ MiB}$ 的 $2\times$），耗时 $2.39\text{ ms}$ 也接近 `all_reduce`（$1.38\text{ ms}$）的 $2\times$，大包下总线带宽进一步饱和至 `490 GB/s`。

---

## 第二部分：数据并行（DDP）与工程加速

在了解了基础原语与硬件通道后，我们在深层 MLP 上构建分布式训练系统。

![数据并行（Data Parallelism）沿 Batch 维度切分示意](/assets/images/data-parallelism.png)

### 极简数据并行（Data Parallelism）实现

**切分策略**：沿 Batch 维度切分数据，每个 Rank 获取全量 Batch 的一个切片（实际生产中每个 Rank 应仅从磁盘加载属于自己的那份数据切片），同时每个 Rank **完整复制**全部模型参数与优化器状态。

```python
def data_parallelism():
    data = generate_sample_data()
    spawn(data_parallelism_main, world_size=4, data=data, num_layers=4, num_steps=1)


def generate_sample_data():
    batch_size = 128
    num_dim = 1024
    data = torch.randn(batch_size, num_dim)
    return data


def data_parallelism_main(rank: int, world_size: int, data: tensor, num_layers: int, num_steps: int):
    setup(rank, world_size)

    # Get the slice of data for this rank (in practice, each rank should load only its own data)
    # --- B0 ---
    # --- B1 ---
    # --- B2 ---
    # --- B3 ---
    batch_size = data.size(0)
    num_dim = data.size(1)
    local_batch_size = int_divide(batch_size, world_size)
    start_index = rank * local_batch_size
    end_index = start_index + local_batch_size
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

        print(f"[data_parallelism] Rank {rank}: step = {step}, loss = {loss.item()}, params = {[summarize_tensor(params[layer]) for layer in range(num_layers)]}", flush=True)

    cleanup()
```

**关键现象验证**（Modal 实测输出）：
- 由于各 Rank 计算基于各自独立的本地数据切片，**每个 Rank 的 `loss` 各不相同**（例如 `0.0115`、`0.0121`、`0.0120`、`0.0128`）；
- 反向传播后通过 `dist.all_reduce(..., op=dist.ReduceOp.AVG)` 对梯度求全局平均，各 Rank 拿到完全一致的梯度；
- 只要初始权重与优化器状态一致，执行 `optimizer.step()` 后，**所有 Ranks 上的模型参数始终保持完全一致**：

```text
[data_parallelism] Rank 2: step = 0, loss = 0.011991873383522034, params = ['1024x1024[-0.0299...]', '1024x1024[-0.0299...]', '1024x1024[-0.0279...]', '1024x1024[-0.0299...]']
[data_parallelism] Rank 0: step = 0, loss = 0.01151061337441206, params = ['1024x1024[-0.0299...]', '1024x1024[-0.0299...]', '1024x1024[-0.0279...]', '1024x1024[-0.0299...]']
[data_parallelism] Rank 3: step = 0, loss = 0.012755745090544224, params = ['1024x1024[-0.0299...]', '1024x1024[-0.0299...]', '1024x1024[-0.0279...]', '1024x1024[-0.0299...]']
[data_parallelism] Rank 1: step = 0, loss = 0.012116298079490662, params = ['1024x1024[-0.0299...]', '1024x1024[-0.0299...]', '1024x1024[-0.0279...]', '1024x1024[-0.0299...]']
```

### 生产级 DDP 优化：梯度展平、计算通信重叠与梯度分桶（Gradient Bucketing）

极简版 `data_parallelism_main` 在真实大模型训练中存在两个严重的性能缺陷：

1. **高通信延迟开销 $O(L \cdot \alpha)$**：针对每个参数张量 `param.grad` 单独发起一次 `dist.all_reduce`，一个拥有 $L$ 个参数张量的模型会触发 $L$ 次独立的 NCCL 启动与网络往返延迟 $\alpha$，对偏置项、LayerNorm/RMSNorm 向量等小张量极其低效。
2. **零计算-通信重叠（Zero Overlap）**：必须等待整张计算图的 `loss.backward()` 完全结束后才开始梯度同步，在通信期间 Tensor Core 完全闲置。

工程演进通过以下三步彻底解决上述瓶颈（这也是 PyTorch 官方 `DistributedDataParallel` 与本课程 Assignment 2 的核心设计）：

| 演进阶段 | 实现机制 | 延迟次数 | 计算-通信重叠 | 遗留缺陷 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Naïve DDP** | 反向结束后逐张量同步 `all_reduce(p.grad)` | $L$ 次 | 无 | $L \cdot \alpha$ 延迟 + 通信串行暴露 |
| **2. Flat DDP** | `_flatten_dense_tensors` 拼成单张大张量后 1 次 `all_reduce` | $1$ 次 | 无 | 整个反向传播结束后才启动通信，尾端长延迟仍暴露 |
| **3. Per-Tensor Async** | `register_post_accumulate_grad_hook` 在每层梯度就绪时发 `async_op=True` | $L$ 次 | 有 | 恢复 $L$ 次小包启动延迟，小张量无法吃满总线带宽 |
| **4. 梯度分桶（Bucketing）** | 按反向触发逆序将参数打包进固定容量（如 `bucket_size_mb=25`）的连续桶，整桶就绪即触发异步 `all_reduce` | $K = \lceil M / B \rceil$ 次（$K \ll L$） | **有（高度重叠）** | 仅剩最后一个桶（靠近输入层）的尾端通信可能微弱暴露 |

**梯度分桶的工作流**：
- 在初始化阶段，按模型参数注册的**逆序**（对应反向传播中梯度产出的顺序：从深层 `Layer N` 到浅层 `Layer 1` 与 `Embedding`），将参数分配进若干个容量上限为 `bucket_size_mb` 的连续显存缓冲区（Buckets）。
- 当某个 Bucket 内**最后一个参数的梯度**通过 `post_accumulate_grad_hook` 写入完成时，立即在独立的 NCCL CUDA Stream 上对该 Bucket 发起一次异步 `dist.all_reduce(bucket_tensor, async_op=True)`。
- 此时计算流（Default Compute Stream）无需等待，继续计算更浅层参数的反向梯度——第 $k$ 个桶的网络传输完全隐藏在后续层（第 $k+1$ 个桶对应层）的反向矩阵乘算子之中。
- 所有层反向完成后，调用 `handle.wait()` 等待少数尚未结束的异步桶（通常只有最后一个桶）同步完毕，并写回各参数 `.grad`（或直接让 `.grad` 指向桶内切片避免二次拷贝）。

---

## ZeRO Stage 1 / 2 / 3（FSDP）：零冗余显存切分

标准 DDP 虽然通过分担 Batch 提升了吞吐，但**每张 GPU 仍然必须保存完整的模型参数、梯度和优化器状态副本**。正如 `lecture_07.py` 中所述，利用 `All-reduce = Reduce-scatter + All-gather` 的分解灵活性，**ZeRO（Zero Redundancy Optimizer）** 与 **FSDP（Fully Sharded Data Parallel）** 消除了跨卡之间的显存冗余。

### 混合精度 AdamW 静态显存账本（$16\Psi$ 字节）

设模型总参数量为 $\Psi$，在现代 BF16 混合精度 + AdamW 训练中，静态显存（不包含激活值）每参数固定占用 **$16\text{ Bytes}$**：

- **BF16 模型权重（Parameters, $W$）**：$2\Psi$ 字节
- **BF16 梯度（Gradients, $\nabla W$）**：$2\Psi$ 字节
- **FP32 主权重（Master Weights）**：$4\Psi$ 字节
- **FP32 优化器一阶动量（$m$）与二阶动量（$v$）**：$4\Psi + 4\Psi = 8\Psi$ 字节

合计单卡静态显存为 $2\Psi + 2\Psi + 12\Psi = 16\Psi$ 字节（例如 7B 模型即 $112\text{ GB}$，已超过单张 80GB H100 容量）。

### ZeRO-1 / ZeRO-2 / ZeRO-3（FSDP）切分机制与通信代价对比

设数据并行度（Data Parallel Degree）为 $N_d$（即 `world_size`）：

1. **ZeRO Stage 1（仅切分优化器状态 Optimizer States，$12\Psi$）**
   - **存储策略**：每张 GPU 仍保存全量 BF16 权重（$2\Psi$）和全量 BF16 梯度（$2\Psi$），但仅负责保存和更新 $1/N_d$ 的 FP32 优化器状态（主权重 + $m$ + $v$，共 $12\Psi / N_d$）。
   - **通信过程**：反向传播后，用 **`Reduce-scatter`**（通信量 $\Psi$）替代 `All-reduce`——每张卡只汇总自己负责那 $1/N_d$ 参数的梯度；随后各卡在本地执行 AdamW 更新这 $1/N_d$ 参数；最后通过 **`All-gather`**（通信量 $\Psi$）将更新后的 BF16 权重广播聚合给所有卡。
   - **单卡显存**：$(4 + 12 / N_d)\Psi$；**总通信量**：$\Psi + \Psi = \mathbf{2\Psi}$（与 DDP 完全相同！）。

2. **ZeRO Stage 2（切分优化器状态 + 梯度，$12\Psi + 2\Psi$）**
   - **存储策略**：进一步消除全量梯度冗余。在反向传播逐层计算出梯度后，立即对该层梯度执行 **`Reduce-scatter`**（通信量 $\Psi$），非本卡负责更新的梯度分片立刻释放，因此每卡常驻梯度显存降至 $2\Psi / N_d$。参数更新后同样通过 **`All-gather`**（通信量 $\Psi$）收集更新后的 BF16 权重。
   - **单卡显存**：$(2 + 14 / N_d)\Psi$；**总通信量**：$\Psi + \Psi = \mathbf{2\Psi}$（仍然与 DDP 相同！）。

3. **ZeRO Stage 3 / FSDP（切分优化器状态 + 梯度 + 模型参数，全切分 $16\Psi$）**
   - **存储策略**：任何时刻每张卡只常驻属于自己的 $1/N_d$ 模型参数、梯度与优化器状态，静态显存实现完整的线性压缩 **$16\Psi / N_d$**。
   - **通信过程（按层/按单元流式聚合与释放）**：
     - **前向传播**：计算第 $l$ 层前，通过 **`All-gather`**（累计全模型通信量 $\Psi$）从所有卡收集该层完整 BF16 权重；算完第 $l$ 层激活值后**立即释放**非本卡权重分片。
     - **反向传播**：反向计算第 $l$ 层前，必须**再次 `All-gather`** 该层完整 BF16 权重（累计通信量 $\Psi$）以计算激活梯度与权重梯度，算完后立即释放非本卡权重；接着对权重梯度执行 **`Reduce-scatter`**（累计通信量 $\Psi$）并释放非本卡梯度分片。
   - **单卡显存**：$16\Psi / N_d$（另加当前正在计算的单层未切分临时权重峰值）；**总通信量**：$\Psi + \Psi + \Psi = \mathbf{3\Psi}$（是 DDP / ZeRO-1 / ZeRO-2 的 **$1.5\times$**）。

| 策略 | 切分对象 | 每卡静态显存 | 7B 模型 ($N_d=8$) | 70B 模型 ($N_d=64$) | 核心通信原语 | 每步通信量 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DDP** | 无（仅切分 Batch） | $16\Psi$ | $112.0\text{ GB}$ | $1120.0\text{ GB}$ | `AllReduce` ($\nabla W$) | $2\Psi$ |
| **ZeRO-1** | 优化器状态 ($12\Psi$) | $(4 + \frac{12}{N_d})\Psi$ | $38.5\text{ GB}$ | $293.1\text{ GB}$ | `ReduceScatter` ($\nabla W$) + `AllGather` ($W$) | $2\Psi$ |
| **ZeRO-2** | 优化器 + 梯度 ($14\Psi$) | $(2 + \frac{14}{N_d})\Psi$ | $26.3\text{ GB}$ | $155.3\text{ GB}$ | `ReduceScatter` ($\nabla W$) + `AllGather` ($W$) | $2\Psi$ |
| **ZeRO-3 / FSDP** | 优化器 + 梯度 + 参数 ($16\Psi$) | $\frac{16}{N_d}\Psi$ | **$14.0\text{ GB}$** | **$17.5\text{ GB}$** | `AllGather` ($W$ fwd) + `AllGather` ($W$ bwd) + `ReduceScatter` ($\nabla W$) | **$3\Psi$** |

> 工程上，FSDP 通过前向预取（`forward_prefetch`）与反向预取（`backward_prefetch`）将第 $l+1$（或 $l-1$）层的 `All-gather` 与当前层的 Tensor Core 计算重叠，把额外 $1\Psi$ 通信代价隐藏在计算流水中。

---

## 延伸预览：张量并行（TP）与流水线并行（PP）极简实现

当单靠数据并行（包含 FSDP）仍不足以解决激活值显存爆炸或超大规模 Batch 边际收益递减时，就需要沿模型本身的宽度与深度切分（将在 Lecture 8 深入展开）。`lecture_07.py` 给出了两者在深层 MLP 上的极简前向原型。

### 张量并行（Tensor Parallelism）——沿宽度维度切分

![张量并行（Tensor Parallelism）沿宽度维度切分示意](/assets/images/tensor-parallelism.png)

**切分策略**：所有 Ranks 接收相同的数据 `data`，但每个 Rank 仅持有每一层权重矩阵在输出特征维度上的 $1/\text{world\_size}$ 切片（`num_dim x local_num_dim`），前向计算产生局部激活后通过 `dist.all_gather` 拼回完整特征维度（反向传播留作课后练习）。

```python
def tensor_parallelism():
    data = generate_sample_data()
    spawn(tensor_parallelism_main, world_size=4, data=data, num_layers=4)


def tensor_parallelism_main(rank: int, world_size: int, data: tensor, num_layers: int):
    setup(rank, world_size)

    data = data.to(cuda_if_available(rank))  # All ranks get the data (batch_size x num_dim)
    batch_size = data.size(0)
    num_dim = data.size(1)
    local_num_dim = int_divide(num_dim, world_size)  # Shard `num_dim`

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

    print(f"[tensor_parallelism] Rank {rank}: forward pass produced activations {summarize_tensor(x)}", flush=True)

    # Backward pass: homework exercise
    cleanup()
```

Modal 实测输出（4 个 Rank 最终都聚合出完全相同的最终激活值 `128x1024[4.0669...]`）：

```text
[tensor_parallelism] Rank 0: forward pass produced activations 128x1024[4.0669...]
[tensor_parallelism] Rank 1: forward pass produced activations 128x1024[4.0669...]
[tensor_parallelism] Rank 2: forward pass produced activations 128x1024[4.0669...]
[tensor_parallelism] Rank 3: forward pass produced activations 128x1024[4.0669...]
```

### 流水线并行（Pipeline Parallelism）——沿深度维度切分

![流水线并行（Pipeline Parallelism）沿深度维度切分示意](/assets/images/pipeline-parallelism.png)

**切分策略**：每个 Rank 仅持有连续的若干网络层（`local_num_layers = num_layers / world_size`），并通过将 Batch 切分为多个微批次（`num_micro_batches`）以及点对点原语 `dist.send` / `dist.recv` 逐阶段传递激活张量，从而降低流水线气泡（Pipeline Bubble）（注：极简代码未包含异步调度以彻底消除气泡，反向传播留作课后练习）。

```python
def pipeline_parallelism():
    data = generate_sample_data()
    spawn(pipeline_parallelism_main, world_size=2, data=data, num_layers=4, num_micro_batches=4)


def pipeline_parallelism_main(rank: int, world_size: int, data: tensor, num_layers: int, num_micro_batches: int):
    setup(rank, world_size)

    # Use all the data
    data = data.to(cuda_if_available(rank))
    batch_size = data.size(0)
    num_dim = data.size(1)

    # Split up layers
    local_num_layers = int_divide(num_layers, world_size)

    # Each rank gets a subset of layers
    local_params = [get_init_params(num_dim, num_dim, rank) for layer in range(local_num_layers)]

    # Forward pass
    # Break up into micro batches to minimize the bubble
    micro_batch_size = int_divide(batch_size, num_micro_batches)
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
            print(f"[pipeline_parallelism] Rank {rank}: sending {summarize_tensor(x)} to rank {rank + 1}", flush=True)
            dist.send(tensor=x, dst=rank + 1)

    # Not handled: overlapping communication/computation to eliminate pipeline bubbles
    # Backward pass: homework exercise
    cleanup()
```

Modal 实测输出（2 个 Rank，4 个 Micro-batch，每个形状为 `32x1024`）：

```text
[pipeline_parallelism] Rank 0: sending 32x1024[0.2459...] to rank 1
[pipeline_parallelism] Rank 0: sending 32x1024[0.1663...] to rank 1
[pipeline_parallelism] Rank 0: sending 32x1024[0.7809...] to rank 1
[pipeline_parallelism] Rank 0: sending 32x1024[-0.1654...] to rank 1
```

---

## 本讲核心总结与工程视野

1. **多维度切分谱系**：数据并行（切分 Batch）、张量/专家并行（切分 Width）、流水线并行（切分 Depth）、序列并行（切分 Sequence Length）。
2. **数据并行家族**：DDP 依赖 `All-reduce`（配合梯度分桶隐藏通信）；FSDP / ZeRO 通过拆分为 `Reduce-scatter + All-gather` 消除参数、梯度与优化器状态的跨卡显存冗余。
3. **硬件与通信约束匹配**：张量并行（TP）在每层前反向同步激活值，必须依赖极高速互联（如节点内 **NVLink**）；流水线并行（PP）仅在切分边界传少量点对点激活，可容忍较慢互联（如跨节点 **InfiniBand / Ethernet**），但需精心调度（如 1F1B）压低流水线气泡。
4. **核心三角权衡**：面对显存与带宽墙，系统工程师永远只有三种选择——**重计算（Re-compute）**、**显存驻留（Memory）**，或**存储在另一张 GPU 显存中并通过网络通信（Communicate）**。
5. **框架抽象对比**：在 Jax / TPU 生态（如 Stanford CRFM 的 `Levanter`）中，开发者只需声明模型定义与切分策略（Sharding Strategy），XLA 编译器会自动插入所有底层集合通信；而本讲基于 PyTorch 从最底层原语手写实现，旨在彻底揭开分布式训练系统的黑盒。即使硬件互联仍在持续进化，只要人类对更大模型的追求不止，这种多级分层架构就将长期存在。
