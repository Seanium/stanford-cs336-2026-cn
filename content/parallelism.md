---
title: L7–L8：集合通信与分布式并行训练（DDP/ZeRO/TP/PP）
---

当单张 GPU 的算力与 HBM 显存无法满足前沿大语言模型的训练需求时，训练系统必须从**单卡微架构优化**（L5–L6）跨越到**多卡、多节点分布式并行**（L7–L8）。这两讲由 Percy Liang（Lecture 7：集合通信原语、硬件互联、PyTorch 分布式实战）与 Tatsunori Hashimoto（Lecture 8：多维并行理论、显存与通信精确核算、前沿集群拓扑）联合讲授，核心主线高度统一：**在所有层级上，算术逻辑单元（ALU）都远离数据；单卡阶段靠算子融合（Fusion）与分块（Tiling）减少 HBM 访存，多卡阶段靠复制（Replication）、分片（Sharding）与通信-计算重叠（Overlap）绕开网络带宽瓶颈。**

启动多 GPU 并行训练的根本动机只有两个：
1. **显存墙（Memory Wall）**：模型参数、梯度、优化器状态与中间激活值之和远超单卡 HBM 容量（如 80 GB H100/A100 或 192 GB B200）。
2. **算力墙（Compute Wall）**：利用数百至数万张 GPU 聚合 FLOPs，将长达数年的单卡训练压缩至数周。

---

## 一、分布式硬件互联层级与网络拓扑

分布式并行的设计完全受制于底层硬件的带宽层级与通信延迟。从芯片内部到跨机架集群，数据搬运带宽逐级下降数个数量级：

1. **单卡片上内存（L1 Cache / Shared Memory / SRAM）**：最高带宽（数十 TB/s），容量极小（每 SM 数百 KB）。
2. **单卡全局显存（HBM）**：如 NVIDIA B200 HBM3e 达 **8 TB/s**，H100 HBM3 约 3.35 TB/s。
3. **单机多卡互联（Intra-node：NVLink / NVSwitch）**：典型节点配置 8 张 GPU，通过 NVLink 接入全互联 NVSwitch。B200 的 NVLink 5.0 双向总带宽达 **1.8 TB/s**（仍低于 HBM 的 8 TB/s）；传统消费级/早期服务器依赖 PCIe 总线（PCIe 7.0 x16 约 242 GB/s，远低于 NVLink）。新一代机柜级域（如 **GB200 / GB300 NVL72**）将 8 卡/托盘 × 9 托盘整合为 **72 张 GPU 的单一 NVLink 域**，大幅扩展了高速全互联边界。
4. **跨机多节点互联（Inter-node：InfiniBand / RoCE / Ethernet）**：一个 Pod 通常包含约 256 个节点，节点间经 PCIe → HCA（Host Channel Adapter / InfiniBand NIC）→ InfiniBand 交换机互联，单链路带宽约 **50 GB/s（0.05 TB/s，即 400 Gbps）**；跨 Pod 数据中心级网络则常退化为标准以太网（传统家用以太网仅 ~200 MB/s）。

![现代 GPU 节点与多机集群互联架构：片内 HBM、机内 NVLink/NVSwitch 与机间 InfiniBand 网络层级](/assets/images/gpu-node-overview.png)

### 绕开 CPU：RDMA、InfiniBand 与 RoCE

传统标准以太网（TCP/IP）在跨机传输 GPU 张量时存在严重路径开销：数据必须先从 GPU 拷贝至主机内存的内核 Socket 缓冲区，由 CPU 构造 TCP 数据包并拷贝至网卡（NIC）环形缓冲区，接收端再逆向走一遍内核协议栈。

- **RDMA（Remote Direct Memory Access，远程直接内存访问）**：允许一台机器上的 GPU 直接读写另一台机器的 GPU 显存（GPUDirect RDMA），全程**完全绕开 CPU 与操作系统内核**。
- **InfiniBand（IB）**：原生支持 RDMA，延迟极低、无损转发，是绝大多数超算与大模型集群的标配。
- **RoCE（RDMA over Converged Ethernet）**：在以太网物理基础设施上实现 RDMA 语义，硬件成本低于 InfiniBand（虽然在拥塞控制与尾延迟上略逊于 IB），被 Meta（如 Llama 3 集群）大规模采用。

### GPU 交换网络 vs TPU 环形网格（Toroidal Mesh）

Lecture 8 对比了 GPU 与 TPU 在集群互联哲学上的根本分歧：

| 对比维度 | GPU 集群（NVSwitch + Fat-Tree IB/RoCE） | 传统 TPU Pod（2D / 3D Toroidal Mesh） |
| --- | --- | --- |
| **物理拓扑** | 全互联交换域（NVSwitch 8–72 卡）+ 多级树形交换机（支持 256 卡以上全对全通信） | 芯片间直连构成 2D/3D 环形网格（Torus），无需昂贵的高端口数光交换机 |
| **核心优势** | 擅长**非结构化、动态通信**（如 MoE 专家并行的 `All-to-All` 路由） | 建造成本低、扩展性强，对规则的近邻通信（如张量并行、环状 AllReduce）极快 |
| **最新演进** | 机柜级超节点（GB200 NVL72、Huawei CloudMatrix 384）持续扩大全互联域 | 新一代 TPU（如 TPU8i / TPU8t Virgo）也开始引入更接近树形/交换式的网络以更好支持 MoE |

由于物理引脚密度、功耗、光模块成本与铜缆传输距离的限制，我们无法将整个数据中心所有 GPU 放入同一个 NVLink 全互联域中；因此，**把高通信密度的并行维度放在机内高速域，把低通信密度的并行维度放在机间网络**，是分布式训练的铁律。

### NCCL：集合通信的执行引擎

**NVIDIA Collective Communication Library（NCCL）** 负责将高层集合通信原语编译为底层 GPU 间的数据包收发操作：
- **自动拓扑探测**：识别节点数、PCIe/NVLink 拓扑与交换机结构；
- **路径与算法优化**：根据消息大小与拓扑自动选择 Ring（环状）或 Tree（树状）算法；
- **Kernel 调度**：直接在 GPU 上启动通信 Kernel 执行发送、接收与规约运算。

---

## 二、集合通信原语与 `torch.distributed` 实战

### 核心术语与八大集合原语

在分布式编程模型（源自 1980 年代并行计算标准 MPI）中，设备集合由两个基本参数界定：
- **World Size（$W$）**：参与通信的总设备（进程）数量（如 4）。
- **Rank（$r \in \{0, 1, \dots, W-1\}$）**：当前设备/进程的唯一编号。

![分布式进程组中的 Rank 编号与 World Size 概念示意](/assets/images/ranks.png)

相比手动编写点对点（Point-to-Point，`send`/`recv`）通信，**集合通信（Collective Operations）** 在全局层面声明通信模式，使底层库（NCCL）能够充分利用全双工链路与硬件拓扑。命名规律非常直观：**Reduce** 表示执行可结合、可交换的规约运算（Sum/Avg/Min/Max）；**Scatter** 与 **Gather** 互为逆操作；前缀 **All-** 表示所有 Rank 均获得最终输出。

以下以 `world_size = 4` 为例展示全部 8 种原语的数据变换：

| 原语名称 | 通信模式 | 输入示例（Rank 0..3） | 输出示例（Rank 0..3） | 典型训练场景 |
| --- | --- | --- | --- | --- |
| **Broadcast** | Rank 0 复制广播到全体 | R0: `[0,1,2,3]` | 全部: `[0,1,2,3]` | 训练初始化时将 Rank 0 权重/检查点同步给全体 |
| **Scatter** | Rank 0 按块切分发送给各 Rank | R0: `[0,1,2,3]` | R0:`[0]`, R1:`[1]`, R2:`[2]`, R3:`[3]` | 理解 ReduceScatter 的基础原语 |
| **Gather** | 收集各 Rank 数据到 Rank 0 | R0:`[0]` .. R3:`[3]` | R0: `[0,1,2,3]` | 理解 AllGather 的基础原语 |
| **Reduce** | 对各 Rank 数据规约并存至 Rank 0 | R0:`[0]` .. R3:`[3]` | R0: `[6]`（求和） | 理解 AllReduce 的基础原语 |
| **AllGather** | 收集所有分片，**每个 Rank** 得到完整拼接结果 | R0:`[0]` .. R3:`[3]` | 全部: `[0,1,2,3]` | ZeRO/FSDP 前向收集完整权重；TP 拼接激活 |
| **ReduceScatter** | 按维度规约后将各分片分散存储到对应 Rank | R0:`[0,1,2,3]` .. R3:`[3,4,5,6]` | R0:`[6]`, R1:`[10]`, R2:`[14]`, R3:`[18]` | ZeRO/FSDP 反向求和梯度并直接分片存储 |
| **AllReduce** | 等价于 `ReduceScatter + AllGather` | R0:`[0,1,2,3]` .. R3:`[3,4,5,6]` | 全部: `[6,10,14,18]` | DDP 梯度平均；TP 行并行输出规约 |
| **AllToAll** | 每个 Rank 向每个 Rank 发送指定分片（均衡时即矩阵转置） | R0:`[0..3]`, R1:`[4..7]`, R2:`[8..11]`, R3:`[12..15]` | R0:`[0,4,8,12]`, R1:`[1,5,9,13]`, R2:`[2,6,10,14]`, R3:`[3,7,11,15]` | MoE 专家并行（EP）Token 路由分发与回收 |

> **关键恒等式**：在带宽受限（Bandwidth-bound，消息较大）区间内，Ring 算法执行一次 **AllReduce** 的通信量恰好等于一次 **ReduceScatter** 加上一次 **AllGather**，且达到理论带宽下界。将 AllReduce 拆解为这两个半步，正是 ZeRO 与 FSDP 能够在几乎不增加通信量的前提下消除显存冗余的数学根基。

### `torch.distributed` 核心代码演练

Lecture 7 通过 `torch.multiprocessing.spawn` 启动多个独立进程，在每个进程内使用 `nccl`（GPU）或 `gloo`（CPU）初始化进程组，并验证 `AllReduce == ReduceScatter + AllGather`：

```python
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def setup(rank: int, world_size: int):
    # Rank 0 充当协调节点（仅用于握手建链，真实张量数据通过 NCCL 直传）
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "15623"
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend, rank=rank, world_size=world_size)

def collective_demo(rank: int, world_size: int):
    setup(rank, world_size)
    device = torch.device(f"cuda:{rank}") if torch.cuda.is_available() else torch.device("cpu")

    # 1. All-Reduce：原地求和，所有 Rank 得到相同结果 [6., 10., 14., 18.]
    dist.barrier()
    data = torch.tensor([0., 1., 2., 3.], device=device) + rank
    dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)

    # 2. Reduce-Scatter：按分片求和并分散存储，Rank r 得到 [6 + 4r]
    dist.barrier()
    rs_in = torch.arange(world_size, dtype=torch.float32, device=device) + rank
    rs_out = torch.empty(1, device=device)
    dist.reduce_scatter_tensor(output=rs_out, input=rs_in, op=dist.ReduceOp.SUM, async_op=False)

    # 3. All-Gather：将各 Rank 的 1 元素分片拼回完整张量 [6., 10., 14., 18.]
    dist.barrier()
    ag_out = torch.empty(world_size, device=device)
    dist.all_gather_into_tensor(output_tensor=ag_out, input_tensor=rs_out, async_op=False)

    assert torch.allclose(data, ag_out)
    dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(collective_demo, args=(4,), nprocs=4, join=True)
```

### NCCL 集合通信带宽基准测试与实测数据

如何准确度量一次集合通信的有效总线带宽（Bus Bandwidth）？Lecture 7 给出了与 `nccl-tests` 一致的基准测试脚本与换算公式：

```python
import time
import torch
import torch.distributed as dist

def benchmark_all_reduce(rank: int, world_size: int, num_elements: int):
    setup(rank, world_size)
    device = torch.device(f"cuda:{rank}")
    data = torch.randn(num_elements, device=device)  # FP32: 4 bytes/elem

    # Warmup（触发 NCCL 建环与缓冲区初始化）
    dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)
    torch.cuda.synchronize()
    dist.barrier()

    start_time = time.time()
    dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)
    torch.cuda.synchronize()   # 等待本卡 CUDA kernel 完成
    dist.barrier()             # 等待所有 Rank 完成
    duration = time.time() - start_time

    size_bytes = data.element_size() * data.numel()
    # Ring AllReduce: 每步收发 1/W 数据，ReduceScatter (W-1) 步 + AllGather (W-1) 步
    # 总计每卡传输 2 * (W - 1) / W * size_bytes
    bus_bw = (size_bytes * 2 * (world_size - 1)) / (world_size * duration)
    print(f"Rank {rank}: duration={duration*1e3:.2f}ms, bus_bw={bus_bw / 1024**3:.0f} GB/s")
    dist.destroy_process_group()
```

对于 `reduce_scatter_tensor`（输入形状 `(world_size, num_elements)`，输入总字节数为 `data_bytes`），仅需执行 ReduceScatter 半步，因此每卡传输字节数为 $\frac{W-1}{W} \cdot \text{data\_bytes}$（比同输入规模的 AllReduce 少 $2\times$ 因子）：

```python
bus_bw_rs = (data_bytes * (world_size - 1)) / (world_size * duration)
```

在 Lecture 7 的 Modal 4-GPU NVLink 实测（CUDA 13.2，`world_size=4`，`num_elements=100 * 1024**2 = 104,857,600`）中，记录到以下真实性能指标：

| 测试原语 | 单卡输入张量规模 | 实测耗时（4 Rank 区间） | 实测有效总线带宽（Bus BW） | 说明 |
| --- | --- | --- | --- | --- |
| `all_reduce` | $100\text{ Mi} \times 4\text{ B} = 400\text{ MiB}$ | `1.38 ms – 1.60 ms` | **366 – 426 GB/s** | 带宽独立于 `world_size` 与 Ring/Tree 拓扑 |
| `reduce_scatter` | $4 \times 100\text{ Mi} \times 4\text{ B} = 1.6\text{ GiB}$ | `2.39 ms – 2.61 ms` | **450 – 490 GB/s** | 单次半步传输更大张量，更充分饱和 NVLink 带宽 |

> **关键基准测试规范**：在测量任何异步 GPU 通信前必须进行 Warmup，且计时区间结束前必须先调用 `torch.cuda.synchronize()` 再调用 `dist.barrier()`；否则 CPU 仅测得 Kernel 入队时间（微秒级），而非真实通信耗时。

---

## 三、数据并行（DDP）与工程演进

### 朴素数据并行（Naïve DDP）

数据并行（Data Parallelism, DP）沿 **Batch 维度**切分数据：给定全局批次 $B$，将 $B/N_d$ 个互不相交的样本分给每个 Rank；每个 Rank 持有**完整的模型参数与优化器状态副本**，独立执行前向与反向计算，再通过 `AllReduce` 对梯度求平均，最后各自执行相同的优化器更新步。由于初始参数相同且每步接收的全局平均梯度完全一致，所有 Rank 的模型参数始终保持同步。

![数据并行（Data Parallelism）：按 Batch 维度切分输入，每卡保留完整权重副本并同步梯度](/assets/images/data-parallelism.png)

Lecture 7 使用 4 层 $1024 \times 1024$ 深度 MLP（Transformer 计算瓶颈的代表模块）演示了最简 DDP 训练循环：

```python
def data_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int, num_steps: int):
    setup(rank, world_size)
    device = torch.device(f"cuda:{rank}")
    local_bs = data.size(0) // world_size
    x_local = data[rank * local_bs : (rank + 1) * local_bs].to(device)

    # 所有 Rank 使用相同随机种子（或 Rank 0 broadcast）初始化相同权重
    torch.manual_seed(0)
    params = [
        torch.nn.Parameter(torch.randn(1024, 1024, device=device) / (1024 ** 0.5))
        for _ in range(num_layers)
    ]
    optimizer = torch.optim.AdamW(params, lr=1e-3)

    for step in range(num_steps):
        optimizer.zero_grad()
        h = x_local
        for w in params:
            h = torch.nn.functional.gelu(h @ w)
        loss = h.square().mean()
        loss.backward()

        # 与单卡训练唯一的区别：跨卡平均所有参数梯度
        for w in params:
            dist.all_reduce(tensor=w.grad, op=dist.ReduceOp.AVG, async_op=False)

        optimizer.step()
```

运行 4 卡实测可以观察到：各 Rank 在本卡微批次上的局部 Loss 互不相同（`0.0115`、`0.0121`、`0.0120`、`0.0128`），但经过 `AllReduce(AVG)` 与 `optimizer.step()` 后，4 张卡的 4 层参数值保持完全一致（首位元素均为 `-0.0299`、`-0.0299`、`-0.0279`、`-0.0299`）。

### 从 Naïve DDP 到工业级 Bucketed Overlapped DDP

上述朴素实现（也是 CS336 Assignment 2 的起点）存在两个严重性能瓶颈：
1. **逐参数发起通信调用（Kernel Launch & Latency Overhead）**：现代 LLM 有数百至数千个参数张量，为每个张量单独调用 `dist.all_reduce` 会产生大量小包传输与固定通信延迟（$\alpha$-term 开销）。
2. **通信完全暴露在关键路径上（无 Overlap）**：必须等待整张计算图反向传播彻底结束后才开始传输梯度，GPU 算力在通信期间完全空转。

工业级 PyTorch `DistributedDataParallel`（以及 CS336 Assignment 2 第 5 节的进阶路线）通过三步演进解决上述问题：

1. **梯度展平批处理（Flat Gradient Batching）**：使用 `torch._utils._flatten_dense_tensors` 将所有参数梯度拼接为单个连续大张量，仅发起一次 `all_reduce`，再通过 `_unflatten_dense_tensors` 写回。这彻底消除了小包启动延迟，但通信仍未与反向计算重叠。
2. **单参数异步通信重叠（Individual Parameter Overlap）**：利用反向传播**从输出层向输入层逐层生成梯度**的特性，为每个参数注册 `param.register_post_accumulate_grad_hook(hook)`。每当某层梯度就绪，钩子立即调用 `handle = dist.all_reduce(param.grad, async_op=True)` 将通信异步提交到独立 NCCL CUDA Stream，同时主计算流继续计算更浅层的反向传播；仅在 `optimizer.step()` 前调用 `finish_gradient_synchronization()` 等待所有 `handle.wait()` 完成并除以 `world_size`。
3. **分桶异步重叠（Bucketed Overlapped DDP）**：兼得“大消息高带宽”与“计算通信重叠”的最终形态。将参数按**反向传播就绪顺序（即模型定义逆序）**打包进固定容量（如 25 MB）的连续梯度桶（Gradient Buckets）；每当一个桶内所有参数的梯度都就绪时，对该桶的连续缓冲区发起一次异步 `all_reduce(..., async_op=True)`。这样既把数百次通信合并为十余次高带宽大包传输，又使前面桶的通信几乎完全隐藏在后面层的反向矩阵乘法之下。

```python
class OverlapBucketedDDP(torch.nn.Module):
    """分桶异步重叠 DDP 核心机制示意"""
    def __init__(self, module: torch.nn.Module, bucket_size_mb: float = 25.0):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
        self.handles = []

        # 1. 从 Rank 0 广播初始参数，保证全局一致
        for p in self.module.parameters():
            dist.broadcast(p.data, src=0)

        # 2. 按反向传播顺序（参数逆序）构建梯度桶，并注册 post-accumulate hook
        self._build_buckets(bucket_size_mb)

    def _on_bucket_ready(self, bucket):
        # 将桶内梯度展平为连续缓冲，发起异步 AllReduce
        flat_grad = torch._utils._flatten_dense_tensors([p.grad for p in bucket.params])
        handle = dist.all_reduce(flat_grad, op=dist.ReduceOp.SUM, async_op=True)
        self.handles.append((handle, flat_grad, bucket.params))

    def finish_gradient_synchronization(self):
        for handle, flat_grad, params in self.handles:
            handle.wait()
            flat_grad.div_(self.world_size)
            for p, synced in zip(params, torch._utils._unflatten_dense_tensors(flat_grad, [p.grad for p in params])):
                p.grad.copy_(synced)
        self.handles.clear()
```

---

## 四、ZeRO 阶段 1–3 与 FSDP：消除数据并行的显存冗余

### 为什么 Naïve DDP 的显存利用率极其糟糕？

Naïve DDP 的计算吞吐随卡数线性扩展，但**显存完全不扩展**——每张 GPU 都要保存一份完整的模型静态状态。在标准混合精度 AdamW 训练中，设模型总参数量为 $\Psi$，每参数共消耗 **16 字节**（5 份拷贝）：

| 静态显存组成 | 数据类型 | 每参数字节数 | 归属类别 |
| --- | --- | --- | --- |
| 模型权重（前/反向计算用） | FP16 / BF16 | 2 B | Parameters ($2\Psi$) |
| 梯度（反向累积用） | FP16 / BF16 | 2 B | Gradients ($2\Psi$) |
| 主权重副本（Master Weights，保证微小更新不发生精度下溢） | FP32 | 4 B | Optimizer State ($K\Psi$，$K=12$) |
| Adam 一阶矩估计 $m_t$ | FP32 | 4 B | Optimizer State |
| Adam 二阶矩估计 $v_t$ | FP32 | 4 B | Optimizer State |
| **合计（Naïve DDP 每卡）** | — | **16 B** | **$(4 + K)\Psi = 16\Psi$** |

以 70B 参数模型为例，仅静态状态就需要 $70 \times 16 = 1120\text{ GB}$ 显存，单张 80 GB GPU 连装都装不下，Naïve DDP 对此无能为力。

### ZeRO（Zero Redundancy Optimizer）三级切分演进

Rajbhandari et al.（DeepSpeed ZeRO）的核心洞察极其优雅：**既然优化器状态、梯度与权重在数据并行各卡间完全冗余，就可以将它们沿数据并行组 $N_d$ 切分，并利用 `AllReduce = ReduceScatter + AllGather` 的等价性，在不增加（或仅小幅增加）总通信量的前提下换取巨大的显存节省。**

#### 1. ZeRO Stage 1（$P_{os}$：优化器状态分片）
- **切分对象**：仅切分最昂贵的优化器状态（Master Weights + $m_t$ + $v_t$，占 $12\Psi$），每卡保留完整 BF16 权重与梯度。
- **执行流程**：
  1. 各卡在本地微批次上完成前向与反向，得到完整的局部梯度；
  2. 执行 **`ReduceScatter`** 对梯度求和，每卡仅接收并保留自己负责的那 $1/N_d$ 参数分片的全局梯度（通信量 $\Psi$ 个元素）；
  3. 每卡使用本地 $1/N_d$ 优化器状态和对应梯度分片，更新自己的 $1/N_d$ 参数；
  4. 执行 **`AllGather`** 将各卡更新后的参数分片同步回全卡（通信量 $\Psi$ 个元素）。
- **显存与通信**：静态显存从 $(4+K)\Psi$ 降至 $\left(4 + \frac{K}{N_d}\right)\Psi$；总通信量严格保持 $2\Psi$，与 Naïve DDP 完全相同！因此 **ZeRO-1 在带宽受限场景下是“免费的午餐”**，实战中几乎应默认开启。

> **工程注记（CS336 Assignment 2 简化版对比）**：在教学实现中，若在 DDP 已有 `AllReduce` 梯度之后，仅用 Sharded Optimizer 对各自参数分片更新再逐个 `broadcast`（或 `all_gather`）权重，会比标准 ZeRO-1 多出一次全量梯度同步（总通信从 $2\Psi$ 变为 $3\Psi$）；标准 ZeRO-1 必须用 `ReduceScatter` 替代 `AllReduce` 才能实现零额外通信。

#### 2. ZeRO Stage 2（$P_{os+g}$：优化器状态 + 梯度分片）
- **切分对象**：同时切分优化器状态与梯度，单卡永不实例化完整的全模型梯度向量。
- **执行流程**：反向传播逐层推进——某层梯度刚算完，立即将其 `Reduce`（或 `ReduceScatter`）发送给负责该参数分片的 Rank；一旦该层梯度不再为上游链式法则所需，**立即释放显存**。优化器更新与参数 `AllGather` 与 Stage 1 相同。
- **显存与通信**：静态显存降至 $\left(2 + \frac{2 + K}{N_d}\right)\Psi$；总通信量仍为 $2\Psi$（除极细粒度调度带来轻微延迟开销外几乎免费）。

#### 3. ZeRO Stage 3 / FSDP（$P_{os+g+p}$：全状态分片）
- **切分对象**：连同模型参数本身在内，**所有静态状态（权重、梯度、优化器状态）全部按 $1/N_d$ 分片**，PyTorch 中即 **Fully Sharded Data Parallel（FSDP）**。
- **执行流程（逐块按需拉取与释放）**：
  - **前向传播**：计算第 $l$ 层前，先对第 $l$ 层权重执行 **`AllGather`** 拼出完整权重 $\to$ 执行前向计算 $\to$ 立即释放非本卡负责的权重分片；
  - **反向传播**：反向计算第 $l$ 层前，**再次执行 `AllGather`** 获取该层完整权重 $\to$ 计算激活梯度与权重梯度 $\to$ 立即释放非本卡权重分片，并对权重梯度执行 **`ReduceScatter`** 归约到对应 Rank 的梯度分片中；
  - **优化器步**：各卡完全本地更新自己的 $1/N_d$ 权重分片（无需像 Stage 1/2 那样在更新后再做 AllGather，因为下一轮前向本就会按层 AllGather）。
- **显存与通信**：静态显存实现完美的线性缩放 $\frac{16\Psi}{N_d}$；总通信量为 2 次 AllGather + 1 次 ReduceScatter = **$3\Psi$**（仅为 DDP 的 $1.5\times$）。

### FSDP 的关键工程优化（Lecture 8 & Assignment 2）

1. **通信-计算重叠（Prefetching & Overlap）**：在计算第 $l$ 层前向时，后台通信流提前预取（Prefetch）第 $l+1$ 层的 `AllGather`；反向计算第 $l$ 层时，同时异步执行第 $l+1$ 层的梯度 `ReduceScatter` 与第 $l-1$ 层的权重 `AllGather`。只要每层算术强度足够覆盖通信耗时，这额外的 $1.5\times$ 通信量可被完全隐藏在关键路径之外。
2. **小层不分片**：像 `RMSNorm` / `LayerNorm` 这类参数极少、计算极快的层，分片通信的延迟开销远大于节省的显存，FSDP 实践中通常标记为不分片，仅对 Embedding 与所有 Linear 层（或整个 Transformer Block）做 FSDP 封装。
3. **通信前降精度**：尽管 Master Weights 必须保存在 FP32 中，但每次前/反向 `AllGather` 前应先在本地转换为 BF16/FP16 再通信，将权重通信带宽需求直接减半。

### 8× A100 80 GB 显存容量核算实战（Lecture 8 Page 28）

若采用纯 BF16 训练配合 Kahan Summation（除 FP32 主权重外，权重、梯度、一阶/二阶矩均压缩至 BF16），静态显存可从 16 B/param 压缩至 **12 B/param**（2B 权重 + 2B 梯度 + 8B 优化器状态）。在 8× A100 80 GB 节点上（仅计静态显存上限）：

| 数据并行策略 | 每参数静态显存公式（12 B/param 口径） | 8 卡下每参数字节数 | 单节点可容纳最大参数量 | 通信总量 |
| --- | --- | --- | --- | --- |
| **Naïve DDP** | $12$ | $12.00\text{ B}$ | **6.67 B** | $2\Psi$ |
| **ZeRO Stage 1** | $4 + 8/8$ | $5.00\text{ B}$ | **16.00 B** | $2\Psi$ |
| **ZeRO Stage 2** | $2 + 10/8$ | $3.25\text{ B}$ | **24.62 B** | $2\Psi$ |
| **ZeRO Stage 3 (FSDP)** | $12 / 8$ | $1.50\text{ B}$ | **53.33 B** | $3\Psi$ |

### 数据并行的两大根本局限

尽管 ZeRO-3 / FSDP 极大缓解了静态显存压力，纯数据并行依然存在两道无法绕过的边界：
1. **Batch Size 上限（Critical Batch Size）**：数据并行度严格受限于 $N_d \le B_{\text{global}}$。当全局 Batch Size 超过临界批次大小后，继续增大 Batch 会带来显著的收敛效率递减（优化步数不再随 Batch 线性减少），无法无限制通过加卡扩大 DP 规模。
2. **无法切分单样本激活显存**：即使开启 FSDP，每张卡仍需完整存放本卡微批次（即便微批次小到 $b=1$）流经所有层的**中间激活值（Activations）**；对于超宽、超深或超长上下文模型，单样本激活显存即可撑爆单卡。

因此，必须引入沿模型结构本身切分的**模型并行（Model Parallelism）**。

---

## 五、张量并行（TP）与序列并行（SP）

与 ZeRO-3 “切分参数、通信参数”不同，模型并行（TP / PP / EP）的核心范式是：**切分参数并固定在本地，在卡间通信中间激活值（Activations）。**

### 张量并行（Tensor Parallelism）：沿宽度维度切分

![张量并行（Tensor Parallelism）：将单层权重矩阵沿隐藏维度切分到多张 GPU](/assets/images/tensor-parallelism.png)

#### 1. 最简列并行原型（Lecture 7）

最直观的做法是将每层权重 $W \in \mathbb{R}^{h \times h}$ 按列切分为 $W_r \in \mathbb{R}^{h \times (h/N_{tp})}$。每张卡接收相同的输入 $X \in \mathbb{R}^{B \times h}$，计算局部输出 $Y_r = \text{GELU}(X W_r)$，随后调用 `dist.all_gather` 拼回完整的 $B \times h$ 激活送入下一层：

```python
def tensor_parallelism_naive_forward(rank: int, world_size: int, x: torch.Tensor, num_layers: int):
    batch_size, num_dim = x.shape
    local_dim = num_dim // world_size
    # 每卡仅持有 1/world_size 列分片
    params = [get_init_params(num_dim, local_dim, rank) for _ in range(num_layers)]

    for w_local in params:
        h_local = torch.nn.functional.gelu(x @ w_local)  # [B, local_dim]
        gathered = [torch.empty_like(h_local) for _ in range(world_size)]
        dist.all_gather(tensor_list=gathered, tensor=h_local, async_op=False)
        x = torch.cat(gathered, dim=1)                   # [B, num_dim]
    return x
```

这种朴素切分在**每一个线性层后**都必须同步一次激活，通信次数翻倍。

#### 2. Megatron-LM 列并行 + 行并行配对设计（Lecture 8）

Megatron-LM 利用两层线性变换（如 MLP 的 Up → Down，或 Attention 的 QKV → $W_O$）的矩阵分块代数特性，**将两次同步合并为一次**：

- **第一层按列切分（Column-Parallel Linear）**：$A = [A_1, A_2]$。各卡独立计算 $Y_i = X A_i$；由于激活函数 $\sigma(\cdot)$（GELU/SwiGLU）是逐元素操作，$\sigma([X A_1, X A_2]) = [\sigma(X A_1), \sigma(X A_2)]$，**中间完全无需通信！**
- **第二层按行切分（Row-Parallel Linear）**：$B = \begin{bmatrix} B_1 \\ B_2 \end{bmatrix}$。各卡使用局部激活计算局部矩阵乘 $Z_i = \sigma(Y_i) B_i$，最终通过一次 **`AllReduce`** 求和得到精确的全局输出：

$$
Z = \sum_{i=1}^{N_{tp}} \sigma(X A_i) B_i = \sigma(X A) B
$$

在计算图算子定义中，一对共轭通信算子 $f$（块入口）与 $g$（块出口）的行为恰好互为对偶：
- **前向传播**：$f$ 为恒等映射（Identity），$g$ 为 `AllReduce`；
- **反向传播**：$g$ 为恒等映射（Identity），$f$ 为 `AllReduce`（汇总回传给输入 $X$ 的局部梯度）。

在完整 Transformer Block 中的切分方式如下：
- **Column-wise（列切分）**：Attention 的 $W_Q, W_K, W_V$ 投影（等价于按注意力头 Head 切分）；MLP 的 Up / Gate 投影。
- **Row-wise（行切分）**：Attention 的输出投影 $W_O$；MLP 的 Down 投影。
- **Replicated（各卡复制）**：LayerNorm / RMSNorm、Dropout、MoE Router 等。

#### 3. 张量并行的通信开销与节点内约束

每个 Transformer 层包含 Attention 与 MLP 两个 TP 块：前向需执行 2 次 `AllReduce`，反向需执行 2 次 `AllReduce`，合计每层 4 次 `AllReduce`。设输入激活形状为 $(b, s, h)$（BF16 占 $2bsh$ 字节），单次 Ring AllReduce 每卡传输 $2 \cdot \frac{N_{tp}-1}{N_{tp}} \cdot (2bsh)$ 字节（若以元素数计为 $2bsh\frac{N_{tp}-1}{N_{tp}}$，4 次即 $8bsh\frac{N_{tp}-1}{N_{tp}}$ 元素，或 $16bsh\frac{N_{tp}-1}{N_{tp}}$ 字节）。

- **核心优点**：**零流水线气泡（No Bubble）**；无需依赖大 Batch Size 即可保持高算力利用率；代码封装相对清晰。
- **核心代价**：通信位于计算关键路径上（Blocking），且每层都要触发高带宽集合通信。因此实战中 **TP 几乎严格限制在单机 NVLink 域内（$\text{TP} \le 8$）**；一旦跨节点走 InfiniBand，带宽骤降 $10\times$–$30\times$，MFU 会断崖式下跌。

### 激活显存核算与序列并行（Sequence Parallelism, SP）

张量并行虽然线性切分了权重，但**并未完全切分激活显存**。根据 Korthikanti et al. (2022) 对标准 Transformer 层的精确激活核算（BF16，批大小 $b$，序列长度 $s$，隐藏维度 $h$，注意力头数 $a$）：

1. **无任何优化时的单层激活显存**：
   - 矩阵乘及相关线性激活占 $34 s b h$ 字节；
   - 显式存储 $a \times s \times s$ 注意力分数、Softmax 与 Dropout 掩码占 $5 a s^2 b$ 字节：

$$
M_{\text{act}}^{\text{full}} = s b h \left(34 + \frac{5 a s}{h}\right)
$$

2. **引入 FlashAttention 后**：注意力矩阵在片上 SRAM 分块计算且反向重算，彻底消除了二次项 $\frac{5as}{h}$，单层激活降至 $34 s b h$ 字节。
3. **开启 $t$-路张量并行（TP）后**：Attention 与 MLP 内部的矩阵乘激活（共 $24 s b h$）随 $t$ 线性切分，但 **LayerNorm（$4sbh$）、Dropout（$2sbh$）以及进入 Attention/MLP 之前的输入张量（$4sbh$）** 依然在每张卡上完整复制，总计 $10 s b h$：

$$
M_{\text{act}}^{\text{TP}} = s b h \left(10 + \frac{24}{t}\right)
$$

当模型扩展到大规模时，这未切分的 $10sbh$ 会迅速成为显存瓶颈。

**序列并行（Sequence Parallelism, SP）** 的洞见极其简洁：这 $10sbh$ 对应的 LayerNorm、Dropout 与残差加法全都是**沿序列维度 $s$ 逐位置独立的逐点操作（Pointwise Ops）**！因此可以把非 TP 区域的激活沿序列维度切分为 $s/t$：
- 将原来位于 TP 块入口/出口的 `AllReduce` 拆解为一对 `AllGather`（$g$）和 `ReduceScatter`（$\bar{g}$）：
  - **进入 TP 块前**：通过 `AllGather` 将序列分片恢复为完整序列 $s$，供 Column-Parallel 线性层计算；
  - **离开 TP 块后**：将 Row-Parallel 的 `AllReduce` 替换为 `ReduceScatter`，在完成跨卡求和的同时直接沿序列维度切分回 $s/t$，送入本地 LayerNorm/Dropout/残差连接；
  - **反向传播**：`AllGather` 与 `ReduceScatter` 角色对调。
- **零额外通信代价！** 因为 `AllGather + ReduceScatter` 的通信总量与原 TP 的 `AllReduce` 完全一致（均为 $2 \cdot \frac{t-1}{t}$），却将单层激活显存压缩为真正的全线性缩放：

$$
M_{\text{act}}^{\text{TP+SP}} = \frac{34 s b h}{t}
$$

---

## 六、流水线并行（Pipeline Parallelism, PP）

流水线并行沿模型**深度（层数）维度**切分：将 $L$ 层 Transformer 均匀分配到 $P$ 个流水线阶段（Stages），每个设备仅持有 $L/P$ 层的参数、梯度与优化器状态，相邻 Stage 之间通过点对点通信（`dist.send` / `dist.recv`）传递激活与梯度。

![流水线并行（Pipeline Parallelism）：按层切分模型并通过微批次流水线隐藏气泡](/assets/images/pipeline-parallelism.png)

### 从朴素层间并行到微批次流水线（Lecture 7）

如果直接对整个全局 Batch 顺序执行前向与反向（Naïve Layer-wise Parallelism），任意时刻只有 1 张 GPU 在工作，其余 $P-1$ 张 GPU 全部空转等待，硬件利用率低至 $1/P$。

解决方法是将全局 Batch 切分为 $M$ 个更小的**微批次（Micro-batches）**，像指令流水线一样连续注入 Stage 0。Lecture 7 展示了 2-Stage、4-Layer、4-Microbatch 的最简前向流水线代码：

```python
def pipeline_parallelism_forward(rank: int, world_size: int, data: torch.Tensor,
                                 num_layers: int, num_micro_batches: int):
    setup(rank, world_size)
    device = torch.device(f"cuda:{rank}")
    local_num_layers = num_layers // world_size
    local_params = [get_init_params(1024, 1024, rank) for _ in range(local_num_layers)]

    micro_bs = data.size(0) // num_micro_batches
    if rank == 0:
        micro_batches = data.to(device).chunk(chunks=num_micro_batches, dim=0)
    else:
        micro_batches = [torch.empty(micro_bs, 1024, device=device) for _ in range(num_micro_batches)]

    for x in micro_batches:
        if rank > 0:
            dist.recv(tensor=x, src=rank - 1)       # 接收上一 Stage 激活
        for w in local_params:
            x = torch.nn.functional.gelu(x @ w)     # 本地层前向计算
        if rank < world_size - 1:
            dist.send(tensor=x, dst=rank + 1)       # 发送激活至下一 Stage
```

在 4-GPU 实测输出中，Rank 0 将形状为 `128×1024` 的数据切分为 4 个 `32×1024` 微批次，逐一经前两层计算后发往 Rank 1。

### 流水线调度演进：GPipe → 1F1B → Interleaved 1F1B → Zero-Bubble / DualPipe

为什么流水线在跨节点场景极具吸引力？因为它只产生**点对点（Point-to-Point）激活通信**，每个微批次仅传 $b_{\text{micro}} \cdot s \cdot h$ 的边界张量（无需全局同步，带宽需求远低于 TP 和 FSDP）。但其核心痛点是**流水线气泡（Pipeline Bubble）**与**首阶段激活堆积**。Lecture 8 系统梳理了四代调度算法的演进：

| 调度策略 | 气泡占比（Bubble Fraction） | 气泡/有效计算比 | 单卡峰值保存微批次激活数 | 通信量与工程特点 |
| --- | --- | --- | --- | --- |
| **朴素层间并行** ($M=1$) | $\frac{P-1}{P}$ | $P-1$ | $1$ | 利用率 $1/P$，不可用 |
| **GPipe（All-F All-B）** | $\frac{P-1}{M + P - 1}$ | $\frac{P-1}{M}$ | $M$（随微批数线性增长） | 需 $M \gg P$（通常 $M \ge 4P$）才能压低气泡，但大 $M$ 会撑爆显存 |
| **1F1B（One Forward One Backward）** | $\frac{P-1}{M + P - 1}$ | $\frac{P-1}{M}$ | **$P$**（与 $M$ 无关！） | 稳定态严格交替执行 1 次前向 + 1 次反向，迅速释放最早微批激活，大幅省显存 |
| **Interleaved 1F1B（虚拟阶段 $v$）** | $\frac{P-1}{v M + P - 1}$ | $\frac{P-1}{v M}$ | $\approx P \cdot (1 + \frac{1}{v})$ | 每卡持有 $v$ 个不连续层块，气泡缩减 $v\times$，代价是 P2P 通信量增加 $v\times$（**以带宽换利用率**） |
| **Zero-Bubble Pipelining（ZB-H1/H2）** | **$\approx 0$** | **$\approx 0$** | $P$ 至 $2P$ | 将反向传播拆分为 **激活梯度 $B$**（关键路径依赖）与 **权重梯度 $W$**（无跨 Stage 依赖），将 $W$ 动态填入气泡空隙 |
| **DualPipe（DeepSeek-V3）** | 极低（双向交错） | $\approx \frac{P/2 - 1}{M}$ 且隐藏通信 | 略高于 1F1B | 从流水线两端同时双向注入微批次，并实现前向/反向计算与跨节点 MoE All-to-All 通信的深度重叠 |

> **关键权衡**：流水线并行对全局 Batch Size 高度敏感——一旦微批次数 $M$ 过小，气泡占比会急剧膨胀。实战中通常将 PP 放置在**跨节点慢速链路**（InfiniBand/RoCE）上，配合梯度累积或足够大的全局 Batch Size（如 $M \ge 4P$）使用。

---

## 七、专家并行（EP）、上下文并行（CP）与激活重计算

### 专家并行（Expert Parallelism, EP）

对于混合专家模型（MoE），除了切分单个矩阵乘法（TP），更自然的方式是将 $E$ 个独立专家分配到 $N_{ep}$ 张 GPU 上（每卡持有 $E / N_{ep}$ 个专家），通过 **`All-to-All`** 通信按 Router 门控结果将 Token 动态路由至对应专家所在的 GPU，计算完毕后再通过一次 `All-to-All` 将结果路由回原 GPU。

- **为什么 MoE 优先用 EP 而不是纯 TP？**
  在同样切分专家参数与激活的前提下，过高的 TP 会把原本已经稀疏的专家 FFN 矩阵切得过于细长（Skinny GEMM），导致 Tensor Core 算术强度下降、效率变低；而 EP 保持每个专家矩阵完整，仅路由激活。
- **注意力层与 MoE 层的并行解耦（Megatron-Core）**：
  MoE 仅替换 MLP 层，Attention 层依然是稠密的（无法用 EP）。这造成了两类层对并行维度的矛盾需求：Attention 受益于较高 TP，而 MoE MLP 更偏好 EP + 低 TP（甚至 TP=1）。现代框架（如 Megatron-Core）将两者的并行网格彻底解耦：
  - **Attention 区域**：使用 $(\text{TP}, \text{CP}, \text{DP})$ 网格；
  - **MoE MLP 区域**：独立配置 $(\text{ETP}, \text{EP}, \text{EDP})$ 网格，通常要求 $\text{ETP} \times \text{EP} \times \text{EDP} = \text{TP} \times \text{CP} \times \text{DP}$，且常规设置下 EP 复用 DP 副本组（$\text{EP} \le \text{DP}$）。
- **DeepSeek-V3 实战**：采用 **TP=1、PP=16、EP=64（跨 8 个节点）**，并通过 1F1B 风格的 **All-to-All 通信-计算重叠（DualPipe）** 将跨节点专家路由延迟完全掩盖在注意力与 MLP 计算之下。

### 上下文并行（Context Parallelism, CP / Ring Attention）

当进入长上下文预训练或扩窗阶段（如 64K / 128K / 1M tokens），单条序列的激活与注意力计算即使在 TP+SP 下也无法装入单节点显存。**上下文并行（CP）** 将长序列沿长度维度切分到 $N_{cp}$ 张 GPU 上：
- 与 SP 仅切分非 Attention/MLP 逐点层不同，**CP 对包括 Attention 在内的所有层都保持序列切分**；
- 在计算 Self-Attention 时，采用 **Ring Attention** 机制：每张卡保留本地的 Query 块 $Q_i$，同时以环形方式在卡间轮流传递 Key/Value 块 $(K_j, V_j)$，并将 KV 通信与本地 FlashAttention 分块计算完全重叠。
- 激活与 KV 显存按 $1/N_{cp}$ 线性下降，是长上下文扩展阶段的核心并行维度（如 Llama 3 405B Stage 3 与 Nemotron 3 的 `CP=64`）。

### 激活检查点 / 重计算（Activation Checkpointing / Recomputation）

Lecture 8（Page 62）强调了一个常被忽略的系统事实：**激活重计算（以算力换显存）在多维并行下往往不仅能“省显存”，还能“提吞吐”！**
- **全重计算（Full Activation Checkpointing）**：每层仅保存输入激活（$2sbh$），反向传播时重新执行一次前向算子，额外增加约 $33\%$ 计算量（总 FLOPs 从 $6ND$ 变为 $8ND$）。
- **选择性重计算（Selective Activation Checkpointing）**：仅重算“显存占用大但 FLOPs 极低”的算子（如 Attention 内部、Dropout、Softmax、LayerNorm、SwiGLU 激活），保留高计算密度的线性投影输出，以极小的计算代价削减 70%+ 的激活显存。
- **为什么能“自付成本”（Pay for itself）？** 释放出来的大量显存允许显著增大微批次大小（Micro-batch Size），一方面提升了 GEMM 的硬件利用率，另一方面使流水线气泡或通信占比大幅下降，最终净吞吐反而高于不开启重计算的方案（如 Narayanan et al. 在 `TP=8, PP=16` 下的实测结果）。

---

## 八、全维度并行对比与 3D/4D/5D 集群拓扑法则

### 六大并行范式全景对照表（Lecture 8 Page 55）

| 并行方法 | 核心通信 / 同步模式 | 每卡参数显存 | 每卡激活 / KV 显存 | 主要带宽开销 | 扩展全局 Batch？ | 工程复杂度 |
| --- | --- | --- | --- | --- | --- | --- |
| **DDP / ZeRO-1** | 每步梯度 `AllReduce`（ZeRO-1：`RS + AG`） | 无缩减（ZeRO-1 缩减优化器状态 $1/N_d$） | 无缩减 | 梯度流量 $O(\Psi)$ | 是（线性） | 极简 |
| **FSDP / ZeRO-3** | 逐层参数 `AllGather` + 梯度 `ReduceScatter`（可重叠） | $\sim 1/N_d$（权重+梯度+优化器全切） | 无缩减 | 参数+梯度流量 $3\Psi$（可预取重叠） | 是（线性） | 中等 |
| **流水线并行（PP）** | 阶段间点对点传递激活，存在气泡 | $\sim 1/N_{pp}$ | 取决于在途微批缓冲（1F1B 为 $O(P)$） | 仅跨 Stage 边界激活 $b_{\text{micro}}sh$ | 否（但需大微批数压低气泡） | 高 |
| **张量并行（TP）** | 每块内阻塞式激活 `AllReduce` | $\sim 1/N_{tp}$（切分权重） | 配合 SP 达 $\sim 1/N_{tp}$ | 每层激活级集合通信 $8bsh\frac{t-1}{t}$ | 否 | 高 |
| **序列 / 上下文并行（SP / CP）** | SP：`RS + AG`（零增量）；CP：Ring KV 传递 | 无缩减 | 序列侧激活 / KV 达 $\sim 1/N_{sp}$ 或 $1/N_{cp}$ | SP 零额外通信；CP 为 KV 环形通信 | 否 | 高 |
| **专家并行（EP，MoE）** | 每 MoE 层 Token 路由 `All-to-All` | 仅专家权重 $\sim 1/N_{ep}$ | 路由后 Token 激活 | Token 分发与回收 `All-to-All` | 否（需足够 Token 填满专家） | 高 |

### 组合 3D / 4D / 5D 并行的工程黄金法则（Lecture 8 Pages 56–62）

总 GPU 数量满足乘积约束（稠密模型）：

$$
N_{\text{GPU}} = N_{tp} \times N_{cp} \times N_{pp} \times N_{dp}
$$

对于真实集群拓扑，文献与 Megatron-Core 总结出两步直观决策法则：

1. **第一步：先让模型和激活稳妥装入显存（Memory-First）**
   - **机内优先用 TP / EP**：将 Tensor Parallelism（或 MoE 的 Expert Parallelism）扩展到单机 GPU 数量上限（通常 $\text{TP} \le 8$，受 NVLink 域限制；Narayanan et al. 在 64 卡集群中证实 $8 \times 8$ 配置中 `TP=8` 最优）。开启 TP 时默认同步开启 **SP**。
   - **跨机用 PP 或 FSDP**：单机装不下时，在跨节点慢速链路（InfiniBand/RoCE）上增加 Pipeline Parallelism（或当网络带宽充足且模型中等规模时使用 ZeRO-3/FSDP）。若为长上下文阶段，追加 Context Parallelism（CP）；若显存仍紧张，开启选择性激活重计算。
2. **第二步：用数据并行吃满集群剩余算力（Scale-Out）**
   - 将剩余所有 GPU 分配给 Data Parallelism（默认至少开启 **ZeRO-1**，几乎零成本节省优化器显存）。
   - 如果受限于显存导致单卡微批次较小，使用**梯度累积（Gradient Accumulation）**在扩大有效全局 Batch Size 的同时摊薄 DP 通信开销与 PP 气泡。

在 Narayanan et al. (2021) 的经典 3D 并行缩放实验中，随着模型从数十亿扩增到万亿参数（数千张 GPU）：`TP` 先升至 8 即封顶，`PP` 随模型大小逐步提升以容纳权重，`DP` 吃满剩余卡数（从 32 逐步降到最大模型的 6），在正确配比下可实现跨数千卡的**近乎平坦的线性算力扩展（Flat Utilization）**。

---

## 九、前沿大模型真实训练拓扑全景（Lecture 8 Pages 63–72）

理论法则在工业界真实万卡集群中如何落地？Lecture 8 汇总了近年代表性开源与前沿模型的完整并行配置：

| 模型（参数量） | 架构类型 | DP（与 ZeRO） | TP / SP | EP | PP | CP | 核心工程亮点 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **OLMo / Dolma (7B)** | Dense | FSDP (ZeRO-3) | 1 | 0 | 1 | 1 | 中小规模单节点可装下，纯 FSDP 最简洁高效 |
| **Llama 3 (405B)** | Dense | **128** (FSDP) | **8** | 0 | **16** | **1 → 16** | 16,384 张 H100；Stage 1 小批、Stage 2 预训练、Stage 3 长上下文开启大 CP；16K 卡级高频硬件故障与容错调度成为核心工程挑战 |
| **Gemma 2 (2B / 9B / 27B)** | Dense | 768 (ZeRO-3) | 8 (MP=TP+SP) | 0 | 0 | 0 | TPU 集群上 ZeRO-3 + TP/SP + DP 组合 |
| **DeepSeek-V2 / V3 (671B-A37B)** | MoE | ZeRO-1 | **1** | **64**（跨 8 节点） | **16** | — | **放弃 TP（TP=1）**，改用 64 路跨节点 EP + 16 路 PP，通过 DualPipe / 1F1B 实现跨节点 All-to-All 通信与计算完全重叠 |
| **Yi / Yi-Lightning (2025)** | Dense → MoE | ZeRO-1 | >0 → 降为 EP | 1 → 高 EP | >0 | — | 从早期 ZeRO-1+TP+PP 演进至以 EP 替代 TP |
| **Mixtral 8×22B (Megatron)** | MoE | 2 | 4 | 8 | 4 | 1 | 256 卡典型 MoE 混合并行 |
| **Nemotron 3 Super (120B-A12B)** | MoE | — | 2 | **64** | 0 | **64** | 长上下文扩窗阶段同时拉高 **CP=64** 与 **EP=64**，仅保留极低 TP=2 |
| **Qwen 3 (30B-A3B / 235B-A22B)** | MoE | — | 2 | 8 / 32 | 1 / 8 | 1 | 30B 级主用 8 路机内 EP；235B 级采用 `TP=2 / PP=8 / EP=32` |

### 四大工业界共识规律

1. **$\text{TP} \le 8$ 是铁律**：几乎所有现代 GPU 集群都将 TP 严格锁死在单机 NVLink 域内；对于超大稀疏 MoE（如 DeepSeek-V3），甚至直接降为 `TP=1` 以免切碎专家矩阵。
2. **ZeRO-1 是免费标配，FSDP 适用于中等规模或与 3D 混用**：超大规模集群常以 `ZeRO-1 + PP + TP/EP` 或 `FSDP + TP + PP` 组合出现。
3. **EP 正在成为 MoE 扩展的主力轴，但通信极难**：跨节点 64 路 EP 必须配合精细的 1F1B / DualPipe All-to-All 重叠调度才能避免网络拥塞。
4. **长上下文阶段必须切换并行重心至 CP**：同一模型在不同训练阶段会动态切换 4D 拓扑——预训练阶段 `CP=1` 追求高吞吐，长上下文扩窗阶段大幅拉高 `CP`（如 `CP=16` 或 `CP=64`）以容纳百 K 级序列激活。

> **生态视野补充（PyTorch vs JAX/Levanter）**：CS336 选择在 PyTorch 中从底层集合原语手工构建并行训练，是为了彻底暴露通信、显存与重叠的底层机制；而在 JAX/TPU 生态（如 Stanford 的 Levanter 框架）中，开发者只需声明张量的逻辑分片规范（Sharding Spec），XLA 编译器（GSPMD）便会自动推导并插入最优的集合通信算子。无论上层抽象如何演变，决定集群 MFU 的底层物理规律——带宽层级、内存账本与计算通信比——始终不变。
