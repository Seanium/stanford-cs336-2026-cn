本讲义完整整理并精译自 Stanford CS336（Spring 2026）官方作业二规范 **`cs336_assignment2_systems.pdf`（Version 26.1.3，共 48 页）** 与官方测试框架 `tests/adapters.py`、`tests/*.py`。本作业旨在打通单卡高性能算子与多卡分布式训练的完整工程链路，核心涵盖六大模块：端到端性能剖析与 Nsight Systems 追踪、激活检查点（Activation Checkpointing）、Triton FlashAttention-2 前向/反向核函数、分布式数据并行（DDP）、优化器状态切分（Optimizer State Sharding）、全切分数据并行（FSDP），以及多维并行理论扩展分析与 8B 模型 B200 排行榜优化。

---

## 1. 作业概览与代码仓结构

在本次作业中，你将从单卡 GPU 训练加速出发，逐步扩展到多卡分布式训练集群，亲手实现并剖析以下核心系统组件：

1. **基准测试与性能剖析框架（Benchmarking and profiling harness）**：精确测量前向、反向与优化器步耗时，使用 Nsight Systems（`nsys`）定位 CUDA 核函数热点，使用 PyTorch Memory Snapshot 分析显存生命周期与混合精度行为。
2. **激活检查点（Activation checkpointing）**：通过 `saved_tensors_hooks` 剖析 Autograd 残差张量，对比 `torch.compile` 算子融合与重计算（Recomputation）的显存-算力权衡。
3. **FlashAttention-2 Triton 核函数（Flash Attention 2 Triton kernel）**：基于在线 Softmax、分块（Tiling）、重计算与算子融合手写 Triton 前向核函数，并用 `torch.compile`（及可选双遍历 Triton 核）实现无 $\Theta(N^2)$ 显存落盘的反向传播。
4. **分布式数据并行训练（Distributed data parallel training, DDP）**：从 `gloo`/`nccl` 基础集合通信出发，依次实现朴素逐参数 DDP、扁平化梯度单次 AllReduce，以及基于反向 Hook 与异步 `all_reduce` 的计算-通信重叠容器。
5. **优化器状态切分（Optimizer state sharding）**：实现类似 ZeRO-1 的分片优化器包装器，将优化器状态均匀切分至各 Rank 并在 `step()` 后同步参数。
6. **全切分数据并行训练（Fully sharded data parallel training, FSDP）**：进一步切分模型权重与梯度，结合前瞻两层的异步 All-Gather 预取、Reduce-Scatter 梯度归约，以及 `compute_dtype` 混合精度通信与 FP32 主权重更新。

### 1.1 代码仓目录组织与提交方式

官方代码库位于 `github.com/stanford-cs336/assignment2-systems`，目录组织如下：

```sh
.
├── cs336-basics/              # Assignment 1 官方参考实现包（含 cs336_basics 模块与 pyproject.toml）
│   └── cs336_basics/          # model.py (Linear, Embedding, RMSNorm, BasicsTransformerLM), optimizer.py 等
├── cs336_systems/             # 本作业主开发目录（初始为空模块，自由组织文件结构）
│   └── __init__.py
├── tests/                     # 官方测试套件（不得篡改原测试断言）
│   ├── adapters.py            # 连接学生实现与 pytest 测试套件的适配器接口
│   ├── common.py              # ToyModel, ToyModelWithTiedWeights 与进程组初始化辅助函数
│   ├── test_attention.py      # FlashAttention-2 PyTorch/Triton 前向与反向测试
│   ├── test_ddp.py            # DDP 参数广播、梯度同步与权重共享模型测试
│   ├── test_sharded_optimizer.py  # 分片优化器状态等价性测试
│   └── test_fsdp.py           # FSDP FP32/FP16 混合精度与梯度形状/同步测试
├── pyproject.toml             # uv 依赖配置（可修改 cs336-basics 路径指向个人 A1 实现）
├── test_and_make_submission.sh # 一键运行测试并打包提交压缩包
└── README.md
```

测试环境验证命令：

```sh
$ uv run python
>>> import cs336_basics
>>> import cs336_basics.model
```

提交至 Gradescope 需包含两份产物：
- **`writeup.pdf`**：全部书面问答、实验表格、Nsight / `memory_viz` 截图与理论推导（建议通过 `pandas.DataFrame.to_latex()` 或 `to_typst()` 自动生成表格）。
- **`code.zip`**：运行 `./test_and_make_submission.sh` 生成的代码打包文件（脚本会执行 `uv run pytest -v ./tests` 并压缩代码文件，排除缓存与二进制权重）。

### 1.2 官方测试适配器接口（`tests/adapters.py`）

全部单元测试通过 `tests/adapters.py` 中的 8 个适配器函数调用你在 `cs336_systems` 中实现的类与方法：

```python
from __future__ import annotations
import torch

def get_flashattention_autograd_function_pytorch() -> type:
    """返回纯 PyTorch（禁用 Triton）实现 FlashAttention-2 的 torch.autograd.Function 子类（类对象而非实例）。"""
    raise NotImplementedError

def get_flashattention_autograd_function_triton() -> type:
    """返回调用自定义 Triton 核实现 FlashAttention-2 的 torch.autograd.Function 子类。"""
    raise NotImplementedError

def get_ddp(module: torch.nn.Module) -> torch.nn.Module:
    """返回支持参数广播与异步重叠梯度同步（逐参数独立通信）的 DDP 容器实例。"""
    raise NotImplementedError

def ddp_on_after_backward(ddp_model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    """反向传播结束后、optimizer.step() 执行前调用的同步钩子（如 ddp_model.finish_gradient_synchronization()）。"""
    raise NotImplementedError

def get_fsdp(module: torch.nn.Module, compute_dtype: torch.dtype | None = None) -> torch.nn.Module:
    """返回处理权重分片、前向/反向 all-gather 与梯度 reduce-scatter 的 FSDP 容器实例。
    若提供 compute_dtype，权重在通信和计算前转为该类型，但 Master 权重保留 FP32。
    """
    raise NotImplementedError

def fsdp_on_after_backward(fsdp_model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    """FSDP 反向传播结束后、optimizer.step() 前的同步钩子（等待异步 reduce-scatter 完成）。"""
    raise NotImplementedError

def fsdp_gather_full_params(fsdp_model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """跨 rank 全收集（all-gather）分片参数以重构完整参数字典；未分片（复制）参数原样返回。"""
    raise NotImplementedError

def get_sharded_optimizer(params, optimizer_cls: type[torch.optim.Optimizer], **kwargs) -> torch.optim.Optimizer:
    """返回对指定 optimizer_cls 进行优化器状态跨 rank 切分的 torch.optim.Optimizer 实例。"""
    raise NotImplementedError
```

---

## 2. 性能剖析与基准测试（Profiling and Benchmarking）

在着手任何核函数或系统优化之前，必须首先建立严格的性能与显存剖析基线，定位计算时间与显存占用的真实瓶颈。本节包含三条评估路径：Python 标准库端到端计时、NVIDIA Nsight Systems 算子级剖析，以及 PyTorch 显存时间线剖析。

### 2.1 模型规模配置（Model Sizing）

除第 9 节排行榜外，全文统一使用词表大小 `vocab_size = 10,000`、批大小 `batch_size = 4`，默认上下文长度 `context_length = 512`（除非另有说明）。模型超参数规格见表 1（主要参考 GPT-2 配置）：

| 规模（Size） | `d_model` | `d_ff` | `num_layers` | `num_heads` |
| :--- | :---: | :---: | :---: | :---: |
| `small` | 768 | 3072 | 12 | 12 |
| `medium` | 1024 | 4096 | 24 | 16 |
| `large` | 1280 | 5120 | 36 | 20 |
| `xl` | 2560 | 10240 | 32 | 32 |
| `10B` | 4608 | 12288 | 50 | 36 |

### 2.2 端到端基准测试（End-to-End Benchmarking）

CUDA 调用在 PyTorch 中默认是**异步执行（Asynchronous）**的：CPU 端调用 `torch.matmul` 将核函数压入 CUDA 流（Stream）后便立即返回控制权，不会等待 GPU 算子真正完成。这种流水线机制隐藏了 Python 调度开销，但也导致直接计时无法反映 GPU 实际运行时间。因此，在每次计时起止边界必须调用 `torch.cuda.synchronize()` 强制 CPU 等待所有已入队的 GPU 核函数执行完毕。此外，应使用 `timeit.default_timer()`（系统最高精度单调时钟）而非 `time.time()`。

> **Problem (benchmarking_script)：基准测试脚本（4 分）**
>
> **(a)** 编写端到端基准测试脚本，支持通过命令行参数配置模型超参数（如层数、精度、是否包含优化器步等）：
> - 根据超参数初始化 `cs336_basics` Transformer 模型并生成随机输入批次；
> - 先运行 $w$ 步预热（Warm-up），再测量 $n$ 步执行时间（支持仅前向、前向+反向、前向+反向+优化器更新三种模式）；
> - 使用 `timeit.default_timer()` 并在每步后调用 `torch.cuda.synchronize()`。
>
> **交付物**：完整的基准测试脚本。
>
> **(b)** 对表 1 中全部模型规模运行基准测试（5 步预热，10 步测量），计算前向、反向及优化器步的均值与标准差。前向与反向各自耗时多久？测量方差是否较小？
>
> **交付物**：1–2 句实测耗时总结。
>
> **(c)** 对比无预热（0 warmup）以及仅 1–2 步预热的测试结果。缺少预热会如何影响均值与方差？为什么 1–2 步预热仍可能产生偏差？
>
> **交付物**：2–3 句原因分析（涵盖 CUDA 上下文初始化、cuBLAS 算法启发式搜索、显存分配器缓存预热等机制）。

### 2.3 Nsight Systems 计算剖析（Nsight Systems Profiler）

Python 级计时器无法揭示时间消耗在哪些具体 CUDA 核函数上，标准 Python 剖析器（如 `cProfile`）也无法捕获异步 GPU 核函数。NVIDIA 提供的 `nsys` CLI 工具可同时追踪 CPU API 调用、NVTX 区间、CUDA 核函数执行以及 GPU 硬件利用率指标。

基础调用与完整剖析命令如下：

```sh
# 基础剖析
$ uv run nsys profile -- python benchmark.py

# 完整剖析（含 PyTorch Autograd NVTX 标签、回溯与 GPU 指标）
$ uv run nsys profile \
    --trace=cuda,cudnn,cublas,osrt,nvtx \
    --pytorch=functions-trace,autograd-shapes-nvtx \
    --cudabacktrace=all \
    --python-backtrace=cuda \
    --gpu-metrics-devices=0 \
    -- python benchmark.py
```

工程注意事项：
- `--cudabacktrace=all` 与 `--python-backtrace=cuda` 开销极高，会显著拖慢运行速度，仅在需要定位核函数 Python 调用栈时开启。
- 可利用 `torch.cuda.nvtx.range` 标注代码块，并通过 `--nvtx-capture` 过滤忽略预热阶段；也可通过替换 `cs336_basics.model.scaled_dot_product_attention` 精细拆解注意力内部各阶段耗时：

```python
import torch.cuda.nvtx as nvtx

@nvtx.range("scaled dot product attention")
def annotated_scaled_dot_product_attention(Q, K, V, mask=None):
    with nvtx.range("computing attention scores"):
        ... # 计算 Q 与 K^T 的注意力分数
    with nvtx.range("computing softmax"):
        ... # 计算注意力分数的 softmax
    with nvtx.range("final matmul"):
        ... # 计算与 V 的输出投影
    return ...

# 在基准脚本中热替换原实现
cs336_basics.model.scaled_dot_product_attention = annotated_scaled_dot_product_attention
```

- 注意：`torch.compile` 会融合算子并重写调用图，导致源代码行与底层生成核函数的归因变得困难，通常需结合 `nvtx` 与分段禁用编译来精确归因。

```text
Nsight Systems 时间线视图（Figure 1 示意）：
CPU [NVTX]   |--- warm-up (ignored) ---|====== forward ======|====== backward ======|== step ==|
CPU [CUDA]   | cuLaunchKernel...       | cuLaunchKernel...   | cuLaunchKernel...    | ...      |
                 \                         \                     \
GPU [CUDA HW]     `--> [GEMM] [SoftMax] [GEMM] ...              `--> [Bwd GEMM] [AdamW]
GPU [SM Util]  ________/‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾\__________
```

> **Problem (nsys_profile)：Nsight Systems 剖析（5 分）**
>
> 从表 1 中任选两个模型规模，并在大于 128 的三个 2 的幂次上下文长度（最大长度取显存可容纳上限）下，使用 `nsys` 剖析前向、反向及完整训练步，回答以下问题（每题 1–2 句）：
> - **(a)** Nsight 测得的前向总耗时是否与 Python `timeit` + `synchronize` 结果一致？
> - **(b)** 前向中累计耗时最长的 CUDA 核函数是什么？单次前向中调用了多少次？开启反向传播后，累计耗时第一的核函数是否改变？（提示：查看 Stats System View 中的 `CUDA GPU Kernel Summary` 并按 NVTX 区间过滤。）
> - **(c)** 尽管绝大多数 FLOPs 集中在矩阵乘法，还有哪些非 GEMM 核函数在前向中占据了不可忽略的运行时间？
> - **(d)** 运行含 AdamW 的完整训练步时，矩阵乘法时间占比与仅前向推理相比如何变化？其他核函数（如逐元素操作）占比如何变化？
> - **(e)** 对比自注意力层内 Softmax 与矩阵乘法的实际运行时间，这一耗时比与两者的 FLOPs 比值差异如何？（揭示 Softmax 的访存受限本质。）

### 2.4 混合精度（Mixed Precision）

现代 NVIDIA GPU 配备专用的低精度矩阵计算单元（Tensor Cores）。以 NVIDIA B200 为例，其 FP32 峰值吞吐仅为 80 TFLOPS，而 FP16 / BF16 峰值吞吐高达 **2500 TFLOPS**（超过 30 倍差距）。然而直接将全模型降为 FP16 会面临两类数值风险：
1. **梯度下溢（Underflow）**：极小的梯度值在 FP16 下归零，需配合损失缩放（Loss Scaling）。
2. **动态范围不足导致溢出（Overflow / NaN）**：FP16 仅 5 位指数，易发生上溢；BF16 拥有与 FP32 相同的 8 位指数（相同动态范围，仅截断尾数精度），训练稳定性远高于 FP16。

PyTorch 通过 `torch.autocast(device_type="cuda", dtype=dtype)` 自动执行混合精度策略：将矩阵乘法等算子自动降精度至 FP16/BF16 执行，而将归约（Reduction）、累加、Softmax、Normalization 等对动态范围和精度敏感的算子保留在 FP32。

> **Problem (mixed_precision_accumulation)：混合精度累加实验（1 分）**
>
> 运行以下代码并分析输出精度差异（2–3 句）：
> ```python
> s = torch.tensor(0, dtype=torch.float32)
> for i in range(1000):
>     s += torch.tensor(0.01, dtype=torch.float32)
> print(s)
>
> s = torch.tensor(0, dtype=torch.float16)
> for i in range(1000):
>     s += torch.tensor(0.01, dtype=torch.float16)
> print(s)
>
> s = torch.tensor(0, dtype=torch.float32)
> for i in range(1000):
>     s += torch.tensor(0.01, dtype=torch.float16)
> print(s)
>
> s = torch.tensor(0, dtype=torch.float32)
> for i in range(1000):
>     x = torch.tensor(0.01, dtype=torch.float16)
>     s += x.type(torch.float32)
> print(s)
> ```

> **Problem (benchmarking_mixed_precision)：混合精度基准测试（2 分）**
>
> **(a)** 给定初始权重为 FP32 的 `ToyModel`，在 GPU 上使用 FP16 `torch.autocast`：
> ```python
> class ToyModel(nn.Module):
>     def __init__(self, in_features: int, out_features: int):
>         super().__init__()
>         self.fc1 = nn.Linear(in_features, 10, bias=False)
>         self.ln = nn.LayerNorm(10)
>         self.fc2 = nn.Linear(10, out_features, bias=False)
>         self.relu = nn.ReLU()
>
>     def forward(self, x):
>         x = self.relu(self.fc1(x))
>         x = self.ln(x)
>         x = self.fc2(x)
>         return x
> ```
> 分别写出 `autocast` 上下文内各组件的数据类型：模型参数、`fc1` 输出、`ln` 输出、模型预测 Logits、Loss 以及模型梯度。
>
> **(b)** LayerNorm 的哪些计算步骤对低精度敏感？若改用 BF16 而非 FP16，是否仍需对 LayerNorm 保持特殊高精处理？为什么？（2–3 句）
>
> **(c)** 修改基准脚本以支持 BF16 混合精度（可结合 `contextlib.nullcontext`），测量表 1 全部模型规模在全精度与 BF16 混合精度下的前向/反向耗时，并分析随模型规模增大加速比的变化趋势。（2–3 句）

### 2.5 显存剖析（Profiling Memory）

PyTorch 内置 CUDA 显存历史记录器，可完整追踪每一次显存分配与释放及其 Python 调用栈，并导出为 pickle 文件在 `pytorch.org/memory_viz` 网页可视化：

```python
# 预热阶段完成后开启记录
torch.cuda.memory._record_memory_history(max_entries=1000000)

# 执行待剖析的前向 / 完整训练步
...

# 导出快照供 pytorch.org/memory_viz 加载
torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")

# 关闭记录
torch.cuda.memory._record_memory_history(enabled=None)
```

> **Problem (memory_profiling)：显存剖析（4 分）**
>
> 在 `xl` 模型上分别测试上下文长度 128 与 2048 的完整训练步（前向 + 反向 + 优化器）：
> - **(a)** 在基准脚本中加入显存剖析开关，绘制并上传 `xl` 模型仅前向推理与完整训练步的 `Active memory timeline` 截图各一张，说明如何从峰值特征识别各执行阶段（2–3 句）。
> - **(b)** 列表对比上下文长度 128 与 2048 在前向推理与完整训练步下的峰值显存。
> - **(c)** 测量混合精度下的前向与完整训练步峰值显存，说明混合精度对峰值显存的影响是否显著（2–3 句）。
> - **(d)** 按基准超参数计算 `xl` 模型单精度残差流（Residual stream）激活张量的精确大小（以 MiB 即 $1024^2$ 字节为单位，1–2 句含推导）。
> - **(e)** 在 `memory_viz` 的前向快照中将 `Detail` 滑块调至 `10%`（仅显示前 10% 最大分配），最大单块分配体积是多少？通过调用栈定位其来源（1–2 句）。
> - **(f)** 结合 Nsight 显存标记与 PyTorch NVTX 标签，统计单个 `TransformerBlock` 为反向传播保存的残差（Residuals）总显存量，列出占比前 5 的算子及其百分比；并结合反向传播中残差释放与梯度生成曲线，推算单个 `TransformerBlock` 产生的梯度张量总显存是否符合预期（附 Nsight 截图及 1–2 段文字分析）。

---

## 3. 单卡显存优化（Single-GPU Memory）

多卡切分可以分摊显存压力，但单卡场景下同样存在核心降存手段——**算子融合（Operator Fusion）**与**梯度检查点 / 激活重计算（Gradient / Activation Checkpointing）**。

### 3.1 Autograd 残差张量追踪（Autograd Residuals）

为了在反向传播中计算梯度，Autograd 引擎必须在正向传播时保留中间激活张量（称为 Residuals 或 Saved Tensors）。通过 `torch.autograd.graph.saved_tensors_hooks` 可直观观测到底保存了多少中间张量。以纯 FP32 `RMSNorm` 为例：

```python
import torch
from torch import nn

x = torch.randn((4, 512, 2560), requires_grad=True)

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device))
        self.eps = eps

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x = x * rms
        return self.weight * x

def pack_hook(t):
    shape, dtype, grad_fn = t.shape, t.dtype, t.grad_fn
    print(f"Saving residual: {shape=}, {dtype=}, {grad_fn=}")
    return t

def unpack_hook(t):
    shape, dtype, grad_fn = t.shape, t.dtype, t.grad_fn
    print(f"Loading residual: {shape=}, {dtype=}, {grad_fn=}")
    return t

ln = RMSNorm(x.shape[-1])
with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
    y = ln(x)
    y.sum().backward()
```

未编译时，由于细粒度算子拆解，Autograd 保存了高达 3 个完整激活尺寸 `[4, 512, 2560]` 的张量（共 6 个残差）：

```text
Saving residual: shape=torch.Size([4, 512, 2560]), dtype=torch.float32, grad_fn=None
Saving residual: shape=torch.Size([4, 512, 1]), dtype=torch.float32, grad_fn=<RsqrtBackward0 ...>
Saving residual: shape=torch.Size([4, 512, 1]), dtype=torch.float32, grad_fn=<RsqrtBackward0 ...>
Saving residual: shape=torch.Size([4, 512, 2560]), dtype=torch.float32, grad_fn=None
Saving residual: shape=torch.Size([4, 512, 2560]), dtype=torch.float32, grad_fn=<MulBackward0 ...>
Saving residual: shape=torch.Size([2560]), dtype=torch.float32, grad_fn=None
```

#### 3.1.1 算子融合（Operator Fusion）

若使用 `torch.compile(RMSNorm(x.shape[-1]))` 将其融合为单一单元算子，Autograd 仅需保存唯一一个全尺寸输入激活 `[4, 512, 2560]`、权重 `[2560]` 与标量统计 `[4, 512, 1]`，且残差不再携带 `grad_fn` 依赖：

```text
Saving residual: shape=torch.Size([4, 512, 2560]), dtype=torch.float32, grad_fn=None
Saving residual: shape=torch.Size([2560]), dtype=torch.float32, grad_fn=None
Saving residual: shape=torch.Size([4, 512, 1]), dtype=torch.float32, grad_fn=None
```

### 3.2 激活检查点与重计算（Activation Checkpointing & Recomputation）

即使对 `xl` 规模（`d_model=2560, d_ff=10240, num_heads=16, context_length=2048, batch_size=4`）的单个 `TransformerBlock` 执行 `torch.compile(block, fullgraph=True)`，单个块仍需保存 **3651.31 MiB** 的残差；32 层总计高达 **114 GiB**（4 个块合计 **14605.25 MiB**）。

通过 `torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)` 可在时间与空间之间做精细权衡：
1. **正向传播阶段**：仅保存子函数入口的输入检查点，抑制块内部所有中间激活的保存。
2. **反向传播阶段**：在计算该段梯度前，先基于保存的输入重算一遍局部前向以临时物化块内残差，随后完成该段反向计算并立即释放这些临时残差。

以 4 个 `TransformerBlock` 分为两段（每段 2 个块）为例，保存的长期残差骤降至 **160.00 MiB**：

```python
from torch.utils.checkpoint import checkpoint

def two_blocks(x):
    x = block(x)
    x = block(x)
    return x

def four_blocks_checkpoint(x):
    x = checkpoint(two_blocks, x, use_reentrant=False)
    x = checkpoint(two_blocks, x, use_reentrant=False)
    return x
```

显存占用因此分解为两部分：**各检查点入口的长期驻留输入显存**，以及**反向重算单个检查点分段时产生的短期峰值残差**。降低单段检查点跨度可减小局部峰值，而若进一步忽略算力限制，则可通过**递归嵌套检查点（Recursive Checkpointing）**将长期检查点显存压缩至对数级。

> **Problem (gradient_checkpointing)：显存最优梯度检查点（4 分）**
>
> 考虑顺序堆叠的 $N$ 个相同 Transformer Block（无检查点时需同时驻留 $O(N)$ 激活残差），允许任意嵌套调用 `checkpoint`：
> - **(a)** 忽略重计算耗时，何种检查点策略能使峰值激活显存最小化？给出组织形式（可附伪代码），并推导出峰值显存与总计算量关于 $N$ 的渐近复杂度（3–5 句及代码草图）。
> - **(b)** 对于前述 `xl` 配置（`batch_size=4, seq_len=2048`），若算力预算仅允许**一层重计算（不得嵌套 `checkpoint`）**，最优分块策略是什么？通过实测峰值显存验证你的假设，并对比相邻更小与更大检查点块尺寸的实测显存（3–5 句及实测数据）。

---

## 4. GPU 核函数与 FlashAttention-2

### 4.1 PyTorch 原生注意力基准测试

标准缩放点积注意力定义为：

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\text{mask}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right)\right) V \tag{1}$$

朴素实现必须将形状为 `seq_len × seq_len` 的注意力分数矩阵与概率矩阵写入 HBM 并为反向传播保存，随序列长度呈平方级增长，极易导致显存溢出（OOM）。

> **Problem (pytorch_attention)：PyTorch 注意力基准测试（2 分）**
>
> **(a)** 编写注意力基准测试脚本：
> 1. 固定 `batch_size = 8`，去除多头维度（即输入形状 `(8, seq_len, d_model)`）；
> 2. 遍历笛卡尔积：$d_{\text{model}} \in [16, 32, 64, 128]$ 与 $\text{seq\_len} \in [256, 1024, 4096, 8192, 16384]$；
> 3. 生成随机 $Q, K, V$，预热后测量 100 次前向耗时、记录反向前显存占用，并测量 100 次反向耗时（每次前向/反向后均调用 `torch.cuda.synchronize()`）。
>
> 报告各配置的耗时或 OOM 情况，对其中一个触发 OOM 的最小规模配置进行精确显存账本核算，并分析反向保存显存随序列长度的增长规律及消除方案（附表格、显存计算与 1–2 段分析）。

### 4.2 JIT 编译注意力基准对比（`torch.compile`）

PyTorch 2.0 引入的 `torch.compile` 可动态分析计算图并自动生成融合 Triton 核函数：

> **Problem (torch_compile)：Torch Compile 对比（2 分）**
>
> - **(a)** 在注意力基准脚本中加入 `torch.compile` 版本，对比相同配置下编译前后前向与反向耗时（提交对比表格）。
> - **(b)** 对整套 Transformer 语言模型启用 `torch.compile`，对比未编译与编译后的前向耗时及完整训练步（前向 + 反向 + 优化器）耗时（提交对比表格）。

尽管 `torch.compile` 能融合部分逐元素操作，在长序列下仍受制于 $O(N^2)$ 中间矩阵的 HBM 读写模式。因此我们需要手动编写 Triton 核函数实现 FlashAttention-2。

### 4.3 Triton 入门案例：加权行求和（Weighted Sum）

在进入 FlashAttention-2 之前，通过 `weighted_sum(x, weight) = (weight * x).sum(axis=-1)` 演示 Triton 的核心抽象：**程序实例（Program Instance，对应 GPU Thread Block）**、**块指针（Block Pointer `tl.make_block_ptr`）**与 **`torch.autograd.Function` 封装**。

```text
Block Pointer 分块与推进示意（Figure 2）：
x [NUM_ROWS, D]                       weight [D]
+--------+--------+--------+          +--------+--------+--------+
| tile 0 |  --->  |        |  row 0   | tile 0 |  --->  |        |
| (Bq,Bd)|advance |        |          +--------+--------+--------+
+--------+--------+--------+             \
| tile 1 |  ...   |        |  row 1       `--> multiply & tl.sum(axis=1) --> output [NUM_ROWS]
+--------+--------+--------+
```

#### 前向 Triton 核函数与 Autograd 封装

```python
import triton
import triton.language as tl
import torch
from einops import rearrange

@triton.jit
def weighted_sum_fwd(
    x_ptr, weight_ptr,
    output_ptr,
    x_stride_row, x_stride_dim,
    weight_stride_dim,
    output_stride_row,
    NUM_ROWS, D,
    ROWS_TILE_SIZE: tl.constexpr, D_TILE_SIZE: tl.constexpr,
):
    row_tile_idx = tl.program_id(0)

    x_block_ptr = tl.make_block_ptr(
        x_ptr,
        shape=(NUM_ROWS, D,),
        strides=(x_stride_row, x_stride_dim),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0),
        block_shape=(ROWS_TILE_SIZE, D_TILE_SIZE),
        order=(1, 0), # 主序到次序维度排列，用于 Hopper+ TMA 优化
    )
    weight_block_ptr = tl.make_block_ptr(
        weight_ptr,
        shape=(D,),
        strides=(weight_stride_dim,),
        offsets=(0,),
        block_shape=(D_TILE_SIZE,),
        order=(0,),
    )
    output_block_ptr = tl.make_block_ptr(
        output_ptr,
        shape=(NUM_ROWS,),
        strides=(output_stride_row,),
        offsets=(row_tile_idx * ROWS_TILE_SIZE,),
        block_shape=(ROWS_TILE_SIZE,),
        order=(0,),
    )

    output = tl.zeros((ROWS_TILE_SIZE,), dtype=tl.float32)
    for i in range(tl.cdiv(D, D_TILE_SIZE)):
        row = tl.load(x_block_ptr, boundary_check=(0, 1), padding_option="zero")
        weight = tl.load(weight_block_ptr, boundary_check=(0,), padding_option="zero")
        output += tl.sum(row * weight[None, :], axis=1)
        x_block_ptr = x_block_ptr.advance((0, D_TILE_SIZE))
        weight_block_ptr = weight_block_ptr.advance((D_TILE_SIZE,))

    tl.store(output_block_ptr, output, boundary_check=(0,))
```

#### 反向梯度公式与 Triton 核函数

设 $x \in \mathbb{R}^{n \times h}$，$w \in \mathbb{R}^h$，输出 $f(x, w) \in \mathbb{R}^n$，给定上游梯度 $\nabla_{f(x, w)} \mathcal{L}$，由多元链式法则得：

$$(\nabla_x \mathcal{L})_{ij} = \sum_{k=1}^{n} \frac{\partial f(x, w)_k}{\partial x_{ij}} (\nabla_{f(x, w)} \mathcal{L})_k = w_j \cdot (\nabla_{f(x, w)} \mathcal{L})_i \tag{2}$$

$$(\nabla_w \mathcal{L})_j = \sum_{i=1}^{n} \frac{\partial f(x, w)_i}{\partial w_j} (\nabla_{f(x, w)} \mathcal{L})_i = \sum_{i=1}^{n} x_{ij} \cdot (\nabla_{f(x, w)} \mathcal{L})_i \tag{3}$$

由于每个线程块仅处理一行分块，为避免跨线程块对 $\nabla_w \mathcal{L}$ 做原子加法，反向核函数输出一个形状为 `(n_row_tiles, D)` 的局部归约缓冲 `partial_grad_weight`，随后在 Python 侧调用 `partial_grad_weight.sum(axis=0)` 完成跨行归约：

```python
@triton.jit
def weighted_sum_backward(
    x_ptr, weight_ptr,
    grad_output_ptr,
    grad_x_ptr, partial_grad_weight_ptr,
    stride_xr, stride_xd,
    stride_wd,
    stride_gr,
    stride_gxr, stride_gxd,
    stride_gwb, stride_gwd,
    NUM_ROWS, D,
    ROWS_TILE_SIZE: tl.constexpr, D_TILE_SIZE: tl.constexpr,
):
    row_tile_idx = tl.program_id(0)
    n_row_tiles = tl.num_programs(0)

    grad_output_block_ptr = tl.make_block_ptr(
        grad_output_ptr, shape=(NUM_ROWS,), strides=(stride_gr,),
        offsets=(row_tile_idx * ROWS_TILE_SIZE,), block_shape=(ROWS_TILE_SIZE,), order=(0,),
    )
    x_block_ptr = tl.make_block_ptr(
        x_ptr, shape=(NUM_ROWS, D,), strides=(stride_xr, stride_xd),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0), block_shape=(ROWS_TILE_SIZE, D_TILE_SIZE), order=(1, 0),
    )
    weight_block_ptr = tl.make_block_ptr(
        weight_ptr, shape=(D,), strides=(stride_wd,),
        offsets=(0,), block_shape=(D_TILE_SIZE,), order=(0,),
    )
    grad_x_block_ptr = tl.make_block_ptr(
        grad_x_ptr, shape=(NUM_ROWS, D,), strides=(stride_gxr, stride_gxd),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0), block_shape=(ROWS_TILE_SIZE, D_TILE_SIZE), order=(1, 0),
    )
    partial_grad_weight_block_ptr = tl.make_block_ptr(
        partial_grad_weight_ptr, shape=(n_row_tiles, D,), strides=(stride_gwb, stride_gwd),
        offsets=(row_tile_idx, 0), block_shape=(1, D_TILE_SIZE), order=(1, 0),
    )

    for i in range(tl.cdiv(D, D_TILE_SIZE)):
        grad_output = tl.load(grad_output_block_ptr, boundary_check=(0,), padding_option="zero")
        weight = tl.load(weight_block_ptr, boundary_check=(0,), padding_option="zero")
        grad_x_row = grad_output[:, None] * weight[None, :]
        tl.store(grad_x_block_ptr, grad_x_row, boundary_check=(0, 1))

        row = tl.load(x_block_ptr, boundary_check=(0, 1), padding_option="zero")
        grad_weight_row = tl.sum(row * grad_output[:, None], axis=0, keep_dims=True)
        tl.store(partial_grad_weight_block_ptr, grad_weight_row, boundary_check=(1,))

        x_block_ptr = x_block_ptr.advance((0, D_TILE_SIZE))
        weight_block_ptr = weight_block_ptr.advance((D_TILE_SIZE,))
        partial_grad_weight_block_ptr = partial_grad_weight_block_ptr.advance((0, D_TILE_SIZE))
        grad_x_block_ptr = grad_x_block_ptr.advance((0, D_TILE_SIZE))


class WeightedSumFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        D, output_dims = x.shape[-1], x.shape[:-1]
        input_shape = x.shape
        x = rearrange(x, "... d -> (...) d")
        ctx.save_for_backward(x, weight)
        assert len(weight.shape) == 1 and weight.shape[0] == D, "Dimension mismatch"
        assert x.is_cuda and weight.is_cuda, "Expected CUDA tensors"
        assert x.is_contiguous(), "Our pointer arithmetic will assume contiguous x"

        ctx.D_TILE_SIZE = triton.next_power_of_2(D) // 16
        ctx.ROWS_TILE_SIZE = 16
        ctx.input_shape = input_shape

        y = torch.empty(output_dims, device=x.device)
        n_rows = y.numel()
        weighted_sum_fwd[(triton.cdiv(n_rows, ctx.ROWS_TILE_SIZE),)](
            x, weight, y,
            x.stride(0), x.stride(1), weight.stride(0), y.stride(0),
            NUM_ROWS=n_rows, D=D,
            ROWS_TILE_SIZE=ctx.ROWS_TILE_SIZE, D_TILE_SIZE=ctx.D_TILE_SIZE,
        )
        return y.view(input_shape[:-1])

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        ROWS_TILE_SIZE, D_TILE_SIZE = ctx.ROWS_TILE_SIZE, ctx.D_TILE_SIZE
        n_rows, D = x.shape
        partial_grad_weight = torch.empty((triton.cdiv(n_rows, ROWS_TILE_SIZE), D), device=x.device, dtype=x.dtype)
        grad_x = torch.empty_like(x)
        weighted_sum_backward[(triton.cdiv(n_rows, ROWS_TILE_SIZE),)](
            x, weight, grad_out, grad_x, partial_grad_weight,
            x.stride(0), x.stride(1), weight.stride(0), grad_out.stride(0),
            grad_x.stride(0), grad_x.stride(1),
            partial_grad_weight.stride(0), partial_grad_weight.stride(1),
            NUM_ROWS=n_rows, D=D,
            ROWS_TILE_SIZE=ROWS_TILE_SIZE, D_TILE_SIZE=D_TILE_SIZE,
        )
        grad_weight = partial_grad_weight.sum(axis=0)
        return grad_x, grad_weight

f_weightedsum = WeightedSumFunc.apply
```

### 4.4 FlashAttention-2 前向与反向实现

#### 朴素注意力的瓶颈

标准注意力（忽略掩码）前向与反向计算方程为：

$$S = Q K^\top / \sqrt{d} \tag{4}$$

$$P_{ij} = \text{softmax}_j(S)_{ij} \tag{5}$$

$$O = P V \tag{6}$$

$$dV = P^\top dO \tag{7}$$

$$dP = dO V^\top \tag{8}$$

$$dS_i = \text{dsoftmax}(dP_i) = (\text{diag}(P_i) - P_i P_i^\top) dP_i \tag{9}$$

$$dQ = dS K / \sqrt{d} \tag{10}$$

$$dK = dS^\top Q / \sqrt{d} \tag{11}$$

上述实现需在 HBM 中保存形状为 `(batch_size, n_heads, seq_len, seq_len)` 的 $P$ 并在反向过程中多次读写 HBM。FlashAttention-2 依托三大技术消除 $\Theta(N^2)$ 显存与 HBM I/O：
1. **分块（Tiling）与在线 Softmax（Online Softmax）**：沿 Query 维度（块大小 $B_q$）和 Key 维度（块大小 $B_k$）切分输入（不对隐藏维 $d$ 切分），维护行级运行最大值 $m_i^{(j)} \in \mathbb{R}^{B_q}$ 与未归一化分母代理 $l_i^{(j)} \in \mathbb{R}^{B_q}$，并动态缩放历史输出累加器 $O_i^{(j)}$。
2. **重计算（Recomputation）**：前向仅额外保存与序列长度线性相关的 LogSumExp 向量 $L \in \mathbb{R}^{N_q}$：
   $$L_i = \log\!\left(\sum_j \exp(S_{ij})\right) \tag{12}$$
3. **算子融合（Operator Fusion）**：单核函数内部驻留片上 SRAM 完成点积、在线 Softmax 归约与 $V$ 累加，仅将最终 $O_i$ 与 $L_i$ 写回 HBM。

#### 带重计算的反向传播方程

引入辅助行和向量 $D = \text{rowsum}(O \circ dO)$（其中 $\circ$ 表示逐元素乘）。由于 $P dP^\top = P (dO V^\top)^\top = (P V) dO^\top = O dO^\top$，且对任意矩阵有 $\text{rowsum}(A \circ B) = \text{diag}(A B^\top)$，故 $D = \text{rowsum}(P \circ dP)$。结合 $L$ 与 $D$，反向传播完全无需再次执行 Softmax：

$$S = Q K^\top / \sqrt{d} \tag{13}$$

$$P_{ij} = \exp(S_{ij} - L_i) \tag{14}$$

$$dV = P^\top dO \tag{15}$$

$$dP = dO V^\top \tag{16}$$

$$dS_{ij} = P_{ij} (dP_{ij} - D_i) \tag{17}$$

$$dQ = dS K / \sqrt{d} \tag{18}$$

$$dK = dS^\top Q / \sqrt{d} \tag{19}$$

#### Algorithm 1：FlashAttention-2 前向传播算法

1. **输入**：$Q \in \mathbb{R}^{N_q \times d}$，$K, V \in \mathbb{R}^{N_k \times d}$，分块尺寸 $B_q, B_k$
2. 将 $Q$ 切分为 $T_q = \lceil N_q / B_q \rceil$ 个分块 $Q_1, \dots, Q_{T_q}$，每块大小 $B_q \times d$
3. 将 $K, V$ 切分为 $T_k = \lceil N_k / B_k \rceil$ 个分块 $K^{(1)}, \dots, K^{(T_k)}$ 与 $V^{(1)}, \dots, V^{(T_k)}$，每块大小 $B_k \times d$
4. **for** $i = 1, \dots, T_q$ **do**
5. $\quad$ 从全局显存加载 $Q_i$
6. $\quad$ 初始化 $O_i^{(0)} = \mathbf{0} \in \mathbb{R}^{B_q \times d}$，$l_i^{(0)} = \mathbf{0} \in \mathbb{R}^{B_q}$，$m_i^{(0)} = -\infty \in \mathbb{R}^{B_q}$
7. $\quad$ **for** $j = 1, \dots, T_k$ **do**
8. $\qquad$ 从全局显存加载 $K^{(j)}, V^{(j)}$
9. $\qquad$ 计算预 Softmax 注意力分数分块 $S_i^{(j)} = \frac{Q_i (K^{(j)})^\top}{\sqrt{d}} \in \mathbb{R}^{B_q \times B_k}$
10. $\qquad$ 更新行最大值 $m_i^{(j)} = \max\!\left(m_i^{(j-1)}, \text{rowmax}(S_i^{(j)})\right) \in \mathbb{R}^{B_q}$
11. $\qquad$ 计算未归一化概率 $\tilde{P}_i^{(j)} = \exp\!\left(S_i^{(j)} - m_i^{(j)}\right) \in \mathbb{R}^{B_q \times B_k}$
12. $\qquad$ 更新运行分母 $l_i^{(j)} = \exp\!\left(m_i^{(j-1)} - m_i^{(j)}\right) l_i^{(j-1)} + \text{rowsum}(\tilde{P}_i^{(j)}) \in \mathbb{R}^{B_q}$
13. $\qquad$ 更新未归一化输出 $O_i^{(j)} = \text{diag}\!\left(\exp\!\left(m_i^{(j-1)} - m_i^{(j)}\right)\right) O_i^{(j-1)} + \tilde{P}_i^{(j)} V^{(j)}$
14. $\quad$ **end for**
15. $\quad$ 最终归一化输出 $O_i = \text{diag}\!\left(l_i^{(T_k)}\right)^{-1} O_i^{(T_k)}$
16. $\quad$ 计算 LogSumExp $L_i = m_i^{(T_k)} + \log\!\left(l_i^{(T_k)}\right)$
17. $\quad$ 将 $O_i$ 写回全局显存作为 $O$ 的第 $i$ 块
18. $\quad$ 将 $L_i$ 写回全局显存作为 $L$ 的第 $i$ 块
19. **end for**
20. **返回**输出 $O$ 与 LogSumExp $L$

> **Problem (flash_forward)：FlashAttention-2 前向传播（15 分）**
>
> **(a)** 编写纯 PyTorch（禁用 Triton）实现的 `torch.autograd.Function` 子类完成分块 FlashAttention-2 前向传播：
> - 函数签名必须为 `def forward(ctx, Q, K, V, is_causal=False)`；
> - 可先忽略 `is_causal`（但需保留默认参数）；分块大小自选且至少为 $16 \times 16$（测试输入维度均为 $\ge 16$ 的 2 的幂次）；
> - 使用 `ctx.save_for_backward(L, Q, K, V, O)`（测试断言会检查 `o.grad_fn.saved_tensors` 中恰好包含一个形状为 `(batch_size, N_queries)` 的张量 `L`）并返回 `O`；
> - 接入 `adapters.get_flashattention_autograd_function_pytorch`，运行 `uv run pytest -k test_flash_forward_pass_pytorch` 通过测试。
>
> **(b)** 按照 Algorithm 1 编写 Triton 前向核函数 `flash_fwd_kernel` 及对应的 `torch.autograd.Function` 子类：
> - 启动网格（Launch grid）设为 `(T_q, batch_size)`，每个程序实例仅加载单个 Batch 的一个 Query 分块，核函数内部仅包含一层遍历 Key 分块 $1 \le j \le T_k$ 的循环；
> - 核函数声明规范如下：
> ```python
> @triton.jit
> def flash_fwd_kernel(
>     Q_ptr, K_ptr, V_ptr,
>     O_ptr, L_ptr,
>     stride_qb, stride_qq, stride_qd,
>     stride_kb, stride_kk, stride_kd,
>     stride_vb, stride_vk, stride_vd,
>     stride_ob, stride_oq, stride_od,
>     stride_lb, stride_lq,
>     N_QUERIES, N_KEYS,
>     scale,
>     D: tl.constexpr,
>     Q_TILE_SIZE: tl.constexpr,
>     K_TILE_SIZE: tl.constexpr,
> ):
>     query_tile_index = tl.program_id(0)
>     batch_index = tl.program_id(1)
>
>     Q_block_ptr = tl.make_block_ptr(
>         Q_ptr + batch_index * stride_qb,
>         shape=(N_QUERIES, D),
>         strides=(stride_qq, stride_qd),
>         offsets=(query_tile_index * Q_TILE_SIZE, 0),
>         block_shape=(Q_TILE_SIZE, D),
>         order=(1, 0),
>     )
>     ...
> ```
> - **精度关键约束**：片上累加缓冲 $(O_i, l, m)$ 必须使用 `tl.float32`；矩阵乘积累加使用 `acc = tl.dot(..., acc=acc)`；相乘前将 $\tilde{P}_i^{(j)}$ 转换为 $V^{(j)}$ 的数据类型（通过 `tensor.to(V_block_ptr.type.element_ty)`）；写回全局显存前再将 $O_i$ 转为输出精度；
> - 接入 `adapters.get_flashattention_autograd_function_triton`，运行 `uv run pytest -k test_flash_forward_pass_triton` 通过测试。
>
> **(c)** 为 `autograd.Function` 增加 `is_causal: bool = False` 因果掩码支持：
> - Triton 核函数增加 `is_causal: tl.constexpr` 编译期常量参数；
> - 在片上构造 $B_q \times B_k$ 索引比较掩码（要求 `q_idx >= k_idx`），对被屏蔽（上三角）元素向 $S_i^{(j)}$ **加上 `-1e6`**（与 `tests/test_attention.py` 中的 `torch.where(..., S, -1e6)` 基准对齐）；
> - 在 `forward` 中保存 `ctx.is_causal = is_causal` 供反向传播使用。

> **Problem (flash_backward)：FlashAttention-2 反向传播（5 分）**
>
> 在 `autograd.Function` 的 `backward` 方法中使用 **PyTorch + `torch.compile`**（非 Triton）依据式 (13)–(19) 实现反向传播：输入 `Q, K, V, O, dO, L`（以及保存的 `is_causal` 标记），计算 $D = \text{rowsum}(O \circ dO)$ 并返回 `dQ, dK, dV`（以及 `is_causal` 对应的 `None`）。运行 `uv run pytest -k test_flash_backward`（覆盖 PyTorch 与 Triton 版本）通过测试（精度要求 `rtol=1e-2, atol=1e-2`）。

> **Problem (flash_benchmarking)：FlashAttention-2 基准测试（5 分）**
>
> 使用 `triton.testing.do_bench` 在单块 NVIDIA B200 上对比你的 Triton FlashAttention-2 与原生 PyTorch 注意力的前向、反向及端到端前反向延迟：固定 `batch_size = 1`、开启 `is_causal = True`，扫描序列长度 $[128, 256, \dots, 65536]$、嵌入维度 $[16, 32, 64, 128]$ 与精度 `torch.bfloat16` / `torch.float32` 的笛卡尔积（按输入规模调优分块大小），提交完整延迟对比表。

#### 4.4.1 可选进阶：双遍历 Triton 反向传播核函数（Algorithm 2）

若追求极致的 Leaderboard 性能，可依 Algorithm 2 使用 Triton 实现反向传播。其核心技巧是**在计算 $dK, dV$ 与计算 $dQ$ 时各自重新计算一遍 $P_i^{(j)}$**，从而避免线程块间的同步与昂贵的原子加（`tl.atomic_add`）。

1. **输入**：$Q, O, dO \in \mathbb{R}^{N_q \times d}$，$K, V \in \mathbb{R}^{N_k \times d}$，$L \in \mathbb{R}^{N_q}$，分块尺寸 $B_q, B_k$
2. 预计算 $D = \text{rowsum}(O \circ dO) \in \mathbb{R}^{N_q}$
3. 将 $Q, O, dO$ 切分为 $T_q$ 块；将 $K, V$ 切分为 $T_k$ 块；将 $L, D$ 切分为 $T_q$ 块
4. **第一遍（固定 $K^{(j)}, V^{(j)}$ 块并行，计算 $dK^{(j)}, dV^{(j)}$）**：
   - **for** $j = 1, \dots, T_k$ **do**
     - 加载 $K^{(j)}, V^{(j)}$，初始化片上 $dK_0^{(j)} = dV_0^{(j)} = \mathbf{0} \in \mathbb{R}^{B_k \times d}$
     - **for** $i = 1, \dots, T_q$ **do**
       - 加载 $Q_i, dO_i$
       - $S_i^{(j)} = Q_i (K^{(j)})^\top / \sqrt{d}$
       - $P_i^{(j)} = \exp(S_i^{(j)} - L_i)$
       - $dV_i^{(j)} = dV_{i-1}^{(j)} + (P_i^{(j)})^\top dO_i$
       - $dP_i^{(j)} = dO_i (V^{(j)})^\top$
       - $dS_i^{(j)} = P_i^{(j)} \circ (dP_i^{(j)} - D_i)$
       - $dK_i^{(j)} = dK_{i-1}^{(j)} + (dS_i^{(j)})^\top Q_i / \sqrt{d}$
     - **end for**
     - 将 $dK_{T_q}^{(j)}, dV_{T_q}^{(j)}$ 写回全局显存
   - **end for**
5. **第二遍（固定 $Q_i, dO_i$ 块并行，计算 $dQ_i$）**：
   - **for** $i = 1, \dots, T_q$ **do**
     - 加载 $Q_i, dO_i$，初始化片上 $dQ_i^{(0)} = \mathbf{0} \in \mathbb{R}^{B_q \times d}$
     - **for** $j = 1, \dots, T_k$ **do**
       - 加载 $K^{(j)}, V^{(j)}$
       - $S_i^{(j)} = Q_i (K^{(j)})^\top / \sqrt{d}$
       - $P_i^{(j)} = \exp(S_i^{(j)} - L_i)$
       - $dP_i^{(j)} = dO_i (V^{(j)})^\top$
       - $dS_i^{(j)} = P_i^{(j)} \circ (dP_i^{(j)} - D_i)$
       - $dQ_i^{(j)} = dQ_i^{(j-1)} + dS_i^{(j)} K^{(j)} / \sqrt{d}$
     - **end for**
     - 将 $dQ_i^{(T_k)}$ 写回全局显存
   - **end for**
6. **返回** $dQ, dK, dV$

---

## 5. 分布式数据并行训练（Distributed Data Parallel Training）

### 5.1 PyTorch 单机多进程集合通信基础

PyTorch 通过 `torch.multiprocessing.spawn` 启动多进程，每个工作进程通过 `dist.init_process_group` 加入同一进程组。本地无 GPU 时使用 `"gloo"` 后端在 CPU 上调试；多卡 GPU 训练**必须使用 `"nccl"` 后端**并通过 `torch.cuda.set_device(rank)` 或显式设备索引 `cuda:{rank}` 隔离各进程使用的显卡。

```python
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

def distributed_demo(rank, world_size):
    setup(rank, world_size)
    data = torch.randint(0, 10, (3,))
    print(f"rank {rank} data (before all-reduce): {data}")
    dist.all_reduce(data, async_op=False)
    print(f"rank {rank} data (after all-reduce): {data}")

if __name__ == "__main__":
    world_size = 4
    mp.spawn(fn=distributed_demo, args=(world_size,), nprocs=world_size, join=True)
```

#### 核心分布式术语表（Figure 3：2 节点 × 4 卡拓扑示例）

```text
Node 0 (local_world_size = 4)              Node 1 (local_world_size = 4)
+------------------------------------+     +------------------------------------+
| [GPU 0]  [GPU 1]  [GPU 2]  [GPU 3] |     | [GPU 0]  [GPU 1]  [GPU 2]  [GPU 3] |
| local:0  local:1  local:2  local:3 |     | local:0  local:1  local:2  local:3 |
| global:0 global:1 global:2 global:3|     | global:4 global:5 global:6 global:7|
+------------------------------------+     +------------------------------------+
|<-------------------------- world_size = 8 ----------------------------------->|
```

- **Node**：网络中的单台物理主机。
- **Worker**：参与分布式训练的程序实例（本作业中每个 Worker 对应单个进程）。
- **World size**：进程组内总 Worker 数量（上例为 8）。
- **Global rank**：$0 \sim \text{world\_size}-1$ 的全局唯一整数 ID（`rank 0` 通常为主节点）。
- **Local world size / Local rank**：单台主机内的局部进程数与主机内索引（单机多卡时与全局值一致）。

#### 分布式基准测试最佳实践

1. 尽可能在同一物理节点完成受控对比实验；
2. NCCL 通信正式计时前需至少 **5 轮 Warm-up**（初始化通信环与缓冲）；
3. 即使 `async_op=False`，`dist.all_reduce` 也仅在通信操作入队 GPU 时返回，**必须调用 `torch.cuda.synchronize()`** 才能测得真实通信耗时；
4. 使用 `dist.all_gather_object` 汇总各 Rank 计时以消除单卡时钟抖动；
5. 本地用 Gloo（CPU）验证功能，性能评测统一用 NCCL（GPU）。

> **Problem (distributed_communication_single_node)：单机多卡 All-Reduce 基准测试（5 分）**
>
> 编写多进程基准脚本测量单机 All-Reduce 耗时，遍历配置：FP32 张量大小 `[1MB, 10MB, 100MB, 1GB]` $\times$ GPU/进程数 `[2, 4, 6]`（每次运行不超过 5 分钟），提交图表与 2–3 句关于数据规模与卡数交互影响的讨论。

### 5.2 朴素 DDP 实现（Naïve DDP）

DDP 的核心流程分为四步：
1. 初始化阶段将 `rank 0` 的模型参数广播（`dist.broadcast`）至其余所有 Rank，保证所有副本起点完全一致；
2. 将全局批次 $n$ 均匀切分，每个 Rank 仅处理互不重叠的 $n / d$ 条样本；
3. 各 Rank 独立执行前向与反向传播，获得局部样本梯度；
4. 反向完成后通过 `dist.all_reduce` 对全部参数梯度求和并除以 `world_size`（或设置 `ReduceOp.AVG` / 除 `world_size`），随后各 Rank 独立执行 `optimizer.step()`，使全节点参数与优化器状态保持严格同步。

> **Problem (naive_ddp)：朴素 DDP（5 分）**
>
> 实现在反向传播结束后逐个参数张量执行 `all_reduce` 的朴素 DDP 容器，接入 `adapters.get_ddp` 与 `adapters.ddp_on_after_backward`，运行 `uv run pytest tests/test_ddp.py` 通过测试（测试覆盖 `ToyModel` 与含参数绑定及冻结参数的 `ToyModelWithTiedWeights`）。

> **Problem (naive_ddp_benchmarking)：朴素 DDP 基准测试（3 分）**
>
> 在单机双卡（`1 node × 2 GPUs`）条件下对 `xl` 模型测量朴素 DDP 的单步总耗时及梯度通信时间占比，报告实验配置与两项实测时间。

### 5.3 优化最小化 DDP：扁平化通信与计算通信重叠

朴素 DDP 存在两大效率瓶颈：对每个参数单独发起通信带来巨额核启动延迟；串行等待整轮反向传播结束后才启动通信。

#### 5.3.1 合并通信调用：扁平化梯度（Flat Gradients）

利用 `torch._utils._flatten_dense_tensors` 将全部梯度拼接为单一连续张量执行一次 `all_reduce`，再用 `_unflatten_dense_tensors` 写回各参数 `.grad`：

> **Problem (minimal_ddp_flat_benchmarking)：扁平化梯度 DDP 基准测试（2 分）**
>
> 在相同条件下（`1 node × 2 GPUs, xl`）对比单次扁平化 `all_reduce` 与逐参数 `all_reduce` 的单步总耗时与通信耗时，用 1–2 句总结性能变化。

#### 5.3.2 逐参数异步重叠（Overlapping Computation with Communication）

反向传播从损失端向输入端逐层产生梯度。利用 `param.register_post_accumulate_grad_hook` 在某个参数的梯度刚累加就绪时，立即发起 `dist.all_reduce(..., async_op=True)` 并记录返回的请求句柄 `handle`，在所有层反向结束之后统一通过 `handle.wait()` 等待通信队列完成：

```python
handles = []
for tensor in tensors:
    handle = dist.all_reduce(tensor, async_op=True)
    handles.append(handle)
# ... 可继续执行不依赖梯度的计算 ...
for handle in handles:
    handle.wait()
handles.clear()
```

注意：`async_op=True` 返回时仅发起异步通信请求，甚至不保证操作已进入 GPU 流；调用 `handle.wait()` 后可确保后续计算流能够安全依赖其输出（跨 CUDA Stream 场景下还需注意流同步）。

推荐公共接口与典型训练循环：

```python
class DDP(torch.nn.Module):
    def __init__(self, module: torch.nn.Module): ...
    def forward(self, *inputs, **kwargs): ...
    def finish_gradient_synchronization(self): ...

model = ToyModel().to(device)
ddp_model = DDP(model)
for _ in range(train_steps):
    x, y = get_batch()
    logits = ddp_model(x)
    loss = loss_fn(logits, y)
    loss.backward()
    ddp_model.finish_gradient_synchronization()
    optimizer.step()
```

> **Problem (ddp_overlap_individual_parameters)：支持计算-通信重叠的 DDP（5 分）**
>
> 实现上述 `DDP` 容器类，支持任意 `nn.Module`（含权重共享与部分参数 `requires_grad=False`），接入 `adapters.get_ddp` 与 `adapters.ddp_on_after_backward`，多次运行（如 5 次）`uv run pytest tests/test_ddp.py` 确保无竞态稳定通过。

> **Problem (ddp_overlap_individual_parameters_benchmarking)：重叠式 DDP 基准与剖析（1 分）**
>
> - **(a)** 在 `1 node × 2 GPUs, xl` 下对比重叠式 DDP 与前两种朴素/扁平化基线的单步耗时（1–2 句分析）。
> - **(b)** 使用 Nsight Systems 分别对非重叠初始 DDP 与重叠式 DDP 采样，提供 2 张时间线截图直观证明通信流与反向计算流是否实现重叠。

---

## 6. 优化器状态切分（Optimizer State Sharding）

标准 DDP 中每个 Rank 都保存完整的优化器状态（例如 AdamW 需额外保存一阶矩 $m$ 与二阶矩 $v$ 两个 FP32 状态，显存开销为模型权重的 2 倍以上）。借鉴 ZeRO-1（$P_{os}$）思想，每个 Rank 仅维护约 $1 / \text{world\_size}$ 子集参数的优化器状态；局部 `step()` 仅更新自己负责的参数分片，随后将更新后的参数切片广播同步至其余所有 Rank。

推荐公共接口规范：

```python
class OptimizerStateSharding(torch.optim.Optimizer):
    def __init__(self, params, optimizer_cls: Type[torch.optim.Optimizer], **kwargs: Any):
        """接收待优化参数或参数组、基础优化器类（如 optim.AdamW）及透传超参。
        务必调用 super().__init__(...) 完成基类初始化与参数组注册。
        """
    def step(self, closure=None, **kwargs):
        """调用底层局部优化器的 step() 更新本 rank 分片参数，随后跨 rank 广播同步全部更新参数。"""
    def add_param_group(self, param_group: dict[str, Any]):
        """在基类构造或训练中途（如渐进解冻层）被调用，负责将该参数组内的参数按分片规则分配至各 rank。"""
```

> **Problem (optimizer_state_sharding)：优化器状态切分（15 分）**
>
> 实现上述分片优化器容器类，接入 `adapters.get_sharded_optimizer`，多次运行 `uv run pytest tests/test_sharded_optimizer.py`（涵盖 `ToyModel` 与 `ToyModelWithTiedWeights`，验证与非分片 `AdamW` 10 步后权重完全一致）。

> **Problem (optimizer_state_sharding_accounting)：优化器状态切分显存与速度核算（5 分）**
>
> 在 `1 node × 2 GPUs, xl` 标准配置下：
> - **(a)** 测量开启与关闭优化器状态切分时在「模型初始化后」、「`optimizer.step()` 前」与「`optimizer.step()` 后」三个时刻的峰值显存，并拆解参数、梯度与优化器状态各占多少（2–3 句）。
> - **(b)** 对比开启与关闭切分时的单步训练耗时（2–3 句）。
> - **(c)** 对比本作业实现与标准 ZeRO Stage 1（ZeRO-DP $P_{os}$）在显存占用与通信总量上的异同（2–3 句）。

---

## 7. 全切分数据并行（Fully-Sharded Data Parallel, FSDP）

优化器状态切分仍需每张卡保存一份完整的模型权重。FSDP 进一步将模型权重与梯度沿数据并行轴切分：每张卡仅持久化存储自身分片，仅在某层即将执行前向或反向计算前，通过 `all_gather` 临时拉取完整权重，并在使用完毕后立即释放。为了将权重收集通信隐藏在计算之后，工程上通常提前发起通信（Prefetch）。此外，对于体积与算力极小的层（如 `RMSNorm`），通信延迟得不偿失，应保留在各卡复制（仅切分 `Embedding` 与 `Linear` 层）。

若传入 `compute_dtype`（如 `torch.float16` / `torch.bfloat16`），FSDP 需在 `all_gather` 通信和计算之前先将主权重分片转型为 `compute_dtype` 以节省一半通信带宽，同时始终保留 FP32 主权重（Master Weights）并在反向梯度同步完成后转回 FP32 执行优化器更新。

推荐公共接口：

```python
class FSDP(torch.nn.Module):
    def __init__(self, module: torch.nn.Module, compute_dtype: torch.dtype | None = None):
        """切分内部所有 Linear 与 Embedding 层权重；Norm 等小层保持复制。
        - 前向传播：预取机制必须满足「仅在当前层的前两层完成前向后，才开始 all-gather 当前层权重」以限制显存峰值；
        - 反向传播：all-gather 权重参与计算 -> 梯度就绪后异步 reduce-scatter 至对应 rank -> 用毕立即释放完整权重；
        - 若指定 compute_dtype，通信与计算前转为 compute_dtype，主权重与优化器更新保持 FP32。
        """
    def forward(self, *inputs, **kwargs): ...
    def finish_gradient_synchronization(self): ...
```

> **Problem (fsdp)：全切分数据并行实现（15 分）**
>
> 实现兼容 `cs336_basics.optimizer.AdamW` 与 `torch.optim.SGD` 的 FSDP 容器，接入 `adapters.get_fsdp`、`adapters.fsdp_on_after_backward` 与 `adapters.fsdp_gather_full_params`，多次运行 `uv run pytest tests/test_fsdp.py`（验证 `fp32` 与 `fp16` 两种精度下权重更新等价性以及各参数 `.grad` 的分片形状、dtype 与复制层梯度一致性）。

> **Problem (fsdp_accounting)：FSDP 显存与重叠剖析（5 分）**
>
> - **(a)** 结合第 6 节分析，计算引入 FSDP 后预计可再节省多少峰值显存（可忽略预分配 all-gather 缓冲区大小，2–3 句）。
> - **(b)** 在双卡上使用 Nsight 剖析 `xl` 模型，观察权重 `all_gather` 通信是否在对应层前向计算需要之前完成（2–3 句并附 Nsight 截图）。

---

## 8. 并行策略的理论分析（Analyzing Parallelism Strategies）

本节从通信原语耗时建模出发，系统比较数据并行（DP）、FSDP、张量并行（TP）与 2D 混合并行（FSDP + TP）在单层 SwiGLU FFN 上的计算/通信比及扩展上限。

### 8.1 集合通信原语模型（Communication Primitives）

假设集群有 $N$ 个设备（编号 $0, \dots, N-1$），全互连且每台设备的单向出站（Egress）带宽为 $W$（Bytes/s），完整张量大小为 $S$（Bytes）：

- **Ring All-Gather**：初始每卡持有 $S/N$，经过 $N-1$ 步环形传递，每卡获得完整 $S$ 字节。总耗时：
  $$T_{\text{all-gather}} = \frac{N - 1}{N} \frac{S}{W}$$
- **Ring Reduce-Scatter**：初始每卡持有完整 $S$ 字节局部和，分 $N$ 块环形累加传递 $N-1$ 步，每卡最终获得 $1/N$ 归约结果。总耗时：
  $$T_{\text{reduce-scatter}} = \frac{N - 1}{N} \frac{S}{W}$$
- **Ring All-Reduce**：由一次 Ring Reduce-Scatter 接一次 Ring All-Gather 构成。总耗时：
  $$T_{\text{all-reduce}} = 2 \frac{N - 1}{N} \frac{S}{W}$$

> **Problem (alternate_ring_all_reduce)：替代环形 All-Reduce 分析（1 分）**
>
> 考虑不拆块、直接让每台设备在每步 $t = 1, \dots, N-1$ 向右发送整个完整张量 $x^{((i-t+1)\bmod N)}$ 并累加来自左侧张量的替代算法：
> - 若 $t = 1$ 初始化 $y \leftarrow x^{(i)}$；发送 $x^{((i-t+1)\bmod N)}$ 至 $(i+1)\bmod N$，接收 $x^{((i-t)\bmod N)}$ 并更新 $y \leftarrow y + x^{((i-t)\bmod N)}$。
>
> 在相同模型（出站带宽 $W$，张量大小 $S$）下，该算法耗时如何用 $S, N, W$ 表示？给出公式及一句理由。

### 8.2 数据并行（DP）分析

考察单个 SwiGLU FFN 层（输入 $x \in \mathbb{R}^{B \times D}$，权重 $W_1, W_2 \in \mathbb{R}^{D \times D_{\text{FF}}}$，$W_3 \in \mathbb{R}^{D_{\text{FF}} \times D}$，激活函数 $f$，逐元素乘 $*$）：

**前向传播**：

$$x_1 = x W_1, \quad x_2 = x W_2, \quad z = f(x_1) * x_2, \quad y = z W_3 \tag{20–23}$$

**反向传播**（给定 $dy \in \mathbb{R}^{B \times D}$）：

$$dz = dy W_3^\top, \quad dx_2 = dz * f(x_1), \quad dx_1 = dz * f'(x_1) * x_2 \tag{24–26}$$

$$dx = dx_1 W_1^\top + dx_2 W_2^\top, \quad dW_3 = z^\top dy, \quad dW_2 = x^\top dx_2, \quad dW_1 = x^\top dx_1 \tag{27–30}$$

在 DP 中，每卡处理 $(B / N_{\text{DP}}, D)$ 切片并计算局部权重梯度 $dW_1^{(i)}, dW_2^{(i)}, dW_3^{(i)}$（式 31–33），随后通过 All-Reduce 归约。假设全张量为 FP16（每元素 2 字节），加速器算力为 $C$（FLOP/s），矩阵乘 $(A, B)(B, C) \to (A, C)$ 耗费 $2ABC$ FLOPs（忽略非矩阵乘开销）：

> **Problem (data_parallel_calcs)：数据并行计算与通信上限（3 分）**
>
> - **(a)** 在 $N_{\text{DP}}$ 路 DP 下，每张卡执行反向传播需要多少 FLOPs？（用 $B, D, D_{\text{FF}}, N_{\text{DP}}$ 表示并附一句说明。）
> - **(b)** 反向传播所需的通信时间是多少？（用 $B, D, D_{\text{FF}}, N_{\text{DP}}, W$ 子集表示并附一句说明。）
> - **(c)** 当通信时间超过计算时间时系统受限于通信。固定其余参数，$N_{\text{DP}}$ 最多可扩展至多大而不陷入通信瓶颈？（给出不等式及一句证明。）

### 8.3 全切分数据并行（FSDP）分析

FSDP 在批次切分基础上，将 $W_1, W_2, W_3$ 均切分为每卡 $D D_{\text{FF}} / N_{\text{FSDP}}$ 个元素：
- **前向**：对 $W_1, W_2, W_3$ 执行三次 `all-gather`（式 34–36），随后执行局部批切片前向（式 37）；
- **反向**：再次 `all-gather` 权重（式 38–40），执行反向（式 41），再对 $dW_1, dW_2, dW_3$ 执行三次 `reduce-scatter`（式 42–44）。

> **Problem (fsdp_calcs)：FSDP 计算与通信上限（3 分）**
>
> 在与 DP 相同的设定下，分别针对**反向传播**与**前向传播**推导：
> - **(a)** 单卡所需 FLOPs；
> - **(b)** 单步通信时间；
> - **(c)** 不成为通信瓶颈时的最大 $N_{\text{FSDP}}$ 上限不等式（每小问附对应的一句说明）。

### 8.4 张量并行（TP）分析

TP 沿输出维切分列并行（Column Parallel）权重 $W_1^{(i)}, W_2^{(i)} \in \mathbb{R}^{D \times (D_{\text{FF}}/N_{\text{TP}})}$，沿输入维切分行并行（Row Parallel）权重 $W_3^{(i)} \in \mathbb{R}^{(D_{\text{FF}}/N_{\text{TP}}) \times D}$。两者拼接后省去中间的 `all-gather`，仅在输出端执行一次 `all-reduce`：

$$x_1^{(i)} = x W_1^{(i)}, \quad x_2^{(i)} = x W_2^{(i)}, \quad z^{(i)} = f(x_1^{(i)}) * x_2^{(i)}, \quad y^{(i)} = z^{(i)} W_3^{(i)}, \quad y = \text{all-reduce}\!\left(\{y^{(i)}\}_{i=0}^{N_{\text{TP}}-1}\right) \tag{47–51}$$

> **Problem (tp_calcs)：张量并行计算与通信上限（4 分）**
>
> - **(a)** 给定上游梯度 $dy \in \mathbb{R}^{B \times D}$，写出上述 TP 策略的完整反向传播方程（包含 $dW_1^{(i)}, dW_2^{(i)}, dW_3^{(i)}$ 与 $dx$ 及必要的集合通信原语）。
> - **(b)** 分别计算 $N_{\text{TP}}$ 路 TP 下前向与反向单卡 FLOPs。
> - **(c)** 分别计算前向与反向通信时间。
> - **(d)** 分别给出前向与反向不成为通信瓶颈时 $N_{\text{TP}}$ 的上限不等式。

### 8.5 2D 并行（FSDP + TP）分析

构建 $N = N_{\text{TP}} \times N_{\text{FSDP}}$ 二维设备网格，每台设备 $(i, j)$ 持有分片权重 $W_1^{(i,j)}, W_2^{(i,j)} \in \mathbb{R}^{(D/N_{\text{FSDP}}) \times (D_{\text{FF}}/N_{\text{TP}})}$ 与 $W_3^{(i,j)} \in \mathbb{R}^{(D_{\text{FF}}/N_{\text{TP}}) \times (D/N_{\text{FSDP}})}$，以及批切片输入 $x^{(j)} \in \mathbb{R}^{(B/N_{\text{FSDP}}) \times D}$。前向流程如下：

$$W_k^{(i)} = \text{all-gather}\!\left(\{W_k^{(i,j)}\}_{j=0}^{N_{\text{FSDP}}-1}\right) \quad (k=1,2,3) \tag{52–54}$$

$$x_1^{(i,j)} = x^{(j)} W_1^{(i)}, \quad x_2^{(i,j)} = x^{(j)} W_2^{(i)}, \quad z^{(i,j)} = f(x_1^{(i,j)}) * x_2^{(i,j)}, \quad y^{(i,j)} = z^{(i,j)} W_3^{(i)} \tag{55–58}$$

$$y^{(j)} = \text{all-reduce}\!\left(\{y^{(i,j)}\}_{i=0}^{N_{\text{TP}}-1}\right) \tag{59}$$

> **Problem (fsdp_tp_calcs)：2D 并行计算与通信上限（6 分）**
>
> 针对上述 2D 并行的**前向传播**：
> - **(a)** 单卡需要多少 FLOPs？
> - **(b)** 若 FSDP 轴通信与 TP 轴通信可完全重叠（独立网络资源），总通信时间为两轴耗时之最大值 $\max(T_{\text{FSDP}}, T_{\text{TP}})$，写出通信时间表达式。
> - **(c)** 在通信轴可重叠条件下，取最优 $(N_{\text{TP}}, N_{\text{FSDP}})$ 配置时，总卡数 $N = N_{\text{TP}} N_{\text{FSDP}}$ 最大可扩展到多大而不受限于通信？（给出不等式与推导。）
> - **(d)** 若 FSDP 轴与 TP 轴共享同一网络资源而**无法重叠**（总通信时间为两轴之和），在最优 $(N_{\text{TP}}, N_{\text{FSDP}})$ 连续配比（无需取整）下，$N$ 的通信瓶颈上限是多少？（给出不等式与推导。）

---

## 9. 8B 模型 B200 排行榜（Leaderboard）

Assignment 2 排行榜挑战在 **2 张 NVIDIA B200 GPU** 上压榨 8B 模型长上下文完整训练步的极限墙钟时间（Wall-clock time）。要求保持模型数学输入输出等价（BF16 + 因果掩码），且从空 PyTorch / Triton 缓存启动的总评测运行时间不得超过 10 分钟（需谨慎控制 `torch.compile` 与 Triton Autotune 搜索空间）。

### 9.1 排行榜配置与基准测试代码

```python
class Config:
    ctx_len = 32768
    vocab_size = 151936
    d_model = 4096
    d_ff = 11008
    num_layers = 34
    num_heads = 32
    torch_dtype = torch.bfloat16
    is_causal = True
    batch_size = 2

cfg = Config()

def test_timing_forward_backward():
    labels, targets = torch.randint(high=cfg.vocab_size, size=(2, cfg.batch_size, cfg.ctx_len))
    model = BasicsTransformerLM(Config())
    optimizer = AdamW(model.parameters())

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        res = model(labels)
        loss = cross_entropy(res, targets).sum()
        loss.backward()
        optimizer.step()

    timing_results = triton.testing.do_bench(train_step, rep=30_000, warmup=10_000)
    print(timing_results)
```

### 9.2 官方推荐优化方向

1. **Triton Autotune 调优**：为核函数调优分块大小及编译参数。
2. **融合 AdamW（Fused AdamW）**：消除参数循环内的多核启动与 HBM 往返开销。
3. **融合 LM Head 与 Cross-Entropy**：基础实现会物化 `[2, 32768, 151936]` 完整 Logits（仅此一张张量即占近 **19.9 GB** 显存），直接手写融合 LM Head + 交叉熵（含直接计算反向梯度）可大幅削减峰值显存与带宽消耗。
4. **全面升级 FlashAttention-2**：
   - 使用 Triton 实现完整双遍历反向核函数（第 4.4.1 节 Algorithm 2），避免原子操作；
   - 因果掩码下对严格上三角全零分块直接**提前终止 / 跳过计算**；
   - 将完全无需掩码的下三角块与对角线带掩码块拆分为两条独立路径，无掩码块免去索引比较开销；
   - 在 Hopper 及更新架构（含 B200 Blackwell）上利用 **TMA（Tensor Memory Accelerator）** 进行异步硬件张量加载。
5. **按需激活检查点**：仅在显存受限时对最必要区域启用重计算。

> **Problem (leaderboard)：排行榜极速训练步挑战（10 分）**
>
> 在 2 张 B200 GPU（`batch_size = 2, ctx_len = 32768`）上击败 **10 秒** 朴素基线，提交至 `github.com/stanford-cs336/assignment2-systems-leaderboard` 并报告最佳单步墙钟时间（前 5–10 名将接受严格正确性与性能复验）。
