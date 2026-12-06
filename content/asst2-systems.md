> **CS336 Assignment 2 (systems): Systems and Parallelism** · Version 26.1.3 · CS336 Staff · Spring 2026

## 1. 作业概览（Assignment Overview）

在本次作业中，你将获得提升单张 GPU 训练速度并将训练扩展到多张 GPU 的工程实践经验。

### 1.1 你将实现的内容

1. 基准测试与性能剖析框架（Benchmarking and profiling harness）
2. 激活检查点（Activation checkpointing）
3. FlashAttention-2 Triton 核函数（Flash Attention 2 Triton kernel）
4. 分布式数据并行训练（Distributed data parallel training）
5. 优化器状态切分（Optimizer state sharding）
6. 全切分数据并行训练（Fully sharded data parallel training）

### 1.2 代码库结构

本作业的代码与说明文档发布在 GitHub：

`github.com/stanford-cs336/assignment2-systems`

请使用 Git 克隆该仓库。若后续有任何更新，课程组会发布通知，届时可通过 `git pull` 拉取最新版本。

1. `cs336-basics/`：在本次作业中，你将对作业一构建的部分组件进行性能剖析。该目录包含作业一的官方参考实现，内有 `cs336-basics/pyproject.toml` 与 `cs336-basics/cs336_basics` 包。如果你想使用自己在作业一中实现的模型，可以修改根目录的 `pyproject.toml` 文件，使其指向你自己的包。
2. `/`：`cs336-systems` 根目录。其中已预置名为 `cs336_systems` 的空模块。该模块内部目前没有任何代码，你可以从零开始自由组织实现。
3. `tests/*.py`：该目录包含所有必须通过的测试用例。这些测试会调用 `tests/adapters.py` 中定义的钩子函数，你需要实现对应的适配器（Adapter），将你的代码接入测试套件。自行补充测试或临时修改测试代码有助于调试，但最终提交的实现必须通过原始提供的完整测试套件。
4. `README.md`：包含关于预期目录结构的更详细说明，以及环境配置的基础指引。

### 1.3 提交方式

你需要在 Gradescope 提交以下两份文件：

- `writeup.pdf`：回答全部书面问题，请规范排版你的作答。
- `code.zip`：包含你编写的全部代码。

运行 `test_and_make_submission.sh` 脚本即可生成 `code.zip` 文件。

---

## 2. 性能剖析与基准测试（Profiling and Benchmarking）

在作业的第一部分，我们将探索如何优化 Transformer 模型的性能，从而尽可能高效地利用 GPU。我们先对模型进行性能剖析，弄清前向与反向传播过程中时间与显存消耗在何处，再通过自定义 GPU 核函数优化自注意力（Self-Attention）算子，使其运行速度超越常规 PyTorch 实现。在作业的后续部分，我们将利用多张 GPU，并深入理解如何在集群上训练模型。

### 2.1 性能剖析（Profiling）

在动手做任何优化之前，先剖析程序以明确资源（例如时间与显存）的去向至关重要。否则，我们很可能会去优化那些在总时间或总显存中占比微乎其微的部分，最终无法获得可观测的端到端性能提升。

我们将搭建三条性能评估路径：

1. 使用 Python 标准库对前向与反向传播进行简洁的端到端基准计时；
2. 使用 NVIDIA Nsight Systems 工具进行计算剖析，观察时间在 CPU 与 GPU 各个操作上的分布；
3. 显存剖析（Memory profiling）。

#### 2.1.1 环境准备：导入作业一的 Transformer 模型

首先确认你能够顺利加载上一个作业的模型。在作业一中，我们将模型封装为 Python 包，以便后续直接导入。我们在 `./cs336-basics` 目录下提供了模型的参考实现，并在 `pyproject.toml` 中完成了路径指向。像往常一样运行 `uv run [command]` 时，`uv` 会自动定位这个本地 `cs336-basics` 包。如果你希望使用自己的模型实现，只需修改 `pyproject.toml` 指向你的包即可。

你可以通过以下命令验证模型是否可以正常导入：

```sh
$ uv run python
Using CPython 3.13.13
Creating virtual environment at: /path/to/uv/env/dir
Built cs336-systems @ file:///path/to/systems/dir
Built cs336-basics @ file:///path/to/basics/dir
Installed 78 packages in 168ms
Python 3.13.13 (main, Apr 7 2026, 20:49:46) [Clang 22.1.1 ] on linux
Type "help", "copyright", "credits" or "license" for more information.
>>> import cs336_basics
...
```

至此，作业一的相关模块均已可用（例如，可以通过 `import cs336_basics.model` 导入 `model.py`）。

#### 2.1.2 模型规模配置（Model Sizing）

贯穿本次作业，我们都会对不同规模的模型进行基准测试与剖析，以更清晰地把握性能表现。为理解规模扩大带来的变化，我们将采用并引用下表中的模型配置。除排行榜部分外，所有模型均使用词表大小 `10,000` 和批大小（Batch Size）`4`，并改变上下文长度（Context Length）。本次作业（以及后续作业）需要以表格和图表形式呈现大量实验结果，强烈建议用代码自动生成文档表格，因为在 LaTeX 或 Typst 中手动排版表格十分繁琐。可以使用 `pandas.DataFrame.to_latex()` 与 `pandas.DataFrame.to_typst()`，或基于你偏好的表格数据结构自行编写生成函数。

| 规模（Size） | `d_model` | `d_ff` | `num_layers` | `num_heads` |
| :--- | :---: | :---: | :---: | :---: |
| `small` | 768 | 3072 | 12 | 12 |
| `medium` | 1024 | 4096 | 24 | 16 |
| `large` | 1280 | 5120 | 36 | 20 |
| `xl` | 2560 | 10240 | 32 | 32 |
| `10B` | 4608 | 12288 | 50 | 36 |

*表 1：不同规模模型的超参数规格（主要基于 GPT-2 配置）。除非另有说明，均使用上下文长度 `512`。*

#### 2.1.3 端到端基准测试（End-to-End Benchmarking）

现在我们编写一个基础性能评估脚本。由于后续会测试模型的多种变体（切换精度、替换网络层等），通过命令行参数让脚本支持这些变体将在后续实验中大幅节省时间。

首先从最简单的剖析入手：对模型的前向传播、反向传播以及优化器更新步计时。因为这里仅测量速度与显存，直接使用随机权重和随机数据即可。

性能测量存在许多微妙之处，一些常见陷阱会导致测得的数据并非我们真正关心的指标。对 GPU 代码做基准测试时，一个关键注意事项是 **CUDA 调用是异步的**（Asynchronous）。当你调用一个 CUDA 核函数（例如 `torch.matmul`）时，PyTorch 函数调用会立刻将控制权返回给 Python 代码，并不会等待矩阵乘法在 GPU 上执行完毕。这种机制允许 CPU 提前运行并调度后续操作，而 GPU 同时完成矩阵乘法，带来巨大的性能收益；但另一方面，朴素地测量 `torch.matmul` 返回耗时并不能反映 GPU 实际运行矩阵乘法的时间。在 PyTorch 中，调用 `torch.cuda.synchronize()` 可以等待所有已调度的 GPU 核函数执行完成，从而获得准确的 CUDA 核函数运行时间。这里的“同步”指的是将 CPU 运行时与 GPU 运行时同步。基于此，我们来构建基础剖析设施。

> **Problem (`benchmarking_script`)：基准测试脚本（4 分）**
>
> **(a)** 编写一个脚本，对模型的前向传播、反向传播和优化器步执行基础端到端基准测试。脚本需支持以下功能：
> - 根据给定超参数（如层数等）初始化模型；
> - 生成一个随机数据批次；
> - 先运行 $w$ 步预热（Warm-up，在开始计时之前执行），随后计时执行 $n$ 步（根据命令行参数，支持仅前向、前向加反向，或前向加反向再加优化器更新步）。计时可使用 Python `timeit` 模块（例如调用 `timeit` 函数，或使用 `timeit.default_timer()`，它提供系统最高分辨率时钟，比 `time.time()` 更适合作为基准测试默认计时器）；
> - 每步结束后调用 `torch.cuda.synchronize()`。
>
> **交付物**：一个可根据给定超参数初始化 `basics` Transformer 模型、创建随机数据批次，并分别对仅前向、前向加反向、以及包含优化器步的完整训练步进行计时的脚本。
>
> **(b)** 对第 2.1.2 节表 1 中描述的各模型规模，测量前向、反向和优化器步耗时。使用 5 步预热，在 10 步测量中计算耗时的均值与标准差。一次前向传播耗时多久？一次反向传播耗时多久？各次测量的波动较大，还是标准差很小？
>
> **交付物**：1–2 句话的回复，给出你的计时结果。
>
> **(c)** 基准测试的一个常见陷阱是省略预热步骤。在不执行预热步的情况下重复上述分析。这对结果有何影响？你认为原因是什么？再尝试仅使用 1 步或 2 步预热运行脚本，为什么结果仍可能不同？
>
> **交付物**：2–3 句话的回复。

#### 2.1.4 Nsight Systems 性能剖析器（Nsight Systems Profiler）

端到端基准测试无法告诉我们模型在前向与反向传播期间究竟将时间和显存花在了何处，因此难以暴露具体的优化机会。为了解程序在每个组件（如函数）上消耗的时间，我们需要使用性能剖析器（Profiler）。执行剖析器通过在函数开始与结束处插入监控点来插桩代码，从而提供函数级别的精细执行统计信息（如调用次数、平均耗时、累计耗时等）。

标准 Python 剖析器（如 `cProfile`）无法剖析 CUDA 核函数，因为这些核函数在 GPU 上异步执行。好在 NVIDIA 提供了可通过命令行 `nsys` 调用的剖析器。建议从系统包管理器或 NVIDIA 官方下载页安装最新版本。在本部分，你将使用 `nsys` 分析 Transformer 模型的运行耗时。

使用 `nsys` 非常直接：只需在上一节的 Python 脚本命令前加上 `nsys profile`。例如，对 `benchmark.py` 进行基础剖析的命令如下：

```sh
$ uv run nsys profile -- python benchmark.py
```

随后可以在本地使用 **NVIDIA Nsight Systems** 桌面应用查看生成的剖析文件。在剖析视图的 `CUDA API` 行中选中某个 CPU 端的 CUDA API 调用，界面会自动在 `CUDA HW` 行中高亮显示其对应的全部 GPU 核函数执行记录。

一次更全面的剖析命令示例如下：

```sh
$ uv run nsys profile --trace=cuda,cudnn,cublas,osrt,nvtx --pytorch=functions-trace,autograd-shapes-nvtx --cudabacktrace=all --python-backtrace=cuda --gpu-metrics-devices=0 -- python benchmark.py
```

*图 1（原文档 Figure 1）：一份详尽的 Nsight Systems 追踪时间线（展示 CPU 端 NVTX / CUDA API 与 GPU 端 CUDA HW 核函数及硬件指标的对应关系）。*

在上述命令中，`--trace` 指定要记录的 API 集合；`--pytorch` 在模块调用与 Autograd 过程中自动插入 NVTX 标签；`--cudabacktrace` 与 `--python-backtrace` 提供更完整的调用栈回溯，便于查明某个核函数是从哪一行代码触发的；`--gpu-metrics-devices` 指定要采集利用率的 GPU 设备编号。

为运行过程开启剖析并非零开销，它会使整体执行变慢，因此通常只应启用当前分析确实需要的功能。特别是，当不需要调用栈回溯时，建议移除 `--cudabacktrace=all` 和 `--python-backtrace=cuda`，因为这两项的额外开销极为显著。

我们鼓励你尝试 `nsys profile` 的各种命令行选项，熟悉它的能力。你还可以用 **NVTX 区间**（NVTX ranges）标注自己的代码，这些区间会以时间块的形式出现在剖析结果的 NVTX 行中，囊括其内部所有 CUDA API 调用及关联的 GPU 核函数执行。特别地，你应当借助 NVTX 区间忽略基准脚本中的预热步骤（通过 `--nvtx-capture` 过滤指定的 NVTX 标签）。你还可以隔离出分别属于前向传播与反向传播的核函数，甚至如下例所示，将自注意力层内部不同阶段的核函数逐一拆分标注：

```python
...
import torch.cuda.nvtx as nvtx

@nvtx.range("scaled dot product attention")
def annotated_scaled_dot_product_attention(
    ... # Q, K, V, mask
):
    ...
    with nvtx.range("computing attention scores"):
        ... # compute attention scores between Q and K
    with nvtx.range("computing softmax"):
        ... # compute softmax of attention scores
    with nvtx.range("final matmul"):
        ... # compute output projection
    return ...
```

在基准测试脚本中，你可以按如下方式将原始实现热替换为带标注的版本：

```python
cs336_basics.model.scaled_dot_product_attention = annotated_scaled_dot_product_attention
```

最后需要注意，`torch.compile` 会使时间与资源归因到具体源码位置变得困难。在实际分析时，你可能需要有选择地对代码的不同部分套用或剥离 `torch.compile` 与 NVTX 标注，以准确将耗时与资源占用归因到源码对应位置。

> **Problem (`nsys_profile`)：Nsight Systems 剖析（5 分）**
>
> 从表 1 中任选两种模型规模，并选取三个大于 `128` 的 2 的幂次上下文长度（其中最大长度应为显存能够容纳的最长上下文），使用 `nsys` 剖析前向传播、反向传播与优化器步。挑选你认为最值得观察的配置组合，并对每份剖析结果回答以下问题：
>
> **(a)** 你的前向传播总耗时是多少？这与此前使用 Python 标准库测得的结果是否一致？
>
> **交付物**：1–2 句话的回复。
>
> **(b)** 在前向传播期间，累计 GPU 耗时最长的 CUDA 核函数是哪一个？在单次前向传播中该核函数被调用了多少次？当你同时执行前向与反向传播时，累计耗时最长的核函数是否仍然是同一个？（提示：查看 `Stats System View` 下的 `CUDA GPU Kernel Summary`，并利用 NVTX 区间过滤来确认模型的哪些部分触发了哪些核函数。）
>
> **交付物**：1–2 句话的回复。
>
> **(c)** 尽管绝大多数浮点运算（FLOPs）都发生在矩阵乘法中，但你会发现仍有若干其他核函数占据了不可忽视的总运行时间。在前向传播中，除矩阵乘法之外，还有哪些核函数占据了可观的 CUDA 运行时间？
>
> **交付物**：1–2 句话的回复。
>
> **(d)** 使用你实现的 AdamW 剖析一个完整训练步（即前向传播、计算损失并运行反向传播，最后执行优化器更新步，与实际训练一致）。与仅做推理（仅前向传播）相比，矩阵乘法所占的时间比例如何变化？其他核函数又如何变化？
>
> **交付物**：1–2 句话的回复。
>
> **(e)** 比较前向传播期间自注意力层内 Softmax 操作与矩阵乘法操作的运行时间。两者运行时间的差异与两者 FLOPs 的差异相比如何？
>
> **交付物**：1–2 句话的回复。

#### 2.1.5 混合精度（Mixed Precision）

到目前为止，我们一直使用 FP32 精度运行——所有模型参数与激活值的数据类型均为 `torch.float32`。然而，现代 NVIDIA GPU 配备了专门用于加速低精度矩阵乘法的硬件核心（**Tensor Cores**）。例如，NVIDIA B200 规格表显示，其 FP32 最大吞吐为 `80 TFLOPS`，而 FP16（半精度浮点数）或 BF16（`bfloat16`）的最大吞吐则高达惊人的 `2500 TFLOPS`。因此，采用更低精度的数据类型能够显著加速训练与推理。

然而，简单粗暴地将整个模型转换为低精度格式可能会导致模型精度下降。例如，实践中许多梯度值过小，无法在 FP16 中表示，因此在朴素 FP16 训练中会被下溢清零。为缓解这一问题，FP16 训练通常采用**损失缩放**（Loss Scaling）——直接将损失乘以一个缩放因子，放大梯度幅值以避免下溢为零。此外，FP16 的动态范围远小于 FP32，容易引发上溢，表现为损失变成 `NaN`。全 `bfloat16` 训练通常更加稳定（因为 BF16 拥有与 FP32 相同的动态范围），但与 FP32 相比仍可能影响模型的最终收敛表现。

为了在保证数值稳定性的同时获得低精度加速，业界普遍采用**混合精度训练**（Mixed-Precision Training）。在 PyTorch 中，这一机制通过 `torch.autocast` 上下文管理器实现：某些算子（如矩阵乘法）以低精度数据类型执行，而另一些需要完整 FP32 动态范围的算子（如累加与归约）则保持原精度。例如，以下代码会自动识别前向传播中适合降精度的操作，并将其转换为指定数据类型：

```python
model: torch.nn.Module = ... # e.g. your Transformer model
dtype: torch.dtype = ... # e.g. torch.bfloat16
x: torch.Tensor = ... # input data

with torch.autocast(device_type="cuda", dtype=dtype):
    y = model(x)
```

如前所述，即便参与累加的张量本身已经被降精度，将累加过程保持在更高精度通常是明智之举。下面这个练习有助于建立这一直觉。

> **Problem (`mixed_precision_accumulation`)：混合精度累加（1 分）**
>
> 运行以下代码，并评述各段输出的数值精度：
>
> ```python
> s = torch.tensor(0,dtype=torch.float32)
> for i in range(1000):
>     s += torch.tensor(0.01,dtype=torch.float32)
> print(s)
>
> s = torch.tensor(0,dtype=torch.float16)
> for i in range(1000):
>     s += torch.tensor(0.01,dtype=torch.float16)
> print(s)
>
> s = torch.tensor(0,dtype=torch.float32)
> for i in range(1000):
>     s += torch.tensor(0.01,dtype=torch.float16)
> print(s)
>
> s = torch.tensor(0,dtype=torch.float32)
> for i in range(1000):
>     x = torch.tensor(0.01,dtype=torch.float16)
>     s += x.type(torch.float32)
> print(s)
> ```
>
> **交付物**：2–3 句话的回复。

接下来我们先在一个玩具模型上应用混合精度以建立直觉，然后将其集成到基准测试脚本中。

> **Problem (`benchmarking_mixed_precision`)：混合精度基准测试（2 分）**
>
> **(a)** 考虑如下模型：
>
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
>
> 假设我们在 GPU 上训练该模型，且模型参数初始精度为 FP32。现在使用 FP16 进行自动混合精度（`autocast`）训练。请指出以下各项的数据类型：
> - `autocast` 上下文中的模型参数；
> - 第一层前馈层（`ToyModel.fc1`）的输出；
> - 层归一化（`ToyModel.ln`）的输出；
> - 模型预测的 logits；
> - 损失值（loss）；
> - 模型的梯度。
>
> **交付物**：列出上述每个组件对应的数据类型。
>
> **(b)** 你应该已经观察到，FP16 混合精度 `autocast` 对层归一化（LayerNorm）的处理方式不同于前馈层。层归一化中的哪些部分对混合精度敏感？如果我们改用 BF16 而非 FP16，是否仍需对层归一化区别对待？为什么？
>
> **交付物**：2–3 句话的回复。
>
> **(c)** 修改你的基准测试脚本，支持通过选项开启 BF16 混合精度运行模型。对第 2.1.2 节中描述的每种语言模型规模，分别在全精度和混合精度下测量前向与反向传播耗时。对比全精度与混合精度的结果，并评述随着模型规模变化出现的趋势。提示：可以使用空操作上下文管理器 `nullcontext`。
>
> **交付物**：2–3 句话的回复，附实测耗时与分析评论。

#### 2.1.6 显存剖析（Profiling Memory）

此前我们一直关注计算性能。现在转向语言模型训练与推理中的另一项核心资源：**显存**（Memory）。PyTorch 内置了功能强大的显存剖析器，能够按时间顺序追踪每一次显存分配。

要启用显存剖析器，可按如下方式修改基准测试脚本：

```python
... # warm-up phase in your benchmarking script

# Start recording memory history.
torch.cuda.memory._record_memory_history(max_entries=1000000)

... # what you want to profile in your benchmarking script

# Save a pickle file to be loaded by PyTorch's online tool.
torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")

# Stop recording history.
torch.cuda.memory._record_memory_history(enabled=None)
```

该脚本会输出 `memory_snapshot.pickle` 文件，你可以将其加载到 PyTorch 官方在线可视化工具 `pytorch.org/memory_viz` 中。该工具不仅展示整体显存占用时间线，还会呈现每一笔单独的显存分配记录、占用大小以及触发该分配的完整调用栈。只需在浏览器中打开上述链接，然后将 pickle 文件拖拽到页面中即可查看。

现在，使用 PyTorch 显存剖析器分析模型的显存使用情况。

> **Problem (`memory_profiling`)：显存剖析（4 分）**
>
> 对表 1 中的 `xl` 模型，在上下文长度 `128` 和 `2048` 下，剖析包含前向传播、反向传播与优化器步的完整训练步。
>
> **(a)** 为你的剖析脚本添加一个选项，以通过显存剖析器运行模型（建议复用已有基础设施，如开启混合精度、加载指定规模模型等）。运行脚本，分别获取 `xl` 模型在仅推理（仅前向传播）与完整训练步两种模式下的显存剖析结果。你的显存时间线呈现出怎样的形态？能否仅凭看到的显存峰值判断当前处于哪个执行阶段？
>
> **交付物**：来自 `memory_viz` 工具的两张 `xl` 模型“Active memory timeline”截图（一张仅前向传播，一张完整训练步含前向、反向与优化器步），以及 2–3 句话的回复。
>
> **(b)** 在每个上下文长度下，仅做前向传播时的峰值显存占用是多少？执行完整训练步时的峰值显存占用又是多少？
>
> **交付物**：一张表格，每个上下文长度给出这两个数值。
>
> **(c)** 测量 `xl` 模型在启用混合精度时，仅前向传播和完整训练步的峰值显存占用。混合精度是否显著改变了显存使用量？
>
> **交付物**：2–3 句话的回复。
>
> **(d)** 考虑 `xl` 模型。在参考超参数下，Transformer 残差流（Residual Stream）中单个激活张量在单精度（FP32）下占用多大显存？请以 MiB 为单位给出结果（即字节数除以 $1024^2$）。
>
> **交付物**：1–2 句话的回复，附推导过程。
>
> **(e)** 仔细查看 `xl` 模型执行前向传播时，在 `pytorch.org/memory_viz` 中显示的“Active Memory Timeline”。当你调低“Detail”滑块级别时，工具会隐藏最小的分配记录（例如将“Detail”设为 `10%` 仅显示最大的 10% 分配）。图中显示的最大几笔显存分配分别有多大？查阅它们的调用栈，能否指出这些分配来自代码中的何处？
>
> **交付物**：1–2 句话的回复。
>
> **(f)** Nsight Systems 同样提供了显存剖析参数，可与先前的 Nsight 参数组合使用，以观察模型生命周期各阶段发生的显存分配。利用 PyTorch 提供的 NVTX 标签，确定模型中单个 `TransformerBlock` 为反向传播保存了多少显存（这些张量通常被称为残差，residuals）。列出贡献最大的 5 个操作，以及它们在总保存显存中的占比。
>
> 在反向传播期间，所有这些保存的张量都会被释放，但与此同时会产生新的梯度张量。根据你在剖析中看到的前向传播分配量，以及反向传播期间每个 `TransformerBlock` 的显存净变化量，计算单个 `TransformerBlock` 产生的梯度张量共占用多少显存。这一结果是否符合你的预期？
>
> **交付物**：Nsight Systems 截图及 1–2 段分析回复。

---

## 3. 单卡显存优化（Single-GPU Memory）

作业的后半部分将探讨跨多张 GPU 切分张量的技术，但即便在单卡训练中，同样存在行之有效的显存优化手段。其中最常见的是**梯度检查点**（Gradient Checkpointing，又称**激活检查点**，Activation Checkpointing）。

### 3.1 Autograd 残差张量（Autograd Residuals）

回顾反向传播原理：为了对模型执行反向传播，必须保留前向传播中产生的激活值。虽然某些算子显然需要保存输入，但默认情况下，PyTorch 实际保存的张量往往比你预想的要多得多。这些为反向传播保存的张量被称为“残差”（residuals）或“已保存张量”（saved tensors）。

我们先深入观察网络内部到底保存了哪些张量。从看似简单的 `RMSNorm` 函数（为简洁起见采用纯 FP32）出发，为 Autograd 保存和读取张量的时机挂载钩子（Hooks）：

```python
import torch
from torch import nn

x = torch.randn((4, 512, 2560), requires_grad=True)

class RMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        device=None,
    ):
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

运行结果令人担忧——系统保存了数量可观的张量，其中好几个都达到完整激活张量的尺寸：

```text
$ uv run scripts/autograd_experiment.py
Saving residual: shape=torch.Size([4, 512, 2560]), dtype=torch.float32, grad_fn=None
Saving residual: shape=torch.Size([4, 512, 1]), dtype=torch.float32, grad_fn=<RsqrtBackward0 object at 0x7f7dd319b5e0>
Saving residual: shape=torch.Size([4, 512, 1]), dtype=torch.float32, grad_fn=<RsqrtBackward0 object at 0x7f7dd319b5e0>
Saving residual: shape=torch.Size([4, 512, 2560]), dtype=torch.float32, grad_fn=None
Saving residual: shape=torch.Size([4, 512, 2560]), dtype=torch.float32, grad_fn=<MulBackward0 object at 0x7f7dd319b5e0>
Saving residual: shape=torch.Size([2560]), dtype=torch.float32, grad_fn=None
Loading residual: shape=torch.Size([4, 512, 2560]), dtype=torch.float32, grad_fn=<MulBackward0 object at 0x7f7cf14e6740>
Loading residual: shape=torch.Size([2560]), dtype=torch.float32, grad_fn=None
Loading residual: shape=torch.Size([4, 512, 1]), dtype=torch.float32, grad_fn=<RsqrtBackward0 object at 0x7f7cf14e6740>
Loading residual: shape=torch.Size([4, 512, 2560]), dtype=torch.float32, grad_fn=None
Loading residual: shape=torch.Size([4, 512, 1]), dtype=torch.float32, grad_fn=<RsqrtBackward0 object at 0x7f7cf14e6740>
Loading residual: shape=torch.Size([4, 512, 2560]), dtype=torch.float32, grad_fn=None
```

#### 3.1.1 算子融合（Operator Fusion）

在这个例子中，问题显然在于算子的拆分粒度过细。我们希望有一个单一算子，直接接收 `RMSNorm` 权重和输入激活并吐出输出，且在反向传播中也作为一个整体单元执行。这正是**核函数融合**（Kernel Fusion）的重要动机之一。由于 `RMSNorm` 的计算结构相当规整，我们甚至可以直接用 `torch.compile` 自动完成融合：

```python
...
ln = torch.compile(RMSNorm(x.shape[-1]))
with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
    y = ln(x)
    y.sum().backward()
```

融合后的输出显著改善：

```text
Saving residual: shape=torch.Size([4, 512, 2560]), dtype=torch.float32, grad_fn=None
Saving residual: shape=torch.Size([2560]), dtype=torch.float32, grad_fn=None
Saving residual: shape=torch.Size([4, 512, 1]), dtype=torch.float32, grad_fn=None
Loading residual: shape=torch.Size([4, 512, 2560]), dtype=torch.float32, grad_fn=None
Loading residual: shape=torch.Size([2560]), dtype=torch.float32, grad_fn=None
Loading residual: shape=torch.Size([4, 512, 1]), dtype=torch.float32, grad_fn=None
```

现在，我们只需为反向传播保存唯一一个完整尺寸的激活张量——即 `RMSNorm` 函数的输入。同时请注意，张量加载顺序不再是保存顺序的逆序，且每个残差张量都不再附带 `grad_fn` 依赖——PyTorch 已经把整个 `RMSNorm` 视为一个不可分割的单一函数。

### 3.2 激活检查点（Activation Checkpointing）

算子融合固然有效，但在节省显存方面仍有上限。例如，我们对 `xl` 规模的单个 `TransformerBlock` 进行融合测试：

```python
import torch
from cs336_basics.model import RotaryEmbedding, TransformerBlock

# num_layers for this model is 32
d_model, d_ff, num_heads, context_length = 2560, 10240, 16, 2048
block = TransformerBlock(
    d_model=d_model,
    d_ff=d_ff,
    num_heads=num_heads,
    positional_encoder=RotaryEmbedding(dim=d_model // num_heads, context_length=context_length),
)
# Fuse as much torch.compile will allow
block = torch.compile(block, fullgraph=True)
x = torch.randn((4, context_length, d_model), requires_grad=True)
...
# Now logs the number of bytes saved
total_size_bytes = 0
def pack_hook(t):
    if isinstance(t, torch.nn.Parameter): # Skip logging parameters to avoid double counting
        return t
    global total_size_bytes
    shape, dtype, grad_fn = t.shape, t.dtype, t.grad_fn
    total_size_bytes += t.numel() * t.element_size()
    print(f"Saving residual: {shape=}, {dtype=}, {grad_fn=}")
    return t
...
# Run forward pass, saving for backward
with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
    y = block(x)
print(f"Total size of saved tensors in single TransformerBlock: {total_size_bytes / (1024**2):.2f} MiB")
```

脚本打印出单个块为反向传播保存的显存总量：

```text
...
Total size of saved tensors in single TransformerBlock: 3651.31 MiB
```

每一层就占用了 `3.6 GiB`！如果模型所有 32 层都这样保存，仅用于反向传播的激活张量就高达 `114 GiB`。诚然，注意力操作的残差中存在大量浪费（我们将在第 4 节解决这一问题），但即便修复了注意力残差，激活显存依然会随批大小、序列长度和嵌入维度线性增长。

#### 3.2.1 重计算（Recomputation）

与其留存生成的每一个中间张量，我们可以只周期性地保存若干检查点（Checkpoints），并在需要时重新计算检查点之间的中间结果。PyTorch 提供了简洁的接口 `torch.utils.checkpoint.checkpoint`，它接收一个函数及该函数的参数，并按如下方式改写该函数的执行行为：

1. **在前向传播中**：
   1. 保存传入该函数的输入值；
   2. 抑制函数内部前向传播过程中的中间张量保存。
2. **在反向传播中**：
   1. 前置一步重计算（Recomputation），从先前保存的输入重新运行前向传播，并在此次重算中保存反向所需的中间值；
   2. 执行反向传播，随后释放全部中间张量。

在连续运行 4 个 `TransformerBlock` 的简单场景下，不加检查点时显存如预期那样线性累加：

```python
...
def four_blocks(x):
    x = block(x)
    x = block(x)
    x = block(x)
    x = block(x)
    return x

with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
    y = four_blocks(x)
print(f"Total size of saved tensors in four TransformerBlocks: {total_size_bytes / (1024**2):.2f} MiB")
```

```text
Total size of saved tensors in four TransformerBlocks: 14605.25 MiB
```

而应用梯度检查点后：

```python
from torch.utils.checkpoint import checkpoint

def two_blocks(x):
    x = block(x)
    x = block(x)
    return x

def four_blocks_checkpoint(x):
    # checkpoint throws out all the saved tensors until the backward pass
    # when getting to the checkpointed block in the backward pass,
    # it reruns a forward pass to produce the saved tensors,
    # then completes normal backward pass.
    x = checkpoint(two_blocks, x, use_reentrant=False)
    x = checkpoint(two_blocks, x, use_reentrant=False)
    return x

with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
    y = four_blocks_checkpoint(x)
print(f"Total size of saved tensors in four TransformerBlocks with checkpointing: {total_size_bytes / (1024**2):.2f} MiB")
```

```text
Saving residual: shape=torch.Size([0]), dtype=torch.float32, grad_fn=None
Saving residual: shape=torch.Size([4, 2048, 2560]), dtype=torch.float32, grad_fn=None
Saving residual: shape=torch.Size([0]), dtype=torch.float32, grad_fn=None
Saving residual: shape=torch.Size([4, 2048, 2560]), dtype=torch.float32, grad_fn=<torch.autograd.function.CompiledFunctionBackward object at 0x7aa0657a19d0>
Total size of saved tensors in four TransformerBlocks with checkpointing: 160.00 MiB
```

请务必记住，检查点并未凭空消灭显存占用，而是将显存消耗拆解成了两类：一类是我们在每个 `checkpoint` 调用入口处长期保存、用于重计算的**检查点本身**（长生命周期存储）；另一类是在反向传播中对单个检查点块执行重计算时临时生成的**短期显存**（用于支撑该块的反向传播）。由于核心目标是压低**峰值显存占用**，我们需要在“长期保存的检查点显存”与“重计算单个块时物化的完整残差显存”之间寻找平衡：设置的检查点越多，单个块内物化的残差显存就越小，但检查点本身占用的长期显存就越大。

在上述示例中，显然重计算阶段物化的残差显存占据主导（部分原因在于检查点输入张量本身很小），因此将平衡点向更多检查点倾斜是有益的——也就是说，应当缩小单个检查点块所包裹的范围。

调整检查点块的大小并不会改变单次重计算的总计算量；但如果我们愿意以更多计算换取更低显存，还可以使用**递归检查点**（Recursive Checkpointing），即在 `checkpoint` 调用内部嵌套另一个 `checkpoint` 调用。

> **Problem (`gradient_checkpointing`)：显存最优的梯度检查点策略（4 分）**
>
> 考虑一个由 $N$ 个相同块顺序堆叠而成的 Transformer 模型。不做任何检查点时，所有 $N$ 个块的残差同时存活，峰值激活显存为 $O(N)$。你可以自由地将前向传播的任意子集包裹在 `checkpoint` 中，包括在 `checkpoint` 调用内部嵌套其他 `checkpoint` 调用。
>
> **(a)** 若忽略计算开销，什么样的检查点策略能够最小化峰值激活显存？请描述如何组织 `checkpoint` 调用（给出伪代码或代码草图即可），并给出你的策略下峰值激活显存与计算量关于 $N$ 的渐近复杂度。假设单个块保存的残差显存远大于每次检查点调用的元数据开销。
>
> **交付物**：3–5 句话描述该策略及其渐近峰值显存（与计算复杂度），并附简短代码草图。
>
> **(b)** 考虑上文中的 `xl` 模型配置（批大小 `4`，序列长度 `2048`）。如果你的时间/算力预算只允许额外执行一步重计算（即不允许嵌套 `checkpoint` 调用），那么降低峰值显存的最佳检查点策略是什么？请实测剖析运行时的峰值显存以验证你的假设，并对比相邻更小与更大检查点块尺寸的峰值显存以确认最优性。
>
> **交付物**：3–5 句话阐述你的推理过程，并附上对应策略的实测峰值显存。

---

## 4. GPU 核函数（GPU Kernels）

### 4.1 使用 FlashAttention-2 优化注意力（Optimizing Attention with FlashAttention-2）

#### 4.1.1 PyTorch 注意力基准测试

你此前的性能剖析结果很可能表明，注意力层在显存与计算两个维度上都存在显著的优化空间。从高层来看，注意力操作由一次矩阵乘法、接一次 Softmax、再接一次矩阵乘法构成：

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\operatorname{mask}\!\left(\frac{Q K^T}{\sqrt{d_k}}\right)\right) V \tag{1}$$

朴素注意力实现必须为每个批次和注意力头保存形状为 `seq_len × seq_len` 的注意力分数矩阵。当序列很长时，该矩阵会迅速膨胀，在长输入或长输出任务中直接引发显存溢出（OOM）。我们将按照 FlashAttention-2 论文实现一个注意力核函数，通过**分块**（Tiling）计算注意力，彻底避免显式物化 `seq_len × seq_len` 的注意力分数矩阵，从而支持扩展至长得多的序列长度。

> **Problem (`pytorch_attention`)：PyTorch 注意力基准测试（2 分）**
>
> **(a)** 在不同尺度下对你的注意力实现进行基准测试。编写脚本完成以下流程：
> 1. 固定批大小为 `8`，不使用多头注意力（即移除 head 维度）；
> 2. 遍历头嵌入维度 $d_{\text{model}} \in [16, 32, 64, 128]$ 与序列长度 $[256, 1024, 4096, 8192, 16384]$ 的笛卡尔积；
> 3. 为每组尺寸创建随机输入 $Q, K, V$；
> 4. 计时运行 `100` 次注意力前向传播；
> 5. 测量反向传播开始前占用的显存，并计时运行 `100` 次反向传播；
> 6. 确保先预热，且在每次前向/反向传播后调用 `torch.cuda.synchronize()`。
>
> 视你的 GPU 显存而定，部分配置预期会出现 OOM 错误。请报告各配置的耗时（或 OOM 报错）。在什么尺寸下开始出现 OOM？选取你遇到的最小 OOM 配置之一，对其注意力的显存占用进行精确核算（可使用作业一中推导的 Transformer 显存公式）。为反向传播保存的显存如何随序列长度变化？你会采取什么措施消除这一显存开销？
>
> **交付物**：一张包含所有耗时结果的表格、你的显存占用计算推导，以及 1–2 段分析回复。

### 4.2 JIT 编译注意力的基准测试（Benchmarking JIT-Compiled Attention）

自 2.0 版本起，PyTorch 内置了强大的即时编译器（JIT Compiler），能够自动尝试对 PyTorch 函数应用一系列优化（入门介绍参见 `https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html`）。具体而言，它会动态分析计算图，尝试自动生成融合的 Triton 核函数。

PyTorch 编译器的调用接口十分简洁。例如，若要编译模型中的单个层：

```python
layer = SomePyTorchModule(...)
compiled_layer = torch.compile(layer)
```

此后 `compiled_layer` 在功能上与 `layer` 完全等价（包括其前向与反向传播）。你也可以通过 `torch.compile(model)` 编译整个 PyTorch 模型，或者编译调用了 PyTorch 算子的普通 Python 函数。

> **Problem (`torch_compile`)：Torch Compile 基准测试（2 分）**
>
> **(a)** 扩展你的注意力基准测试脚本，加入经 `torch.compile` 编译后的 PyTorch 注意力实现，在与上题 `pytorch_attention` 完全相同的配置下对比编译版与未编译版的性能。
>
> **交付物**：一张表格，对比编译版与上题未编译版注意力模块的前向与反向耗时。
>
> **(b)** 接着，在你的端到端基准测试脚本中编译整个 Transformer 模型。前向传播性能发生了怎样的变化？包含前向、反向与优化器步的完整训练流程性能又如何变化？
>
> **交付物**：一张表格，对比原始（Vanilla）与编译版 Transformer 模型的性能。

观察上述随序列长度变化的扩展特性可知，要高效处理长序列，仍需根本性的改进。即便开启 `torch.compile`，现有实现在长序列下的访存模式依然十分低效。为此，我们将用 Triton 编写 FlashAttention-2，从而对显存访问方式以及计算调度拥有更精细的掌控。

#### 4.2.1 示例：加权求和核函数（Weighted Sum）

为了介绍你需要掌握的 Triton 知识及其与 PyTorch 的互操作方式，我们先通过一个“加权求和”（Weighted Sum）核函数示例来上手。若需进一步熟悉 Triton，可参阅 Triton 官方教程；但需注意，官方教程尚未使用新的、极为便捷的**块指针**（Block Pointer）抽象，下文将详细演示该用法。

给定输入矩阵 $X$，将其每一列元素乘以列权重向量 $w$，再对每一行求和，即得到 $X$ 与 $w$ 的矩阵-向量乘积。我们先实现该操作的前向传播，再编写反向传播的 Triton 核函数。

##### 前向传播

前向传播本质上就是如下广播内积：

```python
def weighted_sum(x, weight):
    # Here, assume that x has n-dim shape [..., D], and weight has 1D shape [D]
    return (weight * x).sum(axis=-1)
```

编写 Triton 核函数时，我们让每个**程序实例**（Program Instance，可并行执行）负责计算 $x$ 的一个行分块（Tile of rows）的加权和，并将对应的标量结果写入输出张量。在 Triton 中，一个程序实例对应一个运行相同程序的线程块（Thread Block），这些线程块可在 GPU 上并行运行。核函数不直接接收张量对象，而是接收指向各张量首元素的指针，以及指示如何沿各维度移动的步幅（Strides）。

借助步幅与程序 ID（`program_id`），每个运行实例即可划分工作并加载对应的行分块（即第 $i$ 个实例处理 $x$ 的第 $i$ 个行分块）。在这个简单场景中，Triton 前向与 PyTorch 的主要区别在于显式的指针算术与显式的加载/存储操作。使用 `tl.make_block_ptr` 提供的块指针抽象可以大幅简化指针算术，代价仅仅是需要先做一点块指针初始化配置。

*图 2（原文档 Figure 2）：加权求和核函数示例（第 4.2.1 节）中的分块划分与块指针推进（`advance`）示意图。*

对照图 2 的分块与指针推进逻辑，上述加权求和的前向 Triton 核函数实现如下：

```python
import triton
import triton.language as tl

@triton.jit
def weighted_sum_fwd(
    x_ptr, weight_ptr, # Input pointers
    output_ptr, # Output pointer
    x_stride_row, x_stride_dim, # Strides tell us how to move one element in each axis of a tensor
    weight_stride_dim, # Likely 1
    output_stride_row, # Likely 1
    NUM_ROWS, D,
    ROWS_TILE_SIZE: tl.constexpr, D_TILE_SIZE: tl.constexpr, # Tile shapes must be known at compile time
):
    # Each instance will compute the weighted sum of a tile of rows of x.
    # `tl.program_id` gives us a way to check which thread block we're running in
    row_tile_idx = tl.program_id(0)

    # Block pointers give us a way to select from an ND region of memory
    # and move our selection around.
    # The block pointer must know:
    # - The pointer to the first element of the tensor
    # - The overall shape of the tensor to handle out-of-bounds access
    # - The strides of each dimension to use the memory layout properly
    # - The ND coordinates of the starting block, i.e., "offsets"
    # - The block shape to load/store at a time
    # - The order of the dimensions in memory from major to minor
    #   axes (= np.argsort(strides)) for optimizations, needed for
    #   TMA support on >=Hopper

    x_block_ptr = tl.make_block_ptr(
        x_ptr,
        shape=(NUM_ROWS, D,),
        strides=(x_stride_row, x_stride_dim),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0),
        block_shape=(ROWS_TILE_SIZE, D_TILE_SIZE),
        order=(1, 0),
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

    # Initialize a buffer to write to
    output = tl.zeros((ROWS_TILE_SIZE,), dtype=tl.float32)

    for i in range(tl.cdiv(D, D_TILE_SIZE)):
        # Load the current block pointer
        # Since ROWS_TILE_SIZE might not divide NUM_ROWS, and D_TILE_SIZE might not divide D,
        # we need boundary checks for both dimensions
        row = tl.load(x_block_ptr, boundary_check=(0, 1), padding_option="zero") # (ROWS_TILE_SIZE, D_TILE_SIZE)
        weight = tl.load(weight_block_ptr, boundary_check=(0,), padding_option="zero") # (D_TILE_SIZE,)

        # Compute the weighted sum of the row.
        output += tl.sum(row * weight[None, :], axis=1)

        # Move the pointers to the next tile.
        # These are (rows, columns) coordinate deltas
        x_block_ptr = x_block_ptr.advance((0, D_TILE_SIZE)) # Move by D_TILE_SIZE in the last dimension
        weight_block_ptr = weight_block_ptr.advance((D_TILE_SIZE,)) # Move by D_TILE_SIZE

    # Write output to the output block pointer (a single scalar per row).
    # Since ROWS_TILE_SIZE might not divide NUM_ROWS, we need boundary checks
    tl.store(output_block_ptr, output, boundary_check=(0,))
```

下面将该核函数包装进一个 PyTorch `torch.autograd.Function` 子类，使其能够与 PyTorch 无缝互操作（即接收 Tensor 作为输入、返回 Tensor，并在后续支持 Autograd 引擎的反向传播）：

```python
class WeightedSumFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        # Cache x and weight to be used in the backward pass, when we
        # only receive the gradient wrt. the output tensor, and
        # need to compute the gradients wrt. x and weight.
        D, output_dims = x.shape[-1], x.shape[:-1]

        # Reshape input tensor to 2D
        input_shape = x.shape
        x = rearrange(x, "... d -> (...) d")

        ctx.save_for_backward(x, weight)

        assert len(weight.shape) == 1 and weight.shape[0] == D, "Dimension mismatch"
        assert x.is_cuda and weight.is_cuda, "Expected CUDA tensors"
        assert x.is_contiguous(), "Our pointer arithmetic will assume contiguous x"

        ctx.D_TILE_SIZE = triton.next_power_of_2(D) // 16 # Roughly 16 loops through the embedding dimension
        ctx.ROWS_TILE_SIZE = 16 # Each thread processes 16 batch elements at a time
        ctx.input_shape = input_shape

        # Need to initialize empty result tensor. Note that these elements are not necessarily 0!
        y = torch.empty(output_dims, device=x.device)

        # Launch our kernel with n instances in our 1D grid.
        n_rows = y.numel()
        weighted_sum_fwd[(triton.cdiv(n_rows, ctx.ROWS_TILE_SIZE),)](
            x, weight,
            y,
            x.stride(0), x.stride(1),
            weight.stride(0),
            y.stride(0),
            NUM_ROWS=n_rows, D=D,
            ROWS_TILE_SIZE=ctx.ROWS_TILE_SIZE, D_TILE_SIZE=ctx.D_TILE_SIZE,
        )

        return y.view(input_shape[:-1])
```

注意，当我们以 `weighted_sum_fwd[(triton.cdiv(n_rows, ctx.ROWS_TILE_SIZE),)]` 调用 Triton 核函数时，传入的元组 `(triton.cdiv(n_rows, ctx.ROWS_TILE_SIZE),)` 定义了线程块的**启动网格**（Launch Grid）。在核函数内部，便可通过 `tl.program_id(0)` 读取当前线程块的索引。

##### 反向传播

既然编写了自定义前向核函数，我们也必须自行实现对应的反向传播函数。

在前向传播中，我们接收层的输入并计算输出；而在反向传播中，我们接收目标损失对层输出的梯度，需要反推损失对各个输入的梯度。在此例中，算子输入为矩阵 $x \in \mathbb{R}^{n \times h}$ 与权重向量 $w \in \mathbb{R}^h$。简记该算子为 $f(x, w)$，其值域为 $\mathbb{R}^n$。给定损失 $\mathcal{L}$ 对算子输出的梯度 $\nabla_{f(x, w)} \mathcal{L}$，应用多元链式法则即可得到损失对 $x$ 与 $w$ 的梯度表达式：

$$(\nabla_x \mathcal{L})_{ij} = \sum_{k=1}^{n} \frac{\partial f(x, w)_k}{\partial x_{ij}} (\nabla_{f(x, w)} \mathcal{L})_k = w_j \cdot (\nabla_{f(x, w)} \mathcal{L})_i \tag{2}$$

$$(\nabla_w \mathcal{L})_j = \sum_{i=1}^{n} \frac{\partial f(x, w)_i}{\partial w_j} (\nabla_{f(x, w)} \mathcal{L})_i = \sum_{i=1}^{n} x_{ij} \cdot (\nabla_{f(x, w)} \mathcal{L})_i \tag{3}$$

这就给出了简洁的反向计算公式：按式 (2) 取 $w$ 与 $\nabla_{f(x, w)} \mathcal{L}$ 的外积即得对 $x$ 的梯度；按式 (3) 将上游梯度乘以对应输入行并沿行求和即得对 $w$ 的梯度 $(\nabla_w \mathcal{L})_j$。

我们的反向核函数首先声明所有块指针，然后计算 $\nabla_x \mathcal{L}$ 与各行分块的部分 $\nabla_w \mathcal{L}$：

```python
@triton.jit
def weighted_sum_backward(
    x_ptr, weight_ptr, # Input
    grad_output_ptr, # Grad input
    grad_x_ptr, partial_grad_weight_ptr, # Grad outputs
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

    # Inputs
    grad_output_block_ptr = tl.make_block_ptr(
        grad_output_ptr,
        shape=(NUM_ROWS,), strides=(stride_gr,),
        offsets=(row_tile_idx * ROWS_TILE_SIZE,),
        block_shape=(ROWS_TILE_SIZE,),
        order=(0,),
    )

    x_block_ptr = tl.make_block_ptr(
        x_ptr,
        shape=(NUM_ROWS, D,), strides=(stride_xr, stride_xd),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0),
        block_shape=(ROWS_TILE_SIZE, D_TILE_SIZE),
        order=(1, 0),
    )

    weight_block_ptr = tl.make_block_ptr(
        weight_ptr,
        shape=(D,), strides=(stride_wd,),
        offsets=(0,), block_shape=(D_TILE_SIZE,),
        order=(0,),
    )

    grad_x_block_ptr = tl.make_block_ptr(
        grad_x_ptr,
        shape=(NUM_ROWS, D,), strides=(stride_gxr, stride_gxd),
        offsets=(row_tile_idx * ROWS_TILE_SIZE, 0),
        block_shape=(ROWS_TILE_SIZE, D_TILE_SIZE),
        order=(1, 0),
    )

    partial_grad_weight_block_ptr = tl.make_block_ptr(
        partial_grad_weight_ptr,
        shape=(n_row_tiles, D,), strides=(stride_gwb, stride_gwd),
        offsets=(row_tile_idx, 0),
        block_shape=(1, D_TILE_SIZE),
        order=(1, 0),
    )

    for i in range(tl.cdiv(D, D_TILE_SIZE)):
        grad_output = tl.load(grad_output_block_ptr, boundary_check=(0,), padding_option="zero") # (ROWS_TILE_SIZE,)

        # Outer product for grad_x
        weight = tl.load(weight_block_ptr, boundary_check=(0,), padding_option="zero") # (D_TILE_SIZE,)
        grad_x_row = grad_output[:, None] * weight[None, :]
        tl.store(grad_x_block_ptr, grad_x_row, boundary_check=(0, 1))

        # Reduce as many rows as possible for the grad_weight result
        row = tl.load(x_block_ptr, boundary_check=(0, 1), padding_option="zero") # (ROWS_TILE_SIZE, D_TILE_SIZE)
        grad_weight_row = tl.sum(row * grad_output[:, None], axis=0, keep_dims=True)
        tl.store(partial_grad_weight_block_ptr, grad_weight_row, boundary_check=(1,)) # Never out of bounds for dim 0

        # Move the pointers to the next tile along D
        x_block_ptr = x_block_ptr.advance((0, D_TILE_SIZE))
        weight_block_ptr = weight_block_ptr.advance((D_TILE_SIZE,))
        partial_grad_weight_block_ptr = partial_grad_weight_block_ptr.advance((0, D_TILE_SIZE))
        grad_x_block_ptr = grad_x_block_ptr.advance((0, D_TILE_SIZE))
```

计算梯度 $\nabla x$ 很直接，只需将结果写入输出张量的对应分块即可；但计算 $\nabla w$ 稍微棘手：每个核函数实例只负责 $x$ 的一个行分块，而我们需要跨 $x$ 的所有行求和。这里我们不在核函数内部直接跨块求和，而是假设 `partial_grad_weight_ptr` 指向一个形状为 `n_row_tiles × H` 的矩阵，其第一维仅完成了各个行分块内部的归约。核函数在写入该缓冲张量之前先在当前行分块内做局部归约，随后在核函数外部调用 `torch.sum` 对所有行分块的部分和做最终归约，得到完整的 $\nabla w$。（注 1）

- **注 1**：当然，我们也可以专门再写一个核函数来完成这次最终归约。

补全 `autograd.Function` 的 `backward` 方法非常直观：

```python
class WeightedSumFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        # ... (defined earlier)
        pass

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        ROWS_TILE_SIZE, D_TILE_SIZE = ctx.ROWS_TILE_SIZE, ctx.D_TILE_SIZE # These don't have to be the same
        n_rows, D = x.shape

        # Our strategy is for each thread block to first write to a partial buffer,
        # then we reduce over this buffer to get the final gradient.
        partial_grad_weight = torch.empty((triton.cdiv(n_rows, ROWS_TILE_SIZE), D), device=x.device, dtype=x.dtype)
        grad_x = torch.empty_like(x)

        weighted_sum_backward[(triton.cdiv(n_rows, ROWS_TILE_SIZE),)](
            x, weight,
            grad_out,
            grad_x, partial_grad_weight,
            x.stride(0), x.stride(1),
            weight.stride(0),
            grad_out.stride(0),
            grad_x.stride(0), grad_x.stride(1),
            partial_grad_weight.stride(0), partial_grad_weight.stride(1),
            NUM_ROWS=n_rows, D=D,
            ROWS_TILE_SIZE=ROWS_TILE_SIZE, D_TILE_SIZE=D_TILE_SIZE,
        )
        grad_weight = partial_grad_weight.sum(axis=0)
        return grad_x, grad_weight
```

最后，我们可以导出一个用法与 `torch.nn.functional` 中函数完全一致的可调用对象：

```python
f_weightedsum = WeightedSumFunc.apply
```

此时对两个 PyTorch 张量 $x$ 和 $w$ 调用 `f_weightedsum`，将返回类似如下的结果张量：

```text
tensor([ 90.8563, -93.6815, -80.8884, ..., 103.4840, -21.4634, -24.0192],
       device='cuda:0', grad_fn=<WeightedSumFuncBackward>)
```

注意张量上挂载的 `grad_fn`——这表明当该张量出现在计算图中时，PyTorch 知道在反向传播阶段应当调用哪个函数。至此，我们完成了加权求和算子的 Triton 实现。

#### 4.2.2 FlashAttention-2 前向传播（FlashAttention-2 Forward Pass）

现在，你将用基于 FlashAttention-2（T. Dao, 2023）的高效 Triton 实现替换原有的 PyTorch 注意力。FlashAttention-2 借助若干关键技巧按分块计算前向传播，不仅实现了高效的访存模式，还彻底避免了在全局显存（Global Memory）中物化完整的注意力矩阵。

在开始本节之前，强烈建议至少阅读初代 FlashAttention 论文（T. Dao et al., 2022），以直观理解支撑 FlashAttention 高效计算的核心技术——跨分块的**在线 Softmax**（Online Softmax，最初由 M. Milakov et al., 2018 提出）。同时推荐阅读 Horace He 的博客 [4]，进一步建立对 GPU 如何实际执行 PyTorch 代码的直觉。

##### 理解朴素注意力的低效根源

回顾标准注意力的前向计算（暂不考虑掩码）：

$$\mathbf{S} = \mathbf{Q}\mathbf{K}^{\top} / \sqrt{d} \tag{4}$$

$$P_{ij} = \operatorname{softmax}_j(\mathbf{S})_{ij} \tag{5}$$

$$\mathbf{O} = \mathbf{P}\mathbf{V} \tag{6}$$

其标准反向传播为：

$$\mathbf{dV} = \mathbf{P}^{\top}\mathbf{dO} \tag{7}$$

$$\mathbf{dP} = \mathbf{dO}\mathbf{V}^{\top} \tag{8}$$

$$\mathbf{dS}_i = \operatorname{dsoftmax}(\mathbf{dP}_i) = \left(\operatorname{diag}(\mathbf{P}_i) - \mathbf{P}_i \mathbf{P}_i^{\top}\right) \mathbf{dP}_i \tag{9}$$

$$\mathbf{dQ} = \mathbf{dS}\mathbf{K} / \sqrt{d} \tag{10}$$

$$\mathbf{dK} = \mathbf{dS}^{\top}\mathbf{Q} / \sqrt{d} \tag{11}$$

可见，反向传播高度依赖前向传播中产生的超大激活张量。例如，式 (7) 计算 $\mathbf{dV}$ 需要用到注意力概率矩阵 $\mathbf{P}$，其形状为 `(batch_size, n_heads, seq_len, seq_len)`——该激活矩阵的尺寸随序列长度呈平方级增长，这正是此前在长序列基准测试中遭遇显存瓶颈的原因。在朴素注意力的前向和反向传播中，将 $\mathbf{P}$ 及其他大尺寸激活反复在片上 **SRAM** 与 GPU **HBM** 之间搬运会消耗巨额访存 IO 开销。标准实现中存在多次此类搬运，例如反向传播在计算式 (7) 与式 (9) 时都需要从 HBM 读取 $\mathbf{P}$。

FlashAttention 的核心目标是避免将注意力矩阵读写到 HBM，从而同时降低 IO 与峰值显存开销。这一目标依托三项核心技术实现：**分块**（Tiling）、**重计算**（Recomputation）与**算子融合**（Operator Fusion）。

##### 分块（Tiling）

为了避免向 HBM 读写完整注意力矩阵，必须在无法一次性看到整行输入的情况下完成 Softmax 归约。具体来说，我们将注意力计算重构为对输入分块处理，并分趟遍历输入分块，以增量方式完成 Softmax 归约。

##### 重计算（Recomputation）

我们不在 HBM 中保存形状为 `(batch_size, n_heads, seq_len, seq_len)` 的大型中间注意力矩阵，而是仅在 HBM 中保存少量“激活检查点”，并在反向传播时重新计算部分前向步骤，以恢复梯度计算所需的中间量。此外，FlashAttention-2 还会保存注意力分数的对数指数和（logsumexp）向量 $L$，用于简化反向传播计算。$L$ 的定义为：

$$L_i = \log\!\left(\sum_j \exp(\mathbf{S}_{ij})\right) \tag{12}$$

在最终核函数中，我们将以在线方式计算 $L$，但其最终数值与上式完全一致。结合分块与重计算后，访存 IO 与峰值显存都不再与 `sequence_length` 的平方成正比，从而能够支持长得多的序列长度。

##### 算子融合（Operator Fusion）

最后，为了消除注意力矩阵与其他中间激活的重复访存 IO，我们在单个核函数内完成所有注意力子操作——这就是**算子融合**（或核函数融合）。我们将编写单个 Triton 核函数执行完整前向传播，仅在 HBM 与 SRAM 之间传输极少量数据。算子融合在某种程度上正是得益于重计算，因为它免除了将每个中间激活写回 HBM 的常规访存开销。关于这三项技术的更多直觉，请参阅 FlashAttention 论文 [2, 1]。

##### 带重计算的反向传播

借助保存下来的 $L$，我们可以执行对应的重计算并高效完成反向传播。在正式开始反向传播前，先在全局显存中预计算向量 $D = \operatorname{rowsum}(\mathbf{O} \circ \mathbf{dO})$（其中 $\circ$ 表示逐元素相乘）。容易验证 $D$ 等于 $\operatorname{rowsum}(\mathbf{P} \circ \mathbf{dP})$，因为：

$$\mathbf{P}\mathbf{dP}^{\top} = \mathbf{P}(\mathbf{dO}\mathbf{V}^{\top})^{\top} = (\mathbf{P}\mathbf{V})\mathbf{dO}^{\top} = \mathbf{O}\mathbf{dO}^{\top}$$

且对任意矩阵 $\mathbf{A}, \mathbf{B}$ 均有 $\operatorname{rowsum}(\mathbf{A} \circ \mathbf{B}) = \operatorname{diag}(\mathbf{A}\mathbf{B}^{\top})$。有了向量 $L$ 和 $D$ 之后，反向传播完全不需要再执行 Softmax。完整的反向计算公式变为：

$$\mathbf{S} = \mathbf{Q}\mathbf{K}^{\top} / \sqrt{d} \tag{13}$$

$$P_{ij} = \exp(S_{ij} - L_i) \tag{14}$$

$$\mathbf{dV} = \mathbf{P}^{\top}\mathbf{dO} \tag{15}$$

$$\mathbf{dP} = \mathbf{dO}\mathbf{V}^{\top} \tag{16}$$

$$dS_{ij} = P_{ij}(dP_{ij} - D_i) \tag{17}$$

$$\mathbf{dQ} = \mathbf{dS}\mathbf{K} / \sqrt{d} \tag{18}$$

$$\mathbf{dK} = \mathbf{dS}^{\top}\mathbf{Q} / \sqrt{d} \tag{19}$$

可以看到，上述计算流程完全不要求在前向传播中把注意力概率 $\mathbf{P}$ 存入 HBM——我们只需通过式 (13) 和式 (14)，利用 $\mathbf{Q}, \mathbf{K}$ 与 $L$ 将其现场重算出来即可。

##### FlashAttention 前向传播细节

理清宏观技术路线后，我们深入你将实现的 FlashAttention-2 前向核函数细节。为了避免向 HBM 读写注意力矩阵，我们采用分块策略，使每个输出分块可以独立于其他分块进行计算。这要求我们能够按块计算 $\mathbf{P}$，理想情况下同时在 Query 与 Key 两个维度上分块。

然而，对 $\mathbf{S}$ 施加 Softmax 需要对整行进行归约以求得分母，这意味着无法直接独立算出 $\mathbf{P}$ 的各个分块。FlashAttention-2 借助**在线 Softmax**解决这一难题。下文中，我们用下标 $i$ 表示当前 Query 分块，用上标 $(j)$ 表示当前 Key 分块；沿 Query 维度的分块大小为 $B_q$，沿 Key 维度的分块大小为 $B_k$，沿隐藏维度 $d$ 不做分块。

同时，我们维护两个按行记录的运行态统计量：$m_i^{(j)} \in \mathbb{R}^{B_q}$ 与 $l_i^{(j)} \in \mathbb{R}^{B_q}$。其中 $m_i^{(j)}$ 是逐行运行最大值，用于保证 Softmax 计算的数值稳定性（回顾作业一实现 Softmax 时的技巧），每处理一个新的行内分块 $\mathbf{S}_i^{(j)}$（即 $j$ 递增时）就会更新 $m_i^{(j)}$。利用当前运行最大值，可算出未归一化的 Softmax 分子：

$$\tilde{\mathbf{P}}_i^{(j)} = \exp\!\left(\mathbf{S}_i^{(j)} - m_i^{(j)}\right)$$

而 $l_i^{(j)}$ 是 Softmax 分母的运行代理量，使用未归一化分子按如下公式更新：

$$l_i^{(j)} = \exp\!\left(m_i^{(j-1)} - m_i^{(j)}\right) \cdot l_i^{(j-1)} + \operatorname{rowsum}\!\left(\tilde{\mathbf{P}}_i^{(j)}\right)$$

最终写出输出时，只需用处理完所有 Key 分块后得到的最终分母 $l_i^{(T_k)}$ 完成一次性归一化即可。算法 1 给出了 GPU 上的完整前向传播流程。

**算法 1：FlashAttention-2 前向传播（FlashAttention-2 forward pass）**

1. **输入**：$\mathbf{Q} \in \mathbb{R}^{N_q \times d}$，$\mathbf{K}, \mathbf{V} \in \mathbb{R}^{N_k \times d}$，分块大小 $B_q, B_k$
2. 将 $\mathbf{Q}$ 切分为 $T_q = \lceil N_q / B_q \rceil$ 个分块 $\mathbf{Q}_1, \dots, \mathbf{Q}_{T_q}$，每块大小 $B_q \times d$
3. 将 $\mathbf{K}, \mathbf{V}$ 切分为 $T_k = \lceil N_k / B_k \rceil$ 个分块 $\mathbf{K}^{(1)}, \dots, \mathbf{K}^{(T_k)}$ 与 $\mathbf{V}^{(1)}, \dots, \mathbf{V}^{(T_k)}$，每块大小 $B_k \times d$
4. **for** $i = 1, \dots, T_q$ **do**
5. $\quad$ 从全局显存加载 $\mathbf{Q}_i$
6. $\quad$ 初始化 $\mathbf{O}_i^{(0)} = \mathbf{0} \in \mathbb{R}^{B_q \times d}$，$l_i^{(0)} = \mathbf{0} \in \mathbb{R}^{B_q}$，$m_i^{(0)} = -\infty \in \mathbb{R}^{B_q}$
7. $\quad$ **for** $j = 1, \dots, T_k$ **do**
8. $\quad\quad$ 从全局显存加载 $\mathbf{K}^{(j)}, \mathbf{V}^{(j)}$
9. $\quad\quad$ 计算 Softmax 前的注意力分数分块 $\mathbf{S}_i^{(j)} = \frac{\mathbf{Q}_i (\mathbf{K}^{(j)})^{\top}}{\sqrt{d}} \in \mathbb{R}^{B_q \times B_k}$
10. $\quad\quad$ 计算 $m_i^{(j)} = \max\!\left(m_i^{(j-1)}, \operatorname{rowmax}(\mathbf{S}_i^{(j)})\right) \in \mathbb{R}^{B_q}$
11. $\quad\quad$ 计算 $\tilde{\mathbf{P}}_i^{(j)} = \exp\!\left(\mathbf{S}_i^{(j)} - m_i^{(j)}\right) \in \mathbb{R}^{B_q \times B_k}$
12. $\quad\quad$ 计算 $l_i^{(j)} = \exp\!\left(m_i^{(j-1)} - m_i^{(j)}\right) l_i^{(j-1)} + \operatorname{rowsum}\!\left(\tilde{\mathbf{P}}_i^{(j)}\right) \in \mathbb{R}^{B_q}$
13. $\quad\quad$ 计算 $\mathbf{O}_i^{(j)} = \operatorname{diag}\!\left(\exp\!\left(m_i^{(j-1)} - m_i^{(j)}\right)\right) \mathbf{O}_i^{(j-1)} + \tilde{\mathbf{P}}_i^{(j)} \mathbf{V}^{(j)}$
14. $\quad$ **end for**
15. $\quad$ 计算 $\mathbf{O}_i = \operatorname{diag}\!\left(l_i^{(T_k)}\right)^{-1} \mathbf{O}_i^{(T_k)}$
16. $\quad$ 计算 $L_i = m_i^{(T_k)} + \log\!\left(l_i^{(T_k)}\right)$
17. $\quad$ 将 $\mathbf{O}_i$ 写回全局显存，作为 $\mathbf{O}$ 的第 $i$ 个分块
18. $\quad$ 将 $L_i$ 写回全局显存，作为 $L$ 的第 $i$ 个分块
19. **end for**
20. **返回**输出 $\mathbf{O}$ 与对数指数和 $L$

在动手用 Triton 实现前向传播之前，我们先汇总几条编写 Triton 核函数的实用技巧。

##### Triton 实用技巧与注意事项

- 可使用 `tl.device_print` 在 Triton 核函数内打印调试信息：`https://triton-lang.org/main/python-api/generated/triton.language.device_print.html`。虽然环境变量 `TRITON_INTERPRET=1` 可以在 CPU 上运行 Triton 解释器，但我们发现该模式存在不少 Bug。
- 定义块指针时，务必核对偏移量（`offsets`）正确无误，且块偏移量已乘以相应的分块尺寸。
- 如加权求和示例所示，在 `torch.autograd.Function` 子类的方法中按 `kernel_fn[(launch_grid_d1, launch_grid_d2, ...)](...arguments...)` 形式设置线程块启动网格。
- 使用 `tl.dot` 执行矩阵乘法。
- 推进块指针时，使用 `*_block_ptr = *_block_ptr.advance(...)`。

> **Problem (`flash_forward`)：FlashAttention-2 前向传播（15 分）**
>
> **(a)** 编写一个纯 PyTorch（不使用 Triton）的 `autograd.Function`，按分块逻辑实现 FlashAttention-2 前向传播。虽然它比常规 PyTorch 注意力慢得多，但非常适合用来逐步调试你的 Triton 核函数。
>
> 你的实现应接收输入 $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 以及标志位 `is_causal`，产出输出 $\mathbf{O}$ 与对数指数和 $L$（本小题可忽略 `is_causal`）。`autograd.Function.forward` 需为反向传播保存 $L, Q, K, V, O$ 并返回 $O$。请记住，`autograd.Function` 的 `forward` 方法第一个参数始终是上下文 `ctx`。任何 `autograd.Function` 子类都必须定义 `backward` 方法，此处可暂时直接 `raise NotImplementedError`。若需对照验证，可在 PyTorch 中按式 (4)–(6) 和式 (12) 实现参考版本并比对输出。
>
> 接口签名为 `def forward(ctx, Q, K, V, is_causal=False)`。分块尺寸可自行决定，但至少需为 `16 × 16`。测试时的输入维度始终为 2 的幂次且不小于 `16`，因此无需担心越界访问。
>
> **交付物**：实现 FlashAttention-2 前向传播的 `torch.autograd.Function` 子类。实现适配器 `[adapters.get_flashattention_autograd_function_pytorch]`，然后运行 `uv run pytest -k test_flash_forward_pass_pytorch` 确保全部通过。
>
> **(b)** 依据算法 1 编写 FlashAttention-2 前向传播的 Triton 核函数，再编写另一个 `torch.autograd.Function` 子类，在前向传播中调用该融合核函数而非 PyTorch 计算。以下是针对本题的若干提示：
> - 调试时，建议将每个 Triton 算子的中间结果与第 (a) 问所写的分块 PyTorch 实现逐一比对；
> - 启动网格应设为 `(T_q, batch_size)`，意味着每个 Triton 程序实例仅加载单个批次索引的数据，且仅读写 $\mathbf{Q}, \mathbf{O}, L$ 的单个 Query 分块；
> - 核函数内部只应有一个循环，用于遍历 Key 分块 $1 \le j \le T_k$；
> - 在循环末尾推进块指针；
> - 采用如下函数声明（根据已给出的 `Q_block_ptr`，你应能推导出其余块指针的构造方式）：
>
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
>     # Program indices
>     query_tile_index = tl.program_id(0)
>     batch_index = tl.program_id(1)
>
>     # Offset each pointer with the corresponding batch index
>     # multiplied with the batch stride for each tensor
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
>
> 其中 `scale` 为 $1/\sqrt{d}$，`Q_TILE_SIZE` 和 `K_TILE_SIZE` 分别对应 $B_q$ 与 $B_k$（后续可自行调优）。
>
> 以下额外准则可帮助你规避精度问题：
> - 片上缓冲区（$\mathbf{O}_i, l, m$）的数据类型应设为 `tl.float32`。向输出缓冲区累加时，使用 `acc` 参数（`acc = tl.dot(..., acc=acc)`）；
> - 在将 $\tilde{\mathbf{P}}_i^{(j)}$ 与 $\mathbf{V}^{(j)}$ 相乘之前，先把 $\tilde{\mathbf{P}}_i^{(j)}$ 转换为 $\mathbf{V}^{(j)}$ 的数据类型；在将 $\mathbf{O}_i$ 写回全局显存前，将其转换为目标数据类型。类型转换使用 `tensor.to`，获取张量数据类型用 `tensor.dtype`，获取块指针/指针的元素类型用 `*_block_ptr.type.element_ty`。
>
> **交付物**：调用你编写的 Triton 核函数实现 FlashAttention-2 前向传播的 `torch.autograd.Function` 子类。实现适配器 `[adapters.get_flash_autograd_function_triton]`（对应代码库中的 `get_flashattention_autograd_function_triton`），然后运行 `uv run pytest -k test_flash_forward_pass_triton` 并确保通过。
>
> **(c)** 在你的 `autograd.Function` 实现中将最后一个参数设为用于因果掩码（Causal Masking）的布尔标志位。当该标志为 `True` 时，启用索引比较以施加因果掩码。你的 Triton 核函数应相应增加参数 `is_causal: tl.constexpr`（该类型注解为必需项）。在 Triton 内构造 Query 与 Key 的索引向量并相互比较，生成大小为 $B_q \times B_k$ 的掩码矩阵；对被掩码屏蔽的位置，向注意力分数矩阵 $\mathbf{S}_i^{(j)}$ 的对应元素加上常数 `-1e6`。务必通过 `ctx.is_causal = is_causal` 保存掩码标志供反向传播使用。
>
> **交付物**：为调用 Triton 核函数的 `torch.autograd.Function` 子类增加因果掩码标志位，并确保该标志为可选参数且默认值为 `False`，从而保证此前的测试依然通过。

##### 使用重计算实现反向传播

请注意，与式 (7)–(11) 的标准反向传播不同，借助重计算，式 (13)–(19) 展示的反向传播彻底消除了 Softmax 运算。这意味着反向传播可用非常简单的核函数完成，无需任何在线归约技巧。因此，在这一部分，你只需对常规 PyTorch 函数（而非 Triton 核函数）应用 `torch.compile` 来实现 `backward`。

> **Problem (`flash_backward`)：FlashAttention-2 反向传播（5 分）**
>
> 使用 PyTorch（非 Triton）配合 `torch.compile` 实现你的 FlashAttention-2 `autograd.Function` 的反向传播。实现应接收 $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}, \mathbf{dO}$ 以及 $L$ 张量作为输入，返回 $\mathbf{dQ}, \mathbf{dK}, \mathbf{dV}$。切记计算并使用向量 $D$。你可以直接参照式 (13)–(19) 实现。
>
> **交付物**：运行 `uv run pytest -k test_flash_backward` 验证实现通过。

现在，对比你的（部分）Triton 版 FlashAttention-2 实现与常规 PyTorch 注意力实现的性能。

> **Problem (`flash_benchmarking`)：FlashAttention-2 基准测试（5 分）**
>
> **(a)** 使用 `triton.testing.do_bench` 编写基准测试脚本，对比你的（部分）Triton FlashAttention-2 前向及反向传播与常规 PyTorch 实现（未使用 FlashAttention）的性能。
>
> 具体而言，提交一张表格，报告 Triton 与 PyTorch 两种实现各自的前向延迟、反向延迟以及端到端前向+反向总延迟。在开始基准测试前随机生成所有必需输入，并在单张 B200 GPU 上运行。始终使用批大小 `1` 与因果掩码，扫描以下参数的笛卡尔积：序列长度取 `128` 到 `65536` 的各个 2 的幂次，嵌入维度取 `16` 到 `128` 的各个 2 的幂次，精度取 `torch.bfloat16` 与 `torch.float32`。你很可能需要依据输入规模动态调整分块大小。
>
> **交付物**：一张结果对比表，在上述设定下对比你的 FlashAttention-2 实现与 PyTorch 实现的前向、反向和端到端延迟。

#### 4.2.3 选做：Triton 反向传播核函数（OPTIONAL: Triton backward pass）

如果你希望获得更多 Triton 编写练习，或者想在排行榜上取得极快成绩，下面给出可用 Triton 实现的分块 FlashAttention-2 反向传播算法。算法 2 展示了应在 Triton 中实现的 FlashAttention-2 反向流程。这里的一个核心技巧是**将 $\mathbf{P}$ 计算两次**——一次用于求 $\mathbf{dQ}$，另一次用于求 $\mathbf{dK}$ 和 $\mathbf{dV}$。这样可以免除线程块之间的同步，从而彻底避开昂贵的原子操作（Atomics）。

**算法 2：分块 FlashAttention-2 反向传播（Tiled FlashAttention-2 backward pass）**

1. **输入**：$\mathbf{Q}, \mathbf{O}, \mathbf{dO} \in \mathbb{R}^{N_q \times d}$，$\mathbf{K}, \mathbf{V} \in \mathbb{R}^{N_k \times d}$，$L \in \mathbb{R}^{N_q}$，分块大小 $B_q, B_k$
2. 计算 $D = \operatorname{rowsum}(\mathbf{O} \circ \mathbf{dO}) \in \mathbb{R}^{N_q}$
3. 将 $\mathbf{Q}, \mathbf{O}, \mathbf{dO}$ 切分为 $T_q = \lceil N_q / B_q \rceil$ 个分块 $\mathbf{Q}_1, \dots, \mathbf{Q}_{T_q}$，$\mathbf{O}_1, \dots, \mathbf{O}_{T_q}$，$\mathbf{dO}_1, \dots, \mathbf{dO}_{T_q}$，每块大小 $B_q \times d$
4. 将 $\mathbf{K}, \mathbf{V}$ 切分为 $T_k = \lceil N_k / B_k \rceil$ 个分块 $\mathbf{K}^{(1)}, \dots, \mathbf{K}^{(T_k)}$ 与 $\mathbf{V}^{(1)}, \dots, \mathbf{V}^{(T_k)}$，每块大小 $B_k \times d$
5. 将 $L, D$ 切分为 $T_q$ 个分块 $L_1, \dots, L_{T_q}$ 与 $D_1, \dots, D_{T_q}$，每块大小 $B_q$
6. **for** $j = 1, \dots, T_k$ **do**
7. $\quad$ 从全局显存加载 $\mathbf{K}^{(j)}, \mathbf{V}^{(j)}$
8. $\quad$ 初始化 $\mathbf{dK}_0^{(j)} = \mathbf{dV}_0^{(j)} = \mathbf{0} \in \mathbb{R}^{B_k \times d}$
9. $\quad$ **for** $i = 1, \dots, T_q$ **do**
10. $\quad\quad$ 从全局显存加载 $\mathbf{Q}_i, \mathbf{dO}_i$
11. $\quad\quad$ 计算注意力分数分块 $\mathbf{S}_i^{(j)} = \frac{\mathbf{Q}_i (\mathbf{K}^{(j)})^{\top}}{\sqrt{d}} \in \mathbb{R}^{B_q \times B_k}$
12. $\quad\quad$ 计算注意力概率 $\mathbf{P}_i^{(j)} = \exp(\mathbf{S}_i^{(j)} - L_i) \in \mathbb{R}^{B_q \times B_k}$
13. $\quad\quad$ 计算 $\mathbf{dV}_i^{(j)} = \mathbf{dV}_{i-1}^{(j)} + (\mathbf{P}_i^{(j)})^{\top} \mathbf{dO}_i \in \mathbb{R}^{B_k \times d}$
14. $\quad\quad$ 计算 $\mathbf{dP}_i^{(j)} = \mathbf{dO}_i (\mathbf{V}^{(j)})^{\top} \in \mathbb{R}^{B_q \times B_k}$
15. $\quad\quad$ 计算 $\mathbf{dS}_i^{(j)} = \mathbf{P}_i^{(j)} \circ (\mathbf{dP}_i^{(j)} - D_i) \in \mathbb{R}^{B_q \times B_k}$
16. $\quad\quad$ 计算 $\mathbf{dK}_i^{(j)} = \mathbf{dK}_{i-1}^{(j)} + (\mathbf{dS}_i^{(j)})^{\top} \mathbf{Q}_i / \sqrt{d} \in \mathbb{R}^{B_k \times d}$
17. $\quad$ **end for**
18. $\quad$ 将 $\mathbf{dK}_{T_q}^{(j)}$ 和 $\mathbf{dV}_{T_q}^{(j)}$ 写回全局显存，作为 $\mathbf{dK}$ 与 $\mathbf{dV}$ 的第 $j$ 个分块
19. **end for**
20. **for** $i = 1, \dots, T_q$ **do**
21. $\quad$ 从全局显存加载 $\mathbf{Q}_i, \mathbf{dO}_i$
22. $\quad$ 初始化 $\mathbf{dQ}_i^{(0)} = \mathbf{0} \in \mathbb{R}^{B_q \times d}$
23. $\quad$ **for** $j = 1, \dots, T_k$ **do**
24. $\quad\quad$ 从全局显存加载 $\mathbf{K}^{(j)}, \mathbf{V}^{(j)}$
25. $\quad\quad$ 计算注意力分数分块 $\mathbf{S}_i^{(j)} = \frac{\mathbf{Q}_i (\mathbf{K}^{(j)})^{\top}}{\sqrt{d}} \in \mathbb{R}^{B_q \times B_k}$
26. $\quad\quad$ 计算注意力概率 $\mathbf{P}_i^{(j)} = \exp(\mathbf{S}_i^{(j)} - L_i) \in \mathbb{R}^{B_q \times B_k}$
27. $\quad\quad$ 计算 $\mathbf{dP}_i^{(j)} = \mathbf{dO}_i (\mathbf{V}^{(j)})^{\top} \in \mathbb{R}^{B_q \times B_k}$
28. $\quad\quad$ 计算 $\mathbf{dS}_i^{(j)} = \mathbf{P}_i^{(j)} \circ (\mathbf{dP}_i^{(j)} - D_i) \in \mathbb{R}^{B_q \times B_k}$
29. $\quad\quad$ 计算 $\mathbf{dQ}_i^{(j)} = \mathbf{dQ}_i^{(j-1)} + \mathbf{dS}_i^{(j)} \mathbf{K}^{(j)} / \sqrt{d} \in \mathbb{R}^{B_q \times d}$
30. $\quad$ **end for**
31. $\quad$ 将 $\mathbf{dQ}_i^{(T_k)}$ 写回全局显存，作为 $\mathbf{dQ}$ 的第 $i$ 个分块
32. **end for**
33. **返回** $\mathbf{dQ}, \mathbf{dK}, \mathbf{dV}$

---

## 5. 分布式数据并行训练（Distributed Data Parallel Training）

在作业的下一部分，我们将探索利用多张 GPU 训练语言模型的方法，核心聚焦于**数据并行**（Data Parallelism）。我们先介绍 PyTorch 中的分布式通信基础，随后研究一种朴素的分布式数据并行（DDP）实现，并逐步实现、基准测试多种提升通信效率的改进方案。

### 5.1 PyTorch 中的单机分布式通信

先来看一个简单的 PyTorch 分布式应用：生成四个随机整数张量并求它们的总和。

在下面的分布式示例中，我们派生四个工作进程（Worker Processes），各自生成一个随机整数张量。为跨所有工作进程对这些张量求和，我们调用 `all-reduce` 集合通信操作（Collective Communication Operation），它将每个进程上的原始数据张量原地替换为全归约结果（即总和）。

示例代码如下：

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
    mp.spawn(fn=distributed_demo, args=(world_size, ), nprocs=world_size, join=True)
```

运行上述脚本后得到如下输出。如预期所示，每个工作进程初始持有不同的数据张量；经过对所有工作进程张量求和的 `all-reduce` 操作后，各进程上的 `data` 被原地修改为相同的归约结果。（注 2）

```text
$ uv run python distributed_hello_world.py
rank 3 data (before all-reduce): tensor([3, 7, 8])
rank 0 data (before all-reduce): tensor([4, 4, 7])
rank 2 data (before all-reduce): tensor([6, 0, 7])
rank 1 data (before all-reduce): tensor([9, 5, 3])
rank 1 data (after all-reduce): tensor([22, 16, 25])
rank 0 data (after all-reduce): tensor([22, 16, 25])
rank 3 data (after all-reduce): tensor([22, 16, 25])
rank 2 data (after all-reduce): tensor([22, 16, 25])
```

- **注 2**：如果多次运行该脚本，你会发现打印输出的顺序是不确定的。在分布式环境中，我们无法控制不同进程执行打印指令的精确先后顺序——唯一的保证是 `all-reduce` 完成后，各个独立进程持有的结果张量按位完全一致（bitwise identical）。

我们来细看上述脚本的机制。`mp.spawn` 会启动 `nprocs` 个进程，用传入的 `args` 执行 `fn`。该函数以 `fn(rank, *args)` 形式被调用，其中 `rank` 是当前工作进程的索引（取值 `0` 到 `nprocs - 1`）。因此，`distributed_demo` 必须接收整型 `rank` 作为第一个位置参数。此外我们还传入了 `world_size`，即工作进程总数。

每个工作进程都隶属于一个**进程组**（Process Group），通过 `dist.init_process_group` 初始化。进程组代表一组通过共享主节点（Master）协同与通信的工作进程；主节点由 IP 地址与端口标识，其上运行 `rank 0` 进程。`all-reduce` 等集合通信操作面向进程组内的全体进程生效。

上例使用 `"gloo"` 后端初始化进程组，但 PyTorch 也支持其他后端。特别是 `"nccl"` 后端会调用 NVIDIA NCCL 集合通信库，对 CUDA 张量通常性能远高于 Gloo。但 NCCL 仅能在配备 GPU 的机器上运行，而 Gloo 可在纯 CPU 机器上运行。**在分布式 GPU 训练中应始终使用 NCCL**，仅在没有 GPU 的本地开发调试时使用 Gloo。本例选用 Gloo 正是为了支持纯 CPU 环境的本地运行与调试。

运行多卡 GPU 任务时，务必确保不同 rank 使用不同的 GPU。一种做法是在 `setup` 函数中调用 `torch.cuda.set_device(rank)`，使后续 `tensor.to("cuda")` 自动迁移到对应设备；另一种做法是显式构造每个 rank 的设备字符串（如 `device = f"cuda:{rank}"`），在数据搬运时明确指定目标设备（如 `tensor.to(f"cuda:{rank}")`）。

##### 常用术语（Terminology）

在本次作业的后续部分（以及网络上的各类资料中），你会频繁见到以下 PyTorch 分布式通信术语。尽管本作业聚焦于单机多进程分布式训练，这些术语对理解通用分布式训练都极具价值（参见图 3 示意）。

- **node（节点）**：网络中的一台物理机器。
- **worker（工作节点/工作实例）**：参与分布式训练的一个程序实例。在本次作业中，每个 worker 仅对应单个进程，因此我们将混用 worker、process 和 worker process。但实践中单个 worker 可能派生多个进程（例如用于数据加载），因此这些术语并不总是严格等价。
- **world size（全局进程数）**：进程组中的 worker 总数。
- **global rank（全局秩）**：唯一标识进程组内某个 worker 的整数 ID（范围 `0` 到 `world_size - 1`）。例如当 world size 为 `2` 时，一个进程的 global rank 为 `0`（主进程），另一个为 `1`。
- **local world size（本地进程数）**：跨多节点运行时，单个节点上本地运行的 worker 数量。例如若在 2 个节点上各启动 4 个 worker，则 world size 为 `8`，local world size 为 `4`。注意：在单节点运行时，local world size 等价于 global world size。
- **local rank（本地秩）**：唯一标识当前机器上某个本地 worker 索引的整数 ID（范围 `0` 到 `local_world_size - 1`）。例如在 2 个节点上各启动 4 个进程时，每个节点上都有 local rank 为 `0, 1, 2, 3` 的 worker。注意：在单机多进程分布式应用中，进程的 local rank 等价于其 global rank。

*图 3（原文档 Figure 3）：运行在 2 个节点上、world size 为 8 的分布式应用示意图。每个工作进程由 global rank（0 到 7）和 local rank（0 到 3）共同标识。图片源自 `https://lightning.ai/docs/fabric/stable/advanced/distributed_communication.html`。*

#### 5.1.1 分布式应用基准测试最佳实践

在作业的这一部分，你将对分布式应用进行多次基准测试，以深入理解通信开销。以下是几条最佳实践：

- 尽可能在同一台机器上运行对比基准测试，确保变量受控。
- 在正式计时目标操作之前执行若干预热步。这对 NCCL 通信调用尤为关键，通常 `5` 轮预热即可。
- 在 GPU 上做基准测试时，务必调用 `torch.cuda.synchronize()` 等待 CUDA 操作完成。请注意，即便调用通信原语时传入了 `async_op=False`，也仍必须显式同步——因为 `async_op=False` 仅在操作被成功**入队**到 GPU 时即返回，并不代表通信已经在 GPU 上真正执行完毕。（注 3）
- 不同 rank 测得的耗时可能略有差异，通常需要跨所有 rank 聚合测量结果以获得更稳健的估计。`all-gather` 集合通信（特别是 `dist.all_gather_object` 函数）非常适合用来收集所有 rank 的测量数据。
- 一般而言，先在本地 CPU 上用 Gloo 调试正确性，再按题目要求在 GPU 上用 NCCL 做性能基准测试。

在两个后端之间切换非常简单，只需修改 `init_process_group` 调用以及张量设备转换即可。

- **注 3**：更多细节参见 `https://github.com/pytorch/pytorch/issues/68112#issuecomment-965932386`。

> **Problem (`distributed_communication_single_node`)：单机分布式通信基准测试（5 分）**
>
> 编写脚本，在单机多进程环境下对 `all-reduce` 操作的运行时间进行基准测试（上述示例代码可作为合理起点）。遍历以下实验配置：
> - **all-reduce 数据规模**：`float32` 张量，大小依次为 `1MB`、`10MB`、`100MB`、`1GB`；
> - **GPU / 进程数量**：`2`、`4` 或 `6`。
>
> **资源需求**：最多 6 张 GPU。单次基准测试运行时间应少于 5 分钟。
>
> **交付物**：对比上述各配置的图表和/或表格，配以 2–3 句话分析你的实验结果以及各因素之间的交互关系。

### 5.2 分布式数据并行训练的朴素实现

掌握 PyTorch 分布式编程基础后，我们构建一个极简的分布式数据并行（DDP）训练实现。

数据并行将训练批次切分到多台设备（如 GPU）上，从而突破单卡显存限制，实现超大有效批大小的训练。例如，若 4 张设备每张最多容纳批大小 `32`，数据并行就能实现 `128` 的有效批大小。

朴素分布式数据并行训练的步骤如下。初始化阶段，每台设备各自构造一个（随机初始化的）模型，随后使用 `broadcast` 集合通信将 `rank 0` 的模型参数广播到所有其他 rank。训练伊始，每台设备持有完全相同的模型参数副本和优化器状态（如 Adam 中累积的梯度统计量）。

1. 给定包含 $n$ 条样本的批次，将其均匀切分，使每台设备收到 $n / d$ 条互不重叠的样本（其中 $d$ 为用于数据并行训练的设备数）。$d$ 应当整除 $n$，否则部分 rank 的计算量多于其他 rank，整个训练步将被最慢的 rank 拖累。
2. 每台设备利用本地的模型参数副本，在各自收到的 $n / d$ 条样本上执行前向传播与反向传播计算梯度。此时每台设备仅持有基于自身 $n / d$ 条样本算出的局部梯度。
3. 随后调用 `all-reduce` 集合通信对各设备间的梯度求平均，使每台设备都获得在全部 $n$ 条样本上平均后的全局梯度。
4. 接着，每台设备执行一次优化器更新步，更新各自的参数副本——在优化器看来，它只是在优化一个本地模型。由于所有设备从完全相同的初始参数和优化器状态出发，且每轮迭代使用完全相同的平均梯度，各设备上的模型参数和优化器状态会始终保持同步。至此完成单次训练迭代，循环往复即可。

> **Problem (`naive_ddp`)：朴素 DDP 实现（5 分）**
>
> **交付物**：实现一种朴素分布式数据并行训练方案，在反向传播结束后逐个对每个参数的梯度执行 `all-reduce`。实现 `[adapters.get_ddp]` 及（可选）`[adapters.ddp_on_after_backward]`，然后运行 `uv run pytest tests/test_ddp.py` 测试你的实现。

> **Problem (`naive_ddp_benchmarking`)：朴素 DDP 基准测试（3 分）**
>
> 在上述朴素 DDP 实现中，每次反向传播结束后都会对每个参数张量的梯度单独发起一次 `all-reduce`。为量化数据并行训练的通信开销，编写脚本对使用该朴素 DDP 训练的语言模型进行基准测试，测量每个训练步的总耗时以及梯度通信所占时间比例。在单机设置（1 节点 × 2 GPU）下，对第 2.1.2 节表 1 中的 `xl` 模型规模采集数据。
>
> **交付物**：说明你的基准测试配置，并报告各配置下每轮训练迭代总耗时与梯度通信耗时。

### 5.3 改进极简 DDP 实现

第 5.2 节的极简 DDP 实现存在两个核心局限：

1. 它为每一个参数张量都单独发起一次 `all-reduce` 操作。每次通信调用都会产生固定启动开销，因此将通信调用打包合批有助于压低这部分开销。
2. 它必须等到整个反向传播完全结束之后才开始通信梯度。但反向传播是逐层增量计算的，一旦某个参数的梯度就绪，便无需等待其他参数，可以立刻开始通信。这使得我们能够将**梯度通信**与**反向传播计算**重叠起来，大幅削减分布式数据并行的净通信开销。

接下来，我们将逐一攻克这两项局限，并实测它们对训练速度的影响。

#### 5.3.1 减少通信调用次数

与其为每个参数张量逐一发起通信调用，不如测试将 `all-reduce` 合并为单次批量调用的效果。具体做法是：把所有待归约的梯度拼接成一个单一连续张量，再跨所有 rank 对合并后的张量执行一次 `all-reduce`。PyTorch 内置的 `torch._utils._flatten_dense_tensors` 与 `torch._utils._unflatten_dense_tensors` 对实现这一步很有帮助。

> **Problem (`minimal_ddp_flat_benchmarking`)：扁平化梯度极简 DDP 基准测试（2 分）**
>
> 修改你的极简 DDP 实现，将所有参数的梯度展平拼接为单个张量后再进行通信。在与前文相同的实验条件下（1 节点 × 2 GPU，第 2.1.2 节的 `xl` 模型规模），对比该方案与逐参数发起 `all-reduce` 的极简 DDP 实现的性能。
>
> **交付物**：报告单次批量 `all-reduce` 下每轮训练迭代总耗时与梯度通信耗时，并用 1–2 句话对比批量通信与逐参数单独通信的实测结果。

#### 5.3.2 逐参数梯度通信与计算重叠

虽然打包通信可以降低大量小规模 `all-reduce` 的调用开销，但全部通信时间依然直接暴露在关键路径上。要解决这一问题，我们可以利用反向传播逐层（从损失函数向输入端方向）增量计算梯度的特性：一旦某个参数的梯度计算就绪，就立即异步触发该梯度的 `all-reduce`，通过将反向传播计算与梯度通信重叠来隐藏通信开销。

我们将实现并基准测试一个分布式数据并行包装器，在反向传播期间每当单个参数张量的梯度就绪，就异步发起 `all-reduce`。以下两点提示会非常有用：

- **反向钩子（Backward hooks）**：若想在反向传播中某个参数的梯度累积完毕后自动回调函数，可以使用 `register_post_accumulate_grad_hook`。（注 4）
- **异步通信（Asynchronous communication）**：PyTorch 所有集合通信操作均支持同步（`async_op=False`）与异步（`async_op=True`）两种模式。同步调用会阻塞直到集合通信操作成功入队到 GPU（注意，由于 CUDA 操作本身是异步的，这并不意味着底层 CUDA 操作已执行结束，但后续依赖该输出的函数调用会按预期正确排队执行（注 5））。相反，异步调用会立即返回一个分布式请求句柄（Handle）——函数返回时，集合通信操作甚至不保证已被入队到 GPU，更谈不上执行完成。若需等待该操作成功入队（从而确保后续依赖其结果的操作可以安全使用），需在返回的通信句柄上调用 `handle.wait()`。

- **注 4**：详细说明与用法示例参见 `https://pytorch.org/docs/stable/generated/torch.Tensor.register_post_accumulate_grad_hook.html`。

- **注 5**：在使用多条 CUDA 流（Multiple CUDA Streams）的高级场景下，可能需要显式的跨流同步以确保输出对后续操作可见。参见 `https://pytorch.org/docs/stable/notes/cuda.html#cuda-streams`。

以下两段代码分别演示了以同步和异步方式对一组张量逐一执行 `all-reduce`：

```python
tensors = [torch.rand(5) for _ in range(10)]

# Synchronous, block until operation is queued on the GPU.
for tensor in tensors:
    dist.all_reduce(tensor, async_op=False)

# Asynchronous, return immediately after each call and
# wait on results at the end.
handles = []
for tensor in tensors:
    handle = dist.all_reduce(tensor, async_op=True)
    handles.append(handle)

# ...
# Possibly execute other commands that don't rely on the all_reduce results
# ...

# Ensure that all-reduce calls were queued and
# therefore other operations depending on the
# all-reduce output can be queued.
for handle in handles:
    handle.wait()
handles.clear()
```

> **Problem (`ddp_overlap_individual_parameters`)：逐参数计算-通信重叠 DDP（5 分）**
>
> 实现一个处理分布式数据并行训练的 Python 类。该类需能包装任意 PyTorch `nn.Module`，在训练开始前负责广播初始权重（确保所有 rank 拥有完全相同的初始参数），并在训练期间发起梯度平均的通信调用。推荐采用如下公共接口：
>
> - `def __init__(self, module: torch.nn.Module)`：接收一个已实例化的待并行化 `torch.nn.Module`，构造负责跨 rank 梯度同步的 DDP 容器。
> - `def forward(self, *inputs, **kwargs)`：使用传入的位置参数与关键字参数调用被包装模块的 `forward()` 方法。
> - `def finish_gradient_synchronization(self)`：调用时，等待所有异步通信调用在 GPU 上完成同步。
>
> 使用该类执行分布式训练时，先将模型传入包装，再在调用 `optimizer.step()` 之前调用 `finish_gradient_synchronization()`，以确保依赖梯度的优化器更新步可以安全入队：
>
> ```python
> model = ToyModel().to(device)
> ddp_model = DDP(model)
> for _ in range(train_steps):
>     x, y = get_batch()
>     logits = ddp_model(x)
>     loss = loss_fn(logits, y)
>     loss.backward()
>     ddp_model.finish_gradient_synchronization()
>     optimizer.step()
> ```
>
> **交付物**：实现一个支持将梯度通信与反向传播计算重叠的分布式数据并行容器类。先实现适配器 `[adapters.get_ddp]` 与 `[adapters.ddp_on_after_backward]`（后者视你的实现而定，可能无需使用），再运行 `uv run pytest tests/test_ddp.py` 测试。建议多次运行测试（例如 5 次）以验证稳定性。

> **Problem (`ddp_overlap_individual_parameters_benchmarking`)：逐参数重叠 DDP 基准测试（1 分）**
>
> **(a)** 对你实现的逐参数反向计算-梯度通信重叠 DDP 进行性能基准测试，并在相同配置下（1 节点、2 张 GPU、第 2.1.2 节的 `xl` 模型规模）将其与此前研究的两种设置（逐参数同步 `all-reduce` 的极简 DDP、拼接全量梯度单次 `all-reduce` 的极简 DDP）进行对比。
>
> **交付物**：报告逐参数重叠 DDP 的单轮训练迭代耗时，并用 1–2 句话对比各方案结果。
>
> **(b)** 在相同配置下（1 节点、2 张 GPU、`xl` 模型规模）用 Nsight 剖析器采集基准代码追踪结果，对比初始 DDP 实现与重叠 DDP 实现。直观对比两份追踪时间线，并提供剖析器截图，展示其中一个实现成功重叠了计算与通信而另一个没有。
>
> **交付物**：2 张截图（一张来自初始 DDP 实现，另一张来自计算-通信重叠 DDP 实现），直观展示通信是否与反向传播重叠。

---

## 6. 优化器状态切分（Optimizer State Sharding）

分布式数据并行概念清晰且行之有效，但它要求每个 rank 都保留一份完整的模型参数与优化器状态副本。这种冗余会带来高昂的显存代价。例如，AdamW 优化器需要为每个参数维护两个额外浮点数状态，这意味着优化器状态本身消耗的显存就是模型权重的两倍。S. Rajbhandari 等人 [5] 提出了多种消除数据并行显存冗余的方法：将（1）优化器状态、（2）梯度和（3）模型参数切分到各个 rank 上，仅在必要时在工作进程间进行通信。

在本部分中，我们将实现一个简化版的**优化器状态切分**（Optimizer State Sharding），以降低单卡显存占用。每个 rank 上的优化器实例不再保存全部参数的优化器状态，而是仅负责其中大约 $1 / \text{world\_size}$ 的参数子集。当各 rank 执行优化器步时，只更新各自负责分片内的模型参数；随后，每个 rank 将自己更新后的参数广播（Broadcast）给其余 rank，从而保证每轮优化器步结束后，所有 rank 上的模型参数依然完全同步。

> **Problem (`optimizer_state_sharding`)：优化器状态切分（15 分）**
>
> 实现一个用于处理优化器状态切分的 Python 类。该类应包装任意传入的 PyTorch `optim.Optimizer`，并负责在每次优化器更新步后同步已更新的参数。推荐公共接口如下：
>
> - `def __init__(self, params, optimizer_cls: Type[Optimizer], **kwargs: Any)`：初始化分片状态优化器。`params` 是待优化参数的集合（或参数组列表，用于对模型不同部分设置学习率等差异化超参数），这些参数将被切分到所有 rank 上；`optimizer_cls` 指定被包装的优化器类（如 `optim.AdamW`）；其余关键字参数转发给 `optimizer_cls` 的构造函数。请确保在此方法中调用父类 `torch.optim.Optimizer` 的构造函数。
> - `def step(self, closure, **kwargs)`：使用传入的 `closure` 与关键字参数调用底层被包装优化器的 `step()` 方法。参数更新完成后，与其他 rank 同步参数。
> - `def add_param_group(self, param_group: dict[str, Any])`：向分片优化器添加一个参数组。父类构造函数在初始化分片优化器时会调用该方法，训练期间也可能再次调用（例如逐步解冻模型层时）。因此，该方法必须负责把模型参数分配给各个 rank。
>
> **交付物**：实现处理优化器状态切分的容器类。先实现适配器 `[adapters.get_sharded_optimizer]`，再运行 `uv run pytest tests/test_sharded_optimizer.py` 执行测试。建议多次运行测试（例如 5 次）以确认可靠通过。

实现优化器状态切分后，我们来分析它对训练期间峰值显存占用与运行时间开销的影响。

> **Problem (`optimizer_state_sharding_accounting`)：优化器状态切分核算（5 分）**
>
> **(a)** 编写脚本，剖析开启与关闭优化器状态切分时训练语言模型的峰值显存占用。使用标准配置（1 节点、2 张 GPU、`xl` 模型规模），分别报告模型初始化后、优化器步执行前瞬间、以及优化器步执行后瞬间的峰值显存占用。结果是否与你的预期一致？请拆解每种设置下的显存构成（如参数占多少显存、优化器状态占多少显存等）。
>
> **交付物**：2–3 句话的回复，给出峰值显存测量结果，以及显存在模型与优化器各组件间的详细拆分。
>
> **(b)** 我们的优化器状态切分实现如何影响训练速度？在标准配置（1 节点、2 张 GPU、`xl` 模型规模）下，分别测量开启与关闭优化器状态切分时的单轮迭代耗时。
>
> **交付物**：2–3 句话的回复，给出你的实测耗时。
>
> **(c)** 我们的优化器状态切分方案与 ZeRO Stage 1（即 S. Rajbhandari、J. Rasley、O. Ruwase 与 Y. He [5] 中描述的 $\text{ZeRO-DP } P_{os}$）有何不同？
>
> **交付物**：2–3 句话总结两者差异，尤其聚焦于显存占用与通信量方面。

---

## 7. 全切分数据并行（Fully-Sharded Data Parallel）

结合优化器状态切分与数据并行，我们已经能够沿数据并行轴切分优化器状态与激活值；然而，模型权重依然在每张 GPU 上完整冗余存储。

通过将数据并行（DP）轴升级为**全切分数据并行**（FSDP）轴，我们可以彻底消除这份权重冗余。在 FSDP 下，每张 GPU 仅持久化存储每个权重张量属于自己的分片；而在执行前向或反向传播之前，需要通过一次 `all-gather` 操作从其他 GPU 拉取其余分片，临时拼装出完整权重张量。

为了避免 GPU 计算单元空等通信完成，大多数 FSDP 实现都会提前调度下一层的 `all-gather`，确保相关权重在被真正使用之前就已经就绪，避免通信阻塞计算。只要通信带宽跟得上计算速度且调度得当，这种提前预取即可将权重分片通信移出关键路径，实现近似零额外耗时。

某些网络层在显存与计算规模上都非常小，为它们发起一次跨卡传输的启动延迟得不偿失，因此应当将这些层标记为不参与 FSDP 切分。在我们的模型架构中，这主要对应各类归一化层（Norms），其余需要切分的则是词嵌入层（Embedding）与所有线性层（Linear）。

此外，虽然**主权重**（Master Weights）必须以 FP32 存储（任何会被反复累加更新的数值都对精度高度敏感），但实际前向与反向计算并不需要使用 FP32 权重。在混合精度训练中，我们总会在使用前将权重转换为低精度计算数据类型；既然如此，不如**在通信之前就先完成降精度转换**，从而直接节省通信带宽。

> **Problem (`fsdp`)：全切分数据并行实现（15 分）**
>
> 实现一个用于全切分数据并行训练的 Python 类。该类应包装任意 PyTorch `nn.Module`（即完整模型），并挂载钩子或封装其内部所有的 `Linear` 与 `Embedding` 层。推荐公共接口如下：
>
> - `def __init__(self, module: torch.nn.Module, compute_dtype: torch.dtype | None = None)`：接收待并行化的 `torch.nn.Module` 实例，构造负责权重 `all-gather` 与梯度 `reduce-scatter` 的 FSDP 模块。请确保你的钩子或模块包装器能为前向传播及时 `all-gather` 权重；为限制峰值显存占用，仅在**当前层之前两层的前向传播完成后**再启动当前层的权重预取。在反向传播中，钩子或包装器同样需要 `all-gather` 权重以供计算使用；当梯度计算就绪后，应通过 `reduce-scatter` 将梯度归约并分散回对应 rank。务必在使用完毕后及时释放拼装出的完整权重。若传入了 `compute_dtype`，则在通信和计算前将权重转换为该数据类型，同时始终保持主权重与优化器更新处于 FP32 精度。
> - `def forward(self, *inputs, **kwargs)`：使用传入的位置参数与关键字参数调用被包装模块的 `forward()` 方法。
> - `def finish_gradient_synchronization(self)`：调用时，等待所有异步通信调用在 GPU 上完成。
>
> **交付物**：实现支持全切分数据并行训练的容器类。该容器上的每个分片都必须与作业一实现的标准 `AdamW` 兼容。实现适配器 `[adapters.get_fsdp]`，并运行 `uv run pytest tests/test_fsdp.py` 测试。建议多次运行测试（例如 5 次）以排查潜在的竞态条件（Race Conditions）。

> **Problem (`fsdp_accounting`)：FSDP 核算（5 分）**
>
> **(a)** 基于你在第 6 节中的分析，实现 FSDP 后预计能从峰值显存中额外节省多少显存？计算时可忽略每张 GPU 为 `all-gather` 权重而预分配的缓冲区大小。
>
> **交付物**：2–3 句话的回复，给出你的结论。
>
> **(b)** 在两张 GPU 上剖析 `xl` 模型，重点观察权重的 `all-gather` 通信。权重通信是否能在前向传播需要之前及时完成？
>
> **交付物**：2–3 句话的回复并附耗时数据，同时提供 Nsight 截图佐证你的判断。

---

## 8. 并行策略理论分析（Analyzing Parallelism Strategies）

训练过程还可以沿着更多维度展开并行化。常见并行策略包括：

- **数据并行（Data Parallelism, DP）**：将输入数据批次切分到多台设备上，每台设备独立计算各自子批次的梯度，再跨设备求平均。
- **全切分数据并行（Fully-Sharded Data Parallelism, FSDP）**：在数据并行的基础上，进一步将优化器状态、梯度和权重切分到各设备以大幅节省显存；前向与反向计算期间，各设备需从其他设备收集权重分片。
- **张量并行（Tensor Parallelism, TP）**：将权重矩阵沿输入维度或输出维度切分到多台设备上，各设备计算对应分片的激活，再跨设备对激活进行归约或全收集。
- **流水线并行（Pipeline Parallelism, PP）**：按网络层将模型切分为多个阶段（Stages），每个阶段放置在不同设备上执行。
- **专家并行（Expert Parallelism, EP）**：将混合专家模型（MoE）中的不同专家（Experts）分散到不同设备上，每台设备负责计算本地专家的输出。

在本节中，我们将在一个简化数学模型下定量分析如何在不同并行策略间做出权衡以及如何组合它们。我们聚焦于 DP、FSDP、TP 及其组合。核心方法是分别计算每种策略的通信开销与计算开销并进行比较，从而得出在通信成为瓶颈之前最多能够扩展到多少台设备。

如需关于 TPU/GPU 互联拓扑与并行策略的更深入剖析，强烈推荐阅读 *TPU Scaling Book*（J. Austin et al. [6]）；关于流水线并行的更详尽讨论，可参阅 *The Ultra-Scale Playbook Appendix* [7]。这两份资料的其余章节同样包含大量高价值工程参考。

### 8.1 通信原语（Communication Primitives）

第一步是建立通信原语的耗时模型。在简化设定中，假设我们拥有 $N$ 台设备，编号为 $0, \dots, N-1$，任意两台设备间由链路相连。同时假设每台设备拥有 $W$ 的出向带宽（Egress Bandwidth，单位为字节/秒），即每台设备能以 $W\text{ B/s}$ 的速率向外发送数据。那么 `all-gather` 与 `reduce-scatter` 应如何实现？

实现 `all-gather` 的一种经典算法是**环形全收集**（Ring All-Gather）。回顾 `all-gather` 的语义：每台设备 $i$ 初始持有大小为 $\frac{S}{N}$ 的分片 $x_i$，最终获得总大小为 $S$ 字节的完整张量 $x = [x_0, \dots, x_{N-1}]$。在环形全收集中，我们将所有设备排成一个逻辑环。每一步中，每台设备将自己当前持有的分片发送给右侧相邻设备，同时接收并保存来自左侧相邻设备的分片。随后不断重复这一过程：每台设备将刚收到的分片继续向右传递，并从左侧接收新分片。经过 $N-1$ 步后，每台设备都收集齐了完整张量。

在理想化模型下，每一步所有设备同时以出向带宽 $W$ 发送大小为 $\frac{S}{N}$ 的分片，共计 $N-1$ 步，因此环形全收集总耗时为：

$$\frac{N-1}{N}\frac{S}{W} \text{ 秒}$$

接下来分析**环形归约散射**（Ring Reduce-Scatter）。在 `reduce-scatter` 中，每台设备 $i$ 初始持有大小为 $S$ 的完整张量 $x^{(i)}$；我们的目标是计算归约总和 $y = \sum_{i=0}^{N-1} x^{(i)}$，但最终每台设备 $i$ 只需保留属于自己的、大小为 $\frac{S}{N}$ 的分片 $y_i$。与环形全收集类似，我们先将设备排成逻辑环，每台设备将本地张量 $x^{(i)}$ 均分为 $N$ 块 $[x_0^{(i)}, \dots, x_{N-1}^{(i)}]$，每块大小 $\frac{S}{N}$。随后同样沿环传递分块，唯一区别在于每台设备在将分块继续向下游传递前，会先累加本地对应该分块的贡献（即维护部分和）。具体而言：

对于步数 $t = 1, \dots, N-1$，设备 $i$ 执行以下操作：

- 若 $t = 1$，初始化 $y \leftarrow x^{(i)}$，用于存储当前部分和；
- 将分块 $y_{(i - t) \bmod N}$ 发送给设备 $(i + 1) \bmod N$；
- 从设备 $(i - 1) \bmod N$ 接收分块 $z_{(i - t - 1) \bmod N}$；
- 更新本地部分和：$y_{(i - t - 1) \bmod N} \leftarrow y_{(i - t - 1) \bmod N} + z_{(i - t - 1) \bmod N}$。

经过 $N-1$ 步后，设备 $i$ 就得到了分块 $y_i$ 的完整归约和。因此环形归约散射的耗时与环形全收集完全相同，均为：

$$\frac{N-1}{N}\frac{S}{W} \text{ 秒}$$

最后实现**环形全归约**（Ring All-Reduce）。在 `all-reduce` 中，每台设备 $i$ 初始持有大小为 $S$ 的完整张量 $x^{(i)}$，最终每台设备都获得完整归约结果 $y = \sum_{i=0}^{N-1} x^{(i)}$。我们可以将 `all-reduce` 实现为一次环形归约散射紧接一次环形全收集，因此环形全归约的总耗时为：

$$2\frac{N-1}{N}\frac{S}{W} \text{ 秒}$$

> **Problem (`alternate_ring_all_reduce`)：替代环形全归约算法（1 分）**
>
> 假设不采用“环形归约散射 + 环形全收集”来实现 `all-reduce`，而是采用如下算法：
>
> 对于步数 $t = 1, \dots, N-1$，设备 $i$ 执行以下操作：
> - 若 $t = 1$，初始化 $y \leftarrow x^{(i)}$，存储当前部分和；
> - 将 $x^{((i - t + 1) \bmod N)}$ 发送给设备 $(i + 1) \bmod N$；
> - 从设备 $(i - 1) \bmod N$ 接收 $x^{((i - t) \bmod N)}$；
> - 更新本地部分和：$y \leftarrow y + x^{((i - t) \bmod N)}$。
>
> 在与上文相同的设定下（每台设备出向带宽 $W$，每个 $x^{(i)}$ 大小为 $S$），该算法总共需要耗时多久？
>
> **交付物**：用 $S, N, W$ 表示的耗时表达式，并附一句话理由说明。

### 8.2 数据并行分析（Analyzing Data Parallel）

有了通信原语耗时模型，现在可以正式分析各类并行策略。我们以单个前馈网络（FFN）层的并行化为分析对象。给定输入 $\mathbf{x}$，其前向传播定义为：

$$\mathbf{x}_1 = \mathbf{x}\mathbf{W}_1 \tag{20}$$

$$\mathbf{x}_2 = \mathbf{x}\mathbf{W}_2 \tag{21}$$

$$\mathbf{z} = f(\mathbf{x}_1) * \mathbf{x}_2 \tag{22}$$

$$\mathbf{y} = \mathbf{z}\mathbf{W}_3 \tag{23}$$

其中 $\mathbf{x}$ 形状为 $(B, D)$，$\mathbf{W}_1$ 和 $\mathbf{W}_2$ 形状为 $(D, D_{\text{FF}})$，$\mathbf{W}_3$ 形状为 $(D_{\text{FF}}, D)$；$f$ 为逐元素激活函数（如 SiLU），$*$ 表示逐元素乘法。

显式写出反向传播同样大有助益。给定形状为 $(B, D)$ 的上游梯度 $\mathbf{dy}$，反向传播公式如下：

$$\mathbf{dz} = \mathbf{dy}\mathbf{W}_3^{\top} \tag{24}$$

$$\mathbf{dx}_2 = \mathbf{dz} * f(\mathbf{x}_1) \tag{25}$$

$$\mathbf{dx}_1 = \mathbf{dz} * f'(\mathbf{x}_1) * \mathbf{x}_2 \tag{26}$$

$$\mathbf{dx} = \mathbf{dx}_1 \mathbf{W}_1^{\top} + \mathbf{dx}_2 \mathbf{W}_2^{\top} \tag{27}$$

$$\mathbf{dW}_3 = \mathbf{z}^{\top}\mathbf{dy} \tag{28}$$

$$\mathbf{dW}_2 = \mathbf{x}^{\top}\mathbf{dx}_2 \tag{29}$$

$$\mathbf{dW}_1 = \mathbf{x}^{\top}\mathbf{dx}_1 \tag{30}$$

其中 $*$ 仍表示逐元素乘法。

在拥有 $N_{\text{DP}}$ 台设备的数据并行下，我们将输入 $\mathbf{x}$ 沿批次维切分为分片 $\mathbf{x}^{(i)}$，每份形状为 $(B / N_{\text{DP}}, D)$。前向传播照常执行，无需任何集合通信，产出形状为 $(B / N_{\text{DP}}, D)$ 的激活 $\mathbf{y}^{(i)}$。在反向传播中，设备 $i$ 同样在按批次切分的激活上照常计算，最终得到局部梯度：

$$\mathbf{dW}_3^{(i)} = \mathbf{z}^{(i)\top}\mathbf{dy}^{(i)} \tag{31}$$

$$\mathbf{dW}_2^{(i)} = \mathbf{x}^{(i)\top}\mathbf{dx}_2^{(i)} \tag{32}$$

$$\mathbf{dW}_1^{(i)} = \mathbf{x}^{(i)\top}\mathbf{dx}_1^{(i)} \tag{33}$$

此时每台设备并未对全部 $B$ 个外积求和，而只持有了属于自己那 $B / N_{\text{DP}}$ 条样本的部分和。因此需要跨设备执行一次 `all-reduce`，以获取完整的全局梯度 $\mathbf{dW}_3, \mathbf{dW}_2, \mathbf{dW}_1$。

> **Problem (`data_parallel_calcs`)：数据并行理论计算（3 分）**
>
> 现在我们已经具备计算数据并行何时受通信瓶颈制约的全部条件。设 $C$（单位 FLOP/s）表示单台加速器的算力吞吐，$W$（单位 B/s）表示每台设备的出向带宽。由此可分别算出计算时间与通信时间。因为计算与通信可以重叠，当通信时间超过计算时间时，系统即进入通信瓶颈。假设所有权重与激活均采用 FP16（即每元素 2 字节）。
>
> **(a)** 在 $N_{\text{DP}}$ 路数据并行下，每台设备计算反向传播需要多少 FLOPs？可忽略所有非矩阵乘法操作。提示：形状为 $(A, B) \times (B, C) \to (A, C)$ 的矩阵乘法耗时 $2ABC$ FLOPs。
>
> **交付物**：用 $B, D, D_{\text{FF}}, N_{\text{DP}}$ 表示的答案，附一句话理由。
>
> **(b)** 在 $N_{\text{DP}}$ 路数据并行下，反向传播需要多少通信时间？
>
> **交付物**：用 $B, D, D_{\text{FF}}, N_{\text{DP}}, W$ 的子集表示的答案，附一句话理由。
>
> **(c)** 固定其余参数，$N_{\text{DP}}$ 最大可以扩展到多少，才不至于陷入通信瓶颈？
>
> **交付物**：一个一侧为 $N_{\text{DP}}$、另一侧为 $B, D, D_{\text{FF}}, C, W$ 子集表达式的不等式，附一句话理由。

### 8.3 全切分数据并行分析（Analyzing Fully Sharded Data Parallel）

接下来分析 FSDP。与 DP 相同，FSDP 沿批次维切分输入与激活；此外，为了节省显存，我们还切分优化器状态、梯度和权重。权重可沿任意一个维度切分，使设备 $i$ 持有权重分片 $\mathbf{W}_1^{(i)}, \mathbf{W}_2^{(i)}, \mathbf{W}_3^{(i)}$，每个分片的元素数量为 $\frac{D D_{\text{FF}}}{N_{\text{FSDP}}}$。

在前向传播中，我们在按批次切分的输入上执行与 DP 相同的前向计算，但在此之前必须先跨设备 `all-gather` 权重分片：

$$\mathbf{W}_1 = \operatorname{all\text{-}gather}\!\left(\left\{\mathbf{W}_1^{(i)}\right\}_{i=0}^{N_{\text{FSDP}}-1}\right) \tag{34}$$

$$\mathbf{W}_2 = \operatorname{all\text{-}gather}\!\left(\left\{\mathbf{W}_2^{(i)}\right\}_{i=0}^{N_{\text{FSDP}}-1}\right) \tag{35}$$

$$\mathbf{W}_3 = \operatorname{all\text{-}gather}\!\left(\left\{\mathbf{W}_3^{(i)}\right\}_{i=0}^{N_{\text{FSDP}}-1}\right) \tag{36}$$

$$(\text{执行批次切分的前向传播}) \tag{37}$$

注意，执行 `all-gather` 的时机具有一定自由度：只需在某个权重被使用前收集完毕，并在用完后立即丢弃以保持低显存即可。为简洁起见，本节将三次 `all-gather` 一并列出。

与前向类似，反向传播开始前同样需要先跨设备 `all-gather` 权重分片。随后执行批次切分的反向传播；但在同步梯度时，我们不再需要 `all-reduce`，因为每台设备只需拿到属于自己那一份权重分片的完整梯度。因此这里改用 `reduce-scatter`：

$$\mathbf{W}_1 = \operatorname{all\text{-}gather}\!\left(\left\{\mathbf{W}_1^{(i)}\right\}_{i=0}^{N_{\text{FSDP}}-1}\right) \tag{38}$$

$$\mathbf{W}_2 = \operatorname{all\text{-}gather}\!\left(\left\{\mathbf{W}_2^{(i)}\right\}_{i=0}^{N_{\text{FSDP}}-1}\right) \tag{39}$$

$$\mathbf{W}_3 = \operatorname{all\text{-}gather}\!\left(\left\{\mathbf{W}_3^{(i)}\right\}_{i=0}^{N_{\text{FSDP}}-1}\right) \tag{40}$$

$$(\text{执行批次切分的反向传播}) \tag{41}$$

$$\mathbf{dW}_1^{(i)} = \operatorname{reduce\text{-}scatter}\!\left(\left\{\mathbf{dW}_1^{(i)}\right\}_{i=0}^{N_{\text{FSDP}}-1}\right) \tag{42}$$

$$\mathbf{dW}_2^{(i)} = \operatorname{reduce\text{-}scatter}\!\left(\left\{\mathbf{dW}_2^{(i)}\right\}_{i=0}^{N_{\text{FSDP}}-1}\right) \tag{43}$$

$$\mathbf{dW}_3^{(i)} = \operatorname{reduce\text{-}scatter}\!\left(\left\{\mathbf{dW}_3^{(i)}\right\}_{i=0}^{N_{\text{FSDP}}-1}\right) \tag{44}$$

注意此处分片记号（上标 $(i)$）存在记法重载：输入到 `reduce-scatter` 的是完整权重形状上的局部样本梯度（部分和），而输出则是切分权重形状上的全局样本梯度（完整和）。

> **Problem (`fsdp_calcs`)：FSDP 理论计算（3 分）**
>
> 在与数据并行计算完全相同的设定下，计算 FSDP 何时进入通信瓶颈。
>
> **(a)** 在 $N_{\text{FSDP}}$ 路 FSDP 下，每台设备计算反向传播需要多少 FLOPs？前向传播呢？
>
> **交付物**：用 $B, D, D_{\text{FF}}, N_{\text{FSDP}}$ 表示的两个答案，各自附一句话理由。
>
> **(b)** 在 $N_{\text{FSDP}}$ 路 FSDP 下，反向传播需要多少通信时间？前向传播呢？
>
> **交付物**：用 $B, D, D_{\text{FF}}, N_{\text{FSDP}}, W$ 子集表示的两个答案，各自附一句话理由。
>
> **(c)** 固定其余参数，在反向传播陷入通信瓶颈之前，$N_{\text{FSDP}}$ 最大可以取到多少？前向传播呢？
>
> **交付物**：两个一侧为 $N_{\text{FSDP}}$、另一侧为 $B, D, D_{\text{FF}}, C, W$ 子集表达式的不等式，各自附一句话理由。

### 8.4 张量并行分析（Analyzing Tensor Parallel）

实践中，FSDP 经常与**张量并行**（Tensor Parallelism, TP）联用。在 TP 中，我们将每个权重矩阵沿输入维度或输出维度切分到多台设备上。沿输入维度切分通常称为**行并行**（Row Parallel），沿输出维度切分则称为**列并行**（Column Parallel）。

具体而言，考虑切分矩阵乘法 $\mathbf{x}\mathbf{W}$，其中 $\mathbf{x}$ 形状为 $(B, D)$，$\mathbf{W}$ 形状为 $(D, D_{\text{FF}})$。在列并行下，每台设备持有形状为 $(D, D_{\text{FF}} / N_{\text{TP}})$ 的分片 $\mathbf{W}^{(i)}$，此时有：

$$\mathbf{x}\mathbf{W} = \operatorname{all\text{-}gather}\!\left(\left\{\mathbf{x}\mathbf{W}^{(i)}\right\}_{i=0}^{N_{\text{TP}}-1}\right) \tag{45}$$

反之，在行并行下，每台设备持有形状为 $(D / N_{\text{TP}}, D_{\text{FF}})$ 的分片 $\mathbf{W}^{(i)}$，并在矩阵乘法前先将输入 $\mathbf{x}$ 切取为形状为 $(B, D / N_{\text{TP}})$ 的切片 $\mathbf{x}^{(i)}$，此时有：

$$\mathbf{x}\mathbf{W} = \operatorname{all\text{-}reduce}\!\left(\left\{\mathbf{x}^{(i)}\mathbf{W}^{(i)}\right\}_{i=0}^{N_{\text{TP}}-1}\right) \tag{46}$$

为了并行化 FFN，我们采用一种经典的张量并行布局：将 $\mathbf{W}_1$ 与 $\mathbf{W}_2$ 设为**列并行**（输出维切分），将 $\mathbf{W}_3$ 设为**行并行**（输入维切分）。由于行并行权重恰好只需要输入的一个切片，这种配对使我们可以直接省去列并行权重之后的 `all-gather`。给定形状为 $(B, D)$ 的输入 $\mathbf{x}$，该策略的前向传播如下：

$$\mathbf{x}_1^{(i)} = \mathbf{x}\mathbf{W}_1^{(i)} \tag{47}$$

$$\mathbf{x}_2^{(i)} = \mathbf{x}\mathbf{W}_2^{(i)} \tag{48}$$

$$\mathbf{z}^{(i)} = f(\mathbf{x}_1^{(i)}) * \mathbf{x}_2^{(i)} \tag{49}$$

$$\mathbf{y}^{(i)} = \mathbf{z}^{(i)}\mathbf{W}_3^{(i)} \tag{50}$$

$$\mathbf{y} = \operatorname{all\text{-}reduce}\!\left(\left\{\mathbf{y}^{(i)}\right\}_{i=0}^{N_{\text{TP}}-1}\right) \tag{51}$$

其中 $\mathbf{W}_1^{(i)}$ 与 $\mathbf{W}_2^{(i)}$ 形状为 $(D, D_{\text{FF}} / N_{\text{TP}})$，$\mathbf{W}_3^{(i)}$ 形状为 $(D_{\text{FF}} / N_{\text{TP}}, D)$。

> **Problem (`tp_calcs`)：张量并行理论计算（4 分）**
>
> 在与 DP、FSDP 相同的设定下，计算 TP 何时成为通信瓶颈。
>
> **(a)** 给定形状为 $(B, D)$ 的输入梯度 $\mathbf{dy}$，写出上述张量并行策略的反向传播方程（其中 $\mathbf{W}_1^{(i)}, \mathbf{W}_2^{(i)}$ 形状为 $(D, D_{\text{FF}} / N_{\text{TP}})$，$\mathbf{W}_3^{(i)}$ 形状为 $(D_{\text{FF}} / N_{\text{TP}}, D)$）。
>
> **交付物**：一组描述反向传播的方程，使用 $\mathbf{dy}$、分片权重（$\mathbf{W}_1^{(i)}, \mathbf{W}_2^{(i)}, \mathbf{W}_3^{(i)}$）、前向保存的激活（$\mathbf{x}, \mathbf{x}_1^{(i)}, \mathbf{x}_2^{(i)}, \mathbf{z}^{(i)}, \mathbf{y}^{(i)}$）、通信原语以及你自行定义的中间变量，最终产出每台设备的权重梯度 $\mathbf{dW}_1^{(i)}, \mathbf{dW}_2^{(i)}, \mathbf{dW}_3^{(i)}$ 以及反向输出 $\mathbf{dx}$。可直接参考第 8.2 节的未切分反向传播并加以改写。
>
> **(b)** 在 $N_{\text{TP}}$ 路 TP 下，每台设备计算前向传播需要多少 FLOPs？反向传播呢？
>
> **交付物**：用 $B, D, D_{\text{FF}}, N_{\text{TP}}$ 表示的两个答案，各自附一句话理由。
>
> **(c)** 在 $N_{\text{TP}}$ 路 TP 下，前向传播需要多少通信时间？反向传播呢？
>
> **交付物**：用 $B, D, D_{\text{FF}}, N_{\text{TP}}, W$ 子集表示的两个答案，各自附一句话理由。
>
> **(d)** 固定其余参数，在反向传播陷入通信瓶颈之前，$N_{\text{TP}}$ 最大可以取到多少？前向传播呢？
>
> **交付物**：两个一侧为 $N_{\text{TP}}$、另一侧为 $B, D, D_{\text{FF}}, C, W$ 子集表达式的不等式，各自附一句话理由。

### 8.5 二维并行（2D Parallelism：FSDP + TP）

现在我们终于可以将并行策略组合起来！本节探讨如何以最优方式组合 FSDP 与 TP。提示：在前面的推导中，你应该已经发现，批大小与模型尺寸参数决定了单轴并行最多能扩展到的设备数量——把这些尺寸放大可以让你在不触碰通信瓶颈的前提下扩展到更多设备。遗憾的是，当批大小超过某一阈值后，梯度噪声大幅衰减，随机梯度下降（SGD）丧失隐式正则化效应，模型泛化性能开始下降，这一临界点常被称为**临界批大小**（Critical Batch Size）；而模型参数规模通常由缩放定律（Scaling Laws）决定（这将是下一次作业的主题）。

在本节的简化设定中，假设所有问题参数（批大小、模型尺寸、通信带宽、加速器算力）均已给定。你的任务是选择最优的 FSDP 与 TP 配比，使系统在保持**计算受限**（Compute-Bound）而非通信受限（Communication-Bound）的前提下，能够扩展到尽可能多的设备。

首先理清 FSDP 与 TP 组合的运作机制。每台设备同时拥有一个 TP 秩 $i \in \{0, \dots, N_{\text{TP}} - 1\}$ 与一个 FSDP 秩 $j \in \{0, \dots, N_{\text{FSDP}} - 1\}$，共同构成包含 $N = N_{\text{TP}} N_{\text{FSDP}}$ 台设备的二维网格。遵循 TP 规则，我们先将 $\mathbf{W}_1, \mathbf{W}_2$ 沿输出维切分、将 $\mathbf{W}_3$ 沿输入维切分，这会引入一次 TP 风格的激活 `all-reduce`。接着叠加 FSDP：我们沿批次维切分输入，并将每个权重矩阵沿**未被 TP 切分的另一个维度**进一步切分。相应地，在执行 TP 风格前向/反向之前需插入 FSDP 风格的权重 `all-gather`，并在 TP 风格反向之后插入权重梯度的 `reduce-scatter`。

最终，设备 $(i, j)$ 持有权重分片 $\mathbf{W}_1^{(i, j)}$ 与 $\mathbf{W}_2^{(i, j)}$（形状均为 $(D / N_{\text{FSDP}}, D_{\text{FF}} / N_{\text{TP}})$）以及 $\mathbf{W}_3^{(i, j)}$（形状为 $(D_{\text{FF}} / N_{\text{TP}}, D / N_{\text{FSDP}})$）。给定按批次切分的输入 $\mathbf{x}^{(j)}$（形状为 $(B / N_{\text{FSDP}}, D)$），二维并行的前向传播可写为：

$$\mathbf{W}_1^{(i)} = \operatorname{all\text{-}gather}\!\left(\left\{\mathbf{W}_1^{(i,j)}\right\}_{j=0}^{N_{\text{FSDP}}-1}\right) \tag{52}$$

$$\mathbf{W}_2^{(i)} = \operatorname{all\text{-}gather}\!\left(\left\{\mathbf{W}_2^{(i,j)}\right\}_{j=0}^{N_{\text{FSDP}}-1}\right) \tag{53}$$

$$\mathbf{W}_3^{(i)} = \operatorname{all\text{-}gather}\!\left(\left\{\mathbf{W}_3^{(i,j)}\right\}_{j=0}^{N_{\text{FSDP}}-1}\right) \tag{54}$$

$$\mathbf{x}_1^{(i,j)} = \mathbf{x}^{(j)}\mathbf{W}_1^{(i)} \tag{55}$$

$$\mathbf{x}_2^{(i,j)} = \mathbf{x}^{(j)}\mathbf{W}_2^{(i)} \tag{56}$$

$$\mathbf{z}^{(i,j)} = f(\mathbf{x}_1^{(i,j)}) * \mathbf{x}_2^{(i,j)} \tag{57}$$

$$\mathbf{y}^{(i,j)} = \mathbf{z}^{(i,j)}\mathbf{W}_3^{(i)} \tag{58}$$

$$\mathbf{y}^{(j)} = \operatorname{all\text{-}reduce}\!\left(\left\{\mathbf{y}^{(i,j)}\right\}_{i=0}^{N_{\text{TP}}-1}\right) \tag{59}$$

最终得到按批次切分的输出 $\mathbf{y}^{(j)}$，形状为 $(B / N_{\text{FSDP}}, D)$。为简洁起见，本节略去反向传播方程，仅聚焦前向传播分析——但至此你已掌握自行写出完整二维并行反向方程所需的全部信息。

> **Problem (`fsdp_tp_calcs`)：二维并行理论计算（6 分）**
>
> 在与前文相同的设定下，计算二维并行何时遭遇通信瓶颈。
>
> **(a)** 在 $N_{\text{FSDP}}$ 路 FSDP + $N_{\text{TP}}$ 路 TP 下，每台设备计算前向传播需要多少 FLOPs？
>
> **交付物**：用 $B, D, D_{\text{FF}}, N_{\text{FSDP}}, N_{\text{TP}}$ 表示的答案，附一句话理由。
>
> **(b)** 在 $N_{\text{FSDP}}$ 路 FSDP + $N_{\text{TP}}$ 路 TP 下，前向传播需要多少通信时间？假设沿不同并行轴的通信可以完全重叠（即 FSDP 轴的集合通信可以与 TP 轴的集合通信并行执行）。
>
> **交付物**：用 $B, D, D_{\text{FF}}, N_{\text{FSDP}}, N_{\text{TP}}, W$ 子集表示的答案，附一句话理由。（提示：由于两轴通信可以重叠，答案应表示为 FSDP 与 TP 两个集合通信开销之间的 $\max$。）
>
> **(c)** 在最优配置 $N_{\text{TP}}$ 与 $N_{\text{FSDP}}$ 下，前向传播进入通信瓶颈之前，总设备数 $N = N_{\text{TP}} N_{\text{FSDP}}$ 最大可以达到多少？
>
> **交付物**：一个一侧为 $N$、另一侧为 $B, D, D_{\text{FF}}, C, W$ 子集表达式的不等式，附若干句子与推导方程说明。
>
> **(d)** 现在假设 FSDP 轴与 TP 轴的集合通信因共享同一套网络资源而**无法重叠**。在最优配置 $N_{\text{TP}}$ 与 $N_{\text{FSDP}}$ 下，前向传播进入通信瓶颈之前，总设备数 $N = N_{\text{TP}} N_{\text{FSDP}}$ 最大可以达到多少？无需考虑将 $N_{\text{TP}}$ 和 $N_{\text{FSDP}}$ 截断为整数。
>
> **交付物**：一个一侧为 $N$、另一侧为 $B, D, D_{\text{FF}}, C, W$ 子集表达式的不等式，附若干句子与推导方程说明。

---

## 9. 排行榜（Leaderboard）

作业二的排行榜评测的是一个 **8B 模型完整训练步**的端到端速度。我们鼓励你动用一切你能想到的系统与算子优化技巧，对代码进行基准测试，全面压榨显存与运行速度。

核心约束是**不得改变模型的输入/输出数值行为**。你的实现将与 `cs336_basics` 目录中的参考模型对照检验。输入评测设定为 **BF16 精度与因果掩码**，你的代码必须通过与常规实现完全相同的正确性测试。此外，提交代码必须由你自己独立编写，不得直接调用或抄袭已有第三方实现。耗时评测将在**两张 B200 GPU** 上执行，样本批大小为 `2`、序列长度为 `32,768`——该配置刻意设定得非常难以塞入显存。完整配置见下文代码。课程组会对排名前 5–10 名的提交进行正确性与性能复核。用于评测你实现耗时的测试代码如下：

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

本地测试调试时，可以适当调小重复时间与预热时间（单位为毫秒 ms）。

以下优化思路既能加快速度，也能帮助模型顺利装入显存：

- 调优核函数的分块大小（使用 Triton Autotune 自动寻优）；
- 调优其他 Triton 与 `torch.compile` 配置参数；
- 实现融合版 AdamW（Fused AdamW）；
- 基础实现显式物化了完整的 logits 张量（形状 `[batch, seq_len, vocab_size]`）。编写融合核函数，将 LM Head 与交叉熵损失（Cross-Entropy Loss）融合在一起，甚至可以直接以融合方式顺带算出反向梯度；
- 进一步改进 FlashAttention：
  - 用 Triton 而非仅用 `torch.compile` 实现反向传播核函数（参见第 4.2.3 节）；
  - 反向传播对输入执行两遍遍历（一遍算 `dQ`，一遍算 `dK` 与 `dV`），彻底规避原子操作与线程块间同步；
  - 开启因果掩码时提前终止程序实例，跳过必然全为零的分块；
  - 将无掩码分块与对角线分块分离处理：无掩码分块完全不做索引比较，对角线分块仅做一次比较；
  - 参照本教程模式，在 Hopper 及更新架构上启用 TMA（Tensor Memory Accelerator）硬件加速特性；
- 仅在显存确有不足时，再按需启用激活检查点以算力换显存。

> **Problem (`leaderboard`)：排行榜——最快训练步（10 分）**
>
> 基准测试将在两张 B200 GPU 上以批大小 `2` 运行。你的提交将依据一个完整训练步（前向传播、损失计算、反向传播与 AdamW 参数更新）的挂钟时间（Wall-Clock Time）进行排名。
>
> 在清空 PyTorch/Triton 缓存的冷启动条件下，你的整个基准评测运行必须在 **10 分钟内**完成，因此请谨慎控制 `torch.compile` 与 Triton Autotune 的激进程度。
>
> **交付物**：包含 AdamW 更新的完整前向+反向训练步最佳挂钟耗时。
>
> 我们预期排行榜提交应优于 `10 秒` 的朴素基线。
>
> 请在以下地址提交你的排行榜结果：`github.com/stanford-cs336/assignment2-systems-leaderboard`

---

## 参考文献（Bibliography）

1. [1] T. Dao, “FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.” [Online]. Available: https://arxiv.org/abs/2307.08691
2. [2] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Re, “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness,” in *Advances in Neural Information Processing Systems*, A. H. Oh, A. Agarwal, D. Belgrave, and K. Cho, Eds., 2022. [Online]. Available: https://openreview.net/forum?id=H4DqfPSibmx
3. [3] M. Milakov and N. Gimelshein, “Online normalizer calculation for softmax.” [Online]. Available: https://arxiv.org/abs/1805.02867
4. [4] H. He, “Making Deep Learning Go Brrrr From First Principles,” 2022. [Online]. Available: https://horace.io/brrr_intro.html
5. [5] S. Rajbhandari, J. Rasley, O. Ruwase, and Y. He, “ZeRO: Memory Optimizations Toward Training Trillion Parameter Models.” 2020.
6. [6] J. Austin et al., “How to Scale Your Model,” 2025.
7. [7] H. Z. P. N. M. M. L. W. T. W. Nouamane Tazi Ferdinand Mom, “The Ultra-Scale Playbook: Training LLMs on GPU Clusters.” 2025.
