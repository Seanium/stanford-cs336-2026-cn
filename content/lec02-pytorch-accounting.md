本讲系统讲解 **PyTorch 张量机制**与大模型训练的**资源核算**（Resource Accounting），完整对应官方讲义源码 [`lecture_02.py`](https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py)。

## 课程通知与本讲目标

课程行政与研究进展速览：

- 加入 CS336 Slack 频道；
- 使用 **Stanford** 邮箱注册 Modal 算力平台；
- 阅读 [AI 策略指南（AI policy guide）](https://docs.google.com/document/d/1SZAlExB1qAc9izHt54gwunNpjKE6wXb8Y7yA_e-baK8/edit?tab=t.0)；
- 阅读 [集群使用指南（cluster guide）](https://docs.google.com/document/d/1cHE0iKVyXLJ3XpIs2XuXTmZ-HMmPk2hIPeCvy-AydMg/edit?tab=t.otis27tacaef)；
- **Marin $10^{23}$ FLOPs** 训练任务已完工，实测结果与缩放律[预测曲线高度吻合](https://x.com/WilliamBarrHeld/status/2039373983632814318)。

![Marin 1e23 FLOPs 训练曲线与预测对比](https://pbs.twimg.com/media/HE1P1HmaUAAjLXF?format=jpg&name=medium)

上一讲回顾了课程全局概览与分词（Tokenization），本讲转向系统底层的**资源核算**。核心问题是：**在固定硬件资源（算力与显存）的约束下，如何训练出最优模型**？换言之，即最大化**计算效率**（Computational Efficiency）。要做到这一点，前提是能够精确核算任意计算任务所需的算力与显存开销。

本讲需要掌握三个层面的知识：

- **机制**（Mechanics）：直截了当的 PyTorch 语义与底层操作；
- **思维习惯**（Mindset）：养成随时进行资源核算的工程意识；
- **定量直觉**（Intuitions）：理解算力与显存究竟消耗在何处——本讲不涉及机器学习调参玄学，只算系统账本。

---

## 两个启发式估算问题（Motivating Questions）

在展开细节前，先通过“信封背面计算”（Back-of-the-envelope calculation / Napkin math）快速建立集群级资源直觉。

### 问题一：70B 模型训练耗时估算

**问题**：在 1024 张 NVIDIA H100 GPU 上，用 15T tokens 训练一个 70B 参数的模型需要多少天？

```python
total_flops = 6 * 70e9 * 15e12  # @inspect total_flops
h100_flop_per_sec = 1979e12 / 2
mfu = 0.5
flops_per_day = h100_flop_per_sec * mfu * 1024 * 60 * 60 * 24  # @inspect flops_per_day
days = total_flops / flops_per_day  # @inspect days
```

逐项核算如下：

- **总计算量**：前向加反向每 token 约消耗 $6N$ 次浮点运算，即

$$\text{total\_flops} = 6 \times (70 \times 10^9) \times (15 \times 10^{12}) = 6.3 \times 10^{24}\text{ FLOPs}$$

- **单卡峰值算力**：H100 BF16 稠密计算峰值为 $1979 / 2 = 989.5\text{ TFLOP/s}$（官方规格表中的 $1979\text{ TFLOP/s}$ 包含 2:4 结构化稀疏）；
- **单日集群有效算力**：假设模型算力利用率 $\text{MFU} = 0.5$，

$$\text{flops\_per\_day} = 989.5 \times 10^{12} \times 0.5 \times 1024 \times 86400 \approx 4.3775 \times 10^{22}\text{ FLOPs/天}$$

- **预计耗时**：

$$\text{days} = \frac{6.3 \times 10^{24}}{4.3775 \times 10^{22}} \approx 143.9\text{ 天}$$

### 问题二：8 张 H100 可训练的最大模型规模

**问题**：使用 AdamW 优化器，在 8 张 80GB H100 GPU 上最多能训练多大参数量的模型？

```python
h100_bytes = 80e9  # @inspect h100_bytes
bytes_per_parameter = 2 + 2 + (4 + 4)  # parameters (2), gradients (2), optimizer state (4 + 4) @inspect bytes_per_parameter
num_parameters = (h100_bytes * 8) / bytes_per_parameter  # @inspect num_parameters
```

逐项核算如下：

- **总显存**：$8 \times 80 \times 10^9 = 640\text{ GB}$；
- **单参数显存占用**：参数（BF16，2 字节）+ 梯度（BF16，2 字节）+ AdamW 优化器状态（FP32 一阶矩与二阶矩，$4 + 4 = 8$ 字节）$= 12\text{ bytes/param}$；
- **最大参数量上界**：

$$\text{num\_parameters} = \frac{640 \times 10^9}{12} \approx 5.33 \times 10^{10}\text{（约 53.3B 参数）}$$

> **关键前提**（Caveat）：上述估算**尚未计入中间激活值**（Activations）的显存占用（它与批大小和序列长度成正比），因此 $53.3\text{B}$ 仅是一个理论上界。

这类粗略估算虽不追求字节级精确，却能让我们在写代码之前迅速摸清资源量级。

---

## 显存核算：张量基础、浮点格式与 GPU 内存

### 张量基础（Tensors Basics）

**张量**（Tensors）是深度学习框架中存储一切对象的基本构建块：

- **数据**（Data）
- **模型参数**（Parameters）
- **梯度**（Gradients）
- **优化器状态**（Optimizer State）
- **中间激活值**（Activations）

以真实前沿模型为例，可以参考 [DeepSeek v3.2 论文](https://arxiv.org/abs/2512.02556) 以及 [Hugging Face 上的 DeepSeek-V3.2 参数索引文件 `model.safetensors.index.json`](https://huggingface.co/deepseek-ai/DeepSeek-V3.2?show_file_info=model.safetensors.index.json)，观察千亿级参数是如何被组织为具体张量的。

每个张量都有**阶数**（Rank），即其维度的数量：

```python
x = torch.zeros(4)        # rank 1 tensor (vector) @inspect x
x = torch.zeros(4, 8)     # rank 2 tensor (matrix) @inspect x
x = torch.zeros(4, 8, 2)  # rank 3 tensor @inspect x
```

在 Transformer 模型中，通常会遇到 4 阶张量：

```python
B = 32   # Batch size
S = 16   # Sequence length
H = 16   # Number of heads
D = 64   # Hidden dimension per head
x = torch.zeros(B, S, H, D)
```

### 张量显存与浮点格式演进（Tensors Memory）

张量中的元素通常是浮点数。一个张量的内存占用由两个因素决定：

1. **元素总数**（`x.numel()`）；
2. **单个元素的数据类型字节数**（`x.element_size()`）。

#### fp32（单精度浮点数）

参考：[Wikipedia — Single-precision floating-point format](https://en.wikipedia.org/wiki/Single-precision_floating-point_format)

![FP32 单精度浮点数位宽分布：1 位符号位、8 位指数位、23 位尾数位](/assets/images/fp32.png)

**fp32**（又称 `float32` 或单精度）是 PyTorch 的默认数据类型。在传统科学计算中，fp32 是基线精度，部分场景甚至需要双精度（fp64）；但在深度学习中，数值精度可以放宽得多。

```python
x = torch.zeros(4, 8)  # @inspect x
assert x.dtype == torch.float32  # Default type
assert x.numel() == 4 * 8
assert x.element_size() == 4  # Float is 4 bytes
assert get_memory_usage(x) == 4 * 8 * 4  # 128 bytes
```

看一个 GPT-3 前馈网络（Feedforward Layer）中的单个权重矩阵所占用的显存：

```python
assert get_memory_usage(torch.empty(12288 * 4, 12288)) == 2304 * 1024 * 1024  # 2.3 GB @stepover
```

仅这一个矩阵就包含 $49152 \times 12288 = 603{,}979{,}776$ 个元素，在 fp32 下占用 $2304\text{ MiB} = 2.25\text{ GiB}$（约 2.3 GB）。

#### fp16（半精度浮点数）

参考：[Wikipedia — Half-precision floating-point format](https://en.wikipedia.org/wiki/Half-precision_floating-point_format)

![FP16 半精度浮点数位宽分布：1 位符号位、5 位指数位、10 位尾数位](/assets/images/fp16.png)

**fp16**（又称 `float16` 或半精度）将单元素显存占用减半至 2 字节，但它的**动态范围**（Dynamic Range，尤其是对极小数的表示能力）非常有限：

```python
x = torch.zeros(4, 8, dtype=torch.float16)  # @inspect x
assert x.element_size() == 2

x = torch.tensor([1e-8], dtype=torch.float16)  # @inspect x
assert x == 0  # Underflow!
```

像 $10^{-8}$ 这样的微小梯度在 fp16 下会直接**下溢**（Underflow）为零；训练中一旦发生下溢，很容易引发数值不稳定甚至训练崩溃。

#### bf16（脑浮点数）

参考：[Wikipedia — Bfloat16 floating-point format](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format)

![BF16 脑浮点数位宽分布：1 位符号位、8 位指数位、7 位尾数位](/assets/images/bf16.png)

Google Brain 在 2018 年提出了 **bf16**（Brain Floating Point）以解决 fp16 动态范围不足的痛点。bf16 与 fp16 占用相同的 2 字节内存，却保留了与 fp32 完全一致的 8 位指数位，因而具备与 fp32 相同的动态范围。唯一代价是尾数位缩减为 7 位，分辨率变粗，但深度学习对尾数精度的敏感度远低于动态范围：

```python
x = torch.tensor([1e-8], dtype=torch.bfloat16)  # @inspect x
assert x != 0  # No underflow!
```

#### 混合精度训练（Mixed Precision）

上述数值特性对训练策略的直接启示如下：

- 全程使用 fp32 训练稳定性最好，但显存开销过大；
- 全程使用 fp16 甚至全 bf16 仍存在风险，容易出现训练不稳定。

标准解法是**混合精度训练**（Mixed Precision Training，见 [Micikevicius et al., arXiv:1710.03740](https://arxiv.org/pdf/1710.03740.pdf)）：

- **参数、激活值、梯度**：使用 bf16；
- **优化器状态**：使用 fp32（避免多步累积的小幅更新在低精度下被吞噬）。

PyTorch 提供了**自动混合精度**（Automatic Mixed Precision，AMP）库（见 [PyTorch AMP 官方文档](https://pytorch.org/docs/stable/amp.html)），会在安全的前提下自动将算子转换为 bf16（例如矩阵乘法转 bf16，而 `exp` 等数值敏感操作保持高精度）：

```python
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    x = torch.zeros(4, 8)  # @inspect x
```

#### fp8（8 位浮点数）

2022 年，受机器学习工作负载驱动，**fp8** 被正式标准化（参考 [NVIDIA Transformer Engine FP8 Primer](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html) 与论文 [FP8 Formats for Deep Learning, arXiv:2209.05433](https://arxiv.org/pdf/2209.05433.pdf)）。

![NVIDIA FP8 两种标准格式 E4M3 与 E5M2 位宽布局](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/_images/fp8_formats.png)

H100 GPU 原生支持两种 FP8 变体：

- **E4M3**：4 位指数、3 位尾数，数值范围 $[-448, 448]$，精度较高，常用于前向权重与激活；
- **E5M2**：5 位指数、2 位尾数，数值范围 $[-57344, 57344]$，动态范围更广，常用于反向梯度。

#### fp4 与 NVFP4（4 位浮点数）

2025 年，NVIDIA 推出了 **[NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)**，每个数值仅占 **4 比特**。其可表示的离散基准值仅有 15 个：

$$\{-6,\ -4,\ -3,\ -2,\ -1.5,\ -1.0,\ -0.5,\ 0.0,\ 0.5,\ 1.0,\ 1.5,\ 2,\ 3,\ 4,\ 6\}$$

NVFP4 为每个数值块（Block）配备独立的缩放因子（Scale Factor），从而在极低位宽下仍能获得较大的有效动态范围——限制仅在于相邻元素不能彼此悬殊过大。NVIDIA 的 **Nemotron 3 Super** 模型已经直接采用 NVFP4 完成训练（见 [NVIDIA Nemotron 3 Super 技术报告](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf)）。需要指出的是，这类超低精度数值格式的大部分缩放与转换逻辑封装在 NVIDIA 底层库（如 Transformer Engine）中，并不完全暴露给上层用户手动控制。

| 数据类型 | 位宽 | 字节数 | 位分布（符号 / 指数 / 尾数） | 动态范围特点 | 训练中的典型用途 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **FP32** | 32 bit | 4 B | 1 / 8 / 23 | 范围广、精度高 | 优化器状态、主权重、数值敏感算子 |
| **FP16** | 16 bit | 2 B | 1 / 5 / 10 | 极小数易下溢（`1e-8 -> 0`） | 早期混合精度（需搭配 Loss Scaling） |
| **BF16** | 16 bit | 2 B | 1 / 8 / 7 | 动态范围与 FP32 一致 | 现代大模型参数、激活值、梯度 |
| **FP8 (E4M3 / E5M2)** | 8 bit | 1 B | 1/4/3 或 1/5/2 | E4M3 $[-448, 448]$；E5M2 $[-57344, 57344]$ | H100/Blackwell 矩阵乘加速与低精度训练 |
| **NVFP4** | 4 bit | 0.5 B | 15 个离散值 + 块级缩放因子 | 依靠块级 Scale 维持动态范围 | Blackwell 推理与前沿超低精度训练（如 Nemotron 3 Super） |

### GPU 上的张量（Tensors on GPUs）

默认情况下，PyTorch 创建的张量存储在 CPU 内存中：

```python
x = torch.zeros(32, 32)
assert x.device == torch.device("cpu")
```

![CPU 与 GPU 内存空间及互联架构示意图](/assets/images/cpu-gpu.png)

要发挥 GPU 的大规模并行算力，必须将张量搬运至 GPU 显存，或者直接在 GPU 设备上下文中创建：

```python
device = cuda_if_available()  # @inspect device

# 方式一：将已有张量搬移至 GPU 显存
x = x.to(device)

# 方式二：直接在 GPU 上创建张量
with torch.device(device):
    x = torch.zeros(32, 32)
    assert x.device == device
```

---

## 算力核算：`einops`、FLOPs 与 MFU

### 使用 `einops` 进行维度安全的张量编程

先看一段传统的 PyTorch 代码：

```python
x = torch.ones(2, 2, 3)      # batch seq hidden  @inspect x
y = torch.ones(2, 2, 3)      # batch seq hidden  @inspect y
z = x @ y.transpose(-2, -1)  # batch seq seq  @inspect z
```

这种依赖位置索引（例如 `-2, -1` 究竟对应哪两个维度？）的写法非常容易出错。

**`einops`** 是一个以**显式命名维度**为核心理念的张量操作库，灵感源自爱因斯坦求和约定（Einstein, 1916）（参考：[Einops 官方教程](https://einops.rocks/1-einops-basics/)）。核心原语包括 `einsum`、`reduce` 和 `rearrange`。

#### 1. `einsum`：带维度账本的广义矩阵乘法

```python
x = torch.ones(3, 4)  # seq1 hidden @inspect x
y = torch.ones(4, 3)  # hidden seq2 @inspect y

# Old way
z = x @ y   # seq1 seq2 @inspect z

# New (einops) way
z = einsum(x, y, "seq1 hidden, hidden seq2 -> seq1 seq2")  # @inspect z
```

看一个带批处理维度的复杂例子：

```python
x = torch.ones(2, 3, 4)  # batch seq1 hidden @inspect x
y = torch.ones(2, 3, 4)  # batch seq2 hidden @inspect y

# Old way
z = x @ y.transpose(-2, -1)  # batch seq1 seq2  @inspect z

# New (einops) way
z = einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")  # @inspect z

# Or can use `...` to represent broadcasting over any number of dimensions
z = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")  # @inspect z
```

规则非常清晰：**凡是在输入中命名、但未出现在输出中的维度，都会自动沿该维度求和消去**；省略号 `...` 表示对任意数量的前导维度进行广播。

#### 2. `reduce`：单张量规约

可以通过指定操作（如 `sum`、`mean`、`max`、`min`）对单个张量进行降维规约：

```python
x = torch.ones(2, 3, 4)  # batch seq hidden @inspect x

# Old way
y = x.sum(dim=-1)  # @inspect y

# New (einops) way
y = reduce(x, "... hidden -> ...", "sum")  # @inspect y
```

#### 3. `rearrange`：拆分与合并复合维度

有时一个物理维度实际上展平了两个逻辑维度（例如多头注意力中的 `total_hidden = heads * hidden1`），我们需要只对其中一个子维度做线性变换：

```python
x = torch.ones(3, 8)  # seq total_hidden @inspect x
# ...where `total_hidden` is a flattened representation of `heads * hidden1`
w = torch.ones(4, 4)  # hidden1 hidden2 @inspect w

# Break up `total_hidden` into two dimensions (`heads` and `hidden1`)
x = rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)  # @inspect x

# Perform the transformation by `w`
x = einsum(x, w, "... hidden1, hidden1 hidden2 -> ... hidden2")  # @inspect x

# Combine `heads` and `hidden2` back together
x = rearrange(x, "... heads hidden2 -> ... (heads hidden2)")  # @inspect x
```

### 张量运算的 FLOPs 与 MFU 核算

梳理完张量操作后，我们来量化它们的计算开销。一次**浮点运算**（Floating-point operation，FLOP）指一次基本的算术操作，例如加法（$x + y$）或乘法（$xy$）。

务必严格区分两个读音完全相同、极易混淆的缩写：

- **FLOPs**：浮点运算总数（Floating-point operations），衡量**完成了多少计算量**；
- **FLOP/s**（也常写作 FLOPS）：每秒浮点运算次数（Floating-point operations per second），衡量**硬件的计算速度**。

#### 算力量级直觉

- 训练 **GPT-3**（2020）共消耗 $3.14 \times 10^{23}\text{ FLOPs}$（参考：[Demystifying GPT-3](https://lambdalabs.com/blog/demystifying-gpt-3)）；
- 训练 **GPT-4**（2023）据推测消耗约 $2 \times 10^{25}\text{ FLOPs}$（参考：[GPT-4 Details Revealed](https://patmcguinness.substack.com/p/gpt-4-details-revealed)）；
- 单张 **NVIDIA H100** 在稀疏模式下的峰值算力为 $1979\text{ TFLOP/s}$，稠密模式下为其一半即 $989.5\text{ TFLOP/s}$（参考：[NVIDIA Tensor Core GPU Datasheet](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)）。

计算 8 张 H100 连续运行 2 周的理论总算力：

```python
h100_flop_per_sec = 1979e12 / 2

# 8 H100s for 2 weeks:
total_flops = 8 * 2 * (60 * 60 * 24 * 7) * h100_flop_per_sec  # @inspect total_flops
```

代入得 $\text{total\_flops} = 16 \times 604800 \times 989.5 \times 10^{12} \approx 9.575 \times 10^{21}\text{ FLOPs}$。

#### 线性层矩阵乘法的 FLOPs 实测

考虑输入矩阵 $x \in \mathbb{R}^{B \times D}$ 与权重矩阵 $w \in \mathbb{R}^{D \times K}$ 的矩阵乘法 $y = xw$：

```python
if torch.cuda.is_available():
    B = 16384  # Number of points
    D = 32768  # Dimension of each point
    K = 8192   # Number of outputs
else:
    B = 1024
    D = 256
    K = 64

x = torch.ones(B, D, device=cuda_if_available())
w = torch.randn(D, K, device=cuda_if_available())
y = x @ w

# 对每一个 (i, j, k) 三元组，包含一次乘法 x[i][j] * w[j][k] 和一次累加加法
actual_num_flops = 2 * B * D * K  # @inspect actual_num_flops

# 实际计时并换算实测吞吐率 (FLOP/s)
actual_time = benchmark(lambda: x @ w)  # @inspect actual_time
actual_flop_per_sec = actual_num_flops / actual_time  # @inspect actual_flop_per_sec

# 查询当前 GPU 在对应 dtype 下的官方峰值算力
promised_flop_per_sec = get_promised_flop_per_sec(x.dtype)  # @inspect promised_flop_per_sec
```

每款 GPU 的规格书都会给出标称峰值算力（如 [H100 规格书](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)），**且峰值算力高度依赖于数据类型**（例如 H100 上 FP32 仅为 $67.5\text{ TFLOP/s}$，而 BF16/FP16 高达 $989.5\text{ TFLOP/s}$）。

#### 模型算力利用率（Model FLOPs Utilization, MFU）

$$\text{MFU} = \frac{\text{actual FLOP/s}}{\text{promised FLOP/s}}\quad\text{（忽略通信与框架开销）}$$

```python
mfu = actual_flop_per_sec / promised_flop_per_sec if promised_flop_per_sec else None  # @inspect mfu
```

在工程实践中，达到 $\text{MFU} \ge 0.5$ 通常就已经相当优秀。那么，**为什么 MFU 往往难以接近 1**？要回答这个问题，必须深入 GPU 内部计算与访存的关系。

---

## 算术强度与 Roofline 性能分析

![计算单元与内存之间的搬运与计算流程示意图](/assets/images/compute-memory.png)

在加速器上执行任意一次计算都包含三个步骤：

1. 将输入数据从显存（Memory）搬运到计算单元（Accelerator）；
2. 在计算单元上执行算术运算；
3. 将输出数据从计算单元写回显存。

整个过程的耗时取决于两项硬件指标：

1. **加速器算力**（FLOP/s）；
2. **显存带宽**（bytes/s）。

以 H100 为例：

```python
assert h100_flop_per_sec == 1979e12 / 2  # Half without sparsity (989.5 TFLOP/s)
assert h100_bytes_per_sec == 3.35e12     # 3.35 TB/s
```

由此可定义两个核心比值：

- **硬件加速比 / 加速器强度**（Accelerator Intensity）：加速器每搬运 1 字节数据能够完成多少次浮点运算。对 H100（BF16 稠密）而言：

$$\text{H100 Accelerator Intensity} = \frac{989.5 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ bytes/s}} \approx 295.4\text{ FLOP/byte}$$

- **算术强度**（Arithmetic Intensity）：特定计算任务每搬运 1 字节数据实际包含多少次浮点运算，即 $\text{AI} = \text{FLOPs} / \text{bytes}$。

假设通信（数据搬运）与计算可以完美重叠，总耗时为 $T_{\text{total}} = \max(T_{\text{comm}}, T_{\text{comp}})$，由此直接判定性能瓶颈：

- **内存带宽受限**（Memory-bound）：$T_{\text{comm}} > T_{\text{comp}}$，等价于 $\text{算术强度} < \text{加速器强度}$；
- **算力受限**（Compute-bound）：$T_{\text{comp}} > T_{\text{comm}}$，等价于 $\text{算术强度} > \text{加速器强度}$。

下面按算术强度由低到高逐一剖析五类典型算子（均为 BF16，每元素 2 字节）。

### 1. ReLU 激活函数

```python
n = 1024 * 1024
x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
y = torch.relu(x)

bytes = (2 * n) + (2 * n)  # Read x, write y (bf16 is 2 bytes/float)
flops = n  # n comparisons

communication_time = bytes / h100_bytes_per_sec  # @inspect communication_time
computation_time = flops / h100_flop_per_sec  # @inspect computation_time

# Assume we can overlap communication and computation perfectly.
total_time = max(communication_time, computation_time)  # @inspect total_time

# Alternative way to see this:
h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec  # @inspect h100_accelerator_intensity
arithmetic_intensity = flops / bytes  # ~1/4 @inspect arithmetic_intensity

assert arithmetic_intensity < h100_accelerator_intensity
```

ReLU 的算术强度仅为 $n / (4n) = 0.25\text{ FLOP/byte}$，远低于 H100 的 $295.4\text{ FLOP/byte}$，属于严重的**内存带宽受限**。绝大多数简单算子都处于这一状态。

### 2. GeLU 激活函数

考虑近似公式 $\text{GELU}(x) = 0.5\,x\left(1 + \tanh\left(\sqrt{2/\pi}\,(x + 0.044715\,x^3)\right)\right)$：

```python
n = 1024 * 1024
x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
y = F.gelu(x)  # GELU(x) = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))

bytes = (2 * n) + (2 * n)  # Read x, write y (bf16 is 2 bytes/float)
flops = 20 * n  # tanh can be approximated in various ways (e.g., polynomials)

arithmetic_intensity = flops / bytes  # @inspect arithmetic_intensity

h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec  # @inspect h100_accelerator_intensity
assert arithmetic_intensity < h100_accelerator_intensity
```

GeLU 每搬运 1 字节大约执行 $20n / (4n) = 5\text{ FLOPs}$，算术强度比 ReLU 高出 20 倍，但依然远低于 $295.4\text{ FLOP/byte}$，仍然完全受限于显存带宽。这带来一个反直觉的工程结论：**在单独执行的情况下，ReLU 并不比 GeLU 更快**，因为两者的耗时都由完全相同的访存量（读 $x$、写 $y$）决定。

### 3. 向量点积（Dot Product）

```python
n = 1024 * 1024
x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
w = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
y = x @ w

bytes = (2 * n) + (2 * n) + 2  # Read x, read w, write y
flops = 2 * n - 1  # n multiplications, n-1 additions

arithmetic_intensity = flops / bytes  # ~1/2 @inspect arithmetic_intensity

h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec  # @inspect h100_accelerator_intensity
assert arithmetic_intensity < h100_accelerator_intensity
```

算术强度约 $0.5\text{ FLOP/byte}$，依然是**内存带宽受限**。

### 4. 矩阵-向量乘法（Matrix-Vector Product）

```python
n = 1024
x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
w = torch.ones(n, n, dtype=torch.bfloat16, device=cuda_if_available())
y = x @ w

bytes = (2 * n) + (2 * n * n) + (2 * n)  # Read x, read w, write y
flops = n * (2 * n - 1)  # n dot-products

arithmetic_intensity = flops / bytes  # ~1 @inspect arithmetic_intensity

h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec  # @inspect h100_accelerator_intensity
assert arithmetic_intensity < h100_accelerator_intensity
```

读入 $n \times n$ 的权重矩阵后每个权重只参与一次乘加运算，算术强度约 $1\text{ FLOP/byte}$，依然是**内存带宽受限**。

### 5. 矩阵-矩阵乘法（Matrix Multiplication）

```python
n = 1024
x = torch.ones(n, n, dtype=torch.bfloat16, device=cuda_if_available())
w = torch.ones(n, n, dtype=torch.bfloat16, device=cuda_if_available())
y = x @ w

bytes = (2 * n * n) + (2 * n * n) + (2 * n * n)  # Read x, read w, write y
flops = n * n * (2 * n - 1)  # n^2 dot products

arithmetic_intensity = flops / bytes  # ~n/3 @inspect arithmetic_intensity

h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec  # @inspect h100_accelerator_intensity
assert arithmetic_intensity > h100_accelerator_intensity
```

当 $n = 1024$ 时，访存量按 $O(n^2)$ 增长（$6n^2$ 字节），而计算量按 $O(n^3)$ 增长（$\approx 2n^3$ FLOPs），算术强度达到：

$$\text{AI} = \frac{n^2(2n - 1)}{6n^2} \approx \frac{n}{3} \approx 341.2\text{ FLOP/byte} > 295.4\text{ FLOP/byte}$$

**终于进入算力受限区！**

这一对比揭示了大模型训练与推理的根本性能差异：

- 只要矩阵维度足够大，矩阵-矩阵乘法就是**算力受限**的，能够打满加速器算力——**Transformer 训练阶段**的核心正是大规模矩阵乘法；
- **矩阵-向量乘法**则是自回归**推理阶段**（单样本逐 token 解码）的典型形态，这正是大模型推理通常受限于显存带宽的根本原因；
- 此外，算术强度与加速器强度都依赖于数据精度（例如 BF16 与 FP32 的硬件峰速与字节数均不相同）。

| 算子（BF16） | 访存字节数（bytes） | 浮点运算量（FLOPs） | 算术强度（FLOP/byte） | H100 瓶颈类型 |
| :--- | :--- | :--- | :---: | :--- |
| ReLU | $4n$ | $n$ | $0.25$ | 内存带宽受限 |
| GeLU | $4n$ | $\approx 20n$ | $\approx 5$ | 内存带宽受限 |
| 向量点积 | $4n + 2$ | $2n - 1$ | $\approx 0.5$ | 内存带宽受限 |
| 矩阵-向量乘法 | $2n^2 + 4n$ | $n(2n - 1)$ | $\approx 1$ | 内存带宽受限 |
| 矩阵-矩阵乘法（$n=1024$） | $6n^2$ | $n^2(2n - 1)$ | $\approx n/3 \approx 341.2$ | **算力受限** |

### Roofline 模型与 MFU 的关系

可以用 **Roofline 图**（屋顶线模型）直观呈现算术强度与硬件实测性能之间的关系（参考：[How to Scale Your Model — Roofline](https://jax-ml.github.io/scaling-book/roofline/)）：

![Roofline 屋顶线性能模型示意图](https://jax-ml.github.io/scaling-book/assets/img/roofline-improved-1400.webp)

读图要点：

- 横轴上的每一个切面对应一项特定计算任务及其算术强度；
- 每一条分段线性折线对应一款特定硬件设备；
- 折线的**拐点**（Kink）即为该硬件的**加速器强度**——从内存带宽受限过渡到算力受限的临界点。

由此可将 Roofline 分析直接与 MFU 建立定量联系：

$$\text{MFU} = \min\left(1,\ \frac{\text{arithmetic intensity}}{\text{accelerator intensity}}\right)$$

---

## 训练全流程的显存与算力核算

### 深度网络模型定义（Deep Network）

![L 层深度神经网络前向与反向数据流结构图](/assets/images/deep-network.png)

考虑一个包含 $L$ 层、输入/激活/输出维度均为 $D$ 的深度网络，每层由一次线性变换与 ReLU 非线性组成：

```python
class Block(nn.Module):
    """Simple block that applies a linear transformation followed by a ReLU nonlinearity."""
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dim) / math.sqrt(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x @ self.weight  # Linear
        x = F.relu(x)        # Activation
        return x


class DeepNetwork(nn.Module):
    """Map `dim`-vector to a `dim`-vector."""
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Block(dim) for i in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply all the layers sequentially
        for layer in self.layers:
            x = layer(x)  # @stepover
        return x
```

实例化该网络并执行一次前向传播，总参数量为 $D^2 L$：

```python
# Define the network
D = 8  # Dimensionality of input, activations, and output
L = 3  # Number of layers
model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available())

num_parameters = get_num_parameters(model)  # @inspect num_parameters @stepover
assert num_parameters == (D * D) * L

# Run the model on a batch of data
B = 4  # Batch size
x = torch.randn(B, D, device=cuda_if_available())  # @inspect x
y = model(x)  # @inspect y
```

### 梯度计算基础（Gradients Basics）

前面我们构建了张量并执行了前向传播（Forward），现在来看如何通过反向传播（Backward）计算梯度。以最简单的线性模型为例：

$$y = \frac{1}{2}(x \cdot w - 5)^2$$

```python
# Forward pass: compute loss
x = torch.tensor([1., 2, 3])
w = torch.tensor([1., 1, 1], requires_grad=True)  # Want gradient
pred_y = x @ w
loss = 0.5 * (pred_y - 5).pow(2)

# Backward pass: compute gradients
loss.backward()
assert torch.equal(w.grad, torch.tensor([1, 2, 3]))  # @inspect w.grad
```

前向计算得 $\text{pred\_y} = 1 + 2 + 3 = 6$，$\text{loss} = 0.5 \times (6 - 5)^2 = 0.5$；反向求导得 $\nabla_w \text{loss} = (\text{pred\_y} - 5)\,x = 1 \cdot [1, 2, 3] = [1, 2, 3]$。

### 反向传播的 FLOPs 核算与 $6ND$ 法则

![深度网络各层激活与梯度反传路径示意图](/assets/images/deep-network.png)

下面通过一个简化的两层线性网络，精确推导反向传播所需的浮点运算量：

```python
B = 1024  # Number of points
D = 256   # Dimension

# Define a simplified model (2-layer linear network):
x = torch.ones(B, D, device=cuda_if_available())
w1 = torch.randn(D, D, device=cuda_if_available(), requires_grad=True)
w2 = torch.randn(D, D, device=cuda_if_available(), requires_grad=True)

# Forward pass
h1 = einsum(x, w1, "batch in, in out -> batch out")  # x @ w1
h2 = einsum(h1, w2, "batch in, in out -> batch out")  # h1 @ w2
loss = (h2.mean() - 0)**2  # Regress everything to 0 (arbitrary)

# Backward pass
h1.retain_grad()  # For debugging
h2.retain_grad()  # For debugging
loss.backward()
```

#### 聚焦单层（`h2 = h1 @ w2`）

- **前向传播**：一次矩阵乘法，共消耗

$$\text{num\_forward\_flops} = 2 B D^2$$

```python
num_forward_flops = 2 * B * D * D   # @inspect num_forward_flops
```

- **反向传播**：已知上游传回的 `h2.grad`，我们需要分别计算两个梯度：
  - 对输入的梯度：`h1.grad` $= \frac{\partial \text{loss}}{\partial h_1}$（用于继续向前一层反向传播）；
  - 对权重的梯度：`w2.grad` $= \frac{\partial \text{loss}}{\partial w_2}$（用于更新本层参数）。

这两个梯度各自对应一次与前向同规模的矩阵乘法：

```python
h1_grad = einsum(h2.grad, w2, "batch out, in out -> batch in")
assert torch.allclose(h1.grad, h1_grad)

w2_grad = einsum(h2.grad, h1, "batch out, batch in -> in out")
assert torch.allclose(w2.grad, w2_grad)

num_backward_flops = (2 * B * D * D) + (2 * B * D * D)  # @inspect num_backward_flops
```

因此，**反向传播的计算量是前向传播的 2 倍**（$4BD^2$ vs. $2BD^2$）。

#### 汇总至整个网络

将上述结论应用到网络中的全部参数，可得单步训练的经典 FLOPs 公式：

- **前向传播**：$2 \times (\text{数据点数}) \times (\text{参数量})\text{ FLOPs}$；
- **反向传播**：$4 \times (\text{数据点数}) \times (\text{参数量})\text{ FLOPs}$；
- **单步总计**：$6 \times (\text{数据点数}) \times (\text{参数量})\text{ FLOPs}$。

该公式虽然是在多层感知机（MLP）上推导得出，但在**短上下文长度**条件下，它对 Transformer 模型同样是非常精准的近似。

### 优化器实现与单步训练总账（Optimizer Accounting）

常见自适应优化器的演进脉络可以简洁概括为：

- **Momentum** = SGD + 梯度 `grad` 的指数滑动平均；
- **AdaGrad** = SGD + 除以历史梯度平方累积 `grad^2` 的平方根；
- **RMSProp** = AdaGrad，但将梯度平方累积改为指数滑动平均；
- **Adam** = RMSProp + Momentum。

下面从零实现 **AdaGrad** 优化器（原论文：[Duchi, Hazan & Singer, 2011](https://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf)）：

```python
class AdaGrad(torch.optim.Optimizer):
    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.01):
        super(AdaGrad, self).__init__(params, dict(lr=lr))

    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                # Optimizer state
                state = self.state[p]
                grad = p.grad.data

                # Get squared gradients g2 = sum_{i<t} g_i^2
                g2 = state.get("g2", torch.zeros_like(grad))

                # Update optimizer state
                g2 += torch.square(grad)
                state["g2"] = g2

                # Update parameters
                p.data -= lr * grad / torch.sqrt(g2 + 1e-5)
```

将其接入 `DeepNetwork` 执行一步完整的前向、反向、参数更新与梯度清零：

```python
B = 2  # Batch size
D = 4  # Dimensionality of input, activations, and output
L = 3  # Number of layers
model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available())  # @stepover

optimizer = AdaGrad(model.parameters(), lr=0.01)  # @stepover
state = model.state_dict()  # @inspect state

# Compute gradients
x = torch.randn(B, D, device=cuda_if_available())
y = torch.tensor([4., 5.], device=cuda_if_available())
pred_y = model(x).mean()  # @stepover
loss = F.mse_loss(input=pred_y, target=y)
loss.backward()

# Take a step
optimizer.step()
optimizer_state = {i: dict(p_state) for i, (p, p_state) in enumerate(optimizer.state.items())}  # @inspect optimizer_state

# Free up the memory
optimizer.zero_grad(set_to_none=True)
```

#### 单步训练显存核算

```python
num_parameters = D * D * L
parameter_memory = 2 * num_parameters  # (2 bytes for bf16) @inspect parameter_memory
gradient_memory = 2 * num_parameters  # (2 bytes for bf16) @inspect gradient_memory
optimizer_state_memory = 4 * num_parameters  # (4 bytes for fp32) @inspect optimizer_state_memory
activation_memory = 2 * (B * D * L)  # (2 bytes for bf16) @inspect activation_memory

# Putting it all together
total_memory = parameter_memory + activation_memory + gradient_memory + optimizer_state_memory  # @inspect total_memory
```

工程惯例中，优化器状态通常采用 **fp32** 存储以保证数值稳定性（因为需要在成千上万步训练中持续累积梯度的幂次平均）：

- **AdaGrad**：每参数 4 字节（仅存储二阶矩 `g2`）；
- **Adam / AdamW**：每参数 8 字节（同时存储一阶矩与二阶矩）。

#### 单步训练算力核算

```python
num_parameters = D * D * L
flops = 6 * B * num_parameters  # @inspect flops
```

#### 扩展至 Transformer

Transformer 的显存与 FLOPs 核算细节更繁琐（涉及注意力矩阵、投影层、归一化与激活函数等），但方法论完全一致，这也是 Assignment 1 的核心任务之一。延伸阅读：

- Transformer 训练显存详细拆解：[Transformer Memory (erees.dev)](https://erees.dev/transformer-memory/)；
- Transformer 训练 FLOPs 详细拆解：[Transformer FLOPs (adamcasson.com)](https://www.adamcasson.com/posts/transformer-flops)。

### 完整训练循环（Training Loop）

将上述数据生成、模型前向、损失计算、反向传播、优化器步进与梯度释放串联起来，即构成标准 PyTorch 训练循环：

```python
# True linear function with weights (0, 1, 2, ..., D-1)
D = 16  # Dimensionality
true_w = torch.arange(D, dtype=torch.float32, device=cuda_if_available())

# Data loader that generates (x, y) pairs
B = 4  # Batch size
def get_batch() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(B, D).to(cuda_if_available())
    true_y = x @ true_w
    return (x, true_y)

# Define the model and optimizer
L = 2  # Number of layers
model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available()) # @stepover
optimizer = AdaGrad(model.parameters(), lr=0.01) # @stepover

# Train!
num_train_steps = 3
for t in range(num_train_steps):
    # Get data
    x, y = get_batch()

    # Forward (compute loss)
    pred_y = model(x).mean()  # @stepover
    loss = F.mse_loss(pred_y, y)

    # Backward (compute gradients)
    loss.backward()

    # Update parameters
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
```

---

## 进阶显存优化：梯度累积与激活值检查点

随着模型加深和批大小增大，**激活值显存**（$2BDL$）往往会率先撑爆 GPU 显存。下面介绍两种核心显存削减技术。

### 梯度累积（Gradient Accumulation）

较大的批大小（Batch Size）有助于提升训练稳定性，但激活值显存随 $B$ 线性增长，容易导致显存溢出（OOM）。**梯度累积**的思路是将一个大 batch 拆分为多个微批次（Micro-batches）：

1. 在每个 micro-batch 上执行前向与反向传播计算梯度；
2. 将梯度持续累加到 `param.grad` 中（不调用 `zero_grad`）；
3. 每累计满 `batch_size / micro_batch_size` 步后，执行一次参数更新并将梯度清零。

```python
B = 64     # Batch size
D = 1024   # Dimensionality
L = 16     # Number of layers
activation_memory = 2 * B * D * L  # (2 bytes for bf16) @inspect activation_memory

micro_batch_size = B / 4
activation_memory = 2 * micro_batch_size * D * L  # (2 bytes for bf16) @inspect activation_memory
```

当 `micro_batch_size = B / 4` 时，等效批大小保持不变，但峰值激活值显存直接降低为原来的 $1/4$。

### 激活值检查点（Activation Checkpointing）

在**训练**阶段，反向传播需要用到所有层的中间激活值；而在**推理**阶段，无需计算梯度，只需保留当前层的激活值即可。

![L 层深度网络激活值存储与检查点重算示意图](/assets/images/deep-network.png)

先测量标准训练下的峰值激活显存：

```python
B = 64     # Batch size
D = 1024   # Dimensionality
L = 16     # Number of layers

x = torch.randn(B, D, device=cuda_if_available(), requires_grad=True)
activation_memory = 2 * B * D * L  # @inspect activation_memory

model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available())  # @stepover
memory = get_max_memory_usage(lambda: model(x).sum().backward())  # @inspect memory @stepover
```

**激活值检查点**（Activation Checkpointing，又称梯度检查点 Gradient Checkpointing 或重物化 Rematerialization）的核心思想是**以算力换显存**（Tradeoff memory for compute）：

- **前向传播**：仅保留部分层（检查点）的激活值，丢弃其余层的中间激活；
- **反向传播**：当需要某层缺失的激活值时，从最近的上游检查点出发重新执行局部前向计算来恢复。

示意如下（其中 `g` 表示层内中间激活，`h` 表示层输出激活）：

```python
# Store all activations:    x g1 h1 g2 h2 g3 h3 g4 h4
# Activation checkpointing: x    h1    h2    h3    h4
```

在 PyTorch 中，只需使用 `torch.utils.checkpoint.checkpoint` 包裹每一层的调用：

```python
class DeepNetworkCheckpointed(nn.Module):
    """Same as DeepNetwork, but with activation checkpointing."""
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Block(dim) for i in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply all the layers sequentially
        for layer in self.layers:
            # KEY: only store activations at checkpoints, recompute the rest
            x = torch.utils.checkpoint.checkpoint(layer, x)  # @stepover
        return x
```

对比开启检查点后的峰值显存：

```python
# Define the model with checkpointing
model = DeepNetworkCheckpointed(dim=D, num_layers=L).to(cuda_if_available())  # @stepover
checkpointed_memory = get_max_memory_usage(lambda: model(x).sum().backward())  # @inspect checkpointed_memory @stepover
```

#### 检查点放置频率的渐近权衡

对于层数 $L$ 很深的网络，我们甚至不必在每一层都放检查点：

```python
# Store all layers:   | h1 h2 h3 h4 h5 h6 h7 h8 h9 |
# Store no layers:    |                            |
# Store some layers:  |    h3       h6          h9 |
```

三种策略的时空复杂度对比：

- **每层都存**：激活显存 $O(L)$，无额外重算开销；
- **全都不存**：激活显存 $O(1)$，但每层反向都需要从头重算，计算开销退化为 $O(L^2)$；
- **每隔 $\sqrt{L}$ 层存一次**：激活显存降至 $O(\sqrt{L})$，而额外重算开销仅为 $O(L)$（相当于多做一次前向传播，总训练计算量从 $6ND$ 增至约 $8ND$）。

---

## 附：`lecture_02.py` 完整工具与基准测试函数

为保证全部实验可复现，完整保留讲义中的显存统计、硬件峰值查询、CUDA 同步计时及设备辅助函数：

```python
def get_memory_usage(x: torch.Tensor):
    return x.numel() * x.element_size()


def get_promised_flop_per_sec(dtype: torch.dtype) -> float:
    """Return the peak FLOP/s for `device` operating on `dtype`."""
    if not torch.cuda.is_available():
        # No CUDA device available, so can't get FLOP/s
        return 1
    properties = torch.cuda.get_device_properties(cuda_if_available())  # @inspect properties.name

    if "A100" in properties.name:
        # https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
        if dtype == torch.float32:
            return 19.5e12
        if dtype in (torch.bfloat16, torch.float16):
            return 312e12
        raise ValueError(f"Unknown dtype: {dtype}")

    if "H100" in properties.name:
        # https://www.nvidia.com/en-us/data-center/h100/
        if dtype == torch.float32:
            return 67.5e12
        if dtype in (torch.bfloat16, torch.float16):
            return 1979e12 / 2  # 1979 is for sparse, dense is half of that
        raise ValueError(f"Unknown dtype: {dtype}")

    if "B200" in properties.name:
        # https://www.primeline-solutions.com/media/categories/server/nach-gpu/nvidia-hgx-h200/nvidia-blackwell-b200-datasheet.pdf
        if dtype == torch.float32:
            return 75e12
        if dtype in (torch.bfloat16, torch.float16):
            return 4.5e15 / 2  # 4.5e15 is for sparse, dense is half of that
        raise ValueError(f"Unknown dtype: {dtype}")

    # Unknown GPU: return None so caller can handle gracefully
    return None


def benchmark(func, num_trials: int = 5) -> float:
    """Return the number of seconds required to perform `func`."""

    # Wait until previous CUDA threads are done
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    def run():
        # Perform the operation
        func()

        # Wait until CUDA threads are done
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # Time the operation `num_trials` times
    total_time = timeit.timeit(run, number=num_trials)

    return total_time / num_trials


def get_num_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())
```

配套的 GPU 设备选择与峰值显存采样辅助函数（来自 `gpu_util.py` 与 `facts.py`）：

```python
h100_flop_per_sec = 1979e12 / 2  # Half without sparsity
h100_bytes_per_sec = 3.35e12


def cuda_if_available(index: int = 0) -> torch.device:
    """Try to use the GPU if possible, otherwise, use CPU."""
    if torch.cuda.is_available():
        return torch.device(f"cuda:{index}")
    else:
        return torch.device("cpu")


def get_max_memory_usage(func):
    """Measure how much memmory calling `func` uses."""
    if not torch.cuda.is_available():
        return 0  # Can't measure it without GPUs!

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    func()
    return torch.cuda.max_memory_allocated()
```

---

## 本讲核心总结

- **一切皆张量运算**：模型参数、梯度、激活值、优化器状态与数据统一以张量形式表示与流转；
- **`einops` 范式**：以命名维度替代易错的轴号索引，让张量变形与求和逻辑一目了然；
- **$6ND$ 训练算力法则**：每步训练消耗约 $6 \times (\text{数据点数}) \times (\text{参数量})$ FLOPs（前向 2 倍、反向 4 倍）；
- **算术强度与 Roofline 分析**：通过比较算术强度与硬件加速器强度，准确判定任务是算力受限还是内存带宽受限；
- **矩阵乘 vs. 逐元素算子**：大规模矩阵乘法是算力受限的，而逐元素操作与矩阵-向量乘法是内存带宽受限的；
- **显存优化手段**：梯度累积与激活值检查点通过降低激活值显存，使我们在有限显存下支持更大的有效批大小。
