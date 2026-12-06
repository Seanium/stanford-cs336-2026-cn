本讲聚焦大模型系统的核心基础——**PyTorch 张量语义与硬件资源核算（Resource Accounting）**。继上一讲探讨课程动机与分词（Tokenization）之后，本讲回答一个核心系统问题：**在给定固定算力与显存预算下，如何量化每一次计算所需的 FLOPs 与内存开销，从而最大化计算效率（Computational Efficiency）**。本讲代码完整对应官方讲义 [`lecture_02.py`](https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py)。

## 课程通知与前置动机

在正式展开技术细节前，课程重申了以下工程实践安排与研究动态：

- 加入 CS336 Slack 频道；
- 使用 **Stanford** 邮箱注册 Modal 算力平台；
- 阅读[AI 策略指南（AI policy guide）](https://docs.google.com/document/d/1SZAlExB1qAc9izHt54gwunNpjKE6wXb8Y7yA_e-baK8/edit?tab=t.0)与[集群使用指南（cluster guide）](https://docs.google.com/document/d/1cHE0iKVyXLJ3XpIs2XuXTmZ-HMmPk2hIPeCvy-AydMg/edit?tab=t.otis27tacaef)；
- 研究动态：**Marin $10^{23}$ FLOPs** 训练任务已完成，实测 Loss 与缩放律[预测曲线高度吻合](https://x.com/WilliamBarrHeld/status/2039373983632814318)。

![Marin 1e23 FLOPs 训练曲线与缩放预测对比](https://pbs.twimg.com/media/HE1P1HmaUAAjLXF?format=jpg&name=medium)

本讲的知识结构分为三个层面：

1. **机制（Mechanics）**：PyTorch 张量存储、设备迁移、`einops` 原语与自动求导语义；
2. **思维方式（Mindset）**：养成在编码与启动训练前先做**资源核算（Resource Accounting）**的工程习惯；
3. **系统直觉（Intuitions）**：建立对算力（FLOPs）、带宽（Memory Bandwidth）与显存（Memory）消耗去向的定量直觉（本讲不涉及机器学习玄学技巧，纯讲系统账本）。

---

## 两个激发思考的估算问题（Motivating Questions）

在深入细节之前，我们先用“信封背面计算（Back-of-the-envelope calculation）”回答两个典型的集群级系统问题：

### 问题 1：训练时间估算

**问题**：在 1024 张 NVIDIA H100 GPU 上，使用 15T tokens 训练一个 70B 参数的模型需要多久？

```python
total_flops = 6 * 70e9 * 15e12  # @inspect total_flops
h100_flop_per_sec = 1979e12 / 2
mfu = 0.5
flops_per_day = h100_flop_per_sec * mfu * 1024 * 60 * 60 * 24  # @inspect flops_per_day
days = total_flops / flops_per_day  # @inspect days
```

- **总计算量**：前向加反向每 token 约 $6N$ 次浮点运算，因此 $\text{Total FLOPs} = 6 \times 70 \times 10^9 \times 15 \times 10^{12} = 6.3 \times 10^{24}\text{ FLOPs}$；
- **单卡有效算力**：H100 BF16 稠密峰值算力为 $1979 / 2 = 989.5\text{ TFLOP/s}$，假设模型算力利用率 $\text{MFU} = 0.5$；
- **集群每日算力**：$989.5 \times 10^{12} \times 0.5 \times 1024 \times 86400 \approx 4.3775 \times 10^{22}\text{ FLOPs/天}$；
- **预计耗时**：$6.3 \times 10^{24} / (4.3775 \times 10^{22}) \approx 143.9\text{ 天}$（约 144 天）。

### 问题 2：单节点显存上限估算

**问题**：使用 AdamW 优化器，在 8 张 80GB H100 GPU 上最多能训练多大参数量的模型？

```python
h100_bytes = 80e9  # @inspect h100_bytes
bytes_per_parameter = 2 + 2 + (4 + 4)  # parameters (2), gradients (2), optimizer state (4 + 4) @inspect bytes_per_parameter
num_parameters = (h100_bytes * 8) / bytes_per_parameter  # @inspect num_parameters
```

- **总显存**：$8 \times 80\text{ GB} = 640\text{ GB}$；
- **每参数静态显存（讲义粗略估算）**：BF16 参数（2 字节）+ BF16 梯度（2 字节）+ FP32 AdamW 一阶矩与二阶矩状态（$4 + 4 = 8$ 字节）= **12 字节/参数**（注：若在 FP32 中额外保存一份主权重副本 Master Weights，则为 $4 + 2 + 2 + 8 = 16$ 字节/参数）；
- **理论参数上限**：$640 \times 10^9 / 12 \approx 53.3\text{B}$ 参数（若按 16 字节/参数计则为 $40\text{B}$）；
- **关键注意事项（Caveat）**：上述估算**尚未计入激活值（Activations）显存**（其大小取决于 Batch Size 与序列长度），因此这只是一个严格的**理论上界**。

---

## 张量基础、数据精度与显存核算

### 张量（Tensors）是所有状态的统一载体

在深度学习系统中，张量是存储一切对象的基本构建块：

- **数据（Data）**
- **模型参数（Parameters）**（参考：[DeepSeek v3.2 论文](https://arxiv.org/abs/2512.02556) 与 [Hugging Face 上的 DeepSeek-V3.2 `model.safetensors.index.json`](https://huggingface.co/deepseek-ai/DeepSeek-V3.2?show_file_info=model.safetensors.index.json)）
- **梯度（Gradients）**
- **优化器状态（Optimizer State）**
- **中间激活值（Activations）**

每个张量都有**阶数（Rank）**，即其维度的数量。在 Transformer 模型中，通常会遇到 4 阶张量：

```python
x = torch.zeros(4)        # rank 1 tensor (vector) @inspect x
x = torch.zeros(4, 8)     # rank 2 tensor (matrix) @inspect x
x = torch.zeros(4, 8, 2)  # rank 3 tensor @inspect x

# 在 Transformer 中常见的 4 阶张量：
B = 32   # Batch size（批大小）
S = 16   # Sequence length（序列长度）
H = 16   # Number of heads（注意力头数）
D = 64   # Hidden dimension per head（每头隐藏维度）
x = torch.zeros(B, S, H, D)
```

### 浮点格式演进：FP32、FP16、BF16、FP8 与 NVFP4

张量中的元素通常是浮点数。张量的内存占用由两个因素决定：**元素总数（`numel()`）**和**单个元素的数据类型字节数（`element_size()`）**。

#### 1. FP32（单精度浮点数）

![FP32 单精度浮点数位宽分布（1 位符号、8 位指数、23 位尾数）](/assets/images/fp32.png)

[FP32（Single-precision floating-point）](https://en.wikipedia.org/wiki/Single-precision_floating-point_format) 是 PyTorch 的默认数据类型（1 位符号位、8 位指数位、23 位尾数位）。传统科学计算以 FP32（甚至双精度 FP64）为基线，但在深度学习中我们可以容忍低得多的数值精度。

```python
x = torch.zeros(4, 8)  # @inspect x
assert x.dtype == torch.float32  # 默认类型
assert x.numel() == 4 * 8
assert x.element_size() == 4  # Float 占 4 字节
assert get_memory_usage(x) == 4 * 8 * 4  # 128 字节

# GPT-3 前馈层中的一个权重矩阵（FP32 下占 2304 MiB ≈ 2.25 GiB / 2.42 GB）
assert get_memory_usage(torch.empty(12288 * 4, 12288)) == 2304 * 1024 * 1024  # 2.3 GB @stepover
```

#### 2. FP16（半精度浮点数）

![FP16 半精度浮点数位宽分布（1 位符号、5 位指数、10 位尾数）](/assets/images/fp16.png)

[FP16（Half-precision floating-point）](https://en.wikipedia.org/wiki/Half-precision_floating-point_format) 将每个元素的存储减半至 2 字节（1 位符号、5 位指数、10 位尾数）。但其**动态范围（Dynamic Range）非常有限**，特别是对于极小值极易发生**下溢（Underflow）**，在训练中直接导致数值不稳定或梯度消失：

```python
x = torch.zeros(4, 8, dtype=torch.float16)  # @inspect x
assert x.element_size() == 2

x = torch.tensor([1e-8], dtype=torch.float16)  # @inspect x
assert x == 0  # 下溢归零（Underflow）！
```

#### 3. BF16（Brain Floating Point）

![BF16 脑浮点数位宽分布（1 位符号、8 位指数、7 位尾数）](/assets/images/bf16.png)

Google Brain 在 2018 年提出了 [BF16（Bfloat16）](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format) 来解决 FP16 的动态范围问题。BF16 与 FP16 占用相同的 2 字节显存，但保留了与 FP32 完全相同的 **8 位指数位**，因此**具有与 FP32 相同的动态范围**；代价是尾数分辨率（7 位）更低，而深度学习对尾数分辨率并不敏感：

```python
x = torch.tensor([1e-8], dtype=torch.bfloat16)  # @inspect x
assert x != 0  # 不会下溢！
```

#### 4. 混合精度训练（Mixed Precision Training）

纯用 FP32 训练虽然稳定但显存开销过高；纯用 FP16 甚至纯用 BF16 训练都存在数值不稳定的风险。标准解决方案是[混合精度训练（Micikevicius et al., 2017）](https://arxiv.org/pdf/1710.03740.pdf)：

- **参数、激活值与梯度**：使用 `bf16`；
- **优化器状态（及主权重副本）**：使用 `fp32`。

PyTorch 提供了自动混合精度库 [AMP（Automatic Mixed Precision）](https://pytorch.org/docs/stable/amp.html)，会在安全的操作（如矩阵乘法）上自动转换为 `bf16`，而在对精度敏感的算子（如 `exp`、`softmax` 规约等）上保持 `fp32`：

```python
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    x = torch.zeros(4, 8)  # @inspect x
```

#### 5. FP8（8 位浮点）

2022 年 FP8 完成标准化，主要由机器学习工作负载驱动（参考：[NVIDIA Transformer Engine FP8 Primer](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html) 与 [Micikevicius et al., 2022](https://arxiv.org/pdf/2209.05433.pdf)）。

![NVIDIA H100 支持的两种 FP8 格式（E4M3 与 E5M2）](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/_images/fp8_formats.png)

NVIDIA H100 原生支持两种 FP8 变体：
- **E4M3**：表示范围 $[-448, 448]$，尾数精度更高，常用于前向权重与激活值；
- **E5M2**：表示范围 $[-57344, 57344]$，动态范围更大，常用于反向梯度。

#### 6. FP4 / NVFP4（4 位浮点）

2025 年 NVIDIA 推出了 [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)，每个数值仅占 **4 bits**，可表示的离散值集合为：

$$\{-6,\ -4,\ -3,\ -2,\ -1.5,\ -1.0,\ -0.5,\ 0.0,\ 0.5,\ 1.0,\ 1.5,\ 2,\ 3,\ 4,\ 6\}$$

通过为**每个小数据块（Block）分配一个独立的缩放因子（Scale Factor）**，NVFP4 在极低位宽下仍能获得较大的有效动态范围（代价是块内相邻元素不能独立跨越极大数量级）。例如，[NVIDIA Nemotron 3 Super（2026）](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf) 即采用了 NVFP4 进行训练。其中部分低精度缩放逻辑由 NVIDIA 底层库自动管理，用户无需手动干预。

---

## CPU 与 GPU 内存迁移及 PyTorch 张量底层存储

### 将张量放置到 GPU 显存

默认情况下，PyTorch 在 CPU 内存中创建张量。为了利用 GPU 的大规模并行计算能力，必须将张量迁移至 GPU 显存（HBM），或直接在目标设备上分配：

![CPU 内存与 GPU 显存（HBM）分离架构示意](/assets/images/cpu-gpu.png)

```python
x = torch.zeros(32, 32)
assert x.device == torch.device("cpu")

device = cuda_if_available()  # @inspect device

# 方式一：显式拷贝迁移到 GPU
x = x.to(device)

# 方式二：直接在 GPU 上构造张量
with torch.device(device):
    x = torch.zeros(32, 32)
    assert x.device == device
```

### PyTorch 张量底层存储语义：`storage()`、`stride()`、连续性与 `view()` vs `reshape()`

虽然本讲 `lecture_02.py` 聚焦内存容量与算力核算，但在 PyTorch 工程实战（尤其是后续 Triton 核函数与作业 A1/A2）中，理解“张量视图如何映射到底层一维物理内存”是避免隐性拷贝与内核错误的关键前提：

1. **一维物理存储（`storage()` / `untyped_storage()`）**：无论张量在逻辑上是 2D 矩阵还是 4D `(B, S, H, D)` 张量，其在 CPU RAM 或 GPU HBM 中都存储为一块**一维连续字节数组**。多个张量可以共享同一块物理存储（零拷贝视图）。
2. **步长（`stride()`）与索引映射**：一个形状为 $(d_0, d_1, \dots, d_{k-1})$、步长为 $(s_0, s_1, \dots, s_{k-1})$ 的张量，其逻辑元素 `x[i_0, i_1, ..., i_{k-1}]` 位于存储偏移量（以元素计）：
   $$\text{offset} = \text{storage\_offset} + \sum_{j=0}^{k-1} i_j \cdot s_j$$
   当发生 `transpose()`、`permute()` 或切片时，PyTorch **仅修改 `size` 与 `stride` 元数据，而不搬运底层数据**（$O(1)$ 零拷贝操作）。
3. **内存连续性（`is_contiguous()`）**：行优先（Row-major）标准连续张量满足 $s_{k-1} = 1$ 且 $s_j = s_{j+1} \cdot d_{j+1}$。经 `transpose(-2, -1)` 后的张量逻辑上虽然合法，但物理内存中行步长不再为相邻元素步长，`x.is_contiguous()` 返回 `False`。
4. **`view()` vs `reshape()`**：
   - `x.view(*shape)` **严格要求**张量当前在内存布局上与目标形状兼容（通常是连续的），绝不分配新内存；若不兼容则直接抛出 `RuntimeError`；
   - `x.reshape(*shape)` 优先尝试零拷贝返回视图；若步长不兼容，则会**静默触发 `x.contiguous()` 深拷贝**，在 GPU 上额外分配显存并产生一次 HBM 读写开销。

---

## 使用 `einops` 组织张量维度运算

### 传统维度索引的痛点

在传统 PyTorch 代码中，维度以整数位置标识，极易在多维矩阵转置与广播时出错：

```python
x = torch.ones(2, 2, 3)      # batch seq hidden  @inspect x
y = torch.ones(2, 2, 3)      # batch seq hidden  @inspect y
z = x @ y.transpose(-2, -1)  # batch seq seq  @inspect z
# -2 和 -1 具体代表哪个语义维度？维度一多极易写错！
```

[`einops`](https://einops.rocks/1-einops-basics/) 借鉴了爱因斯坦求和约定（Einstein, 1916），允许显式为张量的每个维度命名，将形状契约直接编码在算子字符串中。

### 1. `einsum`：带命名维度的广义矩阵乘法

未在输出中出现的维度会自动沿该轴求和归约（Sum over）；可以使用 `...` 表示对任意前置批处理维度的广播：

```python
x = torch.ones(3, 4)  # seq1 hidden @inspect x
y = torch.ones(4, 3)  # hidden seq2 @inspect y

# 传统写法
z = x @ y   # seq1 seq2 @inspect z

# einops 写法
z = einsum(x, y, "seq1 hidden, hidden seq2 -> seq1 seq2")  # @inspect z

# 更复杂的多维批量运算：
x = torch.ones(2, 3, 4)  # batch seq1 hidden @inspect x
y = torch.ones(2, 3, 4)  # batch seq2 hidden @inspect y

# 传统写法
z = x @ y.transpose(-2, -1)  # batch seq1 seq2  @inspect z

# einops 写法（输出中未包含 hidden，因此沿 hidden 轴求和）
z = einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")  # @inspect z

# 使用 `...` 对任意数量的前置维度广播
z = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")  # @inspect z
```

### 2. `reduce`：显式维度归约

针对单个张量执行 `sum`、`mean`、`max`、`min` 等归约操作：

```python
x = torch.ones(2, 3, 4)  # batch seq hidden @inspect x

# 传统写法
y = x.sum(dim=-1)  # @inspect y

# einops 写法
y = reduce(x, "... hidden -> ...", "sum")  # @inspect y
```

### 3. `rearrange`：拆分与合并复合维度

在多头注意力等场景中，常需要将合并的隐藏维拆分出注意力头维度，完成线性变换后再合并回去：

```python
x = torch.ones(3, 8)  # seq total_hidden @inspect x
# 其中 total_hidden 是 heads * hidden1 的展平表示
w = torch.ones(4, 4)  # hidden1 hidden2 @inspect w

# 将 total_hidden 拆分为 heads 和 hidden1 两个维度
x = rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)  # @inspect x

# 在 hidden1 维度上施加线性变换 w
x = einsum(x, w, "... hidden1, hidden1 hidden2 -> ... hidden2")  # @inspect x

# 将 heads 与 hidden2 重新合并
x = rearrange(x, "... heads hidden2 -> ... (heads hidden2)")  # @inspect x
```

---

## 算力核算（FLOPs）、硬件峰值与 MFU

### FLOPs 与 FLOP/s 的区分

一次 **FLOP（Floating-Point Operation）** 指一次基本浮点运算（如加法 `x + y` 或乘法 `x * y`）。两个读音相同但含义截然不同的缩写必须严格区分：

- **FLOPs**：浮点运算**总次数**（衡量计算任务的工作量）；
- **FLOP/s**（也写作 **FLOPS**）：每秒浮点运算次数（衡量硬件的**计算速度**）。

### 数量级直觉与 GPU 实测规格

- 训练 **GPT-3（2020）** 消耗约 $3.14 \times 10^{23}$ FLOPs（[Lambda Labs 分析](https://lambdalabs.com/blog/demystifying-gpt-3)）；
- 训练 **GPT-4（2023）** 据估算消耗约 $2 \times 10^{25}$ FLOPs（[Pat McGuinness 分析](https://patmcguinness.substack.com/p/gpt-4-details-revealed)）；
- **NVIDIA H100**（[官方 Datasheet](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet)）稀疏模式下 BF16 峰值为 1979 TFLOP/s，**无稀疏（稠密）模式下为一半**：$989.5\text{ TFLOP/s}$；
- **8 张 H100 运行 2 周**的总理论算力为：
  ```python
  h100_flop_per_sec = 1979e12 / 2
  total_flops = 8 * 2 * (60 * 60 * 24 * 7) * h100_flop_per_sec  # ≈ 9.57e21 FLOPs @inspect total_flops
  ```

### 线性层矩阵乘法的 FLOPs 与 MFU

考虑矩阵乘法 $Y = X W$，其中 $X \in \mathbb{R}^{B \times D}$，$W \in \mathbb{R}^{D \times K}$。对于每个三元组 $(i, j, k)$，需执行 1 次乘法 `x[i][j] * w[j][k]` 和 1 次加法累加，因此总计算量为：

$$\text{FLOPs}(X_{B \times D} \cdot W_{D \times K}) = 2 B D K$$

```python
if torch.cuda.is_available():
    B = 16384  # 数据点数
    D = 32768  # 输入维度
    K = 8192   # 输出维度
else:
    B = 1024
    D = 256
    K = 64

x = torch.ones(B, D, device=cuda_if_available())
w = torch.randn(D, K, device=cuda_if_available())
y = x @ w

actual_num_flops = 2 * B * D * K  # @inspect actual_num_flops
actual_time = benchmark(lambda: x @ w)  # @inspect actual_time
actual_flop_per_sec = actual_num_flops / actual_time  # @inspect actual_flop_per_sec

promised_flop_per_sec = get_promised_flop_per_sec(x.dtype)  # @inspect promised_flop_per_sec
```

各代 NVIDIA GPU 在不同数据类型下的官方稠密峰值算力（见讲义 `get_promised_flop_per_sec` 实现）：

| GPU 型号 | FP32 峰值算力 | BF16 / FP16 稠密峰值算力 | 备注 |
| :--- | :--- | :--- | :--- |
| **A100** | 19.5 TFLOP/s (`19.5e12`) | 312 TFLOP/s (`312e12`) | Tensor Core BF16/FP16 |
| **H100** | 67.5 TFLOP/s (`67.5e12`) | 989.5 TFLOP/s (`1979e12 / 2`) | 1979 TFLOP/s 为 2:4 稀疏峰值 |
| **B200** | 75 TFLOP/s (`75e12`) | 2250 TFLOP/s (`4.5e15 / 2`) | 4.5 PFLOP/s 为 2:4 稀疏峰值 |

### 模型算力利用率（Model FLOPs Utilization, MFU）

$$\text{MFU} = \frac{\text{实际观测算力 (actual FLOP/s)}}{\text{硬件标称峰值算力 (promised FLOP/s)}}$$

```python
mfu = actual_flop_per_sec / promised_flop_per_sec if promised_flop_per_sec else None  # @inspect mfu
```

通常情况下，**$\text{MFU} \ge 0.5$** 就已经非常出色。为什么 MFU 很难接近 1？这需要通过**算术强度（Arithmetic Intensity）与 Roofline 模型**来解释。

---

## 算术强度（Arithmetic Intensity）与 Roofline 模型

![计算核心（Accelerator）与高带宽内存（HBM）之间的数据搬运通道](/assets/images/compute-memory.png)

执行任意计算都需要三步：
1. 将输入从内存（HBM）搬运到计算单元（Accelerator / Tensor Core）；
2. 执行计算；
3. 将输出写回内存（HBM）。

因此总耗时取决于两个硬件指标：
- **计算速度（FLOP/s）**：H100 BF16 下 `h100_flop_per_sec = 1979e12 / 2`（$\approx 989.5\text{ TFLOP/s}$）；
- **内存带宽（bytes/s）**：H100 HBM3 带宽 `h100_bytes_per_sec = 3.35e12`（$3.35\text{ TB/s}$）。

定义两个关键比值：
- **硬件算术强度拐点（Accelerator Intensity）**：硬件每搬运 1 字节数据所能执行的峰值浮点运算次数：
  $$\text{Accelerator Intensity}_{\text{H100, BF16}} = \frac{989.5 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.37\text{ FLOP/byte}$$
- **工作负载算术强度（Arithmetic Intensity, AI）**：算法自身计算量与访存字节数之比：
  $$\text{Arithmetic Intensity} = \frac{\text{FLOPs}}{\text{Bytes Transferred}}$$

若假设通信（访存）与计算完美重叠，总时间为 $\max(T_{\text{comm}}, T_{\text{comp}})$：
- **访存受限（Memory-bound）**：$\text{AI} < \text{Accelerator Intensity}$（即 $T_{\text{comm}} > T_{\text{comp}}$）；
- **计算受限（Compute-bound）**：$\text{AI} > \text{Accelerator Intensity}$（即 $T_{\text{comp}} > T_{\text{comm}}$）。

以下逐一对比五类典型深度学习算子在 BF16（2 字节/元素）与 H100 上的瓶颈属性：

### 1. ReLU（逐元素操作）

```python
n = 1024 * 1024
x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
y = torch.relu(x)

bytes = (2 * n) + (2 * n)  # 读取 x、写入 y（bf16 每元素 2 字节）
flops = n  # n 次比较

communication_time = bytes / h100_bytes_per_sec  # @inspect communication_time
computation_time = flops / h100_flop_per_sec  # @inspect computation_time
total_time = max(communication_time, computation_time)  # @inspect total_time

h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec  # @inspect h100_accelerator_intensity
arithmetic_intensity = flops / bytes  # ~1/4 @inspect arithmetic_intensity
assert arithmetic_intensity < h100_accelerator_intensity  # Memory-bound!
```
ReLU 的算术强度仅约 **0.25 FLOP/byte**，严重受限于内存带宽。

### 2. GeLU（复杂逐元素激活）

```python
n = 1024 * 1024
x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
y = F.gelu(x)  # GELU(x) = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))

bytes = (2 * n) + (2 * n)
flops = 20 * n  # tanh 近似等约 20 次运算/元素

arithmetic_intensity = flops / bytes  # 20n / 4n = 5 @inspect arithmetic_intensity
h100_accelerator_intensity = h100_flop_per_sec / h100_bytes_per_sec
assert arithmetic_intensity < h100_accelerator_intensity  # 依然 Memory-bound!
```
尽管 GeLU 的算术强度（5 FLOP/byte）远高于 ReLU（0.25），但仍远低于 295.37。因此**在孤立执行时，ReLU 并不比 GeLU 更快**——两者耗尽的都是 HBM 带宽。

### 3. 向量点积（Dot Product）

```python
n = 1024 * 1024
x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
w = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
y = x @ w

bytes = (2 * n) + (2 * n) + 2  # 读 x、读 w、写标量 y
flops = 2 * n - 1  # n 次乘法, n-1 次加法
arithmetic_intensity = flops / bytes  # ~1/2 @inspect arithmetic_intensity
assert arithmetic_intensity < h100_accelerator_intensity  # Memory-bound!
```

### 4. 矩阵-向量乘法（Matrix-Vector Product，推理 Decode 核心）

```python
n = 1024
x = torch.ones(n, dtype=torch.bfloat16, device=cuda_if_available())
w = torch.ones(n, n, dtype=torch.bfloat16, device=cuda_if_available())
y = x @ w

bytes = (2 * n) + (2 * n * n) + (2 * n)  # 读 x、读 W、写 y
flops = n * (2 * n - 1)  # n 次点积
arithmetic_intensity = flops / bytes  # ~1 @inspect arithmetic_intensity
assert arithmetic_intensity < h100_accelerator_intensity  # Memory-bound!
```
矩阵-向量乘法（即 Batch Size = 1 的推理自回归解码阶段）的算术强度仅为 **$\approx 1$ FLOP/byte**，这正是**大模型推理阶段受限于显存带宽（Memory-bound）**的根本原因。

### 5. 矩阵-矩阵乘法（Matrix-Matrix Product，训练核心）

```python
n = 1024
x = torch.ones(n, n, dtype=torch.bfloat16, device=cuda_if_available())
w = torch.ones(n, n, dtype=torch.bfloat16, device=cuda_if_available())
y = x @ w

bytes = (2 * n * n) + (2 * n * n) + (2 * n * n)  # 读 X、读 W、写 Y
flops = n * n * (2 * n - 1)  # n^2 次点积
arithmetic_intensity = flops / bytes  # ~n/3 ≈ 341.3 @inspect arithmetic_intensity
assert arithmetic_intensity > h100_accelerator_intensity  # 终于进入 Compute-bound!
```
对于 $n \times n$ 方阵乘法，$\text{AI} \approx n/3$。只要矩阵规模足够大（例如 $n=1024$ 时 $\text{AI} \approx 341.3 > 295.37$），计算即可**饱和 Tensor Core，进入 Compute-bound 区间**。注意，算术强度与硬件拐点均强烈依赖数据精度（BF16 vs FP32）。

### Roofline 模型可视化与 MFU 上界公式

![JAX Scaling Book 中的 Roofline 性能曲线示意图](https://jax-ml.github.io/scaling-book/assets/img/roofline-improved-1400.webp)

- 横轴上的每一条竖直切片对应一个具体计算任务（具有固定的算术强度）；
- 每一条分段线性折线对应一款特定硬件：左侧斜坡由内存带宽决定，右侧水平平台由峰值 FLOP/s 决定；
- **折线拐点（Kink）**正是该硬件的 Accelerator Intensity（从 Memory-bound 过渡到 Compute-bound 的阈值）。

由此可以直接将 Roofline 理论与 MFU 联系起来（[参考：JAX Scaling Book - Roofline](https://jax-ml.github.io/scaling-book/roofline/)）：

$$\text{MFU}_{\text{Roofline 上界}} = \min\left(1,\ \frac{\text{Arithmetic Intensity}}{\text{Accelerator Intensity}}\right)$$

---

## 深度网络定义、反向传播与 $6ND$ 算力推导

### 构建多层网络模型

![深度前馈网络的前向激活流示意图](/assets/images/deep-network.png)

考虑一个具有 $L$ 层、隐藏维度为 $D$ 的深度网络：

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

```python
# 实例化与前向运行
D = 8  # 输入、激活与输出维度
L = 3  # 层数
model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available())

num_parameters = get_num_parameters(model)  # @inspect num_parameters @stepover
assert num_parameters == (D * D) * L

B = 4  # Batch size
x = torch.randn(B, D, device=cuda_if_available())  # @inspect x
y = model(x)  # @inspect y
```

### 梯度计算基础（Autograd）

以简单线性回归模型 $y = 0.5 (x \cdot w - 5)^2$ 为例演示 `requires_grad=True` 与 `loss.backward()`：

```python
x = torch.tensor([1., 2, 3])
w = torch.tensor([1., 1, 1], requires_grad=True)  # 需要计算梯度
pred_y = x @ w
loss = 0.5 * (pred_y - 5).pow(2)

loss.backward()
assert torch.equal(w.grad, torch.tensor([1, 2, 3]))  # @inspect w.grad
```

### 反向传播的 FLOPs 核算：为什么训练是 $6 N D$？

在 2 层线性网络 $h_1 = x w_1,\ h_2 = h_1 w_2$ 中逐层检验反向传播的矩阵乘法：

```python
B = 1024  # 数据点数
D = 256   # 维度

x = torch.ones(B, D, device=cuda_if_available())
w1 = torch.randn(D, D, device=cuda_if_available(), requires_grad=True)
w2 = torch.randn(D, D, device=cuda_if_available(), requires_grad=True)

# 前向传播
h1 = einsum(x, w1, "batch in, in out -> batch out")  # x @ w1
h2 = einsum(h1, w2, "batch in, in out -> batch out")  # h1 @ w2
loss = (h2.mean() - 0)**2

# 反向传播
h1.retain_grad()  # 保留中间激活梯度以便验证
h2.retain_grad()
loss.backward()
```

聚焦第二层 $h_2 = h_1 w_2$：
- **前向传播（Forward pass）**：执行 1 次矩阵乘法 $h_1 w_2$，计算量为 `num_forward_flops = 2 * B * D * D`。
- **反向传播（Backward pass）**：需要同时计算两个梯度：
  1. **对输入的梯度**（用于继续向更浅层反向传播）：`h1.grad = d loss / d h1`；
  2. **对权重的梯度**（用于优化器更新参数）：`w2.grad = d loss / d w2`。

```python
h1_grad = einsum(h2.grad, w2, "batch out, in out -> batch in")
assert torch.allclose(h1.grad, h1_grad)

w2_grad = einsum(h2.grad, h1, "batch out, batch in -> in out")
assert torch.allclose(w2.grad, w2_grad)

num_backward_flops = (2 * B * D * D) + (2 * B * D * D)  # @inspect num_backward_flops
```

由此得出通用结论——**反向传播的计算开销是前向传播的 2 倍**。推广至全网所有参数：

- **前向传播**：$2 \times (\text{数据点数 / Token 数}) \times (\text{参数量})\ \text{FLOPs}$；
- **反向传播**：$4 \times (\text{数据点数 / Token 数}) \times (\text{参数量})\ \text{FLOPs}$；
- **总计（单步训练）**：$6 \times (\text{数据点数 / Token 数}) \times (\text{参数量})\ \text{FLOPs}$（即 **$6 B P$** 或 **$6 N D$**）。

该规律虽然从多层感知机（MLP）推导得出，但在短上下文长度下，对 **Transformer** 模型同样是极佳的近似（当上下文极长时，注意力机制的 $O(T^2 d)$ 二次项不可忽略）。

---

## 优化器、完整显存账本与训练循环

### 从 SGD 到 AdaGrad 与 Adam

- **Momentum**：SGD + 梯度的一阶指数滑动平均；
- **AdaGrad**（[Duchi et al., 2011](https://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf)）：SGD + 按历史梯度平方和（$g^2$）自适应缩放学习率；
- **RMSProp**：将 AdaGrad 的累加平方改为指数滑动平均；
- **Adam**：RMSProp + Momentum。

讲义手写实现 `AdaGrad` 优化器类及调用过程如下：

```python
class AdaGrad(torch.optim.Optimizer):
    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.01):
        super(AdaGrad, self).__init__(params, dict(lr=lr))

    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                # 优化器状态
                state = self.state[p]
                grad = p.grad.data

                # 获取累积平方梯度 g2 = sum_{i<t} g_i^2
                g2 = state.get("g2", torch.zeros_like(grad))

                # 更新优化器状态
                g2 += torch.square(grad)
                state["g2"] = g2

                # 更新参数
                p.data -= lr * grad / torch.sqrt(g2 + 1e-5)
```

```python
B = 2  # Batch size
D = 4  # 维度
L = 3  # 层数
model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available())  # @stepover

optimizer = AdaGrad(model.parameters(), lr=0.01)  # @stepover
state = model.state_dict()  # @inspect state

# 计算梯度
x = torch.randn(B, D, device=cuda_if_available())
y = torch.tensor([4., 5.], device=cuda_if_available())
pred_y = model(x).mean()  # @stepover
loss = F.mse_loss(input=pred_y, target=y)
loss.backward()

# 参数步进与状态释放
optimizer.step()
optimizer_state = {i: dict(p_state) for i, (p, p_state) in enumerate(optimizer.state.items())}  # @inspect optimizer_state
optimizer.zero_grad(set_to_none=True)
```

### 训练显存完整账本与扩展阅读

针对上述 `DeepNetwork`（参数量 $P = D^2 L$），混合精度训练下的四项显存构成如下：

```python
num_parameters = D * D * L
parameter_memory = 2 * num_parameters        # bf16 权重：2 字节/参数
gradient_memory = 2 * num_parameters         # bf16 梯度：2 字节/参数
optimizer_state_memory = 4 * num_parameters  # fp32 状态：AdaGrad 4 字节/参数（Adam 为 8 字节/参数）
activation_memory = 2 * (B * D * L)          # bf16 激活值：2 字节/元素

total_memory = parameter_memory + activation_memory + gradient_memory + optimizer_state_memory
flops = 6 * B * num_parameters  # 单步训练总 FLOPs
```

- 为保证数值稳定性（跨多步累积梯度幂次滑动平均），优化器状态通常使用 **FP32** 存储：
  - **AdaGrad**：4 字节/参数（存储二阶矩 $g^2$）；
  - **Adam / AdamW**：8 字节/参数（存储一阶矩 $m$ 与二阶矩 $v$）；在标准混合精度实现中，还常额外维护 4 字节/参数的 **FP32 主权重副本（Master Weights）**，使静态总显存达到 **$2 + 2 + 4 + 8 = 16$ 字节/参数**。
- Transformer 架构的完整显存与 FLOPs 核算将在 **Assignment 1** 中动手实现，扩展参考博文：
  - [Transformer 显存分析（erees.dev）](https://erees.dev/transformer-memory/)
  - [Transformer FLOPs 计算（Adam Casson）](https://www.adamcasson.com/posts/transformer-flops)

### 完整最小训练循环（Training Loop）

使用合成线性真值数据测试端到端训练循环与基础正确性（Sanity Check）：

```python
def train_loop():
    # 真实线性函数权重为 (0, 1, 2, ..., D-1)
    D = 16  # 维度
    true_w = torch.arange(D, dtype=torch.float32, device=cuda_if_available())

    # 生成 (x, y) 样本对的数据加载器
    B = 4  # Batch size
    def get_batch() -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(B, D).to(cuda_if_available())
        true_y = x @ true_w
        return (x, true_y)

    # 定义模型与优化器
    L = 2  # 层数
    model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available()) # @stepover
    optimizer = AdaGrad(model.parameters(), lr=0.01) # @stepover

    # 训练步进
    num_train_steps = 3
    for t in range(num_train_steps):
        # 获取数据
        x, y = get_batch()

        # 前向传播（计算 loss）
        pred_y = model(x).mean()  # @stepover
        loss = F.mse_loss(pred_y, y)

        # 反向传播（计算梯度）
        loss.backward()

        # 更新参数并清零梯度
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
```

---

## 显存优化技术：梯度累积与激活值重计算

### 1. 梯度累积（Gradient Accumulation）

大 Batch Size 能提升训练稳定性，但**激活值显存随 Batch Size 线性增长**（$2 B D L$），极易触发显存溢出（OOM）。

```python
B = 64     # 目标有效 Batch size
D = 1024   # 维度
L = 16     # 层数
activation_memory = 2 * B * D * L  # (bf16 下) @inspect activation_memory
```

**梯度累积（Gradient Accumulation）**的工程做法：
1. 将大 Batch 拆分为多个微批次（Micro-batches，例如 `micro_batch_size = B / 4`）；
2. 在每个微批次上独立执行前向与反向传播，**累加梯度而不清零**；
3. 每隔 `batch_size / micro_batch_size` 步，执行一次 `optimizer.step()` 并清零梯度。

```python
micro_batch_size = B / 4
activation_memory = 2 * micro_batch_size * D * L  # 激活显存缩减为原来的 1/4
```

### 2. 激活值重计算 / 检查点（Activation Checkpointing）

在推理阶段，我们不需要计算梯度，因此只需保留**当前层**的激活值；但在训练阶段，反向传播需要用到所有中间层的激活值，导致激活显存随网络深度 $L$ 线性膨胀（$O(L)$）。

**激活值检查点（Activation Checkpointing，亦称 Gradient Checkpointing 或 Rematerialization）**的核心思想是**以计算换显存（Tradeoff memory for compute）**：
- **前向传播**：仅在部分选定的检查点层保留激活值；
- **反向传播**：从最近的前置检查点重新前向计算缺失的中间激活值。

```text
# 存储全部激活值：        x g1 h1 g2 h2 g3 h3 g4 h4
# 层级激活值检查点：      x    h1    h2    h3    h4
```

```python
class DeepNetworkCheckpointed(nn.Module):
    """Same as DeepNetwork, but with activation checkpointing."""
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Block(dim) for i in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 顺序通过每一层
        for layer in self.layers:
            # 关键：仅在检查点保留激活值，层内中间激活在反向时重计算
            x = torch.utils.checkpoint.checkpoint(layer, x)  # @stepover
        return x
```

```python
B = 64     # Batch size
D = 1024   # 维度
L = 16     # 层数

x = torch.randn(B, D, device=cuda_if_available(), requires_grad=True)
activation_memory = 2 * B * D * L  # @inspect activation_memory

model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available())  # @stepover
memory = get_max_memory_usage(lambda: model(x).sum().backward())  # @inspect memory @stepover

model = DeepNetworkCheckpointed(dim=D, num_layers=L).to(cuda_if_available())  # @stepover
checkpointed_memory = get_max_memory_usage(lambda: model(x).sum().backward())  # @inspect checkpointed_memory @stepover
```

对于极深网络（$L$ 很大），检查点的放置间隔决定了显存与重算代价的渐进复杂度权衡：

```text
# 存储全部层： | h1 h2 h3 h4 h5 h6 h7 h8 h9 |
# 不存任何层： |                            |
# 分段检查点： |    h3       h6          h9 |
```

| 检查点策略 | 激活值显存复杂度 | 额外重计算复杂度 | 说明 |
| :--- | :--- | :--- | :--- |
| **存储每层激活** | $O(L)$ | $0$ | 无重计算开销，显存随深度线性增长 |
| **不存储任何激活** | $O(1)$ | $O(L^2)$ | 每层反向都要从网络起点重新前向，计算不可接受 |
| **每隔 $\sqrt{L}$ 层设检查点** | **$O(\sqrt{L})$** | **$O(L)$** | 重计算总量不超过 1 次额外前向，同时将显存压至次线性 |

---

## 附：官方基准测试与硬件工具函数（`lecture_02.py` 完整辅助实现）

为确保可复现性，完整保留讲义末尾的显存统计、硬件峰值查询、精确计时（含 `torch.cuda.synchronize()` 异步流同步）及参数计数函数：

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

---

## 本讲核心总结

- **一切皆张量运算**：模型参数、梯度、激活值、优化器状态和输入数据全部以张量形式存在于 CPU/GPU 内存中；
- **`einops` 是现代张量编程范式**：用显式命名维度代替易错的轴号索引（`einsum`、`reduce`、`rearrange`）；
- **$6ND$ 训练算力法则**：单步训练约消耗 $6 \times (\text{数据点数}) \times (\text{参数量})$ FLOPs（前向 $2$、反向对输入与权重求导各 $2$）；
- **算术强度与 Roofline 分析**：区分 **Compute-bound** 与 **Memory-bound**；大矩阵乘法受限于算力（训练阶段核心），而逐元素操作（ReLU/GeLU）与矩阵-向量乘法（推理 Decode 核心）受限于内存带宽；
- **显存优化组合拳**：混合精度（BF16 + FP32 优化器状态）、梯度累积（削减每步 micro-batch 激活显存）与激活值检查点（以线性重算代价将激活显存降至 $O(\sqrt{L})$）。
