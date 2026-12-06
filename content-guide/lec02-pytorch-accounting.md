本讲围绕大模型训练系统的核心工程问题展开：在给定的算力与显存预算下，如何从张量语义、硬件规格与线性代数第一性原理出发，定量核算任意计算任务的 **FLOPs**、**内存带宽瓶颈** 与 **峰值显存占用**，从而最大化计算效率（Computational Efficiency）。本精学指南完整覆盖官方讲义 [`lecture_02.py`](https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py) 全部代码、公式与硬件数据，并补全被跳过的数学推导、Transformer 逐层账本与底层显存机制。

在 CS336 知识体系中，本讲承接 [Lecture 1 课程动机与 BPE 分词](../lec01-overview-tokenization/)（将原始文本离散化为整数 Token 序列），并为后续的 [Lecture 3 Transformer 现代架构](../lec03-architectures/)、[Lecture 5 GPU/TPU 微架构](../lec05-gpus-tpus/)、[Lecture 6 Triton 融合核](../lec06-kernels-triton/)、[Lecture 7–8 分布式并行](../lec07-parallelism-collectives/) 与 [Assignment 1 从零实现 Transformer](../asst1-basics/) 建立统一的定量核算基线。

<div class="intuition-box">
<div class="box-label">本讲三层学习目标（lecture_02.py）</div>

1. **机制（Mechanics）**：掌握 PyTorch 张量内存模型、设备迁移、`einops` 维度命名原语与自动求导语义；
2. **思维方式（Mindset）**：养成在编写代码与提交集群作业前，先完成纸面 **资源核算（Resource Accounting）** 的工程习惯；
3. **系统直觉（Intuitions）**：定量理解算力、显存容量与 HBM 带宽分别消耗在哪些算子上——本讲不含任何玄学调参技巧，完全基于硬件与数学事实。

</div>

> 课程实务与研究动态（`lecture_02.py` 开篇注记）：课程使用 CS336 Slack 与 Modal 算力平台（需以 Stanford 邮箱注册），并配套 [AI 策略指南](https://docs.google.com/document/d/1SZAlExB1qAc9izHt54gwunNpjKE6wXb8Y7yA_e-baK8/edit?tab=t.0) 与 [集群使用指南](https://docs.google.com/document/d/1cHE0iKVyXLJ3XpIs2XuXTmZ-HMmPk2hIPeCvy-AydMg/edit?tab=t.otis27tacaef)。研究进展方面，Stanford 开源项目 **Marin** 完成了 $10^{23}\text{ FLOPs}$ 级别训练运行，实测损失与缩放律 [预测曲线高度吻合](https://x.com/WilliamBarrHeld/status/2039373983632814318)（详见 [Lecture 11 缩放实践](../lec11-scaling-laws-mup/)）。

---

## 1. 先行实战：两个集群级“信封背面”估算与交互账本

在展开细节前，直接用两个真实集群规模的问题建立定量坐标系。

### 问题 A：训练耗时估算

**问题**：在 $1024$ 张 NVIDIA H100 GPU 上，用 $15\text{T}$ tokens 训练一个 $70\text{B}$ 参数的模型需要多少天？

```python
total_flops = 6 * 70e9 * 15e12  # 6.3e24 FLOPs
h100_flop_per_sec = 1979e12 / 2 # 989.5 TFLOP/s (BF16 稠密峰值，不含 2:4 稀疏)
mfu = 0.5                       # 假设模型算力利用率为 50%
flops_per_day = h100_flop_per_sec * mfu * 1024 * 60 * 60 * 24
days = total_flops / flops_per_day
```

逐步展开数值计算：

1. **总浮点运算量**（由第 5 节证明的 $6ND$ 法则）：
   $$\text{Total FLOPs} = 6 \times (70 \times 10^9) \times (15 \times 10^{12}) = 6.3 \times 10^{24}\text{ FLOPs}$$
2. **单卡有效吞吐**：H100 官方标称 BF16 稀疏峰值为 $1979\text{ TFLOP/s}$，常规稠密训练减半为 $989.5\text{ TFLOP/s}$；按 $\text{MFU} = 0.5$ 计，单卡有效算力为 $494.75\text{ TFLOP/s}$；
3. **集群每日有效算力**：
   $$\text{FLOPs/day} = 989.5 \times 10^{12} \times 0.5 \times 1024 \times 86400 \approx 4.3775 \times 10^{22}\text{ FLOPs/天}$$
4. **预计训练时长**：
   $$\text{Days} = \frac{6.3 \times 10^{24}}{4.3775 \times 10^{22}} \approx 143.9\text{ 天}$$

### 问题 B：单节点可训练的最大参数规模

**问题**：使用 AdamW 优化器，在 $8$ 张 $80\text{ GB}$ H100 GPU 上最多能训练多大参数量的模型？

```python
h100_bytes = 80e9
bytes_per_parameter = 2 + 2 + (4 + 4)  # 参数 (2) + 梯度 (2) + AdamW 一/二阶矩 (4 + 4)
num_parameters = (h100_bytes * 8) / bytes_per_parameter
```

- **集群总 HBM 容量**：$8 \times 80\text{ GB} = 640\text{ GB}$；
- **极简估算口径（12 字节/参数）**：BF16 参数 $2\text{ B}$ + BF16 梯度 $2\text{ B}$ + FP32 优化器一阶矩与二阶矩 $(4 + 4)\text{ B} = 12\text{ 字节/参数}$，给出上界 $640 \times 10^9 / 12 \approx \mathbf{53.3\text{B}}$；
- **生产混合精度口径（16 字节/参数）**：若按工业标准额外保留 $4\text{ B}$ 的 **FP32 主权重副本（Master Weights）**，则静态开销为 $16\text{ 字节/参数}$，上界收缩为 $640 \times 10^9 / 16 = \mathbf{40.0\text{B}}$；
- **关键约束（Caveat）**：以上两者均 **尚未计入激活值（Activations）显存**（随 Batch Size、序列长度与层数增长），因此仅是严格的理论上界。

### 交互式资源核算账本

<div data-widget="cs336-accounting"></div>

<div class="intuition-box">
<div class="box-label">动手实验：拖动滑块验证三个临界转变</div>

1. **复现问题 A**：将参数量调至 `70 B`、Token 量调至 `15.0 T`、卡数调至 `1024 卡`。观察总计算量精确为 `6300 × 10²¹`（即 $6.3 \times 10^{24}\text{ FLOPs}$）；组件按更保守的 **45% MFU** 核算，耗时升至约 **160.1 天**（对比讲义 50% MFU 下的 143.9 天，直观感受 5 个百分点 MFU 对应的半个月集群成本）；
2. **观察单卡 H100 显存边界**：固定其他参数，将参数量从 `4 B` 拖到 `5 B`。按生产级 `16 B/参数` 静态显存，4B 占 `64 GB` 尚可留在单卡 80GB H100 内（预留给激活与 CUDA 上下文），而 5B 的静态显存即达 `80 GB`，必须引入多卡切分；
3. **检视数据/参数比 $D/N$**：将 `7 B` 模型从 `0.1 T`（$D/N \approx 14$，接近 Chinchilla 最优比 $20$）推到 `15.0 T`（$D/N \approx 2143$，现代推理导向的极度过训练区间），体会算力预算随 $D$ 线性暴涨而静态显存保持不变的特性。

</div>

---

## 2. 张量内存模型、五代浮点格式与混合精度原理

### 2.1 张量是深度学习系统的统一存储载体

在 PyTorch 系统中，所有状态对象均以 **张量（Tensor）** 形式驻留于内存或显存中：

| 状态类别 | 工程角色 | 代表性规模示例 |
| :--- | :--- | :--- |
| **数据（Data）** | 输入 Token ID 序列或批次特征 | $(B, S)$ 整数张量 |
| **模型参数（Parameters）** | 可学习权重矩阵与归一化缩放因子 | 如 [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)（见 [Hugging Face 权重索引](https://huggingface.co/deepseek-ai/DeepSeek-V3.2?show_file_info=model.safetensors.index.json)） |
| **梯度（Gradients）** | 损失函数对各参数的偏导数 | 形状与参数一一对应 |
| **优化器状态（Optimizer State）** | 历史梯度一阶矩 $m$、二阶矩 $v$ 与 FP32 主权重 | 通常占静态显存的 75% |
| **激活值（Activations）** | 前向传播产生的中间输出，供反向计算梯度 | Transformer 中常见 4 阶张量 $(B, S, H, D)$ |

每个张量的 **阶数（Rank）** 即其维度数。在 Transformer 注意力模块中，4 阶张量是最核心的布局形式：

```python
x = torch.zeros(4)        # rank 1（向量）
x = torch.zeros(4, 8)     # rank 2（矩阵）
x = torch.zeros(4, 8, 2)  # rank 3

# Transformer 典型 4 阶张量
B = 32   # Batch size（批大小）
S = 16   # Sequence length（序列长度）
H = 16   # Number of heads（注意力头数）
D = 64   # Hidden dimension per head（每头维度）
x = torch.zeros(B, S, H, D)
```

任意张量的显存字节数严格由 **元素总数** 与 **单元素字节宽** 决定：

$$\text{Memory}(x) = \text{numel}(x) \times \text{element\_size}(x)$$

```python
x = torch.zeros(4, 8)
assert x.dtype == torch.float32          # PyTorch 默认单精度
assert x.numel() == 4 * 8                # 32 个元素
assert x.element_size() == 4             # FP32 每元素 4 字节
assert get_memory_usage(x) == 4 * 8 * 4  # 128 字节

# GPT-3 前馈层中的单个权重矩阵 (49152 x 12288, FP32)
# 49152 * 12288 * 4 = 2,415,919,104 bytes = 2304 MiB = 2.25 GiB ≈ 2.42 GB
assert get_memory_usage(torch.empty(12288 * 4, 12288)) == 2304 * 1024 * 1024
```

### 2.2 IEEE-754 浮点编码与五代数值格式演进

对于具有 $1$ 位符号位 $S$、$E$ 位指数位（偏置 $\text{bias} = 2^{E-1} - 1$）与 $M$ 位尾数位（Mantissa / Significand）的标准浮点格式，其表示的实数值分为两类：

<div class="formula-card">
<div class="box-label">浮点数值解码公式（正规数与次正规数）</div>

- **正规数（Normal，$1 \le e \le 2^E - 2$）**：
  $$x = (-1)^S \times 2^{\,e - \text{bias}} \times \left(1 + \sum_{i=1}^{M} b_i \, 2^{-i}\right)$$
- **次正规数（Subnormal，$e = 0$，消除零点附近的骤降断层）**：
  $$x = (-1)^S \times 2^{\,1 - \text{bias}} \times \left(\sum_{i=1}^{M} b_i \, 2^{-i}\right)$$

由此直接推导出关键极限值：
- **最小正正规数**：$2^{1 - \text{bias}}$；
- **最小正次正规数（下溢绝对底线）**：$2^{1 - \text{bias} - M}$；
- **机器精度 / 相对分辨率（ULP at $1.0$）**：$\epsilon = 2^{-M}$。

</div>

![FP32 单精度浮点数位宽分布（1 位符号、8 位指数、23 位尾数）](/assets/images/fp32.png)

![FP16 半精度浮点数位宽分布（1 位符号、5 位指数、10 位尾数）](/assets/images/fp16.png)

![BF16 脑浮点数位宽分布（1 位符号、8 位指数、7 位尾数）](/assets/images/bf16.png)

传统科学计算依赖 FP32 甚至 FP64，而深度学习硬件演进的主线是在 **不破坏收敛稳定性的前提下持续压缩位宽**，以同步获得显存带宽减半与 Tensor Core 吞吐翻倍：

| 格式 | 布局 `(S, E, M)` | 偏置 `bias` | 最大有限值 | 最小正规数 | 最小次正规数 | 机器精度 $2^{-M}$ | 工程角色与数值失效模式 |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| **FP32** | `(1, 8, 23)` | $127$ | $\approx 3.40 \times 10^{38}$ | $2^{-126} \approx 1.18 \times 10^{-38}$ | $2^{-149} \approx 1.40 \times 10^{-45}$ | $2^{-23} \approx 1.19 \times 10^{-7}$ | 主权重、AdamW $m/v$ 状态、Softmax/Norm 累加 |
| **FP16** | `(1, 5, 10)` | $15$ | $65504$ | $2^{-14} \approx 6.10 \times 10^{-5}$ | $2^{-24} \approx 5.96 \times 10^{-8}$ | $2^{-10} \approx 9.77 \times 10^{-4}$ | 动态范围窄：$10^{-8}$ 即下溢归零，$>65504$ 上溢为 `Inf`，需配合 Dynamic Loss Scaling |
| **BF16** | `(1, 8, 7)` | $127$ | $\approx 3.39 \times 10^{38}$ | $2^{-126} \approx 1.18 \times 10^{-38}$ | $2^{-133} \approx 9.18 \times 10^{-41}$ | $2^{-7} \approx 7.81 \times 10^{-3}$ | 与 FP32 同动态范围、占 2 字节；前/反向 GEMM 主力，但 **7 位尾数会导致小步长原地更新被舍入吞没** |
| **FP8 (E4M3)** | `(1, 4, 3)` | $7$ | $448$ | $2^{-6} = 0.015625$ | $2^{-9} \approx 1.95 \times 10^{-3}$ | $2^{-3} = 0.125$ | 无 `Inf` 编码（仅留全 1 为 `NaN` 以换取最大数 $448$）；用于前向权重与激活 |
| **FP8 (E5M2)** | `(1, 5, 2)` | $15$ | $57344$ | $2^{-14} \approx 6.10 \times 10^{-5}$ | $2^{-16} \approx 1.53 \times 10^{-5}$ | $2^{-2} = 0.25$ | 指数位与 FP16 相同，专用于跨度更大的反向梯度 |
| **NVFP4** | `4-bit` + 块缩放 | 块级 Scale | 归一化集 $[-6, 6]$ | $0.5$（未缩放） | — | — | 仅 4 bit：离散值 $\{-6,-4,-3,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,3,4,6\}$，靠块级共享缩放因子扩展动态范围 |

**下溢对比的直接数值验证**（为什么 Google Brain 在 2018 年提出 BF16）：

- **FP16**：最小次正规数为 $2^{-24} \approx 5.96 \times 10^{-8}$。对于数值 $10^{-8} < \frac{1}{2} \times 5.96 \times 10^{-8}$，舍入后严格归零（Underflow），在反向传播中会直接抹除小梯度；
- **BF16**：指数位与 FP32 一致（8 位），最小次正规数低至 $2^{-133} \approx 9.18 \times 10^{-41}$，因此 $10^{-8}$ 毫无下溢风险。

```python
x_fp16 = torch.tensor([1e-8], dtype=torch.float16)
assert x_fp16 == 0   # 下溢归零！

x_bf16 = torch.tensor([1e-8], dtype=torch.bfloat16)
assert x_bf16 != 0   # 保留非零值，无下溢
```

**更低精度前沿（FP8 与 NVFP4）**：
- **FP8（2022 标准化）**：由机器学习需求驱动（[NVIDIA FP8 Primer](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html)、[Micikevicius et al., 2022](https://arxiv.org/pdf/2209.05433.pdf)），H100 原生支持 `E4M3` 与 `E5M2`；
- **NVFP4（2025）**：NVIDIA 推出的 4-bit 浮点格式（[NVFP4 博客](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)），每块（Block）共享一个独立缩放因子以保持高有效动态范围（代价是块内相邻元素无法自由跨越极端量级）。[NVIDIA Nemotron 3 Super（2026）](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf) 即采用了 NVFP4 训练，其中底层缩放由 NVIDIA 库自动接管。

### 2.3 混合精度训练与“大数吃小数”舍入机理

纯 FP32 显存开销过高，而纯 FP16 乃至纯 BF16 训练都容易引发不稳定。工业界标准方案是 [混合精度训练（Micikevicius et al., 2017）](https://arxiv.org/pdf/1710.03740.pdf)：

- **参数副本、前向激活与反向梯度**：使用 `bf16`；
- **优化器状态与主权重副本**：使用 `fp32`。

为什么必须用 FP32 维护主权重与优化器状态？直接从 BF16 尾数间距推导 **大数吃小数（Swamping / Catastrophic Rounding）** 现象：

<div class="formula-card">
<div class="box-label">BF16 权重原地更新停滞条件</div>

设某权重 $w = 1.0$（BF16），其尾数仅 $M = 7$ 位，在 $[1.0, 2.0)$ 区间内相邻两个可表示数之间的步距为：
$$\text{ULP}_{\text{BF16}}(1.0) = 2^{-7} = 7.8125 \times 10^{-3}$$
采用四舍五入到最近偶数（Round-to-Nearest-Even）时，半间距为 $\frac{1}{2}\text{ULP} = 2^{-8} = 3.90625 \times 10^{-3}$。而在 AdamW 训练中，典型单步更新量 $|\Delta w| = \eta \cdot \left|\frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}\right| \sim 10^{-4}$ 至 $10^{-3}$，满足：
$$|\Delta w| < 2^{-8} \implies \text{fl}_{\text{BF16}}(w + \Delta w) = w$$
所有小步长更新将被硬件舍入器彻底抹零，模型陷入事实上的 **更新停滞（Zero-update stagnation）**。此外，H100 Tensor Core 在执行 BF16 矩阵乘时，虽以 BF16 读取输入，但内部点积累加器（FMA Accumulator）以 **FP32** 运行，防止长内积维度累加失真。

</div>

在 PyTorch 中，[AMP（Automatic Mixed Precision）](https://pytorch.org/docs/stable/amp.html) 自动将安全算子（如 GEMM）降精度为 `bf16`，同时将数值敏感算子（如 `exp`、`softmax`、`log_sum_exp`、`LayerNorm`/`RMSNorm` 方差归约）保留在 `fp32`：

```python
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    x = torch.zeros(4, 8)
```

---

## 3. 设备显存、张量步长（Stride）与 `einops` 编程原语

### 3.1 CPU 内存与 GPU 显存分离

![CPU 内存与 GPU 显存（HBM）分离架构示意](/assets/images/cpu-gpu.png)

PyTorch 默认在 CPU 主存分配张量。要利用 GPU 的大规模并行算力，必须将张量显式迁移至 GPU 高带宽显存（HBM），或直接在目标设备上构造以避免 PCIe 拷贝开销：

```python
x = torch.zeros(32, 32)
assert x.device == torch.device("cpu")

device = cuda_if_available()

# 方式一：显式拷贝至 GPU
x = x.to(device)

# 方式二：上下文管理器直接在 GPU 上分配
with torch.device(device):
    x = torch.zeros(32, 32)
    assert x.device == device
```

### 3.2 底层存储视图：`storage()`、`stride()` 与 GPU 合并访存陷阱

在编写 [Assignment 1](../asst1-basics/) 模型代码与 [Lecture 6 / Assignment 2](../lec06-kernels-triton/) 自定义 Triton 核函数时，必须清楚 PyTorch 的 **物理-逻辑分离模型**：任何多维张量在 HBM 中都是一维连续字节数组（`untyped_storage()`），逻辑形状仅由视图元数据 `(size, stride, storage_offset)` 定义。

对于形状 $(d_0, \dots, d_{k-1})$、步长 $(s_0, \dots, s_{k-1})$ 的张量，逻辑索引 $(i_0, \dots, i_{k-1})$ 对应的物理偏移量为：

$$\text{physical\_index} = \text{storage\_offset} + \sum_{j=0}^{k-1} i_j \cdot s_j$$

标准行优先（Row-major）连续张量满足递归关系 $s_{k-1} = 1$、$s_j = s_{j+1} \cdot d_{j+1}$。

```text
x = torch.arange(6).reshape(2, 3)         y = x.transpose(0, 1)
shape = (2, 3), stride = (3, 1)           shape = (3, 2), stride = (1, 3)
is_contiguous() == True                   is_contiguous() == False

共享同一块一维 HBM 物理存储（零拷贝）:
Offset:  [ 0 ]  [ 1 ]  [ 2 ]  [ 3 ]  [ 4 ]  [ 5 ]
Value:   | 0 |  | 1 |  | 2 |  | 3 |  | 4 |  | 5 |
         ▲      ▲      ▲      ▲      ▲      ▲
x[0,*] ──┘──────┘──────┘      │      │      │
y[0,0] ──┘   y[0,1] ──────────┘  (y 沿末维步长为 3，跨距读取)
```

| 操作 / 场景 | 底层行为 | 工程影响与性能隐患 |
| :--- | :--- | :--- |
| `transpose` / `permute` / 切片 | 仅修改 `size` 与 `stride` 元数据 | $O(1)$ 零拷贝，但通常破坏 `is_contiguous()` |
| `view(*new_shape)` | 严格要求当前步长与新形状兼容 | 绝不分配新显存；不兼容时立即抛 `RuntimeError`，显式暴露隐性重排需求 |
| `reshape(*new_shape)` | 兼容时返回视图；否则内部调用 `.contiguous()` | 热路径中不兼容的 `reshape` 会静默分配同等大小临时显存并触发 HBM 读写拷贝 |
| 非连续张量传入自定义 CUDA/Triton 核 | 线程束（Warp，32 线程）沿 `stride > 1` 读取 | 若忽略 stride 会读错地址产生静默数值错误；即便传入 stride，合并访存（32B/128B 事务）也会退化为最多 32 次独立访存，带宽暴跌 |

### 3.3 使用 `einops` 消除维度索引错误

传统 PyTorch 依赖整数维度下标（如 `x @ y.transpose(-2, -1)`），在多头注意力等高阶张量运算中极易写错轴序。[`einops`](https://einops.rocks/1-einops-basics/) 借鉴爱因斯坦求和约定（Einstein, 1916），将每个维度的语义名称直接写入算子签名：

1. **`einsum`（广义矩阵乘法）**：未出现在输出端的命名维度自动沿该轴求和归约；`...` 表示对任意前置批维度广播。
   ```python
   # 2D 矩阵乘
   x = torch.ones(3, 4)  # seq1 hidden
   y = torch.ones(4, 3)  # hidden seq2
   z = einsum(x, y, "seq1 hidden, hidden seq2 -> seq1 seq2")

   # 3D 批量注意力分数（替代 x @ y.transpose(-2, -1)）
   x = torch.ones(2, 3, 4)  # batch seq1 hidden
   y = torch.ones(2, 3, 4)  # batch seq2 hidden
   z = einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")
   z = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")
   ```

2. **`reduce`（显式归约）**：支持 `sum`、`mean`、`max`、`min` 等规约算子。
   ```python
   x = torch.ones(2, 3, 4)  # batch seq hidden
   y = reduce(x, "... hidden -> ...", "sum")  # 等价于 x.sum(dim=-1)
   ```

3. **`rearrange`（拆分与合并复合维度）**：多头投影的标准范式。
   ```python
   x = torch.ones(3, 8)  # seq total_hidden (其中 total_hidden = heads * hidden1)
   w = torch.ones(4, 4)  # hidden1 hidden2

   # 拆分复合维 -> 逐头变换 -> 重新合并
   x = rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)
   x = einsum(x, w, "... hidden1, hidden1 hidden2 -> ... hidden2")
   x = rearrange(x, "... heads hidden2 -> ... (heads hidden2)")
   ```

<div class="intuition-box">
<div class="box-label">einops 底层显存纪律</div>

`rearrange(x, "b s (h d) -> b h s d", h=H)` 底层等价于 `view` + `transpose`，是纯零拷贝视图；而随后反向合并 `rearrange(x, "b h s d -> b s (h d)")` 因 `h` 与 `s` 发生轴交换导致内存不连续，底层必然触发 `.contiguous()` 显存重排。在做峰值显存剖析时，需将该重排产生的临时张量计入激活峰值。

</div>

---

## 4. 算力核算、Roofline 模型与 MFU 上界推导

### 4.1 FLOPs 与 FLOP/s、数量级坐标与 GPU 硬件规格

一次 **FLOP（Floating-Point Operation）** 指一次基本浮点加法或乘法。务必区分两个读音相同的缩写：

- **FLOPs**：浮点运算 **总次数**（工作量）；
- **FLOP/s（亦作 FLOPS）**：每秒浮点运算次数（硬件速度）。

**典型训练规模与算力标尺**：
- **GPT-3（2020）**：约 $3.14 \times 10^{23}\text{ FLOPs}$（[Lambda Labs 分析](https://lambdalabs.com/blog/demystifying-gpt-3)）；
- **GPT-4（2023，估算）**：约 $2 \times 10^{25}\text{ FLOPs}$（[Pat McGuinness 分析](https://patmcguinness.substack.com/p/gpt-4-details-revealed)）；
- **8 张 H100 满载运行 2 周**：
  $$8 \times (2 \times 7 \times 86400) \times 989.5 \times 10^{12} \approx 9.57 \times 10^{21}\text{ FLOPs}$$

**三代数据中心 GPU 稠密峰值规格**（直接对应 `lecture_02.py` 中的 `get_promised_flop_per_sec`）：

| GPU 型号 | FP32 峰值算力 | BF16 / FP16 稠密峰值算力 | 稀疏标称值说明 |
| :--- | :---: | :---: | :--- |
| **NVIDIA A100** | $19.5\text{ TFLOP/s}$ | $312\text{ TFLOP/s}$ | Tensor Core 稠密值 |
| **NVIDIA H100** | $67.5\text{ TFLOP/s}$ | $989.5\text{ TFLOP/s}$ | Datasheet 标称 $1979\text{ TFLOP/s}$ 为 2:4 稀疏峰值，稠密减半 |
| **NVIDIA B200** | $75.0\text{ TFLOP/s}$ | $2250\text{ TFLOP/s}$ | Datasheet 标称 $4.5\text{ PFLOP/s}$ 为 2:4 稀疏峰值，稠密减半 |

### 4.2 矩阵乘法 FLOPs、精确计时与 MFU

对矩阵乘法 $Y = X W$（$X \in \mathbb{R}^{B \times D}$，$W \in \mathbb{R}^{D \times K}$），输出矩阵有 $BK$ 个元素，每个元素 $Y_{i,k} = \sum_{j=1}^{D} X_{i,j} W_{j,k}$ 包含 $D$ 次乘法和 $D - 1$ 次加法，共 $BK(2D - 1) \approx \mathbf{2 B D K}\text{ FLOPs}$。

测量实际吞吐与 **模型算力利用率（Model FLOPs Utilization, MFU）** 时，由于 CUDA 核函数采用 **主机端异步发射（Asynchronous Launch）**，若不调用 `torch.cuda.synchronize()`，Python 计时器测得的只是 CPU 提交指令的微秒级耗时而非 GPU 执行耗时：

```python
def benchmark(func, num_trials: int = 5) -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()          # 清空历史队列
    def run():
        func()
        if torch.cuda.is_available():
            torch.cuda.synchronize()      # 等待本次 GPU 核函数真正执行完毕
    return timeit.timeit(run, number=num_trials) / num_trials

# CUDA 实测配置: B=16384, D=32768, K=8192 (CPU 回退: 1024, 256, 64)
actual_num_flops = 2 * B * D * K
actual_time = benchmark(lambda: x @ w)
actual_flop_per_sec = actual_num_flops / actual_time
promised_flop_per_sec = get_promised_flop_per_sec(x.dtype)
mfu = actual_flop_per_sec / promised_flop_per_sec
```

$$\text{MFU} = \frac{\text{actual FLOP/s}}{\text{promised FLOP/s}}$$

工程实践中，端到端训练 **$\text{MFU} \ge 0.5$** 即属优异水平。要解释为何 MFU 往往远低于 1，需要引入 **算术强度** 与 **Roofline 模型**。

### 4.3 算术强度（Arithmetic Intensity）与 Roofline 定量推导

![计算核心（Accelerator）与高带宽内存（HBM）之间的数据通路](/assets/images/compute-memory.png)

GPU 执行任何算子都包含三个步骤：**从 HBM 读入输入 → 在计算单元执行运算 → 将输出写回 HBM**。设硬件峰值算力为 $P_{\text{peak}}$（FLOP/s），HBM 带宽为 $W_{\text{mem}}$（bytes/s）；对 H100 SXM：

$$P_{\text{peak, BF16}} = 989.5 \times 10^{12}\text{ FLOP/s}, \qquad W_{\text{mem}} = 3.35 \times 10^{12}\text{ bytes/s}$$

设算子执行总浮点运算 $F$ FLOPs、搬运总字节数 $Q$ bytes，则计算耗时 $T_{\text{comp}} = F / P_{\text{peak}}$，访存耗时 $T_{\text{comm}} = Q / W_{\text{mem}}$。假设访存与计算可完美重叠（Pipeline Overlap）：

<div class="formula-card">
<div class="box-label">Roofline 模型与 MFU 上界完整推导</div>

总执行时间为两者的较大值：
$$T_{\text{total}} = \max\!\left(T_{\text{comp}},\ T_{\text{comm}}\right) = \max\!\left(\frac{F}{P_{\text{peak}}},\ \frac{Q}{W_{\text{mem}}}\right)$$
定义 **工作负载算术强度（Arithmetic Intensity）** $I_{\text{work}} = \frac{F}{Q}$ 与 **硬件算术强度拐点（Accelerator Intensity / Ridge Point）** $I_{\text{hw}} = \frac{P_{\text{peak}}}{W_{\text{mem}}}$。实测有效算力为：
$$P_{\text{actual}} = \frac{F}{T_{\text{total}}} = \frac{F}{\max\!\left(\frac{F}{P_{\text{peak}}},\ \frac{Q}{W_{\text{mem}}}\right)} = \min\!\left(P_{\text{peak}},\ \frac{F}{Q} \cdot W_{\text{mem}}\right) = \min\!\left(P_{\text{peak}},\ I_{\text{work}} \cdot W_{\text{mem}}\right)$$
两边同时除以 $P_{\text{peak}} = I_{\text{hw}} \cdot W_{\text{mem}}$，直接导出 MFU 的 Roofline 理论上界：
$$\text{MFU}_{\max} = \frac{P_{\text{actual}}}{P_{\text{peak}}} = \min\!\left(1,\ \frac{I_{\text{work}}}{I_{\text{hw}}}\right)$$

- **访存受限（Memory-bound）**：$I_{\text{work}} < I_{\text{hw}}$，此时 $T_{\text{comm}} > T_{\text{comp}}$，算力单元空等数据；
- **计算受限（Compute-bound）**：$I_{\text{work}} > I_{\text{hw}}$，此时 $T_{\text{comp}} > T_{\text{comm}}$，算力核心打满饱和。

</div>

**H100 拐点随精度变化**（精度越低，Tensor Core 越快，但带宽不变，因此拐点显著右移）：
- **H100 BF16**：$I_{\text{hw}} = \frac{989.5\text{ TFLOP/s}}{3.35\text{ TB/s}} \approx \mathbf{295.37\text{ FLOP/byte}}$；
- **H100 FP32**：$I_{\text{hw}} = \frac{67.5\text{ TFLOP/s}}{3.35\text{ TB/s}} \approx \mathbf{20.15\text{ FLOP/byte}}$。

### 4.4 五类核心算子在 H100 BF16 上的瓶颈实算

以下完整核算 `lecture_02.py` 中的五类算子（均采用 `bfloat16`，即每元素 $2$ 字节）：

| 算子 | 张量规模 | 访存字节数 $Q$（读+写） | 计算量 $F$（FLOPs） | 算术强度 $I_{\text{work}} = F/Q$ | 对比 $295.37$ | 瓶颈状态与系统含义 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **1. ReLU** | $x \in \mathbb{R}^n$ ($n=2^{20}$) | $2n + 2n = 4n$ | $n$（逐元素比较） | $0.25$ | $\ll 295.37$ | **Memory-bound**（MFU 上界 $< 0.1\%$） |
| **2. GeLU** | $x \in \mathbb{R}^n$ ($n=2^{20}$) | $2n + 2n = 4n$ | $\approx 20n$（含 $\tanh$ 多项式近似） | $5.0$ | $\ll 295.37$ | **Memory-bound**：尽管计算量是 ReLU 的 20 倍，**孤立执行时两者耗时几乎相同** |
| **3. 向量点积** | $x, w \in \mathbb{R}^n$ ($n=2^{20}$) | $2n + 2n + 2 \approx 4n$ | $2n - 1$ | $\approx 0.50$ | $\ll 295.37$ | **Memory-bound** |
| **4. 矩阵-向量乘 (GEMV)** | $x \in \mathbb{R}^n,\ W \in \mathbb{R}^{n\times n}$ ($n=1024$) | $2n + 2n^2 + 2n \approx 2n^2$ | $n(2n - 1) \approx 2n^2$ | $\approx 1.0$ | $\ll 295.37$ | **Memory-bound**：对应 Batch=1 的自回归推理 Decode，解释了为何 LLM 推理受限于带宽（见 [Lecture 10](../lec10-inference/)） |
| **5. 矩阵-矩阵乘 (GEMM)** | $X, W \in \mathbb{R}^{n\times n}$ ($n=1024$) | $2n^2 + 2n^2 + 2n^2 = 6n^2$ | $n^2(2n - 1) \approx 2n^3$ | $\frac{2n-1}{6} \approx \frac{n}{3} \approx \mathbf{341.2}$ | $> 295.37$ | **Compute-bound**：数据复用使 $F$ 按 $O(n^3)$ 增长而 $Q$ 仅 $O(n^2)$，打满 Tensor Core |

![JAX Scaling Book 中的 Roofline 性能曲线示意图](https://jax-ml.github.io/scaling-book/assets/img/roofline-improved-1400.webp)

（图片来源与扩展阅读：[JAX Scaling Book — Roofline](https://jax-ml.github.io/scaling-book/roofline/)。横轴每一竖切片对应一种计算负载，折线左侧斜坡斜率等于内存带宽 $W_{\text{mem}}$，右侧水平平台等于峰值算力 $P_{\text{peak}}$，折线拐点即 $I_{\text{hw}}$。）

<div class="intuition-box">
<div class="box-label">一般矩形矩阵乘的批大小阈值推导</div>

对于训练与推理中最通用的矩形矩阵乘 $(B, D) \times (D, K)$（BF16）：
$$I_{\text{work}} = \frac{2 B D K}{2(B D + D K + B K)} = \frac{1}{\frac{1}{K} + \frac{1}{B} + \frac{1}{D}}$$
当模型隐藏维度 $D, K \gg B$（例如推理 Batch Size 较小时），$\frac{1}{D}, \frac{1}{K}$ 可忽略，得 $I_{\text{work}} \approx B$。因此要让 H100 BF16 推理从 Memory-bound 进入 Compute-bound，批处理 Token 数至少需满足 **$B \gtrsim 295$**（若权重为 FP8 每元素 1 字节，则 $I_{\text{work}} \approx 2B$，临界批大小相应变化）。而孤立的逐元素算子（ReLU/GeLU/Norm）由于无法通过增大维度提升复用，唯有通过 **算子融合（Kernel Fusion）** 消除中间 HBM 读写（详见 [Lecture 6](../lec06-kernels-triton/)）。

</div>

---

## 5. 深度网络、反向传播 $2\times$ 定理与 Transformer 算力账本

### 5.1 基准深度网络与 Autograd 原理

![深度前馈网络的前向激活与反向梯度数据流](/assets/images/deep-network.png)

讲义构造了一个 $L$ 层、宽度为 $D$ 的 `DeepNetwork` 作为贯穿后续算力与显存剖析的干净模型（总参数量 $P = D^2 L$）：

```python
class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # 除以 sqrt(dim) 保持前向激活方差稳定为 O(1)
        self.weight = nn.Parameter(torch.randn(dim, dim) / math.sqrt(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x @ self.weight
        x = F.relu(x)
        return x

class DeepNetwork(nn.Module):
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Block(dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x
```

先看标量自动求导的最小校验：设 $\mathcal{L}(w) = \frac{1}{2}(x^\top w - 5)^2$，其中 $x = [1, 2, 3]^\top$、$w = [1, 1, 1]^\top$。按链式法则解析求导：

$$\hat{y} = x^\top w = 1 + 2 + 3 = 6, \qquad \frac{\partial \mathcal{L}}{\partial w} = (\hat{y} - 5) \cdot x = (6 - 5) \cdot [1, 2, 3]^\top = [1, 2, 3]^\top$$

PyTorch 中只需标记 `requires_grad=True` 并调用 `loss.backward()`，结果精确存入 `w.grad`。

### 5.2 矩阵反向传播 $2\times$ 定理与 $6ND$ 法则证明

考虑任意无偏置线性层 $Y = X W$，其中 $X \in \mathbb{R}^{M \times K}$，$W \in \mathbb{R}^{K \times N}$，$Y \in \mathbb{R}^{M \times N}$，标量损失为 $\mathcal{L}$。

<div class="formula-card">
<div class="box-label">定理：线性层反向计算量严格为前向的 2 倍（6ND 推导）</div>

1. **前向传播（1 次 GEMM）**：
   $$Y_{i,j} = \sum_{k=1}^{K} X_{i,k} W_{k,j} \implies \text{FLOPs}_{\text{fwd}} = 2 M K N$$

2. **反向传播（2 次等规模 GEMM）**：设上游传入梯度 $G_Y = \frac{\partial \mathcal{L}}{\partial Y} \in \mathbb{R}^{M \times N}$。利用链式法则逐元素展开：
   - **激活梯度（传向更浅层）**：
     $$(G_X)_{i,k} = \frac{\partial \mathcal{L}}{\partial X_{i,k}} = \sum_{j=1}^{N} \frac{\partial \mathcal{L}}{\partial Y_{i,j}} \frac{\partial Y_{i,j}}{\partial X_{i,k}} = \sum_{j=1}^{N} (G_Y)_{i,j} W_{k,j} \implies G_X = G_Y W^\top \in \mathbb{R}^{M \times K}$$
     形状 $(M \times N) \cdot (N \times K)$，计算量为 **$2 M N K$ FLOPs**。
   - **权重梯度（供优化器更新参数）**：
     $$(G_W)_{k,j} = \frac{\partial \mathcal{L}}{\partial W_{k,j}} = \sum_{i=1}^{M} \frac{\partial \mathcal{L}}{\partial Y_{i,j}} \frac{\partial Y_{i,j}}{\partial W_{k,j}} = \sum_{i=1}^{M} X_{i,k} (G_Y)_{i,j} \implies G_W = X^\top G_Y \in \mathbb{R}^{K \times N}$$
     形状 $(K \times M) \cdot (M \times N)$，计算量为 **$2 K M N$ FLOPs**。

3. **汇总全网所有线性层**：设总参数量 $P = \sum K_l N_l$（大语言模型常记为 $N$），总数据点/Token 数为 $D$（单步为 $B \cdot T$）：
   - **前向**：$2 N D$ FLOPs；
   - **反向**：$4 N D$ FLOPs；
   - **单步训练总计**：$\mathbf{6 N D}\text{ FLOPs}$。

</div>

在 `lecture_02.py` 的 2 层线性网络（$h_1 = x w_1$，$h_2 = h_1 w_2$）中，可用 `einops.einsum` 直接逐项数值验证 PyTorch 自动求导结果：

```python
# 聚焦第二层 h2 = h1 @ w2 (B=1024, D=256)
h1_grad = einsum(h2.grad, w2, "batch out, in out -> batch in")    # 2 * B * D * D FLOPs
assert torch.allclose(h1.grad, h1_grad)

w2_grad = einsum(h2.grad, h1, "batch out, batch in -> in out")    # 2 * B * D * D FLOPs
assert torch.allclose(w2.grad, w2_grad)

num_forward_flops  = 2 * B * D * D
num_backward_flops = (2 * B * D * D) + (2 * B * D * D)            # 精确等于 2x 前向
```

### 5.3 扩展至现代 Transformer（Pre-Norm + GQA + SwiGLU）逐层账本

讲义指出：$6ND$ 虽由 MLP 推导而来，但在短上下文下对 Transformer 同样是极佳近似。以下将其精确展开为 **Assignment 1** 所需的逐层核算表（设批大小 $B$、序列长 $T$、模型宽度 $d$、Query 头数 $h_q$、KV 头数 $h_{kv}$、每头维度 $d_h = d/h_q$、SwiGLU 宽度 $d_{ff} \approx \frac{8}{3}d$、层数 $L$、词表 $V$）：

| 模块 / 算子 | 单次矩阵乘形状 | 参数量 | 前向 FLOPs | 特性与缩放项 |
| :--- | :--- | :---: | :---: | :--- |
| **Q 投影** | $(BT, d) \times (d, h_q d_h)$ | $d^2$ | $2 B T d^2$ | 线性主项 |
| **K, V 投影** | $2 \times (BT, d) \times (d, h_{kv} d_h)$ | $2 d (h_{kv} d_h)$ | $4 B T d (h_{kv} d_h)$ | GQA 下按 $h_{kv}/h_q$ 缩减 |
| **注意力分数 $QK^\top$** | $B h_q$ 组 $(T, d_h) \times (d_h, T)$ | $0$ | $2 B T^2 d$ | 无权重参数，随 $T^2$ 增长 |
| **注意力加权 $PV$** | $B h_q$ 组 $(T, T) \times (T, d_h)$ | $0$ | $2 B T^2 d$ | 无权重参数，随 $T^2$ 增长 |
| **输出投影 $O$** | $(BT, d) \times (d, d)$ | $d^2$ | $2 B T d^2$ | 线性主项 |
| **SwiGLU MLP（三矩阵）** | $W_{\text{gate}}, W_{\text{up}}: (BT, d)\times(d, d_{ff})$<br>$W_{\text{down}}: (BT, d_{ff})\times(d_{ff}, d)$ | $3 d d_{ff}$<br>（$\approx 8 d^2$） | $6 B T d d_{ff}$<br>（$\approx 16 B T d^2$） | 单层最大算力项（占 $65\%\sim 70\%$） |
| **LM Head（全网 1 次）** | $(BT, d) \times (d, V)$ | $d V$ | $2 B T d V$ | 仅输出层执行（输入 Embedding 查表为 $0$ FLOPs） |

将全部 $L$ 层求和（MHA 下单层参数 $P_{\text{layer}} = 4d^2 + 3 d d_{ff} \approx 12d^2$）：

$$\text{FLOPs}_{\text{fwd}} = 2 (BT) N_{\text{non-emb}} + 2 (BT) dV + 4 L B T^2 d \approx 2 N D + 4 L B T^2 d$$

- **常规无重计算训练**：前向 + 反向 $\approx \mathbf{6 N D} + 12 L B T^2 d$（注：常规稠密反向为 $2\times$，故线性项为 $6ND$、注意力项为 $12 L B T^2 d$；若用 FlashAttention 且计入因果掩码减半，注意力项系数可作相应修正）；
- **开启全层 Activation Checkpointing**：反向需额外重算 1 次前向（$+2ND$），总线性算力升至约 **$\mathbf{8 N D}$**（增幅 $33\%$）。

---

## 6. 优化器演进、完整训练循环与混合精度显存账本

### 6.1 从 SGD 到 AdaGrad 与 AdamW

不同一阶优化器的演进围绕 **历史一阶动量** 与 **二阶自适应缩放** 展开：

| 优化器 | 核心更新规则 | 每参数 FP32 状态量 | 典型状态显存 |
| :--- | :--- | :--- | :---: |
| **SGD** | $\theta_{t} = \theta_{t-1} - \eta g_t$ | 无 | $0\text{ B}$ |
| **SGD + Momentum** | $m_t = \beta m_{t-1} + g_t,\ \theta_t = \theta_{t-1} - \eta m_t$ | 一阶动量 $m$ | $4\text{ B}$ |
| **AdaGrad**（[Duchi et al., 2011](https://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf)） | $G_t = G_{t-1} + g_t^2,\ \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{G_t + \epsilon}} g_t$ | 累积平方梯度 $G$ | $4\text{ B}$ |
| **RMSProp** | $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,\ \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{v_t + \epsilon}} g_t$ | 指数平滑二阶矩 $v$ | $4\text{ B}$ |
| **Adam / AdamW** | 结合一阶矩 $m_t$、二阶矩 $v_t$、偏差修正与解耦权重衰减 | $m$ + $v$（+ 生产级主权重） | $8\text{ B}$（含主权重 $12\text{ B}$） |

讲义手写 `AdaGrad` 优化器实现及标准最小训练循环（含 `optimizer.zero_grad(set_to_none=True)`，直接释放梯度张量内存而非填零）：

```python
class AdaGrad(torch.optim.Optimizer):
    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.01):
        super(AdaGrad, self).__init__(params, dict(lr=lr))

    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                state = self.state[p]
                grad = p.grad.data
                g2 = state.get("g2", torch.zeros_like(grad))  # sum_{i<=t} g_i^2
                g2 += torch.square(grad)
                state["g2"] = g2
                p.data -= lr * grad / torch.sqrt(g2 + 1e-5)
```

端到端训练循环（以合成线性目标 `true_w = torch.arange(D)` 做基础正确性验证）：

```python
D, B, L = 16, 4, 2
true_w = torch.arange(D, dtype=torch.float32, device=cuda_if_available())
model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available())
optimizer = AdaGrad(model.parameters(), lr=0.01)

for t in range(3):
    x = torch.randn(B, D, device=cuda_if_available())
    y = x @ true_w
    pred_y = model(x).mean()
    loss = F.mse_loss(input=pred_y, target=y)
    loss.backward()                            # 反向计算梯度
    optimizer.step()                           # 更新优化器状态与参数
    optimizer.zero_grad(set_to_none=True)      # 释放梯度显存，避免跨步累加
```

### 6.2 静态与动态训练显存完整账本

对 `DeepNetwork`（$P = D^2 L$），讲义将显存拆为四项（参数、梯度、激活值均用 BF16；优化器状态用 FP32 以防多步累积平方失真）：

$$\text{Total Memory} = \underbrace{2P}_{\text{BF16 参数}} + \underbrace{2P}_{\text{BF16 梯度}} + \underbrace{c_{\text{opt}} P}_{\text{FP32 优化器状态}} + \underbrace{2 B D L}_{\text{BF16 激活值}}$$

其中 $c_{\text{opt}} = 4$（AdaGrad）、$8$（极简 AdamW，合计 $12\text{ B/参数}$）或 $12$（生产级混合精度 AdamW 含 FP32 主权重，合计 **$16\text{ B/参数}$**）：

```text
生产级混合精度 AdamW 单参数 16 Bytes 静态显存布局与更新流
├── BF16 Weights (前/反向副本)      : 2 Bytes  ──► 前向 GEMM / 反向 dX
├── BF16 Gradients (反向梯度)       : 2 Bytes  ──► 梯度累积 / AllReduce
├── FP32 Master Weights (主权重)    : 4 Bytes  ──► 避免 BF16 小步长更新被舍入吞没
├── FP32 Momentum (一阶矩 m_t)      : 4 Bytes  ──► m_t = β1 m_{t-1} + (1 - β1) g_t
└── FP32 Variance (二阶矩 v_t)      : 4 Bytes  ──► v_t = β2 v_{t-1} + (1 - β2) g_t^2
更新路径: FP32 g_t ──► 更新 m_t, v_t ──► 更新 FP32 Master ──► 截断回写 BF16 Weights
```

将账本套用到 **7B**（$L=32, d=4096, h_q=32, d_{ff}=11008$）与 **70B**（$L=80, d=8192, h_q=64, d_{ff}=28672$）模型（设序列长 $T=4096$，已用 FlashAttention 避免物化 $T\times T$ 注意力矩阵）：

| 显存项 | 7B 模型 | 70B 模型 | 缩放规律与消除手段 |
| :--- | :---: | :---: | :--- |
| **BF16 权重** ($2N$) | $14\text{ GB}$ | $140\text{ GB}$ | FSDP / ZeRO-3、张量并行（TP）、流水线并行（PP） |
| **BF16 梯度** ($2N$) | $14\text{ GB}$ | $140\text{ GB}$ | ZeRO-2 / ZeRO-3 |
| **FP32 主权重 + $m, v$** ($12N$) | $84\text{ GB}$ | $840\text{ GB}$ | **占静态显存 75%**；ZeRO-1 即可跨数据并行卡均分（见 [Lecture 7](../lec07-parallelism-collectives/)） |
| **静态显存小计 ($16N$)** | **$112\text{ GB}$** | **$1120\text{ GB}$** | 8×80GB H100（640 GB）不计激活亦无法容纳 70B |
| **动态激活值（无重计算，BF16）** | $b=1$ 约 **$12\text{ GB}$**<br>$b=8$ 约 **$96\text{ GB}$** | $b=1$ 约 **$60+\text{ GB}$**<br>$b=8$ 约 **$480+\text{ GB}$** | 按 $b \cdot T \cdot L \cdot d$ 线性增长；靠 **梯度累积** 与 **激活检查点** 压制 |

> 扩展阅读（`lecture_02.py` 推荐）：[Transformer 显存分析（erees.dev）](https://erees.dev/transformer-memory/) 与 [Transformer FLOPs 详解（Adam Casson）](https://www.adamcasson.com/posts/transformer-flops)。

---

## 7. 激活显存优化：梯度累积与激活值检查点（重计算）

训练与推理在激活显存上存在本质不对称：**推理不求梯度，只需保留当前层输出（$O(1)$ 深度显存）**；而训练反向传播计算 $G_W = X^\top G_Y$ 必须用到前向输入激活 $X$，导致默认需保存全部 $L$ 层中间激活（$O(B \cdot L)$）。以下两种技术分别消除对 $B$ 和 $L$ 的显存依赖。

### 7.1 梯度累积（Gradient Accumulation）：解耦优化批大小与显存批大小

大 Batch Size 能降低梯度方差、提升训练稳定性，但激活显存按 $2 B D L$ 线性暴涨。**梯度累积** 的做法是将有效全局批大小 $B$ 拆分为 $K = B / b_{\text{micro}}$ 个微批次（Micro-batch）：

1. 连续执行 $K$ 次微批次前向与反向传播，**不调用 `zero_grad()`**，让 PyTorch 自动将各微批次梯度累加至 `p.grad`；
2. 每 $K$ 步执行一次 `optimizer.step()` 与 `optimizer.zero_grad(set_to_none=True)`。

```python
B, D, L = 64, 1024, 16
full_act_mem  = 2 * B * D * L          # 2,097,152 bytes (BF16)
micro_batch   = B // 4                 # K = 4 步累积
micro_act_mem = 2 * micro_batch * D * L # 显存严格降为 1/4
```

**数学等价性注意事项**：若损失函数为批内均值（`mean` reduction），则对第 $k$ 个微批次需将 `loss / K` 再做 `.backward()`，确保累加后的梯度 $\sum_{k=1}^{K} \frac{1}{K}\nabla \mathcal{L}_k$ 与单个大 Batch 的均值梯度严格一致（无额外 FLOPs 开销）。

### 7.2 激活值检查点（Activation Checkpointing / Rematerialization）

**核心原则：以计算换显存（Tradeoff memory for compute）**。前向传播时只保留部分检查点（Checkpoint）处的激活，丢弃中间态；反向传播到达某一段时，从最近的前置检查点重新前向计算缺失激活。

```text
存储全部中间激活:    x  g1  h1  g2  h2  g3  h3  g4  h4
块级检查点 (仅边界): x      h1      h2      h3      h4
分段检查点 (每 k 层): x              h3              h6              h9
```

PyTorch 一行 API 即可实现块级重计算（`lecture_02.py` 的 `DeepNetworkCheckpointed`，并用 `get_max_memory_usage` 实测 `torch.cuda.max_memory_allocated()` 峰值）：

```python
class DeepNetworkCheckpointed(nn.Module):
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Block(dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            # 前向仅保存块入口 x；块内激活丢弃，反向传播时重算
            x = torch.utils.checkpoint.checkpoint(layer, x)
        return x
```

<div class="formula-card">
<div class="box-label">最优检查点间距推导：为何每 $\sqrt{L}$ 层设点可达 $O(\sqrt{L})$ 显存与 $O(L)$ 重算？</div>

设网络共 $L$ 层，每层激活占用 $1$ 单位显存，前向计算代价为 $1$ 单位算力。若每隔 $k$ 层设置一个检查点（共 $L/k$ 段）：
1. **峰值激活显存**：需长期保留 $\frac{L}{k}$ 个检查点边界激活；反向传播处理任意一段时，须从该段起点重算并暂存段内全部 $k$ 层激活，因此峰值显存为：
   $$M(k) = \frac{L}{k} + k$$
   对 $k$ 求导令其为零（或直接由均值不等式）：
   $$\frac{dM}{dk} = -\frac{L}{k^2} + 1 = 0 \implies k^* = \sqrt{L}, \qquad M(k^*) = 2\sqrt{L} = O\!\left(\sqrt{L}\right)$$
2. **额外重计算代价**：每一段 $k$ 层在反向传播中至多被重新前向计算一次，全网总重算层数为：
   $$C_{\text{recomp}} = \frac{L}{k} \times k = L = O(L)$$
   即 **恒等于 1 次额外前向传播**（无论 $k$ 取多少，只要每段不嵌套重算，总重算量都不超过 1 次前向）。

</div>

四种检查点策略的完整对比：

| 检查点策略 | 激活显存复杂度 | 额外重计算量 | 训练总线性 FLOPs | 工程适用场景 |
| :--- | :---: | :---: | :---: | :--- |
| **全保留（默认）** | $O(L)$ | $0$ | $6ND$ | 显存充裕、追求极限吞吐 |
| **全丢弃（无检查点）** | $O(1)$ | $\sum_{i=1}^L i = O(L^2)$ | 不可接受 | 仅作理论下界对比 |
| **块级检查点（每 Block 入口存 1 份）** | $L \cdot M_{\text{boundary}}$ | $\le 1\times$ 前向 | $\approx 8ND$（$+33\%$） | Transformer 最常用：释放块内膨胀 $5\sim 10\times$ 的 SwiGLU/Attention 中间态 |
| **$\sqrt{L}$ 分段检查点** | **$O(\sqrt{L})$** | **$O(L)$（$1\times$ 前向）** | $\approx 8ND$ | 超深网络（$L$ 极大）的渐进最优方案 |

---

## 8. 工程速查清单与核心结论

<div class="takeaway">

**Lecture 2 核心法则速查（`lecture_02.py` 全景总结）**

1. **统一张量观**：参数、梯度、激活、优化器状态与数据全是张量；显存 $= \text{numel} \times \text{element\_size}$，跨设备操作需显式管理 CPU/GPU 内存与连续性（`stride`）。
2. **命名维度编程**：优先使用 `einops`（`einsum`、`reduce`、`rearrange`）替代易错的整数下标转置。
3. **训练算力铁律**：线性层反向 $= 2\times$ 前向，全网单步训练约 **$6 N D\text{ FLOPs}$**（开启全层激活检查点时约 **$8 N D$**；超长上下文须叠加注意力 $O(L B T^2 d)$ 项）。
4. **Roofline 决定瓶颈**：H100 BF16 拐点为 $295.37\text{ FLOP/byte}$，$\text{MFU}_{\max} = \min(1,\ \text{AI} / I_{\text{hw}})$。大矩阵乘（GEMM）属 **Compute-bound**，逐元素算子（ReLU/GeLU）与单请求解码（GEMV）属 **Memory-bound**。
5. **显存与扩展杠杆**：生产级混合精度 AdamW 静态显存为 **$16\text{ 字节/参数}$**（讲义极简口算不含主权重为 $12\text{ 字节/参数}$）；**梯度累积** 与 **激活检查点** 分别压低对 $B$ 和 $L$ 的激活显存占用，从而支持大 Batch 训练。

</div>

---

## 9. 深度自测与工作推导题

{% details 自测题 1：长上下文下 Transformer 的注意力二次项何时会击穿 6ND 近似？ %}
**题目**：考虑一个 $L = 32$、$d = 4096$、$d_{ff} = \frac{8}{3}d$ 的标准 MHA + SwiGLU Transformer（忽略词表与偏置项）。
1. 推导单层前向 FLOPs 中 $O(BTd^2)$ 线性项与 $O(BT^2d)$ 注意力项的精确系数；
2. 序列长度 $T$ 达到多少时，注意力计算量（$QK^\top$ 与 $PV$）将超过单层全部线性投影（QKV/O + MLP）的总计算量？
3. 在 $T = 131072$（128K 上下文）下，直接套用 $6ND$ 会低估全模型算力多少倍？

**解析**：
1. 单层权重参数量 $P_{\text{layer}} = 4d^2 + 3 d \left(\frac{8}{3}d\right) = 12d^2$：
   - 线性投影前向 FLOPs $= 2 B T P_{\text{layer}} = 24 B T d^2$；
   - 注意力计算前向 FLOPs（稠密计法，$QK^\top$ 与 $PV$ 各 $2BT^2d$）$= 4 B T^2 d$（若按因果掩码跳过上三角减半，则为 $2 B T^2 d$）。
2. 令两项相等：$4 B T^2 d = 24 B T d^2 \implies T = 6 d = 6 \times 4096 = \mathbf{24,576\text{ tokens}}$（若计入因果掩码减半，临界点为 $T = 12 d = 49,152\text{ tokens}$）。
3. 当 $T = 131,072$、$d = 4096$ 时，单层注意力与线性投影的算力比为 $\frac{4 T^2 d}{24 T d^2} = \frac{T}{6d} = \frac{131072}{24576} \approx \mathbf{5.33}$。此时总计算量达到 $6ND$ 估算值的 **$6.33\times$**（即便考虑因果掩码减半，也达到 $3.67\times$）。因此超长上下文训练必须显式计入 $O(T^2 d)$ 项。
{% enddetails %}

{% details 自测题 2：从 Roofline 推导推理 Batch Size 的硬件临界点（H100 vs B200） %}
**题目**：在自回归推理的 Decode 阶段，线性层 $Y = X W$ 的形状为 $(B, d) \times (d, 4d)$，其中 $d = 8192$，权重与激活均采用 BF16（2 字节/元素）。
1. 写出该算子在任意批大小 $B$ 下的精确算术强度表达式 $I(B)$；
2. 已知 H100 稠密 BF16 算力为 $989.5\text{ TFLOP/s}$、HBM3 带宽为 $3.35\text{ TB/s}$；若 B200 稠密 BF16 算力为 $2250\text{ TFLOP/s}$、HBM3e 带宽为 $8.0\text{ TB/s}$，分别求两代 GPU 上该算子进入 Compute-bound 所需的最小 Batch Size $B^*$。

**解析**：
1. 计算量 $F = 2 \cdot B \cdot d \cdot 4d = 8 B d^2$；访存字节数 $Q = 2(Bd + 4d^2 + 4Bd) = 2(5Bd + 4d^2)$。因此：
   $$I(B) = \frac{8 B d^2}{2(5 B d + 4 d^2)} = \frac{4 B d}{5 B + 4 d} = \frac{B}{1 + \frac{5B}{4d}}$$
2. 令 $I(B^*) = I_{\text{hw}}$，解出：
   $$B^* = \frac{I_{\text{hw}}}{1 - \frac{5 I_{\text{hw}}}{4 d}}$$
   - **H100**：$I_{\text{hw}} = \frac{989.5}{3.35} \approx 295.37\text{ FLOP/byte}$；代入 $d = 8192$，$\frac{5 I_{\text{hw}}}{4d} \approx 0.0451$，得 $B^*_{\text{H100}} \approx \mathbf{309}$；
   - **B200**：$I_{\text{hw}} = \frac{2250}{8.0} = 281.25\text{ FLOP/byte}$；代入 $d = 8192$，$\frac{5 I_{\text{hw}}}{4d} \approx 0.0429$，得 $B^*_{\text{B200}} \approx \mathbf{294}$。
   可见在 $B < 300$ 时，两代 GPU 的 Decode 阶段均处于 Memory-bound，增大并发批大小（Continuous Batching）几乎不增加单步延迟，直接线性提升总吞吐。
{% enddetails %}

{% details 自测题 3：70B 模型在 8×H100 与 32×H100 集群上的显存排障设计 %}
**题目**：设 70B 模型配置为 $L = 80, d = 8192$，采用标准生产级混合精度 AdamW（$16\text{ B/参数}$），全局批大小要求 $B_{\text{global}} = 1024$，序列长 $T = 4096$。
1. 为什么单节点 8×80GB H100（总 HBM = 640 GB）无论怎样调整 Batch Size 都无法运行？
2. 升级至 32 张 H100（全分片 FSDP/ZeRO-3 + TP 均摊静态显存），若每卡 Micro-batch $b = 4$ 且不开激活检查点（每层每 Token 激活保存因子按 $12d$ 个 BF16 元素计），是否 OOM？如何组合微批次、梯度累积与块级激活检查点将其稳定压入单卡 80 GB 内？

**解析**：
1. 静态显存 $70 \times 10^9 \times 16 = \mathbf{1120\text{ GB}} > 640\text{ GB}$，仅权重、梯度与优化器状态即远超单节点物理容量上限。
2. 32 卡均分静态显存后，单卡静态开销为 $\frac{1120}{32} = \mathbf{35\text{ GB}}$。预留约 $10\text{ GB}$ 给 CUDA 上下文、通信缓冲区与碎片后，激活预算约为 **$35\text{ GB}$**。
   - **不开检查点且 $b=4$**：
     $$\text{ActMem} \approx 80 \times 12 \times 4 \times 4096 \times 8192 \times 2\text{ bytes} \approx \mathbf{257.7\text{ GB/卡}} \gg 35\text{ GB}$$
     立即 OOM。
   - **可行修复方案**：
     1. 降低单卡微批次至 $b = 1$（激活显存先缩小 $4\times$）；
     2. 开启 **全层块级 Activation Checkpointing**：每层仅保留块入口输入 $2 \cdot 1 \cdot 4096 \cdot 8192 \approx 67.1\text{ MB}$，80 层边界共占 **$5.37\text{ GB}$**，加上当前反传层的局部重算峰值（约 $3.2\text{ GB}$），总激活显存压至 **$< 9\text{ GB}$**；
     3. 配置 **梯度累积**：32 卡 $\times (b=1)$ 每次前反向处理 32 条序列，因此设置累积步数 $K = \frac{1024}{32 \times 1} = \mathbf{32}$ 步。最终单卡峰值显存约 $35 + 9 + 10 = 54\text{ GB} < 80\text{ GB}$，稳定运行。
{% enddetails %}

{% details 自测题 4：三段典型 PyTorch 系统 Bug 诊断（Stride、BF16 舍入与异步计时） %}
**题目**：诊断以下三段代码隐藏的工程 Bug 并给出修复方案：

```python
# 片段 A：注意力头合并
# q 的形状为 (B, H, T, D_h)，由 (B, T, H*D_h) 经 view + transpose(1, 2) 得到
out = q.view(B, T, H * D_h)

# 片段 B：无 FP32 主权重的纯 BF16 更新
w = torch.ones(1024, 1024, dtype=torch.bfloat16, device="cuda")
grad = torch.full_like(w, 1e-3)
w -= 0.1 * grad

# 片段 C：GPU 算子微基准测试
t0 = timeit.default_timer()
y = x @ w
t1 = timeit.default_timer()
actual_tflops = (2 * B * D * K) / (t1 - t0) / 1e12
```

**解析**：
- **片段 A（非连续视图崩溃）**：`q` 经 `transpose(1, 2)` 后步长为 `(T*H*D_h, D_h, H*D_h, 1)`，物理内存不连续，直接 `.view(B, T, H * D_h)` 会触发 `RuntimeError`。修复：先还原轴序再连续化 `q.transpose(1, 2).contiguous().view(B, T, H * D_h)`（或使用 `rearrange(q, "b h t d -> b t (h d)")`，同时知悉底层会发生显存重排）。
- **片段 B（BF16 大数吃小数停滞）**：`0.1 * 1e-3 = 1e-4` 远小于 BF16 在 `1.0` 处的半间距 $2^{-8} \approx 3.91 \times 10^{-3}$，执行后 `w` 依然严格等于 `1.0`，参数彻底停止更新。修复：维护 FP32 主权重执行更新，再回写至 BF16 副本。
- **片段 C（异步队列虚假高吞吐）**：未调用 `torch.cuda.synchronize()`，`t1 - t0` 测到的只是 CPU 将核函数推入 CUDA Stream 的派发时间，算出的 `actual_tflops` 会虚假飙升至数万 TFLOP/s。修复：计时前先做预热（Warmup）并 `synchronize()`，在 `y = x @ w` 之后再次 `torch.cuda.synchronize()` 再读取 `t1`。
{% enddetails %}
