本精学版讲义从硬件微架构与线性代数第一性原理出发，对 Lecture 2 的核心内容进行定量拆解与工程扩展：完整推导 **Transformer 逐层前/反向 FLOPs（含 SwiGLU 三矩阵与注意力 $O(T^2 d)$ 项）**、**$6ND$ 法则证明**、**7B/70B 混合精度 AdamW 静态与激活显存账本**、**PyTorch `storage()`/`stride()` 零拷贝视图与核函数性能陷阱**，以及 **FP16/BF16/FP8 数值表示极限与梯度更新停滞机理**。

---

## 全局定位与学习地图

在 CS336 全栈知识体系中，Lecture 2 承上启下地连接了“离散 Token 序列（L01）”与“硬件算力/显存受限下的架构与内核设计（L03–L08）”：

- **上游输入**：L01 将文本压缩为 $(B, T)$ 的整数 Token ID 张量；
- **本讲核心**：建立“计算与存储定量账本”——任意模型在启动训练前，必须在纸面（或交互计算器）上精确核算出 **FLOPs 总量**、**算术强度（AI）落于 Roofline 哪一侧**、以及 **16 字节/参数静态显存 + 动态激活显存**是否超出集群 HBM 容量；
- **下游延伸**：L03/L04（GQA/MLA/MoE）本质上是通过架构修改优化 FLOPs 与 KV Cache 显存；L05/L06（GPU/Triton）通过算子融合提升低算术强度算子的 MFU；L07/L08（ZeRO/3D 并行）则负责将单卡放不下的 16B/参数账本切分到多机多卡集群中。

<div data-widget="cs336-accounting"></div>

---

## 第一性原理推导 1：数值格式与硬件溢出/舍入极限

深度学习硬件演进的核心主线之一，是在**不破坏梯度收敛稳定性的前提下，压缩每个元素的比特数以同时翻倍算力（Tensor Core 吞吐）与减半显存带宽占用**。

![FP32 单精度浮点数位宽分布](/assets/images/fp32.png)

![FP16 半精度浮点数位宽分布](/assets/images/fp16.png)

![BF16 脑浮点数位宽分布](/assets/images/bf16.png)

### 五代浮点格式的精确比特与动态范围对比

| 格式 | 位宽布局 `(S, E, M)` | 指数偏置 (Bias) | 最大有限值 ($\text{Max}$) | 最小正规数 ($\text{Min Normal}$) | 最小次正规数 ($\text{Min Subnormal}$) | 机器精度 ($\epsilon = 2^{-M}$) | 典型工程角色与失效模式 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FP32** | `(1, 8, 23)` | $127$ | $\approx 3.40 \times 10^{38}$ | $2^{-126} \approx 1.18 \times 10^{-38}$ | $2^{-149} \approx 1.40 \times 10^{-45}$ | $2^{-23} \approx 1.19 \times 10^{-7}$ | 主权重、AdamW $m/v$ 状态、Softmax/LayerNorm 规约累加器 |
| **FP16** | `(1, 5, 10)` | $15$ | $65504$ | $2^{-14} \approx 6.10 \times 10^{-5}$ | $2^{-24} \approx 5.96 \times 10^{-8}$ | $2^{-10} \approx 9.77 \times 10^{-4}$ | 仅 $10^{-8}$ 量级即下溢归零；超过 $65504$ 上溢为 `Inf`，必须配合 Dynamic Loss Scaling |
| **BF16** | `(1, 8, 7)` | $127$ | $\approx 3.39 \times 10^{38}$ | $2^{-126} \approx 1.18 \times 10^{-38}$ | $2^{-133} \approx 9.18 \times 10^{-41}$ | $2^{-7} \approx 7.81 \times 10^{-3}$ | 前/反向矩阵乘主力；**尾数仅 7 位导致小步长权重更新容易被舍入吞没** |
| **FP8 (E4M3)** | `(1, 4, 3)` | $7$ | $448$ | $2^{-6} = 0.015625$ | $2^{-9} \approx 1.95 \times 10^{-3}$ | $2^{-3} = 0.125$ | 无 `Inf` 编码（省出尾数全 1 表示最大数 $448$），仅保留 `NaN`；适用于前向激活与权重 |
| **FP8 (E5M2)** | `(1, 5, 2)` | $15$ | $57344$ | $2^{-14} \approx 6.10 \times 10^{-5}$ | $2^{-16} \approx 1.53 \times 10^{-5}$ | $2^{-2} = 0.25$ | 与 FP16 指数范围一致，专用于动态范围跨度更大的反向梯度 |
| **NVFP4** | `4-bit` + 块缩放 | 块级 Scale | 归一化集合 $[-6, 6]$ | $0.5$（未缩放） | — | — | 每 16 个连续元素共享一个 FP8 (E4M3) 块缩放因子（Micro-scaling），兼顾 4-bit 带宽与动态范围 |

### 为什么混合精度训练必须保留 FP32 主权重与优化器状态？

1. **大数吃小数（Swamping / Catastrophic Rounding）**：在 BF16 下，尾数仅有 $M = 7$ 位。若参数量级为 $w = 1.0$，下一个可表示的相邻浮点数为 $1 + 2^{-7} = 1.0078125$，半间距（Rounding Threshold）为 $2^{-8} \approx 3.91 \times 10^{-3}$。而在 AdamW 中，单步更新量 $\Delta w = -\eta \cdot \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon} \approx 10^{-4}$ 到 $10^{-3}$。如果直接以 BF16 存储并原地更新权重，$w + \Delta w$ 会直接**四舍五入回原值 $w$**，导致训练陷入事实上的停滞（Zero-update stagnation）。
2. **矩阵乘累加精度**：H100 Tensor Core 在执行 BF16 矩阵乘 $C = A \cdot B$ 时，虽然输入读取为 BF16，但内部点积累加器（FMA Accumulator）以 **FP32** 运行，防止长内积维度（如 $d = 4096$ 或 $8192$）累加时丢失低位贡献。
3. **非矩阵算子的数值敏感性**：`exp`、`softmax`、交叉熵 `log_sum_exp` 和 `RMSNorm`/`LayerNorm` 的方差计算对相对精度高度敏感，因此 PyTorch `autocast` 会自动将其回退到 FP32 执行。

<div class="callout" markdown="1">
**工程结论：为什么 Lecture 2 说“在孤立条件下 ReLU 不比 GeLU 快”？**

从硬件执行角度看，H100 BF16 的计算-访存拐点（Accelerator Intensity）高达 $\frac{989.5\text{ TFLOP/s}}{3.35\text{ TB/s}} \approx 295.37\text{ FLOP/byte}$。无论是 ReLU（$0.25\text{ FLOP/byte}$）还是近似 20 次运算的 GeLU（$5\text{ FLOP/byte}$），算术强度都远低于 $295.37$。两者执行时间几乎完全等于 **HBM 读写时间** $T_{\text{HBM}} = \frac{4N\text{ bytes}}{3.35\text{ TB/s}}$，算术单元（CUDA Core / SFU）处于 $98\%$ 以上的等待空闲状态。唯有通过 **Kernel Fusion（算子融合）** 将逐元素激活直接融合进前驱 GEMM 的写回 Epilogue 寄存器中，省去这一次 HBM 往返，才能真正消除这部分延迟（参见 Lecture 6）。
</div>

---

## 第一性原理推导 2：PyTorch 张量存储、步长与核函数性能陷阱

![CPU 内存与 GPU 显存分离架构示意](/assets/images/cpu-gpu.png)

在 PyTorch 底层，任何多维张量都由两部分组成：**物理存储区（`UntypedStorage`，一维连续字节块）**与**视图元数据（`size`、`stride`、`storage_offset`、`dtype`、`device`）**。

### 步长映射公式与零拷贝视图

对于形状为 $(d_0, d_1, \dots, d_{k-1})$、步长为 $(s_0, s_1, \dots, s_{k-1})$ 的张量，逻辑索引 $(i_0, i_1, \dots, i_{k-1})$ 对应的物理元素偏移量为：

$$\text{physical\_index} = \text{storage\_offset} + \sum_{j=0}^{k-1} i_j \cdot s_j$$

标准行优先（Row-major）连续张量的步长满足递归定义：$s_{k-1} = 1$，$s_j = s_{j+1} \cdot d_{j+1}$。

```text
示例：x = torch.arange(6).reshape(2, 3)      y = x.transpose(0, 1)
逻辑形状: (2, 3), stride = (3, 1)             逻辑形状: (3, 2), stride = (1, 3)
is_contiguous() == True                       is_contiguous() == False

物理存储 (同一块 HBM 连续内存，6 个元素零拷贝共享):
Offset:   [ 0 ]  [ 1 ]  [ 2 ]  [ 3 ]  [ 4 ]  [ 5 ]
Value:    | 0 |  | 1 |  | 2 |  | 3 |  | 4 |  | 5 |
          ▲      ▲      ▲      ▲      ▲      ▲
x[0,0..2]─┘──────┘──────┘      │      │      │
y[0,0] ───┘   y[0,1] ──────────┘  (y 沿第 1 维步长为 3，跨距读取!)
```

### `view()` vs `reshape()` 与 GPU/Triton 访存陷阱

1. **`view(*new_shape)` 的硬件契约**：要求原张量的各维度步长可以无搬运地重新合并或切分（满足跨维度的连续性条件）。若不满足（如对 `x.transpose(-2, -1)` 后的张量直接调用 `.view(-1)`），PyTorch 立即抛出 `RuntimeError`——**这在系统开发中反而是好事，因为它显式暴露了隐性数据搬运需求**。
2. **`reshape(*new_shape)` 的静默开销**：当步长不兼容时，`reshape()` 会在内部调用 `.contiguous()`，在 GPU HBM 上**额外分配一块同等大小的临时显存，并启动一个拷贝 Kernel 重排数据**。在训练循环热路径（Hot Path）中滥用 `reshape()` 会凭空引入内存峰值抖动与额外 HBM 带宽消耗。
3. **非连续张量传入自定义 CUDA / Triton 核函数的灾难**：
   - GPU 线程束（Warp，32 个线程）访问全局显存（HBM）时，硬件内存控制器以 **32 字节（Sector）/ 128 字节（Cache Line）** 为最小事务粒度进行**合并访存（Memory Coalescing）**；
   - 若直接假设传入张量连续（`stride[-1] == 1`）进行指针偏移计算，非连续张量会产生**静默计算错误（读错地址）**；
   - 即便像 Triton 那样显式传入 `stride_row, stride_col` 正确处理了非连续张量，当内层循环沿 `stride > 1` 的方向读取时，每个线程读取的地址相距甚远，**合并访存退化为最多 32 次独立内存事务**，有效 HBM 带宽暴跌至标称值的 $\frac{1}{16}\sim\frac{1}{32}$。

<div class="callout" markdown="1">
**`einops` 工程纪律**：`rearrange(x, "b s (h d) -> b h s d", h=H)` 等价于 `view` + `transpose`（**零拷贝视图操作**）；但当你随后再对合并后的维度执行 `rearrange(x, "b h s d -> b s (h d)")` 时，因为 `s` 与 `h` 之间发生了维序交换导致不连续，`einops` 会在底层执行一次 `.reshape()`（即触发 `.contiguous()` 显存重排）。在做显存峰值剖析时，务必把这类重排产生的临时张量计入激活峰值。
</div>

---

## 第一性原理推导 3：矩阵反向传播 $2\times$ 定理与 Transformer 逐层 FLOPs 账本

![计算核心与高带宽内存数据通路示意](/assets/images/compute-memory.png)

![深度网络前向与反向传播数据流示意](/assets/images/deep-network.png)

### 定理：任意线性层 $Y = X W$ 的反向传播恰好为前向的 2 倍

设 $X \in \mathbb{R}^{M \times K}$，$W \in \mathbb{R}^{K \times N}$，前向输出 $Y = X W \in \mathbb{R}^{M \times N}$，标量损失为 $\mathcal{L}$。

1. **前向传播（Forward Pass）**：
   每个输出元素 $Y_{i,j} = \sum_{k=1}^{K} X_{i,k} W_{k,j}$ 需要 $K$ 次乘法与 $K-1 \approx K$ 次加法，共 $M N$ 个元素，故：
   $$\text{FLOPs}_{\text{fwd}} = 2 M K N$$

2. **反向传播（Backward Pass）**：
   已知上游传入的激活梯度 $G_Y = \frac{\partial \mathcal{L}}{\partial Y} \in \mathbb{R}^{M \times N}$，根据矩阵微积分链式法则：
   - **输入梯度（Activation Gradient，用于继续向浅层反传）**：
     $$G_X = \frac{\partial \mathcal{L}}{\partial X} = G_Y W^\top \in \mathbb{R}^{M \times K}$$
     矩阵乘形状为 $(M \times N) \cdot (N \times K)$，计算量为 **$2 M N K$** FLOPs。
   - **权重梯度（Weight Gradient，用于优化器更新参数）**：
     $$G_W = \frac{\partial \mathcal{L}}{\partial W} = X^\top G_Y \in \mathbb{R}^{K \times N}$$
     矩阵乘形状为 $(K \times M) \cdot (M \times N)$，计算量为 **$2 K M N$** FLOPs。

   两者相加得：
   $$\text{FLOPs}_{\text{bwd}} = 2 M K N + 2 M K N = 4 M K N = 2 \times \text{FLOPs}_{\text{fwd}}$$
   $$\text{FLOPs}_{\text{total}} = \text{FLOPs}_{\text{fwd}} + \text{FLOPs}_{\text{bwd}} = 6 M K N$$

若该层参数量 $P = K N$，处理的总 Token/样本数为 $D = M$，则单层严格满足 $\text{FLOPs}_{\text{total}} = 6 D P$。

### 现代 Transformer（Pre-Norm + GQA + SwiGLU）逐层前向 FLOPs 精确拆解

设批大小 $B$、序列长度 $T$、隐藏维度 $d$、Query 头数 $h_q$、KV 头数 $h_{kv}$（标准 MHA 时 $h_{kv}=h_q$）、每头维度 $d_h = d / h_q$、SwiGLU 隐藏维度 $d_{ff}$（典型配置 $d_{ff} = \frac{8}{3} d$）、层数 $L$、词表大小 $V$。定义总 Token 数 $N_{\text{tok}} = B T$：

| 模块 / 算子 | 矩阵乘形状（单层 / 单次） | 参数量 $P$ | 前向 FLOPs（不含 $1\times$ 归约近似） | 占比直觉（$T=2048, d=4096$） |
| :--- | :--- | :--- | :--- | :--- |
| **Q 投影 (`Q-Proj`)** | $(BT, d) \times (d, h_q d_h)$ | $d^2$ | $2 B T d^2$ | 线性主项 |
| **K, V 投影 (`KV-Proj`)** | $2 \times (BT, d) \times (d, h_{kv} d_h)$ | $2 d (h_{kv} d_h)$ | $4 B T d (h_{kv} d_h)$ | GQA 下缩小为 $\frac{h_{kv}}{h_q}$ |
| **注意力分数 (`Attn Score` $QK^\top$)** | $B h_q$ 组 $(T, d_h) \times (d_h, T)$ | $0$ | $2 B T^2 d$ | 随 $T^2$ 增长（无权重参数） |
| **注意力加权 (`Attn Value` $PV$)** | $B h_q$ 组 $(T, T) \times (T, d_h)$ | $0$ | $2 B T^2 d$ | 随 $T^2$ 增长（无权重参数） |
| **输出投影 (`O-Proj`)** | $(BT, d) \times (d, d)$ | $d^2$ | $2 B T d^2$ | 线性主项 |
| **SwiGLU MLP（三矩阵）** | $W_{\text{gate}}, W_{\text{up}}: (BT, d)\times(d, d_{ff})$<br>$W_{\text{down}}: (BT, d_{ff})\times(d_{ff}, d)$ | $3 d d_{ff}$<br>($\approx 8 d^2$ 当 $d_{ff}=\frac{8}{3}d$) | $6 B T d d_{ff}$<br>($\approx 16 B T d^2$) | 占比最大（单层约 $65\%\sim 70\%$） |
| **LM Head（全模型一次）** | $(BT, d) \times (d, V)$ | $d V$ | $2 B T d V$ | 仅输出层执行一次 |

把所有带权重线性层加总：
- 单层权重参数量（MHA 情形）：$P_{\text{layer}} = 4 d^2 + 3 d d_{ff} \approx 12 d^2$（当 $d_{ff} = \frac{8}{3} d$）；
- 忽略极小开销的 RMSNorm/RoPE/Swish 逐元素运算后，全模型前向总 FLOPs 为：
  $$\text{FLOPs}_{\text{fwd}} = 2 (B T) N_{\text{non-emb}} + 2 (B T) (d V) + 4 L B T^2 d \approx 2 N D + 4 L B T^2 d$$
  其中 $N$ 为非嵌入总参数量（加 LM Head；注：Embedding 查表是索引寻址，FLOPs 为 0，但一般习惯仍将 $N$ 计作模型总参数量或非嵌入参数量 $N_{\text{non-emb}}$，在千亿/百亿大模型上词表占比很小）。
- **为什么标准反向算力系数是 6 而不是 7？（含激活值重计算时的修正）**：
  - 不使用 Activation Checkpointing 时，反向传播 $= 2 \times \text{前向}$，总算力 $\approx 6 N D + 8 L B T^2 d$（或记 FlashAttention 重算一次前向 Attention，使注意力项系数升至 $10$ 或 $12$）；
  - 若**启用全层 Activation Checkpointing**，反向时需重算 1 次前向（$+2 N D$），总计算量上升至约 **$8 N D$**（即约增加 $33\%$ 的算力开销）。

---

## 第一性原理推导 4：混合精度 AdamW 16B/参数与激活显存完整账本

```text
================================================================================
   混合精度 AdamW（Mixed Precision）单参数 16 Bytes 静态显存布局与更新流
================================================================================
[模型状态 16 Bytes / 参数]
  ├── BF16 Weights (前/反向计算副本):  2 Bytes  ──► 前向GEMM / 反向dX
  ├── BF16 Gradients (反向输出):      2 Bytes  ──► 梯度累积 / 通信规约 (AllReduce)
  ├── FP32 Master Weights (主权重):   4 Bytes  ──► 防止 BF16 小步长更新被舍入吞没
  ├── FP32 Momentum (一阶矩 m):       4 Bytes  ──► m_t = β1 m_{t-1} + (1-β1) g_t
  └── FP32 Variance (二阶矩 v):       4 Bytes  ──► v_t = β2 v_{t-1} + (1-β2) g_t^2
                                                    ▲
  更新流: FP32 g_t ──► 更新 m_t, v_t ──► 更新 FP32 Master ──► 截断回写 BF16 Weights
================================================================================
```

> **口径说明**：`lecture_02.py` 开头的问题 2 中采用了极简“无 FP32 主权重副本”心算口径：$2\text{ (BF16 权重)} + 2\text{ (BF16 梯度)} + 8\text{ (FP32 } m,v\text{)} = 12\text{ 字节/参数}$（据此算出 8×80GB H100 上界为 $53.3\text{B}$）；而在生产级混合精度训练框架（如 Megatron-LM、DeepSpeed、PyTorch FSDP）中，为避免小学习率更新失真，普遍保留 **4 字节 FP32 主权重副本**，即 **16 字节/参数**（与交互账本组件 `cs336-accounting` 采用一致标准）。

### 7B 与 70B 模型静态 + 动态显存定量账本

以 **7B**（$L=32, d=4096, h_q=32, d_{ff}=11008$）和 **70B**（$L=80, d=8192, h_q=64, d_{ff}=28672$）模型为例（设 Micro-batch $b=1$，序列长 $T=4096$，采用 FlashAttention 避免物化 $T\times T$ 注意力矩阵）：

| 显存组成部分 | 7B 模型（$N \approx 7\times 10^9$） | 70B 模型（$N \approx 70\times 10^9$） | 缩放规律与消除手段 |
| :--- | :--- | :--- | :--- |
| **BF16 权重** ($2N$) | $14\text{ GB}$ | $140\text{ GB}$ | Tensor / Pipeline / FSDP (ZeRO-3) 切分 |
| **BF16 梯度** ($2N$) | $14\text{ GB}$ | $140\text{ GB}$ | ZeRO-2 / ZeRO-3 切分 |
| **FP32 优化器状态 + 主权重** ($12N$) | $84\text{ GB}$ | $840\text{ GB}$ | **占静态显存 75%！** ZeRO-1 即可跨数据并行卡均分 |
| **静态显存小计 ($16N$)** | **$112\text{ GB}$** | **$1120\text{ GB}$** | 8×80GB H100 (640GB) 即使不计激活也放不下 70B |
| **单层保存激活（无重计算，BF16）** | 每层需保存 $Q,K,V,O$ 输入、Norm 输入、MLP 中间态等约 $10\sim 14 \times (2 b T d)$ 字节 $\approx 0.38\text{ GB/层}$<br>32 层合计 **$\approx 12\text{ GB}$（$b=1$）**<br>若 $b=8$ 则暴涨至 **$\approx 96\text{ GB}$** | 80 层在 $b=1, T=4096$ 下可达 **$60+\text{ GB}$**<br>若 $b=8$ 则高达 **$480+\text{ GB}$** | 随 $b \cdot T \cdot L$ 线性膨胀：<br>1. 梯度累积压缩 $b \to b_{\text{micro}}$<br>2. Activation Checkpointing 将 $O(L) \to O(\sqrt{L})$ 或每块仅保留边界输入 ($2 b T d$ 字节/层，仅 $\approx 2\sim 5\text{ GB}$) |

### 激活值检查点（Activation Checkpointing）的复杂度权衡

设网络共有 $L$ 个残差块，每块内部中间激活总量为 $M_{\text{block}}$，块边界输出激活量为 $M_{\text{boundary}}$（远小于 $M_{\text{block}}$）：

- **策略 A（全保留，Default）**：显存 $= L \cdot M_{\text{block}}$（$O(L)$），重计算开销 $= 0$；
- **策略 B（全丢弃，不设点）**：显存 $= O(1)$，但反向传播每算第 $i$ 层都要从第 $1$ 层重算到第 $i$ 层，总计算量 $= \sum_{i=1}^L i = O(L^2)$，彻底不可行；
- **策略 C（块级检查点，PyTorch 常用）**：仅保留每层块入口的 `x`（$L \cdot M_{\text{boundary}}$），块内激活全部丢弃并在反向时重算。额外计算量严格不超过 **1 次额外前向**（总训练算力从 $6ND$ 升至 $\approx 8ND$，增幅 $\sim 33\%$），而块内膨胀 $5\sim 10\times$ 的中间激活（如 SwiGLU 的 $d_{ff}$ 激活与 Attention 中间态）全部释放；
- **策略 D（$\sqrt{L}$ 分段检查点，超深网络理论最优）**：每 $k = \sqrt{L}$ 层设一个检查点，则全网仅需保留 $\sqrt{L}$ 个边界状态 + 当前段内 $\sqrt{L}$ 层的局部激活，激活显存严格降为 **$O(\sqrt{L})$**，同时额外重计算仅为 1 次前向（**$O(L)$**）。

---

## 深度自测与工作推导题

{% details 自测题 1：Transformer 长上下文下 Attention 二次项何时会打破 6ND 近似？ %}
**问题**：考虑一个 $L = 32, d = 4096, d_{ff} = \frac{8}{3} d$ 的标准 MHA Transformer 模型（忽略词表与偏置项）。
1. 推导单层（含 MHA 与 SwiGLU MLP）的前向 FLOPs 表达式中，$O(B T d^2)$ 线性项与 $O(B T^2 d)$ 注意力二次项的精确系数；
2. 当序列长度 $T$ 达到多少时，注意力计算量（$QK^\top$ 与 $PV$）将超过单层所有线性投影（QKV/O + MLP）的总计算量？
3. 在 $T = 131072$（128K 上下文）时，直接套用 $6 N D$ 估算全模型算力会低估多少倍？

**完整解析**：
1. 单层参数量 $P_{\text{layer}} = 4 d^2 + 3 d (\frac{8}{3} d) = 12 d^2$。
   - 线性投影前向 FLOPs $= 2 B T P_{\text{layer}} = 24 B T d^2$；
   - 注意力计算前向 FLOPs（$QK^\top$ 与 $PV$）$= 2 B T^2 d + 2 B T^2 d = 4 B T^2 d$（注：若考虑因果掩码下三角跳过一半，FlashAttention 有效 FLOPs 为 $2 B T^2 d$，但常规算力账本按完整稠密 $4 B T^2 d$ 或 $2 B T^2 d$ 计；此处按完整稠密 $4 B T^2 d$ 计）。
2. 令两项相等：$4 B T^2 d = 24 B T d^2 \implies T = 6 d$。
   代入 $d = 4096$，得临界上下文长度 **$T = 6 \times 4096 = 24,576$ tokens**（若因果掩码减半记为 $2 B T^2 d$，则临界点为 $T = 12 d = 49,152$）。
3. 当 $T = 131,072$、$d = 4096$ 时，单层注意力/线性算力比为 $\frac{4 T^2 d}{24 T d^2} = \frac{T}{6 d} = \frac{131072}{24576} \approx 5.33$ 倍！也就是说，注意力计算量已经是 MLP + 投影层的 $5.33$ 倍，总计算量是 $6 N D$ 估算值的 **$6.33\times$**。因此超长上下文训练必须同时计入 $O(T^2 d)$ 项，否则会严重低估集群训练时间。
{% enddetails %}

{% details 自测题 2：70B 模型训练显存排查与优化方案设计 %}
**问题**：假设你手头有 **1 个 8×H100 (80GB) 节点**（总 HBM = 640 GB）以及 **4 个 8×H100 节点**（总卡数 32 张，总 HBM = 2560 GB）。
1. 为什么用标准混合精度 AdamW（16 字节/参数）训练 70B 模型时，1 个 8 卡节点绝对无法运行？
2. 在 32 卡集群上（$32 \times 80\text{ GB} = 2560\text{ GB}$），若全局 Batch Size 要求为 $B_{\text{global}} = 1024$、序列长 $T = 4096$，且使用每卡 Micro-batch $b = 4$，请计算若**不开启**激活检查点，单卡激活显存大约需要多少（假设每层每 Token 激活保存因子按 $12 d$ 个 BF16 元素估算）？是否会 OOM？如何同时配置梯度累积与激活检查点将其压入单卡 80 GB 显存内？

**完整解析**：
1. 70B 模型静态显存需求为 $70 \times 10^9 \times 16\text{ bytes} = 1120\text{ GB}$，已经远超单节点 $640\text{ GB}$ 的物理显存总量（即便激活显存为 0 且零碎片也无法容纳）。
2. 在 32 卡上使用全切分（如 FSDP / ZeRO-3 + TP）均匀分摊静态显存后，单卡静态显存约为：
   $$\frac{1120\text{ GB}}{32} = 35\text{ GB/卡}$$
   保留约 $10\text{ GB}$ 给 CUDA 上下文、NCCL 通信缓冲区与显存碎片后，单卡留给激活值的安全预算仅剩约 **$35\text{ GB}$**。
   若不开启激活检查点且单卡 Micro-batch $b = 4, T = 4096, L = 80, d = 8192$（假设仅单卡独立处理局部 Micro-batch，未做序列并行切分）：
   $$\text{ActMem} \approx L \times (12 \cdot b \cdot T \cdot d) \times 2\text{ bytes} = 80 \times 12 \times 4 \times 4096 \times 8192 \times 2\text{ bytes} \approx 257.7\text{ GB/卡}$$
   显然远超单卡剩余的 $35\text{ GB}$，立即触发 OOM！
   **修复方案**：
   - 将单卡 Micro-batch 降至 $b = 1$（激活显存缩减为 $1/4$，即 $\approx 64.4\text{ GB}$）；
   - 开启**全层 Block-level Activation Checkpointing**，每层仅保留输入隐状态（$2 \cdot b \cdot T \cdot d = 2 \times 1 \times 4096 \times 8192 = 67.1\text{ MB/层}$），80 层检查点共需 $80 \times 67.1\text{ MB} \approx 5.37\text{ GB}$，加上单个当前层重算峰值 $\sim 3.2\text{ GB}$，总激活显存压至 **$< 10\text{ GB}$**；
   - 通过 **Gradient Accumulation** 补齐全局 Batch：32 卡 $\times b=1$ 每次前反向处理 32 条序列，因此设置梯度累积步数 $\text{grad\_accum\_steps} = \frac{1024}{32 \times 1} = 32$ 步更新一次权重。单卡峰值显存 $35 + 10 = 45\text{ GB} < 80\text{ GB}$，稳定运行！
{% enddetails %}

{% details 自测题 3：张量步长陷阱与 BF16 梯度更新停滞诊断 %}
**问题**：观察以下两段工程代码，分别指出它们在硬件层面隐藏的 Bug 或性能陷阱，并给出修复方法：

```python
# 片段 A：注意力头合并
# q 的形状为 (B, H, T, D_h)，由 (B, T, H*D_h) 经 view + transpose(1, 2) 得到
out = q.view(B, T, H * D_h)

# 片段 B：纯 BF16 参数更新（无 FP32 主权重）
w = torch.ones(1024, 1024, dtype=torch.bfloat16, device="cuda")
grad = torch.full_like(w, 1e-3)
lr = 0.1
w -= lr * grad
```

**完整解析**：
- **片段 A**：`q` 经过 `transpose(1, 2)` 后，虽然逻辑形状为 `(B, H, T, D_h)`，但其步长为 `(T*H*D_h, D_h, H*D_h, 1)`，其中第 1 维 (`H`) 与第 2 维 (`T`) 在物理内存中已不再连续（`q.is_contiguous() == False`）。直接调用 `.view(B, T, H * D_h)` 会**立即抛出 `RuntimeError: view size is not compatible with input tensor's size and stride`**！
  **修复**：若只是在语义上将 `H` 和 `D_h` 合并回最后一维，必须先恢复 `(B, T, H, D_h)` 顺序再合并：`q.transpose(1, 2).contiguous().view(B, T, H * D_h)`（或使用 `rearrange(q, "b h t d -> b t (h d)")`，但要明确意识到该操作在底层会触发一次 `.contiguous()` 显存分配与重排拷贝）。
- **片段 B**：`w = 1.0`（BF16），更新步长 `lr * grad = 0.1 * 1e-3 = 1e-4`。由于 BF16 仅有 7 位尾数，在 $[1.0, 2.0)$ 区间内相邻两个可表示浮点数的间隔（ULP）为 $2^{-7} = 7.8125 \times 10^{-3}$，半间距为 $3.90625 \times 10^{-3}$。待减去的更新量 $10^{-4}$ 远小于半间距，导致 **`1.0 - 1e-4` 在 BF16 舍入后依然精确等于 `1.0`**，权重完全停止更新！
  **修复**：维护一份 **FP32 主权重副本**（`w_fp32`）用于优化器更新，随后再强转为 BF16（`w_bf16.copy_(w_fp32)`）供下一轮前/反向矩阵乘使用。
{% enddetails %}
