---
title: "L3–L4：Transformer 架构演进、注意力变体与 MoE"
---

本模块对应 Stanford CS336 (Spring 2026) 的 **Lecture 3（语言模型架构与超参数）** 与 **Lecture 4（注意力替代方案与混合专家模型 MoE）**，由 Tatsunori Hashimoto 主讲。核心主题是：**从 2017 年原始 Transformer 出发，剖析当代大语言模型（Llama 3/4、Qwen 2.5/3/3.5、Gemma 2/3/4、DeepSeek-V2/V3、OLMo 2/3、Mistral、Nemotron 3 等）在网络结构、超参数规律、数值稳定性、长上下文注意力替代机制以及稀疏混合专家（MoE）上的工程共识与前沿演进。**

正如 Lecture 3 开篇所强调的工程原则：学习架构设计最好的方式是亲手训练，其次是系统性地从已公开模型的实证规律与消融实验中归纳共性。

---

## 一、从原始 Transformer 到现代大语言模型（Lecture 3）

### 1.1 架构演进总览：从 Vaswani et al. (2017) 到现代 Pre-Norm 骨干

2017 年的原始 Transformer 采用编码器-解码器结构，其核心组件选择为：**Post-Norm + 标准 LayerNorm、ReLU 两层前馈网络（$d_{\text{ff}} = 4 d_{\text{model}}$）、带偏置项的线性层、以及固定正弦/余弦加性位置编码（Sinusoidal Positional Encoding）**。

而在 2023–2026 年的绝大多数开源与闭源大语言模型（即以 LLaMA 范式为代表、并结合最新稳定性改进的现代解码器架构）中，默认配置已演变为：

1. **非残差归一化（Non-residual Norm）**：以 **Pre-Norm** 为绝对主流，部分 2024–2026 新模型（Grok、Gemma 2/3/4、OLMo 2/3）引入了残差流外部的双重归一化（Peri-Norm / Sandwich Norm）或非残差 Post-Norm。
2. **RMSNorm 替代 LayerNorm**：移除均值中心化与偏置项，降低显存读写开销。
3. **移除线性层与归一化层的偏置项（Bias）**：减少参数搬运并改善大规模训练稳定性。
4. **门控前馈网络（SwiGLU / GeGLU）替代 ReLU / GeLU**：并将隐藏维按 $\frac{2}{3}$ 缩放至 $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$ 以匹配参数量与计算量。
5. **旋转位置编码（RoPE）替代加性绝对/正弦位置编码**：在每一层的注意力计算前直接作用于 $Q$ 和 $K$，保证内积仅依赖相对位置 $i - j$。
6. **注意力与稳定性扩展**：GQA / MLA 压缩 KV Cache、QK-Norm / Z-loss / Logit Soft-capping 抑制 Softmax 数值爆炸，以及局部滑动窗口（SWA）或线性状态空间（SSM / DeltaNet）与全注意力的交替混合（Hybrid Attention）。

![现代 Pre-Norm Transformer 解码器整体结构与单个 Block 的张量数据流](/assets/images/transformer-architecture.png)

| 组件 | 原始 Transformer (2017) | 现代主流 LLM（Llama 3 / Qwen 3 / DeepSeek-V3 / OLMo 2–3 / Gemma 3–4） |
| :--- | :--- | :--- |
| 归一化位置 | Post-Norm（位于残差相加之后） | Pre-Norm（残差主干无阻碍）；Gemma 2/3/4、Grok 用 Double/Peri-Norm；OLMo 2/3 用非残差 Post-Norm |
| 归一化类型 | LayerNorm（含均值平移与 bias） | RMSNorm（仅均方根缩放，无 bias） |
| 线性层偏置 | 保留 bias | 绝大多数移除 bias（部分模型仅在 QKV 投影保留 bias，如 Qwen 系列早期版本） |
| 激活函数与 FFN | $\text{ReLU}(xW_1 + b_1)W_2 + b_2$，$d_{\text{ff}} = 4 d_{\text{model}}$ | SwiGLU / GeGLU，$d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$（极少数如 Nemotron 340B 用 Squared ReLU） |
| 位置编码 | 加性正弦/余弦编码 | RoPE（作用于每层 $Q, K$）；长上下文混合层常用局部 RoPE + 全局 NoPE |
| 注意力机制 | 标准 MHA | GQA / MLA，结合 SWA 或线性/SSM 混合层 |
| 稳定性机制 | Warmup + Dropout (0.1) | QK-Norm、Output Z-loss、Logit Soft-capping、Dropout=0 + Weight Decay (0.1) |

---

### 1.2 归一化位置：Pre-Norm、Post-Norm 与 Peri-Norm

#### Post-Norm vs Pre-Norm 的梯度动力学

设第 $\ell$ 层子模块（Self-Attention 或 FFN）的映射为 $\mathcal{F}_\ell(\cdot)$，则两种拓扑结构的残差更新分别为：

$$
\text{Post-Norm: } x_{\ell+1} = \operatorname{Norm}\!\left(x_\ell + \mathcal{F}_\ell(x_\ell)\right)
$$

$$
\text{Pre-Norm: } x_{\ell+1} = x_\ell + \mathcal{F}_\ell\!\left(\operatorname{Norm}(x_\ell)\right)
$$

几乎所有现代大语言模型都采用 Pre-Norm（一个著名的历史例外是 OPT-350M 使用了 Post-Norm，而 BERT 时代则普遍采用 Post-Norm）。两篇关键论文揭示了背后的优化动力学差异：

- **梯度衰减与尺度失衡（Xiong et al., 2020）**：在 Post-Norm 中，残差连接被包裹在 LayerNorm 内部，反向传播时每经过一层都要乘以 LayerNorm 的雅可比矩阵，导致靠近输出层的梯度期望范数远大于底层，如果不配合精细的 Learning Rate Warmup，训练极易在初始阶段发散。
- **梯度尖峰（Salazar & Nguyen, 2019）**：Post-Norm 在深层网络中容易在训练初期出现剧烈的梯度尖峰（Gradient Spikes）；而 Pre-Norm 保留了一条从底层直通顶层的**洁净恒等残差通路（Clean Residual Stream）**，梯度可以直接无衰减地回传至所有层。

Xiong et al. (2020) 最初强调 Pre-Norm 的优势在于可以去掉 Warmup，但在今日千亿参数规模的训练中，Pre-Norm 的真正价值在于**训练高度稳定且允许使用更大的学习率**。

#### 新趋势：Double Norm（Peri-Norm）与非残差 Post-Norm

既然 Post-Norm 的核心弊端是把归一化插进了残差主干，那么自然衍生出一种折中结构：**保持残差主干绝对干净，同时在子模块输出端（残差相加之前）再施加一次归一化**：

- **Double Norm / Peri-Norm**（Grok、Gemma 2/3/4）：子模块输入前与输出后各做一次 RMSNorm，再加回残差流：

$$
x_{\ell+1} = x_\ell + \operatorname{Norm}_{\text{post}}\!\Big(\mathcal{F}_\ell\!\big(\operatorname{Norm}_{\text{pre}}(x_\ell)\big)\Big)
$$

- **非残差 Post-Norm**（OLMo 2 / OLMo 3）：仅在子模块输出并入残差流之前做 RMSNorm（即保留干净残差通路，但对每个子层输出幅值进行严格约束），从而防止深层 Pre-Norm 常见的残差流激活范数随层数指数增长的问题。

---

### 1.3 LayerNorm vs RMSNorm：为什么 FLOPs 不等于运行时间？

对于隐藏向量 $x \in \mathbb{R}^{d_{\text{model}}}$，标准 **LayerNorm** 需要计算均值 $\mu$ 与方差 $\sigma^2$，并引入缩放参数 $\gamma$ 和偏置 $\beta$：

$$
\operatorname{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} \odot \gamma + \beta, \quad \mu = \frac{1}{d_{\text{model}}}\sum_{i=1}^{d_{\text{model}}} x_i, \quad \sigma^2 = \frac{1}{d_{\text{model}}}\sum_{i=1}^{d_{\text{model}}} (x_i - \mu)^2
$$

**RMSNorm**（Zhang & Sennrich, 2019）直接省略均值中心化与偏置项 $\beta$，仅以均方根（Root Mean Square）进行缩放：

$$
\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d_{\text{model}}}\sum_{i=1}^{d_{\text{model}}} x_i^2 + \varepsilon}} \odot \gamma = \frac{x}{\operatorname{RMS}(x)} \odot \gamma
$$

早期模型（GPT-1/2/3、OPT、GPT-J、BLOOM）采用 LayerNorm，而现代主力模型（LLaMA 家族、PaLM、Chinchilla、T5、Qwen、DeepSeek、Gemma）已全面转向 RMSNorm。

#### 关键系统洞见：FLOPs $\neq$ Wall-Clock Runtime

直觉上有人会质疑：在 Transformer 中，矩阵乘法（GEMM）占据了超过 99% 的 FLOPs，LayerNorm 本身的浮点运算占比微乎其微，那为什么省去一次减均值就能带来明显的实际加速？

Lecture 3 引用了 **Ivanov et al. (2023)** 的性能剖析数据来澄清这一核心系统规律：

- 矩阵乘法虽然计算量巨大（例如某层测试中高达 **43 GFLOPs**），但其**算术强度（Arithmetic Intensity，FLOPs / Byte）高达 ~153**，能充分打满 GPU Tensor Core，属于**计算受限（Compute-bound）**操作。
- 归一化（LayerNorm / RMSNorm）与逐元素激活等算子的算术强度极低（接近 1–2 FLOPs/Byte），属于严重的**访存受限（Memory-bound）**操作——它们虽然只占不到 0.2% 的 FLOPs，却可能消耗超过 20%–25% 的实际墙钟时间（Wall-clock time）。
- **RMSNorm** 省去了均值归约与偏置参数 $\beta$ 的读写，减少了 HBM 到片上 SRAM 的数据搬运轮次与归约同步开销；同时 **Narang et al. (2020)** 的大规模消融表明，RMSNorm 不仅带来了约 7%–10% 的端到端速度提升，在下游任务困惑度与准确率上甚至持平或略优于 LayerNorm。

同样基于“减少低算术强度的数据搬运 + 提升优化稳定性”的逻辑，绝大多数现代 Transformer 也**去掉了线性层与归一化层中的所有偏置项（Bias）**。

#### PyTorch 参考实现（遵循 CS336 Assignment 1 数值规范）

在 BF16/FP16 混合精度训练中，对 $x^2$ 求和极易发生数值溢出或精度下溢，因此在计算 RMS 时**必须先将输入张量升精度至 `torch.float32`**，完成归一化后再转回原始 `dtype`：

```python
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(
            torch.ones(d_model, device=device, dtype=dtype)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., d_model)
        in_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        # 计算沿最后一维的均方根倒数
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = x_fp32 * inv_rms * self.weight.to(torch.float32)
        return out.to(in_dtype)
```

---

### 1.4 激活函数与门控前馈网络（ReLU / GeLU → SwiGLU / GeGLU）

无偏置标准两层前馈网络（FFN）的形式为 $\operatorname{FFN}(x) = \sigma(x W_1) W_2$，常见非门控激活包括：

- **ReLU**：$\max(0, x)$（原始 Transformer、T5、Gopher、Chinchilla、OPT）。
- **GeLU**：$x \Phi(x)$，其中 $\Phi(x)$ 为标准正态分布累积分布函数（GPT-1/2/3、GPT-J、GPT-NeoX、BLOOM）。
- **Squared ReLU**：$\max(0, x)^2$（少数现代模型如 Nemotron-340B 采用，以提升稀疏性与算子吞吐）。

#### 门控线性单元（GLU 家族）

Dauphin et al. (2017) 提出门控线性单元，Shazeer (2020) 将其引入 Transformer FFN：在第一层线性变换旁增加一条并行的线性门控支路 $x W_3$，进行逐元素哈达玛积（$\odot$）：

$$
\operatorname{FFN}_{\text{ReGLU}}(x) = \big(\max(0, x W_1) \odot (x W_3)\big) W_2
$$

$$
\operatorname{FFN}_{\text{GeGLU}}(x) = \big(\operatorname{GELU}(x W_1) \odot (x W_3)\big) W_2
$$

$$
\operatorname{FFN}_{\text{SwiGLU}}(x) = \big(\operatorname{SiLU}(x W_1) \odot (x W_3)\big) W_2, \quad \operatorname{SiLU}(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}
$$

- **GeGLU 代表模型**：T5 v1.1、mT5、LaMDA、Phi-3、Gemma 2 / Gemma 3 / Gemma 4。
- **SwiGLU 代表模型**：LLaMA 1/2/3、PaLM、Mistral、OLMo、Qwen、DeepSeek 等绝大多数 2023 年后的模型。

由于引入了第三个权重矩阵 $W_3$，为了与标准 FFN（$2$ 个矩阵、隐藏维 $4 d_{\text{model}}$，总参数量 $8 d_{\text{model}}^2$）保持相同参数量与计算量，GLU 变体将隐藏维度按 $\frac{2}{3}$ 缩小至：

$$
d_{\text{ff}}^{\text{GLU}} = \frac{2}{3} \times 4 d_{\text{model}} = \frac{8}{3} d_{\text{model}}
$$

在工程实现中，通常将 $\frac{8}{3} d_{\text{model}}$ 向上取整至 **64、128 或 256 的倍数**，以对齐 GPU Tensor Core 的矩阵分块尺寸。Shazeer (2020) 与 Narang et al. (2020) 的控制变量实验一致证明，在同等计算与参数预算下，SwiGLU 与 GeGLU 持续优于 ReLU 与 GeLU。Shazeer (2020) 在论文结论中留下了广为流传的一句调侃：

![Shazeer (2020) GLU 论文结论原句：作者坦言并未给出理论解释，将其成功归因于“神之仁慈”](/assets/images/divine-benevolence.png)

#### PyTorch SwiGLU 参考实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, multiple_of: int = 64):
        super().__init__()
        if d_ff is None:
            raw_ff = int(8 * d_model / 3)
            # 对齐到 multiple_of 的倍数，保证 Tensor Core 高效执行
            d_ff = ((raw_ff + multiple_of - 1) // multiple_of) * multiple_of
        self.w1 = nn.Linear(d_model, d_ff, bias=False)  # 门控激活支路
        self.w3 = nn.Linear(d_model, d_ff, bias=False)  # 线性值支路
        self.w2 = nn.Linear(d_ff, d_model, bias=False)  # 下投影

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 工程优化中常将 w1 与 w3 合并为单次 GEMM (d_model -> 2*d_ff) 再 chunk
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
```

---

### 1.5 串行块 vs 并行块（Serial vs Parallel Transformer Blocks）

标准 Transformer 块是**串行（Serial）**的，先执行 Attention 再执行 MLP：

$$
y = x + \operatorname{MLP}\!\big(\operatorname{Norm}(x + \operatorname{Attn}(\operatorname{Norm}(x)))\big)
$$

GPT-J、PaLM、GPT-NeoX 以及近期的 Cohere Command A、Falcon 2 11B、Command R+ 采用了**并行块（Parallel Layer）**设计，让 Attention 与 MLP 共享同一个输入归一化，并并行计算：

$$
y = x + \operatorname{Attn}(\operatorname{Norm}(x)) + \operatorname{MLP}(\operatorname{Norm}(x))
$$

并行块的优势在于：
1. 每层只需执行一次 LayerNorm / RMSNorm；
2. 可以将 Attention 的 $W_Q, W_K, W_V$ 与 MLP 的 $W_1, W_3$ 融合为一个更大的输入矩阵乘法，在张量并行（TP）下将每层所需的 `AllReduce` 次数从 2 次减半为 1 次（PaLM 报告在 62B 规模上提速约 15%）。

不过从 2024–2026 年的整体趋势看，串行块在同等参数下的表达深度与微幅困惑度优势使其依然占据绝对主流，并行块主要作为特定系统的吞吐优化选项存在。

---

### 1.6 位置编码演进与旋转位置编码（RoPE）

#### 为什么早期位置编码无法同时满足“内积性”与“纯相对位置性”？

在自注意力中，我们希望存在某种位置编码函数 $f(x, m)$，使得位置 $m$ 的查询向量与位置 $n$ 的键向量的点积**仅依赖于语义向量本身和相对距离 $m - n$**：

$$
\langle f(q, m), f(k, n) \rangle = g(q, k, m - n)
$$

回顾三类历史方案的局限：
- **加性正弦/余弦编码（Original Transformer）**：$\text{Embed}(x, m) = v_x + PE_m$。展开点积 $\langle v_x + PE_m, v_y + PE_n \rangle$ 会产生 $\langle PE_m, v_y \rangle$ 与 $\langle v_x, PE_n \rangle$ 等交叉项，破坏了严格的相对位置不变性。
- **可学习绝对位置编码（GPT-1/2/3、OPT）**：$\text{Embed}(x, m) = v_x + u_m$，不仅破坏平移不变性，还天然无法外推至超过最大训练长度的位置。
- **相对位置偏置（T5、Gopher、Chinchilla）**：直接在注意力打分矩阵上叠加相对距离标量偏置 $q_m^\top k_n + b_{m-n}$，这破坏了纯内积结构（无法直接融合进标准 FlashAttention 的 $QK^\top$ 几何结构，且增加显存读写）。

#### RoPE 的核心几何构造（Su et al., 2021）

内积天然具有**旋转不变性**：若对两个向量同时施加相同的旋转，其夹角与内积不变；若对 $q$ 旋转 $m\theta$、对 $k$ 旋转 $n\theta$，则两者内积仅取决于相对旋转角 $(n - m)\theta$。

RoPE 将头维度 $d_k$（偶数）两两配对为 $d_k / 2$ 个二维子平面（等价于 $d_k / 2$ 维复向量），对第 $j \in \{0, 1, \dots, d_k/2 - 1\}$ 个平面赋予几何级数频率：

$$
\theta_j = \Theta^{-2j / d_k} \quad (\text{经典基频 } \Theta = 10{,}000\text{，长上下文模型如 Llama 3 提升至 } 500{,}000 \sim 1{,}000{,}000)
$$

位置 $m$ 处的分块对角旋转矩阵 $R_{\Theta, m} \in \mathbb{R}^{d_k \times d_k}$ 由 $d_k / 2$ 个 $2 \times 2$ 二维旋转块构成：

$$
R_{\Theta, m}^{(j)} = \begin{pmatrix} \cos(m\theta_j) & -\sin(m\theta_j) \\ \sin(m\theta_j) & \cos(m\theta_j) \end{pmatrix}
$$

由于 $R_{\Theta, m}$ 是正交矩阵且满足加法群性质 $R_{\Theta, m}^\top R_{\Theta, n} = R_{\Theta, n - m}$，因此旋转后的注意力内积严格满足：

$$
(R_{\Theta, m} q)^\top (R_{\Theta, n} k) = q^\top R_{\Theta, m}^\top R_{\Theta, n} k = q^\top R_{\Theta, n - m} k
$$

**关键实现细节**：
- RoPE 是**乘性**而非加性编码，没有任何交叉项，也不引入任何可学习参数；
- 必须在**每一层的注意力计算中、仅对 $Q$ 和 $K$ 施加**（不对 $V$ 施加，也不在输入 Embedding 层施加），且所有层、所有头可共享同一份预计算的 `cos` / `sin` 缓冲表；
- **Partial RoPE / NoPE 变体**：部分最新模型（如 Gemma 4、Cohere Command A、Llama 4）只在部分维度应用 RoPE，或在全局注意力层采用 **NoPE（No Positional Encoding）** 以增强超长上下文的检索外推能力。

#### PyTorch RoPE 参考实现（无需显式构造 $d_k \times d_k$ 稀疏矩阵）

利用旋转矩阵的稀疏结构，对向量 $x = (x_0, x_1, x_2, x_3, \dots)$ 执行旋转等价于：

$$
R_{\Theta, m} x = x \odot \cos(m\theta) + \operatorname{rotate\_half\_pair}(x) \odot \sin(m\theta)
$$

其中成对交叉旋转为 $(-x_1, x_0, -x_3, x_2, \dots)$：

```python
import torch
import torch.nn as nn

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        assert d_k % 2 == 0, "d_k must be even for RoPE"
        # 频率向量: theta^(-2j / d_k), shape: (d_k // 2,)
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k))
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        # 外积得到角度矩阵: (max_seq_len, d_k // 2)
        angles = torch.outer(positions, inv_freq)
        # 使用 persistent=False 避免将固定缓存表写入 checkpoint
        self.register_buffer("cos_cached", torch.cos(angles), persistent=False)
        self.register_buffer("sin_cached", torch.sin(angles), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # x: (..., seq_len, d_k); token_positions: (..., seq_len)
        in_dtype = x.dtype
        x_f32 = x.to(torch.float32)
        cos = self.cos_cached[token_positions]  # (..., seq_len, d_k // 2)
        sin = self.sin_cached[token_positions]  # (..., seq_len, d_k // 2)

        # 按相邻奇偶维拆分为 (x_even, x_odd)
        x_even = x_f32[..., 0::2]
        x_odd = x_f32[..., 1::2]

        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
        return out.to(in_dtype)
```

---

### 1.7 超参数规律与工程共识

Lecture 3 系统统计了数十个代表性大模型的超参数，揭示了令人意外的行业收敛性：

#### 1. 前馈隐藏维倍率：$d_{\text{ff}} / d_{\text{model}}$

- **非门控 FFN**：几乎统一采用 $d_{\text{ff}} = 4 d_{\text{model}}$。
- **GLU 变体**：基准共识为 $d_{\text{ff}} = \frac{8}{3} d_{\text{model}} \approx 2.67 d_{\text{model}}$，但在实际大模型中常见 $2.5\times$ 至 $4\times$ 的微调（为匹配硬件对齐或分配更多容量给 MLP）。
- **激进例外**：T5-11B 曾采用高达 $64\times$ 的倍率（$d_{\text{ff}} = 65{,}536, d_{\text{model}} = 1{,}024$），但后续改进版 T5 v1.1 迅速回归到常规的 $2.5\times$（GeGLU），说明极端倍率并非最优；近期 Gemma 2 采用 $8\times$、Gemma 3/4 与 SmolLM 采用 $4\times$（GLU）。Kaplan et al. (2020) 的消融证实，在 $d_{\text{ff}}/d_{\text{model}} \in [1, 10]$ 的宽阔盆地内，模型损失对这一比值并不敏感。

| 模型 | 激活 / 门控 | $d_{\text{ff}} / d_{\text{model}}$ | 模型 | 激活 / 门控 | $d_{\text{ff}} / d_{\text{model}}$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| GPT-3 / OPT | GeLU / ReLU | $4.00$ | Qwen 14B | SwiGLU | $2.67$ |
| PaLM | SwiGLU | $4.00$ | DeepSeek 67B | SwiGLU | $2.68$ |
| Mistral 7B | SwiGLU | $3.50$ | LLaMA 70B | SwiGLU | $2.68$ |
| LLaMA-2 70B | SwiGLU | $3.50$ | T5 v1.1 | GeGLU | $2.50$ |
| Yi 34B | SwiGLU | $2.85$ | T5 11B（异常值） | ReLU | $64.0$ |

#### 2. 注意力头数与头维度：$n_{\text{heads}} \cdot d_{\text{head}} / d_{\text{model}}$

绝大多数模型遵循 $n_{\text{heads}} \cdot d_{\text{head}} = d_{\text{model}}$（比值为 $1$），其中 $d_{\text{head}}$ 通常取 $64$ 或 $128$（适配 FlashAttention 的 SRAM 分块）。但这一约束并非数学必需，部分 Google 模型及近期模型主动扩大了注意力投影维度：

| 模型 | $n_{\text{heads}}$ | $d_{\text{head}}$ | $d_{\text{model}}$ | $(n_{\text{heads}} \cdot d_{\text{head}}) / d_{\text{model}}$ |
| :--- | :---: | :---: | :---: | :---: |
| GPT-3 | 96 | 128 | 12,288 | $1.00$ |
| LLaMA-2 70B | 64 | 128 | 8,192 | $1.00$ |
| T5 v1.1 | 64 | 64 | 4,096 | $1.00$ |
| Qwen 3.5 (27B) | 24 | 256 | 5,120 | $1.20$ |
| PaLM 540B | 48 | 256 | 18,432 | $0.67 \sim 1.48^*$ |
| LaMDA | 128 | 128 | 8,192 | $2.00$ |
| T5 11B | 128 | 128 | 1,024 | $16.0$ |

> 注：Slide 43 统计的比值反映了各模型在 $Q$ 投影总宽度与残差流宽度 $d_{\text{model}}$ 上的设计自由度；实证上比值为 $1$ 已足够强健，缺乏充分证据表明大幅偏离 $1$ 具有普遍收益。

#### 3. 宽高比（Aspect Ratio）：$d_{\text{model}} / n_{\text{layers}}$

模型应当“更深更窄”还是“更宽更浅”？Kaplan et al. (2020) 与 Tay et al. (2021) 均发现，在相当宽的区间（$d_{\text{model}} / n_{\text{layers}} \in [100, 200]$）内，语言建模损失几乎平坦。因此**最终决定宽高比的往往是系统并行与推理延迟约束**：
- **过深的模型**（低宽高比，如 T5-11B 为 $33$）串行依赖链长，张量并行切分粒度小、流水线气泡大、单 token 推理延迟高；
- **过宽的模型**在大规模分布式训练中可能遇到激活显存或跨节点通信瓶颈。
- 行业“甜点区”高度集中在 **$60 \sim 200$**，最常见值约为 **$100 \sim 128$**：

| 模型 | $d_{\text{model}} / n_{\text{layers}}$ | 模型 | $d_{\text{model}} / n_{\text{layers}}$ |
| :--- | :---: | :--- | :---: |
| BLOOM | 205 | LLaMA / LLaMA-2 | 102 |
| T5 v1.1 | 171 | Gemma 3 | 87 |
| PaLM (540B) | 156 | Gemma 4 | 61 |
| GPT-3 / OPT / Mistral / Qwen / OLMo 3 | 128 | T5 (11B) | 33 |

#### 4. 词表大小（Vocabulary Size）

- **早期英文为主模型（30k–50k）**：Original Transformer ($37{,}000$)、T5/T5 v1.1 ($32{,}128$)、LLaMA 1/2 ($32{,}000$)、GPT ($40{,}257$)、GPT-2/3 ($50{,}257$)。
- **现代多语言与代码生产模型（100k–262k）**：Yi ($64{,}000$)、DeepSeek ($100{,}000$)、GPT-4 ($100{,}276$)、Llama 3 ($128{,}256$)、Qwen ($152{,}064$)、mT5 ($250{,}000$)、PaLM ($256{,}000$)、Gemma 4 ($262{,}144$)。

更大的词表显著提高了中文、代码及多语言文本的压缩比（减少序列长度从而加速推理与扩展有效上下文），但同时增加了输入 Embedding 与输出 LM Head 的参数量与 Softmax 计算开销。

#### 5. 正则化、Weight Decay 与优化器/学习率调度

预训练阶段是否需要正则化？直觉上，万亿级 token 语料通常只做单轮遍历（Single-pass SGD），模型很难记住训练集从而过拟合。统计实践也印证了这一点：

| 模型 | Dropout | Weight Decay | 模型 | Dropout | Weight Decay |
| :--- | :---: | :---: | :--- | :---: | :---: |
| Original Transformer / T5 | 0.1 | 0 | LLaMA 1/2/3 | 0 | 0.1 |
| GPT-2 / GPT-3 / OPT | 0.1 | 0.1 | PaLM | 0 | 动态衰减 |
| T5 v1.1 | 0 | 0 | Qwen 14B | 0.1 | 0.1 |

现代大模型普遍将 **Dropout 设为 0**，但**几乎全部保留 Weight Decay（典型值为 `0.1`）**。**Andriushchenko et al. (2023)** 的研究给出了关键解释：**在 LLM 预训练中，Weight Decay 的作用并非防止过拟合，而是改变优化动力学**。当权重衰减与 Cosine 学习率衰减协同作用时，它在训练后期有效调节参数范数与“有效学习率”（Effective Learning Rate），从而在训练损失与验证损失上**同时取得更低的值**。

在优化器与学习率调度（LR Schedule）方面，现代大规模预训练还形成了以下关键实践：
- **AdamW 的 $\beta_2$ 选择**：相比视觉任务默认的 $\beta_2 = 0.999$，大语言模型预训练广泛采用更小的 **$\beta_2 = 0.95$**（配合 $\beta_1 = 0.9, \varepsilon = 10^{-8}$）。较短的二阶矩滑动窗口能让优化器更快遗忘早期的剧烈梯度尖峰，减少损失震荡。
- **Batch Size 与学习率调度（Cosine vs WSD）**：
  - **Cosine Decay**：经过线性 Warmup 后按余弦曲线衰减至峰值学习率的 $10\%$（或 $0$）。缺点是必须提前锁定总训练步数 $T$；如果中途想继续延长训练，学习率已衰减至谷底，难以重新热身。
  - **WSD（Warmup–Stable–Decay，又称梯形调度）**：在 Warmup 后保持恒定峰值学习率进行主体训练（Stable 阶段），仅在最后 $10\% \sim 20\%$ 的算力预算内快速线性或余弦退火（Decay / Annealing 阶段，常配合高质量数据配比）。WSD 解耦了训练总长度，允许在任意节点拉出分支做退火评估或无缝续训，已成为 MiniCPM、DeepSeek-V3、OLMo 2/3 等现代模型的主流选择。

---

### 1.8 训练稳定性工程：驯服 Softmax 数值爆炸

当模型规模突破百亿/千亿且采用 BF16/FP8 低精度训练时，训练曲线常突发不可逆的 **Loss Spike（损失尖峰）** 甚至发散。Lecture 3 指出，绝大多数不稳定性的根源直指网络中的两处 **Softmax 算子**（指数运算上溢、logits 漂移与分母数值病态）：

#### 1. 输出层 Softmax：Z-Loss（Devlin 2014; PaLM; Baichuan 2; DCLM; OLMo 2/3）

交叉熵损失只取决于 logits 的相对差值（平移不变性），对所有词表 logits 同时加一个常数 $c$ 不会改变预测概率，但在低精度下会导致配分函数 $Z(x) = \sum_{v=1}^{V} e^{z_v}$ 漂移甚至上溢。Z-loss 在交叉熵主损失上附加一个极小权重的正则项，强制 $\log Z(x)$ 保持在 $0$ 附近：

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda_z \big(\log Z(x)\big)^2, \quad Z(x) = \sum_{v=1}^{V} e^{z_v}
$$

其中典型系数 $\lambda_z \approx 10^{-4}$。这既不破坏 Softmax 的表达能力，又能精准锁死输出 logits 的绝对量级。

#### 2. 注意力层 Softmax：QK-Norm（Dehghani et al., 2023; Chameleon; Gemma 2/4; Qwen 3; OLMo 2/3）

在深层网络或大学习率下，某些注意力头的 $Q$ 或 $K$ 范数会失控增长，导致 $Q K^\top / \sqrt{d_k}$ 出现极大值，注意力权重坍缩成近似 One-Hot 分布（Entropy Collapse），引发梯度爆炸。**QK-Norm** 在计算点积前，对每个头的 Query 和 Key 独立施加 RMSNorm（或 LayerNorm）：

$$
\tilde{Q} = \operatorname{RMSNorm}(Q), \quad \tilde{K} = \operatorname{RMSNorm}(K), \quad \operatorname{Attn} = \operatorname{Softmax}\!\left(\frac{\tilde{Q}\tilde{K}^\top}{\sqrt{d_k}}\right) V
$$

QK-Norm 最初源自大规模视觉与多模态模型（ViT-22B、Idefics、Chameleon），如今已成为 2025–2026 年几乎所有主流 LLM 防止注意力尖峰的标准配置。

#### 3. Logit Soft-Capping（Gemma 2）

对注意力打分或最终输出 logits 施加有界平滑截断：

$$
\text{logits} \leftarrow t \cdot \tanh\!\left(\frac{\text{logits}}{t}\right)
$$

（例如 Gemma 2 在注意力层取 $t = 50.0$、在输出层取 $t = 30.0$）。该方法能从数学上彻底杜绝 logits 爆炸，但在工程上会打断标准 FlashAttention 融合核函数的最简路径，可能带来额外的性能或吞吐代价（因此后续部分模型更倾向于使用 QK-Norm + Z-loss）。

---

## 二、注意力变体与长上下文替代架构（Lecture 3 尾声 & Lecture 4 前半）

标准因果多头自注意力（MHA）在长上下文与自回归推理下面临两大瓶颈：
1. **推理阶段的 KV Cache 显存与带宽墙**（Memory-bandwidth bound）；
2. **上下文长度 $n$ 的二次方复杂度 $\mathcal{O}(n^2 d)$**。

### 2.1 算术强度分析：为什么推理需要 MQA / GQA？

设批大小 $b$、序列长度 $n$（假定 $n < d$）、隐藏维 $d$、头数 $h$、每头维度 $k = d / h$。

- **训练 / Prefill 阶段（并行处理 $n$ 个 token）**：
  - 总算术运算量：$\Theta(b n d^2)$；
  - 总访存量：$\Theta(b n d + b h n^2 + d^2)$；
  - **算术强度**：$\mathcal{O}\!\left(\left(\frac{1}{k} + \frac{1}{bn}\right)^{-1}\right)$。只要 $b, n, k$ 足够大，算术强度远高于 GPU 拐点，**计算单元保持满载**。
- **自回归增量解码阶段（Decode，逐步生成）**：
  - 每生成一个新 token，都必须从 HBM 中将历史所有 $n$ 个 token 的 Key 与 Value（KV Cache）完整读取一遍，而它只与当前的 1 个 Query 向量做矩阵-向量乘！
  - 在累计生成 $n$ 步的过程中，总算术运算量仍为 $\Theta(b n d^2)$，但总访存量暴增为 $\Theta(b n^2 d + n d^2)$；
  - **算术强度骤降至**：

$$
\text{AI}_{\text{MHA-decode}} = \mathcal{O}\!\left(\left(\frac{n}{d} + \frac{1}{b}\right)^{-1}\right)
$$

由于无法直接缩小序列长度 $n$（长上下文场景 $n \gg d$），$\frac{n}{d}$ 项成为死穴，导致 GPU 算力严重闲置。

#### MQA 与 GQA（Shazeer, 2019; Ainslie et al., 2023）

- **MQA（Multi-Query Attention）**：保留 $h$ 个 Query 头，但所有头共享 **1 组** Key 与 Value 头。累计访存量降至 $\Theta(b n d + b n^2 k + n d^2)$，算术强度提升至：

$$
\text{AI}_{\text{MQA-decode}} = \mathcal{O}\!\left(\left(\frac{1}{d} + \frac{n}{dh} + \frac{1}{b}\right)^{-1}\right)
$$

KV Cache 体积缩小 $h$ 倍，显著缓解了 $n/d$ 项。但 Shazeer (2019) 与后续实证表明，极端压缩到 1 个 KV 头有时会带来轻微的困惑度与复杂推理精度损失。

- **GQA（Grouped-Query Attention）**：折中方案，将 $h$ 个 Query 头划分为 $g$ 个组（$1 < g < h$），每组共享 1 个 K 头和 1 个 V 头（例如 Llama 3 70B 采用 $h = 64, g = 8$，实现 $8\times$ KV Cache 压缩）。

![MHA、GQA 与 MQA 随分组数变化的单样本推理延迟对比（Ainslie et al., 2023）](/assets/images/gqa-speed.png)

![MHA-XXL、MQA-XXL 与 GQA-8-XXL 在推理耗时与多项基准准确率上的对比（Ainslie et al., 2023）](/assets/images/gqa-accuracy.png)

如图表所示，GQA-8-XXL 将单样本推理延迟从 MHA-XXL 的 $1.51\text{ s}$ 降至 $0.28\text{ s}$（接近 MQA 的 $0.24\text{ s}$），同时平均分维持在 $47.1$（与 MHA-XXL 的 $47.2$ 几乎持平，显著高于 MQA-XXL 的 $46.6$）。

---

### 2.2 局部滑动窗口、交替混合与稀疏注意力（SWA / Interleaved / DSA）

#### 滑动窗口与稀疏注意力（Sparse Transformer / Longformer / Mistral）

当上下文扩展到 128K 乃至 1M token 时，即便是 GQA 也难逃 $\mathcal{O}(n^2)$ 计算与线性膨胀的 KV Cache。早期工作（Child et al. 2019 Sparse Transformer；Beltagy et al. 2020 Longformer；Mistral 7B）通过限制每个 token 仅关注局部窗口 $w$ 内的历史 token，将单层复杂度降至 $\mathcal{O}(n w d)$，同时依靠多层堆叠让感受野随层数线性扩张至 $L \cdot w$，并可结合空洞滑动窗口（Dilated SWA）或全局锚点 token。

![四种注意力稀疏模式对比：全注意力、滑动窗口、空洞滑动窗口与全局+滑动窗口（Longformer, 2020）](/assets/images/longformer-attention.png)

#### 2025–2026 标准工程范式：全注意力与局部/线性注意力交替（Interleaved Hybrid）

纯滑动窗口会削弱跨超长距离的精准检索能力（Needle-in-a-Haystack）。当前开源与闭源前沿模型的标准做法是**按固定比例交替堆叠局部注意力层与全局注意力层**：

- **Cohere Command A**：每 4 层安排 1 层全局注意力（3:1 比例），其中局部层采用 **RoPE + SWA** 捕捉短距离位置结构，全局层采用 **NoPE（无位置编码）** 专注长距离语义检索。
- **Gemma 3 / Gemma 4、Llama 4、OLMo 3**：广泛采用 SWA + Full Attention 交替结构（例如 3:1 或 5:1），在将 KV Cache 削减数倍的同时保持全上下文召回精度。

#### DeepSeek 稀疏注意力（DSA：DeepSeek-V3.2 / V4，GLM-5）

除了架构层面固定交替混合之外，另一条极具潜力的路线是**动态稀疏适配（Sparse Adaptation）**。以 **DeepSeek Sparse Attention（DSA）** 为代表：
- 在主注意力旁挂载一个极轻量的 **Lightning Indexer**（使用低维压缩键与极简多查询打分），快速计算当前 Query 与所有历史压缩 KV 条目的相关性索引分数；
- 通过 **Top-$k$ Selector** 仅挑出最相关的若干历史压缩 KV，与最近的滑动窗口 KV 拼接后送入主注意力计算；
- **关键工程优势**：DSA 支持在常规稠密短上下文预训练完成后进行**事后稀疏适配（Post-hoc Adaptation）**，以极低代价赋予模型超长上下文的高效推理能力。

![DeepSeek 稀疏注意力（DSA）机制：Lightning Indexer 筛选 Top-k 压缩 KV 条目并与滑动窗口拼接](/assets/images/deepseek-v4-attention.png)

---

### 2.3 线性注意力、状态空间模型（Mamba-2）与 Gated DeltaNet

如果希望彻底突破 $\mathcal{O}(n^2)$ 与随上下文线性增长的 KV Cache，需要从数学上消除 Softmax。

#### 1. 线性注意力与“并行训练 / 循环推理”二象性（Shen et al., 2018; Katharopoulos et al., 2020）

标准注意力为 $\operatorname{Attn}(Q, K, V) = \rho(Q K^\top) V$，因为非线性 Softmax $\rho$ 必须先显式构造 $n \times n$ 矩阵 $Q K^\top$，导致复杂度为 $\mathcal{O}(n^2 d_k + n^2 d_v)$。若去掉 Softmax（或用特征映射 $\phi(Q)\phi(K)^\top$ 替代），利用**矩阵乘法结合律**改变运算顺序：

$$
(Q K^\top) V = Q (K^\top V)
$$

复杂度立刻从 $\mathcal{O}(n^2 d_k + n^2 d_v)$ 骤降至 $\mathcal{O}(2 n d_k d_v)$！更重要的是，在因果掩码下，它等价于一个隐藏状态矩阵为 $S_t \in \mathbb{R}^{d_k \times d_v}$ 的**线性循环神经网络（Linear RNN）**：

$$
S_t = S_{t-1} + k_t v_t^\top, \qquad y_t = q_t^\top S_t
$$

这种**对偶性（Duality）**极具系统价值：
- **训练期**：可以利用分块并行矩阵乘法高效打满 GPU 算力；
- **推理期**：仅需维护固定大小的矩阵状态 $S_t$（$\mathcal{O}(d_k d_v)$ 恒定显存，不再随上下文长度 $n$ 增长！），每步解码为 $\mathcal{O}(1)$ 复杂度。

若在状态递推中引入静态指数衰减因子 $\gamma \in (0, 1)$，即 $S_t = \gamma S_{t-1} + k_t v_t^\top$，便得到 **RetNet**（以及类似的 **RWKV** 衰减结构）。

#### 2. Mamba-2：输入依赖的门控衰减状态空间模型

静态衰减 $\gamma$ 无法根据当前 token 的重要性动态决定“遗忘”还是“保留”。**Mamba-2（Dao & Gu, 2024）** 将标量衰减变为输入依赖的门控函数 $\gamma_t = f(x_t)$，并加入直连项 $D$：

$$
S_t = \gamma_t S_{t-1} + k_t v_t^\top, \qquad y_t = q_t^\top S_t + v_t^\top D, \qquad \gamma_t = f(x_t)
$$

Mamba-2 的核心理论贡献在于证明了带输入依赖标量门控的状态空间模型（Structured State Space Duality, SSD）依然保持**分块并行与循环推理的对偶性**：可以先并行计算所有位置的 $\gamma_t$，再以高效矩阵乘法分块训练。

#### 3. Gated DeltaNet：带选择性擦除的联想记忆更新

简单累加 $S_t = \gamma_t S_{t-1} + k_t v_t^\top$ 在有限维度 $d_k \times d_v$ 下容易发生键值碰撞覆盖。**Gated DeltaNet** 引入 Delta Rule（增量学习规则 / Fast Weight Programmers / Test-Time Training 思想），先沿当前键 $k_t$ 的方向选择性擦除旧记忆，再以门控强度 $\beta_t = f(x_t)$ 写入新值：

$$
S_t = \gamma_t \big(I - \beta_t k_t k_t^\top\big) S_{t-1} + \beta_t k_t v_t^\top, \qquad y_t = q_t^\top S_t
$$

物理含义十分清晰：
- 当 $\beta_t = 0$ 时，执行“无写入空操作（No-op）”，保护状态不被无关 token 污染；
- 当 $\beta_t > 0$ 时，项 $(I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top = S_{t-1} - \beta_t k_t (k_t^\top S_{t-1} - v_t^\top)$ 精确等价于对线性联想记忆损失 $\frac{1}{2}\|k_t^\top S - v_t^\top\|_2^2$ 执行一步在线梯度下降！

#### 4. 工业界实战：混合 Attention + 线性/SSM 架构

纯线性/SSM 模型在精确回忆（如长文本抄写、多键检索）任务上仍略逊于全注意力，但只要**以较小比例混入全注意力层**，就能兼得近线性的长上下文推理吞吐与无损的检索精度。2025–2026 年各大模型实验室已将混合架构推向旗舰规模：

| 代表模型 | 混合架构配比 | 线性/状态层类型 | 核心特性 |
| :--- | :--- | :--- | :--- |
| **MiniMax M1 / Text-01** | 7 : 1（7 层线性 + 1 层全注意力） | Lightning Linear Attention | 长上下文计算与显存呈近线性扩展 |
| **Jamba / Bamba / Nemotron 3** | 约 3 : 1 | Mamba / Mamba-2 | 吞吐大幅提升，多项基准持平或超越同规模纯 Transformer |
| **Qwen 3.5 / Qwen3-Next** | 3 : 1 | Gated DeltaNet (GDN) + Full Attn | 结合选择性擦除与全注意力，兼顾推理效率与强召回 |

---

### 2.4 多头潜在注意力（Multi-Head Latent Attention, MLA）

DeepSeek-V2 与 DeepSeek-V3 提出了一种不同于 GQA/MQA 的 KV Cache 压缩范式——**MLA（Multi-Head Latent Attention）**。

![MHA、GQA、MQA 与 DeepSeek MLA 推理阶段 KV 缓存机制对比示意图](/assets/images/mla-schema.png)

#### 核心思想：低秩联合键值压缩与权重吸收

传统 GQA 通过减少 KV 头数换取显存压缩，但 DeepSeek-V2 的控制变量实验（见下图 Table 8）表明，在 7B 稠密模型上，GQA（8 组）和 MQA 在 MMLU、BBH、C-Eval 等高难度基准上相比标准 MHA 仍存在可观测的性能退化。

![DeepSeek-V2 Table 8：7B 稠密模型中 MQA、GQA（8 组）与 MHA 的基准性能对比](/assets/images/mla-accuracy.png)

MLA 的解决方案是：**不减少头数，而是将每个 token 的隐藏状态 $h_t \in \mathbb{R}^{d_{\text{model}}}$ 先下投影到一个低维联合潜在向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（其中 $d_c \ll n_h d_h$）**，推理时**仅缓存 $c_t^{KV}$**，再通过上投影矩阵 $W^{UK}, W^{UV}$ 恢复多头键与值：

$$
c_t^{KV} = W^{DKV} h_t, \qquad k_t^C = W^{UK} c_t^{KV}, \qquad v_t^C = W^{UV} c_t^{KV}
$$

（DeepSeek 同时对 Query 也执行了低秩压缩 $c_t^Q = W^{DQ} h_t, \; q_t^C = W^{UQ} c_t^Q$，用于降低训练阶段的激活显存。）

**矩阵吸收技巧（Weight Absorption）**：推理时无需显式解压出高维的 $k_j^C$！利用内积结合律，将上投影矩阵 $W^{UK}$ 直接吸收进 Query 侧的投影矩阵中（同理，$W^{UV}$ 可吸收进输出投影 $W^O$）：

$$
(q_t^C)^\top k_j^C = \big(W^{UQ} c_t^Q\big)^\top \big(W^{UK} c_j^{KV}\big) = \Big(\big((W^{UK})^\top W^{UQ}\big) c_t^Q\Big)^\top c_j^{KV}
$$

#### RoPE 兼容性冲突与解耦 RoPE（Decoupled RoPE）

直接对压缩后的 $q_t^C, k_j^C$ 施加 RoPE 会破坏矩阵吸收：因为位置依赖的旋转矩阵 $R_t^\top R_j$ 卡在了 $W^{UQ}$ 和 $W^{UK}$ 之间：

$$
(R_t W^{UQ} c_t^Q)^\top (R_j W^{UK} c_j^{KV}) = (c_t^Q)^\top (W^{UQ})^\top \underbrace{R_{j - t}}_{\text{依赖相对位置，无法预合并}} W^{UK} c_j^{KV}
$$

DeepSeek 的优雅解法是 **Decoupled RoPE（解耦旋转位置编码）**：
- 保留主体的压缩内容向量 $q_t^C, k_t^C$（不加 RoPE，完美吸收）；
- 额外分配极少数独立维度 $d_h^R$（例如 $d_h^R = 64$），生成独立的携带 RoPE 的查询 $q_t^R$ 以及**所有头共享的单个旋转键 $k_t^R \in \mathbb{R}^{d_h^R}$**；
- 注意力打分由两部分内积直接相加：

$$
q_t = [q_t^C;\, q_t^R], \quad k_j = [k_j^C;\, k_j^R] \implies q_t^\top k_j = (q_t^C)^\top k_j^C + (q_t^R)^\top k_j^R
$$

推理时每个 token 每层只需缓存 $[c_t^{KV};\, k_t^R]$，总维度仅为 $d_c + d_h^R$（DeepSeek-V2/V3 中为 $512 + 64 = 576$）。实证结果表明，MLA 在将每 token KV Cache 压缩超过 **93%–96%** 的同时，在几乎所有基准上**超越了全量 MHA**！

![DeepSeek-V2 MoE 模型上 MHA 与 MLA 的每 token KV Cache 元素数与基准准确率对比](/assets/images/mla-accuracy2.png)

---

## 三、混合专家模型：Mixture of Experts (MoE)（Lecture 4 后半）

### 3.1 核心动机：条件计算解耦“总参数量”与“单 Token 计算量”

在稠密（Dense）Transformer 中，每一个 token 都要激活整个网络的所有参数，导致总参数量 $N$ 与单 token FLOPs（$\approx 6N$）被死死绑定。**稀疏混合专家模型（Sparse MoE）** 将每个 Transformer 块中的单个巨型 FFN 替换为 $N$ 个并行的专家前馈网络 $\{E_1, \dots, E_N\}$，并引入一个轻量级的门控路由器（Router），对每个 token **仅动态激活 Top-$k$ 个专家**（$k \ll N$）：

$$
y = \sum_{i \in \operatorname{TopK}(s(x))} g_i(x) \, E_i(x)
$$

（注：绝大多数 MoE 只替换 MLP 层；也有少数探索如 ModuleFormer、JetMoE 对注意力头做 MoE。）

#### 为什么 MoE 已成为前沿大模型的默认范式？

1. **同等 FLOPs 下，更大参数量带来更低 Loss**：Fedus et al. (2022) 与 DeepSeek/OLMoE 的系统性实验证明，在相同的每 token 训练算力下，扩大总参数量的 MoE 显著优于稠密模型。
2. **极高的训练算力效率**：OLMoE 报告达到同等验证性能所需的训练步数/算力大幅减少，相比稠密模型实现数倍加速。
3. **高性价比的推理吞吐**：例如 DeepSeek-V3 拥有 **671B 总参数**，但每个 token 仅激活 **37B 参数**，推理单步 FLOPs 仅为同级稠密模型的零头。
4. **天然适配大规模多设备并行**：不同专家可直接切分至不同 GPU（Expert Parallelism），将庞大的模型容量分布到多卡集群。

与此同时，MoE 的工程门槛也显而易见：**多节点通信基础设施复杂（All-to-All）、路由决策不可微导致的启发式训练目标、数值不稳定、微调易过拟合，以及高总参数带来的静态显存占用**。

---

### 3.2 路由机制（Routing Functions）

MoE 的路由算法可按匹配方向分为三大范式（Fedus et al., 2022）：

1. **Token 选择专家（Token-Choice Top-$k$）**：绝对主流。每个 token 独立计算对 $N$ 个专家的亲和度打分 $s_i(x) = x^\top e_i$，选出得分最高的 $k$ 个专家执行计算。
   - **Softmax-before-TopK**（DeepSeek V1/V2、Grok、Qwen）：先对全部 $N$ 个专家的 logits 做 Softmax，再取 Top-$k$。
   - **Softmax-after-TopK / Sigmoid + 归一化**（Mixtral、DBRX、DeepSeek-V3）：先选出 Top-$k$，再仅在选中的 $k$ 个专家上做归一化（DeepSeek-V3 使用 Sigmoid 替代 Softmax 计算亲和度，再在 Top-$k$ 内归一化，避免了专家间不必要的竞争挤压）。
2. **专家选择 Token（Expert-Choice，Zhou et al., 2022）**：反过来让每个专家固定挑选得分最高的 $C$ 个 token。天然实现绝对完美的负载均衡且无需辅助损失，但**存在致命局限**：在自回归推理的逐 token 生成或小批次场景下，无法跨未来 token 挑选，容易引发因果信息泄漏或破坏在线服务批独立性，因此几乎未被主流开源解码器 LLM 采用。
3. **全局优化与非学习基线**：
   - **Hash 路由**：按 token ID 哈希固定映射，零通信协调成本但表达力弱，常作基线；
   - **线性指派（Linear Assignment，Clark et al., 2022）**：通过最优传输/匹配算法求全局均衡分配，计算开销高；
   - **强化学习（REINFORCE，Bengio 2013; Clark et al., 2020）**：理论上可直接优化离散不可微路由，但策略梯度方差大、实现复杂，实践中收益不足以替代启发式可微 Top-$k$ 路由。
   - **随机扰动路由**：Shazeer et al. (2017) 注入高斯噪声，Switch Transformer (2022) 引入均匀乘法抖动（Jitter），但 Zoph et al. (2022, ST-MoE) 发现移除抖动后更稳定。

---

### 3.3 细粒度专家与共享专家（Fine-Grained + Shared Experts）

以 Mixtral 8×7B 为代表的早期开源 MoE 采用“少量粗粒度专家”（如 8 个标准尺寸 FFN，每次激活 2 个）。自 DeepSpeed-MoE、DeepSeekMoE 与 Qwen-MoE 起，架构迅速演进为两大关键创新：

1. **细粒度专家切分（Fine-Grained Expert Segmentation）**：将每个标准专家的隐藏维缩小为 $1/m$，同时将专家总数扩大 $m$ 倍、每次激活数也扩大 $m$ 倍（总参数与激活 FLOPs 完全不变）。例如从 8 选 2 变为 64 选 16，组合灵活性从 $\binom{8}{2} = 28$ 种暴增至 $\binom{64}{16} \approx 4.9 \times 10^{14}$ 种，极大提升了专家的知识特化能力。
2. **共享专家隔离（Shared Experts）**：设立少量始终被所有 token 激活的“共享专家”，专门承接跨语境通用语法与常识，避免不同路由专家重复学习冗余知识。

> **消融实验的细微差别**：DeepSeekMoE 论文显示细粒度切分与共享专家均带来明显增益；而 **OLMoE** 的独立消融证实了**细粒度切分的稳定收益**，但在其设定下共享专家并未带来额外提升（因此 OLMoE 选择 64 路由专家、激活 8 个、0 共享专家）。

#### 主流 MoE 模型专家配置全景对比（Lecture 4 Slide 35）

| 模型 | 路由专家数 $N$ | 每次激活数 $k$ | 共享专家数 | 细粒度缩放比 |
| :--- | :---: | :---: | :---: | :---: |
| GShard | 2,048 | 2 | 0 | 1 |
| Switch Transformer | 64 | 1 | 0 | 1 |
| ST-MoE | 64 | 2 | 0 | 1 |
| Mixtral (8×7B) | 8 | 2 | 0 | 1 |
| Grok-1 | 8 | 2 | 0 | 1 |
| DBRX | 16 | 4 | 0 | $1/4$ |
| MiniMax | 32 | 2 | 0 | $\sim 1/4$ |
| DeepSeekMoE (V1) | 64 | 6 | 2 | $1/4$ |
| Qwen 1.5-MoE | 60 | 4 | 4 | $1/8$ |
| OLMoE | 64 | 8 | 0 | $1/8$ |
| DeepSeek-V2 | 160 | 6 | 2 | $1/10$ |
| DeepSeek-V3 | 256 | 8 | 1 | $1/14$ |
| Llama 4 (Maverick) | 128 | 1 | 1 | $1/2$ |

---

### 3.4 负载均衡、容量因子与训练稳定性

如果不对路由器施加约束，训练初期被偶然多选中的专家会获得更多梯度更新、表现更好、进而吸引更多 token，最终引发**路由坍缩（Routing Collapse）**：绝大多数 token 涌向极少数专家，既浪费模型容量，又导致多卡负载严重倾斜（拖慢整个集群的步长）。

#### 1. 经典辅助负载均衡损失（Switch Transformer, Fedus et al., 2022）

对于一个包含 $T$ 个 token 的批次 $\mathcal{B}$，定义专家 $i$ 实际分配到的 token 比例 $f_i$ 与路由器分配给专家 $i$ 的平均概率 $P_i$：

$$
f_i = \frac{1}{T} \sum_{x \in \mathcal{B}} \mathbb{1}\{\arg\max p(x) = i\}, \qquad P_i = \frac{1}{T} \sum_{x \in \mathcal{B}} p_i(x)
$$

（在 Top-$k$ 下，$f_i = \frac{1}{k T} \sum_{x \in \mathcal{B}} \mathbb{1}\{i \in \operatorname{TopK}(x)\}$ 或等价归一化形式。）负载均衡辅助损失定义为两者的内积：

$$
\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i P_i
$$

**为什么用 $f_i P_i$ 而不是直接用 $f_i^2$？** 因为 $f_i$ 包含不可微的指示函数 $\mathbb{1}\{\cdot\}$，无法直接反传梯度；而 $P_i$ 关于路由 logits 是光滑可微的。将 $f_i$ 视为常数系数求偏导可得：

$$
\frac{\partial \mathcal{L}_{\text{aux}}}{\partial p_i(x)} = \frac{\alpha N}{T} f_i
$$

当专家 $i$ 被过度使用（$f_i$ 偏大）时，该辅助损失会对 $p_i(x)$ 施加更强的负梯度惩罚，主动压低其路由概率，推动分布趋近均匀（$f_i = P_i = 1/N$ 时，$\mathcal{L}_{\text{aux}}$ 取得全局最小值 $\alpha$）。

在分布式场景下，DeepSeek-V1/V2 还将该损失扩展为**设备级负载均衡（Device-Level Balance）**和**通信负载均衡（Communication Balance，同时均衡发入与发出各设备的流量）**，并引入 **Top-$M$ Device-Limited Routing**（强制每个 token 选出的专家最多跨 $M$ 个节点/设备，严格封顶跨节点 All-to-All 通信量）。

#### 2. 无辅助损失负载均衡（Auxiliary-Loss-Free Balancing, DeepSeek-V3）

经典辅助损失存在根本性矛盾：系数 $\alpha$ 过小会导致负载不均，过大则会干扰语言建模主梯度，损害模型困惑度。DeepSeek-V3 提出了一套极其简洁有效的**动态偏置在线调控机制**：

- 为每个专家 $i$ 维护一个**不参与梯度反传**的动态偏置项 $b_i$；
- **仅在 Top-$k$ 路由选择阶段**将偏置加到亲和度分数上：$g'_i = s_i + b_i$；
- **实际用于加权融合专家输出的门控权重仍使用原始无偏分数 $s_i$**（避免偏置扭曲前向语义）；
- 每步训练结束后，按在线负载反馈更新偏置（若专家 $i$ 负载高于均值则减小 $b_i \leftarrow b_i - \gamma$，低于均值则增大 $b_i \leftarrow b_i + \gamma$，典型步长 $\gamma = 10^{-3}$）。

> **工程细节**：DeepSeek-V3 并非 100% 移除所有辅助项——为了防止单个序列内部出现极端路由倾斜，仍保留了一个极小权重（$\alpha = 10^{-4}$）的**序列级辅助损失（Sequence-Wise Auxiliary Loss）**。

#### 3. 路由数值稳定性：FP32 Router 与 Router Z-Loss

Zoph et al. (2022, ST-MoE) 发现 MoE 比稠密模型更容易在混合精度训练下发散，核心对策有二：
- **Router 强制使用 FP32 精度**（其余专家主体仍可用 BF16/FP8），成本几乎为零但显著改善稳定性；
- **Router Z-Loss**：对路由器 Softmax 的对数配分函数施加平方惩罚 $\mathcal{L}_{z}^{\text{router}} = \frac{1}{T} \sum_{t=1}^T \left(\log \sum_{j=1}^N e^{r_{t,j}}\right)^2$，抑制路由 logits 漂移（移除 Z-loss 会导致明显的训练尖峰甚至崩塌）。

#### 4. 容量因子（Capacity Factor）、Token Dropping 与批级随机性

传统静态张量实现（如 GShard / Switch / Mesh-TensorFlow）要求为每个专家预分配固定大小的缓冲区：

$$
\text{Expert Capacity} = \left\lceil \text{Capacity Factor} \times \frac{k \cdot T}{N} \right\rceil
$$

若某专家收到的 token 超过容量上限，溢出的 token 会被直接**丢弃（Token Dropping）**，仅通过残差连接跳过本层 FFN。这还会引发一个鲜为人知的生产问题——**MoE 的批级额外随机性（Batch-Level Stochasticity）**：即使将采样温度设为 $0$（Greedy Decoding），由于 Token Dropping 发生在整个 Batch 层面，**同批次中其他用户的查询可能会挤占专家配额，导致你的 token 被丢弃，从而改变输出结果**！

现代开源 MoE 系统广泛转向 **Dropless MoE** 架构——例如 **MegaBlocks** 通过块稀疏矩阵乘法（Block-Sparse GEMM / Grouped GEMM）动态处理不规则专家负载，在完全不丢弃 token 的前提下保持高 GPU 利用率。

---

### 3.5 MoE 的系统并行、微调挑战、Upcycling 与 DeepSeek 演进路线

#### 系统并行与通信优化

在 **专家并行（Expert Parallelism, EP）** 中，不同专家分布在不同 GPU 上，前向与反向传播各需执行一次跨卡 **All-to-All** 通信，将 token 分发至目标专家所在设备并在计算完成后汇回。前沿架构也在尝试从模型侧压缩通信量，例如 **Nemotron 3** 探索在 All-to-All 之前对激活进行下投影压缩以降低跨卡带宽压力。

同时必须清醒认识 MoE 的**显存-算力权衡**：虽然激活 FLOPs 极低，但全部 $N$ 个专家的权重都必须常驻显存（例如 DeepSeek-V3 的 671B 参数在 FP8 下仍需约 671 GB 权重显存），因此在推理部署上需要大集群或大内存节点配合高并发批处理才能摊薄硬件成本。

#### 微调过拟合问题

Zoph et al. (2022) 观察到稀疏 MoE 在小规模下游数据集上微调时极易过拟合（总参数容量极大、每个专家见到的微调样本极少）。实践中主要有两种缓解路径：
1. **选择性微调（ST-MoE）**：仅微调非 MoE 参数（Attention、Embedding、非稀疏层）或提高专家内部 Dropout；
2. **大规模指令数据微调（DeepSeek 方案）**：使用超大规模多样化 SFT 数据（如 140 万+条指令样本）充分覆盖所有专家。

#### 稀疏升级（Sparse Upcycling, Komatsuzaki et al., 2022）

从零训练大型 MoE 成本高昂，**Upcycling** 允许直接复用一个已预训练好的稠密模型检查点来初始化 MoE：将原稠密层的 FFN 权重复制（或切分加轻微噪声）至各个专家，随机初始化轻量化路由器，随后在额外语料上继续预训练。
- **MiniCPM-MoE**：从稠密 MiniCPM 升级为 8 选 2（约 4B 激活参数），仅继续训练 ~520B tokens 即显著超越原稠密基座；
- **Qwen 1.5-MoE**：由 Qwen-1.8B 稠密模型 Upcycling 为 60 路由专家（激活 4）+ 4 共享专家，是首个经公开证实的大规模细粒度共享专家 Upcycling 成功案例。

#### 案例复盘：DeepSeek-V1 → V2 → V3（+ MTP）

| 版本 | 总参数 / 激活参数 | 专家拓扑 | 路由与负载均衡 | 注意力与解码创新 |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeekMoE V1** | 16B / 2.8B | 64 路由 ($1/4$) + 2 共享，激活 6 | Softmax-TopK + 专家级 & 设备级 Aux Loss | 标准 MHA / GQA |
| **DeepSeek-V2** | 236B / 21B | 160 路由 ($1/10$) + 2 共享，激活 6 | Top-$M$ 限设备路由 + 通信均衡 Loss | 首创 **MLA**（大幅压缩 KV Cache） |
| **DeepSeek-V3** | 671B / 37B | 256 路由 ($1/14$) + 1 共享，激活 8 | Sigmoid+归一化 TopK + Top-$M$ + **无辅助损失动态偏置** + 极小序列级 Aux Loss | **MLA** + **MTP（多 Token 预测）** + FP8 混合精度训练 |

其中 DeepSeek-V3 引入的 **MTP（Multi-Token Prediction）** 借鉴了 EAGLE / Medusa 等多步前瞻解码思想，在主干输出之上串联轻量级预测模块同时预测未来额外 token（DeepSeek-V3 实际采用向前预测 1 个额外 token），既在训练阶段提供了更密集的监督信号提升表示质量，又可在推理阶段天然充当投机解码（Speculative Decoding）的草稿头加速生成。

![多步前瞻预测与投机采样架构对比：Speculative Sampling、Lookahead、Medusa 与 EAGLE](/assets/images/medusa-eagle.png)

---

### 3.6 PyTorch 参考实现：带共享专家与负载均衡损失的现代 MoE 层

下面的可执行 PyTorch 代码完整体现了现代 DeepSeekMoE 风格的细粒度路由专家 + 共享专家 + Switch 负载均衡辅助损失（实际分布式生产中会将内层专家循环替换为 MegaBlocks Grouped GEMM 与 All-to-All）：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_expert: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_expert, bias=False)
        self.w3 = nn.Linear(d_model, d_expert, bias=False)
        self.w2 = nn.Linear(d_expert, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class ModernMoELayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_expert: int,
        num_routed_experts: int = 16,
        top_k: int = 2,
        num_shared_experts: int = 1,
        aux_loss_alpha: float = 1e-2,
        z_loss_beta: float = 1e-3,
    ):
        super().__init__()
        self.num_experts = num_routed_experts
        self.top_k = top_k
        self.aux_loss_alpha = aux_loss_alpha
        self.z_loss_beta = z_loss_beta

        # Router 权重保持 FP32 计算以确保稳定性
        self.gate = nn.Linear(d_model, num_routed_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(d_model, d_expert) for _ in range(num_routed_experts)]
        )
        self.shared_experts = (
            SwiGLUExpert(d_model, d_expert * num_shared_experts)
            if num_shared_experts > 0
            else None
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, seq_len, d_model)
        B, S, D = x.shape
        x_flat = x.reshape(-1, D)  # (T, D), T = B * S
        T = x_flat.shape[0]

        # 1. FP32 路由打分与概率
        router_logits = F.linear(x_flat.float(), self.gate.weight.float())  # (T, N)
        router_probs = F.softmax(router_logits, dim=-1)                     # (T, N)

        # 2. Top-k 选择并在选中专家内重新归一化门控权重
        topk_probs, topk_idx = torch.topk(router_probs, self.top_k, dim=-1) # (T, k)
        topk_weights = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-9)

        # 3. 计算 Switch 负载均衡辅助损失 L_aux = alpha * N * sum(f_i * P_i)
        # f_i: 每个专家实际分得的 token 比例（stop-gradient 统计量）
        one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float() # (T, k, N)
        f_i = one_hot.sum(dim=(0, 1)) / (T * self.top_k)                    # (N,)
        P_i = router_probs.mean(dim=0)                                      # (N,)
        load_balance_loss = self.aux_loss_alpha * self.num_experts * torch.sum(f_i * P_i)

        # 4. 计算 Router Z-loss，防止路由 logits 爆炸
        router_z_loss = self.z_loss_beta * torch.mean(torch.logsumexp(router_logits, dim=-1) ** 2)
        aux_loss = load_balance_loss + router_z_loss

        # 5. 分发计算（教学清晰版；生产环境使用 Grouped GEMM / MegaBlocks 消除 Python 循环）
        routed_out = torch.zeros_like(x_flat)
        for expert_id, expert in enumerate(self.experts):
            # 找出选中当前专家的 (token_pos, slot_pos)
            token_idx, slot_idx = torch.where(topk_idx == expert_id)
            if token_idx.numel() == 0:
                continue
            expert_in = x_flat[token_idx]
            expert_out = expert(expert_in)
            weights = topk_weights[token_idx, slot_idx].unsqueeze(-1).to(expert_out.dtype)
            routed_out.index_add_(0, token_idx, expert_out * weights)

        # 6. 叠加始终激活的共享专家输出
        if self.shared_experts is not None:
            routed_out = routed_out + self.shared_experts(x_flat)

        return routed_out.reshape(B, S, D), aux_loss
```

---

## 本章核心工程要点总结

1. **架构趋同与系统驱动**：现代 LLM 在骨干结构上已高度收敛至 **Pre-Norm（或非残差 Post/Peri-Norm）+ RMSNorm + 无 Bias + SwiGLU（$d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$）+ RoPE**；选择 RMSNorm、移除 Bias、控制宽高比 $d_{\text{model}}/n_{\text{layers}} \in [100, 200]$ 的决定性因素往往是**内存带宽、算术强度与分布式并行延迟**，而非单纯的 FLOPs。
2. **数值稳定性是规模化的前提**：大规模训练中的发散几乎总是源于 Softmax——通过 **QK-Norm** 稳住注意力分布、通过 **Output Z-Loss** 锚定词表配分函数、通过 **FP32 Router + Router Z-Loss** 稳住 MoE 门控、再辅以 **AdamW ($\beta_2=0.95$) + Weight Decay (0.1) + WSD 退火调度**，构成了现代预训练的稳定性基石。
3. **打破二次方与 KV Cache 瓶颈的三条主线**：① **GQA / MLA** 压缩键值缓存（其中 MLA 通过低秩联合压缩 + 权重吸收 + 解耦 RoPE 在压缩 >93% KV 的同时超越 MHA）；② **SWA / DSA** 与全注意力交替或动态索引；③ **Linear Attention / Mamba-2 / Gated DeltaNet** 利用并行-循环二象性与全注意力组成 3:1～7:1 混合架构。
4. **MoE 的现代范式**：从“少数大专家 + 强辅助损失”演进为 **“细粒度多专家 + 共享专家 + 无辅助损失动态偏置平衡 + Dropless Grouped GEMM + Upcycling”**，在固定推理算力预算下持续推动模型智能前沿。
