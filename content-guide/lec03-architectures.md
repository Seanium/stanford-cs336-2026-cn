本讲（*Everything You Didn't Want to Know About LM Architecture and Hyperparameters*，Tatsunori Hashimoto）从系统工程与实证统计双重视角，全面拆解现代大语言模型（LLM）稠密 Transformer 架构的设计共识、关键变体、超参数经验规律与训练稳定性工程。核心方法论遵循讲义主题：**获取架构直觉的第一路径是亲手实现与消融，第二路径是从已公开的数十个前沿模型及消融论文中提炼规律**。

在 CS336 课程体系中，本讲承接 [Lecture 1 分词](../lec01-overview-tokenization/) 与 [Lecture 2 PyTorch 与资源核算](../lec02-pytorch-accounting/)，为 [Assignment 1 从零实现 Transformer](../asst1-basics/) 中的每一项架构选择提供硬件与数学依据，并向下衔接 [Lecture 4 注意力变体与 MoE](../lec04-attention-moe/)、[Lecture 5 GPU/TPU 微架构](../lec05-gpus-tpus/) 与 [Lecture 10 LLM 推理系统](../lec10-inference/)。

<div class="intuition-box">
<div class="box-label">本讲四大核心议题（lecture_03.pdf，Slides 1–67）</div>

1. **核心架构演进**：归一化位置（Post-Norm / Pre-Norm / Sandwich / Non-Residual Post-Norm）、归一化算子（LayerNorm vs RMSNorm）、无偏置设计、门控激活（SwiGLU / GeGLU）、串行 vs 并行块与旋转位置编码（RoPE / p-RoPE）；
2. **超参数经验规律**：前馈扩张比 $d_{\text{ff}}/d_{\text{model}}$、注意力头维度比 $(n_{\text{heads}} \cdot d_{\text{head}})/d_{\text{model}}$、模型纵横比 $d_{\text{model}}/n_{\text{layer}}$、词表规模 $|V|$ 与 Dropout / Weight Decay 的真实优化动力学；
3. **训练稳定性三件套**：解决输出层与注意力层 Softmax 数值爆炸的 **z-loss**、**QK-Norm** 与 **Logit Soft-Capping**；
4. **推理与长上下文注意力架构**：从算术强度（Arithmetic Intensity）第一性原理推导 **MQA / GQA**，并解析 **SWA + Full** 交替混合注意力（Command A、Gemma 4、OLMo 3、Qwen 3.5）。

</div>

---

## 1. 起点与演进全景：从原始 Transformer 到 2024–2026 现代范式

### 1.1 原始 Transformer 与现代基线的四大结构性差异

对比 Vaswani et al. (2017) 原始架构（Slide 3）与 [Assignment 1](../asst1-basics/) 所实现的现代精简 Decoder 架构（Slide 4）：

| 组件模块 | 原始 Transformer (2017) | 现代标准基线（LLaMA 风格 / Asst 1） | 演进驱动力 |
| :--- | :--- | :--- | :--- |
| **归一化位置** | **Post-Norm**（嵌入主残差流内部） | **Pre-Norm**（置于子层入口，顶部加 Final Norm） | 保护恒等梯度通路、支持更大峰值学习率 |
| **归一化类型** | **LayerNorm**（减均值 + 除标准差 + 仿射 $\gamma, \beta$） | **RMSNorm**（无均值中心化、无偏置 $\beta$） | 减少低算术强度算子的 HBM 数据搬运 |
| **位置编码** | 加性固定正弦/余弦编码（仅输入层注入） | **RoPE**（每层注意力对 $Q, K$ 执行 $SO(2)$ 旋转） | 严格相对位置不变性、消除加性交叉项 |
| **前馈网络 FFN** | ReLU 两矩阵：$\max(0, xW_1 + b_1)W_2 + b_2$ | **SwiGLU** 三矩阵：$d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$ | 等参数/等 FLOPs 下更优的非线性表达与收敛损失 |
| **线性层偏置项** | 线性投影与 LayerNorm 均含偏置 $b, \beta$ | **全面移除偏置项**（No Bias） | 减少访存事务并改善大规模训练数值稳定性 |

2024–2026 年间公开发布的稠密模型超过 19 个主要系列（Slides 5–9）。统计跨模型架构谱系可以得出两条顶层结论：
- **主体收敛于 LLaMA-like 范式**：Pre-RMSNorm + 无偏置线性层 + SwiGLU/GeGLU + RoPE + GQA 成为事实默认骨架；
- **2024–2026 的三大增量演进方向**：**QK-Norm** 普及化、**分支出口归一化**（Non-Residual Post-Norm / Sandwich Norm）回归，以及面向长上下文与推理吞吐的 **混合交替注意力**（SWA/Linear + Full Attention）。

### 1.2 现代 Decoder Block 数据流总览

```text
输入隐状态 X_l  [shape: (B, S, d_model)]  <=== 主残差流（无 Norm 阻断的恒等通道）
   │
   ├──────────────────────────────────────────────────────────────────────┐
   ▼                                                                      │
[Pre-RMSNorm]  y = x / sqrt(mean(x^2) + eps) * gamma  (单遍归约，无偏置)    │
   │                                                                      │
   ├──> W_Q (d_model -> h_q * d_head) ──> [可选 QK-Norm] ──> [RoPE(SO(2))] ─┐
   ├──> W_K (d_model -> h_kv * d_head) ─> [可选 QK-Norm] ──> [RoPE(SO(2))] ─┼─> GQA / SWA
   └──> W_V (d_model -> h_kv * d_head) ─────────────────────────────────────┘   Attention
                                                                              │
   ┌──────────────────────────────────────────────────────────────────────────┘
   ▼
[W_O 投影] ──> [可选分支出口 Post-Norm (OLMo 2/3, Gemma 2/3)] ──> (+) <────┘
   │                                                               ▲
   │  H_l = X_l + AttnBranch(X_l)                                  │ (纯加法残差流)
   ├───────────────────────────────────────────────────────────────┴──────┐
   ▼                                                                      │
[Pre-RMSNorm]                                                             │
   │                                                                      │
   ├──> W_gate (d_model -> d_ff) ──> SiLU(x) ─┐                           │
   └──> W_up   (d_model -> d_ff) ─────────────┴─> (逐元素乘 ⊗) ──> W_down │
                                                                     │    │
   ┌─────────────────────────────────────────────────────────────────┘    │
   ▼                                                                      │
[可选分支出口 Post-Norm] ─────────────────────────────────────────> (+) <──┘
   │
   ▼
输出隐状态 X_{l+1} ──> ... ──> [Final RMSNorm] ──> [LM Head] ──> Softmax (+ z-loss)
```

---

## 2. 归一化拓扑演进：Pre-Norm、Post-Norm 与分支出口归一化

![Pre-Norm 与 Post-Norm 结构与公式对比（Xiong et al., 2020）](/assets/slides/lec03/slide-10.jpg)

### 2.1 Post-LN 与 Pre-LN 的逐子层精确形式

在 Xiong et al. (2020) 的形式化定义中（Slide 10），两者在单层内的算子次序截然不同：

- **Post-LN Transformer**（原始 Transformer、BERT，以及一个著名的特例 **OPT-350M**）：
  $$\begin{aligned}
  x_{l,i}^{\text{post}, 1} &= \mathrm{MultiHeadAtt}(x_{l,i}^{\text{post}}, [x_{l,1}^{\text{post}}, \dots, x_{l,n}^{\text{post}}]) \\
  x_{l,i}^{\text{post}, 2} &= x_{l,i}^{\text{post}} + x_{l,i}^{\text{post}, 1}, \qquad x_{l,i}^{\text{post}, 3} = \mathrm{LN}(x_{l,i}^{\text{post}, 2}) \\
  x_{l,i}^{\text{post}, 4} &= \mathrm{FFN}(x_{l,i}^{\text{post}, 3}), \qquad x_{l,i}^{\text{post}, 5} = x_{l,i}^{\text{post}, 3} + x_{l,i}^{\text{post}, 4} \\
  x_{l+1,i}^{\text{post}} &= \mathrm{LN}(x_{l,i}^{\text{post}, 5})
  \end{aligned}$$
- **Pre-LN Transformer**（GPT-2/3、LLaMA 1/2/3、Qwen 1/2 等 2024 年绝对主流）：
  $$\begin{aligned}
  x_{l,i}^{\text{pre}, 1} &= \mathrm{LN}(x_{l,i}^{\text{pre}}), \qquad x_{l,i}^{\text{pre}, 2} = \mathrm{MultiHeadAtt}(x_{l,i}^{\text{pre}, 1}, [x_{l,1}^{\text{pre}, 1}, \dots, x_{l,n}^{\text{pre}, 1}]) \\
  x_{l,i}^{\text{pre}, 3} &= x_{l,i}^{\text{pre}} + x_{l,i}^{\text{pre}, 2}, \qquad x_{l,i}^{\text{pre}, 4} = \mathrm{LN}(x_{l,i}^{\text{pre}, 3}) \\
  x_{l,i}^{\text{pre}, 5} &= \mathrm{FFN}(x_{l,i}^{\text{pre}, 4}), \qquad x_{l+1,i}^{\text{pre}} = x_{l,i}^{\text{pre}, 5} + x_{l,i}^{\text{pre}, 3} \\
  x_{\text{Final}, i}^{\text{pre}} &= \mathrm{LN}(x_{L+1, i}^{\text{pre}}) \quad \text{（必须保留顶层 Final Norm）}
  \end{aligned}$$

### 2.2 实证现象与严格梯度方差推导

Slides 11–12 汇总了两项奠基性实证研究：
- **Salazar & Nguyen (2019)**（IWSLT 英越翻译）：`PostNorm+LayerNorm` 的全局梯度范数在训练全程反复爆发剧烈尖峰（对数尺度最高跃升至 $10^3$ 量级）；切换至 `PreNorm` 后梯度曲线平稳收敛，且即便彻底关闭 Warmup（`PreNorm+ScaleNorm+FixNorm+NoWarmup`）仍获得最高的验证集 BLEU。
- **Xiong et al. (2020)**（IWSLT 与 BERT 预训练）：统计 6 层网络初始化阶段各层 FFN 第一权重矩阵 $W^1$ 的梯度期望幅值发现：**Post-LN 的梯度从顶层到底层急剧衰减**（第 6 层 $> 1.2$，而第 1 层跌至 $\approx 0.06$，跨层差距超过 $20\times$）；而 **Pre-LN 在全部 6 层保持近乎恒定的梯度期望**（约 $0.2$）。

早期论文强调 Pre-Norm 的优势是 **免除学习率 Warmup**；而在当代超大规模网络中，其核心价值转向 **全局训练稳定性** 与 **容许更高的峰值学习率**。

<div class="formula-card">
<div class="box-label">数学推导：Post-LN 梯度指数衰减 vs Pre-LN 恒等通路与方差累积</div>

设 $L$ 层残差网络的第 $k$ 个子层变换为 $F_k(\cdot)$，损失函数为 $\mathcal{L}$。在初始化阶段，设输入向量与分支输出近似零均值且近似正交，方差均为 $\sigma^2$。

**1. Post-LN 的梯度指数衰减与跨层失衡**

Post-LN 每次残差相加后立即进入归一化：
$$x_{k+1} = \mathrm{LN}(z_k), \quad z_k = x_k + F_k(x_k)$$
由于正交叠加，$\mathrm{Var}(z_k) = \mathrm{Var}(x_k) + \mathrm{Var}(F_k(x_k)) \approx 2\sigma^2$，即标准差放大为 $\sigma_{z_k} = \sqrt{2}\,\sigma$。对于无仿射缩放的归一化算子 $\mathrm{LN}(z) = \frac{z}{\mathrm{RMS}(z)}$，其对输入 $z$ 的 Jacobian 矩阵为：
$$J_{\mathrm{LN}}(z) = \frac{1}{\mathrm{RMS}(z)}\left(I - \frac{1}{d}\,\hat{z}\hat{z}^T\right), \quad \hat{z} = \frac{z}{\mathrm{RMS}(z)}$$
在垂直于 $\hat{z}$ 的 $(d-1)$ 维子空间上，Jacobian 特征值恒为 $\frac{1}{\mathrm{RMS}(z)} \approx \frac{1}{\sqrt{2}}$。因此，将顶层梯度 $\frac{\partial \mathcal{L}}{\partial x_L}$ 反向传播至浅层 $l$ 时，必须连乘 $(L-l)$ 个子层的归一化 Jacobian：
$$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \prod_{k=l}^{L-1} J_{\mathrm{LN}}(z_k) \left(I + \frac{\partial F_k}{\partial x_k}\right)$$
当网络包含 Attention 与 FFN 两个子层时，每向下穿越 1 个完整 Transformer Block，主路径梯度范数近似乘以 $\left(\frac{1}{\sqrt{2}}\right)^2 = \frac{1}{2}$ 级别的衰减因子。这导致初始化时 **顶层权重梯度远大于底层**——若直接施加大学习率，顶层权重剧烈震荡并触发全局梯度爆炸，因此 Post-LN 必须依赖极小初始步长的 Warmup 缓慢重塑权重尺度。

**2. Pre-LN 的恒等梯度通路**

Pre-LN 将归一化移出主残差流，展开 $x_L$ 可得纯加法累加形式：
$$x_L = x_l + \sum_{k=l}^{L-1} F_k(\mathrm{LN}(x_k))$$
对 $x_l$ 直接求导：
$$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \left(I + \sum_{k=l}^{L-1} \frac{\partial F_k(\mathrm{LN}(x_k))}{\partial x_l}\right)$$
恒等项 $I$ 将顶层梯度 **无衰减地直达任意浅层**；同时每个子层的输入 $\mathrm{LN}(x_k)$ 方差恒锁定为 $O(1)$，不随层号膨胀，因而各层权重梯度保持均匀量级。

**3. Pre-LN 的深层隐忧：主残差方差线性膨胀**

尽管 Pre-LN 保护了反向梯度，但在前向传播中，各分支输出持续叠加到未归一化的主残差流上：
$$\mathrm{Var}(x_l) = \mathrm{Var}(x_0) + \sum_{k=0}^{l-1} \mathrm{Var}\!\left(F_k(\mathrm{LN}(x_k))\right) = O(l)$$
因此主干激活范数按 $\|x_l\|_2 \sim O(\sqrt{l})$ 增长，而第 $l$ 层新分支输出的相对扰动幅度被稀释为：
$$\frac{\|F_l(\mathrm{LN}(x_l))\|_2}{\|x_l\|_2} \sim O\!\left(\frac{1}{\sqrt{l}}\right)$$
在极深网络（80–128 层）中，深层子层对主干的边际贡献衰减，且一旦某个子层输出突发异常大激活，就会直接污染主残差流。

</div>

### 2.3 2024–2026 新范式：分支出口归一化与双归一化

![Double Norm（Sandwich Norm）与 Non-Residual Post-Norm 拓扑对比](/assets/slides/lec03/slide-13.jpg)

Slide 13 提出了一个直接的拓扑解法：**既然把 LayerNorm 放进主残差流里会阻断恒等通路，为什么不把 Post-Norm 放在主残差流之外（子层分支的出口处）？**

由此催生了 2024–2026 年的两大变体：
1. **Double Norm / Sandwich Norm**（Grok、Gemma 2、Gemma 3）：在分支入口和出口各放一个归一化，同时保留外侧恒等残差直通：
   $$x_{l+1} = x_l + \mathrm{RMSNorm}_{\text{post}}\!\left(F_l(\mathrm{RMSNorm}_{\text{pre}}(x_l))\right)$$
2. **Non-Residual Post-Norm / Peri-Norm**（OLMo 2、OLMo 3）：彻底去掉分支入口 Norm，**仅对子层输出做归一化**后再并入残差流：
   $$x_{l+1} = x_l + \mathrm{RMSNorm}_{\text{post}}\!\left(F_l(x_l)\right)$$

| 归一化拓扑 | 残差恒等通路 | 跨层梯度均匀性 | 深层激活尖峰抑制 | Warmup 依赖 | 代表模型 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Post-Norm** | 被 Norm 阻断 | 浅层梯度指数衰减 | 强（每层强制压回） | 极强 | 原始 Transformer, BERT, OPT-350M |
| **Pre-Norm** | 完整恒等直通 | 各层梯度均匀 | 弱（主干方差 $O(l)$ 累积） | 低 | GPT-2/3, LLaMA 1/2/3, Qwen 1/2 |
| **Sandwich / Double Norm** | 完整恒等直通 | 均匀且可控 | 强（入口+出口双锁定） | 低 | Grok, Gemma 2, Gemma 3 |
| **Non-Residual Post-Norm** | 完整恒等直通 | 均匀且可控 | 强（仅子层出口归一化） | 低 | OLMo 2, OLMo 3 |

---

## 3. LayerNorm vs RMSNorm 与去偏置设计：算子成本的硬件真相

### 3.1 算子定义与主流模型阵营

沿隐藏维度 $d = d_{\text{model}}$ 对单 token 激活向量 $x \in \mathbb{R}^d$ 执行归一化（Slide 14）：

- **LayerNorm**（GPT-1/2/3、OPT、GPT-J、BLOOM）：
  $$y = \frac{x - \mathbb{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}} \odot \gamma + \beta, \quad \mathbb{E}[x] = \frac{1}{d}\sum_{i=1}^{d} x_i, \quad \mathrm{Var}[x] = \frac{1}{d}\sum_{i=1}^{d}(x_i - \mathbb{E}[x])^2$$
- **RMSNorm**（LLaMA 系列、PaLM、Chinchilla、T5；Zhang & Sennrich, 2019）：去掉均值平移与可学习偏置 $\beta$，仅按均方根（Root Mean Square）缩放：
  $$y = \frac{x}{\sqrt{\frac{1}{d}\|x\|_2^2 + \epsilon}} \odot \gamma = \frac{x}{\mathrm{RMS}(x)} \odot \gamma$$

### 3.2 为什么 0.17% 的 FLOPs 消耗了 25.5% 的运行时间？

![Ivanov et al. (2023) 算子 FLOPs 占比、运行时间占比与算术强度分解](/assets/slides/lec03/slide-16.jpg)

通常直觉认为“RMSNorm 省去了均值计算与偏置参数所以更快”。但 Slide 15 紧接着反问：在 Transformer 中，矩阵乘（Tensor Contraction）占整网 **99.80% 的 FLOPs**，归一化算子仅占 **0.17% 的 FLOPs**——缩减 $0.17\%$ 里的算术量，凭什么能带来可观的端到端提速？

**核心硬件教训：FLOPs $\neq$ Runtime！** Ivanov et al. (2023) 对 Transformer 算子分类的实测数据（Slide 16）揭示了真正瓶颈——**数据搬运（Data Movement）**：

| 算子类别 | 典型代表与单块 FLOPs | 算术强度（FLOP/Byte） | 占总 FLOPs 比例 | 占总 Runtime 比例 | 硬件瓶颈区域 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **张量缩并（Tensor Contraction）** | MHA (`43G` FLOPs)、MLP GEMM | `153` | **99.80%** | **61.0%** | 计算受限（Tensor Core） |
| **统计归一化（Stat. Normalization）** | LayerNorm (`29M` FLOPs) | **`3.5`** | **0.17%** | **25.5%** | 极度访存带宽受限（HBM） |
| **逐元素算子（Element-wise）** | Dropout (`4M`)、Add (`4M`) | **`1/3`** | **0.03%** | **13.5%** | 极度访存带宽受限（HBM） |

从 GPU Roofline 模型分析（以 H100 SXM BF16 为例，计算/带宽拐点为 $989\text{ TFLOP/s} / 3.35\text{ TB/s} \approx 295\text{ FLOP/Byte}$）：
1. **未融合 LayerNorm 的多次 HBM 往返**：朴素实现需读 $x$ 求均值 $\mu$、再读 $x$ 求方差 $\sigma^2$、再读 $x, \gamma, \beta$ 并写出 $y$，产生多遍全局显存事务与线程块同步栅栏；即便使用单遍 Welford 融合核，仍需额外维护均值归约与偏置张量 $\beta$ 的加载/梯度更新。
2. **RMSNorm 的内存事务优势**：只需一次 `sum(x^2)` 归约，彻底消除 $\beta$ 参数与优化器状态搬运，且极易与前级 Residual Add 融合为单次 HBM 读写的 Triton/CUDA Kernel（详见 [Lecture 6 Triton 融合核](../lec06-kernels-triton/)）。

### 3.3 RMSNorm 实证对比与全面去偏置原则

Narang et al. (2020) 在等参数（`223M`）、等算力（`11.1T Ops`）条件下对比多种归一化方案（Slide 17）：

| 模型变体 | Params | Ops | 吞吐（Step/s） | Early Loss | Final Loss | SGLUE | XSum | WebQ | WMT EnDe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vanilla Transformer (LN) | 223M | 11.1T | 3.50 | $2.182 \pm 0.005$ | 1.838 | 71.66 | 17.78 | 23.02 | 26.62 |
| **RMSNorm** | 223M | 11.1T | **3.68 (+5.1%)** | **$2.167 \pm 0.008$** | **1.821** | **75.45** | **17.94** | **24.07** | **27.14** |
| ReZero | 223M | 11.1T | 3.51 | $2.262 \pm 0.003$ | 1.939 | 61.69 | 15.64 | 20.90 | 26.37 |
| ReZero + LayerNorm | 223M | 11.1T | 3.26 | $2.223 \pm 0.006$ | 1.858 | 70.42 | 17.58 | 23.02 | 26.29 |
| ReZero + RMSNorm | 223M | 11.1T | 3.34 | $2.221 \pm 0.009$ | 1.875 | 70.33 | 17.32 | 23.02 | 26.19 |
| Fixup | 223M | 11.1T | 2.95 | $2.382 \pm 0.012$ | 2.067 | 58.56 | 14.42 | 23.02 | 26.31 |

**推广至全网：移除线性层偏置项（Dropping Bias Terms，Slide 18）**

原始 Transformer 写为 $\mathrm{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$，而绝大多数现代无门控或门控架构均直接移除 $b_1, b_2$ 及注意力投影偏置：
$$\mathrm{FFN}(x) = \sigma(xW_1)W_2$$
原因与 RMSNorm 同源：
1. **访存效率**：偏置加法属于算术强度极低的逐元素访存操作，计算/参数收益比极差；
2. **优化稳定性**：大规模训练中无约束偏置项易积累直流漂移并诱发训练震荡（PaLM、LLaMA 等明确报告去偏置改善了训练稳定性；少数模型如 Qwen 2/2.5 仅在注意力 QKV 投影中保留偏置以增强长度外推适应性）。

---

## 4. 激活函数、门控线性单元（\*GLU）与串行/并行块设计

### 4.1 从 ReLU / GeLU 到门控线性单元（\*GLU）

Transformer 文献中演化出庞大的激活函数谱系：ReLU、GeLU、Swish、ELU、GLU、GeGLU、ReGLU、SeLU、SwiGLU、LiGLU 与 Squared ReLU（Slides 20–26）。其中核心代际跃迁是从 **标准两矩阵 FFN** 演进到 **双分支门控三矩阵 FFN（\*GLU）**（Shazeer, 2020）：

- **ReLU FFN**（原始 Transformer、T5、Gopher、Chinchilla、OPT）：
  $$\mathrm{FFN}_{\text{ReLU}}(x) = \max(0, xW_1)W_2$$
- **GeLU FFN**（GPT-1/2/3、GPT-J、GPT-NeoX、BLOOM）：
  $$\mathrm{FFN}_{\text{GeLU}}(x) = \mathrm{GELU}(xW_1)W_2, \quad \mathrm{GELU}(x) := x\,\Phi(x)$$
  其中 $\Phi(x)$ 为标准正态累积分布函数。
- **\*GLU 门控机制**：在第一层升维投影旁并行增加一个线性门控投影 $xV$，经逐元素乘积（Hadamard 积 $\otimes$）调制后再做降维投影 $W_2$：
  - **ReGLU**：$\mathrm{FFN}_{\text{ReGLU}}(x) = \left(\max(0, xW_1) \otimes xV\right) W_2$
  - **GeGLU**（T5 v1.1、mT5、LaMDA、Phi-3、Gemma 2/3/4）：
    $$\mathrm{FFN}_{\text{GeGLU}}(x) = \left(\mathrm{GELU}(xW) \otimes xV\right) W_2$$
  - **SwiGLU**（LLaMA 1/2/3、PaLM、Mistral、OLMo 及 2023 年后绝大多数模型）：
    $$\mathrm{FFN}_{\text{SwiGLU}}(x) = \left(\mathrm{Swish}_1(xW) \otimes xV\right) W_2, \quad \mathrm{Swish}_1(x) = \mathrm{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}$$
- **非门控特例**：**Nemotron-4 340B** 采用 **Squared ReLU**（$\max(0, x)^2$），在不引入第三个矩阵的前提下提高激活稀疏性与高阶非线性。

<div class="formula-card">
<div class="box-label">数学推导：为什么 \*GLU 的隐层维度按 2/3 缩放为 8/3 d_model，且工程上从不取整值？</div>

记 $d = d_{\text{model}}$，忽略偏置项与逐元素激活的低阶算力，比较单层 FFN 在批大小 $B$、序列长度 $S$ 下的参数量与前向矩阵乘 FLOPs：

1. **标准两矩阵 FFN**（$W_1 \in \mathbb{R}^{d \times d_{\text{ff}}^{\text{std}}}$，$W_2 \in \mathbb{R}^{d_{\text{ff}}^{\text{std}} \times d}$）：
   $$P_{\text{std}} = 2\,d\,d_{\text{ff}}^{\text{std}}, \qquad \mathrm{FLOPs}_{\text{std}} = 2(BS)\cdot P_{\text{std}} = 4\,BS\,d\,d_{\text{ff}}^{\text{std}}$$
   代入行业标准扩张比 $d_{\text{ff}}^{\text{std}} = 4d$，得 $P_{\text{std}} = 8d^2$，$\mathrm{FLOPs}_{\text{std}} = 16\,BS\,d^2$。

2. **三矩阵 \*GLU FFN**（$W, V \in \mathbb{R}^{d \times d_{\text{ff}}^{\text{glu}}}$，$W_2 \in \mathbb{R}^{d_{\text{ff}}^{\text{glu}} \times d}$）：
   $$P_{\text{glu}} = 3\,d\,d_{\text{ff}}^{\text{glu}}, \qquad \mathrm{FLOPs}_{\text{glu}} = 2(BS)\cdot P_{\text{glu}} = 6\,BS\,d\,d_{\text{ff}}^{\text{glu}}$$

3. **等参数 / 等 FLOPs 约束求解**：
   令 $P_{\text{glu}} = P_{\text{std}}$（此时矩阵乘 FLOPs 自动严格相等）：
   $$3\,d\,d_{\text{ff}}^{\text{glu}} = 2\,d\,(4d) = 8d^2 \implies d_{\text{ff}}^{\text{glu}} = \frac{2}{3}\,(4d) = \frac{8}{3}\,d_{\text{model}} \approx 2.6667\,d_{\text{model}}$$

4. **GPU Tensor Core 硬件对齐修正**：
   若直接按 $\frac{8}{3}$ 取整，对于 LLaMA-1 7B（$d = 4096$），$\frac{8}{3}\times 4096 = 10922.67$ 既非偶数也非 `64/128/256` 倍数，会破坏 Tensor Core `m16n8k16` 分块与 `128-bit`（8 个 BF16）向量化访存，引发尾部 Tile 填充浪费。工业界统一将其 **向上取整到 128 或 256 的整数倍**：
   - **LLaMA-1 7B**（$d = 4096$）：$10922.67 \to 11008 = 43 \times 256$（实测比值 `2.6875`）；
   - **LLaMA-1 65B / DeepSeek 67B**（$d = 8192$）：$21845.33 \to 22016 = 86 \times 256$（实测比值 `2.6875`）；
   - **Qwen 14B**（$d = 5120$）：$13653.33 \to 13696 = 107 \times 128$（实测比值 `2.675`）；
   - **GEMM 融合优化**：前向推理与训练中将 $W$ 与 $V$ 沿列拼接为单一矩阵 $W_{\text{gate\_up}} \in \mathbb{R}^{d \times 2 d_{\text{ff}}}$，以 **单次大 GEMM** 替代两次小矩阵乘，再送入融合的 `SiLU_and_Mul` 内核。

</div>

### 4.2 门控线性单元的两组权威实证对比

**实验 1：Shazeer (2020) GLUE 基准等算力对比（Slide 24）**

| FFN 变体 | Score Average | CoLA MCC | SST-2 Acc |
| :--- | :---: | :---: | :---: |
| $\mathrm{FFN}_{\text{ReLU}}$ | 83.80 | 51.32 | 94.04 |
| $\mathrm{FFN}_{\text{GELU}}$ | 83.86 | 53.48 | 94.04 |
| $\mathrm{FFN}_{\text{Swish}}$ | 83.60 | 49.79 | 93.69 |
| $\mathrm{FFN}_{\text{GLU}}$ | 84.20 | 49.16 | 94.27 |
| $\mathrm{FFN}_{\text{GEGLU}}$ | 84.12 | 53.65 | 93.92 |
| $\mathrm{FFN}_{\text{Bilinear}}$ | 83.79 | 51.02 | **94.38** |
| **$\mathrm{FFN}_{\text{SwiGLU}}$** | **84.36** | 51.59 | 93.92 |
| **$\mathrm{FFN}_{\text{ReGLU}}$** | **84.67** | **56.16** | **94.38** |
| 基线 [Raffel et al., 2019]（标准差） | 83.28 (0.235) | 53.84 (1.111) | 92.68 (0.569) |

**实验 2：Narang et al. (2020) 全谱系 223M 模型消融（Slide 25，11.1T Ops）**

| 激活变体 | Step/s | Early Loss | Final Loss | SGLUE | XSum | WebQ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Vanilla Transformer (ReLU) | 3.50 | $2.182 \pm 0.005$ | 1.838 | 71.66 | 17.78 | 23.02 |
| GeLU | 3.58 | $2.179 \pm 0.003$ | 1.838 | **75.79** | **17.86** | **25.13** |
| Swish | 3.62 | $2.186 \pm 0.003$ | 1.847 | **73.77** | 17.74 | **24.34** |
| ELU | 3.56 | $2.270 \pm 0.007$ | 1.932 | 67.83 | 16.73 | 23.02 |
| SeLU | 3.55 | $2.315 \pm 0.004$ | 1.948 | 68.76 | 16.76 | 22.75 |
| Sigmoid / Softplus | 3.63 / 3.47 | 2.291 / 2.207 | 1.867 / 1.850 | 74.31 / 72.45 | 17.51 / 17.65 | 23.02 / 24.34 |
| GLU | 3.59 | $2.174 \pm 0.003$ | **1.814** | **74.20** | **17.42** | 24.34 |
| LiGLU | 3.59 | $2.149 \pm 0.005$ | **1.798** | **75.34** | **17.97** | **24.34** |
| **ReGLU** | 3.57 | $2.145 \pm 0.004$ | **1.803** | **76.17** | **18.36** | **24.87** |
| **GeGLU** | 3.55 | $2.130 \pm 0.006$ | **1.792** | **75.96** | **18.27** | **24.87** |
| **SwiGLU** | 3.53 | **$2.127 \pm 0.003$** | **1.789** | **76.00** | **18.20** | **24.34** |

两组独立消融高度一致：**门控家族（SwiGLU / GeGLU / ReGLU）在同等参数与步速下稳定降低最终预训练损失约 `0.04–0.05` 并全面提升下游指标**。

### 4.3 串行块 vs 并行块（Serial vs Parallel Layers）

![串行块与并行块公式对比（PaLM / GPT-J）](/assets/slides/lec03/slide-28.jpg)

标准 Transformer 块顺序执行 Attention 与 MLP（Slide 27–28）：
- **串行块（Serial）**：
  $$y = x + \mathrm{MLP}\!\left(\mathrm{LN}\!\left(x + \mathrm{Attention}(\mathrm{LN}(x))\right)\right)$$
- **并行块（Parallel）**（首创于 GPT-J，Wang & Komatsuzaki 2021；后续被 PaLM、GPT-NeoX、Falcon 2 11B、Cohere Command R+、Command A 采用）：
  $$y = x + \mathrm{MLP}(\mathrm{LN}(x)) + \mathrm{Attention}(\mathrm{LN}(x))$$

**系统与质量权衡**：
- **系统加速**：MLP 与 Attention 共享同一份输入 $\mathrm{LN}(x)$，输入投影矩阵 $[W_Q, W_K, W_V, W_{\text{gate}}, W_{\text{up}}]$ 可融合为单次更大规模的 GEMM，且在张量并行下将每层两次 `AllReduce` 合并为一次。PaLM 实测在大规模下获得 **约 15% 的训练提速**。
- **质量与当前共识**：PaLM 消融显示并行块在 `8B` 规模存在轻微质量下降，但在 `62B` 规模无损（外推至 `540B` 中性）。然而，考虑到中小规模模型的表达力与工程通用性，**当代绝大多数模型仍默认采用串行块**。

<div class="takeaway">

**核心骨架阶段小结（Slide 29）**：（1）所有现代模型（除 OPT-350M 外）均采用 **非残差主干归一化**（Pre-Norm 或分支出口 Post-Norm）；（2）**RMSNorm** 凭借更少的数据搬运提供明确的墙钟加速且质量不降反升；（3）**SwiGLU / GeGLU** 与 **去偏置线性层** 成为行业共识；（4）多数现代模型保持 **串行块** 结构。

</div>

---

## 5. 位置编码演进与 RoPE（旋转位置编码）严格推导

### 5.1 四代位置编码与相对位置不变性判据

Slide 30–31 对比了四类位置编码机制：

| 代际类别 | 数学形式 | 代表模型 | 相对位置缺陷 |
| :--- | :--- | :--- | :--- |
| **固定正弦/余弦** | $\mathrm{Embed}(x, i) = v_x + PE_i$，其中 $PE_{(i,2k)} = \sin(i/10000^{2k/d})$，$PE_{(i,2k+1)} = \cos(i/10000^{2k/d})$ | 原始 Transformer | 内积展开产生依赖绝对位置的交叉项 |
| **可学习绝对编码** | $\mathrm{Embed}(x, i) = v_x + u_i$ | GPT-1/2/3, OPT | 显式绝对位置，无法外推至训练长度之外 |
| **加性相对位置偏置** | $e_{ij} = \frac{x_i W^Q (x_j W^K + a_{ij}^K)^T}{\sqrt{d_z}}$（或 ALiBi 线性斜率偏置） | T5, Gopher, Chinchilla, BLOOM | 破坏纯向量内积结构，不利于 KV Cache 与标准核融合 |
| **RoPE 旋转位置编码** | $f_{\{q,k\}}(x_m, m) = R_{\Theta, m}^d W_{\{q,k\}} x_m$ | GPT-J, PaLM, LLaMA, 绝大多数 2024+ 模型 | 严格满足纯内积相对不变性，无交叉项 |

**第一性原理判据（Slide 31）**：理想的相对位置编码函数 $f(x, i)$ 应使得位于位置 $i$ 的词元 $x$ 与位于位置 $j$ 的词元 $y$ 的内积 **仅依赖于词元语义与相对位移 $(i - j)$**：
$$\langle f(x, i), f(y, j) \rangle = g(x, y, i - j)$$

验证加性正弦编码为何失效——直接展开内积：
$$\langle v_x + PE_i,\; v_y + PE_j \rangle = \underbrace{\langle v_x, v_y \rangle}_{\text{纯语义}} + \underbrace{\langle v_x, PE_j \rangle + \langle PE_i, v_y \rangle}_{\text{绝对位置交叉项！}} + \underbrace{\langle PE_i, PE_j \rangle}_{\text{仅此项依赖 } i-j}$$
中间两项把语义向量与绝对位置编码耦合在一起，彻底破坏了平移不变性。

### 5.2 RoPE 的 $SO(2)$ 几何构造、块对角矩阵与复数证明

![RoPE 块对角旋转矩阵公式（Su et al., 2021）](/assets/slides/lec03/slide-34.jpg)

解决思路直接来自欧氏几何（Slide 32–33）：**向量内积在任意正交旋转下严格不变**。若把词元 `"we"` 和 `"know"` 分别按其位置索引旋转对应角度——在 `"of course we know"` 中将 `"we"` 旋转 $2\theta$、`"know"` 旋转 $3\theta$，在 `"we know that"` 中将 `"we"` 旋转 $0\theta$、`"know"` 旋转 $1\theta$——两者夹角变化量严格恒为 $1\theta$，内积完全一致！

<div class="formula-card">
<div class="box-label">数学推导：RoPE 块对角旋转矩阵、复数相对不变性证明与 O(d) 稀疏实现</div>

将单头 Query/Key 向量（维度 $d = d_{\text{head}}$，偶数）两两配对为 $d/2$ 个二维平面子空间，定义几何递减角频率：
$$\theta_k = \Theta_{\text{base}}^{-2(k-1)/d}, \quad k = 1, 2, \dots, \frac{d}{2} \quad \text{（原始基频 }\Theta_{\text{base}} = 10{,}000\text{）}$$

**1. $d \times d$ 分块对角正交旋转矩阵（Eq. 14–15）**

$$f_{\{q,k\}}(x_m, m) = R_{\Theta, m}^d W_{\{q,k\}} x_m$$
$$R_{\Theta, m}^d = \begin{pmatrix}
\cos m\theta_1 & -\sin m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
\sin m\theta_1 & \cos m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
0 & 0 & \cos m\theta_2 & -\sin m\theta_2 & \cdots & 0 & 0 \\
0 & 0 & \sin m\theta_2 & \cos m\theta_2 & \cdots & 0 & 0 \\
\vdots & \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 0 & 0 & 0 & \cdots & \cos m\theta_{d/2} & -\sin m\theta_{d/2} \\
0 & 0 & 0 & 0 & \cdots & \sin m\theta_{d/2} & \cos m\theta_{d/2}
\end{pmatrix}$$

**2. 相对位置不变性的严格证明（$SO(2)$ 群同态与复数表示）**

取第 $k$ 个二维块 $R(m\theta_k) \in SO(2)$，检验 $R(m\theta_k)^T R(n\theta_k)$：
$$\begin{aligned}
R(m\theta_k)^T R(n\theta_k) &= \begin{pmatrix} \cos m\theta_k & \sin m\theta_k \\ -\sin m\theta_k & \cos m\theta_k \end{pmatrix} \begin{pmatrix} \cos n\theta_k & -\sin n\theta_k \\ \sin n\theta_k & \cos n\theta_k \end{pmatrix} \\
&= \begin{pmatrix} \cos(n-m)\theta_k & -\sin(n-m)\theta_k \\ \sin(n-m)\theta_k & \cos(n-m)\theta_k \end{pmatrix} = R\!\left((n - m)\theta_k\right)
\end{aligned}$$
利用复数同构 $z_q^{(k)} = q_{2k-1} + i q_{2k}$、$z_k^{(k)} = k_{2k-1} + i k_{2k}$ 更加直观：二维旋转等价于乘以单位复数 $e^{im\theta_k}$，故内积为：
$$\langle R_{\Theta, m}^d q,\; R_{\Theta, n}^d k \rangle = \sum_{k=1}^{d/2} \mathrm{Re}\!\left[\left(z_q^{(k)} e^{im\theta_k}\right)^* \left(z_k^{(k)} e^{in\theta_k}\right)\right] = \sum_{k=1}^{d/2} \mathrm{Re}\!\left[(z_q^{(k)})^* z_k^{(k)}\, e^{i(n-m)\theta_k}\right] = q^T R_{\Theta, n-m}^d k$$
内积严格消除了所有绝对位置项，仅依赖 $(q, k, n-m)$。

**3. $O(d)$ 稀疏逐元素计算恒等式（避免 $O(d^2)$ 矩阵乘）**

由于 $R_{\Theta, m}^d$ 极度稀疏，实际代码从不显式构造 $d\times d$ 矩阵，而是通过两次逐元素向量乘加完成：
$$R_{\Theta, m}^d x = \begin{pmatrix} x_1 \\ x_2 \\ \vdots \\ x_{d-1} \\ x_d \end{pmatrix} \odot \begin{pmatrix} \cos m\theta_1 \\ \cos m\theta_1 \\ \vdots \\ \cos m\theta_{d/2} \\ \cos m\theta_{d/2} \end{pmatrix} + \begin{pmatrix} -x_2 \\ x_1 \\ \vdots \\ -x_d \\ x_{d-1} \end{pmatrix} \odot \begin{pmatrix} \sin m\theta_1 \\ \sin m\theta_1 \\ \vdots \\ \sin m\theta_{d/2} \\ \sin m\theta_{d/2} \end{pmatrix}$$
（注：HuggingFace 等实现常将前后两半维度 $(x_i, x_{i + d/2})$ 配对而非相邻维度 $(x_{2i}, x_{2i+1})$，在数学上仅差一个固定坐标置换矩阵，完全等价。）

</div>

### 5.3 RoPE 代码实现与 2025–2026 长上下文演进（ABF / YaRN / p-RoPE）

Slide 35 给出了现代注意力层注入 RoPE 的标准实现路径：

```python
# 1. 常规线性投影（注意 GQA 下 K/V 头数可小于 Q 头数）
query_states = self.q_proj(hidden_states)
key_states   = self.k_proj(hidden_states)
value_states = self.v_proj(hidden_states)

# 2. 重排为 (bsz, num_heads, seq_len, head_dim)
query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
key_states   = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

# 3. 按当前 position_ids 生成 cos/sin 表，并仅对 Q、K 执行旋转（V 不旋转！）
cos, sin = self.rotary_emb(value_states, position_ids)
query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

# 4. 后续执行标准缩放点积注意力 / FlashAttention
```

**关键实现要点（Slide 35）**：RoPE **必须在每一层注意力计算内部重复施加于 $Q$ 和 $K$**（而非仅在词嵌入层加一次），以保证经过多层非线性 MLP 变换后，各层注意力依然严格维持相对位置不变性。

**频率谱与 2025–2026 长上下文变体**：
- **高频 vs 低频分工**：第 $k=1$ 对坐标角频率 $\theta_1 = 1\text{ rad/token}$（波长仅 $2\pi \approx 6.28$ token），负责捕捉精细局部词序；最低频分量波长可达 $2\pi \cdot \Theta_{\text{base}}$，承载长距离语义对齐。
- **调大基频 $\Theta_{\text{base}}$ 与 YaRN**：当目标上下文超越预训练窗口时，低频分量进入未训练过的相位扇区会导致注意力坍塌。LLaMA 3、OLMo 3 等将 $\Theta_{\text{base}}$ 从 $10{,}000$ 调大至 $5 \times 10^5 \sim 10^6$，并在全局注意力层配合 **YaRN**（按波长分段缩放：保持高频不变、平滑插值低频）。
- **Partial RoPE（p-RoPE，Slide 33 & Slide 66）**：**Gemma 4** 与 **Qwen 3.5** 仅对前一部分高/中频坐标对施加旋转（如 Slide 33 所示“仅旋转高频对”），将其余维度保留为纯粹的位置无关语义通道，在长距离检索上兼具局部精度与无衰减全局泛化。

---

## 6. 大模型超参数经验规律与正则化动力学

Slide 36 提出了构建 Transformer 时最核心的五个超参数问题：FFN 宽度倍率、注意力总维度比、深度-宽度纵横比、词表规模，以及单遍海量语料训练下是否还需要正则化。

### 6.1 前馈扩张比：$d_{\text{ff}} / d_{\text{model}}$（Slides 37–41）

- **核心经验法则**：非门控 FFN 取 $d_{\text{ff}} = 4\,d_{\text{model}}$；门控 \*GLU 按 $\frac{2}{3}$ 缩放取 $d_{\text{ff}} = \frac{8}{3}\,d_{\text{model}} \approx 2.67\,d_{\text{model}}$。
- **主流 \*GLU 模型的实际配置（Slide 38）**：

| 模型 | $d_{\text{ff}} / d_{\text{model}}$ | 说明 |
| :--- | :---: | :--- |
| **PaLM** | `4.00` | 门控但维持 4× 宽 FFN |
| **Mistral 7B / LLaMA-2 70B** | `3.50` | 面向过训练扩容 FFN 知识密度 |
| **Yi 34B** | `2.85` | 略高于标准 $\frac{8}{3}$ |
| **LLaMA 70B / DeepSeek 67B** | `2.68` | $\frac{8}{3}$ 向上对齐至 256 倍数（`2.6875`） |
| **Qwen 14B** | `2.67` | $\frac{8}{3}$ 向上对齐至 128 倍数（`2.675`） |
| **T5 v1.1** | `2.50` | 从原始 T5 的极端 64× 回调至标准区间 |

- **激进特例与平缓损失盆地（Slides 39–40）**：
  - **T5 11B**（Raffel et al., 2020）大胆采用 $d_{\text{ff}} = 65{,}536$、$d_{\text{model}} = 1024$（高达 **64 倍**扩张！），证明这一比例并非不可逾越的硬约束；但改进版 **T5 v1.1** 随即回归 `2.5×` GeGLU，说明 `64×` 明显偏离最优区。近期偏宽特例还包括 **Gemma 2**（`8×`）与 **SmolLM / Gemma 3 / Gemma 4**（GLU 下采用 `4×`）。
  - **Kaplan et al. (2020)** 在 50M 参数消融中揭示了原因（Slide 40）：$d_{\text{ff}} / d_{\text{model}}$ 在 **`[1, 10]` 区间内存在一个宽阔平坦的近似最优盆地**（损失增量 $< 1\%\sim 2\%$），只有当倍率超过 `20–40×` 时损失才陡增 $5\%\sim 8\%$ 以上。

### 6.2 注意力头总维度比：$(n_{\text{heads}} \cdot d_{\text{head}}) / d_{\text{model}}$（Slides 42–43）

数学上 $n_{\text{heads}} \cdot d_{\text{head}}$ 完全不必等于 $d_{\text{model}}$（投影矩阵 $W_Q, W_O$ 可自由映射维度），但绝大多数模型仍默认令比值为 `1`（少数 Google 及近期前沿模型打破了该约束）：

| 模型 | $n_{\text{heads}}$ | $d_{\text{head}}$ | $d_{\text{model}}$ | Slide 43 比值 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **GPT-3 (175B)** | 96 | 128 | 12288 | `1` | 严格相等 |
| **T5 (11B)** | 128 | 128 | 1024 | **`16`** | 极窄主干配极宽注意力投影 |
| **T5 v1.1** | 64 | 64 | 4096 | `1` | 回归标准比值 1 |
| **LaMDA** | 128 | 128 | 8192 | **`2`** | 注意力总维度为 $2\,d_{\text{model}}$ |
| **PaLM (540B)** | 48 | 258* | 18432 | `1.48`* | *原论文 `head_dim=256`，$(48\times 256)/18432 = 0.67$（Slide 列其倒数 $18432/(48\times 258) \approx 1.48$） |
| **LLaMA-2 (70B)** | 64 | 128 | 8192 | `1` | 严格相等 |
| **Qwen 3.5 (27B)** | 24 | 256 | 5120 | **`1.2`** | 增大单头维度至 256 |

### 6.3 纵横比 $d_{\text{model}} / n_{\text{layer}}$：由硬件并行性决定的甜点区（Slides 44–46）

模型应该做“深而窄”还是“宽而浅”？跨代模型统计显示纵横比高度集中在 **`100–200`** 的甜点带（Slide 44）：

| 模型 | $d_{\text{model}} / n_{\text{layer}}$ | 区间定位 |
| :--- | :---: | :--- |
| **BLOOM (176B)** | `205` | 偏宽 |
| **T5 v1.1** | `171` | 甜点上沿 |
| **PaLM (540B)** | `156` | 甜点区 |
| **GPT-3 / OPT / Mistral / Qwen / OLMo 3** | **`128`** | 经典黄金比 |
| **LLaMA / LLaMA-2** | `102` | 甜点下沿 |
| **Gemma 3 / Gemma 4** | `87` / `61` | 偏深（配合小模型/SWA） |
| **T5 (11B)** | `33` | 极深窄特例 |

**算法与系统的双重证据（Slides 45–46）**：
- **算法层面**：Kaplan et al. (2020) 在 50M / 274M / 1.5B 三个量级上验证，纵横比在 **`10` 到 `300` 的极大跨度内损失几乎无差异**；Tay et al. (2021) 的 *DeepNarrow* 研究表明加深网络在小 FLOPs 下的 SuperGLUE 精度略有优势。
- **系统决定论（Slide 45）**：Tay et al. (2021) 同时指出了深度的硬上限——**层间计算严格串行，无法跨设备并行**（第 $l$ 层必须等待第 $l-1$ 层完成前向输出，导致流水线并行气泡与更高的单步推理延迟）；相反，**宽度（$d_{\text{model}}$）可以通过张量并行轻松切分到多卡并维持高矩阵乘算术强度**。因此，是 **分布式系统与推理延迟约束** 最终把主流纵横比锚定在 `100–200`（特别是 `128` 附近）。

### 6.4 词表规模：单语 30k–50k vs 多语生产级 100k–250k+（Slide 47）

| 单语 / 早期模型（30k–50k） | 词表大小 $\|V\|$ | 多语 / 生产级模型（64k–262k） | 词表大小 $\|V\|$ |
| :--- | :---: | :--- | :---: |
| 原始 Transformer | `37,000` | **Yi** | `64,000` |
| GPT-1 | `40,257` | **DeepSeek** | `100,000` |
| GPT-2 / GPT-3 | `50,257` | **GPT-4** | `100,276` |
| T5 / T5 v1.1 | `32,128` | **Qwen (15B/系列)** | `152,064` |
| LLaMA-1 / 2 | `32,000` | **mT5** | `250,000` |
| — | — | **PaLM** | `256,000` |
| — | — | **Gemma 4** | `262,144` |

单语英语模型 `32k–50k` 已足够压缩高频词根；而多语言与代码模型必须扩张至 `100k–262k`，否则非拉丁语系会退化为接近字节级切分，导致序列长度暴涨并触发二次注意力算力与 KV Cache 灾难（详见 [Lecture 1 BPE 压缩分析](../lec01-overview-tokenization/)）。

### 6.5 Dropout、Weight Decay 与现代优化动力学（Slides 48–50）

预训练语料动辄数万亿 Token（$D \gg N$），SGD 仅做单遍扫描（Single-pass），传统意义上的“样本记忆过拟合”极难发生。那么工程实践如何选择正则化？（Slide 49）

| 模型 | Dropout* | Weight Decay ($\lambda_{\mathrm{WD}}$) | 阶段趋势 |
| :--- | :---: | :---: | :--- |
| 原始 Transformer / T5 | `0.1` | `0` | 早期依赖 Dropout |
| GPT-2 / GPT-3 / OPT | `0.1` | `0.1` | 两者并用 |
| T5 v1.1 | `0` | `0` | 全面移除 |
| PaLM | `0` | 可变（随步数缩放） | 去 Dropout、保留 WD |
| **LLaMA 1/2/3** | **`0`** | **`0.1`** | **现代开源主流：去 Dropout、仅用 WD** |
| **Qwen 14B** | `0.1` | `0.1` | 少数保留 Dropout 的现代系列 |

（*注：多数闭源论文未披露 Dropout，而在开源模型中“未提及”通常对应关闭 Dropout。）

**关键洞察：既然不存在过拟合，为什么 LLM 仍然需要 Weight Decay？（Slide 50）**

Andriushchenko et al. (2023) 通过两组对照实验打破了常规认知：
1. **与过拟合无关**：绘制 $\lambda_{\mathrm{WD}} \in \{0.0, 0.1, 0.3\}$ 的验证集损失 vs 训练集损失散点图，所有点严格重合在同一条 $y = x$ 对角线上——Weight Decay 并未缩小泛化间隔。
2. **本质是与学习率调度协同的优化动力学**：
   - 在 **Cosine 学习率衰减** 或 **恒定学习率后退火**（`w_t -> tiny LR`）实验中，高学习率阶段较大的 $\lambda_{\mathrm{WD}}$ 虽然使当前训练损失略高，但通过持续收缩权重范数 $\|W\|_2$，维持了更高的 **有效步长**（对尺度不变层 $\eta_{\text{eff}} \propto \eta / \|W\|_2^2$），阻止参数过早陷入次优浅谷；
   - 一旦进入学习率退火末期，高 $\lambda_{\mathrm{WD}}$ 曲线反超 $\lambda_{\mathrm{WD}} = 0$，**获得更低的最终训练损失与验证损失**。

<div class="intuition-box">
<div class="box-label">2024–2026 优化配方延伸：WSD 调度与 Muon / SOAP 优化器</div>

上述“高 LR 探索 + 末期退火”动力学直接催生了当代两项核心优化升级：
1. **WSD 学习率调度（Warmup-Stable-Decay，MiniCPM / DeepSeek-V3 / OLMo 2–3）**：相比必须提前锁定总步数 $T_{\max}$ 的 Cosine 调度，WSD 将训练分为预热、恒定高原（配合 Weight Decay 维持稳态权重范数，可随时保存主干并追加数据）与末期 $10\%\sim 20\%$ 退火期，在任意算力预算下均可平稳收尾。
2. **Muon 与 SOAP 矩阵预条件优化器**：传统 **AdamW** 仅做逐标量对角预条件（需 $8\text{ B/param}$ 维护 FP32 $m_t, v_t$）；**SOAP** 在二阶统计特征基内运行 Adam；而 **Muon**（Jordan et al., 2024；Kimi K2 等采用）对二维隐藏层权重矩阵省去二阶矩 $v_t$，直接对动量矩阵 $M_t$ 做 $K=5$ 步 BF16 **Newton-Schulz 正交化迭代** $X_{k+1} = a X_k + b(X_k X_k^T)X_k + c(X_k X_k^T)^2 X_k$，使所有奇异方向获得谱范数意义下的等尺度更新，兼具 Tensor Core 友好性与更高样本效率（Embedding 与 1D RMSNorm 参数仍使用 AdamW）。

</div>

### 交互实验：架构参数规模 $N$、单遍语料量 $D$ 与集群算力账本

结合前文对参数规模（$d_{\text{model}}, d_{\text{ff}}, |V|$）与单遍万亿 Token 训练（$D \gg N$）的讨论，使用下方交互组件定量观察架构尺度与训练预算的耦合关系：

<div class="interactive-widget" data-widget="cs336-accounting"></div>

<div class="intuition-box">
<div class="box-label">动手实验：验证现代架构尺度与过训练预算的三个临界点</div>

1. **检验“单遍海量数据无过拟合”区间**：将参数量设为 `7 B`、Token 量从 `0.1 T`（$D/N \approx 14$）拉至 `15.0 T`（LLaMA-3 级别，$D/N \approx 2143$），观察 $D/N$ 飙升两个数量级时，静态显存（`112 GB`）纹丝不动，而总算力 $6ND$ 线性暴涨至 $630 \times 10^{21}\text{ FLOPs}$；
2. **对比中型 vs 旗舰稠密模型**：在 `512 卡` H100（45% MFU）下对比 `8 B`（$d_{\text{model}}=4096, d_{\text{ff}}=14336$）与 `70 B`（$d_{\text{model}}=8192$）跑 `15 T` Token 的训练天数与最小切分卡数，理解为何大模型架构选择（如 GQA、RMSNorm、SwiGLU 对齐）哪怕带来 5% 吞吐增益也等价于数周集群成本。

</div>

---

## 7. 训练稳定性工程：驯服 Softmax 数值爆炸

![OLMo 0424 7B 的剧烈损失/梯度尖峰 vs OLMo 2 1124 7B 的平滑收敛](/assets/slides/lec03/slide-52.jpg)

大规模预训练中最致命的故障是如 Slide 52 蓝线（OLMo 0424 7B）所示的 **损失尖峰（Loss Spikes）与梯度范数爆炸**（L2 范数反复冲破 `3.0` 乃至发散），而采用现代稳定性架构后的 OLMo 2（橙线）全程如丝绸般平滑。

**共同病灶：Softmax 的指数非线性（Slide 53）**。无论在输出层词表 Softmax 还是注意力权重 Softmax 中，$\frac{e^{z_i}}{\sum_j e^{z_j}}$ 在 BF16（尾数仅 7 bit）下极易遭遇指数上溢、分母归零或注意力熵坍塌（退化为近似 `one-hot`）。工业界演化出三套精准对症手段：

### 7.1 输出层 Softmax 稳定：`z-loss`（Slide 54）

![z-loss 数学形式与 PaLM 实现说明（Devlin 2014 / PaLM）](/assets/slides/lec03/slide-54.jpg)

<div class="formula-card">
<div class="box-label">数学推导：交叉熵的平移不变性缺陷与 z-loss 锚定机理</div>

给定输出层未归一化 logits $U_r(x)$（$r = 1, \dots, |V|$），配分函数 $Z(x) = \sum_{r'=1}^{|V|} e^{U_{r'}(x)}$，对数概率为：
$$\log P(x) = \log\!\left(\frac{e^{U_r(x)}}{Z(x)}\right) = U_r(x) - \log Z(x)$$
**自由度漂移缺陷**：若给所有词表 logits 同时加上任意常数 $c$（$U_{r'} \mapsto U_{r'} + c$），则 $\log Z(x) \mapsto \log Z(x) + c$，两者在差值 $U_r(x) - \log Z(x)$ 中 **精确抵消**！这意味着标准交叉熵损失对 $\log Z(x)$ 的绝对量级完全“盲视”，训练过程中 $\log Z(x)$ 会沿零梯度方向无界漂移，最终在低精度下引发指数溢出或梯度骤炸。

**z-loss 解法（Devlin et al., 2014；PaLM、Baichuan 2、DCLM、OLMo 2、OLMo 3）**：在目标函数中加入二次锚定惩罚，强制 $\log Z(x) \approx 0$：
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \alpha \log^2 Z(x)$$
PaLM 取 $\alpha = 10^{-4}$；OLMo 3 取 $\alpha = 10^{-5}$（Slide 66）。该惩罚项不改变最优概率分布 $P(x)$，仅消除了 logits 的冗余平移自由度。

</div>

### 7.2 注意力 Softmax 稳定：`QK-Norm`（Slide 55）

源自大规模视觉与多模态模型（Dehghani et al., 2023 ViT-22B；IDEFICS、Chameleon），现已全面普及至文本大模型（**DCLM、OLMo 2/3、Gemma 2/3/4、Qwen 3**）：

$$\tilde{q}_h = \mathrm{RMSNorm}(q_h), \qquad \tilde{k}_h = \mathrm{RMSNorm}(k_h), \qquad \mathrm{AttnScore} = \frac{\tilde{q}_h \tilde{k}_h^T}{\sqrt{d_{\text{head}}}}$$

**数学机理**：未归一化时，若权重范数持续增长，注意力 logits $s_{ij} = \frac{\|q_i\|_2 \|k_j\|_2 \cos\phi_{ij}}{\sqrt{d_{\text{head}}}}$ 的幅值随之无界膨胀，使 Softmax 熵趋近于 0（单一 token 独占几乎 100% 权重），反向梯度随之产生极端尖峰。**QK-Norm 在点积前将每个 Query/Key 向量范数硬性锁定在 $O(\sqrt{d_{\text{head}}})$ 量级**，直接封死了注意力 logits 爆炸的源头。

### 7.3 `Logit Soft-Capping` 与三方案困惑度实测对比（Slide 56）

**Logit Soft-Capping**（Bello et al., 2016；**Gemma 2、Gemma 4**）直接利用有界双曲正切函数对 logits 封顶：
$$\mathrm{logits} \leftarrow \mathrm{soft\_cap} \cdot \tanh\!\left(\frac{\mathrm{logits}}{\mathrm{soft\_cap}}\right)$$
Gemma 2 对自注意力层取 $\mathrm{soft\_cap} = 50.0$，对最终 LM Head 输出层取 $\mathrm{soft\_cap} = 30.0$。

Slide 56 底部 **Table 4**（95% 置信区间 $\pm 0.1$）给出了各稳定性策略在 BF16 训练下的困惑度（Perplexity，越低越好）直接对照：

| 稳定性配置 | BF16 Perplexity ($\pm 0.1$) | 相对基线变化 | 系统与工程评估 |
| :--- | :---: | :---: | :--- |
| `bf16 baseline` | `11.19` | — | 高风险出现训练尖峰 |
| `soft_cap` | `11.24` | `+0.05`（略劣） | 需在注意力核内插入非线性 `tanh`，破坏标准 FlashAttention 固定流并拖慢吞吐 |
| `QK_norm_cap` | `11.00` | `-0.19` | 叠加 soft-cap 反而抵消部分 QK-Norm 收益 |
| `QK_FC_norm` | `10.87` | `-0.32` | 额外对全连接层归一化，无显著增量收益 |
| `QKV_norm` | `10.85` | `-0.34` | 与纯 QK-Norm 几乎持平 |
| **`QK_norm`** | **`10.84`** | **`-0.35`（最优）** | **最佳困惑度 + 完美兼容 FlashAttention-2/3，2025–2026 首选** |

---

## 8. 注意力架构演进：从算术强度推导 MQA/GQA 到混合交替注意力

大多数现代模型并未改写缩放点积注意力的基本形式，但围绕 **推理 KV Cache 访存墙** 与 **长上下文二次复杂度** 演化出两条主线（Slide 57）：（1）减少 KV 头的 **MQA / GQA / MLA**；（2）限制注意力范围的 **稀疏 / 滑动窗口（SWA）与混合交替注意力**（状态空间模型 SSM / Mamba / Gated DeltaNet 详见 [Lecture 4](../lec04-attention-moe/)）。

### 8.1 算术强度完整推导：为什么 Prefill 跑满 GPU，而 Decode 撞上内存墙？

![训练/Prefill 阶段注意力的计算量与访存量分解（Slide 58）](/assets/slides/lec03/slide-58.jpg)

设定统一符号（Slide 58）：$b$ 为批大小（batch size），$n$ 为序列长度（取 $n \le d$ 典型区间），$d = d_{\text{model}}$ 为隐藏维度，$h$ 为注意力头数，$k = d / h$ 为单头维度（`head_dim`）。

<div class="formula-card">
<div class="box-label">严格推导：训练/Prefill、MHA 增量解码、MQA 与 GQA 的算术强度公式</div>

**场景 1：并行训练 / Prefill 阶段（Slide 58）**

所有 $n$ 个 token 并行前向传播，权重矩阵仅从 HBM 加载一次即可复用于全部 $b \cdot n$ 个 token：
- **总算术量（FLOPs）**：投影矩阵乘 $O(b n d^2)$ + 注意力矩阵乘 $O(b n^2 d)$。在 $n \le d$ 区间内由 $O(b n d^2)$ 主导。
- **总访存量（Memory Accesses）**：读取输入激活 $X$（$O(b n d)$）+ 读写注意力 Softmax 矩阵（$O(b h n^2)$）+ 加载投影权重（$O(d^2)$），合计 $O(b n d + b h n^2 + d^2)$。
- **算术强度（AI = Compute / Memory）**：
  $$\mathrm{AI}_{\text{train}} = \frac{b n d^2}{b n d + b h n^2 + d^2} = \left(\frac{1}{d} + \frac{h n}{d^2} + \frac{1}{b n}\right)^{-1} = \left(\frac{1}{d} + \frac{n}{d k} + \frac{1}{b n}\right)^{-1}$$
  利用 $d = h k$，当 $n \sim d$ 时 $\frac{n}{dk} \sim \frac{1}{k} \gg \frac{1}{d}$，上式简化为 Slide 58 的核心表达式：
  $$\mathrm{AI}_{\text{train}} = O\!\left(\left(\frac{1}{k} + \frac{1}{b n}\right)^{-1}\right)$$
  由于典型 $k = 128$ 且 $bn \gg 10^3$，算术强度高达 $O(10^2)$，**GPU Tensor Core 处于高效计算受限状态**。

---

**场景 2：标准 MHA 增量解码（Autoregressive Decode with KV Cache，Slides 59–60）**

自回归生成必须逐 token 串行推进（$t = 1, 2, \dots, n$），无法跨时间步并行。为了避免重复计算历史 token 的 $K, V$，系统将其缓存在 HBM 中构成 **KV Cache**。核算生成完整 $n$ 步的累计开销：
- **总算术量**：第 $t$ 步投影 $O(b d^2)$ + 注意力 $O(b t d)$；对 $t = 1 \dots n$ 求和得 $O(b n d^2 + b n^2 d) = O(b n d^2)$（$n \le d$）。
- **总访存量（瓶颈爆发点！）**：在 **每一步 $t$**，都必须重新从 HBM 读入全部投影权重 $O(d^2)$，并扫描全部已缓存的 $t$ 步历史 KV Cache $O(b t d)$！对 $t = 1 \dots n$ 累加：
  $$\mathrm{Memory}_{\text{decode, MHA}} = \sum_{t=1}^{n} O(b t d + d^2) = O\!\left(b n^2 d + n d^2\right)$$
- **增量算术强度（Slide 60）**：
  $$\mathrm{AI}_{\text{decode, MHA}} = \frac{b n d^2}{b n^2 d + n d^2} = O\!\left(\left(\frac{n}{d} + \frac{1}{b}\right)^{-1}\right)$$
  **致命结论**：权重项 $\frac{1}{b}$ 可以通过增大并发批大小 $b$ 来摊薄；但 **KV Cache 项 $\frac{n}{d}$ 与批大小 $b$ 完全无关**（每个请求拥有独立的上下文历史）！在长上下文 $n > d$ 时，$\mathrm{AI} < 1$，GPU 绝大部分时间空等 HBM 搬运 KV Cache。

---

**场景 3：MQA（Multi-Query Attention，Shazeer 2019，Slide 61）**

保留 $h$ 个独立的 Query 头，但让所有 Query 头 **共享同一组 Key 和 Value 头**（维度从 $d = hk$ 骤降至 $k$）：
- 每步扫描的 KV Cache 从 $O(b t d)$ 锐减 **$h$ 倍** 至 $O(b t k)$；累计 $n$ 步总访存量降为 $O(b n d + b n^2 k + n d^2)$。
- **MQA 增量算术强度**：
  $$\mathrm{AI}_{\text{decode, MQA}} = \frac{b n d^2}{b n d + b n^2 k + n d^2} = O\!\left(\left(\frac{1}{d} + \frac{n}{d h} + \frac{1}{b}\right)^{-1}\right)$$
  原本不可化简的 $\frac{n}{d}$ 访存瓶颈被直接压缩为 $\frac{n}{dh}$（缩小 **$h\times$**，例如 32–64 倍），同时单卡可容纳的并发 Batch Size $b$ 同步扩大！

---

**场景 4：GQA（Grouped-Query Attention，Ainslie et al. 2023，Slide 62）**

MQA 与 MHA 的平滑折中：将 $h$ 个 Query 头划分为 $g$ 组（$1 < g < h$，典型如 $g = 8$，每 4–8 个 Query 共享 1 组 KV），KV Cache 体积与带宽按比例压缩 $h / g$ 倍：
$$\mathrm{AI}_{\text{decode, GQA}} = O\!\left(\left(\frac{1}{d} + \frac{n \cdot g}{d h} + \frac{1}{b}\right)^{-1}\right)$$
更进一步的前沿演进是 DeepSeek-V2/V3 提出的 **MLA（Multi-Head Latent Attention）**，通过低秩潜在向量压缩 KV Cache（详见 [Lecture 4](../lec04-attention-moe/)）。

</div>

### 8.2 MQA / GQA 的质量与吞吐权衡实证（Slides 62–63）

![MHA、GQA 与 MQA 结构拓扑对比](/assets/slides/lec03/slide-62.jpg)

1. **MQA 的轻微质量代价（Shazeer 2019，Billion-Word LM 基准 Table 3，Slide 63）**：

| 注意力方案 | 头数 $h$ | $d_k, d_v$ | $d_{\text{ff}}$（等参数补偿） | Dev Perplexity |
| :--- | :---: | :---: | :---: | :---: |
| **Multi-Head (MHA)** | 8 | 128 | 8192 | **`29.9`** |
| **Multi-Query (MQA)** | 8 | 128 | 9088 | **`30.2`**（仅 +0.3） |
| Multi-Head（缩减头/维） | 1 | 128 | 9984 | `31.2` |
| Multi-Head（缩减头/维） | 2 | 64 | 9984 | `31.1` |
| Multi-Head（缩减头/维） | 4 | 32 | 9984 | `31.0` |
| Multi-Head（缩减头/维） | 8 | 16 | 9984 | `30.9` |

可见 MQA 仅付出极小的 PPL 代价（`29.9 -> 30.2`），远优于简单削减注意力头数或单头维度。

2. **GQA 的零损帕累托最优（Ainslie et al., 2023，Slide 63）**：
   - 在 XXL 规模模型上，**GQA-XXL 几乎完全追平 MHA-XXL 的任务分数**（~`47.2`），而单样本推理耗时从 `~1.5 ms` 断崖式降至 `~0.3 ms`（几乎贴合 MQA-XXL 下限）；
   - 扫描分组数 $g \in \{1, 4, 8, 16, 32, 64\}$ 可见，在 **$g = 4$ 或 $g = 8$ 时推理耗时几乎与 MQA 持平**，直到 $g = 32, 64$ 才陡峭攀升至 MHA 水平。这正是 LLaMA-3、Qwen、Mistral、Gemma 普遍采用 **4–8 查询共享 1 组 KV** 的根本原因。

### 8.3 稀疏注意力、滑动窗口（SWA）与 2025–2026 混合交替架构

全局自注意力的 $O(n^2)$ 复杂度催生了早期结构化稀疏注意力（Child et al., 2019 的 Strided 与 Fixed Sparse Transformer，被 GPT-3、GPT-OSS 等借鉴，Slide 64）。而在 2025–2026 年，行业已收敛到一种更简洁高效的工程范式：**将“局部/线性注意力层”与“全局 Full Attention 层”按固定比例交替堆叠（Interleaved Hybrid Attention，Slides 65–66）**。

![Cohere Command A 3:1 交替滑动窗口（RoPE）与全局注意力（NoPE）架构](/assets/slides/lec03/slide-65.jpg)

![2025–2026 三大混合交替注意力代表：Gemma 4、OLMo 3 与 Qwen 3.5 / Qwen 3 Next](/assets/slides/lec03/slide-66.jpg)

| 前沿模型（2025–2026） | 交替比例（局部/线性 : 全局） | 局部 / 线性层设计 | 全局层设计 | 稳定性与关键超参亮点 |
| :--- | :---: | :--- | :--- | :--- |
| **Cohere Command A** | **3 : 1**（每第 4 层全局） | SWA + **RoPE**（专注短程局部依赖）+ GQA | Full Attention + **NoPE**（无位置编码，承载长程检索） | 并行块、无偏置 SwiGLU、共享输入/输出词表（`255k`） |
| **Gemma 4** | **4 : 1**（末层强制全局） | Local SWA | Global Attention：**p-RoPE**（仅旋转高频对）、**注意力维度 $2\times$**、**Keys = Values 共享**（`8 Queries / Key`） | GeGLU（`4×`）、QK-Norm + Soft-Capping、`262k` 词表 |
| **OLMo 3** | **3 : 1**（3/4 层 SWA） | SWA（窗口 `4,096` tokens） | Full Attention + **YaRN**（$\Theta_{\text{base}} = 5 \times 10^5$） | **Non-Residual Post-Norm**（仅作用于输出）、`z-loss = 10^{-5}`、梯度裁剪 `1.0`、Embedding 不加 WD |
| **Qwen 3.5 / Qwen 3 Next** | **3 : 1**（每组 3+1） | **3× Gated DeltaNet**（线性递归：Linear → Conv → L2 Norm → Gated Delta Rule → Zero-Centered RMSNorm + SiLU Output Gate）+ MoE | **1× Gated Attention**（Zero-Centered RMSNorm QK-Norm → **Partial RoPE** → SDPA + Sigmoid Output Gate）+ MoE | 将二次全局注意力压缩至 1/4 层数，大幅削减超长上下文 KV Cache |

（注：LLaMA 4 与 Gemma 3 同样采用了 SWA + Full 交替策略；关于 Gated DeltaNet、Mamba-2 等线性注意力与 MoE 路由原理，请继续阅读 [Lecture 4 注意力变体与 MoE](../lec04-attention-moe/)。）

---

## 9. 全讲总结：共识 vs 分歧与现代稠密模型参考配方

总结 Slide 67 的跨模型规律，现代 LLM 架构已经形成清晰的“稳态共识层”与“活跃创新层”：

| 维度 | 行业稳态共识（直接复用） | 仍存在显著差异 / 活跃演进区 |
| :--- | :--- | :--- |
| **归一化** | 绝不阻断主残差流；首选 **RMSNorm** + **QK-Norm** | Pre-Norm vs 分支出口 Post-Norm（OLMo 2/3）vs Sandwich Norm（Gemma 2/3） |
| **FFN 与偏置** | **无偏置线性层** + 门控激活（SwiGLU / GeGLU），硬件 `128/256` 对齐 | 扩张比在 `2.67×`（标准）至 `3.5×–4×`（过训练宽 FFN）间权衡；MoE 稀疏化 |
| **位置编码** | 淘汰加性绝对编码；普遍基于 **RoPE** 框架 | 大基频 $\Theta_{\text{base}}$ + YaRN vs **Partial RoPE**（Gemma 4 / Qwen 3.5）vs **SWA-RoPE + Full-NoPE**（Command A） |
| **注意力与拓扑** | **GQA**（4–8 查询共享 1 KV）；串行块为主；纵横比 `100–200` | **SWA/线性注意力 + Full Attention** 交替配比（3:1 / 4:1）、MLA 低秩压缩、共享 K=V |
| **词表与正则** | 丢弃预训练 Dropout；保留 **Weight Decay** 配合退火调度 | 单语 `32k–50k` vs 多语生产级 `100k–262k`；Cosine vs WSD；AdamW vs Muon |

<div class="takeaway">

**2025–2026 现代稠密 LLM 工程参考配方**：
`Pre-RMSNorm`（深层或易尖峰场景升级为分支出口 Post-Norm）+ `无偏置线性层` + `SwiGLU`（$d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}} \sim 3.5 d_{\text{model}}$ 并对齐 `128/256` 倍数）+ `GQA`（`4–8` 查询/KV 组）+ `QK-Norm` + `z-loss`（$10^{-5}\sim 10^{-4}$）+ `RoPE`（大基频 $\Theta_{\text{base}} \ge 5\times 10^5$，长上下文配合 SWA/Full 3:1 交替与 YaRN/p-RoPE）+ `纵横比 d_model/n_layer ≈ 128` + `无 Dropout + Weight Decay 0.1` + `WSD 调度 + AdamW / Muon`。

</div>

---

## 10. 深度推导与工程自测题

{% details 自测题 1：定量验证 Ivanov et al. (2023) 的硬件反常——为何仅占 0.17% FLOPs 的 LayerNorm 消耗了 25.5% 的运行时间？ %}

**题目**：设模型隐层维度 $d_{\text{model}} = 4096$，有效批 token 数 $B \cdot S = 4096$，精度为 BF16（`2 Bytes`）。在 NVIDIA H100 SXM（BF16 稠密峰值算力 `989 TFLOP/s`，HBM3 带宽 `3.35 TB/s`）上，分别估算：
1. 一次全连接投影 `X @ W`（$W \in \mathbb{R}^{4096 \times 4096}$）的算术强度（FLOP/Byte）；
2. 一次未融合朴素 `LayerNorm` 的算术强度与 HBM 访存总量，并解释为何切换为融合 `RMSNorm` 能带来显著端到端加速。

**详细解答**：

1. **计算 H100 Roofline 硬件拐点（Ridge Point）**：
   $$\mathrm{AI}_{\text{ridge}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ Byte/s}} \approx 295.2\text{ FLOP/Byte}$$
2. **线性投影 `X @ W`**：
   - 总 FLOPs：$2 \times 4096^3 \approx 1.374 \times 10^{11}\text{ FLOPs}$。
   - 理想分块复用下的 HBM 读写量（读 $X, W$、写 $Y$）：$3 \times 4096^2 \times 2\text{ B} \approx 1.007 \times 10^8\text{ Bytes}$。
   - 算术强度：$\mathrm{AI}_{\text{GEMM}} = \frac{2 \times 4096}{3 \times 2} \approx 1365\text{ FLOP/Byte} \gg 295.2$，完全处于 **计算受限区**，可跑满 Tensor Core。
3. **未融合的朴素 `LayerNorm`**：
   - 每元素涉及求均值、减均值平方、开方归一、乘 $\gamma$ 加 $\beta$，约 8–10 次标量 FLOPs；总 FLOPs $\approx 10 \times 4096^2 \approx 1.68 \times 10^8$，仅为单次 GEMM 的 **`0.12%`**。
   - 若未融合且分遍扫显存（读 $X$ 算均值、读 $X$ 算方差、读 $X,\gamma,\beta$ 写 $Y$），HBM 读写高达 $4 \times 4096^2 \times 2\text{ B} \approx 1.34 \times 10^8\text{ Bytes}$！
   - 算术强度：$\mathrm{AI}_{\text{LN}} \approx \frac{10}{8} = 1.25\text{ FLOP/Byte} \ll 295.2$（Slide 16 实测约 `3.5`）。
   - **本质原因**：虽然 GEMM 的算术量是 LayerNorm 的 **800 倍**，但两者的 HBM 数据搬运量却处于 **同一量级**（`101 MB` vs `134 MB`）！且 LayerNorm 只能跑在标量 CUDA Core 上并被 HBM 带宽死死卡住。换用单遍归约的 **RMSNorm** 并与前级 Residual Add 融合后，多次 HBM 往返压缩为单次读写，直接消除了大量访存空转时间。

{% enddetails %}

{% details 自测题 2：以 LLaMA-3 8B 为例，验证 SwiGLU 维度对齐与 GQA 对 Decode 算术强度的加速倍数 %}

**题目**：已知 LLaMA-3 8B 的核心配置：$d_{\text{model}} = 4096$，$n_{\text{heads}} = 32$，$d_{\text{head}} = 128$，$n_{\text{kv\_heads}} = 8$（GQA 分组），SwiGLU 隐层维度 $d_{\text{ff}} = 14336$。
1. 计算理论等参数维度 $\frac{8}{3} d_{\text{model}}$，并从过训练与张量并行（TP=8）两个维度解释为何实际选用 `14336` 而非 `11008`；
2. 在自回归增量解码阶段，设序列长度 $n = 8192$、批大小 $b = 16$，依据 Slides 60–62 的算术强度公式，定量计算采用 8-KV GQA 相比标准 32-头 MHA 带来的 Decode 算术强度提升倍数。

**详细解答**：

1. **SwiGLU 维度与 8-Way TP 对齐分析**：
   - 理论等参数值为 $\frac{8}{3} \times 4096 = 10922.67$，向上对齐至 256 倍数为 $11008 = 43 \times 256$（LLaMA-1 7B 所采用）。
   - LLaMA-3 8B 主动扩张至 $d_{\text{ff}} = 14336 = 3.5\,d_{\text{model}}$：一方面在 `15T` Token 极度过训练下，适度加宽 FFN 比增加层数更能低延迟地提升知识存储容量；另一方面 $14336 = 112 \times 128$，在 **8-way 张量并行（TP=8）** 下每卡分片恰好为 $14336 / 8 = 1792 = 14 \times 128$，仍然严格满足 GPU Tensor Core 的 **128 对齐**（而 $11008 / 8 = 1376$ 仅能 32 对齐，不能 128 对齐！）。
2. **Decode 算术强度定量对比**：
   - **标准 MHA**（$g = h = 32$）：
     $$\mathrm{AI}_{\text{MHA}} \sim \left(\frac{n}{d} + \frac{1}{b}\right)^{-1} = \left(\frac{8192}{4096} + \frac{1}{16}\right)^{-1} = \left(2 + 0.0625\right)^{-1} \approx 0.485$$
     此时 KV Cache 项 $\frac{n}{d} = 2$ 比权重项 $\frac{1}{b} = 0.0625$ 大 32 倍，完全主导瓶颈。
   - **8-KV GQA**（$g = 8$，压缩比 $h/g = 4$）：
     $$\mathrm{AI}_{\text{GQA}} \sim \left(\frac{n \cdot g}{d \cdot h} + \frac{1}{b}\right)^{-1} = \left(\frac{8192}{4 \times 4096} + \frac{1}{16}\right)^{-1} = \left(0.5 + 0.0625\right)^{-1} \approx 1.778$$
   - **结论**：仅改变注意力头共享结构，单步 Decode 的算术强度直接提升 $1.778 / 0.485 \approx \mathbf{3.67\times}$；更重要的是，单卡显存可并发容纳的 Batch Size $b$ 也随之扩大 $4\times$，进一步摊薄权重读取项 $\frac{1}{b}$。

{% enddetails %}

{% details 自测题 3：严格推导 RoPE 相对位置不变性，并计算不同基频 Θ_base 下的临界波长 %}

**题目**：给定二维实向量 $q = (q_1, q_2)^T$（位于位置 $m$）与 $k = (k_1, k_2)^T$（位于位置 $n$），旋转角速度为 $\theta$。
1. 直接用矩阵乘法和三角函数恒等式验证 $(R(m\theta)q)^T (R(n\theta)k) = q^T R((n-m)\theta) k$；
2. 已知 $d_{\text{head}} = 128$，对比 $\Theta_{\text{base}} = 10{,}000$ 与 OLMo 3 采用的 $\Theta_{\text{base}} = 5 \times 10^5$ 下最高频与最低频分量的空间波长 $\lambda_k = 2\pi / \theta_k$，并解释为何长上下文扩展必须增大 $\Theta_{\text{base}}$ 或改用 YaRN / Partial RoPE。

**详细解答**：

1. **直接矩阵验证**：
   $$\begin{aligned}
   R(m\theta)^T R(n\theta) &= \begin{pmatrix} \cos m\theta & \sin m\theta \\ -\sin m\theta & \cos m\theta \end{pmatrix} \begin{pmatrix} \cos n\theta & -\sin n\theta \\ \sin n\theta & \cos n\theta \end{pmatrix} \\
   &= \begin{pmatrix} \cos m\theta \cos n\theta + \sin m\theta \sin n\theta & -\cos m\theta \sin n\theta + \sin m\theta \cos n\theta \\ -\sin m\theta \cos n\theta + \cos m\theta \sin n\theta & \sin m\theta \sin n\theta + \cos m\theta \cos n\theta \end{pmatrix} \\
   &= \begin{pmatrix} \cos(n-m)\theta & -\sin(n-m)\theta \\ \sin(n-m)\theta & \cos(n-m)\theta \end{pmatrix} = R\!\left((n-m)\theta\right)
   \end{aligned}$$
   左右分别乘以 $q^T$ 与 $k$ 即得 $(R(m\theta)q)^T (R(n\theta)k) = q^T R((n-m)\theta) k$，严格不含任何绝对位置交叉项。
2. **临界波长核算**：
   第 $k$ 对维度的波长为 $\lambda_k = 2\pi \cdot \Theta_{\text{base}}^{2(k-1)/128}$（$k = 1, \dots, 64$）：
   - **最高频（$k = 1$）**：无论 $\Theta_{\text{base}}$ 取何值，$\lambda_1 = 2\pi \approx 6.28\text{ tokens}$，保留最高局部词序分辨率。
   - **最低频（$k = 64$，指数 $126/128 = 0.984375$）**：
     - $\Theta_{\text{base}} = 10{,}000$ 时：$\lambda_{64} = 2\pi \times 10000^{0.984375} \approx 54{,}410\text{ tokens}$；
     - $\Theta_{\text{base}} = 500{,}000$ 时：$\lambda_{64} = 2\pi \times (5\times 10^5)^{0.984375} \approx 2{,}558{,}900\text{ tokens}$（拉长近 $47\times$）。
   - **长上下文失效与修复**：当预训练窗口为 `4096` 时，低频分量在训练期间只经历过 $[0, 2\pi)$ 中的极窄相位角。若直接外推至 `64K–128K`，中低频维度将进入未见过的 OOD 相位区间，导致注意力分数崩溃。调大 $\Theta_{\text{base}}$（ABF）能压缩低频角速度，配合 **YaRN**（分段波长缩放）或 **Partial RoPE**（保留不旋转语义通道）即可在极少长上下文退火步数下平滑扩展窗口。

{% enddetails %}

{% details 自测题 4：为什么 OLMo 2/3 选择 Non-Residual Post-Norm + QK-Norm + z-loss，而非单独使用 Logit Soft-Capping？ %}

**题目**：综合第 2 节与第 7 节的数学机理与 Slide 56 的 Table 4 实验结果，分析以下两个工程设计决策：
1. 为什么 OLMo 2/3 将归一化放在子层分支出口（$x_{l+1} = x_l + \mathrm{RMSNorm}(F_l(x_l))$）能同时避开 Post-LN 的梯度衰减与 Pre-LN 的深层激活爆炸？
2. 为什么 2025–2026 主流开源模型普遍选择 `QK-Norm + z-loss` 组合，而不是单独采用 `Logit Soft-Capping`？

**详细解答**：

1. **Non-Residual Post-Norm 的双重数学收益**：
   - **反向传播**：由于外层依然是纯加法 $x_{l+1} = x_l + \tilde{F}_l(x_l)$，反向求导保留了完整恒等项 $I$，梯度直达底层，彻底消除了 Post-LN 连乘 $J_{\mathrm{LN}}$ 导致的指数衰减。
   - **前向传播**：子层输出 $F_l(x_l)$ 在并入主残差流 **之前** 经过 $\mathrm{RMSNorm}$ 强制重标定，无论某个 Attention 或 MLP 子层内部产生多大的瞬时激活尖峰，汇入主干的增量范数始终被锁死在 $O(\sqrt{d_{\text{model}}}\|\gamma\|)$，避免了 Pre-LN 中异常激活直接污染主残差流的连锁失稳。
2. **`QK-Norm + z-loss` 优于单独 `Logit Soft-Capping` 的三大原因**：
   - **收敛质量更优**：Slide 56 Table 4 显示，纯 `soft_cap` 使 BF16 困惑度从基线 `11.19` 略微恶化至 `11.24`，而 `QK_norm` 将困惑度显著改善至 **`10.84`**（领先 `0.40` PPL）；
   - **硬件内核友好**：`soft_cap` 要求在注意力分数矩阵写入或 Softmax 前插入逐元素非线性 `tanh`，打破 FlashAttention-2/3 的标准计算管线并降低 MFU；而 `QK-Norm` 仅作用于 $O(B S d)$ 规模的 Q/K 向量（而非 $O(B h S^2)$ 的注意力矩阵），计算与访存开销可忽略；
   - **职责解耦**：`QK-Norm` 负责锁死所有中间层注意力 Softmax 的输入范数，`z-loss`（如 OLMo 3 取 $10^{-5}$）负责锚定顶层输出词表 Softmax 的 $\log Z(x) \approx 0$，两处 Softmax 数值风险被无损根除。

{% enddetails %}
