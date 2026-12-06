本精学指南面向系统工程与算法双重视角，对 Lecture 3（*Transformer 核心架构设计与超参数经验规律*）进行深度拆解。相比于逐页对照幻灯片，本页重点补全课堂上被浓缩的**梯度方差推导、内存带宽与算子融合账本、SwiGLU 参数等价性与 Tensor Core 维度对齐、RoPE $SO(2)$ 李群旋转谱分析**，以及与现代 2025–2026 模型紧密相关的 **QK-Norm、WSD 学习率调度与 Muon vs AdamW 优化器协同机制**。

## 1. 全栈定位：为什么架构微调决定训练稳定性与推理上限

在 CS336 的完整系统栈中，Lecture 3 处于**算法原语（L01–L02）**与**底层硬件/分布式扩展（L05–L11）**的枢纽位置：
- **向下约束硬件利用率**：激活函数是否支持矩阵合并（如 SwiGLU 融合 `gate_proj` 与 `up_proj`）、维度是否为 `64/128/256` 的整数倍、归一化层是否消除两遍归约，直接决定 GPU Tensor Core 的 MFU（Model FLOPs Utilization）与 HBM 带宽压力。
- **向上决定长上下文与推理吞吐**：GQA 分组数与混合滑动窗口（SWA）决定 Decode 阶段的算术强度下界；RoPE 旋转频率基数与 QK-Norm 决定模型在 $10^5$ 级上下文及 FP8/BF16 低精度下的数值稳定性。

### 现代 Decoder Block 数据流总览（Llama / Qwen / OLMo 2–3 / DeepSeek 通用范式）

```text
输入隐状态 X_l  [shape: (B, S, d_model)]  <=== 主残差流（无 Norm 阻断的恒等通道）
   │
   ├──────────────────────────────────────────────────────────────────────┐
   ▼                                                                      │
[Pre-RMSNorm]  y = x / sqrt(mean(x^2)+eps) * gamma  (仅 1 次 sum-of-sq)    │
   │                                                                      │
   ├──> W_Q (d_model -> h_q * d_head) ──> [可选 QK-Norm] ──> [RoPE(SO(2))] ─┐
   ├──> W_K (d_model -> h_kv * d_head) ─> [可选 QK-Norm] ──> [RoPE(SO(2))] ─┼─> GQA/SWA
   └──> W_V (d_model -> h_kv * d_head) ─────────────────────────────────────┘   Attention
                                                                              │
   ┌──────────────────────────────────────────────────────────────────────────┘
   ▼
[W_O 投影] ──> [可选分支内 Post-Norm (OLMo 2 / Gemma 2)] ──> (+) <──────────┘
   │                                                          ▲
   │  H_l = X_l + AttnBranch(X_l)                             │ (纯加法残差流)
   ├──────────────────────────────────────────────────────────┴───────────┐
   ▼                                                                      │
[Pre-RMSNorm]                                                             │
   │                                                                      │
   ├──> W_gate (d_model -> d_ff) ──> SiLU(x) ─┐                           │
   └──> W_up   (d_model -> d_ff) ─────────────┴─> (逐元素乘 ⊗) ──> W_down │
                                                                     │    │
   ┌─────────────────────────────────────────────────────────────────┘    │
   ▼                                                                      │
[可选分支内 Post-Norm] ──────────────────────────────────────────> (+) <──┘
   │
   ▼
输出隐状态 X_{l+1}  ──> ... ──> [Final RMSNorm] ──> [LM Head] ──> Softmax (+ z-loss)
```

---

## 2. Pre-Norm vs Post-Norm vs Sandwich/Peri-Norm：梯度范数与残差通路稳定性

![Pre-Norm 与 Post-Norm 结构与公式对比](/assets/slides/lec03/slide-10.jpg)

### 2.1 数学推导：为什么 Post-Norm 必须 Warmup，而 Pre-Norm 天然稳定？

考虑一个 $L$ 层的残差网络。设第 $l$ 层的变换函数为 $F_l(\cdot)$，损失函数为 $\mathcal{L}$。

1. **Post-Norm 的梯度指数衰减与层间失衡**：
   在 Post-LN 中，主干状态每次更新后都要经过一次非线性归一化：
   $$x_{l+1} = \mathrm{LN}\!\left(x_l + F_l(x_l)\right)$$
   设第 $l$ 层输入协方差尺度为 $\|x_l\|_2 \approx \sigma_l$，由于残差分支与主干近似正交叠加，$\mathrm{Var}(x_l + F_l(x_l)) \approx \mathrm{Var}(x_l) + \mathrm{Var}(F_l(x_l))$。当经过层归一化 $\mathrm{LN}(z) = \frac{z}{\sigma_z}$ 时，其 Jacobian 矩阵引入一个缩减因子 $\frac{1}{\sqrt{1 + c_l}}$（通常每个子层使方差缩放约 $1/2$）。从顶层 $L$ 反向传播到第 $l$ 层的梯度满足：
   $$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \prod_{k=l}^{L-1} J_{\mathrm{LN}, k} \left(I + \frac{\partial F_k}{\partial x_k}\right)$$
   由于 $\prod_{k=l}^{L-1} J_{\mathrm{LN}, k}$ 的特征值随 $(L - l)$ 呈**指数级衰减**（每经过 1 层有 Attention 与 FFN 两次 Post-LN，梯度模长近似乘以 $(1/\sqrt{2})^2 = 1/2$ 级别的缩减），导致**底层参数（如 Layer 1）在初始化时获得的梯度远小于顶层（Layer $L$）**（见 Xiong et al., 2020 的柱状图）。若此时直接施加大步长优化，顶层权重剧烈震荡并引发全局梯度尖峰，训练立刻发散，因此 Post-LN **强依赖学习率 Warmup**。

2. **Pre-Norm 的恒等梯度高速公路（无 Warmup 稳定）**：
   在 Pre-LN 中，归一化仅作用于分支输入，主残差流没有任何乘性缩放：
   $$x_L = x_l + \sum_{k=l}^{L-1} F_k(\mathrm{LN}(x_k))$$
   对 $x_l$ 求偏导直接展开为：
   $$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \left( I + \sum_{k=l}^{L-1} \frac{\partial F_k(\mathrm{LN}(x_k))}{\partial x_l} \right)$$
   其中的**恒等项 $I$ 直接把顶层梯度无衰减地传递到任意浅层**！同时由于每个分支输入均经过 $\mathrm{LN}(x_k)$ 归一化，其输入方差恒定为 $O(1)$，不随层数深度增长而膨胀，因而各层参数梯度期望保持一致，无需 Warmup 即可稳定启动且能承受更高的峰值学习率。

3. **Pre-Norm 的隐忧与 Sandwich / Peri-Norm（Gemma 2 / Grok / OLMo 2）的诞生**：
   Pre-Norm 虽然保护了梯度，但主干向量自身的方差会随层数线性累加：$\mathrm{Var}(x_l) \approx O(l)$。到极深层（如 80–128 层）时，分支输出 $F_l(\mathrm{LN}(x_l))$ 的相对贡献 $\frac{1}{\sqrt{l}}$ 变小，产生“深层表征退化（representation collapse）”；同时分支输出偶发的异常大激活会直接污染主残差流。
   为此，现代 2024–2026 模型衍生出两种改进范式：
   - **Sandwich Norm / Double Non-Residual Norm（Grok、Gemma 2）**：
     $$x_{l+1} = x_l + \mathrm{RMSNorm}_{\text{post}}\!\left(F_l(\mathrm{RMSNorm}_{\text{pre}}(x_l))\right)$$
     既保留了主干恒等通道 $x_l + (\cdots)$，又用分支出口的 $\mathrm{RMSNorm}_{\text{post}}$ 锁死进入主干的激活幅值。
   - **Non-Residual Post-Norm（OLMo 2 / OLMo 3）**：
     $$x_{l+1} = x_l + \mathrm{RMSNorm}_{\text{post}}\!\left(F_l(x_l)\right)$$
     完全去掉分支入口 Norm，仅在分支输出汇入残差前做归一化（Peri-Norm），在梯度通路与激活尺度控制之间取得更优平衡。

| 归一化拓扑 | 残差恒等通路 | 跨层梯度稳定性 | 深层激活尺度控制 | Warmup 依赖 | 代表模型 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Post-Norm** | 被 Norm 阻断 | 浅层梯度指数衰减 | 强（每层强制压回） | 极强（无则易炸） | Original Transformer, BERT, OPT-350M |
| **Pre-Norm** | 完整恒等直通 | 各层梯度均匀 | 弱（方差随深度线性累积） | 低（可无 Warmup） | GPT-2/3, LLaMA 1/2/3, Qwen 1/2 |
| **Sandwich Norm** | 完整恒等直通 | 均匀且可控 | 强（分支出口锁幅值） | 低 | Grok, Gemma 2 |
| **Non-Residual Post-Norm** | 完整恒等直通 | 均匀且可控 | 强（仅分支出口归一化） | 低 | OLMo 2, OLMo 3 |

<div class="callout" markdown="1">
<strong>系统与数值双视角结论：</strong>永远不要在主残差累加路径上串联任何缩放/归一化算子。Pre-Norm 是安全基线；在百层以上或 FP8/BF16 易发生激活尖峰的模型中，推荐在分支出口增加受约束的 <code>RMSNorm_post</code>（Sandwich 或 Non-Residual Post-Norm）以同时锁住梯度与激活量级。
</div>

---

## 3. LayerNorm vs RMSNorm：为什么 0.17% 的 FLOPs 决定了 25.5% 的运行时间？

![LayerNorm vs RMSNorm 算子运行时间与算术强度剖析](/assets/slides/lec03/slide-16.jpg)

### 3.1 从 Roofline 与硬件内存事务理解 RMSNorm 的 90%+ 加速潜力

在 Lecture 2 与 Slide 15–16 中，我们看到一个看似反直觉的现象（Ivanov et al., 2023）：
- 矩阵乘（Tensor Contraction）占整网 **99.80% FLOPs**，却只占 **61.0% Runtime**；
- 统计归一化（LayerNorm）仅占 **0.17% FLOPs**，却吞噬了 **25.5% Runtime**！

原因在于 GPU 的**算术强度（Arithmetic Intensity, AI = FLOPs / Bytes）**与 H100/A100 的 Roofline 拐点（H100 BF16 约 $989\text{ TFLOPS} / 3.35\text{ TB/s} \approx 295\text{ FLOP/Byte}$）：
- `MHA` 矩阵乘的算术强度高达 $153$，接近计算受限区；
- 而 `LayerNorm` 的算术强度仅有 $3.5$，处于**极度受限的内存带宽区（Memory-Bandwidth Bound）**！

分析一条长度为 $d_{\text{model}}$ 的 BF16 向量 $x$ 在未融合（unfused）与融合（fused）CUDA Kernel 下的 HBM 读写次数：
1. **标准 LayerNorm**：
   $$y = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta, \quad \mu = \frac{1}{d}\sum_{i=1}^d x_i, \quad \sigma^2 = \frac{1}{d}\sum_{i=1}^d (x_i - \mu)^2$$
   - 若以朴素多核实现（未融合）：第 1 遍读 $x$ 求 $\mu$；第 2 遍读 $x$ 求 $\sigma^2$；第 3 遍读 $x, \gamma, \beta$ 并写回 $y$ —— 高达 **4 次全张量 HBM 事务**，加上同步栅栏（barrier）与 kernel launch 开销，以及两份仿射权重 $(\gamma, \beta)$ 的读取。
   - 即便采用 Welford 在线单遍算法（Single-pass Welford）或融合 Kernel，计算均值 $\mu$ 与方差 $\sigma^2$ 仍需要更多的寄存器与 Warp Shuffle 归约指令，且需要维护 $\beta$ 的读写与梯度累积。
2. **RMSNorm（移除均值中心化与偏置 $\beta$）**：
   $$y = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$
   - **消除均值归约 Pass**：仅需一次 `sum(x^2)` 归约（单次 Warp/Block Reduce），无需减去均值再求平方差；
   - **消除偏置参数 $\beta$**：少加载并更新一份参数张量与优化器状态；
   - **极易与前一层残差相加（Residual Add）融合**：在一个 Triton / CUDA Kernel 内完成 `h = x + branch_out; rms = rsqrt(mean(h^2) + eps); y = h * rms * gamma`，将原本“Residual Add + Dropout + LayerNorm”三次独立的 HBM 往返压缩为**单次读写**。在优化良好的融合算子库（如 Apex / FlashInfer / Triton）中，归一化阶段本身的延迟可削减至原来的 **10% 左右（即 90%+ 加速）**，从而使整网端到端 `step/s` 在 Narang et al. (2020) 中直接提升 $5.1\%$（3.50 $\to$ 3.68 step/s），且精度更优。

---

## 4. SwiGLU 门控 MLP：$d_{\text{ff}} = \frac{8}{3} d_{\text{model}}$ 等价性证明与 BF16 硬件对齐

### 4.1 严格参数量与 FLOPs 等价性证明

对比两种无偏置前馈网络（输入形状 $(B, S, d)$，令 $d = d_{\text{model}}$）：

1. **标准 2 矩阵 FFN（ReLU / GeLU）**：
   $$\mathrm{FFN}_{\text{std}}(x) = \sigma(xW_1)W_2, \quad W_1 \in \mathbb{R}^{d \times d_{\text{ff}}^{\text{std}}}, \quad W_2 \in \mathbb{R}^{d_{\text{ff}}^{\text{std}} \times d}$$
   - 总参数量：
     $$P_{\text{std}} = 2 \cdot d \cdot d_{\text{ff}}^{\text{std}}$$
   - 按行业标准取 $d_{\text{ff}}^{\text{std}} = 4d$，则单层 FFN 参数量为 $8d^2$，前向矩阵乘算力为 $2 \cdot (B S) \cdot (8d^2) = 16 BS d^2\text{ FLOPs}$。

2. **门控 3 矩阵 FFN（SwiGLU / GeGLU）**：
   $$\mathrm{FFN}_{\text{SwiGLU}}(x) = \left(\mathrm{SiLU}(xW_{\text{gate}}) \otimes (xW_{\text{up}})\right) W_{\text{down}}$$
   其中 $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d \times d_{\text{ff}}^{\text{glu}}}$，$W_{\text{down}} \in \mathbb{R}^{d_{\text{ff}}^{\text{glu}} \times d}$。
   - 总参数量：
     $$P_{\text{glu}} = 3 \cdot d \cdot d_{\text{ff}}^{\text{glu}}$$
   - 前向矩阵乘算力（忽略低阶的 $\mathrm{SiLU}$ 与 $\otimes$ 逐元素算子）为 $2 \cdot (BS) \cdot (3 d \cdot d_{\text{ff}}^{\text{glu}})$。

3. **等参数 / 等 FLOPs 求解 $d_{\text{ff}}^{\text{glu}}$**：
   令 $P_{\text{glu}} = P_{\text{std}}$：
   $$3 \cdot d \cdot d_{\text{ff}}^{\text{glu}} = 2 \cdot d \cdot (4d) = 8d^2 \implies d_{\text{ff}}^{\text{glu}} = \frac{8}{3} d_{\text{model}} \approx 2.6667\, d_{\text{model}}$$
   此时 SwiGLU 的权重参数量与矩阵乘 FLOPs 与 $4d$ 标准 FFN **完全相等**，但多出了一个双线性交互门控结构（相当于额外提升了非线性表达容量），因此在 Shazeer (2020) 与 Narang et al. (2020) 的等算力对比中实现稳定超越。

### 4.2 工程关键：为什么实际模型的 $d_{\text{ff}}$ 从不设为精确的 $\lfloor \frac{8}{3} d_{\text{model}} \rfloor$？

如果直接按 $\frac{8}{3}$ 计算：
- 对于 LLaMA-1 7B（$d_{\text{model}} = 4096$）：$\frac{8}{3} \times 4096 = 10922.67 \approx 10923$（奇数！）。
- 如果把 `10923` 交给 GPU 的 BF16 Tensor Core（如 `mma.sync.aligned.m16n8k16` 或 cuBLAS/CUTLASS 的 `128x128` / `256x128` 分块矩阵乘），非对齐的维度会触发**尾部 Tile 填充、无法使用 `128-bit`（8 个 BF16）向量化 `ld.global.v4` 访存指令**，造成严重带宽降级与 Wave 量化浪费！

因此，所有工业级模型都会把 $\frac{8}{3} d_{\text{model}}$ **向上对齐到 64、128 或 256 的整数倍**：
- **LLaMA-1 7B**（$d_{\text{model}} = 4096$）：$10922.67 \xrightarrow{\text{对齐 } 256} 11008 = 43 \times 256$（实际比值 $11008 / 4096 = 2.6875$，这正是 Slide 38 表中 `2.68` 的来历！）。
- **LLaMA-1 65B / DeepSeek 67B**（$d_{\text{model}} = 8192$）：$\frac{8}{3} \times 8192 = 21845.33 \xrightarrow{\text{对齐 } 256} 22016 = 86 \times 256$（比值 `2.6875`）。
- **Qwen 14B**（$d_{\text{model}} = 5120$）：$\frac{8}{3} \times 5120 = 13653.33 \xrightarrow{\text{对齐 } 128} 13696 = 107 \times 128$（比值 `2.675`）。
- **张量并行（TP）合并优化**：工程实现中通常把 $W_{\text{gate}}$ 和 $W_{\text{up}}$ 沿列方向拼接为一个形状为 $(d_{\text{model}}, 2 d_{\text{ff}})$ 的大权重矩阵 $W_{\text{gate\_up}}$，只需**单次 GEMM**（提高算术强度与 L2 缓存复用），随后 split 进一个融合的 `SiLU_and_Mul` Triton 内核计算结果。

---

## 5. RoPE ($SO(2)$ 旋转)、QK-Norm、WSD 与 Muon/SOAP

![RoPE 块对角旋转矩阵形式](/assets/slides/lec03/slide-34.jpg)

### 5.1 RoPE 的 $SO(2)$ 正交性、频率谱与长上下文外推衰减

对于第 $j$ 个二维坐标对（$j \in \{0, 1, \dots, d_{\text{head}}/2 - 1\}$），定义基频角速度为：
$$\theta_j = \Theta_{\text{base}}^{-2j / d_{\text{head}}}, \quad \text{（原始论文 }\Theta_{\text{base}} = 10{,}000\text{）}$$
第 $m$ 个位置的二维旋转块 $R(m\theta_j) \in SO(2)$ 为：
$$R(m\theta_j) = \begin{pmatrix} \cos(m\theta_j) & -\sin(m\theta_j) \\ \sin(m\theta_j) & \cos(m\theta_j) \end{pmatrix}$$
利用 $SO(2)$ 的群同态性质 $R(\alpha)^T R(\beta) = R(\beta - \alpha)$，Query（位置 $m$）与 Key（位置 $n$）的内积严格满足：
$$\left(R_{\Theta, m}\, q\right)^T \left(R_{\Theta, n}\, k\right) = q^T R_{\Theta, m}^T R_{\Theta, n}\, k = q^T R_{\Theta, n - m}\, k$$
内积**纯粹是语义向量 $(q, k)$ 与相对距离 $(n - m)$ 的函数**，彻底消除了加性正弦编码中的交叉项。

**频率谱与外推衰减特性（Frequency Spectrum & Extrapolation Decay）**：
- **高频分量（$j \approx 0$，$\theta_0 = 1$ rad/token）**：波长仅 $\sim 2\pi \approx 6.28$ 个 token，对局部词序极度敏感，旋转相位快速震荡并导致远距离点积均值趋向零衰减（长程衰减效应）。
- **低频分量（$j \approx d_{\text{head}}/2 - 1$，$\theta_j \approx 10^{-4}$ rad/token）**：波长高达 $\sim 62{,}832$ 个 token，相位变化极其缓慢，主要承载长程语义依赖。
- **为什么长上下文模型要把 $\Theta_{\text{base}}$ 从 $10{,}000$ 调大到 $500{,}000 \sim 1{,}000{,}000$（如 LLaMA 3 / OLMo 3 / Qwen），或使用 YaRN / Partial RoPE？**
  当上下文长度 $L_{\text{ctx}}$ 超过低频分量波长的一半时，低频分量在预训练窗口之外会出现**未曾见过的角度分布（OOD 相位）**，导致注意力分数急剧崩溃。调大 $\Theta_{\text{base}}$（ABF, Adjusted Base Frequency）或使用 **YaRN**（按频率波长分段插值，保留高频不缩放、对低频做波长插值）能防止外推坍塌；而 **Partial RoPE（p-RoPE，如 Gemma 4、Qwen 3.5）** 只对前 $25\%\sim 50\%$ 的高/中频维度旋转，将剩余维度留作纯粹的位置无关语义通道（类似隐式 NoPE），兼顾短程精确定位与长程泛化。

### 5.2 Softmax 数值稳定三件套：QK-Norm、z-loss 与 Soft-Capping

1. **QK-Norm（Dehghani et al., 2023；DCLM、OLMo 2/3、Gemma 2/4、Qwen 3）**：
   $$\tilde{q}_h = \mathrm{RMSNorm}(q_h), \quad \tilde{k}_h = \mathrm{RMSNorm}(k_h), \quad \text{AttentionScore} = \frac{\tilde{q}_h \tilde{k}_h^T}{\sqrt{d_{\text{head}}}}$$
   **物理机理**：在传统注意力中，若某些异常权重不断放大 $\|q_h\|_2$ 或 $\|k_h\|_2$，注意力 logits $s_{ij} \propto \|q\|\|k\| \cos\theta$ 会急剧膨胀，使 $\mathrm{softmax}$ 退化为近似 `one-hot`（注意力熵坍塌），梯度随之锁死并在 BF16（尾数仅 7 bit、指数 8 bit）下诱发尖峰爆炸。QK-Norm 在点积前强制把每个头（或整个投影）的向量范数稳定在 $\sqrt{d_{\text{head}}} \cdot \|\gamma\|$ 量级，从源头上封死了注意力 logits 爆炸，且在 Slide 56 消融表中将 PPL 从 `11.19` 降至 `10.84`。
2. **z-loss（PaLM、OLMo 2/3）**：
   输出层交叉熵 $\mathcal{L}_{\text{CE}} = \log Z(x) - U_{y}(x)$ 对所有 logits 整体平移不变。加入辅助损失 $\mathcal{L}_z = 10^{-4} \log^2 Z(x)$（其中 $Z(x) = \sum_{v=1}^{|V|} e^{U_v(x)}$）能将 $\log Z(x)$ 锚定在 $0$ 附近，阻止最终层权重无界漂移导致指数溢出。
3. **Logit Soft-Capping（Gemma 2）**：
   通过 $\mathrm{soft\_cap} \cdot \tanh(\mathrm{logits}/\mathrm{soft\_cap})$ 硬性封顶 logits。尽管数值安全，但它在注意力内核中要求在写入或缩放前插入非线性 `tanh`，会破坏标准 FlashAttention-2/3 的固定计算流并降低吞吐（且 PPL 略逊于纯 QK-Norm），因此 2025–2026 年主流模型（如 OLMo 3、Qwen 3）更多直接选用 **QK-Norm + z-loss**。

### 5.3 优化动力学延伸：Weight Decay、WSD 学习率调度与 Muon vs AdamW

![GQA 与 MQA 结构对比](/assets/slides/lec03/slide-62.jpg)

结合 Slide 50 关于正则化动力学的核心洞察，当代大模型训练配方（2024–2026）在优化器与学习率调度上完成了两项关键演进：

1. **WSD 学习率调度（Warmup-Stable-Decay，MiniCPM / DeepSeek-V3 / OLMo 2–3）**：
   - 传统 **Cosine Decay** 必须提前写死总训练步数 $T_{\max}$：若在 $0.7 T_{\max}$ 处停止，模型尚未完成充分衰减（损失偏高）；若想继续追加训练（Continual Pretraining），学习率已归零无法重启。
   - **WSD（预热-恒定-衰减）** 将训练拆分为三段：
     - **Warmup**：线性升温至峰值 $\eta_{\max}$；
     - **Stable（高原期）**：在 $\eta_{\max}$ 上长期稳定运行（配合适当的 Weight Decay $\lambda_{\mathrm{WD}}$ 控制权重范数处于稳态，防止过早收敛），随时可以保存“未退火主干检查点（Base Checkpoint）”继续扩展数据量；
     - **Decay（退火期）**：在最后 $10\%\sim 20\%$ 算力预算内快速线性或反平方根衰减至接近 0（常配合高质量数据做 Mid-training 退火），在**任何时刻终止都能获得与完整 Cosine 调度相当甚至更优的最终损失**。

2. **AdamW vs Muon（MomentUm Orthogonalized by Newton-Schulz）与 SOAP**：
   - **AdamW** 对每个标量参数维护一阶矩 $m_t$ 与二阶矩 $v_t$（相当于对角矩阵预条件器），需要额外保存两份 FP32 状态（$8\text{ Bytes/param}$）。它对各坐标独立缩放，但无法修正同一个二维权重矩阵行/列方向之间的病态曲率耦合。
   - **SOAP（Shampoo with Adam in Preconditioner's eigenbasis）**：在二阶统计矩阵的特征空间内运行 Adam，近似全矩阵预条件，收敛步数明显少于 AdamW，但维护 Kronecker 因子矩阵与特征分解的显存/算力开销较大。
   - **Muon（Jordan et al., 2024；已被 Kimi K2、Moonlight 等 2025–2026 前沿模型大规模采用）**：
     针对 Transformer 中的**二维隐藏层权重矩阵 $W \in \mathbb{R}^{m \times n}$**（Attention $Q,K,V,O$ 与 MLP 矩阵），先计算动量矩阵 $M_t = \mu M_{t-1} + G_t$，然后不维护二阶矩 $v_t$，而是直接通过 $K=5$ 步**牛顿-舒尔茨（Newton-Schulz）矩阵迭代**将其近似正交化为最接近的半正交矩阵（即提取矩阵符号函数 $\mathrm{msign}(M_t) = U V^T$，令所有非零奇异值归一）：
     $$X_0 = \frac{M_t}{\|M_t\|_F}, \quad X_{k+1} = a X_k + b (X_k X_k^T) X_k + c (X_k X_k^T)^2 X_k$$
     - **系统收益**：完全省去二阶矩 $v_t$ 显存（优化器状态减半），且迭代纯由高算术强度的 `BF16` 矩阵乘组成，完美契合 GPU Tensor Core；
     - **优化收益**：将更新步在谱范数（Spectral Norm）意义下等尺度地分配给所有奇异方向，配合与参数矩阵尺寸相关的学习率缩放（如 $\sqrt{\max(m, n)/m}$）以及 Weight Decay，在同等训练 Token 下通常取得显著优于 AdamW 的样本效率（Embedding 与 1D RMSNorm $\gamma$ 参数仍沿用 AdamW）。

<div class="callout" markdown="1">
<strong>2025–2026 现代稠密 / MoE 基础模型“黄金默认配方”：</strong>
<code>Pre-RMSNorm</code>（深层或混合架构可加分支出口 Norm）+ <code>无偏置线性层</code> + <code>SwiGLU (d_ff ≈ 8/3 d_model 对齐至 128/256 倍数)</code> + <code>GQA (4~8 查询共享 1 组 KV)</code> + <code>QK-Norm</code> + <code>RoPE (大基频或 SWA/Full 交替)</code> + <code>WSD 调度</code> + <code>AdamW / Muon</code>。
</div>

---

## 6. 深度推导与自测思考题

{% details 思考题 1：为什么 Ivanov et al. (2023) 统计中 LayerNorm 仅占 0.17% FLOPs 却消耗 25.5% Runtime？请通过算术强度与 H100 硬件指标定量估算。 %}
**题目**：假设模型隐层维度 $d_{\text{model}} = 4096$，批大小乘序列长度 $B \cdot S = 4096$，数据类型为 BF16（2 Bytes）。分别估算（1）一次线性层投影 `X @ W`（$W \in \mathbb{R}^{4096 \times 4096}$）与（2）一次未融合的朴素 `LayerNorm` 的算术强度（FLOP/Byte），并与 H100 SXM（BF16 算力 $989\text{ TFLOPS}$，HBM3 带宽 $3.35\text{ TB/s}$）的 Roofline 拐点对比。

**详细解答**：
1. **计算 H100 Roofline 拐点（Ridge Point）**：
   $$\mathrm{AI}_{\text{ridge}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ Byte/s}} \approx 295.2\text{ FLOP/Byte}$$
2. **线性投影 `X @ W`**：
   - 总 FLOPs：$2 \times M \times N \times K = 2 \times 4096^3 \approx 1.374 \times 10^{11}$ FLOPs。
   - HBM 读写量（理想分块重用下读取 $X, W$、写出 $Y$）：$3 \times 4096^2 \times 2\text{ Bytes} \approx 1.007 \times 10^8$ Bytes。
   - 算术强度：$\mathrm{AI}_{\text{GEMM}} = \frac{2 \times 4096}{3 \times 2} \approx 1365\text{ FLOP/Byte} \gg 295.2$，完全处于**计算受限区**，能充分跑满 Tensor Core。
3. **未融合的朴素 LayerNorm**：
   - 每个元素计算均值、减均值平方、开方归一化并乘 $\gamma$ 加 $\beta$，每元素约 7–10 次标量 FLOPs（总 FLOPs $\approx 10 \times 4096^2 \approx 1.68 \times 10^8$，仅为一次 GEMM 的 $0.12\%$）。
   - 若未融合且使用两遍/三遍全局访问（读 $X$ 算均值、读 $X$ 算方差、读 $X,\gamma,\beta$ 写 $Y$），HBM 访问量约 $4 \times 4096^2 \times 2\text{ Bytes} \approx 1.34 \times 10^8$ Bytes！
   - 算术强度：$\mathrm{AI}_{\text{LN}} \approx \frac{10}{8} = 1.25\text{ FLOP/Byte} \ll 295.2$（在 Slide 16 含更多特征维度与融合前统计中约为 $3.5$）。
   - 更致命的是，虽然 GEMM 的 FLOPs 是 LayerNorm 的 **800 倍**，但两者的 HBM 读写字节数却处于**同一数量级**（$100\text{ MB}$ vs $134\text{ MB}$）！由于 LayerNorm 跑在标量 CUDA Core 上且完全受限于 HBM 带宽（无法享受 Tensor Core 加速），其墙钟耗时甚至可以逼近整块 GEMM 时间的四分之一。改用单遍 `RMSNorm` 并与残差加法融合后，可将原本多次 HBM 读写压缩为单次读写，大幅消除这部分带宽空转。
{% enddetails %}

{% details 思考题 2：在 LLaMA-3 8B 架构下，手动验证 SwiGLU 对齐维度与 GQA 对推理 Decode 算术强度的改善倍数。 %}
**题目**：已知 LLaMA-3 8B 的参数配置：$d_{\text{model}} = 4096$，$n_{\text{heads}} = 32$，$d_{\text{head}} = 128$，$n_{\text{kv\_heads}} = 8$（GQA 分组），MLP 使用 SwiGLU。
1. 计算理论 $\frac{8}{3} d_{\text{model}}$ 的值，并说明为何 LLaMA-3 8B 实际采用 $d_{\text{ff}} = 14336$（$3.5 d_{\text{model}}$，如 Slide 38 中的 Mistral/LLaMA 系列）而非 $11008$。
2. 在增量解码（Decode）阶段，单步生成时序列长度 $n = 8192$、批大小 $b = 16$，对比传统 MHA（$n_{\text{kv\_heads}} = 32$）与 GQA（$n_{\text{kv\_heads}} = 8$）的注意力阶段 KV Cache 访存量与算术强度变化。

**详细解答**：
1. **SwiGLU 维度与现代过参数 FFN 趋势**：
   - 理论等参数维度为 $\frac{8}{3} \times 4096 = 10922.67$，向上对齐至 256 的倍数为 $11008$（LLaMA-1 7B 即采用此值）。
   - LLaMA-3 8B / Mistral 7B 主动将 $d_{\text{ff}}$ 提升至 $14336 = 112 \times 128 = 3.5\, d_{\text{model}}$：一方面在过训练（Over-training，15T tokens）场景下扩大 FFN 容量比增加深度更能低延迟地提升知识存储密度；另一方面 $14336$ 是 $2048 = 16 \times 128$ 的整数倍，在 8-way 张量并行切分时每卡分片恰好为 $14336 / 8 = 1792 = 14 \times 128$，依然严格保持 **128 对齐**！
2. **Decode 阶段算术强度（参考 Slide 58–61 公式）**：
   - 在 MHA 下（单步 1 个 Query token 对全部 $n=8192$ 个历史 KV 做注意力）：每个头加载 $2 \times n \times d_{\text{head}}$ 个 BF16 元素，32 个头共加载 $2 \times b \times n \times d_{\text{model}} \times 2\text{ Bytes}$。Slide 60 给出生成 $n$ 步累积的注意力算术强度公式（忽略常数系数）为：
     $$\mathrm{AI}_{\mathrm{MHA}} \sim \left(\frac{n}{d} + \frac{1}{b}\right)^{-1} = \left(\frac{8192}{4096} + \frac{1}{16}\right)^{-1} = \left(2 + 0.0625\right)^{-1} \approx 0.485$$
     可见 KV Cache 项 $\frac{n}{d} = 2$ 完全主导了访存瓶颈（比权重读取项 $\frac{1}{b} = 0.0625$ 大 32 倍！）。
   - 在 8-KV GQA 下（KV 头数减为 $1/4$，即 $g = 8$ 组，$h/g = 4$）：KV Cache 体积与每次读取量直接缩减为原来的 **$1/4$**，于是 $\frac{n}{d}$ 项缩小 4 倍变为 $\frac{n}{4d} = 0.5$：
     $$\mathrm{AI}_{\mathrm{GQA}} \sim \left(\frac{8192}{4 \times 4096} + \frac{1}{16}\right)^{-1} = \left(0.5 + 0.0625\right)^{-1} \approx 1.778$$
     **Decode 注意力算术强度直接提升 $3.67\times$**，同时单卡能容纳的并发 Batch Size $b$ 也可扩大 $4\times$，双管齐下打破访存墙。
{% enddetails %}

{% details 思考题 3：严格证明 RoPE 满足相对位置不变性，并分析为何在长上下文中需增大基频 $\Theta_{\text{base}}$。 %}
**题目**：给定二维实向量 $q = (q_1, q_2)^T$ 位于位置 $m$，$k = (k_1, k_2)^T$ 位于位置 $n$，旋转角频率为 $\theta$。
1. 利用复数表示 $z_q = q_1 + i q_2$ 与 $z_k = k_1 + i k_2$，证明 $\langle R(m\theta)q, R(n\theta)k \rangle$ 仅依赖于相对位移 $(n - m)$。
2. 解释当 $\Theta_{\text{base}} = 10{,}000$、$d_{\text{head}} = 128$ 时，为什么在长度超过 $8192$ 时往往需要将 $\Theta_{\text{base}}$ 增大至 $500{,}000$ 以上？

**详细解答**：
1. **复数内积证明**：
   在二维平面中，逆时针旋转角 $\phi$ 等价于乘以单位复数 $e^{i\phi}$。因此：
   $$\tilde{z}_q = z_q e^{im\theta}, \quad \tilde{z}_k = z_k e^{in\theta}$$
   二维实向量内积等于对应复数共轭乘积的实部 $\mathrm{Re}(\tilde{z}_q^* \tilde{z}_k)$：
   $$\langle R(m\theta)q, R(n\theta)k \rangle = \mathrm{Re}\!\left( (z_q e^{im\theta})^* (z_k e^{in\theta}) \right) = \mathrm{Re}\!\left( z_q^* z_k \, e^{i(n-m)\theta} \right)$$
   展开即得：
   $$= (q_1 k_1 + q_2 k_2)\cos((n-m)\theta) - (q_1 k_2 - q_2 k_1)\sin((n-m)\theta) = q^T R((n-m)\theta) k$$
   可见位置索引 $m, n$ 仅以差值 $(n - m)$ 的形式进入内积，不存在任何绝对位置交叉项。将其沿 $d_{\text{head}}/2$ 个二维子空间做直和，即得完整的分块对角矩阵 $R_{\Theta, m}^{d_{\text{head}}}$。
2. **基频 $\Theta_{\text{base}}$ 与临界波长分析**：
   第 $j$ 对维度的波长为 $\lambda_j = 2\pi \cdot \Theta_{\text{base}}^{2j/d_{\text{head}}}$。当 $\Theta_{\text{base}} = 10{,}000$ 时，最低频维度（$2j/d_{\text{head}} \to 1$）的波长约 $\lambda_{\max} \approx 2\pi \times 10000 \approx 62{,}832$。但在序列长度 $n \approx 8192 \sim 32768$ 时，中低频维度的相角 $m\theta_j$ 在预训练（如 4096 长度）期间仅覆盖了 $[0, 2\pi)$ 的一小段扇区。直接外推到更长序列会导致模型遇到从未训练过的三角函数相位组合，注意力分布失焦。通过将 $\Theta_{\text{base}}$ 增大到 $500{,}000$（如 OLMo 3 与 LLaMA 3），所有中低频分量的角速度被平滑压缩（波长显著拉长），从而在长上下文退火（Mid-training）中能以极低的分布偏移迅速适应 32K–128K 跨度的相对距离编码。
{% enddetails %}
