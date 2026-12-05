---
title: "L3–L4：Transformer 架构演进、注意力变体与 MoE"
---

本精学版聚焦 Stanford CS336 (Spring 2026) **Lecture 3–4** 背后的四大底层主线：**骨干架构的系统级收敛、相对位置旋转代数、长上下文与 KV Cache 压缩几何、以及稀疏专家的条件计算与均衡动力学**。所有推导均从线性代数与硬件访存第一性原理出发，配套 4 道量化自测题。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 现代骨干与系统收敛</div>
    <p>Pre-Norm / Peri-Norm 维持洁净残差流；RMSNorm 与无 Bias 瞄准访存瓶颈；SwiGLU 以 $\frac{8}{3}d$ 匹配参数并提升表达力。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. RoPE 与稳定性机制</div>
    <p>2D 旋转群保证内积严格仅依赖相对距离 $n-m$；QK-Norm 与 Z-Loss 从根源锁死 Softmax 指数爆炸。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. 突破注意力带宽与二次方墙</div>
    <p>GQA 减少 KV 头数，MLA 用低秩潜向量 + 权重吸收压缩 $>93\%$ KV；SWA / DSA / Mamba-2 / Gated DeltaNet 混合破除 $\mathcal{O}(n^2)$。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 稀疏混合专家（MoE）</div>
    <p>细粒度路由 + 共享专家解耦总参数与激活 FLOPs；从 Switch 辅助损失演进到 DeepSeek-V3 无辅助损失动态偏置与 Dropless 计算。</p>
  </div>
</div>

---

## 一、现代 Transformer 骨干演进与超参数逻辑

![现代 Pre-Norm Transformer 解码器骨干：干净残差主干与 Pre-Norm 子模块拓扑](/assets/images/transformer-architecture.png)

<div markdown="1" class="intuition-box">
<div class="box-label">核心工程直觉 · 为什么现代架构向“LLaMA 范式”高度收敛？</div>

衡量一个架构改动的标准从来不是“看起来是否精巧”，而是它在**三个耦合约束**下的综合表现：
1. **梯度几何约束**（深层网络反向传播时不衰减、不发生尖峰）；
2. **硬件访存约束**（算术强度低的逐元素/归约算子不拖慢 Tensor Core）；
3. **分布式并行约束**（宽高比与模块串并行度适配 TP/PP/EP 通信开销）。

</div>

### 1.1 归一化拓扑与算子选择

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Post-Norm（2017 原始 / BERT）</h4>
    $x_{\ell+1} = \operatorname{Norm}(x_\ell + \mathcal{F}_\ell(x_\ell))$。归一化阻断残差主干，反向传播每层乘以 Norm 雅可比矩阵，导致底层梯度衰减且初期易出现梯度尖峰（Xiong et al., 2020; Salazar & Nguyen, 2019）。
  </div>
  <div markdown="1" class="compare-card">
    <h4>Pre-Norm（LLaMA / GPT-3 / Qwen）</h4>
    $x_{\ell+1} = x_\ell + \mathcal{F}_\ell(\operatorname{Norm}(x_\ell))$。保留直通底层的恒等残差通路，允许使用更大峰值学习率，训练高度稳定。
  </div>
  <div markdown="1" class="compare-card">
    <h4>Peri-Norm / 非残差 Post-Norm（Gemma 2–4 / Grok / OLMo 2–3）</h4>
    保持残差主干不被打断，但在子层输出并入残差流**之前**施加第二道（或唯一一道）RMSNorm，防止深层残差激活范数无界漂移。
  </div>
</div>

#### 为什么 RMSNorm 的 FLOPs 占比不到 $0.2\%$ 却能明显加速？

根据 **Ivanov et al. (2023)** 的实测剖析，Transformer 中矩阵乘法虽然占据了绝大部分 FLOPs（如单层 43 GFLOPs），但其算术强度高达 **~153 FLOPs/Byte**，完全处于计算受限区；而 LayerNorm 属于极度**访存受限（Memory-bound）**算子（算术强度仅 $1\sim 2$ FLOPs/Byte），执行时间取决于 HBM 读写次数而非计算次数。

**RMSNorm** 去掉均值减法 $\mu$ 与偏置参数 $\beta$：

$$
\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d_{\text{model}}}\sum_{i=1}^{d_{\text{model}}} x_i^2 + \varepsilon}} \odot \gamma
$$

减少了一轮规约统计与偏置张量的显存读写，同时 **Narang et al. (2020)** 证实其在 perplexity 上与 LayerNorm 持平甚至略优。出于完全相同的访存与稳定性考量，现代模型也全面移除了线性层的 Bias 项。

---

### 1.2 推导一：SwiGLU 的 $\frac{8}{3} d_{\text{model}}$ 参数量匹配

![Shazeer (2020) 原文结论：GLU 家族在同等预算下持续胜出，实证收益显著](/assets/images/divine-benevolence.png)

<div markdown="1" class="formula-card">
<div class="box-label">逐步数学推导 · 为什么 GLU 前馈网络的隐藏维度设为 $\frac{8}{3} d_{\text{model}}$？</div>

<span class="step-badge">Step 1</span> **写出无偏置标准两层 FFN 的参数量与前向 FLOPs**

标准非门控 FFN 包含两个权重矩阵 $W_1 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ 与 $W_2 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$，取经典扩展倍率 $d_{\text{ff}} = 4 d_{\text{model}}$：

$$
\operatorname{FFN}_{\text{std}}(x) = \sigma(x W_1) W_2
$$

总参数量为：

$$
P_{\text{std}} = 2 \cdot d_{\text{model}} \cdot d_{\text{ff}} = 2 \cdot d_{\text{model}} \cdot (4 d_{\text{model}}) = 8 d_{\text{model}}^2
$$

对于单 token 输入，每次矩阵乘需 $2 \times \text{参数量}$ 次浮点运算（乘加各计 1 FLOP），故前向矩阵乘计算量为 $F_{\text{std}} = 16 d_{\text{model}}^2$ FLOPs。

<span class="step-badge">Step 2</span> **写出 SwiGLU（三矩阵门控 FFN）的参数量与前向 FLOPs**

SwiGLU 引入并行的门控线性投影 $W_3 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}^{\text{GLU}}}$：

$$
\operatorname{FFN}_{\text{SwiGLU}}(x) = \big(\operatorname{SiLU}(x W_1) \odot (x W_3)\big) W_2
$$

共包含三个矩阵 $W_1, W_3 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}^{\text{GLU}}}$ 与 $W_2 \in \mathbb{R}^{d_{\text{ff}}^{\text{GLU}} \times d_{\text{model}}}$，总参数量为：

$$
P_{\text{GLU}} = 3 \cdot d_{\text{model}} \cdot d_{\text{ff}}^{\text{GLU}}
$$

前向矩阵乘计算量为 $F_{\text{GLU}} = 6 \cdot d_{\text{model}} \cdot d_{\text{ff}}^{\text{GLU}}$ FLOPs（逐元素 $\operatorname{SiLU}$ 与 $\odot$ 仅贡献 $\mathcal{O}(d_{\text{ff}}^{\text{GLU}})$ 低阶项）。

<span class="step-badge">Step 3</span> **令参数量与主导 FLOPs 严格相等并求解**

令 $P_{\text{GLU}} = P_{\text{std}}$（同步满足 $F_{\text{GLU}} = F_{\text{std}}$）：

$$
3 \cdot d_{\text{model}} \cdot d_{\text{ff}}^{\text{GLU}} = 8 d_{\text{model}}^2 \implies d_{\text{ff}}^{\text{GLU}} = \frac{8}{3} d_{\text{model}} \approx 2.667 \, d_{\text{model}}
$$

<span class="step-badge">Step 4</span> **GPU Tensor Core 硬件对齐规则**

由于 $\frac{8}{3} d_{\text{model}}$ 可能不能被 64 或 128 整除（会导致 cuBLAS / CUTLASS 分块尾部效率下降），实际工程采用向上对齐公式（取对齐粒度 $M \in \{64, 128, 256\}$）：

$$
d_{\text{ff}}^{\text{aligned}} = M \cdot \left\lceil \frac{\frac{8}{3} d_{\text{model}}}{M} \right\rceil
$$

例如当 $d_{\text{model}} = 4096, M = 256$ 时，$\frac{8}{3} \times 4096 \approx 10922.67$，向上对齐得到 $11008$（正是 LLaMA-1 7B 的精确配置！）。

</div>

---

### 1.3 推导二：RoPE 的复数旋转与严格相对位置不变性

<div markdown="1" class="formula-card">
<div class="box-label">逐步数学推导 · 证明 $R_{\Theta,m}^\top R_{\Theta,n} = R_{\Theta,n-m}$ 及为何加性正弦编码做不到</div>

<span class="step-badge">Step 1</span> **问题形式化：为何加性正弦位置编码破坏相对不变性？**

设加性编码为 $f(x, m) = x + p_m$，则位置 $m$ 的查询与位置 $n$ 的键经线性映射前的点积展开为：

$$
\langle x + p_m,\, y + p_n \rangle = \langle x, y \rangle + \underbrace{\langle x, p_n \rangle + \langle p_m, y \rangle}_{\text{依赖绝对位置 } m, n \text{ 的交叉项}} + \langle p_m, p_n \rangle
$$

即使 $\langle p_m, p_n \rangle$ 仅依赖 $m - n$，两个交叉项仍显式耦合了绝对位置索引，因此点积无法写成 $g(x, y, m - n)$。

<span class="step-badge">Step 2</span> **RoPE 的 2D 分块旋转矩阵构造**

设单头维度 $d_k$ 为偶数，将 $q, k \in \mathbb{R}^{d_k}$ 拆分为 $d_k / 2$ 对相邻二维子向量 $q^{(j)} = (q_{2j}, q_{2j+1})^\top$，分配频率 $\theta_j = \Theta^{-2j / d_k}$（$j = 0, \dots, d_k/2 - 1$）。定义第 $j$ 个二维块在位置 $m$ 的旋转矩阵：

$$
R_{m}^{(j)} = \begin{pmatrix} \cos(m\theta_j) & -\sin(m\theta_j) \\ \sin(m\theta_j) & \cos(m\theta_j) \end{pmatrix}
$$

全矩阵 $R_{\Theta, m} = \operatorname{diag}\!\left(R_{m}^{(0)}, R_{m}^{(1)}, \dots, R_{m}^{(d_k/2 - 1)}\right)$ 为正交分块对角矩阵。

<span class="step-badge">Step 3</span> **实数矩阵乘法验证相对位置群性质**

计算每个 $2 \times 2$ 子块的转置乘积 $(R_{m}^{(j)})^\top R_{n}^{(j)}$：

$$
\begin{aligned}
(R_{m}^{(j)})^\top R_{n}^{(j)} &= \begin{pmatrix} \cos(m\theta_j) & \sin(m\theta_j) \\ -\sin(m\theta_j) & \cos(m\theta_j) \end{pmatrix} \begin{pmatrix} \cos(n\theta_j) & -\sin(n\theta_j) \\ \sin(n\theta_j) & \cos(n\theta_j) \end{pmatrix} \\
&= \begin{pmatrix} \cos(m\theta_j)\cos(n\theta_j) + \sin(m\theta_j)\sin(n\theta_j) & -\cos(m\theta_j)\sin(n\theta_j) + \sin(m\theta_j)\cos(n\theta_j) \\ -\sin(m\theta_j)\cos(n\theta_j) + \cos(m\theta_j)\sin(n\theta_j) & \sin(m\theta_j)\sin(n\theta_j) + \cos(m\theta_j)\cos(n\theta_j) \end{pmatrix} \\
&= \begin{pmatrix} \cos\big((n - m)\theta_j\big) & -\sin\big((n - m)\theta_j\big) \\ \sin\big((n - m)\theta_j\big) & \cos\big((n - m)\theta_j\big) \end{pmatrix} = R_{n - m}^{(j)}
\end{aligned}
$$

由于分块对角矩阵按块相乘，立得全局恒等式：

$$
R_{\Theta, m}^\top R_{\Theta, n} = R_{\Theta, n - m}
$$

因此旋转后的查询-键内积为：

$$
\langle R_{\Theta, m} q,\, R_{\Theta, n} k \rangle = q^\top R_{\Theta, m}^\top R_{\Theta, n} k = q^\top R_{\Theta, n - m} k
$$

**仅依赖 $q$、$k$ 与相对位移 $n - m$，且零交叉项！**

<span class="step-badge">Step 4</span> **复数视角（更简洁的等价形式）**

将每一对实数 $(q_{2j}, q_{2j+1})$ 视为复数 $z_{q,j} = q_{2j} + i q_{2j+1}$，旋转 $m\theta_j$ 即乘以单位复数 $e^{i m \theta_j}$。二维实内积等于复埃尔米特内积的实部：

$$
\langle R_{m}^{(j)} q^{(j)},\, R_{n}^{(j)} k^{(j)} \rangle = \operatorname{Re}\!\Big(\big(z_{q,j} e^{i m \theta_j}\big)^* \big(z_{k,j} e^{i n \theta_j}\big)\Big) = \operatorname{Re}\!\Big(z_{q,j}^* z_{k,j} \, e^{i (n - m)\theta_j}\Big)
$$

对所有 $j = 0, \dots, d_k/2 - 1$ 求和即可直接还原完整内积。复数视角清晰解释了为什么频率 $\theta_j$ 跨越从高速旋转（$j=0$，分辨相邻 token）到极慢旋转（$j=d_k/2-1$，分辨数万 token 级长距依赖）的多尺度谱。

</div>

---

### 1.4 超参数甜点区与 Softmax 稳定性三件套

| 设计维度 | 行业工程共识 | 底层原因 |
| :--- | :--- | :--- |
| **宽高比 $d_{\text{model}} / n_{\text{layers}}$** | $100 \sim 200$（常见 $128$） | 损失盆地宽阔；过深导致串行延迟高、TP/PP 并行难（Tay et al., 2021） |
| **词表大小 $V$** | 单语 32k–50k；多语/代码 100k–262k | 提升压缩比缩短有效上下文，代价是输出 LM Head 显存与 Softmax 开销 |
| **Dropout vs Weight Decay** | Dropout $= 0$，Weight Decay $= 0.1$ | 万亿 token 单轮遍历不易过拟合；WD 与 Cosine/WSD 学习率交互调控有效步长（Andriushchenko et al., 2023） |
| **AdamW $\beta_2$ 与 LR 调度** | $\beta_2 = 0.95$；WSD 逐步替代 Cosine | 较短二阶矩窗口更快消化梯度尖峰；WSD（Warmup–Stable–Decay）解耦训练总步数，支持任意时刻退火与续训 |
| **Softmax 稳定性** | **QK-Norm + Output Z-Loss**（或 Logit Soft-capping） | 约束 $Q, K$ 范数防注意力熵坍缩；惩罚 $\lambda_z (\log Z)^2$ 防输出 logits 漂移上溢 |

---

## 二、注意力变体：KV Cache 压缩与线性/混合长上下文

### 2.1 推导三：GQA 与 DeepSeek MLA 的 KV Cache 压缩比及权重吸收

![MHA、GQA、MQA 与 DeepSeek MLA 推理阶段 KV 缓存结构对比](/assets/images/mla-schema.png)

<div markdown="1" class="formula-card">
<div class="box-label">逐步系统与代数推导 · Decode 带宽墙、GQA/MLA 压缩比、权重吸收与 RoPE 冲突</div>

<span class="step-badge">Step 1</span> **为何自回归解码受限于 KV Cache 带宽？**

设批大小 $b$、当前上下文长度 $n$、模型维 $d = n_h d_h$（头数 $n_h$，每头维 $d_h$）。自回归逐 token 生成 $n$ 步时：
- 每步用新生成的 1 个 Query（尺寸 $b \times d$）与全部历史 Key/Value（尺寸 $b \times t \times d$，$t=1,\dots,n$）相乘；
- 累计 $n$ 步的浮点运算量约为 $\Theta(b n d^2)$，但每步都要重读历史 KV，累计访存量为 $\Theta(b n^2 d + n d^2)$；
- 因此 MHA 解码的算术强度为：

$$
\text{AI}_{\text{MHA-decode}} = \frac{\Theta(b n d^2)}{\Theta(b n^2 d + n d^2)} = \mathcal{O}\!\left(\left(\frac{n}{d} + \frac{1}{b}\right)^{-1}\right)
$$

当上下文长度 $n \gg d$（如 $n = 128\text{K}, d = 8\text{K}$），$\frac{n}{d} = 16$ 将算术强度压低至极低水平，GPU 几乎完全处于等待 HBM 搬运 KV Cache 的空转状态。

<span class="step-badge">Step 2</span> **MHA、GQA、MLA 的单 Token KV Cache 显存公式**

设层数 $L$、每元素字节数 $s$（BF16 为 $2\text{ B}$，FP8 为 $1\text{ B}$）：

1. **标准 MHA**（每层存 $n_h$ 个 K 头与 $n_h$ 个 V 头）：

$$
M_{\text{MHA}} = 2 \cdot L \cdot n_h \cdot d_h \cdot s
$$

2. **GQA**（$n_{kv}$ 组共享 KV 头，当 $n_{kv}=1$ 退化为 MQA）：

$$
M_{\text{GQA}} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot s, \qquad \text{压缩比 } \rho_{\text{GQA}} = \frac{M_{\text{MHA}}}{M_{\text{GQA}}} = \frac{n_h}{n_{kv}}
$$

3. **DeepSeek MLA**（每层仅缓存低秩联合潜向量 $c_t^{KV} \in \mathbb{R}^{d_c}$ 与单组共享旋转键 $k_t^R \in \mathbb{R}^{d_h^R}$）：

$$
M_{\text{MLA}} = L \cdot (d_c + d_h^R) \cdot s, \qquad \text{压缩比 } \rho_{\text{MLA}} = \frac{M_{\text{MHA}}}{M_{\text{MLA}}} = \frac{2 n_h d_h}{d_c + d_h^R}
$$

<span class="step-badge">Step 3</span> **代入 DeepSeek-V2 / V3 真实超参数计算压缩比**

DeepSeek-V3（671B）中 $n_h = 128, d_h = 128$（标准 MHA 语义），$d_c = 512, d_h^R = 64$：

$$
\text{每层每 token 元素数：}\quad \text{MHA} = 2 \times 128 \times 128 = 32{,}768, \qquad \text{MLA} = 512 + 64 = 576
$$

$$
\rho_{\text{MLA}} = \frac{32{,}768}{576} \approx \mathbf{56.89\times} \quad (\text{KV Cache 显存直接压缩 } \mathbf{98.2\%}!)
$$

（注：DeepSeek-V2 论文图表中因 MHA 基线取 $d_h$ 不同，236B MoE 每 token 全层 KV 元素从 $860.2\text{K}$ 降至 $34.6\text{K}$，实际压缩约 **$24.9\times$（96.0%）**，同时 MMLU 从 $57.5$ 提升至 $59.0$，BBH 从 $46.6$ 提升至 $50.7$。）

<span class="step-badge">Step 4</span> **MLA 推理权重吸收恒等式与解耦 RoPE**

推理时为何无需将 $c_j^{KV}$ 解压回 $k_j^C = W^{UK} c_j^{KV}$？对第 $i$ 个注意力头，无位置编码部分的内积满足结合律：

$$
\big(q_{t,i}^C\big)^\top k_{j,i}^C = \big(W_i^{UQ} c_t^Q\big)^\top \big(W_i^{UK} c_j^{KV}\big) = \big(c_t^Q\big)^\top \underbrace{\Big((W_i^{UQ})^\top W_i^{UK}\Big)}_{\text{离线融合为单矩阵 } \widetilde{W}_i^{Q}} c_j^{KV}
$$

同理，注意力加权求和后的输出投影也可将 $W_i^{UV}$ 吸收进 $W_i^O$：

$$
W_i^O \sum_j \alpha_{t,j} \big(W_i^{UV} c_j^{KV}\big) = \underbrace{\big(W_i^O W_i^{UV}\big)}_{\text{离线融合为 } \widetilde{W}_i^{O}} \sum_j \alpha_{t,j} c_j^{KV}
$$

**为何不能直接对 $k_{j,i}^C$ 做 RoPE？** 若施加旋转，中间会插入随相对位置 $(j - t)$ 变化的矩阵 $R_{j - t}$：

$$
(R_t W_i^{UQ} c_t^Q)^\top (R_j W_i^{UK} c_j^{KV}) = (c_t^Q)^\top (W_i^{UQ})^\top R_{j - t} W_i^{UK} c_j^{KV}
$$

由于 $R_{j - t}$ 对每个历史位置 $j$ 各不相同，$(W_i^{UQ})^\top$ 与 $W_i^{UK}$ **无法离线合并**！因此 DeepSeek 将通道切分为“不带 RoPE 的压缩主通道 $c_j^{KV}$”与“带 RoPE 的独立共享窄通道 $k_j^R$”，完美兼顾相对位置编码与零解压权重吸收。

</div>

![Ainslie et al. (2023) GQA 速度曲线与 DeepSeek-V2 MHA vs MLA 实测精度/缓存对照](/assets/images/gqa-speed.png)

![DeepSeek-V2 MoE：MLA 将每 token KV Cache 压缩 93%–96%，同时在 BBH/MMLU/CMMLU 上全面反超 MHA](/assets/images/mla-accuracy2.png)

---

### 2.2 破除 $\mathcal{O}(n^2)$：稀疏索引、滑动窗口与线性/状态空间混合架构

![稀疏与局部注意力模式演进：全注意力、滑动窗口、空洞窗口与全局+局部混合](/assets/images/longformer-attention.png)

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>交替 SWA + Full Attn（Command A / Gemma 3–4 / OLMo 3 / Llama 4）</h4>
    每 $3 \sim 5$ 层局部滑动窗口（配 RoPE）穿插 1 层全局注意力（常配 NoPE）。无需改变标准 FlashAttention 算子，工程最稳健。
  </div>
  <div markdown="1" class="compare-card">
    <h4>动态稀疏适配 DSA（DeepSeek-V3.2 / V4 / GLM-5）</h4>
    轻量级 **Lightning Indexer** 为历史压缩 KV 打分并 Top-$k$ 召回，拼接滑动窗口后送入主注意力。可在短上下文稠密预训练后事后适配。
  </div>
  <div markdown="1" class="compare-card">
    <h4>线性注意力 & Mamba-2（MiniMax M1 / Nemotron 3）</h4>
    利用 $(QK^\top)V = Q(K^\top V)$ 转化为固定尺寸循环状态 $S_t = \gamma_t S_{t-1} + k_t v_t^\top$，恒定显存解码；通常按 3:1～7:1 混入全注意力补齐精确检索。
  </div>
  <div markdown="1" class="compare-card">
    <h4>Gated DeltaNet（Qwen 3.5 / Qwen3-Next）</h4>
    $S_t = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$：通过 Householder 风格擦除项精准覆写键方向旧值，等价于在线一步梯度下降（Fast Weights），3:1 混合全注意力表现强劲。
  </div>
</div>

![DeepSeek Sparse Attention (DSA)：Lightning Indexer 动态筛选 Top-k 压缩 KV 条目并与滑动窗口拼接](/assets/images/deepseek-v4-attention.png)

---

## 三、混合专家模型（MoE）：路由、细粒度专家与负载均衡推导

<div markdown="1" class="intuition-box">
<div class="box-label">核心系统权衡 · MoE 用“静态显存”换“计算密度与模型智能”</div>

在稠密模型中，$\text{FLOPs/token} \approx 6 N_{\text{total}}$。在 MoE 中，每个 token 只激活 $k / N$ 比例的 FFN 专家，因此：
- **训练与推理计算量** 由 **激活参数量 $N_{\text{active}}$** 决定（DeepSeek-V3 仅 37B）；
- **知识容量与拟合损失** 强受益于 **总参数量 $N_{\text{total}}$**（DeepSeek-V3 达 671B）；
- **硬件代价** 在于必须为全部 $N_{\text{total}}$ 参数提供静态显存，并在多卡专家并行（EP）下承担高频 **All-to-All** 跨卡通信。

</div>

### 3.1 现代 MoE 架构演进：从“粗粒度 8 选 2”到“细粒度 + 共享专家”

将单个大专家切分为 $m$ 个尺寸为 $1/m$ 的细粒度专家，并将激活数同步扩大 $m$ 倍（总参数与激活 FLOPs 严格守恒），组合表达空间从 $\binom{N}{k}$ 呈组合爆炸级增长至 $\binom{mN}{mk}$；再搭配常驻激活的共享专家吸收通用语义，形成 DeepSeekMoE / Qwen-MoE 范式：

| 演进代际 | 代表模型 | 专家结构（路由 / 激活 / 共享） | 负载均衡与稳定性关键机制 |
| :--- | :--- | :--- | :--- |
| 第一代粗粒度 | Switch / GShard / Mixtral 8×7B | 8～64 路由，激活 1～2，0 共享 | Switch Aux Loss + 固定 Capacity Factor（会 Token Dropping） |
| 第二代细粒度 + 共享 | DeepSeek-V1/V2 / Qwen1.5-MoE / OLMoE | 60～160 路由，激活 4～8，0～4 共享 | 细粒度切分 + 共享专家 + 设备/通信均衡 + FP32 Router & Z-Loss + MegaBlocks Dropless |
| 第三代无辅助损失 | DeepSeek-V3 / Llama 4 Maverick | 256 路由（激活 8）+ 1 共享（V3） | **Auxiliary-Loss-Free 动态偏置** + 极小序列级 Aux + Top-$M$ 限设备路由 + MLA + MTP |

![多步前瞻预测与投机采样架构对比（DeepSeek-V3 MTP 结合了类似 EAGLE 的前瞻训练与解码加速思路）](/assets/images/medusa-eagle.png)

---

### 3.2 推导四：MoE 负载均衡辅助损失的极值与梯度动力学

<div markdown="1" class="formula-card">
<div class="box-label">逐步数学推导 · $\mathcal{L}_{\text{aux}} = \alpha N \sum_{i=1}^{N} f_i P_i$ 的全局极小值与梯度反传机制</div>

考虑包含 $T$ 个 token 的批次 $\mathcal{B}$ 与 $N$ 个路由专家。对每个 token $x \in \mathcal{B}$，路由器输出 Softmax 概率分布 $p(x) = (p_1(x), \dots, p_N(x))$，满足 $\sum_{i=1}^N p_i(x) = 1$。定义：

$$
f_i = \frac{1}{T}\sum_{x \in \mathcal{B}} \mathbb{1}\{\arg\max_j p_j(x) = i\}, \qquad P_i = \frac{1}{T}\sum_{x \in \mathcal{B}} p_i(x)
$$

显然满足两个概率单纯形约束：$\sum_{i=1}^N f_i = 1$，$\sum_{i=1}^N P_i = 1$，且 $f_i, P_i \ge 0$。Switch Transformer 辅助损失为：

$$
\mathcal{L}_{\text{aux}} = \alpha N \sum_{i=1}^{N} f_i P_i
$$

<span class="step-badge">Step 1</span> **为什么均匀分配 $f_i = P_i = \frac{1}{N}$ 是严格极小值点（当 $f \approx P$ 时）？**

在理想一致假设下（实际路由频率 $f_i$ 与平均路由概率 $P_i$ 一致，即 $f_i = P_i$），目标函数退化为 $\alpha N \sum_{i=1}^N P_i^2$。构造拉格朗日函数（约束 $\sum_{i=1}^N P_i = 1$）：

$$
\mathcal{J}(P, \lambda) = \alpha N \sum_{i=1}^{N} P_i^2 - \lambda \left(\sum_{i=1}^{N} P_i - 1\right)
$$

对每个 $P_i$ 求偏导并令其为 $0$：

$$
\frac{\partial \mathcal{J}}{\partial P_i} = 2\alpha N P_i - \lambda = 0 \implies P_i = \frac{\lambda}{2\alpha N} = \text{常数}
$$

代回归一化约束 $\sum_{i=1}^N P_i = 1$ 得 $P_i^* = \frac{1}{N}$（也可直接由柯西-施瓦茨不等式 $\left(\sum_{i=1}^N 1 \cdot P_i\right)^2 \le N \sum_{i=1}^N P_i^2 \implies N \sum_{i=1}^N P_i^2 \ge 1$ 一步证得！）。此时最小损失值为：

$$
\mathcal{L}_{\text{aux}}^{\min} = \alpha N \sum_{i=1}^{N} \left(\frac{1}{N}\right)^2 = \alpha
$$

而极端坍缩（所有 token 涌入单个专家：$f_1 = P_1 = 1$）时，$\mathcal{L}_{\text{aux}} = \alpha N$，比均匀态高出 $N$ 倍！

<span class="step-badge">Step 2</span> **精确求导：为什么非可微的 $f_i$ 反而提供了精准的负反馈梯度？**

指示函数 $\mathbb{1}\{\arg\max p(x) = i\}$ 几乎处处导数为 $0$（等价于 `stop_gradient(f_i)`），梯度仅通过连续可微的 $P_i = \frac{1}{T}\sum_{x \in \mathcal{B}} p_i(x)$ 回传。因此对任意 token $x$ 的专家 $i$ 概率求偏导：

$$
\frac{\partial \mathcal{L}_{\text{aux}}}{\partial p_i(x)} = \alpha N f_i \cdot \frac{\partial P_i}{\partial p_i(x)} = \frac{\alpha N}{T} f_i = \frac{\alpha N}{T^2} \sum_{x' \in \mathcal{B}} \mathbb{1}\{\arg\max p(x') = i\}
$$

由于梯度下降沿 $-\nabla \mathcal{L}_{\text{aux}}$ 更新：
- **负载越重的专家**（$f_i$ 越大），获得的负向推力 $-\frac{\alpha N}{T} f_i$ 越强，路由器迅速压低其概率 $p_i(x)$；
- **空闲专家**（$f_i \approx 0$）几乎不受下压，相对概率自然抬升。

<span class="step-badge">Step 3</span> **为什么 DeepSeek-V3 要用动态偏置取代强辅助损失？**

观察总梯度：

$$
\nabla_{\theta_{\text{router}}} \mathcal{L}_{\text{total}} = \nabla_{\theta_{\text{router}}} \mathcal{L}_{\text{LM}} + \nabla_{\theta_{\text{router}}} \mathcal{L}_{\text{aux}}
$$

在传统方案中，即便某类专业 token（如数学符号）理应集中路由到特定专家，$\mathcal{L}_{\text{aux}}$ 仍不断向路由器权重注入反向冲突梯度，迫使语义打分向均匀分布妥协。**DeepSeek-V3 的无辅助损失均衡**将两个目标彻底解耦：
- 路由器权重 $\theta_{\text{router}}$ **只接受主语言建模损失 $\mathcal{L}_{\text{LM}}$ 的纯净梯度**（加上可忽略的 $10^{-4}$ 序列防坍缩项）；
- 硬件负载均衡完全交由无梯度的在线偏置 $b_i$ 在 Top-$k$ 选拔门限处微调（过载则 $b_i \leftarrow b_i - \gamma$，欠载则 $b_i \leftarrow b_i + \gamma$），且加权聚合时仍用原始无偏亲和度 $s_i$。

</div>

<div markdown="1" class="takeaway">
**生产级 MoE 的四个避坑要点**：
1. **Router 永远用 FP32 + Router Z-Loss**：低精度路由 Softmax 是 MoE 爆 Loss 的头号元凶；
2. **警惕固定 Capacity Factor 引发的批级随机性**：同批其他用户的请求可能导致你的 token 被 Drop，破坏 Greedy 解码确定性——尽量采用 Dropless Grouped GEMM（MegaBlocks）；
3. **小数据集微调极易过拟合**：要么冻结/少调 MoE 专家仅调非稀疏层（ST-MoE），要么用百万级多样化 SFT 语料覆盖全部专家（DeepSeek）；
4. **善用 Sparse Upcycling**：从成熟稠密检查点复制切分初始化 MoE（如 MiniCPM、Qwen1.5-MoE），能以远低于从零训练的预算跑出强稀疏模型。
</div>

---

## 四、定量自测与思考题

{% details 思考题 1：SwiGLU 隐藏维精确配平与参数量核算 %}
**题目**：假设你正在设计一个类似 Llama 3 8B 风格的现代 Transformer 模型，残差流维度 $d_{\text{model}} = 4096$，采用无偏置 SwiGLU FFN，并要求 $d_{\text{ff}}$ 向上对齐到 $256$ 的整数倍。
1. 请计算对齐后的 $d_{\text{ff}}$；
2. 计算单个 SwiGLU FFN 层的总参数量，并与标准无偏置两层 ReLU FFN（$d_{\text{ff}} = 4 d_{\text{model}}$）对比差异百分比；
3. 如果将这一层改为 **细粒度 MoE**（$N = 64$ 个路由专家，每次激活 $k = 6$ 个，另加 $2$ 个共享专家），且希望每个 token 的**激活 FFN 参数量**严格等于单个稠密 SwiGLU 层，那么单个细粒度专家的隐藏维 $d_{\text{expert}}$ 应设为多少？总参数量扩大了多少倍？

---

**解答**：

1. **SwiGLU 对齐隐藏维**：
   $$
   d_{\text{ff}}^{\text{raw}} = \frac{8}{3} \times 4096 = 10922.67 \implies d_{\text{ff}} = 256 \times \left\lceil \frac{10922.67}{256} \right\rceil = 256 \times 43 = \mathbf{11{,}008}
   $$
2. **单层参数量对比**：
   - 标准 ReLU FFN：$P_{\text{std}} = 2 \times 4096 \times (4 \times 4096) = 134{,}217{,}728 \approx 134.22\text{ M}$；
   - 对齐后 SwiGLU FFN：$P_{\text{SwiGLU}} = 3 \times 4096 \times 11008 = 135{,}266{,}304 \approx 135.27\text{ M}$；
   - 差异：仅多出 $\frac{135.266 - 134.218}{134.218} \approx \mathbf{+0.78\%}$（纯粹来自 256 对齐取整）。
3. **细粒度 MoE 专家尺寸与总容量倍数**：
   - 每个 token 同时激活 $6$ 个路由专家 $+ 2$ 个共享专家 $= 8$ 个专家；
   - 令激活参数匹配单个稠密 SwiGLU 层：$8 \cdot (3 d_{\text{model}} d_{\text{expert}}) = 3 d_{\text{model}} d_{\text{ff}} \implies d_{\text{expert}} = \frac{11008}{8} = \mathbf{1{,}376}$（恰好也是 $64$ 的倍数：$64 \times 21.5$，若需 64 对齐可取 $1408$ 或在原 $d_{\text{ff}}$ 上以 512 对齐）；
   - 总专家数为 $64 + 2 = 66$ 个，故 MoE 层的总 FFN 参数量扩大了 $\frac{66}{8} = \mathbf{8.25\times}$，而单 token FFN 计算量保持 **$1\times$ 不变**。
{% enddetails %}

{% details 思考题 2：长上下文 128K 下的 KV Cache 显存账本（MHA vs GQA vs MLA） %}
**题目**：考虑一个 $L = 64$ 层、$n_h = 64$ 头、$d_h = 128$ 的大模型，使用 **BF16（2 Bytes/元素）** 进行推理，单条请求上下文长度 $n = 131{,}072$（128K tokens）。请分别计算以下三种注意力架构的 **单请求 KV Cache 显存占用（GB，按 $1\text{ GB} = 10^9\text{ B}$）**，并判断是否能放入单张 80 GB H100（扣除权重后剩余可用显存约 40 GB）：
1. 标准 MHA；
2. GQA（$n_{kv} = 8$ 组）；
3. DeepSeek MLA（$d_c = 512, \, d_h^R = 64$）。

---

**解答**：

统一公式为 $\text{KV Mem} = L \times n \times (\text{每层每 token 元素数}) \times 2\text{ B}$。其中公共系数为：

$$
L \times n \times 2 = 64 \times 131{,}072 \times 2 = 16{,}777{,}216\text{ B} \approx 0.01678\text{ GB / 元素}
$$

1. **标准 MHA**：每层每 token 存 $2 \times 64 \times 128 = 16{,}384$ 个元素：
   $$
   M_{\text{MHA}} = 16{,}777{,}216 \times 16{,}384 \approx \mathbf{274.88\text{ GB}}
   $$
   远超单卡 40 GB 余额（甚至超过整张 H100 的 80 GB 总显存！），无法单卡服务单条 128K 请求。

2. **GQA（$n_{kv} = 8$）**：压缩 $64 / 8 = 8\times$，每层每 token 存 $2 \times 8 \times 128 = 2{,}048$ 个元素：
   $$
   M_{\text{GQA}} = \frac{274.88}{8} \approx \mathbf{34.36\text{ GB}}
   $$
   勉强可容纳单条 128K 请求，但并发批大小 $b$ 被锁死在 $1$，Decode 算术强度极低。

3. **DeepSeek MLA（$d_c + d_h^R = 576$）**：相对 MHA 压缩 $\frac{16384}{576} \approx 28.44\times$：
   $$
   M_{\text{MLA}} = 16{,}777{,}216 \times 576 \approx \mathbf{9.66\text{ GB}}
   $$
   不仅轻松装入 40 GB 余额，还能支持 **$b = 4$ 路并发 128K 长上下文请求**（配合 FP8 KV Cache 可进一步扩展至 $b = 8$），大幅抬升 Decode 阶段的算术强度与系统吞吐。
{% enddetails %}

{% details 思考题 3：RoPE 外推频率与二维旋转相位计算 %}
**题目**：设单头维度 $d_k = 128$，经典 RoPE 基频 $\Theta = 10{,}000$。
1. 请计算第 $j = 0$ 对（最高频）与第 $j = 63$ 对（最低频）的角频率 $\theta_j$ 与完整旋转一周（$2\pi$ 弧度）所需的 token 距离（波长 $\lambda_j = 2\pi / \theta_j$）；
2. 若一个模型仅在上下文长度 $L_{\text{train}} = 4096$ 上预训练，直接外推到 $L_{\text{test}} = 32768$ 时，高频维与低频维分别面临什么几何现象？为什么 Llama 3 将基频 $\Theta$ 提高到 $500{,}000$ 有助于长上下文扩展？

---

**解答**：

1. **频率与波长计算**：
   公式 $\theta_j = \Theta^{-2j / d_k}$：
   - **最高频 $j = 0$**：
     $$
     \theta_0 = 10000^{0} = 1.0\text{ rad/token}, \qquad \lambda_0 = \frac{2\pi}{1.0} \approx \mathbf{6.28\text{ tokens}}
     $$
   - **最低频 $j = 63$**：
     $$
     \theta_{63} = 10000^{-126 / 128} = 10000^{-0.984375} \approx \mathbf{1.155 \times 10^{-4}\text{ rad/token}}, \qquad \lambda_{63} = \frac{2\pi}{\theta_{63}} \approx \mathbf{54{,}411\text{ tokens}}
     $$

2. **外推几何分析与增大 $\Theta$ 的作用**：
   - 在 $L_{\text{train}} = 4096$ 训练期间，高频维度（$\lambda_j \ll 4096$）已经历了数百次完整圆周旋转，模型对 $[0, 2\pi)$ 全相位都见过充分样本；
   - 但低频维度（如 $j = 63$，$\lambda_{63} \approx 54{,}411 > 4096$）在训练期间最大只旋转了 $4096 \times 1.155 \times 10^{-4} \approx 0.47\text{ rad}$（约 $27^\circ$）！直接外推到 $32{,}768$ 时，低频维旋转角跃升至 $3.78\text{ rad}$（超过 $216^\circ$），进入训练从未见过的分布外（OOD）相位区，导致长距注意力分数崩坏；
   - **提高基频 $\Theta$（如 $10{,}000 \to 500{,}000$，即 ABF / NTK 缩放思想）**：降低中低频通道的角速度 $\theta_j$，拉长对应波长 $\lambda_j$（$j=63$ 时波长扩大至约 $250\text{ 万}$ tokens），使目标长上下文内的低频相位依然落在训练分布的平滑弧段内，从而配合少量长上下文继续预训练即可稳定扩展窗口。
{% enddetails %}

{% details 思考题 4：MoE 负载均衡损失与路由坍缩的数值对比 %}
**题目**：一个 Top-1 MoE 层共有 $N = 8$ 个专家，批次大小 $T = 1024$ tokens，负载均衡辅助损失系数 $\alpha = 0.01$。
1. 计算完全均衡状态（每个专家分得 $128$ 个 token，平均路由概率均为 $1/8$）下的 $\mathcal{L}_{\text{aux}}$ 及梯度系数 $\frac{\partial \mathcal{L}_{\text{aux}}}{\partial p_i(x)}$；
2. 假设发生严重路由坍缩：前 2 个专家各吸走 $50\%$ 的 token（$f_1 = f_2 = 0.5$，其余 $f_3=\dots=f_8=0$），且它们的平均路由概率为 $P_1 = P_2 = 0.45$（其余 6 个专家各分得 $P_i = 0.10 / 6$）。计算此时的 $\mathcal{L}_{\text{aux}}$ 以及过载专家 $1$ 与空闲专家 $3$ 各自的梯度系数 $\frac{\partial \mathcal{L}_{\text{aux}}}{\partial p_i(x)}$。

---

**解答**：

1. **完全均衡状态**：
   - $f_i = P_i = \frac{1}{8} = 0.125$：
     $$
     \mathcal{L}_{\text{aux}}^{\text{bal}} = 0.01 \times 8 \times \sum_{i=1}^{8} (0.125 \times 0.125) = 0.08 \times 0.125 = \mathbf{0.01}
     $$
   - 任意专家 $i$ 的单 token 概率梯度：
     $$
     \frac{\partial \mathcal{L}_{\text{aux}}}{\partial p_i(x)} = \frac{\alpha N}{T} f_i = \frac{0.01 \times 8}{1024} \times 0.125 \approx \mathbf{9.77 \times 10^{-6}}
     $$
     所有专家承受完全相同的微小梯度（经 Softmax 雅可比矩阵投影后相互抵消，总合力为 $0$！）。

2. **严重路由坍缩状态**：
   - 辅助损失值：
     $$
     \mathcal{L}_{\text{aux}}^{\text{col}} = 0.01 \times 8 \times (0.5 \times 0.45 + 0.5 \times 0.45 + 0) = 0.08 \times 0.45 = \mathbf{0.036}
     $$
     比均衡态飙升了 **$3.6\times$**；
   - 过载专家 $1$ 的梯度：
     $$
     \frac{\partial \mathcal{L}_{\text{aux}}}{\partial p_1(x)} = \frac{0.08}{1024} \times 0.5 \approx \mathbf{3.91 \times 10^{-5}} \quad (\text{均衡态的 } 4\times)
     $$
   - 空闲专家 $3$ 的梯度：
     $$
     \frac{\partial \mathcal{L}_{\text{aux}}}{\partial p_3(x)} = \frac{0.08}{1024} \times 0 = \mathbf{0}
     $$
   - 反向传播中，专家 1、2 的 logits 受到强烈的负梯度下压，而专家 3–8 不受压制，Softmax 归一化自动将概率质量从过载专家转移到空闲专家，驱动系统恢复均衡。
{% enddetails %}
