---
title: L10 精学指南：LLM 推理系统、算术强度与无损加速推导
---

大语言模型从训练步入线上推理，硬件瓶颈会发生根本性反转：**监督训练是计算受限（Compute-Bound）的稠密矩阵乘，而自回归 Decode 是极度显存带宽受限（Memory-Bandwidth-Bound）的串行访存循环**。本精学指南围绕 CS336 Spring 2026 Lecture 10，通过逐步数学推导与系统账本，打通从 **Roofline 临界批大小 $B^*$**、**MHA/GQA/MLA 显存公式**、**投机采样无损分布定理** 到 **PagedAttention 与 PD 分离** 的完整底层逻辑。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. Roofline 与临界批大小 $B^*$</div>
    <p>H100 的算术强度拐点为 $295\text{ FLOP/byte}$。MLP Decode 需 $B > 295$ 才摆脱带宽墙，而 MHA Attention Decode 算术强度恒 $< 1$，无法靠增大 $B$ 改善。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 架构级 KV Cache 压缩</div>
    <p>从 GQA（跨头共享）、CLA（跨层共享）到 MLA（低秩潜向量 + 矩阵吸收 + 解耦 RoPE）与 DeepSeek-V4 稀疏压缩，直接削减每步读取的 KV 字节数。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. 量化、剪枝与无损投机采样</div>
    <p>W4A16（AWQ/GPTQ）压缩权重带宽；投机采样与 EAGLE 则利用「并行验证 $\approx$ 单步生成耗时」的不对称性，通过修正拒绝采样实现严格无损加速。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 动态在线服务系统</div>
    <p>Continuous Batching 消除长尾空转，PagedAttention / RadixAttention 解决碎片与前缀共享，Chunked Prefill 与 PD 分离最大化 SLO Goodput。</p>
  </div>
</div>

---

## 一、Prefill vs Decode：算术强度与临界批大小 $B^*$ 完整推导

![大语言模型推理的 Prefill 与 Decoding 两阶段数据流：Prefill 并行写入初始 KV Cache，Decode 逐 token 串行读写 KV Cache 直到生成 EOS](/assets/images/prefill-decode.png)

<div markdown="1" class="intuition-box">
<div class="box-label">核心系统直觉</div>

推理优化的一切问题都源于一个硬件事实：**GPU 的浮点算力增长速度远快于 HBM 显存带宽的增长速度**。在 NVIDIA H100 SXM 上，BF16 峰值算力为 $989\text{ TFLOP/s}$，HBM3 带宽为 $3.35\text{ TB/s}$。要让 Tensor Core 不至于空转，平均每从显存搬运 $1\text{ byte}$ 数据，就必须完成至少 $989 / 3.35 \approx 295$ 次浮点运算。

</div>

### 1.1 <span class="step-badge">Step 1</span> 单层矩阵乘与 SwiGLU MLP 的临界批大小 $B^*$

考虑 BF16（每元素 $2\text{ bytes}$）精度下的通用线性层 $Y = X W$，其中 $X \in \mathbb{R}^{B \times T \times D}$，$W \in \mathbb{R}^{D \times F}$，$Y \in \mathbb{R}^{B \times T \times F}$。将单个 SwiGLU MLP 块包含的三个权重矩阵（$W_{\text{up}}, W_{\text{gate}} \in \mathbb{R}^{D \times F}$，$W_{\text{down}} \in \mathbb{R}^{F \times D}$）合并记账：

- **总浮点运算量（FLOPs）**：每次矩阵乘消耗 $2BTDF$，三矩阵合计：

  $$\text{FLOPs}_{\text{MLP}} = 6 B T D F$$

- **总 HBM 访存量（Bytes）**：读取输入 $X$（$2BTD$）、读取三份权重（$6DF$）、写出门控与升维中间结果 $U, G$（$4BTF$）及输出 $Y$（$2BTD$），合计：

  $$\text{Bytes}_{\text{MLP}} = 4 B T D + 4 B T F + 6 D F$$

将两者相除得到精确的 MLP 算术强度：

$$\text{AI}_{\text{MLP}} = \frac{6 B T D F}{4 B T (D + F) + 6 D F} = \frac{B T}{\frac{2}{3} B T \left(\frac{1}{F} + \frac{1}{D}\right) + 1}$$

<div markdown="1" class="formula-card">
<div class="box-label">关键推导结论 · 临界批大小 $B^*$</div>

当批内总 token 数 $BT \ll D, F$（例如 Decode 阶段 $T = 1$，$D = 5120, F = 13824$）时，分母第一项趋近于 $0$，于是：

$$\text{AI}_{\text{MLP}} \approx B \cdot T$$

令算术强度等于硬件拐点 $I_{\text{hw}} = \dfrac{\text{Peak FLOP/s}}{\text{HBM BW}}$，即可解出 Decode 阶段（$T=1$）MLP 进入 Compute-Bound 的**临界批大小（Critical Batch Size）**：

$$B^* = \frac{\text{Peak FLOP/s}}{\text{HBM BW}} \cdot \frac{b}{2} \quad \xrightarrow{\text{BF16 } (b=2),\;\text{H100}} \quad B^* = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295$$

- 若采用 **FP8 权重 + BF16 算力**（或 W4A16，权重量化至 $b_w$ 字节，而计算仍在 BF16 峰值 $989\text{ TFLOP/s}$ 上执行）：权重读取量缩减为 $\frac{b_w}{2}$ 倍，算术强度提升至 $\frac{2}{b_w} B$，因此临界批大小下降为 $B^*_{\text{W4A16}} \approx 295 \times \frac{0.5}{2} \approx 74$！
- **单请求 Decode（$B=1, T=1$）**：$\text{AI}_{\text{MLP}} \approx 1\text{ FLOP/byte}$，GPU 算力利用率不足 $0.34\%$。

</div>

### 1.2 <span class="step-badge">Step 2</span> 为什么增大批大小 $B$ 救不了 Attention Decode？

现在对采用 FlashAttention（中间 $S \times T$ 注意力矩阵完全驻留片上 SRAM，不写回 HBM）的 MHA 层进行同样账本核算（历史上下文长度 $S$，本步查询长度 $T$，$D = NH$）：

- **总 FLOPs**：$Q K^\top$ 贡献 $2BSTD$，$\text{softmax}(A) V$ 贡献 $2BSTD$，合计 $\text{FLOPs}_{\text{Attn}} = 4 B S T D$；
- **总 HBM Bytes**：读取 $Q(B, T, D)$、$K(B, S, D)$、$V(B, S, D)$ 并写出 $Y(B, T, D)$，合计 $\text{Bytes}_{\text{Attn}} = 4 B S D + 4 B T D$。

两者相除，**批大小 $B$ 与隐藏维 $D$ 同时精确消去**：

$$\text{AI}_{\text{Attn}} = \frac{4 B S T D}{4 B (S + T) D} = \frac{S \cdot T}{S + T}$$

分别代入推理的两个阶段：

- **Prefill（$T = S$）**：$\text{AI}_{\text{Attn, prefill}} = \dfrac{S}{2}$。只要上下文 $S > 590$，H100 上的 Prefill 注意力即为 Compute-Bound；
- **Decode（$T = 1$）**：$\text{AI}_{\text{Attn, decode}} = \dfrac{S}{S + 1} < 1$！无论序列多长、无论并发批大小 $B$ 开到多大，MHA 的 Decode 注意力算术强度**永远严格小于 $1$**。

原因非常本质：在 MLP 中，$B$ 条请求**复用同一份全局权重**（权重字节数不随 $B$ 增长）；而在 Attention 中，每条请求拥有**各自独立的历史上下文**，读取的 KV Cache 字节数与 $B$ 严格线性同增，因此批处理无法提升单次 KV 读取的计算复用率。

### 1.3 <span class="step-badge">Step 3</span> 内存受限区的延迟-吞吐闭式函数与饱和上限

当整个 Decode 步处于 Memory-Bandwidth-Bound 时，每步耗时由读取全量权重 $M_{\text{param}}$（bytes）与批内所有序列的 KV Cache $B \cdot M_{\text{KV}}$（bytes）之和决定：

$$\text{Latency}(B) = \frac{M_{\text{param}} + B \cdot M_{\text{KV}}}{\text{BW}}, \qquad \text{Throughput}(B) = \frac{B}{\text{Latency}(B)} = \frac{B \cdot \text{BW}}{M_{\text{param}} + B \cdot M_{\text{KV}}}$$

对吞吐函数取 $B \to \infty$ 极限，可定义**带宽饱和特征批大小** $B_{\text{sat}} = \dfrac{M_{\text{param}}}{M_{\text{KV}}}$（此时权重读取与 KV 读取各占一半耗时）以及**单卡渐近吞吐天花板**：

$$T_{\max} = \lim_{B \to \infty} \text{Throughput}(B) = \frac{\text{BW}}{M_{\text{KV}}}$$

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>小批区（$B \ll B_{\text{sat}}$）：权重主导</h4>
    <p>延迟近似恒定为 $M_{\text{param}} / \text{BW}$（最优交互体验），吞吐量随 $B$ 近似线性增长。以 Llama 2 13B（$S=1024$）为例，$M_{\text{param}} = 26.03\text{ GB}$，$M_{\text{KV}} = 0.84\text{ GB}$，故 $B_{\text{sat}} \approx 31$。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>大批区（$B \gg B_{\text{sat}}$）：KV 主导</h4>
    <p>吞吐逼近天花板 $T_{\max} = \text{BW} / M_{\text{KV}}$（Llama 2 13B MHA 仅 $3,993\text{ tok/s}$），继续增大 $B$ 几乎不再提升吞吐，反而导致延迟线性恶化并触发 HBM 80 GB OOM（如 $B=256$ 需 $240.8\text{ GB}$）。</p>
  </div>
</div>

---

## 二、KV Cache 架构级压缩的统一公式与 MLA 矩阵吸收推导

既然 $T_{\max} = \text{BW} / M_{\text{KV}}$ 且最大并发批大小受制于 $(M_{\text{HBM}} - M_{\text{param}}) / M_{\text{KV}}$，**将单序列 $M_{\text{KV}}$ 压缩 $r$ 倍，不仅能将显存可容纳的最大批大小提高 $r$ 倍，还能将单卡吞吐上限直接拉高 $r$ 倍**。

![MHA、GQA、MQA 与 MLA 的 KV Cache 存储机制对比：从逐头全存、分组共享，演进至联合低秩潜在向量与解耦 RoPE 缓存](/assets/images/mla-schema.png)

### 2.1 跨架构统一 KV Cache 显存公式

设层数为 $L$、上下文长度为 $S$、每元素存储字节数为 $b$（BF16 取 $2$，FP8 KV Cache 取 $1$）、Query 头数为 $N$、KV 头数为 $K$、单头维为 $H$：

| 架构 | 单层单 token 缓存元素数 | 全模型单序列 KV Cache 字节数 $M_{\text{KV}}$ | 相比 MHA 的压缩倍率 | 付出的结构或计算权衡 |
| :--- | :---: | :---: | :---: | :--- |
| **MHA** | $2 N H$ | $2 L S N H \cdot b$ | $1\times$ | 基线；长上下文下显存与带宽灾难 |
| **GQA** | $2 K H$ | $2 L S K H \cdot b$ | $\dfrac{N}{K}\times$（如 $5\times$–$8\times$） | $G = N/K$ 个 Query 头共享同一组 KV；Decode 阶段 Attention 算术强度亦同步提升 $G$ 倍！ |
| **MQA** | $2 H$ | $2 L S H \cdot b$ | $N\times$ | 单 KV 头可能引发表达能力与训练稳定性折损 |
| **CLA**（每 $m$ 层共享） | $\dfrac{2 K H}{m}$ | $\dfrac{2 L S K H}{m} \cdot b$ | $\dfrac{m N}{K}\times$ | 与 GQA 正交；深层跨层复用浅层 KV |
| **MLA**（DeepSeek-V2/V3） | $d_c + d_R$ | $L S (d_c + d_R) \cdot b$ | $\dfrac{2 N H}{d_c + d_R}\times$（如 $56.9\times$） | 需解耦 RoPE（$d_R = 64$），推理需执行矩阵吸收以省去显式解压 |
| **Sliding Window**（窗口 $W$） | $2 K H$（仅存最近 $W$ 步） | $2 L \min(S, W) K H \cdot b$ | $O(S / W)\times$ | 纯局部层损失长程检索能力，需与全局注意力交替构成 Hybrid 层 |

<div markdown="1" class="intuition-box">
<div class="box-label">一个容易忽略的隐藏红利：GQA 同时提升了 Attention 的算术强度</div>

在 GQA 中，$G = N/K$ 个不同的 Query 头共用同一份从 HBM 读取的 $K, V$ 缓存。因此每次读取 $4 B S K H$ 字节的 KV 缓存，能够支撑 $4 B S N H = 4 G B S K H$ 次浮点运算，使得 Decode Attention 的算术强度从 MHA 的 $\dfrac{S}{S+1} < 1$ 提升到了：

$$\text{AI}_{\text{GQA, decode}} \approx G = \frac{N}{K}$$

以 Llama-3 70B（$N=64, K=8$）为例，GQA 直接把 Attention Decode 的算术强度提高了 $8\times$！

</div>

![GQA 推理速度收益对比：在 T5-XXL 上，GQA-8 的解码步耗时大幅低于 MHA 并逼近 MQA](/assets/images/gqa-speed.png)

![CLA 跨层 KV 共享结构示意图：每 m 层仅计算并缓存一次 KV，显著向外推移精度-显存 Pareto 前沿](/assets/images/cla-diagram.png)

### 2.2 MLA 的核心线性代数：矩阵吸收（Weight Absorption）与解耦 RoPE

初学者阅读 MLA 时常有一个疑问：如果推理每一步都需要把缓存里的低秩向量 $c_j^{KV} \in \mathbb{R}^{d_c}$ 通过 $k_j^C = W^{UK} c_j^{KV}$ 和 $v_j^C = W^{UV} c_j^{KV}$ 重新乘出来，岂不是白白增加了计算量与显存回写？答案在于利用**矩阵乘法结合律**进行离线吸收：

<span class="step-badge">Step 1</span> **Key 上投影矩阵吸收到 Query 侧**：对第 $t$ 步的隐藏状态 $h_t$ 与历史第 $j$ 步的压缩潜向量 $c_j^{KV}$，其内容注意力分数为：

$$(q_t^C)^\top k_j^C = (W^{UQ} c_t^Q)^\top (W^{UK} c_j^{KV}) = (c_t^Q)^\top \underbrace{\big((W^{UQ})^\top W^{UK}\big)}_{\text{离线合并为等效投影矩阵 } \widetilde{W}_Q} c_j^{KV}$$

这意味着：推理 Decode 阶段**根本不需要对历史 $S$ 个位置逐一恢复高维 $k_j^C$**！只需要对当前这 $1$ 个新 token 计算一次吸收后的等效查询向量 $\tilde{q}_t^C = \widetilde{W}_Q^\top c_t^Q \in \mathbb{R}^{d_c}$，然后直接与缓存中的低秩 $c_j^{KV}$ 做内积即可（本质上化为了在潜空间维度 $d_c$ 上执行的 MQA！）。

<span class="step-badge">Step 2</span> **Value 上投影矩阵吸收到输出投影 $W^O$ 侧**：同理，注意力加权和满足：

$$W^O \left(\sum_{j=1}^S a_{tj} W^{UV} c_j^{KV}\right) = \underbrace{(W^O W^{UV})}_{\text{合并为 } \widetilde{W}_O} \left(\sum_{j=1}^S a_{tj} c_j^{KV}\right)$$

先在低维空间直接对 $c_j^{KV}$ 按注意力权重 $a_{tj}$ 求和，最后仅对聚合后的单个向量乘一次 $\widetilde{W}_O$。

<span class="step-badge">Step 3</span> **为什么标准 RoPE 会破坏吸收？** 若把位置相关旋转矩阵 $R_m$ 直接夹在 $q_t$ 与 $k_j$ 中间，点积变为 $(c_t^Q)^\top (W^{UQ})^\top R_{t-j} W^{UK} c_j^{KV}$。由于 $R_{t-j}$ 随相对距离 $(t-j)$ 变化且与 $W^{UK}$ 不可交换，$(W^{UQ})^\top$ 无法跨越 $R_{t-j}$ 与 $W^{UK}$ 合并！因此 MLA 拆出一条独立的低维 **Decoupled RoPE** 分支：$q_t^R = \text{RoPE}(W^{QR} c_t^Q)$ 与所有头共享的 $k_j^R = \text{RoPE}(W^{KR} h_j) \in \mathbb{R}^{64}$，总注意力 logits 为两部分相加：

$$\text{score}_{tj} = \frac{(\tilde{q}_t^C)^\top c_j^{KV} + (q_t^R)^\top k_j^R}{\sqrt{d_{\text{head}} + d_R}}$$

从而同时保住了 RoPE 的外推位置感知能力、$576$ 维极小 KV 缓存与免解压矩阵吸收。

面向百万上下文（1M tokens），**DeepSeek-V4（2026）** 在此基础上进一步引入 Token-Level Compressor、Lightning Indexer 与 Top-$k$ Selector，将局部精确滑动窗口与稀疏精选压缩历史拼接，实现了超长上下文下的亚线性 KV 访存：

![DeepSeek-V4 百万上下文注意力流水线：Sliding Window KV + Token-Level Compressor + Lightning Indexer Top-k 选择器](/assets/images/deepseek-v4-attention.png)

---

## 三、量化（AWQ）与剪枝蒸馏（Minitron）机制剖析

当单卡带宽受限于权重读取 $M_{\text{param}}$（即 $B \ll B_{\text{sat}}$ 的低延迟交互场景）时，**仅权重量化（W4A16 / W3A16）** 是最直接有效的加速器：把每个权重从 16 bit 压至 4 bit，权重搬运体积直接缩减 $4\times$，理想延迟最高可下降接近 $4\times$。

### 3.1 为什么 AWQ 的「先缩放后量化」能击败朴素 RTN 与混合精度？

![AWQ 通道缩放量化机制对比：(a) RTN INT3 崩溃（PPL 43.2）；(b) 1% 显著权重保留 FP16 恢复精度（PPL 13.0）但硬件不规整；(c) AWQ 缩放后再均匀量化兼得 PPL 13.0 与高硬件效率](/assets/images/awq-schema.png)

设量化步长（scale）由一组权重的最大绝对值决定：$\Delta = \frac{\max(|w|)}{2^{N-1}-1}$，则均匀量化误差满足 $|\text{Round}(w/\Delta) \cdot \Delta - w| \le \frac{\Delta}{2}$。如果对权重通道 $i$ 乘以缩放因子 $s_i > 1$，并对对应的输入激活通道 $i$ 除以 $s_i$：

$$Y = \sum_i X_i W_i = \sum_i \left(\frac{X_i}{s_i}\right) (s_i W_i)$$

当某一组（例如 128 个权重）中只有极少数（$0.1\%\text{–}1\%$）对应大激活 $|X_i|$ 的显著权重被放大 $s_i > 1$ 倍，且放大后未显著推高整组最大幅值 $\Delta'$（即 $\Delta' \approx \Delta$）时，该显著通道经量化-反量化后引入的输出误差变为：

$$\text{Err}_i = \frac{X_i}{s_i} \cdot \left(Q(s_i W_i) - s_i W_i\right) \approx \frac{X_i}{s_i} \cdot \frac{\Delta'}{2} \approx \frac{1}{s_i} \cdot \text{Err}_i^{\text{orig}}$$

可见，**激活幅值越大的通道，只要适度放大其权重缩放因子 $s_i$，其输出量化误差就能按 $1/s_i$ 比例缩小**，同时所有权重依然统一以规整的 INT4/INT3 格式存储，彻底消除了混合精度带来的非规整访存与分支开销！

在结构级压缩方面，NVIDIA **Minitron** 则揭示了另一条高性价比路径：与其从零预训练小模型，不如基于已充分预训练的大模型（如 Nemotron-4 15B），用 1024 条校准样本识别并裁剪冗余的层、注意力头和隐藏维，再通过轻量化知识蒸馏修复（成本降低 **$40\times$**，MMLU 反高 **$9\%$**）。

![NVIDIA Minitron 结构化剪枝与蒸馏修复结果：从 15B 剪枝蒸馏得到的 Minitron 8B 在极低 token 预算下大幅超越从头训练的同规模模型](/assets/images/pruning-kd.png)

---

## 四、投机采样（Speculative Decoding）分布精确等价性的严格证明

与量化和剪枝不同，**投机采样（Speculative Decoding）** 属于**严格无损加速**：它不会改变哪怕 $10^{-16}$ 的目标输出概率分布。

![Speculative Sampling 算法流程（Chen et al., 2023 Algorithm 2）：注意该截图记号中目标模型为 q、草稿模型为 p；下文证明将采用行业更通用的目标分布 p(x) 与草稿分布 q(x)，数学完全等价](/assets/images/speculative-sampling-algorithm.png)

<div markdown="1" class="intuition-box">
<div class="box-label">符号对照提醒</div>

在文献中存在两套字母习惯：
- **Leviathan et al. (2023)**（及本节下方完整证明）：**$p(x)$ 表示目标大模型分布，$q(x)$ 表示草稿小模型分布**，残差分布为 $(p(x) - q(x))_+$。
- **Chen et al. (2023)**（及上方 Algorithm 2 截图与 `lecture_10.py`）：字母恰好对调（$q$ 为目标，$p$ 为草稿）。

两套记号描述的是**完全相同的算法与定理**，阅读代码与论文时只需确认「分子是目标模型，分母是草稿模型」即可。

</div>

### 4.1 修正拒绝采样保持目标分布 $p(x)$ 严格不变的 4 步证明

固定任意给定前缀，设词表为有限离散集合 $\mathcal{V}$，目标大模型在当前位置的真实概率分布为 $p(x)$，草稿小模型的提议分布为 $q(x)$（满足 $\sum_{x \in \mathcal{V}} p(x) = \sum_{x \in \mathcal{V}} q(x) = 1$）。

**采样规则**：
1. 从草稿模型采样候选 token $\tilde{x} \sim q(\cdot)$；
2. 以接受概率 $\alpha(\tilde{x}) = \min\left(1,\, \dfrac{p(\tilde{x})}{q(\tilde{x})}\right)$ 接受 $\tilde{x}$ 作为输出 $X$；
3. 若被拒绝（概率 $1 - \alpha(\tilde{x})$），则从**归一化残差分布** $p_{\text{res}}(x)$ 中重新采样 $X \sim p_{\text{res}}(\cdot)$，其中：

   $$p_{\text{res}}(x) \triangleq \frac{(p(x) - q(x))_+}{\sum_{x' \in \mathcal{V}} (p(x') - q(x'))_+}, \qquad (u)_+ \triangleq \max(0, u)$$

下面逐步证明：**对任意 $x \in \mathcal{V}$，最终输出 $X$ 满足 $P(X = x) \equiv p(x)$**。

<div markdown="1" class="formula-card">
<div class="box-label"><span class="step-badge">Step 1</span> 计算某 token $x$ 被「直接采出且接收」的联合概率与总接受率 $\beta$</div>

事件「草稿采出 $x$ 且被接收」的概率为：

$$P(\tilde{x} = x \text{ 且接收}) = q(x) \cdot \min\left(1, \frac{p(x)}{q(x)}\right) = \min\big(q(x),\, p(x)\big)$$

（当 $q(x) = 0$ 时约定该项为 $0$，与 $\min(0, p(x)) = 0$ 一致。）

对全词表求和，得到单步草稿的**总接受概率 $\beta$**：

$$\beta \triangleq P(\text{接收}) = \sum_{x' \in \mathcal{V}} \min\big(p(x'),\, q(x')\big)$$

注意 $\beta = 1 - \text{TV}(p, q)$，其中 $\text{TV}(p, q) = \frac{1}{2}\sum_{x'} |p(x') - q(x')|$ 是两个分布的总变差距离（Total Variation Distance）。草稿与目标越接近，$\beta$ 越趋近于 $1$。

</div>

<div markdown="1" class="formula-card">
<div class="box-label"><span class="step-badge">Step 2</span> 证明残差分布的归一化常数恰好等于总拒绝概率 $1 - \beta$</div>

利用恒等式 $a - \min(a, b) = \max(0, a - b) = (a - b)_+$，对总拒绝概率 $1 - \beta$ 展开：

$$1 - \beta = \sum_{x' \in \mathcal{V}} p(x') - \sum_{x' \in \mathcal{V}} \min\big(p(x'),\, q(x')\big) = \sum_{x' \in \mathcal{V}} \Big(p(x') - \min\big(p(x'),\, q(x')\big)\Big) = \sum_{x' \in \mathcal{V}} \big(p(x') - q(x')\big)_+$$

由此立刻得到两个关键事实：
1. 若 $\beta = 1$（即 $p \equiv q$），永不触发拒绝分支，直接 100% 接收草稿；
2. 若 $\beta < 1$，则残差分布 $p_{\text{res}}(x)$ 的分母严格大于 $0$ 且**精确等于 $1 - \beta$**：

   $$p_{\text{res}}(x) = \frac{\big(p(x) - q(x)\big)_+}{1 - \beta}$$

</div>

<div markdown="1" class="formula-card">
<div class="box-label"><span class="step-badge">Step 3</span> 应用全概率公式，精确抵消分母并还原 $p(x)$</div>

对于任意目标词表元素 $x \in \mathcal{V}$，最终输出 $X = x$ 只能通过两条互斥路径之一实现：（a）草稿直接采出 $x$ 且被接收；（b）草稿采出任意 token 但被拒绝，随后在残差分布中重采样得到 $x$。因此：

$$P(X = x) = P(\tilde{x} = x \text{ 且接收}) + P(\text{拒绝}) \cdot p_{\text{res}}(x)$$

将 Step 1 与 Step 2 的结果代入：

$$P(X = x) = \min\big(p(x),\, q(x)\big) + (1 - \beta) \cdot \frac{\big(p(x) - q(x)\big)_+}{1 - \beta} = \min\big(p(x),\, q(x)\big) + \max\big(0,\, p(x) - q(x)\big)$$

按大小关系分两种情形检验：
- 若 $p(x) \le q(x)$（草稿过度采样 $x$）：右式 $= p(x) + 0 = p(x)$；
- 若 $p(x) > q(x)$（草稿欠采样 $x$）：右式 $= q(x) + (p(x) - q(x)) = p(x)$。

**证毕！** 对一切 $x \in \mathcal{V}$，恒有 $P(X = x) = p(x)$。

</div>

<div markdown="1" class="formula-card">
<div class="box-label"><span class="step-badge">Step 4</span> 推广至 $K$ 步草稿与期望端到端加速比闭式公式</div>

由于在多步草稿 $\tilde{x}_1, \dots, \tilde{x}_K$ 的顺序校验中，只要第 $t$ 步被接收，条件前缀就精确推进到 $(x_{\le n}, \tilde{x}_{1:t})$，按数学归纳法每一步都严格服从目标条件分布；一旦在首次拒绝步从残差分布采样出修正 token，后续草稿全部作废；若全部 $K$ 步均被接收，再从目标模型已经并行算好的第 $K+1$ 组分布采样 $1$ 个奖励 token。

若各步的边际接受率近似独立同为 $\beta$，则单轮产出的有效 token 数量 $N_{\text{tok}} \in \{1, 2, \dots, K+1\}$ 服从截断几何分布：$P(N_{\text{tok}} \ge m) = \beta^{m-1}$（对 $m = 1, \dots, K+1$），其数学期望为：

$$\mathbb{E}[N_{\text{tok}}] = \sum_{m=1}^{K+1} P(N_{\text{tok}} \ge m) = \sum_{m=0}^{K} \beta^m = \frac{1 - \beta^{K+1}}{1 - \beta}$$

设草稿模型单步耗时与目标模型单步验证耗时的比值为 $c = t_{\text{draft}} / t_{\text{target}}$（通常 $c \in [0.02, 0.1]$），且忽略目标模型并行验证 $K+1$ 个 token 相对单 token 的微小延迟增幅，则单轮耗时为 $(K c + 1) t_{\text{target}}$，从而得出**端到端期望加速比**：

$$\text{Speedup}(K, \beta, c) = \frac{\mathbb{E}[N_{\text{tok}}]}{K c + 1} = \frac{1 - \beta^{K+1}}{(1 - \beta)(K c + 1)}$$

</div>

为进一步压低 $c$ 并拉高 $\beta$，现代推理引擎广泛采用 **Medusa**（并行多头预测）与 **EAGLE / EAGLE-2 / EAGLE-3**（直接基于目标模型倒数第二层高层特征与 token 嵌入进行单层自回归草稿，彻底摆脱独立草稿小模型的词表与部署负担）：

![四大草稿生成范式架构对比：Speculative Sampling、Lookahead、Medusa 与 EAGLE](/assets/images/medusa-eagle.png)

---

## 五、动态服务系统：显存碎片治理与 PD 分离机理

在多用户在线并发环境下，系统层优化的目标是**在满足严格 TTFT / TPOT SLO 的前提下，最大化有效吞吐（Goodput）**。

![传统连续 KV Cache 预分配造成的显存碎片（内部碎片、外部碎片与提前保留浪费）](/assets/images/paged-attention-fragmentation.png)

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Orca：Continuous & Selective Batching</h4>
    <p>调度粒度从请求级降至单步迭代级，消除长尾请求阻塞；Attention 逐序列变长执行，非 Attention 层将变长序列展平拼接为 $[\sum L_i, H]$ 统一 GEMM，实现零 Padding 计算。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>vLLM：PagedAttention & CoW</h4>
    <p>借用 OS 虚拟内存分页，将 KV 切分为固定块（如 $B_{\text{blk}}=16$ tokens），经 Block Table 映射到非连续物理块。彻底消除外部碎片，内部碎片压至 $<4\%$，并支持前缀共享与块级写时复制（CoW）。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>SGLang：RadixAttention</h4>
    <p>将历史 KV 块组织在基数树（Radix Tree）中配合 LRU 淘汰，跨请求自动最长前缀匹配复用，高度适配多轮对话、树搜索与复杂 Agentic 工作流。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>Chunked Prefill & PD 分离</h4>
    <p>Chunked Prefill 将长 Prompt 切块与 Decode 混批以消除 ITL 尖刺；PD Disaggregation 则将 Compute-Bound 的 Prefill 与 Bandwidth-Bound 的 Decode 物理拆池、通过 RDMA 传 KV，彻底解耦双 SLO 冲突。</p>
  </div>
</div>

![PagedAttention 的逻辑块表到非连续物理显存块映射：两条独立请求的逻辑 KV 块被透明映射到非连续物理块](/assets/images/paged-attention-logical.png)

![并行采样（Parallel Sampling）中多条回复分支共享前缀物理块并在分叉写入时执行块级写时复制（Copy-on-Write）](/assets/images/paged-attention-parallel.png)

<div markdown="1" class="takeaway">

**全章系统心智模型**：设计或调优一套 LLM 推理栈时，始终按以下顺序自底向上诊断——（1）先查 **Roofline 算术强度**：是权重带宽受限（上 W4A16/FP8 量化、加大 $B$ 或上投机采样/EAGLE），还是 KV 容量/带宽受限（上 GQA/MLA/FP8 KV Cache/滑动窗口）？（2）再查 **动态显存与调度效率**：是否因连续预留导致 OOM（启用 PagedAttention），是否存在大量共享系统提示词（启用 RadixAttention / Prefix Caching），是否出现长 Prompt 阻塞 Decode 延迟（启用 Chunked Prefill 或 PD 分离）？

</div>

---

## 六、定量自测练习

{% details 思考题 1：70B GQA 模型在 4×H100 上的显存上限、延迟与吞吐核算 %}
假设在 **4 张 NVIDIA H100 SXM（单卡 $80\text{ GB}$ HBM、$3.35\text{ TB/s}$ 带宽）** 上采用张量并行（TP=4）部署一个 Llama-3 70B 风格模型（BF16 精度，忽略通信开销与激活显存）：
- 模型参数量 $70\text{ B}$，层数 $L = 80$，Query 头数 $N = 64$，GQA KV 头数 $K = 8$，单头维 $H = 128$；
- 所有并发请求的上下文长度均为 $S = 8192$。

请计算：
1. 单条序列的 KV Cache 占用多少 GB（以十进制 $10^9\text{ bytes} = 1\text{ GB}$ 计）？
2. 4 卡聚合显存（$320\text{ GB}$）最多能同时容纳多少条并发请求 $B_{\max}$？
3. 在 $B = 1$、$B = 32$ 与 $B = B_{\max}$ 三种批大小下，理论最小单步延迟（ms/token）与理论最大吞吐量（tokens/s）各为多少？

---

**解答**：

1. **单序列 KV Cache 大小**：

   $$M_{\text{KV}} = S \cdot (K \cdot H) \cdot L \cdot 2_{\text{K\&V}} \cdot 2_{\text{BF16}} = 8192 \times (8 \times 128) \times 80 \times 4 = 2.6844 \times 10^9\text{ bytes} \approx 2.68\text{ GB} \quad (= 2.50\text{ GiB})$$

2. **最大并发批大小 $B_{\max}$**：
   - BF16 权重总显存：$M_{\text{param}} = 70 \times 10^9 \times 2 = 140\text{ GB}$；
   - 可用于 KV Cache 的剩余显存：$320 - 140 = 180\text{ GB}$；
   - 最大并发数：$B_{\max} = \lfloor 180 / 2.6844 \rfloor = \mathbf{67}$ 条请求。

3. **不同批大小下的延迟与吞吐量**（4 卡聚合 HBM 带宽 $\text{BW}_{\text{agg}} = 4 \times 3.35 = 13.4\text{ TB/s}$）：
   - **$B = 1$**：总访存 $142.68\text{ GB}$，延迟 $= \frac{142.68 \times 10^9}{13.4 \times 10^{12}} = \mathbf{10.65\text{ ms/token}}$，吞吐 $= \mathbf{93.9\text{ tokens/s}}$；
   - **$B = 32$**：总访存 $140 + 32 \times 2.6844 = 225.90\text{ GB}$，延迟 $= \mathbf{16.86\text{ ms/token}}$，吞吐 $= \frac{32}{0.01686} = \mathbf{1,898.2\text{ tokens/s}}$；
   - **$B = 67$**：总访存 $140 + 67 \times 2.6844 = 319.85\text{ GB}$，延迟 $= \mathbf{23.87\text{ ms/token}}$，吞吐 $= \frac{67}{0.02387} = \mathbf{2,806.9\text{ tokens/s}}$。

注意即便在最大并发 $B=67$ 时，该配置下 KV Cache 占用（$179.85\text{ GB}$）已经超过模型权重本身（$140\text{ GB}$），成为显存与带宽的双重主导项。
{% enddetails %}

{% details 思考题 2：MLA 相对 MHA 与 GQA-8 的 KV Cache 压缩倍率与吸收条件 %}
考虑 DeepSeek-V2 风格的注意力配置：Query 头数 $N = 128$，单头维 $H = 128$（即 $NH = 16384$）。在 MLA 中，压缩潜向量维度为 $d_c = 512$，解耦 RoPE 共享键向量维度为 $d_R = 64$。

1. 分别计算每层每 token 在标准 MHA、GQA-8（$K = 8$）以及 MLA 下需要缓存的标量元素个数，并求 MLA 相比 MHA 和 GQA-8 的压缩倍数；
2. 为什么如果在 MLA 中不对 RoPE 做解耦，而是直接对恢复出的键向量 $k_j = \text{RoPE}(W^{UK} c_j^{KV})$ 施加旋转编码，就会导致推理期显存读写和计算量大幅反弹？

---

**解答**：

1. **每层每 token 缓存元素数与压缩比**：
   - **MHA**：$2 N H = 2 \times 128 \times 128 = \mathbf{32,768}$ 个元素；
   - **GQA-8**：$2 K H = 2 \times 8 \times 128 = \mathbf{2,048}$ 个元素；
   - **MLA**：$d_c + d_R = 512 + 64 = \mathbf{576}$ 个元素。
   - 压缩倍率：MLA 相比同等头数的 MHA 压缩了 $\frac{32768}{576} \approx \mathbf{56.89\times}$（削减 $98.24\%$）；即使相比已经压缩 $16\times$ 的 GQA-8，MLA 仍进一步压缩了 $\frac{2048}{576} \approx \mathbf{3.56\times}$！

2. **不解耦 RoPE 破坏矩阵吸收的原因**：
   在计算第 $t$ 步与第 $j$ 步的注意力内积时，若直接对上投影后的 $K$ 施加位置旋转矩阵 $R_j$，则内积为 $(R_t W^{UQ} c_t^Q)^\top (R_j W^{UK} c_j^{KV}) = (c_t^Q)^\top (W^{UQ})^\top R_{j-t} W^{UK} c_j^{KV}$。由于旋转矩阵 $R_{j-t}$ 依赖于历史位置 $j$ 且与一般稠密矩阵 $W^{UK}$ **不满足乘法交换律**，无法提前离线合并 $(W^{UQ})^\top W^{UK}$。这就迫使推理引擎在每一步 Decode 时都必须把全部 $S$ 个历史潜向量重新乘以 $W^{UK}$ 展开成 $S \times 16384$ 的庞大张量，不仅多出 $O(S d_c NH)$ 的额外矩阵乘，还会把巨大的临时 $K$ 张量重新打回 HBM，丧失 MLA 的低带宽优势。解耦 RoPE 将位置敏感内积隔离在极小的 $d_R=64$ 维度上，使占主体的 $d_c=512$ 内容维度保持纯线性、可完全吸收。
{% enddetails %}

{% details 思考题 3：投机采样的期望产出 token 数、端到端加速比与最优草稿步数 $K^*$ %}
设某投机采样系统中，草稿模型每步前向耗时仅为目标模型单步验证耗时的 $c = 0.05$（即草稿模型快 $20\times$），且在代码补全任务上单步边际接受率稳定在 $\beta = 0.80$（假设各步独立且忽略目标模型并行验证 $K+1$ 个 token 带来的微弱额外耗时）。

1. 当草稿步数 $K = 5$ 时，平均每轮投机循环能产生多少个有效 token？端到端净加速比是多少？
2. 如果继续盲目增大 $K$（例如设 $K = 8$ vs $K = 9$），净加速比还会单调递增吗？求出该参数下的最优整数 $K^*$。

---

**解答**：

1. **$K = 5$ 时的期望产出与净加速比**：
   - 每轮期望生成的有效 token 数：

     $$\mathbb{E}[N_{\text{tok}}] = \frac{1 - \beta^{K+1}}{1 - \beta} = \frac{1 - 0.8^6}{1 - 0.8} = \frac{1 - 0.262144}{0.2} = \mathbf{3.689\text{ tokens/轮}}$$

   - 每轮耗时相对目标模型单步耗时的倍率：$K c + 1 = 5 \times 0.05 + 1 = 1.25$；
   - 端到端净加速比：

     $$\text{Speedup}(5) = \frac{3.6893}{1.25} \approx \mathbf{2.95\times}$$

2. **最优草稿步数 $K^*$ 的权衡分析**：
   不会单调递增！因为分子的几何级数上界被锁死在 $\frac{1}{1-\beta} = 5$（每增加 1 步带来的边际 token 收益按 $\beta^{K+1}$ 指数衰减），而分母的草稿耗时 $K c + 1$ 始终以恒定斜率 $c = 0.05$ 线性增长。逐一比较邻近整数：
   - $K = 7$：$\mathbb{E}[N_{\text{tok}}] = 4.161$，耗时 $1.35$，加速比 $= 3.082\times$；
   - **$K = 8$**：$\mathbb{E}[N_{\text{tok}}] = 4.329$，耗时 $1.40$，加速比 $= \mathbf{3.092\times}$（峰值）；
   - $K = 9$：$\mathbb{E}[N_{\text{tok}}] = 4.463$，耗时 $1.45$，加速比 $= 3.078\times$（开始回落）。

   因此该参数下的最优步数为 **$K^* = 8$**。在实际硬件上，由于目标模型验证步数变长时小批验证耗时也会略微抬升，工程最优 $K^*$ 通常略小于理论值（常见 $K \in [4, 6]$）。
{% enddetails %}

{% details 思考题 4：PagedAttention 的内部碎片量化与前缀共享显存收益 %}
某线上客服模型支持最大序列长度 `max_seq_len = 4096`，实际请求的平均总长度为 $1000$ tokens。现将传统静态连续预分配切换为块大小为 $B_{\text{blk}} = 16$ tokens 的 PagedAttention：

1. 对比切换前后，仅考虑**内部碎片**时，单条请求的 KV Cache 平均显存浪费率分别是多少？
2. 若当前有 $64$ 条并发请求，共享一段长为 $2048$ tokens 的系统提示词（System Prompt + 工具 Schema），随后每条请求各自生成 $256$ tokens 的独立回复。开启块级前缀共享与写时复制（CoW）后，总共需要占用多少个物理 KV 块？相比不共享节省了多少倍显存？

---

**解答**：

1. **内部碎片浪费率对比**：
   - **传统静态预分配**：为每条请求预留 $4096$ 个 token 槽位，实际平均只用 $1000$ 个，平均浪费 $3096$ 个槽位，浪费率为：

     $$\frac{4096 - 1000}{4096} = \mathbf{75.59\%}$$

   - **PagedAttention（$B_{\text{blk}} = 16$）**：只有每条序列的最后一个块可能未填满，空槽位在 $\{0, 1, \dots, 15\}$ 上均匀分布，平均每条序列仅浪费 $\frac{15}{2} = 7.5$ 个 token 槽位。相对平均分配的 $1007.5$ 个槽位，内部碎片率骤降至：

     $$\frac{7.5}{1000 + 7.5} \approx \mathbf{0.74\%}$$

     （即使加上少量外部调度余量，总浪费依然远低于 $4\%$。）

2. **共享前缀 + CoW 的物理块节省倍率**：
   - 共享系统提示词占用的块数：$2048 / 16 = 128$ 个物理块（正好对齐整块，所有 $64$ 条请求的 Block Table 前 $128$ 项指向完全相同的 $128$ 个物理块，`ref_count = 64`）；
   - 每条请求的独立生成部分占用：$256 / 16 = 16$ 个独占物理块；
   - **不共享前缀时**总物理块数：$64 \times (128 + 16) = \mathbf{9,216}$ 块；
   - **开启前缀共享与 CoW 后**总物理块数：$128 + 64 \times 16 = \mathbf{1,152}$ 块；
   - 显存压缩倍率：$\dfrac{9216}{1152} = \mathbf{8.0\times}$！同时这 $2048$ tokens 的系统提示词 Prefill 只需计算一次即可被全部并发请求零拷贝复用，显著降低 TTFT。
{% enddetails %}
