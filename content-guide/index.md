---
title: Stanford CS336 (Spring 2026)：从零构建大语言模型（交互精学版）
---

欢迎来到 **Stanford CS336: Language Modeling from Scratch (Spring 2026)** 中文交互精学版。本课程由斯坦福大学 Percy Liang 与 Tatsunori Hashimoto 联合执教，面向希望彻底掌握现代大语言模型底层机制与系统工程的研究者与工程师。与常规 AI 课程不同，CS336 **禁止使用 `transformers.Trainer` 等高层训练框架封装**，要求从原始字节、张量与 GPU 硬件指令出发，亲手构建完整的大语言模型全栈系统。

<div class="interactive-widget" data-widget="cs336-roadmap"></div>

---

## 一、五大课程单元全景（The 5-Unit Arc）

CS336 将大语言模型从数据到部署的完整生命周期拆解为 **5 个递进工程单元**，对应 **17 讲核心正课 + 2 场客座讲座 + 5 项硬核编程作业（A1–A5）**：

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">Unit 1 · 基础与现代架构 (L1–L4 · A1)</div>
    <p>手写 Byte-level BPE、Pre-Norm RMSNorm、SwiGLU、RoPE、AdamW 与 FLOPs/显存账本，延展至 GQA/MLA、线性注意力与 MoE。<br />→ <a href="basics-tokenization-accounting/">Part 1</a> · <a href="architectures-moe/">Part 2</a></p>
  </div>
  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">Unit 2 · 系统、并行与推理 (L5–L8, L10 · A2)</div>
    <p>剖析 A100/H100/B200 与 TPU 硬件、Roofline 与 Nsight，手写 Triton FlashAttention-2，打通 DDP/ZeRO/TP/PP 与推理优化。<br />→ <a href="gpus-kernels-triton/">Part 3</a> · <a href="parallelism/">Part 4</a> · <a href="inference/">Part 6</a></p>
  </div>
  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">Unit 3 · 缩放定律与超参迁移 (L9, L11 · A3)</div>
    <p>从单点调参转向缩放配方（Scaling Recipe），推导 Chinchilla IsoFLOP、推理最优过训练权衡与 μP 跨尺度超参迁移。<br />→ <a href="scaling-laws/">Part 5</a></p>
  </div>
  <div markdown="1" class="guide-card accent-red">
    <div class="guide-card-title">Unit 4 · 评测与预训练数据 (L12–L14 · A4)</div>
    <p>建立基准评测与污染检验体系（含 ARC-AGI-3 / Agent 基准），手写 Common Crawl 抽取、分类器过滤、MinHash 去重与配比。<br />→ <a href="evaluation/">Part 7</a> · <a href="data-engineering/">Part 8</a></p>
  </div>
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">Unit 5 · 对齐、RLVR 与多模态 (L15–L17 · A5)</div>
    <p>掌握 SFT、奖励模型、PPO/DPO 与可验证奖励 GRPO 推理强化学习，并拓展至 CLIP/LLaVA/Qwen-VL/Chameleon 多模态架构。<br />→ <a href="post-training-rlvr/">Part 9</a> · <a href="multimodality/">Part 10</a> · <a href="assignments/">Part 11</a></p>
  </div>
</div>

---

## 二、为什么必须“从零手写”？第一性原理与 2026 前沿演进

<div markdown="1" class="intuition-box">
<div class="box-label">核心洞察 · 抽象泄漏与效率第一性原理</div>

从 2016 年自写模型训练、2018 年下载 BERT 微调，到 2026 年调用黑盒 API 构建智能体，抽象层级越高，底层实现越不可见。但大语言模型的抽象是严重**泄漏（Leaky）**的：BPE 切分边界直接制约代码与算术表现，HBM 带宽决定了自回归解码吞吐上限，数据去重与混合比例左右模型涌现能力。

CS336 将 Rich Sutton 的 *The Bitter Lesson* 提炼为一条量化恒等式：

$$\text{Accuracy} = \text{Efficiency} \times \text{Resources}$$

在大规模训练中，“算法不重要”是误读；真正决定上限的是**能够随规模线性扩展的算法（Algorithms that scale）**。在算力、显存容量与互联带宽受限的物理约束下，分词、架构、核函数、并行切分、缩放定律与数据清洗的唯一共同目标是**最大化单位资源换取的模型精度**。
</div>

### 2.1 三类知识的跨规模迁移边界

学术界无法在课堂中直接复现耗资数亿美元或 23 万卡规模的前沿集群训练，而小模型（$<1\text{B}$）的 Attention/MLP 算力占比与能力涌现行为和千亿参数模型存在系统性差异。因此，本课程严格聚焦于**可跨规模迁移的知识**：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>完全可迁移：Mechanics + Mindset</h4>
    <ul>
      <li><strong>Mechanics（机制）</strong>：Transformer 张量流、FlashAttention 分块在线 Softmax、AllReduce/ReduceScatter 通信量、GRPO 组内相对优势。</li>
      <li><strong>Mindset（硬件与缩放思维）</strong>：任何代码改动先算 FLOPs、访存字节与算术强度，用小规模 IsoFLOP 外推指导大规模实验。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>仅部分可迁移：Intuitions（经验直觉）</h4>
    <ul>
      <li>特定规模下的激活函数（如 SwiGLU）、归一化细节与数据配比，往往随参数量和 Token 规模变化而漂移。</li>
      <li>课程不盲从经验法则，而是通过开源技术报告（DeepSeek-V3/V4、OLMo 2/3、Qwen 3、Marin）与受控消融实验交叉验证。</li>
    </ul>
  </div>
</div>

### 2.2 Spring 2026 版六大核心更新

相比 Spring 2024 / 2025 往期课程，2026 春季版紧贴 2025–2026 工业界与开源界前沿完成了全面刷新：

- **DGX B200（Blackwell / `sm100`）硬件栈**：硬件核算与作业榜单全面升级至 B200（148 SM、192 GB HBM3e、8 TB/s 带宽、2.25 PFLOP/s BF16 稠密算力、1.8 TB/s NVLink 5.0、TMEM 与 NVL72 机架域），由 Modal 赞助算力，Assignment 1 榜单直接在单张 B200 上比拼 45 分钟 OpenWebText 困惑度。
- **DeepSeek-V3/V4 注意力与 2026 开源架构全景**：纳入 MLA 与 DeepSeek-V4 百万 Token 上下文高效注意力机制、无辅助损失 MoE 负载均衡、MTP 多步预测、Mamba-2/3 与 Gated DeltaNet，以及 Qwen 3、Kimi K2.5、GLM-5、OLMo 3、Nemotron 3 与 Marin 开源实践。
- **RLVR 与 GRPO 推理强化学习（L16 & A5）**：应对语言模型向自主智能体（Agents）的范式转移，系统讲解可验证奖励强化学习（RLVR）、去 Critic 化的 GRPO 目标函数与异步 Rollout 系统的吞吐-在策略权衡。
- **新一代交互式与代理评测（L12）**：引入 **ARC-AGI-3（2026 年 3 月交互式推理环境）**、Humanity's Last Exam（HLE）、SWE-rebench、Terminal-Bench 与 Cybench，并剖析污染检测与成本-能力帕累托前沿。
- **新增多模态基础模型专讲（L17，Percy）**：完整打通 CLIP/SigLIP 对比编码、LLaVA-OneVision AnyRes、Qwen2/3-VL M-RoPE 到 Chameleon 原生离散多模态 Omni 架构。
- **两场前沿客座讲座（L18–L19）**：特邀 **Daniel Selsam**（L18，数学推理与形式化前沿）与 **Dan Fu**（L19，GPU 核函数与 ThunderKittens / 高效系统架构），同时引入面向 Coding Agents 时代的教学型 `AGENTS.md` 规范。

![原始 Transformer 架构（Vaswani et al., 2017）：从这一基线出发，掌握现代 LLM 在归一化位置、激活函数、位置编码、注意力机制与 FFN 稀疏化上的每一项演进动机](/assets/images/transformer-architecture.png)

---

## 三、从零手写 LLM 算力与显存心算速查表

在 CS336 中，编写任何模型或系统代码前，第一步都是完成**一阶资源核算（Back-of-the-Envelope Resource Accounting）**。下面从第一性原理分步推导整门课程最高频的 4 组核心公式与硬件基准。

<div markdown="1" class="formula-card">
<div class="box-label">心算核心公式 · 4 步掌握任意规模 LLM 的算力、显存与瓶颈判定</div>

<span class="step-badge">Step 1</span> **矩阵乘法与训练总算力 $C \approx 6ND$**

对一次矩阵乘 $Y = X W$，其中 $X \in \mathbb{R}^{B \times d_{\text{in}}}$、$W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$，输出矩阵共 $B \cdot d_{\text{out}}$ 个元素，每个元素需做 $d_{\text{in}}$ 次乘法与 $d_{\text{in}}$ 次加法，因此：

$$\text{FLOPs}_{\text{matmul}}(B, d_{\text{in}}, d_{\text{out}}) = 2 B d_{\text{in}} d_{\text{out}} = 2 \times (\text{Token 数 } B) \times (\text{参数量 } d_{\text{in}} d_{\text{out}})$$

反向传播计算两个梯度——对激活梯度 $\nabla_X L = (\nabla_Y L) W^\top$ 与对权重梯度 $\nabla_W L = X^\top (\nabla_Y L)$——各需一次同等规模的矩阵乘（即各 $2 B d_{\text{in}} d_{\text{out}}$ FLOPs）。忽略相对参数量更小的逐元素算子与短上下文注意力二次项后，对非嵌入参数量 $N$ 与总训练 Token 数 $D$：

$$C_{\text{fwd}} \approx 2ND, \qquad C_{\text{bwd}} \approx 4ND \quad \Longrightarrow \quad C_{\text{train}} \approx 6ND$$

若启用**激活重计算（Activation Checkpointing）**，反向传播前需额外重算一次前向，总计算量升至 $C_{\text{ckpt}} \approx 8ND$。

<span class="step-badge">Step 2</span> **混合精度 AdamW 静态显存 $16N\text{ Bytes}$**

采用行业标准的 BF16/FP32 混合精度训练（参数量记为 $N$，不含激活值）：
- **前向计算权重（BF16）**：$2N\text{ Bytes}$
- **反向传播梯度（BF16）**：$2N\text{ Bytes}$
- **主权重副本（FP32 Master Weights）**：$4N\text{ Bytes}$（避免 BF16 小步长更新下溢丢失）
- **AdamW 一阶矩 $m$ 与二阶矩 $v$（FP32）**：$4N + 4N = 8N\text{ Bytes}$

$$M_{\text{static}}(\text{Mixed-Precision AdamW}) = (2 + 2 + 4 + 4 + 4)N = 16N\text{ Bytes}$$

> **心算规律**：每 $1\text{B}$ 参数仅静态状态就占 **$16\text{ GB}$ 显存**（例如 $7\text{B}$ 模型需 $112\text{ GB}$，单张 80 GB H100 无法放下，必须使用 ZeRO/FSDP 切分或单张 192 GB B200；$70\text{B}$ 模型静态显存高达 $1.12\text{ TB}$）。全 FP32 训练同样是 $4+4+4+4 = 16N\text{ Bytes}$（无额外主权重副本，但计算与通信带宽减半且失去 BF16 Tensor Core 加速）。

<span class="step-badge">Step 3</span> **算术强度（Arithmetic Intensity）与硬件屋顶线拐点 $I^*$**

任何 GPU 算子的真实速度由“计算耗时”和“HBM 访存耗时”两者中的较大值决定。定义算术强度 $I$ 与硬件拐点（Ridge Point）$I^*$：

$$I = \frac{\text{FLOPs}}{\text{Bytes Moved from/to HBM}}, \qquad I^* = \frac{\text{Peak Compute (FLOP/s)}}{\text{HBM Bandwidth (Byte/s)}}$$

- 当 $I < I^*$ 时，算子处于 **Memory-Bound（访存受限）**（如 Elementwise 激活、Softmax、LayerNorm、小 Batch 的 Decode 阶段），优化目标是**算子融合减少 HBM 读写**。
- 当 $I > I^*$ 时，算子处于 **Compute-Bound（计算受限）**（如大 Batch 矩阵乘、Prefill 阶段），优化目标是**提升 Tensor Core 利用率（MFU）**。

代入课程 `facts.py` 与 `lecture_06.py` 给出的三代 GPU 精确参数（BF16 无稀疏稠密峰值）：
- **A100 (80GB)**：$I^* = \frac{312\text{ TFLOP/s}}{2.0\text{ TB/s}} \approx 156\text{ FLOP/B}$
- **H100 (SXM5)**（`facts.py`: `1979e12 / 2 = 989.5 TFLOP/s`, `3.35 TB/s`）：$I^* = \frac{989.5}{3.35} \approx 295\text{ FLOP/B}$
- **B200 (Blackwell)**：$I^* = \frac{2250\text{ TFLOP/s}}{8.0\text{ TB/s}} \approx 281\text{ FLOP/B}$

<span class="step-badge">Step 4</span> **Chinchilla 算力最优配比与集群训练墙钟时间**

在不计入部署期推理成本的纯预训练算力预算 $C$ 下，Chinchilla 经验缩放定律给出近似最优数据-参数比 $D^* \approx 20 N^*$，代入 $C = 6ND$ 立即得到：

$$N^* \approx \sqrt{\frac{C}{120}}, \qquad D^* \approx 20 N^* \approx \sqrt{\frac{10C}{3}}$$

在 $G$ 张单卡峰值为 $\text{Peak}$、实测模型算力利用率（Model FLOPs Utilization）为 $\text{MFU}$（典型值 $0.35\text{–}0.55$）的集群上，端到端训练墙钟时间（秒）为：

$$T_{\text{train}} = \frac{6ND}{G \cdot \text{Peak} \cdot \text{MFU}}$$
</div>

### 算力与显存速查对照表

| 估算维度 | 快速心算公式 / 规则 | 典型数值示例（$70\text{B}$ 模型，$1\text{T}$ Tokens） |
| :--- | :--- | :--- |
| **训练总 FLOPs** | $6ND$（激活重计算为 $8ND$） | $6 \times 70\times 10^9 \times 10^{12} = 4.2 \times 10^{23}\text{ FLOPs}$ |
| **推理单 Token FLOPs（不含注意力 $L$ 项）** | $2N$（每个权重乘加一次） | $140\text{ GFLOP / token}$ |
| **混合精度 AdamW 静态显存** | $16N\text{ Bytes}$ | $1.12\text{ TB}$（至少需 $14\times$ H100 或 $6\times$ B200 切分） |
| **纯推理权重显存（BF16 / FP8）** | $2N\text{ Bytes}$ / $1N\text{ Bytes}$ | $140\text{ GB}$ (BF16) / $70\text{ GB}$ (FP8) |
| **单卡 H100 vs B200 拐点 $I^*$** | $295\text{ FLOP/B}$ vs $281\text{ FLOP/B}$ | Decode 阶段 $B=1$ 时 $I \approx 1\text{ FLOP/B} \ll I^*$（极度访存受限） |
| **Chinchilla 最优 Token 量** | $D \approx 20N$ | $70\text{B}$ 模型对应 $\sim 1.4\text{T}$ Tokens（现代推理友好型模型常过训练至 $100\text{–}200N$） |

![GPU 计算单元（SM）与显存（HBM）之间的带宽墙：硬件算力增速远超显存带宽增速，使得“减少数据搬运”成为贯穿单卡 Triton 核函数与千卡分布式并行的核心原则](/assets/images/compute-memory.png)

---

## 四、Spring 2026 完整 19 讲日程与模块直达表

下表完整映射 Stanford CS336 Spring 2026 全部 **19 讲（L1–L19）**、**5 项作业（A1–A5）** 与本站 **11 个模块**（所有模块链接均直接指向交互精学版对应章节）：

| 讲次 | 日期 (2026) | 主题与主讲人 | 上游材料 | 作业节点 | 本站模块直达 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **L1** | Mon Mar 30 | Overview, tokenization [Percy] | `lecture_01.py` | **A1 发布** | [Part 1 · 分词与资源核算](basics-tokenization-accounting/) |
| **L2** | Wed Apr 1 | PyTorch (`einops`), resource accounting [Percy] | `lecture_02.py` | — | [Part 1 · 分词与资源核算](basics-tokenization-accounting/) |
| **L3** | Mon Apr 6 | Architectures, hyperparameters [Tatsu] | `lecture_03.pdf` | — | [Part 2 · 现代架构与 MoE](architectures-moe/) |
| **L4** | Wed Apr 8 | Attention alternatives & MoE [Tatsu] | `lecture_04.pdf` | — | [Part 2 · 现代架构与 MoE](architectures-moe/) |
| **L5** | Mon Apr 13 | GPUs, TPUs [Tatsu] | `lecture_05.pdf` | — | [Part 3 · GPU/TPU 与 Triton](gpus-kernels-triton/) |
| **L6** | Wed Apr 15 | Kernels, Triton [Percy] | `lecture_06.py` | **A1 截止** / **A2 发布** | [Part 3 · GPU/TPU 与 Triton](gpus-kernels-triton/) |
| **L7** | Mon Apr 20 | Parallelism (collectives, DDP, ZeRO/FSDP) [Percy] | `lecture_07.py` | — | [Part 4 · 分布式并行训练](parallelism/) |
| **L8** | Wed Apr 22 | Parallelism (TP, PP, 3D/ND scaling) [Tatsu] | `lecture_08.pdf` | — | [Part 4 · 分布式并行训练](parallelism/) |
| **L9** | Mon Apr 27 | Scaling laws (Chinchilla, IsoFLOP) [Tatsu] | `lecture_09.pdf` | — | [Part 5 · Scaling Laws](scaling-laws/) |
| **L10** | Wed Apr 29 | Inference (KV cache, quantization, speculative decoding) [Percy] | `lecture_10.py` | **A2 截止** / **A3 发布** | [Part 6 · LLM 推理系统](inference/) |
| **L11** | Mon May 4 | Scaling laws ($\mu$P, hyperparameter transfer) [Tatsu] | `lecture_11.pdf` | — | [Part 5 · Scaling Laws](scaling-laws/) |
| **L12** | Wed May 6 | Evaluation (ARC-AGI-3, agents, contamination) [Percy] | `lecture_12.py` | **A3 截止** / **A4 发布** | [Part 7 · 模型评估体系](evaluation/) |
| **L13** | Mon May 11 | Data: sources & datasets [Percy] | `lecture_13.py` | — | [Part 8 · 预训练数据工程](data-engineering/) |
| **L14** | Wed May 13 | Data: filtering, deduplication, mixing, synthetic data [Percy] | `lecture_14.py` | — | [Part 8 · 预训练数据工程](data-engineering/) |
| **L15** | Mon May 18 | Mid/post-training (SFT, RLHF, DPO) [Tatsu] | `lecture_15.pdf` | — | [Part 9 · 后训练与 RLVR](post-training-rlvr/) |
| **L16** | Wed May 20 | Post-training: RLVR & GRPO [Tatsu] | `lecture_16.pdf` | **A4 截止** / **A5 发布** | [Part 9 · 后训练与 RLVR](post-training-rlvr/) |
| — | *Mon May 25* | *No class (Memorial Day)* | — | — | — |
| **L17** | Wed May 27 | Alignment & Multimodality [Percy] | `lecture_17.py` | — | [Part 10 · 多模态基础模型](multimodality/) |
| **L18** | Mon Jun 1 | **Guest Lecture: Daniel Selsam** | 特邀讲座（无公开材料） | — | 延伸：[Part 9 · 后训练与 RLVR](post-training-rlvr/) |
| **L19** | Wed Jun 3 | **Guest Lecture: Dan Fu** | 特邀讲座（无公开材料） | **A5 截止** | 延伸：[Part 3](gpus-kernels-triton/) · [Part 11 · 五大作业](assignments/) |

![多 GPU 节点互联层次结构：片上共享内存（~40 TB/s on B200）→ HBM（8 TB/s）→ NVLink 5.0 节点内互联（1.8 TB/s）→ 跨节点网络，每一跳带宽衰减都直接决定算子融合与并行切分策略](/assets/images/gpu-node-overview.png)

---

## 五、自测思考题（定量热身）

在进入 Part 1 之前，尝试不查资料、仅用上面的速查表完成以下 3 道定量心算题：

{% details 思考题 1：在 64 张 NVIDIA B200 上训练 70B 参数模型（1.4T Tokens）需要多久？ %}
**条件**：模型非嵌入参数量 $N = 70\times 10^9$，训练量 $D = 1.4\times 10^{12}$ Tokens（恰好满足 Chinchilla $D=20N$），集群为 $G = 64$ 张 B200（单卡 BF16 稠密峰值 $\text{Peak} = 2.25\times 10^{15}\text{ FLOP/s}$），实测 $\text{MFU} = 45\%$。

**推导与计算**：
1. 总计算量：
$$C = 6 N D = 6 \times 70\times 10^9 \times 1.4\times 10^{12} = 5.88 \times 10^{23}\text{ FLOPs}$$
2. 集群有效算力：
$$\text{Effective FLOP/s} = 64 \times 2.25\times 10^{15} \times 0.45 = 6.48 \times 10^{16}\text{ FLOP/s}$$
3. 训练墙钟时间：
$$T = \frac{5.88 \times 10^{23}}{6.48 \times 10^{16}} \approx 9.07 \times 10^6\text{ 秒} \approx 105.0\text{ 天}$$

**工程启示**：即使使用 64 张顶级 B200，Chinchilla 最优的 70B 训练仍需约 3.5 个月；若要在 10 天内完成，则需扩展至约 672 张 B200（接近 10 台 GB200 NVL72 机架），这也是为什么 Part 4 的多维并行通信隐藏至关重要。
{% enddetails %}

{% details 思考题 2：为什么自回归 Decode 阶段 Batch Size = 1 在 H100/B200 上极度访存受限？Batch 增大到多少才能触及计算拐点？ %}
**条件**：BF16 精度下，模型线性层权重大小 $2N\text{ Bytes}$，单步生成 $B$ 个序列各 1 个 Token 时，每个线性层权重只从 HBM 读取一次，却与 $B$ 个激活向量做矩阵-向量/矩阵乘。

**推导与计算**：
1. 每次前向计算量约为 $2 B N\text{ FLOPs}$（忽略相对很小的激活读写，主要流量是读取权重 $2N\text{ Bytes}$）。
2. 算术强度：
$$I(B) \approx \frac{2 B N\text{ FLOPs}}{2 N\text{ Bytes}} = B\text{ FLOP/B}$$
3. 当 $B = 1$ 时，$I(1) \approx 1\text{ FLOP/B}$，远低于 H100 的 $I^* \approx 295\text{ FLOP/B}$ 与 B200 的 $I^* \approx 281\text{ FLOP/B}$，Tensor Core 算力利用率不足 $0.4\%$。
4. 要让线性层进入 Compute-Bound 区间，需要有效批大小 $B \gtrsim I^* \approx 280\text{–}300$（这还没有计入长上下文下 KV Cache 额外读取带来的算术强度进一步下降）。

**工程启示**：这直接解释了 Part 6 推理系统中 Continuous Batching、GQA/MLA 压缩 KV Cache、FP8/INT4 权重量化（将分母降为 $1N$ 或 $0.5N$ 字节）以及投机采样（等效增大单次验证的 Token 数 $B$）的底层数学动机。
{% enddetails %}

{% details 思考题 3：单张 B200（192 GB HBM3e）在不使用 CPU Offload 的前提下，最多能直接用混合精度 AdamW 训练多大参数量的模型？ %}
**条件**：单张 B200 显存为 $192\text{ GB}$；混合精度 AdamW 静态显存为 $16N\text{ Bytes}$；假设预留约 $25\%$ 显存给前向激活值、CUDA 上下文与框架碎片（可用静态显存约 $144\text{ GB}$）。

**推导与计算**：
1. 仅按理论极限（忽略激活值）：
$$N_{\max}^{\text{static}} = \frac{192\text{ GB}}{16\text{ B/param}} = 12\text{B 参数}$$
2. 扣除激活与运行时开销后（按 $144\text{ GB}$ 计）：
$$N_{\max}^{\text{practical}} = \frac{144\text{ GB}}{16\text{ B/param}} \approx 9\text{B 参数}$$

**工程启示**：对于 80 GB 的 H100，这一上限约为 $3.5\text{–}4\text{B}$；B200 凭借 192 GB HBM3e 将单卡可完整容纳混合精度 AdamW 状态的模型上限提升至接近 $9\text{B}$。但只要超过该阈值，就必须依赖 Part 4 的 ZeRO / FSDP 优化器切分与激活重计算。
{% enddetails %}

<div markdown="1" class="takeaway">
**本页核心结论**：CS336 Spring 2026 的全部 19 讲与 5 项作业都围绕同一条主轴展开——**用第一性原理资源核算量化瓶颈，用从零编写的底层代码验证机制，用可随规模扩展的算法最大化单位资源精度**。现在，前往 [Part 1 · L1–L2：分词与资源核算](basics-tokenization-accounting/)，开启第一行代码之旅。
</div>
