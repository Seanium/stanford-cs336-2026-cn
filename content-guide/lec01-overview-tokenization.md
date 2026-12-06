**Stanford CS336（Spring 2026）第 1 讲交互精学指南**，对应可执行讲义 `lecture_01.py`。本讲确立整门课程的第一性原理——**以硬件效率最大化为核心，从零构建大语言模型全栈**——并直接切入语言模型流水线的第一道工程关口：**文本分词（Tokenization）与字节对编码（BPE）**。

<div class="formula-card">
<div class="box-label">全课程总纲 · 效率与资源的乘积定律</div>

$$
\text{Accuracy} = \text{Efficiency} \times \text{Resources}
$$

- **Resources**：数据（Data）与硬件资源（算力 FLOPs、显存容量与 HBM 带宽、多卡互联通信带宽）。
- **Efficiency**：在给定预算内，将每单位算力与每字节语料转化为泛化能力（降低验证集困惑度）的算法与系统效率。
- **核心命题**：固定算力与数据预算，如何训出最优模型？这正是对“苦涩教训（The Bitter Lesson）”的正确解读——**并非“只需堆规模、算法不重要”，而是“能够随规模扩展的高效算法才决定上限”**（Hernandez & Brown, 2020 在 ImageNet 上测得 2012–2019 年间算法效率提升了 **44×**）。规模越大，浪费的绝对成本越高，效率反而越关键。

</div>

---

## 1. 为什么从零造轮子：抽象泄漏、工业化鸿沟与尺度迁移

### 1.1 抽象层次上移与“理解即构建”

近十年间，语言模型研究者的工作界面不断上移：

| 时期 | 主流研究范式 | 底层触达深度 |
| :--- | :--- | :--- |
| **2016** | 从零实现并训练专属神经网络模型 | 完全掌控架构、优化器与数据管线 |
| **2018** | 下载预训练权重（如 BERT）并在下游微调 | 脱离预训练机制，但仍接触权重与梯度 |
| **今日** | 调用闭源 API（GPT / Claude / Gemini）并编写提示词 | 与底层模型、系统及数据完全脱节 |

提升抽象层次能提高日常生产力，但与编译器或操作系统不同，**大语言模型的抽象是严重泄漏的（leaky abstractions）**——例如一个尾部空格会破坏分词分布，一次 KV Cache 溢出或 HBM 带宽瓶颈会直接限制 Agent 推理吞吐。要开展真正的基础研究，必须具备拆开整个技术栈的能力，因此 CS336 坚持 **Understanding via Building（通过亲手构建获得完整理解）**。

### 1.2 工业化门槛与小模型的两大“尺度失真”

前沿模型训练已高度工业化且不公开核心配方：2023 年 GPT-4 训练成本据报道高达 1 亿美元，2025 年 xAI 为训练 Grok 建成 23 万卡 GPU 集群，而 GPT-4 技术报告明确声明不披露架构、参数规模、硬件配置、训练算力与数据构造细节。

学术界无法直接复现前沿规模，但仅训练 `<1B` 小模型并不能简单外推到百亿/千亿尺度。`lecture_01.py` 给出两个典型反例：

1. **计算瓶颈随尺度漂移（Attention vs. MLP FLOPs 占比）**：在固定上下文长度下，小模型中自注意力占据显著算力比例，而大模型几乎由 MLP 与线性投影主导（Stephen Roller 实测）。
2. **能力随规模涌现（Emergence）**：多项复杂推理能力在低算力区间接近随机猜测，跨越临界 FLOPs 阈值后才急剧显现（Wei et al., 2022）。

![不同模型规模下 Attention 与 MLP 的 FLOPs 占比随尺度迁移](/assets/images/roller-flops.png)

![模型下游能力随训练算力规模跨越阈值后的涌现现象](/assets/images/wei-emergence-plot.png)

<div class="formula-card">
<div class="box-label">补全推导 · 为什么 Attention 与 MLP 的 FLOPs 占比会随尺度反转？</div>

设标准稠密 Transformer 单层的序列长度为 $S$、隐藏维度为 $d$、MLP 中间维度为 $d_{\text{ff}} = 4d$、注意力头数为 $h$（满足 $h \cdot d_h = d$），单样本（$B=1$）前向传播中各矩阵乘（$(M \times K)(K \times N)$ 需 $2MNK$ FLOPs）的精确开销为：

1. **$Q/K/V/O$ 线性投影**：4 次 $(S \times d)(d \times d)$ 乘法，共 $4 \times 2 S d^2 = 8 S d^2$ FLOPs。
2. **注意力核心（$QK^\top$ 与 $PV$）**：每头执行 $(S \times d_h)(d_h \times S)$ 与 $(S \times S)(S \times d_h)$，跨 $h$ 个头共 $2 \times h \times (2 S^2 d_h) = 4 S^2 d$ FLOPs。
3. **稠密 MLP（$W_1, W_2$）**：两次维度为 $d \leftrightarrow 4d$ 的映射，共 $2 \times (2 S d \cdot 4d) = 16 S d^2$ FLOPs。

由此可得**二次方注意力核心在单层总 FLOPs 中的占比**以及**注意力核心与 MLP 的比值**：

$$
r_{\text{attn\_core}} = \frac{4 S^2 d}{24 S d^2 + 4 S^2 d} = \frac{S}{6d + S}, \qquad \frac{\text{FLOPs}_{\text{attn\_core}}}{\text{FLOPs}_{\text{MLP}}} = \frac{4 S^2 d}{16 S d^2} = \frac{S}{4d}
$$

- **固定 $S = 2048$ 扩大模型宽度**：当模型从 125M（$d = 768$）扩展到 175B（$d = 12{,}288$）时，$r_{\text{attn\_core}}$ 从 $\frac{2048}{6656} \approx \mathbf{30.8\%}$ 骤降至 $\frac{2048}{75776} \approx \mathbf{2.7\%}$，MLP 与线性投影彻底主导算力。
- **固定大模型拉长上下文（2026 长上下文 Agent）**：当 $d = 8192$ 而 $S$ 拉长至 $131{,}072$（128K）时，$r_{\text{attn\_core}}$ 反向攀升至 $\frac{131072}{180224} \approx \mathbf{72.7\%}$，系统瓶颈再次翻转回自注意力！

</div>

### 1.3 什么知识能从课堂迁移到前沿模型？

课程将大模型工程知识划分为三个维度：

| 知识维度 | 含义与示例 | 跨尺度可迁移性 |
| :--- | :--- | :---: |
| **机制原理（Mechanics）** | 组件的数学与系统运作方式（Transformer、张量/流水线并行、Triton 融合） | **完全可迁移** |
| **工程思维（Mindset）** | 围绕硬件 Roofline 榨干算力带宽、以缩放定律驱动决策的纪律 | **完全可迁移** |
| **经验直觉（Intuitions）** | 哪些数据配比或结构变体能带来更高精度（如 Shazeer 2020 提出 SwiGLU 时坦言无严格理论解释，戏称归功于 “divine benevolence”） | **仅部分可迁移**（需在小尺度验证并谨慎外推） |

---

## 2. 语言模型演进谱系与 2026 生态格局

理解现代设计决策的前提，是看清各核心组件在历史上的引入动机与当前开源生态的分层格局。

### 2.1 技术演进五阶段

| 阶段 | 里程碑工作与核心贡献 |
| :--- | :--- |
| **前神经网络时代（2010 前）** | Shannon (1950) 用语言模型度量英语信息熵；Brants et al. (2007) 大规模 N-gram 模型用于机器翻译与语音识别 |
| **神经原语奠基（2010s）** | LSTM (1997)、首个神经语言模型 (Bengio 2003)、Seq2Seq (2014)、Adam (2014)、注意力机制 (Bahdanau 2015)、Transformer (2017)、MoE (2017)、模型并行三支柱 GPipe (2018) / ZeRO (2019) / Megatron-LM (2019) |
| **早期基础模型（2010s 末）** | ELMo (2018, LSTM 预训练+微调)、BERT (2018, Transformer 预训练+微调)、T5 (11B, 2019, 统一 text-to-text 范式) |
| **全面拥抱缩放（2019–2022）** | GPT-2 (1.5B, 流畅生成与早期零样本)、Kaplan Scaling Laws (2020, 赋予缩放可预测性)、GPT-3 (175B, 上下文学习)、PaLM (540B, 巨参数但欠训练)、Chinchilla (70B, 确立算力最优配比) |
| **开源追赶与 Agent 时代（2023–2026）** | 开源权重逼近闭源前沿；语言模型从“对话对象”演进为“自主行动的智能体（Agents）” |

### 2.2 开源模型的三层梯队与交互范式迁徙

当前开源生态按开放深度分为三类（开放性是信任与持续创新的基石，也是 CS336 得以开设的前提）：

1. **早期 GPT-3 复现尝试**：EleutherAI（The Pile 数据集 + GPT-J）、Meta OPT-175B（暴露了大规模训练的硬件稳定性痛点）、Hugging Face / BigScience BLOOM-176B（聚焦多语言数据治理）。
2. **可信开放权重模型（Weights + Paper）**：Meta Llama（1/2/3）、Mistral / Mixtral、DeepSeek（67B / V2 / V3 / R1 / V3.2）、Alibaba Qwen（2.5 / 3）、Moonshot Kimi（1.5 / K2.5）、Z.ai GLM（4.5 / 5）、MiniMax（M2.5）、Xiaomi MiMo（V2）——能力已全面逼近闭源前沿（GPT / Claude / Gemini）。
3. **完全开源模型（Weights + Paper + Code + Data）**：AI2 OLMo（7B / OLMo 2 / OLMo 3）、NVIDIA Nemotron（15B / Nemotron 3）、Stanford Marin（8B / 32B，全过程开放开发）。

与此同时，“语言模型是什么”的定义经历了四次跃迁：**2018 BERT（拿来微调的底座）→ 2020 GPT-3（拿来 Prompt 的引擎）→ 2022 ChatGPT（对话助手，如 SmolTalk）→ 2026 Agents（自主调用工具完成长链路任务的智能体，如 SWE-rebench / OpenHands 轨迹）**。底层数学与系统基本功（注意力、核函数、优化）未变，但系统规格（Specs）显著向**超长上下文**与**极致推理吞吐**倾斜。

---

## 3. 全课程五大模块与资源效率主线

Spring 2026 为 CS336 第 3 次开课，延续“零脚手架代码（仅提供单元测试与适配器接口）、本地过测 + Modal 集群打榜、受控教学型 AI 政策（`AGENTS.md`）”的高强度训练机制，并在内容上强化了 **MoE、长上下文与 Agent** 等现代要素。五大模块构成一条以**当前算力受限（compute-constrained）**为约束的闭环工程栈（未来则将逐步转向**数据受限 data-constrained**）：

```text
[Unit 1: Basics · A1]        [Unit 2: Systems · A2]        [Unit 3: Scaling · A3]
  BPE 分词 + Transformer  ──►  GPU 核函数 + 5D 并行 + 推理 ──►  IsoFLOP + μP 超参迁移
  Expressivity/Stability       榨干 HBM 带宽与 Tensor Core      小规模实验预测大尺度 Loss
            │                            │                             │
            └────────────────────────────┼─────────────────────────────┘
                                         ▼
              [Unit 4: Data · A4]                  [Unit 5: Alignment · A5]
                评测体系 + 抽取/过滤/去重/配比   ──►  弱监督强化学习 (PPO / DPO / GRPO)
                提升每 Token 有效梯度信噪比           异步推理 Rollout 与 On-policy 权衡
```

| 模块与作业 | 核心技术要素 | 效率视角下的核心动机 | 对应精学章节 |
| :--- | :--- | :--- | :--- |
| **1. 基础（Basics · A1）** | Byte-level BPE；Transformer 现代演进（SwiGLU、RoPE、RMSNorm/QK-Norm/Pre-Norm、GQA/MLA、Mamba-2/3 与 Gated DeltaNet、MoE）；训练组件（MTP 损失、AdamW/SOAP/Muon、Xavier/$\mu\text{P}$、Cosine/WSD、临界批大小、Aux-free 负载均衡）。平衡**表达力、稳定性、效率**三要素。作业：从零实现并在 TinyStories/OWT 训练 + 45 分钟 B200 榜单 | 纯字节序列在当前架构下算力低效；架构演进围绕削减 FLOPs 与 KV Cache 展开 | 本讲、[L02](../lec02-pytorch-accounting/)、[L03](../lec03-architectures/)、[L04](../lec04-attention-moe/)、[A1](../asst1-basics/) |
| **2. 系统（Systems · A2）** | 资源核算（$6ND$，如 70B × 1T tokens $= 4.2 \times 10^{23}$ FLOPs）；Roofline 与 Nsight 剖析；CUDA/**Triton**/CUTLASS/ThunderKittens 算子融合与 Tiling（FlashAttention）；1024+ 卡集合通信与 `{DP, TP, PP, SP, EP}` 五维并行；推理 Prefill（算力受限）vs Decode（显存受限）、量化/蒸馏、投机解码（精确解码）、连续批处理。作业：融合 Triton RMSNorm + DDP + 优化器分片 | 一切 GPU 优化的唯一第一性原理：**最小化慢速显存/跨卡数据搬运**（将多次 HBM 读写合并为单次融合 Kernel） | [L05](../lec05-gpus-tpus/)、[L06](../lec06-kernels-triton/)、[L07](../lec07-parallelism-collectives/)、[L08](../lec08-parallelism-3d/)、[L10](../lec10-inference/) |
| **3. 缩放定律（Scaling · A3）** | 从单点调参转向 **缩放配方**（$\text{FLOPs} \to \text{超参数}$）与 $\mu\text{P}$ 超参迁移；IsoFLOP 曲线与 Chinchilla 算力最优配比 $D \approx 20N$（70B 需约 1.4T tokens；但若计入推理成本则倾向训更久的小模型）。作业：在预算内调用训练 API 拟合曲线并外推预测 Loss | 避免在 $10^{25}$ FLOPs 全尺度盲目调参——**可预测性至少与最优性同等重要** | [L09](../lec09-scaling-laws-isoflop/)、[L11](../lec11-scaling-laws-mup/) |
| **4. 数据（Data · A4）** | 内/外部评测（私有防污染困惑度、GPQA、HLE、SWE-Bench、Terminal-Bench）；网页/书籍/arXiv/GitHub 语料获取与版权授权；HTML 抽取、质量与有害过滤、Bloom Filter/MinHash 去重、RegMix/OLMix 配比、WRAP 合成改写；区分 Pre- / Mid- / Post-training 三阶段数据。作业：Common Crawl 清洗管线 + 去重 + 固定 Token 预算榜单 | 过滤低质与重复字节，避免把稀缺梯度更新浪费在噪声与死记硬背上 | [L12](../lec12-evaluation/)、[L13](../lec13-data-sources/)、[L14](../lec14-data-processing/) |
| **5. 对齐（Alignment · A5）** | 当“评判比生成更容易”时转向**弱监督**：模型采样 $\to$ 人类/验证器/LM Judge 打分 $\to$ 策略更新；算法覆盖 PPO、DPO（偏好对，更简）、GRPO（去除价值网络）。作业：实现 DPO 与 GRPO | 应对 RL 极高不稳定性，并在异步 Rollout 推理系统吞吐与策略在轨性（on-policyness）间求取平衡 | [L15](../lec15-post-training-sft-rlhf/)、[L16](../lec16-rlvr-grpo/) |

![GPU 计算核心（SMs）与高带宽显存（HBM）之间的数据搬运瓶颈](/assets/images/compute-memory.png)

<div class="formula-card">
<div class="box-label">硬件量化锚点 · NVIDIA B200 Roofline 拐点计算</div>

`lecture_01.py` 给出了 NVIDIA B200 的核心硬件规格：BF16 峰值算力 $P_{\text{peak}} = 2.25\text{ PFLOP/s}$，HBM 显存带宽 $B_{\text{HBM}} = 8\text{ TB/s}$。由此直接得出 B200 的**算术强度拐点（Roofline Ridge Point）**：

$$
\text{AI}_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{HBM}}} = \frac{2.25 \times 10^{15}\text{ FLOP/s}}{8 \times 10^{12}\text{ Byte/s}} = \mathbf{281.25\text{ FLOP/Byte}}
$$

对于 2 字节的 BF16 权重，每从 HBM 搬运 1 个权重参数到 SM，至少需要执行 $2 \times 281.25 = \mathbf{562.5\text{ FLOPs}}$（约 281 次乘加运算）才能吃满算力。这解释了为什么单请求 Decode（每搬运一次全模型参数仅生成 1 个 Token，算术强度 $\approx 1\text{ FLOP/Byte}$）被死死锁在内存带宽区，也解释了为何算子融合（减少 HBM 往返）与高压缩率分词器（减少 Decode 步数与 KV Cache 读取量）同等重要。

</div>

![推理两阶段：计算密集型 Prefill 与显存带宽密集型 Decode](/assets/images/prefill-decode.png)

![Chinchilla IsoFLOP 曲线：固定算力预算下寻找最优参数量与数据量配比](/assets/images/chinchilla-isoflop.png)

---

## 4. 文本分词基础：形式化接口、UTF-8 编码与效率账本

进入课程首个技术单元 **Tokenization**（灵感源自 Andrej Karpathy 的分词公开课）。语言模型本质上是在离散整数序列（Token IDs）上定义概率分布，而原始输入是 Unicode 字符串，因此我们需要一对互逆的映射——编码（`encode`）与解码（`decode`）：

```python
from abc import ABC

class Tokenizer(ABC):
    """Abstract interface for a tokenizer."""
    def encode(self, string: str) -> list[int]:
        raise NotImplementedError

    def decode(self, indices: list[int]) -> str:
        raise NotImplementedError
```

任何合格的分词器首先必须满足**无损往返一致性（Round-trip Invariant）**：对任意合法字符串 $s$，均有 `tokenizer.decode(tokenizer.encode(s)) == s`。

![原始文本切分与 Token ID 映射示意图](/assets/images/tokenized-example.png)

### 4.1 现代分词器的经验特征与压缩率定义

以 OpenAI 的 `o200k_base`（GPT-4o / GPT-5，`tiktoken.get_encoding("o200k_base")`，词表大小 $V = 200{,}019$）处理示例字符串 `"Hello, 🌍! 你好!"` 为例，在 `tiktokenizer` 上可直观观察到现代 BPE 的三个关键行为：

1. **前导空格内化**：单词与其前面的空格绑定为同一 Token（例如 `" world"` 是一个整体，而非 `" "` + `"world"`）。
2. **位置敏感性**：同一个词出现在句首与句中会被编码为不同 Token ID（如 `"hello hello"` 中的第一个 `"hello"` 与第二个 `" hello"`）。
3. **数字按块切分**：长数字会被切成若干位一组的小块（带来后文讨论的算术对齐问题）。

度量分词器效率的核心指标是**字节压缩率（Compression Ratio）**，即平均每个 Token 承载的 UTF-8 字节数：

```python
def get_compression_ratio(string: str, indices: list[int]) -> float:
    """Given `string` that has been tokenized into `indices`, return the number of UTF-8 bytes per token."""
    num_bytes = len(bytes(string, encoding="utf-8"))
    num_tokens = len(indices)
    return num_bytes / num_tokens
```

$$
\rho = \frac{N_{\text{bytes}}}{S} \quad [\text{Bytes / Token}]
$$

### 4.2 压缩率与词表大小的硬件算力-显存双向权衡

在固定原始语料字节数 $N_{\text{bytes}}$ 时，压缩率 $\rho$ 提升带来的系统收益是**超线性的**：
- 序列长度缩减为 $S = N_{\text{bytes}} / \rho$（例如 1000 字节经 $\rho \approx 4$ 的 BPE 压缩为约 250 tokens）。
- Transformer 线性层/MLP 算力与 KV Cache 显存同比例降至 **$1/\rho$**；自注意力核心（$QK^\top, PV$）FLOPs 骤降至 **$1/\rho^2$**（当 $\rho$ 从 1 增至 4，注意力算力直降为 **$1/16$**）。
- 更深层的收益在于**自适应计算分配（Adaptive Computation）**：高频冗余片段（如 `" the"`、`"function"`）被折叠进单个 Token，使有限的 Transformer 前向步数集中投入到高信息熵内容上。

但扩大词表 $V$ 来换取更高 $\rho$ 并非无代价。设隐藏维为 $d_{\text{model}}$、批大小为 $B$：

$$
\text{Params}_{\text{vocab}} = \begin{cases} V \cdot d_{\text{model}}, & \text{Tied Embeddings（输入/输出共享）} \\ 2 \cdot V \cdot d_{\text{model}}, & \text{Untied Embeddings（现代大模型主流）} \end{cases}
$$

$$
\text{FLOPs}_{\text{lm\_head}} \approx 6 \cdot B \cdot S \cdot V \cdot d_{\text{model}} \quad \text{（前向 } 2BSVd + \text{反向 } 4BSVd\text{）}
$$

以 $d_{\text{model}} = 4096$ 的 Untied 模型采用 `o200k_base`（$V = 200{,}019$）为例，仅词表与 LM Head 参数就高达 $2 \times 200{,}019 \times 4096 \approx 1.64\text{B}$：
- **BF16 权重**：Input Embedding（$1.64\text{ GB}$）+ LM Head（$1.64\text{ GB}$）$= 3.28\text{ GB}$；
- **混合精度 AdamW 训练静态显存（16 Bytes/param）**：BF16 权重 2B + BF16 梯度 2B + FP32 主权重/一阶矩/二阶矩 12B，总计高达 **$26.2\text{ GB}$**！
- **统计稀疏性**：词表越大，长尾子词在有限训练集中获得的梯度更新次数越少，嵌入空间容易产生欠训练区域；在小模型（如 $d = 768$）上过大的 $V$ 甚至会让词表参数反超 Transformer 主干。

| 代表模型 / 分词器 | 词表大小 $V$ | 预分词与词表设计特征 |
| :--- | :---: | :--- |
| **GPT-2** (`r50k_base`) | `50,257` | Byte-level BPE，经典 `GPT2_PAT`，连续空格未做长合并（对 Python 代码缩进极不友好） |
| **GPT-4** (`cl100k_base`) | `100,277` | 改进正则（支持大小写缩写、数字限 1–3 位、合并多空格以显著优化代码压缩） |
| **Llama 3** | `128,256` | 基于 `tiktoken`，较 Llama 2（`32,000`）大幅扩充多语言与代码词元，显著提升压缩率 |
| **Qwen 2.5 / Qwen 3** | `151,936` | 强化中文、多语言与代码覆盖；数字拆为单数字（`0`–`9`）对齐算术位值 |
| **GPT-4o / GPT-5** (`o200k_base`) | `200,019` | 词表翻倍至 20 万，使非拉丁语系文本的 Token 膨胀率下降 $2\times$ 以上 |

### 4.3 UTF-8 底层二进制布局解剖

现代 Byte-level 分词器全部构建在 **UTF-8**（1–4 字节变长无前缀编码）之上，掌握其位级布局是避免解码崩溃的前提：

| Unicode 码点范围 | 字节数 | 字节 1（引导字节） | 字节 2 | 字节 3 | 字节 4 | 示例字符与十六进制字节 |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `U+0000` – `U+007F` | 1 | `0xxxxxxx` | — | — | — | `'a'` $\to$ `0x61` (`97`) |
| `U+0080` – `U+07FF` | 2 | `110xxxxx` | `10xxxxxx` | — | — | `'é'` $\to$ `0xC3 0xA9` |
| `U+0800` – `U+FFFF` | 3 | `1110xxxx` | `10xxxxxx` | `10xxxxxx` | — | `'你'` $\to$ `0xE4 0xBD 0xA0` |
| `U+10000` – `U+10FFFF` | 4 | `11110xxx` | `10xxxxxx` | `10xxxxxx` | `10xxxxxx` | `'🌍'` $\to$ `0xF0 0x9F 0x8C 0x8D` |

以讲义标准测试串 `"Hello, 🌍! 你好!"` 为例，它包含 **13 个 Unicode 字符**，但 UTF-8 编码共 **20 个字节**（`"Hello, "` 7B + `"🌍"` 4B + `"! "` 2B + `"你"` 3B + `"好"` 3B + `"!"` 1B）。UTF-8 赋予分词器三项关键工程性质：

1. **无前缀自同步（Self-synchronizing）**：首字节前导 `1` 的个数精确标定字符总长，所有续字节均以 `10xxxxxx` 开头，绝不会在流中发生起始位错认。
2. **256 元闭集零 OOV**：基础词表只需涵盖 `0x00`–`0xFF` 共 256 个值，即可 100% 无损覆盖任意 Unicode 文本乃至二进制流，彻底消灭 `<UNK>`。
3. **跨字节切片禁止逐 Token 解码**：BPE 在字节流上统计合并，某些高频续字节片段可能独立成 Token。对单个 Token 调 `.decode("utf-8")` 会直接触发 `UnicodeDecodeError`；正确做法是先将整个序列的 `bytes` 拼接为 `b"".join(...)`，再统一 UTF-8 解码（导出词表预览时则需加 `errors="replace"`）。

---

## 5. 三种朴素分词方案为何全部失败？

在引入 BPE 前，`lecture_01.py` 逐一实现了字符级、字节级、词级三类基础方案，揭示了为何必须在词表规模、压缩率与未登录词（OOV）之间寻求数据驱动的折中。

### 5.1 字符级分词器（CharacterTokenizer）

直接用 Python 的 `ord` 与 `chr` 将每个 Unicode 字符映射为其码点整数（`ord("a") == 97`，`ord("🌍") == 127757`）：

```python
class CharacterTokenizer(Tokenizer):
    """Represent a string as a sequence of Unicode code points."""
    def encode(self, string: str) -> list[int]:
        return list(map(ord, string))

    def decode(self, indices: list[int]) -> str:
        return "".join(map(chr, indices))
```

- **致命缺陷（最坏组合）**：Unicode 字符总量约 15 万（仅编码 `"Hello, 🌍! 你好!"`，`max(indices) + 1` 下界就已高达 `127,758`），词表极其庞大且大量生僻字/Emoji 极度稀疏；与此同时序列压缩率极低（`"Hello, 🌍! 你好!"` 为 $20 / 13 \approx 1.54\text{ B/tok}$，纯英文仅 $1.0\text{ B/tok}$）。**集大词表与低压缩率之弊于一身**。

### 5.2 字节级分词器（ByteTokenizer）

将字符串编码为 UTF-8 字节流，每个字节直接映射为 `0..255` 整数：

```python
class ByteTokenizer(Tokenizer):
    """Represent a string as a sequence of bytes."""
    def encode(self, string: str) -> list[int]:
        string_bytes = string.encode("utf-8")
        indices = list(map(int, string_bytes))
        return indices

    def decode(self, indices: list[int]) -> str:
        string_bytes = bytes(indices)
        string = string_bytes.decode("utf-8")
        return string
```

- **优点与瓶颈**：词表极度紧凑（恒定 $V = 256$），天然零 OOV；但压缩率恒等于 **$\rho = 1.0\text{ B/tok}$**。在标准二次方注意力架构下，序列拉长 $4\times$ 会令注意力 FLOPs 暴增 **$16\times$**、KV Cache 显存暴增 **$4\times$**，实际训练与推理成本不可接受。

### 5.3 词级分词器（WordTokenizer）

经典 NLP 做法是用正则（如 `regex.findall(r"\w+|.", string)`）将连续字母数字切分为词块，并为训练集中的每个独立词块分配整数 ID。例如 `"I'll say supercalifragilisticexpialidocious!"`（44 字节）被切为 8 块 `['I', "'", 'll', ' ', 'say', ' ', 'supercalifragilisticexpialidocious', '!']`，压缩率高达 $\rho = 44 / 8 = 5.5\text{ B/tok}$。

- **三大致命缺陷**：
  1. **词表无界膨胀**：海量低频词、拼写变体、URL 与标识符使 $V$ 轻松飙升至百万级，且绝大多数词得不到充分训练；
  2. **缺乏固定词表上限**：无法在建表前预设精确的 $V$；
  3. **OOV 与 `<UNK>` 灾难**：测试时遇到未见新词只能坍缩为 `<UNK>`，既破坏无损往返，又使不同词表之间的困惑度（Perplexity）失去可比性（把更多难词替换成 `<UNK>` 会人为虚降困惑度）。

### 5.4 四类分词范式横向对比

| 分词范式 | 词表大小 $V$ | 典型压缩率 $\rho$（B/tok） | 未登录词（OOV） | 核心系统短板 |
| :--- | :--- | :---: | :---: | :--- |
| **Character** | ~150,000+（Unicode 码点） | 1.0 – 1.5 | 极低（仍受版本限制） | 大词表 + 低压缩率，最差权衡 |
| **Byte (UTF-8)** | 固定 `256` | 恒为 `1.0` | **零 OOV** | 序列过长，引发 $O(S^2)$ 注意力与 KV Cache 灾难 |
| **Word** | 无界（随语料膨胀） | ~4.5 – 6.0 | **存在 `<UNK>`** | 词表爆炸、长尾稀疏、破坏困惑度可比性 |
| **Byte-level BPE** | 可精确指定（32K – 200K） | ~3.5 – 4.5 | **零 OOV** | 预分词与词表训练独立于端到端梯度，存在边界陷阱 |

---

## 6. Byte-Pair Encoding（BPE）：从最小实现到交互实验室

**BPE** 最早由 Philip Gage 于 1994 年作为数据压缩算法提出，由 Sennrich et al. (2016) 引入神经机器翻译以替代词级分词，并由 Radford et al. (2019) 在 GPT-2 中确立为现代大模型标配的 **Byte-level BPE**。

其核心思想极简且数据驱动：**从 256 个单字节出发，在训练语料上迭代寻找当前出现频次最高的相邻 Token 对 `(a, b)`，将其合并为一个新 Token 并写入词表与合并规则表，直至达到目标合并轮数**。高频字节序列自动凝聚为单 Token，低频生僻串则优雅退化为更短子词乃至单字节。

### 6.1 讲义完整参考实现（`lecture_01.py`）

一个最小 BPE 分词器完全由词表 `vocab`（ID $\to$ 字节串）和有序合并表 `merges`（相邻 ID 对 $\to$ 新 ID）决定：

```python
from dataclasses import dataclass
from collections import defaultdict

@dataclass(frozen=True)
class BPETokenizerParams:
    """All you need to specify a BPETokenizer."""
    vocab: dict[int, bytes]             # index -> bytes
    merges: dict[tuple[int, int], int]  # (index1, index2) -> new_index

def count_adjacent_pairs(indices: list[int]) -> dict[tuple[int, int], int]:
    """Return a dictionary mapping each adjacent pair of tokens in `indices` to its frequency."""
    counts = defaultdict(int)
    for index1, index2 in zip(indices, indices[1:]):
        counts[(index1, index2)] += 1
    return counts

def merge(indices: list[int], pair: tuple[int, int], new_index: int) -> list[int]:
    """Return `indices`, with all non-overlapping instances of `pair` replaced by `new_index`."""
    new_indices = []
    i = 0
    while i < len(indices):
        if i + 1 < len(indices) and indices[i] == pair[0] and indices[i + 1] == pair[1]:
            new_indices.append(new_index)
            i += 2
        else:
            new_indices.append(indices[i])
            i += 1
    return new_indices

def train_bpe(string: str, num_merges: int) -> BPETokenizerParams:
    indices = list(map(int, string.encode("utf-8")))
    merges: dict[tuple[int, int], int] = {}
    vocab: dict[int, bytes] = {x: bytes([x]) for x in range(256)}

    for i in range(num_merges):
        counts = count_adjacent_pairs(indices)
        pair = max(counts, key=counts.get)
        new_index = 256 + i
        merges[pair] = new_index
        vocab[new_index] = vocab[pair[0]] + vocab[pair[1]]
        indices = merge(indices, pair, new_index)

    return BPETokenizerParams(vocab=vocab, merges=merges)

class BPETokenizer(Tokenizer):
    """BPE tokenizer given a set of merges and a vocabulary."""
    def __init__(self, params: BPETokenizerParams):
        self.params = params

    def encode(self, string: str) -> list[int]:
        indices = list(map(int, string.encode("utf-8")))
        # Note: this is a very slow O(M * N) implementation
        for pair, new_index in self.params.merges.items():
            indices = merge(indices, pair, new_index)
        return indices

    def decode(self, indices: list[int]) -> str:
        bytes_list = list(map(self.params.vocab.get, indices))
        return b"".join(bytes_list).decode("utf-8")
```

<div class="intuition-box">
<div class="box-label">讲义示例逐轮追踪 · train_bpe("the cat in the hat", num_merges=3)</div>

初始输入 `"the cat in the hat"` 共 18 字节：`[t, h, e, ' ', c, a, t, ' ', i, n, ' ', t, h, e, ' ', h, a, t]`。按 `lecture_01.py` 的 `max(counts, key=counts.get)`（频次相同时按字典首次插入顺序取先出现者）执行 3 轮合并：

1. **第 1 轮（`256 -> b'th'`）**：频次为 2 的对有 `('t','h')`、`('h','e')`、`('e',' ')`、`('a','t')`，最先出现的是 `('t','h')` $\to$ 合并为 `256`，序列缩至 16 Token。
2. **第 2 轮（`257 -> b'the'`）**：频次为 2 的对有 `(256,'e')`、`('e',' ')`、`('a','t')`，合并 `(256,'e') -> 257`，序列缩至 14 Token。
3. **第 3 轮（`258 -> b'the '`）**：频次为 2 的对有 `(257,' ')`、`('a','t')`，合并 `(257,' ') -> 258`，序列缩至 12 Token（压缩率 $\rho = 18/12 = 1.50\text{ B/tok}$）。

用学到的 3 条规则编码新文本 `"the quick brown fox"`（19 字节）：前 4 字节 `"the "` 依次触发 `256` $\to$ `257` $\to$ `258` 折叠为单个 Token `258`，其余 15 字节保持原始单字节 ID，总计 16 Token，且 `decode(encode(s)) == s` 严格无损还原。

</div>

### 6.2 交互实验室：BPE 逐轮合并与平局打破

下面的交互模拟器以经典子词语料 `low_lower_newest_widest_lowest`（30 字节）为初始序列，采用 **Assignment 1 确定性字典序平局打破规则**（频次相同时取字典序更大的相邻对）逐步合并。

**动手观察建议**：
1. 连续点击 **“下一步合并 →”**，重点观察 **Step 1**：此时 `(l, o)`、`(o, w)`、`(e, s)`、`(s, t)`、`(w, e)` 均出现 3 次，模拟器为何优先合并 `(w, e) → "we"`？（因为 `'w'` 的 ASCII 码大于 `'s'/'o'/'l'/'e'`）。
2. 观察 **Step 1 之后对邻接计数的连锁破坏**：原本出现 3 次的 `(o, w)` 因为 `lower` 与 `lowest` 中的 `w` 被吸入 `"we"`，频次瞬间跌至 1，而 `(s, t)` 与 `(l, o)` 保持 3 次并在 Step 2、Step 3 依次合并。
3. 推进到 **Step 5**（最终收敛点），观察压缩比如何从 `1.00×` 攀升至 `1.76×`（17/30 tokens），以及为何当所有剩余相邻对频次均降至 1 时合并停止。

<div data-widget="cs336-bpe-lab"></div>

---

## 7. 从教学原型到生产级 / Assignment 1 分词器

`lecture_01.py` 明确指出了从上述几十行教学原型迈向 **Assignment 1** 与工业级分词器必须跨越的四道工程关口：

### 7.1 正则预分词（Pre-tokenization）

如果在未切分的整段文本上直接全局跑 BPE，高频词会吞并紧邻标点，使 `"dog"`、`"dog."`、`"dog,"`、`"dog!"` 各自占据独立 Token ID，既浪费词表配额，又割裂模型对词根语义的共享。因此 GPT-2（及 `tiktoken`）在 BPE 之前引入 Unicode 属性正则屏障：

```python
GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

| 正则分支 | 匹配语义与系统工程意图 |
| :--- | :--- |
| `'(?:[sdmt]|ll|ve|re)` | 剥离英文常见缩写后缀（`'s`, `'ll`, `'ve` 等），防止其污染词根词表 |
| ` ?\p{L}+` | 可选单个前导空格 + 连续 Unicode 字母，将前导空格绑定到词首（如 `" world"`） |
| ` ?\p{N}+` | 可选单个前导空格 + 连续数字（`cl100k_base` 改为 `\p{N}{1,3}`，Qwen 等更拆分为单数字） |
| ` ?[^\s\p{L}\p{N}]+` | 可选单个前导空格 + 连续标点符号，避免标点与词根跨边界合并 |
| `\s+(?!\S)\|\s+` | **负向前瞻（negative lookahead）**：遇多空格（如 `"hello   world"`）时，`\s+(?!\S)` 吃掉前两个空格，把紧贴词前的最后一个空格留给 ` ?\p{L}+` 匹配成 `" world"`，保证多空格后单词依然复用标准词根 Token |

### 7.2 特殊词元隔离（Special Tokens）与确定性平局打破

- **特殊 Token 原子化**：对于文档分隔符 `<|endoftext|>` 等特殊词元，**必须在预分词前先用正则将其作为分隔符切开语料**。这一步同时达成两个目标：阻止跨文档字节合并，且不让 `<|endoftext|>` 内部的 `<`、`|`、`end` 等字节参与常规 BPE 统计；编码时同样先拆分特殊 Token 并直接查表映射为固定 ID。
- **确定性平局打破（Tie-breaking）**：在 CS336 Assignment 1 中，频次并列时**禁止依赖字典插入顺序**，必须按原始 `bytes` 元组的字典序取最大者：

```python
best_pair = max(
    pair_counts.keys(),
    key=lambda p: (pair_counts[p], vocab[p[0]], vocab[p[1]]),
)
```

注意比较的是 `(vocab[p[0]], vocab[p[1]])`（字节串元组）而非整数 ID 元组 `p`，以确保不同实现产出字节级完全一致的合并表。

### 7.3 训练加速：$O(M \cdot N) \to O(N + M \log U)$

讲义原型每轮合并都全量重扫长度为 $N$ 的整份语料，共 $M$ 轮合并的总复杂度高达 **$O(M \cdot N)$**——在 GB 级语料（TinyStories / OpenWebText）上需耗时数天。生产级与 Assignment 1 高速实现依赖三层数据结构协同：

1. **多进程预分词 + 词频聚合表**：按 `<|endoftext|>` 边界切分文件块并多进程调用 `re.finditer(GPT2_PAT, chunk)`（流式迭代防内存爆炸），将数亿字节聚合成唯一 pre-token 频次字典 `word_freqs: dict[tuple[int, ...], int]`。唯一 pre-token 数 $U$ 通常仅数十万，后续合并彻底脱离原始语料长度 $N$。
2. **倒排索引 + 增量更新（Inverted Index + Delta）**：维护 `pair_to_words[pair] -> set[word_id]`。当最优对 `(a, b)` 合并为 `new_id` 时，只遍历实际包含 `(a, b)` 的极少数 pre-token，按其词频扣减受影响的旧相邻对计数、累加新相邻对计数，并同步维护倒排索引。
3. **惰性删除最大堆（Lazy Max-Heap）**：将更新后的 pair 频次直接压入堆；弹出堆顶时校验堆内记录频次是否与全局真实表 `pair_counts[pair]` 一致，若过期则丢弃并继续弹出，避免在堆内做 $O(U)$ 查找修改。

### 7.4 编码加速：告别 $O(M \cdot N)$ 全表扫描

讲义 `BPETokenizer.encode()` 遍历全部 $M$ 条 `merges.items()`，即便输入仅 20 字节，当 $V = 100\text{K}$ 时也要强行扫描 10 万次。正确且高效的编码遵循两条原则：
- **合并优先级严格等于训练时生成的次序**（`merges[pair]` 对应的 `new_index` 越小、排名越靠前，优先级越高）。
- **只查输入中实际存在的相邻对**：先经 `GPT2_PAT` 切分为短 pre-token（并对高频词加 LRU 缓存）；对未命中缓存的单个 pre-token（长度 $k$ 通常仅数个字节），每轮只枚举当前序列内的 $k - 1$ 个相邻对，查哈希表 `merges.get(pair, inf)` 找出最小 rank 的那一对执行合并，直至无任何可合并对。单 pre-token 复杂度 $O(k^2)$（对极端长块可用双向链表 + 最小堆做到 $O(k \log k)$），**与总词表规模 $M$ 完全解耦**。

---

## 8. 生产级分词器的四大边界陷阱与无分词未来

### 8.1 线上推理与训练中的四类经典故障

| 边界陷阱 | 底层成因 | 实际系统后果与缓解手段 |
| :--- | :--- | :--- |
| **尾部空格陷阱（Trailing Whitespace）** | 前导空格绑定在单词内部（`" world"`），而 Prompt 末尾多出一个孤立空格（`"Once upon a "`） | 孤立 `" "` 被单独编码，迫使模型下一步在极罕见的“无前导空格词”分布中采样，续写质量骤降。缓解：输入规范化或后端剥离尾部游离空格 |
| **数字位值错位** | 贪心 BPE 或 3 位切分将 `"1234"` 拆为 `["123", "4"]`、`"12345"` 拆为 `["123", "45"]` | 个/十/百位与 Token 边界不对齐，模型被迫耗费注意力层容量做十进制移位。缓解：DeepSeek / Qwen / Gemma 等采用**单数字（1-digit）强制切分** |
| **代码缩进碎片化** | `GPT2_PAT` 未对连续纯空格形成长合并 | Python 的 4/8 空格缩进拆成大量单空格 Token，浪费 30%–40% 代码上下文。缓解：`cl100k_base` 及后续分词器显式将连续空格纳入 BPE 合并 |
| **故障词元（Glitch Tokens）** | 如著名的 `SolidGoldMagikarp`：分词器训练语料包含特定高频串，但主模型预训练语料清洗掉了这些文本 | 该 Token ID 的 Embedding 与 LM Head 行向量在数万亿 Token 训练中**从未收到梯度更新**，长期滞留随机初始化态；推理时一旦被触发即引发异常激活与胡言乱语。缓解：保证分词器训练语料与预训练语料分布严格一致 |

### 8.2 终局展望：无分词（Tokenizer-Free）架构的两条铁律

分词目前仍是与主模型梯度完全割裂的独立预处理步骤。学术界正在探索直接基于原始字节端到端建模的无分词架构——包括 **ByT5 (2021)、MegaByte (2023)、BLT (2024)、T-FREE (2024) 与 H-Net (2025)**——但尚未在前沿大模型规模上全面取代 BPE。

`lecture_01.py` 指出，无论未来采用静态 BPE 还是端到端动态字节架构，任何成功的方案都必须同时满足两条本质约束：
1. **层次化抽象操作**：主干网络（如 Transformer）必须在更高层级的序列块（chunks/abstractions）上运算，适用于文本、视频、DNA 等任意模态；
2. **可变粒度与自适应算力分配**：块划分必须是非均匀、可变的，使模型能够把更多参数容量与计算步数聚焦于高信息熵片段。

<div class="takeaway">

**本讲核心收束与下讲衔接**：分词器是语言模型算力与显存效率的第一级倍增器。一旦原始文本被无损压缩为整数序列 $[t_1, \dots, t_S]$，下一步就是将这些整数送入 Embedding 查找表与矩阵乘计算图。在下一讲 [Lecture 2: PyTorch 原语与资源核算](../lec02-pytorch-accounting/) 中，我们将建立完整的显存与 FLOPs 账本，严格推导 $6ND$ 训练算力公式与混合精度 AdamW 显存分解；如需立即上手编码，可直接进入 [Assignment 1: 从零实现基础栈](../asst1-basics/)。

</div>

---

## 9. 深度推导与工程自测题

{% details 自测题 1：纯字节模型 vs. BPE 模型的 Prefill 算力与 KV Cache 定量核算 %}

**题目**：设模型隐藏维 $d_{\text{model}} = 4096$，层数 $L = 32$，采用 GQA（$n_{\text{kv}} = 8$，$d_{\text{head}} = 128$），输入原始文档长度 $N_{\text{bytes}} = 16{,}384\text{ bytes}$。定量对比两种分词方案在单条序列推理（仅计 Transformer 主干自注意力核心 $QK^\top$ 与 $PV$ 的 Prefill FLOPs，以及全层 BF16 KV Cache 显存）上的精确开销：
- **方案 A**：`ByteTokenizer`（$\rho_A = 1.0\text{ B/tok}$）
- **方案 B**：现代 BPE（$\rho_B = 4.0\text{ B/tok}$）

**解析**：

1. **序列长度**：
   $$S_A = \frac{16{,}384}{1.0} = 16{,}384\text{ tokens}, \qquad S_B = \frac{16{,}384}{4.0} = 4{,}096\text{ tokens}$$

2. **自注意力核心 Prefill FLOPs（$4 L S^2 d_{\text{model}}$）**：
   - 方案 A：
     $$\text{FLOPs}_{\text{attn}, A} = 4 \times 32 \times (16{,}384)^2 \times 4096 = 1.407 \times 10^{14}\text{ FLOPs} \approx \mathbf{140.7\text{ TFLOPs}}$$
   - 方案 B：
     $$\text{FLOPs}_{\text{attn}, B} = 4 \times 32 \times (4{,}096)^2 \times 4096 = 8.796 \times 10^{12}\text{ FLOPs} \approx \mathbf{8.80\text{ TFLOPs}}$$
   - **差异**：压缩率相差 $4\times$ 直接带来 $(4)^2 = \mathbf{16\times}$ 的注意力算力落差；即便计入线性投影与 MLP，总 Prefill 算力也相差 $4\times$ 以上。

3. **全层 BF16 KV Cache 显存（每元素 2 Bytes）**：
   - 单 Token KV Cache 字节数：
     $$\text{KV}_{\text{per\_tok}} = 2\,(\text{K\&V}) \times L \times n_{\text{kv}} \times d_{\text{head}} \times 2\text{ B} = 2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ B} = 128\text{ KiB/tok}$$
   - 方案 A：$16{,}384 \times 128\text{ KiB} = \mathbf{2.0\text{ GiB}}$（单条序列）；并发 Batch Size $= 64$ 时仅 KV Cache 就需 $128\text{ GiB}$，单卡 H100 80GB 直接 OOM。
   - 方案 B：$4{,}096 \times 128\text{ KiB} = \mathbf{0.5\text{ GiB}}$；Batch Size $= 64$ 时仅占 $32\text{ GiB}$，可流畅服务。

{% enddetails %}

{% details 自测题 2：为什么 lecture_01.py 的 BPETokenizer.encode() 无法用于生产？如何重构？ %}

**题目**：观察讲义中的编码循环：

```python
for pair, new_index in self.params.merges.items():
    indices = merge(indices, pair, new_index)
```

假设词表规模 $V = 100{,}000$，输入仅为 20 字节 `"Hello, world!"`：
1. 该实现的渐近复杂度是多少？瓶颈在哪里？
2. 当一段文本同时存在多个可合并候选对时，合并顺序由什么唯一确定？给出高效算法。

**解析**：

1. **复杂度瓶颈**：`merges` 含 $M = V - 256 \approx 100{,}000$ 条规则。无论输入多短，外层循环都强制扫描全部 10 万条规则，总复杂度为 $O(M \cdot N)$。一条 20 字节请求需做百万级次比较，在线推理延迟直接崩盘。
2. **优先级与高效重构**：
   - **正确顺序**：严格按训练阶段产生合并规则的先后次序（即 `merges[pair]` 的 `new_index` 越小优先级越高），绝非从左向右贪心匹配最长词元。
   - **重构步骤**：
     1. 先按特殊 Token 切分，再对常规文本运行 `GPT2_PAT` 预分词，并加一层 pre-token 级 LRU 缓存（常见词如 `" the"` 直接 $O(1)$ 命中）；
     2. 对未命中缓存、长度为 $k$ 的单个 pre-token，每轮只遍历当前序列中实际存在的 $k - 1$ 个相邻对，查表取 `min(pairs, key=lambda p: merges.get(p, inf))`，合并所有该最优对并重复，直到无相邻对在 `merges` 中。复杂度为 $O(k^2)$（完全脱离词表大小 $M$）；若存在超长连续重复字符块，则改用双向链表 + 最小堆实现 $O(k \log k)$。

{% enddetails %}

{% details 自测题 3：手工推导 BPE 前 3 轮合并与字典序平局打破（Assignment 1 规范） %}

**题目**：给定 3 个预分词片段（各自频次均为 1）：`"low"`、`" lower"`、`" newest"`。初始词表为 256 个单字节（`0..255`），新 ID 从 `256` 递增，平局时按 `(vocab[a], vocab[b])` 字节串字典序较大者优先。手工推导前 3 轮合并结果。

**解析**：

初始字节序列（以 ASCII 字符简记单字节 ID）：
- 片段 1：`[l, o, w]`
- 片段 2：`[' ', l, o, w, e, r]`
- 片段 3：`[' ', n, e, w, e, s, t]`

1. **第 1 轮（分配 `256`）**：
   - 统计各片段**内部**相邻对频次（严禁跨越片段边界）：
     - 频次 2：`(l, o)`、`(o, w)`、`(w, e)`；
     - 频次 1：`(' ', l)`、`(e, r)`、`(' ', n)`、`(n, e)`、`(e, w)`、`(e, s)`、`(s, t)`。
   - 平局打破：比较 `(b'w', b'e')`、`(b'o', b'w')`、`(b'l', b'o')`，因首字节 `'w' (0x77) > 'o' (0x6F) > 'l' (0x6C)`，故 **`(w, e)` 胜出**。
   - 写入 `256 -> b'we'`，更新为：`[l, o, w]`、`[' ', l, o, 256, r]`、`[' ', n, e, 256, s, t]`。

2. **第 2 轮（分配 `257`）**：
   - 片段 2 的 `w` 已被吸收进 `256`，导致 `(o, w)` 频次由 2 降至 1；此时仅有 **`(l, o)`** 保持频次 2，直接胜出。
   - 写入 `257 -> b'lo'`，更新为：`[257, w]`、`[' ', 257, 256, r]`、`[' ', n, e, 256, s, t]`。

3. **第 3 轮（分配 `258`）**：
   - 当前所有 9 个相邻对频次均为 1：`(257, w)`、`(' ', 257)`、`(257, 256)`、`(256, r)`、`(' ', n)`、`(n, e)`、`(e, 256)`、`(256, s)`、`(s, t)`。
   - 比较左元素 `vocab[a]` 的字典序：`b'we'`（首字节 `0x77`）大于其余全部左元素（`b's'` `0x73`、`b'n'` `0x6E`、`b'lo'` `0x6C`、`b'e'` `0x65`、`b' '` `0x20`）。
   - 左元素为 `256`（`b'we'`）的对有两个：`(256, r) -> (b'we', b'r')` 与 `(256, s) -> (b'we', b's')`。比较右元素：`b's' (0x73) > b'r' (0x72)`，故 **`(256, s)` 胜出**。
   - 写入 `258 -> b'wes'`，片段 3 更新为 `[' ', n, e, 258, t]`。

**核心洞察**：第 1 轮合并 `(w, e)` 立即改变了相邻未合并对 `(o, w)` 的全局计数，这正是高性能 BPE 训练必须采用“倒排索引 + 受影响词元局部增量加减”而非静态排序的根本原因。

{% enddetails %}

{% details 自测题 4：为什么单靠扩大词表无法无限降低训练总成本？ %}

**题目**：既然提高压缩率 $\rho$ 能把 Attention 核心算力缩减为 $1/\rho^2$，为何前沿模型不把词表 $V$ 直接扩大到 $10^7$？请从算力、显存与统计学习三方面给出定量解释。

**解析**：

1. **LM Head 算力反噬**：前向 + 反向在输出投影层消耗 $\text{FLOPs}_{\text{lm\_head}} \approx 6 B S V d_{\text{model}}$。当 $V = 10^7$、$d = 4096$ 时，单 Token 仅 LM Head 就需 $6 \times 10^7 \times 4096 \approx 2.46 \times 10^{11}$ FLOPs，远超一个 70B 模型其余全部 Transformer 层之和（$6 N \approx 4.2 \times 10^{11}$ FLOPs/token），彻底得不偿失。
2. **显存爆炸**：Untied 架构下仅词表与 LM Head 参数就达 $2 \times 10^7 \times 4096 = 81.9\text{B}$ 参数，混合精度 AdamW 静态显存超过 $1.3\text{ TB}$；且单步交叉熵的 Logits 张量 $(B, S, V)$ 在 $B \cdot S = 4096$、FP32 下就占用 $4096 \times 10^7 \times 4\text{ B} = 163.8\text{ GB}$ 激活显存。
3. **收益递减与长尾稀疏**：自然语言词频服从 Zipf 定律，词表从 50K 扩至 200K 时压缩率收益已经开始边际递减；扩至 $10^7$ 后绝大多数新增 Token 沦为极低频孤立项，既压缩不了多少序列长度，又导致嵌入向量严重欠训练（甚至退化为大量 Glitch Tokens）。

{% enddetails %}
