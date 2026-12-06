本讲对应官方可执行代码讲义 [`lecture_01.py`](https://github.com/stanford-cs336/lectures/blob/main/lecture_01.py)，涵盖课程动机与设计哲学、大语言模型（LLM）发展全景、课程管理与五大核心模块大纲，以及第一单元首个技术主题——文本分词（Tokenization）与字节对编码（Byte-Pair Encoding, BPE）的从零实现。

---

## 课程导言：CS336 Spring 2026

![CS336 Spring 2026 教学团队合影](/assets/images/course-staff.png)

欢迎来到 **CS336: Language Models From Scratch**（从零构建大语言模型，Spring 2026）——这是本课程的第 3 次开课。第 2 届（Spring 2025）的完整课程录像已发布在 [YouTube 播放列表](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_)。

2026 春季学期的新变化如下：

- **延续“从零实现”哲学**：不依赖高层封装，从底层组件亲手实现并训练语言模型。
- **聚焦单位时间价值最高的概念**：优先讲授回报率最高的核心原理，避免陷入细枝末节而“只见树木不见森林”（don't lose the forest for the trees）。
- **扩展现代语言模型核心组件覆盖**：进一步增加混合专家模型（Mixture of Experts, MoE）、长上下文（long-context）与智能体（agents）等现代前沿要素。

---

## 为什么开设这门课

### 研究者与底层技术的脱节

当前领域面临一个严峻问题：研究者正逐渐与底层技术**脱节**（disconnected）。

- **2016 年**：研究者从零编写代码并训练自己的模型。
- **2018 年**：研究者下载预训练模型（例如 BERT）并进行微调（fine-tuning）。
- **今天**：研究者往往通过 API 直接提示（prompt）闭源模型（例如 GPT、Claude、Gemini）。

抽象层级的上移确实能显著提升开发效率，但在语言模型领域存在两个根本问题：

1. **抽象是高度渗漏的**（leaky abstractions）：与成熟的编程语言或操作系统不同，大模型的底层算子、显存带宽、数值精度与算法效果深度耦合，上层接口无法真正隐藏底层细节。
2. **基础研究仍需拆解整个技术栈**（tearing up the stack）：真正推进前沿的基础创新往往要求贯通数据、架构、优化与硬件系统。

因此，**完整深入的技术理解**是开展**基础研究**的必要前提。本课程的核心哲学正是：**通过构建来理解**（understanding via building）。

不过，这一理念在当下遇到了一点现实挑战……

### 语言模型的工业化与尺度鸿沟

![工业化浪潮历史图景](https://upload.wikimedia.org/wikipedia/commons/c/cc/Industrialisation.jpg)

前沿大模型的训练成本极其高昂：

- **2023 年**：据报道，GPT-4 的训练成本高达 **\$100M**（约 1 亿美元，参见 [Wired 报道](https://www.wired.com/story/openai-ceo-sam-altman-the-age-of-giant-ai-models-is-already-over/)）。
- **2025 年**：xAI 建成包含 **230K GPUs**（23 万张 GPU）的超大规模集群用于训练 Grok（参见 [Elon Musk 推文](https://x.com/elonmusk/status/1947701807389515912)）。

与此同时，前沿闭源模型的构建细节均未公开。在 [GPT-4 技术报告（2023）](https://arxiv.org/pdf/2303.08774.pdf) 中，官方明确声明出于竞争格局与安全考量，报告不包含模型架构、参数规模、硬件配置、训练算力、数据集构造或训练方法等任何进一步细节：

![GPT-4 技术报告声明不披露架构、规模、硬件与训练细节](/assets/images/gpt4-no-details.png)

前沿大模型超出了高校课堂的资源能力范围。我们固然可以在课上构建小规模语言模型（$<1\text{B}$ 参数），但小模型的行为未必能代表超大语言模型。讲义给出了两个典型反例：

1. **注意力与 MLP 的 FLOPs 占比随规模发生迁移**：模型规模变化时，自注意力（Attention）与多层感知机（MLP）各自消耗的浮点运算量（FLOPs）比例会发生显著偏移（参见 [Stephen Roller 推文](https://x.com/stephenroller/status/1579993017234382849)）。

![不同规模下 Attention 与 MLP 所占 FLOPs 比例的变化曲线](/assets/images/roller-flops.png)

2. **行为能力随规模涌现**（Emergence）：许多下游能力在小模型上近乎随机猜测，只有在跨越特定算力或参数阈值后才突然显现（参见 [Wei et al., 2022](https://arxiv.org/pdf/2206.07682)）。

![语言模型随参数与算力规模扩大展现出的能力涌现曲线](/assets/images/wei-emergence-plot.png)

### 哪些知识能迁移到前沿大模型？

面对上述尺度鸿沟，可以将大语言模型领域的知识划分为三类：

- **底层机制**（Mechanics）：系统如何精确运转，例如 Transformer 的计算流、模型并行的通信与切分方式。
- **工程心智**（Mindset）：如何将硬件性能压榨到极致，如何严肃且系统地对待缩放（scaling）。
- **经验直觉**（Intuitions）：哪些数据决策与建模改动能够带来更高的准确率。

课堂可以完整传授**底层机制**与**工程心智**——这两类知识跨越尺度的迁移性极强；而**经验直觉**仅能部分传授，因为在小规模下成立的局部直觉未必能直接外推至前沿规模。

### 经验直觉的边界

事实上，即便在前沿工业界，仍有许多设计决策至今缺乏完备理论依据，纯粹源自大规模实验。一个广为流传的例子来自 Noam Shazeer 提出 SwiGLU 的论文（[GLU Variants Improve Transformer, 2020](https://arxiv.org/pdf/2002.05202.pdf)）——作者在结论中坦言无法解释这些架构为何有效，只能将其归因于“神圣的仁慈”（divine benevolence）：

![Noam Shazeer 论文中关于 SwiGLU 有效性归因于 divine benevolence 的经典段落](/assets/images/divine-benevolence.png)

### 苦涩的教训（The Bitter Lesson）

关于 Rich Sutton 著名的《苦涩的教训》，学术界与工程界存在常见误解：

- **错误解读**：规模（scale）决定一切，算法无关紧要。
- **正确解读**：**能够随规模有效扩展的算法**（algorithms that scale）才真正重要。

其核心定量关系可以概括为：

$$
\text{accuracy} = \text{efficiency} \times \text{resources}
$$

事实上，**规模越大，效率就越重要**——在超大规模算力投入下，任何低效设计都会转化为难以承受的算力浪费。已有实证研究（[arXiv:2005.04305](https://arxiv.org/abs/2005.04305)）表明，2012 至 2019 年间 ImageNet 领域仅算法效率就提升了 **44 倍**。

因此，本课程的核心问题框架是：**在给定的计算与数据预算下，能构建出的最佳模型是什么？** 换言之，贯穿全课的目标就是**最大化效率**（maximize efficiency）。

---

## 当前语言模型发展全景

### 前神经网络时代（2010s 之前）

- **英语熵的语言模型度量**：Claude Shannon 提出用语言模型衡量印刷体英文的信息熵（[Shannon, 1950](https://www.princeton.edu/~wbialek/rome/refs/shannon_51.pdf)）。
- **N-gram 语言模型**：广泛应用于经典机器翻译与语音识别系统，Google 曾基于 2T tokens 训练 5-gram 语言模型（[Brants et al., 2007](https://aclanthology.org/D07-1090.pdf)）。

### 神经网络核心组件（2010s）

- **长短期记忆网络**（Long Short-Term Memory, LSTM，[Hochreiter & Schmidhuber, 1997](https://www.bioinf.jku.at/publications/older/2604.pdf)）。
- **首个神经语言模型**（[Bengio et al., 2003](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf)）：使用前馈神经网络基于前 $n$ 个词预测下一词。
- **序列到序列建模**（Sequence-to-Sequence, Seq2Seq，用于机器翻译，[Google, 2014](https://arxiv.org/pdf/1409.3215.pdf)）。
- **Adam 优化器**（[Kingma & Ba, 2014](https://arxiv.org/pdf/1412.6980.pdf)）：结合动量与 RMSProp 的自适应优化算法。
- **注意力机制**（Attention，用于机器翻译，[Bahdanau et al., 2015](https://arxiv.org/pdf/1409.0473.pdf)）。
- **Transformer 架构**（最初用于机器翻译，[Vaswani et al., 2017](https://arxiv.org/pdf/1706.03762.pdf)）。
- **混合专家模型**（Mixture of Experts, MoE，[Shazeer et al., 2017](https://arxiv.org/pdf/1701.06538.pdf)）。
- **模型并行**（Model Parallelism）：[GPipe (2018)](https://arxiv.org/pdf/1811.06965.pdf)、[ZeRO (2019)](https://arxiv.org/abs/1910.02054) 与 [Megatron-LM (2019)](https://arxiv.org/pdf/1909.08053.pdf)。

### 早期基础模型（2010s 末期）

- **ELMo**（[2018](https://arxiv.org/abs/1802.05365)）：基于 LSTM 预训练，通过微调提升下游任务效果。
- **BERT**（[2018](https://arxiv.org/abs/1810.04805)）：基于 Transformer 预训练，通过微调显著提升下游任务表现。
- **Google T5**（11B，[2019](https://arxiv.org/pdf/1910.10683.pdf)）：提出 C4 数据集，将所有 NLP 任务统一表述为文本到文本（text-to-text）范式。

### 拥抱缩放（Embracing Scaling）

- **OpenAI GPT-2**（1.5B，[2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)）：生成流利文本，首次展现出零样本（zero-shot）多任务迹象。
- **缩放定律**（Scaling Laws，[Kaplan et al., 2020](https://arxiv.org/pdf/2001.08361.pdf)）：为持续扩大模型与数据规模提供了可预测性与理论信心。
- **OpenAI GPT-3**（175B，[2020](https://arxiv.org/pdf/2005.14165.pdf)）：展现出强大的上下文学习（in-context learning）能力。
- **Google PaLM**（540B，[2022](https://arxiv.org/pdf/2204.02311.pdf)）：超大规模参数，但相对参数量处于欠训练（undertrained）状态。
- **DeepMind Chinchilla**（70B，[2022](https://arxiv.org/pdf/2203.15556.pdf)）：提出计算最优缩放定律（compute-optimal scaling laws）。

### 开放模型生态（Open Models）

**早期尝试**（旨在复现 GPT-3）：

- **EleutherAI**：发布开放预训练数据集 **The Pile**（[2020](https://arxiv.org/pdf/2101.00027.pdf)）与开放模型 **GPT-J**（[2021](https://arankomatsuzaki.wordpress.com/2021/06/04/gpt-j/)）。
- **Meta OPT**（175B，[2022](https://arxiv.org/pdf/2205.01068.pdf)）：GPT-3 规模复现，公开披露了大量大规模集群硬件故障问题。
- **Hugging Face / BigScience BLOOM**（176B，[2022](https://arxiv.org/abs/2211.05100)）：重点聚焦于多语言数据来源构建。

**可信的开放权重模型**（Open-weight：提供权重与技术论文）：

- **Meta Llama 系列**：[Llama (2023)](https://arxiv.org/pdf/2302.13971.pdf)、[Llama 2 (2023)](https://arxiv.org/pdf/2307.09288.pdf)、[Llama 3 (2024)](https://arxiv.org/abs/2407.21783)。
- **Mistral 系列**：[Mistral 7B (2023)](https://arxiv.org/pdf/2310.06825.pdf)、[Mixtral (2024)](https://arxiv.org/pdf/2401.04088.pdf)。
- **DeepSeek 系列**：[DeepSeek-67B (2024)](https://arxiv.org/pdf/2401.02954.pdf)、[DeepSeek-V2 (2024)](https://arxiv.org/abs/2405.04434)、[DeepSeek-V3 (2024)](https://arxiv.org/pdf/2412.19437.pdf)、[DeepSeek-R1 (2025)](https://arxiv.org/pdf/2501.12948.pdf)、[DeepSeek-V3.2 (2025)](https://arxiv.org/abs/2512.02556)。
- **Alibaba Qwen 系列**：[Qwen 2.5 (2024)](https://arxiv.org/abs/2412.15115)、[Qwen 3 (2025)](https://arxiv.org/abs/2505.09388)。
- **Moonshot Kimi 系列**：[Kimi k1.5 (2025)](https://arxiv.org/pdf/2501.12599.pdf)、[Kimi K2.5 (2026)](https://arxiv.org/abs/2602.02276)。
- **Z.ai GLM 系列**：[GLM-4.5 (2025)](https://arxiv.org/abs/2508.06471)、[GLM-5 (2026)](https://arxiv.org/abs/2602.15763)。
- **MiniMax 系列**：[MiniMax M2.5 (2026)](https://www.minimax.io/news/minimax-m25)。
- **Xiaomi MIMO 系列**：[Xiaomi MIMO v2 (2026)](https://mimo.xiaomi.com/mimo-v2-pro)。

上述开放权重模型的性能正逼近前沿闭源模型（GPT、Claude、Gemini 等）。

**全栈开源模型**（Open-source：同时开放权重、论文、训练代码与数据）：

- **AI2 OLMo 系列**：[OLMo 7B (2024)](https://arxiv.org/pdf/2402.00838.pdf)、[OLMo 2 (2025)](https://arxiv.org/abs/2501.00656)、[OLMo 3 (2025)](https://arxiv.org/abs/2512.13961)。
- **NVIDIA Nemotron 系列**：[Nemotron-4 15B (2024)](https://arxiv.org/pdf/2402.16819.pdf)、[Nemotron 3 (2025)](https://arxiv.org/abs/2512.20856)。
- **Marin 系列**（全过程开放研发）：[Marin 8B Retro (2025)](https://marin.readthedocs.io/en/latest/reports/marin-8b-retro/)、[Marin 32B Retro (2025)](https://marin.readthedocs.io/en/latest/reports/marin-32b-retro/)。

开放生态对于建立学术信任与推动技术创新至关重要（[arXiv:2403.07918](https://arxiv.org/abs/2403.07918)）。正是开源与开放权重模型贡献的思想与工程实践，使得 CS336 的教学成为可能。

### 什么是语言模型？

人们对“语言模型是什么”的认知在不到十年间历经了四代跃迁：

- **2018 年（BERT）**：拿来微调（fine-tune）的对象。
- **2020 年（GPT-3）**：通过提示词（prompt）驱动的对象。
- **2022 年（ChatGPT）**：能够直接对话（talk to）的对象（参见 [对话示例](https://huggingface.co/datasets/HuggingFaceTB/smoltalk/viewer/all/train?row=72&conversation-viewer=72)）。
- **2026 年（Agents）**：能够自主行动（act autonomously）的智能体（参见 [执行轨迹示例](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/viewer/default/train?conversation-viewer=1)）。

底层核心基础始终不变（注意力机制、GPU 核函数、优化算法），变化的是系统规格需求（更长的上下文窗口，以及对推理效率前所未有的高要求）。

---

## 可执行讲义（Executable Lecture）

本课程采用**可执行讲义**（executable lecture）形式——讲义本身是一段 Python 程序，其执行过程直接交付整堂课的文本、图像与运行结果。可执行讲义具备两大优势：

- **直接查看并运行代码**（一切内容皆为代码，且可通过 `@inspect` 实时追踪变量演化）：

```python
total = 0  # @inspect total
for x in [1, 2, 3]:  # @inspect x
    total += x  # @inspect total
```

- **清晰呈现讲义的层次化结构**：借助函数调用栈自然组织课程知识树。

---

## 课程管理与学习指南

所有课程官方信息均发布在 [课程主页](https://stanford-cs336.github.io/spring2026/)。这是一门 **5 学分**（5-unit）的高强度课程。Spring 2024 匿名课程评估中的一条评价极具代表性：

> *“仅仅这一份作业的工作量，就大约相当于 CS 224n 全部 5 份作业加上期末大项目的总和。而那还只是第一次作业。”*

### 为什么应该选修这门课

- 你对“系统底层究竟如何运转”抱有近乎偏执的钻研欲望。
- 你希望锤炼扎实的研究工程（research engineering）能力。

### 为什么不应该选修这门课

- 你本学期急需集中精力产出自己的科研成果（请先与导师商量）。
- 你只想了解 AI 领域最新潮的应用技术（如多模态、RAG 等，这类需求更适合选修研讨课）。
- 你只想在自己的应用场景上快速拿到好结果（此时直接提示或微调现有模型即可）。

### 校外自学方式

- 所有讲义材料与作业均在网上公开发布，欢迎自主跟学。
- 课堂录像通过 [CGOE](https://cgoe.stanford.edu/) 录制。

### 课程作业体系

- 共设 **5 次大型作业**：基础（basics）、系统（systems）、缩放定律（scaling laws）、数据（data）与对齐（alignment）。
- **不提供脚手架代码**（no scaffolding code），但官方提供单元测试与适配器接口（adapter interfaces）用于校验实现正确性。
- 开发流程为：先在本地实现并跑通单元测试以验证正确性，再上传至算力集群开展准确率与速度基准评测（benchmarking）。
- 部分作业设有排行榜（leaderboard），例如在给定训练预算下最小化困惑度（perplexity）。

### AI 使用政策

- 当今的编程智能体（coding agents）足以直接解出全部作业，但那样你将一无所获。
- 与此同时，AI 在答疑与概念辅导方面极具价值。
- 课程要求使用官方提供的 `AGENTS.md` 文件，指示 AI 遵循启发式教学原则；详细规范请阅读 [AI 政策指南](https://docs.google.com/document/d/1SZAlExB1qAc9izHt54gwunNpjKE6wXb8Y7yA_e-baK8/edit?tab=t.0)。

### 算力资源

- 感谢 [Modal](https://modal.com/) 为本学期提供 GPU 算力支持。
- 算力申请与使用流程请参阅 [算力接入指南](https://docs.google.com/document/d/1cHE0iKVyXLJ3XpIs2XuXTmZ-HMmPk2hIPeCvy-AydMg/edit?tab=t.otis27tacaef)。

---

## 课程大纲与五大核心模块

整门课程围绕五个依次递进的模块展开，分别对应 5 次工程作业：

1. **基础**（Basics · [Assignment 1](../asst1-basics/)）：分词、模型架构与训练。
2. **系统**（Systems · [Assignment 2](../asst2-systems/)）：GPU 核函数、并行训练与推理。
3. **缩放定律**（Scaling Laws · [Assignment 3](../asst3-scaling/)）：缩放配方与跨尺度预测。
4. **数据**（Data · [Assignment 4](../asst4-data/)）：评测体系、数据抓取、转换、过滤、去重与配比。
5. **对齐**（Alignment · [Assignment 5](../asst5-alignment/)）：RLHF、强化学习算法与 RL 基础设施。

### 模块一：基础（Basics）

**目标**：能够从零训练出一个基础语言模型。核心由三部分组成：分词、模型架构与训练。

#### 分词（Tokenization）

模型究竟在什么“原子单位”上进行建模？形式化地，分词器（tokenizer）负责在原始输入（字节流）与整数序列（tokens）之间建立双向转换：

![原始文本字符串经 Tokenizer 切分并映射为整数 Token ID 序列](/assets/images/tokenized-example.png)

目前最流行的分词算法是**字节对编码**（Byte-Pair Encoding, BPE，[Sennrich et al., 2016](https://arxiv.org/abs/1508.07909)），其核心直觉是将输入切分为高频共现的片段（chunks）。从效率视角看，分词带来两项关键收益：

- **缩短上下文长度**：例如将 $1000\text{ bytes}$ 压缩为约 $250\text{ tokens}$。
- **自适应计算分配**：将更多建模容量分配给输入中信息量更丰富的片段。

领域长期的理想是**无分词器**（tokenizer-free）架构，即直接以原始字节流作为模型输入，代表工作包括 [ByT5 (2021)](https://arxiv.org/abs/2105.13626)、[MegaByte (2023)](https://arxiv.org/pdf/2305.07185.pdf)、[BLT (2024)](https://arxiv.org/abs/2412.09871)、[T-Free (2024)](https://arxiv.org/abs/2406.19223) 与 [H-Net (2025)](https://arxiv.org/abs/2507.07955)。这类方法极具潜力，但目前尚未扩展至前沿大模型的超大规模。

#### 模型架构（Model Architecture）

起点是经典原始 Transformer 架构（[Vaswani et al., 2017](https://arxiv.org/pdf/1706.03762.pdf)）：

![原始 Transformer 模型架构图](/assets/images/transformer-architecture.png)

现代大语言模型在此基础上衍生出一系列关键演进：

- **激活函数**：从 ReLU 演进至 SwiGLU（[Shazeer, 2020](https://arxiv.org/pdf/2002.05202.pdf)）。
- **位置编码**：从正弦位置编码（sinusoidal）演进至旋转位置编码 RoPE（[Su et al., 2021](https://arxiv.org/pdf/2104.09864.pdf)）。
- **归一化**：LayerNorm（[2016](https://arxiv.org/pdf/1607.06450.pdf)）、RMSNorm（[2019](https://arxiv.org/abs/1910.07467)）、QK-Norm（[2023](https://arxiv.org/abs/2302.05442)），以及 Pre-Norm 与 Post-Norm 位置选择（[2020](https://arxiv.org/pdf/2002.04745.pdf)）。
- **注意力机制**：全连接自注意力、稀疏/局部注意力（[Sparse Transformer, 2019](https://arxiv.org/pdf/1904.10509.pdf)）、分组查询注意力 GQA（[2023](https://arxiv.org/pdf/2305.13245.pdf)）、多头潜在注意力 MLA（[DeepSeek-V2, 2024](https://arxiv.org/abs/2405.04434)）。
- **循环结构 / 状态空间模型 / 线性注意力**：[Linear Attention (2020)](https://arxiv.org/abs/2006.16236)、[Mamba-2 (2024)](https://arxiv.org/abs/2405.21060)、[Gated DeltaNet (2024)](https://arxiv.org/abs/2412.06464) 与 [Mamba-3 (2026)](https://arxiv.org/abs/2603.15569)。
- **前馈网络（MLP）**：从稠密（dense）前馈层扩展至混合专家 MoE（[Shazeer et al., 2017](https://arxiv.org/pdf/1701.06538.pdf)、[Switch Transformers, 2021](https://arxiv.org/abs/2101.03961)）。
- **模型形状配比**：隐藏维度（hidden dimension）、网络深度（depth）、注意力头数与专家数量。

#### 训练（Training）

如何为海量模型参数寻优？核心要素包括：

- **损失函数**：标准交叉熵损失及多 Token 预测（Multi-Token Prediction, MTP，[2024](https://arxiv.org/abs/2404.19737)、[DeepSeek-V3](https://arxiv.org/pdf/2412.19437.pdf)）。
- **优化器**：Adam（[2014](https://arxiv.org/pdf/1412.6980.pdf)）、AdamW（[2017](https://arxiv.org/pdf/1711.05101.pdf)）、SOAP（[2024](https://arxiv.org/abs/2409.11321)）、Muon（[2024](https://kellerjordan.github.io/posts/muon/)）。
- **初始化尺度**：Xavier 初始化（[Glorot & Bengio, 2010](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf)）、最大更新参数化 $\mu\text{P}$（[Yang et al., 2022](https://arxiv.org/abs/2203.03466)）。
- **学习率调度**：余弦退火（Cosine，[2017](https://arxiv.org/pdf/1608.03983.pdf)）、WSD 调度（Warmup-Stable-Decay，[2024](https://arxiv.org/pdf/2404.06395.pdf)）。
- **正则化**：Dropout、权重衰减（weight decay）。
- **批量大小**：临界批量大小（critical batch size，[McCandlish et al., 2018](https://arxiv.org/pdf/1812.06162.pdf)）。
- **MoE 专属机制**：负载均衡，例如无辅助损失均衡（aux-free load balancing，[2024](https://arxiv.org/abs/2408.15664)、[DeepSeek-V3](https://arxiv.org/pdf/2412.19437.pdf)）。

#### Assignment 1（Basics）

官方资料：[GitHub 仓库](https://github.com/stanford-cs336/assignment1-basics) · [作业规范 PDF](https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_spring2026_assignment1_basics.pdf) · [站内精解](../asst1-basics/)

- 实现 BPE 分词器。
- 实现 Transformer、交叉熵损失、AdamW 优化器与完整训练循环。
- 完成理论资源核算（resource accounting）。
- 在 TinyStories 与 OpenWebText 数据集上训练模型。
- **排行榜竞赛**：在单张 NVIDIA B200 上训练 **45 分钟**，最小化 OpenWebText 困惑度（参见 [去年排行榜](https://github.com/stanford-cs336/spring2025-assignment1-basics-leaderboard)）。

**高层设计原则**：一切架构与训练权衡都在平衡三个目标：

- **表达能力**（Expressivity）：能够刻画数据中的复杂依赖关系。
- **稳定性**（Stability）：将参数范数与梯度范数控制在合适的“金发姑娘区间”（goldilocks zone）。
- **效率**（Efficiency）：在硬件上实现高速训练与推理。

---

### 模块二：系统（Systems）

**目标**：将 GPU 或 TPU 硬件性能压榨至极限。核心包含算力基础、GPU 核函数、分布式并行与推理系统四部分。

#### 硬件基础与资源核算

- **资源核算**：精确刻画模型的显存占用与计算量特征。例如，在 $1\text{T}$ tokens 上训练一个 $70\text{B}$ 参数模型的总浮点运算量约为 $4.2 \times 10^{23}\text{ FLOPs}$：

```python
total_flops = 6 * 70e9 * 1e12  # Training 70B parameters on 1T tokens = 4.2e23 FLOPs @inspect total_flops
```

![GPU 高带宽显存 HBM 与流多处理器 SMs 之间的数据搬运示意图](/assets/images/compute-memory.png)

- 模型参数必须不断从高带宽显存（HBM）搬运至计算单元（SMs）。
- 以 NVIDIA B200 为例：其 BF16 算力达 **2.25 PFLOP/s**，显存带宽达 **8 TB/s**。
- **Roofline 分析**：判定算子处于计算受限（compute-bound）还是访存受限（memory-bound）。
- **基准测试与性能剖析**（benchmarking and profiling，如 `nsight`）：观测真实硬件上的执行瓶颈。

[DGX B200](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html) 的系统硬件互联拓扑如下：

![NVIDIA DGX B200 系统硬件拓扑图](https://docs.nvidia.com/dgx/dgxb200-user-guide/_images/dgx-b200-system-topology.png)

#### 核函数（Kernels）

- 核函数（kernel）是运行在 GPU 上的函数。
- 在 PyTorch 中，每个基础原语操作都会启动一个标准核函数。
- 通过手写自定义核函数，可以让 GPU 发挥极限吞吐。
- **核心原则**：合理组织计算顺序，**最大化减少数据搬运**。
  - **朴素执行**（Naive）：读 HBM → 算 A → 写 HBM → 读 HBM → 算 B → 写 HBM。
  - **融合执行**（Fused）：读 HBM → 连续算 A 与 B → 写 HBM。
- **核心策略**：算子融合（operator fusion，如矩阵乘 + 激活函数）、分块计算（tiling，如 FlashAttention）。
- **底层硬件效应**：线程束分化（warp divergence）、合并访存（memory coalescing）、共享内存存储体冲突（bank conflicts）、占用率（occupancy）与异步块传输（bulk-async memory transfers）。
- **实现语言与框架**：CUDA、**Triton**、CUTLASS、ThunderKittens。

#### 并行训练（Parallelism）

- 面对 1024 张 GPU 集群时如何扩展？
- GPU 跨卡通信速度甚至远慢于单卡 HBM 读写，但核心原则依然是“最小化数据移动”。
- 使用经典集合通信原语（collective operations），如 `gather`、`reduce`、`all-reduce`。
- 将显存状态（参数、激活值、梯度、优化器状态）分片（shard）至多张 GPU。
- **计算切分维度**：数据并行（data）、张量并行（tensor）、流水线并行（pipeline）、序列并行（sequence）与专家并行（expert）。

#### 推理（Inference）

- **目标**：给定提示词（prompt）生成后续 token——这是模型投入实际使用的必经环节。
- 推理同样支撑强化学习（RL）、测试时计算（test-time compute）与模型评测。
- 推理分为两个特征截然不同的阶段：**预填充**（prefill）与**解码**（decode）：

![推理阶段的 Prefill 预填充与 Decode 逐词解码两阶段结构](/assets/images/prefill-decode.png)

- **Prefill**（类似训练前向）：提示词 token 已全部给定，可一次性并行处理，属于**计算受限**（compute-bound）。
- **Decode**：每次仅能自回归生成单个 token，属于**访存受限**（memory-bound）。
- **加速解码的三大途径**：
  - 使用计算更轻量的模型（剪枝 pruning、量化 quantization、蒸馏 distillation）。
  - **投机解码**（Speculative decoding）：先用廉价的“草稿”模型快速生成多个候选 token，再交由完整大模型一次性并行验证打分，数学上保证严格无损（exact decoding）。
  - 系统级优化：融合核函数（fused kernels）与连续批处理（continuous batching）。

#### Assignment 2（Systems）

官方资料：[GitHub 仓库](https://github.com/stanford-cs336/assignment2-systems) · [Spring 2025 PDF](https://github.com/stanford-cs336/assignment2-systems/blob/spring2025/cs336_spring2025_assignment2_systems.pdf) · [站内精解](../asst2-systems/)

- 使用 Triton 实现融合 RMSNorm 核函数。
- 实现分布式数据并行（DDP）训练。
- 实现优化器状态分片（optimizer state sharding）。
- 对各项实现开展基准测试与性能剖析。

**推荐参考书**：[How to Scale Your Model](https://jax-ml.github.io/scaling-book/)——系统清晰地梳理了 LLM 底层系统的核心直觉；虽然由 Google 编写因而侧重 TPU，但顶层设计思想与 GPU 高度相通。

---

### 模块三：缩放定律（Scaling Laws）

**问题设定**：假如你手握 $10^{25}\text{ FLOPs}$ 的算力预算，应选择哪套超参数来训练最优模型？在目标全尺度上直接调参的代价高到完全不可行。

**关键观念转变**：不要把超参数看作某个单一尺度的静态配置，而应抽象为一套**缩放配方**（scaling recipe），即从算力到超参数的映射 $\text{FLOPs} \to \text{hyperparameters}$。针对任意缩放配方：

- 在多个较小尺度（例如最高 $10^{24}\text{ FLOPs}$）上运行实验，测量验证损失。
- 拟合一条缩放定律曲线，预测该配方在目标大尺度（如 $10^{25}\text{ FLOPs}$）下的预期损失。

由此可以获得两项关键能力：

1. 借助小尺度实验，面向目标大尺度系统优化缩放配方。
2. 在真正启动昂贵的大规模训练之前，提前精准预测目标损失。

缩放定律不会自动成立，它依赖于对缩放配方的严谨设计——例如通过特定参数化方式实现**超参数迁移**（hyperparameter transfer，如 [$\mu\text{P}$, 2022](https://arxiv.org/abs/2203.03466)）。在大模型工程中，**可预测性至少与最优性同等重要**。

**经典算力分配问题**：在给定总算力预算 $C = 6 N D$ 时，应当增大模型参数量 $N$，还是训练更多 token 数 $D$？经典计算最优缩放定律（[Kaplan et al., 2020](https://arxiv.org/pdf/2001.08361.pdf)、[Chinchilla, 2022](https://arxiv.org/pdf/2203.15556.pdf)）给出了标准实验范式：

- **IsoFLOP 曲线**：针对多组较小的固定 FLOPs 预算，逐一找出最优参数量 $N$。
- **幂律外推**：将各预算下的最优点拟合成缩放定律，外推至大规模算力预算。

![Chinchilla 论文中的 IsoFLOP 等算力曲线与参数-数据最优分配外推](/assets/images/chinchilla-isoflop.png)

- **核心结论**：$D \approx 20 N$ 近似为训练计算最优配比（例如 $70\text{B}$ 参数模型约需训练 $1.4\text{T}$ tokens）。
- **重要前提**：上述结论未计入推理阶段的长期成本——若考虑推理开销，工程实践通常会偏向更小但训练更充分的模型。

课堂还展示了 Marin 团队的实时外推案例（参见 [Percy Liang 推文](https://x.com/percyliang/status/2034367256277533100)）：在训练完成前预先登记（preregister）缩放预测损失，并在训练结束时检验实测曲线与预测的吻合度。

![Marin 团队基于缩放定律预先登记的损失外推预测图](https://pbs.twimg.com/media/HDuErvvbsAAQ5Yt?format=jpg&name=4096x4096)

#### Assignment 3（Scaling Laws）

官方资料：[GitHub 仓库](https://github.com/stanford-cs336/assignment3-scaling) · [Spring 2025 PDF](https://github.com/stanford-cs336/assignment3-scaling/blob/master/cs336_spring2025_assignment3_scaling.pdf) · [站内精解](../asst3-scaling/)

- 课程基于既有训练记录提供一个训练 API（输入超参数 → 返回验证损失）。
- 在限定 FLOPs 预算内提交“训练任务”以采集实验数据点。
- 基于采集的数据点拟合缩放定律。
- 提交外推后的目标超参数组合与预测损失。
- **排行榜竞赛**：在给定 FLOPs 预算下最小化最终损失。

---

### 模块四：数据与评测（Data）

核心问题：我们究竟希望模型具备哪些能力？多语言？出色对话？还是智能体编程？

#### 评测（Evaluation）

评测承担两大目标：

1. **内部评测**（Internal）：指导模型迭代研发，核心要求是跨尺度平滑变化，关注相对排序表现。
2. **外部评测**（External）：度量真实使用场景下的绝对质量，核心要求是生态效度（ecological validity）。

代表性评测形式包括：

1. **困惑度**（Perplexity）：理想情况下应在未公开于互联网的私有文档上评测，以规避数据污染（contamination）。
2. **前沿综合任务**：GPQA、HLE、SWE-Bench、Terminal-Bench。

语言模型是通用系统，因此必须构建多样化的评测体系。

#### 数据获取（Data Curation）

- 数据不会从天而降。
- 主要来源包括：互联网抓取的网页、书籍、arXiv 学术论文、GitHub 代码仓库等（下图以 The Pile 为例展示了多源预训练语料的构成比例）。

![EleutherAI The Pile 预训练语料库的各数据源占比分布](https://ar5iv.labs.arxiv.org/html/2101.00027/assets/pile_chart2.png)

- **版权与法律边界**：基于版权数据训练是否构成合理使用（fair use，参见 [arXiv:2303.15715](https://arxiv.org/pdf/2303.15715.pdf)）？许多时候需要通过商业授权采购数据（例如 Google 与 Reddit 达成的数据授权协议，参见 [Reuters 报道](https://www.reuters.com/technology/reddit-ai-content-licensing-deal-with-google-sources-say-2024-02-22/)）。
- **非纯文本原始形态**：原始数据多为 HTML、PDF 与文件系统目录，而非干净文本，必须经过系统化解析处理。

#### 数据处理流水线（Data Processing）

- **格式转换**（Transformation）：将 HTML/PDF 转换为干净文本，精准抽取主体正文。
- **过滤**（Filtering）：借助分类器保留高质量语料，剔除有害内容。
- **去重**（Deduplication）：使用布隆过滤器（Bloom filters）或 MinHash 节省算力并避免死记硬背（memorization）。
- **数据配比**（Data mixing）：决定各类数据源的上采样与下采样权重（[RegMix, 2025](https://arxiv.org/abs/2407.01492)、[OLMix, 2026](https://arxiv.org/abs/2602.12237)）。
- **改写与合成数据**（Rewriting / synthetic data）：利用语言模型增强改写真实语料，使其更贴近下游任务分布（[WRAP, 2024](https://arxiv.org/abs/2401.16380)）。

按训练阶段，数据通常划分为三类：

- **预训练数据**（Pretraining data）：规模庞大且高度多样。
- **中训练数据**（Mid-training data）：高质量语料，包含长上下文样本。
- **后训练数据**（Post-training data）：监督微调数据，涵盖多轮对话与含工具调用的智能体轨迹（agentic traces）。

#### Assignment 4（Data）

官方资料：[GitHub 仓库](https://github.com/stanford-cs336/assignment4-data) · [Spring 2025 PDF](https://github.com/stanford-cs336/assignment4-data/blob/spring2025/cs336_spring2025_assignment4_data.pdf) · [站内精解](../asst4-data/)

- 将 Common Crawl 原始 HTML 转换为纯文本。
- 训练分类器以完成质量筛选与有害内容过滤。
- 基于 MinHash 实现大规模去重。
- **排行榜竞赛**：在给定 token 预算下最小化困惑度。

---

### 模块五：对齐与强化学习（Alignment）

截至前四个模块，模型始终在**全监督信号**（预测下一个 token）下训练。当模型已具备合理基础能力后，可以进一步利用**弱监督**（weak supervision）提升表现。

**为何使用弱监督？** 因为在许多任务中，**评判回答的好坏远比直接生成高质量回答更容易**。

基本流程模板如下：

1. 让模型采样生成候选响应。
2. 使用人类标注、形式化验证器（verifier）或语言模型裁判（LM judge）对响应打分。
3. 更新模型参数，使其倾向于生成更高分的响应。

代表性算法：

- **PPO**（Proximal Policy Optimization，近端策略优化）：源自经典强化学习（[Schulman et al., 2017](https://arxiv.org/pdf/1707.06347.pdf)、[InstructGPT, 2022](https://arxiv.org/pdf/2203.02155.pdf)）。
- **DPO**（Direct Preference Optimization，直接偏好优化）：直接面向偏好数据优化，形式更为简洁（[Rafailov et al., 2023](https://arxiv.org/pdf/2305.18290.pdf)）。
- **GRPO**（Group Relative Policy Optimization，组相对策略优化）：移除独立的价值函数（value function）模型（[DeepSeekMath, 2024](https://arxiv.org/pdf/2402.03300.pdf)）。

主要工程挑战：

- 强化学习算法本身极不稳定且调参困难。
- 在大规模场景下需要全新基础设施支撑，例如带异步采样（async rollouts）的推理-训练协同框架。
- 必须在系统吞吐效率与策略在轨性（on-policyness）之间持续权衡。

#### Assignment 5（Alignment）

官方资料：[GitHub 仓库](https://github.com/stanford-cs336/assignment5-alignment) · [Spring 2025 PDF](https://github.com/stanford-cs336/assignment5-alignment/blob/spring2025/cs336_spring2025_assignment5_alignment.pdf) · [站内精解](../asst5-alignment/)

- 实现直接偏好优化（DPO）。
- 实现组相对策略优化（GRPO）。

---

### 贯穿全课的效率主线

切记整门课程的一切都围绕**效率**（efficiency）展开：

- **可用资源**：数据 + 硬件（计算力、显存容量、通信带宽）。
- **核心问题**：如何在固定资源集合下训练出性能最好的模型？

在当下，我们处于**算力受限**（compute-constrained）阶段，因此各个模块的设计选择都体现为“从现有硬件压榨最大回报”：

- **系统**：显而易见直接服务于硬件效率。
- **分词**：直接操作原始字节虽在概念上优雅，但在当今模型架构上计算极其低效。
- **模型架构**：大量演进（例如共享 KV cache、滑动窗口注意力）直接源于削减显存占用或降低 FLOPs 的动机。
- **数据过滤**：避免将宝贵算力浪费在低质或无关数据的梯度更新上。
- **缩放定律**：用较少算力在小模型上完成超参数搜索与配方验证。

而面向未来，整个领域终将步入**数据受限**（data-constrained）时代……

---

## 第一单元：文本分词（Tokenization）

本单元灵感源自 Andrej Karpathy 的分词专题视频（[YouTube 视频](https://www.youtube.com/watch?v=zduSFxRajkE)）。

### 1. 分词基础与抽象接口

计算机中的原始文本通常以 Unicode 字符串形式表示：

```python
string = "Hello, 🌍! 你好!"
```

语言模型则在 token 序列（通常用整数索引表示）上定义概率分布，例如：

```python
indices = [15496, 11, 995, 0]
```

因此，我们需要一个将字符串**编码**（encode）为 token 序列的过程，以及一个将 token 序列**解码**（decode）还原回字符串的过程。`Tokenizer` 正是实现 `encode` 与 `decode` 两个方法的抽象基类：

```python
class Tokenizer(ABC):
    """Abstract interface for a tokenizer."""
    def encode(self, string: str) -> list[int]:
        raise NotImplementedError

    def decode(self, indices: list[int]) -> str:
        raise NotImplementedError
```

### 2. 现代分词器行为观察与压缩率

可以通过交互式可视化网站 [Tiktokenizer](https://tiktokenizer.vercel.app/?encoder=gpt2) 直观感受主流分词器的切分规律。典型观察包括：

- **单词与其前导空格同属一个 token**（例如 `" world"` 作为整体被编码）。
- **同一单词出现在句首与句中时表示不同**（例如 `"hello hello"` 的前后两个词对应不同的 token ID）。
- **数字按每几位一组切分**（而非整串或逐位固定切分）。

下面实际运行 OpenAI 的 GPT-5 分词器（基于 `tiktoken` 的 `o200k_base` 编码）。先定义压缩率计算函数、分词器加载函数与词表导出函数：

```python
def get_compression_ratio(string: str, indices: list[int]) -> float:  # @inspect string indices
    """Given `string` that has been tokenized into `indices`, return the number of UTF-8 bytes per token.."""
    num_bytes = len(bytes(string, encoding="utf-8"))  # @inspect num_bytes
    num_tokens = len(indices)                       # @inspect num_tokens
    return num_bytes / num_tokens


def get_gpt5_tokenizer():
    # Code: https://github.com/openai/tiktoken
    return tiktoken.get_encoding("o200k_base")


def output_tokenizer(tokenizer, path: str):
    """Write out the vocabulary of `tokenizer` to `path`, one per line."""
    if not os.path.exists(path):
        vocab = [b.decode("utf-8", errors="replace") for b in tokenizer.token_byte_values()]
        with open(path, "w") as f:
            for token in vocab:
                f.write(token + "\n")
```

使用 `"Hello, 🌍! 你好!"` 检验 `encode()` 与 `decode()` 的无损往返（roundtrip），并计算压缩率与词表大小，最后将完整词表导出至 `var/gpt5_tokenizer_vocab.txt` 供检视：

```python
tokenizer = get_gpt5_tokenizer()  # @stepover
string = "Hello, 🌍! 你好!"  # @inspect string

# Check that encode() and decode() roundtrip:
indices = tokenizer.encode(string)  # @inspect indices
reconstructed_string = tokenizer.decode(indices)  # @inspect reconstructed_string
assert string == reconstructed_string

compression_ratio = get_compression_ratio(string, indices)  # @inspect compression_ratio
vocabulary_size = tokenizer.n_vocab  # @inspect vocabulary_size

output_tokenizer(tokenizer, "var/gpt5_tokenizer_vocab.txt")  # @stepover
```

**压缩率与词表大小的权衡**：

- **压缩率**（Compression Ratio）定义为平均每个 token 编码的 UTF-8 字节数：
  $$
  \text{Compression Ratio} = \frac{\text{num\_bytes}}{\text{num\_tokens}}
  $$
- 压缩率越高，相同文本对应的 token 序列越短——由于自注意力计算量与序列长度呈平方关系（$O(N^2)$），高压缩率能显著降低计算开销。
- 提高压缩率的一个直接方式是增大**词表大小**（vocabulary size），即增加可选 token ID 的总数；但词表过大会引发稀疏性（sparsity）问题，使得大量低频 token 难以获得充分更新。

### 3. 字符级分词器（Character-based Tokenization）

Unicode 字符串本质上是 Unicode 字符序列。Python 中可通过 `ord` 将每个字符转换为对应的整数码点（code point），通过 `chr` 将码点还原回字符：

```python
assert ord("a") == 97
assert ord("🌍") == 127757
assert chr(97) == "a"
assert chr(127757) == "🌍"
```

基于此构建 `CharacterTokenizer`：

```python
class CharacterTokenizer(Tokenizer):
    """Represent a string as a sequence of Unicode code points."""
    def encode(self, string: str) -> list[int]:
        return list(map(ord, string))

    def decode(self, indices: list[int]) -> str:
        return "".join(map(chr, indices))
```

验证往返一致性并检查词表规模与压缩率：

```python
tokenizer = CharacterTokenizer()
string = "Hello, 🌍! 你好!"  # @inspect string
indices = tokenizer.encode(string)  # call ord @inspect indices @stepover
reconstructed_string = tokenizer.decode(indices)  # call chr @inspect reconstructed_string @stepover
assert string == reconstructed_string

vocabulary_size = max(indices) + 1  # This is a lower bound @inspect vocabulary_size
compression_ratio = get_compression_ratio(string, indices)  # @inspect compression_ratio @stepover
```

对 `"Hello, 🌍! 你好!"`（13 个 Unicode 字符、20 个 UTF-8 字节），编码得到的码点列表为 `[72, 101, 108, 108, 111, 44, 32, 127757, 33, 32, 20320, 22909, 33]`，词表大小下界高达 `max(indices) + 1 = 127758`，压缩率仅为 $20 / 13 \approx 1.54$ bytes/token。

Unicode 标准目前收录了约 15 万个字符（参见 [Wikipedia Unicode 字符列表](https://en.wikipedia.org/wiki/List_of_Unicode_characters)），字符级分词存在两大硬伤：

- **问题 1**：词表极其庞大。
- **问题 2**：海量字符极其罕见（例如 `"🌍"`），导致词表空间利用率极低。

结论：字符级分词堪称“**两头不讨好**”（worst of both worlds）——词表极大，压缩率却依然很低。

### 4. 字节级分词器（Byte-based Tokenization）

任何 Unicode 字符串都可以表示为字节序列，每个字节对应 `0` 到 `255` 之间的整数。最通用的 Unicode 编码标准是 [UTF-8](https://en.wikipedia.org/wiki/UTF-8)。

部分 Unicode 字符仅占单个字节，另一些字符则占用多个字节：

```python
assert bytes("a", encoding="utf-8") == b"a"
assert bytes("🌍", encoding="utf-8") == b"\xf0\x9f\x8c\x8d"
```

基于 UTF-8 字节流构建 `ByteTokenizer`：

```python
class ByteTokenizer(Tokenizer):
    """Represent a string as a sequence of bytes."""
    def encode(self, string: str) -> list[int]:
        string_bytes = string.encode("utf-8")  # @inspect string_bytes
        indices = list(map(int, string_bytes))  # @inspect indices
        return indices

    def decode(self, indices: list[int]) -> str:
        string_bytes = bytes(indices)  # @inspect string_bytes
        string = string_bytes.decode("utf-8")  # @inspect string
        return string
```

运行往返测试并度量指标：

```python
tokenizer = ByteTokenizer()
string = "Hello, 🌍! 你好!"  # @inspect string
indices = tokenizer.encode(string)  # @inspect indices @stepover
reconstructed_string = tokenizer.decode(indices)  # @inspect reconstructed_string @stepover
assert string == reconstructed_string

vocabulary_size = 256  # @inspect vocabulary_size
compression_ratio = get_compression_ratio(string, indices)  # @inspect compression_ratio @stepover
assert compression_ratio == 1
```

对 `"Hello, 🌍! 你好!"`，`indices` 为长度 20 的字节整数列表 `[72, 101, 108, 108, 111, 44, 32, 240, 159, 140, 141, 33, 32, 228, 189, 160, 229, 165, 189, 33]`。

- **优势**：词表紧凑固定，单字节恰好对应 `256` 种取值，绝无未登录词。
- **致命缺陷**：压缩率恒等于 `1`（`compression_ratio == 1`），导致编码后的序列极其冗长。由于 Transformer 的自注意力复杂度为序列长度的平方，上下文窗口严重受限，纯字节分词在现有架构下远不理想。

### 5. 词级分词器（Word-based Tokenization）

更贴近传统 NLP 的做法是将字符串按“词”切分：

```python
string = "I'll say supercalifragilisticexpialidocious!"

chunks = regex.findall(r"\w+|.", string)  # @inspect chunks

vocabulary_size = "Number of distinct chunks in the training data"
compression_ratio = get_compression_ratio(string, chunks)  # @inspect compression_ratio @stepover
```

上述正则表达式将连续的字母数字字符聚合成完整词块（对示例字符串得到 `['I', "'", 'll', ' ', 'say', ' ', 'supercalifragilisticexpialidocious', '!']`，共 8 个词块、44 字节，压缩率高达 `5.5` bytes/token）。要将其封装为完整 `Tokenizer`，只需为训练集中出现的每个不同词块建立到整数 ID 的映射字典。

- **优势**：每个 token 都具有完整语义（毕竟词是人类语言的基本单位），且压缩率高。
- **固有缺陷**：
  - 词表规模等于训练数据中所有不同词块的总数，极易无限膨胀。
  - 大量罕见词出现频次极低，模型几乎无法学到有效表示。
  - 无法自然提供固定上限的词表大小。
  - 训练集中未见的新词只能被替换为特殊的 `UNK`（unknown）标记——这既破坏无损重构，也会扰乱困惑度（perplexity）的严格计算。

### 6. 字节对编码（Byte-Pair Encoding, BPE）

#### 算法历史与核心思想

- **起源**：BPE 算法最初由 Philip Gage 于 1994 年提出，用于通用数据压缩（参见 [原始文章](http://www.pennelynn.com/Documents/CUJ/HTML/94HTML/19940045.HTM)）。
- **引入 NLP**：[Sennrich et al. (2016)](https://arxiv.org/abs/1508.07909) 将其改造引入神经机器翻译（在此之前，NLP 论文普遍采用词级分词）。
- **现代普及**：随后 [GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) 将字节级 BPE 确立为大语言模型的标准分词范式。

**基本思想**：在原始语料上**训练**（train）分词器，构建量身定制的数据驱动词表。

**核心直觉**：高频出现的字节序列由单个 token 表示；低频字节序列则自然拆解为多个更短的 token。

**算法草图**：从“每个单字节作为一个初始 token”出发，反复统计并合并当前语料中出现频次最高的相邻 token 对。

#### 完整实现代码（`lecture_01.py` 原版）

以下是讲义中的全部 BPE 核心数据结构与算法实现（包含 `merge`、`BPETokenizerParams`、`BPETokenizer`、`train_bpe` 与 `count_adjacent_pairs`）：

```python
def merge(indices: list[int], pair: tuple[int, int], new_index: int) -> list[int]:  # @inspect indices, @inspect pair, @inspect new_index
    """Return `indices`, but with all instances of `pair` replaced with `new_index`."""
    new_indices = []  # @inspect new_indices
    i = 0  # @inspect i
    while i < len(indices):
        if i + 1 < len(indices) and indices[i] == pair[0] and indices[i + 1] == pair[1]:
            new_indices.append(new_index)
            i += 2
        else:
            new_indices.append(indices[i])
            i += 1
    return new_indices


@dataclass(frozen=True)
class BPETokenizerParams:
    """All you need to specify a BPETokenizer."""
    vocab: dict[int, bytes]     # index -> bytes
    merges: dict[tuple[int, int], int]  # index1,index2 -> new_index


class BPETokenizer(Tokenizer):
    """BPE tokenizer given a set of merges and a vocabulary."""
    def __init__(self, params: BPETokenizerParams):
        self.params = params

    def encode(self, string: str) -> list[int]:
        indices = list(map(int, string.encode("utf-8")))  # @inspect indices
        # Note: this is a very slow implementation
        for pair, new_index in self.params.merges.items():  # @inspect pair, @inspect new_index
            indices = merge(indices, pair, new_index)  # @stepover
        return indices

    def decode(self, indices: list[int]) -> str:
        bytes_list = list(map(self.params.vocab.get, indices))  # @inspect bytes_list
        string = b"".join(bytes_list).decode("utf-8")  # @inspect string
        return string


def train_bpe(string: str, num_merges: int) -> BPETokenizerParams:  # @inspect string, @inspect num_merges
    # Start with the list of bytes of `string`.
    indices = list(map(int, string.encode("utf-8")))  # @inspect indices
    merges: dict[tuple[int, int], int] = {}  # index1, index2 => merged index
    vocab: dict[int, bytes] = {x: bytes([x]) for x in range(256)}  # index -> bytes

    for i in range(num_merges):
        # Count the number of occurrences of each pair of tokens
        counts = count_adjacent_pairs(indices)  # @inspect counts @stepover

        # Find the most common pair
        pair = max(counts, key=counts.get)  # @inspect pair

        # Merge that pair
        new_index = 256 + i  # @inspect new_index
        merges[pair] = new_index  # @inspect merges
        vocab[new_index] = vocab[pair[0]] + vocab[pair[1]]  # @inspect vocab
        indices = merge(indices, pair, new_index)  # @inspect indices @stepover

    compression_ratio = get_compression_ratio(string, indices)  # @inspect compression_ratio

    return BPETokenizerParams(vocab=vocab, merges=merges)


def count_adjacent_pairs(indices: list[int]) -> dict[tuple[int, int], int]:
    """Return a dictionary mapping each adjacent pair of tokens in `indices` to the number of times it occurs."""
    counts = defaultdict(int)
    for index1, index2 in zip(indices, indices[1:]):
        counts[(index1, index2)] += 1
    return counts
```

#### 训练与使用追踪

在语料 `"the cat in the hat"` 上执行 3 轮合并，并用学到的参数对新文本 `"the quick brown fox"` 编解码：

```python
# Training the tokenizer
string = "the cat in the hat"  # @inspect string
params = train_bpe(string, num_merges=3)

# Using the tokenizer
tokenizer = BPETokenizer(params)  # @stepover
string = "the quick brown fox"  # @inspect string
indices = tokenizer.encode(string)  # @inspect indices
reconstructed_string = tokenizer.decode(indices)  # @inspect reconstructed_string @stepover
assert string == reconstructed_string
```

下表逐步展示 `train_bpe("the cat in the hat", num_merges=3)` 的中间演化状态（初始为 18 字节，长度 18）：

| 迭代步 | 最高频相邻对 `pair` | 对应字节拼接 | 频次 | 新 ID `new_index` | 合并后序列长度 | 当前压缩率（bytes/token） |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 初始 | — | — | — | — | 18 | 1.000 |
| `i = 0` | `(116, 104)` | `b't' + b'h' -> b'th'` | 2 | `256` | 16 | 1.125 |
| `i = 1` | `(256, 101)` | `b'th' + b'e' -> b'the'` | 2 | `257` | 14 | 1.286 |
| `i = 2` | `(257, 32)` | `b'the' + b' ' -> b'the '` | 2 | `258` | 12 | 1.500 |

训练完成后，用该分词器编码新句子 `"the quick brown fox"` 时，开头的 `"the "` 依次经由 `(116, 104) -> 256`、`(256, 101) -> 257`、`(257, 32) -> 258` 合并为单个 token `258`，其余未在训练语料中形成高频合并的字符回退为单字节 ID，最终得到 `[258, 113, 117, 105, 99, 107, 32, 98, 114, 111, 119, 110, 32, 102, 111, 120]`，且 `decode` 严格无损还原原串。

#### 四类分词方案横向对比

| 分词范式 | 词表大小 | 压缩率 | 未登录词（OOV） | 核心瓶颈 |
| :--- | :--- | :--- | :--- | :--- |
| **字符级**（Character） | 极大（约 150K+ Unicode 字符） | 低 | 仍受字符集覆盖限制 | 词表大且稀疏，压缩率低（两头不讨好） |
| **字节级**（Byte） | 极小且固定（256） | 极差（恒为 1） | 无 | 序列过长，导致 $O(N^2)$ 注意力代价暴涨 |
| **词级**（Word） | 随语料无限膨胀 | 高 | 需依赖 `<UNK>` 标记 | 词表无固定上限，罕见词稀疏且破坏困惑度计算 |
| **字节级 BPE** | 可控（`256 + num_merges`） | 高 | 无（自动回退单字节） | 作为独立预处理步骤，尚未与主模型端到端联合学习 |

#### Assignment 1 中的四项进阶工程要求

上述教学实现完整阐明了 BPE 的核心机理，但在 [Assignment 1](../asst1-basics/) 中需要进一步完成四项关键升级：

1. **优化 `encode()` 复杂度**：当前代码线性遍历词表中的全部合并规则（`self.params.merges`），应改为仅处理当前序列中实际存在的相关合并。
2. **识别并保留特殊词元**（special tokens）：例如 `<|endoftext|>`，确保其作为原子整体保留而不被常规字节合并破坏。
3. **引入预分词**（pre-tokenization）：例如采用 GPT-2 分词器的正则表达式先对原始文本切分边界，再在独立片段内统计与合并。
4. **极致性能优化**：尽可能提升 BPE 训练与编解码的执行速度。

### 7. 分词单元总结

- **分词器本质**：建立字符串与整数 token 索引序列之间的双向映射（strings $\leftrightarrow$ tokens）。
- **朴素方案局限**：字符级、纯字节级与词级分词均高度次优。
- **BPE 的价值**：一种高效、数据驱动的启发式方法。
- **未来展望**：目前分词仍是独立于模型之外的预处理步骤，未来或许能够实现从原始字节出发的端到端建模。

然而，无论未来的替代方案采取何种具体形式，都必须满足两条根本原则：

1. 模型（例如 Transformer）应当运行在序列（文本、视频、DNA 等）的**抽象片段**（chunks / abstractions）之上。
2. 片段划分必须是**可变粒度**（variable）的，从而将更多模型计算容量分配给信息更密集、更关键的片段。

---

**下一讲预告**：[Lecture 2 — PyTorch 基础原语与资源核算（Resource Accounting）](../lec02-pytorch-accounting/)。
