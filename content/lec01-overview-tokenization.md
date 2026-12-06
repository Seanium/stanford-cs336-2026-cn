本讲由 Percy Liang 主讲，对应官方代码讲义 [`lecture_01.py`](https://github.com/stanford-cs336/lectures/blob/main/lecture_01.py)，内容涵盖 **Stanford CS336 (Spring 2026) 课程动机与大语言模型全景图**、**五大核心模块与课程大纲**，以及第一单元的首个技术主题——**文本分词（Tokenization）与字节级 BPE（Byte-level BPE）的从零实现**。

---

## 课程介绍与设计哲学（Welcome）

![CS336 Spring 2026 教学团队合影](/assets/images/course-staff.png)

欢迎来到 **CS336: Language Models From Scratch（从零构建大语言模型，Spring 2026）**——这是本课程的第 3 届开设。第 2 届（Spring 2025）的课程录像已在 [YouTube 播放列表](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_) 公开。

2026 春季学期的核心更新包括：
- **延续“从零实现（from scratch）”哲学**：不依赖高层黑盒封装，从底层组件亲手构建并训练语言模型。
- **聚焦单位时间价值最高的概念**：抓住主干脉络，避免陷入细枝末节而“只见树木不见森林（don't lose the forest for the trees）”。
- **增加现代语言模型核心组件覆盖**：进一步强化对混合专家模型（Mixture of Experts, MoE）、长上下文（long-context）以及智能体（agents）等前沿要素的讲解。

---

## 为什么开设这门课（Why This Course Exists）

### 抽象层上移与“渗漏抽象”危机

过去十年间，研究者的日常工作方式发生了剧变，逐渐与底层技术脱节（disconnected）：
- **2016 年**：研究者从零编写并训练自己的模型。
- **2018 年**：研究者下载预训练模型（如 BERT）并进行微调（fine-tuning）。
- **今天**：研究者往往直接调用闭源 API（如 GPT、Claude、Gemini）进行提示词工程（prompting）。

抽象层级的提升虽然显著提高了开发效率，但在深度学习与大模型领域存在两大根本问题：
1. **抽象是高度“渗漏”的（leaky abstractions）**：与编程语言或操作系统不同，大模型的算法行为、数值稳定性与硬件吞吐耦合极深，上层接口无法屏蔽底层硬件与优化动态。
2. **基础研究仍需“拆解全栈（tearing up the stack）”**：真正推动边界的创新往往需要横跨算子、架构、并行与数据工程的联合设计。

因此，**只有对技术全栈有完整深入的理解，才能开展真正的基础研究**。本课程的哲学正是：**通过亲手构建来理解（understanding via building）**。

### 语言模型的工业化与尺度鸿沟

然而，“从零构建”在今天面临一个现实难题——前沿大模型的工业化与极高门槛：

![工业化浪潮示意图](https://upload.wikimedia.org/wikipedia/commons/c/cc/Industrialisation.jpg)

- **2023 年**：据报道，GPT-4 的训练成本高达约 **1 亿美元（\$100M）**（[Wired 报道](https://www.wired.com/story/openai-ceo-sam-altman-the-age-of-giant-ai-models-is-already-over/)）。
- **2025 年**：xAI 建成了拥有 **23 万张 GPU（230K GPUs）** 的超大规模集群用于训练 Grok（[Elon Musk 推文](https://x.com/elonmusk/status/1947701807389515912)）。

与此同时，前沿闭源模型往往不公开任何构建细节。正如 [GPT-4 技术报告（2023）](https://arxiv.org/pdf/2303.08774.pdf) 中所直言：出于竞争格局与安全考量，报告不包含模型架构、参数规模、硬件、训练算力、数据集构造或训练方法的任何进一步细节。

![GPT-4 技术报告声明不披露架构、算力与数据细节](/assets/images/gpt4-no-details.png)

尽管我们无法在课堂上复现千亿美元级的集群，只能训练小规模语言模型（如 $<1\text{B}$ 参数），但小模型并非总是能代表超大模型的行为。课堂上列举了两个典型反例：

1. **计算开销分布随规模发生结构性迁移**：随着模型尺度扩大，注意力机制（Attention）与多层感知机（MLP）所占的 FLOPs 比例显著变化（[Stephen Roller 推文](https://x.com/stephenroller/status/1579993017234382849)）。

![不同模型规模下 Attention 与 MLP 的 FLOPs 占比变化曲线](/assets/images/roller-flops.png)

2. **能力随规模呈现涌现现象（Emergence）**：某些下游任务能力在小模型上近乎随机猜测，只有在跨过特定算力/参数阈值后才突然跃升（[Wei et al., 2022](https://arxiv.org/pdf/2206.07682)）。

![语言模型随参数规模扩大展现出的能力涌现曲线](/assets/images/wei-emergence-plot.png)

### 哪些知识能迁移到前沿大模型？

面对尺度鸿沟，我们可以将语言模型知识拆解为三类：
- **机制（Mechanics）**：系统如何运作（例如 Transformer 的精确计算流程、模型并行的通信拓扑）。
- **工程思维（Mindset）**：如何将硬件算力与带宽压榨到极致，如何严肃对待缩放定律（Scaling）。
- **经验直觉（Intuitions）**：哪些数据配比与建模改动会带来更好的准确率。

**课程可迁移性**：我们可以在课堂上完整传授 **机制** 与 **工程思维**（这两者跨越尺度的迁移性极强）；而 **经验直觉** 仅能部分传授，因为小模型上成立的局部直觉未必适用于万亿参数级别。

此外，部分设计决策至今尚无完备理论解释，纯属大规模实验的产物。例如 Noam Shazeer 在提出 SwiGLU 的论文（[GLU Variants Improve Transformer, 2020](https://arxiv.org/pdf/2002.05202.pdf)）中那句著名的结语：

![Noam Shazeer 论文中“将其归因于神圣的仁慈（divine benevolence）”的经典段落](/assets/images/divine-benevolence.png)

### “苦涩的教训（The Bitter Lesson）”的正确解读

- **错误解读**：规模（Scale）决定一切，算法（Algorithms）无关紧要。
- **正确解读**：**能够随规模有效扩展的算法（algorithms that scale）才真正重要**。

其核心等式可概括为：

$$
\text{Accuracy} = \text{Efficiency} \times \text{Resources}
$$

事实上，**规模越大，效率（Efficiency）越重要**——在百亿级算力投资下，任何低效设计都会被急剧放大为不可承受的算力浪费。已有研究（[arXiv:2005.04305](https://arxiv.org/abs/2005.04305)）表明，2012 至 2019 年间 ImageNet 领域仅算法效率就提升了 **44 倍**。

因此，本课程的根本问题设定是：**在给定的计算（compute）与数据（data）预算下，如何构建出性能最优的模型？** 换言之，核心目标就是**最大化效率（maximize efficiency）**。

---

## 当前语言模型生态全景（Current LM Landscape）

### 前神经网络时代（2010s 之前）
- **信息论奠基**：Claude Shannon 提出语言模型用于度量英文文本的熵（[Prediction and Entropy of Printed English, 1950](https://www.princeton.edu/~wbialek/rome/refs/shannon_51.pdf)）。
- **N-gram 统计语言模型**：在机器翻译与语音识别系统中广泛应用，Google 曾训练覆盖 2T tokens 的 5-gram 模型（[Brants et al., 2007](https://aclanthology.org/D07-1090.pdf)）。

### 神经网络核心组件奠基（2010s）
- **LSTM**（[Hochreiter & Schmidhuber, 1997](https://www.bioinf.jku.at/publications/older/2604.pdf)）：长短期记忆网络，解决循环网络的梯度消失问题。
- **首个神经概率语言模型**（[Bengio et al., 2003](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf)）：使用前馈神经网络基于前 $n$ 个词预测下一词。
- **Sequence-to-Sequence（Seq2Seq）**（[Google, 2014](https://arxiv.org/pdf/1409.3215.pdf)）：编码整句为向量再解码翻译。
- **Adam 优化器**（[Kingma & Ba, 2014](https://arxiv.org/pdf/1412.6980.pdf)）：融合动量与 RMSProp 的自适应优化算法。
- **注意力机制（Attention）**（[Bahdanau et al., 2015](https://arxiv.org/pdf/1409.0473.pdf)）：打破定长瓶颈向量限制的软对齐机制。
- **Transformer 架构**（[Vaswani et al., 2017](https://arxiv.org/pdf/1706.03762.pdf)）：彻底摒弃循环结构，基于自注意力实现高并行度序列建模。
- **混合专家（Mixture of Experts, MoE）**（[Shazeer et al., 2017](https://arxiv.org/pdf/1701.06538.pdf)）：条件计算以扩展参数容量而不线性增加 FLOPs。
- **模型并行（Model Parallelism）**：[GPipe (2018)](https://arxiv.org/pdf/1811.06965.pdf) 流水线并行、[ZeRO (2019)](https://arxiv.org/abs/1910.02054) 零冗余优化器状态切分、[Megatron-LM (2019)](https://arxiv.org/pdf/1909.08053.pdf) 张量并行。

### 早期基础模型（2010s 末期）
- **ELMo**（[2018](https://arxiv.org/abs/1802.05365)）：基于 LSTM 预训练双向上下文表示，微调提升下游任务。
- **BERT**（[2018](https://arxiv.org/abs/1810.04805)）：基于 Transformer 编码器掩码预训练与下游微调范式。
- **Google T5 (11B)**（[2019](https://arxiv.org/pdf/1910.10683.pdf)）：提出 Colossal Cleaned Common Crawl (C4) 数据集，将所有 NLP 任务统一为 text-to-text 范式。

### 拥抱缩放定律（Embracing Scaling）
- **OpenAI GPT-2 (1.5B)**（[2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)）：生成连贯长文本，首次展现出零样本（zero-shot）多任务学习迹象。
- **Scaling Laws**（[Kaplan et al., 2020](https://arxiv.org/pdf/2001.08361.pdf)）：揭示模型损失与参数量、数据量、算力之间的幂律关系，为大规模投入提供可预测性。
- **OpenAI GPT-3 (175B)**（[2020](https://arxiv.org/pdf/2005.14165.pdf)）：基于 300B tokens 训练，展现出强大的上下文学习（in-context learning）能力。
- **Google PaLM (540B)**（[2022](https://arxiv.org/pdf/2204.02311.pdf)）：在 6,144 块 TPUv4 上取得 46.2% MFU，但训练 token 相对参数量偏少（undertrained）。
- **DeepMind Chinchilla (70B)**（[2022](https://arxiv.org/pdf/2203.15556.pdf)）：修正了 Kaplan 结论，提出在固定算力下模型参数与训练数据应同比例放大的计算最优缩放定律（compute-optimal scaling laws）。

### 开源与开放权重模型谱系（Open Models）

**早期复现 GPT-3 的尝试**：
- **EleutherAI**：构建开放数据集 **The Pile**（825GB 文本，22 个子集，[2020](https://arxiv.org/pdf/2101.00027.pdf)）并训练开源模型 **GPT-J (6.7B)**（[2021](https://arankomatsuzaki.wordpress.com/2021/06/04/gpt-j/)）。
- **Meta OPT (175B)**（[2022](https://arxiv.org/pdf/2205.01068.pdf)）：GPT-3 级复现（992 张 A100 80GB 训练两个月），公开记录了大量大规模集群硬件故障与训练稳定性难题。
- **Hugging Face / BigScience BLOOM (176B)**（[2022](https://arxiv.org/abs/2211.05100)）：基于多语种 ROOTS 语料，重点探索合乎伦理的数据源构建与多语言训练。

**可信的开放权重模型（Open-Weight：开放权重 + 技术论文）**：
- **Meta Llama 系列**：[Llama (2023)](https://arxiv.org/pdf/2302.13971.pdf)、[Llama 2 (2023)](https://arxiv.org/pdf/2307.09288.pdf)、[Llama 3 (2024, 405B / 15T tokens)](https://arxiv.org/abs/2407.21783)。
- **Mistral 系列**：[Mistral 7B (2023)](https://arxiv.org/pdf/2310.06825.pdf)、[Mixtral MoE (2024)](https://arxiv.org/pdf/2401.04088.pdf)。
- **DeepSeek 系列**：[DeepSeek-67B (2024)](https://arxiv.org/pdf/2401.02954.pdf)、[DeepSeek-V2 (2024, MLA)](https://arxiv.org/abs/2405.04434)、[DeepSeek-V3 (2024)](https://arxiv.org/pdf/2412.19437.pdf)、[DeepSeek-R1 (2025)](https://arxiv.org/pdf/2501.12948.pdf)、[DeepSeek-V3.2 (2025)](https://arxiv.org/abs/2512.02556)。
- **Alibaba Qwen 系列**：[Qwen 2.5 (2024)](https://arxiv.org/abs/2412.15115)、[Qwen 3 (2025)](https://arxiv.org/abs/2505.09388)。
- **Moonshot Kimi 系列**：[Kimi k1.5 (2025)](https://arxiv.org/pdf/2501.12599.pdf)、[Kimi K2.5 (2026)](https://arxiv.org/abs/2602.02276)。
- **智谱（Z.ai）GLM 系列**：[GLM-4.5 (2025)](https://arxiv.org/abs/2508.06471)、[GLM-5 (2026)](https://arxiv.org/abs/2602.15763)。
- **MiniMax 系列**：[MiniMax M2.5 (2026)](https://www.minimax.io/news/minimax-m25)。
- **Xiaomi MIMO 系列**：[Xiaomi MIMO v2 (2026)](https://mimo.xiaomi.com/mimo-v2-pro)。

这些开放权重模型的性能已逼近甚至比肩前沿闭源模型（GPT、Claude、Gemini 等）。

**全栈开源模型（Open-Source：开放权重 + 论文 + 训练代码 + 数据配方）**：
- **AI2 OLMo 系列**：[OLMo 7B (2024)](https://arxiv.org/pdf/2402.00838.pdf)、[OLMo 2 (2025)](https://arxiv.org/abs/2501.00656)、[OLMo 3 (2025)](https://arxiv.org/abs/2512.13961)。
- **NVIDIA Nemotron 系列**：[Nemotron-4 15B (2024)](https://arxiv.org/pdf/2402.16819.pdf)、[Nemotron 3 (2025)](https://arxiv.org/abs/2512.20856)。
- **Marin 系列（完全开放研发过程）**：[Marin 8B Retro (2025)](https://marin.readthedocs.io/en/latest/reports/marin-8b-retro/)、[Marin 32B Retro (2025)](https://marin.readthedocs.io/en/latest/reports/marin-32b-retro/)。

开放生态对建立学术信任与推动底层创新至关重要（[arXiv:2403.07918](https://arxiv.org/abs/2403.07918)），正是开源与开放权重模型的技术沉淀使得 CS336 能够讲授现代前沿大模型。

### “什么是语言模型？”的范式演变
- **2018 (BERT)**：需要你拿去微调（fine-tune）的特征提取器。
- **2020 (GPT-3)**：需要你用提示词（prompt）驱动的文本补全器。
- **2022 (ChatGPT)**：能与你多轮对话（talk to）的助手（参见 [HuggingFaceTB/smoltalk 对话示例](https://huggingface.co/datasets/HuggingFaceTB/smoltalk/viewer/all/train?row=72&conversation-viewer=72)）。
- **2026 (Agents)**：能够自主规划并调用工具执行任务的智能体（参见 [SWE-rebench-openhands 轨迹示例](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/viewer/default/train?conversation-viewer=1)）。

底层数学与系统基础一脉相承（注意力机制、GPU 核函数、优化器），变化的是系统规格要求（超长上下文、智能体多步推理下的极致推理吞吐与延迟效率）。

---

## 可执行讲义格式说明（Executable Lectures）

本课程的讲义本身就是一个**可执行程序（executable lecture）**，通过运行 Python 脚本渲染讲义文本、图表与实时变量状态（`@inspect`）：
- **讲义即代码，所见即可运行**：

```python
total = 0  # @inspect total
for x in [1, 2, 3]:  # @inspect x
    total += x  # @inspect total
```

- **层次化结构导航**：通过函数调用层级自然组织整个课程与单讲的知识树。

---

## 课程管理与学习建议（Course Logistics）

所有课程官方信息均发布在 [CS336 Spring 2026 课程主页](https://stanford-cs336.github.io/spring2026/)。这是一门 **5 学分（5-unit）** 的高强度工程与研究课程。Spring 2024 匿名评教中的一条著名评价写道：

> *“仅仅第一次作业的工作量，就大约相当于 CS 224n 全部 5 次作业再加上期末大项目的总和。而那还只是第一个作业。”*

- **适合选修的人群**：
  - 对大模型底层究竟如何工作有“强迫症式”钻研执念的人。
  - 希望锤炼扎实 **Research Engineering（研究工程）** 肌肉的人。
- **不建议选修的情况**：
  - 本学期急需推进自身既有科研产出（请先与导师沟通）。
  - 仅想快速了解多模态、RAG 等最新应用热门技巧（建议选择 Seminar 研讨课）。
  - 只想在自己的业务/研究领域拿到好结果（直接 prompt 或微调现有模型即可）。
- **校外跟学方式**：全部讲义与作业已在 GitHub 开源，课程录像通过 [CGOE](https://cgoe.stanford.edu/) 录制并向公众发布。
- **五大作业体系**：涵盖基础（Basics）、系统（Systems）、缩放定律（Scaling Laws）、数据（Data）与对齐（Alignment）。**不提供脚手架代码（no scaffolding code）**，仅提供单元测试与适配器接口（adapter interfaces）用于验证正确性；先在本地跑通单测，再提交至算力集群进行性能与精度基准测试；部分作业设有公开排行榜（Leaderboard，例如在给定训练预算下最小化验证集困惑度）。
- **AI 使用政策**：如今的 Coding Agents 足以直接写完所有作业，但那样你将学不到任何东西；AI 极适合担任答疑助教。课程要求使用官方提供的 `AGENTS.md`（引导 AI 以启发式教学而非代写方式辅导），详情参见 [AI Policy Guide](https://docs.google.com/document/d/1SZAlExB1qAc9izHt54gwunNpjKE6wXb8Y7yA_e-baK8/edit?tab=t.0)。
- **算力支持**：感谢 [Modal](https://modal.com/) 提供本学期计算集群支持，使用规范参见 [算力接入指南](https://docs.google.com/document/d/1cHE0iKVyXLJ3XpIs2XuXTmZ-HMmPk2hIPeCvy-AydMg/edit?tab=t.otis27tacaef)。

---

## 课程五大模块与资源效率主线（Course Syllabus）

全课程围绕五大模块展开，分别对应 5 次工程作业：
1. **Basics**（Assignment 1）：分词、模型架构、训练循环。
2. **Systems**（Assignment 2）：GPU 核函数、分布式并行、推理系统。
3. **Scaling Laws**（Assignment 3）：缩放定律与超参数迁移。
4. **Data**（Assignment 4）：评测体系、数据抓取、转换清洗、去重与配比。
5. **Alignment**（Assignment 5）：RLHF、RL 算法（PPO/DPO/GRPO）与 RL 训练系统。

贯穿全局的核心主线是**效率（Efficiency）**：给定有限资源（数据 + 硬件算力、显存容量与通信带宽），如何训练出最优模型？
- **当下我们处于算力受限（compute-constrained）时代**：
  - **Systems**：显而易见直接服务于硬件效率。
  - **Tokenization**：直接处理原始字节虽然数学上优雅，但在当今 Transformer 架构上算力极其低效。
  - **Model architecture**：大量架构改进（如共享 KV cache、滑动窗口注意力）本质上都是为了削减显存占用或 FLOPs。
  - **Data filtering**：避免把宝贵的 GPU 算力浪费在低质、无关甚至有毒的噪声数据更新上。
  - **Scaling laws**：用极小算力在小模型上完成超参数调优，再外推至目标规模。
- **而明天，我们将步入数据受限（data-constrained）时代……**

### 模块一：基础（Basics · Assignment 1）

目标：能够从零训练出一个基础大语言模型，包含 **Tokenization**、**Model Architecture** 与 **Training** 三大部分。

#### 1. 分词（Tokenization）
模型究竟在什么“原子单位（atoms）”上进行建模？形式化地，**Tokenizer** 负责在原始输入（字节流）与整数序列（tokens）之间建立双向映射。

![原始文本字符串通过 Tokenizer 切分并映射为整数 Token ID 序列](/assets/images/tokenized-example.png)

目前最主流的方法是 **Byte-Pair Encoding（BPE）**（[Sennrich et al., 2016](https://arxiv.org/abs/1508.07909)），核心直觉是将文本切分为高频共现的片段（chunks）。从效率视角看，BPE 带来两大收益：
- **缩短上下文长度**：例如 $1000\text{ bytes} \to \sim 250\text{ tokens}$，直接降低二次方注意力的序列代价。
- **自适应计算分配**：将更多建模容量集中分配给信息密度更高的语言片段。

学术界的理想是**无分词器（tokenizer-free）的端到端字节模型**，如 [ByT5 (2021)](https://arxiv.org/abs/2105.13626)、[MegaByte (2023)](https://arxiv.org/pdf/2305.07185.pdf)、[BLT (2024)](https://arxiv.org/abs/2412.09871)、[T-Free (2024)](https://arxiv.org/abs/2406.19223) 与 [H-Net (2025)](https://arxiv.org/abs/2507.07955)。这些探索极具前景，但目前尚未在前沿超大规模上全面取代 BPE。

#### 2. 模型架构（Model Architecture）
起点是原始 Transformer（[Vaswani et al., 2017](https://arxiv.org/pdf/1706.03762.pdf)），随后围绕核心部件演化出一系列现代改进：

![经典 Transformer 编码器-解码器架构图](/assets/images/transformer-architecture.png)

- **激活函数**：ReLU $\to$ **SwiGLU**（[Shazeer, 2020](https://arxiv.org/pdf/2002.05202.pdf)）。
- **位置编码**：正弦位置编码 $\to$ **RoPE（旋转位置编码）**（[Su et al., 2021](https://arxiv.org/pdf/2104.09864.pdf)）。
- **归一化**：LayerNorm（[2016](https://arxiv.org/pdf/1607.06450.pdf)）$\to$ **RMSNorm**（[2019](https://arxiv.org/abs/1910.07467)）、**QK-Norm**（[2023](https://arxiv.org/abs/2302.05442)）以及 Pre-Norm vs Post-Norm（[2020](https://arxiv.org/pdf/2002.04745.pdf)）。
- **注意力机制**：全连接自注意力 $\to$ 稀疏/局部注意力（[Sparse Transformer, 2019](https://arxiv.org/pdf/1904.10509.pdf)）、**分组查询注意力（GQA）**（[2023](https://arxiv.org/pdf/2305.13245.pdf)）、**多头潜在注意力（MLA）**（[DeepSeek-V2, 2024](https://arxiv.org/abs/2405.04434)）。
- **线性注意力 / 状态空间模型**：[Linear Attention (2020)](https://arxiv.org/abs/2006.16236)、[Mamba-2 (2024)](https://arxiv.org/abs/2405.21060)、[Gated DeltaNet (2024)](https://arxiv.org/abs/2412.06464)、[Mamba-3 (2026)](https://arxiv.org/abs/2603.15569)。
- **前馈网络（MLP）**：稠密 MLP $\to$ **混合专家（MoE）**（[2017](https://arxiv.org/pdf/1701.06538.pdf)、[Switch Transformers, 2021](https://arxiv.org/abs/2101.03961)）。
- **模型形状配比**：隐藏维度 $d_{\text{model}}$、层数 $L$、注意力头数与专家数量。

#### 3. 训练（Training）
如何高效稳定地优化模型参数：
- **损失函数**：标准交叉熵损失、多 Token 预测（MTP，[2024](https://arxiv.org/abs/2404.19737)、[DeepSeek-V3](https://arxiv.org/pdf/2412.19437.pdf)）。
- **优化器**：Adam（[2014](https://arxiv.org/pdf/1412.6980.pdf)）、AdamW（[2017](https://arxiv.org/pdf/1711.05101.pdf)）、SOAP（[2024](https://arxiv.org/abs/2409.11321)）、Muon（[2024](https://kellerjordan.github.io/posts/muon/)）。
- **初始化尺度**：Xavier Init（[2010](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf)）、最大更新参数化 $\mu\text{P}$（[2022](https://arxiv.org/abs/2203.03466)）。
- **学习率调度**：Cosine 退火（[2017](https://arxiv.org/pdf/1608.03983.pdf)）、WSD（Warmup-Stable-Decay，[2024](https://arxiv.org/pdf/2404.06395.pdf)）。
- **正则化与批量大小**：Dropout、Weight Decay、临界批量大小（Critical Batch Size，[2018](https://arxiv.org/pdf/1812.06162.pdf)）。
- **MoE 负载均衡**：无辅助损失均衡（Aux-free load balancing，[2024](https://arxiv.org/abs/2408.15664)、DeepSeek-V3）。

#### Assignment 1（Basics）内容概览
- 参考链接：[GitHub 仓库](https://github.com/stanford-cs336/assignment1-basics) / [作业规范 PDF](https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_spring2026_assignment1_basics.pdf)
- 实现完整 BPE 分词器、Transformer、交叉熵损失、AdamW 优化器与训练主循环。
- 完成理论资源核算（Resource Accounting），并在 TinyStories 与 OpenWebText 上训练模型。
- **排行榜竞赛**：在单卡 NVIDIA B200 上训练 **45 分钟**，最小化 OpenWebText 验证集困惑度（参见 [Spring 2025 榜单](https://github.com/stanford-cs336/spring2025-assignment1-basics-leaderboard)）。

**核心设计原则**：一切架构与训练决策都是在平衡三大要素——**表达能力（Expressivity）**、**数值稳定性（Stability，将参数与梯度范数保持在“金发姑娘区间”）**与 **硬件效率（Efficiency，训练与推理速度）**。

---

### 模块二：系统（Systems · Assignment 2）

目标：将 GPU 或 TPU 硬件性能压榨到极限，涵盖 **基础算力账本**、**GPU 核函数**、**分布式并行** 与 **推理系统**。

- **资源核算（Resource Accounting）**：定量刻画模型的显存与算力特征。例如训练一个 70B 参数模型处理 1T tokens 的总算力约为：

```python
total_flops = 6 * 70e9 * 1e12  # 4.2e23 FLOPs @inspect total_flops
```

![GPU 计算单元（SMs）与高带宽显存（HBM）之间的数据搬运示意图](/assets/images/compute-memory.png)

模型参数必须从显存（HBM）搬运到计算核心（SMs）。以 NVIDIA B200 为例，其 BF16 峰值算力达 **2.25 PFLOP/s**，HBM 内存带宽达 **8 TB/s**。通过 Roofline 分析判断算子处于算力受限（compute-bound）还是访存受限（memory-bound），并利用 `nsight` 进行剖析。

![NVIDIA DGX B200 系统硬件拓扑图](https://docs.nvidia.com/dgx/dgxb200-user-guide/_images/dgx-b200-system-topology.png)

- **核函数（Kernels）**：GPU 上执行的函数。PyTorch 每个原语会启动标准核函数；手写自定义核函数（CUDA / **Triton** / CUTLASS / ThunderKittens）核心原则是**最大化减少 HBM 数据搬运**——将“读 HBM $\to$ 算 A $\to$ 写 HBM $\to$ 读 HBM $\to$ 算 B $\to$ 写 HBM”融合为“读 HBM $\to$ 算 A 和 B $\to$ 写 HBM”。关键技术包括算子融合、分块（Tiling，如 FlashAttention）、规避 Warp 分化、合并访存（memory coalescing）、消除 Shared Memory Bank 冲突、提高占用率（occupancy）及异步块传输（bulk-async memory transfers）。
- **分布式并行（Parallelism）**：面对 1024 张 GPU 集群，跨卡通信比单卡 HBM 更慢，仍遵循“最小化数据移动”原则，借助集合通信原语（gather、reduce、all-reduce）切分参数、激活、梯度与优化器状态，组合数据并行（DP）、张量并行（TP）、流水线并行（PP）、序列并行（SP）与专家并行（EP）。
- **推理（Inference）**：推理不仅是产品部署的核心，也是强化学习采样、测试时计算（test-time compute）与评测的基础。推理分为两个截然不同的阶段：**Prefill（预填充，算力受限，类比训练前向）**与 **Decode（逐词解码，访存受限）**。

![推理阶段的 Prefill（算力受限）与 Decode（访存受限）双阶段结构](/assets/images/prefill-decode.png)

加速 Decode 的三大路径：更轻量的模型（剪枝、量化、蒸馏）、**投机采样（Speculative Decoding，用小草稿模型生成多个候选词再由大模型并行验证，数学上保证严格无损解码）**、系统级优化（融合算子、Continuous Batching）。

- **Assignment 2（Systems）**：[GitHub](https://github.com/stanford-cs336/assignment2-systems) / [PDF](https://github.com/stanford-cs336/assignment2-systems/blob/spring2025/cs336_spring2025_assignment2_systems.pdf)——用 Triton 实现融合 RMSNorm（及 FlashAttention-2）核函数、实现分布式数据并行训练与优化器状态切分，并完成基准剖析。推荐参考书：[How to Scale Your Model](https://jax-ml.github.io/scaling-book/)。

---

### 模块三：缩放定律（Scaling Laws · Assignment 3）

设定：假设你有 $10^{25}\text{ FLOPs}$ 算力预算，如何确定最优超参数？全尺度试错成本不可接受。核心观念转变是构建**缩放配方（Scaling Recipe：$\text{FLOPs} \to \text{Hyperparameters}$）**：
1. 在较小尺度（如最高 $10^{24}\text{ FLOPs}$）运行实验并拟合损失曲线，借助 $\mu\text{P}$ 实现超参数跨尺度迁移（[Yang et al., 2022](https://arxiv.org/abs/2203.03466)）。
2. 将拟合出的缩放定律外推至目标规模（如 $10^{25}\text{ FLOPs}$），**预测性（Predictability）与最优性同等重要**。

给定算力预算 $C = 6 N D$，应在参数量 $N$ 与训练量 $D$ 之间如何分配？经典计算最优缩放定律（[Kaplan et al., 2020](https://arxiv.org/pdf/2001.08361.pdf)、[Chinchilla, 2022](https://arxiv.org/pdf/2203.15556.pdf)）通过多组小算力预算下的 **IsoFLOP 曲线**定位最优 $N$ 并外推，得出近似最优配比 **$D \approx 20 N$**（例如 70B 模型对应约 1.4T tokens）；但在真实部署中若计入推理成本，通常会倾向于训练更小、训练更充分（overtrained）的模型。

![Chinchilla 论文中的 IsoFLOP 等算力曲线与参数-数据最优分配外推](/assets/images/chinchilla-isoflop.png)

课堂展示了 [Marin 团队的实时外推预测案例](https://x.com/percyliang/status/2034367256277533100)：在训练启动前预先登记（preregister）缩放预测损失并检验实际训练曲线的吻合度。

![Marin 模型在预训练前根据缩放定律拟合出的损失预测外推图](https://pbs.twimg.com/media/HDuErvvbsAAQ5Yt?format=jpg&name=4096x4096)

- **Assignment 3（Scaling Laws）**：[GitHub](https://github.com/stanford-cs336/assignment3-scaling) / [PDF](https://github.com/stanford-cs336/assignment3-scaling/blob/master/cs336_spring2025_assignment3_scaling.pdf)——在固定 FLOPs 预算下调用课程训练 API 采样小规模实验点，拟合缩放定律并提交外推超参数与损失预测。

---

### 模块四：数据工程与评测（Data · Assignment 4）

我们希望模型具备多语言、对话还是智能体编程能力？这完全取决于数据工程与评测体系：
- **评测（Evaluation）**：分为**内部评测**（指导研发迭代，要求跨尺度平滑且看重相对排序）与**外部评测**（衡量真实场景的绝对质量，看重生态效度）。代表性评测包括私有未污染文档上的困惑度（Perplexity）以及高阶基准 **GPQA、HLE、SWE-Bench、Terminal-Bench**。
- **数据获取（Data Curation）**：数据不会从天上掉下来，主要来自互联网网页抓取、书籍、arXiv 论文与 GitHub 代码等（如图示 The Pile 的 22 个子集构成）。同时涉及版权合理使用争议（[arXiv:2303.15715](https://arxiv.org/pdf/2303.15715.pdf)）与商业数据授权（如 Google 采购 Reddit 数据，[Reuters 报道](https://www.reuters.com/technology/reddit-ai-content-licensing-deal-with-google-sources-say-2024-02-22/)），且原始数据多为 HTML/PDF/目录结构，必须经过复杂解析。

![EleutherAI The Pile 预训练语料库的各数据源占比结构图](https://ar5iv.labs.arxiv.org/html/2101.00027/assets/pile_chart2.png)

- **数据处理流水线（Data Processing）**：
  - **格式转换（Transformation）**：从 HTML/PDF 中提取干净正文。
  - **质量与安全过滤（Filtering）**：利用分类器保留高质量语料并剔除有害内容。
  - **去重（Deduplication）**：借助 Bloom Filter 或 MinHash 节省算力并防止死记硬背。
  - **数据配比（Data Mixing）**：确定各类数据源的上下采样权重（[RegMix, 2025](https://arxiv.org/abs/2407.01492)、[OLMix, 2026](https://arxiv.org/abs/2602.12237)）。
  - **改写与合成数据（Rewriting / Synthetic Data）**：利用语言模型改写增强真实数据以贴近下游任务分布（[WRAP, 2024](https://arxiv.org/abs/2401.16380)）。
  - **三阶段数据划分**：**预训练数据**（海量多样）、**中训练（Mid-training）数据**（高质量与长上下文）、**后训练（Post-training）数据**（对话与带工具调用的智能体轨迹）。
- **Assignment 4（Data）**：[GitHub](https://github.com/stanford-cs336/assignment4-data) / [PDF](https://github.com/stanford-cs336/assignment4-data/blob/spring2025/cs336_spring2025_assignment4_data.pdf)——解析 Common Crawl HTML、训练质量/有害性过滤分类器、实现 MinHash 去重并在固定 token 预算下最小化困惑度。

---

### 模块五：对齐与强化学习（Alignment · Assignment 5）

完成全监督下一词预测（full supervision）训练后，可利用**弱监督（weak supervision）**进一步提升模型——核心适用场景是“**评判一个回答的好坏比直接生成它更容易**”。

基本流程模板：1. 由模型采样生成多个响应；2. 使用人类标注、形式化验证器（verifier）或裁判模型（LM judge）打分；3. 更新模型参数以提升高分响应的概率。核心算法包括：
- **PPO**（Proximal Policy Optimization，[Schulman et al., 2017](https://arxiv.org/pdf/1707.06347.pdf)、[InstructGPT, 2022](https://arxiv.org/pdf/2203.02155.pdf)）
- **DPO**（Direct Preference Optimization，直接基于偏好对优化，形式更简洁，[Rafailov et al., 2023](https://arxiv.org/pdf/2305.18290.pdf)）
- **GRPO**（Group Relative Policy Optimization，移除独立的 Value Critic 模型，[DeepSeekMath, 2024](https://arxiv.org/pdf/2402.03300.pdf)）

核心工程挑战在于：强化学习算法高度不稳定且难以调参；大规模训练需要全新基础设施（异步推理 Rollout 采样），必须在系统吞吐效率与策略在轨性（on-policyness）之间持续权衡。

- **Assignment 5（Alignment）**：[GitHub](https://github.com/stanford-cs336/assignment5-alignment) / [PDF](https://github.com/stanford-cs336/assignment5-alignment/blob/spring2025/cs336_spring2025_assignment5_alignment.pdf)——实现 DPO 与 GRPO 对齐算法。

---

## 第一单元核心技术：文本分词（Tokenization）

本单元灵感源自 Andrej Karpathy 的经典分词讲座（[YouTube 视频](https://www.youtube.com/watch?v=zduSFxRajkE)）。

### 1. 分词器的抽象接口

原始文本在计算机中通常表示为 Unicode 字符串，例如：

```python
string = "Hello, 🌍! 你好!"
```

语言模型则在整数索引序列（tokens，如 `[15496, 11, 995, 0]`）上定义概率分布。因此我们需要双向映射接口：编码（`encode`: 字符串 $\to$ 整数列表）与解码（`decode`: 整数列表 $\to$ 字符串）。`lecture_01.py` 定义了如下抽象基类：

```python
class Tokenizer(ABC):
    """Abstract interface for a tokenizer."""
    def encode(self, string: str) -> list[int]:
        raise NotImplementedError

    def decode(self, indices: list[int]) -> str:
        raise NotImplementedError
```

### 2. 现代分词器行为观察与压缩率指标

可以通过交互式可视化工具 [Tiktokenizer](https://tiktokenizer.vercel.app/?encoder=gpt2) 直观观察主流分词器（如 GPT-2 的 `r50k_base`、GPT-4 的 `cl100k_base` 与 GPT-4o / GPT-5 的 `o200k_base`）的切分现象，尤其在英文、多语言文本（中文/Emoji）与代码缩进上的显著差异：
1. **词首空格与词绑定在一起**：例如 `" world"` 作为一个独立 token，而非单独切出空格再切 `"world"`。
2. **同一单词在句首与句中编码不同**：例如 `"hello hello"` 中的第一个 `"hello"` 与第二个 `" hello"` 对应不同的 token ID。
3. **数字按每几位一组切分**：例如长整数常被拆分为 1～3 位数字片段。

下面使用 OpenAI 的 `tiktoken` 库加载 `o200k_base` 词表（讲义中称为 GPT-5 / GPT-4o 词表，共约 20 万词元），验证编解码的无损往返（round-trip）特性，并计算**压缩率（Compression Ratio）**：

```python
def get_compression_ratio(string: str, indices: list[int]) -> float:
    """Given `string` that has been tokenized into `indices`, return the number of UTF-8 bytes per token."""
    num_bytes = len(bytes(string, encoding="utf-8"))
    num_tokens = len(indices)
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

运行测试与词表导出逻辑：

```python
tokenizer = get_gpt5_tokenizer()
string = "Hello, 🌍! 你好!"

indices = tokenizer.encode(string)
reconstructed_string = tokenizer.decode(indices)
assert string == reconstructed_string

compression_ratio = get_compression_ratio(string, indices)
vocabulary_size = tokenizer.n_vocab  # o200k_base 约 200,019
output_tokenizer(tokenizer, "var/gpt5_tokenizer_vocab.txt")
```

**工程权衡**：压缩率（每个 token 平均编码的 UTF-8 字节数）越高，序列长度越短——鉴于标准自注意力的计算复杂度为序列长度的平方 $O(N^2)$，高压缩率能极大节约训练与推理算力。虽然单靠不断增大**词表大小（vocabulary size）**可以提高压缩率，但过大的词表会导致词表参数量膨胀与罕见 token 参数更新稀疏（sparsity）。

### 3. 三种朴素分词方案及其固有缺陷

#### 方案 A：字符级分词（Character-based Tokenization）

Unicode 字符串是 Unicode 字符序列，每个字符可通过 Python 内置 `ord()` 转为码点整数，`chr()` 还原（例如 `ord("a") == 97`，`ord("🌍") == 127757`）：

```python
class CharacterTokenizer(Tokenizer):
    """Represent a string as a sequence of Unicode code points."""
    def encode(self, string: str) -> list[int]:
        return list(map(ord, string))

    def decode(self, indices: list[int]) -> str:
        return "".join(map(chr, indices))
```

- **致命缺陷（“两头不讨好”）**：
  1. **词表过于庞大**：Unicode 规范收录约 15 万个字符（`max(indices) + 1` 下界即高达十余万）。
  2. **极度稀疏与低压缩率**：大量生僻字符（如 `"🌍"`）出现频率极低导致词嵌入训练极不充分，同时英文文本依然是一个字母一个 token，压缩率低。

#### 方案 B：字节级分词（Byte-based Tokenization）

将 Unicode 字符串按 [UTF-8](https://en.wikipedia.org/wiki/UTF-8) 编码为范围在 `0..255` 的字节序列。例如单字节 ASCII 字符 `"a"` 编码为 `b"a"`（`[97]`），而多字节 Emoji `"🌍"` 编码为 `b"\xf0\x9f\x8c\x8d"`（4 个字节）：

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

- **优缺点分析**：
  - **优点**：词表极其紧凑固定，仅需 `vocabulary_size = 256`，彻底消除未登录词（OOV）。
  - **致命缺陷**：**压缩率恒等于 $1$**（`compression_ratio == 1`）。这意味着输入序列长度与字节数完全一致，相比 BPE 序列暴涨约 $4\times$，在 $O(N^2)$ 注意力机制与固定上下文窗口下会造成灾难性的算力浪费。

#### 方案 C：词级分词（Word-based Tokenization）

古典 NLP 的典型做法是按正则规则将文本切分为单词与标点：

```python
string = "I'll say supercalifragilisticexpialidocious!"
chunks = regex.findall(r"\w+|.", string)
# 词表大小 = 训练语料中出现过的不同 chunk 数量
```

- **优缺点分析**：
  - **优点**：每个 token 具有完整语义，压缩率较高。
  - **致命缺陷**：词表规模随语料无限膨胀且无法固定上限；海量低频词难以学得有效表征；训练集未见新词必须映射为 `<UNK>` 特殊符号，既破坏无损重构，又会扭曲困惑度（Perplexity）的公平比较。

---

### 4. 字节对编码（Byte-Pair Encoding, BPE）

#### 算法起源与核心直觉

BPE 最初由 Philip Gage 于 1994 年作为通用数据压缩算法提出（[原文链接](http://www.pennelynn.com/Documents/CUJ/HTML/94HTML/19940045.HTM)），后由 [Sennrich et al. (2016)](https://arxiv.org/abs/1508.07909) 引入神经机器翻译，并自 [GPT-2 (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) 起成为现代大语言模型的标准范式。

其核心思想是**在原始语料上数据驱动地“训练”分词器**：
- 高频共现的字节序列被不断合并为单个新 token；低频片段则自然退化为更细粒度的子词或单字节序列（彻底杜绝 `<UNK>`）。
- **算法草图**：以全部 256 个单字节作为初始词表，在语料中反复统计当前相邻 token 对的共现频次，将最高频的一对合并为一个新的 token ID 并更新序列，重复执行指定次数（`num_merges`）。

#### 完整基础实现（`lecture_01.py` 原版代码）

以下为讲义中给出并完整保留的 `merge`、`BPETokenizerParams`、`BPETokenizer`、`train_bpe` 与 `count_adjacent_pairs` 完整实现：

```python
from dataclasses import dataclass
from collections import defaultdict

def merge(indices: list[int], pair: tuple[int, int], new_index: int) -> list[int]:
    """Return `indices`, but with all instances of `pair` replaced with `new_index`."""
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

@dataclass(frozen=True)
class BPETokenizerParams:
    """All you need to specify a BPETokenizer."""
    vocab: dict[int, bytes]            # index -> bytes
    merges: dict[tuple[int, int], int] # index1,index2 -> new_index

class BPETokenizer(Tokenizer):
    """BPE tokenizer given a set of merges and a vocabulary."""
    def __init__(self, params: BPETokenizerParams):
        self.params = params

    def encode(self, string: str) -> list[int]:
        indices = list(map(int, string.encode("utf-8")))
        # Note: this is a very slow implementation
        for pair, new_index in self.params.merges.items():
            indices = merge(indices, pair, new_index)
        return indices

    def decode(self, indices: list[int]) -> str:
        bytes_list = list(map(self.params.vocab.get, indices))
        string = b"".join(bytes_list).decode("utf-8")
        return string

def count_adjacent_pairs(indices: list[int]) -> dict[tuple[int, int], int]:
    """Return a dictionary mapping each adjacent pair of tokens in `indices` to the number of times it occurs."""
    counts = defaultdict(int)
    for index1, index2 in zip(indices, indices[1:]):
        counts[(index1, index2)] += 1
    return counts

def train_bpe(string: str, num_merges: int) -> BPETokenizerParams:
    # Start with the list of bytes of `string`.
    indices = list(map(int, string.encode("utf-8")))
    merges: dict[tuple[int, int], int] = {}  # index1, index2 => merged index
    vocab: dict[int, bytes] = {x: bytes([x]) for x in range(256)}  # index -> bytes

    for i in range(num_merges):
        # Count the number of occurrences of each pair of tokens
        counts = count_adjacent_pairs(indices)

        # Find the most common pair
        pair = max(counts, key=counts.get)

        # Merge that pair
        new_index = 256 + i
        merges[pair] = new_index
        vocab[new_index] = vocab[pair[0]] + vocab[pair[1]]
        indices = merge(indices, pair, new_index)

    compression_ratio = get_compression_ratio(string, indices)

    return BPETokenizerParams(vocab=vocab, merges=merges)
```

训练与推理验证示例：

```python
string = "the cat in the hat"
params = train_bpe(string, num_merges=3)

tokenizer = BPETokenizer(params)
test_string = "the quick brown fox"
indices = tokenizer.encode(test_string)
reconstructed_string = tokenizer.decode(indices)
assert test_string == reconstructed_string
```

#### 迈向工业级实现：Assignment 1 的四项关键改进

上述教学原型虽完整展示了 BPE 的数学逻辑，但在大规模语料上存在功能与性能瓶颈。在 **Assignment 1** 中，你需要进一步实现以下四项工程改进：
1. **高效 `encode()`**：当前实现线性遍历词表中所有 `merges` 规则；工业级实现应只扫描当前序列中实际存在且优先级最高（合并序号最小）的相邻 token 对。
2. **特殊词元（Special Tokens）识别与保留**：精确切分并保留如 `<|endoftext|>` 等控制符，避免其内部字节被常规 BPE 拆碎或合并。
3. **正则预分词（Pre-tokenization）**：先用 GPT-2 正则表达式将文本切分为独立片段，禁止跨边界（如词尾字母与标点符号之间）发生合并，避免生成 `"dog."`、`"dog!"` 等冗余碎片。典型 GPT-2 预分词正则模式为：

```python
GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

4. **极致训练性能优化**：通过多进程并行预分词统计词频字典，并在训练循环中使用增量计数更新与优先队列/索引结构替代每轮全语料线性重扫。

### 5. 本单元总结与下一讲预告

- **总结**：分词器建立文本字符串与整数 token 序列的双向映射；字符级、纯字节级与词级方案各自存在词表爆炸、序列过长或 OOV 缺陷；BPE 是当前兼顾开放字符集覆盖与高压缩率的有效数据驱动启发式算法。虽然端到端字节模型是长期方向，但任何替代方案都必须满足两点：1) 让模型在抽象片段（文本、视频、DNA 等）上运行；2) 片段粒度必须是**可变且自适应的（variable）**，以便向信息量更密集的部分分配更多计算容量。
- **下讲预告**：**Lecture 2 — 资源核算（Resource Accounting）与 PyTorch 基础原语**。
