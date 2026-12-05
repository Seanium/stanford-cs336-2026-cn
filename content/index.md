---
title: Stanford CS336 (Spring 2026)：从零构建大语言模型
---

> 本站为斯坦福大学 **CS336: Language Modeling from Scratch (Spring 2026)** 课程的中文深度整理版，完整覆盖 Percy Liang 与 Tatsunori Hashimoto 主讲的 17 讲核心讲义（含可执行 Python/PyTorch/Triton 讲义与幻灯片）、2 场前沿客座讲座、5 大从零实现工程作业（A1–A5）以及 2026 年春季最新技术演进。
>
> **双版本阅读指引**：当前页面为**完整讲义版**，忠实保留上游全部代码范式、硬件参数表格、算法推导与实验结论；如需通过结构化卡片、分步公式推导与交互模拟器学习，可随时通过顶部导航切换至 [**交互精学版**](./guide/)。

![Stanford CS336 Spring 2026 教学团队：授课教师 Percy Liang、Tatsunori Hashimoto 与三位课程助教 Herman Brunborg、Marcel Rød、Steven Cao](/assets/images/course-staff.png)

---

## 一、课程哲学：为什么必须“从零手写”大语言模型？

CS336 借鉴了经典操作系统课程（如从零构建完整 OS 内核）的教学理念：**Understanding via Building（通过亲手构建实现彻底理解）**。与大多数以调用高层框架或微调预训练检查点为主的 AI 课程不同，CS336 不允许依赖 Hugging Face `transformers.Trainer` 等高层封装，仅向学生提供极简的单元测试与适配器接口（Adapter Interfaces），要求从底层字节流与原始张量出发，独立实现分词器、Transformer 架构、优化器、Triton GPU 核函数、分布式并行训练、数据清洗管线以及强化学习后训练全链路。

### 1.1 抽象泄漏与研究脱节

过去十年间，研究者与语言模型底层技术栈之间的距离不断拉大：

- **2016 年**：研究者自行编写模型架构代码并从头训练。
- **2018 年**：研究者下载预训练检查点（如 BERT），在下游任务上进行微调（Fine-tuning）。
- **今天（2026 年）**：多数工作停留在通过 API 提示（Prompting）或编排黑盒智能体（GPT / Claude / Gemini）。

抽象层级的提升确实提高了应用开发效率，但与编程语言或操作系统不同，当前大语言模型的抽象存在严重的**抽象泄漏（Leaky Abstractions）**——词表切分边界会影响算术与代码能力，显存带宽瓶颈决定了推理延迟下限，数据配比与去重策略直接左右模型涌现能力。要推进底层基础研究，必须具备拆解整个技术栈并重新组装的能力。

### 1.2 前沿模型工业化下的“可迁移知识”

前沿大语言模型已高度工业化：2023 年 GPT-4 训练成本据估算达 1 亿美元，2025 年 xAI 构建了 23 万卡集群用于训练 Grok，且闭源模型的技术报告（如 GPT-4）不再公开架构、硬件与训练细节。学术界无法在课堂中直接复现千亿参数训练，而小模型（$<1\text{B}$）的行为在诸多维度上与前沿大模型并不等价：

1. **算力分布随规模漂移**：不同参数规模下，Attention 与 MLP 消耗的 FLOPs 占比显著变化（随隐层维度 $d_{\text{model}}$ 增大，MLP 的二次项 $O(d_{\text{model}}^2)$ 相比短序列 Attention 占主导；而在百万级长上下文下 Attention 再次成为瓶颈）。
2. **规模驱动的能力涌现（Emergence）**：部分多步推理与指令遵循能力仅在跨越特定计算量阈值后显现。

![不同参数规模与序列长度下 Attention 与 MLP 的 FLOPs 占比变化：小模型上的性能剖析不能直接等同于千亿参数前沿模型](/assets/images/roller-flops.png)

因此，CS336 明确区分了三类知识，并将教学重心放在**跨规模可迁移**的前两类：

| 知识类型 | 核心内涵 | 是否可迁移至前沿规模 | 课程覆盖方式 |
| :--- | :--- | :--- | :--- |
| **Mechanics（机制）** | 组件的数学定义与系统实现原理（Transformer 结构、FlashAttention 分块、ZeRO/TP/PP 通信原语、GRPO 策略梯度） | **完全可迁移** | 讲义推导 + 从零代码实现（A1–A5） |
| **Mindset（工程思维）** | 围绕硬件算力/带宽/通信榨干每一分效率，严谨对待 Scaling Laws 与系统瓶颈剖析 | **完全可迁移** | 资源核算、Nsight Profiling、榜单优化 |
| **Intuitions（经验直觉）** | 具体的数据配比、激活函数、超参数选择（如 Noam Shazeer 提出 SwiGLU 时直言有效原因尚无完备理论） | **仅部分可迁移** | 结合最新开源报告与消融实验剖析 |

### 1.3 重读“苦涩的教训”：核心目标函数

Rich Sutton 的 *The Bitter Lesson* 常被误读为“只需堆叠规模，算法无关紧要”。CS336 给出了准确诠释：**能够随规模扩展的算法（Algorithms that scale）才是决定性因素**。核心恒等式如下：

$$\text{Accuracy} = \text{Efficiency} \times \text{Resources}$$

在资源（算力 FLOPs、显存容量、HBM/NVLink 带宽与高质量语料）受限的现实条件下，规模越大，单位效率提升带来的绝对收益越惊人（例如 2012–2019 年间 ImageNet 训练取得了约 $44\times$ 的算法效率提升）。整门课程的五个单元都围绕同一个问题展开——**给定固定算力与数据预算，如何构建最强模型（最大化效率）**：

- **分词（Tokenization）**：直接处理原始字节虽优雅，但在现有 Transformer 架构下序列过长导致计算低效；BPE 将约 $1000\text{ bytes}$ 压缩至 $\sim 250\text{ tokens}$ 并实现自适应算力分配。
- **架构演进**：GQA、MLA、滑动窗口注意力与稀疏 MoE 的核心动机是降低 KV Cache 显存占用与单 Token 激活 FLOPs。
- **系统优化**：算子融合（Operator Fusion）、分块计算（Tiling）与多维并行全部服从同一第一性原理——**最小化数据搬运（Minimize Data Movement）**。
- **缩放定律（Scaling Laws）**：通过在小规模预算上拟合缩放配方（Scaling Recipe），避免在百亿/千亿全量规模上盲目调参。
- **数据工程**：通过过滤、去重与配比优化，避免将宝贵算力浪费在低质、重复或有害语料上。

---

## 二、2026 春季版（Spring 2026）核心升级亮点

2026 年春季是 CS336 的第 3 次开课（继 Spring 2024 与 Spring 2025 之后）。本学期保持“从零构建”的核心基因，同时围绕 **2025–2026 年开源与前沿大模型的最新演进** 做了系统性更新：

1. **全面拥抱 NVIDIA Blackwell（DGX B200 / `sm100`）硬件栈与 Modal 算力赞助**
   - 课程硬件对比基准从 A100/H100 正式升级至 **B200**：单卡 **148 个 SM**、**192 GB HBM3e** 显存、**8 TB/s** 显存带宽、**2.25 PFLOP/s**（BF16 稠密算力）、NVLink 5.0 双向 **1.8 TB/s**，并引入片上 **Tensor Memory（TMEM）** 与机架级 **GB200/GB300 NVL72**（72 卡统一 NVLink 域）。
   - 课程由 [Modal](https://modal.com/) 赞助计算资源，Assignment 1 榜单竞赛直接采用 **单张 B200 训练 45 分钟最小化 OpenWebText 困惑度** 的硬核评测标准。
2. **2025–2026 现代架构与开源权重全景：DeepSeek-V3/V4 注意力与稀疏 MoE**
   - 深入覆盖 **DeepSeek-V3 / V4**（Multi-head Latent Attention 及其百万 Token 上下文高效注意力机制、无辅助损失负载均衡 MoE、Multi-Token Prediction）、混合线性注意力/状态空间模型（Mamba-2/3、Gated DeltaNet）以及 Muon / SOAP 等新一代优化器。
   - 课程案例库更新至 2026 最新开源生态：DeepSeek-V3/R1/V3.2/V4、Qwen 2.5/3、Kimi K1.5/K2.5、GLM-4.5/5、MiniMax M2.5、Xiaomi MiMo-v2，以及全开源模型（权重+代码+数据）OLMo 2/3、Nemotron 3 与斯坦福自研的 **Marin（8B/32B）**。
3. **从对话模型迈向自主智能体：RLVR 推理强化学习（L16 & A5）**
   - 语言模型的交互范式已从 2018 年微调（BERT）、2020 年提示（GPT-3）、2022 年对话（ChatGPT）演进至 **2026 年自主智能体（Agents）**。
   - 第 16 讲专门剖析 **RLVR（Reinforcement Learning with Verifiable Rewards）** 与 **GRPO（Group Relative Policy Optimization）**，详解无 Critic 价值网络的优势估计、异步推理采样（Async Rollouts）以及系统吞吐与在策略性（On-policyness）之间的核心权衡；Assignment 5 要求从零实现数学推理 SFT + GRPO 强化学习训练，并保留 DPO 安全对齐作为可选扩展（Optional Part 2）。
4. **新一代高难评测基准与交互式推理：ARC-AGI-3、Terminal-Bench 与 SWE-rebench（L12）**
   - 评测章节大幅更新，涵盖 **ARC-AGI-3（2026 年 3 月发布的交互式环境基准）**、Humanity's Last Exam（HLE）、GPQA、SWE-bench / SWE-rebench、Terminal-Bench、Cybench 网络安全代理评测以及 GDPval，并系统讨论测试集污染检验（Exchangeability Test）与能力-成本前沿（Artificial Analysis / OpenRouter）。
5. **新增多模态基础模型专讲（L17，Percy Liang）**
   - 系统串联视觉编码（CLIP / SigLIP）、动态分辨率视觉-语言接入（LLaVA-OneVision AnyRes、Qwen-VL / Qwen2-VL M-RoPE / Qwen3-VL）以及统一离散词表的原生多模态模型（Chameleon），直指任意模态输入输出的 Omni Model。
6. **两场重磅前沿客座讲座（L18–L19）**
   - **Lecture 18：Daniel Selsam**（数学推理、形式化验证与基础模型前沿）
   - **Lecture 19：Dan Fu**（高效 GPU 核函数、长序列架构与系统优化，ThunderKittens / FlashFFTConv 核心作者）
7. **面向智能体时代的教学 AI 规范（`AGENTS.md`）**
   - 课程坦诚指出当代 Coding Agents 足以直接写完所有作业，但直接代写将彻底失去学习价值；因此强烈建议关闭 IDE 的 AI 自动补全（Cursor Tab / Copilot），并要求学生在使用 LLM 辅导时加载课程指定的教学型 `AGENTS.md` 提示词。

![原始 Transformer 架构（Vaswani et al., 2017）：从这一基线出发，CS336 逐步演进至 Pre-Norm、RMSNorm、SwiGLU、RoPE、GQA/MLA 与稀疏 MoE](/assets/images/transformer-architecture.png)

---

## 三、五大课程单元主线（The 5-Unit Arc）

整门课程由 5 个层层递进的工程单元组成，每个单元对应 1 项核心编程作业（共 5 项作业，涵盖全部 11 个本站知识模块）：

1. **Unit 1 · 基础与现代架构（Basics）→ [Part 1](basics-tokenization-accounting/) & [Part 2](architectures-moe/) · Assignment 1**
   - 从零实现字节级 BPE 分词器、完整 Transformer 架构（Pre-Norm RMSNorm、RoPE、SwiGLU、因果多头注意力）、交叉熵损失、余弦/WSD 学习率调度与 AdamW 优化器。
   - 掌握 `einops` 张量操作与第一性原理资源核算（FLOPs、显存账本、算术强度、FP32/FP16/BF16/FP8 精度格式），并延展至 GQA/MLA、线性注意力/SSM 与稀疏 MoE 路由。
2. **Unit 2 · 系统优化、并行与推理（Systems）→ [Part 3](gpus-kernels-triton/)、[Part 4](parallelism/) & [Part 6](inference/) · Assignment 2**
   - 深入 GPU（A100/H100/B200）与 Google TPU 硬件微架构、Roofline 屋顶线模型与 Nsight Systems 性能剖析；使用 **Triton** 手写融合核函数（Fused RMSNorm / Softmax / FlashAttention-2）。
   - 掌握集合通信原语（AllReduce / ReduceScatter / AllGather）与多维并行策略（DDP、ZeRO-1/2/3 / FSDP、张量并行 TP、流水线并行 PP、序列/上下文并行 SP/CP 与专家并行 EP）。
   - 剖析 LLM 推理系统的 Prefill（计算受限）与 Decode（访存受限）双阶段瓶颈，覆盖 KV Cache 压缩、PagedAttention、量化（AWQ/FP8）、投机采样（Speculative Decoding）与 Continuous Batching。
3. **Unit 3 · 缩放定律与超参迁移（Scaling Laws）→ [Part 5](scaling-laws/) · Assignment 3**
   - 将建模视角从“单点超参调优”升级为“缩放配方（Scaling Recipe: $\text{FLOPs} \to \text{Hyperparameters}$）”，推导 Kaplan 与 Chinchilla IsoFLOP 最优参数/数据配比（$D \approx 20N$），分析考虑推理成本后的过训练（Over-training）权衡，掌握 $\mu$P（Maximal Update Parametrization）实现跨宽度超参零样本迁移，并结合 Marin 开源训练中的预注册损失预测案例。
4. **Unit 4 · 模型评测与预训练数据工程（Evaluation & Data）→ [Part 7](evaluation/) & [Part 8](data-engineering/) · Assignment 4**
   - 先建立评测体系（内部开发平滑指标 vs. 外部生态效度指标；困惑度、知识考试、人类偏好竞技场、代理编程、纯推理与安全评测；数据污染统计学检验），再反推预训练、中训练（Mid-training）与后训练所需的数据形态。
   - 从原始 Common Crawl WARC/WET 网页出发，全流程实现 HTML 文本抽取、语言识别、PII 脱敏、质量与毒性分类器过滤（FastText / DCLM）、精确与近似去重（Bloom Filter / MinHash + LSH）、数据混合配比优化（RegMix / OLMix）与合成数据生成（OpenThoughts / SWE-smith）。
5. **Unit 5 · 后训练对齐、推理 RLVR 与多模态（Alignment, RLVR & Multimodality）→ [Part 9](post-training-rlvr/) & [Part 10](multimodality/) · Assignment 5**
   - 当全监督预训练（Next-Token Prediction）达到瓶颈后，借助弱监督信号（人类偏好、可验证程序/数学校验器、LM Judge）实现能力跃升：覆盖 SFT、奖励模型、PPO、DPO 与无价值网络 GRPO。
   - 将纯文本 Transformer 拓展至图像、视频与统一多模态理解与生成（CLIP/SigLIP、LLaVA-OneVision、Qwen2/3-VL、Chameleon）。

![多 GPU 节点硬件互联拓扑概览：从片上 SRAM 到 HBM，再跨 NVLink/NVSwitch 节点内互联与 InfiniBand 节点间网络，带宽逐级下降，一切系统优化的核心都是最小化慢速层级的数据搬运](/assets/images/gpu-node-overview.png)

---

## 四、Spring 2026 完整 19 讲日程与模块索引

下表严格对应 Stanford CS336 Spring 2026 官方日程（每周一、周三 15:00–16:20，Skilling Auditorium），将全部 **19 讲（L1–L19）** 与 **5 大作业（A1–A5）** 精确映射至本站的 11 个专题模块：

| 讲次 | 日期 (2026) | 课程主题与主讲人 | 上游材料类型 | 作业发布与截止 | 本站对应专题模块 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **L1** | Mon Mar 30 | Overview, tokenization [Percy] | `lecture_01.py`（可执行讲义） | **A1 发布** ([Basics](assignments/#assignment-1)) | [Part 1 · 分词与资源核算](basics-tokenization-accounting/) |
| **L2** | Wed Apr 1 | PyTorch (`einops`), resource accounting (FLOPs, memory, arithmetic intensity) [Percy] | `lecture_02.py`（可执行讲义） | — | [Part 1 · 分词与资源核算](basics-tokenization-accounting/) |
| **L3** | Mon Apr 6 | Architectures, hyperparameters [Tatsu] | `lecture_03.pdf`（幻灯片） | — | [Part 2 · 现代架构与 MoE](architectures-moe/) |
| **L4** | Wed Apr 8 | Attention alternatives and mixture of experts [Tatsu] | `lecture_04.pdf`（幻灯片） | — | [Part 2 · 现代架构与 MoE](architectures-moe/) |
| **L5** | Mon Apr 13 | GPUs, TPUs [Tatsu] | `lecture_05.pdf`（幻灯片） | — | [Part 3 · GPU/TPU 与 Triton](gpus-kernels-triton/) |
| **L6** | Wed Apr 15 | Kernels, Triton [Percy] | `lecture_06.py`（可执行讲义） | **A1 截止** / **A2 发布** ([Systems](assignments/#assignment-2)) | [Part 3 · GPU/TPU 与 Triton](gpus-kernels-triton/) |
| **L7** | Mon Apr 20 | Parallelism (collectives, DDP, ZeRO/FSDP) [Percy] | `lecture_07.py`（可执行讲义） | — | [Part 4 · 分布式并行训练](parallelism/) |
| **L8** | Wed Apr 22 | Parallelism (TP, PP, 3D/ND scaling) [Tatsu] | `lecture_08.pdf`（幻灯片） | — | [Part 4 · 分布式并行训练](parallelism/) |
| **L9** | Mon Apr 27 | Scaling laws (Chinchilla, IsoFLOP) [Tatsu] | `lecture_09.pdf`（幻灯片） | — | [Part 5 · Scaling Laws](scaling-laws/) |
| **L10** | Wed Apr 29 | Inference (KV cache, quantization, speculative decoding, batching) [Percy] | `lecture_10.py`（可执行讲义） | **A2 截止** / **A3 发布** ([Scaling](assignments/#assignment-3)) | [Part 6 · LLM 推理系统](inference/) |
| **L11** | Mon May 4 | Scaling laws ($\mu$P, hyperparameter transfer, practice) [Tatsu] | `lecture_11.pdf`（幻灯片） | — | [Part 5 · Scaling Laws](scaling-laws/) |
| **L12** | Wed May 6 | Evaluation (perplexity, benchmarks, ARC-AGI-3, agents, contamination) [Percy] | `lecture_12.py`（可执行讲义） | **A3 截止** / **A4 发布** ([Data](assignments/#assignment-4)) | [Part 7 · 模型评估体系](evaluation/) |
| **L13** | Mon May 11 | Data: sources and datasets [Percy] | `lecture_13.py`（可执行讲义） | — | [Part 8 · 预训练数据工程](data-engineering/) |
| **L14** | Wed May 13 | Data: filtering, deduplication, mixing, synthetic data [Percy] | `lecture_14.py`（可执行讲义） | — | [Part 8 · 预训练数据工程](data-engineering/) |
| **L15** | Mon May 18 | Mid/post-training (SFT, RLHF, DPO) [Tatsu] | `lecture_15.pdf`（幻灯片） | — | [Part 9 · 后训练与 RLVR](post-training-rlvr/) |
| **L16** | Wed May 20 | Post-training: RLVR & Reasoning RL (GRPO) [Tatsu] | `lecture_16.pdf`（幻灯片） | **A4 截止** / **A5 发布** ([Alignment](assignments/#assignment-5)) | [Part 9 · 后训练与 RLVR](post-training-rlvr/) |
| — | *Mon May 25* | *No class (Memorial Day)* | — | — | — |
| **L17** | Wed May 27 | Alignment & Multimodality (CLIP, LLaVA, Qwen-VL, Chameleon) [Percy] | `lecture_17.py`（可执行讲义） | — | [Part 10 · 多模态基础模型](multimodality/) |
| **L18** | Mon Jun 1 | **Guest Lecture: Daniel Selsam**（数学推理与前沿研究） | 课堂特邀讲座（无公开讲义） | — | 延伸参考：[Part 9 · 后训练与 RLVR](post-training-rlvr/) |
| **L19** | Wed Jun 3 | **Guest Lecture: Dan Fu**（高效 GPU 核函数与系统前沿） | 课堂特邀讲座（无公开讲义） | **A5 截止** ([Alignment](assignments/#assignment-5)) | 延伸参考：[Part 3 · GPU/TPU 与 Triton](gpus-kernels-triton/) / [Part 11 · 五大作业](assignments/) |

> **说明**：可执行讲义（`lecture_XX.py`）由 Percy Liang 开发的 `edtrace` 框架驱动，本质是可直接执行的 Python 程序，支持单步检查变量与张量状态；非可执行讲义（`lecture_XX.pdf`）为 Tatsunori Hashimoto 的深度幻灯片。本站将两者统一重构为结构化中文技术文档与可运行代码范式。

---

## 五、五大工程作业（A1–A5）与自修算力指南

CS336 是一门 5 学分、极高强度的工程课程。官方课程评估曾引述一位 Spring 2024 学生的反馈：*“仅第一份作业的工作量，就约等于 CS224N 全部 5 份作业加上期末项目之和。”* 全部 5 份作业详解与实现要点见 [Part 11 · Spring 2026 五大课程作业全解（A1–A5）](assignments/)：

| 作业编号 | 主题仓库 | 核心从零实现任务 | 评测与榜单目标 |
| :--- | :--- | :--- | :--- |
| **Assignment 1** | `assignment1-basics` | Byte-level BPE 分词器、完整 Transformer（RMSNorm/RoPE/SwiGLU）、交叉熵损失、AdamW、训练循环与资源核算 | 在 TinyStories 与 OpenWebText 训练模型；**榜单：单卡 B200 45 分钟最小化 OpenWebText Perplexity** |
| **Assignment 2** | `assignment2-systems` | Nsight/PyTorch 端到端 Profiling、**Triton 手写 FlashAttention-2**（及融合算子）、分布式数据并行（DDP）与优化器状态切分（ZeRO-1） | 算子吞吐与显存占用基准测试；多卡通信与计算重叠 |
| **Assignment 3** | `assignment3-scaling` | 分析 Transformer 各组件作用；在固定 FLOPs 预算内查询训练 API 采集损失数据点，拟合缩放定律并外推目标规模最优超参 | **榜单：在目标计算预算下最小化外推模型验证损失** |
| **Assignment 4** | `assignment4-data` | 从原始 Common Crawl 抽取正文、语言过滤、PII 脱敏、训练质量与毒性分类器、实现精确去重与 MinHash + LSH 近似去重 | **榜单：在固定 Token 训练预算下最小化下游验证集困惑度** |
| **Assignment 5** | `assignment5-alignment` | 数学推理 SFT、可验证奖励评测框架、从零实现 **GRPO** 强化学习训练管线；**Optional Part 2**：安全对齐与 **DPO** 实现 | 提升数学推理基准准确率与对齐安全性 |

### 5.1 先修要求与工作流建议

- **先修基础**：熟练掌握 Python 与软件工程实践；熟悉 PyTorch 与计算机存储层次（寄存器 / SRAM / HBM / 主存 / 网络）；具备微积分、线性代数、概率统计与深度学习基础（相当于斯坦福 CS224N / CS229）。
- **推荐开发流**：官方强烈建议先在**本地 CPU 环境下通过全部单元测试验证数值正确性**，确认无误后再部署至云端 GPU 集群执行 A1/A4/A5 训练任务或 A2 GPU 基准剖析，既提升调试效率又大幅节省算力开支。

### 5.2 自修单卡 NVIDIA B200 云算力参考（2026 年 3 月 28 日公开报价）

对于校外自学者，课程官网汇总了主流云服务商的单张 NVIDIA B200 按需公开报价与特性：

| 云服务商 | 单卡 B200 公开价格 | 备注与特点 |
| :--- | :--- | :--- |
| **RunPod** | **\$4.99 / 小时** | 按需弹性实例，入门单价最低 |
| **Nebius** | **\$5.50 / 小时** | 支持抢占式实例（Preemptible **\$3.05 / 小时**） |
| **Modal**（课程赞助商） | **\$6.25 / 小时** | 每月提供 **\$30 免费额度**，纯按实际计算秒数计费（无空闲浪费），本地开发与云端大算力无缝切换 |
| **Lambda Labs** | **\$6.69 / 小时** | 标准云端 GPU 集群 |
| **Together** | **\$7.49 / 小时** | 8 卡起租，长期包时可享更低折扣 |

---

## 六、关键硬件规格与核心参考常量

课程代码库（`facts.py`、`lecture_02.py`、`lecture_06.py`、`lecture_07.py`）贯穿使用的三代主流训练 GPU 关键硬件规格如下，建议在进入后续章节前建立数量级直觉：

| 硬件规格 | NVIDIA A100 (80GB) | NVIDIA H100 (SXM5) | NVIDIA B200 (Blackwell) |
| :--- | :--- | :--- | :--- |
| **SM（流多处理器）数量** | 108 | 132 | **148** |
| **单 SM 寄存器容量** | 256 KB | 256 KB | 256 KB |
| **单 SM L1 Cache + Shared Memory** | 192 KB | 256 KB | 256 KB（另含片上 TMEM） |
| **L2 Cache 容量** | 40 MB | 50 MB | **96–126 MB** |
| **HBM 显存容量** | 80 GB | 80 GB | **192 GB** |
| **HBM 显存带宽** | 2.0 TB/s | **3.35 TB/s** | **8.0 TB/s** |
| **BF16 稠密峰值算力（无稀疏）** | 312 TFLOP/s | **989.5 TFLOP/s** (`1979e12 / 2`) | **2,250 TFLOP/s** (2.25 PFLOP/s) |
| **算术强度拐点（Ridge Point, BF16）** | $\sim 156\text{ FLOP/B}$ | $\sim 295\text{ FLOP/B}$ | $\sim 281\text{ FLOP/B}$ |
| **节点内卡间互联（NVLink）** | 600 GB/s | 900 GB/s | **1.8 TB/s** (NVLink 5.0) |

> **下一步学习路径**：点击下方章节导航进入 [Part 1 · L1–L2：课程全景、BPE 分词与 PyTorch 资源核算](basics-tokenization-accounting/)，从字节级 BPE 算法与第一性原理 FLOPs/显存账本正式开始构建你的第一个大语言模型。
