**Stanford CS336: Language Modeling from Scratch**（从零构建大语言模型）是斯坦福大学面向高年级本科生与研究生开设的 5 学分核心系统工程课程。2026 年春季学期（Spring 2026）为该课程的第 3 次正式开课（前两届分别为 Spring 2024 与 Spring 2025）。本课程几乎不提供现成脚手架代码，要求从原始字节流与基础张量出发，独立实现分词器、现代 Transformer 架构、GPU 融合核函数、多机多卡分布式并行、缩放定律拟合、网页语料清洗去重以及强化学习对齐的完整技术栈。本站完整收录课程全部 **17 讲核心讲义**（`lecture_01`–`lecture_17`）、**2 场特邀嘉宾报告**日程以及 **5 大官方工程作业**（`A1`–`A5`）的逐讲精译与代码规范解析。

![Stanford CS336 Spring 2026 教学团队：Percy Liang、Tatsunori Hashimoto 与助教成员](/assets/images/course-staff.png)

## 一、课程基本信息、教学团队与先修门槛

| 项目 | 课程信息（Spring 2026） |
| :--- | :--- |
| **课程名称** | CS336: Language Modeling from Scratch（Stanford / Spring 2026） |
| **主讲教师** | [Percy Liang](https://cs.stanford.edu/~pliang/)（Gates 366，答疑：周五 11:00–12:00）、[Tatsunori Hashimoto](https://thashim.github.io/)（Gates 364，答疑：周二 11:00–12:00） |
| **助教团队** | [Herman Brunborg](https://brunborg.com)（Gates 392）、[Marcel Rød](https://marcel.roed.me)（Gates 498 / 415）、[Steven Cao](https://stevenxcao.github.io/)（Gates 200） |
| **上课时间与地点** | 周一 / 周三 3:00–4:20 pm · [Skilling Auditorium](https://campus-map.stanford.edu/?srch=Skilling+Auditorium) |
| **学分与工作量** | **5 学分**（重度实现导向；往届学生评价称单次 Assignment 1 的代码量与工作量即相当于 CS 224N 全部 5 次作业加上期末项目之和） |
| **课程视频与官方站** | [Spring 2026 YouTube 播放列表](https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) · [Spring 2025 YouTube 播放列表](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_) · [课程官网](https://stanford-cs336.github.io/) · [Spring 2025](https://stanford-cs336.github.io/spring2025/) · [Spring 2024](https://stanford-cs336.github.io/spring2024/) |
| **录播与自学渠道** | 全部讲义与作业公开托管于 GitHub，课堂通过 [CGOE](https://cgoe.stanford.edu/) 录制，校外自学者可按周同步跟进 |
| **算力赞助** | [Modal](https://modal.com/)（为选课学生提供云端 GPU 集群算力，向所有用户提供每月 \$30 免费额度） |
| **联系渠道** | 课程公开答疑统一在课程 Slack 进行；个人与行政事务联系 `cs336-spr2526-staff@lists.stanford.edu` |

> **Spring 2024 课程评估原话摘录**：
> *"The entire assignment was approximately the same amount of work as all 5 assignments from CS 224n plus the final project. And that's just the first homework assignment."*

### 先修要求与选课定位

CS336 借鉴经典操作系统课程“从零手写一个操作系统”的教学设计，只提供单元测试（Unit Tests）与适配器接口（Adapter Interfaces），要求学生独立写通每一个模块。修读或自学前应具备以下背景：

- **Python 与软件工程能力**：全部作业基于 Python 与 PyTorch 完成，工程代码体量远高于常规 AI 课程，要求具备清晰的模块化设计、断言测试与调试能力。
- **深度学习与系统基础**：熟练使用 PyTorch，理解计算机存储层次（Memory Hierarchy）等底层系统概念。
- **多元微积分与线性代数**（如 MATH 51、CME 100）：熟练推导高维张量与矩阵运算及其反向传播梯度形状。
- **概率论与统计基础**（如 CS 109）：掌握高斯分布、期望、方差与最大似然估计（Maximum Likelihood Estimation, MLE）。
- **机器学习基础**（如 CS221 / CS229 / CS230 / CS124 / CS224N）：理解反向传播、梯度优化与泛化分析。

课程在第一讲明确划定了适合与不适合选修的边界：

- **适合选修的情形**：对语言模型底层运转机制有强烈的刨根问底需求；希望系统锤炼“研究工程师（Research Engineer）”的底层编码与性能调优能力。
- **不建议选修的情形**：本学期需要集中精力推进独立科研项目（建议先与导师确认时间预算）；仅希望泛泛了解多模态或检索增强生成（RAG）等前沿热点（更适合选修研讨课）；仅追求在特定垂直业务场景取得最佳应用指标（直接提示或微调现有模型更高效）。

---

## 二、课程核心哲学：在构建中理解与苦涩教训

### 1. 抽象层上移与“有漏洞的抽象”

过去十年中，人工智能与自然语言处理研究者的日常工作界面持续上移：

- **2016 年**：研究者从零编写并训练自己的神经网络模型。
- **2018 年**：研究者下载预训练模型（如 BERT）并在下游任务上进行微调。
- **2026 年**：大量研究者仅通过提示词（Prompt）或构建智能体脚手架来调用闭源 API（如 GPT、Claude、Gemini）。

抽象层级的提高显著加快了应用开发速度，但大语言模型与成熟的编程语言或操作系统截然不同——**这一领域的抽象存在严重漏洞（Leaky Abstractions）**。大量基础研究问题必须“撕开整个技术栈（tear up the stack）”才能推进，包括显存带宽瓶颈、算子融合、数值稳定性、数据配比与跨尺度损失预测。**唯有通过亲手构建（Understanding via Building），才能建立推进基础研究所必需的完整技术掌控力。**

### 2. 前沿模型的工业化壁垒与可迁移知识边界

工业界前沿模型（Frontier Models）的训练成本与保密程度带来了严峻的教学现实：

- **2023 年**：GPT-4 据报道训练成本高达约 \$100M（1 亿美元），其技术报告对架构细节、参数规模、硬件算力与数据配方均未公开。
- **2025 年**：xAI 为训练 Grok 构建了规模达 23 万张 GPU（230K GPUs）的超大规模算力集群。

在课堂预算下，我们只能训练规模远小于前沿模型的语言模型（如参数量 $< 1\text{B}$）。小模型上的现象并不能直接外推至超大模型：一方面，随参数规模增长，**注意力机制（Attention）与前馈网络（MLP）在总浮点运算量（FLOPs）中的占比会发生剧烈漂移**；另一方面，许多复杂推理能力只在算力跨过临界阈值后才会出现“涌现（Emergence）”现象。

![随模型规模变化，Attention 与 MLP 在总 FLOPs 中所占比例的演进趋势](/assets/images/roller-flops.png)

因此，CS336 将构建语言模型所需的知识明确划分为三类，并界定其跨尺度可迁移性：

1. **Mechanics（底层机制，可迁移）**：系统如何精确运转——例如 Transformer 的前反向张量流、BPE 合并算法、Triton 分块调度、FlashAttention 在线 Softmax 以及多维并行通信原语。
2. **Mindset（工程心智，可迁移）**：压榨硬件最后一点利用率、正视内存墙（Memory Wall）、依靠受控实验与缩放定律（Scaling Laws）驱动工程决策的严谨习惯。
3. **Intuitions（经验直觉，仅部分可迁移）**：哪些架构超参或数据混合配方能获得更低困惑度。许多有效设计尚无完备理论证明（例如 Noam Shazeer 在提出 SwiGLU 的论文中自嘲其有效性源于“神圣恩赐 / divine benevolence”），且小尺度下的调优直觉未必在万亿参数规模下成立。

### 3. 苦涩教训的精确公式

对 Rich Sutton《苦涩的教训（The Bitter Lesson）》最常见的误读是“只要堆算力规模就足够了，算法并不重要”。CS336 给出的精确工程诠释正好相反：**真正决定胜负的是“能够随规模持续扩展的算法（algorithms that scale）”**。其核心恒等式为：

$$\text{accuracy} = \text{efficiency} \times \text{resources}$$

**规模越大，效率（Efficiency）反而越关键**——在十万卡集群上浪费 50% 的算力或在低质量语料上空转，意味着数千万美元的直接损失。实证研究（Hernandez & Brown, 2020）表明，2012 至 2019 年间 ImageNet 上的算法效率提升了 $44\times$。贯穿 CS336 全部 17 讲与 5 次作业的唯一主线问题是：**在给定的计算（Compute）与数据（Data）预算约束下，如何最大化效率以训练出最优模型？**

当今的语言模型训练总体上处于**算力受限**（Compute-constrained）阶段，因此几乎所有核心设计都服务于“压榨硬件效率”：

- **系统层**：显式围绕最小化数据搬运与最大化吞吐量设计。
- **分词层**：直接处理原始字节流虽在概念上极其优雅，但在当前 Transformer 架构下序列过长、算力开销过高，因而必须采用 BPE 等压缩编码。
- **架构层**：分组查询注意力（GQA）、多头潜在注意力（MLA）、滑动窗口注意力与稀疏专家混合（MoE）等演进，核心动机均在于削减显存占用或计算量。
- **数据层**：通过高质量过滤与去重，避免将昂贵算力浪费在垃圾、重复或无关文本上。
- **缩放层**：利用小规模实验与缩放定律完成超参数搜索与损失预测，避免在全量规模上盲目试错。

而当高质量公开语料逐步耗尽时，整个领域正加速迈向**数据受限**（Data-constrained）的新阶段。

---

## 三、Spring 2026 范式演进、五大技术单元与架构全景

### Spring 2026 核心前沿升级

2026 年春季版延续“从零手写”的硬核传统，同时围绕 2025–2026 年大模型技术栈的结构性变化，确立了“聚焦高单位时间价值核心概念、避免见树不见林”的迭代方向，并大幅拓展现代语言模型核心组件：

- **语言模型角色的四年跃迁**：2018 年 BERT（微调对象）→ 2020 年 GPT-3（提示对象）→ 2022 年 ChatGPT（对话对象）→ **2026 年 Agents**（自主规划、执行多步工具调用与终端操作的智能体）。底层原语（注意力、核函数、优化器）保持一致，但系统指标发生了显著变化——更长上下文与更严苛的推理吞吐/延迟要求成为头等约束。
- **开源前沿模型谱系全面纳入教学**：围绕 DeepSeek-V2 / V3 / V3.2 / R1、Qwen-2.5 / Qwen-3、Kimi-1.5 / Kimi-K2.5、GLM-4.5 / GLM-5、MiniMax-M2.5、Xiaomi MiMo-V2 等开放权重模型，以及 AI2 OLMo / OLMo-2 / OLMo-3、NVIDIA Nemotron / Nemotron-3 与斯坦福 Marin 8B / 32B 等全开源项目，系统剖析工业界最新配方。
- **架构与优化器前沿**：覆盖 **MLA**（Multi-Head Latent Attention，多头潜在注意力）、**DSA**（DeepSeek 稀疏注意力）、**无辅助损失（Aux-free）MoE 负载均衡**、**MTP**（Multi-Token Prediction，多 Token 预测）、线性注意力与状态空间模型（**Mamba-2 / Gated DeltaNet / Mamba-3**），以及 **Muon / SOAP** 新型优化器与 **WSD**（Warmup-Stable-Decay）学习率调度。
- **硬件基线切换至 Blackwell 世代**：计算核算、Nsight 性能剖析与排行榜全面升级至 **NVIDIA B200**（192 GB HBM3e、8 TB/s 显存带宽、2.25 PFLOP/s BF16 稠密峰值），分布式集群拓扑深入剖析 **DGX B200** 与 **GB200 / GB300 NVL72** 机柜互联架构。
- **评测、强化学习与多模态扩展**：评测体系引入 **GPQA**、**HLE**（Humanity's Last Exam）、**SWE-rebench / SWE-bench**、**Terminal-Bench 2.0**、**CyBench**、**ARC-AGI-3** 及基于可交换性（Exchangeability）的数据污染统计检验；后训练深入拆解 **RLVR**（可验证奖励强化学习）与 **GRPO**（组相对策略优化）异步 Rollout 引擎；第 17 讲系统覆盖 **CLIP / SigLIP**、**LLaVA / AnyRes**、**Qwen-VL M-RoPE** 与 **Chameleon** 原生多模态统一建模。

### 五大技术单元全景

`lecture_01.py` 中的 `course_syllabus()` 将整门课程精确组织为五个紧密咬合的工程单元，对应全部 5 次作业：

1. **Basics（基础构件：分词、架构与训练，对应 L01–L04 与 Assignment 1）**
   - **分词（Tokenization）**：将原始字节流映射为整数 Token 序列（典型压缩比约 1000 Bytes → ~250 Tokens），在缩短上下文长度的同时为高信息密度片段分配更多建模容量；同时讨论 ByT5、MegaByte、BLT、T-FREE、H-Net 等无分词器（Tokenizer-free）字节级前沿探索。
   - **架构（Architecture）**：从原始 Transformer（2017）出发，系统拆解激活函数（ReLU → SwiGLU）、位置编码（Sinusoidal → RoPE）、归一化（LayerNorm / RMSNorm / QK-Norm、Pre-Norm vs Post-Norm）、注意力变体（Full / Sparse / Local / GQA / MLA）、循环/线性状态空间模型（Mamba / Gated DeltaNet）以及稠密 MLP 到稀疏 MoE 的结构演化。
   - **训练（Training）**：涵盖损失函数（标准交叉熵与 MTP）、优化器（AdamW / SOAP / Muon）、初始化缩放（Xavier / $\mu$P）、学习率调度（Cosine / WSD）、正则化、临界批量大小（Critical Batch Size）与 MoE 负载均衡。全部建模决策始终围绕三元权衡展开：**表达能力（Expressivity）**、**训练稳定性（Stability）**与**硬件效率（Efficiency）**。

![Transformer 经典与现代演化架构总览](/assets/images/transformer-architecture.png)

2. **Systems（底层系统：核函数、分布式并行与推理，对应 L05–L08、L10 与 Assignment 2）**
   - **核函数（Kernels）**：核心原则是“重新组织计算以最小化 HBM 数据搬运”。对比朴素实现（读 HBM → 算 A → 写 HBM → 读 HBM → 算 B → 写 HBM）与融合实现（读 HBM → 算 A 与 B → 写 HBM），掌握算子融合、分块（Tiling，如 FlashAttention）、Warp 分化、合并访存、Bank 冲突、占用率与异步块搬运（TMA），并使用 CUDA / **Triton** / CUTLASS / ThunderKittens 编写高性能核函数。
   - **并行化（Parallelism）**：面向千卡级集群（如 1024 GPUs），沿用“最小化跨设备数据搬运”原则，利用 AllReduce / ReduceScatter / AllGather 等集合通信原语，在数据并行（DP / ZeRO）、张量并行（TP）、流水线并行（PP）、序列/上下文并行（SP / CP）与专家并行（EP）五个正交维度上切分参数、激活、梯度与优化器状态。
   - **推理（Inference）**：服务于线上部署、强化学习 Rollout、测试时计算（Test-time Compute）与评测。严格区分算力受限的 **Prefill** 阶段与访存受限的逐 Token **Decode** 阶段，系统梳理剪枝、量化、蒸馏、**投机采样（Speculative Decoding，保持精确分布一致）**、融合核函数与连续批处理（Continuous Batching）。

![现代数据中心 8 卡 GPU 节点内部互联（NVLink / NVSwitch）与跨节点拓扑总览](/assets/images/gpu-node-overview.png)

3. **Scaling Laws（缩放定律与超参迁移，对应 L09、L11 与 Assignment 3）**
   - 核心观念转变：不再针对单一模型尺寸孤立调参，而是设计一条从算力预算映射到超参数的**缩放配方（Scaling Recipe：FLOPs $\to$ Hyperparameters）**。在小尺度上运行受控实验（如 $\le 10^{24}$ FLOPs），拟合缩放定律以预测目标大尺度（如 $10^{25}$ FLOPs）下的损失下界。
   - 通过 **$\mu$P（Maximal Update Parameterization）** 实现超参数跨宽度零样本迁移——**可预测性（Predictability）与最优性同等重要**。
   - 给定总算力预算 $C = 6ND$，通过 IsoFLOP 曲线求解模型参数 $N$ 与训练 Token 数 $D$ 的计算最优分配（Chinchilla 经验法则 $D \approx 20N$，如 70B 参数模型对应约 1.4T Tokens），并结合推理成本权衡分析“推理感知过训练（Inference-aware Over-training）”。

4. **Data & Evaluation（能力评测与大规模数据工程，对应 L12–L14 与 Assignment 4）**
   - **评测（Evaluation）**：区分指导模型迭代的**内部评测**（关注跨尺度平滑性与相对排序，如私有文档上的无污染困惑度）与度量真实应用价值的**外部评测**（关注生态效度，如 GPQA、HLE、SWE-Bench、Terminal-Bench）。
   - **数据采集与处理**：原始语料并非天然纯文本，而是网页 HTML、PDF 与代码目录；需经过版权合理使用/商业许可考量、正文抽取、基于分类器的质量与有害内容过滤、Bloom Filter 与 MinHash LSH 去重、多源数据配比（RegMix / OLMo-Mix）与合成重写（WRAP）。按训练阶段划分为大规模多样化的 **Pretraining 数据**、高质量长上下文 **Mid-training 数据**以及对话与工具调用轨迹的 **Post-training 数据**。

5. **Alignment & RL（后训练对齐与推理强化学习，对应 L15–L16 与 Assignment 5）**
   - 预训练依赖全监督的“预测下一个 Token”目标；进入后训练阶段后，当“评判好坏比直接生成更容易”时，模型可借助**弱监督**（Weak Supervision）持续跃升：生成候选回复 → 由人类标注、规则验证器（Verifier）或模型裁判打分 → 更新策略以偏好高分回复。
   - 系统掌握 **PPO**（近端策略优化）、**DPO**（直接偏好优化，适配离线偏好对）与 **GRPO**（组相对策略优化，省去独立价值函数 Critic 网络）。直面强化学习算法不稳定、调参困难以及大规模异步 Rollout 基础设施中“系统吞吐效率 vs 同策略程度（On-policyness）”的持续权衡。

---

## 四、硬件算力基准、Roofline 账本与云端算力参考

### 核心定量核算公式与上游基准常量

在 L02、L05、L06、L09、L10 中，所有性能分析与资源估算均围绕以下三组基础公式展开：

1. **稠密 Transformer 训练总浮点运算量**：单个 Token 通过线性层前向消耗约 $2N$ FLOPs，反向计算激活梯度与权重梯度各消耗 $2N$ FLOPs，训练 $D$ 个 Token 的总计算量约为：

$$C \approx 6 N D$$

2. **混合精度 AdamW 静态显存账本**：BF16 权重（$2N$ 字节）+ BF16 梯度（$2N$ 字节）+ FP32 主权重副本（$4N$ 字节）+ FP32 优化器一阶矩与二阶矩（$4N + 4N = 8N$ 字节），合计：

$$M_{\text{static}} = 16 N\text{ Bytes}$$

3. **算术强度（Arithmetic Intensity, AI）与 Roofline 拐点（Ridge Point）**：算子仅在 $\text{AI} > \text{Ridge Point}$ 时受限于 Tensor Core 算力（Compute-bound），否则受限于 HBM 显存带宽（Memory-bound）：

$$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes}_{\text{HBM}}}, \qquad \text{Ridge Point} = \frac{P_{\text{peak}}}{B_{\text{HBM}}}$$

上游讲义仓库 `facts.py` 与 `lecture_01.py` 中直接定义了课程计算脚本所采用的硬件与算力常量：

```python
# upstream/lectures/facts.py
h100_flop_per_sec = 1979e12 / 2  # Half without sparsity
h100_bytes_per_sec = 3.35e12
```

```python
# upstream/lectures/lecture_01.py (line 325)
total_flops = 6 * 70e9 * 1e12  # Training 70B parameters on 1T tokens = 4.2e23 FLOPs @inspect total_flops
```

### NVIDIA 三代主力数据中心 GPU 规格与 Roofline 拐点

下表汇总课程讲义（`lecture_01.py`、`lecture_02.py`、`lecture_05.pdf`、`lecture_07.py`）反复引用的三代单卡规格（BF16 / FP16 均为非稀疏稠密 Tensor Core 峰值）：

| 硬件型号 | 架构代际 | FP32 峰值 | BF16 / FP16 稠密峰值 ($P_{\text{peak}}$) | 2:4 稀疏峰值 | HBM 容量与带宽 ($B_{\text{HBM}}$) | Roofline 拐点 ($P_{\text{peak}} / B_{\text{HBM}}$) | 关键互联与硬件特征 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA A100 (SXM4)** | Ampere | 19.5 TFLOP/s | **312 TFLOP/s** | 624 TFLOP/s | 80 GB · ~2.0 TB/s | $\approx 156\text{ FLOPs/Byte}$ | 108 个 SM，支持 TF32 / BF16 Tensor Core |
| **NVIDIA H100 (SXM5)** | Hopper | 67.5 TFLOP/s | **989.5 TFLOP/s** | 1,979 TFLOP/s | 80 GB HBM3 · **3.35 TB/s** | $\approx 295\text{ FLOPs/Byte}$ | 原生支持 FP8（E4M3 / E5M2）与 TMA 异步张量搬运 |
| **NVIDIA B200** | Blackwell | 75.0 TFLOP/s | **2,250 TFLOP/s (2.25 PFLOP/s)** | 4,500 TFLOP/s | 192 GB HBM3e · **8.0 TB/s** | $\approx 281\text{ FLOPs/Byte}$ | NVLink 5.0 达 **1.8 TB/s**；GB200 / GB300 NVL72 支持 72 卡单域全互联 |

### 2026 春季云端 B200 单卡公开参考价与系统参考书

官方于 2026 年 3 月 28 日统计了主流云厂商单卡 B200 按小时公开定价，供校外自学者规划算力预算（强烈建议先在本地 CPU 跑通全部单元测试，再租用云端 GPU 执行训练与 Nsight 剖析）：

| 云算力平台 | 单卡 B200 参考价格 | 备注 |
| :--- | :--- | :--- |
| **[Modal](https://modal.com/pricing)**（课程赞助商） | **\$6.25 / 小时** | 每月提供 \$30 免费额度；按实际执行秒数计费，无闲置开机损耗 |
| **[RunPod](https://www.runpod.io/pricing)** | **\$4.99 / 小时** | 按需容器实例 |
| **[Nebius](https://nebius.com/prices)** | **\$5.50 / 小时** | 抢占式实例（Preemptible）低至 **\$3.05 / 小时** |
| **[Lambda Labs](https://lambda.ai/pricing)** | **\$6.69 / 小时** | 按需云端实例 |
| **[Together](https://www.together.ai/pricing#gpu-clusters)** | **\$7.49 / 小时** | 起租规模为 8 卡集群，长期承诺可享更低折扣 |

> **官方推荐系统参考书**：Google 团队编写的 [How to Scale Your Model](https://jax-ml.github.io/scaling-book/)。虽然该书以 TPU 为主要硬件视角，但其关于 Roofline 分析、计算与通信重叠以及分布式并行切分的第一性原理与 GPU 集群高度一致。

---

## 五、可执行讲义系统（`edtrace`）与本地/云端复现环境

CS336 官方讲义仓库（`stanford-cs336/lectures`）采用双轨形式组织课程内容：

- **可执行讲义（Executable Lectures）**：命名为 `lecture_XX.py`（Percy Liang 主讲的 L01、L02、L06、L07、L10、L12、L13、L14、L17）。每一份讲义本质上是一段真实可运行的 Python 程序，通过 `@inspect` 注解在执行过程中实时捕获中间张量、性能数据与层次结构。
- **非可执行讲义（Non-executable Lectures）**：命名为 `lecture_XX.pdf`（Tatsunori Hashimoto 主讲的 L03、L04、L05、L08、L09、L11、L15、L16）。

### `edtrace` 编译与前端 Trace Viewer 架构

上游仓库根目录的 `index.html` 是 `edtrace` 前端（Vite 构建）的入口页面，内置 MathJax v3（SVG 渲染器）与编译后的前端资产，用于加载 `var/traces/lecture_XX.json` 交互轨迹：

```html
<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <link rel="icon" type="image/svg+xml" href="/vite.svg" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Trace Viewer</title>
    <script>
      MathJax = {
        tex: {
          inlineMath: [['$', '$'], ['\\(', '\\)']],
          displayMath: [['$$', '$$'], ['\\[', '\\]']]
        },
        svg: {
          fontCache: 'global'
        }
      };
    </script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
    <script type="module" crossorigin src="/lectures/assets/index-C7Yyog8u.js"></script>
    <link rel="stylesheet" crossorigin href="/lectures/assets/index-CJlPj8BE.css">
  </head>
  <body>
    <div id="root"></div>
  </body>
</html>
```

在本地编译、预览与部署可执行讲义的标准命令（摘自上游 `lectures/README.md`）：

```bash
# 1. 同步 Python 环境并克隆 edtrace
uv sync
git clone https://github.com/percyliang/edtrace

# 2. 编译单讲脚本（生成 var/traces/lecture_01.json 并缓存图像）
python execute.py -m lecture_01

# 3. 启动本地开发服务器并在 http://localhost:5173?trace=var/traces/sample.json 查看
npm run --prefix=edtrace/frontend dev

# 4. 构建静态资源并推送至课程主站
npm run --prefix=edtrace/frontend build
git add assets
git ci -am "<some message>"
git push
```

### 云端 Modal 执行配置与硬件工具函数

对于需要多张 B200 运行 GPU 核函数与分布式通信的讲义（如 `lecture_06`、`lecture_07`），上游仓库提供了 `modal_execute.py`，使用 `nvidia/cuda:13.2.0-cudnn-devel-ubuntu24.04` 镜像并在 4 卡 B200（`gpu="B200:4"`）上执行 `edtrace.execute`，随后自动回收轨迹 JSON、PTX 汇编文件与性能剖析报告：

```python
# upstream/lectures/modal_execute.py 核心配置节选
image = (
    modal.Image.from_registry("nvidia/cuda:13.2.0-cudnn-devel-ubuntu24.04", add_python="3.11")
    .pip_install("torch", "numpy", "sympy", "einops", "requests", "beautifulsoup4")
    .add_local_dir("edtrace/backend", "/root/edtrace_backend", copy=True)
    .run_commands("pip install /root/edtrace_backend")
    .add_local_dir(".", "/root/lectures", ignore=_ignore)
)

@app.function(
    image=image,
    #gpu="H100",
    gpu="B200:4",
    timeout=600,
)
def execute(module: str) -> dict[str, str]:
    import subprocess
    os.chdir("/root/lectures")
    os.makedirs("var/traces", exist_ok=True)
    result = subprocess.run(
        ["python", "-m", "edtrace.execute", "-m", module],
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        print("STDERR:", result.stderr)
        raise RuntimeError(f"edtrace.execute failed with exit code {result.returncode}")
    files = {}
    for pattern in output_patterns(module):
        for path in glob.glob(pattern):
            files[path] = open(path).read()
    return files
```

运行方式：

```bash
modal run modal_execute.py
modal run modal_execute.py --module lecture_06
```

本地调试时的设备自适应与峰值显存统计辅助函数定义于 `gpu_util.py`：

```python
# upstream/lectures/gpu_util.py
import torch

def cuda_if_available(index: int = 0) -> torch.device:
    """Try to use the GPU if possible, otherwise, use CPU."""
    if torch.cuda.is_available():
        return torch.device(f"cuda:{index}")
    else:
        return torch.device("cpu")

def get_max_memory_usage(func):
    """Measure how much memmory calling `func` uses."""
    if not torch.cuda.is_available():
        return 0  # Can't measure it without GPUs!

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    func()
    return torch.cuda.max_memory_allocated()
```

---

## 六、课程政策、学术诚信与 `AGENTS.md` 教学规范

### 作业提交、迟交与复议政策

- **提交方式**：全学期共 **5 次大型工程作业**，统一通过 Gradescope 提交（截止前支持无限次重复提交，以最终版本为准；不接受邮件提交）。除代码外，部分作业包含**排行榜（Leaderboard）**，要求在固定训练算力或 Token 预算下最小化困惑度或验证集损失。
- **迟交额度（Late Days）**：每位学生全学期拥有总计 **6 天** 迟交额度（每使用 1 天延长 24 小时），**单次作业最多可使用 3 天**。
- **成绩复议（Regrade）**：成绩公布后 **3 天** 内可在 Gradescope 提交客观评分复议申请。

### 学术诚信与 `AGENTS.md` 规范

1. **合作与独立实现边界**：允许组建学习小组探讨高层次算法思路与实验设计（提交时必须在作业开头注明所有讨论成员姓名），但每一行代码必须由本人独立理解与实现。**严禁**查阅互联网上的第三方参考实现——课程讲义、作业规范与单元测试完全自包含。
2. **AI 编程助手约束（`AGENTS.md`）**：鉴于当前编程智能体已具备直接解出全部作业的能力，CS336 Spring 2026 在官方作业仓库中内置了强制性的 **`AGENTS.md`** 规范，明确将 AI 定位为**教学助教而非解题代写器（Primary Role: Teaching Assistant, Not Solution Generator）**，并强烈建议关闭 IDE 中的代码自动补全（如 Copilot / Cursor Tab）。

| 维度 | `AGENTS.md` 官方明确规则 |
| :--- | :--- |
| **允许 AI 执行的操作（SHOULD Do）** | 解释令学生困惑的底层概念并引导自主推导；指引查阅课程讲义（`cs336.stanford.edu`）、作业手册、官方文档与性能剖析工具；审阅学生已编写的代码并从高层次提示边界条件、不变量与改进方向；通过苏格拉底式提问协助排查 Bug；解释 Python / PyTorch / CUDA / Triton / 分布式训练的报错信息；建议构造最小玩具样例、张量形状断言与 Profiler 检查实验 |
| **严禁 AI 执行的操作（SHOULD NOT Do）** | **严禁编写任何 Python 代码或伪代码**；严禁给出作业题解或直接解题思路；严禁补全仓库中的 `TODO` 区域；严禁直接编辑学生仓库代码或运行 bash 命令代做；严禁将学生代码大幅重构为成品实现；严禁代写分词器、Transformer 模块、优化器、训练循环、Triton 核函数、分布式训练逻辑、缩放定律管线、数据清洗去重或 RL 对齐等任何核心作业组件；严禁将学生引导至第三方参考实现 |

---

## 七、Spring 2026 完整课程表（19 讲）与 5 大作业总索引

下表汇总 Stanford CS336 Spring 2026 全部 19 次课程日程（含 17 讲核心理论与工程课、1 次假期停课与 2 场特邀嘉宾报告）及 5 次官方作业的发布与截止时间。点击站内链接可直达对应章节的**完整讲义版**正文：

| 讲次 | 日期 | 课程主题与主讲人 | 站内完整讲义与原版源码 | 作业节点与站内精解链接 |
| :--- | :--- | :--- | :--- | :--- |
| **L01** | 3 月 30 日（周一） | 课程动机、LLM 生态全景与字节级 BPE 分词 `[Percy]` | [L01 课程动机与 BPE 分词](lec01-overview-tokenization/)（`lecture_01.py`） | **[Assignment 1 发布](asst1-basics/)**：Basics（BPE、Transformer 与 B200 榜单） |
| **L02** | 4 月 1 日（周三） | PyTorch 基础原语（`einops`）与硬件资源核算 `[Percy]` | [L02 PyTorch 与资源核算](lec02-pytorch-accounting/)（`lecture_02.py`） | — |
| **L03** | 4 月 6 日（周一） | Transformer 核心架构设计与超参数经验规律 `[Tatsu]` | [L03 Transformer 现代架构](lec03-architectures/)（`lecture_03.pdf`） | — |
| **L04** | 4 月 8 日（周三） | 注意力机制变体、状态空间模型与稀疏 MoE `[Tatsu]` | [L04 注意力变体与 MoE](lec04-attention-moe/)（`lecture_04.pdf`） | — |
| **L05** | 4 月 13 日（周一） | GPU 与 TPU 硬件微架构、Roofline 与存储层次 `[Tatsu]` | [L05 GPU 与 TPU 微架构](lec05-gpus-tpus/)（`lecture_05.pdf`） | — |
| **L06** | 4 月 15 日（周三） | GPU 性能剖析（Nsight）与 Triton 融合核函数实战 `[Percy]` | [L06 Profiling 与 Triton 核](lec06-kernels-triton/)（`lecture_06.py`） | **Assignment 1 截止** · **[Assignment 2 发布](asst2-systems/)**：Systems（FA-2 与分布式训练） |
| **L07** | 4 月 20 日（周一） | 多机多卡集合通信与数据并行训练（DDP / ZeRO / FSDP） `[Percy]` | [L07 集合通信与 DDP/ZeRO](lec07-parallelism-collectives/)（`lecture_07.py`） | — |
| **L08** | 4 月 22 日（周三） | 张量并行、流水线并行（1F1B）与 3D/ND 集群扩展 `[Tatsu]` | [L08 张量/流水线 3D 并行](lec08-parallelism-3d/)（`lecture_08.pdf`） | — |
| **L09** | 4 月 27 日（周一） | Scaling Laws 基础、Kaplan vs Chinchilla 与 IsoFLOP 建模 `[Tatsu]` | [L09 Scaling Laws 与 IsoFLOP](lec09-scaling-laws-isoflop/)（`lecture_09.pdf`） | — |
| **L10** | 4 月 29 日（周三） | 大语言模型推理系统、KV Cache 与解码加速 `[Percy]` | [L10 LLM 推理系统](lec10-inference/)（`lecture_10.py`） | **Assignment 2 截止** · **[Assignment 3 发布](asst3-scaling/)**：Scaling（Chinchilla 缩放定律拟合） |
| **L11** | 5 月 4 日（周一） | $\mu$P 最大更新参数化、超参数跨尺度迁移与缩放实战 `[Tatsu]` | [L11 $\mu$P 迁移与缩放工程实践](lec11-scaling-laws-mup/)（`lecture_11.pdf`） | — |
| **L12** | 5 月 6 日（周三） | 大语言模型评测体系、基准前沿与数据污染检验 `[Percy]` | [L12 大模型评估体系](lec12-evaluation/)（`lecture_12.py`） | **Assignment 3 截止** · **[Assignment 4 发布](asst4-data/)**：Data（WARC 清洗与 MinHash 去重） |
| **L13** | 5 月 11 日（周一） | 预训练数据生态演进与多领域数据集构建 `[Percy]` | [L13 预训练数据来源](lec13-data-sources/)（`lecture_13.py`） | — |
| **L14** | 5 月 13 日（周三） | 预训练数据清洗过滤、MinHash 去重、配比与合成数据 `[Percy]` | [L14 数据清洗、去重与合成](lec14-data-processing/)（`lecture_14.py`） | — |
| **L15** | 5 月 18 日（周一） | Mid-training、监督微调（SFT）与偏好对齐（RLHF / DPO） `[Tatsu]` | [L15 中训练、SFT 与 RLHF/DPO](lec15-post-training-sft-rlhf/)（`lecture_15.pdf`） | — |
| **L16** | 5 月 20 日（周三） | 可验证奖励强化学习（RLVR）与 GRPO 系统工程 `[Tatsu]` | [L16 RLVR 推理强化学习 (GRPO)](lec16-rlvr-grpo/)（`lecture_16.pdf`） | **Assignment 4 截止** · **[Assignment 5 发布](asst5-alignment/)**：Alignment & RL（数学 GRPO + 可选安全 DPO） |
| — | 5 月 25 日（周一） | *阵亡将士纪念日停课（No class · Memorial Day）* | — | — |
| **L17** | 5 月 27 日（周三） | 多模态语言模型（CLIP、LLaVA、Qwen-VL 与 Chameleon） `[Percy]` | [L17 多模态基础模型](lec17-multimodality/)（`lecture_17.py`） | — |
| **L18** | 6 月 1 日（周一） | 特邀嘉宾讲座：`Daniel Selsam`（Guest Lecture） | 课堂现场特邀报告（无独立讲义文件） | — |
| **L19** | 6 月 3 日（周三） | 特邀嘉宾讲座：`Dan Fu`（Guest Lecture） | 课堂现场特邀报告（无独立讲义文件） | **Assignment 5 截止** |

### 五大官方工程作业速览与环境入口

全部 5 套作业统一使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 虚拟环境与依赖，核心验证流程均为填写 `tests/adapters.py` 并运行 `uv run pytest`，最终使用 `./test_and_make_submission.sh` 打包提交（除特定作业说明外）：

1. **[Assignment 1: Basics](asst1-basics/)**（47 页规范 · `cs336_basics` · [GitHub](https://github.com/stanford-cs336/assignment1-basics)）
   - **核心任务**：从零实现 Byte-level BPE 分词器、RoPE / RMSNorm / SwiGLU Transformer、数值稳定交叉熵损失、AdamW 优化器、学习率调度、梯度裁剪、Checkpoint 与完整训练循环；完成显存与 FLOPs 核算，在 TinyStories 与 OpenWebText 子集上训练并参与**单卡 B200 45 分钟 OpenWebText 困惑度榜单**。
   - **测试与数据获取**：运行 `uv run pytest` 验证适配器实现；数据直接下载自 Hugging Face（`roneneldan/TinyStories` 与 `stanford-cs336/owt-sample`）。

2. **[Assignment 2: Systems](asst2-systems/)**（48 页规范 · `cs336_systems` · [GitHub](https://github.com/stanford-cs336/assignment2-systems)）
   - **核心任务**：复用官方或自研 `cs336_basics` 模型，使用 NVTX 与 Nsight Systems 进行端到端 GPU 性能与显存剖析；使用 Triton 手写 **FlashAttention-2** 前向与反向分块核函数（以及融合算子实验）；从零实现基于集合通信的分布式数据并行（DDP，含梯度分桶与通信重叠）以及优化器状态切分（ZeRO-1）。
   - **环境与提交**：在 `cs336_systems` 中完成实现，执行 `uv run pytest` 与 `./test_and_make_submission.sh` 验证并生成提交归档包。

3. **[Assignment 3: Scaling](asst3-scaling/)**（8 页规范 · `cs336_scaling` · [GitHub](https://github.com/stanford-cs336/assignment3-scaling)）
   - **核心任务**：开展模型消融实验分析；在严格 FLOPs 预算下调用官方训练 API（`http://hyperturing.stanford.edu:8000`，学生通过 `export A3_API_KEY=<8-digit-id>` 鉴权，校外自学者可通过 `uv sync --extra server` 与 `uv run cs336_scaling/training/run.py` 本地复现）提交受控训练任务并采样 IsoFLOP 曲线；拟合 Chinchilla 缩放定律并外推预测目标大算力尺度下的最优超参数与验证集损失，参与缩放榜单角逐。

4. **[Assignment 4: Data](asst4-data/)**（16 页规范 · `cs336_data` · [GitHub](https://github.com/stanford-cs336/assignment4-data)）
   - **核心任务**：针对 Common Crawl 原始 WARC / WET 数据构建工业级预训练数据流水线——HTML 正文抽取、语言识别、个人隐私信息（PII）脱敏、启发式规则与 FastText 质量/NSFW/毒性分类过滤、精确行级去重以及 MinHash LSH 近似文档去重；将清洗后的数据用固定训练脚本（不得修改 `cs336_basics`）在 8 卡 B200 上训练（`uv run modal run scripts/train.py --train-bin /root/data/your_data.bin`）并冲刺固定 Token 预算下的困惑度榜单。

5. **[Assignment 5: Alignment and Reasoning RL](asst5-alignment/)**（39 页主规范 + 18 页 Safety 增补 · `cs336_alignment` · [GitHub](https://github.com/stanford-cs336/assignment5-alignment)）
   - **核心任务**：面向 MATH / GSM8K 数学推理任务，构建零样本评测器、监督微调（SFT）、专家迭代（Expert Iteration）与完整的 **GRPO**（Group Relative Policy Optimization）策略优化训练-推理闭环；可选增补部分（Safety & RLHF Supplement）进一步实现指令微调与基于人类偏好数据的 **DPO** 安全对齐。
   - **环境初始化**：因 `flash-attn` 构建依赖特性，需分两步同步依赖后运行单元测试：

```bash
uv sync --no-install-package flash-attn
uv sync
uv run pytest tests/test_grpo.py
```
