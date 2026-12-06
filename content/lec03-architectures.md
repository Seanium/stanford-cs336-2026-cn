本讲由 Tatsunori Hashimoto 主讲，聚焦现代大语言模型（LLM）在基础架构演进、经验超参数规律、大规模训练稳定性技巧以及注意力推理带宽优化四个核心维度上的工程共识与前沿分歧。

## 一、课程导入与现代架构全景

### Slide 01 · 课程标题

![Slide 01：课程标题](/assets/slides/lec03/slide-01.jpg)

**Lecture 3 — CS336（Tatsu H）**：关于语言模型架构与超参数那些你本不想知道的一切（Everything you didn't want to know about LM architecture and hyperparameters）。

### Slide 02 · 本讲大纲与目标

![Slide 02：本讲大纲与目标](/assets/slides/lec03/slide-02.jpg)

**大纲与目标**（Outline and goals）：
- 快速回顾现代 Transformer（即你在课程作业中实现的主流架构）。
- 大多数大语言模型在哪些设计选择上高度趋同？
- 架构与训练流程中有哪些常见变体？

**今日主题**：最好的学习方式是亲自动手实践（hands-on experience）；退而求其次的最好方式，是向他人的大规模实践经验学习。

### Slide 03 · 起点：原始 Transformer（2017）

![Slide 03：原始 Transformer 架构回顾](/assets/slides/lec03/slide-03.jpg)

**回顾**：标准原始 Transformer（Vaswani et al., 2017）的核心架构选择。左侧配图为经典 Encoder-Decoder 结构框图，包含输入嵌入、正弦位置编码、$N\times$ 堆叠的编码器（Multi-Head Attention + Add & Norm + Feed Forward + Add & Norm）与解码器（Masked Multi-Head Attention + Cross Attention + Feed Forward，每个子层后接 Add & Norm），顶部经 Linear 与 Softmax 输出概率分布。

- **位置编码**（Position embedding）：正弦与余弦函数
  $$PE_{(pos, 2i)} = \sin\!\left(pos / 10000^{2i/d_{\text{model}}}\right)$$
  $$PE_{(pos, 2i+1)} = \cos\!\left(pos / 10000^{2i/d_{\text{model}}}\right)$$
- **前馈网络**（FFN）：ReLU 激活函数
  $$\mathrm{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$
- **归一化类型**（Norm type）：后归一化（post-norm），采用标准 LayerNorm。

### Slide 04 · 作业中实现的现代简洁变体

![Slide 04：现代 Decoder-only Transformer 变体](/assets/slides/lec03/slide-04.jpg)

左侧展示你在课程作业中实现的 Decoder-only 现代架构：最左列为宏观堆叠（`Inputs` → `Token Embedding` → 多层 `Transformer Block` → `Norm` → `Linear (Output Embedding)` → `Softmax` → `Output Probabilities`）；中间详图为单个 Block 内部数据流，输入与输出张量形状均为 `(batch_size, seq_len, d_model)`，主残差支路直通两次 `Add`，两条子分支依次为 `Norm → Causal Multi-Head Self-Attention w/ RoPE` 与 `Norm → Position-Wise Feed-Forward`。

**主要差异**（Differences）：
- **LayerNorm 置于子模块之前**（Pre-Norm）。
- 采用 **旋转位置编码**（Rotary position embeddings, RoPE）。
- 前馈层（FF layers）采用 **SwiGLU**，而非 ReLU。
- 线性层（以及 LayerNorm）均 **不含偏置项**（no bias / constant terms）。

**核心思考**：我们为什么选择这些设计？你在构建自己的模型时又应当如何取舍？

### Slide 05 · 2024–2025 年稠密模型百花齐放

![Slide 05：2024–2025 年稠密模型技术报告总览](/assets/slides/lec03/slide-05.jpg)

**我们应当如何看待层出不穷的模型架构？** 仅在 2024–2025 年间，业界便发布了大量开源大模型技术报告。页面拼贴了多篇代表性报告封面：
- Meta *The Llama 3 Herd of Models*
- *Falcon2-11B Technical Report*
- *NVIDIA Nemotron-4 340B Technical Report*
- *Reka Core, Flash, and Edge: A Series of Powerful Multimodal Language Models*
- 上海人工智能实验室 *InternLM2 Technical Report*
- 阿里巴巴 *Qwen Team* 技术报告
- Microsoft *Phi-3 Technical Report*
- Google DeepMind *Gemma 2*（*Open Models at a Practical Size*）
- HuggingFace *SmolLM*（*A Small Language Model*）

**结论**：仅稠密（dense）模型的新发布就超过 **19** 个系列，其中许多都在核心架构上引入了小幅改动。

### Slide 06 · 2025–2026 年前沿大模型持续涌现

![Slide 06：2025–2026 年新发布大模型总览](/assets/slides/lec03/slide-06.jpg)

**今年应该不会再有那么多 LLM 了吧？** 事实恰恰相反，页面拼贴了 2025–2026 年密集发布的新一代前沿模型与技术报告：
- **OpenAI `gpt-oss`**（`gpt-oss-120b` 与 `gpt-oss-20b`，2025 年 8 月 5 日发布）
- **Meta Llama 4**（Llama 4 Behemoth、Llama 4 Maverick、Llama 4 Scout）
- **DeepSeek-V3.2**（*Pushing the Frontier of Open Large Language Models*）
- **MiniMax-M1**（*Scaling Test-Time Compute Efficiently with Lightning Attention*）与 **MiniMax M2 & Agent**（*Ingenious in Simplicity*）
- **Kimi K2**（*Open Agentic Intelligence*）
- **GLM-4.7**（*Advancing the Coding Capability*，2025 年 12 月 22 日发布）
- **Step-3**（*Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective Decoding*，StepFun Inc.）
- **NVIDIA Nemotron 3**（*Efficient and ...*，MoE 与 NVFP4 训练）
- **IBM Granite 4.0**（面向企业的高效混合架构模型）
- **Liquid AI**（Liquid Foundation Models）、**Mistral AI**、**ERNIE 4.5**、**Intern-S1**（上海人工智能实验室科学多模态基础模型）等。

### Slide 07 · 从稠密架构实证数据中提炼规律

![Slide 07：主流稠密模型架构特征数据总表](/assets/slides/lec03/slide-07.jpg)

**直接观察稠密架构的实证数据**，从现有众多模型与研究论文中汲取经验。左侧展示了一张按年份（2020–2026）整理的稠密 LLM 架构数据库总表，覆盖 mT5、GPT-3 (175B)、GPT-J、LaMDA、Anthropic LM、Gopher (280B)、GPT-NeoX、BLOOM (175B)、OPT (175B)、PaLM (540B)、Chinchilla、Baichuan 2、Mistral (7B)、LLaMA / LLaMA 2、OLMo 2、Gemma 2 (27B)、Nemotron-4 (340B)、Qwen 2 (72B)、Falcon 2 11B、Phi-3、Llama 3 (70B)、Reka Flash、Command R+、OLMo、Qwen (14B)、DeepSeek (67B)、Yi (34B)、Marin 8B、OLMo 3 (7B)、Qwen 3 (8B)、Command A、Gemma 3、SmolLM2 (1.7B)、LFM 2.5 (1.2B)、Gemma 4 E4B (8B) 与 Ministral 3 (8B)，包含词表量、Norm 类型、串行/并行层、Pre-Norm、位置编码、激活函数、其他技巧、MLP 倍率、层数与模型维度等字段。

我们将系统梳理各类主流架构与超参数变体，重点回答三个问题：
- 这些模型在哪些设计上高度一致？
- 哪些部分存在明显差异？
- 我们能从中提炼出什么工程启示？

### Slide 08 · 本讲覆盖的核心议题

![Slide 08：本讲核心议题路线图](/assets/slides/lec03/slide-08.jpg)

本讲涵盖三大主题：
1. **常见架构变体**（Common architecture variations）：
   - 激活函数与前馈网络（Activations, FFN）
   - 注意力机制变体（Attention variants）
   - 位置编码（Position embeddings）
2. **重要或不重要的超参数**（Hyperparameters that do or don't matter）：
   - `ff_dim` 应当如何设置？多头注意力的头维度总和是否始终等于 `model_dim`？
   - 词表（vocab）应当包含多少个 token？
3. **训练稳定性技巧**（Stability tricks）。

### Slide 09 · 架构变体的宏观视角

![Slide 09：核心架构演变趋势总览](/assets/slides/lec03/slide-09.jpg)

聚焦核心架构组件（左侧放大展示了上述架构对比表中 Norm、Parallel Layer、Pre-Norm、Position embedding、Activation 与 Other tricks 六列随年份的演变）：

**高层视角**（High level view）：
- **LLaMA 式架构占据绝对主导地位**（Dominance of 'LLaMA-like' architectures）：2023 年以来绝大多数稠密模型在 RMSNorm、串行层、Pre-Norm、RoPE 与 SwiGLU 上高度趋同。
- **近年演进趋势**（Trends over the years）：在最新一代模型（如 OLMo 2/3、Gemma 2/3/4、Qwen 3、Command A、LFM 2.5、Ministral 3）中，**QK-Norm** 与 **混合注意力**（Hybrid attention，如滑动窗口 SWA 与全注意力交替、或卷积与全注意力交替）正成为显著趋势。

---

## 二、归一化、无偏置、激活函数与并行层

### Slide 10 · Pre-Norm 与 Post-Norm：业界唯一完全共识的设计

![Slide 10：Pre-Norm 与 Post-Norm 结构与公式对比](/assets/slides/lec03/slide-10.jpg)

**Pre-vs-Post Norm**：2024 年所有模型唯一达成一致的架构选择（图示与公式引自 Xiong et al., 2020）。

左侧展示两种结构的信号流对比（灰底粗箭头为从 $x_l$ 通向 $x_{l+1}$ 的主残差通路）：
- **左子图（Post-LN）**：LayerNorm 直接串接在主残差通路的 `addition` 节点之后。
- **右子图（Pre-LN）**：LayerNorm 被移出主残差通路，置于 `Multi-Head Attention` 与 `FFN` 分支入口处，主残差灰柱上仅保留 `addition`。

右侧给出两者的逐层前向计算公式：

- **Post-LN Transformer**：
  $$x_{l,i}^{\text{post},1} = \mathrm{MultiHeadAtt}\!\left(x_{l,i}^{\text{post}}, [x_{l,1}^{\text{post}}, \dots, x_{l,n}^{\text{post}}]\right)$$
  $$x_{l,i}^{\text{post},2} = x_{l,i}^{\text{post}} + x_{l,i}^{\text{post},1}$$
  $$x_{l,i}^{\text{post},3} = \mathrm{LayerNorm}\!\left(x_{l,i}^{\text{post},2}\right)$$
  $$x_{l,i}^{\text{post},4} = \mathrm{ReLU}\!\left(x_{l,i}^{\text{post},3}W^{1,l} + b^{1,l}\right)W^{2,l} + b^{2,l}$$
  $$x_{l,i}^{\text{post},5} = x_{l,i}^{\text{post},3} + x_{l,i}^{\text{post},4}$$
  $$x_{l+1,i}^{\text{post}} = \mathrm{LayerNorm}\!\left(x_{l,i}^{\text{post},5}\right)$$

- **Pre-LN Transformer**：
  $$x_{l,i}^{\text{pre},1} = \mathrm{LayerNorm}\!\left(x_{l,i}^{\text{pre}}\right)$$
  $$x_{l,i}^{\text{pre},2} = \mathrm{MultiHeadAtt}\!\left(x_{l,i}^{\text{pre},1}, [x_{l,1}^{\text{pre},1}, \dots, x_{l,n}^{\text{pre},1}]\right)$$
  $$x_{l,i}^{\text{pre},3} = x_{l,i}^{\text{pre}} + x_{l,i}^{\text{pre},2}$$
  $$x_{l,i}^{\text{pre},4} = \mathrm{LayerNorm}\!\left(x_{l,i}^{\text{pre},3}\right)$$
  $$x_{l,i}^{\text{pre},5} = \mathrm{ReLU}\!\left(x_{l,i}^{\text{pre},4}W^{1,l} + b^{1,l}\right)W^{2,l} + b^{2,l}$$
  $$x_{l+1,i}^{\text{pre}} = x_{l,i}^{\text{pre},5} + x_{l,i}^{\text{pre},3}$$
  $$\text{Final LayerNorm: } x_{\text{Final}, i}^{\text{pre}} \leftarrow \mathrm{LayerNorm}\!\left(x_{L+1, i}^{\text{pre}}\right)$$

**核心原则**：将 LayerNorm 布置在不干扰主残差信号通路（图中左侧垂直灰柱）的位置。几乎所有现代语言模型都采用 Pre-Norm（而早期 BERT 采用的是 Post-Norm）。一个颇具趣味的例外是 **OPT-350M**——至今没人清楚它为何保留了 Post-Norm。

### Slide 11 · Pre-Norm 与 Post-Norm 的实验数据

![Slide 11：Pre-Norm 与 Post-Norm 实验对比曲线](/assets/slides/lec03/slide-11.jpg)

页面汇总了来自两篇经典论文的实证结果：
- **左图（Salazar & Nguyen, 2019 — 英越机器翻译开发集 BLEU 曲线）**：在 0 至 100 个 epoch 内对比 5 种配置——`PreNorm+ScaleNorm+FixNorm+NoWarmup`、`PreNorm+ScaleNorm+FixNorm`、`PreNorm+LayerNorm+FixNorm`、`PreNorm+LayerNorm` 以及 `PostNorm+LayerNorm`。结果显示，所有 Pre-Norm 变体在前期收敛速度与最终 Dev BLEU 上均全面领先紫色虚线的 Post-Norm，且即便彻底去掉学习率 Warmup 仍能获得最高 BLEU（接近 29）。
- **右图（Xiong et al., 2020）**：
  - 上排 `(a) Validation Loss (IWSLT)` 与 `(b) BLEU (IWSLT)`：在 1–15 个 epoch 中，无 Warmup 的 `Pre-LN (Adam w/o warm-up)`（红线）与 `Pre-LN (RAdam w/o warm-up)`（橙线）几乎重合，下降速度大幅领先需要 Warmup 的 `Post-LN (Adam w/ warm-up)`（绿线），而无 Warmup 的 `Post-LN (RAdam w/o warm-up)`（蓝线）表现最差。
  - 下排 `(a) Validation Loss on BERT`：在 100k–900k 预训练步区间内，橙色 `Pre-LN` 曲线的验证损失全程明显低于蓝色虚线 `Post-LN`。

### Slide 12 · 为什么 Pre-Norm 更好？梯度衰减与梯度尖峰

![Slide 12：梯度衰减与梯度尖峰机理解释](/assets/slides/lec03/slide-12.jpg)

针对 Pre-Norm 优势的两种核心机理解释：
- **左图：梯度衰减**（Gradient attenuation，Xiong et al., 2020）— 展示 6 层 Transformer 中各层 FFN 第一层权重 $W^1$ 的梯度期望幅值：
  - 橙色柱 `Post-LN (init)`：初始化时梯度幅值随层数加深剧烈失衡，第 6 层高达 1.2 以上，反传至第 1 层时衰减到不足 0.1。
  - 绿色柱 `Post-LN (after warm-up)`：经过 Warmup 后各层梯度均被压到极小水平。
  - 蓝色柱 `Pre-LN (init)`：初始化阶段从第 1 层到第 6 层的梯度期望高度均匀（稳定在约 0.2 左右），无跨层衰减失衡。
- **右图：梯度尖峰**（Gradient spikes，Salazar & Nguyen, 2019）— 展示训练 0 至 1200×100 步的全局梯度范数（Global norm，对数坐标）：
  - 紫色虚线 `PostNorm+LayerNorm` 在整个训练周期中频繁出现剧烈梯度尖峰（多次冲上 $10^{1.5}$ 至 $10^{2.8}$）。
  - 红色虚线 `PreNorm+LayerNorm` 全程平稳维持在极低区间（约 $10^{-0.5}$）。

**工程价值的演变**：
- **最初宣称的优势**（Original stated advantage）：可以省去学习率 Warmup。
- **当今核心价值**（Today）：保障超大规模深层网络的训练稳定性，并允许采用更大的学习率。

### Slide 13 · 新趋势：双重归一化与非残差 Post-Norm

![Slide 13：双重归一化与非残差 Post-Norm 结构对比](/assets/slides/lec03/slide-13.jpg)

**核心启发**：既然把 LayerNorm 放进主残差流里是有害的，那为什么不把 Post-Norm 移到残差流之外（分支出口处）？

中间对比图展示了两种架构：
- **左图**：传统 Post-LN，LayerNorm 直接卡在残差主干上。
- **右图**：**双重归一化 / 非残差 Post-Norm**（Double norm / Sandwich norm）——在 `Multi-Head Attention` 与 `FFN` 的分支入口与出口各放一层 `Layer Norm`，而主残差灰柱上只保留纯粹的 `addition`，不插入任何归一化操作。

**近期代表模型**（Recent models）：**Grok**、**Gemma 2** 采用上述双重归一化；**OLMo 2** 则 **只做** 非残差流内的 Post-Norm（仅在分支输出端归一化，不在分支入口做 Pre-Norm，也不切断残差主干）。

### Slide 14 · LayerNorm 与 RMSNorm 对比

![Slide 14：LayerNorm 与 RMSNorm 公式与代表模型](/assets/slides/lec03/slide-14.jpg)

- **原始 Transformer：LayerNorm** — 沿隐藏维度 $d_{\text{model}}$ 对均值和方差进行归一化，并乘以缩放参数 $\gamma$、加上偏置参数 $\beta$：
  $$y = \frac{x - \mathrm{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}} * \gamma + \beta$$
  - **代表模型**：GPT-3/2/1、OPT、GPT-J、BLOOM。

- **众多现代语言模型：RMSNorm** — 不再减去均值，也不再添加偏置项 $\beta$：
  $$y = \frac{x}{\sqrt{\|x\|_2^2 + \epsilon}} * \gamma$$
  （注：幻灯片简化了维度系数，标准工程实现分母内包含均方系数 $1/d_{\text{model}}$，即 $\sqrt{\frac{1}{d_{\text{model}}}\|x\|_2^2 + \epsilon}$。）
  - **代表模型**：LLaMA 系列、PaLM、Chinchilla、T5。

### Slide 15 · 为什么使用 RMSNorm？（常见解释与 FLOPs 现实）

![Slide 15：RMSNorm 的常见解释与算子 FLOPs 占比](/assets/slides/lec03/slide-15.jpg)

**现代常见解释**（Modern explanation）：RMSNorm 更快，而且模型效果一样好。
- **运算量更少**（Fewer operations）：省去了均值计算（相比右侧展示的 LayerNorm 公式 $y = \frac{x - \mathrm{E}[x]}{\sqrt{\mathrm{Var}[x]+\epsilon}} * \gamma + \beta$）。
- **参数更少**（Fewer parameters）：无需存储偏置项 $\beta$。

**这个解释讲得通吗？** 下表引自 Ivanov et al. (2023) 对 Transformer 各类算子 FLOPs 占比的统计：

| 算子类别（Operator class） | FLOPs 占比（% flop） |
| :--- | :---: |
| $\triangle$ 张量收缩（Tensor contraction） | 99.80 |
| $\square$ 统计归一化（Stat. normalization） | 0.17 |
| $\bigcirc$ 逐元素操作（Element-wise） | 0.03 |

**现实反差**：矩阵乘法（张量收缩）占据了 **绝大多数** FLOPs（和显存权重），归一化算子仅占总 FLOPs 的 0.17%——单从算力占比看，减少一次均值计算似乎微不足道。

### Slide 16 · 为什么使用 RMSNorm（2）：FLOPs 不等于运行时间

![Slide 16：算子运行时间占比与算术强度分析](/assets/slides/lec03/slide-16.jpg)

**重要教训**（Important lesson）：**FLOPs 不等于运行时间（runtime）**（后续课程会深入展开）。

左侧表格补全了 Ivanov et al. (2023) 的真实运行时间占比：

| 算子类别（Operator class） | FLOPs 占比（% flop） | 运行时间占比（% Runtime） |
| :--- | :---: | :---: |
| $\triangle$ 张量收缩（Tensor contraction） | 99.80 | 61.0 |
| $\square$ 统计归一化（Stat. normalization） | 0.17 | **25.5** |
| $\bigcirc$ 逐元素操作（Element-wise） | 0.03 | **13.5** |

右侧数据流图对比了 Transformer 中各算子的 FLOPs（黑框，左上角）与 **算术强度**（白框，右上角，即 FLOP-to-memory ratio）：
- **MHA**（多头注意力）：FLOPs 为 `43G`，算术强度高达 `153`（计算密集型）。
- **Dropout**：FLOPs 为 `4M`，算术强度仅 `1/3`（访存密集型）。
- **残差加法 `+`**：FLOPs 为 `4M`，算术强度仅 `1/3`（访存密集型）。
- **LayerNorm**：FLOPs 为 `29M`，算术强度仅 `3.5`（严重受限于显存带宽）。

**结论**：由于 **数据搬运**（data movement）对端到端耗时的巨大影响，仅占 0.17% FLOPs 的归一化层竟然消耗了 **25.5%** 的实际运行时间；因此减少读写遍数与参数搬运的 RMSNorm 依然能带来可观的真实加速。

### Slide 17 · RMSNorm 的实验验证

![Slide 17：RMSNorm 速度与效果实验表](/assets/slides/lec03/slide-17.jpg)

学术论文中不仅观测到了 RMSNorm 的运行速度收益，令人意外的是还同时观测到了模型效果（perf）的提升。下表引自 Narang et al. (2020)：

| Model | Params | Ops | Step/s | Early loss | Final loss | SGLUE | XSum | WebQ | WMT EnDe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vanilla Transformer | 223M | 11.1T | 3.50 | $2.182 \pm 0.005$ | 1.838 | 71.66 | 17.78 | 23.02 | 26.62 |
| **RMS Norm** | 223M | 11.1T | **3.68** | $2.167 \pm 0.008$ | **1.821** | **75.45** | **17.94** | **24.07** | **27.14** |
| Rezero | 223M | 11.1T | 3.51 | $2.262 \pm 0.003$ | 1.939 | 61.69 | 15.64 | 20.90 | 26.37 |
| Rezero + LayerNorm | 223M | 11.1T | 3.26 | $2.223 \pm 0.006$ | 1.858 | 70.42 | 17.58 | 23.02 | 26.29 |
| Rezero + RMS Norm | 223M | 11.1T | 3.34 | $2.221 \pm 0.009$ | 1.875 | 70.33 | 17.32 | 23.02 | 26.19 |
| Fixup | 223M | 11.1T | 2.95 | $2.382 \pm 0.012$ | 2.067 | 58.56 | 14.42 | 23.02 | 26.31 |

在相同参数量（223M）与计算量（11.1T Ops）下，RMSNorm 不仅吞吐从 3.50 step/s 提升至 3.68 step/s（约提速 5%），还在 Final loss 与全部四项下游基准测试中取得最优成绩。

### Slide 18 · 更广泛的趋势：移除偏置项

![Slide 18：现代 Transformer 移除偏置项](/assets/slides/lec03/slide-18.jpg)

**大多数现代 Transformer 都不再使用偏置项（bias terms）。**

- **原始 Transformer**：
  $$\mathrm{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$
- **大多数现代实现**（在非门控情况下）：
  $$\mathrm{FFN}(x) = \sigma(xW_1)W_2$$

**原因**（Reasons）：减少显存访问与搬运开销（与采用 RMSNorm 的逻辑类似），以及提升大规模训练的优化稳定性（optimization stability）。

### Slide 19 · 归一化模块小结

![Slide 19：LayerNorm 与归一化小结](/assets/slides/lec03/slide-19.jpg)

- **几乎所有模型都采用非残差流归一化**（通常为 Pre-Norm）：
  - **直觉**：完整保留残差连接的优良梯度直通特性。
  - **实证现象**：梯度反向传播更均匀平滑，梯度尖峰显著减少。
  - **前沿演进**：部分模型会在残差主干之外的分支末端额外加入第二层归一化。
- **绝大多数模型采用 RMSNorm**：
  - 实践中效果与 LayerNorm 持平（甚至略优）。
  - 需搬运的参数与统计量更少，从而节省端到端挂钟时间（wallclock time）。
- **更普遍的做法是移除偏置项**：因为偏置项在计算/访存开销与参数表达收益上的性价比不佳。

### Slide 20 · 激活函数家族概览

![Slide 20：激活函数家族概览](/assets/slides/lec03/slide-20.jpg)

**令人眼花缭乱的激活函数动物园**（A whole zoo of activations）：
ReLU、GeLU、Swish、ELU、GLU、GeGLU、ReGLU、SeLU、SwiGLU、LiGLU。

**核心问题**：这些激活函数究竟是什么？业界实际在用哪些？它们的选择真的重要吗？

### Slide 21 · 几种常见激活函数

![Slide 21：ReLU、GeLU 与门控激活对比](/assets/slides/lec03/slide-21.jpg)

页面展示三类主流激活函数及其曲线形态（中间配图为 `ReLU()` 与 `GELU(approximate='none')` 的输入输出函数图像）：

- **ReLU**：
  $$\mathrm{FF}(x) = \max(0, xW_1)W_2$$
  - **代表模型**：原始 Transformer、T5、Gopher、Chinchilla、OPT。
- **GeLU**：
  $$\mathrm{FF}(x) = \mathrm{GELU}(xW_1)W_2, \quad \mathrm{GELU}(x) \coloneqq x\Phi(x)$$
  - **代表模型**：GPT-1/2/3、GPT-J、GPT-NeoX、BLOOM。
- **SwiGLU / GeGLU**（详见下一页）：
  - **代表模型**：Llama、PaLM、T5 v1.1，以及 **2023 年之后的绝大多数模型**。

### Slide 22 · 门控激活函数（*GLU）

![Slide 22：门控线性单元（*GLU）数学构造](/assets/slides/lec03/slide-22.jpg)

GLU（Gated Linear Units）修改的是前馈层的“前半部分”：

从标准无偏置 ReLU 前馈层出发：
$$\mathrm{FF}(x) = \max(0, xW_1)W_2$$

不再只做“线性投影 + ReLU”，而是额外乘上一个逐元素（entrywise）线性门控项：
$$\max(0, xW_1) \longrightarrow \max(0, xW_1) \otimes (xV)$$

由此得到门控变体 **ReGLU**——注意此处引入了一个额外的权重矩阵参数 $V$：
$$\mathrm{FF}_{\text{ReGLU}}(x) = (\max(0, xW_1) \otimes xV)W_2$$

### Slide 23 · 标准前馈层的门控变体：GeGLU 与 SwiGLU

![Slide 23：GeGLU 与 SwiGLU 公式及代表模型](/assets/slides/lec03/slide-23.jpg)

- **GeGLU**：
  $$\mathrm{FFN}_{\text{GEGLU}}(x, W, V, W_2) = (\mathrm{GELU}(xW) \otimes xV)W_2$$
  - **代表模型**：T5 v1.1、mT5、LaMDA、Phi-3、Gemma 2、Gemma 3、Gemma 4。

- **SwiGLU**（其中 $\mathrm{Swish}(x) = x \cdot \mathrm{sigmoid}(x)$）：
  $$\mathrm{FFN}_{\text{SwiGLU}}(x, W, V, W_2) = (\mathrm{Swish}_1(xW) \otimes xV)W_2$$
  - **代表模型**：LLaMA 1/2/3、PaLM、Mistral、OLMo，以及 **2023 年之后的绝大多数模型**。

**注意**（Note）：由于门控结构由 2 个权重矩阵增至 3 个（$W, V, W_2$），为保持总参数量与计算量不变，门控模型通常将前馈隐藏维度 $d_{ff}$ 缩小为原来的 $2/3$。

### Slide 24 · 门控线性单元真的有效吗？（Shazeer 2020）

![Slide 24：Shazeer 2020 门控线性单元消融实验表](/assets/slides/lec03/slide-24.jpg)

**答案是肯定的，而且增益相当稳定一致**（Yes, fairly consistently so）。下表引自 Shazeer (2020) 在 GLUE 等任务上的系统对比：

| FFN 变体 | Score Average | CoLA MCC | SST-2 Acc |
| :--- | :---: | :---: | :---: |
| $\mathrm{FFN}_{\text{ReLU}}$ | 83.80 | 51.32 | 94.04 |
| $\mathrm{FFN}_{\text{GELU}}$ | 83.86 | 53.48 | 94.04 |
| $\mathrm{FFN}_{\text{Swish}}$ | 83.60 | 49.79 | 93.69 |
| $\mathrm{FFN}_{\text{GLU}}$ | 84.20 | 49.16 | 94.27 |
| $\mathrm{FFN}_{\text{GEGLU}}$ | 84.12 | 53.65 | 93.92 |
| $\mathrm{FFN}_{\text{Bilinear}}$ | 83.79 | 51.02 | **94.38** |
| $\mathrm{FFN}_{\text{SwiGLU}}$ | 84.36 | 51.59 | 93.92 |
| $\mathrm{FFN}_{\text{ReGLU}}$ | **84.67** | **56.16** | **94.38** |
| `[Raffel et al., 2019]` 基线 | 83.28 | 53.84 | 92.68 |
| `ibid. stddev.`（标准差） | 0.235 | 1.111 | 0.569 |

### Slide 25 · 门控线性单元真的有效吗？（2）（Narang et al. 2020）

![Slide 25：Narang et al. 2020 激活函数全面评测表](/assets/slides/lec03/slide-25.jpg)

**是的，其他独立研究同样印证了 Shazeer (2020) 的结论。** 下表引自 Narang et al. (2020)，在严格等参（223M）与等算力（11.1T Ops）条件下对比 12 种激活函数：

| Model | Params | Ops | Step/s | Early loss | Final loss | SGLUE | XSum | WebQ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vanilla Transformer | 223M | 11.1T | 3.50 | $2.182 \pm 0.005$ | 1.838 | 71.66 | 17.78 | 23.02 |
| GeLU | 223M | 11.1T | 3.58 | $2.179 \pm 0.003$ | 1.838 | **75.79** | **17.86** | **25.13** |
| Swish | 223M | 11.1T | 3.62 | $2.186 \pm 0.003$ | 1.847 | **73.77** | 17.74 | **24.34** |
| ELU | 223M | 11.1T | 3.56 | $2.270 \pm 0.007$ | 1.932 | 67.83 | 16.73 | 23.02 |
| GLU | 223M | 11.1T | 3.59 | $2.174 \pm 0.003$ | **1.814** | **74.20** | **17.42** | 24.34 |
| GeGLU | 223M | 11.1T | 3.55 | $2.130 \pm 0.006$ | **1.792** | **75.96** | **18.27** | **24.87** |
| ReGLU | 223M | 11.1T | 3.57 | $2.145 \pm 0.004$ | **1.803** | **76.17** | **18.36** | **24.87** |
| SeLU | 223M | 11.1T | 3.55 | $2.315 \pm 0.004$ | 1.948 | 68.76 | 16.76 | 22.75 |
| SwiGLU | 223M | 11.1T | 3.53 | $2.127 \pm 0.003$ | **1.789** | **76.00** | **18.20** | **24.34** |
| LiGLU | 223M | 11.1T | 3.59 | $2.149 \pm 0.005$ | **1.798** | **75.34** | **17.97** | **24.34** |
| Sigmoid | 223M | 11.1T | 3.63 | $2.291 \pm 0.019$ | 1.867 | **74.31** | 17.51 | 23.02 |
| Softplus | 223M | 11.1T | 3.47 | $2.207 \pm 0.011$ | 1.850 | **72.45** | 17.65 | **24.34** |

SwiGLU（Final loss 1.789）与 GeGLU（Final loss 1.792）在预训练损失与多项下游指标上持续领跑。

### Slide 26 · 门控与激活函数小结

![Slide 26：门控与激活函数小结](/assets/slides/lec03/slide-26.jpg)

- 不同模型之间存在多种激活函数选择（ReLU、GeLU、*GLU）。
- `*GLU` 并非训练出可用模型的绝对前提（例如 GPT-3 使用普通 GeLU 依然成功），但如今已很少见到其他非门控方案。
  - **少数特例模型**：例如 **Nemotron-4 340B** 使用了平方 ReLU（Squared ReLU）。
- 综合实证证据表明，**SwiGLU / GeGLU** 能够带来相对稳定的性能增益。

### Slide 27 · 串行层与并行层

![Slide 27：串行 Transformer 块结构](/assets/slides/lec03/slide-27.jpg)

常规 Transformer 块是 **串行**（serial）的——先计算自注意力，再计算 MLP（图中展示标准 Pre-Norm 串行块：`Norm → Causal Multi-Head Self-Attention → Dropout → Add`，随后再进入 `Norm → Position-Wise Feed-Forward → Dropout → Add`）。

**思考**：我们能否把一个 Transformer 块内的注意力与前馈网络改成 **并行计算**？

### Slide 28 · 并行 Transformer 层

![Slide 28：并行层公式与 PaLM 论文摘录](/assets/slides/lec03/slide-28.jpg)

少数模型（**GPT-J、PaLM、GPT-NeoX**）采用了并行层结构，该设计最早提出于 **GPT-J**（Wang & Komatsuzaki, 2021）。

页面引用了 PaLM 论文中的原文说明：
> **并行层**（Parallel Layers）——我们在每个 Transformer 块中采用“并行”形式（Wang & Komatsuzaki, 2021），而非标准的“串行”形式。具体而言，标准串行公式为：
> $$y = x + \mathrm{MLP}\!\left(\mathrm{LayerNorm}\!\left(x + \mathrm{Attention}(\mathrm{LayerNorm}(x))\right)\right)$$
> 而并行公式可写作：
> $$y = x + \mathrm{MLP}(\mathrm{LayerNorm}(x)) + \mathrm{Attention}(\mathrm{LayerNorm}(x))$$
> 在大规模训练下，并行公式可带来约 **15%** 的训练加速，因为 MLP 与 Attention 的输入矩阵乘法可以融合（fused）执行。消融实验显示，在 8B 规模下并行层存在轻微质量下降，但在 62B 规模下已无质量损失，因此我们外推认为在 540B 规模下并行层对模型质量呈中性影响。

- **工程优势**：若实现得当，两个分支可以共享同一次 LayerNorm，且输入投影矩阵乘法能够融合为一次更大的 GEMM。
- **近期代表模型**（Recent Models）：**Cohere Command A**、**Falcon 2 11B**、**Command R+**。

### Slide 29 · 架构变体总结

![Slide 29：架构核心组件总结与模型对照表](/assets/slides/lec03/slide-29.jpg)

右侧附有 2017–2025 年主流模型在 Norm、Parallel Layer、Pre-Norm、Position embedding 与 Activations 五大维度的总对照表，左侧提炼四点结论：

- **Pre-Norm vs Post-Norm**：除 OPT-350M 之外，所有模型都采用非残差流归一化，且有充分的理论与实证依据。
- **LayerNorm vs RMSNorm**：RMSNorm 具有明确的计算/运行时间优势，有时甚至还能提升模型效果。
- **门控机制**（Gating）：各类 GLU 变体已成为当今共识。
- **串行层 vs 并行层**：目前绝大多数模型仍然选择串行层。

---

## 三、位置编码与旋转位置编码（RoPE）

### Slide 30 · 位置编码的多种变体

![Slide 30：四类主流位置编码对比](/assets/slides/lec03/slide-30.jpg)

- **正弦位置编码**（Sine embeddings）：向词嵌入中加入正弦与余弦信号以实现位置定位：
  $$\mathrm{Embed}(x, i) = v_x + PE_{\text{pos}}$$
  $$PE_{(pos, 2i)} = \sin\!\left(pos / 10000^{2i/d_{\text{model}}}\right), \quad PE_{(pos, 2i+1)} = \cos\!\left(pos / 10000^{2i/d_{\text{model}}}\right)$$
  - **代表模型**：原始 Transformer。

- **绝对可学习位置编码**（Absolute embeddings）：向词嵌入中加入对应位置的可学习向量 $u_i$：
  $$\mathrm{Embed}(x, i) = v_x + u_i$$
  - **代表模型**：GPT-1/2/3、OPT。

- **相对位置编码**（Relative embeddings）：在 **注意力计算内部** 加入相对位置向量 $a_{ij}^K$：
  $$e_{ij} = \frac{x_i W^Q (x_j W^K + a_{ij}^K)^T}{\sqrt{d_z}}$$
  - **代表模型**：T5、Gopher、Chinchilla。

- **旋转位置编码**（RoPE embeddings，见后几页）：
  - **代表模型**：GPT-J、PaLM、LLaMA，以及 **2024 年以后的绝大多数模型**。

### Slide 31 · RoPE 设计动机：相对位置与内积不变性

![Slide 31：RoPE 的数学动机](/assets/slides/lec03/slide-31.jpg)

**顶层设计思路**（High level thought process）：一个理想的 **相对** 位置编码应当存在某个编码函数 $f(x, i)$，使得任意两个位置编码后向量的内积仅依赖于词内容与相对位置差 $i - j$：
$$\langle f(x, i), f(y, j) \rangle = g(x, y, i - j)$$

也就是说，注意力打分函数 **只能** 依赖于相对位移 $(i - j)$。为什么已有方法未能满足这一目标？
- **正弦编码**（Sine）：展开内积后会产生诸多非相对位置的交叉项：
  $$\langle \mathrm{Embed}(x, i), \mathrm{Embed}(y, i) \rangle = \langle v_x, v_y \rangle + \langle PE_i, v_y \rangle + \dots$$
- **绝对位置编码**（Absolute）：显然不具备相对位置性质。
- **传统相对位置编码**（Relative embeddings）：
  $$e_{ij} = \frac{x_i W^Q (x_j W^K + a_{ij}^K)^T}{\sqrt{d_z}}$$
  这一形式 **不再是纯粹的向量内积**（因而难以直接兼容标准高效点积注意力与独立 KV 缓存结构）。

### Slide 32 · RoPE 的几何直觉：旋转保持夹角与内积

![Slide 32：RoPE 二维向量旋转几何示意](/assets/slides/lec03/slide-32.jpg)

**如何解决上述问题？**
- 我们希望位置编码后的注意力内积对绝对位置平移保持不变。
- 线性代数告诉我们：**向量的内积在任意正交旋转下保持不变**（inner products are invariant to arbitrary rotation）。

底部三幅二维向量图直观演示了这一原理：
1. **左图（位置无关的原始词嵌入）**：词向量 `we` 与 `know` 之间存在某个固定夹角。
2. **中图（编码短语 `"we know that"`）**：将 `we` 旋转 0 个位置步长，将 `know` 逆时针旋转 1 个位置步长。
3. **右图（编码短语 `"of course we know"`）**：将 `we` 旋转 2 个位置步长，将 `know` 旋转 3 个位置步长。虽然两个向量的绝对朝向发生了整体转动，但 `we` 与 `know` 之间的相对夹角与中图完全一致，因而点积结果严格相等！

### Slide 33 · 选择哪一种旋转？二维配对旋转与部分旋转（p-RoPE）

![Slide 33：RoPE 二维分组旋转与 Gemma 4 部分旋转示意](/assets/slides/lec03/slide-33.jpg)

**高维空间中存在无穷多种旋转矩阵，应当选择哪一种？**

- **标准 RoPE（左图，引自 Su et al., 2021）**：将 $d$ 维 Query/Key 向量的坐标两两配对，拆分为 $d/2$ 组二维子平面（动机源自复数乘法 $e^{im\theta}$）。对于位置 $m$ 的第 $k$ 对坐标 $(x_1, x_2)$，绕原点旋转角度 $m\theta_k$ 得到 $(x_1', x_2')$；不同坐标对分配不同旋转频率 $\theta_1, \theta_2, \dots, \theta_{d/2}$，依次作用于序列中位置 $m = 1, 2, \dots, 6$（如 `"Enhanced Transformer with Rotary Position Embedding"`）的每个 token。
- **Gemma 4 替代方案（右图，Partial RoPE / p-RoPE）**：只旋转前几对（图中标注 `just first 2`，即仅旋转高频坐标对 `only rotate high frequency pairs`）。编码后的 Query/Key 向量分为两段：前段承载部分位置信息（`some positional information`），后段保持不旋转、专门承载纯语义信息（`only semantic information`）。

### Slide 34 · RoPE 的完整数学表达式

![Slide 34：RoPE 块对角旋转矩阵公式](/assets/slides/lec03/slide-34.jpg)

通过与正弦、余弦构成的块对角旋转矩阵相乘来实现位置编码（Su et al., 2021 公式 14–15）：

$$f_{\{q, k\}}(\mathbf{x}_m, m) = \mathbf{R}_{\Theta, m}^d \mathbf{W}_{\{q, k\}} \mathbf{x}_m \tag{14}$$

$$\mathbf{R}_{\Theta, m}^d = \begin{pmatrix}
\cos m\theta_1 & -\sin m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
\sin m\theta_1 & \cos m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
0 & 0 & \cos m\theta_2 & -\sin m\theta_2 & \cdots & 0 & 0 \\
0 & 0 & \sin m\theta_2 & \cos m\theta_2 & \cdots & 0 & 0 \\
\vdots & \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 0 & 0 & 0 & \cdots & \cos m\theta_{d/2} & -\sin m\theta_{d/2} \\
0 & 0 & 0 & 0 & \cdots & \sin m\theta_{d/2} & \cos m\theta_{d/2}
\end{pmatrix} \tag{15}$$

**与传统正弦位置编码的本质区别**：RoPE 是 **乘性** 而非加性的，因此点积展开后彻底消除了非相对位置的交叉项。

### Slide 35 · RoPE 的工程代码实现

![Slide 35：PyTorch 中 RoPE 的标准实现代码](/assets/slides/lec03/slide-35.jpg)

展示 HuggingFace Transformers 风格的典型注意力前向代码片段，左侧标注各段职责：

```python
# 常规注意力投影与形状变换（Usual attention stuff）
query_states = self.q_proj(hidden_states)
key_states = self.k_proj(hidden_states)
value_states = self.v_proj(hidden_states)

# Flash attention requires the input to have the shape
# batch_size x seq_length x head_dim x hidden_dim
# therefore we just need to keep the original shape
query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

# 获取当前位置对应的 RoPE 旋转矩阵 cos/sin（Get the RoPE matrix cos/sin）
cos, sin = self.rotary_emb(value_states, position_ids)
# 将旋转应用到 query 与 key 上（Multiply query/key inputs）
query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
# ... 下方接常规多头自注意力计算（Same stuff as the usual multi-head self attention below）
```

**关键提示**（Note）：RoPE 必须在 **每一次注意力运算**（每一层）中分别作用于 Query 和 Key，而不是只在输入嵌入层加一次，以此在全网络每一层严格维持相对位置不变性。

---

## 四、模型超参数规律与正则化

### Slide 36 · 超参数核心问题清单

![Slide 36：Transformer 超参数核心问题](/assets/slides/lec03/slide-36.jpg)

你在学 CS224N 时可能就疑惑过的 Transformer 超参数问题：
- 前馈层隐藏维度（feedforward size）应当比模型隐藏维度（hidden size）大多少？
- 应当设置多少个注意力头（heads）？`num_heads` 是否总是整除隐藏维度？
- 词表大小（vocab size）应当设为多少？

以及其他关键模型配置问题：
- 训练这些超大语言模型时，人们还会做正则化（regularization）吗？
- 人们如何扩展模型规模——做得极深（very deep）还是极宽（very wide）？

### Slide 37 · 令人惊讶的共识超参数（1）：前馈与模型维度比

![Slide 37：前馈维度与模型维度 4 倍经验律](/assets/slides/lec03/slide-37.jpg)

**前馈层维度与模型维度的比例**（Feedforward – model dimension ratio）：

$$\mathrm{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

这里涉及两个核心维度：前馈层内部维度 $d_{ff}$ 与模型隐藏维度 $d_{\text{model}}$。两者应当保持什么关系？

$$d_{ff} = 4\, d_{\text{model}}$$

这条经验规则 **几乎总是成立**，只有极少数例外。

### Slide 38 · 例外情况 1：GLU 门控变体

![Slide 38：GLU 变体的前馈维度倍率表](/assets/slides/lec03/slide-38.jpg)

别忘了 GLU 门控前馈层包含三个投影矩阵，为了维持等参数量与等算力，通常会将 $d_{ff}$ 缩放为原来的 $2/3$，从而得到标准倍率：
$$d_{ff} = \frac{8}{3}\, d_{\text{model}} \approx 2.67\, d_{\text{model}}$$

绝大多数 GLU 模型都落在这个区间附近，以下是代表性案例：

| Model | $d_{ff} / d_{\text{model}}$ |
| :--- | :---: |
| PaLM | 4 |
| Mistral 7B | 3.5 |
| LLaMA-2 70B | 3.5 |
| LLaMA 70B | 2.68 |
| Qwen 14B | 2.67 |
| DeepSeek 67B | 2.68 |
| Yi 34B | 2.85 |
| T5 v1.1 | 2.5 |

总体上各模型集中在 2.5–3.5 附近，不过 PaLM、LLaMA-2 与 Mistral 选择了略大的倍率。

### Slide 39 · 例外情况 2：T5 的激进 64 倍扩展

![Slide 39：T5 11B 的 64 倍前馈维度设计](/assets/slides/lec03/slide-39.jpg)

正如我们已经看到（及接下来还会看到）的，大多数语言模型在超参数选择上相当平淡保守。一个突出的例外是 **T5**（Raffel et al., 2020），它采用了极为大胆的设定。

具体而言，在 T5-11B 模型中，作者设置了：
$$d_{ff} = 65{,}536, \quad d_{\text{model}} = 1{,}024$$
倍率高达惊人的 **64 倍**。

页面摘录了 T5 论文的原始解释：
> 对于“11B”模型，我们采用 $d_{\text{ff}} = 65{,}536$ 以及 128 头注意力，构成总计约 110 亿参数的模型。我们之所以专门大幅扩展 $d_{\text{ff}}$，是因为现代硬件加速器（例如我们用于训练模型的 TPU）在执行 Transformer 前馈网络这类超大规模稠密矩阵乘法时效率最高。

**其他近期例外**（Other, recent exceptions）：**Gemma 2**（8 倍），**SmolLM / Gemma 3 / Gemma 4**（使用 GLU 但仍取 4 倍）。

### Slide 40 · 为什么倍率集中在这一区间？

![Slide 40：Kaplan 等人关于前馈倍率与损失增量的曲线](/assets/slides/lec03/slide-40.jpg)

**实证规律**：在倍率 **1 至 10** 之间存在一个宽阔的平坦“盆地”（basin），在此区间内该超参数均接近最优。

配图引自 Kaplan et al. (2020) 在 50M 参数模型上的消融实验：横轴为对数坐标的 `Feed-Forward Ratio (d_ff / d_model)`，纵轴为相对最优配置的 `Loss Increase`（0% 至 10%），两条曲线分别固定 $n_{\text{head}} = 8$（蓝线）与 $d_{\text{model}}/n_{\text{head}} = 64$（橙线）。可见在 $d_{ff}/d_{\text{model}} \in [1, 4]$ 之间损失增量几乎为 0%，在 10 附近仍低于 2%，而当倍率继续推高至 20–40 时损失迅速恶化（增幅达 5%–8% 以上）。

### Slide 41 · 从维度倍率超参数中学到什么？

![Slide 41：前馈维度倍率的工程启示](/assets/slides/lec03/slide-41.jpg)

- 默认经验值 $d_{ff} = 4\, d_{\text{model}}$（标准 FFN）与 $d_{ff} = 2.66\, d_{\text{model}}$（GLU 门控）在几乎所有现代大语言模型上都行之有效。
- 但 T5 证明，即便采用 $d_{ff} = 64\, d_{\text{model}}$ 这样极其激进的设定，模型依然可以正常工作——这个超参数并非不可撼动的铁律。
- 话虽如此，T5 的后续改进版 **T5 v1.1** 回归了更标准的 GeGLU 2.5 倍配置，说明 64 倍大概率仍是次优的。

### Slide 42 · 令人惊讶的共识超参数（2）：多头维度与模型维度之比

![Slide 42：头维度乘以头数等于模型维度的传统设定](/assets/slides/lec03/slide-42.jpg)

**`head_dim * num_heads` 与 `model_dim` 的比值**。作为回顾，页面引用了 CS224N 的经典幻灯片：

> **多头自注意力在计算上是高效的**（Multi-head self-attention is computationally efficient）：
> - 尽管我们计算 $h$ 个注意力头，但实际成本并 **没有** 显著增加。
> - 我们先计算 $XQ \in \mathbb{R}^{n \times d}$，再将其重塑（reshape）为 $\mathbb{R}^{n \times h \times d/h}$（对 $XK, XV$ 同理）。
> - 随后转置为 $\mathbb{R}^{h \times n \times d/h}$；此时头维度（head axis）就像一个额外的 batch 维度。
> - 其余所有计算几乎完全一致，且 **矩阵尺寸保持不变**。

**关键事实**：这一等式 **并不是必须成立的**——我们完全可以让 `head_dim > model_dim / num_heads`（即多头总维度大于残差流维度）。但绝大多数模型确实遵循了 `head_dim * num_heads = model_dim` 这一惯例。

### Slide 43 · 多少注意力头、多大头维度？实证数据表

![Slide 43：代表性模型的头数、头维度与模型维度对照表](/assets/slides/lec03/slide-43.jpg)

以下列出若干代表性模型在该超参数上的具体配置：

| Model | Num heads | Head dim | Model dim | Ratio |
| :--- | :---: | :---: | :---: | :---: |
| GPT-3 | 96 | 128 | 12288 | 1 |
| T5 | 128 | 128 | 1024 | 16 |
| T5 v1.1 | 64 | 64 | 4096 | 1 |
| LaMDA | 128 | 128 | 8192 | 2 |
| PaLM | 48 | 258 | 18432 | 1.48 |
| LLaMA-2 | 64 | 128 | 8192 | 1 |
| Qwen 3.5 (27B) | 24 | 256 | 5120 | 1.2 |

绝大多数模型的比值都等于或接近 1——显著的例外主要来自部分 Google 模型（如 T5、LaMDA、PaLM；其中原表 PaLM 一行记作头维度 258、比值 1.48，即模型维度相对总头维度的比值），以及近年的 Qwen 3.5 (27B)（比值 1.2）。

### Slide 44 · 模型纵横比（Aspect Ratio）：深还是宽？

![Slide 44：主流模型纵横比对照表](/assets/slides/lec03/slide-44.jpg)

**模型应该做得更深还是更宽？具体要多深、多宽？** 令人意外的是，大多数模型在这个超参数上同样高度一致：

| Model | $d_{\text{model}} / n_{\text{layer}}$ | 区间标注 |
| :--- | :---: | :--- |
| BLOOM | 205 | |
| T5 v1.1 | 171 | |
| PaLM (540B) | 156 | 甜点区间？（Sweet spot?） |
| GPT-3 / OPT / Mistral / Qwen / OLMo 3 | 128 | 甜点区间？（Sweet spot?） |
| LLaMA / LLaMA-2 | 102 | 甜点区间？（Sweet spot?） |
| Gemma 3 | 87 | 甜点区间？（Sweet spot?） |
| Gemma 4 | 61 | |
| T5 (11B) | 33 | |

图中左侧竖线将 **PaLM (156) 至 Gemma 3 (87)** 标为潜在的“甜点区间”（Sweet spot?），其中 100–130 左右最为密集。

### Slide 45 · 纵横比背后的系统工程考量

![Slide 45：深度扩展的并行与延迟瓶颈](/assets/slides/lec03/slide-45.jpg)

**极深的模型更难并行化，且推理/训练延迟更高。**

页面引用了 Tay et al. (2021) 的核心论述：
> **深度与宽度的极限**（The Limits of Depth vs Width）——我们对上述建议指出一个显而易见的局限：扩展深度存在天然瓶颈，即各层之间 **无法跨机器或跨设备并行**，每一层的计算都必须等待上一层完成。这与扩展宽度截然不同，宽度可以轻松并行切分到成千上万甚至数十万台设备上。在扩展深度的局限内……

下方配图展示了 4 张 GPU（GPU 0 至 GPU 3）分别承载 Layer 0 至 Layer 3 的流水线串行依赖：前向传播必须从 GPU 0 依次串行传递至 GPU 3，反向传播则必须从 GPU 3 依次串行回传至 GPU 0，过深的网络会放大流水线气泡与端到端延迟。

### Slide 46 · 关于纵横比扩展的实证证据

![Slide 46：Kaplan 2020 与 Tay 2021 的纵横比实证图](/assets/slides/lec03/slide-46.jpg)

页面并列展示了两项经典实证研究：
- **左图（Kaplan et al., 2020）**：在 50M（蓝）、274M（橙）、1.5B（绿）三种参数规模下，横轴为纵横比 `Aspect Ratio (d_model / n_layer)`（对数刻度 $10^1$ 至 $10^3$）。图中两条黑线标出了极宽的平坦区间（大约 10 至 300 之间），结论明确写着：“**范围极广的不同架构纵横比都能取得相近的性能**（A wide range of architectures achieve similar performance）”。只有当模型过窄或过宽（如 $>300$）时性能才会明显退化。
- **右图（Tay et al., 2021）**：对比固定基线模型（红圈 `Base`）分别沿宽度 `DM`（DM256 至 DM2K）与深度 `NL`（NL4 至 NL48）扩展时，在 FLOPs 相同条件下对预训练指标 `Negative Log-Perplexity`（上排）与下游任务 `SuperGlue Accuracy`（下排）的影响。圆圈大小代表参数量。结果显示，在中等规模范围内适度加深（DeepNarrow 策略）在下游 SuperGLUE 上具有一定帕累托优势，但在超大规模下需与系统的并行效率权衡。

### Slide 47 · 典型词表大小（Vocabulary Size）

![Slide 47：单语模型与多语/生产系统词表大小对比](/assets/slides/lec03/slide-47.jpg)

对比单语模型与多语/生产级系统的词表规模：

**单语模型**（Monolingual models，30k–50k 词表）：

| Model | Token count |
| :--- | :---: |
| Original transformer | 37,000 |
| GPT | 40,257 |
| GPT-2 / 3 | 50,257 |
| T5 / T5 v1.1 | 32,128 |
| LLaMA | 32,000 |

**多语 / 生产级系统**（Multilingual / production systems，100k–250k 词表）：

| Model | Token count |
| :--- | :---: |
| mT5 | 250,000 |
| PaLM | 256,000 |
| GPT-4 | 100,276 |
| Gemma 4 | 262,144 |
| DeepSeek | 100,000 |
| Qwen 15B | 152,064 |
| Yi | 64,000 |

**总结**：纯单语模型并不需要特别庞大的词表，但多语言及生产级模型必须采用大词表（以保证非英语语言与代码的压缩率）。

### Slide 48 · Dropout 与其他正则化手段

![Slide 48：预训练阶段是否需要正则化的讨论](/assets/slides/lec03/slide-48.jpg)

**预训练阶段我们还需要正则化吗？**

**反对正则化的理由**（Arguments against）：
- 训练数据极其庞大（数万亿 token），远大于模型参数量。
- 优化器（SGD/Adam）通常只对语料做单轮遍历（single pass），模型很难真正死记硬背过拟合。

这些推理听起来都非常合理——但业界在工程实践中究竟是怎么做的？

### Slide 49 · Dropout 与权重衰减（Weight Decay）的工程现状

![Slide 49：主流模型 Dropout 与 Weight Decay 设置对照表](/assets/slides/lec03/slide-49.jpg)

下表统计了代表性模型在预训练阶段的 Dropout 与 Weight Decay 配置：

| Model | Dropout\* | Weight decay |
| :--- | :---: | :---: |
| Original transformer | 0.1 | 0 |
| GPT-2 | 0.1 | 0.1 |
| T5 | 0.1 | 0 |
| GPT-3 | 0.1 | 0.1 |
| T5 v1.1 | 0 | 0 |
| PaLM | 0 | (variable) |
| OPT | 0.1 | 0.1 |
| LLaMA | 0 | 0.1 |
| Qwen 14B | 0.1 | 0.1 |

**趋势观察**：
- 许多早期模型在预训练期间使用了 Dropout（通常为 0.1）。
- 较新的模型（Qwen 是少数例外）基本放弃 Dropout，仅依赖 **权重衰减**（weight decay，通常设为 0.1）。

**表注**（\*）：大多数论文压根不讨论 Dropout。在开源模型中，不提及通常就意味着确实没有使用 Dropout；但在闭源模型中未必如此。

### Slide 50 · 为什么大语言模型仍需要权重衰减？

![Slide 50：Andriushchenko 2023 关于权重衰减与学习率交互的实验图](/assets/slides/lec03/slide-50.jpg)

Andriushchenko et al. (2023) 对大语言模型中的权重衰减给出了颇具启发性的实证发现：

- **左图（Validation loss vs Training loss 散点图）**：对比 $\lambda_{\text{WD}} = 0.0$（红）、$0.1$（绿）、$0.3$（蓝），三种权重衰减下验证损失与训练损失几乎严格重合在同一条对角线上——说明权重衰减的真正作用 **并非控制过拟合**（It's not to control overfitting）。
- **中图（`10× cosine LR decay`）与右图（`Constant LR`）**：展示 10,000 至 60,000 步的训练损失曲线（实线为常规权重 $w_t$，虚线为中途骤降至极小学习率 `tiny LR` 后的轨迹）。
  - 在余弦学习率衰减（cosine schedule）下，前期较大 $\lambda_{\text{WD}}$（蓝、绿线）训练损失反而高于 $\lambda_{\text{WD}} = 0.0$（红线），但在后期学习率衰减阶段，带权重衰减的模型实现反超并收敛到更低的训练损失！
  - 在恒定学习率（Constant LR）下，较高权重衰减的损失全程偏高，只有将学习率压到极小（虚线）时损失才会迅速跌落。

**核心结论**：权重衰减在 LLM 预训练中是与 **学习率调度**（尤其是余弦退火 cosine schedule）相互作用，通过调控有效步长与优化动力学来降低最终训练损失，而非传统意义上的防过拟合。

### Slide 51 · 超参数部分小结

![Slide 51：超参数工程规律总结](/assets/slides/lec03/slide-51.jpg)

右侧附有 2017–2025 年模型在 MLP factor、Aspect ratio ($d/\text{layer}$)、weight decay 与 drop_rate 四列的数据总表，左侧提炼四点结论：

- **前馈维度**（Feedforward）：4 倍经验律（GLU 变体为 $8/3$ 倍）是行业标准，并有一定实证依据支持。
- **注意力头维度**（Head dim）：`Head dim * Num head = D model` 是通行标准，但实际上缺乏充分的消融验证。
- **纵横比**（Aspect ratio）：优良取值区间很宽（100–200 均可）；最终取值主要由系统并行与延迟约束决定。
- **正则化**（Regularization）：实践中仍会对语言模型做“正则化”（权重衰减），但它的核心作用体现在 **优化动力学**（optimization dynamics）而非防止过拟合。

---

## 五、大规模训练稳定性技巧

### Slide 52 · 训练稳定性技巧：警惕损失尖峰

![Slide 52：OLMo 0424 与 OLMo 2 1124 训练损失与梯度范数对比](/assets/slides/lec03/slide-52.jpg)

**近期业界高度关注稳定训练（stable training）。**

配图对比了 `OLMo 0424 7B`（蓝色曲线）与 `OLMo 2 1124 7B`（橙色曲线）在 0 至 600,000 步期间的训练动态：
- **上图（Training loss）**：蓝色曲线虽然整体略低，但在整个训练周期中频繁爆发刺穿坐标顶部的剧烈损失尖峰（loss spikes）；橙色曲线则全程极其平滑，几乎没有尖峰。
- **下图（L2 norm of the gradient）**：蓝色曲线的梯度 L2 范数充斥着密密麻麻的剧烈毛刺（频繁飙升超过 3.0）；橙色曲线稳定贴近 0.1–0.2 底部平稳运行。

**忠告**：千万不要训练出像蓝色曲线那样的模型！（Don't train models that look like the blue curve!）

### Slide 53 · 不稳定问题出在哪里？当心 Softmax！

![Slide 53：Transformer 中的两处 Softmax 风险点](/assets/slides/lec03/slide-53.jpg)

**Softmax 是数值不稳定的重灾区**——因为其中包含指数运算（exponentials）以及归一化分母的除法（division by zero / 溢出风险）。

下方配图再次展示了现代 Decoder-only Transformer 的宏观堆叠与单层 Block 结构，隐含指出全模型中最关键的两处 Softmax 瓶颈：
1. 顶层输出端（`Linear (Output Embedding)` 之后的 **输出 Softmax**）。
2. 每个 Block 内部（`Causal Multi-Head Self-Attention` 内部的 **注意力 Softmax**）。

### Slide 54 · 输出 Softmax 稳定性：Z-Loss

![Slide 54：Z-Loss 数学推导与 PaLM 摘录](/assets/slides/lec03/slide-54.jpg)

回顾输出端 Softmax 的对数概率计算（引自 Devlin et al., 2014）：

$$\log(P(x)) = \log\!\left(\frac{e^{U_r(x)}}{Z(x)}\right) = U_r(x) - \log(Z(x)), \qquad Z(x) = \sum_{r'=1}^{|V|} e^{U_{r'}(x)}$$

由于 Softmax 具有平移不变性，logits 整体漂移并不会改变概率分布，但会导致配分函数对数 $\log(Z(x))$ 无限膨胀并引发数值溢出。通过在目标函数中加入对 $\log^2(Z(x))$ 的惩罚项即可将其锚定在 0 附近：

$$L = \sum_i \left[\log(P(x_i)) - \alpha(\log(Z(x_i)) - 0)^2\right] = \sum_i \left[\log(P(x_i)) - \alpha \log^2(Z(x_i))\right]$$

**这一技巧对稳定性非常有效！PaLM 就使用了 Z-Loss。** 图中摘录 PaLM 原文：
> 我们额外引入了一个辅助损失 $z\_loss = 10^{-4} \cdot \log^2 Z$，以鼓励 Softmax 归一化常数 $\log(Z)$ 保持接近 0，我们发现这显著提升了训练稳定性。

**其他采用案例**（Other examples）：**Baichuan 2**（2023）、**DCLM**（2024）、**OLMo 2**（2025）、**OLMo 3**（2025）。

### Slide 55 · 注意力 Softmax 稳定性：QK-Norm

![Slide 55：QK-Norm 结构图与梗图](/assets/slides/lec03/slide-55.jpg)

**核心做法**：在将 Query 和 Key 送入注意力 Softmax 运算之前，分别对 Query 和 Key 施加 LayerNorm（或 RMSNorm）。

背景为多头注意力引入 QK-Norm 的结构框图（Dehghani et al., 2023，在 `QKV` 投影与点积注意力之间额外插入归一化模块），正中叠加了一张经典的深度学习梗图：“**STACK MORE LAYER Norms**”（多叠点 LayerNorm 就对了！）。

- **其他采用案例**（Other examples）：**DCLM、OLMo 2、Gemma 2、Qwen 3、OLMo 3、Gemma 4**。
- **起源**：最早源自视觉与多模态大模型（Dehghani et al., 2023 / ViT-22B、Idefics、Chameleon）。

### Slide 56 · Logit 软截断（Logit Soft-Capping）

![Slide 56：Gemma 2 Logit 软截断公式与困惑度消融表](/assets/slides/lec03/slide-56.jpg)

通过 $\tanh$ 函数将 logits 平滑截断到某个最大幅值区间内。图中摘录自 Gemma 2 技术报告：

> **Logit 软截断**（Logit soft-capping）。我们在每个注意力层以及最终输出层对 logits 进行截断（Bello et al., 2016），使 logits 的取值始终保持在 $-\text{soft\_cap}$ 与 $+\text{soft\_cap}$ 之间。具体使用如下函数：
> $$\text{logits} \leftarrow \text{soft\_cap} \cdot \tanh(\text{logits} / \text{soft\_cap})$$
> 我们将自注意力层的 `soft_cap` 参数设为 **50.0**，将最终输出层的 `soft_cap` 参数设为 **30.0**。

**权衡**：该方法能有效阻止 logits 爆炸，但也可能带来模型效果（或硬件融合算子如 FlashAttention 的）性能隐患？

底部展示的表 4（`Table 4: Models perplexity with confidence interval ±0.1 at 95% level`）对比了不同稳定性手段下的验证集困惑度（越低越好）：

| 配置 | bf16 baseline | `soft_cap` | `QKV_norm` | `QK_norm_cap` | `QK_norm` | `QK_FC_norm` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Perplexity | 11.19 | 11.24 | 10.85 | 11.00 | **10.84** | 10.87 |

可见单独使用 `soft_cap` 略差于基线（11.24 vs 11.19），而 `QK_norm` 不仅稳定训练，还将困惑度显著改善至 10.84。

---

## 六、注意力机制优化：MQA、GQA 与混合稀疏注意力

### Slide 57 · 注意力头的演进路线

![Slide 57：注意力头优化的三大方向](/assets/slides/lec03/slide-57.jpg)

绝大多数模型几乎不会大改多头注意力的主体结构，仅存在以下几类重要演进分支：
- **GQA / MQA**：通过减少 KV 头数量来大幅降低推理显存与带宽成本。
- **稀疏注意力或滑动窗口注意力**（Sparse or sliding window attention，如 GPT-4 / Mistral）：限制注意力连接模式，降低长上下文计算开销。
- **前沿状态空间模型与混合架构**（Exotic SSM stuff，如 Jamba、Falcon 3、Qwen 3.5 等）：将在下一讲展开！

### Slide 58 · GQA / MQA：分析标准注意力的计算与访存成本

![Slide 58：标准多头注意力的算力、访存与算术强度分析](/assets/slides/lec03/slide-58.jpg)

先分析标准批量训练/预填充阶段多头自注意力的计算与显存访问开销（以 3 头为例的矩阵乘法图示：$XQ \cdot K^T X^T \in \mathbb{R}^{3 \times n \times n}$，经 `softmax` 后与 $XV$ 相乘，再经输出投影矩阵 $P$ 混合为 $\text{output} \in \mathbb{R}^{n \times d}$）：

符号定义：
- $d$ = 隐藏维度（hidden dim）
- $b$ = 批大小（batch）
- $n$ = 序列长度（length，设 $n < d$）
- $h$ = 注意力头数（heads）
- $k$ = 单头维度（head dim，$k = d/h$）

**复杂度汇总**：
- **总算术运算量**（Total arithmetic operations）：$O(bnd^2)$
- **总显存访问量**（Total memory accesses）：$O(\underbrace{bnd}_{X} + \underbrace{bhn^2}_{\text{softmax}} + \underbrace{d^2}_{\text{projection}})$
- **算术强度**（Arithmetic intensity = compute / memory）：
  $$O\!\left(\left(\frac{1}{k} + \frac{1}{bn}\right)^{-1}\right)$$

在批量训练模式下，算术强度很高——我们可以轻松让 GPU 保持满载计算状态。

### Slide 59 · 增量文本生成与 KV Cache

![Slide 59：自回归增量解码与 KV Cache 示意图](/assets/slides/lec03/slide-59.jpg)

**但在自回归增量生成文本（incremental generation）时情况如何？**
- **核心区别**：生成过程无法在时间维上并行——必须逐个 token 顺序生成（step by step）。
- 在这种场景下，我们需要借助 **KV Cache** 增量地复用历史键/值张量并逐步更新注意力计算。

配图展示了 Step 1 中 `Without cache` 与 `With cache` 的矩阵维度对照（动画来源：`https://medium.com/@joaolages/kv-caching-explained-276520203249`）：查询向量 $Q$ 形状为 `(1, emb_size)`，与转置后的 $K^T$ `(emb_size, 1)` 相乘得注意力分数 `(1, 1)`，再乘以 $V$ `(1, emb_size)` 得到输出 `(1, emb_size)`；随着后续步数增长，历史 Key 与 Value 将直接从缓存（紫色标记）读取而无需重算。

### Slide 60 · 增量解码的算术强度瓶颈

![Slide 60：增量解码阶段的算术强度恶化分析](/assets/slides/lec03/slide-60.jpg)

**增量生成（逐 token 解码，生成长度为 $n$ 的序列累计开销）的算术强度是多少？**

- **总算术运算量**：$O(bnd^2)$
- **总显存访问量**：$O(\underbrace{bn^2d}_{K, V} + \underbrace{nd^2}_{\text{projection}})$（每生成一个新 token，都必须重新从显存读取所有历史 KV Cache 以及整套投影权重矩阵！）
- **算术强度**：
  $$O\!\left(\left(\frac{n}{d} + \frac{1}{b}\right)^{-1}\right)$$

**严峻瓶颈**：算术强度极差！要让 GPU 算力跑满，必须同时满足超大 batch（大 $b$）配合极短序列长度（小 $n$），或极大的模型维度（大 $d$）。

**有没有办法绕开这一限制？** 其中的 $n/d$ 项（来自 KV Cache 访存）非常难以直接压缩。

### Slide 61 · MQA：减少 Key/Value 的头维度

![Slide 61：Multi-Query Attention 结构与算术强度改善](/assets/slides/lec03/slide-61.jpg)

**核心思想**（Key idea）：保留多个独立的 Query 头，但 **所有头共享同一份 Key 和 Value**（仅保留 1 组 KV 头维度）。

配图（引自 `https://blog.fireworks.ai/multi-query-attention-is-all-you-need-db072e758055`）展示了 MQA 的推理数据流：输入序列经 `QKV projection + split` 生成多份独立的 `Q (per head)`，以及单份共享的 `K (shared)` 与 `V (shared)`；当前 token 的共享 K/V 追加写入 `K Cache` 与 `V Cache`，再通过广播（`broadcast`）同时供给所有头的 `Dot product attention (per head)`，最后汇合进行输出投影。

**收益**：需要在显存与计算单元之间反复搬运的 KV Cache 数据量急剧缩小为原来的 $1/h$：
- **总显存访问量**：$O(bnd + bn^2k + nd^2)$
- **算术强度**：
  $$O\!\left(\left(\frac{1}{d} + \frac{n}{dh} + \frac{1}{b}\right)^{-1}\right)$$
其中瓶颈项从 $\frac{n}{d}$ 大幅缩小为 $\frac{n}{dh}$！

### Slide 62 · 进一步扩展：分组查询注意力（GQA）与 MLA

![Slide 62：MHA、GQA 与 MQA 结构对比](/assets/slides/lec03/slide-62.jpg)

**核心思想**：不必一步到位压缩到仅剩 1 组 KV——可以折中保留较少数量的 KV 组（Grouped-Query Attention, GQA）。

图示并列对比了三种注意力结构（图中均以 8 个 Query 头为例）：
- **Multi-head（MHA）**：8 个 Query 对应 8 个 Key、8 个 Value（一对一）。
- **Grouped-query（GQA）**：8 个 Query 分为 4 组，每 2 个 Query 共享 1 组 Key/Value。
- **Multi-query（MQA）**：全部 8 个 Query 共享 1 组 Key/Value。

**工程价值**：GQA 提供了一个简洁直观的旋钮（KV 与 Q 的比例），用于在模型表达能力与推理访存效率之间灵活权衡。

**更近期的前沿进展**（More recently）：DeepSeek-V2 提出的 **多头潜在注意力**（MLA, Multi-head Latent Attention），通过低秩联合压缩进一步大幅缩减 KV Cache 体积。

### Slide 63 · MQA 会损害模型效果吗？实验对比

![Slide 63：MQA 与 GQA 效果及推理速度实验对比](/assets/slides/lec03/slide-63.jpg)

**MQA 会带来效果损失吗？有时会的……**

- **左图（Shazeer, 2019 — MQA 存在轻微困惑度上升）**：展示 Table 3（Billion-Word LM Benchmark Results）：

| Attention | $h$ | $d_k, d_v$ | $d_{ff}$ | dev-PPL |
| :--- | :---: | :---: | :---: | :---: |
| multi-head | 8 | 128 | 8192 | **29.9** |
| multi-query | 8 | 128 | 9088 | 30.2 |
| multi-head | 1 | 128 | 9984 | 31.2 |
| multi-head | 2 | 64 | 9984 | 31.1 |
| multi-head | 4 | 32 | 9984 | 31.0 |
| multi-head | 8 | 16 | 9984 | 30.9 |

在等参数量补偿 $d_{ff}$ 后，MQA（30.2）相比标准 MHA（29.9）仅有 0.3 的轻微 PPL 损失，且显著优于同等 KV 维度的窄头 MHA（30.9–31.2）。

- **右图（Ainslie et al., 2023 — GQA 几乎零损失）**：
  - 上图（Performance vs Time per sample (ms)）：`GQA-XXL` 的下游任务表现（约 47.1）几乎追平 `MHA-XXL`（约 47.2），同时单样本推理耗时从 ~1.5 ms 骤降至 ~0.3 ms，几乎与 `MQA-XXL`（~0.25 ms，表现 ~46.6）一样快。
  - 下图（Time per sample (s) vs GQA groups）：当 KV 组数设为 1、4、8、16 时，GQA 的推理延迟几乎贴合橙色虚线的 MQA 底部（约 0.5 s）；直到组数增加到 32 和 64（退化为 MHA）时，耗时才陡增至 ~2.5 s。

### Slide 64 · 稀疏注意力与滑动窗口注意力

![Slide 64：Child et al. 2019 稀疏注意力连接模式](/assets/slides/lec03/slide-64.jpg)

**关注整个上下文的计算代价极其高昂（序列长度的平方级 $O(n^2)$）。**

因此可以构造稀疏/结构化注意力模式，在表达能力与运行速度之间做权衡（应用于 **GPT-3、gpt-oss、Gemma 4** 等模型）。

配图引自 Child et al. (2019)，对比三种因果注意力掩码矩阵（上方小方格为二维图像感受野示意，下方为序列级下三角注意力连接矩阵）：
- **(a) Transformer**：稠密全因果注意力，每个位置关注此前所有位置。
- **(b) Sparse Transformer (strided)**：局部滑动窗口 + 跨步（strided）周期性远距连接。
- **(c) Sparse Transformer (fixed)**：局部块内注意力 + 固定汇总位置（fixed summary positions）的全局列连接。

### Slide 65 · 当前标准技巧：交替排布全注意力与局部/长程注意力

![Slide 65：Cohere Command A 的 3:1 混合注意力架构](/assets/slides/lec03/slide-65.jpg)

以 **Cohere Command A** 为例——**每 4 层安排 1 层全注意力**（Every 4th layer is a full attention，SWA 与 Full 呈 3:1 交替）：

配图详述了 Command A 的完整架构：
- **Tokenizer**：多语种 255,000 词表，包含对话轮次与工具调用专用 token；输入与输出嵌入权重共享（Shared input and output embeddings）。
- **Transformer Block 1 / 2 / 3（SWA 层）**：并行块结构，包含 `Sliding Window Self-Attention`（采用 GQA + RoPE 位置编码）与 `MLP`（SwiGLU 激活、无偏置项）。
- **Transformer Block 4（Full 层）**：并行块结构，包含 `Full Self-Attention`（采用 GQA + **无位置编码 NoPE**）与 `MLP`（SwiGLU 激活、无偏置项）。

**核心协同机制**：通过 **NoPE 全注意力层** 捕捉长程依赖（Long-range info via NoPE），通过 **RoPE + 滑动窗口注意力（SWA）** 捕捉短程局部信息（short-range info via RoPE + SWA）。

**其他采用混合交替注意力的模型**：**LLaMA 4、Gemma 3、Gemma 4**，以及采用 **SWA + 全层 RoPE** 的 **OLMo 3**。

### Slide 66 · 交替混合注意力的最新工业界案例

![Slide 66：Gemma 4、OLMo 3 与 Qwen 3.5 / Qwen 3 Next 混合架构对比](/assets/slides/lec03/slide-66.jpg)

页面并列展示了 2025–2026 年三大代表性模型的混合注意力工程实现（参考链接：`https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-gemma-4`）：

- **左图：Gemma 4**
  - 采用 **4:1 交替模式**（每 4 层 `Local Attention` 滑动窗口注意力后接 1 层 `Global Attention`），且 **最后一层恒定为 Global Attention**。
  - Global Attention 层具有三项独特优化：仅旋转部分高频维度的 **p-RoPE**、**Keys = Values**（共享 K/V 投影，每 8 个 Query 共享 1 个 Key），以及全局注意力层维度翻倍（`dimensionality x2`）。

- **中表：OLMo 3 核心配置**

| 配置项 | 取值 |
| :--- | :--- |
| Gradient clipping | `1.0` |
| Z-loss weight | $10^{-5}$ |
| Weight decay on embeddings | `No` |
| Sliding window attention | 3/4 的层采用；窗口长度 `4,096 tokens` |
| RoPE scaling | 仅在全注意力层使用 `YaRN` |
| RoPE $\theta$ | $5 \cdot 10^5$ |
| Layer norm applied to | `Outputs`（非残差分支输出端 Post-Norm） |

- **右图：Qwen 3.5 / Qwen 3 Next**
  - 采用 **3:1 线性注意力与门控全注意力混合堆叠**，全部搭配 `Zero-Centered RMSNorm` 与 `Mixture of Experts`（MoE）：
    - **3× Gated DeltaNet 块**：线性投影生成 $q, k, v, \alpha, \beta$ 及 SiLU 输出门控；$q, k$ 经一维短卷积（Conv）与 L2 归一化后进入 `Gated Delta Rule` 线性递推状态更新，再经 Zero-Centered RMSNorm 与 SiLU 门控相乘输出。
    - **1× Gated Attention 块**：线性投影生成 $q, k, v$ 及 Sigmoid 输出门控；$q, k$ 经 Zero-Centered RMSNorm 与 `Partial RoPE` 后执行标准 `Scaled Dot Product Attention`，输出与 Sigmoid 门控相乘后经线性层映射。

### Slide 67 · 全讲回顾与总结

![Slide 67：全讲回顾与主流大模型架构总表](/assets/slides/lec03/slide-67.jpg)

**核心结论**：现代各大语言模型在 Transformer 架构与超参数（Pre-Norm/非残差 Norm、RMSNorm、无偏置、SwiGLU/GeGLU、4 倍或 $8/3$ 倍前馈比、GQA、QK-Norm / Z-Loss、100–200 纵横比等）的诸多核心维度上已经高度趋同。

**当下最主要的差异点在哪里？**
- **位置编码**（Position embeddings，如 RoPE、p-RoPE、NoPE 混合与长上下文缩放策略）
- **激活函数**（Activations，如 SwiGLU、GeGLU、Squared ReLU 等）
- **分词与词表设计**（Tokenization，单语小词表 vs 多语/代码大词表）

页面中央展示了贯穿全讲的 2017–2026 年数十款主流大模型架构与超参数完整总对照表，作为全讲工程规律的全景收束。
