本讲由 Tatsunori Hashimoto 主讲，共 67 页幻灯片（`lecture_03.pdf`），系统梳理现代大语言模型（LLM）在**基础架构演进、经验超参数规律、训练数值稳定性技巧以及注意力推理带宽优化**四大维度上的工程共识与前沿分歧。全文严格按原始幻灯片顺序（`Slide 01` 至 `Slide 67`）逐页呈现原图与完整中文精译。

## 课程导入与现代架构全景（Slide 01 – Slide 09）

### Slide 01：课程标题

![Slide 01](/assets/slides/lec03/slide-01.jpg)

**Lecture 3 — CS336（Tatsu H）：关于语言模型架构与超参数那些你本不想知道的一切（Everything you didn't want to know about LM architecture and hyperparameters）。**

---

### Slide 02：本讲大纲与目标

![Slide 02](/assets/slides/lec03/slide-02.jpg)

**大纲与目标：**
- **快速回顾现代 Transformer**（即你在作业中亲手实现的主流结构）。
- **大多数大语言模型在哪些设计上高度趋同？**
- **架构与训练流程中有哪些常见变体？**

**今日核心理念**：最好的学习方式是亲自动手实践（hands-on experience）；退而求其次的最好方式，则是从他人的大规模实验经验中系统归纳规律。

---

### Slide 03：起点——“原始”Transformer（2017）

![Slide 03](/assets/slides/lec03/slide-03.jpg)

回顾标准原始 Transformer（Vaswani et al., 2017）的默认架构选择（左图为经典 Encoder-Decoder 结构框图）：
- **位置编码（Position embedding）**：正弦与余弦绝对位置编码（直接加到输入嵌入上）：
  $$PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$
- **前馈网络（FFN）**：两层全连接配 ReLU 激活与偏置项：
  $$\mathrm{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$
- **归一化方式（Norm type）**：残差连接之后的后归一化（**Post-Norm**），采用标准 **LayerNorm**。

---

### Slide 04：你在作业中实现的现代简洁变体

![Slide 04](/assets/slides/lec03/slide-04.jpg)

相比 2017 年原始结构，CS336 Assignment 1 中实现的现代 Decoder-only Transformer（左图为整体堆叠与单层 Block 内部数据流，输入输出张量形状为 `(batch_size, seq_len, d_model)`）存在四项核心差异：
- **Pre-Norm**：归一化层（Norm）置于注意力/FFN 子模块之前，使主残差通路保持无阻碍的恒等映射。
- **旋转位置编码（RoPE）**：在注意力计算中对 Query/Key 施加旋转位置编码，而非在底部加性注入。
- **SwiGLU 激活**：前馈层使用门控激活 **SwiGLU**，取代 ReLU。
- **无偏置项（No bias）**：所有线性层（以及归一化层）均移除常数偏置（bias）项。

**核心问题**：我们为何选择这些设计？你在自己的模型中又该如何取舍？

---

### Slide 05：2024–2025 年稠密模型百花齐放

![Slide 05](/assets/slides/lec03/slide-05.jpg)

**我们该如何看待层出不穷的架构？** 仅在 2024–2025 年间，业界就发布了大量开源模型技术报告（图中展示包括 Meta *The Llama 3 Herd of Models*、Falcon2-11B、Microsoft Phi-3、NVIDIA Nemotron-4 340B、Reka Core/Flash/Edge、上海人工智能实验室 InternLM2、阿里 Qwen、Google DeepMind Gemma 2、HuggingFace SmolLM 等技术报告）。

仅稠密（dense）模型的新发布就超过 **19** 个系列，其中许多都在核心架构上做了微调。

---

### Slide 06：2025–2026 年前沿大模型持续涌现

![Slide 06](/assets/slides/lec03/slide-06.jpg)

**今年应该不会再有那么多 LLM 了吧？事实并非如此。** 图中展示了 2025–2026 年密集发布的新一代模型与技术报告：
- OpenAI `gpt-oss`（`gpt-oss-120b` 与 `gpt-oss-20b`，2025 年 8 月发布）
- Meta **Llama 4**（Behemoth、Maverick、Scout）
- **DeepSeek-V3.2**、**MiniMax-M1**（闪电注意力加速测试时扩展）、**MiniMax M2 & Agent**
- **Kimi K2**（Open Agentic Intelligence）、**GLM-4.7**、**Step-3**（面向低成本解码的模型-系统协同设计）
- **NVIDIA Nemotron 3**、**IBM Granite 4.0** 混合架构、**Liquid LFM**、**Mistral**、**ERNIE 4.5**、**Intern-S1** 等。

---

### Slide 07：从稠密架构实证数据中提炼规律

![Slide 07](/assets/slides/lec03/slide-07.jpg)

**让我们直接观察稠密模型架构的数据**，从现有众多模型与消融论文中汲取经验。左侧展示了一张横向对比数十款主流稠密 LLM（涵盖 2017 年 Original Transformer、2020 年 GPT-3/T5、2022 年 PaLM/Chinchilla/OPT/BLOOM、2023 年 LLaMA/Mistral/Baichuan 2，直至 2025–2026 年 OLMo 2/3、Qwen 2/3、Command A、Gemma 3/4、SmolLM2、LFM 2.5、Ministral 3）的架构特征总表，涵盖词表大小、Norm 类型、串/并行层、Pre-Norm、位置编码、激活函数、其他技巧、MLP 倍率、头数与隐藏维等字段。

我们将逐一剖析这些核心架构与超参数变体：
- 这些模型在哪些地方**高度一致**？
- 哪些组件仍然存在**设计分歧**？
- 我们能从中总结出怎样的工程指导原则？

---

### Slide 08：本讲核心议题路线图

![Slide 08](/assets/slides/lec03/slide-08.jpg)

**本讲将覆盖以下三大板块：**
1. **常见架构变体（Common architecture variations）**：
   - 激活函数与前馈网络（FFN）
   - 注意力机制变体（Attention variants）
   - 位置编码（Position embeddings）
2. **重要与不重要的超参数（Hyperparameters that do or don't matter）**：
   - 前馈层维度 `ff_dim` 应该多大？多头维度的和是否必须等于 `model_dim`？
   - 词表（vocab）应该设多大？
3. **训练稳定性技巧（Stability tricks）**。

---

### Slide 09：架构变体的宏观视角

![Slide 09](/assets/slides/lec03/slide-09.jpg)

**聚焦核心架构表（左图为架构总表局部放大，按时间从上至下排列）的高层观察：**
- **“LLaMA 式（LLaMA-like）”架构占据绝对统治地位**：Pre-Norm + RMSNorm + SwiGLU + RoPE + 串行块已成为业界事实基准。
- **近年演进新趋势**：逐步引入 **QK-Norm**（抑制注意力对数溢出）与 **混合注意力（Hybrid attention，如滑动窗口 SWA 与全注意力交替）**。

---

## 归一化、无偏置、激活函数与并行层（Slide 10 – Slide 29）

### Slide 10：Pre-Norm 与 Post-Norm——业界唯一完全达成共识的设计

![Slide 10](/assets/slides/lec03/slide-10.jpg)

**Pre-vs-Post Norm：2024 年所有模型唯一完全达成共识的组件**（图与公式引自 Xiong et al., 2020）。
- 左侧对比图与右侧计算公式清晰揭示了两者的本质区别：
  - **Post-LN Transformer**（主干灰色残差流上直接串联 LayerNorm）：
    $$x_{l,i}^{\text{post},1} = \mathrm{MultiHeadAtt}(x_{l,i}^{\text{post}}, [x_{l,1}^{\text{post}},\dots,x_{l,n}^{\text{post}}])$$
    $$x_{l,i}^{\text{post},2} = x_{l,i}^{\text{post}} + x_{l,i}^{\text{post},1}, \quad x_{l,i}^{\text{post},3} = \mathrm{LayerNorm}(x_{l,i}^{\text{post},2})$$
    $$x_{l,i}^{\text{post},4} = \mathrm{ReLU}(x_{l,i}^{\text{post},3}W^{1,l} + b^{1,l})W^{2,l} + b^{2,l}$$
    $$x_{l,i}^{\text{post},5} = x_{l,i}^{\text{post},3} + x_{l,i}^{\text{post},4}, \quad x_{l+1,i}^{\text{post}} = \mathrm{LayerNorm}(x_{l,i}^{\text{post},5})$$
  - **Pre-LN Transformer**（LayerNorm 移出主残差流，仅作用在分支输入上，并在最后一层输出后补一次 Final LayerNorm）：
    $$x_{l,i}^{\text{pre},1} = \mathrm{LayerNorm}(x_{l,i}^{\text{pre}}), \quad x_{l,i}^{\text{pre},2} = \mathrm{MultiHeadAtt}(x_{l,i}^{\text{pre},1}, [x_{l,1}^{\text{pre},1},\dots,x_{l,n}^{\text{pre},1}])$$
    $$x_{l,i}^{\text{pre},3} = x_{l,i}^{\text{pre}} + x_{l,i}^{\text{pre},2}, \quad x_{l,i}^{\text{pre},4} = \mathrm{LayerNorm}(x_{l,i}^{\text{pre},3})$$
    $$x_{l,i}^{\text{pre},5} = \mathrm{ReLU}(x_{l,i}^{\text{pre},4}W^{1,l} + b^{1,l})W^{2,l} + b^{2,l}, \quad x_{l+1,i}^{\text{pre}} = x_{l,i}^{\text{pre},5} + x_{l,i}^{\text{pre},3}$$
    $$\text{Final LayerNorm: } x_{\text{Final}, i}^{\text{pre}} \leftarrow \mathrm{LayerNorm}(x_{L+1, i}^{\text{pre}})$$
- 将 LayerNorm 放在不干扰主残差信号通路的位置（如右图所示，幻灯片文字笔误注为左图，实指从残差主干移出的分支前结构）。
- **几乎所有现代语言模型都采用 Pre-Norm**（早期 BERT 曾使用 Post-Norm）。一个颇具趣味的例外是 **OPT-350M**（至今原因不明地保留了 Post-Norm）。

---

### Slide 11：Pre-Norm vs Post-Norm 的实验数据

![Slide 11](/assets/slides/lec03/slide-11.jpg)

实证曲线来自两篇经典研究：
- **左图（Salazar & Nguyen, 2019，英越翻译开发集 BLEU 曲线）**：对比 `PostNorm+LayerNorm` 与多种 `PreNorm` 变体（含 ScaleNorm/FixNorm 及无 Warmup 配置）。Pre-Norm 在收敛速度与最终 BLEU 上均显著优于 Post-Norm，且在移除学习率 Warmup 后依然稳定收敛。
- **右图（Xiong et al., 2020）**：
  - (a)/(b) IWSLT 验证集 Loss 与 BLEU 曲线：`Pre-LN (Adam/RAdam w/o warm-up)` 在第 1–9 个 epoch 下降速度大幅领先于必须依赖 Warmup 的 `Post-LN (Adam w/ warm-up)`，而无 Warmup 的 `Post-LN (RAdam w/o warm-up)` 表现最差。
  - 下图 BERT 预训练验证集 Loss 曲线：在 100k–900k 步全程中，橙色 `Pre-LN` 曲线始终显著低于蓝色 `Post-LN` 曲线。

---

### Slide 12：为什么 Pre-Norm 更稳定？——梯度衰减与梯度尖峰

![Slide 12](/assets/slides/lec03/slide-12.jpg)

两种核心机理解释：
1. **梯度衰减与跨层失衡（Gradient attenuation, Xiong et al., 2020）**：左图展示了 6 层网络 FFN 子层权重 $W^1$ 在不同层之间的梯度期望幅值。在初始化阶段（橙色柱），**Post-LN 的梯度从第 6 层到第 1 层剧烈衰减**（顶层超过 1.2，底层接近 0.05），而在 Warmup 之后（绿色柱）整体梯度被大幅压扁；相比之下，**Pre-LN（蓝色柱）在所有层（Layer 1–6）上的梯度期望几乎完全均匀（约 0.2）**。
2. **梯度尖峰（Gradient spikes, Salazar & Nguyen, 2019）**：右图为全局梯度范数（Global norm，对数坐标）随迭代步数的变化曲线。紫色虚线 `PostNorm+LayerNorm` 在整个训练过程频繁爆发剧烈的梯度尖峰（高达 $10^{2.8}$），而红色 `PreNorm+LayerNorm` 曲线始终平滑稳定地保持在低位。
- **最初宣称的优势**：可以完全省去学习率 Warmup。
- **当今工程意义**：为超大规模深层网络提供训练稳定性，并允许使用**更大的学习率**。

---

### Slide 13：新动向——“双重”归一化与非残差 Post-Norm

![Slide 13](/assets/slides/lec03/slide-13.jpg)

**既然把 LayerNorm 串联进主残差流会导致问题……那为什么不把 Post-Norm 放在残差流之外（分支内部末尾）？**
- 图中对比了两种“非残差流内 Post-Norm”变体：
  - **左图（仅分支后置非残差 Post-Norm）**，注：图中左侧实际上绘制的是传统残差流上加 Norm，而右侧绘制的是 **Pre-Norm + 分支输出 Post-Norm（即 Sandwich Norm / Double Norm）**——在分支进入 `Multi-Head Attention` / `FFN` 前先做一次 Norm，在分支输出汇入残差 `addition` 前再做一次 Norm，确保主残差灰柱上只有纯粹的加法 `addition`。
- **近期代表模型**：**Grok**、**Gemma 2** 采用上述双重非残差归一化（Sandwich Norm）；**OLMo 2** 则**仅**使用非残差流内的 Post-Norm（分支输出端归一化，不在残差主干上截断）。

---

### Slide 14：LayerNorm 与 RMSNorm 公式对比

![Slide 14](/assets/slides/lec03/slide-14.jpg)

- **原始 Transformer：LayerNorm** — 沿 $d_{\text{model}}$ 维度对均值和方差进行归一化，并引入可学习的缩放 $\gamma$ 与平移偏置 $\beta$：
  $$y = \frac{x - \mathbb{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}} * \gamma + \beta$$
  代表模型：**GPT-1/2/3、OPT、GPT-J、BLOOM**。
- **众多现代语言模型：RMSNorm（Root Mean Square Layer Normalization）** — 不再减去均值，也不添加偏置项 $\beta$：
  $$y = \frac{x}{\sqrt{\|x\|_2^2 + \epsilon}} * \gamma \quad \text{（工程标准写法分母含 }\frac{1}{d_{\text{model}}}\text{，即 }\sqrt{\frac{1}{d_{\text{model}}}\|x\|_2^2 + \epsilon}\text{）}$$
  代表模型：**LLaMA 系列、PaLM、Chinchilla、T5**。

---

### Slide 15：为什么选择 RMSNorm？（传统解释 vs 算力占比现实）

![Slide 15](/assets/slides/lec03/slide-15.jpg)

- **常见流行解释**：RMSNorm 更快（且效果同样好），理由是：
  - 运算量更少（省去了均值计算）；
  - 参数更少（无需存储偏置项 $\beta$）。
- **这一解释站得住脚吗？** 下表引自 Ivanov et al. (2023) 对 Transformer 各类算子 FLOPs 占比的统计：
  | 算子类别（Operator class） | FLOPs 占比（% flop） |
  | :--- | :---: |
  | $\triangle$ 张量收缩（Tensor contraction，即矩阵乘） | **99.80%** |
  | $\square$ 统计归一化（Stat. normalization） | **0.17%** |
  | $\bigcirc$ 逐元素操作（Element-wise） | **0.03%** |
- **反直觉事实**：矩阵乘法占据了绝大多数 FLOPs（和显存权重），归一化算子本身仅占总 FLOPs 的 **0.17%**，从“减少 FLOPs”角度几乎无法解释为什么省掉一次均值计算就能明显提速。

---

### Slide 16：为什么 RMSNorm 真的更快？——FLOPs 不等于运行时间

![Slide 16](/assets/slides/lec03/slide-16.jpg)

**重要教训：FLOPs 绝不等同于实际运行时间（Runtime）！（后续硬件与系统章节将深入探讨。）**
引自 Ivanov et al. (2023) 的完整剖析：
- **算子 FLOPs 与实际运行时间（Runtime）的巨大背离**：
  | 算子类别（Operator class） | % flop | % Runtime |
  | :--- | :---: | :---: |
  | $\triangle$ 张量收缩（Tensor contraction） | **99.80%** | **61.0%** |
  | $\square$ 统计归一化（Stat. normalization） | **0.17%** | **25.5%** |
  | $\bigcirc$ 逐元素操作（Element-wise） | **0.03%** | **13.5%** |
- 右侧算子图以具体数字揭示原因（黑底数字为 FLOPs，白底数字为**算术强度 FLOP-to-memory ratio**）：
  - `MHA`：43G FLOPs，算术强度 **153**（计算密集型）
  - `Dropout`：4M FLOPs，算术强度 **1/3**（访存密集型）
  - `残差加法 (+)`：4M FLOPs，算术强度 **1/3**（访存密集型）
  - `LayerNorm`：29M FLOPs，算术强度 **3.5**（严重受限于内存带宽）
- **结论**：尽管归一化仅占 0.17% 的 FLOPs，却消耗了 **25.5% 的墙钟运行时间**！由于**数据搬运（data movement）**在现代 GPU/TPU 上才是核心瓶颈，减少一次归约遍历与参数读写使 RMSNorm 具有真实可观的端到端加速价值。

---

### Slide 17：RMSNorm 的实证验证（速度与质量双赢）

![Slide 17](/assets/slides/lec03/slide-17.jpg)

**多项研究均观测到 RMSNorm 带来运行速度（甚至出人意料的模型质量）双提升。** 下表引自 Narang et al. (2020)（全部模型固定为 $223\text{M}$ 参数、$11.1\text{T}$ 次运算）：

| Model | Params | Ops | Step/s | Early loss | Final loss | SGLUE | XSum | WebQ | WMT EnDe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vanilla Transformer | $223\text{M}$ | $11.1\text{T}$ | 3.50 | $2.182\pm0.005$ | 1.838 | 71.66 | 17.78 | 23.02 | 26.62 |
| **RMS Norm** | $223\text{M}$ | $11.1\text{T}$ | **3.68** | $2.167\pm0.008$ | **1.821** | **75.45** | **17.94** | **24.07** | **27.14** |
| Rezero | $223\text{M}$ | $11.1\text{T}$ | 3.51 | $2.262\pm0.003$ | 1.939 | 61.69 | 15.64 | 20.90 | 26.37 |
| Rezero + LayerNorm | $223\text{M}$ | $11.1\text{T}$ | 3.26 | $2.223\pm0.006$ | 1.858 | 70.42 | 17.58 | 23.02 | 26.29 |
| Rezero + RMS Norm | $223\text{M}$ | $11.1\text{T}$ | 3.34 | $2.221\pm0.009$ | 1.875 | 70.33 | 17.32 | 23.02 | 26.19 |
| Fixup | $223\text{M}$ | $11.1\text{T}$ | 2.95 | $2.382\pm0.012$ | 2.067 | 58.56 | 14.42 | 23.02 | 26.31 |

可见 **RMS Norm** 不仅将吞吐从 `3.50 step/s` 提升至 `3.68 step/s`（提速约 5.1%），而且在 Final loss、SGLUE、XSum、WebQ、WMT EnDe 上全面超越原生 LayerNorm。

---

### Slide 18：更普遍的趋势——移除所有偏置项（Bias）

![Slide 18](/assets/slides/lec03/slide-18.jpg)

**绝大多数现代 Transformer 已经完全放弃偏置项（bias terms）。**
- **原始 Transformer**：
  $$\mathrm{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$
- **现代主流实现（即使是非门控 FFN）**：
  $$\mathrm{FFN}(x) = \sigma(xW_1)W_2$$
- **核心原因**：与 RMSNorm 相同，主要是为了减少**内存带宽开销**（避免加载/存储向量偏置参数及融合内核复杂性）并提升**优化稳定性**。

---

### Slide 19：归一化与偏置项阶段小结

![Slide 19](/assets/slides/lec03/slide-19.jpg)

**LayerNorm 与偏置项小结：**
- **几乎所有模型都采用非残差流内归一化（通常是 Pre-Norm）**：
  - 核心直觉：完整保留残差连接的恒等梯度通路优势。
  - 实验观察：梯度跨层传播更均衡，梯度尖峰显著减少。
  - 部分近期模型（如 Grok、Gemma 2）在残差支路外部额外增加第二个 Norm。
- **绝大多数模型采用 RMSNorm**：
  - 实践中效果不逊于甚至优于 LayerNorm。
  - 需要搬运的参数更少，能够直接节省实际墙钟训练时间（wallclock time）。
- **普遍移除线性层与归一化层中的偏置项（bias）**，因为其计算/访存性价比不佳。

---

### Slide 20：激活函数大观园

![Slide 20](/assets/slides/lec03/slide-20.jpg)

**琳琅满目的激活函数动物园……**
`ReLU`、`GeLU`、`Swish`、`ELU`、`GLU`、`GeGLU`、`ReGLU`、`SeLU`、`SwiGLU`、`LiGLU`。

这些激活函数究竟是什么？业界实际都在用哪几个？它们对最终性能真的有影响吗？

---

### Slide 21：几种最常见的非门控激活函数

![Slide 21](/assets/slides/lec03/slide-21.jpg)

- **ReLU**：
  $$\mathrm{FF}(x) = \max(0, xW_1)W_2$$
  代表模型：**Original Transformer、T5、Gopher、Chinchilla、OPT**。
- **GeLU（Gaussian Error Linear Unit）**：
  $$\mathrm{FF}(x) = \mathrm{GELU}(xW_1)W_2, \quad \mathrm{GELU}(x) := x\Phi(x)$$
  （其中 $\Phi(x)$ 为标准正态分布累积分布函数，图中展示了 ReLU 在零点的折线与 GeLU 在零点附近平滑微负的曲线形态。）
  代表模型：**GPT-1/2/3、GPT-J、GPT-NeoX、BLOOM**。
- **SwiGLU / GeGLU**（见下一页）：
  代表模型：**LLaMA、PaLM、T5 v1.1，以及 2023 年之后的大多数模型**。

---

### Slide 22：门控激活函数（*GLU）的构造原理

![Slide 22](/assets/slides/lec03/slide-22.jpg)

**门控线性单元（Gated Linear Units, *GLU）修改了前馈层的“前半部分”：**
- 传统两层 ReLU FFN：
  $$\mathrm{FF}(x) = {\color{red}\max(0, xW_1)} W_2$$
- 不再仅仅使用单个“线性变换 + ReLU”，而是用另一个线性投影与之逐元素（entrywise）相乘进行门控调制：
  $${\color{red}\max(0, xW_1)} \rightarrow \max(0, xW_1) \otimes (xV)$$
- 这就得到了门控变体 **ReGLU** —— 注意此处多出了第三个权重矩阵参数 $V$：
  $$\mathrm{FF}_{\mathrm{ReGLU}}(x) = (\max(0, xW_1) \otimes xV)W_2$$

---

### Slide 23：标准前馈层的两大主流门控变体

![Slide 23](/assets/slides/lec03/slide-23.jpg)

- **GeGLU**（基于 GELU 门控）：
  $$\mathrm{FFN}_{\mathrm{GEGLU}}(x, W, V, W_2) = (\mathrm{GELU}(xW) \otimes xV)W_2$$
  代表模型：**T5 v1.1、mT5、LaMDA、Phi-3、Gemma 2、Gemma 3、Gemma 4**。
- **SwiGLU**（基于 Swish 门控，其中 $\mathrm{Swish}_1(x) = x \cdot \mathrm{sigmoid}(x)$，即 SiLU）：
  $$\mathrm{FFN}_{\mathrm{SwiGLU}}(x, W, V, W_2) = (\mathrm{Swish}_1(xW) \otimes xV)W_2$$
  代表模型：**LLaMA 1/2/3、PaLM、Mistral、OLMo，以及 2023 年之后的绝大多数模型**。
- **关键工程注记**：由于多了一个门控投影矩阵（共 3 个大矩阵 $W, V, W_2$），门控模型通常将隐层维度 $d_{\text{ff}}$ 按 **$2/3$** 比例缩小，以保持与传统 2 矩阵 FFN 相同的参数量与 FLOPs。

---

### Slide 24：门控线性单元（*GLU）真的有效吗？（Shazeer 2020）

![Slide 24](/assets/slides/lec03/slide-24.jpg)

**是的，而且增益相当稳定。** 下表引自 Shazeer (2020)《GLU Variants Improve Transformer》在下游评测集上的对比：

| 激活变体 | Score Average | CoLA MCC | SST-2 Acc |
| :--- | :---: | :---: | :---: |
| $\mathrm{FFN}_{\mathrm{ReLU}}$ | 83.80 | 51.32 | 94.04 |
| $\mathrm{FFN}_{\mathrm{GELU}}$ | 83.86 | 53.48 | 94.04 |
| $\mathrm{FFN}_{\mathrm{Swish}}$ | 83.60 | 49.79 | 93.69 |
| $\mathrm{FFN}_{\mathrm{GLU}}$ | 84.20 | 49.16 | 94.27 |
| $\mathrm{FFN}_{\mathrm{GEGLU}}$ | 84.12 | 53.65 | 93.92 |
| $\mathrm{FFN}_{\mathrm{Bilinear}}$ | 83.79 | 51.02 | **94.38** |
| $\mathrm{FFN}_{\mathrm{SwiGLU}}$ | 84.36 | 51.59 | 93.92 |
| $\mathrm{FFN}_{\mathrm{ReGLU}}$ | **84.67** | **56.16** | **94.38** |
| [Raffel et al., 2019] 基线 | 83.28 (std 0.235) | 53.84 (std 1.111) | 92.68 (std 0.569) |

---

### Slide 25：其他研究对门控单元的交叉验证（Narang et al. 2020）

![Slide 25](/assets/slides/lec03/slide-25.jpg)

**是的，其他大规模独立消融研究也印证了 Shazeer (2020) 的结论。** 下表引自 Narang et al. (2020)（全部模型等参数 $223\text{M}$、等算力 $11.1\text{T}$ Ops）：

| Model | Params | Ops | Step/s | Early loss | Final loss | SGLUE | XSum | WebQ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vanilla Transformer | $223\text{M}$ | $11.1\text{T}$ | 3.50 | $2.182\pm0.005$ | 1.838 | 71.66 | 17.78 | 23.02 |
| GeLU | $223\text{M}$ | $11.1\text{T}$ | 3.58 | $2.179\pm0.003$ | 1.838 | **75.79** | **17.86** | **25.13** |
| Swish | $223\text{M}$ | $11.1\text{T}$ | 3.62 | $2.186\pm0.003$ | 1.847 | **73.77** | 17.74 | **24.34** |
| ELU | $223\text{M}$ | $11.1\text{T}$ | 3.56 | $2.270\pm0.007$ | 1.932 | 67.83 | 16.73 | 23.02 |
| GLU | $223\text{M}$ | $11.1\text{T}$ | 3.59 | $2.174\pm0.003$ | **1.814** | **74.20** | **17.42** | 24.34 |
| GeGLU | $223\text{M}$ | $11.1\text{T}$ | 3.55 | $2.130\pm0.006$ | **1.792** | **75.96** | **18.27** | **24.87** |
| ReGLU | $223\text{M}$ | $11.1\text{T}$ | 3.57 | $2.145\pm0.004$ | **1.803** | **76.17** | **18.36** | **24.87** |
| SeLU | $223\text{M}$ | $11.1\text{T}$ | 3.55 | $2.315\pm0.004$ | 1.948 | 68.76 | 16.76 | 22.75 |
| **SwiGLU** | $223\text{M}$ | $11.1\text{T}$ | 3.53 | $2.127\pm0.003$ | **1.789** | **76.00** | **18.20** | **24.34** |
| LiGLU | $223\text{M}$ | $11.1\text{T}$ | 3.59 | $2.149\pm0.005$ | **1.798** | **75.34** | **17.97** | **24.34** |
| Sigmoid | $223\text{M}$ | $11.1\text{T}$ | 3.63 | $2.291\pm0.019$ | 1.867 | **74.31** | 17.51 | 23.02 |
| Softplus | $223\text{M}$ | $11.1\text{T}$ | 3.47 | $2.207\pm0.011$ | 1.850 | **72.45** | 17.65 | **24.34** |

在同等算力与参数预算下，**SwiGLU**（Final loss `1.789`）与 **GeGLU**（Final loss `1.792`）取得最低的预训练损失以及全面领先的下游任务得分。

---

### Slide 26：门控与激活函数小结

![Slide 26](/assets/slides/lec03/slide-26.jpg)

**门控与激活函数要点总结：**
- 不同模型中曾出现大量变体（ReLU、GeLU、*GLU 等）。
- \*GLU 并非训练出可用模型的“绝对必要条件”（例如 GPT-3 仅用 GeLU 同样表现出色），但如今已极少见到不使用门控的模型。
- **少数特例模型**：例如 **Nemotron-4 340B** 使用 **Squared ReLU**（即 $\max(0, x)^2$）。
- **总体实证结论**：大量实验证据一致指向 **SwiGLU / GeGLU** 能带来稳定的性能增益。

---

### Slide 27：串行层 vs 并行层（Serial vs Parallel Layers）

![Slide 27](/assets/slides/lec03/slide-27.jpg)

**常规 Transformer Block 是串行（serial）的**：先经过 Norm + 因果多头自注意力 + 残差相加，再对更新后的表示经过 Norm + 逐位置前馈网络（MLP）+ 残差相加（如中图所示）。

**我们能否将 Transformer Block 中的注意力与 MLP 并行化？**

---

### Slide 28：并行 Transformer 层（Parallel Layers）

![Slide 28](/assets/slides/lec03/slide-28.jpg)

**少数模型（GPT-J、PaLM、GPT-NeoX）采用并行层设计，最早由 GPT-J（Wang & Komatsuzaki, 2021）提出。**
- 图中摘录自 PaLM 论文对并行公式的对比：
  - **标准串行公式**：
    $$y = x + \mathrm{MLP}(\mathrm{LayerNorm}(x + \mathrm{Attention}(\mathrm{LayerNorm}(x))))$$
  - **并行公式**：
    $$y = x + \mathrm{MLP}(\mathrm{LayerNorm}(x)) + \mathrm{Attention}(\mathrm{LayerNorm}(x))$$
- **系统性能收益（PaLM 论文结论）**：
  - 在大规模训练下可带来约 **15% 的训练速度提升**，因为如果实现得当，**LayerNorm 可以共享一次计算**，且 MLP 与 Attention 的输入投影矩阵乘法（$W_{QKV}$ 与 $W_{\text{up}}, W_{\text{gate}}$）可以**融合为一个大矩阵乘（GEMM）**。
  - 消融实验显示在 8B 规模上有轻微质量下降，但在 62B 规模上无质量损失，因此作者外推至 540B 规模应为质量中性。
- **近期采用并行层的模型**：**Cohere Command A**、**Falcon 2 11B**、**Command R+**。

---

### Slide 29：基础架构设计阶段总结

![Slide 29](/assets/slides/lec03/slide-29.jpg)

结合右侧历史模型演进总表（2017–2025），**核心架构四大结论：**
- **Pre-Norm vs Post-Norm**：除 OPT-350M 外，业界几乎全部采用非残差主干归一化（Pre-Norm 或分支外 Post-Norm），且理由充分。
- **LayerNorm vs RMSNorm**：RMSNorm 在访存与运行时间上有明确收益，有时甚至带来更好的模型效果。
- **门控激活（Gating）**：\*GLU（以 SwiGLU/GeGLU 为主）已成为当前共识。
- **串行 vs 并行层**：尽管并行层有吞吐优势，但当今大多数主流模型仍坚持使用**串行层**。

---

## 位置编码与 RoPE 数学原理（Slide 30 – Slide 35）

### Slide 30：位置编码的多样化演进

![Slide 30](/assets/slides/lec03/slide-30.jpg)

位置编码（Position Embeddings）经历了四代演进：
1. **正弦位置编码（Sine embeddings）**：向词嵌入添加固定频率的正弦和余弦波形以实现位置定位：
   $$\mathrm{Embed}(x, i) = v_x + PE_{pos}, \quad PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$
   代表模型：**Original Transformer**。
2. **可学习绝对位置编码（Absolute embeddings）**：直接将位置索引对应的可学习向量加到词嵌入上：
   $$\mathrm{Embed}(x, i) = v_x + u_i$$
   代表模型：**GPT-1/2/3、OPT**。
3. **相对位置偏置/向量（Relative embeddings）**：在注意力计算内部直接加入相对位置向量或偏置：
   $$e_{ij} = \frac{x_i W^Q (x_j W^K + a_{ij}^K)^T}{\sqrt{d_z}}$$
   代表模型：**T5、Gopher、Chinchilla**。
4. **旋转位置编码（RoPE embeddings）**（见后续幻灯片）：
   代表模型：**GPT-J、PaLM、LLaMA，以及 2024 年之后的大多数模型**。

---

### Slide 31：RoPE 的核心思想——为什么需要旋转？

![Slide 31](/assets/slides/lec03/slide-31.jpg)

**高层设计直觉**：理想的相对位置编码函数 $f(x, i)$ 应当满足内积仅依赖于相对位移 $(i - j)$：
$$\langle f(x, i), f(y, j) \rangle = g(x, y, i - j)$$

也就是说，注意力打分函数**只能**依赖词元间的相对位置 $(i - j)$。为什么传统位置编码无法满足这一目标？
- **正弦加性编码（Sine）**：展开内积后会产生大量与绝对位置相关的交叉项（cross-terms）：
  $$\langle \mathrm{Embed}(x, i), \mathrm{Embed}(y, j) \rangle = \langle v_x, v_y \rangle + \langle PE_i, v_y \rangle + \langle v_x, PE_j \rangle + \langle PE_i, PE_j \rangle$$
  其中 $\langle PE_i, v_y \rangle$ 等交叉项破坏了纯粹的相对位置不变性。
- **可学习绝对编码（Absolute）**：显然不具备相对位置不变性。
- **传统相对位置编码（Relative）**：公式 $e_{ij} = \frac{x_i W^Q (x_j W^K + a_{ij}^K)^T}{\sqrt{d_z}}$ **不再是一个纯内积形式**（破坏了标准向量内积结构，且难以直接适配某些高效注意力核与向量检索优化）。

---

### Slide 32：用几何旋转实现绝对位置不变性

![Slide 32](/assets/slides/lec03/slide-32.jpg)

**如何解决上述问题？**
- 我们希望嵌入表示的内积对“绝对位置整体平移”保持不变；
- 我们熟知几何定理：**向量的内积在同时施加任意正交旋转变换下保持完全不变**（即 $\langle R_\theta u, R_\theta v \rangle = \langle u, v \rangle$）。

图中以短语 `"we know that"` 与 `"of course we know"` 为例给出几何直观：
- 最左图：位置无关的原始语义向量 `"we"` 与 `"know"`，两者夹角固定。
- 中图（`"we know that"`）：将 `"we"`（位置 0）旋转 0 个步长，将 `"know"`（位置 1）旋转 1 个步长。
- 右图（`"of course we know"`）：将 `"we"`（位置 2）旋转 2 个步长，将 `"know"`（位置 3）旋转 3 个步长。
- 虽然两个词的绝对角度都变了，但它们之间的**相对夹角（以及内积）在两种语境中完全一致**！

---

### Slide 33：二维成对旋转与复数动机

![Slide 33](/assets/slides/lec03/slide-33.jpg)

**高维空间中有无穷多种旋转矩阵，该选哪一种？**
- **Su et al. (2021)（RoFormer）给出的优雅解答**：将 $d$ 维向量相邻坐标两两配对为 $d/2$ 个二维平面，在每个二维平面内做独立旋转（受复数乘法 $z \cdot e^{im\theta}$ 启发）。
- 左图（引自 Su et al., 2021）展示：对于第 1 对坐标 $(x_1, x_2)$ 施加角度 $m\theta_1$ 的二维旋转得到 $(x'_1, x'_2)$；对于长度为 6 的句子（`"Enhanced Transformer with Rotary Position Embedding"`），位置 $m=1,\dots,6$ 依次将各自 Query/Key 的 $d/2$ 个二维切片分别旋转 $m\theta_1, m\theta_2, \dots, m\theta_{d/2}$。
- **右上角补充（Gemma 4 变体 — Partial RoPE / p-RoPE）**：仅旋转前几个高频维度对（`some positional information`），其余维度保持不旋转（`only semantic information`），例如 Gemma 4 仅对部分维度施加旋转（幻灯片标注 `Gemma 4 alternative: just first 2` 指部分旋转前沿实践）。

---

### Slide 34：RoPE 的精确矩阵数学形式

![Slide 34](/assets/slides/lec03/slide-34.jpg)

**用正弦与余弦构成的块对角正交矩阵相乘：**
$$f_{\{q, k\}}(x_m, m) = R_{\Theta, m}^d W_{\{q, k\}} x_m$$
其中旋转矩阵 $R_{\Theta, m}^d \in \mathbb{R}^{d \times d}$ 为由 $d/2$ 个 $2\times 2$ 旋转块组成的分块对角矩阵：
$$R_{\Theta, m}^d = \begin{pmatrix}
\cos m\theta_1 & -\sin m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
\sin m\theta_1 & \cos m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
0 & 0 & \cos m\theta_2 & -\sin m\theta_2 & \cdots & 0 & 0 \\
0 & 0 & \sin m\theta_2 & \cos m\theta_2 & \cdots & 0 & 0 \\
\vdots & \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 0 & 0 & 0 & \cdots & \cos m\theta_{d/2} & -\sin m\theta_{d/2} \\
0 & 0 & 0 & 0 & \cdots & \sin m\theta_{d/2} & \cos m\theta_{d/2}
\end{pmatrix}$$
**与正弦加性编码的本质区别**：RoPE 是**乘性**正交旋转（而非加性叠加），因此内积 $\langle R_{\Theta,m}^d q, R_{\Theta,n}^d k \rangle = q^T R_{\Theta, n-m}^d k$ **不存在任何绝对位置交叉项**。

---

### Slide 35：RoPE 的工程代码实现流程

![Slide 35](/assets/slides/lec03/slide-35.jpg)

RoPE 在标准多头自注意力中的代码位置（以 HuggingFace LlamaAttention 风格代码为例）：

```python
# 常规注意力投影与多头重排
query_states = self.q_proj(hidden_states)
key_states = self.k_proj(hidden_states)
value_states = self.v_proj(hidden_states)

# FlashAttention / 多头布局重塑为 (bsz, num_heads, q_len, head_dim)
query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

# 1. 根据 position_ids 获取对应位置的 RoPE cos/sin 缓存
cos, sin = self.rotary_emb(value_states, position_ids)
# 2. 对 Query 和 Key 施加旋转位置编码（Value 不旋转）
query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
# ... 下接标准多头自注意力计算 ...
```

**关键注记**：RoPE 必须在**每一层的每一次注意力操作中**对 $Q, K$ 重新施加旋转（而不是只在输入层注入一次），从而在每一层都严格强制维持相对位置不变性。

---

## 超参数经验规律与正则化动力学（Slide 36 – Slide 51）

### Slide 36：超参数核心问题清单

![Slide 36](/assets/slides/lec03/slide-36.jpg)

在 CS224N 或模型设计时你肯定产生过这些疑问：
- 前馈层维度（`ff_dim`）应当比隐藏层维度（`hidden_size`）大多少倍？
- 注意力头数（`num_heads`）怎么选？`num_heads * head_dim` 是否必须等于隐藏维度？
- 词表大小（`vocab_size`）应该设多少？

以及其他模型训练配置问题：
- 如此庞大的语言模型还需要做正则化（如 Dropout、Weight Decay）吗？
- 模型缩放时应该做得**极深（very deep）**还是**极宽（very wide）**？

---

### Slide 37：令人惊讶的共识超参数（1）——$d_{\text{ff}}$ 与 $d_{\text{model}}$ 之比

![Slide 37](/assets/slides/lec03/slide-37.jpg)

**前馈维度与模型维度的比值：**
$$\mathrm{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$
其中核心的两个维度是前馈中间维度（$d_{\text{ff}}$）和模型隐层维度（$d_{\text{model}}$）。它们应当满足什么关系？
$$d_{\text{ff}} = 4\, d_{\text{model}}$$
这一经验法则**几乎总是成立**，只有少数例外。

---

### Slide 38：例外 #1 —— GLU 门控变体（$8/3$ 法则）

![Slide 38](/assets/slides/lec03/slide-38.jpg)

记住之前提到的原则：门控线性单元（GLU）将隐层维度缩小为非门控时的 $2/3$。因此，大多数 GLU 变体遵循：
$$d_{\text{ff}} = \frac{8}{3} d_{\text{model}} \approx 2.67\, d_{\text{model}}$$

部分代表模型的实际比值统计：

| 模型（Model） | $d_{\text{ff}} / d_{\text{model}}$ |
| :--- | :---: |
| PaLM | 4 |
| Mistral 7B | 3.5 |
| LLaMA-2 70B | 3.5 |
| LLaMA 70B | 2.68 |
| Qwen 14B | 2.67 |
| DeepSeek 67B | 2.68 |
| Yi 34B | 2.85 |
| T5 v1.1 | 2.5 |

绝大多数模型大致落在这个区间内（PaLM、LLaMA-2 与 Mistral 略高于 $8/3$）。

---

### Slide 39：例外 #2 —— T5 的激进倍率选择

![Slide 39](/assets/slides/lec03/slide-39.jpg)

正如我们所见，大多数语言模型在超参数选择上非常保守且乏味，但 **T5（Raffel et al., 2020）** 是一个极其大胆的例外。
特别是对于 **T5-11B** 模型，他们将维度设为：
$$d_{\text{ff}} = 65{,}536, \quad d_{\text{model}} = 1024$$
这意味着前馈倍率为惊人的 **64 倍**！

图中引述 T5 原文解释原因：之所以刻意大幅拉高 $d_{\text{ff}}$（配合 128 个注意力头凑足约 110 亿参数），是因为**现代加速器（如当时他们训练所用的 TPU）在处理 FFN 中的超大稠密矩阵乘法时硬件效率最高**。

**其他近期偏离 $8/3$ 的例外**：**Gemma 2（$8\times$）**、**SmolLM / Gemma 3 / Gemma 4（$4\times$，配合 GLU）**。

---

### Slide 40：为何倍率常落在 1–10 之间？——Scaling Law 实证依据

![Slide 40](/assets/slides/lec03/slide-40.jpg)

**从经验上看，在 $d_{\text{ff}} / d_{\text{model}} \in [1, 10]$ 之间存在一个平坦的损失极小值盆地（basin），在此区间内性能接近最优。**
图引自 **Kaplan et al. (2020)**（50M 参数模型，对比固定 $n_{\text{head}}=8$ 与固定 $d_{\text{model}}/n_{\text{head}}=64$）：当倍率处于 $1 \sim 4$ 时 Loss Increase 几乎为 $0\%$，超过 $10$ 后损失开始迅速恶化（在 $30\sim 40$ 倍处上升约 $8\%$）。

---

### Slide 41：关于 $d_{\text{ff}} / d_{\text{model}}$ 超参数的经验启示

![Slide 41](/assets/slides/lec03/slide-41.jpg)

**我们能从模型维度倍率中学到什么？**
- 默认经验值 $d_{\text{ff}} = 4 d_{\text{model}}$（非门控）与 $d_{\text{ff}} \approx 2.66\, d_{\text{model}}$（GLU 门控）对几乎所有现代 LLM 都工作良好。
- T5 的案例表明，即便是 $d_{\text{ff}} = 64 d_{\text{model}}$ 这样激进的设定也能成功训练——说明超参数并非刻在石头上的死规矩。
- 但值得注意的是，T5 团队随后推出的改进版 **T5 v1.1** 回归了标准得多的 **2.5 倍 GeGLU**，这说明 64 倍率在模型质量上大概率仍是次优的。

---

### Slide 42：令人惊讶的共识超参数（2）——头维度与头数乘积

![Slide 42](/assets/slides/lec03/slide-42.jpg)

**注意力头维度 $\times$ 头数 与 模型维度之比（$n_{\text{heads}} \cdot d_{\text{head}} / d_{\text{model}}$）。**
回顾 CS224N 经典幻灯片说明：
- 即使计算 $h$ 个注意力头，总计算量并没有真正增加，因为先计算 $XQ \in \mathbb{R}^{n \times d}$，再 reshape 为 $\mathbb{R}^{n \times h \times d/h}$（$XK, XV$ 同理），转置为 $\mathbb{R}^{h \times n \times d/h}$ 把头维度当作 batch 维度，总体矩阵乘尺寸完全相同。

**但这并不意味着必须如此**：我们完全可以让 `head_dim > model_dim / num_heads`（即投影总维度不等于 $d_{\text{model}}$）。不过绝大多数模型仍然遵循 `head_dim * num_heads = model_dim` 这一默认规范。

---

### Slide 43：各国大模型头数、头维度与模型维度对照表

![Slide 43](/assets/slides/lec03/slide-43.jpg)

主流模型的实际头维度配置：

| 模型（Model） | Num heads | Head dim | Model dim | 比值（Ratio） |
| :--- | :---: | :---: | :---: | :---: |
| GPT-3 | 96 | 128 | 12288 | 1 |
| T5 (11B) | 128 | 128 | 1024 | 16 |
| T5 v1.1 | 64 | 64 | 4096 | 1 |
| LaMDA | 128 | 128 | 8192 | 2 |
| PaLM | 48 | 258* | 18432 | 1.48 |
| LLaMA-2 | 64 | 128 | 8192 | 1 |
| Qwen 3.5 (27B) | 24 | 256 | 5120 | 1.2 |

*注：表中 `PaLM` 的 `258` 为原始幻灯片笔误（实际 PaLM 540B 为 `head_dim=256`，$18432 / (48\times 256) = 1.5$；此处按原片数据保留并注释）。绝大多数模型的比值都在 1 左右，少数例外主要来自 Google 系列模型。*

---

### Slide 44：模型纵横比（Aspect Ratios）——该做得更深还是更宽？

![Slide 44](/assets/slides/lec03/slide-44.jpg)

**模型应该深（deep）还是宽（wide）？深到什么程度、宽到什么程度？**
绝大多数模型在纵横比 $d_{\text{model}} / n_{\text{layer}}$ 上也呈现出惊人的一致性：

| 模型（Model） | $d_{\text{model}} / n_{\text{layer}}$ |
| :--- | :---: |
| BLOOM | 205 |
| T5 v1.1 | 171 |
| PaLM (540B) | 156 |
| GPT-3 / OPT / Mistral / Qwen / OLMo 3 | **128** |
| LLaMA / LLaMA-2 | 102 |
| Gemma 3 | 87 |
| Gemma 4 | 61 |
| T5 (11B) | 33 |

“甜蜜点（Sweet spot）”通常落在 100–200 附近。

---

### Slide 45：纵横比的系统层考量——深度限制并行度

![Slide 45](/assets/slides/lec03/slide-45.jpg)

**极深的模型更难并行化，且推理延迟更高。**
引自 **Tay et al. (2021)** 原文与底部流水线示意图：
- 扩展深度（depth）存在一个显而易见的系统瓶颈：**层与层之间具有严格的数据依赖，无法跨越不同机器或设备完全并行**，每一层的计算必须等待上一层完成（前向从 Layer 0 $\rightarrow$ 1 $\rightarrow$ 2 $\rightarrow$ 3，反向从 Layer 3 $\rightarrow$ 2 $\rightarrow$ 1 $\rightarrow$ 0，流水线 GPU 0–3 存在冒泡等待）。
- 相比之下，扩展宽度（width）可以很容易地通过张量并行（Tensor Parallelism）切分到成百上千台设备上同步执行。

---

### Slide 46：纵横比缩放的实证曲线（Kaplan 2020 & Tay 2021）

![Slide 46](/assets/slides/lec03/slide-46.jpg)

- **左图（Kaplan et al., 2020）**：针对 50M、274M、1.5B 三种参数规模的模型绘制 Loss vs Aspect Ratio ($d_{\text{model}} / n_{\text{layer}}$)。在横坐标 $10^1$ 到 $\sim 2\times 10^2$ 的**非常宽广的区间内，不同纵横比的模型取得了几乎相同的损失表现**，只有极端过深（$<10$）或极端过宽（$>300$）时性能才明显退化。
- **右图（Tay et al., 2021）**：对比扩宽（DM: $d_{\text{model}}$ 从 256 到 2048）与加深（NL: $n_{\text{layer}}$ 从 4 到 48）在 FLOPs vs Negative Log-Perplexity 及 SuperGLUE Accuracy 上的 Pareto 前沿，同样印证在中等深度与宽度的广泛范围内均可高效扩展，因此最终的纵横比选择往往由**系统通信与延迟约束**主导。

---

### Slide 47：典型的词表大小（Vocabulary Size）是多少？

![Slide 47](/assets/slides/lec03/slide-47.jpg)

词表大小主要取决于模型是面向**单语（以英语为主）**还是**多语言 / 生产级多模态系统**：

| 单语模型（Monolingual, 30–50k） | Token 数量 | 多语言 / 生产级系统（100–250k） | Token 数量 |
| :--- | :---: | :--- | :---: |
| Original Transformer | 37,000 | mT5 | 250,000 |
| GPT | 40,257 | PaLM | 256,000 |
| GPT-2 / GPT-3 | 50,257 | GPT-4 | 100,276 |
| T5 / T5 v1.1 | 32,128 | Gemma 4 | 262,144 |
| LLaMA | 32,000 | DeepSeek | 100,000 |
| | | Qwen (15B/14B) | 152,064 |
| | | Yi | 64,000 |

**结论**：单语模型不需要庞大的词表（32k–50k 即可），但多语言及现代代码/生产级系统通常采用 **100k–256k** 大词表以大幅提高非英语文本和代码的序列压缩率。

---

### Slide 48：Dropout 与其他正则化——预训练中还需要吗？

![Slide 48](/assets/slides/lec03/slide-48.jpg)

**在预训练阶段我们还需要正则化吗？**
反对使用传统正则化（过拟合视角）的理由很充分：
- 预训练数据量极其庞大（数万亿 tokens），远超模型参数量；
- 随机梯度下降（SGD/AdamW）在语料库上通常只做**单轮遍历（single pass / ~1 epoch）**，模型几乎不可能记住样本。

这些理论听起来都非常合理……但**工业界和开源界在实践中到底是怎么做的？**

---

### Slide 49：实践中的 Dropout 与权重衰减（Weight Decay）

![Slide 49](/assets/slides/lec03/slide-49.jpg)

主流模型的实际正则化配置统计：

| 模型（Model） | Dropout* | Weight decay |
| :--- | :---: | :---: |
| Original Transformer | 0.1 | 0 |
| GPT-2 | 0.1 | 0.1 |
| T5 | 0.1 | 0 |
| GPT-3 | 0.1 | 0.1 |
| T5 v1.1 | 0 | 0 |
| PaLM | 0 | （动态变化） |
| OPT | 0.1 | 0.1 |
| LLaMA | 0 | 0.1 |
| Qwen 14B | 0.1 | 0.1 |

*\*注：大多数论文并不会特意提及 Dropout；在开源模型中，不提及几乎就等同于设为 `0`（不使用 Dropout），但闭源模型未必如此。*

**演进趋势**：许多早期模型（GPT-2/3、OPT）在预训练中仍保留了 `0.1` 的 Dropout；而**较新的大模型（除 Qwen 外）普遍将 Dropout 设为 `0`，仅保留 Weight Decay（通常为 `0.1`）**。

---

### Slide 50：LLM 为什么要做 Weight Decay？——并非为了防止过拟合

![Slide 50](/assets/slides/lec03/slide-50.jpg)

**Andriushchenko et al. (2023)** 对大语言模型中的 Weight Decay 给出了极具启发性的实证发现：
- **左图（Training loss vs Validation loss 散点图）**：在 $\lambda_{\mathrm{WD}} \in \{0.0, 0.1, 0.3\}$ 三种配置下，所有点都严格落在 $y=x$ 对角线上。**这证明 Weight Decay 并不是用来抑制泛化过拟合的**。
- **中图（$10\times$ 余弦学习率衰减 Cosine LR decay）与右图（恒定学习率 Constant LR）**：在训练前期（高学习率阶段），$\lambda_{\mathrm{WD}}=0.3$（蓝线）的训练损失反而高于 $\lambda_{\mathrm{WD}}=0.0$（红线）；但随着余弦学习率衰减到后期（40,000–60,000 步），强 Weight Decay（绿/蓝线）的损失反超降到了更低水平；且在恒定学习率下瞬间将学习率降为极小值（虚线）时，具有适当 Weight Decay 的模型同样能跳降到更优的损失谷底。
- **核心机制**：**Weight Decay 真正影响的是优化动力学（optimization dynamics），它通过控制参数范数与“有效学习率”相互作用（尤其配合余弦衰减调度）来帮助模型在后期收敛到更低损失。**

---

### Slide 51：超参数设计阶段总结

![Slide 51](/assets/slides/lec03/slide-51.jpg)

结合右侧全历史超参数总表，**超参数四大结论：**
- **前馈层维度（Feedforward）**：非门控 $4\times$（GLU 门控 $8/3\times$）是标准经验法则，且有 Scaling Law 实证支撑。
- **注意力头维度（Head dim）**：`head_dim * num_heads = d_model` 是行业标准——但其实证验证极少。
- **纵横比（Aspect ratio, $d_{\text{model}}/n_{\text{layer}}$）**：在较宽的区间（100–200）内效果都很好，最终取值主要由**硬件并行与延迟等系统约束**决定。
- **正则化（Regularization）**：现代 LLM 依然保留正则化（主要是 Weight Decay），但其作用机制主要是调控**优化动力学**，而非防止过拟合。

---

## 训练稳定性技巧（Slide 52 – Slide 56）

### Slide 52：训练稳定性——绝不要训出蓝色那样的曲线

![Slide 52](/assets/slides/lec03/slide-52.jpg)

**近年来，业界将大量精力投入到大模型的稳定训练（stable training）上。**
图中对比了 `OLMo 0424 7B`（蓝色）与改进架构稳定性后的 `OLMo 2 1124 7B`（橙色）在 600,000 步训练过程中的表现：
- 上图（Loss 曲线）与下图（梯度 $L_2$ 范数曲线）显示：`OLMo 0424 7B`（蓝色）在整个训练过程中频繁爆发剧烈的 Loss 尖峰与直冲上界（$>3.0$）的梯度爆炸脉冲；而 `OLMo 2`（橙色）全程保持如丝般顺滑的梯度范数与损失下降曲线。

**工程铁律：绝对不要训练出看起来像蓝色曲线那样的模型！**

---

### Slide 53：不稳定性的根源在哪里？——警惕 Softmax！

![Slide 53](/assets/slides/lec03/slide-53.jpg)

**Softmax 算子由于涉及指数运算（$\exp$）以及归一化分母相除（可能溢出或下溢导致除零），极易在深层/低精度训练中出现病态数值行为。**

图中标出了现代 Transformer 中两个最危险的 Softmax 位置：
1. **整网输出层顶部的 Softmax**（预测词表概率分布，维度高达 $|V| \sim 10^5$）；
2. **每个 Transformer Block 内部多头自注意力（Causal Multi-Head Self-Attention）中的 Softmax**（计算注意力权重矩阵）。

---

### Slide 54：输出层 Softmax 稳定性技巧——`z-loss`

![Slide 54](/assets/slides/lec03/slide-54.jpg)

回顾输出层对数概率的 Softmax 计算（引自 Devlin et al., 2014）：
$$\log(P(x)) = \log\!\left(\frac{e^{U_r(x)}}{Z(x)}\right) = U_r(x) - \log(Z(x)), \quad Z(x) = \sum_{r'=1}^{|V|} e^{U_{r'}(x)}$$
由于 Softmax 对所有 logit 同时平移一个常数保持输出不变，训练过程中配分函数 $\log Z(x)$ 可能会自由漂移到极大的正值或负值，从而引发 BF16/FP16 下的数值不稳定。为此引入 **z-loss** 辅助惩罚项，将 $\log Z(x)$ 锚定在 0 附近：
$$L = \sum_i \left[ \log(P(x_i)) - \alpha (\log(Z(x_i)) - 0)^2 \right] = \sum_i \left[ \log(P(x_i)) - \alpha \log^2(Z(x_i)) \right]$$

图中摘录自 **PaLM** 论文说明：额外使用辅助损失 $z\_loss = 10^{-4} \cdot \log^2 Z$ 鼓励 $\log(Z)$ 保持接近 0，可显著提升大模型训练稳定性。

**其他采用 z-loss 的代表模型**：**Baichuan 2 (2023)**、**DCLM (2024)**、**OLMo 2 (2025)**、**OLMo 3 (2025)**。

---

### Slide 55：注意力 Softmax 稳定性技巧——`QK-Norm`

![Slide 55](/assets/slides/lec03/slide-55.jpg)

**在将 Query 和 Key 送入点积与 Softmax 操作之前，先分别对它们施加 LayerNorm（或 RMSNorm）。**
$$\tilde{Q} = \mathrm{RMSNorm}(Q), \quad \tilde{K} = \mathrm{RMSNorm}(K)$$
（背景图展示了 ViT-22B 中在 QKV 投影之后、注意力打分之前插入 `LN` 层的架构，前景配以经典的“Stack More Layer Norms”漫画。）

- **起源**：最初源自视觉与多模态大模型（如 ViT-22B [Dehghani et al., 2023]、IDEFICS、Chameleon），因为在超大规模或跨模态训练中注意力 logits 极易发生熵坍塌（attention entropy collapse）。
- **其他采用 QK-Norm 的现代语言模型**：**DCLM**、**OLMo 2**、**Gemma 2**、**Qwen 3**、**OLMo 3**、**Gemma 4**。

---

### Slide 56：Logit 软截断（Logit Soft-Capping）

![Slide 56](/assets/slides/lec03/slide-56.jpg)

**通过 $\tanh$ 函数将注意力或输出层的 Logits 软截断（soft-cap）到某个安全上限范围内。**
图中摘录自 Gemma 2 技术报告（源于 Bello et al., 2016）：
$$\mathrm{logits} \leftarrow \mathrm{soft\_cap} \cdot \tanh\!\left(\frac{\mathrm{logits}}{\mathrm{soft\_cap}}\right)$$
使所有 logits 严格平滑地落在 $(-\mathrm{soft\_cap}, +\mathrm{soft\_cap})$ 之间。具体设置上，Gemma 2 在**自注意力层**将 `soft_cap` 设为 `50.0`，在**最终输出层**设为 `30.0`。

**权衡与隐患**：虽然有效防止了 logits 爆炸，但在工程上可能带来性能/兼容性问题（例如影响 FlashAttention 等融合算子的优化或微调/推理内核实现）。
底部对比表格（Table 4：95% 置信区间 $\pm 0.1$ 下的模型困惑度 Perplexity）显示：

| 配置 | `bf16 baseline` | `soft_cap` | `QKV_norm` | `QK_norm_cap` | `QK_norm` | `QK_FC_norm` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Perplexity** | 11.19 | 11.24 | 10.85 | 11.00 | **10.84** | 10.87 |

可见纯粹的 **`QK_norm`（10.84）** 在困惑度表现上甚至显著优于 `bf16 baseline`（11.19）与 `soft_cap`（11.24）。

---

## 注意力头结构与推理带宽优化（Slide 57 – Slide 67）

### Slide 57：注意力头的变体路线图

![Slide 57](/assets/slides/lec03/slide-57.jpg)

绝大多数模型不会大改多头注意力核心，但存在几个关键的工程优化分支：
- **GQA / MQA（分组查询注意力 / 多查询注意力）**：通过减少 Key/Value 头数来大幅降低自回归推理时的显存带宽成本。
- **稀疏或滑动窗口注意力（Sparse / Sliding Window Attention, SWA）**（如 GPT-4 / Mistral / GPT-OSS / Gemma 4）：限制注意力掩码模式以降低长序列计算复杂度。
- **更激进的状态空间模型（SSM）与线性混合架构**（如 Jamba、Falcon 3、Qwen 3.5 等）：将在**下一讲（Lecture 4）**展开！

---

### Slide 58：GQA/MQA 背景——标准注意力的训练算术强度分析

![Slide 58](/assets/slides/lec03/slide-58.jpg)

**先分析常规并行训练（或 Prefill 阶段）中注意力的计算与访存量**（符号定义：$d$ 为隐藏维度，$b$ 为 batch size，$n$ 为序列长度且通常 $n < d$，$h$ 为头数，$k = d/h$ 为单头维度）：
- 如图公式：$XQ \in \mathbb{R}^{n\times d}$ 与 $(XK)^T$ 相乘得到各头注意力分数矩阵 $\in \mathbb{R}^{h \times n \times n}$，经过 $\mathrm{softmax}$ 后乘以 $XV$。
- **总算术运算量（FLOPs 量级）**：$\Theta(bnd^2)$（主要来自 $Q,K,V,O$ 投影与注意力矩阵乘）。
- **总内存访问量（Memory accesses 量级）**：
  $$\underbrace{bnd}_{\text{读写 } X} + \underbrace{bhn^2}_{\text{读写注意力矩阵 (softmax)}} + \underbrace{d^2}_{\text{读取投影权重}}$$
- **算术强度（Arithmetic intensity = 计算量 / 访存量）**：
  $$O\!\left(\left(\frac{1}{k} + \frac{1}{bn}\right)^{-1}\right)$$
  当 $k$（例如 128）和 $bn$ 较大时，算术强度很高，可以轻松打满 GPU 的 Tensor Core 算力。

---

### Slide 59：自回归增量解码（Incremental Decoding）与 KV Cache

![Slide 59](/assets/slides/lec03/slide-59.jpg)

**那么在文本生成（Inference Decode）的增量场景下情况如何？**
- **核心差异**：自回归生成过程无法沿序列维度并行——必须逐个 token 串行生成。
- 在每生成一个新 token 时，如果不想重复计算历史所有 token 的 Key 和 Value，就需要通过 **KV Cache** 增量缓存并读取历史键值对（图引自 Joao Lages 博客动画：对比 Step 1 时无 cache 与有 cache 的 $Q \cdot K^T \cdot V$ 张量形状）。

---

### Slide 60：增量解码阶段为何会遭遇严重的访存墙？

![Slide 60](/assets/slides/lec03/slide-60.jpg)

**增量生成（Decode）单步或生成 $n$ 个 token 的算术强度是多少？**
- **总算术运算量（FLOPs 量级）**：$O(bnd^2)$。
- **总内存访问量（Memory accesses 量级）**：
  $$\underbrace{bn^2 d}_{\text{每步搬运 KV Cache}} + \underbrace{nd^2}_{\text{每步搬运投影权重}}$$
- **算术强度**：
  $$O\!\left(\left(\frac{n}{d} + \frac{1}{b}\right)^{-1}\right)$$
  **这个算术强度非常糟糕！** 当序列长度 $n$ 变大（与 $d$ 相当甚至超过 $d$）或 batch size $b$ 较小时，GPU 大部分时间都在等待 HBM 搬运 KV Cache，计算单元严重空转——除非强行使用超大 batch + 极短序列 $n$，或超大模型维度 $d$。

**有办法绕开这个瓶颈吗？** 注意到 $1/b$ 可以通过增大批大小改善，但**$n/d$ 这一项（来自 KV Cache 体积）在传统 MHA 下极难削减**。

---

### Slide 61：MQA（Multi-Query Attention）——大幅削减 KV 维度

![Slide 61](/assets/slides/lec03/slide-61.jpg)

**核心思想（Shazeer, 2019）**：保留多个 Query 头（$h$ 个），但**所有 Query 头共享同一组 Key 和 Value（仅 1 个 KV 头，即维度为 $k = d/h$）**。
- 如图（引自 Fireworks AI 博客）：输入经过 QKV 投影后，生成 per-head 的多组 $Q$，但只生成共享的单一 `K (shared)` 与 `V (shared)` 并写入 K/V Cache；计算点积注意力时将单头 K/V Cache 广播（broadcast）给所有 Query 头。
- 此时需要从显存来回搬运的 KV Cache 元素数锐减为原来的 $1/h$：
  - **总内存访问量**：$O(bnd + bn^2 k + nd^2)$
  - **算术强度**：
    $$O\!\left(\left({\color{red}\frac{1}{d}} + \frac{n}{dh} + \frac{1}{b}\right)^{-1}\right)$$
  其中原本的 $n/d$ 瓶颈项被成功缩小了 $h$ 倍（变为 $\frac{n}{dh}$）！

---

### Slide 62：GQA（Grouped-Query Attention）与 MLA

![Slide 62](/assets/slides/lec03/slide-62.jpg)

**进一步推广 —— 分组查询注意力（GQA, Ainslie et al., 2023）：**
- 不必极端地把 KV 压到只剩 1 个头，而是折中地使用 $g$ 组（$1 < g < h$）KV 头，每组 KV 由 $h/g$ 个 Query 头共享（图中直观对比了 Multi-head 1对1、Grouped-query 多对1分组共享、Multi-query 全共享）。
- 这提供了一个极其简洁的工程旋钮，用于在**模型表达能力（Key-Query 头的配比）**与**推理显存带宽效率**之间做平滑权衡。
- **更新的演进**：**DeepSeek-V2** 提出了 **MLA（Multi-Head Latent Attention，多头潜在注意力）**，通过低秩压缩 KV 联合潜向量进一步降低 KV Cache 占用（将在下一讲详解）。

---

### Slide 63：MQA 会损害模型质量吗？GQA 的权衡数据

![Slide 63](/assets/slides/lec03/slide-63.jpg)

- **左表（Shazeer 2019, Billion-Word LM Benchmark）**：MQA 带来轻微的困惑度（PPL）损失，但显著优于单纯减少 MHA 头数：
  | Attention | $h$ | $d_k, d_v$ | $d_{\text{ff}}$ | dev-PPL |
  | :--- | :---: | :---: | :---: | :---: |
  | multi-head | 8 | 128 | 8192 | **29.9** |
  | **multi-query** | 8 | 128 | 9088 | **30.2** |
  | multi-head | 1 | 128 | 9984 | 31.2 |
  | multi-head | 2 | 64 | 9984 | 31.1 |
  | multi-head | 4 | 32 | 9984 | 31.0 |
  | multi-head | 8 | 16 | 9984 | 30.9 |
- **右图（Ainslie et al., 2023）**：**GQA 几乎没有质量损失（low/no hit）**。右上散点图显示 `GQA-XXL` 在质量上几乎追平 `MHA-XXL`，而单样本耗时（Time per sample）与 `MQA-XXL` 一样低至 ~0.3 ms（远快于 `MHA-XXL` 的 1.5 ms）；右下折线图显示只要 GQA 组数不超过 8–16，推理时间几乎与 MQA 持平。

---

### Slide 64：稀疏注意力与滑动窗口注意力（Sparse / Sliding Window Attention）

![Slide 64](/assets/slides/lec03/slide-64.jpg)

**在超长上下文中对所有历史 token 做全注意力计算极其昂贵（复杂度随长度呈二次方 $O(n^2)$ 增长）。**
- 构建稀疏或结构化注意力掩码，在表达能力与运行速度之间进行权衡（代表模型：**GPT-3**、**GPT-OSS**、**Gemma 4**）。
- 底部图引自 **Child et al. (2019)**（Sparse Transformer），对比了三种注意力连接模式：
  - `(a) Transformer`：稠密下三角全因果注意力；
  - `(b) Sparse Transformer (strided)`：局部带状滑动窗口 + 跨步（strided）跳跃关注；
  - `(c) Sparse Transformer (fixed)`：局部块内注意力 + 固定汇总锚点（fixed summary columns）。

---

### Slide 65：当代标准混合技巧——交替排列“全注意力”与“局部/滑动窗口注意力”

![Slide 65](/assets/slides/lec03/slide-65.jpg)

**以 Cohere Command A 为代表的当代主流做法：每隔若干层插入一层全注意力（例如每 4 层中有 1 层 Full Attention，3:1 比例）。**
- 图中展示了 **Command A** 的结构拆分：
  - Block 1–3：**Sliding Window Self-Attention (SWA)** + **GQA** + **RoPE**，负责高效捕捉短程局部依赖；
  - Block 4（每第 4 层）：**Full Self-Attention** + **GQA** + **NoPE（不使用位置编码）**，负责低成本跨全局聚合长程信息。
- **核心思路**：长程信息交由少量无位置编码（NoPE）的全注意力层传递，短程信息交由带 RoPE 的滑动窗口注意力（SWA）处理。
- **其他采用混合交替注意力的模型**：**Llama 4**、**Gemma 3**、**Gemma 4**，以及 **OLMo 3**（采用 SWA + 全注意力层均保留 RoPE 的设计）。

---

### Slide 66：2025–2026 前沿模型的交替注意力实例

![Slide 66](/assets/slides/lec03/slide-66.jpg)

图中展示了三款最新开源模型的混合注意力细节（Gemma 4 图引自 Maarten Grootendorst 可视化指南）：
1. **Gemma 4**：
   - 采用 **4 层局部滑动窗口注意力（Local Attention）+ 1 层全局注意力（Global Attention）**的 4:1 交替模式（且最后一层固定为全局注意力）；
   - 全局注意力层采用 **Partial RoPE（p-RoPE）**（仅部分维度旋转，其余保持纯语义维度）、更大的注意力维度（`dimensionality x2`）与 GQA（`Keys = Values`，8 Queries per Key）。
2. **OLMo 3**：
   - Gradient clipping：`1.0`；Z-loss weight：$10^{-5}$；Embedding 层不使用 Weight decay；
   - **Sliding window attention**：占 3/4 的层，窗口大小为 `4,096` tokens；
   - **RoPE scaling**：在全注意力层使用 `YaRN` 长上下文缩放，基频 $\theta = 5 \cdot 10^5$；
   - LayerNorm 施加位置：`Outputs`（非残差流内 Post-Norm）。
3. **Qwen 3.5 / Qwen 3 Next**：
   - 采用 **3 层 Gated DeltaNet（线性注意力/状态空间变体）+ 1 层标准 Gated Attention** 的 3:1 混合结构，均搭配 MoE 前馈层；
   - 两类层均采用 **Zero-Centered RMSNorm**；Attention 层内部结合 Partial RoPE、对 $Q/K$ 施加 Zero-Centered RMSNorm（即 QK-Norm）以及输出端 Sigmoid 门控（Output Gate）；Gated DeltaNet 内部结合线性投影、1D Conv、$L_2$ 归一化与 SiLU 输出门控。

---

### Slide 67：全讲回顾与总结

![Slide 67](/assets/slides/lec03/slide-67.jpg)

**各大语言模型在 Transformer 的绝大多数架构设计与超参数选择上已经高度趋同：**
- **绝对共识区**：Pre-Norm（或非残差分支外 Post-Norm）、RMSNorm、无偏置项（No bias）、门控前馈单元（SwiGLU/GeGLU，遵循 $d_{\text{ff}} \approx \frac{8}{3}d_{\text{model}}$）、$n_{\text{heads}}\cdot d_{\text{head}} \approx d_{\text{model}}$、纵横比 $d_{\text{model}}/n_{\text{layer}} \in [100, 200]$、采用 GQA 降低推理 KV 带宽，以及使用 QK-Norm / z-loss 稳定训练。
- **目前最主要的设计分歧点**：**位置编码策略**（标准 RoPE vs Partial RoPE vs NoPE 混合）、**激活与注意力细节变体**（SwiGLU vs GeGLU；全注意力 vs SWA/DeltaNet 混合交替），以及**分词器与词表规模**（单语 32–50k vs 多语言/多模态 100–260k）。
