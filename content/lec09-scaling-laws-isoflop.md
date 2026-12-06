本讲为 Stanford CS336 Spring 2026 第九讲（Lecture 9: Scaling Laws - Basics），系统阐述语言模型缩放定律的经验基础、统计理论与工程方法：从早期样本复杂度与数据缩放历史出发，分析幂律指数、分布偏移、数据重复与数据筛选的缩放规律；随后覆盖模型架构、优化器、深度与宽高比、临界批大小及 $\mu\text{P}$ 学习率缩放；最后深入剖析模型-数据联合缩放、Chinchilla 三种拟合范式（含 IsoFLOPs）、Kaplan 与 Chinchilla 分歧的成因以及面向推理部署的过训练策略。

---

## 课程导入：认真对待缩放问题

### Slide 01 · 课程标题页

![Slide 01：Lecture 9 Scaling Laws 基础](/assets/slides/lec09/slide-01.jpg)

**Lecture 9 — CS336：Scaling Laws 基础**（Scaling laws - basics）

---

### Slide 02 · 认真对待缩放问题（Taking scaling seriously）

![Slide 02：认真对待缩放问题的工程场景](/assets/slides/lec09/slide-02.jpg)

设想如下场景：

> 你的朋友借给你 **10,000 张 B200 GPU**，使用期为一个月，并请你打造一个优秀的开源语言模型（open source LM）。

你会怎么做？

- 组建基础设施团队并搭建分布式训练框架（对应 Assignment 2，A2）
- 构建高质量的预训练数据集（对应 Assignment 4，A4）
- 训练一个大模型（但究竟该训练哪一个模型？？） $\leftarrow$ **我们目前所处的位置。**

---

### Slide 03 · 缩放并非易事（Scaling isn’t easy）

![Slide 03：主流大语言模型架构超参数对比总览](/assets/slides/lec09/slide-03.jpg)

模型该变宽（wide）还是变深（deep）？设置多少个注意力头（heads）？选用哪种非线性激活函数（nonlinearity）？

**图表解析（主流语言模型架构配置汇总表）**：表格纵向列出了从 2017 年至 2023 年的 20 个代表性模型，依次为 Original Transformer（2017）、GPT（2018）、GPT-2（2019）、T5 11B（2019）、GPT-3 175B（2020）、mT5（2020）、T5 XXL 11B v1.1（2020）、Gopher 280B（2021）、Anthropic LM（非 Claude，2021）、LaMDA（2021）、GPT-J（2021）、Chinchilla（2022）、PaLM 540B（2022）、OPT 175B（2022）、BLOOM 175B（2022）、GPT-NeoX（2022）、GPT-4（2023）、LLaMA 65B（2023）、LLaMA 2 70B（2023）以及 Mistral 7B（2023）。横向记录了十余项关键架构自由度：是否有论文、链接、年份、分词器类型（BPE / SentencePiece）、词表大小（从 32,000 到 256,000）、归一化层（LayerNorm / RMSNorm）、串行或并行层结构（Serial / Parallel）、是否使用 Pre-Norm、位置编码（Sine / Absolute / Relative / RoPE / ALiBi）、激活函数（ReLU / GeLU / GeGLU / SwiGLU）、是否采用 MoE、MLP 扩展倍率（2.5 至 64）、层数（6 至 118）与隐藏维度。

我们固然可以盲目照搬（cargo cult）现有语言模型的配置……但这些配置最初究竟是如何被优化出来的？

---

### Slide 04 · 今日主题：描述语言模型行为的简洁预测“定律”

![Slide 04：缩放定律范式与小模型外推大模型](/assets/slides/lec09/slide-04.jpg)

**研究思路**：建立**缩放定律**（scaling laws）——用于描述和预测模型性能的简洁规则。

- **旧有且痛苦的做法**（Old and unpleasant）：直接在大模型上调节超参数。
- **新的（或许过于？）乐观的做法**（New (over?) optimism）：在小模型上调参，再外推（extrapolate）到大模型。

**图表解析（Kaplan et al., 2020）**：
- **左图**：横轴为计算量 Compute（单位 PetaFLOP/s-days，对数刻度，$10^{-6}$ 至 $10^4$），纵轴为验证损失 Validation Loss（对数刻度，$1.5$ 至 $6$），右侧色条表示模型参数量（$10^5$ 至 $10^{11}$）。不同规模模型的训练曲线下包络线呈现一条清晰的幂律直线：$L = 2.57 \cdot C^{-0.048}$。
- **右图**：横轴为非嵌入参数量 Parameters (non-embedding)（对数刻度，$10^3$ 至 $10^9$），纵轴为测试损失 Test Loss（对数刻度，$2$ 至 $7$），分别绘制了 1 层、2 层、3 层、6 层与 $>6$ 层的曲线。1 层模型明显落后，而只要层数 $\ge 2$，各条曲线几乎重合在同一条幂律直线上。

---

## Part 1：缩放定律的历史渊源与理论背景

### Slide 05 · Part 1：缩放定律的历史与背景

![Slide 05：第一部分导览——历史渊源与理论背景](/assets/slides/lec09/slide-05.jpg)

**Part 1. 缩放定律、历史与背景**（Scaling laws, history and background）

- 将数据缩放视为**经验样本复杂度**（empirical sample complexities）
- 理解神经网络随数据规模缩放的早期探索

---

### Slide 06 · 样本复杂度与收敛速率（Sample complexity and rates）

![Slide 06：PAC 泛化上界与非参数密度估计收敛速率](/assets/slides/lec09/slide-06.jpg)

理论学家长期以来一直在思考“缩放（scaling）”问题：

1. **在有限个 $k$ 个假设的集合中学习**（learning in a finite set of $k$ hypotheses）：

$$\epsilon(\hat{h}) \le \left(\min_{h \in H} \epsilon(h)\right) + 2\sqrt{\frac{1}{m}\log\frac{2k}{\delta}}$$

2. **光滑密度的生成建模**（generative modeling for smooth densities）：在定理 1.5 的假设下，估计器 $\hat{p}_n(x_0)$ 的收敛速率为 $\psi_n = n^{-\frac{\beta}{2\beta+1}}$，这意味着存在有限常数 $C$，使得对所有 $n \ge 1$ 都有：

$$\sup_{p \in \mathcal{P}(\beta, L)} \mathbb{E}_p\left[\left(\hat{p}_n(x_0) - p(x_0)\right)^2\right] \le C\psi_n^2$$

**关键局限**：但这些结果都只是**上界**（upper bounds），而非实际观测到的真实损失数值（actual, realized loss values）。

**脚注来源**：
- `https://www.cs.cmu.edu/~epxing/Class/10701/slides/lecture16-VC.pdf`
- Hall, 1989

---

### Slide 07 · 最早的数据缩放定律论文 —— 1993 年

![Slide 07：Cortes 等人 1993 年关于学习曲线与收敛速率的论文](/assets/slides/lec09/slide-07.jpg)

**论文信息**：*Learning Curves: Asymptotic Values and Rate of Convergence*（学习曲线：渐近值与收敛速率），作者 Corinna Cortes、L. D. Jackel、Sara A. Solla、Vladimir Vapnik 与 John S. Denker（AT&T 贝尔实验室，新泽西州霍姆德尔）。

**摘要全文译文**：在大型数据库上训练分类器具有极高的计算需求。因此，迫切需要开发高效的方法，以可靠地预测某个分类器是否适合执行特定任务，从而将资源分配给最有潜力的候选方案，或释放资源用于探索新的分类器候选方案。我们提出了一种既实用又有理论依据的预测方法。说它实用，是因为它避免了在整个训练集上训练劣质分类器的高昂代价；说它有理论依据，是因为它建立在坚实的理论基础之上。所提方法的有效性在单层和多层神经网络上均得到了验证。

**右上角方法摘录与公式**：图 2 给出了学习曲线的典型示例。测试误差始终高于训练误差，但在渐近意义上二者会趋近于同一个极限值 $a$。对于较大的训练集规模 $l$，我们将误差建模为趋近于 $a$ 的幂律衰减形式：

$$\mathcal{E}_{\text{test}} = a + \frac{b}{l^\alpha} \qquad \text{与} \qquad \mathcal{E}_{\text{train}} = a - \frac{c}{l^\beta}$$

**右下角图表解析**：横轴为训练集规模 $l$（刻度标注 $2560$、$7680$、$15360$），纵轴为误差 error（$0$ 至 $0.25$）。实线代表用于预测的实测点（points used for prediction），虚线代表预测学习曲线（predicted learning curves）。`test error`（空心圆）从上方递减，`training error`（三角形）从下方递增，两者精准沿着预测曲线共同收敛至水平渐近线 $a$。

---

### Slide 08 · 数据缩放定律的早期历史 —— Banko & Brill (2001)

![Slide 08：Banko 与 Brill 2001 年关于混淆集消歧的对数线性缩放曲线](/assets/slides/lec09/slide-08.jpg)

**数据规模的对数线性缩放**（Log-linear scaling with data，[Banko and Brill ‘01]）

**左图解析（Figure 1：混淆集消歧任务的学习曲线）**：横轴为语料词数 Millions of Words（对数刻度，$0.1$ 至 $1000$ 百万词），纵轴为测试准确率 Test Accuracy（$0.70$ 至 $1.00$）。四条曲线分别对应四种不同学习算法：Memory-Based（红）、Winnow（蓝）、Perceptron（绿）与 Naïve Bayes（紫）。在跨越四个数量级的数据增长过程中，所有模型的准确率均随数据量的对数近似线性攀升。

**右框论文原文译文**：
> 这些结果表明，我们或许应当重新审视在算法研发上投入时间与资金，与在语料库建设上投入时间与资金之间的权衡。至少对于易混淆词消歧问题而言，在学界通常使用的训练语料规模下，所测试的学习器没有一个接近性能渐近上限。

---

### Slide 09 · 数据缩放定律的早期历史 —— 函数形式的早期检验

![Slide 09：Kolachina 等人 2012 年函数形式检验与曲线族对比](/assets/slides/lec09/slide-09.jpg)

**函数形式的早期检验**（Early tests of functional forms）：Kolachina et al. (2012) 研究了数据规模与下游任务性能之间的幂律关系。

**左图解析（使用递推最小二乘的曲线拟合）**：横轴为训练样本量 Training sample size（$0$ 至 $1.2 \times 10^6+$），纵轴为机器翻译 BLEU 分数（$0.14$ 至 $0.22$）。图中将实测点（Observed values）及实测曲线（Observed curve）与 6 个候选函数族（$\text{Exp}_3$、$\text{Exp}_4$、$\text{ExpP}_3$、$\text{Pow}_3$、$\text{Pow}_4$、$\text{ILog}_2$）的拟合与外推曲线进行了对比，显示幂律族能更准确地追踪性能增长。

**右表完整转录（Table 1：候选曲线族）**：

| 模型（Model） | 公式（Formula） |
| :--- | :--- |
| $\text{Exp}_3$ | $y = c - e^{-ax + b}$ |
| $\text{Exp}_4$ | $y = c - e^{-ax^\alpha + b}$ |
| $\text{ExpP}_3$ | $y = c - e^{(x - b)^\alpha}$ |
| $\text{Pow}_3$ | $y = c - ax^{-\alpha}$ |
| $\text{Pow}_4$ | $y = c - (-ax + b)^{-\alpha}$ |
| $\text{ILog}_2$ | $y = c - (a / \log x)$ |

---

### Slide 10 · Hestness et al. (2017)

![Slide 10：Hestness 等人 2017 年神经网络缩放实验与三阶段曲线](/assets/slides/lec09/slide-10.jpg)

**最早的“大规模神经网络”缩放定律工作**：Hestness et al. (2017) 在多项任务（机器翻译 MT、语言建模 LM、语音识别 Speech）上验证了可预测的缩放规律，并提出了假设的缩放曲线形态。

**图表解析（Figure 1：神经机器翻译学习曲线与理论三阶段图）**：
- **左图**：不同模型规模各自遵循 $\varepsilon(m) = \alpha m^{\beta_g} + \gamma$。横轴为训练数据 Token 数（对数刻度，$2^{20}$ 至 $2^{27}$），纵轴为最小测试损失（对数刻度，$0.41$ 至 $0.67$）。两条实测曲线与趋势线分别拟合为：
  - 208 隐藏单元模型：$\varepsilon_{208}(m) = 41.2 \, m^{-0.36} + 0.39$
  - 512 隐藏单元模型：$\varepsilon_{512}(m) = 21.5 \, m^{-0.30} + 0.32$
- **中图**：各数据规模下最优模型的复合学习曲线（Token Error Rate 与趋势线，横轴 $2^{19}$ 至 $2^{27}$），呈现幂律衰减：$\varepsilon(m) = 3.87 \, m^{-0.13}$。
- **右图（假设的通用三阶段缩放形态）**：双对数坐标下泛化误差（Generalization Error）随训练数据集规模（Training Data Set Size）的变化划分为三个区间：
  1. **小数据区**（Small Data Region）：误差停留在“最优猜测误差（Best Guess Error）”水平线附近；
  2. **幂律区**（Power-law Region）：双对数坐标下呈稳定的线性下降；
  3. **不可约误差区**（Irreducible Error Region）：误差触及底部的“不可约误差（Irreducible Error）”下界并趋于平坦。

---

### Slide 11 · Hestness II：高度超前的洞察

![Slide 11：Hestness 等人 2017 年关于涌现、算力限制与速度-精度权衡的前瞻论述](/assets/slides/lec09/slide-11.jpg)

这项 2017 年的工作极其超前于它的时代（Very ahead of its time..），论文原文中的三段论述精准预见了此后大语言模型发展的核心议题：

1. **“涌现”**（“Emergence”）：
   > 尽管在小数据集上进行测试或许可行，但很难确保训练数据大到足以观察到幂律学习曲线区间。我们发现，若优化器参数化或模型先验/初始化不佳，模型会出现**准确率悬崖**（accuracy cliffs）——其准确率仅相当于最优随机猜测水平，即便模型实际上已经在足以进入幂律区的数据量上进行训练。研究者在为小数据测试界定“足够大”的训练集时必须格外谨慎。我们将定义此类训练集的方法留待未来研究。

2. **按算力缩放**（Scaling by compute）：
   > **计算瓶颈**（Computational Limits）：一旦我们确定了值得扩展到更大训练集的理想模型，下一个潜在瓶颈便是计算速度。在某些场景下，在超大规模数据集上训练大模型需要数月甚至数年的关键路径计算时间，使这些训练任务在现有系统上几乎无法落地于真实问题。然而，可预测的学习曲线与模型规模曲线有望提供一种手段，用于推算达到特定精度水平所需的算力需求。这些算力需求进而能够指导如何扩展计算能力，以解锁受算力限制的应用场景。

3. **速度即精度**（Speed = accuracy）：
   > **性能与精度的权衡**（The Performance-Accuracy Trade-off）：许多深度学习软硬件技术都会在模型精度与计算速度之间引入权衡。学习曲线与模型规模增长规律可以判断：这些技术能否通过提升计算速度来挽回损失的精度。例如，低精度计算/量化与稀疏模型会牺牲一部分模型精度（例如高达 20%）以换取更高的计算吞吐量。如果计算吞吐量的提升使深度学习开发者得以在更大的数据集上训练更大的模型，那么这些精度损失或许很容易被挽回。

---

## Part 2：神经网络与大语言模型的数据缩放行为

### Slide 12 · Part 2：神经网络（LLM）的缩放行为

![Slide 12：第二部分核心问题导览](/assets/slides/lec09/slide-12.jpg)

**Part 2. 神经网络（LLM）的缩放行为**（Neural (LLM) scaling behaviors）

1. **数据 vs 性能**（Data vs performance）：“是否存在简单的规则，能够决定数据规模如何影响模型性能？”
2. **数据 vs 模型规模**（Data vs model size）：我们应该用更多数据训练，还是训练更大的模型？
3. **超参数 vs 性能**（Hyper-parameters vs performance）：“我们究竟应该如何为大模型设置超参数？？”

---

### Slide 13 · 缩放定律：跨多种因素与现象的幂律关系

![Slide 13：跨算力、数据、参数量及下游基准与能力指数的缩放定律](/assets/slides/lec09/slide-13.jpg)

这些缩放定律在**许多**不同类型的现象上都成立！

**上排三图（[Kaplan+ 2020]，均以 Test Loss 为纵轴，双对数坐标）**：
- **左图（Compute，非嵌入 PF-days，$10^{-9}$ 至 $10^1$）**：下包络线拟合为 $L = \left(C_{\min} / 2.3 \cdot 10^8\right)^{-0.050}$。
- **中图（Dataset Size，tokens，$10^8$ 至 $10^9+$）**：数据缩放拟合为 $L = \left(D / 5.4 \cdot 10^{13}\right)^{-0.095}$。
- **右图（Parameters，非嵌入参数量，$10^5$ 至 $10^9+$）**：参数缩放拟合为 $L = \left(N / 8.8 \cdot 10^{13}\right)^{-0.076}$。

**下排三图（即使在非标准设定下同样成立，They even hold in non-standard settings）**：
- **左图（Word Unscramble 单词重组）**：横轴为 $\log_{10}(\text{Llama-2 等效 FLOPs，单位 } 10^{21})$，纵轴为归一化精确匹配率（Normalized Exact Match）。平滑 Sigmoid 曲线 $y = \text{sigmoid}(2.00x - 6.11)$ 实现高精度拟合（$\text{MSE}_{\text{train}} = 1.3\times 10^{-4}$，$\text{MSE}_{\text{test}} = 4.0\times 10^{-3}$）。
- **中图（Persian QA 波斯语问答）**：横轴同为等效 FLOPs 对数，纵轴为归一化准确率（Normalized Accuracy）。拟合曲线为 $y = \text{sigmoid}(2.32x - 8.43)$（$\text{MSE}_{\text{train}} = 1.8\times 10^{-4}$，$\text{MSE}_{\text{test}} = 3.2\times 10^{-3}$）。
- **右图（Epoch Capabilities Index，ECI，来源 Epoch AI）**：横轴为模型发布时间（2023 年 4 月至 2025 年 10 月），纵轴为综合能力指数 Score（90 至 160+），汇总了来自 OpenAI、Google、Anthropic、Meta AI、xAI 等机构的 136 个模型评测点（涵盖 LLaMA-65B、GPT-4、Claude 3.5 Sonnet、Gemini 2.5 Pro Exp、o3、GPT-5、Grok 4 等），整体呈现清晰的上升趋势。

---

### Slide 14 · 数据 vs 性能（Data vs performance）

![Slide 14：数据缩放定律的定义与预期形态](/assets/slides/lec09/slide-14.jpg)

什么是数据缩放定律？

- **数据缩放定律**（Data scaling laws）：将数据集规模 $n$ 映射到误差的简洁公式。

我们对缩放定律有什么样的预期？

- **单调的、类 Logistic 形态的曲线**（Monotonic, logistic-like curves，[Hestness+ 2017]）：如中下方三阶段示意图所示，双对数坐标下泛化误差从左侧小数据区（Best Guess Error）出发，穿过中段的直线幂律区（Power-law Region），最终在右侧受限于不可约误差（Irreducible Error）而趋于平稳。

---

### Slide 15 · 语言模型的数据缩放定律

![Slide 15：Kaplan 2020 语言模型测试损失与数据集规模的双对数线性关系](/assets/slides/lec09/slide-15.jpg)

首先是一个经验观察（First, an empirical observation）：

**损失与数据集规模在双对数图（log-log plot）上呈线性关系**

- 这种关系被称为“**无标度**”（Scale-free）或“**幂律**”（Power law）。
- **图表解析**：横轴为 Dataset Size（tokens，$10^8$ 至 $10^9+$，对数刻度），纵轴为 Test Loss（$2.7$ 至 $4.2$，对数刻度），实测点紧密落在直线 $L = \left(D / 5.4 \cdot 10^{13}\right)^{-0.095}$ 上。
- **来源标注**：用于语言建模任务，引自 Kaplan et al. (2020)。

---

### Slide 16 · 数据缩放定律的概念基础

![Slide 16：为什么误差衰减会呈现双对数线性的幂律形态](/assets/slides/lec09/slide-16.jpg)

**问（Q）**：为什么会出现缩放定律？

- 我们知道误差应当是单调下降的 $\rightarrow$ 对应右侧 Hestness 三阶段误差单调递减曲线图。
- 但**为什么**它是幂律形式，即在双对数坐标下是一条直线？

**答（A (?)）**：估计误差天然按**多项式速率**（polynomially）衰减。

不过这一答案需要花点时间体会。让我们通过一个具体例子来推导：

- **示例（Example）**：如果我们的任务是估计一个数据集的均值，它的缩放定律是什么？

---

### Slide 17 · 简化示例：均值估计（Toy example: mean estimation）

![Slide 17：高斯均值估计中的幂律缩放推导](/assets/slides/lec09/slide-17.jpg)

- **输入（Input）**：$x_1, \dots, x_n \sim \mathcal{N}(\mu, \sigma^2)$
- **任务（Task）**：用样本均值估计总体均值，即 $\hat{\mu} = \frac{\sum_i x_i}{n}$

**误差是多少？** 根据标准统计推导：

$$\mathbb{E}\left[(\hat{\mu} - \mu)^2\right] = \frac{\sigma^2}{n}$$

**这就是一条“缩放定律”**，对两边取对数可得：

$$\log(\text{Error}) = -\log n + 2\log\sigma$$

更一般地，**任何多项式衰减速率 $1 / n^\alpha$ 都是一条缩放定律**（在双对数图上表现为斜率为 $-\alpha$ 的直线）。

---

### Slide 18 · 缩放定律的指数：一个耐人寻味的谜团

![Slide 18：经典模型 1/n 速率与神经缩放极小指数的鲜明对比](/assets/slides/lec09/slide-18.jpg)

**事实（Fact）**：类似的统计论证表明，绝大多数“经典”参数模型（如线性回归等）都具有 $\frac{1}{n}$ 的缩放速率。这意味着在双对数坐标上，我们理应看到斜率为 $-1$ 的直线：

$$y = -x + C$$

**但我们在神经网络缩放定律中实际观测到了什么？**

- **左图（机器翻译 Machine translation）**：横轴为训练 Token 数（$2^{19}$ 至 $2^{27}$），纵轴为最小测试损失（对数刻度），拟合曲线为 $\varepsilon(m) = 3.87 \, m^{-0.13}$（指数仅 $-0.13$）。
- **中图（语音识别 Speech）**：横轴为训练音频小时数（$8$ 至 $2048$ 小时），纵轴为最小验证损失（对数刻度），DS2 架构拟合为 $\varepsilon(m) = 0.95 \, m^{-0.30}$，Attention 架构拟合为 $\varepsilon(m) = 1.36 \, m^{-0.30}$（指数约 $-0.30$）。
- **右图（语言建模 Language modeling）**：横轴为数据集 Token 数，纵轴为测试损失，拟合为 $L = \left(D / 5.4 \cdot 10^{13}\right)^{-0.095}$（指数仅 $-0.095$）。

**核心疑问**：实际观测到的指数与经典理论预测相差甚远……原因可能是什么？

---

### Slide 19 · 理论插曲：非参数学习的缩放定律

![Slide 19：二维及 d 维非参数直方图估计的维度依赖缩放率](/assets/slides/lec09/slide-19.jpg)

神经网络能够逼近任意函数。让我们把这一性质转化为一个具体示例：

- **输入（Input）**：$x_1, \dots, x_n$ 均匀分布在二维单位正方形内，观测值满足 $y_i = f(x_i) + \mathcal{N}(0, 1)$
- **任务（Task）**：估计未知函数 $f(x)$
- **方法（Approach）**：将二维空间划分为边长为 $n^{-1/4}$ 的小方格（boxes）

**我们的估计误差是多少？**

- 直观而言，整个单位正方形被切分为 $\sqrt{n}$ 个方格（面积为 $n^{-1/2}$），平均每个方格内落入 $\sqrt{n}$ 个样本。每个方格内部做均值估计，其方差为 $1 / \sqrt{n}$，因此：

$$\text{Error} \approx \frac{1}{\sqrt{n}} + (\text{其他光滑性项 / other smoothness terms})$$

- 推广到 $d$ 维空间，误差速率变为 $\text{Error} = n^{-1/d}$ ——这意味着双对数坐标下的缩放关系为：

$$y = -\frac{1}{d}x + C$$

**核心结论（Takeaway）**：高度灵活的“非参数”学习（nonparametric learning）具有**依赖于维度的缩放定律**（dimension dependent scaling laws）——维度 $d$ 越高，幂律指数的绝对值 $1/d$ 越小。

---

### Slide 20 · 数据缩放定律的本征维度理论

![Slide 20：Bahri 2021 本征维度与数据缩放斜率的关系图](/assets/slides/lec09/slide-20.jpg)

部分研究者提出了如下论点（Bahri et al., 2021）：

1. 缩放定律源于多项式级别的学习速率 $\frac{1}{n^\alpha}$。
2. 部分学者认为，斜率 $\alpha$ 与数据的**本征维度**（intrinsic dimensionality）密切相关。

**图表解析**：横轴为估计的数据流形维度 Dimension（2 至 26），纵轴为实测缩放指数对应的 $4/\alpha_D$（0 至 25）。图中绘制了两条参考虚线：$4/\alpha_D$（黑虚线，斜率 1）与 $2/\alpha_D$（灰虚线，斜率 0.5），并标出了 Teacher-Student 合成任务以及 CIFAR-10、CIFAR-100、SVHN、FashionMNIST、MNIST 等真实数据集的散点。Teacher-Student 点几乎严丝合缝地贴合黑虚线，但真实视觉数据集（尤其是 FashionMNIST、CIFAR-10）存在显著离散。

**审慎提醒**：然而，本征维度的估计器本身颇为粗糙（sketchy），因此这一理论尚非严丝合缝（not airtight）。

---

### Slide 21 · 其他数据缩放定律

![Slide 21：从数据规模转向数据构成的三类核心问题](/assets/slides/lec09/slide-21.jpg)

- **迄今讨论的数据缩放**：数据集**规模**（size）如何与模型性能相关？
- **相关问题**：数据集**构成**（composition）如何影响模型性能？

具体涵盖三大工程问题：

- 利用小规模模型挑选最优的数据配比（data mixture）
- 决定是否应对数据进行重复训练（repeat data）
- 将上述两者结合，在数据质量与重复率（repetition rate）之间取得平衡

---

### Slide 22 · 进阶数据缩放定律：分布偏移（Distribution shift）

![Slide 22：Hashimoto 2021 分布偏移缩放定律——数据构成只改变截距不改变斜率](/assets/slides/lec09/slide-22.jpg)

- **迄今讨论的数据缩放**：数据集规模如何与性能相关？
- **相关问题**：数据集**构成**如何影响性能？

**答案（A）**：**数据构成只影响截距（offset），而不影响斜率（slope）。**

这类“分布偏移”缩放定律能够定量揭示采集多样化数据（diverse data）的重要性！（[Hashimoto 2021]）

**图表解析**：
- **左图**：横轴为训练数据规模 Training data size（对数刻度，$10^2$ 至 $10^4$），纵轴为超额误差 Excess error（对数刻度，$10^{-3}$ 至 $10^0$）。不同数据源配比 $q = 0.00$（蓝）、$q = 0.22$（橙）、$q = 0.56$（绿）对应三条严格平行的直线——斜率一致，仅上下截距不同。
- **右图（Expected error intercept）**：横轴为数据源比例 Data source proportion（$0.0$ 至 $1.0$），纵轴为对数截距 $\log C(q)$。曲线呈对称的 U 形凸函数，在两类数据源均衡混合（比例接近 $0.5$）时截距达到最低，而在极端单一配比（$0.0$ 或 $1.0$）时截距急剧飙升。

---

### Slide 23 · 实践中：通过缩放定律选择数据配比并不容易

![Slide 23：Data Mixing Laws 与 DataDecide 两种数据配比选择思路对比](/assets/slides/lec09/slide-23.jpg)

本页并置了学术界与工程界关于“如何预测最优数据配比”的两种代表性路线：

- **左栏：自然直觉 —— 构建数据配比缩放定律**（Natural idea – build data scaling laws）
  - 论文：*Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance*（Jiasheng Ye、Peiju Liu、Tianxiang Sun、Jun Zhan、Yunhua Zhou、Xipeng Qiu，复旦大学 & 上海人工智能实验室）。
  - **图 1 流程解析**：分三步从“小步数、小模型、已知配比”外推至“大步数、大模型、未知配比”：① 经由训练步数定律（Training Step Laws）外推至大步数；② 经由模型规模定律（Model Size Laws）外推至大模型；③ 经由数据配比定律（Data Mixing Laws）外推至未见配比。右侧三维曲面展示了在训练步数、模型规模及双领域配比空间上定位最小损失（Minimum Loss）的过程。

- **右栏：实证评估 —— 直接选取小规模实验表现最好的数据集**（Empirical eval – just take the best small dataset）
  - 论文：*DataDecide: How to Predict Best Pretraining Data with Small Experiments*（Ian Magnusson 等人）。
  - **图表解析**：左侧示意将小规模代理评测得到的数据集排序（Predictions，如 1. DCLM、2. Dolma……）与大规模目标排序（Targets，如 1. Dolma、2. DCLM……）进行对比；右侧散点图以目标算力占比 Proportion of Target Compute（$10^{-5}$ 至 $10^0$，对应 $7\times 10^{15}$ 至 $7\times 10^{20}$ FLOPs）为横轴、决策准确率 Decision Accuracy（$0.3$ 至 $0.9+$）为纵轴，比较了 4M 至 1B 各尺度单点评测与多尺度拟合（Multi-Scale Fit，绿星）。图中标注：在 150M 规模上预训练 25 个数据集，即可对 1B 规模上这 25 个数据集的两两优劣对比达到约 80% 的预测准确率；相比之下，复杂的多尺度外推拟合在极小算力下并不一定优于直接取小模型表现最优的数据集。

---

### Slide 24 · 数据重复下的缩放定律（Scaling laws under data repetition）

![Slide 24：Muennighoff 等人数据受限语言模型缩放定律与有效 Token 公式](/assets/slides/lec09/slide-24.jpg)

在实践中，我们拥有的数据是有限的——重复训练样本会如何影响缩放行为？

**论文来源**：*Scaling Data-Constrained Language Models*（Niklas Muennighoff、Alexander M. Rush、Boaz Barak、Teven Le Scao、Aleksandra Piktus、Nouamane Tazi、Sampo Pyysalo、Thomas Wolf、Colin Raffel）。

**有效数据量公式**：

$$D' = U_D + U_D R_D^* \left(1 - e^{-\frac{R_D}{R_D^*}}\right)$$

其中各符号定义为：
- $D'$：有效数据量（Effective data）
- $U_D$：唯一 Token 总数（Unique tokens）
- $R_D^*$：衰减常数（Constant）
- $R_D$：重复次数（Repetition）

**图表解析**：
- **左图（Return on compute when repeating，重复训练时的算力回报）**：横轴为总训练 Token 数与 Epoch 数（12B 对应 1 epoch，48B 对应 4 epochs，120B 对应 10 epochs，480B 对应 40 epochs，1.2T 对应 100 epochs），纵轴为最终测试损失 Final test loss（2.0 至 3.4）。橙色点线表示“假设重复数据与新数据等价”的理想曲线，橙色实线为数据受限缩放定律预测曲线（与实测点吻合）。图中标明三个阶段：
  - **约 4 个 epoch 以内**：重复数据几乎与全新数据一样有效；
  - **4 至 40 个 epoch**：继续重复的边际收益迅速递减；
  - **达到约 40 个 epoch 时**：继续重复数据几乎毫无价值。
- **右图（Allocating compute when repeating，数据重复下的算力分配）**：横轴为 Token 数（及 Epoch 数），纵轴为参数量 Parameters，蓝色虚线表示 $10^{22}$ FLOPs 的等算力线（IsoFLOP）。黑色实线代表“假设重复数据等价于新数据”的有效前沿，红橙渐变粗线代表数据受限缩放定律给出的有效前沿。在 $10^{22}$ FLOPs 预算下，常规前沿会选择 8.67B 参数 + 178B Token（7.1 epochs），最终 Loss 为 **2.376**；而数据受限前沿转向 6.34B 参数 + 242B Token（9.7 epochs），实现更低的 Loss **2.359**。

---

### Slide 25 · 算力无界设定下的缩放定律

![Slide 25：Kim 等人无限算力预训练研究——过拟合现象与正则化/集成突破下界](/assets/slides/lec09/slide-25.jpg)

**论文来源**：*Pre-training under infinite compute*（Konwoo Kim、Suhas Kotha、Percy Liang、Tatsunori Hashimoto，Stanford University）。

**两条重要警示**（Important notes）：

1. 如果盲目套用，缩放定律可能会“**失效**”（break）。
2. 缩放定律本质上是针对特定配方的性能边界（注：幻灯片原文写作 lower bounds，意指当前标准配方下的基线，因此你总有可能通过更优方法做得更好）。

**三幅实验图表与调优表解析**：
- **左图（Increasing epoch count，增大 Epoch 数）**：横轴为 Epochs（1、2、4、8、16、32、64、128），纵轴为验证损失 Loss（3.8 至 5.0）。曲线呈剧烈的 V/U 形：损失从 1 epoch 时的约 5.0 下降到 8 epochs 时的最低点（约 3.79），随后因严重过拟合迅速反弹，到 128 epochs 时回升至近 5.0。下方调优超参数表：1 epoch 与 8 epochs 最优学习率为 `1e-3`，128 epochs 为 `3e-3`。
- **中图（Increasing parameter count，增大参数量）**：横轴为参数量（150M、300M、600M、1.4B），纵轴为 Loss。在固定有限数据下，增大模型规模很快触及平台期（Loss 维持在 3.76–3.83 附近）。下方调优表：150M（LR `3e-3`，8 epochs）、300M（LR `1e-3`，8 epochs）、600M（LR `1e-3`，4 epochs）、1.4B（LR `3e-4`，4 epochs）。
- **右图（Varying seed token count $D$，改变种子 Token 数）**：横轴为种子 Token 数 $D$（209M、419M、839M、1.67B），纵轴为 Loss（2.6 至 3.8），对比三种方案的渐近缩放曲线：
  - 标准配方（Standard recipe，红线）：拟合式 $1.30 / D^{0.23} + 1.89$
  - 正则化渐近线（Regularized asymptotes，紫线）：拟合式 $1.03 / D^{0.23} + 1.96$
  - 集成学习渐近线（Ensemble asymptotes，黄线）：拟合式 $0.88 / D^{0.24} + 1.90$
  这表明引入强正则化与模型集成，可在相同数据量下大幅突破标准配方的缩放上限。

---

### Slide 26 · 考虑数据有限性的数据筛选缩放定律

![Slide 26：Goyal 等人数据筛选缩放定律——质量与数量的算力自适应权衡](/assets/slides/lec09/slide-26.jpg)

既然重复数据的价值会不断贬值……那么**数据筛选策略就应当随计算规模自适应调整**（Data selection should then be adaptive to scale）！

**论文来源**：*Scaling Laws for Data Filtering—Data Curation cannot be Compute Agnostic*（Sachin Goyal、Pratyush Maini、Zachary C. Lipton、Aditi Raghunathan、J. Zico Kolter，卡内基梅隆大学 & 博世人工智能中心）。

**左侧概念图解（三栏）**：
1. **网页数据非同质**（Web Data is Non-Homogenous）：数据池按质量从高到低分为 E、D、C、A、B、F 多个质量桶（Bucket）。
2. **数据筛选的质量-数量权衡**（Quality-Quantity Tradeoff, QQT）：横轴表示随着 Epoch 1 → Epoch 2 → Epoch 3 推进，重复数据的效用逐渐降低；纵轴表示向下扩展纳入质量更低的数据桶（E → D → C）。对比 Pool 1（仅取 E+D 但重复 3 轮）与 Pool 2（取 E+D+C 但仅重复 2 轮）。
3. **最优数据池随总算力而变化**（Best Data Pool Changes with Total Compute）：小算力下只用最高质量的 E；中等算力下扩展为 E+D；大算力下进一步扩展为 E+D+C。

**右图解析（Estimated Scaling Curves，ImageNet-1k 估计误差 vs 已见总训练样本数，单位百万）**：对比了仅用 Bucket E（绿）、E+D 即 Pool 1（蓝）、E+D+C 即 Pool 2（红）以及 E+D+C+A（黄）四条曲线（实线为公式预测，离散点为真实评测）。两条竖直虚线将横轴分为三大算力区：
- **小算力区**（Small Compute）：高度激进的筛选最优（仅用 Bucket E 误差最低）；
- **中等算力区**（Medium Compute）：适度筛选最优（Bucket E 开始饱和，E+D 反超）；
- **大算力区**（Large Compute）：较宽松的筛选最优（E+D 也趋于饱和，E+D+C 及 E+D+C+A 最终胜出）。

---

### Slide 27 · 小结：数据缩放定律

![Slide 27：数据缩放定律阶段小结](/assets/slides/lec09/slide-27.jpg)

**小结：数据缩放定律**（Recap: data scaling laws）

- 对数数据规模与对数误差之间存在惊人的线性关系
- 这一规律跨越不同数据领域与不同模型架构普遍成立
- 理论理解：与统计学泛化上界类似（例如均值估计与非参数估计的示例）
- 工程应用：直接指导数据采集、配比与数据清洗筛选（data collection / curation）

---

## Part 3：面向模型工程的超参数缩放定律

### Slide 28 · 面向模型工程的缩放定律

![Slide 28：从数据缩放转向模型工程缩放的核心动机](/assets/slides/lec09/slide-28.jpg)

现在进入开篇承诺的核心主题：**模型缩放**（model scaling）！

**我们的动机**：如何高效地设计超大规模语言模型？
- LSTM 还是 Transformer？
- Adam 还是 SGD？

**如何分配有限的资源？**
- 将模型训练更长时间，还是训练更大的模型？
- 收集更多数据，还是购买更多 GPU？

缩放定律提供了一套简洁的流程来回答这些问题。

---

### Slide 29 · 超参数选择问题清单

![Slide 29：基于经典 Kaplan 论文讨论的四类超参数选择](/assets/slides/lec09/slide-29.jpg)

我们将结合经典的 Kaplan 缩放定律论文，逐一考察以下几类设计选择：

- **模型架构**（Architecture）
- **优化器**（Optimizer）
- **宽高比 / 深度**（Aspect ratio / depth）
- **批大小**（Batch size）

---

### Slide 30 · 1. 模型架构：Transformer vs LSTM

![Slide 30：Kaplan 论文中 Transformer 与 LSTM 的非嵌入参数缩放对比](/assets/slides/lec09/slide-30.jpg)

**问（Q）**：Transformer 比 LSTM 更好吗？

- **暴力做法**（Brute force way）：豪掷数千万美元去训练一个 LSTM 版本的 GPT-3。
- **缩放定律做法**（Scaling law way）：在小至中等规模上绘制两条架构的缩放曲线并外推（[Kaplan+ 2021]）。

**图表解析**：横轴为非嵌入参数量 Parameters (non-embedding)（对数刻度，$10^5$ 至 $10^9+$），纵轴为测试损失 Test Loss（$2.4$ 至 $5.4$）。蓝色曲线代表 Transformers，红色系三条曲线分别代表 1 层、2 层与 4 层 LSTMs。在跨越四个数量级的参数规模上，Transformer 不仅在任意同等参数量下都保持更低的测试损失，且与 LSTM 之间的性能差距随规模扩大持续保持甚至拉大——无需花数千万美元即可提前做出决策。

---

### Slide 31 · 1. 多种架构的跨尺度缩放对比

![Slide 31：Tay 等人 2022 年十余种 Transformer 变体架构的跨尺度缩放实验](/assets/slides/lec09/slide-31.jpg)

**Tay et al. (2022) 的跨架构缩放研究**（Cross-architecture scaling in Tay et al 2022）

**图表解析**：
- **左图**：横轴为 FLOPS（$1.1\times 10^{12}$ 至 $8.4\times 10^{14}$），纵轴为负对数困惑度 Negative Log-Perplexity（$-3.0$ 至 $-1.4$，越高越好），汇总了十余种架构家族在不同规模下的表现。
- **右侧 11 幅子图**：分别将标准 Transformer（绿线）与 11 种备选架构（红线）逐一对比（横轴 FLOPS，纵轴 Negative Log-Perplexity）：
  - (a) ALBERT、(b) DConv、(c) Evolved、(d) Funnel
  - (e) Transformer-GLU、(f) LConv、(g) MLP Mixer、(h) MoS Transformer
  - (i) Performer、(j) Switch Transformer、(k) Universal Transformer
- **工程启示**：许多在小规模或特定维度看似有吸引力的架构（如 ALBERT、Performer、MLP Mixer、LConv、DConv），在按 FLOPS 缩放时整体明显落后于标准 Transformer；仅有少数架构（如 Transformer-GLU 与稀疏路由的 Switch Transformer）能够在扩展算力时追平甚至超越标准 Transformer。

---

### Slide 32 · 2. 优化器选择：Adam vs SGD

![Slide 32：Hestness 2017 年在深度循环高速网络上对比 Adam 与 SGD 的缩放曲线](/assets/slides/lec09/slide-32.jpg)

**Adam 与 SGD 相比表现如何？**（[Hestness+ 2017]）

**图表解析**：横轴为训练数据字符数 Training Data Set Size, Number of Chars（对数刻度，$2^{19}$ 至 $2^{27}$），纵轴为最小验证损失 Minimum Validation Loss（对数刻度，$0.86$ 至 $1.59$），实验架构为 10 层循环高速网络（Depth-10 RHNs）：
- **SGD 拟合曲线**（蓝线与绿虚线）：$\varepsilon(m) = 5.37 \, m^{-0.094}$
- **Adam 拟合曲线**（橙线与红虚线）：$\varepsilon(m) = 5.25 \, m^{-0.095}$

两条曲线斜率几乎完全一致，但 Adam 具有稳定且显著更低的截距（即达到同等验证损失所需的数据量远少于 SGD）。

**注**：该实验发表于 2017 年，早于 Transformer 普及时代；图中的 RHN 指循环高速网络（Recurrent Highway Networks）。

---

### Slide 33 · 3. 深度与宽度：网络层数的影响

![Slide 33：不同层数 Transformer 的非嵌入参数量与测试损失关系](/assets/slides/lec09/slide-33.jpg)

模型变深还是变宽会产生巨大差异吗？（Does depth or width make a huge difference?）

**图表解析**：横轴为非嵌入参数量 Parameters (non-embedding)（对数刻度，$10^3$ 至 $10^9+$），纵轴为测试损失 Test Loss（$2$ 至 $7$），对比 1 Layer、2 Layers、3 Layers、6 Layers 与 $>6$ Layers 五组曲线。

- **1 层与 2 层之间存在巨大差异**（1 Layer 曲线明显高于其余所有曲线）。
- **在 $10^7$ 参数规模以下，继续增加层数呈现明显的边际收益递减**（2 层、3 层、6 层与 $>6$ 层的曲线在很大区间内几乎完全重合）。

---

### Slide 34 · 3. 深度与宽度及其他 Transformer 超参数

![Slide 34：Kaplan Figure 5——前馈倍率、宽高比与注意力头维度对损失的微弱影响](/assets/slides/lec09/slide-34.jpg)

像宽高比（aspect ratio）这样的超参数是否依赖于模型规模？

**图表解析（Kaplan et al. Figure 5，纵轴均为相对损失增幅 Loss Increase，0% 至 10%）**：
- **左图（Feed-Forward Ratio，$d_{\text{ff}} / d_{\text{model}}$，50M 参数）**：对比 $n_{\text{head}} = 8$（蓝）与 $d_{\text{model}} / n_{\text{head}} = 64$（橙）。在倍率 $1$ 至 $4$ 之间曲线几乎完全平坦（损失增幅接近 0%），超过 $10$ 之后才明显上升。
- **中图（Aspect Ratio，$d_{\text{model}} / n_{\text{layer}}$）**：覆盖 50M、274M、1.5B 三种参数规模。图中标注：**“宽广范围内的架构形状均能达到相近的性能”**（A wide range of architectures achieve similar performance，宽高比在约 $10$ 至 $300$ 之间损失变化微乎其微）。
- **右图（Attention Head Dimension，$d_{\text{model}} / n_{\text{head}}$，25M 参数）**：覆盖 $d_{\text{model}} = 256, 512, 1024$，在头维度 $10$ 至 $256$ 之间几乎平坦。图中标注误差标尺：**22% 的额外算力可以补偿 1% 的损失增加**（22% additional compute compensates for 1% loss increase）。

**原图注完整译文（Figure 5）**：当非嵌入参数总数 $N$ 保持固定时，模型性能对模型形状的依赖极其微弱。在很宽的形状变化范围内，损失仅波动几个百分点。不同配置间细微的参数量差异已通过 $L(N)$ 拟合基线予以校正。特别是宽高比可以变化达 **40 倍** 之多而仅轻微影响性能；例如，$(n_{\text{layer}}, d_{\text{model}}) = (6, 4288)$ 的浅宽模型所达到的损失，与 $[\text{RWC}^+19]$（GPT-2）使用的 $(48, 1600)$ 深窄模型相比差距在 3% 以内。

---

### Slide 35 · 3. 深度与宽度：但并非所有参数生而平等

![Slide 35：计入嵌入层参数与剔除嵌入层参数的缩放曲线对比](/assets/slides/lec09/slide-35.jpg)

此前我们一直在笼统地谈论“参数”，但**并非所有参数都是等价的**（not all parameters are equal）：

**图表解析（左右对比图）**：
- **左图（Parameters with embedding，含嵌入层总参数量）**：包含 0 Layer 至 $>6$ Layers。不同层数的曲线严重分离、弯曲且无法坍缩到同一条幂律直线上（例如 0 层模型即纯词嵌入模型在损失 6 左右迅速停滞）。
- **右图（Parameters non-embedding，剔除嵌入层的非嵌入参数量）**：一旦剔除词嵌入层参数，2 层及以上的各深度模型便高度整齐地坍缩至同一条对数线性直线上。

**核心结论**：**嵌入层参数的行为与主体层参数截然不同！**（Embedding layer parameters don’t behave the same!）

**相关延伸**：近期关于混合专家模型（Mixtures of Experts，MoE）缩放定律的论文也在探讨不同参数角色（总参数 vs 激活参数）的价值差异。

---

### Slide 36 · 补充讨论：“参数的价值”与 MoE 稀疏缩放定律

![Slide 36：Abnar 等人 2025 年关于 MoE 最优稀疏度、总参数与激活参数的缩放定律](/assets/slides/lec09/slide-36.jpg)

在混合专家模型（MoE）中，我们预期参数的缩放规律将发生显著变化。

**论文来源**：*Parameters vs FLOPs: Scaling Laws for Optimal Sparsity for Mixture-of-Experts Language Models*（Samira Abnar、Harshay Shah、Dan Busbridge、Alaaeldin Mohamed Elnouby Ali、Josh Susskind、Vimal Thilak，Apple & MIT）。

**图表解析**：
- **左图 (b) 最优总参数量 $N^*$**：横轴为总参数量 $N$（178M 至 26B），纵轴为预训练损失 $L$（2.2 至 3.1），颜色表示 MoE 稀疏度 $S$（0% 至 95%）。随着稀疏度提高（颜色由橙变紫），每条等算力曲线的最低点（星号标记的最优总参数量）不断向右下方移动——意味着更高稀疏度允许在相同 FLOPs 下容纳更多总参数并获得更低损失。
- **中图 (c) 最优激活参数量 $N_a^*$**：横轴为激活参数量 $N_a$（178M 至 4B），纵轴为预训练损失 $L$（2.2 至 2.7）。随着稀疏度提高，最优激活参数量反而在向左下方移动（以更少的激活参数达成更低的损失）。
- **右图 (b) 稀疏度与激活参数上的三维 IsoFLOP 曲面**：展示损失 $\mathcal{L}$（2.1 至 2.8）随激活参数量 $N_{\text{active}}$ 与 MoE 稀疏度 $S$（0% 至 98%）联合变化的光滑曲面结构。

---

### Slide 37 · 4. 批大小：临界批大小（Critical batch size）

![Slide 37：McCandlish 等人 2018 年大批量训练的梯度噪声尺度与加速上限](/assets/slides/lec09/slide-37.jpg)

**论文来源**：*An Empirical Model of Large-Batch Training*（Sam McCandlish、Jared Kaplan、Dario Amodei 及 OpenAI Dota Team）。

- **批大小（Batch size）**：众所周知，超过某一阈值后，增大批大小会出现强烈的边际收益递减。
- **临界批大小（Critical batch size）**：进入收益递减区间之前的最小样本数（这在数学上究竟意味着什么？）。

**图表解析**：
- **左图（梯度方差几何直觉）**：背景为损失等高线（$1.00$ 向中心递减至 $0.02$）。小批量（Smaller batch，红色）梯度噪声张角宽、方向偏差大，步长稍大就容易越界发散（红叉）；大批量（Larger batch，蓝色）梯度方差锥更窄，方向更精准指向极小值，支持更大的有效步长。
- **右图（Predicted Training Speed，预测训练速度）**：横轴为批大小与梯度噪声尺度之比 $B / \mathcal{B}$（对数刻度，$10^{-2}$ 至 $10^2$），纵轴为归一化最优步长进展 $\epsilon_{\text{opt}}(B) / \epsilon_{\text{max}}$（对数刻度，$10^{-2}$ 至 $10^0$）。
  - 当 $B / \mathcal{B} < 1$（虚线左侧）：处于**完美缩放区**（Perfect scaling），批大小翻倍可带来近乎线性的并行加速；
  - 当 $B / \mathcal{B} > 1$（虚线右侧）：进入**无效缩放区**（Ineffective scaling），继续增大批大小几乎不再减少所需优化步数，只会白白消耗额外算力。

---

### Slide 38 · 4. 临界批大小的精确定义

![Slide 38：临界批大小的步数-样本数权衡方程与精确公式](/assets/slides/lec09/slide-38.jpg)

**更精确地说，什么是临界批大小？**

- 选定一个目标损失值（target loss），在不同批大小下训练至该目标损失，记录两项指标：
  1. 所需的优化步数 $S$（Steps needed）；
  2. 所需的训练样本总数 $E$（Examples needed，满足 $E = B \cdot S$）。
- 对批大小 $B$ 进行扫描（sweep over batches）。

由此得到的 $(S, E)$ 权衡曲线大致遵循如下双曲线方程：

$$\frac{S}{S_{\min}} - 1 = \left(\frac{E}{E_{\min}} - 1\right)^{-1}$$

在该曲线上拟合出最小步数渐近线 $S_{\min}$ 与最小样本数渐近线 $E_{\min}$，并定义**临界批大小**为二者的比值：

$$\mathcal{B}_{\text{crit}} = \frac{E_{\min}}{S_{\min}}$$

这一取值恰好平衡了方程两侧（即令 $S = 2 S_{\min}$ 且 $E = 2 E_{\min}$），在“步数最少（时间最优）”与“样本最少（算力最优）”之间取得折中，给出大约为各自最优值 **2 倍** 的步数与数据遍历量。

**脚注补充**：理论推导声称，$\mathcal{B}_{\text{crit}}$ 近似等于**梯度协方差矩阵的迹与梯度范数平方之比**（即 $\text{tr}(\Sigma) / \|G\|^2$，梯度噪声尺度）。

---

### Slide 39 · 4. 批大小：临界批大小随损失目标的缩放

![Slide 39：临界批大小随 WebText2 训练损失下降呈幂律增长](/assets/slides/lec09/slide-39.jpg)

**核心规律**：**目标损失越小，临界批大小越大**（The smaller the loss target, the bigger the batch）。

**图表解析（Critical Batch Size vs. Performance）**：横轴为 WebText2 训练损失（从左到右递减：$10^1 \to 6 \to 4 \to 3$），纵轴为临界批大小 Critical Batch Size（单位 Tokens，对数刻度，$10^3$ 至 $10^6+$）。图中对比了 $N = 3\text{M}$（蓝线）与 $N = 85\text{M}$（橙线）模型的实测 $B_{\text{crit}}$、绿色梯度噪声尺度散点以及黑色虚线幂律拟合：

$$B_{\text{crit}} = 2.1 \times 10^8 \text{ tokens} \cdot L^{-4.8}$$

这表明临界批大小几乎仅取决于当前损失值 $L$，而几乎不直接依赖于模型规模 $N$；训练后期损失越低，梯度信噪比越低，越能有效利用大批量并行。

**最小等效算力公式**：

$$C_{\min}(C) \equiv \frac{C}{1 + B / B_{\text{crit}}(L)} \qquad (\text{在 } B \ll B_{\text{crit}} \text{ 时的最小算力})$$

---

### Slide 40 · 5. 学习率：$\mu\text{P}$ 与尺度感知的学习率选择

![Slide 40：Yang 2022 与 Yao 2024 的 muP 极大更新参数化与超参数跨宽度迁移表](/assets/slides/lec09/slide-40.jpg)

如果只是天真地直接放大模型——最优学习率会随模型规模而漂移。我们需要**尺度感知的初始化与学习率缩放方案**（scaling aware initialization and learning rate scaling）。

**左图解析（Yang et al., 2022）**：横轴为 $\log_2(\text{LearningRate})$（$-20$ 至 $-9$），纵轴为训练损失 Training Loss（$3.5$ 至 $7.0$），曲线颜色从浅到深对应模型宽度 Width 从 $128$ 倍增至 $8192$：
- **标准实践（Standard Practice，左子图）**：随着模型宽度增大，最优学习率持续向左漂移（`optimum shifts`），小模型调出的最优学习率在大模型上直接发散。
- **$\mu\text{P}$ 参数化（Our Work，右子图）**：不同宽度的训练曲线谷底精准对齐在同一学习率处（`optimum stable`），实现了跨宽度的零样本超参数迁移。

**右表完整转录与解析（Yao et al., 2024，Table 2）**：针对宽度为基准模型 $M$ 的 $r$ 倍的新模型 $M'$，给出 $\mu\text{P}$ 缩放规则。若某参数张量在模型宽度趋于无穷时有 2 个维度随之趋于无穷，则归为“类矩阵参数（matrix-like）”（如隐藏层全连接权重）；若仅有 1 个或 0 个维度趋于无穷，则归为“其他参数（others）”（注意：嵌入层属于“others”）。“输出层（output）”指将无穷维度映射到有限维度的层，即 Transformer 中的词表解码层（`lm_head`）。“乘子（multiplier）”是乘在参数张量上的常数因子，作用类似于 Softmax 温度系数。

| 超参数与权重类别（Hyperparameter / weight） | 基准模型 $M$ | 宽度放大 $r$ 倍的模型 $M' \sim r$ |
| :--- | :---: | :---: |
| AdamW 学习率（类矩阵参数，matrix-like） | $l$ | $l / r$ |
| AdamW 学习率（其他参数，others） | $l$ | $l$ |
| 初始化方差（类矩阵参数，matrix-like） | $\sigma$ | $\sigma / r$ |
| 初始化方差（其他参数，others） | $\sigma$ | $\sigma$ |
| 乘子（输出层，output） | $\tau$ | $\tau / r$ |
| 乘子（其他层，others） | $\tau$ | $\tau$ |

---

### Slide 41 · 警示：下游任务上的缩放行为可能大相径庭

![Slide 41：Tay 2023——上游困惑度平滑缩放与下游 SuperGLUE 剧烈分化的对比](/assets/slides/lec09/slide-41.jpg)

- **迄今为止的图景**：缩放高度可预测，且几乎仅取决于参数总数。
- **关键陷阱**（Catch）：**下游任务的缩放行为往往要难以预测得多**（[Tay et al., 2023]）。

**图表解析（横轴均为参数量 Params，$2.7\times 10^8$ 至 $1.7\times 10^{10}$，对数刻度）**：
- **左图（上游预训练指标：Negative Log-Perplexity，$-1.70$ 至 $-1.35$）**：不同深宽配比的模型（如 NL24、NL32、NL36、Large、NL8-XL、NL32-LG、NL6-XXL、NL8-XXL、XL、NL32-XL、NL12-XXL、NL6-XXXL、NL12-…）严密排列在一条单调递增的直线上，说明上游困惑度对形状极不敏感。
- **右图（下游微调指标：SuperGLUE Accuracy，72 至 80）**：同一批模型呈现出剧烈离散！例如极浅极宽的 `NL6-XXL`（约 73.6%）与 `NL6-XXXL`（约 75.2%），尽管参数量巨大且上游困惑度极佳，但在 SuperGLUE 上却惨败于参数量更小但更深的 `NL32-XL`（近 80%）与 `XL`（约 78%）。这说明仅看预训练损失可能掩盖架构形状对下游泛化能力的深远影响。

---

### Slide 42 · 若干令人惊讶的核心收获

![Slide 42：基于缩放定律的超参数设计三步流程](/assets/slides/lec09/slide-42.jpg)

**核心结论**：**超参数对大语言模型的影响可以在正式训练之前被预测！**
- 优化器选择（Optimizer choice）
- 模型深度（Model depth）
- 架构选择（Architecture choice）

**基于缩放定律的模型设计流程**（The scaling law based design procedure）：

1. 训练若干较小规模的模型；
2. 建立对应的缩放定律（例如对比 Adam 与 SGD 的缩放定律）；
3. 依据缩放定律的外推预测结果，为大模型选定最优超参数。

---

## Part 4：模型与数据的联合缩放、Chinchilla 与 IsoFLOPs

### Slide 43 · 缩放定律的一项核心用途：联合数据-模型缩放

![Slide 43：Rosenfeld 与 Kaplan 联合数据-模型缩放公式及三维误差曲面](/assets/slides/lec09/slide-43.jpg)

**问（Q）**：我们究竟需要更多数据，还是更大的模型？

- 显然，把海量数据喂给小模型会造成大量浪费（小模型容量很快饱和）。
- **联合数据-模型缩放定律**（Joint data-model scaling laws）定量刻画了数据量 $n$ 与模型规模 $m$ 之间的交互关系：

**来自 Rosenfeld et al. (2020)**：

$$\text{Error} = n^{-\alpha} + m^{-\beta} + C$$

**来自 Kaplan et al. (2020)**：

$$\text{Error} = \left[m^{-\alpha} + n^{-1}\right]^{\beta}$$

上述简洁公式对模型-数据联合误差曲面提供了惊人准确的拟合。

**右侧图表解析**：
- **右上图（Loss vs Model and Dataset Size）**：横轴为数据集 Token 数（$10^7$ 至 $10^{10}+$），纵轴为 Loss（$2.5$ 至 $4.5$），对比 393.2K、3M、25M、85M、302M 与 708M 六种参数量模型。393.2K 与 3M 小模型在 $10^8$ Token 后即早早进入水平平台期，而 708M 模型在 $10^{10}$ Token 上仍持续下降。
- **右下图（(a) Wiki103 交叉熵误差三维曲面）**：展示 $\log_{10}(\text{err})$ 随 $\log_2(\text{data fraction})$ 与 $\log_2(\text{model fraction})$ 联合变化的光滑二维流形及等高线投影。

---

### Slide 44 · 模型-数据联合缩放具有极高的外推精度

![Slide 44：Rosenfeld 2020 在 ImageNet 与 WikiText-103 上的小尺度拟合与大尺度外推验证](/assets/slides/lec09/slide-44.jpg)

**来自 Rosenfeld et al. (2020)**：仅在小数据集、小模型上拟合缩放指数，即可精准预测其余大尺度区域的表现。

**三幅子图解析**：
- **(a) 示意图（Illustration）**：横轴为数据比例 $\log_2(n/N)$，纵轴为模型比例 $\log_2(m/M)$。左下角绿色实心点为用于拟合的小模型-小数据实验，右上角红色实心点为待外推预测的大模型-大数据目标区域。
- **(b) ImageNet 外推验证**：横轴为实测 Top-1 误差，纵轴为预测 Top-1 误差（仅用模型比例 $1/16$、数据比例 $1/8$ 的子集拟合）。绿色拟合点与红色外推点紧密贴合 $y = x$ 对角线，相对偏差均值 $\mu = -4.5\%$、标准差 $\sigma = 4.681\%$。
- **(c) WikiText-103 外推验证**：横轴为实测测试损失，纵轴为预测测试损失（同样基于 $1/16$ 模型与 $1/8$ 数据拟合）。外推精度更高：$\mu = 0.5\%$、$\sigma = 1.689\%$。

**工程决策法则**：在数据规模与模型规模之间做权衡时，只需结合自身的算力/数据成本约束，直接优化联合目标 $n^{-\alpha} + m^{-\beta} + C$。

---

### Slide 45 · 案例研究：“最优”算力与数据权衡（Kaplan vs Chinchilla）

![Slide 45：Kaplan 2020 与 Hoffmann 2022 Chinchilla 最优参数量随算力缩放对比](/assets/slides/lec09/slide-45.jpg)

Rosenfeld 与 Kaplan 都预测了数据、模型规模与性能之间的定量关系。

- **Kaplan et al. (2020) 的结论**：$N_{\text{opt}} \propto C^{0.73}$，$D_{\text{opt}} \propto C^{0.27}$（随着算力 $C$ 增加，每个参数分配的 Token 数 $D_{\text{opt}} / N_{\text{opt}}$ 不断**减少**）。
- **Chinchilla（[Hoffmann et al., 2022]）的反驳**：认为 Kaplan 的拟合存在相当大的偏差。

**图表解析（Hoffmann et al., 2022）**：横轴为总计算量 FLOPs（$10^{17}$ 至 $10^{25}$，对数刻度），纵轴为最优参数量 Parameters（10M 至 1T，对数刻度）。
- 黑色虚线代表 Kaplan et al. (2020) 的陡峭预测线（斜率 $0.73$），此前的大模型 GPT-3（175B，红星）、Gopher（280B，橙星）与 Megatron-Turing NLG（530B，紫星）均落在该线附近（显著过参数化、数据训练不足）。
- 蓝、橙、绿三条实线代表 Chinchilla 的三种拟合方法（斜率接近 $0.50$），Chinchilla（70B，青星）精准落在该最优前沿上。

---

### Slide 46 · 深入 Chinchilla：三种缩放定律拟合方法

![Slide 46：Chinchilla 三种拟合方法与 Kaplan 的幂律指数对比表](/assets/slides/lec09/slide-46.jpg)

Chinchilla 作者提出了 **3 种** 拟合缩放定律的方法——接下来我们将逐一剖析。除方法 3 外，其余方法给出的幂律指数几乎一致（稍后将解释方法 3 的异常）。

**表格完整转录（$N_{\text{opt}} \propto C^a$ 与 $D_{\text{opt}} \propto C^b$ 的拟合系数对比）**：

| 拟合方法（Approach） | 参数量指数 $a$（$N_{\text{opt}} \propto C^a$） | 数据量指数 $b$（$D_{\text{opt}} \propto C^b$） |
| :--- | :---: | :---: |
| 1. 训练曲线下包络最小值（Minimum over training curves） | $0.50\ (0.488,\ 0.502)$ | $0.50\ (0.501,\ 0.512)$ |
| 2. 等算力曲线（IsoFLOP profiles） | $0.49\ (0.462,\ 0.534)$ | $0.51\ (0.483,\ 0.529)$ |
| 3. 损失函数的参数化联合建模（Parametric modelling of the loss） | $0.46\ (0.454,\ 0.455)$ | $0.54\ (0.542,\ 0.543)$ |
| Kaplan et al. (2020) | $0.73$ | $0.27$ |

---

### Slide 47 · 方法 1：训练曲线下包络最小值（Minimum over runs）

![Slide 47：Chinchilla Figure 2——训练曲线下包络提取最优参数与 Token 数](/assets/slides/lec09/slide-47.jpg)

与 Kaplan 论文中的 FLOPs 曲线图类似——**所有训练曲线并集的下包络最小值（minimum over the union of all training curves）遵循幂律分布**。

**图表解析与原图注完整译文（Figure 2 | Training curve envelope）**：
- **左图**：展示全部训练实验（Training loss vs FLOPS，$10^{17}$ 至 $10^{22}$）。模型规模从 70M 覆盖至 10B（紫色到黄色），每个模型分别使用 4 种不同的余弦学习率衰减周期长度（cosine cycle lengths）进行训练。从中提取每个 FLOP 点上损失最低的下包络点集。
- **中图**：利用下包络点拟合给定算力预算下的最优模型参数量（Parameters vs FLOPs）。绿色参考线标出了按 Gopher 算力预算（$5.76 \times 10^{23}$ FLOPs）外推的最优规模：**67B 参数**。
- **右图**：同样利用下包络点拟合最优训练 Token 总数（Tokens vs FLOPs）。绿色参考线标出 Gopher 算力预算下的最优数据量：**1.5T Tokens**。

---

### Slide 48 · 方法 2：IsoFLOPs 等算力曲线

![Slide 48：Chinchilla Figure 3——9 档 IsoFLOP 抛物线谷底提取与外推](/assets/slides/lec09/slide-48.jpg)

选定一系列固定的 FLOP 预算，在每个预算下改变模型总参数量（同步调整训练 Token 数以保持总 FLOPs 恒定），对所得的一组凸形抛物线曲线取极小值——**这些谷底极小值点在双对数坐标下构成一条清晰的幂律直线**。

**图表解析与原图注完整译文（Figure 3 | IsoFLOP curves）**：
- **左图**：展示了 9 档固定算力预算的等算力曲线（$6\times 10^{18}$、$10^{19}$、$3\times 10^{19}$、$6\times 10^{19}$、$10^{20}$、$3\times 10^{20}$、$6\times 10^{20}$、$10^{21}$、$3\times 10^{21}$ FLOPs），横轴为参数量（100M 至 30B），纵轴为训练损失（2.0 至 3.2）。每次训练的余弦衰减周期均严格匹配目标 FLOP 预算。每条曲线均呈现清晰的损失谷底，表明给定 FLOP 预算存在唯一的最优模型规模。
- **中图与右图**：利用这 9 个谷底的位置，在大尺度上外推最优模型规模（Parameters vs FLOPs）与最优训练 Token 数（Tokens vs FLOPs）。绿色参考线给出在 Gopher 算力预算下的最优配置预测：**63B 参数**与 **1.4T Tokens**。

---

### Slide 49 · 方法 3：参数化联合拟合（Joint fits）

![Slide 49：Chinchilla Figure 4——参数化损失模型等高线与 IsoFLOP 切片](/assets/slides/lec09/slide-49.jpg)

在“模型规模–数据规模”二维网格上运行大批模型，使用最小二乘（实际论文采用 Huber 损失 + L-BFGS）拟合一个联合参数化缩放定律 $\hat{L}(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$。

**图表解析与原图注完整译文（Figure 4 | Parametric fit）**：
- **左图（IsoLoss contours，等损失轮廓图）**：横轴为训练算力 Training FLOPs（$10^{18}$ 至 Gopher 预算），纵轴为模型规模 Model size（100M 至 100B）。图中绘制了拟合曲面 $\hat{L}(N, D)$ 的等损失轮廓线、实测数据点（Empirical data）、对应右图各算力预算的竖直虚线切片（IsoFLOPs slice），以及蓝色的**有效前沿**（Efficient frontier，双对数空间中的直线，穿过每条等损失轮廓线上 FLOPs 最小的点）。在 Gopher 算力预算下，该方法预测的最优模型规模为 **40B 参数**（明显低于方法 1 的 67B 与方法 2 的 63B）。
- **右图（IsoFLOPs slices，等算力切片）**：横轴为模型规模（100M 至 40B+），纵轴为 Loss（2.00 至 5.00），展示各档 FLOPs 预算（$6\times 10^{18}$ 至 $3\times 10^{21}$ 以及 Gopher 预算虚线）下参数化模型预测曲线与实测散点的吻合度。

---

### Slide 50 · 为何 Kaplan 与 Chinchilla 之间存在如此巨大的分歧？

![Slide 50：Kaplan 与 Chinchilla 拟合斜率巨大差异的设问](/assets/slides/lec09/slide-50.jpg)

- **Kaplan 的结论**：$N_{\text{opt}} = C^{0.73}$，$D_{\text{opt}} = C^{0.27}$（每参数分配的 Token 数随算力 $C$ 递减）。
- **图中对比**：同 Slide 45，在 $10^{23}$–$10^{24}$ FLOPs 量级上，Kaplan 虚线预测的最优参数量比 Chinchilla 实线高出一个数量级以上。

**核心追问**：明明双方都在拟合联合缩放定律，为什么会得出如此截然不同的结论？

---

### Slide 51 · 解释 1：末层算力、过长 Warmup 与优化器调参

![Slide 51：Porian 等人逐步消融复现并弥合 Kaplan 与 Chinchilla 分歧的流程图](/assets/slides/lec09/slide-51.jpg)

**论文来源**：*Resolving Discrepancies in Compute-Optimal Scaling of Language Models*（Tomer Porian、Mitchell Wortsman、Jenia Jitsev、Ludwig Schmidt、Yair Carmon）。

**三大原因拆解**：
- Kaplan 在统计参数量与算力时**剔除了最后一层（词表输出/嵌入层）的参数与 FLOPs**；
- 在极小算力预算下，Kaplan 使用的**学习率预热（warmup）步数过长**；
- （如果批大小与学习率经过恰当调优，学习率衰减策略本身或许并非决定性因素。）

**消融路径图解析（每步均对比拟合幂律红虚线、Hoffmann 定律黑点划线与 Kaplan 定律灰点线，并报告在 Chinchilla 算力 $C_C$ 下外推的最优参数量 $N^*(C_C)$）**：
1. **(a) 复现 Kaplan 设定**（Reproducing Kaplan et al.）：$a = 0.835\ (0.82, 0.85)$，$N^*(C_C) = 3\text{T}\ (3\text{T}, 4\text{T})$；
2. **(b) 计入末层 FLOPs**（Counting last layer FLOPs）：$a$ 降至 $0.706\ (0.69, 0.72)$，$N^*(C_C) = 787\text{B}\ (630\text{B}, 916\text{B})$；
3. **(c) 修正过长 Warmup**（Correcting warmup）：$a$ 进一步降至 $0.602\ (0.59, 0.62)$，$N^*(C_C) = 292\text{B}\ (249\text{B}, 355\text{B})$；
4. **(d) 仅加入余弦衰减（不调优优化器）**（Cosine decay, no tuning）：$a = 0.571\ (0.56, 0.59)$，$N^*(C_C) = 183\text{B}\ (152\text{B}, 240\text{B})$；
5. **(e) 调优优化器（甚至无需学习率衰减）**（Optimizer tuning, no decay）：$a = 0.497\ (0.49, 0.50)$，$N^*(C_C) = 77\text{B}\ (70\text{B}, 86\text{B})$——与 Chinchilla（Hoffmann 定律）几乎完全重合。

---

### Slide 52 · 解释 2：非嵌入参数口径选择与小尺度非线性效应

![Slide 52：Pearce 与 Song 2024 年通过嵌入参数口径统一 Kaplan 与 Chinchilla 缩放定律](/assets/slides/lec09/slide-52.jpg)

**论文来源**：*Reconciling Kaplan and Chinchilla Scaling Laws*（Tim Pearce，Microsoft Research；Jinyeop Song，MIT；OpenReview 审稿链接 `https://openreview.net/forum?id=NLoaLyuUUF`）。

**核心解释**：**非嵌入参数 vs 总参数的统计口径选择，叠加小规模区间上的微弱非线性弯曲**（Non-embedding vs total param choice + small nonlinearities）。

**流程图与右图解析**：
1. **起点**：直接取 Chinchilla 拟合好的真实损失公式：

$$\text{Loss}(N_T, D) = \frac{482}{N_T^{0.35}} + \frac{2085}{D^{0.37}} + 1.82$$

   并据此生成 Kaplan 实验所覆盖的小至中等规模区间（1k 至 1.5B 参数）的合成训练曲线。
2. **上方分支（Chinchilla 口径）**：以**总参数量 $N_T$** 与总算力 $C_T$ 求算力最优前沿，拟合出的幂律系数为 **$0.51$**（$N_T^* \propto C_T^{0.51}$），与 Chinchilla 报告的 $0.50$ 几乎一致。
3. **下方分支（Kaplan 口径）**：在**同一组合成曲线**上，仅仅改用**非嵌入参数量 $N_{\setminus E}$** 与非嵌入算力 $C_{\setminus E}$ 求最优前沿，在该局部区间拟合出的幂律系数立刻跃升至 **$0.78$**（$N_{\setminus E}^* \propto C_{\setminus E}^{0.78}$），与 Kaplan 报告的 $0.73$ 高度吻合！
4. **右图解析（解析曲线的双渐近行为）**：小模型时词嵌入参数占总参数比例极高，导致 $N_{\setminus E}^*$ 随 $C_{\setminus E}$ 在双对数图上呈现平滑弯曲——在局部小尺度区间近似斜率 $0.78$ 的直线 $\log(N_{\setminus E}^*) = 0.78\log(C_{\setminus E}) - 15.00$（蓝线），而进入大模型区间（嵌入层占比可忽略）后自动平滑过渡到斜率 $0.51$ 的直线 $\log(N_{\setminus E}^*) = 0.51\log(C_{\setminus E}) - 3.16$（黄线）。

---

### Slide 53 · 有趣的补充：Chinchilla 方法 3 中的拟合误差

![Slide 53：Besiroglu 等人 2024 年通过数据取证修正 Chinchilla 方法 3 拟合偏差](/assets/slides/lec09/slide-53.jpg)

**补充说明**：原论文中的方法 3（参数化联合拟合）很可能存在实现缺陷。后续研究者（[Besiroglu et al., 2024]）进行了“数据取证”（data forensics），从原论文图表中恢复了原始实验数据并重新拟合，结果与方法 1 和方法 2 高度一致！

**图表解析**：
- **左图（Residuals 残差分布图）**：对比原论文 Hoffmann et al. 的拟合残差（绿色小提琴图，整体显著偏负，中位数在 $-0.05$ 附近，说明优化器未收敛至全局最优）与 Besiroglu 等人重新拟合后的残差（蓝色小提琴图，精准对称分布于 $0.00$ 零均值线两侧）。
- **右图（Optimal tokens per parameters ratio vs Training compute FLOP）**：横轴为训练算力（$10^{19}$ 至 $10^{27}$ FLOP），纵轴为最优 Token-参数比 $D/N$。
  - 原论文方法 3（绿线）预测最优 $D/N$ 会随算力急剧上升（置信带过窄），与 Chinchilla 模型实际位置严重脱节；
  - 修正后的拟合（蓝线与阴影置信带）保持在经典的 **$D/N = 20$ 经验法则**（灰色虚线）附近，且完美穿过 Chinchilla 70B 模型的实测黑点。

---

### Slide 54 · 重要提醒：训练最优往往不是你真正想要的

![Slide 54：从 GPT-3 到 Llama 3 的每参数训练 Token 数演进与推理驱动的过训练范式](/assets/slides/lec09/slide-54.jpg)

Chinchilla 旨在告诉你：在**固定训练算力预算**下，怎样配置参数与数据能得到最好的模型。但在真实的生产部署中，**绝大多数算力消耗发生在推理阶段**（inference）……因此我们应当进行“**过训练**”（over-train，即采用更小的模型架构，喂入远超 Chinchilla 推荐值的 Token 数）。

历代主流语言模型的“每参数训练 Token 数（tokens / param）”演进：

- **GPT-3**：2 tokens / param
- **Chinchilla**：20 tokens / param
- **LLaMA 65B**：22 tokens / param
- **Llama 2 70B**：29 tokens / param
- **Mistral 7B**：110 tokens / param
- **Llama 3 70B**：215 tokens / param
- ……等等（… etc etc）

**经济学直觉**：模型预期的上线推理调用量越大，前期支付额外的训练成本把一个小而精的模型训练得更充分就越划算。

---

### Slide 55 · 无处不在的 IsoFLOPs

![Slide 55：IsoFLOPs 在扩散语言模型与 MoE 架构中的广泛应用](/assets/slides/lec09/slide-55.jpg)

像 **IsoFLOPs** 这样的方法实施起来相当简单，而且通常能得出非常干净清晰的结果。

**上排图表（扩散模型 vs 自回归模型，Diffusion - Gulrajani+ 2023）**：
- **左图与中图（Figure 5）**：分别绘制自回归模型（左，算力 $1.0\times 10^{16}$ 至 $2.6\times 10^{18}$ FLOPs）与扩散模型（中，算力 $4.0\times 10^{16}$ 至 $1.0\times 10^{19}$ FLOPs）的 IsoFLOP 曲线（验证集负对数似然 NLL vs 非嵌入参数量），每条预算曲线都呈现出清晰的抛物线谷底（星号标记）。
- **右图**：将两类模型谷底连线对比（NLL vs Non-Embedding FLOPs）。扩散模型（蓝线）与自回归模型（绿线）拥有近似平行的缩放斜率，但自回归模型保持恒定的低损失优势（更优的算力截距）。

**下排图表（混合专家模型，MoEs – Abnar+ 2025）**：
- **(a) 稀疏度与总参数量上的 IsoFLOP 曲面**：三维展示损失 $\mathcal{L}$（2.2 至 2.9）随总参数量 $N$ 与 MoE 稀疏度 $S$（0% 至 98%）的变化。
- **(b) 稀疏度与激活参数量上的 IsoFLOP 曲面**：三维展示损失 $\mathcal{L}$（2.1 至 2.8）随激活参数量 $N_{\text{active}}$ 与 MoE 稀疏度 $S$（0% 至 98%）的变化。

---

## 全讲总结

### Slide 56 · 模型与算力的缩放定律总结

![Slide 56：模型参数与算力缩放定律的工程指导价值](/assets/slides/lec09/slide-56.jpg)

**模型与算力的缩放定律**（Scaling laws for models and compute）

**对数线性关系同样延伸到了模型参数量与计算量之上！**

- **使我们能够基于小模型完成关键超参数决策**：
  - 选择优化器（Pick optimizer）
  - 选择模型架构与参数规模（Pick architecture and model sizes）
- **同时使我们能够做出明智的资源分配权衡**：
  - 更大的模型 vs 更多的数据？（Big models vs more data?）

---

### Slide 57 · 全讲回顾：令人惊叹且实用的缩放定律

![Slide 57：全讲核心要点回顾](/assets/slides/lec09/slide-57.jpg)

**回顾：缩放定律 —— 既令人惊叹又高度实用！**（Recap: scaling laws – surprising and useful!）

- **数据缩放**（Data scaling）：理解数据如何影响模型性能，具备清晰优雅的统计理论基础；
- **模型缩放**（Model scaling）：通过小模型规律外推，大幅降低大规模训练的试错与研发成本；
- **作为预测工具的缩放**（Scaling as prediction）：帮助我们判断究竟哪些问题可以通过“大力出奇迹（brute force）”的方式规模化解决。
