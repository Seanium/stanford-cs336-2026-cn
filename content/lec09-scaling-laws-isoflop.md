本讲为 Stanford CS336 Spring 2026 第九讲（Tatsunori Hashimoto 主讲），系统探讨大语言模型的**缩放定律（Scaling Laws）**：从早期经验样本复杂度与幂律收敛理论出发，剖析数据规模、数据分布偏移与数据重复对性能的影响；随后深入模型工程中的架构、优化器、深度/宽高比、临界批大小（Critical Batch Size）与 $\mu\text{P}$ 超参数缩放规律；最后对比 **Kaplan et al. (2020)** 与 **Chinchilla / Hoffmann et al. (2022)** 在算力-数据权衡上的三种拟合方法、二者产生分歧的深层原因，以及面向推理部署的“过训练（Over-training）”范式。

---

## 课程导入：为什么要认真对待 Scaling Laws？

### Slide 01 · 课程标题页

![Slide 01](/assets/slides/lec09/slide-01.jpg)

**Lecture 9：Scaling Laws 基础（CS336）**

本讲聚焦于大语言模型预训练中最核心的资源配置与预测科学问题：如何在耗资数千万美元启动大规模训练之前，通过小规模实验准确预测大模型行为并确定最优配置。

---

### Slide 02 · 认真对待缩放问题（Taking scaling seriously）

![Slide 02](/assets/slides/lec09/slide-02.jpg)

想象以下真实工程场景：

> 你的朋友借给你 **10,000 张 NVIDIA B200 GPU**，使用期为一个月，并请你打造一个优秀的开源语言模型。

你会怎么做？
- **组建基础设施团队与分布式训练框架**（对应 Assignment 2，A2）
- **构建高质量的预训练数据集**（对应 Assignment 4，A4）
- **运行一个大模型（但究竟该训练哪一个模型配置？？）** $\leftarrow$ **这正是本讲所处的位置。**

---

### Slide 03 · 缩放并非易事（Scaling isn’t easy）

![Slide 03](/assets/slides/lec09/slide-03.jpg)

模型变宽（wide）还是变深（deep）？设置多少个注意力头（heads）？选择哪种非线性激活函数（nonlinearity）？

- 图中展示了从 2017 年 Original Transformer、GPT、GPT-2、T5 (11B)、GPT-3 (175B)、mT5、Gopher (280B)、LaMDA、GPT-J、Chinchilla、PaLM (540B)、OPT (175B)、BLOOM (175B)、GPT-NeoX、GPT-4 到 2023 年 LLaMA (65B)、Llama 2 (70B)、Mistral (7B) 的架构配置汇总表，涵盖分词器类型（BPE / SentencePiece）、词表大小、归一化（LayerNorm / RMSNorm）、串行/并行层、Pre-Norm、位置编码（Sine / Absolute / Relative / RoPE / ALiBi）、激活函数（ReLU / GeLU / GeGLU / SwiGLU）、MLP 倍率（$d_{\text{ff}}/d_{\text{model}}$）、层数与隐藏维度等大量自由度。
- **核心困惑**：我们固然可以“盲目照搬（cargo cult）”现有开源/前沿语言模型的现成超参数……但最初这些架构配置究竟是如何被优化出来的？

---

### Slide 04 · 今日主题：描述 LM 行为的简洁预测“定律”

![Slide 04](/assets/slides/lec09/slide-04.jpg)

**研究范式**：**缩放定律（Scaling Laws）**是用于预测模型性能的简洁规则。

- **过去令人痛苦的做法（Old and unpleasant）**：直接在大模型上调参（试错成本极高）。
- **新的（或许过于？）乐观的做法（New (over?) optimism）**：在小模型上调参并拟合规律，然后外推（extrapolate）到大模型上。
- **左图（Kaplan+ 2020）**：横轴为计算量 Compute（PetaFLOP/s-days），纵轴为验证损失 Validation Loss，颜色表示参数量（$10^5$ 到 $10^{11}$）。所有不同规模模型的训练曲线下包络线呈现一条清晰的幂律直线：$L = 2.57 \cdot C^{-0.048}$。
- **右图（Kaplan+ 2020）**：横轴为非嵌入参数量 Parameters (non-embedding)，纵轴为测试损失 Test Loss，分别绘制了 1 层、2 层、3 层、6 层与 $>6$ 层的曲线。只要层数 $\ge 2$，各条曲线几乎重合在同一条幂律直线上。

---

## Part 1：Scaling Laws 的历史渊源与理论背景

### Slide 05 · 第一部分导览

![Slide 05](/assets/slides/lec09/slide-05.jpg)

**Part 1. 缩放定律的历史与背景（History and background）**
- 将数据缩放视为**经验样本复杂度（empirical sample complexities）**
- 理解神经网络随数据规模缩放的早期探索

---

### Slide 06 · 样本复杂度与收敛速率（Sample complexity and rates）

![Slide 06](/assets/slides/lec09/slide-06.jpg)

理论学家长期以来一直在思考“缩放（scaling）”问题：

1. **有限假设集学习（learning in a finite set of $k$ hypotheses）**：
   $$\epsilon(\hat{h}) \le \left(\min_{h \in H} \epsilon(h)\right) + 2\sqrt{\frac{1}{m}\log\frac{2k}{\delta}}$$
   （引自 CMU 10-701 讲义 `lecture16-VC.pdf`，经典 PAC 泛化误差上界随样本数 $m$ 以 $O(m^{-1/2})$ 衰减）
2. **光滑密度的生成建模（generative modeling for smooth densities，Hall, 1989）**：
   在定理 1.5 的假设下，密度估计器 $\hat{p}_n(x_0)$ 的收敛速率为 $\psi_n = n^{-\frac{\beta}{2\beta+1}}$，即存在有限常数 $C$ 使得对所有 $n \ge 1$ 有：
   $$\sup_{p \in \mathcal{P}(\beta, L)} \mathbb{E}_p\left[(\hat{p}_n(x_0) - p(x_0))^2\right] \le C\psi_n^2$$

**理论与实践的鸿沟**：但上述理论结果都是**最坏情况上界（upper bounds）**，而非实际观测到的真实损失数值（realized loss values）。

---

### Slide 07 · 最早的（数据）缩放定律论文 —— 1993 年

![Slide 07](/assets/slides/lec09/slide-07.jpg)

**Cortes, Jackel, Solla, Vapnik, and Denker (1993)**（AT&T 贝尔实验室），发表于 *NeurIPS / Learning Curves: Asymptotic Values and Rate of Convergence*：

- 论文摘要指出：在大规模数据库上训练分类器计算代价高昂，因此需要一种高效且有理论依据的方法，仅利用较小训练集上的表现就能可靠预测分类器在完整训练集上的渐近性能与收敛速率，从而尽早淘汰劣质候选模型。
- 论文右上角明确将测试误差与训练误差建模为关于训练集大小 $l$ 的**幂律衰减（power-law decays）**，共同收敛至渐近误差 $a$：
  $$\mathcal{E}_{\text{test}} = a + \frac{b}{l^\alpha} \qquad \text{以及} \qquad \mathcal{E}_{\text{train}} = a - \frac{c}{l^\beta}$$
- 右下角图展示了训练集大小 $l$ 从 $2560$ 到 $15360$ 的实测点（实线）与虚线预测曲线（predicted learning curves），`test error` 从上向下、`training error` 从下向上共同趋近同一水平渐近线。

---

### Slide 08 · 数据缩放定律早期历史 —— Banko & Brill (2001)

![Slide 08](/assets/slides/lec09/slide-08.jpg)

**随数据规模呈对数-线性缩放（Log-linear scaling with data）[Banko and Brill ‘01]**

- **Figure 1（混淆词集消歧学习曲线）**：横轴为词数（Millions of Words，对数刻度 $0.1, 1, 10, 100, 1000$），纵轴为测试准确率（Test Accuracy，$0.70 \sim 1.00$）。对比了 Memory-Based、Winnow、Perceptron 与 Naive Bayes 四种算法，所有算法的准确率都随着数据量呈稳步的对数线性提升，且彼此间的相对差距远小于数据量扩大 1000 倍带来的收益。
- **论文核心引文**：
  > “这些结果提示我们，或许应当重新权衡将时间与资金投入到**算法改进**还是**语料库扩建**上。至少在易混淆词消歧这一问题上，所有被测试的学习器在当前领域惯用的语料规模下，均远未接近性能渐近饱和。”

---

### Slide 09 · 数据缩放定律早期历史 —— 函数形式的早期检验

![Slide 09](/assets/slides/lec09/slide-09.jpg)

**函数形式的早期实证检验：Kolachina et al. (2012)** —— 数据量与下游机器翻译性能（BLEU 分数）之间的幂律关系：

- **左侧曲线图（Curve Fit using Recursive least squares）**：横轴为训练样本量（0 至 $>1.2\times 10^6$），纵轴为 BLEU 分数（$0.14 \sim 0.22$），对比了 6 种候选函数族对实测曲线的拟合外推效果。
- **右侧 Table 1（候选曲线族汇总）**：

| 模型名称 (Model) | 函数公式 (Formula) |
| :--- | :--- |
| $\text{Exp}_3$ | $y = c - e^{-ax + b}$ |
| $\text{Exp}_4$ | $y = c - e^{-ax^\alpha + b}$ |
| $\text{ExpP}_3$ | $y = c - e^{(x-b)^\alpha}$ |
| $\text{Pow}_3$ | $y = c - a x^{-\alpha}$ |
| $\text{Pow}_4$ | $y = c - (-ax + b)^{-\alpha}$ |
| $\text{ILog}_2$ | $y = c - (a / \log x)$ |

---

### Slide 10 · Hestness et al. (2017)：现代大规模神经网络缩放研究的开山之作

![Slide 10](/assets/slides/lec09/slide-10.jpg)

**最早的“大规模神经网络”缩放研究：Hestness et al. (2017)**

该工作在机器翻译（MT）、语言模型（LM）与语音识别（Speech）等多个任务上发现了可预测的缩放规律，并提出了经典的缩放形态假说：

- **左图（神经机器翻译学习曲线）**：各自独立的模型（208 Hidden 与 512 Hidden）均遵循 $\varepsilon(m) = \alpha m^{\beta_g} + \gamma$（图中拟合为 $\varepsilon_{208}(m) = 41.2 m^{-0.36} + 0.39$ 与 $\varepsilon_{512}(m) = 21.5 m^{-0.30} + 0.32$）；中间图展示每个数据规模下最优拟合模型的包络线（Token Error Rate），遵循纯幂律 $\varepsilon(m) = 3.87 m^{-0.13}$。
- **右图（泛化误差随训练集大小变化的经典三段式假说图）**（横纵轴均为对数坐标 Log-scale）：
  1. **小数据区（Small Data Region）**：性能停留在随机/最优猜测误差平台（Best Guess Error）；
  2. **幂律区（Power-law Region）**：泛化误差随数据规模的对数呈稳定的线性下降；
  3. **不可约误差区（Irreducible Error Region）**：受限于数据内在熵与噪声下界，误差最终触及不可约误差平台（Irreducible Error）。

---

### Slide 11 · Hestness et al. (2017) II：极具前瞻性的洞见

![Slide 11](/assets/slides/lec09/slide-11.jpg)

这篇论文在思想上**极其超前于它的时代**：

1. **“涌现（Emergence）”现象的早期预言**：
   > 尽管小数据集测试可行，但很难确保训练数据大到足以进入幂律学习曲线区域。我们发现，优化器参数化不良或先验/初始化较差的模型会出现“准确率悬崖（accuracy cliffs）”——起初准确率仅与随机最佳猜测相当，直到模型在足够多的数据上训练才进入幂律下降区。研究者在用小数据测试时，必须格外注意如何界定“足够大”的训练集。
2. **按算力缩放（Scaling by compute / Computational Limits）**：
   > 一旦确定了适合扩展到更大数据集的模型，下一个瓶颈就是计算速度。虽然训练超大模型在现有系统上可能需耗时数月乃至数年，但可预测的学习曲线与模型尺寸曲线能够反推出达到特定精度所需的**算力预算（compute requirements）**，从而指导我们如何扩展算力基础设施以解锁这些算力受限的应用。
3. **速度 = 精度（Speed = accuracy / The Performance-Accuracy Trade-off）**：
   > 许多深度学习软硬件技术（如低精度计算、量化与稀疏模型）会在“模型精度”与“计算速度”之间做权衡（例如牺牲最高达 20% 的精度以换取更高的计算吞吐）。借助学习曲线与模型尺寸缩放律，若算力吞吐的提升能让开发者在更大数据集上训练更大模型，这些损失的精度往往能被轻松弥补回来。

---

## Part 2：神经语言模型（LLM）的缩放行为

### Slide 12 · 第二部分核心问题

![Slide 12](/assets/slides/lec09/slide-12.jpg)

**Part 2. 神经网络（LLM）的缩放行为（Neural (LLM) scaling behaviors）**

1. **数据 vs 性能**：是否存在简洁规则来刻画数据规模如何影响模型性能？
2. **数据 vs 模型大小**：在预算有限时，我们应该在更多数据上训练，还是训练更大的模型？
3. **超参数 vs 性能**：我们究竟应当如何为最终的大模型设置超参数？

---

### Slide 13 · 缩放定律：多维度上的幂律关系

![Slide 13](/assets/slides/lec09/slide-13.jpg)

缩放定律在**多种截然不同的现象**上均成立！

- **上方三张经典图（[Kaplan+ 2020]）**：Test Loss 分别对以下三个量在双对数坐标系中呈严格线性关系（幂律）：
  - **算力（Compute，PF-days, non-embedding）**：下包络线拟合为 $L = (C_{\min} / 2.3 \cdot 10^8)^{-0.050}$
  - **数据集大小（Dataset Size，tokens）**：$L = (D / 5.4 \cdot 10^{13})^{-0.095}$
  - **模型参数量（Parameters，non-embedding）**：$L = (N / 8.8 \cdot 10^{13})^{-0.076}$
- **下方三张图（它们甚至在非标准设定下依然成立）**：
  - 下游特定任务（如 Word Unscramble 单词重组、Persian QA 波斯语问答）的准确率虽然因存在阈值效应而呈现 Sigmoid 形状（$y = \text{sigmoid}(2.00 x - 6.11)$ 与 $y = \text{sigmoid}(2.32 x - 8.43)$），但对 $\log_{10}(\text{Llama-2-Equiv. FLOPs})$ 的映射依然具有极高可预测性（$\text{MSE}_{\text{test}} \sim 10^{-3}$）。
  - Epoch AI 的 **Epoch Capabilities Index (ECI)** 综合能力得分随时间与前沿模型发布（如 LLaMA-65B、GPT-4、Claude 3.5 Sonnet、Gemini 2.5 Pro、o1、GPT-5、Grok 4 等）也呈现出持续可追踪的趋势。

---

### Slide 14 · 数据 vs 性能：什么是数据缩放定律？

![Slide 14](/assets/slides/lec09/slide-14.jpg)

**什么是数据缩放定律（Data scaling law）？**
- **定义**：将数据规模 $n$ 映射到误差（error）的简洁公式。
- **我们对缩放定律的先验预期是什么？**
  如 **[Hestness+ 2017]** 所示，是一条在双对数坐标系下由“最佳猜测误差”平台过渡到“幂律斜坡区”、最终趋近“不可约误差”底线的**单调、类 Logistic（monotonic, logistic-like）曲线**。

---

### Slide 15 · 语言模型的数据缩放定律：核心实证观测

![Slide 15](/assets/slides/lec09/slide-15.jpg)

首先看一个来自 **[Kaplan+ 2020]** 的核心实证观测：

- **Test Loss 与数据集大小（Dataset Size，tokens）在双对数坐标图（log-log plot）上呈严格线性关系**。
- 图中实测曲线（$10^7$ 至 $>10^9$ tokens）与幂律拟合曲线高度吻合：
  $$L = \left(\frac{D}{5.4 \cdot 10^{13}}\right)^{-0.095}$$
- 这种形式在物理学与统计学中被称为**“无尺度（Scale-free）”**或**“幂律（Power law）”**关系。

---

### Slide 16 · 数据缩放定律的概念基础：为什么会出现幂律？

![Slide 16](/assets/slides/lec09/slide-16.jpg)

- **问题（Q）**：为什么会出现缩放定律？我们知道随着数据增多，误差应当是单调下降的（参考 Hestness 曲线），**但为什么它恰好在 log-log 坐标下是线性 / 幂律的呢？**
- **回答（A?）**：**估计误差（estimation error）在统计学上天然以多项式速率衰减（decays polynomially）。**
- 为了直观理解这一看似抽象的答案，我们通过一个具体例子来推导：**例：如果我们的任务是估计一个数据集的均值，它的缩放定律是什么？**

---

### Slide 17 · 玩具示例：均值估计（Toy example: mean estimation）

![Slide 17](/assets/slides/lec09/slide-17.jpg)

- **输入**：$x_1, \dots, x_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$
- **任务**：用样本均值估计总体均值 $\hat{\mu} = \frac{\sum_i x_i}{n}$
- **误差是多少？** 由标准统计性质直接可得均方误差：
  $$\mathbb{E}\left[(\hat{\mu} - \mu)^2\right] = \frac{\sigma^2}{n}$$
- **这就是一条“缩放定律”**：两边取对数得到
  $$\log(\text{Error}) = -\log n + 2\log \sigma$$
- **一般化结论**：更普遍地，任何形如 $1/n^\alpha$ 的多项式收敛速率，在 log-log 空间中都是一条斜率为 $-\alpha$ 的直线，即一条缩放定律。

---

### Slide 18 · 缩放定律的指数：一个耐人寻味之谜

![Slide 18](/assets/slides/lec09/slide-18.jpg)

**事实**：类似的经典统计推导表明，大多数“经典（classical）”参数模型（如线性回归等）都具有 $\frac{1}{n}$ 的 MSE 缩放速率（或 $n^{-1/2}$ 的误差速率）。这意味着在 log-log 图上，我们理应看到斜率为 $-1$ 的直线：$y = -x + C$。

**然而我们在神经网络缩放定律中实际观测到了什么？**
- **机器翻译（Machine translation）**：$\varepsilon(m) = 3.87 m^{-0.13}$（指数仅约 $0.13$）
- **语音识别（Speech）**：$\varepsilon(m) = 0.95 m^{-0.30}$ 或 $1.36 m^{-0.30}$（指数约 $0.30$）
- **语言建模（Language modeling）**：$L = (D / 5.4 \cdot 10^{13})^{-0.095}$（指数仅约 $0.095$）

**疑问**：这与经典统计的 $n^{-1}$ 预测截然不同……为什么会这样呢？

---

### Slide 19 · 绕道深入：（非参数）学习的缩放定律

![Slide 19](/assets/slides/lec09/slide-19.jpg)

神经网络具有逼近任意复杂函数的能力，让我们把这一性质转化为一个非参数估计的直观例子：

- **输入**：$x_1, \dots, x_n$ 均匀分布在二维（2D）单位正方形内，$y_i = f(x_i) + \mathcal{N}(0, 1)$
- **任务**：估计未知平滑函数 $f(x)$
- **方法（直方图/分箱估计）**：将 2D 空间切分为边长为 $n^{-1/4}$ 的小方格（boxes）。
- **估计误差是多少？**
  直观来看，总共有 $(1/n^{-1/4})^2 = \sqrt{n}$ 个格子，平均每个格子分到 $n / \sqrt{n} = \sqrt{n}$ 个样本，因此每个格子内局部平均的方差误差为：
  $$\text{Error} \approx \frac{1}{\sqrt{n}} + (\text{其他平滑度偏置项, other smoothness terms})$$
- **推广到 $d$ 维空间**：这变成了 $\text{Error} = n^{-1/d}$（若考虑 Lipschitz 函数的最优非参数极小极大速率则为 $n^{-2/(2+d)}$，核心均为指数随维度 $d$ 成反比缩放）。在 log-log 图上即为：
  $$y = -\frac{1}{d} x + C$$
- **核心启示（Takeaway）**：灵活的“非参数（nonparametric）”学习天然具有**依赖于数据维度的缩放定律**（维度越高，幂律衰减越缓慢）。

---

### Slide 20 · 数据缩放定律的内在维度理论（Intrinsic dimensionality theory）

![Slide 20](/assets/slides/lec09/slide-20.jpg)

**Bahri et al. (2021)** 等研究者提出了如下理论解释：
1. 缩放定律源自学习过程中的多项式收敛速率 $\frac{1}{n^\alpha}$；
2. 一些学者认为，幂律斜率 $\alpha$ 与数据的**内在维度（intrinsic dimensionality）** $d$ 密切相关（如图中在 Teacher-Student、CIFAR-10、CIFAR-100、SVHN、FashionMNIST、MNIST 等数据集上绘制了 $4/\alpha_D$ 与内在维度估计值 Dimension 的相关性，并给出 $4/\alpha_D$ 与 $2/\alpha_D$ 两条参考斜线）。

**但需保持审慎**：目前对高维真实数据“内在维度”的估计方法本身非常粗糙（sketchy），因此这一理论远非滴水不漏（not airtight）。

---

### Slide 21 · 其他数据缩放定律：超越纯数据量

![Slide 21](/assets/slides/lec09/slide-21.jpg)

到目前为止我们讨论的是“数据规模（dataset size）如何影响性能”。一个紧随其后的关键工程问题是：**数据集的构成（composition）如何影响性能？**

这对应着以下三大实践问题：
- **利用小规模模型挑选最优的数据混合配比（data mixture）**
- **决定是否应当重复使用数据（data repetition）**
- **将二者结合，在数据质量与重复率（repetition rate）之间取得平衡**

---

### Slide 22 · 进阶数据缩放定律：分布偏移（Distribution shift）

![Slide 22](/assets/slides/lec09/slide-22.jpg)

针对“数据集构成如何影响性能”的问题，**[Hashimoto 2021]** 给出了一个清晰的实证与理论回答：

- **结论（A）**：**数据配比主要影响幂律曲线的截距/偏移量（offset），而不改变其斜率（slope）。**
- **左图**：横轴为训练数据规模（Training data size），纵轴为超额误差（Excess error）。不同数据配比比例 $q \in \{0.00, 0.22, 0.56\}$ 在 log-log 图上对应三条**相互平行**的直线——斜率相同，仅上下平移。
- **右图（Expected error intercept）**：横轴为某一数据源的占比（Data source proportion，0.0 到 1.0），纵轴为对数截距 $\log C(q)$，呈明显的 U 型曲线，在混合比例约 $0.45\sim 0.55$ 时取得最低误差截距（单一数据源 $0.0$ 或 $1.0$ 时均显著恶化）。
- **意义**：这类“分布偏移”缩放定律定量揭示了**收集多样化数据（diverse data）的重要性**。

---

### Slide 23 · 实践困境：通过缩放律筛选数据配比并不容易

![Slide 23](/assets/slides/lec09/slide-23.jpg)

在真实工程实践中，利用缩放律自动选择数据混合配比极具挑战性：

- **自然想法 —— 构建数据混合缩放定律（左图：Ye et al., *Data Mixing Laws*）**：
  设计三步外推管线——先在小模型、少步数、已观测配比上采样，再分别沿着①训练步数缩放律（Training Step Laws）、②模型大小缩放律（Model Size Laws）与③数据混合定律（Data Mixing Laws）进行三维曲面拟合，预测目标大模型、大步数及未见配比下的最小损失。
- **实证评估的朴素发现（右图：Magnusson et al., *DataDecide*）**：
  系统评估了用小实验预测“哪个预训练数据集更好”的决策准确率（Decision Accuracy）。结果显示在 150M 参数规模上预训练对比 25 个数据集，预测 1B 模型上的两两优劣排序约有 80% 的准确率；而在极小算力（$<10^{-4}$ 目标算力）下预测准确率接近随机猜测。结论往往退化为：如果算力允许，直接在目标尺度允许的较大代理模型上挑选表现最好的数据集（just take the best small dataset）。

---

### Slide 24 · 数据重复下的缩放定律（Scaling laws under data repetition）

![Slide 24](/assets/slides/lec09/slide-24.jpg)

在现实中，高质量的独立语料库规模总是有限的——**重复训练样本会如何影响缩放定律？**

本页引用 Muennighoff et al. (2023) 的经典论文 ***Scaling Data-Constrained Language Models***：
- **核心有效数据量公式**：
  $$D' = U_D + U_D R_D^* \left(1 - e^{-\frac{R_D}{R_D^*}}\right)$$
  其中：
  - $D'$ = **有效数据量（Effective data）**
  - $U_D$ = **唯一/去重后的 Token 数（Unique tokens）**
  - $R_D^*$ = **常数**（特征衰减阈值，经验值通常约为 $15$ 左右）
  - $R_D$ = **重复轮数/次数（Repetition，即 Epoch 数减 1 或总暴露倍数相关项）**
- **左图（Return on compute when repeating）**：
  - 重复训练高达 **$\approx 4$ 个 epochs** 时，其效果几乎与全新数据一样好（虚线与实线几乎贴合）；
  - 超过 4 epochs 后，更多重复带来**急剧递减的收益（rapidly diminishing returns）**；
  - 到 **40 epochs** 时，继续重复数据几乎毫无价值（曲线完全趋平）。
- **右图（Allocating compute when repeating）**：在固定 $10^{22}$ FLOPs 预算下，若不考虑重复衰减（黑线），会得出 $8.67\text{B}$ 参数 + $178\text{B}$ tokens（7.1 epochs）的配比（Loss 2.376）；而计入数据约束缩放律后（红橙色前沿），应当缩减模型参数量至 $6.34\text{B}$ 并分配更多训练步数至 $242\text{B}$ tokens（9.7 epochs），从而取得更优的 Loss（2.359）。

---

### Slide 25 · 无算力上限设定下的缩放定律（Compute unbounded settings）

![Slide 25](/assets/slides/lec09/slide-25.jpg)

引用斯坦福团队论文 ***Pre-training under infinite compute***（Kim, Kotha, Liang, Hashimoto），强调两条关键工程警示：

1. **盲目套用缩放定律可能会“失效/崩溃（break）”**（见左图与中图）：
   - **左图（Increasing epoch count）**：当在固定数据集上不断增加 epoch 数（1 到 128 epochs）并调节学习率时，Loss 并非单调下降或持平，而是在超过 8 epochs 后**急剧反弹恶化**（过拟合崩溃，从 3.8 恶化到接近 5.0）；
   - **中图（Increasing parameter count）**：当唯一数据量固定、仅增大模型参数量（150M $\to$ 1.4B）时，Loss 在 600M 之后停滞甚至轻微变差，不再遵循标准幂律下降。
2. **缩放定律只是特定训练配方下的“下界（lower bounds）”——通过改进方法你总有可能做得更好**（见右图）：
   - 跨越不同种子 Token 量 $D$（209M $\to$ 1.67B），标准配方（Standard recipe）拟合为 $1.30/D^{0.23} + 1.89$；采用正则化渐近线（Regularized asymptotes）可降至 $1.03/D^{0.23} + 1.96$；而采用集成渐近线（Ensemble asymptotes）则进一步大幅降低截距至 $0.88/D^{0.24} + 1.90$。

---

### Slide 26 · 考虑数据有限性时的数据筛选缩放律

![Slide 26](/assets/slides/lec09/slide-26.jpg)

引用 Goyal, Maini, Lipton, Raghunathan, Kolter 的 ***Scaling Laws for Data Filtering—Data Curation cannot be Compute Agnostic***：

既然重复数据的边际价值更低，**数据筛选（data selection/filtering）策略就必须随算力规模自适应调整（adaptive to scale）！**

- **左侧机制图解**：Web 数据质量是不均匀的（质量由高到低分为 E、D、C、A、B、F 池）。当过滤极其严格、仅保留最高质量池 E 时，一旦总训练 Token 预算超过池 E 的容量，模型就不得不在 Epoch 2、Epoch 3 重复消费池 E（效用下降），此时质量-数量权衡（Quality-Quantity Tradeoff, QQT）要求纳入次高质量池（E+D 甚至 E+D+C）。
- **右侧实测与预测曲线（ImageNet-1k 估计误差 vs 已训练总样本数）**：
  - **小算力（Small Compute）**：高度激进的过滤（仅用最高质量子集 Bucket E）最优；
  - **中等算力（Medium Compute）**：适度激进的过滤（E+D）反超；
  - **大算力（Large Compute）**：更温和、宽松的过滤以换取足够大的去重样本池（E+D+C）最终胜出。

---

### Slide 27 · 小结：数据缩放定律

![Slide 27](/assets/slides/lec09/slide-27.jpg)

**数据缩放定律回顾（Recap: data scaling laws）**
- 对数数据规模（$\log D$）与对数误差（$\log \text{Error}$）之间存在极其显著的**线性关系**；
- 该现象跨越不同领域（文本、语音、翻译、图像）与不同模型架构普遍成立；
- **理论理解**：与统计泛化界类似（可通过均值估计与非参数分箱的 $n^{-1/d}$ 速率直观理解）；
- **工程应用**：直接指导预训练数据的采集、去重、混合配比与算力自适应过滤策略。

---

### Slide 28 · 面向模型工程的缩放定律（Scaling laws for model engineering）

![Slide 28](/assets/slides/lec09/slide-28.jpg)

现在进入开篇承诺的核心议题：**模型缩放（model scaling）！**

- **核心动机**：我们如何高效设计超大规模语言模型？
  - 架构抉择：LSTM 还是 Transformer？
  - 优化器抉择：Adam 还是 SGD？
- **资源分配决策**：在有限资源下如何权衡？
  - 将模型训练得更久（train longer）还是训练更大的模型（train bigger）？
  - 去收集更多数据还是去购买/租用更多 GPU？
- 缩放定律为回答上述问题提供了一套简洁的定量流程。

---

### Slide 29 · 超参数设计问题清单

![Slide 29](/assets/slides/lec09/slide-29.jpg)

接下来我们将在经典的 **Kaplan et al. (2020)** 缩放论文语境下，逐一审视以下关键设计选择：
- **模型架构（Architecture）**
- **优化器（Optimizer）**
- **宽高比 / 深度（Aspect ratio / depth）**
- **批大小（Batch size）**
- （以及后续补充的 **学习率与 $\mu\text{P}$**）

---

### Slide 30 · 1. 架构选择：Transformers vs LSTMs

![Slide 30](/assets/slides/lec09/slide-30.jpg)

**问题（Q）**：Transformer 比 LSTM 更好吗？
- **蛮力做法（Brute force way）**：花数千万美元去从头训练一个 GPT-3 规模的 LSTM。
- **缩放定律做法（Scaling law way）[Kaplan+ 2020/2021]**：
  在横轴为非嵌入参数量（$10^5 \sim 10^9$）、纵轴为 Test Loss 的双对数图上，在中小规模下对比 Transformer 与不同层数（1、2、4 层）的 LSTM。可以看到，**Transformer 不仅在整个可测参数区间上以更低的截距（offset）一致领先于 LSTM，且在较大参数量处展现出更陡峭的斜率优势**——从而在小算力阶段就能以极低成本确立跨尺度胜出结论。

---

### Slide 31 · 1. 多种架构的跨尺度缩放对比（Tay et al., 2022）

![Slide 31](/assets/slides/lec09/slide-31.jpg)

**跨架构缩放研究（Cross-architecture scaling in Tay et al. 2022）**：
- 图中横轴为 FLOPs，纵轴为负对数困惑度（Negative Log-Perplexity，越高越好），对比了 11 种主流架构变体在不同规模（Tiny、Mini、Small、Base、Large、XL）下的缩放轨迹，包括：(a) ALBERT、(b) DConv、(c) Evolved Transformer、(d) Funnel Transformer、(e) Transformer-GLU、(f) LConv、(g) MLP Mixer、(h) MoS Transformer、(i) Performer、(j) Switch Transformer、(k) Universal Transformer。
- **核心发现**：不同架构的缩放曲线存在显著差异（例如某些在小尺度下看似不错的架构如 Performer、ALBERT 在放大算力后显著落后，且不同架构的斜率并不相同），表明在评估架构创新时必须考察其**跨算力尺度的缩放轨迹**，而不能只看单点尺度下的消融实验。

---

### Slide 32 · 2. 优化器选择：Adam vs SGD

![Slide 32](/assets/slides/lec09/slide-32.jpg)

**问题**：Adam 与 SGD 在缩放趋势上表现如何？

引自 **[Hestness+ 2017]**（注：该研究发表于 2017 年，早于 Transformer 普及时代，实验模型 RHN 为 Recurrent Highway Networks 深度循环高速网络）：
- 横轴为训练集字符数（对数坐标，$2^{19} \sim 2^{27}$），纵轴为最小验证损失（对数坐标）。
- 拟合趋势线分别为：
  - Depth-10 RHNs + SGD：$\varepsilon(m) = 5.37 m^{-0.094}$
  - Depth-10 RHNs + Adam：$\varepsilon(m) = 5.25 m^{-0.095}$
- 两条曲线斜率几乎完全一致（$-0.094$ vs $-0.095$），但 Adam 以更低的常数项（偏移优势）稳定领先于 SGD，体现为在达到同等损失时所需的数据/计算倍增优势。

---

### Slide 33 · 3. 深度与宽度：网络层数的影响

![Slide 33](/assets/slides/lec09/slide-33.jpg)

**问题**：在参数总量固定时，网络“更深”还是“更宽”会造成巨大差异吗？

观察来自 Kaplan et al. (2020) 的实验曲线（横轴为非嵌入参数量 $10^3 \sim 10^9$，纵轴为 Test Loss）：
- **1 层与 2 层之间存在巨大差距**（1 Layer 曲线明显高出一截，表达能力严重受限）；
- **在 $10^7$ 参数量以下，增加更多层数（3 层、6 层、$>6$ 层）的收益急剧递减**，各条曲线几乎完全重合在同一条包络线上。

---

### Slide 34 · 3. 深度/宽度及其他 Transformer 超参数（Kaplan Figure 5）

![Slide 34](/assets/slides/lec09/slide-34.jpg)

**问题**：诸如模型宽高比（aspect ratio）等超参数是否强烈依赖于规模？

图中展示了 **[Kaplan+ 2020] Figure 5** 的三组消融（纵轴均为相对于基线拟合 $L(N)$ 的损失增幅 Loss Increase，0% 到 10%）：
1. **前馈网络比例（Feed-Forward Ratio $d_{\text{ff}} / d_{\text{model}}$，50M 参数）**：在 $1\sim 4$ 附近几乎无损失变化（标准选择 $d_{\text{ff}} = 4 d_{\text{model}}$ 处于平坦最优盆地内），仅当比例过大（如 $>10$）时损失才明显上升；
2. **宽高比（Aspect Ratio $d_{\text{model}} / n_{\text{layer}}$，涵盖 50M、274M、1.5B 三个尺度）**：在高达 **40 倍**的宽高比变化范围内（大约 $10 \sim 400$），所有模型表现都非常相近（例如 $(n_{\text{layer}}, d_{\text{model}}) = (6, 4288)$ 的浅宽模型与 GPT-2 的 $(48, 1600)$ 深窄模型相比，损失差异仅在 3% 以内）；
3. **注意力头维度（Attention Head Dimension $d_{\text{model}} / n_{\text{head}}$，25M 参数）**：在宽泛范围内仅造成不到 $1\%$ 的微小损失波动（约 $22\%$ 的额外算力即可完全补偿 $1\%$ 的损失上升）。

---

### Slide 35 · 3. 深度/宽度：但并非所有参数都生而平等

![Slide 35](/assets/slides/lec09/slide-35.jpg)

我们一直泛泛地讨论“参数量 $N$”，但**并非所有参数在缩放中扮演相同角色！**

对比左右两张图（横轴分别为包含嵌入层参数 `Parameters (with embedding)` 与排除嵌入层参数 `Parameters (non-embedding)`）：
- 当**包含嵌入层参数**（左图）时，0 层模型（纯词嵌入/线性预测）与 1 层、2 层、6 层模型之间分裂出完全不同的曲线，且在较小参数量下出现严重弯曲，不再是统一的直线；
- 当**排除嵌入层参数**（右图）时，只要层数 $\ge 2$，不同深度的模型几乎完美坍缩（collapse）到同一条幂律直线上！
- **结论**：嵌入层参数（Embedding layer parameters）的行为规律与 Transformer 主体线性层不同。
- **相关前沿**：近期针对混合专家模型（Mixture-of-Experts, MoEs）缩放定律的研究也同样在探讨“参数价值不等价”的问题。

---

### Slide 36 · 补充说明：“参数的价值”（MoE 中的参数与稀疏度）

![Slide 36](/assets/slides/lec09/slide-36.jpg)

在 MoE 模型中，参数总量 $N$ 与前向激活参数量 $N_a$（Active Parameters）发生分离，参数缩放行为也随之改变。

本页引用 Apple & MIT 团队论文 ***Parameters vs FLOPs: Scaling Laws for Optimal Sparsity for Mixture-of-Experts Language Models***（Abnar, Shah, Busbridge, Ali, Susskind, Thilak）：
- **左图（Optimal Total Parameters $N^*$）**：固定算力预算下，随着 MoE 稀疏度 $S$（从 $0\%$ 稠密到 $95\%$ 高稀疏）提高，最优总参数量 $N^*$ 不断向右移动（从 $\sim 1\text{B}$ 增至 $\sim 10\text{B}$），同时最低预训练损失 $L$ 持续大幅下降；
- **中图（Optimal Active Parameters $N_a^*$）**：相反，随着稀疏度 $S$ 提高，单 token 激活参数量 $N_a^*$ 反而向更小值移动（从 $\sim 1\text{B}$ 降至 $\sim 500\text{M}$）；
- **右图（3D IsoFLOP 曲面）**：在固定 FLOPs 下同时刻画了主动参数 $N_{\text{active}}$、MoE 稀疏度 $S$ 与损失 $\mathcal{L}$ 之间的三维凹面关系。

---

### Slide 37 · 4. 批大小：临界批大小（Critical batch size）

![Slide 37](/assets/slides/lec09/slide-37.jpg)

引自 OpenAI 经典论文 ***An Empirical Model of Large-Batch Training***（McCandlish, Kaplan, Amodei, 2018）：

- **批大小（Batch size）**在超过某一阈值后会出现强烈的收益递减（diminishing returns）。
- **左图直观解释**：在小批量（Smaller batch，红色）下，单步随机梯度方差较大（红叉偏离），但几乎每条样本都带来有效方向信息；在大批量（Larger batch，蓝色）下，梯度的信噪比极高（几乎精确指向真实梯度方向），但同一批内后续新增样本高度冗余，无法进一步等比例加速收敛。
- **右图（Predicted Training Speed）**：横轴为归一化批大小 $B / \mathcal{B}$（Batch Size / Noise Scale），纵轴为归一化训练速度 $\epsilon_{\text{opt}}(B) / \epsilon_{\max}$。在 $B \ll \mathcal{B}$ 区域处于**完美线性缩放区（Perfect scaling）**——批大小翻倍则所需步数减半；而在 $B \gg \mathcal{B}$ 区域进入**无效缩放区（Ineffective scaling）**——继续增大批大小几乎不再减少所需优化步数，只是白白浪费算力。
- **临界批大小（Critical batch）**：出现显著收益递减前的最小样本数阈值（具体数学定义见下一页）。

---

### Slide 38 · 4. 临界批大小的精确定义

![Slide 38](/assets/slides/lec09/slide-38.jpg)

**更精确地说，什么是临界批大小（Critical batch size）？**

实验测量流程：
1. 选定一个目标损失值（target loss），在不同批大小 $B$ 上进行训练并扫描（sweep over batches）；
2. 记录达到该目标损失所需的 **(1) 优化步数 $S$（Steps needed）** 与 **(2) 样本总量 $E = B \cdot S$（Examples needed）**。

实证曲线近似遵循如下双曲线权衡方程：
$$\left(\frac{S}{S_{\min}} - 1\right) = \left(\frac{E}{E_{\min}} - 1\right)^{-1}$$
其中 $S_{\min}$ 是无穷大批大小（纯真实梯度）下所需的理论最少步数，$E_{\min}$ 是极小批大小（批大小趋近于 1）下所需的理论最少样本数。通过拟合得到 $S_{\min}$ 与 $E_{\min}$ 后，定义**临界批大小**：
$$\mathcal{B}_{\text{crit}} = \frac{E_{\min}}{S_{\min}}$$

- **物理意义**：当取 $B = \mathcal{B}_{\text{crit}}$ 时，方程左右两项均为 $1$，即 $S = 2 S_{\min}$ 且 $E = 2 E_{\min}$，从而在“训练时间（步数）”与“计算效率（总样本量）”之间取得均衡（约为各自理论最优值的 2 倍）。
- **理论联系**：McCandlish 等人证明，这一经验噪音尺度 $\mathcal{B}_{\text{noise}}$ 在理论上近似等于**梯度协方差矩阵的迹与真实梯度模长平方之比**：$\mathcal{B}_{\text{noise}} \approx \frac{\text{Tr}(\Sigma)}{\|G\|^2}$。

---

### Slide 39 · 4. 批大小：临界批大小与目标损失的关系

![Slide 39](/assets/slides/lec09/slide-39.jpg)

**核心规律：目标损失越小（训练越深入），临界批大小越大！**

- **上方实证图（Critical Batch Size vs. Performance，Kaplan+ 2020）**：横轴为 WebText2 训练损失 $L$（从左到右逐渐减小：$10^1 \to 6 \to 4 \to 3$），纵轴为临界批大小（Tokens，$10^3 \sim 10^6$）。无论对于 $N=3\text{M}$ 还是 $N=85\text{M}$ 的模型，实测 $\mathcal{B}_{\text{crit}}$ 与梯度噪声尺度点（绿点）几乎完全独立于模型参数量 $N$，而是沿着同一条幂律直线随损失单调上升：
  $$\mathcal{B}_{\text{crit}}(L) \approx 2.1 \times 10^8 \text{ tokens} \cdot L^{-4.8}$$
- **下方算力折算公式**：
  $$C_{\min}(C) \equiv \frac{C}{1 + B / \mathcal{B}_{\text{crit}}(L)}$$
  含义是：只有当实际批大小 $B \ll \mathcal{B}_{\text{crit}}$ 时，实际消耗算力 $C$ 才近似等于达到该损失所需的最小有效算力 $C_{\min}$；若 $B > \mathcal{B}_{\text{crit}}$，算力效率就会打折扣（例如在 $B = \mathcal{B}_{\text{crit}}$ 时有效算力减半，需要 2 倍算力才能达到同一目标损失）。

---

### Slide 40 · 5. 学习率：$\mu\text{P}$ 与尺度感知的学习率选择

![Slide 40](/assets/slides/lec09/slide-40.jpg)

如果我们天真地放大模型宽度，**最优学习率会随模型规模发生剧烈漂移（optimum shifts）**！我们需要**尺度感知（scaling-aware）**的初始化方差与学习率缩放策略（Yang et al. 2022, Yao et al. 2024）。

- **左图对比（Standard Practice vs. Our Work，$\mu\text{P}$）**：
  - 在标准参数化（Standard Practice）下，宽度从 128 放大到 8192 时，最优学习率 $\log_2(\text{LR})$ 不断向左漂移（从 $-10$ 移至 $-16$ 附近），且放大学习率会迅速发散崩溃；
  - 在最大更新参数化（**$\mu\text{P}$, Maximal Update Parametrization**）下，所有宽度的损失谷底**稳定对齐在同一学习率处（optimum stable）**，从而实现从窄模型向超宽模型的超参数零样本迁移（第 11 讲将深入展开 $\mu\text{P}$）。
- **右表（Table 2：将模型 $M$ 宽度放大 $r$ 倍得到 $M'$ 时的 $\mu\text{P}$ 缩放规则）**：

| 超参数 (权重类型) | 基准模型 $M$ | 放大 $r$ 倍模型 $M' \sim r$ |
| :--- | :---: | :---: |
| AdamW 学习率 (matrix-like 矩阵参数) | $l$ | $l / r$ |
| AdamW 学习率 (others 其他参数，如向量/Embedding) | $l$ | $l$ |
| 初始化方差 (matrix-like) | $\sigma$ | $\sigma / r$ |
| 初始化方差 (others) | $\sigma$ | $\sigma$ |
| 乘子 Multiplier (output 输出层 `lm_head`) | $\tau$ | $\tau / r$ |
| 乘子 Multiplier (others) | $\tau$ | $\tau$ |

（注：表中“matrix-like”指随宽度趋于无穷时有 2 个维度同时趋于无穷的二维权重张量如隐藏层全连接矩阵；若无穷维数为 1 或 0，包括 Embedding 层，则归入“others”类；输出层指将无穷维映射到有限词表维度的 `lm_head`。）

---

### Slide 41 · 警示：下游任务的缩放行为可能截然不同

![Slide 41](/assets/slides/lec09/slide-41.jpg)

引自 **Tay et al. (2023)**：

- **迄今为止的图景**：语言模型预训练损失的缩放具有高度可预测性，且主要取决于参数规模（而不太挑剔具体的深宽形态）；
- **关键陷阱（Catch）**：**下游任务（downstream）的缩放行为往往要不可预测得多！**
- **对比双图（均以参数量 Params 为横轴）**：
  - **左图（预训练上游指标：Negative Log-Perplexity）**：十余种不同深宽配置（如 NL24、NL32、NL36、Large、NL32-LG、NL8-XL、NL6-XXL、NL12-XXL、NL32-XL、NL6-XXXL、NL12）几乎全部沿着一条单调递增的紧密斜线排列（预训练困惑度完美随参数量改善）；
  - **右图（下游评测指标：SuperGLUE Accuracy）**：同一批模型完全散落分布！例如同样约 $4\text{B}$ 参数下，更深的 `NL32-XL` 达到了近 $80\%$ 准确率，而更浅宽的 `NL6-XXXL` 即使参数更多却跌到了约 $75.2\%$，甚至低于许多小模型。这说明上游交叉熵损失并不能唯一决定全部下游迁移表现，架构形态（如适当深度）对下游任务依然重要。

---

### Slide 42 · 令人惊讶的核心结论：超参数缩放设计流程

![Slide 42](/assets/slides/lec09/slide-42.jpg)

**令人惊讶的结论**：大语言模型上的超参数效果**可以在正式大模型训练之前就被准确预测！** 涵盖：
- 优化器选择（Optimizer choice）
- 模型深度（Model depth）
- 架构选择（Architecture choice）

**基于缩放定律的标准模型设计流程（3 步法）**：
1. **训练若干个小规模模型**（跨越多个小的算力/规模梯度）；
2. **建立各自的缩放定律**（例如分别拟合 Adam 与 SGD 的缩放曲线）；
3. **依据缩放定律在目标大算力处的预测结果，直接选定最优超参数与架构配置**。

---

## 算力-数据联合权衡：Kaplan vs Chinchilla 与 IsoFLOP

### Slide 43 · 缩放定律的重要应用：模型大小 vs 数据量联合缩放

![Slide 43](/assets/slides/lec09/slide-43.jpg)

**核心问题（Q）**：我们需要更多数据，还是更大的模型？
- 显然，将海量数据喂给极小的模型会造成严重的浪费（右上图：参数量 $393.2\text{K}$、$3\text{M}$ 等小模型在 $10^8\text{–}10^9$ tokens 后损失便彻底停滞瓶颈；只有大模型如 $708\text{M}$ 才能持续消化 $10^{10}$ tokens）。
- **联合数据-模型缩放定律（Joint data-model scaling laws）**同时刻画二者的交互作用：
  - **来自 Rosenfeld et al. (2020)**：
    $$\text{Error} = n^{-\alpha} + m^{-\beta} + C$$
  - **来自 Kaplan et al. (2020)**：
    $$\text{Error} = \left[m^{-\alpha} + n^{-1}\right]^{\beta}$$
    （注：在 Kaplan 原论文中实际参数化形式为 $L(N, D) = \left[(N_c/N)^{\alpha_N/\alpha_D} + D_c/D\right]^{\alpha_D}$，其中两个误差源通过幂次耦合在一起。）
- 右下角 WikiText-103 交叉熵三维曲面图表明，此类简洁公式对模型-数据联合误差曲面提供了惊人的高精度拟合。

---

### Slide 44 · 模型-数据联合缩放具有极高的外推精度

![Slide 44](/assets/slides/lec09/slide-44.jpg)

来自 **Rosenfeld et al. (2020)** 的验证实验：
- **实验设计（图 a）**：仅在左侧绿点代表的**小数据（$1/8$ 数据比例）与小模型（$1/16$ 模型比例）**网格上拟合缩放指数，然后外推预测右上角红点（大模型、大数据区域）的性能。
- **验证结果（图 b ImageNet Top-1 Error 与图 c WikiText-103 Test Loss）**：横轴为实测值，纵轴为预测值，绿色拟合点与红色外推点紧密贴合 $y=x$ 对角线（WikiText-103 外推残差均值仅 $\mu = 0.5\%$，标准差 $\sigma = 1.689\%$）。
- **工程应用**：一旦拟合出联合误差函数 $n^{-\alpha} + m^{-\beta} + C$，即可结合硬件算力与数据采集成本进行联合最优资源规划。

---

### Slide 45 · 案例研究：计算最优的算力与数据权衡（Kaplan vs Chinchilla）

![Slide 45](/assets/slides/lec09/slide-45.jpg)

Rosenfeld 与 Kaplan 都预测了数据、模型与性能之间的关系，但 **Chinchilla [Hoffmann et al., 2022]** 指出：**Kaplan 的拟合结论存在相当大的偏差（quite off）！**

- **Kaplan et al. (2020) 的结论**：
  $$N_{\text{opt}} \propto C^{0.73}, \qquad D_{\text{opt}} \propto C^{0.27}$$
  这意味随着总算力预算 $C$ 增加，应当把绝大多数新增算力倾注到放大模型参数 $N$ 上，而**每个参数分配到的训练 Token 数（$D/N \propto C^{-0.46}$）随 $C$ 增大而不断下降**！受此指导，GPT-3 (175B)、Gopher (280B)、Megatron-Turing NLG (530B) 都选择了极其庞大的参数量但相对较少的训练 Token。
- **Hoffmann et al. (2022) 的对比图**：图中横轴为 FLOPs（$10^{17}\sim 10^{25}$），纵轴为 Parameters（$10\text{M}\sim 1\text{T}$）。黑色虚线代表 Kaplan 的 $0.73$ 斜率（直接穿过 GPT-3 175B、Gopher 280B、MT-NLG 530B 三颗星）；而 Chinchilla 的三种拟合方法（Approach 1/2/3）呈现出截然不同的更平缓斜率（约 $0.50$），指出在 Gopher 相同的算力预算下，最优模型应当是 **70B 参数（Chinchilla，青色星）** 而非 280B！

---

### Slide 46 · 深入 Chinchilla：三大拟合方法概览

![Slide 46](/assets/slides/lec09/slide-46.jpg)

Chinchilla 论文（Hoffmann et al., 2022）提出了三种独立的方法来拟合计算最优缩放律，我们将逐一剖析。下表汇总了三种方法的拟合指数 $a$（$N_{\text{opt}} \propto C^a$）与 $b$（$D_{\text{opt}} \propto C^b$）：

| 方法 (Approach) | $N_{\text{opt}} \propto C^a$ 的指数 $a$ | $D_{\text{opt}} \propto C^b$ 的指数 $b$ |
| :--- | :---: | :---: |
| **1. Minimum over training curves（训练曲线包络极小值）** | $0.50\ (0.488,\ 0.502)$ | $0.50\ (0.501,\ 0.512)$ |
| **2. IsoFLOP profiles（等算力剖面曲线）** | $0.49\ (0.462,\ 0.534)$ | $0.51\ (0.483,\ 0.529)$ |
| **3. Parametric modelling of the loss（参数化损失曲面拟合）** | $0.46\ (0.454,\ 0.455)$ | $0.54\ (0.542,\ 0.543)$ |
| **对比：Kaplan et al. (2020)** | $0.73$ | $0.27$ |

可以看到，除了方法 3 略有偏差外（后文将揭示该方法在原论文中存在拟合细节瑕疵），方法 1 与方法 2 一致指向了极其对称的 **$a \approx 0.50,\ b \approx 0.50$**！

---

### Slide 47 · 方法 1：所有训练曲线并集的极小值包络（Minimum over runs）

![Slide 47](/assets/slides/lec09/slide-47.jpg)

方法 1 与 Kaplan 原论文中的 FLOPs 包络图思路相似——**所有训练曲线并集的下包络极小值构成一条幂律直线。**

- **实验设置（Figure 2：Training curve envelope）**：
  - **左图**：作者启动了从 $70\text{M}$ 到 $10\text{B}$ 参数的一系列模型，每个模型分别采用 **4 种不同的余弦退火周期长度（cosine cycle lengths）** 进行训练。随后在每个 FLOPs 水平切片上提取所有曲线中的最低训练损失点（灰色包络点）。
  - **中图与右图**：将包络线上每个点对应的模型参数量 $N$ 和训练 Token 数 $D$ 分别对 FLOPs 作 log-log 回归，得到极其干净的直线（斜率 $a=0.50,\ b=0.50$）。
  - **外推到 Gopher 算力预算（$5.76 \times 10^{23}$ FLOPs，绿线标出）**：方法 1 预测计算最优模型应当为 **$67\text{B}$ 参数**、训练 **$1.5\text{T}$ tokens**。

---

### Slide 48 · 方法 2：IsoFLOP 剖面曲线（IsoFLOPS）

![Slide 48](/assets/slides/lec09/slide-48.jpg)

**方法 2 的核心步骤**：选定一组离散的固定算力预算 $C$（如 $6\times 10^{18}, 1\times 10^{19}, \dots, 3\times 10^{21}$ FLOPs），在每个固定算力预算下变化模型总参数量 $N$（并相应调整训练 Token 数 $D = C/(6N)$ 以及将**余弦学习率衰减周期严格对齐到该目标 FLOPs 终点**），对每条 IsoFLOP 曲线上的凸谷底（抛物线极小值）取极小，**这些极小值点在双对数空间中连成一条幂律直线。**

- **Figure 3（IsoFLOP curves）解析**：
  - **左图**：每条固定 FLOPs 曲线在 `Loss vs Parameters` 上呈现清晰的 U 型/抛物线谷底（左侧欠参数化、训练过多但模型容量不够；右侧过参数化、模型太大但数据严重不足）。
  - **中图与右图**：提取每条抛物线拟合谷底的 $(N^*, D^*)$ 对 FLOPs 作线性回归（斜率 $a=0.49,\ b=0.51$）。
  - **外推到 Gopher 算力预算（绿线标出）**：方法 2 预测最优模型为 **$63\text{B}$ 参数**、训练 **$1.4\text{T}$ tokens**（对应约 $20\text{ tokens/param}$ 经验法则）。

---

### Slide 49 · 方法 3：联合参数化拟合（Joint / Parametric fits）

![Slide 49](/assets/slides/lec09/slide-49.jpg)

**方法 3 的思路**：在 $(N, D)$ 网格上运行大量模型，使用最小二乘法（准确地说是带 Huber 损失的 L-BFGS 优化）直接拟合如下联合参数化损失函数：
$$\hat{L}(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

- **Figure 4（Parametric fit）解析**：
  - **左图（IsoLoss contours）**：在 `(Training FLOPs, Model size)` 对数平面上绘制出等损失线（IsoLoss contours）。蓝色实线代表**计算有效前沿（Efficient frontier）**，即穿过每条等损失线“所需 FLOPs 最少”之切点的轨迹，在 log-log 空间是一条直线；各条虚线对应不同固定 FLOPs 的切片。
  - **右图（IsoFLOPs slices）**：将拟合出的 $\hat{L}(N, D)$ 沿各个固定 FLOPs 切片画出，与实测数据点对比吻合良好；据此方法 3 原论文预测 Gopher 预算下的最优模型规模为 **$40\text{B}$ 参数**。

---

### Slide 50 · 为什么 Kaplan 与 Chinchilla 会产生如此巨大的差异？

![Slide 50](/assets/slides/lec09/slide-50.jpg)

**核心谜题**：既然 Kaplan et al. (2020) 和 Chinchilla (2022) 都拟合了联合缩放定律，为什么 Kaplan 得出了 $N_{\text{opt}} \propto C^{0.73},\ D_{\text{opt}} \propto C^{0.27}$（即每参数 Token 数随算力下降），而 Chinchilla 却得出 $N_{\text{opt}} \propto C^{0.50},\ D_{\text{opt}} \propto C^{0.50}$？二者在 Gopher 算力处预测的最优模型规模相差超过 4 倍（$280\text{B}$ vs $67\text{B}/70\text{B}$）！

---

### Slide 51 · 解释一：Wortsman et al. 对差异的逐步拆解

![Slide 51](/assets/slides/lec09/slide-51.jpg)

引用论文 ***Resolving Discrepancies in Compute-Optimal Scaling of Language Models***（Porian, Wortsman, Jitsev, Schmidt, Carmon）：

作者通过五步可控实验（图 a $\to$ b $\to$ c $\to$ d/e），精确复现并消除了 Kaplan 与 Chinchilla（Hoffmann）之间从 $a=0.835$ 到 $a=0.497$ 的全部指数偏差：
1. **a. 复现 Kaplan 设定（Reproducing Kaplan et al.）**：得到 $a = 0.835$，外推 Chinchilla 算力最优规模为 $N^*(C_C) = 3\text{T}$；
2. **b. 计入最后一层（嵌入/输出头）FLOPs（Counting last layer FLOPs）**：Kaplan 最初将嵌入层与最后一层参数/算力排除在统计之外；仅补回最后一层 FLOPs 后，指数从 $0.835$ 骤降至 **$a = 0.706$**（$N^*(C_C) = 787\text{B}$）；
3. **c. 修正极小算力预算下过长的 Warmup（Correcting warmup）**：Kaplan 对所有模型使用固定步数的 warmup，导致极小算力模型（小模型）几乎整个训练期都处于 warmup 未充分学习状态，人为压低了小模型的最优性；修正 warmup 长度后，指数降至 **$a = 0.602$**（$N^*(C_C) = 292\text{B}$）；
4. **d. 加入余弦衰减（Cosine decay，未精细调参）**：指数进一步降至 **$a = 0.571$**（$N^*(C_C) = 183\text{B}$）；
5. **e. 优化器超参数（Batch size / LR）调优（Optimizer tuning, no decay）**：当针对每个规模恰当调优 Batch size 与学习率后，即便不使用余弦衰减，指数也收敛到 **$a = 0.497$**，预测 $N^*(C_C) = 77\text{B}$——**与 Chinchilla 完美吻合！**（这说明“余弦衰减本身”或许并非关键，关键在于小模型/短训练期时 Warmup 与 LR/Batch 必须匹配尺度。）

---

### Slide 52 · 解释二：Pearce & Song —— 非嵌入参数选择与小尺度非线性效应

![Slide 52](/assets/slides/lec09/slide-52.jpg)

引用论文 ***Reconciling Kaplan and Chinchilla Scaling Laws***（Tim Pearce, Jinyeop Song）：

即使从**完全同一份 Chinchilla 拟合曲线**出发：
$$\text{Loss}(N_T, D) = \frac{482}{N_T^{0.35}} + \frac{2085}{D^{0.37}} + 1.82$$
只要按 Kaplan 的研究范围（$1\text{k}$ 到 $1.5\text{B}$ 参数）生成训练曲线，并采用两种不同的统计口径，就会自动分裂出两个截然不同的幂律指数：
- **上方分支（Chinchilla 口径）**：以**总参数量 $N_T$**（含嵌入层）与**总算力 $C_T = 6 N_T D$** 寻找计算最优前沿，拟合幂律指数为 **$N_T^* \propto C_T^{0.51}$**（与 Chinchilla 的 $0.50$ 吻合）；
- **下方分支（Kaplan 口径）**：以**非嵌入参数量 $N_{\setminus E}$** 与**非嵌入算力 $C_{\setminus E}$** 寻找计算最优前沿时，在 Kaplan 所处的较小参数区间（$10^5\sim 10^8$），由于嵌入层参数在总参数中占比不可忽略且随 $N_{\setminus E}$ 变化呈现**局部非线性弯曲**（见右图红色前沿在左下角弯曲、右上角渐近趋直），对该局部区间做线性回归会得到 **$N_{\setminus E}^* \propto C_{\setminus E}^{0.78}$**（极其接近 Kaplan 的 $0.73$），而当 $N_{\setminus E}$ 足够大进入大尺度渐近区（右图橙线）时，斜率依然会回到 $0.51$！

---

### Slide 53 · 趣味补充：Chinchilla 方法 3 原论文中的拟合瑕疵（Besiroglu et al., 2024）

![Slide 53](/assets/slides/lec09/slide-53.jpg)

引用 **Besiroglu et al. (2024)**（Epoch AI 团队）：

- Chinchilla 原论文中的**方法 3（Parametric fit）其实存在拟合错误**（原论文预测 $a=0.46, b=0.54$，导致图 4 中在 Gopher 算力下预测 $40\text{B}$ 而非方法 1/2 的 $63\text{B}\sim 67\text{B}$，且声称最优 $D/N$ 随算力不断大幅增长）。
- Besiroglu 等人通过“数据取证（data forensics）”从 Chinchilla 论文 PDF 矢量图中恢复了全部原始实验散点数据并重新拟合，发现：
  - **左图（Residuals 残差分布）**：Hoffmann 原论文的拟合残差明显偏离零点（均值约 $-0.05$，系统性高估/偏置）；而重新正确优化后的拟合残差干净地以 $0.00$ 为中心对称分布；
  - **右图（Optimal tokens per parameters ratio vs Training compute）**：Hoffmann 原论文的方法 3 曲线（绿色）错误预测 $D/N$ 在 $10^{25}$ FLOPs 时会攀升至 $>100$；而修复后的方法 3 曲线（蓝色，附带置信带）与经典的 **$D/N \approx 20$ 经验法则**及方法 1、方法 2 高度一致！

---

### Slide 54 · 重要工程注记：“训练最优”往往并不是你真正想要的！

![Slide 54](/assets/slides/lec09/slide-54.jpg)

**Chinchilla 回答的问题是：在固定训练算力预算（fixed training compute）下，如何获得 Loss 最低的模型。**

但在真实生产部署中，**绝大部分总算力消耗发生在推理阶段（inference）而非训练阶段**！因此，现代大模型普遍采用**“过训练（over-train）”策略**——故意用远超 $20\times$ 参数量的 Token 去训练一个更小的模型，以换取极低的推理显存与延迟成本：

| 代表模型 | Token-to-Parameter 比例 ($D / N$) |
| :--- | :--- |
| **GPT-3 (175B)** | **2 tokens / param**（严重欠训练，受 Kaplan 定律影响） |
| **Chinchilla (70B)** | **20 tokens / param**（严格训练算力最优基线） |
| **LLaMA-65B** | **22 tokens / param**（接近 Chinchilla 最优比例） |
| **Llama 2 70B** | **29 tokens / param**（开始适度过训练） |
| **Mistral 7B** | **110 tokens / param**（面向推理高度过训练） |
| **Llama 3 70B** | **215 tokens / param**（15T tokens，深度过训练） |

**核心经济学直觉**：模型部署后预期的推理调用量越大，在训练阶段多花前置成本（upfront cost）把小模型喂得更饱、压榨出更强性能就越划算。

---

### Slide 55 · 无处不在的 IsoFLOPs（Isoflops everywhere）

![Slide 55](/assets/slides/lec09/slide-55.jpg)

像 **IsoFLOPs** 这样的方法不仅易于工程执行，而且规律通常非常干净，目前已广泛推广到语言建模之外的各类生成式架构中：

- **上方（Diffusion 模型，Gulrajani+ 2023）**：分别绘制了自回归语言模型（左图）与扩散语言模型（中图）的 IsoFLOP 曲线，均呈现干净的 U 型谷底（五角星标出最优参数点）；右图将二者的计算最优前沿曲线放在一起对比，量化衡量扩散模型相对自回归模型在 NLL 上的算力差距。
- **下方（MoE 混合专家模型，Abnar+ 2025）**：在 MoE 中将二维 IsoFLOP 曲线推广为以稀疏度 $S$ 和参数量（总参数 $N$ 或激活参数 $N_{\text{active}}$）为底面的三维 IsoFLOP 损失曲面，同样干净地定位出给定算力预算下的最优稀疏度与最优参数配置。

---

## 本讲总结

### Slide 56 · 模型与算力的缩放定律总结

![Slide 56](/assets/slides/lec09/slide-56.jpg)

**模型与算力的缩放定律（Scaling laws for models and compute）**：

- 对数-线性（log-linearity）规律不仅适用于数据规模，也同样完美延伸至**模型参数量**与**训练算力**！
- **基于小模型实现科学决策**：
  - 选择最优优化器（如 Adam vs SGD）
  - 选择最优模型架构与规模配置
- **做出明智的资源分配权衡**：
  - 该训练更大的模型，还是投入更多数据？

---

### Slide 57 · 全讲回顾：令人惊叹且极其实用的 Scaling Laws

![Slide 57](/assets/slides/lec09/slide-57.jpg)

**Recap：缩放定律 —— 既令人惊叹又极其有用！**

- **数据缩放（Data scaling）**：深刻理解数据规模、配比与重复如何影响模型性能，并拥有简洁清晰的统计理论解释（多项式估计误差与内在维度）；
- **模型缩放（Model scaling）**：通过小规模先导实验预测大模型超参数与最优资源配比，大幅降低动辄数千万美元的大规模试错训练成本；
- **将缩放视为预测科学（Scaling as prediction）**：定量看清哪些难题可以通过“算力蛮力（brute forced）”随规模自然攻克，哪些结构性瓶颈（如数据耗尽、下游失配、推理成本）必须依赖架构与系统工程创新。
