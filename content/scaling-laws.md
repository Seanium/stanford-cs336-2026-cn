---
title: "L9 & L11：Scaling Laws、IsoFLOP 与超参迁移"
---

想象这样一个前沿大语言模型研发场景：团队获得了 10,000 张 NVIDIA B200 GPU 为期一个月的算力配额，目标是训练一个开源旗舰语言模型。分布式训练框架与基础设施已就绪（对应 Assignment 2），高质量预训练语料也已完成清洗配比（对应 Assignment 4）。此时面临最昂贵、容错率最低的核心决策：**究竟应当训练多大的模型、喂多少 Token、选择怎样的深度/宽度纵横比，以及如何设置批次大小（Batch Size）与学习率（Learning Rate）？**

在没有系统化预测方法时，工程团队只有两条路径：要么在大模型上反复试错调参（单次试错即耗费数百万美元），要么盲目照搬既有模型的超参配置（cargo culting）。Stanford CS336（Spring 2026）第 9 讲（*Scaling Laws — Basics*）与第 11 讲（*Scaling — Case Study and Details*）由 Tatsunori Hashimoto 主讲，系统回答了这一问题：**利用在小规模模型上拟合出的简单、可外推的经验缩放定律（Scaling Laws），以极低成本预测千亿级训练运行的最优资源分配与超参数配置。**

---

## 一、缩放定律的历史脉络与理论直觉

### 1.1 从理论样本复杂度上界到神经缩放曲线

统计学与学习理论长期研究模型误差如何随样本量 $n$ 下降（例如有限假设集 $|\mathcal{H}| = k$ 的 VC 维泛化界、Hall 1989 对光滑密度估计的极小极大收敛率）。然而经典理论给出的是**最坏情况上界（upper bounds）**，而非大语言模型在真实数据分布上实际实现的测试损失值。

经验缩放定律（Empirical Data Scaling Laws）试图建立从数据集大小 $n$（或 Token 数 $D$）直接映射到实际测试误差的简洁解析式，其演进脉络跨越三十余年：

| 年份与工作 | 研究对象 | 核心经验发现 |
| :--- | :--- | :--- |
| **Cortes et al. (1993)** | 早期学习曲线 | 最早提出经验数据缩放定律，用幂律形式拟合测试误差随训练样本量的下降曲线。 |
| **Banko & Brill (2001)** | 词义消歧多种分类器 | 展示在自然语言任务上，测试准确率随数据量增长呈近似对数线性（log-linear）提升，且数据规模增长的影响常压倒模型算法差异。 |
| **Kolachina et al. (2012)** | 机器翻译 | 系统验证数据量与下游翻译指标（BLEU）之间的幂律函数形式。 |
| **Hestness et al. (2017)** | 神经机器翻译、语言模型、语音识别 | 最早的大规模神经网络经验缩放研究：提出泛化误差随数据增长经历**三阶段曲线**——小数据随机猜测区（small-data region）$\to$ 幂律缩放区（power-law region）$\to$ 不可约误差平台（irreducible error region）；同时前瞻性地讨论了按算力缩放、能力“涌现”现象以及“训练速度即精度（speed = accuracy）”。 |
| **Kaplan et al. (2020)** | 自回归 Transformer LM | 在跨越 6 个以上数量级的模型参数量 $N$、数据量 $D$ 与训练算力 $C$ 上，验证交叉熵测试损失呈高度平滑的双对数线性幂律，并系统分析架构、深度、批次大小对缩放行为的影响。 |

### 1.2 双对数线性幂律的数学根源

在 Kaplan et al. (2020) 的实证观测中，当模型容量不受限（或数据不受限）时，语言模型的交叉熵测试损失 $L$ 与数据量 $D$、参数量 $N$ 或算力 $C$ 在双对数坐标（log-log plot）下呈现近乎完美的直线，即**无尺度幂律（Scale-free Power Law）**：

$$
L(D) \approx \left(\frac{D_c}{D}\right)^{\alpha_D}, \qquad L(N) \approx \left(\frac{N_c}{N}\right)^{\alpha_N}, \qquad L(C) \approx \left(\frac{C_c}{C}\right)^{\alpha_C}
$$

为什么经验误差的下降必然呈现“单调”是显而易见的，但**为什么它在双对数坐标下恰好是一条直线（多项式衰减 $n^{-\alpha}$），且神经语言模型的指数 $\alpha$ 远小于 $1$？** Lecture 9 通过两个渐进的数学模型阐明了直觉。

#### 模型 A：参数化均值估计（斜率 $\alpha = 1$）

设输入样本 $x_1, \dots, x_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$，估计量为样本均值 $\hat{\mu} = \frac{1}{n}\sum_{i=1}^n x_i$。其均方误差满足：

$$
\mathbb{E}\left[(\hat{\mu} - \mu)^2\right] = \frac{\sigma^2}{n}
$$

两边取对数即得到一条标准的双对数线性缩放定律：

$$
\log(\text{Error}) = -\log n + 2\log\sigma
$$

大多数经典参数统计模型（线性回归、有限维极大似然估计等）的渐近泛化误差均服从 $\Theta(1/n)$ 速率，对应双对数坐标中斜率为 $-1$ 的直线。然而在真实神经网络中，观测到的幂律斜率平缓得多：机器翻译、语音识别与语言模型的指数通常仅在 $\alpha \approx 0.07\text{–}0.35$ 之间，与 $-1$ 相去甚远。

#### 模型 B：非参数函数估计与内在维度理论（斜率 $\alpha = 1/d$）

神经网络具备逼近任意连续函数的非参数灵活性。考虑在二维单位正方形 $[0,1]^2$ 上均匀采样 $x_1, \dots, x_n$，观测 $y_i = f(x_i) + \varepsilon_i$（$\varepsilon_i \sim \mathcal{N}(0, 1)$），任务是估计光滑函数 $f$。采用局部平均（直方图/分箱）估计器，将 $[0,1]^2$ 划分为边长为 $h = n^{-1/4}$ 的子网格：

- 总网格数约为 $(n^{1/4})^2 = \sqrt{n}$；
- 每个网格内期望落入 $n / \sqrt{n} = \sqrt{n}$ 个样本，因此每个网格内的方差项为 $\Theta(1/\sqrt{n})$，加上与 $h^2$ 相关的光滑偏置项，总体误差为 $\text{Error} \approx n^{-1/2} + \text{smoothness terms}$。

推广至 $d$ 维流形，平衡方差与偏置后的极小极大非参数收敛率为：

$$
\text{Error}(n) = \Theta\left(n^{-\Theta(1/d)}\right) \implies \log(\text{Error}) = -\frac{c}{d}\log n + C_0
$$

基于这一机制，**Bahri et al. (2021)** 提出了数据缩放定律的**内在维度理论（Intrinsic Dimensionality Theory）**：在分辨率受限（resolution-limited）或方差受限（variance-limited）机制下，幂律指数 $\alpha$ 与数据流形的内在维度 $d_{\text{intrinsic}}$ 成反比（例如 $\alpha \approx 4/d_{\text{intrinsic}}$）。尽管自然语言数据的真实内在维度难以精确估计、该理论在定量上尚未做到完全严密，但它清晰地解释了为何高维复杂模态（如自然语言）的缩放指数远小于经典参数模型的 $1$。

---

## 二、进阶数据缩放定律：分布偏移、配比与有限数据重复

基础数据缩放定律假设样本从单一分布无限次无重复采样，但真实大语言模型预训练面临三大核心数据工程约束：**数据来源的分布组成**、**有限高质量数据的多轮重复**以及**过滤阈值与训练规模的协同**。

### 2.1 数据组成与分布偏移（Hashimoto 2021）

当训练数据分布与目标评估分布存在差异，或训练集由多个子域混合而成时，数据组成如何影响缩放曲线？Hashimoto (2021) 的分布偏移缩放定律表明：**数据组成主要改变双对数曲线的截距（offset / 乘性常数），而不改变斜率（exponent）。** 这意味着更贴合目标分布、覆盖更多样化子域的数据集可以在任意算力尺度下带来稳定的常数倍数据效率增益。

在实际操作中，研究者自然希望直接建立“数据配比 $\to$ 缩放曲线”的联合缩放定律（例如在多个小模型上拟合配比对损失函数的影响并外推至大模型），但 Lecture 9 指出，**通过缩放定律精确外推最优数据配比在实践中相当困难**——不同领域（如代码、数学、网页文本）在不同模型尺度下的吸收速率存在细微交叉，工程上往往不得不结合小模型直接对比筛选（empirical eval）与多尺度验证。

### 2.2 数据受限缩放：多轮重复的边际递减（Muennighoff et al. 2023）

公开高质量互联网文本的总量是有限的。当可用唯一 Token 数为 $U_D$，且我们将同一批数据重复训练多个 epoch 时，重复样本的价值如何衰减？Muennighoff et al. (2023) 的 *Scaling Data-Constrained Language Models* 将标准缩放定律中的总 Token 数 $D$ 替换为**有效数据量（Effective Data）$D'$**（模型参数在极端过参数化下也有对称的有效参数量 $N'$）：

$$
D' = U_D + U_D R_D^* \left(1 - e^{-R_D / R_D^*}\right)
$$

其中：
- $U_D$ 为数据集中唯一（去重后）的 Token 数量；
- $R_D = \frac{D}{U_D} - 1$ 表示超出第一轮（epoch 1）之外的**额外重复次数**（即总训练轮数为 $1 + R_D$）；
- $R_D^*$ 为表征重复价值衰减速率的经验常数（论文拟合值约为 $R_D^* \approx 15$）。

这一指数饱和公式具有两个直接的工程推论：
1. **小幅重复几乎无损**：当 $R_D \ll R_D^*$ 时，利用泰勒展开 $1 - e^{-x} \approx x$，有 $D' \approx U_D(1 + R_D) = D$。实证表明，将高质量语料重复训练至多 **约 4 个 epochs** 时，损失与使用全新无重复 Token 的差距微乎其微。
2. **过度重复迅速饱和**：当 $R_D \to \infty$ 时，$D' \to U_D(1 + R_D^*)$，无论再追加多少训练算力，额外重复都无法继续降低测试损失。此时继续增加算力必须转向扩大模型参数量 $N$（尽管单参数效用也会下降）或引入合成数据/新语料源。

### 2.3 算力不受限场景与尺度自适应数据筛选

Lecture 9 特别强调了关于数据缩放定律的两条重要警示：
1. **盲目外推会“打破”缩放定律**：缩放定律成立的前提是数据质量与重复率维持在拟合假设之内，一旦触及有限数据壁垒或分布剧变，简单幂律就会失效。
2. **缩放定律本质上是“标准流程的经验下界”**：更优的数据去重、质量过滤与课程学习（data pruning / curation）能够突破既有缩放定律的常数甚至斜率。

将“高质量子集带来更好截距”与“重复数据存在边际递减”两者结合，直接导出一条关键结论：**最优数据筛选策略必须随训练规模自适应调整（scale-adaptive data selection）**。在小算力（少 Token）预算下，只保留最顶尖 1%–10% 的高质量数据不会触发重复，收益最大；但在超大规模训练（如 15T Token）中，若仍维持同样严苛的过滤阈值，将导致唯一 Token $U_D$ 过小、被迫重复数十个 epochs，反而因 $D'$ 饱和导致最终模型不如放宽阈值、保持低重复率的策略。

---

## 三、面向模型工程的超参数缩放定律

缩放定律的另一大核心价值，是在投入大规模训练之前，通过小模型族的拟合提前锁定关键架构与优化决策。Lecture 9 基于 Kaplan et al. (2020) 及后续研究逐一剖析了五个工程维度。

### 3.1 架构与优化器选择

- **Transformers vs LSTMs（Kaplan et al. 2020）**：若用暴力实验验证“175B 参数的 LSTM 能否打赢 GPT-3”，需耗费数千万美元。通过缩放定律方法，仅需在 $10^5$ 至 $10^8$ 参数量级分别绘制 Transformer 与 LSTM 的损失-参数曲线，即可清晰看到 Transformer 不仅截距更低（同等参数量下损失显著更优），且在高上下文长度和更大规模下保持更优的扩展趋势，从而在极低成本下完成架构选型。
- **跨架构缩放（Tay et al. 2022）**：在对比十余种 Transformer 变体（如 Performer、Switch Transformer、Evolved Transformer、Universal Transformer 等）时，不同架构的缩放曲线斜率可能不同，存在“小尺度胜出但大尺度被反超”的交叉现象（crossover）。因此，架构消融实验绝不能只看单一小规模点的绝对指标，而必须观察跨多个数量级的缩放趋势。
- **优化器选择（Hestness et al. 2017）**：早在前 Transformer 时代（Recurrent Highway Networks），研究者就发现 Adam 与 SGD 在相同数据缩放曲线上呈现出清晰的常数效率差距，证明优化器决策同样可以通过小规模缩放曲线预判（不过第 11 讲将指出，不同优化器的最优超参本身对尺度高度敏感，必须极其谨慎）。

### 3.2 深度、宽度、纵横比与参数异质性

- **层数与纵横比（Aspect Ratio $d_{\text{model}} / n_{\text{layer}}$）**：Kaplan et al. (2020) 发现，将 Transformer 从 1 层增加到 2 层会带来巨大的损失下降；但当层数超过 2–4 层后，只要**非嵌入参数总量 $N_{\text{non-emb}}$ 固定**，模型在相当宽泛的深度/宽度纵横比范围内（从较浅较宽到较深较窄）测试损失几乎保持不变（差异通常在 1%–2% 以内）。这一重要性质让工程师在设计超大模型时，可以优先围绕硬件通信拓扑与流水线/张量并行效率来选择 $(n_{\text{layer}}, d_{\text{model}})$，而不必过度担忧纵横比微调。
- **并非所有参数生而平等**：
  - **Embedding 参数**：词表嵌入矩阵与输出投影层包含 $V \cdot d_{\text{model}}$ 个参数（若不共享权重则为 $2 V d_{\text{model}}$），这些参数每次前向仅稀疏查表激活当前 Token 对应的行，其对损失的缩放贡献与稠密 Transformer 主干层（$12 n_{\text{layer}} d_{\text{model}}^2$）完全不同。在小模型中 Embedding 参数占比极高，是否将其计入 $N$ 会剧烈扭曲缩放指数。
  - **混合专家模型（MoE）参数**：在 MoE 架构中，总参数量 $N_{\text{total}}$ 与单 Token 激活参数量 $N_{\text{active}}$ 解耦，计算量仅取决于 $N_{\text{active}}$ 而容量受限于 $N_{\text{total}}$。Abnar et al. (2025) 等最新研究表明，MoE 需要引入稀疏度（sparsity）或专家数作为额外变量来刻画其独立的缩放曲面。

### 3.3 临界批次大小（Critical Batch Size, $B_{\text{crit}}$）

增大批次大小 $B$ 能提升分布式 GPU 集群的数据并行吞吐、缩短训练墙钟时间（wall-clock time），但超过某一阈值后，继续增大 $B$ 会出现剧烈的样本效率边际递减——即达到相同目标损失 $L$ 所需的总 Token 数 $E = B \cdot S$ 大幅上升。

McCandlish et al. (2018) 与 Kaplan et al. (2020) 给出了**临界批次大小 $B_{\text{crit}}$** 的精确操作性定义：固定一个目标验证损失 $L$，扫描不同的批次大小 $B$，记录每个 $B$ 达到该损失所需的梯度更新步数 $S$ 与总样本/Token 数 $E = B \cdot S$。经验上，$(S, E)$ 严格落在如下双曲线上：

$$
\left(\frac{S}{S_{\min}} - 1\right)\left(\frac{E}{E_{\min}} - 1\right) = 1
$$

等价地，定义 $B_{\text{crit}} \equiv \frac{E_{\min}}{S_{\min}}$，则步数与样本数可显式写为 $B$ 的函数：

$$
S(B) = S_{\min}\left(1 + \frac{B_{\text{crit}}}{B}\right), \qquad E(B) = E_{\min}\left(1 + \frac{B}{B_{\text{crit}}}\right)
$$

其中 $S_{\min}$ 是批次趋于无穷大（无梯度噪声）时达到目标损失所需的最少步数，$E_{\min}$ 是批次趋于零（极致数据效率）时所需的最少样本数。由此可见：
- 当 $B \ll B_{\text{crit}}$ 时，$E \approx E_{\min}$（几乎不浪费算力），且步数 $S \propto 1/B$ 随并行度线性缩短（理想加速）；
- 当 $B \gg B_{\text{crit}}$ 时，$S \approx S_{\min}$（增加 GPU 不再加快收敛），而总样本消耗 $E \propto B$ 线性浪费；
- 当 $B = B_{\text{crit}}$ 时，$S = 2 S_{\min}$ 且 $E = 2 E_{\min}$，恰好位于时间-算力 Pareto 前沿的拐点。

从随机优化理论看，$B_{\text{crit}}$ 近似等于**梯度噪声尺度（Gradient Noise Scale）**：

$$
B_{\text{crit}} \approx \mathcal{B}_{\text{noise}} = \frac{\operatorname{tr}(\Sigma)}{\|G\|_2^2}
$$

其中 $G = \mathbb{E}[g]$ 为真实总体梯度，$\Sigma = \operatorname{Cov}(g)$ 为单样本梯度的协方差矩阵。随着训练推进、模型测试损失 $L$ 不断降低，梯度信噪比下降（$\|G\|_2^2$ 衰减快于 $\operatorname{tr}(\Sigma)$），从而使临界批次大小随目标损失呈幂律增长：

$$
B_{\text{crit}}(L) = \frac{B_*}{L^{1/\alpha_B}} \qquad (\text{Kaplan et al. 拟合值 } \alpha_B \approx 0.21)
$$

这一规律的工程意义极为明确：**目标损失越低（即训练规模越大），系统所能高效利用的最大批次大小就越大**；因此在超大规模预训练中，往往需要随规模增大（甚至在单次训练前期采用 Batch Size Warmup）逐步拉高全局批次大小。

### 3.4 学习率漂移与下游任务的“涌现”警示

如果采用标准初始化（Standard Parameterization）朴素地放大模型宽度，最优学习率并非恒定，而是随模型规模增大持续下移（Yao et al. 2024；Yang et al. 2022），这正是第 11 讲将深度展开的 $\mu$P（Maximal Update Parameterization）与实证超参缩放规律所要解决的问题。

此外，Lecture 9 给出了一条至关重要的警示：**预训练交叉熵损失（Cross-Entropy Loss）的平滑可预测性，并不自动等价于下游任务评测指标的平滑可预测性。** Tay et al. (2023) 指出，上游困惑度更低的架构在特定下游任务上可能出现排序反转；而 Wei et al. (2022) 展示了著名的下游能力“涌现（Emergence）”现象——在模运算、音标转写、词汇重组、波斯语问答与多任务 NLU 等任务上，当训练算力低于某个临界点（如 $10^{22}$ FLOPs）时，精确匹配率或准确率长期停留在随机猜测基线，超过临界点后骤然跃升。

![Wei et al. (2022) 展示的 8 个下游任务随训练 FLOPs 增长呈现的“涌现”跃升曲线：LaMDA、GPT-3、Gopher、Chinchilla、PaLM 在跨越约 10^22 至 10^23 FLOPs 阈值后，准确率或精确匹配率从随机基线（粉色虚线）骤然攀升。](/assets/images/wei-emergence-plot.png)

后续研究（Schaeffer et al. 2023）进一步澄清，这类剧烈跳变很大程度上源于**非线性、不连续的评测指标**（如 Exact Match、多步推理全对才得分的 0/1 指标）：假设单个 Token 正确率为 $p$ 且随规模平滑增长，则长度为 $L$ 的序列精确匹配率 $p^L$ 必然呈现陡峭的“膝盖状”拐点；若改用连续代理指标（如正确选项的对数似然或 Brier Score），下游能力随算力依然呈现平滑单调的缩放规律。这也成为 LLaMA 3 等现代模型采用“两阶段下游缩放预测”（先预测负对数似然 NLL，再用 Sigmoid 映射至准确率）的理论基础。

---

## 四、计算最优缩放：Kaplan vs Chinchilla 与三种拟合方法

在固定总训练算力预算 $C \approx 6ND$ 的约束下，最经典的资源分配问题是：**应该训练更大的模型（增加 $N$），还是训练更多的数据（增加 $D$）？** 这一问题构成了缩放定律文献中最著名的历史转折——Kaplan et al. (2020) 与 Hoffmann et al. (Chinchilla, 2022) 的交锋。

### 4.1 联合模型-数据缩放函数形式

多个工作提出将模型大小与数据量纳入同一联合损失函数 $L(N, D)$：
- **Rosenfeld et al. (2020)**：可加幂律形式 $L(N, D) = a N^{-\alpha} + b D^{-\beta} + E$，在小数据小模型网格上拟合指数即可准确预测大尺度误差。
- **Kaplan et al. (2020)**：带耦合指数的非对称形式：

$$
L(N, D) = \left[\left(\frac{N_c}{N}\right)^{\alpha_N / \alpha_D} + \frac{D_c}{D}\right]^{\alpha_D}
$$

- **Hoffmann et al. (Chinchilla, 2022)**：回归简洁的可加不可约熵形式：

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

其中 $E$ 为自然语言分布的不可约熵（香农下界），$A/N^\alpha$ 为有限模型容量的逼近误差，$B/D^\beta$ 为有限训练步数/样本导致的估计与优化误差。

### 4.2 Chinchilla 的三种拟合方法

为了彻底检验最优缩放指数 $N_{\text{opt}} \propto C^a$ 与 $D_{\text{opt}} \propto C^b$（满足 $a + b = 1$），DeepMind 团队在 Chinchilla 论文中训练了超过 400 个参数量横跨 70M 至 16B、训练量横跨 5B 至 500B Token 的语言模型，并设计了三种相互独立的方法来拟合缩放定律：

| 拟合方法 | 核心流程 | 拟合得到的指数 $(a, b)$ | 优缺点评估 |
| :--- | :--- | :--- | :--- |
| **Approach 1：固定模型规模与下包络线（Envelope）** | 选定一组固定参数量 $N$，每个模型使用 4 组不同的总训练步数（且余弦学习率衰减周期严格匹配各自的总步数）。将所有训练曲线的平滑损失绘制在 $(C, L)$ 平面上，取全局**下包络线**上的极小值点 $(C, N_{\text{opt}}, D_{\text{opt}})$ 拟合幂律。 | $a = 0.50,\; b = 0.50$ | 直观且不假设 $L(N,D)$ 的具体解析形式；但对不同模型密度的覆盖敏感，且每个模型需从头训练多个衰减周期。 |
| **Approach 2：等算力剖面（IsoFLOP Profiles）** | 固定 9 个算力预算 $C_i \in [6\times 10^{18}, 3\times 10^{21}]$ FLOPs；在每个 $C_i$ 下变化模型大小 $N_{ij}$（对应 $D_{ij} = C_i / (6 N_{ij})$），形成一条 U 型（抛物线状）的最终损失曲线；对每条剖面拟合关于 $\log N$ 的二次函数求出谷底 $N_{\text{opt}}(C_i)$，再对 $\langle C_i, N_{\text{opt}}(C_i)\rangle$ 拟合幂律。 | $a = 0.49,\; b = 0.51$ | **工程界最常用、最干净的方法**（CS336 Assignment 3、DeepSeek、LLaMA 3、Hunyuan 均采用此法），直接对目标算力预算切片，外推稳健。 |
| **Approach 3：参数化联合拟合（Parametric Fit）** | 利用全部 $(N, D, L)$ 网格点，采用 Huber Loss 与 L-BFGS 优化器直接拟合 $L(N,D) = E + A/N^\alpha + B/D^\beta$ 的 5 个参数，再代入拉格朗日解析解 $a = \frac{\beta}{\alpha+\beta},\; b = \frac{\alpha}{\alpha+\beta}$。 | 原文：$a = 0.46,\; b = 0.54$<br>Epoch 修正：$a = 0.51,\; b = 0.49$ | 可预测任意非计算最优 $(N, D)$ 点的绝对损失值（对过训练分析至关重要）；但非线性优化易陷入局部极小值，对参数初值与损失加权敏感。 |

![Chinchilla Approach 2（IsoFLOP 剖面法）：左图展示 9 个固定算力预算（6e18 至 3e21 FLOPs）下训练损失随模型参数量变化的 U 型抛物线；中图与右图将各条曲线谷底对应的最优参数量与最优 Token 数在双对数坐标下线性外推至 Gopher 算力预算（5.76e23 FLOPs），预测计算最优点为约 63B 参数与 1.4T Token。](/assets/images/chinchilla-isoflop.png)

### 4.3 可执行代码：IsoFLOP 拟合（Approach 2）与参数化联合拟合（Approach 3）

下面的 Python 脚本演示了 Chinchilla Approach 2（直接对应 CS336 Assignment 3 中 `data/isoflops_curves.json` 的处理流程）与 Approach 3（使用对数空间 `logsumexp` 数值稳定技巧与 Huber 损失进行 L-BFGS 拟合）的标准工程实现：

```python
import json
from collections import defaultdict
import numpy as np
from scipy.optimize import curve_fit, minimize
from scipy.special import huber, logsumexp


def fit_chinchilla_isoflops(runs: list[dict], use_quadratic_min: bool = True):
    """
    Chinchilla Approach 2 (IsoFLOP Profiles):
    runs: [{"parameters": N, "compute_budget": C, "final_loss": L}, ...]
    """
    by_budget = defaultdict(list)
    for r in runs:
        by_budget[r["compute_budget"]].append((r["parameters"], r["final_loss"]))

    budgets, n_opts, d_opts = [], [], []
    for C in sorted(by_budget.keys()):
        pts = sorted(by_budget[C], key=lambda x: x[0])
        Ns = np.array([p[0] for p in pts], dtype=np.float64)
        Ls = np.array([p[1] for p in pts], dtype=np.float64)

        if use_quadratic_min and len(Ns) >= 3:
            # 在 log(N) 空间拟合抛物线 L(u) = c2 * u^2 + c1 * u + c0
            u = np.log(Ns)
            c2, c1, _ = np.polyfit(u, Ls, deg=2)
            if c2 > 0:
                u_opt = -c1 / (2.0 * c2)
                # 防止抛物线极值落到采样区间之外过多
                u_opt = np.clip(u_opt, u.min(), u.max())
                n_opt = float(np.exp(u_opt))
            else:
                n_opt = float(Ns[np.argmin(Ls)])
        else:
            # Assignment 3 推荐的稳健基线：直接取该预算下验证损失最低的实验点
            n_opt = float(Ns[np.argmin(Ls)])

        budgets.append(C)
        n_opts.append(n_opt)
        d_opts.append(C / (6.0 * n_opt))

    budgets = np.array(budgets)
    n_opts = np.array(n_opts)
    d_opts = np.array(d_opts)

    # 在对数空间拟合幂律：log(N_opt) = log(k_N) + a * log(C)
    # 相比直接在原空间用 curve_fit，对数线性回归可避免极大 C 主导残差平方和
    a, log_kN = np.polyfit(np.log(budgets), np.log(n_opts), deg=1)
    b, log_kD = np.polyfit(np.log(budgets), np.log(d_opts), deg=1)

    return {
        "a": a, "k_N": np.exp(log_kN),
        "b": b, "k_D": np.exp(log_kD),
        "predict_N": lambda C_target: np.exp(log_kN) * (C_target ** a),
        "predict_D": lambda C_target: np.exp(log_kD) * (C_target ** b),
    }


def fit_chinchilla_parametric(Ns: np.ndarray, Ds: np.ndarray, Ls: np.ndarray, delta: float = 1e-3):
    """
    Chinchilla Approach 3:
    拟合 L(N, D) = exp(e) + exp(a_log - alpha * log N) + exp(b_log - beta * log D)
    采用 log(L) 空间的 Huber loss（delta = 1e-3）并用多组网格初值运行 L-BFGS-B。
    """
    log_N = np.log(Ns)
    log_D = np.log(Ds)
    log_L = np.log(Ls)

    def objective(theta):
        e_log, a_log, b_log, alpha, beta = theta
        # log(E + A/N^alpha + B/D^beta) = logsumexp([e_log, a_log - alpha*log_N, b_log - beta*log_D])
        terms = np.vstack([
            np.full_like(log_N, e_log),
            a_log - alpha * log_N,
            b_log - beta * log_D,
        ])
        pred_log_L = logsumexp(terms, axis=0)
        return np.sum(huber(delta, pred_log_L - log_L))

    best_res = None
    # 多起点初始化以规避非凸局部极小（复现 Besiroglu et al. 2024 建议）
    for alpha0 in (0.25, 0.35, 0.45):
        for beta0 in (0.25, 0.35, 0.45):
            init = np.array([np.log(1.7), np.log(400.0), np.log(400.0), alpha0, beta0])
            bounds = [(-2, 3), (0, 20), (0, 20), (0.05, 1.5), (0.05, 1.5)]
            res = minimize(objective, init, method="L-BFGS-B", bounds=bounds)
            if best_res is None or res.fun < best_res.fun:
                best_res = res

    e_log, a_log, b_log, alpha, beta = best_res.x
    E, A, B = np.exp([e_log, a_log, b_log])
    return {
        "E": E, "A": A, "B": B, "alpha": alpha, "beta": beta,
        "a_opt": beta / (alpha + beta),
        "b_opt": alpha / (alpha + beta),
    }
```

### 4.4 为何 Kaplan 与 Chinchilla 结论截然不同？

Kaplan et al. (2020) 预测 $N_{\text{opt}} \propto C^{0.73},\; D_{\text{opt}} \propto C^{0.27}$——这意味着算力每扩大 $10\times$，模型参数应扩大 $5.4\times$，而训练 Token 仅需扩大 $1.86\times$，每参数分配的 Token 数 $D/N$ 随规模增大而下降。正是在该结论指引下，OpenAI（GPT-3 175B @ 300B tokens）与 DeepMind（Gopher 280B @ 300B tokens）建造了严重**欠训练（under-trained）**的巨型模型。而 Chinchilla 得出 $N_{\text{opt}} \propto C^{0.50},\; D_{\text{opt}} \propto C^{0.50}$——$N$ 与 $D$ 应等比例放大，维持约 **$D / N \approx 20$ tokens/param**，并据此训练 70B 参数、1.4T Token 的 Chinchilla 模型，以相同算力全面超越 4 倍大的 Gopher 280B。

为什么两篇同样拟合联合缩放定律的顶会/顶刊论文会产生如此悬殊的指数差异？Lecture 9（Slides 50–53）结合 Pearce & Song (2024) 与 Porian et al. (2024) 的复现研究，系统拆解了三大根因：

1. **非嵌入参数 vs 总参数计数（最主要因素之一）**：Kaplan 在统计 $N$ 时**排除了输入嵌入层与最后一层输出投影（unembedding）的参数**，仅保留 Transformer 主干非嵌入参数 $N_{\text{non-emb}}$；而 Chinchilla 统计的是**总参数量 $N_{\text{total}}$**。在小算力实验中（例如 $N_{\text{non-emb}} \sim 10^6\text{–}10^7$），词表 $V \approx 5\times 10^4$ 对应的嵌入层占总参数量的绝大部分，导致两种计数方式在双对数图左端产生显著非线性弯曲，直接拉高了 Kaplan 的参数缩放斜率 $a$。
2. **固定学习率衰减周期与过长 Warmup**：Kaplan 对所有模型使用单一固定长度的余弦退火周期（250k 步），并直接读取训练中途尚未完成学习率衰减的检查点作为较小 $D$ 的损失；此外其在极小算力预算下的 Warmup 步数占比过高。Chinchilla 将每次实验的余弦周期严格对齐到该次实验的总 Token 数 $D$（后续研究也指出，若批次大小与学习率随尺度精准调优，衰减本身的影响弱于参数计数与超参失配）。
3. **固定批次大小与小尺度非线性**：Kaplan 在大量小算力点上使用过大的固定批次大小（超出小模型的 $B_{\text{crit}}$），浪费了有效优化步数，人为抬高了小模型在多 Token 下的损失，从而让曲线误判“增加数据收益低、应把算力押注在更大模型上”。

#### 数据法医补充：Chinchilla Approach 3 的拟合瑕疵（Besiroglu et al. 2024）

细心的读者会发现，Chinchilla 原文 Approach 3 给出的参数为 $E=1.69,\; A=406.4,\; B=410.7,\; \alpha=0.34,\; \beta=0.28$，由此导出的最优指数为 $a = 0.45,\; b = 0.55$，且预测的 $D/N$ 比例与 Approach 1、2（约 20:1）存在明显偏差，置信区间也异常宽泛。Epoch AI（Besiroglu et al. 2024）通过提取 Chinchilla 论文 Figure 4 的原始实验数据点进行“数据法医”复现后发现，原论文在运行 Approach 3 的 L-BFGS 优化时可能未完全收敛或存在量纲尺度问题。重新规范拟合后得到：

$$
E = 1.8172, \quad A = 482.01, \quad B = 2085.43, \quad \alpha = 0.3478, \quad \beta = 0.3658
$$

此时 $a = \frac{\beta}{\alpha+\beta} \approx 0.513$，$b = \frac{\alpha}{\alpha+\beta} \approx 0.487$，**彻底统一了 Chinchilla 的三种拟合方法**。

### 4.5 超越训练计算最优：面向推理的过训练（Inference-Aware Scaling）

Chinchilla 解决的是**单次预训练算力 $C_{\text{train}} = 6ND$ 最优**问题，但它完全忽略了模型部署后的推理成本。对于需要服务数亿次请求的生产级大语言模型，推理阶段消耗的总算力（单 Token 推理前向约 $2N$ FLOPs，乘以全生命周期服务 Token 总数 $D_{\text{infer}}$）往往远超预训练算力。

Sardana et al. (2024, *Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws*) 指出，应当最小化**训练 + 推理全生命周期总算力** $C_{\text{total}} = 6ND + 2 N D_{\text{infer}}$。预期服务量 $D_{\text{infer}}$ 越大，就越值得在预训练阶段投入更多 upfront 算力去**过训练（Over-training）**一个更小巧的模型，从而在达到同等甚至更低损失的前提下，成倍降低推理时的显存占用、访存带宽压力与单 Token 延迟。

Lecture 9（Slide 54）展示了开源与前沿语言模型 Token-to-Parameter 比例的历史演进，直观体现了产业界向过训练的系统性迁移：

| 模型 | 参数量 $N$ | 训练 Token 比例（Tokens / Param） | 缩放策略定位 |
| :--- | :--- | :--- | :--- |
| **GPT-3 (2020)** | 175B | ~2 tokens/param | 严重欠训练（受 Kaplan 预测影响） |
| **Chinchilla (2022)** | 70B | ~20 tokens/param | 经典训练计算最优（Compute-Optimal） |
| **LLaMA (2023)** | 65B | ~22 tokens/param | 接近 Chinchilla（同系列 7B 为 ~143× 过训练） |
| **Llama 2 (2023)** | 70B | ~29 tokens/param | 轻度过训练（2T tokens） |
| **Mistral 7B (2023)** | 7B | ~110 tokens/param | 面向低延迟推理显著过训练 |
| **Llama 3 70B (2024)** | 70B | ~215 tokens/param | 深度过训练（15T tokens） |
| **Llama 3 8B (2024)** | 8B | **~1,875 tokens/param** | 极致推理导向过训练（15T tokens，近百倍于 Chinchilla 比例） |

此外，IsoFLOP 分析方法具有高度的跨范式普适性：不仅适用于稠密自回归语言模型，也成功扩展至扩散模型（Gulrajani et al. 2023）以及混合专家模型 MoE（Abnar et al. 2025）。

---

## 五、现代前沿大模型缩放实战剖析（Lecture 11）

Chinchilla 发表于 2022 年；到了 2024–2026 年，真正公开了详尽缩放工程配方的现代模型（MiniCPM、DeepSeek、Qwen 2.5/3、LLaMA 3、Hunyuan-Large、MiniMax-01、Kimi K2）是如何解决“拟合开销过大”与“超参随尺度漂移”两大实战难题的？Lecture 11 深入拆解了两大代表性完整配方以及近两年前沿体系的演进。

### 5.1 实战案例一：MiniCPM（清华，2024）—— $\mu$P + WSD 调度

MiniCPM（Hu et al. 2024）是一系列 1B–2.4B 参数的端侧小模型，通过极其严谨的缩放实验使其能力逼近同时期 7B 模型。其缩放配方包含三大关键工程支柱：

1. **利用 $\mu$P 消除学习率尺度漂移**：
   MiniCPM 固定网络纵横比，直接引入 $\mu$P 初始化与缩放系数（`scale_emb = 12`，`scale_depth = 1.4`，`init_std = 0.1`，`lr = 0.01`），仅在小代理模型（最大代理模型与目标模型参数量差距约 $5\times$）上验证超参。实验证实，在 $\mu$P 下，最优学习率在跨越多个参数量级时基本稳定锁定在 `0.01` 附近，无需像标准参数化那样对学习率做脆弱的外推拟合。
2. **经验最优批次大小缩放**：
   在 9M、30M、170M 三个代理模型尺度上，绘制 `(batch_size, data_size, loss)` 热力图并提取每个数据量对应的最优批次脊线，再依照 Kaplan (2020) 的方法绘制 $B_{\text{opt}}$ 与最终验证损失 $L$ 的关系，确认了清晰的幂律趋势：目标损失越低，最优批次大小呈多项式增长。
3. **WSD（Warmup–Stable–Decay）学习率调度破解 $O(n^2)$ 拟合成本**：
   使用传统余弦衰减（Cosine Decay）拟合 Chinchilla 曲线有一个致命痛点——**无法中途复用检查点**。如果你想在 10 个不同的 Token 预算 $D_1, \dots, D_{10}$ 上评估同一个模型，必须从零开始跑 10 次完整训练，使探索 $n$ 个时间节点的算力开销从 $O(n)$ 暴增至 $O(n^2)$。

   MiniCPM 引入三阶段 **WSD 学习率调度器**：
   - **Warmup 阶段**：学习率从 0 线性上升至峰值 $\eta_{\max}$；
   - **Stable 阶段**：学习率长期恒定保持在 $\eta_{\max}$，并定期保存检查点；
   - **Decay 阶段**：在最后约 10% 的训练步数内，将学习率快速退火（如指数或 $1-\sqrt{t}$ 衰减）至最小值。

   训练动力学显示，在 Stable 阶段验证损失下降看似略慢于余弦曲线，但一旦进入短暂的 10% Decay 阶段，损失会迅速“断崖式”下坠并追平甚至反超同等总步数的余弦调度！更重要的是，**拟合缩放定律时只需运行一条主干 Stable 轨迹，在任意步数 $T_k$ 的检查点分叉出一条仅占 10% 算力的短 Decay 分支，即可精确测得该预算下的最终收敛损失**，将实验成本大幅压低。

```python
import math


def wsd_lr_lambda(
    step: int,
    warmup_steps: int,
    stable_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.1,
    decay_style: str = "1-sqrt",
) -> float:
    """
    Warmup-Stable-Decay (WSD) 学习率倍率函数（MiniCPM / 现代大规模预训练标准范式）。
    total_steps = warmup_steps + stable_steps + decay_steps
    其中 decay_steps 通常占总步数的 ~10%。
    """
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    if step < warmup_steps + stable_steps:
        return 1.0
    t = min(1.0, (step - warmup_steps - stable_steps) / max(1, decay_steps))
    if decay_style == "1-sqrt":
        # 1 - sqrt(t) 衰减在 MiniCPM / 后续 WSD 消融中表现极为稳定
        factor = 1.0 - math.sqrt(t)
    elif decay_style == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * t))
    else:
        factor = 1.0 - t  # linear decay
    return min_lr_ratio + (1.0 - min_lr_ratio) * factor
```

依托 WSD，MiniCPM 使用 Chinchilla Approach 1（下包络线）与 Approach 3（联合拟合）测得极高的计算最优数据-参数比（约 192 tokens/param），证明数据质量与调度器效率会显著移动最优分配点。

### 5.2 实战案例二：DeepSeek LLM（2024）—— 经验超参幂律 + 多阶段衰减 + 非嵌入 IsoFLOP

与 MiniCPM 形成鲜明对比，DeepSeek LLM（7B & 67B，Bi et al. 2024）**完全不使用 $\mu$P**，而是在标准参数化下走“纯实证超参拟合 + IsoFLOP”的工程路线：

1. **最优学习率与批次大小的直接算力幂律拟合**：
   在小规模算力预算下对 $(B, \eta)$ 做网格搜索，收集所有验证损失落在局部最优值 **0.25% 容差带内（near-optimal）** 的配置，拟合其与算力 $C$ 的幂律关系（DeepSeek 报告 $\eta_{\text{opt}} \propto C^{-0.125},\; B_{\text{opt}} \propto C^{0.283}$）。Lecture 11 特别指出，相比清晰的批次大小拟合，**DeepSeek 的学习率拟合曲线噪声较大、置信带偏宽**——这一实证现象恰恰反映了标准参数化下外推学习率的内在脆弱性。
2. **多阶段阶梯衰减（Multi-step LR Schedule）**：
   采用类似 WSD 的思路解决检查点复用问题：快速 Warmup 后维持平坦学习率，在总步数 80% 处阶梯衰减至 31.6%，在 90% 处再次衰减至 10%。该策略最终损失与余弦调度持平，且支持沿主干分支低成本扩展不同数据规模的实验。
3. **非嵌入 FLOPs $M$ 的 IsoFLOP 拟合与精准外推**：
   DeepSeek 指出传统 $6N$ 忽略了注意力二次项且受嵌入参数干扰，改用**每 Token 非嵌入计算量 $M = 72 n_{\text{layer}} d_{\text{model}}^2 + 12 n_{\text{layer}} d_{\text{model}} l_{\text{seq}}$** 构建 IsoFLOP 曲线，最终拟合出的缩放定律高精度预测了 7B 与 67B 完整训练的最终验证损失。同时，DeepSeek 对比了不同迭代版本的数据集，首次定量验证了**数据质量越高，计算最优分配中应当倾斜给模型参数量 $N$ 的指数越大**（高质量数据“更经得起大模型消化”）。

### 5.3 2024–2026 前沿缩放配方与低精度缩放全景

除 MiniCPM 与 DeepSeek 外，Lecture 11 还梳理了 2024–2026 年多个旗舰系列的缩放实践，并与**精度缩放定律（Precision Scaling Laws）**共同构成现代预训练决策图谱：

| 模型 / 研究 | 超参迁移策略 | 模型-数据缩放法 | 关键工程亮点 |
| :--- | :--- | :--- | :--- |
| **MiniCPM (2024)** | $\mu$P 固定最优 LR | WSD + Approach 1 & 3 | WSD 将 Chinchilla 扫描成本从 $O(n^2)$ 降至接近 $O(n)$；高数据/参数比。 |
| **DeepSeek LLM (2024)** | 经验拟合 $\eta(C), B(C)$ | 多阶段衰减 + 非嵌入 IsoFLOP | 引入非嵌入每 Token FLOPs $M$；揭示数据质量改变最优 $N/D$ 分配斜率。 |
| **Qwen 2.5 / Qwen 3 (2024–2025)** | 经验拟合 LR / Batch | 内部 IsoFLOP + 过训练 | 针对稠密与 MoE 分别拟合超参缩放曲线（公开细节较少）。 |
| **LLaMA 3 (2024)** | 内部超参调优 | IsoFLOP（计算最优 39:1）+ 强过训练 | **两阶段下游缩放预测**：先用算力幂律预测正确选项的 NLL，再拟合 Sigmoid 预测代码/推理 benchmark 准确率（405B 预测误差极小）。 |
| **Hunyuan-Large (2024)** | 经验配置 | MoE IsoFLOP | 针对 MoE 激活参数开展 IsoFLOP 拟合，得出约 **96:1（数据/激活参数）** 的计算最优比。 |
| **MiniMax-01 (2025)** | 经验配置 | 架构缩放定律 + Approach 1 | 用小规模缩放曲线指导混合 Lightning Attention 与 Softmax Attention 的架构配比。 |
| **Kimi K2 (2025)** | Muon / MuonClip 稳定化 | MoE 稀疏度缩放定律 | 拟合 MoE 稀疏度（总专家数 vs 激活专家数）的独立缩放定律，并在万亿参数规模验证 Muon 优化器。 |
| **精度缩放定律（Kumar et al. 2024）** | 量化感知训练 / PTQ | 有效参数量 $N_{\text{eff}}(N, P)$ | 将比特精度 $P$ 纳入缩放定律：$N_{\text{eff}} = N \cdot (1 - e^{-P/\gamma})$。表明低精度（如 FP4/INT4）等价于压缩有效参数容量；当过训练比例 $D/N$ 极高时，低精度模型会遭遇**“过训练退化”**，损失显著劣于 BF16/FP8（而 FP8 几乎接近无损）。 |

---

## 六、优化器缩放、超参定律与 Muon

### 6.1 StepFun 超参缩放定律研究（Li et al. 2025）

对于不使用 $\mu$P 的团队，一个悬而未决的基础问题是：最优批次大小 $B_{\text{opt}}$ 与最优学习率 $\eta_{\text{opt}}$ 究竟应该建模成**目标损失的函数**（OpenAI $B_{\text{crit}}(L)$）、**总算力的函数**（DeepSeek $B(C), \eta(C)$），还是**显式的 $(N, D)$ 函数**？

StepFun（阶跃星辰）的大规模网格搜索缩放研究给出了三条高度清晰的实证观察：
1. **损失面关于 $(B, \eta)$ 呈良好凸性**：在预训练交叉熵损失上，最优批次与最优学习率的极小值谷底清晰可辨，不存在大量杂乱的局部极小值。
2. **变量解耦规律**：在 Chinchilla 联合缩放路径下，**最优批次大小主要取决于数据集大小 $D$**（几乎不直接依赖 $N$）；而在固定模型大小 $N$ 增大数据量 $D$ 时，余弦调度下观测到最优 LR 随 $D$ 略微上升，但 Lecture 11 特别提醒：**该 LR 随 $D$ 变化的趋势在切换至 WSD 调度器后非常脆弱**（例如 InternLM 缩放研究 Zhou et al. 2026 的对比分析）。
3. **跨架构与跨语料稳健性**：拟合得到的超参缩放趋势在迁移至 MoE 架构及不同预训练数据集时保持了较强的泛化能力。

### 6.2 优化器基准评测与外推的三大陷阱

Lecture 11（Slides 38–41）针对层出不穷的“新型优化器打败 AdamW”论文，总结了三个极易踩坑的系统性陷阱：

- **陷阱一：超参数调优不公（HP Mismatch）**。不同优化器不仅最优学习率/权重衰减区间完全不同，其**超参随尺度的缩放斜率**也不相同。用为 AdamW 精调好的超参去跑新优化器，或只调了学习率未调 $\beta_2 / \epsilon / \text{weight decay}$，得到的对比结论毫无意义。
- **陷阱二：强烈的尺度与 Chinchilla 比例依赖**。一个在 100M 参数、20× tokens/param 下领先的优化器，在 10B 参数或 200× 过训练场景下可能完全丧失优势甚至被反超。任何优化器创新都必须在多个 $(C, D/N)$ 坐标点上检验缩放趋势，而非单点报喜。
- **陷阱三：平滑外推在目标尺度突然崩溃**。即便小规模缩放曲线看起来完美无瑕，直接外推至目标大模型仍可能发散（例如 Delphi 博客记录的 *Cautious Adam + $\sqrt{B}$ 学习率缩放* 在放大后发生梯度爆炸，必须通过改进参数化或优化器裁剪才能稳定）。

### 6.3 Muon 优化器与矩阵正交化更新

在近年来挑战 AdamW 主导地位的新优化器中，**Muon**（Keller Jordan, 2024）凭借极简的数学原理与在大规模预训练（如 Moonlight、Kimi K2）中的实证表现脱颖而出。

Muon 专为神经网络隐藏层的 **2D 矩阵参数**（如注意力 $W_Q, W_K, W_V, W_O$ 与 MLP 权重矩阵；词表 Embedding、LM Head 与 RMSNorm 仍使用 AdamW）设计。其核心思想是：**先计算带动量的梯度矩阵 $B_t = \mu B_{t-1} + G_t$，再将其投影到最近的正交矩阵上**。若 $B_t$ 的奇异值分解为 $B_t = U S V^\top$，Muon 的理想更新方向为极因子（polar factor）：

$$
\operatorname{Ortho}(B_t) = U V^\top
$$

即将所有非零奇异值强制归一化为 $1$，防止更新被少数极大奇异值方向垄断，使参数矩阵在所有特征子空间上均匀高效学习。

在 GPU 上直接计算精确 SVD 开销过大，Muon 采用仅需 5 步纯矩阵乘（BF16 Tensor Core 极其高效）的**五阶 Newton-Schulz 迭代**近似 $U V^\top$：

```python
import torch


@torch.no_grad()
def newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Muon 优化器核心：使用五阶 Newton-Schulz 迭代在 BF16 下高效近似极因子 U V^T。
    输入 G: 2D 动量矩阵，形状 [m, n]。
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)  # 针对 5 步快速收敛优化的多项式系数
    X = G.bfloat16()
    # 保证行 <= 列以减少矩阵乘 FLOPs
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    # 按 Frobenius 范数归一化，确保所有奇异值落入 (0, 1] 收敛域
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


@torch.no_grad()
def muon_step(param: torch.Tensor, grad: torch.Tensor, buf: torch.Tensor,
              lr: float, momentum: float = 0.95, nesterov: bool = True, weight_decay: float = 0.0):
    """单步 Muon 更新（仅用于 2D 隐藏权重矩阵）"""
    buf.mul_(momentum).add_(grad)
    g_eff = grad.add(buf, alpha=momentum) if nesterov else buf
    orth_update = newton_schulz_orthogonalize(g_eff, steps=5)
    # 尺度补偿系数 sqrt(max(1, fan_out / fan_in))，对齐 μP 谱更新条件！
    fan_out, fan_in = param.shape
    scale = (max(1.0, fan_out / fan_in)) ** 0.5
    if weight_decay > 0.0:
        param.mul_(1.0 - lr * weight_decay)
    param.add_(orth_update, alpha=-lr * scale)
```

> **数学联系**：注意到 `muon_step` 中的谱尺度补偿 `sqrt(max(1, fan_out / fan_in))`（或 Moonlight 中的 $\sqrt{\max(n_{\text{out}}, n_{\text{in}})} \times 0.2$ 对齐 Adam RMS 范数）直接将更新矩阵的谱范数锚定在 $\Theta(\sqrt{n_l / n_{l-1}})$，这与下一节 $\mu$P 的谱更新条件 A2 殊途同归！

Muon 首先在 124M 参数的 **NanoGPT Speedrun** 竞赛中大放异彩（仅需 2.7B tokens 即可达到基线 10B tokens 的验证损失，实现 $3.8\times$ Token 效率提升），随后在 Kimi K2 等超大规模 MoE 预训练中进一步验证了其在工业尺度的有效性（配合 QK-Clip 抑制注意力 logits 增长）。

![Andrej Karpathy 对 Keller Jordan 的 NanoGPT Speedrun 基准的评价：在 124M GPT-2 固定验证损失竞赛中，结合 Muon 优化器与架构改进的最新 SOTA 仅用 2.7B tokens 即达成基线 10B tokens 的效果（3.8x Token 效率提升）。](/assets/images/karpathy-nanogpt-speedrun.png)

---

## 七、最大更新参数化（$\mu$P）深入解析

### 7.1 动机与实证稳定性：Cerebras-GPT

在标准参数化（Standard Parameterization, SP）下，不同宽度（width）的模型拥有完全不同的最优学习率，导致每放大一次模型就必须重做昂贵的超参网格搜索。**最大更新参数化（Maximal Update Parameterization, $\mu$P，Yang et al. 2022, *Tensor Programs V*）** 提出了一套随网络宽度 $n_l$ 精确缩放初始化方差与每层学习率的规则，旨在实现**零样本超参迁移（Zero-Shot Hyperparameter Transfer）**：在一个极便宜的窄代理模型（如 $d_{\text{model}} = 256$）上调出最优学习率，直接原封不动地迁移到宽数十倍的百亿/千亿目标模型上。

**Cerebras-GPT（Dey et al. 2023）** 系统训练了 0.11B 至 13B 的全系列 Chinchilla 模型，并对比了 SP 与 $\mu$P：结果证实，$\mu$P 不仅使最优学习率在跨尺度放大时保持高度稳定，而且显著降低了大模型训练的损失方差与发散风险，最终获得了比 SP 更低的测试损失。

### 7.2 "Baby $\mu$P"：基于谱条件的极简推导（Yang et al. 2023）

原始 Tensor Programs V 的证明依赖复杂的无限宽随机张量代数，但 Yang et al. (2023) 的后续论文 *A Spectral Condition for Feature Learning*（Lecture 11 昵称为 "$\mu$P for babies"）给出了仅用基础矩阵范数即可完成的清晰推导。

考虑深度线性网络 $h_l = W_l h_{l-1}$，其中 $h_l \in \mathbb{R}^{n_l}$，$W_l \in \mathbb{R}^{n_l \times n_{l-1}}$，记矩阵谱范数（最大奇异值）为 $\|W_l\|_*$。$\mu$P 建立在两条关于网络宽度 $n_l \to \infty$ 的核心断言之上：

- **条件 A1（初始化前向稳定）**：初始化时每个隐藏神经元激活值的量级为 $\Theta(1)$，等价于向量欧氏范数满足 $\|h_l\|_2 = \Theta(\sqrt{n_l})$。
- **条件 A2（单步特征学习，非惰性）**：执行一步梯度更新后，激活值的变化量同样保持每分量 $\Theta(1)$，即 $\|\Delta h_l\|_2 = \Theta(\sqrt{n_l})$——既不随宽度增大而爆炸，也不像 NTK（神经正切核）惰性机制那样退化为 $o(1)$。

#### 推导条件 A1：初始化标准差 $\sigma_l$

假设权重独立高斯初始化 $W_l \sim \mathcal{N}(0, \sigma_l^2 I_{n_l \times n_{l-1}})$。由随机矩阵集中不等式（Marchenko-Pastur / Gordon 定理），高维随机高斯矩阵的谱范数满足：

$$
\|W_l\|_* = \Theta\left(\sigma_l \left(\sqrt{n_{l-1}} + \sqrt{n_l}\right)\right)
$$

在最坏（对齐）上界估计下，前向传播范数满足 $\|h_l\|_2 \approx \|W_l\|_* \|h_{l-1}\|_2$。由归纳假设 $\|h_{l-1}\|_2 = \Theta(\sqrt{n_{l-1}})$，要保证 $\|h_l\|_2 = \Theta(\sqrt{n_l})$，须令 $\|W_l\|_* = \Theta\left(\sqrt{n_l / n_{l-1}}\right)$，从而解得初始化标准差：

$$
\sigma_l = \sqrt{\frac{n_l}{n_{l-1}}}\left(\sqrt{n_l} + \sqrt{n_{l-1}}\right)^{-1} = \Theta\left(\frac{1}{\sqrt{n_{l-1}}} \min\left(1, \sqrt{\frac{n_l}{n_{l-1}}}\right)\right)
$$

检验特例：
- 隐藏层到隐藏层（$n_l = n_{l-1} = d$）：$\sigma_l = \Theta(1/\sqrt{d})$，与标准 Xavier/Kaiming 初始化一致；
- 输出层 / Unembedding（$n_l = V = O(1),\; n_{l-1} = d$）：$\min(1, \sqrt{1/d}) = 1/\sqrt{d}$，因此 $\sigma_{\text{out}} = \Theta(1/d)$，**显著小于标准参数化的 $1/\sqrt{d}$**（防止 logits 随宽度增大而爆炸）；
- 输入层 / Embedding（$n_{l-1} = d_{\text{in}} = O(1),\; n_l = d$）：$\sigma_{\text{in}} = \Theta(1)$。

#### 推导条件 A2：SGD 与 Adam 的学习率缩放

一步参数更新 $W_l \to W_l + \Delta W_l$ 引起的激活变化为：

$$
\Delta h_l = W_l \Delta h_{l-1} + \Delta W_l h_{l-1} + \Delta W_l \Delta h_{l-1}
$$

假设各项不发生意外抵消：第一项 $\|W_l \Delta h_{l-1}\|_2 = \Theta(\sqrt{n_l})$ 已由归纳假设与条件 A1 保证。对于第二项，在 SGD 下单样本更新为秩一外积 $\Delta W_l = -\eta_l \nabla_{h_l}\ell\, h_{l-1}^\top$，其作用在 $h_{l-1}$ 上恰好沿最大奇异向量方向完全对齐，故 $\|\Delta W_l h_{l-1}\|_2 = \|\Delta W_l\|_* \|h_{l-1}\|_2 = \|\Delta W_l\|_* \Theta(\sqrt{n_{l-1}})$。令其等于 $\Theta(\sqrt{n_l})$，直接导出**谱更新条件**：

$$
\|\Delta W_l\|_* = \Theta\left(\sqrt{\frac{n_l}{n_{l-1}}}\right)
$$

进一步要求单步损失变化量 $\Delta \ell = \Theta(1)$。对秩一 SGD 更新而言，内积与谱范数乘积同阶：

$$
\Delta \ell \approx |\langle \Delta W_l, \nabla_{W_l}\ell \rangle| = \Theta\left(\|\Delta W_l\|_F \|\nabla_{W_l}\ell\|_F\right) = \Theta\left(\|\Delta W_l\|_* \|\nabla_{W_l}\ell\|_*\right)
$$

代入 $\Delta \ell = \Theta(1)$ 与 $\|\Delta W_l\|_* = \Theta(\sqrt{n_l / n_{l-1}})$，解得梯度谱范数 $\|\nabla_{W_l}\ell\|_* = \Theta(\sqrt{n_{l-1}/n_l})$。结合 $\|\Delta W_l\|_* = \eta_l \|\nabla_{W_l}\ell\|_*$，即得 **SGD 学习率缩放法则**：

$$
\eta_l^{\text{SGD}} = \Theta\left(\frac{n_l}{n_{l-1}}\right)
$$

对于 **Adam / AdamW** 优化器，其逐坐标自适应归一化使更新矩阵每个元素的量级统一为 $|\Delta W_{l,ij}| = \Theta(\eta_l)$。由于每步更新与前向激活 $h_{l-1}$ 强相关对齐，矩阵向量乘 $(\Delta W_l h_{l-1})_i = \sum_{j=1}^{n_{l-1}} \Delta W_{l,ij} h_{l-1,j}$ 是 $n_{l-1}$ 个同号 $\Theta(\eta_l)$ 项的相干累加，导致每个输出坐标的变化为 $\Theta(\eta_l n_{l-1})$，即 $\|\Delta W_l h_{l-1}\|_2 = \Theta(\eta_l n_{l-1} \sqrt{n_l})$（等价于对齐更新的谱范数 $\|\Delta W_l\|_* = \Theta(\eta_l \sqrt{n_l n_{l-1}})$）。令其满足条件 A2（$\|\Delta W_l h_{l-1}\|_2 = \Theta(\sqrt{n_l})$），立即解得 **Adam 学习率缩放法则**：

$$
\eta_l^{\text{Adam}} = \Theta\left(\frac{1}{n_{l-1}}\right)
$$

### 7.3 Transformer 各层 $\mu$P vs 标准参数化（SP）完整对照表

记基础代理模型宽度为 $d_{\text{base}}$，目标模型宽度为 $d$，宽度放大倍率 $m = d / d_{\text{base}}$。在 AdamW 优化器下，Transformer 各组件的参数化规则对比如下：

| 模型组件 | 维度 $(n_{\text{out}} \times n_{\text{in}})$ | SP 初始化 $\sigma$ | $\mu$P 初始化 $\sigma$ | SP AdamW LR | $\mu$P AdamW LR | 关键变化说明 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Token Embedding** | $d \times V$ | $\Theta(1)$ | $\Theta(1)$ | $\eta_0$ | $\eta_0$ | 查表等效 fan_in $= 1$，LR 与初始化均不随 $m$ 缩放 |
| **隐藏线性层**（$W_Q, W_K, W_V, W_O, W_{\text{up/gate/down}}$） | $d \times d$（或 $d_{\text{ff}} \times d$） | $\Theta(1/\sqrt{d})$ | $\Theta(1/\sqrt{d})$ | $\eta_0$ | $\eta_0 / m$ | **核心差异**：AdamW LR 随宽度反比缩放 $1/m$ |
| **注意力缩放因子** | $Q K^\top$ 内积 | $1/\sqrt{d_{\text{head}}}$ | **$1/d_{\text{head}}$** | — | — | 因更新后 $Q, K$ 变得相干，需改为 $1/d_{\text{head}}$ 防 logits 爆炸 |
| **LM Head（Unembedding）** | $V \times d$ | $\Theta(1/\sqrt{d})$ | $\Theta(1/d)$（或乘子 $1/m$） | $\eta_0$ | $\eta_0 / m$ | fan_out 固定而 fan_in $= d$，初始化与 LR 均需按 $1/m$ 缩小 |

```python
import torch.nn as nn


def build_mup_param_groups(model: nn.Module, base_lr: float, width_mult: float, weight_decay: float = 0.01):
    """
    为使用 AdamW 的 Transformer 构建 μP 参数分组（width_mult = d_model / d_base）。
    注意：实践中推荐采用 independent weight decay（即保持 lr * wd 恒定或仅对矩阵层谨慎调节 wd）。
    """
    embed_params, matrix_params, norm_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "embed" in name and "lm_head" not in name:
            embed_params.append(p)
        elif p.ndim >= 2:
            # 包括 QKV/O 投影、MLP 权重以及 lm_head（fan_in 均随 width_mult 缩放）
            matrix_params.append(p)
        else:
            # 1D 偏置或 Norm 缩放参数（若保留）
            norm_params.append(p)

    return [
        {"params": embed_params, "lr": base_lr, "weight_decay": 0.0},
        {"params": matrix_params, "lr": base_lr / width_mult, "weight_decay": weight_decay},
        {"params": norm_params, "lr": base_lr, "weight_decay": 0.0},
    ]
```

### 7.4 $\mu$P 的工程鲁棒性与已知失效边界

现代 LLM 架构包含大量超出原始 $\mu$P 理论假设的组件。Lecture 11（Slides 52–57）系统汇报了前沿复现实验对各项现代组件的压力测试结果：

- **$\mu$P 表现出良好鲁棒性的组件**：SwiGLU 与 Squared ReLU 激活函数、不同大小 Batch Size、零初始化输出投影/残差分支（zero-init attention）。在这些改动下，最优学习率跨宽度依然保持稳定。
- **会破坏 $\mu$P 零样本迁移的三大边界条件**：
  1. **可学习 RMSNorm Gain 参数（$\gamma$）**：标准 Transformer 的 RMSNorm 包含可学习向量 $\gamma \in \mathbb{R}^d$，实验发现该参数会破坏严格的跨宽度学习率对齐；好在将其固定为 $1$（移除可学习 gain）对最终模型性能几乎无损。
  2. **基于梯度符号的非常规优化器（如 Lion）**：这类优化器改变了梯度的范数缩放关系，直接套用 Adam 的 $\mu$P 规则会导致最优 LR 偏移，需重新推导对应转移律。
  3. **强解耦权重衰减（Strong Weight Decay，如 $\lambda = 0.1$）**：这是实践中**最显著的 $\mu$P 失效诱因**。在 AdamW 中，权重衰减项 $-\eta_l \lambda W_l$ 随宽度按 $\eta_l \propto 1/m$ 缩小时，若固定 $\lambda$，衰减时间尺度会随宽度拉长 $m$ 倍（反之若保持 $\eta_l \lambda$ 恒定则称为 independent weight decay）。实验表明，强权重衰减会显著偏移大宽度下的最优学习率峰值。

总体而言，尽管 $\mu$P 在强正则与复杂架构下并非绝对“完美无瑕”，但相较于标准参数化在放大尺度时的剧烈波动与脆弱外推，**采用 $\mu$P 初始化与缩放规则在工程上依然显著更稳定、更容易调优**。

---

## 八、IsoFLOP 拟合实战陷阱与 Assignment 3 工程指南

CS336 Spring 2026 的 **Assignment 3（Scaling）** 将第 9 讲与第 11 讲的所有核心方法浓缩为一场真实的算力预算博弈：

1. **Part 1：复现 Chinchilla IsoFLOP 缩放定律（`chinchilla_isoflops`）**
   基于提供的合成训练日志 `data/isoflops_curves.json`，对每个算力预算提取最小损失对应的 $(N_{\text{opt}}(C_i), D_{\text{opt}}(C_i))$，拟合幂律 $N_{\text{opt}} \propto C^a$、$D_{\text{opt}} \propto C^b$，并外推预测 $C = 10^{23}$ 与 $10^{24}$ FLOPs 下的最优模型规模与数据集规模。
2. **Part 2：真实 B200 训练 API 排行榜挑战（`scaling_laws`）**
   目标是在 **48 B200-hours**（单张 B200）的真实算力预算下，于 tokenized DCLM 语料（32K 词表、上下文长度 512、无数据重复、非嵌入参数量估算式 $12 n_{\text{layer}} d_{\text{model}}^2$）上获得最低验证损失，并提前提交预测的最优超参配置与预测最终验证损失。用于探索和拟合缩放定律的硬上限预算为 **12 B200-hours**（主训练预算的 25%）。

结合 Lecture 9/11 与 Assignment 3 的真实 API 约束，实践中进行 IsoFLOP 拟合必须严防以下六大陷阱：

| 实践陷阱 | 失效机理 | 工程规避策略 |
| :--- | :--- | :--- |
| **1. Wall-clock Time 与 FLOPs 失配（MFU 差异）** | 理论 IsoFLOP 固定 $C = 6ND$，但 Assignment 3 固定的是 **48 B200-hours（墙钟时间）**。在单张 B200 上，极小模型受限于访存带宽与 Kernel 启动开销，硬件算力利用率（MFU）远低于中大型模型；相同时间内大模型能完成多得多的有效 FLOPs。 | 先用极短运行（数分钟）标定吞吐模型 $\text{FLOPs/sec}(N, B, \text{arch})$，在 **Iso-Time（等时间）** 剖面上直接寻优，或将时间预算精确映射为与架构相关的实际有效 FLOPs 再外推。 |
| **2. 超参未随尺度调优导致抛物线右翼畸变** | 若在扫描不同 $N$ 时使用固定学习率或固定批次大小，较大的模型容易因学习率过高而震荡/发散，或因批次过小而吞吐暴跌，人为抬高 IsoFLOP 曲线右侧损失，导致拟合出的 $N_{\text{opt}}$ 系统性偏小。 | 在投入大预算跑 IsoFLOP 之前，先在 2–3 个小尺度上做轻量 $(B, \eta)$ 扫描（或验证 $\mu$P 规则），确保每个模型尺度均处于近最优超参区间。 |
| **3. Embedding 参数在小模型中的严重占比偏差** | 当词表 $V = 32{,}000$ 且不共享词表权重时，仅输入+输出嵌入即占 $64{,}000 \cdot d_{\text{model}}$ 参数。对 $d_{\text{model}} = 256$ 的小模型而言，嵌入参数超过 16M，可能占总参数 50% 以上；但对大模型仅占极小比例。 | 严格区分非嵌入参数 $N_{\text{non-emb}} \approx 12 n_{\text{layer}} d_{\text{model}}^2$ 与总参数量，优先在非嵌入参数（或实测硬件耗时）维度进行对齐拟合，防止重蹈 Kaplan 的曲率偏差覆辙。 |
| **4. 采样区间未跨过 U 型谷底（单侧拟合）** | 若某个算力预算下所选的 $N$ 全部偏小（只落在 U 型曲线左侧下降支），二次抛物线拟合极易给出负数曲率或把极小值外推到荒谬的无穷远处。 | 每个预算至少采样 5–7 个按几何级数均匀跨越预估谷底两侧的模型大小，且务必检查左右两端损失均明显高于谷底后再做拟合。 |
| **5. 截断读取未完成余弦退火的中间损失** | Assignment 3 的 API 采用 warmup-cosine 调度并返回 `n_evals` 个中间验证损失。直接取未完成余弦退火的中间点等价于在过高学习率下评估模型，会严重高估损失、扭曲缩放斜率。 | 每次用于 IsoFLOP 拟合的观测点必须是**完整跑完余弦衰减**的最终验证损失（`status.val_losses[-1]`），切忌拿一条长运行曲线的中间点充当短预算实验。 |
| **6. 12 小时探索预算分配失衡** | 过早把预算耗费在单次长达数小时的大实验上，或把所有实验挤在过窄的算力跨度内，会导致外推至 48 小时时置信区间极宽。 | 采用**金字塔式分阶段预算分配**：约 15%–20% 用于吞吐/MFU 标定与 $(B, \eta)$ 超参规律摸底；约 65%–70% 用于 3–4 个按几何级数递增的等时间剖面（例如 5 min、20 min、1 hr、3 hr），跨度覆盖 ~36×；预留 10%–15% 针对外推预测点做近邻验证与微调。 |
