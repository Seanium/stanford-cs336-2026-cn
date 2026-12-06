本讲（*Scaling Laws - Basics*，Tatsunori Hashimoto）回答大语言模型预训练中最昂贵的工程决策问题：当集群算力与预训练语料均已就位时，如何在正式投入数千万美元之前，借助小规模实验精准预测大模型的架构优劣、超参数配置以及参数量与数据量的最优配比。

在 CS336 系统栈中，本讲承接 [Lecture 2 资源核算](../lec02-pytorch-accounting/) 建立的一阶算力公式 $C \approx 6ND$，与 [Lecture 7–8 分布式并行](../lec07-parallelism-collectives/)（对应 [Assignment 2](../asst2-systems/)）和 [Lecture 13–14 数据工程](../lec13-data-sources/)（对应 [Assignment 4](../asst4-data/)）共同构成大模型训练的三大支柱；向下直接驱动 [Assignment 3 缩放定律实战](../asst3-scaling/)、[Lecture 10 推理部署](../lec10-inference/) 的过训练经济学决策，以及 [Lecture 11 高阶缩放与 $\mu\text{P}$](../lec11-scaling-laws-mup/)。

<div class="intuition-box">

<div class="box-label">本讲工程坐标与四大主线（lecture_09.pdf，Slides 1–57）</div>

**开篇情景（Slide 02）**：假设你获得 **$10{,}000$ 张 NVIDIA B200 GPU** 使用一个月（总有效算力约 $C \sim 10^{25}\text{–}10^{26}$ FLOPs），目标是打造一个开源语言模型。当分布式训练框架（A2）与预训练数据集（A4）就绪后，剩下的核心难题是：**究竟该训练哪个规模、哪种架构、配多少数据的模型？**

盲目照搬现有前沿模型（cargo-culting）既无法解释其起源，也难以适配新的硬件或数据预算。本讲通过四条主线建立可预测的定量方法论：

1. **历史渊源与统计起源**：从古典样本复杂度上界、Cortes (1993)、Banko & Brill (2001) 到 Hestness (2017)，用均值估计与非参数高维分箱严格推导出数据幂律斜率的几何根源；
2. **数据工程边界**：剖析分布偏移（混合配比）、有限数据重复衰减、无算力上限下的过拟合崩溃与算力自适应过滤；
3. **模型工程缩放**：利用小模型预测架构（Transformer vs LSTM 及 11 种变体）、优化器（Adam vs SGD）、深宽比、**临界批大小**与 **$\mu\text{P}$ 尺度感知学习率**；
4. **联合算力分配与 IsoFLOPs**：拉格朗日闭式推导 Chinchilla 最优配比，对比三种拟合方法，拆解 **Kaplan (2020) vs Chinchilla (2022)** 巨大分歧的两大底层机制与 Besiroglu (2024) 勘误，最终走向面向推理部署的 **Over-training 过训练范式**。

</div>

```text
  [L02 资源核算] C ≈ 6 N D        [L07–L08 / A2 分布式并行] 集群 MFU 与吞吐
           \                                   /
            v                                 v
    +-----------------------------------------------------------+
    |       L09 Scaling Laws & IsoFLOP（预训练决策引擎）         |
    |  给定算力预算 C（如 10,000 × B200 × 30 天）与语料规模 U_D  |
    |  1. 小模型先导实验：筛选架构、优化器、数据配比与过滤阈值    |
    |  2. 尺度感知超参：临界批大小 B_crit(L) + μP 学习率迁移      |
    |  3. 计算最优前沿：IsoFLOP 抛物线谷底外推 N*(C) 与 D*(C)     |
    |  4. 生命周期权衡：结合预期推理量 D_inf 调整 D/N 过训练倍率  |
    +-----------------------------------------------------------+
            |                                 |
            v                                 v
  [L11 缩放实践与 μP]                   [Asst 3 实战作业]
  宽度缩放与完整调参协议               IsoFLOP 拟合与 48h B200 外推
```

---

## 1. 缩放定律的历史演进与理论谱系

### 1.1 从理论样本复杂度上界到实证幂律曲线

统计学习理论很早就研究过泛化误差随样本量的缩放速率（Slide 06）：
- **有限假设空间 PAC 界**（$k$ 个候选假设，CMU 10-701 `lecture16-VC.pdf`）：
  $$\epsilon(\hat{h}) \le \left(\min_{h \in H} \epsilon(h)\right) + 2\sqrt{\frac{1}{m}\log\frac{2k}{\delta}}$$
  泛化间隙随样本量 $m$ 以 $O(m^{-1/2})$ 衰减。
- **光滑密度非参数估计**（Hall, 1989）：对 $\beta$ 阶光滑密度类 $\mathcal{P}(\beta, L)$，密度估计器 $\hat{p}_n(x_0)$ 的最优极小极大速率为 $\psi_n = n^{-\frac{\beta}{2\beta+1}}$，满足：
  $$\sup_{p \in \mathcal{P}(\beta, L)} \mathbb{E}_p\left[(\hat{p}_n(x_0) - p(x_0))^2\right] \le C\psi_n^2$$

然而上述理论给出的是**最坏情况上界**（upper bounds），无法预测具体模型在真实数据上的实际损失值（realized loss）。过去三十年，实证缩放定律的发展经历了五个关键里程碑（Slides 07–11）：

| 里程碑文献 | 核心实验与数学形式 | 历史突破与工程启示 |
| :--- | :--- | :--- |
| **Cortes, Jackel, Solla, Vapnik & Denker (1993)** | $\mathcal{E}_{\text{test}} = a + b l^{-\alpha}$，$\mathcal{E}_{\text{train}} = a - c l^{-\beta}$（$l \in [2560, 15360]$） | 最早的数据缩放定律论文；通过小训练集同时拟合测试与训练误差幂律，外推共同渐近线 $a$ 并提前淘汰劣质分类器 |
| **Banko & Brill (2001)** | 易混淆词消歧，数据跨 4 个数量级（$0.1\text{M} \to 1000\text{M}$ 词），对比 Memory-Based / Winnow / Perceptron / Naive Bayes | 准确率随 $\log D$ 线性提升；数据量扩增 $1000\times$ 带来的增益远超算法微调差距，提出应重新权衡“算法改进 vs 语料扩建”的投入 |
| **Kolachina et al. (2012)** | 机器翻译 BLEU 曲线（$>1.2\times 10^6$ 句对），以递归最小二乘系统测试 6 种函数族（见下表） | 首次系统验证数据量与下游翻译指标间的幂律函数形式 |
| **Hestness et al. (2017)** | 跨机器翻译、语言建模与语音识别的大规模神经网络实验；NMT 包络 $\varepsilon(m) = 3.87 m^{-0.13}$ | 奠定现代神经缩放定律范式：提出**三段式双对数曲线假说**，并超前预言“涌现”、按算力规划与“速度 = 精度”三大法则 |
| **Kaplan et al. (2020)** | Transformer 语言模型在算力 $C$、数据 $D$、非嵌入参数 $N$ 上跨 6–8 个数量级严格服从幂律（Slide 04 & 13） | 确立“小模型调参外推大模型”的现代工程范式；单包络线 $L = 2.57 C^{-0.048}$ |

Kolachina et al. (2012) 在 Slide 09 中测试的 6 种候选学习曲线函数族如下：

| 函数族记号 | 数学公式 | 渐近形态特征 |
| :--- | :--- | :--- |
| $\text{Exp}_3$ | $y = c - e^{-ax + b}$ | 指数衰减趋近上界 $c$ |
| $\text{Exp}_4$ | $y = c - e^{-ax^\alpha + b}$ | 拉伸指数（Weibull 型）衰减 |
| $\text{ExpP}_3$ | $y = c - e^{(x-b)^\alpha}$ | 移位拉伸指数 |
| $\text{Pow}_3$ | $y = c - a x^{-\alpha}$ | 经典三参数幂律（现代 Scaling Law 原型） |
| $\text{Pow}_4$ | $y = c - (-ax + b)^{-\alpha}$ | 移位四参数幂律 |
| $\text{ILog}_2$ | $y = c - a / \log x$ | 逆对数衰减 |

### 1.2 Hestness et al. (2017) 的三段式曲线与三大前瞻洞见

![Hestness et al. (2017) 神经机器翻译学习曲线与经典三段式双对数假说](/assets/slides/lec09/slide-10.jpg)

Hestness et al. (2017) 在神经机器翻译上观测到，固定容量的单个模型遵循带偏置的幂律：
$$\varepsilon_{208}(m) = 41.2\, m^{-0.36} + 0.39, \qquad \varepsilon_{512}(m) = 21.5\, m^{-0.30} + 0.32$$
而在每个数据规模选取最优模型尺寸形成的下包络线，则退化为无额外容量瓶颈的纯幂律 $\varepsilon(m) = 3.87\, m^{-0.13}$。由此归纳出在双对数坐标系下通用的**三段式类 Logistic 泛化曲线**（Slides 10 & 14）：

1. **小数据区**（Small Data Region）：样本量不足以克服优化鞍点或先验猜测，误差停留在随机/最优猜测平台（Best Guess Error）；
2. **幂律区**（Power-law Region）：一旦跨过阈值，误差在双对数图上呈严格线性衰减 $\log \varepsilon = -\beta \log m + \text{const}$；
3. **不可约误差区**（Irreducible Error Region）：受限于数据分布本身的贝叶斯误差（自然语言条件熵 $H(\text{Text})$ 与标注噪声），曲线最终渐近趋平。

这篇 2017 年的论文在 Slide 11 中提出了三项极为超前的工程洞察：
- **“涌现”的早期识别**（Emergence / Accuracy Cliffs）：若模型初始化不佳或优化器参数化不良，小数据上会出现长时间的平台期与陡峭的“准确率悬崖”，只有数据越过门槛才进入幂律区——因此小规模试点极易误判；
- **按算力反向规划基础设施**（Scaling by Compute）：可预测的误差曲线与模型规模曲线能直接反推出达到目标精度所需的算力预算，用于指导超算集群投资；
- **速度 = 精度**（Speed = Accuracy）：低精度计算（FP8/BF16）、量化或稀疏架构哪怕牺牲局部精度，只要能显著提升训练吞吐、让模型在相同时间内消化更大规模的数据与参数，缩放定律就能把损失的精度成倍补回来。

---

## 2. 数据缩放定律：统计起源与数据工程边界

### 2.1 多维幂律与非标准下游现象

Kaplan et al. (2020) 在 Slide 13 与 Slide 15 中展示了当另外两个瓶颈解除时，语言模型测试交叉熵损失对三大资源的独立幂律：
$$L(C_{\min}) = \left(\frac{C_{\min}}{2.3 \times 10^8}\right)^{-0.050}, \qquad L(D) = \left(\frac{D}{5.4 \times 10^{13}}\right)^{-0.095}, \qquad L(N) = \left(\frac{N}{8.8 \times 10^{13}}\right)^{-0.076}$$
其中 $C_{\min}$ 单位为非嵌入 PetaFLOP/s-days，$D$ 为训练 Token 数，$N$ 为非嵌入参数量。

值得注意的是，可预测的缩放并不仅限于交叉熵损失（Slide 13）：
- **下游离散准确率**：在存在明显阈值效应的任务上（如 Word Unscramble 单词重组与 Persian QA 波斯语问答），准确率关于对数等效算力 $x = \log_{10}(\text{Llama-2-Equiv. FLOPs})$ 呈高精度 Sigmoid 曲线：
  $$y_{\text{unscramble}} = \sigma(2.00\,x - 6.11), \qquad y_{\text{persian-qa}} = \sigma(2.32\,x - 8.43)$$
  测试集均方误差低至 $\text{MSE}_{\text{test}} \sim 10^{-3}$；
- **综合能力指数**：Epoch AI 追踪的 Epoch Capabilities Index（ECI）显示，从 LLaMA-65B、GPT-4 到 Claude 3.5 Sonnet、o1、Gemini 2.5 Pro、GPT-5 与 Grok 4，前沿综合能力同样呈现可连续追踪的缩放趋势。

### 2.2 为什么误差是幂律？为什么神经网络指数如此之小？

误差随数据量单调下降符合直觉，但**为什么它在双对数坐标下恰好是一条直线（无尺度幂律 $n^{-\alpha}$），而且神经网络的斜率远平缓于经典统计学？** Slides 16–20 通过两组数学模型揭开这一谜题。

<div class="formula-card">

<div class="box-label">完整数学推导 · 从经典参数估计 $O(n^{-1})$ 到高维非参数估计 $O(n^{-c/d})$</div>

**模型一：经典参数估计 —— 高斯均值估计（Slide 17）**

设观测样本 $x_1, \dots, x_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$，采用样本均值估计 $\hat{\mu} = \frac{1}{n}\sum_{i=1}^n x_i$。因 $\mathbb{E}[\hat{\mu}] = \mu$ 且各样本独立同分布，其均方误差（MSE）精确等于估计量方差：

$$
\mathbb{E}\left[(\hat{\mu} - \mu)^2\right] = \mathrm{Var}\left(\frac{1}{n}\sum_{i=1}^n x_i\right) = \frac{1}{n^2}\sum_{i=1}^n \mathrm{Var}(x_i) = \frac{n\sigma^2}{n^2} = \frac{\sigma^2}{n}
$$

两边取对数即得斜率为 $-1$ 的严格缩放定律：

$$
\log(\text{Error}) = -\log n + 2\log \sigma
$$

大多数经典有限维参数模型（线性回归、最大似然估计）均具有 $O(n^{-1})$ 的平方误差率（即双对数斜率 $-1$）。但实测神经网络缩放指数远小于 $1$（Slide 18）：
- **语音识别**（Speech）：$\varepsilon(m) \propto m^{-0.30}$
- **机器翻译**（MT）：$\varepsilon(m) \propto m^{-0.13}$
- **语言建模**（LM）：$L(D) \propto D^{-0.095}$

---

**模型二：非参数高维函数逼近 —— 局部网格分箱估计（Slide 19 展开推导）**

神经网络拥有逼近任意连续函数的容量，更接近在 $d$ 维流形上做**非参数局部估计**。设 $x_1, \dots, x_n$ 均匀分布在 $d$ 维单位立方体 $[0, 1]^d$ 内，观测带噪标签 $y_i = f(x_i) + \varepsilon_i$，其中 $\varepsilon_i \sim \mathcal{N}(0, 1)$，且未知函数 $f$ 满足 $L_0$-Lipschitz 平滑条件 $|f(x) - f(x')| \le L_0 \|x - x'\|_2$。

将 $[0, 1]^d$ 均匀切分为边长为 $h$ 的超立方体网格，在每个网格内用落入该格的样本均值估计 $f(x)$：

1. **网格数与单格样本量**：网格总数为 $M = h^{-d}$，平均每个网格落入 $k = \frac{n}{M} = n h^d$ 个样本；
2. **方差项**（Variance）：单格内取平均，随机噪声方差缩小为 $\frac{1}{k} = \frac{1}{n h^d}$；
3. **平方偏置项**（Squared Bias）：同一网格内两点最大距离为 $\sqrt{d}\,h$，函数值波动由 Lipschitz 常数控制，故局部常数近似的平方偏置为 $O(L_0^2 d\, h^2) = O(h^2)$；
4. **总均方误差与最优边长 $h^*$ 平衡**：

$$
\text{Error}(h) \approx \underbrace{\frac{1}{n h^d}}_{\text{方差}} + \underbrace{c_0 h^2}_{\text{平滑度偏置}}
$$

对 $h$ 求导令其为零（等价于令方差与偏置同阶 $n^{-1} h^{-d} \asymp h^2$）：

$$
h^{d+2} \asymp n^{-1} \implies h^* \asymp n^{-\frac{1}{d+2}}
$$

- **Slide 19 的二维示例（$d=2$）**：代入 $d=2$ 恰好得到最优网格边长 $h^* = n^{-\frac{1}{2+2}} = n^{-1/4}$！此时共有 $(n^{1/4})^2 = \sqrt{n}$ 个格子，每格分得 $\sqrt{n}$ 个样本，方差项与偏置项均为 $n^{-1/2}$：
  $$\text{Error}_{2\text{D}} \approx \frac{1}{\sqrt{n}} + O\left((n^{-1/4})^2\right) = O\left(n^{-1/2}\right)$$
- **推广至一般 $d$ 维流形**：代入 $h^* = n^{-\frac{1}{d+2}}$ 得极小极大收敛速率为：
  $$\text{Error}_d \asymp n^{-\frac{2}{d+2}} \quad \Big(\text{大 } d \text{ 渐近或按课堂量级记作 } O(n^{-1/d})\Big)$$

两边取对数即得维度依赖的缩放直线：$y = -\frac{c}{d}\,x + C$。

</div>

**内在维度假说与理论审慎（Bahri et al., 2021，Slide 20）**：上述推导引出了著名的流形内在维度理论——数据幂律指数 $\alpha_D$ 与数据流形的有效内在维度 $d_{\text{int}}$ 成反比（Bahri et al. 在 Teacher-Student、MNIST、FashionMNIST、SVHN、CIFAR-10/100 上绘制了 $4/\alpha_D$ 与估计内在维度的正相关关系）。但讲义明确提醒：**高维真实数据内在维度的现有估计器本身非常粗糙（sketchy）**，因此这一理论仅提供方向性解释，远非严格闭环的定论。

### 2.3 超越纯数据量：数据配比、重复训练与算力自适应过滤

真实预训练不仅关心“有多少 Token”，更关心**数据构成、语料重复与质量清洗**如何改写缩放定律（Slides 21–26）。

#### 1. 分布偏移与数据混合配比（Hashimoto, 2021；Ye et al.；Magnusson et al.）
- **理论规律**（Slide 22）：在固定数据源构成比例 $q$ 时，改变数据配比主要移动幂律直线的**对数截距 $\log C(q)$**，几乎不改变斜率 $\alpha$。对于双源混合，$\log C(q)$ 关于混合比例 $q \in [0, 1]$ 呈明显 U 形曲线（最优值在 $0.45\sim 0.55$ 附近，单一源 $0.0$ 或 $1.0$ 均显著恶化），定量证明了多样化数据混合的价值。
- **工程现实困境**（Slide 23）：
  - Ye et al.（*Data Mixing Laws*）尝试沿训练步数、模型大小与配比三个轴拟合混合缩放曲面；
  - 但 Magnusson et al.（*DataDecide*）的系统评测表明：在极小算力（$<10^{-4}$ 目标算力）下预测哪个数据集在 $1\text{B}$ 模型上更优的准确率接近随机猜测；只有把代理模型放大到 $150\text{M}$ 参数时，对 $25$ 个数据集两两排序的决策准确率才达到约 $80\%$。实践中往往退化为朴素基线——**在预算允许的最大代理模型上直接挑选表现最优的数据集**。

#### 2. 有限语料重复训练衰减律（Muennighoff et al., 2023，Slide 24）

![Muennighoff et al. (2023) 有限数据重复训练收益衰减与 10^22 FLOPs 最优分配对比](/assets/slides/lec09/slide-24.jpg)

当高质量去重语料总量 $U_D$ 有限时，重复训练 $R_D$ 轮（超过首轮的额外重复次数）带来的**有效数据量** $D'$ 满足指数饱和公式：

<div class="formula-card">

<div class="box-label">数据约束缩放定律 · 有效 Token 数 $D'$ 的渐近展开</div>

$$
D' = U_D + U_D R_D^* \left(1 - e^{-\frac{R_D}{R_D^*}}\right)
$$

其中 $U_D$ 为唯一 Token 数，$R_D$ 为重复次数，$R_D^*$ 为特征衰减常数（经验值约 $15$）。考察两个极限区间的泰勒展开：

1. **低重复区**（$R_D \ll R_D^*$）：利用 $1 - e^{-x} = x - \frac{x^2}{2} + O(x^3)$，得
   $$D' \approx U_D\left(1 + R_D - \frac{R_D^2}{2 R_D^*}\right) \approx U_D(1 + R_D) = D_{\text{total}}$$
   每新增一轮重复的边际有效值 $\frac{\partial D'}{\partial R_D} = U_D e^{-R_D/R_D^*} \approx U_D$，因此**重复训练高达约 $4$ 个 epochs 时，效果几乎等同于全新数据**。
2. **高重复区**（$R_D \gg R_D^*$）：指数项 $e^{-R_D/R_D^*} \to 0$，边际增益指数衰减，有效数据量撞上硬天花板 $D'_{\max} = U_D(1 + R_D^*)$。实验表明超过 $4$ epochs 后收益急剧递减，到 **$40$ epochs 时继续重复几乎毫无价值**。

</div>

这一衰减律直接改写算力最优配比：在 Slide 24 右图的 $10^{22}$ FLOPs 案例中，若忽视重复衰减，标准 Chinchilla 会选择 $8.67\text{B}$ 参数 + $178\text{B}$ tokens（$7.1$ epochs，Loss $2.376$）；计入重复衰减后，最优策略反而是**缩小模型至 $6.34\text{B}$ 并拉长训练至 $242\text{B}$ tokens**（$9.7$ epochs），将 Loss 降至 $2.359$（因大模型在有限唯一数据下同样受限于 $D'$ 饱和，缩小 $N$ 腾出的算力用于补足有效数据更划算）。

#### 3. 无限算力警示与算力自适应过滤（Slides 25–26）

| 机制与文献 | 实证观测现象 | 核心工程结论 |
| :--- | :--- | :--- |
| **无限算力过拟合崩溃**（Kim, Kotha, Liang & Hashimoto，Slide 25） | 固定数据集上将 epoch 拉升至 $1 \to 128$ 时，验证 Loss 在超过 $8$ epochs 后从 $3.8$ **反弹恶化至接近 $5.0$**；固定数据仅放大参数（$150\text{M} \to 1.4\text{B}$）在 $600\text{M}$ 后停滞甚至变差 | 盲目外推缩放定律会彻底“失效/崩溃”；必须时刻警惕数据容量硬边界 |
| **缩放定律只是特定配方的上界/下界**（同上，Slide 25 右图） | 跨种子 Token 量 $D \in [209\text{M}, 1.67\text{B}]$：标准配方 $1.30/D^{0.23}+1.89$；正则化渐近线 $1.03/D^{0.23}+1.96$；集成渐近线进一步压低至 $0.88/D^{0.24}+1.90$ | 现有缩放曲线只代表当前训练配方的性能包络，改善正则化、数据与算法总能平行下移整条曲线 |
| **算力自适应数据过滤**（Goyal et al.，Slide 26） | 将 Web 语料按质量分为 E（最高）、D、C、A、B、F 池。小算力下仅用严苛过滤池 E 最优；中等算力下 E+D 反超；大算力下宽松池 E+D+C 胜出 | **数据清洗阈值不能脱离算力预算**（Data curation cannot be compute-agnostic）：小算力重质量猛过滤，大算力必须放宽阈值避免高重复衰减 |

---

## 3. 模型工程缩放：架构、深宽比、临界批大小与 $\mu\text{P}$

本节对应 Slides 28–42，解决核心工程命题：**如何在小规模实验上提前锁定大模型的架构、优化器、形状、批大小与学习率？**

### 3.1 架构、优化器与模型形状的跨尺度可预测性

1. **架构对比：必须看完整缩放轨迹，切忌单点消融**
   - **Transformer vs LSTM**（Kaplan et al., 2020，Slide 30）：在非嵌入参数 $10^5 \sim 10^9$ 区间内，Transformer 不仅截距全面低于 1/2/4 层 LSTM，且在大参数端呈现更陡峭的下降斜率——无需花数千万美元训练 GPT-3 级 LSTM 即可得出定论。
   - **11 种架构的跨尺度分化**（Tay et al., 2022，Slide 31）：对比 ALBERT、DConv、Evolved Transformer、Funnel Transformer、Transformer-GLU、LConv、MLP Mixer、MoS Transformer、Performer、Switch Transformer 与 Universal Transformer 从 Tiny 到 XL 的 FLOPs 曲线发现，不同架构的**斜率并不相同**（例如 Performer、ALBERT 在小尺度表现尚可，放大算力后迅速掉队）。架构选型必须拟合跨尺度曲线而非只看单一尺寸。
2. **优化器选择：Adam vs SGD**（Hestness et al., 2017，Slide 32）
   - 在 10 层循环高速网络（Depth-10 RHN）字符级语言模型上：
     $$\varepsilon_{\text{SGD}}(m) = 5.37\, m^{-0.094}, \qquad \varepsilon_{\text{Adam}}(m) = 5.25\, m^{-0.095}$$
   - 二者斜率几乎完全一致，但 Adam 以更低常数项稳定领先，转化为等效的恒定数据/算力倍增红利。
3. **深度、宽高比与超参数平坦盆地**（Kaplan et al., 2020 Fig. 5，Slides 33–34）
   - **层数阈值**：$1$ 层与 $2$ 层存在巨大表达鸿沟；一旦 $n_{\text{layer}} \ge 2$，在 $10^7$ 参数以下增加层数的额外收益急剧递减，各深度曲线坍缩到同一条包络线上。
   - **三大结构比例的极低敏感度**：
     - 前馈扩张比 $d_{\text{ff}} / d_{\text{model}}$（$50\text{M}$）：在 $[1, 4]$ 内几乎无损失波动，仅在 $>10$ 时显著变差；
     - 宽高比 $d_{\text{model}} / n_{\text{layer}}$（$50\text{M}, 274\text{M}, 1.5\text{B}$）：在高达 **$40$ 倍**变化区间（$10 \sim 400$）内预训练损失差异不超过 $3\%$（例如 6 层 4288 宽的极浅宽模型与 GPT-2 的 48 层 1600 宽模型损失接近）；
     - 注意力头维度 $d_{\text{head}} = d_{\text{model}} / n_{\text{head}}$（$25\text{M}$）：宽区间内波动不到 $1\%$（约 $22\%$ 算力即可抹平 $1\%$ 损失差）。
4. **关键警示：并非所有参数等价 & 下游任务失配**（Slides 35–36 & 41）
   - **嵌入层参数脱离主律**（Slide 35）：若横轴包含 Embedding 参数，0/1/2/6 层曲线四分五裂且在左侧严重弯曲；剔除 Embedding 后，所有 $n_{\text{layer}} \ge 2$ 的模型才坍缩成一条直线。
   - **MoE 稀疏参数价值分化**（Abnar et al., 2025，Slide 36）：在混合专家模型中，总参数 $N$ 与激活参数 $N_a$ 分离。固定算力预算下，将稀疏度 $S$ 从 $0\%$（稠密）提高到 $95\%$ 时，**最优总参数 $N^*$ 显著增大**（约 $1\text{B} \to 10\text{B}$），**最优激活参数 $N_a^*$ 反而缩小**（约 $1\text{B} \to 500\text{M}$），同时最低预训练损失持续下降。
   - **下游任务缩放反例**（Tay et al., 2023，Slide 41）：上游预训练 `Negative Log-Perplexity` 紧密服从总参数量单调增长，但同一批模型在下游 `SuperGLUE Accuracy` 上高度散落——同为约 $4\text{B}$ 参数，较深的 `NL32-XL` 达到近 $80\%$ 准确率，而极浅宽的 `NL6-XXXL` 跌至约 $75.2\%$（甚至低于小得多的深模型）。**工程上切忌把模型做极端浅宽**。

### 3.2 临界批大小（Critical Batch Size）与梯度噪声尺度

增大全局批大小 $B$ 能提升集群数据并行度、减少优化步数 $S$ 从而缩短训练挂钟时间，但也会因批内样本梯度冗余导致总消耗样本数 $E = B \cdot S$ 上升。McCandlish, Kaplan & Amodei (2018) 建立了步数与样本量之间的精确双曲线权衡（Slides 37–39）。

![临界批大小的双曲线权衡方程与精确定义](/assets/slides/lec09/slide-38.jpg)

<div class="formula-card">

<div class="box-label">完整数学推导 · 从双曲线权衡与梯度噪声尺度导出 $S(B)$、$E(B)$ 与算力效率 $C_{\min}(C)$</div>

**1. 梯度噪声尺度（Gradient Noise Scale）的第一性原理来源**

设真实总体梯度为 $G = \mathbb{E}[\nabla \ell(x)]$，单样本随机梯度的协方差矩阵为 $\Sigma = \mathrm{Cov}(\nabla \ell(x))$。对批大小为 $B$ 的独立小批量，平均梯度 $g_B = \frac{1}{B}\sum_{i=1}^B \nabla \ell(x_i)$ 满足 $\mathbb{E}[g_B] = G$，其估计均方误差为：

$$
\mathbb{E}\left[\|g_B - G\|_2^2\right] = \frac{\mathrm{Tr}(\Sigma)}{B}
$$

于是小批量梯度的**噪声-信号功率比**（Noise-to-Signal Ratio）为：

$$
\frac{\mathbb{E}[\|g_B - G\|_2^2]}{\|G\|_2^2} = \frac{\mathrm{Tr}(\Sigma) / \|G\|_2^2}{B} \equiv \frac{\mathcal{B}_{\text{noise}}}{B}, \qquad \mathcal{B}_{\text{noise}} \equiv \frac{\mathrm{Tr}(\Sigma)}{\|G\|_2^2}
$$

- 当 $B \ll \mathcal{B}_{\text{noise}}$ 时，梯度噪声占主导，把 $B$ 翻倍会使噪声方差减半，最优步长可近乎线性加倍（**完美线性缩放区**）；
- 当 $B \gg \mathcal{B}_{\text{noise}}$ 时，小批量梯度已几乎等于精确真实梯度 $G$，继续增大 $B$ 无法再增大步长或减少步数（**无效缩放区**）。

---

**2. 从双曲线方程显式求解 $S(B)$、$E(B)$ 与 $C_{\min}(C)$**

固定目标损失 $L$，扫不同批大小 $B$ 测得所需步数 $S$ 与样本量 $E = B S$，经验曲线满足双曲线权衡方程（Slide 38）：

$$
\left(\frac{S}{S_{\min}} - 1\right)\left(\frac{E}{E_{\min}} - 1\right) = 1
$$

其中 $S_{\min}$ 为 $B \to \infty$ 时的最少步数极限，$E_{\min}$ 为 $B \to 0^+$ 时的最少样本极限。定义**临界批大小** $\mathcal{B}_{\text{crit}} \equiv \frac{E_{\min}}{S_{\min}} \approx \mathcal{B}_{\text{noise}}$。

将 $E = B S$ 与 $E_{\min} = \mathcal{B}_{\text{crit}} S_{\min}$ 代入双曲线方程：

$$
\left(\frac{S}{S_{\min}} - 1\right)\left(\frac{B}{\mathcal{B}_{\text{crit}}}\cdot\frac{S}{S_{\min}} - 1\right) = 1
$$

令无量纲步数 $u = S / S_{\min} > 1$、无量纲批大小 $\rho = B / \mathcal{B}_{\text{crit}} > 0$，展开并整理：

$$
(u - 1)(\rho u - 1) = 1 \implies \rho u^2 - (\rho + 1)u + 1 = 1 \implies u\big(\rho u - (\rho + 1)\big) = 0
$$

因 $u > 0$，唯一正解为 $u = \frac{\rho + 1}{\rho} = 1 + \frac{1}{\rho}$。代回 $S$ 与 $E = BS$ 立即得到精确闭式解：

$$
S(B) = S_{\min}\left(1 + \frac{\mathcal{B}_{\text{crit}}}{B}\right), \qquad E(B) = B \cdot S(B) = E_{\min}\left(1 + \frac{B}{\mathcal{B}_{\text{crit}}}\right)
$$

**3. 帕累托平衡点与有效算力折算**

- 当取 $B = \mathcal{B}_{\text{crit}}$ 时，$S = 2 S_{\min}$ 且 $E = 2 E_{\min}$，同时将挂钟时间与总样本成本控制在理论最优值的 $2\times$ 帕累托折中点；
- 因总算力 $C \propto E(B)$、最小有效算力 $C_{\min} \propto E_{\min}$，两边同除即得 Slide 39 的核心算力折算公式：

$$
C_{\min}(C) \equiv \frac{C}{1 + B / \mathcal{B}_{\text{crit}}(L)}
$$

</div>

![Kaplan et al. (2020) 临界批大小随训练损失 L 的幂律增长关系](/assets/slides/lec09/slide-39.jpg)

Kaplan et al. (2020) 进一步在 WebText2 上发现（Slide 39）：无论模型规模是 $N=3\text{M}$ 还是 $N=85\text{M}$，临界批大小**几乎独立于参数量 $N$**，而是严格随目标损失 $L$ 下降呈陡峭幂律暴涨：
$$\mathcal{B}_{\text{crit}}(L) \approx 2.1 \times 10^8 \text{ tokens} \cdot L^{-4.8}$$
**物理机制与工程推论**：训练初期损失很高、梯度方向明确，$\|G\|^2$ 较大，因此 $\mathcal{B}_{\text{crit}}$ 极小（例如 $L=4.0$ 时仅约 $2.7\times 10^5$ tokens）；随着训练推进、模型趋近损失谷底，真实梯度 $\|G\|^2$ 急剧缩小，信噪比下降导致 $\mathcal{B}_{\text{crit}}$ 飙升（$L=2.0$ 时增至约 $7.5\times 10^6$ tokens）。这直接奠定了现代大模型训练采用 **Batch Size Warmup**（前期小 Batch 保算力效率，后期切大 Batch 吃满千卡并行）的理论基础。

### 3.3 $\mu\text{P}$ 与尺度感知学习率缩放

![标准参数化下最优学习率漂移 vs μP 跨宽度零样本稳定对齐（Yang et al., 2022; Yao et al., 2024）](/assets/slides/lec09/slide-40.jpg)

若沿用标准参数化（Standard Practice）放大模型宽度（如从 $128 \to 8192$），隐藏层激活值与单步更新量随宽度失控放大，导致最优学习率 $\log_2(\text{LR})$ 不断向左漂移（从 $-10$ 滑向 $-16$）且极易发散（Slide 40 左图）。

**最大更新参数化**（$\mu\text{P}$, Yang et al., 2022；Yao et al., 2024）通过缩放初始化方差、学习率与输出乘子，使各层特征更新量在宽度放大 $r$ 倍时保持 $\Theta(1)$ 稳定，从而让所有宽度的最优学习率对齐在同一横坐标处实现**零样本超参迁移**（完整理论推导见 [Lecture 11](../lec11-scaling-laws-mup/)）：

| 参数张量与超参数类别（宽度放大 $r$ 倍：$M \to M' \sim r$） | 基准模型 $M$ | 放大模型 $M'$ | 分类界定说明（Slide 40 Table 2） |
| :--- | :---: | :---: | :--- |
| **AdamW 学习率**（matrix-like 二维隐藏矩阵） | $l$ | $l / r$ | 随宽度 $\to \infty$ 时有 **2 个维度**趋于无穷（如 FFN / Attention 权重） |
| **AdamW 学习率**（others 向量与词嵌入） | $l$ | $l$ | 无穷维数为 **1 或 0**（含 LayerNorm、Bias、Embedding） |
| **初始化方差**（matrix-like） | $\sigma$ | $\sigma / r$ | 保持矩阵乘法前向输出方差为 $\Theta(1)$ |
| **初始化方差**（others） | $\sigma$ | $\sigma$ | 向量与查表类参数不随宽度衰减方差 |
| **输出乘子 Multiplier**（output `lm_head`） | $\tau$ | $\tau / r$ | 将无穷宽特征映射到有限词表维度的解码头，类比 Softmax 温度缩放 |
| **输出乘子 Multiplier**（others） | $\tau$ | $\tau$ | 其余层保持不变 |

综上所述，Slide 42 总结出**基于缩放定律的标准模型工程三步法**：(1) 在小尺度梯度上训练若干小模型；(2) 建立对应候选方案（如不同优化器、架构、深度）的缩放定律；(3) 直接依据缩放定律在目标大算力处的预测结果锁定大模型配置。

---

## 4. 联合模型-数据缩放、Chinchilla 闭式推导与 IsoFLOPs

### 4.1 联合缩放曲面：Rosenfeld (2020) vs Kaplan (2020) vs Chinchilla (2022)

单一维度的缩放律无法回答核心权衡：**固定总算力下，该训练更大的模型，还是喂入更多 Token？** 显然，把海量数据喂给极小模型会迅速撞上容量天花板（Slide 43 右上图：$393.2\text{K}$ 与 $3\text{M}$ 模型在 $10^8\text{–}10^9$ tokens 后完全停止下降，只有 $708\text{M}$ 以上模型才能持续吸收 $10^{10}$ tokens）。

三篇奠基工作给出了不同的模型-数据联合函数形式（Slides 43–44 & 49）：
- **Rosenfeld et al. (2020)**：$\text{Error} = n^{-\alpha} + m^{-\beta} + C$。作者仅在左侧极小网格（$1/8$ 数据比例 $\times$ $1/16$ 模型比例）上拟合指数，即可精准外推大模型大数据区域（WikiText-103 外推残差均值仅 $\mu = 0.5\%$，标准差 $\sigma = 1.689\%$）。
- **Kaplan et al. (2020)**：$\text{Error} = \left[m^{-\alpha} + n^{-1}\right]^\beta$，完整形式为 $L(N, D) = \left[\left(\frac{N_c}{N}\right)^{\alpha_N/\alpha_D} + \frac{D_c}{D}\right]^{\alpha_D}$，两项通过外层幂次耦合。
- **Chinchilla / Hoffmann et al. (2022)**：回到简洁可加形式，将总交叉熵分解为不可约自然语言熵 $E$、模型容量误差 $A N^{-\alpha}$ 与数据有限误差 $B D^{-\beta}$：
  $$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

### 4.2 严格拉格朗日推导：计算最优配比与 IsoFLOP 抛物线曲率

在总训练算力约束 $C \approx 6 N D$ 下，求解最小化预训练损失的非线性规划问题：
$$\min_{N, D > 0} L(N, D) = E + A N^{-\alpha} + B D^{-\beta} \qquad \text{subject to} \qquad 6 N D = C$$

<div class="formula-card">

<div class="box-label">完整数学推导 · 拉格朗日闭式解、最优前沿损失与 IsoFLOP 抛物线局部曲率</div>

**第一步：拉格朗日一阶最优性条件**

构造拉格朗日函数 $\mathcal{L}(N, D, \lambda) = E + A N^{-\alpha} + B D^{-\beta} + \lambda(6ND - C)$，对 $N, D$ 求偏导置零：

$$
\begin{aligned}
\frac{\partial \mathcal{L}}{\partial N} &= -\alpha A N^{-\alpha - 1} + 6\lambda D = 0 \implies \alpha A N^{-\alpha} = 6\lambda N D = \lambda C \\
\frac{\partial \mathcal{L}}{\partial D} &= -\beta B D^{-\beta - 1} + 6\lambda N = 0 \implies \beta B D^{-\beta} = 6\lambda N D = \lambda C
\end{aligned}
$$

消去乘子 $\lambda$，得到**边际收益均衡条件**：

$$
\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta} \equiv \tau
$$

物理含义：在计算最优前沿上，把最后 $1$ FLOP 投向增大参数 $N$ 所带来的损失下降量，必须精确等于投向增加训练数据 $D$ 的损失下降量。

---

**第二步：解出闭式最优规模 $N_{\text{opt}}(C)$、$D_{\text{opt}}(C)$ 与最优损失 $L_{\text{opt}}(C)$**

将约束 $D^* = \frac{C}{6N^*}$ 代入均衡条件：

$$
\alpha A (N^*)^{-\alpha} = \beta B \left(\frac{C}{6N^*}\right)^{-\beta} = \beta B \left(\frac{C}{6}\right)^{-\beta} (N^*)^\beta \implies (N^*)^{\alpha + \beta} = \frac{\alpha A}{\beta B}\left(\frac{C}{6}\right)^{\beta}
$$

两边取 $\frac{1}{\alpha+\beta}$ 次幂，并由 $D^* = \frac{C}{6N^*}$ 反解得：

$$
N_{\text{opt}}(C) = G \left(\frac{C}{6}\right)^a, \qquad D_{\text{opt}}(C) = G^{-1} \left(\frac{C}{6}\right)^b
$$

其中比例常数与幂律指数严格满足：

$$
G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}, \qquad a = \frac{\beta}{\alpha + \beta}, \qquad b = \frac{\alpha}{\alpha + \beta}, \qquad a + b = 1
$$

将 $N_{\text{opt}}, D_{\text{opt}}$ 代回原损失函数，立即得到**最优前沿损失关于总算力的闭合幂律**：

$$
L_{\text{opt}}(C) = E + A G^{-\alpha}\left(\frac{C}{6}\right)^{-\alpha a} + B G^{\beta}\left(\frac{C}{6}\right)^{-\beta b} = E + K \cdot C^{-\frac{\alpha\beta}{\alpha+\beta}}
$$

注意到总算力缩放指数为 $\gamma_C = \frac{\alpha\beta}{\alpha+\beta}$（$\alpha, \beta$ 调和平均的一半）。当 $\alpha \approx \beta \approx 0.34$ 时，$\gamma_C \approx 0.17$（在不含显式 $E$ 截距拟合时约表现为 Kaplan 的 $0.05$ 量级）。

---

**第三步：对数坐标二阶展开 —— 为什么 IsoFLOP 曲线是底部越来越平的抛物线？**

固定算力 $C$，令对数参数坐标 $u = \ln N$（即 $N = e^u,\ D = \frac{C}{6} e^{-u}$），代入损失函数：

$$
L(u) = E + A e^{-\alpha u} + B \left(\frac{C}{6}\right)^{-\beta} e^{\beta u}
$$

在谷底 $u^* = \ln N^*$ 处求二阶导数并代入 $\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta} = \tau$：

$$
\frac{d^2 L}{du^2}\bigg|_{u^*} = \alpha^2 A (N^*)^{-\alpha} + \beta^2 B (D^*)^{-\beta} = (\alpha + \beta)\,\tau > 0
$$

因二阶导数严格为正，在 $x^* = \log_{10} N^*$ 附近作二阶泰勒展开，直接解释了 Chinchilla Method 2 的抛物线拟合公式：

$$
L(x) \approx L^* + \frac{1}{2}(\ln 10)^2 (\alpha + \beta)\,\tau\,(x - x^*)^2
$$

更关键的是，由于 $\tau \propto C^{-\frac{\alpha\beta}{\alpha+\beta}}$ 随算力 $C$ 增大单调减小，**高算力下 IsoFLOP 抛物线底部会越来越平坦**——这也是为什么实际工程中在最优点 $N^*$ 附近偏离 $2\times\sim 3\times$（如过训练）仅带来极小的损失代价，同时也是为什么拟合 IsoFLOP 时必须扫够足够宽的 $N$ 跨度以免谷底被验证噪声淹没。

</div>

**为何 Chinchilla 得到著名的 $20\times$ 经验法则？**
由 $a = \frac{\beta}{\alpha+\beta}$ 与 $b = \frac{\alpha}{\alpha+\beta}$，最优 Token-参数比按算力的缩放率为：
$$\frac{D_{\text{opt}}(C)}{N_{\text{opt}}(C)} = G^{-2}\left(\frac{C}{6}\right)^{b - a} = G^{-2}\left(\frac{C}{6}\right)^{\frac{\alpha - \beta}{\alpha + \beta}}$$
当且仅当模型指数与数据指数近乎对称（$\alpha \approx \beta$，如 Pearce & Song 拟合的 $\alpha=0.35, \beta=0.37$）时，$a \approx b \approx 0.50$，指数 $b - a \approx 0$，最优 Token-参数比退化为与算力规模无关的常数 **$D_{\text{opt}} / N_{\text{opt}} \approx 20$**。

### 4.3 Chinchilla 三大拟合方法对比与 IsoFLOP 几何直观

Hoffmann et al. (2022) 通过三条独立实验路线验证了这一结论（Slides 46–49）：

| 拟合方法（Slide 46） | 实验设计与提取方式 | $N_{\text{opt}} \propto C^a$ 拟合指数 $a$（置信区间） | $D_{\text{opt}} \propto C^b$ 拟合指数 $b$（置信区间） | Gopher 预算（$5.76\times 10^{23}$ FLOPs）外推预测 |
| :--- | :--- | :---: | :---: | :---: |
| **Method 1: Minimum over training curves**（Slide 47） | 训 $70\text{M}\sim 10\text{B}$ 模型，每个配 $4$ 种 cosine 周期；在每个 FLOPs 切片取所有曲线下包络极小值点 | **$0.50$** $(0.488,\ 0.502)$ | **$0.50$** $(0.501,\ 0.512)$ | $N^* = 67\text{B}$，$D^* = 1.5\text{T}$ |
| **Method 2: IsoFLOP profiles**（Slide 48） | 固定一组算力切片（$6\times 10^{18} \sim 3\times 10^{21}$），扫 $N$ 且**每条曲线的 cosine 周期严格对齐终点步数**；拟合各抛物线谷底做 log-log 回归 | **$0.49$** $(0.462,\ 0.534)$ | **$0.51$** $(0.483,\ 0.529)$ | $N^* = 63\text{B}$，$D^* = 1.4\text{T}$ |
| **Method 3: Parametric modelling**（Slide 49） | 在 $(N, D)$ 网格上用 Huber Loss + L-BFGS 联合拟合 $E + A/N^\alpha + B/D^\beta$，绘制 IsoLoss 等高线与有效前沿 | 原论文 **$0.46$** $(0.454,\ 0.455)$；**Besiroglu 修正后 $\approx 0.50$** | 原论文 **$0.54$** $(0.542,\ 0.543)$；**Besiroglu 修正后 $\approx 0.50$** | 原论文误报 $40\text{B}$；**修正后一致 $\approx 65\text{B}\text{–}70\text{B}$** |
| **对比基准：Kaplan et al. (2020)** | 非嵌入口径 + 固定 warmup 与固定长曲线截断 | **$0.73$** | **$0.27$** | 导向 GPT-3 $175\text{B}$ / Gopher $280\text{B}$ |

```text
  左图：IsoFLOP 剖面 (固定算力 C_k = 6 N D)          右图：双对数计算前沿外推 (Log-Log Frontier)
  Loss                                                log(N*)
   ^                                                   ^
   |  \  C1 = 6e18  /   (左侧 N 过小: 容量瓶颈)           |                         * Gopher 280B (Kaplan 偏高)
   |   \____*______/                                   |                     . '
   |      \ C2 = 3e19  /                               |                 . '  Kaplan 斜率 a = 0.73
   |       \____*_____/                                |             . '
   |          \ C3 = 6e20 /                            |         . '     /  Chinchilla 斜率 a = 0.50
   |           \____*____/   (右侧 N 过大: 严重欠训练)   |       *     /   * Chinchilla 70B (D = 1.4T)
   |               \ C4 = 3e21 /                       |     *    /
   |                \____*____/                        |   *   /  <-- 仅由小尺度抛物线谷底 * 线性外推
   +-----------------------------> log(N)              +--------------------------------------> log(C)
          每条谷底 * 满足 αA/N^α = βB/D^β                    10^18    10^20    10^22    5.76e23
```

![Chinchilla Method 2：固定算力预算下的 IsoFLOP 抛物线剖面与双对数外推](/assets/slides/lec09/slide-48.jpg)

**无处不在的 IsoFLOPs（Slide 55）**：因为操作简洁且曲线干净，IsoFLOPs 已广泛推广至稠密自回归语言模型之外：
- **扩散语言模型**（Gulrajani et al., 2023）：对比自回归 LM 与 Diffusion LM 的 IsoFLOP 抛物线与最优前沿，精确量化二者在 NLL 下的等效算力差距；
- **稀疏 MoE 架构**（Abnar et al., 2025）：将二维 IsoFLOP 曲线升级为以“稀疏度 $S$”和“参数规模（$N$ 或 $N_{\text{active}}$）”为底面的三维 IsoFLOP 凹曲面，联合定位最优稀疏度与激活规模。

---

## 5. 深度破案：为什么 Kaplan (2020) 与 Chinchilla (2022) 分歧如此巨大？

Kaplan et al. (2020) 给出 $N_{\text{opt}} \propto C^{0.73},\ D_{\text{opt}} \propto C^{0.27}$，意味着 $D/N \propto C^{-0.46}$ 随算力增大持续萎缩——直接导致 GPT-3（$175\text{B}$ / $300\text{B}$ tokens）、Gopher（$280\text{B}$ / $300\text{B}$ tokens）和 MT-NLG（$530\text{B}$）严重过参数化；而 Chinchilla 在与 Gopher 相同算力下用 **$70\text{B}$ 参数 + $1.4\text{T}$ tokens** 全面胜出（Slides 45 & 50）。

最新研究给出了**两大互补的决定性解释**，外加针对 Chinchilla 方法 3 的数据取证勘误（Slides 51–53）。

### 5.1 解释一：工程细节逐步拆解（Porian, Wortsman et al.，Slide 51）

![Porian & Wortsman et al. 五步可控实验：从 Kaplan 的 a=0.835 逐步收敛至 Chinchilla 的 a=0.497](/assets/slides/lec09/slide-51.jpg)

Porian, Wortsman, Jitsev, Schmidt & Carmon 通过严格受控的五步消融（图 a $\to$ b $\to$ c $\to$ d / e），把 Kaplan 复现结果从 $a = 0.835$ 一路拉回 $a = 0.497$：

| 消融步骤（Slide 51） | 核心变量改动 | 拟合指数 $a$（95% 置信区间） | Chinchilla 算力处预测 $N^*(C_C)$ | 偏差物理成因 |
| :--- | :--- | :---: | :---: | :--- |
| **a. Reproducing Kaplan et al.** | 复现 Kaplan 原始口径与固定超参设定 | $0.835\ (0.82, 0.85)$ | $3\text{T}$ $(3\text{T}, 4\text{T})$ | 三大工程偏差叠加 |
| **b. Counting last layer FLOPs** | 将被剔除的词嵌入与最后一层输出头 FLOPs 补回统计 | $0.706\ (0.69, 0.72)$ | $787\text{B}$ $(630\text{B}, 916\text{B})$ | 小模型词表层占比极高，剔除它严重扭曲小算力端坐标 |
| **c. Correcting warmup** | 按算力尺度缩减极小预算下的过长固定 Warmup | $0.602\ (0.59, 0.62)$ | $292\text{B}$ $(249\text{B}, 355\text{B})$ | 固定长 Warmup 让极小算力/短步数运行几乎全程未充分学习 |
| **d. Cosine decay (no tuning)** | 在 c 基础上仅引入对齐终点的余弦衰减（不调 LR/Batch） | $0.571\ (0.56, 0.59)$ | $183\text{B}$ $(152\text{B}, 240\text{B})$ | 衰减改善了短周期终点 Loss，但未触及根因全部 |
| **e. Optimizer tuning (no decay)** | 在 c 基础上按规模调优 **Batch Size 与 LR**（甚至不做余弦衰减） | **$0.497\ (0.49, 0.50)$** | **$77\text{B}$** $(70\text{B}, 86\text{B})$ | **完美收敛至 Chinchilla**；说明关键在于尺度匹配的 LR/Batch 与 Warmup，而非余弦衰减本身 |

### 5.2 解释二：非嵌入口径在小尺度区间的几何弯曲（Pearce & Song，Slide 52）

![Pearce & Song：从同一套 Chinchilla 损失公式出发，总参数口径得 0.51，非嵌入口径在 Kaplan 区间自动弯出 0.78](/assets/slides/lec09/slide-52.jpg)

Pearce & Song 证明了一个更本质的数学现象：即便**彻底消除所有优化器与 Warmup 瑕疵**，直接拿 Chinchilla 的拟合损失曲面：
$$L(N_T, D) = \frac{482}{N_T^{0.35}} + \frac{2085}{D^{0.37}} + 1.82$$
在 Kaplan 所研究的参数区间（$1\text{k} \sim 1.5\text{B}$）内生成理想训练曲线，仅改变坐标统计口径就会分裂出两个完全不同的斜率：
- **总参数口径**（Chinchilla）：以总参数 $N_T$ 与总算力 $C_T = 6 N_T D$ 提取前沿，全局呈严格直线 **$N_T^* \propto C_T^{0.51}$**；
- **非嵌入口径**（Kaplan）：以非嵌入参数 $N_{\setminus E} = N_T - N_{\text{emb}}$ 与非嵌入算力 $C_{\setminus E} = 6 N_{\setminus E} D$ 提取前沿时，在 $10^5 \sim 10^8$ 局部区间做线性回归会自动得出 **$N_{\setminus E}^* \propto C_{\setminus E}^{0.78}$**（极接近 Kaplan 的 $0.73$），而到了大模型区（$N_{\setminus E} \gg N_{\text{emb}}$）斜率才会重新折回 $0.51$！

<div class="formula-card">

<div class="box-label">数学机理剖析 · 为何剔除嵌入层会把小尺度表观斜率从 $0.51$ 拉高至 $0.78$？</div>

记总参数 $N_T = N_{\setminus E} + N_{\text{emb}}$，令嵌入层占比为 $f = \frac{N_{\text{emb}}}{N_T} \in (0, 1)$，非嵌入占比为 $1 - f = \frac{N_{\setminus E}}{N_T}$。对于词表大小 $V$、隐藏维度 $d_{\text{model}}$ 的 Transformer，主体参数 $N_{\setminus E} \propto n_{\text{layer}} d_{\text{model}}^2$（二次以上增长），而嵌入层参数 $N_{\text{emb}} \propto V d_{\text{model}}$（仅随宽度线性增长），因此随着规模增大，**非嵌入占比 $(1 - f)$ 随 $N_T$ 单调递增**，即弹性系数：

$$
\eta \equiv \frac{d \ln N_{\setminus E}}{d \ln N_T} = 1 + \frac{d \ln(1 - f)}{d \ln N_T} > 1
$$

同时，由于总算力 $C_T = 6 N_T D$、非嵌入算力 $C_{\setminus E} = 6 N_{\setminus E} D = (1-f) C_T$，二者沿总算力最优前沿（$\frac{d\ln N_T}{d\ln C_T} = a_T \approx 0.51$）的对数微分关系为：

$$
d \ln N_{\setminus E} = \eta\, d \ln N_T = \eta\, a_T\, d \ln C_T
$$
$$
d \ln C_{\setminus E} = d \ln C_T + d \ln(1 - f) = d \ln C_T + (\eta - 1)\, d \ln N_T = \big(1 + (\eta - 1) a_T\big)\, d \ln C_T
$$

两式相除即得非嵌入坐标系下的**局部表观缩放指数** $a_{\setminus E}$：

$$
a_{\setminus E} = \frac{d \ln N_{\setminus E}}{d \ln C_{\setminus E}} = \frac{\eta\, a_T}{1 + (\eta - 1) a_T}
$$

- **大尺度极限**（$N_T \to \infty$）：$f \to 0 \implies \eta \to 1$，公式退化为 $a_{\setminus E} = a_T \approx 0.51$；
- **小尺度区间**（Kaplan 区间 $10^5 \sim 10^8$）：嵌入层参数占比显著下降，例如若局部弹性 $\eta \approx 3$，代入 $a_T = 0.51$ 立即得到：
  $$a_{\setminus E} = \frac{3 \times 0.51}{1 + 2 \times 0.51} = \frac{1.53}{2.02} \approx 0.76$$
  严格复现了 Kaplan 的 $0.73$ 与 Pearce & Song 的 $0.78$！

</div>

### 5.3 趣味勘误：Besiroglu et al. (2024) 修复 Chinchilla 方法 3 拟合漏洞（Slide 53）

回到前文表格的悬念：为什么 Chinchilla 原论文中方法 1（$0.50/0.50$）与方法 2（$0.49/0.51$）高度一致，唯独方法 3 跑出了 $a=0.46, b=0.54$（Eq. 10 参数 $E=1.69, A=406.4, B=410.7, \alpha=0.34, \beta=0.28$），预测 Gopher 预算下最优规模仅为 $40\text{B}$ 且预测 $D/N$ 在 $10^{25}$ FLOPs 时攀升至 $>100$？

Besiroglu et al. (2024) 通过对论文 PDF 矢量图进行“数据取证（data forensics）”提取全部原始实验点重新拟合，发现原论文的 L-BFGS 优化代码**未能充分收敛**：
- 原拟合残差明显偏离零点（残差均值偏置达约 $-0.05$）；
- 修正优化器重新收敛后，残差严格以 $0.00$ 为中心对称分布，方法 3 预测的 $D_{\text{opt}}/N_{\text{opt}}$ 曲线也回归到稳定的 **$20$ tokens/param**，与方法 1、方法 2 彻底统一！

<div class="takeaway">

**Assignment 3 与工业界实操避坑清单：如何跑出可靠的 IsoFLOP Scaling Law**

1. **统一总参数与总算力口径**（$N_T, C_T = 6 N_T D$）：拟合计算有效前沿时绝不要剔除词嵌入与 `lm_head`，避免小尺度几何弯曲把斜率从 $0.50$ 拉偏至 $0.75+$；
2. **余弦周期严格对齐单次运行终点**：每个 $(C_k, N_j)$ 组合必须独立跑完以 $T = D_{kj}/B$ 为终点的调度，禁止从超长曲线中途截断检查点；
3. **Warmup 与 LR/Batch 必须尺度感知**：小算力运行不可沿用千步级固定 Warmup（应按总步数的 $1\%\text{–}5\%$ 缩放），并配合 $\mu\text{P}$ 或按尺度调优 LR 与 Batch Size（确保 $B \lesssim \mathcal{B}_{\text{crit}}(L)$）。

</div>

---

## 6. 从“训练最优”走向“推理最优”：过训练经济学与交互实验室

Chinchilla 求解的是**单次预训练算力 $C_{\text{train}} = 6ND$ 约束下的最低 Loss**。然而在真实服务周期中，若模型部署后将累计执行 $D_{\text{inf}}$ 个 Token 的推理生成（每个 Decode Token 约消耗 $2N$ FLOPs，且受限于权重 HBM 访存带宽，解码延迟直接正比于 $N$），全生命周期总算力为（Slide 54）：
$$C_{\text{total}} = C_{\text{train}} + C_{\text{inf}} = 6 N D_{\text{train}} + 2 N D_{\text{inf}} = 2 N (3 D_{\text{train}} + D_{\text{inf}})$$

将这一总算力约束代入拉格朗日优化框架（$\mathcal{L} = E + A N^{-\alpha} + B D_{\text{train}}^{-\beta} + \lambda[2N(3D_{\text{train}} + D_{\text{inf}}) - C_{\text{total}}]$），求偏导消去 $\lambda$ 可得新的均衡条件：
$$\frac{\alpha A N^{-\alpha}}{\beta B D_{\text{train}}^{-\beta}} = \frac{3 D_{\text{train}} + D_{\text{inf}}}{3 D_{\text{train}}} = 1 + \frac{D_{\text{inf}}}{3 D_{\text{train}}}$$
当预期推理总量 $D_{\text{inf}} \gg D_{\text{train}}$ 时，右侧远大于 $1$，迫使左端 $N$ 显著缩小、$D_{\text{train}}$ 大幅增加！同时结合第 4.2 节的抛物线平缓谷底性质，**适当缩小 $N$ 并增加 $D/N$ 仅付出极微小的预训练 Loss 代价，却能成倍降低部署期显存占用与 Decode 延迟**。这解释了 2020–2024 年工业界 $D/N$ 倍率一路跃升的必然趋势（Slide 54）：

| 代表模型 | Token-to-Parameter 比例（$D / N$） | 训练算力策略阶段 |
| :--- | :---: | :--- |
| **GPT-3（175B）** | **$2$ tokens / param** | 严重欠训练（受 Kaplan $C^{0.73}$ 指导） |
| **Chinchilla（70B）** | **$20$ tokens / param** | 严格预训练算力最优基线 |
| **LLaMA-65B** | **$22$ tokens / param** | 贴近 Chinchilla 算力最优 |
| **Llama 2 70B** | **$29$ tokens / param** | 开启适度过训练 |
| **Mistral 7B** | **$110$ tokens / param** | 面向高频小模型部署深度过训练 |
| **Llama 3 70B** | **$215$ tokens / param** | $15\text{T}$ tokens 超深度过训练 |

### 6.1 交互实验室：Chinchilla 最优分配与过训练权衡

下方交互组件内置了 Chinchilla Eq. 10 损失曲面（$L(N, D) = 1.69 + 406.4/N^{0.34} + 410.7/D^{0.28}$）与 $C = 6ND$ 约束。请拖动**总训练算力预算 $\log_{10}(C)$** 与 **Token-to-Param 倍率 $D/N$** 滑块，直观观测最优规模迁移与过训练推理加速：

<div data-widget="cs336-chinchilla"></div>

**动手观察与体制切换提示**：
1. **固定 $C = 10^{23}$ FLOPs，将 $D/N$ 从 `20×` 拖至 `100×` 再到 `200×`**：模型参数量从 `28.87B` 依次压缩至 `12.91B` 与 `9.13B`，Decode 访存速度直接提升 **`2.24×`** 与 **`3.16×`**（严格等于 $\sqrt{r/20}$）。
2. **用交互器亲眼验证 Besiroglu (2024) 勘误（Slide 53）**：保持 $C = 10^{23}$ 或 $10^{25}$ FLOPs，注意看当 $D/N$ 从 `20×` 调高到 `100×` 时，组件中基于 Chinchilla 原论文 Eq. 10（$\alpha=0.34 > \beta=0.28$）计算的预测 Loss 竟然**反而微降约 `0.006–0.007`**（例如 $10^{23}$ 下由 `2.012` 变为 `2.005`）！这正是原论文方法 3 未充分收敛导致 $\alpha > \beta$、使表观最优 $D/N$ 随算力向上漂移的直接数值体现。
3. **固定 $D/N = 20\times$，将算力从 $10^{20}$ 拉至 $10^{26}$ FLOPs**：观察 $N^*$ 从 `0.91B` 跨越 3 个数量级增长至 `912.87B`（与 $\sqrt{C}$ 严格同步），但预测 Loss 从 `2.605` 降至 `1.804` 后降幅明显放缓——逼近不可约自然语言熵底板 $E = 1.69$。

<div class="takeaway">

**本讲全局总结（Slides 56–57）**

- **数据缩放**：$\log D$ 与 $\log \text{Error}$ 跨领域呈稳健线性关系；高维非参数分箱解释了慢幂律斜率的几何根源；分布偏移移动截距，有限数据在 $>4$ epochs 后迅速衰减，数据过滤必须随算力预算自适应调整。
- **模型缩放**：双对数线性延伸至参数量 $N$ 与算力 $C$；借助小模型先导实验与 $\mu\text{P}$ / 临界批大小规律，可在极低成本下完成架构、优化器与超参数选型。
- **算力与生命周期权衡**：在预训练预算约束下遵循 Chinchilla 对称缩放（$N^* \propto C^{0.50},\ D^* \propto C^{0.50}$）；在全生命周期部署约束下，通过过训练主动向右偏离平坦的 IsoFLOP 谷底，用极小 Loss 换取数倍推理吞吐提升。

</div>

---

## 7. 深度推导与工程自测练习

{% details 自测题 1：非对称幂律下的拉格朗日算力分配与 $D^*/N^*$ 漂移方向 %}

**题目**：假设某多模态离散 Token 预训练任务服从参数化损失函数：
$$L(N, D) = 1.50 + \frac{200}{N^{0.40}} + \frac{500}{D^{0.20}}$$
算力约束仍为 $C = 6ND$。
1. 推导计算最优参数量 $N_{\text{opt}}(C)$ 与最优数据量 $D_{\text{opt}}(C)$ 的幂指数 $a$ 和 $b$，以及最优前沿损失 $L_{\text{opt}}(C) - 1.50$ 关于 $C$ 的衰减指数 $\gamma_C$；
2. 当总训练算力 $C$ 扩大 $1000$ 倍时，最优比例 $D_{\text{opt}} / N_{\text{opt}}$ 保持不变、增大还是减小？具体变化多少倍？

**完整解析**：

1. **闭式幂指数**：已知 $\alpha = 0.40,\ \beta = 0.20$，代入第 4.2 节公式：
   $$a = \frac{\beta}{\alpha + \beta} = \frac{0.20}{0.40 + 0.20} = \frac{1}{3}, \qquad b = \frac{\alpha}{\alpha + \beta} = \frac{0.40}{0.40 + 0.20} = \frac{2}{3}$$
   最优前沿超额损失的算力衰减指数为：
   $$\gamma_C = \frac{\alpha\beta}{\alpha + \beta} = \frac{0.40 \times 0.20}{0.60} = \frac{2}{15} \approx 0.133$$
2. **$D_{\text{opt}} / N_{\text{opt}}$ 的漂移规律**：
   $$\frac{D_{\text{opt}}(C)}{N_{\text{opt}}(C)} \propto C^{b - a} = C^{\frac{2}{3} - \frac{1}{3}} = C^{1/3}$$
   当算力 $C$ 扩大 $1000 = 10^3$ 倍时，$N_{\text{opt}}$ 扩大 $1000^{1/3} = 10$ 倍，$D_{\text{opt}}$ 扩大 $1000^{2/3} = 100$ 倍，因此最优比例 $D_{\text{opt}}/N_{\text{opt}}$ **增大为原来的 $10$ 倍**。物理直觉：当 $\alpha > \beta$ 时，数据项衰减更慢、成为主导瓶颈，因此新增算力必须更多倾斜给数据量 $D$ 以维持两边边际收益相等。

{% enddetails %}

{% details 自测题 2：开篇工程实战 —— 10,000 张 B200 训练一个月的算力规划与语料约束 %}

**题目**：回到 Slide 02 的开篇设定：你有 **$10{,}000$ 张 NVIDIA B200 GPU** 可连续训练 **$30$ 天**。已知单张 B200 稠密 BF16 峰值算力为 $2250\text{ TFLOPS}$（$2.25 \times 10^{15}\text{ FLOP/s}$），大规模集群有效算力利用率 $\mathrm{MFU} = 40\%$。
1. 计算 $30$ 天可投入的总有效训练算力 $C$（单位：FLOPs）；
2. 若按 Chinchilla 最优比例（$D = 20N$）配置，求 $N^*$ 与 $D^*$；
3. 若面向开源高频推理采用 $D'/N' = 200$ 的过训练比例，在相同算力 $C$ 下求新的 $N'$ 与 $D'$；并结合 Muennighoff et al. (2023) 的数据重复定律，分析当全网高质量唯一语料仅剩 $U_D = 15\text{T}$ tokens 时该方案是否合理。

**完整解析**：

1. **总有效算力预算 $C$**：
   - 训练总秒数：$T = 30 \times 86{,}400 = 2.592 \times 10^6\text{ s}$
   - 集群有效吞吐：$P_{\text{eff}} = 10{,}000 \times 2.25 \times 10^{15} \times 0.40 = 9.0 \times 10^{18}\text{ FLOP/s}$
   - 总算力：$C = P_{\text{eff}} \cdot T = 9.0 \times 10^{18} \times 2.592 \times 10^6 \approx 2.33 \times 10^{25}\text{ FLOPs}$
2. **Chinchilla 预训练最优配置**（$D = 20N \implies C = 120 N^2$）：
   $$N^* = \sqrt{\frac{2.33 \times 10^{25}}{120}} \approx 4.41 \times 10^{11} = 441\text{B 参数}, \qquad D^* = 20 N^* \approx 8.82\text{T tokens}$$
3. **$200\times$ 推理过训练配置与数据重复审计**（$D' = 200 N' \implies C = 1200 (N')^2$）：
   $$N' = \sqrt{\frac{2.33 \times 10^{25}}{1200}} \approx 1.39 \times 10^{11} = 139\text{B 参数}, \qquad D' = 200 N' \approx 27.9\text{T tokens}$$
   - **重复轮数检验**：在 $U_D = 15\text{T}$ 唯一语料上训练 $27.9\text{T}$ tokens 仅相当于 $1.86$ 个 epochs（$R_D = 0.86 \ll R_D^* \approx 15$）。代入 Muennighoff 公式：
     $$D'_{\text{eff}} = 15\text{T} \left[1 + 15\left(1 - e^{-0.86/15}\right)\right] \approx 27.54\text{T tokens}$$
     折损不到 $1.3\%$，完全落在“$\le 4$ epochs 几乎等同新数据”的安全区间内！因此该 $139\text{B} / 27.9\text{T}$ 过训练方案在算力与数据两端均完全可行；若唯一语料只有 $5\text{T}$ tokens（需要 $5.6$ epochs），则需根据 Goyal et al. 放宽过滤阈值扩充语料池或引入合成数据。

{% enddetails %}

{% details 自测题 3：故障诊断 —— Kaplan 偏斜率复现事故与前期大 Batch 算力塌缩 %}

**题目**：某团队在复现语言模型 Scaling Laws 时遇到两起事故，请给出定量成因与修复方案：
1. 在 $10^{17}\text{–}10^{19}$ FLOPs 范围内跑了一系列实验，统一采用固定 $2000$ 步 Warmup 与固定 $100\text{K}$ 步余弦衰减（跑满算力即截断），且只统计非嵌入参数量 $N_{\setminus E}$。最终拟合出 $N_{\setminus E}^* \propto C_{\setminus E}^{0.77}$，大幅偏离 Chinchilla 的 $0.50$；
2. 在 $1\text{B}$ 模型上把全局批大小从 $0.5\text{M}$ tokens 扩至 $4\text{M}$ tokens（$8\times$ 并行），发现在训练初期 $L \approx 3.5$ 阶段几乎没有获得收敛加速；而到了训练后期 $L \approx 2.0$ 阶段，$4\text{M}$ tokens 却带来显著加速。

**完整解析**：

1. **事故 1 成因与修复**：
   - **成因**：同时触发了第 5 节剖析的全部三大陷阱——(i) 非嵌入口径在小尺度区间产生局部弹性 $\eta > 1$，把几何斜率从 $0.50$ 拉高至 $0.75+$；(ii) 固定 $2000$ 步 Warmup 在小算力短步数运行中占比过高，模型未及充分学习即结束；(iii) 在 $100\text{K}$ 步余弦调度中途截断，导致短 $D$ 试验在学习率尚未衰减的高噪声态终止。
   - **修复**：改用总参数与总算力口径（$N_T, C_T = 6N_T D$）；在 IsoFLOP 中为每个 $(C_k, N_j)$ 独立设置终点对齐总步数 $D_{kj}/B$ 的衰减周期，按总步数比例（$1\%\text{–}5\%$）缩放 Warmup，并配合 $\mu\text{P}$ 与尺度感知的批大小。
2. **事故 2 定量成因与修复**：
   - **成因**：代入 Kaplan 临界批大小幂律 $\mathcal{B}_{\text{crit}}(L) \approx 2.1 \times 10^8 \cdot L^{-4.8}$：
     - 前期 $L = 3.5$：$\mathcal{B}_{\text{crit}}(3.5) \approx 2.1\times 10^8 \times 3.5^{-4.8} \approx 5.1 \times 10^5$ tokens（约 $0.5\text{M}$）。此时使用 $B = 4\text{M} \approx 7.8\,\mathcal{B}_{\text{crit}}$，算力效率跌至 $\frac{C_{\min}}{C} = \frac{1}{1 + 7.8} \approx 11.3\%$，近九成新增算力被梯度冗余浪费；
     - 后期 $L = 2.0$：$\mathcal{B}_{\text{crit}}(2.0) \approx 2.1\times 10^8 \times 2.0^{-4.8} \approx 7.5 \times 10^6$ tokens（约 $7.5\text{M}$）。此时 $B = 4\text{M} < \mathcal{B}_{\text{crit}}$，算力效率回升至 $\frac{1}{1 + 4/7.5} \approx 65\%$，重新进入高效并行区。
   - **修复**：实施 **Batch Size Warmup**，训练前期以约 $0.5\text{M}$ tokens 起步，随损失下降分阶段平滑递增至 $4\text{M}$ tokens。

{% enddetails %}

{% details 自测题 4：验证 Pearce & Song 的小尺度非嵌入斜率畸变 %}

**题目**：设一个词表大小 $V = 50{,}000$、绑定输入输出嵌入层的 Transformer 满足非嵌入参数 $N_{\setminus E} = 12\,n_{\text{layer}}\,d_{\text{model}}^2$，固定纵横比 $d_{\text{model}} / n_{\text{layer}} = 64$（即 $n_{\text{layer}} = d_{\text{model}}/64$），嵌入层参数 $N_{\text{emb}} = V d_{\text{model}}$。假设总参数有效前沿精确满足 $N_T^* \propto C_T^{0.50}$。
1. 推导局部弹性系数 $\eta = \frac{d \ln N_{\setminus E}}{d \ln N_T}$ 关于嵌入层占比 $f = \frac{N_{\text{emb}}}{N_T}$ 的闭式表达式；
2. 计算当 $d_{\text{model}} = 512$（$n_{\text{layer}} = 8$）时的嵌入占比 $f$、弹性系数 $\eta$，以及在该尺度附近用非嵌入口径拟合得到的表观缩放指数 $a_{\setminus E}$。

**完整解析**：

1. **推导 $\eta(f)$**：
   由 $N_{\setminus E} = 12 (d_{\text{model}}/64) d_{\text{model}}^2 = \frac{3}{16} d_{\text{model}}^3 \propto d_{\text{model}}^3$，而 $N_{\text{emb}} = V d_{\text{model}} \propto d_{\text{model}}^1$，对 $\ln d_{\text{model}}$ 求导得：
   $$\frac{d \ln N_{\setminus E}}{d \ln d_{\text{model}}} = 3, \qquad \frac{d \ln N_{\text{emb}}}{d \ln d_{\text{model}}} = 1$$
   由 $N_T = N_{\setminus E} + N_{\text{emb}}$，利用加权弹性公式：
   $$\frac{d \ln N_T}{d \ln d_{\text{model}}} = \frac{N_{\setminus E}}{N_T}\cdot 3 + \frac{N_{\text{emb}}}{N_T}\cdot 1 = 3(1 - f) + f = 3 - 2f$$
   两式相除即得：
   $$\eta = \frac{d \ln N_{\setminus E}}{d \ln N_T} = \frac{3}{3 - 2f}$$
2. **代入 $d_{\text{model}} = 512$ 计算**：
   - $N_{\setminus E} = 12 \times 8 \times 512^2 \approx 2.517 \times 10^7$（$25.2\text{M}$）
   - $N_{\text{emb}} = 50{,}000 \times 512 = 2.560 \times 10^7$（$25.6\text{M}$）
   - 嵌入层占比 $f = \frac{25.6}{25.2 + 25.6} \approx 0.504$
   - 局部弹性 $\eta = \frac{3}{3 - 2 \times 0.504} \approx 1.506$
   - 代入第 5.2 节表观斜率公式（$a_T = 0.50$）：
     $$a_{\setminus E} = \frac{\eta\,a_T}{1 + (\eta - 1)a_T} = \frac{1.506 \times 0.50}{1 + 0.506 \times 0.50} = \frac{0.753}{1.253} \approx 0.601$$
   若进一步考察 Kaplan 实验包含的更小模型（如 $d_{\text{model}} = 256, n_{\text{layer}} = 4$，此时 $N_{\setminus E} \approx 3.15\text{M},\ N_{\text{emb}} \approx 12.8\text{M},\ f \approx 0.803$），则 $\eta \approx 2.15$，表观斜率立刻跃升至 $a_{\setminus E} \approx \mathbf{0.683}$；若不绑定输入输出词表（$N_{\text{emb}} = 2Vd_{\text{model}}$），斜率更直接突破 **$0.75$**！

{% enddetails %}
