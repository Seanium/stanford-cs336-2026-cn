本讲延续 Lecture 9 的缩放定律（Scaling Laws）基础，深入剖析现代大语言模型预训练中的**工程实践配方与尺度敏感性细节**。我们将逐一拆解 MiniCPM、DeepSeek、Qwen、Kimi K2、Hunyuan-Large、LLaMA 3 与 MiniMax-01 等代表性模型的真实缩放流程，探讨 Step Law 超参数缩放律与优化器（AdamW、Muon、SOAP、Lion）的尺度依赖性，并从第一性原理推导 **$\mu$P（Maximal Update Parametrization，最大更新参数化）** 的宽度缩放法则及其实践边界。

## 一、课程动机与工业界缩放实战全景（Slides 01–05）

### Slide 01：课程封面 — Scaling 工程案例与实践细节

![Slide 01：Lecture 11 封面 — Scaling 工程案例研究与实践细节](/assets/slides/lec11/slide-01.jpg)

本讲为 Stanford CS336 第 11 讲：**缩放定律：案例研究与实践细节（Scaling — Case Study and Details）**。在 Lecture 9 中我们建立了幂律拟合、Kaplan vs. Chinchilla 对比以及 IsoFLOP 的基本框架；本讲转向真实的工业级大语言模型训练现场，检验这些理论规律在实践中的落地方式与局限性。

### Slide 02：今日核心动机 — 语言模型缩放与超参调优的最佳实践

![Slide 02：今日核心动机 — 语言模型缩放与超参调优的最佳实践](/assets/slides/lec11/slide-02.jpg)

今日核心问题：**大语言模型缩放（Scaling）与超参数调优的最佳实践是什么？** 围绕这一主题，本讲重点回答三个工程问题：

- **Chinchilla 缩放方法在现实中真的有效吗？**（从 2022 年之后的前沿模型报告中验证 IsoFLOP 与联合拟合的预测精度。）
- **在训练和拟合这些缩放定律时，能否节省算力开销？**（例如避免为每个数据量断点都从头跑完整条 Cosine 退火周期，降低 $O(n^2)$ 级别的试错成本。）
- **我们是否应该刻意选择特定的模型架构或参数化方式，使模型能够“平滑地缩放”？**（例如通过 $\mu$P 实现跨尺度的超参数稳定性。）

### Slide 03：实践中的缩放定律演进（2022–2026）

![Slide 03：2022 年 Chinchilla 之后的前沿大模型缩放技术报告谱系](/assets/slides/lec11/slide-03.jpg)

此前课堂上详细讨论过的最新缩放案例还停留在 2022 年的 DeepMind Chinchilla 论文（*Training Compute-Optimal Large Language Models*）。而近年来（2024–2026）陆续出现了大量披露缩放细节的技术报告：

- **2024 年**：
  - **DeepSeek LLM**（*Scaling Open-Source Language Models with Longtermism*）
  - **MiniCPM**（清华团队，*Unveiling the Potential of Small Language Models with Scalable Training Strategies*）
  - **Llama 3**（Meta，*The Llama 3 Herd of Models*）
  - **Hunyuan-Large**（腾讯混元，*An Open-Source MoE Model with 52 Billion Activated Parameters by Tencent*）
- **2025 年**：
  - **MiniMax-01**（*Scaling Foundation Models with Lightning Attention*）
- **2026 年**：
  - **Kimi K2**（*Kimi K2: Open Agentic Intelligence*）

### Slide 04：初始化、优化器与超参数的尺度敏感性

![Slide 04：初始化、优化器及学习率/批大小超参数对模型尺度的敏感性](/assets/slides/lec11/slide-04.jpg)

在把模型从小尺度放大到大尺度的过程中，**参数初始化、优化器选择以及各类超参数（尤其是学习率 LR 与批大小 Batch Size）都具有显著的尺度敏感性（Scale Sensitive）**：

- 上方两张图展示了在固定不同参数量 $N$（从 $59\text{M}$ 到 $1\text{B}$）并改变数据量 $D$ 时，最优学习率随 $N$ 增大而下降、随 $D$ 增大而上升，而最优批大小则高度依赖数据量 $D$ 呈幂律增长。
- 下方三张图对比了 `AdamW`、`NAdamW`、`Muon`、`SOAP` 在 $300\text{M}$ 和 $1.2\text{B}$ 模型上随 Chinchilla 倍率（$1\times \sim 16\times$）变化的损失曲线，以及相对于 `AdamW` 的加速比（$D_{\text{AdamW}}$ vs. $D_{\text{Optimizer}}$）。优化器的相对收益同样会随着模型规模和训练倍率发生漂移。

### Slide 05：公开缩放配方深度剖析路线图

![Slide 05：两大公开详细缩放配方案例 — MiniCPM 与 DeepSeek](/assets/slides/lec11/slide-05.jpg)

接下来我们将详细拆解两个公开了完整缩放工程细节的代表性工作：

1. **MiniCPM**（*MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*）：以 $\mu$P + WSD 学习率调度 + Chinchilla Method 1/3 为核心。
2. **DeepSeek**（*DeepSeek LLM: Scaling Open-Source Language Models with Longtermism*）：不使用 $\mu$P，直接经验拟合批大小/学习率缩放律 + Multi-step（WSD 变体）调度 + Chinchilla Method 2（IsoFLOP）。

---

## 二、案例研究 1：MiniCPM 缩放配方（Slides 06–18）

### Slide 06：MiniCPM 概览 — 面向小语言模型的可扩展训练策略

![Slide 06：MiniCPM 论文封面与核心定位](/assets/slides/lec11/slide-06.jpg)

**MiniCPM（2024）** 是清华大学自然语言处理实验室与面壁智能（ModelBest）发布的高性能小参数语言模型系列。它的核心工程特色在于：开展了极其细致、充分的缩放规律实验，并系统性地引入 **$\mu$P（Maximal Update Parametrization）** 来稳定并简化跨尺度缩放。尽管按 2024 年前沿标准它并非绝对意义上的 SOTA 大模型，但它在缩放方法论上提供了大量极具启发性的工程经验。

### Slide 07：MiniCPM 基准评测表现

![Slide 07：MiniCPM-1.2B 与 2.4B 在主流基准上的评测对比表](/assets/slides/lec11/slide-07.jpg)

MiniCPM 的 1B–2.5B 参数级别模型在当年超越了绝大多数 2B 级别开源模型，并在多项基准上追平甚至超越了当时的主流 7B 模型：

| 模型 | C-Eval | CMMLU | MMLU | HumanEval | MBPP | GSM8K | MATH |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Llama2-7B | 32.42 | 31.11 | 44.32 | 12.20 | 27.17 | 13.57 | 1.80 |
| Qwen-7B | 58.96 | 60.35 | 57.65 | 17.07 | 42.15 | 41.24 | 5.34 |
| Mistral-7B | 46.12 | 42.96 | 62.69 | 27.44 | 45.20 | 33.13 | 5.00 |
| Gemma-7B | 42.57 | 44.20 | 60.83 | 38.41 | 50.12 | 47.31 | 6.18 |
| Phi-2 (2B) | 23.37 | 24.18 | 52.66 | 47.56 | **55.04** | **57.16** | 3.50 |
| **MiniCPM-1.2B** | 49.14 | 46.81 | 49.63 | 44.51 | 32.75 | 31.77 | **10.60** |
| **MiniCPM-2.4B** | 51.13 | **51.07** | **53.46** | **50.00** | 47.31 | 53.83 | 10.24 |

### Slide 08：技术 1 — 用 $\mu$P（张量程序技术）稳定跨尺度缩放

![Slide 08：MiniCPM 中应用 $\mu$P 与深度缩放的具体操作表（Table 7）](/assets/slides/lec11/slide-08.jpg)

MiniCPM 在小模型上搜索出最优基线超参：`scale_emb = 12`、`scale_depth = 1.4`、`init_std = 0.1`、`lr = 0.01`，随后按论文 Table 7 的张量程序（Tensor Program）规则随模型宽度 $d_m$ 与层数 $\text{num\_layers}$ 进行确定性缩放：

| 缩放操作名称 | 具体数学操作 |
| :--- | :--- |
| **Embedding Output Scaling（词嵌入输出缩放）** | 将 Embedding 层输出乘以常数 `scale_emb`（此处为 12） |
| **Residual Connection Scaling（残差连接缩放）** | 将每一层残差支路的增量乘以 $\text{scale\_depth} / \sqrt{\text{num\_layers}}$（此处 $\text{scale\_depth}=1.4$） |
| **Initialization of Tensors（张量初始化）** | 将每个二维矩阵参数（线性层权重）的初始化标准差设为 $\text{init\_std} / \sqrt{d_m / d_{\text{base}}}$；其余一维/非矩阵参数初始化标准差设为 `0.1` |
| **Learning Rate Scaling of Tensors（张量学习率缩放）** | 将每个二维矩阵参数的学习率调整为全局基础学习率的 $1 / (d_m / d_{\text{base}})$ 倍；其余参数保持基础学习率不变 |
| **LM Head Scaling（输出头缩放）** | 将输出 logits 缩放为原始值的 $1 / (d_m / d_{\text{base}})$ 倍 |

### Slide 09：MiniCPM 模型尺寸梯度与缩放策略

![Slide 09：MiniCPM 固定纵横比的缩放模型配置表（9M 至 0.5B）](/assets/slides/lec11/slide-09.jpg)

MiniCPM 的总体缩放策略是：**使用 $\mu$P 进行初始化与超参参数化，固定模型纵横比（Aspect Ratio），等比例放大整体模型规模**。以下为实验阶段覆盖的模型系列（注意最大实验模型 `0.5B` 与最终训练的 `2.4B` 目标模型之间仅相差约 $5\times$）：

| 模型名称 | 非嵌入/总规模 $N$ (B) | 隐藏维度 $d_m$ | FFN 维度 $d_{ff}$ | 头维度 $d_h$ | 注意力头数 $n_h$ | 层数 $L$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 9M | 0.009 | 320 | 800 | 64 | 5 | 8 |
| 30M | 0.036 | 512 | 1280 | 64 | 8 | 12 |
| 70M | 0.066 | 640 | 1600 | 64 | 10 | 14 |
| 0.1B | 0.109 | 768 | 1920 | 64 | 12 | 16 |
| 0.17B | 0.166 | 896 | 2240 | 64 | 14 | 18 |
| 0.2B | 0.241 | 1024 | 2560 | 64 | 16 | 20 |
| 0.5B | 0.499 | 1344 | 3360 | 64 | 21 | 24 |

所有最优批大小（Batch Size）、学习率（LR）与数据-模型比例（Token-to-size Ratio）均通过这一系列小模型上的缩放分析直接拟合得出。

### Slide 10：最优学习率在 $\mu$P 下是否保持稳定？

![Slide 10：MiniCPM 在应用 Tensor Program ($\mu$P) 后不同参数量下的 LR vs Loss 曲线](/assets/slides/lec11/slide-10.jpg)

按照 $\mu$P 理论，基础最优学习率应当在不同模型宽度/规模间保持（近似）恒定。在 MiniCPM 的实测（Figure 3）中，从 `0.04B`、`0.1B`、`0.3B`、`0.5B` 一直到 `2.1B`，在应用 $\mu$P 张量程序规则后，各尺度下损失最低点对应的基础学习率均稳定在 $\text{LR} \approx 10^{-2}$ 附近，学习率偏移极小，验证了 $\mu$P 在真实预训练中的可迁移性。

### Slide 11：最优批大小（Optimal Batch Size）实验扫描

![Slide 11：MiniCPM 在 9M、30M、170M 三个尺度上扫描数据量与批大小的损失等值图](/assets/slides/lec11/slide-11.jpg)

MiniCPM 在 `9M`、`30M` 和 `170M` 三个模型规模上，系统绘制了“已处理 Token 数（纵轴 $y$）- 批大小（横轴 $x$）- 验证集损失（颜色）”的二维扫描图：

- 图中的**每一列垂直散点**代表固定某一批大小的一条完整训练曲线（训练越久，纵轴 Tokens Processed 越高）。
- 图中的**红色折线**标出了每一个给定纵轴数据量 $y$ 处取得最小损失的批大小位置——即对应“特定模型规模 / 数据量组合”下的**最优批大小（Optimal Batch Size）**。

### Slide 12：最优批大小与最终损失的幂律拟合

![Slide 12：MiniCPM 参照 Kaplan (2020) 拟合最优批大小与最终损失的对数线性关系](/assets/slides/lec11/slide-12.jpg)

沿用 Kaplan et al. (2020) 的临界批大小（Critical Batch Size）分析思路，MiniCPM 绘制了最优批大小（Batch Size）随模型最终损失 $L$ 变化的双对数曲线，得到了非常干净的线性趋势（表明随着损失降低，批大小应呈多项式/幂律增长）：

$$\log(\text{BS}) = -6.24 \cdot \log(L) + 20.91$$

即当目标损失 $L$ 越低时，允许并应当使用越大的全局 Batch Size（例如在 $\mu$P 与对应步数预算下可达约 $2\times 10^{18} \cdot L^{-6.24}$ 量级）。

### Slide 13：余下的核心难题 — 模型规模与数据量的权衡成本

![Slide 13：Chinchilla 揭示 Cosine 学习率周期长度导致无法通过单次运行早停来拟合缩放律](/assets/slides/lec11/slide-13.jpg)

即便通过 $\mu$P 和批大小拟合解决了超参问题，核心的**模型规模 $N$ 与数据量 $D$ 权衡（Chinchilla 缩放分析）**依然极其昂贵：

- 根据 Chinchilla 论文的发现：使用传统的余弦退火学习率调度（Cosine LR Schedule）时，不能仅仅跑一次超长训练然后靠“早停（Early Stop）”读取中间检查点的损失来拟合缩放律——因为不同总步数（$1.0\times, 1.1\times, 1.25\times, 1.5\times, 2.0\times, 5.0\times$ Cosine Cycle Length）在相同训练 Token 处的学习率不同，收敛到的损失也截然不同。
- 这导致必须针对每一个 $(N, D)$ 组合都从头（From Scratch）独立训练到底，从而把拟合缩放律的算力成本从线性 $O(n)$ 推高到了平方级 $O(n^2)$。**我们能否避免这种 $O(n^2)$ 开销？**

### Slide 14：MiniCPM 的（部分）解法 — WSD 学习率调度器

![Slide 14：MiniCPM 提出 Warmup-Stable-Decay (WSD) 调度器以实现线性成本 O(mC) 的缩放探索](/assets/slides/lec11/slide-14.jpg)

MiniCPM 给出的解决方案是 **WSD（Warmup-Stable-Decay，预热-稳定-衰减）** 学习率调度器：

- 放弃单次绑死总步数的 Cosine 调度，将训练过程拆分为三个阶段：**预热期（Warmup）$\to$ 稳定期（Stable，保持较高恒定学习率）$\to$ 衰减期（Decay，快速退火下降）**。
- 在进行 Chinchilla 式数据轴缩放分析时，只需要让每个规模的模型跑**一条共用的 Stable 阶段主线**，然后在任意检查点（例如 $10N, 20N, \dots, 60N$ 处）分叉重启并执行简短的 Decay 退火阶段，就能达到与从头跑完整 Cosine 调度相当的最优损失！
- 这使得数据轴上的缩放探索总成本从 $O(n^2)$ 降回**线性复杂度 $O(mC)$**。

### Slide 15：WSD 学习率在 MiniCPM 中的实测效果

![Slide 15：WSD 调度器与 Cosine 调度器在 C4 验证集上的损失对比曲线](/assets/slides/lec11/slide-15.jpg)

实验结果（C4 Loss vs. Tokens）表明 WSD 调度器工作得非常出色：

- 在 Stable 阶段，由于学习率保持在高位，损失下降得比同阶段的 Cosine 曲线更慢（表现为上方的平滑绿线）；
- 一旦进入约占总步数 **10%** 的 Decay 阶段，损失会**急剧断崖式下降**，最终在 $40N$、$60N$、$80N$ 等不同分叉点处都能追平甚至略微超越从头训练的 `Cosine(80N)` 曲线。

### Slide 16：基于 WSD 的 Chinchilla 缩放律分析公式

![Slide 16：MiniCPM 采用 Chinchilla Method 1 与 Method 3 进行参数拟合](/assets/slides/lec11/slide-16.jpg)

借助 WSD 调度器高效采集到不同 $(N, D)$ 网格点的退火后损失数据后，MiniCPM 作者沿用 Hoffmann et al. (2022) 提出的参数化公式（使用 `scipy.optimize.curve_fit` 进行拟合）：

$$L(N, D) = C_N N^{-\alpha} + C_D D^{-\beta} + L_0$$

在固定算力预算 $C = 6ND$ 下，最优模型参数量 $N_{\text{opt}}$ 与最优数据量 $D_{\text{opt}}$ 之比满足：

$$\frac{N_{\text{opt}}}{D_{\text{opt}}} = K^2 \left(\frac{C}{6}\right)^\eta$$

MiniCPM 作者在论文中采用了 Chinchilla 的**方法 1（下包络线法，Lower Envelope）**和**方法 3（联合参数曲面拟合法，Joint Fit）**。

### Slide 17：Chinchilla 方法 1 — 下包络线观察

![Slide 17：MiniCPM 在 Code、English (Wikihow)、Chinese (Wikihow) 三个域上的损失-算力包络线](/assets/slides/lec11/slide-17.jpg)

在方法 1 中，不同颜色的线段分别代表不同规模模型沿数据轴缩放的损失-算力曲线（分别测试了 Code、English Wikihow 与 Chinese Wikihow）：

- 整体呈现出较为清晰的幂律趋势（但在双对数坐标下每条单模型的弧线并非完全直线）；
- 各个模型在数据量增加时的边际收益递减相对温和（Relatively low diminishing returns due to data），暗示最优数据-模型比可能远高于传统认知。

### Slide 18：Chinchilla 方法 3 — 联合拟合与极高的数据-模型比

![Slide 18：MiniCPM 在 Ultratext 上的 Chinchilla 方法 3 联合拟合等高线与最优比 D_opt/N_opt = 95.60](/assets/slides/lec11/slide-18.jpg)

MiniCPM 的主要缩放结论来自**方法 3（联合拟合）**。在 Ultratext 语料上的拟合结果为：

$$L(N, D) = \frac{7.54 \times 10^{-2}}{N^{0.30}} + \frac{2.92 \times 10^{-1}}{D^{0.30}} + 0.25$$

由此求得缩放指数 $\eta \approx -0.00$（即 $N_{\text{opt}}$ 与 $D_{\text{opt}}$ 仍呈等比例缩放），但比例系数 $K^2 = 0.01$，在算力 $C = 10^{21}$ FLOPs 处给出的最优数据-参数比为：

$$\left.\frac{D_{\text{opt}}}{N_{\text{opt}}}\right|_{C = 10^{21}} = 95.60$$

这是一个**非常高的数据-模型比例**（远超 Chinchilla 的 $20:1$）——说明在高质量数据与现代训练配方下，用更多 Token 去充分训练较小规模的模型具有极佳的性价比。

---

## 三、案例研究 2：DeepSeek 与其他前沿模型缩放配方（Slides 19–30）

### Slide 19：DeepSeek LLM（2024）概览

![Slide 19：DeepSeek LLM 论文封面 — 以长期主义缩放开源语言模型](/assets/slides/lec11/slide-19.jpg)

**DeepSeek LLM（2024）**（*Scaling Open-Source Language Models with Longtermism*）是另一项公开了极高透明度缩放工程细节的代表作。团队基于严格的缩放实验最终训练了 **7B** 和 **67B** 两个规模的模型（在 2T Token 上训练），整体性能在当时开源模型中处于第一梯队。

### Slide 20：DeepSeek 缩放策略 — 不使用 $\mu$P，直接经验估计 Batch 与 LR

![Slide 20：DeepSeek 在 1e17 与 1e20 FLOPs 算力预算下对 Batch Size 和 Learning Rate 进行网格搜索](/assets/slides/lec11/slide-20.jpg)

与 MiniCPM 不同，DeepSeek 的缩放策略**完全不使用 $\mu$P**，而是**直接通过小尺度网格搜索来拟合最优 Batch Size 和 Learning Rate 随算力的缩放规律**：

- 左图（$10^{17}$ FLOPs，模型规模 177M FLOPs/token）与右图（$10^{20}$ FLOPs，模型规模 2.94B FLOPs/token）展示了泛化误差（Loss）在二维超参空间（Batch Size vs. Learning Rate）上的热力图。
- 可以观察到，在较宽的 Batch Size 和 Learning Rate 范围内，模型都能达到接近最优的性能平台期（平缓谷底）。

### Slide 21：DeepSeek 学习率与批大小的缩放拟合公式

![Slide 21：DeepSeek 收集接近最优区间的运行点拟合出 Batch Size 与 Learning Rate 的算力幂律](/assets/slides/lec11/slide-21.jpg)

DeepSeek 在 $10^{17}$ 到 $10^{20}$ FLOPs 之间采集了大量小规模运行，筛选出损失位于最小值 **0.25% 误差范围内**的“近最优（Near Optimal）”模型配置，拟合出关于非嵌入训练算力 $C$ 的幂律公式：

$$\eta_{\text{opt}} = 0.3118 \cdot C^{-0.1250}, \qquad B_{\text{opt}} = 0.2920 \cdot C^{0.3271}$$

外推至 7B MHA（2T tokens）预测出 $B_{\text{opt}} \approx 9.2\text{M}$ tokens、$\eta_{\text{opt}} \approx 4.2 \times 10^{-4}$；外推至 67B GQA（2T tokens）预测出 $B_{\text{opt}} \approx 19.7\text{M}$ tokens、$\eta_{\text{opt}} \approx 3.2 \times 10^{-4}$。**课堂注记**：从右图散点分布来看，由于最优学习率在单点尺度上呈离散网格采样且平台较宽，学习率的对数线性拟合显得略有些粗糙（questionable）。

### Slide 22：DeepSeek 的多阶段（WSD 风格）学习率调度器

![Slide 22：DeepSeek 采用 80%+10%+10% 的 Multi-Step 学习率调度器与 Cosine 曲线对比](/assets/slides/lec11/slide-22.jpg)

为了同样降低 Chinchilla 缩放实验的重训成本，DeepSeek 采用了一种**多阶段阶梯学习率调度（Multi-Step LR Scheduler）**（即 WSD 风格的阶梯变体）：

- 经过 2000 步快速 Warmup 达到峰值学习率；
- 在处理完 **80%** 训练 Token 后将学习率降至峰值的 **31.6%**（即 $10^{-0.5}$）；
- 在处理完 **90%** 训练 Token 后进一步降至峰值的 **10%**（梯度裁剪设为 1.0）。
- 实验对比了 `80%+10%+10%`、`70%+15%+15%`、`60%+20%+20%` 与标准 Cosine 调度：最终性能与 Cosine 调度基本一致，同时允许复用到 80%（或 60%/70%）的共同主干权重。

### Slide 23：DeepSeek 的模型-数据权衡分析 — Chinchilla 方法 2（IsoFLOP）

![Slide 23：DeepSeek 从 1e17 到 3e20 FLOPs 的 IsoFLOP 抛物线与 67B 最优配置外推](/assets/slides/lec11/slide-23.jpg)

在决定模型规模与数据量分配时，DeepSeek 直接采用了清晰稳健的 **Chinchilla 方法 2（IsoFLOP 分析）**：

- 图 (a) 在 $10^{17}$ 至 $3\times 10^{20}$ FLOPs 共 8 档固定算力下扫描不同非嵌入 FLOPs/Token（$M$，约 $6N$），记录验证集 Bits-per-Byte (BPB) 并拟合二次抛物线谷底；
- 图 (b) 与 (c) 将每档算力的最优点在双对数坐标下线性外推至 DeepSeek LLM 67B 的总算力 $C = 4.5\times 10^{23}$ FLOPs，对应得出最优模型算力密度 $M = 4.3\times 10^{11}$ FLOPs/Token 以及最优数据量 $D = 1.04\times 10^{12}$ Tokens（实际训练用了 2T Tokens）。

### Slide 24：DeepSeek 缩放律精准预测最终大模型损失

![Slide 24：DeepSeek 7B 与 67B 实际验证集 BPB 精确落在小模型拟合的幂律外推曲线上](/assets/slides/lec11/slide-24.jpg)

尽管小模型上的超参拟合带有一定噪声，DeepSeek 基于 $10^{17} \sim 3\times 10^{20}$ 算力段灰点拟合出的“算力 $C = MD$ vs. 验证集 BPB 幂律虚线”，以极高的精度准确预测出了跨越 3–4 个数量级之后 **DeepSeek LLM 7B（2T）** 与 **67B（2T）** 两个蓝色星标模型的真实最终验证集损失！

### Slide 25：其他前沿模型 — Qwen 2.5 与 Qwen 3 缩放规律

![Slide 25：Qwen 2.5 与 Qwen 3 技术报告中关于超参数缩放律与 MoE 对齐的描述](/assets/slides/lec11/slide-25.jpg)

阿里通义千问系列也披露了超参数缩放拟合思路（但具体拟合公式与散点细节公开较少）：

- **Qwen 2.5**：在 $44\text{M}\sim 14\text{B}$ 稠密模型与 $44\text{M}\sim 1\text{B}$ 激活参数 MoE 模型（训练数据 $0.8\text{B}\sim 600\text{B}$ tokens）上开展实验，系统拟合了最优学习率 $\mu_{\text{opt}}$ 和最优批大小 $B_{\text{opt}}$ 关于模型规模 $N$ 与数据规模 $D$ 的缩放关系，并据此预测和对齐 MoE 与稠密模型（如 Qwen2.5-72B/14B）的性能。
- **Qwen 3**：沿用 Qwen 2.5 思路，基于三阶段预训练分别对学习率调度和批大小拟合了最优超参缩放律，应用于全部稠密与 MoE 模型。

### Slide 26：Kimi K2 — MoE 稀疏度缩放律（Sparsity Scaling Law）

![Slide 26：Kimi K2 提出的稀疏度缩放律与注意力头数消融曲线](/assets/slides/lec11/slide-26.jpg)

在 MoE 成为主流之后，近年来的缩放研究开始关注**稀疏度（Sparsity）**——即总专家数与激活专家数之比（$\text{Sparsity} = E_{\text{total}} / E_{\text{active}}$）：

- **Kimi K2**（使用 Muon 优化器，固定激活专家数为 8、共享专家数为 1，改变总专家数）：在固定激活参数量（即相同 FLOPs）条件下，提高稀疏度（增加总专家数）能够持续降低训练与验证损失。
- 在达到相同验证损失 `1.5` 时，**稀疏度 48** 相比稀疏度 8、16、32 分别节省了 **$1.69\times$、$1.39\times$、$1.15\times$** 的 FLOPs。权衡模型收益与分布式通信/显存基础设施复杂度后，Kimi K2 最终采用 **48 倍稀疏度（共 384 个专家，每次前向激活 8 个）**。
- 右图（Figure 6）同时比较了注意力头数等于层数 vs. 头数翻倍的缩放曲线，显示头数翻倍可额外带来约 **0.5%–1.2%** 的验证损失下降。

### Slide 27：腾讯混元 Hunyuan-Large（2024）MoE 缩放律

![Slide 27：Hunyuan-Large 在 MoE 激活参数量上的 IsoFLOP 缩放曲线与 96:1 最优比例](/assets/slides/lec11/slide-27.jpg)

腾讯 **Hunyuan-Large（2024）** 同样采用了经典的 **IsoFLOP 二次多项式拟合**，但这次横轴优化的是 **MoE 模型的激活参数量（Activated Parameters）**：

- 在 $5\times 10^{18}$ 至 $9.5\times 10^{19}$ FLOPs 区间进行 IsoFLOP 扫描后，外推至大模型算力预算，得出最优激活参数量为 **58.1B**（最终公开模型为 52B 激活参数）；
- 其对应的最优数据量与激活参数量之比约为 **96:1**（远高于传统稠密 Chinchilla 的 20:1）。

### Slide 28：Meta LLaMA 3（2024）缩放律与下游任务准确率预测

![Slide 28：LLaMA 3 在 6e18 至 1e22 FLOPs 的 IsoFLOP 曲线及 Compute -> NLL -> 下游准确率映射](/assets/slides/lec11/slide-28.jpg)

**LLaMA 3（2024）** 的缩放工作包含两部分关键内容：

- **IsoFLOP 缩放（左图）**：在 $6\times 10^{18}$ 至 $10^{22}$ FLOPs 之间拟合二次多项式，得出算力最优的 Token-to-Parameter 比例约为 **39:1**（尽管最终在训练 LLaMA 3 8B/70B/405B 时为了推理效率采用了更大幅度的过训练，如 15T tokens）。
- **算力到下游任务的端到端缩放预测（中图与右图）**：先利用幂律从算力 $C$ 预测测试集字符级归一化负对数似然（Normalized NLL per Char），再通过 S 型映射函数将 NLL 转化为具体下游基准的准确率（Accuracy），成功在大规模训练前精准预测了 **Llama 3 405B** 的下游任务表现。

### Slide 29：MiniMax-01（2025）架构对比缩放律

![Slide 29：MiniMax-01 在 70M 至 7B 尺度上对比 Softmax、Lightning 与 Hybrid-lightning 注意力的 Chinchilla Method 1 曲线](/assets/slides/lec11/slide-29.jpg)

**MiniMax-01（2025）** 展示了如何将 **Chinchilla Method 1（下包络线法）** 用于跨架构决策：在 $70\text{M}$ 到 $7\text{B}$ 参数规模、$10^{-2}$ 到 $10^3$ PFLOP/s-days 算力区间内，系统对比了传统 **Softmax Attention**、线性复杂度的 **Lightning Attention** 以及 **Hybrid-lightning** 混合架构，通过比较 Loss vs. Compute 包络线与最优参数/Token 曲线，证明 Hybrid-lightning 在大算力下具备最优的缩放斜率。

### Slide 30：近年来主流缩放配方全景对比总结

![Slide 30：DeepSeek、MiniCPM、Qwen、Kimi K2、LLaMA 3/Hunyuan、MiniMax 缩放配方横向对比](/assets/slides/lec11/slide-30.jpg)

综合上述 2024–2026 年的公开工作，工业界的缩放配方可以归纳为以下谱系：

- **DeepSeek 配方**：
  - 假设大多数 Transformer 架构超参对尺度不敏感；
  - 专门对 Batch Size 和 Learning Rate 做小尺度网格搜索与缩放律拟合；
  - 用 IsoFLOP 分析确定模型与数据规模配比，并配合分段线性/阶梯（Multi-step WSD 类）学习率调度降低 Chinchilla 扫描成本。
- **MiniCPM 配方**：
  - 使用 $\mu$P 使 Transformer 架构与基础 LR 在不同宽度下保持尺度不变；
  - 使用 WSD 调度采集数据，用 Chinchilla Method 3（联合曲线拟合）确定 $N$ 与 $D$ 的分配。
- **近年（2024 末及之后）其他公开但细节相对简略的配方**：
  - **Qwen**：聚焦 LR/Batch 缩放律（公开公式细节较少）；
  - **Kimi K2**：聚焦 MoE 稀疏度缩放律；
  - **LLaMA 3 / Hunyuan**：主要汇报了 IsoFLOP 曲线（未公开其余超参缩放细节）；
  - **MiniMax**：聚焦架构选择（Softmax vs. Lightning）的缩放律决策。

---

## 四、超参数缩放律（Step Law）与优化器尺度依赖性（Slides 31–43）

### Slide 31：优化器缩放的核心难题

![Slide 31：超参数（LR/Batch）随尺度偏移以及不同优化器在不同模型规模上的对比](/assets/slides/lec11/slide-31.jpg)

前面看到，DeepSeek 与 Qwen 都花费了大量算力去拟合 LR 和 Batch Size 的缩放律，同时新优化器（如 `NAdamW`、`Muon`、`SOAP`）层出不穷。这引出了两个关键问题：第一，LR 与 Batch 随 $N$ 和 $D$ 缩放的普适公式到底是什么？第二，面对不同优化器时，我们该如何评估它们在**大尺度**下的真实收益？

### Slide 32：StepFun（阶跃星辰）Step Law 缩放律研究

![Slide 32：StepFun 论文封面 — Predictable Scale: Part I, Step Law](/assets/slides/lec11/slide-32.jpg)

阶跃星辰（StepFun）与复旦、西交等高校联合发表了大规模超参数缩放专项研究：**《Predictable Scale: Part I, Step Law — Optimal Hyperparameter Scaling Law in Large Language Model Pre-training》**。其核心问题直指 DeepSeek/Qwen 路线的痛点：**随着模型与数据规模扩大，到底该如何设定最优学习率（LR）与批大小（Batch Size）？**

### Slide 33：核心问题 — LR 与 Batch 的变量选择及函数形式对比

![Slide 33：OpenAI、Microsoft、DeepSeek、Porian、MiniCPM、MeiTuan 与 Step Law 的公式与相对误差对比表](/assets/slides/lec11/slide-33.jpg)

不同团队对于决定最优超参的自变量与函数形式存在显著分歧——例如 OpenAI 提出临界批大小是损失 $\mathcal{L}$ 的函数，DeepSeek 提出 LR 与 BS 是总算力 $C$ 的幂律函数。Step Law 系统对比了已有 6 种公式（以相对损失误差 Relative Error 评估）：

| 缩放律名称 | 考虑数据配方 | 考虑模型稀疏度 | 学习率公式 $\eta_{\text{opt}}$ | 批大小公式 $B_{\text{opt}}$ | 相对误差 |
| :--- | :---: | :---: | :--- | :--- | :---: |
| OpenAI Law | ✗ | ✗ | $3.239\times 10^{-3} - 1.395\times 10^{-4}\log(N)$ | $2\times 10^{18}\mathcal{L}^{-4.76190}$ | 9.51‰ |
| Microsoft Law | ✗ | ✗ | $1.3192\times 10^{-5} N^{-0.23} D^{-0.32}$ | — | 9.25‰ |
| DeepSeek Law | ✗ | ✗ | $0.3188\, C^{-0.1250}$ | $0.2920\, C^{0.3271}$ | 9.26‰ |
| Porian Law | ✗ | ✗ | $3.7\, N^{-0.36}$ | $0.7576\, N^{0.703}$ | 3.71‰ |
| MiniCPM Law | ✗ | ✗ | — | $2\times 10^{18} / L^{6.24}$ | — |
| MeiTuan Law | ✗ | ✓ | $\lambda \mathcal{L}^{-\alpha}$ | $\lambda_B \mathcal{L}^{-\alpha_B^{-1}}$ | — |
| **Step Law (Ours)** | ✓ | ✓ | $1.79\, N^{-0.713} D^{0.307}$ | $0.58\, D^{0.571}$ | **0.94‰** |

### Slide 34：Step Law 的纯经验方法 — 大规模网格搜索绘制超参地形图

![Slide 34：Step Law 的 18 组稠密模型实验配置（Table 5）与二维 LR-BS 损失等高线及各家定律预测点对比](/assets/slides/lec11/slide-34.jpg)

Step Law 采用了与 DeepSeek 相似的纯经验路线，但在规模与覆盖度上更加系统（Table 5 列出了 18 组稠密模型配置，参数量 $N$ 从 $2.15\times 10^8$ 到 $1.07\times 10^9$，数据量 $D$ 从 $4\times 10^9$ 到 $10^{11}$ tokens）。在左图的 Loss 等高线地形图中，红叉标出了真实的全局最优点（Global Minimum），Step Law 预测点（黄星）紧贴全局最优（偏差极小），明显优于 DeepSeek Law（青色三角）、Porian Law（紫色方块）以及 Microsoft/OpenAI Law（垂直虚线）。

### Slide 35：观察 1 — 预训练损失关于 Batch Size 与 LR 呈现清晰的凸性

![Slide 35：3D 损失曲面以及沿 LR 轴和 BS 轴的切片曲线均呈光滑单谷凸形](/assets/slides/lec11/slide-35.jpg)

**观察 1**：对于预训练损失而言，固定其他条件，损失函数在 $(\log \text{LR}, \log \text{BS})$ 二维平面上呈现干净的**凸性（单谷碗状曲面）**。无论是固定 LR 切分 Batch Size 轴（上方 4 张蓝线切片），还是固定 Batch Size 切分 LR 轴（下方 4 张红线切片），都能极其清晰、唯一地定位出最优极小值点。

### Slide 36：观察 2 — Batch 主要取决于数据量 $D$，而 LR 随 $D$ 增、随 $N$ 减

![Slide 36：不同参数量 N 下最优 LR（左）和最优 Batch Size（右）随数据量 D 的变化趋势](/assets/slides/lec11/slide-36.jpg)

**观察 2**：在 Chinchilla 式的联合缩放实验下：

- **最优 Batch Size 主要由数据集大小 $D$ 决定**（右图中从 $N=59\text{M}$ 到 $N=1\text{B}$ 的所有不同颜色散点几乎坍缩在同一条关于 $D$ 的幂律带状直线 $B \propto D^{0.571}$ 上！）；
- **固定模型参数量 $N$（原文标记为 $M$）时，数据量 $D$ 越大，最优 LR 反而越高**（左图中同一颜色斜向上升）；**课堂注记**：但这种“最优 LR 随 $D$ 增大而升高”的现象在切换到 WSD 等学习率调度器时可能较为脆弱（参见 InternLM 2026 年缩放律论文 Zhou et al., 2026 的讨论）。

### Slide 37：观察 3（？）— 对 MoE 稀疏度与不同数据集配方的泛化鲁棒性

![Slide 37：Step Law 对不同稀疏度 MoE 模型（上）以及双语/代码等不同数据集（下）的等高线预测验证](/assets/slides/lec11/slide-37.jpg)

**观察 3**：作者进一步检验了 Step Law 的泛化边界：

- **泛化至 MoE 模型（Figure 7）**：在不同激活比例（$N_a / N = 0.27, 0.58, 0.09$）的 MoE 地形图上，Step Law（黄星）依然能较稳定地落在全局最优点（红叉）所在的低损失核心等高线内。
- **泛化至其他语料配方**：在双语语料（Bilingual Corpus）、代码融合语料（Code Integration）和代码主导语料（Code-Dominant）上同样保持了较好的最优超参预测精度。

### Slide 38：优化器与尺度的纠缠关系

![Slide 38：NanoGPT Speedrun (8xH100) 的挂钟时间曲线与 130M-1.2B 尺度下优化器相对 AdamW 的加速比衰减曲线](/assets/slides/lec11/slide-38.jpg)

优化器是 LLM 预训练的核心，但也因**强烈的尺度依赖性（Scale Dependence）**而极易误判：

- 左图是小尺度 **NanoGPT Speedrun（8×H100）** 按挂钟时间（Wallclock Time）的对比：`Muon`（142ms/step）比 `Adam`（139ms/step）、`DistributedShampoo` 和 `SOAP`（301ms/step）快得多；
- 右图则是在 **$8\times$ Chinchilla 数据比例**下测量不同优化器相对 `AdamW` 的样本效率加速比（Speedup w.r.t. AdamW）：在 `130M` 小模型上 `SOAP` 与 `Muon` 都有约 **$1.4\times$** 的巨大加速，但随着模型增大到 `300M`、`520M` 再到 **`1.2B`**，**这些优化器相对于 AdamW 的加速比持续下降到仅约 $1.1\times$**！

### Slide 39：问题 1 — 论文对比中的超参数调优往往存在偏差

![Slide 39：Stanford 论文《Fantastic Pretraining Optimizers and Where to Find Them》揭示 LR 与 Weight Decay 调优偏差对优化器评测的巨大影响](/assets/slides/lec11/slide-39.jpg)

来自斯坦福团队（Kaiyue Wen, David Hall, Tengyu Ma, Percy Liang）的论文《*Fantastic Pretraining Optimizers and Where to Find Them*》指出了优化器研究中的第一个常见陷阱：**不同优化器需要截然不同的超参数（且很可能有不同的超参缩放律）**！

- 左图（130M 模型）：看似 `Mars` 远胜过 `AdamW (lr=6e-4)`，但只要把 `AdamW` 的学习率调优到 `8e-3`，直接就能带来 **$2\times$ 加速**，与 `Mars` / `Nesterov AdamW` 几乎重合！
- 右图（Weight Decay 扫描）：`AdamW` 的最优权重衰减约为 `0.1`，而 `Lion` 的最优权重衰减高达 **`wd ≈ 0.6`**。若沿用 AdamW 的默认超参去测 Lion，结果必然失真。

### Slide 40：问题 2 — 显著的规模依赖性与 Chinchilla 倍率混淆因素

![Slide 40：加速比随模型规模从 130M 到 1.2B 递减，以及 520M 上矩阵优化器与标量优化器的损失对比](/assets/slides/lec11/slide-40.jpg)

即使在每个规模和配置下都充分调优超参数，依然存在显著的**尺度依赖性（Scale Dependence）**：

- 左图显示在 $8\times$ Chinchilla 下，矩阵类优化器（Muon、SOAP）的相对优势随模型规模增大（$130\text{M} \to 1.2\text{B}$）而明显收敛；
- 右图显示在 `520M` 模型上，无论 Chinchilla 倍率是 $1\times$ 还是 $8\times$，**基于矩阵结构的优化器（实线：Muon、SOAP、Kron）始终稳定优于基于逐元素标量的优化器（虚线：AdamW、Mars、NAdamW）**。
- **算法研发黄金法则**：评估任何新优化器或架构改动时，**务必检查其收益随总算力（Compute）与 Chinchilla 数据倍率的变化趋势**——这两个维度常常是掩盖真实性能的重大混淆因素（Confounders）。

### Slide 41：问题 2.5 — 建立可靠的缩放律绝非易事（Delphi 崩溃案例）

![Slide 41：Delphi 博客案例 — 小尺度上极其漂亮的 IsoFLOP 缩放律在 1e22 变差并在 1e23 发散崩溃](/assets/slides/lec11/slide-41.jpg)

即使拟合出了看似完美无瑕的小尺度缩放曲线，外推到大尺度时仍可能突然“翻车”。图源来自 William Held 的博客 *Delphi*：

- 在 $3\times 10^{18}$ 至 $3\times 10^{20}$ FLOPs 之间，每档算力的 IsoFLOP 抛物线极其光滑（左图），拟合出的对数直线（右图虚线）严丝合缝；
- 然而在留出验证外推阶段：**$10^{21}$** 出现 0.8% 偏差，**$10^{22}$** 恶化到 2.5% 偏差，到了 **$10^{23}$ FLOPs** 处训练直接发散崩溃（**Run Diverged**）！
- 导致这一崩溃的组合配方是：`Cautious AdamC` + 对学习率采用了批大小平方根缩放（Sqrt batch-size scaling of learning rates）。后来团队通过更谨慎的参数化、缩放公式与优化器修正才解决了该发散问题。

### Slide 42：关于 Muon 优化器的原理速览

![Slide 42：Muon 优化器伪代码（Algorithm 2）与 8xH100 NanoGPT Speedrun 性能图](/assets/slides/lec11/slide-42.jpg)

近年来备受关注的 **Muon 优化器**专为神经网络中的**二维矩阵值参数（Matrix-valued Parameters）**设计，其核心算法（Algorithm 2）如下：

1. 初始化动量缓冲 $B_0 \leftarrow 0$；
2. 每步计算梯度 $G_t \leftarrow \nabla_\theta \mathcal{L}_t(\theta_{t-1})$；
3. 更新动量：$B_t \leftarrow \mu B_{t-1} + G_t$；
4. 通过 5 步牛顿-舒尔茨迭代（Newton-Schulz）对动量矩阵做近似正交化：$O_t \leftarrow \text{NewtonSchulz5}(B_t)$；
5. 参数更新：$\theta_t \leftarrow \theta_{t-1} - \eta O_t$。

从奇异值分解视角看，若 $B_t = U S V^\top$，Newton-Schulz 迭代近似将奇异值全部拉平为 1，实现极性分解/正交化映射 $B_t = U S V^\top \to U V^\top$（使得矩阵更新在谱范数意义下各方向幅度均衡）。

### Slide 43：Muon 在不同尺度下的工程表现

![Slide 43：Muon 在 NanoGPT Speedrun、130M-1.2B 缩放研究及 Kimi K2 15T tokens 训练中的表现](/assets/slides/lec11/slide-43.jpg)

从极小尺度的 NanoGPT Speedrun（左图），到 $130\text{M}\sim 1.2\text{B}$ 的受控缩放研究（中图），再到 **Kimi K2** 超过 15T Tokens 的超大规模 MoE 预训练损失曲线（右图，全程平稳下降无尖峰发散）：尽管精准剥离并量化 Muon 在超大尺度上的相对加速倍数仍然很棘手，但实践已经充分证明 **Muon 在超大规模工业级预训练中确实稳定有效**。

---

## 五、最大更新参数化 $\mu$P 的数学推导与实践边界（Slides 44–58）

### Slide 44：深入 $\mu$P（Maximum Update Parametrization）的核心承诺

![Slide 44：标准参数化（SP）与 $\mu$P 的 LR 跨宽度迁移曲线对比及 Table 2 $\mu$P 缩放规则表](/assets/slides/lec11/slide-44.jpg)

回顾 **$\mu$P（Maximal Update Parametrization，最大更新参数化）** 所作出的极具吸引力的承诺：

- 左图对比了宽度（Width）从 `128` 一直放大到 `8192` 时的训练损失曲线：在**标准实践（Standard Practice, SP）**下，随着模型变宽，最优学习率不断向左漂移（模型越大越容易在高学习率下爆炸）；而在 **$\mu$P** 下，最优学习率纹丝不动地锚定在同一个位置（$\log_2 \text{LR} \approx -10$）！
- 右侧 Table 2 总结了当模型 $M'$ 的宽度放大为基准模型 $M$ 的 $r$ 倍时，**矩阵类参数（两个维度随宽度趋于无穷，如隐藏层全连接）** 与 **非矩阵类参数（`others`，至多一个维度随宽度放大，如 Embedding）** 以及 **输出层（`output`，即 `lm_head`）** 的缩放规则：
  - AdamW 学习率：矩阵类 $l \to l/r$；其他类 $l \to l$。
  - 初始化方差：矩阵类 $\sigma \to \sigma/r$；其他类 $\sigma \to \sigma$。
  - 乘子（Multiplier，等价于输出缩放）：输出层 $\tau \to \tau/r$；其他层 $\tau \to \tau$。

这种**尺度不变的超参数调优（Scale-invariant Hyperparameter Tuning）**如果成立，将极大降低大模型调参成本。它究竟是如何推导出来的？在现代 LLM 组件下真的有效吗？

### Slide 45：CerebrasGPT（2023）的 $\mu$P 工业级实证

![Slide 45：CerebrasGPT 从 0.1B 到 13B 的缩放曲线对比 — $\mu$P 显著降低不同尺度间的波动方差](/assets/slides/lec11/slide-45.jpg)

**CerebrasGPT** 在 0.1B 至 13B 参数范围按 Chinchilla 配方训练了一系列模型，其中专门使用 **$\mu$Transfer** 将在 **40M** 小模型上调优的超参数直接零样本迁移至 **2.7B** 模型：

- 右图（Figure 5：相对于基准缩放律的损失百分比偏差）直观显示：标准参数化下的 Cerebras-GPT 在不同尺度（111M、256M、590M、1.3B、2.7B、6.7B、13B）间出现 $\pm 1\%$ 的剧烈上下锯齿波动；
- 而采用 $\mu$P 参数化（橙色曲线）的损失几乎平滑地贴合在一条稳步更优的轨迹上，证明 **$\mu$P 能让跨尺度缩放更加稳定可控**。

### Slide 46：究竟什么是 $\mu$P？特征学习的谱条件（“婴儿版 $\mu$P”）

![Slide 46：《A Spectral Condition for Feature Learning》论文标题与 $\mu$P 两条核心公理 A1、A2](/assets/slides/lec11/slide-46.jpg)

为了从数学上理解 $\mu$P，本讲采用 Greg Yang、James B. Simon 与 Jeremy Bernstein 的极简框架论文《*A Spectral Condition for Feature Learning*》（常被称为“$\mu$P for babies”）。$\mu$P 全部建立在以下关于网络宽度 $n_l$ 的两条核心断言之上：

- **断言 A1（初始化前向激活稳定性）**：在初始化时刻，每一层的激活向量各分量应保持 $\Theta(1)$ 量级。
- **断言 A2（单步更新的特征学习幅度）**：经过一步梯度更新后，每一层激活向量的**变化量 $\Delta h_l$** 的各分量也应保持 $\Theta(1)$ 量级（既不随宽度消失，也不随宽度爆炸）。

**向量范数注记**：如果长度为 $n_l$ 的向量每个分量均为 $\Theta(1)$，那么它的欧几里得 $L_2$ 范数应当为：

$$\|h_l\|_2 = \Theta\left(\sqrt{n_l}\right), \qquad \|\Delta h_l\|_2 = \Theta\left(\sqrt{n_l}\right)$$

### Slide 47：推导 $\mu$P 条件 A1（初始化方差规则）

![Slide 47：通过随机矩阵谱范数推导满足条件 A1 的权重初始化标准差公式](/assets/slides/lec11/slide-47.jpg)

考虑一个无激活函数的深层线性网络 $h_l = W_l h_{l-1}$，其中权重矩阵 $W_l \in \mathbb{R}^{n_l \times n_{l-1}}$ 按独立同分布高斯初始化：$W_l \sim \mathcal{N}(0, \sigma^2 I_{n_l \times n_{l-1}})$。

由基本随机矩阵集中不等式（Marcenko-Pastur / 谱范数界），$W_l$ 的最大奇异值（谱范数 $\|W_l\|_*$）渐近满足：

$$\|W_l\|_* \to \sigma\left(\sqrt{n_{l-1}} + \sqrt{n_l}\right)$$

由此，前向激活的范数满足（此处 $\approx$ 为最坏情况下的谱范数上界估计）：

$$\|h_l\|_2 \approx \|W_l\|_* \|h_{l-1}\|_2$$

现在我们刻意选择初始化标准差：

$$\sigma = \frac{\sqrt{n_l}}{\sqrt{n_{l-1}}}\left(\sqrt{n_l} + \sqrt{n_{l-1}}\right)^{-1} = \Theta\left(\frac{1}{\sqrt{n_{l-1}}} \min\left(1, \sqrt{\frac{n_l}{n_{l-1}}}\right)\right)$$

通过数学归纳法检验：
- **归纳假设**：$\|h_{l-1}\|_2 = \Theta(\sqrt{n_{l-1}})$。
- **归纳步**：代入 $\sigma$ 可得 $\|W_l\|_* \to \sigma(\sqrt{n_{l-1}} + \sqrt{n_l}) = \frac{\sqrt{n_l}}{\sqrt{n_{l-1}}}$，从而：

$$\|h_l\|_2 = \sqrt{n_l} + o\left(\sqrt{n_l}\right)$$

这就完美满足了条件 A1！（注：对隐层到隐层 $n_l = n_{l-1} = n$，有 $\sigma = \Theta(1/\sqrt{n})$；而当输出维度 $n_l = O(1) \ll n_{l-1}$ 即读出层 `lm_head` 时，$\min(1, \sqrt{n_l/n_{l-1}}) = \sqrt{n_l/n_{l-1}}$，故 $\sigma = \Theta(1/n_{l-1})$。）

### Slide 48：推导 $\mu$P 条件 A2（单步更新谱范数要求）

![Slide 48：展开单步权重更新带来的激活变化量 $\Delta h_l$ 并导出 $\|\Delta W_l\|_*$ 的缩放量级](/assets/slides/lec11/slide-48.jpg)

接下来处理参数更新。设第 $l$ 层权重获得增量 $\Delta W_l$。对于标准 SGD，在线性层上的单步更新是一个秩为 1（Rank-one）的“激活梯度-输入激活”外积：

$$\Delta W_l = -\eta_l \nabla_{h_l}\ell \, h_{l-1}^\top$$

由于它是秩-1 矩阵与 $h_{l-1}$ 的乘积，方向完全对齐，因此等号严格成立：$\|\Delta W_l h_{l-1}\|_2 = \|\Delta W_l\|_* \|h_{l-1}\|_2$。

现在写出一步更新后第 $l$ 层激活值的总变化量：

$$\Delta h_l = W_l \Delta h_{l-1} + \Delta W_l (h_{l-1} + \Delta h_{l-1})$$

假设主导阶项之间不会恰好相互抵消，为了使 $\|\Delta h_l\|_2 = \Theta(\sqrt{n_l})$，逐项分析量级：
- 由归纳假设 $\|\Delta h_{l-1}\|_2 = \Theta(\sqrt{n_{l-1}})$ 及条件 A1 对 $\|W_l\|_*$ 的控制，第一项 $W_l \Delta h_{l-1} = \Theta(\sqrt{n_l})$；
- 第二项主力 $\Delta W_l h_{l-1} = \|\Delta W_l\|_* \sqrt{n_{l-1}}$，为使其同样达到（且不超过）$\Theta(\sqrt{n_l})$，必须要求：

$$\|\Delta W_l\|_* = \Theta\left(\frac{\sqrt{n_l}}{\sqrt{n_{l-1}}}\right)$$

- 第三项高阶交叉项 $\Delta W_l \Delta h_{l-1} = O(\|\Delta W_l\|_* \sqrt{n_{l-1}}) = O(\sqrt{n_l})$，同样处于安全量级。

### Slide 49：推导 $\mu$P 条件 A2（第二部分：导出 SGD 与 Adam 的学习率）

![Slide 49：结合损失更新量级 $\Delta \ell = O(1)$ 导出 SGD 学习率 $\eta_l = \Theta(n_l/n_{l-1})$ 及 Adam 注释](/assets/slides/lec11/slide-49.jpg)

现在的问题是如何选取学习率 $\eta_l$，才能保证 $\|\Delta W_l\|_* \sqrt{n_{l-1}} = \Theta(\sqrt{n_l})$。

假设单步更新引起的损失变化量 $\Delta \ell$ 也保持在 $O(1)$（即 $\Theta(1)$）量级，利用一阶泰勒展开及秩-1 矩阵的 Frobenius 范数等于谱范数的性质（$\|\cdot\|_F = \|\cdot\|_*$）：

$$\Delta \ell \approx \Theta\left(\langle \Delta W_l, \nabla_{W_l}\ell \rangle\right) = \Theta\left(\|\Delta W_l\|_F \|\nabla_{W_l}\ell\|_F\right) = \Theta\left(\|\Delta W_l\|_* \|\nabla_{W_l}\ell\|_*\right)$$

（这里用到标准 SGD 中 $\Delta W_l = -\eta_l \nabla_{W_l}\ell$ 方向共线。）将 $\Delta \ell = O(1)$ 与 $\|\Delta W_l\|_* = \Theta\left(\sqrt{n_l / n_{l-1}}\right)$ 代入，解得权重梯度的谱范数：

$$\|\nabla_{W_l}\ell\|_* = \Theta\left(\frac{\sqrt{n_{l-1}}}{\sqrt{n_l}}\right)$$

最后，回忆前页 $\Delta W_l = -\eta_l \nabla_{W_l}\ell$，即 $\|\Delta W_l\|_* = \eta_l \|\nabla_{W_l}\ell\|_*$，两式相除便得到 SGD 的 $\mu$P 学习率缩放律：

$$\eta_l = \Theta\left(\frac{n_l}{n_{l-1}}\right)$$

**右下角 Adam 补充注记**：使用 Adam 优化器时，梯度被二阶矩归一化为逐元素近似符号量级（$\pm \eta_l$），因此 $\Delta W_l$ 谱范数与学习率关系变为 $\|\Delta W_l\|_* \sqrt{n_{l-1}} = \Theta(\eta_l \sqrt{n_l} \cdot n_{l-1})$（或从均方根角度看，矩阵行和使输出变化受 $\eta_l n_{l-1}$ 主导，需 $\eta_l \propto 1/n_{l-1}$；幻灯片角标写为 `[with Adam, \|\Delta W_l\|_* \sqrt{n_{l-1}} = \Theta(\sqrt{n_l})]` 对应要求 $\eta_l = \Theta(1/n_{l-1})$）。

### Slide 50：$\mu$P 小结 — 与标准参数化（SP）的核心差异

![Slide 50：$\mu$P 与标准参数化（SP）在初始化标准差与学习率上的公式对照汇总](/assets/slides/lec11/slide-50.jpg)

总结“婴儿版 $\mu$P”的核心思想：通过精确设定 $W$ 与 $\Delta W$ 的尺度，使激活值及其单步更新始终保持在 $\Theta(1)$ 特征学习区间：

- **$\mu$P（Maximal Update Parametrization）**：
  - **初始化标准差（stdev）**：$\Theta\left(\frac{1}{\sqrt{n_{l-1}}} \min\left(1, \sqrt{\frac{n_l}{n_{l-1}}}\right)\right)$
  - **学习率（LR）**：SGD 设为 $\Theta\left(\frac{n_l}{n_{l-1}}\right)$；**Adam 设为 $\Theta\left(\frac{1}{n_{l-1}}\right)$**
- **标准参数化（Standard Parametrization, SP）**：
  - **初始化标准差**：$\frac{1}{\sqrt{n_{l-1}}}$
  - **学习率**：$\Theta(1)$（所有层固定同一常数）

**核心差异对比**：第一，对于 Adam 优化器，$\mu$P 的学习率必须随输入扇入宽度 $n_{l-1}$ 反比缩小（$1/n_{l-1}$）；第二，当输出扇出宽度小于扇入宽度（$n_l < n_{l-1}$，即最后的 Readout / `lm_head` 层）时，$\mu$P 的初始化标准差也必须额外缩小（变为 $1/n_{l-1}$ 而非 $1/\sqrt{n_{l-1}}$）。

### Slide 51：深入 Transformer 实战中的 $\mu$P 规则（Lingle 2024）

![Slide 51：Lucas Dax Lingle《A Large-Scale Exploration of μ-Transfer》中 Transformer 各层 $\mu$P 规则表及注意力 $1/D$ 缩放说明](/assets/slides/lec11/slide-51.jpg)

将上述原理落实到完整的现代 Transformer 架构时，参考 Lucas Dax Lingle 的系统性实证论文《*A Large-Scale Exploration of $\mu$-Transfer*》，Table 2 给出了针对模型宽度 $M$、FFN 宽度 $F$、注意力头数 $H$、头维度 $D$（以及基础宽度 $P$ 和基础学习率 $\alpha$）的精确 $\mu$P 缩放表：

| 参数张量 | 所属模块 | Init Variance ($\Theta$) | Adam LR ($\Theta$) | Init Variance (Exact) | Adam LR (Exact) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| $W^E$ | Embedding（词嵌入） | $1$ | $1$ | $1$ | $\alpha$ |
| $W^{AQ}, W^{AK}, W^{AV}$ | Attention Q/K/V 投影 | $1/M$ | $1/M$ | $1/M$ | $\alpha P / M$ |
| $W^{AO}$ | Attention 输出投影 | $1/(HD)$ | $1/(HD)$ | $1/M$ | $\alpha P / M$ |
| $W^{FI}$ | MLP 上投影（Input） | $1/M$ | $1/M$ | $1/M$ | $\alpha P / M$ |
| $W^{FO}$ | MLP 下投影（Output） | $1/F$ | $1/F$ | $0.25/M$ | $\alpha P / M$ |
| $W^U$ | Softmax 线性输出头 | $1/M^2$ | $1/M$ | $1/M^2$ | $\alpha P / M$ |

**关键注意力尺度修正（Attention Scale）**：在 $\mu$P 下，注意力打分的缩放因子必须设为 $\tau^{-1} = \Theta(1/D)$，而非标准 Transformer 中的 $\tau^{-1} = 1/\sqrt{D}$（论文实验中直接采用 $\tau^{-1} = 1/D$）。虽然当头维度 $D$ 在不同宽度 $M$ 间保持固定时，理论上任何非零常数 $\tau^{-1}$ 都形式上符合 $\mu$P，但实证表明是否采用 $1/D$ 对最终模型性能和迁移质量有着巨大影响。

### Slide 52：复现验证 $\mu$P — 问题 1：跨宽度放大时最优 LR 真能保持恒定吗？

![Slide 52：Baseline μP 与加入 Projection Biases 在宽度 128、512、2048 下的 Base LR 迁移验证表](/assets/slides/lec11/slide-52.jpg)

Lingle (2024) 首先检验：**Q1：$\mu$P 是否如其宣称的那样有效？当模型宽度按 $4\times$ 递增（即参数量按 $16\times$ 暴涨）时，最优 Base LR 是否保持恒定？**

从 Table 1 的验证损失可见：无论是 **Baseline $\mu$P** 还是加入 **Projection Biases（投影层偏置）** 的变体，在宽度 `128`、`512`、`2048` 三个尺度上，最优 Base LR 全部精确锁定在 **$2^{-6}$**（加粗最小值位置完全对齐），实现了可靠的跨尺度零样本超参迁移（Transfer ✓）。

### Slide 53：$\mu$P 究竟对哪些现代 LLM 组件鲁棒（或不鲁棒）？

![Slide 53：现代 LM 偏离 $\mu$P 理论假设的六大常见组件清单](/assets/slides/lec11/slide-53.jpg)

现代大语言模型包含了许多偏离原始 $\mu$P 理想理论假设的工程组件，Lingle (2024) 逐一进行了消融压力测试：

- **激活函数（Activations）**：SwiGLU 与 Squared ReLU；
- **批大小（Batch Sizes）**：大 Batch 与小 Batch；
- **初始化变体（Initialization Variations）**：例如 Zero Attention 初始化等；
- **RMSNorm 可学习增益（RMSNorm Gains）**；
- **非常规优化器（Exotic Optimizers）**：如基于梯度的符号优化器 Lion；
- **正则化项（Regularizers）**：如强权重衰减（Weight Decay）。

**核心追问**：上述组件中，哪些会破坏 $\mu$P 的跨尺度迁移性？

### Slide 54：破坏 $\mu$P 的组件 1 — RMSNorm 可学习增益（Learnable Gains）

![Slide 54：加入向量或标量 RMSNorm Gains 导致最优 Base LR 跨宽度漂移并损害大模型性能](/assets/slides/lec11/slide-54.jpg)

实验发现，现代架构中标配的 **RMSNorm 可学习增益参数（Learnable Gains）会破坏 $\mu$P 的超参迁移**！

- 在 Table 1 中：当使用**向量形式 RMSNorm Gains (Vector)** 且按 $\mu$P 赋予 $\Theta(1)$ 学习率时，宽度 `128` 和 `512` 的最优 Base LR 是 `$2^{-4}$`，而到了宽度 `2048` 时最优 Base LR 漂移到了 `$2^{-8}$`（Transfer ✗）；使用**标量增益 (Scalar)** 同样漂移（`128/512` 为 `$2^{-4}$`，`2048` 为 `$2^{-6}$`）。
- 尽管理论上 RMSNorm 前后的特征坐标尺度在设计上都属于 $\Theta(1)$，但可学习增益仍然打破了迁移稳定性，甚至损害了最大模型上的最终效果。**好消息是：在采用 $\mu$P 时直接移除 RMSNorm 可学习增益，几乎不会带来任何性能损失（甚至在 Section 4.5 中优于带增益的标准 Transformer）！**

### Slide 55：破坏 $\mu$P 的组件 2 — 非常规符号优化器（Lion）

![Slide 55：AdamW 与 Lion 算法伪代码对比，以及 Lion 在 μP 下跨宽度迁移失败的验证损失表](/assets/slides/lec11/slide-55.jpg)

仅依赖梯度动量符号（$\text{sign}(c_t)$）进行更新的非常规优化器（如 **Lion**）在沿用标准 $\mu$P 规则时也无法保证超参迁移：

- 上图对比了 `AdamW`（使用 $\hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$ 自适应缩放）与 `Lion`（直接使用 $\theta_t \leftarrow \theta_{t-1} - \eta_t (\text{sign}(c_t) + \lambda \theta_{t-1})$）。
- 下方测试表中，在宽度 `128` 时 `Lion` 的最优学习率在第一档（$2^{-10}$ 对应 3.708），而在宽度 `512` 和 `2048` 时最优学习率偏移到了第二档（2.947 与 2.511），迁移失效（✗）。

### Slide 56：破坏 $\mu$P 的组件 3 — 强解耦权重衰减（Strong Weight Decay）

![Slide 56：强解耦权重衰减（0.1）打破 μP 跨宽度迁移，以及 L2 正则化 vs 解耦 Weight Decay 算法差异](/assets/slides/lec11/slide-56.jpg)

如果说前面两项还能通过去掉 Gain 或坚持用 AdamW 来规避，那么**强权重衰减（Weight Decay = 0.1）或许是目前 $\mu$P 最显著的实战失败点**：

- 在启用解耦权重衰减（Decoupled Weight Decay）后，宽度 `128` 的最优 Base LR 在第二档（3.679），而宽度 `512` 和 `2048` 则跳变到第三档（2.957 与 2.502），迁移失效（✗）。
- **底层原因剖析（Algorithm 1）**：标准 $L_2$ 正则化将 $\lambda \theta_{t-1}$ 加在梯度 $g_t$ 上，因此会被 AdamW 的二阶矩 $\sqrt{v_t}$ 和 $\mu$P 的分层学习率按相同物理尺度处理；而**解耦权重衰减（SGDW / AdamW）**直接在参数更新步中减去 $\eta_t \lambda \theta_{t-1}$，当层学习率 $\eta_t$ 随宽度按 $1/M$ 缩小时，等效的权重衰减强度 $\eta_t \lambda$ 也随之缩水了 $M$ 倍（除非采用“独立权重衰减率”或保持 $\eta_t \lambda$ 常数），从而打破跨尺度的正则化一致性！

### Slide 57：总结评判 — $\mu$P 在实践中到底有没有用？

![Slide 57：Table 3 (SP 模型跨宽度发散漂移) 与 Table 4 (μP 模型从 2M 稳定迁移至 10B 参数) 对比](/assets/slides/lec11/slide-57.jpg)

总体而言，**$\mu$P 在实践中依然非常有价值——最核心的理由在于，标准参数化（SP）随规模放大会变得极其不稳定**：

- **Table 3（SP 模型）**：宽度从 `128` $\to$ `512` $\to$ `2048`，最优 LR 一路向左剧烈漂移（$2^{-6} \to 2^{-8} \to 2^{-10}$）；更致命的是，在宽度 `2048` 上使用原本在 `128` 处最优的 LR `$2^{-6}$` 时，验证损失直接发散崩盘至 `7.247`！
- **Table 4（Lingle 大规模 $\mu$P 实验）**：参数量从 `2M`（宽度 128）$\to$ `40M`（512）$\to$ `600M`（2048）一直放大到 **`10B`（宽度 8192）**（跨越 5000 倍参数量！），最优 Base LR **自始至终稳稳停留在 `$2^{-6}$`**，全程零发散、无需大尺度盲猜调参！

当前所有证据均表明：采用 $\mu$P 参数化与初始化，能使大语言模型在放大过程中的超参调优显著更容易、更安全。

### Slide 58：全讲回顾 — 真实世界中的语言模型缩放（Scaling in the Wild）

![Slide 58：Lecture 11 全讲总结 — 真实缩放实践的三大核心挑战与三类工程解法](/assets/slides/lec11/slide-58.jpg)

在真实生产环境中做大规模语言模型缩放，核心面临三大挑战：

1. **如何设定模型架构超参数**（宽度、深度、纵横比、MoE 稀疏度等）；
2. **如何设定优化器超参数**（Learning Rate、Batch Size、Weight Decay 等）；
3. **如何承担拟合大规模 Chinchilla 扫描所需的巨大算力成本**。

针对这三大挑战，本讲揭示的三类主流工程解法为：

1. **假设尺度稳定性，或主动采用 $\mu$P 参数化**（稳定激活与更新尺度，消除宽度带来的超参漂移）；
2. **在小尺度上搜索最优 LR / Batch，随后采用直接固定（$\mu$P 路线）或幂律外推（DeepSeek / Step Law 路线）**；
3. **使用替代性的分段学习率调度器（WSD / Multi-Step 类调度）**，在共用稳定期主干的基础上低成本采样多数据量点，将 Chinchilla 缩放扫描成本从 $O(n^2)$ 压低至 $O(n)$。
