本讲延续 Lecture 9 的缩放定律理论，进入现代大语言模型预训练的工程现场：系统拆解 MiniCPM、DeepSeek、Qwen、Kimi K2、Hunyuan-Large、LLaMA 3 与 MiniMax-01 的真实缩放配方，剖析 Step Law 超参数缩放律与优化器（AdamW、Muon、SOAP、Lion）的尺度依赖性，并从第一性原理推导最大更新参数化（$\mu$P）的宽度缩放法则与实践边界。

## 一、课程动机与工业界缩放实战全景（Slides 01–05）

### Slide 01 · 课程封面：缩放定律案例研究与实践细节

![Slide 01：Lecture 11 封面 — Scaling 案例研究与实践细节](/assets/slides/lec11/slide-01.jpg)

**Stanford CS336 — Lecture 11：缩放定律：案例研究与实践细节（Scaling — Case Study and Details）**。

本讲从理论框架转向大规模预训练的真实工程实践，逐一审视前沿大语言模型团队如何开展缩放实验、调节尺度敏感超参数并控制拟合算力成本。

### Slide 02 · 今日核心动机：语言模型缩放与超参调优的最佳实践

![Slide 02：今日核心动机 — 语言模型缩放与超参数调优的最佳实践](/assets/slides/lec11/slide-02.jpg)

核心问题：**语言模型缩放（Scaling）与超参数调优的最佳实践是什么？**

本讲围绕三个关键工程问题展开：

- **Chinchilla 的缩放方法在实践中真的有效吗？**
- **在训练和拟合这些缩放定律时，能否节省算力开销？**
- **我们是否应该选择特定的架构或参数化方式（Parametrizations），使模型能够平滑、稳定地缩放？**

### Slide 03 · 实践中的缩放定律演进（2022–2026）

![Slide 03：2022 年 Chinchilla 之后的前沿大模型缩放技术报告谱系](/assets/slides/lec11/slide-03.jpg)

此前课堂中讨论过包含完整缩放细节的最新模型还停留在 **2022 年** 的 DeepMind Chinchilla 论文（*Training Compute-Optimal Large Language Models*，Hoffmann 等人）。那么近年来（2024–2026）工业界有哪些公开了缩放实践的代表性工作？

本页展示了六篇标志性技术报告：

- **2024 年**：
  - **DeepSeek LLM**：*Scaling Open-Source Language Models with Longtermism*（DeepSeek 团队）
  - **MiniCPM**：*Unveiling the Potential of Small Language Models with Scalable Training Strategies*（清华大学计算机系 & 面壁智能）
  - **Llama 3**：*The Llama 3 Herd of Models*（Meta Llama 团队）
  - **Hunyuan-Large**：*An Open-Source MoE Model with 52 Billion Activated Parameters by Tencent*（腾讯混元团队）
- **2025 年**：
  - **MiniMax-01**：*Scaling Foundation Models with Lightning Attention*（MiniMax 团队）
- **2026 年**：
  - **Kimi K2**：*Kimi K2: Open Agentic Intelligence*（Kimi 团队）

### Slide 04 · 初始化、优化器与超参数的尺度敏感性

![Slide 04：初始化、优化器及学习率与批大小超参数的尺度敏感性](/assets/slides/lec11/slide-04.jpg)

**参数初始化、优化器选择以及各类超参数（尤其是学习率 LR 与批大小 Batch Size）都可能对模型尺度高度敏感（Scale Sensitive）**：

- **上方两张散点拟合图**（展示不同参数量 $N \in \{59\text{M}, 119\text{M}, 214\text{M}, 268\text{M}, 429\text{M}, 536\text{M}, 1\text{B}\}$ 随训练数据量 $D$ 变化的规律）：
  - **左上图（Learning Rate vs. $D$）**：在固定参数量 $N$ 时，最优学习率随数据量 $D$ 增大呈幂律上升；而在固定数据量 $D$ 时，参数量 $N$ 越大，最优学习率显著下降，各参数量形成一簇近似平行的对数线性带。
  - **右上图（Batch Size vs. $D$）**：不同参数量 $N$ 的最优批大小几乎完全坍缩到同一条关于数据量 $D$ 的幂律直线上，表明最优批大小主要由数据规模决定。
- **下方三张优化器缩放对比图**（在 C4/EN 上对比 `AdamW`、`NAdamW`、`Muon` 与 `SOAP`）：
  - **左下图（1.2B 模型损失 vs. Chinchilla 倍率 $1\times \sim 8\times$）** 与 **右下图（300M 模型损失 vs. Chinchilla 倍率 $1\times \sim 16\times$）**：矩阵类优化器（Muon、SOAP）的损失曲线持续低于标量类优化器（AdamW、NAdamW）。
  - **中下图（1.2B 模型 $D_{\text{AdamW}}$ vs. $D_{\text{Optimizer}}$ 等效算力/数据加速比）**：横轴为目标优化器消耗的 Tokens / Chinchilla，纵轴为 AdamW 达到同等损失所需的 Tokens / Chinchilla，阴影带分别标示 $1.0\text{--}1.2\times$、$1.2\text{--}1.3\times$ 与 $1.3\text{--}1.4\times$ 加速区间，可见优化器收益随训练规模存在显著变化。

### Slide 05 · 公开缩放配方深度剖析路线图

![Slide 05：两大公开详细缩放配方案例 — MiniCPM 与 DeepSeek](/assets/slides/lec11/slide-05.jpg)

接下来我们将深入剖析两个公开了完整、细致缩放配方的代表性工作：

1. **MiniCPM**：*MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*（清华大学 & 面壁智能）。核心路线为 $\mu$P 参数化 + WSD 学习率调度 + Chinchilla Method 1/3。
2. **DeepSeek**：*DeepSeek LLM: Scaling Open-Source Language Models with Longtermism*（DeepSeek）。核心路线为直接经验拟合批大小/学习率缩放律 + Multi-step（类 WSD）调度 + Chinchilla Method 2（IsoFLOP）。

---

## 二、案例研究 1：MiniCPM 缩放配方（Slides 06–18）

### Slide 06 · MiniCPM 概览：面向小语言模型的可扩展训练策略

![Slide 06：MiniCPM 论文封面与核心定位](/assets/slides/lec11/slide-06.jpg)

**MiniCPM**（2024）是由清华大学自然语言处理实验室（THUNLP）与面壁智能（ModelBest）发布的高性能小参数语言模型系列。

- 开展了极为细致、广泛的缩放律实验计算，并结合 **$\mu$P**（最大更新参数化）来稳定和简化跨尺度缩放。
- 即使在 2024 年也并非绝对意义上的“SOTA”旗舰大模型，但其在缩放方法论与工程实践上提供了极具价值的经验与启示。

### Slide 07 · MiniCPM 基准评测表现

![Slide 07：MiniCPM-1.2B 与 2.4B 在主流基准上的完整评测对比表](/assets/slides/lec11/slide-07.jpg)

MiniCPM 为 1B–2.5B 参数量级的高性能小语言模型，超越了绝大多数 2B 级别开源模型，并在多项基准上追平许多主流 7B 模型。幻灯片完整评测对比表如下：

| 模型 | C-Eval | CMMLU | MMLU | HumanEval | MBPP | GSM8K | MATH |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Llama2-7B | 32.42 | 31.11 | 44.32 | 12.20 | 27.17 | 13.57 | 1.80 |
| Qwen-7B | 58.96 | 60.35 | 57.65 | 17.07 | 42.15 | 41.24 | 5.34 |
| Deepseek-7B | 42.82 | 44.45 | 47.82 | 20.12 | 41.45 | 15.85 | 1.53 |
| Mistral-7B | 46.12 | 42.96 | 62.69 | 27.44 | 45.20 | 33.13 | 5.00 |
| Gemma-7B | 42.57 | 44.20 | 60.83 | 38.41 | 50.12 | 47.31 | 6.18 |
| Llama2-13B | 37.32 | 37.06 | 54.71 | 17.07 | 32.55 | 21.15 | 2.25 |
| MPT-30B | 29.34 | 32.09 | 46.56 | 21.95 | 35.36 | 10.31 | 1.56 |
| Falcon-40B | 40.29 | 41.57 | 53.53 | 24.39 | 36.53 | 22.44 | 1.92 |
| TinyLlama-1.1B | 25.02 | 24.03 | 24.3 | 6.71 | 19.91 | 2.27 | 0.74 |
| Qwen-1.8B | 49.81 | 45.32 | 43.37 | 7.93 | 17.8 | 19.26 | 2.42 |
| Qwen1.5-1.8B | **55.00** | 50.85 | 43.81 | 5.49 | 24.82 | 26.16 | 3.25 |
| Gemini Nano-3B | - | - | - | - | 27.20 | 22.80 | - |
| StableLM-Zephyr-3B | 30.34 | 30.89 | 45.90 | 35.37 | 31.85 | 52.54 | 12.12 |
| Phi-2(2B) | 23.37 | 24.18 | 52.66 | 47.56 | **55.04** | **57.16** | 3.50 |
| Gemma-2B | 29.26 | 28.56 | 38.49 | 24.39 | 29.74 | 16.83 | 3.34 |
| **MiniCPM-1.2B** | 49.14 | 46.81 | 49.63 | 44.51 | 32.75 | 31.77 | 10.60 |
| **MiniCPM-2.4B** | 51.13 | **51.07** | **53.46** | **50.00** | 47.31 | 53.83 | **10.24** |

### Slide 08 · 技术 1：引入 μP 稳定缩放过程

![Slide 08：MiniCPM 应用张量程序与 μP 技术的具体操作表（Table 7）](/assets/slides/lec11/slide-08.jpg)

MiniCPM 在基线模型上调优得到的超参数配置为：`scale_emb = 12`、`scale_depth = 1.4`、`init_std = 0.1`、`lr = 0.01`。

表 7（**Table 7: List of operations used when applying tensor program techniques**）列出了应用张量程序（Tensor Program / $\mu$P）技术时的五项具体操作：

| 操作名称（Name） | 具体操作（Specific Operation） |
| :--- | :--- |
| **Embedding Output Scaling**（词嵌入输出缩放） | 将 Embedding 层的输出乘以系数 $\text{scale\_emb}$ |
| **Residual Connection Scaling**（残差连接缩放） | 将每一层中每个残差连接的增量缩放为原来的 $\text{scale\_depth} / \sqrt{\text{num\_layers}}$ |
| **Initialization of Tensors**（张量初始化） | 将每个二维张量参数的初始化标准差设为 $\text{init\_std} / \sqrt{d_m / d_{\text{base}}}$，其余参数初始化标准差设为 $0.1$ |
| **Learning Rate Scaling of Tensors**（张量学习率缩放） | 将每个二维张量参数的学习率调整为其他部分学习率（或全局基础学习率）的 $1 / (d_m / d_{\text{base}})$ 倍 |
| **LM Head Scaling**（语言模型输出头缩放） | 将输出 logits 缩放为原始值的 $1 / (d_m / d_{\text{base}})$ 倍 |

### Slide 09 · MiniCPM 缩放配方与模型尺寸梯度

![Slide 09：MiniCPM 固定纵横比的缩放实验模型配置表（9M 至 0.5B）](/assets/slides/lec11/slide-09.jpg)

MiniCPM 的整体缩放策略：**采用 $\mu$P 进行初始化与参数化，固定模型纵横比（Aspect Ratio），等比例放大整体模型规模**。

实验阶段所构建的 7 档模型配置表：

| 模型名称（Name） | 参数量 $N$（B） | 隐藏维度 $d_m$ | 前馈维度 $d_{ff}$ | 注意力头维度 $d_h$ | 注意力头数 $n_h$ | 层数 $L$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 9M | 0.009 | 320 | 800 | 64 | 5 | 8 |
| 30M | 0.036 | 512 | 1280 | 64 | 8 | 12 |
| 70M | 0.066 | 640 | 1600 | 64 | 10 | 14 |
| 0.1B | 0.109 | 768 | 1920 | 64 | 12 | 16 |
| 0.17B | 0.166 | 896 | 2240 | 64 | 14 | 18 |
| 0.2B | 0.241 | 1024 | 2560 | 64 | 16 | 20 |
| 0.5B | 0.499 | 1344 | 3360 | 64 | 21 | 24 |

关键注记：

- 表中最大的实验模型（0.5B）与最终实际训练的目标模型（2.4B）之间的规模跨度仅约 **$5\times$**（外推跨度相对可控）。
- 最优批大小（Batch Size）、学习率（LR）以及数据量-模型参数量比例（Token-to-Size Ratio）均直接通过缩放分析拟合得出。

### Slide 10 · 最优学习率验证：μP 下学习率是否保持稳定？

![Slide 10：MiniCPM 不同模型规模下的学习率与损失关系（Figure 3）](/assets/slides/lec11/slide-10.jpg)

根据 $\mu$P 理论，最优学习率在跨模型尺寸缩放时应当（大致）保持稳定。实际表现如何？

**图 3（Figure 3: Loss vs Learning Rate）** 展示了从 `0.04b`、`0.1b`、`0.3b`、`0.5b` 到 `2.1b` 五个规模模型在学习率 $10^{-3} \sim 10^{-1}$ 范围内的损失曲线：

- 应用张量程序（Tensor Program / $\mu$P）后，最优学习率的漂移变得极小：从 40M 放大到 2.1B（跨度超 $50\times$），所有模型的最低损失谷底均稳定落在 $\text{lr} \approx 10^{-2}$ 附近，且在 $[3 \times 10^{-3}, 3 \times 10^{-2}]$ 区间内形成宽阔平坦的低谷。
- 当学习率进一步增大超过 $3 \times 10^{-2}$ 后（接近 $6 \times 10^{-2} \sim 10^{-1}$），各规模模型的损失均同步陡增至 $6 \sim 8$ 发生发散。

### Slide 11 · 最优批大小探索：三档模型网格扫描

![Slide 11：9M、30M 与 170M 模型在不同批大小与处理 Token 数下的损失等值面](/assets/slides/lec11/slide-11.jpg)

图中展示了三档模型规模（**9M** / `0009b`、**30M** / `003b`、**170M** / `017b`）的损失热力轮廓，以**批大小（Batch Size）为横轴 $x$**、**已处理数据量（Tokens Processed）为纵轴 $y$**、**颜色深度表示损失值（Loss）**（从浅黄高损失渐变至深紫低损失）：

- **每一列纵向散点**代表单条固定批大小的完整训练轨迹（批大小不变，随着训练推进消耗更多 Token）。
- **红色折线**连接每个纵轴 $y$ 值（固定数据预算）下的最低损失点——即该“模型规模 / 数据量”组合所对应的**最优批大小（Optimal Batch Size）**。
- 三幅图共同显示：随着已处理 Token 数增加（损失不断降低），红色最优批大小轨迹持续向右上方移动，即需要逐步增大批大小。

### Slide 12 · 最优批大小缩放律拟合

![Slide 12：最优批大小与最终损失的对数线性回归（Kaplan 2020 分析范式）](/assets/slides/lec11/slide-12.jpg)

随后可以沿用 **Kaplan（2020）** 的分析范式，在双对数坐标系下绘制最优批大小（Batch Size）与最终损失（Loss）的关系曲线：

- 图中蓝色虚线为实测最优批大小轨迹，黄色直线为线性回归拟合结果，拟合方程为：

$$\log(\text{BS}) = -6.24 \cdot \log(L) + 20.91$$

- 趋势非常清晰干净：随着训练损失 $L$ 降低，最优批大小按 **幂律**（多项式关系）稳步增大（当 $L$ 从约 $5.4$ 降至 $3.3$ 时，最优批大小从不足 $5 \times 10^4$ 升至近 $6 \times 10^5$）。

### Slide 13 · 悬而未决的核心难题：模型规模与数据量的权衡及 Cosine 调度开销

![Slide 13：Chinchilla 实验中不同 Cosine 周期长度的训练与 C4 验证损失对比](/assets/slides/lec11/slide-13.jpg)

接下来剩下的核心问题是：**模型规模（Model Size）与数据量（Data）之间的最优权衡**。

- 来自 Chinchilla 论文的关键教训（见图中 6 张子图）：为了准确拟合缩放定律，必须针对每个目标训练步数**从头训练完整个 Cosine 周期（Train from scratch）**，而不能简单地对一条长周期曲线做早停（Early Stop）。
- 图中对比了 Cosine 周期长度为实际评估步数的 $1.0\times$、$1.1\times$、$1.25\times$、$1.5\times$、$2.0\times$ 与 $5.0\times$ 时的学习率曲线（左列）、训练损失（中列）和 C4 验证损失（右列），上下两行分别对应约 8M 序列与 13M 序列两种总训练预算：周期设置过长（如 $2.0\times$、$5.0\times$）导致学习率尚未充分衰减，在相同步数下的训练与验证损失明显劣于恰好完成退火的 $1.0\times$ 曲线。
- 这使得沿着数据轴扫描 $n$ 个断点来拟合缩放定律的计算复杂度从 **$O(n)$ 膨胀到了 $O(n^2)$**。我们能否规避这一高昂开销？

### Slide 14 · MiniCPM 的（部分）解法：WSD 学习率调度器

![Slide 14：WSD 学习率调度与 Cosine 调度对比（Figure 15）及论文原段说明](/assets/slides/lec11/slide-14.jpg)

MiniCPM 给出的（部分）解决方案是 **WSD（Warmup-Stable-Decay）学习率调度器**：不再采用单一 Cosine 曲线，而是将学习率划分为 **预热**（Warmup）、**稳定**（Stable）和 **衰减**（Decay）三个阶段。

- **左图（Figure 15）**：直观对比了 `Cosine(40N)`（橙线）与 `WSD(40N, 4N)`（绿线）、`WSD(80N, 8N)`（棕线）。不同终止步数的 WSD 调度完全共享同一段平稳的高学习率训练阶段（Stable Stage），仅在最后分叉进入快速退火衰减。
- **右侧论文原段核心内容**：
  - 引入 WSD 调度器后，可以用**线性计算成本 $O(mC)$** 探索缩放定律。由于从 Stable 阶段任意步数的 Checkpoint 出发执行退火，都能达到与完整 Cosine 调度相当的最优损失，因此无需针对不同数据量从头重训即可精确测量各断点的最优缩放性质，大幅提升沿数据轴测量的效率。
  - 具体实验设计：在 0.04B 至 2B 范围内训练 6 档规模的小语言模型（SLMs），每个模型在 Stable 阶段分别从 $10N$ 到 $60N$ 数据量处的 6 个 Checkpoint 分叉退火，得到最终模型；在 5 个留出（Held-out）验证集上评估最终损失，并参照 Achiam 等人（2023）的做法，按**字节数（Bytes）而非 Token 数**取平均损失，以便跨不同 Tokenizer 比较。
- **核心优势**：进行 Chinchilla 风格缩放分析时，只需从 Stable 阶段的 Checkpoint 分叉续训并执行退火即可。

### Slide 15 · WSD 学习率在 MiniCPM 中的实证效果

![Slide 15：MiniCPM 在 C4 上的 WSD 与 Cosine 损失曲线对比](/assets/slides/lec11/slide-15.jpg)

WSD 调度在 MiniCPM 中的实际表现非常出色：

- 在 **Stable 阶段**，损失下降相对缓慢（明显高于同期正在持续退火的 `Cosine(80N)` 橙色曲线）；
- 但一旦进入 **Decay 阶段**（衰减阶段约占总训练量的 **$10\%$**），损失会迅速断崖式下降：
  - 图中对比了 6 条 WSD 曲线——衰减长度分别为 $2N$ 的 `WSD(40N,2N)`、`WSD(60N,2N)`、`WSD(80N,2N)` 与衰减长度为 $10\%$ 的 `WSD(40N,4N)`、`WSD(60N,6N)`、`WSD(80N,8N)`。
  - 当衰减期占 $10\%$ 时（如 `WSD(80N,8N)` 在 $80N$ 处），最终 C4 损失不仅追平，甚至略低于跑完完整周期的 `Cosine(80N)`；而衰减过短（仅 $2N$）时退火不充分，终点损失略高。

### Slide 16 · 基于 WSD 的 Chinchilla 风格缩放分析

![Slide 16：MiniCPM 的联合损失拟合公式（Eq. 2）与最优参数数据比推导（Eq. 3）](/assets/slides/lec11/slide-16.jpg)

有了 WSD 学习率调度作为低成本采样工具后，就可以寻找最优的**数据量-模型规模比例**。

图中节选了 MiniCPM 论文中的拟合公式：参照 Hoffmann 等人（2022），使用 `scipy.optimize.curve_fit` 对模型参数量 $N$ 与数据量 $D$ 联合拟合损失函数：

$$L(N, D) = C_N N^{-\alpha} + C_D D^{-\beta} + L_0 \tag{2}$$

在固定算力预算 $C = 6ND$（Rae 等人，2021）约束下，最优模型规模 $N_{\text{opt}}$ 与最优数据规模 $D_{\text{opt}}$ 之比满足：

$$\frac{N_{\text{opt}}}{D_{\text{opt}}} = K^2 \left(\frac{C}{6}\right)^{\eta} \tag{3}$$

MiniCPM 作者在分析中采用了 **Chinchilla 方法 1（下包络线法，Lower Envelope）** 与 **方法 3（联合曲线拟合，Joint Fit）**。

### Slide 17 · Chinchilla 方法 1：不同评测集上的算力-损失包络线

![Slide 17：Code、English（Wikihow）与 Chinese（Wikihow）上的真实损失随算力变化曲线](/assets/slides/lec11/slide-17.jpg)

图中展示了三个留出验证集——**Code**、**English（Wikihow）** 与 **Chinese（Wikihow）**——上的真实损失随计算量变化曲线（Real Loss w.r.t. Compute，双对数坐标，横轴跨度从 $10^{-1}$ 到 $10^3$）：

- 不同颜色的线段代表不同参数量级的模型；每条线段本身是同一模型在不同数据量断点退火后的损失轨迹。
- 整体趋势相当清晰（尽管在双对数坐标下未必是严格直线）。
- 从各条彩色线段较陡峭的下降斜率以及相邻模型之间的衔接方式可以看出：**实验表明数据量增加带来的边际收益递减相对较慢**（即给单个小模型喂更多数据仍能持续获得可观的损失下降）。

### Slide 18 · Chinchilla 方法 3：联合拟合与极高的数据-模型比

![Slide 18：Ultratext 验证集上的联合拟合等高线图与拟合参数](/assets/slides/lec11/slide-18.jpg)

MiniCPM 的主要缩放建模方式是 **方法 3（联合拟合，Joint Fit）**。图中展示了在 **Ultratext** 数据集上的等高线热力图：

- 横轴为非嵌入参数量（Non-embedding Parameters，单位 $10^9$），纵轴为训练计算量（Compute，单位 $10^{18}$ FLOPs），黑色圆点为 6 档模型各 6 个数据量断点的实际采样位置，色条为拟合损失值（$0.34 \sim 3.37$）。
- 拟合得到的具体损失公式与最优比例参数标注在图中：

$$L(N, D) = \frac{7.54 \times 10^{-2}}{N^{0.30}} + \frac{2.92 \times 10^{-1}}{D^{0.30}} + 0.25$$

$$K^2 = 0.01, \qquad \eta = -0.00, \qquad \left.\frac{D_{\text{opt}}}{N_{\text{opt}}}\right|_{C = 10^{21}} = 95.60$$

- **核心发现**：MiniCPM 拟合出的计算最优数据-参数比高达约 **$95.6 : 1$**（在全套验证集上更高达约 $192 : 1$），远高于 Chinchilla 经典的 $20 : 1$。这与高质量数据配比、较小的模型基线以及极低的 $\eta \approx 0$ 共同促成了“小模型大语料”的高效训练范式。

---

## 三、案例研究 2：DeepSeek 缩放配方（Slides 19–24）

### Slide 19 · DeepSeek 概览

![Slide 19：DeepSeek LLM 论文封面与模型规模简介](/assets/slides/lec11/slide-19.jpg)

**DeepSeek LLM**（2024，*Scaling Open-Source Language Models with Longtermism*）是另一项进行了极为严谨缩放分析的代表性开源语言模型工作。

- 发布 **7B** 与 **67B** 两档参数规模的模型；
- 相较于同期其他开源语言模型，整体性能表现优异。

### Slide 20 · DeepSeek 缩放策略：直接经验估计批大小与学习率

![Slide 20：DeepSeek 在 1e17 与 1e20 FLOPs 下的批大小与学习率二维网格搜索热力图](/assets/slides/lec11/slide-20.jpg)

**DeepSeek 的缩放策略**：完全**不使用 $\mu$P**，而是通过网格搜索直接经验估计最优批大小（Batch Size）与学习率（LR）。

- **论文原段说明**：团队首先在 $1\text{e}17$ FLOPs 的小算力预算下，针对特定模型规模（$177\text{M}$ FLOPs/token）对批大小和学习率进行二维网格搜索，结果如图 2(a) 所示。实验表明，在相当宽广的批大小和学习率组合区间内，泛化误差均保持稳定——这意味着存在一片宽阔的“近优超参数高原”。
- **热力图对比**：
  - **图 (a) $1\text{e}17$ FLOPs（$177\text{M}$ FLOPs/token）**：纵轴批大小 $2^{15} \sim 2^{20}$ Tokens，横轴学习率 $2^{-10.5} \sim 2^{-7.75}$。最低损失（浅黄色区域，约 $3.68 \sim 3.72$）分布在批大小 $2^{16.5} \sim 2^{18}$、学习率 $2^{-9.5} \sim 2^{-8}$ 的宽阔区域；当批大小过大（$2^{20}$）时损失急剧恶化至 $5.0$ 以上。
  - **图 (b) $1\text{e}20$ FLOPs（$2.94\text{B}$ FLOPs/token）**：纵轴批大小 $2^{19} \sim 2^{23.5}$ Tokens，横轴学习率 $2^{-11.25} \sim 2^{-8.5}$。红色五角星标出了由缩放律公式外推预测的 `Optimal Hyperparameters Fitted` 位置（批大小 $\approx 2^{20}$，学习率 $\approx 2^{-10}$），精准落入浅黄色全局最优区（损失 $\approx 2.474 \sim 2.484$）。

### Slide 21 · 学习率与批大小的缩放定律分析

![Slide 21：DeepSeek 最优批大小与最优学习率随非嵌入训练 FLOPs 的幂律拟合](/assets/slides/lec11/slide-21.jpg)

做法：运行大量小规模实验，收集所有泛化误差处于最小值 **$0.25\%$ 以内** 的“近优（Near-Optimal）”超参数点，将其对非嵌入训练计算量 $C$（Non-Embedding Training FLOPs）进行幂律回归，得到公式 (1)：

$$\eta_{\text{opt}} = 0.3118 \cdot C^{-0.1250}$$

$$B_{\text{opt}} = 0.2920 \cdot C^{0.3271} \tag{1}$$

- **图 (a) 批大小缩放曲线（Batch size scaling curve）**：从 $10^{17}$ 到 $10^{20}$ FLOPs 的小规模灰点紧贴幂律虚线，外推到 $10^{23} \sim 10^{24}$ FLOPs 时，预测 **7B MHA（2T Token）** 最优批大小为 `9.2M` Tokens、**67B GQA（2T Token）** 为 `19.7M` Tokens（深蓝色五角星）。
- **图 (b) 学习率缩放曲线（Learning rate scaling curve）**：小规模实验的近优学习率离散分布在 $10^{-3} \sim 3 \times 10^{-3}$ 之间（呈几条横向离散网格带），外推预测 **7B** 为 `4.2e-04`、**67B** 为 `3.2e-04`。
- **课堂批判性评注**：相较于批大小那条非常干净的拟合线，**学习率的幂律拟合看上去有点存疑（a bit questionable）**——因为小尺度样本的纵向方差极宽、跨度小，斜率估计的置信区间很宽。

### Slide 22 · 面向 Chinchilla 分析的 Multi-step（类 WSD）学习率调度

![Slide 22：DeepSeek 的多阶段学习率调度器及其与 Cosine 调度的损失对比](/assets/slides/lec11/slide-22.jpg)

DeepSeek 采用了 **类 WSD 的多阶段（Multi-step）学习率调度器**：快速预热 + 两段各占 $10\%$ 的阶梯衰减。

- **论文原段详述**：预训练期间使用多阶段学习率调度器替代常规 Cosine 调度。具体而言，模型经 **2000 步 warmup** 达到最大学习率；处理完 **$80\%$** 训练 Token 后学习率降至最大值的 **$31.6\%$**（即 $10^{-0.5}$）；处理完 **$90\%$** 训练 Token 后进一步降至最大值的 **$10\%$**。训练全程梯度裁剪（Gradient Clipping）设为 `1.0`。
- **图 (a) Multi-step vs. Cosine 衰减对比**：蓝色曲线（`80% + 10% + 10%`）在 $20\text{B} \sim 80\text{B}$ Token 期间损失略高于橙色 Cosine 曲线，但在 $80\text{B}$ 和 $90\text{B}$ 两次阶梯下降后迅速追平，终点损失与 Cosine 基本一致。
- **图 (b) 不同阶段比例对比**：对比 `80% + 10% + 10%`（蓝）、`70% + 15% + 15%`（橙）与 `60% + 20% + 20%`（绿），可见三者在 $100\text{B}$ Token 终点处收敛到几乎相同的损失。
- **结论**：这种分段调度在复用前半段训练计算（降低缩放律扫描成本）的同时，**整体性能基本匹配 Cosine 学习率调度**。

### Slide 23 · 模型规模与数据量权衡：Chinchilla 方法 2（IsoFLOP）

![Slide 23：DeepSeek 的 IsoFLOP 曲线、最优模型规模缩放与最优数据规模缩放](/assets/slides/lec11/slide-23.jpg)

在超参数与调度器就绪后，DeepSeek 直接采用标准的 **Chinchilla 方法 2（IsoFLOP 分析）** 确定模型规模与数据量的权衡（注意 DeepSeek 使用**每 Token 非嵌入计算量 $M$** 替代简单参数量 $N$，并定义总算力 $C = MD$，评估指标为验证集上的 Bits-per-Byte）：

- **图 (a) IsoFLOP 曲线**：覆盖 $1\text{e}17$ 至 $3\text{e}20$ 共 8 档算力预算，每档固定算力下扫描不同模型计算规模 $M$（Non-Embedding FLOPs/Token），用二次抛物线拟合出每条 U 形曲线的谷底。
- **图 (b) 最优模型缩放（Optimal model scaling）**：将 8 个谷底对应的最优 $M$ 对总算力 $C = MD$ 做双对数线性拟合；外推至 $C = 4.5 \times 10^{23}$ FLOPs 时，预测 **DeepSeek LLM 67B** 的最优规模对应 $M = 4.3 \times 10^{11}$ FLOPs/Token。
- **图 (c) 最优数据缩放（Optimal data scaling）**：同理将最优数据量 $D$ 对总算力 $C = MD$ 拟合；在 $C = 4.5 \times 10^{23}$ FLOPs 处，最优数据量为 $1.04 \times 10^{12}$ Tokens（约 $1.04\text{T}$ Tokens）。

### Slide 24 · 缩放定律准确预测最终大模型损失

![Slide 24：DeepSeek 性能缩放曲线与 7B/67B 实测结果外推验证（Figure 5）](/assets/slides/lec11/slide-24.jpg)

拟合出的缩放模型（总体上）能够非常准确地预测最终大模型的验证损失。

- **论文原段与图 5（Figure 5: Performance scaling curve）**：
  - 横轴为训练算力 $C = MD$（从 $10^{16}$ 到 $10^{25}$ FLOPs），纵轴为验证集上的 **Bits-per-Byte**。
  - 灰色圆点为 $10^{17} \sim 3 \times 10^{20}$ FLOPs 范围内的小模型实验数据，虚线为基于小模型拟合的幂律外推曲线。
  - 跨越近 4 个数量级算力外推至 $10^{23} \sim 10^{24}$ FLOPs 后，实际训练完成的 **DeepSeek LLM 7B MHA（2T Token）** 与 **67B GQA（2T Token）** 两颗蓝色五角星几乎严丝合缝地落在预测曲线上，验证了小规模实验预测大规模泛化误差的有效性。

---

## 四、前沿模型缩放实践横向对比（Slides 25–30）

### Slide 25 · 其他前沿模型：Qwen 2.5 与 Qwen 3 缩放实践

![Slide 25：Qwen 2.5 与 Qwen 3 技术报告中关于超参数缩放律的原文节选](/assets/slides/lec11/slide-25.jpg)

**Qwen 2.5 —— 批大小与超参数缩放拟合**（节选自第 3.2 节 *Scaling Law for Hyper-parameters*）：

- 基于 Qwen 2.5 预训练数据建立超参数缩放定律。与以往主要用缩放律确定固定算力下最优模型尺寸的工作不同，Qwen 团队利用缩放律跨架构确定**密集（Dense）模型与 MoE 模型**的关键训练超参数——批大小 $B$ 与学习率 $\mu$。
- 系统研究了最优学习率 $\mu_{\text{opt}}$、最优批大小 $B_{\text{opt}}$ 与模型规模 $N$ 及预训练数据规模 $D$ 的关系：实验覆盖参数量 $44\text{M} \sim 14\text{B}$ 的密集模型、激活参数量 $44\text{M} \sim 1\text{B}$ 的 MoE 模型，训练数据跨度从 $0.8\text{B}$ 到 $600\text{B}$ Tokens。基于最优超参预测，进一步将最终损失建模为模型架构与训练数据规模的函数。
- 此外，团队还用缩放律预测和对比不同参数量配置下 MoE 与密集模型的性能，指导 MoE 激活参数与总参数的联合调优，使 MoE 变体达到与特定密集模型（如 Qwen2.5-72B、Qwen2.5-14B）持平的效果。

**Qwen 3 —— 类似的学习率与批大小缩放**：

- 沿用 Qwen 2.5 的方法论，针对预训练的**三个阶段**分别开发最优超参数（如学习率调度器与批大小）的缩放律预测模型。通过大量实验系统刻画模型架构、训练数据、训练阶段与最优超参数之间的关系，最终为每个 Dense 与 MoE 模型自动设定预测的最优学习率和批大小策略。

### Slide 26 · Kimi K2：面向 MoE 的稀疏度缩放定律

![Slide 26：Kimi K2 稀疏度缩放定律（Figure 5）与注意力头数缩放曲线（Figure 6）](/assets/slides/lec11/slide-26.jpg)

近年来大量 MoE 论文专门研究**稀疏度缩放定律（Sparsity Scaling Law）**，以确定最优专家稀疏度水平。

- **Kimi K2 原文核心结论（Sparsity Scaling Law）**：
  - 为使用 **Muon** 优化器的 MoE 模型家族建立了稀疏度缩放定律。**稀疏度（Sparsity）** 定义为**总专家数与激活专家数之比**。
  - 在严格控制的小规模实验中观察到：在固定激活参数量（即恒定 FLOPs）条件下，增加总专家数（提高稀疏度）会持续降低训练与验证损失，从而提升模型整体性能（见图 5）。
  - 具体数值：在计算最优稀疏度缩放定律下，要达到相同的验证损失 `1.5`，**稀疏度 48** 相比稀疏度 8、16、32 分别节省 **$1.69\times$**、**$1.39\times$** 与 **$1.15\times$** 的 FLOPs。
  - 工程权衡：更高稀疏度虽能带来更优性能，但也显著推高分布式基础设施与通信复杂度。为平衡性能与成本，Kimi K2 最终选定**稀疏度 48**，每次前向传播从 **384 个专家中激活 8 个**。
- **图 5（Figure 5: Sparsity Scaling Law）**：固定激活专家数为 8、共享专家数为 1，通过改变总专家数构造稀疏度 8、16、32、48、64 五组 IsoFLOP 曲线；稀疏度越高，包络线整体越低。
- **图 6（Figure 6: 注意力头数缩放曲线）**：对比“注意力头数等于层数”与“注意力头数翻倍”的模型在 $1.2\text{e}20 \sim 9.0\text{e}20$ FLOPs 四档算力下的验证损失；将注意力头数翻倍可带来约 **$0.5\%$ 至 $1.2\%$** 的验证损失下降。

### Slide 27 · Hunyuan-Large（2024）：面向 MoE 激活参数的 IsoFLOP 缩放定律

![Slide 27：腾讯混元 Large 的 MoE 激活参数 IsoFLOP 曲线与最优激活参数缩放拟合（Figure 3）](/assets/slides/lec11/slide-27.jpg)

腾讯混元 **Hunyuan-Large**（2024）同样采用了 **IsoFLOP 风格缩放**，但此次研究对象是 **MoE 模型的激活参数量（Activated Parameters）**：

- **左图（Figure 3 左）**：覆盖 $5.0\text{e}18$ 到 $9.5\text{e}19$ 共 9 档算力预算，横轴为激活参数量（$10^7 \sim 10^9$），纵轴为训练损失，利用二次多项式拟合出各算力桶的最优激活参数量谷底。
- **右图（Figure 3 右）**：将各算力预算下的最优激活参数量对 $\text{FLOPs}_{\min}$ 做双对数线性外推（红色虚线）；在目标大算力预算（约 $3 \times 10^{24}$ FLOPs）处，预测最优激活参数量为 **$58.1\text{B}$**（绿色参考线；最终 Hunyuan-Large 采用 52B 激活参数）。
- **核心比例结论**：MoE 的最优**数据量与激活参数量之比**高达 **$96 : 1$**。

### Slide 28 · LLaMA 3（2024）：IsoFLOP 缩放与下游任务性能预测

![Slide 28：LLaMA 3 的 IsoFLOP 曲线（Figure 2）及算力到下游任务准确率的双阶段映射](/assets/slides/lec11/slide-28.jpg)

Meta **LLaMA 3**（2024）的缩放律体系包含两个关键环节：

1. **IsoFLOP 风格缩放（左图 Figure 2）**：
   - 算力预算横跨 **$6 \times 10^{18}$ 至 $10^{22}$ FLOPs** 共 10 档；横轴为训练 Token 数（$10^{10} \sim 10^{12}$），纵轴为留出验证集上的负对数似然损失（Negative Log-Likelihood）。
   - 在每个算力尺度上用二次多项式拟合 U 形曲线并提取谷底（紫色菱形），得出计算最优数据-参数比约为 **$39 : 1$**。
2. **算力到下游任务的缩放预测（右两图，Compute-to-downstream scaling）**：
   - **中图（Compute $\to$ Normalized NLL per Char）**：先用幂律将训练算力（$10^{20} \sim 10^{25}$ FLOPs）映射到下游基准正确答案的归一化字符级负对数似然（Normalized NLL per Char），小模型（紫色菱形）的线性外推非常精准地预测了 **Llama 3 405B**（蓝色方块 vs. 蓝色三角预测值）。
   - **右图（Normalized NLL per Char $\to$ Accuracy）**：再结合缩放律小模型（紫菱形）与 Llama 2 系列（橙圆点）拟合一条 Sigmoid 映射曲线，将 NLL 转化为下游任务准确率（Accuracy），成功在正式训练前高精度预测了 **Llama 3 405B** 的下游基准分数。

### Slide 29 · MiniMax-01（2025）：架构对比缩放律与 Chinchilla 方法 1

![Slide 29：MiniMax-01 对比 Softmax、Lightning 与 Hybrid-lightning 三种注意力架构的缩放律（Figure 6）](/assets/slides/lec11/slide-29.jpg)

**MiniMax-01**（2025）将 **架构选择缩放律（Architecture Scaling Laws）** 与 **Chinchilla 方法 1（下包络线法）** 相结合，用于指导核心注意力机制的架构决策。

**图 6（Figure 6: Summary of Scaling Laws）** 对比了三种架构——**Softmax Attention**（浅黄）、**Lightning Attention**（浅紫）与 **Hybrid-lightning**（红橙）——在 $70\text{M}$ 至 $7\text{B}$ 参数范围内的表现（横轴均为算力 `PFLOP/s-days`，跨度 $10^{-2} \sim 10^3$）：

- **左图（Loss vs Compute）**：展示从 $70\text{M}$ 到 $7\text{B}$ 的全部训练曲线及其下包络线；`Hybrid-lightning` 的损失下包络持续低于纯 Softmax Attention，且在大算力区间保持优势。
- **中图（Model size vs Compute）** 与 **右图（Tokens vs Compute）**：根据给定算力预算推导出三种架构各自的最优模型参数量与最优训练 Token 数缩放曲线，为最终百亿/千亿级混合线性注意力模型选型提供定量依据。

### Slide 30 · 近期工业界缩放定律配方总览

![Slide 30：DeepSeek、MiniCPM 及 2024 年底以来各前沿模型缩放配方汇总](/assets/slides/lec11/slide-30.jpg)

将上述前沿模型的缩放配方归纳如下：

- **DeepSeek 配方**：
  - 假设大多数 Transformer 架构超参数对尺度不敏感（Scale-invariant）；
  - 针对 **批大小 / 学习率** 开展专门的缩放分析以确定最优缩放规律；
  - 用 **IsoFLOP 分析** 确定模型尺寸与数据量权衡；
    - 配合**分段线性/多阶段学习率调度**大幅降低 Chinchilla 缩放扫描成本。
- **MiniCPM 配方**：
  - 使用 **$\mu$P** 使 Transformer 内部参数与学习率对尺度保持不变；
  - 使用 **分段线性调度（WSD）** 高效采样，进而执行 **Chinchilla 方法 3（联合曲线拟合）**。
- **近期（2024 年底之后）但披露细节较少的模型**：
  - **Qwen**：学习率 / 批大小缩放律（但公开的具体公式与数据细节极少）；
  - **Kimi K2**：MoE 稀疏度缩放定律；
  - **LLaMA 3 / Hunyuan**：基本只披露了 IsoFLOP 曲线（缺少其他超参数缩放细节）；
  - **MiniMax**：面向架构选型与决策的缩放定律。

---

## 五、超参数缩放定律与优化器尺度依赖性（Slides 31–43）

### Slide 31 · 优化器缩放：为何选择与调优如此棘手？

![Slide 31：优化器选择、超参数调优与模型尺度的敏感性回顾](/assets/slides/lec11/slide-31.jpg)

优化器的选择与超参数调优往往既棘手又高度依赖模型尺度（Scale Sensitive）。本页重申了开篇的核心困惑：

- 上方两图：最优学习率同时受 $N$ 和 $D$ 影响，最优批大小主要受 $D$ 驱动；
- 下方三图：不同优化器（AdamW、NAdamW、Muon、SOAP）的相对损失差距与等效加速比会随模型规模（300M vs. 1.2B）与 Chinchilla 倍率变化。

核心问题：**我们究竟该如何为大规模预训练挑选并缩放优化器及其超参数？**

### Slide 32 · 阶跃星辰（StepFun）超参数缩放律系统研究

![Slide 32：StepFun 论文 Predictable Scale: Part I, Step Law 封面](/assets/slides/lec11/slide-32.jpg)

**StepFun 大规模缩放定律研究**：*Predictable Scale: Part I, Step Law — Optimal Hyperparameter Scaling Law in Large Language Model Pre-training*（Houyi Li、Wenzhen Zheng、Qiufeng Wang 等，阶跃星辰 StepFun、复旦大学、西安交通大学、旷视科技）。

- **核心问题**：随着模型与数据规模扩大，我们该如何精准设定学习率（LR）与批大小（Batch Size）？（即系统化地攻克 DeepSeek / Qwen 路线中的核心环节。）

### Slide 33 · 核心问题：学习率与批大小缩放率的函数形式之争

![Slide 33：七种主流超参数缩放定律的函数形式、适用性与相对误差对比表](/assets/slides/lec11/slide-33.jpg)

究竟哪些变量（$N$、$D$、$C$ 还是 $L$）和怎样的函数形式才是正确的？学术界与工业界存在多种不同观点：

- **临界批大小观点（OpenAI）**：将批大小建模为损失 $L$ 的函数；
- **算力幂律观点（DeepSeek）**：将学习率与批大小建模为总算力 $C$ 的幂函数；
- **……抑或是其他以 $(N, D)$ 为自变量的形式？**

幻灯片完整对比表如下（注意相对误差单位为千分号 `‰`）：

| 缩放定律名称（Name） | 跨数据配方（Data Recipe） | 跨模型稀疏度（Model Sparsity） | 学习率公式（Learning Rate） | 批大小公式（Batch Size） | 相对误差（Relative Error） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OpenAI Law [20] | ✗ | ✗ | $3.239 \times 10^{-3} - 1.395 \times 10^{-4}\log(N)$ | $2\text{e}18\,\mathcal{L}^{-4.76190}$ | $9.51\text{‰}$ |
| Microsoft Law [2] | ✗ | ✗ | $1.3192\text{e}^{-5}\,N^{-0.23} D^{-0.32}$ | - | $9.25\text{‰}$ |
| DeepSeek Law [6] | ✗ | ✗ | $0.3188\,C^{-0.1250}$ | $0.2920\,C^{0.3271}$ | $9.26\text{‰}$ |
| Porian Law [26] | ✗ | ✗ | $3.7\,N^{-0.36}$ | $0.7576\,N^{0.703}$ | $3.71\text{‰}$ |
| MiniCPM Law [18] | ✗ | ✗ | - | $2\text{e}18 / L^{6.24}$ | - |
| MeiTuan Law [36] | ✗ | ✓ | $\lambda \mathcal{L}^{-\alpha}$ | $\lambda_B \mathcal{L}^{-\alpha_B^{-1}}$ | - |
| **Ours (Step Law)** | **✓** | **✓** | **$1.79\,N^{-0.713} D^{0.307}$** | **$0.58\,D^{0.571}$** | **$0.94\text{‰}$** |

Step Law 将相对误差压低至 **$0.94\text{‰}$**，且同时泛化至不同数据配方与 MoE 稀疏模型。

### Slide 34 · Step Law 研究方法：纯经验网格测绘超参数空间

![Slide 34：Step Law 的损失等高线对比图及 18 组密集模型实验配置表（Table 5）](/assets/slides/lec11/slide-34.jpg)

方法论上与 DeepSeek 论文高度相似：**纯经验主义——通过大规模网格搜索训练大量模型，完整测绘出超参数空间中的损失地形**。

- **左图（批大小-学习率损失等高线图）**：横轴为 Learning Rate，纵轴为 Batch Size，等高线标示相对全局最优损失（红叉 `Global Minimum`）上升 $+0.125\%$、$+0.250\%$、$+0.500\%$、$+1.000\%$、$+2.000\%$ 的边界。
  - **Step Law（黄星）** 几乎与真实的全局最优点（红叉）完全重合（落在 $+0.125\%$ 核心圈内）；
  - **Porian Law（紫方）** 位于 $+0.500\%$ 圈附近；
  - **DeepSeek Law（青三角）** 落在 $+0.500\% \sim +1.000\%$ 之间；
  - **Microsoft Law（红虚线）** 与 **OpenAI Law（橙点划线）** 仅给出学习率预测，且明显偏左（接近 $+2.000\%$ 区域）。
- **右表（Table 5: Dense Model Configuration）**——全部 18 组密集模型实验配置：

| Model | $N$ | $D$ | $d_{\text{model}}$ | $d_{ff}$ | $N_{\text{head}}$ | $N_{\text{layer}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | $2.15 \times 10^8$ | $1.14 \times 10^{10}$ | 960 | 9368 | 15 | 7 |
| 2 | $4.29 \times 10^8$ | $5.00 \times 10^{10}$ | 1280 | 9472 | 10 | 10 |
| 3 | $2.68 \times 10^8$ | $8.00 \times 10^{10}$ | 1024 | 9552 | 16 | 8 |
| 4 | $4.29 \times 10^8$ | $8.00 \times 10^9$ | 1280 | 9472 | 10 | 10 |
| 5 | $1.07 \times 10^9$ | $2.00 \times 10^{10}$ | 2048 | 8192 | 16 | 16 |
| 6 | $5.37 \times 10^8$ | $1.00 \times 10^{10}$ | 1280 | 9048 | 10 | 13 |
| 7 | $2.15 \times 10^8$ | $4.00 \times 10^9$ | 960 | 9368 | 15 | 7 |
| 8 | $2.68 \times 10^8$ | $5.00 \times 10^9$ | 1024 | 9552 | 16 | 8 |
| 9 | $2.68 \times 10^8$ | $1.42 \times 10^{10}$ | 1024 | 9552 | 16 | 8 |
| 10 | $1.07 \times 10^9$ | $5.69 \times 10^{10}$ | 2048 | 8192 | 16 | 16 |
| 11 | $2.15 \times 10^8$ | $1.00 \times 10^{11}$ | 960 | 9368 | 15 | 7 |
| 12 | $4.29 \times 10^8$ | $2.27 \times 10^{10}$ | 1280 | 9472 | 10 | 10 |
| 13 | $5.37 \times 10^8$ | $2.84 \times 10^{10}$ | 1280 | 9048 | 10 | 13 |
| 14 | $2.15 \times 10^8$ | $2.00 \times 10^{10}$ | 960 | 9368 | 15 | 7 |
| 15 | $4.29 \times 10^8$ | $4.00 \times 10^{10}$ | 1280 | 9472 | 10 | 10 |
| 16 | $2.68 \times 10^8$ | $2.50 \times 10^{10}$ | 1024 | 9552 | 16 | 8 |
| 17 | $5.37 \times 10^8$ | $5.00 \times 10^{10}$ | 1280 | 9048 | 10 | 13 |
| 18 | $1.07 \times 10^9$ | $1.00 \times 10^{11}$ | 2048 | 8192 | 16 | 16 |

### Slide 35 · 观察 1：预训练损失关于批大小与学习率呈凸碗形

![Slide 35：固定学习率或固定批大小的切片曲线及三维损失曲面](/assets/slides/lec11/slide-35.jpg)

对于预训练损失而言，**学习率与批大小的极小值点可以被非常干净地唯一识别**：

- **上排（4 张 LR 轴切片）**：分别固定学习率为 `3.450e-04`、`4.880e-04`、`6.910e-04` 与 `9.770e-04`，沿批大小轴扫描平滑损失（Smooth Loss），每条曲线都呈现规整光滑的 U 形凸曲线；最右侧给出三维损失曲面及对应切片平面。
- **下排（4 张 BS 轴切片）**：分别固定批大小为 `262144`、`524288`、`786432` 与 `1048576` Tokens，沿学习率轴扫描平滑损失，同样呈现极为清晰的凸碗形极小值。

### Slide 36 · 观察 2：最优批大小与学习率的缩放趋势

![Slide 36：不同参数量下最优学习率与最优批大小随数据集规模 D 的缩放趋势](/assets/slides/lec11/slide-36.jpg)

图 (a)（*Scaling laws with dataset size for different number of parameters*）清晰揭示了两大核心趋势：

- **面向 Chinchilla 风格的联合缩放**：**最优批大小主要取决于数据集规模 $D$**（右图中从 $N = 59\text{M}$ 到 $N = 1\text{B}$ 的所有点全部重叠在同一条关于 $D$ 的幂律带上，与参数量 $N$ 几乎无关，对应 $B_{\text{opt}} = 0.58\,D^{0.571}$）。
- **学习率随 $D$ 上升的规律及其脆弱性**：左图显示在固定模型规模 $M$（参数量 $N$）时，数据量 $D$ 越大，最优学习率反而越高（$\propto D^{0.307}$）。但讲者特别提醒：**如果将 Cosine 调度切换为 WSD 调度，这一“最优 LR 随 $D$ 增大而升高”的规律很可能变得更加脆弱甚至反转**——可参考 InternLM 缩放律论文（Zhou 等人，2026）。

### Slide 37 · 观察 3（？）：对 MoE 架构与不同数据配方的鲁棒性

![Slide 37：Step Law 在不同稀疏度 MoE 模型（Figure 7）及双语/代码数据集上的泛化验证](/assets/slides/lec11/slide-37.jpg)

Step Law 在密集模型与通用语料上拟合出的超参数缩放律，能否直接泛化到其他场景？

- **对 MoE 模型的泛化（上图 Figure 7: Validation loss landscapes of MoE models under varying sparsity ratios $N_a / N$）**：
  - 分别测试了三组 MoE 设置：左图低稀疏度（$N_a / N = 0.27$，$N=2.15\text{B}, D=8.0\text{B}, N_a=586.4\text{M}$）、中图中等稀疏度（$N_a / N = 0.58$，$N=2.15\text{B}, D=8.0\text{B}, N_a=1.24\text{B}$）与右图高稀疏度/低激活比（$N_a / N = 0.09$，$N=2.15\text{B}, D=8.0\text{B}, N_a=187.9\text{M}$；原图注误写作 Medium sparsity）。
  - 在不同稀疏度区间下，Step Law 预测点（黄星）均持续贴近实测全局最优点（红叉），显著优于 DeepSeek Law（青三角）、Microsoft Law 与 OpenAI Law。
- **对其他数据集配方的泛化（下图）**：
  - 依次在 **(a) Bilingual Corpus（双语语料）**、**(b) Code Integration（混合代码）** 与 **(c) Code-Dominante（代码主导）** 三种截然不同的数据分布上绘制损失地形。
  - Step Law 预测点（黄星）依旧稳稳落在核心低损失等高线之内（但标题中讲者加了问号 `(?)`，提示跨配方外推仍需保持审慎验证）。

### Slide 38 · 优化器与尺度：小模型速通 vs. 大模型加速比衰减

![Slide 38：NanoGPT 速通墙钟时间对比（左）与 8x Chinchilla 下优化器加速比随模型规模衰减（右）](/assets/slides/lec11/slide-38.jpg)

优化是大语言模型训练的核心环节，但也因强烈的 **尺度依赖性**（Scale Dependence）而极易误判：

- **左图（Optimizer comparison by time — NanoGPT speedrun，8×H100 墙钟时间）**：
  - 在极小规模的 NanoGPT 速通任务中，各优化器单步耗时与收敛速度对比：`Adam`（139ms/step）、`DistributedShampoo (UpdateFreq=10)`（179ms/step）、`DistributedShampoo (UpdateFreq=32)`（154ms/step）、`SOAP*`（301ms/step，注：处于积极开发中，后续版本会大幅降低墙钟开销）、**`Muon`（142ms/step，最快降至 3.28 验证损失，仅用约 12 分钟）**。
- **右图（Speedup vs Model Size，8× Chinchilla）**：
  - 横轴模型规模从 `130M` 扩大到 `300M`、`520M` 直至 `1.2B`，纵轴为相对 `AdamW` 的等效数据加速比（Speedup w.r.t. AdamW）。
  - 关键警示：**所有先进优化器相对于 AdamW 的加速比均随模型规模增大而下降**——例如 `Muon` 与 `SOAP` 在 `130M` 时拥有约 **$1.4\times$** 加速，到 `300M–520M` 降至 $1.25\times \sim 1.3\times$，而到 `1.2B` 时已收敛至约 **$1.1\times$**（与 `NAdamW` 基本持平）。

### Slide 39 · 问题 1：优化器对比中的超参数调优经常失准

![Slide 39：AdamW 学习率调优带来 2x 加速（左）与 Lion vs. AdamW 最优权重衰减差异（右）](/assets/slides/lec11/slide-39.jpg)

引用斯坦福团队论文 *Fantastic Pretraining Optimizers and Where to Find Them*（Kaiyue Wen、David Hall、Tengyu Ma、Percy Liang）。

**不同优化器可能需要完全不同的超参数，且很可能具有不同的最优超参数缩放规律**：

- **左图（130M 模型在 C4/EN 上的损失对比）**：
  - 当基线 `AdamW` 使用未经充分调优的保守学习率 `lr = 6e-4`（棕线）时，需要 10,000 步才能达到损失 `3.59`，看上去 `Mars`（蓝线）和 `Nesterov AdamW`（紫线）有高达 $2\times$ 的惊人加速。
  - 然而，仅仅将 `AdamW` 的学习率调优至 `lr = 8e-3`（红线），`AdamW` 本身就获得了 **$2\times$ 加速**，在 5,000 步时直接追平甚至略优于 `Mars` 与 `Nesterov AdamW`！
- **右图（C4/EN 损失 vs. Weight Decay）**：
  - `AdamW`（红线）的最优权重衰减在 `wd = 0.1` 处（损失最低约 `3.322`），超过 `0.2` 即明显变差；
  - `Lion`（绿线）的最优权重衰减却在 **`wd ≈ 0.6`** 处（蓝星，损失约 `3.329`）。若直接套用 AdamW 的默认 `wd = 0.1` 来评测 Lion，就会严重低估 Lion 的真实实力。

### Slide 40 · 问题 2：不可忽视的尺度依赖性

![Slide 40：不同模型规模下加速比衰减（左）与 520M 模型上矩阵类 vs. 标量类优化器损失缩放（右）](/assets/slides/lec11/slide-40.jpg)

- **左图（Speedup vs Model Size，8× Chinchilla）**：再次印证 `Muon` 与 `SOAP` 相对 `AdamW` 的加速比随模型规模从 `130M` 扩大至 `1.2B` 显著回落（从 $\approx 1.4\times$ 降至 $\approx 1.1\times$）。
- **右图（520M 模型在 C4/EN 上随 Chinchilla 倍率 $1\times \sim 8\times$ 的损失缩放）**：
  - 对比三类标量优化器（虚线：`AdamW`、`Mars`、`NAdamW`）与三类矩阵优化器（实线：`Muon`、`SOAP`、`Kron`）。
  - 尽管加速比会随规模收窄，但在各个 Chinchilla 倍率下，**矩阵类优化器（实线）仍然一致优于标量类优化器（虚线）**。
- **算法研发通用准则**：**永远（always）要检验算法相对于算力规模与 Chinchilla 倍率的缩放表现**——这两者往往是导致小规模实验结论失真的最大混杂因素（Confounders）。

### Slide 41 · 问题 2.5：建立可靠的缩放规律绝非易事（外推发散案例）

![Slide 41：Delphi 项目中看似完美的 IsoFLOP 缩放拟合在 10^23 FLOPs 处发散崩盘](/assets/slides/lec11/slide-41.jpg)

**有时，一条在小尺度上看起来极其漂亮的缩放拟合曲线，在外推到大尺度时会直接爆炸（Blow up）**。

案例来源：[Delphi 博客](https://oa.williamheld.com/blog/delphi/)（使用 `Cautious AdamC` + 学习率随批大小平方根缩放 `Sqrt batch-size scaling`）：

- **左图（IsoFLOP parabolas per compute bucket）**：在 $3\text{e}18$ 至 $3\text{e}20$ 共 7 档算力桶内，Paloma 宏平均损失（Paloma macro loss）关于训练 Token 数的抛物线拟合极其规整，每条 U 形谷底清晰无比。
- **右图（Scaling law + held-out validation）**：在拟合区（`fit`，$\le 3 \times 10^{20}$ FLOPs）内所有点完美落在幂律直线上；但进入外推区（`extrapolation`）后，偏差逐步放大并最终失控：
  - $10^{21}$ FLOPs：比预测值差 **$0.8\%$**；
  - $10^{22}$ FLOPs：比预测值差 **$2.5\%$**；
  - **$10^{23}$ FLOPs：训练直接发散（Run Diverged）**！
- **修复结论**：该发散问题后续通过更精细的参数化方式、缩放规则及优化器调整得以解决。这警示我们：小尺度上的低拟合残差绝不等于大尺度上的训练稳定性保证。

### Slide 42 · 关于 Muon 优化器的核心机制

![Slide 42：Muon 算法伪代码（Algorithm 2）与 NanoGPT 速通墙钟时间曲线](/assets/slides/lec11/slide-42.jpg)

**Muon** 是一种专为 **“矩阵值（Matrix-valued）”参数**（即二维权重矩阵，如注意力投影与 MLP 权重）设计的优化器。

**Algorithm 2: Muon** 完整步骤如下：

- **输入（Require）**：学习率 $\eta$，动量系数 $\mu$
- **步骤 1**：初始化动量缓冲区 $B_0 \leftarrow 0$
- **步骤 2**：对 $t = 1, \dots$ 循环执行：
  - **步骤 3**：计算当前梯度 $G_t \leftarrow \nabla_{\theta} \mathcal{L}_t(\theta_{t-1})$
  - **步骤 4**：更新动量 $B_t \leftarrow \mu B_{t-1} + G_t$
  - **步骤 5**：执行 5 步 Newton-Schulz 迭代近似正交化：$O_t \leftarrow \text{NewtonSchulz5}(B_t)$
  - **步骤 6**：更新参数 $\theta_t \leftarrow \theta_{t-1} - \eta O_t$
- **步骤 7**：循环结束，返回 $\theta_t$

**核心数学直觉**：Newton-Schulz 迭代在不使用昂贵 SVD 分解的情况下，用纯矩阵乘法（高度适配 GPU Tensor Core）将动量矩阵近似正交化，即将奇异值全部拉齐为 $1$：

$$B_t = U S V^\top \;\longrightarrow\; U V^\top$$

右侧配图再次展示 NanoGPT 8×H100 速通对比：Muon 仅增加极微小的单步开销（`142ms/step` vs. Adam `139ms/step`），却在墙钟时间上显著领先 Adam、DistributedShampoo 与 SOAP。

### Slide 43 · Muon 与大规模缩放实践

![Slide 43：Muon 从 NanoGPT 速通、缩放研究到 Kimi K2 万亿级预训练的实证演进](/assets/slides/lec11/slide-43.jpg)

本页并列展示了 Muon 在三个量级上的实证轨迹：

1. **左图 — NanoGPT 速通（极小规模）**：在 8×H100 上大幅领先 Adam 与二阶方法；
2. **中图 — 缩放研究（130M → 1.2B，8× Chinchilla）**：相对 AdamW 的加速比从约 $1.4\times$ 随规模收窄至约 $1.1\times$；
3. **右图 — Kimi K2（超大规模生产级训练）**：展示了 Kimi K2 在长达 **15.5T Tokens** 预训练全程的平滑损失曲线（横轴 Tokens 从 $0$ 到 $15.5$ Trillion，损失从 $2.0$ 稳步下降至约 $1.3$，全程无崩溃尖峰）。

**总结**：优化器的精确缩放收益在科学上很难剥离混杂因素来精确量化，但 Kimi K2 等前沿工作已经清楚证明：**Muon 在超大规模下确实“行之有效”（clearly works at scale）**。

---

## 六、最大更新参数化（μP）深度原理与实践边界（Slides 44–58）

### Slide 44 · 最大更新参数化（μP）深度剖析

![Slide 44：标准实践与 μP 在跨宽度学习率稳定性上的对比及 Table 2 缩放规则](/assets/slides/lec11/slide-44.jpg)

回顾 **最大更新参数化（Maximum Update Parametrization，简称 $\mu$P）** 极具吸引力的核心主张——实现**尺度无关的超参数调优（Scale-invariant hyperparameter tuning）**：

- **左图对比（Width 从 128 扩展至 8192）**：
  - **Standard Practice（标准参数化，SP）**：随着网络宽度增大，最优 $\log_2(\text{LearningRate})$ 不断向左漂移（`optimum shifts`），且宽模型在较大学习率处剧烈振荡发散。
  - **Our Work（$\mu$P）**：所有宽度的训练损失曲线谷底精确对齐在同一个最优学习率处（`optimum stable`，$\log_2(\text{LR}) \approx -10$），宽度越大损失越低且无发散。
- **右表（Table 2）**：针对宽度为基线模型 $M$ 的 $r$ 倍的新模型 $M'$ 的 $\mu$P 规则说明：
  - 若参数张量在模型宽度趋于无穷时有 **2 个维度** 趋于无穷，则归为 `matrix-like`（类矩阵，如隐藏层全连接权重）；若仅有 **1 个或 0 个维度** 趋于无穷，则归为 `others`（注意 Embedding 层的词表维固定，因此属于 `others`）。
  - `output` 指将无穷维映射至有限维的输出层，即 Transformer 的词解码层（`lm_head`）。
  - `multiplier`（乘子）是乘在参数张量上的常数，作用类似于 Softmax 温度。

| 超参数（权重类别） | 基线模型 $M$ | 宽度放大 $r$ 倍模型 $M' \sim r$ |
| :--- | :---: | :---: |
| AdamW 学习率（matrix-like） | $l$ | $l / r$ |
| AdamW 学习率（others） | $l$ | $l$ |
| 初始化方差（matrix-like） | $\sigma$ | $\sigma / r$ |
| 初始化方差（others） | $\sigma$ | $\sigma$ |
| 乘子 Multiplier（output） | $\tau$ | $\tau / r$ |
| 乘子 Multiplier（others） | $\tau$ | $\tau$ |

核心追问：**$\mu$P 在数学上究竟是如何工作的？在现代大模型实践中又是否真正有效？**

### Slide 45 · 工业案例验证：Cerebras-GPT

![Slide 45：Cerebras-GPT 在 Pile 测试集上的缩放曲线及 μP 相对缩放律的波动幅度（Figure 5）](/assets/slides/lec11/slide-45.jpg)

**Cerebras-GPT** 是覆盖 $0.1\text{B}$ 至 $13\text{B}$ 参数规模、遵循 Chinchilla 配方训练的模型家族。

- **核心发现**：**采用 $\mu$P 参数化使模型缩放过程显著更加稳定**。
- **左图（Pile test loss vs. Training FLOPs）**：对比标准 Cerebras-GPT（蓝线）、Cerebras-GPT $\mu$P（橙线）、Pythia（绿线）、GPT-J 6B（紫点）与 GPT-NeoX 20B（红点），Cerebras-GPT $\mu$P 紧贴并略优于原始缩放律虚线。
- **右图（Figure 5: 相对 Cerebras-GPT 缩放律的损失百分比偏差）**：
  - 标准参数化的 Cerebras-GPT（蓝线）随规模扩大在缩放律上下剧烈锯齿波动（波动幅度从 $-0.9\%$ 到 $+1.0\%$，如 590M 为 $+0.65\%$、2.7B 为 $-0.85\%$、6.7B 飙升至 $+1.0\%$）；
  - 而 **Cerebras-GPT $\mu$P**（橙线，覆盖 111M、256M、590M、1.3B、2.7B）不仅偏差极小、极其平稳，而且整体稳定落在基准缩放律下方约 **$-0.4\%$** 的更低损失位置。
- **论文原段摘录**：团队按照 $\mu$Transfer 流程，先在一个仅 40M 参数的小型 $\mu$P 模型上调优超参数，然后沿 $\mu$P 缩放法则直接将超参数零样本迁移至最高 2.7B 参数模型。相比基线 Cerebras-GPT，引入 $\mu$P 只需做小幅改动：增加逐元素激活张量缩放、调整受影响层的初始化器，以及为特定层施加逐层学习率缩放。

### Slide 46 · μP 的第一性原理到底是什么？

![Slide 46：A Spectral Condition for Feature Learning 论文封面与 μP 两大核心公设 A1、A2](/assets/slides/lec11/slide-46.jpg)

推荐一篇非常通俗易懂的“婴儿版 $\mu$P（$\mu$P for babies）”入门论文：*A Spectral Condition for Feature Learning*（Greg Yang @ xAI、James B. Simon @ UC Berkeley & Imbue、Jeremy Bernstein @ MIT）。

**$\mu$P 的全部推导建立在关于网络第 $l$ 层宽度 $n_l$ 的两条核心断言之上**：

- **条件 A1（初始化稳定性）**：在初始化时刻，每一层的单个激活值量级应保持为 $\Theta(1)$；
- **条件 A2（特征学习更新稳定性）**：经过一步梯度更新后，每一层单个激活值的变化量 $\Delta h_l$ 也应保持为 $\Theta(1)$。

**重要注记**：如果向量中每个独立分量的量级都是 $\Theta(1)$，那么整个 $n_l$ 维激活向量的欧几里得范数应当满足：

$$\|h_l\|_2 = \Theta(\sqrt{n_l}), \qquad \|\Delta h_l\|_2 = \Theta(\sqrt{n_l})$$

### Slide 47 · 推导 μP：条件 A1（初始化标准差）

![Slide 47：基于矩阵谱范数推导 μP 初始化标准差条件 A1](/assets/slides/lec11/slide-47.jpg)

考虑一个简单的深度线性网络 $h_l = W_l h_{l-1}$，其中权重矩阵按高斯分布独立同分布初始化：

$$W_l \sim \mathcal{N}\!\left(0,\, \sigma^2 I_{n_l \times n_{l-1}}\right)$$

根据基本随机矩阵集中不等式，其谱范数（最大奇异值，记作 $\|W_l\|_*$）渐近收敛于：

$$\|W_l\|_* \;\longrightarrow\; \sigma\!\left(\sqrt{n_{l-1}} + \sqrt{n_l}\right)$$

由此激活向量的范数满足（近似上界关系）：

$$\|h_l\|_2 \;\approx\; \|W_l\|_*\,\|h_{l-1}\|_2$$

现在我们选择初始化标准差：

$$\sigma = \frac{\sqrt{n_l}}{\sqrt{n_{l-1}}}\left(\sqrt{n_l} + \sqrt{n_{l-1}}\right)^{-1} = \Theta\!\left(\frac{1}{\sqrt{n_{l-1}}}\min\!\left(1,\, \sqrt{\frac{n_l}{n_{l-1}}}\right)\right)$$

代入数学归纳法检验会发生什么：

- **归纳假设**：$\|h_{l-1}\|_2 = \Theta(\sqrt{n_{l-1}})$；
- **归纳递推**：$\|W_l\|_* \to \sigma(\sqrt{n_{l-1}} + \sqrt{n_l}) = \dfrac{\sqrt{n_l}}{\sqrt{n_{l-1}}}$；
- **归纳结论**：

$$\|h_l\|_2 = \sqrt{n_l} + o(\sqrt{n_l})$$

> **注记（Comments）**：这是一种“最坏情况（worst case）”风格的谱范数推导，其中的 $\approx$ 实质上对应于上界控制。

### Slide 48 · 推导 μP：条件 A2（权重更新谱范数要求）

![Slide 48：推导条件 A2 第一部分 — 激活变化分解与权重更新谱范数尺度](/assets/slides/lec11/slide-48.jpg)

接下来处理参数更新。设第 $l$ 层权重的更新量为 $\Delta W_l$。对于线性层上的 **SGD**，单样本梯度更新呈现秩一（Rank-one）的“损失梯度-前层激活”外积形式：

$$\Delta W_l = -\eta_l \nabla_{h_l}\ell \, h_{l-1}^\top$$

由于 $\Delta W_l$ 的右奇异向量恰好与 $h_{l-1}$ 完全对齐，因此范数等式精确成立：

$$\|\Delta W_l h_{l-1}\|_2 = \|\Delta W_l\|_*\,\|h_{l-1}\|_2$$

再展开一步更新后第 $l$ 层激活值的总变化量：

$$\Delta h_l = W_l \Delta h_{l-1} + \Delta W_l (h_{l-1} + \Delta h_{l-1})$$

假设各项的主导阶项之间不会相互抵消，逐项分析其量级：

- **$W_l \Delta h_{l-1} = \Theta(\sqrt{n_l})$**：由归纳假设 $\|\Delta h_{l-1}\|_2 = \Theta(\sqrt{n_{l-1}})$ 与条件 A1 中的 $\|W_l\|_* = \Theta(\sqrt{n_l / n_{l-1}})$ 直接得出；
- **$\Delta W_l h_{l-1} = \|\Delta W_l\|_* \sqrt{n_{l-1}}$**：为使该项同样为 $\Theta(\sqrt{n_l})$，必须要求权重更新的谱范数满足核心谱条件：

$$\|\Delta W_l\|_* = \Theta\!\left(\frac{\sqrt{n_l}}{\sqrt{n_{l-1}}}\right)$$

- **$\Delta W_l \Delta h_{l-1} = O\!\left(\|\Delta W_l\|_* \sqrt{n_{l-1}}\right)$**：二次交叉项与前两项同阶或更小，同样受到控制。

### Slide 49 · 推导 μP：条件 A2 第二部分（学习率缩放法则）

![Slide 49：推导条件 A2 第二部分 — 通过一阶损失变化推出 SGD 与 Adam 的学习率缩放规律](/assets/slides/lec11/slide-49.jpg)

回顾关键目标：选择学习率 $\eta_l$，使得 $\|\Delta W_l\|_* \sqrt{n_{l-1}} = \Theta(\sqrt{n_l})$。如何推导出 $\eta_l$ 的显式表达式？

假设单步更新引起的损失变化量 $\Delta \ell$ 也保持 $O(1)$ 量级。利用一阶泰勒展开及秩一矩阵的 Frobenius 范数等于谱范数的性质，可写出：

$$\Delta \ell \;\approx\; \Theta\!\left(\langle \Delta W_l, \nabla_{W_l}\ell \rangle\right) = \Theta\!\left(\|\Delta W_l\|_F \|\nabla_{W_l}\ell\|_F\right) = \Theta\!\left(\|\Delta W_l\|_* \|\nabla_{W_l}\ell\|_*\right)$$

（此处用到了标准 SGD 中 $\Delta W_l = -\eta_l \nabla_{W_l}\ell$ 导致两者方向完全平行的性质。）

将 $\Delta \ell = O(1)$ 以及上页得到的 $\|\Delta W_l\|_* = \Theta\!\left(\dfrac{\sqrt{n_l}}{\sqrt{n_{l-1}}}\right)$ 代入上式，立得梯度谱范数的量级：

$$\|\nabla_{W_l}\ell\|_* = \Theta\!\left(\frac{\sqrt{n_{l-1}}}{\sqrt{n_l}}\right)$$

最后，结合上页 $\Delta W_l = -\eta_l \nabla_{h_l}\ell \, h_{l-1}^\top = -\eta_l \nabla_{W_l}\ell$，由 $\|\Delta W_l\|_* = \eta_l \|\nabla_{W_l}\ell\|_*$ 解得 **SGD 下的 $\mu$P 学习率缩放律**：

$$\eta_l = \Theta\!\left(\frac{n_l}{n_{l-1}}\right)$$

> **右下角 Adam 补充注记**：原幻灯片底部标注 `[with Adam, \|\Delta W_l\|_* \sqrt{n_{l-1}} = \Theta(\sqrt{\eta_l})]`（注：在严格推导中，Adam 将每个矩阵元素归一化至 $\pm \eta_l$，因此秩一主导方向上 $\|\Delta W_l\|_* = \Theta(\eta_l \sqrt{n_l n_{l-1}})$，代入条件 $\|\Delta W_l\|_* = \Theta(\sqrt{n_l / n_{l-1}})$ 即直接给出下页的 Adam 学习率缩放律 $\eta_l = \Theta(1 / n_{l-1})$）。

### Slide 50 · μP 阶段小结：对比标准参数化（SP）

![Slide 50：婴儿版 μP 与标准参数化（SP）在初始化和学习率上的核心差异小结](/assets/slides/lec11/slide-50.jpg)

概括而言，“婴儿版（Baby）” $\mu$P 的本质就是**通过精确控制权重 $W$ 与权重更新 $\Delta W$ 的谱范数，确保前向激活及每步激活增量都恒为 $\Theta(1)$**：

**$\mu$P 规则**：

- **初始化（标准差 stdev）**：设为 $\Theta\!\left(\dfrac{1}{\sqrt{n_{l-1}}}\min\!\left(1,\, \sqrt{\dfrac{n_l}{n_{l-1}}}\right)\right)$
- **学习率（SGD）**：设为 $\dfrac{n_l}{n_{l-1}}$；**（对于 Adam）**：设为 $\dfrac{1}{n_{l-1}}$

**对比“标准参数化（Standard Parametrizations, SP）”**：

- **初始化（标准差）**：设为 $\dfrac{1}{\sqrt{n_{l-1}}}$
- **学习率**：设为 $\Theta(1)$

**核心差异**：

1. 对于 **Adam** 优化器，学习率必须随输入宽度 $n_{l-1}$ 成反比缩放（$1 / n_{l-1}$），而 SP 中保持常数；
2. 在初始化方面，当**输出宽度小于输入宽度**（$\text{fan}_{\text{out}} = n_l < \text{fan}_{\text{in}} = n_{l-1}$，最典型即输出头 `lm_head`）时，$\mu$P 的初始化标准差比 SP 更小（额外乘以 $\sqrt{n_l / n_{l-1}}$，从而方差缩放为 $1 / n_{l-1}^2$）。

### Slide 51 · 深入实践中的 μP：Transformer 逐层精确规则

![Slide 51：A Large-Scale Exploration of μ-Transfer 中的 Transformer 完整 μP 缩放表（Table 2）与注意力缩放说明](/assets/slides/lec11/slide-51.jpg)

引用预印本论文 *A Large-Scale Exploration of $\mu$-Transfer*（Lucas Dax Lingle）。回顾 $\mu$P 是将超参数表示为模型宽度 $M$ 的确定性缩放流程。

**表 2（Table 2: $\mu$P scaling rules for transformers）** 给出了 Transformer 各参数矩阵的渐近与精确初始化方差及 Adam 学习率规则（其中 $M$ 为模型宽度，$H$ 为注意力头数，$D$ 为单头维度，$F$ 为 MLP 中间维度，$\alpha$ 为基础学习率，$P$ 为基线模型宽度）：

| 参数矩阵（Param） | 模块归属 | 初始化方差（$\Theta$） | Adam 学习率（$\Theta$） | 初始化方差（Exact） | Adam 学习率（Exact） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| $\mathbf{W}^E$ | Embedding（词嵌入） | $1$ | $1$ | $1$ | $\alpha$ |
| $\mathbf{W}^{AQ}$ | Attention 参数（Q 投影） | $1/M$ | $1/M$ | $1/M$ | $\alpha P/M$ |
| $\mathbf{W}^{AK}$ | Attention 参数（K 投影） | $1/M$ | $1/M$ | $1/M$ | $\alpha P/M$ |
| $\mathbf{W}^{AV}$ | Attention 参数（V 投影） | $1/M$ | $1/M$ | $1/M$ | $\alpha P/M$ |
| $\mathbf{W}^{AO}$ | Attention 参数（O 输出投影） | $1/(HD)$ | $1/(HD)$ | $1/M$ | $\alpha P/M$ |
| $\mathbf{W}^{FI}$ | MLP 输入矩阵乘 | $1/M$ | $1/M$ | $1/M$ | $\alpha P/M$ |
| $\mathbf{W}^{FO}$ | MLP 输出矩阵乘 | $1/F$ | $1/F$ | $0.25/M$ | $\alpha P/M$ |
| $\mathbf{W}^U$ | Softmax 线性输出头 | $1/M^2$ | $1/M$ | $1/M^2$ | $\alpha P/M$ |

**下方文本框关于注意力缩放因子的关键细节**：

- 此外，$\mu$P 使用 $\tau^{-1} = \Theta(1/D)$ 作为注意力点积缩放因子，而非传统的 $\tau^{-1} = 1/\sqrt{D}$。
- 为简化起见，作者直接采用 $\tau^{-1} = 1/D$（初步实验表明采用更小的 $1/D$ 倍数仅有微弱提升）。
- 值得注意的是：如果单头维度 $D$ 在不同模型宽度 $M$ 下保持固定，理论上任何非零常数 $\tau^{-1} \neq 0$ 都满足 Yang 等人（2021）的 $\mu$P 定义，但在实际实验中，$\tau^{-1}$ 的选取对最终模型性能与跨尺度迁移效果具有**重大影响**。

### Slide 52 · 复现检验 μP：宽度放大时最优学习率真的恒定吗？

![Slide 52：Baseline μP 与 Projection Biases 在宽度 128、512、2048 下的学习率迁移实验（Table 1）](/assets/slides/lec11/slide-52.jpg)

**问题 Q1**：$\mu$P 是否如其宣称的那样有效？当我们按倍放大模型宽度时，最优基础学习率（Base LR）是否保持恒定？

**实验结果表（Table 1 节选）**：

| 消融配置（Ablation） | 宽度（Width） | $2^{-10}$ | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ | $2^{-2}$ | 是否迁移成功（Transfer） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline $\mu$P | 128 | 3.846 | 3.743 | **3.695** | 3.884 | 4.143 | ✓ |
| Baseline $\mu$P | 512 | 3.114 | 2.993 | **2.953** | 3.221 | 3.506 | ✓ |
| Baseline $\mu$P | 2048 | 2.711 | 2.553 | **2.511** | 2.563 | 3.244 | ✓ |
| Projection Biases | 128 | 3.838 | 3.735 | **3.705** | 3.911 | 4.269 | ✓ |
| Projection Biases | 512 | 3.108 | 2.986 | **2.947** | 2.970 | 3.557 | ✓ |
| Projection Biases | 2048 | 2.710 | 2.552 | **2.529** | 2.672 | 3.418 | ✓ |

**下方论文原段结论**：如 Table 1 所示，在 $\mu$P 下学习率在不同模型规模间实现了极其可靠的迁移。尽管每档模型的宽度都是上一档的 **$4\times$**（总参数量达到 **$16\times$**），最小模型（Width 128）搜索出的最优基础学习率 $\alpha = 2^{-6}$ 精准命中了 512 与 2048 宽模型的扫描最优点；加入投影层偏置项（Projection Biases）后迁移依然完好无损。

### Slide 53 · μP 对哪些现代架构组件具备鲁棒性？

![Slide 53：现代大语言模型中偏离经典 μP 理论的六大组件清单](/assets/slides/lec11/slide-53.jpg)

现代大语言模型包含许多偏离经典 $\mu$P 理论假设的工程组件：

- **激活函数**：SwiGLU 与 Squared ReLU；
- **批大小**：极大批大小 / 极小批大小；
- **初始化变体**：零初始化注意力输出（Zero Attention）等；
- **RMSNorm 可学习增益（RMS norm gains）**；
- **非常规优化器**：例如 Lion；
- **正则化项（Regularizers）**：例如解耦权重衰减。

核心问题：**上述组件中，究竟哪些（如果有的话）会破坏 $\mu$P 的跨尺度迁移性？**

### Slide 54 · μP 的失效点 1：RMSNorm 可学习增益

![Slide 54：向量型与标量型 RMSNorm 可学习增益破坏 μP 迁移性的实验表格与原文分析](/assets/slides/lec11/slide-54.jpg)

在主流 Transformer 架构中，RMSNorm 通常带有可学习的缩放增益参数（Learnable Gains）。实验发现：**这一设计会破坏 $\mu$P 的最优学习率迁移**。

| 消融配置（Ablation） | 宽度（Width） | $2^{-10}$ | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ | $2^{-2}$ | Transfer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline $\mu$P | 128 | 3.846 | 3.743 | **3.695** | 3.884 | 4.143 | ✓ |
| Baseline $\mu$P | 512 | 3.114 | 2.993 | **2.953** | 3.221 | 3.506 | ✓ |
| Baseline $\mu$P | 2048 | 2.711 | 2.553 | **2.511** | 2.563 | 3.244 | ✓ |
| RMSNorm Gains (Vector) | 128 | 3.842 | 3.744 | 3.689 | **3.670** | 3.681 | ✗ |
| RMSNorm Gains (Vector) | 512 | 3.101 | 2.992 | 2.951 | **2.950** | 3.412 | ✗ |
| RMSNorm Gains (Vector) | 2048 | 2.692 | **2.553** | 2.609 | 2.605 | 3.169 | ✗ |
| RMSNorm Gains (Scalar) | 128 | 3.843 | 3.749 | 3.692 | **3.670** | 4.471 | ✗ |
| RMSNorm Gains (Scalar) | 512 | 3.106 | 3.000 | 2.961 | **2.959** | 3.515 | ✗ |
| RMSNorm Gains (Scalar) | 2048 | 2.704 | 2.570 | **2.525** | 2.542 | 3.334 | ✗ |

- **论文原段详述**：即使 RMSNorm 前后特征的“坐标量级”在设计上本身就关于宽度呈 $\Theta(1)$，对增益参数使用 $\Theta(1)$ 学习率缩放时，最优学习率仍无法可靠迁移（Vector 增益的最优 LR 从 $2^{-4}$ 一路漂移至 $2^{-8}$；Scalar 增益从 $2^{-4}$ 漂移至 $2^{-6}$）。此外，不仅迁移失效，可训练增益在最优基础学习率 $\alpha$ 下甚至**损害了最大 $\mu$P 模型的最终质量**（2048 宽模型下 `2.553` / `2.525` 均劣于无增益 Baseline $\mu$P 的 `2.511`）；作者在 4.5 节还发现，带可训练增益的标准 Transformer 表现不如不带增益的 $\mu$P Transformer。
- **工程结论**：**直接移除 RMSNorm 的可学习增益几乎不会损失性能（甚至在大宽度下表现更好）**。

### Slide 55 · μP 的失效点 2：非常规（符号梯度类）优化器

![Slide 55：AdamW 与 Lion 算法对比及 Lion 优化器在 μP 下的迁移性测试结果](/assets/slides/lec11/slide-55.jpg)

除了 AdamW 之外，还存在一些仅依赖梯度符号（Gradient Signs）的非常规优化器，例如 **Lion**。它们在 $\mu$P 下能否保持最优学习率迁移？

**上方两算法核心对比**：

- **Algorithm 1: AdamW Optimizer**：维护梯度一阶矩 $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$ 与二阶矩 $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$，经偏差校正 $\hat{m}_t = m_t / (1-\beta_1^t)$、$\hat{v}_t = v_t / (1-\beta_2^t)$ 后，按 $\theta_t \leftarrow \theta_{t-1} - \eta_t (\hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon) + \lambda \theta_{t-1})$ 更新参数。
- **Algorithm 2: Lion Optimizer**：仅维护单一动量 $m_t$，先计算插值更新方向 $c_t \leftarrow \beta_1 m_{t-1} + (1-\beta_1) g_t$，取符号更新参数 $\theta_t \leftarrow \theta_{t-1} - \eta_t (\text{sign}(c_t) + \lambda \theta_{t-1})$，再以另一衰减系数 $\beta_2$ 更新动量 $m_t \leftarrow \beta_2 m_{t-1} + (1-\beta_2) g_t$。

**下方 Lion 优化器迁移性实验结果**（列对应 5 档递增学习率网格）：

| 优化器配置 | 宽度（Width） | LR 1 | LR 2 | LR 3 | LR 4 | LR 5 | Transfer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Lion Optimizer | 128 | **3.708** | 3.736 | 4.057 | 4.344 | 10.380 | ✗ |
| Lion Optimizer | 512 | 2.952 | **2.947** | 3.416 | 3.961 | 10.285 | ✗ |
| Lion Optimizer | 2048 | 2.519 | **2.511** | 3.151 | 10.377 | 10.377 | ✗ |

可见在宽度 128 时最优点位于第 1 档，但放大到 512 和 2048 时最优点偏移至第 2 档（不过在 512 到 2048 之间趋于一致，且整体最低损失 `2.511` 与 Baseline AdamW 持平）。

### Slide 56 · μP 的失效点 3：强权重衰减（Weight Decay = 0.1）

![Slide 56：解耦权重衰减（0.1）破坏 μP 迁移性的实验结果及 L2 正则与 SGDW 伪代码对比](/assets/slides/lec11/slide-56.jpg)

当引入 **强解耦权重衰减**（Decoupled Weight Decay = 0.1）时会发生什么？——**这可能是所有消融实验中唯一真正显著的 $\mu$P 失效案例**。

**Decoupled Weight Decay 迁移测试表**（列对应 Base LR：$2^{-10}$、$2^{-8}$、$2^{-6}$、$2^{-4}$、$2^{-2}$）：

| 消融配置 | 宽度（Width） | $2^{-10}$ | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ | $2^{-2}$ | Transfer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Decoupled Weight Decay | 128 | 3.760 | **3.679** | 3.694 | 3.741 | 4.011 | ✗ |
| Decoupled Weight Decay | 512 | 3.057 | 2.963 | **2.957** | 3.139 | 3.373 | ✗ |
| Decoupled Weight Decay | 2048 | 2.686 | 2.535 | **2.502** | 3.123 | 6.594 | ✗ |

- 在宽度 128 时，强权重衰减将最优学习率拉低至 $2^{-8}$（损失 `3.679`）；但当宽度增至 512 与 2048 时，最优学习率回移至 $2^{-6}$（并且 2048 宽模型在 $2^{-6}$ 处获得比无权重衰减更优的损失 `2.502` vs. `2.511`）。
- **下方 Algorithm 1 对比了 $L_2$ 正则化 SGD 与解耦权重衰减 SGDW**：
  - 粉色高亮（**$L_2$ 正则化**）：在梯度项中直接加上 $+\lambda \theta_{t-1}$，即 $g_t \leftarrow \nabla f_t(\theta_{t-1}) + \lambda \theta_{t-1}$；
  - 绿色高亮（**解耦权重衰减 SGDW**）：不修改梯度，而是在最终参数更新步直接乘以调度因子衰减权重 $\theta_t \leftarrow \theta_{t-1} - m_t - \eta_t \lambda \theta_{t-1}$。由于标准解耦权重衰减项与矩阵学习率（按 $1/M$ 缩放）的耦合方式存在差异，若不同步采用独立权重衰减（Independent Weight Decay），就会打破小宽度下的最优学习率对齐。

### Slide 57 · μP 究竟有用吗？至少在相当程度上是的

![Slide 57：标准参数化 SP（Table 3）与大规模 μP 迁移至 10B 模型（Table 4）的验证损失对比](/assets/slides/lec11/slide-57.jpg)

总体来看，**$\mu$P 在实践中大体是很有用的——至少相较于标准参数化（SP）而言，SP 在放大尺度时明显更加不稳定**。

**左表 — Table 3: SP 模型的验证损失（Validation losses for SP models）**：

| 宽度（Width） | $2^{-10}$ | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ | $2^{-2}$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 128 | 3.841 | 3.757 | **3.706** | 3.879 | 4.030 |
| 512 | 3.013 | **2.967** | 2.987 | 3.383 | 7.403 |
| 2048 | **2.738** | 2.902 | 7.247 | 7.477 | 7.314 |

- 在 SP 下，宽度每放大 $4\times$，最优学习率便暴跌 $4\times$（从 $2^{-6} \to 2^{-8} \to 2^{-10}$）；若直接沿用 Width 128 的最优学习率 $2^{-6}$ 去训练 Width 2048，损失直接崩盘至 `7.247`！且 Width 2048 在 $2^{-10}$ 处的最佳损失 `2.738` 远劣于 $\mu$P 的 `2.511`。

**右表 — Table 4: 大规模 μP 迁移实验验证损失（从 2M 到 10B）**：

| 参数量（Params） | 宽度（Width） | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ |
| :---: | :---: | :---: | :---: | :---: |
| 2M | 128 | 3.791 | **3.766** | 3.814 |
| 40M | 512 | 3.016 | **2.983** | 3.004 |
| 600M | 2048 | 2.513 | **2.459** | 2.466 |
| **10B** | **8192** | 2.238 | **2.167** | 2.169 |

- 参数量横跨 **$5000\times$**（从 `2M` 到 `10B`，宽度从 `128` 到 `8192`），最优基础学习率自始至终纹丝不动地锁定在 **$2^{-6}$**！
- **结论**：现有证据表明，$\mu$P 参数化与初始化在工程上确实可能更容易调优、更抗发散。

### Slide 58 · 总结：真实世界中的缩放实战

![Slide 58：Lecture 11 核心总结 — 实践缩放三大挑战与对应工程解法](/assets/slides/lec11/slide-58.jpg)

**在真实工程实践中进行模型缩放面临哪三大核心挑战？**

1. **设定模型架构超参数**（宽度、深度、纵横比、MoE 稀疏度等）；
2. **设定优化器超参数**（学习率 LR、批大小 Batch Size 等）；
3. **完成大规模 Chinchilla 扫描以拟合缩放定律所需的巨大算力开销**。

**对应的主流工程解决方案是什么？**

1. **假设大多数架构超参数对尺度稳定，或系统性地引入 $\mu$P 参数化**；
2. **在小尺度上搜索最优学习率与批大小，随后借助 $\mu$P 保持不变，或通过经验缩放定律（如 DeepSeek Law / Step Law）外推预测**；
3. **采用替代性的分段学习率调度方案（如 WSD 或 Multi-step 调度）**，以线性成本高效复用前序训练计算，规避 Cosine 调度的平方级扫描代价。
