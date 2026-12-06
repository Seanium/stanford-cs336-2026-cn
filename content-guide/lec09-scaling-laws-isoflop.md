本精学指南围绕 Stanford CS336 第九讲（*Scaling Laws Basics*）展开，将课堂 57 页幻灯片凝练为可推演、可计算的工程方法论：从**数据缩放的统计本质**与**临界批大小优化**出发，完成 **Chinchilla 受约束优化（$C = 6ND$）的拉格朗日闭式推导**，剖析 **Kaplan (2020) 与 Chinchilla (2022) 产生巨大分歧的两大底层机制**，并结合 **IsoFLOP 抛物线包络图解**与**交互实验室**掌握从千卡级集群规划到推理期“过训练”的完整算力配置能力。

---

## 全局坐标：L09 在 CS336 系统栈中的位置

```
  [L02 资源核算] C ≈ 6 N D        [L07–L08 分布式并行] TP / PP / DP 集群吞吐
           \                               /
            v                             v
    +---------------------------------------------------+
    |  L09 Scaling Laws & IsoFLOP（核心决策引擎）        |
    |  给定算力预算 C（如 10,000 张 B200 训练 30 天）    |
    |  1. 确定最优模型参数 N* 与训练 Token 数 D*          |
    |  2. 小模型先导实验验证架构/优化器/数据配比          |
    |  3. 结合 L10 推理部署量决定是否 Over-train (D/N)   |
    +---------------------------------------------------+
            |                             |
            v                             v
  [L11 μP 跨尺度迁移]              [Asst 3 实战作业]
  宽度缩放时 LR/Init 零样本迁移     cs336_scaling IsoFLOP 拟合与预测
```

在 Lecture 2 中我们建立了训练总算力的一阶近似公式 $C \approx 6ND$（前向 $2ND$ + 反向 $4ND$）；在 Lecture 7–8 中我们解决了如何用 3D 并行把集群算力“跑满”。而 **Lecture 9 回答的是所有硬件准备就绪后最昂贵的架构决策**：假设给你 $10{,}000$ 张 B200 GPU 使用一个月（对应约 $C \sim 10^{25}\text{–}10^{26}$ FLOPs 级算力预算），你究竟应该训练一个“极大模型 + 较少数据”（Kaplan 路线），还是“适中模型 + 海量数据”（Chinchilla / 推理过训练路线）？

---

## 一、数据缩放定律的统计起源与数据工程边界

### 1.1 为什么泛化误差随数据量呈幂律下降？

Hestness et al. (2017) 首次在大规模神经网络上系统观测到泛化误差随训练数据规模 $D$ 呈现经典的**三段式对数曲线**：
1. **小数据区（Small Data Region）**：数据不足以突破优化鞍点或先验猜测，损失停留在 Best Guess Error 平台（即所谓的“未涌现”状态）；
2. **幂律区（Power-law Region）**：误差在双对数图上呈严格线性下降，$L(D) \propto D^{-\beta}$；
3. **不可约误差区（Irreducible Error Region）**：受限于自然语言本身的条件熵 $H(\text{Text})$ 与标注噪声，损失最终触及渐近下界 $E$。

从统计学习理论出发，幂律速率并非神秘魔法：
- **参数化均值估计（$O(1/n)$）**：若估计高斯总体均值 $\hat{\mu} = \frac{1}{n}\sum_i x_i$，均方误差 $\mathbb{E}[(\hat{\mu}-\mu)^2] = \frac{\sigma^2}{n}$，取对数即 $\log(\text{Error}) = -\log n + 2\log\sigma$（斜率为 $-1$）。
- **非参数高维函数逼近（$O(n^{-1/d})$）**：神经网络极其灵活，更接近在 $d$ 维流形上做非参数局部估计。将 $d$ 维单位立方体切分为边长为 $h$ 的网格，共有 $h^{-d}$ 个格子，每格平均分得 $n h^d$ 个样本。令局部偏置与方差平衡，误差按 $n^{-c/d}$ 衰减（课堂示例展示 2D 网格边长 $n^{-1/4}$ 得误差 $n^{-1/2}$，推广到 $d$ 维为 $n^{-1/d}$）。
- **内在维度假说（Bahri et al., 2021）**：这解释了为何语言模型的数据幂律斜率只有 $\beta \approx 0.095\text{–}0.34$，远小于经典参数模型的 $1.0$——因为高维语言/视觉流形的有效内在维度 $d$ 远大于 $1$。

### 1.2 分布偏移、数据重复与算力自适应过滤

| 数据工程维度 | 核心数学规律 / 实证结论 | 工程指导意义 |
| :--- | :--- | :--- |
| **数据配比 / 分布偏移**（Hashimoto, 2021） | 数据构成主要改变幂律的**截距 $\log C(q)$**，几乎不改变斜率 | 在任意算力下，高质量多样化混合都能平行下移整条 Loss 曲线；存在 U 型最优混合比例 |
| **有限数据重复训练**（Muennighoff et al., 2023） | 有效数据量 $D' = U_D + U_D R_D^* \left(1 - e^{-R_D/R_D^*}\right)$ | 重复 $\le 4$ 个 epochs 几乎等同于新数据；$>4$ epochs 边际收益剧减；$\approx 40$ epochs 完全失效 |
| **无限算力过拟合崩溃**（Kim et al. / Stanford） | 固定数据集上无限增加 Epoch（$>8$）或参数（$>600\text{M}$）会导致验证 Loss **反弹恶化** | 缩放定律有适用域边界；同时常规配方只是上界中的“当下下界”，正则化与集成能进一步下移截距 |
| **算力自适应过滤**（Goyal et al.） | 严格过滤池 $E$ 容量小，大算力下重复消费会导致效用被“温和过滤的更大池 $E+D+C$”反超 | **数据清洗阈值不能脱离算力预算（cannot be compute-agnostic）**：小算力猛滤重质量，大算力放宽保数量 |

![Slide 24](/assets/slides/lec09/slide-24.jpg)

---

## 二、模型工程缩放：架构、深度、临界批大小与 $\mu\text{P}$

### 2.1 架构、优化器与深宽比的“可预测性”

Kaplan et al. (2020) 与 Hestness et al. (2017) 确立了**“小规模预测大模型超参数”**的工程范式：
1. **架构与优化器选择**：Transformer 相对于 LSTM、Adam 相对于 SGD 均在中小规模就展现出清晰的截距（甚至斜率）优势，无需烧钱训练超大基线模型即可淘汰劣质选项；但 Tay et al. (2022) 提醒，部分架构（如 Performer、ALBERT）在小尺度与大尺度下的斜率不同，必须画完整缩放曲线而非看单点。
2. **非嵌入参数口径（Non-embedding Parameters）**：当剔除词嵌入层（Embedding）与输出头后，只要层数 $n_{\text{layer}} \ge 2$，不同深宽比的 Transformer 的 `Test Loss vs Non-embedding Params` 会惊人地坍缩到同一条幂律直线上！在高达 **40 倍**的宽高比范围（$d_{\text{model}} / n_{\text{layer}} \in [10, 400]$）与标准 FFN 倍率（$d_{\text{ff}}/d_{\text{model}} \in [1, 4]$）内，预训练 Loss 波动不到 $2\text{–}3\%$。
3. **关键反例 —— 下游任务失配（Tay et al., 2023）**：上游预训练 `Negative Log-Perplexity` 紧密服从参数量幂律，但同一批模型在 `SuperGLUE Accuracy` 等下游任务上却会因为“过浅过宽”（如 `NL6-XXXL`）而严重掉队。因此工程上不能把宽高比推向极端。

### 2.2 临界批大小（Critical Batch Size）与梯度噪声尺度

增大 Batch Size 可以提高多机并行度（减少优化步数 $S$ 从而缩短 Wall-clock 时间），但会降低单样本梯度更新效率（增加总消耗样本数 $E = B \cdot S$）。McCandlish, Kaplan & Amodei (2018) 给出了二者之间的精确双曲线权衡：

$$\left(\frac{S}{S_{\min}} - 1\right) = \left(\frac{E}{E_{\min}} - 1\right)^{-1}, \qquad \mathcal{B}_{\text{crit}} \equiv \frac{E_{\min}}{S_{\min}} \approx \frac{\text{Tr}(\Sigma)}{\|G\|^2}$$

![Slide 38](/assets/slides/lec09/slide-38.jpg)

将 $E = B \cdot S$ 代入权衡方程，解出达到目标损失所需的真实步数 $S(B)$ 与实际计算量折算关系：
$$S(B) = S_{\min}\left(1 + \frac{\mathcal{B}_{\text{crit}}}{B}\right), \qquad E(B) = B \cdot S(B) = E_{\min}\left(1 + \frac{B}{\mathcal{B}_{\text{crit}}}\right)$$

由此直接导出讲义中的算力效率公式（Slide 39）：
$$C_{\min}(C) = \frac{C}{1 + B / \mathcal{B}_{\text{crit}}(L)}, \qquad \mathcal{B}_{\text{crit}}(L) \approx 2.1 \times 10^8 \text{ tokens} \cdot L^{-4.8}$$

<div class="callout" markdown="1">

**工程直觉：Batch Size 并非越大越好，也不是一成不变**
- 当 $B \ll \mathcal{B}_{\text{crit}}(L)$ 时，$E(B) \approx E_{\min}$，处于**完美计算效率区**（多卡并行扩大 $B$ 几乎线性缩短训练时间而不浪费算力）；
- 当 $B = \mathcal{B}_{\text{crit}}(L)$ 时，步数和算力分别为理论极限的 $2\times$（帕累托最优点）；
- 当 $B \gg \mathcal{B}_{\text{crit}}(L)$ 时，新增样本的梯度方差已被充分平均，步数卡在 $S_{\min}$ 无法再降，额外算力被白白浪费；
- 因为 $\mathcal{B}_{\text{crit}}(L) \propto L^{-4.8}$，训练后期 Loss 越低时，真实梯度的信噪比下降，**临界批大小会剧烈增大**——这也是现代大模型常采用 Batch Size Warmup（训练初期用小 Batch、后期切大 Batch）的理论根源。

</div>

### 2.3 $\mu\text{P}$ 与尺度感知学习率迁移

在标准参数化（SP）下，随着模型宽度放大 $r$ 倍，隐藏层激活值与梯度更新幅度随宽度发生偏移，导致最优学习率不断向左漂移（宽模型稍不留神就梯度爆炸）。**最大更新参数化（$\mu\text{P}$, Yang et al., 2022）**通过要求每一层的特征更新量 $\Delta h_l$ 在宽度 $r \to \infty$ 时保持 $\Theta(1)$ 量级，导出如下 AdamW 缩放律（Slide 40）：

| 张量类别 | AdamW 学习率缩放 | 初始化方差缩放 | 输出乘子 Multiplier |
| :--- | :---: | :---: | :---: |
| **二维矩阵参数**（Hidden linear / Attention weights） | $l \to l / r$ | $\sigma \to \sigma / r$ | $\tau \to \tau$ |
| **一维向量与词嵌入**（LayerNorm / Bias / Embedding） | $l \to l$ | $\sigma \to \sigma$ | $\tau \to \tau$ |
| **输出解码头**（`lm_head`：无穷维 $\to$ 有限词表维） | $l \to l / r$（或按输出规范） | $\sigma \to \sigma$（依参数化） | $\tau \to \tau / r$ |

结果是：在宽 $256$ 的代理小模型上扫出的最优学习率，无需重调即可**零样本直接迁移**到宽 $8192$ 以上的超大规模模型（详见 Lecture 11）。

---

## 三、核心数学推导：受约束算力预算 $C = 6ND$ 下的 Chinchilla 最优分配

### 3.1 联合参数化损失函数与优化问题建模

Chinchilla（Hoffmann et al., 2022）将预训练交叉熵损失建模为**不可约自然语言熵 $E$**、**有限模型容量误差 $A / N^\alpha$** 与**有限数据样本误差 $B / D^\beta$** 的可加幂律之和：

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

在给定的总训练浮点计算预算 $C$（单位：FLOPs）下，利用 Lecture 2 推导的稠密 Transformer 计算核算公式 $C \approx 6ND$，我们面临如下带等式约束的非线性规划问题：

$$\min_{N, D > 0} L(N, D) = E + A N^{-\alpha} + B D^{-\beta} \qquad \text{subject to} \qquad 6 N D = C$$

### 3.2 拉格朗日乘子法严格推导闭式解

构造拉格朗日函数（引入乘子 $\lambda$）：

$$\mathcal{L}(N, D, \lambda) = E + A N^{-\alpha} + B D^{-\beta} + \lambda \left(6 N D - C\right)$$

分别对 $N$、$D$ 与 $\lambda$ 求一阶偏导并令其为零：

1. 对模型参数量 $N$ 求导：
   $$\frac{\partial \mathcal{L}}{\partial N} = -\alpha A N^{-\alpha - 1} + 6\lambda D = 0 \implies \alpha A N^{-\alpha} = 6 \lambda N D$$
2. 对训练 Token 数 $D$ 求导：
   $$\frac{\partial \mathcal{L}}{\partial D} = -\beta B D^{-\beta - 1} + 6\lambda N = 0 \implies \beta B D^{-\beta} = 6 \lambda N D$$
3. 联立以上两式（注意右侧同为 $6\lambda ND = \lambda C$），直接消去 $\lambda$，得到**计算最优一阶平衡条件**：
   $$\alpha A N^{-\alpha} = \beta B D^{-\beta}$$

> **物理含义**：在计算有效前沿（Efficient Frontier）上，“把最后 1 FLOP 花在增大模型参数 $N$ 上所降低的 Loss 边际收益”必须精确等于“把这 1 FLOP 花在多训数据 Token $D$ 上所降低的 Loss 边际收益”。

接下来将约束 $D = \frac{C}{6N}$ 代入平衡条件解出 $N_{\text{opt}}(C)$：

$$\alpha A N^{-\alpha} = \beta B \left(\frac{C}{6N}\right)^{-\beta} = \beta B \left(\frac{C}{6}\right)^{-\beta} N^{\beta}$$

将含 $N$ 的项移至左侧，常数与 $C$ 移至右侧：

$$N^{\alpha + \beta} = \left(\frac{\alpha A}{\beta B}\right) \left(\frac{C}{6}\right)^{\beta}$$

两边同时取 $\frac{1}{\alpha + \beta}$ 次幂，得到**精确闭式最优参数量**：

$$N_{\text{opt}}(C) = G \left(\frac{C}{6}\right)^{a}, \qquad \text{其中 } a = \frac{\beta}{\alpha + \beta}, \quad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$$

同理，由 $D_{\text{opt}}(C) = \frac{C}{6 N_{\text{opt}}(C)}$，立即得到**精确闭式最优训练 Token 量**：

$$D_{\text{opt}}(C) = G^{-1} \left(\frac{C}{6}\right)^{b}, \qquad \text{其中 } b = 1 - a = \frac{\alpha}{\alpha + \beta}$$

### 3.3 为什么 Chinchilla 得出“等比例平衡缩放”（$a \approx b \approx 0.5$）？

从上述闭式指数公式 $a = \frac{\beta}{\alpha + \beta},\ b = \frac{\alpha}{\alpha + \beta}$ 可以一眼看穿一切参数配置规律：
- 恒等式 **$a + b = 1$** 永远成立；
- 在 Chinchilla 论文实证中（以及 Pearce & Song 拟合的 $\alpha = 0.35,\ \beta = 0.37$，或 Chinchilla 表中近似 $\alpha \approx \beta \approx 0.34$）：
  $$a = \frac{0.37}{0.35 + 0.37} \approx 0.51, \qquad b = \frac{0.35}{0.35 + 0.37} \approx 0.49$$
  正因为模型容量缩放指数 $\alpha$ 与数据规模缩放指数 $\beta$ **几乎相等**，最优分配律必然退化为**对称的平方根缩放**：
  $$N_{\text{opt}} \propto C^{0.50}, \qquad D_{\text{opt}} \propto C^{0.50}$$
- 且当 $a \approx b \approx 0.5$ 时，最优 Token-参数比 $D_{\text{opt}} / N_{\text{opt}} \propto C^{b - a} \approx C^0$ 是一个**与算力规模无关的常数**——即著名的 **Chinchilla 20× 法则：$D_{\text{opt}} \approx 20 N_{\text{opt}}$**！

---

## 四、Chinchilla 三大估算方法论与 IsoFLOP 几何直观

Hoffmann et al. (2022) 通过三条完全独立的实验路径验证上述结论：

### 4.1 三种方法对比

| 方法 | 实验采样设计 | 数学提取方式 | 拟合结果 $(a, b)$ | Gopher 预算 ($5.76\times 10^{23}$) 预测 |
| :--- | :--- | :--- | :---: | :---: |
| **Method 1: Envelope（训练曲线下包络）** | 训 $70\text{M}\sim 10\text{B}$ 模型，每个配 4 种 cosine 周期 | 在每个 FLOPs 切片取所有运行曲线最低 Loss 点 | $a=0.50,\ b=0.50$ | $N^* = 67\text{B},\ D^* = 1.5\text{T}$ |
| **Method 2: IsoFLOP Profiles（等算力剖面）** | 固定若干 $C$，扫不同 $N$（cosine 周期严格对齐总步数） | 对每条抛物线型 Loss-vs-$\log N$ 曲线拟合最小值点 | $a=0.49,\ b=0.51$ | $N^* = 63\text{B},\ D^* = 1.4\text{T}$ |
| **Method 3: Parametric Fit（联合曲面拟合）** | $(N, D)$ 网格上所有最终点 | Huber Loss + L-BFGS 联合拟合 $E + A/N^\alpha + B/D^\beta$ | 原论文 $a=0.46,\ b=0.54$；**Besiroglu 修正后一致 $\approx 0.50$** | 原论文误报 $40\text{B}$；修正后一致 $\approx 65\text{B}\text{–}70\text{B}$ |

### 4.2 ASCII 图解：IsoFLOP 抛物线包络与计算有效前沿外推

```
  左图：IsoFLOP 剖面 (固定算力 C_k = 6 N D)          右图：双对数空间外推 (Log-Log Frontier)
  Loss                                                log(N*)
   ^                                                   ^
   |  \  C1 = 6e18  /   (左侧过小N: 数据过剩/容量瓶颈)    |                        * Gopher 280B (Kaplan偏高)
   |   \____*______/                                   |                    . '
   |      \ C2 = 3e19  /                               |                . '  Kaplan 斜率 a=0.73
   |       \____*_____/                                |            . '
   |          \ C3 = 6e20 /                            |        . '     /  Chinchilla 斜率 a=0.50
   |           \____*____/   (右侧过大N: 严重欠训练)     |      *     /   * Chinchilla 70B (D=1.4T)
   |               \ C4 = 3e21 /                       |    *    /
   |                \____*____/                        |  *   /  <-- 仅由小尺度抛物线谷底 * 外推!
   +-----------------------------> log(N)              +---------------------------------> log(C)
          每条谷底 * 满足 αA/N^α = βB/D^β                    10^18   10^20   10^22   5.76e23
```

![Slide 48](/assets/slides/lec09/slide-48.jpg)

---

## 五、深度剖析：为什么 Kaplan (2020) 与 Chinchilla (2022) 产生如此巨大的分歧？

Kaplan et al. (2020) 给出了 $N_{\text{opt}} \propto C^{0.73},\ D_{\text{opt}} \propto C^{0.27}$——直接导致 **GPT-3 (175B 参数，仅训 300B tokens $\approx 1.7$ tokens/param)** 与 **Gopher (280B 参数，仅训 300B tokens $\approx 1.1$ tokens/param)** 严重过参数化与数据欠训练；而 Chinchilla 以 **70B 参数 + 1.4T tokens（20 tokens/param）** 在相同算力下全面碾压 Gopher。

最新研究（Porian, Wortsman et al. 与 Pearce & Song）彻底查明了这一历史性偏差的**两大工程与数学根源**：

### 5.1 根源一：非嵌入口径 + 极小算力下固定超长 Warmup 与未对齐学习率（Wortsman et al.）

1. **剔除了嵌入层与最后一层 FLOPs（$a: 0.835 \to 0.706$）**：Kaplan 只统计 Transformer 主干层的非嵌入参数 $N_{\setminus E}$ 和算力 $C_{\setminus E}$。对于小模型（如 $1\text{M}\sim 10\text{M}$），词嵌入与 `lm_head` 占总参数与总算力的一大半，忽略它们会系统性地扭曲小算力端的 $N$ 与 $C$ 坐标。
2. **未按算力缩放 Warmup 步数（$a: 0.706 \to 0.602$）**：Kaplan 对所有规模都使用固定步数的 LR Warmup。在极小算力预算下，小模型/短 $D$ 训练总共没几步，几乎全程卡在低学习率 Warmup 阶段尚未充分收敛，使得小模型表现看起来比实际更差、更“需要大参数量”。
3. **未随训练周期调整 LR 衰减与 Batch/LR 调优（$a: 0.602 \to 0.497$）**：Kaplan 从一条固定长余弦衰减曲线上截取中间检查点来充当短 $D$ 结果——在短 $D$ 处学习率根本**尚未衰减下来（un-decayed fixed LR horizon）**，导致 Loss 虚高，进而人为低估了数据项的有效贡献或偏置了包络线斜率！当针对每个算力规模恰当调优 Batch size 与 LR（或者把余弦退火周期末端严格对齐到目标 $D$）后，指数立刻回落到 $0.497$（预测最优规模 $77\text{B}$），与 Chinchilla 完美对齐。

![Slide 51](/assets/slides/lec09/slide-51.jpg)

### 5.2 根源二：非嵌入口径在小尺度区间引起的几何弯曲（Pearce & Song）

Pearce & Song 证明了更纯粹的数学原因：即便**完全没有优化器与 Warmup 瑕疵**，直接拿 Chinchilla 拟合出的真实损失公式 $L(N_T, D) = 482 N_T^{-0.35} + 2085 D^{-0.37} + 1.82$：
- 若横纵坐标采用**总参数 $N_T$ 与总算力 $C_T$**，整条有效前沿呈直线 $N_T^* \propto C_T^{0.51}$；
- 若横纵坐标强行换成**非嵌入参数 $N_{\setminus E} = N_T - N_{\text{emb}}$ 与非嵌入算力 $C_{\setminus E}$**，由于 $N_{\text{emb}}$ 是与宽度成线性而非二次的固定开销，在 Kaplan 实验聚焦的 $N_{\setminus E} \in [10^3, 10^9]$ 小尺度区间内，$(C_{\setminus E}, N_{\setminus E}^*)$ 前沿曲线**天生向下弯曲**！在此局部弯曲段做线性回归，自然会得出 **$N_{\setminus E}^* \propto C_{\setminus E}^{0.78}$**（贴近 Kaplan 的 $0.73$），而到了大模型区斜率最终还是会折回 $0.51$。

![Slide 52](/assets/slides/lec09/slide-52.jpg)

### 5.3 补充：Besiroglu et al. (2024) 修复 Chinchilla 方法 3 拟合漏洞

Chinchilla 原论文用方法 3 拟合出的 $L(N,D) = 1.69 + 406.4/N^{0.34} + 410.7/D^{0.28}$ 之所以出现 $\alpha=0.34 \neq \beta=0.28$（从而得出 $a=0.46, b=0.54$ 偏离 $0.50$），是因为原论文优化代码收敛不良（残差均值偏离零达 $-0.05$）。Besiroglu 等人从论文 PDF 矢量图提取原始数据重新拟合后，残差均值归零，且三个方法全部统一收敛到 **$D_{\text{opt}} / N_{\text{opt}} \approx 20$**。

<div class="callout" markdown="1">

**实操避坑清单：如何正确跑出可靠的计算最优 Scaling Law（Assignment 3 核心准则）**
1. **统一采用总参数与总算力口径（$N_T, C_T = 6N_T D$）**：不要在拟合前沿时剔除词嵌入层与 `lm_head`，否则小尺度区的几何弯曲会把斜率拉偏至 $0.7\text{–}0.8$；
2. **学习率调度必须对齐终点 $D$**：在 IsoFLOP（方法 2）中，每条实验曲线都必须使用完整的余弦退火周期（结束于该运行的总步数），切忌从单条超长训练曲线中截断中间点；
3. **Warmup 步数与 Batch/LR 必须随算力缩放**：小算力运行绝不能沿用大模型固定的千步级 Warmup；理想做法是配合 $\mu\text{P}$ 与按比例缩放的 Warmup（总步数的 $1\%\text{–}5\%$）。

</div>

---

## 六、从“训练最优”走向“推理最优”：交互实验室与过训练权衡

Chinchilla 定律只优化了**单次预训练算力 $C_{\text{train}} = 6ND$**。然而在真实服务部署中，假设模型将被推理服务 $D_{\text{inf}}$ 个 Token（每次推理消耗约 $2N$ FLOPs），总生命周期算力成本为：

$$C_{\text{total}} = C_{\text{train}} + C_{\text{inf}} = 6 N D_{\text{train}} + 2 N D_{\text{inf}}$$

如果预期推理总量 $D_{\text{inf}} \gg D_{\text{train}}$（例如开源的 Llama 3 8B / 70B 或 Mistral 7B 将被全球开发者运行数万亿次推理），哪怕模型尺寸缩小一半导致预训练需要多喂数倍 Token（甚至多花一点总训练算力），只要在部署期能省下巨大的 KV Cache 显存占用与内存带宽瓶颈（Memory-Bandwidth Bound Decode 延迟直接正比于模型参数 $N$），这笔账就绝对划算！这正是现代 LLM 普遍从 $20\times$ 迈向 $100\times\text{–}2000\times$ **过训练（Over-training）** 的经济学必然。

请在下方交互实验室中调节**总训练算力预算 $\log_{10}(C)$** 与 **Token-to-Param 倍率 ($D/N$)**，直观观测 Chinchilla 最优配置 $(N^*, D^*)$、过训练带来的 Loss 微小代价（$+ \Delta L$）以及面向推理端获得的模型尺寸缩减与 Decode 加速倍数：

<div data-widget="cs336-chinchilla"></div>

---

## 深度推导与自测练习

{% details 自测题 1：利用拉格朗日乘子法验证“非对称幂律”下的算力分配比例 %}

**题目**：假设某特定模态（例如代码或视觉离散 Token）满足参数化损失函数
$$L(N, D) = 1.50 + \frac{200}{N^{0.40}} + \frac{500}{D^{0.20}}$$
且计算预算约束仍为 $C = 6ND$。
1. 请推导计算最优参数量 $N_{\text{opt}}(C)$ 与最优数据量 $D_{\text{opt}}(C)$ 随算力 $C$ 缩放的幂指数 $a$ 和 $b$；
2. 随着总算力预算 $C$ 扩大 $1000$ 倍，该模态下最优的 Token-to-Param 比例 $D_{\text{opt}} / N_{\text{opt}}$ 是保持不变、增大还是减小？具体变化多少倍？

**完整解析**：

1. **求闭式幂指数 $a$ 和 $b$**：
   由正文推导的公式，给定 $\alpha = 0.40$， $\beta = 0.20$：
   $$a = \frac{\beta}{\alpha + \beta} = \frac{0.20}{0.40 + 0.20} = \frac{1}{3} \approx 0.333$$
   $$b = \frac{\alpha}{\alpha + \beta} = \frac{0.40}{0.40 + 0.20} = \frac{2}{3} \approx 0.667$$
   即 $N_{\text{opt}}(C) \propto C^{1/3}$，而 $D_{\text{opt}}(C) \propto C^{2/3}$。
2. **分析 $D_{\text{opt}} / N_{\text{opt}}$ 的缩放趋势**：
   $$\frac{D_{\text{opt}}(C)}{N_{\text{opt}}(C)} \propto C^{b - a} = C^{\frac{2}{3} - \frac{1}{3}} = C^{1/3}$$
   当算力 $C$ 扩大 $1000 = 10^3$ 倍时：
   - 模型参数量仅需扩大 $1000^{1/3} = 10$ 倍；
   - 训练 Token 量则需扩大 $1000^{2/3} = 100$ 倍；
   - 因此最优比例 $D_{\text{opt}} / N_{\text{opt}}$ **不是常数，而是增大为原来的 $10$ 倍**！（注意：在 $\alpha > \beta$ 时，减小数据项误差需要更多 Token，因此新增算力应当更多向 $D$ 倾斜。）

{% enddetails %}

{% details 自测题 2：开篇工程实战 —— 10,000 张 B200 训练一个月的 Chinchilla 算力规划 %}

**题目**：回到 Slide 02 的情景：你的朋友借给你 **$10{,}000$ 张 NVIDIA B200 GPU**，使用期为 **30 天**。已知单张 B200 的稠密 BF16 峰值算力约为 $2250\text{ TFLOPS}$（即 $2.25 \times 10^{15}\text{ FLOP/s}$），假设大规模分布式训练达到的集群有效利用率 $\text{MFU} = 40\%$。
1. 计算 30 天内你能投入的总有效训练算力 $C$（单位：FLOPs）；
2. 若严格遵循 Chinchilla 最优比例（$C = 6ND$ 且 $D = 20 N$），计算你应当设计的模型参数量 $N^*$ 与训练 Token 量 $D^*$；
3. 如果考虑未来开源部署极高的推理负载，决定采用类似 Llama 3 的“过训练”比例 $D / N = 200$，在**相同总训练算力 $C$** 下，新的模型参数量 $N'$ 与训练 Token 量 $D'$ 分别是多少？

**完整解析**：

1. **总有效算力预算 $C$**：
   - 30 天总秒数：$T = 30 \times 86{,}400 = 2.592 \times 10^6\text{ s}$
   - 集群实际有效算力吞吐：
     $$P_{\text{eff}} = 10{,}000 \times (2.25 \times 10^{15}\text{ FLOP/s}) \times 0.40 = 9.0 \times 10^{18}\text{ FLOP/s}$$
   - 总训练计算量 $C$：
     $$C = P_{\text{eff}} \cdot T = 9.0 \times 10^{18} \times 2.592 \times 10^6 \approx 2.33 \times 10^{25}\text{ FLOPs}$$
   （这正是 GPT-4 / Llama 3 405B 级别的训练算力规模！）
2. **Chinchilla 训练最优配置（$D = 20 N$）**：
   由 $C = 6 N (20 N) = 120 N^2$：
   $$N^* = \sqrt{\frac{2.33 \times 10^{25}}{120}} = \sqrt{1.944 \times 10^{23}} \approx 4.41 \times 10^{11} = 441\text{B 参数}$$
   $$D^* = 20 \times 441\text{B} \approx 8.82\text{T tokens}$$
3. **面向推理的 $200\times$ 过训练配置（$D' = 200 N'$）**：
   由 $C = 6 N' (200 N') = 1200 (N')^2$：
   $$N' = \sqrt{\frac{2.33 \times 10^{25}}{1200}} \approx 1.39 \times 10^{11} = 139\text{B 参数}$$
   $$D' = 200 \times 139\text{B} \approx 27.9\text{T tokens}$$
   （工程注记：现实中很难找到 $27.9\text{T}$ 高质量不重复文本语料，因此需要结合 Slide 24 的 Muennighoff 重复衰减律与多模态/合成数据，或在达到语料上限如 $15\text{T}$ tokens 时调整为更高的 $N$ 如 $250\text{B}$ 或使用 $405\text{B}$ 模型，正如 Llama 3 405B 训了 $15.6\text{T}$ tokens 约为 $38.5\times$ 参数量！）

{% enddetails %}

{% details 自测题 3：辨析 Kaplan 偏差与临界批大小陷阱 %}

**题目**：某团队在复现语言模型 Scaling Laws 时，遇到了以下两个异常现象。请结合本讲知识解释原因并给出修复方案：
1. 他们在 $10^{17}\text{–}10^{19}$ FLOPs 范围内跑了一系列模型，全部采用统一固定 $2000$ 步的 LR Warmup 和固定 $100\text{K}$ 步的余弦衰减调度（在达到预算时直接截断）。结果拟合出 $N_{\text{opt}} \propto C^{0.76}$，与 Chinchilla 的 $0.50$ 相差甚远；
2. 他们在 $N=1\text{B}$ 模型上发现：将全局 Batch Size 从 $0.5\text{M}$ tokens 提升到 $4\text{M}$ tokens（扩展 $8\times$ GPU 卡数）时，在 Loss 降到 $3.5$ 的训练前期，收敛速度几乎没有加快（浪费了大量算力）；但到了 Loss 接近 $2.0$ 的后期，$4\text{M}$ tokens 的并行加速却相当明显。

**完整解析**：

1. **现象 1 原因与修复**：
   - **原因**：同时犯了 Kaplan (2020) 与 Wortsman et al. 指出的核心错误——固定 $2000$ 步 Warmup 在小算力/短步数运行中占比过高，且在固定 $100\text{K}$ 步余弦曲线中途截断意味着短 $D$ 试验在**学习率几乎未衰减**的高噪声状态下结束，严重惩罚了小模型大 $D$ 或短周期试验，导致拟合斜率向大模型端大幅倾斜（$0.76$）。
   - **修复**：若采用 Chinchilla Method 2（IsoFLOP），必须针对**每一个**算力预算与 $(N, D)$ 组合，把余弦衰减周期 $T_{\text{cosine}}$ 严格设为其总训练步数 $D / B$，并随步数缩放 Warmup 比例（如总步数的 $1\%\text{–}5\%$）及使用 $\mu\text{P}$ 缩放学习率。
2. **现象 2 原因与修复**：
   - **原因**：直接受**临界批大小幂律 $\mathcal{B}_{\text{crit}}(L) \propto L^{-4.8}$**（Slide 39）支配。在训练初期 $L \approx 3.5$ 时，$\mathcal{B}_{\text{crit}}(3.5) \approx 2.1 \times 10^8 \times 3.5^{-4.8} \approx 5.1 \times 10^5$ tokens（约 $0.5\text{M}$ tokens）。此时采用 $4\text{M}$ Batch Size 已满足 $B \approx 8 \mathcal{B}_{\text{crit}}$，落入 McCandlish 曲线的“无效缩放区”，算力效率暴跌至 $\frac{1}{1+8} \approx 11\%$！而到了后期 $L \approx 2.0$ 时，$\mathcal{B}_{\text{crit}}(2.0) \approx 2.1 \times 10^8 \times 2.0^{-4.8} \approx 7.5 \times 10^6$ tokens，此时 $4\text{M} < \mathcal{B}_{\text{crit}}$，重新回到高效线性缩放区。
   - **修复**：采用 **Batch Size Warmup（渐进增大批大小）**——训练前期使用约 $0.5\text{M}$ tokens 的小 Batch，随着 Loss 下降平滑提升至 $4\text{M}$ tokens。

{% enddetails %}
