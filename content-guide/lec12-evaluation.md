前 11 讲构建了从 CUDA/Triton 核函数、3D 并行到 Scaling Laws 与推理系统的完整算力引擎；而从第 12 讲开始，课程重心转向决定模型“学什么”与“变成什么”的上层目标：**评测（Evaluation）**、**数据（Data，L13–L14）**与**后训练对齐（Post-Training，L15–L17）**。在工程实践中，评测本质上扮演着整个大模型研发闭环中的**不可微目标函数（Non-differentiable Objective Function）**：你选择测量什么指标，就会驱动数据配比、SFT 配方与 RLVR 奖励函数向该指标收敛。

本精学版在完整讲义的基础上，聚焦四个决定评测科学性与工程可信度的核心定量机制：
1. **跨分词器信息论公平性**：Token-level Perplexity 为何失效，以及 Bits-Per-Byte (`BPB`) / `BPC` 的严格归一化推导；
2. **偏好评测的统计校准**：Bradley-Terry 潜变量模型、Elo 极大似然拟合、Fisher 信息置信区间与长度/文风去偏回归；
3. **数据污染的统计假设检验**：N-gram 重叠、Min-$K\%$ Prob 与序列可交换性置换检验（Order Exchangeability Test）的 $p$ 值推导；
4. **智能体与推理的 Cost-Capability 帕累托前沿**：$\text{Agent} = (\theta, \mathcal{S}, B)$ 耦合体系、$\text{pass}@k$ 无偏估计、多轮上下文二次方成本与模型路由边界。

---

## 系统全景：大模型评测分层谱系与防污染校验流水线

在实际研发流水线中，不同阶段的评测指标服务于截然不同的决策目标——内部研发需要低方差、平滑外推的连续信号（BPB/Loss），而外部选型与安全准入需要高生态效度、抗污染且隔离沙盒化的离散行为评测。下面的系统架构图展示了CS336 第 12 讲的完整评测谱系与统计校验管线：

```text
+---------------------------------------------------------------------------------------------------+
|                             大模型全栈评测分层谱系与效度校验流水线 (L12)                              |
+---------------------------------------------------------------------------------------------------+
|                                                                                                   |
|  [Layer 1: 内部连续平滑信号 (Pre-training & Scaling Laws)]                                         |
|   序列概率 p_θ(x_1:T) ──> 交叉熵 NLL ──> 归一化至字节/字符: BPB = (-Σ log2 p) / B_UTF8              |
|   * 用途: IsoFLOP / μP 消融实验、nanoGPT speedrun；缺陷: 惩罚非关键 token、无法测工具调用              |
|                                        │                                                          |
|                                        ▼                                                          |
|  [Layer 2: 静态知识、推理与安全边界 (Closed-Ended & Adversarial)]                                   |
|   ├─ 知识考试: MMLU (4选1, 饱和) ──> MMLU-Pro (10选1 + CoT) ──> GPQA (博士级) ──> HLE (多模态2500题)  |
|   ├─ 纯粹推理: ARC-AGI-1/2 (静态网格归纳) ──> ARC-AGI-3 (交互式动态游戏环境, 当前 < 1%)              |
|   └─ 安全边界: HarmBench (510有害行为) / AIR-Bench (314监管类目) + GCG 离散梯度越狱迁移测试          |
|                                        │                                                          |
|                                        ▼                                                          |
|  [Layer 3: 开放式偏好评测 (Open-Ended Chat & Debiasing)]                                           |
|   真实 Prompt ──> 盲测成对采样 (A vs B) ──> Bradley-Terry MLE: P(i≻j) = 1 / (1 + e^(-(θ_i - θ_j)))  |
|   └─ 自动裁判校准: AlpacaEval 2.0 (逻辑回归扣除 Δlen 偏置) / WildBench (Checklist CoT 裁判, r=0.984) |
|                                        │                                                          |
|                                        ▼                                                          |
|  [Layer 4: 沙盒化智能体评测 (Agent = LM θ + Scaffold S + Budget B)]                                 |
|   Docker 隔离容器 + 外部状态读写 + 多轮 Tool-Use 循环                                                 |
|   ├─ SWE-bench / SWE-rebench (PR 补丁 + 单元测试)     ├─ Terminal-Bench 2.0 (89 通用命令行任务)      |
|   ├─ Cybench (40 CTF 渗透任务, 人类 FST 难度标尺)      └─ MLE-bench (75 Kaggle 竞赛, 奖牌阈值)       |
|                                        │                                                          |
|                                        ▼                                                          |
|  [Validity & Contamination Gate: 效度与数据污染统计检验门控]                                        |
|   1. 白盒语料 N-gram 重叠检测  2. 灰盒 Min-K% 尾概率检验  3. 黑盒序列顺序可交换性置换检验 (p-value)   |
|   4. 基准审计: SWE-bench Verified / Platinum 错题清洗 / Docent LLM Trace 轨迹审计                  |
|   5. 生态效度校准: GDPVal (44 职业) / MedHELM (121 临床任务) / Clio (隐私聚类) / OpenRouter 真实流量  |
+---------------------------------------------------------------------------------------------------+
```

<div class="callout" markdown="1">

**核心认知跃迁：评测是在给“构念”寻找可观测代理变量**  
所有评测争议的根源都在于 `abstract construct → concrete metric` 的代理误差（Proxy Gap）：MMLU 名为“语言理解”实测事实记忆；Chatbot Arena 名为“对话质量”实则混杂长度与谄媚风格偏置；Agent 榜单纯报分数常把 Scaffold 工程技巧的功劳错误归因于底座模型。工程上必须同时监控**信噪比（方差）**、**生态效度（Realism）**与**内在效度（Validity）**。

</div>

---

## 一、信息论基石：Perplexity、BPC 与跨分词器公平性（BPB）

### 1.1 从序列似然到困惑度（PPL）的严格定义

给定测试集序列 $D = (x_1, x_2, \dots, x_T)$（长度为 $T$ 个 token），自回归语言模型 $p_\theta$ 将联合概率分解为条件概率连乘：

$$
p_\theta(D) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})
$$

平均每 token 的负对数似然（NLL，自然底数下单位为 **nats/token**）与困惑度定义为：

$$
\mathcal{L}_{\text{NLL}}(D) = -\frac{1}{T} \sum_{t=1}^{T} \ln p_\theta(x_t \mid x_{<t}), \qquad \text{PPL}_{\text{tok}}(D) = \left(\frac{1}{p_\theta(D)}\right)^{\frac{1}{T}} = \exp\big(\mathcal{L}_{\text{NLL}}(D)\big)
$$

直观物理意义：$\text{PPL}_{\text{tok}} = K$ 等价于模型在预测下一个 token 时，平均而言相当于在 $K$ 个等概率候选词中做均匀随机猜测。

### 1.2 为什么 Token-level PPL 不能跨分词器比较？

假设同一篇英语测试语料 $D$ 的原始 UTF-8 字节长度为 $B$ 字节。对比两个模型 $M_A$ 与 $M_B$，它们**对整段文本赋予了完全相同的真实联合概率 $p(D)$**，但采用了不同的 BPE 分词器：
- 模型 $A$ 词表较小（如 32K），将 $D$ 切分为 $T_A = 1000$ 个 token；
- 模型 $B$ 词表较大（如 128K），将 $D$ 切分为 $T_B = 750$ 个 token。

计算两者的 Token-level Perplexity（设 $-\ln p(D) = 2302.585$ nats）：

$$
\text{PPL}_{\text{tok}}(A) = \exp\!\left(\frac{2302.585}{1000}\right) = \exp(2.3026) \approx 10.00
$$

$$
\text{PPL}_{\text{tok}}(B) = \exp\!\left(\frac{2302.585}{750}\right) = \exp(3.0701) \approx 21.54
$$

**结论触目惊心**：两个模型对原文的压缩能力与概率建模精度**完全相同**，但仅仅因为 $M_B$ 的分词器压缩率更高（单 token 承载信息量更大），其 Token-level PPL 反而看起来“恶化”了 **2.15 倍**！

### 1.3 跨模型公平标尺：BPB 与 BPC 的换算推导

为了彻底消除分词器粒度的干扰，必须将总信息量（以 $\log_2$ 计，单位为 **bits**）分摊到**与词表无关的物理单位**上——即原始 UTF-8 字节数 $B_{\text{UTF-8}}(D)$ 或字符数 $C(D)$，分别得到 **Bits-Per-Byte (`BPB`)** 与 **Bits-Per-Character (`BPC`)**：

$$
\text{BPB}(D) = \frac{-\log_2 p_\theta(D)}{B_{\text{UTF-8}}(D)} = \frac{-\sum_{t=1}^{T} \ln p_\theta(x_t \mid x_{<t})}{B_{\text{UTF-8}}(D) \cdot \ln 2} = \frac{T}{B_{\text{UTF-8}}(D)} \cdot \frac{\mathcal{L}_{\text{NLL}}(D)}{\ln 2}
$$

其中压缩比 $r = \frac{B_{\text{UTF-8}}(D)}{T}$ 即为平均每个 token 包含的字节数（Bytes per token）。回顾讲义中的 GPT-2 零样本评测原表，对于不同分词机制的模型，只有 `enwik8 (BPB)` 与 `text8 (BPC)` 这两列指标具备跨词表可比性！

![GPT-2 零样本评测原表：注意 enwik8 采用 BPB、text8 采用 BPC 作为跨分词器公平压缩率指标](/assets/images/gpt2-perplexity.png)

### 1.4 伪装困惑度与多选题对数似然归一化陷阱

在 **LAMBADA** 或 **HellaSwag** 等基于似然排序的完形/多选任务中，若直接比较选项 $c_k$ 的联合对数概率 $\ln p_\theta(c_k \mid \text{prompt}) = \sum_{j=1}^{|c_k|} \ln p_\theta(w_{k,j} \mid \text{prompt}, w_{k,<j})$，系统会严重偏向**token 数更少（更短）的选项**（因为每多乘一个小于 1 的概率就会额外扣减负对数似然）。常见归一化策略对比如下：

| 归一化方式 | 计算公式 | 适用场景与偏差特征 |
| :--- | :--- | :--- |
| **原始联合似然** | $\sum_{j=1}^{\|c_k\|} \ln p(w_{k,j} \mid \cdot)$ | 严重偏好短选项，仅适用于等长词预测（如 LAMBADA 单词预测） |
| **按 Token 长度均值** | $\frac{1}{\|c_k\|_{\text{tok}}} \sum_j \ln p(w_{k,j} \mid \cdot)$ | 消除 token 长度偏置，但仍受不同选项分词粒度差异影响 |
| **按字符 / 字节长度均值** | $\frac{1}{\|c_k\|_{\text{byte}}} \sum_j \ln p(w_{k,j} \mid \cdot)$ | **最公平**（等价于最小化选项条件 BPB），常用于 `lm-eval-harness` 的 `acc_norm` |
| **PMI 互信息修正** | $\ln p(c_k \mid \text{prompt}) - \ln p(c_k \mid \text{uncond})$ | 扣除选项自身在先验语料中的高频词优势（如常见短语偏置） |

---

## 二、开放式偏好评测的统计校准：Bradley-Terry、Elo 与去偏回归

当评测进入 Chatbot Arena、AlpacaEval 与 WildBench 等开放式对话领域，确定性答案消失，评测变成对成对偏好数据 $\mathcal{D} = \{(i_m, j_m, y_m)\}_{m=1}^M$（其中 $y_m \in \{1, 0\}$ 表示模型 $i_m$ 击败 $j_m$ 或落败）的统计推断问题。

### 2.1 Bradley-Terry 潜变量模型与 Elo 标度映射

设 $N$ 个参赛模型各自拥有一个隐含真实能力参数 $\theta = (\theta_1, \dots, \theta_N) \in \mathbb{R}^N$（为保证可辨识性，通常施加零均值或锚定约束，如 $\theta_0 = 0$ 或 $\sum_i \theta_i = 0$）。**Bradley-Terry (BT) 模型**假定模型 $i$ 击败模型 $j$ 的概率服从 Logistic 分布：

$$
P(i \succ j \mid \theta) = \sigma(\theta_i - \theta_j) = \frac{1}{1 + \exp\big(-(\theta_i - \theta_j)\big)}
$$

将其乘以尺度因子 $\frac{400}{\ln 10} \approx 173.7178$ 并加上基准偏置 $R_0$（如 $1000$ 或 $1500$），即可得到讲义中的 **Elo 胜率公式**：

$$
R_i = R_0 + \frac{400}{\ln 10} \theta_i \implies P(i \succ j) = \frac{1}{1 + 10^{(R_j - R_i)/400}}
$$

### 2.2 为什么 Chatbot Arena 不用经典在线 Elo 更新，而用 BT-MLE？

国际象棋中经典的在线更新规则为 $R_i \leftarrow R_i + K (y - \hat{p}_{ij})$，但在大模型评测中存在严重缺陷：**结果强烈依赖于比赛发生的先后顺序**（近期比赛权重呈指数衰减，方差大）。

因此 Chatbot Arena（LMArena）实际采用**全量成对数据的静态极大似然估计（BT-MLE）**，最大化如下凹对数似然函数（对 $\theta$ 为严格凹函数，保证全局唯一最优解）：

$$
\ell(\theta) = \sum_{m=1}^{M} \Big[ y_m \ln \sigma(\theta_{i_m} - \theta_{j_m}) + (1 - y_m) \ln \big(1 - \sigma(\theta_{i_m} - \theta_{j_m})\big) \Big]
$$

**置信区间（Confidence Intervals）的推导**：
对数似然的负 Hessian 矩阵即为观测 Fisher 信息矩阵 $\mathcal{I}(\hat{\theta}) = -\nabla^2 \ell(\hat{\theta})$：

$$
\mathcal{I}_{ii}(\hat{\theta}) = \sum_{m:\, i \in \{i_m, j_m\}} \hat{p}_{i_m j_m}(1 - \hat{p}_{i_m j_m}), \qquad \mathcal{I}_{ij}(\hat{\theta}) = -\sum_{m:\, \{i_m, j_m\}=\{i,j\}} \hat{p}_{ij}(1 - \hat{p}_{ij})
$$

在渐近正态性下，能力估计的协方差矩阵近似为 $\text{Cov}(\hat{\theta}) \approx \mathcal{I}(\hat{\theta})^+$（伪逆），从而单模型 Elo 分数的标准误满足 $\text{SE}(R_i) \propto 1 / \sqrt{n_i^{\text{eff}}}$（实践中 Arena 采用成对自助法 Sandwich/Bootstrap 抽样计算 95% 置信区间）。这也解释了为何新模型上线初期只有几百场投票时置信区间极宽、排名波动剧烈。

![Arena AI 甜菜沙拉盲测对比与 LMArena 文本排行榜：注意排名相近模型间仅差 1–5 Elo 分，若缺乏置信区间检验极易过度解读排名差异](/assets/images/arena-beets.png)

![Arena AI (LMArena) 文本排行榜示例：第一名至第七名分差在 15 Elo 分以内](/assets/images/lmarena-leaderboard.png)

### 2.3 LLM-as-a-Judge 的长度与位置偏置：AlpacaEval 2.0 去偏推导

在自动裁判（如 GPT-4 Judge）中，未经校准的胜率极易被“冗余长文”操纵。**AlpacaEval 2.0**（Dubois et al., 2024）将观察到的裁判胜负二元结果 $y \in \{0, 1\}$ 建模为三类特征的广义线性模型（逻辑回归）：

$$
\text{logit}\, P(m \succ b \mid z_m, z_b, x) = \underbrace{\beta_m}_{\text{模型固有质量效应}} + \underbrace{\gamma \cdot \tanh\!\left(\frac{\text{len}(z_m) - \text{len}(z_b)}{\sigma_{\Delta L}}\right)}_{\text{长度混淆效应}} + \underbrace{\delta \cdot \text{pos}}_{\text{位置先后偏置}}
$$

在拟合全部样本估计出 $(\hat{\beta}_m, \hat{\gamma}, \hat{\delta})$ 后，**长度控制胜率（LC Win Rate）**强行令两模型回复长度差 $\text{len}(z_m) - \text{len}(z_b) = 0$ 且消除位置偏置（$\text{pos}=0$），仅保留模型的固有质量项：

$$
\text{WinRate}_{\text{LC}}(m) = \sigma(\hat{\beta}_m)
$$

可以看到在 AlpacaEval 2.0 排行榜上，某些模型原始 Win Rate 很高（例如因回复极长而占便宜），但在 LC Win Rate 修正后排名回落；而 **WildBench** 则进一步通过给裁判提供**逐题定制的 Checklist**（相当于把宏观打分拆解为多条原子事实核查点），将与 Chatbot Arena Elo 的相关系数推高至 **0.984**。

![AlpacaEval 2.0 榜单：LC Win Rate 有效抑制了冗余回复的刷榜行为](/assets/images/alpacaeval-leaderboard.png)

![WildBench Checklist 评测流程及与 Chatbot Arena Elo 0.984 相关性](/assets/images/wildbench.png)

---

## 三、数据污染的统计假设检验：N-gram、Min-K% 与序列可交换性

当预训练语料封闭不透明时，如何用统计证据判定模型 $p_\theta$ 是否“偷看”了测试集 $D = (e_1, e_2, \dots, e_K)$？现有方法按模型访问权限可分为三层：

| 检验方法 | 访问权限要求 | 核心统计量 | 优势与固有盲区 |
| :--- | :--- | :--- | :--- |
| **N-gram / 子串重叠** | **白盒访问原始语料** | 语料库中是否存在测试样本连续 $n$-gram（如 13-gram） | 直观可审计；但闭源模型无法使用，且极易被同义改写或格式微调绕过 |
| **Min-$K\%$ Prob** | **灰盒（Token 对数概率）** | 样本中概率最低的 $K\%$ token 的平均对数似然 | 无需访问训练语料；但对高先验概率常见句误报率高，难区分领域拟合与逐字背诵 |
| **序列顺序可交换性检验** | **黑盒/灰盒（整段 Log-prob）** | 原始顺序 $\pi_0(D)$ 与随机打乱顺序 $\pi_r(D)$ 的联合对数似然差 | **零假设检验统计严谨（精确 $p$ 值）**；仅需少数样本即可检测出文件级连带记忆 |

### 3.1 序列可交换性置换检验（Order Exchangeability Test）数学推导

Oren et al.（[arXiv:2310.17623](https://arxiv.org/pdf/2310.17623)）提出的检验利用了一个极其优美且几乎无需额外假设的对称性原理——**独立样本在测试集文件中的排列顺序是任意的（Exchangeable）**。

![基于序列顺序可交换性的污染检验：对比原始规范顺序与随机打乱顺序下模型对数概率的差异](/assets/images/contamination-exchangeability.png)

**形式化假设检验**：
设基准测试集 $D = (e_1, e_2, \dots, e_K)$ 按原始发布文件（如 JSONL / CSV）中的规范顺序 $\pi_0 = (1, 2, \dots, K)$ 排列。将其拼接成一个长上下文序列输入模型（或按窗口切块 $S$），计算整段序列在**原始顺序**下的联合对数似然（等价于序列级交叉熵负值）：

$$
T(\pi_0) = \ln p_\theta\big(e_{\pi_0(1)}, e_{\pi_0(2)}, \dots, e_{\pi_0(K)}\big) = \sum_{k=1}^{K} \ln p_\theta\big(e_{\pi_0(k)} \mid e_{\pi_0(<k)}\big)
$$

- **零假设 $H_0$（无文件级顺序污染）**：模型在预训练期间从未见过按规范顺序 $\pi_0$ 连续存储的测试集文件，或各个样本之间相对顺序在预训练分布中具有**可交换性（Exchangeability）**。因此在 $H_0$ 下，对所有 $K!$ 个置换 $\pi \in S_K$，检验统计量 $T(\pi)$ 服从**完全相同的分布**。
- **备择假设 $H_1$（存在测试集文件级泄露）**：测试集以原始文件形态被爬虫抓入预训练语料，模型在“读到第 $k-1$ 题后预测第 $k$ 题”时激活了上下文记忆，导致 $T(\pi_0)$ 系统性高于随机打乱后的置换 $T(\pi_r)$。

**蒙特卡洛精确置换 $p$ 值（Exact Permutation $p$-value）**：
在预算允许下随机抽取 $M$ 个均匀随机置换 $\pi_1, \dots, \pi_M \sim \text{Uniform}(S_K)$（工程上通常将 $D$ 划分为若干包含连续数题的**Shard/Window**，在窗口内做局部置换以控制计算开销），计算：

$$
p\text{-value} = \frac{1 + \sum_{r=1}^{M} \mathbb{I}\big[T(\pi_r) \ge T(\pi_0)\big]}{M + 1}
$$

注意分子加 $1$、分母加 $1$（包含 $\pi_0$ 自身）是保证置换检验在任意有限次采样 $M$ 下严格控制 Type I Error（$\mathbb{P}_{H_0}(p\text{-value} \le \alpha) \le \alpha$）的标准修正。当 $M = 999$ 且没有任何一个随机置换超越原始顺序时，即可给出 $p \le 0.001$ 的污染实锤。

<div class="callout" markdown="1">

**工程警示：可交换性检验的适用边界（False Negative 提醒）**  
若模型团队将基准样本**打散后混入合成数据**、或以**单条样本微调（SFT）且每次打乱 epoch 顺序**的方式进行“定向刷榜”，样本间的跨题顺序相关性会被破坏，此时 Order Exchangeability Test 可能无法检出污染（出现假阴性）。因此生产级的效度治理必须配合 **Fresh Evals（LiveCodeBench）** 与 **完全隔离的 Private Evals** 多重防线。

</div>

---

## 四、智能体系统归因与 Cost-Capability 帕累托前沿

### 4.1 $\text{Agent} = \text{Language Model} + \text{Agent Scaffold}$ 的系统分解

在 SWE-bench、Terminal-Bench、Cybench 与 MLE-bench 上，评测对象不再是单次前向推理的裸模型 $\theta$，而是由三元组定义的复合执行系统：

$$
\mathcal{A} = (\theta, \mathcal{S}, B)
$$

其中：
- **底座模型 $\theta$**：决定单步代码生成、推理规划与工具语法遵循能力；
- **脚手架 $\mathcal{S}$**：包含系统提示词模板、显式 Todo 规划器、层级 Sub-agent 上下文隔离、持久化文件记忆及错误回退重试策略；
- **执行预算 $B = (C_{\text{tok}}, K_{\text{steps}}, T_{\text{wall}})$**：限制了最大 Token 消耗、最大交互轮数与挂钟超时时间（如 MLE-bench 划分的 12h vs 24h 档位）。

![SWE-bench 与 SWE-rebench：智能体需在真实隔离仓库中通过多轮编辑与测试运行完成任务](/assets/images/swebench.png)

![Terminal-Bench Docker 沙盒与 Cybench CTF 交互循环架构对比](/assets/images/terminal-bench.png)

![Cybench Agent 交互状态机：Memory 维护反思、规划与观测历史，驱动多轮命令执行](/assets/images/cybench.png)

### 4.2 多轮交互的 KV-Cache 成本非线性爆炸与 Pass@k 无偏估计

在智能体多轮循环中，假设第 $t$ 轮新产生的动作与终端观测长度为 $\Delta L_t$，若无法有效命中 **Prefix Caching（前缀 KV 缓存）**，经过 $T$ 轮交互后的总计算输入 Token 成本呈**二次方增长**：

$$
C_{\text{input}} = \sum_{t=1}^{T} \left(L_0 + \sum_{s=1}^{t-1} \Delta L_s\right) \approx L_0 T + \frac{1}{2} \overline{\Delta L} \cdot T^2
$$

而一旦通过 **层级委派（Hierarchical Delegation）** 将子任务隔离进干净的 Sub-agent 上下文，或通过 Prefix Caching 复用前序 KV Cache（见第 10 讲推理系统），总重算成本才能退化为线性 $\mathcal{O}(T)$。

另一方面，智能体与代码评测常允许通过采样 $N$ 条轨迹取最优结果（Best-of-$N$ 或 $\text{pass}@k$）。直接计算“前 $k$ 次尝试是否成功”具有极高方差；Chen et al. 给出的**无偏估计量**从 $N \ge k$ 次独立样本中统计成功次数 $c$：

$$
\widehat{\text{pass}@k} = 1 - \frac{\binom{N - c}{k}}{\binom{N}{k}} = 1 - \prod_{j=0}^{k-1} \left(1 - \frac{c}{N - j}\right)
$$

### 4.3 推理模型的相变与 Cost-Capability 帕累托最优路由

观察讲义中 **ARC-AGI** 与 **Artificial Analysis Cost vs Intelligence** 的两组关键实证数据：
1. **能力相变**：在纯预训练缩放时代，ARC-AGI-1/2 几乎停滞在 0%；直至引入 **Test-time Compute（推理模型 o1/o3）** 与 **Agentic Coding** 才先后引发两次阶跃；然而转向需要实时试错探索的交互环境 **ARC-AGI-3** 后，前沿模型得分再度跌至 **0.10%–0.50%**。
2. **帕累托前沿（Pareto Frontier）**：在部署选型时，并非只看榜单第一名。如果模型 $A$ 智能指数为 60、运行成本为 \$4,000，而轻量级模型 $B$ 智能指数为 52、成本仅 \$180，同时通过多次独立采样（$\text{pass}@k$）或路由策略（简单任务走 $B$、疑难任务走 $A$），复合系统往往能严格支配（dominate）单一昂贵模型。

![ARC-AGI-1/2 演进与 ARC-AGI-3 交互式环境挑战：揭示推理模型突破与未知交互环境的巨大缺口](/assets/images/arc-agi-results.png)

![ARC-AGI-3 交互环境与首批模型低分表现（最高仅 0.50%）](/assets/images/arc-agi-3-results.png)

![Artificial Analysis 智能指数与运行成本（USD，对数坐标）：绿色左上象限定义工程选型的帕累托前沿](/assets/images/artificial-analysis-cost.png)

<div class="callout" markdown="1">

**工程实战原则：严禁脱离开销谈准确率**  
在评审任何推理模型或 Agent 论文时，必须核对三项归一化控制变量：
1. **是否固定了总推理 Token / 美元预算 $B$**？（消耗 10 倍思考 Token 换取 2% 提升不一定是帕累托改进）；
2. **是否固定了同一个 Agent Scaffold $\mathcal{S}$**？（如 Terminal-Bench 2.0 上同一底座模型 `Gemini 3.1 Pro` 搭配 `TongAgents` 为 80.2%，搭配 `Terminus-KIRA` 为 74.8%，差距高达 5.4 个百分点）；
3. **测试轨迹是否经过 Docent 类异常审计**？（排除测试脚本过松引起的伪成功）。

</div>

---

## 五、深度推导与自测实战练习

{% details 练习 1：跨分词器 Perplexity 陷阱与 BPB 公平换算（定量计算） %}

**题目背景**：  
某研究团队在同一个纯英文文档测试集 $D$ 上对比两个自回归模型 $M_1$ 和 $M_2$。已知该测试集原始 UTF-8 字节总数为 $B_{\text{UTF-8}}(D) = 400{,}000\text{ bytes}$。
- 模型 $M_1$ 使用 32K BPE 词表，将 $D$ 切分为 $T_1 = 100{,}000$ 个 token，测得 Token-level 平均交叉熵损失 $\mathcal{L}_{\text{NLL}, 1} = 2.00\text{ nats/token}$；
- 模型 $M_2$ 使用 128K BPE 词表，将 $D$ 切分为 $T_2 = 80{,}000$ 个 token，测得 Token-level 平均交叉熵损失 $\mathcal{L}_{\text{NLL}, 2} = 2.40\text{ nats/token}$。

**问题**：
1. 分别计算 $M_1$ 和 $M_2$ 的 Token-level Perplexity（$\text{PPL}_{\text{tok}}$），若直接按 $\text{PPL}_{\text{tok}}$ 排序会得出什么结论？
2. 分别计算 $M_1$ 和 $M_2$ 的 **Bits-Per-Byte (`BPB`)** 以及整篇文档的联合对数概率 $\ln p(D)$，真实概率建模能力更强的是哪个模型？

---

**完整解答**：

1. **计算 Token-level Perplexity**：
   $$
   \text{PPL}_{\text{tok}}(M_1) = e^{\mathcal{L}_{\text{NLL}, 1}} = e^{2.00} \approx 7.389
   $$
   $$
   \text{PPL}_{\text{tok}}(M_2) = e^{\mathcal{L}_{\text{NLL}, 2}} = e^{2.40} \approx 11.023
   $$
   若错误地直接对比 $\text{PPL}_{\text{tok}}$，会误以为 $M_1$（7.389）远优于 $M_2$（11.023）。

2. **计算整篇文档联合对数似然与 BPB**：
   首先计算整篇文档的总负对数似然（Total NLL, nats）：
   $$
   -\ln p_1(D) = T_1 \cdot \mathcal{L}_{\text{NLL}, 1} = 100{,}000 \times 2.00 = 200{,}000\text{ nats}
   $$
   $$
   -\ln p_2(D) = T_2 \cdot \mathcal{L}_{\text{NLL}, 2} = 80{,}000 \times 2.40 = 192{,}000\text{ nats}
   $$
   因为 $192{,}000 < 200{,}000$，实际上 $\ln p_2(D) = -192{,}000 > \ln p_1(D) = -200{,}000$，即 **$M_2$ 为同一份真实文本赋予的联合概率是 $M_1$ 的 $e^{8000}$ 倍**！

   进一步换算为标准 $\text{BPB}$（取 $\ln 2 \approx 0.69315$）：
   $$
   \text{BPB}(M_1) = \frac{200{,}000}{400{,}000 \times \ln 2} = \frac{0.5}{0.69315} \approx 0.7213\text{ bits/byte}
   $$
   $$
   \text{BPB}(M_2) = \frac{192{,}000}{400{,}000 \times \ln 2} = \frac{0.48}{0.69315} \approx 0.6925\text{ bits/byte}
   $$

**工程结论**：$M_2$（0.6925 BPB）显著优于 $M_1$（0.7213 BPB）。跨不同分词器对比语言模型时，**必须统一换算至 BPB 或 BPC**，严禁直接对比 token 级困惑度。

{% enddetails %}

{% details 练习 2：Chatbot Arena 中 Bradley-Terry Elo 差值与置信区间估计（统计推导） %}

**题目背景**：  
在 Chatbot Arena 盲测中，模型 $A$ 与模型 $B$ 累计直接交锋 $n = 400$ 局（假设无平局，仅考虑一对一双盲比较近似），其中模型 $A$ 获胜 $w = 240$ 局，模型 $B$ 获胜 $160$ 局。已知模型 $B$ 的基准 Elo 为 $R_B = 1480$。

**问题**：
1. 根据 Bradley-Terry 极大似然估计（MLE），计算模型 $A$ 的胜率 $\hat{p}_{AB}$、潜变量差值 $\hat{\theta}_A - \hat{\theta}_B$ 以及模型 $A$ 的估计 Elo 分数 $\hat{R}_A$；
2. 利用观测 Fisher 信息量计算差值 $\Delta \hat{\theta} = \hat{\theta}_A - \hat{\theta}_B$ 的渐近标准误 $\text{SE}(\Delta \hat{\theta})$，并据此给出 $\Delta R = \hat{R}_A - R_B$ 的 **95% 渐近置信区间**（取 $z_{0.975} = 1.96$）；判断 $A$ 是否在 5% 显著性水平下显著强于 $B$。

---

**完整解答**：

1. **MLE 胜率与 Elo 估计**：
   仅考虑两模型直接对决时，对数似然 $\ell(\Delta\theta) = w \ln \sigma(\Delta\theta) + (n - w) \ln(1 - \sigma(\Delta\theta))$ 的一阶导数为零给出：
   $$
   \hat{p}_{AB} = \sigma(\Delta\hat{\theta}) = \frac{w}{n} = \frac{240}{400} = 0.60
   $$
   对 Logistic 函数求逆（logit 变换）：
   $$
   \Delta\hat{\theta} = \ln\!\left(\frac{\hat{p}_{AB}}{1 - \hat{p}_{AB}}\right) = \ln\!\left(\frac{0.60}{0.40}\right) = \ln(1.5) \approx 0.4055
   $$
   映射到 400 分制 Elo 标度（$\frac{400}{\ln 10} \approx 173.7178$）：
   $$
   \Delta \hat{R} = \frac{400}{\ln 10} \cdot \Delta\hat{\theta} = 400 \cdot \log_{10}(1.5) \approx 400 \times 0.17609 \approx +70.44\text{ Elo}
   $$
   因此模型 $A$ 的估计 Elo 为：
   $$
   \hat{R}_A = 1480 + 70.44 = 1550.44
   $$

2. **Fisher 信息与 95% 置信区间**：
   对数似然二阶导数的负值（即 Fisher 信息量）为：
   $$
   \mathcal{I}(\Delta\hat{\theta}) = -\frac{\partial^2 \ell}{\partial (\Delta\theta)^2} = n \cdot \hat{p}_{AB}(1 - \hat{p}_{AB}) = 400 \times 0.60 \times 0.40 = 96.0
   $$
   渐近标准误（Delta 法直接线性缩放至 Elo 标度）：
   $$
   \text{SE}(\Delta\hat{\theta}) = \frac{1}{\sqrt{\mathcal{I}(\Delta\hat{\theta})}} = \frac{1}{\sqrt{96.0}} \approx 0.10206
   $$
   $$
   \text{SE}(\Delta\hat{R}) = 173.7178 \times 0.10206 \approx 17.73\text{ Elo}
   $$
   因此 $\Delta R$ 的 95% 置信区间为：
   $$
   70.44 \pm 1.96 \times 17.73 = 70.44 \pm 34.75 = [35.69,\; 105.19]\text{ Elo}
   $$
   由于置信区间完全位于 $0$ 以上，在 $\alpha = 0.05$ 水平下可以判定模型 $A$ 显著强于模型 $B$。

**延伸洞察**：反过来想，如果两个模型在 LMArena 上仅差 **5 Elo 分**（对应 $\Delta\theta \approx 0.0288$，真实胜率仅为 $50.72\%$ vs $49.28\%$），要达到 $\text{SE}(\Delta R) \le 2.5$ 以在 95% 置信水平下稳定区分两者，需要多少场有效对决？计算 $\text{SE}(\Delta\theta) \le \frac{2.5}{173.72} \approx 0.0144 \implies n \approx \frac{1}{0.25 \times 0.0144^2} \approx \mathbf{19{,}290}$ **场直接对决**！这就是为什么榜首相差几分的模型往往共享同一个置信区间并列第一。

{% enddetails %}

{% details 练习 3：可交换性污染检验与 Cost-Capability Pass@k 路由优化（综合实践） %}

**题目背景**：  
**Part A（污染检验）**：某开源社区怀疑商业模型 $M$ 在预训练阶段完整背诵了某 100 题基准集 $D$ 的原始 JSONL 文件。研究者将前 50 题分为 5 个连续块（每块 10 题），固定每块内原始顺序，或对其随机置换得到 $M = 199$ 组随机排序样本 $\pi_1, \dots, \pi_{199}$ 并调用 API 测算整段序列的联合对数概率 $T(\pi)$。实测原始规范顺序 $\pi_0$ 的得分为 $T(\pi_0) = -1842.3$，而在 $199$ 次随机置换中仅有 $1$ 次置换得分高于 $-1842.3$（其余 $198$ 次均低于该值，均值 $-1910.5$）。

**Part B（Agent 预算与 Pass@k 帕累托决策）**：在某个 Docker 编程基准（Terminal-Bench 类任务）上，系统架构师面临两个方案（总 API 预算严格锁定为每次任务 **\$0.30**）：
- **方案 X（昂贵强模型单次运行）**：单次调用成本 \$0.30，单次成功率 $p_X = 0.72$（预算仅够 $k=1$）。
- **方案 Y（高性价比模型 + 并行采样验证器）**：单次调用成本 \$0.06，经过 10 次试运行统计出成功 3 次（即 $N=10, c=3$）。借助 Docker 单元测试自带免费确定性验证，预算 \$0.30 允许并行采样 $k = 5$ 次并提交首个通过测试的解。

**问题**：
1. 在 Part A 中计算精确置换 $p$-value；在显著性水平 $\alpha = 0.01$（或 $\alpha = 0.05$）下能否拒绝“无顺序污染”的零假设 $H_0$？
2. 在 Part B 中利用 Chen et al. 无偏公式计算方案 Y 在 $k=5$ 时的 $\widehat{\text{pass}@5}$，并与方案 X 在相同 \$0.30 预算下的成功率比较，应选择哪个方案？

---

**完整解答**：

1. **Part A：精确置换 $p$-value 计算**：
   代入带边界修正的精确置换公式（$M = 199$，超越次数 $\sum_{r=1}^{199} \mathbb{I}[T(\pi_r) \ge T(\pi_0)] = 1$）：
   $$
   p\text{-value} = \frac{1 + 1}{199 + 1} = \frac{2}{200} = 0.010
   $$
   **统计判定**：在 $\alpha = 0.05$ 水平下（且恰好落在 $\alpha = 0.01$ 边界上），可以**拒绝零假设 $H_0$**，表明模型对原始规范顺序 $\pi_0$ 存在统计显著的记忆偏好，强力提示该基准集原始文件存在预训练数据污染。若需达到 $p < 0.001$ 的高置信度，只需将随机置换采样次数提高至 $M \ge 999$ 即可。

2. **Part B：$\widehat{\text{pass}@5}$ 无偏估计与帕累托决策**：
   对于方案 Y（$N = 10, c = 3, k = 5$），先计算连续 5 次全部抽到失败样本（共 $N - c = 7$ 个失败样本）的组合概率：
   $$
   \frac{\binom{10 - 3}{5}}{\binom{10}{5}} = \frac{\binom{7}{5}}{\binom{10}{5}} = \frac{\frac{7 \times 6}{2}}{\frac{10 \times 9 \times 8 \times 7 \times 6}{120}} = \frac{21}{252} = \frac{1}{12} \approx 0.0833
   $$
   因此方案 Y 的无偏 $\text{pass}@5$ 估计值为：
   $$
   \widehat{\text{pass}@5}(Y) = 1 - \frac{1}{12} = \frac{11}{12} \approx 91.67\%
   $$
   （注意：若用朴素有偏估计 $1 - (1 - 0.3)^5 \approx 83.19\%$，在 $N$ 较小时会严重低估真实并行增益！）

   **帕累托对比**：在**完全相同的 \$0.30 任务预算**下：
   - 方案 X（强模型 $k=1$）：**72.00%**；
   - 方案 Y（性价比模型 + 免费单元测试验证器 $k=5$）：**91.67%**。
   方案 Y 凭借**存在确定性验证器（Verifier）**与更低的单次推理成本，在相同成本下将任务解决率提升了近 20 个百分点，严格处于 Cost-Capability 帕累托最优前沿上！这也是在软件工程与数学推理等“**可验证领域**”中，Test-time Sampling / Routing 能够击败单一昂贵模型的数学本质。

{% enddetails %}
