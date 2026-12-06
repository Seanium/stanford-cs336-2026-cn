本精学指南深入剖析 **Stanford CS336 Lecture 15：中训练（Mid-training）、监督微调（SFT）与偏好对齐（RLHF / DPO）** 的数学原理与底层系统工程。预训练赋予模型广泛的世界知识与下一个词元预测分布，而“预训练之后（Post-training）”的三级流水线——**退火中训练、监督微调与强化学习偏好对齐**——则负责在不破坏基座知识的前提下，重塑策略输出分布、激活长上下文与工具调用能力，并将推理与生成行为对齐至可验证或人类偏好的目标函数。

---

## 全栈视角与核心工程瓶颈（Context & Learning Map）

在完整的 LLM 训练栈中，不同阶段承担截然不同的数学角色与系统负载特征：

| 训练阶段 | 核心优化视角 | 数据形态 | 典型规模与计算特征 | 解决的核心瓶颈 |
| :--- | :--- | :--- | :--- | :--- |
| **Pre-training（预训练）** | 无条件/自回归分布拟合 $\max_\theta \sum \log p_\theta(x_t \mid x_{<t})$ | 万亿级网页、代码、书籍语料 | 占总算力 $>95\%$；纯 Compute-bound 稠密/MoE 吞吐 | 构建基座知识表示、语言规律与上下文学习（ICL）能力 |
| **Mid-training（中训练/退火）** | 分布平滑迁移 + 学习率衰减退火（WSD Decay） | 高质量百科、长上下文拼接、合成推理/指令混合 | 数十亿至数千亿 Tokens；长序列激活显存与 Context Parallel 压力增大 | 避免直接 SFT 带来的灾难性遗忘；扩展上下文窗口（4K→128K） |
| **SFT（监督微调）** | 条件行为克隆 $\max_\theta \sum_{t \in \text{resp}} \log \pi_\theta(y_t \mid x, y_{<t})$ | 格式化对话、工具调用 JSON、安全边界样本 | 千级至百万级样本；单模型训练，需精确 **Loss Masking** | 提取预训练能力、建立对话模板与工具调用语法格式 |
| **Preference Alignment（偏好对齐）** | KL 约束策略优化 $\max_\pi \mathbb{E}[r(x,y)] - \beta \mathbb{D}_{\text{KL}}(\pi \| \pi_{\text{ref}})$ | 成对偏好 $(x, y_w, y_l)$ 或在线 Rollout + 奖励模型 | 2～4 个大模型驻留显存；PPO 受限于自回归解码带宽（Memory-bandwidth bound） | 跨越生成-验证鸿沟（G-V Gap），抑制幻觉与不安全输出，优化整体轨迹质量 |

---

## Mid-Training 与 SFT 工程细节：退火配方、Chat Template 与 Loss Masking

### 1. Mid-training 与长上下文退火（Dolmino / Llama-3 / Qwen / MiniCPM）

现代前沿模型普遍采用 **Warmup–Stable–Decay（WSD）** 或两阶段学习率调度，将“中训练”直接嵌入预训练末期的退火（Annealing / Decay）阶段：

![MiniCPM 稳定期与衰减期数据配比对比](/assets/slides/lec15/slide-30.jpg)

1. **知识与指令平滑过渡**：在稳定期（Stable Stage）维持通用的互联网与代码分布（如 MiniCPM 中 Code Pretrain 25%、CommonCrawl_Chn 25%、Dolma 24%）；进入衰减期（Decay Stage）后学习率逐步下降，同时大幅提高 Wikipedia、高质量推理合成数据（Math_Synthetic / Open Web Math）及格式化 SFT 样本（UltraChat / ShareGPT4 / Code_SFT）的比例。因为学习率正在衰减，模型既能吸收高密度指令格式，又不会像独立 SFT 那样剧烈覆盖早期预训练权重（避免灾难性遗忘）。
2. **长上下文退火（Long-Context Annealing）**：如 Llama-3（8K → 128K）与 Qwen/Dolmino 的实践所示，若在整个预训练阶段都跑 128K 序列，Attention 的 $O(L^2)$ 计算与 Activation 显存成本将不可承受。因此在主预训练阶段使用 4K–8K 短序列最大化 Token 吞吐，仅在最后的 Mid-training 退火阶段切换至 32K–128K 打包文档（配合逐步增大 RoPE 底频 $\theta_{\text{base}}$，如从 $10{,}000$ 调至 $500{,}000+$），即可用不到 $5\%$ 的额外算力完成长上下文泛化。

### 2. SFT 对话模板（Chat Template）与 Prompt Loss Masking

在学术代码与工业框架中，SFT 数据并非原始纯文本，而是通过特殊控制词元（Special Control Tokens）序列化为多轮对话流。以典型的 ChatML 格式为例：

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
Explain Bradley-Terry model concisely.<|im_end|>
<|im_start|>assistant
The Bradley-Terry model defines pairwise preference probability as...<|im_end|>
```

构建训练张量 `input_ids` 与 `labels` 时，**必须对非助手（System / User / 模板标记）词元执行 Loss Masking（即令对应位置的 `label = -100`）**：

```python
# 伪代码：SFT 序列构造与 Prompt Loss Masking
# input_ids: [SYS_TOKENS..., USER_TOKENS..., ASST_HEADER..., RESP_TOKENS..., EOS]
# labels:    [-100, ...,     -100, ...,      -100, ...,      RESP_TOKENS..., EOS]

logits = model(input_ids).logits  # [B, L, V]
shift_logits = logits[:, :-1, :].contiguous()
shift_labels = labels[:, 1:].contiguous()

# PyTorch CrossEntropyLoss 默认 ignore_index=-100，自动屏蔽 Prompt 部分梯度
loss = F.cross_entropy(
    shift_logits.view(-1, shift_logits.size(-1)),
    shift_labels.view(-1),
    ignore_index=-100,
)
```

<div class="callout" markdown="1">
**工程警示：为什么不能省略 Prompt Loss Masking？**
1. **梯度容量浪费与风格污染**：用户提示词（User Prompt）包含大量口语、拼写错误或非目标格式。若对 Prompt 计算交叉熵损失，模型会浪费大量梯度更新去拟合“用户是如何提问的”，甚至学会在助手回复中复读或续写用户的提问风格。
2. **注意 Multi-turn 与 EOS 掩码**：在多轮对话打包训练时，仅保留每一轮 `<|im_start|>assistant\n` **之后**直到该轮 `<|im_end|>`（含 `<|im_end|>` 本身！）的标签，确保模型学会在回答完毕后准确发射停止符（EOS）。若误把 `<|im_end|>` 也 mask 为 `-100`，模型在推理时将无法停止生成（无限复读）。
</div>

### 3. SFT 数据的两大陷阱：尾部知识幻觉与安全误拒权衡

- **行为克隆与尾部知识幻觉（Schulman 2023 / Gekhman 2023）**：当 SFT 强制模型拟合预训练权重中不存在的冷门事实时，模型在 Epoch 10 之前先拟合已知事实，之后开始死记硬背未知事实（Train Unknown 上升），同时验证集泛化准确率反而下跌——实质是教会了模型“遇到不知道的问题也要自信地猜一个答案”。
- **安全微调与误拒率（VR vs FRR）**：在 Llama 3 等实践中，仅投入对抗越狱样本会导致模型对良性边界词（如“如何杀死一个 Linux 进程”）过度拒答（False Refusal Rate, FRR 飙升）。必须按比例混入外观相似但实际无害的 **Borderline Prompts**，同时注意到小模型（8B）需要比大模型（70B）更高的安全样本占比才能压低违规率。

---

## 奖励建模与 KL 约束 RLHF 目标的完整数学推导

当任务从“模仿示范”转向“优化偏好”时，我们需要将不可微的人类偏好转化为可优化的目标函数，并推导如何从双模型 PPO 化简为单阶段 DPO。

### 第一步：Bradley-Terry 成对偏好模型与奖励模型训练

假设存在潜在的真实标量奖励函数 $r^*(x, y) \in \mathbb{R}$。给定提示词 $x$ 与两条候选回复 $(y_w, y_l)$（其中 $y_w \succ y_l$ 表示 $y_w$ 被偏好），**Bradley-Terry（BT）模型**假设人类选择 $y_w$ 优于 $y_l$ 的概率由两者的奖励差值经 Sigmoid 函数给出：
$$P^*(y_w \succ y_l \mid x) = \frac{\exp(r^*(x, y_w))}{\exp(r^*(x, y_w)) + \exp(r^*(x, y_l))} = \sigma\!\big(r^*(x, y_w) - r^*(x, y_l)\big)$$
其中 $\sigma(z) = \frac{1}{1 + e^{-z}}$。

给定静态偏好数据集 $\mathcal{D} = \{(x^{(i)}, y_w^{(i)}, y_l^{(i)})\}_{i=1}^N$，我们参数化一个奖励模型 $r_\phi(x, y)$（通常将 SFT 模型的最后一层词表投影矩阵替换为 $d_{\text{model}} \to 1$ 的标量线性头），通过最小化负对数似然（二元交叉熵）进行极大似然估计：
$$\mathcal{L}_{\text{RM}}(r_\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\right]$$

**关键性质——平移不变性（Shift Invariance）**：若将奖励函数替换为 $r'(x, y) = r(x, y) + c(x)$（对同一提示词 $x$ 下所有回复加上任意仅依赖 $x$ 的常数偏置 $c(x)$），差值 $r'(x, y_w) - r'(x, y_l)$ 保持不变，因此对应的偏好分布完全等价。这解释了为何工业界在训练后常对 RM 输出做均值归零归一化（Zero-centering），也为后续 DPO 消去配分函数 $Z(x)$ 埋下伏笔。

### 第二步：KL 约束 RLHF 目标与闭式最优策略推导

![DPO 从 RLHF 公式导出闭式最优策略](/assets/slides/lec15/slide-56.jpg)

在 RLHF 策略优化阶段，我们希望最大化策略 $\pi_\theta$ 获得的期望奖励，同时通过 KL 散度惩罚防止 $\pi_\theta$ 偏离初始 SFT 参考策略 $\pi_{\text{ref}}$ 过远（防止语言能力退化或钻奖励模型的空子）：
$$\max_{\pi} \; J(\pi) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi(y \mid x)}\big[r(x, y)\big] - \beta \, \mathbb{E}_{x \sim \mathcal{D}}\!\left[\mathbb{D}_{\text{KL}}\big(\pi(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big)\right]$$

下面在**非参数策略空间**（即允许 $\pi(\cdot \mid x)$ 为任意合法离散概率分布）下，无需任何启发式近似，直接通过配方法给出 $J(\pi)$ 的全局唯一闭式最优解：

1. **展开 KL 散度**：对固定提示词 $x$，目标中的内部期望为：
   $$J_x(\pi) = \sum_{y} \pi(y \mid x) \left[r(x, y) - \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right] = -\beta \sum_{y} \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta} r(x, y)\right)}$$

2. **引入归一化配分函数 $Z(x)$**：定义仅依赖于 $x$ 的配分函数（Partition Function）：
   $$Z(x) = \sum_{y} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$$
   并构造一个新的合法概率分布 $\pi^*(y \mid x)$：
   $$\pi^*(y \mid x) \triangleq \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$$
   显然 $\pi^*(y \mid x) \ge 0$ 且 $\sum_y \pi^*(y \mid x) = 1$。

3. **重写目标为 KL 散度**：将 $\pi_{\text{ref}}(y \mid x)\exp(\frac{1}{\beta}r(x,y)) = Z(x)\pi^*(y \mid x)$ 代回 $J_x(\pi)$：
   $$J_x(\pi) = -\beta \sum_{y} \pi(y \mid x) \log \frac{\pi(y \mid x)}{Z(x)\pi^*(y \mid x)} = -\beta \sum_{y} \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi^*(y \mid x)} + \beta \log Z(x) \sum_{y} \pi(y \mid x)$$
   因为 $\sum_y \pi(y \mid x) = 1$，上式精确化简为：
   $$J_x(\pi) = -\beta \, \mathbb{D}_{\text{KL}}\big(\pi(y \mid x) \,\|\, \pi^*(y \mid x)\big) + \beta \log Z(x)$$

4. **确定全局最大值**：由于 $\beta > 0$ 且 $\mathbb{D}_{\text{KL}}(\pi \| \pi^*) \ge 0$（当且仅当 $\pi \equiv \pi^*$ 时取等号），而 $\beta \log Z(x)$ 与 $\pi$ 无关，因此最大化的唯一闭式解正是：
   $$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$$

### 第三步：反解隐式奖励并代入 Bradley-Terry 导出 DPO 损失

![DPO 目标推导与关键三步](/assets/slides/lec15/slide-57.jpg)

对闭式最优策略两边取自然对数并整理，将真实奖励 $r(x, y)$ 用最优策略 $\pi^*$ 和参考策略 $\pi_{\text{ref}}$ 表示出来：
$$\log \pi^*(y \mid x) = \log \pi_{\text{ref}}(y \mid x) + \frac{1}{\beta} r(x, y) - \log Z(x)$$
$$\implies r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

现在将这一关系代入 Bradley-Terry 偏好概率公式 $P^*(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$：
$$r(x, y_w) - r(x, y_l) = \left[\beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} + \beta \log Z(x)\right] - \left[\beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} + \beta \log Z(x)\right]$$
因为 $y_w$ 与 $y_l$ 共享同一个提示词 $x$，难以计算（需要遍历指数级词表序列空间求和）的配分函数项 $\beta \log Z(x)$ **完美抵消**！

用可学习的策略模型 $\pi_\theta$ 替代 $\pi^*$，即得到 **DPO（Direct Preference Optimization）损失函数**：
$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

### 第四步：DPO 梯度推导与隐式预测误差权重分析

![DPO 梯度更新公式拆解](/assets/slides/lec15/slide-58.jpg)

记隐式奖励为 $\hat{r}_\theta(x, y) \triangleq \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$，令差值 $u_\theta = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$。利用恒等式 $\frac{d}{du} \log \sigma(u) = \frac{\sigma(u)(1 - \sigma(u))}{\sigma(u)} = 1 - \sigma(u) = \sigma(-u)$，对单条样本损失 $-\log\sigma(u_\theta)$ 求关于参数 $\theta$ 的梯度：
$$\nabla_\theta \big(-\log \sigma(u_\theta)\big) = -\sigma(-u_\theta) \, \nabla_\theta u_\theta$$
注意到 $\nabla_\theta \log \pi_{\text{ref}}(y \mid x) = 0$（参考模型冻结），因此：
$$\nabla_\theta u_\theta = \beta \left(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\right)$$
代回并取期望，即得 DPO 精确梯度公式：
$$\nabla_\theta \mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\beta \, \mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\underbrace{\sigma\!\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)}_{\text{隐式奖励预测误差权重 } w_\theta} \Big(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\Big)\right]$$

**为什么该权重 $w_\theta = \sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w))$ 缺一不可？**
- 若没有这个 Sigmoid 动态系数（即朴素地对好样本做 $+\nabla \log \pi(y_w|x)$、对坏样本做 $-\nabla \log \pi(y_l|x)$），由于负对数似然没有下界，模型会持续推低 $\log \pi(y_l|x) \to -\infty$，在神经网络共享参数效应下连带摧毁整个语言分布，引发**语言退化/乱码崩溃**。
- 在 DPO 中，一旦 $\hat{r}_\theta(x, y_w) \gg \hat{r}_\theta(x, y_l)$，权重 $w_\theta \to 0$，自动停止对该样本对施加过度的负梯度惩罚。

### 第五步：无参考模型与长度归一化变体（SimPO & ORPO）

标准 DPO 仍存在两个工程痛点：(1) 训练期必须额外计算冻结参考模型 $\pi_{\text{ref}}$ 的前向传播；(2) 未对序列长度归一化导致长序列隐式奖励绝对值偏大，或推理期生成准则（平均对数似然）与训练准则（总对数似然）失配。

| 算法变体 | 核心目标函数（单样本形式） | 参考模型 $\pi_{\text{ref}}$ | 核心设计动机 |
| :--- | :--- | :---: | :--- |
| **DPO** | $-\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)$ | 需要（冻结） | 严格对应 KL 约束 RLHF 闭式最优解 |
| **DPO-norm** | $-\log \sigma\!\left(\frac{\beta}{|y_w|}\log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \frac{\beta}{|y_l|}\log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)$ | 需要（冻结） | 消除序列长度 $|y|$ 对对数似然累加的偏置（Tülu 3 最高分 `57.3`，但对 $\beta$ 敏感） |
| **SimPO** | $-\log \sigma\!\left(\frac{\beta}{|y_w|}\log \pi_\theta(y_w|x) - \frac{\beta}{|y_l|}\log \pi_\theta(y_l|x) - \gamma\right)$ | **不需要** | 直接对齐推理期的长度归一化平均对数似然，以目标 Margin $\gamma > 0$ 替代 $\pi_{\text{ref}}$ 约束 |
| **ORPO** | $\mathcal{L}_{\text{SFT}}(y_w) - \lambda \log \sigma\!\left(\log \frac{\text{odds}_\theta(y_w|x)}{\text{odds}_\theta(y_l|x)}\right)$ | **不需要** | 将 SFT 交叉熵损失与胜率比（Odds Ratio, $\text{odds}=\frac{P}{1-P}$）惩罚融合为**单阶段**训练，无需先 SFT 再 DPO |

---

## PPO 策略优化机制：Token 级 MDP、GAE 与 Clipping

虽然 DPO 极大简化了工程管线，但在高难度推理与多轮复杂偏好任务中，**On-policy PPO**（以及无 Critic 的 **GRPO**）依然展现出显著的上限优势（如 Ivison et al. 2024 中 PPO 达到 `62.8` vs DPO `61.0`）。在代码实现中，PPO 将自回归生成建模为 **Token 级马尔可夫决策过程（MDP）**：

1. **状态、动作与 Per-Token KL 奖励塑形（Reward Shaping）**：
   - 状态 $s_t = (x, y_{<t})$，动作 $a_t = y_t \in \mathcal{V}$。
   - 奖励模型 $r_\phi(x, y)$ 仅在生成结束符 `EOS`（即 $t = T$）时给出整条轨迹的标量分数；为了将稀疏的轨迹级奖励传回每个 Token 并锚定参考分布，每个时间步 $t$ 的实际即时奖励构造为：
     $$R_t = -\beta \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})} + \mathbb{I}[t = T] \cdot r_\phi(x, y)$$
     （注：实务中也常采用无偏且保证非负的 $k_3$ KL 估计器，或将 $-\beta \text{KL}_t$ 作为外部损失项加入总 Loss）。

2. **广义优势估计（GAE, Generalized Advantage Estimation）**：
   引入独立参数的**价值网络（Critic，$V_\psi(s_t)$，通常从 RM 初始化）**预测每个前缀状态 $s_t$ 的期望未来累计回报。单步 TD 误差（Temporal Difference Residual）为：
   $$\delta_t = R_t + \gamma V_\psi(s_{t+1}) - V_\psi(s_t)$$
   通过指数加权平均得到低方差、低偏差的 **GAE 优势估计**（通常 LLM 中折扣因子 $\gamma = 1.0$，$\lambda \in [0.95, 1.0]$）：
   $$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{T-t} (\gamma \lambda)^l \delta_{t+l}$$
   而 Critic 的训练目标则是最小化价值预测均方误差 $\mathcal{L}_{\text{VF}}(\psi) = \frac{1}{2}\big(V_\psi(s_t) - (\hat{A}_t + V_{\psi_{\text{old}}}(s_t))\big)^2$（常带类似 Clipping）。

3. **PPO-Clip 策略代理目标**：
   为了在一次 Rollout 采样的经验池上安全执行多轮 Mini-batch 梯度更新，计算新旧策略的概率比 $\rho_t(\theta) = \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\theta_{\text{old}}}(y_t \mid s_t)}$，并最大化裁剪代理目标：
   $$\mathcal{L}_{\text{PPO-Clip}}(\theta) = \mathbb{E}_t\!\left[\min\!\Big(\rho_t(\theta)\hat{A}_t,\; \text{clip}\big(\rho_t(\theta), 1-\epsilon, 1+\epsilon\big)\hat{A}_t\Big)\right]$$
   （通常 $\epsilon \approx 0.2$）。若 $\hat{A}_t > 0$（好动作），一旦 $\rho_t(\theta) > 1+\epsilon$，梯度立即置零，防止策略单步更新过猛；若 $\hat{A}_t < 0$（坏动作），一旦 $\rho_t(\theta) < 1-\epsilon$ 同样截断，保障训练不发生崩溃。

---

## 系统显存、通信与训练管线深度对比：SFT vs DPO vs PPO

从 AI 系统架构师视角看，**SFT、DPO 与 PPO 之间最大的鸿沟并非数学公式，而是显存驻留模型数量、KV Cache 推理开销与集群通信拓扑的指数级跃迁**。

### 1. ASCII 系统架构图：4 模型 PPO vs 2 模型 DPO 流水线

```text
================================================================================
[方案 A] 标准 PPO 在线强化学习流水线 —— 4 个完整 LLM 同时参与运行 (Actor+Critic+Ref+RM)
================================================================================
  Prompts (x)
      |
      v
+-------------------------------------------------------------------+
| Stage 1: On-Policy Rollout Generation (Decode Bandwidth-Bound)    |
|  [Actor pi_theta_old] --- 自回归逐Token解码(KV Cache瓶颈) ---> y  |
+-------------------------------------------------------------------+
      | (x, y) 序列长度 L = L_prompt + L_resp
      v
+-------------------------------------------------------------------+
| Stage 2: Forward Scoring (Prefill-like Compute-Bound, No Grad)    |
|  +-----------------------+   +-----------------------+            |
|  | Frozen Ref pi_ref     |   | Frozen RM r_phi       |            |
|  | -> log pi_ref(y_t|.)  |   | -> 标量奖励 r(x, y)   |            |
|  +-----------------------+   +-----------------------+            |
|  +-----------------------+   +-----------------------+            |
|  | Actor pi_theta_old    |   | Critic V_psi (Train)  |            |
|  | -> log pi_old(y_t|.)  |   | -> 每token价值 V(s_t) |            |
|  +-----------------------+   +-----------------------+            |
+-------------------------------------------------------------------+
      | 计算 per-token KL 惩罚 & GAE 优势函数 A_t
      v
+-------------------------------------------------------------------+
| Stage 3: PPO Optimization Step (Forward + Backward + AllReduce)   |
|  - 可训练模型 1: [Actor pi_theta] (Weights+Grads+FP32 AdamW States)|
|  - 可训练模型 2: [Critic V_psi]   (Weights+Grads+FP32 AdamW States)|
+-------------------------------------------------------------------+

================================================================================
[方案 B] 离线 DPO 优化流水线 —— 仅 2 个模型 (Policy + Frozen Ref)，无 Rollout
================================================================================
  Static Dataset (x, y_w, y_l)   [离线固定序列，无需 KV Cache 自回归解码！]
      |
      +---------------------------+
      |                           |
      v                           v
+--------------------------+  +--------------------------+
| Trainable Policy pi_theta|  | Frozen Ref pi_ref        |
| (Weights+Grads+AdamW)    |  | (仅 BF16 Weights, No Grad)|
| 前向计算 log pi(y_w/y_l)  |  | *可离线预计算并缓存磁盘!* |
+--------------------------+  +--------------------------+
      |                           |
      +-------------+-------------+
                    v
      [直接计算 L_DPO 并反向传播更新 pi_theta]
```

### 2. 模型参数显存账本与系统特性全表（以混合精度 BF16 + FP32 AdamW 计）

设单个大语言模型参数量为 $\Psi$。回顾 Lecture 2 的显存核算规则：
- **可训练模型（Trainable，含 AdamW 优化器）**：BF16 权重 ($2\Psi$) + BF16 梯度 ($2\Psi$) + FP32 主权重 ($4\Psi$) + FP32 一阶/二阶动量 ($4\Psi + 4\Psi$) = **$16\Psi$ 字节**（未计激活值与 KV Cache）。
- **冻结推理模型（Frozen Inference-Only）**：仅需 BF16 权重 = **$2\Psi$ 字节**。

| 对比维度 | **SFT** | **SimPO / ORPO** | **DPO** | **标准 PPO** |
| :--- | :---: | :---: | :---: | :---: |
| **驻留模型数量** | **1**（Policy） | **1**（Policy） | **2**（Policy + Frozen Ref） | **4**（Actor + Critic + Frozen Ref + Frozen RM） |
| **模型状态总显存** | $16\Psi$ | $16\Psi$ | $16\Psi + 2\Psi = 18\Psi$ | $16\Psi\text{(Actor)} + 16\Psi\text{(Critic)} + 2\Psi\text{(Ref)} + 2\Psi\text{(RM)} = \mathbf{36\Psi}$ |
| **70B 模型纯状态显存** | $1{,}120\text{ GB}$ | $1{,}120\text{ GB}$ | $1{,}260\text{ GB}$ | **$2{,}520\text{ GB}$（未计 Rollout KV Cache 与激活）** |
| **自回归 Rollout 解码** | 无 | 无 | 无（纯静态批处理） | **有（重度受限于 HBM 带宽，产生长尾气泡）** |
| **单步前向吞吐量** | $1\times$ | $2\times$（需跑 $y_w, y_l$，可拼 batch） | $2\times$ Policy + $2\times$ Ref | Rollout 生成 + 4 模型前向评分 + 2 模型反向更新 |
| **核心系统瓶颈** | 序列打包效率（Packing） | Pair 长度不均引起的 Padding 浪费 | $\pi_{\text{ref}}$ 额外显存（可离线预计算消除） | **Rollout 解码与训练态切分（Colocated vs Disaggregated 引擎）** |

<div class="callout" markdown="1">
**系统优化技巧：如何把 DPO 显存降回 1 个模型，以及如何加速 4 模型 PPO？**
1. **DPO 离线预计算参考 Logprobs（Zero-Ref Overhead）**：因为 $\pi_{\text{ref}}$ 在整个 DPO 训练期间完全冻结，且数据集 $(x, y_w, y_l)$ 是静态的，工程上只需在训练前用 $\pi_{\text{ref}}$ 对数据集跑一次前向推理，把标量 $\log \pi_{\text{ref}}(y_w \mid x)$ 和 $\log \pi_{\text{ref}}(y_l \mid x)$ 直接写入 Parquet/Arrow 数据盘！训练时无需加载 $\pi_{\text{ref}}$，显存直降至 $16\Psi$。
2. **PPO 的异步解耦与引擎协同（Hybrid Engine / vLLM-FSDP）**：PPO 最大的耗时（往往占 $70\%\text{--}85\%$）是 Stage 1 的自回归生成。若直接用 Megatron/FSDP 跑解码，由于缺乏 PagedAttention 与连续批处理（Continuous Batching），利用率极低。现代 RL 框架（如 `veRL`、`OpenRLHF`）要么采用**分离式架构**（一部分 GPU 运行 vLLM/SGLang 专职 Rollout，权重通过 NCCL 定期广播同步；另一部分 GPU 跑 FSDP/Megatron 更新 Actor/Critic），要么采用 **Hybrid Colocated** 架构在同一组 GPU 上通过 `sleep/offload` 切换 vLLM 推理态与 FSDP 训练态。
3. **LoRA / 参数共享减负**：若受限于单机显存，可用同一个基座模型挂载两个不同的 LoRA 适配器分别充当 Actor 与 Critic（切换 Adapter 即可得到 Reference），或者直接使用 **GRPO**（彻底砍掉 Critic 的 $16\Psi$ 显存，详见 Lecture 16）。
</div>

---

## Offline DPO 的分布偏移（OOD Shift）vs On-Policy PPO / GRPO

尽管 DPO 在工程上优雅简洁，且在静态基准上极具竞争力，但纯离线 DPO（Offline DPO）在实践中经常遇到性能天花板，甚至不如精心调优的 On-policy PPO。核心根源在于**分布偏移（Distribution Shift）与似然置换（Likelihood Displacement）**：

### 1. 为什么 Offline DPO 会遭遇 OOD 分布偏移？

- **静态支撑集盲区（Out-of-Distribution Blind Spot）**：Offline DPO 的所有梯度更新完全发生在静态数据集 $\mathcal{D}$ 中事先采样的响应 $(y_w, y_l)$ 上。假设初始模型 $\pi_{\text{ref}}$ 分布为 $P_0$，经过几轮更新后策略演变为 $\pi_\theta$，其生成概率质量转移到了一个全新区域 $y_{\text{new}} \sim \pi_\theta(\cdot \mid x)$（这些样本从未出现在 $\mathcal{D}$ 中）。
- **无反馈惩罚**：因为 $\mathcal{L}_{\text{DPO}}$ 从不在 $\pi_\theta$ 自己生成的 $y_{\text{new}}$ 上求值，即使 $\pi_\theta$ 开始高频生成胡言乱语、重复文本或另一种风格的低质回答，Offline DPO 也**毫无察觉、无法给出任何负反馈惩罚**！
- **似然置换现象（Likelihood Displacement）**：更反直觉的是，DPO 的目标函数只要求**相对差值** $\log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}$ 变大。研究发现，在梯度下降过程中，如果 $y_w$ 与 $y_l$ 存在较多相似前缀或表面风格，模型往往会**同时降低 $\pi_\theta(y_w \mid x)$ 与 $\pi_\theta(y_l \mid x)$ 的绝对概率**（只要 $y_l$ 降得比 $y_w$ 更快即可），将节省出来的概率质量挤向了未受约束的 OOD 区域！这也是为何训练纯 Offline DPO 时，有时会观察到 `chosen` 样本的 log-prob 也在下降，且生成质量突然崩坏。

### 2. On-Policy PPO / Iterative DPO / GRPO 如何破局？

- **On-Policy 闭环自纠**：PPO（以及后续的 GRPO）在每一步迭代中都直接从**当前策略 $\pi_\theta$** 进行真实采样 $y \sim \pi_\theta(\cdot \mid x)$。一旦 $\pi_\theta$ 试图将概率质量泄漏到任何低质量的 OOD 区域，该区域的样本立刻会被采样出来，并遭到奖励模型（或可验证规则奖励）的直接惩罚，从而把概率质量重新拉回高回报流形上。
- **工程折中方案——Iterative DPO / Expert Iteration（Llama 3 路线）**：正因如此，如 Slide 59 所示，Llama 3 等领先模型在工程上绝不只跑一轮静态 DPO，而是采用 **多轮迭代 DPO + 拒绝采样（Iterative DPO / Online DPO）**：每训练完一轮 $\pi_{\theta}^{(k)}$，就用它重新生成一批 On-policy 候选样本，由 Reward Model 实时打分切分出新的 $(y_w, y_l)$ 对，再运行下一轮 DPO——用近似在线的数据刷新机制弥补了离线目标的 OOD 盲区。

### 3. 警惕奖励过度优化（Goodhart's Law）与校准坍塌

![奖励过度优化曲线与概率校准失效](/assets/slides/lec15/slide-62.jpg)

1. **代理奖励过度优化（Gao et al. 2023）**：真实人类偏好是未知的黄金函数 $R_{\text{gold}}$，我们只能通过有限数据训练代理模型 $R_{\text{proxy}}$。随着策略偏离参考模型的 KL 散度 $d = \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 增大，经验上 $R_{\text{gold}}$ 往往遵循解析规律 $d(\alpha \sqrt{d} - \beta)$（先随 $\sqrt{\text{KL}}$ 上升，越过阈值后因利用代理模型漏洞如“疯狂堆砌长度、使用自信模板”而急剧下跌）。代理 RM 参数量越大，出现拐点所需的 KL 预算越高。
2. **模式坍塌与校准失效**：RLHF 倾向于将概率质量高度集中到高回报的少数几种“标准答案模板”上，导致输出熵急剧向零坍缩（Slide 64 中 `text-davinci-003` 的零熵尖峰），预期校准误差（ECE）从预训练的 `0.007` 恶化 10 倍至 `0.074`。若下游任务需要校准概率（如多选题置信度或不确定性估计），需通过温度缩放（如 $T = 2.5$）或保留 KL/预训练混合项（PPO-ptx）进行补偿。

<div class="callout" markdown="1">
**核心工程洞察：DPO 与 PPO 并非“谁淘汰谁”，而是计算-偏差权衡**
- 当拥有高质量静态偏好对、预算受限（无力维护 4 模型集群或高吞吐 Rollout 引擎）且任务为常规对话风格对齐时，**预计算 Ref Logprobs 的 DPO（或 Iterative DPO）** 是性价比最高的工程首选。
- 当任务具有明确或复杂的奖励结构（如代码执行、数学验证、多步工具调用），且你能承担在线采样算力时，**On-policy RL（PPO / GRPO）** 凭借对自身分布的实时探索与纠偏能力，拥有显著更高的性能上限。
</div>

---

## 深度推导与自测思考题（Worked Exercises）

{% details 思考题 1：DPO 推导中的配分函数抵消条件与“似然置换”现象分析 %}

**问题**：
1. 在 DPO 推导中，配分函数项 $\beta \log Z(x)$ 能够从 Bradley-Terry 损失中精确抵消的前提条件是什么？如果我们将 Bradley-Terry 替换为绝对打分回归损失（例如直接令隐式奖励拟合人工标注的 1–5 分标量分值 $s(x, y)$，即 $(r_\theta(x, y) - s(x, y))^2$），DPO 的推导还能成立吗？为什么？
2. 观察 DPO 梯度：
   $$\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta \, \mathbb{E}\!\left[\sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w))\big(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\big)\right]$$
   为什么在实际训练中即使损失 $\mathcal{L}_{\text{DPO}}$ 持续下降，却仍可能出现 $\log \pi_\theta(y_w \mid x)$ 绝对值也跟着下降的“似然置换（Likelihood Displacement）”现象？从梯度内积视角给出数学解释。

---

**完整解答**：

1. **配分函数抵消的前提条件与回归失效原因**：
   - **前提条件**：对比的两条响应 $y_w$ 和 $y_l$ 必须对应**完全相同的提示词 $x$**（即同一上下文条件下的成对比较），且偏好模型仅依赖两者奖励的**差值** $r(x, y_w) - r(x, y_l)$（即满足平移不变性）。因为 $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\exp(\frac{1}{\beta}r(x, y))$ 是仅关于 $x$ 的函数，在同提示词作差时 $\beta \log Z(x) - \beta \log Z(x) \equiv 0$。
   - **标量打分回归会失效**：若强行用隐式奖励 $\beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$ 直接去拟合绝对标量得分 $s(x, y)$，由于 $\log Z(x)$ 项无法被消去，且对不同提示词 $x$ 其值各不相同，回归目标变成了 $\big(\beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x) - s(x, y)\big)^2$。若忽略未知的 $\beta \log Z(x)$，模型将被迫扭曲概率分布去吸收本属于归一化常数的偏移量，导致最优解偏离 KL 约束 RLHF 问题（KTO 等单样本方法必须显式估计或逼近该参考基线）。

2. **似然置换（Likelihood Displacement）的梯度内积解释**：
   考虑单步梯度更新 $\theta' = \theta - \eta \nabla_\theta \mathcal{L}_{\text{DPO}}$，忽略学习率二阶项，正样本对数似然的变化量为：
   $$\Delta \log \pi_\theta(y_w \mid x) \approx -\eta \langle \nabla_\theta \log \pi_\theta(y_w \mid x),\; \nabla_\theta \mathcal{L}_{\text{DPO}} \rangle$$
   代入 DPO 梯度表达式（记 $g_w = \nabla_\theta \log \pi_\theta(y_w \mid x)$，$g_l = \nabla_\theta \log \pi_\theta(y_l \mid x)$，权重 $c = \eta \beta w_\theta > 0$）：
   $$\Delta \log \pi_\theta(y_w \mid x) \approx c \left( \|g_w\|_2^2 - \langle g_w, g_l \rangle \right)$$
   同样地，负样本对数似然的变化量为：
   $$\Delta \log \pi_\theta(y_l \mid x) \approx c \left( \langle g_w, g_l \rangle - \|g_l\|_2^2 \right)$$
   当 $y_w$ 与 $y_l$ 语义或句法高度相似时，它们的特征梯度方向高度对齐（即内积 $\langle g_w, g_l \rangle > 0$ 很大）；若此时恰好出现 $\|g_l\|_2 > \|g_w\|_2$ 且 $\langle g_w, g_l \rangle > \|g_w\|_2^2$（例如 $y_l$ 含有某些特定坏词导致梯度模长很大，同时与 $y_w$ 共享大量前缀词元），则有：
   - $\Delta \log \pi_\theta(y_w \mid x) < 0$（正样本绝对概率**下降**！）
   - 同时 $\Delta \log \pi_\theta(y_w \mid x) - \Delta \log \pi_\theta(y_l \mid x) = c \|g_w - g_l\|_2^2 \ge 0$（两者概率差值**依然在增大**，损失函数 $\mathcal{L}_{\text{DPO}}$ 正常下降！）。
   这完美解释了为何 DPO 往往需要配合少量正样本 SFT 正则项（如 `DPO + NLL loss` 混合，常见于 Llama 3.1 / RPO），或通过控制 $\beta$ 与多轮在线采样来遏制概率质量向 OOD 区域流失。

{% enddetails %}

{% details 思考题 2：70B 大模型后训练系统显存账本核算（SFT vs DPO vs PPO） %}

**问题**：
假设我们要对一个 $\Psi = 70\text{B}$（$70 \times 10^9$ 参数）的开源基座模型进行后训练。训练采用标准的混合精度配置：**BF16 权重与梯度 + FP32 AdamW 优化器状态**（无参数卸载 CPU Offload，且暂不计激活值、KV Cache 与框架开销）。假设单张 NVIDIA H100 GPU 显存为 $80\text{ GB}$（按十进制 $1\text{ GB} = 10^9\text{ Bytes}$ 近似估算即可，或严格按 $1024^3$ 换算亦可，请统一标准）。
1. 分别计算 **SFT**、**标准 DPO（未预计算 Ref）**、**离线预计算 Ref 的 DPO**、以及 **标准 4 模型 PPO** 所需的**模型静态状态总显存（GB）**，以及理论上至少需要多少张 80GB H100（即几台 8 卡 H100 节点）才能完全驻留？
2. 若在 PPO 阶段，某台节点上不仅要存模型状态，还需要为 Batch Size $= 64$、总序列长度 $L = 4096$ 的 Rollout 阶段存储 KV Cache（假设该 70B 模型采用 GQA：80 层，8 个 KV Head，Head Dim $= 128$，BF16 存储），这部分 Rollout KV Cache 至少需要占用多少显存？

---

**完整解答**：

1. **各范式静态模型状态显存核算**（采用 $1\text{ GB} = 10^9\text{ Bytes}$ 工程估算，若按 $\text{GiB} = 1024^3$ 乘以 $0.931$ 换算结论相近）：
   - 单个 **可训练模型（Trainable）** 占用：$2\Psi\text{ (BF16 weight)} + 2\Psi\text{ (BF16 grad)} + 4\Psi\text{ (FP32 master)} + 8\Psi\text{ (AdamW } m,v\text{)} = 16\Psi$。
     对于 $\Psi = 70 \times 10^9$：$16 \times 70 = \mathbf{1{,}120\text{ GB}}$。
   - 单个 **冻结推理模型（Frozen）** 占用：$2\Psi\text{ (BF16 weight)} = 2 \times 70 = \mathbf{140\text{ GB}}$。

   各方案汇总：
   - **SFT（1 个可训练模型）**：$1{,}120\text{ GB}$。至少需要 $\lceil 1120 / 80 \rceil = \mathbf{14\text{ 张 H100}}$（实际按 2 的幂次拓扑至少需 **2 台 8 卡机 = 16 卡**，以 ZeRO-3 / FSDP 切分）。
   - **标准 DPO（1 可训练 + 1 冻结 Ref）**：$1{,}120 + 140 = \mathbf{1{,}260\text{ GB}}$。至少需要 $\lceil 1260 / 80 \rceil = \mathbf{16\text{ 张 H100}}$（恰好塞满 **2 台 8 卡机**，不留太多激活余量；实际工程上常需 4 台或启用激活重计算/CPU offload）。
   - **离线预计算 Ref Logprobs 的 DPO（1 可训练）**：退化为 **$1{,}120\text{ GB}$**，与 SFT 显存需求完全一致！
   - **标准 PPO（Actor 可训练 + Critic 可训练 + Ref 冻结 + RM 冻结）**：
     $$1{,}120 + 1{,}120 + 140 + 140 = \mathbf{2{,}520\text{ GB}}$$
     仅静态模型状态就至少需要 $\lceil 2520 / 80 \rceil = \mathbf{32\text{ 张 H100}}$（至少 **4 台 8 卡机**，加上激活值与 Rollout 缓冲往往需要 8 台 8 卡机即 64 卡）。这直观解释了为何早期 70B 级别 PPO 门槛极高，以及为何 DPO 与无 Critic 的 GRPO（省去 Critic 的 $1{,}120\text{ GB}$）会迅速普及。

2. **PPO Rollout KV Cache 显存计算**：
   每个 Token 在单层 KV Cache 中包含 K 和 V 两个张量，占用字节数为：
   $$2\text{ (K\&V)} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times 2\text{ (BF16 bytes)} = 2 \times 8 \times 128 \times 2 = 4{,}096\text{ Bytes/token/layer}$$
   跨 $n_{\text{layers}} = 80$ 层，单 Token 占用：
   $$80 \times 4{,}096 = 327{,}680\text{ Bytes/token} \approx 327.68\text{ KB/token}$$
   对于 Batch Size $B = 64$、序列总长 $L = 4096$：
   $$\text{Total KV Cache} = 64 \times 4{,}096 \times 327{,}680\text{ Bytes} \approx 85.90 \times 10^9\text{ Bytes} \approx \mathbf{85.9\text{ GB}}$$
   （若未采用 GQA 而采用 64 头 MHA，这一项将暴增 8 倍至 **687.2 GB**！因此现代 RL 后训练集群极度依赖 GQA/MLA 压缩 KV Cache 并借助 vLLM PagedAttention 提升 Rollout 并发批大小）。

{% enddetails %}

{% details 思考题 3：实战故障排查——从长度作弊、奖励过拟合到校准崩溃的根因定位 %}

**问题**：
某工程团队基于 8B 基座模型完成了常规 SFT，随后使用人类偏好数据集训练了一个 3B 的代理奖励模型（Proxy RM），并运行标准 PPO 对齐。上线前评测发现以下三个异常现象：
- **现象 A**：训练日志显示 Proxy RM 分数一路单调攀升且毫无收敛减速迹象，但人工盲测胜率在训练到第 1,500 步后开始明显下降；同时检查模型输出，发现平均回答长度从 SFT 时的 85 tokens 暴涨至 320 tokens，末尾充斥大量重复总结与免责声明。
- **现象 B**：在闭卷事实问答上，模型用极其笃定自信的口吻编造不存在的引用文献。
- **现象 C**：在 MMLU 多选题 5-shot 评测中，当模型对选项 A 给出 $P(A) = 0.90$ 的预测概率时，实际正确率只有 $55\%$，期望校准误差（ECE）恶化了近 10 倍。

请结合 Lecture 15 的理论与实证结论，逐一诊断三个现象的工程根因，并给出可落地的算法/数据修复方案。

---

**完整解答**：

1. **现象 A 诊断：代理奖励过度优化（Goodhart's Law）+ 长度偏置（Length Hacking）**
   - **根因**：(1) 根据 Gao et al. (2023) 的缩放律，3B 的代理奖励模型相对于 8B 策略模型容量偏小且存在标注噪声，PPO 在无足够 KL 约束的情况下进入了 KL $> 20\text{--}40$ 的过拟合区间，开始利用 RM 的盲区刷分；(2) 人类偏好数据本身存在强烈的“更长即更好”偏差（Dubois+ 2023 / Singhal+ 2024），RM 学到了将长度当作优质代理特征，诱导策略注水凑字数。
   - **修复方案**：
     1. 增大 KL 惩罚系数 $\beta$ 或设置 KL 散度早停阈值（如监控 $\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \le 15$）；
     2. 扩大代理 RM 规模（至少与策略同尺寸即 8B，甚至更大）或采用集成 RM；
     3. 若改用 DPO 路线，采用 **Length-normalized DPO** 或 **SimPO**，或在奖励模型训练阶段采用类似 **Odin** 的长度解耦头（将奖励分解为质量分量与长度分量，训练 PPO 时仅优化质量分量）。

2. **现象 B 诊断：SFT 未知事实的行为克隆 + 众包标注员对“自信语气”的误判**
   - **根因**：(1) SFT 阶段可能混入了包含参考文献格式但模型预训练并不知晓的长尾知识样本（Schulman 2023 / Gekhman 2023），教会了模型在不确定时强行编造文献；(2) 根据 Hosking et al. (2024)，众包标注员对语气高度自信（Assertiveness++）的回复会额外漏检高达 $22.3\%$ 的事实错误，导致 RM 和策略系统性地奖励“一本正经胡说八道”。
   - **修复方案**：
     1. 清洗 SFT 数据，剔除模型预训练知识范围之外的强行引用/长尾事实样本，或引入基于模型自身知识边界的拒答/不确定性微调（如 Tülu 3 CoCoNot）；
     2. 在偏好标注阶段引入事实核查辅助或专家标注（避免纯靠外包人员凭语气打分），并在 PPO 中加入可验证的真实性惩罚/检索校验。

3. **现象 C 诊断：RLHF 引起的模式坍塌（Mode Collapse）与概率校准失真**
   - **根因**：标准 KL 约束 RLHF 将生成式概率模型转化为了最大化标量奖励的尖峰策略，概率质量高度集中到少数高分模式上（输出熵大幅萎缩），导致模型丧失了原始的分布校准性质（ECE 飙升）。
   - **修复方案**：
     1. 若下游业务依赖概率输出或置信度打分，推理期可直接对 Logits 应用**温度缩放（Temperature Scaling）**（如 Slide 62 中将 $T$ 从 $1.0$ 调至 $2.5$ 可显著拉回对角校准曲线）；
     2. 训练期在 PPO 目标中混入预训练负对数似然梯度（即 InstructGPT 的 **PPO-ptx**，设 $\gamma > 0$）或适当增大熵奖励系数，缓解概率分布过度坍塌。

{% enddetails %}


{% enddetails %}
