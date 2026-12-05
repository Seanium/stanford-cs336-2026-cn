---
title: L15–L16：中/后训练（SFT/RLHF/DPO）与推理 RLVR
---

预训练让模型掌握了互联网尺度的统计先验，但真正决定大语言模型能否成为可靠助手、高分推理器与自主软件工程智能体的，是**预训练之后的四重阶梯**：**中训练退火 → 监督微调（SFT）→ 人类偏好优化（RLHF / PPO / DPO）→ 可验证奖励强化学习（RLVR / GRPO / Dr. GRPO / DAPO / GSPO）**。本精学版聚焦核心机理、交互实验与三套完整数学推导，并直接串联 Spring 2026 Assignment 5。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 中训练与 SFT</div>
    <p>通过退火混训防止灾难性遗忘；用少量高质示范提取预训练潜能，警惕未知事实导致的幻觉与长度偏差。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. RLHF 与 DPO</div>
    <p>跨越生成器-验证器鸿沟：从 4 模型 PPO 到无 RM、无 Critic 的闭式等价 DPO，并识别 Goodhart 过度优化。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. RLVR 与 GRPO 族</div>
    <p>转向数学/代码/SWE 确定性验证器；用组内相对优势替代 Critic，并通过 Dr. GRPO、DAPO、MaxRL 与 GSPO 修正偏差。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 前沿实战与 A5</div>
    <p>剖析 DeepSeek-R1、Kimi k1.5、Qwen 3 的多阶段配方与蒸馏优势，对接 Assignment 5 的 vLLM + GRPO 工程实现。</p>
  </div>
</div>

---

## 一、中训练与监督微调（SFT）：能力提取而非知识硬灌

### <span class="step-badge">Step 1</span>为什么需要中训练（Mid-training / Annealing）？

直接用百万级指令数据微调基座模型，容易引发**灾难性遗忘（Catastrophic Forgetting）**。现代主流方案（MiniCPM、OLMo 2、Qwen 3）将大量高质量推理、代码与指令数据前移至预训练后期的学习率退火阶段：

- **预训练（Pre-training）**：追求宽广的知识覆盖（Coverage）；
- **中训练（Mid-training）**：在学习率衰减期混入高密度数据（如 `OLMo-2` 的 Dolmino-mix 混入 50% DCLM 高质量网页与 50% FLAN/论文/合成数学；`Qwen 3 Coder Next` 注入 600B GitHub 仓库级长上下文与智能体轨迹）；
- **后训练 SFT**：以低学习率、短轮次完成对话角色格式、工具调用协议与安全拒答边界的精准对齐。

![OLMo 2 中训练语料 Dolmino-mix-1124 配比：832.6B 高质量网页/FLAN/论文子集与 10.7B 合成数学/代码子集协同完成退火](/assets/images/olmo2-dolmino.png)

### <span class="step-badge">Step 2</span>SFT 数据的三条反直觉实证规律

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>风格主导偏好评测（Length Bias）</h4>
    <p>从 FLAN 到 Alpaca、OASST 再到 Tülu 3 与 Nemotron Tool-Use，回复越来越长、结构化程度越来越高。无论人类评审还是 GPT-4 裁判都强烈偏好长回复（Dubois+ 2023），但这类风格差异几乎不提升 MMLU 客观知识分。因此必须使用<strong>长度受控胜率（LC Win Rate）</strong>。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>微调未知事实会加剧幻觉</h4>
    <p>Schulman (2023) 与 Gekhman+ (2023) 证实：若在 SFT 中喂入基座模型预训练未掌握的长尾事实或具体论文引用，模型学到的不是新知识，而是“在不确定时依然自信地编造合乎格式的引用”。SFT 的本质是<strong>能力提取（Elicitation）</strong>。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>小数据重塑安全与格式边界</h4>
    <p>约 <strong>500 条安全示范 + 500 条通用指令</strong>即可在仇恨言论与 Anthropic HH 上带来跃升（Llama 2 安全 SFT 亦仅数千条）。少量精准数据决定行为格式与安全底线，大规模混合数据（如 Tülu 3 的 939k 提示）则用于覆盖复杂指令长尾。</p>
  </div>
</div>

![Tülu 3 后训练数据全景：939,344 条 SFT 与 425,145 条 DPO 提示覆盖对话、知识召回、数学、代码、安全拒答、多语言与精确指令遵循](/assets/images/tulu.png)

<div markdown="1" class="intuition-box">
<div class="box-label">工程关键点 · SFT Loss Masking 的边界对齐</div>

在构造自回归训练批次时，必须将 `prompt` 与 `response` **分别分词后再拼接**（防止 BPE 在提示与回复交界处错误合并子词），随后构建布尔掩码 `response_mask`，使得损失函数仅累加回复 token 的交叉熵：

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{\sum_{i,t} m_{i,t}} \sum_{i=1}^{B}\sum_{t=1}^{T-1} m_{i,t} \log \pi_\theta(x_{i,t+1} \mid x_{i,\le t})$$

其中 $m_{i,t} = 1$ 当且仅当预测目标 $x_{i,t+1}$ 属于助手回复（而非用户提示或填充 token）。

</div>

---

## 二、RLHF、PPO 与 DPO：从奖励建模到闭式推导

当模型完成 SFT 后，为何仍需强化学习？核心原因在于**生成-验证鸿沟（Generator–Verifier Gap）**：人类往往写不出最优示范，却能可靠地判断候选回复 $y_w$ 与 $y_l$ 孰优孰劣（Zhang+ 2023）。

![AlpacaEval 2.0 排行榜对比原始胜率与 LC 长度受控胜率：直观揭示偏好评估中的长度混淆效应](/assets/images/alpacaeval-leaderboard.png)

### <span class="step-badge">Step 3</span>核心推导一：KL 约束最优策略 $\pi^*$ → DPO 损失函数

经典 RLHF（Stiennon 2020; InstructGPT 2022）先用 **Bradley-Terry 模型**拟合标量奖励模型 $r_\phi(x, y)$：

$$P(y_w \succ y_l \mid x) = \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big), \qquad \mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x,y_w,y_l)}\Big[\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\Big]$$

再求解带参考策略 $\pi_{\text{ref}}$ KL 散度约束的策略优化问题：

$$\max_{\pi} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi(\cdot \mid x)}\big[r(x, y)\big] - \beta \, \mathbb{E}_{x \sim \mathcal{D}}\Big[D_{\text{KL}}\big(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)\Big]$$

**DPO（Rafailov et al. 2023）** 证明：无需训练显式奖励模型、无需 Critic 网络、甚至无需在线采样，即可在非参数假设下精确等价地优化上述目标。下面逐步完成严格推导：

<div markdown="1" class="formula-card">
<div class="box-label">完整数学推导 1 · 从 KL 正则化 RL 目标到 DPO 损失与梯度</div>

**第一步：将固定提示 $x$ 下的目标改写为单一 KL 散度。**

展开 KL 散度定义并提取 $-\beta$：

$$\mathbb{E}_{y \sim \pi(\cdot \mid x)}\left[r(x, y) - \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right] = -\beta \, \mathbb{E}_{y \sim \pi(\cdot \mid x)}\left[\log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)\exp\big(r(x,y)/\beta\big)}\right]$$

定义配分函数（归一化常数，**仅依赖 $x$ 而与 $y$ 无关**）：

$$Z(x) = \sum_{y} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{r(x, y)}{\beta}\right)$$

构造合法概率分布 $\pi^*(y \mid x) \triangleq \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x)\exp\big(r(x, y)/\beta\big)$。在分子分母同乘 $Z(x)$，原目标精确等价于：

$$-\beta \, \mathbb{E}_{y \sim \pi(\cdot \mid x)}\left[\log \frac{\pi(y \mid x)}{\pi^*(y \mid x)} - \log Z(x)\right] = -\beta \, D_{\text{KL}}\big(\pi(\cdot \mid x) \,\|\, \pi^*(\cdot \mid x)\big) + \beta \log Z(x)$$

**第二步：由 Gibbs 不等式求闭式全局最优策略。**

因为 $\beta \log Z(x)$ 与 $\pi$ 无关，且 KL 散度恒满足 $D_{\text{KL}}(\pi \| \pi^*) \ge 0$，当且仅当 $\pi = \pi^*$ 时取最小值 $0$。因此唯一全局最优策略为：

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \exp\left(\frac{r(x, y)}{\beta}\right)$$

**第三步：反解隐式奖励（Implied Reward）并消去配分函数 $Z(x)$。**

两边取对数并整理，得到奖励函数用最优策略表达的重参数化形式：

$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

将其代入 Bradley-Terry 偏好模型，对同一提示 $x$ 的胜出/落败回复作差时，**难以计算的 $\beta \log Z(x)$ 项精确抵消**：

$$r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}$$

**第四步：以参数化策略 $\pi_\theta$ 替代 $\pi^*$，得到 DPO 损失与动态加权梯度。**

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

利用 $\frac{\mathrm{d}}{\mathrm{d}u}[-\log \sigma(u)] = -(1 - \sigma(u)) = -\sigma(-u)$，令隐式奖励 $\hat{r}_\theta(x,y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$，对 $\theta$ 求梯度得：

$$\nabla_\theta \mathcal{L}_{\text{DPO}}(\theta) = -\beta \, \mathbb{E}_{(x,y_w,y_l)}\Big[\underbrace{\sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)}_{\text{隐式排序错误时的自适应权重}} \Big(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\Big)\Big]$$

</div>

### <span class="step-badge">Step 4</span>PPO vs DPO vs GRPO：系统架构与风险全景对比

| 维度 | PPO（RLHF） | DPO（含 SimPO / Length-Norm） | GRPO / Dr. GRPO（RLVR） |
| :--- | :--- | :--- | :--- |
| **常驻显存模型数** | **4 个**（可训练 Actor + 可训练 Critic + 冻结 Ref + 冻结 RM） | **2 个**（可训练 Policy + 冻结 Ref；SimPO 仅需 1 个） | **2 个**（可训练 Policy + 冻结 Ref；若 $\beta=0$ 仅需 1 个） |
| **在线 Rollout 需求** | 是（强依赖推理引擎） | 否（纯离线；可迭代转为 Online DPO） | 是（每条 prompt 并行采样 $G$ 条轨迹） |
| **优势估计机制** | Critic 价值网络 + GAE（常取 $\gamma=\lambda=1$） | 无显式优势（隐式奖励差动态加权） | 组内相对优势（无需 Critic） |
| **核心风险** | 实现极复杂、奖励过度优化（Goodhart's Law）、模式坍缩 | 离线分布外泛化弱、长度偏好（需 Length-Norm/SimPO） | 标准版存在难度偏差与长度偏差（Dr. GRPO / DAPO 修复） |

<div markdown="1" class="intuition-box">
<div class="box-label">为什么 RLHF 存在缩放瓶颈，而 RLVR 可以持续扩展？</div>

在基于人类偏好或带噪声 LM 裁判的 RLHF 中，代理奖励模型 $r_\phi$ 只是真实人类满意度的不完美近似。随着优化步数增加、$D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 扩大，策略会挖掘代理奖励的脆弱特征（如盲目拉长回复、堆砌礼貌套话），触发 **Goodhart's Law**：代理奖励持续飙升，真实质量却先升后崩。对照实验显示，**当且仅当奖励源是无噪声的精确预言机（Noiseless Oracle）时，过度优化坍塌才会消失**——这正是数学、代码与 SWE 可验证环境能够释放大规模 RL 扩展红利的根本数学原因。

</div>

---

## 三、策略梯度、基线方差与 GRPO 族的完整数学解剖

转向 **RLVR（Reinforcement Learning with Verifiable Rewards）** 后，优化目标变为直接最大化模型在确定性验证器 $r(x, y) \in \{0, 1\}$ 下的期望准确率：

$$J(\theta) = \mathbb{E}_{x \sim \rho,\, y \sim \pi_\theta(\cdot \mid x)}\big[r(x, y)\big]$$

### <span class="step-badge">Step 5</span>核心推导二：策略梯度定理、零偏差基线与方差精确公式

<div markdown="1" class="formula-card">
<div class="box-label">完整数学推导 2 · Log-Derivative Trick、基线无偏性与组均值基线</div>

**1. 策略梯度定理（REINFORCE）**

对离散轨迹空间求梯度，利用对数导数恒等式 $\nabla_\theta \pi_\theta(y \mid x) = \pi_\theta(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)$：

$$\nabla_\theta \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}[r(x, y)] = \sum_{y} r(x, y)\nabla_\theta \pi_\theta(y \mid x) = \sum_{y} \pi_\theta(y \mid x)\, r(x, y)\nabla_\theta \log \pi_\theta(y \mid x) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[r(x, y)\nabla_\theta \log \pi_\theta(y \mid x)\big]$$

**2. 为何减去任意仅依赖 $x$ 的基线 $b(x)$ 严格无偏？**

考虑扣除项的期望（$b(x)$ 与 $y$ 无关，可移出关于 $y$ 的求和）：

$$\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[b(x)\nabla_\theta \log \pi_\theta(y \mid x)\big] = b(x)\sum_{y}\pi_\theta(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x) = b(x)\sum_{y}\nabla_\theta \pi_\theta(y \mid x) = b(x)\nabla_\theta\left(\sum_{y}\pi_\theta(y \mid x)\right) = b(x)\nabla_\theta 1 = 0$$

因此，对于任何不依赖回复 $y$ 的基线 $b(x)$（如 RLOO 中的留一均值 $b_{-j} = \frac{1}{G-1}\sum_{k\neq j} r_k$）：

$$\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[(r(x, y) - b(x))\nabla_\theta \log \pi_\theta(y \mid x)\big] = \nabla_\theta J(\theta \mid x)$$

**3. 组均值基线 $\mu_i = \frac{1}{G}\sum_{k=1}^{G} r(x, y^{(k)})$ 依赖 $y^{(j)}$ 自身，是否破坏无偏性？**

令 $y^{(1)}, \dots, y^{(G)} \stackrel{\text{i.i.d.}}{\sim} \pi_\theta(\cdot \mid x)$。对任意第 $j$ 项，将其余 $k \neq j$ 的项拆出：因为 $r(x, y^{(k)})$ 与 $y^{(j)}$ 独立，交叉项期望为 $0$，仅剩自身项 $-\frac{1}{G}r(x, y^{(j)})$：

$$\mathbb{E}\left[\frac{1}{G}\sum_{j=1}^{G}\big(r(x, y^{(j)}) - \mu_i\big)\nabla_\theta \log \pi_\theta(y^{(j)} \mid x)\right] = \mathbb{E}_{y^{(1)}}\left[\left(1 - \frac{1}{G}\right) r(x, y^{(1)})\nabla_\theta \log \pi_\theta(y^{(1)} \mid x)\right] = \frac{G - 1}{G}\,\nabla_\theta J(\theta \mid x)$$

结论：**组均值基线将梯度期望严格缩放固定常数 $\frac{G-1}{G}$，方向完全无偏**（且恰等于 $\frac{G-1}{G}$ 倍的 RLOO 估计器）。

**4. Assignment 5 经典解析：二元动作策略下的基线方差公式**

设二元动作 $A \in \{0, 1\}$ 满足 $\pi_\theta(A=1) = p = \sigma(\theta)$，奖励 $r(A) = \mathbb{I}\{A=1\}$。易验证分数函数为：

$$\nabla_\theta \log \pi_\theta(1) = 1 - p, \qquad \nabla_\theta \log \pi_\theta(0) = -p$$

定义单样本估计量 $Z_b = (r(A) - b)\nabla_\theta \log \pi_\theta(A)$，其期望恒为 $\mathbb{E}[Z_b] = p(1-p)$。计算二阶矩：

$$\mathbb{E}[Z_b^2] = p\cdot (1 - b)^2(1 - p)^2 + (1 - p)\cdot (-b)^2(-p)^2 = p(1 - p)\Big[(1 - b)^2(1 - p) + b^2 p\Big]$$

因此 $n$ 个独立样本均值估计器的精确方差为：

$$\operatorname{Var}(\hat{g}_b) = \frac{\mathbb{E}[Z_b^2] - \mathbb{E}[Z_b]^2}{n} = \frac{p(1 - p)}{n}\Big[(1 - b)^2(1 - p) + b^2 p - p(1 - p)\Big]$$

将两种典型基线代入上式化简：
- **$b = 0$（无基线）**：括号内为 $(1-p) - p(1-p) = (1-p)^2$，故

  $$\operatorname{Var}(\hat{g}_0) = \frac{p(1-p)^3}{n}$$

- **$b = p$（总体均值基线）**：括号内为 $(1-p)^3 + p^3 - p(1-p) = 1 - 4p + 4p^2 = (1-2p)^2$，故

  $$\operatorname{Var}(\hat{g}_p) = \frac{p(1-p)(1-2p)^2}{n}$$

</div>

### <span class="step-badge">Step 6</span>核心推导三：GRPO vs Dr. GRPO vs MaxRL 偏差分析与 Schulman $k_3$ KL

在下方交互实验中，拖动组内正确样本数 $k \in \{0, \dots, 8\}$ 并切换**标准 GRPO（除以 $\sigma$）**与 **Dr. GRPO（去除 $\sigma$）**，直观观察组内相对优势的变化以及 $k=0$ 或 $k=G$ 时的梯度消失现象：

<div class="interactive-widget" data-widget="cs336-grpo-kl"></div>

<div markdown="1" class="formula-card">
<div class="box-label">完整数学推导 3 · 难度重加权、长度偏差与 Schulman $k_3$ 非负无偏 KL 估计器</div>

**1. 为什么除以组标准差 $\sigma_i$ 或组均值 $\mu_i$ 会改变隐式优化目标？**

考虑广义难度重加权代理目标 $J_{\theta, w} = \mathbb{E}_{x \sim \rho}\big[w(x, \operatorname{stopgrad}(\pi_\theta))\,\eta_\theta(x)\big]$，其中 $\eta_\theta(x) = \mathbb{E}_{y\sim\pi_\theta}[r(x,y)] \in (0, 1)$ 为二元奖励通过率。当组大小 $G \to \infty$ 时，由大数定律：

$$\mu_i \xrightarrow{\text{a.s.}} \eta_\theta(x), \qquad \sigma_i \xrightarrow{\text{a.s.}} \sqrt{\eta_\theta(x)\big(1 - \eta_\theta(x)\big)}$$

由于 $\mu_i, \sigma_i$ 在极限下仅依赖提示 $x$（不再依赖单个样本 $y^{(j)}$），可视为常数移出关于 $y$ 的期望，立即得到三种算法的精确题目重加权函数：
- **Dr. GRPO**（不除以任何统计量）：$w_{\text{Dr. GRPO}}(x) = 1$，严格无偏地优化期望准确率 $\mathbb{E}_x[\eta_\theta(x)]$；
- **标准 GRPO**（除以 $\sigma_i$）：$w_{\text{GRPO}}(x) = \frac{1}{\sqrt{\eta_\theta(x)(1 - \eta_\theta(x))}}$，呈 **U 型加权**——在 $\eta = 0.5$ 时权重最小（为 $2$），而在 $\eta \to 0$ 或 $\eta \to 1$ 时权重发散至 $+\infty$，过度放大极简题与极难题！
- **MaxRL**（除以 $\mu_i$）：$w_{\text{MaxRL}}(x) = \frac{1}{\eta_\theta(x)}$，因为 $\nabla_\theta \log \eta_\theta(x) = \frac{1}{\eta_\theta(x)}\nabla_\theta \eta_\theta(x)$，它精确等价于最大化**对数通过率（最大似然目标）** $\mathbb{E}_x[\log \eta_\theta(x)]$，单调聚焦于当前模型仍难以攻克的高难题。

**2. 为何标准 GRPO 的 $\frac{1}{|y^{(i,j)}|}$ 会诱发错误思维链越来越长？**

在标准 GRPO 中，第 $(i,j)$ 条轨迹内每个 token 的有效梯度权重为 $\frac{\hat{A}^{(i,j)}}{|y^{(i,j)}|}$：
- 当回复**正确**（$\hat{A} > 0$）：短回复的每个 token 获得**更大**正梯度，偏好简短正确解；
- 当回复**错误**（$\hat{A} < 0$）：长回复的每个 token 受到的负惩罚按 $\frac{1}{|y|}$ 被**稀释**——回复越冗长，单 token 惩罚越小！因此优化器在答错时会系统性倾向于不断拉长无效推理链。

**Dr. GRPO 的修复**：将变长分母 $|y^{(i,j)}|$ 替换为与样本长度无关的全局固定常数 $Z = B \cdot G \cdot L_{\max}$，同时配合去掉 $\sigma_i$，即恢复严格无偏的序列级策略梯度。

**3. 证明 Schulman $k_3$ KL 估计器同时满足“无偏性”与“逐点非负性”**

GRPO 将 KL 惩罚直接写入损失函数。定义单个 token 处的概率比 $q = \frac{\pi_{\text{ref}}(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})} > 0$。对比两种估计器：
- 朴素估计器 $k_1 = -\log q = \log \frac{\pi_\theta}{\pi_{\text{ref}}}$：虽然 $\mathbb{E}_{y_t \sim \pi_\theta}[k_1] = D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 无偏，但当 $\pi_\theta(y_t) < \pi_{\text{ref}}(y_t)$ 时 $k_1 < 0$，单点可为负且方差极大；
- **Schulman $k_3$ 估计器**：

  $$\hat{D}_{\text{KL}}^{(k_3)} = q - \log q - 1 = \frac{\pi_{\text{ref}}(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})} - \log \frac{\pi_{\text{ref}}(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})} - 1$$

**(a) 证明无偏性**：因为 $\mathbb{E}_{y_t \sim \pi_\theta}[q] = \sum_{y_t} \pi_\theta(y_t) \frac{\pi_{\text{ref}}(y_t)}{\pi_\theta(y_t)} = \sum_{y_t} \pi_{\text{ref}}(y_t) = 1$，所以：

$$\mathbb{E}_{y_t \sim \pi_\theta}\big[q - \log q - 1\big] = \underbrace{\mathbb{E}_{\pi_\theta}[q]}_{= 1} + \mathbb{E}_{\pi_\theta}\left[\log \frac{\pi_\theta}{\pi_{\text{ref}}}\right] - 1 = D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

**(b) 证明逐点严格非负**：令 $f(q) = q - \log q - 1$（$q > 0$）。求导得 $f'(q) = 1 - \frac{1}{q}$，$f''(q) = \frac{1}{q^2} > 0$，故 $f(q)$ 为严格凸函数，在 $q = 1$ 处取得唯一全局最小值 $f(1) = 0$。因此对任意 $q > 0$ 恒有 $k_3(q) \ge 0$，且以 $(q - 1)$ 作为零均值控制变量（Control Variate）大幅压缩了估计方差！

</div>

### <span class="step-badge">Step 7</span>从 On-Policy 到 Off-Policy：DAPO、CISPO 与 GSPO

为了在有限推理算力下加速收敛，工程上常将一批 rollout 拆为多个 minibatch 执行多步梯度更新（如 Assignment 5 中的 $32\times$ Off-Policy），同时在大规模 RLVR 中解决熵坍缩与长尾问题：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>DAPO 四件套（防熵坍缩与提效）</h4>
    <p><strong>Clip-Higher</strong>（$\varepsilon_{\text{low}}=0.2, \varepsilon_{\text{high}}=0.28$）放宽低概率探索 token 上升空间；<strong>Dynamic Sampling</strong> 跳过全对/全错的零梯度组；<strong>Token-Level Loss</strong> 按批次总 token 归一化；<strong>Overlong Reward Shaping</strong> 对超长截断施加平滑软惩罚。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>CISPO 与 GSPO（Off-Policy 稳定器）</h4>
    <p>无偏序列级比率 $\prod_t \frac{\pi_\theta}{\pi_0}$ 呈指数方差爆炸；token 级 GRPO 比率忽略前缀/后缀偏移。<strong>CISPO</strong> 直接在梯度中将比率上截断为 $\min(w_t, 1+\varepsilon)$ 而不置零梯度；<strong>GSPO</strong> 采用序列级几何平均 $s_{i,j} = (\prod_t \frac{\pi_\theta}{\pi_0})^{1/|y|}$ 做序列级剪切（典型 $\varepsilon = 3\times 10^{-4}$），在 MoE 与长推理中更稳健。</p>
  </div>
</div>

---

## 四、前沿系统实战：R1、Kimi k1.5、Qwen 3 与 Assignment 5

### <span class="step-badge">Step 8</span>三大开源推理体系的共性与差异

![DeepSeek-R1 与 OpenAI o1 及蒸馏 32B 模型在六大基准上的性能对比：验证了纯规则奖励 RLVR 与强教师推理蒸馏的巨大威力](/assets/images/deepseek-r1-benchmarks.png)

| 体系 | 核心算法与损失特点 | 数据与课程策略 | 关键工程洞察 |
| :--- | :--- | :--- | :--- |
| **DeepSeek-R1** | GRPO + 规则准确率/格式/语言一致性奖励（放弃 PRM 与 MCTS） | 冷启动数千条长 CoT SFT → 推理 GRPO → 800k 拒绝采样 SFT → 通用 GRPO | **蒸馏强于小模型纯 RL**：800k R1 轨迹蒸馏出的 32B 模型在 AIME 2024 达 72.6%，超越 o1-mini；Dr. GRPO 后续指出基座本就具备回溯模式，RL 是将其高效放大 |
| **Kimi k1.5** | 启发自 DPO 的在线平方损失 $\mathbb{E}[(r - \bar{r} - \tau\log\frac{\pi_\theta}{\pi_{\text{ref}}})^2]$ + 后期长度压缩奖励 | 剔除选择/判断题；过滤掉 Best-of-8 已解出的简单题；按 $1-\text{success\_rate}$ 动态课程采样 | 强调 **RL Infra** 瓶颈：推理引擎与训练框架权重同步、以及长 CoT 导致的批内长尾拖尾（Straggler） |
| **Qwen 3 & Coder Next** | GRPO + **Thinking Mode Fusion**（`/think` 与 `/no_think` 融合及早停控制预算） | 严格难度与 CoT 质量清洗后，核心推理 RL 仅用 **3,995** 条提示；Coder Next 构造 **800k** 可执行 SWE 任务并多专家蒸馏 | 通用 RLHF 会使数学/STEM 分数略微回落；大规模自动构造容器化可执行沙箱是 Agentic RL 的核心壁垒 |

![自动化 SWE 可执行环境构建管线（SWE-rebench 示意）：过滤仓库与 PR → LLM 推测依赖安装脚本并沙箱测试验证 → 产出可验证 Agentic RL 任务](/assets/images/swe-rebench.png)

<div markdown="1" class="takeaway">

**Spring 2026 Assignment 5 实战映射**：主作业以 `OLMo-2-0425-1B` 在 GSM8K 上采用双卡分离架构（GPU 0 HuggingFace 训练 + GPU 1 vLLM 推理 + NCCL 权重同步），通过 **4 个随机种子**严格对比 `GRPO`、`Dr. GRPO`、`RFT`、`MaxRL` 以及 $32\times$ Off-Policy 的 `GRPO-Clip` 与 `GSPO`；选修补充作业则在 `Llama 3.1 8B` 上完成 UltraChat-200K Packed SFT 与 Anthropic HH 双卡 RMSprop DPO，并在 MMLU、GSM8K、AlpacaEval 与 SimpleSafetyTests 上亲测对齐税与红队攻防。

</div>

---

## 五、定量自测与思考题

{% details 思考题 1：DPO 隐式奖励差、损失值与动态梯度权重计算 %}

**题目**：设 DPO 超参数 $\beta = 0.1$。对某条偏好样本 $(x, y_w, y_l)$，当前策略与参考策略的对数概率分别为：

$$\log \pi_\theta(y_w \mid x) = -40,\quad \log \pi_{\text{ref}}(y_w \mid x) = -35, \qquad \log \pi_\theta(y_l \mid x) = -30,\quad \log \pi_{\text{ref}}(y_l \mid x) = -35$$

请计算：（1）隐式奖励 $\hat{r}_\theta(x, y_w)$ 与 $\hat{r}_\theta(x, y_l)$；（2）该样本的 DPO 损失 $\mathcal{L}_{\text{DPO}}$；（3）梯度更新中的 sigmoid 动态权重 $\sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w))$，并说明为何该权重大于 $0.5$。

**解析**：
1. 隐式奖励（省略常数项 $\beta \log Z(x)$）：

   $$\hat{r}_\theta(x, y_w) = 0.1 \times (-40 - (-35)) = -0.5, \qquad \hat{r}_\theta(x, y_l) = 0.1 \times (-30 - (-35)) = +0.5$$

2. 奖励差 $\Delta \hat{r} = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l) = -1.0$。代入 DPO 损失：

   $$\mathcal{L}_{\text{DPO}} = -\log \sigma(-1.0) = \log(1 + e^{1}) \approx 1.3133$$

3. 梯度动态权重：

   $$w = \sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big) = \sigma(+1.0) = \frac{1}{1 + e^{-1}} \approx 0.7311 > 0.5$$

   **物理意义**：当前策略错误地赋予落败回复更高的相对概率（隐式排序颠倒），因此 DPO 自动给出高达 $0.7311$ 的放大权重，强力拉高 $y_w$ 并压低 $y_l$ 的对数概率。

{% enddetails %}

{% details 思考题 2：策略梯度基线是否总能降低方差？（Assignment 5 `baseline_calcs` 定量检验） %}

**题目**：利用前文推导的二元动作策略梯度方差公式：

$$\operatorname{Var}(\hat{g}_0) = \frac{p(1 - p)^3}{n}, \qquad \operatorname{Var}(\hat{g}_p) = \frac{p(1 - p)(1 - 2p)^2}{n}$$

分别在 $p = 0.1$、$p = 0.5$、$p = 0.9$ 时计算方差比值 $\frac{\operatorname{Var}(\hat{g}_p)}{\operatorname{Var}(\hat{g}_0)}$，并回答：减去总体均值基线 $b = p$ 是否对所有 $p \in (0, 1)$ 都严格降低方差？

**解析**：
化简方差比值：

$$\frac{\operatorname{Var}(\hat{g}_p)}{\operatorname{Var}(\hat{g}_0)} = \frac{(1 - 2p)^2}{(1 - p)^2}$$

- 当 $p = 0.1$：$\frac{0.8^2}{0.9^2} = \frac{0.64}{0.81} \approx 0.790$（方差降低约 21%）；
- 当 $p = 0.5$：$\frac{0^2}{0.5^2} = 0$（方差降为 **0**！因为正负样本贡献的梯度恰好恒等）；
- 当 $p = 0.9$：$\frac{(-0.8)^2}{0.1^2} = \frac{0.64}{0.01} = \mathbf{64}$（方差反而**暴涨 64 倍**！）。

求解 $(1 - 2p)^2 < (1 - p)^2$ 得 $3p^2 - 2p < 0 \iff 0 < p < \frac{2}{3}$。**结论**：减去均值基线 $b = p$ 并非总能降低方差！当 $p > \frac{2}{3}$ 时，罕见错误样本（概率 $1-p$）获得极大的负优势 $-p$ 与负分数 $-p$，二阶矩反而超过无基线情况（最小方差的最优基线应为用分数函数平方加权的基线 $b^* = \frac{\mathbb{E}[r \|\nabla \log \pi\|^2]}{\mathbb{E}[\|\nabla \log \pi\|^2]} = 1 - p$）。

{% enddetails %}

{% details 思考题 3：GRPO vs Dr. GRPO vs MaxRL 的难度加权与长度偏差对比 %}

**题目**：假设两道数学题的当前通过率分别为 $\eta_A = 0.5$（中等题）和 $\eta_B = 0.05$（高难题），且 $G$ 足够大。
1. 分别计算在 **Dr. GRPO**、**标准 GRPO** 与 **MaxRL** 下，难题 $B$ 相对中等题 $A$ 的有效权重比 $w_B / w_A$；
2. 在标准 GRPO 中，同一组内有两条错误回答（均具有负优势 $\hat{A} = -1$），长度分别为 $|y_1| = 64$ 与 $|y_2| = 512$。它们各自单个 token 受到的负梯度权重相差多少倍？

**解析**：
1. 题目有效权重比 $w_B / w_A$：
   - **Dr. GRPO**（$w = 1$）：$w_B / w_A = 1.0\times$（完全均等）；
   - **标准 GRPO**（$w = 1/\sqrt{\eta(1-\eta)}$）：$w_A = \frac{1}{\sqrt{0.25}} = 2.0$，$w_B = \frac{1}{\sqrt{0.05\times 0.95}} \approx 4.588$，比值约 **$2.29\times$**（同时注意若有一道极简题 $\eta_C = 0.95$，标准 GRPO 同样会将其放大 $2.29\times$）；
   - **MaxRL**（$w = 1/\eta$）：$w_A = 2.0$，$w_B = 20.0$，比值高达 **$10.0\times$**（而极简题 $\eta_C = 0.95$ 权重仅为 $1.05$，单调聚焦难题）。
2. 在标准 GRPO 的序列平均聚合下，单 token 负权重为 $|\hat{A}| / |y|$：
   - 短错误回答 $y_1$：每 token 负权重 $1/64$；
   - 长错误回答 $y_2$：每 token 负权重 $1/512$。
   两者相差 **$8\times$**——长错误回答的单个错误 token 仅承受 $1/8$ 的惩罚强度，直接解释了标准 GRPO 中错误思维链长度失控膨胀的机理。

{% enddetails %}

{% details 思考题 4：PPO、DPO 与 GRPO 的静态显存账本核算（7B 模型） %}

**题目**：训练一个参数量 $\Psi = 7\text{B}$ 的语言模型，假设可训练模型采用 BF16 混合精度 + AdamW（参数 2B + 梯度 2B + FP32 主权重与一/二阶矩 12B = **$16\Psi$ 字节**），冻结推理模型仅存 BF16 权重（**$2\Psi$ 字节**）。在不计激活值与 KV Cache 的前提下，分别核算 **PPO（4 模型）**、**DPO（2 模型，AdamW）**、**DPO（2 模型，RMSprop：静态 $12\Psi$）** 与 **GRPO（2 模型，AdamW）** 的静态显存占用，并量化 GRPO 相对 PPO 节省了多少显存。

**解析**：
- **PPO**（Actor $16\Psi$ + Critic $16\Psi$ + Ref $2\Psi$ + RM $2\Psi$）：

  $$36\Psi = 36 \times 7\text{ GB} = \mathbf{252\text{ GB}}$$

- **GRPO（带 KL 正则）**（Policy $16\Psi$ + Ref $2\Psi$）：

  $$18\Psi = 18 \times 7\text{ GB} = \mathbf{126\text{ GB}}$$

  相对 PPO 直接节省 **$126\text{ GB}$（正好 50% 静态显存！）**；若进一步关闭参考 KL 惩罚（$\beta = 0$，如部分 Dr. GRPO / DAPO 实验），仅需 $16\Psi = 112\text{ GB}$。
- **DPO（AdamW）**（Policy $16\Psi$ + Ref $2\Psi$）：同样为 **$126\text{ GB}$**；
- **DPO（RMSprop，Assignment 5 Supplement 方案）**：去掉 AdamW 的一阶矩 $m$（省去 $4\Psi$），可训练模型降至 $12\Psi$，总静态显存为 $14\Psi = \mathbf{98\text{ GB}}$（配合双卡分离放置，可在有限显存上流畅微调 8B 模型）。

{% enddetails %}
