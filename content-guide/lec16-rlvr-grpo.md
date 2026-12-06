本交互精学指南从**算法无偏性推导**与**大规模分布式 RL 系统工程**双重视角深度拆解 Lecture 16：**基于可验证奖励的强化学习（RLVR）与 GRPO**。如果说 Lecture 15 的 RLHF/DPO 受限于代理奖励模型（Reward Model）的 Goodhart 过度优化墙，那么 RLVR 则通过在数学、代码沙盒与形式化环境等“客观真值可验证域”引入在线策略梯度，彻底释放了模型通过**长思维链（Long CoT）**进行测试时计算扩展（Test-Time Compute Scaling）的能力。

---

## 1. 学习地图：从代理偏好对齐到可验证推理与智能体 RL

在完整后训练技术栈中，RLVR 处于承上启下的关键位置：

```
Pre-training (Next-token Prediction: 注入世界知识与推理先验)
      │
      ▼
Mid-training (长上下文退火、Repo 级代码拼接、FIM、Agent 合成轨迹)
      │
      ├──► 传统路线：SFT ──► RLHF (Reward Model + PPO) ──► Goodhart 过拟合上限（~GPT-3.5/4）
      │
      └──► 推理路线：Long-CoT Cold Start (或 Zero-SFT)
                         │
                         ▼
               RLVR (GRPO / Dr. GRPO / DAPO / Kimi RL)
               · 客观验证器 (数学等价性 / 编译单测 / SWE Docker)
               · 自发涌现回溯、自我纠错与测试时算力扩展 (o1 / R1 / k1.5 / Qwen3)
                         │
                         ▼
               Thinking Mode Fusion & General RLHF ──► 强到弱蒸馏 (800K CoT -> 小模型)
                         │
                         ▼
               Agentic RL (多轮沙盒工具交互，50~130 Turns 长程 SWE 修复)
```

<div class="callout" markdown="1">
**核心工程洞察：为什么 RLHF 扩不动，而 RLVR 可以？**
RLHF 优化的是人类偏好拟合出来的连续标量代理模型 $r_\phi(x, y)$；当策略 KL 散度拉大后，模型总会找到 $r_\phi$ 的盲区（Reward Hacking，如盲目迎合、堆砌华丽废话）。而在 RLVR 中，验证器 $R(q, o) \in \{0, 1\}$ 是**确定性代码执行或严格答案等价性检验**——只要堵住沙盒漏洞（如防止智能体在 SWE 环境中通过 `git fetch` 偷看答案），模型想拿到更高奖励的唯一途径就是真正提升推理正确率与测试时搜索策略。
</div>

---

## 2. 核心算法数学推导：PPO $\to$ GRPO $\to$ Dr. GRPO $\to$ DAPO

### 2.1 为什么 RLVR 抛弃 PPO 的 Critic，转向组相对基线？

回顾 Lecture 15 与 Slide 09 的标准 LLM-PPO 系统视图：

![Slide 09](/assets/slides/lec16/slide-09.jpg)

在经典 PPO 中，需同时在集群显存中驻留 **4 个模型副本**（或其权重/激活/优化器状态）：Actor $\pi_\theta$、Reference $\pi_{\text{ref}}$、Reward Model $r_\phi$ 与 Critic $V_\psi$。对于一个 $671\text{B}$ 或 $70\text{B}$ 规模的推理模型而言：

1. **Critic 显存与算力开销极高**：$V_\psi$ 通常与 Actor 同等参数规模（如 16 Bytes/参数静态状态），使得 RL 静态显存直接翻倍；
2. **稀疏末端奖励下的信用分配失真**：在长达 $16\text{K}$ Tokens 的数学思维链中，外部奖励仅在最后一个 Token 出现（$\gamma = \lambda = 1$ 时 GAE 退化为 $R(q, o) - V_\psi(s_t)$）。在推理中途，Critic 极难仅靠前缀 $o_{<t}$ 准确预测最终推导能否成功，反而会向策略梯度注入高偏差。

**GRPO（Group Relative Policy Optimization）** 的核心思想是：用**同一问题 $q$ 并行采样的 $G$ 条轨迹 $\{o_1, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$ 的组内统计量**取代参数化的 Critic 网络！

---

### 2.2 交互实验室：实时观察 GRPO 与 Dr. GRPO 的组内优势与梯度消失

在深入公式推导之前，请先通过下方交互实验室调整组内正确回答数 $k / G$（默认 $G=8$），对比**标准 GRPO（除以组标准差 $\sigma$）**与 **Dr. GRPO（去除 $\sigma$ 除数）**的真实优势值变化：

<div data-widget="cs336-grpo-kl"></div>

---

### 2.3 严谨推导：为什么原版 GRPO 存在“长度偏置”与“难度偏置”？

对比 **原版 GRPO**（Shao et al., 2024）与 **Dr. GRPO**（Liu et al., 2025）的目标函数（对应 Slide 23）：

![Slide 23](/assets/slides/lec16/slide-23.jpg)

原版 GRPO 目标（忽略 KL 项）：

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{q, \{o_i\}_{i=1}^G}\!\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min\!\Big(r_{i,t}(\theta)\hat{A}_i,\; \operatorname{clip}\!\big(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon\big)\hat{A}_i\Big) \right]
$$

其中 $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$，且原版优势为：

$$
\hat{A}_i^{\mathrm{GRPO}} = \frac{R(q, o_i) - \mu_G}{\sigma_G}, \qquad \mu_G = \frac{1}{G}\sum_{j=1}^G R(q, o_j), \quad \sigma_G = \sqrt{\frac{1}{G}\sum_{j=1}^G (R(q, o_j) - \mu_G)^2}
$$

#### 推导一：序列级长度除数 $\frac{1}{|o_i|}$ 如何诱发“错题越写越长”？（Response-Level Length Bias）

考虑严格在线单步更新（$\theta = \theta_{\text{old}}$，$r_{i,t}(\theta)=1$，裁剪不激活），第 $i$ 条长度为 $L_i = |o_i|$ 的轨迹对目标函数的梯度贡献为：

$$
\nabla_\theta \mathcal{J}_i = \frac{\hat{A}_i}{L_i} \sum_{t=1}^{L_i} \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t})
$$

在所有 token 的平均对数概率梯度尺度基本一致的前提下，单条轨迹每个 token 所分摊到的参数更新权重幅度正比于 $\frac{|\hat{A}_i|}{L_i}$：
- **情况 A（正确答案，$\hat{A}_i > 0$）**：$\nabla_\theta \mathcal{J}_i$ 为正强化方向，其系数 $\frac{\hat{A}_i}{L_i}$ 与长度 $L_i$ 成反比！因此**越短的正确答案获得越强的正向梯度拉升**，模型被鼓励压缩正确推导；
- **情况 B（错误答案，$\hat{A}_i < 0$）**：$\nabla_\theta \mathcal{J}_i$ 为负抑制方向，系数 $\frac{-|\hat{A}_i|}{L_i}$ 的惩罚绝对值同样与 $L_i$ 成反比！当 $L_i \to \infty$ 时，$\frac{|\hat{A}_i|}{L_i} \to 0$，**错误答案写得越长，每个 token 受到的负向惩罚就越轻**！

在梯度下降的动力系统中，这等同于一条隐式规则：**“如果你做对了就尽量写短，但如果你做错了就拼命写长来稀释惩罚！”** 这正是 Slide 24 中原版 GRPO 错误样本长度从 $1.0\text{K}$ 暴涨到 $2.0\text{K}$ 的数学根源。**Dr. GRPO** 去掉逐样本的 $\frac{1}{|o_i|}$（改为除以全局最大上下文常数 $L_{\max}$ 或总有效 token 数），使得每个 token 的梯度权重不再受自身序列总长度的扭曲。

#### 推导二：为什么除以 $\sigma_G$ 破坏了无偏基线并导致极值梯度消失/失真？

设二值验证奖励 $R_i \in \{0, 1\}$，在组大小 $G$ 中有 $k$ 个正确样本，则经验通过率 $p = k/G$，均值 $\mu_G = p$，标准差 $\sigma_G = \sqrt{p(1-p)}$。

1. **违反 Sutton & Barto 基线定理**：策略梯度无偏基线定理要求 $\mathbb{E}_{o \sim \pi}[b(q)\nabla_\theta \log\pi(o|q)] = b(q)\nabla_\theta 1 = 0$，即基线必须仅依赖于题目 $q$，而不能对每条动作乘以一个依赖整批动作样本方差的非线性缩放因子 $1/\sigma_G$；
2. **题目级难度偏置（Difficulty Bias）**：
   - 当题目极易（$p = 0.9$）或极难（$p = 0.1$）时，$\sigma_G = \sqrt{0.09} = 0.3$，所有有效梯度被放大 $1/0.3 = 3.33\times$；而中等难度（$p = 0.5$，信息量最大、最该重点学习的题目！）$\sigma_G = 0.5$，权重仅 $2\times$。这与课程学习原则背道而驰；
3. **$k=0$ 或 $k=G$ 时的零梯度黑洞（Zero-Gradient Waste）**：
   - 若某道题太难（$G$ 次全错，$k=0$）或太简单（$G$ 次全对，$k=G$），则组内所有奖励相等 $r_1 = \dots = r_G$，导致 $r_i - \mu_G \equiv 0 \implies \hat{A}_i \equiv 0$！
   - 此时该 Prompt 对应的整组 $G$ 条长轨迹**虽然耗尽了昂贵的 vLLM/SGLang Decode 算力，但在反向传播中产生 0 梯度**（如果批次内大量 Prompt 全对或全错，有效 Batch Size 骤降，训练信噪比大幅恶化）。

**Dr. GRPO 的修正**直接令 $\hat{A}_i = R(q, o_i) - \mu_G$（其期望等效于 RLOO / Leave-One-Out 无偏基线，只差常数因子 $\frac{G}{G-1}$）。而针对 $k=0$ 或 $k=G$ 的零梯度算力浪费，业界标准解法是：
- **离线/在线难度过滤**：如 Kimi k1.5 与 Qwen3 在采样前用 Best-of-$n$ 剔除全对题，并用课程采样权重 $\propto (1 - \text{success\_rate})$；
- **动态采样（Dynamic Sampling, DAPO）**：在 Rollout 缓冲阶段持续采样直到收集够指定数量“既有对又有错（$0 < k < G$）”的 Prompt 组才送入 Trainer 更新，保证每个训练 Batch 100% 含有有效梯度信号。

---

### 2.4 重要性采样、非对称裁剪（DAPO Clip-Higher）与熵坍缩（Entropy Collapse）

当每个 Rollout Batch 执行多次小批量梯度更新（或异步更新存在 1 步策略滞后）时，$\pi_\theta \neq \pi_{\theta_{\text{old}}}$，需要依赖重要性采样比率 $\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$。

#### 对称裁剪 $[1-\epsilon, 1+\epsilon]$ 为何引发熵坍缩？

假设某推理关键转折词（如 `"Wait"`, `"However"`, `"Let's verify"`）在当前策略下概率较低 $\pi_{\theta_{\text{old}}}(a|s) = 0.01$，且恰好在某条正确轨迹上获得了正优势 $\hat{A} > 0$。标准 PPO/GRPO 对称裁剪 $\epsilon = 0.2$ 只允许其概率最多上升到：

$$
\pi_\theta(a|s) \le (1 + 0.2) \times 0.01 = 0.012 \quad (\text{绝对增量仅 } +0.002)
$$

反之，对于原本概率就很高（$\pi_{\theta_{\text{old}}}(a'|s) = 0.90$）的惯性高频词，只要上升到 $1.0$ 就不受限，或者下降时单步就能跌落 $0.2 \times 0.90 = 0.18$。结果是**低概率探索性 token 极难被提权，高概率常规 token 迅速垄断分布**，策略熵 $H(\pi_\theta)$ 在训练早期快速跌向 0（即 **Entropy Collapse**），模型丧失探索新解法的能力！

**DAPO（Decoupled Clip and Dynamic Sampling Policy Optimization）** 提出的 **Clip-Higher** 策略将上下界解耦：

$$
\operatorname{clip}\!\left(\rho_{i,t}(\theta),\; 1 - \epsilon_{\text{low}},\; 1 + \epsilon_{\text{high}}\right), \qquad \text{典型值 } \epsilon_{\text{low}} = 0.2,\; \epsilon_{\text{high}} = 0.28 \sim 0.30
$$

放宽上界 $\epsilon_{\text{high}}$ 专门给“低概率、高优势”的推理探索 token 留出更大的单步提升空间，同时收紧下界 $\epsilon_{\text{low}}$ 防止高概率词被剧烈抹杀，从而在长程 RLVR 训练中稳定维持较高的策略熵。

#### KL 惩罚估计器与 $\beta$ 权衡

DeepSeek-R1 / GRPO 采用 Schulman 提出的 $k_3$ KL 散度无偏估计量（见 Slide 18–19）：

$$
\hat{D}_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - \log \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - 1
$$

令 $x = \frac{\pi_{\text{ref}}}{\pi_\theta} > 0$，由基本不等式 $x - \log x - 1 \ge 0$ 可知该估计量**逐点非负**（不会像简单蒙特卡洛 $-\log \frac{\pi_{\text{ref}}}{\pi_\theta}$ 那样出现剧烈正负震荡的负估计方差），且其对 $\pi_\theta$ 的期望严格等于反向 KL $\mathbb{E}_{o \sim \pi_\theta}[\log \frac{\pi_\theta}{\pi_{\text{ref}}}]$（因为 $\mathbb{E}_{o \sim \pi_\theta}[\frac{\pi_{\text{ref}}}{\pi_\theta}] = \sum_o \pi_{\text{ref}}(o) = 1$）。但在纯长思维链推理 RLVR 中，若 $\beta$ 过大（强绑定 $\pi_{\text{ref}}$），会阻止策略分布拉长 CoT 并偏离 SFT 初始分布；因此 DAPO 等后续工作往往直接将推理阶段的 $\beta$ 设得极小甚至设为 $0$，仅依赖 Clip 机制维持局部稳定。

---

### 2.5 Kimi k1.5 目标函数推导：从 DPO 式闭式解到在线正则策略梯度

在 Slide 42 中，Kimi k1.5 从带参考策略 $\pi_{\theta_i}$ 的 KL 正则最大化问题出发：

$$
\max_{\pi} \; \mathbb{E}_{(y, z) \sim \pi(\cdot \mid x)}\!\left[r(x, y, y^*)\right] - \tau\, \mathrm{KL}\!\left(\pi(\cdot \mid x) \,\|\, \pi_{\theta_i}(\cdot \mid x)\right)
$$

通过拉格朗日乘子法求解非参数最优分布 $\pi^*(y, z \mid x)$（与 DPO 推导完全同构）：

$$
\pi^*(y, z \mid x) = \frac{1}{Z(x)}\, \pi_{\theta_i}(y, z \mid x) \exp\!\left(\frac{r(x, y, y^*)}{\tau}\right)
$$

两边取对数移项得核心恒等式：

$$
r(x, y, y^*) - \tau \log Z(x) = \tau \log \frac{\pi^*(y, z \mid x)}{\pi_{\theta_i}(y, z \mid x)}
$$

Kimi k1.5 直接对上述等式两侧的残差最小化 $L_2$ 平方损失（使用当前采样策略 $\pi_{\theta_i}$ 采样）：

$$
L(\theta) = \mathbb{E}_{(y, z) \sim \pi_{\theta_i}}\!\left[\left(r(x, y, y^*) - \tau \log Z(x) - \tau \log \frac{\pi_\theta(y, z \mid x)}{\pi_{\theta_i}(y, z \mid x)}\right)^2\right]
$$

对 $\theta$ 求偏导并消去常数因子 $2\tau$（同时在 $\theta \approx \theta_i$ 处用组均值 $\bar{r}$ 估计 $\tau \log Z(x)$，并分离对数比平方项），即得到 Slide 42 底部的更新梯度：

$$
\nabla_\theta L_{\mathrm{Kimi}}(\theta) \propto -\frac{1}{k} \sum_{j=1}^k \left( \nabla_\theta \log \pi_\theta(y_j, z_j \mid x)\,\bigl(r(x, y_j, y^*) - \bar{r}\bigr) - \frac{\tau}{2}\, \nabla_\theta \left(\log \frac{\pi_\theta(y_j, z_j \mid x)}{\pi_{\theta_i}(y_j, z_j \mid x)}\right)^2 \right)
$$

对比 GRPO 可以发现：该推导天然**不含 $\frac{1}{|o_i|}$ 长度偏置与 $\frac{1}{\sigma}$ 难度偏置**，同时用对数概率比的二次惩罚替代了硬截断或单边 KL。

---

## 3. 分布式 RLVR 系统架构与长尾拖尾气泡（Straggler Bubble）

在算法公式之外，真正决定大规模 RLVR 能否在千卡/万卡集群上高效跑起来的，是 **Rollout（生成）与 Trainer（更新）的协同系统架构**。

### 3.1 量化长尾拖尾瓶颈（Long-Tail Straggler Bottleneck）

在传统的同步 On-Policy RL（Sync Rollout）中，一个训练步必须等待整个批次内所有 $B \times G$ 条轨迹全部生成 `<eos>` 后，才能打包送入 Trainer 计算 $\log \pi_\theta$ 与反向传播。因此，Rollout 阶段的壁钟时间严格受限于**最长序列长度**：

$$
T_{\text{rollout}} \propto \max_{i=1 \dots B \cdot G} L_i = L_{\max}
$$

而在长 CoT 推理任务中，序列长度通常服从重尾（Pareto 或对数正态）分布：绝大多数简单/常规轨迹在 $1\text{K}\text{–}3\text{K}$ Tokens 内结束，但每批总会包含少数陷入反复验证或死循环的轨迹一路跑到预算上限 $L_{\max} = 16\text{K}\text{–}32\text{K}$ Tokens！

由此导致的**长尾推理气泡率（Straggler Bubble Ratio）**可定量估算为：

$$
\text{Bubble Ratio} = 1 - \frac{\bar{L}}{L_{\max}}
$$

**工程算例**：假设全局 Rollout Batch 含 $1024$ 条轨迹，平均长度 $\bar{L} = 3,200$ Tokens，而其中仅 $1\%$ 的长尾轨迹达到了 $L_{\max} = 32,768$ Tokens：
- 前 $99\%$ 的请求在第 $3,200 \sim 8,000$ 步 Decode 时已早早结束并释放 KV Cache Slot，但整个集群必须**空转等待**最后那几条跑满 $32,768$ 步的请求；
- 有效推理吞吐率（以及同步架构下的集群 MFU）直接暴跌至 $\frac{3,200}{32,768} \approx \mathbf{9.8\%}$，**超过 85%–90% 的 GPU 算力在长尾空等中白白浪费**！

---

### 3.2 架构对比：同步气泡 vs 异步解耦 RLVR 架构

为了彻底消除上述长尾气泡与框架切换开销，现代 RLVR 系统（如 Kimi k1.5、veRL/HybridFlow、OpenRLHF、AReal/StreamRL）从**同步阻塞架构**全面演进为**异步/流水线化与高速权重同步架构**：

```
【模式 A：传统同步阻塞架构（Sync Rollout + Colocated Offload）—— 存在严重长尾气泡】
GPU 集群时间轴 ──►
Rollout (vLLM):  [Traj 1..990 结束][===== 空等长尾 Traj 991..1024 (16K~32K) =====]
                 └───────────────── Bubble Ratio 高达 70%~88% ─────────────────┘
                                                                        │ Sync Barrier
Trainer (FSDP/Megatron):                                                [Fwd/Bwd + AllReduce]

------------------------------------------------------------------------------------------

【模式 B：异步流水线 / Partial Rollout 解耦架构（Async Actor-Rollout + Weight Sync）】
Rollout 池 (vLLM/SGLang, FP8 Decode):
  Worker 0..K:  [Batch N 正常样本]──► 入 Replay Buffer ──► [立即接 Batch N+1 样本...]
                [长尾样本 @ N 步截断 (Partial Rollout)] ──► 暂存 KV/Prefix，留待 N+1 轮续写!
                      ▲
                      │ Zero-Copy / CUDA IPC / RDMA Mooncake 权重热更新 (Prefix-Aware Swap)
                      │
Trainer 池 (Megatron 3D 并行, BF16):
  Worker 0..M:  [从 Buffer 拉取就绪轨迹] ──► [计算 Importance Ratio + 反向传播] ──► [更新 θ_{t+1}]
```

结合 Slide 45 与 Slide 46 展示的 Kimi k1.5 系统实战图，我们剖析三大关键系统工程组件：

![Slide 45](/assets/slides/lec16/slide-45.jpg)

![Slide 46](/assets/slides/lec16/slide-46.jpg)

1. **部分滚动采样（Partial Rollout）与异步/单步离策略流水线（One-Step Off-Policy / Async Pipeline）**：
   - **Partial Rollout（Kimi k1.5）**：为每轮 Rollout 设定总时间/长度切片预算。未完结的超长轨迹被主动挂起并写入 `Replay Buffer`，在下一轮由新权重继续续写剩余部分（注意：被旧权重 $\theta_{\text{old}}$ 生成的前半段 token 必须精确标记其所属策略版本以便做 Off-Policy 掩码或重要性采样加权）；同时对检测到重复循环（`repeat, early stop`）的异常轨迹直接早停丢弃。
   - **One-Step Off-Policy / Async Pipelining**：在分离式（Disaggregated）部署中，Rollout 集群使用 $\theta_{t-1}$ 持续生成并向 `Replay Buffer` 推流，同时 Trainer 集群并行消费已经凑满的样本将权重从 $\theta_{t-1}$ 更新至 $\theta_t$，使推理与训练在时间轴上完全重叠（Overlap）。
2. **高速权重同步：同机共享内存 / CUDA IPC vs 跨机 Mooncake / RDMA**：
   - 在**共置时分复用架构（Colocated Hybrid Engine，如 Kimi Hybrid Deployment / veRL）**中，同一张 GPU 先跑 Megatron 训练，再卸载优化器/梯度后切给 vLLM 推理。为了消除将几百 GB 权重写入磁盘再重读的灾难性 I/O，必须由 `checkpoint-engine`（配合 `etcd`）将 Megatron 的 3D 并行权重分片（TP/PP/EP）直接在 GPU HBM（通过 **CUDA IPC**）或主机锁页内存（**Shared Memory**）重排映射到 vLLM 分片布局；跨 Pod 节点则通过 **Mooncake / GPUDirect RDMA** 直接点对点广播增量或分片权重（几秒内完成 $671\text{B}$ 模型同步）。
   - **Prefix-Aware Weight Swap**：当异步执行权重热更新时，正在队列中的请求不能丢失已缓存的 System Prompt / Multi-turn Prefix KV Cache；新旧权重交替需要感知前缀版本边界或按微批原子切换。
3. **推理与训练对数概率失配（FP8/BF16 Inference-vs-Training Logprob Mismatch）与重要性加权**：
   - 在现代 RLVR 集群中，Rollout 侧（vLLM / SGLang）为了最大化 Decode 访存带宽利用率，通常开启 **FP8 KV Cache 与 FP8 GEMM 算子 + FlashInfer**；而 Trainer 侧（Megatron / FSDP）为了保证反向梯度精度，通常运行在 **BF16 / FP32 累加 + FlashAttention-2/3** 下，且 TP 切分维度和算子融合顺序也不同。
   - **致命隐患**：即使 Rollout 引擎与 Trainer 持有完全相同的模型步数权重 $\theta_{\text{old}}$，二者对同一条采样轨迹算出的对数概率也会存在系统性数值偏差：

     $$
     \log \pi_{\theta_{\text{old}}}^{\text{infer}}(a_t \mid s_t) \neq \log \pi_{\theta_{\text{old}}}^{\text{train}}(a_t \mid s_t)
     $$

   - 对于极小概率的长尾采样 token，FP8 舍入误差甚至可能让概率相差 $2\times \sim 5\times$！若直接忽略推理引擎真实采样分布、强行当作 On-policy 训练，长程训练会出现剧烈震荡甚至崩溃。
   - **系统解法（Truncated Importance Sampling / IcePop）**：Rollout 引擎在生成每个 token 时**顺带传回推理时的真实采样概率 $\pi^{\text{infer}}(a_t \mid s_t)$**，Trainer 计算混合策略修正比 $\rho_t = \frac{\pi_\theta^{\text{train}}(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}^{\text{infer}}(a_t \mid s_t)}$（并做截断保护 $\min(\rho_t, C)$ 或对失配过大的极端离群 token 进行掩码过滤），从而在享受 FP8 高速推理吞吐的同时保持训练梯度数学严谨无偏！

<div class="callout" markdown="1">
**系统选型权衡：Colocated（共置时分）vs Disaggregated（分离异步）**
- **Colocated（如 veRL / Kimi Hybrid Deployment）**：适合中小规模到千卡级集群，优势是 **100% GPU 都能参与算力密集的训练与推理**，且可通过 CUDA IPC 零拷贝同卡同步权重；缺点是存在全局同步屏障与 Offload/Onload 开销（以及长尾气泡需靠 Partial Rollout 缓解）。
- **Disaggregated（分离异步池）**：将卡池物理切分为专职 Rollout 组（如高显存带宽卡）与专职 Trainer 组（如 NVLink 算力卡），通过 RDMA 定期推送权重并配合 `1-step off-policy` 重要性校正与动态采样，完全消除相互等待气泡，是超大规模万卡 Agentic RL（动辄 100+ 轮交互、外部 Docker 阻塞）的必然演进方向。
</div>

---

## 4. 三大开源推理模型与智能体 RL 横向配方总览

将本讲后半部分的 DeepSeek-R1、Kimi k1.5、Qwen3 与 Qwen3-Coder-Next 置于统一工程坐标系下对比：

| 维度 | DeepSeek-R1 | Kimi k1.5 | Qwen3 (235B-A22B / 32B) | Qwen3-Coder-Next |
| :--- | :--- | :--- | :--- | :--- |
| **核心 RL 算法** | GRPO（去 Critic，$k_3$ KL） | DPO 衍生二次正则策略梯度 | GRPO（Stage 2 推理 RL） | 多轮环境 Agentic RL |
| **冷启动 SFT** | 少量可读长 CoT SFT（R1-Zero 无 SFT） | 精挑长 CoT SFT | 严格人工清洗的 Long-CoT SFT | 4 大专家（Web/UX/QA/SWE）分治后蒸馏 |
| **数据与难度筛选** | 未披露细节（R1-Zero 纯规则） | 剔除选择/判断；Best-of-$8/10$ 过滤；$1-\text{success\_rate}$ 课程 | Best-of-$n$ 过滤；去无 CoT 可解题；**仅 3,995 条难题跑 RL** | AST 缺陷注入自动化构建 **80 万** Docker SWE 任务 |
| **奖励函数设计** | 准确率 + `<think>` 格式 + 语言一致性 | 代码生成新单测；数学用 **CoT RM（98.5% 准确率）** | 可验证规则奖励 + Stage 4 通用 RLHF | 沙盒单元测试 `PASS_TO_FAIL` + **严格阻断 Git 联网作弊** |
| **长度控制机制** | 自然增长（无显式惩罚，受原版 GRPO 偏置影响） | 后期启用组内相对长度奖励 $\lambda \in [-0.5, 0.5]$ | **Thinking Mode Fusion**（`/think` vs `/no_think` + 截断提示串） | 控制多轮交互上限，涌现 50 $\to$ 130 轮长程修复 |
| **系统/蒸馏亮点** | 放弃 PRM/MCTS；800K CoT 蒸馏 Qwen/Llama | **Partial Rollout** + Megatron/vLLM **Hybrid 共享内存/Mooncake** | 旗舰四阶段 $\to$ 强到弱蒸馏覆盖 0.6B–30B | **80B 总参数 / 3B 激活（80A3）** SWE-Verified 达 71.3% |

![Slide 59](/assets/slides/lec16/slide-59.jpg)

![Slide 60](/assets/slides/lec16/slide-60.jpg)

---

## 5. 深度推导与工程自测题（含完整解析）

{% details 思考题 1：定量证明原版 GRPO 的“难度偏置”与“长度偏置”具体数值差异 %}
**题目**：某道数学题在当前策略下组采样大小 $G = 8$，其中正确（$r=1$）的有 $2$ 条：一条长 $L_1 = 200$ Tokens，另一条长 $L_2 = 1000$ Tokens；错误（$r=0$）的有 $6$ 条，其中一条短错误 $L_3 = 200$ Tokens，另一条长错误 $L_4 = 2000$ Tokens。
1. 请分别计算这 4 条轨迹在**原版 GRPO** 与 **Dr. GRPO**（设常数归一化因子为 $L_{\max}=2000$）下，**单个 token 所获得的梯度更新幅度系数**；
2. 解释为什么在原版 GRPO 下，$L_4 = 2000$ 的长错误轨迹几乎不受惩罚，而在什么条件下这一批数据会产生“零梯度废算力”？

**解答**：
1. 首先计算组均值与组标准差（$k=2, G=8, p=2/8=0.25$）：
   - $\mu_G = 0.25$；
   - $\sigma_G = \sqrt{0.25 \times 0.75} = \frac{\sqrt{3}}{4} \approx 0.4330$。
   - **原版 GRPO 优势值**：
     - 正确轨迹：$\hat{A}^+ = \frac{1 - 0.25}{0.4330} \approx +1.7321$；
     - 错误轨迹：$\hat{A}^- = \frac{0 - 0.25}{0.4330} \approx -0.5774$。
   - 原版 GRPO 单 token 更新权重为 $\frac{\hat{A}_i}{L_i}$（再乘总 $1/G$，此处比较同一组内相对比例）：
     - 短正确 $L_1 = 200$：$+1.7321 / 200 = \mathbf{+8.66 \times 10^{-3}}$；
     - 长正确 $L_2 = 1000$：$+1.7321 / 1000 = \mathbf{+1.73 \times 10^{-3}}$（比短正确弱 $5\times$）；
     - 短错误 $L_3 = 200$：$-0.5774 / 200 = \mathbf{-2.89 \times 10^{-3}}$；
     - 长错误 $L_4 = 2000$：$-0.5774 / 2000 = \mathbf{-2.89 \times 10^{-4}}$（惩罚强度只有短错误的 $1/10$！）。
   - **Dr. GRPO（移除 $\sigma_G$ 与 $1/L_i$，统一除以常数 $L_{\max}=2000$）**：
     - 正确轨迹单 token 权重统一为：$(1 - 0.25)/2000 = \mathbf{+3.75 \times 10^{-4}}$（与长度 $L_1, L_2$ 无关）；
     - 错误轨迹单 token 权重统一为：$(0 - 0.25)/2000 = \mathbf{-1.25 \times 10^{-4}}$（无论写 $200$ 还是 $2000$ tokens，每个错误 token 承担同等惩罚，不再诱导凑字数）。
2. 当 $k=0$（全错）或 $k=8$（全对）时，$\forall i, r_i = \mu_G \implies \hat{A}_i \equiv 0$，整组 $G=8$ 条轨迹的策略梯度恒等于 $0$，产生 100% 废算力；工程上需用 Dynamic Sampling 滤除全对/全错组。
{% enddetails %}

{% details 思考题 2：计算千卡集群 RLVR 长尾气泡率与 Partial Rollout 吞吐增益 %}
**题目**：某团队在 256 张 H100 上采用同步 Colocated GRPO 训练 32B 推理模型，每步采集 $1024$ 条轨迹（$128$ 个 Prompt $\times G=8$）。已知：
- 轨迹长度均值 $\bar{L} = 2,500$ Tokens，但每批由于 $1.5\%$ 的长尾轨迹，最大生成长度达到 $L_{\max} = 25,000$ Tokens；
- 集群 Decode 平均总吞吐（在满 Batch 时）为 $64,000$ tokens/s，而实际因为长尾阶段并发批大小骤降且需等待最大长度，整个 Rollout 阶段按每步推进 1 token 等价的瓶颈时间耗时 $T_{\text{sync}} \approx 180\text{ s}$；
- Trainer 前向+反向+FSDP 通信总耗时仅 $T_{\text{train}} = 20\text{ s}$。
1. 计算同步模式下，整个 RL 训练步的有效推理 Token 吞吐率以及单步中训练耗时占比；
2. 若启用 **Partial Rollout**（设定单轮最长生成切片截断阈值 $L_{\text{cap}} = 5,000$ Tokens，超出部分保存 KV/前缀留待下一轮继续），假设这使单轮 Rollout 时间下降至 $T_{\text{partial}} \approx 42\text{ s}$，估算整体 RL 单步端到端加速比与有效算力释放效果。

**解答**：
1. 本轮生成总有效 Token 数为 $1024 \times 2500 = 2.56 \times 10^6$ Tokens。
   - 理想满载无气泡推理时间仅需 $\frac{2.56 \times 10^6}{64,000} = 40\text{ s}$，而同步长尾阻塞耗费了 $180\text{ s}$，**长尾气泡时间高达 $140\text{ s}$（占 Rollout 时长的 $77.8\%$）**！
   - 同步单步总耗时：$T_{\text{step}}^{\text{sync}} = 180 + 20 = 200\text{ s}$；
   - 训练阶段占比仅 $20 / 200 = \mathbf{10\%}$，集群 $90\%$ 时间被困在采样阶段，且实际有效推理吞吐仅 $2.56 \times 10^6 / 180 \approx 14,222$ tokens/s。
2. 启用 `Partial Rollout`（$L_{\text{cap}} = 5,000$ Tokens）后：
   - 超过 $5,000$ Tokens 的少量长尾样本在达到阈值时被优雅截断并存入 Replay Buffer，Rollout Worker 无需空等到 $25,000$ 步即可提前释放；
   - 单步总耗时降至 $T_{\text{step}}^{\text{partial}} = 42 + 20 = 62\text{ s}$；
   - 端到端单步加速比为 $\frac{200}{62} \approx \mathbf{3.23\times}$！若再将 Rollout 与 Trainer 解耦为异步 1-step off-policy 流水线，Trainer 的 $20\text{ s}$ 还可进一步被下一轮 Rollout 完全掩盖。
{% enddetails %}

{% details 思考题 3：为什么 FP8 Rollout + BF16 Trainer 必须做 Logprob 修正？ %}
**题目**：工程实践中常见“Rollout 端用 vLLM FP8 推理加速，Trainer 端用 Megatron BF16 训练”。有人认为：“既然双方加载的是同一份参数 $\theta_{\text{old}}$，算出来的 `logprobs` 应该是一样的，所以不需要记录推理侧的 `rollout_logprobs`，直接在 Trainer 端重新做一次前向传播算 `old_logprobs` 即可。”请从数值计算与重要采样理论两方面反驳该观点。

**解答**：
1. **数值层面并不相等**：
   - **量化精度差异**：FP8（E4M3）尾数仅 3 bit，与 BF16（7 bit 尾数）在深层 Transformer（60–80 层）的注意力 Softmax 和残差累加后，末层 Logits 往往产生 $0.05 \sim 0.3$ 甚至更大的绝对误差；
   - **算子与并行拓扑差异**：vLLM Decode 阶段采用逐 token PagedAttention KV Cache 与 FlashInfer 归约顺序，而 Trainer 采用序列级 FlashAttention-2/3 Prefill；且两边 Tensor Parallelism 的规约顺序（如 FP8 GEMM vs BF16 AllReduce）往往不同。对于经过 Softmax 指数放大后的低概率采样 token，Logits 差 $0.5$ 就意味着概率直接相差 $e^{0.5} \approx 1.65\times$ 甚至更多。
2. **重要性采样理论违背**：
   - 真正产生采样动作序列 $o_i$ 的行为策略（Behavior Policy）是**推理引擎真实执行的分布 $\mu = \pi_{\theta_{\text{old}}}^{\text{infer}}$**，而不是 Trainer 端用 BF16 重算出来的分布 $\pi_{\theta_{\text{old}}}^{\text{train}}$！
   - 若直接把 BF16 重算结果当作分母，甚至在第一步更新时直接假定 $\rho = 1$（忽略差异），当采样到一个“在 FP8 下被高估、在 BF16 下概率极低”的 token 时，梯度更新会面临无校正的离策略偏差，极易在长程训练中引发 KL 爆炸与奖励塌陷。
   - **正确做法**：Rollout 引擎返回生成 token 的真实采样 `rollout_logprobs`（$\log \pi^{\text{infer}}$），Trainer 计算严格的重要性比率 $\rho_t = \frac{\pi_\theta^{\text{train}}}{\pi^{\text{infer}}}$ 并配合截断重要性采样（TIS）上界保护（如 $\min(\rho_t, C)$）。
{% enddetails %}
