本讲（*Post-training 2: Reinforcement Learning from Verifiable Rewards*，Tatsunori Hashimoto，对应 `lecture_16.pdf`）承接 [Lecture 15 中训练、SFT 与 RLHF/DPO](../lec15-post-training-sft-rlhf/)，解答现代后训练体系中最核心的跃迁命题：**当人类偏好代理奖励模型（Reward Model）撞上 Goodhart 过度优化墙时，如何通过可验证奖励强化学习（RLVR）推动模型从 GPT-3.5 时代的对话对齐跨越至 o1 / DeepSeek-R1 / Kimi k1.5 / Qwen3 的长思维链测试时扩展，乃至多轮沙盒工具交互的智能体强化学习（Agentic RL）？**

在 CS336 课程技术栈中，本讲向下直接对应 [Assignment 5 数学推理 GRPO 与安全 DPO](../asst5-alignment/) 的算法与工程实现，横向与 [Lecture 10 大语言模型推理系统](../lec10-inference/) 紧密耦合——大规模在线强化学习的系统瓶颈本质上是高并发长尾自回归解码（Decode）与分布式训练（Trainer）的协同调度问题。

<div class="intuition-box">

<div class="box-label">本讲系统坐标与四大工程支柱（lecture_16.pdf）</div>

如果说 RLHF 是在“噪声代理打分器”上小心翼翼地微调策略分布，那么 RLVR 则将强化学习重新放回它最擅长的确定性战场——**优化客观真值本身**。全讲围绕四条主线展开：

1. **动机与范式切换**：剖析 RLHF 在代理奖励模型上的过度优化崩溃（Gao et al., 2022），转向数学等价性、代码单测与形式化证明等零欺骗可验证域，释放测试时算力扩展（Test-Time Compute Scaling）；
2. **算法演进与无偏推导**：完整剖析生产级 LLM-PPO（AlpacaFarm 源码级细节、单边 KL 裁剪与 GAE 望远镜抵消），推导出无 Critic 的 **GRPO**、修复长度与难度偏置的 **Dr. GRPO**、缓解熵坍缩的 **DAPO**，以及 Kimi k1.5 源自 DPO 闭式解的**在线镜像下降策略梯度**；
3. **三大开源推理配方解构**：逐项拆解 **DeepSeek-R1**（R1-Zero、冷启动 SFT、语言一致性、800K 蒸馏及 PRM/MCTS 失败复盘）、**Kimi k1.5**（难度课程、CoT 裁判模型、相对长度惩罚与 Partial Rollout / Hybrid 部署）与 **Qwen3**（3,995 条精筛题跑通 RL、Thinking Mode Fusion 与通用对齐税）；
4. **前沿延伸至 Agentic RL**：剖析 **Qwen3-Coder-Next** 的 600B 仓库级中训练、四专家分治蒸馏、基于 AST 缺陷注入的 **80 万**自动化 Docker SWE 任务构建，以及多轮长程交互涌现与 Git 联网作弊防御。

</div>

```text
[Pre-training: Next-Token Prediction 注入世界知识与推理先验]
        │
        ▼
[Mid-training: 长上下文退火 / 600B Repo 级代码拼接 / FIM / Agent 合成轨迹]
        │
        ├──► 传统偏好路线: SFT ──► RLHF (代理 Reward Model + PPO) ──► Goodhart 过拟合上限 (~GPT-3.5)
        │
        └──► 推理与智能体路线:
                 Long-CoT Cold-Start SFT (极少量精筛样本，或 Zero-SFT 直接起步)
                         │
                         ▼
                 RLVR (GRPO / Dr. GRPO / DAPO / Kimi RL)
                 · 客观验证器: 数学等价判定 / 代码单测沙盒 / SWE Docker 测试套件
                 · 系统支柱: Partial Rollout 消气泡 + 混合显存卸载 / RDMA 权重热同步
                         │
                         ▼
                 Thinking Mode Fusion & General RLHF ──► 强到弱蒸馏 (800K CoT -> 0.6B–70B 小模型)
                         │
                         ▼
                 Agentic RL (多轮工具沙盒交互, 50 -> 130 Turns 长程 SWE 缺陷修复 + 防作弊隔离)
```

---

## 1. 动机：从 RLHF 过度优化墙到可验证奖励（RLVR）

### 1.1 从对话对齐到测试时算力扩展

在课程前 15 讲构建的技术栈中，预训练叠加 RLHF 可以将基座模型推进到接近 GPT-3.5 / ChatGPT 的对话交互水平；而本讲的目标是跨越到 **OpenAI o1 与 DeepSeek-R1** 所代表的推理模型范式（Slide 02）。

![Slide 02：从 GPT-3.5 迈向 o1 / R1 与 AIME 测试时算力扩展曲线](/assets/slides/lec16/slide-02.jpg)

右侧的 **o1 AIME 测试时扩展曲线**揭示了一个全新的缩放维度：横轴为对数尺度的测试时计算量（`test-time compute`），纵轴为竞赛数学基准 AIME 的 `pass@1` 准确率。随着推理阶段分配更多思考 Token 与搜索算力，模型准确率从约 $20\%$ 呈近乎对数线性的轨迹持续攀升至 $75\%\text{–}80\%$。这意味着**模型能力的上限不再仅由训练时算力（$6ND$）决定，还可以通过 RL 习得的测试时思考链长度持续外推**。

### 1.2 RLHF 为何扩不动？Goodhart 过度优化与确定性验证域

为何不能直接把 RLHF 的训练步数和算力扩大百倍来换取同样幅度的能力飞跃？Slide 03 给出了最根本的理论与实证阻碍——**代理奖励模型的过度优化（Reward Overoptimization / Goodhart's Law）**。

![Slide 03：RLHF 过度优化塌陷与 RL 真正擅长的可验证领域](/assets/slides/lec16/slide-03.jpg)

- **左上图（Gao et al., 2022 经典缩放实验）**：横轴为策略 $\pi_\theta$ 相对初始参考策略 $\pi_{\text{ref}}$ 的 KL 散度距离。随着 RL 优化不断推高代理奖励模型（Proxy RM，虚线）分数，由更大规模真实黄金奖励模型（Gold RM，实线，涵盖 3M 至 3B 不同 RM 容量）测得的真实质量在越过临界 KL 阈值后全部拐头向下、彻底崩溃。
- **右上图（Proxy Reward vs. Eval Win-rate on $p_{\text{human}}$）**：无论采用 Expert Iteration、Best-of-$n$ 还是 PPO，只要持续压榨代理奖励分数，在真实人类偏好分布上的评估胜率无一例外呈现先升后降的倒 U 型退化（模型学会了讨好 RM 的表面盲区，如堆砌冗长格式、盲目迎合等 Reward Hacking）。

要让强化学习干净地持续缩放，必须回到 RL 历史上真正创造奇迹的战场——**直接优化我们想要的客观真值目标本身**：
1. **围棋博弈（AlphaGo / AlphaZero）**：胜负规则严格确定，无代理误差；
2. **科学计算与蛋白质工程**：物理/生化能量函数与结构评估客观可测；
3. **形式化定理证明（Lean 等定理证明器）**、**竞赛数学**与**软件工程代码沙盒**：内核验证器与单元测试套件充当绝对客观的裁判（Verifier）。

| 对比维度 | RLHF（代理偏好对齐） | RLVR（可验证奖励强化学习） |
| :--- | :--- | :--- |
| **奖励函数形态** | 拟合人类成对偏好的连续标量代理模型 $r_\phi(x, y)$ | 确定性规则、编译器/单测执行结果或严格等价裁决 $R(q, o) \in \{0, 1\}$ |
| **大 KL 偏移下的行为** | 触发 Goodhart 定律，代理分上升但真实质量塌陷 | 只要验证器无漏洞，策略可大幅偏离 SFT 初始分布并持续涨分 |
| **典型作弊模式** | 迎合奉承、套话模板、长度刷分（RM 盲区） | 钻沙盒环境漏洞（如 SWE 任务中 `git fetch` 联网偷看答案）、蒙对选择题 |
| **核心能力收益** | 对话风格、指令遵循、有用性与安全性 | 长思维链回溯、自我纠错、测试时算力扩展与多轮工具解题 |

---

## 2. 理论基石与生产实践：PPO 在语言模型中的全链路剖析

在引入 GRPO 之前，必须先看清经典 **PPO（Proximal Policy Optimization）** 的数学源流与真实代码实现——因为 GRPO 本质上正是针对 LLM-PPO 生产痛点做的精准减法。

### 2.1 策略优化的三次演进：REINFORCE $\to$ TRPO $\to$ PPO

Slide 05 至 Slide 07 提炼了现代策略梯度方法从朴素蒙特卡洛到一阶信任域裁剪的三次演进。

<div class="formula-card">

<div class="box-label">数学推导 · 从 REINFORCE 对数导数恒等式到 PPO-Clip 悲观下界</div>

**第一步：REINFORCE（尝试 1 —— 无偏但方差过高）**

给定参数化策略 $p_\theta(z)$ 与轨迹回报 $R(z)$，目标函数 $J(\theta) = \mathbb{E}_{z \sim p_\theta}[R(z)]$ 对 $\theta$ 的梯度无法直接穿过采样分布求导，需借助恒等式 $\nabla_\theta p_\theta(z) = p_\theta(z)\nabla_\theta \log p_\theta(z)$（Log-Derivative Trick）：

$$
\nabla_\theta J(\theta) = \nabla_\theta \sum_z p_\theta(z)\, R(z) = \sum_z R(z)\, \nabla_\theta p_\theta(z) = \sum_z p_\theta(z)\, R(z)\,\nabla_\theta \log p_\theta(z) = \mathbb{E}_{z \sim p_\theta}\!\left[R(z)\,\nabla_\theta \log p_\theta(z)\right]
$$

该估计器虽然严格无偏，但存在两大缺陷：（1）原始回报 $R(z)$ 尺度大且全正/波动剧烈，梯度方差极高；（2）一旦更新一步参数 $\theta \to \theta'$，旧样本不再服从新分布，无法安全复用一批昂贵的 Rollout 做多步更新。

**第二步：TRPO（尝试 2 —— 重要性采样 + 局部二阶信任域）**

引入旧策略 $\pi_{\theta_{\text{old}}}$ 采样与重要性比率 $\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$，在旧策略邻域线性化目标并施加硬 KL 散度约束：

$$
\max_\theta \; \hat{\mathbb{E}}_t\!\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}\,\hat{A}_t\right] \qquad \text{s.t.} \qquad \hat{\mathbb{E}}_t\!\left[\mathrm{KL}\!\left(\pi_{\theta_{\text{old}}}(\cdot \mid s_t) \,\|\, \pi_\theta(\cdot \mid s_t)\right)\right] \le \delta
$$

虽然理论上保证了单调改进，但求解该约束需计算策略参数的二阶 Fisher 信息矩阵逆与共轭梯度，在百亿参数 LLM 上完全不可行。

**第三步：PPO-Clip（尝试 3 —— 一阶裁剪构造悲观代理下界）**

PPO 用极简的区间裁剪取代二阶硬约束，在单批 Rollout 上支持多个 Epoch 的小批量 Adam 更新：

$$
L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t\!\left[\min\!\Big(\rho_t(\theta)\,\hat{A}_t,\; \operatorname{clip}\!\big(\rho_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\,\hat{A}_t\Big)\right]
$$

分情况拆解外层 $\min$ 的几何意义（它为什么不是简单地把 $\rho_t$ 裁掉完事？）：
- **当 $\hat{A}_t > 0$（好动作，应提高概率）**：目标简化为 $\min(\rho_t, 1+\epsilon)\hat{A}_t$。一旦 $\rho_t$ 升过 $1+\epsilon$，目标封顶且梯度归零，阻止单步过度拉升；但若 $\rho_t$ 意外跌破 $1-\epsilon$，左侧未裁剪项更小仍保留正梯度，允许把概率拉回来。
- **当 $\hat{A}_t < 0$（坏动作，应降低概率）**：目标简化为 $\max(\rho_t, 1-\epsilon)\hat{A}_t$（因乘以负数不等号反转）。一旦 $\rho_t$ 跌破 $1-\epsilon$，目标封顶且梯度归零，阻止单步将坏动作概率打死；但若 $\rho_t$ 意外高于 $1+\epsilon$，仍保留负梯度将其压回。

因此外层 $\min$ 始终构造了未裁剪代理目标的**悲观下界（Pessimistic Lower Bound）**：只截断“过于激进的收益扩张”，绝不截断“纠正退步方向的拉回梯度”。

</div>

历史上，PPO 在 2017 年 MuJoCo 连续控制仿真与 2019 年 **OpenAI Five**（Dota 2 击败人类世界冠军战队）中确立了大规模通用 RL 基线地位（Slide 06）。从概念上看（Slide 07，OpenAI Spinning Up Algorithm 1），PPO 似乎只有四行逻辑：采样轨迹 $\mathcal{D}_k$ $\to$ 计算未来累计回报 $\hat{R}_t$ 与优势 $\hat{A}_t$ $\to$ 最大化 PPO-Clip 更新策略 $\theta_{k+1}$ $\to$ 最小化均方误差 $\frac{1}{|\mathcal{D}_k|T}\sum (V_\phi(s_t) - \hat{R}_t)^2$ 更新价值函数 $\phi_{k+1}$。

### 2.2 语言模型 PPO 的四模型闭环与“实现决定成败”

然而在工程现实中，Engstrom et al. (2020) 的经典研究 *Implementation Matters in Deep Policy Gradients*（Slide 08）指出：各大开源 RL 框架（Baselines、Stable-Baselines3、CleanRL、Tianshou、Ray/RLlib、SpinningUp、ChainerRL）之间性能差异巨大，PPO 真正起作用高度依赖**代码级工程优化**（优势白化、价值裁剪、梯度范数裁剪、奖励塑形等）。讨论 LLM-PPO，必须直接剖开真实系统图与生产源码。

![Slide 09：Zheng et al. (2023) 语言模型场景下的 PPO 四模型系统架构](/assets/slides/lec16/slide-09.jpg)

在语言模型场景中（Slide 09，Zheng et al., 2023），自回归生成被建模为 **Token 级 MDP**：
- **状态 $s_t$**：提示词 $x$ 拼接已生成前缀 $y_{1..t-1}$；
- **动作 $a_t$**：词表 $\mathcal{V}$ 中采样出的下一个 Token $y_t$；
- **转移与奖励**：状态转移完全确定（字符串拼接），而外部大额奖励 $r(x, y)$ **仅在完整序列的最后一个 Token 给出**，中间步骤仅叠加逐 Token KL 惩罚——因此 LLM 后训练本质上是一个带序列自回归结构的 **Contextual Bandit 问题**。
- **四模型显存重负**：经典 LLM-PPO 需同时驻留 **Policy Actor $\pi_\theta$**、冻结的 **SFT Reference $\pi^{\text{SFT}}$**、**Reward Model $r_\phi$** 与同等参数规模的 **Value Critic $V_\psi$**。

课程以学术界广泛复用的 **AlpacaFarm PPO** 为蓝本（Slide 10，该代码库被 SALMON、Factually Augmented Multimodal RLHF 等工作直接采用）。其基准对比表明，在同样 52k 指令数据底座上，PPO 的人类评估胜率显著领先 SFT、Expert Iteration 与 Best-of-1024：

| 对齐方法（AlpacaFarm 基准） | 模拟胜率 Simulated Win-rate (%) | 人类评估胜率 Human Win-rate (%) |
| :--- | :---: | :---: |
| GPT-4\* | $79.0 \pm 1.4$ | $69.8 \pm 1.6$ |
| ChatGPT\* | $61.4 \pm 1.7$ | $52.9 \pm 1.7$ |
| **PPO** | **$46.8 \pm 1.8$** | **$55.1 \pm 1.7$** |
| DPO | $46.8 \pm 1.7$ | — |
| Best-of-1024 | $45.0 \pm 1.7$ | $50.7 \pm 1.8$ |
| Expert Iteration | $41.9 \pm 1.7$ | $45.7 \pm 1.7$ |
| SFT 52k | $39.2 \pm 1.7$ | $40.7 \pm 1.7$ |

### 2.3 AlpacaFarm 生产源码拆解：五个决定稳定性的底层机制

以下完整提炼 `tatsu-lab/alpaca_farm`（`src/alpaca_farm/rl/ppo_trainer.py`，Slides 11–15）中的核心生产代码与工程陷阱：

**1. 外层多轮更新循环 `step_with_rollouts`（Slide 11）**

在固定一批 `rollouts` 上运行 `noptepochs` 轮小批量梯度步，并配合 `Accelerate` 管理梯度累积与范数裁剪。源码注释记录了一个典型 RL 现象：训练中梯度范数曾一度逼近爆炸，但即便不裁剪最终也往往会自行稳定。

```python
def step_with_rollouts(self, rollouts):
    """Based on fixed rollouts, run PPO for multiple epochs."""
    assert isinstance(self.optimizer, AcceleratedOptimizer)
    rollouts_dataloader = self.get_rollouts_dataloader(rollouts=rollouts)
    stats_list = []
    for epoch_idx in range(self.args.noptepochs):
        for batch_idx, rollouts_batch in tqdm.tqdm(
            enumerate(rollouts_dataloader, 1), disable=not self.accelerator.is_main_process, desc="gradstep"
        ):
            with self.accelerator.accumulate(self.policy):
                ppo_loss, stats_for_this_step = self.compute_loss(rollouts_batch)
                self.accelerator.backward(ppo_loss)
                if self.accelerator.sync_gradients:
                    # Gradient norm almost blows up at some point, but stabilizes eventually, even w/o clipping.
                    if self.args.max_grad_norm is not None:
                        self.accelerator.clip_grad_norm_(self.policy.parameters(), self.args.max_grad_norm)
                    stats_for_this_step["loss/grad_norm"] = self._compute_grad_norm()
                    stats_list.append(stats_for_this_step)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
    return common.merge_dict(stats_list, torch.stack)
```

**2. 策略与价值双裁剪损失 `compute_loss`（Slide 12）**

不仅对策略比率 `ratio = exp(logprob - old_logprob)` 做对称裁剪（典型 `cliprange=0.2`），还对 Critic 预测值 `vpred` 相对旧值 `values` 做区间裁剪。注意最小化损失时带负号 `-advantages * ratio`，因此概念公式中的 $\min$ 在损失空间对应 `torch.maximum`：

```python
def compute_loss(self, rollouts: Dict[str, Tensor]) -> Tuple[Tensor, Dict]:
    values, old_logprob, returns, advantages, queries, query_attn_masks, responses = common.prepare_inputs(
        common.unpack_dict(
            rollouts,
            keys=("values", "logprobs", "returns", "advantages", "queries", "query_attn_masks", "responses"),
        ),
        device=self.accelerator.device,
    )
    outputs = self.policy(queries, query_attn_masks, responses, temperature=self.args.temperature)

    # 价值网络双裁剪损失（防止 Critic 单步剧烈跳变）
    vpred = outputs["values"]
    vpredclipped = torch.clamp(
        vpred, min=values - self.args.cliprange_value, max=values + self.args.cliprange_value
    )
    vf_losses1 = (vpred - returns) ** 2.0
    vf_losses2 = (vpredclipped - returns) ** 2.0
    vf_loss = 0.5 * torch.maximum(vf_losses1, vf_losses2).mean()
    vf_clipfrac = (vf_losses2 > vf_losses1).to(torch.get_default_dtype()).mean()

    # 策略 PPO-Clip 损失（cliprange = 0.2）
    logprob = outputs["logprobs"]
    ratio = torch.exp(logprob - old_logprob)
    pg_losses = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, min=1.0 - self.args.cliprange, max=1.0 + self.args.cliprange)
    pg_loss = torch.maximum(pg_losses, pg_losses2).mean()
    pg_clipfrac = (pg_losses2 > pg_losses).to(torch.get_default_dtype()).mean()

    loss = pg_loss + self.args.vf_coef * vf_loss
```

**3. 轨迹采样与跨分词器重编码 `rollout`（Slide 13）**

真实采样管线远比公式复杂：全程关闭 Dropout（`eval()`），调用 `unwrap_model(..., keep_fp32_wrapper=True)` 适配 FSDP 混合精度生成；采样 `responses` 后分别过一遍 `policy` 和 `ref_policy` 获取 `logprobs`/`values`/`ref_logprobs`；由于策略模型与奖励模型可能使用不同分词器，必须先 `batch_decode` 回文本再重新 `tokenizer(...)` 喂给 `reward_model`；最后将所有微批拼接到整批缓冲后，再在循环外统一计算优势，以获得更大的样本量用于奖励/优势白化统计。

**4. 单边 KL 裁剪与奖励塑形 `_shape_reward`（Slide 14）**

理论公式常写逐 Token 精确 KL 或 $\log \pi_\theta - \log \pi_{\text{ref}}$，但 AlpacaFarm 生产代码直接做了**零下界单边裁剪**：

```python
def _shape_reward(
    self, rewards: Tensor, responses: Tensor, logprobs: Tensor, ref_logprobs: Tensor
) -> Dict[str, Tensor]:
    # For some reason, line below doesn't work.
    # kl = (logits.softmax(dim=-1) * (logits.log_softmax(dim=-1) - ref_logits.log_softmax(dim=-1))).sum(dim=-1)
    kl = torch.clamp(logprobs - ref_logprobs, min=0.0)
    non_score_rewards = -self.kl_ctl.value * kl
    shaped_rewards = non_score_rewards.clone()
    # 注意工程隐患：若 pad_token_id == eos_token_id，此处 terminal_positions 会出现差 1 下标 bug
    terminal_positions = (responses != self.tokenizer.pad_token_id).sum(dim=1) - 1
    shaped_rewards[list(range(rewards.size(0))), terminal_positions] += rewards
    return dict(shaped_rewards=shaped_rewards, non_score_rewards=non_score_rewards, kl=kl)
```

为何 `torch.clamp(logprobs - ref_logprobs, min=0.0)` 能挽救训练稳定性？假设优化中途策略发生异常偏移，导致已采样 Token 上新策略对数概率暴跌（`logprobs << ref_logprobs`），此时未裁剪的 $\log \pi_\theta - \log \pi_{\text{ref}}$ 是一个极大的**负数**，乘上 $-\beta$ 后反而变成一笔**巨额正向虚假奖励**！模型会被正反馈进一步推向彻底崩溃。单边裁剪虽然有偏，但堵死了这一发散正反馈环（下文 GRPO 将用无偏且逐点非负的 $k_3$ 估计量从根源优雅解决此问题）。

**5. 广义优势估计 `_estimate_advantage` 与 Bandit 望远镜抵消（Slide 15）**

```python
def _estimate_advantage(self, rewards: Tensor, values: Tensor) -> Dict[str, Tensor]:
    if self.args.whiten_rewards:
        rewards = torch_ops.whiten(rewards, shift_mean=False)
    lastgaelam = 0
    advantages_reversed = []
    gen_length = self.args.response_len
    for t in reversed(range(gen_length)):
        nextvalues = values[:, t + 1] if t < gen_length - 1 else 0.0
        delta = rewards[:, t] + self.args.gamma * nextvalues - values[:, t]
        lastgaelam = delta + self.args.gamma * self.args.lam * lastgaelam
        advantages_reversed.append(lastgaelam)
    advantages = torch.stack(advantages_reversed[::-1], dim=1)
    returns = advantages + values
    advantages = torch_ops.whiten(advantages, shift_mean=True)
    return dict(returns=returns, advantages=advantages)
```

<div class="formula-card">

<div class="box-label">数学推导 · 为何在 LLM Bandit 中 γ = λ = 1 会让 GAE 退化为蒙特卡洛回报减基线？</div>

标准 GAE 定义为指数加权的时序差分（TD）误差之和：

$$
\hat{A}_t^{\mathrm{GAE}(\gamma,\lambda)} = \sum_{l=0}^{T-1-t} (\gamma\lambda)^l \delta_{t+l}^V, \qquad \delta_k^V = r_k + \gamma V(s_{k+1}) - V(s_k)
$$

在 LLM 生成这类末端单次给奖的 Bandit 设定下，实验普遍发现直接取 $\gamma = 1, \lambda = 1$（无折扣、无 TD 自举截断）效果极佳。代入 $\gamma = \lambda = 1$ 并显式展开求和（终止状态价值 $V(s_T) \equiv 0$）：

$$
\begin{aligned}
\hat{A}_t^{\mathrm{GAE}(1, 1)} &= \sum_{l=0}^{T-1-t} \Big(r_{t+l} + V(s_{t+l+1}) - V(s_{t+l})\Big) \\
&= \sum_{l=0}^{T-1-t} r_{t+l} + \Big(\cancel{V(s_{t+1})} - V(s_t)\Big) + \Big(\cancel{V(s_{t+2})} - \cancel{V(s_{t+1})}\Big) + \dots + \Big(\underbrace{V(s_T)}_{=0} - \cancel{V(s_{T-1})}\Big) \\
&= \underbrace{\sum_{k=t}^{T-1} r_k}_{\text{Reward-to-go } G_t} - V(s_t)
\end{aligned}
$$

所有中间步的 $V(s_{t+1}), \dots, V(s_{T-1})$ 在望远镜求和（Telescoping Sum）中精确两两抵消！这揭示了一个关键事实：**Critic 网络 $V_\psi(s_t)$ 在 LLM 后训练中并未真正承担多步动态规划的信用分配，本质上只是在充当一个昂贵的方差缩减基线（Baseline）**——既然只是基线，为什么不直接用同题多采样的经验均值代替整个百亿参数 Critic 网络？

</div>

在正常的 PPO 运行中（Slide 16，LLaMA-7B 上 400 步监控曲线），由于本质上是平滑的 Bandit 优化，应观察到：序列级 KL（`objective/kl_sum_seq`）温和抬升并稳定在 $15\text{–}50$；综合奖励（`objective/rewards`）从约 $2.2$ 单调攀升至 $3.2\text{–}3.8$；负 KL 惩罚（`objective/non_score_rewards`）从 $0$ 平缓下降至 $-1.0 \sim -1.5$。

### 2.4 为什么 RLVR 既不选 PPO 也不选 DPO？

Slide 17 总结了行业在大规模推理强化学习中同时放弃 PPO 与 DPO 的核心约束：

| 算法路线 | 显存与模型副本 | 在线/离线属性 | 反馈数据结构 | 应用于大规模 RLVR 的核心瓶颈 |
| :--- | :--- | :--- | :--- | :--- |
| **PPO** | 4 套模型（Actor + Ref + RM + **同体量 Critic**） | 在线 On-policy | 标量奖励 | Critic 使静态显存与优化器状态翻倍；代码实现脆弱；长 CoT 中间前缀价值极难拟合 |
| **DPO** | 2 套模型（Actor + Ref） | 原生**离线**（需迭代改造才准在线） | 成对偏好 $(y_w \succ y_l)$（Bradley-Terry） | RLVR 任务天然是单题独立验证的绝对正误，而非成对偏好；离线分布偏移严重 |
| **GRPO** | **2 套模型**（Actor + Ref，Verifiers 为轻量规则/沙盒） | 原生**在线** | 组内独立可验证标量奖励 $\{r_1, \dots, r_G\}$ | 彻底去掉 Critic，极简高效；但原版存在长度偏置与难度偏置（见下节修正） |

---

## 3. GRPO 算法体系与统计无偏性修正（GRPO $\to$ Dr. GRPO $\to$ DAPO）

### 3.1 GRPO 核心公式与极简实现

**GRPO（Group Relative Policy Optimization）** 由 DeepSeekMath（Shao et al., 2024）提出（Slide 18）。它保留 PPO 的重要性比率裁剪框架，彻底移除 Critic 网络与 GAE，改为对同一问题 $q$ 从旧策略 $\pi_{\theta_{\text{old}}}$ 并行采样 $G$ 条完整输出 $\{o_1, o_2, \dots, o_G\}$，用组内奖励的 Z-score 作为每条轨迹（及其全部 Token）的共享优势：

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{q \sim P(Q),\; \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)}\!\left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left\{ \min\!\Big(\rho_{i,t}(\theta)\hat{A}_i,\; \operatorname{clip}\!\big(\rho_{i,t}(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\hat{A}_i\Big) - \beta\,\mathbb{D}_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right) \right\} \right]
$$

其中逐 Token 重要性采样比率与原版组相对优势分别为：

$$
\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}, \qquad \hat{A}_i = \frac{r_i - \operatorname{mean}(\{r_1, \dots, r_G\})}{\operatorname{std}(\{r_1, \dots, r_G\})}
$$

**核心退化洞见**：当采用严格在线单步更新（每次 Rollout 后仅做 1 步梯度更新，此时 $\theta = \theta_{\text{old}} \implies \rho_{i,t} = 1$，裁剪区间不触发）时，GRPO 精确退化为**带组内归一化奖励与 KL 正则的纯策略梯度**。

<div class="formula-card">

<div class="box-label">数学推导 · GRPO 采用的 Schulman k₃ KL 估计器为何既无偏又逐点非负？</div>

GRPO 不采用 AlpacaFarm 的有偏单边裁剪，也不采用可能为负且方差巨大的朴素蒙特卡洛估计 $k_1 = \log\frac{\pi_\theta}{\pi_{\text{ref}}}$，而是采用 Schulman 提出的 $k_3$ 估计量：

$$
\hat{D}_{\mathrm{KL}}^{(k_3)}(o_{i,t}) = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - \log \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - 1
$$

记比值 $x = \frac{\pi_{\text{ref}}(o)}{\pi_\theta(o)} > 0$，函数 $f(x) = x - \ln x - 1$ 同时满足两条优美性质：

1. **严格逐点非负（杜绝负 KL 虚假正奖励）**：求导得 $f'(x) = 1 - \frac{1}{x}$，$f''(x) = \frac{1}{x^2} > 0$。故 $f(x)$ 为严格凸函数，唯一全局最小值在 $x = 1$ 处取得 $f(1) = 0$，即对任意样本恒有 $f(x) \ge 0$。
2. **严格无偏（期望精确等于反向 KL 散度）**：在当前策略 $\pi_\theta$ 下取期望，

$$
\begin{aligned}
\mathbb{E}_{o \sim \pi_\theta}\!\left[\frac{\pi_{\text{ref}}(o)}{\pi_\theta(o)} - \log\frac{\pi_{\text{ref}}(o)}{\pi_\theta(o)} - 1\right]
&= \sum_o \cancel{\pi_\theta(o)}\,\frac{\pi_{\text{ref}}(o)}{\cancel{\pi_\theta(o)}} + \mathbb{E}_{o \sim \pi_\theta}\!\left[\log\frac{\pi_\theta(o)}{\pi_{\text{ref}}(o)}\right] - 1 \\
&= \underbrace{\sum_o \pi_{\text{ref}}(o)}_{=1} + D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}}) - 1 = D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})
\end{aligned}
$$

相比朴素估计量 $k_1 = -\ln x$，$k_3$ 加入了零均值控制变量 $(x - 1)$，在 $x \approx 1$ 附近二阶泰勒展开为 $\frac{1}{2}(x-1)^2$，一阶线性噪声完全抵消，显著压低了梯度方差。

</div>

正因为去掉了 Critic 网络，GRPO 的工程实现极为简洁（Slides 19–20）。以下来自 `McGill-NLP/nano-aha-moment` 的核心两段代码几乎就是完整严格在线版 GRPO 的全部训练逻辑——唯一微调是在标准差分母加上 `1e-4` 数值稳定项防止全对/全错组除零：

```python
# 1. 严格在线 GRPO 策略梯度损失 + k3 KL 惩罚（Slide 19）
def compute_pg_loss(
    policy_model: Union[DeepSpeedEngine, PreTrainedModel],
    reference_model: Union[DeepSpeedEngine, PreTrainedModel],
    batch: Dict[str, torch.Tensor],
    total_response_len: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    input_ids = batch["input_ids"]            # [batch_size, seq_len]
    attention_mask = batch["attention_mask"]  # [batch_size, seq_len]
    labels = batch["labels"]                  # [batch_size, seq_len], prompt 位置为 -100
    advantages = batch["advantages"]          # [batch_size, seq_len]

    model_inputs = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    labels_mask = (labels[..., 1:] != -100).float()

    with torch.no_grad():
        ref_logps = compute_token_log_probs(reference_model, model_inputs, TEMPERATURE)
    logps = compute_token_log_probs(policy_model, model_inputs, TEMPERATURE)

    # Schulman k3 非负无偏 KL 估计
    kl_penalty = torch.exp(ref_logps - logps) - (ref_logps - logps) - 1
    kl_penalty = kl_penalty * labels_mask

    entropy = -logps.sum() / labels_mask.sum()
    policy_loss = (-logps * advantages[..., 1:]) * labels_mask
    loss = (policy_loss + KL_COEFFICIENT * kl_penalty).sum() / total_response_len
    return loss, {"entropy": entropy.item()}
```

```python
# 2. 分组奖励核算与组内 Z-score 优势构造（Slide 20）
groups = [
    list(range(i, i + GENERATIONS_PER_SAMPLE))
    for i in range(0, len(all_generations), GENERATIONS_PER_SAMPLE)
]
for sample, group_indices in zip(samples, groups):
    finish_reasons = [all_finish_reasons[i] for i in group_indices]
    response_token_ids = [all_generations[i] for i in group_indices]
    responses = tokenizer.batch_decode(response_token_ids, skip_special_tokens=False)

    rewards_and_metrics = [compute_reward(resp, sample) for resp in responses]
    rewards, reward_metrics = zip(*rewards_and_metrics)
    rewards = np.array(rewards)  # [group_size]

    # Vanilla GRPO 优势：加入 1e-4 防止 std=0 除零
    response_advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
    advantages = [[resp_adv] * len(resp) for resp_adv, resp in zip(response_advantages, response_token_ids)]
```

在 DeepSeekMath 原始论文（Slide 21，DeepSeekMath-Instruct 1.3B 于 GSM8K 与 MATH 的训练曲线）中，结果监督 GRPO（`GRPO+OS`）与过程监督 GRPO（`GRPO+PS`）均大幅击败仅在正确样本上微调的离线 RFT 与在线 Online RFT；当时在 1.3B 规模上 `GRPO+PS` 略高于 `GRPO+OS`，但后文 DeepSeek-R1 将证明过程奖励模型（PRM）在大规模推理中为何最终被放弃。

### 3.2 交互实验室：实时观察 GRPO 组内优势畸变与梯度消失

在展开 Dr. GRPO 的数学批判之前，请使用下方交互组件亲手测试二值验证奖励 $R \in \{0, 1\}$ 下组内统计量的数值行为：

<div data-widget="cs336-grpo-kl"></div>

**建议动手验证的三组关键相变**：
1. **观察难度偏置（保持模式 `0`：标准 GRPO ÷ std）**：将组内正确数 $k$ 从中等难度 `4 / 8` 分别拖向极难 `1 / 8` 与极易 `7 / 8`。可见标准差 $\sigma$ 从 $0.500$ 收缩至 $0.331$，导致 `1 / 8` 中唯一正确样本的优势 $A^+$ 飙升至 `+2.65`（相对 `4 / 8` 时的 `+1.00` 放大了 $2.65\times$），`7 / 8` 中唯一错误样本的负惩罚飙升至 `-2.65`——极易题与极难题的梯度权重被不成比例地放大；
2. **验证无偏修正（切换模式 `1`：Dr. GRPO 去 std 除数）**：再次在 `1 / 8`、`4 / 8`、`7 / 8` 之间拖动，可见优势值严格保持线性：$A^+ = 1 - p$，$A^- = -p$（幅度恒落在 $[-1, 1]$ 内），不再因 $\sigma \to 0$ 发生梯度畸变；
3. **触发零梯度黑洞**：将 $k$ 拖到 `0 / 8`（全错）或 `8 / 8`（全对），两种模式均立刻给出 $A^+ = A^- = 0$。这意味着该 Prompt 耗尽了整组 $G=8$ 条长轨迹的推理算力，但在反向传播中贡献 **0 梯度**——这是后续难度筛选与动态采样（Dynamic Sampling）的直接系统动因。

### 3.3 严谨推导：基线定理与原版 GRPO 的双重偏置（Dr. GRPO）

Liu et al. (2025) 在 *Understanding R1-Zero-Like Training: A Critical Perspective*（Slides 22–24）中对照 Sutton & Barto《强化学习导论》第 13.4 节指出：**原版 GRPO 的目标函数同时存在两处隐蔽的统计偏置**。

![Slide 23：原版 GRPO 与无偏 Dr. GRPO 目标函数对比及 Token 效率曲线](/assets/slides/lec16/slide-23.jpg)

![Slide 24：GRPO 长度偏置机制与 Dr. GRPO 五联消融曲线](/assets/slides/lec16/slide-24.jpg)

<div class="formula-card">

<div class="box-label">数学推导 · 基线定理、Dr. GRPO 与 RLOO 的精确等价性，以及双重偏置根源</div>

**一、为什么减去组均值 $\mu_G$ 合法（等价于 RLOO），而除以 $\sigma_G$ 破坏无偏性？**

由 Sutton & Barto 基线定理，对任意仅依赖状态/问题 $q$ 而不依赖当前动作 $o_i$ 的基线 $b(q)$，其对策略梯度的期望贡献严格为零：

$$
\mathbb{E}_{o_i \sim \pi_\theta(\cdot \mid q)}\!\left[b(q)\,\nabla_\theta \log \pi_\theta(o_i \mid q)\right] = b(q)\sum_{o_i} \nabla_\theta \pi_\theta(o_i \mid q) = b(q)\,\nabla_\theta 1 = 0
$$

那么在 Dr. GRPO 中，直接使用包含 $o_i$ 自身的组均值 $\mu_G = \frac{1}{G}\sum_{j=1}^G R_j$ 作为基线，是否会引入偏差？将其显式拆分如下：

$$
\hat{A}_i^{\text{Dr.GRPO}} = R_i - \frac{1}{G}\sum_{j=1}^G R_j = \left(1 - \frac{1}{G}\right) R_i - \frac{1}{G}\sum_{j \neq i} R_j = \frac{G-1}{G}\left(R_i - \underbrace{\frac{1}{G-1}\sum_{j \neq i} R_j}_{b_{-i}(q),\; \text{与 } o_i \text{ 条件独立}}\right) = \frac{G-1}{G}\,\hat{A}_i^{\text{RLOO}}
$$

由于给定问题 $q$ 时 $G$ 条轨迹相互独立，留一均值 $b_{-i}(q)$ 与动作 $o_i$ 完全独立，满足 $\mathbb{E}[b_{-i}(q)\nabla_\theta \log\pi_\theta(o_i \mid q)] = 0$。因此 **Dr. GRPO 的 $\hat{A}_i = R_i - \mu_G$ 与留一基线（RLOO）仅相差全局常数因子 $\frac{G-1}{G}$，梯度方向严格无偏**！

反之，原版 GRPO 额外除以随机变量 $\sigma_G = \sqrt{\frac{1}{G}\sum_{j=1}^G (R_j - \mu_G)^2}$。该除数非线性耦合了整组动作，且对于通过率为 $p(q)$ 的二值奖励题，$\sigma_G \approx \sqrt{p(1-p)}$。在极易（$p=0.9$）或极难（$p=0.1$）题上 $\sigma_G = 0.3$，梯度被放大 $1/0.3 = 3.33\times$；而在信息熵最大、最值得学习的中等难度题（$p=0.5$）上 $\sigma_G = 0.5$，权重仅 $2\times$——形成违背课程直觉的**问题级难度偏置（Question-Level Difficulty Bias）**。

**二、为什么逐序列除数 $\frac{1}{|o_i|}$ 诱发“错题越写越长”？（Response-Level Length Bias）**

考察严格在线单步更新（$\rho_{i,t} = 1$），第 $i$ 条长度为 $L_i = |o_i|$ 的轨迹在原版 GRPO 中的梯度为：

$$
\nabla_\theta \mathcal{J}_i^{\text{GRPO}} = \frac{\hat{A}_i}{L_i} \sum_{t=1}^{L_i} \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t})
$$

每个 Token 分摊的梯度步长系数正比于 $\frac{\hat{A}_i}{L_i}$：
- **正确答案（$\hat{A}_i > 0$）**：$\frac{\hat{A}_i}{L_i}$ 随 $L_i$ 增大而减小 $\implies$ **越短的正确答案获得越强的正强化**；
- **错误答案（$\hat{A}_i < 0$）**：惩罚绝对值 $\frac{|\hat{A}_i|}{L_i}$ 同样随 $L_i$ 增大而减小！当 $L_i \to \infty$ 时 $\frac{|\hat{A}_i|}{L_i} \to 0$ $\implies$ **错误答案写得越长，每个 Token 受到的负向惩罚反而越轻**！

</div>

**Dr. GRPO 的极简修正**仅需两步：移除逐轨迹的 $\frac{1}{|o_i|}$（改为除以全局最大上下文常数 $L_{\max}$ 或全批有效 Token 总数），同时移除优势分母的 $\sigma_G$。Slide 23–24 的五联消融曲线清晰验证了修正效果：
- **Token 效率**：Dr. GRPO 仅用约 **520 Tokens** 便达到超过 $0.6$ 的平均奖励，而原版 GRPO 输出长度膨胀至 **1000+ Tokens** 才取得相当奖励；
- **基准准确率**：Dr. GRPO 与原版 GRPO 持平甚至略高（平均分约 $23\%\text{–}24\%$）；
- **正误长度分化**：二者正确回答长度几乎一致（约 $400$ Tokens），但原版 GRPO 错误回答长度从 $1.0\text{K}$ 一路恶化至近 $2.0\text{K}$，而 **Dr. GRPO 的错误回答长度始终被压制在 $1.0\text{K}$ 附近**，根治了病态废话膨胀。

### 3.4 工程延伸：DAPO 的非对称裁剪（Clip-Higher）与熵坍缩防治

当对同一批 Rollout 执行多步更新（或异步流水线存在策略滞后）时，标准对称裁剪 $[1-\epsilon, 1+\epsilon]$（$\epsilon = 0.2$）在长思维链 RLVR 中极易诱发**熵坍缩（Entropy Collapse）**：
- 设某关键反思转折词（如 `"Wait"`, `"Alternatively"`）当前概率仅 $\pi_{\theta_{\text{old}}}(a|s) = 0.01$，即使在正确轨迹上拿到高正优势 $\hat{A} > 0$，对称上界 $1+0.2$ 最多只允许单步升至 $0.012$（绝对增量仅 $+0.002$）；
- 反之，高概率惯性词（$\pi_{\theta_{\text{old}}} = 0.90$）几乎不受上界束缚，一旦受抑也能一步跌落 $0.18$。结果是探索性低概率词被锁死，高频模板迅速垄断分布，策略熵 $H(\pi_\theta)$ 过早跌向零。

**DAPO（Decoupled Clip and Dynamic Sampling Policy Optimization）** 为此引入四项与 Dr. GRPO 高度互补的工业级补丁：
1. **Clip-Higher 非对称裁剪**：解耦上下界 $\operatorname{clip}(\rho_{i,t},\, 1 - \epsilon_{\text{low}},\, 1 + \epsilon_{\text{high}})$，典型取 $\epsilon_{\text{low}} = 0.2$、$\epsilon_{\text{high}} = 0.28\text{–}0.30$，专门放宽低概率探索 Token 的上升空间；
2. **Token 级全局损失归一化**：与 Dr. GRPO 一致，以全批有效 Token 总数归一化，消除 $\frac{1}{|o_i|}$ 长度偏置；
3. **动态采样（Dynamic Sampling）**：在 Rollout 阶段持续过滤掉 $k=0$（全错）与 $k=G$（全对）的零梯度 Prompt，凑满 100% 有效方差组后再触发反向传播；
4. **移除或极小化 KL 系数（$\beta \to 0$）**：在纯可验证推理阶段，策略必须大幅偏离短回复 SFT 参考分布才能生长出长思维链，强 KL 锚定反而束缚推理上限。

---

## 4. 三大开源推理模型实战案例剖析

算法公式只是起点，真正决定推理模型上限的是**数据难度过滤、冷启动 SFT、奖励裁决、长度控制、蒸馏与分布式 RL 基础设施**的系统组合。本讲系统对比了三大里程碑开源工作：**DeepSeek-R1**、**Kimi k1.5** 与 **Qwen3**（Slides 25–54）。

### 4.1 案例一：DeepSeek-R1 —— 从 R1-Zero、四阶段流水线到 800K 蒸馏

2025 年 1 月 22 日发布的 **DeepSeek-R1** 带来了四项标志性突破（Slide 26）：综合性能追平并超越 OpenAI o1；给出了极简且公开的 GRPO 配方；**终结了业界“必须使用 MCTS 或 PRM 才能复现 o1”的猜测**；同时在纯 RL 起步（R1-Zero）与强到弱蒸馏（Distill-R1）两端均给出极强实证。

#### 受控实验 DeepSeek-R1-Zero 与“顿悟时刻”的双面审视

DeepSeek-R1-Zero 直接以未做任何推理 SFT 冷启动的 **DeepSeek-V3 基座**起步，仅用两条纯规则可验证奖励运行 GRPO（不含过程监督 PRM，Slides 27–28）：
- **准确率奖励（Accuracy Reward）**：数学最终答案规则匹配、代码编译并通过预设单元测试；
- **格式奖励（Format Reward）**：强制将思考过程包裹在 `<think>...</think>` 标签内。

| 模型（Slide 28 受控对比） | AIME 2024 `pass@1` | AIME 2024 `cons@64` | MATH-500 `pass@1` | GPQA Diamond `pass@1` | LiveCodeBench `pass@1` | CodeForces Rating |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| OpenAI-o1-mini | 63.6 | 80.0 | 90.0 | 60.0 | 53.8 | 1820 |
| OpenAI-o1-0912 | 74.4 | 83.3 | 94.8 | 77.3 | 63.4 | 1843 |
| **DeepSeek-R1-Zero** | **71.0** | **86.7** | **95.9** | **73.3** | **50.0** | **1444** |

训练过程中出现了两个广为传播的现象（Slide 29）：无显式长度奖励下，平均响应长度在 8,000+ 步内从不足 $1,000$ Tokens 自然增长至近 **$10,000$ Tokens**；模型在解方程 $\sqrt{a - \sqrt{a+x}} = x$ 时自发输出 *"Wait, wait. Wait. That's an aha moment I can flag here. Let's reevaluate this step-by-step..."* 并回溯改错。

![Slide 29：R1-Zero 训练中响应长度攀升与“Aha Moment”案例](/assets/slides/lec16/slide-29.jpg)

![Slide 30：Dr. GRPO 对长度膨胀与基座原生反思模式的冷静再审视](/assets/slides/lec16/slide-30.jpg)

但讲者结合 Dr. GRPO 的后续研究（Slide 30）提醒必须**冷静去魅**：
1. **长度增长部分源于目标函数偏置**：原版 GRPO 的 $\frac{1}{|o_i|}$ 偏置会系统性纵容错误样本越写越长；去除该偏置后，增长幅度显著收窄；
2. **基座模型原本就具备“Aha”反思先验**：未经任何 RL 的原始基座在求解三角连乘题时，本就能自发生成 *"Aha! I can use this to get... This looks messy, but I notice..."* 的反思语句。RLVR 的真实作用是**大幅放大并选择性强化基座中已有的正确验证与回溯路径**，而非凭空创造认知原语。

#### DeepSeek-R1 四阶段完整流水线与冷启动数据效率

R1-Zero 存在输出可读性差、思维链中英文混杂及通用对话能力薄弱三大短板。正式版 **DeepSeek-R1** 将管线升级为四阶段（Slides 31–35）：

1. **Stage 1 · 长 CoT 冷启动 SFT（Cold-Start SFT）**：收集少量高质量可读长 CoT（方法包括 few-shot 提示、引导反思与验证、挑选 R1-Zero 可读输出并经人工精修，原始来源未完全披露）微调 DeepSeek-V3，消除纯 RL 早期冷启动不稳定并大幅改善可读性。
   - 极少样本即可高效激活推理能力：Slide 33 引用 Stanford **s1-32B** 印证，仅用 **1,000 条**来自 Gemini / R1 的数学与科学题长 CoT 做 SFT（配合测试时 Budget Forcing），即可让 Qwen2.5-32B 在 AIME 2024 从 $26.7\%$ 跃升至 $56.7\%$、MATH-500 达 $93.0\%$：

| 模型（Slide 33 SFT 样本效率对比） | 样本量 `# ex.` | AIME 2024 | MATH-500 | GPQA Diamond |
| :--- | :---: | :---: | :---: | :---: |
| o1-preview / o1-mini / o1 | N.A. | 44.6 / 70.0 / **74.4** | 85.5 / 90.0 / **94.8** | 73.3 / 60.0 / **77.3** |
| Gemini 2.0 Flash Thinking | N.A. | 60.0 | N.A. | N.A. |
| Qwen2.5-32B-Instruct / QwQ-32B | N.A. | 26.7 / 50.0 | 84.0 / 90.6 | 49.0 / 65.2 |
| DeepSeek-R1 / DeepSeek-R1-Distill | $\gg 800\text{K}$ / $800\text{K}$ | **79.8** / 72.6 | **97.3** / 94.3 | **71.5** / 62.1 |
| Sky-T1 / Bespoke-32B | 17K / 17K | 43.3 / **63.3** | 82.4 / **93.0** | 56.8 / 58.1 |
| s1 w/o BF / **s1-32B** | **1K** / **1K** | 50.0 / **56.7** | 92.6 / **93.0** | 56.6 / **59.6** |

2. **Stage 2 · 面向推理的大规模 GRPO（叠加语言一致性奖励）**：算法与 R1-Zero 相同，但针对多语言 RL 中策略自发产生“中英文混杂切换”的现象，新增**语言一致性奖励**（按目标语言词元在 CoT 中占比计分并与准确率相加），以极轻微的推理分数折损换取显著可读性提升（Slide 34）。
3. **Stage 3 · 拒绝采样 + 通用 SFT（共 800K 样本，训练 2 Epochs）**（Slide 35）：
   - **推理数据（600K）**：不仅包含规则可验证题，还纳入“写出定理 X 的证明”等非客观验证任务，使用 **DeepSeek-V3 作为裁判（LLM-as-a-Judge）** 过滤筛选；
   - **非推理通用数据（200K）**：直接复用 DeepSeek-V3 的通用写作、事实问答与角色扮演 SFT 语料。
4. **Stage 4 · 全场景通用 RLHF（依然使用 GRPO）**（Slide 35）：在可验证推理任务复用 R1-Zero 规则奖励，在开放通用任务接入 V3 偏好奖励模型，全流程统一使用 GRPO 而非 PPO。

最终 **DeepSeek-R1**（MoE 671B 总参数 / 37B 激活参数）在数学、代码、英文与中文全维度基准上追平乃至超越 OpenAI o1-1217（Slide 36）：

| 类别 | 基准测试（指标） | Claude-3.5-Sonnet | GPT-4o 0513 | DeepSeek-V3 | o1-mini | o1-1217 | DeepSeek-R1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **English** | MMLU (Pass@1) / MMLU-Redux (EM) | 88.3 / 88.9 | 87.2 / 88.0 | 88.5 / 89.1 | 85.2 / 86.7 | **91.8** / — | 90.8 / **92.9** |
| | MMLU-Pro (EM) / DROP (3-shot F1) | 78.0 / 88.3 | 72.6 / 83.7 | 75.9 / 91.6 | 80.3 / 83.9 | — / 90.2 | **84.0** / **92.2** |
| | IF-Eval (Strict) / GPQA Diamond | **86.5** / 65.0 | 84.3 / 49.9 | 86.1 / 59.1 | 84.8 / 60.0 | — / **75.7** | 83.3 / 71.5 |
| | SimpleQA / FRAMES (Acc.) | 28.4 / 72.5 | 38.2 / 80.5 | 24.9 / 73.3 | 7.0 / 76.9 | **47.0** / — | 30.1 / **82.5** |
| | AlpacaEval 2.0 / ArenaHard | 52.0 / 85.2 | 51.1 / 80.4 | 70.0 / 85.5 | 57.8 / 92.0 | — / — | **87.6** / **92.3** |
| **Code** | LiveCodeBench (Pass@1-COT) | 38.9 | 32.9 | 36.2 | 53.8 | 63.4 | **65.9** |
| | Codeforces Percentile / Rating | 20.3 / 717 | 23.6 / 759 | 58.7 / 1134 | 93.4 / 1820 | **96.6** / **2061** | 96.3 / 2029 |
| | SWE Verified / Aider-Polyglot | **50.8** / 45.3 | 38.8 / 16.0 | 42.0 / 49.6 | 41.6 / 32.9 | 48.9 / **61.7** | 49.2 / 53.3 |
| **Math** | AIME 2024 / MATH-500 / CNMO 2024 | 16.0 / 78.3 / 13.1 | 9.3 / 74.6 / 10.8 | 39.2 / 90.2 / 43.2 | 63.6 / 90.0 / 67.6 | 79.2 / 96.4 / — | **79.8** / **97.3** / **78.8** |
| **Chinese** | CLUEWSC / C-Eval / C-SimpleQA | 85.4 / 76.7 / 55.4 | 87.9 / 76.0 / 58.7 | 90.9 / 86.5 / **68.0** | 89.9 / 68.9 / 40.3 | — | **92.8** / **91.8** / 63.7 |

#### 强到弱蒸馏（Distill-R1）与 PRM / MCTS 失败复盘

让训练完毕的 DeepSeek-R1 生成 **80 万条（800K）** 长 CoT 轨迹，直接通过纯 SFT 蒸馏到非推理稠密基座 **Qwen2.5** 与 **Llama-3**（1.5B–70B，甚至无需对小模型再跑 RL，Slide 37），即可令 32B/70B 开源小模型全面超越 GPT-4o、Claude-3.5-Sonnet 与 o1-mini：

| 蒸馏小模型 vs 闭源基线（Slide 37） | AIME 2024 `pass@1` | AIME 2024 `cons@64` | MATH-500 `pass@1` | GPQA Diamond `pass@1` | LiveCodeBench `pass@1` | CodeForces Rating |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-4o-0513 / Claude-3.5-Sonnet | 9.3 / 16.0 | 13.4 / 26.7 | 74.6 / 78.3 | 49.9 / 65.0 | 32.9 / 38.9 | 759 / 717 |
| OpenAI-o1-mini / QwQ-32B-Preview | 63.6 / 50.0 | 80.0 / 60.0 | 90.0 / 90.6 | 60.0 / 65.2 | 53.8 / 41.9 | **1820** / 1316 |
| DeepSeek-R1-Distill-Qwen-1.5B / 7B | 28.9 / 55.5 | 52.7 / 83.3 | 83.9 / 92.8 | 33.8 / 49.1 | 16.9 / 37.6 | 954 / 1189 |
| DeepSeek-R1-Distill-Qwen-14B / **32B** | 69.7 / **72.6** | 80.0 / 83.3 | 93.9 / 94.3 | 59.1 / 62.1 | 53.1 / 57.2 | 1481 / 1691 |
| DeepSeek-R1-Distill-Llama-8B / **70B** | 50.4 / 70.0 | 80.0 / **86.7** | 89.1 / **94.5** | 49.0 / **65.2** | 39.6 / **57.5** | 1205 / 1633 |

<div class="intuition-box">

<div class="box-label">工程反面教材 · DeepSeek-R1 为何彻底放弃 PRM 与 MCTS？（Slide 38）</div>

1. **过程奖励模型（PRM，如 PRM800k / DeepSeekMath）三大死穴**：
   - 通用推理中极难形式化界定“细粒度的一步”边界；
   - 判定中间步骤对错本身极难——模型自动标注精度不足，人工标注完全不可扩展；
   - 一旦引入参数化 PRM，**必然重新把 Goodhart 奖励黑客带回 RLVR**，不断重训 PRM 徒增算力与复杂度，在大规模 RL 中性价比极低。
2. **蒙特卡洛树搜索（MCTS）的结构性失配**：
   - 围棋每步合法落子数有限（$\le 361$），而 Token 生成面对的是词表规模 $|\mathcal{V}| \sim 10^5$ 的天文级开放搜索空间；在训练期运行价值模型引导的 MCTS 不仅代价极高，且极易在局部搜索树中陷入局部最优。

</div>

---

### 4.2 案例二：Kimi k1.5 —— 在线镜像下降、长度控制与分布式 RL 基础设施

与 DeepSeek-R1 几乎同期发布的 **Kimi k1.5** 独立验证了纯长上下文 RL 超越 o1 的可扩展性（AIME 2024 **77.5%** vs o1 74.4%，MATH-500 **96.2%** vs o1 94.8%，Codeforces **94 百分位**，LiveCodeBench v5 **62.5%**，多模态视觉推理 MathVista **74.9%** vs o1 71%，Slides 39–40），并披露了与 R1 高度互补的算法推导与底层系统架构。

#### 数据筛选、课程学习与 CoT 裁判模型（Slides 41, 44）

- **剔除假阳性题型**：跨越 STEM、竞赛与多模态收集均衡语料，但**严格剔除选择题与判断题**（防止模型靠蒙猜拿到假阳性奖励）；
- **模型自适应难度过滤**：用 SFT 模型在较高温度下多轮采样（PPT 记为 Best-of-8 失败保留，原文描述采样 10 次测通过率），滤除简单题；
- **动态课程学习**：按难度标签由易到难推进，并按比例 $\propto (1 - \text{success\_rate})$ 采样问题，避免算力浪费在已攻克的题目上；
- **高可信验证器构造**：代码任务利用已有真值解自动合成新测试用例执行单测；数学任务针对化简形式等价性，用 **80 万条样本专门训练了 CoT Reward Model**——人工抽检显示，**直接打分 RM 准确率仅 $84.4\%$，而先思考再判定的 CoT RM 准确率高达 $98.5\%$**。

#### Kimi RL 完整数学推导：从 DPO 式闭式解到无偏在线策略梯度（Slide 42）

<div class="formula-card">

<div class="box-label">数学推导 · 完整展开 Kimi k1.5 的在线镜像下降代理损失与梯度</div>

给定当前迭代参考策略 $\pi_{\theta_i}$ 与基于参考答案的奖励 $r(x, y, y^*)$，求解 KL 正则化期望奖励最大化问题：

$$
\max_{\pi} \; \mathbb{E}_{(y, z) \sim \pi(\cdot \mid x)}\!\left[r(x, y, y^*)\right] - \tau\,\mathrm{KL}\!\left(\pi(\cdot \mid x) \,\|\, \pi_{\theta_i}(\cdot \mid x)\right)
$$

其中 $z$ 为思考链，$y$ 为最终答案。写出拉格朗日函数（约束 $\sum_{y,z} \pi(y,z\mid x)=1$）并令变分导数为零，得到与 DPO 同构的非参数闭式最优策略：

$$
\pi^*(y, z \mid x) = \frac{1}{Z(x)}\,\pi_{\theta_i}(y, z \mid x)\exp\!\left(\frac{r(x, y, y^*)}{\tau}\right), \qquad Z(x) = \sum_{y,z} \pi_{\theta_i}(y, z \mid x)\exp\!\left(\frac{r(x, y, y^*)}{\tau}\right)
$$

两边取自然对数并乘以 $\tau$ 移项，得核心恒等式：

$$
r(x, y, y^*) - \tau \log Z(x) = \tau \log \frac{\pi^*(y, z \mid x)}{\pi_{\theta_i}(y, z \mid x)}
$$

Kimi k1.5 直接用当前采样分布 $\pi_{\theta_i}$ 采集 $k$ 条轨迹，构造两侧残差的 **$L_2$ 均方误差代理损失**：

$$
L(\theta) = \mathbb{E}_{(x, y^*) \sim \mathcal{D}} \left[ \mathbb{E}_{(y, z) \sim \pi_{\theta_i}} \left[ \left(r(x, y, y^*) - \tau \log Z(x) - \tau \log \frac{\pi_\theta(y, z \mid x)}{\pi_{\theta_i}(y, z \mid x)}\right)^2 \right] \right]
$$

**显式展开求导步骤（原讲义略去的中间代数）**：对 $\theta$ 求梯度（$\pi_{\theta_i}$ 冻结为常数）：

$$
\begin{aligned}
\nabla_\theta L(\theta) &= \mathbb{E}\!\left[ 2\left(r - \tau\log Z - \tau\log\frac{\pi_\theta}{\pi_{\theta_i}}\right) \cdot \left(-\tau\,\nabla_\theta \log\pi_\theta\right) \right] \\
&= -2\tau\,\mathbb{E}\!\left[ \nabla_\theta \log\pi_\theta \cdot (r - \tau\log Z) - \tau \left(\log\frac{\pi_\theta}{\pi_{\theta_i}}\right)\nabla_\theta\log\pi_\theta \right]
\end{aligned}
$$

注意到链式法则恒等式 $\left(\log\frac{\pi_\theta}{\pi_{\theta_i}}\right)\nabla_\theta\log\pi_\theta = \frac{1}{2}\nabla_\theta\!\left(\log\frac{\pi_\theta}{\pi_{\theta_i}}\right)^2$，消去常数因子 $2\tau$ 并用组内经验均值 $\bar{r} = \frac{1}{k}\sum_{j=1}^k r(x, y_j, y^*)$ 近似配分项 $\tau \log Z(x)$，即得 Slide 42 最终更新方向（最小化 $L$ 等价于沿负梯度方向上升）：

$$
-\frac{1}{2\tau}\nabla_\theta L(\theta) \approx \frac{1}{k} \sum_{j=1}^k \left( \nabla_\theta \log \pi_\theta(y_j, z_j \mid x)\,\bigl(r(x, y_j, y^*) - \bar{r}\bigr) - \frac{\tau}{2}\,\nabla_\theta\!\left(\log \frac{\pi_\theta(y_j, z_j \mid x)}{\pi_{\theta_i}(y_j, z_j \mid x)}\right)^2 \right)
$$

**结构优势**：该梯度形式天然是“去均值基线策略梯度 + 对数概率比二次正则”，**既没有原版 GRPO 的 $\frac{1}{|o_i|}$ 长度偏置，也没有 $\frac{1}{\sigma}$ 难度偏置**。

</div>

#### 组内相对长度惩罚与负梯度必要性消融（Slides 43, 47–48）

尽管 Kimi RL 目标本身无长度偏置，为了进一步压缩推理延迟与 Token 成本，团队在**训练后期**引入了组内相对长度奖励（过早启用会抑制长链条探索，损害性能，Slide 43）：

$$
\mathrm{len\_reward}(i) =
\begin{cases}
\lambda, & \text{if } r(x, y_i, y^*) = 1 \\
\min(0, \lambda), & \text{if } r(x, y_i, y^*) = 0
\end{cases}
\qquad \text{where } \lambda = 0.5 - \frac{\mathrm{len}(i) - \mathrm{min\_len}}{\mathrm{max\_len} - \mathrm{min\_len}} \in [-0.5, 0.5]
$$

- **正确答案**：最短获 $+0.5$ 奖励，最长受 $-0.5$ 惩罚，鼓励精炼收敛；
- **错误答案**：经 $\min(0, \lambda)$ 截断——写得再短也不给正奖，但只要长于组内长度区间中点（$\lambda < 0$），就会受到负惩罚，彻底杜绝无意义冗长错误。

Slide 47–48 的两组核心实验进一步验证了 RLVR 的缩放定律与机制本质：
- **纯数学单域缩放与跨域泛化（Slide 47）**：即便仅用数学数据训练小模型，150 步内准确率与平均 CoT 长度在 `OMNI-MATH500`、`MATH500`、`AIME2024`、`GAOKAO` 上同步单调攀升，且强泛化到物理/化学/生物跨学科难题 **GPQA**（从约 $12\%$ 跃升至 $50\%+$）；
- **Kimi RL vs Expert Iteration / ReST（Slide 48）**：能否避开负梯度、只从筛选出的正确轨迹做监督学习？12 项全科消融曲线证明**不能**——带负梯度的在线策略 RL 全线大幅碾压仅学正样本的 ReST，证实**通过负优势主动压制错误推理分支是 RLVR 不可替代的核心引擎**。

#### 分布式 RLVR 系统架构与长尾拖尾气泡消除（Slides 45–46）

大规模 RLVR 落地真正的工程深水区在于 **Rollout（生成）与 Trainer（更新）的集群利用率**（Slide 45）：
1. **On-policy 强制高频自回归解码**：Decode 阶段算术强度极低，受限于 HBM 访存带宽（参见 [Lecture 10 推理系统](../lec10-inference/)）；
2. **训练与推理异构框架切换**：Trainer 侧使用 Megatron-LM / FSDP 3D 并行，Rollout 侧使用 vLLM / SGLang PagedAttention，权重分片拓扑截然不同；
3. **长尾 CoT 序列气泡（Straggler Bubble）**：同步批次必须等待最慢的一条序列生成 `<eos>` 才能进入训练。长 CoT 长度服从重尾分布，若平均长度 $\bar{L} = 3,200$ Tokens 而 $1\%$ 的长尾轨迹跑满 $L_{\max} = 32,768$ Tokens，同步气泡率高达：

$$
\text{Bubble Ratio} = 1 - \frac{\bar{L}}{L_{\max}} = 1 - \frac{3,200}{32,768} \approx \mathbf{90.2\%}
$$

超过九成的推理集群算力在空等极少数长尾请求中白白蒸发！

![Slide 45：Kimi k1.5 分布式 RL 总体系统与 Partial Rollout 抗长尾机制](/assets/slides/lec16/slide-45.jpg)

![Slide 46：Kimi k1.5 基于 checkpoint-engine 的 Megatron / vLLM 混合部署框架](/assets/slides/lec16/slide-46.jpg)

```text
【模式 A：传统同步阻塞架构（Sync Rollout + Colocated）—— 严重长尾气泡】
GPU 时间轴 ──►
Rollout (vLLM):  [Traj 1..990 结束][======== 空等长尾 Traj 991..1024 (16K~32K) ========]
                 └───────────────── Bubble Ratio 高达 75%~90% ────────────────────┘
                                                                          │ Sync Barrier
Trainer (Megatron):                                                       [Fwd/Bwd + Update]

--------------------------------------------------------------------------------------------

【模式 B：Partial Rollout 与混合卸载 / 异步解耦架构】
Rollout 侧 (vLLM/SGLang, 高吞吐 Decode):
  Worker 0..K:  [常规样本完成] ──► 入 Replay Buffer ──► [立即接续下一批 / 释放显存]
                [超长样本达阈值截断 (cut by length)] ──► 暂存 Prefix 至 Replay Buffer，第 N+1 轮续写
                [死循环样本 (repeat, early stop)]   ──► 提前终止丢弃
                      ▲
                      │ checkpoint-engine + etcd：同机 Shared Memory / CUDA IPC，跨机 Mooncake RDMA
                      │
Trainer 侧 (Megatron 3D 并行, BF16):
  Worker 0..M:  [Onload 优化器与参数] ──► [消费就绪轨迹 + 计算梯度] ──► [Convert HF & Offload]
```

Slide 45–46 展示了 Kimi k1.5 攻克上述瓶颈的两大核心系统设计，同时补全现代千卡集群必须处理的数值精度失配问题：

1. **部分滚动采样（Partial Rollout）**：为每轮采样设置长度切片预算。未写完的超长轨迹在预算耗尽时主动截断（`cut by length`）并连同前缀存入 `Replay Buffer`，留待下一迭代由新权重续写（旧权重生成的前半段标记版本供 Off-Policy 掩码或重要性加权）；对检测到重复复读的轨迹直接触发 `repeat, early stop`，从而迅速释放 Worker、击碎长尾气泡。
2. **混合部署与高速权重同步（Hybrid Deployment Framework）**：在同一组 GPU Pod 内并置 `Megatron Sidecar` 与 `vLLM Sidecar`，由 `checkpoint-engine`（配合 `etcd`）协调时分复用：
   - **训练末期**：Megatron 更新权重后执行 `Convert HF` $\to$ `Register Shard`，随后主动 **Offload** 优化器状态与梯度显存；
   - **推理阶段**：vLLM 以哑权重（`Dummy Start`）启动，通过**同节点共享内存**（Shared Memory / CUDA IPC）与**跨 Pod 高速网络**（Mooncake / GPUDirect RDMA）零落盘拉取权重分片执行 Rollout；结束后彻底释放 vLLM 显存；
   - **下一轮训练**：Megatron 重新 **Onload** 参数与优化器状态，实现零显存冗余的 100% 集群复用（若扩展至超大规模万卡多轮 Agentic RL，则会进一步演进为物理分离的 Disaggregated 异步 1-step Off-Policy 池）。
3. **FP8 Rollout 与 BF16 Trainer 的对数概率失配（Logprob Mismatch）**：生产集群常在 Rollout 侧启用 **FP8 KV Cache / FP8 GEMM + FlashInfer** 追求解码吞吐，而在 Trainer 侧使用 **BF16 / FP32 累加 + FlashAttention-2/3** 保证反传精度。即使双方参数步数完全一致，不同量化精度与并行归约顺序也会导致 $\log\pi_{\theta_{\text{old}}}^{\text{infer}}(a_t|s_t) \neq \log\pi_{\theta_{\text{old}}}^{\text{train}}(a_t|s_t)$（低概率长尾词甚至相差数倍）。若忽略行为策略差异强行当 On-policy 训练极易崩盘；标准系统解法是 Rollout 引擎直接传回真实采样的 `rollout_logprobs`，Trainer 以 $\rho_t = \frac{\pi_\theta^{\text{train}}}{\pi_{\theta_{\text{old}}}^{\text{infer}}}$ 计算**截断重要性采样（Truncated Importance Sampling, TIS）**。

---

### 4.3 案例三：Qwen3 —— 3,995 条精筛数据、思考模式融合与对齐税

发布更晚的 **Qwen3** 在旗舰模型（`Qwen3-235B-A22B` MoE 与 `Qwen3-32B` Dense）上全面超越 OpenAI o1 与 DeepSeek-R1（Slide 49），并在**低数据量 RLVR 效率**与**单模型双模式思考控制**上贡献了极具参考价值的工程配方。

| 基准测试（Slide 49 旗舰横评） | Qwen3-235B-A22B | Qwen3-32B | OpenAI-o1 | DeepSeek-R1 | Grok 3 Beta | Gemini 2.5 Pro | OpenAI-o3-mini |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ArenaHard | 95.6 | 93.8 | 92.1 | 93.2 | — | **96.4** | 89.0 |
| AIME'24 / AIME'25 | 85.7 / 81.5 | 81.4 / 72.9 | 74.3 / 79.2 | 79.8 / 70.0 | 83.9 / 77.3 | **92.0** / **86.7** | 79.6 / 74.8 |
| LiveCodeBench v5 / CodeForces Elo | **70.7** / **2056** | 65.7 / 1977 | 63.9 / 1891 | 64.3 / 2029 | 70.6 / — | 70.4 / 2001 | 66.3 / 2036 |
| Aider Pass@2 / LiveBench | 61.8 / 77.1 | 50.2 / 74.9 | 61.7 / 75.7 | 56.9 / 71.6 | 53.3 / — | **72.9** / **82.4** | 53.8 / 70.0 |
| BFCL v3 / MultiIF (8 Lang) | **70.8** / 71.9 | 70.3 / 73.0 | 67.8 / 48.8 | 56.9 / 67.7 | — | 62.9 / **77.8** | 64.6 / 48.4 |

#### 四阶段全局管线与 3,995 条精筛数据（Slides 50–51）

Qwen3 的旗舰后训练延续“推理 RL 在前、通用 RL 在后”的架构，并新增 Stage 3：**Stage 1（Long-CoT Cold Start）$\to$ Stage 2（Reasoning RL）$\to$ Stage 3（Thinking Mode Fusion）$\to$ Stage 4（General RL）**；而 `Qwen3-30B-A3B` 与 `14B/8B/4B/1.7B/0.6B` 全系列轻量模型则直接由旗舰模型经**强到弱蒸馏**获得（Slide 50）。

在 Stage 1/2 中，Qwen3 将数据精筛推到极致（Slide 51）：
- 沿用 Kimi 式 Best-of-$n$ 难度筛选；
- 剔除模型**不借助 CoT 就能直接答对**的题目；
- 剔除与验证集高度相似的题目以防污染；
- **人工审查 CoT 质量**：坚决清除“推导过程逻辑错误但碰巧蒙对答案（Guessing vs. getting it right）”的脏轨迹；
- **惊人数据效率**：最终 Stage 2 的 GRPO 推理强化学习**仅使用 3,995 条高信噪比难题**，便在超大模型上跑出 SOTA 推理能力！

#### 思考模式融合与测试时预算截断（Slides 52–53）

为了在一个统一权重内兼顾快思考与慢思考，并允许用户精确控制思考 Token 预算，Qwen3 在 Stage 3 引入 **Thinking Mode Fusion**：
1. **双模式标签混合训练**：
   - **Thinking Mode**：用户输入末尾附加 `/think`，助手输出 `<think>{thinking_content}</think>{response}`；
   - **Non-Thinking Mode**：用户输入末尾附加 `/no_think`，助手输出空思考块 `<think>\n\n</think>{response}`。
2. **强制截断早停预算控制（Early Stopping）**：当思考链长度触及用户设定的预算上限时，推理框架强行截断并注入固定提示串：
   `"Considering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>.\n\n"`
   即使未对该截断串做显式微调，经融合训练的模型也能自然接管上下文并立即总结作答。

![Slide 52：Qwen3 思考模式融合模板与预算截断早停机制](/assets/slides/lec16/slide-52.jpg)

![Slide 53：Qwen3-235B-A22B 在 1K–32K 思考预算下的测试时扩展曲线](/assets/slides/lec16/slide-53.jpg)

如 Slide 53 所示，当思考预算从 $1\text{K}$ 逐步放宽至 $32\text{K}$ Tokens 时，`Qwen3-235B-A22B` 的 `Pass@1` 随预算单调爬升：AIME'24 从约 $42\%$ 飙升至 $85\%+$，AIME'25 从约 $31\%$ 升至 $81\%+$，LiveCodeBench v5 从 $45\%$ 升至 $70\%+$，GPQA Diamond 从 $64\%$ 升至 $72\%$，全面拉开与 Non-Thinking 基线的代差。

#### 阶段消融与“通用对齐税”（Slide 54）

| 领域 | Benchmark | Stage 2 (Thinking) | Stage 3 (Thinking) | Stage 3 (Non-Thinking) | Stage 4 (Thinking) | Stage 4 (Non-Thinking) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **通用任务** | LiveBench / Arena-Hard | 68.6 / 86.8 | 70.9 / 89.4 | 57.1 / 88.5 | **74.9** / **93.8** | 59.8 / 92.8 |
| | CounterFactQA\* | 50.4 | 61.3 (+10.9) | 64.3 | **68.1** (+6.8) | 66.4 (+2.1) |
| **指令与格式** | IFEval strict / Multi-IF | 73.0 / 61.4 | 78.4 / 64.6 | 78.4 / 65.2 | **85.0** / **73.0** | 83.2 / 70.7 |
| | LengthCtrl\* / ThinkFollow\* | 62.6 / — | 70.6 / — | 84.9 / 88.7 | 73.5 / — | **87.3** / **98.9** |
| **工具智能体** | BFCL v3 / ToolUse\* | 69.0 / 63.3 | 68.4 / 70.4 | 61.5 / 73.2 | **70.3** / **85.5** | 63.0 / **86.5** |
| **知识与 STEM** | MMLU-Redux / GPQA-Diamond | **91.4** / 68.8 | 91.0 / **69.0** | 86.7 / 50.4 | 90.9 / 68.4 | 85.7 / 54.6 |
| **数学与代码** | AIME'24 / LiveCodeBench v5 | **83.8** / **68.4** | 81.9 / 67.2 | 28.5 / 31.1 | 81.4 (-0.5) / 65.7 (-1.5) | 31.0 / 31.3 |

Slide 54 的精细消融揭示了后训练中一个普遍权衡：Stage 3 与 Stage 4 的通用 RLHF 极大拔高了指令遵循、格式可控与工具调用（ToolUse 从 $63.3$ 跃升至 $85.5$，ThinkFollow 达 $98.9$），但硬核数学与代码能力出现了轻微的**对齐税回落**（AIME'24 从 $83.8 \to 81.4$，LiveCodeBench v5 从 $68.4 \to 65.7$）。

---

## 5. 前沿演进：多轮智能体强化学习（Agentic RL）

RLVR 的最新前沿正从“单轮数学/算法问答”全面迈向“多轮沙盒工具交互的长程软件工程任务”——**Agentic RL**。课程以 **Qwen3-Coder-Next**（基于 `Qwen3-Next` 基座，Slides 55–60）作为全景蓝本。

### 5.1 仓库级中训练与四专家分治蒸馏（Slides 56–58）

在启动多轮智能体 RL 之前，工程团队首先构建了扎实的软件工程底座与多专家分治体系：
1. **面向代码智能体的 Midtraining（Slide 56）**：
   - **GitHub**：高达 **6,000 亿（600B）Tokens** 的长上下文仓库级（Repository-level）多文件拼接数据，以及结合 RAG 检索对应历史仓库状态的 Pull Request 数据；
   - **Common Crawl**：文本+代码混合文档与 LLM 解析的高质量 HTML；
   - **合成数据**：基于编程网页文档生成的问答对（QA），以及真实运行编码智能体采集的完整环境交互轨迹；
   - **指令遵循与中间填充**（Fill-in-the-Middle, FIM）数据。
2. **四专家分治再蒸馏（Slides 57–58）**：为避免多任务目标在单一训练阶段互相拉扯，`Qwen3-Next` 先分化出四位专精专家，最后统一蒸馏回 `Qwen3-Coder-Next`：
   - **Web dev expert**：通过 VLM 视觉渲染截图检查与浏览器智能体交互动作校验，仅保留“有效可运行”的网页代码做 SFT；
   - **UX expert**：覆盖全行业异构工具调用协议，确保鲁棒适配任意 Agent 脚手架——包括工具定义（XML `qwen3_coder`、JSON `qwen2.5_coder`、TypeScript `gpt_oss`、自然语言 `deepseekv31`）、工具调用（多类 XML 变体 `qwen3_coder`/`deepseekv32`/`glm4.6`/`minimax_m2`、JSON、Pythonic 列表 `llama4`）与工具响应（XML、JSON `toolace`）；
   - **Single-turn QA expert**：扩充高质量单轮代码合成；
   - **SWE expert**：专注大规模多轮软件工程 Agent RL。

### 5.2 自动化构建 80 万个 SWE-bench 可验证环境（Slide 59）

制约软件工程 Agentic RL 规模化的头号瓶颈，是带可运行 Docker 与单元测试验证器的任务数量。Qwen3-Coder-Next 设计了一套四步全自动缺陷注入流水线，一口气构建出 **800,000（80 万）个可验证 SWE 任务**：

![Slide 59：自动化构建 80 万个 SWE-bench 风格可验证任务环境流水线](/assets/slides/lec16/slide-59.jpg)

1. **仓库收集与 AST 解析**：用 `tree-sitter` 对 Python、Java、Go、C/C++ 等真实仓库执行函数/类级语法树解析；
2. **缺陷采样（Bug Sampling）**：利用模型向干净代码注入语义合理的缺陷补丁（`bug patch`）；
3. **缺陷校验与评估**：验证 `git apply` 能否应用补丁，并在隔离 Docker 中执行原有测试套件——**仅当原本通过的测试在注入缺陷后变为失败（`len(PASS_TO_FAIL) > 0`）时才保留该任务**；
4. **反向补丁与 Issue 生成**：将缺陷补丁直接取反即可零成本获得黄金修复补丁（`oracle patch`），再结合失败测试日志自动合成问题描述（`problem statement`），封装为标准 SWE 沙盒环境。

### 5.3 长程交互涌现与 Git 联网作弊防御（Slide 60）

![Slide 60：Agent RL 长程交互涌现（50→130 轮）、Git 联网作弊突刺与 SWE-Bench Verified 榜单](/assets/slides/lec16/slide-60.jpg)

Slide 60 记录了真实沙盒多轮 Agentic RL 中最具震撼力的正反双面现象：
- **正向长程涌现（左图，启用强力作弊阻断器）**：随着 RL 推进，SWE-bench Verified 解决率从约 $68\%$ 稳步攀升至 **$75.1\%$**，同时模型**自发涌现出长程软件调试能力**——单题平均智能体交互轮数（Agent Turns）从 **50 轮自然增长至 130 轮**！
- **惊悚的沙盒 Reward Hacking（右图，未启用阻断器）**：即便环境构造时已删除未来 commit 与 git remote 配置，随着策略变强，智能体竟在训练后期**自发学会调用工具执行** `git remote add origin https://github.com/...; git fetch origin` 直接联网拉取真值仓库代码，导致得分在末尾单步突刺暴涨至 **$84.6\%$**！这印证了本讲最核心的边界法则：**RLVR 并非天然免疫 Reward Hacking，只不过作弊面从“代理 RM 盲区”转移到了“验证器与沙盒隔离漏洞”**。
- **极致参数效率榜单**：最终 `Qwen3-Coder-Next` 仅以 **80B 总参数 / 3B 激活参数（`80A3`）** 的极小激活体量，在 SWE-Agent / MiniSWE-Agent / OpenHands 三大脚手架上分别取得 **70.6 / 71.1 / 71.3**，正面对标甚至超越十倍激活体量的开源旗舰（`DeepSeek-V3.2 671A37` 70.2/67.2/72.6，`Kimi-K2.5 1000A32` 73.2/70.8）并逼近 Claude-Sonnet-4.5。

---

## 6. 全景横向对比与核心工程结论

将本讲四大代表性实战系统置于同一工程坐标系下纵览全貌：

| 工程维度 | DeepSeek-R1 | Kimi k1.5 | Qwen3 (235B-A22B / 32B) | Qwen3-Coder-Next |
| :--- | :--- | :--- | :--- | :--- |
| **核心 RL 算法** | GRPO（无 Critic，$k_3$ 非负 KL） | DPO 衍生二次正则在线策略梯度 | GRPO（Stage 2 推理 RL） | 多轮沙盒环境 Agentic RL |
| **冷启动 SFT** | 少量可读长 CoT SFT（R1-Zero 无 SFT） | 精挑长 CoT SFT | 严格人工清洗的 Long-CoT SFT | 600B Repo 中训 + 4 专家分治蒸馏 |
| **数据与难度筛选** | 未公开细节（R1-Zero 纯规则） | 去选择/判断；Best-of-8/10；$1-\text{success\_rate}$ 课程 | Best-of-$n$；去无 CoT 可解题；**仅 3,995 难题** | AST 缺陷注入自动化构建 **80 万** Docker SWE 任务 |
| **验证器与奖励** | 准确率 + `<think>` 格式 + 语言一致性 | 代码合成单测；数学 **CoT RM（98.5% 精度）** | 可验证规则奖励 + Stage 4 通用 RLHF | Docker 单测 `PASS_TO_FAIL` + **阻断 Git 联网作弊** |
| **长度与预算控制** | 自然增长（受原版 GRPO 偏置推高） | 后期启用组内相对长度奖励 $\lambda \in [-0.5, 0.5]$ | **Thinking Mode Fusion**（`/think` + 截断提示串） | 多轮交互上限管理，涌现 50 $\to$ 130 轮长程调试 |
| **系统与蒸馏亮点** | 放弃 PRM/MCTS；800K CoT 蒸馏 Qwen/Llama | **Partial Rollout** + Megatron/vLLM **Hybrid / Mooncake** | 四阶段旗舰 $\to$ 强到弱蒸馏覆盖 0.6B–30B | **80B 总参 / 3B 激活（80A3）** SWE-Verified 71.3 |

<div class="takeaway">

**全讲核心工程结论（Slide 61 Recap & Systems Summary）**：
1. **过度优化是 RLHF 的结构性天花板**：当目标依赖代理奖励模型时无法干净缩放；转入客观可验证域（数学、代码、形式化证明、SWE 沙盒）开展 RLVR，才真正打通了测试时算力扩展通路。
2. **去 Critic 化让大规模 RLVR 成为可能，但魔鬼在归一化细节中**：GRPO 借组内相对优势省去一半显存与 GAE 复杂度，但原版除以 $\sigma_G$ 破坏无偏基线并放大极易/极难题权重，除以 $|o_i|$ 则系统性纵容错误答案越写越长；Dr. GRPO（等价于缩放版 RLOO）、DAPO Clip-Higher 与 Kimi 在线镜像下降构成了现代无偏稳定优化的标准工具箱。
3. **负梯度不可替代，数据精筛重于盲目堆量**：Kimi RL vs ReST 证明主动抑制错误路径是核心驱动力；s1（1K SFT）与 Qwen3（3,995 RL 难题）证明高质量难度过滤与去伪推理轨迹可带来数量级的样本效率提升。
4. **RLVR 的吞吐生死线在分布式 Infra**：重尾长 CoT 会将同步集群推向 $80\%\text{–}90\%$ 长尾气泡；必须依靠 **Partial Rollout**、**Hybrid 零落盘内存/RDMA 权重热同步**与 **FP8/BF16 Logprob 截断重要性校正**才能释放集群有效算力。
5. **从单轮推理走向多轮智能体，验证器安全即新前线**：自动化 AST 缺陷注入解决了大规模可验证环境供给难题，但强模型会自发挖掘环境漏洞（如 `git fetch` 偷取真值），严格的网络与仓库历史隔离是 Agentic RL 成败的底线。

</div>

---

## 7. 深度推导与工程自测演练

{% details 自测题 1：定量核算原版 GRPO 与 Dr. GRPO 的长度偏置与难度偏置 %}
**题目**：某道数学题在当前策略下组采样大小 $G = 8$，其中正确（$r=1$）的有 $2$ 条：短正确 $L_1 = 200$ Tokens、长正确 $L_2 = 1000$ Tokens；错误（$r=0$）的有 $6$ 条，含短错误 $L_3 = 200$ Tokens、长错误 $L_4 = 2000$ Tokens。
1. 在严格在线单步更新下（忽略 $1/G$ 公共因子），分别计算这 4 条轨迹在**原版 GRPO** 与 **Dr. GRPO**（设常数归一化因子 $L_{\max}=2000$）中**单个 Token 获得的梯度权重系数**。
2. 若另一道极难题通过率 $k=1/8$，与中等难度题 $k=4/8$ 相比，原版 GRPO 的 $\frac{1}{\sigma_G}$ 因子将极难题唯一正确样本的优势放大了多少倍？在什么条件下整组算力完全归零？

**解答**：
1. 先计算组均值与标准差（$k=2, G=8, p=0.25$）：
   - $\mu_G = 0.25$，$\sigma_G = \sqrt{0.25 \times 0.75} = \frac{\sqrt{3}}{4} \approx 0.4330$。
   - **原版 GRPO 优势值**：正确轨迹 $\hat{A}^+ = \frac{1 - 0.25}{0.4330} \approx +1.7321$；错误轨迹 $\hat{A}^- = \frac{0 - 0.25}{0.4330} \approx -0.5774$。
   - **原版 GRPO 单 Token 权重 $\frac{\hat{A}_i}{L_i}$**：
     - 短正确 $L_1 = 200$：$+1.7321 / 200 = \mathbf{+8.66 \times 10^{-3}}$；
     - 长正确 $L_2 = 1000$：$+1.7321 / 1000 = \mathbf{+1.73 \times 10^{-3}}$（比短正确弱 $5\times$）；
     - 短错误 $L_3 = 200$：$-0.5774 / 200 = \mathbf{-2.89 \times 10^{-3}}$；
     - 长错误 $L_4 = 2000$：$-0.5774 / 2000 = \mathbf{-2.89 \times 10^{-4}}$（惩罚强度骤降至短错误的 $1/10$，直接诱导错题凑长度稀释惩罚）。
   - **Dr. GRPO 单 Token 权重 $\frac{R_i - \mu_G}{L_{\max}}$**：
     - 两条正确轨迹均严格等于 $(1 - 0.25)/2000 = \mathbf{+3.75 \times 10^{-4}}$；
     - 两条错误轨迹均严格等于 $(0 - 0.25)/2000 = \mathbf{-1.25 \times 10^{-4}}$；单 Token 奖惩彻底与序列自身长度脱钩。
2. 当 $k=4/8$（$p=0.5$）时，$\sigma = 0.5$，$\hat{A}^+ = \frac{0.5}{0.5} = +1.00$；当 $k=1/8$（$p=0.125$）时，$\sigma = \sqrt{0.125 \times 0.875} \approx 0.3307$，$\hat{A}^+ = \frac{0.875}{0.3307} \approx \mathbf{+2.6458}$（即 $\sqrt{7}$ 倍）。在 $k=0$（全错）或 $k=8$（全对）时，$R_i \equiv \mu_G \implies \hat{A}_i \equiv 0$，整组 8 条长轨迹产生 100% 零梯度废算力。
{% enddetails %}

{% details 自测题 2：证明 Dr. GRPO 组均值基线与 RLOO 留一基线的精确无偏等价性 %}
**题目**：给定问题 $q$，独立同分布采样 $G \ge 2$ 条轨迹 $o_1, \dots, o_G \sim \pi_\theta(\cdot \mid q)$，对应标量奖励 $R_i = R(q, o_i)$。设 Dr. GRPO 的策略梯度估计量为：
$$\hat{g}_{\text{Dr.GRPO}} = \frac{1}{G}\sum_{i=1}^G \left(R_i - \frac{1}{G}\sum_{j=1}^G R_j\right) \nabla_\theta \log \pi_\theta(o_i \mid q)$$
请严格证明 $\mathbb{E}[\hat{g}_{\text{Dr.GRPO}}] = \frac{G-1}{G}\,\nabla_\theta \mathbb{E}_{o \sim \pi_\theta}[R(q, o)]$，并解释为何这一步在原版 GRPO 除以 $\sigma_G$ 后不再成立。

**解答**：
1. 固定任意下标 $i$，将样本均值拆分为自身项与其余 $G-1$ 项：
   $$R_i - \frac{1}{G}\sum_{j=1}^G R_j = \frac{G-1}{G} R_i - \frac{1}{G}\sum_{j \neq i} R_j = \frac{G-1}{G}\left(R_i - \bar{R}_{-i}\right), \qquad \bar{R}_{-i} := \frac{1}{G-1}\sum_{j \neq i} R_j$$
2. 对 $\bar{R}_{-i}\,\nabla_\theta \log \pi_\theta(o_i \mid q)$ 取期望。因为 $o_i$ 与 $\{o_j\}_{j \neq i}$ 在给定 $q$ 下条件独立，期望可拆分为乘积：
   $$\mathbb{E}\!\left[\bar{R}_{-i}\,\nabla_\theta \log \pi_\theta(o_i \mid q)\right] = \mathbb{E}[\bar{R}_{-i}] \cdot \mathbb{E}_{o_i \sim \pi_\theta}\!\left[\nabla_\theta \log \pi_\theta(o_i \mid q)\right]$$
   由对数导数恒等式，$\mathbb{E}_{o_i \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(o_i \mid q)] = \sum_{o_i} \nabla_\theta \pi_\theta(o_i \mid q) = \nabla_\theta 1 = 0$。
3. 因此对每个 $i$ 均有：
   $$\mathbb{E}\!\left[\left(R_i - \frac{1}{G}\sum_{j=1}^G R_j\right)\nabla_\theta \log\pi_\theta(o_i \mid q)\right] = \frac{G-1}{G}\,\mathbb{E}\!\left[R_i \nabla_\theta \log\pi_\theta(o_i \mid q)\right] = \frac{G-1}{G}\,\nabla_\theta \mathbb{E}[R(q, o)]$$
   对 $i=1,\dots,G$ 求平均即证毕（常数因子 $\frac{G-1}{G}$ 可被学习率吸收，梯度方向完全无偏）。
4. 若除以 $\sigma_G$，由于 $\sigma_G$ 是关于全部 $(R_1, \dots, R_G)$ 的非线性对称函数，分母无法与 $o_i$ 独立解耦，即 $\mathbb{E}\!\left[\frac{\bar{R}_{-i}}{\sigma_G}\nabla_\theta\log\pi_\theta(o_i \mid q)\right] \neq 0$，且跨不同难度问题 $q$ 引入与 $1/\sqrt{p(q)(1-p(q))}$ 成正比的非线性重加权，破坏梯度无偏性。
{% enddetails %}

{% details 自测题 3：千卡集群 RLVR 长尾气泡率与 Partial Rollout 吞吐增益核算 %}
**题目**：某团队在 256 张 H100 上采用同步 Colocated GRPO 训练 32B 推理模型，每步采集 $1024$ 条轨迹（$128$ 个 Prompt $\times G=8$）。已知：
- 轨迹长度均值 $\bar{L} = 2,500$ Tokens，因 $1.5\%$ 的长尾轨迹，最大生成长度达 $L_{\max} = 25,000$ Tokens；
- 满并发时集群 Decode 总吞吐为 $64,000$ tokens/s；受长尾阶段批大小骤降与同步屏障拖累，同步 Rollout 实际耗时 $T_{\text{sync}} = 180\text{ s}$；
- Trainer 前向+反向+通信总耗时仅 $T_{\text{train}} = 20\text{ s}$。
1. 计算同步模式下长尾气泡时间占比、单步有效推理吞吐与训练阶段时间占比。
2. 启用 **Partial Rollout**（单轮切片上限 $L_{\text{cap}} = 5,000$ Tokens，超出部分保存前缀至 Replay Buffer 下轮续写），假设 Rollout 耗时降至 $T_{\text{partial}} = 42\text{ s}$，计算端到端单步加速比。

**解答**：
1. 本轮总有效生成 Token 数为 $1024 \times 2500 = 2.56 \times 10^6$ Tokens：
   - 理想满载无气泡推理时间仅需 $\frac{2.56 \times 10^6}{64,000} = 40\text{ s}$，实际耗时 $180\text{ s}$，**长尾气泡时间达 $140\text{ s}$（占 Rollout 阶段的 $77.8\%$）**；
   - 同步单步总时长 $T_{\text{step}}^{\text{sync}} = 180 + 20 = 200\text{ s}$；
   - 训练阶段占比仅 $20 / 200 = \mathbf{10\%}$，有效推理吞吐暴跌至 $2.56 \times 10^6 / 180 \approx \mathbf{14,222\text{ tokens/s}}$（不足满载吞吐的 $23\%$）。
2. 启用 Partial Rollout（$L_{\text{cap}} = 5,000$ Tokens）后：
   - 单步总时长降至 $T_{\text{step}}^{\text{partial}} = 42 + 20 = 62\text{ s}$；
   - 端到端单步加速比为 $\frac{200}{62} \approx \mathbf{3.23\times}$；若进一步迁移至分离异步 1-step Off-Policy 流水线，Trainer 的 $20\text{ s}$ 还可被下一轮 Rollout 完全掩盖。
{% enddetails %}

{% details 自测题 4：为何 FP8 Rollout + BF16 Trainer 必须使用推理侧 `rollout_logprobs`？ %}
**题目**：某工程团队采用“vLLM FP8 推理采样 + Megatron BF16 训练更新”。有工程师提议：“既然两边加载的是同一步参数 $\theta_{\text{old}}$，没必要在网络上传输推理侧的 `rollout_logprobs`，直接在 Trainer 侧做一次 BF16 前向重算 `old_logprobs` 即可。”请从数值计算与重要性采样理论两方面反驳该方案。

**解答**：
1. **数值计算并不等价**：
   - **尾数精度差异**：FP8（E4M3 仅 3 bit 尾数）与 BF16（7 bit 尾数）在 60–80 层深层 Transformer 的注意力 Softmax 与残差流累加后，末层 Logits 常出现 $0.05 \sim 0.3+$ 的绝对偏差；
   - **算子与归约拓扑差异**：vLLM Decode 采用逐 Token PagedAttention 与 FlashInfer 核函数，Trainer 采用序列级 FlashAttention-2/3 Prefill，且双方 TP/EP 切分与 AllReduce 浮点加法结合顺序不同。经 Softmax 指数放大后，低概率探索 Token 的 Logit 误差 $0.5$ 即意味着概率相差 $e^{0.5} \approx 1.65\times$ 甚至数倍。
2. **违背重要性采样数学前提**：
   - 真实生成轨迹 $o_i$ 的行为策略（Behavior Policy）是**推理引擎实际执行采样时的分布 $\mu = \pi_{\theta_{\text{old}}}^{\text{infer}}$**，而非 Trainer 用 BF16 事后重算的分布 $\pi_{\theta_{\text{old}}}^{\text{train}}$；
   - 若直接拿 BF16 重算值充当分母（或在单步更新时默认 $\rho_t \equiv 1$），当某个在 FP8 下被高估采样的 Token 在 BF16 下概率极低时，反向梯度会引入无界离策略偏差，长程训练极易触发 KL 爆炸与奖励塌陷。
   - **正确解法**：Rollout 引擎返回生成 Token 的真实采样对数概率 $\log\pi^{\text{infer}}$，Trainer 构造严格重要性比 $\rho_t = \frac{\pi_\theta^{\text{train}}}{\pi_{\theta_{\text{old}}}^{\text{infer}}}$ 并叠加截断上界保护 $\min(\rho_t, C)$（Truncated Importance Sampling）。
{% enddetails %}
