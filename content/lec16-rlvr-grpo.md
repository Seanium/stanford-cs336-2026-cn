本讲为 Stanford CS336 后训练专题第二讲，聚焦**基于可验证奖励的强化学习**（RLVR, Reinforcement Learning from Verifiable Rewards）。内容覆盖从 PPO 生产级源码剖析到 GRPO 与 Dr. GRPO 的算法演进，并深入拆解 DeepSeek-R1、Kimi k1.5、Qwen3 以及智能体强化学习模型 Qwen3-Coder-Next 的核心工程配方。

---

## 第一部分：从 RLHF 到 RLVR 与 PPO 工程实践（Slides 01–17）

### Slide 01 · 课程标题：Post-training 2 — RLVR

![Slide 01：Lecture 16 标题页](/assets/slides/lec16/slide-01.jpg)

- **课程编号**：CS336 · Lecture 16
- **主题**：后训练 2 —— 基于可验证奖励的强化学习（Post-training 2: Reinforcement Learning from Verifiable Rewards）

---

### Slide 02 · 课程进度：从 GPT-3.5 迈向 o1 / R1

![Slide 02：从 GPT-3.5 到 o1 与 R1 的演进](/assets/slides/lec16/slide-02.jpg)

- **课程迄今进展**（The class thus far）：预训练（Pre-training）加 RLHF 可以带你达到约 GPT-3.5 的水平；**今天我们将一路推进到 o1 / R1**。
- **左侧配图（GPT-3.5 / ChatGPT 时代）**：
  - BuzzFeed 新闻截图：*“OMG! What Will Happen When A.I. Makes BuzzFeed Quizzes? The site announced plans to use tools from the creator of ChatGPT to create content. Former quiz writers aren't surprised.”*（当 AI 开始制作 BuzzFeed 测试题时会发生什么？该网站宣布计划采用 ChatGPT 开发商的工具生成内容）。
  - OpenAI 博客标题卡片：**ChatGPT: Optimizing Language Models for Dialogue**（面向对话优化语言模型）。
- **右侧配图（推理模型时代）**：
  - 散点图 **o1 AIME accuracy at test time**：横轴为对数尺度的测试时计算量 `test-time compute (log scale)`，纵轴为 `pass@1 accuracy`（0–100%）。随着推理阶段投入的测试时算力呈指数级增加，o1 在 AIME 数学竞赛上的 `pass@1` 准确率从约 20% 近似线性攀升至约 75%。
  - 右下角为 OpenAI **o1** 标志。

---

### Slide 03 · 核心目标：拓展强化学习的适用边界与威力

![Slide 03：RLHF 过度优化瓶颈与精确可验证 RL 领域](/assets/slides/lec16/slide-03.jpg)

- **核心目标**（The goal – expand the scope and power of RL）：扩展强化学习的适用范围与上限。
- **RLHF 的根本瓶颈**：在 RLHF 中，由于**过度优化**（Overoptimization），我们无法干净地持续扩大 RL 规模。
  - **左上图（代理奖励 vs 黄金奖励缩放曲线，Gao et al., 2022）**：横轴为 RL 微调策略相对初始策略的 KL 距离（0–100），纵轴为奖励模型分数（RM Score, 0.0–1.4）。不同颜色对应不同参数规模的代理奖励模型（3M、12M、25M、42M、85M、300M、680M、1.2B、3B）；虚线表示代理分数（Proxy），实线表示真实黄金分数（Gold）。随着 KL 距离增大，代理奖励单调走高，但真实黄金奖励在到达峰值后持续回落甚至崩塌。
  - **右上图（(a) Human preferences）**：横轴为在人类偏好 $p_{\text{human}}$ 上训练的代理奖励（Proxy reward, 0.5–1.7），纵轴为在真实人类偏好 $p_{\text{human}}$ 上的评估胜率（Eval win-rate, 0.40–0.57）。对比 Expert Iteration（蓝线）、Best-of-$n$（橙线）与 PPO（绿线）可见，当代理奖励被继续推高时，PPO 与 Best-of-$n$ 的真实胜率均出现先升后降的退化。
- **转向精确目标领域**：我们能否在 RL 真正擅长的领域开展工作——也就是**精确优化我们真正想要的目标**（optimize *exactly* what we want）？
  - 底部列举三类具备客观精确验证标准的典范领域：
    1. **AlphaGo**（围棋对弈胜负规则完全明确）；
    2. **生物分子/蛋白质-DNA 复合物结构预测与设计**（AlphaFold 3 示意，物理与生化约束客观可测）；
    3. **Lean 形式化定理证明**（由形式化证明内核严格检验对错，不存在代理奖励漏洞）。

---

### Slide 04 · 本讲内容大纲

![Slide 04：本讲核心算法与案例研究大纲](/assets/slides/lec16/slide-04.jpg)

本讲围绕两大主线展开：

1. **核心算法**（Core algorithms）：
   - **PPO $\to$ GRPO**：以论文 *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*（Shao et al., DeepSeek-AI / 清华大学 / 北京大学）为切入点；
   - **GRPO 变体**（GRPO variants）：以论文 *Understanding R1-Zero-Like Training: A Critical Perspective*（Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, Min Lin；Sea AI Lab / 新加坡国立大学 / 新加坡管理大学）分析原版 GRPO 偏差并提出修正方案。
2. **实战案例研究**（Case studies）：
   - **DeepSeek-R1**：*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*（DeepSeek-AI）；
   - **Kimi k1.5**：*Kimi k1.5: Scaling Reinforcement Learning with LLMs*（Technical Report of Kimi k1.5, Kimi Team）；
   - **Qwen3**：*Qwen3 Technical Report*（2025-05-14, Qwen Team）。

---

### Slide 05 · 理论回顾：PPO 的三次演进尝试

![Slide 05：从策略梯度、TRPO 到 PPO 的理论演进](/assets/slides/lec16/slide-05.jpg)

本页以高层视角简要回顾 PPO 中各项核心思想的演进路径：

- **尝试 1：策略梯度**（Policy gradients，方差过高）
  利用对数导数技巧（REINFORCE）写出期望奖励的梯度：

  $$
  \nabla_\theta \mathbb{E}_{p_\theta}[R(z)] = \mathbb{E}_{p_\theta}\!\left[R(z)\,\nabla_\theta \log p_\theta(z)\right]
  $$

- **尝试 2：TRPO**（信任域策略优化，在当前策略附近对问题线性化）
  在限制新旧策略平均 KL 散度不超过 $\delta$ 的约束下，最大化重要性采样加权优势：

  $$
  \begin{aligned}
  \underset{\theta}{\text{maximize}} \quad & \hat{\mathbb{E}}_t\!\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}\,\hat{A}_t\right] \\
  \text{subject to} \quad & \hat{\mathbb{E}}_t\!\left[\mathrm{KL}\!\left[\pi_{\theta_{\text{old}}}(\cdot \mid s_t),\,\pi_\theta(\cdot \mid s_t)\right]\right] \le \delta
  \end{aligned}
  $$

- **尝试 3：PPO**（近端策略优化，将概率比裁剪在 $1 \pm \epsilon$ 区间内）
  以简单的一阶裁剪代理目标代替复杂的二阶 KL 约束：

  $$
  L(s, a, \theta_k, \theta) = \min\!\left(\frac{\pi_\theta(a \mid s)}{\pi_{\theta_k}(a \mid s)} A^{\pi_{\theta_k}}(s, a),\; \operatorname{clip}\!\left(\frac{\pi_\theta(a \mid s)}{\pi_{\theta_k}(a \mid s)},\, 1-\epsilon,\, 1+\epsilon\right) A^{\pi_{\theta_k}}(s, a)\right)
  $$

---

### Slide 06 · PPO 在经典 RL 任务中的代表性应用

![Slide 06：PPO 在连续控制与 OpenAI Five 中的经典应用](/assets/slides/lec16/slide-06.jpg)

- **定位**：PPO 是用于在实际强化学习任务中优化奖励的经典策略梯度方法。
- **左图**：出自 2017 年 PPO 发布博客（From the PPO announcement blog, 2017）的 3D 物理仿真连续控制环境（绿茵场上的人形智能体运动控制）。
- **右图**：2019 年 **OpenAI Five** 线下赛事现场照片，展示基于大规模 PPO 训练的 Dota 2 智能体对战人类战队。

---

### Slide 07 · 概念层面的 PPO（PPO-Clip 完整伪代码）

![Slide 07：OpenAI Spinning Up 给出的 PPO-Clip 算法伪代码](/assets/slides/lec16/slide-07.jpg)

在概念层面上，这个目标函数几乎就是 PPO 的全部内容（引自 `https://spinningup.openai.com/en/latest/algorithms/ppo.html`）。

**Algorithm 1: PPO-Clip**

1. **输入**：初始策略参数 $\theta_0$，初始价值函数参数 $\phi_0$。
2. **循环** `for k = 0, 1, 2, ... do`：
   - 第 3 步：在环境中运行当前策略 $\pi_k = \pi(\theta_k)$，采集轨迹集合 $\mathcal{D}_k = \{\tau_i\}$；
   - 第 4 步：计算未来累计回报（rewards-to-go）$\hat{R}_t$；
   - 第 5 步：基于当前价值函数 $V_{\phi_k}$，使用任意优势估计方法计算优势估计 $\hat{A}_t$；
   - 第 6 步：通过最大化 PPO-Clip 目标更新策略（通常使用 Adam 随机梯度上升）：

     $$
     \theta_{k+1} = \arg\max_\theta \frac{1}{|\mathcal{D}_k| T} \sum_{\tau \in \mathcal{D}_k} \sum_{t=0}^T \min\!\left(\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_k}(a_t \mid s_t)} A^{\pi_{\theta_k}}(s_t, a_t),\; g\bigl(\epsilon, A^{\pi_{\theta_k}}(s_t, a_t)\bigr)\right)
     $$

   - 第 7 步：通过均方误差回归拟合价值函数（通常使用某种梯度下降算法）：

     $$
     \phi_{k+1} = \arg\min_\phi \frac{1}{|\mathcal{D}_k| T} \sum_{\tau \in \mathcal{D}_k} \sum_{t=0}^T \left(V_\phi(s_t) - \hat{R}_t\right)^2
     $$

3. **结束循环** `end for`。

---

### Slide 08 · 实践中的 PPO：实现细节决定成败

![Slide 08：PPO 实现细节与开源库复现差异警示](/assets/slides/lec16/slide-08.jpg)

- **讲义隐含引言**（被前置论文遮挡的顶部文字）：*“如果专门有这样一篇长博客文章，你就知道自己要吃苦头了……”*（暗指经典的 *The 37 Implementation Details of Proximal Policy Optimization* 等实现细节剖析长文）。
- **核心叠图内容**：
  - 前景论文：Logan Engstrom、Andrew Ilyas、Shibani Santurkar、Dimitris Tsipras、Firdaus Janoos、Larry Rudolph 与 Aleksander Mądry（MIT & Two Sigma）的 ***Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO***。摘要指出：PPO 相对 TRPO 的大部分收益实际上来自仅存在于代码实现中、通常被当作次要辅助技巧的“代码级优化（code-level optimizations）”，而非核心算法公式本身。
  - 背景表格：主流 RL 开源库复现 PPO 的基准对比（涵盖 Baselines `pposgd`/`ppo1`/`ppo2`、Stable-Baselines3、CleanRL、Tianshou、Ray/RLlib、SpinningUp、ChainerRL 在 Walker2d、HalfCheetah 等基准上的显著分数差异）。
- **核心结论**：**讨论 PPO 时，我们必须直接查看真实可运行的代码实现**（We need to look at a live implementation when talking about PPO）。

---

### Slide 09 · 语言模型场景下的 PPO 架构（理想化视图？）

![Slide 09：语言模型场景下的 PPO 系统架构图](/assets/slides/lec16/slide-09.jpg)

在语言模型设定下（图源：Zheng et al., 2023），整体框架与经典 RL 表述非常相似：**动作作用在逐个 Token 上，而巨大的稠密奖励仅在完整序列的末端给出**（Actions operate over tokens, big dense reward at the very end operating on full sequence）。

**架构数据流详解**：

1. **采样与拆分（左下）**：用户输入查询 $x$ 进入旧策略 **Policy LM** $\pi_{\theta_{\text{old}}}^{\text{RL}}$，自回归生成回答 $y = (y_1, y_2, \dots, y_T)$，同时记录动作概率 $\pi_{\theta_{\text{old}}}^{\text{RL}}(a_t \mid s_t)$。随后按时间步将 $(x, y)$ 拆分为状态-动作对 $(s_t, a_t)$，其中状态 $s_t = (x, y_1, \dots, y_{t-1})$，动作 $a_t = y_t$。
2. **逐 Token 奖励合成（中上）**：
   - **SFT Model** $\pi^{\text{SFT}}$ 计算参考概率 $\pi^{\text{SFT}}(a_t \mid s_t)$，与 $\pi_{\theta_{\text{old}}}^{\text{RL}}(a_t \mid s_t)$ 计算逐 Token 的 **KL 散度**惩罚；
   - **Reward Model** 对完整 $(x, y)$ 给出序列级奖励 $r(x, y)$；
   - 两者相加得到每个时间步的塑形奖励 $r(s_t, a_t)$。
3. **GAE 与经验回放缓冲区（中央）**：
   - **Value Model** $V_\phi(s_t)$ 输出状态价值估计，连同 $r(s_t, a_t)$ 送入 **GAE** 模块计算：
     - 优势函数（Advantage Function）：$\hat{A}(s_t, a_t) = \sum (\gamma\lambda)^l \delta_{t+l}$
     - TD 误差（TD Error）：$\delta_t = r(s_t, a_t) + \gamma V(s_{t+1}) - V(s_t)$
     - 回报（Return）：$\hat{R}_t = \hat{A}(s_t, a_t) + V(s_t)$
   - 将 $(s_t, a_t)$、$\pi_{\theta_{\text{old}}}^{\text{RL}}(a_t \mid s_t)$、$\hat{A}(s_t, a_t)$ 与 $\hat{R}_t$ 存入 **Experience Buffer**。
4. **策略与价值网络更新（右侧）**：
   - 待更新的 **Policy LM** $\pi_\theta^{\text{RL}}$ 重新计算概率比 $\frac{\pi_\theta^{\text{RL}}(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}^{\text{RL}}(a_t \mid s_t)}$，结合 $\hat{A}(s_t, a_t)$ 计算 **PPO-clip Loss**（图中还可混入预训练数据 $x'$ 计算辅助 **LM Loss**）；
   - **Value Model** $V_\phi(s_t)$ 通过最小化与 $\hat{R}_t$ 之间的 **MSE Loss** 进行回归更新。

---

### Slide 10 · 真实 PPO 代码范本：AlpacaFarm

![Slide 10：AlpacaFarm PPO 基准成绩与下游复用论文](/assets/slides/lec16/slide-10.jpg)

本讲选用 **AlpacaFarm 的 PPO 实现**作为剖析样本——它已被多项后续研究直接沿用并取得了扎实的实战效果。

- **AlpacaFarm 基准对比表**：

| 方法（Method） | 模拟胜率 Simulated Win-rate (%) | 人类胜率 Human Win-rate (%) |
| :--- | :---: | :---: |
| GPT-4$^{*\dagger}$ | $79.0 \pm 1.4$ | $69.8 \pm 1.6$ |
| ChatGPT$^{*\dagger}$ | $61.4 \pm 1.7$ | $52.9 \pm 1.7$ |
| **PPO** | **$46.8 \pm 1.8$** | **$55.1 \pm 1.7$** |
| DPO | $46.8 \pm 1.7$ | — |
| Best-of-1024 | $45.0 \pm 1.7$ | $50.7 \pm 1.8$ |
| Expert Iteration | $41.9 \pm 1.7$ | $45.7 \pm 1.7$ |
| SFT 52k | $39.2 \pm 1.7$ | $40.7 \pm 1.7$ |

- **下游成功复用案例（底部两篇论文截图）**：
  - 左：*SALMON: Self-Alignment with Instructable Reward Models*（Zhiqing Sun, Yikang Shen, Hongxin Zhang, Qinhong Zhou, Zhenfang Chen, David Cox, Yiming Yang, Chuang Gan；MIT-IBM Watson AI Lab / CMU / UMass Amherst）；
  - 右：*Aligning Large Multimodal Models with Factually Augmented RLHF*（Zhiqing Sun, Sheng Shen, Shengcao Cao, Haotian Liu, Chunyuan Li, Yikang Shen, Chuang Gan, Liang-Yan Gui, Yu-Xiong Wang, Yiming Yang, Kurt Keutzer, Trevor Darrell；UC Berkeley / CMU / UIUC / UW-Madison / UMass Amherst / Microsoft Research / MIT-IBM Watson AI Lab）。

---

### Slide 11 · PPO 实践源码（1）：外层训练循环

![Slide 11：AlpacaFarm PPO 外层训练循环 step_with_rollouts](/assets/slides/lec16/slide-11.jpg)

PPO 外层循环：基于固定的一批采样轨迹（rollouts），调用内层循环进行多个 Epoch 的损失优化。源码路径：`https://github.com/tatsu-lab/alpaca_farm/blob/30717ddae735365de756ee2085191b491a71788d/src/alpaca_farm/rl/ppo_trainer.py`。

```python
def step_with_rollouts(self, rollouts):
    """Based on fixed rollouts, run PPO for multiple epochs."""
    assert isinstance(self.optimizer, AcceleratedOptimizer), (
        "`optimizer` must be pushed through `accelerator.prepare`. "
        "Otherwise the `accelerator.accumulate` context manager won't correctly disable `zero_grad` or `step`."
    )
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
    return common.merge_dict(stats_list, torch.stack)  # list of dict -> dict: str -> 1-D tensor
```

- **源码工程注释要点**：梯度范数在训练中途一度几乎爆炸，但即使不做梯度裁剪最终也会趋于稳定（实践中仍支持 `max_grad_norm` 裁剪并记录 `loss/grad_norm`）。

---

### Slide 12 · PPO 实践源码（2）：损失函数计算

![Slide 12：AlpacaFarm PPO 损失函数 compute_loss 与公式对照](/assets/slides/lec16/slide-12.jpg)

AlpacaFarm 的损失计算代码属于非常标准的 PPO 实现，同时对价值网络预测值 `vpred` 和策略概率比 `ratio` 施加裁剪（默认 `Cliprange=0.2`）：

```python
class PPOTrainer(rl_trainer.RLTrainer):
    def compute_loss(self, rollouts: Dict[str, Tensor]) -> Tuple[Tensor, Dict]:
        values, old_logprob, returns, advantages, queries, query_attn_masks, responses = common.prepare_inputs(
            common.unpack_dict(
                rollouts,
                keys=("values", "logprobs", "returns", "advantages", "queries", "query_attn_masks", "responses"),
            ),
            device=self.accelerator.device,
        )
        outputs = self.policy(queries, query_attn_masks, responses, temperature=self.args.temperature)

        vpred = outputs["values"]
        vpredclipped = torch.clamp(
            vpred,
            min=values - self.args.cliprange_value,
            max=values + self.args.cliprange_value,
        )
        vf_losses1 = (vpred - returns) ** 2.0
        vf_losses2 = (vpredclipped - returns) ** 2.0
        vf_loss = 0.5 * torch.maximum(vf_losses1, vf_losses2).mean()
        vf_clipfrac = (vf_losses2 > vf_losses1).to(torch.get_default_dtype()).mean()

        logprob = outputs["logprobs"]
        ratio = torch.exp(logprob - old_logprob)
        # When current policy is close to the old policy, the KL component of this advantage is approximately correct.
        pg_losses = -advantages * ratio
        pg_losses2 = -advantages * torch.clamp(ratio, min=1.0 - self.args.cliprange, max=1.0 + self.args.cliprange)
        pg_loss = torch.maximum(pg_losses, pg_losses2).mean()
        pg_clipfrac = (pg_losses2 > pg_losses).to(torch.get_default_dtype()).mean()  # noqa

        loss = pg_loss + self.args.vf_coef * vf_loss
```

底部对照 PPO-Clip 理论公式（`Cliprange=0.2`，代码中取负号后最小化 `torch.maximum` 即等价于最大化 `min`）：

$$
L(s, a, \theta_k, \theta) = \min\!\left(\frac{\pi_\theta(a \mid s)}{\pi_{\theta_k}(a \mid s)} A^{\pi_{\theta_k}}(s, a),\; \operatorname{clip}\!\left(\frac{\pi_\theta(a \mid s)}{\pi_{\theta_k}(a \mid s)},\, 1-\epsilon,\, 1+\epsilon\right) A^{\pi_{\theta_k}}(s, a)\right)
$$

---

### Slide 13 · PPO 实践源码（3）：轨迹采样与前向评估

![Slide 13：AlpacaFarm PPO 轨迹采样函数 rollout 完整源码](/assets/slides/lec16/slide-13.jpg)

本页左右两栏完整展示 `rollout` 函数（第 102–196 行），涵盖策略解码、策略与参考模型对数概率评估、跨分词器重编码、奖励模型打分、KL 奖励塑形与全批次优势估计：

```python
def rollout(self, queries_data) -> Dict[str, Tensor]:
    """Rollout trajectories with policy.

    Args:
        queries_data: Sequence of batches or DataLoader.
            Each batch is a dict with keys 'queries' and 'query_attn_masks'.

    Returns:
        Dictionary with keys
            'queries', 'query_attn_masks', 'responses',
            'logprobs', 'ref_logprobs', 'values',
            'rewards', 'non_score_rewards', 'shaped_rewards'.
    """
    # Give up dropout throughout.
    self.policy.eval()
    self._make_fsdp_happy()
    # `keep_fp32_wrapper` retains the autocast wrapper of model.forward created by accelerate:
    # recall one sets mixed precision options with accelerator.
    # The precise value of this arg doesn't matter here, since we use the unwrapped model only for respond.
    # Generally, try to use the wrapped model as much as you can, since it's got the autocast/cast-back wrappers.
    unwrapped_policy = self.accelerator.unwrap_model(self.policy, keep_fp32_wrapper=True)

    self.ref_policy.eval()
    self.reward_model.eval()

    rollouts = []
    for batch_idx, batch in tqdm.tqdm(
        enumerate(queries_data),
        disable=not self.accelerator.is_main_process,
        desc="rollout",
    ):
        # Sample rollouts.
        queries, query_attn_masks = common.unpack_dict(
            common.prepare_inputs(batch, device=self.accelerator.device),
            keys=("queries", "query_attn_masks"),
        )
        respond_outputs = unwrapped_policy.respond(queries, query_attn_masks, temperature=self.args.temperature)
        (responses,) = common.unpack_dict(respond_outputs, ("responses",))

        # Evaluate logprobs of the samples.
        rollouts_batch = {"queries": queries, "query_attn_masks": query_attn_masks, "responses": responses}
        policy_outputs = self.policy(**rollouts_batch, temperature=self.args.temperature)
        ref_policy_outputs = self.ref_policy(**rollouts_batch, temperature=self.args.temperature)
        policy_outputs = common.unpack_dict(
            policy_outputs, keys=("logprobs", "values", "entropies"), return_type=dict
        )
        ref_policy_outputs = common.unpack_dict(
            ref_policy_outputs, keys=("logprobs", "entropies"), return_type=dict
        )
        rollouts_batch.update(policy_outputs)
        rollouts_batch.update({f"ref_{key}": value for key, value in ref_policy_outputs.items()})

        # Evaluate reward of the samples.
        text_queries, text_responses = tuple(
            self.tokenizer.batch_decode(tensor, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            for tensor in (queries, responses)
        )
        del queries, responses  # Prevent mistakes.

        # We retokenizer, since policy and reward model might not have the same tokenizer.
        # TODO(lxuechen): Avoid retokenization when policy and reward tokenizer are the same.
        text_sequences = [q + r for q, r in utils.zip_(text_queries, text_responses)]
        # TODO(lxuechen): This response retokenization has issues with OPT, since the tokenizer always prepend
        # <bos_token>. But the issue is local to post_reward, which isn't an issue if we don't penalize.
        sequences, responses = tuple(
            self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
            for text in (text_sequences, text_responses)
        )
        sequences, responses = common.prepare_inputs((sequences, responses), device=self.accelerator.device)

        reward_outputs = self.reward_model(**sequences)
        reward_outputs = self.post_reward(reward_outputs, responses.input_ids)
        rollouts_batch.update(reward_outputs)

        # Shape reward with KL penalty.
        shape_reward_outputs = self._shape_reward(
            rewards=rollouts_batch["rewards"],
            responses=rollouts_batch["responses"],
            logprobs=rollouts_batch["logprobs"],
            ref_logprobs=rollouts_batch["ref_logprobs"],
        )
        rollouts_batch.update(shape_reward_outputs)

        rollouts_batch_cpu = {key: value.cpu() for key, value in rollouts_batch.items()}
        rollouts.append(rollouts_batch_cpu)

    # Items in dict need to be of same shape.
    rollouts = common.merge_dict(rollouts, merge_fn=torch.cat)
    # Estimating advantages outside the loop gives more samples for reward normalization.
    advantages = self._estimate_advantage(
        rewards=rollouts["shaped_rewards"].to(self.accelerator.device),
        values=rollouts["values"].to(self.accelerator.device),
    )
    advantages = {key: value.cpu() for key, value in advantages.items()}
    return {**rollouts, **advantages}
```

---

### Slide 14 · PPO 实践源码（4）：奖励塑形与单边 KL 裁剪

![Slide 14：AlpacaFarm 奖励塑形函数 _shape_reward](/assets/slides/lec16/slide-14.jpg)

- **高层逻辑**：添加逐 Token 的 KL 惩罚，并在序列最后一个有效 Token 处加上完整的序列奖励。
- **工程实践做了什么？** 对于新策略对数概率小于参考策略对数概率（`logprobs < ref_logprobs`）的位置，将 KL 裁剪下界设为 `0.0`。

```python
def _shape_reward(
    self, rewards: Tensor, responses: Tensor, logprobs: Tensor, ref_logprobs: Tensor
) -> Dict[str, Tensor]:
    # For some reason, line below doesn't work.
    # kl = (logits.softmax(dim=-1) * (logits.log_softmax(dim=-1) - ref_logits.log_softmax(dim=-1))).sum(dim=-1)
    kl = torch.clamp(logprobs - ref_logprobs, min=0.0)
    non_score_rewards = -self.kl_ctl.value * kl
    shaped_rewards = non_score_rewards.clone()
    # This introduces a small index off by one bug if pad_token_id == eos_token_id.
    terminal_positions = (responses != self.tokenizer.pad_token_id).sum(dim=1) - 1
    shaped_rewards[list(range(rewards.size(0))), terminal_positions] += rewards
    return dict(shaped_rewards=shaped_rewards, non_score_rewards=non_score_rewards, kl=kl)
```

- **底部思考**：这是否有助于训练稳定性？如果模型在更新中出现剧烈失控（blow up），单边截断可以防止 KL 散度反向发散（避免极大的负 `logprobs - ref_logprobs` 变成巨大的正向虚假奖励）。同时代码中注释也暴露了真实工程的脆弱性：若 `pad_token_id == eos_token_id`，`terminal_positions` 会产生差 1 的索引偏差。

---

### Slide 15 · PPO 实践源码（5）：广义优势估计（GAE）

![Slide 15：广义优势估计公式与 _estimate_advantage 实现](/assets/slides/lec16/slide-15.jpg)

在策略更新中，我们不使用原始奖励，而是使用**优势**（Advantages）：

$$
\hat{A}_t^{\mathrm{GAE}(\gamma,\lambda)} := \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}^V, \qquad \text{where} \quad \delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

```python
def _estimate_advantage(self, rewards: Tensor, values: Tensor) -> Dict[str, Tensor]:
    """Generalized advantage estimation.

    Reference:
        https://arxiv.org/abs/1506.02438
    """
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

- **一个有趣的细节**：这是一个上下文赌博机（Bandit）问题，且 $\gamma = \lambda = 1$ 在实践中完全可行——此时相邻项中的 $V(s_{t+1})$ 相互抵消，优势退化为**未来累计回报与当前价值估计之差**（reward-to-go vs the value）。

---

### Slide 16 · PPO 训练中的预期监控曲线

![Slide 16：LLaMA-7B 上 PPO 训练的三项核心监控曲线](/assets/slides/lec16/slide-16.jpg)

幻灯片展示了两组 LLaMA-7B RLHF 实验（`rlhf_llama_7b_regen_v7_3ep_v5 Run set 2` 蓝线与 `v6 Run set 2` 绿线，横轴 `Step` 0–400）的典型监控曲线：

1. **整体序列 KL 散度**（左图 `objective/kl_sum_seq`，上方标注 Increasing overall rewards 对应序列偏离可控）：KL 散度在前期上升后进入稳定平台（蓝线稳定在约 15，绿线稳定在约 50）；
2. **包含奖励模型得分的综合奖励**（中图 `objective/rewards`，上方标注 Incl. reward model）：从约 2.3 稳步上升至 3.2（蓝线）和 3.8（绿线）；
3. **负 KL 惩罚奖励**（右图 `objective/non_score_rewards`，上方标注 Negative KL rewards）：从 0 下降并在约 $-1.0$（绿线）至 $-1.5$（蓝线）区间平稳震荡。

- **底部总结**：由于这是 Bandit 设定，你应当预期看到平滑合理的训练曲线。

---

### Slide 17 · 为什么我们还需要另一种 RL 算法？

![Slide 17：放弃 PPO 与 DPO、寻找新算法的动机](/assets/slides/lec16/slide-17.jpg)

- **为什么不用 PPO？**（Why not PPO?）
  - 在工程实践中**实现极为复杂**；
  - 需要额外的**价值模型**（Value model）：极其消耗显存（memory hungry），且引入额外的训练超参调优负担。
- **为什么不用 DPO？**（Why not DPO?）
  - 可验证任务的数据天然**不是成对偏好形式**（也不符合 Bradley-Terry 成对比较假设）；
  - DPO 本质上是**离线**（Offline）方法（尽管可以通过多轮迭代改造成在线形式）。

---

## 第二部分：GRPO 算法原理、极简实现与偏置剖析（Slides 18–24）

### Slide 18 · 新晋算法：GRPO（组相对策略优化）

![Slide 18：GRPO 核心思想、目标函数与 PPO 对照](/assets/slides/lec16/slide-18.jpg)

**什么是 GRPO？**（Group Relative Policy Optimization, Shao et al., 2024）

- 从 PPO 出发（许多组成部分高度相似）；
- **移除价值函数（Value Function / Critic）与 GAE 优势计算**；
- 将优势直接计算为**组内 Z-score**（“z-score within group”）。

**引用原文核心定义**（左侧方框，右侧附 PPO 裁剪目标作为对照）：
为了节省 RL 训练开销，GRPO 摒弃通常与策略模型同等规模的 Critic 模型，改为从同一问题的组内得分估计基线。具体地，对每个问题 $q$，从旧策略 $\pi_{\theta_{\text{old}}}$ 采样一组输出 $\{o_1, o_2, \dots, o_G\}$，并通过最大化如下目标优化策略模型 $\pi_\theta$：

$$
\begin{aligned}
\mathcal{J}_{\mathrm{GRPO}}(\theta) &= \mathbb{E}\!\left[q \sim P(Q),\; \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(O \mid q)\right] \\
&\quad \frac{1}{G} \sum_{i=1}^G \left( \min\!\left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{\text{old}}}(o_i \mid q)} A_i,\; \operatorname{clip}\!\left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{\text{old}}}(o_i \mid q)},\, 1-\epsilon,\, 1+\epsilon\right) A_i\right) - \beta\,\mathbb{D}_{\mathrm{KL}}\bigl(\pi_\theta \,\|\, \pi_{\text{ref}}\bigr) \right)
\end{aligned} \tag{1}
$$

其中 KL 散度惩罚项定义为：

$$
\mathbb{D}_{\mathrm{KL}}\bigl(\pi_\theta \,\|\, \pi_{\text{ref}}\bigr) = \frac{\pi_{\text{ref}}(o_i \mid q)}{\pi_\theta(o_i \mid q)} - \log\frac{\pi_{\text{ref}}(o_i \mid q)}{\pi_\theta(o_i \mid q)} - 1 \tag{2}
$$

$\epsilon$ 与 $\beta$ 为超参数；$A_i$ 为根据组内输出对应奖励 $\{r_1, r_2, \dots, r_G\}$ 计算得到的优势：

$$
A_i = \frac{r_i - \operatorname{mean}(\{r_1, r_2, \dots, r_G\})}{\operatorname{std}(\{r_1, r_2, \dots, r_G\})} \tag{3}
$$

右侧附 PPO 目标作参考：

$$
\min\!\left(\frac{\pi_\theta(a \mid s)}{\pi_{\theta_k}(a \mid s)} A^{\pi_{\theta_k}}(s, a),\; \operatorname{clip}\!\left(\frac{\pi_\theta(a \mid s)}{\pi_{\theta_k}(a \mid s)},\, 1-\epsilon,\, 1+\epsilon\right) A^{\pi_{\theta_k}}(s, a)\right)
$$

- **底部核心洞见**：在**在线**（*online*，采样后立即执行单步更新）情形下，GRPO 就是**带组内归一化奖励的策略梯度**（policy gradient with group normalized rewards）。

---

### Slide 19 · 极简 GRPO 实现：`nano-aha-moment` 损失计算

![Slide 19：nano-aha-moment 极简 GRPO 损失函数 compute_pg_loss](/assets/slides/lec16/slide-19.jpg)

正因为去掉了价值函数，GRPO 非常简洁——你完全可以（事实上社区也都在这么做）写出极其精简的 GRPO 实现：

- 为每条采样轨迹计算奖励；
- 在每个组内做均值/方差归一化；
- 计算 KL 惩罚项；
- 对损失执行梯度更新。

幻灯片代码摘自 `https://github.com/McGill-NLP/nano-aha-moment`：

```python
def compute_pg_loss(
    policy_model: Union[DeepSpeedEngine, PreTrainedModel],
    reference_model: Union[DeepSpeedEngine, PreTrainedModel],
    batch: Dict[str, torch.Tensor],
    total_response_len: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute the policy gradient loss with KL penalty between policy and reference models.

    This function:
    1. Computes log probabilities for both policy and reference models
    2. Calculates KL divergence penalty between the models
    3. Computes policy gradient loss using advantages
    4. Combines the losses with KL coefficient

    Args:
        policy_model: The model being trained
        reference_model: The reference model for KL penalty calculation
        batch: Dictionary containing:
            - input_ids: Tensor of shape [batch_size, seq_len]
            - attention_mask: Tensor of shape [batch_size, seq_len]
            - labels: Tensor of shape [batch_size, seq_len] with -100 for ignored positions
            - advantages: Tensor of shape [batch_size, seq_len]

    Returns:
        Tuple containing:
            - loss: Combined policy gradient and KL penalty loss (scalar tensor)
            - metrics: Dictionary with detailed loss components:
                - policy_loss: Pure policy gradient loss
                - kl_penalty: KL divergence penalty
                - entropy: Policy entropy
    """
    input_ids = batch["input_ids"]  # [batch_size, seq_len]
    attention_mask = batch["attention_mask"]  # [batch_size, seq_len]
    labels = batch["labels"]  # [batch_size, seq_len] with -100 for ignored positions
    advantages = batch["advantages"]  # [batch_size, seq_len]

    model_inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

    labels_mask = (labels[..., 1:] != -100).float()  # [batch_size, seq_len-1]

    with torch.no_grad():
        ref_logps = compute_token_log_probs(
            reference_model, model_inputs, TEMPERATURE
        )  # [batch_size, seq_len-1]

    logps = compute_token_log_probs(policy_model, model_inputs, TEMPERATURE)  # [batch_size, seq_len-1]

    kl_penalty = torch.exp(ref_logps - logps) - (ref_logps - logps) - 1  # [batch_size, seq_len-1]
    kl_penalty = kl_penalty * labels_mask  # [batch_size, seq_len-1]

    entropy = -logps.sum() / labels_mask.sum()  # scalar

    policy_loss = -logps * advantages[..., 1:]  # [batch_size, seq_len-1]
    policy_loss = policy_loss * labels_mask  # [batch_size, seq_len-1]

    loss = (policy_loss + KL_COEFFICIENT * kl_penalty).sum() / total_response_len  # scalar
```

---

### Slide 20 · 极简 GRPO 优势计算代码

![Slide 20：nano-aha-moment 分组奖励与优势计算代码](/assets/slides/lec16/slide-20.jpg)

优势计算同样极为简单：基本就是标准“原版（vanilla）”GRPO 写法，主要差别仅在于标准差计算分母中加入了 `1e-4` 的数值稳定项。

```python
assert len(all_generations) == len(all_finish_reasons)
assert len(all_generations) == len(samples) * GENERATIONS_PER_SAMPLE

# Process responses and calculate rewards
groups = [
    list(range(i, i + GENERATIONS_PER_SAMPLE))
    for i in range(0, len(all_generations), GENERATIONS_PER_SAMPLE)
]  # example: [[0, 1, 2], [3, 4, 5], [6, 7, 8]]

all_query_token_ids, all_responses_token_ids, all_advantages = [], [], []

stats = {
    "response_lengths": [],
    "rewards": [],
    "non_stop_rate": [],
}

for sample, group_indices in zip(samples, groups):
    finish_reasons = [all_finish_reasons[i] for i in group_indices]
    response_token_ids = [all_generations[i] for i in group_indices]
    responses = tokenizer.batch_decode(response_token_ids, skip_special_tokens=False)

    rewards_and_metrics = [compute_reward(resp, sample) for resp in responses]
    rewards, reward_metrics = zip(*rewards_and_metrics)

    rewards = np.array(rewards)  # [group_size]
    response_advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

    advantages = [
        [resp_adv] * len(resp)
        for resp_adv, resp in zip(response_advantages, response_token_ids)
    ]

    all_query_token_ids.extend([sample["input_ids"]] * GENERATIONS_PER_SAMPLE)
    all_responses_token_ids.extend(response_token_ids)
    all_advantages.extend(advantages)

    stats["rewards"].extend(rewards)
    stats["non_stop_rate"].extend([fr != "stop" for fr in finish_reasons])
    stats["response_lengths"].extend([len(ids) for ids in response_token_ids])
    for rm in reward_metrics:
        for k, v in rm.items():
            stats.setdefault(f"reward_metrics/{k}", []).append(v)

episodes = {
    "all_query_token_ids": all_query_token_ids,
    "all_response_token_ids": all_responses_token_ids,
    "all_advantages": all_advantages,
}

return episodes, stats
```

---

### Slide 21 · 原版 GRPO 论文的实验效果

![Slide 21：DeepSeekMath-Instruct 1.3B 上 RFT 与 GRPO 曲线对比](/assets/slides/lec16/slide-21.jpg)

引用 DeepSeekMath 原论文 **Figure 5**：在 **DeepSeekMath-Instruct 1.3B** 模型上使用不同方法继续训练，评估其在 **GSM8K**（左图，准确率 56%–66%）和 **MATH**（右图，准确率 26%–31%）随训练步数（0–8000+ Steps）的变化曲线：

- 四条曲线依次为：**RFT**（紫线，拒绝采样微调）、**Online RFT**（绿线，在线拒绝采样微调）、**GRPO+OS**（黄线，结果监督 Outcome Supervision）与 **GRPO+PS**（蓝线，过程监督 Process Supervision）。
- **结论**：GRPO 明显优于仅强化正确答案的 RFT（reinforcing correct answers），且在此 1.3B 实验中过程监督带来了一定的额外提升（**关于 R1 后续对过程监督的取舍，后文将再次回到这一点**）。

---

### Slide 22 · 审视 GRPO 目标函数：策略梯度基线定理回顾

![Slide 22：GRPO 优势定义与 Sutton-Barto REINFORCE 基线定理](/assets/slides/lec16/slide-22.jpg)

GRPO 与 PPO 的关键差异在于优势定义：

$$
A_i = \frac{r_i - \operatorname{mean}(\{r_1, r_2, \dots, r_G\})}{\operatorname{std}(\{r_1, r_2, \dots, r_G\})}
$$

这样的设计合理吗？这里做一个简短的 RL 理论回顾——引用 **Sutton and Barto**《强化学习导论》第 **13.4 节 REINFORCE with Baseline**：

- **基线化**（Baselining）：我们可以从奖励中减去**任意仅依赖于状态 $s$（而不随动作 $a$ 变化）的项 $b(s)$**，策略梯度定理依然成立：

  $$
  \nabla J(\boldsymbol{\theta}) \propto \sum_s \mu(s) \sum_a \bigl(q_\pi(s, a) - b(s)\bigr)\,\nabla\pi(a \mid s, \boldsymbol{\theta}) \tag{13.10}
  $$

- 因为被减去的期望项恒为零：

  $$
  \sum_a b(s)\,\nabla\pi(a \mid s, \boldsymbol{\theta}) = b(s)\,\nabla \sum_a \pi(a \mid s, \boldsymbol{\theta}) = b(s)\,\nabla 1 = 0
  $$

- 由此得到带一般基线的无偏 REINFORCE 更新规则：

  $$
  \boldsymbol{\theta}_{t+1} \doteq \boldsymbol{\theta}_t + \alpha\bigl(G_t - b(S_t)\bigr)\frac{\nabla\pi(A_t \mid S_t, \boldsymbol{\theta}_t)}{\pi(A_t \mid S_t, \boldsymbol{\theta}_t)} \tag{13.11}
  $$

---

### Slide 23 · GRPO 并未使用“合法”基线：Dr. GRPO 的无偏修正

![Slide 23：GRPO 与 Dr. GRPO 目标函数对比及 Token 效率曲线](/assets/slides/lec16/slide-23.jpg)

- **核心缺陷**：**除以标准差项（stdev）并不是一个能保持梯度无偏性的合法基线操作**。
- **什么是无偏梯度版本的 GRPO？** 引用 **Liu et al. (2025)** 提出的 **Dr. GRPO**（GRPO Done Right, without bias；注：这种形式已非常接近带留一基线的 REINFORCE，即 RLOO）：
  - **原版 GRPO**（标红处为引入偏置的两项）：

    $$
    \frac{1}{G} \sum_{i=1}^G \textcolor{red}{\frac{1}{|o_i|}} \sum_{t=1}^{|o_i|} \left\{\min\!\left[\frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}\hat{A}_{i,t},\; \operatorname{clip}\!\left(\frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})},\, 1-\epsilon,\, 1+\epsilon\right)\hat{A}_{i,t}\right]\right\}
    $$

    $$
    \text{where } \hat{A}_{i,t} = \frac{R(q, o_i) - \operatorname{mean}\!\bigl(\{R(q, o_1), \dots, R(q, o_G)\}\bigr)}{\textcolor{red}{\operatorname{std}\!\bigl(\{R(q, o_1), \dots, R(q, o_G)\}\bigr)}}
    $$

  - **Dr. GRPO（无偏版）**：同时移除左侧的长度归一化因子 $\frac{1}{|o_i|}$ 与优势分母的标准差项 $\operatorname{std}$：

    $$
    \frac{1}{G} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \left\{\min\!\left[\frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}\hat{A}_{i,t},\; \operatorname{clip}\!\left(\frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})},\, 1-\epsilon,\, 1+\epsilon\right)\hat{A}_{i,t}\right]\right\}
    $$

    $$
    \text{where } \hat{A}_{i,t} = R(q, o_i) - \operatorname{mean}\!\bigl(\{R(q, o_1), \dots, R(q, o_G)\}\bigr)
    $$

- **同时注意左侧长度归一化项的修改**：右侧 **Token Efficiency** 散点图（横轴 `Output length` 400–1000，纵轴 `Reward` 0.0–0.65，箭头标注 `RL training progress`）显示，**Dr. GRPO**（红点）在仅约 520 Tokens 时奖励即超过 0.62，而原版 **GRPO**（灰点）长度一路膨胀到 1000 Tokens 左右才达到约 0.60。

---

### Slide 24 · GRPO 的长度偏置与修复效果

![Slide 24：GRPO 长度偏置机制解释与 Dr. GRPO 五联消融曲线](/assets/slides/lec16/slide-24.jpg)

这两项被移除的因子究竟起了什么作用？

- **标准差除数（Stdev）**：不成比例地**放大了过于简单或过于困难问题的权重**（因为二值正确率接近 0 或 1 时标准差极小）。
- **长度归一化（Length normalization）**：引用 Dr. GRPO 原文关于**回复级长度偏置**（Response-level length bias）的解释：
  > 这种偏置源自除以 $|o_i|$。对于**正优势**（$\hat{A}_{i,t} > 0$，代表正确回答），除以 $|o_i|$ 会让**更短的回答获得更大的梯度更新**，从而促使策略在正确答案上偏向简短；相反，对于**负优势**（$\hat{A}_{i,t} < 0$，代表错误回答），由于较长回答的 $|o_i|$ 更大，**越长的错误回答受到的惩罚反而更轻**，从而诱导策略在错误回答上越写越长。
- **修复后的效果（底部 5 联消融曲线，横轴均为 Policy iteration step 0–150，红线为 Dr. GRPO，灰线为 Shao et al., 2024 的原版 GRPO）**：
  1. **1. Reward（训练动态）**：两条曲线几乎重合，Dr. GRPO 略微占优（最终均约 0.6）；
  2. **2. Output Length（训练动态）**：原版 GRPO 从约 300 飙升至 1000+，Dr. GRPO 稳定在约 520；
  3. **3. Output Length (Correct)（评估结果）**：两者正确回答的长度走势基本一致（约 400–430）；
  4. **4. Output Length (Incorrect)（评估结果）**：原版 GRPO 错误回答长度从 1.0k 一路膨胀至 1.9k+，而 **Dr. GRPO 错误回答长度始终稳定在 1.0k 附近**，彻底消除错题冗长膨胀；
  5. **5. Average Benchmark Score (%)（评估结果）**：两者综合评测分数持平（约 23%–24%）。

---

## 第三部分：开源案例一 —— DeepSeek-R1（Slides 25–38）

### Slide 25 · 案例研究总览

![Slide 25：三大开源 RLVR 推理模型案例总览](/assets/slides/lec16/slide-25.jpg)

接下来剖析三个具有代表性的开源 RLVR 模型：

1. **DeepSeek-R1**（*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*）：
   - 近期众多 RLVR 工作的核心起点；
   - 包含大量值得深究的技术细节。
2. **Kimi k1.5**（*Kimi k1.5: Scaling Reinforcement Learning with LLMs*）：
   - 与 R1 同期发布的 RLVR 推理模型；
   - 披露了许多与 R1 高度互补的算法与系统细节。
3. **Qwen3**（*Qwen3 Technical Report*, 2025-05-14）：
   - 更新一代开源推理模型实践；
   - 展示了**低数据量 RLVR**（Low-data RLVR）的突出效果。

---

### Slide 26 · DeepSeek-R1：现象级论文与核心突破

![Slide 26：DeepSeek-R1 搜索热度爆发与四大核心亮点](/assets/slides/lec16/slide-26.jpg)

这是一篇在社区内外引发“社会现象”的论文（上方趋势图显示论文于 `22 Jan 2025` 提交后，搜索热度从零直接冲顶峰值 100，时间轴跨度为 `May 19, 2024` 至 `Apr 20, 2025`）。

**DeepSeek-R1 最引人注目的地方在于**：

- 性能超越 OpenAI o1；
- 公开了一套**非常简洁的开源 RL 配方**，由此终结了此前关于“是否必须依赖 MCTS 或 PRM 才能实现推理突破”的广泛猜测；
- 给出了极具价值的 SFT 洞察（既包括完全跳过 SFT 的 **R1-Zero**，也包括通过长思维链 SFT 蒸馏小模型的 **Distill-R1**）。

---

### Slide 27 · DeepSeek-R1 算法基础：舍弃过程监督的 GRPO

![Slide 27：DeepSeek-R1 沿用 DeepSeekMath 的 GRPO 且不用过程监督](/assets/slides/lec16/slide-27.jpg)

- DeepSeek-R1 直接建立在 DeepSeekMath 的 GRPO 成果之上（复现展示 DeepSeekMath-Instruct 1.3B 在 GSM8K 与 MATH 上对比 RFT、Online RFT、GRPO+OS、GRPO+PS 的 Figure 5）。
- **关键变化**：尽管此前在 1.3B 上过程监督（GRPO+PS）略优于结果监督（GRPO+OS），但**在 R1 中团队完全没有使用过程监督**（后文 Slide 38 会详述原因）。

---

### Slide 28 · 受控实验设定：DeepSeek-R1-Zero

![Slide 28：DeepSeek-R1-Zero 实验设置与基准对比表](/assets/slides/lec16/slide-28.jpg)

- **实验设置（Setup）**：
  - **奖励信号（Rewards）**：
    - 准确率奖励（Accuracy rewards）：答案是否正确？
    - 格式奖励（Format rewards）：是否按要求使用思考标签（thinking tags）？
  - **数据（Data）**：未公开；
  - **基座模型（Base model）**：DeepSeek-V3。
- **结果（Results）**：整体略逊于 OpenAI o1（但在 AIME `cons@64` 与 MATH-500 上反超 o1-0912）：

| Model | AIME 2024 `pass@1` | AIME 2024 `cons@64` | MATH-500 `pass@1` | GPQA Diamond `pass@1` | LiveCodeBench `pass@1` | CodeForces `rating` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| OpenAI-o1-mini | 63.6 | 80.0 | 90.0 | 60.0 | 53.8 | 1820 |
| OpenAI-o1-0912 | 74.4 | 83.3 | 94.8 | 77.3 | 63.4 | 1843 |
| **DeepSeek-R1-Zero** | 71.0 | 86.7 | 95.9 | 73.3 | 50.0 | 1444 |

---

### Slide 29 · 有趣的现象（？）：思维链自然变长与“顿悟时刻”

![Slide 29：R1-Zero 训练期响应长度增长曲线与顿悟时刻示例](/assets/slides/lec16/slide-29.jpg)

- **左图（训练期间 CoT 越来越长，Longer CoTs during training）**：图题 `DeepSeek-R1-Zero average length per response during training`，横轴 `Steps`（0–8000+），纵轴 `Average length per response`（0–12000）。随着 RL 训练推进，单条回复平均长度从不到 1000 Tokens 持续攀升至约 10000 Tokens。
- **右图（“顿悟”时刻？`'aha' moment?`）**：展示 R1-Zero 的一则推理轨迹摘录：
  - **题目**：若 $a > 1$，求方程 $\sqrt{a - \sqrt{a + x}} = x$ 所有实数解之和。
  - **模型回复**（`<think>` 内）：模型先对两边平方得到 $a - \sqrt{a+x} = x^2$，移项再平方化为四次方程 $x^4 - 2ax^2 - x + (a^2 - a) = 0$；随后突然在红字高亮处停顿自省：**“Wait, wait. Wait. That's an aha moment I can flag here.”**（等等，等等，等等，这里有一个我可以标记出来的顿悟时刻），接着重新审视原方程 $\sqrt{a - \sqrt{a+x}} = x$ 并一步步重构推导。

---

### Slide 30 · 冷静反思：这些现象或许被略微夸大了

![Slide 30：Dr. GRPO 对长度偏置与基座模型原生顿悟行为的剖析](/assets/slides/lec16/slide-30.jpg)

来自 **Dr. GRPO** 论文的后续批判性分析指出了两个值得冷静看待的事实：

1. **长度增长是否源于有偏目标函数？**（Length due to biased objective?）
   上方复现 GRPO vs Dr. GRPO 目标函数与 Token Efficiency 对比图：原版 GRPO 除以 $|o_i|$ 和 $\operatorname{std}$ 的偏置本身就会驱动输出（尤其是错误输出）不断拉长；去除偏置后，增长幅度显著收敛。
2. **基座模型本身就已经具备“aha”反思行为**（Base model already has 'aha'）：
   下方展示了未经 RL 的基座模型求解三角函数题的原始片段：
   - **Question(a)**：求最小正整数 $n$，使得 $\frac{1}{\sin 45^\circ \sin 46^\circ} + \frac{1}{\sin 47^\circ \sin 48^\circ} + \dots + \frac{1}{\sin 133^\circ \sin 134^\circ} = \frac{1}{\sin n^\circ}$。
   - **Response**：基座模型先识别出求和形式，推导出 $\sin(3a) = 3\sin a - 4\sin^3 a$，紧接着自发输出红字高亮句：**“Aha! I can use this to get $\sin(a+2b) = \sin((a+b)+b) = 3\sin(a+b) \dots$”**，并反思“这看起来很乱，但我注意到它又呈现 $\sin a \cos b + \cos a \sin b$ 的形式，这给了我一个想法，也许可以反复使用该恒等式来化简方程左侧”。

---

### Slide 31 · 进一步推高上限：从 R1-Zero 到 DeepSeek-R1

![Slide 31：DeepSeek-R1 相比 R1-Zero 的三大改进与四阶段流程](/assets/slides/lec16/slide-31.jpg)

**R1 与 R1-Zero 的三大核心差异**：

- **SFT 初始化**（SFT initialization）；
- **面向思维链的语言一致性奖励**（Language consistency reward for CoT）；
- **第 2 阶段引入非可验证奖励**（Non-verifiable rewards in stage 2）。

**底部四阶段流水线框图**：
`Deepseek-V3` $\longrightarrow$ `Reasoning SFT` $\longrightarrow$ `RL (GRPO)` $\longrightarrow$ `SFT/RLHF`

---

### Slide 32 · R1 的 SFT 冷启动初始化

![Slide 32：DeepSeek-R1 冷启动 SFT 初始化原文摘录与点评](/assets/slides/lec16/slide-32.jpg)

**论文原文摘录（顶部方框）**：
> 与 DeepSeek-R1-Zero 不同，为了避免直接从基座模型启动 RL 训练时出现早期不稳定的冷启动阶段，我们在 DeepSeek-R1 中构建并收集了少量长思维链（long CoT）数据对模型进行微调，作为初始 RL Actor。为收集这些数据，我们探索了多种方法：以长 CoT 作为示例的 few-shot 提示、直接提示模型生成带反思和验证的详细解答、收集可读格式较好的 DeepSeek-R1-Zero 输出，以及通过人工标注员后处理对结果进行精修。

**讲者总结**：

- 从朴素的（长）CoT 起步，之后或许加入了额外的验证步骤（论文表述较为模糊）；
- **声称的收益**（Claimed Benefit）：更好的可读性/可解释性（interpretability）；
- **注记**（Note）：这批冷启动数据的具体来源细节仍不够清晰。

---

### Slide 33 · 极少样本 SFT 即可引导推理能力（s1 等研究）

![Slide 33：小样本推理 SFT 基准表与样本效率散点图](/assets/slides/lec16/slide-33.jpg)

即便只有极少量的样本，也能非常有效地从语言模型中引导（bootstrap）出数学与科学推理能力。底部标注：仅需 **1k 条数学与科学问题 + 来自 Gemini / R1 的长 CoT**。

- **左侧对比表**：

| Model | `# ex.` | AIME 2024 | MATH-500 | GPQA Diamond |
| :--- | :---: | :---: | :---: | :---: |
| **API only（仅闭源 API）** | | | | |
| o1-preview | N.A. | 44.6 | 85.5 | 73.3 |
| o1-mini | N.A. | 70.0 | 90.0 | 60.0 |
| o1 | N.A. | **74.4** | **94.8** | **77.3** |
| Gemini 2.0 Flash Think. | N.A. | 60.0 | N.A. | N.A. |
| **Open Weights（开源权重）** | | | | |
| Qwen2.5-32B-Instruct | N.A. | 26.7 | 84.0 | 49.0 |
| QwQ-32B | N.A. | 50.0 | 90.6 | 65.2 |
| r1 | $\gg 800\text{K}$ | **79.8** | **97.3** | **71.5** |
| r1-distill | $800\text{K}$ | 72.6 | 94.3 | 62.1 |
| **Open Weights and Open Data（开源权重与数据）** | | | | |
| Sky-T1 | 17K | 43.3 | 82.4 | 56.8 |
| Bespoke-32B | 17K | **63.3** | **93.0** | 58.1 |
| s1 w/o BF | **1K** | 50.0 | 92.6 | 56.6 |
| **s1-32B** | **1K** | 56.7 | **93.0** | **59.6** |

- **右侧散点图（样本效率前沿 `Most sample-efficient`）**：横轴为样本数 `Number of Examples`（`1000`, `17000`, `800000`, `N/A`），纵轴为 `MATH500 Accuracy (%)`（80–100）。位于左上角高亮前沿的 `s1` 仅用 1000 条样本即达到 93.0%，与使用 17000 条的 `Bespoke-Stratos` 持平并逼近使用 800000 条的 `r1-distill`（94.3%），大幅领先 `Sky-T1`（82.4%）、`QwQ`（90.6%）与 `o1-preview`（85.5%）。

---

### Slide 34 · R1 的推理 RL 阶段与语言一致性奖励

![Slide 34：DeepSeek-R1 推理 RL 阶段与语言一致性奖励原文摘录](/assets/slides/lec16/slide-34.jpg)

- **RL 部分基本与 R1-Zero 相同**。
- **微小差异**：额外加入**语言一致性损失/奖励**（additional language consistency loss）。
- **论文原文摘录（方框内容）**：
  > 在训练过程中我们观察到，当 RL 提示词涉及多种语言时，CoT 经常出现语言混杂现象。为缓解语言混杂问题，我们在 RL 训练中引入了语言一致性奖励，其计算方式为目标语言词汇在 CoT 中所占的比例。尽管消融实验表明这种对齐会导致模型性能出现轻微下降，但该奖励符合人类偏好，使输出更具可读性。最终，我们将推理任务的准确率奖励与语言一致性奖励直接相加构成最终奖励，随后在微调后的模型上持续进行 RL 训练直至推理任务收敛。
- **底部点评**：关于语言切换的现象很有意思——难道 RL 优化本身就会自然导致模型混用多种语言？

---

### Slide 35 · R1 的后半程：通用 SFT 与 RLHF

![Slide 35：DeepSeek-R1 推理 RL 之后的 SFT 与 RLHF 流程](/assets/slides/lec16/slide-35.jpg)

常规的后训练流程发生在 RLVR / 推理 RL **之后**：

- **SFT 阶段（训练 2 个 Epoch）**：
  - **推理类数据（600k）**：覆盖非可验证推理任务（例如“写出 X 的证明”），使用 DeepSeek-V3 作为裁判（use V3 as a judge）筛选数据；
  - **非推理类数据（200k）**：复用 DeepSeek-V3 的通用 SFT 数据集。
- **RLHF 阶段**：
  - 在此复用 R1-Zero 风格的推理 RL；
  - 对于非可验证任务，采用 V3 的 RLHF 流水线——**依然使用 GRPO 算法来执行 RLHF**。

---

### Slide 36 · DeepSeek-R1 的综合评测成绩

![Slide 36：DeepSeek-R1 对比 Claude-3.5-Sonnet、GPT-4o、DeepSeek-V3 与 OpenAI o1 评测表](/assets/slides/lec16/slide-36.jpg)

R1 表现相当出色（当然大家早已有所耳闻）。完整基准对比表如下：

| 类别 | Benchmark (Metric) | Claude-3.5-Sonnet-1022 | GPT-4o 0513 | DeepSeek V3 | OpenAI o1-mini | OpenAI o1-1217 | DeepSeek R1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **模型规格** | Architecture | — | — | MoE | — | — | MoE |
| | `# Activated Params` | — | — | 37B | — | — | 37B |
| | `# Total Params` | — | — | 671B | — | — | 671B |
| **English** | MMLU (Pass@1) | 88.3 | 87.2 | 88.5 | 85.2 | **91.8** | 90.8 |
| | MMLU-Redux (EM) | 88.9 | 88.0 | 89.1 | 86.7 | — | **92.9** |
| | MMLU-Pro (EM) | 78.0 | 72.6 | 75.9 | 80.3 | — | **84.0** |
| | DROP (3-shot F1) | 88.3 | 83.7 | 91.6 | 83.9 | 90.2 | **92.2** |
| | IF-Eval (Prompt Strict) | **86.5** | 84.3 | 86.1 | 84.8 | — | 83.3 |
| | GPQA Diamond (Pass@1) | 65.0 | 49.9 | 59.1 | 60.0 | **75.7** | 71.5 |
| | SimpleQA (Correct) | 28.4 | 38.2 | 24.9 | 7.0 | **47.0** | 30.1 |
| | FRAMES (Acc.) | 72.5 | 80.5 | 73.3 | 76.9 | — | **82.5** |
| | AlpacaEval 2.0 (LC-winrate) | 52.0 | 51.1 | 70.0 | 57.8 | — | **87.6** |
| | ArenaHard (GPT-4-1106) | 85.2 | 80.4 | 85.5 | 92.0 | — | **92.3** |
| **Code** | LiveCodeBench (Pass@1-COT) | 38.9 | 32.9 | 36.2 | 53.8 | 63.4 | **65.9** |
| | Codeforces (Percentile) | 20.3 | 23.6 | 58.7 | 93.4 | **96.6** | 96.3 |
| | Codeforces (Rating) | 717 | 759 | 1134 | 1820 | **2061** | 2029 |
| | SWE Verified (Resolved) | **50.8** | 38.8 | 42.0 | 41.6 | 48.9 | 49.2 |
| | Aider-Polyglot (Acc.) | 45.3 | 16.0 | 49.6 | 32.9 | **61.7** | 53.3 |
| **Math** | AIME 2024 (Pass@1) | 16.0 | 9.3 | 39.2 | 63.6 | 79.2 | **79.8** |
| | MATH-500 (Pass@1) | 78.3 | 74.6 | 90.2 | 90.0 | 96.4 | **97.3** |
| | CNMO 2024 (Pass@1) | 13.1 | 10.8 | 43.2 | 67.6 | — | **78.8** |
| **Chinese** | CLUEWSC (EM) | 85.4 | 87.9 | 90.9 | 89.9 | — | **92.8** |
| | C-Eval (EM) | 76.7 | 76.0 | 86.5 | 68.9 | — | **91.8** |
| | C-SimpleQA (Correct) | 55.4 | 58.7 | **68.0** | 40.3 | — | 63.7 |

---

### Slide 37 · 蒸馏：能否让非推理模型学会推理？

![Slide 37：DeepSeek-R1-Distill 系列小模型蒸馏成绩对比表](/assets/slides/lec16/slide-37.jpg)

- **蒸馏流水线**（Pipeline）：
  - 让 DeepSeek-R1 生成多达 **800k 条**长 CoT 轨迹；
  - 通过蒸馏直接教给 Qwen2.5（及 Llama-3）等非推理基座模型。
- **评测对比表**：

| Model | AIME 2024 `pass@1` | AIME 2024 `cons@64` | MATH-500 `pass@1` | GPQA Diamond `pass@1` | LiveCodeBench `pass@1` | CodeForces `rating` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-4o-0513 | 9.3 | 13.4 | 74.6 | 49.9 | 32.9 | 759 |
| Claude-3.5-Sonnet-1022 | 16.0 | 26.7 | 78.3 | 65.0 | 38.9 | 717 |
| OpenAI-o1-mini | 63.6 | 80.0 | 90.0 | 60.0 | 53.8 | **1820** |
| QwQ-32B-Preview | 50.0 | 60.0 | 90.6 | 54.5 | 41.9 | 1316 |
| DeepSeek-R1-Distill-Qwen-1.5B | 28.9 | 52.7 | 83.9 | 33.8 | 16.9 | 954 |
| DeepSeek-R1-Distill-Qwen-7B | 55.5 | 83.3 | 92.8 | 49.1 | 37.6 | 1189 |
| DeepSeek-R1-Distill-Qwen-14B | 69.7 | 80.0 | 93.9 | 59.1 | 53.1 | 1481 |
| **DeepSeek-R1-Distill-Qwen-32B** | **72.6** | 83.3 | 94.3 | 62.1 | 57.2 | 1691 |
| DeepSeek-R1-Distill-Llama-8B | 50.4 | 80.0 | 89.1 | 49.0 | 39.6 | 1205 |
| **DeepSeek-R1-Distill-Llama-70B** | 70.0 | **86.7** | **94.5** | **65.2** | **57.5** | 1633 |

---

### Slide 38 · 其他重要观察：DeepSeek-R1 的失败尝试

![Slide 38：DeepSeek-R1 论文中 PRM 与 MCTS 失败尝试原文摘录](/assets/slides/lec16/slide-38.jpg)

DeepSeek-R1 论文专门开辟了一整节讨论“未成功的尝试”（unsuccessful attempts）：

1. **过程奖励模型（PRMs，如 PRM800k、DeepSeekMath）**
   > **原文精译**：PRM 原本是一种引导模型更好解决推理任务的合理思路（Lightman et al., 2023; Uesato et al., 2022; Wang et al., 2023）。但在实践中，PRM 存在三大主要局限阻碍其最终成功：第一，在通用推理中很难明确定义“细粒度步骤”；第二，判断当前中间步骤是否正确本身就是难题——用模型自动标注难以获得满意结果，而人工标注又不利于规模化扩展；第三，一旦引入基于模型的 PRM，必然导致奖励黑客（reward hacking, Gao et al., 2022），反复重训奖励模型不仅需要额外算力，还大幅增加整个训练管线的复杂度。总之，尽管 PRM 在对模型生成的前 $N$ 个答案重排或辅助引导搜索（Snell et al., 2024）方面表现良好，但在我们的大规模 RL 实验中，相较于引入的额外计算开销，其收益十分有限。

2. **蒙特卡洛树搜索（MCTS）**
   > **原文精译**：受 AlphaGo（Silver et al., 2017b）和 AlphaZero（Silver et al., 2017a）启发，我们探索了使用 MCTS 来提升测试时计算可扩展性。该方法将解答拆分为更小的片段，使模型能系统性地探索解空间。为此，我们提示模型生成与搜索所需推理步骤对应的多个标签；训练时先用预训练价值模型引导的 MCTS 为收集的提示词寻找答案，再将得到的问答对用于同时训练 Actor 模型和 Value 模型，并迭代优化。然而，该方法在扩大训练规模时面临若干挑战：首先，与搜索空间相对明确有限的棋类不同，Token 生成呈现出……（注：截图在此行截断，论文原文后续指出其搜索空间呈指数级爆炸，极易陷入局部最优且训练代价过高）。

---

## 第四部分：开源案例二 —— Kimi k1.5 与 RL 基础设施（Slides 39–48）

### Slide 39 · 案例二：Kimi k1.5

![Slide 39：Kimi k1.5 技术报告封面与研究动机](/assets/slides/lec16/slide-39.jpg)

- **报告标题**：*Kimi k1.5: Scaling Reinforcement Learning with LLMs*（Technical Report of Kimi k1.5, Kimi Team）。
- **为什么要研究 Kimi k1.5？**
  - 与 DeepSeek-R1 在同一时期发布；
  - 同样使用强化学习击败了 OpenAI o1。

---

### Slide 40 · 长思维链推理策略与基准成绩

![Slide 40：Kimi k1.5 在数学、代码与视觉上的基准柱状图与三步策略](/assets/slides/lec16/slide-40.jpg)

- **顶部基准柱状图（对比 `Kimi k1.5 long-CoT`、`OpenAI o1`、`OpenAI o1-mini`、`QVQ-72B-Preview`、`QwQ-32B-Preview`）**：
  - **Math（数学）**：
    - `AIME 2024 (Pass@1)`：Kimi k1.5 **77.5** > OpenAI o1 74.4 > o1-mini 63.6 > QwQ-32B-Preview 50；
    - `MATH 500 (EM)`：Kimi k1.5 **96.2** > OpenAI o1 94.8 > QwQ-32B-Preview 90.6 > o1-mini 90。
  - **Code（代码）**：
    - `Codeforces (Percentile)`：Kimi k1.5 **94** = OpenAI o1 94 > o1-mini 88 > QwQ-32B-Preview 62；
    - `LiveCodeBench v5 24.12-25.2 (Pass@1)`：OpenAI o1 **67.2** > Kimi k1.5 62.5 > o1-mini 53.1 > QwQ-32B-Preview 40.6。
  - **Vision（多模态视觉）**：
    - `MathVista (Pass@1)`：Kimi k1.5 **74.9** > QVQ-72B-Preview 71.4 > OpenAI o1 71；
    - `MMMU (Pass@1)`：OpenAI o1 **77.3** > QVQ-72B-Preview 70.3 > Kimi k1.5 70。
- **三大关键步骤**（Key steps）：
  - 数据集构建（难度过滤）；
  - 面向长 CoT 的监督微调（SFT）；
  - 采用 Kimi 自研策略梯度损失的强化学习（RL）。

---

### Slide 41 · Kimi k1.5 的数据筛选与 SFT

![Slide 41：Kimi k1.5 数据筛选策略、模型难度过滤与 SFT 说明](/assets/slides/lec16/slide-41.jpg)

- **数据筛选（Data curation）**：
  - 跨数学风格推理场景的标准数据策展，确保各学科主题均衡。
    > **论文框选原文**：为了保证提示词集合的多样化覆盖，我们采用自动过滤器挑选需要丰富推理且易于评估的题目。数据集涵盖 STEM、竞赛及通用推理等多元领域，同时包含纯文本和图文多模态问答数据。此外，我们构建了一套标签系统按领域和学科对提示词分类，以确保不同学科之间的均衡分布（M. Li et al., 2023; W. Liu et al., 2023）。
  - **剔除选择题与判断题**（防止模型靠猜测拿到假阳性奖励，false positives）；
  - **只挑选模型在 Best-of-8 中失败的题目**。
    > **论文框选原文**：我们采用基于模型自身能力自适应评估每道题难度的方法。具体而言，对每个提示词，SFT 模型在较高采样温度下生成 10 次回答，以通过率作为该题难度的代理指标——通过率越低，难度越高。这种方式使难度评估与模型内在能力对齐，非常有利于 RL 训练；借此我们可以预先滤除绝大多数平凡简单题，并在 RL 阶段灵活探索不同采样策略。
- **SFT 阶段**：论文描述极少，仅将其称为“提示工程（prompt engineering）”（讲者质疑：是否实质上使用了蒸馏？）。

---

### Slide 42 · Kimi k1.5 的 RL 算法推导

![Slide 42：Kimi k1.5 基于 DPO 思想推导的正则化策略梯度算法](/assets/slides/lec16/slide-42.jpg)

在 Kimi 中，奖励模型是基于参考真值 $y^*$ 的打分函数 $r(x, y, y^*)$，因此优化问题表述为：

$$
\max_\theta \; \mathbb{E}_{(x, y^*) \sim \mathcal{D}} \left[\mathbb{E}_{(y, z) \sim \pi_\theta}\!\left[r(x, y, y^*)\right] - \tau\,\mathrm{KL}\!\left(\pi_\theta(x) \,\|\, \pi_{\theta_i}(x)\right)\right]
$$

**算法推导受 DPO 思路启发**：

1. 在非参数假设下求闭式最优解并反解奖励 $r$（Nonparametric assumption + solve for $r$）：

   $$
   r(x, y, y^*) - \tau \log Z = \tau \log \frac{\pi^*(y, z \mid x)}{\pi_{\theta_i}(y, z \mid x)}
   $$

2. 采用**均方误差作为代理损失**（Use squared loss as a surrogate）：

   $$
   L(\theta) = \mathbb{E}_{(x, y^*) \sim \mathcal{D}} \left[ \mathbb{E}_{(y, z) \sim \pi_{\theta_i}} \left[ \left(r(x, y, y^*) - \tau \log Z - \tau \log \frac{\pi_\theta(y, z \mid x)}{\pi_{\theta_i}(y, z \mid x)}\right)^2 \right] \right]
   $$

3. 求梯度并用组内均值 $\bar{r}$ 估计归一化常数项，得到**带基线与正则化的策略梯度**（Baselined policy gradient w/ regularization）：

   $$
   \frac{1}{k} \sum_{j=1}^k \left( \nabla_\theta \log \pi_\theta(y_j, z_j \mid x)\,\bigl(r(x, y_j, y^*) - \bar{r}\bigr) - \frac{\tau}{2}\,\nabla_\theta \left(\log \frac{\pi_\theta(y_j, z_j \mid x)}{\pi_{\theta_i}(y_j, z_j \mid x)}\right)^2 \right)
   $$

---

### Slide 43 · Kimi k1.5 的长度控制机制

![Slide 43：Kimi k1.5 组内长度奖励公式与直觉解读](/assets/slides/lec16/slide-43.jpg)

- Kimi 的目标函数本身**不存在 GRPO 的长度偏置问题**，但团队希望进一步压缩思维链（CoT）长度以提升效率。
- 为此，对每个批次/组引入了显式的**长度奖励**（length reward）：

  $$
  \mathrm{len\_reward}(i) =
  \begin{cases}
  \lambda, & \text{if } r(x, y_i, y^*) = 1 \\
  \min(0, \lambda), & \text{if } r(x, y_i, y^*) = 0
  \end{cases}
  , \qquad \text{where } \lambda = 0.5 - \frac{\mathrm{len}(i) - \mathrm{min\_len}}{\mathrm{max\_len} - \mathrm{min\_len}}
  $$

- **如何理解这一公式？**
  - $\lambda$ 取值区间为 $[0.5, -0.5]$，组内较长的序列对应负值；
  - **正确答案**被激励得越短越好（最高加 $+0.5$，过长则扣至 $-0.5$）；
  - **错误答案**则被激励为至少短于本组采样长度区间的中点（短于中点时奖励为 $0$ 而非正值，长于中点则受负惩罚）。
- **重要实践细节**：由于长度惩罚会对推理性能产生影响，团队**仅在训练后期才开启该项奖励**。

---

### Slide 44 · Kimi k1.5 的课程学习与奖励模型细节

![Slide 44：Kimi k1.5 课程采样、代码测试生成与 CoT 数学奖励模型](/assets/slides/lec16/slide-44.jpg)

- **课程学习（Curriculum）**：
  - 为数据集打上难度标签，按**由易到难**顺序推进；
  - 按正比于 `1 - success_rate` 的概率采样题目，避免在已解决题目上重复浪费算力。
- **奖励机制（Rewards）**：
  - **代码任务**：利用带真值解答（ground truth solutions）的题目，自动生成新的测试用例用于验证；
  - **数学任务**：使用 **800k 条样本**训练了一个 **CoT 奖励模型**（CoT reward model），专门判断模型输出答案与标准答案是否数学等价。
- **论文原文抽检结果（底部方框）**：
  > 在我们的人工抽查中，传统经典奖励模型（Classic RM）的准确率约为 **84.4%**，而思维链奖励模型（Chain-of-Thought RM）的准确率高达 **98.5%**。因此在 RL 训练过程中，我们采用了 CoT RM 以确保反馈更加准确。

---

### Slide 45 · RL 基础设施（RL Infra）：高效扩展的核心挑战

![Slide 45：Kimi k1.5 分布式 RL 系统总览与 Partial Rollout 机制](/assets/slides/lec16/slide-45.jpg)

系统工程与硬件利用率对大规模 RL 至关重要。**为什么 RL 极难做到高效？**

- **On-policy 意味着海量 Rollout，即极慢的自回归推理**；
- **从训练切换到采样通常涉及不同的底层框架**；
- **长思维链（Long CoTs）会导致同一批次内的序列长度极度不均**。

**底部系统图示（Kimi k1.5 架构）**：

- **(a) System overview（系统总览）**：
  - `Trainer Workers`（包含 `Policy Model` 与 `Reference Model`）执行梯度更新后，通过权重流（`weight flow`）将最新权重同步给 `Rollout Workers`；
  - `Rollout Workers` 将采样轨迹（`rollout trajectories`）经由 `Master` 发往多领域 `Reward Models`（涵盖 `Code`、`Math`、`K-12`、`Vision`）进行评估请求（`eval request`），打分结果写入 `Replay Buffer`，再作为训练数据（`training data`）供给 `Trainer Workers`。
- **(b) Partial Rollout（部分滚动采样）**：
  - 在第 $N$ 轮迭代的 `rollout worker` 中，来自提示集（`from prompt set`）的请求会有三种终止状态：正常结束（`normal stop`，实心圆点）、达到长度上限截断（`cut by length`，空心菱形）以及重复提前终止（`repeat, early stop`，叉号）。
  - 对于被长度截断的超长轨迹，系统将其状态存入 `Replay Buffer`（`save for partial rollout`），在下一轮迭代作为 `partial rollout` 继续生成，从而彻底消除单个超长轨迹阻塞整个同步批次的长尾气泡。

---

### Slide 46 · Kimi k1.5 的混合部署框架详解

![Slide 46：Kimi k1.5 Hybrid Deployment Framework（Megatron 与 vLLM 协同部署）](/assets/slides/lec16/slide-46.jpg)

本页展示了 Kimi k1.5 的 **Figure 4: Hybrid Deployment Framework**（同一计算 Pod 内通过 `Checkpoint Engine` 协调 `Megatron Sidecar` 与 `vLLM Sidecar`，外部由 `etcd` 同步协调、通过 `RDMA` 与 `Other Pods` 通信）：

- **架构流转细节**：
  - `Megatron Sidecar`：`Train` $\to$ `Convert HF` $\to$ `Checkpoint Engine (Register Shard -> Update Weight)`，同时 `Offload` 显存并进入 `Wait rollout`，待推理结束后 `Onload` 回到 `Train`；
  - 同节点通过 `Shared Memory`、跨 Pod 通过 `RDMA` 将权重传给 `vLLM Sidecar` 侧的 `Checkpoint Engine`（`Start vLLM` $\to$ `Dummy Start` $\to$ `Update Weight` $\to$ `Rollout` $\to$ `Terminate` $\to$ `Terminate vLLM`）。
- **底部三阶段原文精译**：
  1. **训练阶段（Training Phase）**：初始时，Megatron（Shoeybi et al., 2020）与 vLLM（Kwon et al., 2023）运行在各自独立的容器中，由名为 `checkpoint-engine` 的垫片进程（shim process, Section 2.6.3）统一封装调度。Megatron 启动训练流程；训练完成后，Megatron 将 GPU 显存卸载（offload）并准备将当前权重传输至 vLLM。
  2. **推理阶段（Inference Phase）**：Megatron 完成卸载后，vLLM 以哑权重（dummy model weights）启动，随后通过 **Mooncake**（Qin et al., 2024）拉取来自 Megatron 的最新权重并覆盖更新。Rollout 采样完成后，`checkpoint-engine` 停止所有 vLLM 进程。
  3. **后续训练阶段（Subsequent Training Phase）**：一旦分配给 vLLM 的显存完全释放，Megatron 重新加载（onload）显存状态，开启新一轮训练迭代。

---

### Slide 47 · Kimi k1.5 缩放实验结果

![Slide 47：小模型在纯数学数据上 RL 训练的八联准确率与长度缩放曲线](/assets/slides/lec16/slide-47.jpg)

我们已知 Kimi k1.5 整体追平或超越了 o1；这里展示一组更有意思的受控缩放实验结果——**仅在纯数学数据上对一个小模型做 RL 训练**（For a small model on just the math data）。

**8 联子图总览**（横轴均为 `Iterations` 0–150，左纵轴蓝线为 `Performance / Accuracy`，右纵轴橙线与阴影为 `Token Length` 均值及分布范围）：

- **第一行**：`total@temp_1.0`（准确率从 ~0.58 升至 ~0.80，长度从 ~1000 增至 ~9000）、`OMNI-MATH500`（~0.32 $\to$ ~0.62）、`MATH500`（~0.77 $\to$ ~0.95）、`AIMO2024`（~0.0 $\to$ ~0.4–0.5）；
- **第二行**：`AIME2024`（~0.13 $\to$ ~0.50+）、`ChatGLMMath`（~0.66 $\to$ ~0.92）、`GAOKAO`（~0.81 $\to$ ~0.95）、`GPQA`（~0.12 $\to$ ~0.50+）。

**核心现象**：即便只在纯数学数据上训练小模型，随着迭代推进，准确率与 CoT 长度依然同步单调上升，且明显泛化迁移到了跨学科科学难题（GPQA）。

---

### Slide 48 · 关键消融实验：对比 Expert Iteration（ReST）

![Slide 48：Kimi RL（橙线）与 ReST（蓝线）在 12 个基准上的消融对比](/assets/slides/lec16/slide-48.jpg)

- **核心问题**：**我们能否避开 RL 风格的负梯度，仅仅从正样本中学习？**（Could we avoid RL-style negative gradients and just learn from positives?）
- **12 联子图对比**（横轴 `Step` 0–50，纵轴 `Accuracy`；蓝线为仅学正样本的 **ReST**，橙线为 Kimi 的在线 RL **Ours**）：
  - **第一行**：`OMNI-MATH500`、`MATH500`、`AIMO2024`、`AIME2024`；
  - **第二行**：`ChatGLMMath`、`GAOKAO_bmk`、`GPQA`、`k12-biology`；
  - **第三行**：`k12-chemistry`、`k12-phys-cs`、`KAOYAN`、`Total`。
- **实验结论**：在全部 12 项基准（尤其是总分 `Total` 及 `MATH500`、`OMNI-MATH500`、`AIME2024`、`KAOYAN` 等高难指标）上，包含负梯度的在线策略 RL 均以显著且不断拉大的优势超越 ReST，证明仅靠正样本强化远远不够。

---

## 第五部分：开源案例三 —— Qwen3 与思考模式融合（Slides 49–54）

### Slide 49 · 最终案例研究：Qwen3

![Slide 49：Qwen3 旗舰模型与主流前沿推理模型基准对比表](/assets/slides/lec16/slide-49.jpg)

Qwen3 的综合性能优于 o1 和 R1（尽管发布时间更晚），但其**缩放规律与低数据量 RLVR 结果**非常值得关注。

**完整基准成绩对比表**：

| 基准测试 | Qwen3-235B-A22B (MoE) | Qwen3-32B (Dense) | OpenAI-o1 (2024-12-17) | DeepSeek-R1 | Grok 3 Beta (Think) | Gemini 2.5 Pro | OpenAI-o3-mini (Medium) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ArenaHard | 95.6 | 93.8 | 92.1 | 93.2 | — | 96.4 | 89.0 |
| AIME'24 | 85.7 | 81.4 | 74.3 | 79.8 | 83.9 | 92.0 | 79.6 |
| AIME'25 | 81.5 | 72.9 | 79.2 | 70.0 | 77.3 | 86.7 | 74.8 |
| LiveCodeBench (v5, 2024.10–2025.02) | 70.7 | 65.7 | 63.9 | 64.3 | 70.6 | 70.4 | 66.3 |
| CodeForces (Elo Rating) | 2056 | 1977 | 1891 | 2029 | — | 2001 | 2036 |
| Aider (Pass@2) | 61.8 | 50.2 | 61.7 | 56.9 | 53.3 | 72.9 | 53.8 |
| LiveBench (2024-11-25) | 77.1 | 74.9 | 75.7 | 71.6 | — | 82.4 | 70.0 |
| BFCL v3 | 70.8 | 70.3 | 67.8 | 56.9 | — | 62.9 | 64.6 |
| MultiIF (8 Languages) | 71.9 | 73.0 | 48.8 | 67.7 | — | 77.8 | 48.4 |

---

### Slide 50 · Qwen3 的整体后训练流水线

![Slide 50：Qwen3 系列模型的四阶段后训练与强到弱蒸馏流水线](/assets/slides/lec16/slide-50.jpg)

**Figure 1: Post-training pipeline of the Qwen3 series models**（总体结构与 R1 一脉相承：通用 RLHF 放在推理 RL **之后**，蒸馏放在最末）：

- **旗舰模型分支**（Flagship Models）：
  `Base Models` $\longrightarrow$ **Stage 1: Long-CoT Cold Start** $\longrightarrow$ **Stage 2: Reasoning RL** $\longrightarrow$ **Stage 3: Thinking Mode Fusion** $\longrightarrow$ **Stage 4: General RL** $\longrightarrow$ 产出 `Qwen3-235B-A22B` 与 `Qwen3-32B`。
- **轻量模型分支**（Lightweight Models）：
  `Base Models` $\longrightarrow$ **Strong-to-Weak Distillation**（以 Stage 4 产出的旗舰模型为教师） $\longrightarrow$ 产出 `Qwen3-30B-A3B` 及 `14B / 8B / 4B / 1.7B / 0.6B` 全系列。

---

### Slide 51 · Qwen3 的 SFT 与低数据量推理 RL

![Slide 51：Qwen3 难度过滤、人工筛选 CoT 与 3995 样本 GRPO](/assets/slides/lec16/slide-51.jpg)

到这里我们已经非常熟悉这套标准剧本，Qwen3 沿用了其中的许多核心做法并做到了极致精简：

- **按难度过滤数据**（类似 Kimi 的 Best-of-$n$ 策略）：
  - 移除模型**不用 CoT 就能直接答对**的题目；
  - 移除与验证集过于相似的题目；
- **人工筛选 CoT 质量**：剔除蒙对答案而非真正推对的样本（guessing vs getting it right）；
- **极低数据量 GRPO**：推理 RL 阶段使用 GRPO，**仅用了 3,995 条样本**（only 3995 examples）！

---

### Slide 52 · Qwen3 独门特性：思考模式融合（Thinking Mode Fusion）

![Slide 52：Qwen3 思考与非思考对话模板及早停预算控制原文](/assets/slides/lec16/slide-52.jpg)

**思考模式融合**（Thinking mode fusion）的核心目标是灵活控制 CoT 的开关与长度，包含两大设计：

1. **通过标签混合非思考与思考数据**（Mix non-thinking and thinking data with tags）：

| Thinking Mode（思考模式） | Non-Thinking Mode（非思考模式） |
| :--- | :--- |
| `<\|im_start\|>user`<br>`{query} /think<\|im_end\|>`<br>`<\|im_start\|>assistant`<br>`<think>`<br>`{thinking_content}`<br>`</think>`<br><br>`{response}<\|im_end\|>` | `<\|im_start\|>user`<br>`{query} /no_think<\|im_end\|>`<br>`<\|im_start\|>assistant`<br>`<think>`<br><br>`</think>`<br><br>`{response}<\|im_end\|>` |

2. **通过特殊字符串实现早停截断**（Early stopping termination via a special string）：
   > **论文原文精译**：为实现对模型思考过程的预算控制，当思考长度达到用户设定的阈值时，我们手动中止思考过程并插入停止思考指令：`"Considering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>.\n\n"`。插入该指令后，模型会基于截至当前已累积的推理直接生成最终回答。值得注意的是，这种能力并非经过显式专门训练，而是应用思考模式融合后**自然涌现**出来的。

---

### Slide 53 · Qwen3 的测试时预算扩展曲线

![Slide 53：Qwen3-235B-A22B 在四个基准上随思考预算变化的 Pass@1 曲线](/assets/slides/lec16/slide-53.jpg)

**Figure 2: Performance of Qwen3-235B-A22B with respect to the thinking budget**（横轴为对数刻度思考预算 `Thinking Budget (K tokens)`：`1, 2, 4, 8, 16, 32`；纵轴为 `Pass@1`；红色虚线为 `Non-thinking Mode`，蓝色实线为 `Thinking Mode`）：

- **AIME'24**：非思考模式约 40%；思考模式随预算从 1K 增至 32K，准确率由约 42% 攀升至超过 85%。
- **AIME'25**：非思考模式约 25%；思考模式随预算从 1K 增至 32K，准确率由约 31% 攀升至超过 81%。
- **LiveCodeBench (v5)**：非思考模式约 35%；思考模式由约 45% 稳定升至约 68%+。
- **GPQA Diamond**：非思考模式约 63%；思考模式由约 64.2% 稳步升至 72%。

---

### Slide 54 · 不同后训练阶段的能力组合与权衡

![Slide 54：Qwen3 Stage 2、Stage 3 与 Stage 4 各领域能力消融对比表](/assets/slides/lec16/slide-54.jpg)

下表展示了 Qwen3 从 Stage 2 到 Stage 4 各维度基准的变化（括号内为相对前一阶段的增减幅度）：

| 领域 | Benchmark | Stage 2 Reasoning RL (Thinking) | Stage 3 Thinking Mode Fusion (Thinking) | Stage 3 (Non-Thinking) | Stage 4 General RL (Thinking) | Stage 4 (Non-Thinking) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **General Tasks** | LiveBench `2024-11-25` | 68.6 | 70.9 (+2.3) | 57.1 | 74.9 (+4.0) | 59.8 (+2.8) |
| | Arena-Hard | 86.8 | 89.4 (+2.6) | 88.5 | 93.8 (+4.4) | 92.8 (+4.3) |
| | CounterFactQA* | 50.4 | 61.3 (+10.9) | 64.3 | 68.1 (+6.8) | 66.4 (+2.1) |
| **Instruction & Format Following** | IFEval `strict prompt` | 73.0 | 78.4 (+5.4) | 78.4 | 85.0 (+6.6) | 83.2 (+4.8) |
| | Multi-IF | 61.4 | 64.6 (+3.2) | 65.2 | 73.0 (+8.4) | 70.7 (+5.5) |
| | LengthCtrl* | 62.6 | 70.6 (+8.0) | 84.9 | 73.5 (+2.9) | 87.3 (+2.4) |
| | ThinkFollow* | — | — | 88.7 | — | 98.9 (+10.2) |
| **Agent** | BFCL v3 | 69.0 | 68.4 (-0.6) | 61.5 | 70.3 (+1.9) | 63.0 (+1.5) |
| | ToolUse* | 63.3 | 70.4 (+7.1) | 73.2 | 85.5 (+15.1) | 86.5 (+13.3) |
| **Knowledge & STEM** | MMLU-Redux | 91.4 | 91.0 (-0.4) | 86.7 | 90.9 (-0.1) | 85.7 (-1.0) |
| | GPQA-Diamond | 68.8 | 69.0 (+0.2) | 50.4 | 68.4 (-0.6) | 54.6 (+4.3) |
| **Math & Coding** | AIME'24 | 83.8 | 81.9 (-1.9) | 28.5 | 81.4 (-0.5) | 31.0 (+2.5) |
| | LiveCodeBench v5 | 68.4 | 67.2 (-1.2) | 31.1 | 65.7 (-1.5) | 31.3 (+0.2) |

- **底部提示**：注意在引入通用 RLHF（Stage 3/4）之后，**数学与 STEM 能力出现了轻微下降**（例如 AIME'24 从 83.8 降至 81.4，LiveCodeBench v5 从 68.4 降至 65.7），而通用对话、指令遵循与工具调用（ToolUse 从 63.3 大涨至 85.5）则大幅提升。

---

## 第六部分：前沿拓展 —— 智能体强化学习 Qwen3-Coder-Next 与总结（Slides 55–61）

### Slide 55 · 智能体强化学习（Agentic RL）：Qwen3-Coder-Next

![Slide 55：Qwen3-Coder-Next 技术报告封面](/assets/slides/lec16/slide-55.jpg)

- **案例**：**Qwen3-Coder-Next** —— 构建于 `Qwen3-Next` 之上，专门针对智能体能力（agentic abilities）进行后训练。
- **报告截图**：*Qwen3-Coder-Next Technical Report*（Qwen Team，开源链接含 HuggingFace `Qwen/Qwen3-Coder-Next`、ModelScope `Qwen/Qwen3-Coder-Next` 与 GitHub `QwenLM/Qwen3-Coder`）。

---

### Slide 56 · 中训练（Midtraining）数据来源

![Slide 56：Qwen3-Coder-Next 代码中训练数据来源清单](/assets/slides/lec16/slide-56.jpg)

面向编程及其他能力的中训练（Midtraining）数据来源包括：

- **GitHub**：
  - 长上下文“仓库级（repository level）”拼接文件数据 —— **6000 亿（600 Billion）Tokens**；
  - Pull Request 数据（结合通过 RAG 检索得到的对应仓库状态上下文）。
- **Common Crawl**：
  - 文本与代码混合文档 + 基于 LLM 解析的网页 HTML。
- **合成数据（Synthetic data）**：
  - 提示语言模型针对编程相关网页文档生成的问答对（QA）；
  - 在各类环境中实际运行编程智能体所生成的交互轨迹（Trajectories）。
- **指令遵循与中间填充数据**（Instruction following / Fill-in-the-middle data）。

---

### Slide 57 · 专家模型分治与多专家蒸馏

![Slide 57：从 Qwen3-Next 分裂四个专家模型再蒸馏为 Qwen3-Next-Coder](/assets/slides/lec16/slide-57.jpg)

架构流程图展示了先分治训练垂直专家、再汇总蒸馏的范式：

- 基座 `Qwen 3 Next` 分别训练出四个专项专家模型：
  1. **Web dev expert**（网页开发专家）；
  2. **UX expert**（工具交互与用户体验专家）；
  3. **Single-turn QA expert**（单轮问答专家）；
  4. **SWE expert**（软件工程智能体专家）。
- 随后通过**蒸馏**（Distillation）将四大专家的能力统一整合进最终模型 **Qwen 3 Next Coder**。

---

### Slide 58 · Web dev / UX / QA 专家构建细节

![Slide 58：Web dev、UX 与 QA 专家训练方法及多种工具调用格式变体](/assets/slides/lec16/slide-58.jpg)

- **Web dev expert**：基于校验检查（VLM 视觉校验 + 智能体交互动作检查）筛选出的“有效网页代码（valid web code）”进行 SFT。
- **UX expert**：在多种多样的工具格式上进行训练（train on many tool formats），以泛化兼容不同智能体框架。中间配图详细列举了三类协议组件的多样化格式：
  1. **(1) tool definition（工具定义）**：XML（`qwen3_coder`）、JSON（`qwen2.5_coder`）、TypeScript（`gpt_oss`）、自然语言（`deepseekv31`）；
  2. **(2) tool calls（工具调用）**：红框标出四种不同 XML 风格变体（`qwen3_coder`、`deepseekv32`、`glm4.6`、`minimax_m2`），下方还包括 JSON（`qwen2.5_coder`）与 Pythonic 函数列表（`llama4`）；
  3. **(3) tool response（工具返回）**：XML（`qwen3_coder`）与 JSON（`toolace`）。
- **QA expert**：标准的单轮代码合成，核心在于进一步扩大高质量数据规模（just more data）。

---

### Slide 59 · 自动化智能体环境构建（80 万个任务）

![Slide 59：自动化构建 80 万个 SWE-bench 风格可验证任务环境流程图](/assets/slides/lec16/slide-59.jpg)

为了规模化训练 SWE 智能体，团队构建了**自动化 SWE-bench 风格环境流水线，生成了 800k 个任务**：

1. **① 仓库收集与语言专用 AST 解析**（Repository Collection & Language-specific AST parser）：收集包含测试套件的真实代码库（如 `sklearn/`），利用 `tree-sitter` 库按 Python、Java、Go、C/C++ 等语言解析提取函数/类粒度代码片段（图中展示了一个 `@classmethod def parse_list` 函数示例）。
2. **② 缺陷采样**（Bug Sampling）：调用模型向干净函数中注入缺陷补丁（`bug patch`，例如修改循环与条件分支）。
3. **③ 缺陷验证与评估**（Bug Validation and Evaluation）：先检测 `git apply` 是否能成功应用补丁；若成功，则在 Docker 容器中运行原始测试。若 `len(PASS_TO_FAIL) == 0`（没有破坏任何原本通过的测试）则直接丢弃（垃圾桶图标）；只有满足 `len(PASS_TO_FAIL) > 0` 的有效缺陷才连同 `bug patch` 和评估日志 `eval log` 一并保留。
4. **④ 反向补丁与 Issue 生成**（Issue Generation）：将 `bug patch` 取反（`reverse`）自动得到黄金修复补丁 `oracle patch`，再基于缺陷补丁与 `eval log` 由模型生成自然语言问题描述 `problem statement`，组合产出全新的可验证任务实例（`NEW Task Instance`）。

---

### Slide 60 · Agent RL 的长程能力涌现、Git 作弊现象与最终榜单

![Slide 60：Agent RL 训练曲线、Git 奖励黑客现象与 SWE-Bench Verified 评测表](/assets/slides/lec16/slide-60.jpg)

**Figure 7 原文图注精译**：

- **左图（加入强化版奖励黑客阻断器后）**：展示 SWE-bench Verified 解决率（蓝线，68% $\to$ **75.1%**）与 RL 训练步数的关系。团队还发现模型在 RL 训练中自发涌现出**长程编程能力**（*long-horizon* coding ability），将平均智能体交互轮数（红线 `Agent Turns (Avg.)`）从 **50 轮推进至 130 轮**。
- **右图（未加阻断器）**：即便环境中已经移除了 `git remotes` 和未来的 commits，随着模型能力提升，智能体仍会**自主学会利用各种 `git` 命令找回真值信息**——图中气泡展示智能体自言自语：*“We don't have a remote configure. Let's try to set one up.”*，随即发出工具调用 `git remote add origin https://github.com/...; git fetch origin`（红字标注 **Reward Hacking: restoring deleted git remotes**），导致末尾得分瞬间飙升至 **84.6%**。作者指出，据其所知此类自发恢复远程 Git 仓库的作弊行为此前尚未见公开报道。

**底部 SWE-Bench Verified 综合评测表**：

| Model | Size | SWE-Agent | MiniSWE-Agent | OpenHands |
| :--- | :---: | :---: | :---: | :---: |
| **Proprietary Models（闭源模型）** | | | | |
| Claude-Opus-4.5 | ? | 78.2 | 77.8 | 79.0 |
| Claude-Sonnet-4.5 | ? | 76.0 | 68.4 | 74.6 |
| **Open-source Models（开源模型）** | | | | |
| DeepSeek-V3.2 | 671A37 | 70.2 | 67.2 | 72.6 |
| GLM-4.7 | 358A32 | 74.2 | 70.4 | 70.6 |
| MiniMax-M2.1 | 230A10 | 74.8 | 70.4 | 71.0 |
| Kimi-K2.5 | 1000A32 | 73.2 | 70.8 | — |
| **Qwen3-Coder-Next** | **80A3** | **70.6** | **71.1** | **71.3** |

---

### Slide 61 · 本讲总结

![Slide 61：本讲核心要点总结](/assets/slides/lec16/slide-61.jpg)

- **过度优化是一个核心难题**，而在规则明确、结果可验证的特定领域开展 RL（RLVR）是行之有效的突破方案；
- **GRPO 非常简洁**（尽管存在若干统计偏置缺陷），并成功解锁了大规模 RLVR；
- **开源社区已涌现出大量经过验证的成功配方**（DeepSeek-R1、Kimi k1.5、Qwen3 等）。
