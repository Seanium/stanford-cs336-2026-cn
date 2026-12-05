---
title: L15–L16：中/后训练（SFT/RLHF/DPO）与推理 RLVR
---

预训练（Pre-training）赋予语言模型广泛的知识覆盖与统计先验，但仅凭下一个 token 预测（Next-Token Prediction）得到的基座模型（Base Model，如 GPT-3、DeepSeek-V3-Base、OLMo-2-1B）本质上只是互联网文本分布的续写器，并不能可靠地充当遵循指令、诚实安全、具备深度推理能力的助手。**Lecture 15** 与 **Lecture 16**（由 Tatsu Hashimoto 主讲）系统拆解了预训练之后的完整演进链路：**中训练（Mid-training）→ 监督微调（SFT）→ 基于人类反馈的强化学习与偏好优化（RLHF / PPO / DPO）→ 基于可验证奖励的推理强化学习（RLVR / GRPO / Dr. GRPO / DAPO / Agentic RL）**，并直接衔接课程的 **Assignment 5（Alignment & Reasoning RL）**。

---

## 一、从基座模型到助手与推理模型：预训练之后的范式演进

在课程前十四讲中，我们完成了从分词、Transformer/MoE 架构、GPU 核函数、多维并行、Scaling Laws 到预训练数据工程的完整技术栈——这能够将模型带到 GPT-3 级别的基座能力。然而，实际部署要求模型具备更精细、更可控的输出行为（Tighter Control over LM Output）：

1. **分布失配（Distribution Mismatch）**：互联网预训练语料虽然极具扩展性，但“高覆盖（Coverage）”的文档续写分布并不等于用户期望的“高精确度（Precision）”问答、指令遵循或逐步推理分布。
2. **公开信息的不对称性**：正如 Lecture 15 所提示，ChatGPT 之前的早期文献公开了极其详尽的对齐工程细节——例如 Stiennon et al. (2020) 的摘要 RLHF 论文与 Bai et al. (2022) 的 Anthropic HH 论文公开了完整的人工标注指南与安全流程；但在现代前沿模型时代，闭源实验室将后训练数据配方视为核心机密，而许多开源项目大量依赖前沿模型蒸馏（Distillation），使得系统化理解后训练机制尤为重要。
3. **两阶段到多阶段的演进**：
   - **经典对齐管线（InstructGPT, Ouyang et al. 2022）**：模仿学习（SFT）→ 奖励模型拟合（RM）→ 策略优化（PPO），将基座模型推进到 GPT-3.5 级别的通用对话助手。
   - **现代推理与智能体管线（o1 / DeepSeek-R1 / Kimi k1.5 / Qwen 3）**：中训练退火注入长上下文与代码/数学分布 → 冷启动长思维链（Long CoT）SFT → 基于可验证奖励的强化学习（RLVR）→ 通用 SFT/RLHF 融合与小模型蒸馏。

### 1.1 中训练（Mid-training / Two-Phase Training）与退火

如果直接用海量指令微调数据在基座模型上做 SFT，模型容易出现**灾难性遗忘（Catastrophic Forgetting）**，损失预训练习得的通用语言建模能力。工业界日益普及的解法是**中训练（Mid-training，又称两阶段预训练或 Annealing 退火阶段）**——这一配方在 MiniCPM、JetMoE、OLMo 2 及 Qwen 3 中被广泛采用并公开：

1. **第一阶段（Pre-training）**：在大规模通用网页语料上以常规学习率调度完成主体预训练。
2. **第二阶段（Mid-training / Annealing）**：在学习率退火（Decay）阶段，将高质量网页、长上下文代码仓库、STEM 论文、合成数学推理题以及指令微调格式数据按高比例混入预训练流，继续以标准自回归语言建模目标训练数百亿至数千亿 token。
3. **第三阶段（Post-training SFT）**：再执行一轮体量更小、学习率更低、针对对话格式与交互行为的精调。

以 **Assignment 5** 使用的基座模型 `OLMo-2-0425-1B` 为例，它在总计 4T tokens 的训练中，后期专门在中训练语料 **Dolmino-mix-1124** 上进行退火——将约 50% 的高质量 DCLM 过滤网页与约 50% 的指令数据（FLAN）、学术论文（peS2o）、维基百科、Stack Exchange 问答及合成数学/代码语料混合。类似地，**Qwen 3 Coder Next** 在中训练阶段专门引入了 600B tokens 的 GitHub 仓库级拼接长上下文数据、带 RAG 仓库状态的 Pull Request 数据、Common Crawl 文本+代码联合解析数据，以及编程智能体（Coding Agent）在真实环境中运行产生的合成轨迹（Trajectories）与 Fill-in-the-Middle（FIM）数据。

![OLMo 2 中训练语料 Dolmino-mix-1124 组成：包含 832.6B 高质量网页、FLAN 指令、学术论文与问答子集，以及 10.7B 合成数学与代码子集](/assets/images/olmo2-dolmino.png)

---

## 二、监督微调（SFT）：数据演进、风格偏差、事实性与安全

监督微调（Supervised Fine-Tuning, SFT）本质上是**模仿学习（Imitation Learning）**：给定参考分布 $p^*(y \mid x)$ 的示范样本 $(x, y)$，通过最小化条件负对数似然（交叉熵损失）拟合 $\hat{p}_\theta(y \mid x) \approx p^*(y \mid x)$。

### 2.1 开源指令数据的演进脉络

Lecture 15 梳理了开源社区 SFT 数据集的代际演进，清晰反映出关注重心从“学术 NLP 任务模板”向“长回复对话、精细指令遵循与工具调用（Tool Use）”的迁移：

| 演进阶段 | 代表数据集 | 核心构建方式与内容特征 |
| :--- | :--- | :--- |
| **NLP 任务模板聚合** | **FLAN / FLAN v2** | 将摘要、分类、邮件标题生成、结构化转文本等传统 NLP 基准改写为指令模板；数据准确但回复极短（如单个词 `Business`），缺乏对话感（Chattiness） |
| **模型自举与蒸馏** | **Self-Instruct / Alpaca** | 利用少量种子任务提示强模型自动生成指令与回复（如 52K 条 Alpaca 数据），风格条理清晰但知识深度有限 |
| **真实用户对话与众包** | **ShareGPT / Vicuna / OpenAssistant (OASST) / WildChat** | 收集真实人类与模型（如 GPT-4）或众包标注者的多轮对话；OASST 等包含详尽解释与学术文献引用 |
| **复杂度演化与大规模合成** | **WizardLM / Tülu 3** | 通过指令复杂度改写（Evol-Instruct）、角色画像合成（Persona Math/Python/IF）与严格去污构建百万级混合配方 |
| **智能体与工具调用** | **Nemotron-SFT-OpenCode-v1** | 将 SFT 重心转向函数调用（`tool_calls`）、技能检索（`skill`）、任务清单规划（`todowrite`）与遵循 `AGENTS.md` 规范的多步代码智能体交互 |

以 AllenAI 的 **Tülu 3** 为例，其公开的 SFT 配方（共 939,344 条提示）与 DPO 配方（共 425,145 条提示）清晰展示了现代通用后训练的多维数据配比：涵盖通用对话（WildChat GPT-4 子集 100k、No Robots、OpenAssistant）、知识召回（FLAN v2、SciRIFF、TableGPT）、数学推理（Tülu 3 Persona MATH/GSM/Algebra、OpenMathInstruct 2、NuminaMath-TIR）、代码（Persona Python、Evol CodeAlpaca）、安全拒答与防越狱（CoCoNot、WildJailbreak、WildGuardMix）、多语言（Aya）以及精确指令遵循（Persona IF）。

![Tülu 3 完整后训练数据配方：展示了 SFT（939,344 条）与 DPO（425,145 条）在通用对话、知识召回、数学推理、代码、安全拒答、多语言与精确指令遵循七大维度上的精确配比](/assets/images/tulu.png)

### 2.2 风格差异、长度偏差与知识幻觉

对比不同 SFT 数据集对模型的影响，Lecture 15 强调了三个容易被忽视的实证规律：

1. **风格与长度主导偏好评测（Style & Length Bias）**：不同 SFT 数据集在回复长度、项目符号（Bullet Points）和措辞礼貌度上差异极大（Wang et al., 2023）。在人类偏好与 GPT-4 自动评测（如 AlpacaEval）中，存在极其显著的**长度偏差（Length Bias）**——冗长、分点详尽的回复往往获得更高的原始胜率（Dubois et al., 2023），尽管这些风格变化对 MMLU 等客观知识基准几乎没有实质影响。这也是 AlpacaEval 2.0 必须引入**长度受控胜率（Length-Controlled Win Rate, LC Win Rate）**的原因。

![AlpacaEval 2.0 排行榜对比原始胜率（Win Rate）与长度受控胜率（LC Win Rate）：可以看到模型回复长度对自动裁判胜率产生显著偏移，例如 Yi-Large Preview 原始胜率 57.5% 在长度控制后降为 51.9%](/assets/images/alpacaeval-leaderboard.png)

2. **知识提取与“未知事实微调导致幻觉”（Knowledge Extraction & Hallucination）**：
   考虑 OpenAssistant 中的一条样本：用户要求解释经济学中的“买方垄断（Monopsony）”并引用相关研究，参考回复末尾给出了具体文献 `Bivens, J., & Mishel, L. (2013)...`。这条样本实际上同时在教模型两件事：（1）记住这篇特定论文的事实；（2）当用户要求引用文献时就输出看似规范的引用格式。
   Schulman (2023) 与 Gekhman et al. (2023) 的研究表明：**用基座模型在预训练中并未掌握的“长尾新事实”进行 SFT，反而会显著加剧模型幻觉**。因为模型在没有内部知识支撑时，依然学会了自信地编造符合格式的答案或虚假文献引用。由此得出 SFT 数据的核心工程原则：
   - SFT 最擅长的是**提取与激活预训练已具备的能力和风格（Elicitation）**，而非向模型强行灌输长尾新知识；
   - 即使数据本身在事实上完全正确，盲目加入超出基座知识边界的样本也可能损害校准性与真实性；
   - 真正解决知识边界上的诚实性问题，往往需要强化学习式的正确性/不确定性反馈。

3. **安全微调与“小数据杠杆效应”（Safety SFT & LIMA 现象）**：
   部署到终端用户的语言模型面临虚假信息（Misinformation，Goldstein et al. 2023）、诈骗与垃圾邮件（Scams/Spam，Kang et al. 2023）以及有害指导等风险。公开细节（如 Llama 2 安全管线）表明，核心做法是从真实用户交互中提取高风险场景，构造带有合理拒答或安全引导的示范。实证结果令人惊讶：**仅使用约 500 条高质量安全示范样本，配合约 500 条 Alpaca 风格通用指令样本，即可在仇恨言论与 Anthropic HH 安全基准上获得大幅跃升**（Llama 2 总安全 SFT 样本亦仅为数千条量级）。这与 LIMA 的发现一致：少量精准数据即可重塑格式、风格与安全边界，但覆盖复杂指令与长尾能力仍需数据规模化。

### 2.3 SFT 工程实现：对话模板、Loss Masking 与梯度累积

在具体训练实现中，SFT 需要处理两个核心工程细节：

- **对话模板与 Loss Masking**：将 `(prompt, response)` 拼接为单一序列后，标准做法是构造 `response_mask`，**仅在助手回复（response）对应的标签位置计算交叉熵损失，将提示词（prompt）与填充（padding）位置屏蔽为 0**（或在 Packed SFT 中将多个样本用 EOS 拼接并切分为固定 `seq_length` 块以最大化 GPU 利用率，见 Assignment 5 Supplement）。注意在 tokenize 阶段应将 prompt 与 response 分别编码后再拼接，避免 BPE 跨边界合并导致切片错位。
- **BF16 + FlashAttention-2 + 梯度累积（Gradient Accumulation）**：以 Assignment 5 Supplement 微调 Llama 3.1 8B 为例（上下文 512、有效 batch size 32、学习率 `2e-5`、3% 线性 warmup + 余弦退火、weight decay `0.1`、梯度裁剪 `1.0`），单卡显存无法容纳大有效批次，因此需将批次拆分为 $k$ 个 microbatch，并将每个 microbatch 的损失除以 $k$ 后依次反向传播，累积完整梯度后再执行一次 `optimizer.step()`。

```python
import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizer

def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizer,
) -> dict[str, torch.Tensor]:
    """分别对 prompt 和 output 分词并拼接，构造与 shifted labels 对齐的 response_mask。"""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    full_ids_list, prompt_lens = [], []
    for p, o in zip(prompt_strs, output_strs):
        p_ids = tokenizer.encode(p, add_special_tokens=False)
        o_ids = tokenizer.encode(o, add_special_tokens=False)
        full_ids_list.append(p_ids + o_ids)
        prompt_lens.append(len(p_ids))

    max_len = max(len(ids) for ids in full_ids_list)
    batch_size = len(full_ids_list)
    input_ids = torch.full((batch_size, max_len - 1), pad_id, dtype=torch.long)
    labels = torch.full((batch_size, max_len - 1), pad_id, dtype=torch.long)
    response_mask = torch.zeros((batch_size, max_len - 1), dtype=torch.bool)

    for i, (ids, p_len) in enumerate(zip(full_ids_list, prompt_lens)):
        seq_len = len(ids)
        t = torch.tensor(ids, dtype=torch.long)
        input_ids[i, : seq_len - 1] = t[:-1]
        labels[i, : seq_len - 1] = t[1:]
        # labels[j] 对应原始序列中的第 j+1 个 token；当 j+1 >= p_len 时属于 response
        start = max(p_len - 1, 0)
        end = seq_len - 1
        if end > start:
            response_mask[i, start:end] = True

    return {"input_ids": input_ids, "labels": labels, "response_mask": response_mask}


def masked_sft_loss(logits: torch.Tensor, labels: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """仅对 response_mask == True 的 token 计算平均交叉熵损失。"""
    log_probs = F.log_softmax(logits, dim=-1)
    token_nll = -log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    masked_nll = token_nll * response_mask.to(token_nll.dtype)
    return masked_nll.sum() / response_mask.sum().clamp_min(1)
```

---

## 三、从模仿到优化：RLHF、奖励模型、PPO 与 DPO

### 3.1 为什么 SFT 不够？生成器-验证器鸿沟（G-V Gap）

SFT 将语言模型视为纯生成式密度估计器，试图逼近人工撰写的示范分布 $p^*(y \mid x)$；而 RLHF 将语言模型重新定义为**策略（Policy）** $\pi_\theta(y \mid x)$，直接最大化可度量的期望奖励：

$$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\big]$$

这种范式转换的根本原因在于**生成-验证鸿沟（Generator–Verifier Gap, G–V Gap）**：人类往往无法写出自己最偏好的高质量输出，但在给定两条候选回复 $(y_1, y_2)$ 时，判断哪一条更好要容易得多。Zhang et al. (2023) 在新闻摘要评测中证实，人类评审对模型生成摘要的偏好评分甚至显著高于新闻网站自带的人工参考摘要。此外，SFT 仅提供“正例”示范，缺乏针对模型自身高频错误（如幻觉、冗长、安全失守）的显式负反馈惩罚。

### 3.2 偏好数据采集：人类标注、众包偏差与 RLAIF

标准 RLHF 采用**成对比较（Pairwise Comparison）**采集偏好数据 $(x, y_w, y_l)$（$y_w \succ y_l$ 表示胜出回复优于落败回复），但在大规模采集时存在多重深层挑战：

1. **众包质量与标注者结构变迁**：早期 InstructGPT 与 Google Bard 依赖详尽的人工标注规范指导普通众包工人；近年来数据平台（如 ScaleAI / Outlier）呈现显著分化——通用零工与垂直领域博士/专家标注员的报酬差距悬殊，前端工程重心迅速向高成本**领域专家标注（Expert Annotation）**迁移。同时，大规模众包面临难以核查事实正确性、标注员私下使用 AI 代写以及数据劳工伦理等问题。
2. **标注者人口统计学与风格混淆**：Santurkar et al. (2023) 发现，RLHF 标注群体的人口学与观点分布会系统性地偏移模型输出立场；Hosking, Blunsom & Bartolo (2024) 进一步指出，许多标注者容易被表面流畅度、自信语气和长度迷惑，从而忽略隐蔽的事实错误。
3. **长度膨胀（Length Effects in RLHF）**：Chen et al. (2024) 与 Singhal et al. (2024) 证明，标准 RLHF 优化极易将“回复更长”学成高奖励的捷径，导致模型输出长度在对齐过程中单调膨胀。
4. **AI 反馈与自我对齐（RLAIF / Constitutional AI）**：由于 GPT-4 等强模型在成对偏好判断上已达到接近人类标注员之间的一致性（Inter-annotator Agreement），且在系统级排名相关性上接近完美，现代开源项目（如 UltraFeedback、Zephyr 7B、OLMo、Tülu 3）广泛采用强模型生成偏好标签；Anthropic 的 **Constitutional AI**（Bai et al., 2022）则让模型依据显式原则（Constitution）对自身输出进行批判（Critique）、修订（Revision）与成对打分，实现无人工有害标注的自我安全对齐。

### 3.3 Bradley-Terry 奖励模型与 KL 约束下的 PPO

在经典 RLHF（Stiennon et al. 2020; Ouyang et al. 2022）中，对齐分两步执行：

#### 第一步：训练奖励模型（Reward Model, RM）

将 SFT 模型的最终词表投影层（LM Head）替换为输出标量的线性头，得到 $r_\phi(x, y) \in \mathbb{R}$。假设人类偏好服从 **Bradley-Terry 模型**：

$$P^*(y_w \succ y_l \mid x) = \sigma\big(r^*(x, y_w) - r^*(x, y_l)\big) = \frac{\exp(r^*(x, y_w))}{\exp(r^*(x, y_w)) + \exp(r^*(x, y_l))}$$

通过最大化偏好数据集 $\mathcal{D}$ 上的对数似然，最小化二元交叉熵损失：

$$\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \Big[\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\Big]$$

#### 第二步：KL 正则化的策略优化（PPO）

若仅最大化代理奖励 $r_\phi(x, y)$，策略会迅速偏离自然语言分布并利用奖励模型的漏洞（Reward Hacking）。因此必须加入相对于冻结参考策略 $\pi_{\text{ref}}$（通常为 SFT 检查点）的 KL 散度惩罚：

$$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\big[r_\phi(x, y)\big] - \beta \, \mathbb{E}_{x \sim \mathcal{D}}\Big[D_{\text{KL}}\big(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)\Big]$$

InstructGPT（PPO-ptx）还会额外加入预训练语料的负对数似然项 $+\gamma \mathbb{E}_{x \sim \mathcal{D}_{\text{pretrain}}}[\log \pi_\theta(x)]$，以缓解通用能力退化（即**对齐税 Alignment Tax**）。

在语言模型的 **PPO（Proximal Policy Optimization, Schulman et al. 2017）** 形式化中（参考 Zheng et al. 2023 与 AlpacaFarm 实现）：
- **状态与动作**：前缀 $s_t = (x, y_{<t})$ 是状态，下一个 token $a_t = y_t$ 是动作。
- **奖励塑形（Reward Shaping）**：每个中间 token $t < T$ 仅获得逐 token KL 惩罚 $-\beta \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})}$（实践中常对 $\log \pi_\theta < \log \pi_{\text{ref}}$ 进行截断以防数值发散），而在终止 token $T$ 处加上完整序列奖励 $r_\phi(x, y)$。
- **广义优势估计（GAE）**：引入价值网络（Critic）$V_\psi(s_t)$，计算时序差分残差 $\delta_t = r_t + \gamma V_\psi(s_{t+1}) - V_\psi(s_t)$ 及 $\hat{A}_t = \sum_{l=0}^{T-t-1}(\gamma \lambda)^l \delta_{t+l}$。值得注意的是，由于语言生成近似于无折扣的序列赌博机（Bandit）问题，实践中常取 $\gamma = \lambda = 1$，此时 GAE 简化为“未来累计回报减去当前状态价值”。
- **剪切代理目标（Clipped Surrogate Objective）**：设重要性采样比 $w_t(\theta) = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\theta_{\text{old}}}(y_t \mid x, y_{<t})}$，PPO 通过截断（通常 $\varepsilon = 0.2$）限制单步策略更新幅度：

$$J_{\text{PPO}}(\theta) = \mathbb{E}\left[\sum_{t=1}^{T} \min\Big(w_t(\theta)\hat{A}_t,\; \operatorname{clip}\big(w_t(\theta),\, 1-\varepsilon,\, 1+\varepsilon\big)\hat{A}_t\Big)\right]$$

- **显存与工程复杂度瓶颈**：标准 PPO 需要同时在显存中维护**四个同量级模型**——可训练的策略模型（Actor $\pi_\theta$）、可训练的价值模型（Critic $V_\psi$，两者均需完整 AdamW 状态与梯度）、冻结的参考模型（$\pi_{\text{ref}}$）以及冻结的奖励模型（$r_\phi$）。外层需要采样 rollout，内层需要多轮 minibatch 更新与价值网络同步微调，工程实现脆弱且调参极为敏感。

### 3.4 DPO（直接偏好优化）：无奖励模型、无 Critic 的闭式等价

面对 PPO 的高昂开销，研究者尝试过多种替代方案：例如在输入前拼接控制符（`[GOOD]` / `[BAD]`）做条件 SFT、仅在胜出回复上做 SFT、或用奖励模型做 Best-of-$N$ 拒绝采样。**DPO（Direct Preference Optimization, Rafailov et al. 2023）** 则从数学上直接打通了 KL 约束 RL 目标与监督分类损失之间的闭式映射。

在**非参数假设**（允许 $\pi$ 在所有合法条件分布空间中自由优化）下，上述 KL 约束 RL 目标的全局唯一最优解具有闭式形式：

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right), \quad Z(x) = \sum_{y} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)$$

反解隐式奖励（Implied Reward）：

$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

将此式代入 Bradley-Terry 偏好概率 $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$ 时，难以计算的配分函数项 $\beta \log Z(x)$ **因仅依赖 $x$ 而精确消去**！直接用参数化策略 $\pi_\theta$ 替代 $\pi^*$，即得到纯监督形式的 **DPO 损失函数**：

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

对其求梯度即可洞悉 DPO 的更新机制（记隐式奖励 $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$）：

$$\nabla_\theta \mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\beta \, \mathbb{E}_{(x, y_w, y_l)} \Big[ \underbrace{\sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)}_{\text{隐式奖励排序错误时的动态权重}} \Big( \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \Big) \Big]$$

这直观地表现为：**对胜出回复 $y_w$ 施加正梯度、对落败回复 $y_l$ 施加负梯度，并按当前隐式奖励模型的“预测错误程度”动态加权**——当模型错误地给 $y_l$ 打出高于 $y_w$ 的隐式分时，sigmoid 权重趋近 1，更新力度最大；当排序已大幅拉开时，权重趋近 0，防止过拟合。

```python
import torch
import torch.nn.functional as F

def sequence_log_prob(model, input_ids: torch.Tensor) -> torch.Tensor:
    """计算整条拼接序列 concat(x, y) 的无条件对数概率之和。
    注：在同一模型下计算 log p(y_w|x) - log p(y_l|x) 时，prompt 部分 log p(x) 严格抵消。
    """
    logits = model(input_ids[:, :-1]).logits
    log_probs = F.log_softmax(logits, dim=-1)
    target_ids = input_ids[:, 1:]
    token_lp = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return token_lp.sum(dim=-1)


def compute_per_instance_dpo_loss(
    policy_model,
    ref_model,
    chosen_ids: torch.Tensor,
    rejected_ids: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """单样本 DPO 损失（对齐 Assignment 5 Supplement 第 6.3 节接口）。
    当策略模型与参考模型位于不同 GPU 时，显式将标量对数概率搬运至 policy 设备。
    """
    pol_device = next(policy_model.parameters()).device
    ref_device = next(ref_model.parameters()).device

    pol_w = sequence_log_prob(policy_model, chosen_ids.to(pol_device))
    pol_l = sequence_log_prob(policy_model, rejected_ids.to(pol_device))

    with torch.no_grad():
        ref_w = sequence_log_prob(ref_model, chosen_ids.to(ref_device)).to(pol_device)
        ref_l = sequence_log_prob(ref_model, rejected_ids.to(ref_device)).to(pol_device)

    logits_diff = beta * ((pol_w - ref_w) - (pol_l - ref_l))
    return -F.logsigmoid(logits_diff).mean()
```

#### Online vs Offline DPO、主流变体与 PPO 对比

- **离线 DPO vs 在线迭代 DPO**：纯离线 DPO 使用固定静态数据集，在分布外回复上泛化较弱。Llama 3 与 Tülu 3 等开源实践普遍采用**多轮迭代 DPO + 专家迭代（Iterative DPO / Online DPO）**：每轮从最新策略重新采样候选回复，用奖励模型或裁判筛选正负对再做 DPO 更新。
- **重要变体（Tülu 3 实证筛选）**：
  - **Length-Normalized DPO**：将 $\log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ 除以回复长度 $|y|$，缓解标准 DPO 隐含的长度偏好；
  - **SimPO（Simple Preference Optimization）**：完全移除参考模型 $\pi_{\text{ref}}$，直接以长度归一化的平均对数概率作为隐式奖励并引入目标间隔（Target Margin）$\gamma$：

    $$\mathcal{L}_{\text{SimPO}} = -\log \sigma\left(\frac{\beta}{|y_w|}\log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|}\log \pi_\theta(y_l \mid x) - \gamma\right)$$

- **PPO 还是 DPO？**：Lecture 15 特别提醒，RL 领域的实证结论高度依赖具体实现细节、超参数调优与数据分布（online vs offline）；在精心调优的在线设置下，PPO 往往能够持平甚至超越离线 DPO，但 DPO 凭借仅需 2 个模型（$\pi_\theta$ 与冻结 $\pi_{\text{ref}}$）且无需在线 rollout，依然是通用对话对齐的高性价比基线。

### 3.5 RLHF 的核心副作用：过度优化与模式坍缩

1. **奖励过度优化（Reward Overoptimization / Goodhart's Law）**：当策略沿着代理奖励模型 $r_\phi$ 持续优化、与 $\pi_{\text{ref}}$ 的 KL 散度超过临界点后，**代理奖励继续上升，但真实人类满意度却先升后降（倒 U 型坍塌）**。对比实验表明：这一现象在人类偏好和带噪声的 LM 偏好裁判下均普遍存在，但在**无噪声的精确预言机（Noiseless Oracle）**下不会出现——这一观察直接引出了下一讲的 RLVR 范式。
2. **模式坍缩与校准失灵（Mode Collapse & Loss of Calibration）**：经过 RLHF 之后，模型不再是校准良好的概率生成分布，输出熵大幅下降（多样性收缩），在置信度校准曲线上显著偏离对角线，表现出过度自信倾向。

---

## 四、RLVR 与推理强化学习：从 PPO 到 GRPO、Dr. GRPO 与 DAPO

**Lecture 16** 回答了一个决定 2025–2026 大模型能力跃迁的核心问题：**既然 RLHF 在开放式人类偏好上受限于代理奖励过度优化（Overoptimization）而难以规模化扩展，我们能否转向奖励完全精确、可自动验证的领域，释放强化学习的真正扩展潜力？**

### 4.1 范式跃迁：基于可验证奖励的强化学习（RLVR）

在**数学推理、代码生成（单元测试）、形式化定理证明以及软件工程智能体（SWE Agent）**等领域，输出正确性可以通过确定性验证器（Symbolic Math Grader、编译器与测试套件、Proof Assistant）精确判定：

$$r(x, y) = \begin{cases} 1 & \text{若从 } y \text{ 解析出的最终答案或程序通过验证器} \\ 0 & \text{否则} \end{cases}$$

这种范式被称为 **RLVR（Reinforcement Learning with Verifiable Rewards）**。它消除了“代理奖励模型失真”这一根本瓶颈，使得算力可以持续投入到大规模在线探索中，将大模型从 GPT-3.5 级对话助手推进到了 OpenAI o1/o3、DeepSeek-R1、Kimi k1.5 与 Qwen 3 级别的推理模型。

### 4.2 策略梯度基础与基线方差缩减

设期望准确率目标为 $J(\theta) = \mathbb{E}_{x \sim \rho,\, y \sim \pi_\theta(\cdot \mid x)}[r(x, y)]$。利用对数导数恒等式 $\nabla_\theta \pi_\theta(y \mid x) = \pi_\theta(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)$，即得经典 **REINFORCE** 策略梯度：

$$\nabla_\theta J(\theta) = \mathbb{E}_{x \sim \rho,\, y \sim \pi_\theta(\cdot \mid x)}\left[ r(x, y) \sum_{t=1}^{|y|} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}) \right]$$

原始 REINFORCE 虽无偏但方差极高。依据 Sutton & Barto 的**基线定理（Baseline Theorem）**，从奖励中减去任何**仅依赖于提示 $x$（与具体回复 $y$ 无关）**的基线函数 $b(x)$，因为 $\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}[\nabla_\theta \log \pi_\theta(y \mid x)] = \nabla_\theta \sum_y \pi_\theta(y \mid x) = \nabla_\theta 1 = 0$，梯度期望严格保持无偏，同时可大幅降低方差。

由此衍生出一系列无需 Critic 网络的策略梯度方法：
- **RLOO（REINFORCE Leave-One-Out）**：对同一提示采样 $G$ 条回复，第 $j$ 条回复以其余 $G-1$ 条的平均奖励作为严格独立的基线 $b_{-j} = \frac{1}{G-1}\sum_{k \neq j} r_k$；
- **组均值基线（Group Mean Baseline）**：直接减去含自身在内的组均值 $\mu_i = \frac{1}{G}\sum_{k=1}^{G} r_k$，正如 Assignment 5 所证明，其期望精确等于 $\frac{G-1}{G}\nabla_\theta J(\theta)$，方向严格无偏（仅缩放常数因子）；
- **Reinforce++**：结合全局 batch 级优势归一化与 token 级 KL 惩罚，进一步稳定大批量训练。

### 4.3 GRPO（Group Relative Policy Optimization）

为何在 RLVR 时代舍弃 PPO 与 DPO？Lecture 16 指出：
- **为何不用 PPO**：实现复杂，且 Critic/Value 网络占用与策略模型同等规模的显存，并需要额外的价值函数预热与调参；
- **为何不用 DPO**：可验证奖励并非天然的 Bradley-Terry 成对偏好，且标准 DPO 是离线算法，无法像在线 RL 那样自主探索长思维链。

DeepSeekMath（Shao et al., 2024）提出并被 DeepSeek-R1 广泛采用的 **GRPO** 给出了极其简洁的替代方案：**彻底移除 Value 网络，对每条问题 $x^{(i)}$ 并行采样一组 $G$ 条回复 $\{y^{(i,1)}, \dots, y^{(i,G)}\}$，直接用组内奖励的 $z$-score 作为该条回复所有 token 共享的优势估计**：

$$\hat{A}^{(i,j)} = \frac{r(x^{(i)}, y^{(i,j)}) - \mu_i}{\sigma_i + \epsilon}, \quad \mu_i = \frac{1}{G}\sum_{k=1}^{G} r(x^{(i)}, y^{(i,k)}), \quad \sigma_i = \sqrt{\frac{1}{G}\sum_{k=1}^{G}\big(r(x^{(i)}, y^{(i,k)}) - \mu_i\big)^2}$$

结合 PPO 的 token 级剪切重要性比率 $w_t^{(i,j)}(\theta) = \frac{\pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)})}{\pi_{\theta_{\text{old}}}(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)})}$ 与显式 KL 正则项，标准 GRPO 目标为：

$$J_{\text{GRPO}}(\theta) = \frac{1}{BG}\sum_{i=1}^{B}\sum_{j=1}^{G} \frac{1}{|y^{(i,j)}|} \sum_{t=1}^{|y^{(i,j)}|} \left[ \min\Big(w_t^{(i,j)}\hat{A}^{(i,j)},\; \operatorname{clip}\big(w_t^{(i,j)}, 1-\varepsilon, 1+\varepsilon\big)\hat{A}^{(i,j)}\Big) - \beta \, \mathbb{D}_{\text{KL}}^{(k_3)}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big) \right]$$

其中 KL 惩罚项直接写入损失函数（而非像 PPO 那样混入奖励），并采用 **Schulman 的 $k_3$ 无偏非负估计器**（令 $q_t = \frac{\pi_{\text{ref}}(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})}$）：

$$\mathbb{D}_{\text{KL}}^{(k_3)}(\pi_\theta \,\|\, \pi_{\text{ref}}) = q_t - \log q_t - 1 \ge 0$$

在完全 on-policy 设置（每次 rollout 仅做一次梯度更新，即 $\pi_\theta = \pi_{\theta_{\text{old}}}$ 且 $w_t = 1$）下，GRPO 甚至退化为极简的组归一化策略梯度——正如 Lecture 16 展示的 `nano-aha-moment` 与 Assignment 5 核心代码所示，仅需数十行 PyTorch 即可完整实现。

### 4.4 GRPO 的隐蔽偏差与现代演进：Dr. GRPO、DAPO、MaxRL 与 GSPO

标准 GRPO 虽简洁有效，但后续理论与实验分析揭示了其目标函数中的两处系统性偏差，催生了 **Dr. GRPO**、**DAPO**、**MaxRL** 和 **GSPO** 等关键改进：

1. **Dr. GRPO（Liu et al., 2025, *Understanding R1-Zero-Like Training*）**：
   - **题目难度偏差（Question-Level Difficulty Bias）**：除以组标准差 $\sigma_i$ 破坏了基线无偏性！对于二元奖励（通过率 $\eta(x) \in (0, 1)$），当 $G \to \infty$ 时 $\sigma_i = \sqrt{\eta(1-\eta)}$。除以 $\sigma_i$ 相当于给每道题乘上权重 $w(x) = \frac{1}{\sqrt{\eta(1-\eta)}}$——**极简单题（$\eta \to 1$）和极难题（$\eta \to 0$）被剧烈放大权重，而最有学习价值的中等难度题（$\eta = 0.5$）反而权重最小**。
   - **响应长度偏差（Response-Level Length Bias）**：外层的 $\frac{1}{|y^{(i,j)}|}$ 导致不同长度序列的逐 token 权重不均——当回答正确（$\hat{A} > 0$）时，较短回复的每个 token 获得更大正梯度；而当回答错误（$\hat{A} < 0$）时，**越长的错误回复每个 token 受到的负惩罚越小**，从而在训练中人为诱导模型不断拉长错误思维链！
   - **Dr. GRPO 修正方案**：（1）移除除以 $\sigma_i$，直接使用 $\hat{A}^{(i,j)} = r_j - \mu_i$；（2）将变长分母 $|y^{(i,j)}|$ 替换为全局固定常数 $Z = B \cdot G \cdot L_{\max}$，严格恢复对期望准确率 $J(\theta)$ 的无偏梯度估计。

2. **DAPO（Decoupled Clip and Dynamic Sampling Policy Optimization, Yu et al., 2025）**：
   面向大规模长思维链 RLVR，提出四项协同改进：
   - **Clip-Higher（非对称解耦剪切）**：将上下剪切阈值拆分为 $\varepsilon_{\text{low}} = 0.2$ 与更高的 $\varepsilon_{\text{high}} = 0.28$。因为低概率探索性 token 乘以 $1.2$ 后概率增幅极微，放宽上界能有效避免策略熵过早坍缩（Entropy Collapse）；
   - **Dynamic Sampling（动态过采样过滤）**：在组内全对（$k=G$）或全错（$k=0$）时所有样本优势 $\hat{A}=0$、产生无效零梯度，动态过滤此类提示并补采有效组，大幅提升有效批大小与样本效率；
   - **Token-Level Policy Gradient Loss**：以整个 batch 的总有效 token 数归一化损失，消除样本长度不均造成的长推理链梯度被稀释问题；
   - **Overlong Reward Shaping**：对触及最大生成长度被截断的样本施加平滑软惩罚（Soft Overlong Punishment），避免将原本推理正确但恰好超长的样本粗暴标为 0 分而引入梯度噪声。

3. **RFT（Rejection Fine-Tuning）与 MaxRL（Tajwar et al., 2026）**（Assignment 5 核心对比实验）：
   - **RFT / Expert Iteration**：仅保留 $r = 1$ 的正确样本做监督微调（无基线、无负梯度）。Kimi k1.5 的消融实验显示，缺少负样本抑制的 Expert Iteration 在数学推理上限上显著弱于真正的在线 RL。
   - **MaxRL**：将分母替换为**组均值 $\mu_i$**（即 $\hat{A}^{(i,j)} = \frac{r_j - \mu_i}{\mu_i + \epsilon}$）。当 $G \to \infty$ 时，这等价于以 $w(x) = \frac{1}{\eta(x)}$ 重新加权问题，其对应的代理目标正是**最大似然目标** $\mathbb{E}_x[\log \eta_\theta(x)]$，大幅聚焦于当前策略通过率低的高难度问题！

4. **Off-Policy RL、CISPO 与 GSPO（Zheng et al., 2025）**（Assignment 5 第 6 节）：
   - **为何需要 Off-Policy**：在 on-policy RL 中每次大批量 rollout 仅做 1 步梯度更新，推理开销占主导。将 rollout batch 切分为多个 minibatch 执行多步更新（例如 $32\times$ off-policy）可大幅提速，但后续步骤的数据来自陈旧策略 $\pi_0$。
   - **偏差-方差权衡**：无偏的序列级重要性比率 $\prod_{t=1}^{L} \frac{\pi_\theta(y_t|x,y_{<t})}{\pi_0(y_t|x,y_{<t})}$ 随序列长度 $L$ 呈指数级方差爆炸；PPO/GRPO 退而采用逐 token 比率（低方差但有偏差，忽略了前缀与后缀分布偏移）；**CISPO（MiniMax-M1）** 在梯度中直接对比率做上界截断 $\min(w_t, 1+\varepsilon)$ 而不令梯度归零；**GSPO（Group Sequence Policy Optimization）** 则取序列级重要性比率的**几何平均** $s_{i,j} = \left(\prod_{t=1}^{|y|} \frac{\pi_\theta(y_t|x,y_{<t})}{\pi_0(y_t|x,y_{<t})}\right)^{1/|y|}$ 并在序列级执行剪切（典型 $\varepsilon = 3 \times 10^{-4}$），在 MoE 与长 CoT 场景下显著提升了 off-policy 稳定性。

下面给出一份覆盖 **GRPO、Dr. GRPO、RFT、MaxRL、GSPO 与 Schulman $k_3$ KL** 的完整可执行 PyTorch 实现（与 Assignment 5 接口完全对应）：

```python
import torch
import torch.nn.functional as F
from typing import Literal

def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    advantage_eps: float = 1e-6,
) -> torch.Tensor:
    """统一实现 GRPO (mean/std)、Dr. GRPO (mean/none)、RFT (none/none) 与 MaxRL (mean/mean)。"""
    grouped = raw_rewards.view(-1, group_size)
    group_mean = grouped.mean(dim=-1, keepdim=True)

    adv = grouped - group_mean if baseline == "mean" else grouped
    if advantage_normalizer == "std":
        group_std = grouped.std(dim=-1, keepdim=True)  # PyTorch 默认无偏样本标准差
        adv = adv / (group_std + advantage_eps)
    elif advantage_normalizer == "mean":
        adv = adv / (group_mean + advantage_eps)
    elif advantage_normalizer != "none":
        raise ValueError(f"Unsupported normalizer: {advantage_normalizer}")

    return adv.view(-1)


def schulman_k3_kl(policy_log_probs: torch.Tensor, ref_log_probs: torch.Tensor) -> torch.Tensor:
    """Schulman k3 无偏且逐 token 严格非负的 KL(pi_theta || pi_ref) 估计器。"""
    log_ratio = ref_log_probs - policy_log_probs
    return torch.exp(log_ratio) - log_ratio - 1.0


def compute_policy_gradient_loss(
    advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    mode: Literal["on_policy", "grpo_clip", "gspo_clip"] = "grpo_clip",
    old_log_probs: torch.Tensor | None = None,
    response_mask: torch.Tensor | None = None,
    cliprange: float = 0.2,
    cliprange_high: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """计算逐 token（或序列级 GSPO）策略梯度损失，支持 DAPO 非对称 Clip-Higher。"""
    adv = advantages.unsqueeze(-1)  # (B*G, 1)
    eps_low = cliprange
    eps_high = cliprange_high if cliprange_high is not None else cliprange

    if mode == "on_policy":
        return -adv * policy_log_probs, {}

    assert old_log_probs is not None
    if mode == "grpo_clip":
        ratio = torch.exp(policy_log_probs - old_log_probs)
        clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
        obj = torch.minimum(ratio * adv, clipped * adv)
        is_clipped = ((ratio > 1.0 + eps_high) & (adv > 0)) | ((ratio < 1.0 - eps_low) & (adv < 0))
        return -obj, {"clip_fraction": is_clipped.float()}

    if mode == "gspo_clip":
        assert response_mask is not None
        mask_f = response_mask.to(policy_log_probs.dtype)
        seq_len = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        # 在对数空间求均值再指数化，数值稳定地计算序列级几何平均重要性比率 s_{i,j}
        mean_log_ratio = ((policy_log_probs - old_log_probs) * mask_f).sum(dim=-1, keepdim=True) / seq_len
        seq_ratio = torch.exp(mean_log_ratio)
        seq_clipped = torch.clamp(seq_ratio, 1.0 - eps_low, 1.0 + eps_high)
        # 广播至逐 token 维度，使下游聚合与序列平均保持一致
        seq_obj = torch.minimum(seq_ratio * adv, seq_clipped * adv)
        is_clipped = ((seq_ratio > 1.0 + eps_high) & (adv > 0)) | ((seq_ratio < 1.0 - eps_low) & (adv < 0))
        return -seq_obj.expand_as(policy_log_probs), {"clip_fraction": is_clipped.float()}

    raise ValueError(f"Unsupported mode: {mode}")


def aggregate_loss(
    per_token_loss: torch.Tensor,
    response_mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant", "token"] = "constant",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    """支持标准 GRPO（sequence）、Dr. GRPO（constant）与 DAPO（token）三种损失聚合。"""
    mask_f = response_mask.to(per_token_loss.dtype)
    masked = per_token_loss * mask_f
    if loss_normalization == "sequence":
        per_seq = masked.sum(dim=-1) / mask_f.sum(dim=-1).clamp_min(1.0)
        return per_seq.mean()
    if loss_normalization == "constant":
        assert normalization_constant is not None
        return masked.sum() / float(normalization_constant)
    if loss_normalization == "token":
        return masked.sum() / mask_f.sum().clamp_min(1.0)
    raise ValueError(f"Unsupported loss_normalization: {loss_normalization}")
```

---

## 五、前沿推理与智能体 RL 案例深度剖析

Lecture 16 对比了三个最具代表性的开源 RLVR 实战体系——**DeepSeek-R1**、**Kimi k1.5** 与 **Qwen 3 / Qwen 3 Coder Next**，揭示了算法之外的工程与数据决定性因素。

### 5.1 DeepSeek-R1-Zero、DeepSeek-R1 与蒸馏

DeepSeek-R1 的历史意义在于：（1）以开放配方在 AIME、Codeforces、MATH-500 与 SWE-bench 上追平乃至超越 OpenAI o1；（2）终结了学术界关于“强推理必须依赖 MCTS 与过程奖励模型（PRM）”的猜测——其论文专门在“失败尝试”章节报告了 PRM（难以界定细粒度步骤且易受 reward hacking）与 MCTS（词表级搜索空间过大、价值模型难以准确评估）的局限。

1. **DeepSeek-R1-Zero（纯粹 RL 实验）**：直接从 DeepSeek-V3-Base 出发，**不做任何 SFT**，仅使用两类规则奖励——准确率奖励（答案是否正确）与格式奖励（是否严格遵循 `<think>...</think><answer>...</answer>` 标签）——运行 GRPO。训练过程中模型自发涌现出更长的思维链，以及自我核查、回溯纠错（`"Wait, wait. Wait. That's an aha moment..."`）等行为，在 AIME 2024 上从 15.6% 跃升至 71.0%（多数投票达 86.7%）。
   - **批判性视角（Dr. GRPO 后续复现分析）**：Liu et al. (2025) 指出，“纯 RL 从零创造反思能力”的说法在一定程度上被高估了：（a）R1-Zero 思维链长度暴涨有相当一部分源于标准 GRPO 的长度偏差；（b）检查基座模型（如 Qwen2.5-Base、DeepSeek-V3-Base）的采样轨迹可以发现，“aha”式的回溯与验算行为在预训练语料中本就存在，RL 的核心作用是**高效放大并收敛到高成功率的推理路径**（反映在 Pass@1 大幅跃升而大 $k$ 时的 Pass@$k$ 边界主要由基座能力决定）。
2. **DeepSeek-R1 四阶段完整配方**：为解决 R1-Zero 存在的思维链可读性差与中英混杂（Language Mixing）问题，R1 采用了多阶段流水线：
   - **阶段 1（冷启动长 CoT SFT）**：仅需数千条高可读性长思维链样本即可锚定格式与思考风格（同期学术工作如 s1/LIMO 也证明仅 1,000 条高质量推理轨迹即可有效激发强模型的长 CoT 推理）；
   - **阶段 2（面向推理的 GRPO）**：与 R1-Zero 类似，但新增**语言一致性奖励（Language Consistency Reward）**以抑制 RL 过程中自发出现的语言切换；
   - **阶段 3（拒绝采样与通用 SFT，2 epochs）**：对非可验证推理任务用 V3 作为裁判执行拒绝采样，构造 600k 推理数据 + 200k 通用非推理数据（总计 800k）重新在 V3-Base 上微调；
   - **阶段 4（全场景强化学习）**：对可验证任务继续使用规则奖励，对通用开放任务结合 V3 偏好奖励模型，统一采用 GRPO 完成最终对齐。
3. **跨尺度推理蒸馏（Distillation）**：用 R1 生成的 800k 推理轨迹直接对 Qwen 2.5 与 Llama 系列小模型做 SFT 蒸馏。结果显示，**DeepSeek-R1-Distill-Qwen-32B 在 AIME 2024 上达到 72.6%（超越 OpenAI o1-mini 的 63.6%），大幅强于直接在小基座上从零跑大规模 RL**——表明从强推理教师蒸馏推理模式，远比弱基座自我摸索更高效。类似的开源复现工作如 **OpenThoughts** 通过过滤、去重并采样 75k 数学/代码/科学题目，每题生成 16 条轨迹构成 1.2M 高质量蒸馏数据集。

![DeepSeek-R1 与 OpenAI o1、DeepSeek-R1-32B（蒸馏）、o1-mini 及 DeepSeek-V3 在六大基准上的对比：R1 在 AIME 2024（79.8%）、MATH-500（97.3%）与 SWE-bench Verified（49.2%）均匹敌或超越 o1-1217，而蒸馏版 32B 模型在多项数学基准上超越 o1-mini](/assets/images/deepseek-r1-benchmarks.png)

![OpenThoughts 推理蒸馏数据构建管线：从 2.9M 数学、代码与科学源题库出发，历经质量过滤、去重与均衡采样得到 75k 题目，再经 16 倍多轨迹生成获得 1.2M 长思维链训练样本](/assets/images/openthoughts-pipeline.png)

### 5.2 Kimi k1.5：课程采样、平方损失 RL、长度控制与 RL 系统瓶颈

与 DeepSeek-R1 同期发布的 **Kimi k1.5** 提供了多项互补且极具工程价值的设计：

1. **防作弊的数据清洗与动态课程学习**：
   - 明确**剔除选择题与判断题**（避免模型通过蒙猜获得假阳性奖励）；
   - 仅保留基座模型在 **Best-of-8 采样中仍失败**的难题；
   - 实施**由易到难的课程调度（Curriculum）**，并按 $(1 - \text{success\_rate})$ 比例动态采样，避免在已完全掌握的题目上浪费 rollout 算力。
2. **启发自 DPO 的在线策略镜像下降目标**：
   同样借助非参数最优策略与隐式奖励关系 $r(x, y) - \tau \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} = \tau \log Z(x)$，Kimi k1.5 以组平均奖励 $\bar{r}$ 近似 $\tau \log Z(x)$，构造了不带序列长度偏差的**平方回归代理损失**：

   $$\mathcal{L}_{\text{Kimi}}(\theta) = \mathbb{E}_{(x, y)}\left[\left( r(x, y) - \bar{r} - \tau \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \right)^2\right]$$

   求导后自然等价于带 KL 正则化的基线策略梯度。
3. **显式长度压缩奖励（Length Reward Shaping）**：在训练后期引入基于组内最短/最长长度计算的 $\lambda \in [-0.5, 0.5]$ 长度奖励项——激励正确解答尽量简明，同时惩罚超出中位长度的错误解答（仅在训练后期开启，以免过早截断探索）。
4. **RL 系统基础设施瓶颈（RL Infra）**：Lecture 16 强调，大规模在线 RL 的核心瓶颈往往不在反向传播而在系统工程：
   - **推理主导耗时**：On-policy RL 需要持续进行长思维链自回归采样（Decode 阶段内存带宽受限）；
   - **训练与推理引擎割裂**：训练端（FSDP/Megatron）与推理端（vLLM/SGLang）参数排布不同，需通过高效 NCCL 权重同步与 KV Cache 刷新频繁切换；
   - **长尾拖尾效应（Straggler Problem）**：同一批次中极少数超长 CoT 会拖慢整批 rollout 完成时间，造成严重 GPU 空转（Bubble），需要异步解耦推理池与部分 rollout 机制缓解。

### 5.3 Qwen 3 与 Qwen 3 Coder Next：极少数据 RLVR、思考模式融合与智能体 RL

1. **Qwen 3 的高效数据配方与 Thinking Mode Fusion**：
   - 经过严格的 Best-of-$N$ 难度过滤、剔除无需 CoT 即可答对的简单题、去重防验证集泄露，以及人工筛查 CoT 质量（剔除“过程胡猜但碰巧答对”的样本）后，Qwen 3 的核心推理 RL（GRPO）**仅使用了 3,995 条精挑细选的提示**便取得了顶级推理表现；
   - **思考模式融合（Thinking Mode Fusion）**：在统一模型中混训带 `<think>` 思考链与空思考块（`/no_think`）两类数据，并引入特定早停字符串（Early-Stopping String）实现**可控的测试时计算预算缩放（Test-Time Compute Scaling）**；
   - **多阶段权衡实证**：Qwen 3 报告指出，在推理 RL 之后执行通用目的 RLHF 时，数学与 STEM 指标会出现小幅回落，再次印证了通用对话偏好与精确推理之间存在微妙张力。
2. **Agentic RL（Qwen 3 Coder Next）**：
   将 RLVR 从单轮数学问答推进到多轮交互式软件工程智能体（SWE Agent）：
   - **领域专家分治与统一蒸馏**：先基于 Qwen 3 Next 分别训练 Web 开发专家（基于 VLM 与动作检验的有效代码 SFT）、UX 专家（多工具调用格式）、单轮 QA 专家与 SWE 专家，再将多专家能力蒸馏整合进统一模型；
   - **大规模可执行环境自动化构建**：通过自动化流水线从 GitHub 仓库与历史 PR 中构建可安装的容器化依赖环境与验证测试套件（Qwen 3 Coder Next 构建了约 **800k** 个 SWE-bench 风格可执行任务；开源社区的 SWE-rebench 也采用类似的过滤 → LLM 自动推测依赖脚本并验证 → 质量打标管线）。模型在真实沙箱环境中多轮执行 Bash/编辑/测试命令，最终以单元测试通过率作为精确可验证奖励进行端到端 Agent RL。

![自动化可执行 SWE 智能体环境构建管线（SWE-rebench 示意图）：从 GitHub 与 GHArchive 提取候选 PR，由 LLM 迭代推测依赖安装脚本并在沙箱中运行测试验证，最终生成大规模可验证的智能体 RL 任务集](/assets/images/swe-rebench.png)

---

## 六、直连课程实践：Spring 2026 Assignment 5 全景

Spring 2026 的 **Assignment 5（Alignment & Reasoning RL）** 将 Lecture 15 与 Lecture 16 的核心概念落到了完整的端到端实验中，分为必修主作业与选修补充作业两部分：

| 模块 | 模型与任务 | 核心实现与系统配置 | 关键实验发现与对照 |
| :--- | :--- | :--- | :--- |
| **必修主作业：Reasoning RL** | `OLMo-2-0425-1B`（Dolmino 4T tokens 中训练）在 **GSM8K** 上做数学推理 RL | 双卡分离架构：GPU 0 运行 HuggingFace BF16 + FlashAttention-2 训练，GPU 1 运行 **vLLM** 推理引擎（`temperature=1.0`, `max_tokens=512`, `stop=["</answer>"]`），每步通过 NCCL 同步权重并清理 KV Cache；`rollout_batch_size=256`（32 prompts × $G=8$），32 步梯度累积，`lr=1e-5` | （1）对比 `question_only`、`r1_zero` 零样本与 3-shot 提示对 RL 探索动态的影响；（2）4 个随机种子严格报告均值与方差，对比 **GRPO**、**GRPO_constant**、**Dr. GRPO**、**RFT** 与 **MaxRL**，并剔除零优势样本加速训练；（3）32× Off-policy 实验（`train_batch_size=8`），对比 `naive`、`noclip`、token 级 `grpo`（`clip=0.2`）与序列级 `gspo`（`clip=3e-4`）的收敛速度与稳定性 |
| **选修补充：SFT + DPO 对齐** | `Llama 3.1 8B Base` 在 UltraChat-200K 上做 SFT，在 **Anthropic HH**（4 子集过滤单轮）上做 DPO | Packed SFT Dataset（上下文 512，有效批次 32，余弦退火 `lr=2e-5`）；DPO 双卡放置策略模型与参考模型，采用 **RMSprop** 节省优化器显存，有效批次 64，$\beta=0.1$，`lr=1e-6` | 在四大基准上量化对比 Base → SFT → DPO 演进：**MMLU**（知识）、**GSM8K**（推理）、**AlpacaEval**（Llama 3.3 70B 裁判胜率与 LC 胜率）、**SimpleSafetyTests**（安全率）及人工红队测试（Red-Teaming），亲手验证对齐税（Alignment Tax）与安全-有用性权衡 |

至此，我们打通了现代大语言模型从预训练基座到通用对话助手、再到深度推理与多轮智能体的完整后训练体系。核心结论可归结为三点：第一，中训练退火与小体量高质量 SFT 决定了基座能力的提取上限，切忌向模型强灌长尾未知事实；第二，人类偏好 RLHF/DPO 受限于标注偏差、长度膨胀与代理奖励过度优化；第三，RLVR 依托确定性验证器打破了奖励黑客瓶颈，而 GRPO 及其无偏演进（Dr. GRPO / DAPO / MaxRL / GSPO）配合高质量冷启动数据、难度课程与高效异步推理基础设施，共同构成了当代推理大模型的核心驱动力。
