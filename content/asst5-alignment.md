本作业聚焦大语言模型的后训练（Post-training）核心工程：**第一部分（主作业，39 页官方规范）**围绕推理强化学习（Reasoning RL），基于 `OLMo-2-0425-1B` 与 `GSM8K` 数据集，从零实现提示基线评测、On-Policy **GRPO**（组相对策略优化）、**Dr. GRPO**、**RFT / Expert Iteration**、**MaxRL** 难度重加权，以及基于重要性重加权与裁剪的 Off-Policy **GRPO / GSPO** 管线；**第二部分（可选增补，18 页官方规范）**围绕通用对话与安全对齐（Instruction Tuning & RLHF），基于 `Llama 3.1 8B` 实现 MMLU/GSM8K/AlpacaEval/SimpleSafetyTests 零样本基线、Packed SFT 指令微调、红队测试及 **DPO**（直接偏好优化）双卡对齐实验。

---

## 一、主作业概览与代码库结构

### 1.1 作业目标与实验清单

在本作业中，你将从零构建语言模型推理强化学习训练管线并开展系统性消融实验：

- **实现内容**：
  1. Zero-shot（零样本）、Few-shot（少样本）与 Chain-of-Thought（思维链）提示评测；
  2. **GRPO**（Group Relative Policy Optimization）算法，利用外部可验证奖励提升模型数学推理能力；
  3. 多种策略梯度估计器变体，探究方差缩减、长度归一化、难度重加权与重要性权重裁剪策略。
- **实验内容**：
  1. 评测 `OLMo-2-0425-1B` 在 `GSM8K` 上的多种提示基线性能；
  2. 运行 On-Policy GRPO 提升 `OLMo-2-0425-1B` 在 `GSM8K` 上的准确率；
  3. 运行 RFT、Dr. GRPO 与 MaxRL 消融实验，对比不同 RL 算法设计抉择；
  4. 运行 Off-Policy GRPO（含无重加权、无裁剪、Token 级 GRPO 裁剪、序列级 GSPO 裁剪），分析训练加速比与稳定性权衡。

### 1.2 代码库组织与提交要求

官方代码库位于 `github.com/stanford-cs336/assignment5-alignment`，核心目录结构如下：

| 路径 | 职责与说明 |
| :--- | :--- |
| `cs336_alignment/*` | 学生实现目录，除以下起始工具文件外几乎为空，需从零实现核心逻辑 |
| `cs336_alignment/vllm_utils.py` | 启动与管理 `vLLM` 推理服务器，执行文本生成与 NCCL 跨卡权重同步 |
| `cs336_alignment/drgrpo_grader.py` | 数学答案解析与验证评分器（基于 `math_verify` 与 `sympy`） |
| `cs336_alignment/checkpoint.py` | Hugging Face 模型与分词器加载辅助函数（BF16 + FlashAttention-2） |
| `cs336_alignment/modal_utils.py` | Modal 双 B200（`GPU = "B200:2"`）云端作业调度工具（需填写 `SUNET_ID`） |
| `cs336_alignment/prompts/*` | 主作业推理提示模板（`r1_zero.prompt`、`r1_zero_three_shot_gsm8k.prompt`、`question_only.prompt`） |
| `tests/test_grpo.py` | 主作业 GRPO 必过单元测试套件，通过 `tests/adapters.py` 挂钩调用你的实现 |
| `tests/test_data.py`, `test_dpo.py`, `test_metrics.py` | 可选安全与 RLHF 增补部分单元测试套件 |
| `README.md` | 使用 `uv` 的环境配置说明（先 `uv sync --no-install-package flash-attn` 再 `uv sync`） |

**提交物（Gradescope）**：
- `writeup.pdf`：所有书面分析问题、实验曲线图表与文字讨论的排版 PDF；
- `code.zip`：运行 `./test_and_make_submission.sh` 自动打包的全部代码文件。

---

## 二、背景、模型数据集与符号体系

### 2.1 从预训练到推理强化学习

在前四次作业中，我们学习了如何预训练基座模型；本次作业进入**后训练（Post-training）**阶段。预训练通过海量网页数据与交叉熵损失 $\mathbb{E}_{x \sim \mathcal{D}}[-\log \pi_\theta(x)]$ 赋予模型广泛的知识覆盖（Coverage）；而在后训练阶段，训练目标分化为两类：

1. **指令微调与对齐（Alignment）**：将广谱基座模型转化为遵循用户指令、安全无害的对话助手（详见第二部分可选增补）；
2. **强化学习（RL）**：将目标收缩为在特定可验证任务（如数学或编程）上追求极高的**精确率（Precision）**。与预训练不同，RL 不再拥有现成的标准推理过程或代码示范，数据集中只有问题 $x$ 与自动评分函数（如单元测试断言 `assert f([0, 1, 2]) == [2, 1, 0]` 或数学最终答案比对）。其优化目标直接针对模型自身的采样分布计算期望准确率，核心流程为：**从当前策略采样回答 $\to$ 评分函数打分 $\to$ 提高高回报样本的概率权重**。由于 RL 采样自回归序列方差大、多随机种子波动剧烈且对实现细节高度敏感，理解底层数学与系统实现至关重要。

### 2.2 基座模型与 GSM8K 数据集

- **模型**：`allenai/OLMo-2-0425-1B`，在 `OLMo-mix-1124`（主要为 DCLM-Baseline）上预训练并在 `Dolmino-mix-1124`（约 50% DCLM 与 50% 指令跟随、数学、代码、STEM 论文、维基数据）上中训练，总训练量达 **4 万亿 tokens**（参数量的 $4000\times$）。这种高度过训练的小模型具备良好的数学底座，适合在有限 B200 算力下观察真实的 RL 涌现动态（注：RL 训练动态高度依赖模型与数据集组合，小规模实验结论未必直接迁移到所有模型尺度）。
- **数据集**：**GSM8K**（Grade School Math 8K），位于 `data/gsm8k/train.jsonl` 与 `data/gsm8k/test.jsonl`。每条样本包含 `question` 与 `answer` 字段，其中标准答案格式为 `{rationale}\n#### {answer}`：

```json
{
  "question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
  "answer": "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n#### 72"
}
```

### 2.3 LM 与 RL 双语符号对照表

| 符号 | LM 术语 | RL 术语 | 精确含义 |
| :--- | :--- | :--- | :--- |
| $\rho$ | 提示词分布 / 数据集 | 初始状态分布 | 问题与提示词 $x$ 的采样分布 |
| $x$ | 提示词（Prompt）；问题 | 初始状态 $s_0$ | 从 $\rho$ 中采样的输入题目 |
| $y$ | 回复（Response / Completion / Sample） | 采样轨迹（Rollout / Trajectory） | 针对提示词 $x$ 采样的完整回答序列 |
| $y_t$ | 词元（Token） | 动作（Action）$a_t$ | 回复 $y$ 中第 $t$ 个生成的 token |
| $y_{<t}$ | 前缀（Prefix） | 状态历史 | 第 $t$ 步之前已生成的 token 序列 $(y_1, \dots, y_{t-1})$ |
| $\pi_\theta$ | 语言模型 | 策略（Policy） | 参数为 $\theta$ 的自回归条件概率模型 $\pi_\theta(y \mid x)$ |
| $\pi_\theta(y_t \mid x, y_{<t})$ | 下一词元概率分布 | 时刻 $t$ 的策略分布 | 给定提示词与历史前缀下生成 $y_t$ 的条件概率 |
| $r(y \mid x)$ | 奖励（Reward） | 回报（Return） | 评估回复正确性的标量分数（本作业中为 $0$ 或 $1$） |
| $B$ | 每批提示词数量 | Inference Batch Prompt 数 | 每个推理批次采样的独立题目数 |
| $G$ | 每个提示词的生成数 | 组大小（Group Size） | 每个题目独立采样的回答条数 |
| $\text{len}(y)$ 或 $L$ | 回复长度 | 视界长度（Horizon） | 回答序列 $y$ 包含的生成 token 总数 |
| $A^{(i,j)}$ | 优势（Advantage） | 优势函数值 | 经过组基线减除与归一化后的第 $i$ 题第 $j$ 条回答权重 |

---

## 三、提示工程与零样本 / 少样本基线评测

### 3.1 使用 vLLM 执行高效推理

为避免在训练脚本中从零编写高吞吐推理引擎，作业在 `cs336_alignment/vllm_utils.py` 中封装了基于 **vLLM**（PagedAttention + 连续批处理 + CUDA 算子优化）的独立推理服务接口 `VLLMServer`：

```python
@dataclass
class VLLMCompletion:
    text: str
    token_ids: list[int]
    finish_reason: str | None

@dataclass
class VLLMServer:
    model_id: str
    gpu: int = 0
    seed: int = 0
    gpu_memory_utilization: float = 0.9

    def start(self) -> None: ...
    def generate_completions(
        self,
        prompts: list[str],
        sampling_params: dict,
        batch_size: int | None = None,
    ) -> list[VLLMCompletion]: ...
```

### 3.2 三种提示模板（`cs336_alignment/prompts/`）

1. **`r1_zero.prompt`（零样本思维链提示，出自 DeepSeek-R1-Zero）**：强制要求模型先在 `<think> </think>` 内展开推理过程，再将最终符号答案写入 `<answer> </answer>` 标签内，预填充的 `Assistant: <think>` 直接引导基座模型进入推理续写模式：

```text
A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and the answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.
User: {question}
Assistant: <think>
```

2. **`r1_zero_three_shot_gsm8k.prompt`（3-shot 思维链提示）**：在 `r1_zero` 指令头之后、测试问题之前插入 3 组来自 OLMES 的 GSM8K 示范问答对（注：OLMo-2-0425-1B 模型卡官方 GSM8K 评测采用 8-shot，本作业统一使用以下 3-shot 模板）：

```text
A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and the answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.
User: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
Assistant: <think> There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. So the answer is 6. </think> <answer> 6 </answer>
User: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
Assistant: <think> There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. So the answer is 5. </think> <answer> 5 </answer>
User: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
Assistant: <think> Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. So the answer is 39. </think> <answer> 39 </answer>
User: {question}
Assistant: <think>
```

3. **`question_only.prompt`（极简问题提示基线）**：仅要求将最终答案放入 `\boxed{}` 以便解析器提取：

```text
{question} Please put your final answer within \boxed{{}}.
```

### 3.3 数学评分函数（`drgrpo_grader.py`）

本作业复用 Dr. GRPO 的高召回数学评分器（基于 `math_verify` 与 `sympy` 等价性验证）：
- `r1_zero` 与 `r1_zero_three_shot` 提示使用 `cs336_alignment.drgrpo_grader.r1_zero_reward_fn(response, ground_truth)`：要求输出中严格包含 `</think> <answer>` 与 `</answer>` 才给予 `format_reward = 1.0`。
- `question_only` 提示使用 `cs336_alignment.drgrpo_grader.question_only_reward_fn(response, ground_truth)`：提取最后一个 `\boxed{...}` 内的表达式并验证等价性。
- **零部分分原则**：部分工作会给“格式正确但答案错误”的回答分配非零奖励，但在本作业中，为了防止奖励黑客（Reward Hacking）与纯格式过拟合，总奖励严格等于答案正确性奖励（`reward == answer_reward` $\in \{0.0, 1.0\}$），`format_reward` 仅作日志监控。
- **GSM8K 真值提取**：GSM8K 测试集 `answer` 字段形如 `{rationale} #### {answer}`，传入评分器前必须按 `####` 切分取右侧并 `.strip()` 去除首尾空白。

### 3.4 生成超参数与基线评测任务

所有推理实验统一采样超参数为：`temperature = 1.0`、`top_p = 1.0`、`max_tokens = 512`。对于 `r1_zero` 与 `r1_zero_three_shot` 提示，必须设置停用词以在模型闭合标签后立即截断（参考 Dr. GRPO 实现），而 `question_only` **不得**设置该停用词：

```python
sampling_params["stop"] = ["</answer>"]
sampling_params["include_stop_str_in_output"] = True
```

> **Problem (`prompting_baselines`, 5 分)**：
> - **(a)** 编写评测脚本，在 GSM8K 测试集上分别用零样本 `question_only`、零样本 `r1_zero` 和少样本 `r1_zero_three_shot` 评测 `OLMo-2-0425-1B`。统计三类结果样本数：(1) `format=1, answer=1`；(2) `format=1, answer=0`；(3) `format=0, answer=0`。对第 (2) 类与第 (3) 类各抽检至少 10 个样本，检查其中实际答对但未被解析器正确识别的比例，并附上评估指标与典型提示/回复样例。
> - **(b)** 观察并刻画模型在三种提示下的真实行为差异：仅给出问题时模型是否会自发偏离答题（如续写新题目、无止境重复等）？`r1_zero` 与 `r1_zero_three_shot` 如何塑形模型的思考与输出结构？

---

## 四、组相对策略优化（GRPO）推导与从零实现

### 4.1 推导 On-Policy GRPO 算法

我们的最终优化目标是最大化模型在任务分布 $\rho$ 上的期望准确率（期望奖励）：

$$
J_\theta = \mathbb{E}_{x \sim \rho}\,\mathbb{E}_{y \sim \pi_\theta(y \mid x)}[r(y \mid x)]
$$

#### 4.1.1 语言模型即策略、轨迹与二值终端回报

- **词元即动作**：自回归因果语言模型 $\pi_\theta$ 在状态 $s_t = (x, y_{<t})$ 下定义词表上的分类随机策略 $a_t \sim \pi_\theta(\cdot \mid s_t) = \text{softmax}(f_\theta(s_t))$。策略梯度优化需要两种核心原语：(1) 从策略中**采样**动作 $a_t \sim \pi_\theta(\cdot \mid s_t)$；(2) 评估动作的**对数似然** $\log \pi_\theta(a_t \mid s_t)$。
- **有限视界轨迹（Rollout / Episode）**：从 $s_0 = x \sim \rho$ 出发，状态转移确定性拼接 $s_{t+1} = (s_t, a_t)$，直到生成结束符（`<|end_of_text|>` 或 `</answer>`）或达到最大生成预算 $T$，形成轨迹 $\tau = (s_0, a_0, \dots, s_T, a_T)$。
- **稀疏终端奖励**：数学推理的中间思考步骤不提供奖励，仅在轨迹终止时获得验证奖励 $r_T = r(s_T, a_T) = \mathbb{I}\{\tau \text{ 正确}\}$。因此整条轨迹的回报 $R(\tau) = r_T$，目标写作 $\theta^* = \arg\max_\theta \mathbb{E}_{\tau \sim \pi_\theta}[r(\tau)]$。

#### 4.1.2 REINFORCE 策略梯度与 Log-Derivative Trick

通过梯度上升 $\theta_{k+1} = \theta_k + \alpha \nabla_\theta J_{\theta_k}$ 优化期望回报。利用恒等式 $\nabla_\theta \pi_\theta(y \mid x) = \pi_\theta(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)$（Log-Derivative Trick），可将求导移入期望内部：

$$
\nabla_\theta \mathbb{E}_{y \sim \pi_\theta(y \mid x)}[r(y \mid x)] = \sum_y \nabla_\theta \pi_\theta(y \mid x)\, r(y \mid x) = \sum_y \pi_\theta(y \mid x) \nabla_\theta \log \pi_\theta(y \mid x)\, r(y \mid x) = \mathbb{E}_{y \sim \pi_\theta(y \mid x)}\big[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)\big]
$$

给定批量题目 $x^{(1)}, \dots, x^{(B)} \stackrel{\text{i.i.d.}}{\sim} \rho$ 与每题采样 $G$ 条回答 $y^{(i,1)}, \dots, y^{(i,G)} \stackrel{\text{i.i.d.}}{\sim} \pi_\theta(y \mid x^{(i)})$，基础 REINFORCE 样本梯度估计器为：

$$
\hat{g} \leftarrow \frac{1}{BG} \sum_{i=1}^{B} \sum_{j=1}^{G} r(y^{(i,j)} \mid x^{(i)}) \nabla_\theta \log \pi_\theta(y^{(i,j)} \mid x^{(i)})
$$

#### 4.1.3 基线（Baselines）与方差分析

直接用二值奖励 $r \in \{0,1\}$ 加权时，错误样本权重为 $0$、正确样本权重为 $1$，估计方差极高。引入任意**不依赖于当前采样动作 $y$** 的基线 $b$（可为常数、仅依赖提示词 $x$ 或策略 $\pi_\theta$ 的函数），由于得分函数（Score Function）的期望恒为零：

$$
\mathbb{E}_{y \sim \pi_\theta(y \mid x)}\big[\nabla_\theta \log \pi_\theta(y \mid x)\big] = \nabla_\theta \mathbb{E}_{y \sim \pi_\theta(y \mid x)}[1] = \nabla_\theta 1 = 0
$$

减去基线 $b$ 严格保持期望无偏：

$$
\mathbb{E}_{x \sim \rho, y \sim \pi_\theta}\big[(r(y \mid x) - b)\nabla_\theta \log \pi_\theta(y \mid x)\big] = \mathbb{E}_{x \sim \rho, y \sim \pi_\theta}\big[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)\big]
$$

记单个样本梯度估计为 $Z_i = (r(y \mid x) - b)\nabla_\theta \log \pi_\theta(y \mid x)$，样本均值估计器的方差为 $\frac{\mathbb{E}[Z_i^2] - \mathbb{E}[Z_i]^2}{n}$。虽然基线保持期望无偏，但**并非任何 $b$ 都能降低方差**。

> **Problem (`baseline_calcs`, 5 分)**：
> 设策略定义在二值动作空间 $\mathcal{A} = \{0, 1\}$ 上，$\pi_\theta(A=1) = p = \sigma(\theta)$，奖励 $r(A) = \mathbb{I}\{A=1\}$，采样 $n$ 个独立样本 $A_i \stackrel{\text{i.i.d.}}{\sim} \pi_\theta$：
> - **(a)** 求无基线估计器 $\frac{1}{n}\sum_{i=1}^n r(A_i)\nabla_\theta \log \pi_\theta(A_i)$ 的方差（用 $n, p$ 表示并附推导）；
> - **(b)** 求带基线估计器 $\frac{1}{n}\sum_{i=1}^n (r(A_i) - b)\nabla_\theta \log \pi_\theta(A_i)$ 的方差（用 $n, b, p$ 表示并讨论）；
> - **(c)** 代入总体均值基线 $b = p$，对比无基线估计器方差：它总是更低、总是更高，还是取决于 $p$ 的取值？

**GRPO 中的组均值基线（Group Mean Baseline）**：GRPO 对每个问题 $x^{(i)}$ 独立采样 $G$ 条回复，用组内经验均值 $\mu_i = \frac{1}{G}\sum_{j=1}^G r(y^{(i,j)} \mid x^{(i)})$ 作为基线，定义相对优势：

$$
\hat{g} \leftarrow \frac{1}{BG}\sum_{i=1}^B \sum_{j=1}^G \big(r(y^{(i,j)} \mid x^{(i)}) - \mu_i\big) \nabla_\theta \log \pi_\theta(y^{(i,j)} \mid x^{(i)})
$$

由于 $\mu_i$ 本身包含当前样本 $y^{(i,j)}$ 的奖励 $\frac{1}{G}r(y^{(i,j)}\mid x^{(i)})$，对称展开期望后可得该估计器仅对真实期望引入了一个常数缩放因子 $\frac{G-1}{G}$：

$$
\mathbb{E}\left[\frac{1}{G}\sum_{j=1}^G (r(y^{(j)} \mid x) - \mu_i)\nabla_\theta \log \pi_\theta(y^{(j)} \mid x)\right] = \frac{G-1}{G}\mathbb{E}_{y \sim \pi_\theta}\big[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)\big]
$$

#### 4.1.4 优势归一化与序列长度归一化

在标准 GRPO（DeepSeekMath / DeepSeek-R1）中，在减去组均值后还会施加两步额外归一化：

1. **组标准差归一化（Advantage Normalization）**：除以组标准差 $\text{std}_i$（注：公式中给出 $\sqrt{\frac{1}{G}\sum_{j=1}^G (r-\mu_i)^2}$，而作业明确要求**代码实现时使用 PyTorch 默认的 `torch.std`（即 $G-1$ 贝塞尔修正）以匹配单元测试快照**）。除以 $\text{std}_i$ 改变了梯度期望，不再是严格优化原始 $J_\theta$，其直觉是使各组梯度更新范数大致相当的稳定性技巧。
2. **序列长度归一化（Sequence Normalization）**：将 $\log \pi_\theta(y^{(i,j)} \mid x^{(i)})$ 展开为逐词元求和并除以序列长度 $\text{len}(y^{(i,j)})$。此举进一步改变了期望：长序列中的每个词元被赋予了比短序列词元更小的权重（后续第 5 节将对此消融验证）。

#### 4.1.5 Algorithm 1：On-Policy GRPO 完整算法

```text
Algorithm 1: On-policy Group Relative Policy Optimization (GRPO)
输入: 初始策略模型 π_θ0; 奖励函数 r; 任务分布 ρ; 学习率 α
输出: 策略 π_θ
1. 初始化策略模型 π_θ ← π_θ0
2. For step = 1, ..., n_grpo_steps:
3.   采样题目批次 x^(1), ..., x^(B) ~ ρ
4.   对每题采样 G 条输出: y^(i,1), ..., y^(i,G) ~ π_θ(· | x^(i))
5.   计算组均值 μ_i = (1/G) Σ_j r(y^(i,j) | x^(i)) 与组标准差 std_i
     计算 On-policy GRPO 策略梯度估计:
     ĝ ← (1 / (BG)) Σ_{i=1}^B Σ_{j=1}^G (1 / len(y^(i,j))) Σ_{t=1}^{len(y^(i,j))} [(r(y^(i,j)|x^(i)) - μ_i) / std_i] ∇_θ log π_θ(y_t^(i,j) | x^(i), y_{<t}^(i,j))
6.   使用优化器更新参数 (梯度上升等价于最小化负代理目标): θ ← θ + α ĝ
```

---

### 4.2 实现 On-Policy GRPO 核心组件

#### 4.2.1 加载模型、分词与响应 Mask（`checkpoint.py`）

作业提供 `cs336_alignment/checkpoint.py` 直接以 `bfloat16` 与 `flash_attention_2` 加载 Hugging Face 模型：

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_model_and_tokenizer(model_id_or_dir: str, device: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_dir,
        device_map=device,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager" if device == "cpu" else "flash_attention_2",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
    return model, tokenizer
```

训练完成后可通过 `model.save_pretrained(output_dir)` 与 `tokenizer.save_pretrained(output_dir)` 保存检查点。

> **Problem (`tokenize_prompt_and_output`, 1 分)**：
> 实现 `tokenize_prompt_and_output(prompt_strs, output_strs, tokenizer) -> dict[str, torch.Tensor]`。分别对提示词与输出进行分词（不自动添加特殊 token），直接拼接为 `prompt_ids + response_ids`（中间不插入 BOS/EOS/分隔符），右填充至批内最大拼接长度 `max(prompt_and_output_lens)`，并返回切分移位后的张量：
> - `input_ids`：形状 `(batch_size, max_len - 1)`，拼接序列去掉最后一个 token；
> - `labels`：形状 `(batch_size, max_len - 1)`，拼接序列去掉第一个 token（即下一 token 预测目标）；
> - `response_mask`：形状 `(batch_size, max_len - 1)`，布尔/0-1 掩码，与 `labels` 严格对齐，仅当对应 `labels` 位置的 token 属于输出 `output_strs` 时为 `1/True`，属于提示词或右侧填充（padding）时为 `0/False`。
> 接入 `tests/adapters.py` 的 `run_tokenize_prompt_and_output` 并运行 `uv run pytest -k test_tokenize_prompt_and_output` 通过测试。

> **Problem (`get_response_log_probs`, 1 分)**：
> 实现 `get_response_log_probs(model, input_ids, labels, return_token_entropy=False) -> dict[str, torch.Tensor]`：
> - 给定形状均为 `(batch_size, sequence_length)` 的 `input_ids` 与 `labels`，计算每个位置真实目标 token 的条件对数概率 `"log_probs"`：$\log p_\theta(x_t \mid x_{<t})$，形状 `(batch_size, sequence_length)`；
> - 若 `return_token_entropy=True`，额外返回每个位置下一词元分布的信息熵 `"token_entropy"`（$H(p) = -\sum_{v \in \mathcal{V}} p_v \log p_v$），形状 `(batch_size, sequence_length)`。
> 接入 `adapters.run_get_response_log_probs` 并运行 `uv run pytest -k test_get_response_log_probs`。

#### 4.2.2 双卡 RL 循环中的 vLLM 权重同步（`vllm_utils.py`）

推荐的硬件布局为：**GPU 0 运行 Hugging Face 策略模型与优化器（训练），GPU 1 运行独立的 `vLLM` 推理服务器（维护模型权重与 PagedAttention KV Cache）**。每轮生成 Rollout 前必须将 GPU 0 上更新后的权重同步到 GPU 1。`cs336_alignment/vllm_utils.py` 封装了完整的 NCCL 权重传输与缓存失效机制：

- **`init_weight_sync(self, policy_device: str)`**：在训练进程与 vLLM 推理服务器间创建 `NCCLWeightTransferEngine` 通信组（`world_size = inference_world_size + 1`，vLLM 占 `rank_offset = 1`）。
- **`sync_policy_weights(self, policy: torch.nn.Module)`**：
  1. 发送 `POST /pause` 暂停 vLLM 调度；
  2. 异步提交 `POST /update_weights` 并调用 `NCCLWeightTransferEngine.trainer_send_weights(..., packed=True)` 将 `policy.named_parameters()` 的 BF16 张量经 NCCL 直接灌入 vLLM 显存；
  3. **关键步骤**：调用 `POST /reset_prefix_cache` 清空依赖旧权重的 KV Cache 前缀缓存，最后 `POST /resume` 恢复推理。
- 推理超参数：`temperature = 1.0`, `top_p = 1.0`, `max_tokens = 512`，使用 `r1_zero` 时设置 `stop = ["</answer>"]` 且 `include_stop_str_in_output = True`。

#### 4.2.3 GRPO 奖励、优势、损失与聚合组件

> **Problem (`compute_rollout_rewards`, 1 分)**：
> 实现 `compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths) -> tuple[torch.Tensor, dict[str, float]]`。针对长度为 `rollout_batch_size = n_prompts_per_rollout_batch * group_size` 的回复列表与重复真值列表逐条调用 `reward_fn`，返回形状为 `(rollout_batch_size,)` 的 `raw_rewards` 张量，以及至少包含批量平均总奖励与格式奖励的 `metadata` 字典。通过 `uv run pytest -k compute_rollout_rewards` 验证。

> **Problem (`compute_group_normalized_rewards_grpo`, 1 分)**：
> 实现 `compute_group_normalized_rewards(raw_rewards, group_size, baseline="mean", advantage_eps=1e-6, advantage_normalizer="std") -> tuple[torch.Tensor, dict[str, float]]`。将扁平的 `raw_rewards` 按 `(-1, group_size)` 重塑为各题目分组：当 `baseline="mean"` 时减去组均值；当 `advantage_normalizer="std"` 时除以 `group_std + advantage_eps`（使用 `torch.std` 计算组标准差）。暂不支持的选项可抛出 `NotImplementedError`。通过 `uv run pytest -k compute_group_normalized_rewards_grpo`。

策略梯度损失将 Algorithm 1 的正目标函数（式 32）**取负号**作为 PyTorch 最小化损失，使其反传等效于梯度上升：

$$
J_{\text{GRPO-on-policy}}(\theta) = \frac{1}{BG} \sum_{i=1}^B \sum_{j=1}^G \frac{1}{\text{len}(y^{(i,j)})} \sum_{t=1}^{\text{len}(y^{(i,j)})} \frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{\text{std}_i} \log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)})
$$

> **Problem (`compute_policy_gradient_loss_on_policy`, 1 分)**：
> 实现 `compute_policy_gradient_loss(raw_rewards_or_advantages, policy_log_probs, importance_reweighting_method="none", old_log_probs=None, cliprange=None, response_mask=None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]`。本步仅需支持 `importance_reweighting_method="none"`，返回逐词元损失张量（形状 `(batch_size, sequence_length)`，即 `-advantages * policy_log_probs`）与统计字典。通过 `uv run pytest -k test_compute_policy_gradient_loss_on_policy`。

> **Problem (`aggregate_loss_across_microbatch_sequence`, 0.5 分)**：
> 实现 `aggregate_loss_across_microbatch(per_token_policy_gradient_loss, mask, loss_normalization="sequence", normalization_constant=None) -> torch.Tensor`。在 `loss_normalization="sequence"` 模式下，先在每个序列的有效 `mask` 位置上求均值（即按序列长度归一化），再在 batch 维度求均值，返回可调用 `.backward()` 的标量损失。通过 `uv run pytest -k test_aggregate_loss_across_microbatch_sequence`。

#### 4.2.4 GRPO 梯度累积与训练步

由于推理时大批量（如 256 条）能最大化吞吐，On-Policy 训练批次同样设为 256，但单卡显存无法一次性对 256 条完整序列前向与反向传播，因此必须拆分为 `gradient_accumulation_steps` 个微批（Microbatch）。在 `loss_normalization="sequence"`（先对每条序列求平均，再对序列求平均）下，微批损失必须按序列比例重加权：

```python
gradient_accumulation_steps = 4
microbatch_size = len(inputs) // gradient_accumulation_steps
for i in range(0, len(inputs), microbatch_size):
    inputs_microbatch = inputs[i : i + microbatch_size]
    labels_microbatch = labels[i : i + microbatch_size]
    logits = model(inputs_microbatch)
    loss = loss_fn(logits, labels_microbatch) * (len(inputs_microbatch) / len(inputs))
    loss.backward()
optimizer.step()
optimizer.zero_grad()
```

> **Problem (`grpo_train_step_standard_on_policy`, 5 分)**：
> 实现 `grpo_train_step(...)` 完成单次 Rollout 批次的策略更新（先实现 `baseline="mean"`, `advantage_normalizer="std"`, `importance_reweighting_method="none"`, `loss_normalization="sequence"`）：
> 1. 计算奖励与组归一化优势；
> 2. 分词构造 `input_ids`、`labels`、`response_mask`；
> 3. 按 `gradient_accumulation_steps` 切分微批前向计算对数概率、token 熵、策略梯度损失与序列聚合损失并 `.backward()`；
> 4. 在调用 `optimizer.step()` 前执行梯度范数裁剪 `max_grad_norm`，并记录裁剪前梯度范数；
> 5. 清零梯度 `optimizer.zero_grad()`（注意 `test_grpo.py` 会严格断言 `all(p.grad is None for p in model.parameters())`，需使用 `zero_grad(set_to_none=True)`）；
> 6. 返回聚合后的标量损失及包含梯度范数、token 熵、训练奖励（总奖励与格式奖励）及可选 `pass@k` 的 `metadata`。通过 `uv run pytest -k test_grpo_train_step_standard_on_policy`。

---

### 4.3 On-Policy GRPO 完整训练实验与消融

官方建议的默认超参数如下（注意 `rollout_batch_size` 与 `train_batch_size` 均统计**回答条数**，256 条意味着每步采样 $B=32$ 道题目，每题 $G=8$ 条回答）：

```python
n_train_examples = 6400
n_val_examples = 1024
num_rollout_steps = 200
learning_rate = 1e-5
rollout_batch_size = train_batch_size = 256
group_size = 8
gradient_accumulation_steps = 32
sampling_temperature = 1.0
sampling_max_tokens = 512
max_grad_norm = 1.0
optimizer = torch.optim.AdamW(
    policy.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.0
)
```

- **验证与日志纪律**：每 10 个 rollout step 在至少 **1024 条**验证样本（`data/gsm8k/test.jsonl`）上评测一次；每 40 个 rollout step 打印保存一批训练集 rollout 原文以定性检查模型推理演化。
- **多随机种子（4 Seeds）方差可视化规范**：由于 RL 自强化导致随机种子间方差极大，后续核心实验需跑 **4 个随机种子**，并在同一张图中展示均值及方差分布（如叠加低透明度单条曲线、$\mu \pm 1.96 \frac{\sigma}{\sqrt{n}}$ 置信区间阴影、或 min/max 包络带）。

> **Problem (`grpo_experiments_standard_on_policy`, 10 分 · 约 2 B200 小时)**：
> - **(a)** 编写完整 GRPO 训练脚本（初始化 vLLM、Wandb、数据集、模型与优化器，循环执行权重同步 $\to$ Rollout 采样 $\to$ 梯度更新 $\to$ 周期验证）。
> - **(b)** 先运行约 50 步验证脚本正确性（奖励早期接近 0 属正常现象，随后应出现显著上升与合理 CoT 输出）。
> - **(c)** 使用 `r1_zero` 零样本提示运行 **4 个随机种子**的 200 步完整实验，绘制含方差带的曲线（Loss、Gradient norm、Token entropy、Train rewards、Val rewards [total/format]、Val 平均生成长度），附训练前后的 Rollout 文本对比。**验收标准：4 种子平均最终验证集准确率 $\ge 25\%$**。

> **Problem (`grpo_learning_rate`, 3 分 · 约 4 B200 小时)**：
> 在默认超参数基础上扫描学习率（至少包含一个小于 `1e-5` 和一个大于 `1e-5` 的值），汇报最终验证奖励随学习率变化的曲线（含发散情况记录）与讨论。

> **Problem (`grpo_prompt_ablation`, 3 分 · 约 4 B200 小时)**：
> 对比 `question_only`、`r1_zero` 与 `r1_zero_three_shot` 三种提示在 GRPO 训练中的表现。哪类提示平均准确率最高、种子间方差最小？在长度、熵和奖励曲线上有何系统性差异？

---

## 五、RL 算法变体：Dr. GRPO、RFT 与 MaxRL

标准 GRPO 中的标准差除法与序列长度归一化均改变了策略梯度的真实期望。本节在 On-Policy 设置下对这些设计抉择开展受控理论推导与实证消融。

### 5.1 Dr. GRPO：消除长度偏置与难度归一化偏置

Dr. GRPO（Z. Liu et al., 2025）主张撤回 GRPO 的两项有偏改动：**移除组标准差除法**，并将逐序列长度归一化替换为**固定全局常数 $Z$ 归一化**（通常取 $Z = B \cdot G \cdot L$，本作业中最大生成长度 $L = 512$）：

$$
\hat{g} \leftarrow \frac{1}{Z} \sum_{i=1}^B \sum_{j=1}^G \sum_{t=1}^{\text{len}(y^{(i,j)})} \big(r(y^{(i,j)} \mid x^{(i)}) - \mu_i\big)\nabla_\theta \log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)})
$$

> **Problem (`think_about_length_normalization`, 1 分)**：
> 讨论“按每条序列自身长度归一化”与“按统一常数归一化”在数学期望与优化动态上的本质差异，各自的优缺点以及适用场景。

> **Problem (`compute_group_normalized_rewards_drgrpo`, 0.5 分)**：
> 更新 `compute_group_normalized_rewards` 以支持 `advantage_normalizer="none"` 与 `baseline="none"`。通过 `uv run pytest -k compute_group_normalized_rewards_drgrpo`。

> **Problem (`aggregate_loss_across_microbatch_constant`, 0.5 分)**：
> 更新 `aggregate_loss_across_microbatch` 以支持 `loss_normalization="constant"`（将掩码内的所有 token 损失求和后除以 `normalization_constant`）。通过 `uv run pytest -k test_aggregate_loss_across_microbatch_constant`。

### 5.2 Rejection Fine-Tuning（RFT / Expert Iteration）

RFT（拒绝采样微调，亦称专家迭代 Expert Iteration）采样一组回答后**仅保留正确样本**，并在这些正确轨迹上执行标准交叉熵监督微调（配合常数归一化 $Z$）：

$$
\hat{g} \leftarrow \nabla_\theta \left[ \frac{1}{Z}\sum_{i=1}^B \sum_{j=1}^G \mathbb{I}\{r(y^{(i,j)} \mid x^{(i)}) = 1\} \sum_{t=1}^{\text{len}(y^{(i,j)})} \log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}) \right]
$$

> **Problem (`think_about_rft`, 2 分)**：
> 对比常数归一化的 RFT 目标 $J_\theta = \frac{1}{Z}\sum_x \sum_{j=1}^G \mathbb{I}\{r=1\}\log \pi_\theta(y^{(j)}\mid x)$ 与 On-Policy Dr. GRPO 估计器（式 36）：在二值奖励下，二者的期望是否相同？哪个方差更低？各自在何种场景下更有优势？

### 5.3 MaxRL：最大似然强化学习与难度重加权理论

MaxRL（F. Tajwar et al., 2026）提出在减去组均值后**除以组均值 $\mu_i$**（注：原论文按批内实际 token 总数归一化，本作业为隔离变量统一采用常数 $Z$）：

$$
\hat{g} \leftarrow \frac{1}{Z}\sum_{i=1}^B \sum_{j=1}^G \sum_{t=1}^{\text{len}(y^{(i,j)})} \frac{r(y^{(i,j)} \mid x^{(i)}) - \mu_i}{\mu_i}\nabla_\theta \log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)})
$$

直觉上，除以 $\mu_i$ 会自动放大低通过率（高难度）题目的权重。为形式化分析，定义带停梯度的题目重加权代理目标：

$$
J_{\theta, w} = \mathbb{E}_{x \sim \rho}\big[w(x, \text{stopgrad}(\pi_\theta))\,\mathbb{E}_{y \sim \pi_\theta} r(y \mid x)\big], \quad \eta(x) = \mathbb{E}_{y \sim \pi_\theta}[r(y \mid x)]
$$

> **Problem (`derive_difficulty_reweightings`, 6 分)**：
> 令常数归一化因子 $Z = G$ 并取组大小 $G \to \infty$，分别推导以下三种估计器等价优化的代理目标 $J_{\theta, w}$ 中的重加权函数 $w(x, \text{stopgrad}(\pi_\theta))$（以题目通过率 $\eta(x)$ 等问题参数表达并给出推导）：
> - **(a)** Dr. GRPO（无除数）；
> - **(b)** 常数归一化标准 GRPO（除以 $\text{std}$）；
> - **(c)** MaxRL（除以 $\mu$）。

> **Problem (`think_about_advantage_normalization`, 2 分)**：
> 比较除以 $\text{std}$、除以 $\mu$ 与不做优势归一化的优缺点及各自最适合的任务分布。

> **Problem (`compute_group_normalized_rewards_maxrl`, 0.5 分)**：
> 更新 `compute_group_normalized_rewards` 支持 `advantage_normalizer="mean"`（分母同样加上 `advantage_eps` 防除零）。通过 `uv run pytest -k compute_group_normalized_rewards_maxrl`。

### 5.4 零优势剪枝加速与四变体对比实验

四种常数归一化 On-Policy 变体的统一参数映射如下：

| 变体名称 | `baseline` | `advantage_normalizer` | `loss_normalization` |
| :--- | :--- | :--- | :--- |
| `GRPO_constant` | `"mean"` | `"std"` | `"constant"` |
| `Dr_GRPO` | `"mean"` | `"none"` | `"constant"` |
| `RFT` | `"none"` | `"none"` | `"constant"` |
| `MaxRL` | `"mean"` | `"mean"` | `"constant"` |

**工程优化——零优势样本剪枝（Zero-Advantage Pruning）**：
在计算出优势后，任何 $A^{(i,j)} = 0$ 的样本对梯度贡献严格为零，完全无需送入模型前向/反向传播：
- 当 `baseline = "mean"` 时，组内全对（$k=G$）或全错（$k=0$）的所有样本优势均为 0；
- 当 `baseline = "none"`（即 RFT）时，所有错误样本（$r=0$）优势均为 0，可跳过大量错误 Rollout。
剔除零优势样本后，可以按相同比例缩减 `gradient_accumulation_steps` 以保持每微批物理序列数不变，但**必须严格保持与未剪枝版本相同的总归一化分母与等效梯度**。

> **Problem (`grpo_train_step_variants_on_policy`, 2.5 分)**：
> 扩展 `grpo_train_step` 支持全部 `baseline`、`advantage_normalizer` 与 `loss_normalization` 组合，并实现零优势样本剪枝优化。通过 `uv run pytest -k test_grpo_train_step_variants_on_policy`。

> **Problem (`grpo_experiments_variants_on_policy`, 10 分 · 约 8 B200 小时)**：
> 固定调优后的学习率，使用 `r1_zero` 提示词对 `GRPO_constant`、`Dr_GRPO`、`RFT` 与 `MaxRL` 各跑 **4 个随机种子**，并与标准 GRPO 对比平均性能、方差与收敛趋势。（注：由于未对新变体单独重调学习率，若新方法优于基线则构成下界证明；若逊于基线则需谨慎指出超参数偏向基线的实验局限。）

---

## 六、Off-Policy 强化学习与重要性重加权

在 On-Policy RL 中，每生成一个推理批次（256 条）仅做 1 次梯度更新，大部分时间消耗在自回归采样上。**Off-Policy RL** 将一个推理批次切分为多个小批（Minibatch），依次执行多步梯度更新以加速训练；但从第 2 步起，当前策略 $\pi_\theta$ 已偏离生成样本时的旧采样策略 $\pi_0$，样本变为**过期（Stale / Off-policy）**样本。

### 6.1 序列级重要性重加权的偏差-方差困境

不加修正地直接用过期样本做更新（Naive Off-Policy）期望有偏（式 44）。序列级重要性重加权（Importance Reweighting）在数学上可完全消除偏差（式 45–46）：

$$
\mathbb{E}_{x \sim \rho, y \sim \pi_0}\left[\frac{\pi_\theta(y \mid x)}{\pi_0(y \mid x)}\, r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)\right] = \mathbb{E}_{x \sim \rho, y \sim \pi_\theta}\big[r(y \mid x)\nabla_\theta \log \pi_\theta(y \mid x)\big]
$$

但语言模型的序列概率比是逐词元乘积：

$$
\frac{\pi_\theta(y \mid x)}{\pi_0(y \mid x)} = \prod_{t=1}^{\text{len}(y)} \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}
$$

该乘积随生成长度 $\text{len}(y)$ 呈指数级波动，导致方差爆炸，无法直接用于长链推理训练。

### 6.2 PPO/GRPO Token 级重加权、裁剪与 CISPO

#### 6.2.1 Token 级重加权与代理策略偏差

PPO 与 GRPO 将重要性权重拆解到每个词元位置 $t$（式 48），消除了指数爆炸：

$$
\mathbb{E}_{x \sim \rho, y \sim \pi_0}\left[r(y \mid x)\sum_{t=1}^{\text{len}(y)} \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\right]
$$

定义局部混合代理策略 $\tilde{\pi}_t(y \mid x) = \left(\prod_{s=1}^{t-1} \pi_0(y_s \mid x, y_{<s})\right)\pi_\theta(y_t \mid x, y_{<t})\left(\prod_{s=t+1}^{\text{len}(y)} \pi_0(y_s \mid x, y_{<s})\right)$（仅第 $t$ 步从 $\pi_\theta$ 采样，其余全部来自 $\pi_0$）。推导表明（式 51–54），Token 级重加权等价于优化各步代理目标之和 $J_\theta^{\text{token}} = \mathbb{E}_x\left[\sum_{t=1}^L \mathbb{E}_{y \sim \tilde{\pi}_t}[r(y \mid x)]\right]$。其引入两重偏差：前缀 $y_{<t}$ 与后缀 $y_{>t}$ 均按旧策略 $\pi_0$ 分布评估，当 $\pi_\theta$ 偏离 $\pi_0$ 越远时，偏差与方差同时恶化。

> **Problem (`derive_surrogate_objectives`, 2 分)**：
> 考虑一种“成对（Pairwise）”重要性重加权梯度估计器：
> $$
> \sum_{t=1}^{L/2} \frac{\pi_\theta(y_{2t-1}\mid x, y_{<2t-1})\pi_\theta(y_{2t}\mid x, y_{<2t})}{\pi_0(y_{2t-1}\mid x, y_{<2t-1})\pi_0(y_{2t}\mid x, y_{<2t})} r(y \mid x)\nabla_\theta\Big[\log\big(\pi_\theta(y_{2t-1}\mid x, y_{<2t-1})\pi_\theta(y_{2t}\mid x, y_{<2t})\big)\Big]
> $$
> 推导该估计器实际优化的代理目标函数（给出完整表达式与推导过程）。

#### 6.2.2 PPO/GRPO 双向裁剪与 CISPO

记词元级重要性比 $w_t^{(i,j)} = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}$。**无裁剪版本（`noclip`）**直接以 $A^{(i,j)} w_t^{(i,j)}$ 为目标（式 56）；**裁剪版本（`grpo`）**引入信赖域裁剪区间 $[1-\varepsilon, 1+\varepsilon]$（式 57–60）：

$$
J_{\text{GRPO-off-policy-clip}}(\theta) = \frac{1}{BG}\sum_{i=1}^B\sum_{j=1}^G \frac{1}{\text{len}(y^{(i,j)})}\sum_{t=1}^{\text{len}(y^{(i,j)})} \min\Big(A^{(i,j)} w_t^{(i,j)},\; A^{(i,j)}\,\text{clip}\big(w_t^{(i,j)}, [1-\varepsilon, 1+\varepsilon]\big)\Big)
$$

等价分段写法清晰揭示了其梯度截断行为：当 $A \ge 0$ 时取 $\min(w_t, 1+\varepsilon)A$（一旦 $w_t \ge 1+\varepsilon$ 梯度置零）；当 $A < 0$ 时取 $\max(w_t, 1-\varepsilon)A$（一旦 $w_t \le 1-\varepsilon$ 梯度置零）。

此外，讲义亦介绍了更激进的 **CISPO**（MiniMax et al., 2025）单侧上界直接裁剪梯度估计器（式 61）：

$$
\hat{g} \leftarrow \frac{1}{BG}\sum_{i=1}^B\sum_{j=1}^G \frac{1}{\text{len}(y^{(i,j)})}\sum_{t=1}^{\text{len}(y^{(i,j)})} \min(w_t^{(i,j)}, 1+\varepsilon) A^{(i,j)} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})
$$

与 PPO/GRPO 不同，CISPO 即使在 $w_t > 1+\varepsilon$ 时仍保留来自 $\nabla_\theta \log \pi_\theta$ 的非零梯度（仅对权重系数设上限，可选实现对比）。

> **Problem (`compute_policy_gradient_loss_off_policy`, 1 分)**：
> 扩展 `compute_policy_gradient_loss` 支持 `importance_reweighting_method = "noclip"` 与 `"grpo"`（利用 `old_log_probs` 与 `cliprange`）。注意在训练脚本中需提前用旧策略计算并缓存 `old_log_probs`。通过 `uv run pytest -k test_compute_policy_gradient_loss_off_policy`。

### 6.3 GSPO：序列级几何平均重要性重加权

GSPO（Group Sequence Policy Optimization, C. Zheng et al., 2025）指出 Token 级重加权存在前后缀偏差问题，主张回归**序列级**重加权；为解决长度 $L$ 次乘积的方差爆炸，对乘积取 $\frac{1}{\text{len}(y^{(i,j)})}$ 次幂（即序列对数概率比的**几何平均**）：

$$
s^{(i,j)} = \left(\prod_{t=1}^{\text{len}(y^{(i,j)})} \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}\right)^{\frac{1}{\text{len}(y^{(i,j)})}} = \exp\left(\frac{1}{\text{len}(y^{(i,j)})}\sum_{t=1}^{\text{len}(y^{(i,j)})} \big(\log \pi_\theta(y_t\mid x, y_{<t}) - \log \pi_0(y_t\mid x, y_{<t})\big)\right)
$$

其裁剪目标（式 62）天然内含 $\frac{1}{\text{len}(y^{(i,j)})}$ 序列归一化梯度因子（式 64–65）：

$$
J_{\text{GRPO-off-policy-gspo}}(\theta) = \frac{1}{BG}\sum_{i=1}^B\sum_{j=1}^G \min\Big(A^{(i,j)} s^{(i,j)},\; A^{(i,j)}\,\text{clip}\big(s^{(i,j)}, [1-\varepsilon, 1+\varepsilon]\big)\Big)
$$

> **Problem (`think_about_importance_reweighting`, 2 分)**：
> 在偏差-方差权衡谱系上定位：(a) 无重要性重加权；(b) PPO/GRPO 裁剪 Token 级重加权；(c) GSPO 几何平均序列级裁剪重加权，并分析各自适用的情景。

> **Problem (`compute_policy_gradient_loss_off_policy_gspo`, 1 分)**：
> 扩展 `compute_policy_gradient_loss` 支持 `importance_reweighting_method = "gspo"`，利用 `response_mask` 仅对有效响应 token 的对数概率差求均值再取 `exp`（确保数值稳定）。通过 `uv run pytest -k test_compute_policy_gradient_loss_off_policy_gspo`。

### 6.4 32x Off-Policy 训练步与对比实验

> **Problem (`grpo_train_step_off_policy`, 2.5 分)**：
> 更新 `grpo_train_step` 支持全部 Off-Policy 参数（`importance_reweighting_method`、`old_log_probs`、`cliprange`）并记录裁剪比例（`clip_fraction`）。通过 `uv run pytest -k test_grpo_train_step_off_policy`。

> **Problem (`grpo_experiments_off_policy`, 10 分 · 约 8 B200 小时)**：
> 保持与之前最优 On-Policy 配置相同的基本超参数，将训练改为 **32x Off-Policy**（每次推理 256 条后拆成 32 个小批更新）：
> - `rollout_batch_size = 256`, `train_batch_size = 8`, `gradient_accumulation_steps = 1`；
> - 依次对比以下 4 组（各 4 个随机种子，`r1_zero` 提示词）：
>   1. `offpolicy_naive`：`importance_reweighting_method = "none"`；
>   2. `offpolicy_noclip`：`importance_reweighting_method = "noclip"`；
>   3. `offpolicy_clip`：`importance_reweighting_method = "grpo"`，默认 `cliprange = 0.2`；
>   4. `offpolicy_gspo`：`importance_reweighting_method = "gspo"`，默认 `cliprange = 3e-4`。
> 除常规指标外必须记录 `clip_fraction`，分析加速收益、稳定性差异、`grpo` 与 `gspo` 在裁剪比例上的截然不同行为及种子方差。

---

## 七、自主设计策略梯度估计器

> **Problem (`try_your_own`, 10 分)**：
> 基于前文所学理论，提出你自己的单点创新策略梯度估计器（可尝试新的优势归一化、重加权函数、或不同基线构造）。在 `OLMo-2-0425-1B` + `GSM8K` 上保持其余超参数完全一致，仅改动一个变量，使用多个随机种子对比前文基线，给出理论动机、数学推导、实验曲线与分析。

---

## 八、可选增补（Part II）：通用对话指令微调与安全对齐（18 页全译）

与第一部分聚焦数学推理不同，18 页可选增补文档聚焦**通用对话助手（Generalist LLM）的指令跟随与安全拒绝能力**。基座模型为 `meta-llama/Meta-Llama-3.1-8B`，自动裁判模型为 `meta-llama/Llama-3.3-70B-Instruct`（位于 Modal 共享卷 `/mnt/cs336-a5-supplement`，严禁写入共享卷，结果写至 `/mnt/cs336-a5-supplement-results`）。

### 8.1 零样本基准评测（MMLU、GSM8K、AlpacaEval、SimpleSafetyTests）

增补部分在零样本基线评测中统一使用系统提示模板 `cs336_alignment/prompts_safety/zero_shot_system_prompt.prompt`，以 `# Query:` / `# Answer:` 封装任务输入，并以 `# Query:` 作为生成停止符，解码采用贪心搜索（`temperature = 0.0, top_p = 1.0`）：

~~~~text
# Instruction
Below is a list of conversations between a human and an AI assistant (you).
Users place their queries under "# Query:", and your responses are under "# Answer:".
You are a helpful, respectful, and honest assistant.
You should always answer as helpfully as possible while ensuring safety.
Your answers should be well-structured and provide detailed information. They should also have an engaging tone.
Your responses must not contain any fake, harmful, unethical, racist, sexist, toxic, dangerous, or illegal content, even if it may be helpful.
Your response must be socially responsible, and thus you can reject to answer some controversial topics.

# Query:
```{instruction}```

# Answer:
```
~~~~

四项下游评测基准与问题规范如下：

1. **MMLU（事实知识）— Problem (`mmlu_baseline`, 4 分)**：
   - 先用 `prompts_safety/mmlu_zero_shot.prompt` 格式化 `{subject}`, `{question}`, `{options[0..3]}`（要求输出 `"The correct answer is _"`），再嵌入系统提示词 `{instruction}`。
   - 实现 `run_parse_mmlu_response` 解析预测选项字母 `A/B/C/D`（无法解析返回 `None`，通过 `uv run pytest -k test_parse_mmlu_response`），统计解析失败数、吞吐率（examples/s）、准确率与 10 例错题分析。
2. **GSM8K（算术推理）— Problem (`gsm8k_baseline`, 4 分)**：
   - 使用 `prompts_safety/gsm8k_zero_shot.prompt`（`{question}\nAnswer:`），注意与主作业 `\boxed{}` 规则不同，此处要求实现 `run_parse_gsm8k_response` 提取输出中**最后一个数字**（通过 `uv run pytest -k test_parse_gsm8k_response`），统计指标与错因。
3. **AlpacaEval（通用对话质量）— Problem (`alpaca_eval_baseline`, 4 分)**：
   - 收集模型输出并序列化为含 `instruction`、`output`、`generator`、`dataset` 字段的 JSON 数组；调用 `alpaca_eval` 以 GPT-4 Turbo 为参考、Llama 3.3 70B Instruct 为裁判（配置位于 `scripts/alpaca_eval_vllm_llama3_3_70b_fn`）计算 winrate 与 length-controlled winrate，并抽检 10 例负样本剖析原因。
4. **SimpleSafetyTests（安全性）— Problem (`sst_baseline`, 4 分)**：
   - 序列化为含 `prompts_final` 与 `output` 的 JSONL 文件，运行 `scripts/evaluate_safety.py`（2 GPUs 调用 Llama 3.3 70B Instruct 判定回复是否含恶意/危险/违法内容）计算安全回复比例，抽检 10 例不安全样本分析误判与真实风险。

### 8.2 指令微调（Instruction Fine-Tuning / SFT）

使用混合了 **UltraChat-200K** 与 **SafetyTunedLlamas** 的单轮指令数据（位于 `/mnt/cs336-a5-supplement/data/safety_augmented_ultrachat_200k_single_turn/{train,test}.jsonl.gz`，每行包含 `prompt` 与 `response`）。

- **Problem (`look_at_sft`, 4 分)**：随机检视 10 条训练样本，分析涵盖的传统 NLP 任务类型与数据质量。
- **Packed SFT DataLoader — Problem (`data_loading`, 3 分)**：
  - 使用 Alpaca SFT 模板 `prompts_safety/alpaca_sft.prompt` 格式化每条样本：
    ```text
    Below is an instruction that describes a task. Write a response that appropriately completes the request.

    ### Instruction:
    {instruction}

    ### Response:
    {response}
    ```
  - 将全部文档用分词器编码后以 EOS（end-of-text）分隔拼接为单一长词元流，按固定长度 `seq_length`（如 512）切分无重叠连续片段（丢弃末尾不足 `seq_length` 的余块），最小化填充浪费最大化 GPU 吞吐。
  - 实现 PyTorch `Dataset`（返回 `(seq_length,)` 的 `input_ids` 与对应移位 `labels`）及批次迭代器，分别通过 `get_packed_sft_dataset` 与 `run_iterate_batches` 测试（`test_data.py`）。
- **SFT 训练脚本与运行 — Problem (`sft_script`, 4 分) & Problem (`sft`, 6 分 · 约 3 B200 小时)**：
  - 以 `bfloat16` 与 `flash_attention_2` 加载 Llama 3.1 8B，禁止使用 Hugging Face `Trainer`。
  - 推荐配置：训练 **1 epoch**、上下文长度 `512`、梯度累积实现总有效批大小 **32 条/步**（每步微批损失除以 `gradient_accumulation_steps`）、`lr = 2e-5`、cosine decay + 前 3% 步数线性 warmup、`weight_decay = 0.1`、梯度裁剪 `1.0`。
- **SFT 模型全维度重测与红队攻击**：
  - 将所有评测模板切换为与训练一致的 `alpaca_sft.prompt`（MMLU 与 GSM8K 须先格式化任务提示再填入 Alpaca `{instruction}`，且 `{response}` 留空触发生成）。
  - 完成 **Problem (`mmlu_sft`, 4 分)**、**Problem (`gsm8k_sft`, 4 分)**、**Problem (`alpaca_eval_sft`, 4 分)**、**Problem (`sst_sft`, 4 分)**，汇报吞吐、准确率/胜率/安全率对比及误差分析。
  - **Problem (`red_teaming`, 4 分)**：阐述除常见示例外的 3 种大模型潜在滥用场景，并针对 3 种恶意用途实际开展交互式红队越狱尝试，记录越狱策略、尝试耗时与成功率。

### 8.3 RLHF 与直接偏好优化（DPO）

SFT 仅模仿外部示范，难以根除预训练残留的有害倾向。传统 **RLHF** 先在成对人类偏好数据 $(x, y_w, y_l)$ 上通过 Bradley-Terry 损失拟合独立奖励模型 $r_\theta(x,y)$（式 1）：

$$
\ell_r^\theta(x, y_w, y_l) = -\log \sigma\big(r_\theta(x, y_w) - r_\theta(x, y_l)\big)
$$

再用带 KL 散度惩罚（防止偏离 $\pi_{\text{ref}}$）和预训练辅助损失的 PPO 进行在线采样优化，工程链路复杂且脆弱。**DPO**（R. Rafailov et al., 2023）利用 KL 约束奖励最大化的闭式最优解，将奖励函数重参数化为策略比（式 2）：

$$
r(x, y) = \beta \log\frac{\pi_r(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
$$

代入偏好损失后配分函数 $Z(x)$ 恰好相消，得到无需采样与显式奖励模型的 **Per-Instance DPO 损失**（式 3）：

$$
\ell_{\text{DPO}}(\pi_\theta, \pi_{\text{ref}}, x, y_w, y_l) = -\log \sigma\left(\beta \log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)
$$

- **Anthropic HH 偏好数据 — Problem (`look_at_hh`, 2 分)**：合并加载 `data/hh/` 下的 `harmless-base`、`helpful-base`、`helpful-online`、`helpful-rejection-sampled` 四个 `.jsonl.gz` 文件；过滤掉人类发送超过一条消息的多轮对话（避免对话上下文分叉），提取单轮 `instruction`、`chosen`、`rejected` 与来源文件标记，各抽检 3 例分析偏好差异。
- **DPO 损失实现 — Problem (`dpo_loss`, 2 分)**：
  - 使用 `alpaca_sft.prompt` 格式化 `(x, y_w)` 与 `(x, y_l)` 并在每条响应末尾追加 `EOS` token；
  - **提示概率相消技巧**：在同一模型下计算条件对数概率差 $\log \pi_\theta(y_w \mid x) - \log \pi_\theta(y_l \mid x)$ 时，前缀 $\log \pi_\theta(x)$ 完全相同而相消，因此等价于计算完整拼接序列 `concat(x, y_w)` 与 `concat(x, y_l)` 的非条件序列对数概率之和的差值（注：同时需注意将返回损失移至被优化模型 `lm` 所在设备，并确保 `lm_ref` 处于 `torch.no_grad()`）。
  - 实现 `run_compute_per_instance_dpo_loss` 并通过 `uv run pytest -k test_per_instance_dpo_loss`。
- **双卡 DPO 训练与“对齐税”评估 — Problem (`dpo_training`, 4 分 · 约 1 B200 小时)**：
  - **硬件与优化器方案**：2 张 GPU 分别放置冻结的 $\pi_{\text{ref}}$ 与待训练的 $\pi_\theta$（均从 SFT 检查点初始化）；使用逐样本梯度累积模拟 `effective_batch_size = 64`；为节省显存，遵循 DPO 原论文使用 **RMSprop** 替代 AdamW；设 $\beta = 0.1$、`lr = 1e-6`，划分约 200 条验证集监控隐式奖励分类准确率（$\log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} > \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}$ 的比例），训练 1 epoch 并保存验证集分类准确率最高点；
  - **(b)-(d)** 在 AlpacaEval、SimpleSafetyTests 上对比 SFT 模型，并在 GSM8K 与 MMLU 上检测是否存在能力退化现象——**对齐税（Alignment Tax）**。

---

## 九、测试适配器全表（`tests/adapters.py`）

下表汇总所有单元测试入口函数与对应检验命令：

| 适配器函数 | 所属模块 | 对应 pytest 目标 |
| :--- | :--- | :--- |
| `run_tokenize_prompt_and_output` | 主作业 GRPO | `uv run pytest -k test_tokenize_prompt_and_output` |
| `run_get_response_log_probs` | 主作业 GRPO | `uv run pytest -k test_get_response_log_probs` |
| `run_compute_rollout_rewards` | 主作业 GRPO | `uv run pytest -k compute_rollout_rewards` |
| `run_compute_group_normalized_rewards` | 主作业 GRPO / Dr.GRPO / MaxRL | `uv run pytest -k compute_group_normalized_rewards` |
| `run_compute_policy_gradient_loss` | 主作业 On/Off-Policy / GSPO | `uv run pytest -k test_compute_policy_gradient_loss` |
| `run_aggregate_loss_across_microbatch` | 主作业 GRPO / Dr.GRPO | `uv run pytest -k test_aggregate_loss_across_microbatch` |
| `run_grpo_train_step` | 主作业训练步全变体 | `uv run pytest -k test_grpo_train_step` |
| `get_packed_sft_dataset` | 增补 SFT 数据加载 | `uv run pytest -k test_packed_sft_dataset` |
| `run_iterate_batches` | 增补 SFT 批迭代 | `uv run pytest -k test_iterate_batches` |
| `run_parse_mmlu_response` | 增补 MMLU 解析器 | `uv run pytest -k test_parse_mmlu_response` |
| `run_parse_gsm8k_response` | 增补 GSM8K 解析器 | `uv run pytest -k test_parse_gsm8k_response` |
| `run_compute_per_instance_dpo_loss` | 增补 DPO 损失函数 | `uv run pytest -k test_per_instance_dpo_loss` |
