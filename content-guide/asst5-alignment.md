Assignment 5 把前四次作业构建的预训练基座模型真正推向“可执行下游任务、会自主推理且安全对齐”的后训练阶段。主作业聚焦 **RLVR（可验证奖励强化学习）与 GRPO 系统工程**，增补部分聚焦 **SFT 指令微调与 DPO 偏好对齐**。本精学指南从**双卡异步/NCCL 权重同步机制**、**Token 移位掩码（`response_mask`）与长度归一化偏差**、**难度重加权与 Off-Policy 信赖域稳定性**三个核心工程维度展开完整推导与排错实战。

---

## 一、全局定位：从预训练到推理 RL 的系统闭环

在预训练（A1–A4）阶段，模型通过自回归交叉熵在静态语料上学习广谱分布（Coverage）；而在数学推理强化学习（A5）中，我们没有参考推理链（CoT）标签，只能根据最终输出对错获得 $\{0, 1\}$ 终端奖励。这就决定了 RL 系统必须由**高吞吐采样引擎（vLLM）**、**规则验证评分器（Grader）**与**梯度计算训练器（HF Trainer）**三部分实时协同构成：

```text
+-----------------------------------+        NCCL Weight Sync (GPU 0 -> GPU 1)       +-----------------------------------+
|      GPU 0: Policy Trainer        | ---------------------------------------------> |     GPU 1: vLLM Rollout Server    |
|  (HF OLMo-2-1B BF16 + AdamW)      |   1. POST /pause                               |  (PagedAttention + Prefix Cache)  |
|                                   |   2. trainer_send_weights(packed=True)         |                                   |
|  5. tokenize_prompt_and_output    |   3. POST /reset_prefix_cache   [关键!]        |  4. generate_completions          |
|     -> input_ids, labels, mask    |   4. POST /resume                              |     B=32 prompts x G=8 rollouts   |
|  6. get_response_log_probs        |                                                |     stop=["</answer>"], T=1.0     |
|  7. compute_policy_gradient_loss  | <--------------------------------------------- +-----------------------------------+
|  8. grad_accum + clip_grad_norm   |        Rollout Texts (256 completions)                         |
+-----------------------------------+                                                                v
                  ^                                                                  +-----------------------------------+
                  |        advantages (B*G,) + zero-advantage pruning                |  CPU: drgrpo_grader & Group Norm  |
                  +----------------------------------------------------------------- |  r1_zero_reward_fn -> {0.0, 1.0}  |
                                                                                     |  group mean/std/mean normalizer   |
                                                                                     +-----------------------------------+
```

<div class="callout" markdown="1">

**核心系统认知：为什么需要双卡分离（Trainer vs vLLM）？**
- 自回归 Rollout 生成受限于 **HBM 访存带宽（Memory-Bandwidth Bound）**，需要 PagedAttention 连续批处理与高显存利用率（`gpu_memory_utilization=0.9`）预先分配海量 KV Cache 页表。
- 策略梯度训练受限于 **Tensor Core 算力与激活显存（Compute & Activation Bound）**，需要保留完整的参数、优化器一/二阶矩（AdamW FP32 状态）以及前向激活值用于反向传播。
- 将训练器放在 GPU 0、vLLM 常驻 GPU 1，通过高速 NVLink / NCCL 点对点直传权重，免去了每次迭代重启进程、重新编译 CUDA Graph 或磁盘落盘序列化的数十秒开销。

</div>

---

## 二、GRPO 组内相对优势交互实验与梯度消失边界

与传统 PPO 需要额外训练一个与策略同等参数规模的 Critic 价值网络不同，**GRPO** 通过对同一道题目 $x^{(i)}$ 采样 $G$ 条回复（本作业 $G=8$），直接用组内样本奖励的经验统计量构造基线 $\mu_i$ 与尺度因子，将显存开销砍半。拖动下方交互滑块，实时观察组内答对题数 $k$ 对优势符号与数值放大的影响：

<div data-widget="cs336-grpo-kl"></div>

从交互实验可以直观看到三个决定训练稳定性的数值边界：

1. **组内全错（$k=0$）或全对（$k=G$）的梯度消失**：此时所有样本 $r^{(i,j)} = \mu_i$，分子 $r - \mu_i = 0$，整组梯度严格为零。这也是作业第 5.4 节“零优势样本剪枝（Zero-Advantage Pruning）”能够无损跳过前向计算的原因。
2. **极端难度样本的方差放大陷阱（标准 GRPO vs Dr. GRPO）**：当 $G=8$ 且仅 1 题答对（$k=1, \mu=0.125$）时，组标准差 $\sigma = \sqrt{0.125 \times 0.875} \approx 0.331$（`torch.std` 样本标准差约 $0.354$），标准 GRPO 对这条唯一正确样本赋予高达 $+2.65$ 的正优势；若取 $G$ 更大而 $k=1$，优势按 $\sqrt{G}$ 爆炸，极易引发单步梯度尖峰！而 Dr. GRPO 去掉标准差除数后，优势有界于 $[-1, 1]$。
3. **无偏基线中的 $\frac{G-1}{G}$ 缩放证明**：虽然组均值 $\mu_i = \frac{1}{G}\sum_{m=1}^G r^{(i,m)}$ 包含了样本 $j$ 自身，看似违背了“基线不能依赖动作 $y^{(i,j)}$”的条件，但展开交叉项即可见其余 $m \neq j$ 的期望严格为 0，仅剩 $m=j$ 项：
   $$
   \mathbb{E}\big[(r^{(j)} - \mu_i)\nabla_\theta \log \pi_\theta(y^{(j)}\mid x)\big] = \mathbb{E}\left[\left(r^{(j)} - \frac{1}{G}r^{(j)}\right)\nabla_\theta \log \pi_\theta(y^{(j)}\mid x)\right] = \frac{G-1}{G}\nabla_\theta J_\theta(x)
   $$
   也就是说，组均值基线不仅在 $G \ge 2$ 时有效，且仅引入一个可并入学习率的常数缩放 $\frac{G-1}{G}$。

---

## 三、关键张量与系统同步的三大高频 Bug 剖析

### 3.1 `response_mask` 的 Off-by-One 移位与 Padding 陷阱

在 `tokenize_prompt_and_output` 中，最容易在索引对齐上出现差一错误（Off-by-One）。假设某条样本的 Prompt 长度为 $P=3$（`[p0, p1, p2]`），Response 长度为 $R=2$（`[r0, r1]`），批内另一条样本更长（拼接总长 $7$），因此该样本在拼接后需右填充 2 个 `<pad>` token：

```text
原始拼接序列 (总长 5, 右填充至批最大长度 7):
idx:       0      1      2      3      4      5      6
tokens: [ p0,    p1,    p2,    r0,    r1,  <pad>, <pad> ]
          |<--- Prompt --->|   |<-- Resp ->|  |<-- Pad -->|

移位切片 (长度 = max_len - 1 = 6):
input_ids = full[:, :-1]  ->  [ p0,    p1,    p2,    r0,    r1,  <pad> ]   (idx 0..5)
labels    = full[:, 1:]   ->  [ p1,    p2,    r0,    r1,  <pad>, <pad> ]   (idx 0..5)
response_mask (与 labels 对齐):
          [  0,     0,     1,     1,     0,     0   ]
                           ^      ^
                           |      +-- input=r0 预测 label=r1 (计入损失!)
                           +--------- input=p2 (Prompt末位) 预测 label=r0 (Response首位, 计入损失!)
```

**工程铁律与排错检查点**：
- **切勿忘记对 `Prompt` 最后一个 token 预测 `Response` 第一个 token 的位置置 `1`**：在拼接张量索引体系里，Response token 位于原序列 `[P, P+R-1]`；经过 `labels = full[:, 1:]` 左移 1 位后，它们在 `labels` 中的索引严格对应 **`[P - 1, P + R - 2]`**（即 `range(P - 1, P + R - 1)`）。若误写成 `[P, P + R - 1]`，则漏掉了 `<think>` 之后生成的第一步概率，且多算了末尾第一个 `<pad>`（或截断位）！
- **分词时禁用自动添加 BOS/EOS**：必须传入 `add_special_tokens=False` 分别对 `prompt_strs` 与 `output_strs` 编码再列表拼接；若合并字符串直接分词，BPE 边界合并（如空格与前缀标签粘连）会破坏 `P` 的精确切分。
- **注意 `pad_token_id` 撞车 EOS**：如果某分词器将 `pad_token_id` 设为 `eos_token_id`（例如某些 Llama/GPT-2 配置），**绝对不能**用 `labels != tokenizer.pad_token_id` 事后反推掩码！因为模型自己生成的真实 `EOS` 终止符会因此被错误屏蔽。必须根据每条样本精确的整数长度 `(P, R)` 显式赋值 `mask[i, P - 1 : P + R - 1] = True`。

### 3.2 `get_response_log_probs` 的数值稳定性与熵计算技巧

计算条件对数概率时，先将 logits 转为对数概率再沿最后一维收集目标词元索引：

```python
log_probs_all = F.log_softmax(logits.float(), dim=-1)  # 建议转 float32 避免 BF16 下溢/舍入误差
log_probs = torch.gather(log_probs_all, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
```

计算逐词元信息熵 $H(p) = -\sum_{v} p_v \log p_v$ 时，若直接计算 `probs * torch.log(probs)`，当某个词表项概率下溢为 `0.0` 而 `log_probs` 为 `-inf` 时会产生 `0.0 * -inf = NaN`。等价且绝对数值稳定的写法是直接复用 `log_softmax`（内部已通过 $\text{LogSumExp}$ 平移最大值）：

$$
H(p) = -\sum_{v} \exp(\ell_v)\,\ell_v, \quad \ell_v = (\text{logits}_v - \text{logsumexp}(\text{logits}))
$$

在实现中，由于 `exp(ℓ_v)` 对极小负值（如 `-100`）先收敛到 `0` 再相乘，或者更稳妥地利用 `probs = torch.softmax(logits.float(), dim=-1)` 与 `log_probs_all = F.log_softmax(logits.float(), dim=-1)` 并在 `probs == 0` 处截断（`torch.where(probs > 0, probs * log_probs_all, 0.0)`），或者采用 `-(probs * log_probs_all).sum(dim=-1)` 在 `float32` 下通常不会触发 `-inf`（因为 `log_softmax` 对有限 `logits` 输出恒为有限负数）。

### 3.3 Trainer ↔ vLLM 权重同步与 Prefix Cache 污染陷阱

在推理引擎与训练器分离（或同卡复用）的架构中，有两种典型权重同步方式，但都隐藏着致命的缓存陷阱：

1. **Spring 2026 双卡 NCCL 同步（`cs336_alignment/vllm_utils.py`）**：
   训练器（GPU 0）与 `VLLMServer`（GPU 1）在初始化时建立一个跨越两张卡的 `NCCLWeightTransferEngine` 通信组。每轮更新流程严格为：
   - `POST /pause`：暂停 vLLM 请求队列；
   - `NCCLWeightTransferEngine.trainer_send_weights(..., packed=True)` + `POST /update_weights`：将训练模型的参数张量直接通过 NVLink/PCIe 广播覆盖进 vLLM 显存缓冲区（不重新实例化引擎，保留已捕获的 CUDA Graphs）；
   - **`POST /reset_prefix_cache`（生死线！）**：vLLM 默认开启了 `--enable-prefix-caching`（前缀 KV 缓存）。如果不显式清空前缀缓存，对于重复的 Prompt 前缀（如 `r1_zero` 系统指令与题目文本），vLLM 会直接命中**上一轮旧权重算出的 KV Cache**，导致后续生成的注意力计算一半用旧权重 KV、一半用新权重 Q/K/V，产生静默数值损坏与策略崩塌！
   - `POST /resume`：恢复生成服务。
2. **同进程 / 单卡共享显存同步（Co-located `load_policy_into_vllm_instance` 模式）**：
   若在同一 Python 进程中通过 vLLM Python API 启动 `LLM`（如早期的 `load_policy_into_vllm_instance(policy, llm)`），则直接通过内部句柄访问底层权重表并原地拷入：
   ```python
   state_dict = policy.state_dict()
   llm_model = llm.llm_engine.model_executor.driver_worker.model_runner.model
   llm_model.load_weights(state_dict.items())
   # 同样必须调用 llm.reset_prefix_cache() (若启用了 prefix caching)
   ```
   同样地，原地 `load_weights` 保持了权重 Tensor 显存地址不变，使 vLLM 的 CUDA Graph 无需重录制，但也必须配合 `reset_prefix_cache()` 保证新旧权重 KV 不混用。

---

## 四、数学推导全展开：长度偏差、难度重加权与 Off-Policy 裁剪

### 4.1 长度归一化（`sequence`）vs 常数归一化（`constant`）的偏差机制

对比两种聚合方式：
- **标准 GRPO（`loss_normalization="sequence"`，`masked_mean` 语义）**：
  $$
  \mathcal{L}_{\text{seq}} = -\frac{1}{BG} \sum_{i,j} \frac{1}{|y^{(i,j)}|} \sum_{t=1}^{|y^{(i,j)}|} A^{(i,j)} \log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)})
  $$
  每个 token 的实际梯度缩放系数为 $\frac{A^{(i,j)}}{|y^{(i,j)}|}$。考虑两个直觉后果：
  1. **对正确回答（$A>0$）**：长推理链中的每个 token 得到的正强化梯度反而更小，隐式激励模型“写得越短越好”；
  2. **对错误回答（$A<0$）**：长篇胡言乱语（常见于卡死循环或冗长跑偏）的每个 token 受到的负惩罚被 $|y|$ 稀释得极小，反而让模型对短错误惩罚极重、**放纵了长错误**（在数学 RL 实践中经常诱发回答长度坍缩或无效长废话爆炸）。
- **Dr. GRPO（`loss_normalization="constant"`，`masked_normalize` 语义）**：
  $$
  \mathcal{L}_{\text{const}} = -\frac{1}{Z} \sum_{i,j} \sum_{t=1}^{|y^{(i,j)}|} A^{(i,j)} \log \pi_\theta(y_t^{(i,j)} \mid x^{(i)}, y_{<t}^{(i,j)}), \quad Z = B \cdot G \cdot L_{\max}
  $$
  每个 token 无论所在回复长短均获得完全一致的权重 $\frac{A^{(i,j)}}{Z}$，严格还原了无偏期望梯度 $\nabla_\theta J_\theta$，同时因为 $Z$ 是常数，梯度累积时只需对各微批求和除以 $Z$ 后直接 `.backward()` 累加即可，**无需**像 `sequence` 模式那样额外乘以 `len(microbatch) / len(batch)`。

### 4.2 难度重加权定理（`derive_difficulty_reweightings` 完整证明）

设在提示词 $x$ 下当前策略的期望通过率为 $\eta(x) = \mathbb{E}_{y \sim \pi_\theta}[r(y \mid x)] \in (0, 1)$（奖励 $r \in \{0, 1\}$ 服从伯努利分布 $\text{Bernoulli}(\eta(x))$）。当组大小 $G \to \infty$ 时，由大数定律，组内统计量依概率收敛至总体参数：
$$
\mu \xrightarrow{p} \eta(x), \qquad \text{std} \xrightarrow{p} \sqrt{\eta(x)(1 - \eta(x))}
$$
同时注意到基线常数对得分函数期望为零：$\mathbb{E}_{y \sim \pi_\theta}\big[c(x)\nabla_\theta \log \pi_\theta(y \mid x)\big] = 0$。令 $Z = G$，将各算法的渐近梯度与目标 $\nabla_\theta J_{\theta, w} = \mathbb{E}_x\big[w(x, \text{stopgrad}(\pi_\theta))\nabla_\theta \mathbb{E}_{y\sim\pi_\theta} r(y\mid x)\big]$ 逐项对照：

1. **Dr. GRPO（无除数）**：
   $$
   \lim_{G\to\infty} \frac{1}{G}\sum_{j=1}^G (r(y^{(j)}\mid x) - \mu)\nabla_\theta \log \pi_\theta(y^{(j)}\mid x) = \mathbb{E}_{y\sim\pi_\theta}\big[(r - \eta(x))\nabla_\theta \log \pi_\theta\big] = \nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]
   $$
   因此 **$w_{\text{Dr. GRPO}}(x) = 1$**：所有题目在期望准确率目标上权重完全均等。
2. **常数归一化 GRPO（除以 $\text{std}$）**：
   $$
   \lim_{G\to\infty} \mathbb{E}\left[\frac{r - \mu}{\text{std}}\nabla_\theta \log \pi_\theta\right] = \frac{1}{\sqrt{\eta(x)(1 - \eta(x))}} \nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]
   $$
   因此 **$w_{\text{GRPO}}(x) = \frac{1}{\sqrt{\eta(x)(1 - \eta(x))}}$**：这是一个关于 $\eta(x)=0.5$ 对称的 **U 型权重曲线**——它在中等难度题目（$\eta=0.5$）上取最小值 $2$，而在**极简单（$\eta \to 1$）和极困难（$\eta \to 0$）**的题目上都会趋向无穷大放大！
3. **MaxRL（除以 $\mu$）**：
   $$
   \lim_{G\to\infty} \mathbb{E}\left[\frac{r - \mu}{\mu}\nabla_\theta \log \pi_\theta\right] = \frac{1}{\eta(x)} \nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)] = \nabla_\theta \log \eta(x)
   $$
   因此 **$w_{\text{MaxRL}}(x) = \frac{1}{\eta(x)}$**：权重随难度单调递增（等价于最大化对数通过率 $\mathbb{E}_x[\log \eta(x)]$，即最大似然目标），集中算力攻克低通过率的硬题，而不像标准 GRPO 那样同时把接近满分的简单题权重也放大。

### 4.3 零优势样本剪枝的精确等价性

假设全批有 $N = BG$ 条 Rollout，经组归一化后其中只有 $M \le N$ 条样本满足 $A^{(k)} \neq 0$。剔除 $N-M$ 条零优势样本后，怎么保证参数更新与未剔除时完全一致？
- 若采用 **`loss_normalization="constant"`**（分母为固定全局常数 $Z$）：未剪枝的总梯度是 $\frac{1}{Z}\sum_{k=1}^N \dots = \frac{1}{Z}\sum_{k \in \text{active}} \dots$。因此对留下的 $M$ 条样本切成若干微批，每个微批直接用同一个固定 `normalization_constant = Z` 求损失并 `.backward()`，最后统一 `clip_grad_norm_` 与 `optimizer.step()`，**梯度在数学上逐比特等价**！
- 若采用 **`loss_normalization="sequence"`**：未剪枝的总损失是 $\frac{1}{N} \sum_{k=1}^N \bar{\ell}_k = \frac{1}{N}\sum_{k \in \text{active}} \bar{\ell}_k$。切分这 $M$ 条有效样本为微批时，每个微批长度 $\text{mb\_len}$ 的权重因子**必须仍然除以原始总样本数 $N$（`mb_len / N`）**，而非除以 `M`！否则会使当前批次的有效学习率虚高 $\frac{N}{M}$ 倍，引发梯度爆炸（尤其是早期或晚期大量分组全错/全对导致 $M \ll N$ 时）。

### 4.4 Off-Policy 信赖域稳定性：GRPO vs CISPO vs GSPO

在 32x Off-Policy（1 个 256 条推理批拆成 32 个小批依次更新）中，第 32 个小批的模型 $\pi_\theta$ 已经历了 31 次参数更新。不同裁剪方法在稳定域上的物理表现截然不同：

| 方法 | 重要性权重粒度 | 裁剪机制与梯度行为 | 作业建议 `cliprange` ($\varepsilon$) 及其原因 |
| :--- | :--- | :--- | :--- |
| `naive` | 无 ($w=1$) | 直接当 On-Policy 更新 | 无。期望有偏，步数多时易发生 KL 崩溃 |
| `noclip` | Token 级 $w_t = \frac{\pi_\theta}{\pi_0}$ | 无裁剪 | 无。少数异常高概率比 token 会引爆梯度范数 |
| `grpo` (PPO) | Token 级 $w_t$ | 双向硬截断：超出 $[1-\varepsilon, 1+\varepsilon]$ 梯度直接归零 | $\varepsilon = \mathbf{0.2}$。单 token 概率比波动容忍度在 $\pm 20\%$ 左右 |
| `cispo` | Token 级 $w_t$ | 仅上截断系数 $\min(w_t, 1+\varepsilon)$，梯度 $\nabla \log \pi_\theta$ 不断开 | $\varepsilon \approx 0.2$（可选实验）。比 PPO 更激进，不丢弃高收益动作 |
| `gspo` | 序列几何平均 $s = (\prod_t w_t)^{1/L}$ | 序列级双向裁剪 $[1-\varepsilon, 1+\varepsilon]$ | $\varepsilon = \mathbf{3\times 10^{-4}}$。**关键直觉**：整条序列数百个 token 的对数概率差均值波动远小于单 token，几何平均比 $s$ 通常仅偏离 $1$ 千分之几；若沿用 $0.2$ 会几乎完全不裁剪（`clip_fraction ≈ 0`）！ |

### 4.5 DPO 损失工程细节与设备对齐（可选增补）

在实现 `compute_per_instance_dpo_loss` 时，虽然理论上 prompt 部分对数概率 $\log \pi(x)$ 在 $\log \pi_\theta(y_w \mid x) - \log \pi_\theta(y_l \mid x)$ 中相消，但工程实现上需紧扣以下两点：
1. **严格对序列加求和（而非求平均）**：DPO 公式中的 $\log \pi_\theta(y \mid x) = \sum_{t} \log \pi_\theta(y_t \mid x, y_{<t})$ 是**对数概率之和**，而非平均对数概率（若误取均值会破坏隐式奖励量纲，也无法通过 `test_per_instance_dpo_loss` 的 `0.9104` 数值断言）。
2. **跨设备（Dual-GPU）安全**：由于 8B 模型训练（$\pi_\theta$ 在 `cuda:0`）与参考模型推理（$\pi_{\text{ref}}$ 在 `cuda:1`）常跨卡放置，必须先用 `with torch.no_grad():` 在 `lm_ref` 所在设备计算参考对数概率差 `ref_logratios`，再显式 `.to(lm_device)` 搬运至 `lm` 所在设备与 `policy_logratios` 做差并计算 `-F.logsigmoid(beta * (policy_logratios - ref_logratios))`。

---

## 五、常见数值灾难与工程排错清单

| 异常现象 | 典型根因 | 排查与修复方案 |
| :--- | :--- | :--- |
| 验证奖励长期卡死在 `0.00` | `r1_zero` 未设置 `stop=["</answer>"]` 导致在 512 token 内输出过多无关字符或续写新题；或 `drgrpo_grader` 未剥离 GSM8K 真值中的 `####` 前缀 | 检查 `sampling_params` 停用词与 `ground_truth.split("####")[-1].strip()` |
| 训练前几步奖励正常上升，随后突然断崖跌至 0 且熵塌缩 | 1. 权重同步后漏掉 `reset_prefix_cache()`，vLLM 混用了旧 KV Cache；<br>2. Off-Policy 学习率过大或 `cliprange` 失效 | 验证 `vllm_utils.py` 缓存重置逻辑；监控 `clip_fraction`（若 `grpo` 下 > 0.3 或 `gspo` 下失效需调小 `lr` 或 $\varepsilon$） |
| 标准 GRPO 输出长度迅速坍缩或无意义拉长到 512 | `sequence` 归一化对长/短序列的非对称梯度权重偏差 | 切换至 Dr. GRPO (`loss_normalization="constant"`, `advantage_normalizer="none"`) 对比验证长度曲线 |
| `test_grpo_train_step` 报错 `param.grad is not None` | 调用了 `optimizer.zero_grad()` 而未清空梯度 tensor（PyTorch 默认 `set_to_none=True` 仅在较新版本默认开启，或手写清零设了 0） | 显式调用 `optimizer.zero_grad(set_to_none=True)` |
| 零优势剪枝后训练曲线发散或与未剪枝结果快照不匹配 | 剪枝后按当前存活样本数 $M$ 而非原始批大小 $N$（或固定 $Z$）缩放了微批损失 | 保持分母为原始 $N$（`sequence`）或固定常数 $Z$（`constant`），仅减少微批循环次数 |

---

## 六、深度自测思考题（含完整推导与参考实现）

{% details 自测题 1：二值动作策略梯度方差的精确解析推导（Problem baseline_calcs） %}
**题目**：设 $\pi_\theta(A=1) = p = \sigma(\theta)$，$\pi_\theta(A=0) = 1 - p$，奖励 $r(A) = \mathbb{I}\{A=1\}$。采样 $n$ 个 i.i.d. 样本 $A_1, \dots, A_n \sim \pi_\theta$。
1. 计算无基线估计器 $\hat{g}_0 = \frac{1}{n}\sum_{i=1}^n r(A_i)\nabla_\theta \log \pi_\theta(A_i)$ 的方差；
2. 计算带任意常数基线 $b$ 的估计器 $\hat{g}_b = \frac{1}{n}\sum_{i=1}^n (r(A_i) - b)\nabla_\theta \log \pi_\theta(A_i)$ 的方差；
3. 代入总体均值基线 $b = p$，分析方差何时降低、何时反而升高。

**完整解答**：
首先计算 Sigmoid 策略的得分函数（Score Function）：
- 当 $A = 1$ 时，$\log \pi_\theta(1) = \log \sigma(\theta)$，故 $\nabla_\theta \log \pi_\theta(1) = 1 - \sigma(\theta) = 1 - p$；
- 当 $A = 0$ 时，$\log \pi_\theta(0) = \log(1 - \sigma(\theta))$，故 $\nabla_\theta \log \pi_\theta(0) = -\sigma(\theta) = -p$。

由此可见，单样本期望梯度（真实梯度）为：
$$\mathbb{E}[Z_i] = p \cdot 1 \cdot (1 - p) + (1 - p) \cdot 0 \cdot (-p) = p(1 - p)$$

1. **无基线方差（$b=0$）**：
   $Z_i$ 仅在 $A_i=1$（概率 $p$）时非零，取值为 $1 - p$；在 $A_i=0$ 时为 $0$。因此：
   $$\mathbb{E}[Z_i^2] = p(1 - p)^2 \implies \text{Var}(Z_i) = p(1-p)^2 - p^2(1-p)^2 = p(1-p)^3$$
   故 $\text{Var}(\hat{g}_0) = \frac{p(1-p)^3}{n}$。

2. **带基线 $b$ 的方差**：
   单个样本估计 $Z_i(b)$ 在 $A_i=1$ 时取 $(1-b)(1-p)$，在 $A_i=0$ 时取 $(-b)(-p) = bp$。由于基线不改变期望，$\mathbb{E}[Z_i(b)] = p(1-p)$。计算二阶矩：
   $$\mathbb{E}[Z_i(b)^2] = p(1-b)^2(1-p)^2 + (1-p)b^2 p^2 = p(1-p)\big[(1-b)^2(1-p) + b^2 p\big]$$
   减去期望平方 $p^2(1-p)^2$ 并化简：
   $$\text{Var}(Z_i(b)) = p(1-p)\Big[(1-p)(1 - 2b + b^2 - p) + b^2 p\Big] = p(1-p)\Big[b^2 - 2b(1-p) + (1-p)^2\Big] = p(1-p)(1 - p - b)^2$$
   （奇妙的完全平方形式！）因此：
   $$\text{Var}(\hat{g}_b) = \frac{p(1-p)(1 - p - b)^2}{n}$$

3. **代入总体均值基线 $b = p$ 对比**：
   代入 $b = p$ 得：
   $$\text{Var}(\hat{g}_p) = \frac{p(1-p)(1 - 2p)^2}{n}$$
   将 $\text{Var}(\hat{g}_p)$ 与 $\text{Var}(\hat{g}_0) = \frac{p(1-p)(1-p)^2}{n}$ 比较，只需比较 $(1-2p)^2$ 与 $(1-p)^2$：
   $$(1-2p)^2 - (1-p)^2 = (-p)(2 - 3p) = p(3p - 2)$$
   - 当 $p < \frac{2}{3}$ 时，$(1-2p)^2 < (1-p)^2$，均值基线 $b=p$ **降低**了方差（在 $p=0.5$ 时方差甚至降为 0！）；
   - 当 $p > \frac{2}{3}$ 时，$(1-2p)^2 > (1-p)^2$，均值基线 $b=p$ 反而使方差**高于**无基线！因为最优最小方差基线（Optimal Baseline）其实按 $(\nabla \log \pi)^2$ 加权：$b^* = \frac{\mathbb{E}[r (\nabla \log \pi)^2]}{\mathbb{E}[(\nabla \log \pi)^2]} = 1 - p$，而非普通期望均值 $p$。
{% enddetails %}

{% details 自测题 2：成对重要性重加权的代理目标推导（Problem derive_surrogate_objectives） %}
**题目**：设长度为 $L$（偶数）的轨迹从旧策略 $y \sim \pi_0(\cdot \mid x)$ 采样，考虑成对（Pairwise）重要性重加权策略梯度估计器：
$$\hat{g}_{\text{pair}} = \sum_{t=1}^{L/2} \frac{\pi_\theta(y_{2t-1}\mid x, y_{<2t-1})\pi_\theta(y_{2t}\mid x, y_{<2t})}{\pi_0(y_{2t-1}\mid x, y_{<2t-1})\pi_0(y_{2t}\mid x, y_{<2t})} r(y \mid x)\nabla_\theta\Big[\log\big(\pi_\theta(y_{2t-1}\mid x, y_{<2t-1})\pi_\theta(y_{2t}\mid x, y_{<2t})\big)\Big]$$
它实际优化的是什么代理目标？

**完整解答**：
类似于单 token 代理策略 $\tilde{\pi}_t$ 的构造，为每一对相邻步 $(2t-1, 2t)$ 定义一个**双步混合代理策略** $\tilde{\pi}_{2t-1:2t}(y \mid x)$：在生成第 $2t-1$ 和第 $2t$ 个词元时使用当前策略 $\pi_\theta$，而在其余所有位置 $s \notin \{2t-1, 2t\}$ 均从旧策略 $\pi_0$ 采样：
$$\tilde{\pi}_{2t-1:2t}(y \mid x) = \left(\prod_{s=1}^{2t-2} \pi_0(y_s \mid x, y_{<s})\right) \cdot \pi_\theta(y_{2t-1}\mid x, y_{<2t-1})\pi_\theta(y_{2t}\mid x, y_{<2t}) \cdot \left(\prod_{s=2t+1}^{L} \pi_0(y_s \mid x, y_{<s})\right)$$

定义代理目标为所有这些双步混合策略下期望回报之和：
$$J_\theta^{\text{pair}} = \mathbb{E}_{x \sim \rho}\left[\sum_{t=1}^{L/2} \mathbb{E}_{y \sim \tilde{\pi}_{2t-1:2t}(\cdot \mid x)}[r(y \mid x)]\right]$$

对其求参数 $\theta$ 的梯度并利用重要性采样恒等式（其余步 $\pi_0$ 因子相消）：
$$\begin{aligned}
\nabla_\theta J_\theta^{\text{pair}}
&= \nabla_\theta \mathbb{E}_{x \sim \rho}\left[\sum_{t=1}^{L/2} \mathbb{E}_{y \sim \pi_0(\cdot \mid x)}\left[\frac{\tilde{\pi}_{2t-1:2t}(y \mid x)}{\pi_0(y \mid x)} r(y \mid x)\right]\right] \\
&= \mathbb{E}_{x \sim \rho, y \sim \pi_0}\left[\sum_{t=1}^{L/2} \nabla_\theta \left(\frac{\pi_\theta(y_{2t-1}\mid x, y_{<2t-1})\pi_\theta(y_{2t}\mid x, y_{<2t})}{\pi_0(y_{2t-1}\mid x, y_{<2t-1})\pi_0(y_{2t}\mid x, y_{<2t})}\right) r(y \mid x)\right] \\
&= \mathbb{E}_{x \sim \rho, y \sim \pi_0}\left[\sum_{t=1}^{L/2} \frac{\pi_\theta(y_{2t-1}\mid x, y_{<2t-1})\pi_\theta(y_{2t}\mid x, y_{<2t})}{\pi_0(y_{2t-1}\mid x, y_{<2t-1})\pi_0(y_{2t}\mid x, y_{<2t})} r(y \mid x)\nabla_\theta\log\big(\pi_\theta(y_{2t-1}\mid x, y_{<2t-1})\pi_\theta(y_{2t}\mid x, y_{<2t})\big)\right]
\end{aligned}$$
最后一步应用了恒等式 $\nabla_\theta f(\theta) = f(\theta)\nabla_\theta \log f(\theta)$，结果与题目估计器完全吻合。
{% enddetails %}

{% details 自测题 3：GSPO 序列几何平均重要性重加权的数值稳定实现（带 response_mask） %}
**题目**：在实现 `compute_policy_gradient_loss(..., importance_reweighting_method="gspo", old_log_probs=..., cliprange=..., response_mask=...)` 时，如何编写满足数值稳定性且梯度精确匹配式 (62)–(65) 的核心代码？

**关键陷阱**：
1. 绝不能先 `torch.exp(policy_log_probs - old_log_probs)` 再沿序列维度求连乘 `prod` 和开 `1/L` 次方——长序列连乘极易下溢为 `0` 或上溢为 `inf`；
2. 必须在计算序列均值前**先用 `response_mask` 掩码掉 Prompt 与 Padding 位置**（否则 Prompt 概率比变化会污染序列比，且分母变成含填充的 `seq_len` 而非真实有效长度 $|y^{(i,j)}|$）；
3. 返回的 `per_token_policy_gradient_loss` 形状仍为 `(batch_size, sequence_length)`，后续在 `aggregate_loss_across_microbatch(..., loss_normalization="sequence")` 中还会除以 `response_mask.sum(dim=-1)`；若 GSPO 损失本身把整个序列级代理目标复制填满每个有效 token 位置，经过 `sequence` 均值后正好还原出 `-(min(A*s, A*clip(s)))`，对 `s` 求导恰好得到式 (65) 中自带 $\frac{1}{|y^{(i,j)}|}$ 的梯度！

**参考核心代码**：
```python
# policy_log_probs, old_log_probs, response_mask 形状均为 (B, T)
# advantages 形状为 (B,) -> 扩展为 (B, 1)
adv = raw_rewards_or_advantages.reshape(-1, 1)
mask = response_mask.to(policy_log_probs.dtype)
seq_lens = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)  # (B, 1)

# 在对数空间做几何平均：完全避免 exp 连乘上下溢
log_ratio = (policy_log_probs - old_log_probs) * mask      # (B, T)
seq_log_ratio = log_ratio.sum(dim=-1, keepdim=True) / seq_lens  # (B, 1)
s = torch.exp(seq_log_ratio)                               # (B, 1)

s_clipped = torch.clamp(s, 1.0 - cliprange, 1.0 + cliprange)
obj = torch.minimum(adv * s, adv * s_clipped)              # (B, 1)

# 广播到 (B, T) 以便与统一接口的 aggregate_loss_across_microbatch(..., "sequence") 兼容：
# 对每个 token 位置返回相同的序列级标量负目标，sequence 聚合求平均后仍等于 -obj
per_token_loss = (-obj).expand_as(policy_log_probs)
is_clipped = ((adv >= 0) & (s > 1.0 + cliprange)) | ((adv < 0) & (s < 1.0 - cliprange))
metadata = {"clip_fraction": is_clipped.float().mean()}
```
{% enddetails %}
