> **课程**：Stanford CS336 Spring 2026 · **作业**：Assignment 3 (scaling): Scaling Laws · **版本**：Version 26.0.5 · **作者**：CS336 Staff

## 1 作业概述（Assignment Overview）

在本作业中，你将亲手实践语言模型的缩放定律（Scaling Laws）。

### 背景设定（The setting）

你负责训练 ClosedAI 的下一代语言模型。训练这个模型需要耗费一个小国的 GDP，并融化一座南极冰架，因此你务必把方案做对。

具体而言，你获得了一个固定的算力预算（以真实物理挂钟时间 wall-clock time 衡量）。你的目标是训练出一个训练损失（training loss）最低的模型，即**计算最优模型**（compute-optimal model）。为了实现这一目标，你必须搞清楚如何在两件事之间做到最佳权衡：（1）训练更大的模型，还是（2）在更多的 Token 上进行训练。

缩放定律从经验上刻画了语言模型训练损失与模型规模及训练所用算力之间的关系，常被用来预测这一权衡关系 [J. Kaplan et al., 2020; J. Hoffmann et al., 2022]。在本作业中，你将构建缩放定律，用于估计在 **48 B200 小时**（48 B200 hours）训练预算下的计算最优模型规模及其对应的超参数。你不需要自己从头跑训练，而是向一个训练 API 发起查询，提交（1）模型超参数（即 Transformer 层数、嵌入维度、注意力头数、批大小、学习率、训练 Token 数等）与（2）该次实验的最大挂钟运行时间；API 将返回按对应超参数训练后得到的验证损失（validation loss）。用于拟合缩放定律的额外预算为 **12 B200 小时**（占正式大模型训练 FLOPs 预算的 25%）。该训练 API 接受极其宽泛的超参数取值范围，而你工作的一部分就是弄清应当探索搜索空间的哪些区域，以高效利用这份缩放定律拟合预算。

### 代码仓库说明（What the code looks like）

本作业说明文档发布在 GitHub 仓库：

```text
https://github.com/stanford-cs336/assignment3-scaling
```

请使用 Git 克隆该仓库。如果后续有任何更新，课程组会发布通知，届时可通过 `git pull` 拉取最新版本。

### 提交方式（How to submit）

你需要向 Gradescope 提交以下文件：

- `writeup.pdf`：完整阐述你拟合缩放定律的方法论，以及如何利用该缩放定律预测给定 FLOPs 预算下的最优模型规模。技术报告的细节应当详尽到足以让他人复现你的结果。
- `code.zip`：包含你编写的用于拟合缩放定律和计算各项估计值的全部代码。

此外，你还需要向训练 API 提交你预测的最优超参数以及预测的最终验证损失。本作业的部分成绩将直接由你预测的最优模型在实际训练中的表现决定。

### AI 工具使用声明（Statement on AI tools）

AI 能够全自动地完成作业中的许多部分，但这会让你更难深入参与并真正掌握课程内容。

课程允许使用 AI 工具回答高层次的概念性问题，或提供底层编程文档（如函数签名和库 API）。但是，**严禁使用 AI 工具实现任何作业中的任何部分**，这既包括编程智能体（例如 Cursor Agents、Codex、Claude Code），也包括 AI 自动补全（例如 Cursor Tab、GitHub Copilot）。使用 AI 智能体时，必须确保其加载了仓库提供的 `AGENTS.md` 文件；使用聊天机器人时，也应附上完整的提示词（prompt）。

我们强烈建议你在完成作业时关闭 IDE 中的 AI 自动补全（例如 Cursor Tab、GitHub Copilot），不过非 AI 自动补全（例如自动补全函数名）完全没有问题。往届学生普遍反馈，关闭 AI 自动补全让他们能够更深入地投入课程材料。完整 AI 政策请参阅课程官方 AI Policy 文档。

---

## 2 缩放定律回顾（Scaling Laws Review）

我们将回顾 Chinchilla 论文 [J. Hoffmann et al., 2022] 中拟合缩放定律的一种方法。核心问题是：给定一个用于训练大语言模型的算力预算 $C$，选择哪组超参数（模型规模、训练 Token 数等）能够获得最低的训练损失？主要挑战在于如何从小规模实验外推到更大规模。在本作业第二部分的自主探索中，我们也欢迎你融入其他参考文献中的思想，例如 J. Kaplan et al. [1] 和 G. Yang et al. [3]。

### 2.1 基于 IsoFLOPs 剖面的缩放定律（Scaling Laws from IsoFLOPs profiles）

回顾一个拥有 $N$ 个参数的 Transformer 在包含 $D$ 个 Token 的数据集上训练所需的计算预算近似为：

$$
C = 6ND
$$

J. Hoffmann et al. [2] 提出的等算力剖面（IsoFLOPs）缩放定律方法按如下流程工作：对于每一个给定的算力预算 $C$，在固定该算力预算 $C$ 的条件下，训练一系列不同参数规模 $N$ 的语言模型（其对应的数据量设定为 $D = \frac{C}{6N}$），并得到各自的最终训练损失 $L$。

这一过程会产生一组消耗相同 FLOPs（$C_i$）、但模型参数规模各不相同（$N_{ij}$）的训练运行。经验上，J. Hoffmann et al. [2] 观察到：在给定固定算力预算 $C_i$ 的前提下，最终训练损失 $L_{ij}$ 与模型规模 $N_{ij}$ 之间呈现二次函数（quadratic）关系。一个直观的解释如下：当 $N_i$ 极小时，无论投入多少算力，模型都无法拟合数据，因此该区域的最终训练损失很高。随着模型规模增大，最终训练损失平滑下降，直到越过某个拐点——此时模型开始变得过大，以至于在 $C$ FLOPs 的预算内我们无法负担足够多的梯度更新步来有效训练它（举个极端例子，当 $N_i \to \infty$ 时，哪怕只走一步梯度更新也会超出算力预算 $C$，训练只能在极高的损失处中止）。寻找缩放定律的方法包含两步：先针对每个 $C_i$ 确定最优的模型规模与数据集规模，再拟合一条幂律（power law），以便在给定目标预算 $C$（通常远大于此前实验所使用的预算）时预测最优的 $N$ 和 $D$。

为了拟合幂律，我们在每个算力预算 $C_i$ 对应的那组运行（即其 **IsoFLOPs 剖面**，IsoFLOPs profile）中，找出使训练损失最小化的模型规模 $N_{\text{opt}}(C_i)$ 作为数据点。该步骤会得到一组数据对 $\langle C_i, N_{\text{opt}}(C_i) \rangle$（以及对应的 $D_{\text{opt}}$ 数据对）。我们使用这些数据点来拟合幂律关系：

$$
N_{\text{opt}} \propto C^a, \qquad D_{\text{opt}} \propto C^b
$$

然后利用拟合出的幂律，将计算最优的模型规模与数据集规模外推至目标算力预算。

> **Problem (`chinchilla_isoflops`): IsoFLOPs 缩放定律（5 分）**
>
> 编写一个脚本，复现上述 IsoFLOPs 方法，利用一组训练运行的最终训练损失来拟合缩放定律。本题请使用文件 `data/isoflops_curves.json` 中提供的（合成）训练运行数据。该文件包含一个 JSON 数组，其中每个元素都是一个描述单次训练运行的对象。以下为前两条运行记录的格式示例：
>
> ```json
> [
>   {
>     "parameters": 49999999,
>     "compute_budget": 6e+18,
>     "final_loss": 7.192784500319437
>   },
>   {
>     "parameters": 78730505,
>     "compute_budget": 6e+18,
>     "final_loss": 6.750171320661809
>   },
>   ...
> ]
> ```
>
> 拟合缩放定律时，`scipy` 包（尤其是 `scipy.optimize.curve_fit`）可能会很有帮助，但你也可以使用任何自己偏好的曲线拟合方法。尽管 J. Hoffmann et al. [2] 是通过对每条 IsoFLOP 剖面拟合二次函数来求极小值，但在本题中，我们建议你**直接选取每个算力预算下训练损失最低的那次运行作为极小值点**。
>
> **(a)** 展示你外推得到的计算最优模型规模，并同时标出你获得的 $\langle C_i, N_{\text{opt}}(C_i) \rangle$ 数据点。对于 $10^{23}$ FLOPs 的预算，你预测的最优模型规模是多少？对于 $10^{24}$ FLOPs 呢？
>
> **交付物**：一张展示模型规模随算力预算变化的缩放定律图表，图中须标出用于拟合缩放定律的数据点，并至少外推至 $10^{24}$ FLOPs；另附一句话回答你预测的最优模型规模。
>
> **(b)** 展示你外推得到的计算最优数据集规模，并同时标出从训练运行中得到的 $\langle C_i, D_{\text{opt}}(C_i) \rangle$ 数据点。对于 $10^{23}$ 和 $10^{24}$ FLOPs 的预算，你预测的最优数据集规模分别是多少？
>
> **交付物**：一张展示数据集规模随算力预算变化的缩放定律图表，图中须标出用于拟合缩放定律的数据点，并至少外推至 $10^{24}$ FLOPs；另附一句话回答你预测的最优数据集规模。

---

## 3 构建缩放定律（Constructing Scaling Laws）

在本节中，你将使用固定算力预算，通过我们的训练 API（见第 3.2 节）发起训练查询以拟合缩放定律。你的首要目标是选出能够在 **48 B200 小时**（48 B200-hours）内获得最低验证损失的模型规模与超参数；同时你还需要预测该模型最终将达到的验证损失。为了给预测的最优模型规模配置合适的超参数，建议你在较小规模的设定下分析超参数如何影响验证损失。**开始前务必周密规划你的实验运行**——一旦超出 **12 B200 小时**的缩放定律拟合预算，训练 API 将拒绝任何后续请求。

### 3.1 训练运行细节（Training Run Details）

训练 API 会在真实的 B200 GPU 上运行训练任务。当你提交一个实验时，它会进入一个共享队列。处于排队中（queued）和运行中（running）状态的实验，会将其完整的 `max_runtime_seconds` 从你的 12 小时缩放定律预算中预留扣除。当实验完成（completes）或失败（fails）时，API 会按该实验实际报告的运行时间重新计算预算，并将该值截断（clipped）到至少 1 秒、至多 `max_runtime_seconds`。因此，如果你为一次实验预留了 30 分钟，而它在 12 分钟内就跑完了，未使用的 18 分钟会退还到你的剩余预算中。如果实验超时（times out），则按完整的 `max_runtime_seconds` 计费。

每次训练任务都会运行 `n_evals` 个分块（chunks）。API 每个分块训练 `total_train_tokens / n_evals` 个 Token，在每个分块结束后于验证集上进行评估，并在 `status.val_losses` 中报告验证损失序列。对于已完成的实验，最终验证损失是该列表的最后一项。对于因超时而失败的实验，API 可能会返回部分验证损失（partial validation losses），但这些实验不属于已完成的运行。

数据顺序是固定的。训练数据为经过分词的 DCLM 数据，总量最高可达 500B tokens，不进行多轮重复（no data epoching）。对于每一种训练配置，API 都严格按照相同的确定性顺序消费训练 Token。验证集同样固定使用 $2^{18}$ 个验证 Token；最终排行榜（leaderboard）评测计算验证损失时会使用更多 Token。`model_seed` 字段仅控制模型参数初始化，不影响数据顺序。

模型架构与作业 1（Assignment 1）基本一致，仅存在少量细微差别。我们在作业仓库中提供了该模型的源码供你参考：`https://github.com/stanford-cs336/assignment3-scaling`。仓库中的训练代码仅供查阅参考，你应当**仅通过 API 训练模型**。

模型在采用 32K 词表分词的 DCLM 数据上训练，上下文长度（context length）为 512。API 支持 AdamW 和 SGD 两种优化器，均搭配预热-余弦（warmup-cosine）学习率调度策略。下文 API 示例中的配置使用 AdamW，权重衰减（weight decay）为 0.01，梯度裁剪（gradient clipping）为 1.0，预热比例（warmup fraction）为 0.05，最终学习率比例（final learning rate fraction）为 0.1。训练使用 512-token 序列上的平均下一词元交叉熵损失（mean next-token cross-entropy loss）。API 模型中不使用 Dropout。

### 3.2 训练 API（Training API）

你将使用该训练 API 来查询你想运行的缩放定律实验的最终验证损失。你的 API 密钥（API-key）是你的 8 位斯坦福学号（例如 `06123456`）。请注意，查询此 API 时必须处于斯坦福校园网络内，因此你可能需要连接 VPN。作为连通性检查（sanity check），你应当能够打开 API 文档页面 `http://hyperturing.stanford.edu:8000/docs`，并通过 `/budget` 端点验证你的 API 密钥是否有效（详见下文）。该训练 API 提供以下端点。

所有 API 请求都必须在请求头 `X-API-Key` 中携带你的 API 密钥：

```python
>>> API_BASE_URL = "http://hyperturing.stanford.edu:8000"
>>> API_KEY = <YOUR_API_KEY_HERE>
>>> headers = {"X-API-Key": API_KEY}
>>> requests.get(f"{API_BASE_URL}/budget", headers=headers).json()
{'used_seconds': 30.0,
 'remaining_seconds': 43170.0,
 'total_budget_seconds': 43200.0}
```

你的工作流为：向队列提交实验、轮询（poll）实验状态，并在实验完成后读取验证损失。

#### `POST /submit`

给定一条训练配置，将一次训练运行加入队列并返回其实验 ID。请求体应当是一个包含以下键的 JSON 对象：

- `architecture_config`：描述 Transformer 架构的 JSON 对象。它包含以下键：`attention_bias`、`head_dim`、`hidden_size`、`intermediate_size`、`num_attention_heads`、`num_hidden_layers`、`num_key_value_heads`、`rms_norm_eps`、`rope_theta`、`tie_word_embeddings`、`dtype` 和 `vocab_size`。其中 `dtype` 字段必须为 `"float32"` 或 `"bfloat16"`。
- `optimizer_config`：描述优化器的 JSON 对象。API 支持 AdamW 与 SGD 配置；下面的示例使用的是 AdamW。
- `train_batch_size`：整数类型的训练批大小。
- `val_batch_size`：整数类型的验证批大小。
- `n_evals`：训练期间执行验证评估的次数。
- `total_train_tokens`：训练 Token 总数。
- `max_runtime_seconds`：为该实验预留的最大挂钟运行时间。该值必须介于 1 秒与 12 小时之间。
- `model_seed`：用于初始化模型的随机种子。

API 将 `seq_len` 固定为 512，将 `n_validation_tokens` 固定为 $2^{18} \approx 262\text{k}$，并会校验若干一致性条件。例如，`hidden_size` 必须等于 `num_attention_heads * head_dim`，`num_attention_heads` 必须能被 `num_key_value_heads` 整除，且 `total_train_tokens` 必须能被 `512 * train_batch_size` 整除。

响应结果是一个包含以下键的 JSON 对象：

- `experiment_id`：已入队实验的整数 ID。
- `budget_summary`：包含 `used_seconds`、`remaining_seconds` 和 `total_budget_seconds` 的 JSON 对象。

如果你重复提交相同的训练配置，API 将返回 `409` 响应，且不会额外预留预算。如果 `max_runtime_seconds` 超过了你的剩余预算，API 将返回 `400` 响应。

要查询该端点，请发送一条 HTTP POST 请求：

```python
>>> import requests
>>> API_BASE_URL = "http://hyperturing.stanford.edu:8000"
>>> headers = {"X-API-Key": <YOUR_API_KEY_HERE>}
>>> training_config = {
...     "architecture_config": {
...         "attention_bias": False,
...         "head_dim": 64,
...         "hidden_size": 448,
...         "intermediate_size": 1280,
...         "num_attention_heads": 7,
...         "num_hidden_layers": 9,
...         "num_key_value_heads": 7,
...         "rms_norm_eps": 1e-6,
...         "rope_theta": 1_000_000,
...         "tie_word_embeddings": False,
...         "dtype": "bfloat16",
...         "vocab_size": 32_000,
...     },
...     "optimizer_config": {
...         "lr_scheduler": {
...             "peak_value": 3e-4,
...             "final_lr_frac": 0.1,
...             "warmup_frac": 0.05,
...             "init_value": 0.0,
...         },
...         "weight_decay": 1e-2,
...         "beta1": 0.9,
...         "beta2": 0.95,
...         "eps": 1e-8,
...         "eps_root": 1e-8,
...         "grad_clip_norm": 1.0,
...     },
...     "train_batch_size": 128,
...     "val_batch_size": 32,
...     "n_evals": 16,
...     "total_train_tokens": 1_048_576,
...     "max_runtime_seconds": 30.0,
...     "model_seed": 0,
... }
>>> requests.post(f"{API_BASE_URL}/submit", headers=headers, json=training_config).json()
{'experiment_id': 1,
 'budget_summary': {'used_seconds': 30.0,
  'remaining_seconds': 43170.0,
  'total_budget_seconds': 43200.0}}
```

#### `GET /budget`

给定 API 密钥，返回你的实验已预留或已使用的挂钟预算。响应结果是一个包含以下键的 JSON 对象：

- `used_seconds`：你已提交实验所使用或预留的总挂钟秒数。
- `remaining_seconds`：你的缩放定律预算中剩余的挂钟秒数。
- `total_budget_seconds`：缩放定律预算的挂钟总秒数。

要查询该端点，请发送一条 HTTP GET 请求：

```python
>>> requests.get(f"{API_BASE_URL}/budget", headers=headers).json()
{'used_seconds': 30.0,
 'remaining_seconds': 43170.0,
 'total_budget_seconds': 43200.0}
```

#### `GET /experiments`

返回使用你的 API 密钥提交的所有实验列表。每个实验对象包含以下键：

- `experiment_id`：由 `/submit` 返回的实验 ID。
- `training_config`：为该实验提交的训练配置。
- `status`：该实验当前的状态。

其中 `status.status_type` 字段为以下四种取值之一：

- `"queued"`：实验正在队列中等待运行。
- `"running"`：实验正在运行。该状态包含 `val_losses`，即目前已观测到的验证损失序列。实验在排队之后进入运行状态，这一阶段包含了容器启动时间和被抢占（preemption）等待时间，因此你的实验显示为运行中的时长可能会超过你指定的最大运行时间。
- `"completed"`：实验已完成。该状态包含 `used_runtime_seconds`、`val_losses` 和 `completed_at`。
- `"failed"`：实验失败或超时。超时失败的状态中包含 `partial_val_losses` 供你检查，但失败的实验意味着发生了崩溃或超时。

要查询该端点，请发送一条 HTTP GET 请求：

```python
>>> requests.get(f"{API_BASE_URL}/experiments", headers=headers).json()
[{'experiment_id': 1,
  'training_config': {...},
  'status': {'status_type': 'queued', 'queued_at': '...'}}]
```

#### `GET /experiment/{experiment_id}`

返回单个实验的信息，响应格式与 `/experiments` 返回列表中的条目完全一致。使用此端点轮询已提交的实验，直至其 `status.status_type` 变为 `"completed"`：

```python
>>> requests.get(f"{API_BASE_URL}/experiment/1", headers=headers).json()
{'experiment_id': 1,
 'training_config': {...},
 'status': {'status_type': 'completed',
  'val_losses': [3.1, 2.9, ...], ...}}
```

对于已完成的实验，请取 `status.val_losses` 的最后一项作为该次运行的最终验证损失。

#### `POST /final_submission`

提交你预测的最优超参数以及预测的最终验证损失。请求体应包含以下键：

- `training_config`：你预测的最优训练配置。
- `predicted_final_loss`：你为该配置预测的最终验证损失。

你可以重复向该端点提交；最新一次提交会覆盖此前的提交。

```python
>>> final_submission = {
...     "training_config": training_config,
...     "predicted_final_loss": 2.75,
... }
>>> requests.post(f"{API_BASE_URL}/final_submission", headers=headers, json=final_submission).json()
{'training_config': {...},
 'predicted_final_loss': 2.75,
 'submitted_at': '...'}
```

#### `GET /final_submission`

返回你当前的最终提交；如果你尚未提交，则返回 `None`：

```python
>>> requests.get(f"{API_BASE_URL}/final_submission", headers=headers).json()
{'training_config': {...},
 'predicted_final_loss': 2.75,
 'submitted_at': '...'}
```

### 3.3 排行榜（Leaderboard）

现在你将利用训练 API 为 **48 B200 小时**的最终训练挑选一套模型配置，目标是最小化这个最终模型的验证损失。

> **Problem (`scaling_laws`): 构建缩放定律排行榜（50 分）**
>
> 构建一条缩放定律，并用它选出你预期在 **48 B200 小时**上能获得最低验证损失的模型规模与超参数；同时你还应预测该模型最终将达到的验证损失。为了构建缩放定律，你将通过训练 API 查询不同实验配置的最终验证损失（第 3.2 节）；用于拟合缩放定律的实验总耗时不得超过 **12 B200 小时**，该硬性上限将由 API 强制执行。
>
> **交付物**：一份排版严谨的技术报告，完整阐述你拟合缩放定律的方法与思路。此外，报告还须说明你是如何利用该缩放定律预测给定 FLOPs 预算下的最优模型规模，并给出你的具体预测值。报告中应当包含对各项具体设计决策背后原因的讨论，其详尽程度应足以让他人复现你的方法与结果。
>
> 我们对你在 48 B200 小时训练中所提交的超参数基本不设限制。所有训练均在单张 B200 上运行。
>
> 为帮助你顺利起步，我们建议至少深入思考以下问题。你的技术报告应当针对下述每一个决策因素给出补充讨论，说明你是如何做出决定的：
>
> - 面对固定的 12 B200 小时缩放定律预算，你如何决定要查询哪些实验运行？
> - 你是如何拟合缩放定律的？请描述你所使用的具体方法。尤其是熟悉 J. Kaplan et al. [1] 与 J. Hoffmann et al. [2] 中采用的方法会大有裨益。
> - 你的缩放定律对实验数据的拟合效果如何？
> - 针对给定的 48 B200 小时 FLOPs 预算，你的缩放定律预测出的最优模型规模是多少？预测的最终验证损失是多少？
> - 如果要训练一个具有你所预测最优参数量的模型，你会选择哪些超参数？在估算给定模型超参数配置对应的非嵌入参数量（non-embedding parameters）时，请使用公式：
>
> $$
> 12 \, n_{\text{layer}} \, d_{\text{model}}^2
> $$
>
> 除书面报告外，还须向 API 提交你的（1）预测最优超参数以及（2）模型验证损失预测值。本作业的部分成绩将直接取决于你所预测的最优模型在实际训练中的表现。

---

## 参考文献（Bibliography）

- `[1]` J. Kaplan et al., “Scaling Laws for Neural Language Models.” 2020.
- `[2]` J. Hoffmann et al., “Training Compute-Optimal Large Language Models.” 2022.
- `[3]` G. Yang et al., “Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer.” 2022.

---

## 附录：官方代码仓库与服务端约束速查

以下内容整理自官方仓库 `stanford-cs336/assignment3-scaling`（Version 26.0.5）源码，作为上述作业说明的工程补充，便于避开服务端校验错误与预算计费陷阱。

### A.1 本地客户端环境与官方封装

仓库使用 `uv` 管理依赖，Version 26.0.5 将服务端训练依赖拆分至 `--extra server`，学生端只需同步轻量客户端依赖并设置环境变量：

```sh
uv sync
export A3_API_KEY=06123456
```

除直接使用 `requests` 外，`cs336_scaling/client.py` 提供了经过 Pydantic 本地强校验的封装函数（可提前拦截非法配置，同时服务还提供了监控面板 `http://hyperturing.stanford.edu:8000/dashboard`）：

- `get_budget() -> BudgetSummary`
- `submit_experiment(training_config: TrainingConfig | JsonValue) -> SubmitResponse`
- `list_experiments() -> list[ExperimentResponse]`
- `get_experiment(experiment_id: int) -> ExperimentResponse`
- `save_final_submission(training_config: TrainingConfig | JsonValue, predicted_final_loss: float) -> FinalSubmissionResponse`
- `save_final_submission_json(submission: FinalSubmissionRequest | JsonValue) -> FinalSubmissionResponse`
- `get_final_submission() -> FinalSubmissionResponse | None`

### A.2 服务端 `TrainingConfig` 强校验规则清单

根据 `cs336_scaling/training/training_config.py`，提交配置除不允许出现多余字段（`FrozenForbidExtraModel`）外，还强制校验以下约束：

| 校验项 | 精确约束 | 备注 |
| :--- | :--- | :--- |
| 序列与验证集常量 | `seq_len = 512`，`n_val_tokens = 2**18` | 固定类变量，不可覆盖 |
| 总训练 Token 上限 | `0 < total_train_tokens <= 500_000_000_000` | DCLM 语料上限 500B |
| 单步整除约束 | `total_train_tokens % (512 * train_batch_size) == 0` | 保证优化步数为整数 |
| 评估分块整除约束 | `total_optimizer_steps % n_evals == 0` | `n_evals` 默认 16，须为正整数 |
| 验证批大小整除约束 | `2**18 % (512 * val_batch_size) == 0` | `val_batch_size` 须为 512 的正约数 |
| 隐藏维度一致性 | `hidden_size == num_attention_heads * head_dim` | 所有维度与层数须为正整数 |
| 注意力头与 GQA 限制 | `num_key_value_heads == num_attention_heads` | 源码明确报错：`GQA is not supported` |
| RoPE 偶数维要求 | `head_dim % 2 == 0` | 旋转位置编码成对维度约束 |
| MLP 中间层下限 | `intermediate_size >= hidden_size` | SwiGLU 三矩阵映射（无偏置） |
| 归一化与 RoPE 参数 | `rms_norm_eps > 0`，`rope_theta > 0` | 架构中每层含 Pre-RMSNorm 与 QK-Norm |
| 学习率调度范围 | `warmup_frac` $\in [0, 1)$，`final_lr_frac` $\in [0, 1]$ | `init_value >= 0`，`peak_value > 0` |
| 优化器超参数 | `weight_decay >= 0`，`beta1, beta2` $\in [0, 1)$ | `eps > 0`，`eps_root >= 0`，`grad_clip_norm` 为正数或 `None` |
| 运行时长下限 | `max_runtime_seconds >= 1` | Version 26.0.2 移除 schema 12h 上限以支持 48h 终评提交；`/submit` 仍校验不得超过剩余预算 |

### A.3 模型实现与真实计时细节

- **模型结构（`basic_model.py`）**：基于 JAX + Equinox + Optax 实现 `BasicCausalLM`。解码器层采用 Pre-RMSNorm；注意力模块对 Query 和 Key 应用 per-head **QK-Norm**（无偏置 RMSNorm）与 RoPE，在 GPU 上调用 `flash_hog` 因果注意力内核；前馈网络为无偏置 **SwiGLU**（`gate_proj`、`up_proj`、`down_proj`）。
- **计时起点与超时熔断（`run.py` 与 `budget.py`）**：预算核算仅统计 `train_started_at` 之后的训练与验证分块执行耗时，**数据下载、模型初始化与 XLA 图编译耗时（`compile_seconds`）不计入扣费**。后台守护线程会在 `max_runtime_seconds * 1.05 + 10` 秒后强制取消超时 Modal 容器，并按 `min(max(1.0, used_runtime_seconds), max_runtime_seconds)` 结算实际扣费。

### A.4 `data/isoflops_curves.json` 数据概览

第 2 节热身题数据集共包含 9 档算力预算、72 条合成运行记录（每档 8 次运行），各预算切片的参数范围与最小损失锚点如下：

| 算力预算 $C_i$（FLOPs） | 运行次数 | 参数量区间 $N$ | 最小损失对应 $N_{\text{opt}}$ | 对应 $D_{\text{opt}} = C_i / (6 N_{\text{opt}})$ | 最低 `final_loss` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $6.0 \times 10^{18}$ | 8 | $5.00 \times 10^7 \sim 1.20 \times 10^9$ | $7.6209 \times 10^8$ | $1.3122 \times 10^9$ | $5.899930$ |
| $1.0 \times 10^{19}$ | 8 | $8.33 \times 10^7 \sim 2.00 \times 10^9$ | $8.0665 \times 10^8$ | $2.0662 \times 10^9$ | $5.617943$ |
| $3.0 \times 10^{19}$ | 8 | $2.50 \times 10^8 \sim 6.00 \times 10^9$ | $1.5369 \times 10^9$ | $3.2534 \times 10^9$ | $5.107177$ |
| $6.0 \times 10^{19}$ | 8 | $5.00 \times 10^8 \sim 1.20 \times 10^{10}$ | $1.9520 \times 10^9$ | $5.1228 \times 10^9$ | $4.830586$ |
| $1.0 \times 10^{20}$ | 8 | $8.33 \times 10^8 \sim 2.00 \times 10^{10}$ | $3.2534 \times 10^9$ | $5.1228 \times 10^9$ | $4.652893$ |
| $3.0 \times 10^{20}$ | 8 | $2.50 \times 10^8 \sim 1.00 \times 10^{10}$ | $5.9038 \times 10^9$ | $8.4691 \times 10^9$ | $4.311219$ |
| $6.0 \times 10^{20}$ | 8 | $5.00 \times 10^8 \sim 2.00 \times 10^{10}$ | $6.9711 \times 10^9$ | $1.4345 \times 10^{10}$ | $4.121241$ |
| $1.0 \times 10^{21}$ | 8 | $8.33 \times 10^8 \sim 3.33 \times 10^{10}$ | $6.8593 \times 10^9$ | $2.4298 \times 10^{10}$ | $4.002835$ |
| $3.0 \times 10^{21}$ | 8 | $2.50 \times 10^9 \sim 1.00 \times 10^{11}$ | $1.2149 \times 10^{10}$ | $4.1156 \times 10^{10}$ | $3.773188$ |
