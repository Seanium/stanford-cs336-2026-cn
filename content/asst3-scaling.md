本页完整译介与整理 Stanford CS336 Spring 2026 **Assignment 3 (scaling): Scaling Laws** 官方作业规范（Version 26.0.5，共 8 页）及配套代码仓库 `upstream/assignment3-scaling` 的全部技术细节、API 约束与数据说明。本作业旨在让学习者亲手验证 Chinchilla IsoFLOPs 缩放定律，并在严格受限的真实 B200 GPU 训练时间预算（12 B200-hours）下，通过在线训练 API 探索超参数空间、拟合缩放定律，最终预测 48 B200-hours 算力预算下的最优模型配置与最终验证损失。

---

## 1. 作业概述（Assignment Overview）

### 1.1 问题背景与任务目标

你被任命负责训练 ClosedAI 下一代大语言模型。该模型的训练成本极其高昂，因此必须在正式启动大规模训练前做出最准确的资源配比决策。具体而言，给定一个固定的算力预算（以真实物理挂钟时间 wall-clock time 衡量），你的目标是产出**训练/验证损失最低的模型（即计算最优模型，Compute-Optimal Model）**。为此，你必须精确权衡两个核心维度：
1. **增大模型参数规模（$N$）**；
2. **增加训练 Token 数量（$D$）**。

缩放定律（Scaling Laws）通过经验公式刻画语言模型损失与模型规模、训练算力之间的关系，常用于跨尺度外推这一权衡 [J. Kaplan et al., 2020; J. Hoffmann et al., 2022]。在本作业中，你需要构建缩放定律，用于预测在 **48 B200-hours**（单张 NVIDIA B200 GPU 运行 48 小时）预算下训练得到的计算最优模型规模及其对应的完整超参数配置。

与离线查表不同，本作业接入了真实 GPU 集群的**在线训练 API**：
- **请求输入**：（1）模型与优化器超参数（Transformer 层数、隐藏层维度、注意力头数、Batch Size、学习率、训练 Token 总数等）；（2）该次实验预留的最大挂钟运行时间（`max_runtime_seconds`）。
- **接口返回**：API 在真实 B200 上运行训练并返回对应的验证损失序列（Validation Loss）。
- **实验探索预算**：用于拟合缩放定律的额外探索预算为 **12 B200-hours**（即 43,200 秒，恰好占最终大训练预算的 25%）。训练 API 接受极其宽泛的超参数范围，如何合理规划搜索空间、高效利用有限的 12 小时实验预算，是本作业的核心工程挑战。

### 1.2 代码仓库与环境配置

官方作业仓库位于：
`https://github.com/stanford-cs336/assignment3-scaling`

使用 Git 克隆仓库后，学生端环境通过 `uv` 管理（官方已在 `26.0.5` 版本中将训练服务端依赖拆分为可选依赖 `[project.optional-dependencies].server`，学生本地仅需安装 `pydantic`、`requests`、`rich` 等轻量客户端依赖）：

```sh
# 1. 同步基础客户端依赖
uv sync

# 2. 配置 8 位学号作为 API Key
export A3_API_KEY=06123456
```

仓库核心目录与关键文件结构如下表所示：

| 路径 | 角色说明 | 核心内容摘要 |
| :--- | :--- | :--- |
| `cs336_assignment3_scaling.pdf` | 官方作业文档 | 8 页完整任务规范（Version 26.0.5） |
| `data/isoflops_curves.json` | 合成 IsoFLOP 数据集 | 包含 9 档算力预算、共 72 次模拟训练记录（用于第 2 节热身题） |
| `cs336_scaling/client.py` | 学生端 HTTP 客户端 | 封装 `get_budget`、`submit_experiment`、`list_experiments`、`get_experiment`、`save_final_submission` 等函数 |
| `cs336_scaling/training/training_config.py` | 配置与约束校验器 | 定义 `TrainingConfig` Pydantic 模型及所有服务器端强校验规则（如 `seq_len = 512`、禁止 GQA 等） |
| `cs336_scaling/training/model/config.py` | 模型结构配置 | 定义 `BasicTransformerConfig`（12 个架构参数与 `dtype`） |
| `cs336_scaling/training/model/basic_model.py` | 参考模型实现 | 基于 JAX/Equinox 的 `BasicCausalLM`（RMSNorm、QK-Norm、RoPE、SwiGLU、Flash-HoG） |
| `cs336_scaling/training/optimizer.py` | 优化器与调度器 | 定义 `AdamWConfig`、`SGDConfig` 与 `WarmupCosineDecay`（Optax） |
| `cs336_scaling/training/loop.py` & `run.py` | 训练主循环与计时器 | 揭示分块评估、B200 启动与 XLA 编译开销、实际训练计时起点与超时熔断机制 |
| `cs336_scaling/budget.py` | 预算核算逻辑 | 数据库层实时统计已用/预留与退还后的秒数 |
| `examples/client_example.ipynb` | 端到端示例 Notebook | 演示 API 鉴权、实验提交、409 去重报错处理、轮询与最终提交 |
| `make_submission.sh` | 提交打包脚本 | 生成排除缓存与大权重文件的 `cs336-assignment-3-submission.zip` |

> **注意**：仓库中的 `cs336_scaling/training/` 训练源码仅作参考（仅供理解模型结构与训练细节），学生应**仅通过在线训练 API** 执行模型训练，不要试图本地重复跑满规模训练。

### 1.3 提交物与评分构成（How to Submit）

你需要在 Gradescope 与在线 API 两端完成提交：

1. **Gradescope 提交**：
   - `writeup.pdf`：完整阐述你拟合缩放定律的方法论、使用缩放定律预测给定 FLOPs 预算下最优模型规模的过程，以及完整的预测结果。报告的细节必须足以支持他人复现你的实验与结论。
   - `code.zip`：包含你编写的用于拟合缩放定律和计算外推预测的全部代码（可运行官方 `./make_submission.sh` 生成 `cs336-assignment-3-submission.zip` 后重命名或按课程要求上传）。
2. **在线 API 提交**：
   - 通过 `POST /final_submission` 向 API 提交你预测的**最优超参数配置（`training_config`）**以及**预测的最终验证损失（`predicted_final_loss`）**。
   - 本作业的部分最终成绩将直接取决于你的预测配置在真实 48 B200-hours 训练后的实际验证损失表现（Leaderboard）。

### 1.4 AI 工具使用规范（Statement on AI Tools）

AI 工具可以独立解决许多作业环节，但这会削弱对课程核心内容的深度理解。课程规定如下：
- **允许范围**：允许使用 AI 工具回答高层次的概念性问题，或查询底层的编程文档（如函数签名和库 API 用法）。
- **禁止范围**：严禁使用任何 AI 工具直接实现作业的任何代码部分，包括编程智能体（如 Cursor Agents、Codex、Claude Code）以及 AI 代码自动补全（如 Cursor Tab、GitHub Copilot）。
- **操作要求**：若在辅助环境下使用 AI Agent，必须确保其加载仓库提供的 `AGENTS.md`；使用聊天机器人时需在提交中附上完整提示词（Prompt）。课程强烈建议在 IDE 中关闭 AI 自动补全（但保留非 AI 的函数名/符号自动补全）。

---

## 2. 缩放定律回顾（Scaling Laws Review）

本节回顾 Chinchilla 论文 [J. Hoffmann et al., 2022] 中提出的一种核心缩放定律拟合方法。核心科学问题为：**给定一个用于训练大语言模型的算力预算 $C$，选择怎样的超参数组合（模型参数量 $N$、训练 Token 数 $D$ 等）能够获得最低的训练损失？** 核心工程难点在于：如何根据小尺度实验的结果，可靠地外推到远大于实验规模的目标算力。在作业第二部分（第 3 节）的开放探索中，你也可以自由引入 J. Kaplan et al. [1] 以及 G. Yang et al. ($\mu\text{P}$) [3] 等文献中的思想。

### 2.1 基于 IsoFLOPs 剖面的缩放定律（Scaling Laws from IsoFLOPs Profiles）

回顾 Transformer 的前向与反向训练总算力近似公式：对于一个拥有 $N$ 个参数的模型在包含 $D$ 个 Token 的数据集上训练，所需计算量约为

$$
C \approx 6ND
$$

Hoffmann et al. [2] 提出的 **IsoFLOPs（等算力剖面）** 建模流程如下：
1. **构造等算力切片**：针对若干个固定算力预算 $C_i$，训练一系列不同参数规模 $N_{ij}$ 的语言模型；为维持总算力恒定为 $C_i$，每个模型对应的训练 Token 数量严格设定为

$$
D_{ij} = \frac{C_i}{6 N_{ij}}
$$

2. **观测 U 形二次损失包络**：训练完成后得到各运行的最终训练损失 $L_{ij}$。经验表明，在固定算力预算 $C_i$ 下，最终训练损失 $L_{ij}$ 与模型规模 $N_{ij}$（通常在对数坐标 $\log N_{ij}$ 下）呈现**二次曲线（抛物线）关系**。其直观物理机制为：
   - 当 $N_{ij}$ 过小时，模型容量严重受限，无论投入多少算力（训练多少 Token）都无法充分拟合数据分布，因此最终损失处于高位；
   - 随着 $N_{ij}$ 增大，模型容量提升使最终损失平稳下降，直至越过最优极小点；
   - 当 $N_{ij}$ 过大时，在固定总算力 $C_i$ 的约束下，能够分摊给梯度下降的训练 Token 数 $D_{ij} = \frac{C_i}{6N_{ij}}$ 急剧缩水，模型无法完成足够多的梯度更新步（极端情况下，当 $N_{ij} \to \infty$ 时，甚至连执行单步梯度更新都会超出算力预算 $C_i$，导致模型几乎停留在初始化的高损失状态）。
3. **提取最优锚点与幂律外推**：对每个算力预算 $C_i$ 的 IsoFLOPs 剖面，寻找使训练损失最小化的最优模型参数量 $N_{\text{opt}}(C_i)$（以及对应的最优数据量 $D_{\text{opt}}(C_i) = \frac{C_i}{6 N_{\text{opt}}(C_i)}$），形成锚点序列 $\langle C_i, N_{\text{opt}}(C_i) \rangle$ 与 $\langle C_i, D_{\text{opt}}(C_i) \rangle$。随后在这些锚点上拟合幂律（Power Law）：

$$
N_{\text{opt}}(C) \propto C^a, \qquad D_{\text{opt}}(C) \propto C^b
$$

利用拟合得到的幂律函数，即可将计算最优的模型规模与数据集规模外推至远高于实验区间的目标算力预算 $C_{\text{target}}$。

### 2.2 问题：`chinchilla_isoflops`（5 分）

> **Problem (`chinchilla_isoflops`): IsoFLOPs scaling laws (5 points)**

编写脚本复现上述 IsoFLOPs 方法，基于一组训练运行的最终损失拟合缩放定律。本题使用 `data/isoflops_curves.json` 中提供的合成训练数据。该文件是一个 JSON 数组，其中每个元素描述一次训练运行，前两条记录格式示例如下：

```json
[
  {
    "parameters": 49999999,
    "compute_budget": 6e+18,
    "final_loss": 7.192784500319437
  },
  {
    "parameters": 78730505,
    "compute_budget": 6e+18,
    "final_loss": 6.750171320661809
  }
]
```

**实现提示**：拟合曲线时推荐使用 `scipy` 库（尤其是 `scipy.optimize.curve_fit`），也可以使用你喜欢的任何曲线拟合方法。虽然 Hoffmann et al. [2] 在每个 IsoFLOP 剖面上通过拟合二次函数来寻找最小值点，但**本题推荐你直接取每个算力预算下训练损失最低的那次运行作为最小值点**。

你需要完成以下两项小问与交付物：
- **(a) 模型规模缩放律与外推**：展示你外推得到的计算最优模型规模缩放定律曲线，以及提取出的 $\langle C_i, N_{\text{opt}}(C_i) \rangle$ 数据点。当算力预算为 $10^{23}$ FLOPs 时，你预测的最优模型参数量是多少？当预算为 $10^{24}$ FLOPs 时呢？
  - **交付物**：一张绘制模型规模随算力预算变化的缩放定律图像，需同时标出用于拟合的实测数据点，并至少外推至 $10^{24}$ FLOPs；外加一句简洁的文字回答给出预测的最优模型规模。
- **(b) 数据集规模缩放律与外推**：展示你外推得到的计算最优数据集规模缩放定律曲线，以及从训练记录算出的 $\langle C_i, D_{\text{opt}}(C_i) \rangle$ 数据点。当算力预算为 $10^{23}$ 和 $10^{24}$ FLOPs 时，你预测的最优数据集大小（Token 数）分别是多少？
  - **交付物**：一张绘制数据集规模随算力预算变化的缩放定律图像，需同时标出用于拟合的数据点，并至少外推至 $10^{24}$ FLOPs；外加一句简洁的文字回答给出预测的最优数据集规模。

为便于核对数据结构，下表汇总了 `data/isoflops_curves.json` 全部 9 个算力预算切片（共 72 条记录）的实测边界与离散最优点：

| 算力预算 $C_i$ (FLOPs) | 运行次数 | 参数量搜索区间 $N$ | 最小损失对应 $N_{\text{opt}}$ | 对应 $D_{\text{opt}} = C_i / (6 N_{\text{opt}})$ | 最低 `final_loss` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $6.0 \times 10^{18}$ | 8 | $5.00\times 10^7 \sim 1.20\times 10^9$ | $7.621 \times 10^8$ | $1.312 \times 10^9$ | $5.899930$ |
| $1.0 \times 10^{19}$ | 8 | $8.33\times 10^7 \sim 2.00\times 10^9$ | $8.066 \times 10^8$ | $2.066 \times 10^9$ | $5.617943$ |
| $3.0 \times 10^{19}$ | 8 | $2.50\times 10^8 \sim 6.00\times 10^9$ | $1.537 \times 10^9$ | $3.253 \times 10^9$ | $5.107177$ |
| $6.0 \times 10^{19}$ | 8 | $5.00\times 10^8 \sim 1.20\times 10^{10}$ | $1.952 \times 10^9$ | $5.123 \times 10^9$ | $4.830586$ |
| $1.0 \times 10^{20}$ | 8 | $8.33\times 10^8 \sim 2.00\times 10^{10}$ | $3.253 \times 10^9$ | $5.123 \times 10^9$ | $4.652893$ |
| $3.0 \times 10^{20}$ | 8 | $2.50\times 10^8 \sim 1.00\times 10^{10}$ | $5.904 \times 10^9$ | $8.469 \times 10^9$ | $4.311219$ |
| $6.0 \times 10^{20}$ | 8 | $5.00\times 10^8 \sim 2.00\times 10^{10}$ | $6.971 \times 10^9$ | $1.435 \times 10^{10}$ | $4.121241$ |
| $1.0 \times 10^{21}$ | 8 | $8.33\times 10^8 \sim 3.33\times 10^{10}$ | $6.859 \times 10^9$ | $2.430 \times 10^{10}$ | $4.002835$ |
| $3.0 \times 10^{21}$ | 8 | $2.50\times 10^9 \sim 1.00\times 10^{11}$ | $1.215 \times 10^{10}$ | $4.116 \times 10^{10}$ | $3.773188$ |

---

## 3. 构建缩放定律（Constructing Scaling Laws）

在本节中，你需要通过第 3.2 节介绍的在线训练 API，在固定预算下发起实验并拟合缩放定律。你的首要目标是选择能够在 **48 B200-hours** 上达到最低验证损失的模型规模与超参数配置，同时预测该模型最终能够取得的验证损失值。

为确定预测最优规模下的超参数（如学习率、Batch Size 等），建议你在较小尺度下系统分析超参数对验证损失的影响规律。**在开始提交实验之前务必周密规划所有运行**——一旦耗尽 **12 B200-hours** 的缩放定律拟合预算，训练 API 将拒绝任何后续请求。

### 3.1 训练作业运行细节（Training Run Details）

训练 API 在真实的 NVIDIA B200 GPU（单卡 Modal 容器，`gpu="B200"`）上执行训练任务，具体调度、计费与模型训练细节如下：

1. **队列调度与预算核算机制**：
   - 提交实验后，任务进入共享队列（调度器 `experiment_selector.py` 优先保障当前无运行任务的用户公平接入，默认全局并发上限 100）。
   - **预留扣费**：处于 `queued`（排队）或 `running`（运行中）状态的实验，会预先从你的 12 小时（43,200 秒）预算中**全额预留**其指定的 `max_runtime_seconds`。
   - **结算退还（Refund）**：当实验进入 `completed` 或 `failed` 终态时，API 按该实验**实际报告的训练时间**重新计算扣费，并将区间截断在 `[1.0, max_runtime_seconds]` 秒之间（源码 `budget.py`：`func.least(func.greatest(1.0, used_runtime_seconds), max_runtime_seconds)`）。因此，如果你为某次运行预留了 30 分钟，而它仅用 12 分钟就跑完了，剩余的 18 分钟会立即退还回你的可用预算。若运行超时，则按全额 `max_runtime_seconds` 扣费。
   - **精确计时起点（来自 `run.py` 源码）**：内部记录的 `used_runtime_seconds` 从训练分块循环正式启动（`train_started_at = time.perf_counter()`）开始计算——即**数据下载、模型初始化与 XLA 图编译耗时（`compile_seconds`）均不计入你的预算**；若训练超时，系统在 `max_runtime_seconds * 1.05 + 10` 秒的宽限后强制取消容器。
2. **分块训练与验证评估（`n_evals`）**：
   - 每次训练作业总共划分为 `n_evals` 个训练块（chunk），每个块消耗 `total_train_tokens / n_evals` 个 Token。
   - 每完成一个块，系统在验证集上评估一次损失，并将累积结果实时上报至 `status.val_losses` 列表。
   - 对于已完成的实验（`completed`），该实验的最终验证损失取 `status.val_losses[-1]`（列表最后一项）。对于超时失败（`failed`）的实验，API 可能会在 `status.reason.partial_val_losses` 中返回部分验证损失以供参考，但该运行不被视为已完成实验。
3. **数据集与确定性顺序**：
   - **训练语料**：经过分词的 **DCLM（DataComp-LM）** 数据集，规模高达 **500B tokens**，不设多轮重复（No data epoching）。
   - **确定性数据流**：对任意训练配置，API 都严格按相同的确定性顺序消费训练 Token（内部使用 Llama-2 32K 词表 `NousResearch/Llama-2-7b-hf`，按固定随机种子打乱的 shard 序列读取）。
   - **验证集规模**：探索阶段使用的验证集固定包含 $2^{18} = 262,144$ 个 Token（最终 Leaderboard 评测 48 小时大模型时会使用更多验证 Token）。
   - **随机种子**：`model_seed` 字段**仅控制模型参数初始化**，不影响训练数据读取顺序。
4. **模型架构与训练超参数**：
   - 模型架构与 Assignment 1 基本一致，代码公开在仓库中（基于 JAX + Equinox + Optax + `flash_hog` 注意力核）。
   - 词表大小默认 32,000（参考配置中使用 `32_000`），上下文序列长度固定为 `seq_len = 512`。
   - 训练目标为 512-token 序列上的平均 Next-Token 交叉熵损失（Cross-Entropy Loss），模型**不使用 Dropout**。
   - **架构细节（来自 `basic_model.py`）**：Decoder 层采用 Pre-RMSNorm；注意力层对 Query 和 Key 应用了 per-head **QK-Norm**（`nn.RMSNorm`）及 `neox_style=True` 的 RoPE（示例 `rope_theta = 1_000_000`）；MLP 采用无偏置的 **SwiGLU**（`gate_proj`、`up_proj`、`down_proj`）。
   - **优化器与调度**：支持 `AdamWConfig` 和 `SGDConfig`，二者均强制搭配 Warmup-Cosine 学习率调度（`WarmupCosineDecay`）。文档示例中的 AdamW 默认使用 `weight_decay=0.01`、`beta1=0.9`、`beta2=0.95`、`grad_clip_norm=1.0`、`warmup_frac=0.05`、`final_lr_frac=0.1`、`init_value=0.0`。

### 3.2 训练 API 规范与参考源码（Training API）

你需要通过训练 API 提交实验并轮询获取最终验证损失。API Key 为你的 **8 位斯坦福学号**（例如 `06123456`），注意必须处于斯坦福校园网络或连接斯坦福 VPN 才可访问。你可以访问交互式文档页面与监控面板：
- 文档：`http://hyperturing.stanford.edu:8000/docs`
- 面板：`http://hyperturing.stanford.edu:8000/dashboard`

所有 HTTP 请求均须携带 `X-API-Key` 请求头：

```python
import requests

API_BASE_URL = "http://hyperturing.stanford.edu:8000"
API_KEY = "<YOUR_API_KEY_HERE>"
headers = {"X-API-Key": API_KEY}
requests.get(f"{API_BASE_URL}/budget", headers=headers).json()
# {'used_seconds': 30.0, 'remaining_seconds': 43170.0, 'total_budget_seconds': 43200.0}
```

#### 端点 1：`POST /submit`

提交一条训练配置至队列并返回实验 ID。请求体 JSON 必须严格包含以下字段（`FrozenForbidExtraModel` 禁止任何额外未知字段）：

- `architecture_config`：描述 Transformer 架构的 JSON 对象，包含 12 个字段：`attention_bias`（bool）、`head_dim`（int）、`hidden_size`（int）、`intermediate_size`（int）、`num_attention_heads`（int）、`num_hidden_layers`（int）、`num_key_value_heads`（int）、`rms_norm_eps`（float）、`rope_theta`（int）、`tie_word_embeddings`（bool）、`dtype`（必须为 `"float32"` 或 `"bfloat16"`）以及 `vocab_size`（int）。
- `optimizer_config`：描述优化器的 JSON 对象，支持 AdamW（包含 `lr_scheduler`、`weight_decay`、`beta1`、`beta2`、`eps`、`eps_root`、`grad_clip_norm`）与 SGD（包含 `lr_scheduler`、`grad_clip_norm`）。
- `train_batch_size`：整数，训练批大小（序列数）。
- `val_batch_size`：整数，验证批大小（序列数）。
- `n_evals`：整数，训练期间执行验证评估的分块次数（默认 16）。
- `total_train_tokens`：整数，总训练 Token 数（上限 `500_000_000_000`）。
- `max_runtime_seconds`：浮点数，为该实验预留的最大挂钟时间（官方规范写为 1 秒至 12 小时之间；在 `26.0.2` 更新中移除了 `le=12*3600` 的硬性 schema 上限以支持 48 小时终评配置提交，但 `/submit` 仍校验其不得超过你当前剩余的 `remaining_seconds`）。
- `model_seed`：非负整数，控制模型参数初始化的随机种子（默认 0）。

**一致性校验规则（PDF 规范 + `training_config.py` 源码强校验清单）**：
1. API 固定 `seq_len = 512` 与 `n_val_tokens = 2**18`（262,144）。
2. `hidden_size == num_attention_heads * head_dim`（必须严格相等）。
3. `num_attention_heads % num_key_value_heads == 0`，且源码进一步强制要求 `num_key_value_heads == num_attention_heads`（**当前版本不支持 GQA**，否则报 `GQA is not supported`）。
4. `head_dim` 必须为**偶数**（满足 RoPE 旋转位置编码成对拆分要求）。
5. `intermediate_size >= hidden_size`（SwiGLU 中间层维度不得小于隐藏维度）。
6. `total_train_tokens % (512 * train_batch_size) == 0`（总 Token 数必须整除单步 Optimizer Step 消耗的 Token 数）。
7. `total_optimizer_steps % n_evals == 0`（总优化步数必须能被评估分块数 `n_evals` 整除）。
8. `2**18 % (512 * val_batch_size) == 0`（即 `val_batch_size` 必须是 `512` 的约数，如 `1, 2, 4, 8, 16, 32, 64, 128, 256, 512`）。
9. 优化器参数校验：`warmup_frac` $\in [0, 1)$，`final_lr_frac` $\in [0, 1]$，`init_value` $\ge 0$，`peak_value` $> 0$，`weight_decay` $\ge 0$，`beta1, beta2` $\in [0, 1)$，`eps` $> 0$，`eps_root` $\ge 0$。

**响应与错误码**：
- 成功（200）：返回 `experiment_id`（整数）与扣除本次预留后的 `budget_summary`。
- **重复配置（409 Conflict）**：若提交与此前完全相同的训练配置（按规范化 JSON 哈希 `unique_id` 判重），API 返回 HTTP `409`，且**不会重复扣除预算**。
- **预算不足（400 Bad Request）**：若 `max_runtime_seconds` 大于剩余预算 `remaining_seconds`，API 返回 HTTP `400`。

完整 `POST /submit` 调用示例：

```python
import requests

API_BASE_URL = "http://hyperturing.stanford.edu:8000"
headers = {"X-API-Key": "<YOUR_API_KEY_HERE>"}
training_config = {
    "architecture_config": {
        "attention_bias": False,
        "head_dim": 64,
        "hidden_size": 448,
        "intermediate_size": 1280,
        "num_attention_heads": 7,
        "num_hidden_layers": 9,
        "num_key_value_heads": 7,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000,
        "tie_word_embeddings": False,
        "dtype": "bfloat16",
        "vocab_size": 32_000,
    },
    "optimizer_config": {
        "lr_scheduler": {
            "peak_value": 3e-4,
            "final_lr_frac": 0.1,
            "warmup_frac": 0.05,
            "init_value": 0.0,
        },
        "weight_decay": 1e-2,
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "eps_root": 1e-8,
        "grad_clip_norm": 1.0,
    },
    "train_batch_size": 128,
    "val_batch_size": 32,
    "n_evals": 16,
    "total_train_tokens": 1_048_576,
    "max_runtime_seconds": 30.0,
    "model_seed": 0,
}

requests.post(f"{API_BASE_URL}/submit", headers=headers, json=training_config).json()
# {'experiment_id': 1,
#  'budget_summary': {'used_seconds': 30.0,
#   'remaining_seconds': 43170.0,
#   'total_budget_seconds': 43200.0}}
```

#### 端点 2：`GET /budget`

返回当前 API Key 已用/已预留及剩余的挂钟秒数预算：
- `used_seconds`：已消耗及当前排队/运行中预留的总秒数；
- `remaining_seconds`：剩余可用秒数；
- `total_budget_seconds`：总预算（43,200.0 秒，即 12 小时）。

```python
requests.get(f"{API_BASE_URL}/budget", headers=headers).json()
# {'used_seconds': 30.0, 'remaining_seconds': 43170.0, 'total_budget_seconds': 43200.0}
```

#### 端点 3：`GET /experiments`

返回该 API Key 下提交的所有实验列表，每条记录含 `experiment_id`、`training_config` 与 `status`。其中 `status.status_type` 有四种状态：
- `"queued"`：正在队列等待调度（含 `queued_at`）。
- `"running"`：正在运行（含 `dispatched_at`、`run_id` 与目前已测得的 `val_losses`）。注意处于 `running` 状态的时间包含 Modal 容器启动与抢占重试等待，因此从外部观察的持续时间可能长于你设定的 `max_runtime_seconds`。
- `"completed"`：训练正常完成（含 `used_runtime_seconds`、`val_losses`、`completed_at`）。
- `"failed"`：实验崩溃或超时（含 `used_runtime_seconds`、`failed_at` 及 `reason`；若为超时，`reason.reason == "timeout"` 且包含已测得的 `partial_val_losses`）。

```python
requests.get(f"{API_BASE_URL}/experiments", headers=headers).json()
# [{'experiment_id': 1, 'training_config': {...}, 'status': {'status_type': 'queued', 'queued_at': '...'}}]
```

#### 端点 4：`GET /experiment/{experiment_id}`

查询单个实验的状态（格式与 `/experiments` 单条记录一致），用于轮询直至 `status.status_type == "completed"`：

```python
requests.get(f"{API_BASE_URL}/experiment/1", headers=headers).json()
# {'experiment_id': 1, 'training_config': {...}, 'status': {'status_type': 'completed', 'val_losses': [3.1, 2.9, ...], ...}}
```

对于已完成的实验，取 `status.val_losses` 的最后一项作为该次运行的最终验证损失。

#### 端点 5 & 6：`POST /final_submission` 与 `GET /final_submission`

用于提交并覆写（幂等更新）你的最终 48 B200-hours 预测配置与预测最终验证损失：
- 请求体字段：`training_config`（完整的预测最优训练配置 JSON）与 `predicted_final_loss`（正浮点数，预测最终验证损失）。
- 重复调用 `POST /final_submission` 时，最新提交将覆盖先前的提交。
- 调用 `GET /final_submission` 可查询当前已保存的最终提交，若尚未提交则返回 `None`。

```python
final_submission = {
    "training_config": training_config,
    "predicted_final_loss": 2.75,
}
requests.post(f"{API_BASE_URL}/final_submission", headers=headers, json=final_submission).json()
# {'training_config': {...}, 'predicted_final_loss': 2.75, 'submitted_at': '...'}

requests.get(f"{API_BASE_URL}/final_submission", headers=headers).json()
# {'training_config': {...}, 'predicted_final_loss': 2.75, 'submitted_at': '...'}
```

#### 附：官方客户端核心实现（`cs336_scaling/client.py`）

官方已提供了强类型封装客户端，推荐直接导入调用以在本地通过 Pydantic 提前拦截参数错误（避免发包失败）：

```python
import os
import requests
from pydantic import JsonValue, TypeAdapter
from cs336_scaling.schemas import (
    BudgetSummary,
    ExperimentResponse,
    FinalSubmissionRequest,
    FinalSubmissionResponse,
    SubmitResponse,
)
from cs336_scaling.training.training_config import TrainingConfig

API_BASE_URL = "http://hyperturing.stanford.edu:8000"
API_KEY = os.getenv("A3_API_KEY", "")

def get_budget() -> BudgetSummary: ...
def submit_experiment(training_config: TrainingConfig | JsonValue) -> SubmitResponse: ...
def list_experiments() -> list[ExperimentResponse]: ...
def get_experiment(experiment_id: int) -> ExperimentResponse: ...
def save_final_submission(training_config: TrainingConfig | JsonValue, predicted_final_loss: float) -> FinalSubmissionResponse: ...
def get_final_submission() -> FinalSubmissionResponse | None: ...
```

在 `examples/client_example.ipynb` 中，官方还演示了如下标准工作流：设置 `A3_API_KEY` → `get_budget()` 确认初始 `43200.0` 秒 → 构造 `TrainingConfig` 并 `submit_experiment` → 捕获 `409 Conflict` 重复提交异常 → `list_experiments()` / `get_experiment(id)` 轮询直至完成 → `get_budget()` 验证差额退还（Refund） → 调用 `save_final_submission(training_config, predicted_loss)` 提交终评配置。

---

### 3.3 排行榜任务（Leaderboard）

现在你将利用训练 API 为 **48 B200-hours** 的最终训练选定最优模型配置，目标是**最小化该最终模型的验证损失**。

> **Problem (`scaling_laws`): Constructing scaling laws leaderboard (50 points)**

构建缩放定律，并用它来选择你预期在 **48 B200-hours** 上能够取得最低验证损失的模型规模与超参数配置，同时预测该模型将达到的验证损失值。为构建你的缩放定律，你可以通过训练 API 查询各种实验配置的最终验证损失（第 3.2 节）；**用于拟合缩放定律的所有实验累计耗时不得超过 12 B200-hours，API 将硬性执行该上限拦截**。

#### 交付物与技术报告要求

1. **排版严谨的技术报告（`writeup.pdf`）**：
   - 完整阐述你拟合缩放定律的方法与工程路线；
   - 说明你如何利用该缩放定律预测给定 FLOPs 预算（48 B200-hours）下的最优模型规模，并给出你的具体预测数值；
   - 包含对核心设计决策原因的讨论，描述必须详尽到足以让读者复现你的方法与结果。
   - **关于 48 B200-hours 运行超参数的自由度**：除单张 B200（`All runs are on single B200s`）及 API Schema 一致性约束外，课程对 48 B200-hours 最终提交的超参数几乎不设额外限制。
2. **报告必须重点解答的五个核心问题**（你的报告应对下列每一个决策因素给出详尽分析）：
   - **预算规划**：给定固定的 12 B200-hours 缩放定律拟合预算，你如何决定应当查询哪些实验配置？
   - **拟合方法**：你采用了何种具体的拟合方法来构建缩放定律？建议结合并参考 J. Kaplan et al. [1] 与 J. Hoffmann et al. [2] 中的方法。
   - **拟合优度**：你的缩放定律对实测实验数据的拟合程度如何（残差、$R^2$ 或留一交叉验证误差）？
   - **目标预算预测**：针对给定的 48 B200-hours 算力预算，你的缩放定律预测的最优模型规模是多少？预测的最终验证损失是多少？
   - **超参数映射**：若要实际训练拥有该预测最优参数量的模型，你会选择哪一套超参数配置？**在估算给定架构超参数的非嵌入参数量（Non-embedding parameters）时，官方规定使用经验公式**：

$$
N_{\text{non-emb}} \approx 12 \, n_{\text{layer}} \, d_{\text{model}}^2
$$

3. **在线 API 最终提交**：
   - 除书面报告外，务必向 API（`/final_submission`）提交你预测的（1）最优超参数配置与（2）模型最终验证损失预测值。
   - 作业得分的重要组成部分将由你提交的配置在真实训练后的**实际验证损失表现**直接决定。

---

## 参考文献（Bibliography）

1. **[1] J. Kaplan et al.**, *"Scaling Laws for Neural Language Models."* 2020.
2. **[2] J. Hoffmann et al.**, *"Training Compute-Optimal Large Language Models."* 2022.
3. **[3] G. Yang et al.**, *"Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer."* 2022.
