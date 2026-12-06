Stanford CS336 Spring 2026 **Assignment 3 (scaling): Scaling Laws**（Version 26.0.5）将前序章节的 Transformer 架构核算（[Assignment 1](../asst1-basics/)）、硬件吞吐建模（[Lecture 5](../lec05-gpus-tpus/)）与 Chinchilla / $\mu\text{P}$ 缩放理论（[Lecture 9](../lec09-scaling-laws-isoflop/)、[Lecture 11](../lec11-scaling-laws-mup/)）汇入单卡 NVIDIA B200 真实训练闭环。核心任务是在 **12 B200-hours**（43,200 秒，占目标预算 25%）的硬性探索预算内调用在线训练 API 拟合缩放定律，并外推锁定 **48 B200-hours**（172,800 秒）目标运行下的计算最优模型规模、完整超参数配置与最终验证损失。

---

## 1. 任务全局规范、耦合模型与交付清单

### 1.1 问题设定与双耦合系统方程

在 ClosedAI 下一代语言模型的预训练场景中，总预算以真实硬件的**物理挂钟时间**（wall-clock time）计量，目标是产出最终验证损失最低的**计算最优模型**（Compute-Optimal Model）。决策核心在于平衡两个相互竞争的维度：

1. **增大模型参数规模 $N$**：提升表达容量，但降低相同预算下可执行的梯度更新步数；
2. **增加训练 Token 总量 $D$**：让模型充分拟合数据分布，但在小参数容量下很快撞上表达瓶颈。

与纯离线查表的模拟作业不同，A3 的真实训练在单卡 B200 上运行，因此必须联立求解**统计缩放曲面**与**硬件执行吞吐**两个耦合方程：

<div class="formula-card">

<div class="box-label">核心耦合方程组 · 统计损失曲面与 B200 挂钟吞吐映射</div>

1. **统计缩放曲面**（Statistical Loss Surface）：

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \qquad C \approx 6ND
$$

2. **B200 真实挂钟-算力映射**（Hardware Wall-Clock to FLOPs Mapping）：

$$
C_{\text{real}}(T) = \int_0^T 6N \cdot \mathrm{TPS}(N, B, d_{\text{model}})\,dt \approx T \cdot F_{\text{peak, B200}} \cdot \mathrm{MFU}(N, B, d_{\text{model}})
$$

</div>

其中 $T = 48\text{ h} = 172{,}800\text{ s}$ 为最终运行挂钟上限，$\mathrm{TPS}$ 为扣除编译时间后的稳定吞吐率（tokens/s），$\mathrm{MFU}$ 为模型算力利用率。工程上最常见的失误是假设 $\mathrm{MFU}$ 为常数（如一律按 50% 估算 $C_{48\text{h}}$）：在真实单卡 B200 训练循环中，小参数量或小批大小配置受显存带宽与 Kernel 启动延迟制约，$\mathrm{MFU}$ 可能仅 15%–25%；而中大规模、维度对齐 Tensor Core（`head_dim` 为 64/128、`hidden_size` 与 `intermediate_size` 为 128 的倍数）且批大小充足的模型 $\mathrm{MFU}$ 可达 45%–55% 以上。忽略 $\mathrm{MFU}(N, B)$ 随规模的变化，会导致对 48 小时可执行总 Token 容量的估算偏差超过 $2\times$。

### 1.2 仓库结构、提交物与评分构成

官方代码仓库位于 `https://github.com/stanford-cs336/assignment3-scaling`（使用 Git 克隆，后续更新通过 `git pull` 同步）。仓库中的训练代码仅供架构与流程参考，所有实验必须仅通过在线训练 API 执行。

| 提交渠道 | 提交产物 | 核心内容与评分作用 |
| :--- | :--- | :--- |
| **Gradescope** | `writeup.pdf` | 完整阐述缩放定律拟合方法论、48 B200-hours 最优规模与损失外推过程、设计决策依据，细节须足以完整复现 |
| **Gradescope** | `code.zip` | 拟合缩放定律与计算外推预测的全部源码（可配合仓库 `make_submission.sh` 打包） |
| **Training API** | `POST /final_submission` | 提交预测的最终最优 `training_config` 与 `predicted_final_loss`；作业成绩的重要部分直接由该配置在真实 48 B200-hours 训练后的实测验证损失决定 |

本作业包含两道计分题：
- **Problem `chinchilla_isoflops`（5 分）**：使用合成数据集 `data/isoflops_curves.json` 复现 IsoFLOPs 缩放定律并外推至 $10^{23}$ 与 $10^{24}$ FLOPs；
- **Problem `scaling_laws`（50 分）**：在 12 B200-hours API 预算内设计实验、构建缩放定律并冲刺 48 B200-hours 验证损失排行榜。

### 1.3 AI 工具使用规范（Statement on AI Tools）

- **允许范围**：仅允许使用 AI 工具回答高层次概念性问题，或查询底层编程文档（如函数签名与标准库/第三方库 API 用法）。
- **严格禁止**：禁止使用任何 AI 工具直接实现作业的任何代码部分，包括编程智能体（Cursor Agents、Codex、Claude Code 等）以及 AI 自动补全（Cursor Tab、GitHub Copilot 等）。
- **合规要求**：若在允许范围内使用 AI Agent，必须确保其加载仓库提供的 `AGENTS.md`；使用聊天机器人时须在提交中附上完整提示词（Prompt）。课程强烈建议在 IDE 中关闭 AI 自动补全（保留非 AI 的符号/函数名补全完全合规）。

---

## 2. Chinchilla IsoFLOPs 缩放定律与热身实战（5 分）

核心科学问题是：**给定总算力预算 $C$，如何基于小尺度实验结果外推最优模型规模 $N_{\text{opt}}(C)$ 与最优训练数据量 $D_{\text{opt}}(C)$，使最终损失最低？** 本节严格推导 Hoffmann et al. [2] 的 IsoFLOPs 方法（第 3 节开放任务中可进一步结合 Kaplan et al. [1] 与 Yang et al. [3] 的方法）。

### 2.1 第一性原理推导：从 $C = 6ND$ 到幂律指数与局部抛物线曲率

对于拥有 $N$ 个非嵌入参数、在 $D$ 个 Token 上训练的 Transformer，前向（约 $2ND$）与反向（约 $4ND$）总计算量为 $C \approx 6ND$，因此固定算力切片 $C_i$ 下，任意参数规模 $N_{ij}$ 唯一确定了对应的训练数据量：

$$
D_{ij} = \frac{C_i}{6 N_{ij}}
$$

<div class="intuition-box">

<div class="box-label">第一性原理剖析 · 固定算力切片下 U 形损失曲线的两侧物理边界</div>

在固定算力预算 $C_i$ 下扫描模型规模 $N_{ij}$，最终损失 $L_{ij}$ 关于 $\log N_{ij}$ 必然呈现开口向上的 U 形谷底：

- **左侧过小模型区（$N_{ij} \ll N_{\text{opt}}$）**：参数容量不足，即便投入海量 Token 也无法表征语料的高阶统计结构，损失卡在容量上限高位；
- **右侧过大模型区（$N_{ij} \gg N_{\text{opt}}$）**：受 $D_{ij} = C_i / (6 N_{ij})$ 约束，可分配的训练 Token 与梯度更新步数急剧萎缩。极端情形下当 $N_{ij} \to \infty$ 时，连完成单步梯度更新都会耗尽全部算力 $C_i$，训练被迫停在初始化附近的高损失状态。

</div>

为揭示 U 形谷底的精确数学结构，将 $D = C/(6N)$ 代入 Chinchilla 参数化损失函数 $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$（$E, A, B, \alpha, \beta > 0$），并令自然对数坐标 $u = \ln N$（即 $N = e^u$，$D = \frac{C}{6} e^{-u}$）：

$$
L(u) = E + A e^{-\alpha u} + B \left(\frac{C}{6}\right)^{-\beta} e^{\beta u}
$$

**第一步：一阶最优性条件与幂律指数**

对 $u$ 求一阶导数并令为零：

$$
\frac{dL}{du} = -\alpha A e^{-\alpha u} + \beta B \left(\frac{C}{6}\right)^{-\beta} e^{\beta u} = 0 \implies \alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta} \equiv \tau
$$

这一均衡条件表明：**在计算最优点上，模型参数项与训练数据项对总算力的边际损失下降贡献严格相等**。将 $D^* = \frac{C}{6N^*}$ 代入整理：

$$
(N^*)^{\alpha + \beta} = \frac{\alpha A}{\beta B} \left(\frac{C}{6}\right)^\beta \implies N_{\text{opt}}(C) = G \left(\frac{C}{6}\right)^a, \qquad D_{\text{opt}}(C) = G^{-1} \left(\frac{C}{6}\right)^b
$$

其中比例常数与幂律指数为：

$$
G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}, \qquad a = \frac{\beta}{\alpha + \beta}, \qquad b = \frac{\alpha}{\alpha + \beta}, \qquad a + b = 1
$$

**第二步：二阶导数与 IsoFLOP 局部二次近似证明**

继续对 $u$ 求二阶导数并在最优点 $u^* = \ln N^*$ 处取值：

$$
\frac{d^2 L}{du^2}\bigg|_{u^*} = \alpha^2 A (N^*)^{-\alpha} + \beta^2 B (D^*)^{-\beta} = (\alpha + \beta)\,\tau > 0
$$

由于二阶导数严格为正，在最优点 $x^* = \log_{10} N^* = u^* / \ln 10$ 邻域内作二阶泰勒展开，直接得到 Hoffmann et al. [2] 经验观测到的抛物线模型：

$$
L(x) \approx L^* + \frac{1}{2}(\ln 10)^2 (\alpha + \beta)\,\tau\,(x - x^*)^2 \equiv a_2 x^2 + b_2 x + c_2 \qquad (a_2 > 0)
$$

这一推导揭示了一个关键工程现象：因为 $\tau = \alpha A (N^*)^{-\alpha} \propto C^{-\frac{\alpha\beta}{\alpha+\beta}}$ 随算力 $C$ 增大而单调缩小，**IsoFLOP 抛物线底部在大算力下会越来越平坦**。在 $N^*$ 附近偏离 $2\times$（$\Delta u = \ln 2$）仅造成 $\Delta L \approx \frac{1}{2}(\alpha+\beta)\tau(\ln 2)^2 \approx 0.01 \sim 0.03$ nats 的微小抬升，极易被验证集噪声淹没——因此每个切片必须覆盖足够宽的参数跨度（例如 $0.3 N^* \sim 3 N^*$），使二次曲率项显著高于统计噪声。

### 2.2 交互实验室：Chinchilla 最优分配与过训练权衡

在下方交互实验室中，可以动态调节总训练算力预算 $\log_{10}(C)$（$10^{20} \sim 10^{26}$ FLOPs）与 Token-to-Param 倍率 $D/N$（$10\times \sim 300\times$），直接量化 Chinchilla 参数曲面（$E=1.69, A=406.4, B=410.7, \alpha=0.34, \beta=0.28$）上的损失代价与推理模型缩减收益：

<div data-widget="cs336-chinchilla"></div>

**动手观察建议**：
1. **固定 $C = 10^{23}$ FLOPs，将 $D/N$ 从 `20×` 拖到 `100×`**：参数量 $N$ 缩小为原来的 $1/\sqrt{5} \approx 0.447$ 倍（Decode 推理速度提升 $2.24\times$），但预测验证损失仅增加约 `+0.03` nats。这正是上述二阶导数较小的直接体现：抛物线底部非常平缓。
2. **对比 CS336 A3 目标与工业界推理导向训练**：Llama-3 等工业模型因后续服务成本极高而主动偏离谷底做 $100\times$ 过训练；而 **CS336 A3 排行榜仅考核 48 B200-hours 训练后的最终验证损失**，不计推理成本，因此目标必须严格锁定 U 形谷底的计算最优配比 $D^*/N^*$。
3. **固定 $D/N = 20\times$，将 $C$ 从 $10^{20}$ 拉到 $10^{26}$**：观察 $N^*$ 与 $D^*$ 几乎同步按 $\sqrt{C}$ 尺度增长，但总损失下降幅度逐渐趋缓，因为不可约熵下界 $E = 1.69$ 成为硬底板。

### 2.3 问题 `chinchilla_isoflops`（5 分）：数据格式、交付要求与顶点提取对比

> **Problem (`chinchilla_isoflops`): IsoFLOPs scaling laws (5 points)**

编写脚本复现 IsoFLOPs 缩放定律拟合流程，读取仓库内合成训练记录文件 `data/isoflops_curves.json`。该文件为 JSON 数组，每个对象代表一次训练运行，前两条记录如下：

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

**官方实现提示与交付要求**：
- 拟合工具推荐使用 `scipy.optimize.curve_fit`，也允许使用任意合理的曲线拟合方法。虽然 Hoffmann et al. [2] 在每个 IsoFLOP 剖面拟合二次函数来提取最小值点，但**作业本题建议直接选取每个算力预算下 `final_loss` 最低的那次运行作为该切片的最优点**。
- **小问 (a) 最优模型规模外推**：绘制模型规模随算力预算变化的缩放定律曲线（需同时标出用于拟合的 $\langle C_i, N_{\text{opt}}(C_i) \rangle$ 数据点，并至少外推至 $10^{24}$ FLOPs），并附一句简洁结论给出 $10^{23}$ FLOPs 与 $10^{24}$ FLOPs 下的预测最优模型参数量。
- **小问 (b) 最优数据集规模外推**：绘制数据集规模随算力预算变化的缩放定律曲线（需同时标出 $\langle C_i, D_{\text{opt}}(C_i) \rangle$ 数据点，并至少外推至 $10^{24}$ FLOPs），并附一句简洁结论给出 $10^{23}$ FLOPs 与 $10^{24}$ FLOPs 下的预测最优数据集 Token 数。

#### `data/isoflops_curves.json` 全量 9 切片剖析：离散 $\arg\min$ vs 二阶抛物线顶点

对全部 9 个算力切片（共 72 条记录）同时执行**离散最小值选取**（按 PDF 提示）与**对数空间二次抛物线拟合**（$L(x) = a_2 x^2 + b_2 x + c_2, x = \log_{10} N \implies N^*_{\text{quad}} = 10^{-b_2 / (2a_2)}$），对比结果如下：

| 算力预算 $C_i$ (FLOPs) | 运行数 | 参数扫描区间 $N$ | 离散 $\arg\min$ 的 $N_{\text{opt}}$ | 对应 $D_{\text{opt}} = C_i/(6N_{\text{opt}})$ | 最低 `final_loss` | 二阶抛物线顶点 $N^*_{\text{quad}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $6.0 \times 10^{18}$ | 8 | $5.00\times 10^7 \sim 1.20\times 10^9$ | $7.621 \times 10^8$ | $1.312 \times 10^9$ | $5.899930$ | $6.082 \times 10^8$ |
| $1.0 \times 10^{19}$ | 8 | $8.33\times 10^7 \sim 2.00\times 10^9$ | $8.066 \times 10^8$ | $2.066 \times 10^9$ | $5.617943$ | $8.006 \times 10^8$ |
| $3.0 \times 10^{19}$ | 8 | $2.50\times 10^8 \sim 6.00\times 10^9$ | $1.537 \times 10^9$ | $3.253 \times 10^9$ | $5.107177$ | $1.411 \times 10^9$ |
| $6.0 \times 10^{19}$ | 8 | $5.00\times 10^8 \sim 1.20\times 10^{10}$ | $1.952 \times 10^9$ | $5.123 \times 10^9$ | $4.830586$ | $2.009 \times 10^9$ |
| $1.0 \times 10^{20}$ | 8 | $8.33\times 10^8 \sim 2.00\times 10^{10}$ | $3.253 \times 10^9$ | $5.123 \times 10^9$ | $4.652893$ | $2.617 \times 10^9$ |
| $3.0 \times 10^{20}$ | 8 | $2.50\times 10^8 \sim 1.00\times 10^{10}$ | $5.904 \times 10^9$ | $8.469 \times 10^9$ | $4.311219$ | $4.502 \times 10^9$ |
| $6.0 \times 10^{20}$ | 8 | $5.00\times 10^8 \sim 2.00\times 10^{10}$ | $6.971 \times 10^9$ | $1.435 \times 10^{10}$ | $4.121241$ | $6.568 \times 10^9$ |
| $1.0 \times 10^{21}$ | 8 | $8.33\times 10^8 \sim 3.33\times 10^{10}$ | **$6.859 \times 10^9$** | $2.430 \times 10^{10}$ | $4.002835$ | $8.578 \times 10^9$ |
| $3.0 \times 10^{21}$ | 8 | $2.50\times 10^9 \sim 1.00\times 10^{11}$ | $1.215 \times 10^{10}$ | $4.116 \times 10^{10}$ | $3.773188$ | $1.500 \times 10^{10}$ |

对数线性回归（$\log_{10} N_{\text{opt}} = \log_{10} k_N + a \log_{10} C$，与 `curve_fit` 在对数残差下等价）给出两组外推结果对比：

| 提取策略 | 拟合幂律（模型规模 $N_{\text{opt}}$） | $10^{23}$ FLOPs 预测 $N^*$ | $10^{24}$ FLOPs 预测 $N^*$ | 拟合幂律（数据量 $D_{\text{opt}}$） | $10^{23}$ FLOPs 预测 $D^*$ | $10^{24}$ FLOPs 预测 $D^*$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **离散 $\arg\min$**（PDF 热身推荐） | $1.163 \cdot C^{0.4687}$ | $7.01 \times 10^{10}$ | $2.06 \times 10^{11}$ | $0.1433 \cdot C^{0.5313}$ | $2.38 \times 10^{11}$ | $8.09 \times 10^{11}$ |
| **二次抛物线顶点**（实战低方差） | $0.1332 \cdot C^{0.5146}$ | $9.11 \times 10^{10}$ | $2.98 \times 10^{11}$ | $1.252 \cdot C^{0.4854}$ | $1.83 \times 10^{11}$ | $5.59 \times 10^{11}$ |

<div class="takeaway">

**为什么第 3 节真实 B200 实验应改用二次顶点提取？** 在上表 $C = 6\times 10^{20} \to 1\times 10^{21}$ 处，离散 $\arg\min$ 出现了反常倒退（$6.971\times 10^9 \to 6.859\times 10^9$），仅仅因为 $10^{21}$ 切片的离散网格点没有恰好落在连续谷底 $8.58\times 10^9$ 上。二次抛物线聚合全切片 8 个点的曲率信息，序列严格单调递增，避免了网格量化误差在外推 2–3 个数量级时被指数放大。同时注意：若直接在原始尺度（而非对数尺度）对 $(C_i, N_i)$ 调用无权重的 `scipy.optimize.curve_fit`，大算力切片的平方残差会比小切片大 $10^6$ 倍，等价于几乎只拟合最大的 1–2 个点——拟合幂律务必在对数空间或使用相对残差权重 `sigma=y`。

</div>

---

## 3. 真实 B200 训练环境与在线 API 完整协议

### 3.1 单卡 B200 训练机制、预算结算与数据确定性

| 系统维度 | 官方规范与工程行为细节 |
| :--- | :--- |
| **硬件与调度** | 所有实验均在真实单卡 NVIDIA B200 上运行，提交后进入共享队列；`running` 状态包含容器启动与抢占重试，外部观察时长可能超过 `max_runtime_seconds` |
| **预留与退还计费** | 处于 `queued` 或 `running` 的任务全额预扣 `max_runtime_seconds`（总预算 **12 B200-hours = 43,200 s**）；进入 `completed` 或 `failed` 终态后按 $\mathrm{clip}(t_{\text{actual}},\, 1.0,\, \text{max\_runtime\_seconds})$ 结算并**自动退还未使用差额**（例如预留 30 分钟、实跑 12 分钟，退还 18 分钟）；**超时失败按全额 `max_runtime_seconds` 扣费** |
| **计时起点（源码洞察）** | 仓库 `run.py` 在完成数据拷贝、模型初始化与 XLA 图编译（`compile_seconds`）后才启动 `train_started_at` 计时，因此 **XLA 编译时间不扣减 12 小时预算** |
| **分块评估（`n_evals`）** | 总训练 Token 均分为 `n_evals` 个 chunk，每块训练 `total_train_tokens / n_evals` 个 Token 后在验证集上评估一次，实时写入 `status.val_losses`；已完成实验取 `status.val_losses[-1]` 为最终验证损失；超时失败实验可能附带 `partial_val_losses`，但不视为完成运行 |
| **语料与确定性** | 训练语料为分词后的 **DCLM** 数据集（至多 **500B tokens**），**无多轮重复**（no epoching），所有配置按完全一致的确定性顺序消费 Token；`model_seed` **仅控制模型权重初始化**，不影响数据顺序 |
| **验证集规模** | 探索期 API 验证集固定为 $2^{18} = 262{,}144$ 个 Token（约 262K）；**最终 Leaderboard 评测 48 小时大模型时会使用更多验证 Token** |
| **架构与优化器基线** | 与 Assignment 1 基本一致（JAX + Equinox `BasicCausalLM`：Pre-RMSNorm、per-head QK-Norm、RoPE、SwiGLU、无 Dropout）；词表默认 **32K**，序列长度固定 `seq_len = 512`，损失为 512-token 序列平均 Next-Token 交叉熵；支持 **AdamW** 与 **SGD**，均配 Warmup-Cosine 调度（文档示例 AdamW：`weight_decay=0.01`, `grad_clip_norm=1.0`, `warmup_frac=0.05`, `final_lr_frac=0.1`, `beta1=0.9`, `beta2=0.95`, `eps=1e-8`, `eps_root=1e-8`） |

### 3.2 六大 HTTP 端点与一致性强校验清单

API 服务地址为 `http://hyperturing.stanford.edu:8000`（交互式文档 `/docs`），**必须接入斯坦福校园网或 Stanford VPN**，所有请求均须携带请求头 `X-API-Key: <8位斯坦福学号>`（例如 `06123456`）。

| 端点 | 方法 | 请求载荷 / 路径参数 | 返回字段与核心行为 |
| :--- | :---: | :--- | :--- |
| `/budget` | `GET` | 无 | 返回 `used_seconds`、`remaining_seconds`、`total_budget_seconds`（43200.0） |
| `/submit` | `POST` | 完整 `training_config` JSON（8 个顶层键） | 成功返回 `experiment_id` 与更新后的 `budget_summary`；**重复配置返回 `409` 且不扣预算**；超出剩余预算返回 `400`；校验失败返回 `422` |
| `/experiments` | `GET` | 无 | 返回当前 API Key 提交的全部实验数组，每项含 `experiment_id`、`training_config`、`status` |
| `/experiment/{experiment_id}` | `GET` | 整数 `experiment_id` | 返回单条实验状态，用于轮询直至 `status.status_type == "completed"`，读取 `status.val_losses[-1]` |
| `/final_submission` | `POST` | `training_config` + `predicted_final_loss` | 提交 48 B200-hours 最终预测配置与预测损失；可重复提交，**最新提交覆盖先前记录**，返回含 `submitted_at` |
| `/final_submission` | `GET` | 无 | 返回当前已保存的最终提交，未提交时返回 `None` |

`status.status_type` 的四种状态流转：
- `"queued"`：排队等待调度（含 `queued_at`）；
- `"running"`：运行中（含已测得的 `val_losses`；含容器启动与抢占时间）；
- `"completed"`：正常完成（含 `used_runtime_seconds`、`val_losses`、`completed_at`）；
- `"failed"`：崩溃或超时（超时包含 `partial_val_losses`，但不可当作完整训练结果）。

#### 完整 API 调用参考示例（含全部 12 个架构键与优化器配置）

```python
import requests

API_BASE_URL = "http://hyperturing.stanford.edu:8000"
headers = {"X-API-Key": "<YOUR_8_DIGIT_STANFORD_ID>"}

# 1. 校验 API Key 与预算
budget = requests.get(f"{API_BASE_URL}/budget", headers=headers).json()
# {'used_seconds': 30.0, 'remaining_seconds': 43170.0, 'total_budget_seconds': 43200.0}

# 2. 构造并提交实验（POST /submit）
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
        "dtype": "bfloat16",          # 仅允许 "float32" 或 "bfloat16"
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
    "max_runtime_seconds": 30.0,      # /submit 要求在 1s 至剩余预算之间（文档基准 1s~12h）
    "model_seed": 0,
}

res = requests.post(f"{API_BASE_URL}/submit", headers=headers, json=training_config).json()
# {'experiment_id': 1, 'budget_summary': {'used_seconds': 30.0, 'remaining_seconds': 43170.0, 'total_budget_seconds': 43200.0}}

# 3. 轮询单条实验状态（GET /experiment/{id}）
exp = requests.get(f"{API_BASE_URL}/experiment/{res['experiment_id']}", headers=headers).json()
# {'experiment_id': 1, 'training_config': {...}, 'status': {'status_type': 'completed', 'val_losses': [3.1, 2.9, ...]}}

# 4. 提交与查询终评配置（POST / GET /final_submission）
final_payload = {"training_config": training_config, "predicted_final_loss": 2.75}
requests.post(f"{API_BASE_URL}/final_submission", headers=headers, json=final_payload).json()
requests.get(f"{API_BASE_URL}/final_submission", headers=headers).json()
```

#### 服务器端一致性校验规则（PDF 规范 + `training_config.py` 源码强断言）

提交前务必在本地用仓库自带的 `TrainingConfig` Pydantic 模型做一次前置校验，避免 `422` 错误或隐蔽的 GQA 报错：

| 校验项 | 必须满足的数学/类型约束 | 工程说明与易错点 |
| :--- | :--- | :--- |
| **隐藏维度与头数** | `hidden_size == num_attention_heads * head_dim` | 严格相等，且所有维度为正整数 |
| **禁止 GQA（关键！）** | `num_key_value_heads == num_attention_heads` | PDF 仅写整除条件，但 `training_config.py` 第 70 行硬断言禁用 GQA，不同数值必报 422 |
| **RoPE 偶数头维** | `head_dim % 2 == 0` | RoPE 需成对旋转维度；为了 B200 Tensor Core 满吞吐，强烈建议取 `64` 或 `128` |
| **FFN 宽度下界** | `intermediate_size >= hidden_size` | 保持 SwiGLU 标准比 $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$ 并向上对齐 64/128 的倍数 |
| **单步与分块整除链** | `total_train_tokens % (512 * train_batch_size) == 0` 且 `total_optimizer_steps % n_evals == 0` | 等价于 `total_train_tokens` 必须整除 `512 * train_batch_size * n_evals` |
| **验证集整除** | `262144 % (512 * val_batch_size) == 0` | 即 `val_batch_size` 必须是 512 的约数（推荐固定 `32` 或 `64`） |
| **数据与调度范围** | `total_train_tokens <= 500_000_000_000`，`dtype in {"float32", "bfloat16"}`，`warmup_frac` $\in [0, 1)$，`final_lr_frac` $\in [0, 1]$ | `FrozenForbidExtraModel` 禁止任何额外未知字段；务必选 `"bfloat16"` 以释放 B200 Tensor Core 算力 |

---

## 4. 12 B200-Hours 预算规划与端到端实验流水线

### 4.1 为什么均匀网格搜索会浪费 80% 以上的预算？

若同时扫描 5 个超参数维度（$N$、$D$、`peak_value`、`train_batch_size`、纵横比 $d_{\text{model}} / n_{\text{layer}}$），哪怕每维仅取 4 个点也有 $4^5 = 1024$ 组配置。在 43,200 秒硬上限下，均匀网格存在三重结构性浪费：

1. **算力耗散在远离最优岭（Optimal Ridge）的次优区**：过高 `lr` 发散、过低 `lr` 欠收敛、或极端 $D/N$ 长尾组合对包络线没有任何约束价值，却按真实秒数全额扣费；
2. **大算力单点吞噬预算**：等步长搜索中最大的几次运行往往消耗超过一半总预算，导致总实验点数坍缩、统计自由度不足；
3. **缺少等算力切片导致共线性**：随机散点 $(N, D)$ 将规模效应与数据效应混杂在一起，极易产生病态的参数估计相关性（$\alpha$ 与 $\beta$ 互换补偿）。

### 4.2 四阶段预算分配方案与端到端闭环

合理的工程实践是将 12 B200-hours（43,200 s）按信息增益划分为四个递进阶段：

| 阶段 | 预算占比 | 约合时长 | 核心实验内容与量化产出 |
| :--- | :---: | :---: | :--- |
| **Phase 0：吞吐与 MFU 标定** | ~5% | ~0.6 h（2,160 s） | 短跑（10–30 s/次、`n_evals=4`）测绘不同 $(d_{\text{model}}, n_{\text{layer}}, B)$ 在单卡 B200 上的真实 `tokens/sec`，建立 $\mathrm{TPS}(N, B)$ 回归模型与超时安全余量 |
| **Phase 1：小尺度超参岭搜索** | ~20% | ~2.4 h（8,640 s） | 固定 1–2 个中小算力切片（单次 1–4 分钟），正交扫描 `peak_value`、`train_batch_size` 与纵横比，拟合 $\eta^*(N)$ 与临界批大小 $B_{\text{crit}}$ |
| **Phase 2：对数等距 IsoFLOP 切片** | ~55% | ~6.6 h（23,760 s） | 布置 4–5 档对数等距时间/算力切片（如 30 s、120 s、480 s、1,800 s 级别），每档采样 5–7 个对数等距 $N_{ij}$（覆盖 $0.3 N^* \sim 3 N^*$），每点套用 Phase 1 缩放后的最优超参 |
| **Phase 3：双路线外推与高尺度校验** | ~20% | ~2.4 h（8,640 s） | 并行执行 **IsoFLOP 抛物线顶点外推**与 **Chinchilla 联合曲面 Huber 拟合**，并在高算力锚点（如 1–1.5 小时单次运行）做 1–2 次留出实测验证，校准预测损失并提交 `/final_submission` |

```text
+---------------------------------------------------------------------------+
| Phase 0: B200 吞吐率标定 (TPS & MFU Profiling, ~5% 预算)                    |
| 实测 tokens/sec(N, B, d_model)  ==>  建立 Wall-Clock <-> FLOPs 映射函数     |
| 为后续每个实验提供精确的 max_runtime_seconds (实测预估 * 1.4 安全余量)       |
+-------------------------------------+-------------------------------------+
                                      |
                                      v
+---------------------------------------------------------------------------+
| Phase 1: 小尺度超参岭搜索 (Hyperparameter Ridge, ~20% 预算)                  |
| 固定中小切片 C_probe，扫描 lr (peak_value)、train_batch_size、aspect_ratio   |
| 确定固定纵横比、宽度相关的峰值学习率规律 lr*(d_model) 与临界批大小 B_crit      |
+-------------------------------------+-------------------------------------+
                                      |
                                      v
+---------------------------------------------------------------------------+
| Phase 2: 对数等距 IsoFLOP 切片采样 (C_1 < C_2 < C_3 < C_4, ~55% 预算)       |
| 每切片取 5~7 个对数等距 N_{ij}，由 C_i = 6 N D 确定 D_{ij}                   |
| 在 (log10 N, L) 空间拟合抛物线 L = a2 x^2 + b2 x + c2                       |
| 提取低方差连续顶点: N*_slice = 10^(-b2 / 2a2), D*_slice = C_i / (6 N*)       |
+-------------------------------------+-------------------------------------+
                                      |
                                      v
+---------------------------------------------------------------------------+
| Phase 3: 双路线外推、不动点求解与高尺度留出验证 (~20% 预算)                   |
| 路线 A (IsoFLOP 幂律): log N* = log k_N + a log C                           |
| 路线 B (参数化曲面): L-BFGS-B + Huber 拟合 L(N,D) = E + A N^-a + B D^-b      |
| 联立求解 48h 不动点: C_48h = 6 * N*(C) * TPS(N*, B*) * 172,800s             |
| 用高尺度验证跑检验外推残差 ==> 生成配置并 POST /final_submission              |
+---------------------------------------------------------------------------+
```

<div class="takeaway">

**48 B200-hours 不动点求解原则**：不要先拍脑袋设定一个固定的 $C_{48\text{h}}$。正确做法是联立 $\mathrm{TPS}(N, B)$ 与缩放定律 $N^*(C)$：给定候选 $N$，算出实测吞吐 $\mathrm{TPS}(N, B^*(N))$ 与 48 小时总 Token 数 $D_{48\text{h}}(N) = 172{,}800 \cdot \mathrm{TPS}(N, B^*)$，进而得到真实算力 $C(N) = 6 N D_{48\text{h}}(N)$，迭代 2–3 步即可精确收敛到满足 $N = N^*(C(N))$ 的自洽不动点，既不欠跑浪费 48 小时额度，也不超跑触发中途截断。

</div>

---

## 5. 非幂律边界畸变修正与稳健参数化拟合

在真实 API 采集的数据上直接套用朴素回归极易出现系统性偏移。工程上必须显式消除三类非幂律边界畸变。

### 5.1 架构纵横比（Aspect Ratio）与 `BasicCausalLM` 精确参数核算

作业第 8 页规定使用近似公式 $N_{\text{non-emb}} \approx 12\, n_{\text{layer}}\, d_{\text{model}}^2$ 估算给定架构的非嵌入参数量。对照 `cs336_scaling/training/model/basic_model.py` 的逐层结构可以严格推导出其精确值：

1. **标准 MHA（禁用 GQA）**：$W_Q, W_K, W_V, W_O$ 四个无偏置投影矩阵各占 $d_{\text{model}}^2$，共 $4 d_{\text{model}}^2$ 个参数；
2. **无偏置 SwiGLU MLP**：`gate_proj`、`up_proj`（$d_{\text{model}} \to d_{\text{ff}}$）与 `down_proj`（$d_{\text{ff}} \to d_{\text{model}}$）共占 $3 d_{\text{model}} d_{\text{ff}}$ 个参数；
3. **归一化层**：每层含 `input_layernorm`、`post_attention_layernorm`（各 $d_{\text{model}}$）与 per-head `q_norm`、`k_norm`（各 $d_{\text{head}}$），顶层含最终 RMSNorm（$d_{\text{model}}$）。

汇总得到精确非嵌入参数量公式：

$$
N_{\text{non-emb}}^{\text{exact}} = n_{\text{layer}} \left(4 d_{\text{model}}^2 + 3 d_{\text{model}} d_{\text{ff}} + 2 d_{\text{model}} + 2 d_{\text{head}}\right) + d_{\text{model}}
$$

当设置 SwiGLU 标准膨胀比 $d_{\text{ff}} = \frac{8}{3} d_{\text{model}}$（并取 64 或 128 的倍数以对齐 B200 Tensor Core）时：

$$
4 d_{\text{model}}^2 + 3 d_{\text{model}} \left(\frac{8}{3} d_{\text{model}}\right) = 12 d_{\text{model}}^2
$$

二次主项与官方公式 $12\, n_{\text{layer}}\, d_{\text{model}}^2$ 严丝合缝，误差低于 1%。**关键纪律**：全系列缩放实验必须维持相对一致的纵横比 $d_{\text{model}} / n_{\text{layer}}$（例如锁定在 $32 \sim 64$ 区间）与一致的 $d_{\text{ff}} / d_{\text{model}} \approx 8/3$。若小模型采用极浅宽结构而大模型采用极深窄结构，深度表达瓶颈与串行 Kernel 开销会破坏同一模型族的平滑幂律。

### 5.2 远离最优岭的学习率与 Batch Size 失配

如果在从小模型（如 20M）到大模型（如 1B+）的扫描中机械沿用示例里的固定 `peak_value = 3e-4` 和 `train_batch_size = 128`，会从左右两侧同时扭曲 IsoFLOP 曲线：

- **学习率失配**：小模型通常需要更高学习率（约 $1\times 10^{-3} \sim 3\times 10^{-3}$），固定 `3e-4` 会使左侧小模型欠收敛、损失虚高；反之大模型对大学习率敏感，过高 `lr` 会引发梯度尖峰甚至发散，在右侧制造人为“翘尾”，导致拟合出的 $N^*$ 被系统性低估。参考 $\mu\text{P}$（Yang et al. [3]），在标准参数化下峰值学习率应随宽度或规模单调递减（如 $\eta^*(N) \propto N^{-\gamma_\eta}$，具体斜率由 Phase 1 在 2–3 个宽度上实测标定）。
- **批大小与总步数约束**：单步消费 Token 数为 $B_{\text{tok}} = 512 \times \text{train\_batch\_size}$，总优化步数 $S = D / B_{\text{tok}}$。小算力切片若批大小远超该损失水平下的**临界批大小**（Critical Batch Size, $B_{\text{crit}}$），总步数过少（例如少于几百步）会导致优化轨迹未充分下降；而大算力切片若批大小过小，则会因总步数过多且矩阵乘算术强度不足而拉低 B200 MFU。工程上应让批大小随算力平滑增大，同时确保每次有效实验的总步数位于合理区间（如 $S \ge 1{,}000$ 步）。

### 5.3 不可约熵下界 $E$ 对对数线性回归的曲率扭曲与 Huber 稳健拟合

自然语言在给定词表（32K）与语料（DCLM）下存在严格的**不可约熵下界**（Irreducible Entropy Floor）$E > 0$（通常在 $1.5 \sim 2.0$ nats 附近）。沿计算最优轨迹得到的最优损失满足：

$$
L_{\text{opt}}(C) = E + K C^{-\gamma}, \qquad \gamma = \frac{\alpha\beta}{\alpha + \beta}
$$

若直接对 $(\log C, \log L_{\text{opt}})$ 做朴素线性外推，计算其瞬时对数斜率：

<div class="formula-card">

<div class="box-label">熵下界扭曲公式与 Chinchilla Method 3 稳健拟合目标</div>

1. **对数斜率的系统性衰减**：

$$
\frac{d \log L_{\text{opt}}}{d \log C} = \frac{C}{L_{\text{opt}}} \frac{d L_{\text{opt}}}{dC} = -\gamma \cdot \frac{K C^{-\gamma}}{E + K C^{-\gamma}} = -\gamma \cdot \frac{L_{\text{opt}} - E}{L_{\text{opt}}}
$$

随算力 $C$ 增大，$L_{\text{opt}} \to E$，因子 $\frac{L_{\text{opt}} - E}{L_{\text{opt}}}$ 单调趋向 0，曲线在双对数坐标下必然**上凹趋平**。用小算力斜率直线外推 48 B200-hours 会**系统性低估最终验证损失**（过度乐观）。

2. **LogSumExp + Huber 稳健联合曲面拟合（Chinchilla Method 3）**：

$$
\min_{e,\, a,\, b,\, \alpha,\, \beta > 0} \sum_{k} \mathrm{Huber}_\delta \Big( \mathrm{LSE}\big(e,\; a - \alpha \log N_k,\; b - \beta \log D_k\big) - \log L_k \Big)
$$

其中 $\mathrm{LSE}(z_1, z_2, z_3) = \log(e^{z_1} + e^{z_2} + e^{z_3})$，等价于 $\hat{L}(N, D) = e^e + e^a N^{-\alpha} + e^b D^{-\beta}$。

</div>

LogSumExp 参数化同时带来三项数值优势：（1）天然保证 $E, A, B > 0$ 且无约束边界奇点；（2）对所有已完成的全部实验点 $\{(N_k, D_k, L_k)\}$ 联合建模，充分利用非最优切片的曲率信息；（3）采用 Huber 损失（如 $\delta = 10^{-3}$）配合 `scipy.optimize.minimize(..., method="L-BFGS-B")` 多初值网格重启，可有效抑制个别次优超参或验证集采样噪声引起的离群点干扰。

---

## 6. Leaderboard 终评任务与技术报告核查清单（50 分）

> **Problem (`scaling_laws`): Constructing scaling laws leaderboard (50 points)**

利用训练 API 在 **12 B200-hours 硬上限**内构建缩放定律，为单卡 **48 B200-hours** 目标运行选定验证损失最低的模型规模与完整超参数配置，并预测最终验证损失。官方对 48 小时运行的超参数几乎不设额外限制（仅需满足单卡 B200 与 API Schema 校验）。

### 6.1 `writeup.pdf` 必须完整回答的五大核心问题

| 报告维度 | 官方要求回答的核心问题 | 建议给出的量化证据与图表 |
| :--- | :--- | :--- |
| **1. 预算分配策略** | 给定 12 B200-hours 固定预算，如何决定查询哪些实验配置？ | 展示各阶段消耗秒数占比表、实验点在 $(\log N, \log D)$ 平面的分布散点图与等算力等高线 |
| **2. 缩放定律拟合方法** | 采用何种具体拟合方法（可结合 Kaplan [1]、Hoffmann [2]、Yang [3]）？ | 完整给出 IsoFLOP 抛物线顶点法与/或 Chinchilla Method 3 Huber-LSE 拟合方程、初值策略与优化器设置 |
| **3. 拟合优度评估** | 缩放定律对实测实验数据的拟合程度如何？ | 报告样本内残差分布、$R^2$、以及**高算力留出集（Hold-out / Leave-highest-C-out）预测误差**（外推可信度的金标准） |
| **4. 48h 目标预测** | 针对 48 B200-hours 预算，预测的最优模型规模 $N^*$ 与最终验证损失 $L^*$ 是多少？ | 展示从 B200 吞吐模型换算 $C_{48\text{h}}$ 的完整计算过程、$N^*(C)$ / $D^*(C)$ / $L^*(C)$ 外推曲线及置信区间 |
| **5. 完整超参数映射** | 训练该预测最优参数量模型所用的全部超参数是什么？ | 按官方公式 $N_{\text{non-emb}} \approx 12\, n_{\text{layer}}\, d_{\text{model}}^2$ 给出 $n_{\text{layer}}, d_{\text{model}}, d_{\text{ff}}, n_{\text{head}}, d_{\text{head}}$，以及外推得到的 `peak_value`、`train_batch_size`、`total_train_tokens` 等完整 JSON |

<div class="takeaway">

**提交 `/final_submission` 前的终极审计清单**：
1. **超时安全余量**：探索期每次提交 `max_runtime_seconds` 留出实测预估的 $1.3\times \sim 1.5\times$（完成后自动退还差额），防止超时颗粒无收；终评 48h 配置的 `total_train_tokens` 应留出约 3%–5% 时间余量（例如按 46 小时实测吞吐设定），确保 Cosine Decay 完整走完至 `final_lr_frac` 而非中途截断。
2. **Schema 与整除链路零报错**：本地运行 `TrainingConfig.model_validate(cfg)` 确认 `num_key_value_heads == num_attention_heads`、`dtype == "bfloat16"`、`head_dim` 为 64 或 128、且 `total_train_tokens` 同时整除 `512 * train_batch_size * n_evals`。
3. **正视 $2^{18}$ 验证集采样噪声**：探索期验证集仅 262,144 个 Token，单次验证损失存在约 $\pm 0.005 \sim 0.01$ 的统计方差；切勿为追逐 $0.002$ 的噪声波动而过度拟合或浪费预算重复微调同一超参。

</div>

---

## 7. 深度推导与工程自测题

{% details 推导 1：从 Chinchilla 参数化曲面严格推导最优缩放指数 a, b 与 D*/N* 漂移趋势 %}

**问题**：给定参数化损失函数 $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$（$E, A, B, \alpha, \beta > 0$）与算力约束 $C = 6ND$。
1. 使用拉格朗日乘子法推导 $N^*(C)$、$D^*(C)$ 及缩放指数 $a, b$；
2. 代入 Chinchilla 参数（$\alpha = 0.34, \beta = 0.28, A = 406.4, B = 410.7$），计算 $a, b$ 并判断最优比值 $D^*/N^*$ 随总算力 $C$ 增大如何变化。

**解答**：

1. **拉格朗日函数与 KKT 条件**：
   构造 $\mathcal{L}(N, D, \lambda) = E + A N^{-\alpha} + B D^{-\beta} + \lambda(6ND - C)$，分别对 $N, D$ 求偏导并令为零：

   $$
   \frac{\partial \mathcal{L}}{\partial N} = -\alpha A N^{-\alpha - 1} + 6\lambda D = 0 \implies \alpha A N^{-\alpha} = 6\lambda ND = \lambda C
   $$

   $$
   \frac{\partial \mathcal{L}}{\partial D} = -\beta B D^{-\beta - 1} + 6\lambda N = 0 \implies \beta B D^{-\beta} = 6\lambda ND = \lambda C
   $$

   消去 $\lambda C$ 得均衡条件 $\alpha A N^{-\alpha} = \beta B D^{-\beta}$。代入 $D = \frac{C}{6N}$：

   $$
   \alpha A N^{-\alpha} = \beta B \left(\frac{C}{6}\right)^{-\beta} N^\beta \implies N^{\alpha + \beta} = \frac{\alpha A}{\beta B} \left(\frac{C}{6}\right)^\beta
   $$

   从而解得闭式最优解与幂律指数：

   $$
   N^*(C) = G \left(\frac{C}{6}\right)^{\frac{\beta}{\alpha + \beta}}, \qquad D^*(C) = G^{-1} \left(\frac{C}{6}\right)^{\frac{\alpha}{\alpha + \beta}}, \qquad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}
   $$

   对应 $a = \frac{\beta}{\alpha + \beta}$，$b = \frac{\alpha}{\alpha + \beta}$，恒有 $a + b = 1$。

2. **Chinchilla 数值检验与 $D^*/N^*$ 漂移**：
   代入 $\alpha = 0.34, \beta = 0.28$：
   - $a = \frac{0.28}{0.62} \approx 0.4516$，$b = \frac{0.34}{0.62} \approx 0.5484$；
   - 比值满足 $\frac{D^*(C)}{N^*(C)} = G^{-2} \left(\frac{C}{6}\right)^{b - a} \propto C^{0.0968}$。
   由于 $\alpha > \beta$（即 $b > a$），最优 Token-to-Param 比值并非严格恒定为 $20\times$，而是随算力 $C$ 缓慢上升；仅在 $C \in [10^{20}, 10^{24}]$ FLOPs 常见预训练区间内恰好落在 $15\times \sim 25\times$ 附近，形成“$D \approx 20N$”的经验准则。

{% enddetails %}

{% details 推导 2：IsoFLOP 抛物线顶点方差与离散 argmin 量化倒退机制 %}

**问题**：设在固定算力切片 $C_i$ 上，对 $n$ 个对数等距采样点 $x_j = \log_{10} N_{ij}$（相邻间距 $\Delta x$）测得带噪损失 $L_j = a_2 x_j^2 + b_2 x_j + c_2 + \epsilon_j$（$\epsilon_j \sim \mathcal{N}(0, \sigma_\epsilon^2)$）。
1. 推导二次拟合顶点 $x^* = -b_2 / (2a_2)$ 的有效置信条件与方差尺度；
2. 结合 `data/isoflops_curves.json` 解释为什么直接取离散 $\arg\min$ 会在 $C = 6\times 10^{20} \to 1\times 10^{21}$ 处出现 $N_{\text{opt}}$ 倒退。

**解答**：

1. **曲率置信条件与渐近方差**：
   仅当二次项系数满足严格正曲率 $a_2 > 0$ 时，驻点 $x^* = -\frac{b_2}{2a_2}$ 才是极小值。在对称中心化采样下，二次回归系数的方差满足 $\mathrm{Var}(\hat{b}_2) \propto \frac{\sigma_\epsilon^2}{n (\Delta x)^2}$、$\mathrm{Var}(\hat{a}_2) \propto \frac{\sigma_\epsilon^2}{n (\Delta x)^4}$。由 Delta 方法在顶点附近线性化得：

   $$
   \mathrm{Var}(\hat{x}^*) \approx \frac{\mathrm{Var}(\hat{b}_2)}{4 a_2^2} \propto \frac{\sigma_\epsilon^2}{a_2^2\, n\, (\Delta x)^2}
   $$

   可见曲率 $a_2$ 越小（大算力谷底越平）、采样宽度 $\Delta x$ 越窄或验证集噪声 $\sigma_\epsilon$ 越大，顶点定位方差越大；同时若采样区间未跨过真实谷底导致单侧采样，甚至会出现 $\hat{a}_2 \le 0$ 的拟合崩溃。

2. **离散 $\arg\min$ 的量化倒退机制**：
   离散取最小值会在 $[-\frac{\Delta x}{2}, +\frac{\Delta x}{2}]$ 引入均匀量化截断误差（对应参数量 $1.3\times \sim 1.6\times$ 的跳动）。在 `data/isoflops_curves.json` 中：
   - $C = 6\times 10^{20}$ 时，真实连续谷底在 $6.57\times 10^9$，离散网格点 `6.971e9` 恰落在谷底略偏右位置；
   - $C = 1\times 10^{21}$ 时，连续谷底右移至 $8.58\times 10^9$，但该切片相邻网格点分别为 `6.859e9`（偏左 $0.097$ dex）与 `1.080e10`（偏右 $0.100$ dex），受曲线轻微非对称性影响，偏左点损失略低，导致算力扩大 $1.67\times$ 后离散最优参数量反而从 $6.971\times 10^9$ 倒退至 $6.859\times 10^9$。二阶抛物线拟合利用全部 8 个点的曲率信息，消除了单点网格量化误差。

{% enddetails %}

{% details 工程自测 3：48 B200-hours 算力换算与最终 TrainingConfig 合法性审计 %}

**问题**：假设 Phase 0 实测单卡 B200（`dtype="bfloat16"`）在 $N_{\text{non-emb}} \approx 1.2\text{B}$、`train_batch_size = 256`（每步 $256 \times 512 = 131{,}072$ tokens）下的稳定吞吐为 `165,000 tokens/s`。
1. 估算按 48 小时满跑（$T = 172{,}800\text{ s}$）与留出 4% 安全余量（$T_{\text{safe}} = 165{,}888\text{ s}$）时分别对应的总训练 Token 数与总算力 $C_{48\text{h}}$；
2. 若选定架构 `num_hidden_layers = 24`、`hidden_size = 2048`、`num_attention_heads = 16`、`intermediate_size = 5504`，求：
   - (a) 官方公式 $12\, n_{\text{layer}}\, d_{\text{model}}^2$ 与 `BasicCausalLM` 精确非嵌入参数量的数值及相对偏差；
   - (b) 若设定 `n_evals = 16`、`train_batch_size = 256`、`val_batch_size = 32`，核对所有 `TrainingConfig` 校验条件并给出合法的 `total_train_tokens`。

**解答**：

1. **48 B200-hours 算力与 Token 预算换算**：
   - 满 48 小时（172,800 s）：$D_{\max} = 165{,}000 \times 172{,}800 = 2.8512 \times 10^{10}$ tokens（约 28.51B），对应 $C_{48\text{h}} \approx 6 \times 1.2\times 10^9 \times 2.8512\times 10^{10} \approx 2.053 \times 10^{20}$ FLOPs（$D/N \approx 23.8\times$）。
   - 留 4% 安全余量（165,888 s，约 46.08 h）：$D_{\text{safe}} = 165{,}000 \times 165{,}888 \approx 2.737 \times 10^{10}$ tokens，可避免因集群轻微抖动导致最后几个 chunk 未跑完而被超时中断。

2. **参数量核对与 `TrainingConfig` 合法性审计**：
   - **(a) 参数量对比**：
     - 官方近似公式：$12 \times 24 \times 2048^2 = 1{,}207{,}959{,}552 \approx 1.208\text{B}$；
     - `BasicCausalLM` 精确值（$d_{\text{head}} = 2048 / 16 = 128$）：
       每层参数 $= 4(2048)^2 + 3(2048)(5504) + 2(2048) + 2(128) = 16{,}777{,}216 + 33{,}816{,}576 + 4{,}352 = 50{,}598{,}144$；
       总计 $= 24 \times 50{,}598{,}144 + 2048 = 1{,}214{,}357{,}504 \approx 1.214\text{B}$，仅比近似公式高 $+0.53\%$（因为 $5504 / 2048 = 2.6875 \approx 8/3$，且 5504 为 128 的整数倍）。
   - **(b) 强校验清单审计**：
     - `head_dim = 128`（偶数且对齐 Tensor Core，合法）；
     - `num_key_value_heads` 必须设为 `16`（严禁 GQA）；
     - `val_batch_size = 32` 整除 `512`（合法）；
     - 单块 Token 步长 $= 512 \times 256 \times 16 = 2{,}097{,}152$（即 $2^{21}$）。对 $D_{\text{safe}} \approx 2.737\times 10^{10}$ 向下取整为 $2^{21}$ 的整数倍：

     $$
     \text{total\_train\_tokens} = \left\lfloor \frac{2.737 \times 10^{10}}{2{,}097{,}152} \right\rfloor \times 2{,}097{,}152 = 13{,}051 \times 2{,}097{,}152 = 27{,}369{,}930{,}752
     $$

     总计 $208{,}816$ 个优化步，每 $13{,}051$ 步执行一次验证评估，100% 通过 API 强校验。

{% enddetails %}

---

## 8. 参考文献（Bibliography）

1. **[1] J. Kaplan et al.**, *"Scaling Laws for Neural Language Models."* 2020.
2. **[2] J. Hoffmann et al.**, *"Training Compute-Optimal Large Language Models."* 2022.
3. **[3] G. Yang et al.**, *"Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer."* 2022.
