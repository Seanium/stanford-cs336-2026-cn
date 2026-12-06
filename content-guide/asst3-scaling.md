Assignment 3 是 Stanford CS336 将前面所有硬件效率、Transformer 架构设计与 Chinchilla 缩放理论真正串联起来的系统级实战。与纯离线查表的模拟作业不同，2026 Spring 版的 A3 直接接入了真实单卡 NVIDIA B200 训练集群 API：**你的硬约束不再是抽象的 FLOPs，而是 12 B200-hours（43,200 秒）的真实探索挂钟时间，以及 48 B200-hours（172,800 秒）的最终竞赛训练时间。** 本精学指南围绕“受限预算下的实验设计”、“二阶 IsoFLOP 顶点提取”、“非幂律边界畸变修正”与“B200 吞吐-算力双向校准”展开完整推导与工程实战解析。

---

## 1. 系统定位与全局工程地图

在完整的 LLM 训练工程栈中，A3 解决的核心问题是：**如何在只花费正式训练 25% 预算（12h vs 48h）的前提下，以最小方差外推并锁定 48 B200-hours 下的全局最优配置 $(N^*, D^*, B^*, \eta^*, n_{\text{layer}}^*, d_{\text{model}}^*)$。**

要做好 A3，必须同时求解两个耦合系统方程：

1. **统计缩放曲面（Statistical Loss Surface）**：

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \qquad C = 6ND
$$

2. **硬件执行吞吐映射（Hardware Throughput Model）**：

$$
C_{\text{real}}(T) = \int_0^T 6 N \cdot \text{TPS}(N, B, d_{\text{model}}) \, dt \approx T \cdot \text{Peak\_FLOPS}_{\text{B200, BF16}} \cdot \text{MFU}(N, B, d_{\text{model}})
$$

仅懂理论的开发者往往假设 B200 的 MFU 是常数（例如 50%），直接按固定算力推算 $C_{48\text{h}}$；但在真实 `BasicCausalLM`（JAX + Equinox + Flash-HoG）训练循环中，小规模模型的 MFU 可能只有 15%–25%，而中大规模、Tensor Core 对齐（`head_dim=64/128`、`hidden_size` 与 `intermediate_size` 为 128 的倍数）且批大小充足的模型 MFU 可达 45%–55%+。**若忽略 $\text{MFU}(N, B)$ 随规模的变化，对 48 小时的总 Token 容量估算会直接偏差 2 倍以上！**

<div class="callout" markdown="1">

**核心源码洞察（来自 `cs336_scaling/training/run.py` 与 `budget.py`）**：
1. **编译时间免费，运行时间计费**：`run.py` 在执行完数据拷贝、模型初始化和 `outer_loss` 的 XLA 图编译（`compile_seconds`）之后，才记录 `train_started_at = time.perf_counter()`。这意味着你的 12 小时预算只消耗在真实的步进训练与每块 `val_losses` 评估上。
2. **预留与退还机制**：提交实验时按 `max_runtime_seconds` 预扣预算，完成后按 `clip(used_runtime_seconds, 1.0, max_runtime_seconds)` 结算并退还差额。但若触发超时（`used > max_runtime_seconds`），则全额没收 `max_runtime_seconds` 且标记为 `failed`。因此预留时间应按实测速率留出 1.3–1.5 倍安全余量，避免超时颗粒无收。

</div>

---

## 2. 严格 API 预算下的实验设计策略

### 2.1 为什么均匀网格搜索（Uniform Grid Search）会浪费 80% 以上的预算？

假设探索 5 个超参数维度（`N`、`D`、`lr`、`batch_size`、纵横比 `d_model / n_layers`），哪怕每个维度只取 4 个网格点，笛卡尔积也高达 $4^5 = 1024$ 次实验。在 43,200 秒的预算下，这种均匀网格存在三重致命浪费：

1. **大量算力浪费在远离最优岭（Optimal Ridge）的次优区**：例如 $N$ 极小而 $D$ 极大的长尾组合，或者 `lr` 过高导致发散、过低导致欠拟合的组合，其对最终包络线的约束贡献几乎为零，却按真实耗时扣费。
2. **指数级尾部成本主导预算**：在均匀网格或等步长搜索中，最大算力配置的单次运行耗时往往占总预算的 50% 以上，导致实验数量被压缩到极少，统计自由度崩溃。
3. **缺少等算力约束无法直接解耦 $N$ 与 $D$**：如果随机采样 $(N, D)$，算力 $C = 6ND$ 杂乱分布，不同点之间混杂了规模效应与数据效应，导致拟合病态（Collinear）。

### 2.2 对数等距 IsoFLOP 切片 + 二阶抛物线顶点提取

为了在有限预算下获得方差最低的锚点 $(C_i, N^*(C_i))$，工程上应采用**分阶段预算分配 + 对数等距 IsoFLOP 切片**：

| 阶段 | 预算占比 | 约合 B200 时长 | 核心任务与产出 |
| :--- | :---: | :---: | :--- |
| **Phase 0：吞吐与管线校准** | ~5% | ~0.6 小时（~2,160 s） | 短跑（如 `n_evals=4`、10–30 秒/次）测绘不同 $(d_{\text{model}}, n_{\text{layer}}, B)$ 在单卡 B200 上的真实 `tokens/sec` 与 MFU，建立时间-算力换算模型 |
| **Phase 1：小尺度超参岭搜索** | ~20% | ~2.4 小时（~8,640 s） | 固定 1–2 个中小算力切片（如 2–5 分钟/次），扫描 `peak_value`（学习率）、`train_batch_size` 与纵横比 `d_model / n_layers`，锁定学习率缩放律 $\eta^*(N)$ 与临界批大小 |
| **Phase 2：对数等距 IsoFLOP 切片** | ~55% | ~6.6 小时（~23,760 s） | 选取 4–5 个对数等距算力切片 $C_1 < C_2 < C_3 < C_4$（覆盖约 30s、120s、480s、1800s 级别），每个切片内取 5–7 个对数等距参数量 $N_{ij}$ 并保持 $D_{ij} = C_i / (6N_{ij})$ |
| **Phase 3：高尺度验证与留出检查** | ~20% | ~2.4 小时（~8,640 s） | 在接近预测最优配比的高算力预算（如 1–1.5 小时单次运行）上做 1–2 次验证跑，校验模型外推预测 Loss 与真实实测 Loss 的一致性并微调 $E, A, B, \alpha, \beta$ |

#### 为什么在 $(\log N, L)$ 空间拟合二阶抛物线求顶点，比直接取离散 $\arg\min$ 更优？

在每个固定算力切片 $C_i$ 上，设自变量为 $x = \log_{10} N$，观测损失为 $L(x)$。在最优规模邻域内进行二阶泰勒展开（即抛物线局部逼近）：

$$
L(x) \approx a x^2 + b x + c \qquad (a > 0)
$$

对 $x$ 求导并令一阶导数为零，即可解析提取该切片的连续最优顶点：

$$
\frac{dL}{dx} = 2ax + b = 0 \implies x^*_{\text{slice}} = -\frac{b}{2a} \implies N^*_{\text{slice}} = 10^{-b/(2a)}
$$

对应的最优训练 Token 数与最小预测损失分别为：

$$
D^*_{\text{slice}} = \frac{C_i}{6 N^*_{\text{slice}}}, \qquad L^*_{\text{slice}} = c - \frac{b^2}{4a}
$$

**用官方 `data/isoflops_curves.json` 实测对比“离散 $\arg\min$”与“二阶顶点提取”**：

在作业给定的 9 个切片（72 条数据）中，如果我们按 PDF 提示直接取 `argmin(final_loss)`，会观察到明显的离散网格误差：
- 在 $C = 6\times 10^{20}$ 时，离散最低点为 $N = 6.971\times 10^9$；
- 在 $C = 1\times 10^{21}$ 时，离散最低点却**反常倒退**至 $N = 6.859\times 10^9$（因为该切片恰好没有采样在 $8.6\times 10^9$ 附近，离散点落在了偏左位置）！
- 这导致离散 $\arg\min$ 拟合出的幂律指数为 $N_{\text{opt}} \propto C^{0.4687},\; D_{\text{opt}} \propto C^{0.5313}$，显著偏离真实的均衡缩放。
- 而如果在每个切片上做 $(\log_{10} N, L)$ 二次抛物线拟合（注意去除明显偏离抛物线区的极端离群点效果更佳），提取出的顶点序列为 $6.08\times 10^8 \to 8.01\times 10^8 \to 1.41\times 10^9 \to 2.01\times 10^9 \to 2.62\times 10^9 \to 4.50\times 10^9 \to 6.57\times 10^9 \to 8.58\times 10^9 \to 1.50\times 10^{10}$，**严格单调递增**，对数线性回归得出 $N_{\text{opt}} \propto C^{0.5146},\; D_{\text{opt}} \propto C^{0.4854}$，方差大幅降低！

---

## 3. 端到端实验与外推流水线全景图

下面这幅 ASCII 流水线图概括了从 B200 实测采样到最终提交 `/final_submission` 的完整工程闭环：

```text
+-------------------------------------------------------------------------+
|  Phase 0: B200 吞吐率校准 (TPS & MFU Profiling, ~5% 预算)                 |
|  实测 tokens/sec(N, B, d_model)  ==>  建立 Wall-Clock <-> FLOPs 映射     |
|  精确标定 48 B200-hours (172,800s) 对应的真实可执行算力上限 C_48h         |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|  Phase 1: 小尺度超参岭搜索 (Hyperparameter Ridge, ~20% 预算)              |
|  固定 C_probe，扫描 lr (peak_value)、train_batch_size、aspect_ratio       |
|  拟合/验证 muP 缩放规律: lr*(N) 与临界批大小 B_crit，消除远离岭的失配      |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|  Phase 2: 对数等距 IsoFLOP 切片采样 (C_1 < C_2 < C_3 < C_4, ~55% 预算)   |
|  每个切片固定时间/算力预算，按对数均匀布置 5~7 个 N_{ij}，D_{ij}=C_i/(6N)   |
|  在 (log10 N, L) 空间拟合二次抛物线 L = a x^2 + b x + c                   |
|  解析提取低方差连续顶点: N*_slice = 10^(-b / 2a), D*_slice = C_i/(6N*)    |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|  Phase 3: 双路线联合外推与验证 (Extrapolation & Verification, ~20% 预算)  |
|  路线 A (IsoFLOP 幂律): log N* = log k_N + a log C ==> 预测 N*(C_48h)     |
|  路线 B (Chinchilla 联合曲面): Huber / L-BFGS-B 拟合                     |
|         L(N, D) = E + A * N^(-alpha) + B * D^(-beta) (剥离熵下界 E)       |
|  交叉核对两条路线的 N*(C_48h) 与 L_pred(N*, D*)，做高尺度锚点实测校准     |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|  Phase 4: 架构参数化与终评提交 (POST /final_submission)                   |
|  满足 12 * n_layer * d_model^2 ~= N* 及所有 TrainingConfig 校验约束:     |
|  num_kv_heads == num_heads (无GQA), head_dim 为偶数(64/128对齐TensorCore) |
|  total_train_tokens % (512 * B) == 0, total_steps % n_evals == 0        |
+-------------------------------------------------------------------------+
```

---

## 4. 交互实验室：Chinchilla 最优分配与过训练权衡

在进入数学边界效应剖析前，可以通过下方的交互实验室直观体验不同总算力预算 $\log_{10}(C)$（$10^{20} \sim 10^{26}$ FLOPs）以及不同 Token-to-Param 倍率（$D/N$，从 Chinchilla 基准 $20\times$ 到面向推理优化的过训练 $300\times$）对 $N^*$、$D^*$ 与预测验证损失的影响：

<div data-widget="cs336-chinchilla"></div>

**工程观察提示**：
- 在 CS336 A3 的 48 B200-hours 设定下，评测目标纯粹是**最小化最终验证损失**（不考虑后续推理部署成本），因此最佳策略是严格贴近当前架构与数据集真实测得的**计算最优倍率 $D^*/N^*$**（通常在 Chinchilla 基准附近），而非像推理优先的 Llama-3 那样采用 $100\times$ 以上的过训练。
- 当你把倍率从 $20\times$ 拉高到 $100\times$ 时，交互面板显示模型参数量缩小为原来的 $1/\sqrt{5} \approx 0.447$ 倍，而由于处于 U 形抛物线底部附近，预测 Loss 仅上升约 $0.03 \sim 0.06$；这恰恰解释了为什么 IsoFLOP 曲线底部较平缓——要精确捕获抛物线底部的中心坐标 $N^*$，采样点必须覆盖两侧足够宽的动态范围（例如从 $0.3 N^*$ 到 $3 N^*$），让二次曲率 $a$ 显著大于验证集采样噪声！

---

## 5. 非幂律边界效应与稳健凸优化建模

在实际通过 API 采集数据时，天真地对所有运行结果套用朴素对数线性回归往往会得到严重失真的外推结果。以下是三个最常见的非幂律边界畸变源及其数学/工程化解方案。

### 5.1 架构纵横比（Aspect Ratio）与 `BasicCausalLM` 精确参数核算

在作业第 8 页，官方要求使用近似公式 $N_{\text{non-emb}} \approx 12 n_{\text{layer}} d_{\text{model}}^2$ 估算非嵌入参数量。但阅读仓库源码 `cs336_scaling/training/model/basic_model.py` 后，可以发现实际模型的几个关键结构特征：

1. **SwiGLU MLP**：每个Decoder层包含 `gate_proj`、 `up_proj`（$d_{\text{model}} \to d_{\text{ff}}$）和 `down_proj`（$d_{\text{ff}} \to d_{\text{model}}$），共 $3 d_{\text{model}} d_{\text{ff}}$ 个参数。
2. **MHA + QK-Norm**：`training_config.py` 强制禁止 GQA（`num_key_value_heads == num_attention_heads`），因此 $Q, K, V, O$ 投影总计 $4 d_{\text{model}}^2$ 个参数，外加 `q_norm` 和 `k_norm`（各 $d_{\text{head}}$）以及 `input_layernorm`、`post_attention_layernorm`（各 $d_{\text{model}}$）。
3. **非嵌入总参数精确公式**：

$$
N_{\text{non-emb}}^{\text{exact}} = n_{\text{layer}} \left(4 d_{\text{model}}^2 + 3 d_{\text{model}} d_{\text{ff}} + 2 d_{\text{model}} + 2 d_{\text{head}}\right) + d_{\text{model}}
$$

当设定标准 SwiGLU 比例 $d_{\text{ff}} = \frac{8}{3} d_{\text{model}}$（并取 64 或 128 的倍数以对齐 B200 Tensor Core）时，主项恰好等于 $4 d_{\text{model}}^2 + 3 \cdot \frac{8}{3} d_{\text{model}}^2 = 12 d_{\text{model}}^2$！因此，**在全部缩放实验中应保持相对一致的纵横比（Aspect Ratio $d_{\text{model}} / n_{\text{layer}}$，如 $32 \sim 64$ 之间）以及固定的膨胀比 $d_{\text{ff}} / d_{\text{model}} \approx 8/3$**；切忌在小模型上用 2 层极宽、大模型上用 48 层极窄，否则层数过浅导致深度表达瓶颈、层数过深导致串行通信/Kernel 开销激增，都会打破单参数家族的幂律平滑性。

### 5.2 远离最优岭的 `batch_size` 与学习率（`lr`）失配

如果在从小模型（例如 20M 参数）到大模型（例如 500M+ 参数）的 IsoFLOP 扫描中**硬编码固定的学习率（如始终使用示例的 `peak_value = 3e-4`）和固定的 `train_batch_size = 128`**：

- **小模型欠优化或偏低**：小模型通常能承受且需要更高的学习率（例如 $1\times 10^{-3} \sim 3\times 10^{-3}$），固定 `3e-4` 在短步数下收敛不充分，使左侧分支损失虚高。
- **大模型梯度发散或震荡**：大模型对较大学习率更敏感；若从固定高 `lr` 切换，大模型损失会突然抬升甚至 NaN，在 IsoFLOP 曲线右侧造成人为“翘尾”，使拟合出的 $N^*$ 被严重低估。
- **批大小与临界批大小（Critical Batch Size）**：单步消耗 Token 数为 $B_{\text{tok}} = 512 \times \text{train\_batch\_size}$。若在大算力切片下 `train_batch_size` 过小，总步数 $S = D / B_{\text{tok}}$ 过多，每步 B200 Kernel 启动开销拉低 MFU；反之若小算力切片下 `train_batch_size` 过大（远超该损失水平下的 $B_{\text{crit}}$），总优化步数 $S$ 过少（例如少于几百步），模型还没走完有效梯度路径就已经耗尽 Token 预算，同样导致损失虚高！

**工程对策**：借鉴 $\mu\text{P}$（Yang et al., [3]）与 DeepSeek Scaling Law 的经验，**峰值学习率应随模型宽度/规模单调下调**（如 $\eta^*(d_{\text{model}}) \propto d_{\text{model}}^{-\gamma}$ 或根据 Phase 1 小尺度调优经验公式确定），同时保持每个运行的总优化步数在合理区间（例如 $\ge 1,000 \sim 2,000$ 步以上），并在每个算力切片内使批大小随算力平滑增长。

### 5.3 不可约熵下界 $E$ 对朴素对数线性回归的扭曲与 Huber / 非线性拟合

语言建模的交叉熵损失存在一个由自然语言自身随机性决定的**不可约熵下界（Irreducible Entropy Floor）** $E > 0$（在 32K 词表与 DCLM 语料上通常在 $1.5 \sim 2.0$ nats 左右）。

考虑沿着计算最优轨迹 $N^* \propto C^a, D^* \propto C^b$ 得到的总损失函数：

$$
L_{\text{opt}}(C) = E + K \cdot C^{-\gamma}
$$

如果直接对 $\log L_{\text{opt}}$ 与 $\log C$ 做**朴素线性回归**：

$$
\frac{d \log L}{d \log C} = \frac{C}{L} \frac{dL}{dC} = -\gamma \cdot \frac{K C^{-\gamma}}{E + K C^{-\gamma}} = -\gamma \cdot \frac{L - E}{L}
$$

可见：**对数斜率并不是常数 $-\gamma$**！随着算力 $C$ 增大、损失 $L$ 逼近下界 $E$，因子 $\frac{L - E}{L}$ 不断变小，使得 $\log L$ vs $\log C$ 曲线出现明显的**上凹弯曲（渐近平坦）**。如果你用小算力区域拟合出的直线斜率直接外推到 48 B200-hours，**预测出的最终验证损失一定会过度乐观（偏低甚至可能突破物理下界）**！

#### 正确的非线性参数化拟合（Chinchilla Method 3）

为了同时解决不可约下界 $E$ 与部分失败/嘈杂实验点的离群干扰，应在所有**已完成的有效实验集合** $\{(N_k, D_k, L_k)\}$ 上直接拟合完整参数化损失曲面：

$$
\hat{L}(N, D) = E + A N^{-\alpha} + B D^{-\beta} = \exp(e) + \exp(a - \alpha \log N) + \exp(b - \beta \log D)
$$

工程上使用 `scipy.optimize.minimize`（`method="L-BFGS-B"`）或 `scipy.optimize.least_squares(..., loss="huber")` 最小化对数预测误差的 **Huber 损失**（对偶发次优超参或噪声点不敏感）：

$$
\min_{e, a, b, \alpha, \beta > 0} \sum_{k} \text{Huber}_\delta \Big( \text{LSE}\big(e,\; a - \alpha \log N_k,\; b - \beta \log D_k\big) - \log L_k \Big)
$$

其中 $\text{LSE}(x_1, x_2, x_3) = \log(e^{x_1} + e^{x_2} + e^{x_3})$ 保证了 $E, A, B$ 严格为正且数值梯度绝对稳定。对于 `scipy.optimize.curve_fit`，也建议先采用多组随机初值重启（Multi-start initialization）并通过约束边界 `bounds=([0, 0, 0, 0, 0], [5, inf, inf, 2, 2])` 防止局部极小或指数退化。

<div class="callout" markdown="1">

**实操防踩坑清单（提交 `/submit` 与 `/final_submission` 前必查）**：
- **严禁 GQA**：虽然 PDF 第 5 页写了 `num_attention_heads` 整除 `num_key_value_heads`，但源码 `training_config.py` 第 70 行强校验 `num_key_value_heads == num_attention_heads`！提交不同数值会直接 422 验证报错。
- **`n_evals` 与整除链路**：必须同时满足 `total_train_tokens % (512 * train_batch_size) == 0` 且 `(total_train_tokens // (512 * train_batch_size)) % n_evals == 0`，以及 `262144 % (512 * val_batch_size) == 0`（推荐固定 `val_batch_size = 32` 或 `64`）。
- **验证集规模差异意识**：探索期 API 使用 $2^{18}$ 个验证 Token，而最终 48 小时评测使用更大的验证集。由于随机抽样方差 $\sigma \propto 1/\sqrt{N_{\text{val}}}$，单次评估存在约 $\pm 0.005 \sim 0.01$ 的统计波动，切勿把微小波动当成真实超参优势。

</div>

---

## 6. 深度推导与自测思考题

{% details 深度推导 1：IsoFLOP 抛物线顶点公式与离散 argmin 的偏差机制 %}

**问题**：给定固定算力切片 $C_i$ 下的一组实验 $(\log_{10} N_{ij}, L_{ij})$，假设在最优规模附近二次近似成立：$L(x) = a x^2 + b x + c$，其中 $x = \log_{10} N$。
1. 请推导解析最优参数量 $N^*_{\text{slice}}$、最优 Token 数 $D^*_{\text{slice}}$ 及最小曲率置信条件；
2. 解释为什么在等比采样间距 $\Delta x = \log_{10}(N_{j+1} / N_j)$ 下，直接取离散 $\arg\min_j L_{ij}$ 会产生非单调跳变与系统性指数偏差？

**完整解答**：
1. **解析推导**：
   对目标函数 $L(x) = a x^2 + b x + c$ 求一阶与二阶导数：
   $$
   L'(x) = 2ax + b, \qquad L''(x) = 2a
   $$
   只有当拟合得到的二次项系数满足严格正曲率 $a > 0$（开口向上）时，驻点才是全局极小值：
   $$
   x^* = -\frac{b}{2a} \implies N^*_{\text{slice}} = 10^{-b/(2a)}
   $$
   代入算力约束 $C_i = 6 N D$，即得 $D^*_{\text{slice}} = \frac{C_i}{6} \cdot 10^{b/(2a)}$。从二阶拟合残差与设计矩阵 $(X^T X)^{-1}$ 可知，当采样点对称覆盖在 $x^*$ 两侧时，顶点位置的渐近方差 $\text{Var}(x^*) \propto \frac{\sigma_\epsilon^2}{a^2 n (\Delta x)^4}$——曲率 $a$ 越大、采样跨度越充分，顶点估计越精确。

2. **离散 $\arg\min$ 的系统性误差**：
   若仅以步长 $\Delta x$ 采样的网格点中损失最小者作为 $N_{\text{opt}}(C_i)$，量化截断误差在 $[- \frac{\Delta x}{2}, +\frac{\Delta x}{2}]$ 内均匀分布（对应 $N$ 上约 $1.3\times \sim 1.6\times$ 的量化抖动）。
   在官方数据集 `data/isoflops_curves.json` 中，相邻算力切片对参数区间的起点和倍率略有变动：在 $C = 6\times 10^{20}$ 时网格点 `6.971e9` 恰落在谷底右侧，而到 $C = 1\times 10^{21}$ 时，实际连续谷底在 `8.578e9`，但邻近网格点分别是 `6.859e9`（偏左 $0.097$ dex）和 `1.080e10`（偏右 $0.100$ dex），受微小的非对称曲率影响，`6.859e9` 损失略低，导致离散 $\arg\min$ 在算力增加 $1.67\times$ 后最优参数量反而倒退！通过跨点二阶拟合吸收全部 8 个点的曲率信息，消除了单点网格量化误差。

{% enddetails %}

{% details 深度推导 2：从 Chinchilla 参数化曲面严格推导最优缩放指数 a 与 b %}

**问题**：已知参数化损失函数为
$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$
其中 $E, A, B, \alpha, \beta > 0$。在固定算力预算约束 $C = 6 N D$ 下，使用拉格朗日乘子法严格推导：
1. 最优参数量 $N^*(C)$ 与最优 Token 数 $D^*(C)$ 的闭式解析解；
2. 幂律缩放指数 $a, b$（满足 $N^* \propto C^a,\; D^* \propto C^b$）与 $\alpha, \beta$ 的关系，并代入 Chinchilla 经典参数（$\alpha = 0.34, \beta = 0.28, A = 406.4, B = 410.7$）验证 $D^*/N^*$ 随 $C$ 的变化趋势。

**完整解答**：
1. **拉格朗日最优性条件（KKT 条件）**：
   因为 $D = \frac{C}{6N}$，可将问题化为单变量无约束优化，或构造拉格朗日函数：
   $$
   \mathcal{L}(N, D, \lambda) = E + A N^{-\alpha} + B D^{-\beta} + \lambda (6ND - C)
   $$
   分别对 $N, D$ 求偏导并令为零：
   $$
   \frac{\partial \mathcal{L}}{\partial N} = -\alpha A N^{-\alpha - 1} + 6\lambda D = 0 \implies \alpha A N^{-\alpha} = 6\lambda N D = \lambda C
   $$
   $$
   \frac{\partial \mathcal{L}}{\partial D} = -\beta B D^{-\beta - 1} + 6\lambda N = 0 \implies \beta B D^{-\beta} = 6\lambda N D = \lambda C
   $$
   两式消去 $\lambda C$，得到核心均衡等式（**模型与数据的边际算力收益相等**）：
   $$
   \alpha A N^{-\alpha} = \beta B D^{-\beta}
   $$
   将 $D = \frac{C}{6N}$ 代入上式求解 $N$：
   $$
   \alpha A N^{-\alpha} = \beta B \left(\frac{C}{6N}\right)^{-\beta} = \beta B \cdot 6^\beta C^{-\beta} N^\beta
   $$
   整理得：
   $$
   N^{\alpha + \beta} = \frac{\alpha A}{\beta B \cdot 6^\beta} C^\beta \implies N^*(C) = G \cdot \left(\frac{C}{6}\right)^{\frac{\beta}{\alpha + \beta}}, \qquad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}
   $$
   同理代入 $N = \frac{C}{6D}$ 得：
   $$
   D^*(C) = G^{-1} \cdot \left(\frac{C}{6}\right)^{\frac{\alpha}{\alpha + \beta}}
   $$

2. **幂律指数与 Chinchilla 数值检验**：
   由此直接读出缩放指数：
   $$
   a = \frac{\beta}{\alpha + \beta}, \qquad b = \frac{\alpha}{\alpha + \beta}, \qquad a + b = 1
   $$
   代入交互实验室采用的 Chinchilla Eq.10 参数（$\alpha = 0.34, \beta = 0.28, A = 406.4, B = 410.7$）：
   - $a = \frac{0.28}{0.34 + 0.28} \approx 0.4516$，$b = \frac{0.34}{0.62} \approx 0.5484$；
   - 注意到因为 $\alpha > \beta$（即 $b > a$），随着总算力 $C$ 增大，**最优 Token-to-Param 比值 $\frac{D^*}{N^*} \propto C^{b - a} = C^{0.0968}$ 并非严格恒定为 20，而是随算力缓慢上升**！不过在 $C \in [10^{20}, 10^{24}]$ 的跨度内，因子 $G$ 使得 $D^*/N^*$ 稳定落在 $15 \sim 25$ 附近，从而形成著名的“$D \approx 20N$”经验法则。

{% enddetails %}

{% details 自测思考题 3：48 B200-hours 算力换算与最终配置合法性审计 %}

**问题**：假设你在 Phase 0 对单卡 B200（`dtype="bfloat16"`）进行了吞吐率基准测试，发现当 $N_{\text{non-emb}} \approx 1.2\text{B}$、`train_batch_size = 256`（即每步 $256 \times 512 = 131,072$ tokens）时，扣除编译时间后的稳定吞吐率达到 `165,000 tokens/sec`。
1. 请估算在该吞吐下，**48 B200-hours** 对应的总训练 Token 数 $D_{\text{budget}}$ 与总算力 $C_{48\text{h}}$（使用 $C = 6ND$）；
2. 若你最终通过缩放定律选定 `num_hidden_layers = 24`、`hidden_size = 2048`、`num_attention_heads = 16`、`intermediate_size = 5504`，请核对：
   - (a) 按官方近似公式 $12 n_{\text{layer}} d_{\text{model}}^2$ 与按 `BasicCausalLM` 精确代码分别算出的非嵌入参数量是多少？偏差多少？
   - (b) 如果设定 `n_evals = 16`，结合 `train_batch_size = 256`、`seq_len = 512`，请检查 `total_train_tokens` 需要满足什么整除取整条件才不会被 API 拒绝？

**完整解答**：
1. **48 B200-hours 总 Token 与 FLOPs 换算**：
   - 48 小时总秒数：$T = 48 \times 3600 = 172,800\text{ s}$。
   - 若在该规模下实测吞吐为 $165,000\text{ tokens/s}$（实际工程中需验证该 $N$ 与 $D$ 满足 IsoFLOP 曲线最优解，若 $N$ 变动，吞吐会相应变化，需联立 $\text{TPS}(N)$ 与 $6ND = 6 N \cdot \text{TPS}(N) \cdot T$ 求解不动点）：
     $$
     D_{\text{budget}} \approx 165,000 \times 172,800 \approx 2.851 \times 10^{10}\text{ tokens (28.5B tokens)}
     $$
   - 若参数量为 $1.2\times 10^9$，则 $D / N \approx 23.8\times$，总算力：
     $$
     C_{48\text{h}} \approx 6 \times (1.2 \times 10^9) \times (2.851 \times 10^{10}) \approx 2.05 \times 10^{20}\text{ FLOPs}
     $$
     （注：对于单卡 B200 BF16 峰值约 2.25 PFLOPS 稀疏 / ~1.125 PFLOPS 稠密，或者按约 2.25e15 算力下的有效 MFU ~53%，$1.125\times 10^{15} \times 0.53 \times 172,800$ 恰好同量级，具体以 API 实际 B200 实测为准，切忌盲猜理论峰值！）

2. **参数量核对与 `TrainingConfig` 合法性审计**：
   - **(a) 参数量对比**：
     - 官方近似公式：$12 \times 24 \times 2048^2 = 12 \times 24 \times 4,194,304 = 1,207,959,552 \approx 1.208\text{B}$。
     - `BasicCausalLM` 精确非嵌入参数（$d_{\text{head}} = 2048 / 16 = 128$）：
       每层参数 $= 4(2048)^2 + 3(2048)(5504) + 2(2048) + 2(128) = 16,777,216 + 33,816,576 + 4,352 = 50,598,144$；
       24 层 + 最终 RMSNorm（2048）$= 24 \times 50,598,144 + 2048 = 1,214,357,504 \approx 1.214\text{B}$（与 $12 L d^2$ 仅差 $+0.53\%$，因为 $5504 / 2048 = 2.6875 \approx 8/3$）。
   - **(b) `TrainingConfig` 合法性审计**：
     - `head_dim = 2048 / 16 = 128`（偶数且对齐 Tensor Core，合法）；
     - `num_key_value_heads` 必须设为 `16`（等于 `num_attention_heads`，禁止 GQA）；
     - 单步 Token 数：$512 \times 256 = 131,072$；
     - 因 `n_evals = 16`，总 Token 数 `total_train_tokens` 必须整除 $16 \times 131,072 = 2,097,152$（即 $2^{21}$）！若直接填 `28_510_000_000` 会触发 HTTP 422 校验失败；应取最近整除倍数：$\lfloor 2.851\times 10^{10} / 2,097,152 \rfloor \times 2,097,152 = 13,594 \times 2,097,152 = 28,508,782,592$（共 $217,504$ 个优化步，每 $13,594$ 步做一次验证）。

{% enddetails %}
