**Stanford CS336（Spring 2026）第 10 讲交互精学指南**，对应主讲人 Percy Liang 的可执行讲义 `lecture_10.py`。在整套课程栈中，本讲承接 [Lecture 4 注意力变体与 MoE](../lec04-attention-moe/)、[Lecture 5 GPU 与 TPU 微架构](../lec05-gpus-tpus/)、[Lecture 6 Profiling 与 Triton 核函数](../lec06-kernels-triton/) 与 [Lecture 8 张量/流水线 3D 并行](../lec08-parallelism-3d/)，将硬件 Roofline 模型、架构压缩、数值量化、概率采样与操作系统内存管理汇聚到在线推理服务栈中，并直接呼应 [Lecture 11 μP 与推理感知过训练](../lec11-scaling-laws-mup/) 及 [Lecture 16 RLVR 与 GRPO 采样系统](../lec16-rlvr-grpo/)。

![推理系统全景与核心组件架构示意图](/assets/images/inference-schema.png)

<div class="intuition-box">
<div class="box-label">本讲核心主线：从硬件瓶颈到系统解法的四级跃迁</div>

训练阶段张量形状静态已知，核心目标是最大化计算利用率（MFU）；而推理面向动态并发流量且受限于自回归顺序依赖，核心矛盾是**在严格的首字延迟（TTFT）与单 token 生成延迟（TPOT）约束下，突破 Decode 阶段的 HBM 带宽墙与显存碎片壁垒**。全文按以下四级递进展开：

1. **量化诊断（第 1–3 节）**：建立 `einops` 维度记号、Roofline 算术强度模型与解析延迟/吞吐模型，定量证明为何 Prefill 处于计算受限而 Decode 处于访存受限（Attention 强度锁死在 $< 1$）；
2. **有损瘦身（第 4 节）**：在不显著损精度前提下压低 HBM 访存量——架构级 KV 压缩（GQA / MLA / CLA / SWA / DeepSeek-V4）、低比特量化（FP8 / INT8 / INT4 / GPTQ / AWQ）与剪枝蒸馏；
3. **无损加速（第 5 节）**：利用“验证快于生成”的不对称性，通过投机采样（Speculative Sampling / Medusa / EAGLE）与修正拒绝采样实现数学严格无损的解码提速；
4. **动态服务系统（第 6 节）**：引入 Continuous Batching（Orca）、操作系统式分页内存 PagedAttention（vLLM）与 Prefill-Decode 物理分离，驾驭异步到达、变长序列与前缀共享。

</div>

---

## 1. 推理工作负载全景、核心指标与张量记号

### 1.1 推理经济性与生态版图

预训练是一次性固定成本，而推理会在模型全生命周期中被反复调用无数次，直接决定大模型的边际算力经济学。推理主要出现在三类核心场景：

1. **生产级在线与离线应用**：聊天机器人（Chatbots）、代码补全（Code completion）、智能体（Agents）以及大规模批量数据处理（Batch data processing）；
2. **模型评测（Model evaluation）**：在指令遵循、代码与数学推理基准上执行大规模生成采样与打分（参见 [Lecture 12 大模型评估体系](../lec12-evaluation/)）；
3. **强化学习采样（Reinforcement learning）**：每次策略更新前均需对同一提示词采样大量候选轨迹再经奖励模型或验证器打分（参见 [Lecture 16 RLVR 与 GRPO](../lec16-rlvr-grpo/)）。

从真实 token 消耗量级可以直观看出推理规模对训练规模的反超：
- **日均推理规模**：据公开报道，OpenAI 每日处理的推理 token 总量高达约 **8.6T tokens/天**（[PYMNTS 报道](https://www.pymnts.com/artificial-intelligence-2/2025/openai-bests-google-in-race-for-consumer-ai-token-consumption/)）；
- **旗舰预训练参照**：作为对照，[DeepSeek-V4 技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf) 披露其完整预训练语料规模为 **32T tokens**——头部服务商不到 4 天的线上推理 token 流量即等同于一次旗舰级预训练。

此外，交互范式的演进正在进一步放大推理算力支出：
- **聊天机器人（Chatbots）**：绝大部分输出 token 直接交付人类阅读，人类阅读速率构成了天然吞吐上限；
- **智能体（Agents）**：典型执行链路为 `query → 内部推理与工具调用轨迹（internal trace）→ 面向人类的最终输出`，内部思维链与多轮工具交互使单次请求生成的 token 数几乎可以**无界增长**；
- **铁律**：每多生成 1 个 token，就对应实打实的显存带宽与算力支出（`tokens generated = compute spent`）。

围绕推理基础设施，行业已形成清晰的闭源/开源服务商与推理引擎生态：

| 生态层级 | 代表机构 / 项目 | 核心定位与架构特点 |
| :--- | :--- | :--- |
| **闭源模型服务商** | OpenAI、Anthropic、Google | 自研模型与专用推理集群深度协同 |
| **开源权重托管商** | Together、Fireworks、Baseten、DeepInfra、Groq、Cerebras | 托管开源权重，或在 LPU / 晶圆级 SRAM 硬件上追求极限低延迟 |
| **vLLM**（[GitHub](https://github.com/vllm-project/vllm)） | UC Berkeley | 率先提出 **PagedAttention**，通用 GPU 集群推理部署的默认基准引擎 |
| **SGLang**（[项目主页](https://sgl-project.github.io/)） | UC Berkeley | 率先提出 **RadixAttention** 前缀树缓存，针对多轮对话与 Agent 轨迹高度优化 |
| **TensorRT-LLM**（[官方文档](https://nvidia.github.io/TensorRT-LLM/overview.html)） | NVIDIA | 面向 NVIDIA GPU 底层微架构与 FP8/FP4 Tensor Core 的极致算子与图编译优化 |
| **llama.cpp**（[GitHub](https://github.com/ggml-org/llama.cpp)） | 开源社区 | 纯 C++ 实现，支持低比特量化与 CPU / Apple Silicon 本地端侧推理 |

### 1.2 三大核心性能指标与训练-推理的本质分野

工程上衡量推理系统“快慢”必须拆分三个正交甚至相互制约的指标：

- **首字延迟（Time-to-First-Token, TTFT）**：从客户端发出请求到收到第一个生成 token 的等待耗时，核心决定交互式应用的响应手感；
- **每 Token 生成延迟（Latency / TPOT，单位 `seconds/token`）**：针对**单个请求**，连续产出后续每个 token 的平均间隔，决定流式输出是否流畅；
- **系统总吞吐量（Throughput，单位 `tokens/second`）**：系统在**多并发请求**下每秒合计产出的 token 总数，决定批处理速度与单 token 硬件折旧成本。

**为何推理难以复制训练的高硬件利用率？**
- **监督训练（Training）**：整条序列的所有输入与目标 token 预先全部可见，可沿序列长度维直接构造大型稠密矩阵乘法（GEMM），轻松填满 GPU 的 Tensor Core 计算阵列；
- **自回归推理（Inference）**：第 $t+1$ 个 token 严格依赖第 $t$ 个 token 的采样结果，无法跨未来时间步并行生成，每一步的运算退化为极瘦矩阵甚至矩阵-向量乘法，硬件计算单元严重饥饿。

### 1.3 Transformer 张量维度记号与形状约定

后续推导沿用 Google JAX Scaling Book（[Scaling Book: Transformers](https://jax-ml.github.io/scaling-book/transformers/)）中类似 `einops` 的维度记号，通过维度角色直接读出矩阵乘法形状与算力账本：

- **基础符号**：$B$（批大小 Batch size）、$T$（当前前向步待计算的 token 数）、$S$（当前依赖的历史上下文长度）、$D$（模型隐藏维）、$F$（MLP 中间扩展维）、$N$（Query 注意力头数）、$K$（Key/Value 注意力头数）、$H$（单头维度）、$L$（Transformer 层数）、$V$（词表大小）。
- **三类维度角色**：
  - **收缩维（Contracting dimension）**：同时出现在左右两个操作数中，并在乘加求和后从输出张量中消失。例如 $BT\color{red}{D} \times \color{red}{D}H \to BTH$ 中，$D$ 为收缩维；
  - **常规维（Regular dimension）**：仅出现在其中一个操作数中，直接保留在输出张量中（如上例中的 $B, T, H$）；
  - **批处理维（Batching dimension）**：同时出现在两个操作数中且同样保留在输出张量中，表示对各独立样本并行执行运算。例如 $\color{blue}{B}\color{red}{D} \times \color{blue}{B}\color{red}{D} \to B$ 表示对 $B$ 对 $D$ 维向量独立求内积。

| 架构约定 | 数学关系 | 物理含义说明 |
| :--- | :---: | :--- |
| **MLP 扩展比** | $F = 4D$ | 标准 FFN 上投影倍率（SwiGLU 三矩阵实践常取约 $\frac{8}{3}D$ 并对齐至 128 倍数，通用推导统一记为 $F$） |
| **多头拆分** | $D = N \cdot H$ | 模型隐藏维等分为 $N$ 个 Query 注意力头 |
| **GQA 分组** | $N = K \cdot G$ | $N$ 个 Query 头划分为 $K$ 组，每组 $G = N/K$ 个 Query 头共享 1 组 K/V 头 |
| **序列角色** | 训练 $S = T$；推理区分 $S, T$ | Prefill 阶段 $T = S$（一次性编码完整 Prompt）；Decode 阶段 $T = 1$（基于 $S$ 个历史 token 预测 1 个新 token） |

### 交互实验：对比预训练静态显存账本与推理部署基线

借助下方交互账本，可将模型参数规模 $N$ 分别映射到训练期的 `16 B/参数` 静态显存（BF16 权重 + 梯度 + FP32 主权重与 AdamW 一/二阶矩）与推理期的 `2 B/参数`（BF16 仅权重，无梯度与优化器），并感受 32T 级预训练总计算量与每日 8.6T 推理流量的尺度关系：

<div class="interactive-widget" data-widget="cs336-accounting"></div>

<div class="intuition-box">
<div class="box-label">动手观察：为何 13B 模型训练需要多卡而推理能塞进单卡 H100</div>

1. 将参数量滑块调至 `13 B`：训练静态显存高达 `208 GB`（需至少 4 张 H100 切分）；而进入推理期去掉梯度与优化器后，BF16 权重瞬间缩水 $8\times$ 至仅 `26 GB`，在单张 80 GB H100 上留出超过 `50 GB` 空间供 **KV Cache** 使用；
2. 将参数量拉至 `70 B`：即便推理仅存 BF16 权重也需 `140 GB`（超出单卡 80 GB），此时必须借助 **FP8/INT4 量化** 或 **张量并行（TP）** 才能完成部署。

</div>

---

## 2. Roofline 第一性原理：Prefill 与 Decode 的算术强度背离

理解全部推理系统优化的统一方程，是将 Transformer 拆解为**权重共享的线性/MLP 层**与**序列独占 KV Cache 的 Attention 层**，分别计算它们在 Prefill（$T=S$）与 Decode（$T=1$）下的**算术强度**（Arithmetic Intensity）并与硬件 Roofline 拐点对标（参考 [Scaling Book: Inference](https://jax-ml.github.io/scaling-book/inference/)）。

### 2.1 矩阵乘法的算术强度与硬件 Roofline 拐点

考虑一次单层线性变换 $Y = XW$，输入 $X \in \mathbb{R}^{B \times D}$，权重 $W \in \mathbb{R}^{D \times F}$。在 **BF16（每元素占 2 字节）** 精度下逐项统计 FLOPs 与 HBM 访存字节数：

1. 从 HBM 读取输入矩阵 $X$（$B \times D$）：$2BD$ 字节；
2. 从 HBM 读取权重矩阵 $W$（$D \times F$）：$2DF$ 字节；
3. 执行矩阵乘法 $Y = XW$（每个输出元素需 $D$ 次乘加，即 $2D$ FLOPs）：总计 $2BDF$ FLOPs；
4. 将输出矩阵 $Y$（$B \times F$）写回 HBM：$2BF$ 字节。

```python
# lecture_10.py: review_of_arithmetic_intensity()
flops = 2 * B * D * F
bytes_transferred = 2 * B * D + 2 * D * F + 2 * B * F
intensity = (flops / bytes_transferred).simplify()

# 假设 B << D, F：令 D = c*B, F = c*B 并取 c -> oo
intensity_limit = intensity.subs(D, c * B).subs(F, c * B).limit(c, oo).simplify()
assert intensity_limit == B
```

<div class="formula-card">
<div class="box-label">补全推导 · 矩阵乘法算术强度与 $B \ll D, F$ 渐近化简</div>

由算术强度定义 $I = \frac{\text{FLOPs}}{\text{Bytes}}$，代入上述四步结果并上下同除 $2DF$：

$$
I = \frac{2BDF}{2BD + 2DF + 2BF} = \frac{BDF}{BD + DF + BF} = \frac{B}{1 + \frac{B}{F} + \frac{B}{D}}
$$

在大模型中典型隐藏维 $D \sim 4096\text{–}8192$、$F \sim 11008\text{–}28672$。当批大小满足 $B \ll D, F$ 时，令 $D = cB, F = cB$ 并取 $c \to \infty$：

$$
\lim_{c \to \infty} \frac{B}{1 + \frac{1}{c} + \frac{1}{c}} = \mathbf{B}\text{ FLOP/Byte}
$$

**极端情形 $B = 1$（矩阵-向量乘 GEMV）**：每从 HBM 搬运整个 $D \times F$ 权重矩阵（$2DF$ 字节），仅执行 $2DF$ 次浮点运算，算术强度跌至 **$I \approx 1\text{ FLOP/Byte}$**。

</div>

将计算算术强度与 GPU 芯片的**硬件临界算术强度（Accelerator Intensity / Ridge Point）** $I_{\text{hw}} = \frac{\text{Peak FLOP/s}}{\text{HBM Bandwidth}}$ 对标：

| 旗舰加速器 | 数值精度 | 稠密峰值算力 | HBM 带宽 | 硬件拐点 $I_{\text{hw}}$ | Compute-bound 门槛（BF16 权重） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA H100 SXM** | BF16 | $989\text{ TFLOP/s}$ | $3.35\text{ TB/s}$ | **$295.2\text{ FLOP/B}$** | $B > 295$ |
| **NVIDIA H100 SXM** | FP8 | $1{,}979\text{ TFLOP/s}$ | $3.35\text{ TB/s}$ | **$590.7\text{ FLOP/B}$** | 需结合权重字节数 $b_w=1$ 核算 |
| **NVIDIA B200 SXM** | BF16 | $2{,}250\text{ TFLOP/s}$ | $8.00\text{ TB/s}$ | **$281.3\text{ FLOP/B}$** | $B > 281$ |

- 若 $I > I_{\text{hw}}$：算子处于**计算受限区**（Compute-bound），Tensor Core 满载运行（理想状态）；
- 若 $I < I_{\text{hw}}$：算子处于**访存受限区**（Memory-bound），计算单元大量空转等待 HBM 数据搬运（推理瓶颈根源）。

### 2.2 从朴素推理的 $O(T^3)$ 到 KV Cache 与两阶段分化

如果不保留历史中间状态，采用**朴素推理（Naive Inference）**——每生成 1 个新 token 都将整段已有序列重新输入 Transformer 前向计算——会造成灾难性的算力浪费：

<div class="formula-card">
<div class="box-label">补全推导 · 朴素无缓存推理的 $O(T^3)$ 复杂度与 KV Cache 的显存换算力</div>

在第 $t$ 步前向传播时，注意力层需计算 $t \times t$ 因果注意力矩阵，单步计算量为 $\Theta(t^2 D)$。从头连续生成 $T$ 个 token 的总注意力计算量为：

$$
\sum_{t=1}^{T} \Theta(t^2 D) = \Theta\!\left(D \cdot \frac{T(T+1)(2T+1)}{6}\right) = \mathbf{\Theta(T^3 D)}
$$

由于因果掩码（Causal Mask）保证前缀位置 $1, \dots, t-1$ 的隐藏状态与 Key/Value 投影在后续步中**完全不变**，只需将历史 Key 与 Value 向量缓存在 HBM 中，即 **KV Cache**：

- **KV Cache 形状**：批大小 $B$ $\times$ 历史长度 $S$ $\times$ 网络层数 $L$ $\times$ KV 头数 $K$ $\times$ 单头维 $H$ $\times$ $2$（Key 与 Value 各一份）。
- 引入 KV Cache 后，第 $t$ 步只需用新 token 的 Query 与缓存中的 $t$ 个历史 KV 做点积，单步计算量降至 $\Theta(tD)$，生成 $T$ 个 token 的总注意力计算量从 $O(T^3 D)$ 骤降至 $\sum_{t=1}^T \Theta(tD) = \mathbf{\Theta(T^2 D)}$。

</div>

引入 KV Cache 后，任何一次推理请求自然分裂为计算特征截然不同的两个阶段：
1. **Prefill（预填充阶段，$T = S$）**：将长度为 $S$ 的用户提示词一次性并行送入网络，构造初始 KV Cache 并输出第 1 个新 token 的 logits；
2. **Generation / Decode（自回归解码阶段，$T = 1$）**：每次仅输入上一步刚采出的 1 个 token，读取权重与全部历史 KV Cache，产出下 1 个 token 并追加至 KV Cache。

### 2.3 MLP 层算术强度：SwiGLU 账本与权重量化对 $B^*$ 的影响

在现代门控 MLP（SwiGLU / GeGLU，包含 $W_{\text{up}} \in \mathbb{R}^{D \times F}$、$W_{\text{gate}} \in \mathbb{R}^{D \times F}$、$W_{\text{down}} \in \mathbb{R}^{F \times D}$ 三个权重矩阵）中，设激活精度为 BF16（2 字节），权重量化位宽为通用变量 **$b_w$ 字节**（BF16 取 2，FP8/INT8 取 1，INT4 取 0.5），逐项核算 `lecture_10.py` 中的 8 个操作步骤：

| 步骤 | 操作描述 | HBM 访存量（Bytes） | 浮点计算量（FLOPs） |
| :---: | :--- | :---: | :---: |
| 1 | 读取输入 $X \in \mathbb{R}^{B \times T \times D}$ | $2BTD$ | $0$ |
| 2 | 读取三个权重矩阵 $W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$ | $3 b_w DF$ | $0$ |
| 3–4 | 计算 $U = X W_{\text{up}}$ 并写回 $U \in \mathbb{R}^{B \times T \times F}$ | $2BTF$ | $2BTDF$ |
| 5–6 | 计算 $G = X W_{\text{gate}}$ 并写回 $G \in \mathbb{R}^{B \times T \times F}$ | $2BTF$ | $2BTDF$ |
| 7–8 | 计算 $Y = (\text{GeLU}(G) \odot U) W_{\text{down}}$ 并写回 $Y \in \mathbb{R}^{B \times T \times D}$ | $2BTD$ | $2BTDF$ |
| **合计** | **完整门控 MLP 层**（注：融合核可省去 $U, G$ 写回，但渐近结论不变） | **$4BTD + 4BTF + 3 b_w DF$** | **$6BTDF$** |

```python
# lecture_10.py: arithmetic_intensity_of_inference() — MLP (BF16: b_w = 2)
flops = 6 * B * T * D * F
bytes_transferred = 4 * B * T * D + 4 * B * T * F + 6 * D * F
intensity = (flops / bytes_transferred).simplify()
# 假设 B*T << D, F
intensity_limit = intensity.subs(D, c * B * T).subs(F, c * B * T).limit(c, oo).simplify()
assert intensity_limit == B * T
```

<div class="formula-card">
<div class="box-label">补全推导 · 通用权重位宽 $b_w$ 下的 MLP 算术强度与临界批大小 $B^*$</div>

分子分母同除 $3 b_w DF$：

$$
I_{\text{MLP}} = \frac{6BTDF}{4BTD + 4BTF + 3 b_w DF} = \frac{\frac{2BT}{b_w}}{1 + \frac{4}{3 b_w}\frac{BT}{F} + \frac{4}{3 b_w}\frac{BT}{D}} \xrightarrow{BT \ll D, F} \mathbf{\frac{2BT}{b_w}}
$$

代入不同阶段与量化路径，立得关键工程结论：
- **BF16 基准（$b_w = 2 \implies I_{\text{MLP}} \approx BT$）**：
  - **Prefill（$T = S$）**：$I_{\text{MLP}}^{\text{prefill}} \approx B S$。即使 $B=1$，只要提示词长 $S \ge 295$，在 H100 上就已稳居**计算受限区**；
  - **Decode（$T = 1$）**：$I_{\text{MLP}}^{\text{decode}} \approx B$。在 H100 上必须维持并发批大小超过 **$B^* \approx 295$** 才能打满 Tensor Core——而在线交互服务的实时并发数往往远低于 295 且剧烈波动。
- **W4A16 仅权重量化（$b_w = 0.5$，反量化至 BF16 Tensor Core 计算）**：权重访存压缩 $4\times$，使 $I_{\text{MLP}}^{\text{decode}} \approx 4B$，而算力天花板仍为 BF16 的 $989\text{ TFLOP/s}$，因此临界批大小 **$B^*$ 同步缩小 4 倍至 $\approx 74$**；在 $B < 74$ 的访存受限区，MLP 延迟直接降低 **$4\times$**。
- **W8A8 / FP8（$b_w = 1$，启用 FP8 Tensor Core 使峰值算力翻倍至 $1{,}979\text{ TFLOP/s}$）**：权重访存减半带来实打实的 **$2\times$ 延迟降低**，但因峰值算力同步翻倍，硬件拐点抬升至 $I_{\text{H100}}^{\text{FP8}} \approx 590.7$，故令 $2B \ge 590.7$ 解得打满 FP8 峰值仍需 **$B^* \approx 295$**。可见**在内存墙左侧（$B < B^*$），降低权重位宽永远线性削减访存延迟**。

</div>

### 2.4 Attention 层死穴：$I_{\text{Attn}}^{\text{decode}} < 1$ 与 GQA/MLA 的破局

再核算使用 **FlashAttention**（中间 $S \times T$ 注意力分数矩阵常驻片上 SRAM、不落 HBM）时的标准 MHA（$K = N$，即 $KH = NH = D$，BF16 精度）访存与计算账本：

1. 从 HBM 读取 $Q \in \mathbb{R}^{B \times T \times D}$、历史 $K \in \mathbb{R}^{B \times S \times D}$、历史 $V \in \mathbb{R}^{B \times S \times D}$：$2BTD + 2BSD + 2BSD = 4BSD + 2BTD$ 字节；
2. 片上计算注意力分数 $A = Q K^\top$：$2BSTD$ FLOPs；
3. 片上计算加权输出 $Y = \text{softmax}(A) V$：$2BSTD$ FLOPs；
4. 将输出 $Y \in \mathbb{R}^{B \times T \times D}$ 写回 HBM：$2BTD$ 字节。

```python
# lecture_10.py: arithmetic_intensity_of_inference() — Attention (FlashAttention, MHA)
flops = 4 * B * S * T * D
bytes_transferred = 4 * B * S * D + 4 * B * T * D
intensity = (flops / bytes_transferred).simplify()
assert intensity == S * T / (S + T)

prefill_intensity = intensity.subs(T, S).simplify()
assert prefill_intensity == S / 2      # Prefill: 随序列长度线性增长

generate_intensity = intensity.subs(T, 1).simplify()
assert generate_intensity < 1          # Decode: 恒小于 1，批处理完全无效
```

<div class="formula-card">
<div class="box-label">补全推导 · 为何增批对 MHA Decode 无效，以及 GQA / MLA 如何打破 $I < 1$ 诅咒</div>

1. **标准 MHA（$K = N$）**：分子分母的批大小 $B$ 与隐藏维 $D$ 彻底消去：

$$
I_{\text{Attn}}^{\text{MHA}} = \frac{4BSTD}{4BSD + 4BTD} = \frac{ST}{S + T} \implies
\begin{cases}
I_{\text{Attn}}^{\text{prefill}} = \dfrac{S^2}{2S} = \dfrac{S}{2} & (T = S) \\[8pt]
I_{\text{Attn}}^{\text{decode}} = \dfrac{S}{S + 1} < \mathbf{1} & (T = 1)
\end{cases}
$$

**根本原因**：在 MLP 层，所有 $B$ 条并发序列共享同一份权重矩阵（$W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$ 与 $B$ 无关），增大 $B$ 可以摊薄读权重成本；而在 Attention 层，**每条序列独占自己的 KV Cache**（$Q, K, V$ 全部随 $B$ 线性增长），增加并发请求并不能复用 HBM 中的历史 KV，算术强度永远锁死在 $< 1$（距离 H100 拐点相差近 $300\times$）。

2. **GQA 破局（$G = N / K$ 个 Query 头共享 1 组 KV 头）**：FLOPs 仍为 $4BSTD$，但每组 K/V 向量从 HBM 读入片上 SRAM 一次即可同时服务 $G$ 个 Query 头，KV 访存体积缩为原来的 $1/G$（即 $4BS(D/G)$ 字节）：

$$
I_{\text{Attn, GQA}}^{\text{decode}} = \frac{4BSD}{4BS(D/G) + 4BD} = \frac{S}{S/G + 1} = \frac{G \cdot S}{S + G} \xrightarrow{S \gg G} \mathbf{G = \frac{N}{K}}
$$

3. **MLA 矩阵吸收破局（全部 $N$ 个头共享同一条低秩潜在向量 $c_j \in \mathbb{R}^{d_c}$）**：在融合核函数中，每个历史位置的 $c_j$ 只需从 HBM 读取**一次**（$2BS d_c$ 字节），片上同时用于 $N$ 个头的得分内积（$2BSN d_c$ FLOPs）与值加权求和（$2BSN d_c$ FLOPs），在忽略解耦 RoPE 时算术强度直冲：

$$
I_{\text{Attn, MLA}}^{\text{decode}} = \frac{4BSN d_c}{2BS d_c + 4BN d_c} = \frac{2SN}{S + 2N} \xrightarrow{S \gg 2N} \mathbf{2N}
$$

在 DeepSeek-V2（$N = 128, d_c = 512, d_R = 64$）中，计入 64 维解耦 RoPE 后仍有 $I \approx N \cdot \frac{2d_c + d_R}{d_c + d_R} \approx \mathbf{241.8\text{ FLOP/B}}$，即使在 $B=1$ 下也逼近 H100 算力拐点！

</div>

下表与 Roofline 示意图汇总两阶段各算子的硬件状态：

| 推理阶段 | 算子模块 | 算术强度公式（BF16） | 典型数值（H100 拐点 295） | 瓶颈属性 | 有效加速杠杆 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Prefill** ($T=S$) | MLP 层 | $\approx B \cdot S$ | $B=4, S=2048 \implies 8192$ | **Compute-bound** | 提升 Tensor Core 算力（FP8） |
| **Prefill** ($T=S$) | Attention (MHA) | $S / 2$ | $S=2048 \implies 1024$ | **Compute-bound** | FlashAttention-3/4、稀疏注意力 |
| **Decode** ($T=1$) | MLP 层 | $\approx B$ | $B=32 \implies 32 \ll 295$ | **Memory-bound** | 增大 $B$、权重量化、投机采样（$T=\gamma+1$） |
| **Decode** ($T=1$) | Attention (MHA) | $\frac{S}{S+1} < 1$ | 恒 $< 1$（与 $B$ 无关） | **极度 Memory-bound** | **GQA / MLA / CLA / SWA**、KV 量化、投机采样 |

```text
有效算力 (TFLOP/s, 对数坐标)
  ^
  |  989 TFLOP/s +------------------------------+====================  <- H100 BF16 算力顶棚
  |              |                            / |  Prefill (S=2048):
  |              |                          /   |    MLP:  I = B*S (>> 295)
  |              |                        /     |    Attn: I = S/2 = 1024
  |              |                      /       |  [计算受限区 Compute-bound]
  |              |                    /         |
  |              |                  /  <-- 硬件拐点 I_hw = 295 (B* = 295)
  |              |                /             |
  |              |              /  MLA Decode (242)
  |              |            /                 |
  |              |          /  Decode MLP (I ≈ B, B=32~128 仍在斜坡上)
  |              |        /                     |
  |              |      /  GQA Decode (I ≈ G=8) |
  |              |    /  3.35 TB/s HBM 带宽斜坡  |
  |   < 3.35     |  /  MHA Decode Attn (I < 1)  |
  +--------------+------------------------------+-------------------> 算术强度 I (FLOP/Byte)
  0              1        8     B              295          1024+
```

---

## 3. 吞吐与延迟的解析建模：Llama 2 13B on H100 实算

既然 Decode 阶段处于访存受限，在假设**计算与访存完全重叠且忽略软件调度开销**的理想极限下，单步生成延迟完全由“从 HBM 读取全部模型权重与全批 KV Cache 所需时间”决定。

### 3.1 解析性能模型与讲义完整核算代码

```python
# lecture_10.py: TransformerPerformanceStats & compute_transformer_performance_stats
from dataclasses import dataclass

@dataclass(frozen=True)
class TransformerPerformanceStats:
    """Transformer 推理理论性能上限（假设访存受限且无软件开销）"""
    num_params: int     # 模型总参数量
    memory: int         # 单步 HBM 驻留与访存总量（参数 + KV Cache，字节）
    latency: float      # 单步生成延迟 TPOT（秒/token）
    throughput: float   # 系统总吞吐量（tokens/秒）

    def substitute(self, key, value):
        return TransformerPerformanceStats(
            self.num_params.subs(key, value).simplify(),
            self.memory.subs(key, value).simplify(),
            self.latency.subs(key, value).simplify(),
            self.throughput.subs(key, value).simplify(),
        )

def compute_transformer_performance_stats(config) -> TransformerPerformanceStats:
    # 1. 参数量 = 词表嵌入与输出头(2VD) + L层SwiGLU(3LDF) + L层Q/O与K/V投影
    num_params = 2 * V * D + D * F * 3 * L + (2 * D * N * H + 2 * D * K * H) * L
    # 2. 参数显存（BF16 每参数 2 字节；推理无需梯度与优化器状态）
    parameter_size = 2 * num_params
    # 3. 单序列 KV Cache（S tokens × K 头 × H 维 × L 层 × 2(K&V) × 2(BF16)）
    kv_cache_size_per_seq = S * (K * H) * L * 2 * 2
    # 4. 单步 Decode 必须扫描的总字节数 = 全批 KV Cache + 模型权重
    memory = B * kv_cache_size_per_seq + parameter_size
    # 5. 访存受限下的理论延迟与吞吐量
    latency = memory / memory_bandwidth
    throughput = B / latency

    return TransformerPerformanceStats(
        num_params.subs(config).simplify(),
        memory.subs(config).simplify(),
        latency.subs(config).simplify(),
        throughput.subs(config).simplify(),
    )

def llama2_13b_config(args={}):
    return {
        S: 1024, D: 5120, F: 13824, N: 40, K: 40, H: 128, L: 40, V: 32000,
        memory_bandwidth: 3.35e12,  # H100 SXM HBM3 带宽 (3.35 TB/s)
        **args
    }
```

### 3.2 Batch Size 扫描实算与吞吐量渐近天花板

将 Llama 2 13B（标准 MHA，$K = 40, S = 1024$）配置代入上述模型，在单卡 H100（80 GB HBM，$3.35\text{ TB/s}$ 带宽）上扫描 $B \in \{1, 64, 256\}$，结果如下（表中 GB 按 $10^9$ 字节计，与讲义 `h100_memory = 80e9` 保持严格一致）：

| 并发批大小 $B$ | 参数显存 | 单序列 KV ($S=1024$) | 总显存占用 | 单卡 80 GB 可行性 | 理论延迟 TPOT | 理论总吞吐量 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B = 1`** | $26.03\text{ GB}$ | $0.839\text{ GB}$ ($800\text{ MiB}$) | **$26.87\text{ GB}$** | 可容纳 | **$8.02\text{ ms/tok}$** | **$124.68\text{ tok/s}$** |
| **`B = 64`** | $26.03\text{ GB}$ | $0.839\text{ GB}$ ($800\text{ MiB}$) | **$79.72\text{ GB}$** | 临界容纳（余 $0.28\text{ GB}$） | **$23.80\text{ ms/tok}$** | **$2{,}689.48\text{ tok/s}$** |
| **`B = 256`** | $26.03\text{ GB}$ | $0.839\text{ GB}$ ($800\text{ MiB}$) | **$240.78\text{ GB}$** | **OOM（超限 $3\times$）** | $71.87\text{ ms/tok}$ | $3{,}561.77\text{ tok/s}$ |

<div class="formula-card">
<div class="box-label">补全推导 · 为何增大 Batch Size 必然遭遇吞吐边际递减与物理极限</div>

将吞吐量写为批大小 $B$ 的显式函数（记权重字节数为 $M_W$，单序列 KV 字节数为 $M_{\text{KV}}$，显存带宽为 $\text{BW}$）：

$$
\text{Throughput}(B) = \frac{B}{\text{Latency}(B)} = \frac{B \cdot \text{BW}}{M_W + B \cdot M_{\text{KV}}} = \frac{\text{BW}}{M_{\text{KV}} + M_W / B}
$$

- **小批区（$B \cdot M_{\text{KV}} \ll M_W$）**：权重读取占主导，增大 $B$ 将 $M_W$ 摊薄到 $B$ 条序列上，吞吐量近似随 $B$ **线性飙升**（$B: 1 \to 64$，吞吐跃升 $21.6\times$）；
- **大批区（$B \cdot M_{\text{KV}} \gg M_W$）**：KV Cache 反超权重成为显存主体，继续扩批不仅引爆 OOM，吞吐量还会被锁死在由**单序列 KV 体积**决定的渐近天花板上：

$$
\lim_{B \to \infty} \text{Throughput}(B) = \frac{\text{BW}}{M_{\text{KV}}} = \frac{3.35 \times 10^{12}}{0.8389 \times 10^9} \approx \mathbf{3{,}993\text{ tokens/s}}
$$

这直接解释了为何 $B$ 从 64 暴增 $4\times$ 到 256 时，吞吐量仅从 $2{,}689$ 微增至 $3{,}562\text{ tok/s}$（仅 $+32\%$），且已经无法通过单纯堆 Batch 突破 $4{,}000\text{ tok/s}$——**唯一打破天花板的路径是缩小分子分母中的 $M_{\text{KV}}$**！

</div>

### 3.3 延迟-吞吐权衡、集群并行策略与分阶段批处理

1. **帕累托权衡（Latency-Throughput Tradeoff）**：
   - 小 Batch Size 换取极低单请求延迟（适合实时交互），但牺牲系统吞吐；
   - 大 Batch Size 摊薄权重读取、推高系统吞吐（适合离线批处理），但因 $O(B)$ 的 KV 扫描导致单请求 TPOT 恶化。
2. **多卡集群扩展的两种难度层级**：
   - **简单并行（多副本数据并行）**：启动 $M$ 份独立模型副本，单请求延迟保持不变，集群总吞吐线性放大 **$M$ 倍**；
   - **困难并行（模型与 KV Cache 切分）**：当单卡装不下超大权重或长上下文大并发 KV 时，必须跨卡实施张量并行（TP）或流水线并行（PP）切分参数与 KV（参见 [Lecture 8 张量/流水线 3D 并行](../lec08-parallelism-3d/) 与 [Scaling Book: Inference](https://jax-ml.github.io/scaling-book/inference/)）。
3. **分阶段批处理原则**：由于 **TTFT 本质上是 Prefill 耗时的函数**，工程上应当在 **Prefill 阶段使用较小 Batch Size** 以压低首字等待，而在 **Decode 阶段使用较大 Batch Size** 以拉升整体吞吐。

---

## 4. 有损加速路线（Lossy）：架构压缩、量化与剪枝蒸馏

有损加速的核心目标非常直接：**在不明显损害模型精度的前提下，削减推理阶段的显存体积（权重 + KV Cache）与计算量**。

### 4.1 架构级缩减 KV Cache

既然单序列 KV 体积 $M_{\text{KV}}$ 同时决定了显存并发上限与吞吐渐近天花板，最治本的手段是从注意力架构本身压缩每个 token 的 KV 存储维度或历史长度。

| 架构方案 | 单 token 每层 KV 维度 | KV 压缩比（vs MHA） | 核心数学 / 硬件机制 | 精度与工程权衡 |
| :--- | :---: | :---: | :--- | :--- |
| **MHA（标准多头）** | $2 \cdot N \cdot H$ | $1\times$ | 每 Query 头独占 K/V | 表达力强，长上下文大并发极易 OOM |
| **MQA（多查询）** | $2 \cdot 1 \cdot H$ | $N\times$ | 全部 $N$ 个头共享 1 组 K/V | 极限压缩 KV，但模型质量易退化 |
| **GQA（分组查询）** | $2 \cdot K \cdot H$ | $N/K\times$ | $G = N/K$ 个 Query 头共享 1 组 K/V | 工业界默认平衡点（如 Llama 3 取 $G=8$） |
| **MLA（多头潜在）** | $d_c + d_R$（DeepSeek-V2 为 $512+64$） | $20\times \sim 57\times$ | 低秩联合压缩 + **矩阵吸收** | 精度甚至反超 MHA，需解耦 RoPE 维度 |
| **CLA（跨层共享）** | 相邻 $m$ 层共享 1 份 KV | 额外 $m\times$ | 跨层复用 Key/Value 激活 | 进一步外推精度-KV 体积 Pareto 前沿 |
| **SWA（滑动窗口）** | 仅存最近 $W$ 步（与 $S$ 无关） | $S/W\times$ | 固定长度循环缓冲区截断历史 KV | 显存严格 $O(W)$，需与全局层交替混合防遗忘 |
| **DeepSeek-V4 稀疏** | 多粒度分块压缩 + Top-$k$ 选块 | 适配 **1M 上下文** | CSA + DSA + HCA 三级稀疏/压缩 | 兼顾百万级上下文显存与远距精准检索 |
| **SSM / 线性注意力** | 固定尺寸递推隐状态（Mamba-2 / GDN） | $O(1)$（与 $S$ 无关） | 递推状态矩阵替代全历史 KV | 常数显存与线性复杂度，精准回忆常配混合层 |

#### 1. 分组查询注意力（Grouped-Query Attention, GQA）

出自 [Ainslie et al., 2023](https://arxiv.org/pdf/2305.13245.pdf)：保留 $N$ 个 Query 头，仅设置 $K$ 组 Key/Value 头，每组 $N/K$ 个 Query 头共享同一对 K/V（$K=N$ 退化为 MHA，$K=1$ 退化为 MQA）。GQA 将 KV Cache 直接压缩 $N/K$ 倍，在访存受限的 Decode 阶段直接转化为延迟下降与并发上限跃升：

![GQA 相比 MHA 与 MQA 的推理时间对比](/assets/images/gqa-speed.png)

将 `llama2_13b_config` 的 KV 头数从 `K=40`（MHA）改为 `K=8`（1:5 分组 GQA），实算性能对比如下：

| 配置对比（$S=1024$, H100 80GB） | 参数量 / 权重显存 | 单序列 KV | 总显存占用 | 理论延迟 TPOT | 理论总吞吐量 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`k40_b64`（MHA, $B=64$）** | $13.02\text{ B}$ / $26.03\text{ GB}$ | $0.839\text{ GB}$ | $79.72\text{ GB}$ | $23.80\text{ ms}$ | $2{,}689.48\text{ tok/s}$ |
| **`k8_b64`（GQA 1:5, $B=64$）** | $11.34\text{ B}$ / $22.68\text{ GB}$ | **$0.168\text{ GB}$** | **$33.41\text{ GB}$** | **$9.97\text{ ms}$** | **$6{,}416.69\text{ tok/s}$** |
| **`k8_b256`（GQA 1:5, $B=256$）** | $11.34\text{ B}$ / $22.68\text{ GB}$ | **$0.168\text{ GB}$** | **$65.63\text{ GB}$**（单卡可容纳！） | $19.59\text{ ms}$ | **$13{,}068.16\text{ tok/s}$** |

切换为 `K=8` 后，同样在 $B=64$ 下总显存骤降 $58\%$、延迟削减超过一半、吞吐翻升 $2.39\times$；更重要的是原本严重 OOM 的 $B=256$ 如今仅占 $65.63\text{ GB}$ 即可装入单卡 H100，吞吐一举飙升至 **$13{,}068\text{ tokens/s}$**（对比原始 MHA $B=64$ 提升近 $5\times$）。消融实验同时表明，合理分组的 GQA 在下游任务上几乎不损失精度：

![GQA 与 MQA/MHA 在下游任务精度上的消融对比](/assets/images/gqa-accuracy.png)

#### 2. 多头潜在注意力（Multi-head Latent Attention, MLA）

出自 [DeepSeek-V2（2024）](https://arxiv.org/abs/2405.04434)：常规注意力在 KV Cache 中直接缓存高维 $K = W_K h$、$V = W_V h$（各自维度为 $N \cdot H$）；MLA 则将隐藏状态联合投影至一个极低维的**潜在压缩向量（Latent Vector）** $c = W_c h \in \mathbb{R}^{C}$，仅缓存 $c$，需要计算时再通过上投影 $K = W_{UK} c$、$V = W_{UV} c$ 映射回各注意力头：

![DeepSeek-V2 提出的 MLA 低秩键值联合压缩机制示意图](/assets/images/mla-schema.png)

- **极致压缩规模**：DeepSeek-V2 将原本单侧 $N \cdot H = 16{,}384$（K+V 合计 $32{,}768$ 维）压缩至仅 $C = 512$ 维；
- **解耦 RoPE 细节**：旋转位置编码（RoPE）与位置索引绑定、无法跨位置吸收进静态权重矩阵，因此 MLA 额外划出 **64 维**专门携带位置信息的解耦 Key，单 token 每层实际仅缓存 **$512 + 64 = 576$ 维**（相比 MHA 的 $32{,}768$ 维压缩约 **$56.9\times$**）。

{% details 深度推导：MLA 如何借助“矩阵吸收（Weight Absorption）”在 Decode 阶段避免还原高维 K/V？ %}
直觉疑问：若 Decode 时仍要把缓存的 $c_j \in \mathbb{R}^{512}$ 乘上 $W_{UK}, W_{UV}$ 还原回 $16{,}384$ 维的 $K_j, V_j$，显存读写与中间张量岂不是功亏一篑？

**核心解法是利用矩阵乘法结合律**（以第 $i$ 个注意力头的非 RoPE 部分为例，$q_t^{(i)} = W_Q^{(i)} h_t$，$k_j^{(i)} = W_{UK}^{(i)} c_j$，$v_j^{(i)} = W_{UV}^{(i)} c_j$）：

1. **将 $W_{UK}^{(i)}$ 吸收进查询投影 $W_Q^{(i)}$**：

$$
(q_t^{(i)})^\top k_j^{(i)} = (W_Q^{(i)} h_t)^\top (W_{UK}^{(i)} c_j) = h_t^\top \Big(\underbrace{(W_Q^{(i)})^\top W_{UK}^{(i)}}_{\text{离线预计算吸收矩阵}}\Big) c_j = \big(\tilde{q}_t^{(i)}\big)^\top c_j
$$

Decode 时仅需对当前步的单个 $h_t$ 计算一次吸收后查询 $\tilde{q}_t^{(i)} \in \mathbb{R}^{512}$，即可直接与 HBM 中缓存的 $c_j \in \mathbb{R}^{512}$ 做点积，**全程无需还原 $k_j^{(i)}$**。

2. **将 $W_{UV}^{(i)}$ 吸收进输出投影 $W_O^{(i)}$**：

$$
o_t = \sum_{i=1}^{N} W_O^{(i)} \left(\sum_{j=1}^{S} \alpha_{t,j}^{(i)} W_{UV}^{(i)} c_j\right) = \sum_{i=1}^{N} \underbrace{\big(W_O^{(i)} W_{UV}^{(i)}\big)}_{\tilde{W}_O^{(i)}} \left(\sum_{j=1}^{S} \alpha_{t,j}^{(i)} c_j\right)
$$

先对低秩向量 $c_j$ 按注意力权重 $\alpha_{t,j}^{(i)}$ 加权求和得到 512 维向量，最后仅乘一次预合并的吸收输出矩阵 $\tilde{W}_O^{(i)}$，**全程同样无需还原 $v_j^{(i)}$**。

3. **为何 64 维 RoPE 必须解耦？** 若直接对压缩后的 $k_j$ 施加旋转矩阵 $R_{\Theta, j}$，则内积变为 $(W_Q h_t)^\top R_{\Theta, j - t} W_{UK} c_j$。由于 $R_{\Theta, j-t}$ 夹在 $W_Q$ 与 $W_{UK}$ 之间且随历史位置 $j$ 变化，无法离线合并成静态矩阵。拆出 64 维独立的解耦 RoPE Key（仅占总缓存的 $64/576 \approx 11\%$），即可完美兼顾相对位置编码与矩阵吸收。
{% enddetails %}

在精度对比上，DeepSeek-V2 论文展示了两层关键证据：首先（Table 8），标准 MHA 精度确实优于 GQA（尽管访存代价更高）；其次（Table 9），MLA 在显存成本大幅低于 MHA 的同时，下游任务精度甚至略微反超完整 MHA：

![MHA 与 GQA 精度对比（DeepSeek-V2 论文 Table 8）：MHA 精度高于 GQA](/assets/images/mla-accuracy.png)

![MLA 与 MHA 精度对比（DeepSeek-V2 论文 Table 9）：MLA 成本大降且精度略优](/assets/images/mla-accuracy2.png)

#### 3. 跨层注意力（Cross-Layer Attention, CLA）

出自 [Brandon et al., 2024](https://arxiv.org/abs/2405.12981)：正如 GQA 在同一层内跨越多个头共享 KV，**CLA 进一步跨越相邻网络层（Layers）共享 KV Cache**（例如第 $l+1$ 层直接复用第 $l$ 层计算的 K/V），实证表明 CLA 能够进一步向外推进“验证损失 vs KV Cache 体积”的 Pareto 前沿：

![CLA 跨层共享 KV Cache 架构示意图](/assets/images/cla-diagram.png)

![CLA 在验证损失与 KV Cache 体积上的 Pareto 前沿改进结果](/assets/images/cla-results.png)

#### 4. 局部滑动窗口注意力（SWA）与 DeepSeek-V4 百万上下文注意力

- **局部滑动窗口（Local / Sliding Window Attention）**（[Sparse Transformer, 2019](https://arxiv.org/pdf/1904.10509.pdf)、[Longformer, 2020](https://arxiv.org/pdf/2004.05150.pdf)、[Mistral 7B, 2023](https://arxiv.org/pdf/2310.06825.pdf)）：每个 token 仅关注最近 $W$ 个局部上下文，跨 $L$ 层堆叠后顶层有效感受野仍以 $O(L \cdot W)$ 线性扩展，而单层 KV Cache 只需维护长度为 $W$ 的固定环形缓冲——**KV Cache 显存占用与总序列长度 $S$ 彻底脱钩**。由于纯局部注意力会削弱远距精确检索，现代模型标准做法是**将局部注意力层与全局注意力层交替混排（Hybrid Layers）**。

![Longformer 局部滑动窗口注意力与全局注意力组合模式](/assets/images/longformer-attention.png)

- **DeepSeek-V4 百万上下文注意力**（[DeepSeek-V4 技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf)）：为高效支撑 **1M tokens** 上下文，组合三级稀疏与压缩机制：
  - **CSA（Compressed Sparse Attention）**：将每 $m$ 个连续 token 压缩为 1 个表征；
  - **DSA（DeepSeek Sparse Attention）**：动态筛选相关性最高的前 $k$（top-$k$）个块执行精细注意力；
  - **HCA（Heavily Compressed Attention）**：对更远期的历史上下文施加更高倍率的重度压缩。

![DeepSeek-V4 面向百万 token 上下文的稀疏与压缩注意力架构](/assets/images/deepseek-v4-attention.png)

- **非注意力与亚二次复杂度前沿方向**：除压缩 Transformer 自身 KV Cache 外，另一条高潜力路线是转向**线性注意力 / 状态空间模型（SSMs）**（如 **Mamba-2**、**GatedDeltaNet**，推理隐状态严格 $O(1)$，详见 [Lecture 4](../lec04-attention-moe/)）以及**扩散语言模型（Diffusion Models）**。

---

### 4.2 数值量化（Quantization）

由于 Decode 阶段受限于 HBM 带宽，降低权重或激活值的存储位宽会直接减少每步搬运字节数，从而同步改善延迟与吞吐。

**仿射量化（Affine Quantization）与反量化基础机制**：

```python
# lecture_10.py: quantization()
x = 5.2342
scale = 0.1
zero_point = 4

x_quant = round(x / scale) + zero_point   # 量化: round(52.342) + 4 = 56
x_approx = (x_quant - zero_point) * scale # 反量化: (56 - 4) * 0.1 = 5.2
```

在均匀仿射网格上，量化舍入误差严格受步长 `scale` 约束：$|\hat{x} - x| \le \frac{\text{scale}}{2}$。为了覆盖全张量最大幅值，传统逐张量量化必须取 $\text{scale} = \frac{\max|x|}{q_{\max}}$——这意味着只要张量中出现少数极端离群值，就会把整个网格步长拉大，导致其余 99% 常规数值精度雪崩。

**主流数值格式工程对比**（参考 [Baseten FP8 指南](https://www.baseten.co/blog/fp8-efficient-model-inference-with-8-bit-floating-point-numbers/) 与 [量化综述](https://apxml.com/posts/llm-quantization-techniques-explained)）：

| 数据格式 | 字节数 | 典型表示范围 | 核心特性与工程定位 |
| :--- | :---: | :---: | :--- |
| **FP32** | 4 B | $\pm 3.4 \times 10^{38}$ | 训练期存储主权重（Master weights）与 AdamW 优化器状态所必需 |
| **BF16** | 2 B | $\pm 3.4 \times 10^{38}$ | 当前 LLM 推理与混合精度计算的默认基准格式 |
| **FP8（E4M3）** | 1 B | $[-240, 240]$ | H100/B200 Tensor Core 原生支持；指数分布契合权重钟形分布，谨慎调优下甚至可用于训练（[FP8-LM](https://arxiv.org/pdf/2310.18313)） |
| **INT8** | 1 B | $[-128, 127]$ | 整数硬件电路比 FP8 更廉价，但缺乏指数位、对离群激活敏感，主要用于推理（[SmoothQuant / INT8 推理](https://arxiv.org/pdf/2303.17951)） |
| **INT4** | 0.5 B | $[-8, 7]$ | 相对 BF16 实现 $4\times$ 访存压缩，但直接均匀量化精度退化明显，依赖分组缩放或 AWQ/GPTQ |

#### QAT、PTQ（GPTQ）与激活感知权重量化（AWQ）

1. **量化感知训练（QAT）**：在训练前向中插入“伪量化-反量化（Fake Quantize-Dequantize）”节点，让权重通过反向传播主动适应量化噪声。优点是精度最高；缺点是需要昂贵的大规模重训。
2. **训练后量化（PTQ）**：训练结束后仅用少量校准样本统计各层/各通道的 `scale` 与 `zero_point`，成本极低。经典代表 **GPTQ**（[Frantar et al., 2022](https://arxiv.org/abs/2210.17323)）利用二阶海森矩阵信息 $H = 2 X X^\top$，在逐列量化权重 $w_q$ 时同步更新剩余未量化权重以最小化逐层输出重建误差 $\|XW - X\hat{W}\|_2^2$：

$$
\delta_F = -\frac{w_q - \text{quant}(w_q)}{[H^{-1}]_{qq}} \cdot (H^{-1})_{:, q}
$$

3. **激活感知权重量化（AWQ）**（[Lin et al., 2023](https://arxiv.org/abs/2306.00978)）：针对大模型隐藏层中**系统性离群激活通道**（幅值比常规通道大 $10\times\text{–}100\times$）的痛点，提出比 `LLM.int8()` 运行期混合精度分解更硬件友好的等价变换方案：

![AWQ 架构原理：依据激活幅值保护 0.1%–1% 显著权重通道](/assets/images/awq-schema.png)

- **核心发现**：根据激活通道幅值而非权重本身大小，仅 **0.1%–1% 的显著权重（Salient weights）** 决定了绝大部分输出精度。
- **数学等价缩放（无混合精度分支开销）**：对显著通道 $j$ 乘以缩放因子 $s_j > 1$，同时对输入激活对应通道除以 $s_j$：

$$
Y = X W = \big(X \cdot \text{diag}(s)^{-1}\big)\big(\text{diag}(s) \cdot W\big)
$$

<div class="formula-card">
<div class="box-label">补全推导 · 为何通道放大 $s > 1$ 能直接降低显著权重的相对量化误差</div>

记组内量化步长为 $\Delta(W)$，四舍五入函数为 $R(\cdot)$，单通道原始量化误差为 $\text{Err}(w) = \Delta \cdot R(w/\Delta) - w$（期望幅值约 $\Delta / 4$）。当仅对极少数（0.1%–1%）显著通道乘以 $s > 1$ 后，组内最大幅值几乎不变（$\Delta' \approx \Delta$），但反量化并乘回激活 $x/s$ 后的实际输出误差变为：

$$
\text{Err}_{\text{scaled}}(w, x) = \frac{x}{s} \cdot \Big(\Delta' \cdot R\!\left(\frac{s w}{\Delta'}\right) - s w\Big) = x \cdot \frac{\Delta'}{s} \cdot \left(R\!\left(\frac{sw}{\Delta'}\right) - \frac{sw}{\Delta'}\right)
$$

可见等效输出误差被直接缩小为原来的 **$\frac{\Delta'}{\Delta \cdot s} \approx \frac{1}{s}$**！AWQ 借此在保持统一纯低比特 INT 内核的前提下，将权重从 FP16 压至 **INT3**，实现 **$4\times$ 显存降低** 与 **$3.2\times$ 实测推理加速**。

</div>

---

### 4.3 模型剪枝、知识蒸馏与两类模型瘦身配方

除了压缩 KV 维度和数值位宽，还可以直接切除昂贵大模型中的冗余结构再修复精度。以 NVIDIA 提出的 **Minitron 剪枝-蒸馏方案**（[Muralidharan et al., 2024](https://arxiv.org/abs/2407.14679)）为例：

![NVIDIA 剪枝与知识蒸馏迭代恢复闭环（Minitron 流程）](/assets/images/pruning-kd-loop.png)

1. **结构重要性评估**：仅用包含 **1024 条样本** 的小型校准集，前向评估每个 `{层（layer）、注意力头（head）、隐藏维度（hidden dimension）}` 的重要性得分；
2. **结构化剪枝**：直接移除重要性最低的整层、整头或隐藏通道，得到硬件友好的规整小模型；
3. **短程蒸馏修复（Distillation repair）**：以原始大模型作为教师模型，对剪枝后的紧凑模型执行知识蒸馏恢复能力。

![剪枝结合知识蒸馏在精度-速度曲线上超越从零训练小模型](/assets/images/pruning-kd.png)

综合本节全部有损优化技术，讲义提炼出工业界构建“更快推理模型”的**两条标准配方**：

| 工程配方 | 标准执行步骤 | 典型适用场景 |
| :--- | :--- | :--- |
| **从零训练配方（From-scratch recipe）** | 1. 定义推理更快的模型架构（如 GQA/MLA、过训练小模型）<br>2. 从随机初始化出发完整从零训练 | 具备充足预训练算力，追求长期最优推理成本曲线 |
| **迁移 + 蒸馏配方（Distillation recipe）** | 1. 定义推理更快的紧凑架构<br>2. 复用已有大模型的权重初始化新模型（即使架构不同，如 MHA $\to$ GQA 均值合并或剪枝子网）<br>3. 通过知识蒸馏修复新模型精度 | 已有强大旗舰母模型，以极低重训成本衍生全尺寸推理家族 |

### 交互实验：推理感知的过训练权衡（从零训练更快的小模型）

由于“训练是一次性成本、推理会重复亿万次”，现代模型在“从零训练配方”中普遍打破 Chinchilla 的 $D = 20N$ 训练最优配比，主动采用更高的 $D/N$ 过训练更小的模型以换取永久的 Decode 加速（详见 [Lecture 11](../lec11-scaling-laws-mup/)）：

<div class="interactive-widget" data-widget="cs336-chinchilla"></div>

<div class="intuition-box">
<div class="box-label">动手实验：用训练期微幅 Loss 增量换取数倍永久推理加速</div>

固定训练算力预算在 `10^23 FLOPs`，将 `D/N` 倍率从 `20×`（Chinchilla 最优：$N^* = 28.87\text{ B}$）拖动到 `200×`（面向推理过训练：$N = 9.13\text{ B}$）：预测验证集 Loss 仅轻微上升约 `+0.045`，但模型体积与单步 Decode 权重访存量直接缩小 **$3.16\times$**，带来同等倍率的永久推理提速。

</div>

---

## 5. 无损加速路线（Lossless）：投机采样与草稿模型演进

有损技术总在精度与速度间做妥协；**投机采样（Speculative Sampling / Speculative Decoding）**（[Leviathan et al., 2022](https://arxiv.org/abs/2211.17192)；[Chen et al., 2023](https://arxiv.org/abs/2302.01318)；参见 [Google Research 回顾](https://research.google/blog/looking-back-at-speculative-decoding/) 与 [官方演示视频](https://storage.googleapis.com/gweb-research2023-media/media/SpeculativeDecoding-1-Illustration.mp4)）则实现了**数学严格 100% 无损**的解码加速。

### 5.1 核心机制：验证（Checking）远快于生成（Generation）

回顾第 2 节的算术强度背离：
- **批量验证（类 Prefill）**：给定 $\gamma$ 个候选 token，将其与前缀末尾 token 拼接成长度为 $T = \gamma + 1$ 的片段送入目标大模型 $q$，仅需**读取一次目标权重**即可并行产出全部 $\gamma + 1$ 个位置的精确概率分布 $q_1, \dots, q_{\gamma+1}$，将目标模型 MLP 算术强度从 $B$ 瞬间拉升至 **$B(\gamma + 1)$**；
- **逐词生成（Decode）**：目标模型每生成 1 个 token 都要全量扫描一次权重。

因此，先用一个极轻量的**草稿模型（Draft model）$p$** 串行快写 $\gamma$ 个候选 token（例如 $\gamma = 4$），再交由目标大模型 $q$ 一次性并行批改，在访存受限区间内几乎是“免费搭便车”。

![投机采样算法流程图：草稿模型提议、目标模型并行评估与修正拒绝采样](/assets/images/speculative-sampling-algorithm.png)

### 5.2 修正拒绝采样与无损性的双重严格证明

经典拒绝采样在被拒绝时会不断重试循环，无法直接用于单次并行验证。投机采样引入了**修正拒绝采样（Modified Rejection Sampling）**——每次验证保证**至少推进 1 个有效 token、至多推进 $\gamma + 1$ 个 token**：

1. 草稿模型提议候选词 $x \sim p(x)$；
2. 以接受概率 $r(x) = \min\!\left(1, \frac{q(x)}{p(x)}\right)$ 接受 $x$；
3. 若被拒绝，立刻从归一化残差分布 $p_{\text{res}}(x) = \frac{\max(0, q(x) - p(x))}{Z}$ 采样一个替换词 $x'$ 并终止本轮后续草稿（其中 $Z = \sum_{y \in \mathcal{V}} \max(0, q(y) - p(y))$）。若 $\gamma$ 个草稿全部被接受，则顺带从目标模型多算出的第 $\gamma+1$ 个分布 $q_{\gamma+1}$ 中直接额外采出 1 个附赠 token。

<div class="formula-card">
<div class="box-label">证明一（讲义直观示例）· 二元词表 $\mathcal{V} = \{A, B\}$ 下的精确分布守恒</div>

设目标分布为 $[q(A), q(B)]$，草稿分布为 $[p(A), p(B)]$。不失一般性假设草稿高估 $A$，即 $p(A) > q(A)$，从而必然低估 $B$，即 $p(B) < q(B)$。此时残差向量 $\max(0, q - p) = [0, q(B) - p(B)]$，归一化后得残差分布 $p_{\text{res}} = [0, 1]$。核算最终输出概率：

- **输出 $A$ 的总概率**（仅在草稿采出 $A$ 且被接受时命中，残差分布绝不产生 $A$）：

$$
P(\text{output} = A) = p(A) \cdot \frac{q(A)}{p(A)} + p(B) \cdot 1 \cdot 0 = \mathbf{q(A)}
$$

- **输出 $B$ 的总概率**（草稿采出 $B$ 必被接受；或草稿采出 $A$ 被拒后由残差分布以概率 1 纠偏为 $B$）：

$$
P(\text{output} = B) = p(B) \cdot 1 + p(A) \cdot \left(1 - \frac{q(A)}{p(A)}\right) \cdot 1 = p(B) + p(A) - q(A) = 1 - q(A) = \mathbf{q(B)}
$$

</div>

<div class="formula-card">
<div class="box-label">证明二（严格通用证明）· 任意离散词表 $|\mathcal{V}| \ge 2$ 下的精确分布守恒</div>

**第一步：证明总拒绝概率严格等于残差归一化常数 $Z$**。对全词表求和：

$$
\begin{aligned}
P(\text{reject}) &= \sum_{y \in \mathcal{V}} p(y)\left(1 - \min\!\left(1, \frac{q(y)}{p(y)}\right)\right) \\
&= \sum_{y \in \mathcal{V}} \big(p(y) - \min(p(y), q(y))\big) = \sum_{y \in \mathcal{V}} \max(0, p(y) - q(y))
\end{aligned}
$$

由于 $\sum_{y \in \mathcal{V}} (q(y) - p(y)) = 1 - 1 = 0$，正差值总和必等于负差值总和：

$$
P(\text{reject}) = \sum_{y \in \mathcal{V}} \max(0, p(y) - q(y)) = \sum_{y \in \mathcal{V}} \max(0, q(y) - p(y)) = Z
$$

**第二步：核算任意词 $x \in \mathcal{V}$ 的最终边际输出概率**（“直接接受”与“发生拒绝后残差重采样命中 $x$”互斥）：

$$
\begin{aligned}
P(\text{output} = x) &= P(\text{draft}=x \land \text{accept}) + P(\text{reject}) \cdot p_{\text{res}}(x) \\
&= p(x)\min\!\left(1, \frac{q(x)}{p(x)}\right) + Z \cdot \frac{\max(0, q(x) - p(x))}{Z} \\
&= \min(p(x), q(x)) + \max(0, q(x) - p(x)) = \mathbf{q(x)}
\end{aligned}
$$

最后一步按 $q(x) \ge p(x)$（得 $p(x) + q(x) - p(x) = q(x)$）与 $q(x) < p(x)$（得 $q(x) + 0 = q(x)$）两种情形恒成立。证毕！

</div>

### 5.3 验证流水线与期望加速比完整推导

```text
[Draft ]  草稿模型 p 串行草拟 γ=4 个 Token:   x1 -> x2 -> x3 -> x4     (耗时: γ * c * T_target)
                                               |     |     |     |
                                               v     v     v     v
[Verify]  目标模型 q 单次并行前向 (T = γ+1):  [前缀末尾, x1,  x2,  x3,  x4] -> 并行输出 q1, q2, q3, q4, q5
                                               |     |     |
                                               v     v     v
[Check ]  顺序检验拒绝采样:                   Accept Accept Reject! (设 x3 被拒)
                                                           |
                                                           v
                                               从 norm(max(0, q3 - p3)) 采出 x3'，丢弃 x4 与对应 KV
                                               本轮共无损推进 3 个 Token: [x1, x2, x3']
```

<div class="formula-card">
<div class="box-label">补全推导 · 投机解码每轮期望推进 Token 数与理论加速比</div>

设草稿模型单步耗时为目标模型单步耗时的 $c$ 倍（$c \ll 1$，通常 $0.05\text{–}0.15$），各步草稿在独立同分布近似下的平均接受率为 $\alpha \in (0, 1)$，草稿步数为 $\gamma$。设本轮最终输出的 token 总数为随机变量 $M \in \{1, 2, \dots, \gamma + 1\}$：
- 对 $m \in \{1, \dots, \gamma\}$，$M = m$ 意味着前 $m-1$ 步均被接受且第 $m$ 步被拒绝（由残差分布补出第 $m$ 个 token），概率为 $\alpha^{m-1}(1 - \alpha)$；
- $M = \gamma + 1$ 意味着全部 $\gamma$ 步均被接受并额外附赠第 $\gamma+1$ 个 token，概率为 $\alpha^\gamma$。

利用尾部概率求和公式 $\mathbb{E}[M] = \sum_{k=0}^{\gamma} P(M > k)$（其中 $P(M > k) = \alpha^k$，即至少接受了前 $k$ 个草稿）：

$$
\mathbb{E}[M] = \sum_{k=0}^{\gamma} \alpha^k = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}
$$

一轮“$\gamma$ 步草拟 + 1 步目标并行验证”的总耗时为 $(\gamma c + 1) \cdot T_{\text{target}}$，因此相对标准目标模型自回归解码的理论加速比为：

$$
\text{Speedup}(\gamma) = \frac{\mathbb{E}[M] \cdot T_{\text{target}}}{(\gamma c + 1) \cdot T_{\text{target}}} = \mathbf{\frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)}}
$$

</div>

实测结果表明，投机采样在翻译、摘要、代码补全等任务上可稳定取得 $2\times\text{–}3\times$ 无损加速；但同时也会随着批大小 $B$ 增大导致验证阶段进入计算受限，加速比逐步收敛：

![投机采样在多类任务上的无损加速实测结果](/assets/images/speculative-sampling-results.png)

![投机采样的接受率与批处理加速统计曲线](/assets/images/speculative-sampling-stats.png)

### 5.4 工程配对与草稿架构演进：Medusa 与 EAGLE

在生产落地中，提高加速比的关键在于**拉高接受率 $\alpha$** 且 **压低草稿开销 $c$**：
- **标准双模型配对**：例如 `70B 目标 + 8B 草稿`、`8B 目标 + 1B 草稿`；通常对草稿模型施加针对目标模型的知识蒸馏，使其输出分布紧贴目标模型。
- **单模型内生草拟演进**：
  - **Medusa**（[Cai et al., 2024](https://arxiv.org/abs/2401.10774)）：在目标模型顶层直接挂载多个轻量解码头，单步并行预测未来多个位置的候选词，配合树状注意力掩码（Tree Attention）一次验证多条候选路径；
  - **EAGLE**（[Li et al., 2024](https://arxiv.org/pdf/2401.15077)）：不再仅从离散 token 空间草拟，而是让极轻量的单层自回归草稿头直接复用目标模型的**高层连续特征表征**（Hidden states）来预测下一特征与 token，再通过树状验证同步检验整棵候选树，大幅推高 $\alpha$ 并压低 $c$。

![Medusa 多头并行草拟与 EAGLE 特征级草拟及树状验证对比](/assets/images/medusa-eagle.png)

---

## 6. 动态在线服务系统：Continuous Batching、PagedAttention 与 PD 分离

即便单步算子与模型架构已充分优化，在线推理流量仍面临三大在静态训练中不存在的系统难题：
1. **请求异步到达**：请求随时间随机抵达，让先到的请求空等凑满固定 Batch 会严重恶化延迟；
2. **序列共享公共前缀**：例如统一的系统提示词（System prompts），或对同一提示词并行生成多条样本（代码合成、Best-of-N、GRPO 组采样）；
3. **序列长度高度动态**：各请求的 Prompt 长度与生成长度参差不齐，静态补齐（Padding）会白白消耗显存与算力。

### 6.1 Continuous Batching（Orca）：迭代级调度与选择性批处理

出自 OSDI 2022 经典论文 **Orca**（[论文 PDF](https://www.usenix.org/system/files/osdi22-yu.pdf)、[演讲视频](https://www.youtube.com/watch?v=Ob9PPLxETYU)）：

- **静态批处理的痛点**：训练数据是规整的 $B \times S$ 稠密矩形；推理中各请求遇到 `EOS` 的步数悬殊，构成锯齿状的**不规则数组（Ragged array）**，先结束的请求必须空等整批最长序列结束才能释放槽位。
- **核心设计一：迭代级调度（Iteration-level Scheduling）**：将调度周期从“整批请求完成”细化到**每一个 Decode 迭代步**。每推进 1 个 token，刚触发 `EOS` 的请求立刻退出并返回结果，等待队列中的新请求在下一步即可插槽进入，彻底消灭尾部空转气泡。
- **核心设计二：选择性批处理（Selective Batching）**：批次内各序列长度不同（例如三条活跃序列隐藏状态形状分别为 `[3, H]`、`[9, H]`、`[5, H]`）如何做批矩阵乘？
  - **非注意力层（Linear / MLP / LayerNorm）**：这些算子在 token 维完全独立，直接将所有活跃 token 沿序列维**无 Padding 首尾拼接**（Pack）为稠密二维张量 `[3 + 9 + 5, H]`，完整恢复高吞吐 GEMM；
  - **注意力层（Attention）**：各序列拥有独立的上下文长度与历史 KV，逐序列（或通过变长融合核函数）按各自真实长度独立计算注意力。

### 6.2 PagedAttention 与 vLLM 内存虚拟化

出自 **vLLM** 论文（[Kwon et al., 2023](https://arxiv.org/pdf/2309.06180.pdf)），直接将操作系统中成熟的**虚拟内存分页**（Virtual Memory Paging）思想引入 GPU HBM 的 KV Cache 管理。

#### 传统连续预分配的显存碎片黑洞

在 PagedAttention 之前，推理系统无法预知一条请求最终会生成多少 token，只能在请求抵达时按 `max_seq_len` 在 HBM 中一次性划拨一块连续显存，导致三类严重浪费（有效显存利用率常不足 40%）：
- **内部碎片（Internal fragmentation）**：请求提前输出 `EOS`，已划拨但未写入的尾部空间全程闲置；
- **外部碎片（External fragmentation）**：不同长度的连续区段频繁分配释放后，空闲 HBM 割裂成零散缝隙，无法满足新请求的连续大块申请；
- **预留浪费（Reservation waste）**：即便请求最终确实写满 `max_seq_len`，在生成早期提前锁死的未来槽位也阻止了其他并发请求复用。

![传统连续内存预分配导致的内部碎片、外部碎片与预留浪费](/assets/images/paged-attention-fragmentation.png)

#### 块表映射、前缀共享与写时复制（Copy-on-Write）

PagedAttention 将每条序列逻辑连续的 KV Cache 切分为固定大小的**物理页块**（KV Blocks，如每块 `block_size = 16` 个 token），允许各块离散存放在 HBM 任意空闲地址，通过每个请求专属的**块表**（Block Table）记录 `逻辑块号 → 物理块号` 映射：

![PagedAttention 将逻辑连续的 KV Cache 切分为物理非连续的固定大小块](/assets/images/paged-attention-blocks.png)

- **消灭碎片**：外部碎片归零；内部碎片被严格压缩至每条序列的最后半个物理块以内（总显存浪费 **$< 4\%$**）。
- **跨请求共享前缀**：多个共享相同系统提示词的请求只需在各自块表中指向同一批只读物理块，并维护引用计数（Reference Count），实现零拷贝显存复用：

![两个并发请求通过块表共享前缀 KV 物理块示意](/assets/images/paged-attention-logical.png)

- **块级写时复制（Copy-on-Write, CoW）**：在面向代码合成的**并行采样（Parallel sampling）**、Beam Search 或 RL 组采样（GRPO）中，同一提示词衍生的多条轨迹在前缀阶段共享同一物理块；仅当某分支在最后一个公共块追加差异化新 token 时，系统才按块触发写时复制，分配新物理块并递减原块引用计数：

![多样化的 KV Cache 跨序列共享模式：系统提示词与多路采样分支](/assets/images/paged-attention-sharing.png)

![并行采样（Parallel Sampling）中的前缀共享与块级写时复制机制](/assets/images/paged-attention-parallel.png)

#### vLLM 配套底层系统优化

除了内存虚拟化本身，生产级引擎还需叠加三项底层 CUDA 优化以消除非计算开销：
1. **定制融合内核（Fused Block-Read + Attention Kernel）**：将通过块表间接寻址读取非连续物理块（Gather）与注意力乘加直接融合，消除中间张量往返 HBM；
2. **集成前沿注意力算子**：Prefill 对接 FlashAttention，长上下文 Decode 对接沿序列维切分并行归约的 **FlashDecoding**；
3. **CUDA Graphs**：在 Decode 阶段每步计算极轻、Python/CPU 逐层发射核函数的开销极易超过 GPU 实际算力耗时，通过预先录制并固化整张计算图（CUDA Graph），一次发射完成整步前向，大幅削减 CPU Launch 气泡。

### 6.3 延伸架构：Prefill-Decode 物理分离（PD Disaggregation）

即使引入了 Continuous Batching 与 PagedAttention，在**同一批 GPU 上混部 Prefill 与 Decode** 仍存在深层资源冲突：
- **延迟毛刺（TPOT Spike）**：重度计算受限的长 Prompt Prefill 一旦插入活跃 Decode 批次，会瞬间抢占全部 Tensor Core，迫使正在流式输出的其他请求承受数百毫秒的卡顿（Chunked Prefill 通过切分长 Prompt 可缓解但无法根除干扰）；
- **并行度与硬件偏好冲突**：Prefill 追求高算力密度与较小 Batch 以压低 TTFT；Decode 追求超大显存带宽与高 Batch 并发以摊薄权重读取——两者甚至对应不同的最优张量并行度（TP）与芯片选型。

![Prefill 与 Decode 阶段分离架构示意图](/assets/images/prefill-decode.png)

现代超大规模推理架构（**DistServe / Splitwise / Mooncake**）采用 **PD 物理分离拓扑**：

```text
用户请求 ---> [ 全局路由调度器 ]
                  |
                  +---> [ Prefill 集群 ] (计算密集型节点 / 小 Batch / 极致压低 TTFT)
                              |
                              |  1. 并行计算 Prompt 首字与初始 KV Cache
                              |  2. 经由 NVLink / InfiniBand RDMA 异步传输 KV Cache
                              v
                        [ Decode 集群 ]  (高带宽大显存节点 / 超大 Batch / 极致稳定 TPOT)
                              |
                              +---> 流式输出 Token 2, 3, ..., EOS
```

通过高速互联将 Prefill 产出的初始 KV Cache 直接迁移至 Decode 节点，系统得以分别针对 TTFT 与 TPOT/吞吐独立扩缩容与调优，彻底消除两阶段间的算力互扰。

<div class="takeaway">

**全讲核心总结与线上推理系统排查清单（Checklist）**

- **本质认知**：推理是决定大模型全生命周期成本与 Agent/RL 规模上限的核心基础设施，其底层特征与训练截然相反——**Decode 极度访存受限（Attention 强度 $< 1$）且流量高度动态**；
- **技术体系**：架构级 KV 压缩（GQA / MLA / CLA / SWA / DeepSeek-V4 / SSM）、低比特量化（FP8 / INT8 / INT4 / GPTQ / AWQ）、剪枝与蒸馏、数学无损的投机采样（Speculative Sampling / Medusa / EAGLE），以及借鉴操作系统思想的动态服务栈（Continuous Batching / PagedAttention / CUDA Graphs / PD 分离）。

排查线上推理吞吐不达标或尾延迟飙升时，建议按以下四步顺序定位：
1. **显存容量与前缀复用**：检查 KV Cache 块利用率与并发上限，确认是否开启 PagedAttention 与前缀缓存（Radix/Prefix Caching）；
2. **TTFT 与 TPOT 互扰**：观测长 Prompt 到达时流式请求 TPOT 是否同步尖峰，评估启用 Chunked Prefill 或 PD 分离；
3. **CPU Launch 气泡**：在低并发小 Batch 下检查 Nsight Trace 是否存在核函数发射间隙，确认已启用 CUDA Graphs；
4. **算术强度与访存体积**：核对模型是否已采用 GQA/MLA、权重量化（FP8/AWQ），以及低并发高敏延迟场景是否接入 EAGLE 类投机解码。

下一步可结合 [Lecture 11 μP 与推理感知过训练](../lec11-scaling-laws-mup/) 深入理解训练-推理联合缩放经济学，或跳转 [Lecture 16 RLVR 与 GRPO](../lec16-rlvr-grpo/) 观察推理引擎如何成为强化学习 Rollout 的核心吞吐引擎。

</div>

---

## 7. 深度推导与工程自测题

{% details 自测题 1：GQA + FP8 量化下 Llama 3 70B 级模型在 2× H100 上的并发上限与吞吐核算 %}
**问题**：某 70B 级模型配置为 $L = 80$ 层，$D = 8192$，Query 头数 $N = 64$，采用 GQA（KV 头数 $K = 8$），单头维 $H = 128$。
1. 若权重采用 **FP8（1 字节/参数）**，KV Cache 保持 **BF16（2 字节/元素）**，计算模型权重总占用及单序列在 $S = 1024$ 时的 KV Cache 显存（并与同配置 MHA 对比）。
2. 若部署在 **2× H100 80GB** 上（总显存 $160\text{ GB}$，聚合带宽 $6.7\text{ TB/s}$，预留 $10\text{ GB}$ 给框架与激活，忽略 TP 通信开销），当平均序列长 $S = 4096$ 时，最大并发批大小 $B_{\max}$、满载理论 TPOT 与总吞吐各为多少？

**分步解答**：
1. **权重与单序列 KV 核算**：
   - 权重显存：$70 \times 10^9 \times 1\text{ B} = \mathbf{70\text{ GB}}$；
   - 单 token 全模型 KV Cache 字节数：$L \times (2 K H) \times 2\text{ B} = 80 \times (2 \times 8 \times 128) \times 2 = 327{,}680\text{ B} = 320\text{ KiB} \approx 0.328\text{ MB}$；
   - 当 $S = 1024$ 时，单序列 KV Cache $= 1024 \times 320\text{ KiB} = 320\text{ MiB} \approx \mathbf{0.336\text{ GB}}$。对比标准 MHA（$K = 64$ 时为 $2.684\text{ GB}$），GQA 直接节省 **$8\times$** KV 显存。
2. **2× H100 并发上限与性能极限**：
   - 当 $S = 4096$ 时，单序列 KV Cache $= 4 \times 0.3355\text{ GB} \approx \mathbf{1.342\text{ GB}}$；
   - 可用于 KV Cache 的 HBM 容量 $= 160 - 70 - 10 = 80\text{ GB}$；
   - 最大并发数 $B_{\max} = \lfloor 80 / 1.342 \rfloor = \mathbf{59}$ 条序列（此时 KV 占用 $59 \times 1.342 = 79.19\text{ GB}$）；
   - 每步 Decode 读取总字节数 $\approx 70 + 79.19 = 149.19\text{ GB}$；
   - 理论单步延迟 $\text{TPOT} \approx \frac{149.19\text{ GB}}{6.7\text{ TB/s}} \approx \mathbf{22.27\text{ ms/token}}$；
   - 理论总吞吐量 $\approx \frac{59}{0.02227\text{ s}} \approx \mathbf{2{,}649\text{ tokens/s}}$。
{% enddetails %}

{% details 自测题 2：投机解码中为何过度拉长草稿长度 $\gamma$ 反而导致端到端减速？ %}
**问题**：设草稿模型单步耗时为目标模型的 $c = 0.1$，平均单步接受率为 $\alpha = 0.7$。利用期望加速比公式 $\text{Speedup}(\gamma) = \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)}$，分别计算 $\gamma = 2, 4, 8, 16$ 时的理论加速比，并从数学与硬件 Roofline 两个层面解释为何存在最优值 $\gamma^*$。

**分步解答**：
代入 $\alpha = 0.7, \; 1 - \alpha = 0.3, \; c = 0.1$：
- **$\gamma = 2$**：$\text{Speedup} = \frac{1 - 0.7^3}{0.3 \times 1.2} = \frac{0.657}{0.36} \approx \mathbf{1.825\times}$；
- **$\gamma = 4$**：$\text{Speedup} = \frac{1 - 0.7^5}{0.3 \times 1.4} = \frac{0.83193}{0.42} \approx \mathbf{1.981\times}$（峰值附近）；
- **$\gamma = 8$**：$\text{Speedup} = \frac{1 - 0.7^9}{0.3 \times 1.8} = \frac{0.95965}{0.54} \approx \mathbf{1.777\times}$；
- **$\gamma = 16$**：$\text{Speedup} = \frac{1 - 0.7^{17}}{0.3 \times 2.6} = \frac{0.99767}{0.78} \approx \mathbf{1.279\times}$。

**双层原理解析**：
1. **数学收益指数衰减 vs 串行成本线性增长**：第 $k$ 个草稿 token 只有在前面 $k-1$ 步全部通过后才会被采纳，其边际期望贡献以 $\alpha^k$ 指数衰减，分子上限封死在 $\frac{1}{1-\alpha} \approx 3.33$ 个 token；而分母中草稿模型的串行生成耗时 $\gamma c$ 线性增长，一旦 $\gamma > 4$，分母增速反超分子。
2. **大 Batch 下的 Roofline 翻转**：若在线服务已有较大并发（如 $B = 64$），并行验证 $\gamma + 1$ 个 token 会将目标模型 MLP 的算术强度拉升至 $B(\gamma + 1)$。当 $\gamma = 8$ 时 $64 \times 9 = 576 > 295$（超过 H100 BF16 拐点），目标模型的验证步本身从“免费搭便车的访存受限”翻转为**计算受限**，验证时间开始随 $\gamma$ 线性膨胀，进一步压低甚至逆转端到端加速比。
{% enddetails %}

{% details 自测题 3：PagedAttention + CoW 在 GRPO 强化学习组采样中的物理块精确核算 %}
**问题**：某 GRPO 强化学习 Rollout 阶段需对同一道 2048-token 数学提示词并行采样 $G = 8$ 条思维链，每条生成 1024 tokens，PagedAttention 页块大小 `block_size = 16`。对比“传统连续预分配（按 `max_len = 3072`）”与“PagedAttention + 块级写时复制（CoW）”各自消耗的物理块总数（忽略边界半块差异）。

**分步解答**：
- 公共提示词 $2048$ tokens 对应 $2048 / 16 = 128$ 个 KV 块；每条独立生成链 $1024$ tokens 对应 $1024 / 16 = 64$ 个 KV 块。
1. **传统连续预分配（无共享）**：
   - 每条轨迹独立划拨 $(128 + 64) = 192$ 个块；
   - $G = 8$ 条轨迹共占用 $8 \times 192 = \mathbf{1{,}536}$ **个物理块**（若某轨迹提前在 200 tokens 结束，剩余块同样无法归还复用）。
2. **PagedAttention + Copy-on-Write 前缀共享**：
   - 公共提示词的 **128 个物理块** 在 $G=8$ 条轨迹块表中只存 **1 份物理副本**（`ref_count = 8`）；
   - 各自生成的分叉阶段按需动态申请 $8 \times 64 = 512$ 个块；
   - 总物理块仅需 $128 + 512 = \mathbf{640}$ **个物理块**，**直接节省 58.3% 显存**（若提示词长达 $8\text{K}$、生成较短，显存节省可达 $80\%+$），释放出的 HBM 可直接换取更大的并发采样组数，成倍加速 RL Rollout 吞吐。
{% enddetails %}

{% details 自测题 4：为何 MLA 推理引擎在 Prefill 阶段倾向“展开计算”，而在 Decode 阶段切换“矩阵吸收”？ %}
**问题**：以 DeepSeek-V2 配置（$N = 128$ 头，非 RoPE 单头维 $H = 128$，低秩潜在维 $d_c = 512$，忽略 64 维解耦 RoPE）为例，对比“展开为 $K, V \in \mathbb{R}^{S \times NH}$ 执行标准 FlashAttention”与“吸收 $W_{UK}, W_{UV}$ 直接在 $c \in \mathbb{R}^{S \times d_c}$ 上执行注意力”两种实现方式在 Prefill（大 $S$）与 Decode（$T = 1$）下的 FLOPs 与 HBM 访存权衡。

**分步解答**：
1. **Prefill 阶段（$T = S$，计算受限，关注总 FLOPs）**：
   - **展开路径**：先花 $O(S \cdot d_c \cdot NH)$ 将 $c$ 投影回 $K, V$（随 $S$ 线性增长），再执行标准注意力得分与值加权，注意力核心 FLOPs 为 $4 S^2 N H = 4 S^2 \cdot 128 \cdot 128 = 65{,}536\, S^2$；
   - **吸收路径**：每个头需直接在 $d_c = 512$ 维上计算得分内积与值加权，注意力核心 FLOPs 变为 $4 S^2 N d_c = 4 S^2 \cdot 128 \cdot 512 = 262{,}144\, S^2$——因为 $d_c = 512 = 4 H$，吸收路径的二次项注意力 FLOPs 反而暴增 **$4\times$**！因此在计算受限的 Prefill 阶段（尤其是长序列 $S \gg d_c$），**展开路径显著更快**。
2. **Decode 阶段（$T = 1$，极度访存受限，关注 HBM 带宽）**：
   - **展开路径**：若为省算力直接缓存展开后的 $K, V$，KV Cache 体积暴涨 $32{,}768 / 512 = 64\times$，直接丧失 MLA 优势；若只存 $c_j$ 却在每步重新上投影展开全部 $S$ 个历史 token，不仅要多做 $O(S \cdot d_c \cdot NH)$ 矩阵乘，还会物化海量临时 $K, V$ 写穿片上缓存；
   - **吸收路径**：每步仅对单个新 token $h_t$ 做一次吸收投影（与 $S$ 无关），随后全部 128 个头直接从 HBM 读取**同一份** $c_{1..S} \in \mathbb{R}^{S \times 512}$，将单步 HBM KV 访存压低 **$64\times$** 并将算术强度推升至 $2N = 256\text{ FLOP/B}$（逼近 H100 拐点）。因此生产引擎（如 FlashMLA / vLLM / SGLang）普遍采用**双路径调度：Prefill 走展开 FlashAttention，Decode 切吸收核函数**。
{% enddetails %}
