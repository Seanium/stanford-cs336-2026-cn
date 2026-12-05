---
title: L10：大语言模型推理系统与算子/架构优化
---

在完成模型预训练之后，真正决定大语言模型（LLM）商业可行性与系统扩展能力的，是**推理（Inference）**阶段的效率。本讲（CS336 Spring 2026 Lecture 10）从第一性原理出发，剖析自回归推理为何与训练具有截然不同的硬件瓶颈，并系统性地梳理四条正交的优化主线：**KV Cache 架构级压缩**、**量化与剪枝蒸馏（有损压缩）**、**投机采样（无损加速）**以及**面向动态在线负载的服务系统调度**。

![大语言模型推理抽象框图：给定训练完成的模型权重与输入提示词（prompt），推理引擎自回归生成响应序列（response）](/assets/images/inference-schema.png)

## 1. 推理工作负载全景与核心性能指标

### 1.1 推理为何比训练更受成本敏感性约束

推理不仅出现在面向终端用户的线上服务中，也深度嵌入在模型研发与演进闭环的每一个环节：

1. **生产级在线与离线应用**：交互式对话机器人（Chatbots）、IDE 实时代码补全、长程自主智能体（Agents）以及大规模离线批数据处理（Batch Data Processing）。
2. **自动化模型评测（Evaluation）**：在指令遵循、代码执行、数学竞赛与 Agent 基准上对候选检查点进行大规模生成采样与打分。
3. **强化学习后训练（RL Rollout）**：在 GRPO / RLVR 等推理强化学习范式中，每条问题都需要并行采样数十乃至数百条思维链轨迹（Rollouts），再经由验证器打分——强化学习训练的绝大部分算力实际消耗在**推理采样**阶段。

从全生命周期经济性来看，**训练是一次性沉没成本，而推理是持续累加的经常性成本**：

- 根据 2025 年的行业披露数据，OpenAI 单日处理的推理流量已达到约 **$8.6\text{ T}$ tokens/天**。
- 作为参照，前沿开源大模型 **DeepSeek-V4（2026）** 整个预训练过程消耗的总语料规模为 **$32\text{ T}$ tokens**——这意味着头部服务商不到 4 天的推理吞吐就相当于一次完整的前沿大模型预训练数据量。

更进一步，工作负载的演进正在把推理成本推向新的量级：

- **传统对话场景**：绝大多数生成 token 直接面向人类阅读，输出长度天然受限于人类的阅读带宽。
- **智能体与推理模型场景**：执行链路变为「用户查询 $\to$ 内部多步推理/工具调用轨迹（Internal Trace）$\to$ 最终输出」，单次请求消耗的中间生成 token 数几乎没有硬性上界。在测试时计算扩展（Test-Time Compute Scaling）范式下，**生成的 token 数直接等价于消耗的算力与资金**。

围绕推理优化已形成庞大的产业生态：既包括 OpenAI、Anthropic、Google 等闭源模型服务商，也包括 Together、Fireworks、Baseten、DeepInfra 以及自研推理专用芯片的 Groq、Cerebras 等开源权重托管商。在开源软件栈方面，最核心的四个推理引擎分别是：

- **vLLM**（UC Berkeley）：首创 PagedAttention，生态最完善，已成为 GPU 在线推理的事实默认标准。
- **SGLang**（UC Berkeley）：首创 RadixAttention，在多轮前缀复用与复杂 Agentic 编排负载下表现突出。
- **TensorRT-LLM**（NVIDIA）：深度绑定 NVIDIA GPU 微架构与底层 Tensor Core 核函数（如 FP8/FP4 GEMM），提供极致的硬件单卡利用率。
- **llama.cpp**：纯 C/C++ 实现、零外部重型依赖，支持量化权重在本地 CPU、Apple Silicon 及异构端侧设备运行。

### 1.2 衡量「快」的核心指标体系

讨论推理速度时，必须严格区分面向**交互体验**与面向**集群吞吐**的四类核心指标：

| 指标名称 | 英文全称与常用简称 | 定义与量纲 | 决定因素与核心适用场景 |
| :--- | :--- | :--- | :--- |
| **首字延迟** | Time-to-First-Token (**TTFT**) | 从请求到达至返回第 1 个生成 token 的等待时间（$\text{ms}$ 或 $\text{s}$） | 主要由 **Prefill** 阶段耗时与排队时间决定；交互式聊天、流式代码补全的关键体感指标 |
| **单字生成延迟** | Time-Per-Output-Token (**TPOT**) / Inter-Token Latency (**ITL**) | Decode 阶段每生成一个新 token 的平均间隔时间（$\text{ms/token}$） | 由 **Decode** 阶段显存带宽读取耗时决定；决定流式输出的逐字刷新流畅度 |
| **系统吞吐量** | System **Throughput** | 单位时间内所有并发请求共同生成的总 token 数（$\text{tokens/s}$） | 随并发批大小 $B$ 增大而提升；决定离线批处理效率与单 token 推理成本 |
| **有效吞吐量** | **Goodput** | 在同时满足 TTFT 与 TPOT 服务等级目标（SLO）约束下的最大吞吐量（$\text{req/s}$ 或 $\text{tokens/s}$） | 生产环境评估推理调度器（如 PD 分离、Chunked Prefill）的真实核心指标 |

### 1.3 训练与推理的本质差异

造成推理优化难题的根本原因在于**计算图的并行度结构变化**：

- **监督预训练**：完整序列的所有 token 同时已知，前向传播可以沿序列长度维 $S$ 高度并行化，转化为大规模矩阵乘法（GEMM），轻松打满 GPU Tensor Core 的峰值算力。
- **自回归推理**：第 $t$ 个 token 的生成严格依赖第 $t-1$ 个 token 的采样结果，无法沿生成时间维并行。单步矩阵乘退化为极窄矩阵乘或矩阵-向量乘（GEMV），极难打满计算单元。

---

## 2. Roofline 算术强度分析与 KV Cache 资源账本

### 2.1 Transformer 维度记号约定

沿用 JAX Scaling Book 与本讲的 einops 风格张量记号，所有大写字母同时表示张量的轴名称与长度：

- $B$：批大小（Batch size，并发请求数）
- $S$：已缓存的历史上下文长度（Conditioning / Context length）
- $T$：当前前向步同时处理的查询 token 数（Prefill 时 $T=S$，Decode 时 $T=1$）
- $D$：模型隐藏维（Model dimension，$d_{\text{model}}$）
- $F$：MLP 中间升维维度（Feed-forward dimension，传统近似 $F=4D$，SwiGLU 常取 $F \approx \frac{8}{3}D$）
- $N$：Query 注意力头数（Number of query heads），满足 $D = NH$
- $K$：Key/Value 注意力头数（Number of KV heads），在 GQA 中满足 $N = KG$（$G$ 为每组共享同一 KV 头的 Query 头数）
- $H$：单头维度（Head dimension，$d_{\text{head}}$）
- $L$：Transformer 层数，$V$：词表大小

张量缩并（Contraction）规则简记为：同时出现在两个操作数中且从输出中消失的维度为**收缩维**（如 $BT\mathbf{D} \times \mathbf{D}H \to BTH$）；同时出现在两个操作数中且保留在输出中的维度为**批处理维**（如 $\mathbf{B}D \times \mathbf{B}D \to \mathbf{B}$）。

### 2.2 回顾算术强度与 H100 的硬件拐点

考虑最基本的 BF16（每元素 $2\text{ bytes}$）矩阵乘法 $Y = X W$，其中输入 $X \in \mathbb{R}^{B \times D}$，权重 $W \in \mathbb{R}^{D \times F}$，输出 $Y \in \mathbb{R}^{B \times F}$：

1. 从 HBM 读取 $X$：$2BD\text{ bytes}$；
2. 从 HBM 读取 $W$：$2DF\text{ bytes}$；
3. 执行矩阵乘 $Y = XW$：$2BDF\text{ FLOPs}$；
4. 将 $Y$ 写回 HBM：$2BF\text{ bytes}$。

定义**算术强度（Arithmetic Intensity, AI）**为单位字节显存读写所支撑的浮点运算次数（$\text{FLOPs/byte}$）：

$$\text{AI}(X W) = \frac{2BDF}{2BD + 2DF + 2BF} = \frac{BDF}{BD + DF + BF}$$

当并发批大小 $B$ 远小于隐藏维度 $D, F$（即 $B \ll D, F$）时，权重读取项 $DF$ 在分母中占绝对主导：

$$\lim_{D, F \gg B} \text{AI}(XW) = \frac{BDF}{DF} = B$$

将其与 **NVIDIA H100 SXM** 的硬件特征参数对比：

- BF16 Tensor Core 峰值算力：$\text{Peak FLOP/s} = 989\text{ TFLOP/s} = 9.89 \times 10^{14}\text{ FLOP/s}$；
- HBM3 显存带宽：$\text{BW} = 3.35\text{ TB/s} = 3.35 \times 10^{12}\text{ bytes/s}$；
- **硬件算术强度拐点（Accelerator Intensity / Ridge Point）**：

$$I_{\text{H100}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\text{ FLOPs/byte}$$

根据 Roofline 模型：

- 若 $\text{AI} > 295$：算子处于**计算受限（Compute-Bound）**区间，Tensor Core 能够被充分利用；
- 若 $\text{AI} < 295$：算子处于**显存带宽受限（Memory-Bandwidth-Bound）**区间，计算单元大部分时间在等待权重与激活从 HBM 搬运。

因此，单就一次 BF16 线性层而言，**只有当并发批大小 $B > 295$ 时才能打满 H100 算力**。在极端情况 $B = 1$（单请求生成，即矩阵-向量乘 GEMV）下，算术强度退化为 $\text{AI} = 1\text{ FLOP/byte}$——每搬运一个 $D \times F$ 权重矩阵仅执行 $2DF$ 次浮点运算，GPU 计算利用率不足 $1/295 \approx 0.34\%$！

### 2.3 KV Cache 与推理的两阶段结构

如果采用朴素自回归推理（Naive Inference），每生成一个新 token 都把全部历史序列重新送入 Transformer 计算一遍，由于单次长度为 $t$ 的前向包含 $O(t^2)$ 注意力计算，生成长度为 $T$ 的序列总 FLOPs 将高达 $O(T^3)$。

由于因果掩码（Causal Mask）保证了历史位置 $1, \dots, S$ 的 Key 和 Value 向量不会因后续新 token 的加入而改变，推理引擎会将每一层所有历史 token 的 Key 和 Value 缓存在 HBM 中，即 **KV Cache**。对于批量大小 $B$、上下文长度 $S$、层数 $L$、KV 头数 $K$、单头维 $H$ 的模型，KV Cache 储存张量规模为 $B \times S \times L \times K \times H \times 2$（Key 与 Value 各一份）。

引入 KV Cache 后，一次完整的推理请求被清晰地划分为两个物理特性迥异的阶段：

1. **Prefill（预填充阶段）**：一次性并行处理全部输入提示词（$T = S$），填充初始 KV Cache 并输出第 1 个生成 token 的 logits。其计算图与训练高度一致，天然为 **Compute-Bound**。
2. **Decode（解码生成阶段）**：每次仅输入最新生成的 1 个 token（$T = 1$），读取全部模型权重与所有历史 KV Cache，产出下一个 token 并将其 K/V 追加至缓存尾部。该阶段是典型的 **Memory-Bandwidth-Bound**。

![Prefill 与 Decoding 两阶段交互示意图：Iteration 1 并行处理全部输入提示词并写入初始 KV Cache（Prefill 阶段，黄色区域）；随后 Iteration 2–4 逐个 token 串行生成并反复读写 KV Cache，直至输出结束符 EOS（Decoding 阶段，绿色区域）](/assets/images/prefill-decode.png)

### 2.4 MLP 层与 Attention 层的精确算术强度核算

为了精确定位推理瓶颈，讲义使用符号计算（SymPy）分别对 Transformer 中的 **MLP（SwiGLU）层**与 **FlashAttention 层**进行 FLOPs 与 HBM 字节数核算（$S$ 为历史上下文长度，$T$ 为本步输入 token 数，均以 BF16 计）：

```python
from sympy import symbols, oo

B, S, T, D, F, c = symbols("B S T D F c", positive=True)

# 1. SwiGLU MLP 层（3 个权重矩阵：W_up, W_gate: D x F; W_down: F x D）
mlp_flops = 6 * B * T * D * F
mlp_bytes = (
    2 * B * T * D          # 读输入 X (B, T, D)
    + 3 * 2 * D * F        # 读 W_up, W_gate, W_down
    + 2 * 2 * B * T * F    # 写中间激活 U, G (B, T, F)（若未融合回片上）
    + 2 * B * T * D        # 写输出 Y (B, T, D)
)
mlp_ai = (mlp_flops / mlp_bytes).simplify()
mlp_ai_asymp = mlp_ai.subs(D, c * B * T).subs(F, c * B * T).limit(c, oo).simplify()
assert mlp_ai_asymp == B * T

# 2. Attention 层（采用 FlashAttention，不将 S x T 注意力矩阵写回 HBM，以 MHA D=NH 为例）
attn_flops = 4 * B * S * T * D          # QK^T (2BSTD) + softmax(A)V (2BSTD)
attn_bytes = (
    2 * B * T * D          # 读 Q (B, T, D)
    + 2 * B * S * D        # 读 K cache (B, S, D)
    + 2 * B * S * D        # 读 V cache (B, S, D)
    + 2 * B * T * D        # 写输出 Y (B, T, D)
)
attn_ai = (attn_flops / attn_bytes).simplify()
assert attn_ai == S * T / (S + T)

prefill_attn_ai = attn_ai.subs(T, S).simplify()   # S / 2
decode_attn_ai = attn_ai.subs(T, 1).simplify()    # S / (S + 1) < 1
```

由上述精确账本可直接得出四个关键结论：

| 模块 | 通用算术强度 | Prefill 阶段（$T = S$） | Decode 阶段（$T = 1$） | 批大小 $B$ 能否缓解带宽瓶颈？ |
| :--- | :---: | :---: | :---: | :--- |
| **SwiGLU MLP 层** | $\approx B \cdot T$ | $B \cdot S$（极易 Compute-Bound） | $B$（需 $B > 295$ 才 Compute-Bound） | **可以**：所有请求共享同一份权重矩阵 $W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$，增大 $B$ 可均摊权重读取开销 |
| **Attention 层（MHA）** | $\dfrac{S \cdot T}{S + T}$ | $\dfrac{S}{2}$（长序列 Compute-Bound） | $\dfrac{S}{S + 1} < 1$（极度 Memory-Bound） | **不能**：不同序列拥有各自独立的 KV Cache，$Q, K, V$ 均与 $B$ 线性相关，$B$ 在分子分母中完全约去 |

> **核心工程洞见**：在 Decode 阶段，虽然可以通过增大并发批大小 $B$ 来提升 MLP 层的算术强度，但 **Attention 层的算术强度恒小于 $1$（对于 MHA）**，且完全独立于 $B$。这也是为什么所有现代 LLM 架构创新（GQA、MLA、CLA、稀疏/混合注意力）几乎都将火力集中在**压缩 KV Cache 体积与提升 Attention 算术强度**上。

### 2.5 延迟与吞吐量的理论权衡：Llama 2 13B on H100 实例

既然 Decode 阶段完全由显存带宽主导，假设计算与访存可理想重叠且忽略核函数启动开销，我们可以精确推导每生成一步的理论最小延迟与最大吞吐量。以下为本讲中用于量化分析的完整 Python 模型（以 Llama 2 13B 在单卡 H100 80 GB 上运行、上下文长度 $S = 1024$、BF16 精度为例）：

```python
from dataclasses import dataclass
from sympy import symbols

B, S, D, F, N, K, H, L, V, memory_bandwidth = symbols(
    "B S D F N K H L V memory_bandwidth", positive=True
)

@dataclass(frozen=True)
class TransformerPerformanceStats:
    num_params: float   # 模型总参数量
    memory: float       # 单步总显存占用与访存量（权重 + KV Cache，bytes）
    latency: float      # 单步生成延迟（seconds/token）
    throughput: float   # 集群总吞吐量（tokens/second）

    def substitute(self, key, value):
        return TransformerPerformanceStats(
            self.num_params.subs(key, value).simplify(),
            self.memory.subs(key, value).simplify(),
            self.latency.subs(key, value).simplify(),
            self.throughput.subs(key, value).simplify(),
        )

def compute_transformer_performance_stats(config) -> TransformerPerformanceStats:
    # 参数量：词嵌入/输出头 + L 层 SwiGLU MLP + L 层 Attention (Q, O, K, V)
    num_params = 2 * V * D + 3 * D * F * L + (2 * D * N * H + 2 * D * K * H) * L
    parameter_size = 2 * num_params                   # BF16 权重（推理无梯度与优化器状态）
    kv_cache_size_per_seq = S * (K * H) * L * 2 * 2   # 2(K&V) * 2(BF16)
    memory = B * kv_cache_size_per_seq + parameter_size
    latency = memory / memory_bandwidth               # Memory-bound: 每步需读遍权重与全部 KV Cache
    throughput = B / latency                          # 并行产出 B 个 token
    return TransformerPerformanceStats(
        num_params.subs(config).simplify(),
        memory.subs(config).simplify(),
        latency.subs(config).simplify(),
        throughput.subs(config).simplify(),
    )

llama2_13b_cfg = {
    S: 1024, D: 5120, F: 13824, N: 40, K: 40, H: 128, L: 40, V: 32000,
    memory_bandwidth: 3.35e12,
}
```

将 $B = 1, 64, 256$ 代入上述公式（单卡 H100 显存上限 $80\text{ GB}$），可得如下精确数值账本：

| 批大小 $B$ | 权重显存（BF16） | KV Cache 总占用（$S=1024$） | 总显存占用 | 理论单步延迟（TPOT） | 理论总吞吐量 | 单卡 H100 80 GB 能否容纳？ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$B = 1$** | $26.03\text{ GB}$ | $0.84\text{ GB}$ | $26.87\text{ GB}$ | **$8.02\text{ ms/token}$** | $124.7\text{ tokens/s}$ | 可容纳（吞吐极低） |
| **$B = 64$** | $26.03\text{ GB}$ | $53.69\text{ GB}$ | $79.72\text{ GB}$ | $23.80\text{ ms/token}$ | $2,689.5\text{ tokens/s}$ | 勉强容纳（几乎触顶） |
| **$B = 256$** | $26.03\text{ GB}$ | $214.75\text{ GB}$ | $240.78\text{ GB}$ | $71.87\text{ ms/token}$ | $3,561.8\text{ tokens/s}$ | **OOM 溢出**（且吞吐边际递减） |

上述数据清晰地揭示了推理服务中**延迟与吞吐量的根本权衡（Latency-Throughput Tradeoff）**：

- **增大 $B$ 会恶化单请求延迟**：因为每步需要从 HBM 读取的 KV Cache 随 $B$ 线性膨胀（$O(B)$）；
- **增大 $B$ 会提升系统吞吐量**：因为模型权重读取开销 $M_{\text{param}}$ 被 $B$ 条请求均摊。但当 $B \cdot M_{\text{KV}}$ 远超 $M_{\text{param}}$ 后，吞吐量趋近于渐近上限 $\text{BW} / M_{\text{KV}} \approx 3.35\text{ TB/s} / 838.86\text{ MB} \approx 3,993.5\text{ tokens/s}$，继续增大 $B$ 只会徒增延迟和 OOM 风险。

在多卡扩展方面，存在两条基本路线：

- **简单并行（数据复制 / Replicas）**：启动 $M$ 份独立模型副本，单请求延迟保持不变，总吞吐量严格线性扩展 $M\times$；
- **复杂并行（模型与 KV 切分）**：当单卡放不下模型权重或需要突破单卡带宽上限以降低单请求延迟时，采用张量并行（Tensor Parallelism）将权重与 KV Cache 切分到多张卡上，以 NVLink 通信换取聚合显存容量与聚合 HBM 带宽。

此外，**TTFT 主要由 Prefill 时间决定**：因此实践上往往在 Prefill 阶段使用较小的并发批大小以保障低 TTFT，而在 Decode 阶段尽可能聚拢更大的批大小以摊薄权重访存、提高吞吐量。

---

## 3. 有损捷径（一）：架构级 KV Cache 压缩与注意力演进

既然 Decode 的核心瓶颈在于 HBM 显存容量与带宽，最直接的破局思路是在模型架构层面大幅压缩 KV Cache 体积，同时尽量不损失语言建模精度。

### 3.1 分组查询注意力（Grouped-Query Attention, GQA）

在标准多头注意力（MHA）中，Query 头数 $N$ 与 Key/Value 头数 $K$ 相等（$K = N$）。多查询注意力（MQA，Shazeer 2019）走向另一极端，所有 $N$ 个 Query 头共享唯一一组 KV 头（$K = 1$），虽然极大提速但会带来表达能力下降与训练不稳定。**GQA（Ainslie et al., 2023）** 取两者折中：将 $N$ 个 Query 头均匀分为 $K$ 组，每组 $G = N/K$ 个 Query 头共享同一组 Key 和 Value 投影头，从而将 **KV Cache 精确压缩 $N/K$ 倍**。

![GQA 推理速度对比：在 T5-XXL 上，GQA-8 实现了与 MQA 极为接近的解码步耗时，远快于标准 MHA](/assets/images/gqa-speed.png)

将前文 Llama 2 13B（$N=40$）的配置从 MHA（$K=40$）改为 5:1 分组比的 GQA（$K=8$），在 H100（$S=1024$）上重新计算性能账本：

| 注意力配置 | 批大小 $B$ | 总参数量 / 权重显存 | 单序列 KV Cache | 总显存占用 | 理论单步延迟（TPOT） | 理论总吞吐量 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MHA（$K=40$） | $B = 64$ | $13.02\text{ B}$ / $26.03\text{ GB}$ | $838.86\text{ MB}$ | $79.72\text{ GB}$ | $23.80\text{ ms/token}$ | $2,689.5\text{ tokens/s}$ |
| **GQA（$K=8$）** | **$B = 64$** | $11.34\text{ B}$ / $22.68\text{ GB}$ | **$167.77\text{ MB}$** | **$33.41\text{ GB}$** | **$9.97\text{ ms/token}$** | **$6,416.7\text{ tokens/s}$** |
| **GQA（$K=8$）** | **$B = 256$** | $11.34\text{ B}$ / $22.68\text{ GB}$ | **$167.77\text{ MB}$** | **$65.63\text{ GB}$** | **$19.59\text{ ms/token}$** | **$13,068.2\text{ tokens/s}$** |

可以看到，GQA 在同一批大小 $B=64$ 下同时带来了 **$2.39\times$ 的延迟降低与 $2.39\times$ 的吞吐提升**；更重要的是，由于显存压力骤减，单卡现在可以轻松承载 $B=256$（总显存 $65.63\text{ GB} < 80\text{ GB}$），吞吐量飙升至 **$13,068\text{ tokens/s}$（相比 MHA $B=64$ 提升 $4.86\times$）**，而单步延迟（$19.59\text{ ms}$）甚至依然低于 MHA 在 $B=64$ 时的水平。精度评测同样表明，GQA 几乎完全保留了 MHA 的建模质量，明显优于 MQA：

![GQA 与 MHA、MQA 在多项下游任务（摘要、翻译、问答）上的精度与解码时间 Pareto 对比：GQA 几乎无损追平 MHA 精度，同时大幅逼近 MQA 的推理速度](/assets/images/gqa-accuracy.png)

### 3.2 多头潜在注意力（Multi-Head Latent Attention, MLA）

**MLA（DeepSeek-V2, 2024）** 提出了比 GQA 更为激进且表达力更强的低秩联合压缩机制：

- 在常规注意力中，KV Cache 直接保存投影后的完整 $K = W_K h_t$ 和 $V = W_V h_t$（共 $2 \times NH$ 维）。
- 在 MLA 中，每个 token 的隐藏状态 $h_t$ 首先被下投影为一个极低维的**联合潜在向量（Latent Vector）**：

$$c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}$$

  推理时 KV Cache **仅存储 $c_t^{KV}$**，在计算注意力时再通过上投影矩阵 $W^{UK}, W^{UV}$ 恢复多头键与值（实际部署中可利用矩阵结合律将 $W^{UK}$ 吸收进 $W_Q$、将 $W^{UV}$ 吸收进 $W_O$，从而连显式解压都不需要）。
- 以 DeepSeek-V2 为例：原本 $NH = 16384$（128 头 $\times$ 128 维），被压缩至 $d_c = 512$！
- **与 RoPE 的兼容性与解耦设计（Decoupled RoPE）**：旋转位置编码（RoPE）是对位置敏感的非线性相对位置乘法，如果直接作用在 $W^{UK} c_t^{KV}$ 上，旋转矩阵 $R_m$ 会夹在 $W_Q^\top$ 与 $W^{UK}$ 之间，破坏离线矩阵吸收。DeepSeek-V2 的解法是为每个 token 额外缓存一个低维（$d_R = 64$）且所有头共享的携带 RoPE 的键向量 $k_t^R = \text{RoPE}(W^{KR} h_t)$。因此每层每 token 实际仅需缓存 **$512 + 64 = 576$ 维**，相比 MHA 的 $2 \times 16384 = 32768$ 维实现了超过 $93\%$ 的 KV Cache 削减。

![MHA、GQA、MQA 与 MLA 的 KV Cache 存储机制结构对比：MLA 仅缓存极低维的压缩潜向量 c_t^{KV} 以及解耦 RoPE 键向量 k_t^R](/assets/images/mla-schema.png)

DeepSeek-V2 论文中的消融实验（Table 8 与 Table 9）给出了极具说服力的精度证据：首先，相同参数量下 MHA 确实强于 GQA 和 MQA；其次，**MLA 不仅将 KV Cache 压低了数十倍，其下游基准精度甚至全面超越了标准 MHA**（在 250B MoE 上，每 token KV 元素从 $860.2\text{K}$ 降至 $34.6\text{K}$，压缩约 $24.9\times$，而 BBH 从 $46.6$ 提升至 $50.7$，MMLU 从 $57.5$ 提升至 $59.0$）。

![DeepSeek-V2 Table 8：同等条件下 MHA 与 GQA、MQA 的基准精度对比，证实朴素共享 KV 头仍存在一定精度折损](/assets/images/mla-accuracy.png)

![DeepSeek-V2 Table 9：Small MoE（~16B）与 Large MoE（~250B）上 MLA 对比 MHA 的参数量、每 token KV 元素数与 BBH/MMLU/C-Eval/CMMLU 评测结果](/assets/images/mla-accuracy2.png)

### 3.3 跨层注意力（Cross-Layer Attention, CLA）

GQA 在单层内部沿**注意力头维度**共享 KV，而 **CLA（Brandon et al., 2024）** 则将共享思想正交推广到了**网络深度（层）维度**：相邻的若干个 Transformer 层复用同一组 Key 和 Value 激活（例如每 2 层共享一次 KV，即 CLA2，可直接再将 KV Cache 减半）。

![Cross-Layer Attention (CLA) 架构示意图：对比标准跨层独立计算 KV（左）与相邻层共享同一组 KV 投影（右）](/assets/images/cla-diagram.png)

实证结果表明，将 CLA 与 GQA/MQA 结合，能够显著向外推移「验证困惑度（Perplexity）— KV Cache 体积」的 Pareto 前沿，在相同的 KV 预算下获得更低的语言建模损失。

![CLA 与 MQA/GQA 组合在验证集损失与 KV Cache 体积上的 Pareto 前沿实验结果](/assets/images/cla-results.png)

### 3.4 局部滑动窗口注意力与混合层（Sliding Window & Hybrid Attention）

前述 GQA、MLA、CLA 均通过缩小每 token KV 的向量维度来压缩缓存，但缓存总量仍然随序列长度 $S$ 线性增长（$O(S)$）。**局部滑动窗口注意力（Sliding Window Attention）**（见 Sparse Transformer 2019、Longformer 2020、Mistral 7B 2023）则从**序列长度维度**直接截断 KV Cache：

- 每个位置仅关注其前方固定窗口大小 $W$ 内的最近 token，因此该层的 KV Cache 上界恒定为 $O(W)$，**与总上下文长度 $S$ 无关**；
- 信息通过深层堆叠逐层向外传播，第 $L$ 层的理论有效感受野仍达到 $L \times W$（随层数线性扩展）。
- **局限与现代解法**：纯局部注意力在需要跨超长距离精确检索信息（如 Needle-in-a-Haystack 或代码库跨文件引用）时会出现明显精度退化。现代大模型的标准工程解法是**混合层架构（Hybrid Layers）**——将绝大多数局部滑动窗口层与少量全局全注意力层交替排布（例如 3:1 或 5:1 的局部/全局比例）。

![Longformer 稀疏注意力模式示意图：对比标准全注意力、滑动窗口注意力、空洞滑动窗口注意力与全局+局部混合注意力](/assets/images/longformer-attention.png)

### 3.5 DeepSeek-V4 百万上下文注意力与非注意力前沿（2026）

面对 **1M（百万）token** 级别的超长上下文推理，单纯依赖全注意力的 KV 访存与计算均不可承受。2026 年发布的 **DeepSeek-V4** 展示了面向百万上下文的稀疏与压缩融合注意力体系：

![DeepSeek-V4 百万上下文注意力架构：左侧保留局部 Sliding Window KV，中间经由 Token-Level Compressor 压缩历史 KV 并由 Lightning Indexer 驱动 Top-k Selector 精选高相关压缩块，最终与滑动窗口 KV 拼接输入共享 KV 的多查询注意力](/assets/images/deepseek-v4-attention.png)

该架构综合了三层渐进式压缩与稀疏检索策略：

- **Compressed Sparse Attention (CSA)**：通过 Token-Level Compressor 将每 $m$ 个连续历史 token 压缩为 1 个压缩 KV 条目，从源头缩短参与注意力的历史长度；
- **DeepSeek Sparse Attention (DSA)**：引入轻量级的 **Lightning Indexer**，利用压缩后的索引键与索引查询执行极低开销的多查询注意力打分（Index Scores），交由 **Top-$k$ Selector** 动态挑选最相关的压缩 KV 条目，并与保留精细局部语义的 **Sliding Window KV** 拼接后共同送入主注意力计算；
- **Heavily Compressed Attention (HCA)**：在更远的历史区域实施更高倍率的激进压缩，使百万上下文下的 KV 显存与延迟可控。

除稀疏/压缩注意力之外，当前推理友好型架构的另一大前沿探索方向包括**线性注意力与状态空间模型（SSM）**（如 **Mamba-2**、**Mamba-3**、**GatedDeltaNet** 以及与 Transformer 交替混排的 Hybrid Mamba-Transformer 架构，其解码期状态大小恒定为 $O(1)$）以及**离散扩散语言模型（Diffusion LMs）**（支持并行迭代去噪生成多 token）。

---

## 4. 有损捷径（二）：量化、剪枝与蒸馏

除了改动模型拓扑结构外，第二类有损加速手段是在固定或微调架构上，**降低每个参数的比特位宽（量化）**或**直接移除冗余参数块（剪枝）**，从而成倍减少每次 Decode 需要从 HBM 读取的字节数。

### 4.1 数值格式与仿射量化机制

推理与训练常用的数值格式及其硬件特性对比如下：

| 数值格式 | 单元素字节数 | 动态范围 / 表示区间 | 典型用途与硬件特性 |
| :--- | :---: | :--- | :--- |
| **FP32** | $4\text{ bytes}$ | $\pm 3.4 \times 10^{38}$ | 训练期的主权重（Master Weights）与优化器状态 |
| **BF16 / FP16** | $2\text{ bytes}$ | BF16 同 FP32 动态范围 | 当前 GPU 推理与训练的默认基准精度 |
| **FP8 (E4M3)** | $1\text{ byte}$ | $[-448, 448]$（H100 常用 $[-240, 240]$ 缩放区） | H100/B200 Tensor Core 原生支持，精度高于 INT8，可兼顾推理与前沿预训练 |
| **INT8** | $1\text{ byte}$ | $[-128, 127]$ | 硬件成本低、纯推理部署（需处理激活离群值） |
| **INT4** | $0.5\text{ bytes}$ | $[-8, 7]$ | 极高带宽压缩（$4\times$ vs BF16），主要作为仅权重量化（W4A16）使用 |
| **FP4 / NVFP4** | $0.5\text{ bytes}$ | 细粒度微块缩放浮点（Microscaling） | NVIDIA Blackwell（B200）原生硬件支持，相比 INT4 具有更好的非均匀动态范围 |

仿射均匀量化（Affine Quantization）的核心机制是将浮点张量 $x$ 通过缩放因子（scale）$s$ 与零点偏移（zero point）$z$ 映射到整数网格，计算时再反量化回浮点：

```python
# 仿射均匀量化与反量化示意（lecture_10.py）
x = 5.2342
scale = 0.1
zero_point = 4

x_quant = round(x / scale) + zero_point   # 52 + 4 = 56（整数存储）
x_approx = (x_quant - zero_point) * scale # (56 - 4) * 0.1 = 5.2（反量化近似值，误差 -0.0342）
```

按介入阶段划分，量化分为两大路线：

- **量化感知训练（Quantization-Aware Training, QAT）**：在训练前向传播中插入「量化-反量化（Fake Quantize）」算子模拟舍入误差，利用直通估计器（STE）反传梯度，让权重在优化过程中主动适应低比特表示。优点是精度损失极小，缺点是需要极其昂贵的大规模重训或续训成本。
- **训练后量化（Post-Training Quantization, PTQ）**：直接基于已训练好的权重，仅用少量校准样本（Calibration Data）统计每层/每组张量的最优 `scale` 与 `zero_point`。成本极低，是生产部署的主流方案。

### 4.2 代表性 PTQ 算法：LLM.int8()、SmoothQuant、GPTQ 与 AWQ

1. **W8A8（权重与激活均 INT8）**：大模型在规模超过 ~6.7B 后，隐藏激活的少数特定通道会出现幅值远超常规的**系统性离群值（Outliers）**，导致朴素 INT8 量化崩溃。
   - **LLM.int8()**：将含离群值的少数激活特征列动态剥离，以 FP16 矩阵乘单独计算，其余 99.9% 通道走 INT8，最后相加。
   - **SmoothQuant**：利用乘法恒等变换 $Y = X W = (X \cdot \text{diag}(s)^{-1})(\text{diag}(s) \cdot W)$，将激活中的量化难度平滑迁移到分布相对均匀的权重上，实现硬件友好的全 INT8 推理。
2. **W4A16（仅权重 INT4/INT3 量化）**：正如第 2 节 Roofline 分析所指出的，Decode 阶段的瓶颈在于读取庞大的模型权重而非较小的激活张量，因此将权重压至 4-bit 或 3-bit、计算前在线反量化为 FP16/BF16（W4A16），即可几乎无损地获得接近 $4\times$ 的显存与带宽加速。
   - **GPTQ**（Frantar et al., 2022）：利用校准集计算权重损失曲面的二阶 **Hessian 矩阵**（$H = 2 X X^\top$），逐列对权重取整量化，并利用 Hessian 逆矩阵将当前列引入的量化误差最优地补偿到尚未量化的其余权重列上。
   - **AWQ（Activation-Aware Weight Quantization，Lin et al., 2023）**：核心洞见在于**并非所有权重同等重要——与高幅值激活通道相乘的那 $0.1\%\text{–}1\%$ 显著权重（Salient Weights）决定了量化后的模型质量**。直接将这 1% 权重保留为 FP16 会破坏硬件访存与计算的规整性（混合精度低效）；AWQ 巧妙地通过逐通道放缩（缩放因子 $\alpha$ 由输入激活的平均幅值决定），在量化前先放大显著权重通道的数值（反量化时对输入激活除以同等 $\alpha$），从而在**完全均匀的低比特整数格式（如 INT3/INT4）**下有效压低了显著权重的相对舍入误差。实测将 FP16 量化为 INT3 可带来 **$4\times$ 显存降低与 $3.2\times$ 推理加速**，且困惑度从朴素 RTN 的 $43.2$ 完美恢复至 $13.0$。

![AWQ 原理对比图：(a) 朴素 RTN INT3 量化导致困惑度暴涨至 43.2；(b) 依据激活幅值将 1% 显著权重保留为 FP16 可将困惑度恢复至 13.0，但混合精度硬件效率差；(c) AWQ 在量化前按激活均幅对权重通道缩放，在纯 INT3 硬件规整格式下同样取得 PPL 13.0](/assets/images/awq-schema.png)

### 4.3 结构化剪枝与蒸馏修复（Minitron）

与从零设计并预训练一个更小架构（**From-Scratch Recipe**：定义更快架构 $\to$ 从头训练）相比，**剪枝 + 蒸馏配方（Pruning & Distillation Recipe）** 往往具有数量级更高的算力性价比：

1. 定义目标更小/更快的架构约束；
2. 利用已有大模型权重进行**结构化裁剪（Structured Pruning）**并初始化小模型；
3. 利用原大模型作为教师，在少量数据上通过**知识蒸馏（Knowledge Distillation）**修复精度。

NVIDIA 的 **Minitron（2024）** 系统验证了这一工作流：仅需 1024 条校准样本，即可评估大模型中各层（Depth）、注意力头（Heads）与隐藏维度（Width）的重要性得分；移除最不重要的结构组件得到紧凑架构后，再使用原大模型进行轻量化蒸馏恢复。

![NVIDIA Minitron 结构化剪枝与知识蒸馏闭环：在校准集上评估层、注意力头与隐藏维重要性，迭代裁剪冗余维度后通过蒸馏修复精度](/assets/images/pruning-kd-loop.png)

实验结果显示，从训练了 $8\text{ T}$ tokens 的 **Nemotron-4 15B** 出发，经结构化剪枝与仅约 $0.1\text{ T}$ tokens 的蒸馏修复得到的 **Minitron 8B**，相比从头训练的 Nemotron-3 8B **训练成本降低了 $40\times$，而 MMLU 精度反而高出 $9\%$**，且进一步剪枝得到的 Minitron 4B 同样在同尺寸模型中表现领先。

![Minitron 8B / 4B 与主流小模型在训练 token 成本与 MMLU 精度上的对比：从 Nemotron-4 15B 剪枝蒸馏得到的 Minitron 8B 相比从头训练的 Nemotron-3 8B 成本低 40 倍、精度高 9%](/assets/images/pruning-kd.png)

---

## 5. 无损加速：投机采样（Speculative Decoding）与自草稿扩展

前述的架构改动、量化与剪枝都属于**有损捷径（Lossy Shortcuts）**——无论多么精细，都会改变模型的输出概率分布。有没有一种方法，**既能大幅突破 Decode 的串行带宽墙，又能从数学上保证输出序列严格服从原目标大模型的精确概率分布**？

答案正是借鉴计算机体系结构「分支预测 / 推测执行（Speculative Execution）」思想的 **投机采样（Speculative Decoding / Speculative Sampling）**（Leviathan et al., 2023；Chen et al., 2023）。

### 5.1 核心机制：利用「验证快于生成」的不对称性

回顾第 2 节的 Roofline 结论：在单请求或小批量 Decode 场景下，H100 的算术强度拐点高达 $295$，而生成 1 个 token 的算术强度接近 $1$。这意味着，**让目标大模型单次前向并行计算 $K+1$ 个候选 token 的 logits（类似小规模 Prefill），与它只计算 1 个 token 的耗几乎完全相同**——因为两种情况从 HBM 搬运一遍全量权重的带宽开销完全一致，多出来的 $K$ 倍浮点计算被原本闲置的 Tensor Core 免费吸收。

由此得出核心工程洞察：**检查（验证）远快于生成（Checking is faster than generation）**。投机采样利用这一不对称性构造了两阶段协同循环：

1. **草稿阶段（Drafting）**：使用一个极小、极快的**草稿模型（Draft Model）** $p(\cdot \mid \cdot)$，自回归地向前猜测 $K$ 个候选 token：$\tilde{x}_1, \tilde{x}_2, \dots, \tilde{x}_K$（例如 $K=4$）。
2. **并行验证与修正拒绝采样（Parallel Verification & Modified Rejection Sampling）**：将当前前缀拼接上 $K$ 个草稿 token，一次性送入庞大的**目标模型（Target Model）** $q(\cdot \mid \cdot)$，单次前向并行获得 $K+1$ 组精确概率分布：

   $$q(x \mid x_{\le n}),\quad q(x \mid x_{\le n}, \tilde{x}_1),\quad \dots,\quad q(x \mid x_{\le n}, \tilde{x}_1, \dots, \tilde{x}_K)$$

   随后从 $t=1$ 到 $K$ 逐一检验：
   - 采样随机数 $r \sim U[0, 1]$；
   - 若 $r < \min\left(1, \frac{q(\tilde{x}_t \mid \cdot)}{p(\tilde{x}_t \mid \cdot)}\right)$，则**接收** $\tilde{x}_t$ 并继续验证下一个位置；
   - 否则**拒绝** $\tilde{x}_t$，丢弃其后所有草稿，并立即从归一化残差分布 $(q(\cdot) - p(\cdot))_+$ 中重采样一个替换 token 作为本轮最终输出（退出检验循环）；
   - 如果全部 $K$ 个草稿均被接收，则可以直接利用目标模型已经顺带算出的第 $K+1$ 组分布 $q(x \mid x_{\le n}, \tilde{x}_{1:K})$ 额外免费采样 1 个 token！

> **符号约定说明**：本节正文与下方算法伪代码严格对齐 CS336 `lecture_10.py` 及 Chen et al. (2023) 的记号（草稿模型记为 $p$，目标模型记为 $q$）。注意 Leviathan et al. (2023) 论文采用了相反的字母命名（$p$ 表示目标模型，$q$ 表示草稿模型），两者数学本质完全一致。

![Speculative Sampling (SpS) 完整算法流程（Chen et al., 2023 Algorithm 2）：草稿模型 p 串行提议 K 步，目标模型 q 单次前向并行评估 K+1 组分布，随后执行修正拒绝采样](/assets/images/speculative-sampling-algorithm.png)

### 5.2 为什么它能严格保证无损精确采样？

与经典拒绝采样在被拒后需要无限循环重抽不同，投机采样的**修正拒绝采样（Modified Rejection Sampling）**保证每轮必然前进至少 $1$ 个、最多 $K+1$ 个 token，且每个位置的边际输出分布与直接从目标模型 $q$ 采样**数学上完全等价**。

先看讲义中给出的二元词表 $\mathcal{V} = \{A, B\}$ 直观验证：

- 设目标模型概率为 $[q(A), q(B)]$，草稿模型概率为 $[p(A), p(B)]$，且不妨设 $p(A) > q(A)$（草稿过度采样了 $A$），则必然有 $p(B) < q(B)$（草稿欠采样了 $B$）。
- 残差概率向量 $\max(q - p, 0)$ 为 $[0,\, q(B) - p(B)]$，归一化后即为确定性分布 $[0, 1]$（即一旦触发拒绝重采样，100% 输出 $B$）。
- 计算投机采样最终输出 $A$ 与 $B$ 的总概率：
  - $P[\text{输出 } A] = p(A) \cdot \frac{q(A)}{p(A)} + 0 = q(A)$；
  - $P[\text{输出 } B] = p(B) \cdot 1 + p(A) \cdot \left(1 - \frac{q(A)}{p(A)}\right) \cdot 1 = p(B) + p(A) - q(A) = 1 - q(A) = q(B)$！

该结论可无缝推广至任意大小的词表 $\mathcal{V}$：记归一化残差分布为 $r(x) = \frac{\max(0,\, q(x) - p(x))}{\sum_{x'} \max(0,\, q(x') - p(x'))}$，其分母恰好等于草稿被拒绝的总概率 $P(\text{reject}) = 1 - \sum_{x'} \min(p(x'), q(x'))$，因此在全概率公式中分母精确抵消，恒有：

$$P(\text{输出 } x) = \min(p(x), q(x)) + \max(0, q(x) - p(x)) = q(x)$$

下面给出单步投机解码循环的完整可执行 PyTorch 参考实现：

```python
import torch

@torch.no_grad()
def speculative_decoding_step(
    prefix_ids: torch.Tensor,      # (1, S)
    draft_model,
    target_model,
    K: int = 4,
    temperature: float = 1.0,
) -> torch.Tensor:
    """执行一轮投机采样（返回本轮新追加的 1 到 K+1 个 token）。"""
    cur_ids = prefix_ids
    draft_tokens = []
    draft_probs = []

    # 1. 草稿模型自回归生成 K 个候选 token
    for _ in range(K):
        logits_p = draft_model(cur_ids).logits[:, -1, :] / temperature
        probs_p = torch.softmax(logits_p, dim=-1)               # (1, V)
        tok = torch.multinomial(probs_p, num_samples=1)         # (1, 1)
        draft_tokens.append(tok)
        draft_probs.append(probs_p)
        cur_ids = torch.cat([cur_ids, tok], dim=-1)

    # 2. 目标模型单次前向并行评估 K+1 个位置的分布
    target_logits = target_model(cur_ids).logits[:, -(K + 1):, :] / temperature
    target_probs = torch.softmax(target_logits, dim=-1)         # (1, K+1, V)

    # 3. 逐位置执行修正拒绝采样
    accepted = []
    for t in range(K):
        x_t = draft_tokens[t]                                   # (1, 1)
        p_t = draft_probs[t]                                    # (1, V)
        q_t = target_probs[:, t, :]                             # (1, V)

        p_val = p_t.gather(-1, x_t)
        q_val = q_t.gather(-1, x_t)
        accept_prob = torch.clamp(q_val / p_val.clamp_min(1e-12), max=1.0)

        if torch.rand_like(accept_prob) < accept_prob:
            accepted.append(x_t)
        else:
            # 从归一化残差分布 (q_t - p_t)_+ 重采样修正 token 并终止本轮
            residual = torch.clamp(q_t - p_t, min=0.0)
            residual = residual / residual.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            corr_tok = torch.multinomial(residual, num_samples=1)
            accepted.append(corr_tok)
            return torch.cat(accepted, dim=-1)

    # 4. 全部 K 个草稿均被接收，顺带从第 K+1 组目标分布采样 1 个奖励 token
    bonus_tok = torch.multinomial(target_probs[:, K, :], num_samples=1)
    accepted.append(bonus_tok)
    return torch.cat(accepted, dim=-1)
```

### 5.3 实测收益与前沿自草稿机制（Medusa & EAGLE）

在 DeepMind Chinchilla 70B（配 4B 草稿模型，$B=1, K=4$）的经典基准测试中，投机采样在不改变任务指标的前提下取得了 **$1.92\times\text{–}2.46\times$ 的无损端到端加速**——在结构化程度更高的代码生成任务（HumanEval）上接受率更高、加速比也更显著：

![Chinchilla 70B 在 XSum 与 HumanEval 上的投机采样性能对比（B=1, K=4）：XSum 提速 1.92×–2.01×，HumanEval 提速 2.46×，且任务精度与标准自回归采样在统计误差内一致](/assets/images/speculative-sampling-results.png)

进一步分析草稿步数 $K$ 的权衡曲线可以看到：随着 $K$ 增大，单轮总耗时几乎呈线性上升（每增加 1 步草稿约增加 $2\text{ ms}$），而平均接收率逐步下降。在熵较高的摘要任务（XSum）上最优 $K \approx 3$，而在确定性更强的代码生成（HumanEval）上即使 $K=7$ 仍能持续降低总延迟：

![不同草稿步数 K 下的 128-token 平均采样总耗时（左）、平均接受率（中）与单轮循环耗时（右）](/assets/images/speculative-sampling-stats.png)

在工程实践中，典型的目标/草稿配对如 **70B + 8B** 或 **8B + 1B**，且通常会用目标模型对草稿模型进行在线或离线蒸馏以拉高分布重合度。然而，维护一个独立的草稿小模型不仅增加了部署与显存管理复杂度，还要求两者共享完全相同的词表。为此，学术界与工业界发展出**基于目标模型内部特征的轻量草稿头架构**：

- **Medusa（Cai et al., 2024）**：直接在目标模型顶层隐藏状态 $f_t$ 后并行挂载多个轻量化预测头（Medusa Heads），一步并行预测未来 $t+2, t+3, \dots$ 多个位置的候选 token，并利用树状注意力掩码（Tree Attention）一次验证多条候选分支。缺点是各 Medusa 头彼此独立预测，忽略了未来 token 之间的条件依赖。
- **EAGLE / EAGLE-2 / EAGLE-3（Li et al., 2024–2025）**：指出在 token 层面做自回归草稿不确定性过高，改为让一个极轻量（仅单层 Transformer）的自回归草稿头**同时接收目标模型倒数第二层的高层特征 $f_{t-1}$ 与已采样 token $t_k$ 的嵌入**，自回归地预测下一位置的连续特征 $f_t$，再复用目标模型冻结的 LM Head 映射出词表概率。后续的 **EAGLE-2** 引入基于置信度的动态草稿树结构，**EAGLE-3** 则融合目标模型的多层中间特征直接预测 token，将无损加速比进一步推高至 $3\times\text{–}5\times$。

![四大草稿生成范式对比：传统小模型 Speculative Sampling、无训练 Jacobi Lookahead、并行多头 Medusa 与融合目标高层特征的自回归 EAGLE](/assets/images/medusa-eagle.png)

---

## 6. 动态在线负载的服务系统优化

即使单卡算子与模型架构已经高度优化，将模型部署到真实在线生产环境时，服务系统仍面临三个远比离线训练棘手的动态难题：

1. **异步到达与完成**：请求随机抵达且输出长度事先未知，等待凑齐固定批次会严重拖慢早到请求的延迟；
2. **共享前缀广泛存在**：大量请求共享相同的长系统提示词（System Prompt）、Few-Shot 示例、工具定义或同一问题的多路采样前缀；
3. **序列长度高度参差**：一个批次中各请求长度各异，若采用训练期的统一 Padding 填零，会产生巨大的无效计算与显存浪费。

### 6.1 连续批处理与选择性批处理（Orca）

传统静态批处理（Static / Request-Level Batching）必须等待整个批次中最长的一条请求生成 `<EOS>` 后，才能释放整批资源并接收下一批新请求；在这期间，已提前完成的请求槽位持续空转，新到达的请求则被迫在队列中干等。

**Orca（Yu et al., OSDI 2022）** 提出两项奠基性的服务系统机制解决了这一问题：

1. **迭代级调度（Iteration-Level Scheduling / Continuous Batching）**：调度粒度从「整个请求」细化到「单次前向迭代（1 个 token）」。每完成 1 步解码，调度器立刻将刚刚输出 `<EOS>` 的请求移出当前批次，并在下一步直接把排队中的新请求无缝补入空位，彻底消除长尾空转。
2. **选择性批处理（Selective Batching）**：面对同一批次内各请求长度不一致的参差张量（例如三个序列的形状分别为 $[3, H], [9, H], [5, H]$）：
   - **非 Attention 层**（Linear 投影、SwiGLU MLP、RMSNorm、残差连接）均是严格逐 token 独立运算的，因此直接沿 token 维将所有序列**无填充拼接（Flattened / Ragged Tensor）**为 $[3+9+5, H] = [17, H]$，作为单一密集 GEMM 执行，零 Padding 浪费；
   - **Attention 层**则按各自序列边界与对应的历史 KV Cache 分别计算（结合变长 FlashAttention / PagedAttention 核函数），随后再拼接进入下一非 Attention 模块。

### 6.2 PagedAttention（vLLM）与 RadixAttention（SGLang）

在迭代级批处理将 GPU 算力利用率拉高之后，**KV Cache 的动态显存管理**立刻成为限制最大并发批大小 $B$ 的头号瓶颈。

#### 传统连续内存预分配的碎片灾难

在早期推理系统中，每当一条新请求到达，系统必须为其在显存中预留一块**连续的**、大小足以容纳最大可能长度（`max_seq_len`，如 2048 或 32768）的 KV Cache 缓冲区。由于输出长度事先不可预测，这种静态连续分配会同时引发三类严重浪费（vLLM 论文实测显示实际有效 KV 显存利用率往往不足 $20\%\text{–}38\%$）：

- **内部碎片（Internal Fragmentation）**：实际生成长度远短于预留的 `max_seq_len`，大量预留显存从未被写入；
- **保留浪费（Reservation Waste）**：即便最终会写满，在生成早期尚未用到的未来槽位也长期被锁死，无法借给其他并发请求；
- **外部碎片（External Fragmentation）**：不同长度的请求反复申请与释放后，空闲显存被切割成零散空洞，无法满足新请求的连续分配需求。

![传统连续 KV Cache 分配导致的显存碎片剖析：保留区（Reserved）、内部碎片（Internal fragmentation）与外部碎片（External fragmentation）占据了绝大部分显存](/assets/images/paged-attention-fragmentation.png)

#### PagedAttention：操作系统虚拟内存分页在 LLM 中的映射

**vLLM（Kwon et al., SOSP 2023）** 借鉴操作系统虚拟内存的分页机制（Virtual Memory Paging），提出 **PagedAttention**：

- 将每条序列的 KV Cache 切分为固定 token 数量的逻辑块（**KV Blocks**，例如每块存 $B_{\text{blk}} = 16$ 个 token 的 K/V）；
- 通过每个请求专属的**块表（Block Table）**，将逻辑上连续的 KV 块映射到显存中**物理上完全非连续**的物理块（Physical KV Blocks）；
- 物理块按需动态分配——仅当当前末尾块写满时才向空闲块池申请下一块。由此彻底消除了外部碎片与提前预留浪费，内部碎片被严格限制在每条序列的最后 1 个未满块中（平均浪费不足半个块，总显存浪费降至 **$4\%$ 以下**）。

![PagedAttention 块级切分示意：序列的 KV Cache 被离散化为固定 token 长度的独立块，无需在物理显存中连续排列](/assets/images/paged-attention-blocks.png)

![PagedAttention 的逻辑块到物理块映射（Block Table）：两条独立请求（Request A 与 Request B）各自的逻辑 KV 序列被透明映射到共享物理显存池中的非连续物理块](/assets/images/paged-attention-logical.png)

#### 块级前缀共享与写时复制（Copy-on-Write）

虚拟分页的另一项巨大红利是天然支持零拷贝的**块级 KV 共享**：

- **跨请求系统提示词共享**：多个用户请求共享同一段长系统提示词或文档前缀时，其逻辑块表的前若干项直接指向**相同的物理 KV 块**（通过引用计数 `ref_count` 管理），无需重复计算 Prefill，也不重复占用显存；
- **单请求多路并行采样（Parallel Sampling / Beam Search）**：在代码生成（Best-of-$N$）或强化学习 Rollout 场景中，同一条提示词并行生成 $N$ 条回复。所有样本共享前缀对应的物理块；当某条分支需要向最后一个共享块追加各自不同的新 token 时，触发操作系统经典的 **写时复制（Copy-on-Write, CoW）**——仅复制那 1 个物理块并将原块引用计数减 1，其余前缀块继续零拷贝共享。

![PagedAttention 支持的多类前缀共享模式：共享系统提示词、同一请求的多样本并行采样以及束搜索（Beam Search）树状分支共享](/assets/images/paged-attention-sharing.png)

![并行采样场景下的写时复制（Copy-on-Write）机制：两条生成分支共享前序物理块（引用计数 ref count = 2），在分叉写入最新块时仅拷贝末尾物理块](/assets/images/paged-attention-parallel.png)

在底层工程实现上，vLLM 还结合了多项关键系统优化以消除非计算开销：
- 定制融合内核（Fused Kernel），将「按块表索引读取非连续物理块」与「注意力点积/Softmax 聚合」融合在同一 GPU Kernel 中；
- 集成 **FlashAttention** 与面向长序列 Decode 并行化的 **FlashDecoding**（沿 KV 序列长度维切分并并行归约，解决小批量长上下文下 SM 占用率不足的问题）；
- 使用 **CUDA Graphs** 捕获固定形状的 Decode 计算图，消除 Python 调度与大量微小 Kernel Launch 带来的 CPU 端延迟瓶颈。

#### RadixAttention（SGLang）

针对多轮对话、树状思维链与 Agentic 工作流中更为复杂的**跨请求自动前缀复用**，**SGLang（Zheng et al., 2024）** 提出了 **RadixAttention**：推理引擎不再在请求结束后立即丢弃其 KV 块，而是将所有已计算的 KV 缓存组织在一棵**基数树（Radix Tree，即压缩前缀树）**中。新请求到达时自动在树上做最长前缀匹配，直接复用命中的历史 KV 块；当显存吃紧时，按 **LRU（最近最少使用）** 策略从叶节点开始逐出冷门缓存块，同时调度器优先将共享相同树前缀的请求聚拢执行，显著提升缓存命中率。

### 6.3 现代生产调度前沿：Chunked Prefill 与 Prefill-Decode 分离

在 Continuous Batching 与 PagedAttention 之后，高并发长上下文生产集群的调度演进进一步聚焦于解决 **Prefill 与 Decode 相互干扰（Interference）** 的核心矛盾：

1. **分块预填充（Chunked Prefill，如 Sarathi-Serve / vLLM V1）**：
   - **痛点**：当一个 $32\text{K}$ token 的长 Prompt 进入系统执行完整 Prefill 时，会独占 GPU 数百毫秒，导致同卡上正在流畅输出的几十条 Decode 请求瞬间卡顿（ITL 尖刺），同时若仅跑 Decode 批又会浪费大量空闲算力。
   - **解法**：设定每步前向的最大 token 预算（如 `max_num_batched_tokens = 2048`），将长 Prompt 切分为若干固定长度的 chunk，在每个迭代步中**将 1 个 Prefill chunk 与所有活跃请求的 Decode token（每请求 1 token）混排打包进同一个前向批次**。这一「搭便车（Piggybacking）」策略既把长 Prefill 的延迟平滑分散、消除了 Decode 卡顿，又让原本带宽受限的 Decode 权重读取顺带服务了计算密集型的 Prefill chunk，显著提升整体算力利用率。
2. **Prefill-Decode 分离（PD Disaggregation，如 DistServe / Splitwise / Mooncake）**：
   - **痛点**：Prefill（Compute-Bound，追求低 TTFT，适合高张量并行度与小并发）与 Decode（Memory-Bandwidth-Bound，追求低 TPOT 与高吞吐，适合大并发与更大 KV 池）对硬件算力/带宽配比与并行策略的需求存在本质冲突。共置部署（Colocation）在严格的双 SLO 约束下不可避免地牺牲 Goodput。
   - **解法**：将集群在逻辑和物理上划分为专门的 **Prefill 实例池** 与 **Decode 实例池**。请求先在 Prefill 节点完成提示词编码与首字生成，随后通过高速互联（NVLink / InfiniBand RDMA，支持逐层流水线异步传输）将生成好的 KV Cache 迁移至 Decode 节点接管后续自回归生成。PD 分离彻底解耦了 TTFT 与 TPOT 的干扰，允许针对两类阶段分别配置最优的并行切分策略甚至异构硬件选型，大幅提升满足 SLO 约束的集群 **Goodput**。

---

## 7. 本讲核心脉络总结

| 优化维度 | 代表技术 | 优化的本质物理量 | 是否有损？ |
| :--- | :--- | :--- | :---: |
| **架构级 KV 压缩** | GQA、MLA（+ Decoupled RoPE）、CLA、Sliding Window / Hybrid、DeepSeek-V4（CSA/DSA/HCA）、SSM/线性注意力 | 降低单 token KV Cache 维度 $KH$、跨层复用或截断序列依赖 $S$，直接缓解 Decode HBM 容量与带宽墙 | 需重新训练/微调（精度可持平甚至超越） |
| **压缩与精简** | FP8 / INT8（LLM.int8()、SmoothQuant）、W4A16（GPTQ、AWQ）、NVFP4、结构化剪枝 + 蒸馏（Minitron） | 缩小单权重比特宽度（$2\text{B} \to 1\text{B} / 0.5\text{B}$）或减少参数量 $\Psi$，成倍降低每步权重搬运字节数 | 有损（精细算法可逼近无损） |
| **无损投机加速** | Speculative Decoding、Medusa、EAGLE / EAGLE-2 / EAGLE-3 | 利用「并行验证 $K$ token $\approx$ 生成 $1$ token 耗时」的不对称性，将闲置 Tensor Core 转化为串行步数缩减 | **严格无损**（数学保证目标分布不变） |
| **动态服务系统** | Continuous Batching（Orca）、PagedAttention（vLLM）、RadixAttention（SGLang）、Chunked Prefill、PD Disaggregation | 消除静态 Padding 与显存碎片、实现块级前缀共享与 CoW、解耦 Prefill/Decode 干扰以最大化 SLO Goodput | **严格无损** |
