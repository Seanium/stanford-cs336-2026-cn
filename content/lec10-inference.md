大语言模型的训练是一次性成本，而推理（Inference）则会在实际部署、离线评测与强化学习采样中反复执行无数次。本讲从硬件的**算术强度（Arithmetic Intensity）**与 **Roofline 模型**出发，揭示为何推理的 Prefill 阶段处于计算受限（Compute-bound）而 Decode 阶段处于显存带宽受限（Memory-bound），进而系统梳理降低 KV Cache 占用、模型量化与剪枝、无损加速的**投机采样（Speculative Sampling）**，以及面向动态在线流量的 **Continuous Batching** 与 **PagedAttention** 系统优化技术。

![推理系统全景与核心组件架构示意图](/assets/images/inference-schema.png)

---

## 理解推理工作负载（Understanding the Inference Workload）

### 应用场景、规模与行业生态

大模型推理广泛出现在三类核心工作负载中：

1. **实际生产应用**：聊天机器人（Chatbots）、代码补全（Code completion）、智能体（Agents）以及批量离线数据处理（Batch data processing）。
2. **模型评测（Model evaluation）**：例如在指令遵循、推理与编程基准上对模型进行大规模采样评测。
3. **强化学习（Reinforcement learning）**：每次策略更新前都需要对同一提示采样生成大量候选响应，再由奖励函数或验证器打分。

**为何推理效率至关重要？** 因为预训练是一次性成本，而推理成本会随调用量持续放大：

- 据报道，OpenAI 每日处理的推理 token 量高达约 **8.6T tokens/天**（[相关报道](https://www.pymnts.com/artificial-intelligence-2/2025/openai-bests-google-in-race-for-consumer-ai-token-consumption/)）。
- 作为对照，DeepSeek-V4 整个预训练过程也仅使用了 **32T tokens**（[DeepSeek-V4 技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf)）——这意味着头部推理平台仅需数天即可消耗相当于一次旗舰级预训练的 token 总量。

进一步从工作负载特征来看：
- **聊天机器人**：绝大多数输出的 token 直接面向人类阅读，因此端到端体验受人类阅读速率与交互延迟约束。
- **智能体（Agents）**：典型流程为 `query → 内部推理与工具调用轨迹（internal trace）→ 面向人类的最终输出`。由于内部推理轨迹不断拉长，生成的 token 数量几乎可以无界增长。
- **每生成一个 token 都对应实打实的算力与显存带宽开销**。

因此，推理服务对于任何拥有 AI 产品或基础设施平台的团队都至关重要：
- **闭源模型服务商**：OpenAI、Anthropic、Google 等。
- **开源权重托管服务商**：Together、Fireworks、Baseten、DeepInfra、Groq、Cerebras 等。

主流开源推理引擎与核心技术栈包括：
- **vLLM**：源自 UC Berkeley，率先提出 **PagedAttention**，目前是通用 GPU 服务部署的默认标杆引擎（[GitHub](https://github.com/vllm-project/vllm)）。
- **SGLang**：源自 UC Berkeley，率先提出 **RadixAttention**，在多轮对话与 Agent 等前缀高度复用的工作负载中表现尤为突出（[项目主页](https://sgl-project.github.io/)）。
- **TensorRT-LLM**：由 NVIDIA 推出，针对 NVIDIA GPU 底层硬件与算子做了深度优化（[官方文档](https://nvidia.github.io/TensorRT-LLM/overview.html)）。
- **llama.cpp**：纯 C++ 实现，支持 CPU 推理及本地端侧部署（[GitHub](https://github.com/ggml-org/llama.cpp)）。

### 推理性能核心指标与训练的本质差异

衡量推理系统“有多快”通常使用三个核心指标：

- **首字延迟（Time-to-First-Token, TTFT）**：从用户发送请求到看到第一个输出 token 之间的等待时间，直接决定交互式应用的响应手感。
- **每 Token 延迟（Latency / TPOT, seconds/token）**：对于**单个请求**，生成后续每个 token 所需的平均时间，决定流式输出的阅读流畅度。
- **吞吐量（Throughput, tokens/second）**：整个系统在**多并发请求**下每秒共能产出的总 token 数，决定离线批处理成本与集群单位算力产出。

**是什么决定了训练与推理在硬件效率上的根本差异？**
- **监督训练（Training）**：所有输入与目标 token 均已预先给定，可以沿序列长度（Sequence）维度高度并行地执行大规模矩阵乘法（GEMM），轻松打满 GPU Tensor Core。
- **自回归推理（Inference）**：必须逐 token 顺序生成，无法跨未来的生成步并行，导致每一步能参与计算的有效矩阵规模极小，极难充分利用芯片的峰值算力。

---

### Transformer 张量维度符号回顾

沿用 Google JAX Scaling Book（[Scaling Book: Transformers](https://jax-ml.github.io/scaling-book/transformers/)）中类似 `einops` 的记号体系来追踪矩阵维度与收缩关系：

- 单个字母代表张量维度及其长度：`B`（批大小 Batch）、`T`（当前生成/前向步的序列长度）、`D`（模型隐藏维度 Model dim）、`H`（单头维度 Head dim）。
- **示例 1**：$B T \color{red}{D} \times \color{red}{D} H \to B T H$。
  - **收缩维（Contracting dimension，红色）**：同时出现在两个操作数中，并在乘加求和后从输出张量中消失（如 $D$）。
  - **常规维（Regular dimension）**：仅出现在其中一个操作数中，并保留在输出张量中（如 $B, T, H$）。
- **示例 2**：$\color{blue}{B}\color{red}{D} \times \color{blue}{B}\color{red}{D} \to B$。
  - **批处理维（Batching dimension，蓝色）**：同时出现在两个操作数中，并最终保留在结果中（代表对 $B$ 个独立样本并行执行向量内积）。

![Transformer 各层结构与张量维度流转图解（源自 JAX Scaling Book）](https://jax-ml.github.io/scaling-book/assets/img/transformer-diagram.png)

本讲统一的维度约定如下：
- $F = 4D$（标准 MLP 上投影维度为模型维度的 4 倍，注：SwiGLU 实践中常取略小于 $4D$ 如 $8D/3$ 对齐值，推导中以符号 $F$ 表示）。
- $D = N \cdot H$（模型隐藏维拆分为 $N$ 个 Query 注意力头）。
- $N = K \cdot G$（在 GQA 中，将 $N$ 个 Query 头划分为 $K$ 组，每组 $G$ 个 Query 头共享 1 个 K/V 头）。
- $S$ 与 $T$：训练阶段通常基于 $S$ 个上下文 token 并行预测 $T$ 个 token（$S = T$）；推理阶段则将条件上下文长度记为 $S$，当前步待计算的 token 数记为 $T$。

---

### 算术强度（Arithmetic Intensity）回顾

考虑一次最基础的矩阵乘法 $Y = X W$，其中输入 $X \in \mathbb{R}^{B \times D}$，权重 $W \in \mathbb{R}^{D \times F}$（直观上对应批大小 $B$、隐藏维 $D$ 与 MLP 上投影维 $F$）。

在 **BF16（每个元素占 2 字节）** 精度下，对这次矩阵乘法的计算量（FLOPs）与 HBM 访存字节数（Bytes）进行严格核算：

1. 从 HBM 读取 $X$（形状 $B \times D$）：传输 $2BD$ 字节。
2. 从 HBM 读取 $W$（形状 $D \times F$）：传输 $2DF$ 字节。
3. 执行计算 $Y = X W$：共 $2BDF$ 次浮点运算（FLOPs）。
4. 将结果 $Y$（形状 $B \times F$）写回 HBM：传输 $2BF$ 字节。

```python
flops = 2 * B * D * F
bytes_transferred = 2 * B * D + 2 * D * F + 2 * B * F
intensity = (flops / bytes_transferred).simplify()
# 假设 B << D, F，令 D = c*B, F = c*B 并取 c -> inf：
intensity_limit = intensity.subs(D, c * B).subs(F, c * B).limit(c, oo).simplify()
assert intensity_limit == B
```

**算术强度（Arithmetic Intensity）** 定义为“平均每传输 1 字节数据所执行的浮点运算次数”（FLOP/Byte）。推导可得：

$$
I = \frac{2BDF}{2BD + 2DF + 2BF} = \frac{BDF}{BD + DF + BF}
$$

当 $B \ll D, F$ 时，分母由 $DF$ 主导，从而算术强度近似等于批大小 $B$：

$$
I \approx \frac{BDF}{DF} = B
$$

以 **NVIDIA H100 SXM** 为例，计算其硬件临界算术强度（Accelerator Intensity / Roofline 拐点）：

```python
flops_per_second = 989e12      # H100 BF16 Tensor Core 峰值算力: 989 TFLOPS
memory_bandwidth = 3.35e12     # H100 HBM3 显存带宽: 3.35 TB/s
accelerator_intensity = flops_per_second / memory_bandwidth
assert round(accelerator_intensity) == 295
```

$$
I_{\text{H100}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ Byte/s}} \approx 295\text{ FLOP/Byte}
$$

由此得出 Roofline 核心判据：
- 若**计算算术强度 $>$ 硬件临界强度**（即 $B > 295$），算子处于**计算受限（Compute-bound）**状态（理想状态，能充分利用 Tensor Core）。
- 若**计算算术强度 $<$ 硬件临界强度**（即 $B < 295$），算子处于**访存受限（Memory-bound）**状态（Tensor Core 大量空转等待 HBM 数据读取）。

极端情况 $B = 1$（对应**矩阵-向量乘法**）：每读取整个 $D \times F$ 权重矩阵，仅执行 $2DF$ 次 FLOPs，算术强度退化为 $I \approx 1$——这正是单并发自回归推理的真实处境。

---

### 推理阶段的算术强度分析（Prefill vs Decode）

参考 [Scaling Book: Inference](https://jax-ml.github.io/scaling-book/inference/) 的分析框架，我们先看为何必须引入 KV Cache。

![朴素无缓存推理流程：每生成新 token 需重算整段前缀序列](https://jax-ml.github.io/scaling-book/assets/img/naive-inference-1400.webp)

**朴素推理（Naive inference）**：每次生成一个新 token，都将完整历史序列重新送入 Transformer 前向传播。单次前向复杂度为 $O(T^2)$，连续生成 $T$ 个 token 的总算力复杂度高达 $O(T^3)$。

观察到前缀的历史 Key 与 Value 向量在后续步中保持不变，大量计算完全可以跨步复用。

![引入 KV Cache 后的推理流程：历史键/值向量缓存在 HBM 中直接复用](https://jax-ml.github.io/scaling-book/assets/img/cached-inference-1400.webp)

**解决方案：在 HBM 中存储 KV Cache**。对于批内每个序列（$B$）、历史 token（$S$）、网络层（$L$）、KV 注意力头（$K$），均缓存一个 $H$ 维的 Key 向量与 Value 向量。

由此，一次推理请求被自然划分为两个特征截然不同的阶段：
1. **Prefill（预填充阶段）**：给定输入提示（Prompt），一次性并行将其编码为隐藏向量与初始 KV Cache（并行特性类似训练）。
2. **Generation / Decode（生成/解码阶段）**：自回归地逐个生成新响应 token（严格顺序执行）。

下面设历史上下文长度为 $S$，当前步待处理的 token 数为 $T$（稍后分别代入 Prefill 的 $T = S$ 与 Generation 的 $T = 1$），分别核算 **MLP 层** 与 **Attention 层** 的 FLOPs 与 HBM IO。

#### 1. MLP 层算术强度（以 SwiGLU 三矩阵乘法为例）

考虑包含 $W_{\text{up}} \in \mathbb{R}^{D \times F}$、$W_{\text{gate}} \in \mathbb{R}^{D \times F}$、$W_{\text{down}} \in \mathbb{R}^{F \times D}$ 的现代门控 MLP 层（BF16，2 字节/元素）：

1. 从 HBM 读取输入 $X$（$B \times T \times D$）：$2BTD$ 字节。
2. 从 HBM 读取权重 $W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$：$3 \times 2DF = 6DF$ 字节。
3. 计算 $U = X W_{\text{up}}$：$2BTDF$ FLOPs；写回 $U$（$B \times T \times F$）：$2BTF$ 字节。
4. 计算 $G = X W_{\text{gate}}$：$2BTDF$ FLOPs；写回 $G$（$B \times T \times F$）：$2BTF$ 字节。
5. 计算 $Y = (\text{GeLU}(G) \odot U) W_{\text{down}}$：$2BTDF$ FLOPs；写回 $Y$（$B \times T \times D$）：$2BTD$ 字节。

```python
flops = 6 * B * T * D * F
bytes_transferred = 4 * B * T * D + 4 * B * T * F + 6 * D * F
intensity = (flops / bytes_transferred).simplify()
# 假设 B*T << D, F，令 D = c*B*T, F = c*B*T 并取 c -> inf：
intensity_limit = intensity.subs(D, c * B * T).subs(F, c * B * T).limit(c, oo).simplify()
assert intensity_limit == B * T
```

可见 MLP 层的算术强度近似为 $I_{\text{MLP}} \approx B \cdot T$：
- **Prefill 阶段（$T = S$）**：$I_{\text{MLP}}^{\text{prefill}} \approx B \cdot S$。只要输入序列较长或批较大，非常容易超过 H100 的临界点 $295$，实现**计算受限**。
- **Generation 阶段（$T = 1$）**：$I_{\text{MLP}}^{\text{decode}} \approx B$。面临双重困境：每次仅生成 1 个 token（$T=1$），且批大小 $B$ 取决于实时并发请求数，在交互式场景中往往波动且难以维持在 $\ge 295$。

#### 2. Attention 层算术强度（以 FlashAttention 融合核函数为基准）

假设采用 FlashAttention 融合实现（不将 $S \times T$ 的注意力分数矩阵写回 HBM），历史长度 $S$，当前步处理长度 $T$（假设标准 MHA 令 $K=N$，即 $KH = NH = D$）：

1. 从 HBM 读取 $Q$（$B \times T \times D$）、$K$（$B \times S \times D$）、$V$（$B \times S \times D$）：$2BTD + 2BSD + 2BSD = 4BSD + 2BTD$ 字节。
2. 在片上 SRAM 计算注意力分数 $A = Q K^\top$：$2BSTD$ FLOPs。
3. 在片上 SRAM 计算 $Y = \text{softmax}(A) V$：$2BSTD$ FLOPs。
4. 将输出 $Y$（$B \times T \times D$）写回 HBM：$2BTD$ 字节。

```python
flops = 4 * B * S * T * D
bytes_transferred = 4 * B * S * D + 4 * B * T * D
intensity = (flops / bytes_transferred).simplify()
assert intensity == S * T / (S + T)

prefill_intensity = intensity.subs(T, S).simplify()
assert prefill_intensity == S / 2

generate_intensity = intensity.subs(T, 1).simplify()
assert generate_intensity < 1
```

对比两个阶段的 Attention 算术强度：
- **Prefill 阶段（$T = S$）**：$I_{\text{Attn}}^{\text{prefill}} = \frac{S^2}{2S} = \frac{S}{2}$。长序列下易于进入计算受限区。
- **Generation 阶段（$T = 1$）**：

$$
I_{\text{Attn}}^{\text{decode}} = \frac{S}{S + 1} < 1
$$

**关键洞察**：与 MLP 不同，Attention 层的算术强度公式中**完全不含 $B$**，因此**单纯增大 Batch Size 无法提升标准 MHA Attention 在 Decode 阶段的算术强度**！原因在于：
- 在 **MLP 层** 中，所有序列命中同一份模型权重矩阵（$W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$ 与 $B$ 无关），增大 $B$ 可以摊薄读取权重的访存开销。
- 在 **Attention 层** 中，每个序列拥有自己独立的 KV Cache 向量（$Q, K, V$ 全部随 $B$ 线性增长），读取新请求就必须额外读取对应的 KV Cache，无法跨请求共享读取。

**阶段特征总结**：
- **Prefill 是计算受限的（Compute-bound）**：MLP 强度 $\approx B \cdot S$，Attention 强度 $\approx S/2$。
- **Generation / Decode 是访存受限的（Memory-bound）**：MLP 强度 $\approx B$（依赖并发请求数），Attention 强度 $< 1$（仅靠批处理无法改善）。

---

### 吞吐量与延迟的定量建模（以 Llama 2 13B on H100 为例）

在已知推理整体处于**显存带宽受限**的前提下，我们可以构建解析性能模型，计算完美重叠计算与通信（忽略软件调度开销）时的理论延迟上限与吞吐上限。以下为讲义中的完整 SymPy/Python 核算代码：

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class TransformerPerformanceStats:
    """
    Transformer 推理性能统计：
    - num_params: 参数量
    - memory: 总显存访问量/占用量（参数 + KV Cache，字节）
    - latency: 单步生成延迟（秒/token）
    - throughput: 系统总吞吐量（tokens/秒）
    """
    num_params: int
    memory: int
    latency: float
    throughput: float

    def substitute(self, key, value):
        return TransformerPerformanceStats(
            self.num_params.subs(key, value).simplify(),
            self.memory.subs(key, value).simplify(),
            self.latency.subs(key, value).simplify(),
            self.throughput.subs(key, value).simplify(),
        )

def compute_transformer_performance_stats(config) -> TransformerPerformanceStats:
    # 模型参数量（Embedding/LM Head + SwiGLU MLP + Q/O + K/V 投影）
    num_params = 2 * V * D + D * F * 3 * L + (2 * D * N * H + 2 * D * K * H) * L

    # 模型权重显存占用（BF16 每参数 2 字节；推理无需优化器状态与梯度）
    parameter_size = 2 * num_params

    # 单条序列的 KV Cache 显存占用（S tokens, K 个 KV 头, H 头维, L 层, K+V 共 2 份, BF16 占 2 字节）
    kv_cache_size_per_seq = S * (K * H) * L * 2 * 2

    # 单步 Decode 需要从 HBM 读取的总字节数 = KV Cache + 全模型权重
    memory = B * kv_cache_size_per_seq + parameter_size

    # *延迟*由访存 IO 决定
    latency = memory / memory_bandwidth

    # *吞吐量*为延迟的倒数乘以并发批大小 B
    throughput = B / latency

    return TransformerPerformanceStats(
        num_params.subs(config).simplify(),
        memory.subs(config).simplify(),
        latency.subs(config).simplify(),
        throughput.subs(config).simplify(),
    )

def llama2_13b_config(args={}):
    return {
        S: 1024,   # 序列长度
        D: 5120,   # 模型维度
        F: 13824,  # FFN 维度
        N: 40,     # Query 头数
        K: 40,     # Key/Value 头数（标准 MHA）
        H: 128,    # 单头维度
        L: 40,     # 层数
        V: 32000,  # 词表大小
        memory_bandwidth: 3.35e12,  # H100 HBM3 带宽 (Bytes/s)
        **args
    }
```

将 Llama 2 13B 配置代入计算不同批大小（$B = 1, 64, 256$）下的精确性能表现（H100 显存容量 80 GB，带宽 3.35 TB/s）：

| 配置（MHA, $K=40, S=1024$） | 参数显存 (GB) | 单序列 KV (GB) | 总显存占用 (GB) | 是否适配单卡 80GB H100 | 理论延迟 TPOT (ms/token) | 理论吞吐量 (tokens/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B = 1`** | 26.03 | 0.839 | **26.87** | 是 | **8.02** | **124.68** |
| **`B = 64`** | 26.03 | 0.839 | **79.72** | 临界适配（余 0.28 GB） | **23.80** | **2,689.48** |
| **`B = 256`** | 26.03 | 0.839 | **240.78** | **否（OOM 超出 80 GB）** | 71.87 | 3,561.77 |

观察结果可以清晰看到增大 Batch Size $B$ 的双刃剑效应：
- **延迟恶化**：因为 KV Cache 占用随 $B$ 呈 $O(B)$ 线性膨胀，每步生成都需要读取更大的 KV Cache，使 TPOT 从 $8.02\text{ ms}$ 升至 $23.80\text{ ms}$。
- **吞吐量提升（但边际收益递减）**：因为读取固定模型权重（26.03 GB）的开销被摊分到 $B$ 个并发序列上。但当 $B$ 从 64 增至 256（增大 4 倍）时，KV Cache 已反超权重成为显存主体，吞吐量仅从 2,689 增至 3,562 tokens/s（仅提升 1.32×），且早已超出单卡 80 GB 显存容量。

由此形成了推理系统的核心权衡——**延迟与吞吐量的帕累托权衡（Latency-Throughput Tradeoff）**：
1. 较小的 Batch Size 带来**更优的单请求延迟**，但**吞吐量较低**。
2. 较大的 Batch Size 带来**更高的系统吞吐量**，但**单请求延迟变差**。

在集群扩展层面：
- **简单并行（数据并行 / 多副本）**：部署 $M$ 份独立模型副本，单请求延迟不变，总吞吐量直接提升 $M$ 倍。
- **高难度并行（模型与 KV Cache 切分）**：当单卡装不下模型权重或海量 KV Cache 时，需要对模型参数和 KV Cache 实施张量并行（TP）或流水线并行（PP）切分（详见 [Scaling Book: Inference](https://jax-ml.github.io/scaling-book/inference/)）。

此外，由于 **TTFT 本质上是 Prefill 耗时的函数**，而 Decode 阶段才是吞吐瓶颈，因此：
- **Prefill 阶段应采用较小的 Batch Size**，以降低排队与计算耗时，优化 **TTFT**；
- **Decode 阶段应采用较大的 Batch Size**，以摊薄权重读取开销，提升 **吞吐量**。

---

## 有损加速路径：模型瘦身与轻量化（Taking Shortcuts, Lossy）

核心目标：**在不明显损害模型精度的前提下，削减推理时的显存占用与计算量**。

### 1. 架构层面缩减 KV Cache

既然内存带宽与容量是推理的核心瓶颈，最直接的思路就是在模型架构上压缩 KV Cache 的体积。

#### 分组查询注意力（Grouped-Query Attention, GQA）

![MHA、GQA 与 MQA 架构对比示意图（源自 JAX Scaling Book）](https://jax-ml.github.io/scaling-book/assets/img/gmqa.png)

核心思想（[Ainslie et al., 2023](https://arxiv.org/pdf/2305.13245.pdf)）：保留 $N$ 个 Query 头，但仅设置 $K$ 个 Key/Value 头，使每组 $N/K$ 个 Query 头共享同一组 K/V 头：
- **多头注意力（MHA）**：$K = N$（每个 Query 头独享一组 K/V）。
- **多查询注意力（MQA）**：$K = 1$（所有 Query 头共享唯一一组 K/V）。
- **分组查询注意力（GQA）**：$1 < K < N$（在表达能力与 KV 压缩比之间取得平衡）。

![GQA 相比 MHA 与 MQA 的推理时间对比](/assets/images/gqa-speed.png)

**GQA 为何能同时改善延迟与吞吐量？** 因为它将 KV Cache 体积直接缩小了 **$N / K$ 倍**；在访存受限的 Decode 阶段，减少显存读取量即直接转化为执行加速与更大的可容纳批大小。

使用 `llama2_13b_config` 定量对比原始 MHA（$K=40$）与采用 1:5 分组比的 GQA（$K=8$）：

```python
# 原始 Llama 2 13B (MHA, K=40, B=64)
k40_b64 = compute_transformer_performance_stats(llama2_13b_config({K: 40, B: 64}))

# GQA 1:5 (K=8, B=64)
k8_b64 = compute_transformer_performance_stats(llama2_13b_config({K: 8, B: 64}))

# 显存释放后，进一步将 Batch Size 提升至 B=256
k8_b256 = compute_transformer_performance_stats(llama2_13b_config({K: 8, B: 256}))
```

| 配置对比 | 参数量 / 权重显存 | 单序列 KV ($S=1024$) | 总显存占用 (GB) | 理论延迟 TPOT (ms) | 理论吞吐量 (tokens/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`k40_b64` (MHA, B=64)** | 13.02B / 26.03 GB | 0.839 GB (800 MiB) | 79.72 GB | 23.80 ms | 2,689.48 |
| **`k8_b64` (GQA 1:5, B=64)** | 11.34B / 22.68 GB | **0.168 GB (160 MiB)** | **33.41 GB** | **9.97 ms** | **6,416.69** |
| **`k8_b256` (GQA 1:5, B=256)** | 11.34B / 22.68 GB | **0.168 GB (160 MiB)** | **65.63 GB** (< 80GB!) | 19.59 ms | **13,068.16** |

可以看到：切换至 `K=8` 后，`B=64` 的总显存骤降至 33.41 GB（相比 MHA `B=64` 延迟大幅降低且吞吐翻倍以上；若对比 `B=1` 则是用 1.95 ms 的微幅延迟增加换取超过 51 倍吞吐）；更关键的是，`B=256` 如今总显存仅 **65.63 GB**，完全塞入单卡 H100，吞吐量一举突破 **13,068 tokens/s**！

![GQA 与 MQA/MHA 在下游任务精度上的消融对比](/assets/images/gqa-accuracy.png)

实验表明，合理分组的 GQA（如 8 组）在保留 MQA 级推理速度的同时，精度几乎与完整 MHA 持平。

#### 多头潜在注意力（Multi-head Latent Attention, MLA）

![DeepSeek-V2 提出的 MLA 低秩键值联合压缩机制示意图](/assets/images/mla-schema.png)

出自 DeepSeek-V2（[DeepSeek-V2 论文](https://arxiv.org/abs/2405.04434)）：
- **常规注意力**：在 KV Cache 中直接存储完整的投影向量 $K = W_K h$、$V = W_V h$（共 $N \cdot H$ 维）。
- **MLA 核心思想**：不直接缓存高维 $K$ 与 $V$，而是仅缓存一个**低秩联合压缩潜在向量（Latent Vector）** $c = W_c h$（仅 $C$ 维），在需要计算注意力时再通过上投影矩阵映射回 $K = W_K c$、$V = W_V c$（工程上可将 $W_K, W_V$ 吸收进 $W_Q, W_O$）。
- **压缩规模**：DeepSeek-V2 将原本 $N \cdot H = 16384$ 的 KV 维数大幅压缩至 $C = 512$。
- **RoPE 兼容性细节**：由于旋转位置编码（RoPE）依赖于具体 token 位置且不可与低秩上投影矩阵交换合并，MLA 额外开辟了 **64 维** 专用于携带 RoPE 位置信息的解耦 Key（Decoupled RoPE Key），因此每个 token 实际仅需缓存 $512 + 64 = 576$ 维潜在向量。
- 由此带来的延迟与吞吐收益遵循与 GQA 相同的 KV Cache 缩减逻辑。

![MHA 与 GQA 精度对比（DeepSeek-V2 论文 Table 8）：MHA 精度优于 GQA](/assets/images/mla-accuracy.png)

![MLA 与 MHA 精度对比（DeepSeek-V2 论文 Table 9）：MLA 显存成本远低于 MHA，且精度甚至略优](/assets/images/mla-accuracy2.png)

#### 跨层注意力（Cross-Layer Attention, CLA）

![CLA 跨层共享 KV Cache 架构示意图](/assets/images/cla-diagram.png)

核心思想（[Brandon et al., 2024](https://arxiv.org/abs/2405.12981)）：正如 GQA 在同一层内跨越多个头共享 KV，**CLA 进一步跨越相邻网络层（Layers）共享 KV Cache**（例如让第 $l+1$ 层复用第 $l$ 层生成的 Key/Value）。

![CLA 在验证损失与 KV Cache 体积上的 Pareto 前沿改进结果](/assets/images/cla-results.png)

实验表明，CLA 在相同 KV Cache 预算下取得了更低的困惑度，实质性地外推了模型精度与推理延迟/吞吐之间的 Pareto 前沿。

#### 局部（滑动窗口）注意力（Local / Sliding Window Attention）

![Longformer 局部滑动窗口注意力与全局注意力组合模式](/assets/images/longformer-attention.png)

代表工作包括 Sparse Transformer（[Child et al., 2019](https://arxiv.org/pdf/1904.10509.pdf)）、Longformer（[Beltagy et al., 2020](https://arxiv.org/pdf/2004.05150.pdf)）与 Mistral 7B（[Jiang et al., 2023](https://arxiv.org/pdf/2310.06825.pdf)）：
- **核心思想**：语言建模中局部上下文最为关键，每个 token 仅关注固定窗口大小 $W$ 内的邻近 token。
- **感受野扩展**：随着层数 $L$ 堆叠，最顶层的有效感受野仍可覆盖 $L \times W$，随深度线性增长。
- **KV Cache 收益**：只需保存最近 $W$ 个 token 的滑动环缓冲区，**KV Cache 显存占用与总序列长度 $S$ 无关**（常数级 $O(W)$）！
- **精度问题与折中方案**：纯局部注意力在超长程依赖检索上仍会损失精度；工程上的标准解法是**将局部注意力层与全局注意力层交替堆叠（Hybrid Layers）**。

#### DeepSeek-V4 长上下文注意力（支持 1M 上下文）

![DeepSeek-V4 面向百万 token 上下文的稀疏与压缩注意力架构](/assets/images/deepseek-v4-attention.png)

DeepSeek-V4（[DeepSeek-V4 技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf)）通过多粒度稀疏与压缩机制支持高达 **1M tokens** 的上下文长度：
- **CSA（Compressed Sparse Attention）**：将每 $m$ 个连续 token 压缩为 1 个表征。
- **DSA（DeepSeek Sparse Attention）**：动态筛选相关性最高的前 $k$（top-$k$）个历史块参与精细注意力计算。
- **HCA（Heavily Compressed Attention）**：对更远期的上下文执行更高压缩比的重度压缩。

#### 非 Transformer 方向与其他架构思路总结

缩减推理 KV 瓶颈的架构演化可归纳为三条主线：
1. **低维化 KV Cache**：GQA、MLA、CLA（压缩每个 token 的 KV 存储维度）。
2. **截断化/稀疏化 KV Cache**：在部分或全部层采用局部滑动窗口注意力或动态稀疏检索（如 CSA/DSA）。
3. **非注意力 / 亚二次复杂度新架构**：线性注意力（Linear Attention）、状态空间模型（State-Space Models，如 **Mamba-2**、**GatedDeltaNet**，将历史状态压缩为固定大小的隐状态矩阵，推理内存严格 $O(1)$），以及扩散语言模型（Diffusion Models）。

---

### 2. 数值量化（Quantization）

**核心思想**：降低权重与（或）激活值的数值存储精度。由于 Decode 阶段受限于 HBM 带宽，降低每个参数占用的字节数能够直接减少每步生成的数据搬运量，从而同时提升延迟与吞吐量（同时需要严格控制量化带来的精度损失）。

**仿射量化（Affine Quantization）与反量化基本机制**：

```python
x = 5.2342
scale = 0.1
zero_point = 4

# 量化：浮点映射至低比特整数网格
x_quant = round(x / scale) + zero_point   # round(52.342) + 4 = 56
# 反量化：恢复为近似浮点值
x_approx = (x_quant - zero_point) * scale # (56 - 4) * 0.1 = 5.2
```

主流数据格式与特性对比（参考 [Baseten FP8 博客](https://www.baseten.co/blog/fp8-efficient-model-inference-with-8-bit-floating-point-numbers/) 与 [量化技术综述](https://apxml.com/posts/llm-quantization-techniques-explained)）：

![FP32、BF16 与 FP8 数值位宽分布对比](https://www.datocms-assets.com/104802/1709770809-twitter-post-20.png)

- **FP32（4 字节）**：训练阶段存储主权重（Master weights）与优化器状态所必需。
- **BF16（2 字节）**：当前 LLM 推理的默认基准精度。
- **FP8（1 字节）**：例如 H100 原生支持的 `E4M3` 格式（表示范围 $[-240, 240]$），保留了指数位，动态范围大于整数格式，在足够小心的前提下甚至可直接用于 FP8 训练（[FP8-LM 论文](https://arxiv.org/pdf/2310.18313)）。
- **INT8（1 字节）**：表示范围 $[-128, 127]$，硬件计算成本低于 FP8 但对动态范围较敏感，主要用于推理（[SmoothQuant / 8-bit 推理研究](https://arxiv.org/pdf/2303.17951)）。
- **INT4（0.5 字节）**：表示范围 $[-8, 7]$，访存压缩比高达 4×（相对 BF16），但直接均匀量化精度损失更大。

#### 两类量化范式：QAT vs PTQ

- **量化感知训练（Quantization-Aware Training, QAT）**：在训练前向传播中插入“伪量化-反量化（Fake Quantize-Dequantize）”节点模拟舍入误差，让权重在反向传播中学会适应低比特表示。优点是精度最优；缺点是需要昂贵的大规模重训。
- **训练后量化（Post-Training Quantization, PTQ）**：训练完成后再进行量化，成本极低。通常仅需少量校准样本前向跑一遍，统计各层或各张量的缩放因子 `scale` 与零点 `zero_point`。代表工作如 **GPTQ**（[Frantar et al., 2022](https://arxiv.org/abs/2210.17323)）：利用二阶海森矩阵（Hessian）信息，在逐列量化权重的同时更新剩余未量化权重，以补偿前面引入的量化误差。

#### 激活感知权重量化（Activation-Aware Weight Quantization, AWQ）

![AWQ 架构原理：依据激活幅值保护 0.1%–1% 显著权重通道](/assets/images/awq-schema.png)

来自 [Lin et al., 2023 (AWQ)](https://arxiv.org/abs/2306.00978) 的关键工程洞察：
- **核心观察**：大模型隐藏层的少数激活通道（Activation channels）数值幅值显著大于其余通道（离群特征）。
- **推论**：与这些大激活通道相乘的权重对最终输出误差的贡献极大，必须获得更高保护精度，而非所有权重一视同仁。
- **算法实现**：基于激活分布识别出最关键的 **0.1%–1% 显著权重（Salient weights）**——通过对其施加等价的通道尺度放缩（$s \cdot x$ 与 $W / s$），在不引入硬件低效的混合精度稀疏访存的前提下，大幅压低关键通道的量化误差。
- **实测收益**：将权重从 FP16 量化至 **INT3**，实现 **4× 显存降低** 与 **3.2× 推理加速**。

---

### 3. 模型剪枝与知识蒸馏（Model Pruning & Distillation）

![NVIDIA 剪枝与知识蒸馏迭代恢复闭环（Minitron 流程）](/assets/images/pruning-kd-loop.png)

**核心思想**：直接切除昂贵大模型中的冗余结构使其变小变快，随后用知识蒸馏修复性能损失。以 NVIDIA 提出的剪枝-蒸馏方案（[Muralidharan et al., 2024](https://arxiv.org/abs/2407.14679)）为例：

1. **重要性评估**：在仅包含 **1024 条样本** 的小型校准集上评估各 `{层（layer）、注意力头（head）、隐藏维度（hidden dimension）}` 的重要性得分。
2. **结构化裁剪**：直接移除重要性最低的层或通道，获得体积更小的紧凑模型。
3. **蒸馏修复（Distillation repair）**：以原始大模型为教师，对剪枝后的小模型进行短程知识蒸馏恢复精度。

![剪枝结合知识蒸馏在精度-速度曲线上超越从零训练小模型](/assets/images/pruning-kd.png)

#### 构建更小更快模型的两条技术路线对比

本节所探讨的有损优化技术可以总结为以下两条工程配方：

- **从零训练配方（From-scratch recipe）**：
  1. 定义推理更快的模型架构；
  2. 从随机初始化出发完整从零训练该架构。
- **剪枝/架构迁移 + 蒸馏配方（Distillation recipe）**：
  1. 定义推理更快的模型架构；
  2. 利用已有大模型的权重初始化新模型（即便两者架构并不完全相同）；
  3. 通过知识蒸馏（Distillation）修复新模型的能力。

---

## 有捷径但复核：投机采样（Speculative Sampling，无损加速）

回顾推理两阶段的算力不对称性：
- **Prefill（或批量验证）**：并行处理一段序列（计算受限），并且一次性给出序列中每个位置上的下一 token 概率分布。
- **Generation（自回归解码）**：逐个生成 token（访存受限）。

一句话总结核心直觉：**验证（Checking）远比生成（Generation）快得多**。

![投机采样算法流程图：草稿模型提议、目标模型并行评估与修正拒绝采样](/assets/images/speculative-sampling-algorithm.png)

**投机采样 / 投机解码（Speculative Sampling / Speculative Decoding）**（[Leviathan et al., 2022](https://arxiv.org/abs/2211.17192)；[Chen et al., 2023](https://arxiv.org/abs/2302.01318)；参见 [Google Research 博客](https://research.google/blog/looking-back-at-speculative-decoding/) 与 [演示动画](https://storage.googleapis.com/gweb-research2023-media/media/SpeculativeDecoding-1-Illustration.mp4)）：

1. 使用一个参数量极小、推理极快的**草稿模型（Draft model）$p$**，连续自回归草拟若干候选 token（例如 $\gamma = 4$ 个）。
2. 将前缀与这 $\gamma$ 个候选 token 拼接，交由**目标大模型（Target model）$q$** 进行**单次并行前向传播**（类似一次小长度 Prefill，一次访存读取即可同时算出所有位置的分布 $q$），依次核验每个候选 token。
3. **数学机制：基于提议分布 $p$ 与目标分布 $q$ 的修正拒绝采样（Modified Rejection Sampling）**。
   - 对当前草拟的 token $x \sim p(x)$，以概率 $\min\left(1, \frac{q(x)}{p(x)}\right)$ **接受（Accept）**；
   - 若被拒绝，**不会像传统拒绝采样那样无限循环重试**，而是从残差分布 $p_{\text{res}}(x) = \text{norm}(\max(0, q(x) - p(x)))$ 中直接采样一个替换 token 并终止本轮草拟验证（保证每一轮验证至少推进 1 个有效 token，至多推进 $\gamma + 1$ 个 token）。
4. **核心数学保证**：最终输出的每一 token 都**严格服从目标模型 $q$ 的精确分布（完全无损）**！

### 严格分布无损性的直观证明（二元词表 $\{A, B\}$ 示例）

假设词表仅包含两个元素 $\{A, B\}$：
- 目标模型分布为 $[q(A), q(B)]$，草稿模型分布为 $[p(A), p(B)]$；
- 不失一般性，假设草稿模型高估了 $A$：$p(A) > q(A)$，因此必然低估了 $B$：$p(B) < q(B)$；
- 残差分布 $\text{norm}(\max(0, q - p))$ 中，$A$ 的概率为 $0$，归一化后 $B$ 的概率为 $1$，即 $[0, 1]$。

分别计算该算法最终输出 $A$ 与 $B$ 的总概率：
- **输出 $A$ 的概率**：只有当草稿采样出 $A$ 且被接受时才可能输出 $A$（拒绝后残差采样到 $A$ 的概率为 0）：

$$
P(\text{输出 } A) = p(A) \cdot \frac{q(A)}{p(A)} + p(B) \cdot 1 \cdot 0 = q(A)
$$

- **输出 $B$ 的概率**：要么草稿采样出 $B$（因 $q(B) > p(B)$，接受率为 $\min(1, q(B)/p(B)) = 1$）；要么草稿采样出 $A$ 但被拒绝（概率 $1 - q(A)/p(A)$），随后从残差分布 $[0, 1]$ 中以概率 $1$ 采出 $B$：

$$
P(\text{输出 } B) = p(B) \cdot 1 + p(A) \cdot \left(1 - \frac{q(A)}{p(A)}\right) \cdot 1 = p(B) + p(A) - q(A) = 1 - q(A) = q(B)
$$

输出分布与目标模型 $q$ **毫厘不差**！

![投机采样在多类任务上的无损加速实测结果](/assets/images/speculative-sampling-results.png)

![投机采样的接受率与批处理加速统计曲线](/assets/images/speculative-sampling-stats.png)

### 工程配对与草稿模型演进（Medusa & EAGLE）

- **标准双模型配对**：例如用 **8B 草稿模型** 加速 **70B 目标模型**，或用 **1B 草稿模型** 加速 **8B 目标模型**；实践中往往通过知识蒸馏让草稿模型尽量贴近目标模型的输出分布以提高接受率。
- **单模型内部草拟演进**：
  - **Medusa**（[Cai et al., 2024](https://arxiv.org/abs/2401.10774)）：在目标模型顶层挂载多个轻量级解码头，单步并行预测未来多个位置，配合树状注意力（Tree Attention）一次验证多条候选分支。
  - **EAGLE**（[Li et al., 2024](https://arxiv.org/pdf/2401.15077)）：草稿头直接复用目标模型的高层特征表征（Hidden states），以极小参数量精确自回归预测下一特征/token，实现更高的接受率。

![Medusa 多头并行草拟与 EAGLE 特征级草拟及树状验证对比](/assets/images/medusa-eagle.png)

---

## 应对动态在线工作负载（Handling Dynamic Workloads）

在真实生产流量中，对多个序列做批处理（Batching）远比训练期棘手，面临三大挑战：
1. **请求异步到达**：用户请求随时抵达，让先到的请求干等后续请求凑满整批会严重恶化延迟。
2. **序列共享公共前缀**：例如统一的系统提示词（System prompts），或针对同一提示词采样多条回复（Best-of-N / 代码合成）。
3. **序列长度各不相同**：输入提示长度与输出生成长度均高度动态，传统基于 Padding 补齐的静态批处理会浪费大量算力与显存。

### 1. Continuous Batching（Orca：迭代级调度与选择性批处理）

出自 OSDI 2022 经典系统论文 **Orca**（[论文 PDF](https://www.usenix.org/system/files/osdi22-yu.pdf)，[演讲视频](https://www.youtube.com/watch?v=Ob9PPLxETYU)）。

![静态批处理下不同请求结束时间参差不齐导致的尾部空转（Padding 气泡）](https://images.ctfassets.net/xjan103pcp94/1LJioEsEdQQpDCxYNWirU6/82b9fbfc5b78b10c1d4508b60e72fdcf/cb_02_diagram-static-batching.png)

- **传统静态批处理的困境**：训练时数据是一个规整的 $(B \times S)$ 稠密矩形；但推理时请求到达与生成结束（遇到 EOS）的时刻参差不齐，形成锯齿状的**不规则数组（Ragged array）**，先结束的序列只能空转等待整批全部完成。
- **解法一：迭代级调度（Iteration-level Scheduling）**：调度粒度从“请求级”下沉至“单步 Decode 迭代级”。每完成 1 个 token 的前向步，已生成完毕的请求立即返回释放资源，新到达的请求在下一个 Decode step 即可立即插入当前活跃批次。
- **解法二：选择性批处理（Selective Batching）**：面对批次内各序列历史长度不一的问题（如形状分别为 `[3, H]`、`[9, H]`、`[5, H]`）：
  - **Attention 计算**：由于各序列长度与 KV Cache 相互独立，逐序列单独（或变长核函数）执行注意力计算。
  - **非 Attention 计算（Linear / MLP / LayerNorm）**：将所有序列沿 token 维度**直接拼接（Pack/Concatenate）** 为 `[3 + 9 + 5, H]` 的无 Padding 稠密矩阵，恢复高吞吐 GEMM 计算。

### 2. PagedAttention 与 vLLM 内存虚拟化

出自 **vLLM / PagedAttention** 论文（[Kwon et al., 2023](https://arxiv.org/pdf/2309.06180.pdf)）。

![传统连续内存预分配导致的内部碎片、外部碎片与预留浪费](/assets/images/paged-attention-fragmentation.png)

**传统静态预分配方案的缺陷**：请求一到达，就必须在显存中按系统配置的最大序列长度（`max_seq_len`）预先划拨一块连续内存存放其未来的 KV Cache。这会导致严重的显存浪费：
- **内部碎片（Internal fragmentation）**：模型往往远未达到最大长度就已生成结束，预留的尾部显存始终闲置且无法借给他人。
- **外部碎片（External fragmentation）**：不同请求的连续分配块释放后，块与块之间留下无法拼凑成大块连续空间的零碎空隙。
- **预留空间浪费**：为正在生成的长序列预留但尚未写入的部分占用大量宝贵 HBM（实际有效利用率常常不足 40%）。

![PagedAttention 将逻辑连续的 KV Cache 切分为物理非连续的固定大小块](/assets/images/paged-attention-blocks.png)

**解决方案：PagedAttention（借鉴操作系统虚拟内存分页机制）**：
- 将每个序列的逻辑 KV Cache 切分为固定大小的 **KV Blocks（物理页块）**，按需动态分配，允许在 HBM 物理地址上**非连续存储**，通过一张**块表（Block Table）** 维护逻辑块到物理块的映射，彻底消除外部碎片并将内部碎片限制在最后一个不满页的块内（< 4% 浪费）。

![两个并发请求通过块表共享前缀 KV 物理块示意](/assets/images/paged-attention-logical.png)

**块级共享与写时复制（Copy-on-Write, CoW）**：

![多样化的 KV Cache 跨序列共享模式：系统提示词与多路采样分支](/assets/images/paged-attention-sharing.png)

![并行采样（Parallel Sampling）中的前缀共享与块级写时复制机制](/assets/images/paged-attention-parallel.png)

借助块表映射与引用计数（Reference Count），vLLM 天然支持多种高价值 KV 共享场景：
- 跨请求共享相同的**系统提示词（System prompt）**；
- 面向代码合成、Best-of-N 等任务对同一提示**并行采样多条输出（Parallel sampling）** 或束搜索（Beam search）：所有分支共同指向相同的物理前缀块，仅当某分支在最后一个公共块追加各自不同的新 token 时，触发**块级写时复制（Copy-on-Write）**，极大压缩多分支推理显存。

**vLLM 的其他关键系统优化**：
- **定制融合内核（Fused Kernels）**：将非连续物理块的读取（Gather）与注意力算子直接融合，避免额外显存往返并减少 Kernel Launch 开销。
- **集成前沿底层算子**：结合 FlashAttention 与针对长上下文 Decode 并行化归约的 FlashDecoding。
- **CUDA Graphs**：预先捕获并固化整个前向计算图，消除 Python/CPU 侧逐层发射 CUDA Kernel 的调度延迟（在 Decode 这种轻量计算步中尤为关键）。

---

## 本讲核心要点总结

- **推理的核心地位**：不仅是终端应用与评测的基础设施，更在 RL 采样与 Agent 长思维链时代决定整体算力经济性。
- **与训练的根本分水岭**：训练是静态、计算受限的；推理则是高度**访存受限（Memory-bound）**与**动态变化（Dynamic）**的（Prefill 算术强度 $\Theta(BS)$，Decode MLP 强度 $\approx B$，Decode Attention 强度 $<1$）。
- **算法与架构级优化**：新注意力/序列架构（GQA、MLA、CLA、局部滑动窗口、DeepSeek-V4 CSA/DSA/HCA、SSM）、量化（FP8/INT8/INT4、GPTQ、AWQ）、结构化剪枝与知识蒸馏，以及无损的**投机采样（Speculative Sampling / Medusa / EAGLE）**。
- **操作系统级服务系统工程**：借用 OS 虚拟内存分页与多任务时间片调度的核心思想（**Continuous Batching**、**PagedAttention**、**CUDA Graphs**），高效驾驭并发、变长与共享前缀的在线流量。
- **未来潜力**：面向原生推理友好的新型模型架构（如亚二次复杂度线性模型、极低 KV 压缩比结构）仍具备巨大的优化空间。
