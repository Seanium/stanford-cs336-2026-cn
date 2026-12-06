本讲系统剖析大语言模型**推理**（Inference）的底层计算特征与全栈优化体系，完整对应 Stanford CS336（2026 春季）官方讲义源码 `lecture_10.py`。全讲从算术强度与显存带宽瓶颈的符号推导出发，量化拆解 Prefill 与 Generation 两阶段的延迟/吞吐权衡，进而依次覆盖有损加速（KV Cache 架构压缩、数值量化、剪枝与蒸馏）、无损加速（投机采样及其演进）以及面向动态在线流量的系统级优化（Continuous Batching 与 PagedAttention）。

![推理系统全景与核心组件架构示意图](/assets/images/inference-schema.png)

以下是讲义源码开篇定义的核心依赖、Transformer 形状符号（基于 SymPy 符号计算）与参考资料对象：

```python
from dataclasses import dataclass

from sympy import symbols, oo
from edtrace import text, link, image
from lecture_util import article_link
from references import Reference, gqa_2023, mla_2024, longformer_2020, sparse_transformer_2019, mistral_7b_2023, deepseek_v4_2026

# Define symbols corresponding to the shape of the Transformer model
B, S, T, D, F, N, K, H, L, V = symbols("B S T D F N K H L V", positive=True)
c = symbols("c", positive=True)  # Just a constant that helps with taking limits
memory_bandwidth = symbols("memory_bandwidth", positive=True)

scaling_book_transformers = Reference(title="Scaling book chapter on Transformers", url="https://jax-ml.github.io/scaling-book/transformers/")
scaling_book_inference = Reference(title="Scaling book chapter on inference", url="https://jax-ml.github.io/scaling-book/inference/")
```

---

## 理解推理工作负载（Understanding the Inference Workload）

### 推理的应用全景、生态与核心指标

推理在现代大模型生命周期中无处不在，主要出现在三类核心场景：

- **实际生产使用**（Actual use）：聊天机器人（Chatbots）、代码补全（Code completion）、智能体（Agents）以及大规模批量数据处理（Batch data processing）。
- **模型评测**（Model evaluation）：例如在指令遵循（Instruction following）等基准上对模型输出进行大规模采样评估。
- **强化学习**（Reinforcement learning）：在训练循环中反复采样生成大量候选响应，再交由奖励模型或规则验证器打分。

**为何效率**（Efficiency）**如此关键？** 训练是一次性固定成本，而推理会被重复执行无数次：

- OpenAI 每日处理约 **8.6T tokens**（[相关报道](https://www.pymnts.com/artificial-intelligence-2/2025/openai-bests-google-in-race-for-consumer-ai-token-consumption/)）。
- 作为对照，DeepSeek-V4 整个预训练过程消耗的语料总量为 **32T tokens**（[DeepSeek-V4 技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf)）。

进一步剖析不同应用形态下的 token 消耗特性：

- **聊天机器人**（Chatbots）：绝大多数生成的 token 面向人类阅读，人类阅读速度本身构成输出上限瓶颈。
- **智能体**（Agents）：遵循 `query → internal trace → output for human`（用户请求 → 内部推理与工具调用轨迹 → 面向人类的最终输出）链路，生成的内部轨迹 token 数量可以近乎无界地增长。
- **生成的 token 数量直接等价于消耗的算力成本**（Tokens generated = compute spent）。

因此，推理服务已成为所有 AI 产品与平台公司的核心竞争力：

- **闭源模型服务商**：OpenAI、Anthropic、Google 等。
- **开源权重托管服务商**：Together、Fireworks、Baseten、DeepInfra、Groq、Cerebras 等。

主流开源推理引擎与软件栈包括：

- **vLLM**：源自 UC Berkeley，率先提出 **PagedAttention**，生态成熟，是目前通用推理部署的默认首选（[GitHub](https://github.com/vllm-project/vllm)）。
- **SGLang**：源自 UC Berkeley，率先提出 **RadixAttention**，非常契合多轮交互与智能体工作负载（[项目主页](https://sgl-project.github.io/)）。
- **TensorRT-LLM**：由 NVIDIA 推出，针对 NVIDIA GPU 底层硬件做了深度算子与图级优化（[官方文档](https://nvidia.github.io/TensorRT-LLM/overview.html)）。
- **llama.cpp**：纯 C++ 实现，支持 CPU 推理，适合本地端侧运行（[GitHub](https://github.com/ggml-org/llama.cpp)）。

推理的体量极其庞大，必须将其做快。衡量推理“快”的核心指标有三项：

- **首字延迟**（Time-to-First-Token, TTFT）：用户在看到第一个生成 token 之前需要等待的时间（面向交互式应用）。
- **单请求延迟**（Latency，单位：`seconds/token`）：对于**单个请求**，逐个 token 出现的速度（面向交互式应用）。
- **系统吞吐量**（Throughput，单位：`tokens/second`）：在**大量并发请求**下，系统每秒合计产出的总 token 数（面向离线批处理与高并发服务）。

**是什么决定了效率的本质差异？**

- **监督训练**（Training）：输入序列的所有 token 均预先可见，可以沿序列长度维度高度并行化计算（在 Transformer 中体现为大规模矩阵乘法 GEMM）。
- **自回归推理**（Inference）：必须逐个 token 顺序生成，无法跨未来的生成步并行，因此极难充分榨干 GPU 的峰值计算算力。

---

### Transformer 张量维度与记号回顾

参考 Google JAX Scaling Book 的 Transformer 章节（[Scaling book chapter on Transformers](https://jax-ml.github.io/scaling-book/transformers/)），采用类似 `einops` 的简洁维度记号：

- 每个大写字母同时代表一个张量维度及其长度：`B`（批大小 Batch）、`T`（序列长度 Sequence）、`D`（模型隐藏维度 Model dim）、`H`（单头维度 Head dim）。
- **示例 1**：$BT\color{red}{D} \times \color{red}{D}H \to BTH$
  - **收缩维**（Contracting，红色）：同时出现在两个操作数中，并在乘加求和后从输出张量中消失。
  - **常规维**（Regular，黑色）：仅出现在其中一个操作数中，并保留在最终结果里。
- **示例 2**：$\color{blue}{B}\color{red}{D} \times \color{blue}{B}\color{red}{D} \to B$
  - **批处理维**（Batching，蓝色）：同时出现在两个操作数中，并且保留在最终结果里。

![Transformer 结构与张量维度流转图解（源自 JAX Scaling Book）](https://jax-ml.github.io/scaling-book/assets/img/transformer-diagram.png)

本讲统一沿用如下维度约定：

- $F = 4D$：标准 MLP 上投影将隐藏维扩展至模型维度的 4 倍。
- $D = NH$：模型隐藏维度切分为 $N$ 个注意力头，每头维度为 $H$。
- $N = KG$：在分组查询注意力（GQA）中，将 $N$ 个 Query 头划分为 $K$ 组，每组 $G$ 个头共享一组 Key/Value 头。
- $S = T$：在训练阶段，基于 $S$ 个输入 token 条件并行预测 $T$ 个输出 token。

---

### 算术强度（Arithmetic Intensity）回顾

考虑最基础的矩阵乘法场景：将矩阵 $X$（形状 $B \times D$）与权重矩阵 $W$（形状 $D \times F$）相乘。直观上，$B$ 对应批大小，$D$ 对应隐藏层维度，$F$ 对应 MLP 的上投影维度。

下面在 BF16 精度（每个元素占 2 字节）下，对 $Y = X W$ 的浮点运算量（FLOPs）与高带宽显存（HBM）读写字节数进行严格核算：

1. 从 HBM 读取 $X$（$B \times D$）：传输 $2BD$ 字节（BF16 占 2 字节/元素）。
2. 从 HBM 读取 $W$（$D \times F$）：传输 $2DF$ 字节。
3. 执行计算 $Y = X\,(B \times D) \mathbin{@} W\,(D \times F)$：消耗 $2BDF$ FLOPs。
4. 将 $Y$（$B \times F$）写回 HBM：传输 $2BF$ 字节。

对应源码实现与 SymPy 符号化简如下：

```python
flops = 0
bytes_transferred = 0

# Perform the operation
bytes_transferred += 2*B*D   # 2 bytes for bf16
bytes_transferred += 2*D*F
flops += 2*B*D*F
bytes_transferred += 2*B*F

assert flops == 2*B*D*F
assert bytes_transferred == 2*B*D + 2*D*F + 2*B*F

intensity = (flops / bytes_transferred).simplify()  # @inspect intensity

# Assuming B is much less than D and F, then we can simplify:
intensity = intensity.subs(D, c*B).subs(F, c*B).limit(c, oo).simplify()  # @inspect intensity
assert intensity == B

# Accelerator intensity of H100:
flops_per_second = 989e12
memory_bandwidth = 3.35e12
accelerator_intensity = flops_per_second / memory_bandwidth  # @inspect accelerator_intensity
assert round(accelerator_intensity) == 295
```

**算术强度**（Arithmetic Intensity）定义为平均每传输 1 字节数据所执行的浮点运算次数（我们希望它尽可能高）：

$$
I = \frac{\text{FLOPs}}{\text{Bytes}} = \frac{2BDF}{2BD + 2DF + 2BF} = \frac{BDF}{BD + DF + BF}
$$

当 $B \ll D, F$ 时（令 $D = cB, F = cB$ 并取极限 $c \to \infty$），分母由权重访存项 $DF$ 主导，算术强度化简为：

$$
\lim_{c \to \infty} \frac{B(cB)(cB)}{B(cB) + (cB)(cB) + B(cB)} = B
$$

对比 NVIDIA H100 的硬件临界算术强度（Accelerator Intensity）：

$$
I_{\text{H100}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ Byte/s}} \approx 295\text{ FLOP/Byte}
$$

据此得到 Roofline 瓶颈判据：

- 若计算算术强度 $>$ 硬件临界强度，则处于**计算受限**（Compute-bound）状态（理想状态，算力得以充分利用）。
- 若计算算术强度 $<$ 硬件临界强度，则处于**访存受限**（Memory-bound）状态（不理想，计算单元大量闲置等待显存传输）。
- 结论：当且仅当 $B > 295$ 时，该矩阵乘法处于计算受限区。

再看极端情形 $B = 1$（退化为矩阵-向量乘法）：

- 算术强度仅为 $1$。
- 严重**访存受限**：必须从 HBM 完整读取整个 $D \times F$ 权重矩阵，却仅执行 $2DF$ 次浮点运算。
- 这基本上就是单并发大模型推理的真实写照。

---

### 推理阶段的算术强度分析

本节分析框架参考 [Scaling book chapter on inference](https://jax-ml.github.io/scaling-book/inference/)。

![朴素无缓存推理流程：每步需将全部历史序列重新送入 Transformer](https://jax-ml.github.io/scaling-book/assets/img/naive-inference-1400.webp)

- **朴素推理**（Naive inference）：每生成一个新 token，都将全部历史序列重新送入 Transformer 执行完整前向传播。由于单次前向传播的注意力复杂度为 $O(T^2)$，连续生成 $T$ 个 token 需要高达 $O(T^3)$ 的 FLOPs。
- **核心观察**：不同生成步之间存在大量可复用的前缀计算结果。
- **标准解法**：在 HBM 中缓存历史键值对，即 **KV Cache**。

![引入 KV Cache 后的推理流程：复用已缓存的历史 Key/Value 向量](https://jax-ml.github.io/scaling-book/assets/img/cached-inference-1400.webp)

**KV Cache 的存储结构**：对于批次中的每一条序列（$B$）、每一个历史 token（$S$）、每一层（$L$）以及每一个 KV 注意力头（$K$），均需在 HBM 中存储一对 $H$ 维向量（Key 与 Value）。

引入 KV Cache 后，推理过程划分为两个特征迥异的阶段：

1. **预填充阶段**（Prefill）：给定用户提示词（Prompt），一次性并行将其编码为隐藏向量并填充初始 KV Cache（与训练一样高度可并行）。
2. **生成阶段**（Generation / Decode）：自回归地逐个生成新的响应 token（严格串行）。

下面记 $S$ 为当前条件依赖的历史上下文 token 数，记 $T$ 为当前前向步正在处理的 token 数（稍后将分别令 $T = S$ 对应 Prefill、令 $T = 1$ 对应 Generation），分别推导 **MLP 层**与 **Attention 层**的 FLOPs、访存字节数与算术强度。

#### 1. MLP 层（仅统计核心矩阵乘法）

考察现代门控 MLP（包含 $W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$ 三个权重矩阵）的 8 个访存与计算步骤：

1. 从 HBM 读取输入 $X$（$B \times T \times D$）：$2BTD$ 字节。
2. 从 HBM 读取权重 $W_{\text{up}}$（$D \times F$）、$W_{\text{gate}}$（$D \times F$）、$W_{\text{down}}$（$F \times D$）：$3 \times 2DF$ 字节。
3. 计算 $U = X\,(B \times T \times D) \mathbin{@} W_{\text{up}}\,(D \times F)$：$2BTDF$ FLOPs。
4. 将 $U$（$B \times T \times F$）写回 HBM：$2BTF$ 字节。
5. 计算 $G = X\,(B \times T \times D) \mathbin{@} W_{\text{gate}}\,(D \times F)$：$2BTDF$ FLOPs。
6. 将 $G$（$B \times T \times F$）写回 HBM：$2BTF$ 字节。
7. 计算 $Y = (\text{GeLU}(G) * U)\,(B \times T \times F) \mathbin{@} W_{\text{down}}\,(F \times D)$：$2BTDF$ FLOPs。
8. 将 $Y$（$B \times T \times D$）写回 HBM：$2BTD$ 字节。

```python
flops = 0
bytes_transferred = 0

# Perform the operation
bytes_transferred += 2*B*T*D
bytes_transferred += 3 * 2*D*F
flops += 2*B*T*D*F
bytes_transferred += 2*B*T*F
flops += 2*B*T*D*F
bytes_transferred += 2*B*T*F
flops += 2*B*T*D*F
bytes_transferred += 2*B*T*D

assert flops == 6*B*T*D*F
assert bytes_transferred == 4*B*T*D + 4*B*T*F + 6*D*F

# Compute the arithmetic intensity
intensity = (flops / bytes_transferred).simplify()  # @inspect intensity
# Assume that B*T is much smaller than D and F.
intensity = intensity.subs(D, c*B*T).subs(F, c*B*T).limit(c, oo).simplify()  # @inspect intensity
assert intensity == B*T
```

当 $B \cdot T \ll D, F$ 时，MLP 层的算术强度化简为：

$$
I_{\text{MLP}} = \frac{6BTDF}{4BTD + 4BTF + 6DF} \approx B \cdot T
$$

将其特化到推理的两个阶段：

1. **Prefill 阶段**（$T = S$）：只要令 $B \cdot T$ 足够大（大批量或长提示词），即可轻松达到**计算受限**（理想）。
2. **Generation 阶段**（$T = 1$）：面临双重瓶颈：
   - 每次仅生成 1 个 token（$T = 1$）；
   - 批大小 $B$ 取决于实时并发请求数，在交互式在线应用中难以预测且往往不足以越过硬件拐点。

#### 2. Attention 层（基于 FlashAttention 的核心矩阵乘法）

记 $S$ 为已经生成的历史上下文 token 数，$T$ 为当前待计算 logits 的新 token 数（在标准 MHA 下 $D = NH = KH$）。借助 FlashAttention 将中间注意力权重矩阵保留在片上 SRAM，不写回 HBM：

1. 从 HBM 读取 $Q$（$B \times T \times D$）、$K$（$B \times S \times D$）、$V$（$B \times S \times D$）：$2BTD + 2BSD + 2BSD$ 字节。
2. 计算注意力分数 $A = Q\,(B \times T \times D) \mathbin{@} K\,(B \times S \times D)$：$2BSTD$ FLOPs。
3. 计算输出 $Y = \text{softmax}(A)\,(B \times S \times T \times K \times G) \mathbin{@} V\,(B \times S \times K \times H)$：$2BSTD$ FLOPs。
4. 将 $Y$（$B \times T \times D$）写回 HBM：$2BTD$ 字节。

```python
flops = 0
bytes_transferred = 0

# Perform the operation
bytes_transferred += 2*B*T*D + 2*B*S*D + 2*B*S*D
flops += 2*B*S*T*D
flops += 2*B*S*T*D
bytes_transferred += 2*B*T*D

assert flops == 4*B*S*T*D
assert bytes_transferred == 4*B*S*D + 4*B*T*D

# Compute the arithmetic intensity
intensity = (flops / bytes_transferred).simplify()  # @inspect intensity
assert intensity == S*T / (S + T)

# For the two stages:
# 1. Prefill: T = S
prefill_intensity = intensity.subs(T, S).simplify()  # @inspect prefill_intensity
assert prefill_intensity == S/2  # Good!
# 2. Generation: T = 1
generate_intensity = intensity.subs(T, 1).simplify()  # @inspect generate_intensity
assert generate_intensity < 1  # Bad!
```

精确推导得到 Attention 层的算术强度表达式：

$$
I_{\text{Attn}} = \frac{4BSTD}{4BSD + 4BTD} = \frac{ST}{S + T}
$$

将其特化到推理的两个阶段：

1. **Prefill 阶段**（$T = S$）：$I_{\text{Attn}}^{\text{prefill}} = \frac{S}{2}$（序列较长时可进入计算受限，表现良好）。
2. **Generation 阶段**（$T = 1$）：$I_{\text{Attn}}^{\text{generate}} = \frac{S}{S + 1} < 1$（极端访存受限，表现极差）。

**关键差异**：与 MLP 不同，Attention 层的算术强度表达式中**完全不依赖批大小 $B$**，因此**单纯增大 Batch Size 无法改善 Generation 阶段注意力的算术强度**。原因在于：

- 在 **MLP 层**中，批次内的每一条序列命中**同一份**模型权重（$W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$ 不依赖 $B$），增大 $B$ 可复用权重访存；
- 在 **Attention 层**中，每一条序列拥有**各自独立**的 KV Cache 向量（$Q, K, V$ 均随 $B$ 线性增长），增加并发请求并不能摊薄 KV Cache 读取开销。

**本节小结**：

- Prefill 处于**计算受限**，Generation 处于**访存受限**。
- Prefill MLP 算术强度：`B*S`。
- Prefill Attention 算术强度：`S/2`。
- Generation MLP 算术强度：`B`（需要足够的并发请求数）。
- Generation Attention 算术强度：`<1`（在标准 MHA 下单靠批处理无法改善）。

---

### 吞吐量与延迟的定量建模（Throughput and Latency）

既然推理整体受限于显存带宽，我们可以在“计算与通信完美重叠且忽略软件调度开销”的理想假设下，建立解析性能模型，计算单请求的理论延迟下界与系统吞吐上限。以下为讲义中的完整建模代码（实例化为运行在单卡 NVIDIA H100 上的 Llama 2 13B）：

```python
@dataclass(frozen=True)
class TransformerPerformanceStats:
    """
    Performance stats of a Transformer:
    - num_params: number of parameters (in bytes)
    - memory: total memory usage (parameters + KV cache) in bytes
    - latency: time to generate one token (seconds/token)
    - throughput: tokens generated per second
    """
    num_params: int
    memory: int
    latency: float
    throughput: float

    def substitute(self, key, value):
        """Substitute `key` with `value` in all stats."""
        return TransformerPerformanceStats(
            self.num_params.subs(key, value).simplify(),
            self.memory.subs(key, value).simplify(),
            self.latency.subs(key, value).simplify(),
            self.throughput.subs(key, value).simplify(),
        )


def compute_transformer_performance_stats(config) -> TransformerPerformanceStats:  # @inspect config
    """Compute various performance stats for the Transformer given `config`."""

    # Number of parameters in the Transformer
    num_params = 2*V*D + D*F*3*L + (2*D*N*H + 2*D*K*H)*L

    # How much memory the parameters take
    parameter_size = 2*num_params  # 2 for bf16 (training requires a larger multiple)
    
    # How much the KV cache takes per sequence (S tokens, K heads, H head dim, L layers)
    kv_cache_size_per_seq = S * (K*H) * L * 2 * 2  # 2 for key + value, 2 for bf16

    # Total memory usage
    memory = B * kv_cache_size_per_seq + parameter_size

    # *Latency* is determined by memory IO (read all parameters and KV cache for each step)
    latency = memory / memory_bandwidth

    # *Throughput* is the inverse of latency, but we're generating B tokens in parallel
    throughput = B / latency

    # Substitute config
    num_params = num_params.subs(config).simplify()  # @inspect num_params
    memory = memory.subs(config).simplify()  # @inspect memory
    latency = latency.subs(config).simplify()  # @inspect latency
    throughput = throughput.subs(config).simplify()  # @inspect throughput

    return TransformerPerformanceStats(num_params, memory, latency, throughput)


def llama2_13b_config(args={}):
    return {
        S: 1024,   # Sequence length
        D: 5120,   # Model dim
        F: 13824,  # Feed-forward dim
        N: 40,     # Number of query heads
        K: 40,     # Number of key/value heads
        H: 128,    # Head dimension
        L: 40,     # Number of layers
        V: 32000,  # Vocabulary size
        memory_bandwidth: 3.35e12,  # Memory bandwidth (bytes/second)
        **args
    }
```

> 注：源码 `TransformerPerformanceStats` 的 docstring 中将 `num_params` 注释为 `(in bytes)`，实际代码中 `num_params` 为参数个数，`parameter_size = 2 * num_params` 才是 BF16 权重占用的字节数。

将 `llama2_13b_config()` 代入上述模型，分别考察批大小 $B = 1, 64, 256$ 在单卡 80 GB H100（HBM3 带宽 $3.35\text{ TB/s}$）上的理论指标：

```python
config = llama2_13b_config()
stats = compute_transformer_performance_stats(config)

# Batch size 1
b1 = stats.substitute(B, 1)  # @inspect b1 @stepover

# Batch size 64
b64 = stats.substitute(B, 64)  # @inspect b64 @stepover

# Batch size 256
b256 = stats.substitute(B, 256)  # @inspect b256 @stepover
h100_memory = 80e9  # H100 memory in bytes
assert b256.memory > h100_memory  # Doesn't fit in memory!
```

精确数值汇总如下（其中模型总参数量 $13.02\text{B}$，BF16 权重占 $26.03\text{ GB}$，单条 $S=1024$ 序列的 KV Cache 占 $0.8389\text{ GB} = 800\text{ MiB}$）：

| 批大小配置（MHA, $K=40, S=1024$） | 权重显存（GB） | 单序列 KV Cache（GB） | 总显存占用（GB） | 单卡 80 GB H100 适配 | 理论延迟（ms/token） | 理论吞吐量（tokens/s） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`b1`**（$B=1$） | 26.03 | 0.839 | **26.87** | 可容纳 | **8.02** | **124.68** |
| **`b64`**（$B=64$） | 26.03 | 0.839 | **79.72** | 勉强容纳 | **23.80** | **2,689.48** |
| **`b256`**（$B=256$） | 26.03 | 0.839 | **240.78** | **显存溢出（OOM）** | 71.87 | 3,561.77 |

从 $B=1 \to 64 \to 256$ 的演变可见：

- $B = 64$ 相比 $B = 1$：延迟变差（$8.02 \to 23.80\text{ ms}$），吞吐量大幅提升（$124.68 \to 2689.48\text{ tokens/s}$）。
- $B = 256$ 相比 $B = 64$：延迟进一步恶化（$71.87\text{ ms}$），不仅远超 H100 的 80 GB 显存上限（$240.78\text{ GB} > 80\text{ GB}$），而且吞吐量的边际收益也已明显递减（批大小扩大 4 倍，吞吐量仅从 $2689.48$ 增至 $3561.77\text{ tokens/s}$）。

**增大 Batch Size 的本质作用**：

- **恶化延迟**：因为每步需要读写的 KV Cache 体积随 $B$ 呈 $O(B)$ 线性增长。
- **提升吞吐量**：因为读取固定模型参数的显存带宽开销被摊薄到了 $B$ 条并发序列上。

由此形成推理系统的核心权衡——**延迟与吞吐量的权衡**（Tradeoff）：

1. 更小的 Batch Size 带来**更好的延迟**，但**吞吐量较差**。
2. 更大的 Batch Size 带来**更高的吞吐量**，但**延迟较差**。

**并行扩展策略**：

- **简单并行**（数据并行 / 多副本）：部署 $M$ 份独立模型副本，单请求延迟保持不变，总吞吐量直接提升 $M$ 倍。
- **高难度并行**（模型与 KV Cache 切分）：跨多卡切分模型权重与 KV Cache（详见 [Scaling book chapter on inference](https://jax-ml.github.io/scaling-book/inference/)）。

**Prefill 与 Generation 的差异化批处理策略**：

- 首字延迟（TTFT）本质上是 Prefill 耗时的函数。
- 在 **Prefill 阶段**应采用**更小的 Batch Size** 以获得更快的 TTFT。
- 在 **Generation 阶段**应采用**更大的 Batch Size** 以提升整体吞吐量。

---

## 走捷径：有损推理加速（Taking Shortcuts, Lossy）

既然显存带宽与容量是推理的核心瓶颈，第一大类思路是在不明显损失模型精度的前提下，直接压缩 KV Cache、降低数值精度或裁剪模型结构。

### 1. 缩减 KV Cache 体积（Reduce KV Cache Size）

#### 分组查询注意力（Grouped-Query Attention, GQA）

论文出处：[Ainslie et al., 2023 (GQA)](https://arxiv.org/pdf/2305.13245.pdf)。

![MHA、GQA 与 MQA 架构对比（源自 JAX Scaling Book）](https://jax-ml.github.io/scaling-book/assets/img/gmqa.png)

- **核心思想**：保留 $N$ 个 Query 头，但仅设置 $K$ 个 Key 与 Value 头，使每个 K/V 头与 $N/K$ 个 Query 头交互。
- **多头注意力**（Multi-headed attention, MHA）：$K = N$。
- **多查询注意力**（Multi-query attention, MQA）：$K = 1$。
- **分组查询注意力**（Grouped-query attention, GQA）：$K$ 介于 $1$ 与 $N$ 之间。

![GQA 相比 MHA 与 MQA 的推理延迟与速度对比](/assets/images/gqa-speed.png)

**为何 GQA 能同时改善延迟与吞吐量？** GQA 将 KV Cache 体积直接缩减为原来的 $K / N$（即缩小 $N/K$ 倍）。由于推理处于访存受限区，减少显存读写字节数会直接转化为速度提升与更大的可容纳批大小。

使用 `llama2_13b_config` 定量对比标准 MHA（$K = 40$）与 1:5 分组比的 GQA（$K = 8$）：

```python
# Original Llama 2 13B (MHA)
config = llama2_13b_config({K: 40, B: 64})  # @stepover
k40_b64 = compute_transformer_performance_stats(config)  # @inspect k40_b64 @stepover

# GQA with 1:5 ratio (K:N)
config = llama2_13b_config({K: 8, B: 64})  # Use GQA with 1:5 ratio @stepover
k8_b64 = compute_transformer_performance_stats(config)  # @inspect k8_b64 @stepover

# Now we can increase the batch size
config = llama2_13b_config({K: 8, B: 256})  # Increase batch size @stepover
k8_b256 = compute_transformer_performance_stats(config)  # @inspect k8_b256 @stepover
```

将三组配置（并对照前文 `B=1` 基准）的精确结果整理如下：

| 配置对比 | 参数量 / BF16 权重 | 单序列 KV Cache（$S=1024$） | 总显存占用（GB） | 理论延迟（ms/token） | 理论吞吐量（tokens/s） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`k40_b64`**（MHA, $K=40, B=64$） | 13.02B / 26.03 GB | 0.839 GB（800 MiB） | 79.72 GB | 23.80 | 2,689.48 |
| **`k8_b64`**（GQA 1:5, $K=8, B=64$） | 11.34B / 22.68 GB | **0.168 GB**（160 MiB） | **33.41 GB** | **9.97** | **6,416.69** |
| **`k8_b256`**（GQA 1:5, $K=8, B=256$） | 11.34B / 22.68 GB | **0.168 GB**（160 MiB） | **65.63 GB**（可装入 80 GB） | 19.59 | **13,068.16** |

数据对比非常直观：

- 相比 `k40_b64`，切换到 `k8_b64` 后单序列 KV Cache 缩小 5 倍，总显存从 79.72 GB 骤降至 33.41 GB，延迟从 23.80 ms 降至 9.97 ms，吞吐量翻倍以上增至 6,416.69 tokens/s（相对 `B=1` 基准的 8.02 ms 虽延迟略高，但吞吐量暴增超过 51 倍且显存充裕）。
- 显存释放后，进一步将批大小提升至 `k8_b256`：延迟相对 `k8_b64` 略有上升（19.59 ms，但依然低于 MHA `B=64` 的 23.80 ms），吞吐量跃升至 **13,068.16 tokens/s**，且总显存仅 **65.63 GB**，依然可以稳稳装入单卡 80 GB H100！

同时验证下游精度不会明显下降（[GQA 论文](https://arxiv.org/pdf/2305.13245.pdf)）：

![GQA 相比 MHA 与 MQA 在各基准任务上的精度消融对比](/assets/images/gqa-accuracy.png)

#### 多头潜在注意力（Multi-head Latent Attention, MLA）

论文出处：[DeepSeek-V2 (MLA)](https://arxiv.org/abs/2405.04434)。

![DeepSeek-V2 多头潜在注意力（MLA）低秩键值压缩机制示意图](/assets/images/mla-schema.png)

- **常规注意力**：KV Cache 直接存储投影后的完整键向量 $K = W_K h$ 与值向量 $V = W_V h$（维度均为 $N \cdot H$）。
- **MLA 核心机制**：仅缓存一个低维压缩向量（Latent vector）$c = W_c h$（维度仅为 $C$），在需要计算注意力时再上投影恢复出 $K = W_K c$ 与 $V = W_V c$。
- **压缩倍率**：在 DeepSeek-V2 中，原本 $N \cdot H = 16384$ 的维度被直接压缩至 $C = 512$。
- **RoPE 兼容性细节**：MLA 的低秩矩阵吸收特性与旋转位置编码（RoPE）不直接兼容，因此需要额外分配 64 维专门用于承载 RoPE 位置信息，总计缓存维度为 $512 + 64 = 576$ 维。
- 由此带来的延迟与吞吐收益，遵循与前文 GQA 相同的 KV Cache 缩减逻辑。

精度验证结果（引自 [DeepSeek-V2 论文](https://arxiv.org/abs/2405.04434)）：

1. 首先，**MHA 的精度优于 GQA**（尽管代价更高，见论文 Table 8）：

![DeepSeek-V2 Table 8：MHA 与 GQA 的精度对比](/assets/images/mla-accuracy.png)

2. 其次，**MLA 的精度甚至略优于 MHA**，同时显存与计算成本低得多（见论文 Table 9）：

![DeepSeek-V2 Table 9：MLA 与 MHA 的精度对比](/assets/images/mla-accuracy2.png)

#### 跨层注意力（Cross-Layer Attention, CLA）

论文出处：[Brandon et al., 2024 (CLA)](https://arxiv.org/abs/2405.12981)。

![跨层注意力（CLA）跨网络层共享 KV Cache 架构图](/assets/images/cla-diagram.png)

- **核心思想**：正如 GQA 跨越注意力头共享 KV，**CLA 跨越网络层**（Layers）**共享 KV Cache**。
- **实证结果**：CLA 切实推进了模型精度与 KV Cache 体积（即推理延迟与吞吐量）之间的 Pareto 前沿。

![CLA 在模型精度与 KV Cache 体积 Pareto 前沿上的实证改进](/assets/images/cla-results.png)

#### 局部（滑动窗口）注意力（Local / Sliding Window Attention）

代表工作：[Longformer (2020)](https://arxiv.org/pdf/2004.05150.pdf)、[Sparse Transformer (2019)](https://arxiv.org/pdf/1904.10509.pdf)、[Mistral 7B (2023)](https://arxiv.org/pdf/2310.06825.pdf)。

![Longformer 局部滑动窗口注意力与全局注意力模式示意](/assets/images/longformer-attention.png)

- **核心思想**：只关注与语言建模最相关的局部窗口上下文。
- **有效感受野**：随网络层数堆叠呈线性增长。
- **核心收益**：KV Cache 大小**与总序列长度无关**（仅取决于固定窗口大小）。
- **存在的问题**：纯局部注意力仍可能损害模型在长程任务上的精度。
- **标准解法**：将**局部注意力层与全局注意力层交替堆叠**（Hybrid layers）。

#### DeepSeek-V4 注意力机制（DeepSeek v4 Attention）

论文出处：[DeepSeek-V4 技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf)（支持高达 **1M 上下文长度**）。

![DeepSeek-V4 百万上下文多粒度压缩与稀疏注意力架构图](/assets/images/deepseek-v4-attention.png)

核心组件包括三类互补机制：

- **压缩稀疏注意力**（Compressed Sparse Attention, CSA）：将每 $m$ 个连续 token 压缩为 1 个表征。
- **DeepSeek 稀疏注意力**（DeepSeek Sparse Attention, DSA）：动态筛选相关性最高的前 $k$（top-$k$）个片段参与注意力计算。
- **重度压缩注意力**（Heavily Compressed Attention, HCA）：对历史上下文施加更高压缩比的重度压缩。

#### KV Cache 缩减小结

- **核心目标**：由于推理处于访存受限区，在不损害精度的前提下尽可能压低 KV Cache 体积。
- **降维路线**：采用更低维度的 KV Cache 表示（GQA、MLA、CLA）。
- **截断路线**：在部分网络层采用局部滑动窗口注意力（截断 KV Cache 长度）。
- **其他前沿方向**：线性注意力（Linear attention）/ 状态空间模型（State-space models，如 Mamba 2、GatedDeltaNet）以及扩散模型（Diffusion models）。

---

### 2. 数值量化（Quantization）

**核心思想**：降低数值的存储精度。由于推理是访存受限的，更低的显存占用直接带来更优的延迟与吞吐量；与此同时，必须谨慎控制精度损失。

**量化与反量化的基本机制**（仿射量化示例）：

```python
# Mechanics
x = 5.2342  # @inspect x
scale = 0.1
zero_point = 4
x_quant = round(x / scale) + zero_point  # Quantize  @inspect x_quant
x_approx = (x_quant - zero_point) * scale  # Dequantize @inspect x_approx
```

上述代码中，`x = 5.2342` 经缩放与零点偏移量化为整数 `x_quant = round(52.342) + 4 = 56`，反量化后得到近似值 `x_approx = (56 - 4) * 0.1 = 5.2`。

主流浮点与整数格式对比（参见 [Baseten FP8 博客](https://www.baseten.co/blog/fp8-efficient-model-inference-with-8-bit-floating-point-numbers/) 与 [LLM 量化技术综述](https://apxml.com/posts/llm-quantization-techniques-explained)）：

![FP32、BF16 与 FP8 数值表示位宽结构对比](https://www.datocms-assets.com/104802/1709770809-twitter-post-20.png)

- **`fp32`**（4 字节）：训练阶段存储参数与优化器状态所必需。
- **`bf16`**（2 字节）：当前大模型推理的默认精度。
- **`fp8`**（1 字节）：H100 上的 `e4m3` 格式表示范围为 $[-240, 240]$，如果敢于精细调优甚至可用于训练（[FP8-LM 论文](https://arxiv.org/pdf/2310.18313)）。
- **`int8`**（1 字节）：表示范围为 $[-128, 127]$，精度低于 `fp8` 但硬件成本更低，仅用于推理（[相关论文](https://arxiv.org/pdf/2303.17951)）。
- **`int4`**（0.5 字节）：表示范围为 $[-8, 7]$，成本更低但精度损失更大（[相关论文](https://arxiv.org/pdf/2303.17951)）。

两类主流量化流程：

- **量化感知训练**（Quantization-Aware Training, QAT）：
  - 在训练前向传播中执行“量化-再反量化”操作以模拟量化误差。
  - **优点**：模型权重在训练过程中已学会适配低比特量化。
  - **缺点**：需要高昂的大规模训练算力开销。
- **训练后量化**（Post-Training Quantization, PTQ）：
  - 在训练全部完成后执行，成本低得多。
  - 在少量样本数据上运行前向校准，确定每一层或每个张量的 `scale` 与 `zero_point`。
  - **GPTQ**（[论文](https://arxiv.org/abs/2210.17323)）：利用二阶海森矩阵（Hessian）信息，在量化部分权重的同时更新其余未量化权重，以补偿已引入的量化误差。

#### 激活感知权重量化（Activation-Aware Quantization, AWQ）

论文出处：[Lin et al., 2023 (AWQ)](https://arxiv.org/abs/2306.00978)。

- **核心观察**：部分激活通道（Activation channels）的幅值异常显著。
- **推论**：与这些高幅值激活通道相乘的权重对输出影响更大，理应分配更高的表示精度。
- **核心思想**：依据激活分布筛选出最关键的 **0.1%–1%** 显著权重予以高精度保护（工程上通过通道缩放等效实现）。
- **实测效果**：从 `fp16` 量化至 `int3`，可实现 **4×** 显存降低与 **3.2×** 推理加速。

![AWQ 激活感知权重量化原理示意图](/assets/images/awq-schema.png)

---

### 3. 模型剪枝与知识蒸馏（Model Pruning）

**核心思想**：直接从昂贵的大模型中拆除冗余组件使其变小变快，然后再对其能力进行修复。

以 NVIDIA 提出的剪枝-蒸馏方案（[Muralidharan et al., 2024](https://arxiv.org/abs/2407.14679)）为例：

![NVIDIA 剪枝与知识蒸馏迭代修复闭环流程图](/assets/images/pruning-kd-loop.png)

**算法步骤**：

1. 在小型校准数据集（仅 **1024 条样本**）上评估各 `{层 layer, 注意力头 head, 隐藏维度 hidden dimension}` 的重要性。
2. 移除不重要的层/结构组件，得到规模更小的紧凑模型。
3. 以原始大模型为教师，将其知识**蒸馏**（Distill）至剪枝后的小模型以恢复精度。

实测效果显示，剪枝结合知识蒸馏在精度-成本权衡上显著优于从零训练同等规模模型：

![模型剪枝结合知识蒸馏的精度与效率评估结果](/assets/images/pruning-kd.png)

#### 有损加速小结与两条工程配方

本部分所有有损优化技术的共同目标是：**在不损害模型精度的前提下降低推理复杂度**。落地时对应两条典型工程配方：

- **从零训练配方**（From scratch recipe）：
  1. 定义推理更快的模型架构；
  2. 从零完整训练该更快模型。
- **蒸馏迁移配方**（Distillation recipe）：
  1. 定义推理更快的模型架构；
  2. 使用原始大模型的权重初始化新模型（即便两者架构存在差异）；
  3. 通过知识蒸馏（Distillation）修复该更快模型的能力。

---

## 走捷径但复核：无损加速（Use Shortcuts but Double Check, Lossless）

### 投机采样（Speculative Sampling）

再次回顾推理两阶段的不对称性：

- **Prefill**：给定一段序列，并行编码所有 token（计算受限）；**关键事实**：一次并行前向不仅编码特征，还同时给出序列中每个位置的下一 token 概率分布。
- **Generation**：每次只能顺序生成 1 个 token（访存受限）。

换言之：**验证（Checking）远比生成（Generation）快得多**。

**投机采样**（Speculative sampling，[Leviathan et al., 2022](https://arxiv.org/abs/2211.17192)；[Chen et al., 2023](https://arxiv.org/abs/2302.01318)；另见 [投机采样演示视频](https://storage.googleapis.com/gweb-research2023-media/media/SpeculativeDecoding-1-Illustration.mp4) 与 [Google Research 回顾文章](https://research.google/blog/looking-back-at-speculative-decoding/)）：

- 使用一个计算代价低得多的**草稿模型**（Draft model）$p$ 连续猜测若干个候选 token（例如 4 个）。
- 将这些候选 token 一次性送入**目标模型**（Target model）$q$ 进行**并行评估**，若符合目标分布则予以接受。

![投机采样算法伪代码与执行流程](/assets/images/speculative-sampling-algorithm.png)

该算法本质上是以提议分布 $p$、目标分布 $q$ 为基础的**修正拒绝采样**（Modified rejection sampling）：

- **修正之处**：标准拒绝采样在拒绝后会不断循环重试，而投机采样通过残差分布保证**每轮至少生成一个有效 token**。
- **核心数学性质**：最终采样出的结果**严格保证是来自目标模型 $q$ 的精确样本**（Exact sample，完全无损）！

#### 示例证明：二元词表 $\{A, B\}$ 的严格无损性

假设词表仅包含两个元素 $\{A, B\}$：

- 目标模型概率分布为 $[q(A), q(B)]$；
- 草稿模型概率分布为 $[p(A), p(B)]$；
- 不失一般性，假设 $p(A) > q(A)$（即草稿模型对 $A$ 过采样）；
- 由此必然有 $p(B) < q(B)$（即草稿模型对 $B$ 欠采样）；
- 归一化后的残差分布 $\operatorname{norm}(\max(q - p, 0))$ 为 $[0, 1]$（仅在 $B$ 上有质量 1）。

计算投机采样最终输出各 token 的精确概率：

$$
P[\text{sampling } A] = p(A) \cdot \frac{q(A)}{p(A)} + p(B) \cdot 1 \cdot 0 = q(A)
$$

$$
P[\text{sampling } B] = p(B) \cdot 1 + p(A) \cdot \left(1 - \frac{q(A)}{p(A)}\right) \cdot 1 = p(B) + p(A) - q(A) = q(B)
$$

输出概率与目标分布 $q$ 完全一致，证明完毕。

![投机采样在不同模型与任务上的无损加速实测结果](/assets/images/speculative-sampling-results.png)

![投机采样的接受率与批处理加速统计特征](/assets/images/speculative-sampling-stats.png)

#### 工程实践与草稿模型演进

在工业界实际部署中：

- 常见双模型配对：70B 目标模型搭配 8B 草稿模型；8B 目标模型搭配 1B 草稿模型。
- 通常会借助知识蒸馏，使草稿模型分布尽量逼近目标模型，从而提高单轮平均接受率。

改进草稿模型的前沿扩展架构包括：

- **Medusa**（[论文](https://arxiv.org/abs/2401.10774)）：让草稿头单步并行生成多个未来位置的候选 token。
- **EAGLE**（[论文](https://arxiv.org/pdf/2401.15077)）：草稿模型直接复用目标模型的高层隐藏特征表征来预测后续 token。

![Medusa 与 EAGLE 草稿架构及树状并行验证对比](/assets/images/medusa-eagle.png)

**投机采样小结**：

- 依托严谨的数学机制，严格保证来自目标模型的无损精确采样。
- 巧妙利用了“并行校验快、串行生成慢”的硬件不对称性。
- 草稿模型设计（涉及轻量训练与架构创新）依然有广阔的探索空间。

---

## 应对动态在线工作负载（Handling Dynamic Workloads）

在真实在线流量中，对多条序列做批处理（Batching）之所以异常棘手，主要源于三大动态特性：

1. **请求到达时间不一**：让先到达的请求干等凑齐一个静态批次，会严重恶化早期请求的延迟。
2. **序列共享公共前缀**：例如统一的系统提示词（System prompts），或对同一提示生成多个候选样本。
3. **序列长度各不相同**：传统基于填充（Padding）对齐到最大长度的做法会导致严重的算力与显存浪费。

---

### 1. 连续批处理（Continuous Batching）

代表工作：OSDI 2022 系统论文 **Orca**（[Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/system/files/osdi22-yu.pdf)，[演讲视频](https://www.youtube.com/watch?v=Ob9PPLxETYU)）。

**问题一：静态批处理的“不规则数组”气泡**

- **训练阶段**：数据被打包为规整稠密的矩形张量块（`batch size × sequence length`）。
- **推理阶段**：不同请求的到达时间与生成结束时间参差不齐，构成锯齿状的**不规则数组**（Ragged array），先完成的请求必须空转等待整批中最长的请求结束。

![静态批处理因请求长度不一导致的尾部空转与计算浪费](https://images.ctfassets.net/xjan103pcp94/1LJioEsEdQQpDCxYNWirU6/82b9fbfc5b78b10c1d4508b60e72fdcf/cb_02_diagram-static-batching.png)

**解法一：迭代级调度（Iteration-level Scheduling）**

- 以单步解码（Step by step）为调度粒度。
- 新请求一旦到达，即可在下一个解码步直接加入当前活跃批次，已完成的请求立即退出并释放槽位，无需等待整批生成全部结束。

**问题二：变长序列如何组批？**

- 传统认知认为批处理要求所有序列具有相同维度，但在线流量中每条请求的当前长度各不相同。

**解法二：选择性批处理（Selective Batching）**

- 训练期所有序列等长时，张量统一表示为 $B \times S \times H$；
- 在线推理中各条序列长度可能分别是 `[3, H]`、`[9, H]`、`[5, H]` 等：
  - **Attention 计算**：由于各序列上下文长度和 KV Cache 不同，对每条序列**分别独立执行**注意力计算。
  - **非 Attention 计算**（线性投影、MLP、归一化等）：将所有序列沿 token 维**首尾拼接**（Concatenate）为无填充的稠密矩阵 `[3 + 9 + 5, H]`，恢复高吞吐矩阵乘法。

---

### 2. 分页注意力（PagedAttention）与 vLLM

代表工作：同时提出 **vLLM** 与 **PagedAttention** 的经典论文（[Kwon et al., 2023](https://arxiv.org/pdf/2309.06180.pdf)）。

**既有方案的困境**：

- 每当一条请求到达，系统便在显存中为其提示词和未来可能生成的响应预先分配一整段连续的 KV Cache 空间（按配置的最大生成长度预留）。

![传统连续显存预分配导致的内部碎片与外部碎片问题](/assets/images/paged-attention-fragmentation.png)

由此引发类似硬盘与操作系统内存管理的**碎片化问题**（Fragmentation）：

- **内部碎片**（Internal fragmentation）：实际生成的 token 数量往往远小于预留的最大长度，尾部预留空间完全闲置浪费。
- **外部碎片**（External fragmentation）：不同请求释放连续内存段后，各段之间残留大量无法拼合使用的零散空隙。

**解决方案：PagedAttention（借鉴操作系统虚拟内存分页机制）**

- 将每条序列的 KV Cache 划分为固定大小的、在物理显存上**非连续的页块**（Blocks），按需动态分配并通过块表（Block Table）建立逻辑块到物理块的映射。

![PagedAttention 将 KV Cache 划分为物理非连续的固定大小块](/assets/images/paged-attention-blocks.png)

借助虚拟块映射，两条并发请求可以直接共享公共前缀对应的物理 KV 块：

![两条请求通过逻辑块表共享物理 KV Cache 块示意图](/assets/images/paged-attention-logical.png)

更一般地，序列间存在多种高价值的 KV Cache 共享模式：

![跨序列 KV Cache 共享的多种典型场景](/assets/images/paged-attention-sharing.png)

- 跨请求共享相同的**系统提示词**（System prompt）。
- 针对同一提示词采样多条候选响应（例如程序合成 Program synthesis 中的并行采样）。

**块级共享与写时复制**（Share prefixes, copy-on-write at the block level）：所有共享前缀的分支指向相同的物理块；只有当不同分支需要在最后一个共享块上写入各自不同的新 token 时，才在块粒度触发**写时复制**（Copy-on-Write, CoW），将显存开销降至最低。

![并行采样中的前缀共享与块级写时复制机制](/assets/images/paged-attention-parallel.png)

**vLLM 的其他核心系统级优化**：

- **定制融合内核**：将非连续物理块的读取操作与注意力计算融合进单个内核，降低内核启动开销（Kernel launch overhead）。
- **集成前沿注意力算子**：使用 FlashAttention、FlashDecoding 等高性能底层内核。
- **CUDA Graphs**：预先捕获整图执行序列，规避高频小算子的 CPU 侧内核发射延迟。

**小结**：借鉴操作系统经典的**分页内存管理**思想，高效驾驭动态在线推理负载下的显存分配与前缀共享。

---

## 总结（Summary）

- **推理至关重要**：贯穿实际产品部署、模型评测与强化学习采样全流程，总算力消耗远超单次预训练。
- **与训练截然不同的计算特征**：推理高度**访存受限**（Memory-bound）且流量高度**动态化**（Dynamic）。
- **算法与架构工具箱**：面向推理优化的新架构（GQA、MLA、CLA、局部/稀疏注意力、DeepSeek-V4 注意力）、量化（FP8/INT8/INT4、GPTQ、AWQ）、结构化剪枝与知识蒸馏，以及严格无损的投机采样（Speculative Sampling / Medusa / EAGLE）。
- **系统领域经典思想的迁移**：将体系结构中的**投机执行**（Speculative execution）与操作系统中的**内存分页**（Paging）成功引入大模型推理引擎。
- **广阔的前沿空间**：面向推理友好的新型基础架构仍蕴藏着巨大的性能跃升潜力。
