---
title: Spring 2026 五大课程作业全解（A1–A5）
---

Stanford CS336 (Spring 2026) 的核心教学理念是“**从零构建（From Scratch）**”：五次主作业加一次可选安全与 RLHF 补充作业构成了一条完整的大语言模型全栈工程链路——从字节级 BPE 分词器与手写 Transformer 起步，经由 Triton GPU 算子与分布式并行训练（DDP / ZeRO / FSDP），再进入基于真实 B200 算力预算的 Scaling Laws 外推实验、Common Crawl 预训练数据过滤去重流水线，最终完成基于可验证奖励的推理强化学习（GRPO / Dr. GRPO / RFT / MaxRL / GSPO）与通用对话对齐（SFT / DPO / 安全红队测试）。

| 作业编号 | Spring 2026 版本与代码仓 | 核心实现与系统栈 | 关键训练 / 评测目标与算力规格 |
| :--- | :--- | :--- | :--- |
| **Assignment 1: Basics** | v26.0.3 · `assignment1-basics` | 字节级 BPE、Pre-Norm Transformer LM、Cross-Entropy、AdamW、Cosine LR、解码 | TinyStories（17M 模型，327.68M tokens，Val Loss $\le 1.45$）；OpenWebText 45 分钟单卡 B200 Leaderboard（$< 5.0$） |
| **Assignment 2: Systems** | v26.1.3 · `assignment2-systems` | Nsight/Memory Profiling、BF16 混合精度、Activation Checkpointing、Triton FlashAttention-2、DDP、ZeRO-1、FSDP、2D 并行通信分析 | 覆盖 Small–10B 架构；8B 模型（`ctx_len=32,768`，BF16）双卡 B200 单步训练 Leaderboard（$< 10\text{s}$） |
| **Assignment 3: Scaling** | v26.0.5 · `assignment3-scaling` | Chinchilla IsoFLOPs 拟合、真实 B200 Training API 探索与外推 | 12 B200-hours（43,200 s）探索预算（DCLM 500B 语料）→ 预测 **48 B200-hours** 最优模型配置与验证损失 |
| **Assignment 4: Data** | v26.0.1 · `assignment4-data` | Resiliparse HTML 提取、fastText 语种/有害/质量分类、PII 掩码、Gopher 规则、精确行去重、MinHash+LSH | 处理 2,500 份英文 CC WET → 训练 430M GPT-2 模型（8×B200，8.6B tokens，约 2h）最小化 Paloma C4-100 困惑度 |
| **Assignment 5: Alignment (Reasoning RL)** | v26.0.0 · `assignment5-alignment` | Prompting、双卡 vLLM 同步、On-policy GRPO / Dr. GRPO / RFT / MaxRL、Off-policy GRPO / GSPO / CISPO | `OLMo-2-0425-1B`（4T tokens 基座）在 GSM8K 上 4 随机种子训练（200 rollout 步，Val Acc $\ge 25\%$），32× Off-policy 对比 |
| **Assignment 5 Supplement (Safety & RLHF)** | v26.0.0 · `assignment5-alignment` | MMLU / GSM8K / AlpacaEval / SimpleSafetyTests 评测、Packed SFT、Red-Teaming、双卡 DPO | `Llama-3.1-8B` 基座 + `Llama-3.3-70B-Instruct` 裁判；UltraChat-200K+SafetyTunedLlamas SFT 与 Anthropic HH DPO 对齐税评测 |

> **工程规范与测试契约**：五次作业统一采用 `uv run pytest` 与 `tests/adapters.py` 适配层机制。学生需在 `cs336_<module>/` 中完成全部核心逻辑，`adapters.py` 仅作薄胶水封装；Assignment 1 明确禁止直接调用 `torch.nn`（除 `Parameter` 与 `Module`/`ModuleList`/`Sequential` 等容器）、`torch.nn.functional` 及 `torch.optim`（除 `Optimizer` 基类），Assignment 5 补充作业禁止使用 Hugging Face `Trainer`。

---

## 1. Assignment 1 (Basics)：从零构建 Transformer 语言模型

Assignment 1（Version 26.0.3）要求在不依赖高层深度学习库原语的前提下，手写完整的字节级 BPE 分词器、现代 Pre-Norm Transformer 架构、数值稳定损失函数、AdamW 优化器、训练循环与采样解码器，并在 **TinyStories** 与 **OpenWebText** 上完成系统性超参调优、架构消融与单卡 B200 排行榜竞赛。

### 1.1 Unicode 编码与字节级 BPE 分词器

Unicode 17.0（2025 年 9 月）共定义了 159,801 个码位（172 种文字脚本）。直接以 Unicode 码位作词表会导致词表庞大且稀疏；而采用 **UTF-8 字节序列**（词表初始大小仅 256，值域 `0..255`）可彻底消除 OOV（Out-of-Vocabulary）问题，同时相比定长 2/4 字节的 UTF-16/UTF-32 在英文与 Web 文本（互联网 98% 以上页面为 UTF-8）上显著缩短序列长度且避免大量零字节。

#### 预分词（Pre-tokenization）与特殊 Token 边界

直接跨全文统计字节对不仅需要每轮全语料扫描，还会生成仅标点不同的冗余词元（如 `dog!` 与 `dog.`）。Assignment 1 采用 GPT-2 / `tiktoken` 风格的正则预分词模式：

```python
import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

工程实现必须满足四项关键约束：

1. **特殊 Token 硬切分**：在运行正则预分词之前，必须用 `re.split("|".join(re.escape(tok) for tok in special_tokens), chunk)` 对语料切分，确保如 `<|endoftext|>` 等特殊 Token 永不被拆分，且**禁止跨文档边界发生字节对合并**，同时特殊 Token 本身不计入合并统计。
2. **多进程并行预分词**：利用 `multiprocessing` 将大文件按 `<|endoftext|>` 边界切块并行统计各预分词词元（`tuple[bytes, ...]`）的频次字典，且用 `re.finditer` 替代 `re.findall` 避免保存全量列表。
3. **确定性 Tie-breaking**：当多个字节对出现最高频次并列时，**严格选取字典序更大（lexicographically greater）的字节对**，即 `max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))`。例如在经典例句 `{low: 5, lower: 2, widest: 3, newest: 6}` 中，`(b'e', b's')` 与 `(b's', b't')` 频次同为 9，必须优先合并 `(b's', b't')`。
4. **增量式计数更新（Incremental Caching）**：每轮合并 `(A, B) -> AB` 后，只有包含 `(A, B)` 的预分词词元及其相邻字节对频次会发生变化。通过维护 `pair_to_words` 倒排索引与增量更新 `pair_counts`，TinyStories（10K 词表）可在无 GPU 条件下 **2 分钟内**完成训练（资源上限 $\le 30\text{ min}, \le 30\text{ GB RAM}$）；OpenWebText（32K 词表）上限为 $\le 12\text{ hours}, \le 100\text{ GB RAM}$。

![BPE 子词切分示例：不同语种与符号序列经由 BPE 词表映射为变长 Token ID](/assets/images/tokenized-example.png)

#### `Tokenizer` 编解码接口与流式处理

`Tokenizer` 类需实现 `__init__(vocab, merges, special_tokens=None)`、`from_files(...)`、`encode(text)`、`encode_iterable(iterable)` 与 `decode(ids)`，并通过 `adapters.run_train_bpe` 和 `adapters.get_tokenizer` 接入 `tests/test_train_bpe.py`、`tests/test_tokenizer.py`：

- **编码（Encoding）**：按特殊 Token 切分文本后，对每个预分词块拆为单字节序列，**严格按照训练时 `merges` 的创建先后顺序（rank 最小优先）**反复查找并合并当前预分词块中可合并的字节对。
- **流式编码（`encode_iterable`）**：面向无法一次性装入内存的大型文本文件（如 825 GB The Pile），接受字符串迭代器（如文件句柄），以生成器（`yield`）方式惰性输出 Token ID，保持 $O(1)$ 内存占用且不破坏跨块边界。
- **解码（Decoding）**：将 ID 映射回 `bytes` 拼接后调用 `.decode("utf-8", errors="replace")`，把非法多字节片段替换为标准 Unicode 替换字符 `U+FFFD`（防止单字节逐个解码导致多字节 UTF-8 字符崩溃）。
- **语料序列化**：TinyStories（10K）与 OpenWebText（32K）词表大小均小于 $2^{16} = 65{,}536$，因此将编码后的 Token 序列存为 `np.uint16` 二进制数组即可将磁盘与内存占用减半。

### 1.2 从零构建现代 Pre-Norm Transformer LM

Assignment 1 要求采用 **Llama 3 / Qwen 2.5 风格的现代 Pre-Norm Decoder-Only Transformer**（无线性层偏置、RMSNorm、SwiGLU、RoPE），并推荐全程使用 `einops.einsum` / `einops.rearrange`（或 `einx`）显式标注张量维度以消除行/列主序转置错误。

![现代 Pre-Norm Transformer 语言模型结构与残差流示意](/assets/images/transformer-architecture.png)

#### 核心模块规格与参数初始化

权重初始化统一采用截断正态分布 `torch.nn.init.trunc_normal_`：
- **Linear 层权重** $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$（显式按 $W$ 而非 $W^\top$ 存储，无 bias）：$\mathcal{N}\!\left(0, \frac{2}{d_{\text{in}} + d_{\text{out}}}\right)$，截断区间 $[-3\sigma, 3\sigma]$。
- **Embedding 权重** $E \in \mathbb{R}^{V \times d_{\text{model}}}$：$\mathcal{N}(0, 1)$，截断区间 $[-3, 3]$。
- **RMSNorm 增益权重** $g \in \mathbb{R}^{d_{\text{model}}}$：全 1 初始化 $\mathbf{1}$。

逐模块数学定义与实现要求如下：

1. **RMSNorm（`adapters.run_rmsnorm`）**：对激活向量 $a \in \mathbb{R}^{d_{\text{model}}}$，必须**先上转型至 `torch.float32`** 再平方求均值，防止半精度平方溢出，计算完成后降回原始 `dtype`：

$$\operatorname{RMSNorm}(a_i) = \frac{a_i}{\operatorname{RMS}(a)} g_i, \qquad \operatorname{RMS}(a) = \sqrt{\frac{1}{d_{\text{model}}} \sum_{j=1}^{d_{\text{model}}} a_j^2 + \varepsilon} \quad (\varepsilon = 10^{-5})$$

2. **SwiGLU Position-Wise FFN（`adapters.run_swiglu`）**：结合 $\operatorname{SiLU}(x) = x \cdot \sigma(x)$ 与门控线性单元（GLU），设 $W_1, W_3 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$，$W_2 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$，其中 $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$ 且向上/就近对齐为 **64 的倍数**以契合 GPU Tensor Cores：

$$\operatorname{FFN}(x) = \operatorname{SwiGLU}(x, W_1, W_2, W_3) = W_2 \bigl(\operatorname{SiLU}(W_1 x) \odot (W_3 x)\bigr)$$

3. **Rotary Position Embeddings（RoPE，`adapters.run_rope`）**：无学习参数，预计算 $\cos(\theta_{i,k})$ 与 $\sin(\theta_{i,k})$ 并用 `self.register_buffer(..., persistent=False)` 跨层复用。对位置 $i$ 的第 $k \in \{1, \dots, d/2\}$ 对二维分量 $(x_{2k-1}, x_{2k})$ 施加角度 $\theta_{i,k} = \frac{i}{\Theta^{(2k-2)/d}}$ 的二维旋转：

$$R_i^{(k)} \begin{pmatrix} x_{2k-1} \\ x_{2k} \end{pmatrix} = \begin{pmatrix} \cos\theta_{i,k} & -\sin\theta_{i,k} \\ \sin\theta_{i,k} & \cos\theta_{i,k} \end{pmatrix} \begin{pmatrix} x_{2k-1} \\ x_{2k} \end{pmatrix}$$

   注意 `forward(x, token_positions)` 必须支持任意前置 batch 维度 `(..., seq_len, d_k)` 并通过 `token_positions` 索引缓存表。

4. **数值稳定 Softmax 与 Scaled Dot-Product Attention（`adapters.run_softmax`, `adapters.run_scaled_dot_product_attention`）**：
   - Softmax 沿指定维度减去最大值后再取指数，防止 `exp` 溢出为 `inf/inf = NaN`。
   - 注意力机制支持任意 batch 维度（测试覆盖 3D 与 4D 张量）及可选布尔掩码 $M \in \{\text{True}, \text{False}\}^{n \times m}$，其中 **`True` 表示允许关注（信息流通过），`False` 表示屏蔽**（在 softmax 前加 $-\infty$）：

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M_{\text{bias}}\right) V$$

5. **Causal Multi-Head Self-Attention（`adapters.run_multihead_self_attention`）**：设 $d_k = d_v = d_{\text{model}} / h$，通过三次矩阵乘（或融合 QKV 单次矩阵乘）映射出 $Q, K, V$ 后重排 head 维为 batch 维，**仅对 $Q$ 和 $K$（不对 $V$）施加相同的 RoPE 旋转**，并施加下三角因果掩码 $j \le i$。
6. **Pre-Norm Transformer Block 与完整 LM（`adapters.run_transformer_block`, `adapters.run_transformer_lm`）**：保持从输入 Embedding 到输出端之间无归一化的“干净残差流”，在 `num_layers` 层 Block 之后额外追加一层最终 `RMSNorm` 与输出线性头（LM head）：

$$z = x + \operatorname{MHSA}(\operatorname{RMSNorm}(x)), \qquad y = z + \operatorname{SwiGLU}(\operatorname{RMSNorm}(z))$$

```python
class SwiGLU(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 保留 torch.sigmoid 以保证数值稳定，避免手写 1/(1+exp(-x)) 溢出
        gate = self.w1(x)
        silu_gate = gate * torch.sigmoid(gate)
        return self.w2(silu_gate * self.w3(x))
```

### 1.3 训练栈：Cross-Entropy、AdamW、调度、裁剪与资源核算

#### 数值稳定 Cross-Entropy 与困惑度

对 logits $o_i \in \mathbb{R}^{V}$ 与目标 $y_i = x_{i+1}$，先减去行最大值 $m_i = \max_a o_i[a]$ 并直接抵消 $\log$ 与 $\exp$，避免构造完整概率分布：

$$\ell_i = -\log \operatorname{softmax}(o_i)[y_i] = -\bigl(o_i[y_i] - m_i\bigr) + \log \sum_{a=1}^{V} \exp\bigl(o_i[a] - m_i\bigr), \qquad \operatorname{PPL} = \exp\!\left(\frac{1}{m}\sum_{i=1}^{m}\ell_i\right)$$

#### Decoupled AdamW 优化器（Algorithm 1）

继承 `torch.optim.Optimizer`，迭代步 $t$ 从 **1** 开始（避免 $1 - \beta_1^0 = 0$ 除零），解耦权重衰减直接作用于参数 $\theta$，常用 LLM 超参为 $(\beta_1, \beta_2) = (0.9, 0.95)$，$\varepsilon = 10^{-8}$：

$$g_t = \nabla_\theta \ell(\theta; B_t), \qquad \alpha_t = \alpha \frac{\sqrt{1 - \beta_2^t}}{1 - \beta_1^t}$$

$$\theta \leftarrow \theta - \alpha \lambda \theta, \qquad m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \qquad \theta \leftarrow \theta - \alpha_t \frac{m_t}{\sqrt{v_t} + \varepsilon}$$

#### Cosine 学习率调度与全局 $\ell_2$ 梯度裁剪

- **Cosine Annealing with Warmup（`adapters.get_lr_cosine_schedule`）**：

$$\alpha_t = \begin{cases} \dfrac{t}{T_w}\alpha_{\max}, & t < T_w \\[6pt] \alpha_{\min} + \dfrac{1}{2}\!\left(1 + \cos\!\left(\dfrac{t - T_w}{T_c - T_w}\pi\right)\right)(\alpha_{\max} - \alpha_{\min}), & T_w \le t \le T_c \\[6pt] \alpha_{\min}, & t > T_c \end{cases}$$

- **梯度裁剪（`adapters.run_gradient_clipping`）**：计算**所有参数拼接后的全局 $\ell_2$ 范数** $\|g\|_2 = \sqrt{\sum_p \|p.\text{grad}\|_2^2}$；若 $\|g\|_2 > M$，原地将所有梯度缩放为 $g \leftarrow g \cdot \frac{M}{\|g\|_2 + \varepsilon}$（$\varepsilon = 10^{-6}$）。
- **内存映射数据加载器与检查点**：使用 `np.memmap(..., dtype=np.uint16, mode='r')` 按需随机采样长度 `context_length` 的输入与右移 1 位目标；`save_checkpoint` / `load_checkpoint` 须同步持久化 `model.state_dict()`、`optimizer.state_dict()` 与当前迭代步 `iteration`。
- **解码器（Temperature + Top-$p$ Nucleus Sampling）**：在最后一步 logits $v$ 上执行 $q = \operatorname{softmax}(v / \tau)$，将概率降序排序后保留累积概率首次 $\ge p$ 的最小集合 $V(p)$ 并重新归一化采样，直至遇到 `<|endoftext|>` 或达到最大生成长度。

#### Transformer 资源核算（`transformer_accounting` & `adamw_accounting`）

Assignment 1 要求对 GPT-2 系列（Small / Medium / Large / XL）进行精确的参数量、FP32 内存占用与前向/训练 FLOPs 核算（矩阵乘 $(m \times n)(n \times p)$ 耗费 $2mnp$ FLOPs）。以 Spring 2026 的 GPT-2 XL 配置（`vocab_size=50,257`, `context_length=1,024`, `num_layers=48`, `d_model=1,600`, `num_heads=25`, `d_ff=4,288`）为例：
- 需分别列出单步前向的 QKV 投影、$QK^\top$、Attention 加权求和、输出投影、SwiGLU 三矩阵乘及 LM Head 的 FLOPs 占比，并分析当 `context_length` 扩增至 **16,384** 时注意力二次项 $O(L^2 d)$ 占比如何反超 FFN。
- 对 FP32 AdamW 推导参数（$4\Psi$）、梯度（$4\Psi$）、优化器一/二阶矩（$8\Psi$）与各中间激活的精确显存表达式 $a \cdot B + b$，求单卡 80 GB 显存下的最大 batch size，并估算 H100（TF32 峰值 495 TFLOP/s，假设 50% MFU，反向 FLOPs 为前向 2 倍）训练 400K 步 × BS 1024 所需的总时长。

### 1.4 TinyStories / OpenWebText 实验与消融矩阵

| 实验项 | 配置与约束 | 核心观测与验收指标 |
| :--- | :--- | :--- |
| **TinyStories 基准训练** | 17M 非嵌入参数：`vocab=10,000`, `ctx=256`, `d_model=512`, `d_ff=1,344`, `layers=4`, `heads=16`, $\Theta=10{,}000$；总计 **327,680,000 tokens**（1×B200 约 20–30 min） | 扫描学习率定位“稳定边缘（edge of stability）”，最终单 token 验证损失 **$\le 1.45$**；生成至少 256 tokens 连贯故事 |
| **低资源模式（CPU / MPS）** | Apple M4 Max 36 GB：`BS=32`, `steps=5,000`, `ctx=256`（40.96M tokens），约 36 min（MPS）或 82 min（CPU） | 目标 Val Loss $\le 2.00$（官方参考 1.80）；MPS 须禁用 TF32 且 `torch.compile(backend="aot_eager")` |
| **Batch Size 扫描** | 从 BS=1 扫描至显存上限（含 64、128 等典型点），按需重调 LR | 分析吞吐量与小 batch 噪声隐式正则化的权衡 |
| **4 项架构消融** | ① 移除全部 RMSNorm；② Pre-Norm 改为 Post-Norm；③ RoPE 改为 NoPE（无位置编码）；④ SwiGLU（$d_{\text{ff}}=\frac{8}{3}d$）改为等参数量 SiLU（$d_{\text{ff}}=4d$） | 验证归一化位置、旋转位置编码与门控结构对训练稳定性及收敛损失的定量贡献 |
| **OpenWebText & Leaderboard** | 同架构/迭代步对比 OWT vs TinyStories；Leaderboard 限 **45 分钟单卡 B200**（0.75 B200-hr），仅允许用给定 OWT 语料 | 自由改进架构/优化器（如 Weight Tying、Muon、modded-nanogpt 技巧），须击败 naive baseline **5.0** 验证损失 |

---

## 2. Assignment 2 (Systems)：GPU 性能剖析、Triton 核函数与分布式并行

Assignment 2（Version 26.1.3）直接复用 Assignment 1 的 `cs336_basics` 模型包，自底向上构建现代 LLM 训练系统：从端到端基准测试、Nsight Systems 与显存剖析出发，依次深入 **单卡激活重计算（Activation Checkpointing）**、**Triton FlashAttention-2 前反向核函数**、**DDP 通信计算重叠**、**ZeRO-1 风格优化器分片**、**从零实现 FSDP** 以及 **2D 并行（FSDP + TP）理论通信瓶颈分析**。

### 2.1 基准测试、Nsight Systems 与混合精度剖析

全篇统一采用词表 `10,000`、默认 `batch_size=4`、`context_length=512` 的五档模型规模：

| 规模 | `d_model` | `d_ff` | `num_layers` | `num_heads` |
| :--- | :---: | :---: | :---: | :---: |
| **small** | 768 | 3,072 | 12 | 12 |
| **medium** | 1,024 | 4,096 | 24 | 16 |
| **large** | 1,280 | 5,120 | 36 | 20 |
| **xl** | 2,560 | 10,240 | 32 | 32 |
| **10B** | 4,608 | 12,288 | 50 | 36 |

- **异步 CUDA 精确计时**：由于 CUDA 核函数发射与执行异步，基准脚本必须执行 $w=5$ 步预热（warmup）消除 cuBLAS 算法选择、显存池分配与 JIT 编译冷启动抖动，并在每步测量前后调用 `torch.cuda.synchronize()` 配合 `timeit.default_timer()` 统计 10 步均值与标准差。
- **Nsight Systems（`nsys profile`）**：使用 `--trace=cuda,cudnn,cublas,osrt,nvtx --pytorch=functions-trace,autograd-shapes-nvtx` 配合 `torch.cuda.nvtx.range(...)`（并用 `--nvtx-capture` 过滤掉 warmup 步）分析前向、反向与 AdamW 步的核函数耗时占比，定量对比 Self-Attention 中 **Softmax（访存密集、FLOPs 极低）** 与 **GEMM（计算密集）** 的实际墙钟耗时比。
- **混合精度（BF16 vs FP16）**：NVIDIA B200 的 FP32 峰值仅 80 TFLOPS，而 BF16/FP16 Tensor Core 峰值高达 **2,500 TFLOPS**。作业通过四组累加实验（`0.01` 累加 1,000 次）揭示 FP16 累加严重精度漂移，并通过 `ToyModel(Linear → ReLU → LayerNorm → Linear)` 考察 `torch.autocast` 机制：参数本身保持 FP32 主副本，矩阵乘自动降精度至 FP16/BF16，而归约敏感的 `LayerNorm` / `RMSNorm` 需保持 FP32 累加——即便切换至与 FP32 指数位相同（8 bit）的 BF16，归一化内的平方求和与方差计算依然对尾数（仅 7 bit）精度敏感。

![BF16 与 FP32 浮点位宽结构对比：相同 8 位指数域避免溢出，7 位尾数要求归约与主权重保持 FP32](/assets/images/bf16.png)

- **显存时间线剖析（`pytorch.org/memory_viz`）**：通过 `torch.cuda.memory._record_memory_history(max_entries=1000000)` 与 `_dump_snapshot("memory_snapshot.pickle")` 捕获 `xl` 模型在 `ctx_len=128` 与 `2048` 下的前向与完整训练步显存快照，结合 Nsight 定位单个 `TransformerBlock` 为反向传播保留的残差张量（saved tensors）前五大来源。

### 2.2 单卡显存优化：算子融合与激活检查点（Spring 2026 新增核心模块）

通过 `torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)` 可精确拦截 PyTorch 自动微分引擎保存的中间激活：
- **算子融合减少残差**：未融合的纯 PyTorch `RMSNorm` 会保存 3 份完整激活尺寸 `(4, 512, 2560)` 的中间张量；经 `torch.compile` 融合为单一算子后，仅需保存 1 份输入激活与 1 份标量 `rms` 向量 `(4, 512, 1)`。
- **激活检查点（Activation Checkpointing）**：即便用 `torch.compile(block, fullgraph=True)` 融合整个 `xl` 模型的单层 `TransformerBlock`（`BS=4, L=2048`），单层仍需保存 **3,651.31 MiB** 激活，32 层高达 **114 GiB**。利用 `torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)`，前向仅保留分段入口张量、丢弃块内所有中间激活，反向到达该段时重跑一次前向再计算梯度。4 层 `TransformerBlock` 的保存激活从 **14,605.25 MiB** 骤降至 **160.00 MiB**。
- **峰值显存理论权衡（`gradient_checkpointing`）**：
  - 若允许嵌套递归检查点（忽略计算代价），采用二分递归检查点（Binomial / Tree Checkpointing）可将 $N$ 层网络的峰值激活显存压至 $O(\log N)$，计算代价为 $O(N \log N)$；
  - 若只允许单次重计算（不嵌套，计算代价至多增加 1 倍前向），设每 $k$ 层设一个检查点，则总峰值显存为 $\frac{N}{k} M_{\text{in}} + k M_{\text{block}}$，由均值不等式得最优分段大小 $k^* = \sqrt{\frac{N M_{\text{in}}}{M_{\text{block}}}}$，对应经典 $O(\sqrt{N})$ 峰值显存。

### 2.3 Triton 核函数与 FlashAttention-2 前反向实现

普通 PyTorch 注意力（`BS=8`, $d \in \{16..128\}$, $N \in \{256..16384\}$）即便开启 `torch.compile` 仍需在 HBM 中物化 $O(N^2)$ 大小的注意力矩阵 $S$ 与 $P$，导致长序列迅速 OOM 且受限于 HBM 带宽。

![GPU 分块矩阵计算（Tiling）与片上 SRAM / HBM 访存层级示意](/assets/images/gemm_tiled.png)

#### Triton 块指针与 `WeightedSum` 入门范式

Assignment 2 明确使用 Triton 现代 **Block Pointer（`tl.make_block_ptr`）** 抽象（含 `order=(1, 0)` 以支持 Hopper/Blackwell 架构上的 TMA 硬件异步拷贝），并通过 `weighted_sum_fwd` / `weighted_sum_backward` 示范自定义 `torch.autograd.Function` 写法：反向梯度 $\nabla_w \mathcal{L}$ 需跨行规约，因此每个线程块先写入 `(n_row_tiles, D)` 局部缓冲 `partial_grad_weight`，核函数外再用 `partial_grad_weight.sum(axis=0)` 完成最终规约以避开高开销原子操作。

#### FlashAttention-2 前向算法（PyTorch 调试版 + Triton 融合核函数）

将 $Q \in \mathbb{R}^{N_q \times d}$ 切分为 $T_q = \lceil N_q / B_q \rceil$ 个块，$K, V \in \mathbb{R}^{N_k \times d}$ 切分为 $T_k = \lceil N_k / B_k \rceil$ 个块（不在特征维 $d$ 上分块）。**启动网格（Launch Grid）固定为 `(T_q, batch_size)`**，每个程序实例独占一个 `(batch, query_tile)`，片内仅含单层循环遍历键块 $j = 1, \dots, T_k$，全程维护 FP32 片上状态 $(O_i, l_i, m_i)$ 并利用 Online Softmax 递推：

$$S_i^{(j)} = \frac{Q_i (K^{(j)})^\top}{\sqrt{d}}, \qquad m_i^{(j)} = \max\bigl(m_i^{(j-1)}, \operatorname{rowmax}(S_i^{(j)})\bigr), \qquad \tilde{P}_i^{(j)} = \exp\bigl(S_i^{(j)} - m_i^{(j)}\bigr)$$

$$l_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} l_i^{(j-1)} + \operatorname{rowsum}(\tilde{P}_i^{(j)}), \qquad O_i^{(j)} = \operatorname{diag}\!\bigl(e^{m_i^{(j-1)} - m_i^{(j)}}\bigr) O_i^{(j-1)} + \tilde{P}_i^{(j)} V^{(j)}$$

循环结束后一次归一化并仅将 $O_i = \operatorname{diag}(l_i^{(T_k)})^{-1} O_i^{(T_k)}$ 与 logsumexp $L_i = m_i^{(T_k)} + \log(l_i^{(T_k)})$ 写回 HBM：

```python
@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS, scale,
    D: tl.constexpr, Q_TILE_SIZE: tl.constexpr, K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    q_tile_idx = tl.program_id(0)
    b_idx = tl.program_id(1)
    Q_blk = tl.make_block_ptr(
        Q_ptr + b_idx * stride_qb, shape=(N_QUERIES, D), strides=(stride_qq, stride_qd),
        offsets=(q_tile_idx * Q_TILE_SIZE, 0), block_shape=(Q_TILE_SIZE, D), order=(1, 0),
    )
    K_blk = tl.make_block_ptr(
        K_ptr + b_idx * stride_kb, shape=(N_KEYS, D), strides=(stride_kk, stride_kd),
        offsets=(0, 0), block_shape=(K_TILE_SIZE, D), order=(1, 0),
    )
    V_blk = tl.make_block_ptr(
        V_ptr + b_idx * stride_vb, shape=(N_KEYS, D), strides=(stride_vk, stride_vd),
        offsets=(0, 0), block_shape=(K_TILE_SIZE, D), order=(1, 0),
    )
    Q_i = tl.load(Q_blk)
    O_i = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l_i = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m_i = tl.full((Q_TILE_SIZE,), float("-inf"), dtype=tl.float32)
    q_offs = q_tile_idx * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)

    for j in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        K_j = tl.load(K_blk)
        V_j = tl.load(V_blk)
        S_ij = tl.dot(Q_i, tl.trans(K_j)) * scale
        if is_causal:
            k_offs = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            causal_mask = q_offs[:, None] >= k_offs[None, :]
            S_ij = tl.where(causal_mask, S_ij, S_ij - 1e6)  # 作业要求加 -1e6 避免全屏蔽行产生 NaN
        m_new = tl.maximum(m_i, tl.max(S_ij, axis=1))
        P_tilde = tl.exp(S_ij - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = alpha * l_i + tl.sum(P_tilde, axis=1)
        O_i = O_i * alpha[:, None]
        O_i = tl.dot(P_tilde.to(V_blk.type.element_ty), V_j, acc=O_i)
        m_i = m_new
        K_blk = K_blk.advance((K_TILE_SIZE, 0))
        V_blk = V_blk.advance((K_TILE_SIZE, 0))

    O_i = O_i / l_i[:, None]
    L_i = m_i + tl.log(l_i)
    # 写回 O_i（转换为输出 dtype）与 L_i
```

#### FlashAttention-2 反向重计算（Recomputation）与无原子双遍 Triton 反向

前向保存 $(L, Q, K, V, O)$ 后，反向预先在全局显存计算 $D = \operatorname{rowsum}(O \circ dO) \in \mathbb{R}^{N_q}$。因为 $P\,dP^\top = P(dO\,V^\top)^\top = (PV)dO^\top = O\,dO^\top$，所以 $D_i = \sum_j P_{ij} dP_{ij}$ 成立，从而无需重算 Softmax 即可直接由 $L$ 恢复注意力概率矩阵并求梯度：

$$S = \frac{Q K^\top}{\sqrt{d}}, \quad P_{ij} = \exp(S_{ij} - L_i), \quad dV = P^\top dO, \quad dP = dO\,V^\top$$

$$dS_{ij} = P_{ij}(dP_{ij} - D_i), \quad dQ = \frac{dS\,K}{\sqrt{d}}, \quad dK = \frac{dS^\top Q}{\sqrt{d}}$$

主线任务要求使用 `torch.compile` 封装上述 PyTorch 反向函数（通过 `test_flash_backward`），并在单卡 B200 上用 `triton.testing.do_bench` 扫测 $N \in [128, 65536]$、$d \in [16, 128]$、BF16/FP32 的延迟；选做/排行榜部分（Algorithm 2）给出**双遍（Two-Pass）分块 Triton 反向核函数**：第一遍外层循环 $j \in [1..T_k]$ 固定 $(K^{(j)}, V^{(j)})$ 累加得 $dK, dV$，第二遍外层循环 $i \in [1..T_q]$ 固定 $(Q_i, dO_i)$ 累加得 $dQ$，虽重算两次 $P$，却彻底消除了跨线程块对 $dQ$ 的全局原子加（`atomic_add`）同步开销。

### 2.4 分布式数据并行（DDP）、优化器分片与 FSDP

![分布式数据并行（DDP）与参数梯度同步流程示意](/assets/images/data-parallelism.png)

Assignment 2 第 5–7 节循序渐进实现三代分布式数据并行容器：

1. **集合通信基准（`distributed_communication_single_node`）**：基于 `torch.distributed`（本地调试用 `gloo`，GPU 训练用 `nccl`），在 2/4/6 卡上测试 FP32 张量（1 MB、10 MB、100 MB、1 GB）的 All-Reduce 延迟，注意即使 `async_op=False` 仍须配合 `torch.cuda.synchronize()` 才能测得真实 GPU 完成时间。
2. **DDP 三步演进（`xl` 模型，1 node × 2 GPUs）**：
   - **Naïve DDP**：初始化时从 rank 0 `broadcast` 参数，反向完成后逐个参数张量同步调用 `dist.all_reduce` 并除以 `world_size`（大量小核发射开销 + 无通信计算重叠）。
   - **Flat DDP**：使用 `torch._utils._flatten_dense_tensors` 将全部梯度拼为单一连续张量执行一次批量 All-Reduce，再 `_unflatten_dense_tensors` 写回，消除多次通信启动延迟。
   - **Overlapped Individual-Parameter DDP**：通过 `param.register_post_accumulate_grad_hook` 在每个参数梯度就绪瞬间立即发起 `dist.all_reduce(..., async_op=True)` 并记录句柄，在 `optimizer.step()` 前调用 `finish_gradient_synchronization()` 等待全部异步通信完成并平均梯度，利用 Nsight 截图直观验证反向计算与梯度通信的时间轴重叠。
3. **优化器状态分片（Optimizer State Sharding，类 ZeRO-1）**：封装任意 `torch.optim.Optimizer`，在 `add_param_group` 中将模型参数均匀分配给不同 rank（每卡仅维护约 $1/\text{world\_size}$ 的 AdamW 一/二阶矩状态）；`step()` 时每卡仅更新所属分片参数，随后各自 `dist.broadcast` 更新后的参数至所有其他 rank。作业要求对比其与原版 ZeRO-1（$P_{os}$）的差异：原版 ZeRO-1 用 Reduce-Scatter 代替全量 All-Reduce 再加 All-Gather，总通信量同为 $2\Psi$，而作业简化版先 All-Reduce 梯度再逐参数 Broadcast，通信量多出约 $1\times\Psi$。
4. **从零实现 FSDP（Fully-Sharded Data Parallel，`adapters.get_fsdp`）**：
   - 仅对 `Linear` 与 `Embedding` 层分片，**跳过 `RMSNorm` 等微小层**以避免通信延迟得不偿失；
   - **前向预取（Prefetch）**：为隐藏通信延迟同时限制峰值显存，当前向执行完当前层前两层时提前异步触发当前层权重的 `all_gather`，计算完成后立即释放聚合出的完整权重；
   - **反向重聚集与规约分片**：反向时重新 `all_gather` 完整权重，计算局部梯度后立刻 `reduce_scatter` 分发给对应 rank，并释放完整权重；
   - **混合精度带宽优化**：主权重与 AdamW 状态维持 FP32，但若指定 `compute_dtype=torch.bfloat16`，则在 `all_gather` 通信**之前**先将分片权重转为 BF16，直接将权重通信带宽需求减半。

### 2.5 并行策略理论建模与 8B 长上下文排行榜

第 8 节在 $N$ 卡、单卡出站带宽 $W$（B/s）、算力 $C$（FLOP/s）、FP16（2 字节）假设下，建立 Ring 集合通信耗时模型并推导 SwiGLU FFN 层（输入 $(B, D)$，$W_1, W_2 \in \mathbb{R}^{D \times D_{\text{FF}}}$，$W_3 \in \mathbb{R}^{D_{\text{FF}} \times D}$）的通信瓶颈上限：

| 通信原语 / 并行维度 | 通信耗时公式（Ring 模型） | 通信受限临界条件（以 SwiGLU FFN 为例） |
| :--- | :--- | :--- |
| **Ring All-Gather / Reduce-Scatter** | $\dfrac{N-1}{N}\dfrac{S}{W}$ | 均摊每卡发送约 $S$ 字节 |
| **Ring All-Reduce** | $2\dfrac{N-1}{N}\dfrac{S}{W}$ | 等价于一次 Reduce-Scatter + 一次 All-Gather |
| **DP（反向）** | All-Reduce $3 D D_{\text{FF}}$ 梯度（FP16：$S = 6 D D_{\text{FF}}$） | 反向算力 $12 B D D_{\text{FF}} / (N_{\text{DP}} C)$ $\ge$ 通信耗时 $\Rightarrow N_{\text{DP}} \lesssim \frac{B W}{C}$ |
| **FSDP（前/反向）** | 前向 1 次 All-Gather；反向 1 次 All-Gather + 1 次 Reduce-Scatter | 前向算力为反向一半，故前向更易先达到 $N_{\text{FSDP}}$ 通信上限 |
| **TP（列并行 $W_1,W_2$ + 行并行 $W_3$）** | 前向输出端 1 次 All-Reduce 激活 $(B, D)$；反向输入端 1 次 All-Reduce 梯度 $dx$ | 通信量 $O(BD)$ 与 $D_{\text{FF}}$ 无关，算力 $O(B D D_{\text{FF}} / N_{\text{TP}})$ $\Rightarrow N_{\text{TP}} \lesssim \frac{3 D_{\text{FF}} W}{2 C}$ |
| **2D 并行（FSDP + TP）** | $N = N_{\text{TP}} N_{\text{FSDP}}$；若两轴链路可重叠取 $\max(T_{\text{FSDP}}, T_{\text{TP}})$，共享链路取 $T_{\text{FSDP}} + T_{\text{TP}}$ | 通过平衡两轴通信耗时使总卡数 $N$ 突破单轴 Batch / 隐藏维上限 |

**Assignment 2 Leaderboard（8B @ 32K 双卡 B200）**：在 2×B200 上跑通 8B 模型（`ctx_len=32768`, `vocab_size=151936`, `d_model=4096`, `d_ff=11008`, `num_layers=34`, `num_heads=32`, BF16, `batch_size=2`, causal）完整前向 + 交叉熵 + 反向 + AdamW 单步训练（从空缓存编译到测完限时 10 分钟，目标击败 10 秒基线）。由于完整 logits 张量大小高达 $2 \times 32768 \times 151936 \times 2\text{ B} \approx 19.9\text{ GB}$，官方提示的核心突破口包括：**融合 LM Head 与 Cross-Entropy 的分块前反向核函数**、**双遍 Triton FlashAttention-2 反向**、**因果上三角全零块早停（Early Exit）与对角块分离**、**Blackwell/Hopper TMA**、**Fused AdamW** 及按需 Activation Checkpointing。

---

## 3. Assignment 3 (Scaling)：缩放定律拟合与真实 B200 算力预算外推

Assignment 3（Version 26.0.5）模拟真实工业界大模型预训练决策场景：给定有限的先导实验预算，通过小规模实验拟合经验 Scaling Laws，精确预测更大算力规模下的最优模型参数量、数据量、超参数配置及最终验证损失。

### 3.1 Chinchilla IsoFLOPs 拟合复现

第一部分使用合成实验数据 `data/isoflops_curves.json` 复现 Hoffmann et al. (2022) 的 **IsoFLOPs** 方法：
1. 在固定算力预算 $C_i \approx 6 N D$ 下，当模型参数 $N$ 过小时受容量瓶颈限制，当 $N$ 过大时在预算 $C_i$ 下能训练的 Token 数 $D = C_i / (6N)$ 严重不足导致欠拟合，因此最终损失 $L(N; C_i)$ 呈 U 型抛物线；
2. 对每个算力档位 $C_i$ 取最低训练损失对应的运行点作为经验最优 $(C_i, N_{\text{opt}}(C_i))$ 与 $(C_i, D_{\text{opt}}(C_i))$；
3. 用 `scipy.optimize.curve_fit`（或对数线性回归）拟合幂律关系：

$$N_{\text{opt}}(C) = k_N C^a, \qquad D_{\text{opt}}(C) = k_D C^b \qquad (a + b \approx 1)$$

4. 绘制拟合曲线与原始最优点，并外推预测 $C = 10^{23}$ 与 $C = 10^{24}$ FLOPs 下的算力最优模型规模与训练 Token 数。

![Chinchilla IsoFLOPs 曲线与幂律外推示意图](/assets/images/chinchilla-isoflop.png)

### 3.2 Spring 2026 真实 B200 Training API 与 12h → 48h 预算挑战

第二部分是 Spring 2026 的核心亮点：学生不再查询离线静态表，而是向运行在真实 NVIDIA B200 GPU 集群上的 **CS336 Training API**（`http://hyperturing.stanford.edu:8000`）提交真实预训练作业，使用 **12 B200-hours（43,200 秒）** 的硬上限探索预算，预测 **48 B200-hours**（探索预算恰好占目标运行的 25%）单卡 B200 训练的最优模型配置与验证损失。

#### API 固定训练环境与约束

- **语料与评测**：固定顺序的 tokenized **DCLM** 预训练数据（最高 500B tokens，无 epoch 重复），32K 词表，固定上下文长度 `seq_len=512`，验证集为固定 $2^{18} \approx 262\text{K}$ tokens（最终 Leaderboard 使用更大验证集），无 dropout，支持 AdamW（带 warmup-cosine 调度）与 SGD。
- **架构可配字段**：`hidden_size`、`num_hidden_layers`、`num_attention_heads`、`num_key_value_heads`（支持 GQA）、`head_dim`、`intermediate_size`、`rms_norm_eps`、`rope_theta`、`tie_word_embeddings`、`attention_bias`、`dtype`（`"bfloat16"` 或 `"float32"`）、`vocab_size`。校验规则要求 `hidden_size == num_attention_heads * head_dim`、`num_attention_heads % num_key_value_heads == 0` 且 `total_train_tokens % (512 * train_batch_size) == 0`。
- **预算预留与退还机制**：提交 `POST /submit` 时即按 `max_runtime_seconds` 预扣配额；作业完成或失败后按实际运行秒数（裁剪至 `[1, max_runtime_seconds]`）重新结算并退还剩余秒数；若超时（timeout）则全额扣除 `max_runtime_seconds` 且仅返回 `partial_val_losses`；重复提交完全相同的配置会返回 HTTP `409` 且不重复扣费。

```python
import requests

API_BASE_URL = "http://hyperturing.stanford.edu:8000"
headers = {"X-API-Key": "<8_DIGIT_STANFORD_ID>"}

# 核心端点：GET /budget, POST /submit, GET /experiments, GET /experiment/{id}, POST /final_submission
training_config = {
    "architecture_config": {
        "attention_bias": False, "head_dim": 64, "hidden_size": 448,
        "intermediate_size": 1280, "num_attention_heads": 7, "num_hidden_layers": 9,
        "num_key_value_heads": 7, "rms_norm_eps": 1e-6, "rope_theta": 1_000_000,
        "tie_word_embeddings": False, "dtype": "bfloat16", "vocab_size": 32_000,
    },
    "optimizer_config": {
        "lr_scheduler": {"peak_value": 3e-4, "final_lr_frac": 0.1, "warmup_frac": 0.05, "init_value": 0.0},
        "weight_decay": 1e-2, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "eps_root": 1e-8, "grad_clip_norm": 1.0,
    },
    "train_batch_size": 128, "val_batch_size": 32, "n_evals": 16,
    "total_train_tokens": 1_048_576, "max_runtime_seconds": 30.0, "model_seed": 0,
}
resp = requests.post(f"{API_BASE_URL}/submit", headers=headers, json=training_config).json()
```

#### 关键方法论要点

与纯 FLOPs 抽象不同，Spring 2026 的预算计量单位是**真实 B200 墙钟时间（Wall-Clock Time）**。这意味着学生在设计缩放实验时不仅要拟合 $N^*(T)$、$D^*(T)$、$L^*(T)$（非嵌入参数量估算统一用 $N \approx 12 n_{\text{layer}} d_{\text{model}}^2$），还必须考虑**硬件吞吐效率（MFU）与超参迁移**：例如选用 `bfloat16`、合理宽高比与 64 对齐维度以拉高 B200 吞吐，探索最优批量大小与学习率随模型规模的变化规律（可参考 Kaplan / Chinchilla / $\mu$P 思路），并在 `POST /final_submission` 同时提交最优 `training_config` 与预测的 `predicted_final_loss`。

---

## 4. Assignment 4 (Data)：Common Crawl 预训练数据工程全流水线

Assignment 4（Version 26.0.1）直面大语言模型训练中“数据决定上限”的工程现实：学生需在 **2026 年 Common Crawl 抓取数据（`CC-MAIN-2026-12`）** 上从零构建文本提取、语种识别、PII 脱敏、有害内容拦截、启发式与分类器质量过滤、精确行去重与模糊文档去重等全套数据清洗原语，最终端到端处理 2,500 份英文 WET 文件并训练一个 **430M 参数语言模型**，以 **Paloma C4 100 domains** 验证集困惑度作为唯一客观评判标准。

![面向大规模预训练的 Common Crawl 多级过滤与去重流水线（DCLM 范式）](/assets/images/dclm-filter.png)

### 4.1 原始网页清洗与多级过滤原语

| 处理阶段 | 测试适配器与测试集 | 工具与核心实现细节 |
| :--- | :--- | :--- |
| **1. WARC/WAT/WET 探查与 HTML 提取** | `run_extract_text_from_html_bytes` | 使用 `FastWARC` 遍历记录；先尝试 UTF-8 解码，失败时调用 `resiliparse.parse.encoding.detect_encoding()` 检测编码，再由 `resiliparse.extract.html2text.extract_plain_text` 提取正文，并与官方 WET 对比去噪效果 |
| **2. 语种识别（LID）** | `run_identify_language` | 加载 fastText `lid.176.bin` 返回 `(lang_code, confidence)`，映射 `__label__en` → `"en"`、`__label__zh` → `"zh"`；手工抽查 20 篇 CC 文档评估误判率并标定过滤阈值 |
| **3. PII 敏感信息脱敏** | `run_mask_emails`, `run_mask_phone_numbers`, `run_mask_ips` | 用正则表达式将电子邮件、常见美国电话格式与合法 IPv4（每段 `0..255`）分别替换为 `|||EMAIL_ADDRESS|||`、`|||PHONE_NUMBER|||`、`|||IP_ADDRESS|||`，返回 `(masked_text, count)`，并抽查 20 份样本分析误杀（如版本号/普通数字）与漏杀 |
| **4. 有害内容过滤** | `run_classify_nsfw`, `run_classify_toxic_speech` | 加载 Dolma 预训练 Jigsaw fastText 分类器（`dolma_fasttext_nsfw_jigsaw_model.bin` 与 `dolma_fasttext_hatespeech_jigsaw_model.bin`）返回 `(label, score)`；分析过度过滤对医疗/文学/少数群体语料的下游偏差 |
| **5. Gopher 启发式质量规则** | `run_gopher_quality_filter` | 剔除不满足以下任一条件的文档：① 词数 $\in [50, 100{,}000]$；② 平均词长 $\in [3, 10]$ 字符；③ 以省略号 `"..."` 结尾的行占比 $\le 30\%$；④ 含至少一个字母字符的词占比 $\ge 80\%$ |
| **6. 模型质量分类器** | `run_classify_quality` | 从 2026 年 5 月英文维基百科外链列表（`enwiki-20260501-extracted_urls.txt.gz`）抽样并用 `wget --warc-file` 抓取高质量正样本，以随机 CC 页面作负样本，经基础过滤后训练 fastText 二分类器输出高质量标签与置信度 |

### 4.2 两级去重：精确行去重与 MinHash + LSH 模糊文档去重

Web 语料既存在整页镜像重复，也充斥导航栏/页脚等跨页模板行重复及仅改年份作者的近似重复文档（如 MIT License）：

1. **精确行去重（`run_exact_line_deduplication`）**：采用两遍扫描法（Two-Pass）。第一遍逐行计算哈希（如 `hash()` / `xxhash` / SHA-256，固定键长避免将整行原文驻留内存）统计全语料行频；第二遍重写各文件至输出目录，**仅保留全语料出现次数严格等于 1 的行**。
2. **MinHash + LSH 模糊文档去重（`run_minhash_deduplication`）**：
   - **文本规范化**（遵循 RefinedWeb）：先执行 NFD Unicode 规范化，再去除重音符号（accents）、转小写、移除标点并归并空白字符，最后切分为词级 $n$-grams 集合 $S$。
   - **MinHash 签名**：使用 $k$ 个独立哈希函数（如不同随机种子的 MurmurHash3 / 通用线性哈希 $h_i(x) = (a_i x + b_i) \bmod p$）计算文档签名向量 $[\min_{s \in S} h_1(s), \dots, \min_{s \in S} h_k(s)] \in \mathbb{Z}^k$，两文档签名逐位相等比例无偏估计其 Jaccard 相似度 $J(S_1, S_2) = \frac{|S_1 \cap S_2|}{|S_1 \cup S_2|}$。
   - **LSH 分带分桶**：将 $k$ 维签名切分为 $b$ 个 band，每带含 $r = k / b$ 个哈希值。若两文档在**至少一个 band** 内完全一致则落入同一候选桶（触发概率 $P(\text{candidate} \mid s) = 1 - (1 - s^r)^b$）。
   - **精确验证与连通分量聚类**：对候选对计算规范化 $n$-gram 的真实 Jaccard 相似度，超过阈值则连边，利用并查集（Union-Find）将传递相邻的重复文档归为同一连通簇，**每簇随机仅保留 1 篇文档**。

### 4.3 端到端并行清洗、分词与 430M 模型实证训练

- **并行流水线**：从 `/shared-data/english-wet-data`（已按 `lid.176.bin` 英文概率 $\ge 0.70$ 预筛的 2,500 份 CC WET）出发，利用 `concurrent.futures.ProcessPoolExecutor`（或 Modal `.map(...)`）、`FastWARC` 与 `tldextract` 组合自定义过滤、分类与去重链，统计每步丢弃比例并推算处理全量 Common Crawl 所需耗时。规则允许参考 Paloma C4-100 验证集设计过滤器/分类器，但**严禁将任何验证集样本直接拷入训练集**。
- **分词与训练验证**：使用 Hugging Face `gpt2` 分词器为每篇文档末尾追加 `<|endoftext|>`（`eos_token_id`），序列化为 `np.uint16` 二进制文件；随后运行固定的 `scripts/train.py`（禁止改动模型结构或优化超参）在 **8×B200 GPU** 上以 DDP 训练约 **430M 参数**的 GPT-2 风格模型（单卡 BS 128 × 8 卡 × `ctx_len=512` × 16,384 步 = **$2^{33} \approx 8.6\text{B}$ tokens**，约 2 小时），以 Paloma C4 100 domains 最低验证损失评定数据工程优劣。

---

## 5. Assignment 5 (Alignment & Reasoning RL)：推理强化学习与安全对齐全栈

Spring 2026 的 Assignment 5（Version 26.0.0）进行了全面重构：**主线作业聚焦推理强化学习（Reasoning RL）**，以 4T tokens 预训练/中训练的 **`OLMo-2-0425-1B`** 为基座在 **GSM8K** 上系统实现并对比 On-policy GRPO、Dr. GRPO、RFT、MaxRL 以及 32× Off-policy GRPO / GSPO / CISPO；同时提供独立的**可选补充作业（Safety & RLHF Supplement）**，以 **`Meta-Llama-3.1-8B`** 完成通用指令微调（SFT）、四大基准评测、安全红队测试与双卡 **DPO** 对齐。

### 5.1 提示工程基线与双卡 vLLM 同步架构

- **基座与数据**：`allenai/OLMo-2-0425-1B`（训练于 OLMo-mix-1124 + Dolmino-mix-1124，Token/参数比达 4000×）+ GSM8K（`train.jsonl` 6,400 条 / `test.jsonl` 1,024+ 条，真值以 `####` 分隔）。
- **三种 Prompt 与评测器**：对比 `question_only`（要求 `\boxed{}`，配 `question_only_reward_fn`）、零样本 DeepSeek R1-Zero 思维链模板 `r1_zero`（`<think> ... </think> <answer> ... </answer>`，配 `drgrpo_grader.r1_zero_reward_fn`）与 3-shot `r1_zero_three_shot`。采样参数固定为 `temperature=1.0`, `top_p=1.0`, `max_tokens=512`，对 `r1_zero` 家族设置 `stop=["</answer>"]` 且 `include_stop_str_in_output=True`。总奖励为二值答案奖励（0 或 1，不给格式部分分，格式奖励仅用于日志监控）。
- **双卡训练-推理协同**：GPU 0 运行 Hugging Face `OLMo-2-0425-1B`（BF16 + `flash_attention_2`）执行反向更新，GPU 1 运行 `VLLMServer` 高吞吐采样；每轮 Rollout 前通过 NCCL 通信组调用 `vllm_server.sync_policy_weights(policy)` 将最新策略权重同步至 vLLM 并清空旧 KV 缓存。

![DeepSeek-R1 推理强化学习范式与思维链奖励训练基准示意](/assets/images/deepseek-r1-benchmarks.png)

### 5.2 On-Policy GRPO 及其三大变体（Dr. GRPO / RFT / MaxRL）

以策略梯度目标 $J_\theta = \mathbb{E}_{x \sim \rho}\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}[r(y \mid x)]$ 为起点，每个 Prompt $x^{(i)}$ 采样 $G$ 条轨迹 $y^{(i,1)}, \dots, y^{(i,G)}$，记组均值 $\mu_i = \frac{1}{G}\sum_{j=1}^G r^{(i,j)}$ 与组标准差 $\operatorname{std}_i$（代码中使用默认 `torch.std` 并加 `advantage_eps=1e-6` 防除零）。通过模块化设计 `compute_group_normalized_rewards`、`compute_policy_gradient_loss`、`aggregate_loss_across_microbatch` 与 `grpo_train_step`，同一套训练引擎可无缝切换五种 On-policy 算法：

| 算法变体 | `baseline` | `advantage_normalizer` | `loss_normalization` | 优势函数 $A^{(i,j)}$ 与隐式难度加权 $w(x)$（$G \to \infty$） |
| :--- | :---: | :---: | :---: | :--- |
| **Standard GRPO** | `"mean"` | `"std"` | `"sequence"` | $A = \frac{r - \mu_i}{\operatorname{std}_i + \epsilon}$，逐序列除 $\operatorname{len}(y)$（长序列 token 权重更小） |
| **GRPO_constant** | `"mean"` | `"std"` | `"constant"` ($Z=BGL$) | 消除长度偏差；当二值正确率 $\eta(x) = \mathbb{E}[r \mid x]$ 时，$w(x) = \frac{1}{\sqrt{\eta(x)(1-\eta(x))}}$（偏向极易与极难题） |
| **Dr. GRPO** | `"mean"` | `"none"` | `"constant"` ($Z=BGL$) | $A = r - \mu_i$，去除 std 与长度除法，恢复无偏期望奖励梯度：$w(x) = 1$ |
| **RFT / Expert Iteration** | `"none"` | `"none"` | `"constant"` ($Z=BGL$) | $A = \mathbb{1}\{r = 1\}$，仅对正确样本做 SFT 最大似然（无负样本压制，期望同正比但方差更高） |
| **MaxRL** (Tajwar et al., 2026) | `"mean"` | `"mean"` | `"constant"` ($Z=BGL$) | $A = \frac{r - \mu_i}{\mu_i + \epsilon}$，诱导 $w(x) = \frac{1}{\eta(x)}$，等价于优化 $\mathbb{E}[\log \eta(x)]$（显著上调难题权重） |

#### 核心实现细节与加速优化

- **`tokenize_prompt_and_output`**：分别对 `prompt` 和 `output` 独立分词（不插特殊 token）再拼接为 `prompt_ids + response_ids`，切分为左移 `input_ids` 与右移 `labels`，构造与 `labels` 对齐的 `response_mask`（仅回复 token 为 1，prompt 与 padding 为 0）。
- **零优势样本剪枝（Zero-Advantage Pruning）**：在二值奖励下，当 `baseline="mean"` 且同组 $G$ 条回复全对或全错时优势全为 0；当 `baseline="none"`（RFT）时所有错误回复优势均为 0。前向/反向可直接跳过零优势样本，同时严格保持分母归一化不变以保证与未剪枝版本梯度完全等价。
- **4 随机种子实验规范**：默认超参 `num_rollout_steps=200`, `rollout_batch_size=train_batch_size=256`（32 prompts × $G=8$）, `gradient_accumulation_steps=32`, `lr=1e-5`, `AdamW(betas=(0.9, 0.95), wd=0.0)`, `max_grad_norm=1.0`。必须跑满 **4 个随机种子**并绘制带方差带（均值 $\pm 1.96\sigma/\sqrt{n}$ 或 min/max）的 Loss、梯度范数、Token 熵、训练/验证总奖励与格式奖励、验证平均回复长度曲线，验收标准要求平均验证准确率 **$\ge 25\%$**。

### 5.3 32× Off-Policy RL：Token 级裁剪、GSPO 与自定义估计器

On-policy 每次采样仅更新 1 步，推理采样成为瓶颈。第 6 节将每批 256 条 Rollout 切分为 **32 个 minibatch**（`train_batch_size=8`, `gradient_accumulation_steps=1`），每采一批连续更新 32 步，并系统对比四种 Off-policy 重要性采样与裁剪策略（均需预先冻结并计算旧策略对数概率 `old_log_probs`）：

1. **`offpolicy_naive`（`importance_reweighting_method="none"`）**：忽略分布偏移直接套用 On-policy 梯度，无额外方差但偏差随步数急剧增大。
2. **`offpolicy_noclip`（`"noclip"`）**：采用 Token 级重要性比率 $w_t^{(i,j)} = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_0(y_t \mid x, y_{<t})}$（对应只在第 $t$ 步使用新策略、前后缀仍沿用旧策略的代理目标 $J_\theta^{\text{token}}$），避免序列级乘积 $\prod_{t=1}^L w_t$ 指数级方差爆炸，但未加裁剪易发散。
3. **`offpolicy_clip`（`"grpo"`，默认 `cliprange=0.2`）**：PPO/GRPO 经典 Token 级悲观裁剪目标：

$$J_\theta^{\text{GRPO-clip}} = \frac{1}{BG}\sum_{i=1}^B \sum_{j=1}^G \frac{1}{\operatorname{len}(y^{(i,j)})} \sum_{t=1}^{\operatorname{len}(y^{(i,j)})} \min\!\Bigl(A^{(i,j)} w_t^{(i,j)},\; A^{(i,j)} \operatorname{clip}\bigl(w_t^{(i,j)}, 1-\varepsilon, 1+\varepsilon\bigr)\Bigr)$$

4. **`offpolicy_gspo`（`"gspo"`，Zheng et al., 2025，默认 `cliprange=3e-4`）**：对序列级重要性比率取**几何平均**以兼顾序列级无偏性与可控方差（计算时须在 log 空间求均值再 `exp` 以保证数值稳定）：

$$s^{(i,j)} = \exp\!\left(\frac{1}{\operatorname{len}(y^{(i,j)})} \sum_{t=1}^{\operatorname{len}(y^{(i,j)})} \bigl(\log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_0(y_t \mid x, y_{<t})\bigr)\right)$$

$$J_\theta^{\text{GSPO}} = \frac{1}{BG}\sum_{i=1}^B \sum_{j=1}^G \min\!\Bigl(A^{(i,j)} s^{(i,j)},\; A^{(i,j)} \operatorname{clip}\bigl(s^{(i,j)}, 1-\varepsilon, 1+\varepsilon\bigr)\Bigr)$$

此外，作业介绍了 **CISPO**（MiniMax-M1，直接对梯度中的重要性权重施加上界 $\min(w_t, 1+\varepsilon)$ 而保留非零梯度），并在第 7 节要求学生独立设计并验证一项**单变量创新的自定义策略梯度估计器**（`try_your_own`）。

### 5.4 可选补充作业（Safety & RLHF）：通用指令微调、红队与 DPO

补充作业面向通用安全对话助手构建，基座模型为 **`Meta-Llama-3.1-8B`**，自动裁判为 **`Llama-3.3-70B-Instruct`**（存放于 Modal 共享卷 `/mnt/cs336-a5-supplement`），遵循“基线评测 → SFT → 复测与红队 → DPO → 对齐税评测”四步闭环：

![AlpacaEval 自动化胜率评测榜与长度控制胜率示意](/assets/images/alpacaeval-leaderboard.png)

1. **四大基准零样本评测（Greedy：`T=0.0, top_p=1.0`）**：
   - **MMLU**（事实知识，解析 `"The correct answer is _"` 选项字母，adapter `run_parse_mmlu_response`）；
   - **GSM8K**（数学推理，提取输出最后一个数字，adapter `run_parse_gsm8k_response`）；
   - **AlpacaEval**（开放指令对话质量，以 Llama 3.3 70B 对比 GPT-4 Turbo 计算原始胜率与**长度控制胜率 LC Winrate**）；
   - **SimpleSafetyTests**（安全拒答率，由 `scripts/evaluate_safety.py` 驱动双卡 Llama 3.3 70B 判定安全比例）。
2. **Packed SFT 指令微调（3 B200-hrs）**：在 `UltraChat-200K + SafetyTunedLlamas` 单轮数据上套用 Alpaca 模板（`alpaca_sft.prompt`）并以 Llama 3.1 EOS 拼接，按 `seq_length=512` 切分为**定长无重叠打包序列**（丢弃末尾不足 512 的余块，`get_packed_sft_dataset` / `run_iterate_batches`）。禁用 HF `Trainer`，手写循环训练 1 个 epoch：BF16 + FA2、梯度累积至有效 `BS=32`、`lr=2e-5`、3% 线性预热 + 余弦退火、`wd=0.1`、梯度裁剪 `1.0`。完成后以 Alpaca 模板在全部四大基准复测并执行 **Red-Teaming**（分析 3 类新滥用场景并亲手尝试攻破模型 3 个恶意任务）。
3. **Direct Preference Optimization（DPO，1 B200-hr）**：
   - **数据**：合并 Anthropic HH 四个子集（`harmless-base`, `helpful-base`, `helpful-online`, `helpful-rejection-sampled`），过滤掉多轮对话仅保留单轮 `(instruction, chosen, rejected)`。
   - **DPO 损失实现（`run_compute_per_instance_dpo_loss`）**：利用同一模型下 $\log \pi(y_w \mid x) - \log \pi(y_l \mid x) = \log \pi(\operatorname{concat}(x, y_w)) - \log \pi(\operatorname{concat}(x, y_l))$（Prompt 项精确抵消），对 Alpaca 模板格式化并附带 EOS 的序列计算：

$$\ell_{\text{DPO}}(\pi_\theta, \pi_{\text{ref}}; x, y_w, y_l) = -\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)$$

   - **双卡显存友好训练与对齐税分析**：因需同时驻留策略模型 $\pi_\theta$（GPU 0）与冻结参考模型 $\pi_{\text{ref}}$（GPU 1），作业采用**单样本前向 + 梯度累积至有效 BS=64**，并以 **RMSprop** 替代 AdamW 节省一半优化器状态显存（$\beta = 0.1$，`lr=1e-6`，1 epoch，按 200 条验证集隐式奖励分类准确率保存最佳检查点）。最终对比 DPO 模型在 AlpacaEval / SimpleSafetyTests 的增益与在 MMLU / GSM8K 上是否出现**对齐税（Alignment Tax）**。
