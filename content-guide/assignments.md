---
title: Spring 2026 五大课程作业全解（A1–A5）
---

<div markdown="1" class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">A1 Basics · 模型与训练栈基石</div>
从 UTF-8 字节级 BPE 到无依赖 Pre-Norm Transformer（RMSNorm / SwiGLU / RoPE）、AdamW 与解码器，跑通 TinyStories（$\le 1.45$）与 45 分钟 B200 OpenWebText 榜单。
</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">A2 Systems · 算子与分布式引擎</div>
Nsight / Memory Profiling、激活检查点、Triton FlashAttention-2 前反向、DDP 重叠通信、ZeRO-1、手写 FSDP 与 2D 并行通信建模，冲击 8B@32K 双卡 B200 榜单。
</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">A3 Scaling & A4 Data · 缩放与语料</div>
A3 用 12 B200-h 真实 API 预算外推 48 B200-h 最优配置；A4 从 2,500 份 CC WET 过滤去重并训练 430M 模型最小化 Paloma C4-100 困惑度。
</div>
<div markdown="1" class="guide-card accent-red">
<div class="guide-card-title">A5 Alignment · 推理 RL 与安全对齐</div>
主线基于 `OLMo-2-0425-1B` 在 GSM8K 实现 GRPO / Dr. GRPO / RFT / MaxRL 及 32× Off-policy GSPO；补充作业基于 `Llama-3.1-8B` 完成 SFT、红队与 DPO。
</div>
</div>

## 全课程工程依赖图谱：五大作业如何串联成一套完整 LLM 系统

CS336 Spring 2026 的五次作业并非彼此孤立的练习题，而是一条逐层递增的**代码与概念流水线**：你在 Assignment 1 手写的 `cs336_basics` 模型包直接成为 Assignment 2 系统优化与 Assignment 4 数据实证的运行载体，而 Assignment 3 的缩放规律与 Assignment 5 的后训练推理 RL 则将预训练系统推向真实下游能力。

```text
[Assignment 1: Basics (cs336_basics)]
  Byte-level BPE ──▶ Pre-Norm Transformer LM (RMSNorm / SwiGLU / RoPE) ──▶ AdamW + Cosine + Memmap
        │                                  │
        │ (Tokenized uint16 format)        ├──────────────────────────────┐
        ▼                                  ▼                              ▼
[Assignment 4: Data]             [Assignment 2: Systems]        [Assignment 3: Scaling]
  CC WARC/WET ──▶ Resiliparse      nsys + memory_viz + BF16       Chinchilla IsoFLOPs
  ──▶ fastText LID/NSFW/Quality    ──▶ Activation Checkpointing   ──▶ Real B200 Training API
  ──▶ Gopher + Exact/MinHash LSH   ──▶ Triton FlashAttention-2    ──▶ 12h Budget ──▶ 48h Optimal (N*, D*, LR)
  ──▶ 430M LM on 8×B200 (C4-100)   ──▶ DDP / ZeRO-1 / FSDP / 2D
                                           │
                                           ▼ (BF16 + FA2 + Grad Accum + Multi-GPU NCCL Sync)
                      [Assignment 5: Alignment & Reasoning RL (Spring 2026)]
                        ├── Core: OLMo-2-0425-1B + Dual-GPU vLLM Sync (GSM8K)
                        │     └── Prompting ──▶ On-policy (GRPO / Dr. GRPO / RFT / MaxRL)
                        │                   ──▶ 32× Off-policy (GRPO-Clip / GSPO / CISPO)
                        └── Supplement: Llama-3.1-8B + Llama-3.3-70B Judge
                              └── Zero-shot (MMLU/GSM8K/AlpacaEval/SST) ──▶ Packed SFT ──▶ Red-Team ──▶ Dual-GPU DPO
```

<div markdown="1" class="takeaway">
**全局工程视角**：每完成一次作业，都建议把上一阶段建立的“资源账本”（FLOPs、HBM 显存、带宽通信量、Token 吞吐率）带入下一阶段。例如，理解 A1 的 $O(L^2)$ 注意力激活显存才能看懂 A2 的 FlashAttention-2；理解 A2 的单卡梯度累积与双卡 NCCL 同步才能写稳 A5 的双卡 vLLM Rollout 与 DPO 训练。
</div>

---

## <span class="step-badge">Step 1</span> Assignment 1 (Basics)：手写分词器、Transformer 与资源账本

### 核心数学推导补全

<div markdown="1" class="formula-card">
<div class="box-label">推导 1 · RoPE 为何天然编码相对位置 $(i - j)$？</div>

对查询向量 $q^{(i)} \in \mathbb{R}^d$ 与键向量 $k^{(j)} \in \mathbb{R}^d$，RoPE 将每对二维分量 $(x_{2k-1}, x_{2k})$ 视作复数或二维向量，乘以 $2 \times 2$ 旋转矩阵 $R_i^{(k)}$（旋转角 $\theta_{i,k} = i \cdot \Theta^{-(2k-2)/d}$）。由于正交旋转矩阵满足 $(R_i^{(k)})^\top = R_{-i}^{(k)}$ 且 $R_{-i}^{(k)} R_j^{(k)} = R_{j-i}^{(k)}$，点积展开为：

$$\bigl(R_i q^{(i)}\bigr)^\top \bigl(R_j k^{(j)}\bigr) = \sum_{k=1}^{d/2} \bigl(q^{(i)}_{2k-1:2k}\bigr)^\top \bigl(R_i^{(k)}\bigr)^\top R_j^{(k)} k^{(j)}_{2k-1:2k} = \sum_{k=1}^{d/2} \bigl(q^{(i)}_{2k-1:2k}\bigr)^\top R_{j-i}^{(k)} k^{(j)}_{2k-1:2k}$$

**工程推论**：注意力分数仅依赖相对偏移 $(j - i)$ 而非绝对坐标；因此 RoPE **只能施加在 $Q$ 和 $K$ 上，绝不能施加在 $V$ 上**，且跨层、跨 batch 可共享同一份 `register_buffer(..., persistent=False)` 预计算正余弦表。
</div>

<div markdown="1" class="formula-card">
<div class="box-label">推导 2 · FP32 AdamW 静态显存 $16\Psi$ 与单层 FLOPs 拆解</div>

设总可训练参数量为 $\Psi$，全 FP32（每元素 4 字节）下静态显存严格由四部分构成：

$$M_{\text{static}} = \underbrace{4\Psi}_{\text{参数 } \theta} + \underbrace{4\Psi}_{\text{梯度 } g} + \underbrace{4\Psi}_{\text{一阶矩 } m} + \underbrace{4\Psi}_{\text{二阶矩 } v} = 16\Psi\text{ Bytes}$$

对于单条长度 $L$ 的输入序列，单层 Pre-Norm Transformer（无 bias，SwiGLU 含 $W_1, W_2, W_3$）的前向矩阵乘 FLOPs 为：

$$\text{FLOPs}_{\text{block}} = \underbrace{8 L d^2}_{\text{QKV} + W_O} + \underbrace{4 L^2 d}_{QK^\top + PV} + \underbrace{6 L d d_{\text{ff}}}_{\text{SwiGLU } W_1, W_2, W_3}$$

当 $d_{\text{ff}} = \frac{8}{3} d$ 时，$6 L d d_{\text{ff}} = 16 L d^2$，因此线性投影项合计 $24 L d^2$（正好等于每层非嵌入参数 $12 d^2$ 乘以 $2L$），而注意力二次项 $4 L^2 d$ 在 `ctx_len` 从 1,024 增至 16,384 时增长 256 倍、迅速反超 FFN 成为绝对瓶颈。
</div>

![Pre-Norm Transformer 块内部残差连接与各子层计算流](/assets/images/transformer-architecture.png)

### Assignment 1 工程检查清单与高频 Bug 陷阱

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">
<h4>工程验收清单（A1）</h4>

- **BPE 训练**：正则预分词前先用 `re.escape` 拼接特殊 token 做 `re.split`；多进程按 `<|endoftext|>` 切块；维护倒排索引做增量更新，TinyStories 10K 词表训练控制在 2 分钟内。
- **BPE 编解码**：`encode_iterable` 必须用生成器惰性产出 ID；`decode` 必须拼完全部 `bytes` 再整体 `.decode("utf-8", errors="replace")`。
- **模型与训练**：Linear 按 $(d_{\text{out}}, d_{\text{in}})$ 存储且无 bias；RMSNorm 显式 `to(torch.float32)` 后降回原 dtype；TinyStories 17M 模型 327.68M tokens 达成 Val Loss $\le 1.45$；完成 4 项架构消融与 45 分钟 B200 OWT 榜单提交。
</div>
<div markdown="1" class="compare-card">
<h4>五大高频 Bug 陷阱（A1）</h4>

- **陷阱 1（BPE Tie-breaking）**：频次并列时未按 `(count, pair_bytes)` 取字典序最大值，导致 `test_train_bpe` 合并序列首步即错位。
- **陷阱 2（特殊 Token 嵌套）**：当特殊 token 列表存在前缀重叠（如 `<|eot|>` 与 `<|eot|><|eot|>`）时，正则切分前未按长度降序排列。
- **陷阱 3（AdamW $t=0$ 除零）**：将步数 $t$ 从 0 初始化而非从 1 开始，导致偏差修正分母 $1 - \beta_1^0 = 0$ 产生 `NaN`。
- **陷阱 4（全局 vs 逐张量梯度裁剪）**：对每个参数单独裁剪 $\ell_2$ 范数而非计算全模型联合 $\ell_2$ 范数，破坏梯度方向。
- **陷阱 5（MPS TF32 静默损坏）**：在 Apple Silicon MPS 上误启 `torch.set_float32_matmul_precision('high')` 导致训练发散。
</div>
</div>

---

## <span class="step-badge">Step 2</span> Assignment 2 (Systems)：Triton FA2、激活检查点、FSDP 与 2D 并行

### 核心数学与系统推导补全

<div markdown="1" class="formula-card">
<div class="box-label">推导 3 · FlashAttention-2 反向重计算恒等式 $D_i = \operatorname{rowsum}(O_i \circ dO_i)$</div>

标准注意力反向对第 $i$ 行求 Softmax 雅可比向量积（JVP）：

$$dS_i = \bigl(\operatorname{diag}(P_i) - P_i P_i^\top\bigr) dP_i = P_i \circ \bigl(dP_i - (P_i^\top dP_i)\mathbf{1}\bigr)$$

逐元素写出 $P_i^\top dP_i = \sum_j P_{ij} dP_{ij}$。将 $dP = dO\,V^\top$ 代入矩阵乘积 $P\,dP^\top$ 的对角线元素：

$$\bigl(P\,dP^\top\bigr)_{ii} = \bigl(P (dO\,V^\top)^\top\bigr)_{ii} = \bigl((PV)\,dO^\top\bigr)_{ii} = \bigl(O\,dO^\top\bigr)_{ii} = \sum_{k=1}^{d} O_{ik} \, dO_{ik} = \operatorname{rowsum}(O \circ dO)_i \equiv D_i$$

**系统意义**：标量向量 $D \in \mathbb{R}^{N_q}$ 仅依赖已落盘的 $O$ 和上游梯度 $dO$，可在进入反向核函数前以 $O(N_q d)$ 线性访存一次算完；从而反向分块循环里无需重做整行 Softmax 规约，仅凭前向保存的 logsumexp $L_i$ 直接由 $P_{ij} = \exp(S_{ij} - L_i)$ 恢复概率并计算 $dS_{ij} = P_{ij}(dP_{ij} - D_i)$！
</div>

<div markdown="1" class="formula-card">
<div class="box-label">推导 4 · 2D 并行（FSDP + TP）在 SwiGLU FFN 前向的最优切分与最大扩展卡数</div>

设总卡数 $N = N_{\text{FSDP}} N_{\text{TP}}$，单卡算力 $C$（FLOP/s），出站带宽 $W$（B/s），FP16（2 Bytes）。对 SwiGLU FFN 前向（输入 $(B, D)$，权重 $W_1, W_2 \in \mathbb{R}^{D \times D_{\text{FF}}}$，$W_3 \in \mathbb{R}^{D_{\text{FF}} \times D}$）：

1. **单卡前向计算耗时**：总 FLOPs 为 $6 B D D_{\text{FF}}$，均匀分摊到 $N$ 卡：

$$T_{\text{comp}} = \frac{6 B D D_{\text{FF}}}{N_{\text{FSDP}} N_{\text{TP}} C}$$

2. **FSDP 轴通信耗时**（每卡在 FSDP 组内对三个 TP 分片权重做 Ring All-Gather，总字节数 $S_{\text{FSDP}} = 2 \cdot \frac{3 D D_{\text{FF}}}{N_{\text{TP}}}$，忽略 $(N_{\text{FSDP}}-1)/N_{\text{FSDP}} \approx 1$）：

$$T_{\text{FSDP}} \approx \frac{6 D D_{\text{FF}}}{N_{\text{TP}} W}$$

3. **TP 轴通信耗时**（每卡在 TP 组内对批次分片输出 $y^{(j)}$ 形状 $(B/N_{\text{FSDP}}, D)$ 做 Ring All-Reduce，字节数 $S_{\text{TP}} = 2 \cdot \frac{B D}{N_{\text{FSDP}}}$，系数 2）：

$$T_{\text{TP}} \approx \frac{4 B D}{N_{\text{FSDP}} W}$$

4. **双轴可重叠时的最大扩展卡数**：保持计算受限需满足 $T_{\text{comp}} \ge \max(T_{\text{FSDP}}, T_{\text{TP}})$，分别化简得：

$$N_{\text{FSDP}} \le \frac{B W}{C}, \qquad N_{\text{TP}} \le \frac{3 D_{\text{FF}} W}{2 C} \implies N_{\max}^{\text{overlap}} = N_{\text{FSDP}}^{\max} N_{\text{TP}}^{\max} = \frac{3 B D_{\text{FF}} W^2}{2 C^2}$$

5. **共享网络（不可重叠）时的最优切分**：需满足 $T_{\text{comp}} \ge T_{\text{FSDP}} + T_{\text{TP}}$，移项化简为：

$$N_{\text{FSDP}} \cdot \frac{C}{B W} + N_{\text{TP}} \cdot \frac{2 C}{3 D_{\text{FF}} W} \le 1$$

由 AM-GM 不等式，当两项相等（即 $T_{\text{FSDP}} = T_{\text{TP}}$，令各占 $1/2$）时乘积 $N = N_{\text{FSDP}} N_{\text{TP}}$ 取最大值：

$$N_{\max}^{\text{shared}} = \frac{1}{4} \cdot \frac{3 B D_{\text{FF}} W^2}{2 C^2} = \frac{3 B D_{\text{FF}} W^2}{8 C^2}$$

</div>

![GPU 分块矩阵乘与片上共享内存（SRAM）数据复用示意图](/assets/images/gemm_tiled.png)

### Assignment 2 工程检查清单与高频 Bug 陷阱

<div markdown="1" class="intuition-box">
<div class="box-label">系统直觉 · 为什么 Triton FA2 因果掩码必须加 `-1e6` 而不是 `-inf`？</div>

在分块 Online Softmax 中，当某一行查询块 $Q_i$ 遇到严格靠右的键块 $K^{(j)}$（该块内所有列均满足 $k > q$）时，若用 `-inf` 掩盖整块，则该行当前局部最大值 $m_{\text{new}}$ 仍为 `-inf`（尤其在首个被全屏蔽的 tile 上），此时计算 $\exp(S_{ij} - m_{\text{new}})$ 会触发 `(-inf) - (-inf) = NaN`！Assignment 2 明确规定向被屏蔽位置加 **`-1e6`**（且后续优化可对严格上三角全屏蔽块直接早停跳过），既将无效权重压为 $\exp(-10^6) = 0$，又彻底杜绝 `-inf - (-inf)` 导致的 `NaN` 污染。
</div>

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">
<h4>工程验收清单（A2）</h4>

- **Profiling**：5 步 warmup + `torch.cuda.synchronize()` + `timeit.default_timer()`；用 NVTX 过滤 warmup 步；导出 `memory_snapshot.pickle` 上传 `pytorch.org/memory_viz`。
- **单卡显存**：用 `saved_tensors_hooks` 验证 `torch.compile` 融合 RMSNorm 省下 2/3 激活；用 `checkpoint(..., use_reentrant=False)` 实测最优单步重计算块大小。
- **Triton FA2**：先过纯 PyTorch 分块前向（`test_flash_forward_pass_pytorch`），再逐行对拍 Triton 前向（`test_flash_forward_pass_triton`），再实现带 $D$ 向量的编译反向（`test_flash_backward`）。
- **分布式**：完成 Naïve / Flat / Overlapped DDP、Sharded Optimizer（ZeRO-1 风格）与从零 FSDP（预取提前 2 层、BF16 通信 + FP32 主权重），各单元测试连续运行 5 次无竞态失败。
</div>
<div markdown="1" class="compare-card">
<h4>五大高频 Bug 陷阱（A2）</h4>

- **陷阱 1（Triton 混合精度 `tl.dot`）**：忘记将 FP32 的 $\tilde{P}_i^{(j)}$ 转换为 `V_blk.type.element_ty` 就做 `tl.dot(P_tilde, V_j, acc=O_i)`，导致编译报错或回退慢路径。
- **陷阱 2（`async_op=False` 计时偏小）**：未在 `dist.all_reduce(..., async_op=False)` 后调用 `torch.cuda.synchronize()`，实际只测到入队时间而非通信完成时间。
- **陷阱 3（DDP 钩子漏除 `world_size` 或竞态）**：在 `register_post_accumulate_grad_hook` 内发起了异步 `all_reduce`，但在 `finish_gradient_synchronization()` 之前就对 `p.grad` 做除法，或未区分 `requires_grad=False` / 共享参数重复注册钩子。
- **陷阱 4（FSDP 显存泄漏）**：前向或反向 `all_gather` 出的完整权重在使用完后未立即将 `param.data` 重指回分片张量，导致峰值显存退化回普通 DDP。
- **陷阱 5（8B 榜单完整 Logits OOM）**：`[2, 32768, 151936]` BF16 logits 仅单份就占 19.9 GB，反向加倍极易 OOM，必须融合 LM Head + Cross-Entropy 分块计算。
</div>
</div>

---

## <span class="step-badge">Step 3</span> Assignment 3 (Scaling)：从 IsoFLOPs 到真实 B200 预算规划

### 核心数学推导补全

<div markdown="1" class="formula-card">
<div class="box-label">推导 5 · 从 Chinchilla 损失曲面到 IsoFLOPs 幂律指数 $(a, b)$</div>

考虑经验参数化损失函数 $L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$，在固定计算预算 $C = 6 N D$（即 $D = \frac{C}{6N}$）下对 $N$ 求极小值：

$$\frac{\partial L}{\partial N} = -\frac{\alpha A}{N^{\alpha+1}} + \frac{\beta B \cdot 6^\beta N^{\beta - 1}}{C^\beta} = 0 \implies N^{\alpha + \beta} = \frac{\alpha A}{\beta B \cdot 6^\beta} C^\beta$$

解得算力最优参数量与数据量的严格幂律关系：

$$N_{\text{opt}}(C) \propto C^{a}, \quad D_{\text{opt}}(C) \propto C^{b}, \qquad \text{其中 } a = \frac{\beta}{\alpha + \beta}, \quad b = \frac{\alpha}{\alpha + \beta}, \quad a + b = 1$$

代入最优 $(N_{\text{opt}}, D_{\text{opt}})$ 可得可约损失同样服从幂律衰减：$L^*(C) - E \propto C^{-\frac{\alpha\beta}{\alpha+\beta}}$。当 $\alpha \approx \beta$（如 Chinchilla 拟合的 $\alpha \approx 0.34, \beta \approx 0.28$）时，$a \approx 0.45\text{–}0.50, b \approx 0.50\text{–}0.55$，即模型规模与训练 Token 数近似等比例随 $\sqrt{C}$ 增长。
</div>

![Chinchilla IsoFLOPs 拟合曲线与算力最优模型规模外推](/assets/images/chinchilla-isoflop.png)

### Spring 2026 真实 B200 API（12h → 48h）工程避坑指南

<div markdown="1" class="intuition-box">
<div class="box-label">系统直觉 · 墙钟时间预算（B200-hours）比纯 FLOPs 多了一层硬件维度</div>

在 Spring 2026 的 API 中，你的硬预算不是抽象 FLOPs，而是 **12 小时（43,200 秒）真实 B200 墙钟时间**（目标是 48 小时运行）。这意味着：**每花 1 秒钟买到的有效 FLOPs（即 MFU）由你提交的架构配置决定！**
- 务必优先将 `dtype` 设为 `"bfloat16"`（B200 BF16 峰值是 FP32 的 30 倍以上），并将 `hidden_size`、`intermediate_size`、`train_batch_size` 对齐 64/128 的倍数；
- 在小预算档位（如 15s / 60s / 240s / 960s）分别做 Iso-Time 扫描，每次预留略高于预估时长的 `max_runtime_seconds`（未用完会自动退还），**绝不要设得过紧导致超时**（超时会全额扣费且仅得不完整曲线）；
- 校验 `total_train_tokens % (512 * train_batch_size) == 0` 且不重复提交相同配置（防 409），用小规模试点先验证吞吐量（tokens/sec）再规划整条 Iso-Time 曲线。
</div>

---

## <span class="step-badge">Step 4</span> Assignment 4 (Data)：Common Crawl 清洗、MinHash+LSH 与 430M 实证

### 核心数学推导补全

<div markdown="1" class="formula-card">
<div class="box-label">推导 6 · MinHash + LSH 的 S 曲线碰撞概率与阶跃阈值</div>

设两篇文档经文本规范化后的词级 $n$-gram 集合为 $S_1, S_2$，其真实 Jaccard 相似度为 $s = \frac{|S_1 \cap S_2|}{|S_1 \cup S_2|}$。

1. **单个 MinHash 碰撞概率**：在理想随机置换下，$S_1 \cup S_2$ 中哈希值最小的元素等概率落入任意成员，恰好落入交集 $S_1 \cap S_2$ 的概率严格等于 $s$：

$$\Pr\bigl[h_{\min}(S_1) = h_{\min}(S_2)\bigr] = s$$

2. **LSH 分带触发概率**：将 $k = b \cdot r$ 个独立 MinHash 分为 $b$ 个 band、每带 $r$ 行：
   - 单个 band 内 $r$ 个哈希值**全部相等**的概率为 $s^r$；
   - 单个 band **不完全相等**的概率为 $1 - s^r$；
   - 全部 $b$ 个 band **都不相等**的概率为 $(1 - s^r)^b$；
   - 因此两文档在**至少一个 band** 落入同一候选桶的概率呈现陡峭的 S 型阶跃曲线：

$$P(\text{candidate} \mid s) = 1 - \bigl(1 - s^r\bigr)^b, \qquad \text{拐点阈值 } s^* \approx \left(\frac{1}{b}\right)^{1/r}$$

**参数直觉**：固定签名总长 $k = br$ 时，**增大 $b$（减小 $r$）会降低阈值 $s^*$**，召回率上升但误报候选对急剧增多、精确 Jaccard 验证变慢；反之减小 $b$ 提高精度但漏检率上升。
</div>

![大规模 Common Crawl 清洗、启发式/分类器过滤与去重流水线（DCLM 范式）](/assets/images/dclm-filter.png)

### Assignment 4 工程检查清单与高频 Bug 陷阱

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">
<h4>工程验收清单（A4）</h4>

- **6 大清洗原语全绿**：`test_extract_text_from_html_bytes`、`test_identify_language`、`test_mask_emails/phones/ips`、`test_classify_nsfw/toxic_speech`、`test_gopher`、`test_classify_quality`。
- **2 大去重原语全绿**：`test_exact_line_deduplication`（两遍哈希计数）与 `test_minhash_deduplication`（NFD 规范化 + LSH 候选 + 精确 Jaccard 验证 + 并查集连通聚类每簇留 1 篇）。
- **端到端训练**：并行清洗 2,500 份英文 WET 并记录每步丢弃率，用 `gpt2` 分词器加 EOS 序列化为 `np.uint16`，在 8×B200 跑完 16,384 步（8.6B tokens）430M 模型训练并记录 Paloma C4-100 验证损失曲线。
</div>
<div markdown="1" class="compare-card">
<h4>五大高频 Bug 陷阱（A4）</h4>

- **陷阱 1（fastText 输入含换行符崩溃）**：`fasttext.predict()` 要求单行字符串，未将文本中的 `\n` 替换为空格直接调用会抛出 `ValueError`。
- **陷阱 2（IPv4 正则匹配非法段）**：写成 `\d{1,3}(\.\d{1,3}){3}` 会误匹配 `999.999.999.999` 或软件版本号，须严格限制每段 `0..255` 且加词边界断言。
- **陷阱 3（MinHash 仅做两两删除未做连通聚类）**：若 $(A, B)$ 与 $(B, C)$ 均超阈值但 $(A, C)$ 未同桶，未用并查集聚合会错误保留两篇近似重复文档。
- **陷阱 4（精确行去重保留首行而非全删）**：作业明确要求 `exact_line_deduplication` **移除出现次数 $> 1$ 的所有行**（仅保留频次严格为 1 的唯一行），切勿误写成去重留 1 份！
- **陷阱 5（验证集污染）**：严禁将 Paloma C4-100 验证集文本拷贝进训练集，同时注意 `train.py` 训练脚本与超参必须原封不动。
</div>
</div>

---

## <span class="step-badge">Step 5</span> Assignment 5 (Alignment & Reasoning RL + Safety/RLHF Supplement)

### 核心数学推导补全

<div markdown="1" class="formula-card">
<div class="box-label">推导 7 · 二值动作策略梯度方差与 GRPO / Dr. GRPO / MaxRL 隐式难度加权</div>

**第一部分：基线 $b$ 何时降低策略梯度方差？**（`baseline_calcs`）

设二值动作 $A \in \{0, 1\}$，$\pi_\theta(A=1) = p = \sigma(\theta)$，奖励 $r(A) = \mathbb{1}\{A = 1\}$。对数概率梯度为 $\nabla_\theta \log \pi_\theta(1) = 1 - p$、$\nabla_\theta \log \pi_\theta(0) = -p$。单样本加基线估计量 $Z = (r(A) - b)\nabla_\theta \log \pi_\theta(A)$ 的期望与二阶矩为：

$$\mathbb{E}[Z] = p(1-b)(1-p) + (1-p)(-b)(-p) = p(1-p) \quad (\text{与 } b \text{ 无关，无偏})$$

$$\mathbb{E}[Z^2] = p(1-b)^2(1-p)^2 + (1-p)b^2 p^2 = p(1-p)\Bigl[(1-p)(1-b)^2 + p b^2\Bigr]$$

因此 $n$ 样本均值的方差为：

$$\operatorname{Var}(\hat{g}_b) = \frac{p(1-p)}{n}\Bigl[(1-p)(1-b)^2 + p b^2 - p(1-p)\Bigr]$$

- 当 $b = 0$（无基线，类 RFT）：括号内简化为 $(1-p) - p(1-p) = (1-p)^2$，故 $\operatorname{Var}(\hat{g}_0) = \dfrac{p(1-p)^3}{n}$。
- 当 $b = p$（总体均值基线）：括号内简化为 $(1-p)^3 + p^3 - p(1-p) = (1-2p)^2$，故 $\operatorname{Var}(\hat{g}_p) = \dfrac{p(1-p)(1-2p)^2}{n}$。
- **惊人结论**：比较 $(1-2p)^2$ 与 $(1-p)^2$——当 $p < \frac{2}{3}$ 时，$b=p$ 方差**更低**；当 $p > \frac{2}{3}$ 时（题目非常容易），$b=p$ 的方差反而**高于** $b=0$！（方差最小的最优基线满足 $\frac{\partial \mathbb{E}[Z^2]}{\partial b} = 0 \implies b^* = 1 - p$，即权重按梯度平方反比加权。）

**第二部分：GRPO 变体的隐式题目难度加权 $w(x)$**（`derive_difficulty_reweightings`）

令题目 $x$ 在当前策略下的正确率为 $\eta(x) = \mathbb{E}_{y \sim \pi_\theta}[r(y \mid x)]$。当组大小 $G \to \infty$ 时，由大数定律 $\mu \xrightarrow{p} \eta(x)$，$\operatorname{std} \xrightarrow{p} \sqrt{\eta(x)(1-\eta(x))}$。将其代入 $\nabla_\theta J_{\theta, w} = \mathbb{E}_{x \sim \rho}\bigl[w(x, \operatorname{stopgrad}(\pi_\theta))\,\nabla_\theta \mathbb{E}_{y \sim \pi_\theta}[r(y \mid x)]\bigr]$：

- **Dr. GRPO**（不除任何量）：$w_{\text{Dr.GRPO}}(x) = 1$（严格无偏期望准确率目标）；
- **Standard GRPO**（除以组标准差 $\operatorname{std}$）：$w_{\text{GRPO}}(x) = \dfrac{1}{\sqrt{\eta(x)(1-\eta(x))}}$（对 $\eta \approx 0.5$ 降权，对极易 $\eta \to 1$ 与极难 $\eta \to 0$ 剧烈放大）；
- **MaxRL**（除以组均值 $\mu$）：$w_{\text{MaxRL}}(x) = \dfrac{1}{\eta(x)}$，因 $\frac{\nabla_\theta \eta(x)}{\eta(x)} = \nabla_\theta \log \eta(x)$，本质是在最大化**对数通过率 $\mathbb{E}_x[\log \eta(x)]$**，持续将优化重心推向尚未攻克的难题！
</div>

<div markdown="1" class="formula-card">
<div class="box-label">推导 8 · DPO 损失中配分函数 $Z(x)$ 与 Prompt 概率的双重抵消</div>

KL 正则 RLHF 目标的闭式最优策略满足 $\pi_r(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$，反解得 $r(x, y) = \beta \log \frac{\pi_r(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$。

1. **配分函数 $Z(x)$ 抵消**：代入 Bradley-Terry 成对偏好差 $r(x, y_w) - r(x, y_l)$，同 Prompt 下的 $\beta \log Z(x)$ 精确相消，直接得到免奖励模型的 DPO 损失。
2. **Prompt 对数概率抵消**：因为同一自回归模型下 $\log \pi(\operatorname{concat}(x, y)) = \log \pi(x) + \log \pi(y \mid x)$，故计算同一模型对 $(x, y_w)$ 与 $(x, y_l)$ 的对数概率之差时：

$$\log \pi_\theta(y_w \mid x) - \log \pi_\theta(y_l \mid x) = \log \pi_\theta(\operatorname{concat}(x, y_w)) - \log \pi_\theta(\operatorname{concat}(x, y_l))$$

因此 `compute_per_instance_dpo_loss` 可直接对拼接后的完整序列求总对数概率做差（前提是两序列共享完全相同的格式化前缀与末尾 EOS）。
</div>

![DeepSeek-R1-Zero 推理强化学习机制与基准表现示意](/assets/images/deepseek-r1-benchmarks.png)

### Assignment 5 工程检查清单与高频 Bug 陷阱

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">
<h4>工程验收清单（A5 Core + Supplement）</h4>

- **Core（OLMo-2-0425-1B + GSM8K）**：
  - 通过全部 `tests/test_grpo.py` 单元测试（含 `on_policy`、`drgrpo`、`maxrl`、`off_policy`、`gspo`）。
  - 完成 3 种 Prompt 基线、4 随机种子 Standard GRPO（平均验证准确率 $\ge 25\%$）、LR 扫描、4 种 On-policy 算法对比、4 种 32× Off-policy 对比与 1 项自创估计器实验。
- **Supplement（Llama-3.1-8B + Llama-3.3-70B 裁判）**：
  - 通过 `test_data.py`、`test_dpo.py`、`test_metrics.py`。
  - 完成 Zero-shot → Packed SFT → Red-Teaming → 双卡 RMSprop DPO 全流程，对比 4 大基准（MMLU / GSM8K / AlpacaEval / SimpleSafetyTests）并量化对齐税。
</div>
<div markdown="1" class="compare-card">
<h4>五大高频 Bug 陷阱（A5）</h4>

- **陷阱 1（Prompt 与 Output 合并分词导致边界粘连）**：直接对 `prompt + output` 一起调用 `tokenizer` 会使边界处被 BPE 跨界合并，破坏 `response_mask` 对齐！必须分别分词（`add_special_tokens=False`）再拼接 `prompt_ids + response_ids`。
- **陷阱 2（零优势剪枝误缩分母）**：剪枝掉零优势序列后，若直接对保留下来的非零样本取 `.mean()`，会相当于隐式放大了梯度步长！正确做法是按原批次总样本数/常数 $Z$ 归一，仅跳过零优势样本的前反向计算。
- **陷阱 3（vLLM 权重未同步或未清 KV 缓存）**：每轮 Rollout 前必须调用 `sync_policy_weights(policy)`；若仅拷权重未清 prefix cache，vLLM 会继续复用旧策略的缓存导致隐性 Off-policy 崩塌。
- **陷阱 4（GSPO 直接连乘比率下溢/上溢）**：将 512 个 $\pi_\theta/\pi_0$ 直接相乘再开 $1/L$ 次方必定数值溢出；必须在 log 空间计算 `((policy_lp - old_lp) * mask).sum(-1) / mask.sum(-1)` 后再 `torch.exp(...)`。
- **陷阱 5（Off-policy 忘记 `torch.no_grad()` 计算 `old_log_probs`）**：未用 `inference_mode` / `no_grad` 冻结旧策略 log-probs 会把整张计算图滞留在显存并导致二次反传报错。
</div>
</div>

---

## 五大作业工程调试思考题（A1–A5 自检）

{% details 调试思考题 1（Assignment 1）：BPE 预分词切分、特殊 Token 与 Decoder 解码异常 %}
你在 TinyStories 上训练 BPE 分词器时遇到两个现象：
1. 在测试 `test_train_bpe_special_tokens` 时，词表中出现了包含 `b't<|'` 的合并词元；
2. 模型解码随机生成的 Token ID 序列 `[227, 129]` 时，`decode()` 直接抛出 `UnicodeDecodeError`。

请定位两个 Bug 的根因并给出修复方案。

**参考解析**：
1. **根因**：在正则预分词前没有先按 `special_tokens` 对语料进行硬切分（`re.split`），导致 `<|endoftext|>` 被 GPT-2 正则 `PAT` 拆成普通符号并与相邻正文字符发生跨边界合并。**修复**：先将 `special_tokens` 按长度降序并用 `re.escape` 转义，构造 `"|".join(...)` 对每个 chunk 执行 `re.split`，仅对切出的普通文本片段跑 `re.finditer(PAT, seg)`；特殊 token 不参与字节对统计。
2. **根因**：`b'\xe3\x81'`（十进制 `[227, 129]`）是一个 3 字节 UTF-8 中文/日文字符被截断的前两字节，直接调用 `.decode("utf-8")`（默认 `errors="strict"`）会报错。**修复**：将所有 Token ID 查表映射为 `bytes` 并用 `b"".join(...)` 拼成完整字节串后，调用 `.decode("utf-8", errors="replace")`，将非法残缺字节安全替换为标准替换符 `U+FFFD`（`'\ufffd'`）。
{% enddetails %}

{% details 调试思考题 2（Assignment 2）：Triton FlashAttention-2 因果掩码 NaN 与 FSDP 显存未下降排查 %}
在完成 Assignment 2 时遇到两个典型系统故障：
1. 开启 `is_causal=True` 后，Triton FlashAttention-2 前向输出 `O` 的前几行全部变成 `NaN`，但 `is_causal=False` 时单元测试完全通过；
2. 实现了 FSDP 封装并在 2 张 GPU 上运行 `xl` 模型，但 `memory_viz` 显示反向结束前的峰值参数显存几乎与普通 DDP 相同，并未减少一半。

请分析两个故障的底层原因与定位手段。

**参考解析**：
1. **根因**：在 Triton 核函数中将因果掩码设为 `-inf`（`float("-inf")`）。当处理第 0 个查询块 $Q_0$ 遇到靠右的键块 $K^{(j)}$（$j > 0$）时，块内所有元素均被置为 `-inf`；或在更早步骤中若某行所有已见元素被置 `-inf`，`S_ij - m_new` 会计算 `(-inf) - (-inf) = NaN` 并经由 `l_i`、`O_i` 传染整行。**修复**：严格按作业规范对掩码位置**加 `-1e6`**（`tl.where(mask, S_ij, S_ij - 1e6)`），并确保片上缓冲区 `O_i, l_i, m_i` 全程使用 `tl.float32`。
2. **根因**：在 FSDP 的前向或反向钩子中，`all_gather` 聚合得到完整参数矩阵后，忘记在当前层前向/反向计算结束后立即释放聚合缓冲区（将 `param.data` 恢复指向本地 $1/N$ 分片张量），或者在 `forward` 开始前一次性预取了所有层的权重而非按“提前 2 层”滑动窗口预取。**定位手段**：用 `pytorch.org/memory_viz` 观察活跃显存时间线是否呈“阶梯状只增不减”，若每过一层参数显存就叠加一层完整权重，即为未及时释放聚合权重。
{% enddetails %}

{% details 调试思考题 3（Assignment 3）：真实 B200 Training API 预算消耗异常与最优配置估算 %}
在 Assignment 3 中，你拥有 12 B200-hours（43,200 s）预算来外推 48 B200-hours 的最优配置：
1. 你提交了一个 `hidden_size=1024, num_hidden_layers=24, dtype="float32"` 的任务并设 `max_runtime_seconds=600`，结果运行到 600 秒时返回 `status_type="failed"`（超时）且直接扣掉了全部 600 秒。如果另一个任务设 `max_runtime_seconds=600` 但在 180 秒正常完成，会扣多少秒？
2. 为什么在相同 48 B200-hours 墙钟预算下，把 `"float32"` 改为 `"bfloat16"` 后，最优模型参数量 $N^*$ 与最优 Token 数 $D^*$ 都会显著上升？

**参考解析**：
1. **预算机制**：API 对**超时失败**的任务全额扣除 `max_runtime_seconds`（600 秒）且只能拿到不完整的 `partial_val_losses`；而对**正常完成**（或提前崩溃）的任务，API 按实际耗时裁剪到 `[1, max_runtime_seconds]` 结算，因此 180 秒完成的任务只会扣除 **180 秒**，其余 420 秒自动退回剩余预算。工程策略上宁可给足安全余量，也不要把 `max_runtime_seconds` 卡死在边缘。
2. **硬件吞吐耦合**：B200 的 BF16 Tensor Core 理论峰值（2,500 TFLOPS）远高于 FP32（80 TFLOPS）。切换至 `"bfloat16"` 后，在同样的 48 小时墙钟时间 $T$ 内，总可执行有效算力 $C = \text{MFU} \cdot \text{Peak} \cdot T$ 暴增一个数量级以上；依据 Chinchilla 规律 $N^* \propto C^a, D^* \propto C^b$（$a, b \approx 0.5$），可支撑的模型规模和训练 Token 数均大幅提升，从而显著压低最终验证损失。
{% enddetails %}

{% details 调试思考题 4（Assignment 4）：MinHash + LSH 带宽参数 $(b, r)$ 调优计算 %}
在 Common Crawl 模糊去重中，你决定使用 $k = 100$ 个独立哈希函数构造 MinHash 签名，并希望将真实 Jaccard 相似度 $s \ge 0.8$ 的近似重复文档以高概率召回，同时尽量过滤掉 $s \le 0.3$ 的无关文档。现有两种分带方案：
- 方案 A：$b = 20, r = 5$
- 方案 B：$b = 5, r = 20$

请计算两种方案在 $s = 0.8$ 与 $s = 0.3$ 处的候选碰撞概率 $P(\text{cand} \mid s) = 1 - (1 - s^r)^b$，并判断应选择哪种方案。

**参考解析**：
- **方案 A（$b=20, r=5$）**：
  - 理论拐点 $s^* \approx (1/20)^{1/5} \approx 0.549$；
  - 在 $s = 0.8$ 处：$s^5 = 0.32768$，$P = 1 - (1 - 0.32768)^{20} = 1 - 0.67232^{20} \approx \mathbf{99.96\%}$（几乎无漏检）；
  - 在 $s = 0.3$ 处：$s^5 = 0.00243$，$P = 1 - (1 - 0.00243)^{20} \approx \mathbf{4.75\%}$（误报极低）。
- **方案 B（$b=5, r=20$）**：
  - 理论拐点 $s^* \approx (1/5)^{1/20} \approx 0.923$；
  - 在 $s = 0.8$ 处：$s^{20} \approx 0.01153$，$P = 1 - (1 - 0.01153)^5 \approx \mathbf{5.63\%}$（召回崩塌，超过 94% 的近似重复被漏掉！）；
  - 在 $s = 0.3$ 处：$P \approx 0\%$。

**结论**：应选择 **方案 A（$b=20, r=5$）**（若想进一步把阈值贴近 0.8，可微调至 $b=10, r=10$，拐点约 $0.794$，在 $s=0.8$ 处召回约 $67.8\%$，或增加总签名长度 $k=200, b=20, r=10$ 使 S 曲线更陡峭，在 $s=0.8$ 处召回达 $89.6\%$ 且 $s=0.3$ 误报趋近于 0）。
{% enddetails %}

{% details 调试思考题 5（Assignment 5）：32× Off-Policy GRPO 梯度爆炸与 RFT 剪枝步长偏差 %}
在 Assignment 5 的 GSM8K 强化学习实验中，你观察到两个异常：
1. 在实现 RFT（`baseline="none"`, `advantage_normalizer="none"`, `loss_normalization="constant"`, $Z = B G L$）的零优势剪枝加速时，原本一个 batch 有 256 条回复，其中只有 16 条正确（其余 240 条奖励为 0）。你只将这 16 条回复送入模型并按普通微批均值 `loss / 16` 反传，结果训练不到 30 步就剧烈过拟合崩塌；
2. 切换到 32× Off-policy GSPO（`cliprange=3e-4`）后，日志显示 `clip_fraction` 迅速升至 100% 且验证准确率停滞不前，而同样的学习率在 On-policy GRPO 上表现稳定。

请分别指出错误根因与修正方案。

**参考解析**：
1. **RFT 剪枝分母错误**：在原始未剪枝的常量归一化 RFT 中，总梯度除以固定常数 $Z = B G L = 256 \times 512$；当你筛掉 240 条零奖励样本后改成除以保留样本数 `16`，相当于把有效梯度**意外放大了 $256 / 16 = 16$ 倍**（在早期正确率仅 1–2% 时甚至放大 50–100 倍！），必然引发策略崩塌。**修复**：跳过零优势样本的前反向计算时，损失聚合仍必须严格除以原完整批次的固定常数 $Z = B G L$（并在微批累加时保持每条保留样本的缩放系数严格为 $1/Z$，绝不随正确样本数动态重缩放）。
2. **32× Off-policy 步幅过大导致全量裁剪**：在 32× Off-policy 下，单次 Rollout 采样后策略连续更新 32 次，若继续沿用 On-policy 的高学习率，前几步 minibatch 更新就足以让序列级几何平均重要性比率 $s^{(i,j)}$ 偏离 $[1 - 3\times 10^{-4}, 1 + 3\times 10^{-4}]$ 窄带之外，导致后续二十多步全部触发悲观裁剪（梯度归零，`clip_fraction = 100%`）。**修正**：检查 GSPO `s^{(i,j)}` 是否在 log 空间严格按 `response_mask` 对有效回复 token 取平均（避免把 padding token 算进均值或把整个序列和忘了除以长度），同时适当降低 Off-policy 学习率或检查 `old_log_probs` 是否在更新前精确使用当前已同步策略计算。
{% enddetails %}
