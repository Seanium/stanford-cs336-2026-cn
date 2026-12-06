在整套大模型系统栈（L01–L17）中，Lecture 10 是**硬件微架构（L05）、融合内核（L06）与训练并行（L07–L08）在推理侧的综合落点**。训练阶段一切张量形状静态已知，核心矛盾是用尽量高的 MFU 烧完算力；而在线推理面向实时并发流量，核心矛盾骤变为**如何在严格的首字延迟（TTFT）与单 token 生成延迟（TPOT）SLA 约束下，突破 Decode 阶段的 HBM 显存带宽墙与动态碎片壁垒**。

![推理系统全景与核心组件架构示意图](/assets/images/inference-schema.png)

---

## 一、Roofline 严密推导：Prefill 与 Decode 的算术强度背离

理解推理系统优化的第一性原理，是将 Transformer 拆解为 **线性投影/MLP（共享权重）** 与 **注意力计算（序列独占 KV Cache）** 两部分，分别在 Prefill（$T = S$）与 Decode（$T = 1$）下计算其算术强度 $I = \text{FLOPs} / \text{Bytes}$。

### 1.1 硬件 Roofline 拐点与临界批大小 $B^*$

对于一块 GPU，其 **硬件平衡点（Ridge Point / 临界算术强度）** 定义为峰值算力与 HBM 显存带宽之比：

$$
I_{\text{hw}} = \frac{\text{Peak Compute (FLOP/s)}}{\text{HBM Bandwidth (Byte/s)}}
$$

以当代旗舰 GPU 的 **BF16 Tensor Core 稠密算力** 与 HBM 带宽为例：

- **NVIDIA H100 SXM**：$\text{FLOPs} = 989\text{ TFLOPS}$，$\text{BW} = 3.35\text{ TB/s}$

$$
I_{\text{H100}}^{\text{BF16}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.2\text{ FLOP/Byte}
$$

- **NVIDIA B200 SXM**：$\text{FLOPs} = 2{,}250\text{ TFLOPS}$，$\text{BW} = 8.0\text{ TB/s}$

$$
I_{\text{B200}}^{\text{BF16}} = \frac{2{,}250 \times 10^{12}}{8.0 \times 10^{12}} \approx 281.3\text{ FLOP/Byte}
$$

### 1.2 MLP 层的算术强度与量化对 $B^*$ 的影响

考虑 SwiGLU MLP 层的三次矩阵乘（$W_{\text{up}}, W_{\text{gate}} \in \mathbb{R}^{D \times F}, W_{\text{down}} \in \mathbb{R}^{F \times D}$），设输入批大小为 $B$，当前步前向 token 数为 $T$，权重量化位宽为 $b_w$ 字节（BF16 为 2，FP8 为 1，INT4 为 0.5），激活值为 BF16（2 字节）：

$$
\text{FLOPs}_{\text{MLP}} = 6 B T D F
$$

$$
\text{Bytes}_{\text{MLP}} = 4 B T D + 4 B T F + 3 b_w D F
$$

当活跃 token 总数 $BT \ll D, F$ 时，分母由权重读取项 $3 b_w DF$ 主导：

$$
I_{\text{MLP}} \approx \frac{6 B T D F}{3 b_w D F} = \frac{2 B T}{b_w}
$$

由此直接解出各阶段表现：
- **BF16 精度（$b_w = 2$）**：$I_{\text{MLP}} \approx B T$。
  - **Prefill（$T = S$）**：$I_{\text{MLP}}^{\text{prefill}} \approx B S$。只要单条提示 $S \ge 295$（甚至 $B=1$），就已跨过 H100 的 Roofline 拐点，稳居**计算受限区**。
  - **Decode（$T = 1$）**：$I_{\text{MLP}}^{\text{decode}} \approx B$。在 H100 上需要并发批大小超过临界值 **$B^* \approx 295$** 才能打满 Tensor Core 算力。
- **权重量化对延迟与临界批大小 $B^*$ 的影响（关键辨析）**：
  - **W4A16（INT4 权重 $b_w = 0.5$，反量化至 BF16 Tensor Core 计算）**：算力上限仍为 BF16 的 989 TFLOPS，但权重访存量降至原来的 $1/4$，此时 $I_{\text{MLP}}^{\text{decode}} \approx 4B$。令 $4B \ge 295$，临界批大小 **$B^*$ 同步缩小 4 倍至 $\approx 74$**；在 $B < 74$ 的访存受限区，Decode 延迟直接降低 **4×**！
  - **W8A8 / FP8（$b_w = 1$，启用 FP8 Tensor Core 使峰值算力翻倍至 1,979 TFLOPS）**：此时权重访存减半使延迟降为 $1/2$（实打实的 **2× 加速**），但由于算力上限也翻倍了，硬件拐点 $I_{\text{H100}}^{\text{FP8}} \approx 590$，而 $I_{\text{MLP}}^{\text{decode}} \approx 2B$，要完全打满 FP8 峰值算力仍需 $B^* \approx 295$（若对比同算力反量化路径则为一半 $\approx 148$）。因此工程上必须区分：**低比特量化在内存墙左侧（$B < B^*$）始终直接线性降低访存延迟**。

### 1.3 Attention 层的死穴：$I_{\text{decode}}^{\text{attn}} < 1$ 与 GQA/MLA 的破局

再看标准 MHA（$K = N$，$KH = D$）配合 FlashAttention（中间 $S \times T$ 矩阵不落 HBM）时的算术强度：

$$
\text{FLOPs}_{\text{Attn}} = 4 B S T D, \qquad \text{Bytes}_{\text{Attn}} = 4 B S D + 4 B T D \implies I_{\text{Attn}} = \frac{S T}{S + T}
$$

- **Prefill（$T = S$）**：$I_{\text{Attn}}^{\text{prefill}} = \frac{S}{2}$。当上下文长度 $S \ge 590$ 时进入计算受限区。
- **Decode（$T = 1$）**：

$$
I_{\text{Attn}}^{\text{decode}} = \frac{S}{S + 1} < 1\text{ FLOP/Byte}
$$

无论批大小 $B$ 堆到 100 还是 1000，只要每个请求独立拥有自己的 MHA KV Cache，Attention 在 Decode 阶段的算术强度**永远锁死在 $< 1$**，距离 H100 的 295 相差近 **300 倍**！

**为何 GQA 与 MLA 能破局？** 设 $N$ 个 Query 头共享 $K$ 组 KV 头（分组比 $G = N / K$），则每从 HBM 读取 1 次某组 K/V 向量，片上 SRAM 可同时服务 $G$ 个 Query 头执行矩阵乘，FLOPs 仍为 $4BSTD$，但 KV 读取量缩减为原来的 $1/G$（在 $S \gg T$ 时主导访存）：

$$
I_{\text{Attn, GQA}}^{\text{decode}} \approx \frac{4 B S D}{4 B S (D / G) + 4 B D} \approx G = \frac{N}{K}
$$

例如 **MQA（$K=1, G=N$）** 或 **MLA（利用矩阵吸收让所有 $N$ 个头共享同一条低秩潜在向量 $c_t \in \mathbb{R}^{512}$）**，可将 Attention 算术强度从 $< 1$ 直接拉升数十倍，大幅缓解长上下文下的 Decode 带宽瓶颈！

```text
算力吞吐 (TFLOPS, 对数坐标)
  ^
  |  989 TFLOPS  +------------------------------+====================  <- H100 BF16 算力顶棚
  |              |                            / |  Prefill (S=2048):
  |              |                          /   |    MLP:  I = B*S (>> 295)
  |              |                        /     |    Attn: I = S/2 = 1024
  |              |                      /       |  (稳居计算受限区 Compute-bound)
  |              |                    /         |
  |              |                  /  <-- B* = 295 (H100 临界拐点)
  |              |                /             |
  |              |              /               |
  |              |            /  Decode MLP:    |
  |              |          /    I ≈ B (BF16)   |
  |              |        /      (典型并发 B=32~128 仍位于带宽斜坡上)
  |              |      /                       |
  |              |    /  3.35 TB/s 带宽斜坡      |
  |              |  /                           |
  |   < 3.35     |/  Decode MHA Attn: I < 1     |
  +--------------+------------------------------+-------------------> 算术强度 I (FLOP/Byte)
  0              1              B              295          1024+
```

<div class="callout" markdown="1">
<strong>核心工程结论：为何长上下文推理必向 KV 压缩与投机解码收敛？</strong><br/>
在大 Batch Size（如 $B=64$）与长序列（如 $S=16\text{K}$）同时出现时，MLP 的权重读取被 $B$ 摊薄，而 MHA 的 KV Cache 读取体积 $B \cdot S \cdot 4 L N H$ 不仅不可共享，还会迅速反超模型参数体积成为绝对主导。此时单纯扩 Batch 只会触发显存容量爆炸（OOM），唯一出路是从架构上压缩单 token KV 字节数（GQA / MLA / CLA / 量化 KV），并利用投机解码一次性把 $T=1$ 抬升为 $T=K+1$。
</div>

---

## 二、KV Cache 压缩、MLA 矩阵吸收与量化技术对比

### 2.1 主流架构级 KV 缩减方案全景对比

以典型大型模型配置作为标尺，对比讲义涵盖的五大架构路线在单层单 token KV 存储维度、感受野与硬件行为上的差异：

| 架构方案 | 单 token KV 缓存维度（每层） | KV 压缩比（vs MHA） | 关键硬件/数学机制 | 精度与工程权衡 |
| :--- | :--- | :---: | :--- | :--- |
| **MHA（标准多头）** | $2 \cdot N \cdot H$ | $1\times$ | 每 Query 头独占 K/V | 表达力强，但长上下文/大并发极易 OOM |
| **MQA（多查询）** | $2 \cdot 1 \cdot H$ | $N\times$ | 全部 $N$ 个头共享 1 组 K/V | 极限压缩 KV，但多任务/长文精度易退化 |
| **GQA（分组查询）** | $2 \cdot K \cdot H$ | $N/K\times$ | $G=N/K$ 个头共享 1 组 K/V | 工业界主流平衡点（如 Llama 3 取 $G=8$） |
| **MLA（多头潜在）** | $d_c + d_R$（DeepSeek-V2 为 $512+64=576$） | 约 $20\times \sim 57\times$ | 低秩联合投影 + **矩阵吸收（Weight Absorption）** | 精度甚至反超 MHA，但需解耦 RoPE 维度 |
| **CLA（跨层共享）** | 相邻 $m$ 层共享 1 份 KV | 额外 $m\times$ | 跨层复用 Key/Value 激活 | 进一步外推精度-KV 体积 Pareto 前沿 |
| **SWA（滑动窗口）** | 仅存最近 $W$ 步（与 $S$ 无关） | $S/W\times$ | 环形缓冲区截断历史 KV | 显存严格 $O(W)$，需与全局层混合防遗忘 |
| **SSM / 线性注意力** | 固定大小隐状态（如 Mamba-2） | $\infty$（$O(1)$） | 递推状态矩阵替代历史序列 KV | 长上下文常数级显存，精准检索需混合 Transformer 层 |

![DeepSeek-V2 提出的 MLA 低秩键值联合压缩机制示意图](/assets/images/mla-schema.png)

{% details 深度剖析：MLA 如何在 Decode 阶段通过“矩阵吸收”避免显存爆炸？ %}
很多工程师初读 MLA 时会有一个疑问：如果推理时还要把缓存的 $512$ 维潜在向量 $c_t$ 通过上投影矩阵 $W_{UK}, W_{UV}$ 还原成完整 $N \cdot H$ 维的 $K_t, V_t$ 再做注意力，那计算时显存带宽与 SRAM 不还是和 MHA 一样大吗？

**答案在于矩阵结合律（Matrix Absorption）**：
忽略 RoPE 部分，第 $i$ 个头在位置 $t$ 的注意力打分与输出为：

$$
q_t^{(i)} = W_Q^{(i)} h_t, \qquad k_j^{(i)} = W_{UK}^{(i)} c_j, \qquad v_j^{(i)} = W_{UV}^{(i)} c_j
$$

1. **吸收 $W_{UK}$ 进 $W_Q$**：计算注意力分数内积时：

$$
(q_t^{(i)})^\top k_j^{(i)} = (W_Q^{(i)} h_t)^\top (W_{UK}^{(i)} c_j) = \big(\underbrace{(W_{UK}^{(i)})^\top W_Q^{(i)}}_{\tilde{W}_Q^{(i)}} h_t\big)^\top c_j
$$

推理服务启动时只需离线预计算吸收矩阵 $\tilde{W}_Q^{(i)}$，Decode 时直接拿变换后的 $\tilde{q}_t^{(i)}$ 与 HBM 中压缩的 $c_j \in \mathbb{R}^{512}$ 做点积——**完全无需还原 $k_j^{(i)}$**！
2. **吸收 $W_{UV}$ 进输出投影 $W_O$**：加权求和输出时：

$$
o_t = \sum_i W_O^{(i)} \left(\sum_j \alpha_{t,j}^{(i)} W_{UV}^{(i)} c_j\right) = \sum_i \underbrace{(W_O^{(i)} W_{UV}^{(i)})}_{\tilde{W}_O^{(i)}} \left(\sum_j \alpha_{t,j}^{(i)} c_j\right)
$$

同样只需先对压缩态 $c_j$ 加权求和，最后再乘吸收矩阵 $\tilde{W}_O^{(i)}$——**同样无需还原 $v_j^{(i)}$**！
3. **为何 64 维 RoPE 必须解耦？** 因为旋转矩阵 $R_{\Theta, j}$ 夹在 $q$ 与 $k$ 中间且依赖位置 $j$，即 $(q_t)^\top R_{\Theta, j-t} W_{UK} c_j$ 无法跨 $j$ 合并进静止权重，因此才需要单独留出 64 维无吸收的解耦 RoPE Key。
{% enddetails %}

### 2.2 量化工程（LLM.int8() / AWQ / FP8）的核心机制

大模型权重量化的最大障碍并非权重本身，而是少数**系统性离群激活通道（Systematic Outlier Channels）**——某些特定通道的激活值比常规通道大出 $10\times \sim 100\times$，任何微小的权重量化舍入误差乘以巨幅激活后都会被急剧放大。主流方案通过三条不同路径攻克该难题：

![AWQ 架构原理：依据激活幅值保护 0.1%–1% 显著权重通道](/assets/images/awq-schema.png)

1. **`LLM.int8()`（混合精度离群分解）**：运行期动态检测幅值超过阈值的激活列，将矩阵乘拆分为“99.9% 常规通道的 INT8 GEMM + 0.1% 离群通道的 FP16 GEMM”，保精度但运行时分支开销较高。
2. **AWQ（Activation-Aware Weight Quantization）**：既然只有 0.1%–1% 对应大激活的权重通道显著，AWQ 不采用硬件低效的混合精度存储，而是通过纯数学等价变换对输入通道缩放 $s > 1$（$Y = (X \cdot \text{diag}(s)^{-1})(\text{diag}(s) \cdot W)$），把显著权重等比例放大后再统一量化为 INT4/INT3，从而在不改内核精度的前提下大幅降低相对量化误差（FP16 $\to$ INT3 实现 4× 显存压缩、3.2× 加速）。
3. **FP8（E4M3）**：保留 4 位指数位与 3 位尾数位（范围 $[-240, 240]$），指数分布天然匹配神经网络钟形分布且受 H100/B200 Tensor Core 原生支持，配合逐块/逐张量动态缩放，已成为大集群部署的默认低精度标准。

---

## 三、投机解码（Speculative Decoding）完整数学证明与硬件剖析

### 3.1 为什么投机解码能打破 Decode 的访存墙？

假设使用草稿模型 $p$ 串行生成 $K$ 个候选 token（由于 $p$ 参数量仅目标模型 $q$ 的 $1\% \sim 10\%$，耗时极低），然后将前缀末尾 token 与这 $K$ 个草稿 token 一起构成长度为 $T = K + 1$ 的批输入，一次性送入目标模型 $q$ 并行前向计算：
- 目标模型 $q$ 从 HBM 读取一次全部权重，却同时输出了 $K + 1$ 个位置的目标概率分布 $q_1, q_2, \dots, q_{K+1}$；
- 对目标模型的 MLP 层而言，算术强度从 $B$ 瞬间跃升为 **$B(K+1)$**——相当于用 1 次 Decode 的 HBM 访存代价，验证并推进至多 $K+1$ 个 token！

### 3.2 通用离散词表 $|V| \ge 2$ 下的无损性严格证明

下面对任意大小词表 $\mathcal{V}$ 证明：**修正拒绝采样算法生成的每一 token 的边际概率分布严格等于目标模型 $q(x)$**（即 100% 无损）。

**算法定义**（给定草稿分布 $p(x)$ 与目标分布 $q(x)$）：
1. 从草稿分布采样候选词 $x \sim p(x)$；
2. 以接受概率 $r(x) = \min\left(1, \frac{q(x)}{p(x)}\right)$ 接受 $x$；
3. 若被拒绝（概率 $1 - r(x)$），则从归一化残差分布采样替换词 $x' \sim p_{\text{res}}(x)$：

$$
p_{\text{res}}(x) = \frac{\max(0, q(x) - p(x))}{Z}, \qquad Z = \sum_{y \in \mathcal{V}} \max(0, q(y) - p(y))
$$

**证明**：首先计算总的“被拒绝事件”发生概率 $P(\text{reject})$：

$$
\begin{aligned}
P(\text{reject}) &= \sum_{y \in \mathcal{V}} p(y) \left(1 - \min\left(1, \frac{q(y)}{p(y)}\right)\right) \\
&= \sum_{y \in \mathcal{V}} \big(p(y) - \min(p(y), q(y))\big) \\
&= \sum_{y \in \mathcal{V}} \max(0, p(y) - q(y))
\end{aligned}
$$

由于 $\sum_y p(y) = \sum_y q(y) = 1$，有 $\sum_y (q(y) - p(y)) = 0$，因此正部之和必等于负部之和：

$$
P(\text{reject}) = \sum_{y \in \mathcal{V}} \max(0, p(y) - q(y)) = \sum_{y \in \mathcal{V}} \max(0, q(y) - p(y)) = Z
$$

现在计算任意词 $x \in \mathcal{V}$ 最终被输出的概率 $P(\text{output} = x)$（由“直接被接受”与“其他/自己被拒绝后残差重采样命中 $x$”两互斥事件组成）：

$$
\begin{aligned}
P(\text{output} = x) &= P(\text{draft}=x \land \text{accept}) + P(\text{reject}) \cdot p_{\text{res}}(x) \\
&= p(x) \cdot \min\left(1, \frac{q(x)}{p(x)}\right) + Z \cdot \frac{\max(0, q(x) - p(x))}{Z} \\
&= \min(p(x), q(x)) + \max(0, q(x) - p(x)) \\
&= q(x)
\end{aligned}
$$

最后一个等号恒成立（分 $q(x) \ge p(x)$ 与 $q(x) < p(x)$ 两种情况立得）：若 $q(x) \ge p(x)$，和为 $p(x) + (q(x) - p(x)) = q(x)$；若 $q(x) < p(x)$，和为 $q(x) + 0 = q(x)$。证毕！

![投机采样算法流程图：草稿模型提议、目标模型并行评估与修正拒绝采样](/assets/images/speculative-sampling-algorithm.png)

### 3.3 投机验证流水线与期望加速比建模

```text
[Step t]  草稿模型 p 串行快速草拟 K=4 个 Token:  x1 -> x2 -> x3 -> x4   (耗时: K * c * T_target)
                                                   |     |     |     |
                                                   v     v     v     v
[Verify]  目标模型 q 单次并行验证 (T = K+1):     [前缀末尾, x1,  x2,  x3,  x4] -> 并行输出 q1, q2, q3, q4, q5
                                                   |     |     |
                                                   v     v     v
[Check ]  顺序检验拒绝采样:                       Accept Accept Reject! (假设 x3 被拒)
                                                               |
                                                               v
                                                   从 norm(max(0, q3 - p3)) 采样 x3'，丢弃 x4 与 KV
                                                   本轮共推进 3 个无损 Token: [x1, x2, x3']
```

设草稿模型单步延迟为目标模型单步延迟的 $c$ 倍（通常 $c \approx 0.05 \sim 0.15$），平均单步接受率为 $\alpha \in (0, 1)$，草拟长度 $K$（或 $\gamma$）。在独立同分布近似下，每轮验证期望接受的 token 总数（含最后纠正或额外附赠的 1 个 token）为 $\frac{1 - \alpha^{K+1}}{1 - \alpha}$，一轮总耗时占比为 $K c + 1$，因此理论加速比为：

$$
\text{Speedup} \approx \frac{1 - \alpha^{K+1}}{(1 - \alpha)(K c + 1)}
$$

为进一步推高 $\alpha$ 并降低 $c$，前沿系统引入了 **Medusa**（多解码头一次预测多步）与 **EAGLE**（复用目标模型顶层隐状态 + 树状注意力并行验证多条草拟路径，一次性检验一棵候选树而非单链）。

![Medusa 多头并行草拟与 EAGLE 特征级草拟及树状验证对比](/assets/images/medusa-eagle.png)

---

## 四、动态服务调度：Continuous Batching、PagedAttention 与 PD 分离

即使单步算子与模型结构已充分优化，在线推理系统仍面临严酷的排队与内存碎片挑战。现代推理引擎（vLLM、SGLang、TensorRT-LLM）的三大支柱性系统设计协同解决这一难题：

### 4.1 Continuous Batching（迭代级调度 + 选择性批处理）

- **Iteration-level Scheduling（Orca）**：彻底抛弃“等整批最长序列输出 EOS 才换批”的静态批处理，把调度粒度精确到**每一个 Decode 迭代步**。序列 $A$ 在第 12 步遇到 EOS 立即离开并返回客户端，新到达的请求 $D$ 在第 13 步即可插队进入（先完成 Prefill 后并入活跃 Decode 池），使 GPU 利用率趋近 100%。
- **Selective Batching**：解决变长张量无法直接批处理的问题——将线性投影、LayerNorm 与 MLP 中的所有活跃 token 沿 token 维首尾相接打包为 `[sum(T_i), D]` 的一维无 Padding 稠密矩阵执行 GEMM；仅在 Attention 阶段借助自定义核函数（PagedAttention / FlashInfer）按各序列真实长度索引其 KV 块独立计算。

### 4.2 PagedAttention 虚拟内存分页与前缀共享

![两个并发请求通过块表共享前缀 KV 物理块示意](/assets/images/paged-attention-logical.png)

![并行采样（Parallel Sampling）中的前缀共享与块级写时复制机制](/assets/images/paged-attention-parallel.png)

- **分页隔离碎片**：将每个请求的逻辑 KV 序列切分为固定大小（如 `block_size = 16` 个 token）的物理页块，借助 Block Table 映射到 HBM 任意空闲物理地址，彻底消灭外部碎片，将内部碎片限制在最后一个物理块的半页以内（< 4%）。
- **Copy-on-Write（写时复制）**：对于共享相同系统提示词的请求，或同一提示下并行采样多条候选轨迹（如 RLVR 中的 GRPO 组采样），多个请求在块表中直接指向同一批只读物理前缀块；直到生成出现分叉写入新 token 时，才按块触发写时复制，将显存开销降至最低。

### 4.3 Prefill-Decode 分离（PD Disaggregation）

即便有了 Continuous Batching 与 PagedAttention，在**同一块 GPU 上混部 Prefill 与 Decode** 仍存在严重的相互干扰（Chunked Prefill 虽可缓解但无法根除）：
- 长 Prompt 的 Prefill 是重度计算密集型，一旦插入当前批次，会导致同批正在流式输出的 Decode 请求经历长达数百毫秒的**Token 间延迟毛刺（Inter-Token Latency / TPOT Spike）**；
- Prefill 需要大算力（高 FLOPS 密度、较小并发度以保 TTFT），Decode 需要大显存容量与带宽（超大 Batch Size 以摊薄权重读取），两阶段甚至最适合不同的张量并行度（TP）与硬件 SKU 配比。

![Prefill 与 Decode 阶段分离架构示意图](/assets/images/prefill-decode.png)

**PD 分离架构（DistServe / Splitwise / Mooncake）** 的核心拓扑：

```text
用户请求 ---> [ 路由调度器 ]
                  |
                  +---> [ Prefill 集群 ] (计算型节点 / 小 Batch / 极致压低 TTFT)
                              |
                              |  1. 并行计算 Prompt 首字与初始 KV Cache
                              |  2. 通过 NVLink / RDMA 异步点对点传输 KV Cache
                              v
                        [ Decode 集群 ]  (大显存带宽节点 / 超大 Batch / 极致稳定 TPOT)
                              |
                              +---> 流式输出 Token 2, 3, ..., EOS
```

通过将 Prefill 节点与 Decode 节点物理隔离并经由高速互联（NVLink / InfiniBand RDMA）流式传输 KV Cache，系统可以独立为 Prefill 调优 TTFT、为 Decode 调优 TPOT 与吞吐，彻底消除两阶段间的算力抢占与 SLA 抖动。

<div class="callout" markdown="1">
<strong>系统工程师面试与实战检查表（Checklist）</strong><br/>
在排查线上推理服务吞吐不达标或尾延迟飙升时，请按以下顺序定位瓶颈：<br/>
1. <strong>显存容量与碎片</strong>：检查 KV Cache 块利用率与并发上限（确认是否启用 PagedAttention 与前缀缓存 Radix/Prefix Caching）；<br/>
2. <strong>TTFT vs TPOT 互相干扰</strong>：观察 Prefill 长请求到达时 TPOT 是否同步尖峰（评估启用 Chunked Prefill 或 PD 分离）；<br/>
3. <strong>CPU Launch 开销</strong>：在低并发小 Batch 时检查 Nsight trace 中是否存在 CUDA Kernel Launch 气泡（启用 CUDA Graphs）；<br/>
4. <strong>算术强度上限</strong>：核对架构是否已用 GQA/MLA、权重是否启用 FP8/AWQ 量化，以及低并发场景是否引入投机解码（EAGLE）。
</div>

---

## 五、深度推导与自测思考题

{% details 思考题 1：计算 GQA + FP8 量化下 Llama 3 70B 级模型在 H100 上的单卡/多卡 KV 容量与 Decode 临界吞吐 %}
**题目**：某 70B 模型配置为 $L = 80$ 层，模型维 $D = 8192$，Query 头数 $N = 64$，采用 GQA（KV 头数 $K = 8$），单头维 $H = 128$。
1. 若权重采用 **FP8（1 字节/参数）**，KV Cache 仍采用 **BF16（2 字节/元素）**，计算该模型权重总占用及每 1024 tokens 上下文单序列的 KV Cache 显存。
2. 若部署在 **2× H100 80GB（共 160 GB 显存，总聚合带宽 $6.7\text{ TB/s}$，忽略 TP 通信耗时）** 上，当平均序列长 $S = 4096$ 时，单机最多能并发容纳多少条序列（Batch Size $B_{\max}$）？此时理论 Decode 延迟（TPOT）与总吞吐是多少？

**分步解答**：
1. **权重与单序列 KV 核算**：
   - 模型总参数约 $70 \times 10^9$，FP8 精度下权重大约占用 **$70\text{ GB}$**。
   - 每 token 每层的 KV Cache 元素数为 $2 \times K \times H = 2 \times 8 \times 128 = 2048$ 个元素。
   - 全模型 80 层、BF16（2 字节）下，单 token KV Cache 占：$80 \times 2048 \times 2 = 327{,}680\text{ Bytes} = 320\text{ KiB} \approx 0.328\text{ MB}$。
   - 当 $S = 1024$ 时，单序列 KV Cache $= 1024 \times 320\text{ KiB} = 320\text{ MiB} \approx 0.336\text{ GB}$；对比标准 MHA（$K=64$ 时为 $2.68\text{ GB}$），GQA 整整节省了 **8×** KV 显存。
2. **2× H100 并发上限与性能极限**：
   - 当 $S = 4096$ 时，单序列 KV Cache $= 4 \times 320\text{ MiB} = 1{,}280\text{ MiB} = 1.25\text{ GiB} \approx 1.342\text{ GB}$。
   - 2× H100 总显存 $160\text{ GB}$（按 10 进制 GB 计，扣除 $70\text{ GB}$ 权重及约 $10\text{ GB}$ 激活/框架预留，剩余约 $80\text{ GB}$ 给 KV Cache）。
   - 最大并发数 $B_{\max} \approx \lfloor 80 / 1.342 \rfloor = 59$ 条并发序列。
   - 满载 $B = 59$ 时，每步 Decode 读取数据量 $\approx 70 + 79.2 = 149.2\text{ GB}$。
   - 理论单步延迟 $\text{TPOT} \approx \frac{149.2\text{ GB}}{6.7\text{ TB/s}} \approx 22.3\text{ ms/token}$；理论总吞吐 $\approx \frac{59}{0.0223\text{ s}} \approx 2{,}646\text{ tokens/s}$。
{% enddetails %}

{% details 思考题 2：在投机解码中，为何“过度拉长草稿步数 $K$”反而会导致端到端减速？ %}
**题目**：设草稿模型单步耗时为目标模型单步耗时的 $c = 0.1$，单步平均接受率为 $\alpha = 0.7$。利用期望加速比公式 $\text{Speedup}(K) = \frac{1 - \alpha^{K+1}}{(1 - \alpha)(K c + 1)}$，计算 $K = 2, 4, 8, 16$ 时的理论加速比，并从公式与硬件两个层面解释为何存在最优 $K^*$。

**分步解答**：
代入 $\alpha = 0.7, c = 0.1$（即 $1 - \alpha = 0.3$）：
- **$K = 2$**：$\text{Speedup} = \frac{1 - 0.7^3}{0.3 \times 1.2} = \frac{0.657}{0.36} \approx \mathbf{1.825\times}$
- **$K = 4$**：$\text{Speedup} = \frac{1 - 0.7^5}{0.3 \times 1.4} = \frac{0.83193}{0.42} \approx \mathbf{1.981\times}$（接近最优峰值！）
- **$K = 8$**：$\text{Speedup} = \frac{1 - 0.7^9}{0.3 \times 1.8} = \frac{0.9596}{0.54} \approx \mathbf{1.777\times}$
- **$K = 16$**：$\text{Speedup} = \frac{1 - 0.7^{17}}{0.3 \times 2.6} = \frac{0.9977}{0.78} \approx \mathbf{1.279\times}$

**双层原理解析**：
1. **数学收益递减 vs 线性串行税**：第 $k$ 个草稿 token 只有在前面 $k-1$ 个全被接受的前提下才会被检验到，其贡献期望推进呈指数衰减（$\alpha^k$），期望收益上限封死在 $\frac{1}{1-\alpha} \approx 3.33$ 个 token；然而草稿模型自回归生成 $K$ 步的时间成本 $K c$ 却是线性增长的，导致 $K > 4$ 后分母增长快于分子。
2. **硬件算术强度拐点切换**：在大并发 Batch Size $B$ 下（如 $B=64$），一次验证 $K+1$ 个 token 意味着同时向目标模型输入 $B(K+1)$ 个 token；一旦 $B(K+1)$ 超过硬件临界强度 $I_{\text{hw}} \approx 295$（例如 $B=64, K=8 \implies 576 > 295$），目标模型验证阶段不再是“免费搭便车”的访存受限，而是会转为**计算受限**，验证耗时本身也开始随 $K$ 线性膨胀，进一步压低甚至逆转加速比！
{% enddetails %}

{% details 思考题 3：PagedAttention 如何处理 Beam Search（束宽 $W=4$）或 GRPO 组采样的显存映射？ %}
**题目**：某 GRPO 强化学习 rollout 阶段需要对同一道 2048-token 的数学题提示并行采样 $G = 8$ 条思考链，每条生成 1024 tokens，PagedAttention 块大小 `block_size = 16`。对比“传统连续分配”与“PagedAttention + CoW 前缀共享”各自消耗的物理块数量（忽略最后半块差异）。

**分步解答**：
- 提示词长度 $2048$ tokens 对应 $2048 / 16 = 128$ 个 KV 块；每条生成链 $1024$ tokens 对应 $1024 / 16 = 64$ 个 KV 块。
1. **传统连续分配（无共享、按 max_len = 3072 预分配）**：
   - 每条轨迹独立占用 $(128 + 64) = 192$ 个块；
   - $G = 8$ 条轨迹共需 $8 \times 192 = \mathbf{1536}$ **个物理块**（若实际某轨迹仅生成 200 tokens 即结束，剩余块也无法回收复用）。
2. **PagedAttention + Copy-on-Write 前缀共享**：
   - 公共提示词的 **128 个物理块** 在 $G=8$ 条轨迹的块表中只存 **1 份物理副本**（引用计数 `ref_count = 8`）；
   - 各自生成的差异化阶段共需 $8 \times 64 = 512$ 个块（严格按需逐块动态分配，未生成完不提前占用）；
   - 总物理块消耗仅为 $128 + 512 = \mathbf{640}$ **个物理块**，**直接节省 58.3% 显存**（若提示更长如 $8\text{K}$ 上下文、输出较短，显存节省可达 $80\%+$），同时允许将节省出的 HBM 转化为更大的并发采样组数，成倍加速 RL Rollout 吞吐！
{% enddetails %}
