如果说 Lecture 3 确立了现代稠密 Transformer 的标准基座（Pre-Norm + RMSNorm + SwiGLU + RoPE + QK-Norm），那么 **Lecture 4** 则直面大语言模型迈向超长上下文（128K–10M tokens）与超大规模（600B–1T+ 参数）时遭遇的两堵物理墙：**注意力墙（KV Cache 显存容量/带宽瓶颈与 $O(n^2)$ 预填充算力）**与**稠密参数墙（总知识容量与单 Token 激活 FLOPs 的强绑定）**。本精学指南从硬件账本与线性代数底层出发，逐一拆解 KV Cache 压缩与 MLA 矩阵吸收、线性/SSM/混合注意力的 $O(1)$ 状态对偶，以及细粒度 MoE 的组合数学、无辅助损失均衡与 Dropless 系统数据通路。

---

## 一、全局学习地图：Lecture 4 在系统栈中的位置

在现代 LLM 训练与推理栈中，计算与访存瓶颈随阶段剧烈分化：

| 系统瓶颈维度 | 稠密标准 Transformer（L03） | 注意力替代方案（L04 上半场） | 稀疏混合专家 MoE（L04 下半场） |
| :--- | :--- | :--- | :--- |
| **Prefill 算力复杂度** | $O(n^2 d)$（长文本被注意力支配） | 线性/SSM $O(n d^2)$；DSA $O(n k d)$ | FFN 算力仍为 $O(n d_{\mathrm{active}})$ |
| **Decode 访存瓶颈** | 每层读取 $2 n_h d_h T$ 的 KV Cache | **MLA** 压缩 93%+；**GDN/Mamba-2** 降至 $O(1)$ 状态 | 权重从静态稠密变为跨卡离散专家读取 |
| **参数量与 FLOPs 耦合** | 必须同步放大（$C \approx 6ND$） | 保持不变 | **彻底解耦**：总参 $N_{\mathrm{total}} \gg N_{\mathrm{active}}$ |
| **主要工程代价** | 长上下文 OOM 与极低算术强度 | 固定状态的精确召回（Recall）容量衰减 | All-to-All 通信、负载倾斜与路由数值不稳定 |

<div class="callout" markdown="1">

**核心工程直觉（Two Decouplings）**：Lecture 4 的全部技术创新都可以归纳为两次“解耦”——**上半场**将推理显存/状态大小与序列长度 $T$ 解耦（或大幅降低每 token 的潜在表示维度）；**下半场**将模型的知识存储参数量与单 token 的计算 FLOPs 解耦。两者最终在 **DeepSeek-V3**（MLA + Fine-Grained Auxiliary-Loss-Free MoE + MTP）以及 **Qwen3-Next / Nemotron 3**（3:1 GDN/Mamba-2 + MoE）中完成系统级合流。

</div>

---

## 二、KV Cache 显存账本与 MLA 矩阵吸收全推导

### 1. 从 MHA 到 GQA/MQA 再到 MLA 的每 Token KV Cache 账本

考虑第 $l$ 层拥有 $n_h$ 个注意力头、每头维度为 $d_h$、模型总层数为 $L$。在 BF16/FP16（每个标量占 2 Bytes）下，单个 token 在单层与整网中的 KV Cache 占用如下表（以 **DeepSeek-V3** 典型配置 $n_h = 128,\; d_h = 128,\; d_c = 512,\; d_R = 64,\; L = 61$ 为例）：

| 注意力变体 | 单层单 Token 缓存标量数 | DeepSeek-V3 维度下每层标量数 | 每 Token 全网字节数（BF16, $L=61$） | 128K 上下文单并发 KV 显存 | 相对 MHA 压缩比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MHA（多头注意力）** | $2 n_h d_h$ | $2 \times 128 \times 128 = 32,768$ | $3,997,696\;\text{B} \approx 3.81\;\text{MB}$ | $\approx 488\;\text{GB}$ | $1.0\times$ |
| **GQA（分组 $g=8$，$n_{kv}=16$）** | $2 n_{kv} d_h$ | $2 \times 16 \times 128 = 4,096$ | $499,712\;\text{B} \approx 488\;\text{KB}$ | $\approx 61.0\;\text{GB}$ | $8.0\times$ |
| **MQA（单头 KV，$n_{kv}=1$）** | $2 d_h$ | $2 \times 1 \times 128 = 256$ | $31,232\;\text{B} \approx 30.5\;\text{KB}$ | $\approx 3.81\;\text{GB}$ | $128.0\times$ |
| **MLA（DeepSeek-V2/V3）** | $d_c + d_R$ | $512 + 64 = \mathbf{576}$ | $70,272\;\text{B} \approx \mathbf{68.6\;\text{KB}}$ | $\approx \mathbf{8.58\;\text{GB}}$ | $\mathbf{56.9\times}$ |

关键工程洞察：**MLA 仅缓存与约 2.25 个 MQA 头相当的字节数（576 标量/层），却在代数上等价于拥有全部 $n_h=128$ 个独立表达头的低秩注意力（甚至在性能上超越 MHA）**。

---

### 2. MLA 的矩阵吸收（Matrix Absorption）与解耦 RoPE 推导

设当前解码步 $t$ 的隐藏状态为 $\mathbf{h}_t \in \mathbb{R}^{d}$。如果我们在 Decode 阶段先把缓存的潜在向量 $\mathbf{c}_s^{KV} \in \mathbb{R}^{d_c}$ 显式升维还原成所有头的 $\mathbf{k}_{s,i}^C = W_i^{UK} \mathbf{c}_s^{KV}$ 与 $\mathbf{v}_{s,i}^C = W_i^{UV} \mathbf{c}_s^{KV}$，那么每步解码依然需要从 HBM 中写出再读出庞大的多头 $K, V$ 激活，算力与访存都会退化回 MHA 水平！

MLA 真正的核心魔法在于**利用线性算子的结合律，将上投影矩阵 $W^{UK}$ 和 $W^{UV}$ 在推理时直接吸收掉，使 Attention 全程直接在潜在空间 $\mathbb{R}^{d_c}$ 中计算**：

![Slide 57](/assets/slides/lec04/slide-57.jpg)

#### （1）为什么 RoPE 会破坏朴素的矩阵吸收？

假设没有位置编码（NoPE），对于第 $i$ 个头（维度 $d_h$），查询与键的内积为：

$$
\langle \mathbf{q}_{t,i}^C,\; \mathbf{k}_{s,i}^C \rangle = (\mathbf{q}_{t,i}^C)^\top (W_i^{UK} \mathbf{c}_s^{KV}) = \underbrace{\left( (\mathbf{q}_{t,i}^C)^\top W_i^{UK} \right)}_{\tilde{\mathbf{q}}_{t,i} \in \mathbb{R}^{1 \times d_c}} \mathbf{c}_s^{KV}
$$

由于 $W_i^{UK} \in \mathbb{R}^{d_h \times d_c}$ 对所有历史位置 $s$ 完全相同，我们可以先把长度为 $d_h$ 的当前查询向量 $\mathbf{q}_{t,i}^C$ 左乘 $W_i^{UK}$（如果 Query 未压缩甚至可以离线合并进 $W_i^Q$），直接投影到潜在空间 $\mathbb{R}^{d_c}$，然后直接与缓存的 $\mathbf{c}_s^{KV}$ 做点积！**完全不需要把 $\mathbf{c}_s^{KV}$ 还原成 $\mathbf{k}_{s,i}^C$**。

但是，如果直接在 $\mathbf{q}_{t,i}^C$ 与 $\mathbf{k}_{s,i}^C$ 上施加旋转位置编码（RoPE）：

$$
\langle R_t \mathbf{q}_{t,i}^C,\; R_s \mathbf{k}_{s,i}^C \rangle = (\mathbf{q}_{t,i}^C)^\top \left( R_t^\top R_s \right) W_i^{UK} \mathbf{c}_s^{KV} = (\mathbf{q}_{t,i}^C)^\top R_{s-t} W_i^{UK} \mathbf{c}_s^{KV}
$$

中间夹着的旋转矩阵 $R_{s-t}$ **同时依赖当前位置 $t$ 和历史位置 $s$**！$R_{s-t}$ 无法越过 $W_i^{UK}$ 与 $(\mathbf{q}_{t,i}^C)^\top$ 合并，因此每一对 $(t, s)$ 都必须先乘 $W_i^{UK}$ 再乘 $R_s$，矩阵吸收彻底失效。

#### （2）解耦 RoPE（Decoupled RoPE）的完整计算流

DeepSeek-V2/V3 将每个头的 Query 和 Key 拆分为**无 RoPE 的内容子空间**与**施加 RoPE 的位置子空间**，并拼接起来：

$$
\mathbf{q}_{t,i} = \begin{bmatrix} \mathbf{q}_{t,i}^C \\ \mathbf{q}_{t,i}^R \end{bmatrix} \in \mathbb{R}^{d_h + d_R}, \qquad
\mathbf{k}_{s,i} = \begin{bmatrix} \mathbf{k}_{s,i}^C \\ \mathbf{k}_s^R \end{bmatrix} = \begin{bmatrix} W_i^{UK} \mathbf{c}_s^{KV} \\ \mathrm{RoPE}_s(W^{KR} \mathbf{h}_s) \end{bmatrix} \in \mathbb{R}^{d_h + d_R}
$$

注意 $\mathbf{k}_s^R \in \mathbb{R}^{d_R}$ 在**所有 $n_h$ 个头之间共享**（类似 MQA，只占 $d_R=64$ 个标量缓存）。此时两者的注意力打分严格拆解为两个独立项之和：

$$
\mathbf{q}_{t,i}^\top \mathbf{k}_{s,i} = \underbrace{\left( (\mathbf{q}_{t,i}^C)^\top W_i^{UK} \right) \mathbf{c}_s^{KV}}_{\text{在潜在空间 }\mathbb{R}^{d_c}\text{ 直接打分（已吸收 }W_i^{UK}\text{）}} + \underbrace{(\mathbf{q}_{t,i}^R)^\top \mathbf{k}_s^R}_{\text{在共享 RoPE 空间 }\mathbb{R}^{d_R}\text{ 打分}}
$$

#### （3）Value 侧的上投影吸收（$W^{UV}$ 合并进 $W^O$）

算完 Softmax 权重 $\alpha_{t,s}^{(i)}$ 后，第 $i$ 个头原本需要计算 $\mathbf{o}_{t,i} = \sum_{s=1}^t \alpha_{t,s}^{(i)} (W_i^{UV} \mathbf{c}_s^{KV})$，再经过输出投影 $\mathbf{u}_t = \sum_{i=1}^{n_h} W_i^O \mathbf{o}_{t,i}$。利用线性分配律，先把注意力权重对潜在向量加权求和：

$$
\tilde{\mathbf{o}}_{t,i} = \sum_{s=1}^t \alpha_{t,s}^{(i)} \mathbf{c}_s^{KV} \in \mathbb{R}^{d_c}, \qquad \mathbf{u}_t = \sum_{i=1}^{n_h} \left( W_i^O W_i^{UV} \right) \tilde{\mathbf{o}}_{t,i}
$$

这样连历史 $\mathbf{v}_{s,i}^C$ 也无需在 Attention 内还原，整条 Decode 数据通路（MatMul-Absorption Datapath）如下：

```text
[Decode Step t]
   h_t ──► W^{DQ} ──► c_t^Q ──► W^{UQ} ──► q_{t,i}^C (n_h × d_h) ──► [吸收 W_i^{UK}] ──► q̃_{t,i} (n_h × d_c)
     │                                                                                        │
     ├──► W_i^{QR} + RoPE_t ──► q_{t,i}^R (n_h × d_R) ────────────────────────────────────────┼──► Attention Score
     │                                                                                        │    (直接与 KV Cache 点积)
     └──► W^{DKV} ──► c_t^{KV} (d_c=512) ──┐                                                  │
          W^{KR}+RoPE_t ──► k_t^R (d_R=64) ┴──► [Append to KV Cache: 仅 576 维/层] ───────────┘
                                                     │
                                                     ▼ (加权求和直接得潜在输出 õ_{t,i} ∈ R^{d_c})
                                              [吸收 W_i^O · W_i^{UV}] ──► u_t ∈ R^d
```

#### （4）Decode 阶段的算术强度（Arithmetic Intensity）跃升

在 Decode 阶段（Batch Size = $B$，历史长度 = $T$，单步只生成 1 个 token）：
- **标准 MHA**：每个头读取 $2 T d_h$ 个参数，只执行 $4 T d_h$ FLOPs（Q·K 和 P·V），算术强度恒为 $\frac{4 T d_h}{2 T d_h \times 2\text{B}} = \mathbf{1\;\text{FLOP/Byte}}$（极度受限于 HBM 带宽！）。
- **GQA ($g=8$)**：同一份 KV 被 $g=8$ 个 Query 头复用，算术强度升至 $\mathbf{8\;\text{FLOPs/Byte}}$。
- **MLA（吸收模式）**：从 HBM 读取**同一份共享的** $\mathbf{c}_s^{KV}$（512 维，全部 $n_h=128$ 个头复用！），对每个历史 token 仅读取 $(512 + 64) \times 2 = 1152\;\text{Bytes}$，却要执行 $128 \times 2 \times (512 + 512 + 64) \approx 278,528\;\text{FLOPs}$！其 Decode 注意力算术强度高达：

$$
\mathrm{AI}_{\mathrm{MLA,Decode}} = \frac{2 n_h (2 d_c + d_R)}{2 (d_c + d_R)\;\text{Bytes}} = \frac{128 \times 1088}{1152} \approx \mathbf{120.9\;\text{FLOPs/Byte}} \quad (\text{单并发 } B=1 \text{ 即可接近硬件计算脊点！})
$$

这正是为什么 MLA 不仅大幅削减了 KV Cache 显存容量，还把原本严重 Memory-Bound 的长文本 Decode 拉回接近 Compute-Bound 区间。

---

## 三、线性注意力、Mamba-2、Gated DeltaNet 与稀疏自适应（DSA）

### 1. 线性注意力的对偶性与分块并行（Chunkwise Duality）

回顾标准无 Softmax 注意力 $\mathrm{Attn}(Q,K,V) = (QK^\top)V$ 的结合律重排：
- **训练时并行全局视角**：对序列长度 $n$ 的因果下三角矩阵 $\left[(QK^\top) \odot M_{\mathrm{causal}}\right] V$ 复杂度为 $O(n^2 d)$。
- **推理时循环 RNN 视角**：维护大小恒为 $d_k \times d_v$ 的关联记忆矩阵 $S_t$：

$$
S_t = S_{t-1} + k_t v_t^\top, \qquad y_t = q_t^\top S_t
$$

- **工程桥梁 — 分块对偶（Chunkwise Parallel Form）**：将长序列 $n$ 切分为长度为 $C$（如 $C=64$ 或 $128$）的块（Chunks）。块内部采用 $O(C^2 d)$ 的矩阵乘法充分利用 Tensor Core；块与块之间仅传递尺寸为 $d_k \times d_v$ 的边界状态 $S_{[m]}$，总复杂度降为 $O(n C d + n d^2)$，既吃满了 GPU 算力又保持了线性序列扩展。

### 2. 状态转移算子的三代演进：从“盲目累加”到“定向擦除”

固定尺寸矩阵状态 $S_t \in \mathbb{R}^{d_k \times d_v}$ 最大的弱点是**有限容量的键冲突与记忆覆盖**。Lecture 4 梳理了解决这一弱点的三条代数演进路线：

| 模型家族 | 隐状态更新方程 $S_t$ | 遗忘 / 擦除机制 | 物理与优化含义 |
| :--- | :--- | :--- | :--- |
| **Linear Attention** | $S_t = S_{t-1} + k_t v_t^\top$ | 无遗忘（恒等算子 $I$） | 无界累加，长序列后历史键严重混叠噪声 |
| **RetNet / Lightning** | $S_t = \gamma S_{t-1} + k_t v_t^\top$ | 数据无关标量衰减 $\gamma \in (0,1)$ | 指数滑动平均，无法针对关键信息“长记性” |
| **Mamba-2 (SSD)** | $S_t = \gamma_t S_{t-1} + k_t v_t^\top,\; \gamma_t=f(x_t)$ | 输入依赖的标量门控 $\gamma_t$ | 可按当前上下文强度整体保留或重置记忆 |
| **Gated DeltaNet (GDN)** | $S_t = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$ | **标量衰减 $\gamma_t$ + 沿 $k_t$ 方向的投影擦除** | 对关联记忆损失 $\frac{1}{2}\|S^\top k_t - v_t\|^2$ 执行带衰减的一步在线 SGD！ |

验证 GDN 更新规则的在线梯度下降本质：记记忆重建误差为 $\ell_t(S) = \frac{1}{2}\|S^\top k_t - v_t\|_2^2$，其对矩阵 $S$ 的梯度为 $\nabla_S \ell_t(S) = k_t (k_t^\top S - v_t^\top)$。在施加先验权重衰减 $\gamma_t$ 后执行步长为 $\beta_t$ 的一步梯度下降：

$$
S_t = \gamma_t S_{t-1} - \beta_t \nabla_S \ell_t(\gamma_t S_{t-1}) = \gamma_t S_{t-1} - \gamma_t \beta_t k_t k_t^\top S_{t-1} + \beta_t k_t v_t^\top = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top
$$

这精确解释了 Slide 09 中提出的直觉：当某个键 $k_t$ 再次出现并携带有新值 $v_t$ 时，算子 $(I - \beta_t k_t k_t^\top)$ **只擦除记忆矩阵在 $k_t$ 方向上的旧关联，而完整保留与其正交的其他键值信息**。

### 3. 为什么工业界选择“3:1 或 7:1 混合架构”而非纯线性模型？

从 Slide 11 的 RULER 召回消融实验可以看到：纯线性/SSM 模型即使升级到 Gated DeltaNet，在需要**大海捞针式精确键值检索（Exact Recall / Copying）**时仍受限于固定状态维度 $d_k \times d_v$ 的信息论上限（无法无损压缩任意长度的随机键值对）。因此：
- **Hybrid（如 Qwen3-Next 3:1 GDN:Attn、Nemotron 3 ~3:1 Mamba-2:Attn、Minimax M1 7:1 Lightning:Attn）**：用 75%–87.5% 的线性层把总 KV Cache 显存和长解码延迟直接砍掉 4×–8×，同时保留 12.5%–25% 的全注意力层充当“无损全局随机访问内存”，在 RULER 1M 上下文精确召回任务中不降反升。
- **DSA（DeepSeek Sparse Attention，V3.2 / GLM-5）**：另一种思路是不改变全注意力层比例，而是在每层引入极轻量的 FP8 ReLU 闪电索引器（Lightning Indexer），为每个 Query 动态筛选 Top-$k$（如 $k=2048$）个历史压缩状态 $\mathbf{c}_s^{KV}$ 计算精确注意力，既保留了全注意力检索上限，又将 128K 解码成本压低近 9 倍（且支持对已有稠密基座事后 Post-hoc 稀疏适配）。

---

## 四、细粒度 MoE 组合数学、无辅助损失均衡与系统数据通路

### 1. 为什么“细粒度切分 + 共享专家”能显著超越粗粒度 MoE？

假设总参数量和单 Token 激活参数量完全固定（比如均等价于 2 个标准稠密 FFN 的参数规模）：
- **粗粒度基准（GShard 风格）**：将模型设为 $N=16$ 个大专家，每次选 $K=2$ 个。此时单个 Token 可选择的专家组合数为：

$$
\binom{16}{2} = \frac{16 \times 15}{2} = \mathbf{120} \text{ 种组合}
$$

- **细粒度切分（DeepSeekMoE 风格，切分因子 $m=4$）**：把每个大专家的中间维度缩窄为 $1/4$，专家总数增至 $N'=64$，每次激活 $K'=8$ 个（总 FLOPs 与激活参数完全不变！）。此时单个 Token 的专家组合灵活性暴增至：

$$
\binom{64}{8} = \mathbf{4,426,165,368} \text{ 种组合} \quad (\text{提升超过 } 3.68 \times 10^7 \text{ 倍！})
$$

同时，由于所有 Token 都需要语法连接、基础实体事实等通用变换，若无共享专家，多个路由专家会被迫各自重复学习这些通用子空间（造成参数冗余）；**共享专家隔离（Shared Expert Isolation）**将 $N_s$ 个常驻专家剥离出路由竞争，使剩余 $N_r$ 个路由专家得以最大化专精化。（注：Slide 34 的 OLMoE 实验提示，共享专家的收益在较小规模上不如细粒度切分显著，但后者在 DeepSeek、Qwen、OLMoE 上均呈现高度一致的收益。）

---

### 2. 负载均衡机制：辅助损失梯度干扰 vs 无辅助损失动态偏置

#### （1）Switch Transformer 辅助均衡损失的梯度机理

回顾 Slide 40 的辅助损失定义（对于总专家数 $N$、批次大小 $T$）：

$$
\mathcal{L}_{\mathrm{Aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i P_i, \qquad f_i = \frac{1}{T} \sum_{x \in \mathcal{B}} \mathbb{1}\{\arg\max p(x) = i\}, \qquad P_i = \frac{1}{T} \sum_{x \in \mathcal{B}} p_i(x)
$$

因离散计数 $f_i$ 不可微（梯度被截断），对单个 token $x$ 的路由概率 $p_i(x)$ 求偏导得：

$$
\frac{\partial \mathcal{L}_{\mathrm{Aux}}}{\partial p_i(x)} = \frac{\alpha N}{T} f_i
$$

该梯度与专家 $i$ 当前的真实接收比例 $f_i$ 成正比：专家越热门，$p_i(x)$ 受到的压制梯度就越大。**核心缺陷（Gradient Interference）**：为了满足负载均衡，辅助损失会强行修改路由器的梯度方向，甚至与语言模型主损失 $\mathcal{L}_{\mathrm{LM}}$ 的语义路由梯度相互对抗；$\alpha$ 过小会导致路由坍缩（Slide 43 中几乎 100% token 涌向 1–2 个专家），$\alpha$ 过大则会显著拉高困惑度。

#### （2）DeepSeek-V3 的无辅助损失均衡（Auxiliary-Loss-Free Balancing）

DeepSeek-V3 将“负载控制”从梯度空间彻底剥离出来，改为在**选路决策边界**上施加一个无梯度的动态偏置向量 $\mathbf{b} \in \mathbb{R}^{N_r}$：

$$
g'_{i,t} = \begin{cases} s_{i,t}, & \text{if } s_{i,t} + b_i \in \mathrm{Topk}\big(\{s_{j,t} + b_j\}_{j=1}^{N_r},\; K_r\big) \\ 0, & \text{otherwise} \end{cases}, \qquad g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}
$$

- **前向权重纯净性**：偏置 $b_i$ **只参与 Top-$K_r$ 集合筛选，不进入加权门控值 $s_{i,t}$**，主任务反向传播完全没有均衡惩罚项的干扰梯度；
- **在线控制律**：在每步梯度更新结束后，统计当前全局批次中各个专家的实际负载 $c_i$ 与平均目标负载 $\bar{c} = \frac{K_r T}{N_r}$，按符号更新偏置：

$$
b_i \leftarrow b_i + \gamma_{\mathrm{bias}} \cdot \mathrm{sign}(\bar{c} - c_i)
$$

  （过载则降低 $b_i$，欠载则抬高 $b_i$；实际只需保留一个极弱的 $\alpha=10^{-4}$ 序列级损失 $\mathcal{L}_{\mathrm{SeqBal}}$ 防止单条文本内部坍缩。）

---

### 3. 路由器数值稳定性与 MoE 系统执行数据通路

#### （1）为什么 Router 必须强制 `float32` + `Z-loss`？

如 Slide 48 所示，当路由器 logits 漂移至较大数值（如 `128` vs `128.5`）时，`bfloat16`（1 符号位 + 8 指数位 + **7 尾数位**）在 $[128, 256)$ 区间的最小表示步长（ULP）为 $128 \times 2^{-7} = \mathbf{1.0}$！此时 `128.5` 会直接舍入成 `128.0`，经过 $\exp(\cdot)$ 放大后使 Softmax 输出产生高达 **36%** 的跳变与梯度震荡。因此工程标配是：
1. **局部高精度**：Router 的线性投影与 Softmax/Sigmoid 门控严格在 **`float32`** 下计算；
2. **Z-Loss 正则**：加入 $L_z(x) = \frac{1}{B}\sum_{i=1}^B \big(\log\sum_{j=1}^N e^{x_j^{(i)}}\big)^2$（权重 $\sim 10^{-3}$）把 logits 锚定在零均值附近的小动态范围内，消除训练期 Loss Spikes（Slide 49）。

#### （2）传统容量丢弃（Token Dropping）vs MegaBlocks 无丢弃数据通路

在分布式专家并行（EP）集群中，一个 MoE 层的完整系统数据流如下：

```text
Device d (持有本地 Batch 分片 T_d, 激活值 X ∈ R^{T_d × d})
  │
  ├─► 1. [FP32 Router + Top-M Device Limit] 计算选路表 (token_id -> expert_id)
  │
  ├─► 2. [Local Permutation / Sort] 按目标专家 ID 重排本地 Token 向量（连续化访存）
  │      (若是 LatentMoE：先经过共享 down-proj 将维度 d 压至 d_latent 减少通信)
  │
  ├─► 3. [All-to-All Dispatch] 跨卡通信，将每个 Token 路由至承载对应专家的物理 GPU
  │
  ├─► 4. [Expert Computation — 两条系统路线分叉]
  │      ├── 传统路线 (Batched MatMul): 设 capacity_factor，超额 Token 直接丢弃 (Dropping)，
  │      │    不足槽位填 0 Padding；并发批内其他用户的请求会挤占你的槽位导致推理非确定性！
  │      └── 现代路线 (MegaBlocks / Grouped GEMM): 不设容量上限，将各专家变长输入打包为
  │           固定 Tile (如 128×128) 的块稀疏矩阵乘 (Block-Sparse MatMul)，实现零丢弃 (Dropless)！
  │
  ├─► 5. [All-to-All Combine] 将专家输出回传至原设备，按门控权重 g_{i,t} 加权聚合 + 共享专家残差
  │      (DeepSeek-V3/V2 通过 Top-M 设备路由把单 Token 跨节点扇出上限定死为 M ≤ 4)
```

此外，**MTP（Multi-Token Prediction）** 在训练阶段通过轻量级因果预测模块对每步提供额外监督密度（仅增加少量共享 Head 计算量），在推理阶段更可直接复用为 **Self-Speculative Decoding** 的零额外加载草稿头——单步并行验证多个未来 token，把 Memory-Bound 的 MoE 专家权重读取摊销到多步生成上，大幅提升实际服务吞吐。

<div class="callout" markdown="1">

**现代工业级 MoE 架构的“黄金四件套”**：复盘从 Switch Transformer 到 DeepSeek-V3 的演进，稳定且高效的稀疏大模型已收敛为四项正交最佳实践——（1）**细粒度专家 + 共享专家**最大化组合表达力并剔除冗余；（2）**FP32 Router + Z-loss** 彻底封堵 `bfloat16` 指数舍入崩溃；（3）**动态偏置无辅助损失均衡（辅以极弱序列级兜底）+ Top-M 设备限流**在零梯度干扰下压平多机通信热斑；（4）**MegaBlocks 块稀疏 GEMM** 消除 Token Dropping 及其引发的跨请求随机性。

</div>

---

## 五、深度推导与工程自测练习

{% details 练习 1：MLA 与 GQA 的 KV Cache 容量及 Decode 算术强度定量对比 %}

**题目**：某模型共有 $L=60$ 层，$n_h=64$ 个注意力头，每头维度 $d_h=128$，总隐藏维度 $d=8192$，使用 BF16（2 Bytes/标量）存储 KV Cache。
1. 分别计算标准 **MHA**、**GQA（$g=8$）**，以及 **MLA（$d_c=512, d_R=64$）** 在上下文长度 $T=100,000$、并发数 $B=1$ 时的全网 KV Cache 显存占用（单位 GB，按 $1\;\text{GB}=10^9\;\text{B}$ 计）。
2. 在矩阵吸收模式下，计算单并发（$B=1$）Decode 一步时，GQA（$g=8$）与 MLA 在**读取 KV Cache 并完成 $\mathbf{q}\mathbf{k}^\top$ 与 $\mathbf{p}\mathbf{v}$ 阶段**的算术强度（FLOPs/Byte）。假设 GPU 算力为 989 TFLOPs/s（H100 FP16），HBM 带宽为 3.35 TB/s（脊点算术强度 $\approx 295\;\text{FLOPs/Byte}$），判断两者处于计算受限还是访存受限。

**解答**：
1. **KV Cache 显存计算**（每标量 2 Bytes）：
   - **MHA**：每层每 token 需存 $2 n_h d_h = 2 \times 64 \times 128 = 16,384$ 标量。全网显存：
     $$16,384 \times 2\;\text{B} \times 60 \times 100,000 \approx 1.966 \times 10^{11}\;\text{B} = \mathbf{196.6\;\text{GB}}$$
   - **GQA（$g=8$）**：共有 $n_{kv} = 64/8 = 8$ 组 KV 头，每层每 token 存 $2 \times 8 \times 128 = 2,048$ 标量。全网显存：
     $$2,048 \times 2\;\text{B} \times 60 \times 100,000 \approx 2.458 \times 10^{10}\;\text{B} = \mathbf{24.58\;\text{GB}}$$
   - **MLA（$d_c=512, d_R=64$）**：每层每 token 仅存 $\mathbf{c}_t^{KV}$ 与共享 $\mathbf{k}_t^R$，共 $512 + 64 = 576$ 标量。全网显存：
     $$576 \times 2\;\text{B} \times 60 \times 100,000 \approx 6.912 \times 10^{9}\;\text{B} = \mathbf{6.91\;\text{GB}}$$
     （仅为 MHA 的 $3.5\%$，GQA-8 的 $28.1\%$。）

2. **Decode 注意力算术强度计算（单历史 token 的访存与计算比）**：
   - **GQA（$g=8$）**：每读取 1 个历史 token 的单个 KV 头（$2 d_h \times 2\;\text{B} = 4 d_h$ Bytes），会被同组 $g=8$ 个 Query 头各执行一次 $d_h$ 维点积（$2 d_h$ FLOPs）和一次 $d_h$ 维加权求和（$2 d_h$ FLOPs），共 $8 \times 4 d_h = 32 d_h$ FLOPs：
     $$\mathrm{AI}_{\mathrm{GQA-8}} = \frac{32 d_h}{4 d_h} = \mathbf{8.0\;\text{FLOPs/Byte}}$$
   - **MLA（吸收模式）**：每读取 1 个历史 token 的潜在缓存（$(d_c + d_R) \times 2\;\text{B} = 1152\;\text{Bytes}$），会被全部 $n_h = 64$ 个 Query 头共享使用！每个头计算 $(d_c + d_R)$ 维点积（$2(512+64)$ FLOPs）与 $d_c$ 维潜在 Value 加权求和（$2 \times 512$ FLOPs），总计 $64 \times 2 \times (512 + 64 + 512) = 139,264\;\text{FLOPs}$：
     $$\mathrm{AI}_{\mathrm{MLA}} = \frac{139,264}{1,152} \approx \mathbf{120.9\;\text{FLOPs/Byte}}$$
   - **瓶颈判断**：在 H100 上（脊点 $295\;\text{FLOPs/Byte}$），$B=1$ 时两者虽仍低于脊点而处于 Memory-Bound，但 MLA 的算术强度已是 GQA-8 的 **$15.1\times$**；只要推理服务批大小扩增至 $B \ge 3$（算术强度 $\approx 363 > 295$），MLA 的注意力部分即跃迁至 Compute-Bound，而 GQA-8 需批大小 $B \ge 37$ 才能吃满 Tensor Core！

{% enddetails %}

{% details 练习 2：为什么 Gated DeltaNet 的遗忘因子不会破坏并行训练，且为什么仍需混合全注意力？ %}

**题目**：
1. 写出 Gated DeltaNet 状态更新公式 $S_t = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$ 在 $t=1, 2$ 两步展开后的形式，说明为何它依然是关于历史矩阵 $S_0$ 的**线性算子**（从而保留矩阵/分块并行对偶性）。
2. 从信息存储自由度的角度，估算若隐藏维度 $d_k = d_v = 128$、共有 4 个头，单层 Gated DeltaNet 的隐状态总容量与长度为 $T=100,000$ 的随机键值对检索需求之间的矛盾。

**解答**：
1. **线性算子验证**：令状态转移矩阵为 $A_t = \gamma_t (I - \beta_t k_t k_t^\top) \in \mathbb{R}^{d_k \times d_k}$，输入外积项为 $B_t = \beta_t k_t v_t^\top \in \mathbb{R}^{d_k \times d_v}$。展开 $t=1, 2$：
   $$S_1 = A_1 S_0 + B_1$$
   $$S_2 = A_2 S_1 + B_2 = (A_2 A_1) S_0 + A_2 B_1 + B_2$$
   可见尽管转移矩阵 $A_t$ 包含局部非线性投影（由输入 $x_t$ 实时生成），但**$A_t$ 与 $B_t$ 本身均不依赖历史状态 $S_{t-1}$**！因此整条序列关于 $S_t$ 仍是标准的**线性时变（LTV）递推**，可以在各步先完全并行算出所有 $A_t, B_t$，再利用分块关联扫描（Parallel Scan / Chunkwise WY 表示）在 GPU 上高效并行训练。

2. **状态容量 vs 精确检索需求**：
   - 每层 4 个头、每头状态大小为 $128 \times 128$，单层隐状态总标量数为 $4 \times 128 \times 128 = 65,536$ 个浮点数（固定 $O(1)$，在 BF16 下仅占 $128\;\text{KB}$）。
   - 如果输入流是一篇包含 $T=100,000$ 个 token 的多文档上下文，其中包含上千个互不相关的精确键值（例如 `UUID_i -> Passcode_i`），要在维度仅 $d_k=128$ 的向量空间内互不干扰地正交编码超过 $128$ 组随机键是不可能的——后续注入的新键必然与旧键发生余弦投影重叠，即便有 $(I - \beta_t k_t k_t^\top)$ 的正交擦除能力，也会因向量空间维度不足而导致旧键被覆盖或产生串扰。
   - **架构启示**：这正是 Qwen3-Next（3:1 GDN:Attn）与 Nemotron 3（3:1 Mamba-2:Attn）保留 25% 全注意力层的根本物理原因——用线性层承接绝大部分局部语法、归纳与语义聚合，用少量全注意力层提供精确、无损的 $O(T)$ 随机访问索引。

{% enddetails %}

{% details 练习 3：无辅助损失均衡中的“偏置边界”与传统辅助损失的本质区别 %}

**题目**：
在 DeepSeek-V3 中，路由器对第 $i$ 个专家打分为 $s_{i,t} = \mathrm{Sigmoid}(\mathbf{u}_t^\top \mathbf{e}_i)$，选路时使用 $s_{i,t} + b_i$ 取 Top-$K_r$，但最终聚合输出使用的是不加 $b_i$ 的归一化权重 $g_{i,t} = \frac{s_{i,t}}{\sum_{j \in \mathcal{S}_t} s_{j,t}}$。
1. 请问在反向传播时，参数 $\mathbf{e}_i$ 接收到的来自语言模型损失 $\mathcal{L}_{\mathrm{LM}}$ 的梯度 $\frac{\partial \mathcal{L}_{\mathrm{LM}}}{\partial \mathbf{e}_i}$ 中，是否包含直接将 $\mathbf{e}_i$ 推向“接收更多或更少随机 token”的负载均衡惩罚项？
2. 假设某专家 $A$ 原本因为擅长处理代码符号而在连续 5 个训练步中严重过载（接收比例为均值的 2 倍），而专家 $B$ 长期欠载。请追踪偏置项 $b_A$ 与 $b_B$ 的演化趋势，并解释为何若完全去掉那项极小的序列级损失 $\mathcal{L}_{\mathrm{SeqBal}}$，在长文档推理或单序列训练时仍可能出现硬件局部拥塞？

**解答**：
1. **梯度分析**：不包含任何负载均衡惩罚项！因为 $b_i$ 是无梯度的标量超参调节量，只用来决定离散指示集合 $\mathcal{S}_t = \mathrm{Topk}(\{s_{j,t} + b_j\}, K_r)$；一旦集合 $\mathcal{S}_t$ 选定，前向传播的权重仅为 $g_{i,t} = \frac{s_{i,t}}{\sum_{j \in \mathcal{S}_t} s_{j,t}}$，因此：
   $$\frac{\partial \mathcal{L}_{\mathrm{total}}}{\partial \mathbf{e}_i} = \frac{\partial \mathcal{L}_{\mathrm{LM}}}{\partial g_{i,t}} \frac{\partial g_{i,t}}{\partial s_{i,t}} \frac{\partial s_{i,t}}{\partial \mathbf{e}_i}$$
   路由器 $\mathbf{e}_i$ **百分之百只受主语言建模损失驱动**去最大化预测精度，彻底消除了传统 Switch 辅助损失 $\alpha N \sum f_i P_i$ 对语义特化的梯度拉扯。

2. **偏置演化与序列级拥塞分析**：
   - 在线更新律为 $b_i \leftarrow b_i + \gamma_{\mathrm{bias}} \cdot \mathrm{sign}(\bar{c} - c_i)$：过载专家 $A$ 因 $c_A > \bar{c}$ 导致 $b_A$ 连续下降（例如变为负数），提高了其他 token 进入 $A$ 的门槛，只有真正与 $A$ 亲和度极高（$s_{A,t}$ 显著大于其他专家）的代码 token 才能跨越负偏置继续留在 $A$ 中；同时欠载专家 $B$ 的 $b_B$ 持续上升，把边缘/模棱两可的 token 顺滑吸入 $B$ 中参与训练。
   - **为什么仍需极微弱的 $\mathcal{L}_{\mathrm{SeqBal}}$**：$b_i$ 是跨整个全局大 Batch（通常包含数百万 token、覆盖各类语料）统计平均后更新的。假如训练批次中恰好有一条长达 128K 的纯代码长序列（全部由同一批 token 构成且只发往少数几张专家卡），虽然跨全网多种语料的大 Batch 平均值依然均衡，但**在这单条长序列内部（或推理阶段单用户请求中）**会出现大量 token 扎堆涌向少数几个“代码专家”所在设备，造成瞬间内存溢出或计算长尾延迟。加入权重极小（$\alpha = 10^{-4}$）的序列级辅助损失，正是为了对单条序列内部的极端局部扎堆施加温和兜底约束。

{% enddetails %}
