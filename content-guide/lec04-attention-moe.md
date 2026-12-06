本讲（Stanford CS336 Lecture 4，Tatsunori Hashimoto 主讲）直面现代大语言模型迈向超长上下文（$128\text{K}\text{–}10\text{M}$ tokens）与超大规模参数（$600\text{B}\text{–}1\text{T}+$）时遭遇的两堵物理墙：**注意力墙**（预填充 $O(n^2 d)$ 算力爆炸与解码期线性增长的 KV Cache 显存/带宽瓶颈）与 **稠密参数墙**（模型总知识容量与单 Token 激活 FLOPs 的刚性绑定）。本精学指南完整涵盖原课程全部 60 页幻灯片（`lecture_04.pdf`）的模型公式、消融曲线、基准数据与系统设计，并逐一补全底层线性代数推导与硬件账本。

在课程体系中，本讲承接 [Lecture 2 资源核算](../lec02-pytorch-accounting/) 与 [Lecture 3 现代稠密 Transformer 架构](../lec03-architectures/)，并与后续的 [Lecture 5 GPU/TPU 微架构](../lec05-gpus-tpus/)、[Lecture 7–8 多维分布式并行](../lec07-parallelism-collectives/)、[Lecture 10 LLM 推理系统](../lec10-inference/) 及 [Assignment 2 FlashAttention-2 实现](../asst2-systems/) 构成闭环。

<div class="intuition-box">
<div class="box-label">全讲主线：两次系统级解耦（Two Decouplings）</div>

Lecture 4 的全部架构演进均可归结为两次根本性的解耦操作：

1. **上半场 — 状态与序列长度解耦**：通过线性注意力 / 状态空间模型（RetNet、Mamba-2、Gated DeltaNet）的固定尺寸矩阵隐状态、细粒度稀疏检索（DSA），或低秩潜在缓存（MLA），打破标准注意力 $O(n^2)$ 算力与 $O(T)$ KV Cache 带宽约束；
2. **下半场 — 知识容量与计算量解耦**：通过稀疏混合专家（MoE）将单层前馈网络拆分为大量细粒度专家，配合动态路由、无辅助损失均衡与块稀疏 GEMM，在不增加单 Token 激活 FLOPs 的前提下将总参数量扩展一个数量级。

两条路线最终在 **DeepSeek-V3**（MLA + 细粒度无辅助损失 MoE + MTP）以及 **Qwen3-Next / Nemotron 3 / MiniMax M1**（线性状态与全注意力混合 + MoE）中完成系统合流。

</div>

| 演进维度 | 标准稠密 Transformer（L03） | 注意力替代方案（本讲第 1–3 节 & 7.2 节） | 稀疏混合专家 MoE（本讲第 4–7 节） |
| :--- | :--- | :--- | :--- |
| **Prefill 算力复杂度** | $O(n^2 d)$（长序列被注意力支配） | 线性/SSM $O(n d^2)$；DSA $O(n k d)$ | FFN 仅计算激活专家，$O(n d_{\mathrm{active}})$ |
| **Decode 访存瓶颈** | 每层读取 $2 n_h d_h T$ 的 KV Cache | **MLA** 压缩 93%+；**Mamba-2 / GDN** 降至 $O(1)$ 状态 | 权重由稠密读取转为跨设备离散专家读取 |
| **总参数 vs 单步算力** | 强耦合（$C \approx 6ND$） | 保持不变 | **彻底解耦**（$N_{\mathrm{total}} \gg N_{\mathrm{active}}$） |
| **核心工程代价** | 长文本 OOM 与极低算术强度 | 固定状态的精确键值召回容量上限 | All-to-All 通信、负载倾斜与路由数值失稳 |

---

## 1. 长上下文注意力危机与基础工具箱（Slides 01–03）

### 1.1 上下文窗口的指数级膨胀与算力瓶颈转移

从 2018 年至 2025 年，前沿大语言模型的上下文窗口跨越了四个数量级（数据来源 Meibel AI）：

| 年份区间 | 代表模型与上下文长度（Tokens） | 主要瓶颈形态 |
| :--- | :--- | :--- |
| **2018–2020** | GPT-1（`512`）、GPT-2（`1K`）、GPT-3（`2K`） | 矩阵投影 $O(n d^2)$ 占主导 |
| **2022–2023** | GPT-3.5（`16K`）、GPT-4（`32K`）、Claude 1.2（`100K`）、Claude 2.1（`200K`） | 注意力 $O(n^2 d)$ 开始反超 FFN |
| **2024–2025** | Gemini 1.5 Flash（`1M`）、Gemini 1.5 Pro（`2M`）、Llama 4 Scout（`10M+`） | 注意力算力与 KV Cache 显存成为绝对物理瓶颈 |

![Slide 02：2018–2025 LLM 上下文长度演进与 Attention vs FFN 耗时曲线](/assets/slides/lec04/slide-02.jpg)

<div class="formula-card">
<div class="box-label">定量推导：注意力算力何时反超 FFN？</div>

考虑单层标准 Transformer（隐藏维 $d$，SwiGLU 中间维 $d_{\mathrm{ff}} = \frac{8}{3}d$，序列长 $n$）：

- **前馈网络 FFN 前向 FLOPs**（3 个 $d \times \frac{8}{3}d$ 矩阵乘）：
  $$F_{\mathrm{FFN}} = 3 \times 2 n d \left(\frac{8}{3} d\right) = 16 n d^2 \propto O(n)$$
- **注意力核心运算前向 FLOPs**（$QK^\top$ 与 $PV$ 各占 $2 n^2 d$，含因果掩码时有效乘加减半）：
  $$F_{\mathrm{Attn,core}} = 4 n^2 d \quad (\text{因果掩码优化后为 } 2 n^2 d) \propto O(n^2)$$

令 $F_{\mathrm{Attn,core}} = F_{\mathrm{FFN}}$，解出交叉序列长度：

$$n^* = 4 d \quad (\text{或因果优化下 } 8 d)$$

当 $d = 4096$ 且 $n \approx 15,000$ 时，注意力层耗时即占据前向总延迟的 **70% 以上**（见 Slide 02 右图），此后随上下文长度呈抛物线恶化。

</div>

### 1.2 控制开销的基础工具箱（Slide 03）

在引入彻底改变算法复杂度的替代架构之前，工程上首先依赖两类常规优化手段：

1. **局部 + 全局混合稀疏模式（Local + Global Attention）**：
   - **静态模式（Sparse Transformer, Child et al.）**：对比标准稠密下三角因果掩码，引入 **跨步稀疏（Strided）** 与 **固定块稀疏（Fixed）** 模式，令每个 token 仅关注邻近局部窗口与周期性全局锚点；
   - **现代交错层架构（如 Gemma 2/3）**：堆叠多层 **局部滑动窗口注意力（Local Sliding Window）** 与少量 **全局注意力（Global Attention）** 层（最后一层恒为全局层），同时配合 **GQA**（例如每 8 个 Query 头共享 1 组 Key/Value）与 **p-RoPE**（部分维度旋转位置编码）压缩长程 KV Cache。
2. **IO 感知系统工程（Systems Engineering）**：
   - 在 A100 80GB SXM4 实测前向 + 反向吞吐（序列长 $512 \to 16\text{K}$）：原生 PyTorch 仅 **36–46 TFLOPs/s** 且在 16K 直接 OOM；通过 SRAM 分块与在线 Softmax 融合消除 $n \times n$ 中间矩阵 HBM 读写后，**FlashAttention** 升至 **91–110 TFLOPs/s**，经线程块调度与非矩阵算子缩减优化的 **FlashAttention-2** 在 16K 仍达 **176 TFLOPs/s**（具体核函数推导见 [Assignment 2](../asst2-systems/)）。

![Slide 03：稀疏模式、交错局部/全局架构与 FlashAttention-2 吞吐实测](/assets/slides/lec04/slide-03.jpg)

基础工具箱只能改善常数因子或局部窗口，若要从渐近复杂度上根治百万级上下文的算力与显存墙，必须转向 **线性/状态空间模型** 或 **动态稀疏索引**。

---

## 2. 线性注意力、Mamba-2、Gated DeltaNet 与混合架构（Slides 04–11）

### 2.1 矩阵乘法结合律与循环二象性（Slides 04–05）

给定查询 $Q \in \mathbb{R}^{n \times d_k}$、键 $K \in \mathbb{R}^{n \times d_k}$、值 $V \in \mathbb{R}^{n \times d_v}$，标准注意力写为：

$$\mathrm{Attn}(Q, K, V) = \rho(Q K^\top) V$$

由于 Softmax 函数 $\rho(\cdot)$ 是非线性逐行归一化算子，计算必须严格先物化 $Q K^\top \in \mathbb{R}^{n \times n}$，导致二次复杂度。一旦将 $\rho$ 替换为恒等映射，或可分离核函数 $\phi(Q)\phi(K)^\top$（Shen et al. 2018; Katharopoulos et al. 2020; 与 Fast Weight Programmers 深刻等价），即可应用 **矩阵乘法结合律** 改变求值顺序：

<div class="formula-card">
<div class="box-label">线性注意力结合律重排与精确 FLOPs 账本</div>

$$(Q K^\top) V = Q (K^\top V)$$

| 计算顺序 | 中间张量形状 | 精确乘加次数（FLOPs） | 讲义乘法阶记法 | 复杂度主导项 |
| :--- | :---: | :---: | :---: | :---: |
| **标准顺序 $(QK^\top)V$** | $Q K^\top \in \mathbb{R}^{n \times n}$ | $2 n^2 d_k + 2 n^2 d_v$ | $n^2 d_k + n^2 d_v$ | $O(n^2 d)$ |
| **重排顺序 $Q(K^\top V)$** | $K^\top V \in \mathbb{R}^{d_k \times d_v}$ | $2 n d_k d_v + 2 n d_k d_v = 4 n d_k d_v$ | $2 n d_v d_k$ | $O(n d^2)$ |

当 $d_k = d_v = d_h$ 时，两者算力比值为 $\frac{4 n^2 d_h}{4 n d_h^2} = \frac{n}{d_h}$。在典型头维度 $d_h = 128$ 下，只要序列长度 $n > 128$，线性重排即获得显著算力优势，且彻底消除 $O(n^2)$ 激活显存。

</div>

在自回归因果掩码下，第 $t$ 个位置的输出仅聚合前 $t$ 步的键值对。将求与顺序展开，即直接得到线性注意力的 **循环神经网络（RNN）等价形式**（Slide 05）：

$$y_t^\top = \sum_{s=1}^{t} (q_t^\top k_s) v_s^\top = q_t^\top \underbrace{\left(\sum_{s=1}^{t} k_s v_s^\top\right)}_{S_t \in \mathbb{R}^{d_k \times d_v}} \implies \begin{cases} S_t = S_{t-1} + k_t v_t^\top \\ y_t = q_t^\top S_t \end{cases}$$

（注：此处 $y_t$ 按讲义记法视为行向量，或等价写成列向量 $y_t = S_t^\top q_t$；隐状态 $S_t \in \mathbb{R}^{d_k \times d_v}$ 是尺寸与序列长度 $t$ 无关的固定关联记忆矩阵。）

- **训练-推理二象性（Duality）**：
  1. **训练期并行**：利用下三角矩阵乘法或 **分块并行形式（Chunkwise Parallel Form）**——将长度为 $n$ 的序列切分为长度为 $C$（如 $C=64$ 或 $128$）的块，块内执行 $O(C^2 d)$ 的稠密矩阵乘以吃满 GPU Tensor Core，块间仅传递边界状态 $S_{[m]} \in \mathbb{R}^{d_k \times d_v}$，总复杂度 $O(n C d + n d^2)$；
  2. **推理期串行 $O(1)$**：自回归解码时每步仅需更新并读取恒定大小的矩阵 $S_t$，彻底消除随上下文线性增长的 KV Cache；
  3. **固定指数遗忘（RetNet）**：若对历史状态施加数据无关的标量衰减 $\gamma \in (0, 1)$，即 $S_t = \gamma S_{t-1} + k_t v_t^\top$，便得到 RetNet 核心方程。

### 2.2 状态转移算子的三代演进：从盲目累加到定向擦除（Slides 07, 09, 11）

纯线性注意力 $S_t = S_{t-1} + k_t v_t^\top$ 的核心缺陷在于 **无遗忘机制**：固定维度 $d_k \times d_v$ 的矩阵不断叠加新外积，历史键值对迅速饱和并发生严重串扰。Slide 07、09 与 11 系统梳理了状态更新算子的三代演进：

| 模型家族 | 隐状态更新方程 | 遗忘 / 擦除机制 | 并行训练条件 |
| :--- | :--- | :--- | :--- |
| **向量状态 RNN（HGRN / Hawk）** | $h_t = \alpha_t \odot h_{t-1} + (1-\alpha_t)\odot v_t$ | 逐元素门控衰减（仅 $O(d)$ 状态） | 标量/向量关联扫描 |
| **Linear Attention** | $S_t = S_{t-1} + k_t v_t^\top$ | 无遗忘（恒等算子 $I$） | 严格矩阵结合律 |
| **RetNet / Lightning** | $S_t = \gamma S_{t-1} + k_t v_t^\top$ | 数据无关标量衰减 $\gamma$ | 固定衰减掩码 + 分块并行 |
| **GLA / RWKV-6 / HGRN-2** | $S_t = S_{t-1} \odot (\mathbf{1}\alpha_t^\top) + v_t k_t^\top$ | 输入依赖通道级门控衰减 | 分块对偶 |
| **Mamba-2（SSD）** | $S_t = \gamma_t S_{t-1} + k_t v_t^\top,\; y_t = q_t^\top S_t + v_t^\top D$ | 输入依赖标量门控 $\gamma_t = f(x_t)$ | **半可分矩阵对偶（SSD）** |
| **DeltaNet** | $S_t = (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$ | 沿 $k_t$ 方向的 Delta 定向擦除 | Chunkwise WY 表示 |
| **Gated DeltaNet（GDN）** | $S_t = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$ | **全局衰减 $\gamma_t$ + 定向擦除 $(I - \beta_t k_t k_t^\top)$** | Chunkwise WY 分块并行 |

#### 第一跃迁：Mamba-2 的输入依赖门控与半可分对偶（Slide 07）

![Slide 07：从线性注意力到 Mamba-2（SSD）及并行投影块结构](/assets/slides/lec04/slide-07.jpg)

Mamba-2 将线性注意力推广为：

$$S_t = \gamma_t S_{t-1} + k_t v_t^\top, \qquad y_t = q_t^\top S_t + v_t^\top D, \qquad \gamma_t = f(x_t)$$

从机制上看，核心增益来自 **输入依赖门控（Gating）** $\gamma_t = f(x_t)$ 以及残差直连项 $v_t^\top D$。为什么 $\gamma_t$ 随输入变化却仍可完全并行训练？展开递推式即可看出端倪：

$$S_t = \sum_{s=1}^{t} \left(\prod_{j=s+1}^{t} \gamma_j\right) k_s v_s^\top \implies y_t^\top = \sum_{s=1}^{t} \underbrace{\left(\prod_{j=s+1}^{t} \gamma_j\right)}_{L_{t,s}} (q_t^\top k_s) v_s^\top$$

因为标量门控 $\gamma_t = f(x_t)$ **仅依赖当前输入 $x_t$ 而不依赖历史隐状态 $S_{t-1}$**，训练时可一步并行算出整条序列的全部 $\gamma_{1:n}$，构造下三角 **1-半可分掩码矩阵（1-Semiseparable Matrix）** $L$（在块内直接并入 $(L \odot Q K^\top) V$ 矩阵乘）。此外，Slide 07 底部展示的 Mamba-2 并行块结构将 $A(\gamma_t), X(v_t), B(k_t), C(q_t)$ 合并为单步并行线性投影，并在 SSM 输出后引入归一化层 `N` 与门控分支相乘，显著提升了多卡张量并行效率。

#### 第二跃迁：Gated DeltaNet 的定向擦除与在线 SGD 本质（Slide 09）

![Slide 09：Mamba-2 到 Gated DeltaNet 的演进公式](/assets/slides/lec04/slide-09.jpg)

Mamba-2 的标量衰减 $\gamma_t$ 只能对整个记忆矩阵 $S_{t-1}$ 做各向同性的统一缩放，无法精准修改单个键值对。**Gated DeltaNet（GDN）** 进一步引入写入步长门控 $\beta_t = f(x_t) \in [0, 1]$ 与沿当前键方向 $k_t$ 的投影擦除算子：

$$S_t = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top, \qquad y_t = q_t^\top S_t, \qquad \gamma_t = f(x_t),\; \beta_t = f(x_t)$$

<div class="formula-card">
<div class="box-label">补全推导：Gated DeltaNet = 带权重衰减的一步在线梯度下降（FWP / TTT 视角）</div>

将关联记忆矩阵 $S \in \mathbb{R}^{d_k \times d_v}$ 视为一个在线线性模型，其目标是令输入键 $k_t$ 准确映射至目标值 $v_t$（即 $S^\top k_t \approx v_t$）。定义第 $t$ 步的平方重建误差：

$$\ell_t(S) = \frac{1}{2} \| S^\top k_t - v_t \|_2^2 = \frac{1}{2} (S^\top k_t - v_t)^\top (S^\top k_t - v_t)$$

对矩阵 $S$ 求梯度：

$$\nabla_S \ell_t(S) = k_t (k_t^\top S - v_t^\top) = k_t k_t^\top S - k_t v_t^\top$$

先对上一状态 $S_{t-1}$ 施加衰减 $\tilde{S}_{t-1} = \gamma_t S_{t-1}$，再以学习率 $\beta_t$ 执行一步在线梯度下降：

$$S_t = \tilde{S}_{t-1} - \beta_t \nabla_S \ell_t(\tilde{S}_{t-1}) = \gamma_t S_{t-1} - \beta_t \left( k_t k_t^\top (\gamma_t S_{t-1}) - k_t v_t^\top \right) = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$$

验证两个边界行为（假设 $k_t$ 经 $L_2$ 归一化满足 $\|k_t\|_2 = 1$）：
1. **无操作写入门控（$\beta_t = 0$）**：退化为 $S_t = \gamma_t S_{t-1}$，模型可选择性跳过噪声 token，完全不污染记忆矩阵；
2. **正交精准覆写（$\beta_t = 1, \gamma_t = 1$）**：考察新状态对当前键 $k_t$ 与任意正交键 $u \perp k_t$ 的响应：
   - $k_t^\top S_t = k_t^\top (I - k_t k_t^\top) S_{t-1} + (k_t^\top k_t) v_t^\top = \mathbf{0} + v_t^\top = v_t^\top$（旧值被彻底清除，精准写入新值 $v_t$）；
   - $u^\top S_t = u^\top (I - k_t k_t^\top) S_{t-1} + (u^\top k_t) v_t^\top = u^\top S_{t-1}$（与 $k_t$ 正交的所有历史记忆毫发无损）。

这一推导直接将线性注意力与 **快速权重程序员（Fast Weight Programmers, FWP）** 及 **测试时训练（Test-Time Training, TTT）** 统一起来。

</div>

### 2.3 工业界混合架构实战与系统化消融（Slides 06, 08, 10, 11）

为什么前沿工业界几乎一致选择 **混合架构（Hybrid）** 而非纯线性 / 纯 SSM 模型？先看 Slide 11 中 ByteDance Seed & UCSC（Wang et al., *A Systematic Analysis of Hybrid Linear Attention*）的受控消融结论：

![Slide 11：混合线性注意力分类与 RULER 精确召回消融实验](/assets/slides/lec04/slide-11.jpg)

- **纯线性模型的硬天花板**：在 RULER 精确键值检索（Single-Key、Multi-Key、QA、CWE & FWE）上，纯线性模型（`pure`）由于隐状态矩阵 $S_t \in \mathbb{R}^{d_k \times d_v}$ 的自由度恒定为 $O(d^2)$，无法无损编码任意长度的随机键值映射，平均召回率骤降至约 `0.15–0.20`；
- **小比例全注意力的“四两拨千斤”效应**：只需保留 **3:1 或 6:1** 的全注意力层充当无损全局随机访问内存，混合模型（尤其是 **Gated DeltaNet** 紫线）在 RULER 平均召回率上即可 **追平甚至略微超越纯 Transformer 基线（~0.42）**，同时将整网 KV Cache 显存和长解码延迟砍掉 4×–8×。

下表汇总 Lecture 4 展示的三大工业界代表性混合架构（Slides 06, 08, 10）的全部核心配置与实测数据：

| 模型（Slide） | 混合比例与层排布细节 | 代表性推理与长上下文基准数据 | 计算 / 吞吐效率收益 |
| :--- | :--- | :--- | :--- |
| **MiniMax M1 / Text-01**（Slide 06） | **7:1 混合**：7× (`Lightning Attention + MoE`，Q/K/V 经 SiLU + 数据无关衰减 + Sigmoid 输出门 + RMSNorm) + 1× (`Softmax Attention + MoE`) | AIME 2024 `86.0`、LiveCodeBench `65.0`、SWE-bench Verified `56.0`、TAU-bench `62.8`、MRCR 4-needle `73.4`；消融对比纯 Softmax：BBH `28.2→32.2`、DROP `27.4→29.0`、MMLU `49.3→49.5`、MATH `4.6→6.8`、ARC-C `46.4→47.4`、WG `65.6→67.5`（CMMLU `47.3→46.0`、GSM8K `18.8→18.5` 略低） | 128K 生成长度下总 FLOPs 呈近似线性（`~1.7×10¹⁶`），远低于二次攀升的 DeepSeek-R1（`~7×10¹⁶`）与 Qwen3-235B-A22B（`~4.5×10¹⁶`） |
| **Nemotron 3 Nano-30B-A3B**（Slide 08） | **约 3:1 混合**：`[Mamba-2→MoE→Mamba-2→MoE→Mamba-2→Attn→MoE]×5` + `[Mamba-2→MoE]×3` + `[Mamba-2→Attn→MoE]×1` + `[Mamba-2→MoE]×4` | **RULER @ 1M 达 `86.3%`**（显著领先 Qwen3-30B-A3B-Thinking 的 `77.5%` 与 GPT-OSS-20B-A4B）；在 Arena-Hard-v2、AIME25、IFBench、$\tau^2$-Bench、SWE-Bench、LCB v6 均具竞争力 | ISL/OSL `8K/16K` 相对解码吞吐达 **`3.3×`**（Qwen3-30B-A3B 为 `1.0×`，GPT-OSS-20B 为 `1.5×`） |
| **Qwen 3.5 / Qwen3-Next-80B-A3B**（Slide 10） | **3:1 混合**：3× (`Zero-Centered RMSNorm → GDN [Conv + L2 Norm + α/β 门控 + SiLU 输出门] → MoE`) + 1× (`Zero-Centered RMSNorm → Gated Attention [Partial RoPE + Sigmoid 输出门] → MoE`) | Thinking 版本在 SuperGPQA `60.8`、AIME25 `87.8`、LiveCodeBench v6 `68.7`、Arena-Hard v2 `63.2`、LiveBench `76.6` 全面超越 Gemini-2.5-Flash-Thinking、Qwen3-32B-Thinking 与 Qwen3-30B-A3B-Thinking | 相对稠密 Qwen3-32B（`1×`），普通 MoE Qwen3-30B-A3B 维持 `~3×`，而 Qwen3-Next-80B-A3B 在 **32K 达 `~10×`**、**128K 突破 `11×`** |

---

## 3. 混合架构之外的路径：细粒度稀疏自适应 DSA（Slides 12–13）

如果不想修改网络主干层类型（保留 100% 全注意力结构以维持精确检索上限），另一种极具吸引力的路线是 **细粒度动态稀疏注意力 — DeepSeek Sparse Attention（DSA）**，已在 **DeepSeek-V3.2** 与 **GLM-5** 中落地。

![Slide 12：DSA 闪电索引器与细粒度 Token 选择机制](/assets/slides/lec04/slide-12.jpg)

### 3.1 闪电索引器与事后稀疏适配（Slide 12）

DSA 由两个轻量级组件串联而成：

1. **闪电索引器（Lightning Indexer）**：对当前查询隐状态 $h_t \in \mathbb{R}^d$ 与每个历史位置 $h_s \in \mathbb{R}^d$ 计算低成本相关性打分 $I_{t,s}$：

$$I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \mathrm{ReLU}\left(q_{t,j}^I \cdot k_s^I\right)$$

其中 $H^I$ 为极少数的索引头，$q_{t,j}^I \in \mathbb{R}^{d^I}$ 与标量头权重 $w_{t,j}^I \in \mathbb{R}$ 由 $h_t$ 投影得出，$k_s^I \in \mathbb{R}^{d^I}$ 由 $h_s$ 投影得出。工程上刻意选择 **ReLU 激活**、极小头维 $d^I$ 并直接以 **FP8 精度** 运行，使全序列索引扫描的算力开销相对主注意力微乎其微。

2. **细粒度 Token 选择机制（Fine-grained Token Selection）**：仅保留索引打分最高的 Top-$k$ 个历史压缩键值条目 $\{c_s\}$ 执行主注意力计算：

$$u_t = \mathrm{Attn}\left(h_t,\; \{c_s \mid I_{t,s} \in \mathrm{Top}\text{-}k(I_{t,:})\}\right)$$

**核心工程优势 — 事后适配（Post-hoc Adaptation）**：团队无需从零训练稀疏模型，只需在完成 **稠密短上下文预训练** 的基座上挂载闪电索引器，先冻结基座做轻量 warmup，再以较小 token 预算联合微调即可平滑过渡到 128K+ 稀疏长上下文。

### 3.2 DSA 成本账本与消融实证（Slide 13）

![Slide 13：DeepSeek-V3.2 与 GLM-5 的推理成本下降及 RULER 消融](/assets/slides/lec04/slide-13.jpg)

- **每百万 Token 推理成本压降（0K → 128K，对比 `DeepSeek-V3.1-Terminus` 稠密 vs `DeepSeek-V3.2` DSA）**：
  - **Prefilling 预填充**：V3.1 单百万 token 成本从 `$0.06` 线性攀升至约 `$0.67`（源于 $O(n^2)$ 总算力均摊为 $O(n)$ 单 token 成本）；启用 DSA 后，V3.2 在 128K 压低至不足 **`$0.20`**（降幅 $>3\times$）；
  - **Decoding 解码**：V3.1 成本从 `$0.15` 飙升至约 `$2.15`；V3.2 全程被压平在 **`$0.25`** 以下（**成本暴降 8–9 倍**）。
- **GLM-4.7-Flash RULER 事后适配消融（Table 6）**：
  - 仅冻结基座训练索引器（`+ DSA warmup`）在 128K 处准确率略有折损（`79.21 → 71.35`）；
  - 在 `150B` tokens 上联合继续训练基座与索引器（`+ DSA`）后，128K 几乎无损恢复（`78.86` vs 稠密 `79.21`），且 16K/32K/64K 区间反超稠密基线。
- **前沿模型综合战绩**：
  - **DeepSeek-V3.2**：AIME 2025 `96.0%`、HMMT 2025 `99.2%`、HLE `30.6%`、Codeforces `2701`、SWE Verified `73.1%`、Terminal Bench 2.0 `46.4%`、$\tau^2$-Bench `80.3%`；
  - **GLM-5**：HLE `50.4%`、SWE-bench Verified `77.8%`、SWE Multilingual `73.3%`、Terminal-Bench 2.0 `56.2%`、BrowseComp `75.9%`、MCP-Atlas `67.8%`、$\tau^2$-Bench `89.7%`。

---

## 4. 稀疏混合专家（MoE）核心原理、动机与实证版图（Slides 14–25）

### 4.1 什么是 MoE 与典型网络形态（Slides 14, 15, 25）

**混合专家模型（Mixture of Experts, MoE）** 的本质非常直接：将 Transformer 块中单一庞大的稠密前馈网络（FFN / MLP），替换为 **$N$ 个并行的专家前馈网络（Experts）外加一个轻量级路由器（Router / Selector）**。对于每个输入 token，路由器仅动态激活其中 $K \ll N$ 个专家参与前向与反向计算（`[Fedus et al. 2022]`）。

![Slide 15：稠密模型 vs 稀疏 MoE 架构对比（Fedus et al. 2022）](/assets/slides/lec04/slide-15.jpg)

由此带来标志性的系统性质：**总参数量 $N_{\mathrm{total}}$ 随专家数 $N$ 线性扩展，而单 token 浮点计算量（FLOPs）仅由激活参数量 $N_{\mathrm{active}}$ 决定，两者彻底解耦**。

- **结构位置选择（Slide 25）**：
  - **工业主流**：保持 Self-Attention 层稠密共享，**仅将 MLP/FFN 替换为 MoE 层**（Switch Transformer、Mixtral-8x7B、Grok-1 314B、DeepSeekMoE / V3 671B、Llama 4 Behemoth / Maverick 400B-A17B / Scout、OLMoE、GPT-4 传闻 1.8T MoE 均属此类）；
  - **少见探索**：对 Attention Heads 也引入稀疏路由（`[ModuleFormer, JetMoE]`），但因动态路由会破坏 KV Cache 连续内存布局与 FlashAttention 分块效率，目前尚未成为主流。

### 4.2 MoE 崛起的四大实证支柱（Slides 16–23）

1. **同 FLOPs 下更多参数性能单调提升（Slide 16, Fedus et al. 2022）**：固定每 token 激活计算量，将专家数从 `1e` 指数扩增至 `256e`（总参从 $3 \times 10^8$ 跨过 $10^{10}$），测试集交叉熵损失从 `6.0` 单调降至 `~4.85`；Switch-Base-16e/32e/64e/128e 在全训练周期内大幅压制同 FLOPs 稠密基线 T5-Base。
2. **训练收敛速度成倍加快（Slide 17）**：
   - Switch-Base（64e/128e）达到与 T5-Base 相同负对数困惑度（约 `-1.53`）的挂钟时间缩短 **7×**；
   - **OLMoE 严格受控实验**（128×H100，同数据同超参，对比 `1.3B Dense` vs `1.3B Active / 6.9B Total MoE`）：达到相同 HellaSwag 精度，MoE 所需 **FLOPs / Token 数减少约 3×**，计入路由与跨卡通信开销后的 **实际墙钟训练时间仍快约 2×**。

![Slide 17：Switch Transformer 7× 加速与 OLMoE 128×H100 受控训练曲线](/assets/slides/lec04/slide-17.jpg)

3. **帕累托前沿的跨代性价比（Slides 18, 20–23）**：

| 实证来源（Slide） | 模型对比（总参 / 激活参） | 关键基准与成本数据 | 核心工程结论 |
| :--- | :--- | :--- | :--- |
| **帕累托对比**（Slide 18） | DeepSeek-V2（`236B / 21B`）vs LLaMA 3（`70B` 稠密）vs Mixtral 8x22B（`141B / 39B`） | DeepSeek-V2 仅激活 **21B** 即达近 `79` 分 MMLU，齐平激活 70B 的 LLaMA 3，远超 LLaMA 2 34B（`~62`）与 Qwen1.5 32B（`~73`） | MoE 显著推高单位激活 FLOPs 的智能上限 |
| **欧美开源旗舰**（Slide 20） | Llama 4 Maverick（`400B / 17B / 128e`）、`gpt-oss-120b/20b` vs GPT-4o | Maverick 混合推理成本仅 **`$0.19–$0.49/M`**（DeepSeek-V3.1 `$0.48`、Gemini 2.0 Flash `$0.17`、GPT-4o `$4.38`）；MMMU `73.4`、MathVista `73.7`、ChartQA `90.0`、DocVQA `94.4`、GPQA Diamond `69.8`；`gpt-oss-120b` HLE `19%`（带工具）/`14.9%`（无工具），`gpt-oss-20b` `17.3%`/`10.9%` | 顶尖开源模型普遍转向 MoE，服务成本比稠密旗舰低一个数量级 |
| **小激活量探索**（Slide 21） | Qwen1.5-MoE-A2.7B（`14.3B / 2.7B`）、DeepSeekMoE（`16.4B / 2.8B`）vs 7B 稠密 | Qwen1.5-MoE-A2.7B 以不到 7B 稠密 **40%** 的激活算力，取得 MMLU `62.5`、GSM8K `61.5`、HumanEval `34.2`、MT-Bench `7.17`，逼近 Qwen1.5-7B（`61.0 / 62.5 / 36.0 / 7.60`）与 Mistral-7B（`64.1 / 47.5 / 27.4 / 7.60`）；DeepSeekMoE 16B 为 `45.0 / 18.8 / 26.8 / 6.93` | 端侧与中小激活区间同样具备高压缩性价比 |
| **DeepSeek 受控消融**（Slide 22） | 严格固定 `0.2B` 激活、`2.9T FLOPs/2K tokens`、`100B` tokens：Dense (`0.2B`) vs Hash (`2.0B`) vs Switch (`2.0B`) | Pile Loss `2.060 → 1.932 → 1.881`；HellaSwag `38.8 → 49.1`；PIQA `66.8 → 70.5`；ARC-e `41.0 → 45.9`；ARC-c `26.0 → 30.2`；RACE-m `38.8 → 43.6`；HumanEval `0.0 → 2.4`；TriviaQA `4.9 → 8.9`；NQ `1.4 → 2.5` | 学习型路由（Switch）全面超越随机哈希（Hash）与等算力稠密基线 |
| **超大规模巅峰**（Slide 23） | DeepSeek-V3（`671B / 37B`）vs Llama-3.1-405B / GPT-4o / Claude-3.5-Sonnet | MMLU-Pro `75.9%`、GPQA-Diamond `59.1%`、**MATH 500 `90.2%`**、**AIME 2024 `39.2%`**、**Codeforces `51.6%`**、SWE-bench Verified `42.0%` | 仅激活 37B 即在数学与代码领域超越 405B 稠密及闭源旗舰 |

4. **天然适配多设备并行分布（Slide 19）**：每张加速器托管一部分独立专家权重，通过 `All-to-All Dispatch` 与 `All-to-All Combine` 聚合多机集群总显存来承载海量参数。

### 4.3 为什么 MoE 曾长期难以普及？（Slide 24）

尽管 MoE 的数学收益极为显著，其工业落地长期受制于两道硬门槛：

- **多节点基础设施与显存门槛**（`[Fedus et al. 2022]`）：稀疏性仅在 **拥有大量加速器承载海量总参数**（大规模数据并行训练或高吞吐多机部署）时才释放红利；若处于单卡显存受限场景，庞大的总参数静态显存反而成为累赘；
- **启发式目标与训练不稳定性**（`[Zoph et al. 2022]`）：ST-MoE 未加稳定性保护时，在约 `14,000` 步出现剧烈 Loss Spike 爆炸（冲高至 `350+`），远比稠密 Transformer 脆弱。

### 交互实验：直观对比 MoE 激活算力（$N_{\mathrm{active}}$）与总参数显存（$N_{\mathrm{total}}$）的解耦

<div class="interactive-widget" data-widget="cs336-accounting"></div>

<div class="intuition-box">
<div class="box-label">动手实验：用资源核算器验证 MoE 的算力-显存剪刀差</div>

1. **模拟 DeepSeek-V2 vs Llama-3-70B 训练算力差距**：将 `D` 设为 `15.0 T`、卡数设为 `1024 卡`。先将 `N` 拖至 `70 B`（稠密基线），再拖至 `21 B`（DeepSeek-V2 激活参数量）——观察训练总计算量从 `6300 × 10²¹` 骤降至 `1890 × 10²¹` FLOPs，预计训练时长从 **160.1 天缩减至 48.0 天**（约 `3.3×` 提速，印证 Slide 18 的帕累托优势）；
2. **观察 Mixtral 8x7B 的静态显存反差**：在 `N = 13 B`（激活算力口径）下静态显存仅 `208 GB`（4 张 H100 即可装下），但将 `N` 拖至 `47 B`（总参数口径）时，生产级混合精度静态显存飙升至 **`752 GB`**（至少需要 `12` 张 H100 分片容纳），直观理解 Slide 24 中“MoE 优势高度依赖多机集群”的物理根源。

</div>

---

## 5. MoE 三大设计维度：路由算法、细粒度切分与负载均衡（Slides 26–43）

Slide 26 指出，所有 MoE 架构的演化均围绕三个正交维度展开：**路由函数（Routing Function）**、**专家粒度（Expert Sizes）** 与 **训练目标及负载均衡（Training Objectives）**。

### 5.1 维度一：路由函数范式与 Top-$K$ 门控细节（Slides 27–31）

![Slide 27：三大路由范式对比与亲和度矩阵](/assets/slides/lec04/slide-27.jpg)

#### 三大路由范式对比（Slides 27–30）

| 路由范式 | 选择方向与原理 | 核心优势 | 致命短板与工业现状 |
| :--- | :--- | :--- | :--- |
| **Token Choice Top-$K$**（按列选） | 每个 token 独立挑选亲和分最高的 $K$ 个专家 | 保持严格自回归因果性；单请求推理无需批耦合 | 热门专家易拥塞过载，需配合负载均衡机制；**绝对工业主流** |
| **Expert Choice**（按行选） | 每个专家固定从批次中挑选得分最高的 $K$ 个 token | 天然实现绝对完美负载均衡，无需辅助损失 | 重要 token 可能 0 次被选中；推理阶段跨未来 token 破坏因果性；**OLMoE 消融（Slide 28）显示训练/验证 Loss、HellaSwag（~54% vs ~59%）与 MMLU Var 均劣于 Token Choice** |
| **Global Optimization**（全局优化，如 BASE / S-BASE, Clark et al. 2022） | 在批次亲和矩阵上求解线性指派 / 最优传输匹配问题 | 兼顾负载均衡与全局高亲和度 | 引入额外组合优化求解延迟且强依赖全局批信息，工业部署极少采用 |

此外还有两类历史与对照基线（Slides 29–30）：
- **静态哈希路由（Hash Routing）**：直接对 token ID 取模或固定查表分配专家，零路由器参数开销，常用于验证学习型路由的有效性基线；
- **强化学习路由（RL, Bengio 2013）**：将路由分布视作策略用 REINFORCE 更新，梯度方差过高，已极少使用。

#### Top-$K$ 路由的精确公式与两派归一化差异（Slide 31）

设第 $l$ 层第 $t$ 个 token 的输入隐状态为 $\mathbf{u}_t^l \in \mathbb{R}^d$，第 $i$ 个专家的门控质心向量为 $\mathbf{e}_i^l \in \mathbb{R}^d$（`[Dai et al. 2024]`）：

$$\mathbf{h}_t^l = \sum_{i=1}^{N} \left( g_{i,t}\,\mathrm{FFN}_i(\mathbf{u}_t^l) \right) + \mathbf{u}_t^l, \qquad g_{i,t} = \begin{cases} s_{i,t}, & s_{i,t} \in \mathrm{Topk}(\{s_{j,t}\}_{j=1}^N,\, K) \\ 0, & \text{otherwise} \end{cases}, \qquad s_{i,t} = \mathrm{Softmax}_i\left((\mathbf{u}_t^l)^\top \mathbf{e}_i^l\right)$$

工程实现存在两个细节流派：
- **先 Softmax 后 Top-$K$**（直接取原始概率，不强制重归一化）：**DeepSeek V1–V2**、**Grok**、**Qwen**（部分版本）；
- **先 Top-$K$ 后 Softmax / 重归一化**：**Mixtral**、**DBRX** 对选出的 Top-$K$ logits 做 Softmax；**DeepSeek-V3** 则改用彼此独立的 $\mathrm{Sigmoid}$ 打分，选出 Top-$K$ 后再除以所选分数之和完成归一化。

各主流模型典型激活数 $k$（Slide 29）：Switch Transformer（$k=1$），GShard / Grok / Mixtral（$k=2$），Qwen / DBRX（$k=4$），DeepSeek（讲义记 $k=7$ 量级；精确为 V1/V2 6 路由+2 共享、V3 8 路由+1 共享）。

### 5.2 维度二：细粒度专家切分与共享专家隔离（Slides 32–35）

![Slide 32：传统 Top-2、细粒度切分与共享专家隔离的三步演进](/assets/slides/lec04/slide-32.jpg)

传统粗粒度 MoE（如 8 个或 16 个大专家选 2 个）存在两大表征瓶颈：**知识混合**（单个大专家被迫容纳毫不相干的领域）与 **知识冗余**（语法、基础事实等通用变换被所有专家重复记忆）。DeepSeekMoE 与 Qwen 引入了两项正交改进（共享专家思想最早源自 DeepSpeed-MoE）：

<div class="formula-card">
<div class="box-label">组合数学推导：细粒度切分如何以零额外 FLOPs 换取千万倍组合自由度？</div>

保持 **总参数量** 与 **单 Token 激活 FLOPs** 严格恒定（例如激活总宽度等效于 2 个标准稠密 FFN）：

- **粗粒度配置（GShard 风格，$N = 16, K = 2$）**：每个 token 可选的专家子集总数为：
  $$\binom{16}{2} = \frac{16 \times 15}{2} = \mathbf{120}$$
- **细粒度切分（切分因子 $m = 4$，单个专家中间宽度缩为 $1/4$，$N' = 64, K' = 8$）**：总参数与激活 FLOPs 与前者完全一致，但可选专家组合数暴增至：
  $$\binom{64}{8} = \frac{64!}{8!\,56!} = \mathbf{4,426,165,368} \quad (\text{提升超过 } \mathbf{3.68 \times 10^7\text{ 倍}})$$

再剥离出 $N_s$ 个绕过路由器的 **共享专家（Shared Experts）** 专门吸收跨领域通用知识，剩余 $N_r$ 个路由专家即可彻底释放冗余容量用于极致领域专精。

</div>

#### 跨机构消融对比（Slides 33–34）

- **DeepSeekMoE Figure 3（严格等总参、等激活参数消融）**：四组配置在 HellaSwag、PIQA、ARC-e、ARC-c、TriviaQA、NaturalQuestions 上呈现单调跃升：
  `0 shared + 2/16 routed`（GShard 基线）→ `1 shared + 1/15 routed`（仅加共享专家，TriviaQA 归一化分 `0.61→0.85`，NQ `0.56→0.79`）→ `1 shared + 3/31 routed` → `1 shared + 7/63 routed`（全部六项指标登顶 `1.0`）；
- **OLMoE 反向消融发现（Slide 34）**：在 OLMoE（0–130B tokens）受控实验中，将专家从 `8` 细分为 `32` 再到 `64` 带来了稳定且显著的 Loss 下降与下游提升；但对比 `32 routed` vs `31 routed + 1 shared`，两条曲线几乎重合（HellaSwag 甚至微弱落后）。这表明 **细粒度切分是跨尺度高度一致的普适规律**，而共享专家的净收益则可能依赖总规模与切分粒度。

#### 12 款主流 MoE 模型专家路由配置全表（Slide 35）

| 模型（Model） | 路由专家数（Routed） | 激活路由专家数（Active） | 共享专家数（Shared） | 细粒度比例（Fine-grained ratio） |
| :--- | :---: | :---: | :---: | :---: |
| **GShard** | 2048 | 2 | 0 | — |
| **Switch Transformer** | 64 | 1 | 0 | — |
| **ST-MoE** | 64 | 2 | 0 | — |
| **Mixtral** | 8 | 2 | 0 | — |
| **DBRX** | 16 | 4 | 0 | — |
| **Grok** | 8 | 2 | 0 | — |
| **DeepSeek v1** | 64 | 6 | 2 | $1/4$ |
| **Qwen 1.5** | 60 | 4 | 4 | $1/8$ |
| **DeepSeek v3** | 256 | 8 | 1 | $1/14$ |
| **OLMoE** | 64 | 8 | 0 | $1/8$ |
| **MiniMax** | 32 | 2 | 0 | $\sim 1/4$ |
| **Llama 4 (Maverick)** | 128 | 1 | 1 | $1/2$ |

*注*：细粒度比例衡量单个专家隐层宽度相对于标准稠密 FFN 宽度的缩放比（例如 DeepSeek-V3 单专家宽度仅为标准 FFN 的 $1/14$，每次共激活 $8+1=9$ 个专家）。

### 5.3 维度三：不可微路由训练与负载均衡机制演化（Slides 36–43）

MoE 训练面临双重核心矛盾（Slide 36）：一方面，训练加速要求稀疏激活，而离散 Top-$K$ 选择本身 **不可微**；另一方面，多卡系统效率要求所有专家 **负载均衡**，否则一旦少数专家因初始随机优势捕获更多梯度、变得更强并吸走全部流量，便会陷入不可逆的 **路由坍缩（Routing Collapse）**。

#### 路线一与路线二的历史演进（Slides 37–39）

1. **强化学习（REINFORCE，Slide 37, Clark et al. 2020）**：在 `15M–1.3B` 规模与 `1–512` 专家数下，带基线的 `RL-R` 虽能收敛出与 `S-BASE`、`Hash` 近乎平行的对数线性缩放曲线，但未展现压倒性优势，且高梯度方差与系统复杂度使其被工业界放弃；
2. **随机扰动近似（Stochastic Approximations，Slides 38–39）**：
   - **Shazeer et al. 2017（Noisy Top-$K$ Gating）**：向路由 logits 注入可学习方差的高斯噪声促使探索并学习前 $K$ 排序：
     $$G(x) = \mathrm{Softmax}(\mathrm{KeepTopK}(H(x),\, k)), \qquad H(x)_i = (x W_g)_i + \mathcal{N}(0, 1) \cdot \mathrm{Softplus}((x W_{\mathrm{noise}})_i)$$
     其中 $\mathrm{KeepTopK}(v, k)_i$ 对前 $k$ 项保留 $v_i$，其余置为 $-\infty$。
   - **Fedus et al. 2022（Stochastic Jitter）→ Zoph et al. 2022（移除抖动）**：Switch Transformer 对训练期 logits 乘以均匀随机抖动 $[1-\epsilon, 1+\epsilon]$；但 ST-MoE 消融表（Slide 39）证实，在采用 `float32` Router 与 Z-loss 后，抖动与 Dropout 均会损害最终质量：

| ST-MoE 稳定化对比（Slide 39） | 训练稳定比例（Fraction Stable） | 模型质量（Quality ↑） |
| :--- | :---: | :---: |
| **Baseline（无抖动）** | `4 / 6` | **`-1.755 ± 0.02`** |
| **Input jitter（$10^{-2}$）** | `3 / 3` | `-1.777 ± 0.03` |
| **Dropout（$0.1$）** | `3 / 3` | `-1.822 ± 0.11` |

#### 路线三：启发式负载均衡损失 → DeepSeek-V3 无辅助损失动态偏置（Slides 40–43）

![Slide 40：Switch Transformer 负载均衡辅助损失与偏导推导](/assets/slides/lec04/slide-40.jpg)

<div class="formula-card">
<div class="box-label">核心推导：Switch Transformer 辅助均衡损失的极小值与梯度干扰根源</div>

对 $N$ 个专家与含 $T$ 个 token 的批次 $\mathcal{B}$，定义不可微的离散分流比例 $f_i$ 与可微的平均路由概率 $P_i$（`[Fedus et al. 2022]`）：

$$\mathcal{L}_{\mathrm{Aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i P_i, \qquad f_i = \frac{1}{T}\sum_{x \in \mathcal{B}} \mathbb{1}\{\arg\max p(x) = i\}, \qquad P_i = \frac{1}{T}\sum_{x \in \mathcal{B}} p_i(x)$$

1. **最优均衡下界**：由于 $\sum_{i=1}^N f_i = 1$ 且 $\sum_{i=1}^N P_i = 1$，当路由完全均匀时 $f_i = P_i = \frac{1}{N}$，损失达到均衡点 $\mathcal{L}_{\mathrm{Aux}} = \alpha \cdot N \cdot N \cdot \frac{1}{N^2} = \alpha$；若全部 token 坍缩到单一专家（$f_1 = 1, P_1 \to 1$），损失暴涨 $N$ 倍至 $\alpha N$。
2. **反向传播梯度展开**：因 $f_i$ 含离散 $\arg\max$ 而截断梯度（stop-gradient），对单个 token 的路由概率 $p_i(x)$ 求偏导得：
   $$\frac{\partial \mathcal{L}_{\mathrm{Aux}}}{\partial p_i(x)} = \alpha N \cdot f_i \cdot \frac{\partial P_i}{\partial p_i(x)} = \frac{\alpha N}{T} f_i = \frac{\alpha N}{T^2} \sum_{x' \in \mathcal{B}} \mathbb{1}\{\arg\max p(x') = i\}$$
   某专家 $i$ 接收的 token 越多（$f_i$ 越大），对其路由概率施加的压制梯度就越强。
3. **梯度干扰缺陷（Gradient Interference）**：总梯度 $\nabla \mathcal{L}_{\mathrm{LM}} + \nabla \mathcal{L}_{\mathrm{Aux}}$ 存在本质冲突——超参 $\alpha$ 过小无法阻止坍缩，过大则强行将语义高度匹配的 token 推离最擅长专家，拉高困惑度。

</div>

**层级演进至 DeepSeek V1–V2（Slide 41）**：推广到 Top-$K'$ 路由与 $D$ 台物理设备分组 $\{\mathcal{E}_1, \dots, \mathcal{E}_D\}$：

- **专家级均衡损失**：$\mathcal{L}_{\mathrm{ExpBal}} = \alpha_1 \sum_{i=1}^{N'} f_i P_i$，其中 $f_i = \frac{N'}{K' T}\sum_{t=1}^T \mathbb{1}(\text{Token } t \text{ selects Expert } i)$，$P_i = \frac{1}{T}\sum_{t=1}^T s_{i,t}$（因子 $\frac{N'}{K'T}$ 使完全均衡时 $f_i = 1$ 且 $\sum f_i P_i = 1$ 尺度不变）；
- **设备级均衡损失**：$\mathcal{L}_{\mathrm{DevBal}} = \alpha_2 \sum_{i=1}^{D} f_i' P_i'$，其中 $f_i' = \frac{1}{|\mathcal{E}_i|}\sum_{j \in \mathcal{E}_i} f_j$，$P_i' = \sum_{j \in \mathcal{E}_i} P_j$，防止同一张物理 GPU 上的多个专家同时成为热点。

**终极破局 — DeepSeek-V3 无辅助损失均衡（Auxiliary-Loss-Free Balancing，Slide 42）**：将负载控制从梯度空间彻底剥离，为每个路由专家维护一个 **无梯度的动态偏置标量 $b_i$**：

$$g'_{i,t} = \begin{cases} s_{i,t}, & s_{i,t} + b_i \in \mathrm{Topk}\big(\{s_{j,t} + b_j\}_{j=1}^{N_r},\, K_r\big) \\ 0, & \text{otherwise} \end{cases}, \qquad g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}$$

- **决策与加权分离**：$b_i$ **仅平移 Top-$K_r$ 的选路边界**，被选中专家的输出权重依然采用原始无偏置亲和分 $s_{i,t}$，因此主语言建模损失的反向传播 **零干扰梯度**；
- **在线反馈控制律**：每步统计各专家实际接收量 $c_i$ 与均值 $\bar{c} = \frac{K_r T}{N_r}$，过载则减、欠载则加：
  $$b_i \leftarrow b_i + \gamma_{\mathrm{bias}} \cdot \mathrm{sign}(\bar{c} - c_i)$$
- **并非 100% 完全无辅助损失**：为防止全局大 Batch 均衡掩盖 **单条长序列内部** 的极端拥塞，DeepSeek-V3 仍保留权重极小（$\alpha \approx 10^{-4}$）的 **序列级互补辅助损失**：
  $$\mathcal{L}_{\mathrm{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i, \qquad f_i = \frac{N_r}{K_r T}\sum_{t=1}^T \mathbb{1}(s_{i,t} \in \mathrm{Topk}(\{s_{j,t}\}, K_r)), \qquad s'_{i,t} = \frac{s_{i,t}}{\sum_{j=1}^{N_r} s_{j,t}}, \qquad P_i = \frac{1}{T}\sum_{t=1}^T s'_{i,t}$$

#### 如果完全移除负载均衡会发生什么？（Slide 43）

![Slide 43：OLMoE 移除负载均衡损失后的路由坍缩现象](/assets/slides/lec04/slide-43.jpg)

OLMoE（Figure 9 & 10，训练至 10B tokens）给出了触目惊心的实证：
- **路由坍缩**：移除 LBL 后，前 1B tokens 内几乎 **100%** 的流量涌向单一专家（Expert 6）；直至 10B tokens 也仅有 Expert 6 与 Expert 1 瓜分全部流量（各 ~50%），其余 6 个专家彻底“死亡”（分配比例 0%）；启用 LBL 后 8 个专家各自稳定分摊 **$12.5\%$**；
- **纯语言建模损失反被拖累**：即便剔除 LBL 本身的数值，有 LBL 组在训练损失、C4 与 Pile 验证损失上仍全面优于无 LBL 组——因为专家死亡直接导致模型的有效参数容量暴跌。

---

## 6. MoE 系统工程、数值稳定性、微调与稀疏升维（Slides 44–53）

### 6.1 多维并行布局与 Dropless 系统数据通路（Slides 44–46）

MoE 为分布式训练解锁了全新的 **专家并行（Expert Parallelism, EP）** 维度（Switch Transformer 4×4 核心网格，Slide 44）：

| 并行拓扑 | 非 MoE 层权重布局 | MoE 专家权重布局 | 数据批次布局 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **DP** | 全卡复制 | 全卡复制 | 16 份切分 | 总参数可塞入单卡 |
| **MP (TP)** | 跨 16 卡切分 | 跨 16 卡切分 | 全卡同批次 | 极宽单层稠密模型 |
| **MP + DP** | 4 组 × 4 卡切分 | 4 组 × 4 卡切分 | 4 份切分 | 标准大稠密模型 |
| **EP + DP** | 全卡复制（DP） | **每卡独占独立专家** | 16 份切分 | 经典 MoE（专家可入单卡） |
| **EP + MP + DP** | 组内切分 + 组间复制 | 专家跨组分布 + 组内切分 | 跨组切分 | 超大单专家 + 超大集群 |

### 交互实验：为什么 MoE 静态参数显存强依赖跨卡分片？

<div class="interactive-widget" data-widget="cs336-parallel-mem"></div>

<div class="intuition-box">
<div class="box-label">动手实验：测算海量专家参数的跨卡显存分摊</div>

1. 将总参数量 $\Psi$ 调至 `70 B`（可类比中型 MoE 总参数规模），在 `2 卡` 时 DDP 单卡需 `1120 GB`、即使 ZeRO-3 也需 `560 GB/卡`（远超 80 GB HBM）；
2. 将并行卡数 $N_d$ 逐步拉升至 `16 卡` 与 `32 卡`：ZeRO-3 / EP 式全分片将单卡静态显存依次压低至 **`70.0 GB`** 与 **`35.0 GB`**，使海量专家权重得以平滑驻留于 HBM 中（各并行原语通信细节见 [Lecture 7–8 分布式并行](../lec07-parallelism-collectives/)）。

</div>

#### 算子演进：从容量丢弃到 MegaBlocks 无丢弃块稀疏矩阵乘（Slide 45）

![Slide 45：Batched MatMul、Block Diagonal 与 MegaBlocks 块稀疏矩阵乘对比](/assets/slides/lec04/slide-45.jpg)

动态路由导致每个专家在一个微批次内收到的 token 数量各不相同，衍生出两条系统实现路线：

- **传统容量限制路线（Batched MatMul / Block Diagonal MatMul）**：强行给每个专家分配固定尺寸缓冲区（`capacity_factor × avg_tokens`）。接收不足的专家填充零（**Padding 浪费算力**），超出容量的专家直接丢弃多余 token（**Token Dropping 损害精度**）；
- **现代无丢弃路线（MegaBlocks Block-Sparse MatMul / Grouped GEMM）**：不设硬容量上限，将各专家变长激活序列打包为固定物理 Tile（如 $128 \times 128$）的 **块稀疏矩阵乘**，在零丢弃（**Dropless MoE**）的前提下保持极高的 Tensor Core 利用率。

#### 通信压缩架构革新：Nemotron 3 的 LatentMoE（Slide 46）

跨节点 `All-to-All` 通信带宽往往是 MoE 扩展的硬瓶颈，其单步通信量正比于 $T \cdot K \cdot d_{\mathrm{model}}$。**Nemotron 3 LatentMoE** 在 `All-to-All dispatch` 前插入共享 **`Latent down-proj`** 将隐状态从 $d_{\mathrm{model}}$ 压缩至更窄的潜在维度 $d_{\mathrm{latent}}$，跨卡传输窄向量并在潜在空间直接执行细粒度专家计算，回传后再经 **`Latent up-proj`** 恢复至 $d_{\mathrm{model}}$（本地共享专家保持原维度运行），实现 *Improved Accuracy per Byte*。

一个现代分布式 MoE 层的完整系统执行数据通路如下：

```text
Device d (持有本地分片激活 X ∈ R^{T_d × d})
  │
  ├─► 1. [FP32 Router + Top-M 节点限流] 生成选路映射 (token_id -> expert_id)
  │
  ├─► 2. [Local Permutation / Sort] 按目标专家 ID 连续重排 Token 向量
  │      (LatentMoE 变体：先经共享 down-proj 将 d 压至 d_latent 缩减跨卡通信字节)
  │
  ├─► 3. [All-to-All Dispatch] 跨卡将 Token 路由至承载对应专家的物理 GPU
  │
  ├─► 4. [Expert FFN Computation]
  │      ├── 传统 Batched MatMul：固定 capacity_factor，超额 Dropping + 不足 Padding
  │      └── 现代 MegaBlocks / Grouped GEMM：按 128×128 Tile 打包块稀疏乘（Dropless）
  │
  └─► 5. [All-to-All Combine] 结果回传原设备，按门控权重 g_{i,t} 加权聚合 + 共享专家残差
```

### 6.2 批内随机性：为何 $T=0$ 贪心解码也会受他人请求影响？（Slide 47）

在采用容量因子限制（如 `capacity_factor = 1`）的传统 MoE 推理服务中，路由排序与截断发生在 **整个并发推理批次（Batch）** 维度上。以 Slide 47 的四步示例（`Routing → Permutation → Computation → Un-Permutation`）为例：当 Expert-0 仅设 2 个槽位并已被 `"quick"` 与 `"fox"` 占满时，随后路由至 Expert-0 的第 6 个 token `"over"` 会被直接丢弃（仅保留残差直连）。

**直接工程后果**：即便采样温度设为 $T = 0$、权重与 Prompt 完全一致，**同一服务批次中其他用户的并发请求也会挤占你的专家槽位并触发不同的 Token Dropping 模式**，导致输出出现跨请求非确定性。切换至 MegaBlocks / Grouped GEMM 的 Dropless 推理即可从机制上消除这一来源（仅剩极微小的浮点加法非结合律误差）。

### 6.3 路由器数值稳定性：为什么必须 `float32` + `Z-loss`？（Slides 48–49）

![Slide 48：BF16 路由器指数舍入崩溃与 Z-Loss 定义（Zoph et al. 2022）](/assets/slides/lec04/slide-48.jpg)

<div class="formula-card">
<div class="box-label">定量推导：为什么 bfloat16 下单个 0.5 舍入误差会引爆 36% 概率跳变？</div>

回顾 [Lecture 2](../lec02-pytorch-accounting/) 的 `bfloat16` 格式（1 符号位 + 8 指数位 + **7 位尾数**）：当路由器 logits 漂移至区间 $[128, 256) = [2^7, 2^8)$ 时，相邻两个可表示浮点数的最小步长（ULP）为：

$$\mathrm{ULP}_{\mathrm{BF16}}(128) = 2^{7 - 7} = \mathbf{1.0}$$

假设输入 10 个值为 `128.0` 的 logits 与 1 个值为 `128.5` 的 logit（Slide 48 脚注 7）：

- **精确概率（`float32`）**：减去最大值 `128.5` 后得：
  $$p_{\mathrm{true}} = \frac{e^{0}}{e^{0} + 10 e^{-0.5}} = \frac{1}{1 + 10 \times 0.60653} \approx \mathbf{0.1415}$$
- **舍入后概率（`bfloat16`）**：`128.5` 舍入为偶数 `128.0`，11 个 logits 全部相等：
  $$p_{\mathrm{bf16}} = \frac{1}{1 + 10 \times 1} = \frac{1}{11} \approx \mathbf{0.0909}$$

单次低精度舍入便导致 Softmax 输出发生 $\frac{0.1415 - 0.0909}{0.1415} \approx \mathbf{35.8\%}$ 的剧烈跳变！即便在 `float32` 下，若 logits 绝对值无界漂移至极大值域，同样会诱发数值退化。

</div>

**工业标配双重防护（Slides 48–49）**：
1. **Router 局部 `float32`**：仅将路由器线性投影与门控激活强制提升至 `float32`（计算占比几乎为零）；
2. **辅助 Z-Loss 正则（`[Zoph et al. 2022]`）**：惩罚路由器对数配分函数的平方，将 logits 锚定在零附近的小动态范围内：
   $$L_z(x) = \frac{1}{B} \sum_{i=1}^{B} \left( \log \sum_{j=1}^{N} e^{x_j^{(i)}} \right)^2$$
   **OLMoE 750B tokens 实证（Slide 49, Figure 11）**：移除 Z-loss 后，模型在 250B–750B 区间频繁爆发数十次冲高至 `4.0+` 的 Loss Spike 并伴随 C4 / HellaSwag / MMLU 断崖抖动；加入权重仅 `0.001` 的 Z-loss 后尖峰大幅消除且最终指标全面领先。

### 6.4 微调过拟合与稀疏升维改造 Upcycling（Slides 50–53）

#### 小数据集微调过拟合（Slide 50）

MoE 庞大的总参数量使其在小型下游 SFT 数据集上极易死记硬背。在 SuperGLUE CB 任务上，稀疏模型训练集准确率迅速冲上 `100%`，但验证集早早卡在 `91%`（参数量小得多的稠密模型反达 `~95.5%`）。工程上有两条解法：
1. **选择性冻结专家（Zoph et al., ST-MoE）**：仅微调非 MoE 参数（SuperGLUE 得分：全量 All 与仅 Non-MoE 约 `86.2`，远胜仅微调 MoE 层的 `82.7`）；
2. **规模化高质量 SFT 数据（DeepSeek）**：将覆盖数学、代码、写作、问答、推理、摘要的中英双语精选指令集扩充至 **140 万条（1.4M）**，用充足数据喂饱稀疏参数容量。

#### 稠密模型稀疏升维改造（Sparse Upcycling，Slides 51–53）

![Slide 51：Sparse Upcycling 权重复制流程与额外算力收益（Komatsuzaki et al.）](/assets/slides/lec04/slide-51.jpg)

无需从零预训练 MoE，**Sparse Upcycling** 直接复用已预训练的稠密检查点：原样拷贝 `LayerNorm` 与 `Attention` 权重，将原单一 `MLP` 权重 **复制 $E$ 份** 作为 $E$ 个专家的初始值，仅从零随机初始化轻量路由器并继续预训练（Slide 51 右图显示 Base 级模型耗费极少额外 TPU-core-days 即可跨越 Large 稠密基线）。两大公开工业实战案例：

- **MiniCPM-MoE（Slide 52）**：由稠密 `MiniCPM-2.4B` 升维至 `top-k=2, 8 experts`（`~4B active / 13.6B total`），仅续训 **520B tokens** 即全面跃升：C-Eval `51.13→58.11`、CMMLU `51.07→58.80`、MMLU `53.46→58.90`、HumanEval `50.00→56.71`、MBPP `47.31→51.05`、GSM8K `53.83→61.56`、MATH `10.24→10.52`、BBH `36.87→39.22`，在代码与数学上大幅超越 `Llama2-34B`（HumanEval `22.6`、GSM8K `42.2`）；
- **Qwen1.5-MoE-A2.7B（Slide 53）**：由稠密 `Qwen 1.8B` 升维至 `top-k=4, 60 routed + 4 shared`（`14.3B total / 2.7B active`），成为工业界首批公开证实获得巨大成功的 Upcycling 实践（MMLU `62.5`、GSM8K `61.5`、HumanEval `34.2`）。

---

## 7. 全课系统合流：DeepSeek V1–V3、MLA 矩阵吸收与 MTP（Slides 54–60）

### 7.1 DeepSeek MoE 三代架构演进全景（Slides 54–56）

| 演进代际 | 规模（总参 / 激活） | 专家切分配置 | 路由门控机制 | 负载均衡与通信优化 |
| :--- | :---: | :--- | :--- | :--- |
| **DeepSeekMoE V1**（Slide 54） | `16B / 2.8B` | 2 共享 + 64 路由（粒度 $1/4$，激活 6） | 标准 Softmax + Top-$K$ | 专家级 $\mathcal{L}_{\mathrm{ExpBal}}$ + 设备级 $\mathcal{L}_{\mathrm{DevBal}}$ |
| **DeepSeek-V2**（Slide 55） | `236B / 21B` | 2 共享 + 160 路由（粒度 $1/10$，激活 6） | Softmax + **Top-$M$ 设备限制路由**（$M \ge 3$ 几乎无损） | 新增 **通信均衡损失 $\mathcal{L}_{\mathrm{CommBal}}$**，同步均衡各设备入站与出站通信 |
| **DeepSeek-V3**（Slide 56） | `671B / 37B` | 1 共享 + 256 路由（粒度 $1/14$，激活 8）* | **Sigmoid** + Top-$K$ 后重归一化 + Top-$M$ 节点限制 | **无辅助损失动态偏置 $b_i$** + 极弱序列级辅助损失（$\alpha \approx 10^{-4}$） |

*\*注：Slide 56 原幻灯片文字存在两处小笔误（写作 `V2 (671B – 37 active)` 与 `258` 专家），实际对应 DeepSeek-V3 的 256 路由 + 1 共享配置（与 Slide 35 表格一致）。*

补全 DeepSeek-V2 的 **通信均衡损失（Communication Balancing Loss，Slide 55）**：Top-$M$ 设备限制路由锁死了每台设备的 **出站（out）** 扇出上限（每 token 至多发往 $M$ 台设备），但无法阻止多机同时涌向同一台热门设备的 **入站（in）** 拥塞，因此引入：

$$\mathcal{L}_{\mathrm{CommBal}} = \alpha_3 \sum_{i=1}^{D} f_i'' P_i'', \qquad f_i'' = \frac{D}{M T} \sum_{t=1}^{T} \mathbb{1}(\text{Token } t \text{ is sent to Device } i), \qquad P_i'' = \sum_{j \in \mathcal{E}_i} P_j$$

### 7.2 MLA（多头潜在注意力）：KV Cache 账本、矩阵吸收与解耦 RoPE（Slides 57–58）

![Slide 57：Multi-Head Latent Attention 低秩压缩与推理期缓存架构](/assets/slides/lec04/slide-57.jpg)

要将 671B MoE 推向超长上下文生产部署，仅靠 MoE 降低 FFN 算力远远不够——还必须用 **MLA（Multi-head Latent Attention）** 击穿 KV Cache 显存与带宽墙。

#### （1）每 Token KV Cache 硬件账本（以 DeepSeek-V3 $n_h=128, d_h=128, d_c=512, d_R=64, L=61$, BF16 为例）

| 注意力变体 | 单层单 Token 缓存标量数 | DeepSeek-V3 维度标量数 | 全网每 Token 字节（$L=61$） | 128K 上下文单并发显存 | 相对 MHA 压缩比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MHA（多头注意力）** | $2 n_h d_h$ | $32,768$ | $3.81\text{ MB}$ | $\approx 488\text{ GB}$ | $1.0\times$ |
| **GQA（$g=8, n_{kv}=16$）** | $2 n_{kv} d_h$ | $4,096$ | $488\text{ KB}$ | $\approx 61.0\text{ GB}$ | $8.0\times$ |
| **MQA（$n_{kv}=1$）** | $2 d_h$ | $256$ | $30.5\text{ KB}$ | $\approx 3.81\text{ GB}$ | $128.0\times$ |
| **MLA（DeepSeek-V2/V3）** | $d_c + d_R$ | **$576$** | **$68.6\text{ KB}$** | **$\approx 8.58\text{ GB}$** | **$56.9\times$** |

#### （2）矩阵吸收、RoPE 冲突与解耦 RoPE 全推导（Slide 58）

MLA 将输入 $\mathbf{h}_t \in \mathbb{R}^d$ 下投影为低维潜在向量 $\mathbf{c}_t^{KV} = W^{DKV} \mathbf{h}_t \in \mathbb{R}^{d_c}$，并由上投影还原各头键值 $\mathbf{k}_{t,i}^C = W_i^{UK} \mathbf{c}_t^{KV}$、$\mathbf{v}_{t,i}^C = W_i^{UV} \mathbf{c}_t^{KV}$（Query 侧同样做低秩压缩 $\mathbf{c}_t^Q = W^{DQ}\mathbf{h}_t$ 以节省 **训练期激活显存**）。

<div class="formula-card">
<div class="box-label">核心推导：为什么 RoPE 破坏矩阵吸收？以及解耦 RoPE 如何修复？</div>

1. **无 RoPE 时的 $W^{UK}$ 矩阵吸收**：对任意历史步 $s$ 与当前解码步 $t$，第 $i$ 个头的内积可利用结合律改写为：
   $$\langle \mathbf{q}_{t,i}^C,\; \mathbf{k}_{s,i}^C \rangle = (\mathbf{q}_{t,i}^C)^\top (W_i^{UK} \mathbf{c}_s^{KV}) = \underbrace{\left((\mathbf{q}_{t,i}^C)^\top W_i^{UK}\right)}_{\tilde{\mathbf{q}}_{t,i} \in \mathbb{R}^{1 \times d_c}} \mathbf{c}_s^{KV}$$
   矩阵 $W_i^{UK}$ 被直接吸收进 Query 侧，解码全程直接在低维潜在空间 $\mathbb{R}^{d_c}$ 中与 KV Cache 点积，**无需显式还原任何历史** $\mathbf{k}_{s,i}^C$。

2. **直接施加 RoPE 导致的吸收失效**：若对 $\mathbf{q}_{t,i}^C$ 与 $\mathbf{k}_{s,i}^C$ 直接施加位置旋转矩阵 $R_t, R_s$：
   $$\langle R_t \mathbf{q}_{t,i}^C,\; R_s \mathbf{k}_{s,i}^C \rangle = (\mathbf{q}_{t,i}^C)^\top R_t^\top R_s W_i^{UK} \mathbf{c}_s^{KV} = (\mathbf{q}_{t,i}^C)^\top R_{s-t} W_i^{UK} \mathbf{c}_s^{KV}$$
   中间夹入的相对旋转矩阵 $R_{s-t}$ 随历史位置 $s$ 动态变化，无法越过 $W_i^{UK}$ 合并到 Query 侧，强行还原所有历史 Key 会彻底摧毁访存优势。

3. **解耦 RoPE（Decoupled RoPE）**：专门划出极窄的“非潜在”位置子空间 $\mathbb{R}^{d_R}$（$d_R = 64$，且 $\mathbf{k}_s^R = \mathrm{RoPE}_s(W^{KR}\mathbf{h}_s)$ 在全部 $n_h$ 个头间共享），与无 RoPE 的内容子空间拼接：
   $$\mathbf{q}_{t,i} = \begin{bmatrix} \mathbf{q}_{t,i}^C \\ \mathbf{q}_{t,i}^R \end{bmatrix}, \qquad \mathbf{k}_{s,i} = \begin{bmatrix} W_i^{UK} \mathbf{c}_s^{KV} \\ \mathbf{k}_s^R \end{bmatrix} \implies \mathbf{q}_{t,i}^\top \mathbf{k}_{s,i} = \underbrace{\left((\mathbf{q}_{t,i}^C)^\top W_i^{UK}\right) \mathbf{c}_s^{KV}}_{\text{潜在空间直接吸收打分}} + \underbrace{(\mathbf{q}_{t,i}^R)^\top \mathbf{k}_s^R}_{\text{共享 RoPE 空间打分}}$$

4. **Value 侧 $W^{UV}$ 吸收进输出投影 $W^O$**：算得 Softmax 权重 $\alpha_{t,s}^{(i)}$ 后，利用分配律先在潜在空间加权求和再一次性升维：
   $$\mathbf{u}_t = \sum_{i=1}^{n_h} W_i^O \left(\sum_{s=1}^t \alpha_{t,s}^{(i)} W_i^{UV} \mathbf{c}_s^{KV}\right) = \sum_{i=1}^{n_h} \left(W_i^O W_i^{UV}\right) \underbrace{\left(\sum_{s=1}^t \alpha_{t,s}^{(i)} \mathbf{c}_s^{KV}\right)}_{\tilde{\mathbf{o}}_{t,i} \in \mathbb{R}^{d_c}}$$

</div>

完整的 Decode 矩阵吸收数据通路如下：

```text
[Decode Step t]
   h_t ──► W^{DQ} ──► c_t^Q ──► W^{UQ} ──► q_{t,i}^C (n_h × d_h) ──► [吸收 W_i^{UK}] ──► q̃_{t,i} (n_h × d_c)
     │                                                                                        │
     ├──► W_i^{QR} + RoPE_t ──► q_{t,i}^R (n_h × d_R) ────────────────────────────────────────┼──► Attention Score
     │                                                                                        │    (直接在潜空间点积)
     └──► W^{DKV} ──► c_t^{KV} (d_c=512) ──┐                                                  │
          W^{KR}+RoPE_t ──► k_t^R (d_R=64) ┴──► [Append KV Cache: 仅 576 标量/层] ────────────┘
                                                     │
                                                     ▼ (在潜空间加权求和得 õ_{t,i} ∈ R^{d_c})
                                              [吸收 W_i^O · W_i^{UV}] ──► u_t ∈ R^d
```

#### （3）Decode 算术强度的量级跃升

在 BF16（2 Bytes/标量）、单并发 $B=1$ 的 Decode 注意力阶段，每读取 1 个历史 token 的缓存：
- **标准 MHA**：每头读 $2 d_h \times 2\text{ B} = 4 d_h$ Bytes，执行 $4 d_h$ FLOPs（$QK^\top$ 与 $PV$ 各 $2 d_h$），算术强度恒为 **`1.0 FLOP/Byte`**（极度 Memory-Bound）；
- **GQA（$g=8$）**：同组 8 个 Query 头复用同一份 KV，算术强度升至 **`8.0 FLOPs/Byte`**；
- **MLA（吸收模式）**：全部 $n_h$ 个 Query 头共享读取同一份压缩缓存 $(d_c + d_R) \times 2\text{ Bytes}$，每头执行 $2(d_c + d_R)$ FLOPs 点积与 $2 d_c$ FLOPs 潜在加权求和，算术强度跃升为：

$$\mathrm{AI}_{\mathrm{MLA,Decode}} = \frac{n_h \cdot \left[2(d_c + d_R) + 2 d_c\right]}{2(d_c + d_R)\;\text{Bytes}} = \frac{n_h (2 d_c + d_R)}{d_c + d_R}\;\text{FLOPs/Byte}$$

代入 DeepSeek-V3 参数（$n_h = 128, d_c = 512, d_R = 64$）：

$$\mathrm{AI}_{\mathrm{MLA,V3}} = \frac{128 \times (1024 + 64)}{512 + 64} = \frac{139,264}{576} \approx \mathbf{241.8\;\text{FLOPs/Byte}}$$

对比 H100 BF16 计算脊点（$295.4\text{ FLOPs/Byte}$），MLA 仅在 $B=1$ 时即达脊点的 82%，当批大小 $B \ge 2$ 时即彻底摆脱显存带宽墙进入 Compute-Bound！

### 7.3 MTP（多 Token 预测）与投机解码加速（Slide 59）

![Slide 59：DeepSeek-V3 串行因果 MTP 模块与 EAGLE 投机草稿头对比](/assets/slides/lec04/slide-59.jpg)

DeepSeek-V3 在主模型之外级联轻量级 **MTP（Multi-Token Prediction）** 模块，共享主干的 Embedding 与 Output Head，并保持严格的 **因果链式依赖**（不同于早期独立的并行多头预测）：

$$\mathbf{h}_i'^k = M_k \left[\mathrm{RMSNorm}(\mathbf{h}_i^{k-1});\; \mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))\right]$$

$$\mathbf{h}_{1:T-k}^k = \mathrm{TRM}_k(\mathbf{h}_{1:T-k}'^k), \qquad P_{i+k+1}^k = \mathrm{OutHead}(\mathbf{h}_i^k)$$

- **训练侧收益**：DeepSeek-V3 在预训练中仅启用向前多预测 1 步（$k=1$），即可在几乎不增加主干成本的前提下加密每一步的梯度监督密度，倒逼主模型提前规划长程表征；
- **推理侧复用（Self-Speculative Decoding）**：与 **EAGLE** 等外部自回归草稿头（结合主特征 $f$ 与候选嵌入 $e$ 前推草稿树再交由主模型单步并行验证）思路一致，训练好的 MTP 模块可直接充当零额外加载成本的内置草稿头，将 Memory-Bound 的 MoE 专家权重读取摊销到多步验证上（详见 [Lecture 10 推理系统](../lec10-inference/)）。

### 7.4 全讲工程速查清单（Slide 60）

<div class="takeaway">

**Lecture 4 核心结论与架构收敛法则（Slide 60 全景总结）**

1. **长上下文双路径**：纯线性 / SSM（RetNet → Mamba-2 → Gated DeltaNet）以 $O(1)$ 状态实现极速长解码，但受制于 $d_k \times d_v$ 矩阵容积上限；工业界通过 **3:1 / 7:1 混合架构**（Qwen3-Next / Nemotron 3 / MiniMax M1）或 **事后细粒度稀疏适配 DSA**（DeepSeek-V3.2 / GLM-5）兼得无损召回与近线性成本。
2. **MLA 矩阵吸收铁律**：通过低秩共享缓存 $\mathbf{c}_t^{KV}$、解耦 RoPE（保留非潜在共享 $\mathbf{k}_t^R$）与 $W^{UK} / W^{UV}$ 吸收，将 KV Cache 压缩超 93%，同时把单并发 Decode 算术强度从 `1 FLOP/Byte` 推升至 `~242 FLOPs/Byte`。
3. **稀疏性红利与启发式有效性**：并非每个输入 token 都需要激活全模型参数；尽管离散路由在理论上不可微，但 Top-$K$ 启发式路由配合细粒度切分已在跨尺度实证中证明极高性价比。
4. **现代工业级 MoE 黄金四件套**：（a）**细粒度专家 + 共享专家** 最大化组合表达力；（b）**`float32` Router + Z-loss** 彻底封堵 `bfloat16` 指数舍入失稳；（c）**无辅助损失动态偏置 + 极弱序列级兜底 + Top-$M$ 节点限流** 零梯度干扰压平负载热点；（d）**MegaBlocks 块稀疏 GEMM** 消除 Token Dropping 与跨请求批内随机性。
5. **全生命周期工程杠杆**：小数据微调防过拟合（冻结专家或扩充至百万级高质量 SFT）、低算力从稠密升维（Sparse Upcycling），以及训练-推理一体的 **MTP** 加速。

</div>

---

## 8. 深度推导与工程自测题

{% details 自测题 1：MLA 与 GQA 的 KV Cache 容量及 Decode 算术强度定量核算 %}
**题目**：某模型配置为 $L = 60$ 层、$n_h = 64$ 头、$d_h = 128$、$d = 8192$，KV Cache 使用 BF16（2 Bytes/标量）。
1. 计算上下文长度 $T = 100,000$、并发 $B = 1$ 时，**MHA**、**GQA（$g=8$）** 与 **MLA（$d_c=512, d_R=64$）** 的全网 KV Cache 显存（按 $1\text{ GB} = 10^9\text{ B}$ 计）；
2. 在矩阵吸收模式下计算 $B = 1$ Decode 阶段 GQA（$g=8$）与 MLA 读取 KV Cache 并完成 $QK^\top$ 与 $PV$ 的精确算术强度；对比 H100 BF16 脊点（$295.4\text{ FLOPs/Byte}$），分别求出两者进入 Compute-Bound 所需的最小批大小 $B^*$；
3. 若保持 $d_c=512, d_R=64$ 不变，将头数扩大为 DeepSeek-V3 的 $n_h = 128$，MLA 的算术强度与 $B^*$ 如何变化？

**解答**：
1. **KV Cache 显存占用**：
   - **MHA**：每层每 token 存 $2 \times 64 \times 128 = 16,384$ 标量，全网占用 $16,384 \times 2 \times 60 \times 10^5 = \mathbf{196.6\text{ GB}}$；
   - **GQA（$g=8, n_{kv}=8$）**：每层每 token 存 $2 \times 8 \times 128 = 2,048$ 标量，全网占用 $2,048 \times 2 \times 60 \times 10^5 = \mathbf{24.58\text{ GB}}$；
   - **MLA**：每层每 token 仅存 $512 + 64 = 576$ 标量，全网占用 $576 \times 2 \times 60 \times 10^5 = \mathbf{6.91\text{ GB}}$（仅为 MHA 的 $3.5\%$、GQA-8 的 $28.1\%$）。
2. **Decode 算术强度与临界批大小（$n_h = 64$）**：
   - **GQA（$g=8$）**：每读 1 个历史 KV 头（$2 d_h \times 2\text{ B} = 4 d_h\text{ B}$），8 个 Query 头共做 $8 \times (2 d_h + 2 d_h) = 32 d_h$ FLOPs：
     $$\mathrm{AI}_{\mathrm{GQA-8}} = \frac{32 d_h}{4 d_h} = \mathbf{8.0\text{ FLOPs/Byte}} \implies B^*_{\mathrm{GQA-8}} = \left\lceil \frac{295.4}{8.0} \right\rceil = \mathbf{37}$$
   - **MLA（$n_h = 64$）**：每读 1 个历史 token 潜缓存（$(512 + 64) \times 2 = 1152\text{ B}$），64 个 Query 头共执行 $64 \times [2(512+64) + 2 \times 512] = 64 \times 2176 = 139,264$ FLOPs：
     $$\mathrm{AI}_{\mathrm{MLA,64}} = \frac{139,264}{1,152} \approx \mathbf{120.9\text{ FLOPs/Byte}} \implies B^*_{\mathrm{MLA,64}} = \left\lceil \frac{295.4}{120.9} \right\rceil = \mathbf{3}$$
3. **扩展至 DeepSeek-V3 的 $n_h = 128$**：缓存读取量仍恒为 $1152\text{ B}$，而共享复用头数翻倍，因此 $\mathrm{AI}_{\mathrm{MLA,128}} = 2 \times 120.9 \approx \mathbf{241.8\text{ FLOPs/Byte}}$，仅需 $B^* = \lceil 295.4 / 241.8 \rceil = \mathbf{2}$ 即可进入 Compute-Bound。
{% enddetails %}

{% details 自测题 2：Gated DeltaNet 并行可训练性证明与状态容量信息论分析 %}
**题目**：
1. 将 Gated DeltaNet 更新式 $S_t = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$ 展开至 $t=1, 2$ 两步，说明为何尽管包含输入依赖门控与外积投影，它在训练时仍具备并行计算特性；
2. 设某线性层有 4 个头、每头状态维度 $d_k = d_v = 128$，分析其在 $T = 100,000$ 长度的随机键值检索任务中失效的线性代数根源，并解释 3:1 混合架构如何化解该矛盾。

**解答**：
1. **线性时变（LTV）算子验证**：令状态转移矩阵 $A_t = \gamma_t (I - \beta_t k_t k_t^\top) \in \mathbb{R}^{d_k \times d_k}$，输入矩阵 $B_t = \beta_t k_t v_t^\top \in \mathbb{R}^{d_k \times d_v}$。展开得：
   $$S_1 = A_1 S_0 + B_1, \qquad S_2 = A_2 S_1 + B_2 = (A_2 A_1) S_0 + A_2 B_1 + B_2$$
   关键在于 **$A_t$ 与 $B_t$ 均只依赖当前输入 $x_t$，与历史隐状态 $S_{t-1}$ 无关**。因此整条序列关于 $S_t$ 是标准的线性时变递推，矩阵复合满足结合律，可先全序列并行生成全部 $(A_t, B_t)$，再借助分块 WY 表示（Chunkwise WY Representation）在 GPU Tensor Core 上高效并行训练。
2. **线性代数容量上限**：
   - 单层 4 个头、每头 $128 \times 128$ 状态共含 $4 \times 128^2 = 65,536$ 个标量（BF16 仅占 $128\text{ KB}$，与 $T$ 无关）；
   - 在 $\mathbb{R}^{128}$ 向量空间中，最多只能构造 **128 个两两正交的键向量**。当上下文包含数百上千个互不相关的随机键值对（如多文档 UUID 检索）时，新写入键必然与旧键存在非零内积，导致 $(I - \beta_t k_t k_t^\top)$ 擦除或新外积叠加不可避免地污染旧关联；
   - **3:1 混合解法**（Qwen3-Next / Nemotron 3）：75% 线性层承接局部语法与流式语义聚合，将整网 KV Cache 与长解码延迟压缩 4×；25% 全注意力层保留完整 $O(T)$ 历史键值表，承担精确随机检索职责。
{% enddetails %}

{% details 自测题 3：Switch 辅助损失梯度干扰 vs DeepSeek-V3 无辅助损失偏置的动力学分析 %}
**题目**：
DeepSeek-V3 计算亲和分 $s_{i,t} = \mathrm{Sigmoid}(\mathbf{u}_t^\top \mathbf{e}_i)$，选路用 $s_{i,t} + b_i$ 取 Top-$K_r$，最终加权使用不带 $b_i$ 的归一化权重 $g_{i,t} = \frac{s_{i,t}}{\sum_{j \in \mathcal{S}_t} s_{j,t}}$。
1. 推导路由器参数 $\mathbf{e}_i$ 的反向梯度，对比 Switch Transformer 辅助损失 $\mathcal{L}_{\mathrm{Aux}} = \alpha N \sum f_i P_i$，说明“无辅助损失均衡”如何实现零梯度干扰；
2. 追踪长期过载专家 $A$ 与长期欠载专家 $B$ 的偏置 $b_A, b_B$ 演化方向，并解释为何仍需保留极弱（$\alpha = 10^{-4}$）的序列级辅助损失 $\mathcal{L}_{\mathrm{SeqBal}}$。

**解答**：
1. **梯度对比**：
   - 在 **Switch Transformer** 中，每个被选或未被选专家的路由器参数都会收到额外梯度 $\frac{\partial \mathcal{L}_{\mathrm{Aux}}}{\partial p_i(x)} = \frac{\alpha N}{T} f_i$，直接与主损失梯度 $\frac{\partial \mathcal{L}_{\mathrm{LM}}}{\partial p_i(x)}$ 对抗拉扯；
   - 在 **DeepSeek-V3** 中，$b_i$ 是无梯度的标量平移项，仅决定离散集合 $\mathcal{S}_t = \mathrm{Topk}(\{s_{j,t}+b_j\}, K_r)$；一旦集合确定，前向计算中不包含 $b_i$，因此：
     $$\frac{\partial \mathcal{L}_{\mathrm{LM}}}{\partial \mathbf{e}_i} = \sum_{j \in \mathcal{S}_t} \frac{\partial \mathcal{L}_{\mathrm{LM}}}{\partial g_{j,t}} \frac{\partial g_{j,t}}{\partial s_{i,t}} \frac{\partial s_{i,t}}{\partial \mathbf{e}_i}$$
     路由器权重 $\mathbf{e}_i$ 百分之百只由主语言建模目标驱动。
2. **偏置动力学与序列级兜底**：
   - 按 $b_i \leftarrow b_i + \gamma_{\mathrm{bias}} \cdot \mathrm{sign}(\bar{c} - c_i)$：过载专家 $A$（$c_A > \bar{c}$）的 $b_A$ 持续下调（变为负值），抬高准入门槛，仅放行与 $A$ 亲和度极高的核心专业 token；欠载专家 $B$（$c_B < \bar{c}$）的 $b_B$ 持续上调，承接边缘 token 并迅速激活学习；
   - **序列级兜底必要性**：$b_i$ 依据跨全局数百万 token 的大 Batch 统计量更新。若单条 128K 长序列全部由同质领域（如纯 Python 代码）构成，尽管全局均值平衡，该单条序列内部仍可能把绝大多数 token 集中发送至承载代码专家的少数几张 GPU，引发推理尾延迟或显存尖峰。权重极小的 $\mathcal{L}_{\mathrm{SeqBal}}$ 专门对单序列内部极端扎堆施加温和约束。
{% enddetails %}

{% details 自测题 4：BF16 路由器精度崩溃与批内 Token Dropping 非确定性排障 %}
**题目**：
1. 在 `bfloat16` 格式下，假设某层 64 专家路由器的 logits 漂移至 `256.0` 附近（63 个值为 `256.0`，1 个值为 `256.8`）。求该区间 `bfloat16` 的最小步长（ULP），并计算舍入前后最高分专家 Softmax 概率的相对误差；
2. 某线上 MoE 推理服务已将解码温度固定为 $T=0$，却发现相同 Prompt 在高并发与低并发时段输出偶发不一致。请从 Slide 45 与 Slide 47 指出最可能的系统根因及彻底修复方案。

**解答**：
1. **BF16 舍入误差核算**：
   - `bfloat16` 尾数为 $M = 7$ 位。在区间 $[256, 512) = [2^8, 2^9)$ 内，最小步长为 $\mathrm{ULP}_{\mathrm{BF16}}(256) = 2^{8-7} = \mathbf{2.0}$；
   - 精确值（`float32`）：减去 `256.8` 后得 $p_{\mathrm{true}} = \frac{1}{1 + 63 e^{-0.8}} = \frac{1}{1 + 63 \times 0.44933} \approx \mathbf{0.03412}$；
   - 舍入值（`bfloat16`）：`256.8` 距 `256.0` 为 `0.8 < 1.0`，直接舍入为 `256.0`，64 个专家 logits 完全相等，$p_{\mathrm{bf16}} = \frac{1}{64} = \mathbf{0.01563}$；
   - 相对误差高达 $\frac{0.03412 - 0.01563}{0.03412} \approx \mathbf{54.2\%}$！修复措施：Router 强制使用 `float32` 计算，并开启 `Z-loss` 将 logits 锚定在零附近。
2. **跨请求非确定性排障**：
   - **根因**：服务底层若采用传统固定 `capacity_factor` 的分批矩阵乘（Batched MatMul），专家容量槽位是在 **整个并发批处理 Batch** 内统一分配的；高并发时段其他用户的请求会抢占热门专家的槽位，触发对本请求部分 token 的静默 **Token Dropping**，从而改变隐状态与输出；
   - **修复方案**：将专家执行内核替换为 **MegaBlocks 块稀疏矩阵乘 / Grouped GEMM（Dropless MoE）**，移除静态容量上限与 Token Dropping，同时可配合确定性归约顺序进一步压低浮点非结合律扰动。
{% enddetails %}
