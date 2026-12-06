本讲由 Tatsunori Hashimoto 主讲，围绕大语言模型（LLM）在**长上下文推理效率**与**参数规模解耦**两大核心瓶颈下的现代架构演进展开，系统剖析从线性注意力（Linear Attention）、状态空间模型（Mamba-2 / Gated DeltaNet）、混合注意力（Hybrid Attention）、稀疏注意力（DSA），到稀疏混合专家模型（Mixture of Experts, MoE）、无辅助损失负载均衡（Auxiliary-Loss-Free Balancing）、MegaBlocks 无丢弃稀疏矩阵乘，以及 DeepSeek-V2/V3 核心组件 **MLA（Multi-head Latent Attention）** 与 **MTP（Multi-Token Prediction）** 的全栈设计。以下按原课程讲义逐页（Slide 01 至 Slide 60）完整呈现幻灯片原图与忠实中文精译。

## 第一部分：注意力机制替代方案与长上下文演进（Slide 01–13）

### Slide 01：课程标题与主题概览

![Slide 01](/assets/slides/lec04/slide-01.jpg)

**Lecture 4：注意力替代方案与混合专家模型（Attention Alternatives and Mixtures of Experts）**
- 课程：Stanford CS336
- 主讲人：Tatsu H（Tatsunori Hashimoto）

---

### Slide 02：长上下文下的注意力计算代价

![Slide 02](/assets/slides/lec04/slide-02.jpg)

**注意力替代方案（Attention alternatives）**：随着上下文窗口（Context Size）不断扩大，标准注意力的开销急剧上升……我们应如何控制这些开销？

- **左图（Evolution of LLM Context Window Sizes, 2018–2025）**：展示 2018 至 2025 年主流大模型上下文窗口长度的对数演进趋势（数据来源 Meibel AI）：
  - 早期模型停留在千级 token（GPT-1 约 512、GPT-2 1K、GPT-3 2K），2022–2023 年跃升至 16K–100K（GPT-3.5 16K、GPT-4-32K、Claude 1.2 100K、Claude 2.1 200K）。
  - 2024 年出现首个百万级上下文窗口（Gemini 1.5 Flash 1M、Gemini 1.5 Pro 2M），2025 年 Llama 4 (Scout) 进一步推进至首个 10M+（千万级）上下文窗口。
- **右图（Attention vs Feed-forward 耗时随序列长度变化）**：展示单步/前向耗时（ms）随序列长度（Sequence length，0 至 16,000）的增长曲线：
  - **前馈网络（Feed-forward，蓝色区域）**计算量与序列长度 $n$ 成**线性**关系；
  - **注意力层（Attention，橙色区域）**随序列长度呈**平方级（$O(n^2)$）**膨胀，在 $n = 15,000$ 附近占据超过 70% 的总耗时，成为长序列场景下的绝对瓶颈。
- 参考链接：`https://www.meibel.ai/post/understanding-the-impact-of-increasing-llm-context-windows`

---

### Slide 03：控制注意力开销的“基础工具箱”

![Slide 03](/assets/slides/lec04/slide-03.jpg)

**“基础”工具箱（The 'basic' toolkit）**：在常规 Transformer 优化中，主要有两类直观且通用的降本手段：

1. **结合局部注意力与全局注意力（Combine local + global attention）**：
   - **左上图（Sparse Transformer，Child et al.）**：对比标准稠密因果注意力（a，下三角全矩阵）与两类稀疏注意力模式——（b）**跨步稀疏（Strided）**与（c）**固定块稀疏（Fixed）**，每个 token 只关注局部窗口与特定跨步/锚点位置。
   - **左下图（现代交错架构示例，如 Gemma 2/3）**：堆叠多层**局部滑动窗口注意力（Local / Sliding Window Attention）**与少量**全局注意力（Global Attention）**层（最后一层始终为全局注意力），并配合 **GQA**（例如每 8 个 Query 共享 1 组 Key/Value，8 Queries per Key）以及局部/全局层的 **p-RoPE**（部分旋转位置编码）与维度调整来压缩 KV Cache 与长程计算量。
2. **系统工程优化（Systems engineering）**：
   - **右图（A100 80GB SXM4 上 Attention 前向+反向速度对比）**：横轴为序列长度（512 至 16k），纵轴为有效算力吞吐（TFLOPs/s）。原生 PyTorch 在 512–8k 仅 36–46 TFLOPs/s 并在 16k 触发 OOM；通过算子融合与共享内存分块的 IO-Aware 工程优化，**FlashAttention** 达到 91–110 TFLOPs/s，而经过线程块调度与寄存器优化的 **FlashAttention-2** 在 16k 下仍可达到 **176 TFLOPs/s**。
3. **核心发问**：但如果我们想要更激进、潜在收益更大的复杂度突破呢？

---

### Slide 04：线性注意力（Linear Attention）的矩阵结合律魔法

![Slide 04](/assets/slides/lec04/slide-04.jpg)

**线性注意力（Linear attention）**：考虑标准注意力运算，设 $Q \in \mathbb{R}^{n \times d_k}$，$K \in \mathbb{R}^{n \times d_k}$，$V \in \mathbb{R}^{n \times d_v}$：

$$
\mathrm{Attn}(Q, K, V) = \rho(Q K^\top) V
$$

由于必须显式计算 $Q K^\top \in \mathbb{R}^{n \times n}$，该操作具有 $O(n^2 d_k)$ 的平方级复杂度。当归一化/激活函数 $\rho$ 取恒等映射（或可分解核函数）时，能否做得更好？利用矩阵乘法的结合律改变运算顺序：

$$
(Q K^\top) V = Q (K^\top V)
$$

这一看似“极其朴素”的代数重排却有着惊人的意义：计算复杂度从平方级的 $2 n^2 d_k + 2 n^2 d_v$（PPT 记为 $n^2 d_k + n^2 d_v$ 量级）降为与序列长度 $n$ 成正比的 **$2 n d_v d_k$**！
- 先计算 $K^\top V \in \mathbb{R}^{d_k \times d_v}$（耗时 $O(n d_k d_v)$），再左乘 $Q \in \mathbb{R}^{n \times d_k}$（耗时 $O(n d_k d_v)$），完全消除了 $n \times n$ 注意力矩阵的物化开销。
- 参考文献：`[Shen et al. 2018, Katharopoulos 2020 提出核函数版本 $\phi(Q)(\phi(K)^\top V)$；同时与 Fast Weight Programmers（快速权重程序员）存在深刻联系]`。

---

### Slide 05：线性注意力的循环（RNN）等价形式与训练-推理二象性

![Slide 05](/assets/slides/lec04/slide-05.jpg)

**线性注意力的循环形式（Recurrent form of linear attention）**：回顾纯线性注意力中的结合律重排 $(Q K^\top) V = Q (K^\top V)$。在自回归因果掩码下，第 $t$ 步只需累加截至当前步的键值外积，这使得它具有完全等价的循环神经网络（RNN）递推形式：

$$
S_t = S_{t-1} + k_t v_t^\top \quad \text{且} \quad y_t = q_t^\top S_t
$$

（注：当 $k_t \in \mathbb{R}^{d_k}, v_t \in \mathbb{R}^{d_v}$ 时，隐状态 $S_t \in \mathbb{R}^{d_k \times d_v}$ 是一个固定大小的矩阵状态，大小与序列长度 $t$ 无关。）

- **“二象性（Duality）”红利**：
  1. **训练高效**：可以使用并行的块矩阵/平方形式（Parallel / Chunkwise / Quadratic form）充分利用 GPU Tensor Core 并行训练；
  2. **推理高效**：在自回归解码阶段切换为串行的线性时间循环形式（Serial, linear form），每步计算复杂度与显存占用均为 $O(1)$（只需维护固定尺寸状态 $S_t$，无需随上下文增长的 KV Cache）。
- **脚注补充**：如果对历史状态 $S_{t-1}$ 乘以固定衰减系数 $\gamma$（即 $S_t = \gamma S_{t-1} + k_t v_t^\top$），便得到了 **RetNet** 的核心形式。

---

### Slide 06：Minimax M1 与 7:1 混合线性注意力实践

![Slide 06](/assets/slides/lec04/slide-06.jpg)

**Minimax M1**：Minimax M1（以及此前的 minimax-text-01）采用了 **7 比 1 的混合注意力架构（7-to-1 hybrid）**——每 7 层线性注意力（Lightning Attention）搭配 1 层全量 Softmax 注意力。整体表现（普遍）非常强劲，并在生成长度扩展时展现出近似线性的计算复杂度增长。

- **左图（Benchmark 柱状图对比）**：在 AIME 2024（86.0）、LiveCodeBench（65.0）、SWE-bench Verified（56.0）、TAU-bench（62.8）、MRCR 4-needle（73.4）等推理与长上下文基准上，红柱 MiniMax-M1 与闭源前沿模型（o3、Gemini-2.5 Pro、Claude 4 Opus）及开源旗舰（DeepSeek-R1、Qwen3-235B-A22B）具备高度竞争力。
- **右中图（FLOPs vs Generation Length）**：当生成长度从 0 延展至 128K 时，DeepSeek R1（绿线）与 Qwen3-235B-A22B（橙线）的 FLOPs 呈陡峭的二次增长（分别达约 $7\times 10^{16}$ 与 $4.5\times 10^{16}$），而 **MiniMax-M1（红线）几乎呈线性缓慢上升**（128K 时仅约 $1.7\times 10^{16}$ FLOPs）。
- **下表（Softmax vs Hybrid-lightning 消融对比）**：在 BBH（28.2→32.2）、DROP（27.4→29.0）、MMLU（49.3→49.5）、MATH（4.6→6.8）、ARC-C（46.4→47.4）、WG（65.6→67.5）上 Hybrid-lightning 多数超越纯 Softmax 基线，仅 CMMLU（47.3→46.0）与 GSM8k（18.8→18.5）略低。
- **右图（架构图）**：$M\times$ 层为 `Lightning Attention + MoE`（Q/K/V 经 SiLU，搭配数据无关衰减与输出门控 G 的 Sigmoid 乘积及 RMSNorm），后接 $1\times$ 层 `Softmax Attention + MoE`。

---

### Slide 07：从线性注意力到 Mamba-2（状态空间对偶）

![Slide 07](/assets/slides/lec04/slide-07.jpg)

**从线性注意力到 Mamba-2（From linear attention to Mamba-2）**：让我们对线性注意力做一点推广，引入**随位置/输入变化的状态衰减权重（per-position weights）**：

- **标准线性注意力**：

$$
S_t = S_{t-1} + k_t v_t^\top \quad \text{且} \quad y_t = q_t^\top S_t
$$

- **Mamba-2（Structured State Space Duality, SSD）**：

$$
S_t = \gamma_t S_{t-1} + k_t v_t^\top \quad \text{且} \quad y_t = q_t^\top S_t + v_t^\top D, \quad \text{其中 } \gamma_t = f(x_t)
$$

- **核心直觉**：Mamba-2 论文中有大量关于结构化半可分矩阵（Semiseparable Matrix）的理论推导，但从工程机制上看，本质是通过依赖当前输入 $x_t$ 的**标量遗忘门控 $\gamma_t = f(x_t)$**（以及残差直连项 $v_t^\top D$），让线性注意力获得更强的表达能力——**“门控机制（Gating）总是有效的！”**
- **保持二象性**：由于 $\gamma_t$ 仅依赖局部输入 $x_t$ 而不依赖历史隐状态，因此依然可以在训练阶段**并行计算所有 $\gamma_t$**，再应用块内并行/块间递推的二象性算法高速训练。
- **底部架构图**：对比了 Mamba-1 串行扫描块（Sequential Mamba Block）与 Mamba-2 并行投影块（Parallel Mamba Block）——Mamba-2 将 $A(\gamma_t), X(v_t), B(k_t), C(q_t)$ 的线性投影全部合并为单步并行输入投影，并在 SSM 后引入归一化层 `N` 与门控分支相乘，大幅提升了张量并行与硬件利用率。

---

### Slide 08：Nemotron 3 — Mamba-Attention-MoE 混合架构

![Slide 08](/assets/slides/lec04/slide-08.jpg)

**Nemotron 3**：采用 **Mamba-Attention 混合架构（约 3:1 比例）**，在同等规模模型中取得了可比（甚至更优）的精度与显著的吞吐优势。

- **Figure 1（Nemotron-3-Nano-30B-A3B 架构图）**：模型由交错排列的 **Mamba-2 层 + MoE 层** 构成主体，其间仅插入极少数全自注意力（Attention）层：具体排布为 `[Mamba-2 -> MoE -> Mamba-2 -> MoE -> Mamba-2 -> Attention -> MoE] × 5` + `[Mamba-2 -> MoE] × 3` + `[Mamba-2 -> Attention -> MoE] × 1` + `[Mamba-2 -> MoE] × 4`。
- **Figure 2（精度与吞吐基准对比）**：在 Arena-Hard-v2、AIME25、IFBench、$\tau^2$-Bench、SWE-Bench、LCB v6 与超长上下文 RULER @ 1M 上，Nemotron-3-Nano-30B-A3B（绿柱）在多项推理与长程任务（如 RULER @ 1M 达 86.3%）显著优于同量级的 Qwen3-30B-A3B-Thinking-2507（蓝柱，77.5%）与 GPT-OSS-20B-A4B（灰柱）；同时在右侧 **Throughput（ISL/OSL 8k/16k 相对吞吐）**测试中，Nemotron 3 达到 **3.3×**（对比 Qwen3-30B-A3B 为 1.0×、GPT-OSS-20B 为 1.5×），体现出线性状态层在长解码吞吐上的巨大红利。

---

### Slide 09：Gated DeltaNet（门控增量网络）及其变体

![Slide 09](/assets/slides/lec04/slide-09.jpg)

**Gated DeltaNet 及同类方法（Gated delta net and friends）**：让我们将状态更新规则进一步推广——**同时对输入写入进行门控，并按当前 Key 的方向选择性擦除旧状态**。

- **对比 Mamba-2**：

$$
S_t = \gamma_t S_{t-1} + k_t v_t^\top \quad \text{且} \quad y_t = q_t^\top S_t + v_t^\top D, \quad \gamma_t = f(x_t)
$$

- **Gated DeltaNet（门控 Delta 规则）**：

$$
S_t = \gamma_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top \quad \text{且} \quad y_t = q_t^\top S_t, \quad \text{其中 } \gamma_t = f(x_t),\; \beta_t = f(x_t)
$$

- **两大核心机制解析**：
  1. **无操作写入门控（No-op input gate）**：引入步长门控 $\beta_t \in [0, 1]$。当 $\beta_t = 0$ 时，更新退化为 $S_t = \gamma_t S_{t-1}$，允许模型忽略当前无关 token（不修改关联记忆）；
  2. **定向状态擦除（Selective erasure along $k_t$）**：乘子 $(I - \beta_t k_t k_t^\top)$ 是一个 Householder 风格的局部投影/衰减算子，专门沿着当前键向量 $k_t$ 的方向精确擦除旧的记忆分量（等价于对关联记忆矩阵 $S_{t-1}$ 执行一步在线梯度下降以拟合目标映射 $S^\top k_t \approx v_t$，即 $S_t = \gamma_t S_{t-1} - \gamma_t \beta_t k_t (k_t^\top S_{t-1}) + \beta_t k_t v_t^\top$）。
- **理论联系**：这种把状态更新视为“一步在线线性回归/梯度下降”的视角，与**快速权重程序员（Fast Weight Programmers, FWP）**及**测试时训练（Test-Time Training, TTT）**思想一脉相承。

---

### Slide 10：Qwen 3.5 / Qwen Next — 3:1 GDN 与 Attention 混合架构

![Slide 10](/assets/slides/lec04/slide-10.jpg)

**Qwen 3.5 / Qwen Next**：最新的 Qwen 系列采用了 **3:1 的 Gated DeltaNet（GDN）与全注意力混合架构**，再次以优秀的推理吞吐特性实现了颇具竞争力的模型效果。

- **左图（Qwen3-Next 混合层结构）**：
  - 下方 **3× 模块**：`Zero-Centered RMSNorm -> Gated DeltaNet -> MoE`，其中 GDN 对 $q, k$ 经过一维卷积（Conv）与 $L_2$ 归一化，由输入投影生成衰减参数 $\alpha$ 与写入门控 $\beta$ 送入 **Gated Delta Rule**，输出经 Zero-Centered RMSNorm 后与 SiLU 输出门控相乘；
  - 上方 **1× 模块**：`Zero-Centered RMSNorm -> Gated Attention -> MoE`，在标准 Scaled Dot Product Attention 中采用 **Partial RoPE**（部分维度旋转编码）并在输出端引入 **Sigmoid Output Gate**。
- **中图（性能基准柱状图）**：Qwen3-Next-80B-A3B-Thinking（红柱）在 SuperGPQA（60.8）、AIME25（87.8）、LiveCodeBench v6（68.7）、Arena-Hard v2（63.2）、LiveBench（76.6）等榜单上全面超越 Gemini-2.5-Flash-Thinking、Qwen3-32B-Thinking 及 Qwen3-30B-A3B-Thinking-2507。
- **右图（Decode Throughput vs Context Length 归一化解码吞吐）**：以 Qwen3-32B（灰虚线=1）为基准，在 4K 至 128K 上下文长度下，普通 MoE 模型 Qwen3-30B-A3B（绿虚线）维持约 3× 相对吞吐；而 **Qwen3-Next-80B-A3B（紫线）由于 75% 的层被替换为固定状态大小的 GDN，其相对解码吞吐随上下文增长持续飙升，在 32K 达 ~10×，在 128K 突破 11×**！

---

### Slide 11：混合线性注意力的系统化消融分析（Hybrid Performance）

![Slide 11](/assets/slides/lec04/slide-11.jpg)

**混合架构性能（Hybrid performance）**：目前学术界和工业界关于混合比例的严格控制变量消融实验还不够多，但已有研究提供了**低全注意力占比下仍能保持极低损失与高召回率**的有力证据。

- **左上引用论文**：ByteDance Seed & UC Santa Cruz 团队论文《*A Systematic Analysis of Hybrid Linear Attention*》（Wang et al.）。
- **右上表格（线性注意力与 RNN 状态更新规则分类对比）**：
  - **经典向量隐状态 RNN**：HGRN（$h_t = \alpha_t \odot h_{t-1} + (1-\alpha_t)\odot v_t$）、Hawk (RG-LRU)。
  - **基于外积的矩阵隐状态**：RetNet/Lightning（标量常衰减 $\gamma S_{t-1} + v_t k_t^\top$）、GLA（门控线性注意力 $S_{t-1}\odot(1\alpha_t^\top) + v_t k_t^\top$）、Mamba-2（输入依赖标量衰减 $\gamma_t S_{t-1} + v_t k_t^\top$）、RWKV-6、HGRN-2/MetaLA。
  - **Delta 规则 / 受控遗忘家族**：DeltaNet（$S_t = S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$）、Gated DeltaNet（$S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$）。
- **左下 Figure 4（RULER 子任务准确率 vs 混合比例）**与**右下（Average Recall vs Ratio 3-1 到 pure）**：
  - 在 Single-Key、Multi-Key、QA、CWE & FWE 等精确检索/召回（Recall）任务上，纯线性注意力（`pure`）由于固定尺寸矩阵状态的容量瓶颈，召回率会明显跌落（如曲线右端骤降至 ~0.15–0.20）；
  - 但只要保留 **3:1 或 6:1** 的小比例全注意力层（`GatedDeltaNet` 紫线表现最佳），模型在 RULER 上的平均召回率即可**追平甚至略微超越纯 Transformer 基线（虚线 ~0.42）**！

---

### Slide 12：混合架构之外的另一条路径 — 稀疏自适应（DSA）

![Slide 12](/assets/slides/lec04/slide-12.jpg)

**混合架构的替代方案：稀疏自适应（Alternative to hybrids: sparse adaptation）**：与其把部分层替换成线性状态模型，不如在注意力层**不关注所有历史 token，而是执行细粒度稀疏注意力（DeepSeek Sparse Attention, DSA）**。

- **原文框精译（DSA 原型设计）**：DSA 原型主要由两个核心组件构成——**闪电索引器（Lightning Indexer）**与**细粒度 token 选择机制（Fine-grained Token Selection Mechanism）**：
  1. **闪电索引器**：计算当前查询 token $h_t \in \mathbb{R}^d$ 与任意前置历史 token $h_s \in \mathbb{R}^d$ 之间的索引打分 $I_{t,s}$，用于决定哪些历史 token 应当被选中：

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \mathrm{ReLU}\left(q_{t,j}^I \cdot k_s^I\right)
$$

     其中 $H^I$ 为索引器头数；$q_{t,j}^I \in \mathbb{R}^{d^I}$ 与权重 $w_{t,j}^I \in \mathbb{R}$ 由 $h_t$ 投影得到，$k_s^I \in \mathbb{R}^{d^I}$ 由 $h_s$ 投影得到。作者选用 **ReLU** 作为激活函数以最大化硬件吞吐，且索引器头数极少、维度极小并可直接以 **FP8** 精度执行，因此计算开销微乎其微。
  2. **细粒度 token 选择机制**：根据打分 $\{I_{t,s}\}$ 仅检索出 Top-$k$ 个最高分对应的压缩键值条目 $\{c_s\}$，再与 $h_t$ 执行注意力计算：

$$
u_t = \mathrm{Attn}\left(h_t,\; \{c_s \mid I_{t,s} \in \mathrm{Top}\text{-}k(I_{t,:})\}\right)
$$

- **工程亮点**：
  - 索引器可以做到**极其轻量**，带来显著的推理与长文本加速收益；
  - 支持在稠密短上下文预训练模型完成后进行**“事后（post hoc）”稀疏适配与继续训练**，无需从头重训基座模型。

---

### Slide 13：DSA 实战成绩 — DeepSeek-V3.2 与 GLM-5

![Slide 13](/assets/slides/lec04/slide-13.jpg)

**DSA — DeepSeek Sparse Attention 在 DeepSeek-V3.2 与 GLM-5 中的应用**：

- **左上图（DeepSeek-V3.2 推理与 Agent 能力对比）**：DeepSeek-V3.2-Speciale / Thinking 在 AIME 2025（96.0%）、HMMT 2025（99.2%）、HLE（30.6%）、Codeforces（2701 分）、SWE Verified（73.1%）、Terminal Bench 2.0（46.4%）、$\tau^2$-Bench（80.3%）等任务上与 GPT-5-High、Claude-4.5-Sonnet、Gemini-3.0-Pro 正面齐平甚至领先。
- **右上图（GLM-5 vs 前沿闭源/开源模型）**：集成类似稀疏注意力机制的 GLM-5 在 Humanity's Last Exam（50.4%）、SWE-bench Verified（77.8%）、SWE-bench Multilingual（73.3%）、Terminal-Bench 2.0（56.2%）、BrowseComp（75.9%）、MCP-Atlas（67.8%）、$\tau^2$-Bench（89.7%）等基准中名列前茅。
- **左下图（每百万 Token 推理成本随上下文位置 0K→128K 的变化）**：对比未启用 DSA 的 `DeepSeek-V3.1-Terminus`（蓝线）与启用 DSA 的 `DeepSeek-V3.2`（橙线）：
  - **（a）Prefilling 预填充阶段**：V3.1 成本从 \$0.06 线性攀升至约 \$0.67/M tokens（因总计算量 $O(n^2)$ 导致单 token 平均成本 $O(n)$），而 **V3.2 在 128K 时降至不足 \$0.20/M tokens**；
  - **（b）Decoding 解码阶段**：V3.1 成本从 \$0.15 飙升至约 \$2.15/M tokens，而 **V3.2 被压平在约 \$0.25/M tokens 以下**（成本降幅近 8–9 倍！）。
- **右下 Table 6（GLM-4.7-Flash 启用 DSA 的 RULER 长文本消融）**：
  - 仅冻结基座、对索引器进行 warmup 训练（`+ DSA warmup`）在 128K 处精度略有下降（79.21→71.35）；
  - 在 150B tokens 上联合微调基座与 DSA 索引器（`+ DSA`）后，4K–128K 全区间基本无损恢复（128K 达 78.86 vs 原生稠密 79.21，且 16K/32K/64K 甚至反超）。

---

## 第二部分：稀疏混合专家模型（MoE）的动机、路由与训练（Slide 14–43）

### Slide 14：混合专家模型（Mixture of Experts, MoE）全景生态

![Slide 14](/assets/slides/lec04/slide-14.jpg)

**混合专家模型（Mixture of experts）**：近年来最前沿的闭源与开源大语言模型几乎普遍转向了 MoE 架构，标志性节点包括：
- **GPT-4（传闻，GPT-MoE-1.8T）**：早期曲线图左上角流传的万亿级稀疏模型节点。
- **Mistral AI（Mixtral-8x7B）**：以经典磁力链接（magnet link）形式开源引爆社区的 8 专家 Top-2 MoE 模型。
- **xAI Grok（Grok-1）**：开源 314B 总参数量的 MoE 模型。
- **DeepSeek 系列（DeepSeekMoE & DeepSeek-V3 Technical Report）**：提出细粒度专家切分与共享专家隔离，并在 V3 推向 671B 规模。
- **Meta Llama 4（Llama 4 Behemoth / Maverick / Scout）**：Meta 旗舰多模态模型全面采用 MoE（如 Maverick 总参 400B、激活 17B、128 专家）。
- **AI2 OLMoE（Open Mixture-of-Experts Language Models）**：全开源训练细节、代码与消融报告的标杆工作。

---

### Slide 15：什么是 MoE？

![Slide 15](/assets/slides/lec04/slide-15.jpg)

**什么是 MoE（What's a MoE?）**：将 Transformer 块中庞大的单一前馈网络（FFN / MLP），替换为**多个并行的前馈网络（专家，Experts）外加一个轻量级选择器层（路由器，Selector / Router）**。

- **核心特性**：你可以在**不增加单 token 浮点计算量（FLOPs）的前提下，大幅增加模型的总参数量（# experts）**！
- **架构图对比 `[Fedus et al. 2022]`**：
  - **左（Dense Model 稠密模型）**：在 `Self-Attention -> Add + Normalize` 之后，输入序列中的每个 token（如 $x_1$ `"The"` 与 $x_2$ `"Dog"`）都必须经过**完全相同**的巨大 FFN 层参数。
  - **右（Sparse Model 稀疏 MoE 模型）**：FFN 层被拆分为多个独立的专家子网络（`FFN 1, FFN 2, FFN 3, FFN 4`）。对于每个 token，路由器动态选择其中少数几个专家激活（图中 `"The"` 路由至 `FFN 2`，`"Dog"` 路由至 `FFN 1`），其余专家权重不参与该 token 的前向与反向计算，从而解耦了“总容量（Total Parameters）”与“单次计算成本（Active FLOPs）”。

---

### Slide 16：为什么 MoE 越来越流行？（原因一：同等 FLOPs 下更多参数效果更好）

![Slide 16](/assets/slides/lec04/slide-16.jpg)

**为什么 MoE 越来越流行？——同算力下参数越多性能越强（Same FLOP, more param does better）** `[Fedus et al. 2022]`：

- **左图（Test Loss vs Sparse Model Parameters）**：保持每个 token 激活的计算量（FLOPs）完全恒定，仅将专家数量从 1 个（`1e`）指数级扩增至 256 个（`256e`，总参数量跨越 $3\times 10^8$ 到 $>10^{10}$），模型在测试集上的交叉熵损失（Test Loss）随专家数增加呈现出稳定且显著的单调下降（从 6.0 降至约 4.85）。
- **右图（Switch-Base 系列 vs T5-Base 稠密模型训练曲线）**：横轴为训练步数（Training Step，0 至 $4.5\times 10^5$），纵轴为负对数困惑度（Neg Log Perplexity，越高越好）。拥有同等单步 FLOPs 的 Switch-Base-16e/32e/64e/128e 模型，在整个训练周期内全面大幅碾压稠密基线 T5-Base，且专家数越多收敛上限越高。

---

### Slide 17：为什么 MoE 越来越流行？（原因二：训练收敛速度更快）

![Slide 17](/assets/slides/lec04/slide-17.jpg)

**为什么 MoE 越来越流行？——更快的训练收敛速度（Faster to train MoEs）**：

- **左图（Switch Transformer vs T5-Base 挂钟时间对比）**：横轴为训练耗时（Training Time），达到相同的负对数困惑度（约 -1.53）时，Switch-Base（64e / 128e）仅需约 50 单位时间，而稠密 T5-Base 需要约 350 单位时间——实现了高达 **7× 的训练加速（7x Speedup）**。
- **右图（OLMoE 受控对比实验，Figure 4：MoE vs. Dense）**：在 128 张 H100 GPU 上使用完全一致的数据与超参配置，对比一个 **1.3B 稠密模型**与一个 **1.3B 激活参数 / 6.9B 总参数的 MoE 模型**：
  - 上排（按训练 Tokens 数 10B–130B 衡量）：MoE 在 Training Loss、Validation Loss (C4) 与 HellaSwag 上均大幅领先，达到相同 HellaSwag 精度所需的 **FLOPs 与 Token 数减少约 3×（~3x less FLOPs or tokens）**；
  - 下排（按实际墙钟训练时间 Training time 1–7 小时衡量）：尽管 MoE 存在额外的路由与跨卡通信开销，达到相同 HellaSwag 精度依然**快约 2×（~2x faster）**！

---

### Slide 18：为什么 MoE 越来越流行？（原因三：与同等激活规模的稠密模型极具竞争力）

![Slide 18](/assets/slides/lec04/slide-18.jpg)

**为什么 MoE 越来越流行？——相对稠密模型具备极高性价比（Highly competitive vs dense equivalents）**：

- **图表（Performance MMLU vs Activated Parameters in Billions）**：横轴为**激活参数量（十亿，Activated Parameters）**——即直接决定单次推理计算量（FLOPs）的规模，纵轴为 MMLU 得分：
  - 稠密模型家族（LLaMA 1/2/3、Qwen1.5、Command R）的提升严重依赖推高激活参数（如 LLaMA 3 70B 需激活全部 70B 参数才能达到近 80 分）；
  - 而稀疏 MoE 模型处于明显的**帕累托前沿左上角**：**DeepSeek-V2（红星）仅激活 21B 参数**即可取得接近 79 分的 MMLU 成绩，与激活 70B 参数的 LLaMA 3 70B 和激活 39B 参数的 Mixtral 8x22B 处于同一梯队，远超同为 ~20–35B 激活参数量的稠密模型（如 LLaMA 2 34B 约 62 分、Qwen1.5 32B 约 73 分）。

---

### Slide 19：为什么 MoE 越来越流行？（原因四：天然适配多设备并行分布）

![Slide 19](/assets/slides/lec04/slide-19.jpg)

**为什么 MoE 越来越流行？——易于跨多设备并行扩展（Parallelizable to many devices）**：

- **架构图（MoE Transformer Encoder with device placement）**：
  - 当模型参数量扩大到单卡无法容纳时，MoE 提供了一种极其自然的并行维度——**专家并行（Expert Parallelism, EP）**。
  - 如图右侧所示，集群中的每张加速卡（Device 1 ... Device $E$）分别处理不同的输入分片（`shard 1 ... shard E`），执行各自本地的 Attention 层（数据并行，权重复制）。
  - 进入 MoE 层时，各设备上的本地门控（Gating）计算路由去向，通过一次 **`All-to-All Dispatch`** 集合通信将 token 激活值按目标专家发送至对应设备（例如 `FFN_1` 驻留在 Device 1，`FFN_E` 驻留在 Device $E$）；专家计算完成后，再通过一次 **`All-to-All Combine`** 将结果传回原设备并做加权求和与残差连接。因此，多卡集群的总显存天然用于承载海量异构专家参数。

---

### Slide 20：欧美团队的 MoE 代表成果

![Slide 20](/assets/slides/lec04/slide-20.jpg)

**来自欧美团队的 MoE 成果（Some MoE results – from the west）**：当前性能最顶尖的开源模型绝大多数都是 MoE，而且推理速度非常快。

- **左表（Llama 4 Maverick 对比表）**：对比 Llama 4 Maverick（MoE，17B 激活 / 400B 总参 / 128 专家）、Gemini 2.0 Flash、DeepSeek v3.1 与 GPT-4o：
  - **推理成本（每百万混合 token 成本）**：Llama 4 Maverick 仅 **\$0.19–\$0.49**，DeepSeek v3.1 为 **\$0.48**，Gemini 2.0 Flash 为 **\$0.17**，而推测为大模型体量的 GPT-4o 高达 **\$4.38**（贵一个数量级）。
  - **多模态与推理基准**：Maverick 在 MMMU（73.4）、MathVista（73.7）、ChartQA（90.0）、DocVQA（94.4）、GPQA Diamond（69.8）表现突出；DeepSeek v3.1 在 LiveCodeBench（45.8/49.2）与 MMLU Pro（81.2）领先。
- **右图（Humanity's Last Exam, HLE 基准）**：展示 OpenAI 开源推理 MoE 模型 `gpt-oss-120b`（带工具 19%、不带工具 14.9%）与 `gpt-oss-20b`（17.3% / 10.9%）对比 `o3`（24.9%）与 `o4-mini`（17.7%）的表现。

---

### Slide 21：中国团队早期的中小规模 MoE 探索 — Qwen

![Slide 21](/assets/slides/lec04/slide-21.jpg)

**来自中国团队的早期 MoE 成果 — Qwen（Earlier MoE results from Chinese groups – Qwen）**：中国大模型公司也在较小激活参数量区间开展了大量卓有成效的 MoE 工作。

- **左表（基准测试得分）与右表（总参数量 vs 激活参数量，单位 B）**：
  - **Mistral-7B（稠密）**：7.2B 总参 / 7.2B 激活，MMLU 64.1，GSM8K 47.5，HumanEval 27.4，MT-Bench 7.60。
  - **Qwen1.5-7B（稠密）**：7.7B 总参 / 7.7B 激活，MMLU 61.0，GSM8K 62.5，HumanEval 36.0，MT-Bench 7.60。
  - **Gemma-7B（稠密）**：8.5B 总参 / 7.8B 激活，MMLU 64.6，GSM8K 50.9，HumanEval 32.3。
  - **DeepSeekMoE 16B**：16.4B 总参 / **仅 2.8B 激活**，MMLU 45.0，GSM8K 18.8，HumanEval 26.8，MT-Bench 6.93。
  - **Qwen1.5-MoE-A2.7B**：14.3B 总参 / **仅 2.7B 激活**，在激活计算量不足 7B 稠密模型 40% 的情况下，取得了 **MMLU 62.5、GSM8K 61.5、HumanEval 34.2、MT-Bench 7.17** 的亮眼成绩，全面接近 7B 稠密模型水平。

---

### Slide 22：中国团队早期的 MoE 消融研究 — DeepSeek

![Slide 22](/assets/slides/lec04/slide-22.jpg)

**来自中国团队的早期 MoE 成果 — DeepSeek（Earlier MoE results from Chinese groups - DeepSeek）**：早期工作中也包含非常扎实的受控消融实验，系统验证了 MoE 相较同算力稠密模型的普适优势。

- **严格受控消融表（Dense vs Hash Layer vs Switch）**：三者均采用 **0.2B 激活参数量**、完全相同的 **每 2K tokens 2.9T FLOPs** 与 **100B 训练 tokens**（Hash Layer 与 Switch 总参数量为 2.0B，是 Dense 0.2B 的 10 倍）：
  - **Pile 验证集 Loss**：Dense `2.060` → Hash Layer `1.932` → Switch `1.881`（越低越好）；
  - **常识推理与阅读理解**：HellaSwag 从 `38.8` 大幅跃升至 `49.1`（+10.3%），PIQA `66.8→70.5`，ARC-easy `41.0→45.9`，ARC-challenge `26.0→30.2`，RACE-middle `38.8→43.6`；
  - **代码与知识问答**：HumanEval 从 `0.0→2.4`，TriviaQA（5-shot EM）从 `4.9→8.9`（近翻倍），NaturalQuestions 从 `1.4→2.5`。学习型路由（Switch）全面超越随机哈希路由（Hash Layer）与稠密基线。

---

### Slide 23：近期 MoE 巅峰成果 — DeepSeek-V3

![Slide 23](/assets/slides/lec04/slide-23.jpg)

**近期 MoE 成果 — DeepSeek-V3（Recent MoE results – DeepSeek v3）**：

- **图表展示 DeepSeek-V3（蓝斜纹柱，总参 671B / 激活 37B MoE）在六大权威基准上对比 DeepSeek-V2.5、Qwen2.5-72B-Inst、Llama-3.1-405B-Inst、GPT-4o-0513 与 Claude-3.5-Sonnet-1022**：
  - **MMLU-Pro (EM)**：`75.9%`（紧随 Claude-3.5-Sonnet 的 78.0%，超越 Llama-3.1-405B 的 73.3% 与 GPT-4o 的 72.6%）；
  - **GPQA-Diamond (Pass@1)**：`59.1%`（超越所有开源及 GPT-4o，仅次于 Claude 的 65.0%）；
  - **MATH 500 (EM)**：**`90.2%`**（大幅领先 Qwen2.5-72B 的 80.0% 与 Claude 的 78.3%）；
  - **AIME 2024 (Pass@1)**：**`39.2%`**（遥遥领先第二名 23.3% 与 GPT-4o 的 9.3%）；
  - **Codeforces (Percentile)**：**`51.6%`**（超越所有对比模型）；
  - **SWE-bench Verified (Resolved)**：`42.0%`（仅次于 Claude-3.5-Sonnet 的 50.8%，高于 GPT-4o 的 38.8%）。

---

### Slide 24：为什么 MoE 直到近年才真正普及？（基础设施与稳定性门槛）

![Slide 24](/assets/slides/lec04/slide-24.jpg)

**为什么 MoE 之前没有更流行？（Why haven't MoEs been more popular?）**：

1. **基础设施复杂，且优势高度依赖多节点集群（Infrastructure is complex / advantages on multi node）** `[Fedus et al. 2022]`：
   - 论文引文精译：*“在宏观层面上，当拥有大量加速器（如 GPU/TPU）以承载稀疏化带来的海量额外参数时，稀疏性才具有显著价值。通常模型采用数据并行训练，不同机器处理不同的数据切片；如今这些机器可以同时各自托管一部分独特的模型参数（即专家）。因此，稀疏模型最适合**使用数据并行大规模训练**和/或**高吞吐多机部署**的场景——多台机器联合起来才装得下全部参数。”*（若在单机单卡内存受限场景，MoE 反而因巨额静态显存占用而丧失优势。）
2. **训练目标具有启发式色彩，且容易出现训练不稳定（Training objectives are somewhat heuristic and sometimes unstable）** `[Zoph et al. 2022]`：
   - 底部左右两图对比了 ST-MoE 训练损失曲线：左侧未稳定化训练的稀疏模型在约 14,000 步时发生剧烈 Loss 尖峰爆炸（飙升至 350 以上），而右侧经过稳定性工程修复后才能平稳收敛至 2.0 以下。

---

### Slide 25：MoE 的典型结构形态

![Slide 25](/assets/slides/lec04/slide-25.jpg)

**MoE 通常长什么样？（What MoEs generally look like）**：

- **左侧 — 常见做法：仅将 MLP/FFN 替换为 MoE 层（Typical: replace MLP with MoE layer）**：
  - 注意力层（Self-Attention）保持所有 token 共享且稠密计算，仅在随后的前馈网络位置引入稀疏路由的 `FFN 1 ... FFN 4`。绝大多数主流 MoE 模型（Switch、Mixtral、DeepSeek、Qwen-MoE、Llama 4）均采用此范式。
- **右侧 — 较少见探索：注意力头也采用 MoE（Less common: MoE for attention heads）** `[ModuleFormer, JetMoE]`：
  - 不仅对 MLP 层做稀疏路由（`MLP 1..4 + Router`），也对多头注意力层的不同注意力头或投影组（`Att 1..4 + Router`）执行条件路由。但因为注意力层的 KV Cache 管理与硬件张量形态在动态稀疏下更难优化，此方案目前尚未成为工业界主流。

---

### Slide 26：MoE 架构设计的三大核心可变维度

![Slide 26](/assets/slides/lec04/slide-26.jpg)

**MoE 的核心设计变体（MoE – what varies?）**：后续课程将围绕以下三个关键维度展开深入剖析：
1. **路由函数（Routing function）**：如何将 token 分配给专家（Token 选择专家 vs 专家选择 token vs 全局优化、Top-$k$ 门控细节等）；
2. **专家粒度与尺寸（Expert sizes）**：粗粒度少数大专家 vs 细粒度（Fine-grained）大量小专家 + 共享专家（Shared Experts）；
3. **训练目标与负载均衡（Training objectives）**：如何在离散不可微路由下优化，以及如何避免路由坍缩并维持硬件负载均衡。

---

### Slide 27：路由函数总览 — 三大路由范式

![Slide 27](/assets/slides/lec04/slide-27.jpg)

**路由函数总览（Routing function - overview）**：绝大多数路由算法最终都归结为某种形式的“选出前 $k$ 个（choose top $k$）” `[Fedus et al. 2022]`：

图中以行代表专家（E1–E5）、列代表 Token（T1–T3）的亲和度矩阵展示三类范式：
1. **Token 选择专家（Token chooses expert，按列取 Top-$K$）**：每个 token 独立从所有专家中选出分数最高的 $K$ 个专家（最主流范式）。缺点：可能出现多个 token 同时涌向同一个热门专家，导致负载不均甚至溢出丢弃（Token Dropping）。
2. **专家选择 Token（Expert chooses token，按行取 Top-$K$，即 Expert Choice）**：每个专家固定从当前批次中选择分数最高的 $K$ 个 token。优点：天然实现绝对完美的专家负载均衡，无需辅助均衡损失；缺点：不同 token 被选中的次数不均（某些重要 token 可能一次都未被选中，或自回归推理时因跨未来 token 破坏因果性而难以部署）。
3. **基于优化的全局路由（Global routing via optimization）**：将整个批次的 token-expert 匹配视为全局最优传输/线性指派问题统一求解分配方案。

---

### Slide 28：Token Choice vs Expert Choice 消融对比

![Slide 28](/assets/slides/lec04/slide-28.jpg)

**路由类型对比（Routing type）**：几乎所有现代 MoE 都采用标准的 **Token Choice Top-$k$** 路由。近期来自 OLMoE 等工作进行了严格消融：

- **四联图（TC 粉线 = Token Choice vs EC 蓝线 = Expert Choice，横轴 10B–200B Tokens）**：
  - **Training loss & Validation loss (C4)**：TC 的训练与验证损失全程显著低于 EC（尽管 TC 在训练中出现过一次短暂的尖峰毛刺但迅速恢复）；
  - **HellaSwag**：200B tokens 时 TC 接近 59%，明显高于 EC 的约 54%；
  - **MMLU Var**：TC 也整体略高于 EC。
- **工程结论**：除了在训练与下游评测上更强外，Expert Choice 在解码推理阶段无法提前看到后续 token 而存在根本性的因果泄漏/批大小耦合限制，因此工业界几乎清一色采用 Token Choice Top-$k$。

---

### Slide 29：常见路由变体详解 — Top-$k$ 与哈希路由

![Slide 29](/assets/slides/lec04/slide-29.jpg)

**常见路由变体详解（Common routing variants in detail）** `[Fedus et al. 2022]`：

1. **Top-$k$ 路由（Top-k）**：目前**绝大多数** MoE 模型采用的标准方案（如图顶部展示 Top-2 Routing：`"The"` 以 $p=0.65$ 路由至 FFN 1、$p=0.30$ 路由至 FFN 4；`"Dog"` 以 $p=0.80$ 路由至 FFN 3、$p=0.15$ 路由至 FFN 1，输出按概率加权相加）：
   - 各代表模型的激活专家数 $k$：
     - **Switch Transformer**（$k=1$）
     - **GShard**（$k=2$）、**Grok**（$k=2$）、**Mixtral**（$k=2$）
     - **Qwen**（$k=4$）、**DBRX**（$k=4$）
     - **DeepSeek**（$k=7$，注：V1 含 6 路由+2 共享、V2 6 路由+2 共享、V3 8 路由+1 共享）
2. **哈希路由（Hashing / Hash Routing）**：
   - 使用确定的静态哈希函数（如直接根据 token ID 取模或预定义映射）将 token 固定映射至某个专家（图中 `"The"` 固定进 FFN 2，`"Dog"` 固定进 FFN 4）。
   - 无需学习路由器权重且完全无门控参数开销，常作为验证路由学习有效性的**通用基线（Common baseline）**。

---

### Slide 30：其他历史与优化类路由方法

![Slide 30](/assets/slides/lec04/slide-30.jpg)

**其他路由方法（Other routing methods）** `[Fedus et al. 2022]`：

1. **使用强化学习学习路由（RL to learn routes）**：
   - 路由器将选路概率分布视为策略（Policy），通过 REINFORCE 策略梯度（$\mathrm{Loss} \mathrel{+}= -\log(p) \cdot R$）更新路由参数。
   - 最早见于 Bengio 等人 2013 年的早期探索，由于梯度方差过大、训练复杂，**目前已不常用**。
2. **求解匹配问题（Solve a matching problem / BASE Routing）**：
   - 路由器输出亲和度矩阵后，在批次内求解一个**线性指派（Linear assignment）**最大化问题（如 Clark et al. 2022 的 BASE Layers / S-BASE），在保证每个专家分配到等量 token 的同时最大化总亲和分。因引入额外组合优化求解开销且非因果批依赖，工业界较少采用。

---

### Slide 31：Top-$K$ 路由的数学细节

![Slide 31](/assets/slides/lec04/slide-31.jpg)

**Top-$K$ 路由详解（Top-K routing in detail）** `[Dai et al. 2024]`：绝大多数论文都在使用经典的 Top-$k$ 路由，其精确数学形式如下：

$$
\mathbf{h}_t^l = \sum_{i=1}^{N} \left( g_{i,t}\, \mathrm{FFN}_i(\mathbf{u}_t^l) \right) + \mathbf{u}_t^l
$$

$$
g_{i,t} = \begin{cases} s_{i,t}, & s_{i,t} \in \mathrm{Topk}(\{s_{j,t} \mid 1 \le j \le N\},\, K), \\ 0, & \text{otherwise}, \end{cases}
$$

$$
s_{i,t} = \mathrm{Softmax}_i \left( (\mathbf{u}_t^l)^\top \mathbf{e}_i^l \right)
$$

- **关键组件标注**：
  - $\mathbf{u}_t^l$ 为第 $l$ 层第 $t$ 个 token 的输入隐状态，$\mathbf{e}_i^l$ 为第 $i$ 个专家的质心/门控向量；
  - $s_{i,t}$ 由**逻辑回归器 / 线性门控 + Softmax（Gates selected by a logistic regressor）**计算得到；
  - $g_{i,t}$ 为最终门控权重（Gating），仅保留前 $K$ 大得分对应的专家输出并置零其余项。
- **细节流派差异（右侧批注）**：
  - **先 Softmax 后 Top-$K$（不重归一化）**：这是 **DeepSeek（V1–V2）** 路由器所采用的方式（**Grok、Qwen** 早期或部分版本也类似）；
  - **先 Top-$K$ 后 Softmax（或对 Top-$K$ 权重重归一化）**：**Mixtral、DBRX** 先取 Top-$K$ logits 再做 Softmax，而 **DeepSeek-V3** 则对选出的 Top-$K$ Sigmoid 分数执行归一化。

---

### Slide 32：细粒度专家切分与共享专家隔离（DeepSeekMoE / Qwen）

![Slide 32](/assets/slides/lec04/slide-32.jpg)

**来自 DeepSeek 等中国大模型团队的近期架构革新（Recent variations from DeepSeek and other Chinese LMs）**：使用**尺寸更小、数量更多的细粒度专家，外加少数始终激活的共享专家**（广泛应用于 DeepSeek / Qwen，共享专家概念最早源于 DeepSpeed-MoE）。

- **架构演化三步图**：
  - **(a) 传统 Top-2 路由（Conventional Top-2 Routing）**：有 $N$ 个大专家，每次激活 $K=2$ 个。由于路由组合受限，不同专家容易各自重复学习通用知识（知识冗余），且单个大专家内部包含过多混杂概念（知识混合）。
  - **(b) + 细粒度专家切分（Fine-grained Expert Segmentation）**：将每个大专家的隐藏层维度缩小为原来的 $1/m$，专家总数增至 $2N$（或 $mN$），同时激活数等比例提升至 $K=4$（或 $mK$）。总参数量与总激活 FLOPs 保持不变，但组合灵活性呈指数级暴涨，专家专业化程度大幅提高。
  - **(c) + 共享专家隔离（Shared Expert Isolation, DeepSeekMoE）**：划出 $N_s$ 个**共享专家（图中绿色专家 1）**绕过路由器对所有 token **始终激活**，专门吸收跨领域通用知识（语法、基础事实等）；其余路由器分配的**路由专家（蓝色专家 $2..2N$）**则可彻底卸下通用知识负担，专注极细粒度的领域特化（激活路由数降至 $K=3$ 以保持总算力恒定）。

---

### Slide 33：DeepSeekMoE 的细粒度与共享专家消融实验

![Slide 33](/assets/slides/lec04/slide-33.jpg)

**来自 DeepSeek 论文的多项消融实验（Various ablations from the DeepSeek paper）**：**更多（更细粒度）的专家以及共享专家的引入，总体上都带来了显著增益**。

- **Figure 3（严格等总参、等激活参数消融柱状图）**：纵轴为归一化性能（Normalized Performance），对比四组总参数量与激活计算量完全相等的配置：
  1. `0 shared + 2/16 routed`（经典 **GShard** 配置，深蓝柱）；
  2. `1 shared + 1/15 routed`（仅加入**共享专家隔离**，橙柱）：在 HellaSwag、ARC-easy、TriviaQA（0.61→0.85）、NaturalQuestions（0.56→0.79）上带来巨大飞跃；
  3. `1 shared + 3/31 routed`（进一步加入**细粒度切分**，绿柱）：全面继续提升；
  4. `1 shared + 7/63 routed`（**更细粒度切分**，红柱）：在 HellaSwag、PIQA、ARC-easy、ARC-challenge、TriviaQA、NaturalQuestions **全部六项基准上取得最高分（1.0）**。

---

### Slide 34：OLMoE 的反向消融发现（细粒度有效，共享专家未见增益）

![Slide 34](/assets/slides/lec04/slide-34.jpg)

**来自 OLMoE 的消融实验（Ablations from OLMoE）**：**细粒度专家带来了明显收益，但在 OLMoE 的设定下，共享专家并未产生增益**。

- **上排图（共享专家消融：32 routed 粉线 vs 31 routed + 1 shared 蓝线，0–130B tokens）**：在 Training loss、Validation loss (C4)、HellaSwag 与 MMLU Var 四项指标上，引入 1 个共享专家反而与无共享专家的 32 路由专家几乎完全重合（HellaSwag 甚至微弱落后），未体现出 DeepSeekMoE 报告的明显提升。
- **下排图（细粒度专家数量消融：8 experts 深蓝 vs 32 experts 浅蓝 vs 64 experts 粉线，保持激活计算量一致）**：将专家从 8 个细分为 32 个、64 个时，Training/Validation loss 显著下降，HellaSwag 与 MMLU Var 显著攀升（从 8→32 增益最大，32→64 仍有稳步提升）。
- *课程启发*：学术界对“共享专家”的必要性尚存不同实验结论（可能与总参数规模、超参配比或路由粒度有关），但“细粒度专家切分”则是各方高度一致的正向规律。

---

### Slide 35：主流 MoE 模型的专家与路由配置总表

![Slide 35](/assets/slides/lec04/slide-35.jpg)

**近期主流 MoE 模型的专家路由配置（Expert routing setups for recent MoEs）**：

| 模型（Model） | 路由专家数（Routed） | 激活路由专家数（Active） | 共享专家数（Shared） | 细粒度比例（Fine-grained ratio） |
| :--- | :---: | :---: | :---: | :---: |
| GShard | 2048 | 2 | 0 | — |
| Switch Transformer | 64 | 1 | 0 | — |
| ST-MOE | 64 | 2 | 0 | — |
| Mixtral | 8 | 2 | 0 | — |
| DBRX | 16 | 4 | 0 | — |
| Grok | 8 | 2 | 0 | — |
| DeepSeek v1 | 64 | 6 | 2 | $1/4$ |
| Qwen 1.5 | 60 | 4 | 4 | $1/8$ |
| DeepSeek v3 | 256 | 8 | 1 | $1/14$ |
| OLMoE | 64 | 8 | 0 | $1/8$ |
| MiniMax | 32 | 2 | 0 | $\sim 1/4$ |
| Llama 4 (maverick) | 128 | 1 | 1 | $1/2$ |

*注*：表中“细粒度比例（Fine-grained ratio）”衡量单个专家的隐层维度相对于同等激活量下标准稠密 FFN 维度的缩放比（例如 DeepSeek-V3 每个专家仅约为标准 FFN 宽度的 $1/14$，但每次同时激活 $8+1=9$ 个细粒度专家）。

---

### Slide 36：如何训练 MoE？（离散路由的不可微难题）

![Slide 36](/assets/slides/lec04/slide-36.jpg)

**我们如何训练 MoE？（How do we train MoEs?）**：
- **核心挑战**：为了获得训练期的计算效率，我们必须使用**稀疏性**（只计算被选中的专家）；**但稀疏门控的离散选择决策（Top-$k$ argmax / 指示函数）本身是不可微的（not differentiable）！**
- **三大候选方案**：
  1. **强化学习（Reinforcement learning）**：将路由决策视作动作策略直接优化（如 REINFORCE）；
  2. **随机扰动近似（Stochastic perturbations）**：向路由 logits 注入高斯噪声或均匀抖动噪声；
  3. **启发式“均衡”损失（Heuristic 'balancing' losses）**：直接利用门控概率乘以离散选路比例构造可微代理损失，结合直通/局部概率梯度更新路由器。
- **课堂提问**：猜猜工程实践中大家最终普遍用哪一种？（答案：第 3 种启发式均衡损失，或其在 DeepSeek-V3 中的无辅助损失偏置演化版。）

---

### Slide 37：方法一 — 使用强化学习训练 MoE 路由

![Slide 37](/assets/slides/lec04/slide-37.jpg)

**用于 MoE 的强化学习（RL for MoEs）**：通过 **REINFORCE** 进行强化学习确实能工作，但表现并没有比启发式方法好到成为压倒性赢家的程度。

- **四联图（Clark et al. 2020，横轴 Expert Count 1 至 512，纵轴 Validation Loss，多条曲线对应 15M 至 1.3B 不同模型规模）**：
  - 对比 `S-BASE`（Sinkhorn/线性指派负载均衡）、`RL-R`（带基线的 REINFORCE 路由）与 `Hash`（静态哈希路由），在 `Comparisons` 右图中可以看到：随着专家数从 1 增至 512，三种方法呈现出几乎平行的对数线性 Scaling 曲线，S-BASE 略优，RL-R 与之极其接近。
- **核心结论**：从数学原理上讲，RL 是处理离散决策最“正确”的端到端解法，但**过高的梯度方差（gradient variances）与系统实现复杂度**意味着它在实际大模型训练中并未被广泛采用。

---

### Slide 38：方法二 — 随机扰动近似（Shazeer et al. 2017）

![Slide 38](/assets/slides/lec04/slide-38.jpg)

**随机近似（Stochastic approximations）** — 源自 Shazeer et al. 2017（*Outrageously Large Neural Networks*）的经典 Noisy Top-$K$ Gating，通过在路由中注入可学习的高斯扰动使决策随机化：

$$
G(x) = \mathrm{Softmax}(\mathrm{KeepTopK}(H(x),\, k))
$$

$$
H(x)_i = (x \cdot W_g)_i + \mathrm{StandardNormal}() \cdot \mathrm{Softplus}((x \cdot W_{\mathrm{noise}})_i)
$$

$$
\mathrm{KeepTopK}(v, k)_i = \begin{cases} v_i & \text{if } v_i \text{ is in the top } k \text{ elements of } v, \\ -\infty & \text{otherwise.} \end{cases}
$$

- **两大作用**：
  1. 噪声扰动促使 token 有机会探索不同专家，自然训练出**更具鲁棒性、不脆弱的专家（more robust）**；
  2. $\mathrm{KeepTopK}$ 之后的 Softmax（以及噪声边界梯度）使模型能够学习**如何对前 $K$ 个专家进行排序与加权**。

---

### Slide 39：方法二演化 — 随机抖动噪声（Switch Transformer & ST-MoE）

![Slide 39](/assets/slides/lec04/slide-39.jpg)

**随机近似的演进（Stochastic approximations）**：Fedus et al. 2022（Switch Transformer）使用了**随机抖动（Stochastic jitter）**——在 `is_training` 时对路由器 logits 乘以/加上均匀随机扰动（代码框中展示 `router_logits += mtf.random_uniform(..., minval=1-eps, maxval=1+eps)`，并在 Softmax 前转成 `float32` 以保证数值稳定），目标同样是获得不易过拟合或坍缩的鲁棒专家。

- **后来的发现（Zoph et al. 2022, ST-MoE）**：这一抖动技巧后来在 ST-MoE 中**被移除**了。
- **下表（Method vs Fraction Stable vs Quality ↑）**：
  - `Baseline`（无抖动）：稳定性 4/6，质量 **-1.755 ± 0.02**（最高）；
  - `Input jitter (10^-2)`：稳定性 3/3，质量 -1.777 ± 0.03（略降）；
  - `Dropout (0.1)`：稳定性 3/3，质量 -1.822 ± 0.11（明显变差）。
  说明在配合更优的精度（float32 router）与 z-loss 后，无需依赖破坏路由确定性的抖动噪声。

---

### Slide 40：方法三 — 启发式负载均衡损失（Switch Transformer）

![Slide 40](/assets/slides/lec04/slide-40.jpg)

**启发式均衡损失（Heuristic balancing losses）**：另一个核心工程诉求是——**系统执行效率要求我们必须均匀地使用所有专家（防止出现少数过载热点导致木桶效应拖慢全部设备）** `[Fedus et al. 2022]`。

- **Switch Transformer 辅助均衡损失公式**：给定 $N$ 个专家（$i=1\dots N$）和包含 $T$ 个 token 的批次 $\mathcal{B}$，辅助损失为分配比例向量 $f$ 与路由概率均值向量 $P$ 的缩放点积：

$$
\mathrm{loss} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \cdot P_i \qquad (4)
$$

  其中 $f_i$ 是实际被路由到专家 $i$ 的 token 比例（不可微统计量）：

$$
f_i = \frac{1}{T} \sum_{x \in \mathcal{B}} \mathbb{1}\{\arg\max p(x) = i\} \qquad (5)
$$

  而 $P_i$ 是路由器分配给专家 $i$ 的平均概率质量（可微连续量）：

$$
P_i = \frac{1}{T} \sum_{x \in \mathcal{B}} p_i(x) \qquad (6)
$$

- **梯度机制解析（底部推导）**：由于 $f_i$ 被视作无梯度的常数比例，该损失对单个样本概率 $p_i(x)$ 的偏导数为：

$$
\frac{\partial\, \mathrm{loss}}{\partial p_i(x)} = \frac{\alpha N}{T} f_i = \frac{\alpha N}{T^2} \sum_{x' \in \mathcal{B}} \mathbb{1}\{\arg\max p(x') = i\}
$$

  当所有专家完全均衡时 $f_i = P_i = 1/N$，此时 $\mathrm{loss} = \alpha \cdot N \cdot \sum_{i=1}^N (1/N)^2 = \alpha$ 达到全局极小值；反之，**某个专家 $i$ 被选中越频繁（$f_i$ 越大），对其路由概率 $p_i(x)$ 的惩罚负梯度就越强（stronger downweighting）**，从而迫使路由器将部分流量分流给负载较低的专家。

---

### Slide 41：DeepSeek (V1–V2) 的专家级与设备级均衡损失

![Slide 41](/assets/slides/lec04/slide-41.jpg)

**DeepSeek（V1–V2）的均衡损失示例（Example from deepseek v1-2）**：将 Switch Transformer 的思想推广到 Top-$K'$ 路由与多机多卡分布式部署场景：

1. **专家级均衡损失（Per-expert balancing，与 Switch Transformer 原理相同）**：

$$
\mathcal{L}_{\mathrm{ExpBal}} = \alpha_1 \sum_{i=1}^{N'} f_i P_i \qquad (12)
$$

$$
f_i = \frac{N'}{K' T} \sum_{t=1}^{T} \mathbb{1}(\text{Token } t \text{ selects Expert } i) \qquad (13)
$$

$$
P_i = \frac{1}{T} \sum_{t=1}^{T} s_{i,t} \qquad (14)
$$

   *注*：系数 $\frac{N'}{K' T}$ 使得均衡状态下 $f_i = 1$（而非 $1/N'$），保证无论 $N'$ 和 $K'$ 如何取，最优均衡下 $\sum f_i P_i = 1$ 的尺度恒定。
2. **设备级均衡损失（Per-device balancing，按物理计算设备聚合）**：为了防止同一台机器/同一张卡上的所有专家同时变热门导致物理节点算力与显存带宽瓶颈，将所有 $N'$ 个专家划分为 $D$ 个设备组 $\mathcal{E}_1, \dots, \mathcal{E}_D$ 并按设备求和：

$$
\mathcal{L}_{\mathrm{DevBal}} = \alpha_2 \sum_{i=1}^{D} f_i' P_i' \qquad (15)
$$

$$
f_i' = \frac{1}{|\mathcal{E}_i|} \sum_{j \in \mathcal{E}_i} f_j, \qquad P_i' = \sum_{j \in \mathcal{E}_i} P_j \qquad (16\text{–}17)
$$

---

### Slide 42：DeepSeek-V3 的无辅助损失均衡（Per-Expert Biases）

![Slide 42](/assets/slides/lec04/slide-42.jpg)

**DeepSeek-V3 变体 — 逐专家偏置项（DeepSeek v3 variation – per-expert biases）**：传统的辅助均衡损失会向主语言建模损失注入与任务无关的梯度噪声，强迫本应专精某类 token 的专家分散注意力，从而损害模型收敛质量。

- **核心创新**：为每个路由专家引入一个**不参与反向传播、仅通过在线规则动态调节的偏置项 $b_i$**（提高或降低专家被选中的倾向）：

$$
g_{i,t}' = \begin{cases} s_{i,t}, & s_{i,t} + b_i \in \mathrm{Topk}(\{s_{j,t} + b_j \mid 1 \le j \le N_r\},\, K_r), \\ 0, & \text{otherwise.} \end{cases}
$$

  注意精妙之处：**$b_i$ 仅用于决定 Top-$K_r$ 选路集合（改变决策边界），但被选中专家的加权系数依然使用原始无偏置的亲和分 $s_{i,t}$！** 若某专家在当前训练步过载（分配 token 数高于均值），则将其 $b_i$ 减小 $\gamma_{\mathrm{bias}}$；若欠载，则增大 $\gamma_{\mathrm{bias}}$。
- **DeepSeek 将其称为“无辅助损失负载均衡（Auxiliary-Loss-Free Balancing）”**。
- **严谨补充（并非 100% 完全无辅助损失）**：为防止在极少数极端情况下**单个序列内部（within any single sequence）**出现极端负载倾斜（batch 级偏置只能保证全局平均，无法阻止单条序列内所有 token 挤向同一专家），DeepSeek-V3 仍保留了一个权重极小（$\alpha \approx 10^{-4}$）的**互补序列级辅助均衡损失（Complementary Sequence-Wise Auxiliary Loss）**：

$$
\mathcal{L}_{\mathrm{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i, \qquad f_i = \frac{N_r}{K_r T} \sum_{t=1}^{T} \mathbb{1}(s_{i,t} \in \mathrm{Topk}(\{s_{j,t}\}, K_r)), \qquad s'_{i,t} = \frac{s_{i,t}}{\sum_{j=1}^{N_r} s_{j,t}}, \qquad P_i = \frac{1}{T} \sum_{t=1}^{T} s'_{i,t}
$$

---

### Slide 43：如果完全移除负载均衡损失会发生什么？

![Slide 43](/assets/slides/lec04/slide-43.jpg)

**移除负载均衡损失后会发生什么？（What happens when removing load balancing losses?）** — 来自 OLMoE 的实验观测：

- **Figure 9（上排图，对比有 LBL 粉线 vs 无 LBL 蓝线，训练至 10B tokens）**：
  - 在**纯语言模型训练损失（剔除 LBL 本身）**、C4 验证损失与 Pile 验证损失上，**有负载均衡损失（LBL）的模型均优于无 LBL 的模型**！原因在于无 LBL 时大量专家根本得不到梯度更新而“死亡”，导致有效参数容量大幅缩水。
- **Figure 10（下排图，第一层 MoE 各个专家分摊到的 batch token 百分比）**：
  - **左（No load balancing，发生路由坍缩 Routing Collapse）**：前 1B tokens 内，几乎 **100% 的 token 涌向单一专家（Expert 6，粉线）**；直到 5B–10B tokens 时也仅有 Expert 6 和 Expert 1 瓜分全部流量（各约 50%），其余 6 个专家完全死掉（分配比例为 0%）。
  - **右（Load balancing，完美均衡）**：8 个专家各自稳定分摊约 $12.5\%$（$1/8$）的 token 流量，所有专家均得到充分训练且硬件计算负载完全对称。

---

## 第三部分：MoE 系统并行、稳定性与工程化训练（Slide 44–53）

### Slide 44：MoE 训练的系统层面优势 — 专家并行与混合并行维度

![Slide 44](/assets/slides/lec04/slide-44.jpg)

**训练 MoE — 系统侧视角（Training MoEs – the systems side）**：MoE 天然易于并行化——每个 FFN 专家可以恰好放入单台设备（或节点），从而解锁了传统稠密模型之外的**额外并行维度（Enables additional kinds of parallelism）**。

- **左图**：复用前文多卡 `All-to-All Dispatch` / `All-to-All Combine` 专家并行放置图。
- **右图（4×4 核心网格上的权重切分与数据切分对照，源自 Switch Transformer）**：对比五种并行策略：
  1. **数据并行（Data Parallelism, DP）**：所有核心保留相同的完整权重副本（上），各自处理不同的数据切分（下）。
  2. **模型并行（Model / Tensor Parallelism, MP）**：单个巨型权重矩阵切分跨越全部 16 个核心（上），所有核心协同处理同一个数据批次（下）。
  3. **模型 + 数据并行（MP + DP）**：每组 4 个核心做模型并行（4 份权重副本），4 组之间做数据并行。
  4. **专家 + 数据并行（Expert + Data Parallelism, EP + DP）**：16 个核心在非 MoE 层做纯数据并行（下，16 份数据分片），而在 MoE 层每个核心各自持有不同的独立专家权重（上，16 种不同颜色的 FFN 专家）。
  5. **专家 + 模型 + 数据三维混合并行（Expert, Model and Data Parallelism）**：当单个专家过大或总数据批量极大时，将专家权重在局部核心组内进一步切分（上），数据跨组并行（下）。

---

### Slide 45：MoE 系统算子的底层复杂度 — 从分批/块对角到 MegaBlocks 块稀疏矩阵乘

![Slide 45](/assets/slides/lec04/slide-45.jpg)

**训练 MoE — 系统侧的算子实现复杂度（Training MoEs – the systems side）**：MoE 的动态路由虽然带来了并行红利，但也给 GPU Tensor Core 带来了不规则访存与负载倾斜难题。

- **三种矩阵乘法实现范式对比（MegaBlocks 论文图解）**：
  - **(A) 分批矩阵乘（Batched Matrix Multiplication）**：要求每个专家分配完全相同大小的矩阵缓冲区（`expert_capacity × hidden_size`）。如果某个专家分到的 token 不足容量，必须填充零（Padding 浪费算力）；如果超过容量，则必须丢弃多余 token（Token Dropping 损害精度）。
  - **(B) 等长块对角矩阵乘（Block Diagonal Matrix Multiplication）**：将所有专家输入拼接成大矩阵，将所有专家权重按对角线排布，本质上仍要求每个对角块大小相等，依旧受制于容量因子与丢弃/填充矛盾。
  - **(C) 块稀疏矩阵乘（Block Sparse Matrix Multiplication — MegaBlocks 核心方案）**：将变长、负载不均的各专家激活分片打包为连续的物理 Tile（例如 $128 \times 128$ 的块），表达为一个**可变块大小的块稀疏矩阵乘法（Block-Sparse MatMul / Grouped GEMM）**。
- **工程效果**：以 **MegaBlocks** 为代表的现代稀疏算子库（已被众多开源 MoE 框架采用）完全**无需设置硬性容量上限与丢弃 token（Dropless MoE）**，同时保持极高的 Tensor Core 硬件利用率。

---

### Slide 46：MoE 并行与架构联合改进 — Nemotron 3 的 LatentMoE

![Slide 46](/assets/slides/lec04/slide-46.jpg)

**MoE 并行与架构协同修改（MoE parallelism and architecture modifications）**：来自 **Nemotron 3** 的最新硬件感知架构设计——**对送入专家的激活向量先做低维下投影，以成倍降低 All-to-All 通信量**（`LatentMoE: Hardware-Aware Expert Design for Improved Accuracy per Byte`）。

- **左右架构图对比**：
  - **(a) 标准 MoE 架构（Standard MoE）**：隐状态向量直接经过 `All-to-All dispatch` 发送到各设备上的专家（E1–E4），计算后再通过 `All-to-All combine` 回传，跨卡通信数据量与隐藏维度 $d_{\mathrm{model}}$ 及 Top-$K$ 均成正比。
  - **(b) LatentMoE 架构**：在 `All-to-All dispatch` 之前插入一个共享的 **`Latent down-proj`（绿色下投影层）**，将维度 $d_{\mathrm{model}}$ 压缩至更小的潜在维度 $d_{\mathrm{latent}}$；随后跨卡传输压缩后的窄向量，各细粒度专家（E1–E8）直接在潜在空间完成计算并经 `All-to-All combine` 聚合，最后通过 **`Latent up-proj`（绿色上投影层）**恢复至 $d_{\mathrm{model}}$（同时共享专家 SE 仍在本地原维度并行运行）。由于通信带宽往往是跨节点 MoE 推理/训练的硬瓶颈，此举以“每字节通信更高精度（Improved Accuracy per Byte）”显著压缩了 All-to-All 耗时。

---

### Slide 47：一个有趣的副效应 — MoE 模型的批内随机性（Batch-Level Stochasticity）

![Slide 47](/assets/slides/lec04/slide-47.jpg)

**有趣的旁支问题 — MoE 模型的额外随机性（Fun side issue – stochasticity of MoE models）**：即使在推理阶段将采样温度设为 $T=0$（贪心解码），传统有容量限制的 MoE 模型依然可能表现得比普通稠密模型更具非确定性（即使使用同一套权重与完全相同的输入 Prompt）。

- **为什么 MoE 会产生额外随机性？**
  - 观察底部经典的四步容量限制路由流程：`(1) Routing -> (2) Permutation（按 capacity_factor=1 分配槽位） -> (3) Computation -> (4) Un-Permutation`。
  - 在图中第 `(2)` 步中，由于每个专家最多只能接收 `capacity_factor = 1` 个（即 2 个）token：Expert-1 接收了 `"the"` 和 `"jumped"`；Expert-0 的两个槽位被 `"quick"` 和 `"fox"` 填满，导致原本也想路由到 Expert-0 的第 6 个 token `"over"` **被直接丢弃（dropped，红叉标注）**！
- **惊人工程后果**：**基于容量限制的 Token Dropping 是在整个推理 Batch 维度上共同竞争发生的——这意味着同一批次里“其他用户的请求”可能会挤占你的专家槽位并把你的 token 丢弃**，从而使你的输出结果随并发批处理中的相邻请求动态变化！（采用无丢弃的 MegaBlocks / 动态分组 GEMM 可以彻底根除此现象，但极小数值浮点非结合律误差仍存在。）

---

### Slide 48：MoE 的核心痛点 — 训练数值稳定性（Router Float32 与 Z-Loss）

![Slide 48](/assets/slides/lec04/slide-48.jpg)

**MoE 的问题 — 训练稳定性（Issues with MoEs - stability）** `[Zoph et al. 2022, ST-MoE]`：

- **为什么 MoE 在 `bfloat16` 下比稠密 Transformer 更容易崩溃？（脚注 7 精译）**：
  - 指数函数 $\exp(\cdot)$ 对微小输入扰动极其敏感。举个例子：考虑向 Softmax 输入 10 个值为 `128` 的 logits 和 1 个值为 `128.5` 的 logit。在 `bfloat16`（仅 7 位尾数）精度下，数值范围在 128 附近时相邻可表示浮点数的间隔为 $1.0$（或 $0.5$ 舍入边界），仅 `0.5` 的舍入误差就会导致 `128.5` 被舍入为 `128`，使所有 logits 变得完全相等！经过稳定化减去最大值后，Softmax 概率从 $\frac{\exp(0)}{\exp(0)+10\cdot\exp(-0.5)} \approx 0.142$ 剧烈跳变为 $\frac{\exp(0)}{\exp(0)+10\cdot\exp(0)} \approx 0.091$——**单次精度舍入就造成了高达 36% 的概率输出剧变！**（即便是 `float32`，当 logits 漂移到极大值域时也会出现类似退化。）
- **两大工程解决方案**：
  1. **Router 局部高精度**：**仅对专家路由器（Expert Router）强制使用 `float32` 精度**（相比主干计算开销几乎为零），避免选路边界抖动；
  2. **路由器 Z-Loss（Aux z-loss）**：惩罚路由器 logits 的对数配分函数（Log-Sum-Exp）的平方，直接抑制 logits 绝对值无界漂移：

$$
L_z(x) = \frac{1}{B} \sum_{i=1}^{B} \left( \log \sum_{j=1}^{N} e^{x_j^{(i)}} \right)^2 \qquad (5)
$$

---

### Slide 49：Z-Loss 对路由器稳定性的实证效果

![Slide 49](/assets/slides/lec04/slide-49.jpg)

**Z-Loss 对路由器的稳定作用（Z-loss stability for the router）**：如果我们移除 Z-loss 会发生什么？

- **Figure 11（OLMoE 训练至 750B tokens 的对比监控，粉线 = 添加权重 0.001 的 Z-loss，蓝线 = 无 Z-loss）**：
  - **Training loss**：无 Z-loss（蓝线）在 250B 至 750B tokens 期间频繁爆发几十次剧烈的 Loss Spike（冲高至 4.0 甚至更高）；而加上权重仅 $0.001$ 的 Z-loss（粉线）后，尖峰大幅减少，曲线底部也更平稳更低；
  - **Validation loss (C4) / HellaSwag / MMLU Var**：无 Z-loss 组在 C4 验证损失和下游评测上均出现多次断崖式跌落波动，且最终性能（粉线）稳定高于蓝线。Z-loss 以几乎可忽略的惩罚项显著平滑了 MoE 的长周期训练稳定性。

---

### Slide 50：MoE 的另一大痛点 — 小数据集微调过拟合（Fine-tuning Overfitting）

![Slide 50](/assets/slides/lec04/slide-50.jpg)

**MoE 的问题 — 微调过拟合（Issues with MoEs – fine-tuning）**：稀疏 MoE 拥有极庞大的总参数量，因此在规模较小的下游微调（SFT）数据集上**极易发生过拟合**。

- **顶部曲线图（SuperGLUE CB Task）**：`Sparse train_eval`（蓝线）以极快速度冲上 100% 训练集准确率，但其 `Sparse validation_eval`（橙线）早早停滞在 91% 附近；反观参数量小得多的稠密模型（红线），验证集准确率反而稳步攀升至 ~95.5%。
- **两种工程解法**：
  1. **Zoph et al. (ST-MoE) 方案 — 仅微调非 MoE 参数（Finetune non-MoE MLPs）**：左下柱状图对比在 SuperGLUE 上仅更新不同子模块的效果——全参数微调（All）与仅微调非 MoE 层（Non MoE，约 86.2）远胜于仅微调 MoE 层（MoE，骤降至 82.7），从而防止海量稀疏专家权重死记硬背小样本噪声；
  2. **DeepSeek 方案 — 暴力扩大高质量 SFT 数据规模（Use lots of data: 1.4M SFT）**：右下引用 DeepSeek-LLM/MoE 原文，通过构建高达 **140 万条（1.4M）**覆盖数学、代码、写作、问答、推理、摘要的中英双语精选指令微调样本，以充足的数据量直接喂饱稀疏参数容量。

---

### Slide 51：其他训练方法 — 稀疏升级 / 升维改造（Upcycling）

![Slide 51](/assets/slides/lec04/slide-51.jpg)

**其他训练方法 — 稠密模型升维改造为 MoE（Other training methods - upcycling）**：我们能否直接利用一个**已经预训练好的稠密语言模型**来初始化一个 MoE 模型，从而节省从零训练高昂的算力成本？

- **左图（Sparse Upcycling 架构初始化流程，Komatsuzaki et al.）**：
  - 保留原稠密块（Original Dense Block）中的 `Layer Norm` 与 `Attention` 权重直接拷贝（`copy weights`）到新的 MoE 块；
  - 将原有的单个 `MLP` 权重直接**复制 $E$ 份**（`Make E MLP copies`），作为 MoE 层中 `MLP 1 ... MLP E` 的初始权重；
  - 仅**从零随机初始化一个轻量的路由器（`Router from scratch`）**，随后在后续预训练步数中让各专家权重自然分化（Differentiation）。
- **右图（C4 验证集 Token 准确率 vs 额外预训练时间 TPU-core-days）**：对比从零继续训练的稠密模型（蓝点）与 Upcycling 改造的 MoE 模型（橙点），在 Base、Large、XL 三种体量下，Upcycling 仅消耗极少的额外算力（通常不到原稠密模型预训练成本的一半甚至五分之一）就实现了跨越式精度提升（例如 Base 级别直接跨过 Large 水平线）。

---

### Slide 52：Upcycling 实战案例 — MiniCPM-MoE

![Slide 52](/assets/slides/lec04/slide-52.jpg)

**Upcycling 实例 — MiniCPM（Upcycling example - MiniCPM）**：基于稠密基座 **MiniCPM-2.4B** 进行稀疏升级改造，构建了 `top-k=2`、共 8 个专家、约 **4B 激活参数** / 13.6B 总参数的 `MiniCPM-MoE`。

- **Table 6（MiniCPM-MoE 基准测试对比）**：
  - 仅用约 **520B tokens** 继续训练，**MiniCPM-MoE (13.6B)** 相对于原始 **MiniCPM-2.4B** 实现了全面暴涨：C-Eval `51.13 → 58.11`，CMMLU `51.07 → 58.80`，MMLU `53.46 → 58.90`，HumanEval `50.00 → 56.71`，MBPP `47.31 → 51.05`，GSM8K `53.83 → 61.56`，MATH `10.24 → 10.52`，BBH `36.87 → 39.22`。
  - 在中文与代码/数学推理指标上全面超越了 16B 总参的 DeepSeek-MoE、7B 稠密强基线 Mistral-7B/Gemma-7B，甚至在 HumanEval（56.71 vs 22.6）与 GSM8K（61.56 vs 42.2）上大幅超越体量数倍于己的 Llama2-34B。

---

### Slide 53：Upcycling 实战案例 — Qwen1.5-MoE

![Slide 53](/assets/slides/lec04/slide-53.jpg)

**Upcycling 实例 — Qwen MoE（Upcycling example – Qwen MoE）**：**Qwen1.5-MoE-A2.7B** 从预训练好的稠密 **Qwen 1.8B** 模型初始化升级而来，采用 `top-k=4`、**60 个细粒度路由专家 + 4 个共享专家**的架构。

- **架构与成绩对比表**：尽管其总体架构与切分思路和 DeepSeekMoE 非常相似，但它是工业界**首批被公开证实获得巨大成功的 Upcycling 实践之一**——在仅 **2.7B 激活参数（14.3B 总参）**下取得了 MMLU 62.5、GSM8K 61.5、HumanEval 34.2 的优异表现，逼近全量激活 7.7B 的 Qwen1.5-7B。

---

## 第四部分：DeepSeek-V1/V2/V3 架构全景、MLA 与 MTP（Slide 54–60）

### Slide 54：DeepSeek MoE 演进复盘 — V1（16B 总参 / 2.8B 激活）

![Slide 54](/assets/slides/lec04/slide-54.jpg)

**DeepSeek MoE v1-v2-v3 演进拆解**：在课程最后，我们通过 DeepSeek MoE 三代架构的连续演进，把前面所有知识点串成完整的工程系统。

- **DeepSeekMoE V1（总参 16B — 激活 2.8B）**：
  - **专家切分策略**：**2 个共享专家 + 64 个细粒度路由专家（切分粒度 $1/4$）**，每次激活 6 个路由专家（加 2 个共享专家共 8 个四分之一尺寸专家，等效 2 个标准 FFN 的计算量）。
  - **路由公式（标准 Top-$K$ 路由 + 共享专家累加）**：

$$
\mathbf{h}_t' = \mathbf{u}_t + \sum_{i=1}^{N_s} \mathrm{FFN}_i^{(s)}(\mathbf{u}_t) + \sum_{i=1}^{N_r} g_{i,t}\, \mathrm{FFN}_i^{(r)}(\mathbf{u}_t)
$$

$$
g_{i,t} = \begin{cases} s_{i,t}, & s_{i,t} \in \mathrm{Topk}(\{s_{j,t} \mid 1 \le j \le N_r\},\, K_r), \\ 0, & \text{otherwise}, \end{cases} \qquad s_{i,t} = \mathrm{Softmax}_i(\mathbf{u}_t^\top \mathbf{e}_i)
$$

  - **均衡策略**：采用标准的**辅助均衡损失**（专家级均衡 $\mathcal{L}_{\mathrm{ExpBal}}$ + 设备级均衡 $\mathcal{L}_{\mathrm{DevBal}}$）。

---

### Slide 55：DeepSeek MoE 演进复盘 — V2（236B 总参 / 21B 激活）

![Slide 55](/assets/slides/lec04/slide-55.jpg)

**DeepSeek MoE V2（总参 236B — 激活 21B）**：面向超大规模多节点集群的新增设计与关键创新：

- **专家切分策略**：**2 个共享专家 + 160 个细粒度路由专家（切分粒度 $1/10$）**，每次激活 6 个路由专家。
- **新特性一 — 设备限制路由（Top-$M$ device routing）**：
  - 为了严格限制单 token 在多卡专家并行时的 `All-to-All` 跨机通信扇出，不再允许一个 token 的 6 个目标专家任意散落在全局所有设备上，而是先选出包含最高亲和分专家的 **至多 $M$ 台设备（实践中 $M \ge 3$ 即可与无限制 Top-$K$ 取得相近精度）**，再仅在这 $M$ 台设备所承载的专家集合内执行 Top-$K$ 路由。
- **新特性二 — 通信均衡损失（Communication balancing loss）**：
  - 设备限制路由保障了每个设备向外部发送（out）的隐状态不超过 $MT$ 个，但无法阻止多台设备同时集中向某一台热门设备发送数据；因此新增通信均衡损失，**同时均衡每台设备的入站（in）与出站（out）通信带宽**：

$$
\mathcal{L}_{\mathrm{CommBal}} = \alpha_3 \sum_{i=1}^{D} f_i'' P_i'', \qquad f_i'' = \frac{D}{MT} \sum_{t=1}^{T} \mathbb{1}(\text{Token } t \text{ is sent to Device } i), \qquad P_i'' = \sum_{j \in \mathcal{E}_i} P_j
$$

---

### Slide 56：DeepSeek MoE 演进复盘 — V3（671B 总参 / 37B 激活）

![Slide 56](/assets/slides/lec04/slide-56.jpg)

**DeepSeek MoE V3（总参 671B — 激活 37B）** *（注：原幻灯片标题笔误写作 `V2 (671B – 37 active)` 与 `258` 专家，实际对应 DeepSeek-V3 模型，配置为 1 个共享专家 + 256 个细粒度路由专家，每次激活 8 个路由专家，见 Slide 35）*：

- **新特性一 — Sigmoid 门控 + Top-$K$ 后重归一化 + 节点限制路由（Top-$M$）**：
  - 不再在全部 256 个专家间做竞争性的 Softmax，而是用彼此独立的 **$\mathrm{Sigmoid}(\mathbf{u}_t^\top \mathbf{e}_i)$** 计算亲和分 $s_{i,t}$；选出 Top-$K_r$ 后再执行**求和归一化**得到最终权重 $g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}$。
- **新特性二 — 无辅助损失均衡（Aux-loss-free） + 极小序列级均衡损失（Seq-wise aux）**：
  - 引入动态在线调节的逐专家偏置 $b_i$ 仅在选路判断 $s_{i,t} + b_i \in \mathrm{Topk}(\dots)$ 中生效，而权重输出保持无偏置的 $s_{i,t}$；同时辅以极轻量的序列级平衡损失防止单条序列内的极端局部拥塞。

---

### Slide 57：DeepSeek-V3 背后不可或缺的另一大支柱 — MLA（多头潜在注意力）

![Slide 57](/assets/slides/lec04/slide-57.jpg)

**额外拼图：打造 DeepSeek-V3 还需要什么？—— MLA：多头潜在注意力（Multi-head Latent Attention）**：

- **核心思想**：**将所有注意力头的 Query、Key、Value 表示为一个低维“潜在（Latent）”激活向量的函数**，从而将推理期庞大的 KV Cache 压缩至极致。
- **架构图解析（Multi-Head Latent Attention）**：
  - 输入隐状态 $\mathbf{h}_t$ 首先通过低秩下投影生成压缩的潜在键值向量 $\mathbf{c}_t^{KV}$（**图中带斜线的圆形即“Cached During Inference”，推理时整层只需缓存这一条窄向量 $\mathbf{c}_t^{KV}$ 和一条极窄的旋转位置键向量 $\mathbf{k}_t^R$！**）；
  - 随后在计算时通过各自的上投影矩阵还原出多头 Key $\{\mathbf{k}_{t,i}^C\}$ 与 Value $\{\mathbf{v}_{t,i}^C\}$，并与解耦的旋转位置键 $\mathbf{k}_t^R$（经过 RoPE，所有头共享）拼接为完整的 Key；
  - Query 侧同样先压缩为潜在向量 $\mathbf{c}_t^Q$ 再升维还原为内容查询 $\{\mathbf{q}_{t,i}^C\}$ 与旋转位置查询 $\{\mathbf{q}_{t,i}^R\}$，拼接后送入多头注意力。

---

### Slide 58：MLA 的数学原理、矩阵吸收技巧与解耦 RoPE 冲突解决

![Slide 58](/assets/slides/lec04/slide-58.jpg)

**MLA 数学原理与 RoPE 兼容性拆解**：

- **低秩压缩与升维投影公式**：

$$
\mathbf{c}_t^{KV} = W^{DKV} \mathbf{h}_t, \qquad \mathbf{k}_t^C = W^{UK} \mathbf{c}_t^{KV}, \qquad \mathbf{v}_t^C = W^{UV} \mathbf{c}_t^{KV}
$$

  （同时他们也对 Query 进行压缩：$\mathbf{c}_t^Q = W^{DQ}\mathbf{h}_t,\; \mathbf{q}_t^C = W^{UQ}\mathbf{c}_t^Q$，用于显著节省**训练期激活值显存**。）
- **核心收益（KV Cache 压缩与矩阵吸收）**：
  - 在推理阶段进行 KV Cache 缓存时，**我们只需存储低维向量 $\mathbf{c}_t^{KV}$**，其显存占用远小于存储完整的多头 Key 与 Value；
  - 更妙的是，在自回归解码计算注意力分数时，**上投影矩阵 $W^{UK}$ 可以直接通过矩阵结合律“吸收（merged）”进 Query 投影矩阵中**，从而连 $\mathbf{k}_t^C$ 都不必在推理时显式还原出来！
- **复杂性所在 — RoPE 与 MLA 矩阵吸收发生冲突**：
  - **若不使用 RoPE**：$\langle Q, K \rangle = \langle h W^Q,\; W^{UK} c_t^{KV} \rangle = \langle h\, \textcolor{red}{W^Q W^{UK}},\; c_t^{KV} \rangle$，红色部分完全不随位置变化，可离线预先合并为一个矩阵！
  - **若直接对融合矩阵施加 RoPE**：不同位置 $q$ 与 $k$ 之间夹入了与相对位置相关的旋转矩阵 $R_q, R_k$，即 $\langle Q R_q,\; R_k K \rangle = \langle h\, \textcolor{red}{W^Q R_q R_k W^{UK}},\; c_t^{KV} \rangle$。由于 $R_q^\top R_k = R_{k-q}$ 随两两 token 的相对距离 $(k-q)$ 变化，无法离线把 $W^{UK}$ 合并进 $W^Q$，强行还原所有历史 $K$ 又会失去算力与访存优势！
- **DeepSeek 的优雅解法（Decoupled RoPE）**：**专门划出极少几个“非潜在（non-latent）”维度专门用于施加 RoPE 旋转位置编码**（即 Slide 57 中的 $\mathbf{k}_t^R$ 与 $\mathbf{q}_{t,i}^R$，各头共享仅 64 维的 $\mathbf{k}_t^R$ 缓存），而其余高维内容特征 $\mathbf{c}_t^{KV}$ 与 $\mathbf{q}_{t,i}^C$ 不带 RoPE，从而完美保留矩阵吸收加速！

---

### Slide 59：DeepSeek-V3 另一大核心组件 — MTP（多 Token 预测）

![Slide 59](/assets/slides/lec04/slide-59.jpg)

**打造 DeepSeek-V3 还需要什么？—— MTP（Multi-Token Prediction，多 Token 预测）**：训练轻量级的小型预测模块，提前预测未来多步 token。

- **左图（DeepSeek-V3 MTP 串行预测模块）**：
  - 在主模型（Main Model，预测 $t_{i+1}$）之后，级联若干轻量级 MTP Module（共享主模型的 Embedding Layer 与 Output Head）：
  - 在第 $k$ 步预测模块中，将第 $k-1$ 层隐状态 $\mathbf{h}_i^{k-1}$ 与目标未来一步真实 token 嵌入 $\mathrm{Emb}(t_{i+k})$ 各自经过 RMSNorm 后拼接，通过线性投影矩阵 $M_k$ 降维，送入单层轻量级 Transformer 块 $\mathrm{TRM}_k$ 得到 $\mathbf{h}_i^k$，最终计算交叉熵损失 $\mathcal{L}_{\mathrm{MTP}}^k$：

$$
\mathbf{h}_i'^k = M_k \left[\mathrm{RMSNorm}(\mathbf{h}_i^{k-1});\; \mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))\right]
$$

$$
\mathbf{h}_{1:T-k}^k = \mathrm{TRM}_k(\mathbf{h}_{1:T-k}'^k), \qquad P_{i+k+1}^k = \mathrm{OutHead}(\mathbf{h}_i^k)
$$

  - *注*：不同于传统同时并行多头预测，DeepSeek-V3 保持了**因果链式依赖**；虽然框架支持任意步数，但 DeepSeek-V3 在实际预训练中**仅启用了向前多预测 1 个 token（$k=1$）**，用于加密训练监督信号并可直接在推理时充当**投机采样（Speculative Decoding）**的草稿头（可参见原论文消融实验）。
- **右图（EAGLE 投机解码对比）**：展示自回归草稿头（One Auto-regression Head）如何结合主模型特征 $f$ 与候选采样 token 嵌入 $e$ 连续前推草稿树，再交由主模型单步并行验证以成倍加速解码。

---

### Slide 60：MoE 全课总结

![Slide 60](/assets/slides/lec04/slide-60.jpg)

**MoE 总结（MoE summary）**：
- **稀疏性红利**：MoE 充分利用了计算稀疏性——并不是所有输入 token 都需要激活整个模型的全部参数；
- **启发式路由有效**：尽管离散路由在理论优化上极具挑战，但结合负载均衡机制的 Top-$k$ 启发式方法在工程上被证明十分有效；
- **充分的实证支撑**：如今已有大量跨尺度、跨机构的严密实验与前沿模型（DeepSeek-V3、Mixtral、Qwen-MoE、Llama 4、OLMoE 等）证实 MoE 不仅能稳定收敛，而且在训练与推理成本上都具有极高的性价比。
