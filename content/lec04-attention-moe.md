本讲由 Tatsunori Hashimoto 主讲，聚焦大模型架构中两大核心扩展瓶颈的工程解法：一是突破标准注意力 $O(n^2)$ 复杂度与 KV Cache 开销的线性、混合与稀疏注意力替代方案；二是将参数容量与单步 FLOPs 解耦的稀疏混合专家模型（Mixture of Experts, MoE）及其路由、负载均衡、分布式系统、训练稳定性与 DeepSeek 全栈演进。

## 一、注意力替代方案与长上下文演进（Slide 01–13）

### Slide 01 · 课程标题与主题

![Slide 01：Lecture 4 注意力替代方案与混合专家模型](/assets/slides/lec04/slide-01.jpg)

- **课程编号**：Stanford CS336，Lecture 4
- **主题**：注意力替代方案与混合专家模型（Attention Alternatives and Mixtures of Experts）
- **主讲人**：Tatsu H（Tatsunori Hashimoto）

---

### Slide 02 · 长上下文下的注意力开销

![Slide 02：LLM 上下文窗口演进与注意力耗时占比](/assets/slides/lec04/slide-02.jpg)

**注意力替代方案**（Attention alternatives）：随着上下文长度不断增大，注意力计算的代价急剧攀升——我们该如何控制这些成本？

- **左图（2018–2025 年 LLM 上下文窗口尺寸演进，对数纵轴）**：
  - 展示 Anthropic、Google、Meta AI、OpenAI 等机构模型的上下文窗口随发布时间（Release Date）的指数级扩张。
  - 早期停留在千级 token：GPT-1（约 512）、GPT-2（1,000）、GPT-3（2,000）；2022–2023 年跃升至万级与十万级：GPT-3.5（16K）、GPT-4-32K（32K）、Claude 1.2（100K）、Claude 2.1（200K）。
  - 2024 年由 Gemini 1.5 Flash（1M）与 Gemini 1.5 Pro（2M）率先突破**首个百万级上下文窗口**（First 1M+ Context Window）；2025 年由 Llama 4 (Scout) 进一步推进至**首个千万级上下文窗口**（First 10M+ Context Window）。
- **右图（注意力层与前馈网络耗时随序列长度变化）**：
  - 横轴为序列长度（0 至 16,000），纵轴为耗时（ms）。
  - **前馈网络**（Feed-forward，蓝色堆叠区域）耗时随序列长度 $n$ 呈线性增长，在 16,000 处约 165 ms；
  - **注意力层**（Attention，橙色堆叠区域）耗时随 $n$ 呈平方级膨胀，在 16,000 处总耗时超过 600 ms，注意力独占超 70% 的运行时间。
- **参考文献链接**：`https://www.meibel.ai/post/understanding-the-impact-of-increasing-llm-context-windows`

---

### Slide 03 · 控制注意力成本的“基础”工具箱

![Slide 03：局部与全局注意力结合及系统工程优化](/assets/slides/lec04/slide-03.jpg)

**“基础”工具箱**（The 'basic' toolkit）包含两类最直接的工程优化路径：

1. **结合局部与全局注意力**（Combine local + global attention）：
   - **左上图（Sparse Transformer 稀疏模式）**：对比 (a) 标准稠密因果 Transformer（完整下三角注意力矩阵）、(b) 跨步稀疏 Transformer（Strided，结合局部行注意力与固定步长列注意力）以及 (c) 固定模式稀疏 Transformer（Fixed，块内局部注意力加固定锚点列）。
   - **左下图（现代交错局部/全局架构示意）**：连续堆叠 4 层**局部滑动窗口注意力**（Local Attention / Sliding Window Attention）后穿插 1 层**全局注意力**（Global Attention），且最后一层恒为全局注意力；同时配合 **p-RoPE**（部分维度施加旋转位置编码）、宽度翻倍（dimensionality ×2）以及每 8 个 Query 共享 1 组 Key/Value（Keys = Values, 8 Queries per Key）等设计压缩长程开销。
2. **系统工程优化**（Systems engineering）：
   - **右图（A100 80GB SXM4 上 Attention 前向 + 反向吞吐对比，单位 TFLOPs/s）**：
     - 序列长度从 512 增至 16k 时，原生 PyTorch 仅维持 36–46 TFLOPs/s，且在 16k 发生显存溢出（OOM）；
     - xFormers 约 68–77 TFLOPs/s，FlashAttention（CUDA）达 91–110 TFLOPs/s，FlashAttention Triton 达 90–102 TFLOPs/s；
     - **FlashAttention-2** 在 512 时达 132 TFLOPs/s，在 2k/4k/8k/16k 下分别飙升至 162、171、175、176 TFLOPs/s。
3. **引出核心问题**：但如果我们希望获得更激进、潜在收益更大的复杂度突破呢？

---

### Slide 04 · 线性注意力的矩阵结合律重排

![Slide 04：线性注意力的结合律重排与复杂度推导](/assets/slides/lec04/slide-04.jpg)

考虑标准注意力计算，设 $Q \in \mathbb{R}^{n \times d_k}$，$K \in \mathbb{R}^{n \times d_k}$，$V \in \mathbb{R}^{n \times d_v}$：

$$
\mathrm{Attn}(Q, K, V) = \rho(Q K^\top) V
$$

由于必须显式计算 $Q K^\top \in \mathbb{R}^{n \times n}$，该操作对序列长度 $n$ 呈平方级复杂度（计算 $Q K^\top$ 需要 $n^2 d_k$ 量级运算）。当非线性归一化函数 $\rho$ 取恒等映射（identity）时，能否做得更好？利用矩阵乘法结合律调整计算次序：

$$
(Q K^\top) V = Q (K^\top V)
$$

这一看似“极其朴素”的代数重排却至关重要：总计算量从平方级的 $n^2 d_k + n^2 d_v$ 降至与序列长度 $n$ 成正比的 $2 n d_v d_k$（先计算 $d_k \times d_v$ 维度的 $K^\top V$，再与 $Q$ 相乘，彻底省去 $n \times n$ 注意力矩阵的构造）。

- **底部参考文献**：`[Shen et al. 2018, Katharopoulos 2020 提出基于核特征映射的版本；同时与快速权重程序员（Fast Weight Programmers）等思想紧密相关]`

---

### Slide 05 · 线性注意力的循环形式与二象性

![Slide 05：线性注意力的 RNN 循环等价形式与训练推理二象性](/assets/slides/lec04/slide-05.jpg)

回顾纯线性注意力中的乘法结合律重排：

$$
(Q K^\top) V = Q (K^\top V)
$$

它不仅具备线性时间复杂度，更关键的是它完全等价于一个**循环神经网络**（RNN）的递推形式：

$$
S_t = S_{t-1} + k_t v_t^\top \quad \text{且} \quad y_t = q_t^\top S_t
$$

这种“**二象性**”（duality）带来双重优势：
- **训练阶段高效**：可采用并行的矩阵/二次形式（parallel, quadratic form）充分压榨 GPU 并行算力；
- **推理阶段高效**：可切换为串行的线性时间循环形式（serial, linear form），仅维护固定大小的矩阵隐状态 $S_t \in \mathbb{R}^{d_k \times d_v}$，每步解码时间与显存均为常数级。

- **右下角注记**：若对历史隐状态 $S_{t-1}$ 乘以固定衰减系数 $\gamma$（即 $S_t = \gamma S_{t-1} + k_t v_t^\top$），即可得到 **RetNet**。

---

### Slide 06 · MiniMax-M1：7:1 混合线性注意力实践

![Slide 06：MiniMax-M1 基准表现、FLOPs 扩展曲线与 7:1 混合架构](/assets/slides/lec04/slide-06.jpg)

**MiniMax-M1**（以及此前的 minimax-text-01）采用 **7:1 混合线性注意力**（7 层线性注意力搭配 1 层全量 Softmax 注意力）。模型整体性能强劲，并在上下文长度扩展时呈现出近似线性的计算量增长。

- **左上柱状图（多基准准确率对比）**：将 MiniMax-M1（红色实心柱）与闭源模型（OpenAI o3、Gemini-2.5 Pro、Claude 4 Opus、Seed-Thinking-v1.5）及开源模型（DeepSeek-R1、DeepSeek-R1-0528、Qwen3-235B-A22B）并列对比：
  - AIME 2024：86.0%；LiveCodeBench：65.0%；SWE-bench Verified：56.0%；TAU-bench：62.8%；长上下文 MRCR (4-needle)：73.4%（明显领先同组开源全注意力模型）。
- **右上折线图（FLOPs 随生成长度变化）**：生成长度从 0 延展至 128K 时，DeepSeek R1（绿线）与 Qwen3-235B-A22B（橙线）的 FLOPs 呈陡峭的二次方攀升（128K 时分别达约 $7.0 \times 10^{16}$ 与 $4.5 \times 10^{16}$），而 MiniMax-M1（红线）几乎保持平缓的线性增长（128K 时仅约 $1.7 \times 10^{16}$）。
- **下方消融表（Softmax vs Hybrid-lightning）**：

| Arch. | BBH ↑ | DROP ↑ | MMLU ↑ | CMMLU ↑ | MATH ↑ | GSM8k ↑ | ARC-C ↑ | WG ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Softmax | 28.2 | 27.4 | 49.3 | **47.3** | 4.6 | **18.8** | 46.4 | 65.6 |
| Hybrid-lightning | **32.2** | **29.0** | **49.5** | 46.0 | **6.8** | 18.5 | **47.4** | **67.5** |

- **右侧架构图**：由 $M\times$ 层 `Lightning Attention + MoE`（内部对 $Q, K, V$ 经 SiLU 激活、结合分块线性计算与 RMSNorm 后与 Sigmoid 门控 $G$ 相乘并经线性输出）与 $1\times$ 层 `Softmax Attention + MoE`（路由器按 $K=2$ 激活 FFN 专家）交替堆叠，各子层配备 RMSNorm 与残差缩放因子 $\alpha$。

---

### Slide 07 · 从线性注意力到 Mamba-2

![Slide 07：从线性注意力推广至 Mamba-2 的状态空间对偶公式与块结构](/assets/slides/lec04/slide-07.jpg)

将线性注意力稍作推广，引入**随位置变化的状态衰减权重**（per-position weights）：

- **线性注意力**（Linear attention）：

$$
S_t = S_{t-1} + k_t v_t^\top \quad \text{且} \quad y_t = q_t^\top S_t
$$

- **Mamba-2**：

$$
S_t = \gamma_t S_{t-1} + k_t v_t^\top \quad \text{且} \quad y_t = q_t^\top S_t + v_t^\top D, \quad \text{其中 } \gamma_t = f(x_t)
$$

- **机制解读**：Mamba-2 原论文给出了大量理论推导来论证该形式（结构化状态空间对偶），但从核心力学上看，本质是通过依赖当前输入 $x_t$ 的**门控衰减** $\gamma_t = f(x_t)$（配合直连跳接项 $v_t^\top D$）增强线性注意力的表达能力——门控机制（gating）往往非常有效。
- **保留二象性**：由于 $\gamma_t$ 仅由当前输入 $x_t$ 决定，训练时可先并行计算全序列的 $\gamma_t$，再应用二象性分块算法并行训练。
- **底部结构对比图**：左侧为 **Sequential Mamba Block**（Mamba-1 串行结构，先经卷积和激活再分别投影生成 $A, B, C$）；右侧为 **Parallel Mamba Block**（Mamba-2 并行结构，在块入口一次性并行投影出 $A, X, B, C$ 与门控分支，在 SSM 输出经门控乘法后额外接归一化圆圈 `N` 再输出投影）。图例标明绿色梯形为线性投影、蓝色矩形为序列变换、圆圈为非线性操作（激活、归一化、逐元素乘法）。

---

### Slide 08 · Nemotron 3：Mamba-2 与注意力混合架构

![Slide 08：Nemotron-3-Nano-30B-A3B 架构图与准确率/吞吐基准](/assets/slides/lec04/slide-08.jpg)

**Nemotron 3** 采用大约 **3:1 比例的 Mamba-2 与注意力混合架构**，在推理质量上与同类纯 Transformer 模型持平甚至更优，同时显著提升吞吐。

- **Figure 1（Nemotron-3-Nano-30B-A3B 架构流）**：主体为交替堆叠的 Mamba-2 与 MoE 层，穿插极少数自注意力层。具体排布依次为：`[Mamba-2 → MoE → Mamba-2 → MoE → Mamba-2 → Attention → MoE] × 5` → `[Mamba-2 → MoE] × 3` → `[Mamba-2 → Attention → MoE] × 1` → `[Mamba-2 → MoE] × 4`。
- **Figure 2（准确率与吞吐量对比）**：将 **Nemotron-3-Nano-30B-A3B**（绿柱）与 Qwen3-30B-A3B-Thinking-2507（蓝柱）、GPT-OSS-20B-A4B（灰柱）对比：
  - **准确率（Accuracy, %）**：Arena-Hard-v2-Avg（67.7 vs 57.8 / 48.5）、AIME25（无工具 89.1 / 带工具 99.2 vs 85.0 / 98.7）、IFBench（71.5 vs 51.0 / 65.0）、$\tau^2$-Bench（49.0 vs 47.7 / 47.5）、SWE-Bench（38.8 vs 22.0 / 34.0）、LCB v6（68.2 vs 66.0 / 61.0）、RULER @ 1M 超长上下文（86.3 vs 77.5 / N/A）。
  - **相对吞吐量（Throughput，ISL/OSL 8k/16k）**：Nemotron-3-Nano-30B-A3B 达到 **3.3×** 相对吞吐（以 Qwen3-30B-A3B 为 1.0×，GPT-OSS-20B 为 1.5×）。

---

### Slide 09 · Gated DeltaNet 及其家族

![Slide 09：Gated DeltaNet 状态更新与选择性擦除机制](/assets/slides/lec04/slide-09.jpg)

将状态递推进一步推广：**同时对输入施加门控，并按当前键方向选择性擦除历史状态**。

- **回顾 Mamba-2**：

$$
S_t = \gamma_t S_{t-1} + k_t v_t^\top \quad \text{且} \quad y_t = q_t^\top S_t + v_t^\top D, \quad \gamma_t = f(x_t)
$$

- **Gated DeltaNet**：

$$
S_t = \gamma_t \left(I - \beta_t k_t k_t^\top\right) S_{t-1} + \beta_t k_t v_t^\top \quad \text{且} \quad y_t = q_t^\top S_t
$$

其中 $\gamma_t = f(x_t)$、$\beta_t = f(x_t)$ 均为输入依赖的门控标量。

- **两项关键能力**：
  1. 引入“**空操作**”（no input operation）输入门控：当 $\beta_t = 0$ 时不写入新键值；
  2. 通过 Householder 风格算子 $(I - \beta_t k_t k_t^\top)$ **擦除**（erase）历史状态中沿当前键 $k_t$ 方向的旧记忆，再用新的 $k_t v_t^\top$ 覆盖更新。
- **理论关联**：与各类**快速权重编程**（Fast Weight Programming）及**测试时训练**（Test-Time Training, TTT）思想存在紧密联系（等价于对在线联想记忆做一步带权重衰减的梯度下降更新）。

---

### Slide 10 · Qwen 3.5 / Qwen3-Next：3:1 GDN 混合架构

![Slide 10：Qwen3-Next 3:1 GDN/注意力混合架构、基准分数与长上下文解码吞吐](/assets/slides/lec04/slide-10.jpg)

最新的 **Qwen 3.5 / Qwen3-Next** 系列采用 **3:1 的 Gated DeltaNet（GDN）与注意力混合架构**，再次验证了“合理的高水准模型性能 + 优异的长上下文推理特性”。

- **左图（3:1 混合块内部结构）**：
  - **$3\times$ Gated DeltaNet + MoE 块**：使用 Zero-Centered RMSNorm；GDN 内部分别线性投影并卷积处理 $q, k, v$（对 $q, k$ 做 L2 归一化），另行投影标量衰减 $\alpha$ 与更新率 $\beta$ 送入 **Gated Delta Rule**，经 Zero-Centered RMSNorm 后与 SiLU 输出门控相乘并线性映射输出。
  - **$1\times$ Gated Attention + MoE 块**：标准缩放点积注意力配合 Partial RoPE（部分旋转位置编码）、对 $q, k$ 施加 Zero-Centered RMSNorm，并在输出端乘以 Sigmoid 门控分支（Output Gate）。
- **中图（基准表现对比）**：Qwen3-Next-80B-A3B-Thinking（红柱）在 SuperGPQA（60.8）、AIME25（87.8）、LiveCodeBench v6（68.7）、Arena-Hard v2（63.3）、LiveBench（76.6）上与 Gemini-2.5-Flash-Thinking、Qwen3-32B-Thinking、Qwen3-30B-A3B-Thinking-2507 相比表现亮眼。
- **右图（归一化解码吞吐量 vs 上下文长度）**：以 Qwen3-32B 为 1× 基准，Qwen3-30B-A3B（绿虚线）在 4K 至 128K 恒定保持约 3× 加速；而 **Qwen3-Next-80B-A3B**（紫实线）随上下文拉长加速比持续扩大，在 4K/8K/16K/32K/64K/128K 分别达到约 3.3×、5×、8.2×、10×、10.2× 及 **11×** 以上。

---

### Slide 11 · 混合线性注意力的系统性消融分析

![Slide 11：混合线性注意力系统分析论文、状态更新公式总表与 RULER 召回率曲线](/assets/slides/lec04/slide-11.jpg)

虽然严格受控的大规模消融实验仍不算多，但已有实证表明在**较小的混合比例**（如 3:1 或 6:1）下即可保持极低的损失与强劲的长程召回能力。

- **左上（引用论文）**：ByteDance Seed 与 UC Santa Cruz 联合发表 *A Systematic Analysis of Hybrid Linear Attention*（Dustin Wang, Rui-Jie Zhu 等）。
- **右上表（线性注意力 / RNN 家族状态更新与读出规则汇总）**：

| 类别与模型 | 状态更新规则（$S_t$ 或 $h_t$） | 读出规则（$o_t$） |
| :--- | :--- | :--- |
| **向量隐状态（经典/门控 RNN）** | | |
| HGRN | $h_t = \alpha_t \odot h_{t-1} + (1 - \alpha_t) \odot v_t$ | $o_t = h_t \odot q_t$ |
| Hawk (RG-LRU) | $h_t = r_t h_{t-1} + i_t \odot x_t$ | $o_t = h_t \odot q_t$ |
| **外积矩阵隐状态** | | |
| RetNet / Lightning | $S_t = \gamma S_{t-1} + v_t k_t^\top$ | $o_t = S_t q_t$ |
| GLA | $S_t = S_{t-1} \odot (1 \alpha_t^\top) + v_t k_t^\top$ | $o_t = S_t q_t$ |
| Mamba-2 | $S_t = \gamma_t S_{t-1} + v_t k_t^\top$ | $o_t = S_t q_t$ |
| RWKV-6 | $S_t = S_{t-1}\mathrm{Diag}(\alpha_t) + v_t k_t^\top$ | $o_t = (S_{t-1} + (d \odot v_t) k_t^\top) q_t$ |
| HGRN-2 / MetaLA | $S_t = S_{t-1}\mathrm{Diag}(\alpha_t) + v_t (1 - \alpha_t)^\top$ | $o_t = S_t q_t$ |
| **Delta 规则 / 可控遗忘家族** | | |
| DeltaNet | $S_t = S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ | $o_t = S_t q_t$ |
| Gated DeltaNet | $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ | $o_t = S_t q_t$ |

- **左下四宫格（Figure 4：RULER 子任务随混合比例变化）**：对比 DeltaNet、GLA、GatedDeltaNet、HGRN2 与纯 Transformer 基线（虚线）在 Single-Key、Multi-Key、QA、CWE & FWE 四类子任务上随线性:全量比例（3-1、6-1、12-1、24-1、pure）的准确率变化（注：RetNet 与 HGRN 因召回结果过低未绘制）。
- **右下折线图（平均 RULER 召回率 vs 线性:全量比例）**：在 3-1 与 6-1 等较小比例下，Gated DeltaNet 等混合模型可追平甚至略超纯 Transformer 基线（虚线约 0.42）；一旦变为纯线性（pure），召回率显著下滑。

---

### Slide 12 · 混合架构之外的另一路径：稀疏适配（DSA）

![Slide 12：DeepSeek Sparse Attention (DSA) 闪电索引器与细粒度 token 选择公式](/assets/slides/lec04/slide-12.jpg)

**替代混合架构的思路：稀疏适配**（sparse adaptation）——不再对每个历史 token 都做全量注意力，而是执行**稀疏注意力**（DeepSeek Sparse Attention, DSA）。

- **DSA 原型组成**（摘自原论文描述）：包含两大核心模块——**闪电索引器**（lightning indexer）与**细粒度 token 选择机制**（fine-grained token selection mechanism）。
- **闪电索引器得分公式（式 1）**：计算当前查询 token $\mathbf{h}_t \in \mathbb{R}^d$ 与任意历史 token $\mathbf{h}_s \in \mathbb{R}^d$ 之间的索引分数 $I_{t,s}$，用于决定哪些历史 token 被选中：

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \mathrm{ReLU}\!\left(\mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I\right) \qquad (1)
$$

其中 $H^I$ 为索引器头数；$\mathbf{q}_{t,j}^I \in \mathbb{R}^{d^I}$ 与标量权重 $w_{t,j}^I \in \mathbb{R}$ 由查询 token $\mathbf{h}_t$ 派生；$\mathbf{k}_s^I \in \mathbb{R}^{d^I}$ 由历史 token $\mathbf{h}_s$ 派生。出于吞吐量考量选用 ReLU 激活；由于索引器头数极少且可直接以 **FP8** 精度实现，其计算效率极高。

- **细粒度 token 选择与稀疏注意力输出（式 2）**：对每个查询 token $\mathbf{h}_t$，仅检索索引得分排名前 $k$ 的历史键值条目 $\{\mathbf{c}_s\}$ 参与注意力计算：

$$
\mathbf{u}_t = \mathrm{Attn}\!\left(\mathbf{h}_t, \left\{\mathbf{c}_s \mid I_{t,s} \in \mathrm{Top\text{-}k}(I_{t,:})\right\}\right) \qquad (2)
$$

- **工程亮点**：
  - 索引器可以做到极其轻量，从而带来可观的速度与成本收益；
  - 支持在**稠密短上下文预训练完成后进行“事后”适配**（post hoc adapted），无需从零按稀疏结构重训。

---

### Slide 13 · DSA 实测表现：DeepSeek-V3.2 与 GLM-5

![Slide 13：DeepSeek-V3.2 与 GLM-5 基准对比、DSA 成本曲线与 RULER 消融表](/assets/slides/lec04/slide-13.jpg)

展示 **DSA（DeepSeek Sparse Attention）** 在 DeepSeek-V3.2 与 GLM-5 等前沿模型中的实际性能与成本收益：

- **左上图（DeepSeek-V3.2 基准表现）**：对比 DeepSeek-V3.2-Speciale、DeepSeek-V3.2-Thinking 与 GPT-5-High、Claude-4.5-Sonnet、Gemini-3.0-Pro：
  - **推理能力**：AIME 2025（96.0% / 93.1%）、HMMT 2025（99.2% / 90.2%）、HLE（30.6% / 25.1%）、Codeforces 积分（2701 / 2386）；
  - **智能体能力**：SWE Verified（73.1%）、Terminal Bench 2.0（46.4%）、$\tau^2$-Bench（80.3%）、Tool Decathlon（35.2%）。
- **右上图（GLM-5 基准表现）**：对比 GLM-5 与 DeepSeek-V3.2、Claude Opus 4.5、Gemini 3 Pro、GPT-5.2 (xhigh)：Humanity's Last Exam（带工具 50.4% / 无工具 30.5%）、SWE-bench Verified（77.8%）、SWE-bench Multilingual（73.3%）、Terminal-Bench 2.0（56.2%）、BrowseComp（75.9%）、MCP-Atlas（67.8%）、$\tau^2$-Bench（89.7%）、Vending Bench 2（4,432 美元）。
- **左下图（每百万 token 成本 vs token 位置，0K–128K）**：对比稠密基线 DeepSeek-V3.1-Terminus（蓝线）与采用 DSA 的 DeepSeek-V3.2（橙线）：
  - **(a) Prefilling 预填充阶段**：128K 位置处成本从约 0.67 美元/百万 token 压降至约 0.19 美元/百万 token；
  - **(b) Decoding 解码阶段**：128K 位置处成本从约 2.15 美元/百万 token 压降至约 0.27 美元/百万 token，随长度增长几乎呈水平趋势。
- **右下表（Table 6：GLM-4.7-Flash 接入 DSA 后的 RULER 长上下文消融）**：仅预热训练索引器（冻结基座模型）会在 128K 掉点至 71.35，而联合继续训练 150B token 的完整 DSA 几乎无损追平稠密基线，并在 16K–64K 反超：

| 模型变体 | 4K | 8K | 16K | 32K | 64K | 128K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GLM-4.7-Flash | 97.44 | 96.72 | 95.83 | 92.96 | 85.34 | 79.21 |
| GLM-4.7-Flash + DSA warmup（仅训索引器） | 97.51 | 96.54 | 95.40 | 90.09 | 84.05 | 71.35 |
| GLM-4.7-Flash + DSA（联合训练 150B tokens） | 96.77 | 96.25 | 96.69 | 93.45 | 87.06 | 78.86 |

---

## 二、混合专家模型（MoE）动机与实证进展（Slide 14–24）

### Slide 14 · 混合专家模型（MoE）行业全景

![Slide 14：主流 MoE 大模型生态全景图](/assets/slides/lec04/slide-14.jpg)

进入本讲第二大部分——**混合专家模型**（Mixture of Experts, MoE），幻灯片汇总了近年来推动 MoE 成为主流范式的代表性工作：

- **GPT-4 (?)**：左上图引用社区流传的扩展曲线（标注 `GPT-MoE-1.8T`，高于 MT-NLG 530B、Chinchilla、GPT3-175B 等），暗示 GPT-4 采用了万亿级稀疏 MoE 架构；
- **Mistral AI（Mixtral 8x22B）**：中上方展示 Mistral 官方通过磁力链接（magnet torrent）直接开源 Mixtral-8x22B 的标志性推文；
- **xAI Grok**：右上展示 Grok 标识（Grok-1 为 314B 稀疏 MoE）；
- **DeepSeek 系列**：中部并列展示 *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models* 与 *DeepSeek-V3 Technical Report*；
- **Meta Llama 4**：左下展示 Llama 4 发布页，包含 **Llama 4 Behemoth**（288B 激活参数、16 专家、2T 总参数）、**Llama 4 Maverick**（17B 激活参数、128 专家、400B 总参数）与 **Llama 4 Scout**；
- **OLMoE**：右下展示 AllenAI 等机构发表的完全开源 MoE 论文 *OLMoE: Open Mixture-of-Experts Language Models*。

---

### Slide 15 · 什么是 MoE？

![Slide 15：稠密 Transformer 与稀疏 MoE Transformer 架构对比](/assets/slides/lec04/slide-15.jpg)

- **核心定义**：将原本单个庞大的前馈网络（FFN）替换为**多个**大型前馈网络（专家），并在前端加一层**选择器**（selector / router）。
- **核心特性**：你可以在**不增加单步计算量**（FLOPs）的前提下，大幅扩增专家数量与模型总参数量。
- **架构对比图（引自 Fedus et al. 2022）**：
  - **左图（Dense Model 稠密模型）**：token $x_1$（`"The"`）与 $x_2$（`"Dog"`）经过 Self-Attention 与 Add + Normalize 后，全部送入同一个共享的 FFN 模块。
  - **右图（Sparse Model 稀疏 MoE 模型）**：将 FFN 层替换为 Sparse FFN Layer（图中含 FFN 1–FFN 4 四个专家）；token `"The"` 被路由至 **FFN 2**，token `"Dog"` 被路由至 **FFN 1**，各 token 仅激活被选中的专家，再经残差连接与归一化输出 $y_1, y_2$。

---

### Slide 16 · MoE 流行的原因（一）：同 FLOPs 下更多参数效果更好

![Slide 16：Switch Transformer 专家数扩展对测试损失与负对数困惑度的提升](/assets/slides/lec04/slide-16.jpg)

**为什么 MoE 越来越流行？** 第一条理由：**相同 FLOPs 预算下，参数量越多，模型效果越好**（Same FLOP, more param does better）。

- **左图（Test Loss vs Sparse Model Parameters，引自 Fedus et al. 2022）**：保持每个 token 的激活计算量不变，随着专家数量从 `1e`（稠密基线）依次倍增至 `2e`、`4e`、`8e`、`16e`、`32e`、`64e`、`128e` 直至 `256e`（总参数超 $10^{10}$），测试集损失从 6.0 持续单调下降至 4.85 以下。
- **右图（Neg Log Perplexity vs Training Step）**：在相同训练步数（最高 $4.5 \times 10^5$ 步）下，Switch-Base（16e、32e、64e、128e）的负对数困惑度（越高越好）全程大幅领先同计算量的稠密基线 T5-Base，且专家越多曲线越高。

---

### Slide 17 · MoE 流行的原因（二）：训练收敛显著更快

![Slide 17：Switch Transformer 7 倍墙钟加速与 OLMoE 相比稠密模型的算力与时间优势](/assets/slides/lec04/slide-17.jpg)

**为什么 MoE 越来越流行？** 第二条理由：**训练 MoE 模型更快**（Faster to train MoEs）。

- **左图（Switch Transformer 墙钟时间加速）**：以训练时间（Training Time）为横轴、负对数困惑度为纵轴，Switch-Base（32e、64e、128e）达到 T5-Base 训练 350 单位时间才取得的精度仅需约 50 单位时间，实现 **7× 墙钟加速**（7x Speedup）。
- **右图（Figure 4，引自 OLMoE）**：在 128 块 H100 GPU 上对比 1.3B 稠密模型（蓝线）与 1.3B 激活 / 6.9B 总参数的 MoE 模型（粉线）：
  - **按训练 token 数（10B–130B）对比**：MoE 在 Training loss、Validation loss (C4) 与 HellaSwag 上全面领先，达到相同 HellaSwag 分数所需 FLOPs 或 token 数减少约 **3 倍**（~3x less FLOPs or tokens）。
  - **按实际墙钟训练时间（1–7 小时）对比**：即便计入跨卡路由通信开销，MoE 达到同等 HellaSwag 精度依然快约 **2 倍**（~2x faster）。

---

### Slide 18 · MoE 流行的原因（三）：对比稠密模型极具性价比竞争力

![Slide 18：主流模型激活参数量与 MMLU 性能散点图](/assets/slides/lec04/slide-18.jpg)

**为什么 MoE 越来越流行？** 第三条理由：**相比同等算力的稠密模型具有极强竞争力**（Highly competitive vs dense equivalents）。

- **散点图（纵轴为 MMLU 性能，横轴为激活参数量 Activated Parameters，单位十亿）**：
  - 展示了 LLaMA 1（33B、65B）、LLaMA 2（13B、34B、70B）、LLaMA 3（8B、70B）、Mistral 7B、Qwen1.5（32B、72B）、Command R / R+、DeepSeek 67B 等稠密家族，以及 Mixtral 8x7B / 8x22B、DBRX、Grok-1、DeepSeek-V2 等 MoE 模型。
  - 处于图最左上角帕累托前沿的是 **DeepSeek-V2**（红星）：仅以约 **21B 激活参数**即取得近 79 的 MMLU 成绩，与需要 70B 激活参数的稠密旗舰 LLaMA 3 70B 几乎持平，同时大幅超越激活量相近的 LLaMA 3 8B（66.6）与 Mixtral 8x7B（70.6）。

---

### Slide 19 · MoE 流行的原因（四）：天然适配多设备并行

![Slide 19：MoE Transformer 编码器跨多设备专家放置与 All-to-All 通信示意](/assets/slides/lec04/slide-19.jpg)

**为什么 MoE 越来越流行？** 第四条理由：**能够优雅地并行扩展到大量设备上**（Parallelizable to many devices）。

- **左半图（逻辑视角：MoE Transformer Encoder）**：在标准 Transformer 编码器中，交替排列传统前馈网络层与 MoE 稀疏层（内部包含门控模块 Gating 以及 $\mathrm{FFN}_1 \dots \mathrm{FFN}_E$ 共 $E$ 个专家），堆叠 $(N/2)\times$ 组。
- **右半图（多卡物理部署视角：with device placement）**：
  - 数据分片（shard 1 至 shard $E$）分别落在 Device 1 至 Device $E$ 上，每台设备独立持有完整的 Self-Attention 与普通 FFN 副本（数据并行）；
  - 而在 MoE 层，每个专家 $\mathrm{FFN}_1 \dots \mathrm{FFN}_E$ 按模型并行（专家并行）切分放置在不同设备上，由各卡上的 Gating 决定目标专家后，通过 **All-to-All Dispatch** 将 token 路由到目标设备计算，完成后再经 **All-to-All Combine** 汇聚回原设备继续后续层计算。

---

### Slide 20 · 西方团队的代表性 MoE 成果

![Slide 20：Llama 4 Maverick 与 OpenAI gpt-oss 系列基准成绩对比](/assets/slides/lec04/slide-20.jpg)

**MoE 已成为性能最强的开源权重模型主力军，且推理速度极快**（MoEs are most of the highest-performance open models, and are quite quick）。

- **左表（Llama 4 Maverick 多模态与推理基准及推理成本对比）**：

| 类别 / 基准 | Llama 4 Maverick | Gemini 2.0 Flash | DeepSeek v3.1 | GPT-4o |
| :--- | :---: | :---: | :---: | :---: |
| 推理成本（每百万输入/输出 token，3:1 混合） | 0.19–0.49 美元 | **0.17 美元** | 0.48 美元 | 4.38 美元 |
| MMMU（图像推理） | **73.4** | 71.7 | 无多模态支持 | 69.1 |
| MathVista（图像推理） | **73.7** | 73.1 | 无多模态支持 | 63.8 |
| ChartQA（图像理解） | **90.0** | 88.3 | 无多模态支持 | 85.7 |
| DocVQA test（图像理解） | **94.4** | — | 无多模态支持 | 92.8 |
| LiveCodeBench（编程） | 43.4 | 34.5 | **45.8 / 49.2** | 32.3 |
| MMLU Pro（推理与知识） | 80.5 | 77.6 | **81.2** | — |
| GPQA Diamond（推理与知识） | **69.8** | 60.1 | 68.4 | 53.6 |

- **右图（Humanity's Last Exam，OpenAI 开源 MoE 模型对比）**：横轴依次为 `gpt-oss-120b (with tools)` 19.0%、`gpt-oss-120b (without tools)` 14.9%、`gpt-oss-20b (with tools)` 17.3%、`gpt-oss-20b (without tools)` 10.9%、`o3 (with tools)` 24.9%、`o4-mini (with tools)` 17.7%、`o3-mini (without tools)` 13.4%。

---

### Slide 21 · 早期中文社区 MoE 成果：Qwen

![Slide 21：Qwen1.5-MoE-A2.7B 与 7B 稠密模型基准及参数量对比表](/assets/slides/lec04/slide-21.jpg)

中国的大模型团队在**较小激活参数规模**上也开展了大量 MoE 探索。

- **左表（基准性能对比）**：

| Model | MMLU | GSM8K | HumanEval | Multilingual | MT-Bench |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Mistral-7B | 64.1 | 47.5 | 27.4 | 40.0 | 7.60 |
| Gemma-7B | 64.6 | 50.9 | 32.3 | - | - |
| Qwen1.5-7B | 61.0 | 62.5 | 36.0 | 45.2 | 7.60 |
| DeepSeekMoE 16B | 45.0 | 18.8 | 26.8 | - | 6.93 |
| Qwen1.5-MoE-A2.7B | 62.5 | 61.5 | 34.2 | 40.8 | 7.17 |

- **右表（总参数与激活参数量，单位十亿）**：

| Model | #Parameters | #(Activated) Parameters |
| :--- | :---: | :---: |
| Mistral-7B | 7.2 | 7.2 |
| Qwen1.5-7B | 7.7 | 7.7 |
| Gemma-7B | 8.5 | 7.8 |
| DeepSeekMoE 16B | 16.4 | 2.8 |
| Qwen1.5-MoE-A2.7B | 14.3 | 2.7 |

可见 **Qwen1.5-MoE-A2.7B** 仅凭 2.7B 激活参数便在多数基准上追平 7B 级稠密模型。

---

### Slide 22 · 早期中文社区 MoE 消融：DeepSeek

![Slide 22：DeepSeekMoE 同算力下 Dense、Hash Layer 与 Switch 消融对比表](/assets/slides/lec04/slide-22.jpg)

同时也有非常扎实的严格受控消融实验表明，MoE 在相同计算量下普遍优于稠密模型：

| 指标（Metric） | # Shot | Dense | Hash Layer | Switch |
| :--- | :---: | :---: | :---: | :---: |
| 总参数量（# Total Params） | N/A | 0.2B | 2.0B | 2.0B |
| 激活参数量（# Activated Params） | N/A | 0.2B | 0.2B | 0.2B |
| 每 2K token FLOPs | N/A | 2.9T | 2.9T | 2.9T |
| 训练 token 数 | N/A | 100B | 100B | 100B |
| Pile (Loss) ↓ | N/A | 2.060 | 1.932 | **1.881** |
| HellaSwag (Acc.) | 0-shot | 38.8 | 46.2 | **49.1** |
| PIQA (Acc.) | 0-shot | 66.8 | 68.4 | **70.5** |
| ARC-easy (Acc.) | 0-shot | 41.0 | 45.3 | **45.9** |
| ARC-challenge (Acc.) | 0-shot | 26.0 | 28.2 | **30.2** |
| RACE-middle (Acc.) | 5-shot | 38.8 | 38.8 | **43.6** |
| RACE-high (Acc.) | 5-shot | 29.0 | 30.0 | **30.9** |
| HumanEval (Pass@1) | 0-shot | 0.0 | 1.2 | **2.4** |
| MBPP (Pass@1) | 3-shot | 0.2 | **0.6** | 0.4 |
| TriviaQA (EM) | 5-shot | 4.9 | 6.5 | **8.9** |
| NaturalQuestions (EM) | 5-shot | 1.4 | 1.4 | **2.5** |

在完全锁定激活参数（0.2B）、单步 FLOPs（2.9T）与训练量（100B tokens）的前提下，即便仅使用无学习的静态哈希路由（Hash Layer）也大幅优于 Dense，而引入可学习门控的 Switch MoE 在几乎所有任务上进一步拉开差距。

---

### Slide 23 · 近期 MoE 标杆成果：DeepSeek-V3

![Slide 23：DeepSeek-V3 与主流开源及闭源旗舰模型基准对比柱状图](/assets/slides/lec04/slide-23.jpg)

柱状图对比了 **DeepSeek-V3**（蓝斜纹柱）与 DeepSeek-V2.5、Qwen2.5-72B-Inst、Llama-3.1-405B-Inst、GPT-4o-0513 及 Claude-3.5-Sonnet-1022 六大模型的表现：

| 基准测试（指标） | DeepSeek-V3 | DeepSeek-V2.5 | Qwen2.5-72B-Inst | Llama-3.1-405B-Inst | GPT-4o-0513 | Claude-3.5-Sonnet-1022 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MMLU-Pro (EM) | **75.9** | 66.2 | 71.6 | 73.3 | 72.6 | 78.0 |
| GPQA-Diamond (Pass@1) | **59.1** | 41.3 | 49.0 | 51.1 | 49.9 | 65.0 |
| MATH 500 (EM) | **90.2** | 74.7 | 80.0 | 73.8 | 74.6 | 78.3 |
| AIME 2024 (Pass@1) | **39.2** | 16.7 | 23.3 | 23.3 | 9.3 | 16.0 |
| Codeforces (Percentile) | **51.6** | 35.6 | 24.8 | 25.3 | 23.6 | 20.3 |
| SWE-bench Verified (Resolved) | **42.0** | 22.6 | 23.8 | 24.5 | 38.8 | 50.8 |

DeepSeek-V3 在所有开源模型中全面领先，在数学（MATH 500、AIME 2024）与算法竞赛（Codeforces）上显著超越 GPT-4o 与 Claude-3.5-Sonnet。

---

### Slide 24 · 为何 MoE 此前未能更早普及？

![Slide 24：MoE 基础设施复杂度引用与训练不稳定发散曲线](/assets/slides/lec04/slide-24.jpg)

尽管优势显著，MoE 过去存在两大门槛：

1. **基础设施复杂，且优势高度依赖多节点集群**（Infrastructure is complex / advantages on multi node）：
   - **引用框（Fedus et al. 2022）完整中译**：“从宏观来看，只有当你拥有大量加速器（如 GPU/TPU）来承载稀疏性带来的全部额外参数时，稀疏模型才具备优势。通常模型采用数据并行训练，不同机器处理不同的训练/推理数据分片；现在，这些处理不同数据分片的机器可以同时用来托管更多的模型参数。因此，稀疏模型非常适合采用数据并行训练，以及/或者在推理服务时具备高吞吐量需求的场景——即在能够容纳全部参数的多台机器上进行训练与部署。”
2. **训练目标带有启发式色彩，且有时极不稳定**（Training objectives are somewhat heuristic and sometimes unstable）：
   - **底部曲线图（引自 Zoph et al. 2022）**：原文标注“稀疏模型经常遭受比标准稠密激活 Transformer 更严重的训练不稳定问题（Figure 1）”。左图显示训练损失在约 14,000 步时突然从低位垂直飙升至 350 以上并彻底发散；右图为稳定收敛的正常训练损失曲线（平滑降至约 1.8）。

---

## 三、MoE 架构设计与路由机制（Slide 25–35）

### Slide 25 · MoE 的常见架构形态

![Slide 25：MLP 替换为 MoE 与注意力头 MoE（ModuleFormer/JetMoE）对比](/assets/slides/lec04/slide-25.jpg)

- **典型形态：将 MLP（FFN）替换为 MoE 层**（Typical: replace MLP with MoE layer）：
  - 左图展示标准稀疏 Transformer 架构，仅对 Self-Attention 之后的 FFN 子层执行稀疏路由（如 `"The"` 路由至 FFN 2，`"Dog"` 路由至 FFN 1），Self-Attention 层仍保持稠密。
- **较少见的形态：对注意力头也使用 MoE**（Less common: MoE for attention heads）：
  - 右图（引自 `ModuleFormer`, `JetMoE`）在同一个 Transformer 块中，不仅对上方 `MLP 1–4` 引入 Router，还对下方的注意力子层 `Att 1–4` 引入独立 Router，实现注意力和前馈网络的双重稀疏路由。

---

### Slide 26 · MoE 的核心设计维度

![Slide 26：MoE 设计的三大可变维度](/assets/slides/lec04/slide-26.jpg)

不同 MoE 架构之间主要在以下三个维度存在差异（MoE – what varies?）：

- **路由函数**（Routing function）
- **专家规模与切分粒度**（Expert sizes）
- **训练目标**（Training objectives）

---

### Slide 27 · 路由函数总览

![Slide 27：Token 选专家、专家选 Token 与全局优化路由矩阵示意图](/assets/slides/lec04/slide-27.jpg)

绝大多数路由算法归根结底都是在亲和度分数矩阵（行为专家 E1–E5，列为 token T1–T3）上做“**选择 Top-K**”（choose top k）。引自 `[Fedus et al. 2022]`，分为三大范式：

1. **Token 选专家**（Token chooses expert，左图）：沿每一列（每个 token）独立选出得分最高的 Top-K 个专家。
2. **专家选 Token**（Expert chooses token，中图）：沿每一行（每个专家）独立选出得分最高的 Top-K 个 token（天然保证每个专家负载绝对均衡，但存在部分 token 被跳过或因果泄露风险）。
3. **基于优化的全局路由**（Global routing via optimization，右图）：把整个专家–token 亲和度矩阵视作全局指派问题（如线性规划/最优传输），统一决定全局分配方案。

---

### Slide 28 · 路由类型对比：Token Choice vs Expert Choice

![Slide 28：OLMoE 中 Token Choice（TC）与 Expert Choice（EC）消融曲线](/assets/slides/lec04/slide-28.jpg)

几乎所有主流 MoE 都采用标准的“**Token 选择 Top-K**”（token choice topk）路由。四组消融曲线（横轴为训练 token 数 10B–200B）对比了 **TC**（Token Choice，粉线）与 **EC**（Expert Choice，蓝线）：

- **Training loss**：TC 的训练损失略低于 EC（图中约 175B 处出现一次尖峰后迅速恢复）；
- **Validation loss (C4)**：TC 在整个 200B 训练过程中稳定优于 EC；
- **HellaSwag**：TC 达到近 59%，显著领先 EC（约 54%）；
- **MMLU Var**：TC 在后期（100B–200B）同样保持优势（超过 30.5%）。

---

### Slide 29 · 常见路由变体详解：Top-K 与哈希路由

![Slide 29：Top-2 路由与 Hash 路由结构图及典型模型 k 值列表](/assets/slides/lec04/slide-29.jpg)

引自 `[Fedus et al. 2022]`，展示两类最常见的路由方式：

1. **Top-K 路由**（绝大多数 MoE 采用）：
   - 上图（Top-2 Routing）示意：token `"The"` 经 Router 计算概率后以 $p = 0.65$ 路由至 FFN 1、以 $p = 0.3$ 路由至 FFN 4，两路专家输出分别乘以对应门控概率后相加并进入 Add + Normalize；token `"Dog"` 则以 $p = 0.8$ 路由至 FFN 1、以 $p = 0.15$ 路由至 FFN 3。
   - **典型模型激活专家数 $k$**：
     - Switch Transformer（$k = 1$）
     - GShard（$k = 2$）、Grok（$2$）、Mixtral（$2$）
     - Qwen（$4$）、DBRX（$4$）
     - DeepSeek（$7$）
2. **哈希路由**（Hashing，常见基线方法）：
   - 下图（Hash Routing）示意：不使用可学习的 Router，直接通过确定性哈希函数（Hash Function）将 token 映射至固定专家（如 `"The"` → FFN 2，`"Dog"` → FFN 4），无门控加权步骤。

---

### Slide 30 · 其他路由方法：强化学习与线性指派

![Slide 30：强化学习路由与 BASE 线性指派路由结构图](/assets/slides/lec04/slide-30.jpg)

引自 `[Fedus et al. 2022]`，介绍两类历史或学术界探索的路由机制：

1. **强化学习路由**（RL to learn routes）：
   - 见于最早期的条件计算研究（如 Bengio 2013），现已较少使用。
   - 上图（Reinforcement Learning）示意：Router 按概率分布采样单个专家（如 `"The"` 选中 FFN 2，`"Dog"` 选中 FFN 1），再通过策略梯度项 $\text{Loss} \mathrel{+}= -\log(p) \cdot R$ 根据奖励 $R$ 反传更新路由器。
2. **求解匹配问题 / 线性指派路由**（Solve a matching problem / Linear assignment for routing）：
   - 见于 Clark '22（BASE Layers）等论文。
   - 下图（BASE Routing）示意：Router 在整个批次上构建亲和度矩阵并求解**线性指派问题**（Solve Linear Assignment），确保 token 与专家之间满足全局负载均衡的一对一或定额匹配（如 `"The"` 配 FFN 1、`"Dog"` 配 FFN 3）。

---

### Slide 31 · Top-K 路由的数学细节

![Slide 31：DeepSeek V1-2 与 Mixtral/DBRX/DeepSeek V3 的 Top-K 门控数学公式](/assets/slides/lec04/slide-31.jpg)

绝大多数论文都沿用经典 Top-K 路由。其具体计算流程如下（引自 `[Dai et al. 2024]`）：

$$
\mathbf{h}_t^l = \sum_{i=1}^{N} \left( g_{i,t}\, \mathrm{FFN}_i(\mathbf{u}_t^l) \right) + \mathbf{u}_t^l
$$

$$
g_{i,t} = \begin{cases}
s_{i,t}, & s_{i,t} \in \mathrm{Topk}(\{s_{j,t} \mid 1 \le j \le N\}, K), \\
0, & \text{otherwise},
\end{cases}
$$

$$
s_{i,t} = \mathrm{Softmax}_i\!\left({\mathbf{u}_t^l}^\top \mathbf{e}_i^l\right)
$$

- **左侧标注解析**：
  - $g_{i,t}$ 为**门控权重**（Gating）；
  - $s_{i,t}$ 由一个**逻辑回归分类器**（logistic regressor，输入隐状态 $\mathbf{u}_t^l$ 与专家质心向量 $\mathbf{e}_i^l$ 做内积后取 Softmax）计算得到。
- **右侧两类实现顺序差异**：
  - **先 Softmax 再 Top-K**：这是 **DeepSeek (V1–V2)** 的路由器写法（Grok、Qwen 也采用此写法）；
  - **先 Top-K 再 Softmax（或归一化）**：**Mixtral、DBRX、DeepSeek V3** 则是在取 Top-K 之后再执行 Softmax/归一化。

---

### Slide 32 · DeepSeek 等中文大模型的新变体：细粒度切分与共享专家

![Slide 32：传统 Top-2、细粒度专家切分与 DeepSeekMoE 共享专家隔离演进图](/assets/slides/lec04/slide-32.jpg)

近期来自 DeepSeek 与其他中文大模型的核心改进：**采用更小、数量更多的细粒度专家，外加少数始终激活的共享专家**（Smaller, larger number of experts + a few shared experts that are always on）。

- **演进架构图三步对比**：
  - **(a) Conventional Top-2 Routing（传统 Top-2 路由）**：$N$ 个标准尺寸的路由专家，Router 为每个 token 激活 $K = 2$ 个专家。
  - **(b) + Fine-grained Expert Segmentation（+ 细粒度专家切分）**：将每个专家中间维度减半、总专家数翻倍至 $2N$，Router 激活 $K = 4$ 个更小的专家——总参数量与单步 FLOPs 严格不变，但专家组合空间呈指数级暴增。
  - **(c) + Shared Expert Isolation (DeepSeekMoE)（+ 共享专家隔离）**：划出绿色模块作为**共享专家**（Shared Expert），绕过 Router 对每个 token 恒定激活，用于捕获跨上下文通用知识；其余路由专家（蓝色）相应减少激活数（如 $K = 3$），专注于高度专业化的细粒度知识。
- **右下角注记**：该设计广泛用于 DeepSeek 与 Qwen 系列，最早源头可追溯至 **DeepSpeed-MoE**。

---

### Slide 33 · DeepSeekMoE 论文中的架构消融实验

![Slide 33：DeepSeekMoE 共享专家与细粒度切分的归一化性能消融柱状图](/assets/slides/lec04/slide-33.jpg)

整体来看，**更多细粒度专家**与**共享专家**普遍都有助于提升模型性能（More experts, shared experts all seem to generally help）。

- **Figure 3（DeepSeekMoE 消融柱状图）**：所有对比模型均严格保持相同的总参数量与激活参数量，纵轴为相对于最优配置的归一化性能（Normalized Performance），横轴涵盖 HellaSwag、PIQA、ARC-easy、ARC-challenge、TriviaQA、NaturalQuestions 六项评测：
  - **蓝柱**：0 共享专家 + 16 选 2 路由专家（GShard 基线）——在知识密集型问答 TriviaQA（约 0.61）与 NaturalQuestions（约 0.56）上明显偏低；
  - **橙柱**：1 共享专家 + 15 选 1 路由专家（+ 共享专家隔离）——TriviaQA 跃升至约 0.85，NaturalQuestions 跃升至约 0.79；
  - **绿柱**：1 共享专家 + 31 选 3 路由专家（+ 细粒度专家切分）——各项任务继续显著抬升；
  - **红柱**：1 共享专家 + 63 选 7 路由专家（+ 更细粒度专家切分）——在全部 6 个基准上均取得最高分（归一化值 1.0）。

---

### Slide 34 · OLMoE 的对照消融实验

![Slide 34：OLMoE 关于共享专家与细粒度专家数量的训练与评测曲线](/assets/slides/lec04/slide-34.jpg)

来自 **OLMoE** 的消融结论呈现出细微差别：**细粒度专家带来显著收益，但共享专家未见增益**（Gains from fine-grained experts, none from shared experts）。

- **上排四图（共享专家消融：32 路由专家 vs 31 路由 + 1 共享专家）**：在 10B–130B token 训练过程中，两条曲线在 Training loss、Validation loss (C4)、HellaSwag 与 MMLU Var 上几乎完全重合，纯 32 路由专家（粉线）在 HellaSwag 上甚至略优于含 1 个共享专家的配置（蓝线）。
- **下排四图（专家粒度消融：8 专家 vs 32 专家 vs 64 专家）**：保持总参数与激活计算量一致，将专家细分为 32 个（浅蓝）和 64 个（粉红）后，相比 8 专家（深蓝）在所有指标上全面胜出，其中 **64 专家**在 MMLU Var（超 37%）与 HellaSwag 上表现最佳。

---

### Slide 35 · 近期主流 MoE 模型的专家路由配置一览

![Slide 35：12 个代表性 MoE 模型的路由专家、激活数、共享专家与细粒度比例汇总表](/assets/slides/lec04/slide-35.jpg)

原幻灯片完整对照表（Expert routing setups for recent MoEs）：

| Model | Routed（路由专家数） | Active（激活数） | Shared（共享专家数） | Fine-grained ratio（细粒度比例） |
| :--- | :---: | :---: | :---: | :---: |
| GShard | 2048 | 2 | 0 | |
| Switch Transformer | 64 | 1 | 0 | |
| ST-MOE | 64 | 2 | 0 | |
| Mixtral | 8 | 2 | 0 | |
| DBRX | 16 | 4 | 0 | |
| Grok | 8 | 2 | 0 | |
| DeepSeek v1 | 64 | 6 | 2 | 1/4 |
| Qwen 1.5 | 60 | 4 | 4 | 1/8 |
| DeepSeek v3 | 256 | 8 | 1 | 1/14 |
| OlMoE | 64 | 8 | 0 | 1/8 |
| MiniMax | 32 | 2 | 0 | ~1/4 |
| Llama 4 (maverick) | 128 | 1 | 1 | 1/2 |

---

## 四、MoE 训练目标与负载均衡（Slide 36–43）

### Slide 36 · 如何训练 MoE？

![Slide 36：MoE 离散路由不可微挑战与三类解决方案](/assets/slides/lec04/slide-36.jpg)

- **核心挑战**（Major challenge）：为了获得训练期效率，我们必须保持计算稀疏性……但**稀疏门控的离散选择决策是不可微的**（sparse gating decisions are not differentiable）！
- **三类解决思路**（Solutions?）：
  1. 使用**强化学习**优化门控策略（Reinforcement learning to optimize gating policies）；
  2. **随机扰动**（Stochastic perturbations）；
  3. **启发式“负载均衡”损失**（Heuristic 'balancing' losses）。
- **课堂设问**：猜一猜大家在工程实践中真正用的是哪一种？（答案：第 3 种启发式负载均衡损失为主，有时结合轻微扰动或偏置调节。）

---

### Slide 37 · 用强化学习训练 MoE 路由

![Slide 37：S-BASE、RL-R（REINFORCE）与 Hash 路由随专家数与模型规模的验证损失曲线](/assets/slides/lec04/slide-37.jpg)

通过 **REINFORCE** 进行强化学习路由确实可行，但相比简单基线并未拉开决定性优势（RL via REINFORCE does work, but not so much better that it's a clear win）。

- **四组缩放曲线（引自 Clark et al. 2020 / 2022，REINFORCE baseline approach）**：
  - 横轴为专家数量（1 至 512），纵轴为验证损失（Validation Loss，2.0–3.2），6 条曲线分别对应 15M、25M、55M、130M、370M、1.3B 六档模型规模；
  - 依次对比 **S-BASE**（Sinkhorn 均衡路由，蓝色）、**RL-R**（REINFORCE 路由，绿色）、**Hash**（哈希路由，橙色），最右图 `Comparisons` 将三者叠加对比：RL-R 与 S-BASE 明显优于 Hash，但 RL-R 并不优于 S-BASE，在 1.3B 规模下 S-BASE 甚至略胜。
- **核心结论**：RL 在理论上堪称“**最正统的解法**”（the 'right solution'），但过高的**梯度方差与实现复杂度**导致它在实践中并未被广泛采用。

---

### Slide 38 · 随机近似（一）：高斯噪声门控（Shazeer et al. 2017）

![Slide 38：Shazeer et al. 2017 带可学习高斯噪声的 Noisy Top-K 门控公式](/assets/slides/lec04/slide-38.jpg)

引自 **Shazeer et al. 2017**，路由决策通过叠加可学习的高斯噪声变为随机过程：

$$
G(x) = \mathrm{Softmax}\!\left(\mathrm{KeepTopK}(H(x), k)\right)
$$

$$
H(x)_i = (x \cdot W_g)_i + \mathrm{StandardNormal}() \cdot \mathrm{Softplus}\!\left((x \cdot W_{\text{noise}})_i\right)
$$

$$
\mathrm{KeepTopK}(v, k)_i = \begin{cases}
v_i & \text{if } v_i \text{ is in the top } k \text{ elements of } v, \\
-\infty & \text{otherwise.}
\end{cases}
$$

- **两点作用**：
  1. 噪声探索自然促使各个专家具备更强的鲁棒性；
  2. 外层 Softmax 使得模型能够学习如何对选出的 $K$ 个专家进行排序与加权。

---

### Slide 39 · 随机近似（二）：Switch Transformer 的均匀乘性抖动

![Slide 39：Switch Transformer 路由抖动代码与 ST-MoE 稳定性及质量消融表](/assets/slides/lec04/slide-39.jpg)

**Fedus et al. 2022（Switch Transformer）** 中的随机抖动（Stochastic jitter）采用均匀分布乘性扰动（uniform multiplicative perturbation），目的同样是降低专家的脆弱性并促进探索：

```python
if is_training:
    # Add noise for exploration across experts.
    router_logits *= mtf.random_uniform(shape=router_logits.shape, minval=1-eps, maxval=1+eps)

# Convert input to softmax operation from bfloat16 to float32 for stability.
router_logits = mtf.to_float32(router_logits)

# Probabilities for each token of what expert it should be sent to.
router_probs = mtf.softmax(router_logits, axis=-1)
```

但该乘性抖动后来在 **Zoph et al. 2022（ST-MoE）** 中被移除——如下方消融表所示，虽然输入抖动（Input jitter）和 Dropout 能将稳定率从 4/6 提高到 3/3，但都会显著损害模型质量（Quality 越高越好）：

| Method | Fraction Stable（稳定比例） | Quality (↑) |
| :--- | :---: | :---: |
| Baseline | 4/6 | **-1.755** ± 0.02 |
| Input jitter ($10^{-2}$) | 3/3 | -1.777 ± 0.03 |
| Dropout (0.1) | 3/3 | -1.822 ± 0.11 |

---

### Slide 40 · 启发式负载均衡损失（Switch Transformer）

![Slide 40：Switch Transformer 辅助负载均衡损失公式与梯度推导](/assets/slides/lec04/slide-40.jpg)

另一大关键痛点在于：**系统效率要求所有专家被均匀使用**（否则会出现单卡计算瓶颈与专家坍缩）。

- **原论文公式摘录（引自 Switch Transformer, Fedus et al. 2022）**：对每一层 Switch 层，在训练总损失中加入如下辅助损失。给定 $N$ 个专家（索引 $i = 1, \dots, N$）与包含 $T$ 个 token 的批次 $\mathcal{B}$，辅助损失定义为向量 $f$ 与 $P$ 的缩放内积：

$$
\mathrm{loss} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \cdot P_i \qquad (4)
$$

其中 $f_i$ 是实际分发给专家 $i$ 的 token 比例（不可微）：

$$
f_i = \frac{1}{T} \sum_{x \in \mathcal{B}} \mathbb{1}\{\arg\max p(x) = i\} \qquad (5)
$$

而 $P_i$ 是路由器分配给专家 $i$ 的平均概率质量（可微）：

$$
P_i = \frac{1}{T} \sum_{x \in \mathcal{B}} p_i(x) \qquad (6)
$$

- **梯度直觉**：该损失关于 $p_i(x)$ 的偏导数为：

$$
\frac{\alpha N}{T^2} \sum \mathbb{1}_{\arg\max p(x) = i}
$$

因此，**某个专家被选中的次数越频繁，其路由概率受到的下压惩罚梯度就越强**（more frequent use = stronger downweighting），从而将负载推向均匀分布。

---

### Slide 41 · 负载均衡实例：DeepSeek (V1–V2)

![Slide 41：DeepSeek V1-V2 专家级与设备级负载均衡损失公式](/assets/slides/lec04/slide-41.jpg)

DeepSeek V1–V2 同时施加了**专家级**与**设备级**两层辅助负载均衡损失：

1. **专家级均衡**（Per-expert balancing，与 Switch Transformer 相同思想，适配 Top-$K'$ 路由）：

$$
\mathcal{L}_{\mathrm{ExpBal}} = \alpha_1 \sum_{i=1}^{N'} f_i P_i \qquad (12)
$$

$$
f_i = \frac{N'}{K' T} \sum_{t=1}^{T} \mathbb{1}(\text{Token } t \text{ selects Expert } i) \qquad (13)
$$

$$
P_i = \frac{1}{T} \sum_{t=1}^{T} s_{i,t} \qquad (14)
$$

2. **设备级均衡**（Per-device balancing，将上述目标按物理设备聚合，防止所有热门专家挤在同一张卡上造成计算热点）：

$$
\mathcal{L}_{\mathrm{DevBal}} = \alpha_2 \sum_{i=1}^{D} f'_i P'_i \qquad (15)
$$

$$
f'_i = \frac{1}{|\mathcal{E}_i|} \sum_{j \in \mathcal{E}_i} f_j \qquad (16)
$$

$$
P'_i = \sum_{j \in \mathcal{E}_i} P_j \qquad (17)
$$

其中 $D$ 为设备总数，$\mathcal{E}_i$ 为部署在第 $i$ 台设备上的专家集合。

---

### Slide 42 · DeepSeek-V3 变体：专家级动态偏置（无辅助损失均衡）

![Slide 42：DeepSeek-V3 专家偏置在线更新与补充序列级辅助均衡损失公式](/assets/slides/lec04/slide-42.jpg)

为避免过强的辅助负载均衡损失干扰语言建模主目标，DeepSeek-V3 为每个专家设置一个**独立偏置项 $b_i$**（增大或减小该专家拿到 token 的概率），并通过**在线学习**在每步后根据实际负载动态微调 $b_i$（过载则减 $\gamma$，欠载则加 $\gamma$），且偏置仅用于 Top-K 选路，不参与最终门控加权：

$$
g'_{i,t} = \begin{cases}
s_{i,t}, & s_{i,t} + b_i \in \mathrm{Topk}\!\left(\{s_{j,t} + b_j \mid 1 \le j \le N_r\},\, K_r\right), \\
0, & \text{otherwise.}
\end{cases}
$$

- 论文将此策略称为“**无辅助损失负载均衡**”（auxiliary-loss-free balancing）。
- **但实际上该方法并非完全不含辅助损失**：原论文摘录显示，为防止单个序列内部出现极端不均衡，DeepSeek-V3 仍然保留了一个极小权重的**补充序列级辅助均衡损失**（Complementary Sequence-Wise Auxiliary Loss）：

$$
\mathcal{L}_{\mathrm{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i \qquad (17)
$$

$$
f_i = \frac{N_r}{K_r T} \sum_{t=1}^{T} \mathbb{1}\!\left(s_{i,t} \in \mathrm{Topk}(\{s_{j,t} \mid 1 \le j \le N_r\}, K_r)\right) \qquad (18)
$$

$$
s'_{i,t} = \frac{s_{i,t}}{\sum_{j=1}^{N_r} s_{j,t}}, \qquad (19) \qquad\qquad P_i = \frac{1}{T} \sum_{t=1}^{T} s'_{i,t} \qquad (20)
$$

---

### Slide 43 · 移除负载均衡损失会发生什么？

![Slide 43：OLMoE 移除负载均衡损失后的损失退化与专家坍缩可视化](/assets/slides/lec04/slide-43.jpg)

引自 OLMoE 消融实验（1B–10B tokens），直观看见去掉负载均衡损失（LBL）的严重后果：

- **Figure 9（是否施加 LBL 对模型性能的影响）**：对比使用 LBL（粉线）与移除 LBL（蓝线）。注意训练损失曲线已排除辅助损失项本身：
  - **Training loss、Validation loss (C4) 与 Validation loss (Pile)**：施加 LBL 的模型全程明显更低（更好），说明均衡利用全部专家容量直接有益于模型收敛；
  - **Load balancing loss 监控值**：有 LBL 时紧贴理论下界 0.1；无 LBL 时冲高至 0.4 以上并长期滞留在约 0.3。
- **Figure 10（第一层 MoE 在训练中各专家获得的 token 占比）**：
  - **左图（No load balancing）**：发生严重的**路由坍缩**（routing collapse）——绝大多数 token 被 Expert 6（粉线）与 Expert 1（黄线）瓜分（各自长期占据 30%–70%，初期 Expert 6 甚至接近 100%），其余 6 个专家的分配比例几乎跌至 **0%**，彻底退化浪费。
  - **右图（Load balancing）**：全部 8 个专家（Expert 0–7）迅速收敛并稳定维持在约 **12.5%** 的均匀负载水平。

---

## 五、MoE 系统并行、稳定性、微调与升级训练（Slide 44–53）

### Slide 44 · 训练 MoE 的系统视角（一）：多维并行组合

![Slide 44：MoE 跨设备专家放置与数据/模型/专家并行权重与数据切分矩阵](/assets/slides/lec04/slide-44.jpg)

MoE 具备极佳的并行友好性——每个专家 FFN 都可以完整放入单台设备，并解锁了全新的并行维度组合（Enables additional kinds of parallelism）：

- **左图**：复用 Slide 19 的多设备 MoE 编码器部署图，展示非专家层数据并行 + MoE 层通过 All-to-All Dispatch / Combine 实现模型并行的拓扑。
- **右图（4×4 计算核心网格上“模型权重切分”与“数据切分”的五种组合对比）**：
  1. **Data Parallelism（数据并行）**：16 核各存一份相同权重，整批数据切分到 16 核；
  2. **Model Parallelism（模型并行）**：整份权重跨 16 核切分，16 核处理同一份数据；
  3. **Model and Data Parallelism（模型 + 数据并行）**：每 4 核组成一组切分权重，共 4 组各自处理 4 份不同颜色的数据分片；
  4. **Expert and Data Parallelism（专家 + 数据并行）**：16 个不同颜色方块代表 16 个独立专家分别驻留 16 核，同时输入数据以数据并行切分；
  5. **Expert, Model and Data Parallelism（专家 + 模型 + 数据三维混合并行）**：每 4 核联合承载一个大专家（4 种专家颜色），数据同样按 4 组切分，适配超大专家与超大规模集群。

---

### Slide 45 · 训练 MoE 的系统视角（二）：稀疏矩阵乘与 MegaBlocks

![Slide 45：批量矩阵乘、块对角矩阵乘与 MegaBlocks 块稀疏矩阵乘对比](/assets/slides/lec04/slide-45.jpg)

MoE 的动态路由虽有利于多卡并行，但也带来底层算子执行的复杂性——每个专家收到的 token 数量动态不均。现代算子库如 **MegaBlocks**（已被众多开源 MoE 广泛采用）通过更智能的**块稀疏矩阵乘**（Block Sparse Matrix Multiplication）彻底摆脱固定容量限制与 token 丢弃：

- **(A) Batched Matrix Multiplication（批量矩阵乘）**：将每个专家的输入强行填充（padding）或截断（dropping）至相同的固定尺寸 `expert_capacity × hidden_size`，再并行做等尺寸的批量矩阵乘；浪费算力或丢失 token。
- **(B) Block Diagonal Matrix Multiplication（块对角矩阵乘）**：等价地将等大专家矩阵拼成块对角矩阵计算。
- **(C) Block Sparse Matrix Multiplication（MegaBlocks 块稀疏矩阵乘）**：将不均衡路由与可变尺寸的专家计算统一表达为**块稀疏矩阵乘**——图中 Expert-0 分配 3 块、Expert-1 分配 2 块、Expert-2 分配 1 块，无需填零填充，也无需丢弃任何 token，高效压榨 GPU Tensor Core。

---

### Slide 46 · MoE 并行与架构联合改进：LatentMoE（Nemotron 3）

![Slide 46：标准 MoE 与 Nemotron 3 LatentMoE 潜空间降维通信架构对比](/assets/slides/lec04/slide-46.jpg)

来自 **Nemotron 3** 的新思路（原图节标题：`2.2. LatentMoE: Hardware-Aware Expert Design for Improved Accuracy per Byte`）：**在跨卡分发前对激活值做低维投影（down-projecting），以大幅压缩 All-to-All 通信字节数**，实现硬件感知的“每字节更高精度”。

- **(a) Standard MoE architecture（标准 MoE 架构）**：Self-Attention 后的高维激活直接送入 Router、共享专家（SE）以及 **All-to-All dispatch**，在全维度上传输至选中专家（如 E2、E3），计算后再经全维度 **All-to-All combine** 汇总。
- **(b) LatentMoE architecture（潜空间 MoE 架构）**：
  - 在 All-to-All dispatch 之前新增绿色模块 **Latent down-proj**，将 token 激活压缩至更低的潜空间维度后再跨卡通信；
  - 在低维潜空间内完成更多细粒度专家（图中 E1–E8 激活 4 个）的计算与加权，并在 **All-to-All combine** 之后再通过 **Latent up-proj** 投影回原始隐藏维度与残差及共享专家输出相加。

---

### Slide 47 · 有趣的衍生现象：MoE 推理的额外随机性

![Slide 47：带固定容量因子的 MoE 路由、重排、丢弃与反重排四步流程图](/assets/slides/lec04/slide-47.jpg)

MoE 模型可能表现出超越普通稠密模型的额外随机性（stochasticity）——即使设 `temperature = 0`（贪心解码），同一条提示词多次请求的结果仍可能不同。**原因何在？**

- **核心机制**：采用固定容量限制的 MoE 路由是在**批次（batch）级别**执行 token 丢弃（token dropping）的——这意味着**同一批次里其他用户的请求可能会把你的 token 挤掉！**
- **图示四步执行流（capacity_factor = 1，共 6 个 token、3 个专家，每专家容量上限为 2）**：
  1. **(1) Routing**：Router 为 `"the", "quick", "brown", "fox", "jumped", "over"` 分配目标专家索引 `[1, 2, 0, 2, 1, 2]` 及对应概率；
  2. **(2) Permutation**：按目标专家重排分组——Expert-2 收到 `"brown"`（占 1 槽，余 1 空槽），Expert-1 收到 `"the", "jumped"`（满额），Expert-0 收到 `"quick", "fox"`（满额），而第 6 个 token `"over"` 超出容量上限，被标红叉 **dropped**；
  3. **(3) Computation**：各专家并行处理已入槽的 token；
  4. **(4) Un-Permutation**：反重排恢复原顺序并乘以路由概率，被丢弃的 `"over"` 对应位置输出补零 `0`（仅靠残差连接透传）。

---

### Slide 48 · MoE 的稳定性难题与 Router Z-Loss

![Slide 48：bfloat16 Softmax 舍入误差分析与 Zoph 2022 Router Z-Loss 公式](/assets/slides/lec04/slide-48.jpg)

- **数值不稳定根源（引自 Zoph 2022 脚注 7 完整中译）**：
  - “指数函数具有微小输入扰动即可导致巨大输出差异的性质。例如，向 Softmax 输入 10 个值为 128 的 logit 和 1 个值为 128.5 的 logit。在 `bfloat16` 下，仅 0.5 的舍入误差就会使 Softmax 输出改变 **36%**，并错误地将所有 logit 抹平为相等——计算结果从 $\frac{\exp(0)}{\exp(0) + 10 \cdot \exp(-0.5)} \approx 0.142$ 跌至 $\frac{\exp(0)}{\exp(0) + 10 \cdot \exp(0)} \approx 0.091$。这是因为 Softmax 为数值稳定会先减去最大值，而舍入误差把 128.5 变成了 128。该示例基于 `bfloat16`，但当 logit 数值更大时，类似问题在 `float32` 中同样会发生。”
- **工程解决方案**（Solution）：
  1. **仅对专家路由器（expert router）单独启用 `float32` 精度**；
  2. 有时叠加一个辅助 **Router z-loss**（式 5），显式惩罚路由器 logit 的指数和漂移过大：

$$
L_z(x) = \frac{1}{B} \sum_{i=1}^{B} \left( \log \sum_{j=1}^{N} e^{x_j^{(i)}} \right)^2 \qquad (5)
$$

其中 $B$ 为 token 数量，$N$ 为专家数量，$x_j^{(i)}$ 为路由器输出 logit。左上小图展示了启用该方案后平稳收敛至约 1.8 的训练损失曲线。

---

### Slide 49 · 路由器 Z-Loss 稳定性消融实验

![Slide 49：OLMoE 中启用与移除 Router Z-Loss 的 750B token 训练与评测对比曲线](/assets/slides/lec04/slide-49.jpg)

**如果移除 z-loss 会发生什么？**（What happens when we remove the z-loss?）

- **Figure 11（引自 OLMoE，训练至 750B tokens）**：对比施加权重为 `0.001` 的 **Router z-loss**（粉线）与 **No z-loss**（蓝线）：
  - **Training loss**：移除 z-loss 后，训练损失在整个 750B token 过程中频繁爆发密密麻麻的剧烈尖峰（冲破 4.0）；启用 z-loss 后训练过程大幅平稳且收敛损失更低。
  - **Validation loss (C4)**：无 z-loss 在 250B–750B 区间出现多次高达 4.0+ 的验证损失尖刺，而有 z-loss 曲线平滑单调下降。
  - **HellaSwag 与 MMLU Var**：无 z-loss 频繁伴随下游评测分数暴跌（剧烈下探毛刺），而启用 z-loss 不仅大幅抑制抖动，最终准确率也稳定更高。

---

### Slide 50 · MoE 的微调过拟合问题与对策

![Slide 50：SuperGLUE CB 稀疏过拟合曲线、Zoph 非 MoE 微调方案与 DeepSeek 1.4M SFT 方案](/assets/slides/lec04/slide-50.jpg)

**问题本质**：由于总参数量远大于单步激活量，**稀疏 MoE 在规模较小的微调数据集上极易过拟合**（Sparse MoEs can overfit on smaller fine-tuning data）。

- **中上图（SuperGLUE CB Task）**：Sparse 模型（蓝线）的训练指标迅速冲至 100%，但验证指标（橙线）早早停滞在 91% 左右；相比之下，Dense 模型虽然训练收敛稍慢（绿线），验证指标（红线）却攀升至 95.5%，泛化明显更好。
- **两类实用对策**：
  1. **Zoph et al. 方案：仅微调非 MoE 参数（或非 MoE MLP）**：
     - 左下柱状图（SuperGLUE Score vs 更新的参数子集）：全参数微调（All，~86.2）、仅更新非 MoE 参数（Non MoE，~86.2）与仅更新普通 FFN（~86.4）效果最好；反观**仅微调 MoE 专家参数**（MoE）得分骤降至约 **82.7** 且方差极大（Attention 约 85.7）。
  2. **DeepSeek 方案：使用海量微调数据（1.4M SFT）**：
     - 右下原文摘录中译：“训练数据。为训练对话模型，我们在内部精选数据集上开展有监督微调（SFT），共包含 **140 万（1.4M）条训练样本**，广泛覆盖数学、代码、写作、问答、推理、摘要等类别。绝大多数 SFT 数据为中英双语，使对话模型在双语场景中具备高度通用性。”

---

### Slide 51 · 其他训练方法：稠密模型升级（Upcycling）

![Slide 51：Sparse Upcycling 从预训练稠密块复制到 MoE 块的示意图与 C4 验证准确率曲线](/assets/slides/lec04/slide-51.jpg)

**能否直接利用现成的预训练稠密语言模型来初始化一个 MoE 模型？**（Can we use a pre-trained LM to initialize a MoE?）答案是 **Sparse Upcycling（稀疏升级训练）**。

- **左图（从 Original Dense Block 升级为 Upcycled MoE Block）**：
  - 将原稠密块的 `Layer Norm`、`Attention` 以及第二个 `Layer Norm` 的权重直接复制（copy weights）到 MoE 块；
  - 将原稠密 `MLP` 的权重**复制 $E$ 份**（Make $E$ MLP copies）作为 `MLP 1` 至 `MLP E` 共 $E$ 个专家的初始权重；
  - 仅需将 **Router** 从零随机初始化（Router from scratch），后续再继续预训练即可实现各专家分化。
- **右图（C4 Validation Token Accuracy vs 额外预训练算力 TPU-core-days）**：在 Base、Large、XL 三档模型规模下，橙点（Upcycling 升级后的 MoE）在相同额外算力预算下，验证准确率全面且显著高于继续训练的原稠密模型（蓝点），甚至 Large 级 Upcycling 在百核天级算力下已迫近 XL 稠密基线。

---

### Slide 52 · 升级训练案例一：MiniCPM-MoE

![Slide 52：MiniCPM-MoE (13.6B) 基准对比表](/assets/slides/lec04/slide-52.jpg)

- **架构配置**：基于 MiniCPM-2.4B 稠密基座升级而来，采用 **Top-k = 2、8 专家、约 4B 激活参数**（总参数 13.6B）。
- **核心结论**：结构极为简洁的 MoE，仅需约 **520B token** 的继续训练，即可相比原稠密基座取得全面增益。
- **Table 6（MiniCPM-MoE 基准评测汇总）**：

| Model | C-Eval | CMMLU | MMLU | HumanEval | MBPP | GSM8K | MATH | BBH |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Llama2-34B | - | - | 62.6 | 22.6 | 33.0† | 42.2 | 6.24 | **44.1** |
| Deepseek-MoE (16B) | 40.6 | 42.5 | 45.0 | 26.8 | 39.2 | 18.8 | 4.3 | - |
| Mistral-7B | 46.12 | 42.96 | **62.69** | 27.44 | 45.20 | 33.13 | 5.0 | 41.06 |
| Gemma-7B | 42.57 | 44.20 | 60.83 | 38.41 | 50.12 | 47.31 | 6.18 | 39.19 |
| MiniCPM-2.4B | 51.13 | 51.07 | 53.46 | 50.00 | 47.31 | 53.83 | 10.24 | 36.87 |
| **MiniCPM-MoE (13.6B)** | **58.11** | **58.80** | 58.90 | **56.71** | **51.05** | **61.56** | **10.52** | 39.22 |

- **表注**：† 表示在 MBPP 完整测试集而非人工校验子集（Austin et al., 2021）上的评测结果；Llama2-34B 与 Qwen1.5-7B 数据引自各自技术报告。

---

### Slide 53 · 升级训练案例二：Qwen1.5-MoE

![Slide 53：Qwen1.5-MoE-A2.7B 参数量与基准表现汇总表](/assets/slides/lec04/slide-53.jpg)

- **架构配置**：**Qwen MoE** 从 **Qwen 1.8B** 稠密模型升级初始化而来，配置为 **Top-k = 4、60 个路由专家 + 4 个共享专家**（总参数 14.3B，激活 2.7B）。
- **行业地位**：架构配置与 DeepSeekMoE 高度相似，但属于最早一批**经公开证实的大规模 Upcycling 成功案例**之一。
- **幻灯片展示表格**（注：原幻灯片将 Slide 21 左右两张表直接拼接时，第 2 行与第 3 行的 `Qwen1.5-7B` 和 `Gemma-7B` 评测列未对齐调换，下方按原图忠实转录并请对照 Slide 21 核验）：

| Model | #Parameters | #(Activated) Parameters | MMLU | GSM8K | HumanEval | Multilingual | MT-Bench |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Mistral-7B | 7.2 | 7.2 | 64.1 | 47.5 | 27.4 | 40.0 | 7.60 |
| Qwen1.5-7B | 7.7 | 7.7 | 64.6 | 50.9 | 32.3 | - | - |
| Gemma-7B | 8.5 | 7.8 | 61.0 | 62.5 | 36.0 | 45.2 | 7.60 |
| DeepSeekMoE 16B | 16.4 | 2.8 | 45.0 | 18.8 | 26.8 | - | 6.93 |
| Qwen1.5-MoE-A2.7B | 14.3 | 2.7 | 62.5 | 61.5 | 34.2 | 40.8 | 7.17 |

---

## 六、DeepSeek MoE 演进与核心扩展组件（Slide 54–60）

### Slide 54 · DeepSeek MoE 架构演进：V1（16B / 2.8B 激活）

![Slide 54：DeepSeek MoE V1 架构图、标准 Top-K 路由与辅助负载均衡公式](/assets/slides/lec04/slide-54.jpg)

课程收尾阶段完整梳理 **DeepSeek MoE 从 V1 到 V2 再到 V3 的全栈演进**。首先看 **V1（总参数 16B，激活参数 2.8B）**：

- **专家配置**：**2 个共享专家 + 64 个细粒度路由专家**（切分粒度为标准 FFN 的 $1/4$，记作 `64/4`，每次激活 6 个路由专家）。架构图展示了 `RMS Norm → DeepSeekMoE`（$N_s$ 个绿色共享专家恒定并行 + Router 从 $N_r$ 个蓝色路由专家中选出 Top-$K_r$ 加权求和 + 残差连接）。
- **标准 Top-K 路由公式**：

$$
\mathbf{h}'_t = \mathbf{u}_t + \sum_{i=1}^{N_s} \mathrm{FFN}_i^{(s)}(\mathbf{u}_t) + \sum_{i=1}^{N_r} g_{i,t}\, \mathrm{FFN}_i^{(r)}(\mathbf{u}_t)
$$

$$
g_{i,t} = \begin{cases}
s_{i,t}, & s_{i,t} \in \mathrm{Topk}(\{s_{j,t} \mid 1 \le j \le N_r\}, K_r), \\
0, & \text{otherwise},
\end{cases}
\qquad
s_{i,t} = \mathrm{Softmax}_i(\mathbf{u}_t^\top \mathbf{e}_i)
$$

- **标准辅助损失均衡**（专家级 + 设备级）：

$$
\mathcal{L}_{\mathrm{ExpBal}} = \alpha_1 \sum_{i=1}^{N_r} f_i P_i, \qquad f_i = \frac{N_r}{K_r T} \sum_{t=1}^{T} \mathbb{1}(\text{Token } t \text{ selects Expert } i), \qquad P_i = \frac{1}{T} \sum_{t=1}^{T} s_{i,t}
$$

---

### Slide 55 · DeepSeek MoE 架构演进：V2（236B / 21B 激活）

![Slide 55：DeepSeek MoE V2 架构、Top-M 设备受限路由与通信均衡损失](/assets/slides/lec04/slide-55.jpg)

**DeepSeek MoE V2（总参数 236B，激活参数 21B）**：

- **专家配置**：**2 个共享专家 + 160 个细粒度路由专家**（原图记作 `160/10`），每次激活 **6** 个路由专家。
- **两项核心新增机制**（New things）：
  1. **Top-M 设备受限路由**（Top-M device routing）：
     - 左下原文摘录中译：“在 DeepSeek-V2 中，除了常规的 Top-K 路由专家选择外，我们还额外保证每个 token 的目标专家最多分布在 $M$ 台设备上。具体而言，对每个 token，首先选出包含最高亲和度专家的前 $M$ 台设备，随后仅在这 $M$ 台设备的专家集合中执行 Top-K 选择。实践表明，当 $M \ge 3$ 时，设备受限路由能够取得与无限制 Top-K 路由基本持平的性能。”（借此将跨节点 All-to-All 通信上界锁死在 $M$ 台设备内。）
  2. **通信均衡损失**（Communication balancing loss，同时均衡入站与出站通信）：

$$
\mathcal{L}_{\mathrm{CommBal}} = \alpha_3 \sum_{i=1}^{D} f''_i P''_i \qquad (29)
$$

$$
f''_i = \frac{D}{M T} \sum_{t=1}^{T} \mathbb{1}(\text{Token } t \text{ is sent to Device } i), \qquad (30) \qquad\qquad P''_i = \sum_{j \in \mathcal{E}_i} P_j \qquad (31)
$$

- 右下原文说明：$\alpha_3$ 为通信均衡超参数。设备受限路由保证了每台设备最多向其他设备**发送** $MT$ 个隐状态；同时，通信均衡损失鼓励每台设备从其他设备**接收**约 $MT$ 个隐状态，从而实现双向信息交换均衡与高效通信。

---

### Slide 56 · DeepSeek MoE 架构演进：V3（671B / 37B 激活）

![Slide 56：DeepSeek MoE V3 Sigmoid 门控、Top-M 路由与无辅助损失均衡公式](/assets/slides/lec04/slide-56.jpg)

**DeepSeek MoE V3（总参数 671B，激活参数 37B）**：（注：原幻灯片标题正下方笔误印作 `V2 (671B – 37 active)` 与 `Fine-grained (258)`，实际对应 DeepSeek-V3 的 671B 总参数、37B 激活参数以及 256 个细粒度路由专家。）

- **专家配置**：**1 个共享专家 + 256 个细粒度路由专家**（幻灯片原文写 `258`），每次激活 **8** 个路由专家。
- **两项核心新增机制**（New things）：
  1. **Sigmoid 亲和度 + Top-K 后归一化 + Top-M 节点受限路由**（Sigmoid + Softmax/Norm topK + topM）：

$$
\mathbf{h}'_t = \mathbf{u}_t + \sum_{i=1}^{N_s} \mathrm{FFN}_i^{(s)}(\mathbf{u}_t) + \sum_{i=1}^{N_r} g_{i,t}\, \mathrm{FFN}_i^{(r)}(\mathbf{u}_t)
$$

$$
g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}, \qquad g'_{i,t} = \begin{cases}
s_{i,t}, & s_{i,t} \in \mathrm{Topk}(\{s_{j,t} \mid 1 \le j \le N_r\}, K_r), \\
0, & \text{otherwise},
\end{cases}
\qquad
s_{i,t} = \mathrm{Sigmoid}(\mathbf{u}_t^\top \mathbf{e}_i)
$$

  2. **无辅助损失偏置均衡 + 轻量序列级辅助损失**（Aux-loss-free + seq-wise aux）：在 Top-K 选路判定时叠加在线更新的专家偏置 $b_i$：

$$
g'_{i,t} = \begin{cases}
s_{i,t}, & s_{i,t} + b_i \in \mathrm{Topk}\!\left(\{s_{j,t} + b_j \mid 1 \le j \le N_r\},\, K_r\right), \\
0, & \text{otherwise.}
\end{cases}
$$

---

### Slide 57 · 进阶扩展一：DeepSeek-V3 的 MLA（多头潜空间注意力）

![Slide 57：多头潜空间注意力（MLA）完整架构与推理缓存标记图](/assets/slides/lec04/slide-57.jpg)

**进阶问题：除了 MoE 本身，打造 DeepSeek-V3 还需要哪些关键组件？**（Bonus: What else do you need to make DeepSeek MoE v3?）

- **组件一：MLA（Multi-Head Latent Attention，多头潜空间注意力）**。
- **基本思想**：将查询 $Q$、键 $K$、值 $V$ 均表示为某个更低维度“**潜空间**”（latent）激活向量的线性函数。
- **架构图解析**：
  - 输入隐状态 $\mathbf{h}_t$ 向下压缩为两支低维潜向量：查询潜向量 $\mathbf{c}_t^Q$ 与键值联合潜向量 $\mathbf{c}_t^{KV}$；
  - 从 $\mathbf{c}_t^Q$ 上升投影出内容查询 $\{\mathbf{q}_{t,i}^C\}$ 与需施加 RoPE 的查询分支 $\{\mathbf{q}_{t,i}^R\}$，拼接得到 $\{[\mathbf{q}_{t,i}^C; \mathbf{q}_{t,i}^R]\}$；
  - 从 $\mathbf{c}_t^{KV}$ 上升投影出内容键 $\{\mathbf{k}_{t,i}^C\}$ 与值 $\{\mathbf{v}_{t,i}^C\}$，另由 $\mathbf{h}_t$ 直接生成一支共享的旋转键向量 $\mathbf{k}_t^R$ 并施加 RoPE，拼接得到 $\{[\mathbf{k}_{t,i}^C; \mathbf{k}_t^R]\}$ 后送入多头注意力输出 $\mathbf{u}_t$；
  - **斜纹阴影图例**（Cached During Inference）：推理阶段 KV Cache 只需缓存极低维的 $\mathbf{c}_t^{KV}$ 与单个共享向量 $\mathbf{k}_t^R$，大幅压缩显存占用。

---

### Slide 58 · MLA 的数学推导、矩阵吸收与解耦 RoPE

![Slide 58：MLA 低秩投影公式、权重吸收与 RoPE 冲突解法](/assets/slides/lec04/slide-58.jpg)

**基本思想**：将 $Q, K, V$ 表示为低维潜激活的函数：

$$
\mathbf{c}_t^{KV} = W^{DKV} \mathbf{h}_t, \qquad \mathbf{k}_t^C = W^{UK} \mathbf{c}_t^{KV}, \qquad \mathbf{v}_t^C = W^{UV} \mathbf{c}_t^{KV}
$$

- **推理收益**（Benefits）：
  - 在 KV 缓存时，只需存储低维潜向量 $\mathbf{c}_t^{KV}$，体积远小于完整多头 Key/Value 缓存；
  - 推理时上投影矩阵 $W^{UK}$ 可直接**吸收合并**（merged）到 $Q$ 的投影矩阵中（同理 $W^{UV}$ 可合并至输出投影 $W^O$），免去显式还原高维 $K, V$ 的开销；
  - （同时，DeepSeek 还对 Query 做了低秩压缩 $\mathbf{c}_t^Q = W^{DQ} \mathbf{h}_t$、$\mathbf{q}_t^C = W^{UQ} \mathbf{c}_t^Q$，用于在训练期间节省激活显存。）
- **复杂性与冲突**（Complexity）：**RoPE 与 MLA 风格的矩阵吸收缓存存在冲突**：
  - **无 RoPE 时**，矩阵 $W^Q$ 与 $W^{UK}$ 直接相邻，可离线合并吸收：

$$
\langle Q, K \rangle = \langle h W^Q,\, W^{UK} c_t^{KV} \rangle = \langle h\, {\color{red} W^Q W^{UK}},\, c_t^{KV} \rangle
$$

  - **有 RoPE 时**，位置相关的旋转矩阵 $R_q, R_k$ 夹在 $W^Q$ 与 $W^{UK}$ 中间，导致无法脱离位置预先合并矩阵：

$$
\langle Q R_q, R_k K \rangle = \langle h W^Q R_q,\, R_k W^{UK} c_t^{KV} \rangle = \langle h\, {\color{red} W^Q R_q R_k W^{UK}},\, c_t^{KV} \rangle
$$

- **解法（解耦 RoPE）**：单独保留少量**非潜空间的键维度**（non-latent key dimensions，即 $\mathbf{k}_t^R$）专门用于施加 RoPE 旋转位置编码，与负责内容匹配的低秩潜向量 $\mathbf{c}_t^{KV}$ 拼接解耦。

---

### Slide 59 · 进阶扩展二：MTP（多 Token 预测）

![Slide 59：DeepSeek-V3 多 Token 预测（MTP）模块与 EAGLE 投机草稿头对比图](/assets/slides/lec04/slide-59.jpg)

**组件二：MTP（Multi-Token Prediction，多 token 预测）**——附加轻量级子模块，提前多步预测后续 token。

- **左图（DeepSeek-V3 的顺序 MTP 架构）**：
  - 主模型（Main Model，含 $L$ 层 Transformer）执行标准下一 token 预测（损失 $\mathcal{L}_{\mathrm{Main}}$）；
  - 后续串联 `MTP Module 1`（预测 $t_{i+2}$，损失 $\mathcal{L}_{\mathrm{MTP}}^1$）、`MTP Module 2`（预测 $t_{i+3}$，损失 $\mathcal{L}_{\mathrm{MTP}}^2$）等轻量模块，各模块**共享**主模型的 `Embedding Layer` 与 `Output Head`，仅包含一层归一化拼接投影与单层 Transformer Block。
  - **括号备注**：尽管架构支持多步扩展，DeepSeek-V3 实际训练中**仅采用提前预测 1 个额外 token 的 MTP**（即深度 $D = 1$）；更多消融结果可参见原论文。
- **右图（EAGLE 草稿模型对比）**：展示自回归特征级投机解码框架 EAGLE——利用目标大模型前向输出的隐藏特征 $f_{\text{how}}, f_{\text{can}}$ 与下一步词嵌入拼接，通过单层自回归头连续展开树状候选草稿供主模型并行验证（MTP 模块在推理时同样可直接复用为投机解码草稿头以加速生成）。
- **底部 MTP 前向公式**：第 $k$ 个 MTP 模块将上一层隐状态 $\mathbf{h}_i^{k-1}$ 与偏移 $k$ 步的真实 token 嵌入 $\mathrm{Emb}(t_{i+k})$ 分别做 RMSNorm 后拼接并经线性矩阵 $M_k$ 降维，送入单层 Transformer 块 $\mathrm{TRM}_k$ 与共享输出头得到预测分布 $P_{i+k+1}^k$：

$$
\mathbf{h}'^k_i = M_k \left[\mathrm{RMSNorm}(\mathbf{h}_i^{k-1});\, \mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))\right]
$$

$$
\mathbf{h}^k_{1:T-k} = \mathrm{TRM}_k\!\left(\mathbf{h}'^k_{1:T-k}\right)
$$

$$
P^k_{i+k+1} = \mathrm{OutHead}(\mathbf{h}_i^k)
$$

---

### Slide 60 · MoE 核心总结

![Slide 60：混合专家模型三大核心结论总结](/assets/slides/lec04/slide-60.jpg)

**MoE 总结**（MoE summary）：

- **利用计算稀疏性**：并非所有输入 token 都需要激活整个庞大的模型；
- **启发式路由行之有效**：离散路由在理论上难以精确优化，但 Top-K 等启发式方法在实践中效果出色；
- **充分的实证支撑**：如今已有海量实验与工业级模型证明，MoE 不仅切实有效，而且极具成本效益（cost-effective）。
