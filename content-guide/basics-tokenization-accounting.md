---
title: L1–L2：课程全景、BPE 分词与 PyTorch 资源核算
---

本精学版聚焦 Stanford CS336（Spring 2026）第 1–2 讲最核心的**系统第一性原理与定量推导**：如何将文本高效压缩为离散 Token，如何在写下一行训练代码之前用数学账本精准预测任意 Transformer 的**算力（FLOPs）、硬件瓶颈（Roofline）、静态与激活显存（Bytes）以及多卡训练时长**。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">核心公理：效率 × 资源</div>
    <p>Accuracy = Efficiency × Resources。CS336 五大支柱（Basics / Systems / Scaling / Data / Alignment）全部服务于在固定算力与数据预算下压榨硬件与算法效率。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">Byte-Level BPE 分词</div>
    <p>在 256 基础字节上通过预分词正则 + 贪心高频合并构造可控词表，以压缩比 <em>r</em> 将注意力二次计算量压缩为 <em>1/r²</em>，且彻底消除 OOV。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">算力账本与 Roofline</div>
    <p>从矩阵乘 2mnp 逐步推导出 Transformer 训练的 6ND 法则，并用算术强度（AI）划清计算受限（训练/Prefill）与访存受限（逐元素/Decode）的硬件边界。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">显存账本与 16Ψ 法则</div>
    <p>精算混合精度 AdamW 的 16 字节/参数静态显存、动态激活显存随 B·S·L 的膨胀规律，以及梯度累积与 √L 激活检查点的时空权衡。</p>
  </div>
</div>

---

## 一、从零构建的工程视角：为什么系统与规模不可分割？

<div markdown="1" class="intuition-box">
<div class="box-label">核心洞察 · 渗漏的抽象（Leaky Abstractions）</div>

与操作系统或编译器不同，大语言模型栈中的高层抽象无法屏蔽底层物理约束：
- 分词器如何切分空格、数字与多语言 UTF-8 字节，直接改变有效上下文长度与算术推理难度；
- GPU 显存带宽与 Tensor Core 峰值算力之间存在近 **300× 的算术强度鸿沟**，直接决定了架构中哪些算子昂贵、哪些算子免费；
- 小模型（$<1\text{B}$）上占主导的 FLOPs 模块和能力表现未必线性外推到百亿规模。因此，真正能跨规模迁移的是**机制（Mechanics）**与**定量核算思维（Mindset）**。

</div>

![不同参数规模下 Attention 与 MLP 占总 FLOPs 比例的变化：小模型上的性能热点未必等同于百亿模型的真实瓶颈](/assets/images/roller-flops.png)

CS336 的五大技术支柱构成了从原始字节到对齐智能体的完整闭环：

| 阶段 | 核心支柱 | 效率视角下的核心矛盾 |
| --- | --- | --- |
| **Part 1** | **Basics（分词、架构、训练）** | 平衡表达能力（Expressivity）、梯度稳定性（Stability）与硬件效率（Efficiency） |
| **Part 2** | **Systems（核函数、并行、推理）** | 最小化 HBM 与跨卡通信的数据搬运量（Operator Fusion / Tiling / Sharding） |
| **Part 3** | **Scaling Laws（缩放定律）** | 用低成本小规模实验构建 Scaling Recipe（$\text{FLOPs}\to\text{超参}$），预测目标规模 Loss |
| **Part 4** | **Data（评测、过滤、去重、配比）** | 剔除噪声与重复语料，避免在低信息密度 Token 上消耗昂贵的 $6ND$ 算力 |
| **Part 5** | **Alignment（SFT / DPO / GRPO）** | 利用弱监督（评判比生成容易）提升推理能力，在异步 Rollout 吞吐与 On-policyness 间权衡 |

![原始 Transformer 架构结构图：现代 LLM 在此骨架上系统性替换了归一化位置、激活函数、位置编码与注意力投影形态](/assets/images/transformer-architecture.png)

---

## 二、BPE 分词器的数学权衡与渐进构造

### 2.1 为什么必须做子词压缩？

任何分词器都在解决一个双目标权衡：**词表规模 $V$**（决定 Embedding 与 LM Head 矩阵大小及词元稀疏度）与**字节压缩比 $r = \frac{L_{\text{bytes}}}{L_{\text{tokens}}}$**（决定输入序列长度）。

<div markdown="1" class="formula-card">
<div class="box-label">定量推导 · 压缩比 r 对自注意力计算量的平方级杠杆</div>

设一段原始文本的 UTF-8 字节长度为 $L_b$。若分词器的平均压缩比为 $r$（例如英文 BPE 中 $r \approx 4\text{ bytes/token}$），则送入 Transformer 的序列长度为 $S = L_b / r$：
- 线性投影（Q/K/V/O 与 MLP）的 FLOPs 与 $S$ 成正比，下降为字节级的 $\frac{1}{r}$；
- 标准自注意力矩阵乘 $Q K^\top \in \mathbb{R}^{S \times S}$ 与 $\text{Attn}\cdot V$ 的 FLOPs 与 $S^2$ 成正比，下降为字节级的：

$$\frac{\text{FLOPs}_{\text{attn}}(\text{BPE})}{\text{FLOPs}_{\text{attn}}(\text{Byte})} = \left(\frac{L_b / r}{L_b}\right)^2 = \frac{1}{r^2}$$

当 $r = 4$ 时，BPE 仅通过前置压缩就将自注意力二次项计算量与 KV Cache 长度分别缩减为纯字节模型的 **$1/16$** 与 **$1/4$**。同时，由于多字节 UTF-8 字符（如汉字占 3 字节、Emoji 占 4 字节）在未充分训练的词表中容易被拆碎，其**多语言生育率（Tokens per Character）**会显著升高，直接压缩该语言的等效上下文窗口。

</div>

![分词器将原始字符串映射为整数 Token ID 序列：前置空格、标点与高频词根会被组合成独立词元](/assets/images/tokenized-example.png)

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Character &amp; Byte 分词的极端困境</h4>
    <ul>
      <li><strong>字符级（Unicode 码点）</strong>：Unicode 17.0 含 159,801 字符，词表极大且长尾极度稀疏，同时英文压缩比仅 $1.0$，兼占最差两端。</li>
      <li><strong>字节级（UTF-8）</strong>：$V=256$ 彻底消除 OOV，但压缩比恒为 $1.0$，序列长度膨胀 $4\times$，二次注意力算力膨胀 $16\times$。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>Word vs Byte-Level BPE</h4>
    <ul>
      <li><strong>词级（Word）</strong>：压缩比高但词表无界；未见词退化为 <code>&lt;UNK&gt;</code>，破坏信息且使不同词表的困惑度不可比。</li>
      <li><strong>Byte-Level BPE</strong>：从 256 字节起步，通过 $K$ 轮高频相邻对合并获得 $V=256+K$ 词表，无 OOV 且压缩比达 $3.5\text{–}4.5\times$。</li>
    </ul>
  </div>
</div>

### 2.2 逐步拆解生产级 Byte-Level BPE 流程

<p><span class="step-badge">Step 1</span><strong>特殊词元切分与 UTF-8 预分词（Pre-tokenization）</strong>：先按 <code>&lt;|endoftext|&gt;</code> 等特殊 Token 切分文档防止其被拆散，再用 GPT-2 / <code>tiktoken</code> 正则表达式 <code>r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""</code> 将文本拆为独立预分词块并统计词频，<strong>严禁跨块合并</strong>（避免产生 <code>dog!</code> 与 <code>dog.</code> 等语义割裂词元）。</p>

<p><span class="step-badge">Step 2</span><strong>高频相邻字节对统计与确定性合并</strong>：在所有预分词块内部统计相邻对 $(a, b)$ 的加权频次；每轮选出最高频对（平局时选择<strong>字典序较大</strong>的字节对以保证确定性），分配新 ID <code>256 + i</code>，写入 <code>vocab[new_id] = vocab[a] + vocab[b]</code> 与 <code>merges[(a, b)] = new_id</code>，并增量更新受影响的相邻对计数。</p>

<p><span class="step-badge">Step 3</span><strong>高效编码与无损解码</strong>：推理 <code>encode()</code> 时先切分特殊词元并做相同正则预分词，在每个预分词块的字节序列中循环寻找合并优先级最高（训练序号最小）的相邻对进行合并；<code>decode()</code> 时先将所有 Token ID 查表映射为字节串并用 <code>b"".join(...)</code> 拼接，最后统一执行 <code>.decode("utf-8", errors="replace")</code>（切忌逐字节单独 UTF-8 解码）。</p>

下方交互模拟器展示了 BPE 逐轮统计最高频相邻对、合并生成新词元并实时提升压缩比的完整过程：

<div class="interactive-widget" data-widget="cs336-bpe-lab"></div>

---

## 三、PyTorch 内存布局、浮点格式与 Roofline 硬件边界

### 3.1 张量的物理存储与步幅索引

PyTorch 中任意 $k$ 维张量底层都是一维连续字节数组（`untyped_storage()`），逻辑维度仅由三元组 `(shape, stride, storage_offset)` 解释。

<div markdown="1" class="formula-card">
<div class="box-label">核心公式 · 行主序（Row-Major）物理地址映射</div>

对于形状为 $(d_0, d_1, \dots, d_{k-1})$、步幅为 $(s_0, s_1, \dots, s_{k-1})$、起始偏移为 $o$ 的张量，逻辑元素 $X[i_0, i_1, \dots, i_{k-1}]$ 在一维存储区中的线性索引为：

$$\text{idx}(i_0, \dots, i_{k-1}) = o + \sum_{j=0}^{k-1} i_j \cdot s_j$$

- **行主序连续条件**：$s_{k-1} = 1$，且对任意 $j < k-1$ 满足 $s_j = \prod_{m=j+1}^{k-1} d_m$。
- **为什么 `transpose()` 是零拷贝却会破坏连续性？** 对形状 `(4, 8)`、步幅 `(8, 1)` 的张量执行 `transpose(0, 1)`，PyTorch 仅将元信息改为形状 `(8, 4)`、步幅 `(1, 8)`，完全不搬动显存数据；但此时 $s_1 = 8 \ne 1$，物理内存不再按行连续，因此在调用 `.view()` 前必须显式执行 `.contiguous()` 触发重排拷贝（或使用 `einops.rearrange` 清晰表达轴重排）。

</div>

![CPU 主机内存与 GPU 高带宽显存（HBM）物理分离：模型权重、输入批次与中间激活必须驻留 GPU 显存才能发挥并行计算能力](/assets/images/cpu-gpu.png)

### 3.2 浮点格式演进：为什么 BF16 与 FP8 取代了 FP16？

在 LLM 训练中，**动态范围（由指数位 $E$ 决定）远比小数精度（由尾数位 $M$ 决定）更重要**：梯度和激活跨越多个数量级，一旦指数位不足就会迅速下溢为 0 或上溢为 `Inf`。

![FP32（1+8+23）单精度浮点位布局：最高精度基准，也是混合精度训练中主权重与优化器状态的默认格式](/assets/images/fp32.png)

![FP16（1+5+10）半精度浮点位布局：仅 5 位指数导致最小正规数约 6.1e-5，1e-8 直接下溢归零](/assets/images/fp16.png)

![BF16（1+8+7）脑浮点位布局：保留与 FP32 完全相同的 8 位指数，消除下溢风险，成为当前 LLM 训练默认低精度格式](/assets/images/bf16.png)

| 格式 | 字节 | 位分配 (S/E/M) | 关键特性与训练角色 |
| --- | --- | --- | --- |
| **FP32** | 4 B | 1 / 8 / 23 | 混合精度中的主权重（Master Weights）、AdamW 一二阶矩、Softmax / RMSNorm 归约 |
| **FP16** | 2 B | 1 / 5 / 10 | 指数位窄，`1e-8` 直接下溢为 0，训练需手动 Loss Scaling |
| **BF16** | 2 B | 1 / 8 / 7 | 具备与 FP32 同等的 $10^{\pm 38}$ 动态范围，前向/反向矩阵乘主力 |
| **FP8 (E4M3 / E5M2)** | 1 B | 1/4/3 & 1/5/2 | E4M3（$[-448,448]$）存前向权重与激活；E5M2（$[-57344,57344]$）存反向梯度 |
| **NVFP4** | 0.5 B | 4-bit + 分块缩放 | 16 个离散值配合每块独立缩放因子，Blackwell 架构支持（如 Nemotron 3 Super） |

### 3.3 Roofline 推导：矩阵乘多大才能喂饱 H100？

![GPU 计算单元（SMs）与显存（HBM）之间的带宽瓶颈：算子的算术强度决定其受限于算力还是带宽](/assets/images/compute-memory.png)

<div markdown="1" class="formula-card">
<div class="box-label">逐步推导 · Roofline 算术强度与矩阵尺寸临界点</div>

设 GPU 峰值算力为 $P_{\text{peak}}$（FLOP/s），显存带宽为 $B_{\text{mem}}$（Bytes/s），其**硬件算术强度拐点**为：

$$\text{AI}_{\text{hw}} = \frac{P_{\text{peak}}}{B_{\text{mem}}}$$

- **NVIDIA H100（BF16 稠密）**：$P_{\text{peak}} = 989.5\text{ TFLOP/s}$，$B_{\text{mem}} = 3.35\text{ TB/s} \implies \text{AI}_{\text{hw}} \approx \mathbf{295\text{ FLOPs/Byte}}$。
- **NVIDIA B200（BF16 稠密）**：$P_{\text{peak}} = 2250\text{ TFLOP/s}$，$B_{\text{mem}} = 8.0\text{ TB/s} \implies \text{AI}_{\text{hw}} \approx \mathbf{281\text{ FLOPs/Byte}}$。

现在计算 BF16（2 字节/元素）下 $n \times n$ 方阵乘法 $Y = X W$ 的算术强度：
- **计算量**：$\text{FLOPs} = 2 n^3$；
- **最小 HBM 读写量**（读 $X$、读 $W$、写 $Y$）：$\text{Bytes} = 3 \times (2 n^2) = 6 n^2$；
- **算子算术强度**：

$$\text{AI}_{\text{matmul}} = \frac{2 n^3}{6 n^2} = \frac{n}{3}$$

欲使算子进入**计算受限区**（$\text{AI}_{\text{matmul}} \ge \text{AI}_{\text{hw}}$），方阵边长必须满足：

$$n \ge 3 \cdot \text{AI}_{\text{hw}} \approx 3 \times 295 = 885$$

同理，对于一般矩形矩阵乘 $(M \times K) \times (K \times N)$（典型如推理时 Batch 大小为 $B$ 的线性投影 $M = B,\; K = N = d$），当 $B \ll d$ 时读权重 $2 d^2$ 主导总流量，算术强度退化为 $\frac{2 B d^2}{2 d^2} = B$——**这就是为何单样本自回归 Decode（$B=1,\; \text{AI}\approx 1 \ll 295$）严重访存受限，必须通过增大推理 Batch Size 逼近 $B \approx 295$ 才能充分利用 GPU 算力！**

</div>

---

## 四、逐步推导 Transformer 训练的 FLOPs 与显存账本

### 4.1 精确推导：$2ND \to 4ND \to 6ND$ 究竟从何而来？

![深度网络前向与反向计算图：每层线性变换在前向做 1 次矩阵乘，反向须分别对激活与权重各做 1 次同等规模矩阵乘](/assets/images/deep-network.png)

<div markdown="1" class="formula-card">
<div class="box-label">逐步推导 · 从单个线性层到完整 SwiGLU Transformer 的 FLOPs 账本</div>

<p><span class="step-badge">Step 1</span><strong>单层线性变换的 1 : 2 前反向比例</strong></p>

设单层输入激活 $H_{\text{in}} \in \mathbb{R}^{T \times d_{\text{in}}}$（$T = B \cdot S$ 为当前批次总 Token 数），权重 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$（参数量 $N_\ell = d_{\text{in}} d_{\text{out}}$）：
- **前向传播** $H_{\text{out}} = H_{\text{in}} W$：需要 $2 T d_{\text{in}} d_{\text{out}} = \mathbf{2 T N_\ell}$ FLOPs。
- **反向传播**需要执行**两次**矩阵乘：
  1. 计算上游激活梯度 $\nabla_{H_{\text{in}}}\mathcal{L} = (\nabla_{H_{\text{out}}}\mathcal{L}) W^\top$：需要 $2 T d_{\text{out}} d_{\text{in}} = 2 T N_\ell$ FLOPs；
  2. 计算本层权重梯度 $\nabla_{W}\mathcal{L} = H_{\text{in}}^\top (\nabla_{H_{\text{out}}}\mathcal{L})$：需要 $2 d_{\text{in}} T d_{\text{out}} = 2 T N_\ell$ FLOPs。
- **单层小计**：前向 $2 T N_\ell$，反向 $4 T N_\ell$，合计 **$6 T N_\ell$ FLOPs**。

<p><span class="step-badge">Step 2</span><strong>逐项展开现代 Pre-Norm SwiGLU Transformer 单层的前向矩阵乘</strong></p>

设隐层维度为 $d$，前馈层宽度为 $d_{\text{ff}}$（SwiGLU 通常取 $d_{\text{ff}} = \frac{8}{3}d$），层数为 $L$，序列长度为 $S$，批大小为 $B$（$T = B S$）：

| 模块内矩阵乘法 | 张量形状变化 | 单层参数量 | 单层前向 FLOPs |
| --- | --- | --- | --- |
| **Q / K / V 线性投影** | $(T, d) \times (d, d) \times 3$ | $3 d^2$ | $6 T d^2$ |
| **注意力打分 $Q K^\top$** | $B \cdot H \cdot [(S, d_h) \times (d_h, S)]$ | $0$（无参数） | $2 B S^2 d = 2 T S d$ |
| **注意力加权 $\text{Attn}\cdot V$** | $B \cdot H \cdot [(S, S) \times (S, d_h)]$ | $0$（无参数） | $2 B S^2 d = 2 T S d$ |
| **输出投影 $W_O$** | $(T, d) \times (d, d)$ | $d^2$ | $2 T d^2$ |
| **SwiGLU 前馈层（$W_1, W_3, W_2$）** | $(T, d)\to(T, d_{\text{ff}})\times 2$ + $(T, d_{\text{ff}})\to(T, d)$ | $3 d\, d_{\text{ff}} \approx 8 d^2$ | $6 T d\, d_{\text{ff}} \approx 16 T d^2$ |
| **单层 Transformer Block 合计** | — | $N_{\text{layer}} = 4 d^2 + 3 d\, d_{\text{ff}} \approx 12 d^2$ | $2 T N_{\text{layer}} + 4 T S d$ |

<p><span class="step-badge">Step 3</span><strong>汇总 $L$ 层 + 输出词表投影（LM Head）得到精确总 FLOPs</strong></p>

设模型非嵌入投影总参数量为 $N = L (4 d^2 + 3 d\, d_{\text{ff}}) + d V$（输入 Embedding 是查表操作，FLOPs 为 0；输出 LM Head 为 $(T, d) \times (d, V)$，前向贡献 $2 T d V$）。汇总全模型一次前向与反向（反向取前向的 2 倍）：

$$\text{FLOPs}_{\text{fwd}} = 2 T N + 4 L T S d$$

$$\text{FLOPs}_{\text{step}} = \text{FLOPs}_{\text{fwd}} + \text{FLOPs}_{\text{bwd}} = \underbrace{6 T N}_{\text{线性投影主导项}} + \underbrace{12 L T S d}_{\text{上下文二次修正项}}$$

对比两项之比（利用 $N_{\text{layer}} \approx 12 d^2$）：

$$\frac{\text{注意力二次项}}{\text{线性投影项}} \approx \frac{12 L T S d}{6 T (12 L d^2)} = \frac{S}{6 d}$$

**深刻结论**：当上下文长度 $S \ll 6 d$ 时（例如 $d=4096,\; S=2048 \implies S/(6d) \approx 8\%$），线性投影主导全模型计算，**$C \approx 6 N D$ 是极佳近似**；但当进入超长上下文（如 $S = 16384$ 甚至 $128\text{K}$ 且 $S \gtrsim 6 d$）时，注意力二次项 $12 L T S d$ 将超过全部线性层成为绝对算力瓶颈！

</div>

### 4.2 精确推导：$16\Psi$ 静态显存与动态激活显存

<div markdown="1" class="formula-card">
<div class="box-label">逐步推导 · 混合精度 AdamW 的 16Ψ 静态显存与激活显存缩放</div>

<p><span class="step-badge">Step 1</span><strong>静态显存（仅依赖总参数量 $\Psi$，与 Batch Size 无关）</strong></p>

在标准混合精度 AdamW 训练中，为了避免 BF16 精度下微小步长更新（$\alpha_t \cdot m / \sqrt{v} \sim 10^{-5}$）在加到较大权重上时被截断丢失，优化器通常维护一份 **FP32 主权重副本（Master Weights）** 与 FP32 一阶/二阶矩：

| 张量 | 精度 | 每参数字节数 | 存在原因 |
| --- | --- | --- | --- |
| 模型权重（前/反向计算副本） | BF16 | $2\text{ B}$ | 驱动 Tensor Core 高速矩阵乘 |
| 参数梯度 | BF16 | $2\text{ B}$ | 反向传播累加梯度 |
| FP32 主权重（Master Copy） | FP32 | $4\text{ B}$ | 防止小步长更新在 BF16 下发生舍入停滞（Rounding Stall） |
| AdamW 一阶矩 $m$ | FP32 | $4\text{ B}$ | 维持跨步指数移动平均的数值精度 |
| AdamW 二阶矩 $v$ | FP32 | $4\text{ B}$ | 防止梯度平方 $g^2$ 下溢 |
| **混合精度静态显存合计** | — | **$16\text{ B/param}$** | **与纯 FP32 AdamW（4+4+4+4 = 16B）恰好同为 $16\Psi$ 字节！** |

> 注：若省略 FP32 主权重（直接原地更新 BF16 权重或采用随机舍入 Stochastic Rounding），静态显存可降至 $2 + 2 + 4 + 4 = \mathbf{12\Psi}$ 字节（即 `lecture_02.py` 开篇速算所用的系数）。

<p><span class="step-badge">Step 2</span><strong>动态激活显存（随 $B, S, L$ 急速膨胀）</strong></p>

反向传播计算各层权重梯度和非线性导数时，必须缓存前向中间激活。对单层标准 Transformer Block（不含 FlashAttention 重算优化），缓存项包括 RMSNorm 输入、QKV/O 输入、注意力分数 $Q K^\top$ 与 Softmax 概率（形状 $(B, H, S, S)$）以及 SwiGLU 的门控与激活输入，总元素量级为：

$$\text{Mem}_{\text{act}}(\text{BF16}) \approx 2 L \cdot \Big(c_1 B S d + c_2 B H S^2\Big)\text{ bytes}$$

其中典型系数 $c_1 \approx 10\text{–}16$（含残差、QKV、MLP 中间态），$c_2 \approx 2\text{–}4$（注意力得分与概率矩阵）。采用 FlashAttention 消除显式 $S \times S$ 矩阵存储后，激活显存退化为线性项 $O(B S L d)$；再叠加词表 Logits $(B, S, V)$ 的交叉熵缓存（FP32 下 $4 B S V$ 字节，在 $V=128\text{K}\text{–}200\text{K}$ 时极其可观），即构成完整峰值显存。

<p><span class="step-badge">Step 3</span><strong>为什么每隔 $\sqrt{L}$ 层设置激活检查点是最优折中？</strong></p>

设网络共 $L$ 层，每隔 $k$ 层保存 1 个检查点，则：
- **检查点常驻显存**：共存储 $L / k$ 个边界激活；
- **反向重算工作区显存**：反向恢复某一长度为 $k$ 的分段时，需临时保存该段内全部 $k$ 层激活；
- **峰值激活显存**为两者之和 $M(k) \propto \frac{L}{k} + k$。由均值不等式 $\frac{L}{k} + k \ge 2\sqrt{L}$，当且仅当：

$$k^* = \sqrt{L}$$

时，峰值激活显存取得全局最小值 **$O(\sqrt{L})$**！同时，每一层在整个反向过程中**至多被重算一次**，因此额外计算量恰好等于 1 次前向传播（$2ND$），总训练算力仅从 $6ND$ 增至 **$8ND$（+33%）**。

</div>

使用下方交互账本工具，亲自调节参数量 $N$、训练 Token 数 $D$ 与 H100 卡数，直观验证 $6ND$、$16\Psi$ 静态显存与单卡可容纳性阈值：

<div class="interactive-widget" data-widget="cs336-accounting"></div>

---

## 五、核心要点速览与定量自测练习

<div markdown="1" class="takeaway">
**本讲工程速查卡片**
1. **BPE 黄金铁律**：256 字节起步 + GPT-2/tiktoken 正则预分词（禁跨边界合并）+ 字典序平局裁决 + 特殊词元保护 + 整串 UTF-8 解码。
2. **算力铁律**：线性投影前向 $2ND$、反向 $4ND$、总计 $6ND$；长上下文（$S \gtrsim 6d$）必须计入注意力二次项 $+12 L T S d$。
3. **Roofline 铁律**：H100 BF16 拐点 $\approx 295\text{ FLOPs/Byte}$；逐元素算子（ReLU/GELU）与单样本 Decode（矩阵-向量乘）均严重访存受限，大矩阵乘（训练/Prefill）才计算受限。
4. **显存铁律**：混合精度 AdamW 静态显存为 $16\Psi$（含主权重）或 $12\Psi$（无主权重）；激活显存受控于梯度累积（$\div K$）与 $\sqrt{L}$ 激活检查点（$O(L)\to O(\sqrt{L})$，算力 $+33\%$）。
</div>

### 定量自测练习

{% details 思考题 1：UTF-8 多字节解码陷阱与压缩比计算 %}
**题目**：
1. 为什么下面这个看似合理的解码函数在处理 `"你好".encode("utf-8")` 时会直接崩溃？
   ```python
   def decode_wrong(bytestring: bytes) -> str:
       return "".join([bytes([b]).decode("utf-8") for b in bytestring])
   ```
2. 某篇英文文章共 $100{,}000$ 字节。若 Byte-Level BPE 分词器达到 $4.0\text{ bytes/token}$ 的压缩比，相较纯字节分词器，单层标准自注意力中 $Q K^\top$ 矩阵乘法的 FLOPs 降低了多少倍？

**解答**：
1. UTF-8 是变长编码，汉字 `"你"` 编码为 3 字节 `b"\xe4\xbd\xa0"`，其中每个单字节的值均 $\ge 128$（最高位为 1），单独拿出来都不是合法的 UTF-8 字符序列。`bytes([b]).decode("utf-8")` 试图逐字节独立解码，立刻抛出 `UnicodeDecodeError`。正确做法是将全部字节拼接为一个完整 `bytes` 对象后统一调用 `.decode("utf-8", errors="replace")`。
2. 纯字节分词器序列长度 $S_{\text{byte}} = 100{,}000$；压缩比 $r = 4.0$ 时 BPE 序列长度 $S_{\text{bpe}} = 25{,}000$。由于 $Q K^\top$ 的 FLOPs 为 $2 B S^2 d \propto S^2$，计算量降低为原来的 $(1/4)^2 = \mathbf{1/16}$（即 **降低 16 倍**）。
{% enddetails %}

{% details 思考题 2：H100 上独立运行 GELU vs ReLU 及推理 Batch 临界值 %}
**题目**：
NVIDIA H100 的 BF16 稠密峰值为 $989.5\text{ TFLOP/s}$，HBM 带宽为 $3.35\text{ TB/s}$。
1. 对长度为 $n = 2^{20}$ 的 BF16 向量独立执行 ReLU（$n$ FLOPs）与 GELU（约 $20n$ FLOPs），分别计算两者的通信时间、计算时间与理论执行时间（假设通信与计算完全重叠）。为何 GELU 算力大 20 倍却并不更慢？
2. 在自回归 Decode 阶段，考虑单个线性层 $W \in \mathbb{R}^{d \times d}$（$d = 8192$，BF16 存储），批大小为 $B$。近似忽略输入/输出激活的微小读写，估算需要多大的批大小 $B$ 才能让该投影从访存受限转为计算受限？

**解答**：
1. 两种算子在 BF16 下均需读取 $2n$ 字节并写回 $2n$ 字节，总流量 $\text{Bytes} = 4n = 4 \times 1{,}048{,}576 \approx 4.194 \times 10^6\text{ B}$。
   - **通信时间**（两者相同）：$T_{\text{comm}} = \frac{4.194\times 10^6}{3.35\times 10^{12}} \approx \mathbf{1.25\ \mu s}$。
   - **ReLU 计算时间**：$T_{\text{comp, ReLU}} = \frac{1.049\times 10^6}{989.5\times 10^{12}} \approx 0.00106\ \mu s$。
   - **GELU 计算时间**：$T_{\text{comp, GELU}} = \frac{20.97\times 10^6}{989.5\times 10^{12}} \approx 0.0212\ \mu s$。
   - 两者均满足 $T_{\text{comp}} \ll T_{\text{comm}}$（算术强度分别为 $0.25$ 与 $5.0$，远低于硬件拐点 $295$），总耗时 $T = \max(T_{\text{comm}}, T_{\text{comp}}) \approx 1.25\ \mu s$，完全被 HBM 带宽锁死。
2. 矩阵乘 $(B \times d) \times (d \times d)$ 的计算量为 $2 B d^2$，读权重矩阵流量为 $2 d^2$（当 $B \ll d$ 时激活读写 $4Bd$ 可忽略），算术强度 $\text{AI} \approx \frac{2 B d^2}{2 d^2} = B$。要达到 H100 拐点 $\text{AI}_{\text{hw}} \approx 295$，至少需要 **$B \approx 295$**（若计入读写激活，解 $\frac{2Bd^2}{2d^2 + 4Bd} = 295$ 得 $B \approx 318$）。
{% enddetails %}

{% details 思考题 3：GPT-2 XL 在短上下文（S=1024）与长上下文（S=16384）下的前向 FLOPs 迁移 %}
**题目**：
沿用 CS336 Assignment 1 的 GPT-2 XL 现代架构配置：$L = 48$，$d = 1600$，$H = 25$，$d_{\text{ff}} = 4288$（SwiGLU 三矩阵 $W_1, W_2, W_3$），$V = 50{,}257$，批大小 $B = 1$。
1. 当上下文长度 $S = 1024$ 时，计算单次前向传播中 (a) 全部线性投影（含 LM Head）的 FLOPs 与 (b) 全部注意力矩阵乘（$QK^\top$ 与 $\text{Attn}\cdot V$）的 FLOPs 及其占比。
2. 当上下文长度增至 $S = 16{,}384$（增大 $16\times$）时，这两部分的占比如何变化？

**解答**：
1. 先计算非嵌入线性投影总参数量 $N$：
   - 单层注意力投影（$W_Q, W_K, W_V, W_O$）：$4 d^2 = 4 \times 1600^2 = 10.24\text{ M}$；
   - 单层 SwiGLU（$W_1, W_2, W_3$）：$3 \times 1600 \times 4288 = 20.5824\text{ M}$；
   - $48$ 层总计：$48 \times 30.8224\text{ M} \approx 1.4795\text{ B}$；
   - LM Head：$d \times V = 1600 \times 50{,}257 \approx 80.41\text{ M}$；
   - 非嵌入总投影参数 $N \approx 1.560\text{ B}$。
   - **$S = 1024$ 前向 FLOPs**（合计 $3.517\text{ TFLOPs}$）：
     - 线性投影：$2 S N = 2 \times 1024 \times 1.560\times 10^9 \approx \mathbf{3.195\text{ TFLOPs}}$（占 **90.8%**）；
     - 注意力二次项：$4 L S^2 d = 4 \times 48 \times 1024^2 \times 1600 \approx \mathbf{0.322\text{ TFLOPs}}$（占 **9.2%**）。
2. **$S = 16{,}384$（$16\times$）前向 FLOPs**：
   - 线性投影按 $S$ 线性增长 $16\times$：$3.195 \times 16 \approx \mathbf{51.12\text{ TFLOPs}}$（占比跌至 **38.3%**）；
   - 注意力二次项按 $S^2$ 平方增长 $256\times$：$0.322 \times 256 \approx \mathbf{82.46\text{ TFLOPs}}$（占比飙升至 **61.7%**，总计 $133.58\text{ TFLOPs}$）。
   - 验证速算公式：$\frac{S}{6d} = \frac{16384}{6 \times 1600} \approx 1.71$，注意力计算量已反超全部线性投影之和，直观印证了长上下文下 $6ND$ 近似失效的现象。
{% enddetails %}

{% details 思考题 4：8× H100 训练 70B 模型为何必须引入模型/优化器并行与检查点？ %}
**题目**：
假设在 1 台 8× H100（80 GB/卡，总显存 640 GB）节点上使用标准混合精度 AdamW（含 FP32 主权重，静态显存 $16\text{ Bytes/param}$）训练一个 70B 参数模型。
1. 仅静态显存需要多少 GB？能否放进单台 8× H100 节点？
2. 若模型缩小为 14B 参数，静态显存切分到 8 卡后每卡占多少 GB？若不启用激活检查点时每卡激活显存为 96 GB，采用梯度累积（微批数 $K=4$）后每卡峰值显存能否安全装入 80 GB H100？

**解答**：
1. 70B 参数的混合精度 AdamW 静态显存为 $70 \times 10^9 \times 16\text{ B} = \mathbf{1120\text{ GB}}$（约 $1.04\text{ TiB}$），远超单节点 8× H100 的 $640\text{ GB}$ 总显存上限（即使采用无主权重的 $12\text{ B/param}$ 也需 $840\text{ GB} > 640\text{ GB}$），因此必须跨多节点切分（ZeRO-3 / FSDP + Tensor/Pipeline Parallelism）。
2. 对于 14B 模型：
   - 全部静态显存 $= 14 \times 16 = 224\text{ GB}$；通过 ZeRO-3 / FSDP 均匀切分到 8 卡，每卡静态显存 $= 224 / 8 = \mathbf{28\text{ GB}}$。
   - 不做梯度累积时，每卡总显存 $= 28 + 96 = 124\text{ GB} > 80\text{ GB}$（OOM）。
   - 开启 $K=4$ 步梯度累积后，每步微批次激活显存压缩至 $96 / 4 = \mathbf{24\text{ GB}}$，每卡总峰值显存降至 $28 + 24 = \mathbf{52\text{ GB}} < 80\text{ GB}$，在留足 PyTorch 显存池碎片与通信缓冲区后可稳定运行。
{% enddetails %}
