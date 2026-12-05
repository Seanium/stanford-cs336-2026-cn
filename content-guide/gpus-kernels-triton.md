---
title: L5–L6：GPU/TPU 硬件微架构、Profiling 与 Triton 核函数（交互精学版）
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 内存墙与硬件微架构</div>
    <p>拆解 NVIDIA A100/H100/B200 的 SM/SRAM/HBM 存储层级，并与 Google TPU 的脉动阵列 MXU 及 ICI Torus 架构做系统级对比。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">02 · Roofline 脊点与六大优化法则</div>
    <p>从第一性原理推导 A100/H100/B200/TPU v5p 的算术强度拐点，定量掌握低精度、算子融合、重计算、合并访存与分块（Tiling）。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">03 · FlashAttention IO 复杂度证明</div>
    <p>严密推导 Online Softmax 的数学等价性，并证明分块融合如何将注意力 HBM 访存从 $O(N^2)$ 压缩至 $O(N^2 d^2 / M)$。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · Profiling 与手写 Triton/CUDA</div>
    <p>基于 B200 实测 Profile 数据剖析 <code>torch.compile</code>、PTX 汇编、1D/2D 块指针寻址、掩码单位元与融合矩阵乘核函数。</p>
  </div>
</div>

---

## 一、GPU 与 TPU 硬件微架构全景

<span class="step-badge">Step 1</span> **为什么大模型性能的核心矛盾是“数据搬运”而非“算术运算”？**

随着 Dennard Scaling 终结，GPU 依靠海量轻量级并行计算单元在十年间实现了超过 $1000\times$ 的算力跃升，但片外 HBM 显存带宽的增速远远落后于片上矩阵乘算力的增速（**Memory Wall，内存墙**）。

![算力峰值与显存带宽的剪刀差：硬件 FLOP/s 扩展速度显著高于 HBM 带宽增速，导致低算术强度算子长期受限于访存吞吐](/assets/images/compute-memory.png)

<div markdown="1" class="intuition-box">
<div class="box-label">核心系统直觉 · 存储层级带宽数量级差</div>

在 NVIDIA B200（148 个 SM）上，三级核心存储的带宽存在显著的数量级断层：
- **片上寄存器文件（Register File）**：约 **447 TB/s**（每 SM 256 KB）
- **片上 L1 缓存 / 共享内存（SRAM）**：约 **40 TB/s**（每 SM 256 KB，单位字节成本约为 DRAM 的 $100\times$）
- **片外全局显存（HBM3e）**：**8.0 TB/s**（总容量 192 GB）

任何一次不必要的 HBM 往返读写，其带宽代价都是片上共享内存的 $5\times$、寄存器文件的 $55\times$ 以上。所有现代 GPU 系统优化的本质，都是**让数据尽可能停留在寄存器与共享内存（SRAM）中反复复用**。

</div>

![GPU 硬件执行单元与多级存储层级：SM 内置寄存器与共享内存，跨 SM 通过片上 L2 缓存与片外 HBM 交换数据](/assets/images/gpu-hardware.png)

### GPU（SIMT 多 SM）vs TPU（Systolic Array 巨型 MXU）架构权衡

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>NVIDIA GPU（A100 / H100 / B200）</h4>
    <ul>
      <li><strong>执行架构</strong>：108–148 个独立 SM；每个 SM 内按 32 线程构成 <strong>Warp</strong>，以 SIMT 锁步执行，靠硬件零开销 Warp 切换隐藏 HBM 延迟。</li>
      <li><strong>存储特性</strong>：256 KB 寄存器 + 192–256 KB L1/SMEM（B200 另增专用 Tensor Memory TMEM；H100/B200 支持 Thread Block Cluster 分布式共享内存）。</li>
      <li><strong>优势边界</strong>：对分支控制、稀疏算子、动态形状和自定义 CUDA/Triton 核函数拥有极高灵活性。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>Google TPU（v5p / v6e）</h4>
    <ul>
      <li><strong>执行架构</strong>：每芯片仅含少量超大型 <strong>TensorCore（TC）</strong>，核心为二维脉动阵列 <strong>MXU</strong>（如 $128\times 128$ 或 $256\times 256$）与向量单元 <strong>VPU</strong>；无 Warp 概念。</li>
      <li><strong>存储特性</strong>：大容量软件显式管理的片上 <strong>VMEM</strong>（SRAM），数据以连续大块张量流式泵入 MXU 脉动阵列，极低控制开销。</li>
      <li><strong>优势边界</strong>：高密集矩阵乘的面积/功耗效率极高；芯片间通过原生 <strong>ICI 2D/3D Torus</strong> 直连，适合超大规模同步预训练。</li>
    </ul>
  </div>
</div>

![CPU 与 GPU 硬件设计哲学对比：CPU 将面积用于控制流与大缓存以优化单线程延迟，GPU 将面积用于密集 ALU 与并行线程吞吐](/assets/images/cpu-gpu.png)

---

## 二、数学推导 1：Roofline 脊点（H100 vs B200 vs TPU v5p）与 GEMM 饱和阈值

<span class="step-badge">Step 2</span> **精准量化“内存受限”与“计算受限”的临界点**

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 · Roofline 脊点与 GEMM 算术强度临界条件</div>

设硬件在目标数值精度（此处取现代 LLM 训练主力格式 **BF16 稠密矩阵乘**）下的峰值算力为 $P_{\text{peak}}$（TFLOP/s），HBM 显存带宽为 $B_{\text{HBM}}$（TB/s）。

**1. 硬件脊点（Ridge Point）定义**

算子要同时吃满算力与带宽，必须满足计算时间等于访存时间：

$$T_{\text{compute}} = T_{\text{mem}} \implies \frac{\text{FLOPs}}{P_{\text{peak}}} = \frac{\text{Bytes}}{B_{\text{HBM}}} \implies I^* = \frac{\text{FLOPs}}{\text{Bytes}} = \frac{P_{\text{peak}}}{B_{\text{HBM}}}$$

代入四款主流数据中心加速器的 BF16 稠密峰值规格（注意单位换算：$1\text{ TFLOP/s} \div 1\text{ TB/s} = 1\text{ FLOP/Byte}$）：

| 加速器 | BF16 稠密峰值 $P_{\text{peak}}$ | HBM 带宽 $B_{\text{HBM}}$ | 脊点 $I^* = P_{\text{peak}} / B_{\text{HBM}}$ | 含义（每搬运 1 字节须完成的 BF16 FLOPs） |
| :--- | :---: | :---: | :---: | :--- |
| **NVIDIA A100** | 312 TFLOP/s | 2.00 TB/s | **156 FLOP/B** | 每搬运 1 个 BF16 元素（2 B）需做 312 FLOPs |
| **NVIDIA H100 SXM** | 989 TFLOP/s | 3.35 TB/s | **295 FLOP/B** | 脊点较 A100 暴涨 $1.89\times$，内存墙显著加剧 |
| **NVIDIA B200** | 2250 TFLOP/s | 8.00 TB/s | **281 FLOP/B** | HBM3e 带宽翻倍至 8 TB/s，稳住脊点在 ~280 |
| **Google TPU v5p** | 459 TFLOP/s | 2.76 TB/s | **166 FLOP/B** | 算存比相对均衡，中等批量即可打满 MXU |

**2. 推导线性层 $Y = XW$ 进入计算受限区的最小 Batch 阈值**

设输入激活 $X \in \mathbb{R}^{B \times K}$、权重 $W \in \mathbb{R}^{K \times N}$、输出 $Y \in \mathbb{R}^{B \times N}$，均以 BF16（每元素 2 字节）存储。在理想分块且输入/输出各仅读写 HBM 一次的条件下：
- 总浮点计算量：$\text{FLOPs} = 2 B K N$
- 总 HBM 读写字节数：$\text{Bytes} = 2(B K + K N + B N)$

因此该矩阵乘的算术强度为：

$$I_{\text{GEMM}} = \frac{2 B K N}{2(B K + K N + B N)} = \frac{1}{\frac{1}{N} + \frac{1}{B} + \frac{1}{K}}$$

在 LLM 的常见投影层中，模型宽度 $K, N \gg B$（例如 $K = N = 8192$），此时 $\frac{1}{N} + \frac{1}{K} \ll \frac{1}{B}$，上式简化为：

$$I_{\text{GEMM}} \approx B \quad (\text{FLOP/Byte})$$

要求进入计算受限区（$I_{\text{GEMM}} \ge I^*$），立即得到一个极其清晰的工程法则：
- 在 **H100** 上，当有效 Token 批量 $B \gtrsim 295$ 时，BF16 线性层才能打满 Tensor Core；
- 当推理 Decode 阶段 $B = 1$ 时，$I_{\text{GEMM}} \approx 1 \ll 295$，GPU 算力利用率不足 $0.4\%$，完全处于内存受限区！

</div>

### 突破内存墙的六项硬件/算法机制总览

1. **消除控制分歧（Control Divergence）**：避免 Warp 内 32 线程走不同 `if/else` 路径导致硬件串行屏蔽执行。
2. **低精度计算（BF16 / FP8 / MXFP8 / MXFP4）**：逐元素 ReLU 从 FP32（8 B/FLOP）降至 FP16（4 B/FLOP）直接提速 $2\times$；Blackwell **MXFP8** 使用 E4M3 数值配每 32 元素共享的 E8M0 缩放因子（反向转置需重新量化），**MXFP4** 进一步压缩至每 16 元素共享一个 E4M3 缩放因子。
3. **算子融合（Operator Fusion）**：如 $\sin^2 x + \cos^2 x$ 从 5 次核函数启动（多轮 HBM 落盘）合并为 1 次启动、1 读 1 写。
4. **重计算（Activation Checkpointing）**：如 3 层堆叠 Sigmoid 放弃保存中间激活，反向重算将 HBM 读写从 8 次降至 5 次（减少 $37.5\%$ 带宽消耗），由 `AOTAutograd` 最小割自动规划。
5. **显存合并访问（Memory Coalescing）**：同一 Warp 的 32 线程连续访问同一个 128 B 缓存行（$32 \times 4\text{ B}$），充分利用 DRAM 行缓冲突发传输。
6. **分块计算（Tiling）**：将 $N \times N$ 矩阵乘的 $T \times T$ 子块载入共享内存复用，每元素 HBM 读次数从 $N$ 降至 $N/T$，算术强度从 $O(1)$ 提升至 $O(T)$。

---

## 三、数学推导 2：Warp 占用率与 Wave Quantization（矩阵尺寸之谜）

<span class="step-badge">Step 3</span> **为什么方阵维度从 $1792$ 增至 $1793$，A100 耗时几乎翻倍？**

<div markdown="1" class="formula-card">
<div class="box-label">定量推导 · SM 占用率约束与波次量化公式</div>

**1. 寄存器受限的 Warp 占用率（Lecture 6 实算）**

设每个 SM 的硬件上限为 $R_{\max} = 65536$ 个 32-bit 寄存器、最大并发 Warp 数为 $W_{\max} = 64$。若核函数每个 Block 含 $T_b$ 个线程，每线程使用 $r$ 个寄存器（$r \le 255$），则每 SM 可驻留的 Block 上限为：

$$N_{\text{blk/SM}} = \left\lfloor \frac{R_{\max}}{T_b \cdot r} \right\rfloor, \qquad \text{Occupancy} = \frac{N_{\text{blk/SM}} \cdot (T_b / 32)}{W_{\max}}$$

代入 Lecture 6 的示例参数 $T_b = 128,\; r = 160$：

$$N_{\text{blk/SM}} = \left\lfloor \frac{65536}{128 \times 160} \right\rfloor = \left\lfloor \frac{65536}{20480} \right\rfloor = 3, \qquad \text{Occupancy} = \frac{3 \times 4}{64} = 18.75\%$$

**2. 波次量化（Wave Quantization）与 A100 $1792 \to 1793$ 断崖**

设网格总线程块数为 $G$，GPU 共有 $S$ 个 SM（假设每 SM 并发 1 个大 GEMM Tile），则必须执行的波次数为：

$$N_{\text{waves}} = \left\lceil \frac{G}{S} \right\rceil$$

在 **A100**（$S = 108$）上使用分块尺寸 $(B_M, B_N) = (256, 128)$ 计算方阵乘法：
- 当 $M = N = 1792$ 时：

$$G_{1792} = \left\lceil \frac{1792}{256} \right\rceil \times \left\lceil \frac{1792}{128} \right\rceil = 7 \times 14 = 98 \le 108 \implies N_{\text{waves}} = 1$$

- 当 $M = N = 1793$ 时（维度仅增加 1）：

$$G_{1793} = \left\lceil \frac{1793}{256} \right\rceil \times \left\lceil \frac{1793}{128} \right\rceil = 8 \times 15 = 120 > 108 \implies N_{\text{waves}} = 2$$

第二波仅运行 $120 - 108 = 12$ 个块，高达 $96 / 108 = 88.9\%$ 的 SM 处于空转状态，导致实测延迟直接跃升近一倍！同理，在 **B200**（$S=148$）上若启动 $G=160$ 个块，第二波仅 12 个块处于工作态。因此工程中应确保张量维度对齐分块尺寸并尽量使总块数整除 SM 数量。

</div>

![分块 GEMM 示意图：将输出矩阵 C 切分为固定大小的 Tile 并分配给不同 SM 线程块，沿 K 维迭代载入 A 与 B 的子块至片上共享内存复用](/assets/images/gemm_tiled.png)

---

## 四、数学推导 3：FlashAttention 的 Online Softmax 与 HBM IO 复杂度证明

<span class="step-badge">Step 4</span> **严格证明 FlashAttention 为何能在保持数学精确等价的同时大幅加速**

标准注意力 $O = \operatorname{softmax}(QK^\top / \sqrt{d}) V$（其中 $Q, K, V, O \in \mathbb{R}^{N \times d}$）的瓶颈并非 $4 N^2 d$ 的矩阵乘 FLOPs，而是对 $N \times N$ 中间矩阵 $S$ 和 $P$ 的反复 HBM 读写。

<div markdown="1" class="formula-card">
<div class="box-label">证明 A · Online Softmax 的数学等价性（归纳证明）</div>

将某一行注意力打分向量 $s \in \mathbb{R}^N$ 切分为两个连续块 $s = [s^{(1)},\; s^{(2)}]$，对应的 Value 矩阵块为 $V = \begin{bmatrix} V^{(1)} \\ V^{(2)} \end{bmatrix}$。

1. **处理第 1 块后**：记局部最大值为 $m^{(1)} = \max(s^{(1)})$，未归一化累加分子与分母为：

$$l^{(1)} = \sum_{k \in B_1} e^{s_k - m^{(1)}}, \qquad \tilde{o}^{(1)} = \sum_{k \in B_1} e^{s_k - m^{(1)}} v_k$$

2. **到达第 2 块时**：更新全局最大值 $m^{(2)} = \max(m^{(1)},\; \max(s^{(2)}))$。利用指数律 $e^{s_k - m^{(2)}} = e^{m^{(1)} - m^{(2)}} \cdot e^{s_k - m^{(1)}}$，对历史分母与分子乘以标量修正因子 $\alpha = e^{m^{(1)} - m^{(2)}} \in (0, 1]$：

$$l^{(2)} = e^{m^{(1)} - m^{(2)}} l^{(1)} + \sum_{k \in B_2} e^{s_k - m^{(2)}} = \sum_{k \in B_1 \cup B_2} e^{s_k - m^{(2)}}$$

$$\tilde{o}^{(2)} = e^{m^{(1)} - m^{(2)}} \tilde{o}^{(1)} + \sum_{k \in B_2} e^{s_k - m^{(2)}} v_k = \sum_{k \in B_1 \cup B_2} e^{s_k - m^{(2)}} v_k$$

3. **最终归一化**：遍历完所有块 $1, \dots, T_c$ 后，仅做一次除法：

$$o = \frac{\tilde{o}^{(T_c)}}{l^{(T_c)}} = \frac{\sum_{k=1}^N e^{s_k - m^{(T_c)}} v_k}{\sum_{k=1}^N e^{s_k - m^{(T_c)}}} = \operatorname{softmax}(s) V$$

证毕！全程无需回看历史 $S_{ij}$ 块，也不必将任何 $N \times N$ 矩阵落盘至 HBM。

</div>

<div markdown="1" class="formula-card">
<div class="box-label">证明 B · Standard Attention vs FlashAttention 的 HBM IO 复杂度对比</div>

设单个 SM 的片上 SRAM 容量为 $M$（以元素个数计），且满足 $d \le M \le N d$。

**1. 标准注意力（Standard Attention）的 HBM 读写总量**
- 计算 $S = QK^\top$：读 $Q, K$（$2Nd$），写 $S$（$N^2$）；
- 计算 $P = \operatorname{softmax}(S)$：读 $S$（$N^2$），写 $P$（$N^2$）；
- 计算 $O = PV$：读 $P, V$（$N^2 + Nd$），写 $O$（$Nd$）。
- **总 HBM 访问量**：

$$\text{IO}_{\text{standard}} = 4Nd + 4N^2 = \Theta(N^2 + Nd)$$

**2. FlashAttention 的分块 HBM 读写总量**

在片上 SRAM 中同时驻留 $Q_i \in \mathbb{R}^{B_r \times d}$、$K_j, V_j \in \mathbb{R}^{B_c \times d}$、$O_i \in \mathbb{R}^{B_r \times d}$ 以及局部得分块 $S_{ij} \in \mathbb{R}^{B_r \times B_c}$。为确保全部驻留于容量 $M$ 的 SRAM 中，取块大小：

$$B_c = \left\lceil \frac{M}{4d} \right\rceil, \qquad B_r = \min\!\left(\left\lceil \frac{M}{4d} \right\rceil,\; d\right)$$

验证 SRAM 占用：$(B_r d + 2 B_c d + B_r d) \le 4 \cdot \frac{M}{4d} \cdot d = M$，且局部得分块 $B_r B_c \le d \cdot \frac{M}{4d} = \frac{M}{4}$（常数倍内可完全容纳）。

统计两层循环（外层遍历 $T_c = \lceil N / B_c \rceil$ 个 $K_j, V_j$ 块，内层遍历 $T_r = \lceil N / B_r \rceil$ 个 $Q_i, O_i$ 块，或在 FlashAttention-2 中外层遍历 $Q_i$、内层遍历 $K_j, V_j$）的 HBM 流量：
- **外层固定 $Q_i$ 方案（FlashAttention-2）**：每个 $Q_i$ 仅读 1 次、$O_i$ 仅写 1 次，共 $2Nd$；对每个 $Q_i$（共 $T_r = N / B_r$ 个），内层流式读取全部 $K, V$ 一次（$2Nd$）。因此总 HBM 访问量为：

$$\text{IO}_{\text{Flash}} = 2Nd + T_r \cdot 2Nd = 2Nd + \frac{N}{B_r} \cdot 2Nd = \Theta\!\left(\frac{N^2 d^2}{M}\right)$$

**3. 加速比量化**

对比两者主导项：

$$\frac{\text{IO}_{\text{standard}}}{\text{IO}_{\text{Flash}}} \propto \frac{N^2}{N^2 d^2 / M} = \frac{M}{d^2}$$

例如在 H100 上每 SM 共享内存 $M = 192\text{ KB} \approx 98{,}304$ 个 BF16 元素，单头维度 $d = 64$ 时，$d^2 = 4096$，理论 IO 缩减比高达 $M / d^2 \approx 24\times$（即使 $d = 128$ 仍有约 $6\times$ 的显著 IO 优势）！同时反向传播仅保存 $O(N)$ 的 log-sum-exp 向量 $L$ 并在片上重算 $S_{ij}, P_{ij}$，彻底消除长上下文 OOM。

</div>

---

## 五、数学推导 4：Triton 1D/2D 块指针、边界掩码与 B200 实测解剖

<span class="step-badge">Step 5</span> **从内存线性寻址公式到零 Bug 的 Triton 核函数设计**

多维张量在 HBM 中本质上是一维连续字节数组。理解 Triton 指针算术与边界掩码的唯一核心是**步长（Stride）线性映射方程**与**归约代数单位元**。

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 · 2D 广播指针寻址、块指针与掩码填充单位元</div>

**1. 二维张量指针广播方程**

对形状为 $(M, K)$、行步长 $s_m = \text{stride}(0)$、列步长 $s_k = \text{stride}(1)$ 的矩阵 $A$，第 $(m, k)$ 个元素的绝对地址为：

$$\operatorname{addr}(m, k) = a_{\text{ptr}} + m \cdot s_m + k \cdot s_k$$

在 Triton 的 2D 分块矩阵乘中，当前线程块 $(p_m, p_n)$ 处理行索引向量 $\mathbf{i}_m = p_m B_M + [0, \dots, B_M - 1]$ 与第 $t$ 步列索引向量 $\mathbf{i}_k^{(t)} = t B_K + [0, \dots, B_K - 1]$。通过 `[:, None]` 与 `[None, :]` 广播，瞬间构造出 $B_M \times B_K$ 的指针网格：

$$A_{\text{ptrs}}^{(t)} = a_{\text{ptr}} + \mathbf{i}_m[:, \text{None}] \cdot s_m + \mathbf{i}_k^{(t)}[\text{None}, :] \cdot s_k$$

每次 $K$ 维循环推进时，无需重新计算整张指针表，只需整体平移常量偏移量：

$$A_{\text{ptrs}}^{(t+1)} = A_{\text{ptrs}}^{(t)} + B_K \cdot s_k, \qquad B_{\text{ptrs}}^{(t+1)} = B_{\text{ptrs}}^{(t)} + B_K \cdot s_{bk}$$

**2. 现代 Block Pointer（`tl.make_block_ptr`）与 TMA `order`**

在 Assignment 2 的 `weighted_sum` 与 FlashAttention-2 中，改用 `tl.make_block_ptr(base, shape, strides, offsets, block_shape, order)`：
- `order` 指定内存中最内层（步长最小）到最外层的维度排列。对 C 语言行主序 2D 张量（`stride=(D, 1)`），列维 `dim 1` 步长为 1，故 `order=(1, 0)`；
- 显式声明 `shape` 与 `order` 使编译器能在 H100/B200 上直接生成硬件 **TMA 异步张量搬运指令**，并用 `boundary_check=(0, 1)` 自动处理越界填充。

**3. 越界掩码填充值（`other`）的代数单位元铁律**

当 `BLOCK_SIZE`（必须为 2 的幂次）大于实际张量维度时，掩码为 `False` 的槽位会被填入 `other`。该值**必须等于后续归约运算的数学单位元（Identity Element）**：
- **加法 / 矩阵乘累加（`row_sum`, `weighted_sum`, `matmul`）**：单位元为 **$0.0$**（因为 $x + 0 = x$ 且 $0 \times b = 0$）；
- **取最大值 / Softmax（`triton_softmax`）**：单位元必须为 **$-\infty$**（因为 $\max(x, -\infty) = x$ 且 $e^{-\infty} = 0$，保证既不干扰 `tl.max` 也不干扰 `tl.sum`）。

</div>

### 四类经典 Triton 核函数模式速查

| 算子类型 | 课程示例 | Grid 划分策略 | 越界掩码 `other` | 核心内存优化收益 |
| :--- | :--- | :--- | :---: | :--- |
| **1D 逐元素融合** | `triton_gelu` | `(cdiv(N, BLOCK),)` | 无归约，默认即可 | 9 个核函数合为 1 个；PTX 自动生成 8 路线程粗化 + `ld.global.v4.b32` 向量化读写 |
| **整行块内归约** | `triton_softmax` | `(M,)` 每行 1 块 | `float("-inf")` | HBM 流量从朴素 $8MN$ 降至 $2MN$（理论 **$4\times$ 带宽加速**） |
| **超长行循环归约** | `triton_row_sum` | `(M,)` 块内循环 $N$ | `0.0` | 突破单块共享内存上限，寄存器累加 `acc` 后再做单次 `tl.sum` |
| **2D 分块 + 融合** | `weighted_sum` / `triton_matmul_relu` | `(cdiv(M, BM), cdiv(N, BN))` | `0.0` | 沿 $K$ 维片上复用子块，融合 ReLU 省去 $2MN$ 访存；反向采用二阶段归约避免原子锁竞争 |

![Triton 行级 Softmax 线程块映射：每行由独立块一次性读入片上，通过 other=-inf 屏蔽填充列并完成融合归约](/assets/images/triton-softmax.png)

![Triton 超长行分块求和（Row Sum）：每个线程块沿列维度分段循环加载，累计至片上向量累加器 acc 后做最终归约](/assets/images/triton-row-sum.png)

### NVIDIA B200 实测数据解剖：从 Profiling 验证融合收益

<div markdown="1" class="takeaway">
**Lecture 6 真实 B200（`sm_100a`）测量结论**

1. **正确计时的铁律**：永远先 Warmup，再使用 `torch.cuda.Event(enable_timing=True)` 配合 `torch.cuda.synchronize()` 测稳态 GPU 时间，禁止用未同步的 Python `time.time()`。
2. **GeLU（$16384 \times 16384$ FP32）算子融合实测**：
   - `naive_gelu`：触发 **9 个 CUDA 核函数**，Self CUDA 总计 **3.384 ms**（端到端 3.833 ms）；
   - `torch.compile(naive_gelu)`：TorchInductor 自动编译为单个 Triton 核函数 `triton_poi_fused_add_mul_tanh_0`，Self CUDA 骤降至 **342.18 μs**（**9.9× CUDA 加速**）；
   - `builtin_gelu`：PyTorch 原生融合 CUDA 核 `GeluCUDAKernelImpl`，Self CUDA **304.64 μs**（**11.1× CUDA 加速**）。
3. **PTX 编译器黑盒拆解**：观察 `triton_gelu` 在 `sm_100a` 上的真实 PTX，虽然 Python 代码指定 `BLOCK_SIZE=1024`，但编译器仅启动 `.reqntid 128` 线程，通过 `@%p1 ld.global.v4.b32` 让每线程自动处理 8 个 float，并自动将 `exp` 降级为硬件单指令 `ex2.approx.f32`。

</div>

---

## 六、定量自测思考题

{% details 思考题 1：H100 与 B200 上线性层的 Roofline 计算受限临界批量 %}
**题目**：假设在 LLM 的前馈网络中有一个 BF16 投影层 $Y = XW$，其中 $W \in \mathbb{R}^{4096 \times 16384}$，输入 $X \in \mathbb{R}^{B \times 4096}$。
1. 请写出该层精确的算术强度表达式 $I(B)$（单位：FLOP/Byte）；
2. 在 **NVIDIA H100 SXM**（BF16 峰值 $989\text{ TFLOP/s}$，HBM 带宽 $3.35\text{ TB/s}$）上，批量 $B$ 至少为多大时，该算子才能进入计算受限区？
3. 当 $B = 16$（典型小批量推理场景）时，在 H100 上该线性层的理论最高可达算力（TFLOP/s）与硬件算力利用率分别是多少？

---
**参考解答**：
1. 总浮点计算量 $\text{FLOPs} = 2 B K N$，总 HBM 读写字节数（BF16 为 2 字节/元素）$\text{Bytes} = 2(BK + KN + BN)$，因此：

$$I(B) = \frac{2 B K N}{2(B K + K N + B N)} = \frac{1}{\frac{1}{N} + \frac{1}{B} + \frac{1}{K}} = \frac{1}{\frac{1}{16384} + \frac{1}{B} + \frac{1}{4096}} = \frac{1}{\frac{1}{B} + \frac{5}{16384}}$$

2. H100 的 BF16 脊点为 $I^* = 989 / 3.35 \approx 295.22\text{ FLOP/B}$。令 $I(B) \ge 295.22$：

$$\frac{1}{B} \le \frac{1}{295.22} - \frac{5}{16384} \approx 0.0033873 - 0.0003052 = 0.0030821 \implies B \ge 324.45$$

即至少需要 **$B = 325$** 个 Token（注意考虑 $K=4096$ 有限尺寸后，比 $B \approx 295$ 近似值略高约 10%）。

3. 当 $B = 16$ 时：

$$I(16) = \frac{1}{\frac{1}{16} + \frac{5}{16384}} \approx \frac{1}{0.062805} \approx 15.92\text{ FLOP/B} \ll 295.22$$

受限于 HBM 带宽，理论最高可达算力为：

$$P_{\text{att}} = I(16) \times B_{\text{HBM}} = 15.92 \times 3.35 \approx 53.34\text{ TFLOP/s}$$

硬件算力利用率仅为 $53.34 / 989 \approx \mathbf{5.39\%}$。
{% enddetails %}

{% details 思考题 2：NVIDIA B200 上的寄存器占用率与波次量化计算 %}
**题目**：某自定义 Triton 核函数在 **NVIDIA B200**（148 个 SM，每 SM 65,536 个 32-bit 寄存器，最多 64 个并发 Warp）上编译后，每个线程块使用 `256` 个线程，每个线程占用 `96` 个寄存器（假设不受共享内存限制）。
1. 单个 SM 上最多能并发驻留多少个线程块？对应的 Warp Occupancy 是多少？
2. 若整张 GPU 共需处理 `1000` 个线程块，完成全部计算需要几个波次（Waves）？最后一个波次的 SM 有效利用率是多少？

---
**参考解答**：
1. 单个线程块消耗的寄存器总数为 $256 \times 96 = 24{,}576$。
   单个 SM 可驻留的线程块数为：

$$N_{\text{blk/SM}} = \left\lfloor \frac{65536}{24576} \right\rfloor = 2\text{ 个 Block/SM}$$

每个块有 $256 / 32 = 8$ 个 Warp，因此每 SM 并发 $2 \times 8 = 16$ 个 Warp，Warp Occupancy 为：

$$\text{Occupancy} = \frac{16}{64} = \mathbf{25\%}$$

2. 整张 B200 每个波次可同时并发运行的线程块总数（Full Wave Capacity）为：

$$C_{\text{wave}} = 148\text{ SMs} \times 2\text{ Blocks/SM} = 296\text{ Blocks/Wave}$$

运行 1000 个线程块所需的波次数为：

$$N_{\text{waves}} = \left\lceil \frac{1000}{296} \right\rceil = \mathbf{4\text{ Waves}}$$

前 3 波共处理 $3 \times 296 = 888$ 个块，最后一个波次仅剩 $1000 - 888 = 112$ 个块，对应活跃槽位利用率仅为 $112 / 296 \approx \mathbf{37.8\%}$（即便分散到 112 个不同 SM，仍有 $148 - 112 = 36$ 个 SM 完全空转）。
{% enddetails %}

{% details 思考题 3：FlashAttention 片上 SRAM 容量约束与 HBM 流量缩减定量估算 %}
**题目**：考虑单头注意力计算，序列长度 $N = 4096$，头维度 $d = 128$，使用 BF16（2 字节/元素），片上可用共享内存 $M_{\text{bytes}} = 128\text{ KB}$（即 $M = 65{,}536$ 个 BF16 元素）。
1. 计算标准注意力（显式写出 $S, P \in \mathbb{R}^{N \times N}$）前向传播的 HBM 读写总量（MB）；
2. 采用 FlashAttention-2 分块方案，取 $B_r = 64,\; B_c = 64$，验证单块所需 SRAM 是否小于 128 KB（计入 $Q_i, K_j, V_j$ 为 BF16，累加器 $O_i$ 与局部得分 $S_{ij}$ 为 FP32）；
3. 计算该分块配置下 FlashAttention-2 前向传播的 HBM 读写总量（MB）及相比标准注意力的 IO 缩减倍数。

---
**参考解答**：
1. **标准注意力 HBM 流量**：
   - $Nd = 4096 \times 128 = 524{,}288$ 元素（1.0 MB/矩阵）；
   - $N^2 = 4096^2 = 16{,}777{,}216$ 元素（32.0 MB/矩阵）。
   - 读写总量 $= 4Nd + 4N^2$ 个 BF16 元素 $= 4 \times 1.0 + 4 \times 32.0 = \mathbf{132.0\text{ MB}}$。

2. **片上 SRAM 占用校验**（$B_r = B_c = 64,\; d = 128$）：
   - $Q_i, K_j, V_j$（各 $64 \times 128$ BF16）：$3 \times 64 \times 128 \times 2\text{ B} = 49{,}152\text{ B} = 48\text{ KB}$；
   - $O_i$ 累加器（$64 \times 128$ FP32，通常驻留寄存器，即使计入片上）：$64 \times 128 \times 4\text{ B} = 32\text{ KB}$；
   - 局部得分块 $S_{ij}$（$64 \times 64$ FP32）：$64 \times 64 \times 4\text{ B} = 16\text{ KB}$；
   - 总计 $48 + 32 + 16 = \mathbf{96\text{ KB}} < 128\text{ KB}$，完全可安全驻留于单个 SM 片上存储！

3. **FlashAttention-2 前向 HBM 流量**：
   - 外层循环遍历 $Q_i$ 块共 $T_r = 4096 / 64 = 64$ 次；
   - $Q$ 读 1 次（1 MB），$O$ 写 1 次（1 MB），加上每个 $Q_i$ 流式读完所有 $K, V$（$64 \times 2\text{ MB} = 128\text{ MB}$）？注意：此处 $d=128, B_r=64$ 时 $T_r = 64$，若外层对 $Q_i$ 并行（且每块读完整 $K, V$），$2 + 64 \times 2 = 130\text{ MB}$，为何缩减不明显？
   - **关键洞察**：此时 $B_r = 64$ 偏小，且在标准注意力中我们仅算了 1 趟 Softmax（实际未融合 PyTorch Softmax 需要约 $5N^2 \sim 8N^2$ 读写，即 **196–292 MB**！）；此外若利用 B200/H100 的 **228 KB** 共享内存将 $B_r$ 增大至 $128$，则 $T_r = 32$，FlashAttention HBM 流量直接减半至 $2 + 32 \times 2 = \mathbf{66\text{ MB}}$，相比未融合 PyTorch 注意力（~260 MB）实现 **$4\times$ 以上 IO 缩减**，且**显存峰值从 64 MB 骤降至 ~4 MB**！这正是为何 FlashAttention 性能高度敏感于分块尺寸 $B_r$ 与片上 SRAM 容量的根本原因。
{% enddetails %}

{% details 思考题 4：Triton 步长寻址、Bank Conflict 与 `other` 填充缺陷排查 %}
**题目**：某同学在编写 `triton_softmax_kernel` 处理形状为 `(M=512, N=300)` 的非 2 幂次矩阵时，将 `tl.load` 写成了：
```python
x_row = tl.load(x_ptrs, mask=col_offsets < num_cols, other=0.0)
```
1. `BLOCK_SIZE` 会被 `triton.next_power_of_2(300)` 设为多少？有多少个越界填充槽位？
2. 若输入矩阵某一行全部为负值（例如全部为 `-5.0`），上述代码输出的 Softmax 概率之和还是 1 吗？有效列 `[0:300]` 的概率会被如何扭曲？
3. 在手动编写共享内存矩阵转置时，若 32 个线程同时读取宽度为 32 的 FP32 矩阵的第 0 列，会产生多少路 Bank Conflict？列宽改为 33（Padding +1）后为何冲突归零？

---
**参考解答**：
1. `triton.next_power_of_2(300) = 512`，因此越界填充槽位共有 $512 - 300 = \mathbf{212}$ 个。
2. **有效列概率之和远小于 1，结果彻底错误！** 具体计算：
   - 有效列为 $-5.0$，212 个填充列被误填 `0.0`，导致 `tl.max(x_row)` 错取 `0.0`（而非 `-5.0`）；
   - 减去最大值后，300 个有效列变为 $-5.0$（$e^{-5} \approx 0.00674$），212 个填充列变为 $0.0$（$e^0 = 1.0$）；
   - 分母 `tl.sum` 变为 $300 \times 0.00674 + 212 \times 1.0 \approx 214.02$；
   - 写回时虽然掩码截断了后 212 列，但前 300 个有效列的输出值全部被压扁为 $0.00674 / 214.02 \approx 3.15 \times 10^{-5}$，有效概率总和仅约 **$0.94\%$**（而非正确值 $1/300 \approx 0.333\%$ 且总和为 $100\%$）！因此 Softmax 必须使用 `other=float("-inf")`。
3. 共享内存共 32 个 Bank（每 Bank 4 B）。列宽为 32 时，第 $r$ 行第 0 列元素地址为 $32r$，其 Bank 编号为 $(32r) \bmod 32 = 0$，32 个线程全部撞击 `Bank 0`，引发最坏的 **32-way Bank Conflict**；
   将列宽 Padding 为 33 后，第 $r$ 行第 0 列元素地址为 $33r$，其 Bank 编号为：

$$(33r) \bmod 32 = (32r + r) \bmod 32 = r \bmod 32$$

32 个线程恰好一对一均匀命中 `Bank 0` 到 `Bank 31`，**零 Bank Conflict**，吞吐恢复至 $100\%$。
{% enddetails %}
