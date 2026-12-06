Lecture 5 在 Stanford CS336 全课程体系中扮演着"从模型数学到硅片物理"的承重枢纽角色。在 L02 中我们用 `6ND` 估算了理想算力，在 L03–L04 中设计了 SwiGLU、GQA、MLA 与 MoE 等现代结构；但到了真实硬件上，**为什么很多看似 FLOPs 很低的算子跑得极慢，而参数变大（如把词表从 `50257` 补齐到 `50304`）有时反而更快？** 本精学指南将从微架构、屋顶线脊点、片上访存数学与 FlashAttention 复杂度证明四个维度，建立起硬核的 GPU/TPU 系统工程直觉。

---

## 一、全局定位：内存墙与非矩阵乘的阿姆达尔瓶颈

![计算算力与显存/互联带宽的二十年剪刀差](/assets/slides/lec05/slide-18.jpg)

从 1996 年到 2023 年的二十余年间，AI 硬件的峰值算力（HW FLOPS）飙升了 **$60{,}000\times$**（每两年 $3.0\times$），而片外 HBM/DRAM 带宽仅增长 **$100\times$**（每两年 $1.6\times$），芯片间互联带宽仅增长 **$30\times$**（每两年 $1.4\times$）。与此同时，在单芯片内部，随着 Tensor Core（GPU）与 MXU（TPU）等专用矩阵乘电路的引入，**矩阵乘（Matmul）与非矩阵乘（Non-matmul，如 Softmax 中的 `exp`、LayerNorm、激活函数）之间拉开了超过 $10\times$ 的算力鸿沟**。

这意味着现代大模型系统优化的本质不是"减少加减乘除次数"，而是同时打赢两场战役：
1. **对抗内存墙（Memory Wall）**：通过分块（Tiling）、算子融合（Fusion）、低精度（Quantization）与重计算（Recomputation），把数据死死锁在片上 SRAM/寄存器中复用，绝不轻易往返 HBM；
2. **保护矩阵乘占比（Tensor Core Saturation）**：避免因 Warp 发散、Tile 未对齐、Wave 量化或非矩阵乘算子阻塞，让昂贵的矩阵乘单元空转。

<div class="callout" markdown="1">
<strong>系统工程师第一定律：FLOPs 几乎免费，字节搬运极其昂贵。</strong><br/>
在 H100 SXM5 上，访问片上 Shared Memory 的延迟仅约 $19\text{–}23$ 个周期，而访问片外 HBM 全局显存需要约 $290$ 个周期（且带宽低一个数量级）。在 FlashAttention 等场景中，**多算 10% 的 FLOPs 来换取减少 90% 的 HBM 读写，往往能带来 $5\times$ 以上的真实端到端加速**。
</div>

---

## 二、SIMT GPU vs 脉动阵列 TPU：微架构全景对比

尽管 GPU 和 TPU 在顶层都遵循**"轻量级控制逻辑 + 巨型矩阵乘单元 + 分层高速存储"**的同一设计范式，但两者在**如何隐藏访存延迟**与**如何调度计算资源**上走出了两条截然不同的技术路线。

### 1. 并置架构图：NVIDIA GPU SM vs Google TPU TensorCore

```text
+------------------------------------------+     +------------------------------------------+
|     NVIDIA GPU (e.g., H100 / B200)       |     |      Google TPU (e.g., v5p / v6e)        |
|   海量独立 SM · SIMT 硬件 Warp 实时切换    |     |  极少巨型核心 · XLA 静态编译器确定性流水线   |
+------------------------------------------+     +------------------------------------------+
|  全芯片: 132 SM (H100) / 148+ SM (B200)   |     |  全芯片: 2 TensorCores (v5p)              |
|  +------------------------------------+  |     |  +------------------------------------+  |
|  | 单个 SM (4 个对称子分区):            |  |     |  | 单个 TPU TensorCore:               |  |
|  | [Warp Scheduler x4] (零开销硬件切换) |  |     |  | [Scalar Unit] + [SMEM]             |  |
|  |   每 SM 驻留高达 64 Warps (2048 线程) |  |     |  |   (XLA 静态指令流分派，无硬件Warp切换) |  |
|  |   每个 Warp = 32 线程 SIMT 锁步执行   |  |     |  |                                    |  |
|  | [Register File: 256 KB/SM]         |  |     |  | [VPU (Vector Unit)]                |  |
|  | [CUDA Cores (FP32/INT32) + SFU]    |  |     |  |   SIMD 向量 ALU + VRegs (256 KB)    |  |
|  | [Tensor Core x4] (HMMA/WGMMA)      |  |     |  |   执行激活/Softmax 并给 MXU 喂数     |  |
|  |                                    |  |     |  |                                    |  |
|  | * B200 新增 [TMEM: 256 KB/SM]       |  |     |  | [MXU x4 per TC] (128x128 / 256x256)|  |
|  |   专用张量累加内存 + tcgen05 异步指令 |  |     |  |   巨型脉动阵列 (Systolic Array)      |  |
|  | [L1 Cache / SMEM: 256 KB (H100)]   |  |     |  | [VMEM Scratchpad: 128 MB (v5p)]    |  |
|  +------------------------------------+  |     |  +------------------------------------+  |
|                   |                      |     |                   |                      |
|         [L2 Cache: 50-60+ MB 硬件一致]    |     |         (无硬件 L1/L2 缓存，全显式 DMA)  |
|                   |                      |     |                   |                      |
|         [HBM3 / HBM3e] (3.35 - 8.0 TB/s) |     |         [HBM] (高带宽片外主存)           |
|  互联: NVLink 4/5 (0.9-1.8 TB/s)+NVSwitch|     |  互联: 2D/3D Torus ICI (片间直连无交换机) |
+------------------------------------------+     +------------------------------------------+
```

### 2. 核心微架构机制深度对照

![H100 与 TPU v5p 微架构对照表](/assets/slides/lec05/slide-14.jpg)

| 架构维度 | NVIDIA GPU（Ampere / Hopper / Blackwell） | Google TPU（v4 / v5p / v6e Trillium） |
| --- | --- | --- |
| **核心调度哲学** | **SIMT + 硬件动态调度**：单个 SM 可同时驻留多达 $64\text{ warps}$（$2048$ 线程）。当 Warp A 发起 HBM 读取陷入 290 周期等待时，Warp 调度器在**单周期内零开销切换**至已就绪的 Warp B，靠并发度掩盖延迟。 | **VLIW + 静态编译器调度（XLA）**：**没有 Warp 与硬件线程切换**。所有 DMA 预取（HBM $\leftrightarrow$ VMEM）、VPU 运算与 MXU 矩阵乘的周期对齐均由 XLA 编译器在编译期静态排程完成，运行期极度确定。 |
| **矩阵乘物理形态** | 高度分散化：H100 有 $132 \times 4 = 528$ 个小型 Tensor Core（每拍执行如 `wgmma` $64\times N\times 16$）；B200 升级第 5 代 Tensor Core（`tcgen05`）。 | 高度集中化：TPU v5p 全芯片仅 2 个 TensorCore，共 8 个巨型 **MXU 脉动阵列**（v4/v5e/v5p 为 $128\times 128$，v6e Trillium 扩大至 $256\times 256$），权重固定在脉动网格中流动计算，控制面积开销极低。 |
| **片上存储管理** | **硬件缓存 + 软件可控混用**：Register File（$256\text{ KB/SM}$）+ 可配置 L1/SMEM（H100 达 $256\text{ KB/SM}$）+ 统一 **L2 Cache**（Hopper $50\text{ MB}$）。<br/>**Blackwell B200 新增 `TMEM`（Tensor Memory, $256\text{ KB/SM}$）**：将累加器矩阵从通用寄存器中解放出来，直接由 `tcgen05` 异步读写，彻底缓解寄存器压力（Register Pressure）。 | **纯软件显式暂存器（Scratchpad）**：完全取消硬件透明缓存（无 L1/L2 缓存一致性电路），提供高达 **$128\text{ MB}$ 的 VMEM**（v5p）直接由编译器显式 DMA 搬运管理。省下的晶体管全部投入 MXU 与 VMEM 容量。 |
| **片间互联拓扑** | **NVLink + NVSwitch（胖树/全互联）**：H100 NVLink 4 为 $900\text{ GB/s}$；Blackwell **B200 NVLink 5 翻倍至 $1.8\text{ TB/s}$ 双向带宽**，支持 72 卡 NVL72 全域高带宽域。 | **2D / 3D Torus ICI（片间直连）**：芯片自带高速 ICI 链路直接连成 2D（v5e）或 3D 环面（v4/v5p，数千片组成 Pod），无需昂贵外置交换机，天然契合 Ring/Torus AllReduce 与流水线并行。 |
| **适用负载偏向** | 极强的通用性：动态路由（如不均衡 MoE）、稀疏/变长序列、复杂自定义 CUDA/Triton 控制流表现优异。 | 极致的规整密集计算性价比：在大 Batch 规整 GEMM 下 MFU 极高且确定性极强，但对碎片化非矩阵算子或高度不规则控制流较敏感。 |

---

## 三、代际 Roofline 脊点（Ridge Point）精确核算与突破策略

![Roofline 屋顶线模型](/assets/slides/lec05/slide-21.jpg)

屋顶线模型指出，算子能达到的理论最大性能为：

$$\text{Perf}_{\max} = \min\Big(\text{Peak Compute},\; \text{AI} \times \text{Peak HBM BW}\Big)$$

当计算吞吐恰好等于带宽吞吐时，对应的临界算术强度称为**脊点（Ridge Point, $I_{\text{ridge}}$）**：

$$I_{\text{ridge}} = \frac{\text{Peak Compute (FLOP/s)}}{\text{Peak HBM Bandwidth (Byte/s)}} \quad [\text{FLOP/B}]$$

### 1. 主流芯片各精度脊点精确推导

- **NVIDIA A100 SXM4 (80GB)**：
  - BF16 Dense 算力：$312\text{ TFLOP/s}$，HBM2e 带宽：$2.039\text{ TB/s}$
  - $I_{\text{ridge}}(\text{BF16}) = \frac{312}{2.039} \approx \mathbf{153\text{ FLOP/B}}$
- **NVIDIA H100 SXM5 (80GB)**（CS336 `facts.py` 标准基准）：
  - BF16 Dense 算力：$1979 / 2 = 989.5 \approx 989\text{ TFLOP/s}$，HBM3 带宽：$3.35\text{ TB/s}$
  - $I_{\text{ridge}}(\text{BF16}) = \frac{989}{3.35} \approx \mathbf{295.2\text{ FLOP/B}}$（即 **$\sim 295\text{ FLOP/B}$**）
  - FP8 Dense 算力：$1979\text{ TFLOP/s}$ $\implies I_{\text{ridge}}(\text{FP8}) = \frac{1979}{3.35} \approx \mathbf{590.7\text{ FLOP/B}}$
- **NVIDIA B200 (Blackwell)**：
  - BF16 Dense 算力：$2250\text{ TFLOP/s}$（$2.25\text{ PFLOP/s}$；2:4 稀疏为 $4.5\text{ PFLOP/s}$），HBM3e 带宽：$8.0\text{ TB/s}$
  - $I_{\text{ridge}}(\text{BF16}) = \frac{2250}{8.0} = \mathbf{281.25\text{ FLOP/B}}$（即 **$\sim 281\text{ FLOP/B}$**）
  - FP8 Dense 算力：$4500\text{ TFLOP/s}$ $\implies I_{\text{ridge}}(\text{FP8}) = \frac{4500}{8.0} = \mathbf{562.5\text{ FLOP/B}}$
  - MXFP4 Dense 算力：$9000\text{ TFLOP/s}$ $\implies I_{\text{ridge}}(\text{FP4}) = \frac{9000}{8.0} = \mathbf{1125\text{ FLOP/B}}$

> **代际洞见**：B200 虽然通过 HBM3e（$8\text{ TB/s}$）将 BF16 脊点略微拉回到 `281 FLOP/B`（相比 H100 的 `295 FLOP/B` 略宽裕），但一旦开启 **FP8** 或 **MXFP4**，脊点立刻飙升至 `563` 与 `1125 FLOP/B`！如果你的算子不能通过大 Batch、Tiling 或 Fusion 跨过这几百 FLOP/B 的门槛，B200 惊人的算力就会彻底沦为 Memory-Bound 摆设。

### 2. 分块（Tiling）与融合如何把算子推过脊点？

对于矩阵乘法 $C = A B$（$A\in\mathbb{R}^{M\times K}, B\in\mathbb{R}^{K\times N}$，每元素 $b$ 字节，BF16 下 $b=2$）：
- **全局宏观算术强度**：$\text{AI}_{\text{global}} = \frac{2MNK}{b(MK + KN + MN)}$。当 $M=N=K$ 且足够大时，趋近 $\frac{N}{3b}$；但当自回归 Decode 阶段 Batch 极小（$M=1$，即矩阵-向量乘 GEMV）时，$\text{AI} \approx \frac{2KN}{b(KN)} = \frac{2}{b} = \mathbf{1\text{ FLOP/B}}$（BF16）——远低于 `295 FLOP/B`，必然严重受限于 HBM 带宽！
- **单 CTA 分块（$T \times T$ Tiling）的片上复用放大**：如果每个 SM 每次从全局显存（或 L2）加载一个 $B_M \times B_K$ 的 $A$ 块与 $B_K \times B_N$ 的 $B$ 块到 Shared Memory 算完并直接沿 $K$ 累加，片外搬运每轮仅需 $b(B_M + B_N)B_K$ 字节，产出 $2 B_M B_N B_K$ FLOPs，因此**单个分块的算术强度**为：

$$\text{AI}_{\text{tile}} = \frac{2 B_M B_N}{b (B_M + B_N)}$$

  取方阵分块 $B_M = B_N = T$ 时，$\text{AI}_{\text{tile}} = \frac{T}{b}$；与非分块版本相比，全局访存直接缩减 **$T$ 倍**（Slide 42）。例如若 $T=256$、$b=2$（BF16），$\text{AI}_{\text{tile}} = 128\text{ FLOP/B}$；再叠加 **L2 Cache 驻留复用（Threadblock Swizzling / TMA Multicast）** 将外部 Tile 跨 SM 共享 $2\text{–}4\times$，即可将实际 HBM 算术强度稳稳推过 `295 FLOP/B`（H100）与 `281 FLOP/B`（B200）的脊点，让 Tensor Core 跑满！
- **算子融合 + 在线 Softmax**：对于 Attention 等中间夹杂逐元素和归约的复合算子，如果不在 SRAM 内融合，中间 $N\times N$ 得分矩阵一旦落盘 HBM，其 `Mask`、`Softmax`、`Dropout` 环节的算术强度仅为 $\sim 0.1\text{–}2\text{ FLOP/B}$，瞬间把整个算子拽回 Roofline 左侧斜坡底部。通过融合与在线 Softmax 消去中间 HBM 读写，才让计算紧贴矩阵乘上限。

---

## 四、GPU 底层访存微细节：合并访存、Bank 冲突、量化与波次

### 1. 全局合并访存（Coalesced Global Access）

![DRAM 突发模式与 Warp 合并访存](/assets/slides/lec05/slide-38.jpg)

GPU 的全局显存（HBM/GDDR）与 L2 缓存之间以 **缓存行（$128\text{ B}$）和扇区（Sector, $32\text{ B}$）** 为粒度进行突发传输。当一个 Warp 的 32 个线程同时执行一条加载指令时：
- 若 32 个线程读取连续的 `float32`（$4\text{ B}$）地址，总共 $32 \times 4\text{ B} = 128\text{ B}$，恰好对齐 **1 个 $128\text{ B}$ 缓存行（4 个 $32\text{ B}$ 扇区）**，带宽利用率 **$100\%$**；
- 若线程跨行步进（Stride $= N \ge 32$），每个线程落入不同的 $128\text{ B}$ 缓存行，硬件必须触发 **32 次独立的缓存行事务**，搬运 $32 \times 128\text{ B} = 4096\text{ B}$ 却只用其中 $128\text{ B}$，**有效带宽暴跌至 $1/32$（$3.125\%$）**！

### 2. Shared Memory 存储体冲突（Bank Conflicts）推导

Shared Memory 并不是一块单口大内存，而是为了匹配 Warp 内 32 线程并发读写而切分为 **32 个独立物理存储体（Banks）**，采用连续 $4\text{ bytes}$（32-bit 字）轮询交错映射：

$$\text{Bank ID} = \left\lfloor \frac{\text{Byte Address}}{4} \right\rfloor \bmod 32$$

- **无冲突（Conflict-Free）**：同一周期内，若 32 个线程访问 32 个不同的 Bank（或所有线程读同一个地址触发广播 Broadcast），只需 **1 个内存事务**即可同时返回；
- **$k$-路冲突（$k$-way Bank Conflict）**：若有 $k$ 个线程落在同一个 Bank 的**不同地址**上，Shared Memory 控制器必须将它们**串行化为 $k$ 个连续周期依次服务**。

**经典矩阵转置 / 列读取陷阱**：假设我们在 Shared Memory 中声明 `float tile[32][32];`：
- 当一个 Warp 按行读取 `tile[row][threadIdx.x]` 时，连续元素字节偏移相差 $4\text{ B}$，对应 Bank `0, 1, ..., 31`，**0 冲突**；
- 当一个 Warp **按列读取** `tile[threadIdx.x][col]` 时，相邻两行同一列相隔 $32$ 个 `float`（$128\text{ B}$），即 $\Delta \text{Bank} = 32 \equiv 0 \pmod{32}$——**32 个线程全部撞进同一个 Bank！** 这会产生最恶劣的 **32-way Bank Conflict**，片上带宽瞬间跌至 $1/32$；
- **工程解法**：
  1. **Padding 填充法**：将数组声明为 `float tile[32][33];`。每行多补 1 个 `float`（4 字节），行跨度变成 $33$，此时 $\Delta \text{Bank} = 33 \equiv 1 \pmod{32}$，按列读取的 32 个线程正好散落到 `0, 1, ..., 31` 全部 32 个 Bank，彻底实现 0 冲突！
  2. **XOR 异或交织（Swizzle）**：现代 Triton 与 CUTLASS 在处理 WGMMA/TMA 128B 布局时，在不浪费额外 SRAM 容量的前提下，通过 `col_swizzled = col ^ (row & mask)` 对地址高位进行异或重映射，同样能在任意读写方向上消除 Bank 冲突。

### 3. 量化（MXFP8 / MXFP4）、结构化稀疏与分块/波次效应

![Blackwell MXFP8 微缩块浮点与转置重量化难题](/assets/slides/lec05/slide-27.jpg)

- **微缩块浮点（MXFP8 / MXFP4）的硬件代价**：Blackwell 支持每 32 个元素配 1 个 `E8M0` 缩放因子（MXFP8），或每 16 个元素配 1 个 `E4M3` 缩放因子（MXFP4）。但这引入了一个棘手的访存问题：**内积方向的缩放耦合**。前向时 $X$ 按行（Row-wise）量化，但反向算权重梯度 `WGRAD` 时需要 $X^\top$ 沿列方向做内积。由于行分组的缩放因子无法直接用于列方向点积，必须专门执行一次 **`transpose & quantize`** 核函数（见 Slide 28），因此在工程上需要将该重量化融合进前序算子的 Epilogue 中以隐藏开销；
- **2:4 结构化稀疏（2:4 Structured Sparsity）**：每连续 4 个权重强制至少 2 个为 0，配合 2-bit 索引掩码使 Tensor Core 算力翻倍（$2\times$）。但在 Roofline 视角下，它同时把脊点也翻了一倍（例如 H100 BF16 脊点从 $295$ 抬升至 $590\text{ FLOP/B}$）。因此 2:4 稀疏只对 **重度 Compute-Bound 的大 Batch 矩阵乘** 有效，对 Memory-Bound 的自回归 Decode 几乎没有加速效果；
- **Tile Quantization 与 Wave Quantization**：如 Slide 45–48 所示，当矩阵无法被分块大小（如 $256\times 128$）和对齐粒度（如 64 字节/32 元素）整除时，会跌入低利用率的非对齐路径（`50257` 补齐至 `50304` 提速 $\sim 25\%$）；而当 Tile 总数从 $98$（$\le 108\text{ SM}$）越界至 $120$（$> 108\text{ SM}$）时，A100 被迫开启第 2 个 Wave 并空转 96 个 SM，吞吐骤降近半。

<div class="callout" markdown="1">
<strong>工程实战黄金检查表（Shape &amp; Layout Checklist）：</strong><br/>
1. <strong>维度对齐（Tile &amp; Tensor Core Alignment）</strong>：在定义词表大小（`vocab_size`）、隐藏维度或线性层投影时，优先补齐至 <strong>64 或 128 的倍数</strong>（如 `50257 -> 50304`），确保走入向量化与最高占有率的 Tensor Core 路径。<br/>
2. <strong>波次对齐（Wave Alignment）</strong>：检查 `(M / B_M) * (N / B_N)` 是否略微超出 SM 数量（如 A100 的 `108`、H100 的 `132`）的整数倍；若刚好溢出几个 Tile，调整 Tile 形状或启用 Split-K / Persistent Kernel 填满尾部波次。<br/>
3. <strong>片上 Bank 无冲突</strong>：转置或列读 Shared Memory 时，使用 `+8` 填充（保持 16B 对齐）或 XOR Swizzle，杜绝 32-way Bank 串行化。
</div>

---

## 五、FlashAttention 存储层次与 HBM I/O 复杂度严格证明

![FlashAttention 在线 Softmax 与前向分块重缩放](/assets/slides/lec05/slide-54.jpg)

为什么标准 Attention 在长序列下慢如蜗牛，而 FlashAttention 能在不损失任何数值精度的前提下将 HBM 访问从 $\Theta(N^2)$ 降到亚二次方？下面给出完整的推导证明。

### 1. 标准 Attention 的 HBM 访存复杂度

设单个注意力头输入 $Q, K, V \in \mathbb{R}^{N \times d}$，硬件片上 SRAM 容量为 $M$（以元素个数计，实际如 $20\text{ MB}$ 或每 SM $164\text{–}228\text{ KB}$），且满足典型设定 $d \ll M \ll N d$。

标准 PyTorch 实现按三步各自启动独立 Kernel 落盘 HBM：
1. 从 HBM 读入 $Q, K$（$2Nd$），计算 $S = QK^\top$ 并**写出 $S \in \mathbb{R}^{N \times N}$ 回 HBM**（$N^2$ 次写）；
2. 从 HBM 读回 $S$（$N^2$ 次读），计算 $P = \text{softmax}(S)$ 并**写出 $P \in \mathbb{R}^{N \times N}$ 回 HBM**（$N^2$ 次写）；
3. 从 HBM 读回 $P, V$（$N^2 + Nd$），计算 $O = PV$ 并写出 $O$（$Nd$）。

合计 HBM 读写元素总量：

$$\text{HBM IO}_{\text{standard}} = 4N^2 + 4Nd = \Theta(N^2)$$

同时需要在 HBM 中额外分配 $\Theta(N^2)$ 的显存空间存储中间激活 $S, P$（当 $N = 32{,}768$、多头 $H=32$、BF16 下，单层 $S,P$ 就需要数十 GB 显存！）。

### 2. FlashAttention 分块算法的 HBM I/O 复杂度证明

**目标**：绝不将 $N\times N$ 的 $S$ 或 $P$ 写入 HBM，所有中间得分与归约全在片上 SRAM 内流式完成。

**分块尺寸设定**（确保 SRAM 足以同时容纳所需的 $Q_i, K_j, V_j, O_i$ 块及临时 $S_{ij}$）：
- 设 $K, V$ 沿序列维切分为大小为 $B_c$ 的列块：$B_c = \left\lceil \frac{M}{4d} \right\rceil$（存储 $K_j, V_j \in \mathbb{R}^{B_c \times d}$ 共占 $2 B_c d \approx M/2$）；
- 设 $Q, O$ 沿序列维切分为大小为 $B_r$ 的行块：$B_r = \min\left(\left\lceil \frac{M}{4d} \right\rceil,\; d\right)$（存储 $Q_i, O_i \in \mathbb{R}^{B_r \times d}$ 共占 $\le M/2$，同时临时矩阵 $S_{ij} \in \mathbb{R}^{B_r \times B_c}$ 占 $B_r B_c \le d \cdot \frac{M}{4d} = \frac{M}{4}$）。
- 显然，全部活跃块之和不超过 SRAM 容量 $M$！

**循环结构与精确 HBM 访问次数统计（以 FlashAttention-1 为例）**：
- 外层循环遍历 $K_j, V_j$ 共 $T_c = \left\lceil \frac{N}{B_c} \right\rceil$ 个块：每个 $K_j, V_j$ 在整个外层循环中仅从 HBM 读入 **1 次**，共读写 $2Nd$；
- 内层循环遍历 $Q_i, O_i$ 共 $T_r = \left\lceil \frac{N}{B_r} \right\rceil$ 个块：每次需要将当前 $Q_i, O_i$ 及统计量 $(m_i, l_i)$ 读入 SRAM 并写回更新后的 $O_i, m_i, l_i$，每次消耗 $\Theta(B_r d)$ 次 HBM 访问。
- 因此，内层循环遍历完整张 $Q, O$ 一遍消耗 $\Theta(Nd)$；外层循环共执行 $T_c = \left\lceil \frac{N}{B_c} \right\rceil$ 轮，故总 HBM 访问量为：

$$\text{HBM IO}_{\text{FA}} = \Theta\left(T_c \cdot Nd\right) = \Theta\left(\frac{N}{B_c} \cdot Nd\right) = \Theta\left(\frac{N^2 d}{M / (4d)}\right) = \Theta\left(\frac{N^2 d^2}{M}\right)$$

**量级验证**：以 A100 为例，若每 SM 可用 SRAM/Shared Memory（或按 Slide 50 全芯片有效片上缓冲）折算 $M \approx 10^5$ 元素，Head Dim $d = 64$，则 $\frac{d^2}{M} \approx \frac{4096}{100000} \approx 0.04$——相比标准 Attention 的 $\Theta(N^2)$，HBM 读写量直接缩小了一个数量级以上（与 Slide 50 表格中 GPT-2 HBM R/W 从 $40.3\text{ GB}$ 降至 $4.4\text{ GB}$ 完全吻合！）。

### 3. 在线 Softmax 与输出重缩放（Online Softmax Rescaling）的代数等价性

令块 $j=1$ 与块 $j=2$ 分别给出未偏移局部得分 $S^{(1)}, S^{(2)}$，记块局部最大值为 $m^{(1)}, m^{(2)}$，更新后的运行最大值为 $m_{\text{new}} = \max(m^{(1)}, m^{(2)})$。定义：

$$\tilde{P}^{(1)} = \exp\big(S^{(1)} - m^{(1)}\big), \quad l^{(1)} = \sum \tilde{P}^{(1)}, \quad O^{(1)} = \text{diag}(l^{(1)})^{-1} \tilde{P}^{(1)} V^{(1)}$$

当读入第 2 块并算出 $\tilde{P}^{(2)} = \exp(S^{(2)} - m^{(2)})$ 与局部和 $l_{\text{blk}}^{(2)} = \sum \tilde{P}^{(2)}$ 后，正确的全局分母与输出分别满足：

$$l_{\text{new}} = e^{m^{(1)} - m_{\text{new}}} l^{(1)} + e^{m^{(2)} - m_{\text{new}}} l_{\text{blk}}^{(2)}$$

$$O_{\text{new}} = \text{diag}(l_{\text{new}})^{-1} \Big( e^{m^{(1)} - m_{\text{new}}} \text{diag}(l^{(1)}) O^{(1)} + e^{m^{(2)} - m_{\text{new}}} \tilde{P}^{(2)} V^{(2)} \Big)$$

Notice that 在实际实现（如 **FlashAttention-2**）中，循环过程中并不急于在每一步都除以 $l$，而是始终累积未归一化的分子 $\tilde{O}_{\text{new}} = e^{m^{(1)}-m_{\text{new}}} \tilde{O}^{(1)} + e^{m^{(2)}-m_{\text{new}}} \tilde{P}^{(2)} V^{(2)}$，**直到内层循环全部结束、即将写回 HBM 前才做一次最终除以 $l_{\text{final}}$**，从而省去内层循环中的除法与乘法开销！

### 4. 从 FlashAttention-1 到 FlashAttention-4 的硬件演进脉络

| 代际 | 目标硬件 | 核心硬件/算法突破 |
| --- | --- | --- |
| **FlashAttention-1** (2022) | Ampere (A100) | 首创 SRAM 分块 + Online Softmax + 反向重计算，将 HBM I/O 降至 $\Theta(N^2 d^2 / M)$。外层循环 $K,V$、内层循环 $Q$。 |
| **FlashAttention-2** (2023) | Ampere (A100) | **调换循环顺序（外层 $Q$、内层 $K,V$）**，使输出 $O_i$ 驻留寄存器直到算完才写回 HBM 一次（消除 $T_c$ 倍输出读写）；减少非矩阵乘 rescaling FLOPs，并按序列维切分并行提升低头数 SM 占用率。 |
| **FlashAttention-3** (2024) | Hopper (H100) | 利用 **WGMMA** 异步矩阵指令与 **TMA（Tensor Memory Accelerator）** 实现生产-消费 Warp 特化（Producer Warps 异步 TMA 取数，Consumer Warps 专注 WGMMA 与 Softmax 重叠流水）；引入块量化与非相干处理支持 **FP8**。 |
| **FlashAttention-4** (2025/2026) | Blackwell (B200) | 针对 B200 矩阵乘算力翻倍而 SFU（`exp2` 超越函数）吞吐未同比翻倍的新瓶颈：全面采用 **`tcgen05` + `TMEM`** 将 $P, O$ 累加器卸出寄存器，并利用 FMA 单元**软件多项式模拟部分 `exp2` 计算**，实现 Tensor Core 与超越函数流水线的完美负载均衡。 |

---

## 六、深度推导与硬件工程自测题

{% details 自测题 1：Roofline 脊点与矩阵分块尺寸下限核算 %}
**问题**：已知 NVIDIA B200 的 BF16 稠密峰值算力为 $2250\text{ TFLOP/s}$，HBM3e 带宽为 $8.0\text{ TB/s}$；若进一步开启 FP8 精度，峰值算力翻倍至 $4500\text{ TFLOP/s}$。
1. 请分别计算 B200 在 BF16 与 FP8 下的 Roofline 脊点 $I_{\text{ridge}}$（单位：`FLOP/B`）。
2. 假设在一个融合矩阵乘核函数中，每个线程块每次将 $T \times T$ 的正方形输入 Tile 载入片上共享内存（忽略写回输出和 L2 复用）。请问在 BF16 与 FP8 下，要使单分块自身算术强度达到 Roofline 脊点，理论所需的最小分块边长 $T$ 各是多少？为什么现实中单个 SM 无法直接把 $T$ 取到那么大？工程上是如何解决的？

**解答**：
1. **脊点计算**：
   - BF16：$I_{\text{ridge}}(\text{BF16}) = \frac{2250 \times 10^{12}}{8.0 \times 10^{12}} = \mathbf{281.25\text{ FLOP/B}}$
   - FP8：$I_{\text{ridge}}(\text{FP8}) = \frac{4500 \times 10^{12}}{8.0 \times 10^{12}} = \mathbf{562.5\text{ FLOP/B}}$
2. **最小分块边长 $T$**：
   - 对于 $B_M = B_N = T$ 的分块，算术强度为 $\text{AI}_{\text{tile}} = \frac{T}{b}$，其中 $b$ 为每元素字节数：
   - **BF16（$b=2$）**：$\frac{T}{2} \ge 281.25 \implies T \ge \mathbf{562.5}$（取整对齐至少 $T = 576$ 或 $640$）；
   - **FP8（$b=1$）**：$\frac{T}{1} \ge 562.5 \implies T \ge \mathbf{562.5}$（注意：虽然算力翻倍使脊点翻倍，但元素字节数减半，两者恰好抵消，所需元素级边长 $T$ 仍约为 $563$！）。
   - **物理受限与工程解法**：若 $T = 576$，单个 $576 \times 576$ 的 FP32 累加输出分块就需要 $576^2 \times 4\text{ B} \approx 1.33\text{ MB}$，远超单个 SM 的寄存器文件（$256\text{ KB}$）和 Shared Memory 容量！工程上通过三招共同突破该限制：
     (a) 将 $T$ 设为 SM 可容纳上限（如 $128 \times 256$），**依靠 L2 Cache 复用**（不同 SM 共享同一行/列输入，通过 Threadblock Swizzling / CTA Cluster Multicast 使真实 HBM 读取次数再降 $4\text{–}8\times$）；
     (b) 在 B200 上利用 **2-SM CTA Pair（双 SM 协同 `tcgen05`）** 与 **TMEM** 把累加器卸载到 $256\text{ KB}$ 专用张量内存；
     (c) 确保内积总维 $K$ 与全局矩阵规模 $M, N$ 足够大，使全局 $\text{AI}$ 远高于脊点。
{% enddetails %}

{% details 自测题 2：Shared Memory 32-Bank 冲突与 A100 波次量化计算 %}
**问题**：
1. 某 CUDA 核函数在 Shared Memory 中声明了半精度数组 `__shared__ half smem[32][64];`（`half` 占 $2\text{ bytes}$）。当一个 Warp（32 个线程，编号 `tid = 0..31`）同时读取 `smem[tid][0]` 时，会发生几路 Bank 冲突（Bank Conflict）？如果把数组声明改为 `smem[32][65]` 呢？如果改成 `smem[32][66]` 呢？
2. 某矩阵乘核函数在拥有 $108$ 个 SM 的 A100 上采用 $128 \times 256$ 的输出 Tile（假设每个 SM 同时仅驻留 1 个该尺寸的 CTA Block）。当计算方阵乘法 $N \times N$ 时，请写出在 $N = 1536$ 和 $N = 1537$ 时各自的 Tile 总数、执行波次（Waves）以及最后一波次的 SM 利用率。

**解答**：
1. **Bank 冲突计算**：Shared Memory 共有 32 个 Bank，每个 Bank 宽 **$4\text{ bytes}$**（注意：`half` 占 $2\text{ B}$，即每 2 个相邻 `half` 共享同一个 Bank！）。
   - **`smem[32][64]`**：每行 $64$ 个 `half` $= 128\text{ B} = 32$ 个 4B-word。相邻两行第 0 列元素字节地址差为 $128\text{ B}$，跨越 $128 / 4 = 32$ 个 Bank。因此所有 32 个线程全部落入 **Bank 0**，发生 **32-way Bank Conflict**（串行 32 拍）！
   - **`smem[32][65]`**：每行 $65 \times 2 = 130\text{ B}$。注意：**130 字节不是 4 字节的整数倍**，但我们可以直接按字节地址算 `Bank = (byte_addr / 4) % 32`！第 `tid` 行的第 0 列字节地址为 $130 \cdot \text{tid}$，于是 $\lfloor 130 \cdot \text{tid} / 4 \rfloor = \lfloor 32.5 \cdot \text{tid} \rfloor$：
     - `tid = 0`: $\lfloor 0 \rfloor = 0 \to \text{Bank } 0$
     - `tid = 1`: $\lfloor 32.5 \rfloor = 32 \to \text{Bank } 0$（与 `tid=0` 撞到同一 4B 字的不同半字? 等等：地址 0 和地址 130 差 130 B，不是同一 4B 字！`Bank(130) = 32 % 32 = 0`！）
     - `tid = 2`: $\lfloor 65 \rfloor = 65 \to \text{Bank } 1$
     - `tid = 3`: $\lfloor 97.5 \rfloor = 97 \to \text{Bank } 1$
     - 可见 `tid = 2k` 与 `tid = 2k+1` 会成对撞进同一 Bank（如 Bank 0, 1, 2, ..., 15），发生 **2-way Bank Conflict**！而且破坏了 4B/16B 对齐（无法使用 `ldmatrix` 或向量化 128-bit 加载）！
   - **`smem[32][66]`**（或工程常用 `smem[32][64 + 8]` 保持 16B 对齐）：每行 $66 \times 2 = 132\text{ B} = 33$ 个 4B-word，跨度为 $33 \equiv 1 \pmod{32}$，此时 32 个线程依次命中 Bank `0, 1, ..., 31`，**完全 0 冲突（Conflict-Free）**！如果要兼容 128-bit（`float4` / `uint4`）向量化加载，Padding 通常取 **8 个 `half`（$16\text{ B}$）**（即 `smem[32][72]`，每行 $36$ 个 4B-word，$\gcd(36, 32) = 4 \implies$ 仍有 4-way 冲突；故现代 Tensor Core 核函数普遍使用 **XOR Swizzle** 而非单纯 Padding）。
2. **波次量化计算**：Tile 维度为 $128 \times 256$：
   - **$N = 1536$**：Tile 总数 $= \frac{1536}{128} \times \frac{1536}{256} = 12 \times 6 = 72$ 个 Tile。由于 $72 \le 108$，只需 **1 个 Wave**，SM 利用率 $= 72 / 108 \approx \mathbf{66.7\%}$。
   - **$N = 1537$**：Tile 总数 $= \lceil 1537/128 \rceil \times \lceil 1537/256 \rceil = 13 \times 7 = 91$ 个 Tile！由于 $91 \le 108$，**此处居然仍只需 1 个 Wave**，但无用填充计算占比从 $0\%$ 变为 $1 - \frac{1537^2}{91 \times 128 \times 256} \approx 20.8\%$（Tile Quantization 浪费）。
   - 而若继续增大至 **$N = 1792 \to 1793$**（Slide 48 的临界点）：$1792$ 对应 $\frac{1792}{128} \times \frac{1792}{256} = 14 \times 7 = 98 \le 108$（**1 Wave**）；$1793$ 对应 $15 \times 8 = 120 > 108$（**2 Waves**），第 2 波仅运行 $120 - 108 = 12$ 个 Tile，第 2 波 SM 利用率骤降至 $12 / 108 \approx \mathbf{11.1\%}$，整体时间瞬间接近翻倍！
{% enddetails %}

{% details 自测题 3：FlashAttention HBM 访问量与在线 Softmax 数值稳定性验证 %}
**问题**：
1. 在 FlashAttention-2 中，算法将外层循环改为遍历 $Q_i$（$T_r = \lceil N / B_r \rceil$ 块），内层循环改为遍历 $K_j, V_j$（$T_c = \lceil N / B_c \rceil$ 块）。试写出 FlashAttention-2 前向传播的 HBM 读写元素总量表达式（忽略长度 $\Theta(N)$ 的辅助向量 $m, l$），并解释为什么这种循环顺序比 FlashAttention-1（外层 $K,V$、内层 $Q$）更高效？
2. 设某一行局部注意力得分为两块：$S^{(1)} = [100, 102]$，$S^{(2)} = [104, 100]$，对应的 $V^{(1)} = [1, 3]^\top$，$V^{(2)} = [2, 4]^\top$。请手算验证 FlashAttention 在线重缩放公式算出的最终输出 $O_{\text{final}}$ 与传统全局 Softmax 直接计算的结果完全一致。

**解答**：
1. **FlashAttention-2 访存量与循环序优势**：
   - 外层循环共执行 $T_r = \frac{N}{B_r}$ 轮：每轮开头读取一次 $Q_i$（大小 $B_r d$），结尾写出一次最终 $O_i$（大小 $B_r d$），全程 $O_i$ 驻留在 SM 寄存器中，**绝不中间写回或重读 HBM**！这部分的 HBM 访问量为 $2Nd$。
   - 每轮内层循环遍历全部 $K, V$ 一次，读取大小为 $2Nd$；外层共 $T_r = \frac{N}{B_r}$ 轮，因此对 $K, V$ 的读取总量为 $T_r \cdot 2Nd = \frac{2 N^2 d}{B_r}$。
   - **总 HBM 访问量**：$2Nd + \frac{2 N^2 d}{B_r}$。
   - **为何更优**：在 FlashAttention-1 中，每轮外层循环都要对 $O \in \mathbb{R}^{N\times d}$ 执行一次 HBM 读 + 一次 HBM 写（共 $2 T_c Nd$），而 $O$ 通常以 FP32 累加或 BF16 读写且写操作容易受限于原子性/带宽。FA-2 将 $O_i$ 完全留在片上寄存器中只写 1 次，直接消除了 $O$ 的反复 HBM 读写，且不同 $Q_i$ 之间彻底独立（无需任何块间同步或归约），天然实现跨 Thread Block 完美并行！
2. **数值验算**：
   - **第 1 块**：$m^{(1)} = \max(100, 102) = 102$。
     - $\tilde{P}^{(1)} = [e^{100-102}, e^{102-102}] = [e^{-2}, 1]$
     - $l^{(1)} = e^{-2} + 1$
     - 未归一化输出 $\tilde{O}^{(1)} = \tilde{P}^{(1)} V^{(1)} = 1 \cdot e^{-2} + 3 \cdot 1 = 3 + e^{-2}$
   - **第 2 块**：块内局部最大值 $m_{\text{blk}}^{(2)} = \max(104, 100) = 104$。
     - 局部未归一化权重 $\tilde{P}^{(2)} = [e^{104-104}, e^{100-104}] = [1, e^{-4}]$
     - 局部和 $l_{\text{blk}}^{(2)} = 1 + e^{-4}$
     - 局部未归一化贡献 $\tilde{P}^{(2)} V^{(2)} = 2 \cdot 1 + 4 \cdot e^{-4} = 2 + 4e^{-4}$
   - **在线合并与重缩放**：更新全局最大值 $m_{\text{new}} = \max(102, 104) = 104$。
     - 修正分母：$l_{\text{new}} = e^{102-104} l^{(1)} + e^{104-104} l_{\text{blk}}^{(2)} = e^{-2}(e^{-2} + 1) + (1 + e^{-4}) = 1 + e^{-2} + 2e^{-4}$
     - 修正分子：$\tilde{O}_{\text{new}} = e^{102-104} \tilde{O}^{(1)} + e^{104-104} \tilde{P}^{(2)} V^{(2)} = e^{-2}(3 + e^{-2}) + (2 + 4e^{-4}) = 2 + 3e^{-2} + 5e^{-4}$
     - 最终输出：$O_{\text{final}} = \frac{\tilde{O}_{\text{new}}}{l_{\text{new}}} = \frac{2 + 3e^{-2} + 5e^{-4}}{1 + e^{-2} + 2e^{-4}}$
   - **全局 Softmax 对照**：全局拼接 $[100, 102, 104, 100]$，全局最大值为 $104$，减去 $104$ 后指数向量为 $[e^{-4}, e^{-2}, 1, e^{-4}]$，分母恰为 $1 + e^{-2} + 2e^{-4}$，点乘 $V = [1, 3, 2, 4]^\top$ 得分子 $1e^{-4} + 3e^{-2} + 2\cdot 1 + 4e^{-4} = 2 + 3e^{-2} + 5e^{-4}$。**两者在代数上完全精确相等，且计算全过程无任何溢出风险！**
{% enddetails %}
