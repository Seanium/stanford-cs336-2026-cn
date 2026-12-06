前十六讲已经把纯文本大语言模型的全栈工程拼图拼接完整：BPE 分词（L01）、张量与算力显存账本（L02）、RoPE/QK-Norm（L03）、MoE 与 GQA（L04）、FlashAttention 与分布式集合通信（L06–L08）、LLM 推理 KV Cache（L10）以及 SFT/RLVR 后训练（L15–L16）。**第十七讲（Lecture 17）将这套系统栈推向物理世界的终极形态——多模态与全模态（Omni）基础模型**。

核心系统矛盾在于：**Transformer 的计算内核原生面向一维序列上的紧凑符号 Token，而图像、视频与音频是高维、高空间冗余、变长且连续的物理信号**。本精学指南从底层数学推导、分布式显存账本与训练稳定性机制三个维度，完整拆解三大系统瓶颈：
1. **双塔对比学习的通信与显存墙**：CLIP 全局 Softmax 为何被 `AllGather` 与 $O(B^2)$ 矩阵锁死，而 SigLIP 的逐对 Sigmoid 损失如何通过分块环形交换突破内存墙；
2. **视觉 Token 爆炸与位置编码频谱失衡**：从固定裁剪 ViT、LLaVA AnyRes 到 Qwen2-VL/Qwen3-VL 的 $2\times 2$ 空间合并、交错式 M-RoPE 与 KV Cache 精确核算；
3. **晚期融合 Adapter vs 早期融合原生 Omni**：VQ-VAE 有损离散化的信息论代价，以及 Chameleon 联合预训练中跨模态熵不对称引发的 Logit 漂移与 QK-Norm / z-loss 数学救赎。

---

## 系统全景：两条多模态演进路线的硬件与数据流对比

工业界与学术界围绕“如何将视觉接入 Transformer”演化出两大核心范式：**晚期融合适配器（Late-Fusion Adapter MLLM）**与**早期融合原生全模态（Early-Fusion Native Omni）**。二者在视觉表征形态、计算瓶颈与输出能力上存在根本差异：

```text
╔════════════════════════════════════════════════════════════════════════════════════════╗
║ 范式 A：晚期融合适配器架构 (LLaVA-OneVision / Qwen2-VL / Qwen3-VL) —— 理解导向 SOTA       ║
╠════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                        ║
║  [原始变分图像/视频帧] ──(原生动态切片 / Patchify 14x14)──> [SigLIP / DFN-ViT 连续编码器]    ║
║                                                                 │                      ║
║                                                    连续网格特征 [N_p, d_vit]            ║
║                                                                 ▼                      ║
║                                              [2x2 Patch Merger / 2层 MLP / DeepStack]  ║
║                                                    (Token 数压缩 4x, 维度对齐 d_model)    ║
║                                                                 │                      ║
║  [文本 Token ID] ──> [Embedding 表] ──────────────────────┐      ▼                      ║
║                                                          [拼接 / 交错序列 + 3D M-RoPE]   ║
║                                                                 │                      ║
║                                                                 ▼                      ║
║                                                    [LLM Decoder (Qwen3 Dense/MoE)]     ║
║                                                                 │                      ║
║                                                                 ▼                      ║
║                                                    仅在文本位置计算 CE Loss / 自回归输出  ║
║  [优势] 保留连续视觉细节，OCR/推理精度极高     [局限] 无法原生输出图像（需外挂扩散生成头）     ║
╚════════════════════════════════════════════════════════════════════════════════════════╝

╔════════════════════════════════════════════════════════════════════════════════════════╗
║ 范式 B：早期融合原生全模态架构 (Chameleon / 离散自回归 vs Transfusion 混合扩散)           ║
╠════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                        ║
║  [图像 512x512] ──> [VQ-VAE 编码器 + 码本 E ∈ R^(K×D)] ──> 1024 个离散视觉 Token ID       ║
║  [文本字符]     ──> [联合 BPE 分词器 (V = 65,536)]       ──> 离散文本 Token ID           ║
║                                                                 │                      ║
║                                                                 ▼                      ║
║                                            [统一词表 Embedding + 共享 Transformer 主干]   ║
║                                               (必须开启 QK-Norm + z-loss 抑制 Logit 漂移) ║
║                                                                 │                      ║
║                                                                 ▼                      ║
║                                          [统一 LM Head Softmax] ──> 文本 ID / 图像 ID    ║
║                                                                          │             ║
║                                                                          ▼             ║
║                                                              [VQ-VAE 解码器还原像素图像]  ║
║  [优势] 真正统一的交错理解与生成           [演进] Transfusion：文本用 CE，图像用连续扩散 Head ║
╚════════════════════════════════════════════════════════════════════════════════════════╝
```

<div class="callout" markdown="1">
**系统直觉：连续编码器与离散编码器的“理解-生成”剪刀差**

视觉**理解（Comprehension）**需要提取高维连续语义与细微边缘纹理（如密集文档里的 8px 小字），连续 ViT 特征几乎无损保留了局部几何与语义信息；而视觉**生成（Generation）**要求将信号投影到可采样概率空间，传统 VQ-VAE 把 $512\times 512$ RGB 像素强行压成 1024 个 $K=8192$ 离散码字，不可避免引入量化失真。因此前沿演进正走向 **Transfusion 类混合范式**：以同一 Transformer 为骨干，文本走自回归交叉熵，图像走连续潜在空间的扩散（Diffusion / Flow Matching）目标。
</div>

---

## 一、对比学习缩放动力学：CLIP InfoNCE vs SigLIP Sigmoid

在视觉编码器预训练阶段，核心工程挑战是：**如何在千万乃至十亿级 `(image, text)` 数据上把 Batch Size $B$ 推到 $32{,}768 \sim 1{,}048{,}576$，同时避免显存与通信爆炸？**

### 1.1 CLIP 的全局 Softmax 耦合瓶颈

设第 $i$ 个样本的 L2 归一化图像与文本表征分别为 $\mathbf{u}_i, \mathbf{v}_i \in \mathbb{R}^{d_e}$（$\|\mathbf{u}_i\|_2 = \|\mathbf{v}_i\|_2 = 1$），可学习温度缩放因子 $\tau^{-1} = e^t$，全局相似度矩阵 $S \in \mathbb{R}^{B \times B}$ 定义为：

$$
S_{ij} = e^t \cdot (\mathbf{u}_i^\top \mathbf{v}_j)
$$

CLIP 的对称 InfoNCE 损失函数为图像到文本与文本到图像交叉熵的均值：

$$
\mathcal{L}_{\text{CLIP}} = -\frac{1}{2B} \sum_{i=1}^{B} \left[ \log \frac{\exp(S_{ii})}{\sum_{j=1}^{B} \exp(S_{ij})} + \log \frac{\exp(S_{ii})}{\sum_{j=1}^{B} \exp(S_{ji})} \right]
$$

注意分母中的全局配分函数 $Z_i^{(I)} = \sum_{j=1}^{B} \exp(S_{ij})$ 与 $Z_i^{(T)} = \sum_{j=1}^{B} \exp(S_{ji})$。在 $P$ 张 GPU/TPU 上做数据并行（每卡仅持有 $b = B/P$ 个本地样本）时，这个分母带来三大系统开销：

1. **强制全局 `AllGather` 同步通信**：每张卡必须先通过 `AllGather` 收集全部 $P$ 张卡上的图像和文本特征（通信量 $O(B \cdot d_e)$），才能算完分母 $Z_i$；
2. **$O(B^2)$ 级别的 Logit 显存与反向传播图**：即便对行切分（每卡计算 $b \times B$ 矩形块），当 $B = 131{,}072$、$P = 64$ 时，单卡每步仍需保存 $[2048, 131072]$ 的前向激活与 Softmax 梯度图，FP32 下单矩阵即占 $1.07\text{ GB}$ 且随 $B^2$ 平方恶化；
3. **梯度全局耦合**：反向传播需要跨所有负样本汇总梯度 $\frac{\partial \mathcal{L}_{\text{CLIP}}}{\partial S_{ij}} = \frac{1}{2B} \left( p_{ij}^{(I\to T)} + p_{ji}^{(T\to I)} - 2\delta_{ij} \right)$，要求两次跨卡同步屏障。

### 1.2 SigLIP 的逐对解耦与环形分块并行（Chunked Ring Exchange）

SigLIP 将 $B$ 选 1 的全局多分类任务彻底重写为 $B^2$ 个独立的**逐对二分类任务**。引入可学习温度 $e^{t'}$ 与偏置 $b_{\text{bias}} \in \mathbb{R}$（注意负样本远多于正样本，偏置项初始化为负值如 $-10$ 以防止初始步梯度震荡）：

$$
y_{ij} = \begin{cases} +1, & i = j \text{ (正样本对)} \\ -1, & i \neq j \text{ (负样本对)} \end{cases}
$$

$$
\mathcal{L}_{\text{SigLIP}} = -\frac{1}{B} \sum_{i=1}^{B} \sum_{j=1}^{B} \log \sigma\!\left( y_{ij} \left( e^{t'} \mathbf{u}_i^\top \mathbf{v}_j + b_{\text{bias}} \right) \right)
$$

其中 $\sigma(x) = \frac{1}{1 + e^{-x}}$，$\log \sigma(x) = -\text{softplus}(-x)$。

**为什么这一改写是分布式系统级的胜利？**
因为损失函数完全由纯累加项构成——**没有分母 $\sum_j \exp(\cdot)$ 耦合！** 在 $P$ 台设备（每台设备仅驻留局部块大小 $m = B / P$ 的嵌入 $(\mathbf{U}_r, \mathbf{V}_r) \in \mathbb{R}^{m \times d_e}$）上，SigLIP 可以执行如下图所示的**分块环形交换（Ring Exchange）**：

![SigLIP 分块环形并行示意图：各设备仅保留 m×m 局部相似度块，通过 P-1 次环形替换文本块完成全部负样本梯度累积](/assets/images/siglip-parallelism.png)

- **Step $0$（本地块）**：设备 $r$ 计算本地块 $\mathbf{U}_r \mathbf{V}_r^\top \in \mathbb{R}^{m \times m}$（对角线为 `+1`，其余为 `-1`），立即算完局部分块损失与梯度并**释放该 $m \times m$ 临时矩阵显存**；
- **Step $k = 1 \dots P-1$（异步环形移位）**：设备 $r$ 通过点对点通信（`send_recv` / `permute`）将手头的文本块 $\mathbf{V}_{(r-k)\bmod P}$ 传给下一跳设备，同时接收上一跳传入的文本块，计算纯负样本块 $\mathbf{U}_r \mathbf{V}_{\text{recv}}^\top \in \mathbb{R}^{m \times m}$（全 `-1` 标签），累加梯度后立刻释放临时块；
- **最终汇总**：局部损失标量求和（Cross-Device $\Sigma$），且各设备上的参数梯度完全无需额外重算大矩阵。

| 对比维度 | CLIP (Symmetric InfoNCE Softmax) | SigLIP (Pairwise Sigmoid Loss) |
| :--- | :--- | :--- |
| **损失数学结构** | 耦合分母 $\log \sum_{j=1}^B e^{S_{ij}}$，全局多分类 | 完全可加 $\sum_i \sum_j \log \sigma(y_{ij} z_{ij})$，独立二分类 |
| **单卡峰值 Logit 显存** | $O(B^2 / P)$（行切分完整激活图） | $O((B/P)^2)$（仅保留当前环形分块，降低 $P$ 倍） |
| **集合通信原语** | 全局同步 `AllGather` + 反向全局归约 | 环形点对点 `Send/Recv`，与 MatMul 流水线重叠 |
| **小 Batch 表现** | $<16\text{K}$ 时负样本不足，性能骤降 | $<16\text{K}$ 显著优于 CLIP（解耦批次依赖） |
| **硬件效率实测** | 256 × TPUv3 训练 10 天 | 32 × TPUv4 训练 5 天即超越 |

### 1.3 从 Center Crop 到 NaFlex / 原生纵横比

CLIP 标准预处理（`Bicubic(336) + CenterCrop(336)`）对正方形裁剪之外的边缘信息（如文档页眉页脚、宽屏 UI 工具栏）是毁灭性的。以 SigLIP-2（引入 NaFlex 原生纵横比支持）与 Qwen2-VL 为代表的现代编码器改用**变分序列打包（Variable-Length Patch Packing）**：
- 保持原始宽高比缩放至目标 Patch 预算内；
- 将多张不同长宽比图像的 Patch 序列首尾拼接成一条紧凑 1D 序列，配合 FlashAttention 的 `cu_seqlens`（变长序列边界偏移）避免跨图注意力泄漏，并去除无意义的 Padding 计算浪费。

---

## 二、视觉 Token 爆炸数学、AnyRes 与 M-RoPE 频谱剖析

将高分辨率图像与视频送入 LLM 解码器时，最大的硬件瓶颈不再是 ViT 本身，而是 **LLM 端序列长度 $S_{\text{vis}}$ 暴涨引发的二次方 Prefill 注意力算力与线性增长的 KV Cache 显存墙**。

### 2.1 三代视觉 Token 化方案的数学与显存账本

回顾第十讲 KV Cache 公式：对于层数 $L$、KV 头数 $n_{\text{kv}}$、头维度 $d_{\text{head}}$ 的 GQA 模型（以 BF16 即 2 Bytes 存储）：

$$
\text{KV Cache}_{\text{vis}} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times S_{\text{vis}} \times 2\text{ Bytes}
$$

对比三种典型分辨率处理方案在面对一张高分辨率长截图（如 $W=1092, H=8204$）时的表现：

1. **朴素固定 ViT（如 CLIP `ViT-L/14@336px`）**：
   - 无论输入多高多宽，先暴力插值并中心裁剪为 $336 \times 336$；
   - Token 数恒定为 $(336/14)^2 = 24^2 = \mathbf{576}$（加 `[CLS]` 为 $577$）；
   - **代价**：$8204 \times 1092$ 的网页被压缩超过 $24\times$，文本彻底糊成像素块，OCR 失效。

2. **网格切分 AnyRes（LLaVA-OneVision，基于 `SigLIP@384px`，Patch=14）**：
   - 每个基础切片为 $384 \times 384 \to \lfloor 384/14 \rfloor^2 = 27^2 = \mathbf{729}$ Tokens；
   - 原图切分为 $a \times b$ 个子图外加 1 张全局缩略图，总 Token 为 $(1 + a \cdot b) \times 729$；
   - 当切片过多（如超出 $3\times 3$ 网格）时，通过双线性插值空间降采样将特征网格上限压在 $(1+9)\times 729 = \mathbf{7{,}290}$ Tokens。

![LLaVA-OneVision AnyRes 与双线性插值降采样流程：兼顾全局语境缩略图与高分辨率局部切片，并通过空间插值控制 Token 上限](/assets/images/llava-onevision-anyres.png)

3. **原生动态分辨率 + $2\times 2$ 空间合并（Qwen2-VL / Qwen3-VL）**：
   - 取消固定图块网格限制，直接将原图（调整至 $28$ 的整数倍）送入共享参数 ViT（$14\times 14$ Patch）；
   - 在 ViT 输出层使用一个 MLP 将空间相邻的 $2\times 2 = 4$ 个 $14\times 14$ Patch 拼接降维为 **1 个视觉 Token**（即 Pixel-Shuffle / Patch Merging），使等效感受野达到 $28 \times 28$ 像素：

$$
S_{\text{vis}} = \left\lceil \frac{H}{28} \right\rceil \times \left\lceil \frac{W}{28} \right\rceil
$$

   - 代入 $W=1092, H=8204$（见下图 Qwen2-VL 架构示例）：$S_{\text{vis}} = \frac{8204}{28} \times \frac{1092}{28} = 293 \times 39 = \mathbf{11{,}427}$ Tokens。
   - **系统收益**：相比不做 $2\times 2$ 合并的原生 $14\times 14$ ViT（$45{,}708$ Tokens），**KV Cache 显存直接削减 $4\times$，LLM Prefill 自注意力矩阵乘算力削减 $16\times$**！

![Qwen2-VL 原生动态分辨率示意图：长图、公式条、常规风景照与 16s 视频按原生网格直接生成不同长度的视觉 Token 序列](/assets/images/qwen2-vl-architecture.png)

### 2.2 M-RoPE 与交错式 M-RoPE（Interleaved M-RoPE）的频谱数学

为了在一维序列引擎（FlashAttention）中精准表达“视频帧时间 $T$ + 图像高度 $H$ + 图像宽度 $W$”的三维时空拓扑，Qwen2-VL 提出了 **M-RoPE（Multimodal Rotary Position Embedding）**。

设注意力头维度为 $d_{\text{head}}$（包含 $d_{\text{head}}/2$ 个复数旋转对）。标准 1D RoPE 对第 $k \in \{0, \dots, d_{\text{head}}/2 - 1\}$ 对分量使用几何级数角频率：

$$
\theta_k = b^{-2k / d_{\text{head}}}, \quad b = 10{,}000 \text{ (或长上下文基频 } 10^6\text{)}
$$

- **频率谱物理意义**：$k$ 越小（低索引），$\theta_k$ 越大（**高频分量**），随相对距离 $\Delta p$ 相位快速旋转，负责捕获**局部紧邻关系**；$k$ 越大（高索引），$\theta_k$ 越小（**低频分量**），随 $\Delta p$ 缓慢旋转，负责建模**超长程全局衰减与外推**。

M-RoPE 将 $d_{\text{head}}/2$ 个旋转对分配给三轴坐标 $(p_t, p_h, p_w)$：
- **纯文本 Token**：令 $p_t = p_h = p_w = p_{\text{seq}}$，三轴相位角完全相同，数学上**严格退化为标准 1D RoPE**，保证纯文本能力零损失；
- **图像 Token**：$p_t$ 固定为当前视觉块起始偏移，$p_h \in [0, H'-1]$，$p_w \in [0, W'-1]$；
- **视频 Token**：$p_t$ 随时间帧递增，$(p_h, p_w)$ 编码帧内二维网格。

![Qwen2-VL M-RoPE 坐标索引机制：图像与视频使用三维坐标 (T, H, W)，文本退化为三轴相等的 (p, p, p)](/assets/images/qwen2-vl-mrope.png)

#### 为什么 Qwen3-VL 要改用 Interleaved M-RoPE？

- **Qwen2-VL 的分块分配（Contiguous Partitioning）**：通道按块切分为 `[t...t | h...h | w...w]`。
  - **隐蔽缺陷**：高频通道全给了时间轴 $t$（或者若按低频到高频排列则某一轴独占全部低频/长程衰减通道，而宽高轴被挤压到窄频段），导致空间轴与时间轴的感受野频谱严重不对称！例如当空间分辨率极高（长文档）或视频跨度极大（256K）时，被剥夺低频通道的坐标轴外推能力急剧退化。
- **Qwen3-VL 的交错分配（Interleaved M-RoPE）**：将三轴按轮询交错排布于所有通道对上：`[t, w, h, t, w, h, ...]`。
  - **频谱收益**：每组相邻的三对通道 $(k, k+1, k+2)$ 分别对应 $(t, w, h)$ 且拥有几乎相同的基底频率 $\theta_k \approx \theta_{k+1} \approx \theta_{k+2}$。因此**时间、高度、宽度三条轴均等覆盖了从极高频（局部邻域）到极低频（256K 长程外推）的全频谱带**。

![Qwen3-VL 架构与 DeepStack：在 Qwen2-VL 基础上引入交错 M-RoPE、显式文本时间戳与 DeepStack 多层视觉注入](/assets/images/qwen3-vl.png)

### 2.3 平方根归一化逐 Token 损失（Square-Root-Normalized Per-Token Loss）

在多模态联合训练中，单个批内往往混杂着：
- 短文本/单图问答（有效预测 Token 数 $N_i \approx 50$）；
- 16K~256K 超长视频理解（有效 Token 数或上下文跨越极长，或大量视觉/长推理样本占主导）。

对比两种常见损失聚合方式：
- **全局逐 Token 平均（Token-level Mean）**：样本权重正比于 $N_i$，长序列以 $O(N_i)$ 倍梯度压倒短序列；
- **样本级平均（Sample-level Mean）**：样本权重为 $1 / N_i$，短回答单个 Token 获得极大梯度放大，极易对噪声过拟合。

**Qwen3-VL 采用平方根归一化权重**：对第 $i$ 个样本中的每个有效目标 Token 赋予权重 $w_i \propto \frac{1}{\sqrt{N_i}}$（等价于该样本对总梯度的贡献按 $\sqrt{N_i}$ 温和缩放），既抑制了超长视频/长文本对优化方向的垄断，又避免了极短样本的梯度方差爆炸。

---

## 三、早期融合原生全模态：VQ-VAE 压缩代价与训练稳定性机制

为什么 Chameleon 把图文全部做成离散 Token 后，训练会比适配器模式（LLaVA / Qwen-VL）难得多，且 OCR 能力下降？答案藏在**离散量化信息论**与**跨模态梯度动力学**中。

### 3.1 VQ-VAE 的直线估计器与 $472\times$ 有损比特压缩

在 VQ-VAE 中，图像 $x \in \mathbb{R}^{H \times W \times 3}$ 经过 CNN/ViT 编码器映射为连续特征网格 $z_e(x) \in \mathbb{R}^{h \times w \times D}$，随后在码本 $E = \{\mathbf{e}_1, \dots, \mathbf{e}_K\} \subset \mathbb{R}^D$ 中执行最近邻查找：

$$
q(z = k \mid x) = \begin{cases} 1, & k = \arg\min_j \| z_e(x) - \mathbf{e}_j \|_2 \\ 0, & \text{otherwise} \end{cases}, \qquad z_q(x) = \mathbf{e}_k
$$

由于 $\arg\min$ 操作不可微，反向传播采用**直通估计器（Straight-Through Estimator, STE）**直接将解码器传入 $z_q$ 的梯度原封不动拷贝给 $z_e$，并配合码本损失与承诺损失（Commitment Loss）联合优化：

$$
\mathcal{L}_{\text{vq}} = \underbrace{\|\text{sg}[z_e(x)] - \mathbf{e}_k\|_2^2}_{\text{码本更新：将码字拉向编码器输出}} + \beta \underbrace{\|z_e(x) - \text{sg}[\mathbf{e}_k]\|_2^2}_{\text{承诺损失：防止编码器输出无界漂移}}
$$

其中 $\text{sg}[\cdot]$ 为停止梯度（Stop-Gradient）算子。

![VQ-VAE 结构与损失：编码器输出连续网格，经码本最近邻离散化为索引矩阵后送入解码器重构](/assets/images/vq-vae.png)

**信息论瓶颈计算**：
- Chameleon 对 $512 \times 512 \times 3$（24-bit RGB）图像编码：原始像素信息量为 $512 \times 512 \times 24 = 6{,}291{,}456\text{ bits}$；
- 离散编码为 $32 \times 32 = 1{,}024$ 个 Token，词表 $K = 8{,}192 = 2^{13}$（每个 Token 携带 $13\text{ bits}$），总比特预算仅为 $1024 \times 13 = 13{,}312\text{ bits}$；
- **压缩率高达 $\frac{6{,}291{,}456}{13{,}312} \approx \mathbf{472.6\times}$**！相比之下，连续编码器（如 SigLIP $27\times 27 \times 1152\text{ dim} \times 16\text{ bit} \approx 13.4\text{ Mbits}$）几乎没有通道容量瓶颈。这从根本上解释了为何 Chameleon 类纯离散分词器在密集小字 OCR、图表数值读取上容易出现幻觉。

### 3.2 跨模态熵不对称、Logit 漂移与 QK-Norm / z-loss 救赎

![Chameleon 混合模态早期融合架构：将图像与文本离散化后送入同一自回归主干](/assets/images/chameleon.png)

在 Chameleon 共享 Transformer 主干和共享输出头联合训练文本与 VQ 图像 Token 时，实验观察到训练到中期会出现剧烈的损失尖峰（Loss Spikes）甚至发散崩溃，根本力学机制如下：

1. **条件熵与梯度统计量不对称**：
   - 文本 Token 具有强烈的长程语法约束，条件熵较低（预测分布尖锐）；
   - VQ 图像 Token 局部空间高度冗余（相邻块色块相似），码本内存在大量近义码字，条件熵显著更高（预测分布平坦、交叉熵基础值大）。
   - 在共享同一组注意力投影矩阵 $W_Q, W_K, W_V$ 与 FFN 权重时，高熵图像分支与低熵文本分支对内部激活尺度提出了冲突的优化方向，引发**残差流激活范数随步数持续膨胀（Norm Growth）**。
2. **Softmax 平移不变性导致的 Logit 漂移（Logit Drift）**：
   - 交叉熵损失对输出 Logits 具有平移不变性：$\text{softmax}(\mathbf{z} + c \cdot \mathbf{1}) = \text{softmax}(\mathbf{z})$。
   - 由于词表中同时存在 57,344 个文本 Token 与 8,192 个视觉 Token，在模态交替更新下，某模态对应的输出嵌入偏置与隐藏状态范数会驱动 $\log Z = \log \sum_v e^{z_v}$ 出现单向漂移（达到数十甚至上百），最终导致 **BF16 指数溢出或 Softmax 梯度饱和归零**。

Chameleon 通过两项核心架构正则化彻底根除了上述崩溃：

- **QK-Norm（抑制注意力层范数爆炸）**：在计算缩放点积注意力前，对每个头的 Query 与 Key 向量施加可学习的 LayerNorm / RMSNorm：

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left( \frac{\text{LayerNorm}(Q)\,\text{LayerNorm}(K)^\top}{\sqrt{d_{\text{head}}}} \right) V
$$

  这使 $\tilde{Q}\tilde{K}^\top / \sqrt{d_{\text{head}}}$ 的方差被严格锁死在 $O(1)$ 量级，截断了残差流范数增长向注意力温度的反馈放大回路。

- **z-loss 正则化（锚定输出 Logit 配分函数）**：在常规交叉熵损失上增加对 Logit 对数配分函数 $\log Z(\mathbf{z}) = \log \sum_{v=1}^V \exp(z_v)$ 的二次惩罚：

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda_z \left( \log \sum_{v=1}^{V} \exp(z_v) \right)^2, \qquad (\text{典型值 } \lambda_z \approx 10^{-5} \sim 10^{-4})
$$

  z-loss 直接打破了 Softmax 的平移自由度，强制将 $\log Z$ 锚定在 $0$ 附近，阻止不同模态之间发生整体 Logit 漂移。

<div class="callout" markdown="1">
**工程实战避坑：为什么纯 Pre-Norm 在混合模态/超大模型中还不够？**

第三讲介绍的 Pre-RMSNorm 虽然能稳定残差流输入的尺度，但 **Pre-Norm 只归一化了进入 Attention 前的 $X$，并没有限制 $W_Q$ 和 $W_K$ 权重矩阵本身范数持续增长**，也没有限制最后一层输出 Logits $\mathbf{z} = W_{\text{head}} h_L$ 的整体偏移。当文本与高熵图像/视频流共享主干时，不同模态的梯度范数比失衡会加速 $W_Q, W_K$ 膨胀与 Logit 漂移——因此 **QK-Norm + z-loss**（乃至如 DeepSeek/Chameleon/Qwen3 进一步配合模态专属路由或 MoE）已成为现代原生多模态预训练的标配稳态套件。
</div>

<div class="callout" markdown="1">
**前沿架构收敛：从 Chameleon 到 Transfusion 与 MoE 路由**

为了同时拿下“高保真理解”和“高质量生成”，当前最前沿的原生全模态系统开始采用两种解耦策略：
1. **目标解耦（Transfusion 范式）**：同一 Transformer 主干内，文本 Token 保留因果掩码与交叉熵损失，而连续图像 Latent 块内使用双向注意力并接**扩散/流匹配损失（Diffusion / Flow Matching Loss）**，绕开 VQ-VAE 的 $472\times$ 有损离散瓶颈；
2. **容量解耦（Mixture-of-Modality-Experts）**：在共用 Self-Attention 融合跨模态信息的同时，为文本和视觉分别设置独立的 FFN 专家（或独立的 LayerNorm），从参数物理隔离层面消除梯度冲突。
</div>

---

## 三、深度推导与系统核算练习（含完整解答）

{% details 练习 1：CLIP 全局 Softmax vs SigLIP 分块环形的分布式显存与通信核算 %}
**题目**：设全局训练批次 $B = 32{,}768$，采用 $P = 64$ 张 GPU 做纯数据并行（每卡本地样本数 $m = B/P = 512$），多模态投影后嵌入维度 $d_e = 1024$（BF16 存储，每元素 $2$ Bytes）。
1. 在 **CLIP**（行切分全局相似度计算）中，每张 GPU 需要通过 `AllGather` 收集多少字节的嵌入数据？单卡局部生成的相似度矩阵维度是多少，在 FP32 下（为保证 Softmax 数值稳定）仅该矩阵前向激活占多少显存？
2. 在 **SigLIP**（分块环形并行）中，每步点对点环形通信单卡发送多少字节？单卡在任意时刻仅驻留多大的相似度分块矩阵，FP32 显存占用多少？对比 CLIP 降低了多少倍？
3. 若将全局 Batch Size 暴增至 $B = 524{,}288$（$P = 64$ 卡不变，$m = 8{,}192$），分别计算 CLIP 与 SigLIP 的单卡相似度矩阵 FP32 显存，并说明为什么 CLIP 在此规模下极易 OOM。

---

**完整推导与解答**：

1. **CLIP 核算（$B = 32{,}768, P = 64, m = 512, d_e = 1024$）**：
   - **嵌入通信量**：单卡持有本地图像嵌入 $\mathbf{U}_r \in \mathbb{R}^{512 \times 1024}$ 与文本嵌入 $\mathbf{V}_r \in \mathbb{R}^{512 \times 1024}$。若采用行切分计算 $\mathcal{L}_{I\to T}$ 与 $\mathcal{L}_{T\to I}$，需通过 `AllGather` 收集全部 $64$ 张卡上的嵌入（实际收发量为 $(P-1)/P \approx 1$ 倍全量）：
     - 全量图像嵌入大小 $= 32{,}768 \times 1024 \times 2\text{ B} = 67{,}108{,}864\text{ B} = \mathbf{64\text{ MiB}}$；
     - 若双向同时收集图像和文本嵌入，总收集缓冲区 $= 2 \times 64\text{ MiB} = \mathbf{128\text{ MiB}}$（含 `AllGather` 通信量约 $126\text{ MiB}$）。
   - **单卡相似度矩阵显存**：若每卡负责 $m = 512$ 行对全部 $B = 32{,}768$ 列（以及对称矩阵 $512 \times 32{,}768$），单卡相似度矩阵形状为 $[512, 32{,}768]$（双向各一或共两份）：
     - 单份 FP32 显存 $= 512 \times 32{,}768 \times 4\text{ B} = 67{,}108{,}864\text{ B} = \mathbf{64\text{ MiB}}$（双向 $+ $ 反向传播保留概率矩阵通常达数倍，约 $256\text{ MiB}$）。
   - *注：若某实现未行切分而在各卡物化完整 $[B, B]$，单矩阵即达 $32768^2 \times 4 = 4\text{ GiB}$。*

2. **SigLIP 分块环形并行核算**：
   - **单步 P2P 通信量**：每步环移仅发送一个本地文本分块 $\mathbf{V}_{\text{chunk}} \in \mathbb{R}^{512 \times 1024}$（BF16）：
     $$512 \times 1024 \times 2\text{ B} = 1{,}048{,}576\text{ B} = \mathbf{1\text{ MiB/step}}$$
     全轮 $63$ 步总通信量 $63\text{ MiB}$，且每步通信与上一分块的 MatMul 及 `log_sigmoid` 反向梯度计算异步重叠，无需全量 `AllGather` 缓冲区！
   - **单卡峰值相似度矩阵显存**：每步仅计算 $m \times m = [512, 512]$ 局部块，算完损失与梯度立刻释放（或重计算）：
     $$512 \times 512 \times 4\text{ B} = 1{,}048{,}576\text{ B} = \mathbf{1\text{ MiB}}$$
     相比行切分 CLIP 降低 **$64\times$（即设备数 $P$ 倍）**，相比全量物化降低 $4096\times$。

3. **极端超大批次（$B = 524{,}288, P = 64, m = 8{,}192$）对比**：
   - **CLIP（行切分）**：单卡单个 $[8{,}192, 524{,}288]$ FP32 Logit 矩阵 $= 8192 \times 524288 \times 4\text{ B} = 16\text{ GiB}$！加上对称方向（$T\to I$）及 Softmax 前向激活/梯度缓存（通常需 $2\sim 3\times$ 缓冲），单单一个损失层就吞掉 **$32\sim 48\text{ GiB}$ HBM**，叠加 ViT/Text-Encoder 的高分辨率激活图必然直接 OOM。
   - **SigLIP（环形分块）**：单步局部块 $[8{,}192, 8{,}192]$ FP32 显存仅为：
     $$8192 \times 8192 \times 4\text{ B} = 268{,}435{,}456\text{ B} = \mathbf{256\text{ MiB}}$$
     （若进一步在单卡内对 $8192$ 再切分微块 $1024 \times 1024$，峰值可压至 **$4\text{ MiB}$**）。这就是 SigLIP 能够轻松扩展到 1M Batch Size 的系统根源。
{% enddetails %}

{% details 练习 2：视觉 Token 爆炸、KV Cache 与 Prefill 注意力算力对比（72B GQA 模型） %}
**题目**：考虑一个 72B 规模的多模态解码器（类似 Qwen2-72B 架构：$L = 80$ 层，$n_{\text{kv}} = 8$ 个 KV 头，$d_{\text{head}} = 128$，采用 BF16 存储 KV Cache，即 $2\text{ Bytes/elem}$）。现需处理一张高分辨率网页长截图，尺寸为 $W = 1092, H = 8204$ 像素。
1. 计算该 LLM 每存储 **1 个 Token** 的 KV Cache 需要占用多少 Bytes（及 MiB）显存？
2. 分别计算以下三种视觉处理方案生成的视觉 Token 数 $S_{\text{vis}}$，以及该单张图片对应的 **LLM 端 KV Cache 显存**与 **单层自我注意力矩阵 $QK^\top$ 的纯点积 FLOPs**（仅考虑该图像部分自注意力 $2 \cdot S_{\text{vis}}^2 \cdot d_{\text{model}}$，取 $d_{\text{model}} = 8192$）：
   - **方案 A**：固定裁剪 `ViT-L/14@336px`（忽略 `[CLS]`，共 $576$ Tokens）；
   - **方案 B**：LLaVA-OneVision AnyRes（达到单图上限 $7{,}290$ Tokens）；
   - **方案 C**：原生动态分辨率 `ViT/14` **不经** $2\times 2$ 空间合并（直接输入 $14\times 14$ Patch）；
   - **方案 D**：Qwen2-VL 原生动态分辨率 **经** $2\times 2$ 空间合并（$11{,}427$ Tokens，外加 2 个边界符共 $11{,}429$ Tokens，本题按 $11{,}427$ 计算）。
3. 解释为什么方案 D 相比方案 C 在 KV Cache 和 Attention FLOPs 上分别实现了 $4\times$ 与 $16\times$ 的缩减，而相比方案 A 却保留了极高文字可读性。

---

**完整推导与解答**：

1. **单个 Token 在 72B GQA 模型上的 KV Cache 占用**：
   $$\text{KV/token} = 2 \text{ (K and V)} \times L \times n_{\text{kv}} \times d_{\text{head}} \times 2\text{ B} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = \mathbf{327{,}680\text{ Bytes}} = \mathbf{320\text{ KiB}} = 0.3125\text{ MiB}$$

2. **各方案 Token 数、KV Cache 与 Attention $QK^\top$ FLOPs**：
   对于自注意力中仅 $QK^\top$（与乘 $V$ 合起来通常为 $4 S^2 d_{\text{model}}$，此处按题意聚焦单步 $QK^\top$ 即 $2 S_{\text{vis}}^2 d_{\text{model}}$，其中 $d_{\text{model}} = 8192$）：

   - **方案 A（`ViT-L/14@336px`，$S_{\text{vis}} = 576$）**：
     - $\text{KV Cache} = 576 \times 320\text{ KiB} = 184{,}320\text{ KiB} = \mathbf{180\text{ MiB}}$；
     - 单层 $QK^\top$ FLOPs $= 2 \times 576^2 \times 8192 \approx \mathbf{5.44 \times 10^9\text{ FLOPs (5.44 GFLOPs)}}$。
   - **方案 B（LLaVA AnyRes 上限，$S_{\text{vis}} = 7{,}290$）**：
     - $\text{KV Cache} = 7{,}290 \times 320\text{ KiB} = 2{,}332{,}800\text{ KiB} \approx \mathbf{2.22\text{ GiB}}$；
     - 单层 $QK^\top$ FLOPs $= 2 \times 7{,}290^2 \times 8192 \approx \mathbf{8.71 \times 10^{11}\text{ FLOPs (871 GFLOPs)}}$。
   - **方案 C（原生 `ViT/14` 不合并）**：
     - $S_{\text{vis}} = \frac{8204}{14} \times \frac{1092}{14} = 586 \times 78 = \mathbf{45{,}708}$ Tokens；
     - $\text{KV Cache} = 45{,}708 \times 320\text{ KiB} = 14{,}626{,}560\text{ KiB} \approx \mathbf{13.95\text{ GiB}}$（单张图几乎占满多张卡 KV 空间，全 80 层计算量惊人）；
     - 单层 $QK^\top$ FLOPs $= 2 \times 45{,}708^2 \times 8192 \approx \mathbf{3.42 \times 10^{13}\text{ FLOPs (34.2 TFLOPs)}}$；全 80 层仅 $QK^\top$ 即高达 $2.74\text{ PFLOPs}$！
   - **方案 D（Qwen2-VL 原生动态分辨率 + $2\times 2$ 合并）**：
     - $S_{\text{vis}} = \frac{8204}{28} \times \frac{1092}{28} = 293 \times 39 = \mathbf{11{,}427}$ Tokens；
     - $\text{KV Cache} = 11{,}427 \times 320\text{ KiB} = 3{,}656{,}640\text{ KiB} \approx \mathbf{3.49\text{ GiB}}$；
     - 单层 $QK^\top$ FLOPs $= 2 \times 11{,}427^2 \times 8192 \approx \mathbf{2.14 \times 10^{12}\text{ FLOPs (2.14 TFLOPs)}}$。

3. **系统结论**：
   - 将空间上相邻 $2\times 2 = 4$ 个 $14\times 14$ Patch 经 MLP 拼接融合后，序列长度压缩为原来的 $1/4$：
     - **线性开销项（KV Cache、FFN 与线性投影 FLOPs）直接下降 $4\times$**（$13.95\text{ GiB} \to 3.49\text{ GiB}$）；
     - **二次方开销项（自注意力 $QK^\top$ 与 $PV$ FLOPs）直接下降 $4^2 = 16\times$**（$34.2\text{ TFLOPs} \to 2.14\text{ TFLOPs}$）。
   - 同时，$2\times 2$ MLP 合并是在 **ViT 已充分提取局部 $14\times 14$ 像素特征并做完多层全局自注意力交互之后** 才压缩通道维度的，并未丢弃 $14\times 14$ 颗粒度的文字笔画语义（只是把 $4$ 个相邻语义向量拼接压缩进同一高维特征向量），因此相比强行缩放到 $336\times 336$ 的方案 A，在长图 OCR 上保留了近乎无损的可读性。
{% enddetails %}

{% details 练习 3：Chameleon 早期融合中的 z-loss 梯度推导与 VQ-VAE 信息压缩核算 %}
**题目**：在 Chameleon 混合模态预训练中，设某一预测位置的词表未归一化对数几率为 $\mathbf{z} \in \mathbb{R}^V$（词表总大小 $V = 65{,}536$，其中 $57{,}344$ 个文本 Token + $8{,}192$ 个 VQ 图像 Token），目标真实类别索引为 $y$。标准交叉熵加 z-loss 的联合损失定义为：

$$
\mathcal{L}(\mathbf{z}, y) = -\log \frac{\exp(z_y)}{Z} + \lambda_z (\log Z)^2, \qquad Z = \sum_{v=1}^{V} \exp(z_v)
$$

1. 推导损失 $\mathcal{L}(\mathbf{z}, y)$ 对第 $v$ 维 Logit $z_v$ 的梯度 $\frac{\partial \mathcal{L}}{\partial z_v}$，并证明 $\sum_{v=1}^V \frac{\partial \mathcal{L}}{\partial z_v}$ 不再恒等于 $0$（对比纯交叉熵），从而解释其如何消除“Logit 漂移（Logit Drift）”。
2. 设某 $512 \times 512$ 图像输入 Chameleon VQ-VAE，编码为 $32 \times 32$ 网格的离散码字索引（码本 $K = 8{,}192$）。对比一张连续存储的 BF16 ViT 网格特征（假设如 SigLIP 保留 $27\times 27$ 网格，每向量 $d = 1152$ 维 BF16 浮点），计算二者的总比特容量差异，并解释为什么离散化会显著削弱 OCR 任务性能。

---

**完整推导与解答**：

1. **z-loss 梯度推导与漂移抑制机理**：
   设归一化概率分布为 $p_v = \frac{\exp(z_v)}{Z}$。
   首先计算 $\log Z$ 对 $z_v$ 的偏导数：
   $$\frac{\partial \log Z}{\partial z_v} = \frac{1}{Z} \exp(z_v) = p_v$$
   交叉熵部分 $\mathcal{L}_{\text{CE}} = -z_y + \log Z$ 的梯度为：
   $$\frac{\partial \mathcal{L}_{\text{CE}}}{\partial z_v} = p_v - \mathbb{I}[v = y]$$
   对所有 $v$ 求和：$\sum_{v=1}^V (p_v - \mathbb{I}[v = y]) = 1 - 1 = 0$。这正是纯交叉熵具备全局平移自由度（梯度向量与全 1 向量 $\mathbf{1}$ 正交，$\mathbf{1}^\top \nabla_{\mathbf{z}}\mathcal{L}_{\text{CE}} = 0$）的数学根源——优化器无法感知所有 Logits 同时加上一个常数偏移 $c$！

   加入 z-loss 项 $\mathcal{L}_z = \lambda_z (\log Z)^2$ 后，求导得：
   $$\frac{\partial \mathcal{L}_z}{\partial z_v} = 2\lambda_z (\log Z) \cdot \frac{\partial \log Z}{\partial z_v} = 2\lambda_z (\log Z) p_v$$
   因此联合梯度的完整表达式为：
   $$\frac{\partial \mathcal{L}}{\partial z_v} = \left(1 + 2\lambda_z \log Z\right) p_v - \mathbb{I}[v = y]$$
   对全词表求和：
   $$\sum_{v=1}^{V} \frac{\partial \mathcal{L}}{\partial z_v} = 2\lambda_z \log Z \sum_{v=1}^V p_v = 2\lambda_z \log Z$$
   **物理意义**：
   - 当混合模态训练导致某模态输出 Logits 整体正向漂移（$Z \gg 1 \implies \log Z > 0$）时，全词表梯度之和为正，优化器将沿负梯度方向统一拉低全部 Logits，直至 $\log Z \to 0$；
   - 当整体负向漂移（$\log Z < 0$）时，梯度之和为负，优化器统一抬升 Logits。z-loss 犹如给配分函数 $\log Z$ 装上了一根弹簧，精确锚定数值尺度以防止 BF16 溢出。

2. **比特容量对比与 OCR 性能解释**：
   - **Chameleon 离散 VQ-VAE 表征**：每个空间位置只能从 $K = 8{,}192 = 2^{13}$ 个固定原型向量中挑 1 个，携带信息量严格受限于 $\log_2 K = 13\text{ bits/token}$。总信息容量为：
     $$1{,}024 \times 13\text{ bits} = 13{,}312\text{ bits} \approx \mathbf{1.66\text{ KB}}$$
   - **连续 ViT 网格表征（SigLIP 级别）**：$27 \times 27 = 729$ 个连续向量，每个向量 $1152$ 维 BF16（$16\text{ bits/dim}$），总表征比特容量为：
     $$729 \times 1152 \times 16\text{ bits} = 13{,}436{,}928\text{ bits} \approx \mathbf{1.68\text{ MB}}$$
   - **差异与后果**：连续特征的信道表征容量比 VQ-VAE 离散索引高出约 **$1{,}000\times$**（即便考虑连续浮点的有效信息冗余，也至少高出两个数量级）。在密集 OCR 场景下，一个 $16 \times 16$ 像素的 VQ Patch 里可能同时包含好几个微小的字母笔画、标点符号与背景纹理；$8{,}192$ 个固定视觉码字根本无法覆盖所有可能的字符组合变体，量化过程只能保留大致的对比度与笔触轮廓而抹掉具体字符形状，导致模型从源头上就丢失了识别精细文字所需的高频视觉证据。
{% enddetails %}
