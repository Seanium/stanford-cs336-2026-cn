本讲（*Multimodal Models*，Percy Liang，对应 `lecture_17.py`）将 CS336 前十六讲搭建的纯文本大语言模型全栈——BPE 分词（[L01](../lec01-overview-tokenization/)）、算力与显存账本（[L02](../lec02-pytorch-accounting/)）、RoPE/QK-Norm（[L03](../lec03-architectures/)）、GQA/MoE（[L04](../lec04-attention-moe/)）、分布式通信并行（[L07](../lec07-parallelism-collectives/)–[L08](../lec08-parallelism-3d/)）、推理 KV Cache（[L10](../lec10-inference/)）及后训练对齐（[L15](../lec15-post-training-sft-rlhf/)–[L16](../lec16-rlvr-grpo/)）——正式推向物理世界的终极接口：**多模态与全模态（Omni）基础模型**。

此前所有课程聚焦于 $\text{text} \Rightarrow \text{text}$ 的单模态自回归映射，而真实世界的数据天然由图像、视频、音频与文本交织构成。全模态模型的终极目标是支持**任意模态组合输入（理解，Understanding）**与**任意模态组合输出（生成，Generation）**。立足当前硬件与算法基座，Transformer 在大规模扩展上具备压倒性优势，而 Transformer 只处理一维序列上的 **Token**（离散符号或连续语义向量）。因此，多模态系统的核心命题归结为：**如何把高维、连续、空间冗余且变长的非文本物理信号高效转化为 Token（输入理解），以及如何把 Token 逆映射回高保真非文本信号（输出生成）**。

![多模态世界全景图：视觉、文本、音频与跨模态交互场景](/assets/images/multimodality.png)

<div class="intuition-box">

<div class="box-label">本讲系统坐标与四大工程矛盾（lecture_17.py）</div>

相比 [L01 字节级 BPE 文本分词](../lec01-overview-tokenization/)，非文本模态的 Token 化没有天然的离散词表边界，直接触发四类底层系统瓶颈：

1. **大规模图文对比的通信与显存墙**：CLIP 全局 Softmax 损失将 $B \times B$ 相似度矩阵在分母上强耦合，引发全局 `AllGather` 与 $O(B^2/P)$ 显存墙；**SigLIP** 改写为逐对二分类 Sigmoid 损失并配合分块环形交换，将单卡峰值显存压降 $P$ 倍；
2. **高分辨率视觉 Token 爆炸与 KV Cache 墙**：固定尺寸裁剪（`336×336`）会彻底摧毁 OCR 与小目标细节，而朴素动态分辨率又会引爆 LLM 端的 $O(S_{\text{vis}}^2)$ Prefill 注意力算力与线性 KV Cache 显存；**LLaVA-OneVision AnyRes** 与 **Qwen2-VL/Qwen3-VL 原生动态分辨率 + $2\times 2$ 空间合并**给出了系统级折中；
3. **三维时空位置编码频谱失衡与长视频梯度垄断**：将 $(T, H, W)$ 压入 1D 注意力核时，分块式 **M-RoPE** 会剥夺空间轴或时间轴的长程低频通道；**Qwen3-VL** 通过**交错式 M-RoPE**、**DeepStack 多层注入**与**平方根归一化逐 Token 损失**解决跨尺度失衡；
4. **理解与生成的表征剪刀差及训练稳定性危机**：**Chameleon** 使用 **VQ-VAE** 将图像离散化以实现统一自回归生成，却付出 $472.6\times$ 有损比特压缩代价，并因文本低熵与图像高熵的统计冲突触发激活范数增长与 Logit 漂移，必须依赖 **QK-Norm + z-loss** 稳态套件。

</div>

围绕“如何把视觉信号接入 Transformer 主干”，工业界演化出两大核心范式——**晚期融合适配器（Late-Fusion Adapter MLLM）**与**早期融合原生全模态（Early-Fusion Native Omni）**，其完整张量数据流对比如下：

```text
╔══════════════════════════════════════════════════════════════════════════════════════════╗
║ 范式 A：晚期融合适配器架构 (LLaVA / LLaVA-OneVision / Qwen2-VL / Qwen3-VL) —— 理解 SOTA    ║
╠══════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                          ║
║  [任意分辨率图像/视频帧] ──(AnyRes 切片 或 原生动态 Patchify 14×14)──> [CLIP / SigLIP ViT]  ║
║                                                                          │               ║
║                                                             连续网格特征 [N_p, d_vit]     ║
║                                                                          ▼               ║
║                                                    [线性投影 / 2层 MLP / 2×2 Merger / DeepStack] ║
║                                                           (序列压缩 4×, 维度映射至 d_model) ║
║                                                                          │               ║
║  [文本 Token ID] ──> [Embedding 表] ───────────────────────────────┐      ▼               ║
║                                                                   [交错拼接 + 3D M-RoPE]  ║
║                                                                          │               ║
║                                                                          ▼               ║
║                                                          [LLM Decoder (Qwen2 / Qwen3)]   ║
║                                                                          │               ║
║                                                                          ▼               ║
║                                                          仅在文本位置计算 CE Loss / 生成  ║
║  [优势] 保留连续高频视觉特征，OCR 与推理精度极高     [局限] 无法原生出图（需外接扩散生成头）  ║
╚══════════════════════════════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════════════════════════════╗
║ 范式 B：早期融合原生全模态架构 (Chameleon 离散自回归 vs Transfusion 连续扩散混合)          ║
╠══════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                          ║
║  [图像 512×512] ──> [VQ-VAE 编码器 + 码本 E ∈ R^(8192×D)] ──> 1024 个离散视觉 Token ID    ║
║  [文本字节流]   ──> [联合 BPE 分词器 (V = 65,536)]        ──> 离散文本 Token ID           ║
║                                                                          │               ║
║                                                                          ▼               ║
║                                               [统一词表 Embedding + 共享 Transformer 主干] ║
║                                                (必须开启 QK-Norm + z-loss 抑制 Logit 漂移) ║
║                                                                          │               ║
║                                                                          ▼               ║
║                                               [统一 LM Head Softmax] ──> 文本 ID / 图像 ID ║
║                                                                                  │       ║
║                                                                                  ▼       ║
║                                                                       [VQ-VAE 解码器还原像素] ║
║  [优势] 统一交错理解与生成      [代价] 离散化损失高频细节      [演进] 文本 CE + 图像连续扩散 Head ║
╚══════════════════════════════════════════════════════════════════════════════════════════╝
```

---

## 1. 视觉对比编码器：CLIP 全局 Softmax 与 SigLIP 环形解耦

在将图像接入大语言模型之前，首要工程问题是：**如何利用互联网上十亿级弱监督 `(image, caption)` 配对数据，而非昂贵的人工类别标注（如 ImageNet 1000 类），预训练出开放世界的高质量视觉编码器？**

### 1.1 CLIP：双塔对比学习、架构规格与计算效率消融

**CLIP**（Contrastive Language-Image Pretraining，[arXiv:2103.00020](https://arxiv.org/abs/2103.00020)）证明了自然语言监督本身就是极强的视觉表征学习信号。

![CLIP 对比预训练与零样本分类流程：联合训练图像与文本双编码器，并在推理时通过文本提示完成零样本分类](/assets/images/clip.png)

- **核心训练方法**：每次采样一个包含 $n$ 对 `(image, text)` 的超大 Mini-Batch（例如 $n = 32{,}768$），分别经图像编码器与文本编码器编码并投影到统一 L2 归一化空间；对每张图像要求其与配对文本的余弦相似度高于其余 $n-1$ 条文本，同时对每条文本对称地要求其与配对图像的相似度高于其余 $n-1$ 张图像。
- **数据集构建（WIT-400M 与开源复现）**：OpenAI 构造了 **50 万条查询词（Queries）**，每条查询词收集约 **2 万对** `(image, text)`，清洗出 **4 亿（400M）** 图文对（该数据集未开源）。后续开源社区在 [OpenCLIP](https://arxiv.org/abs/2212.07143) 中基于 **LAION-5B** 成功复现了 CLIP（注：LAION-5B 本身也借助早期 CLIP 相似度进行了数据清洗过滤）。
- **图像预处理流水线**（见官方实现 [`clip/clip.py#L79`](https://github.com/openai/CLIP/blob/main/clip/clip.py#L79)）：互联网原始图像具有任意宽高比 $W \times H$；CLIP 先用**双三次插值**（Bicubic Interpolation）将短边缩放到 **336 像素**，再执行**中心裁剪**（Center Crop）截去两侧边缘，强制得到 $336 \times 336$ 正方形输入。
- **双塔架构配置**：
  - **视觉编码器**：实验对比了改进版 ResNet-50 与 [Vision Transformer (ViT)](https://arxiv.org/pdf/2010.11929)。ViT 将图像切分为固定大小 Patch 线性投影后叠加位置编码输入标准 Transformer Encoder，并在输出端采用**注意力池化（Attention Pooling）**——以全局特征均值作为 Query 执行单层 QKV 注意力汇聚。最优模型为 **`ViT-L/14@336px`**（Large 规模、$14\times 14$ Patch、3 个 RGB 通道、$336\times 336$ 输入分辨率，对应 $(336/14)^2 = 576$ 个空间 Patch Token）。
  - **文本编码器**：采用 **GPT-2 架构 Transformer**（63M 参数、12 层），输入序列格式为 `[BOS] ... [EOS]`，取最高层 `[EOS]` 位置的激活向量作为整段文本表征。

![Vision Transformer (ViT) 架构图：图像切块线性投影、位置编码叠加与标准 Transformer 编码器](/assets/images/vit.png)

以下是讲义幻灯片给出的 CLIP 核心训练伪代码（保留原始张量维度标注与对称损失结构）：

```python
# image_encoder - ResNet or Vision Transformer
# text_encoder  - CBOW or Text Transformer
# I[n, h, w, c] - minibatch of aligned images
# T[n, l]       - minibatch of aligned texts
# W_i[d_i, d_e] - learned proj of image to embed
# W_t[d_t, d_e] - learned proj of text to embed
# t             - learned temperature parameter

# extract feature representations of each modality
I_f = image_encoder(I)  # [n, d_i]
T_f = text_encoder(T)   # [n, d_t]

# joint multimodal embedding [n, d_e]
I_e = l2_normalize(np.dot(I_f, W_i), axis=1)
T_e = l2_normalize(np.dot(T_f, W_t), axis=1)

# scaled pairwise cosine similarities [n, n]
logits = np.dot(I_e, T_e.T) * np.exp(t)

# symmetric loss function
labels = np.arange(n)
loss_i = cross_entropy_loss(logits, labels, axis=0)
loss_t = cross_entropy_loss(logits, labels, axis=1)
loss   = (loss_i + loss_t) / 2
```

![CLIP 核心训练逻辑伪代码：特征提取、L2 归一化投影、缩放余弦相似度矩阵与对称交叉熵损失](/assets/images/clip-code.png)

- **核心实验结论与计算效率消融**：
  - **零样本突破**：在 ImageNet 分类基准上，**零样本 CLIP 的准确率直接超越了在 120 万张 ImageNet 标注图像上全监督训练的 ResNet-50**。
  - **为什么对比排序远比直接预测文本高效**：若直接看图自回归预测文本描述（Transformer LM），模型必须耗费大量算力去拟合标题中与视觉无关的措辞细节与语法噪声；若改用词袋预测（Bag of Words Prediction），效率提升 $3\times$；而改用 CLIP 对比排序（Bag of Words Contrastive），计算效率在词袋预测基础上再提升 $4\times$，相比直接自回归文本预测累计快约 **12 倍**。

![CLIP 计算效率消融实验：对比目标在零样本 ImageNet 准确率上显著快于词袋预测与直接自回归文本预测](/assets/images/clip-efficiency.png)

<div class="formula-card">

<div class="box-label">展开推导 · CLIP 对称 InfoNCE 梯度与分布式全局耦合瓶颈</div>

设第 $i$ 个样本的 L2 归一化图像嵌入与文本嵌入分别为 $\mathbf{u}_i, \mathbf{v}_i \in \mathbb{R}^{d_e}$（$\|\mathbf{u}_i\|_2 = \|\mathbf{v}_i\|_2 = 1$），可学习温度参数为 $\tau^{-1} = e^t$，全局相似度矩阵 $S \in \mathbb{R}^{B \times B}$ 为：

$$
S_{ij} = e^t \, \mathbf{u}_i^\top \mathbf{v}_j
$$

定义图像到文本的按行 Softmax 概率 $p_{ij}^{(I\to T)}$ 与文本到图像的按列 Softmax 概率 $p_{ij}^{(T\to I)}$：

$$
p_{ij}^{(I\to T)} = \frac{\exp(S_{ij})}{Z_i^{(I)}}, \quad Z_i^{(I)} = \sum_{k=1}^{B} \exp(S_{ik}); \qquad
p_{ij}^{(T\to I)} = \frac{\exp(S_{ij})}{Z_j^{(T)}}, \quad Z_j^{(T)} = \sum_{k=1}^{B} \exp(S_{kj})
$$

则对称 InfoNCE 损失函数写作：

$$
\mathcal{L}_{\text{CLIP}} = -\frac{1}{2B} \sum_{i=1}^{B} \left[ \left(S_{ii} - \log Z_i^{(I)}\right) + \left(S_{ii} - \log Z_i^{(T)}\right) \right]
$$

对相似度矩阵元素 $S_{ij}$ 求偏导，利用 $\frac{\partial \log Z_i^{(I)}}{\partial S_{ij}} = p_{ij}^{(I\to T)}$ 和 $\frac{\partial \log Z_j^{(T)}}{\partial S_{ij}} = p_{ij}^{(T\to I)}$：

$$
\frac{\partial \mathcal{L}_{\text{CLIP}}}{\partial S_{ij}} = \frac{1}{2B}\left(p_{ij}^{(I\to T)} + p_{ij}^{(T\to I)} - 2\delta_{ij}\right)
$$

进一步由链式法则给出第 $i$ 个图像嵌入 $\mathbf{u}_i$ 的梯度：

$$
\frac{\partial \mathcal{L}_{\text{CLIP}}}{\partial \mathbf{u}_i} = \frac{e^t}{2B} \sum_{j=1}^{B} \left(p_{ij}^{(I\to T)} + p_{ij}^{(T\to I)} - 2\delta_{ij}\right) \mathbf{v}_j
$$

**分布式系统瓶颈诊断**：在 $P$ 张加速卡做数据并行（每卡本地样本数 $m = B/P$）时，配分函数 $Z_i^{(I)}$ 与 $Z_j^{(T)}$ 分别对**整行**与**整列**求和。这强迫系统必须：
1. 在前向阶段通过全局 `AllGather` 收集全部 $P$ 张卡的嵌入（每卡通信缓冲区 $O(B \cdot d_e)$）；
2. 在每张卡上物化至少 $m \times B$ 的全局行切分 Logit 与概率张量（显存 $O(B^2/P)$），无法在算完局部块后立即释放；
3. 在反向阶段同时依赖按行归一化的 $p_{ij}^{(I\to T)}$ 与跨卡按列归一化的 $p_{ij}^{(T\to I)}$，引入额外全局同步屏障。

</div>

**CLIP 的三点结构局限**：其学到的表征主要捕获弱监督文本对应的**高层全局语义**；中心裁剪 + 低分辨率 + 全局池化均面向图像分类而设计，对**细粒度空间定位与密集 OCR** 不友好；且工程上强依赖超大 Batch Size 与全批次 Softmax 同步。

---

### 1.2 SigLIP：逐对 Sigmoid 解耦、最优初始偏置与环形分块并行

**SigLIP**（Sigmoid Loss for Language Image Pre-Training，[arXiv:2303.15343](https://arxiv.org/abs/2303.15343)）从损失函数根部拆除了全局 Softmax 分母：

- **目标函数范式转换**：CLIP 在批次内做“$B$ 选 1”的**多分类任务**；SigLIP 将其改写为 $B^2$ 个彼此独立的**逐对二分类任务（Pairwise Binary Classification）**——给定任意 `(image_i, text_j)`，直接判别二者是否匹配（Aligned or not）。
- **Algorithm 1 伪代码**（保留讲义原版实现）：

```python
# img_emb    : image model embedding [n, dim]
# txt_emb    : text model embedding [n, dim]
# t_prime, b : learnable temperature and bias
# n          : mini-batch size

t = exp(t_prime)
zimg = l2_normalize(img_emb)
ztxt = l2_normalize(txt_emb)
logits = dot(zimg, ztxt.T) * t + b
labels = 2 * eye(n) - ones(n)  # -1 with diagonal 1
l = -sum(log_sigmoid(labels * logits)) / n
```

![SigLIP Algorithm 1 伪代码：引入可学习温度与偏置项，采用逐元素 log_sigmoid 计算成对二分类损失](/assets/images/siglip-code.png)

- **WebLI 数据集**（见 [PaLI](https://arxiv.org/pdf/2209.06794)）：包含 $O(10^9)$（十亿量级）互联网爬取图文对，使用**自动 OCR 提取图像内部文字**，仅保留质量最高的 **10%** 子集，原生覆盖 **100 种语言**。
- **训练效率实测跃迁**：
  - **CLIP**：在 **256 颗 TPUv3** 上训练 **10 天**；
  - **SigLIP**：仅在 **32 颗 TPUv4** 上训练 **5 天**即可达成更优效果（注：单颗 TPUv4 峰值约 275 TFLOPS、TPUv3 约 123 TFLOPS，32 颗 TPUv4 的集群总算力约 $8.8\text{ PFLOPS}$，远低于 256 颗 TPUv3 的 $31.5\text{ PFLOPS}$；算力更低、时长减半仍反超，充分证明了损失解耦与 WebLI 过滤的复合威力）。
- **Batch Size 解耦效应**：在 **$< 16\text{K}$ 的中小批次**区间 SigLIP 显著超越 CLIP；架构上最高可扩展至 **1M Batch Size**，但实验表明 **32K** 已接近性能饱和点。

<div class="formula-card">

<div class="box-label">展开推导 · SigLIP 损失梯度与负偏置初始化 $b_0 \approx -10$ 的必然性</div>

设配对标签 $y_{ij} = +1$（$i=j$）或 $-1$（$i \neq j$），逐对 Logit 为 $z_{ij} = e^{t'}\mathbf{u}_i^\top \mathbf{v}_j + b$，则 SigLIP 损失函数为：

$$
\mathcal{L}_{\text{SigLIP}} = -\frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B} \log \sigma(y_{ij} z_{ij}) = \frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B} \log\!\left(1 + \exp(-y_{ij} z_{ij})\right)
$$

利用 $\frac{d}{dx}\log\sigma(x) = 1 - \sigma(x) = \sigma(-x)$，损失对 $z_{ij}$ 的偏导数完全局部化：

$$
\frac{\partial \mathcal{L}_{\text{SigLIP}}}{\partial z_{ij}} = -\frac{y_{ij}}{B}\,\sigma(-y_{ij} z_{ij}) = \begin{cases}
-\frac{1}{B}\big(1 - \sigma(z_{ii})\big), & i = j \text{ (正样本)} \\[4pt]
+\frac{1}{B}\,\sigma(z_{ij}), & i \neq j \text{ (负样本)}
\end{cases}
$$

**为什么必须把偏置初始化为大负数（如 $b_0 = -10$）？**
训练伊始，随机初始化的双塔满足 $\mathbf{u}_i^\top \mathbf{v}_j \approx 0$，于是所有样本对的 Logit 近似等于常数 $b$。一个 Batch 中有 $B$ 个正样本对与 $B(B-1)$ 个负样本对，总损失关于 $b$ 的导数为：

$$
\frac{\partial \mathcal{L}_{\text{SigLIP}}}{\partial b} \approx -\big(1 - \sigma(b)\big) + (B-1)\sigma(b) = B\,\sigma(b) - 1
$$

- 若初始化 $b_0 = 0$（即 $\sigma(0) = 0.5$），当 $B = 32{,}768$ 时初始梯度高达 $\frac{\partial \mathcal{L}}{\partial b} \approx 16{,}383$，海量负样本会在前几步用巨大的负梯度把模型特征全部推向塌缩！
- 令上式等于 $0$ 解得**精确零偏置平衡点**：

$$
\sigma(b^*) = \frac{1}{B} \quad \Longrightarrow \quad b^* = -\ln(B - 1)
$$

代入 $B = 32{,}768$ 得 $b^* = -\ln(32767) \approx \mathbf{-10.40}$——这正是 SigLIP 论文默认初始化 $b_0 = -10$（以及 $t'_0 = \ln 10$）的精确数学来源。

</div>

#### 分布式系统级红利：分块环形交换（Chunked Ring Exchange）

因为 $\mathcal{L}_{\text{SigLIP}}$ 彻底消除了分母 $\sum_j \exp(\cdot)$ 耦合，在 $P$ 台设备（每台仅持本地 $m = B/P$ 个样本的嵌入 $(\mathbf{U}_r, \mathbf{V}_r) \in \mathbb{R}^{m\times d_e}$）上可执行完全流水的**分块环形并行**：

![SigLIP 分布式分块环形并行机制：每张卡仅保留 m×m 局部相似度块，经 P-1 次环形替换文本嵌入块即可累积 100% 负样本梯度](/assets/images/siglip-parallelism.png)

1. **Step $0$（本地对角块）**：设备 $r$ 计算本地相似度子块 $\mathbf{U}_r \mathbf{V}_r^\top \in \mathbb{R}^{m \times m}$（对角线 $+1$、非对角 $-1$），当场计算标量损失与局部梯度并**立即释放 $m \times m$ 临时张量**；
2. **Step $k = 1 \dots P-1$（异步环移）**：设备 $r$ 通过点对点 `Send/Recv`（或 `ppermute`）将当前持有的文本块发给环中下一台设备，同时接收上一台设备传入的文本块 $\mathbf{V}_{\text{recv}}$；计算纯负样本块 $\mathbf{U}_r \mathbf{V}_{\text{recv}}^\top$（全 $-1$ 标签），累加梯度后立刻释放临时块；
3. **计算通信重叠**：点对点环移与本地 $m \times m$ 矩阵乘及反向传播天然形成双缓冲流水线，全局仅需在末尾做一次标量损失求和。

| 对比维度 | CLIP (Symmetric InfoNCE Softmax) | SigLIP (Pairwise Sigmoid Loss) |
| :--- | :--- | :--- |
| **损失数学结构** | 耦合分母 $\log \sum_{j=1}^B e^{S_{ij}}$，批次内 $B$ 选 1 多分类 | 完全可加 $\sum_i \sum_j \log\sigma(y_{ij} z_{ij})$，独立二分类 |
| **单卡峰值 Logit 显存** | $O(B^2 / P)$（行切分完整前向与概率激活图） | $O((B/P)^2)$（仅驻留单块 $m \times m$，下降 **$P$ 倍**） |
| **集合通信原语** | 全局阻塞 `AllGather` + 反向跨卡同步 | 环形点对点 `Send/Recv`，与本地计算流水线重叠 |
| **初始偏置需求** | 无需偏置（Softmax 天然平移不变） | 必须负偏置初始化 $b_0 \approx -\ln(B-1) \approx -10$ |
| **中小批次表现** | $< 16\text{K}$ 时负样本不足，准确率明显下滑 | $< 16\text{K}$ 显著优于 CLIP；最高可扩至 $1\text{M}$，$32\text{K}$ 足够 |
| **实测硬件效率** | 256 × TPUv3 训练 10 天 | 32 × TPUv4 训练 5 天即超越 |

---

## 2. 视觉注入大语言模型：LLaVA 与 LLaVA-OneVision

拥有 CLIP / SigLIP 视觉编码器后，下一个核心工程问题是：**如何以最低架构改造成本，把连续视觉网格特征注入已预训练完成的纯文本 LLM？**

### 2.1 LLaVA：极简线性投影与 GPT-4 合成视觉指令

**LLaVA**（Large Language and Vision Assistant，[arXiv:2304.08485](https://arxiv.org/abs/2304.08485)）确立了现代视觉语言模型（VLM）的极简三件套范式：

- **视觉编码器**：CLIP（`ViT-L/14`）。
- **文本解码器**：[Vicuna](https://www.lmsys.org/blog/2023-03-30-vicuna/)（基于 ShareGPT 对话微调的 LLaMA 模型）。
- **数据合成流水线（158K 指令样本）**：当时缺乏高质量多模态对话数据；LLaVA 利用 **MS COCO** 中现成的人工标注（Mechanical Turk 描述 + 物体边界框坐标），将这些纯文本视觉元数据作为上下文 Prompt 输入**纯文本 GPT-4**，生成多轮对话、细节描述与复杂推理问答，再与原图重新配对，构建出 **158K** 条视觉指令微调样本。

![LLaVA 数据合成流水线：以 MS COCO 图像描述与目标框作为提示，利用纯文本 GPT-4 合成对话、细节描述与复杂推理三类指令数据](/assets/images/llava-gen.png)

- **极简映射架构**：相较于同期引入门控交叉注意力的 Flamingo 或引入查询重采样器的 Q-Former，LLaVA 仅用**单层可训练线性投影矩阵 $\mathbf{W}$** 将 ViT 网格特征 $\mathbf{Z}_v$ 映射到语言模型词嵌入空间 $\mathbf{H}_v = \mathbf{W}\mathbf{Z}_v$，随后直接与文本指令嵌入 $\mathbf{H}_q$ 拼接送入 LLM $f_\phi$。

![LLaVA 模型架构：图像经 CLIP 视觉编码器提取网格特征，仅通过线性矩阵 W 投影至语言模型嵌入空间并与文本指令拼接](/assets/images/llava-architecture.png)

- **两阶段训练策略**：
  1. **Stage 1（特征对齐）**：冻结视觉编码器与语言模型参数，**仅训练投影矩阵 $\mathbf{W}$**，让视觉特征对齐到文本词嵌入分布；
  2. **Stage 2（端到端指令微调）**：继续冻结视觉编码器，**联合微调投影矩阵 $\mathbf{W}$ 与语言模型 $f_\phi$**。

![LLaVA 对话示例：模型对图像视觉细节进行理解并完成多轮幽默推理问答](/assets/images/llava-example.png)

---

### 2.2 LLaVA-OneVision：AnyRes 高分辨率切片、三模态预算均衡与跨模态迁移

**LLaVA-OneVision**（[arXiv:2408.03326](https://arxiv.org/pdf/2408.03326)）承接 LLaVA 1.5 与 LLaVA-NeXT，首次用一套高度统一的配方打通了**单图、多图与视频**（Single Image / Multi-Image / Video）三大场景。

![LLaVA-OneVision 统一架构：SigLIP 视觉编码器 + 2 层 MLP 投影器 + Qwen-2 解码器，统一接入单图、多图与视频输入](/assets/images/llava-onevision.png)

- **三大组件全面升级**：
  - **视觉编码器**：升级为 **SigLIP**（抽取**最后一层 Transformer 前后**的网格特征，保留更丰富的空间细节与高层语义）；
  - **文本解码器**：升级为 **Qwen-2 72B**；
  - **投影器**：由单层线性层升级为 **2 层 MLP**。
- **高分辨率数据预处理——AnyRes 切片与双线性插值降采样**：
  - **痛点**：CLIP 将图像缩放并中心裁剪为 $336\times 336$，会严重丢失文档 OCR、表格数字与小目标信息。
  - **AnyRes 方案**（最早提出于 LLaVA 1.5 / [Improved LLaVA](https://static.hliu.cc/files/llava/improved_llava.pdf)）：按原图长宽比将图像切分为 $a \times b$ 个与视觉编码器原生分辨率匹配的局部切片（SigLIP 为 $384 \times 384$，每片生成 $\lfloor 384/14 \rfloor^2 = 27^2 = \mathbf{729}$ 个 Token），同时保留 1 张全局缩略图（Base Image），分别经 SigLIP 编码后拼接。
  - **Token 上限控制**：当原图分辨率极大导致总切片数超出预算（如高于 $3\times 3$ 网格）时，在空间特征网格上使用**双线性插值**（Bilinear Interpolation）进行降采样，将单图 Token 上限严格锁死在 $(1 + 9)\times 729 = \mathbf{7{,}290}$ Tokens。

![LLaVA-OneVision AnyRes 与双线性插值降采样流程：组合全局缩略图与高分辨率局部切片，并通过空间插值控制视觉 Token 预算上限](/assets/images/llava-onevision-anyres.png)

- **三模态序列长度均衡（Modality Length Balancing）**：核心系统工程原则是让单图、多图、视频三种输入产生的视觉 Token 总长度落在同一量级（$6\text{K}\text{–}9\text{K}$），防止任一模态在联合训练中垄断上下文与梯度：

| 输入模态 | 分辨率与空间池化策略 | 单单元 Token 数 | 视觉序列长度预算上限 |
| :--- | :--- | :--- | :--- |
| **单图 (Single Image)** | AnyRes 高分辨率切分（全局图 + $a \times b$ 局部切片 + 双线性下采样上限） | $729$ / 切片 | $(1 + 9) \times 729 = \mathbf{7{,}290}$ |
| **多图 (Multi-Image)** | 每张图仅取基础分辨率（不再做 AnyRes 局部切分） | $729$ / 图 | $12 \times 729 = \mathbf{8{,}748}$ |
| **视频 (Video)** | 均匀帧采样 + 每帧空间池化至低分辨率 | $196$ / 帧 | $32 \times 196 = \mathbf{6{,}272}$ |

![LLaVA-OneVision 三模态 Token 配比策略：单图高精切分、多图基础分辨率与视频低分辨率帧池化实现序列长度均衡](/assets/images/llava-onevision-modalities.png)

- **数据哲学与由易到难（Easier to Harder）课程训练**：
  - 数据构建坚持**质量重于数量（Quality over Quantity）**，投入了大量精力策划并合成文档 OCR、图表推理、数学、代码、多图对比与多源视频理解数据（覆盖单图与多图/视频两大数据池）。
  - 训练调度严格按分辨率与任务复杂度递增展开：
    - **Stage-1（图文对齐）**：$384$ 基础分辨率（729 Tokens），558K LCS 数据，仅训练 2 层 MLP Projector（$\text{LR}=1\times 10^{-3}$）；
    - **Stage-1.5（高质量知识学习）**：解锁最高 $384\times \{2\times 2, 1\times 3, 3\times 1\}$（上限 $729\times 5$），在 4M 高质量图像知识数据上**全模型解冻**（ViT $\text{LR}=2\times 10^{-6}$，Projector & LLM $\text{LR}=1\times 10^{-5}$）；
    - **Stage-2（视觉指令微调）**：先在 3.2M 单图数据上将 AnyRes 拉满至上限 $729\times 10$，再在 1.6M OneVision 多图与视频混合集上全模型联合微调。

![LLaVA-OneVision 三阶段训练配方总表：展示 Stage-1、Stage-1.5 与 Stage-2 的分辨率上限、数据量、可训练参数与学习率配置](/assets/images/llava-onevision-training.png)

- **跨模态能力涌现与零样本迁移（Task Transfer）**：高质量联合训练产生了三类极具工程价值的跨模态迁移现象：
  1. **单图图表 $\to$ 多图对比**：仅靠单图上的示意图与图表数据训练，即可泛化至跨多图的综合对比推理；
  2. **单图 OCR + 多图关系 $\to$ GUI 智能体**：单图密集文字识别叠加多图间状态差分推理，自然涌现图形界面（GUI）Agent 操控能力；
  3. **单图视觉提示（红圈） $\to$ 视频指代**：在单图上学会识别用户画圈标注（Visual Prompting）后，直接泛化至视频帧序列中的目标指代与事件跟踪。

![跨模态迁移示例 1：从单图图表与示意图理解泛化至多图对比分析](/assets/images/llava-onevision-transfer-s1.png)

![跨模态迁移示例 2：单图 OCR 与多图状态关系推理结合迁移至 GUI Agent 任务](/assets/images/llava-onevision-transfer-s2.png)

![跨模态迁移示例 3：单图画圈视觉提示能力直接泛化至视频目标指代理解](/assets/images/llava-onevision-transfer-s8.png)

> **LLaVA-OneVision 工程启示**：确定了 `Vision Encoder + Projector + LLM` 的标准 VLM 模板，同时证明了**绝大部分性能壁垒来自高质量、任务特异性的合成数据工程**（并且项目开源了权重与完整数据配方）。

在 Stage-1.5 与 Stage-2 全模型解冻训练 72B 解码器（如 Qwen-2 72B）时，单张 80GB H100 远无法装下完整混合精度静态状态，同时每条样本还携带长达 $7{,}290\text{–}8{,}748$ 的视觉 Token 激活图。下方交互组件可直接核算 [L07 ZeRO/FSDP 切分](../lec07-parallelism-collectives/)如何为高分辨率视觉激活腾出 HBM 空间：

<div class="interactive-widget" data-widget="cs336-parallel-mem"></div>

> **动手观察建议**：将模型参数量 $\Psi$ 拖动至 `70 B`（近似 LLaVA-OneVision 72B 解码器）、数据并行度 $N_d$ 设为 `64 卡`：DDP 静态显存高达 `1120.0 GB` 完全无法装载，而 **ZeRO-3 / FSDP 将单卡静态显存压至 `17.5 GB`**（仅付出 $1.5\times$ 通信代价），从而为 80GB H100 留出超过 `60 GB` 的 HBM 空间容纳高分辨率 AnyRes 视觉激活与大 Batch 梯度。

---

## 3. 原生动态分辨率与三维旋转位置编码：Qwen-VL 架构三代演进

尽管 AnyRes 通过固定图块网格缓解了 CLIP 的低分辨率失真，但切分拼接仍会割裂跨块文字、对非标准长宽比引入大量冗余 Padding，且 1D 位置编码无法直接表达二维空间与时间帧拓扑。**Qwen-VL $\to$ Qwen2-VL $\to$ Qwen3-VL** 完整展现了现代多模态理解模型从“固定压缩器”迈向“原生动态分辨率 + 频谱均衡 3D 位置编码 + 跨层融合”的工程演进。

### 3.1 Qwen-VL：256 固定查询压缩器与结构化定位词元

**Qwen-VL**（[arXiv:2308.12966](https://arxiv.org/abs/2308.12966)）代表早期高压缩比适配器路线：

- **视觉编码器**：采用 [OpenCLIP](https://arxiv.org/abs/2212.07143) 的 **`ViT-bigG`**（$14\times 14$ Patch；注：讲义文本笔误写作 `ViT-bigC`，论文实为 `ViT-bigG`）。
- **适配器（Adaptor）**：单层**交叉注意力（Cross-Attention）**结构，融合 **2D 绝对位置编码**，使用 256 个可学习 Query 向量把任意视觉特征**强行压缩为固定长度 256 Tokens**，大幅降低 LLM 上下文负担。
- **结构化特殊词元**：引入 `<img>`（视觉起止边界）、`<box>`（归一化边界框坐标）与 `<ref>`（指代短语），统一建模视觉定位（Grounding）与 OCR。
- **三阶段训练流水线**：
  1. **Stage 1（弱监督对齐）**：大规模低质量低分辨率图文对；**冻结 LM**，仅训练 ViT + Cross-Attention Adaptor；
  2. **Stage 2（高分辨率多任务预训练）**：提升图像输入分辨率并引入高质量多任务与图文交错数据；**全参数放开训练**（ViT + Adaptor + LM）；
  3. **Stage 3（指令微调 SFT）**：多模态对话数据；**冻结 ViT**，训练 Adaptor + LM。

![Qwen-VL 三阶段训练流水线：Stage 1 冻 LM 对齐、Stage 2 全参高分辨率多任务训练、Stage 3 冻 ViT 指令微调](/assets/images/qwen-vl-stages.png)

![Qwen-VL 多模态能力展示：细粒度 OCR、边界框定位与多轮视觉问答示例](/assets/images/qwen-vl-examples.png)

---

### 3.2 Qwen2-VL：原生动态分辨率、$2\times 2$ 空间合并与 M-RoPE

固定 256 Token 的瓶颈在于无法承载超长网页截图、密集表格或长视频的精细信息。**Qwen2-VL**（[arXiv:2409.12191](https://arxiv.org/abs/2409.12191)）彻底抛弃固定分辨率切片与固定长度压缩，提出**原生动态分辨率**（Naive Dynamic Resolution）与 **M-RoPE**。

![Qwen2-VL 原生动态分辨率整体架构：任意长宽比的网页长图、单行公式条、风景照与长视频直接送入共享 ViT 生成变长视觉 Token 序列](/assets/images/qwen2-vl-architecture.png)

- **视觉编码器与权重初始化**：采用 **675M 参数 ViT**（初始化自高质量数据过滤模型 [DFN](https://arxiv.org/abs/2309.17425)，语言底座初始化自 Qwen2）。
- **原生动态分辨率 + $2\times 2$ 空间合并（Patch Merger）**：
  - 将任意分辨率的原图按比例微调至 $28$ 的整数倍，直接输入共享参数的 `ViT/14`（移除绝对位置编码，改用 2D-RoPE，配合 FlashAttention 变长序列打包 `cu_seqlens` 消除 Padding 浪费）；
  - 在 ViT 输出层用一个简单的 MLP 将空间相邻的 **$2\times 2 = 4$ 个 $14\times 14$ Patch 拼接压缩为 1 个视觉 Token**，使等效空间步长变为 $28\times 28$ 像素：

$$
S_{\text{vis}} = \left\lceil \frac{H}{28} \right\rceil \times \left\lceil \frac{W}{28} \right\rceil
$$

  - **讲义具体算例验证**：
    - 一张 $224 \times 224$ 图像经 `ViT/14` 切分为 $16\times 16 = 256$ 个 Patch，经 $2\times 2$ 压缩得到 $64$ 个视觉 Token，加上起止边界符（`<|vision_start|>`, `<|vision_end|>`）共 **66 个 Token**；
    - 一张 $W=1092, H=8204$ 的网页长截图无需任何变形裁剪，直接编码为 $\frac{8204}{28} \times \frac{1092}{28} = 293 \times 39 = \mathbf{11{,}427}$ 个视觉 Token。
  - **系统算力与显存红利**：相较于不做 $2\times 2$ 合并的原生 `ViT/14`（$45{,}708$ Tokens），序列长度缩小 $4\times$ 直接带来 **LLM 端 KV Cache 显存缩减 $4\times$**（回顾 [L10 KV Cache 公式](../lec10-inference/)：$\text{KV}_{\text{vis}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot S_{\text{vis}} \cdot 2\text{ B}$）以及 **Prefill 自注意力矩阵乘算力缩减 $4^2 = 16\times$**，同时因为合并发生在 ViT 完成全部局部与全局自注意力特征抽取之后，几乎无损保留了 $14\times 14$ 像素颗粒度的文字笔画语义。
- **视频处理**：按 **2 frames/sec (2 fps)** 均匀采样，使用 3D 卷积合并相邻 2 帧实现时间维 $2\times$ 压缩，单条视频总预算上限为 **16,384 Tokens**。
- **三阶段训练策略**（延续 Qwen-VL 节奏）：Stage 1 仅训练视觉编码器；Stage 2 解锁训练全部参数；Stage 3 冻结视觉编码器，在指令遵循数据上训练语言模型。

#### 多模态旋转位置编码（M-RoPE）

为了在标准 1D FlashAttention 内核中原生表达“时间 $T$ + 高度 $H$ + 宽度 $W$”的三维坐标，Qwen2-VL 将注意力头维度 $d_{\text{head}}$ 对应的 $d_{\text{head}}/2$ 个复数旋转对拆分为三段，分别绑定 $(p_t, p_h, p_w)$：

- **纯文本 Token**：令三轴位置编号完全相等 $p_t = p_h = p_w = p_{\text{seq}}$（例如 `(4,4,4), (5,5,5)`），三组旋转角与标准 1D RoPE 完全一致，**数学上严格退化为 [L03 1D RoPE](../lec03-architectures/)**，保障纯文本语言能力零退化；
- **静态图像 Token**：时间 ID $p_t$ 固定为当前视觉块的起始位置偏移，$(p_h, p_w)$ 分别记录该 Token 在二维网格中的行、列坐标；
- **视频帧 Token**：时间 ID $p_t$ 随帧序递增，帧内空间坐标由 $(p_h, p_w)$ 表达；后续文本坐标紧接视觉块所有三轴坐标的最大值加 1 继续递增。

![Qwen2-VL 多模态旋转位置编码 (M-RoPE)：将 RoPE 旋转分量切分为 Time、Height、Width 三轴，统一编码视频、图像与一维文本](/assets/images/qwen2-vl-mrope.png)

![Qwen2-VL 综合能力展示：长视频理解、复杂文档解析、多语言 OCR 与交互式智能体任务](/assets/images/qwen2-vl-capabilities.png)

---

### 3.3 Qwen3-VL：交错式 M-RoPE、DeepStack 与平方根损失归一化

**Qwen3-VL**（[arXiv:2511.21631](https://arxiv.org/abs/2511.21631)）保留了原生动态分辨率骨架，但在语言底座规模、视觉编码器、M-RoPE 频谱排布、时间定位机制、跨层特征注入与多模态损失归一化上完成了五项精准的系统级升级：

![Qwen3-VL 架构总览：集成 Qwen-3 Dense/MoE 解码器、SigLIP-2 视觉编码器、交错式 M-RoPE、显式文本时间戳与 DeepStack 多层视觉注入](/assets/images/qwen3-vl.png)

1. **语言模型底座**：升级为 **Qwen-3 系列**（覆盖稠密模型与高达 **235B-A22B** 的稀疏 MoE 架构，参见 [L04 MoE 架构](../lec04-attention-moe/)），原生支持 **256K** 超长上下文。
2. **视觉编码器**：升级为 **SigLIP-2**（[arXiv:2502.14786](https://arxiv.org/pdf/2502.14786)，保持 SigLIP 架构，强化了局部细粒度感知与自监督表征）。
3. **交错式 M-RoPE（Interleaved M-RoPE）**：将三轴分配从连续分块 `[t t t t w w w w h h h h]` 改为全频段交错 `[t w h t w h t w h t w h]`，彻底修复频谱不对称。
4. **显式视频时间戳**：不再仅把帧时间隐式藏进位置编码，而是直接以**独立文本格式 Token**（如 `<0.0 seconds>`、`<4.0 seconds>`）插在对应视频帧特征序列之前，让语言模型原生用文本注意力检索精确秒级时间点。
5. **适配器升级——DeepStack 跨层融合**（[arXiv:2406.04334](https://arxiv.org/abs/2406.04334)）：不再只把视觉编码器最后一层特征一次性塞入 LLM 第 1 层，而是把 ViT 多个中间层与高层视觉特征经投影后直接残差注入 LLM 的多个底层与中层 Transformer Block，大幅增强细粒度视觉定位与多层语义对齐。

<div class="formula-card">

<div class="box-label">展开推导 · 为什么 Interleaved M-RoPE 在长视频与高分长图上远优于分块 M-RoPE？</div>

回顾标准 RoPE 对第 $k \in \{0, 1, \dots, M-1\}$ 个二维旋转通道对（$M = d_{\text{head}}/2$）赋予的角频率与对应空间波长：

$$
\theta_k = b^{-2k / d_{\text{head}}} = b^{-k / M}, \qquad \lambda_k = \frac{2\pi}{\theta_k} = 2\pi \, b^{k / M}
$$

取长上下文常见配置 $d_{\text{head}} = 128$（$M = 64$ 个旋转对）与高基频 $b = 10^6$：
- **高频端（$k = 0$）**：$\theta_0 = 1$，波长 $\lambda_0 = 2\pi \approx 6.28$ 个位置单位，对相邻 1–2 个 Token/Patch 的相对位置变化高度敏感（决定**局部细节与邻域对齐**）；
- **低频端（$k = 63$）**：$\theta_{63} \approx 1.24 \times 10^{-6}$，波长 $\lambda_{63} \approx 5.06 \times 10^6$ 个位置单位，相位旋转极慢（决定**超长程外推与全局衰减稳定性**）。

对比两种三轴切分方案（假设均分或近均分通道对，如 Qwen2-VL 的 16/24/24 或 3 轴等分）：
1. **Qwen2-VL 连续分块 `[t...t | h...h | w...w]`**：
   - 时间轴 $t$ 独占前段 $k \in [0, 15]$，其最大波长仅 $\lambda_{15} = 2\pi \cdot (10^6)^{15/64} \approx \mathbf{160}$ 步！一旦长视频或跨帧时间偏移超过数百步，时间轴所有旋转分量全部进入高频混叠区，丧失单调长程衰减能力；
   - 反之，宽度轴 $w$ 被挤到末尾低频段 $k \in [40, 63]$，其最小波长已高达 $\lambda_{40} = 2\pi \cdot (10^6)^{40/64} \approx \mathbf{35{,}325}$ 步！对于一张宽度 $W' = 39$ 个 Token 的网页截图，整行从最左到最右的相位总变化仅 $\Delta \phi = 39 \cdot \theta_{40} \approx 0.007\text{ rad}$，导致水平方向相邻字符的精细相对位置几乎不可分辨！
2. **Qwen3-VL 交错排布 `[t w h t w h ...]`**：
   - 令 $t$ 取 $k \equiv 0 \pmod 3$、$w$ 取 $k \equiv 1 \pmod 3$、$h$ 取 $k \equiv 2 \pmod 3$；
   - 相邻三对通道的频率比仅为 $\theta_{k+1}/\theta_k = b^{-1/M} = (10^6)^{-1/64} \approx 0.806$，几乎处于同一数量级；
   - 因此 **$t, w, h$ 三条坐标轴同时横跨从 $\lambda \approx 6\text{–}10$（极高频局部对齐）到 $\lambda \approx 3\text{–}5\times 10^6$（极低频 256K 长程外推）的完整频谱带**。

</div>

#### 平方根归一化逐 Token 损失（Square-Root-Normalized Per-Token Loss）

多模态联合训练的同一批次中，同时包含 50 Token 的短图文问答与上万 Token 的长视频理解或长思维链样本。

<div class="formula-card">

<div class="box-label">展开推导 · Token-Mean、Sample-Mean 与 Square-Root 归一化的梯度缩放律</div>

设一个包含 $B$ 条样本的批次中，第 $i$ 条样本含 $N_i$ 个有效监督目标 Token，其逐 Token 负对数似然损失为 $\ell_{i,t}$。记单样本平均损失为 $\bar{\ell}_i = \frac{1}{N_i}\sum_{t=1}^{N_i} \ell_{i,t}$，考虑广义幂次加权目标（为样本 $i$ 的每个 Token 赋权 $w_i = N_i^{-\alpha}$）：

$$
\mathcal{L}_\alpha = \frac{\sum_{i=1}^{B} N_i^{-\alpha} \sum_{t=1}^{N_i} \ell_{i,t}}{\sum_{i=1}^{B} N_i^{1-\alpha}} = \frac{\sum_{i=1}^{B} N_i^{1-\alpha}\,\bar{\ell}_i}{\sum_{i=1}^{B} N_i^{1-\alpha}}
$$

- **$\alpha = 0$（标准 Token-level Mean）**：样本 $i$ 的总权重正比于 **$N_i$**。若批内混入一条 $16{,}000$ Token 的长视频样本和一条 $50$ Token 的短指令，前者以 **$320\times$** 的绝对权重垄断梯度更新方向，导致短文本与精简指令能力退化；
- **$\alpha = 1$（Sample-level Mean）**：样本 $i$ 的总权重恒为 **$1$**，单个 Token 权重为 $1/N_i$。短样本里每一个噪点 Token（如 5 Token 的 `"Yes."`）的梯度被放大数百倍，引起严重梯度方差震荡；
- **$\alpha = \tfrac{1}{2}$（Qwen3-VL 平方根归一化）**：每个 Token 权重为 $N_i^{-1/2}$，整条样本的总梯度权重正比于 **$\sqrt{N_i}$**。在上述 $16{,}000$ vs $50$ 对比中，权重比从 $320\times$ 温和压缩为 $\sqrt{16000/50} \approx \mathbf{17.9\times}$：既承认长序列包含更多信息量，又防止超长视频彻底淹没短文本信号，同时将短样本单 Token 梯度方差压低 $\sqrt{N_i}$ 倍。

</div>

#### Qwen3-VL 四阶段预训练与后训练全景

Qwen3-VL 将预训练拆解为严格的四阶段长度递增管线，并在后训练中融合了 [L15–L16](../lec16-rlvr-grpo/) 的全套推理强化技术（长 CoT SFT + 知识蒸馏 + RL）：

| 预训练阶段 | 核心目标 | 可训练模块 | 序列长度 | Token 预算 |
| :--- | :--- | :--- | :--- | :--- |
| **S0** | 视觉-语言初始对齐（Alignment） | 仅训练 Merger 适配器 | $8{,}192$ | **67B** |
| **S1** | 多模态基础预训练（Multimodal Pre-Training） | 全参数（ViT + Merger + LLM） | $8{,}192$ | **~1T** |
| **S2** | 长上下文扩展（Long-Context Pre-Training） | 全参数 | $32{,}768$ | **~1T** |
| **S3** | 超长上下文适应（Ultra-Long-Context Adaptation） | 全参数 | $262{,}144$ (**256K**) | **100B** |

![Qwen3-VL 四阶段预训练调度表：从 S0 适配器对齐到 S3 262K 超长上下文适应的训练参数与 Token 预算](/assets/images/qwen3-vl-pretraining.png)

![Qwen3-VL 基准评测结果：在多模态推理、文档 OCR、视频理解与长上下文任务上实现全面领先](/assets/images/qwen3-vl-results.png)

| 演进维度 | Qwen-VL (2023) | Qwen2-VL (2024) | Qwen3-VL (2025) |
| :--- | :--- | :--- | :--- |
| **视觉编码器** | OpenCLIP `ViT-bigG` ($14\times 14$) | DFN 初始化 675M ViT ($14\times 14$) | **SigLIP-2** |
| **分辨率与压缩器** | 固定输入 + 1 层 CrossAttn 压至 256 Tokens | 原生动态分辨率 + $2\times 2$ MLP Merger | 原生动态分辨率 + **DeepStack 跨层融合** |
| **位置编码与时序** | 2D 绝对位置编码 | 分块式 3D **M-RoPE** | **交错式 M-RoPE** + 显式文本时间戳 |
| **语言底座与上下文** | Qwen-7B | Qwen2（2B / 7B / 72B） | Qwen-3 Dense & **MoE（235B-A22B）**，**256K** |
| **关键工程增量** | 定位词元 `<img> <box> <ref>` | 2 fps 视频 3D Conv（上限 16,384 Tokens） | 平方根归一化损失 + 4 阶段预训练 + Long CoT/RL |

> **Qwen3-VL 工程结论**：在公开技术报告中数据清洗细节披露有限，但大量性能跃迁同样源自庞大的数据策划工程，辅以交错 M-RoPE、DeepStack 与损失归一化等看似克制却切中底层频谱/梯度要害的架构修正，再配合大规模参数与 256K 上下文扩展（Scale up）。

---

## 4. 迈向原生全模态：VQ-VAE 离散量化与 Chameleon 稳定性工程

上述 CLIP/SigLIP + LLaVA / Qwen-VL 体系存在一个结构性边界：**它们只能单向理解图像，无法原生生成图像**（若需生图，通常要外接扩散模型管线）。**Chameleon**（[arXiv:2405.09818](https://arxiv.org/pdf/2405.09818)）尝试回到第一性原理：把图像和文本全部转化为同一离散词表空间中的 **离散 Token（Discrete Tokens）**，让单个自回归 Transformer 以完全统一的方式完成任意交错的图文理解与生成。

![Chameleon 混合模态早期融合架构：(a) 混合模态预训练接收交错图文；(b) 混合模态自回归生成同时输出文本与图像 Token，并经图像反分词器还原像素](/assets/images/chameleon.png)

![Chameleon 混合模态交错生成示例：单个模型在一次前向自回归中无缝交错输出自然语言文本与定制生成图像](/assets/images/chameleon-example.png)

### 4.1 VQ-VAE 离散视觉分词器与 $472.6\times$ 有损比特压缩代价

为了能用标准 LM Head Softmax 预测并采样图像，视觉编码器必须把连续像素映射为有限词表内的离散整数索引。Chameleon 沿用 [VQ-VAE](https://arxiv.org/pdf/1711.00937) 与 [Make-A-Scene](https://arxiv.org/pdf/2203.13131) 的向量量化框架：

![VQ-VAE 工作原理：编码器输出连续网格特征，在码本中经最近邻离散量化为索引矩阵，再由解码器重构像素图像](/assets/images/vq-vae.png)

1. **编码与最近邻量化**：给定图像 $x \in \mathbb{R}^{H \times W \times 3}$，编码器输出连续潜在网格 $z_e(x) \in \mathbb{R}^{h \times w \times D}$。在可学习码本 $E = \{\mathbf{e}_1, \dots, \mathbf{e}_K\} \subset \mathbb{R}^D$ 中为每个空间位置寻找欧氏距离最近的码字：

$$
k = \arg\min_{j \in \{1,\dots,K\}} \| z_e(x) - \mathbf{e}_j \|_2, \qquad z_q(x) = \mathbf{e}_k
$$

2. **直通估计器（Straight-Through Estimator, STE）与三项联合损失**：由于 $\arg\min$ 不可微，反向传播直接绕过离散查找，令 $\frac{\partial z_q}{\partial z_e} \triangleq \mathbf{I}$（把解码器传给 $z_q$ 的梯度原封不动拷贝给 $z_e$），前向实现写作 `z_q = z_e + (z_q - z_e).detach()`。总训练目标由像素重建损失、码本更新损失与承诺损失（Commitment Loss）三部分组成：

$$
\mathcal{L}_{\text{VQ-VAE}} = \underbrace{\|x - \hat{x}(z_q)\|_2^2}_{\mathcal{L}_{\text{recon}}\text{（像素重构，梯度经 STE 回传编码器）}} + \underbrace{\|\text{sg}[z_e(x)] - \mathbf{e}_k\|_2^2}_{\text{码本损失：把码字拉向编码器输出}} + \beta \underbrace{\|z_e(x) - \text{sg}[\mathbf{e}_k]\|_2^2}_{\text{承诺损失：限制编码器输出无界漂移}}
$$

其中 $\text{sg}[\cdot]$ 表示停止梯度算子（Stop-Gradient）。

- **Chameleon 词表配置**：将每张 $512 \times 512$ 图像编码为 **$32 \times 32 = 1{,}024$ 个离散视觉 Token**，视觉码本大小 $K = \mathbf{8{,}192}$；随后重新训练了一个包含文本词元与 8,192 个视觉词元的全新联合 **BPE 分词器**（总词表 $V = 65{,}536$）。

<div class="formula-card">

<div class="box-label">信息论核算 · 为什么 Chameleon 的离散视觉表征在 OCR 上必然逊于连续 ViT？</div>

直接计算像素信号经过视觉前端后的**最大信道比特容量（Channel Bit Budget）**：

1. **原始 $512 \times 512 \times 3$（8-bit/通道 RGB）像素比特量**：
   $$B_{\text{raw}} = 512 \times 512 \times 24\text{ bits} = 6{,}291{,}456\text{ bits} \approx 786.4\text{ KB}$$
2. **Chameleon VQ-VAE 离散编码容量**（$1{,}024$ Tokens，每 Token 从 $K = 8{,}192 = 2^{13}$ 码字中选 1 个，上界严格为 $\log_2 K = 13\text{ bits}$）：
   $$B_{\text{VQ}} = 1{,}024 \times 13\text{ bits} = 13{,}312\text{ bits} \approx \mathbf{1.66\text{ KB}}$$
   **压缩率**：
   $$\text{CR}_{\text{VQ}} = \frac{6{,}291{,}456}{13{,}312} = \mathbf{472.6\times}$$
3. **连续视觉编码器表征容量**（以单张基础切片 SigLIP $27\times 27 = 729$ 向量、$d = 1{,}152$ 维、BF16 即 $16\text{ bits/dim}$ 计）：
   $$B_{\text{cont}} = 729 \times 1{,}152 \times 16\text{ bits} = 13{,}436{,}928\text{ bits} \approx \mathbf{1.68\text{ MB}}$$

**结论**：连续 ViT 通道容量比 VQ-VAE 离散索引高出约 **$1{,}009\times$**（即便扣除浮点冗余仍高出 2 个数量级以上）。在密集文档 OCR 场景中，一个 $16\times 16$ 像素的 VQ 块可能同时包含多个小字笔画、标点与表格线；仅有 $8{,}192$ 个固定码字无法无损编码所有高频几何组合，量化过程只能保留低频色块与粗轮廓，导致细粒度字符信息在进入 Transformer 之前就被永久销毁。

</div>

---

### 4.2 联合预训练配比、跨模态熵不对称与 QK-Norm / z-loss 救赎

Chameleon 的两阶段大规模联合预训练数据配比如下：
- **Stage 1（占 80% 训练预算）**：大规模无监督多模态预训练，总计约 **4.8T Tokens**，包含 **2.9T 纯文本 Tokens**、**1.5T 图文配对 Tokens** 与 **400B 图文交错 Tokens**；
- **Stage 2（占 20% 训练预算）**：**50% Stage 1 数据 + 50% 高质量精选数据**退火微调。

使用下方资源核算组件，可以直观估算 Chameleon 34B（Stage 1 约 4.8T Tokens）或 Qwen3-VL 70B（约 2.2T Tokens）大规模多模态预训练的算力账本与集群耗时：

<div class="interactive-widget" data-widget="cs336-accounting"></div>

> **动手观察建议**：
> 1. 核验 **Chameleon 34B Stage 1**：将参数量设为 `34 B`、Token 量设为 `4.8 T`、H100 卡数设为 `1024 卡` —— 总计算量约 `979.2 × 10²¹ FLOPs`（近 $10^{24}$ 量级），在 45% MFU 下需连续训练约 **24.9 天**；
> 2. 核验 **Qwen3-VL 类 70B 预训练（~2.2T Tokens）**：将参数量拉至 `70 B`、Token 量设为 `2.2 T`，观察总算力跃升至 `924 × 10²¹ FLOPs` 且静态显存达 `1120 GB`（至少需 18 卡切分）。

#### 跨模态训练稳定性危机：熵不对称、Norm Growth 与 Logit Drift

当 Chameleon 将文本 Token 与 VQ 图像 Token 混入**同一组 Transformer 权重与共享输出 Softmax 头**从零联合训练时，模型在训练中期会反复遭遇剧烈的损失尖峰（Loss Spikes）甚至彻底发散。其底层优化动力学由两大连锁机制驱动：

1. **条件熵与梯度统计量的剧烈不对称**：
   - **文本 Token** 具备强语法与语义约束，条件分布尖锐（**低熵**）；
   - **VQ 图像 Token** 在空间上高度平滑冗余，码本中存在大量视觉近义码字，条件分布平坦（**高熵**，交叉熵基线远高于文本）。
   - 在共享注意力投影权重 $W_Q, W_K$ 与共享残差流时，高熵图像流与低熵文本流向内部激活注入了尺度冲突的梯度，触发**残差流激活范数随步数单调膨胀（Norm Growth）**——而标准 Pre-Norm（参见 [L03 架构演进](../lec03-architectures/)）只归一化进入注意力的输入 $X$，**并不约束权重矩阵 $W_Q, W_K$ 自身范数与输出 Logit 尺度的增长**。
2. **Softmax 平移不变性引发的 Logit 漂移（Logit Drift）**：
   - 由于 $\text{softmax}(\mathbf{z} + c\cdot\mathbf{1}) = \text{softmax}(\mathbf{z})$，纯交叉熵无法感知所有 Logits 的整体平移；
   - 在 57,344 个文本词元与 8,192 个图像词元交替更新同一输出头的过程中，跨模态权重衰减与梯度不平衡会推动配分函数 $\log Z = \log \sum_v e^{z_v}$ 单向漂移至数十甚至上百，最终触发 **BF16 指数溢出或 Softmax 梯度饱和归零**。

<div class="formula-card">

<div class="box-label">展开推导 · QK-Norm 锁死注意力方差与 z-loss 打破 Softmax 平移不变性</div>

Chameleon 引入两项正交的架构稳态机制根除训练崩溃：

**机制 1：QK-Norm（截断注意力层范数放大回路）**
在计算缩放点积注意力之前，对每个头的 Query 与 Key 向量施加可学习的 LayerNorm / RMSNorm：

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left( \frac{\text{LayerNorm}(Q)\,\text{LayerNorm}(K)^\top}{\sqrt{d_{\text{head}}}} \right) V
$$

设归一化后向量各分量零均值、单位方差，则内积 $\tilde{\mathbf{q}}_i^\top \tilde{\mathbf{k}}_j / \sqrt{d_{\text{head}}}$ 的方差被严格钉死在 $O(1)$，即便残差流或 $W_Q, W_K$ 权重范数因跨模态梯度冲突而缓慢增长，注意力对数几率也不会发散至饱和区。

**机制 2：z-loss 正则化（给输出配分函数 $\log Z$ 装上回归弹簧）**
在交叉熵损失上附加对数配分函数平方惩罚（典型系数 $\lambda_z \approx 10^{-5}\text{–}10^{-4}$）：

$$
\mathcal{L}_{\text{total}}(\mathbf{z}, y) = \underbrace{-z_y + \log Z}_{\mathcal{L}_{\text{CE}}} + \underbrace{\lambda_z (\log Z)^2}_{\mathcal{L}_z}, \qquad Z = \sum_{v=1}^{V} \exp(z_v)
$$

记归一化概率 $p_v = \frac{\exp(z_v)}{Z}$，利用 $\frac{\partial \log Z}{\partial z_v} = p_v$ 求偏导：

$$
\frac{\partial \mathcal{L}_{\text{total}}}{\partial z_v} = \left(p_v - \mathbb{I}[v = y]\right) + 2\lambda_z (\log Z)\,p_v = \left(1 + 2\lambda_z \log Z\right) p_v - \mathbb{I}[v = y]
$$

对全词表 $v = 1 \dots V$ 求和（衡量沿全 1 平移方向 $\mathbf{1}$ 的合力）：
- **纯交叉熵**：$\sum_{v=1}^{V} \frac{\partial \mathcal{L}_{\text{CE}}}{\partial z_v} = \sum_v p_v - 1 = 1 - 1 \equiv \mathbf{0}$ —— 平移方向无任何回复力，Logit 可自由漂移至溢出；
- **加入 z-loss 后**：

$$
\sum_{v=1}^{V} \frac{\partial \mathcal{L}_{\text{total}}}{\partial z_v} = 2\lambda_z (\log Z)\sum_{v=1}^{V} p_v = \mathbf{2\lambda_z \log Z}
$$

当 Logits 整体正向漂移（$\log Z > 0$）时，总梯度为正，优化器沿负梯度方向统一拉低全部 Logits；当负向漂移（$\log Z < 0$）时统一抬升，将 $\log Z$ 精准锚定在 $0$ 附近，彻底杜绝跨模态 Logit 漂移。

</div>

---

## 5. 全讲系统总结与前沿架构收敛

综合 CLIP/SigLIP、LLaVA/Qwen-VL 与 Chameleon 的工程经验，三大技术路线的权衡全景如下：

| 架构范式 | 代表系统 | 视觉表征形态 | 理解 / OCR 精度 | 原生图像生成 | 核心工程挑战 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **晚期融合连续适配器** | LLaVA-OneVision / Qwen2-VL / Qwen3-VL | 连续高维特征（SigLIP / DFN-ViT + Merger） | **极高（SOTA）** | 不支持（需外接生成管线） | 动态分辨率 Token 预算、3D M-RoPE 频谱、长视频梯度平衡 |
| **早期融合离散自回归** | Chameleon | 离散 VQ-VAE Token（$K=8{,}192$） | 中等（$472.6\times$ 有损量化损失细节） | **原生统一自回归** | 跨模态熵不对称引发的范数增长与 Logit 漂移（需 QK-Norm + z-loss） |
| **混合连续-扩散原生全模态** | Transfusion / 前沿 Omni 趋势 | 连续编码器输入 + 连续潜在空间扩散输出 | **高保真理解** | **高保真连续扩散生成** | 因果文本注意力与双向图像扩散注意力的协同调度及模态路由（MoE） |

<div class="takeaway">

**Lecture 17 五条核心工程结论**

1. **全模态是前沿基座的必然形态**：下一代前沿基础模型不再是纯文本 LLM，而是原生多模态 / 全模态（Omni）系统；
2. **核心瓶颈始终在于非文本表征编码**：如何将连续高维物理信号转为既紧凑又无损细节的 Token 序列，决定了多模态模型的性能上限；
3. **理解与生成存在本质张力**：**视觉理解**需要高保真语义与局部细粒度连续表征，而**视觉生成**要求可采样的像素级细节重建——纯离散 VQ 词表在这两者之间存在天然剪刀差；
4. **多模态联合训练必须精细管理密度与熵失衡**：图像与视频单位 Token 的信息密度远低于文本且条件熵更高，必须借助平方根损失归一化、QK-Norm、z-loss 乃至模态专属路由维持训练稳态；
5. **工业界架构收敛方向**：**连续视觉编码器（负责高保真理解） + 统一 Transformer 主干 + 扩散/流匹配生成头（负责高质量图像与视频生成）**，正成为兼顾理解精度与生成保真度的最优工程汇合点。

</div>

---

## 6. 深度推导与系统核算练习（含完整解答）

{% details 练习 1：CLIP 全局 Softmax vs SigLIP 分块环形的分布式显存、通信与初始偏置核算 %}
**题目**：设全局训练批次 $B = 32{,}768$，采用 $P = 64$ 张 GPU 做纯数据并行（每卡本地样本数 $m = B/P = 512$），多模态投影后嵌入维度 $d_e = 1{,}024$（BF16 存储，每元素 $2\text{ Bytes}$）。
1. 在 **CLIP**（行切分全局相似度计算）中，每张 GPU 需通过 `AllGather` 收集多少字节的嵌入数据？单卡局部生成的相似度矩阵维度是多少，在 FP32 下（保证 Softmax 数值稳定）仅该矩阵前向激活占多少显存？
2. 在 **SigLIP**（分块环形并行）中，每步点对点环形通信单卡发送多少字节？单卡任意时刻仅驻留多大的相似度分块矩阵，FP32 显存占多少？相比 CLIP 降低多少倍？
3. 若全局批次扩大到 $B = 524{,}288$（$P = 64$ 不变，$m = 8{,}192$），分别计算 CLIP 与 SigLIP 的单卡相似度矩阵 FP32 显存，并计算此批次规模下 SigLIP 理论零漂移初始偏置 $b^*$。

---

**完整推导与解答**：

1. **CLIP 核算（$B = 32{,}768, P = 64, m = 512, d_e = 1{,}024$）**：
   - **嵌入通信缓冲区**：单卡需通过 `AllGather` 汇聚全量图像与文本嵌入：
     $$\text{单模态全量缓冲} = 32{,}768 \times 1{,}024 \times 2\text{ B} = 67{,}108{,}864\text{ B} = \mathbf{64\text{ MiB}}$$
     双向同时汇聚图像和文本嵌入，总缓冲 $= 2 \times 64\text{ MiB} = \mathbf{128\text{ MiB}}$（实际网络接收量 $\frac{63}{64} \times 128 = 126\text{ MiB}$）。
   - **单卡相似度矩阵显存**：每卡负责本地 $m = 512$ 行对全部 $B = 32{,}768$ 列，形状 $[512, 32{,}768]$：
     $$\text{单份 FP32 显存} = 512 \times 32{,}768 \times 4\text{ B} = 67{,}108{,}864\text{ B} = \mathbf{64\text{ MiB}}$$
     计入对称方向（$T\to I$）及反向传播 Softmax 概率缓存，实际开销约 $2\text{–}4\times$（$128\text{–}256\text{ MiB}$）。（若未行切分而在各卡物化完整 $[B, B]$，单矩阵即达 $32768^2 \times 4\text{ B} = 4\text{ GiB}$。）

2. **SigLIP 分块环形并行核算**：
   - **单步 P2P 环移通信量**：每步仅传递一个本地文本块 $\mathbf{V}_{\text{chunk}} \in \mathbb{R}^{512 \times 1024}$（BF16）：
     $$512 \times 1{,}024 \times 2\text{ B} = 1{,}048{,}576\text{ B} = \mathbf{1\text{ MiB/step}}$$
     全轮 $63$ 步累计 $63\text{ MiB}$，且全程与本地矩阵乘及 `log_sigmoid` 反向计算异步重叠，无需 $128\text{ MiB}$ 全量聚集缓冲。
   - **单卡峰值相似度矩阵显存**：仅驻留当前 $m \times m = [512, 512]$ 局部块，算完即释：
     $$512 \times 512 \times 4\text{ B} = 1{,}048{,}576\text{ B} = \mathbf{1\text{ MiB}}$$
     相比行切分 CLIP 降低 **$64\times$（即设备数 $P$ 倍）**，相比全量物化降低 $4{,}096\times$。

3. **极端超大批次（$B = 524{,}288, P = 64, m = 8{,}192$）与最优初始偏置 $b^*$**：
   - **CLIP（行切分）**：单份 $[8{,}192, 524{,}288]$ FP32 矩阵 $= 8{,}192 \times 524{,}288 \times 4\text{ B} = \mathbf{16\text{ GiB}}$；叠加双向与 Softmax 反向图后仅损失层即吞掉 **$32\text{–}48\text{ GiB}$ HBM**，极易直接 OOM。
   - **SigLIP（环形分块）**：单步局部块 $[8{,}192, 8{,}192]$ FP32 显存仅为 $8{,}192^2 \times 4\text{ B} = \mathbf{256\text{ MiB}}$（若在卡内再做微块切分如 $1{,}024\times 1{,}024$，峰值仅 **$4\text{ MiB}$**）。
   - **理论零漂移初始偏置**：
     $$b^* = -\ln(B - 1) = -\ln(524{,}287) \approx \mathbf{-13.17}$$
{% enddetails %}

{% details 练习 2：高分辨率长图视觉 Token 爆炸、72B GQA KV Cache 与 Prefill 注意力算力核算 %}
**题目**：考虑一个 72B 规模的多模态解码器（如 Qwen2-72B 架构：$L = 80$ 层，$n_{\text{kv}} = 8$ 个 KV 头，$d_{\text{head}} = 128$，$d_{\text{model}} = 8{,}192$，BF16 存储 KV Cache，即 $2\text{ Bytes/elem}$）。现需处理一张高分辨率网页长截图，尺寸为 $W = 1{,}092, H = 8{,}204$ 像素。
1. 计算该 LLM 每存储 **1 个 Token** 的 KV Cache 占用多少字节（与 KiB）？
2. 分别计算以下四种视觉方案产生的视觉 Token 数 $S_{\text{vis}}$、该单张图片对应的 **LLM 端 KV Cache 显存**以及 **单层自注意力 $QK^\top$ 点积 FLOPs**（按 $2 S_{\text{vis}}^2 d_{\text{model}}$ 核算）：
   - **方案 A**：固定裁剪 `ViT-L/14@336px`（$576$ Tokens）；
   - **方案 B**：LLaVA-OneVision AnyRes（达到单图上限 $7{,}290$ Tokens）；
   - **方案 C**：原生动态分辨率 `ViT/14` **不做** $2\times 2$ 空间合并；
   - **方案 D**：Qwen2-VL 原生动态分辨率 **经** $2\times 2$ 空间合并（忽略 2 个边界符，按纯视觉网格计算）。
3. 从计算复杂度与特征抽取时机两个角度，解释为何方案 D 既能相对方案 C 缩减 $4\times$ KV Cache 与 $16\times$ Attention FLOPs，又能在长图 OCR 上远胜方案 A。

---

**完整推导与解答**：

1. **单 Token KV Cache 显存占用**：
   $$\text{KV/token} = 2\text{ (K,V)} \times 80 \times 8 \times 128 \times 2\text{ B} = \mathbf{327{,}680\text{ Bytes}} = \mathbf{320\text{ KiB}} = 0.3125\text{ MiB}$$

2. **四种方案的精确账本对比**：
   - **方案 A（`ViT-L/14@336px`，$S_{\text{vis}} = 576$）**：
     - $\text{KV Cache} = 576 \times 320\text{ KiB} = \mathbf{180\text{ MiB}}$；
     - 单层 $QK^\top$ FLOPs $= 2 \times 576^2 \times 8{,}192 \approx \mathbf{5.44\text{ GFLOPs}}$。
   - **方案 B（LLaVA-OneVision AnyRes 上限，$S_{\text{vis}} = 7{,}290$）**：
     - $\text{KV Cache} = 7{,}290 \times 320\text{ KiB} = 2{,}332{,}800\text{ KiB} \approx \mathbf{2.22\text{ GiB}}$；
     - 单层 $QK^\top$ FLOPs $= 2 \times 7{,}290^2 \times 8{,}192 \approx \mathbf{871\text{ GFLOPs}}$。
   - **方案 C（原生 `ViT/14` 不合并）**：
     - $S_{\text{vis}} = \frac{8{,}204}{14} \times \frac{1{,}092}{14} = 586 \times 78 = \mathbf{45{,}708}$ Tokens；
     - $\text{KV Cache} = 45{,}708 \times 320\text{ KiB} \approx \mathbf{13.95\text{ GiB}}$；
     - 单层 $QK^\top$ FLOPs $= 2 \times 45{,}708^2 \times 8{,}192 \approx \mathbf{34.2\text{ TFLOPs}}$（全 80 层仅 $QK^\top$ 就达 $2.74\text{ PFLOPs}$！）。
   - **方案 D（Qwen2-VL 原生动态分辨率 + $2\times 2$ 合并）**：
     - $S_{\text{vis}} = \frac{8{,}204}{28} \times \frac{1{,}092}{28} = 293 \times 39 = \mathbf{11{,}427}$ Tokens；
     - $\text{KV Cache} = 11{,}427 \times 320\text{ KiB} \approx \mathbf{3.49\text{ GiB}}$；
     - 单层 $QK^\top$ FLOPs $= 2 \times 11{,}427^2 \times 8{,}192 \approx \mathbf{2.14\text{ TFLOPs}}$。

3. **系统原理解析**：
   - 将空间相邻的 $2\times 2 = 4$ 个 Patch 经 MLP 融合后，LLM 侧序列长度降至 $1/4$，因此**线性开销项（KV Cache、QKV/FFN 投影）下降 $4\times$**，**二次方开销项（$QK^\top$ 与 $PV$ 注意力算力）下降 $4^2 = 16\times$**；
   - 关键在于 $2\times 2$ 合并发生在 **ViT 完成全部 $14\times 14$ 细粒度卷积切块与多层全局自注意力交互之后**，四个相邻局部语义向量被拼接进高维向量中并未发生像素级混叠销毁；而方案 A 在像素入口直接把 $8{,}204$ 像素压成 $336$ 像素（缩放超 $24\times$），字符笔画在进入网络前即已彻底糊掉。
{% enddetails %}

{% details 练习 3：Interleaved M-RoPE 波长频谱边界与平方根归一化梯度平衡推导 %}
**题目**：
1. 设注意力头维度 $d_{\text{head}} = 128$（共 $M = 64$ 个旋转对），RoPE 基频 $b = 10^6$。若采用三轴分块 M-RoPE，给时间轴 $t$ 分配 $k \in [0, 15]$、高度轴 $h$ 分配 $k \in [16, 39]$、宽度轴 $w$ 分配 $k \in [40, 63]$，计算宽度轴 $w$ 的**最小波长** $\lambda_{\min}^{(w)}$ 与时间轴 $t$ 的**最大波长** $\lambda_{\max}^{(t)}$。再计算采用 Qwen3-VL 交错排布（$k \equiv 0, 1, 2 \pmod 3$）后宽度轴 $w$ 的最小与最大波长区间。
2. 设某多模态训练批次仅含 2 条样本：样本 1 为短图文问答（$N_1 = 64$ 个有效监督 Token），样本 2 为超长视频理解（$N_2 = 16{,}384$ 个有效监督 Token）。分别计算在 **Token-level Mean**、**Sample-level Mean** 与 **Qwen3-VL 平方根归一化**下，样本 2 与样本 1 的总损失权重比，以及样本 1 单个 Token 相对样本 2 单个 Token 的梯度放大倍数。

---

**完整推导与解答**：

1. **M-RoPE 波长区间对比**（$\lambda_k = 2\pi \cdot (10^6)^{k/64} = 2\pi \cdot 10^{6k/64}$）：
   - **分块式 M-RoPE**：
     - 时间轴最大波长（$k = 15$）：
       $$\lambda_{\max}^{(t)} = 2\pi \cdot 10^{90/64} = 2\pi \cdot 10^{1.40625} \approx 2\pi \times 25.48 \approx \mathbf{160.1}$$
       视频帧跨度一旦超过百余步，时间轴缺乏低频长程通道。
     - 宽度轴最小波长（$k = 40$）：
       $$\lambda_{\min}^{(w)} = 2\pi \cdot 10^{240/64} = 2\pi \cdot 10^{3.75} \approx 2\pi \times 5{,}623.4 \approx \mathbf{35{,}333}$$
       宽度轴完全丧失高频局部解析度，相邻网格点相位差微乎其微。
   - **交错式 M-RoPE**（宽度轴 $w$ 对应 $k \in \{1, 4, 7, \dots, 61\}$）：
     - 最小波长（$k = 1$）：$\lambda_{\min}^{(w)} = 2\pi \cdot 10^{6/64} \approx 2\pi \times 1.241 \approx \mathbf{7.80}$（精准捕获紧邻字符/Patch 相对位置）；
     - 最大波长（$k = 61$）：$\lambda_{\max}^{(w)} = 2\pi \cdot 10^{366/64} \approx 2\pi \times 5.23 \times 10^5 \approx \mathbf{3.29 \times 10^6}$（轻松覆盖 256K 超长上下文外推）。

2. **长短样本梯度权重比核算**（$N_1 = 64, N_2 = 16{,}384 \implies N_2/N_1 = 256$）：
   - **Token-level Mean（$\alpha = 0$）**：
     - 样本总权重比 $= N_2 / N_1 = \mathbf{256 : 1}$（长视频彻底压倒短问答）；
     - 单 Token 梯度比（样本 1 vs 样本 2）$= 1 : 1$。
   - **Sample-level Mean（$\alpha = 1$）**：
     - 样本总权重比 $= \mathbf{1 : 1}$；
     - 单 Token 梯度比（样本 1 vs 样本 2）$= (1/64) / (1/16{,}384) = \mathbf{256 : 1}$（短样本单个噪点 Token 的梯度被放大 256 倍，方差激增）。
   - **Qwen3-VL 平方根归一化（$\alpha = 1/2$）**：
     - 样本总权重比 $= \sqrt{N_2} / \sqrt{N_1} = 128 / 8 = \mathbf{16 : 1}$；
     - 单 Token 梯度比（样本 1 vs 样本 2）$= (1/\sqrt{64}) / (1/\sqrt{16{,}384}) = 128 / 8 = \mathbf{16 : 1}$。
     可见平方根归一化正好落在两种极端方案的**几何平均点**上，以 $16 : 1$ 的对称折中同时规避了“长序列垄断”与“短序列单点方差爆炸”。
{% enddetails %}

{% details 练习 4：Chameleon 早期融合中的 z-loss 二次曲率分析与 VQ-VAE 量化瓶颈 %}
**题目**：在 Chameleon 混合模态预训练中，词表大小 $V = 65{,}536$（$57{,}344$ 文本词元 $+ 8{,}192$ VQ 图像词元）。联合损失写作：

$$
\mathcal{L}(\mathbf{z}, y) = -\log \frac{\exp(z_y)}{Z} + \lambda_z (\log Z)^2, \qquad Z = \sum_{v=1}^{V} \exp(z_v)
$$

1. 假设所有 Logits 同时发生常数漂移 $\mathbf{z} \mapsto \mathbf{z} + c\cdot\mathbf{1}$。计算漂移后 $\log Z$ 的改变量，并求损失函数 $\mathcal{L}(\mathbf{z} + c\cdot\mathbf{1}, y)$ 关于平移量 $c$ 的一阶导数与二阶导数，证明 z-loss 在平移方向上构成了严格强凸的二次势阱。
2. 若希望在 512×512 图像上把 VQ-VAE 的比特压缩率从 $472.6\times$ 降至接近 $100\times$，在不改变视觉 Token 数量（保持 $1{,}024$ 个 Token）的前提下，码本大小 $K$ 需要扩大到多少？说明为什么工程上不能靠暴力扩大码本 $K$ 来解决离散视觉分词的 OCR 瓶颈。

---

**完整推导与解答**：

1. **平移方向 $c$ 上的强凸势阱证明**：
   令 $\mathbf{z}' = \mathbf{z} + c\cdot\mathbf{1}$，新配分函数为：
   $$Z' = \sum_{v=1}^{V} \exp(z_v + c) = e^c \sum_{v=1}^{V} \exp(z_v) = e^c Z \quad \Longrightarrow \quad \log Z' = \log Z + c$$
   代入联合损失：
   $$\mathcal{L}(\mathbf{z} + c\cdot\mathbf{1}, y) = -(z_y + c) + (\log Z + c) + \lambda_z (\log Z + c)^2 = \mathcal{L}_{\text{CE}}(\mathbf{z}, y) + \lambda_z (\log Z + c)^2$$
   注意交叉熵项中的 $-c$ 与 $+c$ 严格抵消！对平移量 $c$ 求一阶与二阶导数：
   $$\frac{\partial \mathcal{L}}{\partial c} = 2\lambda_z (\log Z + c), \qquad \frac{\partial^2 \mathcal{L}}{\partial c^2} = 2\lambda_z > 0$$
   因此，尽管纯交叉熵沿 $\mathbf{1}$ 方向曲率为 $0$（完全平坦，任何微小模态梯度偏差都会累积为巨幅 Logit 漂移），z-loss 沿平移方向施加了恒定正曲率 $2\lambda_z$ 的**严格强凸二次势阱**，唯一极小值点满足 $\log Z + c = 0$（即 $Z = 1$）。

2. **暴力扩大码本 $K$ 的组合爆炸灾难**：
   - 目标总比特预算：$B_{\text{target}} = \frac{6{,}291{,}456}{100} \approx 62{,}915\text{ bits}$；
   - 保持 $1{,}024$ 个视觉 Token 不变，则每个 Token 需承载 $\frac{62{,}915}{1{,}024} \approx \mathbf{61.44\text{ bits}}$；
   - 对应所需单码本大小：
     $$K = 2^{61.44} \approx \mathbf{3.1 \times 10^{18}}$$
   - **工程不可行性**：即便只把每 Token 信息量翻倍到 $26\text{ bits}$（压缩率仍高达 $236\times$），码本就已膨胀至 $K = 2^{26} \approx 6{,}710\text{ 万}$，这不仅会让 VQ-VAE 遭遇严重的码本坍缩（Codebook Collapse，99.9% 码字永远得不到梯度），更会让 Transformer 的 Embedding 与 LM Head 矩阵（$d_{\text{model}} \times K$）显存与 Softmax 计算彻底爆炸。这从信息论上直接解释了为何前沿全模态模型不再指望单一离散码本，而是转向**连续视觉编码器 + 连续扩散/流匹配生成头**的混合架构。
{% enddetails %}
