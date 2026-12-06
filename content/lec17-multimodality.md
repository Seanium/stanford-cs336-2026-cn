前十六讲围绕 `text ⇒ text` 的纯文本语言模型展开，覆盖了分词、模型架构、底层算子、分布式并行、缩放定律、数据管线与后训练对齐。本讲（Lecture 17: Multimodal Models）将视野拓展至**多模态基础模型**（Multimodal Foundation Models），系统拆解如何将图像、视频等非文本信号统一映射为 Transformer 可处理的 Token 序列，沿三条技术主线展开：视觉对比编码器（CLIP、SigLIP）、视觉特征注入语言模型的适配器路线（LLaVA、LLaVA-OneVision、Qwen-VL、Qwen2-VL、Qwen3-VL），以及基于离散视觉词表的原生混合模态模型（VQ-VAE、Chameleon）。

---

## 从纯文本语言模型到全模态模型

迄今为止，课程聚焦的始终是纯文本语言模型：

> $\text{text} \Rightarrow \text{text}$

然而，真实世界天然是多模态的，信息同时以文本、图像、音频和视频等形态存在。

![多模态世界全景图：文本、图像、音频与视频四大核心模态示例](/assets/images/multimodality.png)

多模态基础模型的终极目标是构建**全模态模型**（Omni Model）：

- **理解**（Understanding）：接受任意模态组合作为输入。
- **生成**（Generation）：按需输出任意模态组合作为结果。

立足当前技术栈，多模态建模遵循一条务实且清晰的工程逻辑：

- Transformer 架构已被反复验证具备极佳的扩展性与表达力，因此系统主干依然锚定在 Transformer 上。
- Transformer 原生处理的语言是 **Token**（可以是离散符号，也可以是连续向量），每个 Token 承载近似一个语义信息单元。
- 因此，**必须将所有模态的数据统一转化为 Token**。
- 回顾[第 1 讲：课程概览与分词](../lec01-overview-tokenization/)，即便面对纯文本，我们也必须先通过分词器将其映射为 Token 序列；而对于图像、音频、视频这类连续高维非文本模态，如何界定信息单元、平衡压缩率与保真度，在建模和工程上都更具挑战。

由此引出贯穿本讲的两个核心问题：

1. **如何输入非文本数据**（例如：让模型理解图像、图表与视频）？
2. **如何输出非文本数据**（例如：让模型生成图像或音频）？

---

## 视觉对比编码器：CLIP 与 SigLIP

在将视觉信息接入语言模型之前，第一步是构建高质量的图像编码器（Vision Encoder），把高维像素张量压缩为富含语义的特征表示。

### CLIP：对比语言-图像预训练

代表论文：[Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020)

#### 背景与核心方法

传统计算机视觉模型高度依赖人工标注类别的数据集（例如 ImageNet 的 1,000 类标签），标注成本高且受限于封闭词表。CLIP 提出的核心问题是：**能否直接利用互联网上海量自然存在的 `(image, caption)` 图文配对数据来学习可迁移的视觉表征？**

![CLIP 对比预训练与零样本预测流程：(1) 联合训练图像编码器与文本编码器以最大化配对图文相似度；(2) 将类别标签填入模板生成文本分类器权重；(3) 推理时计算测试图像与各文本提示的内积完成零样本分类](/assets/images/clip.png)

CLIP 采用**双塔对比学习**（Dual-Encoder Contrastive Learning）方法：

- 每次采样一个包含 $n$ 个 `(image, text)` 对的大批次（例如 $n = 32{,}768$）。
- 分别使用图像编码器和文本编码器提取每张图像与每段文本的特征向量。
- 对每张图像而言，要求模型优先匹配其自身配对的文本，而非批次中其余 $n - 1$ 段文本。
- 对每段文本而言，对称地要求模型优先匹配其自身配对的图像，而非批次中其余 $n - 1$ 张图像。

设经过 L2 归一化投影后的图像嵌入为 $\mathbf{I}_e \in \mathbb{R}^{n \times d_e}$、文本嵌入为 $\mathbf{T}_e \in \mathbb{R}^{n \times d_e}$，可学习温度缩放因子为 $\tau = \exp(t)$，则成对缩放余弦相似度矩阵为 $S = \tau \cdot \mathbf{I}_e \mathbf{T}_e^\top \in \mathbb{R}^{n \times n}$。CLIP 最小化的对称交叉熵损失（Symmetric Cross-Entropy / InfoNCE）为：

$$
\mathcal{L}_{\text{CLIP}} = \frac{1}{2} \left( -\frac{1}{n} \sum_{i=1}^{n} \log \frac{\exp(S_{i,i})}{\sum_{j=1}^{n} \exp(S_{i,j})} - \frac{1}{n} \sum_{i=1}^{n} \log \frac{\exp(S_{i,i})}{\sum_{j=1}^{n} \exp(S_{j,i})} \right)
$$

以下是论文与讲义幻灯片给出的 CLIP 核心训练伪代码（原样保留变量命名与注释）：

```python
# image_encoder - ResNet or Vision Transformer
# text_encoder  - CBOW or Text Transformer
# I[n, h, w, c] - minibatch of aligned images
# T[n, l]       - minibatch of aligned texts
# W_i[d_i, d_e] - learned proj of image to embed
# W_t[d_t, d_e] - learned proj of text to embed
# t             - learned temperature parameter

# extract feature representations of each modality
I_f = image_encoder(I) #[n, d_i]
T_f = text_encoder(T)  #[n, d_t]

# joint multimodal embedding [n, d_e]
I_e = l2_normalize(np.dot(I_f, W_i), axis=1)
T_e = l2_normalize(np.dot(T_f, W_t), axis=1)

# scaled pairwise cosine similarities [n, n]
logits = np.dot(I_e, T_e.T) * np.exp(t)

# symmetric loss function
labels = np.arange(n)
loss_i = cross_entropy_loss(logits, labels, axis=0)
loss_t = cross_entropy_loss(logits, labels, axis=1)
loss   = (loss_i + loss_t)/2
```

![CLIP 训练核心伪代码：模态特征提取、L2 归一化联合投影、缩放成对余弦相似度计算与双向对称交叉熵损失](/assets/images/clip-code.png)

#### 数据构建与图像预处理

- **数据集规模**：OpenAI 构造了 50 万个检索查询词（500K queries），每个查询词收集约 2 万个 `(image, text)` 图文对，最终在 **4 亿（400M）** 图文对上完成训练；OpenAI 并未公开该原始数据集。
- **开源复现**：社区在 [OpenCLIP](https://arxiv.org/abs/2212.07143) 中基于 **LAION-5B** 数据集成功复现了 CLIP 缩放规律（值得注意的是，LAION-5B 在构建时本身使用了早期 CLIP 模型进行图文相似度过滤）。
- **图像预处理**（见官方实现 [`clip/clip.py#L79`](https://github.com/openai/CLIP/blob/main/clip/clip.py#L79)）：
  - 真实图像具有任意分辨率（$W \times H$）。
  - 首先使用**双三次插值**（Bicubic Interpolation）按比例缩放，使图像短边长度等于 $336$ 像素。
  - 再执行**中心裁剪**（Center Crop），裁掉边缘区域，得到统一的 $336 \times 336$ 正方形输入。

#### 视觉编码器与文本编码器

- **视觉编码器**（Vision Encoder）：实验对比了 ResNet-50 与 [Vision Transformer (ViT)](https://arxiv.org/pdf/2010.11929)。
  - **ViT 机制**：将输入图像切分为固定大小的图像块（Patch），展平后经线性投影并叠加位置编码，连同额外的可学习 `[class]` 嵌入一并输入多层标准 Transformer Encoder。
  - **注意力池化**（Attention Pooling）：使用全局平均激活向量作为 Query，执行单层 QKV 注意力计算汇聚整图特征。
  - **最优配置**：`ViT-L/14@336px`，其中 `L` 表示 Large 规模，`14` 表示 $14 \times 14$ 像素 Patch（3 个 RGB 通道），在 $336 \times 336$ 分辨率上训练（空间网格为 $(336/14)^2 = 24 \times 24 = 576$ 个 Patch）。

![Vision Transformer (ViT) 架构图：图像分块展平后经线性投影与位置编码相加，送入 L 层包含多头注意力与 MLP 的 Transformer Encoder](/assets/images/vit.png)

- **文本编码器**（Text Encoder）：
  - 采用 **GPT-2 架构 Transformer**（63M 参数，12 层）。
  - 输入格式为 `[BOS] ... [EOS]`，取最高层 `[EOS]` 位置的输出激活作为整段文本的全局表征。

#### 核心结果、效率消融与局限

- **标志性结果**：在 ImageNet 分类基准上，**零样本 CLIP 直接超越了在 120 万张 ImageNet 标注图像上全监督训练的 ResNet-50**。
- **训练目标消融实验**：如果放弃对比排序，改为直接从图像预测对应文本（例如自回归 Transformer 语言模型或词袋预测），计算效率会大幅下降。如下图所示，在达到同等零样本 ImageNet 准确率时，词袋预测（Bag of Words Prediction）相比自回归 Transformer 语言模型快 $3\times$，而 CLIP 风格的对比目标（Bag of Words Contrastive）又比词袋预测再快 $4\times$（累计约 $12\times$ 的样本与算力效率优势）。

![CLIP 计算效率消融曲线：在相同已处理图像数量下，对比目标（绿线）在零样本 ImageNet 准确率上较词袋预测（橙线）提速 4 倍，较自回归 Transformer 语言模型（蓝线）累计提速 12 倍](/assets/images/clip-efficiency.png)

**CLIP 小结**：

- 图像编码捕获了由（含噪）文本监督信号定义的高层语义。
- 其关键工程决策（中心裁剪、固定低分辨率、全局池化）是面向图像分类任务选定的，**缺乏细粒度空间保留能力**。
- 技术瓶颈在于强依赖超大 Batch Size，且 Softmax 归一化必须跨越整个全局批次完成。

---

### SigLIP：基于 Sigmoid 损失的高效图文预训练

代表论文：[Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343)

#### 目标函数重构：从多分类到逐对二分类

- **CLIP 目标**：在全局批次内执行**多分类任务**，判别配对的 `(text, image)` 相对于所有其他负样本 `(text, image')` 的相对概率，分母强耦合全批次所有样本。
- **SigLIP 目标**：改为纯粹的**逐对二分类任务**（Binary Classification），独立判断任意一对 `(text, image)` 是否语义对齐。

设 L2 归一化后的图像嵌入为 $\mathbf{z}_{\text{img}} \in \mathbb{R}^{n \times d}$、文本嵌入为 $\mathbf{z}_{\text{txt}} \in \mathbb{R}^{n \times d}$，可学习温度为 $\tau = \exp(t')$、可学习偏置为 $b$，配对标签 $z_{ij} = +1$（当 $i = j$）或 $-1$（当 $i \neq j$），则 SigLIP 的逐对 Sigmoid 损失定义为：

$$
\mathcal{L}_{\text{SigLIP}} = -\frac{1}{n} \sum_{i=1}^{n} \sum_{j=1}^{n} \log \frac{1}{1 + \exp\big(-z_{ij}(\tau \cdot \mathbf{z}_{\text{img}, i}^\top \mathbf{z}_{\text{txt}, j} + b)\big)}
$$

以下是论文 Algorithm 1 与讲义给出的核心伪代码（原样保留）：

```python
# img_emb    : image model embedding [n, dim]
# txt_emb    : text model embedding [n, dim]
# t_prime, b : learnable temperature and bias
# n          : mini-batch size

t = exp(t_prime)
zimg = l2_normalize(img_emb)
ztxt = l2_normalize(txt_emb)
logits = dot(zimg, ztxt.T) * t + b
labels = 2 * eye(n) - ones(n) # -1 with diagonal 1
l = -sum(log_sigmoid(labels * logits)) / n
```

![SigLIP Algorithm 1 伪代码：引入可学习温度与偏置项，通过逐元素 log_sigmoid 计算成对二分类损失](/assets/images/siglip-code.png)

#### 数据集、分布式并行与批次解耦

- **WebLI 数据集**（见 [PaLI 论文](https://arxiv.org/pdf/2209.06794)）：
  - 包含 $O(10^9)$（十亿量级）从互联网抓取的 `(image, text)` 图文对。
  - 利用自动 OCR 提取图像内部文字作为补充文本信号。
  - 经严格质量过滤后仅保留质量最高的 **10%** 子集。
  - 覆盖 **100 种语言**。
- **训练效率对比**：
  - **CLIP**：在 **256 颗 TPUv3** 上训练 **10 天**。
  - **SigLIP**：仅在 **32 颗 TPUv4** 上训练 **5 天**（整体集群 FLOP/s 显著低于 256 颗 TPUv3），训练速度大幅领先。
- **内存高效的分块分布式并行**（Chunked Implementation）：由于 Sigmoid 损失对矩阵每个元素完全可加，不再需要像 Softmax 那样先在跨设备间 `All-Gather` 构造完整的 $n \times n$ 大矩阵。如下图所示，各设备只需在本地保存自身负责的图像嵌入分块，通过环形通信依次轮换文本嵌入分块，逐步累加局部损失（33% $\to$ 66% $\to$ 100%），最后做一次标量级跨设备求和（Cross Device $\Sigma$）即可得到与全批次完全等价的精确梯度。

![SigLIP 分块跨设备并行示意图：3 台设备各自持有局部图像嵌入，逐轮交换文本嵌入分块并累加对角正样本与非对角负样本的 Sigmoid 损失，最终经跨设备求和完成全批次精确损失计算](/assets/images/siglip-parallelism.png)

- **Batch Size 解耦优势**：
  - 彻底将损失函数本身与全局 Batch Size 解耦。
  - 在 **Batch Size $< 16\text{K}$** 的中小批次下，效果显著优于 CLIP。
  - 架构上可扩展至高达 **1M** 的超大 Batch Size，但实验表明 **32K** 已足够达到近乎饱和的性能。

---

## 将视觉编码注入大语言模型：LLaVA 系列

有了 CLIP 与 SigLIP 这类强大的视觉编码器后，下一个核心工程问题是：**如何把连续的视觉特征无缝注入已预训练好的大语言模型中，使其具备指令遵循与多模态推理能力？**

### LLaVA：视觉指令微调

代表论文：[Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485)

LLaVA（Large Language and Vision Assistant）确立了现代视觉语言模型（VLM）的极简范式：

- **视觉编码器**：CLIP（`ViT-L/14`）。
- **文本解码器**：[Vicuna](https://www.lmsys.org/blog/2023-03-30-vicuna/)（基于 ShareGPT 对话数据微调得到的 LLaMA 模型）。

#### 基于 GPT-4 的视觉指令数据合成

早期多模态领域缺乏高质量的指令遵循对话数据。LLaVA 团队利用纯文本大模型的强推理能力绕过了人工标注瓶颈：

- 以 **MS COCO** 为原始图像源，每张图像均带有人工众包描述（Mechanical Turk Captions）以及物体类别与边界框坐标（Bounding Boxes）。
- 将图像的文字描述与检测框坐标作为纯文本上下文填入 Prompt，输入 **GPT-4**，令其自动生成三类响应：多轮对话（Conversation）、细节描述（Detailed Description）与复杂推理问答（Complex Reasoning）。
- 将 GPT-4 生成的文本重新与原始图像配对，构建出 **158K** 条高质量多模态指令微调样本。

![LLaVA 数据合成示例：将 MS COCO 图像的文字描述（Captions）与物体边界框坐标（Boxes）作为上下文提示纯文本 GPT-4，生成对话、细节描述与复杂推理三类指令响应](/assets/images/llava-gen.png)

#### 极简投影架构与两阶段训练

- **模型结构**：使用 CLIP（`ViT-L/14`）将输入图像 $\mathbf{X}_v$ 编码为网格视觉特征 $\mathbf{Z}_v$，随后仅通过一个**可学习线性投影矩阵** $\mathbf{W}$ 将视觉特征直接映射到语言模型的词嵌入空间：

$$
\mathbf{H}_v = \mathbf{W} \cdot \mathbf{Z}_v
$$

  再将投影后的视觉 Token 序列 $\mathbf{H}_v$ 与文本指令嵌入 $\mathbf{H}_q$ 拼接，一并送入语言模型 $f_\phi$ 自回归生成回复 $\mathbf{X}_a$。相较于同期结构复杂的 Flamingo（门控交叉注意力）与 BLIP-2 的 Q-Former，这种单一线性层映射极为简洁且易于端到端扩展。

![LLaVA 架构图：视觉编码器提取图像特征 Z_v，经线性投影矩阵 W 映射为语言嵌入空间向量 H_v，与文本指令嵌入 H_q 拼接送入语言模型 f_phi 生成回复 X_a](/assets/images/llava-architecture.png)

- **两阶段训练策略**：
  - **Stage 1（特征对齐阶段，Alignment）**：冻结视觉编码器与语言模型参数，**仅训练线性投影矩阵** $\mathbf{W}$。
  - **Stage 2（端到端微调阶段，Fine-tuning）**：继续冻结视觉编码器，**联合训练投影矩阵** $\mathbf{W}$ **与语言模型** $f_\phi$。

![LLaVA 对话推理示例（Extreme Ironing）：面对行驶中的黄色出租车车尾烫衣服的奇特场景，LLaVA 能像 GPT-4 一样准确指出反常之处并进行连贯推理，显著优于 BLIP-2 与 OpenFlamingo](/assets/images/llava-example.png)

---

### LLaVA-OneVision：统一单图、多图与视频理解

代表论文：[LLaVA-OneVision: Easy Visual Task Transfer](https://arxiv.org/pdf/2408.03326)

**LLaVA-OneVision** 是 LLaVA 系列继 LLaVA 1.5 与 LLaVA-NeXT 之后的集大成版本，核心目标是用单一模型无缝统一**单图**（Single Image）、**多图**（Multi-Image）与**视频**（Video）三大视觉场景。

![LLaVA-OneVision 统一架构：SigLIP 视觉编码器 g_psi + 2 层 MLP 投影器 p_theta + Qwen-2 语言模型 f_phi，统一承接单图、多图与视频输入](/assets/images/llava-onevision.png)

#### 模型组件升级

- **视觉编码器**：升级为 **SigLIP**（同时利用最后一层 Transformer 前后的网格特征，兼顾底层细节与高层语义）。
- **文本解码器**：升级为 **Qwen-2**（最大扩展至 **72B**）。
- **投影器**（Projector）：由单层线性变换升级为 **2 层 MLP**（$p_\theta$）。

#### AnyRes 高分辨率切分与三模态 Token 预算均衡

保留高分辨率细节对文档理解与 OCR 等任务至关重要；而 CLIP 式的暴力缩放加中心裁剪（$336 \times 336$）会丢失大量高频文字与细小目标。

- **AnyRes 策略**（最早引入于 [LLaVA 1.5 / Improved LLaVA](https://static.hliu.cc/files/llava/improved_llava.pdf)）：
  - 将任意高分辨率原图切分为 $a \times b$ 个网格子图（每个子图匹配视觉编码器的原生分辨率，例如 SigLIP 的 $384 \times 384$，对应 $27 \times 27 = 729$ 个 Token），同时将整张原图缩放为一张基础缩略图以保留全局上下文，分别编码后拼接特征。
  - 当原图分辨率过高导致切分后的总 Token 数超出预算时，在特征空间对子图网格执行**双线性插值**（Bilinear Interpolation）进行空间压缩，再展平送入 LLM。

![LLaVA-OneVision AnyRes 高分辨率处理流程：高分辨率原图一方面切分为网格子图经编码与双线性插值空间压缩，另一方面缩放为全局缩略图独立编码，最后展平拼接输入 LLM](/assets/images/llava-onevision-anyres.png)

- **三类视觉输入的统一 Token 预算策略**：工程核心目标是让单图、多图、视频三种模态产生的视觉 Token 总长度落在大致相同的区间，从而防止某一模态在联合训练中因序列过长主导梯度：
  - **单图**（Single Image）：分配最高空间分辨率，采用 $1$ 张全局缩略图 $+ N$ 张局部切块（$729 + N \times 729$，上限 $(1 + 9) \times 729 = 7{,}290$ Tokens）。
  - **多图**（Multi-Image）：每张图像采用基础分辨率（$N \times 729$，上限 $12 \times 729 = 8{,}748$ Tokens）。
  - **视频**（Video）：对每帧执行空间池化，采用更低分辨率表征（每帧 $196$ Tokens，采样上限 $32$ 帧对应 $32 \times 196 = 6{,}272$ Tokens）。

![LLaVA-OneVision 三模态 Token 配比策略：单图上限 7,290 Tokens、多图上限 8,748 Tokens、视频上限 6,272 Tokens，实现跨模态序列长度均衡](/assets/images/llava-onevision-modalities.png)

#### 数据配方与由易到难的课程训练

LLaVA-OneVision 秉持**质量重于数量**（Quality over Quantity）的数据策展理念，将绝大部分研发精力投入高信噪比任务特定数据与合成数据的配比设计：

- **Single-Image 3.2M 配方**：涵盖通用对话与问答（General 36.1%）、文档/图表/屏幕理解（Doc/Chart/Screen 20.6%）、数学与视觉推理（Math/Reasoning 20.1%）、纯语言指令保持（Language 14.3%）及通用 OCR（General OCR 8.9%）。

![LLaVA-OneVision 单图 3.2M 数据集构成饼图与明细：General 36.1%、Doc/Chart/Screen 20.6%、Math/Reasoning 20.1%、Language 14.3%、General OCR 8.9%](/assets/images/llava-onevision-data-1.png)

- **OneVision 1.6M 混合配方**：聚焦跨模态迁移，由多图理解（Multi-Image 43.0%）、精选单图回放（Single-Image 31.2%）与多源视频理解（Video 25.9%）组成。

![LLaVA-OneVision OneVision 1.6M 混合数据集构成饼图与明细：Multi-Image 43.0%、Single-Image 31.2%、Video 25.9%](/assets/images/llava-onevision-data-2.png)

训练流程遵循**由易到难**（Easier to Harder）的渐进式课程学习设计，完整超参数与阶段配置如下表所示（转录自讲义训练总表）：

| 维度 | 配置项 | Stage-1（图文对齐） | Stage-1.5（高质量知识学习） | Stage-2：Single-Image（指令微调） | Stage-2：OneVision（多图与视频微调） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **视觉** | 分辨率 | $384$ | $384 \times \{2\times 2, 1\times\{2,3\}, \{2,3\}\times 1\}$ | $384 \times \{\{1\times 1\}, \dots, \{6\times 6\}\}$ | $384 \times \{\{1\times 1\}, \dots, \{6\times 6\}\}$ |
| **视觉** | 视觉 Token 上限 | $729$ | $\text{Max } 729 \times 5$ | $\text{Max } 729 \times 10$ | $\text{Max } 729 \times 10$ |
| **数据** | 数据集来源 | LCS | 高质量图像（Sec. 4.1） | 单图指令（Sec. 4.2） | 单/多图与视频（Sec. 4.2） |
| **数据** | 样本量 | 558K | 4M | 3.2M | 1.6M |
| **模型** | 可训练模块 | 仅 Projector | Full Model（全参数） | Full Model（全参数） | Full Model（全参数） |
| **模型** | 0.5B / 7.6B / 72.7B 可训参数量 | 1.8M / 20.0M / 72.0M | 0.8B / 8.0B / 73.2B | 0.8B / 8.0B / 73.2B | 0.8B / 8.0B / 73.2B |
| **训练** | Batch Size | 512 | 256 / 512 | 256 / 512 | 256 / 512 |
| **训练** | 视觉编码器学习率 $\psi_{\text{vision}}$ | $1\times 10^{-3}$ | $2\times 10^{-6}$ | $2\times 10^{-6}$ | $2\times 10^{-6}$ |
| **训练** | 投影器与 LLM 学习率 $\{\theta_{\text{proj}}, \phi_{\text{LLM}}\}$ | $1\times 10^{-3}$ | $1\times 10^{-5}$ | $1\times 10^{-5}$ | $1\times 10^{-5}$ |
| **训练** | Epoch | 1 | 1 | 1 | 1 |

![LLaVA-OneVision 三阶段训练配方总表：从 Stage-1 对齐、Stage-1.5 高质量知识注入到 Stage-2 单图及 OneVision 指令微调的完整分辨率、数据量与学习率调度](/assets/images/llava-onevision-training.png)

#### 跨模态能力迁移

在统一视觉表示下，单一场景习得的能力能够自然迁移到更复杂的多图和视频场景中：

- **单图图表 $\to$ 多图联合推理**：在单图上学习几何示意图与统计表格理解后，模型能泛化至跨图联合计算（例如从左图读取扇形半径 $r = 11$ 与圆心角 $\theta = 40^\circ$ 计算面积，再查右图价格表得到 Allstate 单位面积保费 63 美元，最终算出总保费）。

![跨模态迁移示例 S1：模型将单图几何与表格理解能力泛化至多图联合计算，准确求出扇形房屋投保总费用](/assets/images/llava-onevision-transfer-s1.png)

- **单图 OCR + 多图关系推理 $\to$ GUI 智能体**：将单图上的文字识别能力与多图间的状态变化推理结合，直接迁移到移动端图形用户界面（GUI）Agent 操作序列理解任务中。

![跨模态迁移示例 S2：结合单图 OCR 与多图状态差异推理，模型准确还原四张手机应用商店截图之间的三步点击操作流程](/assets/images/llava-onevision-transfer-s2.png)

- **单图视觉提示 $\to$ 视频指代理解**：在单图上学会识别用户画圈高亮（Visual Prompting）的目标后，能够直接迁移到足球比赛视频帧中，精准追踪并描述被高亮标记的 10 号白衣球员。

![跨模态迁移示例 S8：单图视觉画圈提示能力直接泛化到足球比赛视频帧序列，准确识别并描述被高亮追踪的球员](/assets/images/llava-onevision-transfer-s8.png)

**LLaVA-OneVision 小结**：

- 奠定了“视觉编码器 + 投影器 + 语言模型”的标准 VLM 工程模板。
- 绝大多数性能收益来自精细的数据策展（高度依赖合成数据与任务特化数据）。
- 坚持完全开源，公开了模型权重与完整训练数据配方。

---

## 原生动态分辨率与三维位置编码：Qwen-VL 系列演进

与 LLaVA 系列通过切分网格子图（AnyRes）逼近高分辨率不同，Qwen-VL 系列历经三代架构演进，走出了一条**原生动态分辨率 + 3D 旋转位置编码 + 跨层视觉注入**的系统路线。

### Qwen-VL

代表论文：[Qwen-VL: A Versatile Vision-Language Model](https://arxiv.org/abs/2308.12966)

#### 架构设计

- **视觉编码器**：采用 [OpenCLIP](https://arxiv.org/abs/2212.07143) 的 `ViT-bigG`（$14 \times 14$ Patch；注：讲义脚本原文笔误记为 `ViT-bigC`）。
- **视觉-语言适配器**（Adaptor）：采用**单层交叉注意力**（Cross-Attention）结构，引入 **2D 位置编码**，通过 256 个可学习查询嵌入（Learnable Query Embeddings）将任意图像特征压缩映射为**固定长度 256 个 Token**。
- **结构化特殊词元**：显式引入 `<img>`、`<box>`、`<ref>` 等特殊控制 Token，将视觉定位（Grounding）与指代理解统一为文本序列生成。

#### 三阶段训练流水线

![Qwen-VL 三阶段训练架构图：Stage 1 冻结 QwenLM 训练 ViT 与 CrossAttn；Stage 2 提高分辨率并解冻全参数；Stage 3 冻结 ViT 进行多轮对话微调](/assets/images/qwen-vl-stages.png)

- **Stage 1（预训练）**：使用大规模低质量弱监督图文对（原始 5B 经清洗保留 1.4B，保留率 28%）；**冻结语言模型**，仅训练视觉编码器与交叉注意力适配器。

| 语言 | 数据集 | 原始规模 | 清洗后规模 | 保留比例 |
| :--- | :--- | :--- | :--- | :--- |
| English | LAION-en | 2B | 280M | 14% |
| English | LAION-COCO | 600M | 300M | 50% |
| English | DataComp | 1.4B | 300M | 21% |
| English | Coyo | 700M | 200M | 28% |
| English | CC12M | 12M | 8M | 66% |
| English | CC3M | 3M | 3M | 100% |
| English | SBU | 1M | 0.8M | 80% |
| English | COCO Caption | 0.6M | 0.6M | 100% |
| Chinese | LAION-zh | 108M | 105M | 97% |
| Chinese | In-house Data（内部数据） | 220M | 220M | 100% |
| **总计** | **Total** | **5B** | **1.4B** | **28%** |

![Qwen-VL Stage 1 预训练数据清洗统计表：5B 原始中英文图文对经清洗后保留 1.4B（总保留率 28%）](/assets/images/qwen-vl-stage1.png)

- **Stage 2（多任务预训练）**：切换到更高质量的任务特定数据，提升输入图像分辨率；**放开全部参数**（ViT + CrossAttn + QwenLM）联合训练。

| 任务类型 | 样本数 | 数据集构成 |
| :--- | :--- | :--- |
| Captioning（图像描述） | 19.7M | LAION-en & zh, DataComp, Coyo, CC12M & 3M, SBU, COCO, In-house Data |
| VQA（视觉问答） | 3.6M | GQA, VGQA, VQAv2, DVQA, OCR-VQA, DocVQA, TextVQA, ChartQA, AI2D |
| Grounding（目标定位） | 3.5M | GRIT |
| Ref Grounding（指代定位） | 8.7M | GRIT, Visual Genome, RefCOCO, RefCOCO+, RefCOCOg |
| Grounded Cap.（定位描述） | 8.7M | GRIT, Visual Genome, RefCOCO, RefCOCO+, RefCOCOg |
| OCR（文字识别） | 24.8M | SynthDoG-en & zh, Common Crawl pdf & HTML |
| Pure-text Autoregression（纯文本自回归） | 7.8M | In-house Data |

![Qwen-VL Stage 2 多任务预训练数据配比表：覆盖图像描述、VQA、目标定位、指代定位、OCR 与纯文本自回归共 7 大类任务](/assets/images/qwen-vl-stage2.png)

- **Stage 3（监督微调，SFT）**：使用多模态对话与指令遵循数据；**冻结视觉编码器**，仅训练适配器与语言模型。

![Qwen-VL 多模态能力示例：基于边界框坐标的区域人物识别、医院楼层指引双语问答、多图城市对比、代码截图除错、目标检测框标注及整段论文摘要 OCR](/assets/images/qwen-vl-examples.png)

---

### Qwen2-VL

代表论文：[Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191)

Qwen2-VL 摒弃了固定长度 256 Token 的瓶颈式压缩器，引入了**原生动态分辨率**与**多模态旋转位置编码**两项关键架构革新。

![Qwen2-VL 整体架构：将不同原始宽高比的网页长图（11,427 Tokens）、数学公式条（8 Tokens）、横屏照片（1,125 Tokens）与 16 秒视频（2,208 Tokens）按原生分辨率直接送入视觉编码器，输出变长视觉 Token 序列喂给 QwenLM 解码器](/assets/images/qwen2-vl-architecture.png)

#### 原生动态分辨率视觉编码器

- **规模与初始化**：采用更大规模的 **675M 参数 ViT**；视觉编码器初始化自高质量数据过滤网络 [DFN](https://arxiv.org/abs/2309.17425)，语言模型底座初始化自 **Qwen2**。
- **动态分辨率机制**（Dynamic Resolution）：直接按任意原生宽高比将图像输入 ViT（不再强行裁切或缩放到固定正方形）。
- **空间压缩换算**：图像先经 `ViT/14`（$14 \times 14$ 像素 Patch）编码，随后用简单的 MLP 将相邻 $2 \times 2$ 个 Patch 压缩合并为 1 个视觉 Token（即每 $28 \times 28$ 像素对应 1 个 Token）：
  - 以一个 $224 \times 224$ 的图像块为例，经 `ViT/14` 得到 $16 \times 16 = 256$ 个 Patch，经 $2 \times 2$ 空间合并后压缩为 $8 \times 8 = 64$ 个空间 Token，加上起止边界特殊 Token 后共计 **66 个 Token**。
  - 在架构图示例中：宽 $1092 \times$ 高 $8204$ 的网页长图直接映射为 $(1092/28) \times (8204/28) = 39 \times 293 = 11{,}427$ 个视觉 Token；宽 $224 \times$ 高 $28$ 的单行数学公式条仅占用 $8 \times 1 = 8$ 个 Token，彻底消除无意义的填充浪费。
- **视频输入**：按 **2 帧/秒**（2 frames/sec）采样，并将相邻两帧做时间维度融合，单条视频输入上限控制为 **16,384 Tokens**。

#### 多模态旋转位置编码（M-RoPE）

为了在同一个 Transformer 中自然表达 1D 文本、2D 图像和 3D 视频的时空结构，Qwen2-VL 提出了**多模态旋转位置编码**（Multimodal Rotary Position Embedding, M-RoPE）：

- 将传统 1D RoPE 的旋转嵌入维度拆分为**时间**（Time）、**高度**（Height）与**宽度**（Width）三个独立轴分量。
- **文本 Token**：三轴位置 ID 完全相等（如图中 `(4, 4, 4), (5, 5, 5), (6, 6, 6), ...`），严格退化为标准 1D RoPE。
- **图像 Token**：时间轴 ID 保持恒定，高度轴与宽度轴分别编码每个视觉 Token 在二维网格中的行列坐标。
- **视频 Token**：时间轴随帧序递增，同时保留每帧内部完整的二维空间网格坐标（如图中第 0、1、2 帧分别对应 `(0, h, w)`、`(1, h, w)`、`(2, h, w)`）。

![Qwen2-VL 多模态旋转位置编码（M-RoPE）示意图：将 RoPE 向量拆分为 (Time, Height, Width) 三轴，视频帧编码三维时空坐标，紧随其后的文本 Token 三轴取相同递增索引以退化为标准 1D RoPE](/assets/images/qwen2-vl-mrope.png)

#### 三阶段训练与综合能力

训练流程延续了 Qwen-VL 的三阶段范式：

- **Stage 1**：仅训练视觉编码器，完成跨模态语义对齐。
- **Stage 2**：解锁并训练全部参数。
- **Stage 3**：在指令遵循数据集上训练语言模型（冻结视觉编码器）。

![Qwen2-VL 综合多模态能力展示：涵盖通用对话、多轮视频理解、目标定位、多语言 OCR、超长文档解析、数学与代码求解、实时对话、公式识别、函数调用（Function Calling）及移动端 UI 交互](/assets/images/qwen2-vl-capabilities.png)

---

### Qwen3-VL

代表论文：[Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631)

Qwen3-VL 在 Qwen2-VL 原生动态分辨率框架之上，结合新一代 Dense/MoE 语言基座，引入了交错式 M-RoPE、显式文本时间戳、DeepStack 跨层视觉注入及四阶段超长上下文预训练。

![Qwen3-VL 整体架构图：接入 Qwen3 Dense/MoE 解码器，在视频帧间插入 <0.0 seconds> 等显式文本时间戳，并通过右侧 DeepStack 机制将视觉特征多层级注入 LLM Block 1、2、3 等多个网络层](/assets/images/qwen3-vl.png)

#### 语言底座与视觉编码核心升级

- **语言模型底座**：基于 **Qwen-3 系列模型**，同时覆盖稠密模型（Dense）与高达 **235B-A22B**（总参 235B、激活 22B）的混合专家（MoE）架构，原生支持高达 **256K** 的超长上下文理解。
- **视觉编码器**：升级为 **SigLIP-2**（[arXiv:2502.14786](https://arxiv.org/pdf/2502.14786)，主体架构与 SigLIP 一致）。
- **交错式 M-RoPE**（Interleaved MRoPE）：在 Qwen2-VL 中，时间、宽度、高度三轴按连续块排列（`[t t t t w w w w h h h h]`），导致时间轴集中占据低频分量，而空间宽高被挤向高频分量；Qwen3-VL 将三轴改为**频段交错排布**：

```text
Qwen2-VL (Block-wise MRoPE):  [t t t t w w w w h h h h]
Qwen3-VL (Interleaved MRoPE): [t w h t w h t w h t w h]
```

  使时间、宽度、高度三个轴均匀分布于所有低频与高频频段，显著改善长视频与大尺寸图像的位置外推一致性。
- **显式视频时间戳**：不再将时间刻度隐式塞入位置编码，而是直接以**独立文本格式 Token**（例如 `<0.0 seconds>`、`<4.0 seconds>`）穿插在视频帧特征之前，提升精准时间定位能力。
- **平方根归一化逐 Token 损失**（Square-root-normalized per-token loss）：由于单条视频样本包含极长的 Token 序列，若按普通逐 Token 平均损失训练，长视频梯度会压倒短文本与单图样本；采用平方根归一化权重可有效平衡纯文本与多模态数据的损失贡献。
- **DeepStack 跨层融合适配器**：引入 [DeepStack](https://arxiv.org/abs/2406.04334) 思想，不再仅仅将视觉特征输入 LLM 的第 1 层，而是通过跨层融合将不同层级的视觉表示分别注入 LLM 的多个底层与中层 Transformer Block，保留更丰富的多尺度视觉细节。

#### 四阶段预训练与后训练体系

Qwen3-VL 的预训练严格划分为四个渐进阶段（从 8K 逐步拉升至 256K 上下文）：

| 阶段 | 训练目标（Objective） | 可训练参数（Training） | Token 预算（Token Budget） | 序列长度（Sequence Length） |
| :--- | :--- | :--- | :--- | :--- |
| **S0** | Vision-Language Alignment（图文对齐） | Merger（适配器） | 67B | 8,192 |
| **S1** | Multimodal Pre-Training（多模态预训练） | All（全参数） | ~1T | 8,192 |
| **S2** | Long-Context Pre-Training（长上下文预训练） | All（全参数） | ~1T | 32,768 |
| **S3** | Ultra-Long-Context Adaptation（超长上下文适应） | All（全参数） | 100B | 262,144 |

![Qwen3-VL 四阶段预训练调度表：涵盖 S0 适配器对齐（67B, 8K）至 S1（~1T, 8K）、S2（~1T, 32K）与 S3（100B, 262K）全参数训练](/assets/images/qwen3-vl-pretraining.png)

- **后训练**（Post-training）：结合长思维链（Long CoT）监督微调（SFT）、知识蒸馏（Knowledge Distillation）以及强化学习（RL），产出了 `thinking` 与 `instruct` 双模式能力。

![Qwen3-VL-235B-A22B 与 Gemini 2.5 Pro、OpenAI GPT-5、Claude Opus 4.1 的全维度多模态评测对比表：覆盖 STEM 推理、通用 VQA、文档与 OCR、2D/3D 定位、具身空间理解、多图、视频、工具感知、多模态编程与多模态 Agent 基准](/assets/images/qwen3-vl-results.png)

**Qwen3-VL 小结**：

- 实现了开源与闭源阵营中的前沿 SOTA 性能。
- 背后投入了极大规模的数据工程工作（但技术报告中未披露大量数据配方细节）。
- 引入了多项看似细微却对长上下文与多模态平衡至关重要的架构改进（Interleaved MRoPE、显式时间戳、DeepStack、平方根损失归一化）。
- 充分验证了多模态方向持续 Scale Up（参数规模与上下文长度双扩展）的红利。

---

## 迈向全模态统一：Chameleon 与离散视觉词表

代表论文：[Chameleon: Mixed-Modal Early-Fusion Foundation Models](https://arxiv.org/pdf/2405.09818)

### 从适配器路线到混合模态早期融合

前文讨论的所有视觉语言模型（LLaVA、Qwen-VL 系列）均遵循同一套范式：使用连续视觉编码器（CLIP 或 SigLIP）提取特征，再通过投影器注入大语言模型。这条路线的根本短板在于：**只能理解图像，无法原生生成图像**（若要具备图像生成能力，通常必须外接独立的扩散模型管线）。

**Chameleon** 采取了彻底不同的**混合模态早期融合**（Mixed-Modal Early-Fusion）方案：将文本与图像全部转化为同一离散词表空间中的**离散 Token**（Discrete Tokens），使用同一个自回归 Transformer 模型以完全统一的方式完成任意图文交错的理解与生成。

![Chameleon 混合模态早期融合架构：(a) 混合模态预训练阶段通过图像分词器将图像转为离散 Token 与文本交错输入自回归模型；(b) 混合模态生成阶段以统一自回归方式同时生成文本 Token 与图像 Token，后者经图像反分词器还原为像素图像](/assets/images/chameleon.png)

![Chameleon 混合模态交错生成示例：面对“展示几种奇特鸟类并简介”的提示，模型在单次自回归生成流中无缝穿插输出自然语言介绍与巨嘴鸟、海鹦、红腹锦鸡三张生成图像](/assets/images/chameleon-example.png)

### 离散视觉分词器：VQ-VAE

参考图像离散分词与重建工作：[Make-A-Scene / VQGAN](https://arxiv.org/pdf/2203.13131) 与 [VQ-VAE (Vector Quantized Variational Autoencoder)](https://arxiv.org/pdf/1711.00937)。

- **核心差异**：为了让自回归 Transformer 能够像预测下一个文本词元一样采样生成图像，视觉编码器必须把图像映射为**离散 Token ID**（而非连续浮点特征向量）。
- **VQ-VAE 基本原理**：
  1. 连续编码器 $q_\phi(z \mid x)$ 将输入图像 $x$ 映射为空间网格形式的连续潜在特征 $z_e(x)$。
  2. **向量量化**（Vector Quantization）：维护一个可学习的离散码本（Codebook）$E \in \mathbb{R}^{K \times D}$（包含 $K$ 个维度为 $D$ 的嵌入向量 $\mathbf{e}_1, \dots, \mathbf{e}_K$），对网格中每个连续特征向量查找欧氏距离最近的码字索引：

$$
z_q = \mathbf{e}_k, \quad k = \arg\min_{j \in \{1, \dots, K\}} \| z_e(x) - \mathbf{e}_j \|_2
$$

  3. 解码器 $p_\theta(x \mid z_q)$ 将量化后的离散特征重建回像素图像，联合最小化重建损失与向量量化损失：

$$
\mathcal{L} = \mathcal{L}_{\text{recon}} + \mathcal{L}_{\text{vq}}
$$

     其中 $\mathcal{L}_{\text{recon}}$ 为像素重建损失（例如 L1 或 L2 损失），$\mathcal{L}_{\text{vq}}$ 包含码本更新项与编码器承诺损失项（Commitment + Codebook Loss）。

![VQ-VAE 工作原理图：输入图像经编码器映射为连续潜在特征网格，在可学习码本 E 中执行最近邻查找得到离散索引矩阵，最后经解码器重建原图并最小化重建与向量量化联合损失](/assets/images/vq-vae.png)

- **Chameleon 分词器配置**：
  - 将每张 $512 \times 512$ 分辨率的图像编码为 **$1{,}024$ 个离散视觉 Token**（即 $32 \times 32$ 空间网格），视觉码本大小为 **$8{,}192$**。
  - 重新训练了一套统一涵盖文本子词与视觉离散码字的 **BPE 分词器**（Tokenizer）。

### 预训练配比与跨模态训练稳定性

- **两阶段大规模预训练**：
  - **Stage 1（占 80% 训练预算）**：大规模无监督混合模态预训练，涵盖 **2.9T 纯文本 Tokens**、**1.5T 图文配对 Tokens** 与 **400B 图文交错 Tokens**。
  - **Stage 2（占 20% 训练预算）**：由 50% Stage 1 数据与 50% 高质量精选数据混合构成。
- **跨模态训练稳定性难题**（Training Stability）：
  - **根因**：文本 Token 的条件分布通常具有**低熵**（Low Entropy）特性，而离散图像 Token 因像素空间高度局部冗余而具有**高熵**（High Entropy）特性。当两者共享同一套 Transformer 权重与输出 Softmax 层联合优化时，两种模态在梯度量级与竞争动态上严重失衡，极易触发**激活范数失控增长**（Norm Growth）与 **Logit 漂移**（Logit Drift）导致的训练崩溃。
  - **核心修复手段**：
    1. **QK-Norm**：在多头注意力计算点积前对 Query 和 Key 施加归一化，严格限制注意力分数尺度，防止范数爆炸。
    2. **z-loss 正则化**：在标准交叉熵损失中附加输出 Logit 配分函数对数的平方惩罚项 $\lambda_z \log^2 Z$（其中 $Z = \sum_v \exp(o_v)$），抑制共享输出头中不同模态 Logit 的无界漂移。

**Chameleon 小结**：

- **极其优雅**：仅凭纯离散 Token 的统一自回归建模，即可同时完成多模态理解与生成。
- **性能存在瓶颈**：**离散量化不可避免地造成高频视觉信息损失**——在依赖精细像素还原的任务（尤其是密集文本 OCR）上明显落后于连续视觉编码器路线。
- **工程难度高**：在单一骨干网络中稳定联合训练分布特性截然不同的多种模态极具挑战。

---

## 主流多模态架构范式横向对比

| 模型 | 视觉编码器 | 视觉表示形态 | 视觉-语言接口 | 分辨率处理策略 | 语言底座 | 原生图像生成 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CLIP** | ResNet-50 / `ViT-L/14@336px` | 连续全局向量 | 双塔对比对齐（Softmax） | 缩放到短边 336 + 中心裁剪 | GPT-2 (63M) | 否 |
| **SigLIP** | ViT | 连续全局向量 | 双塔逐对二分类（Sigmoid） | 固定分辨率 | Text Transformer | 否 |
| **LLaVA** | CLIP (`ViT-L/14`) | 连续 Patch 网格 | 单层线性投影矩阵 $\mathbf{W}$ | 固定 $336 \times 336$ | Vicuna (LLaMA) | 否 |
| **LLaVA-OneVision** | SigLIP | 连续多层网格 | 2 层 MLP 投影器 | AnyRes 网格切分 + 双线性插值 | Qwen-2 (最高 72B) | 否 |
| **Qwen-VL** | OpenCLIP `ViT-bigG` | 连续压缩特征 | 单层交叉注意力（固定 256 Tokens） | 阶段性提升固定分辨率 | QwenLM | 否 |
| **Qwen2-VL** | DFN 初始化 ViT (675M) | 连续变长网格 | $2\times 2$ 空间合并 MLP + M-RoPE | 原生动态分辨率 | Qwen2 | 否 |
| **Qwen3-VL** | SigLIP-2 | 连续多尺度网格 | DeepStack 跨层融合 + 交错 M-RoPE | 原生动态分辨率 + 显式视频时间戳 | Qwen-3 Dense/MoE (最高 235B-A22B) | 否 |
| **Chameleon** | VQ-VAE (码本 8,192) | 离散 Token ID | 统一联合 BPE 词表（早期融合） | 固定 $512 \times 512 \to 1{,}024$ Tokens | 混合模态自回归 Transformer | **是** |

---

## 全讲总结

- **前沿演进方向**：当代前沿基础模型已被默认要求具备**原生多模态与全模态**（Natively Multimodal / Omni）能力。
- **核心建模挑战**：多模态系统的第一性难题始终是**如何高效编码非文本模态**。
- **理解与生成的内在张力**：视觉**理解**更看重抽象的高层语义表征，而视觉**生成**同时要求像素级的细粒度高频细节重建，二者对视觉表征提出了不同乃至相互冲突的要求。
- **多模态训练平衡**：图像与视频信号的信息密度远低于文本，如何在训练目标、序列长度配比与正则化（如平方根损失归一化、QK-Norm、z-loss）上平衡视觉与文本信号，是维持大规模训练稳定性的关键。
- **混合收敛路线**：结合连续特征理解与高保真生成的优势，**连续视觉编码器 + 统一 Transformer 主干 + 扩散模型生成模块**成为兼具强理解与高质量生成的重要架构方向。
