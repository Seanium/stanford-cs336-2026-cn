本讲聚焦**多模态基础模型（Multimodal Foundation Models）**的系统设计与演进脉络。在前十六讲中，我们围绕“文本输入 $\Rightarrow$ 文本输出”的纯语言模型（LLM）完成了从分词、架构、硬件内核、并行缩放、推理优化到后训练对齐的全栈探讨；而在现实世界中，信息天然是多模态交织的。本讲将系统拆解如何将图像、视频等非文本信号统一映射为 Transformer 可处理的 Token 表示，依次涵盖视觉对比编码器（**CLIP / SigLIP**）、视觉-语言适配器与动态高分辨率架构（**LLaVA / LLaVA-OneVision / Qwen-VL / Qwen2-VL / Qwen3-VL**），以及迈向理解与生成一体的原生全模态模型（**VQ-VAE / Chameleon**）。

## 从纯文本语言模型到全模态（Omni）模型

迄今为止，课程讨论的核心始终是纯文本自回归模型：

> $\text{text} \Rightarrow \text{text}$

然而，真实物理世界与数字交互环境本质上是多模态的（包含视觉、听觉、空间结构与文本）。

![多模态世界全景图：视觉、文本、音频与跨模态交互场景](/assets/images/multimodality.png)

多模态基础模型的终极工程目标是构建**全模态模型（Omni Model）**：

- **任意模态组合输入（理解，Understanding）**：同时接收文本、单图、多图、长视频、音频或交互式界面截图。
- **任意模态组合输出（生成，Generation）**：按需输出自然语言、高保真图像、语音或跨模态交错内容。

立足于当前的技术基座，业界形成了一条非常务实的系统演进路径：

- Transformer 架构已被证明具备极强的规模化扩展能力（Scaling），因此整个系统仍以 Transformer 为主干。
- Transformer 原生处理的语言是 **Token**（离散符号或连续特征向量），每个 Token 承载一定粒度的语义信息单元。
- 因此，**一切非文本模态都必须被转化为 Token**——正如我们在第一讲对文本所做的字节级 BPE 分词（Byte-level BPE Tokenization）一样。
- 然而，对于图像、音频和视频等连续高维非文本模态，如何确定“信息单元”的边界与压缩率，在工程与建模上都远比文本更具挑战性。

由此引出贯穿本讲的两个核心问题：

1. **如何输入非文本数据**（例如：让模型高精度理解复杂图像、图表与视频）？
2. **如何输出非文本数据**（例如：让模型原生生成图像或音频）？

---

## 视觉编码基础：CLIP（对比语言-图像预训练）

代表论文：[Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020)

### 动机与核心方法

传统计算机视觉模型高度依赖人工精细标注的固定类别数据集（如 ImageNet 的 1000 类标签），标注成本高且难以泛化到开放世界概念。**CLIP** 提出的核心问题是：能否直接利用互联网上海量天然存在的 `(image, caption)` 图文配对数据来学习可迁移的视觉表征？

![CLIP 对比预训练与零样本分类流程：联合训练图像编码器与文本编码器，并在推理时通过文本提示实现零样本分类](/assets/images/clip.png)

CLIP 的训练方法采用**双塔对比学习（Dual-Encoder Contrastive Learning）**：

- 每次采样一个包含 $n$ 个 `(image, text)` 配对样本的大批次（例如 $n = 32{,}768$）。
- 分别通过图像编码器（Image Encoder）和文本编码器（Text Encoder）提取表征并 L2 归一化，投影到同一多模态嵌入空间。
- 对每张图像，在批次内计算其与所有 $n$ 段文本的余弦相似度，要求它最偏好自身配对的文本（而非其余 $n-1$ 个负样本文本）。
- 对每段文本，对称地要求它最偏好自身配对的图像（而非其余 $n-1$ 个负样本图像）。

以下是讲义幻灯片中给出的 CLIP 核心训练伪代码（完整保留张量维度与对称交叉熵损失计算逻辑）：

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

### 数据规模与图像预处理

- **WebImageText (WIT) 数据构建**：OpenAI 检索了 50 万个查询词（Queries），每个查询词收集约 2 万个 `(image, text)` 图文对，最终清洗构建了包含 **4 亿（400M）** 图文对的训练集（OpenAI 未开源该原始数据集）。
- **开源复现**：后续开源社区在 [OpenCLIP](https://arxiv.org/abs/2212.07143) 中使用 **LAION-5B** 数据集成功复现了 CLIP（注：LAION-5B 本身也使用早期 CLIP 相似度进行了数据过滤）。
- **图像预处理流水线**（见官方代码 [`clip/clip.py#L79`](https://github.com/openai/CLIP/blob/main/clip/clip.py#L79)）：
  - 互联网原始图像分辨率各异（任意 $W \times H$）。
  - 使用**双三次插值（Bicubic Interpolation）**缩放图像，使短边固定为 $336$ 像素。
  - 执行**中心裁剪（Center Crop）**，裁去边缘区域以得到固定尺寸 $336 \times 336$ 的正方形输入。

### 视觉编码器与文本编码器架构

- **视觉编码器（Vision Encoder）**：实验对比了改进版 ResNet-50 与 [Vision Transformer (ViT)](https://arxiv.org/pdf/2010.11929)。
  - ViT 将图像切分为固定大小的图像块（Patch），经线性投影与位置编码相加后送入标准 Transformer Encoder。
  - **Attention Pooling**：在汇聚特征时，以全图激活的全局平均值作为 Query 执行单层 QKV 注意力池化。
  - 最优模型配置为 **`ViT-L/14@336px`**：Large 规模（L），$14 \times 14$ 像素 Patch、3 个 RGB 通道，在 $336 \times 336$ 分辨率上微调训练（共 $(336/14)^2 = 576$ 个空间 Patch Token）。

![Vision Transformer (ViT) 架构图：图像分块线性投影、可学习 [class] 嵌入与多层 Transformer 编码器](/assets/images/vit.png)

- **文本编码器（Text Encoder）**：
  - 采用 **GPT-2 架构 Transformer**（63M 参数，12 层）。
  - 输入序列格式为 `[BOS] ... [EOS]`，取最高层 `[EOS]` Token 的激活向量作为整段文本的表征。

### 核心实验结论与计算效率消融

- **零样本分类突破**：在 ImageNet 基准上，**零样本（Zero-shot）CLIP 的准确率直接超越了在 120 万张 ImageNet 标注图像上全监督训练的 ResNet-50**。
- **对比学习 vs 直接文本预测消融**：如果不用对比排序（Contrastive Ranking），而是让模型直接看图自回归预测对应的文本描述（或词袋预测），计算效率要低得多。如下图所示，在零样本 ImageNet 准确率达到同等水平时，CLIP 对比学习（Bag of Words Contrastive）相比词袋预测（Bag of Words Prediction）快约 **4 倍**，相比自回归 Transformer 语言模型快约 **12 倍**（即图中 $4\times$ 与 $3\times$ 阶段累加效率优势）。

![CLIP 计算效率消融实验：对比目标在零样本 ImageNet 准确率上显著优于直接文本预测与词袋预测目标](/assets/images/clip-efficiency.png)

### 小结与局限

- CLIP 学习到的图像表征高度聚焦于（带有噪声的）自然语言描述所捕获的高层语义。
- 其预处理与架构设计面向整图分类任务（Center Crop 丢弃边缘、低分辨率、全局池化），对**细粒度空间定位与密集文本识别（OCR）并不友好**。
- 技术瓶颈：高度依赖超大 Batch Size（32K）以提供足够多的负样本，且 Softmax 必须在全批次尺度上完成全局归一化。

---

## 解耦批次与高效对比预训练：SigLIP

代表论文：[Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343)

### 从多分类 Softmax 到逐对二分类 Sigmoid

- **CLIP 的目标函数本质**：在批次内执行**多分类任务**（给定一条文本，从 $n$ 张图像中选出唯一正样本；反之亦然），分母耦合了所有负样本的指数和。
- **SigLIP 的目标函数本质**：将其转换为纯粹的**二分类任务（Binary Classification）**——给定任意一对 `(text, image)`，独立判断二者是否对齐（Aligned or not）。

以下是讲义幻灯片中 Algorithm 1 给出的 SigLIP 核心伪代码：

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

![SigLIP Algorithm 1 伪代码：引入可学习温度与偏置项，使用逐元素 log_sigmoid 计算成对二分类损失](/assets/images/siglip-code.png)

### 训练数据与工程效率跃迁

- **WebLI 数据集**（[PaLI 论文](https://arxiv.org/pdf/2209.06794)）：包含 $O(10^9)$（十亿量级）互联网抓取的 `(image, text)` 图文对；利用自动 OCR 提取图像内部文字，仅保留质量最高的 **10%** 子集，且覆盖 **100 种语言**。
- **跨设备训练效率对比**：
  - **CLIP**：在 **256 颗 TPUv3** 上训练 **10 天**。
  - **SigLIP**：仅在 **32 颗 TPUv4** 上训练 **5 天**即可超越（注意：32 颗 TPUv4 的总体算力与显存资源远低于 256 颗 TPUv3），训练速度与硬件利用率显著提升。

![SigLIP 分布式分块并行机制：通过跨设备环形交换文本嵌入分块，在无需全局聚集完整大矩阵的前提下累计 100% 成对 Sigmoid 损失](/assets/images/siglip-parallelism.png)

### 批次大小（Batch Size）解耦效应

- Sigmoid 损失将损失函数本身与全局 Batch Size 彻底解耦，无需全设备同步 Softmax 分母。
- 在 **Batch Size $< 16\text{K}$** 的中小批次区间，SigLIP 表现显著优于 CLIP。
- SigLIP 支持扩展至高达 **1M** 的超大 Batch Size，但实验表明 **32K** 已足够充分收敛。

---

## 视觉编码注入大语言模型：LLaVA 与 LLaVA-OneVision

有了 CLIP 和 SigLIP 这类高质量视觉编码器后，下一个核心问题是如何将连续视觉特征高效地“注入”已预训练好的纯文本大语言模型中。

### LLaVA（大语言与视觉助手）

代表论文：[Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485)

- **视觉编码器**：CLIP (`ViT-L/14`)。
- **文本解码器**：[Vicuna](https://www.lmsys.org/blog/2023-03-30-vicuna/)（基于 ShareGPT 对话数据微调的 LLaMA 模型）。

#### 数据合成流水线（158K 指令微调样本）

- 原始语料选用 **MS COCO**：图像已带有边界框（Bounding Boxes）与人工众包描述（Captions）。
- **GPT-4 辅助合成**：将物体的边界框坐标与文字描述填入 Prompt 送入纯文本 GPT-4，指令其生成多轮对话、复杂推理问题或细节描述。
- 将生成的对话文本与原始图像重新配对，构建出 **158K** 条高质量视觉指令微调样本。

![LLaVA 数据合成流水线：将图像标注框与文字描述输入纯文本 GPT-4，生成对话、细节描述与复杂推理三类指令样本](/assets/images/llava-gen.png)

#### 模型架构与两阶段训练

- **极简映射架构**：使用 CLIP (`ViT-L/14`) 提取图像特征 $Z_v$ 后，仅通过一个**线性投影矩阵 $W$** 将其映射至语言模型的词嵌入空间 $H_v = W \cdot Z_v$，再与文本指令嵌入 $H_q$ 拼接送入语言模型 $f_\phi$。相比同期采用交叉注意力/门控机制的 Flamingo 或 Q-Former，这种设计结构极为简洁且端到端可微。

![LLaVA 模型架构：图像特征经线性投影矩阵 W 直接对齐到语言模型嵌入空间，与文本指令 Token 拼接](/assets/images/llava-architecture.png)

- **两阶段训练策略**：
  - **Stage 1（特征对齐阶段）**：冻结视觉编码器与语言模型参数，**仅训练投影矩阵 $W$**。
  - **Stage 2（端到端指令微调阶段）**：继续冻结视觉编码器，**联合微调投影矩阵 $W$ 与语言模型 $f_\phi$**。

![LLaVA 对话示例：展示模型在视觉问答与幽默理解任务中的多轮推理输出](/assets/images/llava-example.png)

---

### LLaVA-OneVision

代表论文：[LLaVA-OneVision: Easy Visual Task Transfer](https://arxiv.org/pdf/2408.03326)

**LLaVA-OneVision** 是继 LLaVA 1.5 与 LLaVA-NeXT 之后的最新演进版本，核心突破在于用同一套统一架构同时处理**单图（Single Image）、多图（Multi-Image）与视频（Video）**任务。

![LLaVA-OneVision 统一架构：SigLIP 视觉编码器 + 2 层 MLP 投影器 + Qwen-2 解码器，统一接入单图、多图与视频信号](/assets/images/llava-onevision.png)

#### 核心组件升级

- **视觉编码器**：采用 **SigLIP**（取最后一层 Transformer 前后的网格特征，保留更丰富的视觉细节）。
- **文本解码器**：升级为 **Qwen-2 72B**。
- **投影器（Projector）**：由单层线性层升级为 **2 层 MLP**。

#### AnyRes 动态高分辨率处理与跨模态 Token 预算

- 保持高分辨率对密集视觉任务（如文档 OCR、小物体识别）至关重要；CLIP 暴力缩放到 $336 \times 336$ 并中心裁剪会导致严重的细节丢失。
- **AnyRes 策略**（最早引入于 [LLaVA-1.5 / Improved LLaVA](https://static.hliu.cc/files/llava/improved_llava.pdf)）：
  - 根据原图宽高比，将其自适应切分为 $a \times b$ 个与视觉编码器原生分辨率（SigLIP 为 $384 \times 384$，对应 $27 \times 27 = 729$ 个 Token）匹配的局部子图（Crops），同时保留一张全局缩略图（Base Image），分别编码后拼接特征。
  - 当切分后 Token 总数过多（原图分辨率极大）时，使用**双线性插值（Bilinear Interpolation）**对网格特征进行空间下采样，使单图上限控制在 $(1+9)\times 729 = 7{,}290$ Tokens。

![LLaVA-OneVision AnyRes 流程：原图切分为网格子图并与全局缩略图共同编码，必要时经双线性插值压缩后展平输入 LLM](/assets/images/llava-onevision-anyres.png)

- **三模态 Token 长度均衡设计**：核心工程目标是让单图、多图、视频三种输入产生的视觉 Token 序列总长度处于同一量级：
  - **单图（Single Image）**：采用更高分辨率切分（$729 + N \times 729$，上限 $10 \times 729 = 7{,}290$ Tokens）。
  - **多图（Multi-Image）**：每张图像仅使用基础分辨率（$N \times 729$，上限 $12 \times 729 = 8{,}748$ Tokens）。
  - **视频（Video）**：对每一帧采用空间池化后的较低分辨率表征（每帧 $196$ Tokens，采样 32 帧上限为 $32 \times 196 = 6{,}272$ Tokens）。

![LLaVA-OneVision 三模态 Token 配比策略：单图高精切分、多图基础分辨率与视频低分辨率帧采样实现序列长度均衡](/assets/images/llava-onevision-modalities.png)

#### 数据配方与三阶段课程学习

LLaVA-OneVision 的数据哲学强调**质量重于数量（Quality over Quantity）**，投入了大量精力构建并清洗多维度合成与任务专精数据集：

![LLaVA-OneVision 数据集构成（第一部分）：单图知识、文档 OCR、图表推理与通用指令数据分布](/assets/images/llava-onevision-data-1.png)

![LLaVA-OneVision 数据集构成（第二部分）：多图对比推理、交错图文与多源视频理解数据分布](/assets/images/llava-onevision-data-2.png)

训练过程遵循**由易到难（Easier to Harder）**的课程学习路线：

- **Stage-1（图文对齐）**：$384$ 分辨率（$729$ Tokens），558K LCS 数据，仅训练 Projector（LR $1\times 10^{-3}$）。
- **Stage-1.5（高质量知识学习）**：引入 $384 \times \{2\times 2, 1\times \{2,3\}, \{2,3\}\times 1\}$（上限 $729 \times 5$），4M 高质量图像数据，解锁全模型参数训练（ViT LR $2\times 10^{-6}$，Projector 与 LLM LR $1\times 10^{-5}$）。
- **Stage-2（视觉指令微调）**：先在 3.2M 单图数据上将分辨率扩展至最高 $384 \times \{6\times 6\}$（上限 $729 \times 10$），再在 1.6M OneVision（多图与视频）混合数据上全模型联合训练。

![LLaVA-OneVision 三阶段训练配方总表：展示 Stage-1、Stage-1.5 与 Stage-2 的分辨率、Token 上限、数据集规模、可训练参数量与学习率设置](/assets/images/llava-onevision-training.png)

#### 跨模态能力迁移（Task Transfer）

高质量的多任务联合训练展现出显著的跨模态零样本/少样本泛化迁移现象：

- **单图 $\to$ 多图迁移**：在单图上学习图表与示意图理解后，模型能够泛化到跨多张图像的对比分析。

![跨模态迁移示例 1：从单图图表理解能力泛化至多图对比推理](/assets/images/llava-onevision-transfer-s1.png)

- **单图 OCR + 多图关系 $\to$ GUI 智能体**：将单图的密集文字识别与多图间状态变化关系推理相结合，直接迁移至图形用户界面（GUI）Agent 操作任务。

![跨模态迁移示例 2：单图 OCR 与多图状态关系推理结合迁移至 GUI Agent 任务](/assets/images/llava-onevision-transfer-s2.png)

- **单图视觉提示 $\to$ 视频指代**：在单张图像中学会理解用户绘制的“红圈（Visual Prompting）”指代后，能自然迁移到视频帧序列中的目标跟踪与事件问答。

![跨模态迁移示例 3：单图视觉画圈提示能力直接迁移至视频指代理解](/assets/images/llava-onevision-transfer-s8.png)

**LLaVA-OneVision 小结**：确立了“视觉编码器 + 投影器 + 语言模型”的标准 VLM 工程模板；核心竞争力高度依赖高质量任务数据策划（含大量合成数据）；全面开源了模型权重与数据配方。

---

## 原生动态分辨率与三维旋转位置编码：Qwen-VL 系列演进

### Qwen-VL

代表论文：[Qwen-VL: A Versatile Vision-Language Model](https://arxiv.org/abs/2308.12966)

- **架构设计**：
  - **视觉编码器**：采用 OpenCLIP 的 `ViT-bigG`（注：讲义笔误记作 ViT-bigC，实为 $14 \times 14$ Patch 的 ViT-bigG）。
  - **适配器（Adaptor）**：单层交叉注意力（Cross-Attention）结构，融入 **2D 绝对位置编码**，通过 256 个可学习 Query 向量将任意图像的特征**压缩映射为固定长度 256 个 Token**。
  - **特殊结构化词元**：引入 `<img>`（图像起止边界）、`<box>`（检测框坐标）与 `<ref>`（指代文本），原生支持目标定位（Grounding）与 OCR。
- **三阶段训练流水线**：
  - **Stage 1（预训练）**：大规模弱监督低分辨率图文对；冻结 QwenLM，训练 ViT 与 CrossAttn Adaptor。
  - **Stage 2（多任务预训练）**：提高图像输入分辨率并使用高质量多任务及图文交错数据；**放开全部参数**（ViT + Adaptor + QwenLM）。
  - **Stage 3（监督微调 SFT）**：指令微调对话数据；冻结 ViT，仅训练 Adaptor 与 QwenLM。

![Qwen-VL 三阶段训练架构图：展示 Stage 1 冻 LM、Stage 2 全参高分辨率训练与 Stage 3 冻 ViT 的模块解冻策略](/assets/images/qwen-vl-stages.png)

![Qwen-VL Stage 1 训练细节：低分辨率图文对对齐](/assets/images/qwen-vl-stage1.png)

![Qwen-VL Stage 2 训练细节：高分辨率多任务与交错图文训练](/assets/images/qwen-vl-stage2.png)

![Qwen-VL 多模态能力展示：细粒度 OCR、边界框定位与多图对话示例](/assets/images/qwen-vl-examples.png)

---

### Qwen2-VL

代表论文：[Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191)

Qwen2-VL 彻底抛弃了固定分辨率切片与固定 256 Token 压缩器，提出了**原生动态分辨率（Naive Dynamic Resolution）**机制。

![Qwen2-VL 整体架构：支持任意原生分辨率的网页长图、数学公式条、横屏照片与长视频直接送入 ViT 并拼接为变长视觉 Token 序列](/assets/images/qwen2-vl-architecture.png)

- **视觉编码器与动态分辨率压缩**：
  - 采用更大规模的 **675M 参数 ViT**（视觉编码器权重初始化自高质量数据过滤模型 [DFN](https://arxiv.org/abs/2309.17425)，语言底座初始化自 Qwen2）。
  - **动态分辨率机制**：不再强制缩放到固定网格或切分子图，而是直接将任意宽高比的原图送入 ViT（使用 $14 \times 14$ Patch），并在 ViT 输出端通过 **MLP 将相邻 $2 \times 2$ 个 Patch 合并压缩为 1 个视觉 Token**（等效空间步长为 $28 \times 28$ 像素）。
  - 如图中示例所示：一个 $224 \times 224$ 的图像块经 `ViT/14` 切分为 $16 \times 16 = 256$ 个 Patch，经 $2 \times 2$ 压缩后产生 $64$ 个空间 Token（加上起止特殊边界标记共 **66 个 Token**）；而宽 $1092 \times$ 高 $8204$ 的网页长图直接对应 $39 \times 293 = 11{,}427$ 个视觉 Token，无需无谓填充或变形。
  - **视频处理**：以 **2 frames/sec (2 fps)** 采样，并将相邻两帧做 3D 卷积时间聚合，单条视频输入上限控制为 **16,384 Tokens**。
- **多模态旋转位置编码（M-RoPE, Multimodal Rotary Position Embedding）**：
  - 将传统 1D RoPE 的通道维度拆分为**时间（Time）、高度（Height）、宽度（Width）**三个独立分量。
  - 对于文本 Token，三轴位置 ID 完全相同（如 `(4,4,4), (5,5,5), ...`），退化为标准 1D RoPE；对于图像，时间轴固定而 $(H, W)$ 编码二维网格空间坐标；对于视频，时间轴随帧序递增，统一实现了跨模态无缝位置建模。

![Qwen2-VL 多模态旋转位置编码 (M-RoPE)：将旋转位置分量拆分为 Time、Height、Width 三轴，统一编码视频帧、图像网格与一维文本](/assets/images/qwen2-vl-mrope.png)

- **三阶段训练策略**（延续 Qwen-VL 思路）：
  - **Stage 1**：仅训练视觉编码器以对齐语义。
  - **Stage 2**：解锁并训练全部参数。
  - **Stage 3**：冻结视觉编码器，在多模态指令遵循数据集上训练语言模型（及适配器）。

![Qwen2-VL 综合能力展示：长视频理解、复杂文档解析、多语言 OCR 与智能体交互](/assets/images/qwen2-vl-capabilities.png)

---

### Qwen3-VL

代表论文：[Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631)

Qwen3-VL 在 Qwen2-VL 的原生动态分辨率框架基础上，对视觉底座、位置编码频段分布、跨层特征注入及超长上下文训练进行了多项关键系统升级。

![Qwen3-VL 架构总览：引入 Qwen3 Dense/MoE 解码器、显式文本时间戳、DeepStack 跨层视觉注入与原生动态分辨率视觉编码器](/assets/images/qwen3-vl.png)

- **语言模型底座**：基于 **Qwen-3 系列模型**（覆盖稠密模型以及高达 **235B-A22B** 的稀疏 MoE 架构），原生支持高达 **256K** 超长上下文理解。
- **视觉编码器与位置编码升级**：
  - 视觉编码器升级为 **SigLIP-2**（[论文链接](https://arxiv.org/pdf/2502.14786)，架构沿用 SigLIP，强化了局部细粒度感知与自监督正则）。
  - **交错式 M-RoPE（Interleaved M-RoPE）**：改进 Qwen2-VL 将三轴按连续块划分的做法（`[t t t t w w w w h h h h]` 会导致时间轴独占低频、宽高被挤向高频），改为将时间、宽度、高度三轴**交错分布于所有低频与高频频段**（`[t w h t w h t w h t w h]`），显著提升长程空间与时序外推一致性。
  - **显式视频时间戳**：将视频时间信息以**独立的文本格式 Token**（例如 `<0.0 seconds>`、`<4.0 seconds>`）直接插入视觉帧特征序列前，而非仅隐式依赖位置编码。
  - **平方根归一化逐 Token 损失（Square-root-normalized per-token loss）**：由于视频样本序列极长而普通图文样本较短，采用平方根归一化权重平衡文本与多模态数据的损失贡献，防止长视频梯度压倒短文本任务。
- **适配器升级——DeepStack 跨层融合**：
  - 引入 [DeepStack](https://arxiv.org/abs/2406.04334) 机制，不再仅把视觉 Token 喂给 LLM 的第 1 层输入端，而是将视觉编码器不同层级的视觉信息直接注入 LLM 的多个底层与中层 Transformer Block，加强细粒度视觉信息保留。
- **四阶段预训练与后训练体系**：
  - **预训练 4 个阶段**（见下表）：
    - **S0（Vision-Language Alignment）**：仅训练 Merger 适配器，预算 **67B Tokens**，序列长度 **8,192**。
    - **S1（Multimodal Pre-Training）**：全参数训练，预算 **~1T Tokens**，序列长度 **8,192**。
    - **S2（Long-Context Pre-Training）**：全参数训练，预算 **~1T Tokens**，序列长度扩展至 **32,768**。
    - **S3（Ultra-Long-Context Adaptation）**：全参数训练，预算 **100B Tokens**，序列长度扩展至 **262,144 (256K)**。
  - **后训练（Post-training）**：涵盖长思维链（Long CoT）监督微调（SFT）、知识蒸馏以及强化学习（RL）。

![Qwen3-VL 四阶段预训练调度表：从 S0 适配器对齐到 S3 262K 超长上下文适应的训练参数与 Token 预算](/assets/images/qwen3-vl-pretraining.png)

![Qwen3-VL 基准评测结果：在多模态推理、文档 OCR、视频理解与长上下文任务上的领先表现](/assets/images/qwen3-vl-results.png)

**Qwen3-VL 小结**：代表了当前 Adapter 式多模态模型的 SOTA 工程高度；大量核心壁垒集中在精细化数据工程（公开技术报告对数据清洗配方披露有限），辅以交错 M-RoPE、DeepStack 与损失归一化等精准但关键的架构改进，以及大规模参数与长上下文扩展（Scale up）。

---

## 迈向原生全模态：Chameleon 与离散视觉词表

代表论文：[Chameleon: Mixed-Modal Early-Fusion Foundation Models](https://arxiv.org/pdf/2405.09818)

### 为什么需要早期融合（Early-Fusion）？

迄今为止讨论的 CLIP + LLaVA / Qwen-VL 均属于“**连续视觉编码器 + LLM 适配器**”路线。其根本局限在于：**只能理解图像，无法原生生成图像**（若要生成图像，通常需要外接扩散模型 Diffusion Head 或独立文生图管线）。

**Chameleon** 采取了彻底统一的早期融合范式：将文本和图像全部映射为同一离散词表空间中的 **离散 Token（Discrete Tokens）**，用同一个混合模态自回归 Transformer 模型完成交错理解与交错生成。

![Chameleon 混合模态早期融合架构：(a) 混合模态预训练接收交错图文 Prompt；(b) 混合模态生成以统一自回归方式同时输出文本与图像 Token，并经图像反分词器还原像素](/assets/images/chameleon.png)

![Chameleon 混合模态生成示例：模型在单次自回归生成中无缝交错输出自然语言文本与定制图像](/assets/images/chameleon-example.png)

### 离散视觉分词器（VQ-VAE）

参考离散图像重建经典工作：[Make-A-Scene / VQGAN](https://arxiv.org/pdf/2203.13131) 与 [VQ-VAE (Vector Quantized Variational Autoencoder)](https://arxiv.org/pdf/1711.00937)。

- **关键需求**：图像编码器必须输出**离散 Token ID**，这样语言模型的交叉熵分类头才能直接预测并采样生成图像。
- **VQ-VAE 核心机制**：
  - 编码器 $q_\phi(z|x)$ 将输入图像映射为连续特征网格。
  - **向量量化（Vector Quantization）**：在可学习的离散码本（Codebook）$E \in \mathbb{R}^{K \times D}$ 中，为每个空间位置的连续特征查找最近邻码字索引（Nearest Code），得到离散 Token 矩阵。
  - 解码器 $p_\theta(x|z_q)$ 将量化后的码字还原为像素图像，联合最小化重建损失与向量量化损失：

$$
\mathcal{L} = \mathcal{L}_{\text{recon}} + \mathcal{L}_{\text{vq}}
$$

![VQ-VAE 工作原理：连续潜在特征经由最近邻码本查找离散化为索引矩阵，再由解码器重建图像](/assets/images/vq-vae.png)

- **Chameleon 词表配置**：
  - 将每张 $512 \times 512$ 分辨率图像编码为 **$1{,}024$ 个离散视觉 Token**（即 $32 \times 32$ 网格），码本大小 $K = 8{,}192$。
  - 训练一个包含文本词元与 8,192 个视觉词元的全新联合 **BPE Tokenizer**（总词表大小 65,536）。

### 预训练数据配比与训练稳定性危机

- **两阶段大规模预训练**：
  - **Stage 1（占 80% 算力）**：大规模无监督多模态预训练，包含 **2.9T 纯文本 Tokens**、**1.5T 图文配对 Tokens** 与 **400B 图文交错 Tokens**。
  - **Stage 2（占 20% 算力）**：50% Stage 1 混合数据 + 50% 高质量精选数据。
- **跨模态训练稳定性危机（Training Stability）**：
  - **根因**：文本 Token 分布通常具有**低熵（Low Entropy）**特征（可预测性强、分布尖锐），而离散图像 Token 具有**高熵（High Entropy）**特征（局部像素高度冗余、条件概率更平坦）。在共享同一套 Transformer 参数与 Softmax 输出头联合训练时，两种模态在注意力层和输出层的梯度统计特性剧烈冲突，极易引发**激活范数失控增长（Norm Growth）**与 **Logit 漂移（Logit Drift）**崩溃。
  - **工程修复方案**：
    1. **QK-Norm**：在多头注意力计算点积前对 Query 和 Key 向量强制施加 LayerNorm/RMSNorm，锁死注意力对数几率尺度，遏制范数爆炸。
    2. **z-loss 正则化**：在交叉熵损失中附加输出 Logit 归一化常数对数的平方惩罚项（$\lambda_z \log^2 Z$），防止共享 Softmax 头中不同模态的 Logit 整体漂移。

### 小结

- **优势**：架构极其优雅，用纯自回归离散 Token 建模一把梭地统一了多模态理解与生成。
- **瓶颈**：**离散化不可避免地造成高频视觉信息丢失**——在需要精细像素级保真的任务（如密集 OCR）上，其表现明显逊色于保留连续高维特征的 Adapter 模型（如 Qwen-VL / LLaVA-OneVision）。
- **多模态联合训练的困难**：高冗余低信息密度的图像/视频与高信息密度的文本在梯度量级与熵分布上极度不对称，需要精巧的正则化与平衡机制。

---

## 全讲总结

- **前沿趋势**：下一代前沿基础模型必然向**原生多模态 / 全模态（Omni）**演进。
- **根本挑战**：如何设计非文本模态的编码与表示接口（Tokenizer / Encoder）？
- **理解与生成的本质张力**：**视觉理解**依赖高度抽象的全局与局部语义表征（适合连续特征），而**视觉生成**同时要求像素级的细粒度高频细节重建。
- **训练稳定性核心**：在联合训练中必须审慎平衡信息密度较低的图像/视频信号与高密度文本信号。
- **工业界收敛共识**：当前极具潜力的统一混合架构路线是——**连续视觉编码器（用于高保真理解） + 统一 Transformer 主干 + 扩散模型生成头（Diffusion Head，用于高质量图像/视频生成）**。
