---
title: L17：多模态语言模型（CLIP、LLaVA、Qwen-VL 与原生多模态）
---

在前十六讲中，课程始终聚焦于纯文本自回归语言模型，即执行 `text ⇒ text` 的序列映射。然而现实世界的信息载体天然是多模态的（图像、视频、音频、文档界面与文本交织共存）。Spring 2026 的第 17 讲由 Percy Liang 主讲，系统梳理了大语言模型如何跨越单一文本边界、演化为具备任意模态理解与生成能力的**全模态模型（Omni Model）**。

![多模态世界全景：模型需要同时感知与生成文本、图像、视频与音频](/assets/images/multimodality.png)

## 1. 核心命题：将非文本世界映射为 Transformer Token

当前多模态基础模型的工程设计建立在一个高度务实的共识之上：

1. **Transformer 依然是核心骨干**：Transformer 在大规模扩展（scaling）、长程依赖建模与硬件并行效率上已被充分验证，因此多模态系统仍以 Transformer 为统一计算主干。
2. **万物皆 Token**：Transformer 的输入与输出本质上是 token 序列（可以是离散索引，也可以是连续向量），每个 token 承载一定粒度的语义信息单元。
3. **非文本分词的本质困难**：文本天然具有离散符号结构（即使如此仍需 BPE 等子词算法平衡词表与序列长度）；而图像、视频和音频是高维连续信号，空间与时间维度存在大量冗余，信息密度远低于文本。

围绕这一主线，多模态建模的核心可以归结为两个基本问题：

- **输入端（理解 / Understanding）**：如何将图像、视频等非文本信号高效编码为视觉表征并注入语言模型，同时在细粒度感知（如 OCR、图表、界面元素）与序列长度开销之间取得平衡？
- **输出端（生成 / Generation）**：如何让模型以统一的方式输出非文本内容（如生成图像或音频），而不只是输出文字描述？

整讲沿着一条清晰的技术演进路线展开：从**视觉-语言对比表征学习**（CLIP、SigLIP），到**后期融合 / 适配器视觉语言模型**（LLaVA、LLaVA-OneVision、Qwen-VL / Qwen2-VL / Qwen3-VL），最终走向**早期融合的原生多模态离散自回归模型**（Chameleon）。

---

## 2. 视觉-语言表征学习：CLIP 与 SigLIP

在将图像送入大语言模型之前，首先需要一个能够把原始像素映射到语义空间的视觉编码器（Vision Encoder）。传统计算机视觉模型（如在 ImageNet 上训练的 ResNet）高度依赖昂贵的人工类别标注，只能识别封闭类别集合。现代多模态系统的起点，是利用互联网上数亿乃至数十亿规模的弱监督 `(image, caption)` 图文对直接学习开放词汇的视觉-语言联合表征。

### 2.1 CLIP：对称对比预训练（Contrastive Language-Image Pretraining）

CLIP（Radford et al., 2021）的核心思想极为简洁：给定一个包含 $N$ 对匹配图文的大批次（mini-batch，例如 $N = 32768$），分别通过图像编码器和文本编码器提取向量，并在 $N \times N$ 的成对余弦相似度矩阵上执行**对称对比学习**——对于每张图像，使其与配对文本的相似度高于批内其余 $N-1$ 条文本；对于每条文本，使其与配对图像的相似度高于批内其余 $N-1$ 张图像。

![CLIP 对比预训练与零样本分类框架：联合训练图像与文本编码器最大化对角线图文相似度](/assets/images/clip.png)

#### 算法实现与对称 InfoNCE 损失

下图展示了 CLIP 论文给出的核心伪代码，讲义据此剖析了特征投影、$L_2$ 归一化、可学习温度缩放与双向交叉熵的完整链路。

![CLIP 论文原始伪代码：提取双塔特征、L2 归一化、温度缩放余弦相似度与对称交叉熵损失](/assets/images/clip-code.png)

将其改写为标准的 PyTorch 实现如下：

```python
import torch
import torch.nn.functional as F

def clip_contrastive_loss(
    image_features: torch.Tensor,   # [N, d_i]，视觉编码器输出
    text_features: torch.Tensor,    # [N, d_t]，文本编码器输出
    W_i: torch.Tensor,              # [d_i, d_e]，图像线性投影权重
    W_t: torch.Tensor,              # [d_t, d_e]，文本线性投影权重
    logit_scale: torch.Tensor,      # 可学习标量 t，实际缩放因子为 exp(t) = 1/tau
) -> torch.Tensor:
    # 1. 投影至联合多模态嵌入空间并执行 L2 归一化，使点积等于余弦相似度
    I_e = F.normalize(image_features @ W_i, dim=-1)  # [N, d_e]
    T_e = F.normalize(text_features @ W_t, dim=-1)   # [N, d_e]

    # 2. 计算经可学习温度参数缩放的 [N, N] 成对相似度矩阵（工程上常将 exp(t) 裁剪至 <= 100）
    scale = logit_scale.exp().clamp(max=100.0)
    logits = (I_e @ T_e.T) * scale                   # [N, N]

    # 3. 对角线为正样本配对，沿图像->文本（行）与文本->图像（列）计算对称交叉熵
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_i = F.cross_entropy(logits, labels)         # 每张图在 N 条文本中分类
    loss_t = F.cross_entropy(logits.T, labels)       # 每条文本在 N 张图中分类
    return 0.5 * (loss_i + loss_t)
```

#### 数据规模、预处理与双塔架构

- **训练数据**：OpenAI 构造了 50 万个查询词（queries），每个查询收集约 2 万对图文，构成总计 **4 亿（400M）** 对图文的数据集（WebImageText / WIT，未公开）。后续开源社区在 **OpenCLIP** 中利用 LAION-5B 复现了这一路线（值得注意的是，LAION-5B 本身使用预训练 CLIP 计算相似度进行数据过滤）。
- **图像预处理**：互联网图像具有任意宽高比（$W \times H$）。CLIP 的标准预处理流水线（`clip.py`）采用**双三次插值（bicubic interpolation）**将图像短边缩放至 336 像素，再执行**中心裁剪（center crop）**得到固定 $336 \times 336$ 分辨率。这种做法简单高效，但会直接裁掉图像边缘内容并丢失高分辨率细节。
- **视觉编码器（Vision Encoder）**：CLIP 对比了 ResNet-50 变体与 **Vision Transformer（ViT）**。ViT 将图像切分为固定大小的不重叠图像块（patch），线性映射为连续 token 并叠加位置编码后送入标准 Transformer。CLIP 采用 **Attention Pooling**（以所有空间激活的全局平均作为 query 执行一次 QKV 注意力）汇聚整图特征。其最强公开版本为 **ViT-L/14@336px**（Large 规模、$14 \times 14$ 像素 patch、3 通道 RGB、在 $336 \times 336$ 分辨率上微调）。

![Vision Transformer（ViT）架构：将图像切分为固定大小 Patch、线性投影并叠加位置编码后送入标准 Transformer Encoder](/assets/images/vit.png)

- **文本编码器（Text Encoder）**：采用 63M 参数、12 层的 GPT-2 风格因果 Transformer，输入 `[BOS] ... [EOS]` 序列，提取最高层在 `[EOS]` 位置处的激活向量作为整句表征。

#### 零样本泛化与对比目标的效率优势

CLIP 的标志性结果是：**零样本（zero-shot）CLIP 在 ImageNet 上的分类准确率超过了在 120 万张 ImageNet 标注图像上有监督训练的 ResNet-50**。

更重要的是，CLIP 论文通过消融实验回答了一个关键架构问题：**为什么不直接训练模型从图像自回归预测完整文本描述（captioning）？**

![CLIP 训练效率消融：词袋预测比自回归文本生成快 3 倍，对比排序（CLIP）再快 4 倍，综合样本效率提升 12 倍](/assets/images/clip-efficiency.png)

如图中曲线所示，在相同已处理图像数量（横轴 2M 至 400M）下，衡量零样本 ImageNet 准确率：

1. 直接用 **Transformer 语言模型** 逐 token 预测精确 caption 效率最低——互联网标题噪声极大，模型被迫耗费大量算力去拟合无关的措辞细节而非核心视觉语义；
2. 放松为 **词袋预测（Bag of Words Prediction）**，样本效率立即提升 **$3\times$**；
3. 进一步转为 **对比排序目标（CLIP）**，只要求从批内负样本中区分出正确配对文本，效率再提升 **$4\times$**（相比自回归语言模型累计提升 **$12\times$**）。

#### CLIP 的结构性局限

- **面向粗粒度分类的偏差**：CLIP 的数据预处理（中心裁剪至 $336\times 336$）和对比目标（压缩为单一全局向量）都是针对图像分类优化的，会丢失空间定位、密集文字（OCR）与细粒度局部关系。
- **强依赖超大 Batch Size 与全局 Softmax**：InfoNCE 的分母必须对整个 batch（如 $N=32768$）的所有负样本执行跨设备同步求和，通信开销与显存占用随 batch size 平方级增长。

---

### 2.2 SigLIP：用成对 Sigmoid 损失解耦 Batch Size

**SigLIP（Sigmoid Loss for Language Image Pre-Training**，Zhai et al., 2023）直击 CLIP 的全局 softmax 瓶颈，将损失函数从“跨全批的多分类问题”改写为“逐对独立的二分类问题”：给定任意一对 `(image_i, text_j)`，模型只需独立判断两者是否匹配（对角线标签为 $+1$，非对角线标签为 $-1$）。

![SigLIP 算法 1 伪代码：引入可学习温度与偏置项，对每对图文独立计算 log_sigmoid 二分类损失](/assets/images/siglip-code.png)

其对应的 PyTorch 核心实现如下：

```python
import torch
import torch.nn.functional as F

def siglip_loss(
    img_emb: torch.Tensor,     # [N, dim]
    txt_emb: torch.Tensor,     # [N, dim]
    t_prime: torch.Tensor,     # 可学习温度对数参数，t = exp(t_prime)
    bias: torch.Tensor,        # 可学习负偏置 b（典型初值如 -10.0，应对大量负样本）
) -> torch.Tensor:
    n = img_emb.size(0)
    t = t_prime.exp()
    zimg = F.normalize(img_emb, dim=-1)
    ztxt = F.normalize(txt_emb, dim=-1)

    logits = (zimg @ ztxt.T) * t + bias                         # [N, N]
    labels = 2.0 * torch.eye(n, device=logits.device) - 1.0     # 对角线 +1，其余 -1
    return -F.logsigmoid(labels * logits).sum() / n
```

#### 训练数据、分布式并行与 Batch Size 规律

- **WebLI 数据集**：SigLIP 训练于十亿级（$\mathcal{O}(10^9)$）互联网图文对数据集 **WebLI**（支持 100 种语言）。该数据集在爬取后利用自动 OCR 提取图像内嵌文字，并通过严格质量过滤仅保留质量最高的 **10%** 样本。
- **跨设备分块并行（Chunked Ring Parallelism）**：因为 Sigmoid 损失在每个 $(i, j)$ 元素上完全独立，无需计算跨全批的全局归一化分母，SigLIP 在多卡/多设备训练时可以避免物化完整的 $N \times N$ 相似度矩阵。如图所示，每台设备（Device 1/2/3）驻留各自的图像嵌入分片，仅需以环形方式轮转交换小块文本嵌入，逐步累加各分块的局部损失（$33\% \to 66\% \to 100\%$），最后执行一次标量级跨设备求和即可。

![SigLIP 分布式并行计算机制：通过环形轮转文本嵌入分块，在不物化全局 N×N 矩阵的情况下分步累计局部 Sigmoid 损失](/assets/images/siglip-parallelism.png)

- **显著的硬件效率跃升**：原始 CLIP 训练消耗了 **256 块 TPUv3 持续 10 天**；而 SigLIP 仅用 **32 块 TPUv4（单卡原始 FLOP/s 甚至低于 256 卡总算力）运行 5 天**即训练出更强的视觉编码器。
- **Batch Size 解耦**：在 batch size 小于 **16K** 时，SigLIP 显著优于 CLIP；虽然分块机制允许将 batch size 扩展至 **1M**，但实验表明 **32K** 已基本达到性能饱和。凭借优异的细粒度表征与开放权重，SigLIP 及其后续版本 SigLIP-2 迅速取代 CLIP，成为新一代多模态大模型（如 LLaVA-OneVision、Qwen3-VL）的默认视觉编码器。

---

## 3. 后期融合与适配器范式：将视觉特征注入 LLM

有了预训练视觉编码器（CLIP / SigLIP）和强大的预训练纯文本 LLM，最直接的构造视觉语言模型（VLM）的思路是**后期融合（Late Fusion / Adapter-based VLM）**：将视觉编码器提取的 patch 网格连续向量，通过一个轻量级的**连接器 / 投影器（Projector / Adapter）**映射到 LLM 的词嵌入维度，再与文本 token 嵌入拼接后一并输入因果 Transformer 解码器。

### 3.1 LLaVA：极简线性投影与视觉指令微调

**LLaVA（Large Language and Vision Assistant**，Liu et al., 2023）确立了现代开源 VLM 最具影响力的极简架构模板：

- **视觉编码器**：预训练 CLIP（ViT-L/14），提取投影前最后一层（或倒数第二层）的连续 patch 特征网格 $\mathbf{Z}_v$。
- **连接器**：一个单层线性投影矩阵 $\mathbf{W}$，直接执行 $\mathbf{H}_v = \mathbf{W} \cdot \mathbf{Z}_v$ 将视觉特征映射至语言模型的词嵌入空间。相较于 Flamingo（在 LLM 内部插入门控交叉注意力层）或 BLIP-2 的 Q-Former（利用一组可学习 query 通过交叉注意力提取固定数量视觉特征），LLaVA 证明极简投影器不仅实现成本极低，而且能完整保留所有空间 patch 的细粒度信息。
- **语言骨干**：Vicuna（基于 LLaMA 在 ShareGPT 对话数据上微调的语言模型）。

![LLaVA 架构：视觉编码器提取连续特征 Z_v，经线性投影矩阵 W 映射为视觉 token H_v，与语言指令 H_q 拼接送入 LLM](/assets/images/llava-architecture.png)

#### 用纯文本 GPT-4 合成视觉指令数据

LLaVA 的另一核心突破在于解决了高质量多模态指令数据的匮乏问题。研究团队利用 **MS COCO** 图像自带的人工标注描述（captions）和目标检测边界框（bounding boxes + 类别坐标），将纯文本形式的场景元数据送入 **GPT-4**，提示其合成三类多模态训练样本：多轮对话（conversation）、详细描述（detailed description）与复杂推理问答（complex reasoning）。最后将生成的问答重新与原始图像配对，构建了 **158K** 视觉指令微调数据集（LLaVA-Instruct-158K）。

![LLaVA 视觉指令数据生成管线：基于 COCO 图像描述与边界框坐标提示 GPT-4 合成对话、详述与复杂推理样本](/assets/images/llava-gen.png)

#### 两阶段训练策略

1. **阶段一（特征对齐 / Feature Alignment）**：**冻结**视觉编码器和语言模型，仅在大规模图文对上训练投影矩阵 $\mathbf{W}$，使视觉 patch 特征成为 LLM 能够理解的“软视觉词元（visual tokenizer）”。
2. **阶段二（端到端指令微调 / Visual Instruction Tuning）**：继续**冻结**视觉编码器，在 158K 视觉指令数据上联合微调投影矩阵 $\mathbf{W}$ 和语言模型 $f_\phi$。

---

### 3.2 LLaVA-OneVision 与 AnyRes 动态高分辨率

早期 LLaVA 沿用 CLIP 的 $336 \times 336$ 中心裁剪输入，导致密集文本（OCR）、小字表格与复杂图表完全模糊。**LLaVA-OneVision**（Li et al., 2024，承接 LLaVA-1.5 与 LLaVA-NeXT）将单图、多图与视频统一纳入同一套视觉表征框架。

#### 核心架构升级

- **视觉编码器**：SigLIP（SO400M，基础分辨率 $384 \times 384$，patch 大小 $14 \times 14$，每张基础图输出 $27 \times 27 = 729$ 个视觉 token），同时利用最后一层 Transformer 前后的网格特征。
- **投影器**：由单层线性层升级为 **2 层 MLP（带 GELU 激活）**。
- **语言解码器**：Qwen-2（最高至 **72B** 参数规模）。

#### AnyRes 动态高分辨率切块（Adaptive Resolution Tiling）

为了在不扭曲原始宽高比（aspect ratio）的前提下保留高分辨率细节，LLaVA-1.5 / NeXT / OneVision 采用 **AnyRes** 策略：

1. **全局缩略图分支**：将原图整体缩放到编码器基础分辨率（$384 \times 384$），经 SigLIP 编码为 729 个全局语义 token；
2. **局部切片分支**：根据原图分辨率与宽高比，从候选网格集合中选取最优的 $a \times b$ 切分方案（每块 $384 \times 384$），独立编码所有子图并拼接；
3. **Token 上限控制（Higher AnyRes）**：当原图分辨率极高、切块产生的视觉 token 总数超过上限时，对切片特征网格应用**双线性插值（Bilinear Interpolation）**进行空间下采样，再展平送入 LLM。

![LLaVA-OneVision 的 AnyRes 策略：同时保留全局缩放分支与 a×b 高分辨率切片分支，并在 token 过多时经双线性插值压缩](/assets/images/llava-onevision-anyres.png)

#### 三模态统一 Token 预算策略

LLaVA-OneVision 的关键系统洞察在于：**让单图、多图与视频三种输入产生大致相当的视觉 token 序列长度**，从而实现三模态间的无缝联合训练与能力迁移：

| 输入模态 | 分辨率与切片策略 | 单元素 Token 数 | 上限 Token 预算 |
| :--- | :--- | :--- | :--- |
| **单图（Single-Image）** | 高分辨率：1 张全局基础图 + 最多 $N=9$ 个局部切片 | $729$ / 图块 | $(1 + 9) \times 729 = 7290$ tokens |
| **多图（Multi-Image）** | 每张图使用基础分辨率，不切块 | $729$ / 图 | $12 \times 729 = 8748$ tokens |
| **视频（Video）** | 降低每帧空间分辨率（经双线性池化至 $14 \times 14$） | $196$ / 帧 | $32 \times 196 = 6272$ tokens |

![LLaVA-OneVision 三模态统一 Token 长度分配：单图高分辨率、多图基础分辨率、视频每帧降采样，均控制在 6K–9K token 量级](/assets/images/llava-onevision-modalities.png)

#### 数据工程与“由易到难”课程训练

LLaVA-OneVision 的核心数据哲学是**重质轻量（quality over quantity）**——正如讲义强调的，在“视觉编码器 + 投影器 + LLM”的标准架构定型之后，绝大部分工程红利都来自高度精细的数据配比与合成任务数据。

以单图指令微调阶段的 **3.2M** 数据为例，其来源被精心划分为五大板块：
- **General（36.1%）**：通用问答与描述（LLaVA-158K、ShareGPT4V、Vision FLAN、VQAv2、RefCOCO 等）；
- **Doc / Chart / Screen（20.6%）**：文档、图表与屏幕理解（UReader QA 252.9K、ChartQA、DocVQA、AI2D、Screen2Words 等）；
- **Math / Reasoning（20.1%）**：多模态数学与几何推理（MAVIS 187.4K、Geo170K、TabMWP、MathQA 等）；
- **Language（14.3%）**：纯文本指令数据（Magpie Pro 450K），用于防止语言能力退化；
- **General OCR（8.9%）**：手写体、印刷体与场景文字识别（OCR-VQA、HME100K、SynthDoG-EN 等）。

![LLaVA-OneVision 单图 3.2M 指令微调数据集构成：通用、文档图表、数学推理、纯文本与 OCR 均衡配比](/assets/images/llava-onevision-data-1.png)

训练流程采用**由易到难（easier to harder）的三阶段课程学习**：

| 训练阶段 | 阶段目标 | 分辨率与 Token 上限 | 数据规模 | 可训练参数 | 学习率（Vision / Proj+LLM） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage-1** | 语言-图像对齐 | 384px（729 tokens） | 558K（LCS） | 仅 Projector（72B 版仅 72M 可训） | $1\times 10^{-3}$ / $1\times 10^{-3}$ |
| **Stage-1.5** | 高质量知识学习 | $384 \times \{2\times 2, 1\times \{2,3\}, \{2,3\}\times 1\}$（上限 $729\times 5$） | 4M 单图 | 全参数（73.2B） | $2\times 10^{-6}$ / $1\times 10^{-5}$ |
| **Stage-2 (SI → OV)** | 视觉指令微调 | $384 \times \{1\times 1 \cdots 6\times 6\}$（上限 $729\times 10$） | 3.2M 单图 + 1.6M 多图/视频 | 全参数（73.2B） | $2\times 10^{-6}$ / $1\times 10^{-5}$ |

![LLaVA-OneVision 三阶段课程训练配置表：分辨率由固定 384px 逐步放大至 6×6 网格，视觉编码器采用更小的微调学习率](/assets/images/llava-onevision-training.png)

由于三模态共享高度一致的 token 布局，模型展现出显著的**跨模态能力迁移（cross-modal transfer）**：
- 仅在单图上学习的图表与示意图理解能力，自动泛化至多图对比分析；
- 单图 OCR 能力与多图跨帧关系推理相结合，涌现出零样本 **GUI 智能体（GUI-based agent）** 操作能力；
- 单图上的视觉提示（visual prompting，如在目标上画红圈）能够直接迁移到视频追踪与理解任务中。

---

### 3.3 Qwen-VL 家族三代演进：从固定适配器到原生分辨率、MRoPE 与 DeepStack

如果说 LLaVA 展示了开源学术界如何用极简架构和精炼数据快速迭代，那么 **Qwen-VL → Qwen2-VL → Qwen3-VL** 三代演进则完整呈现了工业级旗舰多模态大模型的架构与数据进化路径。

#### 第一代：Qwen-VL（2023）

- **视觉编码器**：OpenCLIP 的 **ViT-bigG**（$14 \times 14$ patch）。
- **适配器**：**单层交叉注意力（one-layer Cross-Attention）**，引入 2D 绝对位置编码，并使用一组可学习 query 将任意图像压缩为**固定 256 个视觉 token**。
- **结构化定位词元**：引入 `<img>`、`<box>`、`<ref>` 等特殊 token，使模型能以纯文本格式输出目标检测坐标与指代定位（grounding）。
- **三阶段训练与大规模数据清洗**：
  - **Stage 1（弱监督大规模预训练）**：冻结 LLM，训练 ViT 与 Cross-Attention 适配器。原始收集 **5B** 图文对（LAION-en 2B、DataComp 1.4B、Coyo 700M、LAION-COCO 600M、LAION-zh 108M 及 220M 内部数据等），经严格清洗后保留 **1.4B（留存率 28%）**。
  - **Stage 2（高分辨率多任务预训练）**：提高输入分辨率，解冻**全部参数**联合训练。数据包含 Captioning（19.7M）、VQA（3.6M）、Grounding（3.5M）、Ref Grounding（8.7M）、Grounded Captioning（8.7M）、OCR（24.8M，含 SynthDoG 与 Common Crawl PDF/HTML）以及 **7.8M 纯文本自回归数据**。
  - **Stage 3（指令微调）**：冻结视觉编码器，微调适配器与 LLM，接入多模态交错对话数据。

![Qwen-VL 三阶段训练范式：Stage 1 冻 LLM 训视觉，Stage 2 高分辨率全参多任务训练，Stage 3 冻视觉训对话微调](/assets/images/qwen-vl-stages.png)

#### 第二代：Qwen2-VL（2024）——原生动态分辨率与 MRoPE

Qwen-VL 将所有图像压缩为固定 256 token 极大制约了高分辨率与长宽比极端的图像（如长网页截图、窄条公式图）。**Qwen2-VL** 彻底摒弃了固定分辨率裁剪与网格切片，转向**原生动态分辨率（Naive Dynamic Resolution）**：

- **视觉编码器**：675M 参数的 ViT（由 DFN 预训练权重初始化），直接接收任意原生尺寸的图像 patch，移除了固定尺寸的 2D 绝对位置编码。
- **空间 $2\times 2$ 压缩**：对 ViT/14 输出的相邻 $2\times 2$ 视觉特征块经 MLP 合并为 1 个视觉 token，再加上起止界定符 `<|vision_start|>` 与 `<|vision_end|>`。例如一张 $224 \times 224$ 图像（原本 $16\times 16 = 256$ patch）经 $2\times 2$ 压缩后变为 $8\times 8 + 2 = 66$ 个 token；而一张 $8204 \times 1092$ 的超长网页截图可原生编码为 11,427 token，一条 $28 \times 224$ 的数学公式仅需 8 token！视频按 **2 fps** 采样，单视频上限 **16,384 tokens**。

![Qwen2-VL 原生动态分辨率架构：超长网页图、极窄公式图、宽屏风景图与视频均按原生比例动态生成对应数量的视觉 token](/assets/images/qwen2-vl-architecture.png)

- **多模态旋转位置编码（MRoPE / Multimodal RoPE）**：标准 1D RoPE 只能表达一维序列顺序，无法显式刻画视频帧的时间轴与图像的二维空间坐标。MRoPE 将每个注意力头的旋转嵌入维度切分为三组，分别编码 **时间 $t$（Time）、高度 $h$（Height）与宽度 $w$（Width）**：
  - 对于视频帧中的视觉 token，分配三维坐标 $(t, h, w)$（静态单图则 $t$ 为常量）；
  - 对于文本 token，三个轴赋予完全相同的递增位置索引 $(p, p, p)$，此时 MRoPE 在数学上严格退化为标准 1D RoPE，实现与预训练纯文本 Qwen2 的零摩擦兼容。

![Qwen2-VL 多模态旋转位置编码（MRoPE）：视频与图像 token 使用 (t, h, w) 三维位置坐标，后续文本 token 使用 (p, p, p) 退化为标准 1D RoPE](/assets/images/qwen2-vl-mrope.png)

- **训练策略**：沿用三阶段范式（Stage 1 仅训练视觉编码器；Stage 2 全参数多模态训练；Stage 3 在指令微调集上训练语言模型）。

#### 第三代：Qwen3-VL（2025–2026）——交错 MRoPE、DeepStack 与超长上下文

**Qwen3-VL**（2025 年底发布，覆盖稠密与 MoE 架构，旗舰版本为 **Qwen3-VL 235B-A22B**，支持 **256K** 超长上下文）在 Qwen2-VL 基础上引入了多项精巧而关键的架构与训练改进：

1. **视觉编码器升级为 SigLIP-2**：保持与 SigLIP 相同的编码器主干，结合更强的多任务预训练表征。
2. **交错 MRoPE（Interleaved MRoPE）**：Qwen2-VL 原始 MRoPE 按连续分块排布三轴维度 `[t t t t w w w w h h h h]`。由于 RoPE 的旋转频率随维度索引从高频递减至低频，分块排布会导致时间轴独占高频而宽度轴独占低频，削弱长视频时间建模与精细空间对齐能力。Qwen3-VL 将其改为**交错排布 `[t w h t w h t w h t w h]`**，使时间、宽度与高度三个维度均匀分布于全部低频与高频频段。
3. **显式文本时间戳（Explicit Video Timestamps）**：不再仅依赖位置编码隐式推算视频时刻，而是直接在视频帧序列之间插入可读的文本时间戳 token（如 `<0.0 seconds>`、`<4.0 seconds>`），大幅提升长视频事件定位精度。
4. **DeepStack 跨层视觉融合**：传统 VLM 仅在 LLM 的第 0 层（输入嵌入层）注入视觉编码器最后一层的特征。Qwen3-VL 引入 **DeepStack**，从视觉编码器的多个中间层提取多尺度特征（兼具底层纹理细节与高层语义），分别直接注入 LLM 底层多个 Transformer Block（Block 1、Block 2、Block 3 等）的视觉 token 位置。
5. **平方根归一化每 Token 损失（Square-root-normalized per-token loss）**：由于单个长视频可能包含上万 token 而短文本问答仅有数十 token，常规按 token 平均的交叉熵损失会让长视频梯度主导优化并破坏文本平衡。采用平方根加权归一化有效缓解了模态间的样本长度失衡。

![Qwen3-VL 整体架构：支持原生分辨率与显式视频时间戳，并通过 DeepStack 将多层视觉特征注入 LLM 底层多个 Transformer Block](/assets/images/qwen3-vl.png)

#### Qwen3-VL 四阶段预训练与后训练

Qwen3-VL 将预训练细化为四个阶段，上下文窗口从 8K 逐步拉升至 262K，随后进行长思维链（Long CoT）SFT、知识蒸馏与强化学习（RL）后训练：

| 预训练阶段 | 训练目标 | 可训练模块 | Token 预算 | 序列长度 |
| :--- | :--- | :--- | :--- | :--- |
| **S0** | 视觉-语言对齐（Vision-Language Alignment） | 仅 Merger（适配器） | 67B | 8,192 |
| **S1** | 多模态预训练（Multimodal Pre-Training） | 全部参数 | ~1T | 8,192 |
| **S2** | 长上下文预训练（Long-Context Pre-Training） | 全部参数 | ~1T | 32,768 |
| **S3** | 超长上下文适应（Ultra-Long-Context Adaptation） | 全部参数 | 100B | 262,144 |

![Qwen3-VL 四阶段预训练进度表：从 67B Merger 对齐起步，经两轮各 ~1T 全参训练，最终在 100B token 上扩展至 262K 序列长度](/assets/images/qwen3-vl-pretraining.png)

在涵盖 STEM 推理、文档理解、2D/3D 空间定位、多图、视频与多模态 GUI Agent 的全套评测中，开源的 **Qwen3-VL 235B-A22B（thinking / instruct）** 达到与闭源旗舰 Gemini 2.5 Pro、OpenAI GPT-5 及 Claude Opus 4.1 并驾齐驱甚至多项领先的 SOTA 水平（例如 DocVQA 97.1、MathVista 85.8、RefCOCO-avg 92.1、ScreenSpot Pro 62.0）。

![Qwen3-VL 235B-A22B 与 Gemini 2.5 Pro、GPT-5、Claude Opus 4.1 的多模态基准综合对比](/assets/images/qwen3-vl-results.png)

---

## 4. 早期融合与原生多模态模型：Chameleon

至此讨论的所有 VLM（LLaVA、LLaVA-OneVision、Qwen-VL 系列）都遵循“连续视觉编码器 + LLM”的后期融合范式。它们在视觉理解上极为强大，却存在一个根本缺陷：**只能输入图像，无法直接生成图像**——因为 LLM 的输出头（LM Head）是对离散词表执行 softmax 采样，无法直接预测连续的 CLIP/SigLIP 特征并还原为像素（必须外接独立的扩散模型如 Diffusion / Flow Matching）。

### 4.1 Chameleon：混合模态统一离散 Token 流

Meta 提出的 **Chameleon**（Chameleon Team, 2024）走向了完全相反的**早期融合（Early-Fusion）**路线：将图像与文本从一开始就全部映射为**同一套共享词表中的离散 token**，使用单一的自回归 Transformer 对任意交错的图文序列执行统一的下一个 token 预测（Next-Token Prediction）。

![Chameleon 早期融合架构：(a) 混合模态预训练与 (b) 混合模态生成均在同一自回归 LM 中统一预测文本与图像离散 token](/assets/images/chameleon.png)

这种统一范式使模型能够在一个前向生成流中自由交替输出文字与图像（例如直接回答图文混排的菜谱、教程或分步插图）：

![Chameleon 混合模态交错生成示例：单次推理同时输出连贯文本与配套生成图像](/assets/images/chameleon-example.png)

### 4.2 离散视觉分词器：VQ-VAE

要让图像进入离散词表并在生成后还原为像素，视觉编码器必须输出离散索引而非连续特征。Chameleon 采用基于 **VQ-VAE（Vector Quantized Variational Autoencoder**，van den Oord et al., 2017；及后续 VQ-GAN / Gafni et al., 2022 改进）的离散图像分词器：

1. **编码（Encoder $q_\phi(z|x)$）**：卷积/残差编码器将原始图像 $x$ 下采样为连续隐特征网格 $z_e(x)$；
2. **向量量化（Vector Quantization）**：维护一个包含 $K$ 个可学习码字向量的码本（Codebook）$\mathbf{E} \in \mathbb{R}^{K \times D}$。对网格中的每个特征向量，查找欧氏距离最近的码字索引 $k^* = \arg\min_k \|z_e(x) - \mathbf{e}_k\|_2$，替换为其对应的码字向量 $z_q = \mathbf{e}_{k^*}$；
3. **解码重构（Decoder $p_\theta(x|z_q)$）**：解码器将量化后的特征网格重构回像素空间，最小化重构损失与量化损失之和 $\mathcal{L} = \mathcal{L}_{\text{recon}} + \mathcal{L}_{\text{vq}}$。

![VQ-VAE 离散视觉分词原理：编码器输出连续隐特征，经最近邻查表映射为码本离散索引，再由解码器重构原图](/assets/images/vq-vae.png)

以下是 VQ-VAE 量化层与直通估计器（Straight-Through Estimator）的 PyTorch 核心实现：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings: int = 8192, embedding_dim: int = 256, beta: float = 0.25):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.beta = beta
        self.codebook = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / num_embeddings, 1.0 / num_embeddings)

    def forward(self, z_e: torch.Tensor):
        # z_e: [B, H, W, D] 连续隐特征网格
        flat_z = z_e.reshape(-1, self.embedding_dim)  # [B*H*W, D]

        # 计算到全部 K 个码字的平方欧氏距离: ||z - e||^2 = ||z||^2 + ||e||^2 - 2 z·e^T
        dists = (
            flat_z.pow(2).sum(dim=1, keepdim=True)
            + self.codebook.weight.pow(2).sum(dim=1)
            - 2.0 * flat_z @ self.codebook.weight.T
        )
        indices = dists.argmin(dim=1)                             # [B*H*W] 离散视觉 token ID
        z_q = self.codebook(indices).view_as(z_e)                 # [B, H, W, D]

        # 码本更新项（拉近 e -> sg[z_e]）+ 承诺损失项（约束 z_e -> sg[e]）
        codebook_loss = F.mse_loss(z_q, z_e.detach())
        commitment_loss = F.mse_loss(z_e, z_q.detach())
        vq_loss = codebook_loss + self.beta * commitment_loss

        # Straight-Through Estimator：前向值为 z_q，反向梯度直接复制给 z_e
        z_q_st = z_e + (z_q - z_e).detach()
        return z_q_st, indices.view(z_e.shape[:-1]), vq_loss
```

在 Chameleon 的具体配置中：
- 一张 **$512 \times 512$** 图像被编码为 **$1024$ 个离散 token**（对应 $32 \times 32$ 空间网格，压缩倍率 $16\times$）；
- 视觉码本大小为 **$8192$**，与重新训练的 BPE 文本词表合并形成统一词表（含 `<Start Image>`、`<End Image>` 等模态界定符）。

### 4.3 两阶段预训练与跨模态稳定性危机

#### 大规模混合模态数据配比

- **Stage 1（占总训练步数 80%）**：大规模无监督多模态预训练，共计 **4.8T tokens**，由以下三类数据混合而成：
  - **2.9T** 纯文本 tokens；
  - **1.5T** 图文对（text/image pairs）tokens；
  - **400B** 图文交错（interleaved text/image）文档 tokens。
- **Stage 2（占总训练步数 20%）**：退火与提质阶段，由 **50%** Stage 1 数据分布与 **50%** 精选高质量数据混合构成。

#### 训练稳定性问题：模态熵不对称、范数增长与 Logit 漂移

Chameleon 论文揭示了早期融合多模态模型在大规模扩展（特别是 34B 规模）时极具代表性的训练发散现象：

- **根因**：文本 token 与图像 token 具有截然不同的统计特性——**文本 token 熵较低（信息密度高、上下文高度可预测），而图像离散 token 熵较高（局部像素纹理存在大量等价高频变化）**。当两种模态共享同一组 Transformer 权重与输出 softmax 时，模型倾向于通过不断放大某一模态的隐状态范数来“赢得”梯度竞争，进而触发**激活范数失控增长（norm growth）**与 **logit 漂移（logit drift）**，最终导致训练损失尖峰甚至 NaN 崩溃。
- **核心修复机制**：
  1. **QK-Norm**：在自注意力点积之前，分别对 Query 和 Key 向量施加 LayerNorm（或 RMSNorm），从源头截断隐状态范数放大向注意力 logits 的传导；
  2. **z-loss 正则化**：在交叉熵损失中加入 $\lambda_z (\log Z)^2$ 惩罚项（其中 $Z = \sum_v e^{z_v}$ 为 softmax 配分函数），迫使输出 logits 的整体偏移量锚定在 0 附近，彻底抑制 logit drift；
  3. **归一化重排（Norm Reordering / Swin-style 布局）**：配合残差分支的归一化位置调整与 dropout 控制，实现 34B 混合模态模型的长程稳定收敛。

#### 早期融合离散路线的优劣权衡

- **优势**：架构极致统一与优雅，仅用标准自回归离散 token 预测即可原生支持图文交错理解与生成。
- **局限**：**离散量化不可避免地造成高频视觉信息损失**。将 $512\times 512$ 图像强行压缩到 1024 个来自 8192 码本的离散符号中，在密集 OCR、精细图表与小字体文档理解任务上显著落后于采用连续 SigLIP 编码器与原生动态分辨率的后期融合 VLM（如 Qwen3-VL）。

---

## 5. 全讲总结：多模态基础模型的核心张力与主流范式

第 17 讲在结尾提炼了当下前沿多模态系统设计的四项核心判断：

1. **多模态已是前沿模型的标配**：下一代基础模型普遍以原生多模态（natively multimodal）乃至全模态（omni）为目标，而不再是“纯文本模型 + 临时外挂”。
2. **根本挑战在于非文本编码**：如何把连续、高冗余的视觉/音频信号编码为既紧凑又无损细节的 token 序列，直接决定了模型的能力上限与推理延迟（visual token explosion）。
3. **理解与生成存在内在目标冲突**：视觉**理解（comprehension）**需要高度抽象的语义表征与可变高分辨率细节（如 OCR），而视觉**生成（generation）**需要保真度极高的底层纹理重构能力——单一离散分词器往往顾此失彼。
4. **混合数据平衡决定训练成败**：图像与视频的单位 token 信息密度远低于文本，必须在损失加权（如 Qwen3-VL 的平方根归一化）、token 预算控制（如 LLaVA-OneVision 三模态对齐）以及架构稳定性（如 Chameleon 的 QK-Norm 与 z-loss）上协同设计。
5. **当前工业界的主流务实架构**：综合理解保真度与生成质量，现阶段最具竞争力的方案往往是**“连续视觉编码器（理解） + Transformer 骨干（推理融合） + 扩散模型（高质量非文本生成）”**的混合体系，而全离散早期融合与混合自回归-扩散架构仍是持续演进的前沿探索方向。
