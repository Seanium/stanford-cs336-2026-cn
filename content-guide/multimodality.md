---
title: L17 图解导学：多模态语言模型与原生统一架构
---

本导学面向 **Stanford CS336 (Spring 2026) Lecture 17：多模态语言模型**，沿着“视觉 Token 算力账本 $\to$ 对比损失梯度动力学 $\to$ 动态高分辨率与 3D 位置编码 $\to$ VQ-VAE 离散量化与直通梯度 $\to$ 早期融合稳定性与架构权衡”五步主线，完整展开讲义背后的数学推导与系统权衡。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 双塔对比表征（CLIP &amp; SigLIP）</div>
    <p>将百万级标注监督替换为十亿级弱监督图文对；通过对称 InfoNCE 或解耦 Sigmoid 损失学习开放词汇语义空间。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 后期融合与动态高分辨率</div>
    <p>从 LLaVA 单层投影出发，经 AnyRes 多块切片与 Qwen2/3-VL 原生动态分辨率，在 OCR 细粒度与序列长度间寻优。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. 时空位置编码与跨层融合</div>
    <p>MRoPE 到 Interleaved MRoPE 让时间/高/宽共享全频谱；DeepStack 打破仅在输入层注入视觉信息的瓶颈。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 原生离散早期融合（Chameleon）</div>
    <p>用 VQ-VAE 将图像离散化为共享词表 token，实现统一自回归理解与生成，并以 QK-Norm 与 z-loss 抑制模态竞争发散。</p>
  </div>
</div>

---

## <span class="step-badge">Step 1</span> 视觉 Token 爆炸：Patch 数量、AnyRes 预算与注意力二次开销

<div markdown="1" class="intuition-box">
<span class="box-label">核心直觉：为什么不能直接把像素喂给 Transformer？</span>

一张 $384 \times 384$ 的 RGB 图像包含 $147,456$ 个像素。如果每个像素作为一个 token，标准自注意力的复杂度 $\mathcal{O}(L^2)$ 将高达 $2.17 \times 10^{10}$ 次两两交互，远超单卡显存与算力承载上限。因此，所有现代视觉编码器（ViT）与视觉语言模型（VLM）的第一步工程决策，都是**在空间细节保真度与视觉 token 序列长度 $L_v$ 之间做定量折中**。
</div>

![Vision Transformer 图像分块（Patchification）流程：将二维图像切分为固定大小 Patch 并线性映射为连续 token 序列](/assets/images/vit.png)

<div markdown="1" class="formula-card">
<span class="box-label">数学推导 1：从单图 Patch、AnyRes 切片到 LLM Prefill 二次代价</span>

设输入图像分辨率为 $H \times W$，ViT 的不重叠 Patch 尺寸为 $P \times P$（CLIP 与 SigLIP 常用 $P=14$）：

**1. 基础 ViT 视觉 Token 数**

$$
N_{\text{base}} = \left\lfloor \frac{H}{P} \right\rfloor \cdot \left\lfloor \frac{W}{P} \right\rfloor
$$

- **CLIP ViT-L/14@336px**：$\lfloor 336/14 \rfloor^2 = 24 \times 24 = 576$ 个视觉 token（若含 `[CLS]` 则为 577）；
- **SigLIP SO400M@384px**：$\lfloor 384/14 \rfloor^2 = 27 \times 27 = 729$ 个视觉 token。

**2. LLaVA-OneVision 的 AnyRes 切块总 Token 预算**

若保留 $1$ 张全局缩略图并按 $a \times b$ 网格切分高分辨率原图（每块编码为 $N_{\text{base}}$），总视觉 token 数为：

$$
N_{\text{AnyRes}} = (1 + a \cdot b) \cdot N_{\text{base}}
$$

以 SigLIP（$N_{\text{base}} = 729$）为例，当网格达到 $3 \times 3$（$a \cdot b = 9$）时，单张高清图立即产生 $(1 + 9) \times 729 = 7290$ 个 token。当 $a \cdot b$ 更大（如 $6 \times 6$）时，必须对切片特征执行双线性插值空间下采样以硬截断至上限 $7290$。

**3. Qwen2-VL 原生动态分辨率与 $2 \times 2$ 空间压缩**

不对原图做固定网格切片，而是直接将原生尺寸按 $P=14$ 切块，再通过 MLP 将相邻 $2 \times 2$ 个 patch 特征合并为 $1$ 个 token，并包裹首尾界定符（$+2$）：

$$
N_{\text{Qwen2-VL}} = \frac{H \cdot W}{(2P)^2} + 2 = \frac{H \cdot W}{4 P^2} + 2
$$

代入 $H=W=224, P=14$，得 $N_{\text{Qwen2-VL}} = \frac{224^2}{4 \times 196} + 2 = 64 + 2 = 66$ tokens，比未压缩的 $256$ patch 减少了 **$4\times$** 序列长度。

**4. LLM 推理阶段的 Prefill 算力与 KV Cache 显存放大**

设 LLM 有 $n_L$ 层、隐藏维度 $d$、GQA 键值头数为 $n_{kv}$、每头维度 $d_h$、BF16 精度（2 字节/元素）。一段长度为 $L = L_v + L_t$ 的多模态输入，其 Prefill 阶段的注意力点积 FLOPs 与 KV Cache 显存分别为：

$$
\text{FLOPs}_{\text{attn}} \approx 4 \, n_L \, L^2 d, \qquad \text{Mem}_{\text{KV}} = 2 \, n_L \, n_{kv} \, d_h \, L \times 2\text{ bytes}
$$

视觉 token 长度 $L_v$ 一旦翻倍（例如单图分辨率长宽各增至 $2\times$ 导致 $L_v$ 变为 $4\times$），**KV Cache 线性暴增 $4\times$，而自注意力二次项 FLOPs 将激增 $16\times$**。这就是多模态系统在单图、多图、视频三种场景下必须严格设计统一 token 预算的根本物理原因。
</div>

![LLaVA-OneVision 三模态 Token 长度预算：单图保留高分辨率切片（上限 7290），多图采用基础分辨率（上限 8748），视频对每帧空间下采样至 196 tokens（上限 6272）](/assets/images/llava-onevision-modalities.png)

---

## <span class="step-badge">Step 2</span> 对称 CLIP InfoNCE 梯度动力学与 SigLIP 损失解耦

CLIP 将视觉预训练从昂贵的封闭分类推向开放词汇语义对齐，但它的损失函数对温度参数 $\tau$ 与 batch size $N$ 极其敏感。本节通过显式求导，看清 CLIP 的梯度如何工作，以及 SigLIP 为何能以更少算力超越 CLIP。

![CLIP 双塔对称对比框架：最大化批内 N 对匹配图文的对角线余弦相似度](/assets/images/clip.png)

<div markdown="1" class="formula-card">
<span class="box-label">数学推导 2：CLIP 对称 InfoNCE 损失与温度 $\tau$ 对困难负样本的调控</span>

给定包含 $N$ 对图文的 mini-batch，经线性投影与 $L_2$ 归一化得到单位向量 $\hat{\mathbf{v}}_i, \hat{\mathbf{t}}_j \in \mathbb{R}^{d_e}$（$\|\hat{\mathbf{v}}_i\|_2 = \|\hat{\mathbf{t}}_j\|_2 = 1$）。定义温度缩放后的相似度 logits 矩阵：

$$
S_{ij} = \frac{\hat{\mathbf{v}}_i^\top \hat{\mathbf{t}}_j}{\tau} = e^{t} \, \hat{\mathbf{v}}_i^\top \hat{\mathbf{t}}_j, \qquad \tau = e^{-t} > 0
$$

**1. 对称 InfoNCE 目标函数**

图像到文本方向（按行 softmax）与文本到图像方向（按列 softmax）的交叉熵均值为：

$$
\mathcal{L}_{I \to T} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(S_{ii})}{\sum_{j=1}^{N} \exp(S_{ij})}, \qquad \mathcal{L}_{T \to I} = -\frac{1}{N}\sum_{j=1}^{N} \log \frac{\exp(S_{jj})}{\sum_{i=1}^{N} \exp(S_{ij})}
$$

$$
\mathcal{L}_{\text{CLIP}} = \frac{1}{2}\left(\mathcal{L}_{I \to T} + \mathcal{L}_{T \to I}\right)
$$

**2. 对图像表征 $\hat{\mathbf{v}}_i$ 求梯度**

令 $p_{ij} = \frac{\exp(S_{ij})}{\sum_{k=1}^{N} \exp(S_{ik})}$ 表示图像 $i$ 对文本 $j$ 的预测概率。对 $\mathcal{L}_{I \to T}$ 关于 $\hat{\mathbf{v}}_i$ 求偏导：

$$
\frac{\partial \mathcal{L}_{I \to T}}{\partial \hat{\mathbf{v}}_i}
= -\frac{1}{N}\left(\frac{\partial S_{ii}}{\partial \hat{\mathbf{v}}_i} - \sum_{j=1}^{N} p_{ij} \frac{\partial S_{ij}}{\partial \hat{\mathbf{v}}_i}\right)
= \frac{1}{N\tau}\left[ \underbrace{(p_{ii} - 1)\,\hat{\mathbf{t}}_i}_{\text{拉近正样本方向}} + \underbrace{\sum_{j \neq i} p_{ij}\,\hat{\mathbf{t}}_j}_{\text{推远负样本加权和}} \right]
$$

**3. 温度 $\tau$ 的双重动力学效应**

- **困难负样本聚焦（Hard-Negative Mining）**：当 $\tau$ 变小时，softmax 分布 $p_{ij}$ 急剧锐化，权重几乎全部集中在与 $\hat{\mathbf{v}}_i$ 余弦相似度最高的少数“困难负样本” $\hat{\mathbf{t}}_j$ 上，迫使特征空间在局部精细分离；
- **梯度爆炸风险**：梯度整体乘以前置系数 $\frac{1}{\tau} = e^t$。若 $\tau \to 0$，即使微小的预测误差也会产生极大梯度震荡。因此在 CLIP 代码实现中，必须将可学习缩放因子 $e^t$ 硬裁剪在上限 $100$（即 $\tau \ge 0.01$）。

**4. 为什么 SigLIP 可以彻底解耦 Batch Size？**

CLIP 的分母 $\sum_{k=1}^{N} \exp(S_{ik})$ 强耦合了全批 $N$ 个样本，跨 GPU 训练前必须执行代价高昂的 `AllGather` 收集全部嵌入并物化 $N \times N$ 矩阵。SigLIP 将每一对 $(i, j)$ 改写为**独立二分类 Sigmoid 损失**：

$$
\mathcal{L}_{\text{SigLIP}} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{j=1}^{N} \log \sigma\!\left(y_{ij}\left(e^{t'} \hat{\mathbf{v}}_i^\top \hat{\mathbf{t}}_j + b\right)\right), \qquad y_{ij} = \begin{cases} +1, & i = j \\ -1, & i \neq j \end{cases}
$$

其中 $\sigma(u) = (1 + e^{-u})^{-1}$。由于不存在跨列求和分母，梯度完全按 $(i, j)$ 对局部可加：

$$
\frac{\partial \mathcal{L}_{\text{SigLIP}}}{\partial S_{ij}} = -\frac{1}{N}\, y_{ij}\,\sigma\!\left(-y_{ij}(S_{ij} + b)\right)
$$

**为什么 SigLIP 必须引入可学习负偏置 $b$（如初值 $b = -10$）？**在一个 batch 中仅有 $N$ 个正样本对，却有 $N^2 - N$ 个负样本对（正负比例 $1:(N-1)$）。若没有负偏置 $b$，初始时刻 $\hat{\mathbf{v}}_i^\top \hat{\mathbf{t}}_j \approx 0$ 时每个负样本都贡献 $\sigma(0) = 0.5$ 的推斥梯度，海量负样本会瞬间压垮正样本梯度导致训练崩溃。设 $b \approx -\ln(N-1) < 0$ 后，负样本的初始概率 $\sigma(b) \approx \frac{1}{N-1}$，使得 $N-1$ 个负样本的总初始梯度幅值恰好与 $1$ 个正样本平衡！
</div>

![SigLIP 分块环形并行机制：每张卡固定本地图像嵌入，环形轮转文本分块并累加局部损失，免去全局 N×N 矩阵物化](/assets/images/siglip-parallelism.png)

---

## <span class="step-badge">Step 3</span> 后期融合 VLM 的架构跃迁：连接器、Interleaved MRoPE 与 DeepStack

如何把连续视觉编码器（CLIP / SigLIP）的输出高效注入纯文本 LLM？从 2023 年的 LLaVA、Qwen-VL 到 2025–2026 年的 Qwen2/3-VL，连接器设计与位置编码经历了三次关键演进。

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>固定压缩连接器（Qwen-VL / Q-Former）</h4>
    <p>使用单层 Cross-Attention + 可学习 Query 将任意图像压缩为固定 256 token。</p>
    <ul>
      <li><strong>优点</strong>：序列极短，预训练与推理显存恒定。</li>
      <li><strong>缺点</strong>：强信息瓶颈，密集文档 OCR 与极端宽高比图像细节严重丢失。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>极简投影 + AnyRes（LLaVA / OneVision）</h4>
    <p>用线性层或 2 层 MLP 直接映射全部 patch，高清图按 $a\times b$ 网格切片。</p>
    <ul>
      <li><strong>优点</strong>：完整保留空间细节，无需修改原 ViT 位置编码。</li>
      <li><strong>缺点</strong>：固定网格切片割裂跨块连续语义，冗余边界填充浪费 token。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>原生动态 + DeepStack（Qwen2/3-VL）</h4>
    <p>ViT 原生接收任意尺寸，经 $2\times 2$ MLP 合并并用 DeepStack 注入 LLM 多个底层 Block。</p>
    <ul>
      <li><strong>优点</strong>：零裁切畸变，小公式仅占 8 token、长网页可达 11K token，兼具多尺度特征。</li>
      <li><strong>缺点</strong>：需要专门设计的 3D 时空位置编码（MRoPE）与长度均衡损失。</li>
    </ul>
  </div>
</div>

![LLaVA 极简投影架构：冻结/微调视觉编码器输出连续网格特征，经投影器直接拼接至文本嵌入序列](/assets/images/llava-architecture.png)

<div markdown="1" class="formula-card">
<span class="box-label">数学推导 3：从 MRoPE 到 Interleaved MRoPE 的频谱均衡与平方根损失归一化</span>

**1. 标准 1D RoPE 与 Qwen2-VL 的分块 3D MRoPE**

回顾标准 1D RoPE：对于头维度 $d_h$，将其两两配对形成 $d_h / 2$ 个旋转平面，第 $m$ 个平面的角频率为：

$$
\theta_m = b^{-2m / d_h}, \qquad m \in \{0, 1, \dots, d_h/2 - 1\}
$$

其中 $m$ 越小对应**高频**（相位随位置快速旋转，对局部相邻位置敏感），$m$ 越大对应**低频**（相位缓慢变化，负责长程距离衰减建模）。

Qwen2-VL 的 **MRoPE** 将 $d_h/2$ 个旋转平面按**连续分块**分配给时间 $t$、高度 $h$、宽度 $w$ 三轴：

$$
\text{Qwen2-VL 分块排布：}\quad [\underbrace{t, t, \dots, t}_{\text{高频段}}, \; \underbrace{h, h, \dots, h}_{\text{中频段}}, \; \underbrace{w, w, \dots, w}_{\text{低频段}}]
$$

对于第 $i$ 个视觉 token 的三维坐标 $(t_i, h_i, w_i)$，与坐标 $(t_j, h_j, w_j)$ 的注意力内积只依赖三轴相对位移 $(\Delta t, \Delta h, \Delta w) = (t_i - t_j, h_i - h_j, w_i - w_j)$；而文本 token 赋值为 $(p, p, p)$，自动退化回 1D 相对位置 $\Delta p$。

**2. Qwen3-VL 为何改为 Interleaved MRoPE？**

上述分块排布存在隐蔽缺陷：**时间轴 $t$ 全部集中在高频段，而宽度轴 $w$ 全部集中在低频段**。当处理长达数千帧的视频时，仅有高频分量的时间轴容易发生相位混叠（aliasing），难以稳定区分长时距事件；而仅有低频分量的宽度轴则降低了水平方向相邻字符（如密集文本行 OCR）的分辨力。

Qwen3-VL 改用**交错排布（Interleaved MRoPE）**：

$$
\text{Qwen3-VL 交错排布：}\quad [t, w, h, \; t, w, h, \; t, w, h, \; \dots]
$$

令平面索引 $m \equiv 0 \pmod 3$ 分配给 $t$、$m \equiv 1 \pmod 3$ 分配给 $w$、$m \equiv 2 \pmod 3$ 分配给 $h$，使时间、宽度与高度**同时覆盖从最高频到最低频的完整频谱**，在长视频时序建模与高分辨率空间 OCR 上取得双赢。

**3. 平方根归一化每 Token 损失（Square-Root-Normalized Per-Token Loss）**

混合批训练中，一条纯文本样本可能仅有 $L_1 = 64$ 个监督 token，而一条长视频样本可能有 $L_2 = 10,000$ 个监督 token：
- 若按**全局 token 等权平均**（标准做法），长视频对梯度的贡献是短文本的 $156\times$，导致文本与短指令能力被淹没；
- 若按**样本等权平均**（每个样本除以 $L_s$），则长序列中每个 token 的梯度被过度稀释 $156\times$，收敛极慢。

Qwen3-VL 采用折中的**平方根长度加权**，每个样本的权重介于样本平均与 token 平均之间：

$$
\mathcal{L}_{\text{batch}} = \frac{\sum_{s=1}^{B} \frac{1}{\sqrt{L_s}} \sum_{k=1}^{L_s} \ell_{s,k}}{\sum_{s=1}^{B} \sqrt{L_s}}
$$

这样每个样本的有效梯度权重正比于 $\sqrt{L_s}$——既尊重长多模态序列包含的更多信息量，又防止超长视频单方面主导参数更新。
</div>

![Qwen2-VL 的 MRoPE 位置编码示意图：图像/视频使用三维坐标 (t, h, w)，后续文本自然衔接为 (p, p, p)](/assets/images/qwen2-vl-mrope.png)

![Qwen3-VL 全景架构：原生分辨率、显式视频时间戳 token 与 DeepStack 多层视觉特征注入](/assets/images/qwen3-vl.png)

---

## <span class="step-badge">Step 4</span> VQ-VAE 离散量化与 Straight-Through Commitment Loss

后期融合 VLM 无法直接通过自回归 softmax 输出像素。要构建能“同一套词表输入并生成任意图文”的原生多模态模型（如 Meta 的 **Chameleon**），必须借助 **VQ-VAE** 将连续图像转化为离散符号序列。

<div markdown="1" class="intuition-box">
<span class="box-label">核心直觉：为什么直接做 argmin 查表会让反向传播中断？</span>

VQ-VAE 在编码器与解码器之间插入了一步硬离散化操作 $k^* = \arg\min_k \|z_e(x) - \mathbf{e}_k\|_2$。由于 `argmin` 是分段常数阶跃函数，它在几乎所有点上的导数严格等于 $0$（在决策边界处不可微）。如果不做梯度桥接，解码器重构图像产生的误差信号根本无法回传给视觉编码器，整个网络将陷入僵死。
</div>

![VQ-VAE 离散视觉分词流程：连续隐特征经最近邻查表量化为离散码本索引，再经解码器重构像素](/assets/images/vq-vae.png)

<div markdown="1" class="formula-card">
<span class="box-label">数学推导 4：VQ-VAE 直通估计器（STE）与三项联合损失的梯度路由</span>

设编码器输出连续向量 $z_e = E_\phi(x) \in \mathbb{R}^{D}$，可学习码本为 $\mathbf{E} = \{\mathbf{e}_1, \dots, \mathbf{e}_K\} \subset \mathbb{R}^{D}$。最近邻量化得到离散索引与码字向量：

$$
k^* = \arg\min_{k \in \{1,\dots,K\}} \|z_e - \mathbf{e}_k\|_2^2, \qquad z_q = \mathbf{e}_{k^*}
$$

**1. Straight-Through Estimator（直通估计器）**

为了在前向传播中使用真实离散码字 $z_q$、同时在反向传播中把梯度无损传递给 $z_e$，构造如下代数恒等技巧（$\text{sg}[\cdot]$ 表示 `stop_gradient` / PyTorch 中的 `.detach()`）：

$$
z_q^{\text{ST}} = z_e + \text{sg}[z_q - z_e]
$$

验证前向与反向行为：
- **前向值**：$z_q^{\text{ST}} = z_e + (z_q - z_e) = z_q$，解码器看到的严格是离散码字；
- **反向雅可比矩阵**：由于 $\frac{\partial\,\text{sg}[\cdot]}{\partial z_e} = \mathbf{0}$，故 $\frac{\partial z_q^{\text{ST}}}{\partial z_e} = \mathbf{I}$，从而解码器的重构梯度直接穿透量化层传回编码器：

$$
\frac{\partial \mathcal{L}_{\text{recon}}}{\partial z_e} = \frac{\partial \mathcal{L}_{\text{recon}}}{\partial z_q^{\text{ST}}} \cdot \mathbf{I} = \frac{\partial \mathcal{L}_{\text{recon}}}{\partial z_q}
$$

**2. 三项联合损失函数的精确梯度分工**

直通估计器只更新了编码器 $E_\phi$ 和解码器 $D_\theta$，并没有给码本向量 $\mathbf{e}_{k^*}$ 提供梯度。因此 VQ-VAE 引入完整三项损失：

$$
\mathcal{L}_{\text{VQ-VAE}} = \underbrace{\|x - D_\theta(z_q^{\text{ST}})\|_2^2}_{\text{(1) 重构损失：更新 } D_\theta \text{ 与 } E_\phi} + \underbrace{\|\text{sg}[z_e] - \mathbf{e}_{k^*}\|_2^2}_{\text{(2) 码本损失：仅更新 } \mathbf{e}_{k^*}} + \underbrace{\beta \|z_e - \text{sg}[\mathbf{e}_{k^*}]\|_2^2}_{\text{(3) 承诺损失：仅更新 } E_\phi}
$$

逐项检查反向梯度：
1. **码本损失（Codebook Loss）**：对 $\mathbf{e}_{k^*}$ 的负梯度为 $+2(z_e - \mathbf{e}_{k^*})$，将选中的码字向编码器输出拉近（等价于在线 $k$-means 聚类中心更新）；
2. **承诺损失（Commitment Loss，典型 $\beta = 0.25$）**：对 $z_e$ 的负梯度为 $+2\beta(\mathbf{e}_{k^*} - z_e)$，强迫编码器“承诺”停留在已有码字附近。**如果没有这一项**，编码器输出向量 $z_e$ 的范数会无界发散，码本向量永远追赶不上编码器的漂移速度，最终引发训练失稳与严重的**码本坍缩（codebook collapse，绝大部分码字永久闲置）**。

在 Chameleon 中，这一量化机制将每张 $512 \times 512$ 图像压缩为 $32 \times 32 = 1024$ 个来自 $K=8192$ 码本的离散视觉 token，直接与 BPE 文本 token 拼入同一条自回归序列。
</div>

---

## <span class="step-badge">Step 5</span> Chameleon 稳定性机制与多模态架构权衡矩阵

在 Chameleon 将 2.9T 文本、1.5T 图文对与 400B 图文交错数据送入同一个 34B Transformer 主干时，团队遭遇了纯文本 LLM 中极为罕见的**模态竞争型训练发散**。

![Chameleon 早期融合架构：将图文统一为离散 token，实现混合模态预训练与交错生成](/assets/images/chameleon.png)

<div markdown="1" class="formula-card">
<span class="box-label">数学推导 5：为何高熵图像 + 低熵文本会触发 Logit Drift？QK-Norm 与 z-loss 如何止血？</span>

**1. 模态熵不对称引发范数发散**

文本预测分布通常较尖锐（低熵），而图像离散 patch 存在大量视觉上近似等价的纹理码字（高熵）。在共享权重与同一套 softmax 下，优化器为了压低不同模态的交叉熵，倾向于不断推高隐状态范数 $\|h\|_2$，导致注意力分数 $\frac{q^\top k}{\sqrt{d_h}}$ 暴涨（注意力熵坍塌）以及最终输出 logits $z_v$ 整体飘移（logit drift）。

**2. QK-Norm（查询-键归一化）**

在计算缩放点积注意力之前，强制对每个头的 $q, k$ 施加归一化（LayerNorm / RMSNorm）：

$$
\tilde{q} = \text{Norm}(q), \qquad \tilde{k} = \text{Norm}(k), \qquad \text{Attn}(q, k, v) = \text{softmax}\!\left(\frac{\tilde{q}\tilde{k}^\top}{\sqrt{d_h}}\right)v
$$

由于 $\|\tilde{q}\|_2, \|\tilde{k}\|_2 = \mathcal{O}(\sqrt{d_h})$，无论前层残差流的隐状态范数如何增长，注意力点积上界被严格锁定，彻底阻止了注意力尖峰导致的梯度爆炸。

**3. z-loss 正则化抑制 Logit Drift**

注意 softmax 具有平移不变性：将所有词表 logit 同时加上任意大常数 $c$（$z_v \leftarrow z_v + c$），预测概率 $p_v = \frac{e^{z_v}}{\sum_u e^{z_u}}$ 丝毫不变，但配分函数对数 $\log Z = \log \sum_u e^{z_u}$ 会增大 $c$，在 BF16 有限尾数精度下迅速引发数值下溢或溢出。

z-loss 在标准交叉熵上叠加配分函数对数的二次惩罚项：

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda_z \left(\log Z\right)^2, \qquad Z = \sum_{v=1}^{V} e^{z_v}
$$

对任意词表项 logit $z_j$ 求梯度：

$$
\frac{\partial \mathcal{L}_z}{\partial z_j} = 2\lambda_z (\log Z) \cdot \frac{e^{z_j}}{\sum_v e^{z_v}} = 2\lambda_z (\log Z)\, p_j
$$

当 $\log Z > 0$（logits 整体正向漂移）时，z-loss 沿当前概率分布 $p_j$ 将 logits 温和拉回零点附近，迫使 $Z \approx 1$（即 $\log Z \approx 0$），在几乎不干扰正确类别相对排序的前提下彻底消除 logit 漂移。
</div>

### 三大多模态架构路线全景权衡矩阵

结合 Lecture 17 对 LLaVA / Qwen-VL、Chameleon 以及前沿 Omni 模型的剖析，下表系统对比了三种主流架构的工程权衡：

| 对比维度 | 连续编码器后期融合（LLaVA / Qwen2·3-VL） | 离散词元早期融合（Chameleon） | 混合全模态范式（连续编码器 + LM + 扩散解码器） |
| :--- | :--- | :--- | :--- |
| **视觉输入表征** | 连续 ViT / SigLIP patch 向量 | VQ-VAE 离散码本索引（如 $K=8192$） | 理解走连续编码器，生成走潜空间扩散条件 |
| **细粒度理解 / OCR** | **极强**（配合 AnyRes 或原生动态分辨率） | **较弱**（离散量化压缩损失高频小字信息） | **极强**（保留连续视觉编码器无损细节） |
| **原生图像生成** | **不支持**（输出头仅为文本词表） | **原生支持**（统一自回归图文交错生成） | **支持且画质极高**（扩散/流匹配擅长高频纹理） |
| **视觉 Token 开销** | 动态可变（8 到 11K+ tokens，可压缩） | 较高且通常固定（$512^2$ 图像占 1024 tokens） | 理解端动态可变，生成端独立潜空间去噪 |
| **训练稳定性** | **高**（多阶段课程对齐，预训练 LM 干扰小） | **低**（强模态竞争，需 QK-Norm + z-loss） | **中高**（需对齐 LLM 语义条件与扩散头） |
| **系统与架构统一性** | 中等（依赖外置视觉编码器与适配器） | **最高**（单一词表、单一自回归损失） | 较低（双路径视觉编解码系统复杂度高） |

![Chameleon 混合模态交错生成示例：同一自回归流无缝输出步骤文字与配套图像](/assets/images/chameleon-example.png)

<div markdown="1" class="takeaway">
<strong>Lecture 17 核心工程要点</strong>
<ul>
  <li><strong>表征效率优先于像素重构</strong>：CLIP 消融表明对比排序比直接自回归预测 caption 样本效率高 <strong>12 倍</strong>；SigLIP 通过二分类 Sigmoid 损失解耦 batch size 与全局同步，以 32 TPUv4 × 5 天超越 256 TPUv3 × 10 天的 CLIP。</li>
  <li><strong>高分辨率与 Token 预算决定理解上限</strong>：固定 $336\times 336$ 裁剪会摧毁 OCR 与文档能力；AnyRes 切片与 Qwen2/3-VL 原生动态分辨率配合 $2\times 2$ 空间压缩，把视觉 token 控制在可控算力账本内。</li>
  <li><strong>架构细节服务于模态物理属性</strong>：Interleaved MRoPE 解决三轴频谱失衡，显式时间戳强化视频定位，DeepStack 补齐底层细节注入，平方根损失归一化防止超长视频梯度淹没文本。</li>
  <li><strong>理解与生成的本质张力</strong>：全离散早期融合（Chameleon）架构优雅但受限于量化信息损失与模态熵不对称；工业界当前最务实的全模态路径仍是“连续视觉编码器 + Transformer 骨干 + 扩散生成头”。</li>
</ul>
</div>

---

## 定量自测与推导练习

{% details 思考题 1：AnyRes 与原生动态分辨率的视觉 Token 数及 KV Cache 显存核算 %}
**题目**：假设有一个 $1120 \times 1120$ 像素的高分辨率文档页面需要送入 72B 规模的 VLM（参数配置：$n_L = 80$ 层，$n_{kv} = 8$ 个 GQA 键值头，$d_h = 128$，BF16 精度存储 KV Cache）。忽略文本提示词，请分别计算以下两种方案生成的视觉 token 数量，以及 Prefill 结束后该单张图像所占用的 KV Cache 显存（单位 MB）：
1. **LLaVA-OneVision（AnyRes + SigLIP@384px, $P=14$）**：将其划分为 $3 \times 3$ 切片（共 $1152 \times 1152$ 网格）外加 $1$ 张全局缩略图；
2. **Qwen2-VL（原生动态分辨率 + ViT/14 + $2\times 2$ 空间合并）**：直接按原生尺寸 $1120 \times 1120$ 编码并加上首尾 2 个视觉界定 token。

**解答**：
1. **单 token 的 KV Cache 显存**（Key + Value 各占 2 字节）：
$$
\text{Mem}_{\text{per-token}} = 2 \times n_L \times n_{kv} \times d_h \times 2\text{ bytes} = 2 \times 80 \times 8 \times 128 \times 2 = 327,680\text{ bytes} = 320\text{ KiB}
$$

2. **LLaVA-OneVision 方案**：
- 单块 $384 \times 384$ 产生 $\lfloor 384/14 \rfloor^2 = 27^2 = 729$ tokens；
- 总视觉 token 数：$L_1 = (1 + 3 \times 3) \times 729 = 7290$ tokens；
- KV Cache 显存：$7290 \times 320\text{ KiB} \approx 2.33 \times 10^6\text{ KiB} \approx \mathbf{2,278\text{ MB}}$（约 **2.22 GiB**）。

3. **Qwen2-VL 原生动态分辨率方案**：
- 原始 patch 网格：$(1120/14) \times (1120/14) = 80 \times 80 = 6400$ patches；
- 经 $2 \times 2$ 空间合并并加 2 个界定符：$L_2 = (80/2) \times (80/2) + 2 = 1600 + 2 = \mathbf{1602}$ tokens；
- KV Cache 显存：$1602 \times 320\text{ KiB} \approx 512,640\text{ KiB} \approx \mathbf{500.6\text{ MB}}$（约 **0.49 GiB**）。

**工程结论**：同等原生像素清晰度下，Qwen2-VL 的 $2\times 2$ 合并 + 零全局重复编码将 KV Cache 显存压低了 **$4.55\times$**，而 Prefill 阶段二次项注意力 FLOPs 更是降低了 $(7290/1602)^2 \approx \mathbf{20.7\times}$。
{% enddetails %}

{% details 思考题 2：CLIP 温度参数 $\tau$ 的困难负样本梯度权重与 SigLIP 初始偏置推导 %}
**题目**：
1. 考虑 CLIP 中某张图像 $\hat{\mathbf{v}}_1$ 与批内 3 条文本的余弦相似度分别为：正样本 $c_{11} = 0.30$，困难负样本 $c_{12} = 0.25$，简单负样本 $c_{13} = 0.00$。分别计算 $\tau = 0.10$（$e^t = 10$）与 $\tau = 0.01$（$e^t = 100$）时，困难负样本与简单负样本所获得的相对梯度权重比 $p_{12} / p_{13}$。
2. 在 SigLIP 训练中，设全局 batch size $N = 32768$，训练初始阶段单位向量近似正交（$\hat{\mathbf{v}}_i^\top \hat{\mathbf{t}}_j \approx 0$）。求使所有负样本初始总梯度幅值恰好等于所有正样本初始总梯度幅值的理论偏置初值 $b^*$。

**解答**：
1. **CLIP 困难负样本相对权重比**：
因为 $p_{1j} \propto \exp(c_{1j}/\tau)$，两负样本的梯度权重比为：
$$
\frac{p_{12}}{p_{13}} = \exp\!\left(\frac{c_{12} - c_{13}}{\tau}\right) = \exp\!\left(\frac{0.25}{\tau}\right)
$$
- 当 $\tau = 0.10$ 时：$\frac{p_{12}}{p_{13}} = e^{2.5} \approx \mathbf{12.18}$；
- 当 $\tau = 0.01$ 时：$\frac{p_{12}}{p_{13}} = e^{25} \approx \mathbf{7.20 \times 10^{10}}$。

可见当 $\tau$ 从 $0.10$ 降至 $0.01$ 时，简单负样本的梯度权重几乎完全归零，模型把几乎 100% 的负样本排斥梯度集中在了困难负样本上；同时前置因子 $1/\tau$ 放大了 $10\times$，这解释了为什么温度必须设置裁剪下限。

2. **SigLIP 初始偏置 $b^*$ 推导**：
初始时刻 $S_{ij} \approx 0$：
- 每个正样本（共 $N$ 个，$y_{ii}=+1$）的梯度幅值为 $\frac{1}{N}\sigma(-b)$，总正梯度幅值为 $N \cdot \frac{1}{N}\sigma(-b) = \sigma(-b)$；
- 每个负样本（共 $N(N-1)$ 个，$y_{ij}=-1$）的梯度幅值为 $\frac{1}{N}\sigma(b)$，总负梯度幅值为 $(N-1)\sigma(b)$。

令两者相等：
$$
\sigma(-b^*) = (N - 1)\sigma(b^*) \implies \frac{1}{1 + e^{b^*}} = (N - 1)\frac{1}{1 + e^{-b^*}} = (N - 1)\frac{e^{b^*}}{1 + e^{b^*}}
$$
化简即得 $e^{b^*} = \frac{1}{N-1}$，即：
$$
b^* = -\ln(N - 1)
$$
代入 $N = 32768$，得 $b^* = -\ln(32767) \approx \mathbf{-10.397}$。这与 SigLIP 论文中将可学习偏置初始化为 **$b = -10$** 的实验设定高度吻合！
{% enddetails %}

{% details 思考题 3：Chameleon 视觉 VQ-VAE 的比特压缩比与无 stop-gradient 的失效分析 %}
**题目**：
1. Chameleon 的 VQ-VAE 将一张 $512 \times 512$ 的 8-bit RGB 原始图像编码为 $1024$ 个来自大小为 $K = 8192$ 码本的离散索引。计算原始像素比特数、离散 token 比特数以及两者的**信息压缩比**，并据此解释为何 Chameleon 在密集 OCR 任务上逊色于原生高分辨率连续编码器。
2. 在 VQ-VAE 的码本损失与承诺损失中，若开发者不慎漏写了 `.detach()`（即直接写成 $(1 + \beta)\|z_e - \mathbf{e}_{k^*}\|_2^2$），会对编码器与码本的联合优化产生什么后果？

**解答**：
1. **比特压缩比计算**：
- 原始 $512 \times 512$ 8-bit RGB 图像：
$$
B_{\text{raw}} = 512 \times 512 \times 3\text{ channels} \times 8\text{ bits} = 6,291,456\text{ bits} = 768\text{ KiB}
$$
- 每个码本索引（$K = 8192 = 2^{13}$）仅需 $\log_2(8192) = 13\text{ bits}$，总比特数：
$$
B_{\text{vq}} = 1024 \times 13\text{ bits} = 13,312\text{ bits} \approx 1.625\text{ KiB}
$$
- **总比特压缩比**：
$$
\text{Compression Ratio} = \frac{6,291,456}{13,312} = \mathbf{472.6\times}
$$
平均每个 $16 \times 16$ 像素块（原始 $16 \times 16 \times 24 = 6144$ bits）被强行压成仅 **13 bits** 的单一离散符号。这种极端有损瓶颈足以表征宏观物体轮廓与色彩，但根本无法无损编码多个紧邻小字体的笔画组合，因此必然在密集 OCR 与高密度图表任务上落后于每 patch 保留数千维浮点特征的连续视觉编码器（如 SigLIP）。

2. **漏写 `.detach()` 的后果**：
- 原本引入 $\beta = 0.25 < 1$ 的核心目的是**不对称更新速率**：码本 $\mathbf{e}_{k^*}$ 应快速向编码器特征靠拢（权重 $1$），而编码器 $z_e$ 主要受重构损失驱动，只受到较温和的牵引（权重 $\beta = 0.25$）。
- 如果去掉 `.detach()`，码本与编码器获得完全对称的放大权重 $(1+\beta)$，编码器会走“捷径”将所有图像特征 $z_e$ 快速向同一个或极少数几个静态码字坍缩（使 $\|z_e - \mathbf{e}_{k^*}\|^2 \to 0$ 变得极其容易），导致表征多样性丧失与严重的码本坍缩。
{% enddetails %}

{% details 思考题 4：Chameleon z-loss 的平稳点与平移不变性验证 %}
**题目**：设模型在某个时间步输出的词表 logits 向量为 $\mathbf{z} \in \mathbb{R}^{V}$，定义 z-loss 为 $\mathcal{L}_z(\mathbf{z}) = \lambda_z (\log Z)^2$，其中 $Z = \sum_{v=1}^{V} e^{z_v}$。
1. 若某一步训练中由于高熵图像与低熵文本的竞争，所有 logits 整体正向漂移了 $+20$（即 $\mathbf{z}' = \mathbf{z} + 20 \cdot \mathbf{1}$），证明标准交叉熵损失 $\mathcal{L}_{\text{CE}}(\mathbf{z}') = \mathcal{L}_{\text{CE}}(\mathbf{z})$ 保持完全不变，但 $\mathcal{L}_z(\mathbf{z}')$ 急剧增大。
2. 计算 z-loss 对 logits 向量总和的方向导数 $\sum_{j=1}^{V} \frac{\partial \mathcal{L}_z}{\partial z_j}$，说明 z-loss 如何精确拉回漂移基准。

**解答**：
1. **交叉熵平移不变性 vs z-loss 敏感性**：
对 $\mathbf{z}' = \mathbf{z} + c\mathbf{1}$（$c = 20$），新的配分函数为：
$$
Z' = \sum_{v=1}^{V} e^{z_v + c} = e^c \sum_{v=1}^{V} e^{z_v} = e^c Z \implies \log Z' = \log Z + c
$$
对于目标类别 $y$，交叉熵损失为：
$$
\mathcal{L}_{\text{CE}}(\mathbf{z}') = -z'_y + \log Z' = -(z_y + c) + (\log Z + c) = -z_y + \log Z = \mathcal{L}_{\text{CE}}(\mathbf{z})
$$
因此交叉熵本身对整体漂移完全“失明”。而 z-loss 变为 $\lambda_z(\log Z + 20)^2$，当 $\log Z \approx 0$ 时惩罚项激增 $400\lambda_z$。

2. **梯度总和与拉回机制**：
由 $\frac{\partial \mathcal{L}_z}{\partial z_j} = 2\lambda_z (\log Z) p_j$，沿全词表求和（利用 $\sum_{j=1}^{V} p_j = 1$）：
$$
\sum_{j=1}^{V} \frac{\partial \mathcal{L}_z}{\partial z_j} = 2\lambda_z (\log Z) \sum_{j=1}^{V} p_j = 2\lambda_z \log Z
$$
- 当 $\log Z > 0$ 时，梯度之和为正，梯度下降步骤（$-\eta \nabla \mathcal{L}_z$）按概率加权向下拉低 logits，迫使 $\log Z \to 0$（即 $Z \to 1$）；
- 当 $\log Z < 0$ 时，梯度之和为负，梯度下降步骤向上推高 logits，同样回归唯一平稳点 $\log Z = 0$。

这就把原本自由漂移的冗余自由度牢牢锚定在数值最安全的零点附近，保障了混合模态大规模 BF16 训练的长程数值稳定。
{% enddetails %}
