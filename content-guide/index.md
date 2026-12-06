**Stanford CS336 (Spring 2026)** 的核心目标不是教你调用 API 或背诵论文结论，而是带你从字节流与裸张量出发，亲手打穿大语言模型从分词、架构、CUDA/Triton 算子、多维分布式并行、缩放定律、网页语料清洗到 RLVR 推理强化的全栈工程体系。本交互精学导航页提供全课程 22 个独立模块的交互定位、端到端系统栈图解、五大单元技术路线、B200/H100/A100 硬件 Roofline 速查卡与核心定量自测。

<div data-widget="cs336-roadmap"></div>

<div class="callout" markdown="1">
**课程第一性原理：$\text{accuracy} = \text{efficiency} \times \text{resources}$**

为什么“从零手写一切”在 2026 年大模型工业化时代反而更有价值？因为 LLM 的软件栈充满**有漏洞的抽象（Leaky Abstractions）**：小模型与前沿大模型在 Attention/MLP 算力占比、数值稳定性、显存墙瓶颈上截然不同，但**底层机制（Mechanics）**与**榨干硬件的工程心智（Mindset）**可以 100% 跨尺度迁移。在固定算力与数据预算下，系统工程的本质就是**最小化数据搬运、最大化有效 FLOPs 利用率（MFU）与 Token 质量密度**。
</div>

---

## 一、端到端 LLM 系统工程全栈图解

CS336 将看似庞杂的大语言模型技术拆解为一条紧密耦合的**数据流—算力流—显存流**闭环。下方的全栈架构图展示了原始互联网字节如何一步步转化为高并发推理的自主推理智能体（对应课程全部 17 讲与 5 大作业）：

```text
+---------------------------------------------------------------------------------------------------+
|                            Stanford CS336 (Spring 2026) 端到端系统工程全栈                          |
+---------------------------------------------------------------------------------------------------+
  [1] 原始字节与分词 (L01, A1)
      Raw UTF-8 Bytes ──► 正则预切分 + Byte-level BPE 合并 ──► Token IDs (压缩比 ~4 Bytes/Token)
            │
            ▼
  [2] 现代序列架构与算力账本 (L02–L04, A1)
      Token IDs ──► RoPE + GQA / MLA / DSA + RMSNorm + SwiGLU / 稀疏 MoE (Aux-free) + MTP
      核心核算: 单步训练 FLOPs ≈ 6·N·D  |  AdamW 静态显存 = 16 Bytes/参数 (BF16权重+梯度+FP32状态)
            │
            ▼
  [3] GPU/TPU 微架构与 Triton 融合核 (L05–L06, A2)
      HBM3e (慢, 8 TB/s) ──[TMA/Tiling]──► SRAM / Shared Mem (快) ──► Tensor Core / TMEM
      原则: 算子融合 (RMSNorm/GeLU) + 在线 Softmax 分块 (FlashAttention-2) 消除 HBM 往返读写
            │
            ▼
  [4] 多机多卡 4D 分布式并行 (L07–L08, A2)
      单机 NVLink/NVSwitch (1.8 TB/s) ──► GB200 NVL72 (72卡域) ──► 跨机 InfiniBand/RoCE RDMA
      切分正交轴: DP (DDP/ZeRO-1/2/3) × TP (Megatron-LM) × PP (1F1B 气泡控制) × CP/EP
            │
            ▼
  [5] 缩放定律与超参零样本迁移 (L09, L11, A3)
      小尺度采样 (IsoFLOP 曲线) ──► 拟合幂律 L(N,D) = E + A/N^α + B/D^β ──► μP 超参跨尺度迁移
      Compute-Optimal (D ≈ 20N) vs. Inference-Aware Over-training (D ≫ 20N)
            │
            ▼
  [6] 评测基准、污染检验与数据工程 (L12–L14, A4)
      Common Crawl WARC ──► HTML 正文抽取 ──► 启发式/FastText/DCLM 过滤 ──► MinHash LSH 去重
      配比与合成: RegMix / OLMo-Mix 配比 + 合成数据重写 ──► HLE / Terminal-Bench / ARC-AGI-3 评测
            │
            ▼
  [7] 后训练对齐、RLVR 推理与多模态扩展 (L15–L17, A5)
      Mid-training (长上下文退火) ──► SFT ──► DPO/PPO 偏好对齐 ──► RLVR / GRPO (无 Critic 异步 Rollout)
      多模态扩展: ViT/SigLIP + AnyRes / M-RoPE + Chameleon 离散图像词表 ──► 原生 Omni 智能体
            │
            ▼
  [8] 高吞吐低延迟推理引擎 (L10)
      Prefill (Compute-bound, 高算术强度) ──► KV Cache (MLA/GQA/CLA/FP8 压缩)
      Decode  (Memory-bound, 逐 Token 生成) ──► 量化 (AWQ/FP8) + 投机采样 + Continuous Batching
+---------------------------------------------------------------------------------------------------+
```

![随模型规模变化，Attention 与 MLP 在总 FLOPs 中所占比例的演进趋势](/assets/images/roller-flops.png)

---

## 二、五大模块（5-Unit）技术知识地图

为便于系统化攻克，本课程的 17 讲核心理论、2 场嘉宾讲座与 5 大硬核作业可清晰划分为 **5 个技术阶段（Units）**。每一行均直接链接至对应模块的**交互精学版**正文：

### Unit 1：基础构件、资源核算与现代架构（L01–L04 + Asst 1）

解决的核心问题：**模型的数学定义是什么？如何从字节流开始构建一个稳定、可高效扩展的现代 Transformer/MoE 骨架？**

| 模块 | 核心内容与关键技术点 | 对应代码/规范 |
| :--- | :--- | :--- |
| **[L01 课程动机与 BPE 分词](lec01-overview-tokenization/)** | 苦涩教训、`accuracy = efficiency × resources`、2016–2026 前沿模型谱系、UTF-8 字节编码与高效 Byte-level BPE 实现 | `lecture_01.py` |
| **[L02 PyTorch 与资源核算](lec02-pytorch-accounting/)** | `einops` 语义化张量操作、BF16/FP8 数值表示、A100/H100/B200 算力核算、$6ND$ 公式与 MFU、激活/静态显存账本 | `lecture_02.py` |
| **[L03 Transformer 现代架构](lec03-architectures/)** | Pre-Norm vs Post-Norm、RMSNorm、SwiGLU、RoPE 旋转位置编码、QK-Norm、Muon/SOAP 优化器与 WSD 学习率调度 | `lecture_03.pdf` |
| **[L04 注意力变体与 MoE](lec04-attention-moe/)** | GQA/MQA、DeepSeek MLA 与 DSA 稀疏注意力、滑动窗口、Mamba-2 / Gated DeltaNet、无辅助损失 MoE 路由与 MTP | `lecture_04.pdf` |
| **[Asst 1 · BPE 与 Transformer](asst1-basics/)** | 从零编写 BPE 分词器、RoPE/SwiGLU Transformer、交叉熵与 AdamW，完成 TinyStories 与 OpenWebText 45 分钟 B200 榜单冲刺 | 47 页规范 + `cs336_basics` |

![Transformer 经典与现代演化架构总览](/assets/images/transformer-architecture.png)

### Unit 2：GPU/TPU 微架构、Kernel 编程与 4D 并行（L05–L08 + Asst 2）

解决的核心问题：**为什么理论 FLOPs 很高的代码在 GPU 上跑得极慢？如何通过分块、融合与多卡通信切分突破显存墙与单卡容量瓶颈？**

| 模块 | 核心内容与关键技术点 | 对应代码/规范 |
| :--- | :--- | :--- |
| **[L05 GPU 与 TPU 微架构](lec05-gpus-tpus/)** | SM/Warp/SP 执行模型、Registers/SRAM/L2/HBM 存储层次、Tensor Core 与 TPU MXU/ICI、Roofline 模型与 FlashAttention 动机 | `lecture_05.pdf` |
| **[L06 Profiling 与 Triton 核](lec06-kernels-triton/)** | 科学 Benchmark 纪律（预热与 `cuda.synchronize`）、Nsight Systems 剖析、算子融合、CUDA C++ 扩展与手写 Triton GeLU/Softmax | `lecture_06.py` |
| **[L07 集合通信与 DDP/ZeRO](lec07-parallelism-collectives/)** | NVLink/NVSwitch、GB200 NVL72 机柜拓扑、InfiniBand/RoCE RDMA、AllReduce/ReduceScatter 原语与 DDP/ZeRO-1/2/3 | `lecture_07.py` |
| **[L08 张量/流水线 3D 并行](lec08-parallelism-3d/)** | Megatron-LM 列/行切分张量并行（TP）、GPipe 与 1F1B 流水线气泡公式、上下文并行（CP/SP）、专家并行（EP）与 4D 配比 | `lecture_08.pdf` |
| **[Asst 2 · FlashAttention-2 与并行](asst2-systems/)** | NVTX/Nsight 性能剖析、手写 Triton FlashAttention-2 前反向分块核函数、实现桶化异步 DDP 与 ZeRO-1 优化器分片 | 48 页规范 + `cs336_systems` |

![现代数据中心 8 卡 GPU 节点内部互联（NVLink / NVSwitch）与跨节点拓扑总览](/assets/images/gpu-node-overview.png)

### Unit 3：缩放定律、推理系统与跨尺度迁移（L09–L11 + Asst 3）

解决的核心问题：**如何在小尺度上用 1% 的预算精确预测 100× 算力下的最优模型大小与超参数？训练好的模型又如何低延迟部署？**

| 模块 | 核心内容与关键技术点 | 对应代码/规范 |
| :--- | :--- | :--- |
| **[L09 Scaling Laws 与 IsoFLOP](lec09-scaling-laws-isoflop/)** | Kaplan vs Chinchilla 核心差异、幂律残差项 $E$、三种计算最优拟合方法、IsoFLOP 抛物线与 $D \approx 20N$ 法则 | `lecture_09.pdf` |
| **[L10 LLM 推理系统](lec10-inference/)** | Prefill（Compute-bound）与 Decode（Memory-bound）算术强度背离、KV Cache 体积与 MLA/CLA 压缩、量化、投机采样与连续批处理 | `lecture_10.py` |
| **[L11 $\mu$P 迁移与缩放工程](lec11-scaling-laws-mup/)** | 推理成本驱动的过训练（Over-training）权衡、$\mu$P 最大更新参数化实现学习率与初始化跨宽度零样本迁移、Marin 32B 实战 | `lecture_11.pdf` |
| **[Asst 3 · Chinchilla 拟合实战](asst3-scaling/)** | 基于官方训练 API 进行受控 FLOPs 预算采样、拟合并外推 IsoFLOP 最优参数规模 $N^*$、预测目标算力下的损失下界 | 8 页规范 + `cs336_scaling` |

### Unit 4：能力评测体系与大规模预训练数据工程（L12–L14 + Asst 4）

解决的核心问题：**“垃圾进，垃圾出”。如何科学度量模型在真实智能体场景中的能力，并从 PB 级混乱网页构建高信噪比语料？**

| 模块 | 核心内容与关键技术点 | 对应代码/规范 |
| :--- | :--- | :--- |
| **[L12 大模型评估体系](lec12-evaluation/)** | 内部困惑度 vs 外部生态效度、GPQA/HLE/SWE-rebench/Terminal-Bench 2.0/CyBench/ARC-AGI-3、安全评测与可交换性污染检验 | `lecture_12.py` |
| **[L13 预训练数据来源](lec13-data-sources/)** | Common Crawl WARC/WET 格式、C4/The Pile/RefinedWeb/FineWeb/DCLM/Dolmino/CommonPile 谱系、代码/数学数据与版权许可演进 | `lecture_13.py` |
| **[L14 数据清洗、去重与合成](lec14-data-processing/)** | KenLM 困惑度与 FastText/DCLM 质量分类、精确行级去重（Bloom Filter）与模糊文档去重（MinHash LSH）、RegMix 与合成重写 | `lecture_14.py` |
| **[Asst 4 · 数据清洗与去重流水线](asst4-data/)** | 从 Common Crawl WARC 抽取 HTML 正文、PII 脱敏、FastText 质量/NSFW/毒性过滤、精确去重与 MinHash LSH 实现 | 16 页规范 + `cs336_data` |

### Unit 5：后训练对齐、RLVR 推理强化与多模态（L15–L17 + L18–L19 + Asst 5）

解决的核心问题：**如何把只会续写网页的基座模型，锤炼为能遵循指令、自主长程推理、安全可靠且原生理解视觉多模态的智能体？**

| 模块 | 核心内容与关键技术点 | 对应代码/规范 |
| :--- | :--- | :--- |
| **[L15 Mid-training、SFT 与 RLHF](lec15-post-training-sft-rlhf/)** | 长上下文退火与 Mid-training、SFT 数据配方、Bradley-Terry 奖励模型、KL 正则 PPO 与离线偏好优化 DPO | `lecture_15.pdf` |
| **[L16 RLVR 与 GRPO 强化学习](lec16-rlvr-grpo/)** | 可验证奖励强化学习（数学/代码/环境）、DeepSeek-R1/GRPO 无 Critic 组相对优势估计、Dr. GRPO 修正与异步 Rollout 引擎 | `lecture_16.pdf` |
| **[L17 多模态基础模型](lec17-multimodality/)** | CLIP/SigLIP 对比预训练、ViT Patch 化、LLaVA-OneVision AnyRes 动态切分、Qwen2/3-VL M-RoPE 与 Chameleon 原生 Omni 架构 | `lecture_17.py` |
| **[Asst 5 · 数学 GRPO 与安全 DPO](asst5-alignment/)** | 基于 MATH/GSM8K 评测器实现 SFT、Expert Iteration 与 GRPO 完整训练-推理循环；可选 Part 2 实现安全对齐 DPO | 39+18 页规范 + `cs336_alignment` |
| **L18 & L19 特邀嘉宾讲座** | 6 月 1 日 **Daniel Selsam** · 6 月 3 日 **Dan Fu**（课程现场前沿专题报告，无独立讲义文件） | 课程现场讲座 |

---

## 三、B200 / H100 / A100 硬件规格与 Roofline 拐点速查卡

在学习 L02、L05、L06、L10 时，能否立刻区分一个算子是**算力受限（Compute-bound）**还是**访存受限（Memory-bound）**，是衡量 LLM 系统直觉的第一标准。

对于任意算子，设其**算术强度（Arithmetic Intensity, AI）**定义为总浮点运算数与总 HBM 读写字节数之比：

$$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes}_{\text{HBM}}} \quad (\text{FLOPs/Byte})$$

硬件的**Roofline 拐点（Ridge Point）**为峰值算力与 HBM 显存带宽的比值。只有当 $\text{AI} > \text{Ridge Point}$ 时，算子才能跑满 Tensor Core；反之则完全卡死在 HBM 带宽上：

| 硬件型号 | 稠密 BF16 峰值 ($P_{\text{peak}}$) | HBM 带宽 ($B_{\text{HBM}}$) | **Roofline 拐点 ($P_{\text{peak}} / B_{\text{HBM}}$)** | HBM 容量与互联 |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA A100 (SXM4)** | 312 TFLOP/s | ~2.0 TB/s | **$\approx 156\text{ FLOPs/Byte}$** | 80 GB · 108 SMs |
| **NVIDIA H100 (SXM5)** | 989.5 TFLOP/s | 3.35 TB/s | **$\approx 295\text{ FLOPs/Byte}$** | 80 GB HBM3 · 支持 FP8 (1979 TFLOP/s 稠密) |
| **NVIDIA B200 (Blackwell)** | **2,250 TFLOP/s** | **8.0 TB/s** | **$\approx 281\text{ FLOPs/Byte}$** | **192 GB HBM3e** · NVLink 5.0 达 **1.8 TB/s** |

> **关键硬件洞见**：从 A100 到 H100/B200，BF16 算力提升了 **$7.2\times$**，而 HBM 带宽仅提升了 **$4.0\times$**，导致 Roofline 拐点从 $156$ 飙升至近 **$281\text{–}295\text{ FLOPs/Byte}$**！这意味着：
> 1. 逐元素算子（ReLU/RMSNorm/Softmax，$\text{AI} \sim 0.5\text{–}2$）和低批量 Decode 阶段（矩阵-向量乘 GEMV，$\text{AI} \approx \text{Batch Size}$）如果不做**算子融合**或**批处理增大**，在 B200 上有超过 99% 的时间 Tensor Core 都在空转；
> 2. H100 的 FP8 峰值算力翻倍而 HBM 带宽不变，使拐点进一步推高至近 $590\text{ FLOPs/Byte}$——只有足够大的矩阵乘（GEMM）才能吃满算力。

<div class="callout" markdown="1">
**自学者工程纪律与 `AGENTS.md` 苏格拉底法则**

1. **先本地 CPU 验证正确性，再上云端 GPU**：所有 5 套作业均配备完备的 `pytest` 单元测试与本地玩具数据集。切忌一上来就在 B200/H100 上边改 Bug 边烧钱——先在笔记本 CPU 上跑通全部形状断言与数值梯度检查，再提交到 **Modal**（每月 \$30 免费额度，单卡 B200 约 \$6.25/小时）跑全量训练与 Nsight 剖析。
2. **善用 `AGENTS.md` 把 AI 变成私人助教**：作业仓库内置了严格的 `AGENTS.md` 提示词规范。让 AI 帮你解释报错栈、推演张量维度或设计对照实验，但**绝不让 AI 代写核心函数或开启自动补全**——在 CS336 中，每一次自己查出的张量广播 Bug 或 Triton 越界掩码错误，才是真正内化的工程直觉。
</div>

---

## 四、核心定量推导与学习自测

{% details 深度推导 1：为什么 Transformer 训练总计算量近似为 $C \approx 6ND$，静态显存为 $16N$ 字节？ %}

1. **前向传播与反向传播的 $6ND$ 估算**：
   - 对于参数量为 $N$ 的标准稠密 Transformer，绝大部分参数位于线性投影层（$Q, K, V, O$ 投影与 MLP 的 $W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$）。
   - 单个 Token 经过一个维度为 $(d_{\text{in}}, d_{\text{out}})$ 的线性层（含 $d_{\text{in}} \times d_{\text{out}}$ 个参数）时，矩阵-向量乘需要 $d_{\text{in}} \cdot d_{\text{out}}$ 次乘加运算（MAC），每次 MAC 计为 $2$ 个浮点操作（1 乘 + 1 加），因此**前向传播计算量 $\approx 2N$ FLOPs/Token**。
   - **反向传播**需要计算两部分梯度：
     1. 对输入激活的梯度 $\nabla_x L = (\nabla_y L) W^\top$：与前向同尺寸矩阵乘，消耗 **$2N$ FLOPs/Token**；
     2. 对权重参数的梯度 $\nabla_W L = x^\top (\nabla_y L)$：外积求和矩阵乘，同样消耗 **$2N$ FLOPs/Token**。
   - 若开启激活重计算（Activation Checkpointing），前向需再重算一次，总计变为 $8ND$；标准无重计算下，**每 Token 总计 $2N + 4N = 6N$ FLOPs**，训练 $D$ 个 Token 即：
     $$C \approx 6 N D$$
   - *(注：以上忽略了占比较小的 Attention 分数矩阵乘 $O(L^2 d)$，当序列长度 $L$ 极大时需额外计入 $4 n_{\text{layer}} L^2 d_{\text{model}}$ 项，详见 [L02](lec02-pytorch-accounting/)。)*

2. **混合精度 AdamW 训练的 $16N$ 字节静态显存账本**：
   - **模型权重（BF16）**：$2N$ 字节；
   - **反向梯度（BF16）**：$2N$ 字节；
   - **FP32 主权重副本（Master Weights）**：$4N$ 字节（避免 BF16 下微小梯度更新被舍入归零）；
   - **AdamW 一阶矩 $m$ 与二阶矩 $v$（FP32）**：$4N + 4N = 8N$ 字节。
   - 四项相加，静态显存总计 **$2N + 2N + 4N + 8N = 16N$ 字节/参数**。例如 $N = 70\text{B}$ 时，仅静态状态就高达 $70 \times 16 = 1120\text{ GB}$，远超单张 80 GB H100 或 192 GB B200，这正是 L07–L08 引入 ZeRO/FSDP 与 3D 并行的直接动因。

{% enddetails %}

{% details 实战演算 2：在 512 张 NVIDIA B200（MFU = 45%）上按 Chinchilla 最优训练 70B 模型需要几天？ %}

1. **确定训练 Token 数 $D$**：按 Chinchilla 计算最优法则 $D \approx 20N$，对 $N = 70 \times 10^9$，有：
   $$D = 20 \times 70 \times 10^9 = 1.4 \times 10^{12}\text{ Tokens (1.4T)}$$
2. **计算总浮点运算量 $C$**：
   $$C = 6 N D = 6 \times (70 \times 10^9) \times (1.4 \times 10^{12}) = 5.88 \times 10^{23}\text{ FLOPs}$$
3. **计算 512 卡 B200 集群的有效吞吐**：
   - 单卡 B200 BF16 稠密峰值 $= 2.25 \times 10^{15}\text{ FLOP/s}$；
   - 512 卡在 $45\%$ MFU 下的有效吞吐：
     $$F_{\text{eff}} = 512 \times 2.25 \times 10^{15} \times 0.45 = 5.184 \times 10^{17}\text{ FLOP/s}$$
4. **估算训练时长**：
   $$T = \frac{5.88 \times 10^{23}}{5.184 \times 10^{17}} \approx 1.134 \times 10^6\text{ 秒} \approx \mathbf{13.1\text{ 天}}$$
   *(对比之下，若使用 1024 张 H100 跑 15T Token 的 LLaMA-3 式过训练模型，$C = 6 \times 70\text{B} \times 15\text{T} = 6.3 \times 10^{24}$ FLOPs，有效吞吐 $1024 \times 989.5\text{T} \times 0.45 \approx 4.56 \times 10^{17}$ FLOP/s，耗时将高达 **160 天**！)*

{% enddetails %}

{% details 路线规划 3：10 周制通关 CS336 的建议节奏与作业衔接 %}

- **第 1–2 周（Unit 1 + Asst 1）**：精读 [L01](lec01-overview-tokenization/)–[L04](lec04-attention-moe/)，重点攻克 Byte-level BPE 的增量词频更新优化与 RoPE/SwiGLU 张量维度推导，完成 **[Assignment 1](asst1-basics/)** 并调试出一个可收敛的小型 Transformer。
- **第 3–4 周（Unit 2 + Asst 2）**：进入 [L05](lec05-gpus-tpus/)–[L08](lec08-parallelism-3d/)，彻底吃透 Roofline 拐点、Triton `tl.program_id` 与在线 Softmax 分块思想，利用 Nsight Systems 剖析自己的 A1 模型并完成 **[Assignment 2](asst2-systems/)** 的 Triton FlashAttention-2 与 ZeRO-1。
- **第 5–6 周（Unit 3 + Asst 3）**：学习 [L09](lec09-scaling-laws-isoflop/)–[L11](lec11-scaling-laws-mup/)，打通“训练缩放（IsoFLOP + $\mu$P）”与“推理缩放（KV Cache + 投机采样）”，完成 **[Assignment 3](asst3-scaling/)**。
- **第 7–8 周（Unit 4 + Asst 4）**：通过 [L12](lec12-evaluation/)–[L14](lec14-data-processing/) 建立“评测先于优化、数据决定上限”的工程直觉，动手实现 **[Assignment 4](asst4-data/)** 的 WARC 解析与 MinHash LSH 去重。
- **第 9–10 周（Unit 5 + Asst 5）**：收官 [L15](lec15-post-training-sft-rlhf/)–[L17](lec17-multimodality/)，掌握 SFT、DPO、GRPO 推理强化学习与多模态统一表示，完成 **[Assignment 5](asst5-alignment/)** 的数学推理 GRPO 训练。

{% enddetails %}
