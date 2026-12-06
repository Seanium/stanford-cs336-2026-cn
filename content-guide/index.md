**Stanford CS336: Language Modeling from Scratch（Spring 2026）** 是斯坦福大学开设的 5 学分硬核工程与研究课程，也是该课程自 2024、2025 年以来的第 3 次正式开课。课程要求从原始 UTF-8 字节流与裸 PyTorch 张量出发，不依赖高层黑盒封装，完整构建大语言模型的全链路系统：字节级 BPE 分词、现代 Transformer/MoE 架构、Triton 融合 GPU 核函数、4D 分布式并行、缩放定律拟合、Common Crawl 网页语料流水线、RLVR/GRPO 推理强化学习与多模态统一建模。

<div class="intuition-box">
<div class="box-label">交互导航操作指南</div>

点击下方路线图顶部的**阶段筛选标签**（`全部 22 模块` / `01 基础与架构` / `02 系统与缩放` / `03 评测/数据/对齐/多模态` / `04 五大作业`），可按依赖顺序隔离各单元模块；任意卡片均直达对应章节的**交互精学版**正文。建议将理论讲次与配套作业交叉推进（如读完 L01–L04 后立即攻克 Asst 1）。

</div>

<div data-widget="cs336-roadmap"></div>

---

## 一、课程第一性原理：在构建中理解与苦涩教训

### 1. 抽象层上移与“有漏洞的抽象”

过去十年，NLP 与 AI 研究者的日常工作界面发生了三轮剧烈上移：

| 时期 | 主流范式 | 研究者操作界面 | 隐藏的底层风险 |
| :--- | :--- | :--- | :--- |
| **2016** | 从零构建神经网络 | 直接编写模型结构、训练循环与特征管线 | 计算与数据规模受限，但系统全透明 |
| **2018** | 预训练 + 微调（BERT 时代） | 下载公开权重，在下游任务上微调 | 开始与预训练语料配方及基础设施脱钩 |
| **2026** | 提示工程与自主智能体 | 通过 API 或 Agent 脚手架调用闭源前沿模型 | 无法触及算子效率、数值稳定性与缩放定律本质 |

与成熟的编译器或操作系统不同，大语言模型软件栈远未定型，充满了**有漏洞的抽象**（Leaky Abstractions）：显存带宽壁垒、低精度数值溢出、通信气泡、数据污染与超参跨尺度漂移随时会击穿高层封装。推进前沿系统与算法研究，仍必须“撕开整个技术栈（tear up the stack）”，通过**亲手构建实现真正理解**（Understanding via Building）。

### 2. 苦涩教训的精确工程公式

对 Rich Sutton《苦涩的教训（The Bitter Lesson）》最常见的误读是“只要堆算力即可，算法与系统不再重要”。CS336 给出的第一性原理恰恰相反——真正决定上限的是**能够随规模有效扩展的算法与系统效率**（algorithms that scale）：

<div class="formula-card">
<div class="box-label">CS336 全课程核心方程</div>

$$\text{accuracy} = \text{efficiency} \times \text{resources}$$

- **规模越大，效率的杠杆效应越显著**：在十万卡集群上损失 50% 的算力利用率或喂入低信噪比语料，直接对应数千万美元的算力蒸发。
- **历史实证**：Hernandez & Brown（2020）统计显示，2012 至 2019 年间 ImageNet 训练的**算法效率**提升了 **$44\times$**（远超单纯硬件演进贡献）。
- **全课程主线问题**：在固定的计算（Compute）与数据（Data）资源预算下，如何最大化硬件利用率（MFU）、数据质量密度与算法样本效率，训练出最强模型？

</div>

### 3. 前沿壁垒与跨尺度知识迁移边界

工业界前沿系统的训练门槛已远超高校课堂预算：2023 年 GPT-4 据报道训练成本约 **\$1 亿**，且技术报告隐去了架构、参数量、算力与数据细节；2025 年 xAI 为训练 Grok 构建了 **23 万张 GPU** 的超大规模集群。课堂实验通常限制在 $< 1\text{B}$ 参数量级，而小模型与超大模型在算力分布（如 Attention 与 MLP 的 FLOPs 占比）及涌现能力（Emergence）上并不等价。

![随模型规模变化，Attention 与 MLP 在总 FLOPs 中所占比例的演进趋势](/assets/images/roller-flops.png)

因此，CS336 将课程知识严格划分为三类，明确哪些能力能 100% 迁移至万亿参数前沿系统：

| 知识层级 | 核心内容 | 跨尺度可迁移性 | 典型示例 |
| :--- | :--- | :--- | :--- |
| **底层机制**（Mechanics） | 数学定义与系统运转原语 | **完全可迁移** | BPE 合并算法、Transformer 张量流、Triton 分块、AllReduce/ReduceScatter |
| **工程心智**（Mindset） | 尊重硬件约束、数据驱动决策 | **完全可迁移** | Roofline 瓶颈定位、压榨显存带宽、基于 IsoFLOP 与 $\mu$P 科学外推 |
| **经验直觉**（Intuitions） | 特定超参与配方的精度优劣 | **部分不可迁移** | 激活函数选型（Noam Shazeer 曾调侃 SwiGLU 生效源于“divine benevolence”）、小模型上的数据配比经验 |

---

## 二、Spring 2026 核心演进与端到端全栈架构

相比 2024 与 2025 届，Spring 2026 围绕 2025–2026 年的硬件换代、开源架构收敛与智能体范式跃迁进行了系统重构：

| 演进维度 | Spring 2026 重点覆盖内容 | 对应模块 |
| :--- | :--- | :--- |
| **Blackwell 硬件与云端算力** | 全面引入 **NVIDIA B200**（2.25 PFLOP/s BF16、192 GB HBM3e、8 TB/s 带宽、1.8 TB/s NVLink 5.0）与 **DGX B200 / GB200 & GB300 NVL72**（8 GPU/Tray × 9 Trays = 72 卡单域全互联）；通过 **Modal** 衔接本地 CPU 单测与云端 GPU 实验及 A1 45 分钟单卡 B200 困惑度榜单 | [L02](lec02-pytorch-accounting/)、[L05](lec05-gpus-tpus/)、[L07](lec07-parallelism-collectives/)、[A1](asst1-basics/) |
| **现代开源架构配方** | 系统拆解 **DeepSeek-V3 / V3.2 / R1 / V4**、Qwen-3、Kimi-K2.5、GLM-5、Nemotron-3 与 Olmo-3：涵盖 **MLA**（多头潜在注意力）、**DSA**（百万上下文稀疏注意力）、**无辅助损失 MoE**（Aux-free Load Balancing）、**MTP**（多 Token 预测）、线性注意力与 SSM（**Mamba-2 / Gated DeltaNet / Mamba-3**）、**Muon / SOAP** 优化器与 **WSD** 退火调度 | [L03](lec03-architectures/)、[L04](lec04-attention-moe/) |
| **自主智能体与 RLVR / GRPO** | 梳理语言模型角色演进：2018 BERT（微调）→ 2020 GPT-3（提示）→ 2022 ChatGPT（对话）→ **2026 Agents**（工具调用与多步自主规划）；深入剖析 **RLVR**（可验证奖励强化学习）、**GRPO** 去 Critic 组内相对优势估计及高吞吐异步 Rollout 训练引擎 | [L01](lec01-overview-tokenization/)、[L15](lec15-post-training-sft-rlhf/)、[L16](lec16-rlvr-grpo/)、[A5](asst5-alignment/) |
| **前沿评测与原生多模态** | 引入 2025–2026 基准：**ARC-AGI-3**（2026 年 3 月交互式纯推理环境）、**Terminal-Bench 2.0**（89 项终端任务）、**SWE-rebench / SWE-bench**、**CyBench**、**HLE** 与基于序列可交换性（Exchangeability）的污染统计学检验；系统覆盖 **CLIP / SigLIP**、**LLaVA AnyRes**、**Qwen-VL M-RoPE** 与 **Chameleon** 离散图像词表原生 Omni | [L12](lec12-evaluation/)、[L17](lec17-multimodality/) |
| **AI 助手规范与嘉宾讲座** | 各作业仓库正式引入 **`AGENTS.md` / `CLAUDE.md`** 苏格拉底辅助规范；期末增设两场前沿特邀报告：**L18（6 月 1 日）Daniel Selsam** 与 **L19（6 月 3 日）Dan Fu** | 全作业 + L18 / L19 |

### 端到端系统工程全栈数据流

课程全部 17 讲核心讲义与 5 大作业严密咬合，构成一条从原始网页字节到高并发推理智能体的**数据流—算力流—显存流**闭环：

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

![Transformer 经典与现代演化架构总览](/assets/images/transformer-architecture.png)

![现代数据中心 8 卡 GPU 节点内部互联（NVLink / NVSwitch）与跨节点拓扑总览](/assets/images/gpu-node-overview.png)

---

## 三、GPU 硬件微架构基准、Roofline 拐点与云端算力成本

贯穿 [L02](lec02-pytorch-accounting/)、[L05](lec05-gpus-tpus/)、[L06](lec06-kernels-triton/)、[L07](lec07-parallelism-collectives/) 与 [L10](lec10-inference/) 的第一项工程直觉，是瞬间判断任意算子处于**算力受限**（Compute-bound）还是**访存受限**（Memory-bound）区段。

<div class="formula-card">
<div class="box-label">Roofline 性能上界与算术强度拐点</div>

设算子的**算术强度**（Arithmetic Intensity, AI）为总浮点运算次数与 HBM 读写总字节数之比，硬件的 **Roofline 拐点**（Ridge Point）为峰值算力 $P_{\text{peak}}$ 与 HBM 带宽 $B_{\text{HBM}}$ 之比：

$$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes}_{\text{HBM}}} \quad (\text{FLOPs/Byte}), \qquad I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{HBM}}}$$

实测算力吞吐严格受限于两者中的瓶颈项：

$$P_{\text{achieved}} \le \min\!\Big(P_{\text{peak}},\; \text{AI} \cdot B_{\text{HBM}}\Big)$$

- 当 $\text{AI} > I_{\text{ridge}}$：算子进入**算力受限区**，Tensor Core 成为瓶颈；
- 当 $\text{AI} < I_{\text{ridge}}$：算子陷入**访存受限区**，计算单元空转等待 HBM 数据搬运。

</div>

### NVIDIA 三代主力数据中心 GPU 规格速查表

下表汇总课程讲义（`lecture_01.py`、`lecture_02.py`、`lecture_05.pdf`、`lecture_07.py`）统一采用的单卡官方规格（FLOPs 核算以**非稀疏稠密 Tensor Core 峰值**为准）：

| 硬件型号 | 架构代际 | FP32 算力 | BF16 / FP16（稠密） | 2:4 稀疏峰值 | HBM 容量与带宽 | **BF16 拐点 ($I_{\text{ridge}}$)** | 关键互联与硬件特征 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA A100 (SXM4)** | Ampere | 19.5 TFLOP/s | **312 TFLOP/s** | 624 TFLOP/s | 80 GB · ~2.0 TB/s | **$\approx 156\text{ FLOPs/Byte}$** | 108 个 SM；支持 TF32 / BF16 Tensor Core |
| **NVIDIA H100 (SXM5)** | Hopper | 67.5 TFLOP/s | **989.5 TFLOP/s** | 1,979 TFLOP/s | 80 GB HBM3 · **3.35 TB/s** | **$\approx 295\text{ FLOPs/Byte}$** | 原生 FP8（稠密 1,979 TFLOP/s，拐点 $\approx 591$）与 TMA 异步搬运 |
| **NVIDIA B200** | Blackwell | 75.0 TFLOP/s | **2,250 TFLOP/s** | 4,500 TFLOP/s | **192 GB HBM3e** · **8.0 TB/s** | **$\approx 281\text{ FLOPs/Byte}$** | NVLink 5.0 达 **1.8 TB/s**；GB200/GB300 NVL72 支持 72 卡单域全互联 |

<div class="intuition-box">
<div class="box-label">硬件演化揭示的系统优化铁律</div>

从 A100 到 B200，BF16 稠密算力跃升了 **$7.2\times$**，而 HBM 显存带宽仅提升了 **$4.0\times$**，直接将 Roofline 拐点从 $156$ 推高至 **$281\text{–}295\text{ FLOPs/Byte}$**（H100 FP8 下更达 **$591\text{ FLOPs/Byte}$**）：

1. **逐元素与归约算子严重受困于访存**：ReLU、RMSNorm、Softmax 的算术强度仅约 $0.5\text{–}2\text{ FLOPs/Byte}$，在 B200 上若不做**算子融合**（Operator Fusion），超过 99% 的时间 Tensor Core 都在闲置。
2. **FlashAttention 的本质是重写内存访问图**：通过片上 SRAM 分块与在线 Softmax 消除 $O(L^2)$ 注意力矩阵对 HBM 的往返读写，将访存受限的注意力拉回高计算密度区。
3. **Decode 推理天然是访存受限的 GEMV**：批量 $B=1$ 时自回归解码每次仅计算 1 个 Token 却需搬运全部权重，$\text{AI} \approx 1\text{ FLOP/Byte}$——这直接驱动了 L10 的**权重量化**、**KV Cache 压缩（GQA/MLA）**、**连续批处理**与**投机采样**。

</div>

### 2026 春季云端 B200 单卡按小时公开参考价（自学者预算参考）

官方于 2026 年 3 月 28 日统计了主流云厂商单卡 B200 公开定价，供校外自学者规划实验开销（建议始终先在本地 CPU 跑通 `pytest` 单测，再按需租用 GPU 执行训练与 Nsight 剖析）：

| 云算力平台 | 单卡 B200 参考价格 | 计费特点与备注 |
| :--- | :--- | :--- |
| **[Modal](https://modal.com/pricing)**（课程赞助商） | **\$6.25 / 小时** | 每月提供 \$30 免费额度；按实际运行秒数计费，零闲置开销 |
| **[RunPod](https://www.runpod.io/pricing)** | **\$4.99 / 小时** | 按需容器实例 |
| **[Nebius](https://nebius.com/prices)** | **\$5.50 / 小时** | 抢占式实例（Preemptible）低至 **\$3.05 / 小时** |
| **[Lambda Labs](https://lambda.ai/pricing)** | **\$6.69 / 小时** | 按需云端实例 |
| **[Together](https://www.together.ai/pricing#gpu-clusters)** | **\$7.49 / 小时** | 起租规模为 8 卡集群，长期承诺可享更低折扣 |

---

## 四、五大技术单元与 Spring 2026 完整日程（19 讲 + 5 大作业）

为便于按系统层次攻克，全课程的 17 讲核心理论、2 场嘉宾报告与 5 大作业按技术主线划分为 5 个阶段（均直链至交互精学版页面）。

### Unit 1：基础构件、资源核算与现代架构（L01–L04 + Asst 1）

核心问题：**现代大语言模型的精确数学定义是什么？如何从原始字节构建出稳定且易扩展的 Transformer/MoE 主干？**

| 模块 | 核心技术点与推导重点 | 上游资料 / 规范 |
| :--- | :--- | :--- |
| **[L01 课程动机与 BPE 分词](lec01-overview-tokenization/)** | 苦涩教训、前沿生态全景、UTF-8 字节编码与高效 Byte-level BPE 增量合并 | `lecture_01.py` |
| **[L02 PyTorch 与资源核算](lec02-pytorch-accounting/)** | `einops` 语义化张量运算、BF16/FP8 数值精度、$6ND$ 算力与 MFU、$16N$ 显存账本 | `lecture_02.py` |
| **[L03 Transformer 现代架构](lec03-architectures/)** | Pre-Norm/RMSNorm、SwiGLU、RoPE 旋转位置编码、QK-Norm、Muon/SOAP 与 WSD 调度 | `lecture_03.pdf` |
| **[L04 注意力变体与 MoE](lec04-attention-moe/)** | GQA/MQA、DeepSeek MLA 与 DSA 稀疏注意力、Mamba-2/Gated DeltaNet、无辅助损失 MoE 与 MTP | `lecture_04.pdf` |
| **[Asst 1 · BPE 与 Transformer](asst1-basics/)** | 从零实现 Byte-level BPE、RoPE/SwiGLU Transformer、交叉熵与 AdamW；TinyStories 与 OpenWebText 单卡 B200 45 分钟榜单 | 47 页规范 · `cs336_basics` |

### Unit 2：GPU/TPU 微架构、Triton 核与 4D 并行（L05–L08 + Asst 2）

核心问题：**为何理论算力很高的代码在 GPU 上吞吐极低？如何借助片上分块、融合核函数与多维并行切分突破显存墙与单卡容量极限？**

| 模块 | 核心技术点与推导重点 | 上游资料 / 规范 |
| :--- | :--- | :--- |
| **[L05 GPU 与 TPU 微架构](lec05-gpus-tpus/)** | SM/Warp/SP、Registers/SRAM/L2/HBM 存储层次、Tensor Core/TMEM、TPU MXU/ICI 与 Roofline | `lecture_05.pdf` |
| **[L06 Profiling 与 Triton 核](lec06-kernels-triton/)** | Benchmark 预热与同步纪律、Nsight Systems 剖析、算子融合、CUDA C++ 扩展与手写 Triton GeLU/Softmax | `lecture_06.py` |
| **[L07 集合通信与 DDP/ZeRO](lec07-parallelism-collectives/)** | NVLink/NVSwitch、GB200 NVL72 拓扑、InfiniBand/RoCE RDMA、AllReduce/ReduceScatter 与 ZeRO-1/2/3 | `lecture_07.py` |
| **[L08 张量/流水线 3D 并行](lec08-parallelism-3d/)** | Megatron-LM 列/行切分 TP、GPipe 与 1F1B 流水线气泡公式、上下文并行 CP/SP、专家并行 EP 与 4D 配比 | `lecture_08.pdf` |
| **[Asst 2 · FlashAttention-2 与并行](asst2-systems/)** | NVTX/Nsight 性能剖析、手写 Triton 版 FlashAttention-2 前反向分块核函数、异步桶化 DDP 与 ZeRO-1 优化器分片 | 48 页规范 · `cs336_systems` |

### Unit 3：缩放定律、推理系统与跨尺度迁移（L09–L11 + Asst 3）

核心问题：**如何仅用 1% 的小尺度预算精确预测 100× 算力下的最优参数量与超参数？训练完成的模型如何在高并发推理中降低延迟与成本？**

| 模块 | 核心技术点与推导重点 | 上游资料 / 规范 |
| :--- | :--- | :--- |
| **[L09 Scaling Laws 与 IsoFLOP](lec09-scaling-laws-isoflop/)** | Kaplan vs Chinchilla 差异、幂律不可约损失 $E$、三种拟合方法、IsoFLOP 抛物线与 $D \approx 20N$ 法则 | `lecture_09.pdf` |
| **[L10 LLM 推理系统](lec10-inference/)** | Prefill/Decode 算术强度背离、KV Cache 与 MLA/CLA 压缩、AWQ/FP8 量化、投机采样与 Continuous Batching | `lecture_10.py` |
| **[L11 $\mu$P 迁移与缩放工程](lec11-scaling-laws-mup/)** | 推理感知过训练（$D \gg 20N$）经济权衡、$\mu$P 最大更新参数化零样本超参迁移、深度/宽度修正与 Marin 32B 实战 | `lecture_11.pdf` |
| **[Asst 3 · Chinchilla 拟合实战](asst3-scaling/)** | Transformer 组件消融分析、调用受控 FLOPs 预算训练 API 采样 IsoFLOP 曲线并外推更大算力下的最优配置 | 8 页规范 · `cs336_scaling` |

### Unit 4：评测基准体系与大规模预训练数据工程（L12–L14 + Asst 4）

核心问题：**如何设计不被污染且具备生态效度的智能体评测体系？如何将 PB 级原始互联网抓取数据提炼为高信噪比训练语料？**

| 模块 | 核心技术点与推导重点 | 上游资料 / 规范 |
| :--- | :--- | :--- |
| **[L12 大模型评估体系](lec12-evaluation/)** | 困惑度 vs 真实智能体效度、GPQA/HLE/SWE-rebench/Terminal-Bench 2.0/CyBench/ARC-AGI-3 与可交换性污染检验 | `lecture_12.py` |
| **[L13 预训练数据来源](lec13-data-sources/)** | Common Crawl WARC/WET、C4/The Pile/RefinedWeb/FineWeb/DCLM/Dolmino/CommonPile 谱系、代码/数学语料与版权演进 | `lecture_13.py` |
| **[L14 数据清洗、去重与合成](lec14-data-processing/)** | KenLM 困惑度与 FastText/DCLM 质量过滤、Bloom Filter 精确去重与 MinHash LSH 模糊去重、RegMix 配比与 OpenThoughts 合成 | `lecture_14.py` |
| **[Asst 4 · 数据清洗与去重流水线](asst4-data/)** | Common Crawl WARC HTML 正文抽取、PII 脱敏、FastText 质量/NSFW/毒性分类、精确行级与 MinHash LSH 去重 | 16 页规范 · `cs336_data` |

### Unit 5：后训练对齐、RLVR 推理强化与多模态（L15–L17 + L18–L19 + Asst 5）

核心问题：**如何将仅会续写网页的基座模型，转化为具备长程可验证推理能力、安全对齐且原生理解视觉多模态的智能体？**

| 模块 | 核心技术点与推导重点 | 上游资料 / 规范 |
| :--- | :--- | :--- |
| **[L15 Mid-training、SFT 与 RLHF](lec15-post-training-sft-rlhf/)** | 长上下文退火与 Mid-training、SFT 指令配方、Bradley-Terry 奖励模型、KL 正则 PPO 与离线偏好优化 DPO | `lecture_15.pdf` |
| **[L16 RLVR 与 GRPO 强化学习](lec16-rlvr-grpo/)** | 可验证奖励强化学习、DeepSeek-R1/GRPO 无 Critic 组内相对优势估计、Dr. GRPO 修正与异步 Rollout 调度 | `lecture_16.pdf` |
| **[L17 多模态基础模型](lec17-multimodality/)** | CLIP/SigLIP 对比学习、ViT Patch 化、LLaVA-OneVision AnyRes、Qwen2/3-VL M-RoPE 与 Chameleon 离散图像词表 | `lecture_17.py` |
| **[Asst 5 · 数学 GRPO 与安全 DPO](asst5-alignment/)** | 基于 MATH/GSM8K 验证器实现 SFT、Expert Iteration 与 GRPO 训练循环；可选 Part 2 实现安全对齐 DPO | 39+18 页规范 · `cs336_alignment` |
| **L18 & L19 特邀嘉宾讲座** | 6 月 1 日 **Daniel Selsam** · 6 月 3 日 **Dan Fu**（现场前沿专题报告，无独立讲义文件） | 课程现场讲座 |

### Spring 2026 完整教学日程与作业时间线

| 讲次 | 日期（2026） | 主题与主讲人 | 交互精学正文 | 作业发布 / 截止节点 |
| :--- | :--- | :--- | :--- | :--- |
| **L01** | 3 月 30 日（周一） | 课程动机、LLM 生态全景与字节级 BPE 分词 `[Percy]` | [L01 精学](lec01-overview-tokenization/) | **[Assignment 1 发布](asst1-basics/)** |
| **L02** | 4 月 1 日（周三） | PyTorch（`einops`）与资源核算 `[Percy]` | [L02 精学](lec02-pytorch-accounting/) | — |
| **L03** | 4 月 6 日（周一） | Transformer 现代架构设计与超参数规律 `[Tatsu]` | [L03 精学](lec03-architectures/) | — |
| **L04** | 4 月 8 日（周三） | 注意力变体、状态空间模型与稀疏 MoE `[Tatsu]` | [L04 精学](lec04-attention-moe/) | — |
| **L05** | 4 月 13 日（周一） | GPU 与 TPU 硬件微架构、Roofline 与存储层次 `[Tatsu]` | [L05 精学](lec05-gpus-tpus/) | — |
| **L06** | 4 月 15 日（周三） | GPU 性能剖析（Nsight）与 Triton 融合核 `[Percy]` | [L06 精学](lec06-kernels-triton/) | **A1 截止** · **[Assignment 2 发布](asst2-systems/)** |
| **L07** | 4 月 20 日（周一） | 集合通信与数据并行（DDP / ZeRO / FSDP） `[Percy]` | [L07 精学](lec07-parallelism-collectives/) | — |
| **L08** | 4 月 22 日（周三） | 张量并行、流水线并行（1F1B）与 3D/ND 扩展 `[Tatsu]` | [L08 精学](lec08-parallelism-3d/) | — |
| **L09** | 4 月 27 日（周一） | Scaling Laws 基础、Kaplan vs Chinchilla 与 IsoFLOP `[Tatsu]` | [L09 精学](lec09-scaling-laws-isoflop/) | — |
| **L10** | 4 月 29 日（周三） | LLM 推理系统、KV Cache 与解码加速 `[Percy]` | [L10 精学](lec10-inference/) | **A2 截止** · **[Assignment 3 发布](asst3-scaling/)** |
| **L11** | 5 月 4 日（周一） | $\mu$P 最大更新参数化与缩放工程实践 `[Tatsu]` | [L11 精学](lec11-scaling-laws-mup/) | — |
| **L12** | 5 月 6 日（周三） | 大模型评测体系、基准前沿与数据污染检验 `[Percy]` | [L12 精学](lec12-evaluation/) | **A3 截止** · **[Assignment 4 发布](asst4-data/)** |
| **L13** | 5 月 11 日（周一） | 预训练数据生态演进与多领域数据集构建 `[Percy]` | [L13 精学](lec13-data-sources/) | — |
| **L14** | 5 月 13 日（周三） | 数据清洗过滤、MinHash 去重、配比与合成 `[Percy]` | [L14 精学](lec14-data-processing/) | — |
| **L15** | 5 月 18 日（周一） | Mid-training、SFT 与偏好对齐（RLHF / DPO） `[Tatsu]` | [L15 精学](lec15-post-training-sft-rlhf/) | — |
| **L16** | 5 月 20 日（周三） | 可验证奖励强化学习（RLVR）与 GRPO 工程 `[Tatsu]` | [L16 精学](lec16-rlvr-grpo/) | **A4 截止** · **[Assignment 5 发布](asst5-alignment/)** |
| — | 5 月 25 日（周一） | *阵亡将士纪念日停课（Memorial Day）* | — | — |
| **L17** | 5 月 27 日（周三） | 多模态基础模型（CLIP、LLaVA、Qwen-VL、Chameleon） `[Percy]` | [L17 精学](lec17-multimodality/) | — |
| **L18** | 6 月 1 日（周一） | 特邀嘉宾讲座：**Daniel Selsam** | 现场报告 | — |
| **L19** | 6 月 3 日（周三） | 特邀嘉宾讲座：**Dan Fu** | 现场报告 | **A5 截止** |

---

## 五、课程信息、先修自检与 `AGENTS.md` 工程纪律

![Stanford CS336 Spring 2026 教学团队：Percy Liang、Tatsunori Hashimoto 与助教成员](/assets/images/course-staff.png)

| 项目 | Stanford CS336 (Spring 2026) 官方信息 |
| :--- | :--- |
| **主讲教师** | [Percy Liang](https://cs.stanford.edu/~pliang/)（Gates 366，答疑：周五 11:00–12:00）、[Tatsunori Hashimoto](https://thashim.github.io/)（Gates 364，答疑：周二 11:00–12:00） |
| **助教团队（CA）** | [Herman Brunborg](https://brunborg.com)（Gates 392）、[Marcel Rød](https://marcel.roed.me)（Gates 498 / 415）、[Steven Cao](https://stevenxcao.github.io/)（Gates 200） |
| **时间与地点** | 周一 / 周三 3:00–4:20 pm · [Skilling Auditorium](https://campus-map.stanford.edu/?srch=Skilling+Auditorium) |
| **学分与工作量** | **5 学分**（重度代码导向；单次作业工程量相当于常规 AI 课程整个学期的数倍） |
| **官方资源** | [YouTube 播放列表](https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) · [官方主页](https://stanford-cs336.github.io/) · [Spring 2025](https://stanford-cs336.github.io/spring2025/) · [Spring 2024](https://stanford-cs336.github.io/spring2024/) |
| **算力与联络** | 算力赞助：[Modal](https://modal.com/)（自学者 \$30/月免费额度）；公开问题走 Slack，私人联络 `cs336-spr2526-staff@lists.stanford.edu` |

### 先修要求自检清单

课程灵感源自“从零编写操作系统”，仅提供单元测试与适配器接口，不提供现成框架脚手架，建议具备以下基础：

- **Python 与软件工程**：具备模块化开发与系统调试能力，能驾驭数千行级 PyTorch/Triton 工程代码；
- **深度学习与计算机系统**：熟练使用 PyTorch，理解 CPU/GPU 存储层次（Memory Hierarchy）；
- **微积分与线性代数**（如 MATH 51、CME 100）：能够无障碍推导矩阵微积分与反向传播张量维度；
- **概率与数理统计**（如 CS 109）：掌握高斯分布、期望方差与最大似然估计；
- **机器学习基础**（如 CS221 / CS229 / CS230 / CS124 / CS224N）：熟悉反向传播、优化器与泛化理论。

> **选课定位**：若目标是成为系统与算法兼备的**研究工程师**（Research Engineer），CS336 是最高密度的训练场；若当前仅需面向特定业务快速落地 RAG 或调用/微调现成模型，则应审慎评估时间投入。

<div class="takeaway">

**评分规则、学术诚信与 `AGENTS.md` 苏格拉底工程纪律**

1. **作业提交与迟交政策**：5 次作业均通过 Gradescope 提交（截止前可无限次提交，以最后一次为准，不接受邮件提交）。全学期共享 **6 天**迟交额度（每 1 天延长 24 小时），**单次作业最多使用 3 天**；成绩公布后 **3 天**内可提交客观评分复议（Regrade）。
2. **先本地 CPU 单测，再上云端 GPU**：5 套作业均附带完备的 `pytest` 单元测试与本地玩具数据集。务必先在本地 CPU 上验证张量形状断言与数值梯度正确性，再提交至云端 B200/H100 执行训练与性能剖析，避免在 GPU 上边修 Bug 边浪费算力预算。
3. **学术诚信与 `AGENTS.md` 边界**：允许组建学习小组讨论高层次设计（提交时须署名成员），严禁查阅网络第三方参考实现。各作业仓库内置 **`AGENTS.md` / `CLAUDE.md`** 规则：可将 AI 助手作为苏格拉底式助教（解释底层报错栈、推导张量维度或设计消融实验），但**严禁 AI 代写核心算法代码或补全 TODO**，并建议在 IDE 中关闭自动代码补全（如 Cursor Tab / Copilot）。

</div>

---

## 六、核心第一性原理推导与定量自测

以下 5 组折叠卡片将本页及全课程反复用到的底层定量公式完整展开，建议先独立心算再核对步骤。

{% details 推导 1：Transformer 训练算力 C ≈ 6ND、Attention 二次项与激活重计算 8ND 的完整展开 %}

设标准稠密 Transformer 共有 $n_{\text{layer}}$ 层，隐藏维度 $d_{\text{model}}$，批大小 $B$，序列长度 $L$，总参数量为 $N$。

**第一步：矩阵乘（GEMM）的基本 FLOPs 计数**

对于输入 $X \in \mathbb{R}^{M \times K}$ 与权重 $W \in \mathbb{R}^{K \times P}$，计算 $Y = XW \in \mathbb{R}^{M \times P}$ 时，每个输出元素需执行 $K$ 次乘法与 $K-1 \approx K$ 次加法，即 $2K$ 次浮点运算。因此总计算量为：

$$\text{FLOPs}(XW) = 2 M K P$$

若将 $M = B \cdot L$ 记为当前批次的总 Token 数 $T$，而矩阵参数量 $N_W = K P$，则**单层线性投影的前向计算量**恰好为：

$$\text{FLOPs}_{\text{fwd}}(W) = 2 T \cdot N_W$$

**第二步：前向与反向传播的 $6ND$ 系数来源**

对任意线性层 $Y = XW$，反向传播给定上游梯度 $G_Y = \frac{\partial \mathcal{L}}{\partial Y} \in \mathbb{R}^{T \times P}$，需计算两项矩阵乘：

1. **对输入激活的梯度**（继续向浅层回传）：
   $$G_X = G_Y W^\top \in \mathbb{R}^{T \times K} \implies \text{FLOPs} = 2 T P K = 2 T N_W$$
2. **对权重参数的梯度**（交给优化器更新）：
   $$G_W = X^\top G_Y \in \mathbb{R}^{K \times P} \implies \text{FLOPs} = 2 K T P = 2 T N_W$$

对全网所有线性投影层求和（$\sum N_W \approx N$），每 Token 的前向加反向计算量为 $2N + 2N + 2N = 6N$ FLOPs。在总共 $D$ 个训练 Token 上积分即得：

$$C_{\text{linear}} = 6 N D$$

- **若启用激活重计算**（Activation Checkpointing / Recomputation）：反向传播前需重算一遍前向激活，额外增加 $2ND$，总算力升至 **$C_{\text{ckpt}} \approx 8 N D$**。

**第三步：为什么模型缩放会改变 Attention 与 MLP 的 FLOPs 占比（对应 `roller-flops.png`）**

上述 $6ND$ 仅计入了线性投影（$Q, K, V, O$ 与 SwiGLU 的 $W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$），尚未计入注意力分数矩阵乘 $QK^\top$ 与加权求和 $PV$：

- 每层对长度为 $L$ 的单条序列，$QK^\top$（形状 $L \times d_{\text{model}}$ 乘 $d_{\text{model}} \times L$）前向耗费 $2 L^2 d_{\text{model}}$ FLOPs，$PV$ 同理耗费 $2 L^2 d_{\text{model}}$ FLOPs，单层前向共 $4 L^2 d_{\text{model}}$，加上反向（$2\times$ 前向）共 $12 L^2 d_{\text{model}}$ FLOPs/序列，折合每 Token 为 $12 L d_{\text{model}}$ FLOPs/层。
- 在 $D$ 个 Token 上，全网准确总训练算力为：
  $$C_{\text{total}} = 6 N D + 12 n_{\text{layer}} L d_{\text{model}} D$$
- 而每层线性投影参数量 $N_{\text{layer}} \approx 12 d_{\text{model}}^2$（$4 d_{\text{model}}^2$ 来自 $Q,K,V,O$，$8 d_{\text{model}}^2$ 来自标准 $4d$ MLP 或等效 SwiGLU），故每层线性投影算力为 $6 \times 12 d_{\text{model}}^2 = 72 d_{\text{model}}^2$ FLOPs/Token。
- 二者之比为：
  $$\frac{\text{FLOPs}_{\text{attn-core}}}{\text{FLOPs}_{\text{linear}}} = \frac{12 L d_{\text{model}}}{72 d_{\text{model}}^2} = \frac{L}{6 d_{\text{model}}}$$

**关键结论**：当固定上下文长度 $L$ 而扩大模型宽度 $d_{\text{model}}$ 时，$L / (6 d_{\text{model}})$ 缩小，MLP/线性投影主导总算力；反之进入百万 Token 长上下文时代（$L \gg 6 d_{\text{model}}$），二次注意力迅速吞噬全部算力——这正是 L04 引入稀疏注意力（DSA）与线性注意力/SSM 的数学根源。

{% enddetails %}

{% details 推导 2：混合精度 AdamW 16N 静态显存账本与 ZeRO-1/2/3 分片公式 %}

在标准的 BF16/FP32 混合精度 AdamW 训练中，为了既享受 Tensor Core 的 BF16 高吞吐，又防止微小参数更新在 BF16（尾数仅 7 bit）下发生下溢归零，每个参数必须保存 4 份静态状态：

| 显存组件 | 数据精度 | 每参数字节数 | 物理作用 |
| :--- | :--- | :--- | :--- |
| 模型权重（前/反向计算用） | BF16 | $2\text{ B}$ | 供 Tensor Core 高速执行 GEMM |
| 反向传播梯度 | BF16 | $2\text{ B}$ | 累积当前步梯度 $\nabla_W \mathcal{L}$ |
| 主权重副本（Master Weights） | FP32 | $4\text{ B}$ | 承载高精度参数累加更新，防止舍入消失 |
| AdamW 一阶矩 $m$ 与二阶矩 $v$ | FP32 | $4 + 4 = 8\text{ B}$ | 存储动量与梯度平方滑动平均 |
| **合计静态显存** | — | **$16\text{ B}$** | **总计 $16N$ 字节（不含前向激活显存）** |

以 $N = 70\text{B}$ 模型为例，仅静态状态即占用 $70 \times 16 = 1{,}120\text{ GB}$，远超单张 H100（80 GB）或 B200（192 GB）。

当扩展到 $N_d$ 张卡做数据并行时，各阶段 ZeRO（[L07](lec07-parallelism-collectives/)）的单卡静态显存切分与每步通信量如下（设总参数量 $\Psi = N$）：

$$\begin{aligned}
M_{\text{DDP}} &= 16\Psi, & \text{Comm}_{\text{DDP}} &= 2\Psi \text{ (AllReduce)} \\
M_{\text{ZeRO-1}} &= 4\Psi + \frac{12\Psi}{N_d}, & \text{Comm}_{\text{ZeRO-1}} &= 2\Psi \text{ (ReduceScatter + AllGather)} \\
M_{\text{ZeRO-2}} &= 2\Psi + \frac{14\Psi}{N_d}, & \text{Comm}_{\text{ZeRO-2}} &= 2\Psi \\
M_{\text{ZeRO-3 / FSDP}} &= \frac{16\Psi}{N_d}, & \text{Comm}_{\text{ZeRO-3}} &= 3\Psi \text{ (多一次反向 AllGather)}
\end{aligned}$$

可以看到，ZeRO-1 与 ZeRO-2 在**不增加总通信量**（均为 $2\Psi$）的前提下即可切分掉绝大多数静态显存；ZeRO-3（FSDP）仅多付出 $1.5\times$ 通信代价，便实现了随卡数 $N_d$ 的线性显存压缩。

{% enddetails %}

{% details 推导 3：GEMM 算术强度与 Decode 阶段突破 B200 显存墙的临界批量 B* %}

考察 BF16（2 字节/元素）下的单层线性投影 $Y = X W$，其中输入 $X \in \mathbb{R}^{M \times K}$，权重 $W \in \mathbb{R}^{K \times P}$，输出 $Y \in \mathbb{R}^{M \times P}$。

1. **计算量**：$\text{FLOPs} = 2 M K P$。
2. **HBM 读写字节数**（读 $X$、读 $W$、写 $Y$）：
   $$\text{Bytes}_{\text{HBM}} = 2 (M K + K P + M P)$$
3. **精确算术强度**：
   $$\text{AI}(M, K, P) = \frac{2 M K P}{2(MK + KP + MP)} = \frac{1}{\frac{1}{P} + \frac{1}{M} + \frac{1}{K}}$$

**两个极端工作区间的分化**：

- **训练 / Prefill 阶段**（大 Token 批 $M = B \cdot L \gg 1$，例如 $M = 4096,\; K = P = 8192$）：
  $$\text{AI} = \frac{1}{\frac{1}{8192} + \frac{1}{4096} + \frac{1}{8192}} = 2048\text{ FLOPs/Byte} \gg I_{\text{ridge}}^{\text{B200}} \approx 281$$
  处于深度**算力受限区**，Tensor Core 满载运行。
- **自回归 Decode 阶段**（每步每条请求仅生成 1 个新 Token，故 $M = B \ll K, P$）：
  $$\frac{1}{K} \approx 0,\; \frac{1}{P} \approx 0 \implies \text{AI} \approx M = B\text{ FLOPs/Byte}$$
  - 当单请求生成（$B = 1$）时，$\text{AI} \approx 1\text{ FLOP/Byte}$，B200 算力利用率不足 $1 / 281 \approx 0.36\%$！
  - 要让 Decode 阶段线性层恰好跨过 B200 的 BF16 Roofline 拐点，所需**临界批大小**为：
    $$B^* \approx I_{\text{ridge}}^{\text{B200}} = \frac{2{,}250\text{ TFLOP/s}}{8.0\text{ TB/s}} \approx \mathbf{281}$$
  - 若将权重量化为 **INT4 / FP4**（0.5 字节/元素），HBM 权重读取量缩小 $4\times$，算术强度提升 $4\times$（$\text{AI} \approx 4B$），临界批大小骤降至 $B^* \approx 70$，单请求延迟同步缩短近 $4\times$。

{% enddetails %}

{% details 演算 4：70B 模型在 512 卡 B200（Chinchilla 最优）vs 1024 卡 H100（15T 过训练）训练周期 %}

**场景 A：512 张 NVIDIA B200（MFU = 45%）按 Chinchilla 计算最优训练 70B 模型**

1. **Chinchilla 最优 Token 数**：由 $D \approx 20N$（[L09](lec09-scaling-laws-isoflop/)），得
   $$D = 20 \times 70 \times 10^9 = 1.4 \times 10^{12}\text{ Tokens (1.4T)}$$
2. **总计算量**：
   $$C = 6 N D = 6 \times (70 \times 10^9) \times (1.4 \times 10^{12}) = 5.88 \times 10^{23}\text{ FLOPs}$$
3. **集群有效算力**（单卡 B200 BF16 稠密峰值 $= 2.25 \times 10^{15}\text{ FLOP/s}$）：
   $$F_{\text{eff}} = 512 \times 2.25 \times 10^{15} \times 0.45 = 5.184 \times 10^{17}\text{ FLOP/s}$$
4. **总训练时间**：
   $$T_A = \frac{5.88 \times 10^{23}}{5.184 \times 10^{17}} \approx 1.134 \times 10^6\text{ s} \approx \mathbf{13.1\text{ 天}}$$

**场景 B：1024 张 NVIDIA H100（MFU = 45%）执行 LLaMA-3 风格 15T 过训练（$D/N \approx 214$）**

1. **总计算量**：
   $$C_B = 6 \times (70 \times 10^9) \times (15 \times 10^{12}) = 6.30 \times 10^{24}\text{ FLOPs}$$
2. **集群有效算力**（单卡 H100 BF16 稠密峰值 $= 9.895 \times 10^{14}\text{ FLOP/s}$）：
   $$F_{\text{eff}, B} = 1024 \times 9.895 \times 10^{14} \times 0.45 \approx 4.560 \times 10^{17}\text{ FLOP/s}$$
3. **总训练时间**：
   $$T_B = \frac{6.30 \times 10^{24}}{4.560 \times 10^{17}} \approx 1.382 \times 10^7\text{ s} \approx \mathbf{160.0\text{ 天}}$$

对比清晰展示了 [L11](lec11-scaling-laws-mup/) 探讨的**推理感知过训练权衡**：多投入 $10.7\times$ 的训练算力，换取推理阶段只需部署 70B（而非同等训练算力下的 Chinchilla 最优 ~230B 模型），从而在数十亿次线上推理请求中成倍摊薄成本。

{% enddetails %}

{% details 自测与路线 5：工程直觉快检题与 10 周通关节奏 %}

**工程自测（先心算，再核对解析）**

1. **问**：在 H100 上启用 FP8 训练（稠密峰值翻倍至 1,979 TFLOP/s，HBM 带宽不变），为什么小模型或小 Batch 训练往往看不到 $2\times$ 加速？
   - **答**：FP8 使 H100 的 Roofline 拐点从 $295$ 飙升至 **$591\text{ FLOPs/Byte}$**。对于小模型或小 Batch，许多矩阵乘与非矩阵乘算子的算术强度远低于 $591$，系统迅速卡死在 HBM 带宽与内核启动延迟上，Tensor Core 峰值翻倍无法转化为端到端提速。
2. **问**：如果开启激活重计算（Activation Checkpointing），模型单步训练总 FLOPs 增加约 $33\%$（从 $6ND$ 升至 $8ND$），为何实际训练吞吐有时反而更高？
   - **答**：激活重计算大幅释放了动态激活显存，使单卡能够容纳更大的 Micro-Batch Size，从而显著提高 GEMM 算术强度与数据并行通信计算重叠比，端到端有效 MFU 的增益往往超过额外重算开销。

**10 周制通关节奏建议**

- **第 1–2 周（Unit 1 + Asst 1）**：精读 [L01](lec01-overview-tokenization/)–[L04](lec04-attention-moe/)，攻克 Byte-level BPE 增量词频堆优化与 RoPE/SwiGLU 维度对齐，完成 **[Assignment 1](asst1-basics/)** 并跑通本地收敛与云端 B200 基准。
- **第 3–4 周（Unit 2 + Asst 2）**：进入 [L05](lec05-gpus-tpus/)–[L08](lec08-parallelism-3d/)，吃透 Roofline 拐点、Triton `tl.program_id` 与在线 Softmax 分块，使用 Nsight Systems 剖析自己的 A1 模型并完成 **[Assignment 2](asst2-systems/)** 的 Triton FlashAttention-2 与 ZeRO-1。
- **第 5–6 周（Unit 3 + Asst 3）**：打通 [L09](lec09-scaling-laws-isoflop/)–[L11](lec11-scaling-laws-mup/)，掌握训练缩放（IsoFLOP + $\mu$P）与推理系统（KV Cache + 投机采样），完成 **[Assignment 3](asst3-scaling/)**。
- **第 7–8 周（Unit 4 + Asst 4）**：通过 [L12](lec12-evaluation/)–[L14](lec14-data-processing/) 建立“评测先于优化、数据决定上限”的工程闭环，完成 **[Assignment 4](asst4-data/)** 的 WARC 正文抽取、FastText 过滤与 MinHash LSH 去重。
- **第 9–10 周（Unit 5 + Asst 5）**：收官 [L15](lec15-post-training-sft-rlhf/)–[L17](lec17-multimodality/)，掌握 SFT、DPO、GRPO 推理强化学习与原生多模态架构，完成 **[Assignment 5](asst5-alignment/)** 的数学推理 GRPO 实战。

{% enddetails %}
