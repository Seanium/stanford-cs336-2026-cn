**Stanford CS336: Language Modeling from Scratch（从零构建大语言模型）** 是斯坦福大学面向高年级本科生与研究生开设的 5 学分核心工程与研究课程。2026 年春季学期（Spring 2026）为本课程的第 3 次正式开课（前两届分别为 Spring 2024 与 Spring 2025）。本页面完整汇总课程理念、Spring 2026 前沿更新、硬件算力基准与课程政策，并提供覆盖全部 **19 场讲座（含 17 讲核心讲义与 2 场特邀嘉宾报告）** 与 **5 大官方工程作业（A1–A5）** 的逐讲独立导航。

![Stanford CS336 Spring 2026 教学团队：Percy Liang、Tatsunori Hashimoto 与助教成员](/assets/images/course-staff.png)

## 一、课程基本信息与教学团队

| 项目 | 课程信息（Spring 2026） |
| :--- | :--- |
| **课程名称** | CS336: Language Modeling from Scratch（Stanford / Spring 2026） |
| **主讲教师** | [Percy Liang](https://cs.stanford.edu/~pliang/)（Gates 366，答疑：周五 11:00–12:00）、[Tatsunori Hashimoto](https://thashim.github.io/)（Gates 364，答疑：周二 11:00–12:00） |
| **助教团队（CA）** | [Herman Brunborg](https://brunborg.com)（Gates 392）、[Marcel Rød](https://marcel.roed.me)（Gates 498 / 415）、[Steven Cao](https://stevenxcao.github.io/)（Gates 200） |
| **上课时间与地点** | 周一 / 周三 3:00–4:20 pm · [Skilling Auditorium](https://campus-map.stanford.edu/?srch=Skilling+Auditorium) |
| **课程学分与强度** | **5 学分**（重度代码实现导向，单次作业代码量约为常规 AI 课程整个学期的数倍） |
| **课程视频与官方站** | [YouTube 课程播放列表](https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) · [CS336 官方网站](https://stanford-cs336.github.io/) · [Spring 2025](https://stanford-cs336.github.io/spring2025/) · [Spring 2024](https://stanford-cs336.github.io/spring2024/) |
| **算力赞助** | [Modal](https://modal.com/)（为课堂学生提供云端 GPU 算力，面向自学者提供每月 \$30 免费额度） |
| **课程联系** | 公开问题统一在课程 Slack 频道讨论；私人事务联系 `cs336-spr2526-staff@lists.stanford.edu` |

### 为什么要开设 CS336：先修要求与选课定位

在进入技术细节之前，课程在开篇明确指出了选修或自学本课程的准入门槛与定位。CS336 从经典操作系统课程“从零写一个操作系统”汲取灵感，几乎不提供现成脚手架代码（仅提供单元测试与适配器接口），要求学生亲手实现从原始网页数据清洗、分词器、Transformer 架构、Triton GPU 核函数、分布式训练到强化学习对齐的完整闭环。

- **Python 与软件工程能力**：绝大部分作业均使用 Python/PyTorch 完成，代码规模比传统 AI 课高出一个数量级，要求具备扎实的工程模块化与调试习惯。
- **深度学习与系统优化经验**：熟练使用 PyTorch，并理解存储层次（Memory Hierarchy）等基础计算机系统概念。
- **大学微积分与线性代数**（如 MATH 51、CME 100）：能够流利推导矩阵与向量运算（及其梯度形状）。
- **基础概率论与统计**（如 CS 109）：掌握高斯分布、期望、方差与最大似然等概念。
- **机器学习基础**（如 CS221 / CS229 / CS230 / CS124 / CS224N）：理解反向传播、优化与泛化基础。

> **选课自检**：如果你渴望彻彻底底弄清大语言模型的每一个底层齿轮、锻炼“研究工程师（Research Engineer）”的肌肉，这门课正是为你设计的；如果你本学期急需集中精力推进自己的科研项目、只想泛泛了解最新应用（如 RAG），或仅仅希望在特定业务领域调优效果（此时直接提示或微调现有模型更高效），则应谨慎评估时间投入。

---

## 二、课程核心哲学：在构建中理解与苦涩教训

### 1. 研究者与底层技术的“脱节”与有漏洞的抽象

过去十年间，自然语言处理与 AI 研究者的工作界面发生了剧烈上移：
- **2016 年**：研究者从零编写并训练自己的神经网络模型；
- **2018 年**：研究者下载预训练模型（如 BERT）并在下游任务上微调；
- **2026 年**：许多研究者主要通过提示词（Prompt）或搭建 Agent 脚手架来调用闭源 API（如 GPT / Claude / Gemini）。

抽象层级的提升固然极大提高了应用开发效率，但大语言模型领域与成熟的编程语言或操作系统不同——**这里的抽象是严重“漏水”的（Leaky Abstractions）**。依然有大量基础科学问题需要我们“撕开整个技术栈（tear up the stack）”，直面显存带宽、算子融合、数值稳定性、数据配比与损失预测的本质。**只有通过亲手构建（Understanding via Building），才能获得推进基础研究的完整理解力。**

### 2. 前沿模型的工业化壁垒与可迁移的知识边界

然而，教学面临一个现实难题：当今前沿模型（Frontier Models）的训练门槛极高，且核心技术细节往往不对外公开：
- 2023 年 GPT-4 据报道训练成本高达约 1 亿美元，且其技术报告对模型架构、参数规模、硬件算力与数据构建细节均未披露；
- 2025 年 xAI 为训练 Grok 构建了高达 23 万张 GPU 的超大规模集群。

在课堂预算下，我们只能训练规模远小于前沿系统的模型（例如 $< 1\text{B}$ 参数）。但小模型上的行为往往无法直接等价于超大模型——例如随模型规模扩大，**Attention 与 MLP 在总计算量（FLOPs）中的占比会发生显著变化**，某些能力也会随算力跨越阈值而呈现“涌现（Emergence）”现象。

![随模型规模变化，Attention 与 MLP 在总 FLOPs 中所占比例的演进趋势](/assets/images/roller-flops.png)

因此，CS336 将知识拆解为三类，并明确指出哪些能够真正迁移到万亿参数级别的前沿系统：
1. **Mechanics（底层机制，可迁移）**：事物究竟如何运转——例如 Transformer 的张量流、BPE 算法、Triton 分块计算与 3D 并行通信原语。
2. **Mindset（工程心智，可迁移）**：压榨硬件最后一点利用率、尊重内存墙（Memory Wall）、以科学实验和缩放定律（Scaling Laws）驱动决策的工程纪律。
3. **Intuitions（经验直觉，部分不可迁移）**：哪些模型超参或数据配方能取得更好精度——许多设计选择甚至尚未形成完备理论（如 Noam Shazeer 提出 SwiGLU 时调侃的“神圣恩赐 / divine benevolence”），且小尺度直觉在超大尺度下可能失效。

### 3. 苦涩教训（The Bitter Lesson）的精确公式

对 Rich Sutton《苦涩的教训》存在一种常见误读，认为“只要堆算力规模就够了，算法和系统不再重要”。CS336 给出的精确工程诠释恰恰相反：**真正重要的是“能够随规模有效扩展的算法（algorithms that scale）”**。其核心关系可写为：

$$\text{accuracy} = \text{efficiency} \times \text{resources}$$

**规模越大，效率（Efficiency）反而越重要**——在十万卡集群上浪费 50% 的算力或训练低质量语料，意味着数千万美元的直接损失。已有实证研究（Hernandez & Brown, 2020）表明，2012 至 2019 年间 ImageNet 上的算法效率提升了 $44\times$。贯穿 CS336 全课程的主线问题只有一个：**在给定的计算（Compute）与数据（Data）资源预算下，如何最大化效率，构建出最好的模型？**

---

## 三、Spring 2026 核心演进与前沿覆盖

相比 2024 与 2025 届课程，2026 春季版保持“从零构建”的核心硬核传统，同时围绕工业界与学术界在 2025–2026 年的重大范式跃迁进行了全面升级，重点聚焦“高性价比核心概念，避免见树不见林”：

1. **硬件语境升级至 Blackwell 时代（DGX B200 / GB200 NVL72 / Modal）**：
   - 作业与榜单算力平台全面接入 NVIDIA **B200**（单卡 2.25 PFLOP/s BF16 稠密算力、192 GB HBM3e、8 TB/s 显存带宽、1.8 TB/s NVLink 5.0），并在分布式并行章节深入剖析 **DGX B200** 与 **GB200 / GB300 NVL72**（8 GPU/Tray × 9 Trays/Rack = 72 GPU 全互联单一 NVLink 域）及 RoCE/InfiniBand 集群拓扑。
   - 课堂与自学者通过 **Modal** 平台衔接本地开发与云端集群：先在本地 CPU 上跑通全部单元测试保证逻辑正确性，再提交至云端 B200 开展 Nsight 剖析、Triton 内核基准测试与 Assignment 1 45 分钟单卡 B200 困惑度（Perplexity）榜单冲刺。
2. **开源前沿架构全景（DeepSeek-V3 / V4 与混合序列建模）**：
   - 系统讲授由 **DeepSeek-V3 / V3.2 / R1 / DeepSeek-V4**、Qwen-3、Kimi-K2.5、GLM-5、Nemotron-3 与 Olmo-3 引领的现代开源大模型配方：包括 **MLA（多头潜在注意力）**、**DSA（DeepSeek 稀疏注意力 / 百万级上下文）**、**无辅助损失（Aux-free）MoE 负载均衡**、**MTP（多 Token 预测）**，以及线性注意力与状态空间模型（**Mamba-2 / Gated DeltaNet / Mamba-3**）、**Muon / SOAP** 新型优化器与 **WSD** 退火调度。
3. **从聊天机器人到自主智能体与可验证推理（RLVR / GRPO）**：
   - 课程第 1 讲即点明语言模型角色的四年演进：2018 BERT（微调对象）→ 2020 GPT-3（提示对象）→ 2022 ChatGPT（对话对象）→ **2026 Agents（自主执行工具调用与多步规划的智能体）**。
   - 后训练单元深度拆解 **RLVR（可验证奖励强化学习）** 与 **GRPO（组相对策略优化）**，剖析去 Critic 化的组内优势归一化以及高吞吐异步 Rollout 推理-训练协同系统（Assignment 5 核心实战）。
4. **新一代前沿评测基准与多模态基础模型**：
   - 评测章节（L12）引入 2025–2026 最新基准：**ARC-AGI-3**（2026 年 3 月发布的交互式纯推理环境）、**Terminal-Bench 2.0**（89 项真实终端命令行任务）、**SWE-rebench / SWE-bench**、**CyBench**（CTF 攻防）、**HLE（Humanity's Last Exam）**，以及基于序列可交换性（Exchangeability）的数据污染统计学检验。
   - 多模态章节（L17）全面梳理从双塔对比学习（CLIP / SigLIP）、视觉语言连接（LLaVA / AnyRes 动态分辨率 / Qwen-VL M-RoPE 三维旋转位置编码）到原生多模态统一建模（Chameleon 离散图像词表与 Omni 架构）的技术脉络。
5. **AI 编程助手规范（`AGENTS.md`）与特邀嘉宾前沿分享**：
   - 面对强力 Coding Agent 普及的新常态，CS336 Spring 2026 在各作业仓库中正式引入 **`AGENTS.md`**（及 `CLAUDE.md`）：允许学生使用 AI 解释底层报错、梳理概念或通过苏格拉底式对话定位 Bug，但**严禁 AI 直接编写 Python/伪代码或补全作业 TODO**，同时强烈建议在 IDE 中关闭自动代码补全（如 Cursor Tab / Copilot）。
   - 期末特邀两场重量级嘉宾讲座：**Lecture 18（6 月 1 日）Daniel Selsam** 与 **Lecture 19（6 月 3 日）Dan Fu**，分享前沿推理与高速系统一线实战经验。

---

## 四、技术栈全景与 GPU 硬件算力参考

CS336 的 17 讲核心内容与 5 大作业构成一条自底向上、严密咬合的 LLM 系统工程链路：

![Transformer 经典与现代演化架构总览](/assets/images/transformer-architecture.png)

![现代数据中心 8 卡 GPU 节点内部互联（NVLink / NVSwitch）与跨节点拓扑总览](/assets/images/gpu-node-overview.png)

下表汇总课程讲义（`lecture_01.py`、`lecture_02.py`、`lecture_05.pdf`、`lecture_07.py`）中反复使用的 NVIDIA 三代主力数据中心 GPU 硬件规格（均为单卡非稀疏 / 稠密 Tensor Core 峰值，用于 FLOPs、MFU 与 Roofline 算术强度核算）：

| 硬件型号 | 架构代际 | FP32 算力 | BF16 / FP16 算力（稠密） | 稀疏峰值（2:4） | HBM 容量与带宽 | 关键互联与硬件特征 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA A100 (SXM4)** | Ampere | 19.5 TFLOP/s | **312 TFLOP/s** | 624 TFLOP/s | 80 GB · ~2.0 TB/s | 108 个 SM，支持 TF32 / BF16 Tensor Core |
| **NVIDIA H100 (SXM5)** | Hopper | 67.5 TFLOP/s | **989.5 TFLOP/s** | 1,979 TFLOP/s | 80 GB HBM3 · **3.35 TB/s** | 原生支持 FP8（E4M3 / E5M2）与 TMA 异步搬运 |
| **NVIDIA B200** | Blackwell | 75.0 TFLOP/s | **2,250 TFLOP/s (2.25 PFLOP/s)** | 4,500 TFLOP/s | 192 GB HBM3e · **8.0 TB/s** | NVLink 5.0 达 **1.8 TB/s**；GB200/GB300 NVL72 支持 72 卡单域全互联 |

### 2026 春季云端 B200 单卡算力公开参考价（自学者指南）

若校外自学者希望复现课程训练实验（如 A1 榜单、A2 核函数剖析、A4/A5 实验），官方于 2026 年 3 月 28 日统计了主流云厂商单卡 B200 按小时公开定价（建议先在本地 CPU 上验证逻辑正确性，再租用 GPU 跑全量训练与基准测试）：

| 云算力平台 | 单卡 B200 参考价格 | 备注 |
| :--- | :--- | :--- |
| **[Modal](https://modal.com/pricing)**（课程赞助商） | **\$6.25 / 小时** | 每月提供 \$30 免费额度；严格按实际算力计费，无闲置资源开销 |
| **[RunPod](https://www.runpod.io/pricing)** | **\$4.99 / 小时** | 按需容器实例 |
| **[Nebius](https://nebius.com/prices)** | **\$5.50 / 小时** | 抢占式实例（Preemptible）低至 **\$3.05 / 小时** |
| **[Lambda Labs](https://lambda.ai/pricing)** | **\$6.69 / 小时** | 按需云端实例 |
| **[Together](https://www.together.ai/pricing#gpu-clusters)** | **\$7.49 / 小时** | 起租规模为 8 卡集群，长期承诺可享更低折扣 |

---

## 五、作业规范、评分政策与学术诚信

1. **作业形式与提交**：
   - 全学期共 **5 次大型工程作业**，全部通过 Gradescope 提交（截止前可无限次提交，以最后一次提交为准；不接受邮件提交）。
   - **迟交政策（Late Days）**：每位学生全学期共有 **6 天** 迟交额度（每使用 1 天延长 24 小时），**单次作业最多可使用 3 天**。
   - **成绩复议（Regrade）**：成绩公布后 3 天内可在 Gradescope 提交客观评分申诉。
2. **学术诚信与 AI 使用准则（Honor Code & `AGENTS.md`）**：
   - 允许组建学习小组讨论高层次思路（提交时必须在作业顶部署名小组成员姓名），但所有代码必须由本人独立理解并完成。
   - **严格禁止**查阅互联网上已有的第三方参考实现（作业文档与单元测试完全自包含）。
   - **AI 助手边界**：可使用大语言模型解答概念问题或低层语法疑问，但必须遵守课程 `AGENTS.md` 规范——将其定位为教学辅助而非解题代写工具，禁止让 AI 直接生成核心算法实现，并建议关闭 IDE 的 AI 自动补全功能。

---

## 六、2026 春季学期完整课程表与作业索引（19 讲 + 5 大作业）

下表列出 Stanford CS336 Spring 2026 全部 19 次课程日程与 5 次官方作业的发布/截止节点。点击中文站内链接可直接阅读对应**完整讲义版**逐讲正文与代码/规范全解：

| 讲次 | 日期 | 课程主题与主讲人 | 站内完整讲义 / 原版资料 | 作业发布与截止节点（含作业精解链接） |
| :--- | :--- | :--- | :--- | :--- |
| **L01** | 3 月 30 日（周一） | 课程动机、LLM 生态全景与字节级 BPE 分词 `[Percy]` | [L01 课程动机与 BPE 分词](lec01-overview-tokenization/)（`lecture_01.py`） | **[Assignment 1 发布](asst1-basics/)**：Basics（BPE、Transformer 与 B200 榜单） |
| **L02** | 4 月 1 日（周三） | PyTorch（`einops`）与资源核算：FLOPs、显存与算术强度 `[Percy]` | [L02 PyTorch 与资源核算](lec02-pytorch-accounting/)（`lecture_02.py`） | — |
| **L03** | 4 月 6 日（周一） | Transformer 现代架构设计与超参数经验规律 `[Tatsu]` | [L03 Transformer 现代架构](lec03-architectures/)（`lecture_03.pdf`） | — |
| **L04** | 4 月 8 日（周三） | 注意力机制变体、状态空间模型与稀疏 MoE `[Tatsu]` | [L04 注意力变体与 MoE](lec04-attention-moe/)（`lecture_04.pdf`） | — |
| **L05** | 4 月 13 日（周一） | GPU 与 TPU 硬件微架构、Roofline 与存储层次 `[Tatsu]` | [L05 GPU 与 TPU 微架构](lec05-gpus-tpus/)（`lecture_05.pdf`） | — |
| **L06** | 4 月 15 日（周三） | GPU 性能剖析（Nsight）与 Triton 融合核函数实战 `[Percy]` | [L06 Profiling 与 Triton 核](lec06-kernels-triton/)（`lecture_06.py`） | **Assignment 1 截止** · **[Assignment 2 发布](asst2-systems/)**：Systems（FA-2 与分布式训练） |
| **L07** | 4 月 20 日（周一） | 多机多卡集合通信与数据并行（DDP / ZeRO / FSDP） `[Percy]` | [L07 集合通信与 DDP/ZeRO](lec07-parallelism-collectives/)（`lecture_07.py`） | — |
| **L08** | 4 月 22 日（周三） | 张量并行、流水线并行（1F1B）与 3D/ND 集群扩展 `[Tatsu]` | [L08 张量/流水线 3D 并行](lec08-parallelism-3d/)（`lecture_08.pdf`） | — |
| **L09** | 4 月 27 日（周一） | Scaling Laws 基础、Kaplan vs Chinchilla 与 IsoFLOP `[Tatsu]` | [L09 Scaling Laws 与 IsoFLOP](lec09-scaling-laws-isoflop/)（`lecture_09.pdf`） | — |
| **L10** | 4 月 29 日（周三） | 大语言模型推理系统、KV Cache 与解码加速 `[Percy]` | [L10 LLM 推理系统](lec10-inference/)（`lecture_10.py`） | **Assignment 2 截止** · **[Assignment 3 发布](asst3-scaling/)**：Scaling（Chinchilla 缩放定律拟合） |
| **L11** | 5 月 4 日（周一） | $\mu$P 最大更新参数化、超参跨尺度迁移与缩放实战 `[Tatsu]` | [L11 $\mu$P 迁移与缩放工程实践](lec11-scaling-laws-mup/)（`lecture_11.pdf`） | — |
| **L12** | 5 月 6 日（周三） | 大模型评测体系、基准前沿与数据污染检验 `[Percy]` | [L12 大模型评估体系](lec12-evaluation/)（`lecture_12.py`） | **Assignment 3 截止** · **[Assignment 4 发布](asst4-data/)**：Data（WARC 清洗与 MinHash 去重） |
| **L13** | 5 月 11 日（周一） | 预训练数据生态演进与多领域数据集构建 `[Percy]` | [L13 预训练数据来源](lec13-data-sources/)（`lecture_13.py`） | — |
| **L14** | 5 月 13 日（周三） | 数据清洗过滤、MinHash 去重、配比与合成数据 `[Percy]` | [L14 数据清洗、去重与合成](lec14-data-processing/)（`lecture_14.py`） | — |
| **L15** | 5 月 18 日（周一） | Mid-training、监督微调（SFT）与偏好对齐（RLHF / DPO） `[Tatsu]` | [L15 中训练、SFT 与 RLHF/DPO](lec15-post-training-sft-rlhf/)（`lecture_15.pdf`） | — |
| **L16** | 5 月 20 日（周三） | 可验证奖励强化学习（RLVR）与 GRPO 系统工程 `[Tatsu]` | [L16 RLVR 推理强化学习 (GRPO)](lec16-rlvr-grpo/)（`lecture_16.pdf`） | **Assignment 4 截止** · **[Assignment 5 发布](asst5-alignment/)**：Alignment & RL（数学 GRPO + 可选安全 DPO） |
| — | 5 月 25 日（周一） | *阵亡将士纪念日停课（No class · Memorial Day）* | — | — |
| **L17** | 5 月 27 日（周三） | 多模态基础模型（CLIP、LLaVA、Qwen-VL 与 Chameleon） `[Percy]` | [L17 多模态基础模型](lec17-multimodality/)（`lecture_17.py`） | — |
| **L18** | 6 月 1 日（周一） | 特邀嘉宾讲座：`Daniel Selsam`（Guest Lecture） | 课堂现场特邀报告（无独立讲义文件） | — |
| **L19** | 6 月 3 日（周三） | 特邀嘉宾讲座：`Dan Fu`（Guest Lecture） | 课堂现场特邀报告（无独立讲义文件） | **Assignment 5 截止** |

### 官方五大工程作业速览

- **[Assignment 1: Basics](asst1-basics/)**（47 页官方规范）：从零实现 Byte-level BPE 分词器、RoPE/SwiGLU Transformer、交叉熵损失、AdamW 优化器与完整训练循环，并在 TinyStories 与 OpenWebText 上训练（含单卡 B200 45 分钟极限困惑度榜单）。
- **[Assignment 2: Systems](asst2-systems/)**（48 页官方规范）：基于 NVTX 与 Nsight Systems 进行 GPU 瓶颈剖析，手写 Triton 版 FlashAttention-2 前向/反向核函数，并实现内存高效的分布式数据并行（DDP）与优化器状态切分（ZeRO-1）。
- **[Assignment 3: Scaling](asst3-scaling/)**（8 页官方规范）：深入剖析 Transformer 各组件消融规律，在有限 FLOPs 预算下调用官方训练 API 采样 IsoFLOP 曲线，拟合 Chinchilla 幂律参数并提交更大算力尺度下的最优超参与损失预测。
- **[Assignment 4: Data](asst4-data/)**（16 页官方规范）：面向 Common Crawl 原始 WARC/WET 数据构建完整预训练数据流水线，包含 HTML 正文抽取、FastText 质量分类、NSFW/毒性过滤、精确去重与 MinHash LSH 近似去重。
- **[Assignment 5: Alignment and Reasoning RL](asst5-alignment/)**（39 页主规范 + 18 页 Safety 增补）：基于 MATH/GSM8K 数学推理验证器实现 SFT、Expert Iteration 与 GRPO 策略优化管线；可选 Part 2 进一步实现基于人类偏好数据的安全 DPO 对齐。
