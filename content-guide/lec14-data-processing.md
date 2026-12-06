本讲（*Data II*，Percy Liang，对应 `lecture_14.py`）承接 [Lecture 13 预训练数据来源](../lec13-data-sources/)，从“原始语料从哪里来（在线服务 $\to$ 归档转储 $\to$ 处理后数据集，以及服务条款、开源许可证与合理使用边界）”转向核心工程问题：**如何将百亿级原始多源归档加工为高信噪比、无冗余、尺度对齐的预训练与后训练语料**。

在 CS336 技术栈中，本讲系统拆解预训练数据流水线的四大算子——**格式转换（Transformation）**、**模型过滤（Filtering）**、**大规模去重（Deduplication）**与**多源配比（Data Mixing）**——并延伸至中训练（Mid-training）与监督微调（SFT）阶段的**合成数据与智能体轨迹工程**；所有核心算子均在 [Assignment 4](../asst4-data/) 中以可运行的 WARC 清洗、FastText 分类与 MinHash LSH 去重代码落地，向下直接决定 [Lecture 15 中训练与对齐](../lec15-post-training-sft-rlhf/) 的基座能力上限。

<div class="intuition-box">

<div class="box-label">本讲系统坐标与四大工程支柱（lecture_14.py）</div>

面对 $N \sim 10^{10}$ 篇网页文档与 $D \sim 10^{13}\text{–}10^{14}$ Token 的原始语料池，数据处理流水线必须同时求解两类底层约束：**信噪比约束**（剔除导航模板、SEO 垃圾、重复商品页与有害文本，防止算力浪费在低信息密度 Token 上）与**可扩展性约束**（单文档算子必须维持 CPU 级高吞吐，跨文档算子必须将朴素 $O(N^2)$ 两两比对降维至近似线性 $O(N)$ 时间与可控内存）。

1. **原始格式转换**：从二维 DOM 树、截断 PDF 与代码仓库目录树中最小损耗时线性化提取正文（`trafilatura` / `resiliparse` / `FinePDFs` + VLM OCR）；
2. **模型过滤与吞吐经济学**：用极少量目标数据 $T$ 指导全量原始数据 $R$ 的高速筛选（KenLM / fastText / DSIR / 蒸馏分类器），揭示 70B LLM 直接打标的百万卡时算力墙与尺度依赖阈值规律；
3. **精确与近似去重**：从非密码学哈希、MapReduce 精确去重、**布隆过滤器**容量最优微积分证明，到 **MinHash 无偏估计**、**LSH S 曲线相变数学**与分布式两阶段连通分量架构；
4. **尺度感知数据配比与合成轨迹**：量化多源 Epoch 过拟合陷阱，推导 **UniMax** 轮次硬上限与 **Simulated Epoching** 缩放不变性，并剖析 **OpenThoughts**、**SWE-smith**、**SWE-rebench** 与 **SWE-Zero** 的后训练合成数据范式。

</div>

```text
[L13 原始多源归档: Common Crawl WARC / arXiv PDF / GitHub Archive]
        │
        ▼ (1) Transformation: 规则抽取 (trafilatura / resiliparse / jusText) & VLM OCR (RolmOCR / Docling)
        │     核心目标: 剥离 HTML 模板噪点、重抓截断 PDF、最小化线性化结构损耗
        ▼
[原始文本流 R (~240T tokens)]
        │
        ▼ (2) Filtering: KenLM / fastText / DSIR / 蒸馏编码器  ◄── 少量高质量目标分布 T (10^5~10^6 样本)
        │     核心目标: 语种识别 + 质量打分 + 毒性过滤；绕开 70B LLM 打标的百万级 GPU 小时算力墙
        ▼
[高质量候选集 T' (~3.8T–15T tokens)]
        │
        ▼ (3) Deduplication: MapReduce 哈希 / Bloom Filter (精确) + MinHash LSH + Union-Find (近似)
        │     核心目标: O(N^2) -> O(N) 线性降维；提升训练效率、抑制逐字背诵与版权/隐私泄露
        ▼
[去重后多领域语料池 (Web / Wiki / Code / Math / Books)]
        │
        ▼ (4) Data Mixing: UniMax 轮次上限 + RegMix / OLMix 回归代理 + Simulated Epoching
        │     核心目标: 对齐小尺度搜索与大尺度训练的 Epoch 压力，避免稀缺高质量源过拟合
        ▼
[预训练 / 退火混合流]  ──►  (5) Post-training Synthetic: OpenThoughts / SWE-smith / SWE-rebench / SWE-Zero
```

---

## 1. 原始数据格式转换（Transformation）

互联网与学术归档中的原始数据几乎从不以干净纯文本的形式交付，而是封装在 **HTML 网页**、**PDF 文档**（如 arXiv 与网页挂件）或**多级目录结构**（如 GitHub 代码仓库）中。格式转换的核心矛盾在于：**所有转换都是有损线性化（Inherently Lossy Linearization）**——将二维视觉排版或树状 DOM 压平为一维字符序列时，必然丢失部分层级、表格对齐与图文对应关系。

### 1.1 HTML 到纯文本抽取

HTML 抽取是预训练管线吞吐压力最大的首道工序，核心任务是剥离导航栏、侧边栏、页脚、广告与脚本等**样板噪声（boilerplate）**，仅保留主体正文，并妥善处置嵌入的图像、表格与数学公式。

- **主流基于规则的抽取工具**：`trafilatura`、`resiliparse`、`jusText`、`lynx` 等（[Assignment 4](../asst4-data/) 采用 `FastWARC` + `resiliparse`，并结合 UTF-8 快速路径与编码回退机制处理畸形网页）。
- **抽取质量直接决定下游模型上限**：[DataComp-LM (DCLM, 2024)](https://arxiv.org/abs/2406.11794) 对比了直接使用 Common Crawl 官方预抽取的 WET 文本与从原始 WARC HTML 重新运行现代抽取器的训练结果，证实更干净的正文提取无需任何额外模型算力即可稳定换取下游基准分数提升。

![DCLM 中不同 HTML 文本抽取器（WET、trafilatura、resiliparse 等）对下游模型性能的影响](/assets/images/dclm-wet.png)

### 1.2 PDF 解析：FinePDFs 大规模管线

针对网页与文献中大量存在的 PDF 文件，[FinePDFs（HuggingFaceFW）](https://huggingface.co/spaces/HuggingFaceFW/FinePDFsBlog) 给出了一套面向 Common Crawl 规模的端到端 PDF 处理范式：

![FinePDFs 数据管线与 PDF 处理流程概览](https://huggingfacefw-finepdfsblog.hf.space/_astro/pdf-description.Cb49jXc6_Z17eX4E.webp)

| 处理阶段 | 工程痛点 | FinePDFs 核心解法与残留局限 |
| :--- | :--- | :--- |
| **原始获取与重抓** | Common Crawl 对单个 HTTP 响应有字节截断上限，而 PDF 体积常远超该上限 | 识别 Common Crawl 中被截断的 PDF 记录，针对源 URL 执行**定向重抓取**（recrawl）以恢复完整文件 |
| **文本与公式解析** | 传统 PDF 文本抽取器在双栏排版、扫描件与复杂数学公式上极易乱序或乱码 | 采用基于视觉语言模型（VLM）的 OCR（如 **RolmOCR**）或文档解析框架 **Docling**，并进行推理吞吐加速优化 |
| **清洗与结构局限** | 解析输出仍夹杂页眉页脚、参考文献碎片与 OCR 伪影 | 叠加大量启发式清理与过滤规则；但即便如此，大量原始版面布局（layout）与跨页视觉信息依然不可避免地丢失 |

---

## 2. 基于模型的数据过滤（Filtering）

### 2.1 通用抽象框架与设计准则

过滤算子的数学抽象极其统一：给定少量高质量的**目标数据 $T$**（用于刻画“好数据长什么样”）和海量的**原始数据 $R$**，从 $R$ 中筛选出与 $T$ 分布相近的子集 $T' \subseteq R$。

![原始数据 R 与目标数据 T 的筛选范式示意图：从海量低质原始分布中检索与目标高质量分布相似的子集 T'](/assets/images/raw-target-schema.png)

这一统一原语直接覆盖三大高频应用：
1. **语种识别（Language Identification）**：区分目标语言（如英文）与其他语言或乱码；
2. **质量过滤（Quality Filtering）**：分离高信息密度文本与 SEO 农场、导航碎片、机器翻译废话；
3. **毒性过滤（Toxicity Filtering）**：剔除仇恨言论、色情、侮辱与威胁等有害内容。

任何实用的过滤算法必须同时满足两条硬约束（Desiderata）：
- **强泛化性（Generalization）**：筛选出的 $T'$ 应在风格与信息密度上对齐 $T$，但内容必须显著超越并不同于 $T$（$T' \neq T$），不能退化为对目标集的死板表面匹配；
- **极致吞吐（Extreme Speed）**：打分算子必须全量扫过数十万亿至数百万亿 Token 的原始池 $R$，任何重型推理在经济上都不可行。

参照数据选择综述（[arXiv:2402.16827](https://arxiv.org/abs/2402.16827)），通用两步框架写作：
1. **拟合打分函数**：基于 $R$ 与 $T$ 估计统计或判别模型，导出单文档打分函数 $\text{score}(x)$；
2. **阈值筛选**：依据 $\text{score}(x) \ge \tau$（确定性截断或按概率随机保留）过滤 $R$。

<div class="formula-card">

<div class="box-label">数学统一 · 生成式 KenLM、判别式 fastText 与重要性重采样 DSIR 的贝叶斯等价性</div>

三类主流轻量打分器表面形式不同，在概率视角下共享同一核心量——**目标分布与原始分布的似然比**：

1. **生成式 $n$-gram 模型（KenLM）**：直接在目标集 $T$ 上拟合 Kneser-Ney 平滑语言模型，以序列概率或困惑度打分：
   $$\text{score}_{\text{KenLM}}(x) = p_T(x) \quad \Longleftrightarrow \quad \text{PPL}_T(x) = p_T(x)^{-1/|x|} = \exp\left(-\frac{1}{|x|}\sum_{t=1}^{|x|}\ln p_T(x_t \mid x_{<t})\right)$$
   局限在于纯 $p_T(x)$ 会偏好极短或高频常见词句（高绝对概率），而未显式扣除原始分布 $p_R(x)$ 的背景先验。

2. **二分类判别器（fastText / 线性分类器）**：构造平衡正负样本（先验 $\pi_T = \pi_R = \frac{1}{2}$），训练分类器估计后验概率 $\text{score}_{\text{cls}}(x) = p(y=T \mid x)$。由贝叶斯定理展开：
   $$p(y=T \mid x) = \frac{\pi_T p_T(x)}{\pi_T p_T(x) + \pi_R p_R(x)} = \frac{1}{1 + \frac{\pi_R}{\pi_T} \cdot \frac{p_R(x)}{p_T(x)}} = \sigma\left(\ln\frac{p_T(x)}{p_R(x)} + \ln\frac{\pi_T}{\pi_R}\right)$$
   当且仅当 $\pi_T = \pi_R$ 时，分类器对数几率（logit）**严格等于对数似然比** $\ln \frac{p_T(x)}{p_R(x)}$；因此单调阈值 $\text{score}_{\text{cls}}(x) \ge \tau$ 等价于似然比检验！

3. **重要性重采样（DSIR, Data Selection via Importance Resampling）**：在 $n$-gram 哈希特征空间 $z(x)$ 上分别用封闭形式估计 $\hat{p}_T(z)$ 与 $\hat{p}_R(z)$，直接计算重要性权重 $w(x) = \frac{\hat{p}_T(z(x))}{\hat{p}_R(z(x))}$ 并按 $q(x) \propto w(x)$ 无放回采样，天然保留目标分布 $T$ 的支撑覆盖度而不易被少数最高分模板垄断。

</div>

### 2.2 吞吐经济学：为什么不能直接用 70B LLM 给 15T Tokens 打分？

在工程路线演进上，早期知名数据集（**C4、Gopher、RefinedWeb、FineWeb、Dolma**）刻意避开模型过滤，仅用启发式规则以防止引入隐性分布偏置；而现代流水线（**GPT-3、LLaMA、phi-1、DCLM、FineWeb-Edu、Nemotron-CC**）已全面转向**基于模型的过滤**。其最关键的系统设计决策是：**必须把大模型的语义判别力蒸馏到轻量分类器上，绝不直接用重型 LLM 全量扫库**。

假设需对 $D = 15\text{T}$ tokens（约 $1.5\times 10^{10} \sim 2\times 10^{10}$ 篇文档）执行单遍前向质量打分（仅 Prefill，每 Token 前向计算量约 $2N$ FLOPs，参见 [Lecture 2 资源核算](../lec02-pytorch-accounting/)）：

- **直接运行 70B LLM 打分**：
  $$C_{\text{score}} = 2 N D = 2 \times (70 \times 10^9) \times (15 \times 10^{12}) = 2.1 \times 10^{24}\text{ FLOPs}$$
  在单张 H100（BF16 峰值 $989\text{ TFLOPS}$，按高利用率 $45\%$ MFU 折算有效算力 $445\text{ TFLOPS}$）上：
  $$T_{\text{H100}} = \frac{2.1 \times 10^{24}}{4.45 \times 10^{14} \times 3600} \approx 1.31 \times 10^6\text{ GPU-hours}$$
  仅数据打标就吞噬 **131 万 H100 卡时**（按 \$2/卡时计超 **260 万美元**），几乎等同于从零训练一个中型基座模型本身的全部算力！
- **两阶段蒸馏范式（phi-1 / DCLM / FineWeb-Edu 标准路线）**：
  1. 仅抽取 $10^5 \sim 10^6$ 篇种子文档，用 GPT-4 或强开源模型（如 Nemotron-340B）标注教育价值/质量分数（成本百至千美元级）；
  2. 将标签蒸馏至 CPU 级 `fastText`（单核每秒处理数十万词）、`KenLM` 查表模型或小型 Encoder / Random Forest；
  3. 用多核 CPU 集群在数小时内、百美元量级成本下扫完全部 $15\text{T}\text{–}240\text{T}$ tokens。

使用下方资源账本组件直观核验 70B 参数规模扫过 15T tokens 所需的算力与集群时长：

<div class="interactive-widget" data-widget="cs336-accounting"></div>

> **动手观察建议**：将参数量 $N$ 拉至 `70 B`、Token 量 $D$ 拉至 `15.0 T`、H100 卡数设为 `1024 卡`。组件给出的总计算量为完整训练（前向 + 反向，$6ND = 6.3\times 10^{24}$ FLOPs）；将预计训练时长**除以 3** 即对应仅前向打分（$2ND = 2.1\times 10^{24}$ FLOPs）的耗时——即便独占 1,024 张 H100 也要连续跑超过 53 天！再将 $N$ 降至轻量模型量级对比算力差距。

### 2.3 六大经典过滤管线全景拆解

`lecture_14.py` 逐一剖析了工业界与学术界最具代表性的六套过滤配方：

| 管线 / 项目 | 目标场景 | 正样本 $T$ / 负样本 $R$ 构造 | 打分模型与决策规则 | 核心实证结果与工程特征 |
| :--- | :--- | :--- | :--- | :--- |
| **fastText LID + Dolma** | 语种识别 | 正负多语种来自 Wikipedia、Tatoeba（翻译句库）、SETimes（东南欧新闻） | 开箱即用 `fastText`（支持 **176 种语言**）；Dolma 保留 $p(\text{English}) \ge 0.5$ | CPU 极速推理；需注意短文本与代码混合页的置信度校准 |
| **OpenMathText** ([2310.06786](https://arxiv.org/pdf/2310.06786)) | 数学语料挖掘 | Common Crawl 经规则初筛；ProofPile 训练 KenLM；数学写作正负集训练 fastText | 三级级联：含 LaTeX 等规则 $\to$ KenLM $\text{PPL} < 15000$ $\to$ fastText 分档阈值（规则命中 $0.17$，未命中 $0.8$） | 产出 **14.7B tokens**；在此语料上训练的 **1.4B** 模型超越 **20× 数据量**基线 |
| **GPT-3** ([2005.14165](https://arxiv.org/pdf/2005.14165) App. A) | 通用网页质量 | 正：`{Wikipedia, WebText2, Books1, Books2}`；负：Common Crawl | Apache Spark Tokenizer 词特征 + 线性分类器；**Pareto 随机保留** `np.random.pareto(9) > 1 - score` | 避免硬截断造成分布塌缩，为低分长尾保留平滑采样概率 |
| **LLaMA / RedPajama** ([2302.13971](https://arxiv.org/pdf/2302.13971)) | 通用网页质量 | 正：**被 Wikipedia 词条引用的外部网页**；负：Common Crawl 随机抽样 | 线性分类器，保留预测为正例的文档 | 用人工审核的百科外链图谱替代纯维基正文，显著拓宽风格覆盖面 |
| **phi-1** ([2306.11644](https://arxiv.org/pdf/2306.11644)) | 教科书级代码 | $R$：The Stack Python 子集；$T$：GPT-4 评估 100K 样本的“基础编程教学价值” | 预训练 CodeGen 输出嵌入 + **Random Forest** 分类器，筛选全量 $R$ | 1.3B LM 在 HumanEval 上由 **12.19%**（96K 步）跃升至 **17.68%**（仅 36K 步） |
| **Dolma Toxicity** ([2402.00159](https://arxiv.org/abs/2402.00159)) | 有害内容过滤 | 2018 Jigsaw Toxic Comments（Wikipedia 讨论页评论，6 类标注） | 基于 `{toxic, severe_toxic, obscene, threat, insult, identity_hate}` 训练 fastText bigram 分类器 | 吞吐极高；生产中需防范对医学、历史或少数方言讨论的误杀 |

> **补充参照（DCLM 过滤配方）**：衔接 [Lecture 13](../lec13-data-sources/)，DataComp-LM 以指令对话集 OpenHermes-2.5 与高质量问答社区 ELI5 作为 200K 正例、RefinedWeb 作为 200K 负例训练 `fastText` 分类器，从 240T tokens 的 DCLM-pool 中筛选出 3.8T tokens 的 DCLM-baseline，确立了现代高吞吐模型过滤的性能标杆。

#### 代码与数学细读：GPT-3 Pareto 随机保留与 phi-1 种子提示

GPT-3 在 Appendix A 中并未采用硬阈值 $\mathbb{I}[\text{score} \ge \tau]$，而是执行如下随机保留函数：

```python
import numpy as np

def keep_document(score: float) -> bool:
    return np.random.pareto(9) > 1 - score
```

<div class="formula-card">

<div class="box-label">展开推导 · GPT-3 Pareto 随机保留的精确保留概率曲线</div>

在 NumPy 中，`np.random.pareto(a)` 生成的是 **Lomax 分布**（Pareto Type II，支撑域 $X \in [0, \infty)$），其累积分布函数为 $F(x) = 1 - (1 + x)^{-a}$，生存函数（尾概率）为：

$$
P(X > x) = (1 + x)^{-a}, \qquad x \ge 0
$$

令 $a = 9$、文档分类得分 $s = \text{score} \in [0, 1]$，代入 $x = 1 - s \in [0, 1]$，立刻得到单篇文档被保留的精确概率：

$$
P(\text{keep} \mid s) = P\big(X > 1 - s\big) = \big(1 + (1 - s)\big)^{-9} = (2 - s)^{-9}
$$

逐点核算这条保留曲线的形态：
- **$s = 1.0$（满分高质文档）**：$P(\text{keep}) = 1^{-9} = \mathbf{100\%}$（全部保留）；
- **$s = 0.8$**：$P(\text{keep}) = 1.2^{-9} \approx \mathbf{19.4\%}$；
- **$s = 0.5$（中等质量文档）**：$P(\text{keep}) = 1.5^{-9} \approx \mathbf{2.60\%}$；
- **$s = 0.0$（最低分文档）**：$P(\text{keep}) = 2^{-9} = \frac{1}{512} \approx \mathbf{0.195\%}$。

**工程意义**：相比一刀切截断（会使语料完全坍缩到百科与教程风格、丧失口语、幽默与长尾事实），$(2-s)^{-9}$ 既将 $99.8\%$ 的底层垃圾剔除，又保留了光滑连续的长尾分布覆盖度。

</div>

而在 **phi-1** 中，原始语料 $R$ 是 The Stack 的 Python 子集，团队用固定提示词调用 GPT-4 给抽样的 100K 代码片段打标：
- 提示词：`"determine its educational value for a student whose goal is to learn basic coding concepts"`
- 再借助预训练 CodeGen 模型的嵌入特征训练随机森林（Random Forest）推广到全量 $R$，并与 GPT-3.5 / GPT-4 合成教科书共同训练 1.5B 小模型。仅纯过滤子集的消融就证明：1.3B 语言模型在 [HumanEval](https://huggingface.co/datasets/openai_humaneval) 上用 **37.5% 的训练步数**（36K vs 96K）将通过率从 **12.19%** 提升至 **17.68%**。

### 2.4 过滤阈值的尺度依赖效应（Scale-Dependent Thresholding）

![不同训练算力/数据规模下质量过滤阈值的尺度依赖效应曲线](/assets/images/data-filtering-scale.png)

如图 `data-filtering-scale.png` 所示，**不存在放之四海而皆准的单一最优过滤阈值**：
- **短程/中小预算训练**（例如训练 $100\text{B}\text{–}1\text{T}$ tokens）：应设置更严苛的过滤阈值（如 DCLM / FineWeb-Edu 剔除约 $90\%$ 网页），让有限的梯度更新步全部集中在最高信息密度样本上；
- **超长程/大预算训练**（例如 $15\text{T}\text{–}36\text{T}$ tokens）：严苛过滤会导致唯一可用高质量网页迅速耗尽，迫使模型多轮重复（Epoching）或多样性枯竭。此时必须**放宽阈值**以纳入更多中等质量但信息互补的文档（或借助强模型对低质网页做合成改写），用语料体量换取更高的最终缩放上限。

---

## 3. 大规模去重（Deduplication）

### 3.1 重复类型、危害与设计空间

网络抓取语料中的重复分为两类：
1. **精确重复（Exact Duplicates）**：字节级完全相同的副本，如镜像站（[Project Gutenberg Mirrors](https://www.gutenberg.org/MIRRORS.ALL)）、未修改的 GitHub Fork 仓库；
2. **近似重复（Near Duplicates）**：主体一致、仅相差少量 Token 的文档，典型来源包括：
   - 服务条款与开源许可证（如全网代码库反复出现的 [MIT License](https://opensource.org/license/mit)）；
   - 模板化、公式化批量生成文本（复制粘贴或模板引擎填充）；
   - 跨站搬运带来的细微空格、换行或标点差异。

![网页语料中模板化/公式化重复文本分布统计示例](https://d3i71xaburhd42.cloudfront.net/4566c0d22ebf3c31180066ab23b6c445aeec78d5/5-Table1-1.png)

一个极具警示性的实证案例：C4 语料中一段近乎无意义的电商商品描述竟重复出现了 **61,036 次**（原页面如 [Amazon 商品页示例](https://www.amazon.co.uk/suryagede-100-Graffiti-Gas-Mask/dp/B07CRHT3RG)）：

> *"by combining fantastic ideas, interesting arrangements, and follow the current trends in the field of that make you more inspired and give artistic touches. We'd be honored if you can apply some or all of these design in your wedding. believe me, brilliant ideas would be perfect if it can be applied in real and make the people around you amazed!"*

[Lee et al. (2021, arXiv:2107.06499)](https://arxiv.org/pdf/2107.06499) 系统验证了去重的双重收益：
- **更高训练效率**：剔除冗余 Token，以更少训练步数达到更低验证集困惑度；
- **抑制逐字背诵（Avoid Memorization）**：大幅降低模型在生成时逐字吐出训练原文的概率，直接缓解版权侵权与个人隐私泄露风险。

任何去重系统的设计空间由三个正交维度决定：
1. **粒度（Item）**：句子、段落、固定跨度（span）还是整篇文档？
2. **匹配准则（Match）**：字节精确相等、存在任意公共子片段，还是公共子片段占比达到阈值？
3. **处置动作（Action）**：整组全部删除，还是每组仅保留唯一一份（remove all but one）？

**核心算法瓶颈**：去重本质上是全集合两两比对，朴素复杂度为 $O(N^2)$。当 $N \sim 10^{10}$ 篇文档时，$N^2 \sim 10^{20}$ 次比对在物理上不可计算；必须借助**哈希（Hashing）**将复杂度压缩至**近似线性时间 $O(N)$**。

### 3.2 哈希函数选型与精确去重

哈希函数 $h$ 将变长文本映射为定长紧凑整数或字节串；当 $x \neq y$ 但 $h(x) = h(y)$ 时发生**哈希碰撞（Hash Collision）**。系统选型需在吞吐与抗碰撞性间权衡（参见 [Hashing Speed vs Uniqueness 讨论](https://softwareengineering.stackexchange.com/questions/49550/which-hashing-algorithm-is-best-for-uniqueness-and-speed)）：
- **密码学哈希（如 SHA-256）**：极强抗恶意碰撞能力，但计算开销大（用于区块链、完整性校验）；
- **非密码学哈希（如 DJB2、MurmurHash、CityHash）**：不防恶意碰撞攻击，但吞吐极高，是数据工程哈希表与去重索引的首选。

本讲采用 MurmurHash3（`mmh3`）演示 MapReduce 风格的精确去重：

```python
import itertools
import mmh3

h = mmh3.hash("hello")  # 示例输出: 613153351

# Item: 字符串 | Match: 精确匹配 | Action: 每组仅保留一份
items = ["Hello!", "hello", "hello there", "hello", "hi", "bye"]

# 按哈希值排序并分组（MapReduce Shuffle 范式，天然支持分布式横向扩展）
hash_items = itertools.groupby(sorted(items, key=mmh3.hash), key=mmh3.hash)
deduped_items = [next(group) for h, group in hash_items]
# 输出: ['hi', 'bye', 'hello', 'hello there', 'Hello!']
```

- **优缺点**：实现简洁、语义清晰、精确率极高，且天生适配 Spark / Ray 等 MapReduce 分布式执行；但对单字符扰动毫无鲁棒性（`"Hello!"` 与 `"hello"` 哈希完全不同）。
- **C4 局部精确去重陷阱**：[C4 (arXiv:1910.10683v4)](https://arxiv.org/pdf/1910.10683v4) 将 Item 定义为 **3 句连续跨度**（3-sentence spans）并做精确去重保留一份。讲义明确警告：**当文档中间的 3 句话因重复被直接挖掉后，残余正文会出现语义断层，破坏文档连贯性**（coherence）。

### 3.3 布隆过滤器（Bloom Filter）：容量与误判率最优化推导

在 [Dolma (2024)](https://arxiv.org/abs/2402.00159) 等百亿文档（$n = 10^{10}$）流式精确去重管线中，若将全量 256-bit（32 字节）SHA-256 指纹直接存入内存哈希表：仅哈希载荷就占 $320\text{ GB}$，叠加哈希表负载因子（$0.5\text{–}0.7$）与指针元数据后实际内存高达 **$500\text{ GB}\text{–}1\text{ TB}$**，无法常驻单机 DRAM。

**布隆过滤器**用长度为 $m$ 比特的位数组与 $k$ 个独立均匀哈希函数 $h_1, \dots, h_k : \mathcal{U} \to \{0, \dots, m-1\}$ 替代原始指纹存储，保证**零假阴性（False Negative $= 0$）**，仅引入可控的极小**假阳性率 $p$**（把未见过的新文档误判为重复并误删）。

<div class="formula-card">

<div class="box-label">完整微积分证明 · 最优哈希数 $k^*$、最小位宽 $m$ 与百亿文档 DRAM 核算</div>

1. **插入 $n$ 个不同元素后，某固定比特仍为 `0` 的概率**：
   单次置位未命中该比特的概率为 $1 - 1/m$；插入 $n$ 个元素共执行 $kn$ 次独立置位，故：
   $$P_0 = \left(1 - \frac{1}{m}\right)^{kn} = \left[\left(1 - \frac{1}{m}\right)^m\right]^{kn/m} \approx e^{-kn/m}$$

2. **假阳性率 $p$ 的闭式近似**：
   查询一个从未插入的新元素时，仅当其 $k$ 个映射比特**全部已被置为 `1`** 才发生误判：
   $$p(k) \approx \left(1 - P_0\right)^k \approx \left(1 - e^{-kn/m}\right)^k$$

3. **求解最优哈希函数个数 $k^*$**：
   记负载密度 $\alpha = n/m$，令 $q = e^{-k\alpha} \in (0, 1)$，则 $k = -\frac{\ln q}{\alpha}$。取自然对数得：
   $$\ln p(k) = k \ln(1 - e^{-k\alpha}) = -\frac{1}{\alpha}\ln(q)\ln(1-q)$$
   对 $q$ 求一阶导数并令其为零：
   $$\frac{d}{dq}\big[\ln(q)\ln(1-q)\big] = \frac{\ln(1-q)}{q} - \frac{\ln(q)}{1-q} = 0$$
   由于 $g(q) = \frac{\ln(1-q)}{q} - \frac{\ln(q)}{1-q}$ 在 $(0, 1)$ 上严格单调递减且满足 $g(1/2) = 0$，唯一极小值点位于 $q^* = \frac{1}{2}$！此时位数组**恰好一半为 `0`、一半为 `1`（信息熵最大化）**，反解得：
   $$e^{-k^* n / m} = \frac{1}{2} \implies k^* = \frac{m}{n}\ln 2 \approx 0.6931 \frac{m}{n}$$
   对应最小假阳性率为：
   $$p_{\min} = \left(1 - \frac{1}{2}\right)^{k^*} = 2^{-k^*} = 2^{-\frac{m}{n}\ln 2}$$

4. **给定目标误判率 $p$ 反解所需最小比特数 $m$**：
   对 $p_{\min} = 2^{-\frac{m}{n}\ln 2}$ 两边取自然对数：
   $$\ln p = -\frac{m}{n}(\ln 2)^2 \implies \frac{m}{n} = -\frac{\ln p}{(\ln 2)^2} = \frac{\log_2(1/p)}{\ln 2} \approx 1.4427 \log_2\left(\frac{1}{p}\right)$$

5. **百亿文档（$n = 10^{10}$）、百万分之一误删率（$p = 10^{-6}$）实例核算**：
   - 单文档位宽：$\frac{m}{n} = \frac{6 \ln 10}{(\ln 2)^2} = \frac{13.8155}{0.48045} \approx \mathbf{28.755\text{ bits/doc}}$；
   - 总内存占用：$m \approx 2.8755 \times 10^{11}\text{ bits} = \mathbf{35.94\text{ GB}}\;(\mathbf{33.48\text{ GiB}})$；
   - 最优哈希数：$k^* = 28.755 \times \ln 2 \approx 19.93 \implies \mathbf{k = 20}$。

**架构结论**：Bloom Filter 将百亿文档查重索引从 $500\text{ GB}\text{–}1\text{ TB}$ 压缩至 **$33.5\text{ GiB}$**，可直接常驻单台普通云主机 DRAM 完成微秒级流式去重。

</div>

```python
import math
import mmh3

def stream_bloom_dedup(items: list[str], m_bits: int, k_hashes: int):
    bit_array = bytearray((m_bits + 7) // 8)
    deduped = []
    for item in items:
        positions = [mmh3.hash(item, seed) % m_bits for seed in range(k_hashes)]
        already_seen = all((bit_array[pos // 8] >> (pos % 8)) & 1 for pos in positions)
        if not already_seen:
            deduped.append(item)
            for pos in positions:
                bit_array[pos // 8] |= 1 << (pos % 8)
    n = len(deduped)
    est_fp_rate = (1 - math.exp(-k_hashes * n / m_bits)) ** k_hashes
    return deduped, est_fp_rate
```

### 3.4 Jaccard 相似度与 MinHash 无偏估计

处理近似重复需先将每篇文档切分为 $w$-gram 词片集合（Shingles，如 RefinedWeb / FineWeb 常用 5-gram），以 **Jaccard 相似度**度量集合重合度：

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

若 $J(A, B) \ge \tau$，则判定文档 $A$ 与 $B$ 为**近似重复（near duplicates）**。

```python
A = {"1", "2", "3", "4"}
B = {"1", "2", "3", "5"}

def compute_jaccard(A, B):
    intersection = len(A & B)  # 3
    union = len(A | B)         # 5
    return intersection / union

jaccard = compute_jaccard(A, B)  # 0.6
```

普通哈希力求让不同对象尽量不碰撞；**MinHash** 反向构造随机哈希函数 $h$，使两个集合的碰撞概率**精确等于它们的 Jaccard 相似度**：

$$
\Pr\big[h(A) = h(B)\big] = J(A, B)
$$

```python
import mmh3

def minhash(S: set[str], seed: int):
    return min(mmh3.hash(x, seed) for x in S)
```

从**特征矩阵**（Characteristic Matrix）视角可一行证明该定理：

| 元素（Item） | 集合 $A$ | 集合 $B$ | 随机排列首位事件类型 |
| :---: | :---: | :---: | :--- |
| `1` | `1` | `1` | 共有元素 $\implies h(A) = h(B)$（碰撞） |
| `2` | `1` | `1` | 共有元素 $\implies h(A) = h(B)$（碰撞） |
| `3` | `1` | `1` | 共有元素 $\implies h(A) = h(B)$（碰撞） |
| `4` | `1` | `0` | 独有元素 $\implies h(A) \neq h(B)$（不碰撞） |
| `5` | `0` | `1` | 独有元素 $\implies h(A) \neq h(B)$（不碰撞） |

随机哈希函数等价于对全集施加一次均匀随机排列 $\pi$，考察 $A \cup B$ 中在排列下排在最前面（哈希值最小）的元素 $x^* = \arg\min_{x \in A \cup B} \pi(x)$：
- $A \cup B$ 中每个元素成为 $x^*$ 的概率均等，均为 $\frac{1}{|A \cup B|}$；
- 当且仅当 $x^* \in A \cap B$（即上表中的 `1, 2, 3`）时，两集合各自的首元素相同，$h_\pi(A) = x^* = h_\pi(B)$；
- 若 $x^* \in (A \setminus B) \cup (B \setminus A)$（即 `4` 或 `5`），则首元素必不相同。

因此 $\Pr[h_\pi(A) = h_\pi(B)] = \frac{|A \cap B|}{|A \cup B|} = J(A, B)$。用 $n = 100$ 个独立随机种子即可验证无偏性：

```python
n = 100  # 生成 100 个独立随机哈希函数
matches = [minhash(A, seed) == minhash(B, seed) for seed in range(n)]
estimated_jaccard = len([m for m in matches if m]) / len(matches)  # 0.6
assert abs(estimated_jaccard - jaccard) < 0.01
```

### 3.5 局部敏感哈希（LSH）：S 曲线相变数学与分布式架构

单次 MinHash 仅满足线性碰撞概率 $P = s$（其中 $s = J(A, B)$），噪声极大：无关文档（$s = 0.2$）仍有 $20\%$ 误碰率，而高相似文档（$s = 0.8$）仍有 $20\%$ 漏检率。为构造接近“$s > \tau$ 必碰、$s < \tau$ 不碰”的陡峭阶跃门限，**LSH 分段（Banding）**（参见 [MMDS 第 3 章](http://infolab.stanford.edu/~ullman/mmds/ch3n.pdf)）将 $n = b \cdot r$ 个独立 MinHash 签名切分为 **$b$ 个波段（bands）**，每段包含 **$r$ 个哈希值**（例如 $n = 12, b = 3, r = 4$）：

```text
h1 h2 h3 h4  |  h5 h6 h7 h8  |  h9 h10 h11 h12
   Band 1          Band 2            Band 3
```

**AND-OR 放大判定规则**：只要存在**至少一个波段**（OR），使该波段内**全部 $r$ 个哈希值**（AND）同时相等，即把两篇文档哈希到同一候选桶：
- 固定单个波段全部匹配（AND）：$p_{\text{match}} = s^r$；
- 全部 $b$ 个波段均不匹配：$(1 - s^r)^b$；
- 至少一个波段匹配（OR）：

$$
P_{\text{hit}}(s; b, r) = 1 - \left(1 - s^r\right)^b
$$

```python
def get_prob_collision(sim, b, r):
    prob_match = sim ** r                        # 固定单个波段全匹配概率
    prob_collision = 1 - (1 - prob_match) ** b   # 至少一个波段匹配概率
    return prob_collision

prob_collision = get_prob_collision(sim=0.8, b=5, r=10)  # 0.43330782041120397
```

![LSH 分段参数 b 与 r 构造的 S 形碰撞概率曲线示意图](https://cdn.sanity.io/images/vr8gru94/production/b470799575b8e77911bacb8500977afef06d6c85-1280x720.png)

<div class="formula-card">

<div class="box-label">展开推导 · LSH S 曲线相变阈值 $s^*$、斜率与精确拐点 $s_{\text{inf}}$</div>

1. **经典近似相变阈值 $s^*$（单段命中率 $= 1/b$）**：
   令单段匹配概率 $(s^*)^r = \frac{1}{b}$，直接解得：
   $$s^* = \left(\frac{1}{b}\right)^{1/r}$$
   代入总碰撞概率公式，利用经典极限 $\lim_{b\to\infty}(1 - 1/b)^b = e^{-1}$：
   $$P_{\text{hit}}(s^*; b, r) = 1 - \left(1 - \frac{1}{b}\right)^b \approx 1 - \frac{1}{e} \approx \mathbf{0.6321}$$

2. **相变点处的陡峭斜率（一阶导数）**：
   对 $P_{\text{hit}}(s) = 1 - (1 - s^r)^b$ 求一阶导数：
   $$\frac{d P_{\text{hit}}}{d s} = b r s^{r-1}\left(1 - s^r\right)^{b-1}$$
   在 $s = s^*$ 处代入 $(s^*)^r = 1/b$（即 $b (s^*)^{r-1} = 1/s^*$）：
   $$\left.\frac{d P_{\text{hit}}}{d s}\right|_{s^*} = \frac{r}{s^*}\left(1 - \frac{1}{b}\right)^{b-1} \approx \frac{r}{e \cdot s^*}$$
   由此严格证得讲义中的两条调控定律：
   - **增大 $r$**：$s^* = b^{-1/r}$ 单调增大（**曲线右移，匹配变严**），且斜率与 $r$ 成正比增长（**过渡带更陡峭**）；
   - **增大 $b$**：$s^* = b^{-1/r}$ 单调减小（**曲线左移，召回变高**），但每篇文档生成的桶记录数线性上升为 $b$。

3. **精确最大斜率拐点 $s_{\text{inf}}$（二阶导数 $= 0$）**：
   令 $\frac{d^2 P_{\text{hit}}}{ds^2} = 0$：
   $$\frac{d}{ds}\Big[s^{r-1}(1 - s^r)^{b-1}\Big] = s^{r-2}(1 - s^r)^{b-2}\Big[(r-1)(1 - s^r) - r(b-1)s^r\Big] = 0$$
   整理方括号内 $(r - 1) - (br - 1)s^r = 0$，得精确拐点：
   $$s_{\text{inf}} = \left(\frac{r - 1}{b r - 1}\right)^{1/r}$$
   当 $r$ 较大时 $\frac{r-1}{br-1} \approx \frac{1}{b}$，因此精确拐点 $s_{\text{inf}}$ 渐近重合于经典阈值 $s^* = (1/b)^{1/r}$。

</div>

下表列出 `lecture_14.py` 在 `sims = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98]` 上实测的三组 $(b, r)$ 碰撞概率，直观展示增大 $r$（右移变陡）与增大 $b$（左移提召回）的定量效应：

| Jaccard 相似度 `sim` | $b=10, r=10$ ($s^*=0.794$) | $b=10, r=20$（增大 $r$：右移变陡，$s^*=0.891$） | $b=20, r=20$（增大 $b$：左移提召回，$s^*=0.861$） |
| :---: | :---: | :---: | :---: |
| `0.70` | `0.2491` | `0.0080` | `0.0158` |
| `0.75` | `0.4399` | `0.0313` | `0.0615` |
| `0.80` | `0.6789` | `0.1095` | `0.2070` |
| `0.85` | `0.8884` | `0.3265` | `0.5464` |
| `0.90` | `0.9863` | `0.7264` | `0.9252` |
| `0.95` | `0.9999` | `0.9882` | `0.9999` |
| `0.98` | `1.0000` | `1.0000` | `1.0000` |

![调整波段数 b 与每段长度 r 时 LSH S 曲线的左右平移与陡度变化](https://cdn.sanity.io/images/vr8gru94/production/aace49fa240778e8ecf6e85ad08a2de7f5385566-1280x720.png)

在 [Lee et al. (2021, arXiv:2107.06499)](https://arxiv.org/pdf/2107.06499) 的高精度去重配置中，取 $n = 9000, b = 20, r = 450$：

```python
b = 20
r = 450
threshold = (1 / b) ** (1 / r)        # 0.9933649271209614
prob_match = 1 / b                     # 0.05
prob_collision = 1 - (1 - 1 / b) ** b  # 0.6415140775914581 (≈ 1 - 1/e)
```

#### 两阶段分布式 MinHash LSH 去重流水线

在百亿文档的集群环境（Spark / Ray / Datatrove）中，不能在第一次分桶后直接删除碰撞文档，因为近似重复具有跨波段的**传递性（Transitivity）**——若 $A$ 与 $B$ 在 Band 1 碰撞、$B$ 与 $C$ 在 Band 3 碰撞，则 $\{A, B, C\}$ 构成同一等价类，必须通过全局图连通分量（Connected Components / Union-Find）才能精确只保留 1 份代表文档：

```text
[S3 / HDFS 原始文档分片 (doc_id, text)]
        │
        ▼ ══════════ Stage 1: 并行 MinHash 签名与 LSH 分桶 (Map + Shuffle 1) ══════════
  [Map Worker]
   ├─ 规范化文本 (NFD / 小写 / 去标点 / 归并空白) → w-gram Shingling
   ├─ 计算 n = b * r 个 MinHash 签名 (int32/int64 向量)
   └─ 切分为 b 个波段，发射 b 条键值: ((band_id, band_hash), doc_id)
        │
        ▼  [Shuffle 1: 按 (band_id, band_hash) 重分区聚桶]
  [Reduce Worker (Bucket 聚簇)]
   └─ 若桶内聚集文档 [d1, d2, d3, ..., dk]：
      仅发射星形候选边 (d1, d2), (d1, d3), ..., (d1, dk)  [边数 O(k)，严禁全连接 O(k^2)!]
        │
        ▼ ══════════ Stage 2: 全局连通分量与规范代表过滤 (Graph + Shuffle 2) ══════════
  [分布式 Connected Components / Union-Find]
   ├─ 合并跨全部 b 个波段的候选边（可选先复核真实 Jaccard >= τ 剔除假阳性）
   ├─ 为每个连通分量赋规范代表 ID: cluster_id = min(doc_id)
   └─ 输出全局保留白名单: keep(doc_id) <==> (doc_id == cluster_id)
        │
        ▼  [Map-side Join / Shuffle 2 回写过滤]
[全局无冗余纯净语料分片]
```

<div class="intuition-box">

<div class="box-label">分布式工程踩坑 · 超级热桶（Hot Bucket）OOM 与星形连边</div>

全网可能存在数百万个页面共享完全相同的模板片段（如 `"404 Not Found"`、WordPress 默认页脚或 MIT License），导致某一个 `(band_id, band_hash)` 桶瞬间汇聚 $k = 5 \times 10^6$ 个 `doc_id`。若 Reduce 端对桶内元素生成全连接图，边数高达 $\binom{k}{2} \approx 1.25 \times 10^{13}$ 条，立刻打爆磁盘与内存；采用**星形连边**（仅把桶内首元素 $d_1$ 连向其余每个 $d_i$）在连通分量语义上与全连接**严格等价**，却将单桶边数压回线性 $O(k)$，并可通过截断超大热桶上限进一步保护作业稳定性。

</div>

---

## 4. 多源数据配比（Data Mixing）

现代预训练语料由网页、百科、代码、书籍、学术论文等异构数据源构成（如 [Marin Token Count Viewer](https://huggingface.co/spaces/marin-community/token-count-viewer) 与 [The Pile](https://arxiv.org/abs/2101.00027) 所示）。数据配比要回答的核心问题是：**如何确定各数据源上的采样概率分布 $p(s)$（满足 $\sum_s p(s) = 1$）？**

![Marin 社区 Token 分布可视化工具展示多数据源构成](/assets/images/marin-token-viewer.png)

![The Pile 22 个子集的多样化数据构成与权重配比](https://stanford-cs324.github.io/winter2022/lectures/images/the-pile.png)

### 4.1 基线方案与有限数据源的 Epoching 过拟合陷阱

以 `sources = {"Wikipedia", "CC", "GitHub"}`、配比 `p = {"Wikipedia": 0.3, "CC": 0.5, "GitHub": 0.2}` 为例，常见基线配比有三类：
- **人工直觉法（Vibes）**：凭经验手工设定 $p(s)$（工业界非常普遍）；
- **均匀采样（Uniform）**：$p(s) \propto 1$；
- **按体量比例采样（Proportional）**：$p(s) \propto V_s = \text{num\_tokens}(s)$。

直觉上应当上调高质量数据源的权重，但必须同时受限于两条铁律：
1. **不可替代的多样性**：文学、代码、学术论文等跨领域语料彼此不可替代，不可任由单一领域吞噬配额；
2. **有限体量引发的重复遍历（Epoching）**：设数据源 $s$ 的自有体量为 $V_s$ tokens，总训练预算为 $D$ tokens，则该源经历的遍历轮数为：
   $$E_s = \frac{p_s \cdot D}{V_s}$$

看 `lecture_14.py` 中的关键数量级核算：

```python
def billion(x):  return x * 10**9
def trillion(x): return x * 10**12

source_token_counts = {
    "low":  trillion(10),  # 10T tokens（充裕通用网页源）
    "high": billion(10),   # 10B tokens（稀缺高质量源）
}
p = {"low": 0.5, "high": 0.5}  # 看似均衡的 50/50 配比
train_tokens = trillion(1)     # 正式训练总预算 1T tokens

low_num_epochs  = (p["low"]  * train_tokens) / source_token_counts["low"]   # 0.05 轮
high_num_epochs = (p["high"] * train_tokens) / source_token_counts["high"]  # 50.0 轮！
```

给仅占 $10\text{B}$ 的稀缺高质量源分配 $50\%$ 权重，在 $1\text{T}$ 训练中会迫使模型将其反复背诵 **50 个 Epoch**，远远突破重复数据缩放律的收益饱和区（参见 [Lecture 9](../lec09-scaling-laws-isoflop/) 中 Muennighoff et al. 约 4 轮衰减边界），导致严重过拟合。

### 4.2 UniMax：轮次硬上限与水填算法（Water-Filling）

针对多语言预训练中各语种体量悬殊数个数量级的问题，[UniMax (arXiv:2304.09151)](https://arxiv.org/abs/2304.09151) 改进了早期的温度幂律插值 $p(s) \propto V_s^\alpha$（$\alpha \in [0, 1]$，在均匀采样与比例采样间折中）：
- **核心约束**：尽可能趋近均匀采样，但对任意数据源施加硬轮次上限 $C$（例如 $C = 4$ 轮），即：
  $$\forall s, \qquad p_s \cdot D \le C \cdot V_s \iff p_s \le \frac{C \cdot V_s}{D}$$
- **水填分配机制（Water-Filling）**：将各数据源按体量 $V_s$ 从小到大排序，逐个尝试平均分配剩余总预算 $D_{\text{rem}}$；若最小数据源的分得量超过其上限 $C \cdot V_s$，则将其配额锁死在 $C \cdot V_s$，把剩余预算继续向更大体量的数据源顺延均分，直到所有未触顶数据源都能在不超 $C$ 轮的前提下平分余量。

### 4.3 基于回归的自动配比：RegMix 与 OLMix

[RegMix (arXiv:2407.01492)](https://arxiv.org/abs/2407.01492) 与 [OLMix (arXiv:2602.12237)](https://arxiv.org/pdf/2602.12237) 将数据配比形式化为类似于 Scaling Laws 的代理优化问题：

![RegMix 基于小规模训练与回归代理模型搜寻最优数据配比的流程示意图](/assets/images/regmix.png)

![不同数据配比方法（RegMix、DoReMi、OLMix 等）在下游评测上的对比](/assets/images/data-mixing-methods.png)

标准四步流程为：
1. 在概率单纯形 $\Delta^{K-1}$ 上定义候选配比采样分布（如 Dirichlet 分布），抽取一批配比向量 $p^{(1)}, \dots, p^{(M)}$；
2. 在小尺度代理模型上分别训练，记录各配比在下游评测上的目标损失（需严防对特定评测集过拟合）；
3. 用回归模型（线性回归或梯度提升树 GBDT）拟合映射 $\hat{L}(p)$，并在单纯形上搜索使预测损失最小的配比 $p^*$；
4. 权衡小尺度代理成本与大尺度外推精度。

这一范式隐含两大核心假设（讲义中的两个“希望”）：
- **假设 1**：回归代理模型在其极小值点 $p^*$ 附近足够精确；
- **假设 2**：小尺度搜出的最优配比 $p^*$ 能无偏迁移到大尺度正式训练中。

### 4.4 尺度错位陷阱与 Simulated Epoching 缩放不变性

然而，直接把小尺度代理实验迁移到大尺度训练存在一个致命的**尺度依赖失配**：
- 沿用上例（$V_{\text{low}} = 10\text{T}, V_{\text{high}} = 10\text{B}$）。若小尺度代理只训练 $D_{\text{small}} = 10\text{B}$ tokens，哪怕把配比设成极端偏向高质量源的 `p = {"low": 0.1, "high": 0.9}`，其在小实验中的轮次也仅为 $E_{\text{high}}^{\text{small}} = \frac{0.9 \times 10\text{B}}{10\text{B}} = 0.9 < 1$ 轮——**完全不触发过拟合**，代理优化器于是开心地推荐 $p_{\text{high}} = 0.9$！
- 一旦将该配比搬上 $D_{\text{large}} = 1\text{T}$ 的正式训练，轮次瞬间暴涨至 $E_{\text{high}}^{\text{large}} = 90$ 轮，灾难性过拟合！

[Simulated Epoching (arXiv:2501.11747)](https://arxiv.org/pdf/2501.11747) 给出了贯彻 CS336 课程灵魂（**让小尺度实验精确复刻大尺度物理环境**）的优雅解法：**按训练预算比等比例下采样所有数据源**。

<div class="formula-card">

<div class="box-label">代数证明 · Simulated Epoching 的严格 Epoch 压力不变性</div>

定义大小尺度训练总预算之比为缩放因子：

$$
\rho = \frac{D_{\text{small}}}{D_{\text{large}}}
$$

在小尺度配比搜索前，将每个数据源 $s$ 的可用池按同一比例 $\rho$ 随机下采样至 $V_s' = \rho \cdot V_s$。此时对于任意候选配比 $p_s$，小尺度实验中源 $s$ 经历的遍历轮数为：

$$
E_s^{\text{small}} = \frac{p_s \cdot D_{\text{small}}}{V_s'} = \frac{p_s \cdot (\rho D_{\text{large}})}{\rho V_s} = \frac{p_s \cdot D_{\text{large}}}{V_s} = E_s^{\text{large}}
$$

缩放因子 $\rho$ 精确消去！无论小实验比正式训练小 $100\times$ 还是 $1000\times$，任何会在大尺度触发过度重复的激进配比，都会在小尺度上以**完全相同的 Epoch 次数**提前暴露验证集过拟合，从而迫使回归代理收敛到真正可迁移的均衡配比。

</div>

```python
small_run_tokens = billion(10)
large_run_tokens = trillion(1)
ratio = small_run_tokens / large_run_tokens  # 0.01

downsampled_source_token_counts = {
    s: count * ratio for s, count in source_token_counts.items()
}
# 结果: {'low': 100B tokens, 'high': 100M tokens}
# 在此下采样池上搜索，过度压注 high 会立刻过拟合，最优配比自动转向均衡（如 low=0.7, high=0.3）
```

> **工程延伸（Mid-training 退火阶段）**：工业界常将静态全局配比与动态阶段调度结合——在主预训练阶段通过 UniMax / Simulated Epoching 严控稀缺高质源的 Epoch 上限，再在最后 $5\%\text{–}10\%$ 学习率衰减（Annealing / Mid-training）阶段集中拉高数学、代码与百科权重（详见 [Lecture 15](../lec15-post-training-sft-rlhf/)），以极低总轮次完成高阶能力冲刺。

结合下方 Chinchilla 与过训练交互实验室，观察总算力预算与 $D/N$ 过训练倍率如何剧烈改写总训练量 $D_{\text{large}}$，从而反向收紧过滤阈值与 UniMax / Simulated Epoching 约束：

<div class="interactive-widget" data-widget="cs336-chinchilla"></div>

> **动手观察建议**：固定算力预算为 $10^{24}\text{ FLOPs}$，将 $D/N$ 倍率从 `20× (Chinchilla 最优)` 逐步拖向 `200× (面向推理过训练)`。观察所需总训练数据量 $D$ 如何从数万亿 Token 跃升至十万亿级以上——对于固定体量 $V_{\text{high}} = 10\text{B}$ 的高质量源与 $C = 4$ 轮上限，允许的最大配比 $p_{\text{high}}^{\max} = C V_{\text{high}} / D$ 会随 $D$ 增大而同步被压缩至不足 $0.5\%$，同时网页过滤阈值也不得不随 $D$ 扩张而相应放宽。

---

## 5. 后训练与合成数据（Post-Training & Synthetic Data）

进入中训练（Mid-training）与后训练（SFT / 推理增强）阶段，数据的核心特征变为“**长得像评测任务**（looks like evaluations）”，且高度依赖合成数据。其通用构建配方可归结为三步：
1. **定义环境集合（Environments）**；
2. **定义任务与提示词集合（Tasks / Prompts）**——按来源可分为**全合成**、**半合成**（真实环境 + 合成任务）与**真实任务**（如 GitHub PR）；
3. **从强教师模型（Teacher）采集响应与多步交互轨迹**。

### 5.1 OpenThoughts：推理合成数据的四条反直觉规律

[OpenThoughts (arXiv:2506.04178)](https://arxiv.org/abs/2506.04178) 构建了 **120 万（1.2M）** 条推理训练样本，题目汇集自 **27 个**人工与合成来源（覆盖 StackExchange、NuminaMath、Chemistry 等学科），采用 **QwQ-32B** 作为教师模型。

![OpenThoughts 数据集涵盖的 27 类人工与合成题目来源分布](/assets/images/openthoughts-sources.png)

![OpenThoughts 合成推理数据构建与筛选管线流程](/assets/images/openthoughts-pipeline.png)

OpenThoughts 的系统消融颠覆了多个看似理所当然的经验直觉：
1. **单题多路采样显著有益**：对同一 Prompt 采样多条不同推理轨迹（如 **16 条/题**），比单题单答更能丰富学生的解题路径覆盖；
2. **更强的模型不一定是更好的教师**：综合榜单更强的 **DeepSeek-R1** 作为教师蒸馏出的学生模型，效果反而不如 **QwQ-32B**——教师输出思维链的展开粒度、风格一致性与可模仿性，往往比教师自身的绝对上限更重要；
3. **答案正确性过滤（Answer Filtering）并无帮助**：简单按最终答案对错砍掉轨迹反而可能损失有价值的中间推理探索过程；
4. **小而精的垂直源胜过大而杂的多样源**：例如高质量数学源 `OpenMath-2-Math` 单独表现优于体量更大但质量参差的多源拼接。

### 5.2 代码与软件工程智能体轨迹：SWE-smith、SWE-rebench 与 SWE-Zero

真实软件工程（SWE）任务与数学/算法竞赛题有本质区别：每个代码仓库都有复杂的第三方依赖与编译链，**为数千个仓库构建并维护可执行的 Docker 镜像是一场基础设施噩梦**。Lecture 14 串联了四项代表性工作，展示社区如何一步步突破环境瓶颈：

| 项目与文献 | 提示 / 任务来源类型 | 核心数据规模 | 教师 / 生成模型与脚手架 | 关键工程突破与基础设施取舍 |
| :--- | :--- | :--- | :--- | :--- |
| **SWE-smith** ([2504.21798](https://arxiv.org/abs/2504.21798)) | **半合成**（真实仓库 + LM 注入 Bug） | 128 个 GitHub 仓库 $\to$ **50K** 任务 | LM 反向修改代码以破坏现有单测 | 低成本把少量已配好环境的真实仓库放大数百倍为可验证修复任务 |
| **SWE-rebench** ([2505.20411](https://arxiv.org/pdf/2505.20411)) | **真实 PR**（GitHub & GitHub Archive） | 450K PR $\to$ 3.4K 仓库、**21K** Python 任务 | **Qwen 2.5-72B-Instruct** 自动装依赖与审 PR 质量 | 用强模型自动化依赖安装与任务质检，系统规模化真实可执行环境 |
| **SWE-Zero / SWE-Hero** ([2604.01496](https://arxiv.org/abs/2604.01496)) | **真实 PR**（150K GitHub PR） | SWE-Zero **300K** 无执行轨迹 + SWE-Hero **13K** 执行轨迹 | **Qwen3-Coder-480B** + OpenHands 脚手架 + 后验执行过滤 | 证明强模型具备代码语义的**内部世界模型**，免去仓库级 Docker 也能生成高质轨迹 |
| **SWE-ZERO-12M-trajectories** ([HF Dataset](https://huggingface.co/datasets/AlienKevin/SWE-ZERO-12M-trajectories)) | **真实 PR**（SWE-rebench-v2：32K 可执行 + 120K 不可执行） | **12M（1200 万）** 条智能体轨迹 | 轻量 `mini-coder-1.7b`（`50.4 pass@100`）+ `mini-swe-agent` | 将无执行轨迹采样推向千万级超高吞吐（[会话示例](https://huggingface.co/datasets/AlienKevin/SWE-ZERO-12M-trajectories/viewer/default/train?row=5&conversation-viewer=0)） |

![SWE-smith 基于真实代码仓库自动注入 Bug 生成软件工程任务的流程](/assets/images/swe-smith.png)

![强模型在无代码执行反馈条件下的 SWE 任务求解能力验证](/assets/images/swezero-noexec.png)

![SWE-Zero 提示词与防 Git Hacking 仓库环境构造示意图](/assets/images/swezero-prompt.png)

![SWE-Zero 与 SWE-Hero 在 SWE-bench 等评测上的性能对比结果](/assets/images/swezero-results.png)

![SWE-rebench 从 GitHub PR 自动化构建交互式 Python 软件工程任务管线](/assets/images/swe-rebench.png)

<div class="intuition-box">

<div class="box-label">安全与防作弊边界 · 为什么 SWE-Zero 必须彻底清除未来 Git 提交历史？</div>

当智能体在基于真实 GitHub PR 还原的仓库沙盒中拥有 Bash / Git 工具权限时，如果直接保留完整的 `.git` 对象库，强代码模型很快会发现可以通过 `git log`、`git reflog`、`git show` 或查看未剥离的远程分支直接检索到目标 commit 之后的真实修复补丁——即 **Git Hacking**。一旦发生作弊，轨迹记录的是“查日志抄答案”而非真正的代码定位与修复推理。因此构造仓库快照时，必须彻底截断并清理目标基准 commit 之后的全部历史提交、标签与引用。

</div>

<div class="takeaway">

**全讲核心工程结论（Summary）**：
1. **格式转换决定底座信噪比**：HTML 正文抽取精度（如 WARC 重抽对比 WET）与 PDF 的截断重抓/VLM OCR 都会直接传导至最终下游评测表现。
2. **过滤是“定义 $T$ $\to$ 轻量泛化至 $R$”的吞吐博弈**：用少量高质量种子训练 CPU 级 fastText / KenLM / DSIR 或蒸馏编码器，并随训练总 Token 预算动态调整阈值（短训求精，长训保量）。
3. **去重靠哈希将 $O(N^2)$ 压至 $O(N)$**：精确去重用 MapReduce 哈希或布隆过滤器（百亿文档仅需 $33.5\text{ GiB}$ DRAM）；近似去重用 MinHash + LSH AND-OR 放大器与两阶段星形边连通分量。
4. **配比必须消除小尺度到大尺度的 Epoch 失配**：结合小尺度回归代理（RegMix / OLMix）、轮次硬上限（UniMax）与等比例下采样（Simulated Epoching），严防稀缺高质量数据源过拟合。
5. **后训练数据工程本质是细致手艺**：在全合成、半合成与真实任务三条路线上，既要筛选“善教”的教师模型、克服代码执行环境瓶颈，更离不开持续人工检视样本（looking at examples）与严格防作弊清洗。

</div>

---

## 6. 深度推导与工程自测演练

{% details 自测题 1：100 亿文档级 Bloom Filter 参数设计与次优 $k$ 恶化核算 %}
**题目**：某流式精确去重流水线需要对 $n = 10^{10}$（100 亿）篇唯一文档做查重，允许的最大假阳性误删率为 $p = 10^{-5}$。
1. 根据最优化公式计算所需最小位数组大小 $m$（分别以 GiB 和 GB 表示）以及最优哈希函数个数 $k^*$（取整）。
2. 若团队为了降低 CPU 哈希计算时间，在位数组大小 $m$ 不变的前提下强行将哈希数减半至 $k = 8$，实际假阳性率会恶化到多少？解释直觉原因并给出 Python 验证。

**解答**：
1. 代入 $n = 10^{10}, p = 10^{-5}$：
   $$\frac{m}{n} = -\frac{\ln(10^{-5})}{(\ln 2)^2} = \frac{5\ln 10}{(\ln 2)^2} \approx \frac{11.5129}{0.480453} \approx 23.9626\text{ bits/doc}$$
   总比特数 $m \approx 2.3963 \times 10^{11}\text{ bits}$，折合字节：
   $$\frac{m}{8 \times 1024^3} \approx \mathbf{27.90\text{ GiB}} \qquad \left(\text{或 } \frac{m}{8 \times 10^9} \approx \mathbf{29.95\text{ GB}}\right)$$
   最优哈希函数个数：
   $$k^* = \frac{m}{n}\ln 2 \approx 23.9626 \times 0.693147 \approx 16.61 \implies \mathbf{k = 17}$$
   取整 $k = 17$ 时的精确假阳性率为 $(1 - e^{-17 / 23.9626})^{17} \approx 1.002 \times 10^{-5}$。

2. 当 $k = 8$ 而 $m/n = 23.9626$ 不变时：
   单个比特被置为 `1` 的概率降为 $1 - e^{-8 / 23.9626} \approx 0.28384$（位数组更稀疏），但新文档只需同时命中 8 个位置即触发误删，指数项变小带来的惩罚远大于底数下降的收益：
   $$p(k=8) \approx (0.28384)^8 \approx \mathbf{4.19 \times 10^{-5}}$$
   假阳性误删率恶化了 **4.2 倍**（百亿文档中误删量从 10 万篇增至 41.9 万篇）。

```python
import math

n, p = 10**10, 1e-5
m = -n * math.log(p) / (math.log(2) ** 2)
k_opt = round((m / n) * math.log(2))
p_opt = (1 - math.exp(-k_opt * n / m)) ** k_opt
p_k8  = (1 - math.exp(-8 * n / m)) ** 8
print(f"m = {m / 8 / 1024**3:.2f} GiB, k_opt = {k_opt}, p_opt = {p_opt:.3e}, p(k=8) = {p_k8:.3e}")
```
{% enddetails %}

{% details 自测题 2：MinHash LSH 的 $(b, r)$ 约束选型与 Shuffle 成本权衡 %}
**题目**：某语料去重任务要求：对相似度 $J \ge 0.80$ 的近重复文档保持至少 $90\%$ 候选召回率（$P_{\text{hit}}(0.80) \ge 0.90$），同时要求相似度 $J \le 0.20$ 的无关文档误碰率低于 $10^{-5}$（$P_{\text{hit}}(0.20) < 10^{-5}$）。
1. 对比 $(b=20, r=10)$ 与 $(b=25, r=10)$ 两组配置是否达标，并分别计算近似阈值 $s^* = (1/b)^{1/r}$ 与精确拐点 $s_{\text{inf}} = \left(\frac{r-1}{br-1}\right)^{1/r}$。
2. 解释增大 $b$ 在 Stage 1 分布式 Shuffle 中付出的具体系统代价。

**解答**：
1. 代入 $P_{\text{hit}}(s; b, r) = 1 - (1 - s^r)^b$：
   - **当 $b=20, r=10$（$n=200$）时**：
     - $s^* = (1/20)^{1/10} \approx 0.7411$，$s_{\text{inf}} = (9/199)^{1/10} \approx 0.7338$；
     - $P_{\text{hit}}(0.80) = 1 - (1 - 0.8^{10})^{20} \approx \mathbf{0.8969} < 0.90$（略微不达标）；
     - $P_{\text{hit}}(0.20) = 1 - (1 - 0.2^{10})^{20} \approx 2.05 \times 10^{-6} < 10^{-5}$（达标）。
   - **当 $b=25, r=10$（$n=250$）时**：
     - $s^* = (1/25)^{1/10} \approx 0.7248$，$s_{\text{inf}} = (9/249)^{1/10} \approx 0.7175$；
     - $P_{\text{hit}}(0.80) = 1 - (1 - 0.8^{10})^{25} \approx \mathbf{0.9416} \ge 0.90$（达标）；
     - $P_{\text{hit}}(0.20) = 1 - (1 - 0.2^{10})^{25} \approx 2.56 \times 10^{-6} < 10^{-5}$（达标）。

2. **系统代价**：增大 $b$ 使 OR 门变宽、S 曲线左移，从而拉升 $J=0.80$ 处的召回率；但每篇文档在 Stage 1 Map 阶段需发射 $b$ 条独立的 `((band_id, band_hash), doc_id)` 键值记录参与全网 Shuffle。$b$ 从 20 增至 25（固定 $r=10$），会使 MinHash 签名计算量与跨节点网络 Shuffle 通信流量同步增加 **25%**。
{% enddetails %}

{% details 自测题 3：UniMax 轮次上限与 Simulated Epoching 缩放核算 %}
**题目**：某预训练语料包含两个源：充裕网页源 $V_{\text{web}} = 8\text{T}$ tokens，稀缺学术教材源 $V_{\text{edu}} = 20\text{B}$ tokens。正式训练总预算 $D_{\text{large}} = 2\text{T}$ tokens，工程硬约束规定任何源的遍历轮次不超过 $C = 4$ 轮。
1. 计算学术教材源在正式训练中允许分配的最高权重 $p_{\text{edu}}^{\max}$。
2. 若先用 $D_{\text{small}} = 20\text{B}$ tokens 的代理实验做 RegMix 搜索，不缩放数据源会引发什么偏差？按 Simulated Epoching 规则，应将两个数据源各下采样至多少 tokens？

**解答**：
1. 由 UniMax 上限 $E_{\text{edu}} = \frac{p_{\text{edu}} D_{\text{large}}}{V_{\text{edu}}} \le C$：
   $$p_{\text{edu}}^{\max} = \frac{C \cdot V_{\text{edu}}}{D_{\text{large}}} = \frac{4 \times 20 \times 10^9}{2 \times 10^{12}} = \mathbf{0.04\;(4\%)}$$
   即便学术教材质量极高，在 2T 长程训练中分配权重也不能超过 $4\%$。

2. 若不缩放直接跑 $D_{\text{small}} = 20\text{B}$ 实验，即便赋予 $p_{\text{edu}} = 1.0$ 也仅遍历 $20\text{B}/20\text{B} = 1$ 轮，完全不触发过拟合，导致 RegMix 错误推荐极高教材权重（如 $0.8$）；迁移至 2T 正式训练后将暴涨为 $0.8 \times 2000 / 20 = 80$ 轮重复背诵灾难。
   按 **Simulated Epoching** 计算缩放比例 $\rho = \frac{D_{\text{small}}}{D_{\text{large}}} = \frac{20\text{B}}{2\text{T}} = 0.01$：
   - 网页源下采样至：$V_{\text{web}}' = 0.01 \times 8\text{T} = \mathbf{80\text{B}\text{ tokens}}$；
   - 学术教材源下采样至：$V_{\text{edu}}' = 0.01 \times 20\text{B} = \mathbf{200\text{M}\text{ tokens}}$。
   此时在小尺度 20B 实验中，一旦 $p_{\text{edu}} > 0.04$ 就会同样突破 4 轮上限，验证损失反弹会将最优配比自动拉回大尺度安全区间。
{% enddetails %}

{% details 自测题 4：GPT-3 Pareto 随机保留与硬阈值过滤的分布差异 %}
**题目**：在 GPT-3 过滤函数 `keep_document(score)` 中，假设某批次 Common Crawl 网页分类器得分 $s$ 均匀分布在 $[0, 1]$ 上（仅为简化估算）。
1. 计算采用 `np.random.pareto(9) > 1 - s` 时的期望总保留率 $\mathbb{E}_{s \sim U(0,1)}[P(\text{keep} \mid s)]$。
2. 对比同样保留率下的硬阈值截断 $s \ge \tau$，说明为何大语言模型预训练往往不采用纯硬截断。

**解答**：
1. 利用前面推导的精确保留概率 $P(\text{keep} \mid s) = (2 - s)^{-9}$，对 $s \in [0, 1]$ 积分（令 $u = 2 - s \in [1, 2]$）：
   $$\mathbb{E}[P(\text{keep})] = \int_0^1 (2 - s)^{-9}\,ds = \int_1^2 u^{-9}\,du = \left[-\frac{u^{-8}}{8}\right]_1^2 = \frac{1 - 2^{-8}}{8} = \frac{255}{2048} \approx \mathbf{12.45\%}$$
2. 若改用相同总保留率的硬阈值（即 $s \ge 0.8755$），所有 $s < 0.8755$ 的样本被彻底归零——这意味着任何与正样本集合 `{Wikipedia, WebText2, Books}` 风格偏离的真实网页（如技术论坛问答、口语对话、代码注释、小众领域笔记）都被 100% 清除，引发严重的领域覆盖坍缩；而 Pareto 软保留在把绝大部分算力集中在高分区域的同时，依然对中低分区间保留正概率采样，守住了基础模型所需的语言风格与知识长尾多样性。
{% enddetails %}
