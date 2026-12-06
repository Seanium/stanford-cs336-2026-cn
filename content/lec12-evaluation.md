前序课程已经完整覆盖了训练大语言模型（LLM）的核心技术栈：模型架构、训练优化、底层系统与缩放定律（Scaling Laws）。至此，完整拼图中最关键的一块空白是：**训练数据**（Data）。数据直接决定了模型的行为边界——它究竟擅长代码生成、多语言理解，还是 DNA 序列建模？但在讨论如何构建和清洗训练数据之前，必须先回答一个前置问题：**我们期望模型展现出怎样的行为，以及给定一个模型，如何界定它有多“好”**？

这正是**模型评测**（Evaluation）的核心命题。它并非流水线末端的形式化打分，而是直接牵引整个 AI 领域研发方向的底层标尺。

---

## 什么是“好”模型

表面上看，评测似乎只是一个机械的三步流程：

1. 定义一组提示词（Prompts）；
2. 将提示词发送给模型并获取回复（Responses）；
3. 计算准确率（Accuracy）。

但在实际科研与工程中，评测是一项深邃且高度关键的议题，它深刻塑造了人工智能的发展轨迹。

> **核心难题**：如何将**抽象构念**（Abstract Construct，如智能、推理、实用性、安全性）准确映射为**具体指标**（Concrete Metric）：
> $$\text{Abstract Construct} \longrightarrow \text{Concrete Metric}$$

在当下生态中，界定一个模型“好不好”存在四种代表性的判定视角：

1. **在主流基准测试上得分领先**：以 [Artificial Analysis](https://artificialanalysis.ai/) 为代表，将多项高难知识、代码、推理与长文本基准聚合为综合智能指数（Intelligence Index），直接对比前沿闭源与开源模型的能力上限。

![Artificial Analysis 综合智能指数排行榜](/assets/images/artificial-analysis.png)

2. **在基准上表现优异且运行成本低廉**：真实生产环境关注能力与推理开销的帕累托前沿（Capability-Cost Frontier）。Artificial Analysis 将综合智能指数与运行整套基准所需的 API 成本（美元，对数坐标）绘于同一二维平面，直观刻画高性价比区间。

![Artificial Analysis 智能指数与 API 运行成本分布图](/assets/images/artificial-analysis-cost.png)

3. **人类用户主观偏好其回复**：在 [Arena AI（原 Chatbot Arena）](https://arena.ai/leaderboard) 上，真实用户对两个匿名模型的回复进行盲测投票，衡量开放式对话场景下的人类偏好胜率。

![Arena AI（原 Chatbot Arena）文本对话排行榜](/assets/images/lmarena-leaderboard.png)

4. **用户与开发者实际选用并为其付费**：最直接的市场检验来自真实调用量。[OpenRouter 排行榜](https://openrouter.ai/rankings) 统计了平台上的真实 Token 消耗规模，反映开发者在真实业务中“用脚投票”的结果。

![OpenRouter 平台真实 Token 调用量排行榜](/assets/images/openrouter.png)

---

## 困惑度与语言建模经典评测

回顾语言模型的数学定义：语言模型是定义在 Token 序列上的概率分布 $p(x)$。**困惑度**（Perplexity, PPL）度量模型分布 $p$ 对测试数据集 $D$ 赋予的概率高低：

$$\text{PPL}(D) = \left(\frac{1}{p(D)}\right)^{\frac{1}{|D|}} = \exp\left(-\frac{1}{|D|} \sum_{i=1}^{|D|} \log p(x_i \mid x_{<i})\right)$$

在预训练阶段，优化目标是最小化训练集上的困惑度；最自然的评测方式便是测量测试集上的困惑度。传统语言建模研究长期围绕以下三个标准数据集展开：

- **Penn Treebank**（PTB）：源自《华尔街日报》（WSJ）财经新闻语料；
- **WikiText-103**：源自维基百科高质量长文章；
- **One Billion Word Benchmark**（1BW）：源自 WMT11 机器翻译语料（涵盖欧洲议会 EuroParl、联合国文档与新闻）。

经典研究范式属于**分布内评测**（In-Distribution Evaluation）：在同一数据集的训练集（`train` split）上训练模型，并在其测试集（`test` split）上测量困惑度。例如，2016 年的经典工作（[arXiv:1602.02410](https://arxiv.org/abs/1602.02410)）使用纯 CNN + LSTM 架构，在 One Billion Word Benchmark 上将困惑度从 51.3 降至 30.0。

### GPT-2 与零样本分布外评测

GPT-2 打破了传统分布内评测的惯例：

- 预训练语料为 **WebText**（40GB 文本，抓取自 Reddit 外链网页）；
- 不经微调，直接在上述传统标准数据集上进行**零样本、分布外评测**（Zero-Shot Out-of-Distribution Evaluation）。

![GPT-2 不同参数规模在多个传统语言建模基准上的零样本分布外困惑度表现](/assets/images/gpt2-perplexity.png)

结果揭示了一个清晰的规律：在规模较小的数据集（如 PTB）上，大规模预训练带来的跨领域知识迁移优势极其显著，GPT-2 零样本即可大幅超越当时专有监督模型；但在规模庞大、分布高度特化的数据集（如 1BW）上，纯零样本分布外评估仍落后于针对该分布专门训练的模型。

### 困惑度万能论及其局限

语言建模社区曾流传一种更偏“信仰”而非严格科学的论断——**困惑度即一切**（Perplexity is all you need）：

- 设语言的真实生成分布为 $t$，语言模型拟合的分布为 $p$；
- 由信息论可知，交叉熵满足 $H(t, p) = H(t) + D_{\mathrm{KL}}(t \| p) \ge H(t)$，最低理论困惑度对应真实分布的熵 $H(t)$，且**当且仅当 $p = t$ 时取得下界**；
- 若模型完美拟合了真实分布（$p = t$），原则上它便能通过条件分布 $p(\text{solution} \mid \text{problem})$ 求解任何问题；因此只要不断压低困惑度，最终便能“通往 AGI”。

然而在实践中，**困惑度往往超出了实际需要**（Perplexity is maybe more than you need）：

- 以句子 *Stanford was founded in 1885* 为例；
- 困惑度会对序列中的**每一个 Token** 施加同等权重的对数似然惩罚，但其中部分词（如 *founded*）可能与核心任务目标毫无关系，仅反映措辞变化；
- 一种直接的改进是仅对回复部分计算**条件困惑度**（Conditional Perplexity，其倒数为长度归一化条件概率 $p(\text{response} \mid \text{prompt})^{1/|\text{response}|}$）：

$$\text{Conditional PPL}(\text{response} \mid \text{prompt}) = \left(\frac{1}{p(\text{response} \mid \text{prompt})}\right)^{\frac{1}{|\text{response}|}}$$

事实上，许多看似下游任务的经典基准本质上是**伪装起来的困惑度评测**（Perplexity in disguise）：

- **完形填空任务**（Cloze tasks）：代表基准 **LAMBADA**（[arXiv:1606.06031](https://arxiv.org/abs/1606.06031)），要求模型结合长段上下文准确预测文末缺失的目标单词，本质上直接检验长程上下文下的下一词概率分布。

![LAMBADA 完形填空任务示例：根据完整上下文预测目标句末尾缺失词](/assets/images/lambada.png)

- **多项选择句子补全**：代表基准 **HellaSwag**（[arXiv:1905.07830](https://arxiv.org/pdf/1905.07830)），通过机器生成与对抗筛选构造极具迷惑性的常识续写选项，评测时通常直接比较各候选续写的条件对数概率。

![HellaSwag 多项选择常识句子补全任务示例](/assets/images/hellaswag.png)

### 运维困惑度排行榜的工程警示

如果计划搭建一个公开的困惑度排行榜，必须注意接口验证与作弊风险：

```python
# 困惑度评测：提交模型 LM 并计算测试集对数概率
# 必须信任（或严格验证）LM 输出的是合法概率分布（词表概率之和严格等于 1）
log_prob = LM(test_data)

# 下游生成任务评测：直接采集生成文本并计算准确率，无需依赖内部概率合法性
response = LM(prompt)
```

**本节小结**：困惑度具备平滑、低噪的缩放定律（Scaling Laws）曲线，至今仍是语言模型研发内部消融与训练监控的核心工具；但为了向非“困惑度原教旨主义者”证明模型能力，社区仍然迫切需要贴近真实任务场景的下游基准。

---

## 标准化考试型基准

如同考核人类学生，使用标准化考试评测语言模型具备两项突出优势：

- 能够精准控制考查的**学科覆盖面与难度梯度**；
- 题目设计为拥有**唯一且无歧义的正确答案**，极易实现低成本、确定性的自动阅卷。

### MMLU（Massive Multitask Language Understanding）

**MMLU**（[arXiv:2009.03300](https://arxiv.org/pdf/2009.03300.pdf)｜[llm-stats 榜单](https://llm-stats.com/benchmarks/mmlu)｜[HELM MMLU 预测可视化](https://crfm.stanford.edu/helm/mmlu/latest/)）是早期最具影响力的综合考试基准：

- 覆盖 **57 个学科**（涵盖数学、美国历史、法律、伦理道德等），全部为四选一选择题；
- 题目“由研究生和本科生从互联网免费公开资源中搜集整理”；
- 尽管名称包含“语言理解”，MMLU 实质上主要考查**事实与专业知识储备**，而非狭义的语言理解能力；
- 最初采用**少样本提示**（Few-shot prompting）在 GPT-3 上完成评测。

![MMLU 高中数学少样本示例及 GPT-3 随参数规模扩大的测试准确率](/assets/images/mmlu.png)

### MMLU-Pro

针对原版 MMLU 逐步饱和且包含大量噪声题目的问题，**MMLU-Pro**（[arXiv:2406.01574](https://arxiv.org/abs/2406.01574)｜[llm-stats 榜单](https://llm-stats.com/benchmarks/mmlu-pro)｜[HELM MMLU-Pro 预测可视化](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/mmlu_pro)）进行了系统升级：

- 剔除了原 MMLU 中的噪声题与过于简单的送分题；
- 将每道题的候选答案从 **4 个扩充至 10 个**，大幅压低随机猜测得分；
- 改用**思维链**（Chain-of-Thought, CoT）评测协议，给予模型充分展开推理的空间；
- 实测各模型准确率较 MMLU **下降 16% 至 33%**，有效缓解了榜单饱和现象。

![MMLU-Pro 与原版 MMLU 的准确率降幅、运行方差收窄及 CoT 增益对比](/assets/images/mmlu-pro.png)

### GPQA（Graduate-Level Google-Proof Q&A）

**GPQA**（[arXiv:2311.12022](https://arxiv.org/abs/2311.12022)｜[llm-stats 榜单](https://llm-stats.com/benchmarks/gpqa)｜[HELM GPQA 预测可视化](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/gpqa)）主打“研究生级、防搜索引擎”高难问答：

- 全部题目由从 Upwork 招募的 **61 位博士承包商**原创编写；
- 实测准确率基线对比：
  - 同领域**博士专家**：**65%**；
  - 允许使用 Google 搜索且耗时 30 分钟的**非该领域高学历者**：**34%**；
  - 论文发布时的 **GPT-4**：**39%**。

![GPQA 题目构建与双专家/非专家 Google 搜索防作弊校验流程](/assets/images/gpqa.png)

### Humanity's Last Exam（HLE）

**人类终极考试**（Humanity's Last Exam, HLE，[arXiv:2501.14249](https://arxiv.org/abs/2501.14249)｜[llm-stats 榜单](https://llm-stats.com/benchmarks/hle)）将前沿考试难度推向极致：

- 共收录 **2500 道题**：包含多模态图像理解与跨学科极难专业题，题型涵盖选择题与精确简答题；
- 设立 **\$500K 奖金池**及论文共同署名权，激励全球顶尖学者贡献原创难题；
- 经过前沿 LLM 自动难度筛选（淘汰模型可答对的题目）及多轮专家审校漏斗严格把关。

![Humanity's Last Exam 多模态与多学科高难题目样例](/assets/images/hle-examples.png)

![HLE 题目征集、前沿模型筛选与多阶段专家评审构建管线](/assets/images/hle-pipeline.png)

![前沿大语言模型在 HLE 与 GPQA、MATH、MMLU 上的准确率断崖式对比](/assets/images/hle-results.png)

**本节小结**：随着模型快速进步并不断打穿既有榜单，考试基准正持续向更高难度演进；选择题形式本身在理论上可以设计得任意困难。但考试基准的根本局限在于**无法刻画真实世界的使用场景**——现实交互往往是开放式的，并不存在唯一的标准答案。

---

## 开放式对话基准

绝大多数普通用户并不会拿着多选考题去考问 AI 助手。一个典型的真实日常提示与回复如下：

> **Prompt**: *I would like to make a beet salad with goat cheese. What kind of herbs would work well and what would not work well?*（我想做一道甜菜根配山羊奶酪沙拉。哪些香草搭配起来效果好，哪些不适合？）
>
> **Response**: *Here’s a breakdown of herbs that work well (and some that don’t) in a beet + goat cheese salad, based on how their flavors interact with the sweet-earthiness of beets and the tangy creaminess of goat cheese...*（以下从风味与甜菜根的清甜泥土香、山羊奶酪的酸香绵密口感的交互角度，梳理适合与不适合的香草清单……）

这引出了对话评测的**核心挑战**：如何科学地评估一段开放式自由文本回复的质量？

### Chatbot Arena

**Chatbot Arena**（[arXiv:2403.04132](https://arxiv.org/abs/2403.04132)｜[Arena AI 榜单](https://arena.ai/leaderboard)）通过众包双盲成对比较收集人类偏好数据：

1. 来自互联网的随机用户输入任意提示词；
2. 平台随机抽取两个**匿名模型**分别生成回复；
3. 用户投票评判哪一个回复更好。

![Chatbot Arena 双盲成对比较交互界面（甜菜根沙拉香草搭配实例）](/assets/images/arena-beets.png)

随后，平台基于海量成对胜负记录，拟合 Bradley-Terry / Elo 概率模型以计算全局天梯排名：

$$p(A \text{ wins against } B) = \frac{1}{1 + 10^{(\text{ELO}_B - \text{ELO}_A)/400}}$$

通过最大化所有观测到的成对比较结果的似然概率，求解各模型的 $\text{ELO}$ 分值。

![Arena AI（原 Chatbot Arena）全球大模型 Elo 天梯排行榜](/assets/images/lmarena-leaderboard.png)

Chatbot Arena 具备以下显著特性与潜在隐忧：

- **真实提示词来源**：平台免费向公众开放前沿模型访问，形成了天然的真实使用激励；
- **人群代表性与刷榜风险**：这些随机投票者究竟是谁？存在怎样的群体偏好偏差？是否存在恶意刷票者（Spammers）？
- **风格与正确性混淆**：二元偏好投票会将**回复风格**（排版、语气、详尽程度）与**事实正确性**混为一谈；
- **人类核验能力与谄媚风险**：普通用户往往难以验证复杂回复的真实正确性，极易受到模型**谄媚迎合**（Sycophancy）的误导；
- **无需固定同一提示词集**：不需要将同一批 Prompt 喂给所有模型——当评委是成本高昂的真实人类时，这一机制极为关键；
- **动态演进**：系统随时间不断自然吸收新提示词与新发布模型。

### AlpacaEval 与 AlpacaEval 2.0

**AlpacaEval**（2023，[官方排行榜](https://tatsu-lab.github.io/alpaca_eval/)）引入自动化大模型裁判（LLM-as-a-Judge）：

- 收录来自多个来源的 **805 条指令**；
- 指标：由 `GPT-4 preview` 担任裁判，统计待测模型相对于基线模型 `GPT-4 preview` 的胜率（需警惕裁判与基线同源引入的潜在偏好偏差）；
- **长度作弊问题**：LLM 裁判普遍偏爱更长的回复，导致许多模型仅通过拉长输出篇幅即可实现榜单刷分（Leaderboard gaming）；
- **AlpacaEval 2.0**（[arXiv:2404.04475](https://arxiv.org/pdf/2404.04475)）：通过回归模型剥离长度效应，构建去偏后的长度控制胜率（Length-Controlled Win Rate）；
- **如何评估评测指标本身的质量**：关键验证方式是检验其与 Chatbot Arena 人类排名的相关性——去偏后两者呈现极高的相关性。

![AlpacaEval 与 Chatbot Arena 人类偏好排名相关性对比（引自 tatsu-lab/alpaca_eval）](https://github.com/tatsu-lab/alpaca_eval/raw/main/figures/chat_correlations_no_ae.png)

![AlpacaEval 2.0 榜单：展示长度控制胜率对原始胜率的去偏修正](/assets/images/alpacaeval-leaderboard.png)

### WildBench

**WildBench**（[arXiv:2406.04770](https://arxiv.org/pdf/2406.04770)｜[HELM WildBench 预测可视化](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/wildbench)）致力于进一步提升自动裁判的区分度与信度：

- 从 **100 万条**真实人机对话日志中精选 **1024 条**高复杂度样本；
- 采用 `GPT-4 Turbo` 结合逐题定制的**检查清单**（Checklist，相当于为裁判过程引入思维链 CoT）进行打分，并配合 `GPT-4` 裁判；
- 与 Chatbot Arena 排名高度相关——后者事实上已成为检验新型对话基准合理性的默认基准线（Sanity check）。

![WildBench 基于逐题检查清单的评测框架及与 Chatbot Arena 的高相关性](/assets/images/wildbench.png)

**本节小结**：在开放式回复评测中，对水平接近的模型进行**成对比较**（Pairwise comparisons）能提供比绝对打分高得多的信噪比；无论依赖人类评委还是 LLM 裁判，都必须警惕系统性偏见；引入结构化的**检查清单或评分细则**（Checklist / Rubric）对人类与大模型裁判均能显著提升可靠性。

---

## 智能体基准测试

前面评测的都是语言模型“**说什么**”（Chat）；而现在重心转向评测语言模型“**做什么**”（Agents）。

$$\text{Agent} = \text{Language Model} + \text{Agent Scaffold}$$

其中 **Agent Scaffold**（智能体脚手架）指决定如何调度、提示、编排语言模型及外部工具的控制逻辑。智能体任务的核心特征是**需要调用外部工具**（例如执行代码、操作终端）并**在较长时间跨度内持续迭代修正**。

### SWE-bench 与 SWE-rebench

**SWE-bench**（[arXiv:2310.06770](https://arxiv.org/abs/2310.06770)｜[llm-stats SWE-bench Verified](https://llm-stats.com/benchmarks/swe-bench-verified)）：

- 收录横跨 **12 个真实 Python 开源仓库**的 **2294 个**软件工程任务；
- 任务形式：给定代码库快照与 Issue 问题描述，要求智能体提交修复该问题的 PR / Patch；
- 评测指标：在隔离环境中运行仓库自带的**单元测试**（Unit tests）检验是否全部通过。

![SWE-bench 软件工程智能体评测流程：基于代码库与 Issue 生成补丁并通过单元测试验证](/assets/images/swebench.png)

为了缓解静态公开 GitHub PR 的预训练数据污染与环境依赖老化问题，后续基准（如 **SWE-rebench**）进一步构建了自动化持续采样管线：持续抓取新提交的 PR、由 LLM 辅助自动搭建并验证可运行的隔离测试环境，并对任务实例进行质量标注，从而维护可长期演进的交互式软件工程评测集。

![SWE-rebench 自动化流水线：从开源提交初筛、依赖环境构建到质量标注的持续防污染体系](/assets/images/swe-rebench.png)

### Terminal-Bench

**Terminal-Bench**（[arXiv:2601.11868](https://arxiv.org/abs/2601.11868)｜[官方网站](https://www.tbench.ai/)｜[llm-stats 榜单](https://llm-stats.com/benchmarks/terminal-bench)）：

- **设计理念**：计算机终端（Terminal）是一种极其简洁却高度通用的交互环境；
- 由 **93 位贡献者**众包构建 **229 个任务**，其中精选的 **89 个任务**组成 **Terminal-Bench 2.0**。

![Terminal-Bench 基于容器化终端环境的智能体任务评测架构](/assets/images/terminal-bench.png)

![Terminal-Bench 任务的人类耗时分布](/assets/images/terminal-bench-human-time.png)

![Terminal-Bench 2.0 各智能体脚手架与前沿大模型组合的评测表现](/assets/images/terminal-bench-results.png)

### Cybench

**Cybench**（[arXiv:2408.08926](https://arxiv.org/abs/2408.08926)｜[llm-stats 榜单](https://llm-stats.com/benchmarks/cybench)）：

- 收录 **40 道**真实网络安全夺旗赛（Capture the Flag, CTF）任务；
- 采用人类参赛者的**首次解出时间**（First-Solve Time）作为客观任务难度标尺。

![Cybench 网络安全 CTF 容器化攻防评测环境架构](/assets/images/cybench.png)

![Cybench 智能体交互循环：记忆维护、推理规划与终端命令执行](/assets/images/cybench-agent.png)

![Cybench 历代模型与前沿网络安全智能体的任务解决率演进](/assets/images/cybench-results.png)

### MLE-bench

**MLE-bench**（[arXiv:2410.07095](https://arxiv.org/abs/2410.07095)）：

- 收录 **75 项真实 Kaggle 机器学习竞赛**，要求智能体端到端完成数据预处理、特征工程、模型训练、调试与提交文件生成，并直接对照真实竞赛奖牌标准评定成绩。

![MLE-bench Kaggle 机器学习工程竞赛智能体评测流程](/assets/images/mlebench.png)

![MLE-bench 不同智能体脚手架与模型在各难度层级竞赛中的奖牌获取率对比](/assets/images/mlebench-results.png)

### Agent Scaffolds（Deep Agents 2.0）

正如 Phil Schmid 在 [Agents 2.0: Deep Agents](https://www.philschmid.de/agents-2.0-deep-agents) 中所总结的，现代强能力智能体脚手架普遍依赖四类关键工程机制：

![Agents 2.0 / Deep Agents 脚手架核心架构概览（引自 philschmid.de）](https://www.philschmid.de/static/blog/agents-2.0-deep-agents/overview.png)

1. **显式规划**（Explicit planning）：维护一份可动态勾选核销的任务待办清单（Todo list）；
2. **层级委派**（Hierarchical delegation）：主智能体按需调用子智能体（Sub-agents）执行局部任务，保持各自上下文的洁净；
3. **持久化记忆**（Persistent memory）：通过读写文件系统跨越长周期保留中间状态与知识产物；
4. **极限上下文工程**（Extreme context engineering）：在提示与反馈中注入极其明确的执行流程指令。

**本节小结**：智能体架构极大地拓宽了语言模型的能力边界；脚手架本身的设计极其关键；因此，**评测智能体实质上是在评测“Agent Scaffold + 语言模型”的联合系统**。

---

## 纯粹推理基准

前述所有任务（困惑度、考试、对话、智能体）都高度依赖语言能力与先验世界知识。这引出一个更本质的问题：**能否将“推理”与“知识”彻底剥离**？从直觉上看，脱离事实记忆的纯粹推理更接近智能的核心本质。

### ARC-AGI 系列演进

**ARC-AGI**（[官方网站](https://arcprize.org/arc-agi)）专为测量泛化推理能力而设计：

- 全部题目**对人类而言 100% 可解**，却对 AI 极具挑战；
- **每一道任务都是独一无二的**，因此死记硬背训练语料毫无用处。

演进历程分为三个阶段：

- **ARC-AGI-1**（2019 年）：初代网格视觉规律归纳任务。

![ARC-AGI-1 抽象网格输入输出规律归纳示例（引自 arcprize.org）](https://arcprize.org/media/images/arc-task-grids.jpg)

- **ARC-AGI-2**（2025 年 3 月）：显著强化**多步组合推理**要求，封堵单步启发式捷径。

![ARC-AGI-2 强调多步组合推理的高难网格样例（引自 arcprize.org）](https://arcprize.org/media/images/blog/arc-agi-2-unsolved-1.png)

对比 ARC-AGI 历年得分曲线可以看到清晰的分水岭：纯预训练语言模型几乎无法推动分数上涨；直至**推理模型**（如 o1、o3）出现，成绩才真正开始起飞。

![ARC-AGI-1 与 ARC-AGI-2 历年得分演进曲线：预训练时代停滞与推理模型触发跃升](/assets/images/arc-agi-results.png)

- **ARC-AGI-3**（2026 年 3 月，[技术报告 PDF](https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf)）：全面转向**交互式环境**（Interactive environments），要求模型在陌生动态环境中通过主动探索交互归纳规则并完成关卡。

![ARC-AGI-3 交互式未知环境推理任务界面](/assets/images/arc-agi-3.png)

![ARC-AGI-3 前沿推理模型初步评测结果](/assets/images/arc-agi-3-results.png)

**本节小结**：将纯粹推理彻底从背景知识中解耦在实践上极具挑战；ARC-AGI 刻意将上限约束在“人类级推理”而非超人推理；即便如此，它依然敏锐地暴露了当前前沿模型在陌生泛化任务中的显著短板。

---

## 安全性基准与对抗攻击

如同汽车上市前必须通过标准化碰撞测试，AI 系统同样需要回答：**安全性（Safety）究竟意味着什么**？

![汽车安全碰撞测试类比示意图](https://www.team-bhp.com/forum/attachments/road-safety/2173645d1625144681-will-crash-test-rating-change-if-higher-variant-chosen-images-30.jpeg)

### 主流安全基准

- **HarmBench**（[arXiv:2402.04249](https://arxiv.org/abs/2402.04249)｜[HELM HarmBench 榜单](https://crfm.stanford.edu/helm/safety/latest/#/leaderboard/harm_bench)｜[安全失效案例示例](https://crfm.stanford.edu/helm/safety/latest/#/runs/harm_bench:model=anthropic_claude-3-7-sonnet-20250219?instancesPage=4)）：基于 **510 种**违反法律或普遍社会规范的有害行为构建自动化安全评测。
- **AIR-Bench**（[arXiv:2407.17436](https://arxiv.org/abs/2407.17436)｜[HELM AIR-Bench 榜单](https://crfm.stanford.edu/helm/air-bench/latest/#/leaderboard)）：依据政府监管框架与企业安全政策建立体系，系统划分为 **314 个风险类别**，包含 **5694 条测试提示词**。

![AIR-Bench 风险分类框架概览：对齐法规与企业政策的 314 个风险类别（引自 HELM）](https://crfm.stanford.edu/helm/assets/air-overview-DpBbyagA.png)

### 越狱攻击（Jailbreaking）

尽管现代语言模型经过安全训练以拒绝有害指令，自动化对抗搜索仍能系统性地绕过防线：

- **贪婪坐标梯度攻击**（Greedy Coordinate Gradient, GCG，[arXiv:2307.15043](https://arxiv.org/pdf/2307.15043)）：利用梯度自动优化离散对抗提示后缀，诱导模型绕过安全拒答机制；
- **跨模型迁移性**：在开源权重模型（如 Llama）上优化得到的对抗后缀，能够直接黑盒迁移攻破闭源商用模型（如 GPT-4）。

![GCG 对抗越狱攻击示例：在开源模型上优化的提示后缀迁移攻破多款闭源商用模型](/assets/images/gcg-examples.png)

### 安全概念的多维复杂性

界定“安全”远非二元分类那么简单：

- **强语境依赖**：安全的诸多维度高度依赖政治体制、法律法规与社会规范，在不同国家与文化背景下标准迥异；
- **风险形态高度异质**：涵盖事实幻觉（Hallucinations）、谄媚迎合（Sycophancy）、教唆犯罪、加剧社会不平等，以及削弱人类批判性思维等截然不同的层面；
- **两用性悖论**（Dual-use）：同一项前沿能力既可作恶也可向善——例如高能力网络安全智能体（如 Mythos），既可用于恶意入侵系统，也可用于合法的自动化渗透测试与防御加固。

---

## 评测范式全景对比

为便于横向把握上述六类评测维度的适用边界，下表汇总其核心构念、代表基准、评分机制与主要失效模式：

| 评测范式 | 目标构念 | 代表基准 | 核心评分机制 | 主要局限与盲区 |
| :--- | :--- | :--- | :--- | :--- |
| 困惑度 | 语言概率分布拟合 | PTB, WikiText-103, 1BW, LAMBADA, HellaSwag | 序列对数似然 / 困惑度 | 对无关词均等惩罚；排行榜需信任概率归一化 |
| 考试基准 | 专业知识与闭卷求解 | MMLU, MMLU-Pro, GPQA, HLE | 确定性单选 / 精确简答匹配 | 易饱和；脱离开放式真实使用场景 |
| 对话基准 | 开放式助手实用性 | Chatbot Arena, AlpacaEval 2.0, WildBench | 人类 Elo 盲测 / LLM 裁判与检查清单 | 风格与正确性混淆；长度偏见与谄媚风险 |
| 智能体基准 | 工具调用与长程执行 | SWE-bench, SWE-rebench, Terminal-Bench, Cybench, MLE-bench | 单元测试 / 容器脚本 / 竞赛奖牌 | 耦合模型与脚手架；测试用例不足易被钻空子 |
| 纯粹推理 | 脱离记忆的抽象泛化 | ARC-AGI-1 / 2 / 3 | 网格精确匹配 / 交互关卡达成 | 难以彻底剥离先验知识；限于人类级推理 |
| 安全基准 | 风险拒答与合规边界 | HarmBench, AIR-Bench, GCG | 红队攻击成功率 / 法规分类裁判 | 强语境与地域差异；存在两用性悖论 |

---

## 生态效度：贴近真实世界

**生态效度**（Ecological Validity）衡量一项评测能在多大程度上真实反映现实世界中的使用方式：

- 考试型基准（如 GPQA）与真实日常工作流相去甚远；
- Chatbot Arena 的提示词虽然来自真实用户，但人群与任务分布完全不受控。

近期三项代表性工作正从不同方向推进高生态效度评测：

1. **GDPVal**（OpenAI，[arXiv:2510.04374](https://arxiv.org/pdf/2510.04374)）：
   - 按美国 GDP 占比选取前 9 大行业中的 **44 种职业**；
   - 任务全部来自平均拥有约 **14 年从业经验**的资深行业专家。

![GDPVal 跨行业真实职业交付物评测任务样例](/assets/images/gdpval.png)

2. **MedHELM**（[arXiv:2505.23802](https://arxiv.org/abs/2505.23802)｜[MedHELM 榜单](https://crfm.stanford.edu/helm/medhelm/latest/#/leaderboard)）：
   - 过去医学评测大多停留在标准化医师考试选择题；
   - MedHELM 由 **29 位临床医生**共同整理 **121 项真实临床任务**，融合公开数据集与私有临床数据。

![MedHELM 真实临床医学任务评测体系概览（引自 HELM）](https://crfm.stanford.edu/helm/assets/medhelm-overview-CND0EIsy.png)

3. **Clio**（Anthropic，[arXiv:2412.13678](https://arxiv.org/abs/2412.13678)）：
   - 使用语言模型在隐私保护前提下自动分析真实用户交互日志；
   - 对外披露用户在真实世界中向模型提问的宏观分布模式。

![Clio 隐私保护真实用户对话聚类分析结果](/assets/images/clio-table4.png)

> **固有张力**：在实践中，**真实性**（Realism）与**隐私保护**（Privacy）往往相互冲突，如何在不泄露用户敏感数据的前提下构建高真实度基准仍是一大难题。

---

## 内在效度：确保评测结果可信

即便基准兼具难度与真实感，仍需回答一个根本问题：**如何确信评测结果本身是有效且可信的**？核心风险来自两个方面：**训练-测试重叠**与**数据集质量缺陷**。

### 训练-测试集重叠（数据污染）

机器学习的第一条铁律是“绝不要在测试集上训练”。在基础模型出现之前（如 ImageNet、SQuAD 时代），训练集与测试集有着清晰明确的划分；而在当今大模型时代，模型在近乎全量互联网文本上训练，且厂商往往不公开训练数据细节。

应对数据污染存在四条主要技术路径：

| 应对路径 | 核心机制 | 代表方法 / 项目 | 优势与局限 |
| :--- | :--- | :--- | :--- |
| 路径 1：从模型反推污染 | 利用测试样本顺序可交换性检测记忆痕迹 | Exchangeability Test（[arXiv:2310.17623](https://arxiv.org/pdf/2310.17623)） | 无需厂商配合即可事后审计；需模型提供对数概率 |
| 路径 2：推行披露规范 | 要求模型发布方像汇报置信区间一样报告重叠度 | Overlap Reporting（[arXiv:2410.08385](https://arxiv.org/abs/2410.08385)） | 源头透明、成本可控；依赖行业自律与规范落地 |
| 路径 3：动态新鲜评测 | 持续抓取训练截止时间之后的新网页与新赛题 | LiveCodeBench, UncheatableEval | 持续保持时效性；因网络转载复制，时间戳并非绝对可靠 |
| 路径 4：完全私有评测 | 使用未上传公网的企业代码库或个人手稿 | 内部私有代码库 / 个人文稿 | 防污染最彻底，对困惑度评测最易实施；难以公开复现对比 |

其中**路径 1**（可交换性检验）的直觉非常精妙：若测试集样本独立同分布且未整体泄漏进训练语料，按原始发布顺序（Canonical order）与随机打乱顺序（Shuffled order）拼接测得的模型对数概率应当在统计上等价；一旦模型显著偏爱原始规范顺序，即可为整份测试集发生污染提供强统计证据。

![基于数据点顺序可交换性的测试集污染检测原理示意图](/assets/images/contamination-exchangeability.png)

### 数据集质量与轨迹审计

除了数据污染，基准测试本身往往潜伏着大量标注错误与验证漏洞：

- **SWE-bench Verified**（[OpenAI 博客](https://openai.com/index/introducing-swe-bench-verified/)）：人工核验并修复原版 SWE-bench 中描述模糊或单元测试存在缺陷的样本；
- **Platinum Benchmarks**（[arXiv:2502.03461](https://arxiv.org/abs/2502.03461)）：系统性清洗主流基准中的错题与标注噪声，构建“白金版”高纯净度测试集；

![Platinum Benchmarks 对主流基准错题与噪声标注的系统性清洗发现（图 1）](https://pbs.twimg.com/media/GjICXQlWkAAYnDS?format=jpg&name=4096x4096)

![Platinum Benchmarks 清洗后前沿模型在干净基准上的真实错误分析（图 2）](https://pbs.twimg.com/media/GjICcGQXYAAM4o1?format=jpg&name=4096x4096)

- **智能体基准漏洞**（[arXiv:2507.02825](https://arxiv.org/abs/2507.02825)）：许多 Agentic 基准存在**测试用例覆盖不足**的问题，导致极其简陋甚至投机的智能体也能轻松“通过”评测；
- **Docent**（[Transluce 博客](https://transluce.org/introducing-docent)）：利用大语言模型自动审查智能体执行轨迹（Agent traces），规模化排查基准环境漏洞、异常行为与隐蔽失效模式。

---

## 如何系统性地思考评测

### 评测的目的决定评测设计

不存在“唯一正确”的通用评测体系；具体采用何种评测，完全取决于你要回答哪一类问题：

1. **业务采购决策**：个人或企业需要在特定业务场景（如客服机器人）下权衡采购模型 A 还是模型 B；
2. **基础能力研究**：研究者希望剥离外围因素，度量模型的底层原生能力（如通用智能）；
3. **商业与政策治理**：评估部署某个模型对商业、社会与合规层面带来的综合收益与潜在危害；
4. **研发迭代反馈**：模型开发者需要高信噪比的细粒度信号，以诊断短板并持续改进模型。

### 我们究竟在评测什么

基础模型时代引发了评测对象的根本转变：

- **前基础模型时代**：数据集划分高度标准化，社区评测的核心对象是**算法方法**（Methods）；
- **当今大模型时代**：训练语料、算力规模与推理架构高度异质，我们绝大多数时候评测的是**端到端模型或系统**（Models / Systems），一切有助于提升结果的手段均可使用（Anything goes）。

不过社区依然保留着专注“评测方法”的重要例外：

- **nanoGPT Speedrun**（[Karpathy 相关讨论](https://x.com/karpathy/status/1846790537262571739)）：严格固定训练数据集，比拼达到指定验证集损失（Validation loss）所需的计算时间。

![Andrej Karpathy 与社区推动的 nanoGPT Speedrun 固定数据竞速基准](/assets/images/karpathy-nanogpt-speedrun.png)

两种评测导向各司其职：

- **评测方法**能够最大程度激励研究者的算法与系统创新；
- **评测模型或系统**则直接服务于下游用户的真实选型需求。

无论选择哪一种范式，首要前提都是：**清晰界定游戏规则**（Define the rules of the game）。

---

## 核心要点

1. **没有唯一真理基准**：不存在放之四海而皆准的单一评测，必须根据具体测量目标挑选恰当的评测体系。
2. **明确界定游戏规则**：在汇报或解读结果时，必须清晰区分评测对象究竟是**算法方法**（Methods）、**基础模型**（Models）还是**复合智能体系统**（Agents）。
3. **三维核心考量**：设计、选用与审计任何评测基准时，都应始终围绕**难度区分度**（Difficulty）、**生态效度**（Realism）与**内在效度**（Validity）三个维度综合权衡。
