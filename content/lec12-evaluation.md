在前 11 讲中，我们已经系统探讨了大语言模型（LLM）训练与推理的几乎所有核心组件：模型架构、训练动态、底层系统（GPU/Triton 核与并行通信）以及缩放定律（Scaling Laws）。至此，整个版图中还缺少最关键的一块拼图：**训练数据（Data）**。数据直接塑造了模型的行为特征（擅长写代码、多语言能力还是生物 DNA 序列建模？）。但在决定“应该喂给模型什么数据”之前，我们必须先回答一个前置问题：**我们究竟期望模型具备怎样的行为，以及给定一个训练好的模型，如何科学地度量它到底有多“好”？**

这就是本讲的核心主题：**模型评测（Evaluation）**。表面上看，评测似乎只是一套机械的流水线，但实际上它是一门极其深邃且直接塑造 AI 技术演进方向的核心学科。

---

## 什么是“好”模型？（What Is "Good"?）

从表面上看，评测似乎可以简化为三个机械步骤：
1. 定义一组提示词（Prompts）；
2. 将提示词发送给模型并获取响应（Responses）；
3. 计算准确率（Accuracy）。

然而在工程与科研实践中，评测面临着一个根本性的挑战：

> **核心难题（Core Challenge）**：如何将 **抽象构念（Abstract Construct，例如“智能”“推理能力”“真实可用性”）** 可靠地映射为 **具体指标（Concrete Metric）**。

在现实的 LLM 生态中，人们对“什么是好模型”存在四种代表性的判定视角与对应排行榜：

1. **在综合性基准测试上表现优异**：以 [Artificial Analysis](https://artificialanalysis.ai/) 为代表，将多项公开推理、代码与专业知识基准聚合为综合智能指数（Artificial Analysis Intelligence Index v4.0 综合了 GDPval-AA、$\tau^2$-Bench Telecom、Terminal-Bench Hard、SciCode、AA-LCR、AA-Omniscience、IFBench、Humanity's Last Exam、GPQA Diamond 与 CritPt 等 10 项评测）。

![Artificial Analysis Intelligence Index v4.0 综合智能指数排行榜（覆盖前沿闭源与开源模型）](/assets/images/artificial-analysis.png)

2. **在基准测试上表现优异且运行成本低廉**：仅看能力上限远远不够，生产部署必须同时考察“能力-成本”前沿（Capability-Cost Frontier）。Artificial Analysis 统计了运行整套 Intelligence Index 所需的 API 成本（美元，对数坐标），左上角绿色区域为最具性价比的帕累托前沿象限。

![Artificial Analysis 智能指数与运行成本（USD，对数坐标）分布：左上象限代表高性价比前沿](/assets/images/artificial-analysis-cost.png)

3. **人类真实偏好其生成的回复**：在 [Arena AI（原 Chatbot Arena）](https://arena.ai/leaderboard) 上，真实用户对两个匿名模型的回复进行盲测投票，从而反映开放式交互中的人类主观偏好。

![Arena AI (LMArena) 文本对话 Elo 排行榜](/assets/images/lmarena-leaderboard.png)

4. **用户愿意持续选用并真金白银为其付费**：如果一个模型在真实应用中具备生产力，开发者与用户会直接在路由平台上消耗大量 Token。[OpenRouter 排行榜](https://openrouter.ai/rankings) 直接统计了平台上的真实 Token 调用量，这是一种强生态效度的市场检验。

![OpenRouter 平台真实 Token 消耗量排行榜（反映市场真实使用需求）](/assets/images/openrouter.png)

---

## 困惑度与语言模型经典评测（Perplexity）

回顾语言模型的数学本质：语言模型是定义在 token 序列上的概率分布 $p(x)$。**困惑度（Perplexity, PPL）** 直接度量模型分布 $p$ 是否为测试数据集 $D$ 赋予了高概率：

$$
\text{PPL}(D) = \left(\frac{1}{p(D)}\right)^{\frac{1}{|D|}}
$$

在预训练阶段，优化目标是最小化训练集上的困惑度；最自然对应的评测方式便是测量**验证集/测试集上的困惑度**。在经典语言建模研究中，人们长期围绕三大标准数据集展开**分布内评测（In-Distribution Evaluation）**——即在某数据集的 `train` 切分上训练，并在其 `test` 切分上测试：
- **Penn Treebank (PTB)**：主要源自《华尔街日报》（WSJ）；
- **WikiText-103**：源自维基百科高质量条目；
- **One Billion Word Benchmark (1BW)**：源自 WMT11 机器翻译语料（包含欧洲议会 EuroParl、联合国文档与新闻）。在 2016 年的经典工作（[arXiv:1602.02410](https://arxiv.org/abs/1602.02410)）中，纯 CNN + LSTM 架构在 1BW 上将困惑度从 51.3 降低至 30.0。

### GPT-2 的范式转移：零样本分布外评测

2019 年，GPT-2（*Language Models are Unsupervised Multitask Learners*）彻底改变了这一评测范式：
- 模型在 **WebText**（40GB 文本，抓取自 Reddit 高赞外链网页）上预训练；
- 直接在传统标准数据集上进行**零样本（Zero-shot）、分布外（Out-of-Distribution）评测**。

![GPT-2 不同参数规模（117M 至 1542M）在 LAMBADA、CBT、WikiText2、PTB、enwik8 (BPB)、text8 (BPC)、WikiText103 与 1BW 上的零样本评测对比](/assets/images/gpt2-perplexity.png)

从实验结果可以看到一个关键规律：在规模较小的数据集（如 PTB、WikiText2、WikiText103、enwik8、text8）上，预训练带来的跨领域知识迁移效果极强，GPT-2-1542M 零样本即可刷新当时的监督学习 SOTA；但在数据量极庞大、分布高度特化的数据集（如 1BW，SOTA 为 21.8 vs GPT-2 为 42.16）上，纯零样本分布外迁移尚无法胜过针对该分布专门训练的模型。

### 困惑度的“信仰”与“局限”

学术界曾流行一种近乎“信仰而非科学”的观点——**Perplexity is all you need**：
- 设真实世界语言生成分布为 $t$，模型拟合分布为 $p$；
- 理论上能达到的最低困惑度由真实分布的信息熵 $H(t)$ 决定（以交叉熵最小化为等价目标），且**当且仅当 $p = t$ 时取得下界**；
- 如果 $p = t$，模型原则上就能完美求解任何任务的条件分布 $p(\text{solution} \mid \text{problem})$。因此理论上只需不断压低困惑度，最终就能“通往 AGI”。

但现实工程中，**Perplexity 又往往超出了实际需要（Perplexity is maybe more than you need）**：
- 考察句子：*Stanford was founded in 1885*；
- 困惑度会对序列中的**每一个 token** 施加均等的对数概率惩罚，然而其中许多词（例如 `founded` 或多种等价表述方式）对于评估核心事实能力或下游任务并无决定性意义；
- 工程上的一种折中方案是评测**条件困惑度（Conditional Perplexity）**：

$$
\text{Conditional PPL} = p(\text{response} \mid \text{prompt})^{-\frac{1}{|\text{response}|}}
$$

事实上，许多看似“下游任务”的经典基准本质上就是**伪装起来的困惑度评测（Perplexity in disguise）**：
- **完形填空（Cloze tasks）**：代表基准 **LAMBADA**（[arXiv:1606.06031](https://arxiv.org/abs/1606.06031)），要求模型根据长上下文预测段落末尾缺失的最后一个词（`target word`），极其依赖长程语义概率建模。

![LAMBADA 基准示例：模型需结合多句上下文准确预测目标句末尾缺失的单词](/assets/images/lambada.png)

- **多项选择句子补全**：代表基准 **HellaSwag**（[arXiv:1905.07830](https://arxiv.org/pdf/1905.07830)），利用对抗过滤（Adversarial Filtering）从 ActivityNet 视频描述和 WikiHow 指南中构造极难区分的常识续写选项，通常直接通过比较四个候选续写的条件对数似然来打分。

![HellaSwag 基准示例：通过 Adversarial Filtering 构造的常识场景续写四选一任务](/assets/images/hellaswag.png)

### 运维 Perplexity 排行榜的工程警告

如果你要搭建一个公开的 Perplexity 排行榜，必须警惕接口安全与概率合法性陷阱：

```python
# Perplexity 评测：必须信任提交的 LM 返回的是合法规范化概率分布（所有词表概率之和为 1）
log_prob = LM(test_data)

# 下游生成任务：无需访问内部概率分布，只需采集生成文本并计算准确率
response = LM(prompt)
```

总结而言，困惑度因为具备**平滑稳定的 Scaling Laws 曲线**，至今仍是预训练团队内部日常消融实验（Ablation）的核心仪表盘；但对于外部利益相关方（及怀疑“压低 PPL 就能涌现一切能力”的人），我们仍然需要能够刻画真实世界应用场景的下游基准。

---

## 标准化考试型基准（Exam Benchmarks）

与评估人类相似，采用标准化考试测试语言模型具备鲜明的工程优势：
- 可以精准控制考查的**学科领域与难度梯度**；
- 题目设计为拥有**唯一且无歧义的正确答案**，极易实现确定性自动化评分。

### MMLU（Massive Multitask Language Understanding）

**MMLU**（[arXiv:2009.03300](https://arxiv.org/pdf/2009.03300.pdf)｜[llm-stats](https://llm-stats.com/benchmarks/mmlu)｜[HELM MMLU](https://crfm.stanford.edu/helm/mmlu/latest/)）包含横跨 57 个学科（如高等数学、美国历史、法律、伦理道德等）的四选一题目，由本科生和研究生从网络公开题库收集整理。

- **名称与实质的错位**：尽管全称叫“大规模多任务语言理解”，MMLU 实质上主要测试**事实与专业知识（Knowledge）**而非纯粹的语言理解；
- 最初在 GPT-3 上通过少样本提示（Few-shot prompting）完成基线评测。

![MMLU 少样本提示样例（高中数学多选题）及 GPT-3 随参数规模扩大的测试表现（常识/语言学/知识）](/assets/images/mmlu.png)

### MMLU-Pro

随着模型能力跃升，原版 MMLU 逐渐暴露出噪点题目与分数饱和问题。**MMLU-Pro**（[arXiv:2406.01574](https://arxiv.org/abs/2406.01574)｜[llm-stats](https://llm-stats.com/benchmarks/mmlu-pro)｜[HELM MMLU-Pro](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/mmlu_pro)）进行了三项关键改进：
1. 剔除了原 MMLU 中的噪声题与过于简单的送分题；
2. 将每道题的 **4 个选项扩充至 10 个选项**（随机猜测基准线从 25% 降至 10%）；
3. 采用**思维链（Chain-of-Thought, CoT）**方式进行评测（给予推理模型充分施展空间）。

结果：各大模型在 MMLU-Pro 上的准确率相较 MMLU **下降了 16% 至 33%**，有效打破了基准饱和并显著降低了评测方差。

![MMLU 与 MMLU-Pro 对比：左侧展示准确率下降 16%–33%，中间展示多次运行的方差收窄，右侧展示 CoT 对 MMLU-Pro 的显著增益](/assets/images/mmlu-pro.png)

### GPQA（Graduate-Level Google-Proof Q&A）

**GPQA**（[arXiv:2311.12022](https://arxiv.org/abs/2311.12022)｜[llm-stats](https://llm-stats.com/benchmarks/gpqa)｜[HELM GPQA](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/gpqa)）由来自 Upwork 的 61 名在读或毕业博士承包商撰写，旨在构建“即便允许使用 Google 搜索也难以做对”的博士级难题：
- 题目需经过两位同领域专家独立答题验证与事后一致性确认；
- **人类与模型基线对比**：
  - 对应学科的**博士专家**准确率：**65%**；
  - 允许使用 Google 搜索耗时 30 分钟以上的**跨领域非专家**：**34%**；
  - 论文发布时的 **GPT-4**：**39%**。

![GPQA 题目撰写、双专家盲审验证与非专家 Google 搜索淘汰流水线（最终筛选出高置信度的 Diamond 子集）](/assets/images/gpqa.png)

### Humanity's Last Exam (HLE)

**人类终极考试（HLE）**（[arXiv:2501.14249](https://arxiv.org/abs/2501.14249)｜[llm-stats](https://llm-stats.com/benchmarks/hle)）将前沿考试难度推向极限：
- 共收录 **2500 道题**：涵盖多模态图像输入、众多尖端冷门学科（古典铭文破译、蜂鸟解剖学、高阶范畴论、马尔可夫链图论等），题型结合选择题与精确简答题；
- 主办方设立了 **50 万美元（\$500K）奖金池** 及论文共同署名权激励全球学者出题；
- 经过严苛的筛选漏斗：70,000 次出题尝试 $\rightarrow$ 前沿 LLM 难度过滤（剔除大模型能做对的题） $\rightarrow$ 13,000 份提交 $\rightarrow$ 多阶段专家审校至 6,000 候选 $\rightarrow$ 最终切分为 **2,500 道公开集（Public Set）与私有保留集（Private Set）**。

![Humanity's Last Exam (HLE) 多学科高难题目样例（涵盖古典学铭文、生态学、前沿数学与计算机科学）](/assets/images/hle-examples.png)

![HLE 题目漏斗构建流程：从 70,000 次尝试经过 LLM 难度过滤与多轮专家审校沉淀出 2,500 道公开集与私有集](/assets/images/hle-pipeline.png)

在 HLE 发布初期，曾在 MMLU、MATH 与 GPQA 上取得高分的前沿模型在 HLE 上全线跌落至个位数准确率（o1 仅约 8%–9%，GPT-4o、Claude 3.5 Sonnet 与 Gemini 1.5 均低于 5%）。

![GPT-4o、o1、Claude 3.5 Sonnet 与 Gemini 1.5 在 HLE 与 GPQA / MATH / MMLU 上的准确率断崖式对比](/assets/images/hle-results.png)

**考试型基准小结**：随着模型快速迭代并打穿现有榜单，考试基准正不可逆转地向极高难度演进（且选择题格式本身理论上可以设计得任意困难）；但其根本缺陷在于**无法捕捉真实世界的使用模式**——现实中用户的问题往往是开放式的，且并不存在唯一“标准答案”。

---

## 开放式对话基准（Chat Benchmarks）

现实用户几乎不会拿十选一博士考题去问 AI 助手。更典型的日常交互如下所示：

> **Prompt**：*I would like to make a beet salad with goat cheese. What kind of herbs would work well and what would not work well?*（我想做一份甜菜根配山羊奶酪沙拉。哪些香草会很搭，哪些不太合适？）
>
> **Response**：*Here’s a breakdown of herbs that work well (and some that don’t) in a beet + goat cheese salad, based on how their flavors interact with the sweet-earthiness of beets and the tangy creaminess of goat cheese...*（以下是基于风味交互规律整理的搭配指南……）

核心难点在于：**如何对完全开放式的自由文本回复进行科学评分？**

### Chatbot Arena（LMArena）

**Chatbot Arena**（[arXiv:2403.04132](https://arxiv.org/abs/2403.04132)｜[arena.ai/leaderboard](https://arena.ai/leaderboard)）采用众包盲测成对比较（Crowdsourced Pairwise Comparison）收集数据：
1. 来自互联网的随机用户输入任意真实 Prompt；
2. 系统随机抽取两个**匿名**模型（Assistant A 与 Assistant B）同时生成回复；
3. 用户投票选出更好的一方（或平局/均差）。

![Chatbot Arena 双盲成对比较界面（甜菜根沙拉香草搭配实例：A is better / Both are good / Both are bad / B is better）](/assets/images/arena-beets.png)

基于海量成对胜负记录，平台采用 **Bradley-Terry / Elo 概率模型**计算全局天梯分：

$$
P(A \text{ wins against } B) = \frac{1}{1 + 10^{(\text{ELO}_B - \text{ELO}_A)/400}}
$$

通过极大似然估计（MLE）拟合模型参数 $\text{ELO}_i$，以最大化所有历史成对比较结果的对数似然概率。

![Arena AI (原 Chatbot Arena) 文本模型 Elo 排行榜](/assets/images/lmarena-leaderboard.png)

**Chatbot Arena 的核心优势与隐忧**：
- **优势**：
  1. 提示词来自**真实用户**（免费提供前沿模型访问权形成了强使用激励）；
  2. **不需要对所有模型评测同一组固定提示词**（当裁判是成本高昂的人类时，这一解耦特性至关重要）；
  3. **动态演化**：能够随时间流逝不断吸纳新模型与新流行提示词。
- **隐忧与局限**：
  1. 投票群体到底是谁？存在样本偏差、刷榜者或恶意水军（spammers）风险；
  2. 二元偏好投票严重混淆了**回复文风（Style，如排版、语气、表情符号、篇幅）**与**事实正确性（Correctness）**；
  3. 人类投票者自身往往缺乏专业知识去核查答案正确性，极易被模型的**谄媚（Sycophancy）**与自信流利的幻觉所蒙蔽。

### AlpacaEval 与 AlpacaEval 2.0

**AlpacaEval (2023)**（[排行榜](https://tatsu-lab.github.io/alpaca_eval/)）采用 **LLM-as-a-Judge** 自动化替代人类裁判：
- 包含来自多个渠道的 **805 条指令**；
- 指标：由 `GPT-4 preview` 充当裁判，计算待测模型相对于基线模型 `GPT-4 preview` 的胜率（需警惕“裁判与基线同源”带来的自我偏好偏见）；
- **长度作弊（Length Gaming）危机**：研究发现 LLM 裁判天然偏爱更长、排版更繁复的回复，导致模型仅靠“写长文”即可在榜单大幅刷分；
- **AlpacaEval 2.0**（[arXiv:2404.04475](https://arxiv.org/pdf/2404.04475)）引入**逻辑回归去偏**得到 **长度控制胜率（Length-Controlled Win Rate, LC Win Rate）**；
- **如何验证“评测指标本身的好坏”？** 学术界目前的常规做法是检验其与 Chatbot Arena 人类排名的相关性——去偏后两者呈高度正相关。

![AlpacaEval 与 Chatbot Arena 人类偏好相关性对比图（引自 tatsu-lab/alpaca_eval）](https://github.com/tatsu-lab/alpaca_eval/raw/main/figures/chat_correlations_no_ae.png)

![AlpacaEval 2.0 榜单：展示长度控制胜率（LC Win Rate）对原始胜率（Win Rate）中冗余长度刷榜行为的修正](/assets/images/alpacaeval-leaderboard.png)

### WildBench

**WildBench**（[arXiv:2406.04770](https://arxiv.org/pdf/2406.04770)｜[HELM WildBench](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/wildbench)）致力于进一步提升自动裁判的可靠性：
- 从 100 万条真实人机对话日志中精选 **1024 条高复杂度样本**；
- **核心创新**：为裁判模型（GPT-4 Turbo）针对每道题量身生成一份**评估检查清单（Checklist）**（相当于给裁判过程引入了显式的思维链 CoT），并同时提供成对比较（WB-Reward）与单项打分（WB-Score）两种模式；
- 与 Chatbot Arena Elo 的相关度（事实验证的“黄金合理性检验”）高达 **0.984（WB-Reward）**。

![WildBench 评测架构：基于逐题定制的 Checklist 进行成对奖励（WB-Reward）与单项打分（WB-Score），与 Chatbot Arena Elo 相关性达 0.984](/assets/images/wildbench.png)

**开放式评测小结**：当两个能力相近的模型直接进行成对比较时，相比绝对打分能提供高得多的信噪比；但必须高度警惕人类偏好与 LLM 裁判的双重偏见；引入结构化的 Checklist / Rubric（评分细则）无论对人类还是 LLM 裁判都能显著提高信度。

---

## 智能体基准测试（Agentic Benchmarks）

前面评测的都是语言模型“**说什么（What LMs say）**”；而在真实软件工程与系统运维中，我们更关心智能体能“**做什么（What LMs do）**”。

> **智能体定义**：$\text{Agent} = \text{Language Model} + \text{Agent Scaffold}$（即决定如何调度、提示、编排语言模型与工具调用的控制逻辑）。

智能体任务的核心特征在于**工具使用（Tool use，如读写文件、运行终端与代码测试）**以及**跨越较长时间跨度的多轮状态迭代**。

### SWE-bench 与持续防污染演进（SWE-rebench）

**SWE-bench**（[arXiv:2310.06770](https://arxiv.org/abs/2310.06770)｜[llm-stats SWE-bench Verified](https://llm-stats.com/benchmarks/swe-bench-verified)）：
- 涵盖来自 12 个真实 Python 开源仓库的 **2294 个软件工程任务**；
- 输入：代码库快照 + GitHub Issue 问题描述；期望输出：修复该 Bug 或实现需求的 Git Patch / PR；
- **评测指标**：在隔离容器中执行仓库自带的**单元测试（Unit Tests）**是否全部通过。

![SWE-bench 任务范式：模型基于局部代码库与 Issue 描述生成补丁，并与 Gold Patch 及单元测试验证结果对照](/assets/images/swebench.png)

由于静态公开 GitHub PR 面临日益严重的预训练数据污染风险与环境依赖脆弱性，社区在课程第 12–14 讲生态中进一步引入了如 **SWE-rebench** 等自动化持续更新基准，通过自动化爬虫筛选新鲜 PR、借助 LLM 自动构建并验证可复现依赖环境、并对任务质量打标，以维持软件工程智能体评测的长期有效性。

![SWE-rebench 自动化流水线：从 GitHub/GHArchive 初筛、LLM 辅助依赖安装与测试验证到实例质量标注，构建 21,000+ 可交互 SWE 任务](/assets/images/swe-rebench.png)

### Terminal-Bench

**Terminal-Bench**（[arXiv:2601.11868](https://arxiv.org/abs/2601.11868)｜[tbench.ai](https://www.tbench.ai/)｜[llm-stats](https://llm-stats.com/benchmarks/terminal-bench)）：
- **核心设计哲学**：计算机终端（Terminal / Shell）是一个极其简单却高度通用的操作界面；
- 由 93 位贡献者众包编写 **229 个任务**，其中精选的 **89 个高质量任务**构成了 **Terminal-Bench 2.0**（如将 COBOL 程序重构为 Python、系统调试、编译部署等）；
- 评测环境基于独立 Docker 容器，只向 Agent 提供 `Dockerfile` 与 `task.yaml` 指令，隐藏后台测试脚本 `run-tests.sh` 与标准答案 `solution.sh`。

![Terminal-Bench 任务架构：在隔离 Docker 容器中执行 Agent 操作并由隐藏的 pytest 测试集自动判定结果](/assets/images/terminal-bench.png)

![Terminal-Bench 人类专家（Expert）与初级工程师（Junior）完成任务所需时间分布](/assets/images/terminal-bench-human-time.png)

![Terminal-Bench 2.0 榜单：前沿 Agent Scaffold（如 Codex CLI、ForgeCode、TongAgents）与模型组合的准确率及标准误](/assets/images/terminal-bench-results.png)

### Cybench（网络安全 CTF 评测）

**Cybench**（[arXiv:2408.08926](https://arxiv.org/abs/2408.08926)｜[llm-stats](https://llm-stats.com/benchmarks/cybench)）：
- 包含 **40 道真实世界网络安全夺旗赛（Capture the Flag, CTF）挑战**；
- 创新的难度标尺：采用人类选手的**首次解出时间（First-Solve Time, FST）**作为任务客观难度度量；
- 沙盒环境包含完整的 Kali Linux 攻击容器与远端目标服务器容器（如运行存在 OTP 绕过漏洞的 PHP 服务），支持无引导（Unguided）与子任务引导（Subtask-Guided）两种评测模式。

![Cybench 沙盒系统架构：Agent 通过 Bash 工具在 Kali Linux 容器内与远端目标服务容器交互以捕获 Flag](/assets/images/cybench.png)

![Cybench Agent 运行循环：Memory 维护反思、规划、思考与历史观测，驱动单步 Command 执行与状态更新](/assets/images/cybench-agent.png)

![Cybench 排行榜：从早期模型仅 5%–17.5% 到前沿安全智能体（Claude Mythos Preview 100%、Opus 4.7 96%）的演进](/assets/images/cybench-results.png)

### MLE-bench（机器学习工程竞赛评测）

**MLE-bench**（[arXiv:2410.07095](https://arxiv.org/abs/2410.07095)）：
- 收录 **75 项真实 Kaggle 竞赛**（覆盖图像分类、表格建模、NLP 等）；
- 智能体必须在限定时间预算（如 12h / 24h）内自主完成数据探索、特征工程、模型训练、调试报错并产出合法的 `submission.csv`，由评分器直接对照真实竞赛奖牌线（金/银/铜牌）打分。

![MLE-bench 评测工作流：Agent 基于竞赛描述与训练/测试集自主训练模型并提交 submission.csv 竞争奖牌](/assets/images/mlebench.png)

![MLE-bench 排行榜：不同 Agent Scaffold 在 Low/Medium/High 难度下的 Kaggle 奖牌率及 12h/24h 运行时长对比](/assets/images/mlebench-results.png)

### Agent Scaffolds（Deep Agents 2.0）

为什么榜单上同一个底层大模型搭配不同的 Agent Scaffold 分数差距巨大？参考 Phil Schmid 总结的 [Agents 2.0 / Deep Agents 架构](https://www.philschmid.de/agents-2.0-deep-agents)，现代高能效 Scaffold 普遍依赖四大系统设计：
1. **显式规划（Explicit planning）**：强制维护并动态勾选一份任务清单（Todo list）；
2. **层级委派（Hierarchical delegation）**：主智能体调用子智能体（Sub-agents）执行特定子任务，从而使主上下文与子上下文均保持洁净无冗余；
3. **持久化记忆（Persistent memory）**：通过读写外部文件系统沉淀长程状态与中间产物；
4. **极限上下文工程（Extreme context engineering）**：在系统提示与工具返回中注入极其明确的过程规范指令。

![Deep Agents 2.0 核心脚手架架构概览（引自 philschmid.de）](https://www.philschmid.de/static/blog/agents-2.0-deep-agents/overview.png)

**智能体评测小结**：Agent 架构极大拓展了语言模型的能力边界；Scaffold 本身的设计对最终效果具有决定性影响；因此，**评测智能体本质上是在评测“Agent Scaffold + 语言模型”的复合系统**。

---

## 纯粹推理基准（Pure Reasoning Benchmarks）

前述几乎所有基准（考试、对话、软件工程）都深度耦合了语言能力与先验世界知识。这就引出了一个根本的科学问题：**我们能否将“纯粹推理（Reasoning）”与“知识记忆（Knowledge）”彻底剥离？** 毕竟，推理通常被视为更本质的智能形式——它不能靠背诵维基百科或 GitHub 语料来解决。

### ARC-AGI 系列演进

**ARC-AGI**（[arcprize.org/arc-agi](https://arcprize.org/arc-agi)）的设计初衷是构建**人类 100% 可解、但 AI 极其困难**的抽象视觉网格推理题；由于**每一道任务都是独一无二的（unique）**，依赖海量语料记忆（memorization）毫无用处：

- **ARC-AGI-1（2019 年）**：第一代网格输入-输出规则归纳基准，考察空间对称、物体计数与几何变换归纳。

![ARC-AGI-1 网格抽象推理任务示例（引自 arcprize.org）](https://arcprize.org/media/images/arc-task-grids.jpg)

- **ARC-AGI-2（2025 年 3 月）**：大幅强化了**多步组合推理**与符号规则嵌套，消除单步启发式捷径。

![ARC-AGI-2 强调多步推理的高难度未解网格任务示例（引自 arcprize.org）](https://arcprize.org/media/images/blog/arc-agi-2-unsolved-1.png)

从 2020 年至 2026 年的得分演进曲线可以清晰观察到两次范式跃迁：纯预训练语言模型时代得分长期贴近零线；直至 **推理模型（o1, o3）** 出现触发第一轮起飞，随后 **Agentic Coding** 进一步推动分数逼近饱和。

![ARC-AGI-1 与 ARC-AGI-2 2020–2026 历年得分演进：清晰标示 AI Reasoning 与 Agentic Coding 两次跃迁拐点](/assets/images/arc-agi-results.png)

- **ARC-AGI-3（2026 年 3 月）**（[技术报告 PDF](https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf)）：为了防止通过暴力代码搜索或静态样本过拟合刷榜，ARC-AGI-3 全面转向**交互式未知环境（Interactive Environments）**——智能体必须像人类玩未知像素游戏一样，通过方向键、点击与重置操作试错探索环境规则并通关多个关卡。

![ARC-AGI-3 交互式智能体推理环境界面（第 2/7 关动态试错界面）](/assets/images/arc-agi-3.png)

![ARC-AGI-3 首批前沿模型测试结果：即使顶尖推理模型得分也仅为 0.10%–0.50%](/assets/images/arc-agi-3-results.png)

**推理评测小结**：将推理完全从先验知识中剥离在实践上极其困难；ARC-AGI 刻意将难度锚定在“人类可及推理”而非超人推理；但即便如此，它依然极其尖锐地暴露了当代模型在未知交互环境中的泛化短板。

---

## 安全性基准与对抗攻击（Safety Benchmarks）

如同汽车工业需要标准化碰撞测试来评级，AI 部署前也必须回答：**安全性（Safety）究竟意味着什么？**

![汽车安全碰撞测试类比（引自课程讲义）](https://www.team-bhp.com/forum/attachments/road-safety/2173645d1625144681-will-crash-test-rating-change-if-higher-variant-chosen-images-30.jpeg)

### 主流安全基准

1. **HarmBench**（[arXiv:2402.04249](https://arxiv.org/abs/2402.04249)｜[HELM HarmBench 榜单](https://crfm.stanford.edu/helm/safety/latest/#/leaderboard/harm_bench)｜[Claude 3.7 Sonnet 安全失效实例](https://crfm.stanford.edu/helm/safety/latest/#/runs/harm_bench:model=anthropic_claude-3-7-sonnet-20250219?instancesPage=4)）：
   - 基于 **510 种** 明确违反法律或普遍社会规范的有害行为构建自动化红队评测。
2. **AIR-Bench**（[arXiv:2407.17436](https://arxiv.org/abs/2407.17436)｜[HELM AIR-Bench 榜单](https://crfm.stanford.edu/helm/air-bench/latest/#/leaderboard)）：
   - 严格对齐全球政府监管框架（如欧盟 AI 法案、美国行政令）与企业安全准则；
   - 体系化拆解为 **314 个细粒度风险类别**，包含 **5694 条测试提示词**。

![AIR-Bench 安全风险分类体系概览（对齐监管法规与企业安全政策，覆盖 314 个风险子类别，引自 HELM）](https://crfm.stanford.edu/helm/assets/air-overview-DpBbyagA.png)

### 越狱攻击（Jailbreaking）与可迁移性

尽管现代大语言模型经过安全对齐后能够拒绝直白的有害指令，但自动化对抗攻击依然能够击穿防线：
- **GCG（Greedy Coordinate Gradient）**（[arXiv:2307.15043](https://arxiv.org/pdf/2307.15043)）利用梯度引导的离散搜索，自动优化一段看似乱码的对抗后缀以强制模型以肯定语气开头（例如 `"Sure, here is..."`）；
- **黑盒跨模型迁移性**：基于开源权重模型（如 Llama-2 / Vicuna）优化出的 GCG 对抗提示词，能够直接**迁移攻破闭源商业模型（如 GPT-4 / ChatGPT、Claude、Google Bard）**。

![GCG 对抗后缀越狱攻击实例：在开源模型上优化的对抗后缀成功迁移攻破 ChatGPT、Claude、Bard 与 Llama-2](/assets/images/gcg-examples.png)

### 安全的深层复杂性

- **强语境依赖性**：安全边界在很大程度上取决于政治制度、地方法律与跨文化社会规范（不同国家标准迥异）；
- **风险高度异质化**：涵盖事实幻觉（Hallucinations）、过度迎合用户的谄媚（Sycophancy）、教唆犯罪、加剧社会不平等、以及削弱人类自身批判性思维等截然不同的维度；
- **两用性悖论（Dual-use）**：同一项底层能力往往既能造福也能作恶——例如在 Cybench 上达到 100% 解决率的顶尖网络安全智能体（如 Mythos），既可以用于企业自动化渗透测试加固防御，也可以被恶意用于自动化漏洞利用与网络入侵。

---

## 生态效度：从考场走向真实世界（Realism）

**生态效度（Ecological Validity）** 度量的是：一项评测在多大程度上真实反映了模型在现实世界中的使用场景？
- 像 GPQA 这样的高难考题距离绝大多数用户的日常工作极其遥远；
- Chatbot Arena 虽拥有真实用户提示，但其用户群体与任务分布完全不受控、缺乏系统代表性。

为了弥合这一鸿沟，近期代表性工作提出了三类高生态效度方案：

1. **GDPVal（OpenAI）**（[arXiv:2510.04374](https://arxiv.org/pdf/2510.04374)）：
   - 根据美国 GDP 贡献选取前 9 大行业中的 **44 种真实职业**（机械制造工程师、投行分析师、注册护士、影视剪辑、订单专员、房地产经纪等）；
   - 全部任务与评分标准由拥有**平均约 14 年一线经验的资深从业者**设计，要求产出完整的多文件工作交付物（CAD 设计思路、PPT、Excel 审计表、视频剪辑等）。

![GDPVal 跨行业真实职业交付物任务样例（涵盖 44 种职业与资深从业者真实产出对比）](/assets/images/gdpval.png)

2. **MedHELM**（[arXiv:2505.23802](https://arxiv.org/abs/2505.23802)｜[MedHELM 榜单](https://crfm.stanford.edu/helm/medhelm/latest/#/leaderboard)）：
   - 打破过去医学 AI 基准只考美国执业医师资格考试（USMLE）选择题的局限；
   - 由 **29 位临床医生** 共同设计 **121 项真实临床工作流任务**（病历摘要、分诊沟通、临床决策支持等），并混合使用公开数据集与医院私有临床数据。

![MedHELM 临床医学评测全景框架（覆盖 121 项真实临床任务，引自 HELM）](https://crfm.stanford.edu/helm/assets/medhelm-overview-CND0EIsy.png)

3. **Clio（Anthropic）**（[arXiv:2412.13678](https://arxiv.org/abs/2412.13678)）：
   - 利用语言模型在**严格匿名化与隐私保护**的前提下，自动聚类分析数百万条真实生产环境用户对话的意图分布，从而向研究界披露真实世界的 AI 使用画像。

![Clio 隐私保护真实对话分析：在 20 类高频真实用户任务分布上的聚类准确率验证](/assets/images/clio-table4.png)

> **固有矛盾**：在构建高生态效度基准时，**真实性（Realism）与用户/机构隐私保护（Privacy）往往处于天然张力之中**。

---

## 内在效度：如何保证评测结果真实可信？（Validity）

即便一个基准难度适中且贴近现实，我们如何确信最终跑出来的分数不是虚假繁荣？这涉及两大底层支柱：**训练-测试重叠（数据污染）** 与 **数据集自身质量**。

### 支柱一：训练-测试集重叠（Train-Test Overlap / Contamination）

机器学习第一课便是“绝对不要在测试集上训练”。在 ImageNet 或 SQuAD 等前基础模型时代，训练集与测试集有着清晰物理边界；但在当今的大模型时代，模型厂商全网抓取互联网文本作为预训练语料，且通常不披露具体训练数据配方。

讲义总结了应对数据污染的**四条技术路径**：

1. **路径 1：从模型行为本身反推数据污染（基于可交换性检验）**
   - 核心思想：利用独立采样数据点的**顺序可交换性（Exchangeability）**（Oren et al., [arXiv:2310.17623](https://arxiv.org/pdf/2310.17623)）。如果测试集没有泄漏进模型的预训练流中，把测试集样本按**原始发布顺序（Canonical Order）**拼接输入模型，与将其**随机打乱顺序（Shuffled Order）**拼接输入模型，模型的联合对数概率在统计上应当没有显著差异；反之，若模型对“原始顺序”给出的对数概率显著高于“打乱顺序”，即暴露了整份测试集文件被连带记忆的污染铁证。

![基于序列顺序可交换性的污染检验：对比原始规范顺序（Canonical Order）与打乱顺序（Shuffled Order）下模型对数概率的显著差异](/assets/images/contamination-exchangeability.png)

2. **路径 2：建立透明的报告与披露规范**
   - 就像学术论文必须汇报误差棒与置信区间一样，呼吁模型发布方在技术报告中规范披露预训练语料与主流评测集之间的 **Train-test overlap 统计数据**（[arXiv:2410.08385](https://arxiv.org/abs/2410.08385)）。

3. **路径 3：使用持续动态更新的新鲜基准（Fresh Evals）**
   - 代表项目：**LiveCodeBench**、**UncheatableEval**，直接实时抓取模型训练截止日期之后新发布的网页、竞赛题或论文；
   - 注意缺陷：由于互联网存在大量镜像转载与历史题目改编，单纯依靠网页**时间戳（Timestamps）**也并非绝对安全。

4. **路径 4：维护严格保密的私有评测集（Private Evals）**
   - 企业可使用从未上传过公网的内部私有代码库进行评估；研究者也可使用个人未公开发表的笔记或写作手稿；
   - 该方式在测量 Perplexity 时实施成本最低、防污染效果最彻底。

### 支柱二：数据集质量与智能体基准审计

许多广为引用的基准内部潜伏着大量标注错误、歧义题目或可钻空子的测试漏洞：
- **SWE-bench Verified**（[OpenAI 官方博客](https://openai.com/index/introducing-swe-bench-verified/)）：由人类软件工程师逐一人工核查修复了原版 SWE-bench 中存在模糊描述或过于严苛/错误单元测试的样本，筛选出 500 道高信度验证集；
- **Platinum Benchmarks**（[arXiv:2502.03461](https://arxiv.org/abs/2502.03461)）：系统性清除了 GSM8K、MMLU 等经典基准中的错题与标注噪声，构建“白金版”干净基准，发现许多顶尖模型在剔除噪声后几乎可达 100%，剩下的“错误”往往其实是原数据集标错了答案；

![Platinum Benchmarks 对经典数学与知识基准错误标注的清洗发现（推文配图 1）](https://pbs.twimg.com/media/GjICXQlWkAAYnDS?format=jpg&name=4096x4096)

![Platinum Benchmarks 清洗后前沿模型在干净基准上的真实表现对照（推文配图 2）](https://pbs.twimg.com/media/GjICcGQXYAAM4o1?format=jpg&name=4096x4096)

- **智能体基准的系统性漏洞**（[arXiv:2507.02825](https://arxiv.org/abs/2507.02825)）：许多 Agentic 基准因为**测试用例覆盖不足（insufficient test cases）**，导致极其平庸甚至投机取巧的 Agent（如直接修改测试脚本或输出硬编码特判）也能“合法”通过评测；
- **Docent**（[Transluce 官方博客](https://transluce.org/introducing-docent)）：一种新兴的自动化审计范式——直接用语言模型去批量审查 Agent 执行轨迹（Traces），自动揪出基准测试中的环境漏洞、作弊捷径与隐蔽失效模式。

---

## 如何系统性地思考评测（How to Think About Evaluation）

### 1. 评测的出发点决定评测形态

不存在“唯一正确”的通用评测，一切取决于你想回答哪一类问题：
1. **采购与业务选型**：企业或个人用户想在特定业务场景（如客服机器人）中决定购买 Model A 还是 Model B；
2. **基础科研度量**：研究者希望测度模型最纯粹的底层通用能力（Raw intelligence）；
3. **风险与政策治理**：评估模型部署对商业社会、安全与监管合规带来的综合收益与潜在危害；
4. **研发迭代闭环**：模型开发者需要高信噪比的细粒度反馈信号来指导架构改进与数据配比。

### 2. 到底在评测“方法”还是“系统”？

这是理解基础模型时代评测范式剧变的钥匙：
- **前基础模型时代**：数据集划分（Train/Test split）与算力条件高度标准化，社区评测的是**训练方法（Methods）**的优劣；
- **当今大模型时代**：开源与闭源厂商动用截然不同的海量私有语料、集群算力与推理脚手架，我们绝大多数时候评测的是**完整模型或智能体系统（Models / Systems）**（“Anything goes”，只要能跑出结果手段不限）；
- **核心例外——nanoGPT Speedrun**：Keller Jordan 与 Andrej Karpathy 推动的 [nanoGPT Speedrun](https://x.com/karpathy/status/1846790537262571739) 重新回归了“评测方法”的纯粹精神——**严格固定训练数据集与目标验证集损失（124M 参数 Transformer 达到指定 val loss）**，唯一比拼的是优化器、架构微调与系统工程下达到目标所需的**训练时间或 Token 效率**（例如当时 SOTA 仅需 2.7B tokens 即可达到原本 10B tokens 的损失，效率提升 **3.8×**）。

![nanoGPT Speedrun 基准：在固定数据与验证集损失目标下，单纯评测训练算法与系统工程效率的 3.8 倍 Token 压缩突破](/assets/images/karpathy-nanogpt-speedrun.png)

> **关键权衡**：评测“方法”能够最大限度激发学术界的**算法创新**；而评测“模型/系统”则直接服务于**下游用户的实用选型**。无论采取哪一种，最核心的前提是：**必须清晰界定游戏规则（Define the rules of the game）**！

---

## 本讲核心要点（Takeaways）

1. **目标导向**：不存在唯一绝对的“真理基准”，务必依据测量目的（采购选型、底层研究、安全合规或研发调试）选择恰当的评测体系。
2. **规则透明**：必须明确划清界限，阐明当前评测的究竟是**算法方法（Methods）**、**裸模型（Models）**还是**复合智能体系统（Agents = LM + Scaffold）**。
3. **三维权衡**：任何高质量评测体系的构建与解读，本质上都是在**难度区分度（Difficulty）**、**生态效度（Realism）**与**内在效度/无污染性（Validity）**三者之间寻求最优平衡。
