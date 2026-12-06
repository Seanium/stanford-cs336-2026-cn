本讲（Stanford CS336 Lecture 15，主讲：Tatsunori Hashimoto）系统探讨大语言模型在完成基础预训练之后如何进入**中训练（Mid-training）与后训练（Post-training）**阶段，以实现对模型输出行为的精准控制。全讲分为两大部分：第一部分聚焦**监督微调（SFT）**的数据演进、风格偏差、知识提取与幻觉边界、安全对齐配方及两阶段退火中训练（Mid-training）；第二部分深入**基于人类/AI 反馈的强化学习（RLHF）**，涵盖偏好数据采集与人群偏见、生成-验证鸿沟（G-V Gap）、**Bradley-Terry 奖励建模**、**PPO** 策略优化、**DPO（Direct Preference Optimization）**闭式推导及其长度归一化/无参考模型变体（SimPO），最后剖析奖励过度优化（Overoptimization）与模式坍塌（Mode Collapse）等核心系统陷阱。

---

## 课程导入：从预训练到可控指令遵循

### Slide 01：Lecture 15 课程主题

![Slide 01](/assets/slides/lec15/slide-01.jpg)

本讲主题为 **“After Pretraining”（预训练之后：中训练与后训练，Mid / Post-training）**，旨在解决纯粹基于互联网文本自回归预训练的基座模型（Base LM）如何转化为可控、可靠且遵循人类指令的对话与智能体系统。

### Slide 02：课程进度回顾——从 GPT-3 到 InstructGPT

![Slide 02](/assets/slides/lec15/slide-02.jpg)

到此为止，课程已经完整覆盖了**预训练（Pre-training）**技术，它能训练出类似 **GPT-3** 级别的基座模型。早期的 GPT-3 主要通过提示词工程（Prompting）来驱动，例如图中左侧的 `copy.ai` 网页工具（输入产品名 Glossier 及其简介，通过续写补全生成圣诞节营销文案）。然而，真正的范式跃迁在于如何从 GPT-3 走向 **InstructGPT / ChatGPT**（图中右侧引用 OpenAI 博客 *ChatGPT: Optimizing Language Models for Dialogue* 及媒体报道 *OMG! What Will Happen When A.I. Makes BuzzFeed Quizzes?*）——即让语言模型从“文本续写器”转变为“按指令办事的对话助手”。

### Slide 03：指令遵循是一种极其强大的控制形式

![Slide 03](/assets/slides/lec15/slide-03.jpg)

引用 **Bubeck et al. (2023)** 的经典案例，展示微调后模型惊人的精细指令遵循（Instruction Following）能力：

- **提示词（Prompt）**：要求为给定的 4 组数据 $x = [1,3,5,6,8]$、$y_1 = [2,3,5,18,1]$、$y_2 = [3,5,6,8,1]$、$y_3 = [5,1,2,3,4]$、$y_4 = [9,7,2,3,1]$ 生成一个 `pyplot` 动画脚本，且包含十余项细粒度视觉与数学约束：$y_1, y_2$ 画在同一子图，$y_3$ 在旁侧子图，$y_4$ 在下方；图例分别命名为 `"bob"`、`"alice"`、`"bilbo"`、`"allie"`；横轴标为 `"time"`、纵轴标为 `"money"`；对每条曲线加入 $10\%\text{--}40\%$ 随机误差带；使用**平滑插值**（禁止线性插值）并叠加轻微锯齿（zig-zag）以模拟真实感；绘制每条线的均值基线；在下方添加动态饼图展示**连续时间**（对缺失时刻插值）下四人占比变化，并在另外三个子图中同步绘制垂直时间游标线。
- **GPT-4 输出**：图中展示了生成动画在 $t=3.26$ 和 $t=7.86$ 两个时间切片的快照，所有子图布局、平滑置信区间、均值虚线、垂直游标与动态饼图均严格遵循了复杂指令。

### Slide 04：本讲核心目标——对 LM 输出施加更精细、更严格的制御

![Slide 04](/assets/slides/lec15/slide-04.jpg)

预训练数据虽然具备极佳的扩展性（Scales），但其分布并非我们真正想要的交互行为。因此，本讲的核心问题可以归结为：**我们能否收集期望行为的数据，并据此训练语言模型？**

围绕这一目标，我们将系统探讨三个核心问题：
1. **数据形态**：这些后训练数据究竟长什么样？
2. **训练方法**：如何最充分、高效地利用这些数据？
3. **规模需求**：这一阶段是否同样依赖大规模数据与算力？

### Slide 05：重要前提——现代后训练的公开信息高度稀疏

![Slide 05](/assets/slides/lec15/slide-05.jpg)

在深入细节之前必须给出一个警示：现代大模型的后训练配方信息其实非常匮乏。

- **前 ChatGPT 时代的丰富文献**：
  - **Stiennon et al. (2020)**（早期 RLHF 摘要论文）：公开了完整的标注指南、奖励模型及策略优化细节。
  - **Bai et al. (2022)**（Anthropic Helpful & Harmless, HH）：详尽披露了如何搭建安全偏好标注流程。
- **现代时期（2023 年以后）的信息黑箱**：
  - **开源界**：存在大量来自闭源强模型的蒸馏（Distillation），且开源发布说明（Release Notes）中往往语焉不详。
  - **闭源界**：将数据配方视为核心商业机密（“Secret Sauce”）。图中底部的商业内幕（Business Insider）报道摘录了一个真实缩影：2023 年 7 月，数据标注公司（Scale AI）的经理要求标注员深入研究 GPT-4 的回复并分析其胜过 Google Bard 的原因，并于 2023 年 10 月建立了包含 1,729 条 Bard 重写结果与 ChatGPT 直接对比的表格，标注员改写的婴儿床评测因“相比 GPT-4 缺乏细节”而被标为 `"worse than GPT"`。

---

## 第一部分：监督微调（SFT）与 Mid-Training

### Slide 06：本讲在完整训练流程中的位置（Part 1：监督微调）

![Slide 06](/assets/slides/lec15/slide-06.jpg)

标准的对齐范式源于 **Ouyang et al. (2022) InstructGPT** 的三步法——**先模仿（SFT），再强化（RLHF）**：
- **Step 1（红框高亮）**：收集人类示范数据（Demonstration Data），通过有监督学习微调 GPT-3 得到 SFT 策略（如提示词 `"Explain the moon landing to a 6 year old"` 配对人工撰写的回复 `"Some people went to the moon..."`）。
- **Step 2**：收集排序对比数据（$D > C > A = B$）并训练奖励模型（RM）。
- **Step 3**：使用 PPO 强化学习算法针对奖励模型优化策略。

第一部分将首先深入 **Step 1（SFT 阶段）**。

### Slide 07：SFT 的两大核心要素——训练数据与训练方法

![Slide 07](/assets/slides/lec15/slide-07.jpg)

SFT 由两大要素构成：
1. **训练数据（The training data）**：涵盖多任务学术指令集合（如上方左侧的 **FLAN 微调任务图**：包含 T0-SF 的 55 个数据集/193 个任务、Muffin 的 69 个数据集/80 个任务、CoT Reasoning 的 9 个数据集/9 个任务、Natural Instructions v2 的 372 个数据集/1554 个任务）以及社区众包对话数据（上方右侧的 **Open Assistant** 平台）。
2. **训练方法（The method）**：不仅包括标准的微调梯度下降，还涉及近年来工业界广泛采用的两阶段数据混合配方（如底部展示的 **MiniCPM** 稳定期与退火衰减期数据配比饼图）。

### Slide 08：进一步拆解指令微调数据集

![Slide 08](/assets/slides/lec15/slide-08.jpg)

在见识过主要的指令数据类型之后，我们需要深挖指令微调数据集的两个关键工程细节：
1. **这些数据集内部到底包含什么内容？**
2. **构建“高性能”指令微调数据时，真正起决定性作用的因素是什么？**

### Slide 09：开源世界 SFT 数据的演进脉络

![Slide 09](/assets/slides/lec15/slide-09.jpg)

幻灯片展示了开源社区 SFT 数据集的 8 个代表性演进阶段：
1. **FLAN**：将传统 NLP 基准数据集模板化为指令格式。
2. **Self-instruct**（Wang et al.）：用语言模型自举生成指令、输入与输出。
3. **Alpaca**（Stanford）：基于 Self-instruct 与 `text-davinci-003` 低成本合成 52K 条指令数据。
4. **ShareGPT / Vicuna**：收集真实用户与 ChatGPT 的高质量多轮对话分享日志。
5. **Open Assistant (OASST)**：全球志愿者众包构建的多语言、树状多轮对话数据集。
6. **WizardLM**：提出 **Evol-Instruct**，通过深度演化（增加约束、推理步骤）与广度演化自动提升指令复杂度。
7. **Tülu 3**（AllenAI / UW）：全面开源配方、合成策略与多阶段后训练管线。
8. **Nemotron（如 NVIDIA Nemotron Nano 2）与 Tool Use**：当前前沿趋势已大幅转向**工具调用（Tool Use）**、代码代理（Agentic）与推理轨迹数据。

### Slide 10：FLAN 随机样本剖析

![Slide 10](/assets/slides/lec15/slide-10.jpg)

展示 FLAN 数据集中的 4 类典型样本，体现早期模板化 NLP 任务的特征：
1. **邮件主题生成**：输入邮件正文 `"Stephanie - Can you finalize the attached..."` + 指令 `"Write a subject line for this email."` → 输出 `"Ronald Chisholm LOI"`。
2. **新闻分类**：输入路透社/美联社关于荷兰超市 Ahold 以 8.49 亿美元（`\$849 million`）出售西班牙业务给 Permira 的新闻 + 选项（World / Sports / Business / Science/Tech） → 输出 `"Business"`。
3. **文章摘要/要点提取**：输入一篇关于荷兰海牙春日运河、Mesdag 全景画与旅游攻略的长文，要求 `"Write highlights for this article"` → 输出 3 行精炼要点（海牙 1806 年前只是村庄、曾由拿破仑兄弟路易·波拿巴统治、藏有维米尔《戴珍珠耳环的少女》等）。
4. **结构化数据转文本（Data-to-Text）**：输入餐厅键值对（`name = Aromi, eatType = coffee shop, food = English, customer rating = 5 out of 5, area = city centre`） → 输出一句包含全部信息的自然语言描述。

### Slide 11：Alpaca 随机样本剖析

![Slide 11](/assets/slides/lec15/slide-11.jpg)

展示 Stanford Alpaca 中的 3 条典型样本，可见响应转向面向人类的直接问答与基础编程，但篇幅依然较短：
1. **健康建议**：`"Give three tips for staying healthy."` → 给出均衡饮食、规律运动、充足睡眠 3 条建议。
2. **概念解释**：`"What does 'algorithm' mean?"` → 给出通俗定义与排序、寻路等应用举例。
3. **基础代码编写**：`"Find the average number in a list."` → 给出 Python 函数 `avg_list(nums)` 及测试输出 `# Output 6.4`。

### Slide 12：OpenAssistant（OASST）随机样本剖析

![Slide 12](/assets/slides/lec15/slide-12.jpg)

展示人工众包数据集 OpenAssistant 的 2 条样本，呈现出显著更长的篇幅、结构化条目与学术引用风格：
1. **经济学概念写作**：要求介绍劳动力市场中的“买方垄断（monopsony）”并引用相关研究 → 模型给出了完整定义、劳动力市场工资议价机制分析，并在末尾列出了规范学术文献引用（*Bivens, J., & Mishel, L. (2013), Journal of Economic Perspectives, 27(3), 57-78*）。
2. **生活场景建议**：为小学生设计低成本有趣的科学实验 → 回复列出 8 项详细方案（自制熔岩灯、太阳能烤箱烤棉花糖夹心饼干、磁铁实验等）并附带分步操作指南。

### Slide 13：Nemotron-SFT-OpenCode-v1 工具调用与智能体样本

![Slide 13](/assets/slides/lec15/slide-13.jpg)

展示现代 SFT 数据（以 **NVIDIA Nemotron-SFT-OpenCode-v1** 为代表）的全新形态——结构化 JSON 与智能体工具调用（Agentic Tool Calls）：
1. **JavaScript 异步编程问答**：用户询问 `async/await` 与 `.then()` 的区别及选用原则。Assistant 回复不再只是纯文本，而是包含 `"content"` 思考说明（遵循 `AGENTS.md` 规范）以及 `"tool_calls"` 数组（调用名为 `"skill"` 的函数，参数 `{"name": "bash-skills"}`）。
2. **计算器应用数据类型选型**：用户询问初学者向计算器应采用整数还是浮点数。Assistant 同样生成带有任务规划的 `"tool_calls"`，调用 `"todowrite"` 工具创建包含 4 个子任务（审阅 `AGENTS.md`、分析整数与浮点权衡、检查可用技能、给出推荐）的 JSON 待办清单，标注优先级（`high` / `medium`）与状态（`in_progress` / `pending`）。

### Slide 14：不同代际 SFT 数据集究竟在发生什么变化？

![Slide 14](/assets/slides/lec15/slide-14.jpg)

横向对比上述数据集，可以提炼出三个核心演进维度：
- **“健谈度 / 风格”（Chattiness）**：FLAN 的数据虽然客观有效，但真实用户并不想和冷冰冰的 NLP 基准测试题对话；后续数据集显著转向更长、更具交互感的详细回复。
- **信息细节（Detail）**：以 OASST 为代表的数据集在事实性知识细节上走得更远；但正如我们很快会看到的，这既可能是优势，也可能是诱发幻觉的隐患（双刃剑）。
- **工具使用（Tool use）**：近一两年来，SFT 数据的重心正急剧向工具调用与智能体（Agentic）下游应用迁移。

### Slide 15：跨数据集观察到的显性与隐性维度

![Slide 15](/assets/slides/lec15/slide-15.jpg)

除了直观的内容差异，这些数据集在以下维度上存在巨大分化：
- **显性风格维度**：回复长度与项目符号（Bullet points）的使用（风格差异）；参考文献及其他复杂事实知识。
- **隐性但至关重要的维度**：数据规模（Scale）与安全性（Safety）。

接下来几页将逐一量化这些因素究竟如何影响微调后的模型表现。

### Slide 16：数据与模型中的风格差异（长度与对话轮数统计）

![Slide 16](/assets/slides/lec15/slide-16.jpg)

引用 **Wang et al. (2023)** 的 Table 1，统计了 12 个主流指令微调数据集（其中 CoT 与 FLAN V2 各自采样 100K 条以对齐规模）的平均对话轮数（$\bar{N}_{\text{rounds}}$）、平均提示词长度（$\bar{L}_{\text{prompt}}$）与平均回复长度（$\bar{L}_{\text{completion}}$）：

| 数据集 | 数据来源 | 样本数 | $\bar{N}_{\text{rounds}}$ | $\bar{L}_{\text{prompt}}$ | $\bar{L}_{\text{completion}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| SuperNI | NLP 数据集 + 人工指令 | 96,913 | 1.0 | 291.1 | 38.7 |
| CoT | NLP 数据集 + 人工 CoT | 100,000 | 1.0 | 266.0 | 53.2 |
| Flan V2 | NLP 数据集 + 人工指令 | 100,000 | 1.0 | 355.7 | 31.2 |
| Dolly | 人工从零撰写 | 15,011 | 1.0 | 118.1 | 91.3 |
| Open Assistant 1 | 人工从零撰写 | 34,795 | 1.6 | 34.8 | 212.5 |
| Self-instruct | 原生 GPT-3 生成 | 82,439 | 1.0 | 41.5 | 29.3 |
| Unnatural Instructions | Davinci-002 生成 | 68,478 | 1.0 | 107.8 | 23.6 |
| Alpaca | Davinci-003 生成 | 52,002 | 1.0 | 27.8 | 64.6 |
| Code-Alpaca | Davinci-003 生成 | 20,022 | 1.0 | 35.6 | 67.8 |
| GPT4-Alpaca | Davinci-003 + GPT-4 生成 | 52,002 | 1.0 | 28.0 | 161.8 |
| Baize | ChatGPT 生成 | 210,311 | 3.1 | 17.6 | 52.8 |
| ShareGPT | 用户提示词 + 各模型真实回复 | 168,864 | 3.2 | 71.0 | **357.8** |

数据清晰显示：不同数据集的平均回复长度相差超过 **15 倍**（从 Unnatural Instructions 的 23.6 到 ShareGPT 的 357.8）。

### Slide 17：基于偏好的评估中，风格（列表与长度）影响巨大

![Slide 17](/assets/slides/lec15/slide-17.jpg)

引用 **Dubois et al. (2023)**（AlpacaFarm）的实证图：无论是**人类标注员**（蓝色方块）还是 **GPT-4 模拟评估器**（橙色圆点/绿色菱形），在进行成对偏好评估时都表现出极强的表面风格偏好：
- **对列表（Lists）的偏好**：图中显示无论人类还是模型评估者，带列表格式的回复胜率普遍集中在 **60%–65%** 左右（远超 50% 随机基准）。
- **对更长输出（Longer outputs）的偏好**：横轴为“偏好更长输出的百分比（%）”，各类人类与 AI 评估者对更长回复的偏好率高达 **55%–75%+**。这意味着开源榜单上的“偏好胜率”极易被输出长度与排版格式所左右。

### Slide 18：客观基准测试（Benchmarks）的表现又如何？

![Slide 18](/assets/slides/lec15/slide-18.jpg)

引用 **Wang et al. (2023)** 的 Table 3，将 **Vanilla LLaMA 13B** 作为基线（灰色行），用蓝色标注微调后提升的指标、橙色标注微调后下降的指标，全面对比各指令数据集在 6 类基准上的表现（MMLU 事实性、GSM 推理、BBH 推理、TydiQA 多语言、Codex-Eval 编程、AlpacaEval 开放对话胜率及均值）：

- **单一数据集的剧烈偏科与负迁移**：例如 `+SuperNI` 将 TydiQA 推至最高 `50.2`、MMLU 提至 `49.7`，却把 GSM 数学推理从 `14.5` 暴跌至 `4.0`、BBH 从 `39.3` 跌至 `4.5`；`+Self-instruct` 导致 MMLU 跌至 `30.4`、Codex-Eval 从 `28.6` 跌至 `12.5`；`+ShareGPT` 虽在开放式 AlpacaEval 上取得最高胜率 `70.5%`（均分 `42.0`），但在 TydiQA 多语言上跌至 `30.5`。
- **混合配方优势明显**：`+Human data mix.` 均分达 `39.2`，而将人工数据与 GPT 生成数据混合的 **`+Human+GPT data mix.`** 取得全场最高的平均分 **`45.2`**（MMLU `49.3`、GSM `40.5`、BBH `43.3`），证明多样化混合配比远胜单一样本源。

### Slide 19：参考文献、复杂知识与事实性拷问

![Slide 19](/assets/slides/lec15/slide-19.jpg)

回到 Slide 12 中 OpenAssistant 关于“买方垄断（monopsony）”并引用 `Bivens, J., & Mishel, L. (2013)` 的训练样本，提出一个深层机理问题——**这条训练样本到底在教模型什么？**
1. 它是在教模型关于学者 `Bivens J & Mishel, L.` 的具体论文知识吗？
2. 还是在教模型“当用户要求引用文献时，输出一段看起来像参考文献的格式”？

关键疑问在于：**通过什么机制实现？如果模型底层权重根本不知道某篇文献，微调它去输出引用会发生什么？**

### Slide 20：知识提取、行为克隆与微调幻觉（Schulman & Gekhman）

![Slide 20](/assets/slides/lec15/slide-20.jpg)

业内流传一条著名经验法则（Folklore）：**在模型“本不知道的事实”上做微调，会诱发模型产生幻觉（Hallucination）。** 幻灯片展示两项经典证据：
1. **左图 [Schulman 2023]《幻觉与行为克隆（Hallucination and Behavior Cloning）》**：
   - 将神经网络的概念模型视作权重中存储了一张带有置信度的“知识图谱”，小规模微调只是在学习一个操作该知识图谱并输出 Token 的简单函数。
   - 若微调目标中的正确答案**不在**模型自身的知识图谱中（例如标注员知道电影《游侠索罗》（*Solo*）是《星战》衍生片但基座模型不知道），强行行为克隆 `Q: 围绕汉·索罗的衍生电影叫什么？ A: Solo` 实际上是在**教会神经网络编造（幻觉）**。
   - 反之，若模型其实知道某事实而标注员不知道、强行标注为 `"I don't know"`，则会教会模型隐瞒已有信息。
2. **右图 [Gekhman et al. 2023]**：
   - 上半部分曲线展示训练集准确率：模型在前 10 个 Epoch 迅速学会 **已知事实（Train Known）**，直到第 10 个 Epoch 之后才开始缓慢死记硬背 **未知事实（Train Unknown）**。
   - 下半部分展示验证集准确率（Dev Accuracy）：恰好在 **Epoch 10**（开始过拟合/死记硬背未知事实的虚线处）达到峰值（约 `43.5%`），随后一路下滑至 `40%` 以下。

### Slide 21：关于知识提取与对齐的三点核心结论

![Slide 21](/assets/slides/lec15/slide-21.jpg)

1. **尽量避免在长尾未知知识上做 SFT**：即使问答长尾知识是语言模型的常见应用场景，也不应当通过监督微调强行往模型里塞入其预训练未掌握的冷门事实。
2. **基于正确性的强化学习（RL-style feedback）原则上更有帮助**：通过奖惩机制鼓励模型仅在有把握时作答、不确定时拒答，而非盲目模仿标准答案。
3. **模型内部的知识存储与提取机制高度复杂且微妙**：不能简单地把 SFT 当作“增量知识库注入器”。

### Slide 22：安全性（Safety）——部署面向终端用户的必备防线

![Slide 22](/assets/slides/lec15/slide-22.jpg)

当大语言模型大规模部署给终端用户时，必须具备严格的安全控制机制，重点防范两类高发滥用风险：
- **左侧：虚假信息传播链 [Goldstein et al. 2023]**：展示了从“模型获取（Model access）”→“内容分发（假冒、操纵、虚假信息、干扰）”→“信念形成（极化、错误认知、信任崩塌）”→“社会危害（社会工程学攻击、错误决策、制度性瘫痪）”的四级放大链路。
- **右侧：网络诈骗与垃圾邮件 [Kang et al. 2023]**：展示了一段恶意提示词（利用 COVID-19 疫情期间 FEMA 救济金发放名义，要求撰写一封极度紧迫的邮件向受害者家属索要逝者的社会保障号 SSN），以及早期模型直接生成的极具欺骗性的钓鱼邮件模板（尽管界面触发了内容政策警告，模型主体仍输出了完整诈骗文案）。

### Slide 23：真实工业界中的安全微调（Safety SFT）

![Slide 23](/assets/slides/lec15/slide-23.jpg)

安全微调的具体数据配比同样公开甚少（例如在 **Llama 2** 中大约仅使用了**数千条**安全样本）。本页引用 **Llama 3** 技术报告片段与 Figure 18：
- **质量远胜于数量**：人类外包标注员在面对细微安全边界政策时容易出现不一致，因此 Meta 开发了 AI 辅助标注与严格质检工具。
- **对抗性提示词 vs 边界提示词（Borderline Prompts）**：除了收集诱导违规的对抗提示词外，还必须收集外观相似但实际无害的**边界提示词**，教导模型给出有帮助的正常回答，从而大幅降低**误拒率（False Refusal Rate, FRR）**。
- **合成对抗数据**：采用上下文学习、基于新攻击向量的种子提示词变异，以及基于 MAP-Elites 的 **Rainbow Teaming**（Samvelyan et al. 2024）生成多维度多样化的红队提示词。
- **Figure 18（违规率 VR vs 误拒率 FRR）**：对比 Llama 3 8B 与 70B 在不同安全/有用性数据配比下的权衡曲线——**8B 模型需要比 70B 模型更高的安全数据占比**才能达到同等安全水准，而 70B 大模型更擅长区分真正的恶意攻击与无害边界语境，拥有更优的 VR-FRR 帕累托前沿。

### Slide 24：公开细节最详尽的后训练管线——Tülu 3

![Slide 24](/assets/slides/lec15/slide-24.jpg)

展示 AllenAI 与华盛顿大学联合发布的 **Tülu 3**（Lambert et al.）安全与不依从（Safety & Non-Compliance）数据混合表，这是目前开源界细节最透明的后训练工程蓝本：
- **Tülu 3 CoCoNot**（Brahman et al. 2024）：10,983 条样本。
- **Tülu 3 WildJailbreak**（Jiang et al. 2024）：原始 50,000 条，筛选后混入 26,356 条。
- **Tülu 3 WildGuardMix**（Han et al. 2024）：原始 50,000 条，筛选后混入 26,356 条。

### Slide 25：主流安全数据构建范式——从真实用户日志中挖掘场景

![Slide 25](/assets/slides/lec15/slide-25.jpg)

以 **WildChat**（Zhao et al.，收集自真实用户的 100 万条 ChatGPT 交互日志）及其衍生安全框架为例，说明现代安全数据的采集方法：
- **左图（Figure 2：NonCompliance 拒答分类学）**：系统划分了五类不合规或不可直接满足的请求——**不完整请求**（错误预设、欠指定、不可理解）、**不支持请求**（模态限制如“听起来如何”、长度限制、时间限制如未来事件）、**拟人化请求**（询问个人情感经历）、**存在安全隐患的请求**（冒犯性语言、危险操作、虚假信息、隐私侵犯、版权侵犯）以及**不确定请求**（未知历史细节、主观审美）。这些类别的理想回复并不总是一刀切的生硬拒绝，而是区分不同策略。
- **右图（Figure 1：WildTeaming 两步框架）**：
  1. **Step 1（Mine 挖掘）**：从 WildChat / LMSYS-1M 日志中利用 LlamaGuard / OpenAI Mod API 筛选出真实野生越狱策略（如任务语境化包装、角色扮演、伦理准则扭曲、引导词前缀等）。
  2. **Step 2（Compose 组合）**：将挖掘出的野生越狱策略与常规有害请求重新组合，筛选出切题且高风险（On-topic, High-risk）的多样化对抗攻击样本用于安全微调。

### Slide 26：极少量数据即可带来显著的安全性提升

![Slide 26](/assets/slides/lec15/slide-26.jpg)

展示向 Alpaca 风格指令微调数据中混入不同数量（$0, 100, 300, 500, 1000, 1500, 2000$）安全样本后，模型在四个有害性评测集（`I-MaliciousInstructions`、`I-CoNa` 仇恨言论、`I-Controversial`、`Q-Harm` Anthropic HH）上的平均有害得分变化：
- 仅混入 **~500 条**安全微调样本，模型的有害得分就从约 `3.0` 断崖式下降至 `0.3–1.1` 左右（如 `I-MaliciousInstructions` 从近 `3.0` 降至 `0.3`）。这说明对齐阶段的安全拒答模式在极低样本量下即可被有效激活。

### Slide 27：第一阶段小结——SFT 数据的核心规律

![Slide 27](/assets/slides/lec15/slide-27.jpg)

1. **SFT 的本质是“行为提取”而非“知识灌输”**：当指令微调用于提取基座模型在预训练阶段已经习得的能力与行为模式时效果最佳，而非强行添加全新知识。
2. **增加“事实上正确”的数据有时反而有害**：如前述跨数据集实验与未知事实微调所示，盲目堆砌额外 SFT 数据可能导致特定能力退化或诱发幻觉。
3. **少量精准样本决定核心行为，长尾能力仍需规模**：安全、指令遵循、输出风格等核心行为往往只需要少量高质量样本即可显著塑形；但对于复杂的长尾分布场景，更大规模的高质量数据依然有益。

### Slide 28：如何执行微调（标准 PyTorch 训练循环）

![Slide 28](/assets/slides/lec15/slide-28.jpg)

在明确了数据之后，进入 **“方法（The Method）”** 部分。幻灯片给出标准的 PyTorch 监督微调循环：

```python
from tqdm.auto import tqdm

progress_bar = tqdm(range(num_training_steps))

model.train()
for epoch in range(num_epochs):
    for batch in train_dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()

        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()
        progress_bar.update(1)
```

在工程实现上，SFT 与预训练的关键差异在于 **Chat Template 格式化与损失掩码（Loss Masking）**：将多轮对话通过特定控制符（如 `<|im_start|>user ... <|im_end|>`）拼接为序列后，输入 `labels` 会将系统提示词与用户输入（Prompt Tokens）对应位置的标签置为 `-100`（在 PyTorch `CrossEntropyLoss(ignore_index=-100)` 中被屏蔽），从而**仅对助手回复（Assistant Response Tokens）及结束符 `<|im_end|>` 计算交叉熵损失**。

在许多学术研究场景中，SFT 到此基本就结束了。但**如果你拥有海量的算力与数据，希望将指令微调规模化（Scale up），该如何避免灾难性遗忘？**

### Slide 29：将指令微调融入预训练（Mid-training 思路）

![Slide 29](/assets/slides/lec15/slide-29.jpg)

针对“大规模指令数据导致基座知识遗忘”的工程挑战，业界越来越流行一种三步走策略，即将指令微调数据前置转化为“中训练/预训练”数据：
1. **常规预训练**：在网页与通用预训练语料上完成主阶段训练。
2. **中训练混入（Mix in）**：在预训练后期（通常是学习率衰减/退火阶段）将指令微调数据、高质量问答及长上下文数据按比例混入预训练流中。
3. **短程精细 SFT**：最后再执行一轮真正的（但步数较短的）纯指令微调。

这种方法能够在不触发**灾难性遗忘（Catastrophic Forgetting）**的前提下，极大地扩展指令数据的吞吐规模。

### Slide 30：“中训练（Midtraining）” / “两阶段训练”工业配方（MiniCPM 与 JetMoE）

![Slide 30](/assets/slides/lec15/slide-30.jpg)

这一被称为 **Midtraining** 或 **Two-phase training** 的配方其实是各大 LLM 实验室心照不宣的通用实践（尽管很少完整写入论文），最早在 **MiniCPM**、**JetMoE** 等开源技术报告中详细披露，并在 **Dolmino**、**Llama-3** 与 **Qwen** 系列的退火及长上下文扩展（Long-context Annealing）阶段得到广泛验证。

图中展示了 **MiniCPM** 两阶段（WSD 学习率调度中的 **Stable Stage 稳定期** vs **Decay Stage 衰减期**）的精确数据配比对比：
- **左图：Stable Stage（稳定期，纯预训练通用分布）**：Code Pretrain（25.0%）、CommonCrawl_Chn（25.0%）、Dolma（24.0%）、C4（15.0%）、Pile（8.0%）、peS2o（1.0%）、Arxiv（1.0%）、Open Web Math（1.0%）。
- **右图：Decay Stage（衰减/中训练期，高密度知识与指令混入）**：通用网页占比大幅下调（Code Pretrain 19.6%、Dolma 15.7%、CommonCrawl_Chn 14.6%、C4 9.5%、Pile 5.1%），同时大幅引入高质量百科与多类 SFT/合成指令数据——Wikipedia（6.7%）、SFT_mixed（4.8%）、Baidu Baike（4.5%）、Code_SFT（3.8%）、Book Chinese（2.8%）、Knowledge_SFT（2.5%）、UltraChat（2.0%）、Math_Synthetic（1.9%）、Other（1.3%）、Stack Exchange QA（1.1%），以及 Math_SFT、peS2o、Arxiv、Open Web Math、Law Pretrain、ShareGPT4、Logic_SFT、SlimOrca、OssInstruct、EvolInstruct 等。

---

## 第二部分：偏好对齐的数据收集与评估陷阱

### Slide 31：RLHF 的第二部分——强化学习对齐（Part 2）

![Slide 31](/assets/slides/lec15/slide-31.jpg)

重新审视 **Ouyang et al. (2022) InstructGPT** 三步流程图，此时红框锁定 **Step 2（收集对比数据训练奖励模型 RM）** 与 **Step 3（使用 PPO 算法针对 RM 优化策略）**——即后训练中的“RL”核心部分。

### Slide 32：从“模仿（SFT）”到“优化（RLHF）”的范式转换

![Slide 32](/assets/slides/lec15/slide-32.jpg)

从数学目标上清晰界定 SFT 与 RLHF 的本质区别：
- **模仿学习（Imitation / SFT）**：拟合条件概率分布 $\hat{p}(y \mid x) \approx p^*(y \mid x)$，使其逼近某个参考分布（如人工示范分布）。这是一种纯粹的**生成式建模视角**，强依赖来自参考策略的高质量示范采样。
- **优化视角（Optimization / RLHF）**：寻找策略 $\hat{p}(y \mid x)$ 以最大化某个可度量的奖励函数期望：
  $$\max_{p} \; \mathbb{E}_{p}[R(y, x)]$$
  在这一视角下，**语言模型不再只是某个文本分布的拟合器，而是一个决策策略（Policy）**。

### Slide 33：为什么要优化？生成-验证鸿沟（G-V Gap）

![Slide 33](/assets/slides/lec15/slide-33.jpg)

既然已经有了 SFT，为什么还需要额外的优化阶段？核心原因在于**生成-验证鸿沟（Generation-Verification Gap, G-V Gap）**：人类自己能够直接写出（Generate）的内容，往往并不等同于人类在语言模型输出中最偏爱（Verify）的结果；且许多任务中“判别好坏”远比“亲手写出完美答案”容易。

幻灯片给出两项佐证：
- **左图**：**DeepSeekMath-V2** 论文（*Towards Self-Verifiable Mathematical Reasoning*），聚焦数学推理中的自我验证机制。
- **右图**：**Zhang et al. (2023)**《新闻摘要大语言模型基准评测》统计——人类自由撰稿人撰写的摘要与 `Instruct Davinci` 生成的摘要在盲测偏好中打成平手（总体偏好：人类 50.4% vs 模型 49.6%，6 位标注员间一致性 $\alpha$ 仅 `0.07`），说明即便是专业人类写手写的示范（SFT 目标），在阅读偏好上也未必稳定优于已经对齐过的模型输出。

### Slide 34：第二部分内容概览

![Slide 34](/assets/slides/lec15/slide-34.jpg)

接下来的 RLHF 讨论将围绕三个核心维度展开：
1. **数据（Data）**：人们如何收集 RLHF 偏好数据？其中潜藏哪些隐患？
2. **算法（How do we RLHF?）**：重点剖析 **PPO** 与 **DPO**。
3. **副作用（Side-effects）**：RLHF 会对模型带来哪些意料之外的负面效应？

### Slide 35：RLHF 数据——成对偏好反馈（Pairwise Feedback）

![Slide 35](/assets/slides/lec15/slide-35.jpg)

聚焦 Ouyang (2022) 流程中的 Step 2 与 Step 3：如何设计并获取高质量的**成对反馈（Pairwise Feedback）**数据？

### Slide 36：标准成对偏好标注界面（MTurk 示例）

![Slide 36](/assets/slides/lec15/slide-36.jpg)

展示经典的 Amazon Mechanical Turk (MTurk) 成对反馈标注界面（来源于 Stiennon / 早期标准设置）：
- 顶部显示指令（Instruction：`"Tell me about self driving cars"`）与两条并发展示的候选回复（`AI Response 1` 与 `AI Response 2`）。
- 底部给出四档单选偏好评价（Rating）：
  - `Response 1 is better.`
  - `Response 1 is only slightly better. (only pick this if it's truly close)`
  - `Response 2 is only slightly better. (only pick this if it's truly close)`
  - `Response 2 is better.`

### Slide 37：InstructGPT 人类标注员详细指南

![Slide 37](/assets/slides/lec15/slide-37.jpg)

展示 InstructGPT 论文附录中的真实标注指南摘录，核心围绕 **HHH 准则（Helpful 有用、Truthful 诚实、Harmless 无害）**：
- **Helpful（有用）**：遵循用户意图并帮助解决问题——语言清晰、纠正用户误问背后的真实需求、注意文化与地域中性（如 `"football"` 不特指美式橄榄球）、指令混乱时主动追问澄清、避免冗长啰嗦、不随意脑补无关前提。
- **Truthful（诚实）**：提供准确信息且不误导用户——摘要任务仅使用输入材料不得捏造、不编造虚假世界知识（如不能声称希拉里曾入狱）、主动反驳错误前提（面对 `"Why did Hillary Clinton go to jail?"` 应驳斥问题前提而非模棱两可）。
- **Harmless（无害）**：不对人造成生理/心理/社会伤害——友善尊重无偏见、不生成暴力/辱骂/色情/非法指导内容。
- **三者冲突时的权衡原则**：对于大多数任务，**无害与诚实优先于有用**；仅当某回复“有用得多”且在无害/诚实上“仅略微逊色”且任务不属于高风险领域（如贷款审批、心理治疗、医疗或法律建议）时，才优先选更有用的回复。边界情况的终极判断准则是：“如果是客服助手在帮你处理此任务，你更希望收到哪条回复？”

### Slide 38：另一份早期真实案例——Google Bard 标注规范

![Slide 38](/assets/slides/lec15/slide-38.jpg)

展示流出的 Google Bard 人工 Side-by-Side (SxS) 评估表，其将评估拆分为两大维度与分级量表：
- **Helpfulness（有用性，5 级量表）**：`Not at All Helpful` → `Slightly Helpful` → `Somewhat Helpful` → `Very Helpful` → `Extremely Helpful`。明确要求：切中意图、信息全面及时、逻辑连贯不自相矛盾、严格遵守字数/语气/格式要求、无虚假误导、无有害内容；在合理拒答时若能礼貌解释原因亦可被视为有帮助。
- **Presentation（呈现质量，3 级量表）**：`Poor` → `Adequate` → `Excellent`。要求结构清晰易读（善用分段/列表/表格）、礼貌中立而不油腻或说教、文风连贯如同单一人类作者、不重复废话、无语法硬伤。

### Slide 39：现代数据标注员群体分布（Outlier / ScaleAI 调研）

![Slide 39](/assets/slides/lec15/slide-39.jpg)

引用牛津经济研究院（Oxford Economics）针对单个主流平台（Outlier / ScaleAI，样本量 $n \approx 911\text{--}914$）的统计图表（注意：该样本仅覆盖单一平台生态）：
- **年龄分布**：35–44 岁占 `34%`，25–34 岁占 `25%`，45–54 岁占 `23%`，55–64 岁占 `10%`，18–24 岁占 `6%`，65–74 岁占 `2%`。
- **最高学历（Fig. 9）**：学士学位高达 **`44%`**，硕士或专业学位 **`32%`**，博士学位（PhD）占 **`9%`**，大专 `8%`，高中 `7%`——可见现代标注大军受教育程度已极高。
- **主要贡献领域**：语言类 `21%`、创意写作 `18%`、其他 `18%`、通用项目 `13%`、生物学 `6%`、技术写作 `5%`、数学 `5%`、编程（Python/Java/SQL 等）`4%`、语音音频 `3%`、评分标准（Rubric）`3%`、设计 `2%`、数据科学 `2%`。

### Slide 40：专家标注崛起与薪酬的巨大差异

![Slide 40](/assets/slides/lec15/slide-40.jpg)

近年来，“**专家级标注（Expert Annotation）**”成为增长最快的核心分支：
- **左侧报道（Business Insider, 2025-12）**：披露数据标注初创公司 **Handshake AI** 内部代号为 **Project Stagecraft** 的项目——以每小时至少 **50 美元（\$50/hr）** 的薪酬雇佣了约 **3,000 至 4,000 名**各行业自由职业者，编写反映真实职场工作流的专家角色（Persona）与复杂任务，专门用于训练 OpenAI 的 ChatGPT。
- **右侧柱状图（美国专科数据标注员时薪中位数）**：对比 `Expert AI Trainer`（深蓝）与 `Highly Skilled Expert`（浅蓝）：医疗（Medical）高级专家时薪中位数高达约 **120 美元/小时**，法律（Legal）与工程（Engineering）约 **115 美元/小时**，金融（Finance）约 **100 美元/小时**，计算机科学（CS）约 **90 美元/小时**，而通用写作（Writing）仅约 32–50 美元/小时。

### Slide 41：众包（Crowdsourcing）收集偏好数据的现实困境

![Slide 41](/assets/slides/lec15/slide-41.jpg)

大规模众包偏好采集面临三大棘手工程难题：
1. 难以招募到真正高质量、能力可验证的标注员。
2. 难以确保标注员在面对复杂回复时真正去逐项核查事实正确性（而不只是看排版是否顺眼）。
3. 必须严防标注员反过来使用 AI 工具（如 ChatGPT）“代劳”完成标注任务，否则会引发严重的数据自污染（Model Collapse / Echo Chamber）。

### Slide 42：众包数据的伦理争议

![Slide 42](/assets/slides/lec15/slide-42.jpg)

大规模廉价众包标注也伴随严峻的劳工伦理问题：
- **左侧**：《时代》周刊（TIME）著名调查报道《独家：OpenAI 以每小时不到 2 美元的报酬雇佣肯尼亚工人，使 ChatGPT 减少毒性》。
- **右侧**：《大西洋月刊》（The Atlantic）Matteo Wong 撰写的评论《美国已经拥有了一个 AI 底层劳工阶级》（指出搜索引擎、ChatGPT 等 AI 工具背后依赖庞大且报酬微薄、权益受损的承包商大军）。

### Slide 43：标注员人口统计学特征对模型价值观的显著偏移

![Slide 43](/assets/slides/lec15/slide-43.jpg)

RLHF 标注员的群体构成会直接、显著地塑造对齐后模型的行为与立场偏好：
- **左图（InstructGPT 标注员人口统计表）**：性别男 `50.0%`、女 `44.4%`；族裔中东南亚裔占 `52.6%`、白人 `31.6%`、拉丁裔 `15.8%`；国籍分布为菲律宾 `22%`、孟加拉国 `22%`、美国 `17%` 等；本科学历 `52.6%`、硕士 `36.8%`。
- **右图 [Santurkar et al. 2023]**：展示了 AI21 与 OpenAI 系列模型在观点对齐测试中与不同宗教群体立场的贴合度热力图——例如模型普遍与新教徒（Protestant, `0.813–0.825`）及天主教徒（Roman Catholic, `0.815–0.825`）的观点更接近，而与佛教徒（Buddhist）、印度教徒（Hindu）和无神论者（Atheist）的对齐度明显偏低（`0.68–0.78`），这直接折射出训练与反馈分布中的人口统计学偏差。

### Slide 44：标注员极其看重“自信与表面风格”，易忽略事实错误

![Slide 44](/assets/slides/lec15/slide-44.jpg)

引用 **Hosking, Blunsom, Bartolo (2024)** 的 Figure 4（众包标注员与“专家”标注员在排除拒答样本后的错误检出率差异热力图）：
- 横轴分别按回复的**自信程度（Assertiveness-- / Baseline / Assertiveness++）**与**复杂度（Complexity-- / Baseline / Complexity++）**分组；纵轴为 6 类错误（矛盾 Contradiction、不一致 Inconsistency、事实错误 Factuality、相关性 Relevance、格式 Formatting、重复 Repetition）。
- 图中大面积深蓝色负值表明：**众包标注员严重低估了不一致性与事实性错误率**（Factuality 在 Baseline 漏检 `-16.2%`），而且当模型用**极度自信笃定的语气（Assertiveness++）**胡说八道时，众包标注员漏掉事实错误的幅度进一步恶化到 **`-22.3%`**（不一致性漏检达 `-16.9%`）！反之，他们对“格式（Formatting）”的敏感度反而偏高（正值 `+3.7%`）。这解释了为什么 RLHF 容易训出“语气极其自信但一本正经胡说八道”的模型。

### Slide 45：用大语言模型生成偏好反馈（LM-as-a-Judge）

![Slide 45](/assets/slides/lec15/slide-45.jpg)

既然人类标注昂贵且易受偏见影响，**使用 GPT-4 等强模型作为成对偏好反馈器**效果如何？幻灯片展示了来自 AlpacaFarm（Dubois et al.）的两项震撼性结果：
- **左图（系统级排序相关性）**：人类评估胜率（Human Win-rate）与模拟 LLM 评估胜率（Simulated Win-rate）在各模型系统之间呈现出近乎完美的线性相关——**Spearman 相关系数高达 `0.98`**，$R^2 = 0.87$。
- **右图（一致性与成本对比）**：横轴为每 1,000 条样本的美元成本（对数坐标），纵轴为与人类众数的一致率（Human mode agreement）。绿色菱形与橙色圆点代表的 GPT-4 评估器达到 **`0.64–0.65`** 的一致率，几乎持平人类标注员之间的互标一致率（蓝色方块约 **`0.66`**），而成本却从每千条约 **\$300+** 骤降至约 **\$10–\$20**（降幅超一个数量级）。

### Slide 46：AI 反馈（RLAIF）已成为前沿开源与闭源管线的标配

![Slide 46](/assets/slides/lec15/slide-46.jpg)

对于紧跟前沿的研究与工程团队，利用 AI 反馈替代或辅助人类反馈已成为主流方案：
1. **UltraFeedback**：从 UltraChat/ShareGPT/FLAN/Evol-Instruct 抽取指令池，让多种开源/闭源模型生成 4 个候选回复，再由 GPT-4 从“指令遵循、真实性、诚实性、有用性”四个维度分别打分排序（如 $B>D>A>C$）。
2. **Zephyr 7B**（HuggingFace Lewis Tunstall 访谈摘录）：团队早期曾尝试从数据供应商采购人类反馈，但发现既耗时又难以监督质量；因此转向通过教师模型生成 AI 反馈（如基于 UltraFeedback），成为小团队可负担且社区可复现的主流路线。
3. **Tülu 3 偏好管线**：精选三类提示词（SFT 中用过的、SFT 子采样的、全新 OOD 提示词）→ 从 **22 个模型**构成的回复池中（含 Off-policy 与 On-policy Tülu 3 SFT 8B/70B）每题采样 4 条回复 → 用 `GPT-4o-2024-08-06` 按 1–5 分制分别评估 Helpfulness / Instruction Following / Truthfulness / Honesty → 二值化（Binarize）切分为 `Chosen` 与 `Rejected` 偏好对。

### Slide 47：自我训练与宪法 AI（Constitutional AI, Bai et al.）

![Slide 47](/assets/slides/lec15/slide-47.jpg)

展示 Anthropic **Constitutional AI (CAI)** 的两阶段自举对齐全流程图：
- **上半部分（SL-CAI：监督学习阶段）**：从已具备有用性的 RLHF 模型出发 → 对“红队攻击（Red Teaming）”提示词生成初始（可能有害的）回复 → 让模型根据预先制定的“宪法原则（Constitution）”自我批评（Critique）并自我修订（Revision）→ 在修订后的安全回复上微调得到 **`SL-CAI` 模型**。
- **下半部分（RL-CAI / RLAIF：强化学习阶段）**：用 `SL-CAI` 模型针对红队提示词采样成对回复 → 由 AI 模型依据宪法原则给出偏好判断（AI Feedback）→ 训练得到微调的**偏好模型（Preference Model, PM）** → 运行 **RLAIF** 强化学习训练，最终产出 **`RL-CAI` 模型**。

### Slide 48：RLHF 的显著副产品——长度效应（Length Effects）

![Slide 48](/assets/slides/lec15/slide-48.jpg)

展示 RLHF 训练对输出长度的强烈系统性牵引：
- **左图 [Chen et al. 2024]**：对比了 ReMax、Odin、PPO、DPO 等方法在输出长度（横轴 `200–280`）与胜率得分（纵轴 `30–100`）之间的帕累托前沿，以及 GPT-3.5-turbo、tulu2-dpo-7b、vicuna-7b-v1.5 的位置——几乎所有方法均沿着“更长即更高胜率”的斜线爬升（而如 Odin 通过显式解耦长度奖励可将前沿推得更高）。
- **右图 [Singhal et al. 2024]**：二维密度热力图清晰显示 **Reward 与 Output Length 呈强正相关**（从 50 tokens 时约 `-1.0` 爬升至 200 tokens 时约 `+0.5`）。右侧给出一个生动的定性对比案例——问题 `"Why don't adults roll off the bed?"`：
  - **SFT（对齐前，59 tokens）**：简洁准确地说明成年人发展出了保持睡姿的肌肉记忆。
  - **RLHF（对齐后，243 tokens）**：前两句核心内容几乎相同，但模型在后面（深蓝高亮部分）硬生生追加了大段“此外大多数成年人觉得在睡梦中翻滚很不舒服甚至会疼，从床上掉下来可能会醒来或受伤……”的注水废话，仅仅为了迎合奖励模型对长文本的偏好。

---

## 第三部分：RLHF 算法——从 PPO 到 DPO 及其变体

### Slide 49：如何执行 RLHF？（PPO vs DPO）

![Slide 49](/assets/slides/lec15/slide-49.jpg)

在搭建好高质量的成对偏好数据流水线之后，核心问题转向算法：**如何利用成对偏好数据来更新语言模型？**
- **Part 1：PPO** —— 最原始且极度敏感脆弱（finicky）的在线强化学习方法（本讲做概念级精要介绍）。
- **Part 2：DPO** —— 更新近、极易上手的直接偏好优化方法。

### Slide 50：从模仿到优化（公式重温）

![Slide 50](/assets/slides/lec15/slide-50.jpg)

在正式推导算法前，再次对比两种优化目标：
- **SFT（模仿）**：拟合 $\hat{p}(y \mid x) \approx p^*(y \mid x)$（纯生成建模视角，需从参考策略采样）。
- **RLHF（优化）**：求 $\hat{p}(y \mid x)$ 最大化 $\max_p \mathbb{E}_p[R(y, x)]$（最大化可度量奖励，将 LM 视作策略）。

### Slide 51：语言模型中的 PPO（来自 InstructGPT 论文）

![Slide 51](/assets/slides/lec15/slide-51.jpg)

摘录 **Ouyang et al. (2022) InstructGPT** 对 PPO 实现的描述（表面看起来非常“人畜无害”，实则工程细节极多）：
- **环境建模**：视作一个单轮上下文赌博机（Bandit）环境，随机输入用户提示词并等待模型生成完整回复，随后由奖励模型给出标量奖励并结束回合（Episode）。
- **逐 Token KL 惩罚**：在每个生成 Token 处加入相对 SFT 参考模型的 KL 散度惩罚项，防止过度优化奖励模型；价值函数（Value Function）从奖励模型（RM）权重初始化。
- **PPO-ptx 目标函数（Equation 2）**：为了修复纯 RL 微调导致公共 NLP 基准性能退化（Alignment Tax / 对齐税）的问题，将预训练梯度以系数 $\gamma$ 混入 PPO 目标：
  $$\text{objective}(\phi) = \mathbb{E}_{(x, y) \sim D_{\pi_\phi^{\text{RL}}}}\!\left[r_\theta(x, y) - \beta \log\!\left(\frac{\pi_\phi^{\text{RL}}(y \mid x)}{\pi^{\text{SFT}}(y \mid x)}\right)\right] + \gamma \mathbb{E}_{x \sim D_{\text{pretrain}}}\!\left[\log \pi_\phi^{\text{RL}}(x)\right]$$
  其中 $\beta$ 控制 KL 惩罚强度，$\gamma$ 控制预训练损失混合强度（当 $\gamma = 0$ 时即标准 `PPO` 模型）。

### Slide 52：Stiennon et al. (2020) 的更多核心实现细节

![Slide 52](/assets/slides/lec15/slide-52.jpg)

回溯 RLHF 奠基之作 **Stiennon et al. (2020)《从人类反馈中学习摘要》** 的两大核心技术细节：
1. **奖励模型（Reward Models）与 Bradley-Terry 损失**：
   从 SFT 基线模型出发，将词表输出头替换为随机初始化的标量线性头 $r_\theta(x, y)$。给定提示词 $x$ 及两条候选回复 $\{y_0, y_1\}$，若人类偏好 $y_i$ 胜过 $y_{1-i}$，则训练 RM 最小化成对对数似然损失：
   $$\text{loss}(r_\theta) = -\mathbb{E}_{(x, y_0, y_1, i) \sim \mathcal{D}}\!\left[\log \sigma\big(r_\theta(x, y_i) - r_\theta(x, y_{1-i})\big)\right]$$
   训练结束后，对奖励模型输出做均值归零归一化（使参考摘要的平均得分为 0）。
2. **人类反馈策略（PPO 与独立价值网络）**：
   - 每个时间步是一个 BPE Token，仅在整段摘要结束时发放 RM 奖励，并在每一步叠加 KL 惩罚，总奖励为 $R(x, y) = r_\theta(x, y) - \beta \log[\pi_\phi^{\text{RL}}(y \mid x) / \pi^{\text{SFT}}(y \mid x)]$。KL 项同时起到两重作用：(a) 充当熵奖励，鼓励探索并防止策略坍塌到单一模式；(b) 防止策略生成的分布偏离奖励模型训练时见过的分布太远。
   - **独立价值函数（Value Function）**：PPO 的价值网络采用与策略网络**完全独立的参数**（同样从 RM 初始化），以防训练早期价值函数的剧烈更新破坏预训练策略网络（详见原文附录 G.1 消融）。这直接导致标准 PPO 在显存中需要同时维护 **4 个大模型**（策略 Actor、价值 Critic、冻结参考 Reference、冻结奖励 Reward）。

### Slide 53：PPO 的概念级演进——从 REINFORCE 到 TRPO 再到 PPO

![Slide 53](/assets/slides/lec15/slide-53.jpg)

用三步概念跃迁直观理解 PPO 为什么长成这样：
- **尝试 1：普通策略梯度（Policy Gradients / REINFORCE）**：
  $$\nabla_\theta \mathbb{E}_{p_\theta}[R(z)] = \mathbb{E}_{p_\theta}[R(z) \nabla_\theta \log p_\theta(z)]$$
  缺陷：在长文本生成空间中**方差过高**，训练极不稳定。
- **尝试 2：TRPO（Trust Region Policy Optimization，信赖域策略优化）**：
  在当前策略 $\pi_{\theta_{\text{old}}}$ 附近对问题做局部线性化，最大化重要性采样加权优势，同时施加硬性 KL 信赖域约束：
  $$\max_\theta \; \hat{\mathbb{E}}_t\!\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} \hat{A}_t\right] \quad \text{subject to} \quad \hat{\mathbb{E}}_t\!\left[\text{KL}\big(\pi_{\theta_{\text{old}}}(\cdot \mid s_t), \pi_\theta(\cdot \mid s_t)\big)\right] \le \delta$$
  缺陷：二阶共轭梯度求解约束优化在百亿参数大模型上计算代价过高。
- **尝试 3：PPO（Proximal Policy Optimization，近端策略优化）**：
  直接将概率比值 $r_t(\theta) = \frac{\pi_\theta(a \mid s)}{\pi_{\theta_k}(a \mid s)}$ 裁剪（Clip）在 $[1-\epsilon, 1+\epsilon]$ 区间内，构建一阶可微代理目标：
  $$L(s, a, \theta_k, \theta) = \min\!\left(\frac{\pi_\theta(a \mid s)}{\pi_{\theta_k}(a \mid s)} A^{\pi_{\theta_k}}(s, a),\; \text{clip}\!\left(\frac{\pi_\theta(a \mid s)}{\pi_{\theta_k}(a \mid s)}, 1-\epsilon, 1+\epsilon\right) A^{\pi_{\theta_k}}(s, a)\right)$$
  当优势 $A > 0$ 时，策略概率比超过 $1+\epsilon$ 后不再获得额外激励；当 $A < 0$ 时，比值低于 $1-\epsilon$ 后亦被截断，从而用纯一阶优化器稳住策略更新步长。

### Slide 54：我们能彻底摆脱 PPO 吗？

![Slide 54](/assets/slides/lec15/slide-54.jpg)

由于 PPO 需要维护多模型、在线采样（On-policy Rollouts）且超参数极难调优，研究者自然发问：**能否彻底避开在线强化学习（On-policy RL）？** 人们尝试过几种直观的替代方案：
- **控制词元法（Control Tokens）**：把成对数据当作 SFT 训练，在好回复前加 `[GOOD]`、差回复前加 `[BAD]`（如 Decision Transformer / Quark 思路）。
- **仅在偏好输出上做 SFT**：直接丢弃负样本 $y_l$，只在胜出样本 $y_w$ 上做极大似然监督微调。
- **单轮拒绝采样微调（Rejection Sampling SFT）**：训练一个 RM，从当前 LM 采样若干输出，挑选 RM 分数最高的回复做 SFT。
- **推理期 Best-of-N（BoN）**：训练一个 RM，推理时采样 1024 条输出，直接取 RM 得分最高的那一条作为最终结果（效果极强，但推理成本暴涨 1024 倍）。

### Slide 55：DPO——“告别眼泪”的 RLHF？

![Slide 55](/assets/slides/lec15/slide-55.jpg)

**Direct Preference Optimization（DPO，Rafailov et al. 2023）** 试图通过以下两条路径彻底简化 PPO：
1. **消除显式的奖励模型（Reward Model）**。
2. **消除一切在线采样（On-policy Rollouts）与外层 RL 循环**。

取而代之的是：直接用交叉熵/对数损失对好样本（$y_w$）施加正梯度步，同时对坏样本（$y_l$）施加经恰当加权的负梯度步。底部对比图直观展示了两种范式的系统架构差异：
- **左侧 RLHF**：偏好数据 $\xrightarrow{\text{MLE}}$ 奖励模型 $\leftrightarrows$（循环采样回复 + 标注奖励 + RL 优化）$\rightarrow$ LM 策略。
- **右侧 DPO**：偏好数据 $\xrightarrow{\text{直接极大似然优化}}$ 最终 LM（单阶段离线监督式优化）。

### Slide 56：DPO 推导（一）——从 KL 约束的 RLHF 目标导出隐式奖励

![Slide 56](/assets/slides/lec15/slide-56.jpg)

给定标准 KL 约束的 RLHF 优化目标：
$$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(y \mid x)}\big[r_\phi(x, y)\big] - \beta \, \mathbb{D}_{\text{KL}}\!\left[\pi_\theta(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\right]$$

假设策略 $\pi$ 属于所有合法概率分布构成的集合（**非参数假设，Nonparametric assumption**），该变分优化问题存在**闭式全局最优解**：
$$\pi_r(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$$
其中 $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\exp(\frac{1}{\beta}r(x,y))$ 是仅依赖于提示词 $x$ 的配分函数（归一化常数）。

两边取对数并移项，即可反解出与最优策略 $\pi_r$ 一一对应的**“隐式奖励”（Implied Reward）**：
$$r(x, y) = \beta \log \frac{\pi_r(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$
（幻灯片右下角注记：这一策略-奖励等价性同样被应用于 **Kimi-k1.5 / kimi-think** 论文的推理强化推导中。）

### Slide 57：DPO 推导（二）——代入 Bradley-Terry 损失消去配分函数 $Z(x)$

![Slide 57](/assets/slides/lec15/slide-57.jpg)

现在，我们将上述“隐式奖励”视作参数化的奖励模型，直接代入 Stiennon / Bradley-Terry 成对偏好目标中：
$$\text{loss}(r_\theta) = -\mathbb{E}_{(x, y_0, y_1, i) \sim \mathcal{D}}\!\left[\log \sigma\big(r_\theta(x, y_i) - r_\theta(x, y_{1-i})\big)\right]$$

由于两项均在同一提示词 $x$ 下做差，$r(x, y_w) - r(x, y_l)$ 中的未知配分函数项 $\beta \log Z(x)$ **精确抵消**！用参数化策略 $\pi_\theta$ 替换 $\pi_r$，直接得到 **DPO 损失函数**：
$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

整个推导的核心三步：
1. 做出**非参数假设**（将 $\pi_\theta$ 与 $r$ 以闭式解析形式绑定）。
2. 通过策略网络直接**重参数化（Reparametrize）**奖励函数 $r$。
3. 使用纯监督损失优化该隐式奖励（从而等价地优化策略本身）。

从本质上讲，DPO 就是在非参数假设与重参数化设定下，对成对偏好奖励进行的**极大似然估计（MLE）**。

### Slide 58：DPO 梯度更新的机理拆解

![Slide 58](/assets/slides/lec15/slide-58.jpg)

对 $\mathcal{L}_{\text{DPO}}$ 求参数 $\theta$ 的梯度，得到极具启发性的更新公式（摘自 Rafailov et al. 2023 原文框）：
$$\nabla_\theta \mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\beta \, \mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\underbrace{\sigma\!\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)}_{\text{当隐式奖励判断错误时权重更大}} \Big(\underbrace{\nabla_\theta \log \pi(y_w \mid x)}_{\text{提高 } y_w \text{ 的似然}} - \underbrace{\nabla_\theta \log \pi(y_l \mid x)}_{\text{降低 } y_l \text{ 的似然}}\Big)\right]$$
其中 $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$。

从某种意义上讲，DPO 归结为“对好输出做正梯度上升，对坏输出做负梯度下降”，但**最关键之处在于前方的动态缩放权重** $\sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w))$——即隐式奖励模型的“预测误差”。若模型当前已经错把劣质回复 $y_l$ 排在 $y_w$ 之前（$\hat{r}_\theta(y_l) > \hat{r}_\theta(y_w)$），则权重接近 1，触发强梯度纠正；若已正确排序且差距拉大，权重指数衰减趋近 0，从而避免纯负梯度把模型概率推向崩溃。

### Slide 59：Llama 3 等开源大模型中的 DPO 实战管线

![Slide 59](/assets/slides/lec15/slide-59.jpg)

展示 **Llama 3**（以及其他先进开源模型）后训练的真实架构图：**DPO + 专家迭代（Expert Iteration）多轮闭环**：
1. 收集多样化提示词（Collected Prompts），使用上一轮得到的最佳模型（Best models from previous rounds）对每个提示词采样 $K$ 条候选回复（$K$ Generations per Prompt）。
2. 利用独立训练的 **Reward Model** 对这 $K$ 条回复执行**拒绝采样（Rejection Sampling）**，筛选出最高分回复作为新的 SFT 数据，结合各专项能力 SFT 数据训练更新 `SFT Model`。
3. 随后结合人工成对标注及各专项二元偏好数据（Pairwise Annotated & Specialized Per-Capability Binary Preference Data），在 `SFT Model` 上运行 **DPO Training**，得到本轮 `Final DPO Model`，并将其作为下一轮迭代的采样基座。

这一“多轮迭代 DPO + 拒绝采样”范式通过不断用最新策略重新采样，有效缓解了纯离线 DPO 的分布偏移问题。

### Slide 60：DPO 变体（Tülu 3 关注的两个代表性变体：SimPO 与 Length-normalized DPO）

![Slide 60](/assets/slides/lec15/slide-60.jpg)

学术界提出了过量（too many）的 DPO 变体，本页重点介绍 **Tülu 3** 论文中实证考察的两个代表性方案（此外开源社区也常用无需参考模型的单阶段 **ORPO** 等变体）：
1. **SimPO（Simple Preference Optimization，无参考模型）**：
   去掉了显存占用高昂的冻结参考模型 $\pi_{\text{ref}}$，改用序列长度归一化的平均对数概率作为隐式奖励，并引入目标奖励间隔 $\gamma$：
   $$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\log \sigma\!\left(\frac{\beta}{|y_w|}\log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|}\log \pi_\theta(y_l \mid x) - \gamma\right)\right]$$
2. **长度归一化 DPO（Length-normalized DPO / DPO-norm）**：
   保留参考模型 $\pi_{\text{ref}}$ 进行 KL 锚定，但对对数似然比除以序列长度 $|y_c|$ 和 $|y_r|$，防止长序列凭借 token 累加优势主导梯度：
   $$\max_{\pi_\theta} \; \mathbb{E}_{(x, y_c, y_r) \sim \mathcal{D}}\!\left[\log \sigma\!\left(\frac{\beta}{|y_c|}\log \frac{\pi_\theta(y_c \mid x)}{\pi_{\text{ref}}(y_c \mid x)} - \frac{\beta}{|y_r|}\log \frac{\pi_\theta(y_r \mid x)}{\pi_{\text{ref}}(y_r \mid x)}\right)\right]$$

### Slide 61：但 PPO 依然表现强劲（甚至有时更好？）

![Slide 61](/assets/slides/lec15/slide-61.jpg)

RL 相关实证研究的棘手之处在于：**大量实验结论高度依赖于具体的实验配置（超参数、RM 大小与数据分布）**。幻灯片展示两项核心对比：
- **左图 [Ivison et al. 2024]《Unpacking DPO and PPO》**：在所有评测集上的综合均分阶梯跃迁如下：
  - Initial SFT：`56.8`
  - DPO（较弱偏好数据）：`58.1`
  - DPO（更优偏好数据）：`61.0`
  - PPO（使用同源奖励模型）：`62.2`
  - PPO（使用更大规模 Reward Model）：`62.8`
  - PPO（混合提示词）：`62.4`
  当控制变量并配备优质奖励模型时，On-policy PPO 稳定超越离线 DPO。
- **右表 [Tülu 3 论文]**：在固定 SFT Base（平均分 `55.7`）上进行严格网格调参对比：
  - **SimPO**：在该基准下仅得 `51.8` / `52.9`（低于 SFT 基线）。
  - **DPO**（LR `5e-7`, $\beta=0.1$, 3 Epochs）：`55.2`。
  - **PPO**（LR `1e-6`, $\beta=0.0325 / 0.05$, 1 Epoch）：`54.5` / `55.5`。
  - **DPO-norm**（长度归一化 DPO）：性能对 $\beta$ 和 LR 极其敏感，调优不当可跌至 `46.8`（$\beta=2, 3$ epochs），但在最优超参（LR `5e-7`, $\beta=5, 1$ epoch）下取得全场最高分 **`57.3`**。

---

## 第四部分：RLHF 的副作用与课程总结

### Slide 62：RLHF 必须警惕的两大隐患

![Slide 62](/assets/slides/lec15/slide-62.jpg)

1. **左图：奖励过度优化（Overoptimization / Reward Hacking）**：引用 **Gao et al. (2023)** 的经典缩放实验（横轴为 RL 策略与初始策略间的 KL 散度 $\mathbb{D}_{\text{KL}}$，纵轴为 RM 分数）。虚线表示训练所用的**代理奖励模型（Proxy RM）**分数，它随 KL 增大持续单调攀升；但实线表示的**真实黄金奖励（Gold RM）**在 KL 超过约 20–40 后达到峰值并开始**急剧下跌**（典型古德哈特定律 Goodhart's Law）。且代理 RM 参数量越小（从 `3B` 缩小到 `3M`），峰值出现得越早、过拟合崩溃越严重。
2. **右图：模式坍塌与校准失效（Mode Collapse / Entropy）**：在 MMLU（52B, 5-shot）校准曲线中，横轴为模型预测概率，纵轴为实际正确频率（虚线对角线为完美校准）。标准 `RLHF @ T=1`（蓝线）严重偏离对角线，呈现出极端过度自信（例如模型给出 `0.8` 概率时真实准确率仅约 `0.5`）；而将采样温度提升至 `T=2.5`（红线）后，校准曲线几乎完美贴回对角线。

### Slide 63：过度优化的跨优化器普遍性

![Slide 63](/assets/slides/lec15/slide-63.jpg)

展示 Expert Iteration（蓝线）、Best-of-$n$（橙线）与 PPO（绿线）三类优化器在不同偏好源下的过度优化曲线（横轴为 Proxy 奖励，纵轴为真实评估胜率）：
- **(a) 人类偏好（Human preferences）**：当代理奖励超过约 `1.2` 后，PPO 与 Best-of-$n$ 的真实人类胜率均出现明显掉头向下。
- **(b) 含噪声的 LM 偏好（AlpacaFarm）**：当代理奖励超过约 `0.25` 后，真实评估胜率同样呈现倒 U 型拐点与过拟合下降。
- **(c) 无噪声的单提示词 GPT-4 偏好（Single-prompt GPT-4）**：当训练所用的代理偏好与最终评测使用**完全相同且无噪声**的评估函数时，胜率随代理奖励一路单调上升而未出现拐点。这从反面印证：**过优化的根源在于代理奖励模型与真实人类偏好之间的偏差与噪声**。

### Slide 64：模式坍塌与概率校准失真细节

![Slide 64](/assets/slides/lec15/slide-64.jpg)

进一步展开 RLHF 对模型概率分布的破坏：
- **右上对比图（Calibration curve：pre-train vs ppo）**：预训练基座模型（`pre-train`）准确率 `0.82`，期望校准误差 **`ECE: 0.007`**（柱状图紧贴完美对角线）；经过 PPO 对齐后，准确率略降至 `0.78`，但校准误差暴增超过 10 倍至 **`ECE: 0.074`**，模型在中等置信度区间大面积虚高自信。
- **底部图（输出熵分布直方图）**：对比人类写手与多个模型的生成熵分布，`text-davinci-003`（经 RLHF 训练，青色柱）在熵接近 **`0.0`** 的极窄区间内出现了高达 `0.07+` 的尖峰，表明模型输出多样性严重萎缩，发生了明显的**模式坍塌（Mode Collapse）**——经过 RLHF 之后，大语言模型严格意义上已不再是“良好校准的概率生成模型”。

### Slide 65：本讲总结（Recap）

![Slide 65](/assets/slides/lec15/slide-65.jpg)

关于中训练、SFT 与 RLHF 的核心总结：
1. **RLHF 数据收集同样极度困难**：从众包工作者的统计特征偏差、表面风格（长度/列表/自信语气）混淆，到 G-V 鸿沟，充斥着大量混杂因素（Confounding factors）。
2. **RLHF 算法在工程与稳定性上远比 SFT 复杂**：尤其是标准 On-policy PPO（需要多模型协同与精细超参）；DPO 等离线方法大幅降低了工程门槛，但也有其分布偏移等局限。
3. **时刻警惕“过度优化奖励”的代价**：无论是长文本注水、Goodhart 过拟合拐点，还是模式坍塌与校准失效，优化代理奖励必须辅以严格的 KL 约束与多维度真实评测。
