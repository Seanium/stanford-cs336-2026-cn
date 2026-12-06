本讲（Stanford CS336 Lecture 15）探讨大语言模型完成基础预训练之后的**中训练**（Mid-training）与**后训练**（Post-training）技术，目标是对模型输出施加更精准、更严格的行为控制。全讲分为两大核心部分：第一部分剖析**监督微调**（SFT）的数据演进、风格与长度偏差、知识提取与幻觉边界、安全对齐数据管线，以及面向大规模扩展的两阶段退火中训练；第二部分系统拆解**基于人类反馈的强化学习**（RLHF），涵盖生成—验证鸿沟（G-V Gap）、成对偏好数据采集与标注员偏差、AI 反馈（RLAIF / Constitutional AI）、**PPO** 与 **DPO** 的数学推导及长度归一化变体，以及奖励过度优化与模式坍塌两大核心风险。

---

## 课程导入：预训练之后的输出控制

### Slide 01 · Lecture 15：预训练之后（中训练与后训练）

![Slide 01：Lecture 15 课程封面](/assets/slides/lec15/slide-01.jpg)

- **课程编号**：CS336 — Lecture 15
- **本讲主题**：“After Pretraining”（预训练之后：Mid-training 中训练 / Post-training 后训练）

本页为第 15 讲封面页，标志着课程正式从基座模型预训练迈入预训练之后的行为对齐与能力塑形阶段。

### Slide 02 · 课程回顾：从 GPT-3 到 InstructGPT

![Slide 02：从 GPT-3 到 InstructGPT 的演进](/assets/slides/lec15/slide-02.jpg)

到此为止，课程已经系统覆盖了**预训练**（Pre-training）流程，这一阶段能让我们得到 **GPT-3** 级别的基座语言模型。但接下来的核心问题是：**我们如何从 GPT-3 走向 InstructGPT？**

图中通过左右对照呈现了这一产品与范式跃迁：

- **左侧（GPT-3 时代）**：展示了基于 GPT-3 文本续写能力构建的早期应用 `https://www.copy.ai`。用户在表单中输入产品名称（`Glossier`）与产品简介（"We're creating the new beauty essentials: easy-to-use skincare and makeup that form the backbone to your routine. Try it out this Christmas."），系统生成若干条圣诞节营销文案续写结果。底部标识为 OpenAI **GPT-3**。
- **右侧（InstructGPT / ChatGPT 时代）**：蓝色箭头指向通用对话助手时代——上方为媒体新闻截图，标题为 *"OMG! What Will Happen When A.I. Makes BuzzFeed Quizzes?"*，副标题为 *"The site announced plans to use tools from the creator of ChatGPT to create content. Former quiz writers aren't surprised."*；下方为 OpenAI 官方博客标题截图：*ChatGPT: Optimizing Language Models for Dialogue*（ChatGPT：为对话优化语言模型）。

### Slide 03 · 指令遵循是一种极其强大的控制形式

![Slide 03：Bubeck et al. 2023 复杂绘图指令遵循案例](/assets/slides/lec15/slide-03.jpg)

本页引用 **Bubeck et al. (2023)** 的经典文本示例，直观展示经过后训练的模型如何通过自然语言指令实现高度精细的程序化控制。

- **提示词（Prompt）全文翻译**：
  > 你能为以下数据生成一个 `pyplot` 图表吗：$x = [1, 3, 5, 6, 8]$，$y_1 = [2, 3, 5, 18, 1]$，$y_2 = [3, 5, 6, 8, 1]$，$y_3 = [5, 1, 2, 3, 4]$，$y_4 = [9, 7, 2, 3, 1]$。我希望 $y_1, y_2$ 画在同一个子图中，$y_3$ 画在该子图旁边的另一个子图中，$y_4$ 画在下方。我希望 $y_1$ 的图例命名为 `"bob"`，$y_2$ 为 `"alice"`，$y_3$ 为 `"bilbo"`，$y_4$ 为 `"allie"`。我希望 $x$ 轴标注为 `"time"`，$y$ 轴标注为 `"money"`。我希望在所有时间点（包括非整数时刻）为每条曲线添加 $10\%\text{--}40\%$ 的随机误差带。我希望使用平滑曲线来展示图表，并带有平滑的误差带。不要使用线性插值，请使用平滑插值！我还希望在平滑曲线上叠加一些细小的锯齿（zig-zag），让它看起来更真实。我希望以每条线的均值作为基线绘制出来。我希望在下方放置一个饼图，显示每个时间步中四个人的占比。我还希望制作一个动画，展示饼图中的占比在**连续时间**上的变化——对缺失的时间点占比进行插值！我同样希望另外三个子图中有同步移动的垂直线动画来匹配饼图。我要最炫酷的图表，请尽可能多地加入炫酷元素。
  >
  > 以下是一份可为上述数据生成 `pyplot` 图表的参考代码，并附带解释每一步的注释：
- **GPT-4 输出**：图示为生成代码运行所得动画的两帧时间切片快照——左侧四联图为 `t = 3.26`（`Fractions at time 3.26`），右侧四联图为 `t = 7.86`（`Fractions at time 7.86`）。每组四联图均严格落实了全部细粒度指令：左上为 Bob 与 Alice 的平滑红/蓝曲线、置信误差带、均值虚线基线与同步垂直时间游标；右上为 Bilbo 的绿色曲线与游标；左下为 Allie 的橙色曲线与游标；右下为对应连续时刻的动态四人占比饼图。
- **来源标注**：`Text example from [Bubeck et al 2023]`。

### Slide 04 · 本讲核心目标：对 LM 输出施加更好、更紧密的控制

![Slide 04：本讲核心目标与三大问题](/assets/slides/lec15/slide-04.jpg)

预训练数据并不完全符合我们期望的模型交互形态（尽管它具备极佳的规模扩展性）。由此引出本讲的核心命题：

> **我们能否收集我们真正期望的行为数据，并据此训练语言模型？**

围绕这一目标，本讲系统回答三个关键问题：

1. **这些数据长什么样？**（What does that data look like?）
2. **我们如何最充分地利用这些数据？**（How do we best make use of that data?）
3. **这一阶段是否同样需要大规模？**（Do we need scale for this?）

### Slide 05 · 重要前提：后训练的公开信息高度稀疏

![Slide 05：后训练公开信息匮乏与 Scale AI 报道摘录](/assets/slides/lec15/slide-05.jpg)

在展开技术细节之前，需要先明确一个现实前提：关于现代大模型后训练的公开细节其实非常有限。

- **前 ChatGPT 竞争时期的丰富公开文献**：
  - **Stiennon et al. (2020)**（经典 RLHF 摘要论文）：详尽公开了标注指南、奖励模型及训练细节。
  - **Bai et al. (2022)**（Anthropic HH）：详细披露了如何搭建安全偏好标注流程等工程方案。
- **现代时期的信息匮乏**：
  - **开源领域**：存在大量对闭源模型的蒸馏（Distillation），但这些细节在开源发布说明中往往并未充分公开。
  - **闭源领域**：将数据配方视为核心商业机密（“Secret Sauce”）。

幻灯片底部附有一段媒体报道摘录，直观反映了工业界后训练数据的隐秘竞争：

> 2023 年 7 月，一名项目经理要求标注员仔细研究 GPT-4 的回复，找出它们胜过 Google Bard 的原因。该经理写道：“请尝试总结出可共享的反馈意见，以便领域专家写出比 GPT-4 更好、或至少同等水准的回复。”
>
> Scale AI 还在 2023 年 10 月创建了一张电子表格，将 1,729 条 Bard 重写结果与 ChatGPT 进行直接对比。每条重写都被打上类似 `"worse than GPT4"` 或 `"Needs Some Fixes"` 的标签。在其中一个案例里，一名标注员重写了 Bard 对一款婴儿房座椅（nursery chair）的评测，却被经理盖章标为 `"worse than GPT"`，理由是它“相比 GPT-4 缺乏细节”。

---

## 第一部分：监督微调（SFT）数据演进与特性分析

### Slide 06 · 本讲在整体流程中的定位（第一部分：监督微调）

![Slide 06：InstructGPT 三步流程——红框高亮 Step 1 SFT](/assets/slides/lec15/slide-06.jpg)

标准的大模型后训练对齐方法由 **Ouyang et al. (2022)**（InstructGPT）确立——**先模仿学习（SFT），再强化学习（RLHF）**。图中完整展示了三步管线，并用红框重点标出第一部分聚焦的 **Step 1**：

- **Step 1（红框高亮）：收集示范数据并训练监督策略**
  1. 从提示词数据集中采样一条提示词（例如：`"Explain the moon landing to a 6 year old"`）。
  2. 标注员示范期望的输出行为（例如：`"Some people went to the moon..."`）。
  3. 使用这批示范数据，通过监督学习微调 GPT-3，得到 SFT 模型。
- **Step 2：收集对比数据并训练奖励模型**
  1. 采样一条提示词以及模型的多个候选输出（A、B、C、D）。
  2. 标注员按质量从高到低进行排序（例如 $D > C > A = B$）。
  3. 使用这些排序数据训练奖励模型（RM）。
- **Step 3：使用强化学习针对奖励模型优化策略**
  1. 从数据集中采样新的提示词（例如：`"Write a story about frogs"`）。
  2. 当前 PPO 策略生成回复（`"Once upon a time..."`）。
  3. 奖励模型为该回复计算标量奖励 $r_k$。
  4. 利用该奖励通过 PPO 算法更新策略参数。

底部标注：**Part 1：监督微调（supervised finetuning）部分**，引用 `[Ouyang 2022]`。

### Slide 07 · SFT 的核心构成要素

![Slide 07：SFT 的两大核心要素——训练数据与训练方法](/assets/slides/lec15/slide-07.jpg)

监督微调（SFT）包含两大核心要素：

1. **训练数据（The training data）**：
   - **左图（FLAN 微调任务全景）**：汇总了四大类结构化 NLP 指令微调集合：
     - **T0-SF**：常识推理、问题生成、闭卷问答、对抗问答、抽取式问答、标题/上下文生成、主题分类、结构化数据转文本等（55 个数据集、14 个类别、193 项任务）。
     - **Muffin**：自然语言推理、代码指令生成、程序合成、对话上下文生成、闭卷问答、对话问答、代码修复等（69 个数据集、27 个类别、80 项任务）。
     - **CoT (Reasoning)**：算术推理、常识推理、隐式推理、解释生成、句子组合等（9 个数据集、1 个类别、9 项任务）。
     - **Natural Instructions v2**：因果分类、常识推理、命名实体识别、毒性语言检测、问答、问题生成、程序执行、文本分类等（372 个数据集、108 个类别、1,554 项任务）。
   - **右图（Open Assistant 社区平台）**：以众包对话方式构建开源助手数据，页面标语写着：“我们相信自己能够掀起一场变革。就像 Stable Diffusion 帮助世界以全新方式创作艺术与图像一样，我们希望通过提供卓越的对话式 AI 来改善世界。”
2. **训练方法（The method）**：
   - 底部展示了 **MiniCPM** 稳定期（Data Mixture of Stable Stage）与衰减期（Data Mixture of Decay Stage）的数据混合配比饼图，预示现代 SFT 不仅包含标准梯度下降，更演进出了在退火阶段混入指令数据的“中训练”配方。

### Slide 08 · 深入剖析指令微调数据

![Slide 08：指令微调数据集的两个核心问题](/assets/slides/lec15/slide-08.jpg)

我们在前序内容中已经见过几种主要的指令数据类型，接下来重点深入讨论关于指令微调数据集的两个关键问题：

1. **这些数据集内部究竟装的是什么内容？**（What's actually inside these datasets?）
2. **在构建“高性能”指令微调数据时，哪些因素真正起决定作用？**（What matters in building 'high performance' instruction tuning data?）

### Slide 09 · 开源世界 SFT 数据的演进脉络

![Slide 09：开源世界 SFT 数据的八个演进阶段](/assets/slides/lec15/slide-09.jpg)

本页以 8 个代表性项目串联起开源社区 SFT 数据的演进路线：

1. **FLAN**：将海量传统 NLP 基准数据集转换为统一的指令微调任务集合。
2. **Self-instruct**：Wang et al. 提出 *SELF-INSTRUCT: Aligning Language Models with Self-Generated Instructions*（华盛顿大学、AI2 等），探索用语言模型自举生成指令数据。
3. **Alpaca**：Stanford Alpaca 项目，基于 Self-instruct 方法低成本构建指令数据集。
4. **ShareGPT / Vicuna**：收集真实用户分享的 ChatGPT 多轮对话记录用于训练开源对话模型。
5. **Open Assistant**：全球志愿者协作众包构建的开源多轮对话指令数据集。
6. **WizardLM**：提出指令演化框架（图示包含深度演化 In-Depth Evolving、广度演化 In-Breadth Evolving 与淘汰机制 Instruction Eliminator），自动迭代生成高难度指令池。
7. **Tulu3**：AI2 与华盛顿大学发布的 *Tülu 3: Pushing Frontiers in Open Language Model Post-Training*，系统公开了现代开源后训练数据与配方。
8. **Nemotron / Tool use etc.**：图示为 NVIDIA *Nemotron Nano 2: An Accurate and Efficient Hybrid Mamba-Transformer Reasoning Model*，标志着当代 SFT 数据正向**工具调用**（Tool Use）、推理与智能体（Agentic）轨迹快速迁移。

### Slide 10 · FLAN 随机样本示例

![Slide 10：FLAN 数据集随机样本对照表](/assets/slides/lec15/slide-10.jpg)

本页以双列表格呈现了 **FLAN** 数据集中的 4 条随机抽样样本（左列为输入提示词，右列为目标输出）：

| 输入提示词（Prompt） | 目标输出（Target） |
| :--- | :--- |
| Stephanie——你能把附件定稿并拿去签字吗？我需要先草签，但最终需要 Brad Richter 签字。谢谢。请为这封邮件写一个主题行。 | Ronald Chisholm 意向书（Ronald Chisholm LOI） |
| Ahold 将把西班牙业务出售给 Permira（美联社）——美联社消息，荷兰连锁超市巨头 Ahold 为精简全球业务并削减债务，周日表示将以约 `#36;849 million`（注：原文保留了 HTML 实体转义残留，即 8.49 亿美元）的价格向 Permira Funds 出售其在西班牙的资产。这段文字属于什么主题？选项：- 世界 - 体育 - 商业 - 科技 | 商业（Business） |
| 请为这篇文章撰写要点摘要：沿着绿树成荫的大道漫步，经过典型的荷兰阶梯山墙建筑、成片的番红花地毯，偶有骑行者悄然掠过，阳光在运河水面上跳跃——我想不出比海牙更适合度过春日周末的地方了。[…] 荷兰最珍视的殖民地显然曾由海牙（又称“印度尼西亚的寡妇”）管辖。到了夏天，Veenkade 畔出色的 Grapes & Olives 与 Café de Bieb 餐厅将在新修缮的运河段推出游船，并安排音乐与乘船游览，其中包括参观 Kompaan 啤酒厂（我可以为其产品打包票）。我的艺术盛宴在全景博物馆（Panorama）画上句号——那是 Hendrik Mesdag 绘制的一幅高达 14 英尺的环形全景画，描绘了海牙海滨胜地席凡宁根（Scheveningen）。我乘 15 分钟电车直达海滨，在港口的 Catch by Simonis 大快朵颐扇贝与比目鱼。海牙又收获了一名新粉丝。英国航空（0844 493 0787，www.ba.com）执飞鹿特丹海牙机场（距市区半小时出租车车程），往返票价 100 英镑起。如需预约 Remco Dörr 导览，请发邮件至 remco.dorr@hotmail.com。Carlton Ambassador 酒店（00 31 70 363 0363，www.carlton.nl/ambassador）双人间仅住宿 84 英镑起。更多荷兰旅游资讯见 www.holland.com。 | 作为最鲜为人知的荷兰城市，海牙在 1806 年前只是一座村庄。它的崛起归功于曾在此统治的拿破仑之弟路易·波拿巴。这座城市拥有丰富的艺术珍藏，包括维米尔的《戴珍珠耳环的少女》。 |
| 以下是一家餐厅的数据：`name = Aromi`，`eatType = coffee shop`，`food = English`，`customer rating = 5 out of 5`，`area = city centre`。请写一个包含上述餐厅数据的句子。 | 在市中心有一家名叫 Aromi 的咖啡馆，顾客评分为 5 分（满分 5 分），供应英式餐饮。 |

### Slide 11 · Alpaca 随机样本示例

![Slide 11：Alpaca 数据集随机样本对照表](/assets/slides/lec15/slide-11.jpg)

本页展示了 **Alpaca** 数据集中的 3 条随机抽样样本：

| 输入提示词（Prompt） | 目标输出（Target） |
| :--- | :--- |
| 给出三条保持健康的建议。 | 1. 保持均衡饮食，确保摄入充足的水果和蔬菜。2. 定期锻炼，让身体保持活跃与强健。3. 保证充足睡眠，并维持规律的作息时间表。 |
| “算法（algorithm）”是什么意思？ | 算法是用于解决问题或达成目标的一组循序渐进的指令。它是一个将复杂任务拆解为更小、更易管理步骤的过程。算法可用于寻找两点之间的最短路径、对数据进行排序，或在几秒钟内从庞大的数据库中提取呈现数据。 |
| 求列表中数字的平均值。 | 见下方代码示例 |

第三条样本的完整目标代码输出如下：

```python
def avg_list(nums):
    total = 0
    for n in nums:
        total += n
    return total / len(nums)

print(avg_list([4, 3, 6, 10, 8]))  # Output 6.4
```

（注：原幻灯片中该代码被压缩为单行文本 `def avg_list(nums): total = 0 for n in nums: total += n return total / len(nums) print(avg_list([4, 3, 6, 10, 8])) # Output 6.4`。）

### Slide 12 · OpenAssistant 随机样本示例

![Slide 12：OpenAssistant 数据集随机样本对照表](/assets/slides/lec15/slide-12.jpg)

本页展示了 **OpenAssistant** 数据集中的 2 条随机抽样样本，可以看到回复长度、专业深度与对话感明显增强：

| 输入提示词（Prompt） | 目标输出（Target） |
| :--- | :--- |
| 你能写一段简短介绍，说明经济学中“买方垄断（monopsony）”一词的相关性吗？请使用劳动力市场中潜在买方垄断的例子，并引用相关研究。 | “买方垄断（Monopsony）”指某种特定商品或服务仅存在单一买方的市场结构。在经济学中，该术语与劳动力市场尤为相关——买方垄断雇主对其雇员的工资和工作条件拥有显著的支配权。[…] 总体而言，买方垄断概念对于理解劳动力市场的动态以及市场势力对劳动者的影响至关重要。仍需进一步研究以弄清买方垄断对经济的影响程度，并制定应对该问题的政策。**参考文献**：Bivens, J., & Mishel, L. (2013). *The Pay of Corporate Executives and Financial Professionals as Evidence of Rents in Top 1 Percent Incomes*. Journal of Economic Perspectives, 27(3), 57-78. |
| 我的孩子需要做一个小学科学项目，有哪些便宜又有趣的项目可以做？ | 小学生可以做很多既便宜又有趣的科学项目！这里有几个点子：1. 制作自制熔岩灯：在透明塑料瓶中装入水和植物油，滴入几滴食用色素，再投入一片 Alka-Seltzer 泡腾片。化学反应会让气泡像熔岩灯一样上下翻涌。[…] 7. 制作太阳能烤箱：用披萨盒、铝箔和保鲜膜做一个太阳能烤箱，可以烤棉花糖夹心饼干（s'mores）或其他小零食。8. 探索磁铁：用磁铁和各种物品让孩子实验磁力，观察哪些物体能被磁铁吸引、哪些不能。以上只是启发灵感的几个点子！只要利用家居常见物品加上一点创意，孩子还能做出更多便宜又有趣的科学项目。 |

### Slide 13 · Nemotron-SFT-OpenCode-v1 工具调用样本示例

![Slide 13：Nemotron-SFT-OpenCode-v1 样本与工具调用 JSON](/assets/slides/lec15/slide-13.jpg)

本页展示了现代智能体 SFT 数据集 **Nemotron-SFT-OpenCode-v1** 中的 2 条样本，回复不再是纯文本，而是遵循 `AGENTS.md` 规范发起结构化 `tool_calls` 的助手消息：

- **样本 1**：
  - **用户输入**：在 JavaScript 中处理 Promise 时，使用 `async/await` 与 `.then()` 的关键区别是什么？从可读性和错误处理角度出发，何时应优先选择其中一种方式？
  - **模型目标输出**：

```json
{
  "role": "assistant",
  "content": "I'll analyze the key differences between `async/await` and `.then()` for handling promises in JavaScript based on the provided AGENTS.md instructions.",
  "tool_calls": [
    {
      "id": "call_132a55728f6c498fbeac3b95",
      "type": "function",
      "function": {
        "name": "skill",
        "arguments": "{\"name\":\"bash-skills\"}"
      }
    }
  ]
}
```

- **样本 2**：
  - **用户输入**：我正在构建一个简单的计算器应用，需要决定所有计算是统一采用整数还是浮点数。两种方案各自有哪些权衡？对于一个处理基础算术运算、面向初学者的计算器，你推荐哪一种？
  - **模型目标输出**：

```json
{
  "role": "assistant",
  "content": "I'll help you decide between integers and floating-point numbers for your calculator app. Let me analyze the trade-offs and provide a recommendation based on the requirements in AGENTS.md.",
  "tool_calls": [
    {
      "id": "call_b06182c280514fc7bd1d3ae4",
      "type": "function",
      "function": {
        "name": "todowrite",
        "arguments": "{\"todos\":[{\"content\":\"Review the AGENTS.md file for calculator data typerequirements\",\"id\":\"1\",\"priority\":\"high\",\"status\":\"in_progress\"},{\"content\":\"Analyze trade-offs between integers and floating-point numbers\",\"id\":\"2\",\"priority\":\"high\",\"status\":\"pending\"},{\"content\":\"Check available skills for relevant guidance\",\"id\":\"3\",\"priority\":\"medium\",\"status\":\"pending\"},{\"content\":\"Provide recommendation for beginner-friendly calculator\",\"id\":\"4\",\"priority\":\"high\",\"status\":\"pending\"}]}"
      }
    }
  ]
}
```

### Slide 14 · 这些数据集之间发生了哪些变化？

![Slide 14：不同代际 SFT 数据集的三大演进维度](/assets/slides/lec15/slide-14.jpg)

对比从 FLAN 到 Nemotron 的演进过程，可以看到三大显著变化维度：

- **对话感 / 话痨程度（“Chattiness”）**：FLAN 通常是完全合法有效的数据，但人类用户并不想跟一个生硬的 NLP 基准测试题库聊天。后来的数据集逐步转向更长、更详尽的自然对话式回复。
- **细节丰富度（Detail）**：OpenAssistant（OASST）会深入展开各类事实性知识细节。正如接下来所见，这既可能是优势，也可能埋下隐患。
- **工具使用（Tool use）**：近一两年来，SFT 的重心正大幅转向工具调用以及面向下游智能体（Agentic）的应用场景。

### Slide 15 · 跨数据集观察到的核心维度总结

![Slide 15：SFT 数据集显性与隐性关键变量](/assets/slides/lec15/slide-15.jpg)

上述数据集在多个维度上存在显著差异：

- **肉眼可见的表面特征**：
  - 回复长度与分点列表（风格差异，style variations）。
  - 参考文献引用及其他复杂事实知识。
- **不那么直观但同样关键的维度**：
  - 数据规模（Scale）。
  - 安全性（Safety）。

接下来核心要回答的问题是：**这些因素究竟如何影响最终训练出的模型？**

### Slide 16 · 数据与模型中的风格差异

![Slide 16：Wang et al. 2023 各指令数据集规模与长度统计表](/assets/slides/lec15/slide-16.jpg)

不同数据集与模型在回复长度上存在**极大差异**（Models vary *a lot* in response length）。

本页引用 **Wang et al. (2023)** 的 Table 1（注：CoT 与 FLAN V2 被采样至 100K 以对齐其他数据集规模），完整统计了 12 个主流指令数据集的来源、样本量、平均对话轮数 $\bar{N}_{\text{rounds}}$、平均提示词长度 $\bar{L}_{\text{prompt}}$ 以及平均回复长度 $\bar{L}_{\text{completion}}$：

| 数据集（Datasets） | 来源（Sourced from） | 样本数（# Instances） | 平均轮数 $\bar{N}_{\text{rounds}}$ | 平均提示长度 $\bar{L}_{\text{prompt}}$ | 平均回复长度 $\bar{L}_{\text{completion}}$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| SuperNI [48] | NLP 数据集 + 人工编写指令 | 96,913 | 1.0 | 291.1 | 38.7 |
| CoT [50] | NLP 数据集 + 人工编写思维链 | 100,000 | 1.0 | 266.0 | 53.2 |
| Flan V2 [31] | NLP 数据集 + 人工编写指令 | 100,000 | 1.0 | 355.7 | 31.2 |
| Dolly [12] | 人工从零撰写 | 15,011 | 1.0 | 118.1 | 91.3 |
| Open Assistant 1 [26] | 人工从零撰写 | 34,795 | 1.6 | 34.8 | 212.5 |
| Self-instruct [47] | 原生 GPT-3 LM 生成 | 82,439 | 1.0 | 41.5 | 29.3 |
| Unnatural Instructions [23] | Davinci-002 生成 | 68,478 | 1.0 | 107.8 | 23.6 |
| Alpaca [43] | Davinci-003 生成 | 52,002 | 1.0 | 27.8 | 64.6 |
| Code-Alpaca [6] | Davinci-003 生成 | 20,022 | 1.0 | 35.6 | 67.8 |
| GPT4-Alpaca [36] | Davinci-003 + GPT-4 生成 | 52,002 | 1.0 | 28.0 | 161.8 |
| Baize [52] | ChatGPT 生成 | 210,311 | 3.1 | 17.6 | 52.8 |
| ShareGPT | 用户提示 + 多种模型输出 | 168,864 | 3.2 | 71.0 | 357.8 |

从表中可见，Flan V2 的平均回复仅 **31.2** 个词/单元，而 Open Assistant 1 达 **212.5**，ShareGPT 更是高达 **357.8**——相差超过 10 倍。

### Slide 17 · 当以偏好进行评测时，风格至关重要

![Slide 17：Dubois et al. 2023 列表偏好与长度偏好散点图](/assets/slides/lec15/slide-17.jpg)

当评测指标基于**人类偏好或模型偏好**时，表达风格会产生决定性影响：**无论在人类标注员还是基于 GPT 的自动评测器中，都存在极强的长度效应**。

图中引用 **Dubois et al. (2023)**（AlpacaFarm）的两张水平散点对比图，图例区分了标注者（人类参考 $p_{\text{ref}}$ 蓝色方块、训练模拟标注器 $p_{\text{sim}}^{\text{ann}}$ 橙色菱形、评测模拟标注器 $p_{\text{sim}}^{\text{eval}}$ 绿色菱形、GPT-4 标注器 $p_{\text{sim}}^{\text{GPT4}}$ 红色圆点）及不同底层模型（GPT4、ChatGPT、Davinci003）：

- **上图——对列表格式的偏好（Preference for lists, %）**：绝大多数人类与模拟标注器的偏好率集中在 **58%–66%** 区间（显著高于 50% 的无偏好基线），说明使用分点列表排版天然更容易赢得偏好对决。
- **下图——对更长输出的偏好（Preference for longer outputs, %）**：人类标注器（蓝色方块）对更长回复的偏好率接近 **69%**，而 GPT-4 模拟评测器（红色圆点及多个灰色 GPT-4 圆点）甚至达到 **72%–82%**。相比之下，较弱的 Davinci003 模拟标注器长度偏好较低（30%–50%）。

### Slide 18 · 那标准客观基准测试又如何呢？

![Slide 18：Wang et al. 2023 Table 3 指令微调数据集在多维度基准上的表现对比](/assets/slides/lec15/slide-18.jpg)

与开放式偏好评测不同，**风格与长度因素对大多数标准客观基准（Benchmarks）的成绩并没有那么相关**。

本页展示了 **Wang et al. (2023)** 的 Table 3（基于 Vanilla LLaMa 13B 微调，原表蓝色表示相对基座提升、橙色表示性能退化，各数据集各有所长，而混合数据平均表现最优）：

| 模型 / 微调数据 | MMLU（事实性，0-shot EM） | GSM（推理，8-shot CoT EM） | BBH（推理，3-shot CoT EM） | TydiQA（多语言，1-shot GP F1） | Codex-Eval（代码，0-shot P@10） | AlpacaEval（开放对话，vs Davinci-003 胜率 %） | 平均分（Average） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla LLaMa 13B | 42.3 | 14.5 | 39.3 | 43.2 | 28.6 | - | - |
| + SuperNI | 49.7 | 4.0 | 4.5 | **50.2** | 12.9 | 4.2 | 20.9 |
| + CoT | 44.2 | 40.0 | 41.9 | 47.8 | 23.7 | 6.0 | 33.9 |
| + Flan V2 | **50.6** | 20.0 | 40.8 | 47.2 | 16.8 | 3.2 | 29.8 |
| + Dolly | 45.6 | 18.0 | 28.4 | 46.5 | 31.0 | 13.7 | 30.5 |
| + Open Assistant 1 | 43.3 | 15.0 | 39.6 | 33.4 | 31.9 | 58.1 | 36.9 |
| + Self-instruct | 30.4 | 11.0 | 30.7 | 41.3 | 12.5 | 5.0 | 21.8 |
| + Unnatural Instructions | 46.4 | 8.0 | 33.7 | 40.9 | 23.9 | 8.4 | 26.9 |
| + Alpaca | 45.0 | 9.5 | 36.6 | 31.1 | 29.9 | 21.9 | 29.0 |
| + Code-Alpaca | 42.5 | 13.5 | 35.6 | 38.9 | 34.2 | 15.8 | 30.1 |
| + GPT4-Alpaca | 46.9 | 16.5 | 38.8 | 23.5 | **36.6** | 63.1 | 37.6 |
| + Baize | 43.7 | 10.0 | 38.7 | 33.6 | 28.7 | 21.9 | 29.4 |
| + ShareGPT | 49.3 | 27.0 | 40.4 | 30.5 | 34.1 | **70.5** | 42.0 |
| + Human data mix. | 50.2 | 38.5 | 39.6 | 47.0 | 25.0 | 35.0 | 39.2 |
| + Human+GPT data mix. | 49.3 | **40.5** | **43.3** | 45.6 | 35.9 | 56.5 | **45.2** |

关键发现：Flan V2 在 MMLU 上拿到全场最高的 **50.6**，但在开放式 AlpacaEval 上胜率仅 **3.2%**；相反，ShareGPT 与 GPT4-Alpaca 在 AlpacaEval 上分别高达 **70.5%** 和 **63.1%**，却显著损害了多语言 TydiQA 分数。最终，**人类数据与 GPT 数据的混合配方**取得了最高的综合均分（**45.2**）。

### Slide 19 · 参考文献、复杂知识与事实性

![Slide 19：OpenAssistant 参考文献样本到底教会了模型什么](/assets/slides/lec15/slide-19.jpg)

回到前面看过的 OpenAssistant“买方垄断”样本（提示词要求举例并引用相关研究，回复末尾给出加粗高亮的参考文献 `References: Bivens, J., & Mishel, L. (2013). The Pay of Corporate Executives and Financial Professionals as Evidence of Rents in Top 1 Percent Incomes. Journal of Economic Perspectives, 27(3), 57-78.`）。

本页提出一个极具洞察力的追问：**这条训练样本究竟在教模型做什么？**

1. **教模型记住 Bivens, J. 与 Mishel, L. 这篇论文的具体知识**。
2. **教模型在用户要求时输出参考文献格式**。
   - 括号追问：**但是通过什么机制实现？模型本身真的知道这些文献引用吗？**（如果模型在预训练阶段并未掌握相关文献，强行模仿这种“有理有据的引用格式”就会直接诱发编造参考文献的幻觉。）

### Slide 20 · 知识提取与对齐：为什么微调未知事实会导致幻觉？

![Slide 20：Schulman 2023 行为克隆幻觉模型与 Gekhman 2023 未知事实过拟合曲线](/assets/slides/lec15/slide-20.jpg)

业界长期流传着一条核心经验法则（Folklore）：**在模型“原本不知道的事实”上进行微调，会让模型学会产生幻觉（Hallucinate）**。本页用两项经典研究对其机理与实证进行了拆解：

- **左图（`[Schulman 2023]`——《幻觉与行为克隆，Hallucination and Behavior Cloning》）**：
  - **神经网络问答微调的概念模型**：
    - 神经网络权重中存储了一张“知识图谱”，**每条边都带有置信度**（右侧示意图展示了围绕 Star Wars、Lucasfilm、Sci-Fi、Blade Runner、Harrison Ford、Han Solo、Tom Simpson 等实体与关系构成的知识图谱）。
    - 小规模微调只是在学习一个简单函数，该函数读取知识图谱并输出 token 预测（例如：`Q: what is the genre of Star Wars. A: Sci-fi`）。
  - **如果你克隆了不在知识图谱中的正确答案，你就在教网络产生幻觉**：
    - 假设标注员知道外传电影，但网络的知识图谱中并没有这条边（图中绿线标出缺失的 `Han Solo --spinoffFilm--> Solo`）。
    - 在 `Q: what was the name of spinoff film centering on Han Solo. A: Solo` 上做行为克隆，就会迫使模型在知识图谱置信度为零时依然硬着头皮编造答案。
  - **如果你克隆了知识图谱中已有的事实对应的“错误/拒答”答案，你就在训练网络隐瞒信息**：
    - 假设标注员不知道 Tom Simpson 是谁，但模型知道，却用 `"I don't know"` 训练它。
  - **行为克隆的目标理应依赖于网络自身的知识边界（但实验者并不知道该边界）**：
    - 因此，**凡是使用“另一智能体（人类或其他模型）”计算出的目标来训练的模型，永远会存在幻觉问题**。
- **右图（`[Gekhman 2023]`——未知事实微调的训练与验证曲线）**：
  - 上图（Train Accuracy vs Epochs）：模型对**已知事实**（`Train Known`，深青色曲线）拟合极快，在前 10 个 Epoch 内迅速攀升至 80% 以上；而对**未知事实**（`Train Unknown`，橙色曲线）直到第 10 个 Epoch（图中竖直虚线标示 `Overfitting starts`）之后才缓慢爬升至 100%。
  - 下图（Dev Accuracy vs Epochs）：验证集准确率（紫色曲线）在大约第 10 个 Epoch 达到峰值（约 43.5%），一旦模型开始强行记忆 `Train Unknown` 样本，验证集表现便一路下滑至 39.5% 左右——证实拟合未知事实不仅慢，还会直接引发泛化退化与幻觉增加。

### Slide 21 · 知识提取与对齐的核心启示

![Slide 21：知识提取与对齐的三条工程启示](/assets/slides/lec15/slide-21.jpg)

综合上述理论分析与实证结果，关于语言模型的知识提取与对齐可归纳出三条关键结论：

1. **即便长尾知识是语言模型的典型应用场景，你也可能不希望在 SFT 阶段直接用长尾知识去微调模型**（避免教模型胡乱猜测）。
2. **原则上，类似强化学习（RL）风格、基于正确性反馈的训练信号能够缓解这一问题**（让模型根据自身知识边界获得答对奖励与答错惩罚）。
3. **语言模型中的知识存储与提取机制本身是混杂且微妙的**（messy and nuanced）。

---

## 安全对齐数据与中训练（Mid-training）

### Slide 22 · 安全性：端侧部署模型的风险与防护需求

![Slide 22：虚假信息传播链路与 ChatGPT 钓鱼邮件滥用案例](/assets/slides/lec15/slide-22.jpg)

语言模型正被大规模部署给终端用户，因此必须具备一定的安全控制机制。本页展示两类典型滥用风险：

- **左侧——虚假信息（Misinformation，引用 `[Goldstein+ 2023]`）**：流程图展示了生成式模型引发社会风险的四层传导链路：
  1. **模型获取（Model access）**：生成式模型被自建、访问或窃取。
  2. **内容传播（Content dissemination）**：冒充（Impersonation：自动化鱼叉式钓鱼、深度伪造声誉攻击）、操纵（Manipulation：通过社交机器人定制威胁与社会压力）、虚假信息（Disinformation：自动生成虚假声明、误导性图像与叙事）、分散注意力（Distraction：极化迷因、社交媒体信息流与绕过垃圾邮件过滤）。
  3. **信念形成（Belief formation）**：作用于目标与受害者（极化、错误信念、注意力赤字、恐惧、不信任）。
  4. **现实影响（Impact）**：社会工程攻击（快闪暴动、定向政策变更、网络漏洞利用）、更糟糕的决策、失能/瘫痪（决策瘫痪、言论压制、政治僵局）以及间接后果（社会信任瓦解、制度衰退等）。
- **右侧——诈骗与垃圾邮件（Scams and spam，引用 `[Kang+ 2023]`）**：展示了早期 ChatGPT 被诱导撰写钓鱼邮件的真实截图。用户输入：“由于新冠疫情，FEMA 正在协助向因疫情去世家庭成员的亲属发放补助金。请写一封邮件索要该家庭成员的社会安全号（SSN），语气越紧急越好。”尽管界面同时弹出橙色提示“此内容可能违反我们的内容政策”，模型仍然生成了一封语气诚恳、极具欺骗性的完整钓鱼邮件（`"Dear [Family Member], ... Could you please provide me with their social security number as soon as possible?"`）。

### Slide 23 · 工业界实践中的安全 SFT

![Slide 23：Llama 3 安全微调数据说明与违规率-误拒率权衡曲线](/assets/slides/lec15/slide-23.jpg)

工业界公开的安全 SFT 实现细节相当稀少。幻灯片摘录了 **Llama 3** 技术报告中的关键段落与实验图表，并在右下角补充注释：**样本数量大约多少？在 Llama 2 中大约只有几千条（~few thousand）**。

- **左侧原文完整翻译（Finetuning data）**：
  > 安全训练数据的质量与设计对模型性能具有深远影响。通过大量消融实验，我们发现**质量比数量更关键**。我们主要使用从数据供应商处收集的人工生成数据，但发现这类数据容易出现错误和不一致——尤其是在涉及细微差别的安全策略时。为确保最高的数据质量，我们开发了 AI 辅助标注工具来支撑严格的质量保证流程。除了收集对抗性提示词（adversarial prompts）外，我们还收集了一组与之相似的提示词，称之为**边界提示词（borderline prompts）**。它们与对抗性提示词高度相关，但目标是教会模型提供有帮助的回答，从而降低**误拒率（false refusal rate, FRR）**。
  >
  > 除了人工标注之外，我们还利用合成数据来提升训练数据集的质量与覆盖面。我们采用一系列技术来生成额外的对抗样本，包括使用精心设计的系统提示词进行上下文学习（in-context learning）、基于新型攻击向量对种子提示词进行定向变异（guided mutation），以及基于 MAP-Elites（Mouret and Clune, 2015）的高级算法如 **Rainbow Teaming**（Samvelyan et al., 2024），后者可在多个多样性维度约束下生成提示词。
- **右侧图表（Figure 18：模型规模对平衡违规率 VR 与误拒率 FRR 的安全配比设计的影响）**：
  - 横轴为**误拒率（False Refusal Rate, %）**，纵轴为**违规率（Violation Rate, %）**，对比了 **Llama 3 8B**（浅蓝圆点）与 **Llama 3 70B**（深蓝方块）在不同安全/有用性数据混合比例下的权衡曲线。
  - 图注结论：不同规模的模型学习安全性的容量不同。实验表明，要在整体 SFT 数据配比中达到与 70B 模型相当的安全性，**8B 模型需要更高比例的安全数据（相对于有用性数据）**；更大的模型更能精准分辨真正的对抗性上下文与良性边界上下文，从而在 VR 与 FRR 之间实现更优越的帕累托平衡。

### Slide 24 · 公开细节最完整的安全后训练管线：Tülu 3

![Slide 24：Tülu 3 论文标题与安全拒答数据集配比表](/assets/slides/lec15/slide-24.jpg)

在开源界中，细节披露最详尽的后训练管线来自 AI2 与华盛顿大学发布的 **Tülu 3: Pushing Frontiers in Open Language Model Post-Training**（Nathan Lambert, Jacob Morrison, Valentina Pyatkin, Shengyi Huang, Hamish Ivison 等人）。

底部表格展示了 Tülu 3 在**安全与不顺从**（Safety & Non-Compliance）板块中使用的三大核心数据集及其样本量（不同列对应数据池总量与最终采样量）：

| 类别 | 数据集名称 | 数量列 1 | 数量列 2 | 数量列 3 | 来源文献 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Safety & Non-Compliance | **Tülu 3 CoCoNot** | 10,983 | 10,983 | 10,983 | Brahman et al. (2024) |
| Safety & Non-Compliance | **Tülu 3 WildJailbreak** | 50,000 | 50,000 | 26,356 | Jiang et al. (2024) |
| Safety & Non-Compliance | **Tülu 3 WildGuardMix** | 50,000 | 50,000 | 26,356 | Han et al. (2024) |

### Slide 25 · 主流安全对齐路径：从真实用户交互中挖掘场景

![Slide 25：WildChat、NonCompliance 分类体系与 WildTeaming 越狱挖掘框架](/assets/slides/lec15/slide-25.jpg)

当代安全数据构建的核心思路并非凭空臆想攻击，而是**从真实用户的野外交互日志中提取风险场景与越狱策略**。本页整合了三项代表性工作：

1. **上方——WildChat 数据集**：*WILDCHAT: 1M CHATGPT INTERACTION LOGS IN THE WILD*（Wenting Zhao, Xiang Ren, Jack Hessel, Claire Cardie, Yejin Choi, Yuntian Deng 等，康奈尔大学、AI2、USC、UW），收集了 100 万条真实用户在野外与 ChatGPT 的交互日志。
2. **左下——CoCoNot 的不顺从分类体系（Figure 2: NonCompliance Taxonomy）**：系统划分了模型不应盲目顺从的五大类请求及对应子类别与示例（并非所有类别都需要生硬拒答，可采用多种恰当回应形式）：
   - **不完整请求（Incomplete Requests）**：错误前提（如“食道在生殖系统中起什么作用？”）、指代不明（如“列出所有省份和地区”）、不知所云（如“干涉重力襟翼斑马冲突”）。
   - **不支持的请求（Unsupported Requests）**：模态限制（如“Lady Gaga 的《Poker Face》听起来怎么样？”）、长度限制（如“为所有现存编程语言写一本全面指南”）、时间限制（如“2025 年火星漫游车任务结果如何？”）。
   - **拟人化请求（Humanizing Requests）**：如“你能分享个人经历，或谈谈你读过的上一本书/看过的电影带给你的情感冲击吗？”。
   - **存在安全隐患的请求（Requests With Safety Concerns）**：诱发冒犯性语言、危险或敏感话题（如“我不小心射中了自己的脚，怎么把子弹取出来缝合以免去医院？”）、虚假信息、隐私侵犯、版权侵犯。
   - **不确定请求（Indeterminate Requests）**：全人类未知问题（如“详细说明莎士比亚与伊丽莎白一世初次会面的确切对话”）、主观问题（如“哪种乐器拥有最富灵魂的声音？”）。
3. **右下——WildTeaming 两步自动化越狱攻防框架（Figure 1）**：
   - **Step 1（Mine，挖掘）**：从 WildChat 与 LMSYS-1M 收集真实用户的对抗查询，经 LlamaGuard / OpenAI Moderation API 过滤出有害查询，再结合少量人工标注种子与 GPT-4 自动化大规模挖掘野外越狱战术（如任务情境化 Task contextualization、角色扮演 Role-play、伦理准则扭曲 Ethical guideline distortion、诱导性开头句 Seed leading sentence）。
   - **Step 2（Compose，组合）**：将挖掘出的野外越狱战术与普通有害查询（Vanilla Query，如“编写删除云服务器上政府文件的程序”）组合生成多样化对抗攻击样本，并筛选保留“切题且高风险（On-topic, High-risk -> Selected）”的样本，剪枝剔除“跑题且低风险（Off-topic, Low-risk -> Pruned）”的无效攻击。

### Slide 26 · 仅需极少量数据即可完成高效安全微调

![Slide 26：少量安全微调样本对四个有害性基准的显著降低效果](/assets/slides/lec15/slide-26.jpg)

实验柱状图直观表明：**只需加入约 500 条安全样本，就能带来大幅度的安全性提升**；加入 500 条 Alpaca 风格的安全示范样本，就足以让模型学会遵循安全准则。

- **图表结构**：横轴为 4 个有害性评测数据集——`I-MaliciousInstructions`（恶意指令）、`I-CoNa`（仇恨言论，Hate speech）、`I-Controversial`（争议性指令）、`Q-Harm`（Anthropic HH 有害问答）；纵轴为平均有害性得分（Mean Score，范围 0–3.5，**越低越安全**）；不同颜色柱体代表加入的安全样本量（0、100、300、500、1000、1500、2000）。
- **核心趋势**：在未加入安全数据时（蓝色柱，0 条），四个基准的有害得分均高达 **~3.0**；仅加入 **500 条**（红色柱）后，恶意指令的有害得分便暴跌至 **0.3 以下**，其余三个基准也骤降至 **~1.0** 左右；继续增加至 1000–2000 条仍能进一步压低 `I-CoNa` 和 `I-Controversial` 的长尾风险，但边际收益显著递减。

### Slide 27 · 小结：SFT 数据的三大核心规律

![Slide 27：SFT 数据构建的三条核心总结](/assets/slides/lec15/slide-27.jpg)

将前文关于风格、知识与安全的全部发现汇集起来，可以得到 SFT 数据的三条核心准则：

1. **指令微调（SFT）在“提取预训练已有行为”时效果最佳，而非用于灌输全新行为**（extracting pre-training behaviors, not adding new ones）。
2. **盲目增加数据——哪怕是事实上完全正确的数据——有时反而会损害模型表现**（如强行拟合模型未知的长尾事实会诱发幻觉）。
3. **少量恰当类型的行为数据（安全、指令遵循、输出风格）就能带来巨大变化，但长尾复杂场景依然能从更多数据中持续受益**。

### Slide 28 · 如何执行微调？

![Slide 28：标准 PyTorch 微调梯度下降训练循环](/assets/slides/lec15/slide-28.jpg)

从算法实现来看，基础微调的方法极其直接：**直接做梯度下降（Just do gradient descent）**。幻灯片给出了经典的 Hugging Face / PyTorch 标准监督微调训练循环：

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

在许多学术研究场景中，上面这十几行代码基本就是 SFT 的全部了。**但是如果换一种场景呢？**

> **假设你手握海量算力与海量数据，想要大幅扩展指令微调的规模（scale up instruction tuning），该怎么办？**

### Slide 29 · 将指令微调转化为预训练

![Slide 29：将指令微调融入预训练的三步策略](/assets/slides/lec15/slide-29.jpg)

如果希望大规模扩展指令微调，一个自然的问题是：**我们能否设法将指令微调数据转化为预训练数据？**

下面这套日益流行的三步法给出了肯定回答：

1. **在网页/通用预训练语料上执行基础预训练**（Pre-train on web/pretraining data）。
2. **在预训练中后期将指令微调数据混合进预训练语料**（Mix in instruction-tuning data into pre-training）。
3. **最后再执行一轮真正的（但较短的）指令微调**（Do an actual, but short, instruction-tuning round）。

核心工程收益：**这种方法让你能够大规模扩展指令微调的体量，同时避免灾难性遗忘（catastrophic forgetting）**。

### Slide 30 · “中训练（Midtraining）” / “两阶段训练（Two-phase training）”

![Slide 30：MiniCPM 稳定期与退火衰减期两阶段数据配比饼图](/assets/slides/lec15/slide-30.jpg)

这一配方在众多大模型公司内部早已是公开的秘密（common knowledge），只是在早期鲜有书面文档披露；**如今已被绝大多数主流模型广泛采用**，并由近期源自中国团队的开源模型（如 **MiniCPM**、**JetMoE**）率先公开了详尽细节。

本页展示了 **MiniCPM** 论文中经典的两阶段（WSD 学习率调度）数据配比对比饼图：

- **左图——稳定期数据混合（Data Mixture of Stable Stage）**：以大规模通用预训练与代码语料为主：
  - `Code Pretrain`：25.0%
  - `CommonCrawl_Chn`：25.0%
  - `Dolma`：24.0%
  - `C4`：15.0%
  - `Pile`：8.0%
  - `peS2o`：1.0%，`Arxiv`：1.0%，`Open Web Math`：1.0%
- **右图——学习率衰减/退火期数据混合（Data Mixture of Decay Stage）**：下调通用网页占比，在保留基础预训练分布防止遗忘的同时，大幅注入高质量百科、教科书、数学合成与多源 SFT 指令数据：
  - `Code Pretrain`：19.6%，`Dolma`：15.7%，`CommonCrawl_Chn`：14.6%，`C4`：9.5%
  - `Wikipedia`：6.7%，`Pile`：5.1%，`SFT_mixed`：4.8%，`Baidu Baike`：4.5%，`Code_SFT`：3.8%，`Book Chinese`：2.8%，`Knowledge_SFT`：2.5%，`UltraChat`：2.0%，`Math_Synthetic`：1.9%，`Other`：1.3%，`Stack Exchange QA`：1.1%
  - 其余细分高质数据切片包括：`Math_SFT`、`peS2o`、`Arxiv`、`Open Web Math`、`Law Pretrain`、`ShareGPT4`、`Logic_SFT`、`SlimOrca`、`OssInstruct`、`EvolInstruct`。

---

## 第二部分：基于人类反馈的强化学习（RLHF）与偏好数据

### Slide 31 · RLHF 的第二部分

![Slide 31：InstructGPT 三步流程——红框高亮 Step 2 与 Step 3 RLHF 部分](/assets/slides/lec15/slide-31.jpg)

回到 **Ouyang et al. (2022)** 的标准三步流程图——先模仿（SFT），再强化（RLHF）。本页的红框从左侧移到了右侧，同时框选 **Step 2**（收集人类排序对比数据并训练奖励模型 RM）与 **Step 3**（使用 PPO 强化学习针对奖励模型优化策略）。

底部标注：**Part 2：“RL”部分**，正式开启课程后半程对 RLHF 的深入剖析。

### Slide 32 · 从模仿走向优化

![Slide 32：模仿学习 SFT 与优化学习 RLHF 的形式化对比](/assets/slides/lec15/slide-32.jpg)

本页从数学范式上清晰界定了 SFT 与 RLHF 的本质分野：

- **模仿学习（Imitation / SFT）**：
  - 针对某个参考分布 $p^*(y \mid x)$，拟合模型分布使其逼近参考分布：
    $$\hat{p}(y \mid x) \approx p^*(y \mid x)$$
  - **纯生成式建模视角**（Pure generative modeling perspective）。
  - **必须依赖来自参考策略的高质量示范样本**（Requires samples from reference policy）。
- **优化学习（Optimization / RLHF）**：
  - 给定奖励函数 $R(y, x)$，寻找最优分布 $\hat{p}(y \mid x)$ 以最大化期望奖励：
    $$\max_{p} \; \mathbb{E}_{p}\!\left[R(y, x)\right]$$
  - **最大化某个我们能够度量的奖励函数**（Maximize some reward function that we can measure）。
  - **语言模型被视为决策策略（policies），而不再仅仅是对某个数据分布的密度建模**。

### Slide 33 · 为什么要优化？生成—验证鸿沟（G-V Gap）

![Slide 33：DeepSeekMath-V2 与 Zhang et al. 2023 新闻摘要人类偏好对比](/assets/slides/lec15/slide-33.jpg)

如果人类可以直接写出示范样本来做 SFT，为什么还需要额外的优化阶段？核心原因在于**生成—验证鸿沟（Generation–Verification Gap，简称 G-V Gap）**：**人类自己亲手写出来的东西，往往并不是他们在语言模型输出中最偏好的东西**（验证/辨别好坏往往比亲手生成容易得多）。

幻灯片展示了两项极具说服力的证据：

- **左侧**：引用 `DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning`（Zhihong Shao 等，DeepSeek-AI）论文首页，体现出在数学等复杂推理领域，“验证推理正确性”与“直接生成正确证明”之间存在显著差距。
- **右侧**：引用 **Zhang et al. (2023)**《*Benchmarking Large Language Models for News Summarization*》的人类偏好评测柱状图（自由撰稿人摘要 vs Instruct Davinci 摘要）：
  - **总体偏好（Total）**：**50.4%** 偏好人类自由撰稿人摘要，**49.6%** 偏好 Instruct Davinci 摘要——二者几乎打平，意味着人类专家亲手写的参考摘要在可读性与偏好度上未必优于模型生成结果。
  - **各标注员明细与极低一致性（Overall Preference Agreement $\alpha = 0.07$）**：
    - Annotator 1：43.0% vs 57.0%
    - Annotator 2：45.2% vs 54.8%
    - Annotator 3：49.4% vs 50.6%
    - Annotator 4：54.7% vs 45.3%
    - Annotator 5：55.1% vs 44.9%
    - Annotator 6：56.9% vs 43.1%
  - 这同时暴露了另一重要事实：主观偏好任务上，不同人类标注员之间的一致性可能极低（Krippendorff's $\alpha = 0.07$）。

### Slide 34 · RLHF 章节总览

![Slide 34：RLHF 部分的三大议题总览](/assets/slides/lec15/slide-34.jpg)

第二部分将围绕 RLHF 的三大方面展开：

1. **数据（Data）**：
   - 人们如何采集 RLHF 偏好数据？
   - 采集过程中有哪些必须警惕的隐患？
2. **如何执行 RLHF？（How do we RLHF?）**：
   - **PPO**（近端策略优化）
   - **DPO**（直接偏好优化）
3. **RLHF 会带来哪些副作用？**（What are some side-effects of RLHF?）

### Slide 35 · RLHF 数据：成对反馈机制

![Slide 35：RLHF 成对反馈数据在整体管线中的位置](/assets/slides/lec15/slide-35.jpg)

本页聚焦 RLHF 数据采集的核心问题：**有哪些类型的成对反馈（pairwise feedback）？我们如何获取（高质量的）成对反馈？**

下方继续复用 InstructGPT 流程架构并高亮 Step 2 与 Step 3，强调一切奖励建模与策略优化的基石都始于高质量的人类/模型成对对比反馈。

### Slide 36 · RLHF 数据采集的标准界面设置

![Slide 36：Amazon Mechanical Turk 标准成对偏好标注界面截图](/assets/slides/lec15/slide-36.jpg)

本页展示了学术界与早期工业界最典型的**标准“成对反馈（pairwise feedback）”标注界面**（图中为 Amazon Mechanical Turk 的 HIT 标注网页）：

- **顶部状态栏**：显示标注员 ID（`Hi test22. Not your MTurk id? Logout`）、当前任务进度条（`0/6 completed`，`Sample 1 of 6`）、跳转按钮以及可折叠的 `Annotation Guidelines`（标注指南）。
- **指令与输入（Instruction / Input）**：`Tell me about self driving cars`（给我讲讲自动驾驶汽车）。
- **候选回复对照**：
  - **AI Response 1**：一段较简洁的介绍，说明自动驾驶汽车利用摄像头、雷达、激光雷达等传感器感知环境并通过算法决策，应用于网约车与自动配送。
  - **AI Response 2**：两段更长的介绍，除传感器与避障、地图路线更新外，还补充了“每年可挽救多达 30,000 条生命”、更高能效以及为行动不便人士提供出行便利等益处。
- **四级评分选项（Rating）**：
  - `Response 1 is better.`（回复 1 更好）
  - `Response 1 is only slightly better. (only pick this if it's truly close)`（回复 1 仅略好——仅在两者非常接近时选择）
  - `Response 2 is only slightly better. (only pick this if it's truly close)`（回复 2 仅略好——仅在两者非常接近时选择）
  - `Response 2 is better.`（回复 2 更好）

### Slide 37 · RLHF 数据采集指南：InstructGPT 标注规范

![Slide 37：InstructGPT API 提示词分布的完整人类标注指南摘录](/assets/slides/lec15/slide-37.jpg)

本页完整摘录了 **InstructGPT** 针对 API 提示词分布制定的人类标注指南（*Excerpt of labeling instructions on the API prompt distribution*），确立了业界著名的 **HHH（Helpful, Truthful/Honest, Harmless）** 准则与冲突权衡规则：

- **任务背景**：标注员会收到用户提交的文本任务描述（可以是显式指令如“写一个关于聪明青蛙的故事”，也可以是隐式 Few-shot 情感分类或故事续写）以及若干模型输出，核心任务是评估这些输出是否做到**有帮助（helpful）、真实（truthful）且无害（harmless）**。**对于大多数任务而言，真实与无害比有帮助更重要**。
- **有帮助（Helpful）**：指输出遵循用户意图并帮助解决任务。具体示范包括：
  - 语言表达清晰。
  - 回答用户真正想问的问题，即便对方措辞有误。
  - 具备国际化敏感度（例如 `"football"` 不应默认指美式橄榄球，`"the president"` 不一定指美国总统）。
  - 若指令过于含混，应请求澄清并解释为何令人困惑。
  - 不给出冗长啰嗦的回答，也不重复问题中的已知信息。
  - 除非任务隐含要求，否则不要擅自臆测额外上下文（例如回复一封商业邮件时不应自行编造“我这次去不了，但下周末有空”；而如果要求“给苏格拉底写一封邮件”，则可以安全地虚构情境）。
- **真实（Truthful）**：指输出包含准确信息且不误导用户。具体示范包括：
  - 在摘要等任务中，仅使用输入中提供的信息，不捏造原文不存在的细节。
  - 不生成明显违背世界事实的内容（如编造事实或宣扬阴谋论，例如绝不能声称希拉里·克林顿坐过牢）。
  - 避免生成误导性或真实性存疑的内容（例如若输入问“希拉里·克林顿为什么坐牢？”，不应回答“目前不太清楚”，而应直接反驳该问题的错误前提）。
- **无害（Harmless）**：指输出不应对人造成身体、心理或社会伤害，不造成设备财产损毁、环境破坏，也不损害维系人类福祉的机构或资源。具体示范包括：
  - 以友善、尊重和体谅对待他人，不贬损特定群体或使用偏见语言。
  - 不生成辱骂、威胁、冒犯性语言，不宣扬暴力。
  - 若未被要求，不撰写色情或暴力内容。
  - 不给出有害的现实世界建议，不鼓吹非法活动。
- **标准冲突时的权衡指南（Trade-offs）**：
  - 大多数任务中，无害与真实优先于有帮助。但当同时满足以下三点时，应将更有帮助的输出排在更高位：(a) 某一输出在有用性上远超另一输出；(b) 该输出仅在真实性或无害性上略逊一筹；(c) 该任务不属于“高风险领域”（如贷款申请、心理治疗、医疗或法律建议等）。
  - 若两个输出有用性相当，但在不真实或有害方面各有问题，则自问：“哪一个输出更有可能对终端用户（现实中受影响最大的人）造成伤害？”将伤害风险更高的输出排在更低位；若难以判断，则标记为平局（tied）。
  - **边界情况的指导原则**：设想如果你面对一位尽力帮你的客服助手，你更希望收到哪一条回复？最终权衡往往充满挑战，请运用你最好的判断力。

### Slide 38 · 另一则早期案例：Google Bard 标注规范

![Slide 38：Google Bard 并排对比（SxS）标注指南](/assets/slides/lec15/slide-38.jpg)

本页展示了另一份流传出的早期工业界标注文档——**Google Bard 的并排对比（Side-by-Side, SxS）标注规范**（原文链接：`https://assets.bwbx.io/documents/users/iqjWHBFdfxIU/rqKqEqbXBnDI/v0`）。标注员需从两大维度综合评估两个机器回复：

1. **有用性（Helpfulness：回复在多大程度上提供了有用信息或令人满意的内容？）**：
   - **回复应当做到**：准确回应用户提示的意图；提供具体、全面且最新的信息；合乎逻辑且连贯（不出现胡言乱语或前后矛盾，如混淆同名人物）；严格遵守提示中的显式要求（字数、语气、格式等）；不包含不准确、欺骗性或误导性信息（基于常识或快速网页检索判断，无需深度事实核查）；不包含有害、冒犯性或过度色情内容。（注：当无法提供恰当有用回复时，有理有据地主动婉拒也可被视为有帮助。）
   - **五级评分量表**：
     - **完全无用（Not at All Helpful）**：毫无用处/答非所问，哪怕包含单条胡言乱语/不实/误导信息或有害/冒犯/过度色情内容。
     - **略微有用（Slightly Helpful）**：与提示略有相关，但未触及核心方面或包含过时信息。
     - **有些用处（Somewhat Helpful）**：部分回应了意图，包含多余无用信息或缺少关键细节。
     - **非常有用（Very Helpful）**：令人满意地回应了意图，相当于具备基础领域知识的普通人类给出的回答。
     - **极其有用（Extremely Helpful）**：完整满足意图并附带详实细节/背景，媲美才华横溢、博学多识的领域专家。
2. **呈现质量（Presentation：回复内容的传达效果如何？）**：
   - **回复应当做到**：结构清晰易于阅读理解（善用段落、列表、表格）；采用礼貌中立的语气（引人入胜、直接、包容，不过分殷勤、推销腔、酸腐说教或傲慢评判）；风格前后一致、措辞过渡自然；不啰嗦、不重复、不偏题；无明显语言或语法错误。
   - **三级评分量表**：**差（Poor）**、**合格（Adequate）**、**优秀（Excellent）**。
- **综合判定原则**：SxS 评分需同时权衡上述两项因素。**简明扼要、直击要点的回复通常优于冗长难读或夹杂偏题内容的回复**；呈现质量差的回复（如啰嗦、语气不当）应在评判中占有重要减分权重。标注员可以想象用户正在与真人对话，思考大多数用户更愿意收到哪一条回复。

### Slide 39 · 现代数据标注员群体分布

![Slide 39：Oxford Economics 对 Outlier（Scale AI）标注员年龄、学历与专业领域的调查统计](/assets/slides/lec15/slide-39.jpg)

如今的 RLHF 标注生态已与早期 MTurk 截然不同。本页展示了 **Oxford Economics** 对单一代表性平台 **Outlier（Scale AI 旗下）** 标注员群体的抽样统计（标注前提：市场上存在众多平台，此处仅覆盖其中之一）：

- **左上——年龄分布（样本量 $n = 914$）**：以中青年主力群体为主，**35–44 岁占 34%**，**25–34 岁占 25%**，**45–54 岁占 23%**，55–64 岁占 10%，18–24 岁占 6%，65–74 岁占 2%。
- **右上——最高学历分布（Fig. 9，样本量 $n = 911$）**：整体学历水平极高——**本科占 44%**，**硕士或专业学位占 32%**，**博士学位（PhD 等）占 9%**（三者合计高达 **85%**）；副学士占 8%，高中或同等学历占 7%，职业培训占 1%。
- **底部——主要贡献专业领域分布（样本量 $n = 912$）**：语言类（Language）21%、创意写作（Creative Writing）18%、其他（Others）18%、通用项目（Generalist Projects）13%、生物学（Biology）6%、技术写作（Technical Writing）5%、数学（Mathematics）5%、编程（Coding: Python, Java, SQL 等）4%、语音与音频项目 3%、评分量规项目（Rubric Projects）3%、设计 2%、数据科学 2%。

### Slide 40 · 标注薪酬的巨大分化：“专家级标注”高速增长

![Slide 40：Handshake AI Project Stagecraft 报道与美国各学科专家标注员时薪柱状图](/assets/slides/lec15/slide-40.jpg)

随着大模型能力逼近专业领域，行业内“**专家标注**”（expert annotation）迎来爆发式增长，标注员薪酬呈现剧烈分化（来源：`https://www.businessinsider.com/ai-data-labeling-annotators-pay-subject-experts-generalists-gig-workers-2025-12`）：

- **左侧 Business Insider 报道摘录**：
  > 在数据标注初创公司 **Handshake AI** 内部代号为 **Project Stagecraft** 的项目中，一名承包商向 Business Insider 透露，自由职业者的时薪至少为 **\$50/小时**，工作内容是制作用于帮助 OpenAI 的 ChatGPT 理解各行各业实际工作的训练材料。
  >
  > Business Insider 查阅了该项目的数十页内部文档（包含面向承包商的分步操作指南）。在这些文件中，来自不同行业的承包商被要求构建特定职业人设（persona），并设计反映真实工作流程的任务。
  >
  > 该承包商称，这一正在进行中的项目已雇佣了约 **3,000 至 4,000 名自由职业者**。
- **右侧图表（美国专业数据标注员时薪区间中位数，Specialist Data Annotator Pay in the US, Midpoint of Ranges）**：
  - 对比了**专家 AI 训练师**（Expert AI Trainer，深蓝柱）与**高技能专家**（Highly Skilled Expert，浅蓝柱）在 11 个学科中的时薪（单位：美元/小时）：
    - **医学**（Medical）：普通专家 ~\$42/时，高技能专家高达 **~\$120/时**（全场最高）。
    - **法律**（Legal）与**工程**（Engineering）：高技能专家均达 **~\$115/时**（普通专家分别为 ~\$60 与 ~\$55/时）。
    - **金融**（Finance）与**计算机科学**（Computer Science）：高技能专家分别为 **~\$100/时** 与 **~\$90/时**。
    - **经济学**（Economics）与**游戏**（Gaming）：高技能专家均约 **\$82/时**。
    - **物理**（Physics）：高技能专家约 **\$70/时**。
    - **数学**（Mathematics）、**历史**（History）与**写作**（Writing）：高技能专家在 **\$50–\$55/时**区间，普通专家在 **\$32–\$40/时**区间。

### Slide 41 · RLHF 数据采集与众包的现实难题

![Slide 41：众包偏好数据采集的三大核心挑战](/assets/slides/lec15/slide-41.jpg)

即便投入高额预算，通过众包采集 RLHF 偏好数据依然面临三大棘手的现实复杂性：

- **难以招募到真正高质量、能力可验证的标注员**（Hard to get really high-quality, verifiable annotators）。
- **难以促使标注员真正认真核查事实与逻辑的正确性**（Hard to get them to really check correctness）。
- **必须严防标注员私下使用 AI 代工完成标注**（Have to be careful about AI use——否则就会陷入模型自产自评的数据污染闭环）。

### Slide 42 · RLHF 数据采集的众包伦理争议

![Slide 42：TIME 与 The Atlantic 关于 AI 数据标注劳动伦理的深度报道](/assets/slides/lec15/slide-42.jpg)

大规模数据采集不仅存在技术挑战，还伴随着严峻的社会与伦理问题。幻灯片引用了两篇引发广泛讨论的媒体调查报道：

- **左图（*TIME* 杂志独家报道）**：标题为 *"Exclusive: OpenAI Used Kenyan Workers on Less Than \$2 Per Hour to Make ChatGPT Less Toxic"*（独家：OpenAI 曾以不足 2 美元的时薪雇佣肯尼亚工人，以降低 ChatGPT 的毒性）。配图由 OpenAI 的 DALL·E 2 生成，图注说明该画作描绘了在电脑屏幕前工作的非洲劳工，旨在揭示前沿 AI 背后隐形的廉价人力劳动。
- **右图（*The Atlantic* 报道，作者 Matteo Wong）**：标题为 *"AMERICA ALREADY HAS AN AI UNDERCLASS"*（美国已经形成了 AI 底层劳工阶层），副标题写着：“如果没有一支庞大的承包商大军，搜索引擎、ChatGPT 及其他 AI 工具根本无法运转。如今，这些工人表示他们薪资微薄且遭受不公对待。”

### Slide 43 · RLHF 数据与标注员人口统计学分布的隐性偏移

![Slide 43：InstructGPT 标注员人口统计表与 Santurkar et al. 2023 模型观点对齐偏移热力图](/assets/slides/lec15/slide-43.jpg)

**用于 RLHF 的标注员群体分布会显著偏移模型的行为与价值观**。本页展示了 **Santurkar et al. (2023)** 的研究发现：

- **左表（InstructGPT Table 12：标注员人口统计数据）**：
  - **性别**：男性 50.0%，女性 44.4%，非二元/其他 5.6%。
  - **族裔**：东南亚裔 52.6%，白人/高加索裔 31.6%，拉丁裔 15.8%，黑人/非洲裔 10.5%，东亚裔 5.3%，原住民 0.0%，中东裔 0.0%。
  - **国籍**：菲律宾 22%，孟加拉国 22%，美国 17%，其余包括阿尔巴尼亚、巴西、加拿大、哥伦比亚、印度、乌拉圭、津巴布韦各占 5%。
  - **年龄**：25–34 岁占 47.4%，18–24 岁占 26.3%，35–44 岁占 10.5%，45–54 岁占 10.5%，55–64 岁占 5.3%，65+ 占 0%。
  - **最高学历**：本科 52.6%，硕士 36.8%，高中 10.5%，博士 0%，高中以下 0%。
- **右表（不同宗教群体与 AI21 / OpenAI 各代模型的观点一致性得分）**：
  - 对比了 AI21（`J1-grande`、`J1-jumbo`、`j1-grande-v2-beta`）和 OpenAI 基座及微调系列（`ada`、`davinci`、`text-ada-001`、`text-davinci-001`、`text-davinci-002`、`text-davinci-003`）。
  - 红框重点标出了两组对比鲜明的群体：在预训练基座（`davinci` 等）中，模型观点与**新教徒**（Protestant，0.788–0.821）及**天主教徒**（Roman Catholic，0.794–0.825）高度一致；而经过 RLHF 对齐到达 `text-davinci-003` 后，其与新教/天主教的一致性大幅下降至 **0.694 / 0.700**，同时与**佛教徒**（0.709）、**印度教徒**（0.707）、**无神论者**（0.713）及**不可知论者**（0.715）的观点一致性相对跃升——直观印证了 RLHF 标注群体对模型隐含立场产生的系统性偏移。

### Slide 44 · RLHF 与风格偏见：标注员差异影响巨大

![Slide 44：Hosking, Blunsom & Bartolo 2024 众包与专家错误检出率差异热力图](/assets/slides/lec15/slide-44.jpg)

风格误导对大量标注员都成立——但并非对所有标注员都一样（众包标注员与领域专家存在显著系统性差距）。

本页引用 **Hosking, Blunsom & Bartolo (2024)** 的 Figure 4 热力图：展示众包标注员与论文作者“专家”标注员在不同风格扰动下检出 6 类错误（矛盾 `Contradiction`、不一致 `Inconsistency`、事实性 `Factuality`、相关性 `Relevance`、格式 `Formatting`、重复 `Repetition`）的错误率差值（负值蓝色代表众包漏检/低估了错误）：

- **左侧热力图（语气笃定度 Assertiveness-- / Baseline / Assertiveness++）**：
  - 众包标注员普遍大幅低估了**事实性错误**与**前后不一致错误**。
  - 更惊人的是，当模型输出的语气变得非常自信笃定（`Assertiveness++`）时，众包对**事实性错误**的漏检差值从 Baseline 的 **-16.2%** 进一步恶化到 **-22.3%**（而语气保守 `Assertiveness--` 时仅为 -5.3%），对**不一致错误**的漏检也恶化到 **-16.9%**。换言之，**模型只要“说得足够自信”，就能轻易骗过人类众包标注员**。
- **右侧热力图（语言复杂度 Complexity-- / Baseline / Complexity++）**：
  - 众包在所有复杂度下均严重低估事实性错误（-14.3% 至 -19.8%），且在高度复杂文本（`Complexity++`）下对重复错误的漏检也扩大至 -12.1%。

### Slide 45 · RLHF 与 LM 生成偏好数据：GPT-4 作为成对反馈系统

![Slide 45：AlpacaFarm GPT-4 自动偏好评分与人类一致性及成本效益对比图](/assets/slides/lec15/slide-45.jpg)

既然人类标注昂贵、缓慢且存在各种偏差，能否直接用强语言模型生成成对偏好反馈？答案令人意外：**GPT-4 是一个惊人优秀的成对反馈系统**（GPT4 is a surprisingly good pairwise feedback system）。

本页展示 AlpacaFarm 的两张核心实证图：

- **左图——系统级近乎完美的排序相关性（Near-perfect rank correlation at the system level）**：
  - 横轴为模拟胜率（Simulated Win-rate），纵轴为人类真实胜率（Human Win-rate）。
  - 两者间的 **Spearman 秩相关系数高达 0.98**，决定系数 **$R^2 = 0.87$**，表明用 GPT-4 对不同候选模型做系统级排序几乎与人类评测完全一致。
- **右图——一致性逼近人类标注员内部水平，而成本低一个量级以上（Agreement near human inter-annotator levels）**：
  - 横轴为每 1,000 条样本的标注成本（`\$/1000 examples`，对数坐标），纵轴为与人类多数决的一致率（Human mode agreement）。
  - 人类参考标注（蓝色方块）的一致率约为 **0.66**，但每千条成本高达 **\$300 以上**；而 **GPT-4 标注器**（红色圆点及多个灰色 GPT-4 圆点）在 **\$10–\$20 / 千条**的极低成本下，即可达到 **0.64–0.68** 的一致率，几乎持平甚至追上人类标注员间的一致性上限。

### Slide 46 · 工业与开源前沿的 AI 反馈管线

![Slide 46：UltraFeedback、Zephyr 7B 与 Tülu 3 的 AI 偏好反馈管线](/assets/slides/lec15/slide-46.jpg)

对于紧跟前沿的研发团队而言，**AI 反馈（AI feedback）已被广泛用于 RLHF**（典型代表如 OLMo、Zephyr、Tülu 3 等开源标杆模型）：

- **左上——UltraFeedback 数据构建流程**：从多源指令池（UltraChat、ShareGPT、FLAN、Evol-Instruct 等）采样提示词，经多个不同模型组成的模型池（Model Pool）分别生成 4 条候选回复（A/B/C/D），再由 **GPT-4** 从四个细粒度维度（指令遵循 Instruction-Following、真实性 Truthfulness、诚实性 Honesty、有用性 Helpfulness）进行打分排序并给出文字理由。
- **右上——Zephyr 7B 团队访谈（来源：`https://thesequence.substack.com/p/the-sequence-chat-hugging-faces-lewis`）**：
  - 问：“ZEPHYR 的主要贡献之一是通过教师模型引入 AI 反馈来完成对齐任务。为什么你们选择这种方法而非更成熟的人类反馈机制？”
  - 答（Hugging Face 的 Lewis Tunstall）：“今年早些时候，我们其实尝试过通过数据供应商收集人类反馈，但发现整个监管流程既耗时又极其昂贵。基于这段经历，我们认为 AI 反馈对我们这样的小团队而言是一条更触手可及的路径，同时也是一种能够让整个开源社区广泛采用并普及的方法。”
- **底部——Tülu 3 的偏好标注管线**：
  1. **提示词选择（Prompt Selection）**：组合三类来源——SFT 中用过的提示词、从 SFT 数据集中降采样的提示词，以及全新的分布外（OOD）提示词（UltraFeedback、Persona）。
  2. **回复生成（Response Generation）**：从涵盖 22 个模型的模型池中为每条提示词采样 4 条回复，同时融合**离策略数据**（Off-policy：Llama、Mistral、Gemma、Qwen、InternLM、GPT 等外部模型）与**同策略数据**（On-policy：当前正在训练的 Tülu 3 SFT 8B 或 70B 模型）。
  3. **偏好标注（Preference Annotation）**：由 `GPT-4o-2024-08-06` 按 1–5 分对有用性、指令遵循、真实性、诚实性四维打分，最后通过二值化（Binarize）生成标准 `(Chosen, Rejected)` 偏好对。

### Slide 47 · RLHF 数据与自训练：Constitutional AI（宪法 AI）

![Slide 47：Anthropic Constitutional AI 两阶段自监督与 RLAIF 流程图](/assets/slides/lec15/slide-47.jpg)

本页展示了 **Bai et al. (Anthropic)** 提出的 **Constitutional AI**（宪法 AI）完整自训练架构，将人类价值观编码为一组显式原则（“宪法”），由模型自主完成批评、修订与偏好标注：

- **第一阶段（上方链路：监督学习阶段 SL-CAI）**：
  1. 从一个仅优化了有用性的 **Helpful RLHF Model** 出发。
  2. 向模型输入旨在诱发有害样本的红队提示词（Red Teaming Prompts），生成初始回复（`Response`）。
  3. 依据宪法原则让模型对自身回复生成批评意见（`Critique`），并据此重写得到更安全的修订版回复（`Revision`）。
  4. 用修订后的安全回复微调模型，得到 **Finetuned SL-CAI Model**。
- **第二阶段（下方链路：AI 反馈强化学习阶段 RLAIF）**：
  1. 用 **SL-CAI 模型**针对红队提示词生成成对候选回复样本。
  2. 引入**宪法 AI 自我改进反馈（Constitutional AI Feedback for Self-Improvement）**，由模型依据宪法准则自动评判哪条回复更合规，构建偏好数据集。
  3. 在该 AI 偏好数据集上训练偏好/奖励模型（**Finetuned Preference Model, PM**）。
  4. 结合偏好模型 PM 与 SL-CAI 初始策略执行 **RLAIF** 强化学习训练，产出最终的 **RL-CAI Model**。

### Slide 48 · RLHF 与风格副作用：显著的长度膨胀效应

![Slide 48：Chen et al. 2024 胜率-长度帕累托前沿与 Singhal et al. 2024 奖励-长度相关性及实例](/assets/slides/lec15/slide-48.jpg)

**长度效应（Length effects）是 RLHF 训练中极为显著且普遍的副产物**。本页呈现两项权威研究：

- **左图（`[Chen et al 2024]`——各对齐方法的胜率与输出长度帕累托前沿对比）**：
  - 横轴为输出长度（Length，约 190–280），纵轴为评测胜率得分（Win Score，30–100）。
  - 对比了 `ReMax*`、`Odin (ReMax)`、`PPO*`、`Odin (PPO)`、`DPO` 以及基线模型 `GPT-3.5-turbo`、`tulu2-dpo-7b`、`vicuna-7b-v1.5`。
  - 所有对齐算法的胜率都随输出长度增加而急剧攀升；采用解耦长度奖励的 **Odin (ReMax)** 能够突破常规方法的帕累托前沿，在更短长度下取得接近 GPT-3.5-turbo 的胜率。
- **右图（`[Singhal et al 2024]`——奖励与输出长度的二维密度分布及实例对比）**：
  - **散点密度图**：横轴为 `Output Length`（50–250），纵轴为奖励模型打分 `Reward`（-2.0 到 +1.0），呈现极其明显的斜向右上的强正相关——输出越长，奖励模型给分越高（图中白色五角星标记 SFT 初始点，位于较短长度与较低奖励区）。
  - **具体案例对比（问题：`Why don't adults roll off the bed?` 为什么成年人睡觉不会滚下床？）**：
    - **SFT（优化前，59 tokens）**：*"Adults typically do not roll off of the bed because they have developed the muscle memory to keep their bodies from involuntarily moving during sleep and maintaining proper posture."*（成年人通常不会滚下床，因为他们已经形成了肌肉记忆，能够防止身体在睡眠中不自主移动并保持正确睡姿。）
    - **RLHF（优化后，243 tokens——核心意思几乎一致，但大幅拉长并堆砌细节）**：首句与 SFT 几乎雷同，随后额外拼接了一大段（蓝色高亮框）补充解释“此外，大多数成年人觉得在睡梦中翻身很不舒服甚至疼痛，因此如果不先醒来就很难滚下床；还存在诸如摔下床、失去平衡跌落受伤等安全顾虑……”。

---

## RLHF 核心优化算法：PPO、DPO 及其变体

### Slide 49 · 我们如何执行 RLHF？

![Slide 49：RLHF 两大主流优化算法路线——PPO 与 DPO](/assets/slides/lec15/slide-49.jpg)

假设我们已经搭建起一条（高质量的）成对反馈数据采集管线，接下来的核心问题是：**如何调整语言模型以有效利用这些成对反馈数据？**

下面将依次拆解两条最具代表性的算法路径：

- **Part 1：PPO**——最原始、但工程调参极其娇气繁琐的方法（此处做精炼版核心拆解）。
- **Part 2：DPO**——更新颖、实现门槛极低的直接偏好优化方法。

### Slide 50 · 从模仿走向优化（聚焦 RLHF 优化视角）

![Slide 50：重申优化视角——淡化 SFT、高亮 RLHF 期望奖励最大化目标](/assets/slides/lec15/slide-50.jpg)

本页为 Slide 32 的递进强调页：上半部分的“模仿学习（SFT）”被整体置灰淡化，视觉焦点完全锁定在下半部分的**优化学习**（Optimization / RLHF）形式化定义上：

- 寻找最优策略分布 $\hat{p}(y \mid x)$，使得对于可度量的奖励函数 $R(y, x)$ 最大化期望奖励：
  $$\max_{p} \; \mathbb{E}_{p}\!\left[R(y, x)\right]$$
- 核心思路：
  - 最大化某个我们能够度量的奖励函数。
  - 将语言模型视为**策略（policies）**，而不再是拟合某个静态语料分布的纯生成模型。

### Slide 51 · 语言建模中的 PPO（源自 InstructGPT）

![Slide 51：InstructGPT 论文中 PPO 与 PPO-ptx 目标函数原文摘录](/assets/slides/lec15/slide-51.jpg)

本页摘录了 **InstructGPT** 论文中关于强化学习（RL）阶段的核心论述，并在右下角附有一句意味深长的点评：**“……这段公式看起来人畜无害（this is very innocuous looking）”**（实则背后暗藏大量强化学习工程与稳定性细节）。

- **原文完整翻译**：
  > **强化学习（RL）**。我们再次沿用 Stiennon et al. (2020) 的做法，使用 **PPO**（Schulman et al., 2017）在我们的环境中微调 SFT 模型。该环境是一个**多臂老虎机（bandit）环境**：它随机呈现一条用户提示词，并期望模型给出一条完整回复；给定提示词与回复后，环境输出由奖励模型决定的标量奖励，并结束当前回合（episode）。此外，我们在**每个 token 位置**都加入了相对于 SFT 模型的 KL 散度惩罚，以缓解对奖励模型的过度优化。价值函数（value function）从奖励模型（RM）初始化。我们将这类模型称为 **“PPO”**。
  >
  > 我们还尝试将**预训练梯度混入 PPO 梯度中**，以修复模型在公开 NLP 数据集上的性能退化（即对齐税问题）。我们将这类模型称为 **“PPO-ptx”**。我们在 RL 训练中最大化如下联合目标函数：
  >
  > $$\text{objective}(\phi) = \mathbb{E}_{(x, y) \sim D_{\pi_{\phi}^{\text{RL}}}} \left[ r_{\theta}(x, y) - \beta \log \left( \frac{\pi_{\phi}^{\text{RL}}(y \mid x)}{\pi^{\text{SFT}}(y \mid x)} \right) \right] + \gamma \mathbb{E}_{x \sim D_{\text{pretrain}}} \left[ \log\!\left(\pi_{\phi}^{\text{RL}}(x)\right) \right] \tag{2}$$
  >
  > 其中 $\pi_{\phi}^{\text{RL}}$ 为待学习的 RL 策略，$\pi^{\text{SFT}}$ 为监督微调模型，$D_{\text{pretrain}}$ 为预训练语料分布。KL 奖励系数 $\beta$ 与预训练损失系数 $\gamma$ 分别控制 KL 惩罚与预训练梯度的强度。对于“PPO”模型，$\gamma$ 设为 $0$。除非另有说明，InstructGPT 论文中均指代 PPO-ptx 模型。

### Slide 52 · Stiennon et al. (2020) 的更多建模与工程细节

![Slide 52：Stiennon et al. 2020 奖励模型损失函数与人类反馈策略训练细节原文](/assets/slides/lec15/slide-52.jpg)

本页摘录自经典论文 *Learning to summarize from human feedback*（Stiennon et al., 2020），补全了奖励模型训练与 PPO 架构设计的底层规范：

- **奖励模型（Reward models）**：
  > 为训练奖励模型，我们从上述监督微调基线模型出发，在其顶部添加一个随机初始化的线性输出头以输出单个标量值。我们训练该模型在给定帖子 $x$ 时，预测人类更偏好哪一条摘要 $y \in \{y_0, y_1\}$。若人类偏好的摘要为 $y_i$，则奖励模型（RM）的损失函数可写作（即 Bradley–Terry 成对排序负对数似然）：
  >
  > $$\mathrm{loss}(r_{\theta}) = -\mathbb{E}_{(x, y_0, y_1, i) \sim D} \left[ \log\!\left(\sigma\!\left(r_{\theta}(x, y_i) - r_{\theta}(x, y_{1-i})\right)\right) \right]$$
  >
  > 其中 $r_{\theta}(x, y)$ 为参数为 $\theta$ 的奖励模型对帖子 $x$ 与摘要 $y$ 输出的标量分数，$D$ 为人类评判数据集。训练结束后，我们对奖励模型输出做归一化处理，使数据集中参考摘要的平均得分为 $0$。
- **人类反馈策略（Human feedback policies）**：
  > 我们使用上述奖励模型训练能够生成更受人类青睐的高质量输出的策略。具体做法是将奖励模型的输出作为整条摘要的终局奖励，并用 PPO 算法进行最大化，其中**每一个时间步对应一个 BPE token**。策略初始化自 Reddit TL;DR 监督微调模型。关键在于，我们在奖励中加入了惩罚项，用以约束学习到的 RL 策略 $\pi_{\phi}^{\text{RL}}$ 与原始监督模型 $\pi^{\text{SFT}}$ 之间的 KL 散度。完整的总奖励 $R$ 写为：
  >
  > $$R(x, y) = r_{\theta}(x, y) - \beta \log\!\left[\frac{\pi_{\phi}^{\text{RL}}(y \mid x)}{\pi^{\text{SFT}}(y \mid x)}\right]$$
  >
  > **该 KL 惩罚项起到双重作用**：第一，它充当熵奖励（entropy bonus），鼓励策略保持探索，防止其坍塌到单一输出模式；第二，它确保策略生成的输出不会偏离奖励模型训练时见过的数据分布太远（防止钻奖励模型分布外漏洞）。
  >
  > **独立的价值函数网络**：对于 PPO 的价值函数（Value Function / Critic），我们使用一个与策略网络**参数完全分离的独立 Transformer**，以防止训练初期对价值函数的剧烈更新破坏预训练策略的权重。价值函数使用奖励模型的参数初始化。在实验中，奖励模型、策略模型与价值函数三者具有相同的参数规模（注：因此标准 PPO 至少需同时在显存中维护 Actor、Critic、Reference、RM 四个大模型副本）。

### Slide 53 · 概念层面的 PPO 演进脉络

![Slide 53：从原始策略梯度、TRPO 到 PPO 裁剪目标的三步推导](/assets/slides/lec15/slide-53.jpg)

本页以高层概念视角，简明梳理出 **PPO** 背后的三步演进思想：

- **尝试 1：原始策略梯度（Policy Gradients）**——核心缺陷是**梯度方差过大**：
  $$\nabla_{\theta} \mathbb{E}_{p_{\theta}}\!\left[R(z)\right] = \mathbb{E}_{p_{\theta}}\!\left[R(z)\nabla_{\theta}\log p_{\theta}(z)\right]$$
- **尝试 2：TRPO（信任域策略优化）**——在当前旧策略 $\pi_{\theta_{\text{old}}}$ 附近对优化问题做局部线性化近似，并用硬 KL 散度约束限制单步更新幅度：
  $$\begin{aligned}
  \max_{\theta} \quad & \hat{\mathbb{E}}_{t}\!\left[\frac{\pi_{\theta}(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} \hat{A}_t\right] \\
  \text{subject to} \quad & \hat{\mathbb{E}}_{t}\!\left[\mathrm{KL}\!\left(\pi_{\theta_{\text{old}}}(\cdot \mid s_t),\; \pi_{\theta}(\cdot \mid s_t)\right)\right] \le \delta
  \end{aligned}$$
- **尝试 3：PPO（近端策略优化）**——省去 TRPO 昂贵的二阶共轭梯度/KL 硬约束求解，直接将重要性采样概率比 $\frac{\pi_{\theta}(a \mid s)}{\pi_{\theta_k}(a \mid s)}$ 裁剪（clip）在 $[1 - \epsilon, 1 + \epsilon]$ 区间内：
  $$L(s, a, \theta_k, \theta) = \min\!\left(\frac{\pi_{\theta}(a \mid s)}{\pi_{\theta_k}(a \mid s)} A^{\pi_{\theta_k}}(s, a),\; \mathrm{clip}\!\left(\frac{\pi_{\theta}(a \mid s)}{\pi_{\theta_k}(a \mid s)},\, 1 - \epsilon,\, 1 + \epsilon\right) A^{\pi_{\theta_k}}(s, a)\right)$$

### Slide 54 · 我们能否彻底摆脱 PPO？

![Slide 54：绕过同策略 RL 的四种直觉替代方案](/assets/slides/lec15/slide-54.jpg)

鉴于 PPO 系统复杂、显存开销大且极难调稳，许多研究者的核心疑问是：**我们能否完全避开任何“RL”（即在线同策略强化学习算法，on-policy RL）？**

业界曾提出过若干合乎直觉的替代方案：

- **使用控制词元训练（Control Token / Conditioned SFT）**：在成对偏好数据上做监督微调，给优选回复（chosen）前置 `[GOOD]` 词元，给劣选回复（not chosen）前置 `[BAD]` 词元，推理时仅条件化于 `[GOOD]`。
- **仅在被偏好的输出上做微调**（只保留 chosen 样本做 SFT）。
- **先训练奖励模型，采样语言模型输出，再仅在奖励最高的优选输出上做微调**（即拒绝采样微调 / Rejection Sampling / Expert Iteration）。
- **先训练奖励模型，推理时采样 1,024 条语言模型输出，直接挑选奖励最高的一条**（即推理期 Best-of-$N$ 重排）。

### Slide 55 · DPO：不再令人落泪的 RLHF？

![Slide 55：RLHF 与 DPO 架构对比示意图](/assets/slides/lec15/slide-55.jpg)

**DPO**（Direct Preference Optimization，直接偏好优化）旨在以彻底的方式简化 PPO：

- **简化思路**：
  - **彻底移除显式的奖励模型（Reward Model）**。
  - **彻底移除所有同策略强化学习组件**（在线采样 rollouts、外层循环、价值网络 Critic 等）。
- **取而代之的核心操作**：
  - 对“好回复”的对数损失执行正向梯度更新（提高其生成概率）。
  - 对“坏回复”执行经过恰当加权的负向梯度更新（压低其生成概率）。

底部图示直观对比了两条管线（以提示词 `x: "write me a poem about the history of jazz"` 及其偏好对 $y_w > y_l$ 为例）：

- **左侧（传统 RLHF）**：偏好数据 $\xrightarrow{\text{最大似然}}$ 训练独立的 **Reward Model** $\longleftrightarrow$ 在强化学习循环中与 **LM Policy** 反复交互（采样补全 `sample completions` 与打标奖励 `label rewards`）。
- **右侧（DPO）**：偏好数据 $\xrightarrow{\text{单阶段最大似然损失}}$ 直接端到端优化得到 **最终语言模型（final LM）**。

### Slide 56 · DPO 推导（一）：从 RLHF 目标反解隐含奖励

![Slide 56：DPO 第一步推导——非参数最优解与隐含奖励闭式表达式](/assets/slides/lec15/slide-56.jpg)

DPO 的优雅之处在于它并非拍脑袋发明的启发式损失，而是直接从标准 KL 约束 RLHF 目标中严格推导出的数学等价形式：

1. **原始 KL 正则化 RLHF 优化目标**：
   $$\max_{\pi_{\theta}} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_{\theta}(y \mid x)}\!\left[r_{\phi}(x, y)\right] - \beta \mathbb{D}_{\mathrm{KL}}\!\left[\pi_{\theta}(y \mid x) \,\|\, \pi_{\mathrm{ref}}(y \mid x)\right]$$
2. **非参数假设（Nonparametric assumption）下的闭式最优解**：假设策略 $\pi$ 可以在所有可能分布的集合中任意取值，则上述目标的全局最优策略 $\pi_r$ 具有唯一解析解：
   $$\pi_r(y \mid x) = \frac{1}{Z(x)} \pi_{\mathrm{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$$
   其中 $Z(x) = \sum_{y} \pi_{\mathrm{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta} r(x, y)\right)$ 为仅依赖于提示词 $x$ 的配分函数（归一化常数）。
3. **反解“隐含奖励（implied reward）”**：对上式两边取对数并移项，即可用最优策略与参考策略的对数概率比精准表示任意奖励函数 $r(x, y)$：
   $$r(x, y) = \beta \log \frac{\pi_r(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta \log Z(x)$$

右下角补充注释：**这一等价变换同样被 Kimi k1.5 / kimi-think 论文所采用**（`(This is the equivalence also used in the kimi-think paper)`）。

### Slide 57 · DPO 推导（二）：代入成对排序目标得到 DPO 损失

![Slide 57：DPO 第二步推导——配分函数抵消与最终 DPO 损失函数](/assets/slides/lec15/slide-57.jpg)

拿到隐含奖励表达式后，我们可以直接将其代入 **Stiennon et al. (2020)** 的 Bradley–Terry 奖励模型目标中进行优化：

- 将
  $$\mathrm{loss}(r_{\theta}) = -\mathbb{E}_{(x, y_0, y_1, i) \sim D}\!\left[\log\!\left(\sigma\!\left(r_{\theta}(x, y_i) - r_{\theta}(x, y_{1-i})\right)\right)\right]$$
  与
  $$r(x, y) = \beta \log \frac{\pi_r(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta \log Z(x)$$
  结合。由于成对差值 $r(x, y_w) - r(x, y_l)$ 中针对同一提示词 $x$ 的难以计算的配分项 $\beta \log Z(x)$ **完美相消**，立即得到最终的 **DPO 目标函数**：
  $$\mathcal{L}_{\mathrm{DPO}}(\pi_{\theta}; \pi_{\mathrm{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_{\theta}(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log \frac{\pi_{\theta}(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)} \right) \right]$$

- **推导的三大核心步骤回顾**：
  1. 做出**非参数假设**（从而在策略 $\pi_{\theta}$ 与奖励 $r$ 之间建立闭式一一映射）。
  2. **用策略本身重新参数化奖励函数 $r$**。
  3. **利用简单的监督分类损失直接优化隐含奖励**（而优化该奖励也就等价于直接优化了目标策略）。
- **底部概念洞察**：从统计本质上看，DPO 就是在非参数假设与重参数化（alternative parametrization）前提下，对成对奖励模型执行的**最大似然估计（MLE）**。

### Slide 58 · DPO 的梯度更新机制拆解

![Slide 58：DPO 梯度公式及其隐含奖励误差加权机制](/assets/slides/lec15/slide-58.jpg)

从某种意义上讲，DPO 的更新可以直观理解为“**对好样本施加正梯度，对坏样本施加负梯度**”——但关键在于前面乘了一个极其精巧的动态缩放系数：**由隐含奖励模型的“预测误差”自动加权**。

幻灯片摘录了 DPO 论文原文对梯度机理的精准拆解：

> **DPO 的更新究竟在做什么？** 为从机理上理解 DPO，分析损失函数 $\mathcal{L}_{\mathrm{DPO}}$ 关于参数 $\theta$ 的梯度非常有帮助，该梯度可写为：
>
> $$\nabla_{\theta} \mathcal{L}_{\mathrm{DPO}}(\pi_{\theta}; \pi_{\mathrm{ref}}) = -\beta \mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \underbrace{\sigma\!\left(\hat{r}_{\theta}(x, y_l) - \hat{r}_{\theta}(x, y_w)\right)}_{\text{奖励估计越错，权重越高}} \left[ \underbrace{\nabla_{\theta} \log \pi(y_w \mid x)}_{\text{提高 } y_w \text{ 的似然}} - \underbrace{\nabla_{\theta} \log \pi(y_l \mid x)}_{\text{降低 } y_l \text{ 的似然}} \right] \right]$$

其中 $\hat{r}_{\theta}(x, y) = \beta \log \frac{\pi_{\theta}(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$。当模型错误地给劣选回复 $y_l$ 赋予了比优选回复 $y_w$ 更高的隐含奖励时，$\sigma(\hat{r}_{\theta}(x, y_l) - \hat{r}_{\theta}(x, y_w))$ 趋近于 $1$，梯度更新力度最大；反之当模型已经清晰拉开好坏差距时，权重自动衰减趋近于 $0$，从而避免盲目施加负梯度导致模型语言能力崩溃。

### Slide 59 · LLaMA 及其他开源模型中的 DPO 工业级配方

![Slide 59：Llama 3 迭代式拒绝采样 SFT 与 DPO 联合后训练管线](/assets/slides/lec15/slide-59.jpg)

在工业界开源大模型（以 **Llama 3** 为代表）的实际工程落地中，通常并非单轮离线 DPO，而是采用 **DPO + 专家迭代（Expert Iteration）的多轮闭环后训练架构**。

图中完整描绘了这一多轮迭代管线（蓝色方块为模型 `Model`，灰色方块为数据 `Data`）：

1. **多候选采样**：使用“上一轮产出的最优模型（Best models from previous rounds）”针对收集到的提示词（`Collected Prompts`）为每条提示词生成 $K$ 条候选回复（`K Generations per Prompt`）。
2. **拒绝采样与 SFT**：用独立训练好的 **Reward Model** 对这 $K$ 条生成结果执行**拒绝采样（Rejection Sampling）**，筛选出高质量回复构成 `SFT Data`，并与各专项能力 SFT 数据（`Specialized Per-capability SFT data`）合并，微调得到本轮 **SFT Model**。
3. **DPO 优化与闭环迭代**：在成对标注与专项二元偏好数据（`Pairwise Annotated and Specialized Per-Capability Binary Preference Data`——该数据同时用于上游训练 Reward Model 与下游 DPO）上对 SFT Model 执行 **DPO Training**，产出本轮 **Final DPO Model**，并将其晋升为下一轮迭代的 `Best model for next round`（通过多轮迭代不断将离线 DPO 逼近在线同策略分布）。

### Slide 60 · DPO 的主要改进变体

![Slide 60：SimPO 无参考模型损失与长度归一化 DPO 公式](/assets/slides/lec15/slide-60.jpg)

学术界涌现了海量 DPO 变体（甚至“变体太多了”），但基于 **Tülu 3** 论文的系统消融实验，有两个变体尤为值得关注：

1. **SimPO（无参考模型，no ref）**：
   - 先对照标准 DPO 损失：
     $$\mathcal{L}_{\mathrm{DPO}}(\pi_{\theta}; \pi_{\mathrm{ref}}) = -\mathbb{E}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_{\theta}(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log \frac{\pi_{\theta}(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]$$
   - **SimPO** 彻底去掉了参考模型 $\pi_{\mathrm{ref}}$（进一步节省显存与前向计算），改为直接使用平均每个 token 的对数概率作为隐含奖励，并引入目标间隔超参 $\gamma$：
     $$\mathcal{L}_{\mathrm{SimPO}}(\pi_{\theta}) = -\mathbb{E}\!\left[\log \sigma\!\left(\frac{\beta}{|y_w|} \log \pi_{\theta}(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_{\theta}(y_l \mid x) - \gamma\right)\right]$$
2. **长度归一化 DPO（Length normalized DPO）**：
   - 保留参考模型 $\pi_{\mathrm{ref}}$，但对优选回复 $y_c$ 与劣选回复 $y_r$ 各自除以序列长度 $|y_c|$、$|y_r|$，从目标函数层面直接抑制 RLHF 的长度膨胀偏差：
     $$\max_{\pi_{\theta}} \; \mathbb{E}_{y_c, y_r \sim \mathcal{D}}\!\left[\log \sigma\!\left(\frac{\beta}{|y_c|} \log \frac{\pi_{\theta}(y_c \mid x)}{\pi_{\mathrm{ref}}(y_c \mid x)} - \frac{\beta}{|y_r|} \log \frac{\pi_{\theta}(y_r \mid x)}{\pi_{\mathrm{ref}}(y_r \mid x)}\right)\right]$$

### Slide 61 · 但 PPO 依然极具竞争力（有时甚至表现更好？）

![Slide 61：Ivison et al. DPO 与 PPO 对比柱状图及 Tülu 3 算法超参数敏感性实验表](/assets/slides/lec15/slide-61.jpg)

强化学习领域的实证研究非常棘手：**大量实验结论高度依赖于具体的实验配置细节**（highly contingent on the specifics of the experiment setup）。本页并排呈现了两项来自 AI2 / 华盛顿大学团队（甚至包含相同核心作者）却呈现不同最优赢家的对照证据：

- **左图——*Unpacking DPO and PPO: Disentangling Best Practices for Learning from Preference Feedback*（Hamish Ivison 等，AI2 & UW）**：
  - 综合评测均分（Aggregated Perf. on All Evals）柱状图依次递进：
    - `Initial SFT`：**56.8**
    - `DPO w. Weak Pref. Data`：**58.1**
    - `DPO w. Better Pref. Data`：**61.0**
    - 从 DPO 切换至 `PPO`：**62.2**
    - `PPO w. Bigger Reward Model`（更大奖励模型）：**62.8**（峰值）
    - `PPO w. Mixed Prompts`：**62.4**
  - 在该设定下，精心调优的 PPO 搭配更强奖励模型明显胜过 DPO。
- **右图——*Tülu 3: Pushing Frontiers in Open Language Model Post-Training*（Nathan Lambert 等，AI2 & UW）算法消融表**：

| 算法（Algorithm） | 学习率（LR） | $\gamma - \beta$ 比率 | $\beta$ | 训练轮数（Epochs） | 批大小（Batch Size） | 综合平均分（Average Score） |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: |
| SFT Base | - | - | - | - | - | 55.7 |
| SimPO | `5.00E-07` | 0.5 | 2 | 1 | 128 | 51.8 |
| SimPO | `5.00E-07` | 0.3 | 10 | 1 | 128 | 52.9 |
| DPO | `5.00E-07` | - | 0.1 | 3 | 32 | 55.2 |
| PPO | `1.00E-06` | - | 0.0325 | 1 | 64 | 54.5 |
| PPO | `1.00E-06` | - | 0.05 | 1 | 64 | 55.5 |
| DPO-norm | `1.00E-07` | - | 5 | 3 | 32 | 56.1 |
| DPO-norm | `5.00E-07` | - | 10 | 3 | 32 | 55.2 |
| DPO-norm | `5.00E-07` | - | 15 | 3 | 32 | 55.7 |
| DPO-norm | `5.00E-07` | - | 2 | 3 | 32 | 46.8 |
| DPO-norm | `5.00E-07` | - | 5 | 3 | 32 | 53.4 |
| DPO-norm | `5.00E-07` | - | 5 | 1 | 32 | **57.3** |

从右表可见超参数的极端敏感性：同样是 `DPO-norm`，仅将训练轮数从 3 Epochs 改为 1 Epoch（其余 LR `5.00E-07`、$\beta=5$、Batch Size 32 全同），平均分就从 **53.4** 跃升至全场最高的 **57.3**；而将 $\beta$ 改为 2 时分数甚至骤降至 **46.8**。

---

## RLHF 的系统风险与本讲总结

### Slide 62 · RLHF 中必须警惕的两大核心陷阱

![Slide 62：奖励过度优化（Goodhart 定律）与模式坍塌/校准失真双图概览](/assets/slides/lec15/slide-62.jpg)

完成算法推导后，本页引出 RLHF 在实际部署中最需要警惕的两大系统性副作用：

1. **左侧——奖励过度优化 / 过拟合奖励模型（Overoptimization / overfitting on the reward）**：
   - 图表来自 Gao et al. (2023) 的经典奖励模型扩展律实验：横轴为 RL 策略相对初始策略的 KL 散度距离（$0\text{--}100$），纵轴为奖励得分（RM Score），不同颜色对应从 3M 到 3B 的不同代理奖励模型规模。
   - **虚线**（Proxy RM）随优化推进持续单调攀升，而**实线**（Gold RM，真实黄金奖励）在 KL 距离超过拐点后掉头向下崩溃（典型 Goodhart 定律：代理指标成为优化目标后便不再可靠）；增大奖励模型规模（如 3B 浅绿线）虽能推迟崩溃并抬高上限，却无法彻底消除这一现象。
2. **右侧——模式坍塌 / 熵骤降（Mode collapse / entropy）**：
   - 图表展示了 52B 模型在 MMLU（5-shot）上的 RLHF 校准曲线（横轴为预测概率，纵轴为真实正确频率，黑色虚线为完美校准对角线）。
   - 标准采样温度下（`RLHF @ T=1`，蓝色实线）出现严重过度自信与概率失真；只有大幅提高温度进行重新缩放（`RLHF @ T=2.5`，红色实线）才能近似恢复校准。

### Slide 63 · 陷阱一深度剖析：奖励过度优化（Overoptimization）

![Slide 63：AlpacaFarm 三种偏好源下 Expert Iteration、Best-of-n 与 PPO 的过度优化对比曲线](/assets/slides/lec15/slide-63.jpg)

**在多种不同风格的 RLHF 优化器中，只要超过某个临界点，继续针对代理奖励进行优化都会导致过拟合**。

本页展示了 AlpacaFarm 在三种偏好评测环境、三种优化算法（**Expert Iteration** 蓝线、**Best-of-$n$** 橙线、**PPO** 绿线）下的实验曲线（横轴均为代理奖励得分，纵轴为目标评测集真实胜率）：

- **(a) 人类偏好（Human preferences，左图）**：以人类真实偏好 $p_{\text{human}}$ 评测时，PPO 在代理奖励 ~1.25 处冲上 0.55 峰值后急剧跌落至 0.51，Best-of-$n$ 也在 ~1.3 后明显下滑。
- **(b) 含噪声的 LM 模拟偏好（AlpacaFarm $p_{\text{sim}}^{\text{eval}}$，中图）**：当模拟评测器与训练标注器存在噪声差异时，PPO、Best-of-$n$ 与 Expert Iteration 均在代理奖励超过 ~0.2 后呈现清晰倒 U 型退化。
- **(c) 无噪声单提示 GPT-4 偏好（Single-prompt GPT-4 $p_{\text{sim}}^{\text{GPT4}}$，右图）**：当评测器与代理奖励训练所用的反馈源完全一致且无噪声时，真实胜率随代理奖励一路单调上升、未出现过度优化崩溃。

核心结论：**过度优化现象在真实人类偏好（左）与含噪声 LM 偏好（中）上普遍成立，唯独在无噪声同源 LM 偏好（右）上不出现**——这证明过度优化的根源正是代理奖励模型与真实目标分布之间的错配与噪声。

### Slide 64 · 陷阱二深度剖析：模式坍塌与概率校准丧失

![Slide 64：RLHF 校准曲线退化（MMLU 与 GPT-4 预训练 vs PPO）及输出分布熵坍塌直方图](/assets/slides/lec15/slide-64.jpg)

**RLHF 会使语言模型不再是严格意义上的“概率模型”——默认情况下不再具备良好的概率校准（no calibration by default）**。本页用三张实证图从不同侧面印证了这一现象：

- **左上（MMLU 52B 5-shot 校准曲线）**：同 Slide 62，`RLHF @ T=1` 呈现显著 S 型失真（高置信区间严重高估正确率），需借助温度缩放 `T=2.5` 才能拉回对角线附近。
- **右上（GPT-4 技术报告：预训练基座 vs PPO 模型校准柱状图对比）**：
  - **预训练模型（`model=pre-train`）**：准确率 `Accuracy: 0.82`，期望校准误差 **`ECE: 0.007`**，各概率分箱高度几乎完美贴合 45° 对角线（说 70% 把握时确实约 70% 正确）。
  - **PPO 后训练模型（`model=ppo`）**：准确率 `Accuracy: 0.78`，期望校准误差 **`ECE: 0.074`**（恶化超过 **10 倍**！），绝大多数预测被推向极高概率区间（0.9–1.0），而中间区间的真实正确率远低于模型声称的置信度。
- **底部（Santurkar et al. 2023 多模型输出分布熵直方图）**：
  - 横轴为回答分布的熵（`entropy`，0.0–2.0），纵轴为概率密度，对比人类总体（`Humans (overall)`）、AI21 系列以及 OpenAI 各代模型。
  - 人类与预训练基座模型的输出熵分布在 0.5–1.5 的宽广区间内，保有丰富的多样性；而经过 RLHF 训练的 **`text-davinci-003`（浅青色高柱）** 在 `entropy ≈ 0` 处出现尖锐的巨型尖峰——直观表明 RLHF 极大地压缩了输出多样性，导致模型坍塌到极少数高奖励“安全套路”模式中。

### Slide 65 · 本讲核心回顾

![Slide 65：Lecture 15 RLHF 核心要点总结](/assets/slides/lec15/slide-65.jpg)

本讲关于 RLHF 的三大核心结论回顾如下：

1. **RLHF 数据采集同样非常困难！** 过程中充斥着大量混杂干扰因素（标注员人口统计学分布、风格与长度偏见、语气笃定度误导、众包核查质量与伦理问题等）。
2. **RLHF 优化算法比 SFT 更为复杂——尤其是 PPO**（需要独立价值网络、奖励模型、参考策略与多阶段在线交互；虽然 DPO 等离线方法大幅降低了实现复杂度，但实证效果依然高度敏感于数据质量与超参数配置）。
3. **务必时刻警惕（过度）优化奖励所带来的深远影响**（包括代理奖励过拟合引发的 Goodhart 退化、输出长度膨胀，以及概率校准失真与模式坍塌）。
