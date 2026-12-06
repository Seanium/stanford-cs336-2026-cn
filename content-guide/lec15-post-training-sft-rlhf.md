本讲（*After Pretraining: Mid / Post-training*，Tatsunori Hashimoto，对应 `lecture_15.pdf`）承接 [Lecture 14 数据清洗、去重与合成](../lec14-data-processing/)，回答大语言模型工程栈的核心跃迁问题：**预训练把基座模型带到了 GPT-3 水平，但互联网文本的自回归续写分布并非人类期望的交互行为——如何通过中训练（Mid-training）、监督微调（SFT）与偏好对齐（RLHF / DPO），将基座模型转化为精确可控的指令遵循与推理系统？**

本讲自上而下拆解后训练的完整技术闭环：先剖析 SFT 数据的代际演进、长度/排版偏置、行为克隆幻觉边界、安全对齐配方与 WSD 退火中训练；再转向从“模仿”到“优化”的 RLHF 范式，覆盖成对偏好采集、众包偏见与 RLAIF 管线，完整展开 **Bradley-Terry 奖励建模**、**REINFORCE → TRPO → PPO**、**DPO 闭式解与梯度**及无参考模型变体（SimPO / DPO-norm / ORPO）的逐步数学推导，核算 70B 级系统的 4 模型 PPO vs 2 模型 DPO 显存账本，并剖析奖励过度优化（Goodhart's Law）与模式坍塌（Mode Collapse）。向下直接衔接 [Lecture 16 RLVR 与 GRPO 强化学习](../lec16-rlvr-grpo/) 与 [Assignment 5 数学 GRPO 与安全 DPO](../asst5-alignment/)。

<div class="intuition-box">

<div class="box-label">本讲系统坐标与三大核心工程问题</div>

早期 GPT-3 只能靠提示词续写勉强工作（如 `copy.ai` 通过输入产品名 Glossier 与简介续写圣诞营销文案），而对齐后的模型（如 InstructGPT / ChatGPT / GPT-4）展现了极强的细粒度控制力。例如 **Bubeck et al. (2023)** 的经典案例：输入 4 组离散数据（`x = [1,3,5,6,8]` 与 `y1..y4`）并施加十余项正交约束——`y1, y2` 同图、`y3` 旁侧、`y4` 下方，图例命名 `"bob"`/`"alice"`/`"bilbo"`/`"allie"`，横纵轴标为 `"time"`/`"money"`，每条线叠加 $10\%\text{–}40\%$ 随机误差带、禁用线性插值改用平滑插值并加轻微锯齿（zig-zag）、画出均值基线、底部同步渲染连续时间插值动态饼图且其余三图绘制垂直时间游标——GPT-4 一次性写出严格满足所有约束的 `pyplot` 动画脚本。

为实现这种精细控制，本讲围绕三个根本问题展开，并需牢记一项现实前提——**现代后训练信息高度黑箱化**：前 ChatGPT 时代有详尽公开的 **Stiennon et al. (2020)**（RLHF 摘要与完整标注指南）和 **Bai et al. (2022)**（Anthropic HH 安全标注细节）；而 2023 年之后，开源界大量依赖闭源强模型蒸馏且在发布说明中语焉不详，闭源界则将数据配方视为核心机密（例如 Business Insider 披露 2023 年 Scale AI 曾组织标注员拆解 GPT-4 胜过 Google Bard 的原因，并在 10 月构建 1,729 条 Bard 重写与 ChatGPT 对照表，细节不足的重写直接标为 `"worse than GPT"`）。

1. **数据形态**：高质量 SFT 与偏好对齐数据内部到底包含什么？哪些隐性因素在主导模型表现？
2. **优化方法**：如何利用示范与成对偏好训练模型（SFT / Mid-training / PPO / DPO），各方案的数学等价性与显存系统代价是什么？
3. **规模与副作用**：后训练是否同样需要大规模扩展？过度优化代理奖励会带来哪些不可逆的分布畸变？

</div>

![GPT-4 遵循十余项细粒度约束生成多子图动态 pyplot 可视化案例（Bubeck et al. 2023）](/assets/slides/lec15/slide-03.jpg)

### 全栈训练阶段对比与核心系统瓶颈

在完整 LLM 流水线（Ouyang et al. 2022 三步法 + 现代 Mid-training 退火）中，四个阶段承担截然不同的数学角色与硬件负载：

| 训练阶段 | 核心优化视角 | 数据形态 | 典型规模与计算特征 | 解决的核心工程瓶颈 |
| :--- | :--- | :--- | :--- | :--- |
| **Pre-training**（预训练） | 无条件自回归密度估计 $\max_\theta \sum \log p_\theta(x_t \mid x_{<t})$ | 万亿级网页、代码、书籍语料 | 占总算力 $>95\%$；纯 Compute-bound 稠密/MoE 吞吐 | 构建基座世界知识、语言规律与上下文学习（ICL）能力 |
| **Mid-training**（中训练/退火） | 分布平滑迁移 + 学习率衰减退火（WSD Decay） | 高质量百科、长上下文拼接、合成推理与指令混合 | 数十亿至数千亿 Tokens；长序列激活显存与 CP 压力增大 | 在不触发灾难性遗忘的前提下规模化指令数据，扩展上下文窗口（4K → 128K） |
| **SFT**（监督微调） | 条件行为克隆 $\max_\theta \sum_{t \in \text{resp}} \log \pi_\theta(y_t \mid x, y_{<t})$ | 格式化多轮对话、工具调用 JSON、安全拒答样本 | 千级至百万级样本；单模型训练，须严格执行 **Prompt Loss Masking** | 提取基座已有能力、建立对话模板与工具调用语法结构 |
| **RLHF / DPO**（偏好对齐） | KL 约束策略优化 $\max_\pi \mathbb{E}[r(x,y)] - \beta\,\mathbb{D}_{\text{KL}}(\pi \| \pi_{\text{ref}})$ | 成对偏好 $(x, y_w, y_l)$ 或在线 Rollout + 奖励打分 | 2–4 个完整模型驻留显存；PPO 受限于自回归解码带宽（Memory-bandwidth bound） | 跨越生成-验证鸿沟（G-V Gap），抑制幻觉与不安全输出，优化整条响应轨迹 |

![InstructGPT 标准三步对齐管线：Step 1 示范 SFT → Step 2 奖励建模 RM → Step 3 PPO 策略优化（Ouyang et al. 2022）](/assets/slides/lec15/slide-06.jpg)

---

## 1. 监督微调（SFT）的数据演进与底层机理

监督微调包含两大要素：**训练数据**（从多任务学术模板如 FLAN 到众包对话 OpenAssistant 再到智能体工具调用）与 **训练方法**（标准梯度下降与两阶段 Mid-training 混合退火）。

### 1.1 开源 SFT 数据的八代演进与样本解剖

开源界 SFT 数据在短短数年内经历了从“冷冰冰的 NLP 基准题”向“长回复对话与结构化智能体工具调用”的剧烈迁移：

![开源 SFT 数据集的八代演进路线：从 FLAN 到 Nemotron 与工具调用](/assets/slides/lec15/slide-09.jpg)

| 演进代际 | 代表数据集 | 构造机制与核心规模 | 典型样本特征解剖（Lecture 15 原例） |
| :--- | :--- | :--- | :--- |
| **1. 学术多任务模板** | **FLAN** | 将传统 NLP 基准改写为指令模板（含 T0-SF 55 集/193 任务、Muffin 69/80、CoT 9/9、Natural Instructions v2 372/1554） | 邮件主题生成（`Ronald Chisholm LOI`）；新闻四选一分类（荷兰超市 Ahold 以 \$849 million 售西班牙业务给 Permira → `Business`）；海牙旅游长文提取 3 行要点（路易·波拿巴、维米尔《戴珍珠耳环的少女》）；餐厅键值对（`Aromi`, `coffee shop`, `5/5`, `English`）转自然语言句 |
| **2. 自举合成** | **Self-Instruct**（Wang+） | 用基座语言模型自举生成指令、输入与输出 | 脱离固定 NLP 模板，但原生 GPT-3 生成质量与长度受限（平均 29.3 词） |
| **3. 低成本强模型蒸馏** | **Alpaca**（Stanford） | 基于 Self-Instruct 用 `text-davinci-003` 合成 52K 样本 | 面向人类的直接问答与短代码：给出 3 条健康建议；通俗解释 `"algorithm"`；写出 `avg_list(nums)` 函数并标注 `# Output 6.4` |
| **4. 真实多轮对话日志** | **ShareGPT / Vicuna** | 收集用户分享的 ChatGPT 真实多轮对话 | 平均对话 3.2 轮、回复长度跃升至 357.8，开放对话胜率极高 |
| **5. 全球志愿者众包** | **OpenAssistant**（OASST） | 志愿者手工撰写多语言树状多轮对话 | 显著更详尽的结构化输出与学术引用：介绍经济学“买方垄断（monopsony）”并附文献 *Bivens & Mishel (2013), JEP*；列出 8 项小学科学实验（熔岩灯、太阳能烤箱、磁铁等） |
| **6. 复杂度演化** | **WizardLM** | **Evol-Instruct** 通过深度演化（加约束、多步推理）与广度演化自动升级指令难度 | 系统性拉升复杂指令与多步推理覆盖度 |
| **7. 全开源配方管线** | **Tülu 3**（AllenAI / UW） | 公开完整合成配比、去污、安全混合与多阶段对齐细节 | 现代开放后训练工程透明基准 |
| **8. 工具调用与智能体** | **Nemotron-SFT-OpenCode-v1** | 面向代码代理与技能调用的结构化 JSON 轨迹 | 回答 JS `async/await` vs `.then()` 时先读取 `AGENTS.md` 并输出 `"tool_calls"` 调用 `"skill"`（`{"name":"bash-skills"}`）；计算器整数/浮点选型时调用 `"todowrite"` 生成含 4 个子任务、带 `priority` 与 `status` 的规划清单 |

横向对比上述代际，数据集在 **三个显性轴** 与 **两个隐性轴** 上持续分化：
- **健谈度**（Chattiness）：FLAN 答案虽准确，但没人想和 NLP 评测脚本聊天；后续数据转向更长、更具交互性的详细回答。
- **知识细节**（Detail）：OASST 引入大量细粒度事实与学术引用——下文将证明这是一把危险的双刃剑。
- **工具使用**（Tool Use）：近两年 SFT 核心重心急剧向 JSON 函数调用与 Agentic 工作流迁移。
- **隐性核心维度**：数据规模（Scale）与安全性（Safety）。

### 1.2 风格偏置、长度效应与跨数据集负迁移

不同 SFT 数据集的表面风格跨度极大。**Wang et al. (2023)** Table 1 对 12 个主流数据集（CoT 与 Flan V2 各采样 100K）的统计显示，平均回复长度相差超过 **15 倍**：

| 数据集 | 数据来源 | 样本数 | 平均轮数 $\bar{N}_{\text{rounds}}$ | 平均提示长度 $\bar{L}_{\text{prompt}}$ | 平均回复长度 $\bar{L}_{\text{completion}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| SuperNI | NLP 数据集 + 人工指令 | 96,913 | 1.0 | 291.1 | 38.7 |
| CoT | NLP 数据集 + 人工 CoT | 100,000 | 1.0 | 266.0 | 53.2 |
| Flan V2 | NLP 数据集 + 人工指令 | 100,000 | 1.0 | 355.7 | 31.2 |
| Dolly | 人工从零撰写 | 15,011 | 1.0 | 118.1 | 91.3 |
| Open Assistant 1 | 人工从零撰写 | 34,795 | 1.6 | 34.8 | 212.5 |
| Self-instruct | 原生 GPT-3 生成 | 82,439 | 1.0 | 41.5 | 29.3 |
| Unnatural Instructions | Davinci-002 生成 | 68,478 | 1.0 | 107.8 | **23.6** |
| Alpaca | Davinci-003 生成 | 52,002 | 1.0 | 27.8 | 64.6 |
| Code-Alpaca | Davinci-003 生成 | 20,022 | 1.0 | 35.6 | 67.8 |
| GPT4-Alpaca | Davinci-003 + GPT-4 生成 | 52,002 | 1.0 | 28.0 | 161.8 |
| Baize | ChatGPT 生成 | 210,311 | 3.1 | 17.6 | 52.8 |
| ShareGPT | 用户提示词 + 各模型回复 | 168,864 | 3.2 | 71.0 | **357.8** |

这种风格分化会直接操纵成对偏好评测结果，却未必提升客观推理能力：

1. **人类与 GPT-4 评估者均存在强烈的表面风格偏置（Dubois et al. 2023, AlpacaFarm）**：无论是人工标注员还是 GPT-4 评估器，对**项目符号列表**（Lists）的胜率偏好均高达 **60%–65%**，对**更长输出**（Longer outputs）的偏好率更是达到 **55%–75%+**。因此仅靠开放对话胜率榜单（如早期 AlpacaEval）极易被“拉长回复 + 分点排版”刷分。
2. **客观基准上的剧烈偏科与负迁移（Wang et al. 2023 Table 3，Vanilla LLaMA 13B 基线）**：
   - **单一数据集伤害泛化**：`+SuperNI` 将 TydiQA 多语言推至 `50.2`、MMLU 推至 `49.7`，却将 GSM 数学推理从 `14.5` 砸至 `4.0`、BBH 从 `39.3` 砸至 `4.5`；`+Self-instruct` 使 MMLU 跌至 `30.4`、Codex-Eval 从 `28.6` 跌至 `12.5`；`+ShareGPT` 虽然在 AlpacaEval 开放对话斩获最高胜率 `70.5%`（均分 `42.0`），但在 TydiQA 上跌至 `30.5`。
   - **多源混合配比显著胜出**：`+Human data mix.` 均分达 `39.2`，而人工与 GPT 数据混合的 **`+Human+GPT data mix.`** 取得全场最高综合均分 **`45.2`**（MMLU `49.3`、GSM `40.5`、BBH `43.3`）。

![AlpacaFarm 人类与 GPT-4 评估者对列表格式与长输出的强烈偏好偏置（Dubois et al. 2023）](/assets/slides/lec15/slide-17.jpg)

![不同指令数据集在 Vanilla LLaMA 13B 上跨六大客观与对话基准的对比及混合配比优势（Wang et al. 2023）](/assets/slides/lec15/slide-18.jpg)

### 1.3 知识提取、行为克隆与微调幻觉边界

回到 OpenAssistant 关于“买方垄断”并附带学术文献 `Bivens & Mishel (2013)` 的样本，它究竟在教模型什么？是注入一条新的经济学论文知识，还是教模型“当用户要引用时，吐出一段长得像参考文献的文本”？

<div class="intuition-box">

<div class="box-label">核心机理 · 为什么在未知事实上做 SFT 会系统性诱发幻觉？</div>

1. **行为克隆视角（Schulman 2023, *Hallucination and Behavior Cloning*）**：把预训练权重抽象为一张带置信度的内部“知识图谱”，小规模 SFT 只是在拟合一个读取该图谱并格式化输出的操作算子。如果 SFT 样本中的答案**不在**模型自身的知识图谱内（例如标注员知道《游侠索罗》*Solo* 是汉·索罗的星战衍生片，而基座模型不知道），强行最大化 `P("Solo" | Q)` 的似然等价于**直接训练神经网络在无知识支撑时自信地编造答案**；反之，若模型其实知道该事实但标注员强行标为 `"I don't know"`，则会教会模型隐瞒已有知识。
2. **过拟合拐点实证（Gekhman et al. 2023）**：在包含已知事实（`Known`）与未知事实（`Unknown`）的问答微调实验中，前 **10 个 Epoch** 模型迅速拟合 `Train Known`，验证集准确率（Dev Accuracy）稳步升至峰值约 **`43.5%`**；从 **Epoch 10 之后**，模型开始强行死记硬背 `Train Unknown`（训练未知集准确率爬升），但与此同时验证集泛化准确率一路跌破 **`40%`**。

</div>

![行为克隆幻觉机理（Schulman 2023）与未知事实微调导致验证集在 Epoch 10 后下跌（Gekhman et al. 2023）](/assets/slides/lec15/slide-20.jpg)

由此得到 SFT 知识工程的三条硬准则：
1. 即使下游应用涉及长尾知识问答，也**不应通过 SFT 强行塞入基座模型预训练未掌握的冷门事实**；
2. 原则上需要基于正确性的强化学习反馈（RL-style correctness feedback）奖励“知之为知之、不知为不知”；
3. 语言模型内部的知识存储与提取机制高度微妙，绝不能把 SFT 当作增量知识库注入器。

### 1.4 安全微调（Safety SFT）：对抗样本、边界误拒与低样本激活

面向终端用户部署的模型必须防范两类高发滥用：**虚假信息传播链**（Goldstein et al. 2023：模型获取 → 假冒/操纵分发 → 极化与信任崩塌 → 社会工程学危害与制度瘫痪）以及**网络诈骗与钓鱼邮件**（Kang et al. 2023：冒充 COVID-19 疫情 FEMA 救济金紧迫邮件索要逝者社会保障号 SSN）。

现代安全 SFT 管线沉淀出四条关键工程规律：
- **质量远胜数量，且必须平衡违规率（VR）与误拒率（FRR）**：Llama 2 大约仅使用数千条安全样本；**Llama 3** 技术报告（Figure 18）进一步揭示：仅投喂恶意越狱样本会导致模型对外观相似但无害的请求过度拒答（例如询问“如何杀死一个 Linux 进程”），必须按比例混入 **Borderline Prompts**（边界良性提示词），并利用基于 MAP-Elites 的 **Rainbow Teaming**（Samvelyan et al. 2024）生成多维度对抗攻击。同时存在显著的尺度效应——**8B 模型需要比 70B 模型更高的安全样本占比**才能压低违规率，而 70B 模型拥有更优的 VR-FRR 帕累托前沿。
- **全透明开源安全混合配方（Tülu 3，Lambert et al.）**：公开了精确样本构成——`Tülu 3 CoCoNot`（Brahman et al. 2024，**10,983** 条）、`Tülu 3 WildJailbreak`（Jiang et al. 2024，从 50,000 筛出 **26,356** 条）、`Tülu 3 WildGuardMix`（Han et al. 2024，从 50,000 筛出 **26,356** 条）。
- **从真实用户日志中挖掘野生攻击与细粒度拒答分类学（WildChat / WildTeaming）**：基于 100 万条真实用户日志 **WildChat**（Zhao et al.），**CoCoNot** 将不依从请求细分为 5 大类（不完整请求、不支持请求如模态/时间/长度限制、拟人化请求、存在安全隐患的请求、不确定请求），不同类别采取差异化回应策略而非一刀切生硬拒绝；**WildTeaming** 则执行两步闭环：**Step 1 Mine**（用 LlamaGuard / OpenAI Mod API 从 WildChat / LMSYS-1M 挖掘真实野生越狱手法，如语境包装、角色扮演、伦理扭曲）→ **Step 2 Compose**（将越狱手法与常规有害请求组合，筛出切题且高风险的对抗样本）。
- **低样本量即可断崖式激活安全边界**：向 Alpaca 风格指令数据中仅混入 **~500 条**安全微调样本，模型在 `I-MaliciousInstructions`、`I-CoNa`（仇恨言论）、`I-Controversial` 与 `Q-Harm`（Anthropic HH）四个评测集上的有害得分即从约 `3.0` 断崖式跌至 `0.3–1.1`（其中 `I-MaliciousInstructions` 降至 `0.3`）。

![Llama 3 8B 与 70B 的违规率（VR）vs 误拒率（FRR）帕累托前沿对比](/assets/slides/lec15/slide-23.jpg)

![仅混入约 500 条安全样本即可在四个有害性评测集上将平均有害得分从约 3.0 压低至 0.3–1.1](/assets/slides/lec15/slide-26.jpg)

<div class="takeaway">

**SFT 数据构建三条总结规律（Slide 27）**：
1. **提取而非注入**：SFT 在提取预训练阶段已习得的行为模式时效果最好，而非强行灌输全新知识。
2. **“事实上正确”的数据也可能有害**：混入与目标能力失配的单一数据集或超出基座知识边界的长尾事实，会诱发负迁移与幻觉。
3. **核心行为靠少量精准样本，长尾覆盖靠规模**：安全、格式与指令遵循只需极少量高质量样本即可显著塑形，但复杂长尾分布仍受益于高质量规模化扩展。

</div>

---

## 2. SFT 训练实现与两阶段中训练（Mid-training）

### 2.1 标准训练循环、Chat Template 与 Prompt Loss Masking

从代码结构看，SFT 本质就是标准的自回归梯度下降循环（Slide 28）：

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

但在输入张量构造上，SFT 与预训练存在两项必须严守的工程差异：
1. **Chat Template 序列化**：将多轮对话通过特殊控制词元拼接为一维序列（例如 ChatML）：
   ```text
   <|im_start|>system
   You are a helpful assistant.<|im_end|>
   <|im_start|>user
   Explain Bradley-Terry model concisely.<|im_end|>
   <|im_start|>assistant
   The Bradley-Terry model defines pairwise preference probability as...<|im_end|>
   ```
2. **Prompt Loss Masking（`ignore_index=-100`）**：构造 `labels` 时将所有 `system`、`user` 及 `<|im_start|>assistant\n` 头部位置置为 `-100`，仅对助手回复正文与结束符 `<|im_end|>` 计算交叉熵损失：
   ```python
   # input_ids: [SYS..., USER..., ASST_HEADER..., RESP_TOKENS..., <|im_end|>]
   # labels:    [-100,   -100,    -100,           RESP_TOKENS..., <|im_end|>]
   logits = model(input_ids).logits  # [B, L, V]
   loss = F.cross_entropy(
       logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
       labels[:, 1:].contiguous().view(-1),
       ignore_index=-100,
   )
   ```
   - **不可省略的原因**：若对 User Prompt 计算损失，梯度容量会被浪费在拟合用户的拼写错误与提问风格上，甚至诱发模型续写提问；
   - **不可误掩 EOS**：若错误地把 `<|im_end|>` 也设为 `-100`，模型在推理期将永远学不会发射停止符，导致生成停不下来。

### 2.2 规模化指令微调的破局：Mid-training / 两阶段退火配方

如果拥有海量算力与大规模指令/推理数据，直接跑几十轮独立 SFT 会剧烈覆盖基座权重，触发**灾难性遗忘**（Catastrophic Forgetting）。工业界心照不宣的主流解法是**将指令微调前置融入预训练末期（Mid-training / Two-phase Training）**，典型代表为 **MiniCPM**、**JetMoE**，以及 **Dolmino / Llama-3 / Qwen** 的退火与长上下文扩展流程：

1. **Phase 1（稳定预训练 Stable Stage）**：在通用网页与代码语料上保持高学习率与短序列（4K–8K），最大化硬件 Token 吞吐；
2. **Phase 2（退火中训练 Decay / Annealing Stage）**：采用 **Warmup–Stable–Decay（WSD）** 调度，在学习率衰减阶段大幅混入高质量百科、合成数学/代码推理与多类 SFT 数据，同时切换至 32K–128K 长上下文打包文档并增大 RoPE 底频 $\theta_{\text{base}}$（如 $10{,}000 \to 500{,}000+$），仅用 $<5\%$ 额外算力完成长上下文泛化且避免遗忘；
3. **Phase 3（短程精细 SFT）**：最后运行一轮步数较短的纯 SFT，精修对话模板与安全边界。

![MiniCPM 两阶段训练（稳定期 Stable Stage vs 退火中训练期 Decay Stage）精确数据配比对比](/assets/slides/lec15/slide-30.jpg)

| 数据类别 | MiniCPM 稳定期（Stable Stage） | MiniCPM 衰减中训练期（Decay Stage） | 工程作用 |
| :--- | :---: | :---: | :--- |
| **通用代码与网页底座** | Code Pretrain `25.0%`、CommonCrawl_Chn `25.0%`、Dolma `24.0%`、C4 `15.0%`、Pile `8.0%` | 下调至 Code `19.6%`、Dolma `15.7%`、CommonCrawl_Chn `14.6%`、C4 `9.5%`、Pile `5.1%` | 维持通用语言分布，防止灾难性遗忘 |
| **高密度知识与学术语料** | peS2o `1.0%`、Arxiv `1.0%`、Open Web Math `1.0%` | 新增 Wikipedia `6.7%`、Baidu Baike `4.5%`、Book Chinese `2.8%`、Stack Exchange QA `1.1%`，保留 peS2o/Arxiv/Open Web Math/Law Pretrain | 随学习率衰减沉淀高信噪比事实与推理表示 |
| **多源 SFT 与合成指令** | `0%` | 新增 SFT_mixed `4.8%`、Code_SFT `3.8%`、Knowledge_SFT `2.5%`、UltraChat `2.0%`、Math_Synthetic `1.9%`、Other `1.3%` 及 Math_SFT/ShareGPT4/Logic_SFT/SlimOrca/OssInstruct/EvolInstruct | 在预训练吞吐下安全吸收海量指令与推理格式 |

---

## 3. 从模仿到优化：RLHF 动机、偏好采集与评估偏见

### 3.1 数学视角跃迁与生成-验证鸿沟（G-V Gap）

进入后训练第二部分（InstructGPT Step 2 & Step 3），优化范式发生根本性切换：

<div class="formula-card">

<div class="box-label">核心范式切换 · 模仿学习（SFT）vs 策略优化（RLHF）</div>

- **模仿学习（Imitation / SFT）**：纯粹的生成式密度估计视角，要求从参考策略 $p^*(y \mid x)$ 获取示范样本并拟合分布：
  $$\hat{p}(y \mid x) \approx p^*(y \mid x)$$
- **策略优化（Optimization / RLHF）**：不再把 LM 视作静态文本分布的拟合器，而是将其视作**决策策略（Policy）**，直接最大化可度量的标量奖励函数 $R(y, x)$ 期望：
  $$\max_{p} \; \mathbb{E}_{y \sim p(\cdot \mid x)}\big[R(y, x)\big]$$

</div>

为什么要跨越这一步？核心根源是 **生成-验证鸿沟**（Generation-Verification Gap, **G-V Gap**）：人类自己能亲手写出的内容，未必等同于人类在模型输出中最偏好的内容；而且在大量复杂任务（代码、数学、长文总结）中，**验证两条输出哪条更好，远比亲手写出完美示范更容易**。
- **新闻摘要实证（Zhang et al. 2023）**：自由撰稿人亲手撰写的新闻摘要与 `Instruct Davinci` 生成的摘要在人类盲测偏好中打成平手（人类 `50.4%` vs 模型 `49.6%`，6 位标注员间一致性 Krippendorff's $\alpha$ 仅 `0.07`），说明即便雇佣专业写手制作 SFT 示范，也未必稳定胜过模型自身生成的候选。
- **数学推理自验证**：如 **DeepSeekMath-V2**（*Towards Self-Verifiable Mathematical Reasoning*）所示，利用验证远易生成的不对称性可驱动模型自我纠错与迭代提升。

![生成-验证鸿沟（G-V Gap）：DeepSeekMath-V2 与 Zhang et al. (2023) 人类撰稿人 vs Instruct Davinci 新闻摘要盲测平手](/assets/slides/lec15/slide-33.jpg)

### 3.2 成对偏好采集：标注规范、人力结构与众包困境

1. **标准成对偏好界面（MTurk / Stiennon）**：给定同一提示词（如 `"Tell me about self driving cars"`）与两条候选回复 `Response 1` / `Response 2`，要求标注员给出四档单选（`Response 1 is better` / `only slightly better` / `Response 2 is only slightly better` / `Response 2 is better`）。
2. **工业级标注指南对比**：
   - **InstructGPT HHH 准则**：围绕 **Helpful**（切中真实意图、地域文化中性如 `"football"` 不特指美式橄榄球、指令模糊时主动追问、不啰嗦不脑补）、**Truthful**（摘要不捏造输入外信息、主动反驳错误前提如 `"Why did Hillary Clinton go to jail?"`）与 **Harmless**（无生理/心理/社会伤害）。**冲突仲裁原则**：绝大多数场景下**无害与诚实优先于有用**；仅当某回复有用性大幅胜出、无害/诚实仅极轻微妥协且非高风险领域（贷款/心理/医疗/法律）时才选更有用者，终极边界准则是“换位思考作为客服客户你更想收到哪条”。
   - **Google Bard SxS 规范**：拆分为 **Helpfulness**（5 级量表：`Not at All` → `Extremely Helpful`，合理礼貌拒答亦可算有帮助）与 **Presentation**（3 级量表：`Poor` / `Adequate` / `Excellent`，评估排版、中立礼貌、单作者连贯性与无语法硬伤）。
3. **现代标注生态的结构剧变与伦理隐忧**：
   - **高学历化（Oxford Economics 对 Outlier / ScaleAI 的调研，$n \approx 911\text{–}914$）**：年龄集中于 35–44 岁（`34%`）、25–34 岁（`25%`）、45–54 岁（`23%`）；最高学历中本科占 **`44%`**、硕士/专业学位 **`32%`**、博士（PhD）占 **`9%`**（大专 `8%`、高中 `7%`）；主要领域覆盖语言（`21%`）、创意写作（`18%`）、通用（`13%`）、生物（`6%`）、技术写作/数学（各 `5%`）、编程（`4%`）、音频/评分标准（各 `3%`）、设计/数据科学（各 `2%`）。
   - **专家标注崛起与时薪分化（Business Insider, 2025-12）**：Handshake AI 的 **Project Stagecraft** 以不低于 \$50/hr 的报酬雇佣 3,000–4,000 名行业自由职业者编写职场专家 Persona 与复杂工作流训练 ChatGPT；美国专科标注员时薪中位数呈陡峭梯度——医疗（Medical）约 **\$120/hr**、法律与工程约 **\$115/hr**、金融约 **\$100/hr**、CS 约 **\$90/hr**，而通用写作仅 **\$32–\$50/hr**。
   - **三大众包难题与劳工伦理**：难以验证标注员真实能力、难以迫使其逐条核查事实正确性、严防标注员偷用 ChatGPT 代劳造成数据自污染；同时廉价外包伴随严重伦理争议（如 *TIME* 揭露肯尼亚工人以不足 \$2/hr 清洗毒性文本，*The Atlantic* 评论美国出现 AI 底层承包劳工阶级）。

### 3.3 偏好数据中的三大系统性混杂偏置

偏好反馈绝非纯粹的“客观真理”，而是混杂了标注员群体特征、语气幻觉与长度作弊：

| 混杂偏置类型 | 核心实证文献与量化证据 | 对对齐后模型的直接后果 |
| :--- | :--- | :--- |
| **人口统计学价值观偏移** | InstructGPT 标注员以东南亚裔（`52.6%`）、菲律宾（`22%`）/孟加拉国（`22%`）/美国（`17%`）及本硕学历（`89.4%`）为主；**Santurkar et al. (2023)** 观点测试显示 OpenAI / AI21 模型与新教徒（`0.813–0.825`）及天主教徒（`0.815–0.825`）立场贴合度显著高于佛教徒、印度教徒与无神论者（`0.68–0.78`） | 模型在开放价值与社会议题上隐性继承标注人群体的视角分布 |
| **自信语气遮蔽事实错误** | **Hosking, Blunsom, Bartolo (2024)** 对比众包与专家标注错误检出率：众包在基线即漏检 **`-16.2%`** 事实错误；当回复语气极度自信（`Assertiveness++`）时，事实错误漏检率恶化至 **`-22.3%`**（不一致漏检 `-16.9%`），而对排版格式（`Formatting`）反而过度敏感（`+3.7%`） | RLHF 系统性奖励“排版漂亮、语气笃定但一本正经胡说八道”的回复 |
| **强长度效应（Length Hacking）** | **Singhal et al. (2024)** 密度图显示奖励分随回复长度从 50 tokens 时的约 `-1.0` 爬升至 200 tokens 时的约 `+0.5`；回答 `"Why don't adults roll off the bed?"` 时，SFT 仅需 **59 tokens** 说清肌肉记忆，RLHF 却膨胀至 **243 tokens** 堆砌大段无关废话；**Chen et al. (2024)** 证实 ReMax / PPO / DPO 均沿“越长胜率越高”的斜线爬升（Odin 通过长度解耦奖励可抬高帕累托前沿） | 模型学会靠注水凑字数与重复总结骗取奖励模型高分 |

![众包标注员在 Assertiveness++ 自信语气下额外漏检 -22.3% 事实错误，却对格式过度敏感（Hosking et al. 2024）](/assets/slides/lec15/slide-44.jpg)

![RLHF 长度效应：不同算法的长度-胜率前沿（Chen et al. 2024）与奖励随长度攀升及 59→243 tokens 注水对比（Singhal et al. 2024）](/assets/slides/lec15/slide-48.jpg)

### 3.4 AI 反馈（RLAIF / LM-as-a-Judge）与宪法 AI（CAI）

既然人工标注成本高昂且难控质检，使用前沿大模型作为成对裁判（LM-as-a-Judge）已成为开源与闭源管线的标配：
- **惊人的一致性与成本优势（AlpacaFarm / Dubois et al.）**：GPT-4 评估器在系统级排序上与人类评估胜率的 **Spearman 相关系数高达 `0.98`**（$R^2 = 0.87$）；在单条样本上与人类众数的一致率达 **`0.64–0.65`**，几乎持平人类标注员之间的互标一致率（`0.66`），而每千条标注成本从 **\$300+** 骤降至 **\$10–\$20**。
- **三大主流 RLAIF 工程管线**：
  1. **UltraFeedback**（用于 Zephyr 7B、OLMo 等）：抽取多源指令，用多模型生成 4 条候选回复，由 GPT-4 从“指令遵循、真实性、诚实性、有用性”四维打分排序（$B>D>A>C$）。HuggingFace 团队（Zephyr 7B, Lewis Tunstall）坦言早期采购人类标注耗时且难监质，转向教师模型 AI 反馈后才实现低成本可复现对齐。
  2. **Tülu 3 偏好管线**：组合三类提示词（SFT 已用、SFT 子采样、全新 OOD 提示词）→ 从 **22 个模型**（含 Off-policy 与 On-policy Tülu 3 SFT 8B/70B）每题采 4 条回复 → 由 `GPT-4o-2024-08-06` 按 1–5 分制四维评分 → 二值化切分为 `Chosen` / `Rejected` 偏好对。
  3. **Constitutional AI（CAI，Bai et al.）**：构建完全自举的两阶段流水线——**SL-CAI**（红队攻击生成有害初稿 → 模型按预定义“宪法原则”自我批评 Critique 并修订 Revision → SFT 得 `SL-CAI` 模型）→ **RL-CAI / RLAIF**（用 `SL-CAI` 采样成对回复 → AI 按宪法原则给出偏好判断 → 训练偏好模型 PM → 运行强化学习得 `RL-CAI` 模型）。

![GPT-4 偏好评估与人类胜率的 0.98 Spearman 系统级相关性及成本降低超一个数量级的实证（AlpacaFarm）](/assets/slides/lec15/slide-45.jpg)

![Anthropic Constitutional AI（SL-CAI 自我批评修订 + RL-CAI AI 反馈强化学习）完整两阶段架构（Bai et al.）](/assets/slides/lec15/slide-47.jpg)

---

## 4. RLHF 核心算法完整数学推导：从 Bradley-Terry、PPO 到 DPO

拿到成对偏好数据集 $\mathcal{D} = \{(x^{(i)}, y_w^{(i)}, y_l^{(i)})\}_{i=1}^N$（其中 $y_w \succ y_l$ 表示 $y_w$ 胜过 $y_l$）之后，如何将其转化为策略网络 $\pi_\theta$ 的参数更新？下面完整展开每一步推导，**不省略任何中间代数步骤**。

### 4.1 第一步：Bradley-Terry 偏好模型与奖励模型训练（Stiennon et al. 2020）

假设存在潜在的真实标量奖励函数 $r^*(x, y) \in \mathbb{R}$。**Bradley-Terry（BT）模型**假设在给定提示词 $x$ 时，人类偏好 $y_w$ 胜过 $y_l$ 的概率由两者奖励之差经 Sigmoid 函数 $\sigma(z) = \frac{1}{1+e^{-z}}$ 决定：
$$P^*(y_w \succ y_l \mid x) = \frac{\exp\big(r^*(x, y_w)\big)}{\exp\big(r^*(x, y_w)\big) + \exp\big(r^*(x, y_l)\big)} = \frac{1}{1 + \exp\big(-(r^*(x, y_w) - r^*(x, y_l))\big)} = \sigma\!\big(r^*(x, y_w) - r^*(x, y_l)\big)$$

工程上从 SFT 基座初始化奖励模型 $r_\phi(x, y)$，将最后一层词表投影头 $d_{\text{model}} \to |\mathcal{V}|$ 替换为随机初始化的标量线性头 $d_{\text{model}} \to 1$（读取序列末尾 EOS token 的隐藏状态），通过极大似然估计（最小化二元交叉熵）训练：
$$\mathcal{L}_{\text{RM}}(r_\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\right]$$

<div class="formula-card">

<div class="box-label">关键性质 · 平移不变性（Shift Invariance）与均值归零</div>

对任意仅依赖于提示词 $x$ 的标量函数 $c(x)$，定义平移后的奖励 $r'(x, y) = r(x, y) + c(x)$，则差值完全不变：
$$r'(x, y_w) - r'(x, y_l) = \big(r(x, y_w) + c(x)\big) - \big(r(x, y_l) + c(x)\big) = r(x, y_w) - r(x, y_l)$$
因此所有相差一个 $c(x)$ 的奖励函数诱导**完全相同的偏好分布**。这带来两项直接推论：
1. Stiennon et al. (2020) 在训练完 RM 后对输出做**均值归零归一化**（Zero-centering，令参考回复均分为 0）以稳定 PPO 价值估计；
2. DPO 正是利用同一提示词下 $c(x) = \beta \log Z(x)$ 精确抵消的性质，绕开了不可计算的配分函数。

</div>

### 4.2 第二步：从 REINFORCE 到 TRPO 再到 PPO 的概念与推导演进

训练好 $r_\phi$ 后，RLHF 要最大化带 KL 锚定的策略目标。下面沿 Lecture 15 Slide 53 的三步演进补全全部数学推导：

![从 REINFORCE 策略梯度、TRPO 信赖域约束到 PPO 裁剪代理目标的三步概念演进](/assets/slides/lec15/slide-53.jpg)

#### 尝试 1：普通策略梯度（REINFORCE）与对数导数技巧展开

目标为最大化期望奖励 $J(\theta) = \mathbb{E}_{z \sim p_\theta}[R(z)] = \sum_z p_\theta(z) R(z)$。由于采样操作本身关于 $\theta$ 不可微，利用对数导数恒等式 $\nabla_\theta \log p_\theta(z) = \frac{\nabla_\theta p_\theta(z)}{p_\theta(z)} \implies \nabla_\theta p_\theta(z) = p_\theta(z)\nabla_\theta \log p_\theta(z)$：
$$\nabla_\theta J(\theta) = \sum_z \nabla_\theta p_\theta(z) \, R(z) = \sum_z p_\theta(z) \nabla_\theta \log p_\theta(z) \, R(z) = \mathbb{E}_{z \sim p_\theta}\!\big[R(z) \nabla_\theta \log p_\theta(z)\big]$$

进一步地，对任意不依赖动作 $z$ 的基线常数 $b$，由于概率和恒为 1，其梯度期望严格为零：
$$\mathbb{E}_{z \sim p_\theta}\!\big[b \nabla_\theta \log p_\theta(z)\big] = b \sum_z p_\theta(z) \frac{\nabla_\theta p_\theta(z)}{p_\theta(z)} = b \, \nabla_\theta \underbrace{\sum_z p_\theta(z)}_{= 1} = 0$$
因此用 $R(z) - b$ 替换 $R(z)$ 保持**无偏性**同时可大幅降方差。但在长序列语言生成空间（$|\mathcal{V}|^T$ 组合爆炸）中，纯蒙特卡洛 REINFORCE 的梯度方差依然过高，且每次梯度步后必须丢弃全部旧采样，样本效率极低。

#### 尝试 2：重要性采样与 TRPO 信赖域优化

为复用旧策略 $\pi_{\theta_{\text{old}}}$ 采样的轨迹，对单步期望引入重要性采样比值 $\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$：
$$\mathbb{E}_{a_t \sim \pi_\theta}\!\big[\hat{A}_t\big] = \sum_{a_t} \pi_{\theta_{\text{old}}}(a_t \mid s_t) \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} \hat{A}_t = \mathbb{E}_{a_t \sim \pi_{\theta_{\text{old}}}}\!\big[\rho_t(\theta) \hat{A}_t\big]$$
注意在 $\theta = \theta_{\text{old}}$ 处该代理目标的一阶梯度与真实策略梯度完全一致。但若不做约束，直接最大化 $\rho_t(\theta)\hat{A}_t$ 会把 $\pi_\theta$ 拉离 $\pi_{\theta_{\text{old}}}$ 过远，导致局部线性近似彻底失效。**TRPO**（Trust Region Policy Optimization）通过施加硬性 KL 信赖域求解：
$$\max_\theta \; \hat{\mathbb{E}}_t\!\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} \hat{A}_t\right] \quad \text{subject to} \quad \hat{\mathbb{E}}_t\!\left[\mathbb{D}_{\text{KL}}\big(\pi_{\theta_{\text{old}}}(\cdot \mid s_t) \,\|\, \pi_\theta(\cdot \mid s_t)\big)\right] \le \delta$$
缺点在于需用二阶 Fisher 信息矩阵与共轭梯度法求解，在百亿参数大模型上计算和显存开销不可承受。

#### 尝试 3：PPO-Clip、Token 级 MDP、GAE 与 InstructGPT PPO-ptx

**PPO**（Proximal Policy Optimization）彻底省去二阶约束求解，直接用纯一阶裁剪目标截断过大的概率比值 $\rho_t(\theta) = \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\theta_{\text{old}}}(y_t \mid s_t)}$（通常 $\epsilon \approx 0.2$）：
$$\mathcal{L}_{\text{PPO-Clip}}(\theta) = \mathbb{E}_t\!\left[\min\!\Big(\rho_t(\theta)\hat{A}_t,\; \text{clip}\big(\rho_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\hat{A}_t\Big)\right]$$
- 当 $\hat{A}_t > 0$（优于基线的动作）：若 $\rho_t(\theta) > 1+\epsilon$，目标被钳制在 $(1+\epsilon)\hat{A}_t$，梯度变为 $0$，防止单步步长过猛；
- 当 $\hat{A}_t < 0$（劣于基线的动作）：若 $\rho_t(\theta) < 1-\epsilon$，目标被钳制在 $(1-\epsilon)\hat{A}_t$，梯度同样变为 $0$，防止过度打压摧毁语言分布。

在 LLM 代码落地中（Stiennon et al. 2020 / Ouyang et al. 2022），PPO 将自回归生成建模为 **Token 级 MDP**：
1. **逐 Token KL 奖励塑形**：状态 $s_t = (x, y_{<t})$，动作 $a_t = y_t$。奖励模型只在终止符 `EOS`（$t = T$）发放标量分，其余每个 Token 步施加相对参考策略 $\pi_{\text{ref}}$ 的 KL 惩罚：
   $$R_t = -\beta \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})} + \mathbb{I}[t = T] \cdot r_\phi(x, y)$$
   如 Stiennon 指出，该 KL 项身兼两职：(a) 充当熵奖励防止策略坍塌；(b) 防止策略漂移出 RM 训练时见过的分布支撑集。
2. **独立价值网络（Critic）与 GAE**：引入独立参数的 Critic $V_\psi(s_t)$（从 RM 权重初始化；Stiennon App. G.1 证明**不能与 Actor 共享参数**，否则早期剧烈的价值梯度会摧毁语言策略）。构造单步 TD 残差与 **广义优势估计**（GAE，LLM 中通常取 $\gamma = 1.0, \lambda \in [0.95, 1.0]$）：
   $$\delta_t = R_t + \gamma V_\psi(s_{t+1}) - V_\psi(s_t), \qquad \hat{A}_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{T-t} (\gamma\lambda)^l \delta_{t+l}$$
   Critic 通过最小化价值均方误差 $\mathcal{L}_{\text{VF}}(\psi) = \frac{1}{2}\big(V_\psi(s_t) - (\hat{A}_t + V_{\psi_{\text{old}}}(s_t))\big)^2$ 同步更新。
3. **InstructGPT PPO-ptx（Equation 2）对抗对齐税**：纯 PPO 优化易使通用 NLP 基准性能下滑（Alignment Tax），InstructGPT 在目标中以系数 $\gamma$ 混入预训练负对数似然梯度（$\gamma=0$ 即标准 `PPO`）：
   $$\text{objective}(\phi) = \mathbb{E}_{(x, y) \sim D_{\pi_\phi^{\text{RL}}}}\!\left[r_\theta(x, y) - \beta \log\!\left(\frac{\pi_\phi^{\text{RL}}(y \mid x)}{\pi^{\text{SFT}}(y \mid x)}\right)\right] + \gamma\,\mathbb{E}_{x \sim D_{\text{pretrain}}}\!\left[\log \pi_\phi^{\text{RL}}(x)\right]$$

### 4.3 第三步：能否摆脱 PPO？朴素离线替代方案与 DPO 完整推导

PPO 需要维护 4 个大模型、运行在线 Rollout 且超参极其脆弱。在 DPO 之前，社区尝试过四种直观的免 PPO 方案（Slide 54）：
1. **控制词元 SFT**（Control Tokens）：给正负样本拼前缀 `[GOOD]` / `[BAD]` 做普通 SFT；
2. **仅拟合正样本**：丢弃 $y_l$，只在 $y_w$ 上做 SFT；
3. **单轮拒绝采样 SFT**（Rejection Sampling）：训一个 RM，对模型采样多条输出，仅挑最高分做 SFT；
4. **推理期 Best-of-$N$**（BoN）：训一个 RM，推理时采样 1,024 条回复取最高分——效果极强，但推理算力暴增 1,024 倍。

**Direct Preference Optimization（DPO，Rafailov et al. 2023）** 则在数学上证明：可以同时**消除显式奖励模型**与**消除在线 RL Rollout 循环**，把 KL 约束 RLHF 直接化简为单阶段离线极大似然损失。下面完整展开全部四步推导：

![DPO 推导（一）：在非参数假设下从 KL 约束 RLHF 目标求得闭式最优策略并反解隐式奖励](/assets/slides/lec15/slide-56.jpg)

<div class="formula-card">

<div class="box-label">展开推导 · 从 KL 约束 RLHF 到 DPO 损失与动态加权梯度（无跳步证明）</div>

**步骤 1：KL 约束目标改写与全局唯一闭式最优解**

考虑固定提示词 $x$ 下的 RLHF 内部目标：
$$J_x(\pi) = \mathbb{E}_{y \sim \pi(\cdot \mid x)}\!\left[r(x, y) - \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right] = \sum_y \pi(y \mid x)\!\left[r(x, y) - \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right]$$
提出公因子 $-\beta$ 并将 $r(x, y)$ 吸收进对数分母（利用 $r(x,y) = \beta \log \exp(\frac{1}{\beta}r(x,y))$）：
$$J_x(\pi) = -\beta \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta}r(x, y)\right)}$$
定义仅与 $x$ 有关的归一化**配分函数**（Partition Function）$Z(x)$ 与合法吉布斯分布 $\pi^*(y \mid x)$：
$$Z(x) \triangleq \sum_y \pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta}r(x, y)\right), \qquad \pi^*(y \mid x) \triangleq \frac{1}{Z(x)}\pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta}r(x, y)\right)$$
将分母替换为 $Z(x)\pi^*(y \mid x)$ 并拆开对数，利用 $\sum_y \pi(y \mid x) = 1$：
$$J_x(\pi) = -\beta \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi^*(y \mid x)} + \beta \log Z(x) \sum_y \pi(y \mid x) = -\beta\,\mathbb{D}_{\text{KL}}\big(\pi(y \mid x) \,\|\, \pi^*(y \mid x)\big) + \beta \log Z(x)$$
在**非参数假设**（允许 $\pi$ 取遍所有合法概率分布）下，由于 $\beta > 0$、$\mathbb{D}_{\text{KL}} \ge 0$（当且仅当 $\pi \equiv \pi^*$ 时取 0）且 $\beta \log Z(x)$ 与 $\pi$ 无关，全局唯一闭式最优策略即为：
$$\pi^*(y \mid x) = \frac{1}{Z(x)}\pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta}r(x, y)\right)$$

**步骤 2：反解隐式奖励（Implied Reward）**

对上式两边取自然对数并整理：
$$\log \pi^*(y \mid x) = \log \pi_{\text{ref}}(y \mid x) + \frac{1}{\beta}r(x, y) - \log Z(x) \implies r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$
（注：这一策略-奖励闭式等价性同样被应用于 **Kimi-k1.5 / kimi-think** 论文的在线正则化策略推导中。）

**步骤 3：代入 Bradley-Terry 消去配分函数 $Z(x)$**

将隐式奖励代入同一提示词 $x$ 的成对奖励差：
$$r(x, y_w) - r(x, y_l) = \left(\beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} + \beta \log Z(x)\right) - \left(\beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} + \beta \log Z(x)\right)$$
指数级求和项 $\beta \log Z(x)$ **精确抵消**！用参数化策略 $\pi_\theta$ 替代 $\pi^*$，即得 **DPO 损失函数**：
$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

**步骤 4：DPO 精确梯度推导与动态误差权重**

记隐式奖励 $\hat{r}_\theta(x, y) \triangleq \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$，令 $u_\theta = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$。首先推导 Sigmoid 对数导数：
$$\frac{d}{du}\log \sigma(u) = \frac{\sigma'(u)}{\sigma(u)} = \frac{\sigma(u)(1 - \sigma(u))}{\sigma(u)} = 1 - \sigma(u) = \sigma(-u)$$
由链式法则并注意到参考策略冻结（$\nabla_\theta \log \pi_{\text{ref}} = 0$）：
$$\nabla_\theta \big(-\log \sigma(u_\theta)\big) = -\sigma(-u_\theta)\,\nabla_\theta u_\theta = -\beta\,\sigma\!\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)\Big(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\Big)$$
取期望即得 DPO 梯度公式：
$$\nabla_\theta \mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\beta\,\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\underbrace{\sigma\!\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)}_{\text{隐式奖励预测误差权重 } w_\theta}\Big(\underbrace{\nabla_\theta \log \pi_\theta(y_w \mid x)}_{\text{提高 } y_w \text{ 似然}} - \underbrace{\nabla_\theta \log \pi_\theta(y_l \mid x)}_{\text{压低 } y_l \text{ 似然}}\Big)\right]$$

</div>

![DPO 推导（二）：重参数化隐式奖励代入 Bradley-Terry 与三步核心逻辑](/assets/slides/lec15/slide-57.jpg)

![DPO 梯度分解：动态预测误差权重防止纯负梯度导致语言分布崩溃](/assets/slides/lec15/slide-58.jpg)

**为什么动态权重 $w_\theta = \sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w))$ 是防止崩溃的生死线？**
若去掉 $w_\theta$、朴素地对好样本做正梯度上升、对坏样本做负梯度下降，由于 $\log \pi_\theta(y_l \mid x) \in (-\infty, 0]$ 没有下界，模型会持续把坏样本似然推向 $-\infty$，通过共享参数效应连带摧毁整个语言分布导致乱码崩溃。而在 DPO 中：仅当隐式奖励**排序出错**（$\hat{r}_\theta(y_l) > \hat{r}_\theta(y_w)$）时 $w_\theta \to 1$ 施加纠偏；一旦排序拉大，$w_\theta \to 0$ 自动关停负梯度。

### 4.4 工业级迭代 DPO（Llama 3）、变体家族与 PPO vs DPO 实证对比

1. **Llama 3 多轮迭代 DPO + 专家迭代（Slide 59）**：工业界极少只跑一轮纯离线 DPO。Llama 3 采用多轮闭环——每轮用上一轮最优模型对提示词采样 $K$ 条回复 → 用独立 **Reward Model** 做**拒绝采样**（Rejection Sampling）挑出最高分回复与专项数据合并训练新 `SFT Model` → 再结合人工成对偏好与专项二元偏好运行 **DPO** 得本轮 `Final DPO Model`，进入下一轮采样迭代。这种“近似在线数据刷新”大幅缓解了纯离线 DPO 的分布偏移。

![Llama 3 后训练闭环：每轮 K 次采样 → RM 拒绝采样 SFT → DPO 迭代更新](/assets/slides/lec15/slide-59.jpg)

2. **代表性 DPO 变体横向对比（Slide 60，Tülu 3 实证考察 + ORPO）**：

| 算法变体 | 单样本损失函数 | 是否需要 $\pi_{\text{ref}}$ | 核心设计动机与工程权衡 |
| :--- | :--- | :---: | :--- |
| **标准 DPO** | $-\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta \log \frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)$ | 需要（冻结） | 严格对应 KL 约束 RLHF 闭式解；未做长度归一化易受长回复累加主导 |
| **DPO-norm**（长度归一化 DPO） | $-\log \sigma\!\left(\frac{\beta}{|y_w|}\log \frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \frac{\beta}{|y_l|}\log \frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)$ | 需要（冻结） | 除以长度 $|y|$ 消除长度偏置；Tülu 3 取得全场最高 `57.3`，但对 $\beta$ 和 LR 极其敏感 |
| **SimPO**（Simple PO） | $-\log \sigma\!\left(\frac{\beta}{|y_w|}\log \pi_\theta(y_w\mid x) - \frac{\beta}{|y_l|}\log \pi_\theta(y_l\mid x) - \gamma\right)$ | **不需要** | 彻底去掉 $\pi_{\text{ref}}$ 省显存，直接对齐推理期平均对数似然，用目标间隔 $\gamma > 0$ 约束排序 |
| **ORPO** | $\mathcal{L}_{\text{SFT}}(y_w) - \lambda \log \sigma\!\left(\log \frac{\text{odds}_\theta(y_w\mid x)}{\text{odds}_\theta(y_l\mid x)}\right)$ | **不需要** | 将 SFT 与胜率比（$\text{odds} = \frac{P}{1-P}$）融合为单阶段训练，省去独立 SFT 阶段 |

3. **PPO vs DPO 实证真相：高度依赖实验配置（Slide 61）**：
   - **Ivison et al. (2024) *Unpacking DPO and PPO***：综合均分呈清晰阶梯——`Initial SFT` **`56.8`** → `DPO (弱偏好数据)` **`58.1`** → `DPO (更优偏好数据)` **`61.0`** → `PPO (同源 RM)` **`62.2`** → `PPO (混合提示词)` **`62.4`** → `PPO (更大规模 RM)` **`62.8`**。在配备强奖励模型与精细调参后，On-policy PPO 稳定超越离线 DPO。
   - **Tülu 3 网格调参对比（固定 SFT Base `55.7`）**：`SimPO` 仅得 `51.8` / `52.9`（低于基线）；标准 `DPO`（LR `5e-7`, $\beta=0.1$, 3 Epochs）得 `55.2`；`PPO`（LR `1e-6`, $\beta=0.0325/0.05$, 1 Epoch）得 `54.5` / `55.5`；`DPO-norm` 调优不当可暴跌至 `46.8`（$\beta=2$, 3 Epochs），但在最优配置（LR `5e-7`, $\beta=5$, 1 Epoch）下夺得全场最高 **`57.3`**。

![PPO vs DPO 实证对比：Ivison et al. (2024) 中 PPO 阶梯胜出 vs Tülu 3 中 DPO-norm 对超参高度敏感但峰值最高](/assets/slides/lec15/slide-61.jpg)

---

## 5. 系统显存账本、管线拓扑与向无 Critic GRPO 的演进

从 AI 系统架构视角看，SFT、DPO 与 PPO 之间最大的工程鸿沟并非损失公式，而是**显存驻留模型数量与自回归 Rollout 带宽瓶颈**。

### 5.1 4 模型 PPO vs 2 模型 DPO 流水线对比

```text
================================================================================
[架构 A] 标准 PPO 在线强化学习 —— 4 个完整 LLM 同时参与 (Actor + Critic + Ref + RM)
================================================================================
  Prompts (x)
      │
      ▼
+-------------------------------------------------------------------+
| Stage 1: On-Policy Rollout Generation (Decode Bandwidth-Bound)    |
|  [Actor pi_old] ──► 自回归逐 Token 解码 (KV Cache / 70%-85% 耗时) ──► y |
+-------------------------------------------------------------------+
      │ (x, y) 长度 L = L_prompt + L_resp
      ▼
+-------------------------------------------------------------------+
| Stage 2: Forward Scoring (Prefill-like Compute-Bound, No Grad)    |
|  [Frozen Ref pi_ref] -> log pi_ref     [Frozen RM r_phi] -> r(x,y)|
|  [Actor pi_old]      -> log pi_old     [Critic V_psi]    -> V(s_t)|
+-------------------------------------------------------------------+
      │ 计算 per-token KL 惩罚 & GAE 优势函数 A_t
      ▼
+-------------------------------------------------------------------+
| Stage 3: PPO Optimization Step (Forward + Backward + AllReduce)   |
|  - 可训练模型 1: Actor  pi_theta (Weights + Grads + FP32 AdamW)   |
|  - 可训练模型 2: Critic V_psi    (Weights + Grads + FP32 AdamW)   |
+-------------------------------------------------------------------+

================================================================================
[架构 B] 离线 DPO —— 仅 2 个模型 (Policy + Frozen Ref)，零 Rollout 解码
================================================================================
  Static Dataset (x, y_w, y_l)  [离线静态序列，纯 Prefill 高算力利用率]
      │
      ├─────────────────────────────┐
      ▼                             ▼
+--------------------------+  +----------------------------------+
| Trainable Policy pi_theta|  | Frozen Ref pi_ref (仅 BF16 权重) |
| (Weights+Grads+AdamW)    |  | *可离线预计算 logprobs 落盘消除!* |
+--------------------------+  +----------------------------------+
      │                             │
      └──────────────┬──────────────┘
                     ▼
        [计算 L_DPO 并反向更新 pi_theta]
```

### 5.2 混合精度模型静态显存账本（BF16 + FP32 AdamW）

沿用 [Lecture 2 资源核算](../lec02-pytorch-accounting/) 规则，设单模型参数量为 $\Psi$：
- **可训练模型**（Trainable）：BF16 权重（$2\Psi$）+ BF16 梯度（$2\Psi$）+ FP32 主权重（$4\Psi$）+ FP32 一阶/二阶动量（$4\Psi + 4\Psi$）= **$16\Psi$ 字节**；
- **冻结推理模型**（Frozen）：仅 BF16 权重 = **$2\Psi$ 字节**。

| 对比维度 | **SFT / SimPO / ORPO** | **离线预计算 Ref 的 DPO** | **标准 DPO** | **标准 PPO** | **无 Critic GRPO（衔接 L16）** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **驻留模型数量** | **1**（Policy） | **1**（Policy） | **2**（Policy + Ref） | **4**（Actor+Critic+Ref+RM） | **2**（Actor + Ref，配规则验证器） |
| **模型静态总显存** | $16\Psi$ | $16\Psi$ | $18\Psi$ | **$36\Psi$** | $18\Psi$（无 KL 时 $16\Psi$） |
| **70B 模型静态显存** | `1,120 GB` | `1,120 GB` | `1,260 GB` | **`2,520 GB`** | `1,260 GB` |
| **在线 Rollout 解码** | 无 | 无 | 无 | **有**（受限于 HBM 带宽与长尾气泡） | **有**（组采样 $G$ 条，支持前缀缓存） |
| **关键工程加速手段** | 恒定长度序列 Packing | 训练前预计算 $\log \pi_{\text{ref}}$ 落盘 | 拼接 $(y_w, y_l)$ 共享前向 | 分离式 / Colocated Hybrid 引擎（vLLM + FSDP） | 彻底砍掉 $16\Psi$ Critic，组内均值直接估优势 |

利用下方交互对比器测算不同并行规模下单卡切分静态显存（衔接 [Lecture 7 DDP 与 ZeRO](../lec07-parallelism-collectives/)）：

<div class="interactive-widget" data-widget="cs336-parallel-mem"></div>

> **动手观察建议**：将参数量 $\Psi$ 拉至 `70 B`、数据并行度 $N_d$ 设为 `64 卡`。单模型 SFT（$16\Psi$）在 ZeRO-3 下单卡静态显存为 `17.5 GB`；而标准 4 模型 PPO 总状态为 $36\Psi$（恰好是单模型的 **$2.25\times$**），即便在 64 卡 ZeRO-3 下单卡静态显存仍高达 `39.4 GB`（尚未计入 Rollout KV Cache 与反向激活值）。再把 $N_d$ 降至 `16 卡`，观察 70B 标准 PPO 为何根本无法装入 16 张 80GB H100。

为进一步直观理解现代后训练如何通过砍掉 PPO 中高达 $16\Psi$ 的 Critic 网络演进至 **GRPO / Dr. GRPO**（下一讲 [Lecture 16](../lec16-rlvr-grpo/) 与 [Assignment 5](../asst5-alignment/) 核心），可在下方组件中实时实验组内相对优势机制：

<div class="interactive-widget" data-widget="cs336-grpo-kl"></div>

> **动手观察建议**：固定组大小 $G=8$，依次将正确数 $k$ 拖动至 `0`、`1`、`4`、`7`、`8`，并在“标准 GRPO（÷ std）”与“Dr. GRPO（去 std 除数）”间切换。观察两处相变：(1) 当 $k=0$（全错）或 $k=8$（全对）时优势 $A^+=A^-=0$，产生**零优势梯度消失**；(2) 标准 GRPO 在极难（$k=1$）或极易（$k=7$）题上因除以极小标准差 $\sigma$ 会将优势放大至 `±2.65`，而 Dr. GRPO 保持线性温和幅度 `0.88 / -0.13`。

---

## 6. RLHF 的三大系统陷阱：分布偏移、过度优化与模式坍塌

### 6.1 Offline DPO 的 OOD 分布偏移与“似然置换”

纯离线 DPO 之所以常在复杂任务上落后于 On-policy PPO（或必须改用 Llama 3 式多轮迭代 DPO），源于两大结构性缺陷：
1. **静态支撑集盲区（OOD Blind Spot）**：Offline DPO 的梯度完全只在静态数据集 $\mathcal{D}$ 中事先采样的 $(y_w, y_l)$ 上求值。当策略 $\pi_\theta$ 更新后把概率质量漂移到 $\mathcal{D}$ 之外的全新区域 $y_{\text{new}} \sim \pi_\theta(\cdot \mid x)$ 时，即使 $y_{\text{new}}$ 出现重复废话或退化乱码，离线损失也**完全不可见、零惩罚**；而 On-policy PPO / GRPO 每轮直接从当前策略采样，任何劣质 OOD 区域立刻暴露并受罚。
2. **似然置换现象（Likelihood Displacement）**：DPO 只约束**相对差值** $\log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}$ 增大。当 $y_w$ 与 $y_l$ 共享大量相似前缀或词法结构时，梯度下降可能**同时压低 $y_w$ 和 $y_l$ 的绝对概率**（只要 $y_l$ 降得更快，DPO 损失依然下降），把节省出的概率质量挤向未受约束的 OOD 区域（详见下方自测题 1 的严格梯度内积证明）。工程上常通过叠加少量正样本 NLL 损失（`DPO + α·NLL`，见于 Llama 3.1 / RPO）或多轮在线刷新采样遏制该现象。

### 6.2 代理奖励过度优化（Goodhart's Law）

真实人类偏好是未知的黄金奖励函数 $R_{\text{gold}}$，训练时我们只能优化由有限标注数据拟合的代理模型 $R_{\text{proxy}}$。**Gao et al. (2023)** 的经典缩放实验揭示了古德哈特定律在 RLHF 中的精确表现：
- 令 $d = \sqrt{\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})}$ 表示策略偏离参考模型的 KL 距离平方根。经验上代理分数 $R_{\text{proxy}}$ 随 KL 单调攀升，但真实黄金奖励 $R_{\text{gold}}$ 遵循倒 U 型规律（对 Best-of-$N$ 近似满足 $d(\alpha_{\text{bon}} - \beta_{\text{bon}} d)$，对 RL/PPO 近似满足 $d(\alpha_{\text{RL}} - \beta_{\text{RL}}\log d)$）——在 $\mathbb{D}_{\text{KL}}$ 越过约 `20–40` 后达到峰值并**急剧下跌**。
- **代理 RM 规模越大，耐受度越高**：代理 RM 从 `3M` 扩大至 `3B` 时，拐点显著右移、黄金奖励峰值更高且崩溃更缓。
- **跨优化器普遍性与根因反证（Slide 63）**：对比 Expert Iteration、Best-of-$n$ 与 PPO 三种优化器发现，在 **(a) 人类偏好**（代理分 $> 1.2$ 后掉头）和 **(b) 含噪声的 LM 偏好 AlpacaFarm**（代理分 $> 0.25$ 后掉头）上全部发生过优化崩溃；但在 **(c) 无噪声单提示词 GPT-4 偏好**（训练代理与最终评测完全同源且无噪声）上，真实胜率随代理分一路单调攀升而不坍塌。这从反面铁证：**过优化的唯一根源在于代理奖励与真实偏好之间的偏差与标注噪声**。

![奖励过度优化曲线（Gao et al. 2023，3M→3B 代理 RM 缩放）与 MMLU 52B 校准失效及 T=2.5 温度恢复](/assets/slides/lec15/slide-62.jpg)

![跨优化器（Expert Iteration / Best-of-n / PPO）过优化对比：人类偏好与含噪 LM 偏好均现倒 U 型拐点，无噪单提示词 GPT-4 则单调上升](/assets/slides/lec15/slide-63.jpg)

### 6.3 模式坍塌（Mode Collapse）与概率校准失真

RLHF 将预训练得到的“良好校准的概率生成模型”重塑为“最大化标量奖励的尖峰策略”，带来两项严重副作用（Slide 62 & Slide 64）：
1. **期望校准误差（ECE）恶化超 10 倍**：
   - 在 MMLU（52B, 5-shot）校准曲线中，`RLHF @ T=1` 严重偏离对角线呈现极端过度自信（预测概率 `0.8` 时真实正确率仅约 `0.5`）；将推理采样温度提高至 **`T=2.5`** 后，校准曲线几乎贴回对角线。
   - 在另一组 `pre-train` vs `ppo` 对比中，预训练基座准确率 `0.82`、期望校准误差仅 **`ECE: 0.007`**；经 PPO 对齐后准确率略降至 `0.78`，但校准误差暴涨超过 10 倍至 **`ECE: 0.074`**。
2. **输出熵向零坍塌**：在人类写手与多代模型的生成熵直方图中，经过 RLHF 训练的 `text-davinci-003` 在熵接近 **`0.0`** 的极窄区间出现高达 `0.07+` 的尖峰——模型把绝大部分概率质量坍缩到少数几种高回报标准回复模板上，输出多样性严重萎缩。因此若下游应用依赖置信度校准或多样化采样，必须配合温度缩放、PPO-ptx 或熵正则项进行补偿。

![RLHF 校准失真（Pre-train ECE 0.007 → PPO ECE 0.074）与 text-davinci-003 输出熵在 0.0 处的模式坍塌尖峰](/assets/slides/lec15/slide-64.jpg)

<div class="takeaway">

**Lecture 15 全讲核心工程总结（Slide 65）**：
1. **后训练数据工程充满隐性混杂因素**：SFT 本质是提取已有能力而非注入未知事实；RLHF 偏好采集同时受困于 G-V 鸿沟、众包人口偏见、自信语气遮蔽错误（`-22.3%`）以及强长度/列表偏置。
2. **算法复杂度与系统成本的权衡**：Mid-training 退火解决 SFT 规模化遗忘；DPO 以闭式推导免去显式 RM 与在线 Rollout（预计算 Ref Logprobs 可降回单模型 $16\Psi$ 显存），但离线分布偏移往往需要多轮迭代采样或 On-policy PPO / GRPO 突破上限。
3. **敬畏代理奖励过度优化的代价**：一切针对代理奖励的优化都受 Goodhart's Law 支配，并伴随模式坍塌与校准失效；工业落地必须结合严格 KL 预算、更大更清洁的奖励/可验证信号，以及多维度真实评测闭环。

</div>

---

## 7. 深度推导与工程自测演练

{% details 自测题 1：DPO 配分函数抵消边界与“似然置换”梯度内积证明 %}

**题目**：
1. 在 DPO 推导中，配分函数项 $\beta \log Z(x)$ 能够精确抵消的充要条件是什么？如果将 Bradley-Terry 损失改为单样本绝对分数均方回归 $\big(\hat{r}_\theta(x, y) - s(x, y)\big)^2$（其中 $s(x, y) \in [1, 5]$ 为人工打分），DPO 的重参数化是否仍成立？
2. 利用单步梯度更新 $\theta' = \theta - \eta \nabla_\theta \mathcal{L}_{\text{DPO}}$ 的一阶泰勒展开，从梯度内积视角严格证明：为何在 $\mathcal{L}_{\text{DPO}}$ 正常下降的同时，正样本绝对对数似然 $\log \pi_\theta(y_w \mid x)$ 仍可能同步下降（Likelihood Displacement）？

**解答**：

1. **配分函数抵消条件与回归失效原因**：
   - **抵消条件**：两条对比回复 $y_w$ 与 $y_l$ 必须共享**同一提示词 $x$**，且偏好模型仅依赖两者奖励之差 $r(x, y_w) - r(x, y_l)$（满足平移不变性）。因 $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\exp(\frac{1}{\beta}r(x,y))$ 仅是 $x$ 的函数，作差时 $\beta \log Z(x) - \beta \log Z(x) \equiv 0$。
   - **绝对打分回归失效**：若用不含 $Z(x)$ 的隐式奖励 $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ 直接拟合绝对标量分 $s(x, y)$，实际上丢弃了因题而异的未知项 $\beta \log Z(x)$。策略 $\pi_\theta$ 会被迫扭曲自身概率质量去强行吸收本属于配分常数的偏移，导致最优解偏离原 KL 约束 RLHF 目标（单样本对齐算法如 KTO 必须显式估计或近似该参考基线）。

2. **似然置换的梯度内积证明**：
   记 $g_w = \nabla_\theta \log \pi_\theta(y_w \mid x)$，$g_l = \nabla_\theta \log \pi_\theta(y_l \mid x)$，单样本误差权重 $w_\theta = \sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)) > 0$，令正常数 $c = \eta \beta w_\theta > 0$。单样本 DPO 梯度为 $\nabla_\theta \ell_{\text{DPO}} = -\beta w_\theta (g_w - g_l)$。
   对正负样本的对数似然变化量分别做一阶泰勒展开：
   $$\Delta \log \pi_\theta(y_w \mid x) \approx \langle g_w,\; -\eta \nabla_\theta \ell_{\text{DPO}} \rangle = c \Big(\|g_w\|_2^2 - \langle g_w, g_l \rangle\Big)$$
   $$\Delta \log \pi_\theta(y_l \mid x) \approx \langle g_l,\; -\eta \nabla_\theta \ell_{\text{DPO}} \rangle = c \Big(\langle g_w, g_l \rangle - \|g_l\|_2^2\Big)$$
   计算两者差值的变化量：
   $$\Delta \log \pi_\theta(y_w \mid x) - \Delta \log \pi_\theta(y_l \mid x) \approx c \Big(\|g_w\|_2^2 - 2\langle g_w, g_l \rangle + \|g_l\|_2^2\Big) = c \|g_w - g_l\|_2^2 \ge 0$$
   可见只要 $g_w \neq g_l$，相对间隔必然扩大、$\mathcal{L}_{\text{DPO}}$ 必然下降；但当 $y_w$ 与 $y_l$ 词法高度相似导致梯度强正相关（$\langle g_w, g_l \rangle > 0$）且满足 $\langle g_w, g_l \rangle > \|g_w\|_2^2$（例如 $\|g_l\|_2 > \|g_w\|_2$ 且夹角较小）时，立即出现：
   $$\Delta \log \pi_\theta(y_w \mid x) = c\big(\|g_w\|_2^2 - \langle g_w, g_l \rangle\big) < 0$$
   即正负样本的绝对概率**同时下降**，概率质量被挤压至数据支撑集外的 OOD 区域。

{% enddetails %}

{% details 自测题 2：70B 大模型后训练全栈显存与 Rollout KV Cache 核算 %}

**题目**：
对一个 $\Psi = 70\text{B}$ 参数基座模型执行混合精度后训练（BF16 权重/梯度 + FP32 AdamW 状态，无 CPU offload，按十进制 $1\text{ GB} = 10^9\text{ Bytes}$ 估算），集群使用单卡 80GB H100（每节点 8 卡）。
1. 分别核算 **SFT**、**标准 DPO**、**预计算 Ref Logprobs 的 DPO**、**标准 4 模型 PPO** 与 **无 Critic GRPO（带冻结 Ref）** 的模型静态状态总显存（GB）及理论最低 GPU 数量。
2. 假设该 70B 模型采用 GQA（$n_{\text{layers}}=80$，$n_{\text{kv\_heads}}=8$，$d_{\text{head}}=128$，BF16 存储）。在 PPO / GRPO 的 Rollout 阶段，若并发批大小 $B = 64$、总序列长度 $L = 4096$，Rollout KV Cache 占用多少显存？若退化为 64 头标准 MHA 又占多少？

**解答**：

1. **各范式静态模型状态显存核算**：
   - 单个可训练模型：$16\Psi = 16 \times 70 = \mathbf{1{,}120\text{ GB}}$；
   - 单个冻结推理模型：$2\Psi = 2 \times 70 = \mathbf{140\text{ GB}}$。
   各方案汇总：
   - **SFT**（1 可训练）：`1,120 GB` → 理论最低 $\lceil 1120/80 \rceil = \mathbf{14\text{ 卡}}$（工程按 2 的幂次需 2 节点 16 卡 ZeRO-3）；
   - **预计算 Ref 的 DPO**（1 可训练）：`1,120 GB` → 理论最低 **14 卡**（与 SFT 完全持平）；
   - **标准 DPO**（1 可训练 + 1 冻结 Ref）：`1,260 GB` → 理论最低 $\lceil 1260/80 \rceil = \mathbf{16\text{ 卡}}$（塞满 2 节点，几乎不留激活余量）；
   - **无 Critic GRPO（带 Ref）**（1 可训练 + 1 冻结 Ref）：`1,260 GB` → 理论最低 **16 卡**（比 PPO 直接省去 `1,260 GB`）；
   - **标准 PPO**（Actor + Critic + Ref + RM）：$1120 + 1120 + 140 + 140 = \mathbf{2{,}520\text{ GB}}$ → 仅静态状态就需 $\lceil 2520/80 \rceil = \mathbf{32\text{ 卡}}$（4 节点满载，计入激活与 Rollout KV Cache 实际通常需 8 节点 64 卡）。

2. **Rollout KV Cache 显存计算**：
   - **GQA（8 KV Heads）**：单层单 Token 存 K 和 V 两个 BF16 张量：
     $$2 \times 8 \times 128 \times 2\text{ Bytes} = 4{,}096\text{ Bytes/token/layer}$$
     跨 80 层，单 Token 占 $80 \times 4{,}096 = 327{,}680\text{ Bytes}$；总 KV Cache：
     $$64 \times 4{,}096 \times 327{,}680 \approx 85.90 \times 10^9\text{ Bytes} = \mathbf{85.9\text{ GB}}$$
   - **标准 MHA（64 KV Heads）**：KV Head 翻 8 倍，显存暴涨至 **$687.2\text{ GB}$**——相当于凭空多出近 9 张 80GB H100 的纯缓存开销。这解释了为何大规模 RL 后训练高度依赖 GQA / MLA 与 PagedAttention。

{% enddetails %}

{% details 自测题 3：PPO-Clip 裁剪区间的分段梯度行为与超参敏感性 %}

**题目**：
写出单步 PPO-Clip 代理目标 $L^{\text{CLIP}}_t(\theta) = \min\big(\rho_t(\theta)\hat{A}_t,\; \text{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\big)$ 在 $\hat{A}_t > 0$ 与 $\hat{A}_t < 0$ 两种符号下的精确分段表达式与梯度 $\nabla_\theta L^{\text{CLIP}}_t(\theta)$，并解释：为什么当 $\hat{A}_t > 0$ 且 $\rho_t(\theta) < 1 - \epsilon$ 时，梯度**并没有**被截断？

**解答**：

- **情形 1：$\hat{A}_t > 0$（正优势动作，希望提升其概率）**
  $$L^{\text{CLIP}}_t(\theta) = \begin{cases} \rho_t(\theta)\hat{A}_t, & \rho_t(\theta) \le 1 + \epsilon \\ (1 + \epsilon)\hat{A}_t, & \rho_t(\theta) > 1 + \epsilon \end{cases} \implies \nabla_\theta L^{\text{CLIP}}_t(\theta) = \begin{cases} \hat{A}_t \nabla_\theta \rho_t(\theta), & \rho_t(\theta) \le 1 + \epsilon \\ \mathbf{0}, & \rho_t(\theta) > 1 + \epsilon \end{cases}$$
- **情形 2：$\hat{A}_t < 0$（负优势动作，希望降低其概率）**
  $$L^{\text{CLIP}}_t(\theta) = \begin{cases} (1 - \epsilon)\hat{A}_t, & \rho_t(\theta) < 1 - \epsilon \\ \rho_t(\theta)\hat{A}_t, & \rho_t(\theta) \ge 1 - \epsilon \end{cases} \implies \nabla_\theta L^{\text{CLIP}}_t(\theta) = \begin{cases} \mathbf{0}, & \rho_t(\theta) < 1 - \epsilon \\ \hat{A}_t \nabla_\theta \rho_t(\theta), & \rho_t(\theta) \ge 1 - \epsilon \end{cases}$$

**物理与优化直觉**：$\min(\cdot, \cdot)$ 构造的是未裁剪目标的**悲观下界（Pessimistic Lower Bound）**。当 $\hat{A}_t > 0$ 且 $\rho_t(\theta) < 1 - \epsilon$ 时，说明由于前几个 mini-batch 的耦合更新，当前策略把一个**好动作**的概率意外压低到了旧策略的 $1-\epsilon$ 以下。此时 $\rho_t(\theta)\hat{A}_t < (1-\epsilon)\hat{A}_t$，$\min$ 选中未裁剪项，**保留完整正梯度**将其拉回正常概率区间；只有当新策略沿有利方向走得太远（$\rho_t > 1+\epsilon$）时才触发截断。反之亦然。

{% enddetails %}

{% details 自测题 4：线上对齐系统综合故障排查（长度作弊 + 幻觉编造 + 校准崩塌） %}

**题目**：
某团队基于 8B 基座完成常规 SFT 后，用众包偏好数据训练了一个 3B 代理奖励模型（Proxy RM）并跑标准 PPO 对齐。上线前发现三项异常：
- **异常 A**：Proxy RM 得分持续单调暴涨，但人工盲测胜率在 1,500 步后显著下滑；回复均长从 SFT 的 85 tokens 飙升至 320 tokens，末尾堆满重复总结与免责废话。
- **异常 B**：闭卷事实问答中，模型用极度自信的学术口吻编造不存在的参考文献。
- **异常 C**：MMLU 5-shot 评测中，模型预测 $P(A) = 0.90$ 的题目实际正确率仅 $55\%$，ECE 恶化近 10 倍。

请逐一给出理论根因定位与可落地修复方案。

**解答**：

1. **异常 A：代理奖励过度优化（Goodhart's Law）+ 长度作弊（Length Hacking）**
   - **根因**：3B 代理 RM 容量小于 8B 策略模型（Gao et al. 2023 显示小 RM 过拟合拐点极早），PPO 突破安全 KL 预算后开始钻 RM 漏洞；同时人类/AI 偏好数据普遍自带“长回复高分”偏差（Dubois+ 2023 / Singhal+ 2024），诱导策略注水刷分。
   - **修复**：(a) 增大 KL 惩罚系数 $\beta$ 并按 $\mathbb{D}_{\text{KL}} \le 15$ 设早停；(b) 将代理 RM 扩容至 $\ge 8\text{B}$ 或使用集成 RM；(c) 采用长度解耦奖励头（如 Odin）或在 DPO 路线改用 **DPO-norm** / **SimPO**。

2. **异常 B：未知事实 SFT 行为克隆 + 众包对自信语气的盲区**
   - **根因**：SFT 阶段混入了超出 8B 基座知识图谱的带引用长尾样本（Schulman 2023 / Gekhman 2023），教会模型盲目模仿引用格式；且众包在 `Assertiveness++` 语气下会额外漏检 **`-22.3%`** 事实错误（Hosking et al. 2024），导致 RM 系统性奖赏“笃定胡说”。
   - **修复**：(a) 过滤超出基座知识边界的 SFT 强引用样本，混入类似 Tülu 3 `CoCoNot` 的不确定性拒答数据；(b) 偏好标注引入检索核查辅助或专家标注，或接入可验证真实性惩罚。

3. **异常 C：RLHF 模式坍塌与概率校准失真**
   - **根因**：KL 约束标量奖励最大化把概率质量压缩到极窄高分模式（熵向零坍缩），使模型丧失预训练期的自然概率校准（ECE 从 `0.007` 级恶化至 `0.074` 级）。
   - **修复**：(a) 推理期对 Logits 做**温度缩放**（如 $T \approx 2.0\text{–}2.5$）拉回对角校准曲线；(b) 训练期在 PPO 目标中启用预训练梯度混合（**PPO-ptx**, $\gamma > 0$）或增大熵奖励系数。

{% enddetails %}
