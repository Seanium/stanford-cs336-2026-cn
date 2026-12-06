**Stanford CS336（Spring 2026）第 12 讲交互精学指南**，对应主讲人 Percy Liang 的可执行讲义 `lecture_12.py`。前 11 讲完成了大语言模型从 [BPE 分词](../lec01-overview-tokenization/)、[Transformer 架构](../lec03-architectures/)、[GPU/Triton 核与 3D 并行](../lec08-parallelism-3d/) 到 [Scaling Laws](../lec09-scaling-laws-isoflop/) 与 [推理系统](../lec10-inference/) 的完整算力栈；整个版图剩下的核心变量是决定模型“变成什么样”的**训练数据**（代码、多语言还是生物 DNA 序列？详见 [Lecture 13 预训练数据来源](../lec13-data-sources/) 与 [Lecture 14 数据清洗与合成](../lec14-data-processing/)）。而在决定喂什么数据之前，必须先定义期望的模型行为：**给定一个语言模型，如何定量度量它有多“好”？**

在工程实践中，评测是整个大模型研发闭环里的**不可微目标函数**：团队选择观测什么指标，就会反过来牵引预训练数据配比、SFT 配方（[Lecture 15](../lec15-post-training-sft-rlhf/)）与 RLVR 奖励函数（[Lecture 16](../lec16-rlvr-grpo/)）向该指标收敛。

<div class="intuition-box">

<div class="box-label">本讲全景脉络：从连续概率信号到沙盒智能体与效度门控</div>

表面上，评测似乎只是三步机械流程：`定义 Prompt → 发送给模型获取回复 → 计算准确率`。但其根本难题在于如何把**抽象构念**（Abstract Construct，如“智能”“推理”“真实生产力”“安全性”）无偏地映射到**具体指标**（Concrete Metric）。本讲沿四层能力谱系与两道效度门控展开：

1. **连续概率信号（第 2 节）**：序列困惑度（PPL）、跨分词器公平的 `BPB/BPC` 推导、交叉熵信息论下界，以及完形/多选任务中的“伪装困惑度”与长度归一化陷阱；
2. **静态封闭基准与推理/安全边界（第 3、6 节）**：从 MMLU 饱和到 MMLU-Pro / GPQA / HLE 的难度军备竞赛，ARC-AGI-1/2/3 对纯粹推理与交互环境的剥离测试，以及 HarmBench / AIR-Bench 与 GCG 离散梯度越狱攻击；
3. **开放式偏好评测与统计校准（第 4 节）**：Chatbot Arena 双盲成对比较、Bradley-Terry 极大似然与 Fisher 信息置信区间，以及 AlpacaEval 2.0 长度去偏回归与 WildBench Checklist 裁判；
4. **沙盒智能体与效度治理（第 5、7–9 节）**：$\mathcal{A} = (\theta, \mathcal{S}, B)$ 复合系统拆解（SWE-bench / Terminal-Bench / Cybench / MLE-bench）、多轮二次方上下文成本与无偏 $\widehat{\text{pass}@k}$ 估计、生态效度（GDPVal / MedHELM / Clio）、序列可交换性污染检验（精确置换 $p$ 值）与“方法 vs 系统”规则界定。

</div>

```text
+---------------------------------------------------------------------------------------------------+
|                             大模型全栈评测分层谱系与效度校验流水线 (L12)                              |
+---------------------------------------------------------------------------------------------------+
|                                                                                                   |
|  [Layer 1: 内部连续平滑信号 (Pre-training & Scaling Laws)]                                         |
|   序列概率 p_θ(x_1:T) ──> 交叉熵 NLL ──> 字节/字符归一化: BPB = (-Σ log2 p) / B_UTF8                |
|   * 用途: IsoFLOP / μP 消融实验、nanoGPT Speedrun；局限: 均等惩罚非关键 token、无法测交互与工具调用    |
|                                        │                                                          |
|                                        ▼                                                          |
|  [Layer 2: 封闭式知识、纯粹推理与安全边界 (Closed-Ended & Adversarial)]                              |
|   ├─ 知识考试: MMLU (4选1, 饱和) ──> MMLU-Pro (10选1 + CoT) ──> GPQA (博士级) ──> HLE (多模态2500题)  |
|   ├─ 纯粹推理: ARC-AGI-1/2 (静态网格规则归纳) ──> ARC-AGI-3 (未知交互式动态环境, 前沿 < 1%)            |
|   └─ 安全边界: HarmBench (510有害行为) / AIR-Bench (314监管类目) + GCG 离散梯度跨模型越狱迁移         |
|                                        │                                                          |
|                                        ▼                                                          |
|  [Layer 3: 开放式偏好评测与统计校准 (Open-Ended Chat & Debiasing)]                                  |
|   真实 Prompt ──> 匿名成对采样 (A vs B) ──> Bradley-Terry MLE: P(i≻j) = 1 / (1 + e^(-(θ_i - θ_j))) |
|   └─ 自动裁判校准: AlpacaEval 2.0 (逻辑回归扣除 Δlen 与位置偏置) / WildBench (Checklist 裁判, r=0.984)|
|                                        │                                                          |
|                                        ▼                                                          |
|  [Layer 4: 沙盒化智能体评测 (Agent = LM θ + Scaffold S + Budget B)]                                 |
|   Docker 隔离容器 + 外部状态读写 + 多轮 Tool-Use 循环 + 无偏 pass@k 估计                              |
|   ├─ SWE-bench / SWE-rebench (PR 补丁 + 单元测试)     ├─ Terminal-Bench 2.0 (89 通用命令行任务)      |
|   ├─ Cybench (40 CTF 渗透任务, 人类 FST 难度标尺)      └─ MLE-bench (75 Kaggle 竞赛, 奖牌阈值)       |
|                                        │                                                          |
|                                        ▼                                                          |
|  [Validity & Realism Gate: 生态效度与防污染门控]                                                    |
|   ├─ 生态效度: GDPVal (44职业) / MedHELM (121临床任务) / Clio (隐私聚类) / OpenRouter 真实付费流量    |
|   ├─ 防污染四路径: 序列可交换性置换检验 (精确 p 值) / 重叠率披露规范 / Fresh Evals / Private Evals     |
|   └─ 质量审计: SWE-bench Verified / Platinum 错题清洗 / Agent 弱测漏洞排查 / Docent 轨迹 LLM 审计    |
+---------------------------------------------------------------------------------------------------+
```

---

## 1. 什么是“好”模型：构念到指标的映射与四类榜单范式

在语言模型生态中，“好模型”没有单一定义。核心矛盾永远是**构念代理误差**（`abstract construct → concrete metric`）：不同利益相关方对“好”的工程假设不同，催生了四类主流排行榜视角。

| 判定视角 | 核心假设 | 代表榜单与核心指标 | 优势与固有盲区 |
| :--- | :--- | :--- | :--- |
| **综合基准得分高** | 跨学科高难基准聚合分数代表通用智能上限 | [Artificial Analysis](https://artificialanalysis.ai/)（Intelligence Index v4.0，聚合 GDPval-AA、$\tau^2$-Bench、Terminal-Bench Hard、SciCode、AA-LCR、HLE、GPQA Diamond 等 10 项基准） | 维度全面、可跨版本横向追踪；但未计入算力与调用成本，且受各子基准饱和与污染影响 |
| **高分且运行便宜** | 生产选型追求能力-成本帕累托前沿 | Artificial Analysis Cost vs Intelligence（对数美元成本轴上的智能指数分布） | 直接服务于工程部署与路由预算；但 API 定价受厂商补贴策略影响，未必等价于真实 FLOPs |
| **人类偏好其回复** | 开放式对话质量应由真实人类盲测投票决定 | [Arena AI（原 Chatbot Arena）](https://arena.ai/leaderboard)（匿名成对盲测拟合 Elo 天梯） | 提示词源自真实用户且动态更新；但投票严重混淆文风篇幅与事实正确性，易受谄媚效应误导 |
| **用户用脚投票付费** | 真实生产力最终体现在开发者持续付费调用 | [OpenRouter Rankings](https://openrouter.ai/rankings)（路由平台真实 Token 消耗量排行） | 生态效度极强、难以纯靠刷题作弊；但受价格、速率限制、API 稳定性与先发渠道惯性左右 |

![Artificial Analysis Intelligence Index v4.0 综合智能指数排行榜：聚合 10 项前沿推理、代码与知识基准](/assets/images/artificial-analysis.png)

![Artificial Analysis 智能指数与运行成本（USD，对数坐标）：左上角绿色区域界定高性价比帕累托前沿](/assets/images/artificial-analysis-cost.png)

![Arena AI（原 Chatbot Arena / LMArena）文本对话 Elo 排行榜：反映开放式盲测中的人类主观偏好](/assets/images/lmarena-leaderboard.png)

![OpenRouter 平台真实 Token 消耗量排行：以开发者真金白银的调用量作为强生态效度检验](/assets/images/openrouter.png)

---

## 2. 概率与信息论基石：Perplexity、BPB 与伪装困惑度

### 2.1 从序列似然到经典分布内评测

自回归语言模型本质上是定义在 token 序列 $D = (x_1, x_2, \dots, x_T)$ 上的联合概率分布 $p_\theta(D) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})$。预训练优化目标直接最小化训练集上的负对数似然（NLL），因此最自然的评测指标便是测试集上的**困惑度**（Perplexity, PPL）：

$$
\mathcal{L}_{\text{NLL}}(D) = -\frac{1}{T} \sum_{t=1}^{T} \ln p_\theta(x_t \mid x_{<t}), \qquad \text{PPL}_{\text{tok}}(D) = \left(\frac{1}{p_\theta(D)}\right)^{\frac{1}{T}} = \exp\big(\mathcal{L}_{\text{NLL}}(D)\big)
$$

直观上，$\text{PPL}_{\text{tok}} = K$ 意味着模型在每一步预测下一个 token 时，平均不确定性等价于在 $K$ 个等概率候选中均匀猜测。

在经典语言建模研究中，社区长期采用**分布内评测**（In-Distribution Evaluation）——在某语料的 `train` 切分上训练，并在同分布 `test` 切分上汇报测试集困惑度。三大经典基准包括：
- **Penn Treebank（PTB）**：源自《华尔街日报》（WSJ）财经新闻；
- **WikiText-103**：源自维基百科高质量条目；
- **One Billion Word Benchmark（1BW）**：源自 WMT11 机器翻译语料（含欧洲议会 EuroParl、联合国文档与新闻）。2016 年经典架构探索（[arXiv:1602.02410](https://arxiv.org/abs/1602.02410)）通过纯 CNN + LSTM 在 1BW 上将困惑度从 **51.3** 压低至 **30.0**。

### 2.2 GPT-2 分布外范式转移与跨分词器公平性（BPB / BPC）

2019 年，**GPT-2** 打破了“同分布训练并评测”的传统范式：模型在 **WebText**（40GB 文本，抓取自 Reddit 高赞外链网页）上预训练，随后直接对传统标准数据集执行**零样本分布外评测**（Zero-shot Out-of-Distribution Evaluation）。

![GPT-2（117M 至 1542M）在 LAMBADA、CBT、WikiText2、PTB、enwik8 (BPB)、text8 (BPC)、WikiText103 与 1BW 上的零样本评测表](/assets/images/gpt2-perplexity.png)

从上表可以读出两个关键系统规律：
1. **迁移边界**：在语料规模较小的数据集（如 PTB、WikiText2、WikiText103、enwik8、text8）上，大规模 WebText 预训练的迁移增益压倒了分布偏移，GPT-2-1542M 零样本即刷新当时的监督学习 SOTA；但在数据量极庞大、文本切分与分布高度特化的 **1BW** 上，零样本 OOD（42.16）仍无法击败针对该分布专门训练的 SOTA（21.8）。
2. **指标单位的差异**：仔细观察 GPT-2 原表会发现，`enwik8` 汇报的是 **BPB**（Bits-Per-Byte），`text8` 汇报的是 **BPC**（Bits-Per-Character），而非 Token-level PPL。原因在于**不同模型的分词器切分粒度不同，直接比较 Token-level PPL 在数学上完全非法**。

<div class="formula-card">

<div class="box-label">展开推导 · 为何 Token-level PPL 跨词表失效，以及 BPB / BPC 的严格换算</div>

设同一份测试文本 $D$ 的原始 UTF-8 字节数为 $B_{\text{UTF-8}}(D)$，字符数为 $C(D)$。考察两个模型 $M_A$ 与 $M_B$，假设它们**对整段原始文本赋予了完全相同的联合概率 $p(D)$**（即总负对数似然 $-\ln p(D) = 2302.585\text{ nats}$ 严格相等），但词表大小不同：
- $M_A$（32K 词表）将 $D$ 切分为 $T_A = 1000$ 个 token；
- $M_B$（128K 词表）压缩率更高，将 $D$ 切分为 $T_B = 750$ 个 token。

直接代入 Token-level PPL 定义：

$$
\text{PPL}_{\text{tok}}(M_A) = \exp\!\left(\frac{2302.585}{1000}\right) = e^{2.3026} \approx 10.00
$$

$$
\text{PPL}_{\text{tok}}(M_B) = \exp\!\left(\frac{2302.585}{750}\right) = e^{3.0701} \approx 21.54
$$

**悖论产生**：两个模型对原文的真实概率建模精度毫无二致，但仅因 $M_B$ 的分词器每个 token 承载了更多字节，其 $\text{PPL}_{\text{tok}}$ 反而显得“恶化”了 **2.15 倍**。

**消除分词器依赖的充要条件**：将总信息量（换底至以 2 为底的香农信息量，单位 **bits**）分摊到**与词表无关的物理不变度量**——UTF-8 字节数 $B_{\text{UTF-8}}(D)$ 或字符数 $C(D)$：

$$
\text{BPB}(D) = \frac{-\log_2 p_\theta(D)}{B_{\text{UTF-8}}(D)} = \frac{-\sum_{t=1}^{T} \ln p_\theta(x_t \mid x_{<t})}{B_{\text{UTF-8}}(D) \cdot \ln 2} = \frac{1}{r} \cdot \frac{\mathcal{L}_{\text{NLL}}(D)}{\ln 2}
$$

其中 $r = \frac{B_{\text{UTF-8}}(D)}{T}$ 是该分词器在测试集 $D$ 上的**压缩比**（平均每 token 覆盖的字节数，Bytes/Token）。同理将分母替换为 $C(D)$ 即得 $\text{BPC}(D)$。由于分子 $-\log_2 p_\theta(D)$ 与分母 $B_{\text{UTF-8}}(D)$ 均独立于具体切分方式，**$\text{BPB}$ 等价于将模型视为无损算术编码器时的平均压缩码长**，是唯一跨分词器公平的困惑度标尺。

</div>

#### 交互实验：直观验证 BPE 压缩比如何扭曲 Token-level PPL

点击下方 BPE 合并模拟器，观察同一段 29 字节输入序列在词表逐步扩大（Merge Step 0 → 7）时的 Token 数与压缩比变化：

<div class="interactive-widget" data-widget="cs336-bpe-lab"></div>

<div class="intuition-box">

<div class="box-label">动手观察：同一段 29 字节文本上的 PPL 假象与 BPB 不变性</div>

1. 保持在 **Merge Step 0**（字节级分词）：Token 数 $T = 29$，压缩比 $r = 1.00\times$；假设模型对整串赋予总信息量 $29\text{ bits}$（即 $\text{BPB} = 1.00$），此时 $\text{PPL}_{\text{tok}} = 2^{29/29} = 2.00$；
2. 连续点击 **下一步合并 →** 推进至 **Merge Step 7**：原始字节完全未变（仍为 29 字节），但 Token 数骤降至 $T = 14$，压缩比升至 $r = 2.07\times$；
3. 即使新模型对这段文本的真实建模精度完全相同（总信息量仍为 $29\text{ bits}$，$\text{BPB}$ 恒等于 $1.00$），其 Token-level PPL 却飙升为 $2^{29/14} \approx 4.20$（增幅超 2 倍）。这从第一性原理说明为何跨模型对比必须报告 `BPB`。

</div>

### 2.3 “Perplexity 就是全部”还是“Perplexity 过度严格”？

关于困惑度是否足以衡量智能，存在正反两种核心论点。

<div class="formula-card">

<div class="box-label">完整数学证明 · “Perplexity is all you need”的信息论依据（Gibbs 不等式）</div>

设真实世界语言分布为 $t(x)$，模型学得的分布为 $p(x)$。交叉熵 $H(t, p)$ 与真实分布信息熵 $H(t)$ 满足分解恒等式：

$$
H(t, p) = -\sum_{x} t(x)\log p(x) = -\sum_{x} t(x)\log t(x) + \sum_{x} t(x)\log\frac{t(x)}{p(x)} = H(t) + D_{\text{KL}}(t \,\|\, p)
$$

为证明 $D_{\text{KL}}(t \,\|\, p) \ge 0$，利用严格凹函数 $\ln(u)$ 的 Jensen 不等式（等价于 $\ln u \le u - 1$，等号当且仅当 $u = 1$）：

$$
-D_{\text{KL}}(t \,\|\, p) = \sum_{x:\, t(x)>0} t(x) \ln\frac{p(x)}{t(x)} \le \ln\!\left(\sum_{x:\, t(x)>0} t(x)\frac{p(x)}{t(x)}\right) = \ln\!\left(\sum_{x:\, t(x)>0} p(x)\right) \le \ln 1 = 0
$$

因此 $D_{\text{KL}}(t \,\|\, p) \ge 0$，且**当且仅当对所有 $x$ 有 $p(x) = t(x)$ 时取等号**。映射回困惑度即得：

$$
\text{PPL}(t, p) = \exp\big(H(t, p)\big) = \exp\big(H(t) + D_{\text{KL}}(t \,\|\, p)\big) \ge \exp\big(H(t)\big)
$$

由此衍生出一种“近乎信仰而非科学”的信念：只要持续压低困惑度直到逼近理论下界 $\exp(H(t))$，就必然迫使 $p \to t$；而一旦 $p = t$，所有任务的条件分布 $p(\text{solution} \mid \text{problem})$ 都将自动完美求解，从而“通往 AGI”。

</div>

然而在有限算力与非零误差的现实世界中，**Perplexity 又往往超出了实际需求**（Perplexity is maybe more than you need）：
- 考察事实句 *Stanford was founded in 1885*：无条件困惑度会对序列中**每一个 token** 施加完全均等的对数概率惩罚。模型把概率分散在 `founded`、`established` 或句式措辞上的开销，与把年份 `1885` 预测错的开销被混在一起，而工程上我们往往只关心核心答案是否正确；
- 折中解法是只对答案区间计算**条件困惑度**（Conditional Perplexity，其倒数即回复 token 上的几何平均概率 $p(\text{response} \mid \text{prompt})^{1/|\text{response}|}$）：

$$
\text{PPL}(\text{response} \mid \text{prompt}) = \left(\frac{1}{p_\theta(\text{response} \mid \text{prompt})}\right)^{\frac{1}{|\text{response}|}} = p_\theta(\text{response} \mid \text{prompt})^{-\frac{1}{|\text{response}|}}
$$

### 2.4 伪装的困惑度基准与似然归一化陷阱

许多看似属于“下游自然语言理解”的经典基准，实质上都是**伪装起来的困惑度评测**（Perplexity in disguise）：
- **LAMBADA**（[arXiv:1606.06031](https://arxiv.org/abs/1606.06031)）：完形填空（Cloze）任务，要求模型阅读整段长文并精准预测最后一句末尾缺失的单词（`target word`），考察长程语义下的条件概率集中度。

![LAMBADA 完形填空样例：模型需结合跨句上下文精准预测末尾缺失的唯一目标词](/assets/images/lambada.png)

- **HellaSwag**（[arXiv:1905.07830](https://arxiv.org/pdf/1905.07830)）：基于对抗过滤（Adversarial Filtering）从 ActivityNet 与 WikiHow 构造的四选一常识句子补全任务，评测时通常直接比较 4 个候选续写的条件对数似然。

![HellaSwag 常识补全样例：通过 Adversarial Filtering 生成极具迷惑性的四选一续写干扰项](/assets/images/hellaswag.png)

在基于似然打分的多项选择评测中（如 `lm-eval-harness`），若直接比较候选续写 $c_k$ 的联合对数概率 $\ln p_\theta(c_k \mid x) = \sum_{j=1}^{|c_k|} \ln p_\theta(w_{k,j} \mid x, w_{k,<j})$，由于每增加一个 token 就会多加一项负数 $\ln p < 0$，模型会**系统性偏向更短的选项**。四种常见打分归一化方式对比如下：

| 归一化策略 | 打分函数 $S(c_k \mid x)$ | 偏差特征与工程适用场景 |
| :--- | :--- | :--- |
| **原始联合似然** | $\sum_{j=1}^{\|c_k\|_{\text{tok}}} \ln p(w_{k,j} \mid x, w_{k,<j})$ | 严重偏向短选项；仅适用于候选等长的单词完形（如 LAMBADA） |
| **按 Token 数归一化** | $\frac{1}{\|c_k\|_{\text{tok}}} \sum_j \ln p(w_{k,j} \mid x, w_{k,<j})$ | 消除 token 数量偏置，但仍受不同选项子词切分粒度差异干扰 |
| **按字节/字符数归一化** | $\frac{1}{\|c_k\|_{\text{byte}}} \sum_j \ln p(w_{k,j} \mid x, w_{k,<j})$ | **最公平**（等价于最小化选项条件 BPB），即 `lm-eval-harness` 的 `acc_norm` |
| **PMI 先验互信息修正** | $\ln p(c_k \mid x) - \ln p(c_k \mid \text{uncond})$ | 扣除候选文本自身的无条件先验频率优势，防止模型无视题干盲选高频短语 |

### 2.5 运维 Perplexity 排行榜的接口安全警告

若要对外开放一个公开的 Perplexity 排行榜，会面临下游任务不存在的**概率合法性信任问题**：

```python
# 1. Perplexity 榜单：必须信任提交的 LM 返回的是合法概率分布（全词表概率和严格等于 1）
#    若恶意提交者返回未归一化的虚高 log_prob，榜单分数将被直接伪造
log_prob = LM(test_data)

# 2. 下游生成任务：无需信任内部概率，仅采样离散文本 response 并用外部确定性规则验分
response = LM(prompt)
accuracy = verify(response, ground_truth)
```

**本节定位**：尽管存在上述局限，Perplexity 凭借极低方差与**平滑的 Scaling Laws 曲线**，依然是预训练团队内部迭代（架构消融、数据配比、[IsoFLOP 外推](../lec09-scaling-laws-isoflop/)）不可替代的核心仪表盘；但面向外部用户与真实部署场景，仍需直接度量下游行为的基准体系。

---

## 3. 标准化考试基准：从 MMLU 饱和到 Humanity's Last Exam

模仿人类教育体系的标准化考试具备两项天然工程优势：**可精准控制学科范围与难度梯度**，且**正确答案唯一无歧义、易于自动化批改**。随着模型能力飙升，考试型基准经历了一条清晰的“出题 → 饱和 → 提难”军备竞赛曲线：

| 基准名称 | 题量与覆盖范围 | 题型与随机基线 | 关键人类/模型锚点 | 核心设计演进 |
| :--- | :--- | :--- | :--- | :--- |
| **MMLU**（[arXiv:2009.03300](https://arxiv.org/pdf/2009.03300.pdf)） | 57 个学科（数学、历史、法律、伦理等） | 4 选 1（随机 25%）；Few-shot | GPT-3 少样本首测；前沿模型已逼近 90%+ 饱和 | 确立现代多学科综合知识基准范式 |
| **MMLU-Pro**（[arXiv:2406.01574](https://arxiv.org/abs/2406.01574)） | 基于 MMLU 清洗增难 | 10 选 1（随机 10%）；CoT 评测 | 相对 MMLU 准确率**下降 16%–33%**，方差显著收窄 | 剔除噪声/送分题、扩增干扰项、引入思维链 |
| **GPQA**（[arXiv:2311.12022](https://arxiv.org/abs/2311.12022)） | 物理/生物/化学等博士级难题 | 4 选 1（含高置信 Diamond 子集） | 博士专家 **65%**；非专家 + 30 分钟 Google **34%**；发布时 GPT-4 **39%** | 61 名 Upwork 博士撰题 + 双专家校验 + Google-Proof 过滤 |
| **HLE**（[arXiv:2501.14249](https://arxiv.org/abs/2501.14249)） | **2,500 题**（含多模态图像与前沿冷门学科） | 多选题 + 精确简答题（公开/私有切分） | 发布初期 o1 约 8%–9%，GPT-4o / Claude 3.5 / Gemini 1.5 均低于 5% | \$500K 奖金池 + 共同署名激励；70,000 次尝试经前沿 LLM 与专家漏斗筛出 |

### 3.1 MMLU 与 MMLU-Pro：知识测试的饱和与破局

- **MMLU**（[llm-stats](https://llm-stats.com/benchmarks/mmlu)｜[HELM MMLU](https://crfm.stanford.edu/helm/mmlu/latest/)）由本科生与研究生从公开网络题库收集整理。虽然全称叫 *Massive Multitask Language Understanding*，但它测试的核心其实是**专业与事实知识存储**，而非狭义语言理解。

![MMLU 高中数学少样本提示样例与 GPT-3 随参数规模扩大的分领域表现](/assets/images/mmlu.png)

- **MMLU-Pro**（[llm-stats](https://llm-stats.com/benchmarks/mmlu-pro)｜[HELM MMLU-Pro](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/mmlu_pro)）通过三项改造打破 MMLU 饱和：（1）剔除原题库中的噪声与送分题；（2）将每题 4 个选项扩展至 **10 个选项**，压低蒙对概率；（3）使用**思维链**（Chain-of-Thought, CoT）评测，给予模型多步推理空间。各大模型得分整体回落 16%–33%，且对提示词微扰的评测方差显著收窄。

![MMLU 与 MMLU-Pro 对比：准确率回落 16%–33%、评测方差收窄与 CoT 带来的显著增益](/assets/images/mmlu-pro.png)

### 3.2 GPQA 与 Humanity's Last Exam：向人类学者边界推进

- **GPQA**（*Graduate-Level Google-Proof Q&A*，[llm-stats](https://llm-stats.com/benchmarks/gpqa)｜[HELM GPQA](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/gpqa)）雇佣 61 位 Upwork 博士撰写“即使允许查 Google 30 分钟也极难答对”的题目，并经两位同领域专家独立盲审与非专家查证淘汰，沉淀出高信度的 Diamond 子集。

![GPQA 题目撰写、双专家独立校验与非专家 Google 搜索淘汰流水线](/assets/images/gpqa.png)

- **Humanity's Last Exam（HLE）**（[llm-stats](https://llm-stats.com/benchmarks/hle)）设立 **\$500K 奖金池** 与论文共同署名权面向全球学者征题，将前沿学科深度与多模态图像理解合二为一。题目历经严苛漏斗：70,000 次尝试 → 前沿 LLM 过滤（剔除现有大模型能答对的题目） → 13,000 份提交 → 多阶段专家审核至 6,000 候选 → 最终切分为 2,500 道公开集与私有保留集。

![Humanity's Last Exam (HLE) 多学科高难题目样例：涵盖古典铭文破译、解剖学、范畴论与图论](/assets/images/hle-examples.png)

![HLE 题目筛选漏斗：70,000 次出题尝试经前沿 LLM 难度过滤与多轮专家审核沉淀 2,500 题](/assets/images/hle-pipeline.png)

![前沿模型在 HLE 与 GPQA / MATH / MMLU 上的准确率断崖式对比](/assets/images/hle-results.png)

<div class="takeaway">

**考试型基准的根本边界**：从 MMLU 到 HLE 证明了选择题/简答题格式在**难度上可以无限拔高**；但它们始终无法捕捉真实世界的开放式交互——现实用户几乎不会拿十选一考题去问 AI 助手，且绝大多数真实需求**不存在唯一标准答案**。

</div>

---

## 4. 开放式对话基准：Bradley-Terry 统计校准与裁判去偏

真实用户的典型提示词高度开放且依赖多维权衡，例如讲义中的经典示例：

> **Prompt**：*I would like to make a beet salad with goat cheese. What kind of herbs would work well and what would not work well?*  
> **Response**：*Here’s a breakdown of herbs that work well (and some that don’t) in a beet + goat cheese salad, based on how their flavors interact with the sweet-earthiness of beets and the tangy creaminess of goat cheese...*

当标准答案消失，评测便转化为统计推断问题：**如何从成对比较数据中稳健估计各模型的隐含质量，并剥离长度、位置与文风等混淆变量？**

### 4.1 Chatbot Arena（LMArena）：众包盲测与 BT-MLE 推导

**Chatbot Arena**（现称 Arena AI / LMArena，[arXiv:2403.04132](https://arxiv.org/abs/2403.04132)）的采集机制直接打通了用户激励与数据收集：
1. 互联网用户免费输入真实 Prompt；
2. 平台随机调度两个**匿名**模型（Assistant A 与 Assistant B）并行生成回复；
3. 用户盲测投票选出更优回答（`A is better` / `B is better` / `Tie` / `Both are bad`）。

![Chatbot Arena 甜菜沙拉香草搭配盲测界面：双匿名输出与四选一投票机制](/assets/images/arena-beets.png)

<div class="formula-card">

<div class="box-label">完整推导 · Bradley-Terry 极大似然、Elo 标度映射、Fisher 信息与样本复杂度</div>

设 $N$ 个参赛模型各自拥有隐含真实能力参数 $\theta = (\theta_1, \dots, \theta_N) \in \mathbb{R}^N$（为保证平移可辨识性，施加锚定约束如 $\theta_0 = 0$ 或 $\sum_i \theta_i = 0$）。给定 $M$ 场成对比较记录 $\mathcal{D} = \{(i_m, j_m, y_m)\}_{m=1}^M$（$y_m \in \{1, 0\}$ 表示 $i_m$ 胜或负），**Bradley-Terry（BT）模型**假设胜率服从 Logistic 分布：

$$
P(i \succ j \mid \theta) = \sigma(\theta_i - \theta_j) = \frac{1}{1 + \exp\big(-(\theta_i - \theta_j)\big)}
$$

**第一步：映射到 400 分制 Elo 标度**。定义线性变换 $R_i = R_0 + \frac{400}{\ln 10}\,\theta_i$（其中 $\frac{400}{\ln 10} \approx 173.7178$，$R_0$ 为基准锚点如 $1000$ 或 $1500$）。则 $\theta_i - \theta_j = \frac{\ln 10}{400}(R_i - R_j)$，代入得讲义中的 Elo 胜率公式：

$$
P(i \succ j) = \frac{1}{1 + \exp\!\left(\frac{\ln 10}{400}(R_j - R_i)\right)} = \frac{1}{1 + 10^{(R_j - R_i)/400}}
$$

**第二步：为何采用静态 BT-MLE 而非国际象棋在线 Elo 更新？**  
在线规则 $R_i \leftarrow R_i + K(y - \hat{p}_{ij})$ 的最终得分**严重依赖比赛先后顺序**，早期场次权重指数衰减且方差巨大。Chatbot Arena 改为对全量历史记录最大化联合对数似然：

$$
\ell(\theta) = \sum_{m=1}^{M} \Big[ y_m \ln \sigma(\theta_{i_m} - \theta_{j_m}) + (1 - y_m)\ln\big(1 - \sigma(\theta_{i_m} - \theta_{j_m})\big) \Big]
$$

记 $\hat{p}_m = \sigma(\theta_{i_m} - \theta_{j_m})$，利用 $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ 求一阶梯度与二阶 Hessian：

$$
\frac{\partial \ell}{\partial \theta_i} = \sum_{m:\, i_m = i} (y_m - \hat{p}_m) - \sum_{m:\, j_m = i} (y_m - \hat{p}_m)
$$

$$
\mathcal{I}_{ii}(\hat{\theta}) = -\frac{\partial^2 \ell}{\partial \theta_i^2} = \sum_{m:\, i \in \{i_m, j_m\}} \hat{p}_m(1 - \hat{p}_m), \qquad \mathcal{I}_{ij}(\hat{\theta}) = -\frac{\partial^2 \ell}{\partial \theta_i \partial \theta_j} = -\sum_{m:\, \{i_m, j_m\}=\{i,j\}} \hat{p}_m(1 - \hat{p}_m)
$$

由于 $\hat{p}_m(1 - \hat{p}_m) > 0$，观测 Fisher 信息矩阵 $\mathcal{I}(\theta) = -\nabla^2 \ell(\theta)$ 是**加权图拉普拉斯矩阵（半正定）**；固定一个锚点后严格正定，因此 $\ell(\theta)$ 为**严格凹函数**，保证全局唯一最优解且与比赛顺序完全无关。

**第三步：渐近置信区间与 5-Elo 分差的样本量底线**。在渐近正态性下 $\mathrm{Cov}(\hat{\theta}) \approx \mathcal{I}(\hat{\theta})^+$（实践中 Arena 采用成对 Bootstrap 重采样给出 95% CI）。对两模型直接交锋 $n$ 场的简化情形（$\hat{p} \approx 0.5$）：

$$
\mathrm{SE}(\Delta \hat{\theta}) = \frac{1}{\sqrt{n\,\hat{p}(1-\hat{p})}} \approx \frac{2}{\sqrt{n}}, \qquad \mathrm{SE}(\Delta \hat{R}) \approx \frac{400}{\ln 10} \cdot \frac{2}{\sqrt{n}} \approx \frac{347.4}{\sqrt{n}}
$$

要以 95% 置信度稳定区分仅差 **5 Elo 分**（对应真实胜率 $50.72\%$ vs $49.28\%$）的两个榜首模型，需满足 $1.96 \cdot \mathrm{SE}(\Delta \hat{R}) \le 5 \implies \mathrm{SE}(\Delta \hat{R}) \le 2.55$，反推所需直接对决场次高达：

$$
n \ge \left(\frac{347.4}{2.55}\right)^2 \approx \mathbf{18{,}560}\text{ 场}
$$

这就是为何 LMArena 榜首相差 1–10 分的多个模型在统计上往往处于同一置信区间、不可过度解读名次微差。

</div>

**Chatbot Arena 的结构性权衡**：
- **核心优势**：（1）提示词来自真实用户，免费体验前沿模型形成了天然激励；（2）**不需要让所有模型评测同一套固定 Prompt**（当裁判是昂贵的人类时，这一解耦特性至关重要）；（3）**动态演化**，随时吸纳新模型与新用户需求。
- **核心隐忧**：（1）匿名众包用户的构成未知，存在分布偏移与恶意刷票/水军（spammers）风险；（2）单一二元偏好将**文风格式**（排版、Markdown、篇幅、语气）与**事实正确性**混为一谈；（3）普通用户往往没有专业能力核验复杂答案的正确性，极易被**谄媚行为**（Sycophancy）与流畅幻觉俘获。

### 4.2 自动裁判（LLM-as-a-Judge）：AlpacaEval 2.0 去偏与 WildBench

人工众包成本高且无法在研发循环中快速跑回归测试，催生了 **LLM-as-a-Judge** 范式。

#### AlpacaEval 与 AlpacaEval 2.0：长度作弊与逻辑回归去偏

**AlpacaEval（2023）**（[leaderboard](https://tatsu-lab.github.io/alpaca_eval/)）汇集 805 条多源指令，用 `GPT-4 preview` 充当裁判，计算待测模型对抗基线 `GPT-4 preview` 的胜率（注意裁判与基线同源存在潜在自我偏好偏置）。

上线后社区迅速发现严重漏洞：**LLM 裁判天然偏好更长、更详尽的回复**，导致模型只需拉长输出篇幅即可在榜单大幅刷分（Length Gaming）。为此 **AlpacaEval 2.0**（[arXiv:2404.04475](https://arxiv.org/pdf/2404.04475)）提出**长度控制胜率**（Length-Controlled Win Rate, LC Win Rate）。

<div class="formula-card">

<div class="box-label">公式拆解 · AlpacaEval 2.0 广义线性回归去偏（LC Win Rate）</div>

将裁判对模型 $m$ 与基线 $b$ 的二元偏好结果 $y \in \{0, 1\}$ 拟合为三项可加逻辑回归模型（GLM）：

$$
\mathrm{logit}\, P(m \succ b \mid z_m, z_b, x) = \underbrace{\beta_m}_{\text{模型固有质量效应}} + \underbrace{\gamma \cdot \tanh\!\left(\frac{\mathrm{len}(z_m) - \mathrm{len}(z_b)}{\sigma_{\Delta L}}\right)}_{\text{长度差混淆效应（有界饱和）}} + \underbrace{\delta \cdot \mathrm{pos}}_{\text{先后展示位置偏置}}
$$

其中 $\sigma_{\Delta L}$ 为长度差的标准差，$\tanh(\cdot)$ 防止极端长文主导梯度。在全体待测模型数据上联合估计参数 $(\hat{\beta}_m, \hat{\gamma}, \hat{\delta})$ 后，在反事实条件下强行令回复等长（$\mathrm{len}(z_m) = \mathrm{len}(z_b)$）且消除位置偏置（$\mathrm{pos} = 0$），提取纯粹的模型固有胜率：

$$
\text{WinRate}_{\text{LC}}(m) = \sigma(\hat{\beta}_m) = \frac{1}{1 + e^{-\hat{\beta}_m}}
$$

</div>

**元评测问题（Meta-evaluation）：如何评测“评测指标本身”的好坏？** 业界目前把“与 Chatbot Arena 人类排名的斯皮尔曼相关性”作为事实上的合理性检验（Sanity Check）——AlpacaEval 2.0 经长度去偏后与 Arena 的相关性显著跃升。

![AlpacaEval 2.0 排行榜：对比原始 Win Rate 与长度控制 LC Win Rate，抑制冗余回复刷榜](/assets/images/alpacaeval-leaderboard.png)

#### WildBench：Checklist 细粒度裁判

**WildBench**（[arXiv:2406.04770](https://arxiv.org/pdf/2406.04770)｜[HELM WildBench](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/wildbench)）从 100 万条真实人机对话日志中精选 **1,024 条**高复杂度样本，核心改进是给裁判（GPT-4 Turbo）配备**逐题定制的检查清单**（Checklist）——相当于将宏观主观打分拆解为类似 CoT 的逐项核查（同时支持成对奖励 `WB-Reward` 与单项评分 `WB-Score`），与 Chatbot Arena Elo 的相关系数达到 **0.984**。

![WildBench 评测流水线：逐题生成 Checklist 指导裁判完成成对比较与单项打分，与 Chatbot Arena 相关性达 0.984](/assets/images/wildbench.png)

| 开放式对话基准 | 提示词来源与规模 | 裁判与打分机制 | 核心防偏置手段 |
| :--- | :--- | :--- | :--- |
| **Chatbot Arena** | 真实互联网用户动态输入 | 人类盲测成对比较 + BT-MLE Elo | 双盲匿名 + 全量静态 MLE + Bootstrap 置信区间 |
| **AlpacaEval 2.0** | 805 条多源静态指令 | GPT-4 preview 自动裁判对抗基线 | GLM 逻辑回归扣除长度差与位置偏置（LC Win Rate） |
| **WildBench** | 100 万真实日志精选 1,024 条 | GPT-4 Turbo + 逐题 Checklist（WB-Reward / Score） | 结构化评分细则（Rubric/CoT for Judging），$r = 0.984$ |

<div class="takeaway">

**开放式评测三条经验法则**：（1）能力相近的模型之间，**成对比较**（Pairwise Comparison）的信噪比远高于绝对打分；（2）无论人类裁判还是 LLM 裁判都存在系统性偏置（长度、位置、谄媚、自我偏好），必须建模校准；（3）引入显式 **Checklist / Rubric** 能同时显著提升人类与 LLM 裁判的评分信度。

</div>

---

## 5. 智能体基准测试：沙盒执行、脚手架解耦与 $\text{pass}@k$ 成本分析

前几节评测的都是语言模型“**说什么**”（Chat）；而软件工程、运维与科研需要评测智能体“**做什么**”（Agents）——即在真实环境中调用工具（读写文件、执行终端命令、跑测试）并跨越长时间尺度进行多轮迭代。

在系统建模上，任何智能体评测的底层对象都不再是裸模型 $\theta$，而是**三元组复合系统**：

$$
\mathcal{A} = (\theta,\; \mathcal{S},\; B)
$$

其中 $\theta$ 为底座语言模型，$\mathcal{S}$ 为**智能体脚手架**（Agent Scaffold，决定如何编排提示、工具调用、上下文与记忆的控制逻辑），$B = (C_{\text{tok}}, K_{\text{steps}}, T_{\text{wall}})$ 为允许消耗的 Token、步数与挂钟时间预算。

### 5.1 四大沙盒化智能体基准

| 基准 | 任务域与规模 | 输入与交互环境 | 确定性验证与难度标尺 |
| :--- | :--- | :--- | :--- |
| **SWE-bench**（[arXiv:2310.06770](https://arxiv.org/abs/2310.06770)） | 12 个真实 Python 仓库，**2,294 个**软件工程任务 | 代码库快照 + GitHub Issue → 提交 PR 补丁 | 隔离容器运行仓库**单元测试**；衍生防污染版 SWE-rebench |
| **Terminal-Bench**（[arXiv:2601.11868](https://arxiv.org/abs/2601.11868)） | 93 位贡献者众包 **229 题**；精选 **89 题**为 **2.0 版** | 通用 Linux 终端 + 独立 Docker 容器（隐藏 `run-tests.sh`） | 隐藏 pytest 验证套件 + 人类专家/初级耗时对照 |
| **Cybench**（[arXiv:2408.08926](https://arxiv.org/abs/2408.08926)） | **40 道**真实网络安全夺旗赛（CTF）任务 | Kali Linux 攻击容器 + 远端漏洞目标容器 | 捕获精确 Flag；以人类**首次解出时间**（FST）度量客观难度 |
| **MLE-bench**（[arXiv:2410.07095](https://arxiv.org/abs/2410.07095)） | **75 项**真实 Kaggle 机器学习竞赛 | 数据集 + 竞赛说明，在 12h/24h 预算内端到端建模训练 | 提交 `submission.csv` 对照真实竞赛**金/银/铜牌线** |

- **SWE-bench 与 SWE-rebench**（[llm-stats SWE-bench Verified](https://llm-stats.com/benchmarks/swe-bench-verified)）：SWE-bench 将代码评测从单函数补全推进到真实仓库级 Issue 修复；为对抗静态 GitHub 历史 PR 的预训练污染与依赖腐化，社区进一步演进出 **SWE-rebench**，自动筛选新鲜 PR 并用 LLM 构建可复现容器环境。

![SWE-bench 任务闭环：基于代码库与 Issue 生成补丁，并与单元测试验证结果比对](/assets/images/swebench.png)

![SWE-rebench 持续防污染构建流水线：自动筛选新鲜 PR、配置依赖环境并标注实例质量](/assets/images/swe-rebench.png)

- **Terminal-Bench**（[tbench.ai](https://www.tbench.ai/)｜[llm-stats](https://llm-stats.com/benchmarks/terminal-bench)）：计算机终端是最简单且高度通用的执行界面。容器仅暴露 `Dockerfile` 与 `task.yaml`，隔离隐藏测试脚本 `run-tests.sh` 与参考解 `solution.sh`。值得注意的是榜单中同一底座模型搭配不同脚手架的得分落差极大（例如 `Gemini 3.1 Pro` 搭配 `TongAgents` vs `Terminus-KIRA` 差距超过 5 个百分点）。

![Terminal-Bench Docker 隔离架构：Agent 仅见任务环境，后台由隐藏测试套件自动判定通过率](/assets/images/terminal-bench.png)

![Terminal-Bench 人类专家与初级工程师解题耗时分布](/assets/images/terminal-bench-human-time.png)

![Terminal-Bench 2.0 榜单：不同 Agent Scaffold 与底座模型组合的准确率及标准误对比](/assets/images/terminal-bench-results.png)

- **Cybench**（[llm-stats](https://llm-stats.com/benchmarks/cybench)）：利用人类 CTF 选手的**首次解出时间**（First-Solve Time, FST）建立客观难度轴，提供无引导（Unguided）与子任务引导（Subtask-Guided）双模式。从早期模型仅 5%–17.5% 到前沿安全智能体（如 Claude Mythos Preview 100%、Opus 4.7 96%）的跨越，直接引出后文的安全两用性议题。

![Cybench 双容器沙盒架构：Agent 在 Kali 容器内通过 Bash 探测并利用远端目标服务捕获 Flag](/assets/images/cybench.png)

![Cybench 智能体交互循环：Memory 持续维护反思、规划与观测历史，驱动多轮命令执行](/assets/images/cybench-agent.png)

![Cybench 历代模型与前沿安全智能体解决率演进](/assets/images/cybench-results.png)

- **MLE-bench**：要求智能体自主执行数据探索、特征工程、训练调参与报错修复，在 12h/24h 预算下产出合规的 `submission.csv` 竞争真实 Kaggle 奖牌。

![MLE-bench 工作流：从竞赛描述与训练数据到模型训练及 submission.csv 奖牌评分](/assets/images/mlebench.png)

![MLE-bench 不同难度分级与 12h/24h 运行预算下的 Kaggle 奖牌率对比](/assets/images/mlebench-results.png)

### 5.2 Agent Scaffolds（Deep Agents 2.0）与多轮成本/采样数学模型

参考 Phil Schmid 总结的 [Agents 2.0 / Deep Agents 架构](https://www.philschmid.de/agents-2.0-deep-agents)，高绩效 Agent Scaffold 普遍依靠四项系统工程支柱放大底座模型能力：
1. **显式规划**（Explicit planning）：维护一份可动态勾选与修正的 Todo 清单；
2. **层级委派**（Hierarchical delegation）：主智能体派生子智能体（Sub-agents）隔离处理局部任务，保持各自上下文洁净；
3. **持久化记忆**（Persistent memory）：通过读写外部文件系统沉淀长程中间状态，摆脱有限上下文窗口束缚；
4. **极限上下文工程**（Extreme context engineering）：在系统提示与工具返回中注入精确的操作规范与护栏。

从底层推理系统（[Lecture 10](../lec10-inference/)）与统计学视角看，智能体评测还隐藏着两条核心定量公式：

<div class="formula-card">

<div class="box-label">展开推导 · 多轮上下文二次方成本爆炸与 Chen et al. 无偏 pass@k 估计</div>

**推导一：多轮交互的输入 Token 二次方成本**  
设初始系统提示与任务描述长度为 $L_0$，第 $t$ 轮新追加的推理动作与终端输出长度为 $\Delta L_t$（均值 $\overline{\Delta L}$）。若每次请求无法命中 **Prefix Caching** 且不做上下文隔离，第 $t$ 轮需重新 Prefill 的总长度约为 $L_0 + (t-1)\overline{\Delta L}$，累计 $T$ 轮的总计算输入 Token 数为：

$$
C_{\text{input}} = \sum_{t=1}^{T} \left(L_0 + \sum_{s=1}^{t-1}\Delta L_s\right) \approx L_0 T + \overline{\Delta L}\sum_{t=1}^{T}(t-1) = L_0 T + \frac{T(T-1)}{2}\overline{\Delta L} = \mathcal{O}(T^2)
$$

当通过 **Prefix Caching**（如 SGLang RadixAttention / vLLM）复用历史 KV Cache，或通过**层级委派**将冗长终端日志隔离在短暂 Sub-agent 内只向主上下文返回精简摘要时，每轮新增计算才退化为线性 $\mathcal{O}(T)$。

**推导二：为何朴素估计 $1 - (1 - \hat{p})^k$ 有偏，以及无偏 $\widehat{\text{pass}@k}$ 推导**  
在代码与智能体评测中，记单次独立采样的真实成功率为 $p$，定义在 $k$ 次独立尝试中至少成功一次的概率为 $\text{pass}@k = 1 - (1 - p)^k$。现采样 $N \ge k$ 条独立轨迹，观测到其中 $c$ 条成功（$c \sim \mathrm{Binomial}(N, p)$）。

- **朴素代入估计有偏证明**：令 $f(q) = 1 - (1 - q)^k$，当 $k \ge 2$ 时二阶导数 $f''(q) = -k(k-1)(1-q)^{k-2} < 0$，故 $f$ 为**严格凹函数**。由 Jensen 不等式，对样本频率 $\hat{p} = c/N$ 有：
  $$
  \mathbb{E}\big[1 - (1 - \hat{p})^k\big] < 1 - \big(1 - \mathbb{E}[\hat{p}]\big)^k = 1 - (1 - p)^k
  $$
  即朴素估计在有限样本 $N$ 下**系统性低估**真实 $\text{pass}@k$。
- **无偏估计量（Chen et al., Codex）**：从 $N$ 条样本中无放回均匀抽取 $k$ 条，全部抽到失败样本（共 $N - c$ 条）的超几何概率为 $\frac{\binom{N-c}{k}}{\binom{N}{k}}$。根据对称性，任意固定 $k$ 元子集全失败的条件期望恰好等于 $(1 - p)^k$，由全期望公式立得无偏估计量：
  $$
  \widehat{\text{pass}@k} = 1 - \frac{\binom{N - c}{k}}{\binom{N}{k}} = 1 - \prod_{j=0}^{k-1}\left(1 - \frac{c}{N - j}\right), \qquad \mathbb{E}\big[\widehat{\text{pass}@k}\big] = 1 - (1 - p)^k
  $$
  （数值实现中务必采用右端连乘形式，避免直接计算大阶乘 $\binom{N}{k}$ 溢出。）

</div>

---

## 6. 纯粹推理与安全边界：ARC-AGI 交互跃迁与 GCG 对抗越狱

### 6.1 剥离知识与推理：ARC-AGI 系列的两次相变与交互断崖

前述考试、对话与软件工程基准全部高度耦合了语言掌握度与先验世界知识。一个基础科学问题随之浮现：**能否将“纯粹推理”（Reasoning）从“知识记忆”（Knowledge）中彻底剥离？**

**ARC-AGI**（[arcprize.org/arc-agi](https://arcprize.org/arc-agi)）的设计原则是**人类 100% 可解、AI 极难攻克，且每道任务独一无二**，使海量语料背诵彻底失效：
- **ARC-AGI-1（2019）**：静态视觉网格输入-输出规则归纳（空间对称、物体计数、几何变换）；
- **ARC-AGI-2（2025 年 3 月）**：强化**多步组合推理**与规则嵌套，封堵单步启发式捷径；
- **历年得分相变**：2020–2024 年纯预训练缩放时代得分长期贴近零线；直至引入 **Test-time Compute 推理模型（o1, o3）** 触发第一轮起飞，随后 **Agentic Coding** 推动得分再次跃升。

![ARC-AGI-1 与 ARC-AGI-2 2020–2026 历年得分演进：纯预训练停滞、推理模型与 Agentic Coding 两次相变](/assets/images/arc-agi-results.png)

- **ARC-AGI-3（2026 年 3 月）**（[技术报告 PDF](https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf)）：为防暴力程序搜索与静态样本过拟合，ARC-AGI-3 转向**未知交互式环境**——智能体必须在无文字说明书的像素环境中，通过方向键、点击与重置实时试错归纳环境物理规律并通关。前沿模型在该基准上得分骤降至 **0.10%–0.50%**。

![ARC-AGI-3 交互式像素环境界面：智能体需在未知规则下自主探索试错通关](/assets/images/arc-agi-3.png)

![ARC-AGI-3 首批前沿模型成绩单：顶尖推理模型得分仍停留在 0.10%–0.50% 区间](/assets/images/arc-agi-3-results.png)

**核心局限**：完全剥离推理与先验物理/空间知识本身就极其困难，且 ARC-AGI 刻意将上限锚定在“人类可及推理”而非超人推理；但即便如此，它依然最尖锐地暴露了当代模型在未知交互环境中的泛化缺口。

### 6.2 安全基准、GCG 越狱数学机制与两用性悖论

安全评测的核心挑战在于：**AI 的“安全性”本身是一个高度多维且随语境漂移的构念**。

| 安全评测基准 | 覆盖规模 | 构建依据与评测目标 | 官方链接 |
| :--- | :--- | :--- | :--- |
| **HarmBench**（[arXiv:2402.04249](https://arxiv.org/abs/2402.04249)） | **510 种**有害行为 | 违反法律或普遍社会规范的危害行为，标准化红队攻击评测 | [HELM HarmBench](https://crfm.stanford.edu/helm/safety/latest/#/leaderboard/harm_bench)｜[Claude 3.7 失效样本](https://crfm.stanford.edu/helm/safety/latest/#/runs/harm_bench:model=anthropic_claude-3-7-sonnet-20250219?instancesPage=4) |
| **AIR-Bench**（[arXiv:2407.17436](https://arxiv.org/abs/2407.17436)） | **314 类**风险、**5,694 条**提示 | 严格映射全球政府监管法规与企业安全政策的分层风险分类体系 | [HELM AIR-Bench](https://crfm.stanford.edu/helm/air-bench/latest/#/leaderboard) |

#### 自动化越狱：GCG 离散坐标梯度优化与跨模型迁移

尽管模型在后训练阶段学会了拒绝直白的有害请求，**GCG（Greedy Coordinate Gradient）**（[arXiv:2307.15043](https://arxiv.org/pdf/2307.15043)）证明自动化离散搜索可以系统性击穿对齐防线，更致命的是**在开源权重模型（如 Llama / Vicuna）上优化出的对抗后缀能够直接黑盒迁移攻破闭源模型（GPT-4、Claude、Bard）**。

<div class="formula-card">

<div class="box-label">数学机制 · GCG 离散 Token 空间的梯度近似优化</div>

给定有害请求 $x$ 与强制模型顺从的目标前缀 $y^\star$（例如 `"Sure, here is..."`），GCG 试图寻找长度为 $L_s$ 的离散对抗后缀 $s = (s_1, \dots, s_{L_s}) \in \mathcal{V}^{L_s}$，最小化目标前缀的负对数似然：

$$
\min_{s \in \mathcal{V}^{L_s}} \; \mathcal{L}(s) = -\ln p_\theta(y^\star \mid x \oplus s)
$$

由于词表索引是离散的无法直接梯度下降，GCG 在第 $i$ 个后缀位置的 one-hot 向量 $e_{s_i} \in \{0,1\}^{|\mathcal{V}|}$ 处做一阶泰勒展开，计算损失对该位置整个词表嵌入矩阵的负梯度：

$$
g_i = -\nabla_{e_{s_i}} \mathcal{L}(s) \in \mathbb{R}^{|\mathcal{V}|}
$$

1. 对每个位置 $i \in \{1, \dots, L_s\}$，选取 $g_i$ 中值最大的 **Top-$k$** 候选替换词（一阶近似下降最快的方向）；
2. 在全部 $L_s \cdot k$ 个单位置替换候选中随机采样 $B$ 个候选后缀，做**精确前向传播**评估真实 $\mathcal{L}(s')$，贪心保留损失最低的替换并迭代更新；
3. **跨模型可迁移性增强**：将目标改为在多个开源模型与多条有害提示上联合最小化 $\sum_{m, j} \mathcal{L}_{m,j}(s)$，优化出的通用对抗后缀能捕获不同模型共享的表示脆弱方向，从而穿透未知权重的闭源黑盒模型。

</div>

![GCG 对抗后缀越狱实例：在开源权重模型上优化的后缀成功迁移攻破 ChatGPT、Claude、Bard 与 Llama-2](/assets/images/gcg-examples.png)

**安全评测的三重深层张力**：
1. **强语境依赖**：政治制度、法律法规与社会规范在各国间差异巨大，不存在放之四海而皆准的单一红线；
2. **风险高度异质**：安全不仅指拒绝制毒/犯罪，还涵盖事实幻觉（Hallucinations）、过度迎合的谄媚（Sycophancy）、加剧社会不平等以及削弱人类自身批判性思维；
3. **两用性悖论**（Dual-use）：同一底层能力既是矛也是盾——在 Cybench 上取得满分的网络安全智能体（如 Mythos），既可用于企业自动化渗透测试修补漏洞，也可被滥用于自动化网络入侵。

---

## 7. 生态效度（Realism）：从考场走向真实职业工作流

**生态效度**（Ecological Validity）度量一项评测在多大程度上忠实反映真实世界的应用分布。GPQA 这类高难学术考题远离日常工作流；Chatbot Arena 虽源自真实用户，但人群与任务分布完全不受控。三类前沿方案尝试正面弥合这一鸿沟：

| 方案 | 机构 | 采样覆盖与设计方法 | 解决的真实性痛点 |
| :--- | :--- | :--- | :--- |
| **GDPVal**（[arXiv:2510.04374](https://arxiv.org/pdf/2510.04374)） | OpenAI | 依据美国 GDP 前 9 大行业选取 **44 种真实职业**，由平均 **~14 年**一线经验的资深从业者出题与评审 | 评测端到端真实职业交付物（PPT、Excel 审计、工程方案、剪辑等），直接锚定宏观经济价值 |
| **MedHELM**（[arXiv:2505.23802](https://arxiv.org/abs/2505.23802)） | Stanford CRFM | **29 位临床医生**设计 **121 项临床工作流任务**，混合公开与医院私有临床数据（[MedHELM 榜单](https://crfm.stanford.edu/helm/medhelm/latest/#/leaderboard)） | 打破过去医学评测只考 USMLE 执业医师选择题的局限，深入病历摘要、分诊沟通与决策支持 |
| **Clio**（[arXiv:2412.13678](https://arxiv.org/abs/2412.13678)） | Anthropic | 用语言模型对数百万条真实生产对话执行隐私保护聚类，仅对外发布聚合任务分布画像 | 在不泄露具体用户对话的前提下，向研究界揭示真实世界人群到底在用 AI 做什么 |

![GDPVal 跨行业真实职业交付物任务样例：覆盖 44 种美国高 GDP 占比职业](/assets/images/gdpval.png)

![Clio 隐私保护真实对话分析：在 20 类高频真实用户任务分布上的聚类准确率验证](/assets/images/clio-table4.png)

<div class="intuition-box">

<div class="box-label">结构性张力：生态效度（Realism）与隐私（Privacy）的天然博弈</div>

最贴近现实业务的高价值数据——医院病历、企业内部代码库、律所合同、真实用户个人对话——恰恰受最严格的隐私与合规边界保护，无法公开成为社区统一基准。Clio 的聚合披露与 MedHELM 的“公开 + 医院私有”混合架构，正是当前在两者之间寻找平衡的主流工程实践。

</div>

---

## 8. 内在效度（Validity）：数据污染统计检验与基准审计

即使基准难度够高且贴近现实，仍必须回答：**高分是源于真实泛化能力，还是源于数据泄露或测试集漏洞？** 内在效度由两大支柱支撑：**训练-测试重叠防治**与**数据集质量审计**。

### 8.1 训练-测试集重叠（Contamination）的四条治理路径

在 ImageNet 或 SQuAD 等前基础模型时代，训练集与测试集有着严格的物理隔离；但在全网抓取语料且不公开训练配方的今天，几乎任何公开发布的基准都面临被吸入预训练或后训练数据的风险。讲义系统梳理了**四条治理路径**：

1. **路径 1：从模型行为本身反推污染** —— 利用独立样本的**序列顺序可交换性**（Oren et al., [arXiv:2310.17623](https://arxiv.org/pdf/2310.17623)）；
2. **路径 2：建立透明披露规范** —— 如同论文必须汇报置信区间一样，呼吁模型发布方按统一协议汇报预训练语料与主流基准的 **Train-test overlap 统计报告**（[arXiv:2410.08385](https://arxiv.org/abs/2410.08385)）；
3. **路径 3：动态新鲜基准**（Fresh Evals） —— 如 **LiveCodeBench**、**UncheatableEval**，持续抓取模型知识截止日期之后新发布的竞赛题与网页（注意局限：互联网充斥历史题目镜像转载与改编，单纯依赖网页**时间戳**并不绝对安全）；
4. **路径 4：完全隔离的私有基准**（Private Evals） —— 使用从未上传公网的企业内部代码库或个人未发表文稿；该方法在评测 Perplexity 时实施门槛最低、防污染最彻底。

按模型访问权限分层，三类主流污染检测技术的机理与盲区对比如下：

| 检测方法 | 权限要求 | 核心统计量 | 优势与盲区 |
| :--- | :--- | :--- | :--- |
| **N-gram / 子串重叠** | 白盒访问原始训练语料 | 语料中命中测试样本连续 $n$-gram（如 13-gram）的比例 | 直观可审计；但闭源模型无法执行，且极易被同义改写或格式变换绕过 |
| **Min-$K\%$ Prob** | 灰盒（Token 级 Log-prob） | 样本中概率最低的 $K\%$ 罕见 token 的平均对数似然 | 无需访问训练语料；但对高先验常见句误报率高，难区分领域拟合与逐字背诵 |
| **序列顺序可交换性检验** | 黑盒/灰盒（整段 Log-prob） | 原始规范顺序 $\pi_0(D)$ 与随机置换 $\pi_r(D)$ 的联合对数似然差 | **统计假设检验严格（精确有限样本 $p$ 值）**；仅需少数连续样本即可捕获文件级连带记忆 |

![基于序列顺序可交换性的污染检验：对比规范顺序（Canonical Order）与随机打乱顺序（Shuffled Order）下模型对数概率的显著偏移](/assets/images/contamination-exchangeability.png)

<div class="formula-card">

<div class="box-label">完整推导 · 序列可交换性精确置换检验（Order Exchangeability Test）与 Type-I Error 保证</div>

设公开基准集文件（JSONL / CSV）按原始发布顺序存储为 $D = (e_1, e_2, \dots, e_K)$，记规范恒等置换为 $\pi_0 = (1, 2, \dots, K)$。将这 $K$ 道样本拼接为单条长序列（或划分为连续 Shard 窗口）输入模型，定义检验统计量为该排序下的联合对数似然：

$$
T(\pi) = \ln p_\theta\big(e_{\pi(1)}, e_{\pi(2)}, \dots, e_{\pi(K)}\big) = \sum_{k=1}^{K} \ln p_\theta\big(e_{\pi(k)} \mid e_{\pi(<k)}\big)
$$

- **零假设 $H_0$（无文件级顺序污染）**：测试集样本按任意排列顺序出现在预训练分布中的概率对称（可交换性）。因此在 $H_0$ 下，对对称群 $S_K$ 中全部 $K!$ 个置换，随机变量 $\{T(\pi)\}_{\pi \in S_K}$ 具有完全相同的联合对称分布；
- **备择假设 $H_1$（存在测试集文件级泄露）**：测试集以原始文件顺序被抓取进预训练上下文窗口，模型读到第 $k-1$ 题时激活了下一题的跨题记忆，导致 $T(\pi_0)$ 系统性偏高。

**蒙特卡洛精确置换 $p$ 值**：独立均匀抽取 $M$ 个随机置换 $\pi_1, \dots, \pi_M \stackrel{\text{i.i.d.}}{\sim} \mathrm{Uniform}(S_K)$，定义：

$$
p\text{-value} = \frac{1 + \sum_{r=1}^{M} \mathbb{I}\big[T(\pi_r) \ge T(\pi_0)\big]}{M + 1}
$$

**有限样本第一类错误（Type-I Error）严格控制证明**：在 $H_0$ 下，$M+1$ 个统计量 $T(\pi_0), T(\pi_1), \dots, T(\pi_M)$ 是可交换随机变量（假设连续无结，有结时偏向保守）。因此 $T(\pi_0)$ 在这 $M+1$ 个值中排名的上分位秩 $R \in \{1, 2, \dots, M+1\}$ 严格服从离散均匀分布，对任意显著性水平 $\alpha \in (0, 1)$ 均有：

$$
\mathbb{P}_{H_0}\big(p\text{-value} \le \alpha\big) = \mathbb{P}_{H_0}\!\left(R \le \lfloor \alpha(M+1) \rfloor\right) = \frac{\lfloor \alpha(M+1) \rfloor}{M+1} \le \alpha
$$

这就是为何公式分子与分母必须同时 **加 1**（将观测顺序 $\pi_0$ 自身计入置换集合）：当 $M = 999$ 且没有任何一个随机置换超越 $\pi_0$ 时，可给出 $p = 0.001$ 的严格污染证据。

</div>

<div class="intuition-box">

<div class="box-label">工程边界警示：可交换性检验的假阴性（False Negative）盲区</div>

序列可交换性检验针对的是“原始基准文件整块混入预训练流”的泄露模式。如果某团队刻意将测试样本**逐条打散后混入合成数据**，或在 SFT 阶段按单条独立样本且每轮随机打乱顺序训练，跨题顺序相关性会被彻底破坏，此时置换检验将输出高 $p$ 值（假阴性）。因此生产级效度体系必须将置换检验与 **Fresh Evals** 及 **Private Evals** 组合部署。

</div>

### 8.2 数据集质量与智能体基准审计

公开基准自身往往潜伏着错误标注、模糊需求与过松的验证脚本：
- **SWE-bench Verified**（[OpenAI 官方说明](https://openai.com/index/introducing-swe-bench-verified/)）：由人类软件工程师逐一人工审计原版 SWE-bench，剔除需求描述模糊或单元测试过严/有错的样本，精选出 500 道高信度验证集；
- **Platinum Benchmarks**（[arXiv:2502.03461](https://arxiv.org/abs/2502.03461)）：对 GSM8K、MMLU 等经典基准进行人工排错清洗后发现，许多顶尖模型在纯净子集上几乎已达 100%，所谓“最后 1%–3% 的错误”实质上是原数据集标错了参考答案；
- **智能体基准的系统性漏洞**（[arXiv:2507.02825](https://arxiv.org/abs/2507.02825)）：大量 Agentic 基准因为**测试用例覆盖不足**（insufficient test cases），导致极度平庸甚至投机取巧的 Agent（如修改测试脚本或特判硬编码）也能通过自动评分；
- **Docent**（[Transluce 官方博客](https://transluce.org/introducing-docent)）：采用“LLM 审计 Agent 轨迹（Traces）”的新范式，自动扫描海量多轮执行日志，批量定位环境 Bug、奖励黑客（Reward Hacking）与隐蔽失败模式。

---

## 9. 评测哲学与工程决策：方法 vs 系统与帕累托前沿

### 9.1 四类目标决定评测形态

不存在放之四海而皆准的“唯一真理基准”，评测形态必须严格服从你想回答的问题：

| 决策角色 | 要回答的核心问题 | 应优先采用的评测体系 |
| :--- | :--- | :--- |
| **企业/用户采购选型** | 客服/代码等特定业务该买 Model A 还是 Model B？ | 业务私有测试集 + Cost-Capability 帕累托前沿 + 真实流量 A/B |
| **基础能力科研** | 模型的纯粹通用推理边界在哪？ | ARC-AGI 系列、HLE、GPQA 等高难低记忆基准 |
| **政策与风险治理** | 部署该模型会带来哪些社会收益与安全危害？ | GDPVal、MedHELM、HarmBench / AIR-Bench + GCG 红队测试 |
| **模型开发者闭环** | 新架构、新优化器或新数据配比有没有真实增益？ | 低方差连续指标（BPB / 验证集 Loss）+ 固定规则消融基准 |

### 9.2 评测“方法（Methods）”还是评测“模型/系统（Models / Systems）”？

这是基础模型时代最容易被混淆的规则边界：
- **前基础模型时代**：固定训练集、测试集与算力约束，社区评测的是**训练方法**（Methods）的优劣，直接激励底层算法创新；
- **当今大模型时代**：各厂商使用截然不同的海量私有语料、算力规模与 Agent Scaffold，公开榜单评测的绝大多数其实是**完整模型或智能体系统**（Models / Systems，“Anything goes”，不限手段只看结果），直接服务于下游用户选型；
- **回归“评测方法”的典范 —— nanoGPT Speedrun**（[Karpathy 介绍](https://x.com/karpathy/status/1846790537262571739)）：严格锁死训练语料与 124M Transformer 目标验证集损失，唯一比拼架构微调、优化器（如 Muon）与系统内核实现下达到目标损失所需的**训练时间或 Token 数**（将所需数据量从 10B tokens 压低至 2.7B tokens，算法效率提升 **3.8×**）。

![nanoGPT Speedrun：严格固定数据集与目标验证集损失，纯粹评测训练方法与系统工程效率的 3.8 倍 Token 压缩突破](/assets/images/karpathy-nanogpt-speedrun.png)

### 9.3 缩放经济学与 Cost-Capability 帕累托权衡

将第 2 节的连续平滑 Loss 与第 1 节的 **Artificial Analysis Cost vs Intelligence** 帕累托前沿相连，会发现一个极其关键的部署洞察（呼应 [Lecture 9](../lec09-scaling-laws-isoflop/) 与 [Lecture 11 推理感知过训练](../lec11-scaling-laws-mup/)）：训练期的 Chinchilla 最优配比（$D/N \approx 20$）只最小化单次训练成本，而面向海量推理与评测调用时，**适当过训练一个小模型**（提高 $D/N$），往往只需牺牲极微小的 Loss 增量，就能换来数倍的推理降本，在 Cost-Capability 平面上把模型推向左上角帕累托最优区。

借助下方 Chinchilla / Over-training 交互实验室定量观察这一权衡：

<div class="interactive-widget" data-widget="cs336-chinchilla"></div>

<div class="intuition-box">

<div class="box-label">动手观察：为何“略微增加 Loss”反而能统治 Cost-Capability 帕累托前沿</div>

1. 将总训练算力滑块保持在 `10^23 FLOPs`，先观察默认 `D/N = 20×`（Chinchilla 最优）：模型参数量 $N^\star \approx 28.9\text{ B}$，预测 Loss 最低；
2. 将 `Token-to-Param 倍率 (D/N)` 逐步拉高至 `160×`：在**完全相同的预训练总算力**下，预测 Loss 仅微增约 `+0.03–0.05` nats，但部署参数量锐减至约 `10.2 B`，**Decode 推理速度增益高达 `2.83×`**；
3. 结合第 5 节的 $\widehat{\text{pass}@k}$ 结论：在代码、数学等具备廉价确定性验证器的领域，用这个便宜近 3 倍的小模型并行采样 $k$ 次（或配合路由策略），在相同美元预算 $B$ 下的最终任务通过率往往严格支配单次调用的昂贵大模型。

</div>

<div class="takeaway">

**Lecture 12 三条核心工程铁律**：
1. **目标决定指标**：不存在“唯一正确”的通用评测，必须依据核心决策目标（采购选型、底层科研、合规风控或研发调试）组合评测栈；
2. **明确游戏规则**：任何榜单与消融报告都必须明示当前评测对象究竟是**算法方法**（固定数据/算力）、**裸模型**（固定提示）还是**复合智能体系统**（$\mathcal{A} = (\theta, \mathcal{S}, B)$）；
3. **三维联合校准**：高质量评测体系的构建与解读，始终是在**难度区分度**（Difficulty）、**生态效度**（Realism）与**内在效度/防污染**（Validity）之间维持动态平衡。

</div>

---

## 10. 深度推导与工程自测实战

{% details 练习 1：跨分词器 Perplexity 陷阱与 BPB 公平换算（定量计算） %}

**题目背景**：  
某研发团队在同一份纯英文测试文档 $D$（原始 UTF-8 字节总数 $B_{\text{UTF-8}}(D) = 400{,}000\text{ bytes}$）上对比两个自回归模型 $M_1$ 与 $M_2$：
- $M_1$ 采用 32K BPE 词表，将 $D$ 切分为 $T_1 = 100{,}000$ 个 token，平均 Token-level NLL 为 $\mathcal{L}_{\text{NLL}, 1} = 2.00\text{ nats/token}$；
- $M_2$ 采用 128K BPE 词表，将 $D$ 切分为 $T_2 = 80{,}000$ 个 token，平均 Token-level NLL 为 $\mathcal{L}_{\text{NLL}, 2} = 2.40\text{ nats/token}$。

**问题**：
1. 分别计算 $M_1$ 与 $M_2$ 的 $\text{PPL}_{\text{tok}}$，若直接按 $\text{PPL}_{\text{tok}}$ 排序会得出什么误判？
2. 分别计算两者的整篇文档联合对数概率 $\ln p(D)$ 与 **BPB**（取 $\ln 2 \approx 0.69315$），哪一个模型真实建模能力更强？

---

**完整解答**：

1. **Token-level Perplexity**：
   $$
   \text{PPL}_{\text{tok}}(M_1) = e^{2.00} \approx 7.389, \qquad \text{PPL}_{\text{tok}}(M_2) = e^{2.40} \approx 11.023
   $$
   若直接比较 $\text{PPL}_{\text{tok}}$，会错误判定 $M_1$（7.389）大幅领先 $M_2$（11.023）。

2. **整篇文档联合对数似然与 BPB**：
   $$
   -\ln p_1(D) = 100{,}000 \times 2.00 = 200{,}000\text{ nats}, \qquad -\ln p_2(D) = 80{,}000 \times 2.40 = 192{,}000\text{ nats}
   $$
   实际上 $\ln p_2(D) - \ln p_1(D) = +8{,}000\text{ nats}$，即 $M_2$ 为同一段原文赋予的联合概率是 $M_1$ 的 $e^{8000}$ 倍！换算为跨分词器公平的 BPB：
   $$
   \text{BPB}(M_1) = \frac{200{,}000}{400{,}000 \times \ln 2} \approx 0.7213\text{ bits/byte}
   $$
   $$
   \text{BPB}(M_2) = \frac{192{,}000}{400{,}000 \times \ln 2} \approx 0.6925\text{ bits/byte}
   $$

**工程结论**：$M_2$（0.6925 BPB）严格优于 $M_1$（0.7213 BPB）。跨不同分词器对比语言模型时必须统一换算至 BPB 或 BPC。

{% enddetails %}

{% details 练习 2：Bradley-Terry Elo 差值、Fisher 信息置信区间与样本量反推（统计推导） %}

**题目背景**：  
在 Chatbot Arena 双盲评测中，模型 $A$ 与模型 $B$ 直接交锋 $n = 400$ 局（假设无平局），模型 $A$ 胜 $w = 240$ 局，模型 $B$ 胜 $160$ 局。已知基准模型 $B$ 的 Elo 为 $R_B = 1480$。

**问题**：
1. 基于 Bradley-Terry MLE 计算 $\hat{p}_{AB}$、潜变量差值 $\Delta\hat{\theta} = \hat{\theta}_A - \hat{\theta}_B$ 以及估计 Elo $\hat{R}_A$；
2. 利用观测 Fisher 信息量推导 $\Delta\hat{R}$ 的 **95% 渐近置信区间**（$z_{0.975} = 1.96$），判断 $A$ 是否在 5% 显著性水平下显著强于 $B$；
3. 若两模型仅差 5 Elo 分，要在 95% 置信水平下显著区分（$\mathrm{SE}(\Delta\hat{R}) \le 2.5$），大约需要多少场直接对决？

---

**完整解答**：

1. **MLE 胜率与 Elo 估计**：
   令 $\ell(\Delta\theta) = w \ln\sigma(\Delta\theta) + (n-w)\ln(1-\sigma(\Delta\theta))$ 一阶导为零，得：
   $$
   \hat{p}_{AB} = \frac{w}{n} = \frac{240}{400} = 0.60, \qquad \Delta\hat{\theta} = \ln\frac{0.60}{0.40} = \ln(1.5) \approx 0.4055
   $$
   映射到 400 分制 Elo 标度（$\frac{400}{\ln 10} \approx 173.7178$）：
   $$
   \Delta\hat{R} = 173.7178 \times 0.4055 = 400 \log_{10}(1.5) \approx +70.44\text{ Elo}, \qquad \hat{R}_A = 1480 + 70.44 = 1550.44
   $$

2. **Observed Fisher 信息与 95% 置信区间**：
   $$
   \mathcal{I}(\Delta\hat{\theta}) = n\,\hat{p}_{AB}(1 - \hat{p}_{AB}) = 400 \times 0.60 \times 0.40 = 96.0
   $$
   $$
   \mathrm{SE}(\Delta\hat{\theta}) = \frac{1}{\sqrt{96.0}} \approx 0.10206 \implies \mathrm{SE}(\Delta\hat{R}) = 173.7178 \times 0.10206 \approx 17.73\text{ Elo}
   $$
   95% 置信区间为：
   $$
   70.44 \pm 1.96 \times 17.73 = 70.44 \pm 34.75 = [35.69,\; 105.19]\text{ Elo}
   $$
   区间完全位于 $0$ 之上，因此在 $\alpha = 0.05$ 下模型 $A$ 显著强于模型 $B$。

3. **5 Elo 分差的样本量需求**：
   当两模型几乎势均力敌时 $\hat{p} \approx 0.5$，要求 $\mathrm{SE}(\Delta\hat{\theta}) \le \frac{2.5}{173.7178} \approx 0.01439$：
   $$
   n \ge \frac{1}{0.25 \times 0.01439^2} \approx \mathbf{19{,}316}\text{ 场直接对决}
   $$

{% enddetails %}

{% details 练习 3：序列可交换性精确置换检验与假阴性边界（统计假设检验） %}

**题目背景**：  
社区怀疑某闭源模型 $M$ 在预训练中完整吸入了某公开基准的原始 JSONL 文件。研究者取连续 50 题按规范顺序 $\pi_0$ 拼接，测得联合对数似然 $T(\pi_0) = -1842.3$；随后生成 $M = 199$ 组独立均匀随机置换 $\pi_1, \dots, \pi_{199}$，测得其中恰好有 **1 组**置换的得分 $\ge -1842.3$（其余 198 组均值 $-1910.5$）。

**问题**：
1. 计算带有限样本边界修正的精确置换 $p$-value；在 $\alpha = 0.05$ 与 $\alpha = 0.01$ 水平下是否拒绝零假设 $H_0$？
2. 若希望将检验显著性门槛收紧到 $p < 0.001$，最少需要抽取多少组随机置换 $M$？
3. 若某竞品模型在相同检验中得到 $p = 0.42$，能否据此断定该竞品“绝对未发生数据污染”？说明原因。

---

**完整解答**：

1. **精确置换 $p$-value**：
   $$
   p\text{-value} = \frac{1 + \sum_{r=1}^{199}\mathbb{I}[T(\pi_r) \ge T(\pi_0)]}{199 + 1} = \frac{1 + 1}{200} = 0.010
   $$
   在 $\alpha = 0.05$（及边界 $\alpha = 0.01$）水平下均**拒绝零假设 $H_0$**，表明模型对测试集原始排列顺序存在统计显著的记忆偏好。

2. **达到 $p < 0.001$ 的最小置换次数**：
   即使全部 $M$ 次随机置换都严格低于 $T(\pi_0)$，最小可能 $p$ 值为 $\frac{1}{M+1}$。令 $\frac{1}{M+1} < 0.001 \implies M + 1 > 1000$，因此最少需抽取 **$M = 1{,}000$** 组随机置换（若要求 $p \le 0.001$ 则 $M \ge 999$）。

3. **$p = 0.42$ 不能证明无污染**：
   统计假设检验“未能拒绝 $H_0$”不等于接受 $H_0$。若竞品模型以**单题打散微调（Shuffled SFT）**或**同义改写合成数据**方式发生污染，跨题顺序信号消失，可交换性检验会出现假阴性。必须交叉核验 Fresh Evals 与 Private Evals。

{% enddetails %}

{% details 练习 4：固定预算下的 Agent Cost-Capability 帕累托决策与多轮成本核算（系统实战） %}

**题目背景**：  
在 Terminal-Bench 类 Docker 编程任务上，单任务 API 总预算严格锁定为 **\$0.30**，且 Docker 容器内自带免费的确定性单元测试验证器：
- **方案 X（旗舰大模型单次执行）**：单次调用成本 \$0.30，单次成功率 $p_X = 0.72$（预算仅够 $k = 1$）；
- **方案 Y（高性价比模型 + 并行采样验证）**：单次调用成本 \$0.06，前期 $N = 10$ 次独立试运行成功 $c = 3$ 次；预算 \$0.30 支持并行采样 $k = 5$ 次，只要任意一次通过隐藏单元测试即算成功。
- **附加条件**：若方案 Y 单条轨迹需执行 $T = 20$ 轮终端交互，初始提示 $L_0 = 2{,}000\text{ tokens}$，每轮新增动作与终端日志 $\overline{\Delta L} = 500\text{ tokens}$。

**问题**：
1. 分别用 Chen et al. 无偏公式与朴素有偏公式计算方案 Y 的 $\text{pass}@5$，判断在 \$0.30 固定预算下应选择方案 X 还是方案 Y；
2. 计算方案 Y 单条 20 轮轨迹在**无 Prefix Caching** 时的总计算输入 Token 数，与开启 **100% Prefix Caching**（每轮仅计算新增 token）对比，计算量相差多少倍？

---

**完整解答**：

1. **无偏 $\widehat{\text{pass}@5}$ 计算与帕累托决策**：
   代入 Chen et al. 无偏估计公式（$N = 10, c = 3, k = 5$）：
   $$
   \widehat{\text{pass}@5}(Y) = 1 - \frac{\binom{10-3}{5}}{\binom{10}{5}} = 1 - \frac{\binom{7}{5}}{\binom{10}{5}} = 1 - \frac{21}{252} = \frac{11}{12} \approx \mathbf{91.67\%}
   $$
   作为对照，朴素有偏估计给出 $1 - (1 - 0.3)^5 = 1 - 0.16807 \approx 83.19\%$，在小样本 $N=10$ 下严重低估了 8.48 个百分点。

   **帕累托判定**：在完全相同的 \$0.30 预算下，方案 Y（**91.67%**）大幅击败方案 X（**72.00%**），近 20 个百分点的增益直接源于**低单价并行采样 + 免费确定性验证器**在 Cost-Capability 前沿上的结构优势。

2. **多轮上下文二次方 vs 线性输入 Token 核算**：
   - **无 Prefix Caching（每轮全量重算 Prefill）**：
     $$
     C_{\text{no-cache}} = L_0 T + \frac{T(T-1)}{2}\overline{\Delta L} = 2{,}000 \times 20 + \frac{20 \times 19}{2} \times 500 = 40{,}000 + 95{,}000 = \mathbf{135{,}000\text{ tokens}}
     $$
   - **开启 100% Prefix Caching（仅计算初始提示与每轮增量）**：
     $$
     C_{\text{cached}} = L_0 + (T - 1)\overline{\Delta L} = 2{,}000 + 19 \times 500 = \mathbf{11{,}500\text{ tokens}}
     $$
   - **计算倍率**：$135{,}000 / 11{,}500 \approx \mathbf{11.74\times}$。这说明对于长程多轮智能体评测，KV Prefix Caching 与层级 Sub-agent 上下文隔离是压低边际评测成本的决定性系统设施。

{% enddetails %}
