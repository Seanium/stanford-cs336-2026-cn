---
title: L12：大语言模型评估体系、基准与污染治理
---

本精学版按“**目标建模 $\to$ 数学推导 $\to$ 基准谱系 $\to$ 效度检验**”的递进路径重构 CS336 Spring 2026 Lecture 12。每一节都将讲义中略过的统计与信息论公式完整展开，并配以 4 道定量自测题，帮助你从第一性原理掌握大语言模型评估系统的设计与审计方法。

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">Step 1–2 · 评估框架与 BPB</div>
    <p>从抽象构念到能力-成本帕累托前沿；推导分词器无关的 Bits-Per-Byte，破解跨词表困惑度陷阱。</p>
  </div>
  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">Step 3 · 考试、代码与 Pass@k</div>
    <p>MMLU-Pro / GPQA / HLE 抗饱和演进；从超几何分布严格推导无偏 Pass@k 估计量。</p>
  </div>
  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">Step 4 · 偏好评估与智能体</div>
    <p>推导 Bradley-Terry / Elo 凸优化模型与长度去偏；拆解 Model + Scaffold 联合系统与 ARC-AGI-3。</p>
  </div>
  <div markdown="1" class="guide-card accent-red">
    <div class="guide-card-title">Step 5–6 · 生态效度与污染检验</div>
    <p>安全越狱与 Clio 真实使用分布；推导基于可交换性的精确置换检验 p 值与评估治理规则。</p>
  </div>
</div>

---

## <span class="step-badge">Step 1</span> 评估的三维结构与能力-成本帕累托前沿

评估表面上只有三步（输入 Prompt $\to$ 模型输出 $\to$ 打分），但核心科学难题是把不可直接观测的**抽象构念（Abstract Construct）**无损映射为可复现的**具体指标（Concrete Metric）**。任何严谨的评测协议都必须锁死三个维度：

1. **输入分布（Inputs / Prompts）**：决定评测覆盖的任务域与难度；
2. **适配与脚手架协议（Adaptation / Scaffolding）**：Zero-shot、Few-shot、CoT 还是多轮工具调用 Agent Scaffold；
3. **度量函数（Metrics）**：似然、准确率、人类/LLM 胜率，或联合推理成本的帕累托效率。

<div markdown="1" class="intuition-box">
<div class="box-label">工程决策视角：为什么单看最高分不够？</div>

在 2026 年春季的 Artificial Analysis Intelligence Index v4.0（聚合 GDPval-AA、Terminal-Bench Hard、HLE、GPQA Diamond 等 10 项高难度基准）中，顶级推理模型与次旗舰模型之间的绝对分差往往只有 3–8 分，但运行同一套评测的 API 美元成本却可能相差 **10×–30×**。生产选型真正关心的是**能力-成本帕累托前沿（Pareto Frontier）**——即给定单位成本预算下不可被其他模型支配的最优解集合。
</div>

![Artificial Analysis 能力-成本帕累托前沿：横轴为运行 Intelligence Index v4.0 的对数美元成本，纵轴为综合能力得分](/assets/images/artificial-analysis-cost.png)

---

## <span class="step-badge">Step 2</span> 基座模型评估：为什么必须用 Bits-Per-Byte (BPB)？

在预训练研发阶段，困惑度（Perplexity, PPL）与训练损失一一对应，能提供极平滑的 Scaling Laws 信号。但一旦跨模型家族比较（例如 32K 词表 vs. 128K 词表 vs. 200K 词表），**直接对比 Token 级困惑度在数学上是完全错误的**。

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 1 · 分词器无关的 Bits-Per-Byte (BPB) 与词表失真证明</div>

设测试语料 $D$ 的原始 UTF-8 字节总数为 $N_{\text{bytes}}$，经某分词器编码为长度 $T_{\text{tokens}}$ 的 Token 序列 $(x_1, \dots, x_{T_{\text{tokens}}})$，定义分词器平均压缩比（单位：bytes/token）为：

$$r = \frac{N_{\text{bytes}}}{T_{\text{tokens}}}$$

**第一步：写出模型赋予整段语料的负对数似然（以自然对数 nats 计）。**

自回归语言模型的联合概率为 $P_\theta(D) = \prod_{t=1}^{T_{\text{tokens}}} p_\theta(x_t \mid x_{<t})$。取负自然对数并求单 Token 均值，得到 PyTorch `F.cross_entropy` 返回的标量损失 $\mathcal{L}_{\text{nats}}$：

$$\mathcal{L}_{\text{nats}} = -\frac{1}{T_{\text{tokens}}} \sum_{t=1}^{T_{\text{tokens}}} \ln p_\theta(x_t \mid x_{<t}) = -\frac{\ln P_\theta(D)}{T_{\text{tokens}}}$$

**第二步：换算为以 2 为底的总比特数，并归一化到与分词器无关的字节数 $N_{\text{bytes}}$。**

利用换底公式 $-\log_2 P_\theta(D) = \frac{-\ln P_\theta(D)}{\ln 2} = \frac{T_{\text{tokens}} \cdot \mathcal{L}_{\text{nats}}}{\ln 2}$，除以原始字节总数 $N_{\text{bytes}}$ 即得 **Bits-Per-Byte (BPB)**：

$$\text{BPB} = \frac{-\log_2 P_\theta(D)}{N_{\text{bytes}}} = \frac{T_{\text{tokens}}}{N_{\text{bytes}} \ln 2} \cdot \mathcal{L}_{\text{nats}} = \frac{\mathcal{L}_{\text{nats}}}{r \ln 2}$$

**第三步：反解 Token 级困惑度 $\text{PPL}$ 与 $\text{BPB}$ 的精确关系。**

由 $\text{PPL} = \exp(\mathcal{L}_{\text{nats}})$ 与 $\mathcal{L}_{\text{nats}} = r \ln 2 \cdot \text{BPB}$，代入立得：

$$\text{PPL} = \exp\left(r \ln 2 \cdot \text{BPB}\right) = 2^{r \cdot \text{BPB}}$$

**结论**：在完全相同的真实字节级建模能力（相同 $\text{BPB}$）下，词表更大、压缩比 $r$ 更高的分词器，其 Token 级困惑度 $\text{PPL}$ 会呈**指数级偏高**！因为每个 Token 压缩了更多字节，条件预测的不确定度自然更大。只有将概率质量归一化到固定物理单位（UTF-8 字节），才能跨词表公平比较基座模型。
</div>

![GPT-2 在多语料上的零样本评估表：注意 enwik8 明确以 BPB、text8 以 BPC 报告，以消除跨分词器与字符级模型的度量偏差](/assets/images/gpt2-perplexity.png)

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>困惑度 / BPB 的不可替代价值</h4>
    <p>交叉熵满足 $H(t, p) = H(t) + D_{\text{KL}}(t \| p)$，当且仅当 $p=t$ 达到全局下界。它对所有概率变化连续可微，是拟合预训练 Scaling Laws 与早停诊断的黄金指标。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>困惑度排行榜的根本缺陷</h4>
    <p>1. 对非关键修饰词同等惩罚（需改用条件困惑度）；<br>2. 外部提交模型若返回 <code>log_prob</code>，评测方必须验证 $\sum_x p(x)=1$ 严格归一，否则易被篡改；<br>3. 无法直接反映多步工具使用与交互能力。</p>
  </div>
</div>

---

## <span class="step-badge">Step 3</span> 考试与代码基准：抗饱和演进与 Pass@k 无偏估计

随着 MMLU 等早期考试基准突破 90% 走向饱和，2024–2026 年的考试基准沿三条路径重建区分度：

- **降低随机猜测基线**：**MMLU-Pro** 将 4 选 1 扩至 10 选 1 并剔除噪声题，迫使模型依赖思维链推理，准确率普降 16%–33%；
- **抗检索与专家深度**：**GPQA** 由 61 名博士原创（非专家用 Google 查 30 分钟仅 34%），**Humanity's Last Exam (HLE)** 通过 50 万美元奖金激励与前沿 LLM 过滤构建 2500 道多模态极难题，将初期前沿模型压制在个位数得分；
- **动态时间切分与可执行验证**：代码基准 **LiveCodeBench** 按竞赛发布日期动态更新题目，并通过单元测试验证客观正确性。

![Humanity's Last Exam (HLE) 与 GPQA、MATH、MMLU 对比：揭示经典基准饱和与高区分度新基准的必要性](/assets/images/hle-results.png)

在代码与数学推理评测中，模型往往对同一题采样多次。为什么不能直接用经验通过率 $\hat{p} = c/n$ 代入 $1 - (1-\hat{p})^k$ 来估计 $\text{pass@}k$？下面给出严格的统计学推导。

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 2 · Pass@k 的无偏估计量（UMVUE）与朴素估计偏差</div>

设模型对某道题单次独立采样通过单元测试的真实概率为 $p \in [0, 1]$，则抽取 $k$ 次独立样本至少通过 1 次的真实期望为：

$$\text{pass@}k = 1 - (1 - p)^k$$

**为什么朴素插件估计（Plug-in Estimator）有偏？**

令采样总数为 $n \ge k$，通过次数为 $C \sim \text{Binomial}(n, p)$，经验通过率 $\hat{p} = C/n$。注意到函数 $g(x) = 1 - (1 - x)^k$ 的二阶导数为 $g''(x) = -k(k-1)(1-x)^{k-2} \le 0$（对 $k \ge 2$ 严格凹函数）。由 **Jensen 不等式**：

$$\mathbb{E}\left[1 - (1 - \hat{p})^k\right] < 1 - \left(1 - \mathbb{E}[\hat{p}]\right)^k = 1 - (1 - p)^k$$

也就是说，**朴素估计量 $1 - (1 - c/n)^k$ 系统性低估真实的 $\text{pass@}k$**（尤其当 $n$ 较小且 $k$ 接近 $n$ 时偏差巨大）。

**无偏估计量推导（Chen et al., 2021）**：

在已生成的 $n$ 个独立同分布样本（其中恰好有 $c$ 个正确、$n-c$ 个错误）中，**无放回随机抽取 $k$ 个样本**。由于全部样本对称可交换，这 $k$ 个样本全失败的条件概率服从超几何分布：

$$P(\text{抽取的 } k \text{ 个样本全错} \mid C = c) = \frac{\binom{n - c}{k}}{\binom{n}{k}}$$

因此定义统计量：

$$\widehat{\text{pass@}k} = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}$$

检验无偏性：对 $C \sim \text{Binomial}(n, p)$ 取全期望（约定 $n-c < k$ 时组合数为 0）：

$$\mathbb{E}\left[\frac{\binom{n-C}{k}}{\binom{n}{k}}\right] = \sum_{c=0}^{n-k} \frac{\binom{n-c}{k}}{\binom{n}{k}} \binom{n}{c} p^c (1-p)^{n-c} = (1-p)^k \sum_{c=0}^{n-k} \binom{n-k}{c} p^c (1-p)^{(n-k)-c} = (1-p)^k$$

故 $\mathbb{E}[\widehat{\text{pass@}k}] = 1 - (1-p)^k$ 严格无偏，且由 Lehmann–Scheffé 定理知它是最小方差无偏估计（UMVUE）。为防止大 $n$ 时阶乘溢出，利用组合数约分改写为数值稳定的连乘形式：

$$\widehat{\text{pass@}k} = 1 - \prod_{j=n-c+1}^{n}\left(1 - \frac{k}{j}\right)$$

</div>

---

## <span class="step-badge">Step 4</span> 开放偏好评估、智能体脚手架与纯推理极限

真实助手任务（如开放式写作、方案权衡与食谱建议）没有唯一标准答案。社区由此演化出两大评估机制：**众包匿名盲测（Chatbot Arena）**与**自动模型裁判（LLM-as-a-Judge）**。

![Chatbot Arena 匿名双盲对比：同一开放提示词下随机匹配两款匿名模型并收集二元人类偏好](/assets/images/arena-beets.png)

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 3 · Bradley-Terry / Elo 评分模型与 AlpacaEval 2.0 长度去偏</div>

**第一步：Bradley-Terry 潜变量胜率模型。**

为 $K$ 个模型赋予实值潜能力参数 $\mathbf{s} = (s_1, \dots, s_K) \in \mathbb{R}^K$。模型 $i$ 击败模型 $j$ 的概率定义为逻辑斯蒂（Sigmoid）函数：

$$P(i \succ j) = \sigma(s_i - s_j) = \frac{1}{1 + e^{-(s_i - s_j)}}$$

**第二步：映射到国际象棋 / Arena Elo 标度。**

令 Elo 分数 $R_i = \frac{400}{\ln 10} s_i + R_0$（通常取基准 $R_0 = 1000$ 或 $1200$），则 $s_i - s_j = \frac{\ln 10}{400}(R_i - R_j)$，代入上式利用 $e^{-x \ln 10} = 10^{-x}$ 即得经典的 Elo 胜率公式：

$$P(i \succ j) = \frac{1}{1 + 10^{-(R_i - R_j)/400}}$$

可见每领先 **400 分 Elo**，胜率比（Odds Ratio）扩大 **10 倍**（胜率约 90.9%）；每领先 **100 分 Elo**，胜率约 $1/(1+10^{-0.25}) \approx 64.0\%$。

**第三步：最大似然估计（严格凸优化）。**

给定 $M$ 场历史对战 $\{(i_m, j_m, y_m)\}_{m=1}^M$（$y_m \in \{0, 0.5, 1\}$），最小化负对数似然：

$$\mathcal{L}(\mathbf{s}) = \sum_{m=1}^{M} \left[\ln\left(1 + e^{s_{i_m} - s_{j_m}}\right) - y_m (s_{i_m} - s_{j_m})\right]$$

其对任意参数 $s_k$ 的一阶梯度具有极优雅的物理含义——**总预测胜场减去总实际胜场**：

$$\frac{\partial \mathcal{L}}{\partial s_k} = \sum_{m:\, i_m = k} \left(P(k \succ j_m) - y_m\right) - \sum_{m:\, j_m = k} \left(P(i_m \succ k) - y_m\right) = 0$$

由于 $\mathcal{L}(\mathbf{s})$ 对 $\mathbf{s}$ 是凸函数（固定 $\sum_k s_k = 0$ 消除平移不变性后，在图连通条件下有唯一全局极小值），相比在线逐局更新的传统棋类 Elo，全量 MLE 拟合完全消除对战顺序敏感性。

**第四步：AlpacaEval 2.0 长度控制回归（Length-Controlled Debiasing）。**

LLM 裁判对冗长回复存在强烈偏好。AlpacaEval 2.0 在上述逻辑回归中显式加入长度协变量与指令难度项：

$$P(i \succ b \mid x) = \sigma\!\left(\theta_i - \theta_b + \beta_{\text{len}} \cdot \tanh\!\left(\frac{\text{len}(y_i) - \text{len}(y_b)}{\sigma_{\text{len}}}\right) + \psi_i \cdot \delta(x)\right)$$

拟合全部参数后，**反事实地令长度差 $\text{len}(y_i) - \text{len}(y_b) = 0$**，计算预测胜率 $\sigma(\hat{\theta}_i - \hat{\theta}_b)$，即为**长度控制胜率（LC Win Rate）**，从而精准剥离“靠字数注水刷榜”的红利。
</div>

![AlpacaEval 2.0 榜单对比：去偏后的 LC Win Rate 有效修正了原始 Win Rate 对冗长回答的偏置](/assets/images/alpacaeval-leaderboard.png)

### 从对话到智能体与纯推理边界

当评估重心转向“**模型能做什么（Agents）**”与“**剥离知识后的纯推理（Pure Reasoning）**”时，两项 2026 年的实证现象极具警示意义：

1. **智能体是 Model 与 Scaffold 的耦合系统**：在 **Terminal-Bench 2026** 榜单上，同一基座模型（如 Gemini 3.1 Pro 或 Claude Opus 4.6）仅更换 Agent 脚手架（显式 Todo 规划、Sub-agent 分层委派、文件系统持久记忆、上下文工程），准确率就相差 4–5 个百分点；而在 **Cybench**（40 项 CTF 安全挑战）中，智能体在 **Act $\to$ Execute $\to$ Update** 多轮闭环里与真实终端交互。

![Terminal-Bench 2026 排行榜：直观展示基座模型与 Agent 脚手架对最终任务解决率的耦合效应](/assets/images/terminal-bench-results.png)

![Cybench 网络安全智能体评测闭环：基于历史记忆的思考规划、命令执行与环境观测更新](/assets/images/cybench-agent.png)

2. **纯推理基准戳破“通用智能”泡沫**：在 **ARC-AGI-1/2** 上，纯预训练模型长期接近 0%，直至推理模型（o1/o3）与智能体代码综合兴起才出现陡峭爬升；但 2026 年 3 月推出的未知规则交互式环境 **ARC-AGI-3** 立即将前沿模型重新压回 **0.10%–0.50%**（Opus 4.6 Max 0.50%、Gemini 3.1 Pro 0.40%、GPT-5.4 High 0.20%），暴露出模型在零先验在线探索上的根本短板。

![ARC-AGI-1 与 ARC-AGI-2 得分随发布时间的演进轨迹：预训练平台期 vs. 推理模型突破期](/assets/images/arc-agi-results.png)

![ARC-AGI-3（2026 年 3 月）未知规则交互式推理界面与前沿模型得分（0.10%–0.50%）](/assets/images/arc-agi-3.png)

---

## <span class="step-badge">Step 5</span> 生态效度、安全边界与数据污染的精确统计检验

现实部署不仅要求高分，还要求**高生态效度（Ecological Validity）**与**未被污染的真实泛化**：

- **安全与对抗迁移**：HarmBench（510 项有害行为）与 AIR-Bench（314 风险类、5694 提示）量化合规边界，但 GCG 等离散梯度对抗后缀可从开源模型跨模型迁移至闭源商业模型；同时网络安全等高能力呈现“攻防一体”的双重用途（Dual-Use）张力。
- **真实工作流分布**：OpenAI **GDPVal**（44 职业、14 年资深专家真实交付物）、**MedHELM**（121 项临床工作流）与 Anthropic **Clio**（隐私保护真实对话聚类）正在填补学术考题与生产场景之间的鸿沟。

![Clio 真实对话主题聚类分析（Anthropic）：软件开发、学业辅导与技术排障占据真实用户需求头部](/assets/images/clio-table4.png)

### 训练-测试污染的黑盒检测：可交换性置换检验

当闭源模型不公开数万亿 Token 的预训练语料时，传统的 n-gram 语料重叠检索完全失效。**Oren et al.（2023）** 提出了一种仅需模型对数似然接口、且拥有**有限样本精确显著性保证**的统计检验方法。

![基于数据可交换性的污染统计检验：比较测试集规范顺序与随机打乱顺序下的模型对数似然差异](/assets/images/contamination-exchangeability.png)

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 4 · 可交换性污染检验的精确 p 值与第一类错误上界证明</div>

设某公开测试集按原始文件存储顺序排列为 $X_{\pi_0} = (x_1, x_2, \dots, x_m)$，其中 $\pi_0$ 表示**规范顺序（Canonical Order）**。定义检验统计量 $f(\pi)$ 为模型赋予按排列 $\pi$ 拼接后的测试序列的总对数似然：

$$f(\pi) = \ln p_\theta\!\left(x_{\pi(1)}, x_{\pi(2)}, \dots, x_{\pi(m)}\right)$$

**原假设 $H_0$（无顺序记忆污染）**：如果基准测试集样本独立同分布，且模型在训练时未按原始文件顺序记忆该测试集，则条件于测试样本的多重集合 $\{x_1, \dots, x_m\}$，规范排列 $\pi_0$ 与 $M$ 个独立均匀随机抽样的排列 $\pi_1, \dots, \pi_M \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}(S_m)$ 构成一组**可交换（Exchangeable）随机变量**，即：

$$\left(f(\pi_0), f(\pi_1), \dots, f(\pi_M)\right) \stackrel{d}{=} \left(f(\pi_{\sigma(0)}), f(\pi_{\sigma(1)}), \dots, f(\pi_{\sigma(M)})\right)$$

对任意置换 $\sigma$ 均成立。

**构造精确单侧蒙特卡洛 $p$ 值**：

$$p = \frac{1 + \sum_{r=1}^{M} \mathbb{I}\!\left[f(\pi_r) \ge f(\pi_0)\right]}{M + 1}$$

**定理（无分布假设的精确第一类错误控制）**：在 $H_0$ 成立时，对任意显著性水平 $\alpha \in (0, 1)$，有：

$$P_{H_0}(p \le \alpha) \le \alpha$$

**证明**：设 $R \in \{1, 2, \dots, M+1\}$ 为 $f(\pi_0)$ 在这 $M+1$ 个可交换统计量中从大到小的秩（并列时取保守最大秩，对应上式分子 $1 + \sum \mathbb{I}[f(\pi_r) \ge f(\pi_0)]$）。由可交换对称性，若无并列，则 $R$ 严格服从 $\{1, \dots, M+1\}$ 上的离散均匀分布（存在并列时，$R$ 随机占优于均匀分布）。因此：

$$P_{H_0}(p \le \alpha) = P_{H_0}\!\left(R \le \lfloor \alpha (M + 1) \rfloor\right) \le \frac{\lfloor \alpha (M + 1) \rfloor}{M + 1} \le \alpha$$

**工程扩展（分片检验 Sharded Test）**：当测试集超过模型上下文窗口（如 $m=5000$ 题）时，可将规范序列切分为 $S$ 个不重叠分片（Shards），分别计算每个分片的规范对数似然与随机打乱均值之差 $\Delta_s = f_s(\pi_0) - \bar{f}_s(\pi_{\text{rand}})$，再对 $S$ 个分片做配对检验，大幅提高统计检验功效（Statistical Power）。

**方法边界**：该检验具有极高的特异性（一旦 $p$ 值极小几乎必为铁证污染），但若训练管线在入库前已对基准行做了**全局随机打乱（Row-level Shuffling）**或只混入了单条样本改写，则顺序可交换性不会被破坏，检验可能出现**假阴性（漏检）**。因此必须与透明披露规范、新鲜基准（LiveCodeBench）及私有评测集组合使用。
</div>

---

## <span class="step-badge">Step 6</span> 评估治理总览：界定“游戏规则”

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>评估方法（Methods）</h4>
    <p><strong>规则</strong>：严格固定训练数据与算力/验证目标（如 <em>nanoGPT Speedrun</em> 固定 FineWeb 与目标验证 Loss，将 124M 模型 Token 效率推进 3.8×）。<br><strong>价值</strong>：隔离数据规模红利，精准激励架构、优化器与系统算法创新。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>评估模型与系统（Models / Systems）</h4>
    <p><strong>规则</strong>：数据、后训练与 Agent Scaffold 全放开（如 Artificial Analysis、Terminal-Bench）。<br><strong>价值</strong>：直接回答企业选型、能力-成本帕累托边界与真实业务可用性问题。</p>
  </div>
</div>

<div markdown="1" class="takeaway">
**CS336 L12 终极清单**：设计或解读任何一份大语言模型评测报告时，按顺序追问 4 个问题——（1）它测的是**方法、纯模型还是模型+脚手架**？（2）指标是否**消除了词表、长度与采样偏差**（BPB / LC Win Rate / 无偏 Pass@k）？（3）任务是否具有**低饱和度与高生态效度**？（4）是否经过**数据污染检验与测试用例审计**（SWE-bench Verified / Platinum / Docent）？
</div>

---

## 定量自测与思考题

{% details 思考题 1：跨词表基座模型的困惑度陷阱与 BPB 换算 %}
**题目**：有两个在相同验证集（总 UTF-8 字节数 $N_{\text{bytes}} = 1.0 \times 10^6$）上评估的基座模型：
- **模型 A**（32K 词表）：压缩比 $r_A = 3.5\text{ bytes/token}$，测得 Token 级困惑度 $\text{PPL}_A = 10.0$；
- **模型 B**（128K 词表）：压缩比 $r_B = 4.4\text{ bytes/token}$，测得 Token 级困惑度 $\text{PPL}_B = 13.5$。

请分别计算两者的 $\text{BPB}$，判断哪一个模型的真实语言建模能力更强？

**参考解答**：

利用推导公式 $\text{PPL} = 2^{r \cdot \text{BPB}}$，两边取以 2 为底的对数得：

$$\text{BPB} = \frac{\log_2(\text{PPL})}{r}$$

1. **模型 A**：

$$\log_2(10.0) \approx 3.3219 \implies \text{BPB}_A = \frac{3.3219}{3.5} \approx 0.9491\text{ bits/byte}$$

2. **模型 B**：

$$\log_2(13.5) \approx 3.7549 \implies \text{BPB}_B = \frac{3.7549}{4.4} \approx 0.8534\text{ bits/byte}$$

**结论**：尽管模型 B 的 Token 级困惑度看起来比模型 A 高出 35%（13.5 vs. 10.0），但它的真实每字节信息熵（$\text{BPB}_B = 0.8534$）显著低于模型 A（$\text{BPB}_A = 0.9491$），平均每字节少消耗近 **0.10 bit**——因此**模型 B 的语言建模能力大幅领先模型 A**。若直接比较 Token 级 PPL 会得出完全相反的错误结论。
{% enddetails %}

{% details 思考题 2：Bradley-Terry / Elo 分差与理论胜率换算 %}
**题目**：在 2026 年春季 Arena AI 文本榜单上，某旗舰模型 A 的 Elo 为 $1503$，模型 B 的 Elo 为 $1488$。
1. 在 Bradley-Terry / Elo 模型下，模型 A 击败模型 B 的理论期望胜率是多少？
2. 若希望新模型 C 对模型 B 达到 **75%** 的理论胜率，模型 C 至少需要领先模型 B 多少 Elo 分数？

**参考解答**：

1. **A 对 B 的胜率**：分差 $\Delta R = 1503 - 1488 = 15$，代入公式：

$$P(A \succ B) = \frac{1}{1 + 10^{-15/400}} = \frac{1}{1 + 10^{-0.0375}} \approx \frac{1}{1 + 0.9173} \approx 52.16\%$$

可见在榜首竞争中，15 分 Elo 差距仅对应约 **52.2% vs. 47.8%** 的微弱单局胜率优势，必须依赖数千场盲测对战才能在统计上显著区分。

2. **达到 75% 胜率所需分差**：令 $\frac{1}{1 + 10^{-\Delta R / 400}} = 0.75$，则：

$$10^{-\Delta R / 400} = \frac{1 - 0.75}{0.75} = \frac{1}{3} \implies \Delta R = 400 \log_{10}(3) \approx 400 \times 0.47712 \approx 190.8\text{ 分}$$

即模型 C 需达到约 **$1679$ Elo**（领先约 191 分）才能在对战中实现 3:1 的压倒性胜率。
{% enddetails %}

{% details 思考题 3：Pass@k 朴素估计量与无偏估计量的数值偏差对比 %}
**题目**：在某代码基准单道题上，模型独立采样 $n = 10$ 次，其中恰好有 $c = 2$ 次通过全部单元测试。请计算 $k = 5$ 时的：
1. 无偏估计量 $\widehat{\text{pass@}5}$；
2. 朴素插件估计量 $\widetilde{\text{pass@}5} = 1 - (1 - c/n)^5$；
3. 解释二者差异的方向与统计原因。

**参考解答**：

1. **无偏估计量**：

$$\widehat{\text{pass@}5} = 1 - \frac{\binom{10 - 2}{5}}{\binom{10}{5}} = 1 - \frac{\binom{8}{5}}{\binom{10}{5}} = 1 - \frac{56}{252} = 1 - \frac{2}{9} = \frac{7}{9} \approx 77.78\%$$

2. **朴素插件估计量**：经验通过率 $\hat{p} = 2/10 = 0.2$，代入：

$$\widetilde{\text{pass@}5} = 1 - (1 - 0.2)^5 = 1 - 0.8^5 = 1 - 0.32768 = 67.23\%$$

3. **偏差分析**：朴素估计量（67.23%）比无偏估计量（77.78%）低了 **10.55 个百分点**。这直接印证了 Jensen 不等式对凹函数 $g(p) = 1-(1-p)^5$ 的预测：由于 $\hat{p}$ 存在方差，直接代入非线性凹函数会产生系统性向下偏差（有放回近似忽略了“从有限样本中一旦抽到失败解，剩余样本中成功解比例会上升”的无放回修正）。
{% enddetails %}

{% details 思考题 4：可交换性污染检验的 p 值计算与边界局限 %}
**题目**：某研究团队对一个闭源 API 模型（开放 logprobs）检测某公开基准是否发生训练-测试污染。他们采用 Oren et al. (2023) 的可交换性置换检验，在原规范顺序之外独立生成了 $M = 999$ 个随机打乱排列，发现规范顺序的总对数似然严格高于其中 $997$ 个随机排列（仅有 $2$ 个随机排列的对数似然大于或等于规范顺序）。
1. 计算该检验的精确单侧 $p$ 值，并在 $\alpha = 0.01$ 显著性水平下给出统计结论；
2. 如果另一个模型确实在训练中加入了该测试集，但在构建预训练语料前对测试集按行进行了**全局随机打乱**，该检验还会有效吗？应如何补充防御？

**参考解答**：

1. **精确单侧 $p$ 值计算**：已知满足 $f(\pi_r) \ge f(\pi_0)$ 的随机排列数量为 $2$，代入公式：

$$p = \frac{1 + 2}{999 + 1} = \frac{3}{1000} = 0.003$$

由于 $p = 0.003 < \alpha = 0.01$，我们在 $99\%$ 置信水平下**拒绝原假设 $H_0$**，认为存在强统计证据表明模型在训练过程中记忆了该测试集的规范文件顺序（发生了训练-测试污染）。

2. **打乱顺序污染下的失效机制与补充防御**：若预训练数据在入库前对基准各行做了独立随机打乱，则“上一题紧跟下一题”的跨样本文件顺序信号被彻底抹除。模型虽记住了单条题目内容，但对规范顺序与随机顺序的联合似然不再存在系统差异，此时可交换性检验会**失去检验功效（出现假阴性）**。因此，实战中必须结合四重防线：
   - 样本内部改写/扰动一致性检验（例如更换多选题选项字母映射或数值常量）；
   - 推动模型发布方执行标准化训练-测试重叠披露规范；
   - 使用按时间动态更新的**新鲜基准（如 LiveCodeBench）**；
   - 保留永不公开的**私有评测集（Private Evals）**作为最终仲裁。
{% enddetails %}
