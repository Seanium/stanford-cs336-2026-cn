---
title: L13–L14 精学指南：预训练数据工程的算法原理、数学推导与前沿合成范式
---

在开源权重模型架构与训练基础设施高度趋同的今天，**数据工程（Data Engineering）是决定大语言模型能力边界的第一杠杆**。本精学版将 Lecture 13（数据源、采集与法律边界）与 Lecture 14（过滤、去重、配比与合成数据）重组为一条严密的**系统—概率—规模化**主线，并逐行展开课堂代码背后省略的四组核心数学推导。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 采集、转换与合规边界</div>
    <p>从在线服务到 WARC/WET、HTML/PDF 抽取、版权合理使用四要素与 Common Pile 纯许可语料边界。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 质量过滤的概率统一视图</div>
    <p>以 $R + T \to T'$ 统一 KenLM、fastText、DSIR 重要性重采样与 LLM 蒸馏，剖析阈值的尺度依赖效应。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. 亚线性去重的三大算法支柱</div>
    <p>严格推导 Bloom Filter 最优哈希数、MinHash Jaccard 无偏性、LSH 分带相变曲线与后缀数组子串去重。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 跨尺度配比与 2026 合成数据</div>
    <p>破解有限语料多轮过拟合（UniMax / Simulated Epoching），拆解 OpenThoughts、SWE-smith 与 SWE-Zero。</p>
  </div>
</div>

---

## 一、数据全景：三阶段演化、原始采集与版权约束

<span class="step-badge">Step 1</span> **从“大而粗”到“小而精”的训练数据演化**

模型训练的完整生命周期遵循一条清晰的“规模递减、密度递增”曲线：**预训练（Pre-training）**用数万亿至数十万亿网页/代码 Token 建立通用表征；**中期训练（Mid-training / Annealing）**在学习率退火期切入数百亿至数千亿高质数学/代码/合成语料（如 OLMo 2 的 **Dolmino**）；**后训练（Post-training）**用数十万至数千万条对话、推理轨迹与可验证奖励（RLVR）塑造指令遵循与推理能力。

![OLMo 2 中期训练（Dolmino）高质退火混合数据：在学习率衰减阶段切换至高密度精选与合成语料](/assets/images/olmo2-dolmino.png)

<div markdown="1" class="intuition-box">
<div class="box-label">工程核心机制 · 数据为什么是长尾问题</div>

与 Transformer 架构或 FlashAttention 算子不同，数据管线不存在“一劳永逸的通用公式”。数据遵循**在线服务 $\to$ 转储/抓取 $\to$ 转换/过滤/去重/配比**的物理链路：
- **网页抽取直接决定模型上限**：Common Crawl 提供原始 HTTP 响应 **WARC** 与官方预抽取文本 **WET**；DCLM 消融实验表明，跳过 WET 直接对 WARC 使用 `resiliparse` 或 `trafilatura` 抽取正文，可显著提升下游 MMLU 等基准准确率。
- **即便是顶级来源也非净土**：Wikipedia（截至 2026 年 5 月 6700 万条目、361 语种）虽有周期性 XML 转储，但在转储窗口前夕注入恶意编辑即可实现**数据投毒（Data Poisoning）**。

</div>

![DCLM 消融结果：WARC + Resiliparse/Trafilatura 抽取质量显著优于官方 WET 文件](/assets/images/dclm-wet.png)

<span class="step-badge">Step 2</span> **爬虫壁垒与版权法律红线**

由于动态 Web 应用、登录付费墙、`robots.txt` 与 Cloudflare 反爬机制叠加，主流数据集来源网站的爬虫拒绝率正急剧攀升（*Decline of Consent*）。在法律层面，美国《1976 年版权法》确立了“**固定于有形媒介即自动受保护**”的低门槛原则，意味着互联网绝大多数内容默认受版权保护，仅能通过**许可协议**（如 Creative Commons、商业授权）或**合理使用（Fair Use, Section 107）**获得合法依据。

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>合理使用四要素（Section 107）</h4>
    1. **使用目的与性质**：转化性使用（Transformative）与非商业用途占优；<br>
    2. **原作品性质**：事实性作品优于高创意虚构作品；<br>
    3. **使用数量与实质性**：摘录片段优于全本复制；<br>
    4. **潜在市场影响**：是否实质性替代原作品市场。
  </div>
  <div markdown="1" class="compare-card">
    <h4>2025–2026 标志性判例启示</h4>
    - **Bartz v. Anthropic**：简易判决认定“训练本身属合理使用”，但从影子图书馆下载**盗版副本明确违法**，最终以 **15 亿美元**和解。<br>
    - **Kadrey v. Meta**：本案中训练行为获判合理使用，但 BitTorrent 下载侵权仍在审理。<br>
    - **Common Pile / Comma**：8TB 纯宽松许可语料验证了合规路线可行性，但受制于总 Token 供给量与“许可洗白”难题。
  </div>
</div>

![主流数据集来源站点的 robots.txt 与 ToS 爬虫限制呈持续上升趋势](/assets/images/decline-consent.png)

![Common Pile（8TB 宽松许可语料）训练的 Comma 模型与主流开源模型对比](/assets/images/comma-results.png)

---

## 二、质量过滤与 DSIR 重要性重采样的统一概率框架

回顾 2019–2025 年预训练语料演进（C4 $\to$ The Pile $\to$ Gopher $\to$ RefinedWeb/FineWeb $\to$ Dolma $\to$ DCLM $\to$ Nemotron-CC），最显著的范式转向是从**纯手工规则（防模型偏置）**全面迈向**高速模型过滤 + LLM 蒸馏打分**。

![数据过滤统一架构：给定小规模高质量目标分布 T 与海量原始语料 R，筛选出既相似又具泛化性的子集 T'](/assets/images/raw-target-schema.png)

![DCLM 过滤对比：以 200K OpenHermes-2.5 + ELI5 为正例训练的 fastText 质量分类器全面领先传统方法](/assets/images/dclm-quality.png)

<div markdown="1" class="formula-card">
<div class="box-label">核心数学推导 1 · DSIR 重要性重采样与 KenLM / fastText 的统一概率等价性</div>

设原始语料 $R$ 采样自分布 $p_R(x)$，高质量目标语料 $T$ 采样自分布 $p_T(x)$。我们希望仅通过对 $R$ 中的样本加权采样，使选中子集 $T'$ 逼近目标分布 $p_T(x)$。

**1. DSIR 重要性重采样（Importance Resampling）的无偏性**

对任意测试函数（如语言模型交叉熵损失）$f(x)$，目标分布下的期望可改写为原始分布下的加权期望：

$$\mathbb{E}_{x \sim p_T}[f(x)] = \int f(x) p_T(x)\,dx = \int f(x) \frac{p_T(x)}{p_R(x)} p_R(x)\,dx = \mathbb{E}_{x \sim p_R}\bigl[w(x) f(x)\bigr]$$

其中**重要性权重（Importance Weight）**定义为似然比：

$$w(x) = \frac{p_T(x)}{p_R(x)}$$

在 DSIR（Xie 等，2023）中，直接估计完整文本的概率密度不可行，因此将文档 $x$ 映射到哈希化的 $n$-gram 特征空间 $z(x) \in \mathbb{N}^d$，分别在 $T$ 与 $R$ 上拟合轻量级多项分布 $\hat{p}_T(z)$ 与 $\hat{p}_R(z)$，计算对数重要性权重：

$$\log \hat{w}(x) = \sum_{j=1}^d z_j(x) \log \frac{\hat{p}_{T,j}}{\hat{p}_{R,j}}$$

从原始语料 $R = \{x_1, \dots, x_N\}$ 中按归一化权重 $\tilde{w}_i = \frac{\hat{w}(x_i)}{\sum_{l=1}^N \hat{w}(x_l)}$ 进行重采样，当 $N \to \infty$ 时，重采样得到的样本分布严格收敛于 $\hat{p}_T$。

**2. 与判别分类器（fastText）及生成模型（KenLM）的严格联系**

若构造二分类任务：令标签 $y=1$ 代表来自 $T$（先验 $\pi = P(y=1)$），$y=0$ 代表来自 $R$（先验 $1-\pi$）。由 Bayes 定理，判别分类器估计的后验概率 $p(T \mid x) = P(y=1 \mid x)$ 满足**后验赔率（Posterior Odds）**恒等式：

$$\frac{p(T \mid x)}{1 - p(T \mid x)} = \frac{p(T \mid x)}{p(R \mid x)} = \frac{\pi}{1 - \pi} \cdot \frac{p_T(x)}{p_R(x)} = \frac{\pi}{1 - \pi} \cdot w(x)$$

这一等式彻底打通了三类主流过滤方法：
- **fastText / 线性分类器（DCLM、GPT-3、LLaMA）**：其单调变换后的后验赔率与 DSIR 似然比 $w(x)$ **完全等价**（仅差常数先验因子 $\frac{\pi}{1-\pi}$）；
- **KenLM 生成式打分（CCNet、OpenMathText）**：直接用 $\text{score}(x) = p_T(x)$，相当于忽略了分母 $p_R(x)$。这解释了为何纯 KenLM 往往偏爱短而平淡的高频句式（$p_R(x)$ 也很大），而判别分类器与 DSIR 通过除以 $p_R(x)$ 自动惩罚原始网页中泛滥的模板套话！

</div>

<span class="step-badge">Step 3</span> **过滤阈值的尺度依赖与工程组合**

过滤并非越严格越好。如图所示，最优保留比例直接受限于目标训练总 Token 数 $D$：短训练适合保留 top 10% 顶尖质量子集（如 phi-1 用 GPT-4 蒸馏筛选代码使 1.3B 模型在 36K 步超越全量 96K 步）；而在万亿级长训练中，DCLM/FineWeb-Edu 丢弃 90% 数据会导致高质量 Token 供给不足，因此 **Nemotron-CC** 改用高召回 `jusText`、集成多分类器并引入 LLM 合成改写，将高质量池扩展至 6.3T Tokens。

![数据过滤阈值的尺度依赖规律：随着训练算力与 Token 预算增大，最优过滤阈值必须相应放宽以避免过度重复遍历](/assets/images/data-filtering-scale.png)

---

## 三、亚线性去重算法的三大核心数学推导

全量语料两两比较需要 $O(N^2)$ 时间，对 $10^{10}$ 篇文档而言是 $10^{20}$ 次比较。现代数据工程依靠三大概率与索引结构将复杂度压至近线性时间 $O(N)$：**布隆过滤器**（精确成员查询）、**MinHash + LSH**（近似集合去重）与**后缀数组**（任意长度子串去重）。

### 3.1 布隆过滤器（Bloom Filter）：最优哈希数与内存账本

Dolma 在 3T Token 规模下采用布隆过滤器执行流式精确去重。其核心工程问题是：**给定元素数量 $n$ 与容忍假阳性率 $\varepsilon$，需要多少比特内存 $m$ 以及多少个哈希函数 $k$？**

<div markdown="1" class="formula-card">
<div class="box-label">核心数学推导 2 · Bloom Filter 假阳性率、最优哈希数 $k^*$ 与每元素比特开销</div>

设布隆过滤器拥有长度为 $m$ 的初始全 0 位数组，以及 $k$ 个相互独立的均匀随机哈希函数 $h_1, \dots, h_k : \mathcal{U} \to \{0, \dots, m-1\}$。向其中依次插入 $n$ 个不同元素（共执行 $kn$ 次随机置位）。

**步骤 1：单个比特在插入 $n$ 个元素后仍为 0 的概率**

每次置位不命中某固定比特的概率为 $1 - \frac{1}{m}$，经 $kn$ 次独立置位后，该比特仍为 0 的概率为：

$$p_0 = \left(1 - \frac{1}{m}\right)^{kn} = \left[\left(1 - \frac{1}{m}\right)^m\right]^{kn/m} \approx e^{-kn/m}$$

**步骤 2：新元素发生假阳性（False Positive）的概率**

查询一个未见元素时，仅当其 $k$ 个哈希位置**全部**为 1 才会误判为“已存在”。近似视各位独立，假阳性率为：

$$p_{\text{FP}}(k) \approx \bigl(1 - p_0\bigr)^k = \left(1 - e^{-kn/m}\right)^k$$

**步骤 3：对 $k$ 求极值得到最优哈希数 $k^*$**

取对数 $g(k) = \ln p_{\text{FP}}(k) = k \ln\bigl(1 - e^{-kn/m}\bigr)$。为简化求导，令 $u = e^{-kn/m} \in (0, 1)$，则 $k = -\frac{m}{n}\ln u$，代入得：

$$g(u) = -\frac{m}{n} \ln(u)\,\ln(1 - u)$$

由对称性 $\ln(u)\ln(1-u)$ 在 $u = \frac{1}{2}$ 处取得极大值（即 $g(u)$ 取得极小值），可由一阶导验证：

$$\frac{dg}{du} = -\frac{m}{n}\left(\frac{\ln(1-u)}{u} - \frac{\ln u}{1-u}\right) = 0 \iff (1-u)\ln(1-u) = u\ln u \implies u^* = \frac{1}{2}$$

回代 $e^{-k^* n / m} = \frac{1}{2}$，立得最优哈希函数个数：

$$k^* = \frac{m}{n}\ln 2 \approx 0.693\,\frac{m}{n}$$

**物理含义**：最优配置恰好使位数组中 **0 与 1 各占 50%**（单个比特的香农熵最大化，信息承载效率最高）。

**步骤 4：最小假阳性率与每元素比特数**

将 $u^* = \frac{1}{2}$ 与 $k^* = \frac{m}{n}\ln 2$ 代回，最小假阳性率为：

$$p_{\text{FP}}^* = \left(\frac{1}{2}\right)^{k^*} = \left(\frac{1}{2}\right)^{\frac{m}{n}\ln 2} \approx (0.6185)^{m/n}$$

反解目标假阳性率 $\varepsilon$ 所需的每元素比特数：

$$\frac{m}{n} = \frac{\log_2(1/\varepsilon)}{\ln 2} \approx 1.4427\,\log_2\!\left(\frac{1}{\varepsilon}\right)$$

**工程尺度核算**：若对 $n = 10^{10}$（100 亿）条网页/段落去重，要求假阳性率 $\varepsilon = 10^{-4}$（万分之一），则每条记录仅需 $1.4427 \times \log_2(10^4) \approx 19.2\text{ bits}$，总内存仅需 $10^{10} \times 19.2 / 8 \approx \mathbf{24\text{ GB}}$（单机内存即可容纳），相比直接存储 64-bit 哈希集合或原文节省数倍至数十倍空间！

</div>

### 3.2 MinHash：Jaccard 相似度的无偏估计证明

为识别“仅改动年份/作者名的 MIT 协议”或“微调排版的转载网页”，我们将文档规范化后切分为 $n$-gram 集合 $A, B \subseteq \mathcal{U}$，以 Jaccard 相似度 $J(A, B) = \frac{|A \cap B|}{|A \cup B|}$ 度量重叠度。

<div markdown="1" class="formula-card">
<div class="box-label">核心数学推导 3 · MinHash 无偏性 $\Pr[h_{\min}(A) = h_{\min}(B)] = J(A, B)$ 与估计方差</div>

令 $\pi$ 为全集 $\mathcal{U}$ 上的一个均匀随机全排列（工程中由带随机种子的哈希函数 `mmh3.hash(x, seed)` 诱导），定义集合 $S$ 的 MinHash 签名为排列中第一个出现的属于 $S$ 的元素位置：

$$h_{\min}(S) = \min_{x \in S} \pi(x)$$

考虑集合 $A$ 与 $B$ 的特征矩阵（行对应元素 $x \in \mathcal{U}$，两列分别指示 $x \in A$ 与 $x \in B$），所有行严格划分为四类互斥类型：

| 行类型 | 是否属于 $A$ | 是否属于 $B$ | 行数 |
| :--- | :---: | :---: | :---: |
| **Type 11** | 1 | 1 | $c_{11} = |A \cap B|$ |
| **Type 10** | 1 | 0 | $c_{10} = |A \setminus B|$ |
| **Type 01** | 0 | 1 | $c_{01} = |B \setminus A|$ |
| **Type 00** | 0 | 0 | $c_{00}$ |

**证明**：按随机排列 $\pi$ 从小到大扫描所有行。Type 00 的行既不属于 $A$ 也不属于 $B$，对 $h_{\min}(A)$ 与 $h_{\min}(B)$ 均无影响，可以直接忽略。现在只看属于并集 $A \cup B$ 的 $c_{11} + c_{10} + c_{01} = |A \cup B|$ 行：
- 由于 $\pi$ 是均匀随机排列，并集 $A \cup B$ 中的任意一行成为**第一行（排名最小）**的概率完全相等，均为 $\frac{1}{|A \cup B|}$；
- 若第一行属于 **Type 11**（即同时在 $A$ 和 $B$ 中），则它同时成为 $A$ 与 $B$ 的最小元素，故 $h_{\min}(A) = h_{\min}(B)$；
- 若第一行属于 **Type 10**，则该元素成为 $A$ 的最小值，但不在 $B$ 中，因此 $B$ 的最小值必然排在其后，故 $h_{\min}(A) < h_{\min}(B)$（不相等）；
- 若第一行属于 **Type 01**，同理必有 $h_{\min}(A) > h_{\min}(B)$（不相等）。

综上所述，两集合 MinHash 相等的充要条件恰好是“$A \cup B$ 中排在最前的元素落在 $A \cap B$ 内”：

$$\Pr\bigl[h_{\min}(A) = h_{\min}(B)\bigr] = \frac{c_{11}}{c_{11} + c_{10} + c_{01}} = \frac{|A \cap B|}{|A \cup B|} = J(A, B) \qquad \blacksquare$$

**方差分析**：取 $k$ 个独立随机哈希函数构造签名向量，经验估计量 $\hat{J} = \frac{1}{k}\sum_{i=1}^k \mathbb{I}[h_{\min}^{(i)}(A) = h_{\min}^{(i)}(B)]$ 服从缩放二项分布，故无偏且方差为：

$$\operatorname{Var}(\hat{J}) = \frac{J(1 - J)}{k} \le \frac{1}{4k}$$

例如当 $k = 100$ 时，标准差上限仅为 $\frac{1}{2\sqrt{100}} = 0.05$；当 $k = 1000$ 时标准差上限降至 $0.0158$。

</div>

### 3.3 LSH 分带（Banding）：S 曲线跃变阈值与精确度/召回率权衡

单次 MinHash 的碰撞概率是线性函数 $s = J(A, B)$，无法直接实现“$s \ge t$ 几乎必碰、$s < t$ 几乎不碰”的阶跃筛选。LSH 通过把长度为 $n = b \cdot r$ 的签名切分为 $b$ 个波段（每段 $r$ 行），构造“**段内全等（AND）+ 段间任一（OR）**”逻辑门来锐化概率曲线。

<div markdown="1" class="formula-card">
<div class="box-label">核心数学推导 4 · LSH 碰撞概率 $f(s) = 1 - (1 - s^r)^b$、相变阈值与斜率分析</div>

设两篇文档的真实 Jaccard 相似度为 $s \in [0, 1]$，各行哈希相互独立：

1. **单个固定波段完全匹配（AND）的概率**：波段内全部 $r$ 行必须同时相等，概率为 $s^r$；
2. **单个固定波段不匹配的概率**：$1 - s^r$；
3. **全部 $b$ 个波段均不匹配的概率**：$(1 - s^r)^b$；
4. **至少有一个波段匹配（OR，即触发 LSH 候选碰撞）的概率**：

$$f(s) = 1 - (1 - s^r)^b$$

**跃变阈值（Phase Transition Threshold）推导**

令单段匹配概率恰好等于波段数的倒数 $s^r = \frac{1}{b}$，解得近似相变阈值：

$$t = \left(\frac{1}{b}\right)^{1/r}$$

检验 $s = t$ 处的碰撞概率：

$$f(t) = 1 - \left(1 - \frac{1}{b}\right)^b \xrightarrow{b \text{ 较大}} 1 - e^{-1} \approx 0.6321$$

**曲线陡峭度（导数斜率）推导**

对 $f(s)$ 求一阶导数以衡量 S 曲线在阈值 $t$ 处的锐利程度：

$$f'(s) = b\,r\,s^{r-1}\,(1 - s^r)^{b-1}$$

代入 $s = t = (1/b)^{1/r}$（即 $t^r = 1/b$）：

$$f'(t) = b\,r\,\frac{t^r}{t}\left(1 - \frac{1}{b}\right)^{b-1} = \frac{r}{t}\left(1 - \frac{1}{b}\right)^{b-1} \approx \frac{r}{e \cdot t}$$

这一闭式斜率揭示了调参的全部工程规律：
- **增大 $r$（固定 $b$）**：阈值 $t = (1/b)^{1/r}$ **右移**（更难匹配，假阳性 FP 剧降），且斜率 $f'(t) \propto r/t$ 变大，S 曲线更接近理想阶跃函数；
- **增大 $b$（固定 $r$）**：阈值 $t$ **左移**（更易匹配，假阴性 FN 剧降、召回率提升），但候选桶碰撞数增加、后续精确校验开销上升；
- **固定签名总长 $n = br$**：增大 $b$ 必然减小 $r$，导致阈值显著左移（召回率 ↑、精度 ↓）；只有同时增大总哈希数 $n$，才能在不移动阈值 $t$ 的前提下把过渡带压得更窄。

**实测参数对照**：
- Lee 等（2021）使用 $n = 9000, b = 20, r = 450$ $\implies$ $t = (1/20)^{1/450} \approx \mathbf{0.9934}$，几乎只捕获极高重叠文档，且过渡区极窄（$f'(t) \approx 166$）；
- 常见文档去重配置 $n = 128, b = 16, r = 8$ $\implies$ $t = (1/16)^{1/8} = 2^{-1/2} \approx \mathbf{0.707}$；$b = 8, r = 16$ $\implies$ $t = (1/8)^{1/16} \approx \mathbf{0.878}$。

</div>

<div markdown="1" class="intuition-box">
<div class="box-label">系统工程补充 · 传递聚类与后缀数组子串去重</div>

1. **为什么 LSH 之后还需要精确 Jaccard 复核 + 并查集（Union-Find）？**
   LSH 仅产出候选重复对，仍存在少量低于阈值的假阳性碰撞；工程上对候选对计算精确 $n$-gram Jaccard 过滤假阳性，再将确认的边加入并查集求**连通分量**——若 $A \sim B$ 且 $B \sim C$，则 $\{A, B, C\}$ 合并为同一簇，随机仅保留 1 篇。
2. **文档级去重漏掉局部重复怎么办？**
   当两篇长文章仅共享一段 200 词的法律声明或评测题干时，文档级 Jaccard 很低，MinHash 会漏检。此时采用**后缀数组（Suffix Array）**在线性/近线性时间内排序语料所有后缀并扫描相邻最长公共前缀（LCP），即可精准切除任意位置的超长精确重复子串（如 $\ge 50$ Tokens）。

</div>

---

## 四、多源数据配比、跨尺度迁移与模拟重复（Simulated Epoching）

当清洗与去重完成后，我们面对的是数十个规模悬殊、质量各异的数据源（例如 Common Crawl 10T vs Wikipedia/精选论文 10B）。如何求解最优采样分布 $p(s)$？

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>启发式与约束基线</h4>
    - **Vibes / Uniform / Proportional / 幂律 $N_s^\alpha$**：难以平衡质量与稀缺源过拟合。<br>
    - **UniMax**：在趋近均匀分布的同时施加硬性轮数上限 $p(s)\cdot D_{\text{train}} / N_s \le C$，防止小数据源被过度反复采样。
  </div>
  <div markdown="1" class="compare-card">
    <h4>自动化优化方法</h4>
    - **DoReMi**：用小规模 Group DRO 代理模型最大化最差领域相对参考模型的超额损失，再将域权重迁移至大模型。<br>
    - **RegMix**：从 Dirichlet 采样多种配比 $\to$ 小模型实测验证损失 $\to$ 训练梯度提升树/线性回归代理预测最优配比。
  </div>
</div>

![RegMix 代理回归配比优化框架：在小规模代理运行上拟合“配比 → 损失”映射并求解最优混合比例](/assets/images/regmix.png)

![主流数据配比优化方法对比与小规模到大模型的迁移权衡](/assets/images/data-mixing-methods.png)

<div markdown="1" class="intuition-box">
<div class="box-label">关键陷阱 · 小规模代理实验的 Epoching 尺度失配与 Simulated Epoching 解法</div>

假设低质源 $N_{\text{low}} = 10\text{T}$，高质源 $N_{\text{high}} = 10\text{B}$：
- 若小规模代理实验训练 $D_{\text{small}} = 10\text{B}$，给高质源配 $p_{\text{high}} = 0.9$ 仅遍历 $0.9$ 个 Epoch，代理损失极低；
- 直接迁移至 $D_{\text{large}} = 1\text{T}$ 正式训练时，同一配比将把高质源重复遍历 **90 个 Epoch**，导致灾难性过拟合！

**Simulated Epoching（2025）** 的解法直击本质：在运行小规模代理实验前，将**每一个数据源的可用池都按缩放比 $r = D_{\text{small}} / D_{\text{large}}$ 等比例下采样**（如缩至 $1\%$，使高质源变为 $100\text{M}$）。此时，任何在正式训练中会触发 $E$ 轮重复的配比，在小规模代理实验中**恰好同样触发 $E$ 轮重复**：

$$E_{\text{small}}(s) = \frac{p(s) \cdot D_{\text{small}}}{r \cdot N_s} = \frac{p(s) \cdot (r \cdot D_{\text{large}})}{r \cdot N_s} = \frac{p(s) \cdot D_{\text{large}}}{N_s} = E_{\text{large}}(s)$$

由此保证小规模寻优过程真实承受与全量训练完全相同的过拟合惩罚。

</div>

---

## 五、2026 前沿合成数据工程：推理蒸馏与无执行 SWE 轨迹

随着高质人类语料趋近存量边界，合成数据已贯穿预训练与后训练：预训练侧以 **Nemotron-CC** 为代表，对低质网页做 LLM 改写、对高质网页生成合成 QA；后训练侧则围绕“**环境 + 任务提示 + 强教师轨迹 + 过滤**”形成三大核心突破：

![OpenThoughts 1.2M 推理轨迹合成管线：揭示了“更强模型未必是更好教师”等关键消融结论](/assets/images/openthoughts-pipeline.png)

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>推理轨迹蒸馏：OpenThoughts</h4>
    - **规模**：1.2M 样本、27 个题源（数学/代码/科学）。<br>
    - **反直觉发现**：**QwQ-32B** 作为教师优于更强的 **DeepSeek-R1**；每题采样 16 条轨迹显著提效；小而精题源（OpenMath-2-Math）胜过大而杂题库；单纯答案过滤未必有益。
  </div>
  <div markdown="1" class="compare-card">
    <h4>半合成 & 自动环境：SWE-smith / rebench</h4>
    - **SWE-smith**：在 **128 个**配好环境的真实仓库中用 LM 批量注入 Bug，低成本裂变出 **50K** 可验证任务。<br>
    - **SWE-rebench**：用 Qwen2.5-72B-Instruct 自动为 450K GitHub PR 安装依赖并评质，产出 **21K** Python 交互任务。
  </div>
</div>

![SWE-smith 半合成任务生成机制与 SWE-rebench 自动化依赖构建](/assets/images/swe-smith.png)

<span class="step-badge">Step 4</span> **SWE-Zero（2026）：无执行反馈打破 Docker 规模瓶颈**

软件工程任务的最大基础设施痛点是为数万个历史仓库维护可运行 Docker 镜像。**SWE-Zero** 发现前沿代码模型内部已经学会了代码语义的“世界模型”，即使没有沙箱执行反馈也能高比例正确解出真实 PR。于是团队基于 **15 万个真实 GitHub PR** 与 OpenHands 脚手架（**务必剥离未来 Git 提交历史防止 agent 通过 `git log` 作弊即 git hacking**），由 Qwen3-Coder-480B 蒸馏出 **30 万条无执行轨迹**（并结合 1.3 万条带执行反馈的 **SWE-Hero**）。最新开源的 **SWE-ZERO-12M-trajectories** 更将其扩展至 **1200 万条轨迹**（在 SWE-rebench-v2 的 32K 可执行 + 120K 不可执行任务上以 `mini-coder-1.7b` 大规模采样），确立了代码代理数据的新扩展路径。

![SWE-Zero 核心实验：基于 300K 无执行代理轨迹（搭配 13K SWE-Hero）在 SWE 基准上取得强劲表现](/assets/images/swezero-results.png)

<div markdown="1" class="takeaway">
**全章精要回顾**：优质数据工程是“概率建模 + 亚线性算法 + 跨尺度系统校验”的结合体——用 $R+T \to T'$ 与 DSIR 似然比选出高信息密度样本，用 Bloom Filter / MinHash+LSH / 后缀数组消除重复与记忆隐患，用 Simulated Epoching 保障配比跨尺度迁移，并以 OpenThoughts 与 SWE-Zero 式合成轨迹突破人类存量语料天花板。
</div>

---

## 六、定量自测思考题

{% details 思考题 1：LSH 分带参数 $(b, r)$ 与假阳性 / 假阴性定量计算 %}
**题目**：某预训练去重管线使用 $n = 120$ 个独立 MinHash 哈希函数，考虑两种 LSH 分带方案：
- 方案 A：$b = 20, r = 6$
- 方案 B：$b = 12, r = 10$

请计算：（1）两种方案的相变阈值 $t = (1/b)^{1/r}$；（2）若两篇模板文档真实 Jaccard 相似度为 $s_1 = 0.85$（应去重的近似重复），以及两篇无关文档真实相似度为 $s_2 = 0.50$（不应去重），分别计算两种方案下的碰撞概率 $f(s) = 1 - (1 - s^r)^b$，并判断哪种方案更适合设定在 $0.8$ 附近的去重阈值。

**解答**：

1. **相变阈值 $t = (1/b)^{1/r}$**：
   - 方案 A：$t_A = (1/20)^{1/6} = 20^{-1/6} \approx \mathbf{0.607}$
   - 方案 B：$t_B = (1/12)^{1/10} = 12^{-1/10} \approx \mathbf{0.780}$

2. **碰撞概率 $f(s) = 1 - (1 - s^r)^b$**：
   - 对真重复对 $s_1 = 0.85$（期望高召回）：
     - 方案 A：$0.85^6 \approx 0.3771$，$f_A(0.85) = 1 - (1 - 0.3771)^{20} \approx 1 - 7.4 \times 10^{-5} \approx \mathbf{0.9999}$
     - 方案 B：$0.85^{10} \approx 0.1969$，$f_B(0.85) = 1 - (1 - 0.1969)^{12} \approx 1 - 0.0717 \approx \mathbf{0.9283}$
   - 对非重复对 $s_2 = 0.50$（期望低假阳性）：
     - 方案 A：$0.50^6 = 1/64 \approx 0.01563$，$f_A(0.50) = 1 - (1 - 0.01563)^{20} \approx \mathbf{0.2702}$（27% 的低相似度文档对会误碰撞进候选桶！）
     - 方案 B：$0.50^{10} = 1/1024 \approx 9.77 \times 10^{-4}$，$f_B(0.50) = 1 - (1 - 9.77 \times 10^{-4})^{12} \approx \mathbf{0.0117}$（仅 1.17% 误碰撞）

**结论**：目标阈值为 $0.8$ 时，**方案 B（$b=12, r=10$）明显更优**。它在保持 92.8% 高召回的同时将 $s=0.5$ 处的假阳性候选对数量压低了 **23 倍**，大幅降低了后续精确 Jaccard 复核的计算开销。
{% enddetails %}

{% details 思考题 2：百亿级语料 Bloom Filter 内存与最优哈希函数数核算 %}
**题目**：参考 Dolma 的流式精确去重场景，假设你需要对 $n = 2 \times 10^{10}$（200 亿）条去重段落构建一个单机内存可容纳的 Bloom Filter，要求假阳性率严格不超过 $\varepsilon = 10^{-5}$。请计算：（1）至少需要多少 GiB 内存？（2）应配置多少个独立哈希函数 $k^*$？（3）若出于吞吐考虑强行将哈希数减半为 $k = k^*/2$（内存 $m$ 不变），假阳性率会恶化到多少？

**解答**：

1. **所需内存 $m$**：
   由推导结论 $\frac{m}{n} = \frac{\log_2(1/\varepsilon)}{\ln 2}$，代入 $\varepsilon = 10^{-5}$：

   $$\log_2(10^5) = 5 \log_2(10) \approx 5 \times 3.32193 = 16.6096$$

   $$\frac{m}{n} = \frac{16.6096}{0.69315} \approx 23.963 \text{ bits/element}$$

   总比特数 $m \approx 2 \times 10^{10} \times 23.963 \approx 4.793 \times 10^{11}\text{ bits}$，换算为 GiB（除以 $8 \times 2^{30}$）：

   $$\text{Memory} = \frac{4.793 \times 10^{11}}{8 \times 1024^3} \approx \mathbf{55.8\text{ GiB}}$$

2. **最优哈希函数数 $k^*$**：

   $$k^* = \frac{m}{n}\ln 2 = \log_2(1/\varepsilon) \approx 16.61 \implies \text{取整 } k^* = \mathbf{17}$$

3. **减半至 $k = 8$（近似 $k^*/2$）时的假阳性率**：
   此时 $kn/m \approx 8 / 23.963 \approx 0.3338$，单比特为 1 的概率为 $1 - e^{-0.3338} \approx 0.2838$，于是：

   $$p_{\text{FP}}(8) \approx (0.2838)^8 \approx \mathbf{4.22 \times 10^{-5}}$$

   即假阳性率恶化了约 **4.2 倍**（不过每次查询的哈希计算开销减半，工程中若 CPU 哈希成为瓶颈，略微增加少许内存并减小 $k$ 往往是划算的权衡）。
{% enddetails %}

{% details 思考题 3：有限数据源多轮过拟合与 Simulated Epoching 缩放校验 %}
**题目**：某团队计划正式训练 $D_{\text{large}} = 2\text{T}$ Tokens，手头有三个数据源：通用网页 $N_{\text{web}} = 12\text{T}$、代码 $N_{\text{code}} = 400\text{B}$、高质百科与教材 $N_{\text{hq}} = 25\text{B}$。
（1）若团队在 $D_{\text{small}} = 20\text{B}$ 的小规模 RegMix 代理实验中未做下采样，搜得配比 $p = (0.45, 0.35, 0.20)$，计算该配比在代理实验与正式 2T 训练中各数据源分别经历多少个 Epoch？
（2）若采用 UniMax 策略，强制每个数据源的重复轮数上限 $C = 4$，求高质源 $N_{\text{hq}}$ 允许的最大采样权重 $p_{\text{hq}}^{\max}$；
（3）若使用 **Simulated Epoching** 在 $D_{\text{small}} = 20\text{B}$ 上忠实复现 2T 训练的重复压力，三个数据源应分别下采样至多少 Token？

**解答**：

1. **各源 Epoch 数对比**：$E(s) = \frac{p(s)\cdot D}{N_s}$。
   - **小规模代理（$D_{\text{small}} = 20\text{B}$）**：
     - Web：$\frac{0.45 \times 20\text{B}}{12\text{T}} = 0.00075$ epochs
     - Code：$\frac{0.35 \times 20\text{B}}{400\text{B}} = 0.0175$ epochs
     - HQ：$\frac{0.20 \times 20\text{B}}{25\text{B}} = \mathbf{0.16}$ epochs（完全未重复，代理模型完全察觉不到过拟合）
   - **正式训练（$D_{\text{large}} = 2\text{T}$）**：
     - Web：$\frac{0.45 \times 2\text{T}}{12\text{T}} = 0.075$ epochs
     - Code：$\frac{0.35 \times 2\text{T}}{400\text{B}} = 1.75$ epochs
     - HQ：$\frac{0.20 \times 2\text{T}}{25\text{B}} = \mathbf{16.0}$ epochs（严重超出 4 Epoch 临界区，引发过拟合！）

2. **UniMax 轮数上限 $C = 4$ 下的最大权重**：

   $$\frac{p_{\text{hq}}^{\max} \cdot 2\text{T}}{25\text{B}} \le 4 \implies p_{\text{hq}}^{\max} = \frac{4 \times 25\text{B}}{2000\text{B}} = \mathbf{0.05\ (5\%)}$$

3. **Simulated Epoching 下采样规模**：
   缩放比 $r = \frac{D_{\text{small}}}{D_{\text{large}}} = \frac{20\text{B}}{2\text{T}} = 0.01\ (1\%)$。将三个数据源池等比缩至 $1\%$：
   - $N_{\text{web}}' = 12\text{T} \times 0.01 = \mathbf{120\text{B}}$
   - $N_{\text{code}}' = 400\text{B} \times 0.01 = \mathbf{4\text{B}}$
   - $N_{\text{hq}}' = 25\text{B} \times 0.01 = \mathbf{250\text{M}}$

   检验：在 20B 代理运行中若仍分配 $p_{\text{hq}} = 0.20$，高质源将被遍历 $\frac{0.20 \times 20\text{B}}{250\text{M}} = 16.0$ epochs，与正式 2T 训练完全一致！
{% enddetails %}

{% details 思考题 4：fastText 质量分类器先验偏移与 DSIR 似然比换算 %}
**题目**：按照 DCLM 的做法，你使用 20 万条高质量正例 $T$ 与 20 万条原始网页负例 $R$（即训练集先验 $\pi = 0.5$）训练了一个校准良好的 fastText 二分类器，输出后验概率 $p(T \mid x)$。
（1）若某文档 $x_A$ 得分为 $p(T \mid x_A) = 0.90$，另一文档 $x_B$ 得分为 $p(T \mid x_B) = 0.50$，求两者对应的 DSIR 重要性权重比值 $w(x_A) / w(x_B)$；
（2）如果在训练分类器时改为采用不平衡采样（20 万正例 vs 180 万负例，即 $\pi' = 0.1$），同一个文档 $x_A$ 在新分类器下的校准后验概率 $p'(T \mid x_A)$ 会变为多少？这说明在调整训练集正负比例时应如何调整过滤阈值？

**解答**：

1. **DSIR 重要性权重比值**：
   由推导结论 $\frac{p(T \mid x)}{1 - p(T \mid x)} = \frac{\pi}{1 - \pi} w(x)$。当 $\pi = 0.5$ 时，$\frac{\pi}{1 - \pi} = 1$，故 $w(x) = \frac{p(T \mid x)}{1 - p(T \mid x)}$：
   - $w(x_A) = \frac{0.90}{1 - 0.90} = 9.0$
   - $w(x_B) = \frac{0.50}{1 - 0.50} = 1.0$
   - 权重比值：$\frac{w(x_A)}{w(x_B)} = \mathbf{9.0}$。注意这远大于直接用概率相除得到的 $0.90 / 0.50 = 1.8$——在概率接近 1 的区域，后验赔率（似然比）对质量的区分度呈非线性放大。

2. **不平衡先验 $\pi' = 0.1$ 下的新后验概率**：
   文档本身的似然比 $w(x_A) = 9.0$ 与训练集抽样比例无关，代入新先验赔率 $\frac{\pi'}{1 - \pi'} = \frac{0.1}{0.9} = \frac{1}{9}$：

   $$\frac{p'(T \mid x_A)}{1 - p'(T \mid x_A)} = \frac{1}{9} \times 9.0 = 1.0 \implies p'(T \mid x_A) = \mathbf{0.50}$$

**工程启示**：改变正负样本比例只会平移对数几率（logit）的截距项 $\log\frac{\pi}{1-\pi}$，**不会改变文档之间的相对排序**；因此在大规模语料过滤中，应依据**目标保留分位数（Top-$q\%$）**而非写死的绝对概率阈值（如硬编码 `0.5`）来截断语料！
{% enddetails %}
