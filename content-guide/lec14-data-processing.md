在大型语言模型系统栈中，算力与集群并行架构决定“**能以多快速度优化模型**”，而数据处理流水线决定“**参数优化的收敛上限在哪里**”。本精学版深入剖析 Lecture 14 的四大算法与系统支柱——**高质量过滤的吞吐经济学**、**布隆过滤器容量最优化证明**、**MinHash + LSH S 曲线相变数学与分布式两阶段去重架构**，以及**尺度感知的数据配比与合成轨迹工程**，帮助建立可直接指导 Assignment 4 及工业级 TB/PB 语料管线设计的硬核直觉。

---

## 一、系统全景与学习地图（Context & Learning Map）

Lecture 14 处于课程数据工程单元的核心枢纽：上游承接 **Lecture 13**（Common Crawl WARC/WET、GitHub Archive、arXiv 等原始来源与版权边界），下游直接决定 **Lecture 15**（Mid-training 退火、SFT 与 RLHF）的模型底座质量，并在 **Assignment 4** 中以可运行的 WARC 清洗与 MinHash LSH 去重代码落地。

```text
[L13 原始多源归档: WARC / PDF / GitHub]
        │
        ▼ (1) Transformation: 规则抽取 (trafilatura / resiliparse / jusText) & VLM OCR (RolmOCR)
        │     解决痛点: 清除 HTML 样板噪点、修复截断 PDF、最小化线性化信息损耗
        ▼
[原始文本流 R (~240T tokens)]
        │
        ▼ (2) Filtering: fastText / KenLM / DSIR  ──◄── 少量高质量目标分布 T (10^5~10^6 样本)
        │     解决痛点: CPU 级高吞吐筛选（规避 70B LLM 打标的百万级 GPU 小时算力墙）
        ▼
[高质量候选集 T' (~3.8T–15T tokens)]
        │
        ▼ (3) Deduplication: Bloom Filter (精确) + MinHash LSH + Union-Find (近似)
        │     解决痛点: 将 O(N^2) 两两比对降维至 O(N) 线性扫描，消除冗余计算与记忆背诵
        ▼
[去重后多领域纯净语料池]
        │
        ▼ (4) Data Mixing: UniMax / RegMix / OLMix + Simulated Epoching
        │     解决痛点: 平衡小尺度代理实验与大尺度训练的 Epoch 过拟合错位
        ▼
[Pre-training / Mid-training 混合流]  ──►  (5) Post-training Synthetic: OpenThoughts / SWE-Zero
```

这一整套流程本质上在同时求解两个底层工程约束：
1. **信噪比约束**：Web 语料中超过 80%–90% 是导航模板、SEO 垃圾、机器翻译和重复商品页；不经筛选直接训练会把 Scaling Law 的有效算力白白浪费在低信息密度 Token 上。
2. **可扩展性约束**：面对百亿级文档（$N \sim 10^{10}$）和十万亿级 Token（$D \sim 10^{13}$），任何时间复杂度高于 $O(N \log N)$ 或内存占用超过线性字节数的算子，以及任何需要重型 GPU 推理的全量打标方案，都会在集群成本墙面前彻底崩溃。

---

## 二、吞吐经济学：FastText / KenLM / DSIR vs. 70B LLM 分类器

在 Lecture 14 的核心过滤框架中，给定高质量目标数据 $T$ 与海量原始数据 $R$，我们需要构造打分函数 $\text{score}(x)$ 从 $R$ 中捞出与 $T$ 相似但保持多样性的子集 $T'$。工程上最核心的架构决策是：**为什么不能直接用 GPT-4 或 70B 开源大模型给 15T tokens 的全量语料逐条打分？**

![原始数据 R 与目标数据 T 的筛选范式示意图](/assets/images/raw-target-schema.png)

### 2.1 15T Tokens 规模下的 FLOPs 与成本核算

假设我们要对 **15T tokens**（对应约 $1.5\times 10^{10} \sim 2\times 10^{10}$ 篇文档）执行单遍前向质量打分（仅 Prefill，无需自回归生成）：

1. **70B LLM 直接逐文档打分**：
   - 单 Token 前向计算量约为 $2N = 2 \times 70 \times 10^9 = 1.4 \times 10^{11}\text{ FLOPs/token}$；
   - 全量扫描 15T tokens 的理论前向总计算量为：
     $$
     C_{\text{score}} = 2 \times (70 \times 10^9) \times (15 \times 10^{12}) = 2.1 \times 10^{24}\text{ FLOPs}
     $$
   - 在单张 H100（BF16 峰值 $989\text{ TFLOPS}$，按高利用率 $45\%$ MFU 折算有效算力 $\approx 445\text{ TFLOPS}$）上，所需总卡时为：
     $$
     T_{\text{H100}} = \frac{2.1 \times 10^{24}}{4.45 \times 10^{14} \times 3600} \approx 1.31 \times 10^6\text{ GPU-hours}
     $$
   - 仅数据清洗打标就需要消耗**超过 130 万 H100 卡时**（按约 2 美元/卡时计，成本突破 **260 万美元**），这已经接近甚至超过某些中小规模基座模型预训练本身的算力预算！

2. **现代标准工业路线：强模型种子标注 + 轻量 CPU 分类器蒸馏**：
   这正是 **phi-1**、**FineWeb-Edu**、**DCLM** 与 **Nemotron-CC** 共同验证的范式：
   - **Step 1（昂贵但极小规模）**：仅抽取 $10^5 \sim 10^6$ 条文档（约数千万到数亿 tokens），由 GPT-4 或 Nemotron-340B-Instruct 生成高质量评分或教育价值标签，算力/API 成本控制在数百至数千美元；
   - **Step 2（蒸馏至轻量模型）**：
     - **fastText 线性词袋 + subword n-gram 分类器**（如 DCLM）：训练 $\text{score}(x) = p(T \mid x)$，单核 CPU 吞吐可达数十万词/秒，无 GPU 依赖；
     - **KenLM $n$-gram 语言模型**（如 CCNet、OpenMathText）：基于 Kneser-Ney 平滑估计 $p_T(x)$，计算复杂度仅取决于文档长度与查表延迟；
     - **DSIR（Data Selection via Importance Resampling）**：在 $n$-gram 哈希特征空间直接计算似然比 $w(x) = \hat{p}_T(x) / \hat{p}_R(x)$ 并执行重要性重采样，无需梯度训练即可防止“只抓表面关键词”的过拟合；
     - **小型 Encoder（如 MiniLM / RoBERTa / CodeGen Embedding + RF）**（如 FineWeb-Edu、phi-1）：计算量比 70B LLM 低 3～4 个数量级。
   - **Step 3（全量扫描）**：使用多核 CPU 集群跑满 fastText / KenLM / DSIR，在**数小时内、数百美元级成本**下完成 15T～240T tokens 的全量清洗。

| 过滤范式 | 代表管线 / 模型 | 打分原理 $\text{score}(x)$ | 硬件需求与吞吐量级 | 核心优缺点 |
| :--- | :--- | :--- | :--- | :--- |
| **启发式规则** | C4 / Gopher / FineWeb | 词长、标点、停用词、黑名单词表 | 纯 CPU 正则/字符串扫描（极快） | 零模型偏差，但难捕捉语义教育价值与行文连贯性 |
| **生成式 $n$-gram** | CCNet / OpenMathText (`KenLM`) | $\text{PPL}_T(x) = p_T(x)^{-1/\|x\|}$ | 纯 CPU 查表（极快，$O(\|x\|)$） | 擅长识别语法流畅度与领域文本（如 ProofPile 数学），但对长程逻辑不敏感 |
| **重要性重采样** | DSIR | 特征空间似然比 $\hat{p}_T(z)/\hat{p}_R(z)$ | 纯 CPU 哈希特征统计（极快） | 天然保持与目标分布 $T$ 一致的多样性，不易被少数高分模板垄断 |
| **线性/浅层判别器** | GPT-3 / LLaMA / **DCLM (`fastText`)** | $p(T \mid x) = \sigma(w^\top \phi(x))$ | 纯 CPU 向量均值 + 点积（极快） | DCLM 实证最强的低成本方案；若正负例差异过大易导致过窄过滤 |
| **蒸馏 Encoder** | phi-1 (CodeGen+RF) / FineWeb-Edu / Nemotron-CC | 强 LLM 标注 $10^5$ 样本 $\to$ 小型 BERT/RF | CPU 或少量中低端 GPU（较快） | 语义理解远超词袋，能识别“教科书级解释”；需防学生模型拟合提示词偏见 |

### 2.2 过滤阈值的尺度依赖规律（Scale-Dependent Thresholding）

![不同训练算力/数据规模下质量过滤阈值的尺度依赖效应曲线](/assets/images/data-filtering-scale.png)

如图（`data-filtering-scale.png`）与 Nemotron-CC 的观察所示，质量过滤必须与训练总 Token 预算协同设计：
- **DCLM / FineWeb-Edu 的激进过滤**（剔除约 90% 网页）在中小规模算力预算（如训练 100B～1T tokens）下表现极佳，因为模型看过的每一条样本都是极高密度的精华；
- **超大规模训练（如 Llama 3 的 15T、Qwen3 的 36T）** 如果套用 90% 剔除率，去重后的残余高质量网页将不足以支撑单轮遍历，被迫发生多轮重复训练（Epoching）或信息枯竭。此时需要**调低过滤阈值**（或者像 Nemotron-CC 那样用大模型对低质文本做**合成改写 Rephrasing**），用数量和多样性换取更高的最终缩放上限。

<div class="callout" markdown="1">
<strong>工程陷阱提示 · GPT-3 随机保留与“过度纯净”偏差</strong>：GPT-3 在论文附录 A 中采用 `np.random.pareto(9) > 1 - score` 对低分文档进行概率保留，而不是一刀切截断。这在工程上非常聪明：纯粹保留分类器 Top 5% 的文本往往会导致语料过度向百科、新闻与教程坍缩，丧失口语对话、幽默、长尾事实与非正式推理风格；保留平滑的随机尾部能在维持平均质量的同时守住分布覆盖面。
</div>

---

## 三、布隆过滤器（Bloom Filter）容量与误判率最优推导

在 Dolma 等 3T+ token 流式数据管线中，精确去重需要判断当前文档 $x$ 的指纹是否已在历史已见集合 $S$ 中出现过（$|S| = n = 10^{10}$，即 100 亿文档）。如果直接在内存中维护一张存有 100 亿个 256-bit（32 字节）SHA-256 哈希值的 HashSet：
- 仅哈希载荷本身就需要 $10^{10} \times 32\text{ B} = 320\text{ GB}$；
- 加上哈希表负载因子（通常 $0.5 \sim 0.7$）及指针/桶元数据，实际内存开销高达 **$500\text{ GB} \sim 1\text{ TB}$**，单机根本无法装入普通 DRAM，被迫引入高延迟的磁盘/分布式 KV 网络 IO。

**布隆过滤器（Bloom Filter）** 放弃存储元素本身，只用一个长度为 $m$ 比特的位数组和 $k$ 个独立均匀哈希函数 $h_1, \dots, h_k : \mathcal{U} \to \{0, \dots, m-1\}$ 来记录存在性，保证**零假阴性（False Negative = 0）**，并把**假阳性（False Positive = $p$，即把未见过的新文档误判为重复而误删）**压到可忽略的工程水平。

### 3.1 完整微积分证明：最优哈希函数个数 $k^*$ 与最小位宽 $m$

1. **单比特仍为 `0` 的概率**：
   每插入一个元素，会独立均匀地将 $k$ 个位置置为 `1`。插入 1 个元素共执行 $k$ 次置位，某个固定比特未被任何一次置位命中的概率为 $(1 - 1/m)^k$。连续插入 $n$ 个不同元素后，该固定比特仍为 `0` 的概率为：
   $$
   P_0 = \left(1 - \frac{1}{m}\right)^{kn} \approx e^{-kn/m}
   $$
   （利用极限 $(1 - 1/m)^m \to e^{-1}$，在 $m \sim 10^{11}$ 下近似精度极高）。

2. **假阳性率 $p$ 的表达式**：
   当查询一个**全新未插入**的元素时，系统检查其对应的 $k$ 个哈希位置。只有当这 $k$ 个位置**全部已经为 `1`（命中置位）**时，才会发生假阳性误判：
   $$
   p \approx \left(1 - P_0\right)^k \approx \left(1 - e^{-kn/m}\right)^k
   $$

3. **求解使 $p$ 最小的最优哈希函数个数 $k^*$**：
   给定内存预算 $m$ 与文档规模 $n$，对 $\ln p$ 关于 $k$ 求导（设 $\alpha = n/m$，令 $q = e^{-k\alpha} \in (0, 1)$，从而 $k = -\frac{\ln q}{\alpha}$）：
   $$
   \ln p(k) = k \ln\left(1 - e^{-k\alpha}\right) = -\frac{1}{\alpha} \ln(q) \ln(1 - q)
   $$
   注意到上式关于 $q$ 与 $1-q$ 完全对称！由对数函数的凸性与对称性可知，$\ln(q)\ln(1-q)$ 在 $q = 1 - q = \frac{1}{2}$ 处取得唯一极值（使 $\ln p$ 取极小值）。我们可以显式求导验证：
   $$
   \frac{d}{dq}\big[\ln(q)\ln(1-q)\big] = \frac{\ln(1-q)}{q} - \frac{\ln(q)}{1-q} = 0 \iff q = \frac{1}{2}
   $$
   将 $q = e^{-k^* n / m} = \frac{1}{2}$ 解出，立刻得到工程黄金公式：
   $$
   k^* = \frac{m}{n} \ln 2 \approx 0.6931 \frac{m}{n}
   $$
   此时位数组**恰好一半为 0、一半为 1**（信息熵最大化！），假阳性率达到理论最小值：
   $$
   p_{\min} = \left(1 - \frac{1}{2}\right)^{k^*} = 2^{-k^*} = \left(\frac{1}{2}\right)^{\frac{m}{n}\ln 2}
   $$

4. **反解给定目标误判率 $p$ 所需的最小比特数 $m$**：
   对 $p_{\min} = 2^{-\frac{m}{n}\ln 2}$ 两边取自然对数：
   $$
   \ln p = -\frac{m}{n}(\ln 2)^2 \implies \frac{m}{n} = -\frac{\ln p}{(\ln 2)^2} = \frac{\log_2(1/p)}{\ln 2} \approx 1.4427 \log_2\left(\frac{1}{p}\right)
   $$

### 3.2 100 亿（$n = 10^{10}$）文档场景下的 DRAM 内存核算

代入 $n = 10^{10}$ 篇文档、允许假阳性误删率 $p = 10^{-6}$（百万分之一）：
- **每篇文档所需比特数**：
  $$
  \frac{m}{n} = -\frac{\ln(10^{-6})}{(\ln 2)^2} = \frac{13.8155}{0.48045} \approx 28.755\text{ bits/doc}
  $$
- **总位数组内存开销**：
  $$
  m = 2.8755 \times 10^{11}\text{ bits} = 35.94\text{ GB}\; (33.48\text{ GiB})
  $$
- **最优哈希函数个数**：
  $$
  k^* = 28.755 \times \ln 2 \approx 19.93 \implies k = 20
  $$

**系统架构结论**：相比 $500\text{ GB} \sim 1\text{ TB}$ 的 SHA-256 哈希表，Bloom Filter 将 100 亿文档的精确查重索引压缩到了 **$33.5\text{ GiB}$**——这意味着即便在单台普通工作站或标准云计算节点（64–128 GB RAM）上，整个百亿级查重索引都可以**全量常驻内存**以微秒级速度完成流式去重！

---

## 四、MinHash + LSH 近似去重：S 曲线数学与分布式流水线

精确去重只能抓出完全相同的副本；在网络抓取数据中，改了一个页脚年份、多了一个空格或换了个用户名，都会让整个文档的 MurmurHash/SHA-256 面目全非。我们需要基于集合相似度的近似去重。

### 4.1 MinHash 无偏估计与 LSH S-Curve 相变数学

将每篇文档切分为 $w$-gram 词片集合（Shingles，如 FineWeb / RefinedWeb 采用 5-gram），两文档相似度用 **Jaccard 相似度**度量：

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

**MinHash 定理**：对全集 $\mathcal{U}$ 施加均匀随机排列 $\pi$（工程上用不同随机种子的 MurmurHash3 模拟），定义 $h_\pi(S) = \min_{x \in S} \pi(x)$。考察 $A \cup B$ 中在排列 $\pi$ 下排在最前面的元素 $x^* = \arg\min_{x \in A \cup B} \pi(x)$：
- 因为 $\pi$ 是均匀随机排列，$A \cup B$ 中每个元素成为 $x^*$ 的概率均等，均为 $\frac{1}{|A \cup B|}$；
- 当且仅当 $x^* \in A \cap B$ 时，才有 $h_\pi(A) = x^* = h_\pi(B)$；
- 若 $x^* \in (A \setminus B) \cup (B \setminus A)$，则 $h_\pi(A) \neq h_\pi(B)$。

因此：
$$
\Pr\left[h_\pi(A) = h_\pi(B)\right] = \frac{|A \cap B|}{|A \cup B|} = J(A, B)
$$

**为什么需要 LSH 分段（Banding）？**
单次 MinHash 碰撞概率只是关于 $J$ 的一条直线 $y = J$：假如有两个毫无关系的文档 $J = 0.2$，仍有 $20\%$ 概率被拉到一起；而两个高度重复文档 $J = 0.8$，仍有 $20\%$ 概率漏检。

LSH 通过将 $n = b \cdot r$ 个独立 MinHash 值划分为 **$b$ 个波段（bands）**，每段包含 **$r$ 个哈希值**，构造出经典的 **AND-OR 放大器**：
- **段内做 AND（抑制假阳性）**：单一波段匹配要求 $r$ 个哈希值**全部相等**，概率从 $J$ 骤降为 $J^r$（当 $J=0.2, r=10$ 时，$0.2^{10} \approx 1.02 \times 10^{-7}$）；
- **段间做 OR（拉升真阳性召回）**：只要 $b$ 个波段中**至少有 1 段**匹配即送入候选桶，最终碰撞概率为：
  $$
  P_{\text{hit}}(J; b, r) = 1 - \left(1 - J^r\right)^b
  $$

#### 相变阈值 $J^*$ 与斜率推导

观察函数 $P_{\text{hit}}(J; b, r)$ 的形态，这是一个典型的 **S 形阶跃曲线（S-Curve）**。当单段匹配概率恰好为 $1/b$ 时，即：
$$
(J^*)^r \approx \frac{1}{b} \implies J^* \approx \left(\frac{1}{b}\right)^{1/r}
$$
此时总碰撞概率为：
$$
P_{\text{hit}}(J^*; b, r) = 1 - \left(1 - \frac{1}{b}\right)^b \approx 1 - \frac{1}{e} \approx 0.632
$$
对 $P_{\text{hit}}(J)$ 求导并在 $J^*$ 处展开，可得相变点处的陡峭斜率：
$$
\left.\frac{d P_{\text{hit}}}{d J}\right|_{J^*} = b r (J^*)^{r-1} \left(1 - (J^*)^r\right)^{b-1} = \frac{r}{J^*} \left(1 - \frac{1}{b}\right)^{b-1} \approx \frac{r}{e \cdot J^*}
$$

这一斜率公式完美解释了 Lecture 14 中观察到的两条规律：
- **增大 $r$**：不仅使 $J^* = (1/b)^{1/r}$ 单调增大（**曲线右移，筛选变严**），而且令斜率按 $\propto r$ 成正比增大（**S 曲线更接近理想垂直阶跃函数**）；
- **增大 $b$**：使 $J^* = b^{-1/r}$ 减小（**曲线左移，提高召回率**），同时也增加了存储与 Shuffle 通信开销（每篇文档产生 $b$ 条桶记录）。

```text
碰撞概率 P_hit(J) = 1 - (1 - J^r)^b
1.0 ┤                                          ╭───────────
    │                                       ╭──╯  ← 增大 r: 更陡且右移
0.8 ┤                                     ╭─╯       (例: b=25, r=10: J=0.8 时达 0.942)
    │                                    ╭╯
0.63┤ - - - - - - - - - - - - - - - - - ┼─ ← 相变拐点 J* ≈ (1/b)^(1/r) ≈ 0.725
    │                                  ╭╯
0.4 ┤                                 ╭╯   ← 增大 b: 左移以提高召回
    │                               ╭─╯
0.2 ┤                            ╭──╯
0.0 ┼────────────────────────────┴─────────────────────────► Jaccard 相似度 J
    0.0        0.2 (0.000003)   0.5       0.725  0.8     1.0
```

在典型工业去重参数（如分离近重复 $J \ge 0.8$ 与无关文档 $J \le 0.2$）下，若取 $b=25, r=10$（共 $n=250$ 个哈希值）：
- 对无关文档 $J = 0.2$：碰撞概率 $P_{\text{hit}}(0.2) = 1 - (1 - 0.2^{10})^{25} \approx 2.56 \times 10^{-6}$（几乎零误碰）；
- 对近似重复 $J = 0.8$：碰撞概率 $P_{\text{hit}}(0.8) = 1 - (1 - 0.8^{10})^{25} \approx 0.9416$；
- 而当像 Lee et al. (2021) 那样追求极高精度（$n = 9000, b = 20, r = 450$）时，相变阈值被推到极右端 $J^* = (1/20)^{1/450} \approx 0.9934$，专门收割几乎完全重叠的长文本。

### 4.2 两阶段分布式去重流水线架构（Two-Stage Distributed Pipeline）

在百亿文档的分布式集群（Spark / Ray / Datatrove）中，MinHash LSH 必须切分为**两个严密解耦的阶段**。之所以不能在第一个 Shuffle 阶段直接丢弃碰撞文档，是因为重复关系具有**传递性（Transitivity）**——若文档 A 与 B 在 Band 1 碰撞、B 与 C 在 Band 3 碰撞，则 $\{A, B, C\}$ 构成同一个重复等价类，必须通过全局图连通分量（Connected Components / Union-Find）才能只精确保留 1 份！

```text
[分布式存储 S3/HDFS 上的原始文档分片 (doc_id, text)]
        │
        ▼ ═══════════════ Stage 1: 并行特征提取与 LSH 分桶 (Map + Shuffle) ═══════════════
  [Map Worker]
   ├─ 文本规范化 → 5-gram Shingling
   ├─ 计算 n = b*r 个 MinHash 签名 (int32/int64 数组)
   └─ 切分为 b 个 Band，生成 b 条键值: ((band_id, band_hash), doc_id)
        │
        ▼  [Shuffle 1: 按 (band_id, band_hash) 哈希重分区]
  [Reduce Worker (Bucket 聚簇)]
   └─ 同一桶内若聚集文档 [d1, d2, d3, ...]，生成星形候选边 (d1, d2), (d1, d3), ...
      (注意：星形连接比桶内全连接减少边数，保持 O(|bucket|) 复杂度！)
        │
        ▼ ═══════════════ Stage 2: 全局连通分量与规范代表保留 (Graph + Filter) ═══════════
  [Connected Components / 分布式 Union-Find]
   ├─ 合并跨所有 Band 的边，为每个等价类赋予唯一簇编号 cluster_id = min(doc_id)
   └─ 输出全局保留白名单 / 剔除黑名单: keep(doc_id) <==> (doc_id == cluster_id)
        │
        ▼  [Shuffle 2 / Map-side Join 回写过滤]
[去重后的无冗余语料分片]
```

<div class="callout" markdown="1">
<strong>系统细节 · 两个极易踩坑的分布式 Bug</strong>：
1. <strong>局部删重破坏连贯性（C4 陷阱）</strong>：Lecture 14 特别警告 C4 使用“3-sentence span 精确去重”时从文档中间抽掉句子会破坏语义连贯性；在网页去重中，若要保留文档级上下文，应优先采用文档级 MinHash LSH，而非直接删改正文内部片段。
2. <strong>超级热桶（Hot Bucket）导致 OOM</strong>：如果全网有 500 万个网页都包含同一段“404 Not Found”或 MIT License，某一个 `(band_id, band_hash)` 桶会汇聚数百万个 `doc_id`。Reduce 端若输出全连接边 $O(k^2)$ 会瞬间打爆内存与磁盘；工程上必须采用<strong>星形连边（仅连接桶内第一个文档 $d_1$ 与其余文档 $d_i$）</strong>，将单个桶的边输出严格控制在 $O(k)$。
</div>

---

## 五、尺度感知数据配比与合成轨迹系统工程

### 5.1 Epoching 数学与 Simulated Epoching 的缩放不变性

在多数据源混合训练中，设数据源 $s$ 的自有体量为 $V_s$ tokens，分配给它的采样概率为 $p_s$（$\sum_s p_s = 1$），总训练预算为 $D$ tokens。则该数据源在训练期间经历的遍历轮数（Epochs）为：

$$
E_s = \frac{p_s \cdot D}{V_s}
$$

- **UniMax 硬约束**：强制 $\forall s,\; E_s \le C$（例如 $C = 4$ 轮），即 $p_s \le \frac{C \cdot V_s}{D}$。
- **小尺度试验为什么会骗人？** 假设在大尺度训练中 $D_{\text{large}} = 1\text{T}$，$V_{\text{high}} = 10\text{B}$，若取 $p_{\text{high}} = 0.9$，则大尺度轮次高达 $E_{\text{high}}^{\text{large}} = \frac{0.9 \times 10^{12}}{10^{10}} = 90$ 轮（严重过拟合！）；但在小尺度代理实验 $D_{\text{small}} = 10\text{B}$ 上直接跑未缩减的数据源，轮次仅为 $E_{\text{high}}^{\text{small}} = \frac{0.9 \times 10^{10}}{10^{10}} = 0.9 < 1$ 轮——**小尺度完全感知不到大尺度必然爆发的过拟合灾难！**

![RegMix 基于小规模训练与回归代理模型搜寻最优数据配比的流程示意图](/assets/images/regmix.png)

![不同数据配比方法（RegMix、DoReMi、OLMix 等）在下游评测上的对比](/assets/images/data-mixing-methods.png)

**Simulated Epoching（模拟轮次法）的优雅解法**：令下采样比例因子为 $\rho = \frac{D_{\text{small}}}{D_{\text{large}}}$，将每个数据源的体量按 $\rho$ 同步缩放为 $V_s' = \rho \cdot V_s$。此时在小尺度实验中的遍历轮数为：
$$
E_s^{\text{small}} = \frac{p_s \cdot D_{\text{small}}}{V_s'} = \frac{p_s \cdot (\rho D_{\text{large}})}{\rho V_s} = \frac{p_s \cdot D_{\text{large}}}{V_s} = E_s^{\text{large}}
$$
通过这一代数消去，小尺度实验与大尺度正式训练实现了**严格的 Epoch 压力不变性**。同时，结合 **OLMix / RegMix** 在概率单纯形上拟合混合比到下游评测损失的回归曲面（注意用保留验证集防止过拟合评测指标），并在预训练末尾的 **Annealing（退火）阶段**集中注入高质数学/代码数据，便构成当代大模型的标准数据配比体系。

### 5.2 合成数据与代码智能体轨迹的工程范式

在后训练与推理强化领域（衔接 Lecture 15 与 16），Lecture 14 揭示了三大前沿工程洞见：

![OpenThoughts 合成推理数据构建与筛选管线流程](/assets/images/openthoughts-pipeline.png)

![强模型在无代码执行反馈条件下的 SWE 任务求解能力验证](/assets/images/swezero-noexec.png)

1. **“强模型”不等于“好教师”（OpenThoughts 洞见）**：QwQ-32B 蒸馏给学生模型的表现优于整体指标更高的 DeepSeek-R1。在蒸馏合成数据时，**教师推理轨迹的可模仿性、推理步骤展开粒度以及每题多路采样（16 条/prompt）**，比单纯追求教师自身的榜单天花板更关键；且对数学/科学推理过程做粗糙的“仅保留最终答案正确样本”过滤反而会丢失有益的探索推理模式。
2. **从半合成环境到“无执行世界模型”（SWE-smith $\to$ SWE-rebench $\to$ SWE-Zero）**：
   - **SWE-smith** 通过让 LM 向真实仓库反向注入破坏单测的 Bug，低成本扩增了 50K 可验证任务；
   - **SWE-rebench** 利用 Qwen 2.5-72B-Instruct 自动配置依赖与筛选高质量 PR，构建 21K 交互式 Python 任务；
   - **SWE-Zero** 则证明强编码模型内化了代码执行的“世界模型”，即使不启动高昂的数千个 Docker 沙盒也能生成 300K（乃至扩展到 `SWE-ZERO-12M-trajectories` 的 1200 万条）有效智能体轨迹。

<div class="callout" markdown="1">
<strong>安全与防作弊边界 · 为什么 SWE-Zero 必须删除未来 Git 历史？</strong>：在基于真实 GitHub PR 构造智能体训练轨迹时，如果直接把完整 `.git` 目录暴露给在 Bash 沙盒中运行的 Agent，强模型很快会学会通过 `git log`、`git show` 或查看关联分支来“偷看”后续修复补丁（即 <strong>git hacking</strong>），从而在没有任何真正代码定位与推理的情况下拿满奖励。因此在剥离环境时，必须彻底截断目标 commit 之后的所有 git 历史与远程引用。
</div>

---

## 六、深度推导与自测思考题

{% details 自测题 1：100 亿文档级 Bloom Filter 参数设计与误差权衡 %}
**题目**：某预训练去重流水线需要对 $n = 10^{10}$（100 亿）篇唯一文档做精确流式去重，允许的最大假阳性误删率为 $p = 10^{-5}$。
1. 根据最优化公式计算所需的最小位数组大小 $m$（以 GiB 和 GB 分别表示）以及最优哈希函数个数 $k^*$（取整）。
2. 若硬件团队为了节省时间，将哈希函数个数强行减半为 $k = 8$（位数组大小 $m$ 保持不变），此时的实际假阳性率会恶化到多少？请给出推导并用 Python 验证。

**解答**：
1. 代入 $n = 10^{10}$，$p = 10^{-5}$：
   $$
   \frac{m}{n} = -\frac{\ln(10^{-5})}{(\ln 2)^2} = \frac{5 \ln 10}{(\ln 2)^2} \approx \frac{11.5129}{0.480453} \approx 23.9626\text{ bits/doc}
   $$
   总比特数为 $m \approx 2.3963 \times 10^{11}\text{ bits}$，折合字节：
   $$
   \frac{2.3963 \times 10^{11}}{8 \times 1024^3} \approx 27.90\text{ GiB}\quad (\text{或 } 29.95\text{ GB})
   $$
   最优哈希函数个数：
   $$
   k^* = \frac{m}{n}\ln 2 \approx 23.9626 \times 0.693147 \approx 16.61 \implies k = 17
   $$
   取整 $k=17$ 时的精确假阳性率为 $(1 - e^{-17 / 23.9626})^{17} \approx 1.002 \times 10^{-5}$。

2. 若将哈希数减为 $k = 8$（而 $m/n = 23.9626$ 不变）：
   单比特为 `1` 的概率降至 $1 - e^{-8 / 23.9626} = 1 - e^{-0.33385} \approx 0.28384$，看似更稀疏，但只需同时命中 8 个位置即可触发误判：
   $$
   p(k=8) \approx (0.28384)^8 \approx 4.19 \times 10^{-5}
   $$
   误删率恶化了 **4.2 倍**（从百亿中误删 10 万篇增至误删 41.9 万篇）。

```python
import math

n, p = 10**10, 1e-5
m = -n * math.log(p) / (math.log(2) ** 2)
k_opt = round((m / n) * math.log(2))
p_opt = (1 - math.exp(-k_opt * n / m)) ** k_opt
p_k8 = (1 - math.exp(-8 * n / m)) ** 8
print(f"m = {m / 8 / 1024**3:.2f} GiB, k_opt = {k_opt}, p_opt = {p_opt:.3e}, p(k=8) = {p_k8:.3e}")
```
{% enddetails %}

{% details 自测题 2：MinHash LSH 的 $(b, r)$ 参数设计与误报/漏报边界推导 %}
**题目**：假设业务要求对相似度 $J \ge 0.80$ 的近似重复文档保持至少 $90\%$ 的候选召回率（$P_{\text{hit}}(0.80) \ge 0.90$），同时要求相似度 $J \le 0.20$ 的无关文档误碰率低于 $10^{-5}$（$P_{\text{hit}}(0.20) < 10^{-5}$）。
1. 检验 $(b=20, r=10)$ 与 $(b=25, r=10)$ 两组参数（分别对应 $n=200$ 与 $n=250$ 个 MinHash 签名）是否满足上述约束。
2. 解释为什么增大 $b$ 会提高 $J=0.80$ 处的召回率，而这又会在分布式 Stage 1 Shuffle 中带来什么系统代价？

**解答**：
1. 直接代入公式 $P_{\text{hit}}(J; b, r) = 1 - (1 - J^r)^b$：
   - **当 $b=20, r=10$ ($n=200$) 时**：
     - $J^* = (1/20)^{1/10} \approx 0.7411$
     - $P_{\text{hit}}(0.80) = 1 - (1 - 0.8^{10})^{20} = 1 - (1 - 0.10737)^{20} \approx 0.8969 < 0.90$（差一点未达 $90\%$ 目标！）
     - $P_{\text{hit}}(0.20) = 1 - (1 - 0.2^{10})^{20} \approx 20 \times 1.024 \times 10^{-7} \approx 2.05 \times 10^{-6} < 10^{-5}$（满足）
   - **当 $b=25, r=10$ ($n=250$) 时**：
     - $J^* = (1/25)^{1/10} \approx 0.7248$
     - $P_{\text{hit}}(0.80) = 1 - (1 - 0.8^{10})^{25} \approx 0.9416 \ge 0.90$（满足！）
     - $P_{\text{hit}}(0.20) = 1 - (1 - 0.2^{10})^{25} \approx 2.56 \times 10^{-6} < 10^{-5}$（满足！）

2. 增大波段数 $b$ 增加了“至少一个波段匹配”的独立机会（OR 门变宽），使 S 曲线相变拐点 $J^* = b^{-1/r}$ 向左移动，从而直接拉升 $J=0.80$ 的召回率。但在系统开销上，每篇文档需要在 Stage 1 Map 阶段产生 **$b$ 条独立的 `((band_id, band_hash), doc_id)` 键值对**并参与全集群网络 Shuffle；因此 $b$ 从 20 增至 25（同时总哈希数从 200 增至 250），会使 Stage 1 的 CPU 哈希计算量与跨节点网络 Shuffle 流量同步上升 **25%**。
{% enddetails %}

{% details 自测题 3：多源数据配比中的 Simulated Epoching 与 UniMax 约束计算 %}
**题目**：某预训练语料包含两个源：充裕网页源 $V_{\text{web}} = 8\text{T}$ tokens，稀缺学术教材源 $V_{\text{edu}} = 20\text{B}$ tokens。计划正式大规模训练总量为 $D_{\text{large}} = 2\text{T}$ tokens，且工程约束规定任何数据源的最大遍历轮次（UniMax Cap）不得超过 $C = 4$ 轮。
1. 计算学术教材源在正式训练中允许分配的最高混合权重 $p_{\text{edu}}^{\max}$。
2. 若团队先用 $D_{\text{small}} = 20\text{B}$ tokens 的小模型进行 RegMix 配比搜索，直接原封不动使用原数据源（不缩放 $V_s$）会引发什么系统性偏差？按 Simulated Epoching 规则，应将两个数据源各下采样至多少 tokens？

**解答**：
1. 由轮次上限约束 $E_{\text{edu}} = \frac{p_{\text{edu}} \cdot D_{\text{large}}}{V_{\text{edu}}} \le C$：
   $$
   p_{\text{edu}}^{\max} = \frac{C \cdot V_{\text{edu}}}{D_{\text{large}}} = \frac{4 \times 20 \times 10^9}{2 \times 10^{12}} = \frac{80 \times 10^9}{2000 \times 10^9} = 0.04\;(4\%)
   $$
   也就是说，尽管学术教材质量极高，在 2T tokens 的长程预训练中也绝不能分配超过 $4\%$ 的采样权重（否则将突破 4 个 Epoch 上限而严重过拟合）。

2. 如果在不缩放的情况下直接跑 $D_{\text{small}} = 20\text{B}$ 小实验，即便赋予 $p_{\text{edu}} = 1.0$（$100\%$ 全采学术教材），其轮次也仅为 $20\text{B} / 20\text{B} = 1$ 轮，完全不会过拟合，导致 RegMix 代理模型错误地推荐极高权重（如 $p_{\text{edu}} \approx 0.8$），一旦迁移至 2T 大模型训练就会直接引发 $0.8 \times 2000 / 20 = 80$ 轮重复背诵灾难。
   按 **Simulated Epoching** 计算缩放比例 $\rho = \frac{D_{\text{small}}}{D_{\text{large}}} = \frac{20\text{B}}{2\text{T}} = 0.01$：
   - 下采样后的网页源：$V_{\text{web}}' = 0.01 \times 8\text{T} = 80\text{B}$ tokens；
   - 下采样后的学术教材源：$V_{\text{edu}}' = 0.01 \times 20\text{B} = 200\text{M}$ tokens。
   此时在小尺度 20B 实验上，若 $p_{\text{edu}} > 0.04$ 就会同样经历 $> 4$ 轮重复，验证损失恶化将把回归最优解拉回到大尺度安全区间内。
{% enddetails %}
