本讲承接 Lecture 13（预训练数据来源与生态演进），从“数据从哪里来”转向“如何将原始网络抓取数据加工为高质量预训练及后训练语料”。上一讲梳理了从在线服务（如 GitHub）到原始归档（如 GitHub Archive）、再到可用数据集（如 The Stack）的链路，并讨论了服务条款与版权许可（开源许可证或合理使用）。本讲聚焦数据工程流水线的四大核心算子——**格式转换（Transformation）**、**模型过滤（Filtering）**、**大规模去重（Deduplication）**与**多源配比（Data Mixing）**——以及面向中训练（Mid-training）与监督微调（SFT）的**合成数据（Synthetic Data）**构建。

---

## 一、原始数据格式转换（Transformation）

原始抓取数据并不是直接可用的纯文本，它们通常以 **HTML 网页**、**PDF 文档**（如 arXiv 论文）或**代码仓库目录树**的形式存在。

### 1.1 HTML 转文本（主要场景）

将网页 HTML 转换为可读文本是预训练数据处理中最核心的转换环节，面临以下工程挑战与工具选择：

- **去噪与正文抽取**：必须剔除导航栏、页脚、侧边栏、广告等网页模板样板（boilerplate），仅保留主体内容。
- **非文本元素处理**：网页中的图像、表格、公式等结构该如何保留或表示？
- **有损线性化（Inherently Lossy）**：将二维 DOM 树结构拍平为一维字符序列（linearize）必然损失版面和结构信息。
- **主流基于规则的抽取工具**：`trafilatura`、`resiliparse`、`jusText`、`lynx` 等。
- **抽取准确率至关重要**：[DataComp-LM (DCLM, 2024)](https://arxiv.org/abs/2406.11794) 专门对比了直接使用 Common Crawl 提供的 WET 纯文本与重新从 WARC 原始 HTML 中用不同抽取器提取文本的效果，证实更干净的正文抽取能直接转化为显著的下游模型性能增益。

![DCLM 中不同 HTML 文本抽取器（WET、trafilatura、resiliparse 等）对下游模型性能的影响](/assets/images/dclm-wet.png)

### 1.2 PDF 解析：FinePDFs 管线

针对网页与学术文献中广泛存在的 PDF 文件，[FinePDFs（HuggingFaceFW）](https://huggingface.co/spaces/HuggingFaceFW/FinePDFsBlog) 给出了一套面向百亿级网页 PDF 的规模化处理方案：

![FinePDFs 数据管线与 PDF 处理流程概览](https://huggingfacefw-finepdfsblog.hf.space/_astro/pdf-description.Cb49jXc6_Z17eX4E.webp)

- **数据来源与重抓取**：源自 Common Crawl；由于 Common Crawl 对单个响应存在截断限制，而 PDF 文件通常体积较大，管线需要针对被截断的 PDF 进行**重新抓取（recrawl）**。
- **高精度 OCR 与版面识别**：采用基于视觉语言模型（VLM）的 OCR 系统（如 **RolmOCR**）或文档解析框架 **Docling**，并通过工程优化使其高吞吐运行。
- **后处理清洗与局限**：包含大量清理与规则过滤步骤；即便如此，现有转换结果仍不可避免地丢失大量原始版面布局（layout）信息。

---

## 二、基于模型的数据过滤（Filtering）

### 2.1 通用抽象框架与设计诉求

过滤的核心算法原语非常明确：给定少量高质量的**目标数据 $T$**（Target Data，用于定义“好数据长什么样”）和海量的**原始数据 $R$**（Raw Data），从 $R$ 中筛选出与 $T$ 分布相似的子集 $T'$。

![原始数据 R 与目标数据 T 的筛选范式示意图：从海量低质原始分布中检索与目标高质量分布相似的子集 T'](/assets/images/raw-target-schema.png)

这一原语主要服务于三类高频应用：
1. **语言识别（Language Identification）**：筛选特定目标语言（如保留英文语料，剔除其他语言或乱码）。
2. **质量过滤（Quality Filtering）**：区分高信息密度文本与低质垃圾页面（SEO 农场、机器翻译废话等）。
3. **毒性过滤（Toxicity Filtering）**：剔除仇恨言论、色情、侮辱等有害内容。

一个合格的数据过滤算法必须满足两条核心设计准则（Desiderata）：
- **从目标数据 $T$ 泛化**：我们希望筛出的 $T'$ 在分布上与 $T$ 相似，但在内容上具备多样性和增量价值（即 $T' \neq T$，不能仅做死板匹配）。
- **极高的运行吞吐（Extremely Fast）**：过滤算子必须扫描整个万亿级 token 的原始语料池 $R$，任何重型推理都会导致算力成本不可接受。

在通用两步框架（参见综述论文 [Data Selection for Language Models via Importance Resampling / Survey, arXiv:2402.16827](https://arxiv.org/abs/2402.16827)）下：
1. 基于 $R$ 和 $T$ 估计某种统计或判别模型，并导出单文档打分函数 $\text{score}(x)$；
2. 依据分数阈值 $\text{score}(x) \ge \tau$（确定性保留或按概率随机保留）过滤 $R$ 中的样本。

主流打分模型分为两大范式：
- **$T$ 的生成式模型（如 KenLM $n$-gram 语言模型）**：$\text{score}(x) = p_T(x)$（工程上常转化为交叉熵或困惑度 Perplexity）。
- **二分类器（如 fastText 线性/浅层词袋分类器）**：将 $T$ 视为正例、$R$ 的随机抽样视为负例，估计后验概率 $\text{score}(x) = p(T \mid x)$。

**工程路线演进**：早期多个知名数据集（如 C4、Gopher、RefinedWeb、FineWeb、Dolma）刻意避开模型过滤，仅依赖人工编写的启发式规则（如词长、标点比例、停用词数），以防止引入隐性分布偏差；但近年来，**基于模型的高效过滤（GPT-3、LLaMA、DCLM）已逐步成为主流标准**。补充说明：在数据选择文献中，除了 KenLM 与 fastText，**DSIR（Data Selection via Importance Resampling）** 通过估计 $T$ 与 $R$ 的 $n$-gram 特征分布似然比 $w(x) = \hat{p}_T(x) / \hat{p}_R(x)$ 进行重要性重采样，同样能够在 CPU 上高速完成从 $R$ 到 $T$ 的分布对齐。

### 2.2 典型工业界与学术界过滤实践

#### （1）语言识别：fastText LID 与 Dolma

- **工具**：[fastText Language Identification](https://fasttext.cc/docs/en/language-identification.html) 是一款开箱即用的轻量级语言识别分类器，支持 **176 种语言**。
- **训练语料**：构建于多语言权威站点之上，包括 Wikipedia、Tatoeba（跨语言例句翻译库）以及 SETimes（东南欧多语新闻网）。
- **应用阈值**：[Dolma (2024)](https://arxiv.org/abs/2402.00159) 在 Common Crawl 清洗中保留分类置信度 $p(\text{English}) \ge 0.5$ 的网页。

#### （2）OpenMathText：规则 + KenLM + fastText 级联筛选

[OpenMathText (arXiv:2310.06786)](https://arxiv.org/pdf/2310.06786) 旨在从 Common Crawl 中挖掘高质量数学文本语料：
- **第一级（启发式规则）**：保留包含 LaTeX 命令等明显数学特征的网页。
- **第二级（KenLM 生成式打分）**：在高质量数学库 ProofPile 上训练 KenLM 语言模型，仅保留困惑度 $\text{perplexity} < 15000$ 的文档。
- **第三级（fastText 判别式打分）**：训练 fastText 分类器预测文档是否属于严谨数学写作，设置分档阈值——若文本已触发数学规则，门槛设为 $0.17$；否则要求更严格的 $0.8$。
- **收益**：最终产出 **14.7B tokens** 数学语料；在此数据上训练的 **1.4B 参数模型**，性能超越了使用 **20 倍数据量**训练的基线模型。

#### （3）GPT-3：线性分类器与 Pareto 随机保留

[GPT-3 (arXiv:2005.14165, Appendix A)](https://arxiv.org/pdf/2005.14165) 率先在万亿级网页清洗中引入模型过滤与随机采样：
- **正负样本构造**：正样本采自 `{Wikipedia, WebText2, Books1, Books2}`；负样本采自未过滤的 CommonCrawl。
- **特征与模型**：使用 [Apache Spark Tokenizer](https://spark.apache.org/docs/latest/ml-features#tokenizer) 提取词级特征并训练线性分类器。
- **随机保留策略（Stochastic Filtering）**：并不做硬截断，而是根据文档质量得分 `score` 按 Pareto 分布进行概率采样，保留少量高分尾部之外的多样化样本：

```python
import numpy as np

def keep_document(score: float) -> bool:
    return np.random.pareto(9) > 1 - score
```

#### （4）LLaMA / RedPajama：维基百科外链引导

[LLaMA (arXiv:2302.13971)](https://arxiv.org/pdf/2302.13971)（及其开源复现 RedPajama）采用线性分类器筛选 Common Crawl：
- **正样本**：**被 Wikipedia 词条引用（referenced）的外部网页**。
- **负样本**：CommonCrawl 随机抽样页面。
- **筛选动作**：保留被分类器判定为正例的文档。

#### （5）phi-1：强模型打标蒸馏与“教科书级”代码筛选

[phi-1 (arXiv:2306.11644)](https://arxiv.org/pdf/2306.11644) 的核心哲学是用极高质量数据（类似教科书）训练小模型（1.5B），数据由 GPT-3.5（后续升级为 GPT-4）合成数据与模型筛选数据共同组成：
- **原始数据 $R$**：The Stack 的 Python 子集。
- **种子标注 $T$**：使用如下提示词让 GPT-4 评估从 $R$ 中抽取的 **100K** 样本：
  > `"determine its educational value for a student whose goal is to learn basic coding concepts"`
- **轻量分类器扩展**：提取预训练 CodeGen 模型的输出嵌入向量，在 100K 标注集 $T$ 上训练一个随机森林（Random Forest）分类器，再对整个 $R$ 执行全量筛选。
- **[HumanEval](https://huggingface.co/datasets/openai_humaneval) 消融结果**：
  - 在原始 The Stack Python 子集上训练 1.3B 语言模型 **96K 步**：通过率 **12.19%**。
  - 在经过过滤的高教育价值子集上仅训练 **36K 步**：通过率飙升至 **17.68%**（训练步数缩减至 37.5% 且准确率大幅反超）。

#### （6）DCLM 与 Dolma 毒性过滤

- **DCLM（DataComp-LM, Lecture 13 关联）**：以指令对话数据 OpenHermes-2.5 与高质量问答社区 ELI5 作为 200K 正例，以 RefinedWeb 作为 200K 负例训练 fastText 分类器，从 240T tokens 的 DCLM-pool 中筛选出 3.8T tokens 的 DCLM-baseline，超越一众启发式清洗方案。
- **Dolma 毒性过滤**：基于 2018 年 [Jigsaw Toxic Comments 数据集](https://www.kaggle.com/datasets/julian3833/jigsaw-toxic-comment-classification-challenge)（源自 Wikipedia 讨论页评论，见 [竞赛背景说明](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/discussion/46064)）训练分类器，识别 `{toxic, severe_toxic, obscene, threat, insult, identity_hate}` 六类有害维度。

### 2.3 过滤阈值的尺度依赖效应（Scale-dependent Effects）

数据过滤并非越严苛越好——**不存在一个放之四海而皆准的单一最优过滤阈值**：
- 当模型训练预算更大、训练周期更长（需要更多 tokens）时，过度严苛的过滤会导致数据量不足或过度重复，此时应放宽阈值以换取更多（质量略低但多样化的）数据；
- 当训练时间较短、token 预算有限时，应提高质量门槛，只保留最精华的少量高质数据。

![不同训练算力/数据规模下质量过滤阈值的尺度依赖效应曲线](/assets/images/data-filtering-scale.png)

> **本节小结**：过滤是打造高性能大模型的关键工序；核心配方在于先明确定义高质量目标数据 $T$，再通过高速统计/判别模型将其泛化筛选到海量原始语料 $R$。

---

## 三、大规模去重（Deduplication）

### 3.1 重复数据的类型、危害与典型实例

网络语料中普遍存在两类重复：
1. **精确重复（Exact Duplicates）**：完全相同的文档副本，如镜像站点（[Project Gutenberg Mirrors](https://www.gutenberg.org/MIRRORS.ALL)）、未经修改的 GitHub Fork 仓库。
2. **近似重复（Near Duplicates）**：主体文本一致，仅相差少数几个 token 的文档。典型来源包括：
   - 服务条款与开源协议文本（如全网代码库反复出现的 [MIT License](https://opensource.org/license/mit)）；
   - 模板化、公式化生成文本（直接复制粘贴或由模板引擎批量渲染）；
   - 网页复制粘贴带来的细微空格、换行或标点排版差异。

![网页语料中模板化/公式化重复文本分布统计示例](https://d3i71xaburhd42.cloudfront.net/4566c0d22ebf3c31180066ab23b6c445aeec78d5/5-Table1-1.png)

一个著名的极端案例是 C4 数据集中某段商品描述文本竟被重复收录了 **61,036 次**（原页面如 [Amazon 商品页示例](https://www.amazon.co.uk/suryagede-100-Graffiti-Gas-Mask/dp/B07CRHT3RG)）：
> *“by combining fantastic ideas, interesting arrangements, and follow the current trends in the field of that make you more inspired and give artistic touches. We’d be honored if you can apply some or all of these design in your wedding. believe me, brilliant ideas would be perfect if it can be applied in real and make the people around you amazed!”*

[Lee et al. (2021, arXiv:2107.06499)](https://arxiv.org/pdf/2107.06499) 系统证明了去重对大语言模型的双重收益：
- **提升训练效率**：剔除大量冗余 token，以更少训练步数达到同等甚至更好的困惑度；
- **抑制死记硬背（Avoid Memorization）**：显著降低模型逐字复述训练文本的概率，从而缓解版权纠纷与个人隐私泄露风险。

### 3.2 去重算法的设计空间与线性可扩展要求

设计去重流水线需回答三个正交问题：
1. **粒度定义（Item）**：去重对象是句子、段落还是整篇文档？
2. **匹配准则（Match）**：采用字节级精确匹配、存在公共子片段（subitem），还是公共子片段占比达到阈值？
3. **处置动作（Action）**：发现重复簇后是全部删除，还是保留唯一一份（remove all but one）？

**核心算法挑战**：去重在本质上是“将集合中的每个元素与其他所有元素进行比较”，朴素两两比对复杂度高达 $O(N^2)$。在百亿文档规模下，必须依赖哈希技术将其降至**近似线性时间 $O(N)$**。

### 3.3 哈希函数与精确去重（Exact Deduplication）

哈希函数 $h$ 将变长对象映射为紧凑定长的哈希值（整数或字节串），不可避免地存在理论碰撞可能（即 $x \neq y$ 但 $h(x) = h(y)$）。工程中需要在计算效率与抗碰撞性之间权衡（参见 [Hashing Speed vs Uniqueness 讨论](https://softwareengineering.stackexchange.com/questions/49550/which-hashing-algorithm-is-best-for-uniqueness-and-speed)）：
- **密码学哈希（如 SHA-256）**：具备极强的抗恶意碰撞能力，但计算吞吐较低（用于区块链等安全场景）；
- **非密码学哈希（如 DJB2、MurmurHash、CityHash）**：不抗恶意构造碰撞，但极快，广泛用于哈希表与大规模数据索引。

本讲采用 `mmh3`（MurmurHash3）：

```python
import mmh3

h = mmh3.hash("hello")  # 运行输出: 613153351
```

#### MapReduce 风格的精确去重示例

- **Item**：字符串；**Match**：精确相等；**Action**：每组仅保留一个。

```python
import itertools
import mmh3

# 原始文档集合
items = ["Hello!", "hello", "hello there", "hello", "hi", "bye"]

# 按哈希值分组（MapReduce Shuffle 范式，天然支持分布式并行）
hash_items = itertools.groupby(sorted(items, key=mmh3.hash), key=mmh3.hash)

# 每组仅保留第一个元素
deduped_items = [next(group) for h, group in hash_items]
# 运行输出: ['hi', 'bye', 'hello', 'hello there', 'Hello!']
```

- **优点**：逻辑简单、语义清晰、精确率极高；且完全符合 MapReduce 范式，易于在 Spark/Ray 上横向扩展。
- **缺点**：只要多一个标点或换行符（如 `"Hello!"` vs `"hello"`），精确哈希就完全失效，无法捕捉近似重复。
- **C4 的 3-sentence span 去重警示**：[C4 (arXiv:1910.10683v4)](https://arxiv.org/pdf/1910.10683v4) 以“连续 3 个句子”为 Item 做精确去重并保留一份。需注意其副作用——当文档正中间的 3 句话因重复被抽走后，剩余文档的上下文连贯性（coherence）可能遭到破坏。

#### 工程补充：布隆过滤器（Bloom Filter）精确去重

在 [Dolma (2024)](https://arxiv.org/abs/2402.00159) 等大规模流式去重管线中，若将全量哈希集合存入内存哈希表会消耗数 TB 内存；工程上常采用**布隆过滤器（Bloom Filter）**——一个长度为 $m$ 比特的位数组配以 $k$ 个独立哈希函数，仅以 $O(1)$ 查询耗时和极低内存占用判断元素“绝对不在集合中”或“可能已存在”。其理论假阳性率（误判未见文档为重复并误删的概率）近似为：

$$
p \approx \left(1 - e^{-kn/m}\right)^k
$$

其中 $n$ 为已插入文档总数。下面给出一个可直接运行的流式布隆过滤器实现：

```python
import math
import mmh3

def compute_bloom_filter(items: list[str], m_bits: int, k_hashes: int):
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

### 3.4 Jaccard 相似度与 MinHash 近似集合匹配

为了在线性时间内识别“近似重复”，首先需要定义集合相似度。设文档已切分为 $n$-gram（Shingles）集合 $A$ 与 $B$，**Jaccard 相似度**定义为交并比：

$$
\text{Jaccard}(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

```python
A = {"1", "2", "3", "4"}
B = {"1", "2", "3", "5"}

def compute_jaccard(A, B):
    intersection = len(A & B)  # 3
    union = len(A | B)         # 5
    return intersection / union

jaccard = compute_jaccard(A, B)  # 运行输出: 0.6
```

若两篇文档的 $\text{Jaccard}(A, B) \ge \tau$，则判定为**近似重复（near duplicates）**。

#### MinHash 核心定理

普通哈希旨在让不同文档尽量不碰撞；而 **MinHash** 则反向设计一个随机哈希函数 $h$，使得两文档哈希签名相等的概率**恰好等于**它们的 Jaccard 相似度：

$$
\Pr[h(A) = h(B)] = \text{Jaccard}(A, B)
$$

```python
import mmh3

def minhash(S: set[str], seed: int):
    return min(mmh3.hash(x, seed) for x in S)
```

从特征矩阵（Characteristic Matrix）视角极易理解这一性质：

| 元素 (Item) | 集合 $A$ | 集合 $B$ |
| :--- | :---: | :---: |
| `1` | 1 | 1 |
| `2` | 1 | 1 |
| `3` | 1 | 1 |
| `4` | 1 | 0 |
| `5` | 0 | 1 |

随机哈希函数等价于对全集 `{1, 2, 3, 4, 5}` 施加一次均匀随机置换。观察集合 $A$ 和 $B$ 在该置换下各自排在最前面（哈希值最小）的元素：全集中的每个元素成为排头兵的概率完全相等：
- 若排在最前面的是共有元素 `1, 2, 3` 之一，则 $A$ 与 $B$ 的最小元素相同，发生碰撞；
- 若排在最前面的是独有元素 `4` 或 `5`，则 $A$ 与 $B$ 的最小元素必然不同。

因此碰撞概率精确等于 $|A \cap B| / |A \cup B|$。使用 $n=100$ 个独立随机种子验证上述代码：

```python
n = 100  # 生成 100 个独立随机哈希函数
matches = [minhash(A, seed) == minhash(B, seed) for seed in range(n)]
estimated_jaccard = len([m for m in matches if m]) / len(matches)  # 运行输出: 0.6
assert abs(estimated_jaccard - jaccard) < 0.01
```

### 3.5 局部敏感哈希（Locality Sensitive Hashing, LSH）

单次 MinHash 仅能保证 $\Pr[A, B \text{ 碰撞}] = \text{Jaccard}(A, B)$，随机性太强（例如相似度 0.8 仍有 20% 漏检，相似度 0.2 仍有 20% 误碰），无法直接实现“相似度大于阈值才碰撞”的陡峭过滤效果。解决方案是采用 **LSH 分段（Banding）技术**（参考 [MMDS 第 3 章](http://infolab.stanford.edu/~ullman/mmds/ch3n.pdf)）。

将 $n = b \cdot r$ 个 MinHash 签名切分为 **$b$ 个波段（bands）**，每个波段包含 **$r$ 个哈希函数**（以 $n=12, b=3, r=4$ 为例）：

```text
h1 h2 h3 h4  |  h5 h6 h7 h8  |  h9 h10 h11 h12
```

**碰撞判定规则（AND-OR 结构）**：只要存在**至少一个波段（OR）**，使得该波段内的**全部 $r$ 个哈希值（AND）** 在文档 $A$ 与 $B$ 上完全相等，即判定 $A$ 和 $B$ 碰撞为候选重复对。

给定真实相似度 $s = \text{Jaccard}(A, B)$，碰撞概率推导如下：
- 某个固定波段内 $r$ 个哈希全部匹配的概率：$p_{\text{match}} = s^r$；
- 该波段不匹配的概率：$1 - s^r$；
- 全部 $b$ 个波段均不匹配的概率：$(1 - s^r)^b$；
- 至少有一个波段匹配的碰撞概率：

$$
\Pr[A, B \text{ 碰撞}] = 1 - \left(1 - s^r\right)^b
$$

```python
def get_prob_collision(sim, b, r):
    prob_match = sim ** r                        # 单个波段全部匹配的概率
    prob_collision = 1 - (1 - prob_match) ** b   # 至少一个波段匹配的碰撞概率
    return prob_collision

# 示例：sim=0.8, b=5, r=10
prob_collision = get_prob_collision(sim=0.8, b=5, r=10)  # 运行输出: 0.43330782041120397
```

![LSH 分段参数 b 与 r 构造的 S 形碰撞概率曲线示意图](https://cdn.sanity.io/images/vr8gru94/production/b470799575b8e77911bacb8500977afef06d6c85-1280x720.png)

#### 超参数 $(b, r)$ 对 S 曲线的调控规律

在讲义实测对比 `sims = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98]` 中，不同 $(b, r)$ 配置下的碰撞概率如下表所示：

| Jaccard 相似度 `sim` | $b=10, r=10$ | $b=10, r=20$（增大 $r$：变陡且右移） | $b=20, r=20$（增大 $b$：左移提高召回） |
| :---: | :---: | :---: | :---: |
| `0.70` | `0.2491` | `0.0080` | `0.0158` |
| `0.75` | `0.4399` | `0.0313` | `0.0615` |
| `0.80` | `0.6789` | `0.1095` | `0.2070` |
| `0.85` | `0.8884` | `0.3265` | `0.5464` |
| `0.90` | `0.9863` | `0.7264` | `0.9252` |
| `0.95` | `0.9999` | `0.9882` | `0.9999` |
| `0.98` | `1.0000` | `1.0000` | `1.0000` |

- **增大 $r$（每段哈希数）**：要求段内同时命中更多哈希，匹配变难，S 曲线更陡峭且**向右移动**；
- **增大 $b$（波段数）**：提供更多次碰撞机会，匹配变易，S 曲线**向左移动**。

![调整波段数 b 与每段长度 r 时 LSH S 曲线的左右平移与陡度变化](https://cdn.sanity.io/images/vr8gru94/production/aace49fa240778e8ecf6e85ad08a2de7f5385566-1280x720.png)

以 [Lee et al. (2021, arXiv:2107.06499)](https://arxiv.org/pdf/2107.06499) 的真实配置为例：$n = 9000, b = 20, r = 450$。相变陡降点（threshold）出现在：

```python
b = 20
r = 450
threshold = (1 / b) ** (1 / r)       # 运行输出: 0.9933649271209614
prob_match = 1 / b                    # 运行输出: 0.05
prob_collision = 1 - (1 - 1 / b) ** b # 运行输出: 0.6415140775914581 (约等于 1 - 1/e)
```

在阈值 $s^* = (1/b)^{1/r} \approx 0.9934$ 处，单个波段命中概率为 $1/b = 0.05$，总碰撞概率稳定收敛到常数 $1 - (1 - 1/b)^b \approx 1 - 1/e \approx 0.632$（当 $b=20$ 时为 $0.6415$）。

---

## 四、多源数据配比（Data Mixing）

现代大语言模型并非只训练在单一语料上，而是从网页、百科、代码、论文、书籍等多个数据源按一定权重混合采样。

![Marin 社区 Token 分布可视化工具（Token Count Viewer）展示多数据源构成](/assets/images/marin-token-viewer.png)

![The Pile 22 个子集的多样化数据构成与权重配比](https://stanford-cs324.github.io/winter2022/lectures/images/the-pile.png)

### 4.1 基线配比方法与有限数据源的 Epoching 陷阱

设数据源集合为 `{"Wikipedia", "CC", "GitHub"}`，一个候选配比分布例如 `p = {"Wikipedia": 0.3, "CC": 0.5, "GitHub": 0.2}`。常见基线方案包括：
- **直觉法（Vibes）**：依据人工经验手动设定 $p(s)$（工业界相当常见）；
- **均匀采样（Uniform）**：$p(s) \propto 1$；
- **按规模成比例采样（Proportional）**：$p(s) \propto \text{num\_tokens}(s)$。

直觉上应当**上调高质量数据源的权重**，但必须面对两个约束：
1. **保持多样性**：文学、代码、学术论文等不同模态/领域之间不可相互替代，缺一不可；
2. **数据源体积有限导致的过拟合（Epoching）**：如果给一个体量很小的高质量数据源分配过高的采样权重，在万亿级 token 训练过程中模型会对该数据源反复遍历多轮（epoching），从而引发严重过拟合。

讲义给出一个极其关键的数量级核算示例：

```python
def billion(x):
    return x * 10**9

def trillion(x):
    return x * 10**12

source_token_counts = {
    "low": trillion(10),   # 10T tokens（体量充裕的低质/通用数据源）
    "high": billion(10),   # 10B tokens（体量稀缺的高质量数据源）
}
p = {"low": 0.5, "high": 0.5}  # 看似均衡的拍脑袋配比
train_tokens = trillion(1)     # 总训练预算 1T tokens

low_num_epochs = (p["low"] * train_tokens) / source_token_counts["low"]    # 0.05 轮
high_num_epochs = (p["high"] * train_tokens) / source_token_counts["high"] # 50.0 轮！
```

当 `high` 源仅占 10B tokens 却分走 50% 的 1T 采样预算时，该数据源将被反复训练 **50 个 Epoch**，极易导致记忆背诵与泛化退化！

### 4.2 UniMax：带轮次硬上限的均衡采样

针对多语言模型语料不均衡问题，[UniMax (arXiv:2304.09151)](https://arxiv.org/abs/2304.09151) 提出改进：
- 早期工作常采用温度幂律插值 $p(s) \propto \text{num\_tokens}(s)^\alpha$（$\alpha \in [0, 1]$，在均匀采样与比例采样间折中）；
- **UniMax 核心思想**：尽可能趋近均匀采样，但对任意数据源的遍历轮次施加**硬上限 $C$**（即对所有源 $s$ 约束 $p(s) \cdot \text{num\_training\_tokens} \le C \cdot \text{num\_tokens}(s)$，如上限设 4 轮），一旦某小语种/数据源触及轮次上限，即将剩余配额分配给其余未触顶的数据源。

### 4.3 基于回归的自动配比：RegMix 与 OLMix

为了系统化寻找最优配比，[RegMix (arXiv:2407.01492)](https://arxiv.org/abs/2407.01492) 与 [OLMix (arXiv:2602.12237)](https://arxiv.org/pdf/2602.12237) 将数据配比转化为类似于 Scaling Laws 的代理优化问题：

![RegMix 基于小规模训练与回归代理模型搜寻最优数据配比的流程示意图](/assets/images/regmix.png)

![不同数据配比方法（RegMix、DoReMi、OLMix 等）在下游评测上的对比](/assets/images/data-mixing-methods.png)

其核心流程为：
1. 在概率单纯形上定义配比采样分布 $p$（例如 Dirichlet 分布）；
2. 在小尺度模型上运行一批不同配比实验，训练回归代理模型（如线性回归或梯度提升树 GBDT）拟合“配比向量 $\to$ 目标指标”；
3. 基于下游基准评测损失定义优化目标（需注意避免对特定评测集过拟合）；
4. 权衡小尺度代理训练成本与大尺度外推精度。

这一范式隐含了两大关键前提假设：
- **希望 1**：回归代理模型在其极小值点附近足够精准；
- **希望 2**：在小尺度模型上搜出的最优数据配比能够无偏迁移到大尺度模型训练中。

### 4.4 尺度依赖陷阱与模拟 Epoch（Simulated Epoching）

然而，小尺度向大尺度的迁移至少存在一个致命的**尺度依赖效应**：
- 若在小尺度上仅训练 `10B` tokens，由于总 token 数少，`p = {"low": 0.1, "high": 0.9}` 不会对 `10B` 体量的 `high` 源产生多轮重复，因此实验往往偏好把绝大部分权重压在 `high` 上；
- 但若直接将该配比迁移到 `1T` tokens 的大规模正式训练，`high` 源将被重复训练 90 轮而彻底过拟合！

为解决这一错位，[Simulated Epoching (arXiv:2501.11747)](https://arxiv.org/pdf/2501.11747) 提出**“让小尺度模拟大尺度的真实环境”**——具体做法是按训练预算缩放比例，对所有数据源进行等比例下采样：

```python
small_run_tokens = billion(10)
large_run_tokens = trillion(1)
ratio = small_run_tokens / large_run_tokens  # 0.01

downsampled_source_token_counts = {
    s: count * ratio for s, count in source_token_counts.items()
}
# 结果: {'low': 100B tokens, 'high': 100M tokens}
```

经过等比例下采样后，在 10B 小尺度试验中一旦对 `high` 分配过高权重，同样会暴露出多轮 epoch 过拟合导致的验证集恶化，从而迫使优化器自动收敛到更稳健均衡的配比（例如 `p = {"low": 0.7, "high": 0.3}`）。工程实践中，还常配合 **退火阶段（Annealing / Mid-training）**：在预训练最后 5%～10% 的学习率衰减阶段，有意识地将混合权重切换为高比例的数学、代码、百科等稀缺极高质量子集，以极低总轮次完成能力冲刺。

> **本节小结**：数据配比决定了多领域知识的权重分配；基于小尺度回归建模是求解最优配比的有效手段，但必须通过轮次硬上限或模拟下采样（Simulated Epoching）对重复训练过拟合保持警惕。

---

## 五、后训练与合成数据（Post-training & Synthetic Data）

进入中训练（Mid-training）与后训练（SFT / 推理增强）阶段后，构建数据的通用配方可概括为三步：
1. **定义环境集合（Environments）**；
2. **定义任务 / 提示词集合（Tasks / Prompts）**；
3. **从强教师模型（Teacher）收集高质量响应与交互轨迹**。

除前文提及的 **phi-1** 教科书级合成编程数据外，**Cosmopedia**（HuggingFace 使用 Mixtral-8x7B 根据网页主题合成的教科书、博客与故事集）也代表了将合成数据引入预/中训练的早期典型实践；而在当代推理与代码智能体前沿，重点已进一步转向多步推理轨迹与软件工程仓库环境。

### 5.1 OpenThoughts：推理合成数据与教师模型选择

[OpenThoughts (arXiv:2506.04178)](https://arxiv.org/abs/2506.04178) 构建了 **120 万（1.2M）** 条推理训练样本，采用 **QwQ-32B** 作为教师模型：
- 题目采集自 **27 个**人工与合成数据源（包括 StackExchange、NuminaMath、Chemistry 等）。

![OpenThoughts 数据集涵盖的 27 类人工与合成题目来源分布](/assets/images/openthoughts-sources.png)

![OpenThoughts 合成推理数据构建与筛选管线流程](/assets/images/openthoughts-pipeline.png)

OpenThoughts 的系统消融实验揭示了若干反直觉但极为重要的工程规律：
- **每个 Prompt 采样多条回复（如 16 条）** 对提升学生模型性能大有裨益；
- **更强的模型并不一定是更好的教师**：实验表明，使用 **QwQ-32B** 作为教师蒸馏出的学生模型，效果优于使用能力更强的 **DeepSeek-R1** 作为教师；
- **答案正确性过滤（Answer Filtering）并无明显帮助**（保留推理过程丰富的样本往往比只留校验正确的结果更有效）；
- **小而精的高质量源优于大而杂的多样源**：例如专注于优质数学题的 `OpenMath-2-Math` 表现优于体量更大但混杂的数据源组合。

### 5.2 SWE-smith：在真实代码库中合成 Bug 任务

[SWE-smith (arXiv:2504.21798)](https://arxiv.org/abs/2504.21798) 解决软件工程（SWE）智能体任务稀缺的问题：

![SWE-smith 基于真实代码仓库自动注入 Bug 生成软件工程任务的流程](/assets/images/swe-smith.png)

- **半合成范式**：给定一个真实开源代码仓库，让语言模型反向**注入 Bug**（破坏现有可通过的单元测试），从而自动构造出可验证的修复任务。
- **产出规模**：仅从 **128 个 GitHub 仓库**即批量生成了 **50,000（50K）个 SWE 任务**。

### 5.3 SWE-Zero 与 SWE-Hero：无执行反馈的代码世界模型

[SWE-Zero (arXiv:2604.01496)](https://arxiv.org/abs/2604.01496) 直面 SWE 数据合成最大的基础设施痛点：
- **环境依赖难题**：与纯数学或算法竞赛题不同，真实 SWE 任务依赖复杂的 Python/系统环境；为数千个仓库分别编译并维护可运行的 Docker 镜像是一场**基础设施噩梦**。
- **核心发现**：强代码大模型本身已经内化了代码语义的**“内部世界模型（internal world model）”**，即便不提供真实代码执行反馈，依然能够推理并解决大量 SWE 任务。

![强模型在无代码执行反馈条件下的 SWE 任务求解能力验证](/assets/images/swezero-noexec.png)

基于这一发现，SWE-Zero 构建了如下管线：
- **SWE-Zero**：采集 **150K GitHub PR**，利用 OpenHands 智能体脚手架生成 **300K 条无需仓库级执行的智能体轨迹**。工程细节上，必须**清除目标节点之后的未来 Git 提交记录**，防止智能体通过查看 commit 历史作弊（即 **“git hacking”**）；教师模型选用 **Qwen3-Coder-480B**，随后仍尝试执行部分轨迹进行后验过滤。
- **SWE-Hero**：作为补充，构建了 **13K 条需要真实执行反馈**的硬核智能体轨迹。

![SWE-Zero 提示词与防 Git Hacking 仓库环境构造示意图](/assets/images/swezero-prompt.png)

![SWE-Zero 与 SWE-Hero 在 SWE-bench 等评测上的性能对比结果](/assets/images/swezero-results.png)

### 5.4 SWE-rebench 与 SWE-ZERO-12M-trajectories

- **[SWE-rebench (arXiv:2505.20411)](https://arxiv.org/pdf/2505.20411)**：从 GitHub 与 GitHub Archive 提取 **450K PR**，利用 **Qwen 2.5-72B-Instruct** 自动完成依赖环境安装与 PR 质量评估，最终从 **3.4K 个 GitHub 仓库**筛选出 **21K 个可交互 Python SWE 任务**。

![SWE-rebench 从 GitHub PR 自动化构建交互式 Python 软件工程任务管线](/assets/images/swe-rebench.png)

- **[SWE-ZERO-12M-trajectories](https://huggingface.co/datasets/AlienKevin/SWE-ZERO-12M-trajectories)**：将无执行环境轨迹规模进一步推升至 **1200 万（12M）条**：
  - 任务底池来自 **SWE-rebench-v2**（包含 32K 可执行任务与 120K 不可执行任务）；
  - 使用极轻量级模型 `mini-coder-1.7b`（`50.4 pass@100`）配合 `mini-swe-agent` 脚手架进行超高吞吐轨迹采样（可参见 [数据集会话示例](https://huggingface.co/datasets/AlienKevin/SWE-ZERO-12M-trajectories/viewer/default/train?row=5&conversation-viewer=0)）。

---

## 六、全讲总结（Summary）

- **数据过滤（Filtering）**：训练轻量分类器（语言识别、质量打分、毒性识别）刻画“什么是好数据”，在万亿级原始语料中高效泛化抽取高质量子集。
- **大规模去重（Deduplication）**：利用非密码学哈希、布隆过滤器与 MinHash + LSH 分段实现近似线性时间 $O(N)$ 的模糊匹配，提升训练效率并消除记忆风险。
- **数据配比（Mixing）**：先在小尺度试验不同数据源组合并拟合代理回归（RegMix / OLMix），再借助轮次上限（UniMax）与模拟下采样（Simulated Epoching）安全外推至大尺度训练。
- **后训练与合成数据（Post-training & Synthetic Data）**：题目生成涵盖全合成、半合成（真实环境 + 合成任务如 SWE-smith）与真实数据（GitHub PR）三条路径；高质响应依赖强且“善教”的教师模型；代码环境维护极其繁琐，工程成败往往取决于大量细节与严格过滤。
- **工程本质**：大量数据工程本质上是领域相关的精细化手艺，离不开持续抽样检视（looking at examples）与反复迭代。
