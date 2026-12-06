本讲对应 Stanford CS336（2026 春季）`lecture_14.py`（Data II），承接 [第 13 讲：预训练数据来源与生态演进](../lec13-data-sources/)。上一讲梳理了数据采集链路——从**在线服务**（如 GitHub）到**转储/抓取归档**（如 GitHub Archive），再到**加工后的数据集**（如 The Stack）——并讨论了**服务条款**（Terms of Service）与**版权问题**（开源许可证或合理使用）。本讲聚焦数据工程流水线的核心算法与实践：

- **数据流水线**（Data Pipeline）：格式转换（Transformation）、数据过滤（Filtering）、大规模去重（Deduplication）与多源配比（Mixing）。
- **中训练与监督微调**（Mid-training + SFT）：合成数据（Synthetic Data）与智能体轨迹构建。

以下为讲义源码 `lecture_14.py` 开篇导入的依赖与核心参考文献对象：

```python
from dataclasses import dataclass
import numpy as np
import itertools
import mmh3
from edtrace.file_util import download_file
from edtrace import text, image, link
from lecture_13 import the_pile
from lecture_util import article_link, post_link
from references import dolma_2024, the_pile_2020, dclm_2024
```

---

## 一、原始数据格式转换（Transformation）

原始抓取数据并不是直接可用的纯文本，它们通常以 **HTML 网页**、**PDF 文档**（例如 arXiv 论文）或**目录结构**（例如代码仓库）的形式存在。

### 1.1 HTML 转文本

将 HTML 转换为纯文本是预训练数据处理中最主要的格式转换环节：

- **去除样板并提取正文**：剔除导航栏、广告、页脚等页面样板（boilerplate），抽取主体内容。
- **非文本元素的取舍**：网页中的图像、表格等结构化信息应当如何处理？
- **本质上有损**（Inherently lossy）：将二维网页 DOM 树线性化（linearize）为一维文本序列，必然丢失部分版面与结构信息。
- **主流规则抽取工具**：`trafilatura`、`resiliparse`、`jusText`、`lynx` 等。
- **抽取准确率至关重要**：[DataComp-LM（DCLM, 2024）](https://arxiv.org/abs/2406.11794) 对比了直接使用 Common Crawl 提供的 WET 文本与从原始 HTML 重新抽取文本的效果，表明高质量的文本抽取能显著提升下游模型性能。

![DCLM 中不同 HTML 文本抽取方案（WET 与自定义抽取器）对下游评测性能的影响](/assets/images/dclm-wet.png)

### 1.2 PDF 解析：FinePDFs

针对网页中大量存在的 PDF 文档，[FinePDFs（HuggingFaceFW 博客）](https://huggingface.co/spaces/HuggingFaceFW/FinePDFsBlog) 构建了一套面向大规模 PDF 的处理管线：

![FinePDFs 数据管线与 PDF 解析处理流程概览](https://huggingfacefw-finepdfsblog.hf.space/_astro/pdf-description.Cb49jXc6_Z17eX4E.webp)

- **数据来源**：Common Crawl。
- **重抓取截断的 PDF**：由于 PDF 文件体积通常较大，Common Crawl 抓取时经常发生截断，因此需要对被截断的 PDF 进行**重新抓取**（recrawl）。
- **高速 OCR 与解析**：采用基于视觉语言模型（VLM）的 **RolmOCR** 或文档解析工具 **Docling**，并针对大规模吞吐进行性能优化。
- **大规模清洗与过滤**：配套执行大量清理和筛选规则。
- **现存局限**：即便经过专门解析，仍会丢失大量原始版面布局（layout）信息。

---

## 二、数据过滤（Filtering）

### 2.1 算法原语与通用框架

数据过滤的核心算法原语可以抽象为：给定少量高质量的**目标数据**（target data）$T$ 与海量的**原始数据**（raw data）$R$，从 $R$ 中找出与 $T$ 相似的子集 $T'$。

![原始数据 R 与目标数据 T 的筛选范式示意图：从海量原始语料 R 中抽取与目标分布 T 相似的子集 T'](/assets/images/raw-target-schema.png)

这一原语涵盖三类核心应用场景：

- **语言识别**（Language identification）：区分目标语言与非目标语言（例如英文与其他语言）。
- **质量过滤**（Quality filtering）：区分高质量文本与低质量文本。
- **毒性过滤**（Toxicity filtering）：区分无害文本与有毒有害文本。

过滤算法必须满足两项核心设计诉求（Desiderata）：

- **从目标数据泛化**：希望筛出的 $T'$ 与 $T$ 分布相似但内容不重合（即 $T$ 与 $T'$ 应当是不同的样本集合，具备泛化能力）。
- **极高的运行速度**：算法必须在体量极其庞大的原始语料 $R$ 上全量运行，计算开销必须极低。

数据选择综述可参见 [arXiv:2402.16827](https://arxiv.org/abs/2402.16827)。该类方法的通用两步框架如下：

1. 基于 $R$ 和 $T$ 估计某种统计或判别模型，并导出打分函数 $\text{score}(x)$；
2. 依据得分保留 $R$ 中的样本。

主流打分分类器分为两类：

- **目标分布 $T$ 的生成式模型**（如 KenLM）：$\text{score}(x) = p_T(x)$；
- **轻量级判别分类器**（如 fastText）：$\text{score}(x) = p(T \mid x)$。

使用方式：保留满足 $\text{score}(x) \ge \text{threshold}$ 的样本 $x$（或按得分随机采样保留）。

**是否采用基于模型的过滤？**

- 一部分知名数据集刻意不使用基于模型的过滤，仅依赖启发式规则（C4、Gopher、RefinedWeb、FineWeb、Dolma）；
- 另一部分采用基于模型的过滤（GPT-3、LLaMA、DCLM），且该范式正在成为行业标准。

### 2.2 典型过滤案例

#### 语言识别（Language Identification）

- **目标**：筛选特定语言的文本（例如英文）。
- **工具**：[fastText 语言识别模型](https://fasttext.cc/docs/en/language-identification.html)，一款开箱即用的轻量级分类器。
- **语言覆盖**：支持 **176 种语言**。
- **训练语料**：基于多语言站点构建，包括 Wikipedia、Tatoeba（翻译例句站点）和 SETimes（东南欧多语新闻站点）。
- **工程实践**：[Dolma（2024）](https://arxiv.org/abs/2402.00159) 保留满足 $p(\text{English}) \ge 0.5$ 的网页。

#### OpenMathText

[OpenMathText（arXiv:2310.06786）](https://arxiv.org/pdf/2310.06786) 旨在从 Common Crawl 中策展大规模数学文本语料：

- **规则初筛**：使用启发式规则过滤（例如检测是否包含 LaTeX 命令）。
- **KenLM 生成式过滤**：在 ProofPile 上训练 KenLM 语言模型，仅保留困惑度 $\text{perplexity} < 15000$ 的文本。
- **fastText 分类器精筛**：训练 fastText 分类器预测文档是否属于数学写作；若样本已命中数学规则，阈值设为 **0.17**，否则设为更严格的 **0.8**。
- **结果**：最终产出 **14.7B tokens**；用该语料训练的 **1.4B 模型**，表现超越了在 **20 倍数据量**上训练的对比模型。

#### GPT-3

[GPT-3（arXiv:2005.14165，Appendix A）](https://arxiv.org/pdf/2005.14165) 采用线性分类器配合随机采样策略清洗 Common Crawl：

- **正样本**：采自 `{Wikipedia, WebText2, Books1, Books2}`。
- **负样本**：采自 Common Crawl。
- **模型训练**：基于词级特征（参见 [Apache Spark Tokenizer](https://spark.apache.org/docs/latest/ml-features#tokenizer)）训练线性分类器。
- **按得分随机保留**：不采用一刀切的硬截断，而是根据得分以 Pareto 分布随机决定是否保留文档：

```python
def keep_document(score: float) -> bool:
    return np.random.pareto(9) > 1 - score
```

在 NumPy 中，`np.random.pareto(a)` 生成 Lomax 分布随机变量 $Y \ge 0$，其生存函数为 $\Pr[Y > y] = (1 + y)^{-a}$。当 `score` $\in [0, 1]$ 趋近于 $1$ 时，$1 - \text{score} \to 0$，文档保留概率 $(2 - \text{score})^{-9}$ 趋近于 $1$；而得分偏低的文档仍保有非零的尾部保留概率，从而兼顾语料多样性。

#### LLaMA 与 RedPajama

[LLaMA（arXiv:2302.13971）](https://arxiv.org/pdf/2302.13971)（及开源复现 RedPajama）采用如下正负例构造：

- **正样本**：**被 Wikipedia 引用的外部网页**（pages **referenced** by Wikipedia）。
- **负样本**：Common Crawl 随机样本。
- **筛选策略**：保留被分类器判定为正例的文档。

#### phi-1

[phi-1（arXiv:2306.11644）](https://arxiv.org/pdf/2306.11644) 的核心理念是用极高质量的教科书级数据训练小规模模型（1.5B），语料由 GPT-3.5（后期升级为 GPT-4）合成数据与筛选数据共同构成：

```python
R = "Python subset of the Stack"   # Raw data
prompt = "determine its educational value for a student whose goal is to learn basic coding concepts"
T = "Use GPT-4 with this prompt to classify 100K subset of R to get positive examples"
```

- 使用预训练 CodeGen 模型的输出嵌入（output embedding），在 GPT-4 标注的 100K 样本 $T$ 上训练**随机森林分类器**（random forest classifier）。
- 用该分类器对全量 $R$ 进行推理，选取被判为正例的数据。
- 在 [HumanEval](https://huggingface.co/datasets/openai_humaneval) 上的评测对比：
  - 在原始 The Stack Python 子集上训练 1.3B 语言模型（96K 步）：性能为 **12.19%**；
  - 在新过滤子集上训练 1.3B 语言模型（仅 36K 步）：性能提升至 **17.68%**，步数大幅减少且效果显著更优。

#### Dolma 中的毒性过滤

[Dolma（2024）](https://arxiv.org/abs/2402.00159) 的毒性过滤流程如下：

- **训练数据集**：2018 年 [Jigsaw Toxic Comments 数据集](https://www.kaggle.com/datasets/julian3833/jigsaw-toxic-comment-classification-challenge)。
- **项目初衷**：帮助人们改善线上讨论质量（参见 [Kaggle 竞赛背景讨论](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/discussion/46064)）。
- **标注体系**：来自 Wikipedia 讨论页的评论，标注维度包含 `{toxic, severe_toxic, obscene, threat, insult, identity_hate}`。

### 2.3 过滤阈值的尺度依赖效应（Scale-dependent Effects）

数据过滤不存在单一不变的全局最优阈值：

- **训练时长更长（需要更多 token）**：应放宽过滤门槛，获取更多（质量略低但体量充足的）数据；
- **训练时长更短（token 预算有限）**：应提高过滤门槛，只保留少量最高质量的数据。

![不同训练规模与数据预算下过滤阈值的尺度依赖效应](/assets/images/data-filtering-scale.png)

> **本节小结**：数据过滤是构建优秀大语言模型的关键环节。其核心配方是先定义目标数据 $T$（刻画“好数据长什么样”），再通过高效算法将其泛化外推到海量原始数据 $R$。

---

## 三、大规模去重（Deduplication）

### 3.1 重复类型、实例与去重收益

语料中的重复可分为两大类：

- **精确重复**（Exact duplicates）：完全相同的副本，例如镜像站点（如 [Project Gutenberg Mirrors](https://www.gutenberg.org/MIRRORS.ALL)）和未修改的 GitHub Forks。
- **近似重复**（Near duplicates）：主体一致、仅相差少数几个 token 的文本。常见情形包括：
  - 服务条款与开源软件许可证（例如全网代码库中海量出现的 [MIT License](https://opensource.org/license/mit)）；
  - 公式化写作（复制粘贴或由模板批量生成）；
  - 复制粘贴引入的轻微格式差异。

![语料中模板化与公式化重复文本示例统计](https://d3i71xaburhd42.cloudfront.net/4566c0d22ebf3c31180066ab23b6c445aeec78d5/5-Table1-1.png)

一个典型案例是，下面这段商品描述在 C4 数据集中足足重复了 **61,036 次**（参见 [Amazon 示例页面](https://www.amazon.co.uk/suryagede-100-Graffiti-Gas-Mask/dp/B07CRHT3RG)）：

> “by combining fantastic ideas, interesting arrangements, and follow the current trends in the field of that make you more inspired and give artistic touches. We’d be honored if you can apply some or all of these design in your wedding.  believe me, brilliant ideas would be perfect if it can be applied in real and make the people around you amazed!”

论文 [*Deduplicating Training Data Makes Language Models Better*（Lee et al., 2021, arXiv:2107.06499）](https://arxiv.org/pdf/2107.06499) 证明了去重的两项核心收益：

- **提升训练效率**：剔除冗余内容后总 token 数减少，训练更高效；
- **避免死记硬背**（Avoid memorization）：降低模型逐字复现训练语料的风险，有助于缓解版权与隐私隐患。

### 3.2 设计空间与算法挑战

构建去重系统需要明确三个设计维度：

1. **对象粒度**（Item）：以句子、段落还是整篇文档为单位？
2. **匹配方式**（Match）：采用精确匹配、判断是否存在公共子项，还是按公共子项占比判定？
3. **处置动作**（Action）：全部删除，还是仅保留一份（remove all but one）？

**核心挑战**：去重在本质上是将每个对象与所有其他对象进行比较（朴素比对复杂度为 $O(N^2)$）。为了扩展到互联网级语料，必须使用**线性时间复杂度**的算法。

### 3.3 哈希函数（Hash Functions）

- 哈希函数 $h$ 将任意对象映射为一个紧凑的哈希值（整数或字符串），其存储体积远小于原对象。
- **哈希碰撞**（Hash collision）：指不同的输入 $x \neq y$ 映射到相同哈希值 $h(x) = h(y)$。

工程实践中需要在计算效率与抗碰撞能力之间权衡（参见 [Hashing Algorithm Speed vs. Uniqueness 讨论](https://softwareengineering.stackexchange.com/questions/49550/which-hashing-algorithm-is-best-for-uniqueness-and-speed)）：

- **密码学哈希函数**（如 SHA-256）：强抗碰撞，但计算较慢（常用于比特币等安全场景）。
- **非密码学哈希函数**（如 DJB2、MurmurHash、CityHash）：不具备抗恶意碰撞安全性，但速度极快，广泛用于哈希表与大规模数据处理。

本讲示例统一使用 `mmh3`（MurmurHash3）：

```python
h = mmh3.hash("hello")  # @inspect h
```

### 3.4 精确去重（Exact Deduplication）

#### 简单示例

- **Item**：字符串；
- **Match**：精确匹配；
- **Action**：每组重复仅保留一个。

```python
# Original items
items = ["Hello!", "hello", "hello there", "hello", "hi", "bye"]  # @inspect items

# Compute hash -> list of items with that hash
hash_items = itertools.groupby(sorted(items, key=mmh3.hash), key=mmh3.hash)

# Keep one item from each group
deduped_items = [next(group) for h, group in hash_items]  # @inspect deduped_items
```

上述代码将重复出现的 `"hello"` 合并为一份，保留其余 5 个互不相同的字符串：

- **优点**：实现简单、语义清晰、精确率高；
- **缺点**：无法处理近似重复（如 `"Hello!"` 与 `"hello"` 无法匹配）；
- **可扩展性**：该实现遵循 MapReduce 风格（先映射哈希键、按哈希键排序分组，再每组归约取首项），非常容易并行化并扩展至分布式集群。

#### C4 的三句片段精确去重

[C4（arXiv:1910.10683v4）](https://arxiv.org/pdf/1910.10683v4) 采用了更细粒度的精确去重策略：

1. **Item**：连续 3 个句子构成的片段（3-sentence spans）；
2. **Match**：精确匹配；
3. **Action**：仅保留一份，删除其余出现位置。

**警示**：当一篇文档中间的某段 3 句片段被挖除后，剩余上下文的连贯性（coherence）可能会被破坏。

### 3.5 Jaccard 相似度与 MinHash

为了解决近似重复问题，我们需要先定义集合相似度，再通过哈希实现线性时间近似匹配。

#### Jaccard 相似度（Jaccard Similarity）

对于两个集合 $A$ 与 $B$（例如文档切分出的 $n$-gram 集合），Jaccard 相似度定义为交集大小与并集大小之比：

$$
\text{Jaccard}(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

```python
A = {"1", "2", "3", "4"}
B = {"1", "2", "3", "5"}

def compute_jaccard(A, B):
    intersection = len(A & B)  # @inspect intersection
    union = len(A | B)  # @inspect union
    return intersection / union
jaccard = compute_jaccard(A, B)  # @inspect jaccard
```

对于上例，$|A \cap B| = 3$，$|A \cup B| = 5$，因此 `jaccard = 0.6`。

**定义**：若两篇文档的 Jaccard 相似度满足 $\text{Jaccard}(A, B) \ge \text{threshold}$，则称它们为**近似重复**（near duplicates）。算法挑战在于如何在**线性时间**内找出这些近似重复对。

#### MinHash

**MinHash** 定义了一种随机哈希函数 $h$，使得两集合哈希碰撞的概率**精确等于**它们的 Jaccard 相似度：

$$
\Pr[h(A) = h(B)] = \text{Jaccard}(A, B)
$$

通常哈希函数希望不同对象尽量不发生碰撞；而在这里，我们刻意让碰撞概率依赖于对象间的相似度：

```python
def minhash(S: set[str], seed: int):
    return min(mmh3.hash(x, seed) for x in S)
```

借助特征矩阵（Characteristic Matrix）可以直观证明该性质：

```text
item | A | B
1    | 1 | 1
2    | 1 | 1
3    | 1 | 1
4    | 1 | 0
5    | 0 | 1
```

随机哈希函数等价于在全集元素 `{1, 2, 3, 4, 5}` 上诱导一个均匀随机排列。我们观察在该排列中集合 $A$ 排在最前面（哈希值最小）的元素和集合 $B$ 排在最前面的元素。全集中的每个元素成为首位（最小值）的概率均等：

- 若排在首位的是 `1`、`2` 或 `3`（位于 $A \cap B$ 中），则 $A$ 的首位元素等于 $B$ 的首位元素，即 $h(A) = h(B)$；
- 若排在首位的是 `4` 或 `5`（仅属于其中一个集合），则 $A$ 的首位元素不等于 $B$ 的首位元素，即 $h(A) \neq h(B)$。

因此碰撞概率恰好为 $3 / 5 = \text{Jaccard}(A, B)$。用 $n = 100$ 个随机种子实测验证：

```python
# Verify MinHash approximates Jaccard as advertised
n = 100  # Generate this many random hash functions
matches = [minhash(A, seed) == minhash(B, seed) for seed in range(n)]  # @stepover
estimated_jaccard = len([m for m in matches if m]) / len(matches)  # @inspect estimated_jaccard
assert abs(estimated_jaccard - jaccard) < 0.01
```

至此我们能够通过哈希估计相似度，但单个 MinHash 函数的一次碰撞并不足以判定 $\text{Jaccard}(A, B) > \text{threshold}$。

### 3.6 局部敏感哈希（Locality Sensitive Hashing, LSH）

参考教材 [Mining of Massive Datasets（MMDS）第 3 章](http://infolab.stanford.edu/~ullman/mmds/ch3n.pdf)。若仅使用单个 MinHash 函数，碰撞概率满足 $\Pr[A \text{ 与 } B \text{ 碰撞}] = \text{Jaccard}(A, B)$。虽然平均而言越相似的文档越容易碰撞，但随机方差太大。我们的目标是实现陡峭的阈值判定：当 $\text{Jaccard}(A, B) > \text{threshold}$ 时几乎必然碰撞，低于阈值时几乎不碰撞。为此必须把概率曲线**锐化**（sharpen）。

**解决方案**：使用 $n$ 个独立的 MinHash 函数，将其划分为 **$b$ 个波段**（bands），每个波段包含 **$r$ 个哈希函数**（满足 $n = b \cdot r$）：

```python
n = 12      # Number of hash functions
b = 3       # Number of bands
r = 4       # Number of hash functions per band
```

```text
h1 h2 h3 h4  |  h5 h6 h7 h8  |  h9 h10 h11 h12
```

**碰撞判定规则**：只要存在**某一个波段**（OR），其内部**全部 $r$ 个哈希函数**（AND）在 $A$ 和 $B$ 上返回完全相同的值，就判定 $A$ 与 $B$ 发生碰撞。正是这种波段间的 **AND-OR 结构** 锐化了阈值曲线。

给定相似度 $s = \text{Jaccard}(A, B)$：

- 某个固定波段内全部 $r$ 个哈希均匹配的概率为 $s^r$；
- 全部 $b$ 个波段至少有一个匹配（即 $A$ 与 $B$ 碰撞）的概率为：

$$
\Pr[A \text{ 与 } B \text{ 碰撞}] = 1 - \left(1 - s^r\right)^b
$$

```python
def get_prob_collision(sim, b, r):  # @inspect sim @inspect b @inspect r
    prob_match = sim ** r                        # Probability that a fixed band matches  @inspect prob_match
    prob_collision = 1 - (1 - prob_match) ** b   # Probability that some band matches  @inspect prob_collision
    return prob_collision

prob_collision = get_prob_collision(sim=0.8, b=5, r=10)  # @inspect prob_collision
```

当 `sim=0.8, b=5, r=10` 时，`prob_collision` 约为 `0.4333`。

![LSH 分段机制构造的 S 形碰撞概率曲线示意图](https://cdn.sanity.io/images/vr8gru94/production/b470799575b8e77911bacb8500977afef06d6c85-1280x720.png)

下面考察参数 $b$ 与 $r$ 对 S 形曲线的影响：

```python
sims = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98]
probs = {sim: get_prob_collision(sim=sim, b=10, r=10) for sim in sims}  # @inspect probs @stepover

# Increasing r sharpens the threshold and moves the curve to the right (harder to match)
probs = {sim: get_prob_collision(sim=sim, b=10, r=20) for sim in sims}  # @inspect probs @stepover

# Increasing b moves the curve to the left (easier to match)
probs = {sim: get_prob_collision(sim=sim, b=20, r=20) for sim in sims}  # @inspect probs @stepover
```

三组配置的碰撞概率数值对照如下：

| Jaccard 相似度 `sim` | $b = 10, r = 10$ | $b = 10, r = 20$（增大 $r$：更陡且右移） | $b = 20, r = 20$（增大 $b$：左移更易匹配） |
| :---: | :---: | :---: | :---: |
| `0.70` | `0.2491` | `0.0080` | `0.0158` |
| `0.75` | `0.4399` | `0.0313` | `0.0615` |
| `0.80` | `0.6789` | `0.1095` | `0.2070` |
| `0.85` | `0.8884` | `0.3265` | `0.5464` |
| `0.90` | `0.9863` | `0.7264` | `0.9252` |
| `0.95` | `0.9999` | `0.9882` | `0.9999` |
| `0.98` | `1.0000` | `1.0000` | `1.0000` |

- **增大 $r$**：锐化阈值并使曲线向**右移**（匹配条件更严苛）；
- **增大 $b$**：使曲线向**左移**（碰撞机会增多，更容易匹配）。

![调整波段数 b 与段内哈希数 r 对 LSH 碰撞概率曲线形态与阈值位置的影响](https://cdn.sanity.io/images/vr8gru94/production/aace49fa240778e8ecf6e85ad08a2de7f5385566-1280x720.png)

以 [Lee et al.（2021, arXiv:2107.06499）](https://arxiv.org/pdf/2107.06499) 中的实际配置为例：$n = 9000, b = 20, r = 450$。概率发生相变陡降的阈值（threshold）位于：

$$
s^* = \left(\frac{1}{b}\right)^{1/r}
$$

```python
b = 20
r = 450
threshold = (1 / b) ** (1 / r)  # @inspect threshold

prob_match = (1 / b)  # @inspect prob_match
prob_collision = 1 - (1 - 1 / b) ** b  #  @inspect prob_collision
```

在该阈值 $s^* \approx 0.9934$ 处：

- 单个固定波段匹配的概率为 `prob_match = 1 / b = 0.05`；
- $A$ 与 $B$ 发生碰撞的总概率收敛为一个常数 $1 - (1 - 1/b)^b \approx 1 - 1/e \approx 0.6321$（当 $b = 20$ 时，`prob_collision` 精确值为 `0.6415`）。

---

## 四、多源数据配比（Data Mixing）

大语言模型通常在多个异构数据源上联合训练。以下是 Marin 社区的 [Token Count Viewer](https://huggingface.co/spaces/marin-community/token-count-viewer) 与经典开源语料 [The Pile（2020）](https://arxiv.org/pdf/2101.00027.pdf) 的多源数据分布示例：

![Marin 社区 Token Count Viewer 展示的多数据源构成与体量分布](/assets/images/marin-token-viewer.png)

![The Pile 22 个子集的多源数据构成与采样权重](https://stanford-cs324.github.io/winter2022/lectures/images/the-pile.png)

核心问题在于：**应当在各个数据源上设定怎样的采样分布 $p(s)$？**

```python
def billion(x):
    return x * 10**9

def trillion(x):
    return x * 10**12

sources = {"Wikipedia", "CC", "GitHub"}
p = {"Wikipedia": 0.3, "CC": 0.5, "GitHub": 0.2}  # One possible data mixture
```

### 4.1 基线方法与有限数据源的重复训练陷阱

常见的基线配比方案有三类：

- **直觉法**（Vibes）：凭经验手动设定 $p(s)$（实践中非常普遍）；
- **均匀采样**（Uniform sampling）：对所有数据源等权重采样，$p(s) \propto 1$；
- **按规模成比例混合**（Proportional mixing）：按各数据源 token 总量成比例采样，$p(s) \propto \text{num\_tokens}(s)$。

直觉上应当**提高高质量数据源的权重**，但存在两项关键制约：

1. **保障多样性**：文学、代码、学术论文等不同来源之间不可相互替代，需要维持覆盖广度；
2. **数据源体积有限**：如果给一个小体量高质量数据源分配过高权重，训练中将不得不反复多轮遍历（epoch over it）。

第二点尤为关键且容易被忽视。来看下面这个数量级示例：

```python
source_token_counts = {
    "low": trillion(10),  # 10T tokens (abundant) @stepover
    "high": billion(10),  # 10B tokens (scarce) @stepover
}
p = {"low": 0.5, "high": 0.5}  # Naive data mixture
train_tokens = trillion(1)  # Train for 1T tokens @stepover
low_num_epochs = (p["low"] * train_tokens) / source_token_counts["low"]  # @inspect low_num_epochs
high_num_epochs = (p["high"] * train_tokens) / source_token_counts["high"]  # @inspect high_num_epochs
```

计算结果表明：`low_num_epochs = 0.05`，而 `high_num_epochs = 50.0`——对高质量数据反复训练 **50 个 epoch**，极易导致严重过拟合。

### 4.2 UniMax：轮次硬上限采样

针对多语言模型中不同语种数据量悬殊的问题，[UniMax（arXiv:2304.09151）](https://arxiv.org/abs/2304.09151) 提出改进方案：

- **早期方法**：在均匀采样与比例采样之间采用幂律插值，即 $p(s) \propto \text{num\_tokens}(s)^\alpha$（其中 $\alpha \in [0, 1]$）。
- **UniMax 思想**：尽可能均匀地采样各数据源，但对任意数据源的训练轮次施加一个**硬上限**（hard cap）$C$。
- 具体约束（讲义简记为 $p(s) \cdot \text{num\_training\_tokens} \le C$；按轮次严格展开即对所有数据源 $s$ 满足 $p(s) \cdot \text{num\_training\_tokens} / \text{num\_tokens}(s) \le C$），确保不会在任何稀缺数据源上过度重复。

### 4.3 基于回归的数据配比（Regression-based Mixing）

[RegMix（arXiv:2407.01492）](https://arxiv.org/abs/2407.01492) 与 [OLMix（arXiv:2602.12237）](https://arxiv.org/pdf/2602.12237) 将数据配比建模为回归优化问题：

![RegMix 通过小规模模型采样与回归拟合搜寻最优数据配比的流程示意图](/assets/images/regmix.png)

- 在配比向量 `p` 上定义采样分布（例如 Dirichlet 分布）；
- 选择回归建模方法（例如线性回归或梯度提升树 GBDT）；
- 基于下游评测指标定义回归目标（需警惕对特定评测集过拟合）；
- 权衡小尺度与大尺度之间的差异（在实验成本与外推精度之间折中）。

![不同数据配比方法在多基准评测上的性能对比](/assets/images/data-mixing-methods.png)

这一方法成立依赖于两项核心假设：

- **希望 1**：回归代理模型在其极小值点（minimizer）附近依然准确；
- **希望 2**：在小尺度上搜寻出的最优数据配比能够有效迁移至大尺度训练。

### 4.4 尺度依赖效应与模拟轮次（Simulated Epoching）

然而，小尺度向大尺度的迁移至少面临一个明显的**尺度依赖效应**：

```python
source_token_counts = {
    "low": trillion(10),  # 10T tokens (abundant) @stepover
    "high": billion(10),  # 10B tokens (scarce) @stepover
}
# If train small models on low token counts:
p = {"low": 0.1, "high": 0.9}  # More mass on high quality data
```

- 在总 token 数较少的小模型实验上，将 90% 权重分配给高质量数据 `high` 并不会触发多轮重复，因此小尺度优化往往偏向 `p = {"low": 0.1, "high": 0.9}`；
- 但如果将同一配比直接用于大尺度（如 1T tokens）正式训练，`high` 数据源将被反复遍历 90 个 epoch，造成严重过拟合。

为解决该问题，[Simulated Epoching（arXiv:2501.11747）](https://arxiv.org/pdf/2501.11747) 提出了一项贯彻本课程的通用思路：**让小尺度实验在统计特性上忠实模拟大尺度训练**。其具体实现是将所有数据源按训练规模比例同步下采样：

```python
small_run_tokens = billion(10)  # @stepover
large_run_tokens = trillion(1)  # @stepover
ratio = small_run_tokens / large_run_tokens  # @inspect ratio
downsampled_source_token_counts = {s: count * ratio for s, count in source_token_counts.items()}  # @inspect downsampled_source_token_counts
```

当小尺度训练预算为 `10B`、目标大尺度预算为 `1T` 时，`ratio = 0.01`，下采样后的数据源规模变为 `{'low': 100B, 'high': 100M}`：

- 在该下采样语料上，凡是过度重复采样 `high` 的配比都会立刻表现出过拟合恶化；
- 因此小尺度优化会自动收敛到一个更均衡的配比，例如：

```python
p = {"low": 0.7, "high": 0.3}  # More mass on high quality data
```

> **本节小结**：数据配比旨在为不同数据源（如 Wikipedia、通用网页、代码）分配合理权重。基于回归的配比方法在小尺度估计“配比 → 损失”映射并求最优（类似于 Scaling Laws），但在外推到大尺度时必须重点防范重复训练导致的过拟合（可通过轮次硬上限或 Simulated Epoching 解决）。

---

## 五、后训练与合成数据（Post-training Data）

进入中训练与后训练（SFT）阶段，数据构建的通用配方包含三步：

1. **定义一组环境**（environments）；
2. **定义一组任务或提示词**（tasks / prompts）；
3. **从强模型（教师模型，teacher）收集响应与交互轨迹**。

### 5.1 OpenThoughts：推理合成数据

[OpenThoughts（arXiv:2506.04178）](https://arxiv.org/abs/2506.04178) 系统研究了大规模推理 SFT 数据的构建规律：

- 以 **QwQ-32B** 作为教师模型，共生成 **1.2M** 条训练样本；
- 题目来自 **27 个**人工与合成数据源（包括 StackExchange、NuminaMath、Chemistry 等）。

![OpenThoughts 数据集的 27 类人工与合成题目来源分布](/assets/images/openthoughts-sources.png)

OpenThoughts 的消融实验给出了若干关键发现：

- **单题多采样有效**：为每个 prompt 采样多条回复（例如 **16 条**）能有效提升训练效果；
- **更强的模型不一定是更好的教师**：在蒸馏效果上，**QwQ-32B** 是比 **DeepSeek-R1** 更好的教师模型；
- **答案正确性过滤并无帮助**（Answer filtering wasn't helpful）；
- **小而精的高质量源胜过大而杂的多样源**：例如集中使用高质量数学题集 `OpenMath-2-Math`，效果优于体量更大但混杂的多样化数据源。

![OpenThoughts 合成推理数据的收集、生成与构建管线](/assets/images/openthoughts-pipeline.png)

### 5.2 SWE-smith：在真实仓库中半合成软件工程任务

[SWE-smith（arXiv:2504.21798）](https://arxiv.org/abs/2504.21798) 面向软件工程（SWE）场景提出了半合成任务构造方案：

![SWE-smith 基于真实代码仓库自动注入 Bug 生成 SWE 任务的管线示意图](/assets/images/swe-smith.png)

- **任务生成机制**：给定真实开源代码仓库，使用语言模型反向构造任务（利用 LM 自动引入 Bug）；
- **产出规模**：仅从 **128 个 GitHub 仓库**中就生成了 **50K 个 SWE 任务**。

### 5.3 SWE-Zero 与 SWE-Hero：无执行反馈的代码世界模型

[SWE-Zero（arXiv:2604.01496）](https://arxiv.org/abs/2604.01496) 直面真实软件工程数据构建的基础设施瓶颈：

- 与数学题或算法竞赛不同，SWE 任务伴随沉重的环境依赖；
- 为数千个代码仓库分别配置可运行的 Docker 镜像是一场**基础设施噩梦**（infrastructural nightmare）；
- **关键观察**：强模型即便在**没有执行反馈**（without execution feedback）的情况下，依然能够解决大量 SWE 任务。

![强模型在无代码执行反馈条件下解决 SWE 任务的性能观察](/assets/images/swezero-noexec.png)

其核心机理在于：强模型内部已经具备了关于代码语义的“**内部世界模型**”（internal "world model" of code semantics）。基于此，研究团队构建了两套数据集：

- **SWE-Zero**：包含 **300K 条**无需仓库级执行环境的智能体轨迹（agent trajectories）：
  - 源自 **150K 个 GitHub PR**；
  - 采用 **OpenHands** 智能体脚手架，并刻意**移除未来的 git commit 历史**，防止智能体通过翻阅提交记录作弊（即“**git hacking**”）；
  - 从 **Qwen3-Coder-480B** 蒸馏轨迹，并配合后验过滤（仍尽量尝试执行检验）。
- **SWE-Hero**：包含 **13K 条**确实需要执行反馈的智能体轨迹。

![SWE-Zero 提示词模板与防 Git Hacking 的仓库隔离机制](/assets/images/swezero-prompt.png)

![SWE-Zero 与 SWE-Hero 在 SWE 评测基准上的结果对比](/assets/images/swezero-results.png)

### 5.4 SWE-rebench 与 SWE-ZERO-12M-trajectories

#### SWE-rebench

[SWE-rebench（arXiv:2505.20411）](https://arxiv.org/pdf/2505.20411) 致力于大规模自动化构建可交互的 Python SWE 任务：

- 从 **3.4K 个 GitHub 仓库**构建了 **21K 个可交互 Python SWE 任务**；
- 原始候选来自 GitHub 与 GitHub Archive 中的 **450K 个 PR**；
- 利用 **Qwen 2.5-72B-Instruct** 自动完成依赖安装与 PR 质量评估。

![SWE-rebench 从 GitHub PR 自动化构建可交互 Python SWE 任务的流程](/assets/images/swe-rebench.png)

#### SWE-ZERO-12M-trajectories

[SWE-ZERO-12M-trajectories（HuggingFace 数据集）](https://huggingface.co/datasets/AlienKevin/SWE-ZERO-12M-trajectories) 将 SWE-Zero 范式进一步扩展到千万级轨迹规模：

- 将 SWE-Zero 轨迹规模扩大至 **12M 条智能体轨迹**；
- 任务底池采用 **SWE-rebench-v2**（包含 **32K 个可执行任务**与 **120K 个不可执行任务**）；
- 使用体量极小的模型 `mini-coder-1.7b`（`50.4 pass@100`）配合 `mini-swe-agent` 脚手架进行大规模采样；
- 单条对话轨迹可参见 [数据集在线示例](https://huggingface.co/datasets/AlienKevin/SWE-ZERO-12M-trajectories/viewer/default/train?row=5&conversation-viewer=0)。

> **本节小结**：提示词来源涵盖全合成、半合成（真实环境 + 合成任务）与真实数据（GitHub PR）三条路径；响应收集依赖于既强大又“善教”的教师模型；代码环境维护极具工程痛点，最终效果高度依赖大量过滤与细节打磨。

---

## 六、全讲总结（Summary）

- **数据过滤**（Filtering）：训练分类器（语言识别、质量过滤、毒性过滤）刻画“什么是好数据”，在海量原始数据上高效筛选。
- **大规模去重**（Deduplication）：通过哈希技术（精确哈希、MinHash 与 LSH）实现可扩展到超大规模语料的模糊匹配。
- **多源配比**（Mixing）：在小尺度尝试不同数据组合，并安全外推至大尺度下的最优配比（防范轮次重复过拟合）。
- **核心过滤应用**：语言识别（Language identification）、质量过滤（Quality filtering）、毒性过滤（Toxicity filtering）。
- **后训练数据**：形态高度贴近下游评测，并广泛引入合成数据与强教师轨迹。
- **工程本质**：大量数据工作高度依赖具体领域知识，离不开持续人工抽检样例（looking at examples）与细致打磨。
