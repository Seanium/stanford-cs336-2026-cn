本精学指南面向 **Stanford CS336 Assignment 4（Pretraining Data）**，聚焦大规模预训练数据流水线的系统工程原理、概率与哈希数学推导、分类器分布偏差陷阱以及多进程吞吐量调优。

---

## 1. 系统定位与全链路架构总览

在 CS336 的整体技术栈中，Assignment 1–3 分别打通了模型架构、GPU 内核并行与 Chinchilla 缩放律；而 Assignment 4 将**模型参数（430M）、训练步数（16,384 步）与采样 Token 总量（$2^{33} \approx 8.6\text{B}$）全部锁定**，将唯一的优化自由度收束在**数据工程**本身。从 Chinchilla 缩放方程 $L(N, D) = E + A/N^\alpha + B/D^\beta$ 的视角看，清洗、去重与高质量筛选等价于直接抬高有效数据密度（增大 $\alpha, \beta$ 指数斜率或降低不可约熵底 $E$），在 8 卡 B200、约 2 小时的固定算力预算下，其对 Paloma C4 100 domains 验证集困惑度的改善幅度远超学习率或优化器微调。

### 端到端数据工程流水线（ASCII 架构图）

```text
+-----------------------------------------------------------------------------------+
|                      1. 原始读取与正文抽取 (Streaming Ingestion)                   |
|  CC WARC/WET (.gz) --[fastwarc 流式解压]--> 原始 HTML bytes / WET conversion 记录   |
|     --> UTF-8 快速解码 (98.2%) / 失败回退 resiliparse.detect_encoding()             |
|     --> resiliparse.extract_plain_text() 剥离标签与不可见脚本                      |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                   2. 语种筛选、隐私脱敏与安全过滤 (Safety & Hygiene)                |
|  [FastText lid.176.bin] -----> p("en") >= 0.7 ? --(No)--> 丢弃                      |
|         | (Yes)                                                                   |
|         v                                                                         |
|  [正则 PII 掩码] ------------> Email / US Phone / IPv4 -> |||...||| 占位符         |
|         |                                                                         |
|         v                                                                         |
|  [Dolma Jigsaw FastText] ----> NSFW / HateSpeech 置信度超阈值 ? --(Yes)--> 丢弃     |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                     3. 启发式与学习型质量过滤 (Quality Filtering)                   |
|  [Gopher 规则] -> 词数 [50, 1e5], 均值词长 [3, 10], 省略号行 <=30%, 字母词 >=80%   |
|         | (Pass)                                                                  |
|         v                                                                         |
|  [自训练 FastText 质量分类器] -> 正样本(Wiki外链/DCLM) vs 负样本(随机CC)            |
|                               -> 校准概率阈值 (Precision-Recall Pareto 权衡)        |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                     4. 多粒度去重 (Exact & Fuzzy Deduplication)                    |
|  [精确行去重 (2-Pass)] -> Pass1: 64-bit 行哈希全局计数; Pass2: 仅保留 freq == 1 行  |
|         |                                                                         |
|         v                                                                         |
|  [MinHash + LSH 模糊文档去重]                                                      |
|     NFD 规范化/去重音/小写/去标点 -> 词级 n-gram -> k 路 MinHash 签名 (mmh3)         |
|     -> b 带 × r 行分桶召回候选对 -> 真实 Jaccard >= τ 校验 -> 连通分量随机留 1 篇     |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                    5. 分词序列化与多卡训练 (Tokenization & DDP)                    |
|  [GPT-2 BPE + <|endoftext|>] -> 多进程 imap (禁用 Rust Rayon 线程嵌套)              |
|     -> 展平写入 np.uint16 二进制 (.bin, ~17.2 GB 对应 8.6B tokens)                  |
|     -> np.memmap 零拷贝加载 -> 8× B200 DDP 训练 16,384 步 -> Paloma C4 100 评测     |
+-----------------------------------------------------------------------------------+
```

---

## 2. 正文抽取、语种识别与 PII 正则陷阱

### 2.1 WARC vs WET 与 Resiliparse 解码健壮性

Common Crawl 官方生成的 WET 文件虽然免去了 HTML 解析开销，但采用较早且偏保守的抽取策略，常将 `<nav>`、`<footer>`、Cookie 提示、面包屑导航与侧边栏跨站链接一并保留，同时在每个记录头部夹带 `WARC-Type: conversion` 与 `Content-Length` 等元数据。因此，工业级流水线（如 FineWeb、DCLM）往往选择从原始 **WARC** 重新抽取。

在实现 `extract_text_from_html_bytes(html_bytes: bytes)` 时，需处理以下编码边缘情况：
1. **UTF-8 快速路径**：由于约 $98.2\%$ 的网页为 UTF-8，直接尝试 `html_bytes.decode("utf-8")` 在绝大部分情况下零额外开销；仅当抛出 `UnicodeDecodeError` 时回退至 `resiliparse.parse.encoding.detect_encoding(html_bytes)`。
2. **容错解码**：`detect_encoding()` 返回的编码名称在畸形网页上仍可能遇到非法字节序列（如混合了 ISO-8859-1 与 Windows-1252 的字节），因此解码回退时必须使用 `errors="replace"`（或先尝试 `detect_encoding()` 结果再兜底 `errors="replace"`），确保批处理长任务不会因单条畸形页面崩溃。
3. **测试对齐**：`tests/test_extract.py` 直接比对 `resiliparse.extract.html2text.extract_plain_text(html_str)` 的默认输出（保留段落空行与列表符号 `•`），因此在适配器测试路径下不应额外传入会改变空白结构的参数（如自定义 `main_content=True` 需与测试预期区分）。

### 2.2 FastText 语种与毒性接口的工程细节

FastText 的 Python 绑定在调用 `model.predict(text)` 时有三个极易踩坑的契约约束：
- **单行输入限制**：FastText 内部按行解析输入文本，若 `text` 中包含 `\n` 或 `\r`，`model.predict(text)` 会直接抛出 `ValueError: predict processes one line at a time`。调用前必须执行 `text.replace("\n", " ").replace("\r", " ")`。
- **标签前缀清洗**：`lid.176.bin` 返回 `'__label__en'`、`'__label__zh'`，而 `tests/test_langid.py` 严格断言 `"en"` 与 `"zh"`；Dolma 模型返回 `'__label__nsfw'`/`'__label__non-nsfw'` 或模型内部标签（如部分 Dolma 版本输出 `__label__0`/`__label__1` 或直接字符串标签，使用前务必用 `model.get_labels()` 实测确认映射关系，以精确匹配 `test_classify_nsfw` 的 `"nsfw"` / `"non-nsfw"` 与 `test_classify_toxic_speech` 的 `"toxic"` / `"non-toxic"`）。
- **多进程模型加载陷阱**：FastText C++ 模型对象**不可被 `pickle` 序列化**。在使用 `ProcessPoolExecutor` 时，切勿在主进程加载模型后作为函数参数传给子进程，而应利用进程池初始化钩子（`initializer` + 全局变量）在每个 worker 进程启动时加载一次常驻内存（`lid.176.bin` 约 126 MB，Dolma bigram 模型约 400–600 MB，需注意 `max_workers × 模型内存` 与容器 RAM 上限的乘积）。

### 2.3 PII 正则表达式的性能与精度边界

在千万级网页上执行正则匹配时，糟糕的正则写法会导致**灾难性回溯（ReDoS）**，使单个异常页面卡死整个 Worker 进程数分钟。

| PII 类型 | 常见正则陷阱（False Positives / ReDoS） | 工程级加固方案 |
| :--- | :--- | :--- |
| **Email** | 嵌套量词 `([a-zA-Z0-9._%+-]+)+@` 在长字符串上触发指数级回溯；或错误匹配 `"|||EMAIL_ADDRESS|||"` 周边符号 | 使用线性无歧义字符类 `[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}` 并配合负向前瞻/边界锚定 |
| **IPv4** | 朴素 `\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}` 会把版本号 `v2.14.300.1`、小数或 `999.999.999.999` 误杀 | 严格限制八位字节范围：`(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)`，并在两端加 `\b`（注意排除 `1.2.3.4.5`） |
| **US Phone** | 朴素 `\d{10}` 会误杀 Unix 时间戳（10 位数字 `1741613651`）、商品 SKU、ISBN 与银行单号 | 优先匹配显式分隔格式 `(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}`，并在高误杀域名（如金融报价、日志页）上谨慎处理连续 10 位纯数字 |

<div class="callout" markdown="1">
<strong>工程洞察 · 过度脱敏引发的下游分布偏移</strong><br/>
如果将高误报率正则直接跑在全量训练集上，大量软件版本号（如 <code>192.0.2.1</code> 与 <code>1.16.0.1</code> 混淆）、时间戳和数学常数会被替换为 <code>|||IP_ADDRESS|||</code> 或 <code>|||PHONE_NUMBER|||</code>。这不仅破坏技术文档与代码片段的语义连贯性，还会使模型在看到数字序列或“version”上下文时错误预测出字面量脱敏占位符，严重污染生成质量。生产级流程（如 Dolma / FineWeb）通常结合上下文关键词（如周边出现 <code>call</code>、<code>tel</code>、<code>phone</code>）或限制仅在个人联系方式段落启用激进电话掩码。
</div>

---

## 3. 质量分类器的正样本偏差陷阱与阈值校准

### 3.1 Gopher 启发式规则的边界细节

Gopher 四个核心规则看似简单，但实现中若词元切分口径不一致会导致边界测试失败：
- `nltk.word_tokenize(text)` 会将标点符号拆分为独立 Token（如 `"text."` $\to$ `["text", "."]`），而 `text.split()` 则不会。
- 统计“含至少一个字母字符的词占比 $\ge 80\%$”以及“平均词长 $\in [3, 10]$”时，应先明确是否过滤纯符号 Token（`test_quality.py` 中测试命名 explicitly 为 `test_gopher_less_than_50_non_symbol_words` 与 `test_gopher_average_word_length_less_than_3`）。在 `test_gopher_less_than_80_percent_words_with_alphabetic_character` 中，输入 `"the and 123 123 ... word word"` 共有 12 个空格分隔词，其中 8 个为纯数字 `"123"`，字母词占比为 $4/12 = 33.3\% < 80\%$，返回 `False`。
- 注意对空文档或总行数为 $0$、总词数为 $0$ 的输入做好除零保护（直接返回 `False`）。

### 3.2 正样本偏差陷阱（Positive-Sample Bias Trap）

Assignment 4 经典方案使用**维基百科外部参考链接**（`/shared-data/wiki/enwiki-20260501-extracted_urls.txt.gz`）作为正样本、随机 Common Crawl WET 作为负样本训练 FastText 二分类器。虽然这能有效过滤垃圾广告、SEO 内容农场与乱码页，但若不加审视地提高分类阈值，会落入严重的**正样本领域偏差陷阱（Positive-Sample Bias）**：

1. **文体同质化过拟合**：维基百科 `<ref>` 外链高度集中于新闻媒体（BBC、NYT、Reuters）、政府公告、学术论文摘要与百科条目。FastText 本质上是基于词袋与 $n$-gram 子词的线性对数几率模型，它会迅速将新闻套话（如 *"according to officials"*, *"published in"*, *"doi:"*）赋予极高正权重。
2. **误杀高价值非百科语料**：大量对现代 LLM 推理与代码能力至关重要的文本——包括 **GitHub 代码仓库、StackOverflow 调试问答、Reddit/论坛长对话、小说叙事文本与分步数学推导（CoT）**——由于句法结构与新闻/学术论文截然不同，往往被单源维基百科分类器打极低分而惨遭全盘剔除！
3. **验证基准对齐 vs 泛化能力**：在本作业特定评测目标（**Paloma C4 100 domains**）上，C4 本身偏向高质量英语散文/新闻/博客，因此 Wiki-vs-CC 分类器在作业榜单上表现优异；但在通用基础模型（如 Llama 3、DCLM、Nemotron-CC）预训练中，必须修正正样本来源。

### 3.3 现代工业解法：DCLM 与 Nemotron-CC 的正样本重构

为消除单源 Wiki 正样本偏差，前沿开源语料工程采用了以下两类核心技术：
- **DCLM（DataComp-LM）混合正样本**：放弃单一 Wiki/OpenWebText 正样本，改用 **OpenHermes 2.5（高质量多领域合成指令与推理对话）+ ELI5（高赞科普解释问答）** 作为正样本池，训练 2-gram FastText 分类器。由于正样本天然覆盖逻辑推理、编程、科普对话与结构化阐述，模型在保留推理密度极高网页的同时，能大幅降低对非新闻域的误杀。
- **Nemotron-CC 的多维度质量分级与合成改写**：使用合成 LLM 标注出的多维教育价值分数蒸馏轻量级分类器；对“中等质量但含专业知识”的网页不直接丢弃，而是通过 LLM 改写为百科式/教科书式或 QA 问答对（Synthetic Rephrasing），从而突破高质量自然网页的 Token 存量天花板。
- **阈值标定（Threshold Calibration）**：切勿默认使用 $P(\text{pos}) \ge 0.5$！应按分数将语料划分为多个分位数桶（如 Top 10%、Top 20%、Top 50%），在目标验证集或小规模代理模型上绘制 **数据量–质量帕累托曲线**。在 8.6B Token 的本作业预算下（通常只需几十 GB 纯文本即可满足不重复采样），选择相对严格的分位数阈值（如保留 Top 10%–20% 高分文档，确保总 Token 数仍留有 $1.5\times\sim 2\times$ 余量以防过度重复 epoch）往往能获得最低的 C4 100 验证损失。

<div class="callout" markdown="1">
<strong>实战避坑 · 用 Paloma 验证集“调参”时的防泄漏边界</strong><br/>
作业明确允许查看 Paloma C4 100 domains 验证集分布来指导滤波器设计，但严禁将验证集文本拷入训练集。更进一步，若你直接用 Paloma 验证集文档作为 FastText 分类器的正样本，虽未“复制文本”，但属于隐式的<strong>验证集特征泄漏（Test-Set Feature Leakage）</strong>且违背通用语言模型构建初衷；正道是坚持使用 Wikipedia 外链、OpenWebText 或指令问答集等外部高质量正样本，仅将 Paloma 用于最终验证困惑度对比与分位数阈值消融。
</div>

---

## 4. 去重算法的定量分析与拓扑边界情况

### 4.1 精确行级去重（Exact Line Deduplication）的副作用量化

两遍扫描的精确行级去重实现极为简洁：第一遍用 64-bit 哈希（如 `xxhash.xxh64` 或 `mmh3.hash64`）记录每一行的全局出现次数（8 字节键 + 4 字节计数，存储 10 亿个唯一行哈希仅约 12–20 GB 内存，远小于存储原始字符串），第二遍仅保留计数为 `1` 的行。

但在真实语料中，**无条件全局删除所有重复出现 $\ge 2$ 次的行会带来显著副作用**：

| 文本行类型 | 全局去重效果 | 对模型训练的影响 | 工业级缓解策略 |
| :--- | :--- | :--- | :--- |
| 导航栏/版权声明/Cookie 弹窗 (`"Privacy Policy"`, `"Skip to content"`) | 完美消除，大幅减少模板背诵 | **正面**：降低冗余，提升每 Token 信息熵 | 保留该机制 |
| 文档内部结构标题 (`"Introduction"`, `"References"`, `"Conclusion"`, `"Ingredients:"`) | 被当成全网重复行全部删光 | **负面**：段落突然失去小标题，破坏篇章结构一致性 | 仅在文档内部或连续 $k$ 行窗口内去重（如 FineWeb/Dolma 要求连续 3+ 行重复才删） |
| 源代码高频短行 (`"return True"`, `"import os"`, `"} else {"`, `"break"`) | 代码文件被挖成千疮百孔的“瑞士奶酪” | **致命负面**：彻底破坏语法树与缩进结构，导致代码生成崩溃 | 对长度 $< L_{\min}$（如 $< 50$ 字符或 $< 6$ 词）的短行豁免全局删除，或跳过代码域名 |
| 空行 / Markdown 分隔线 | 全局所有空行被删光，段落粘连 | **负面**：丢失段落边界信号 | 保留纯空白行，或仅对非空归一化行计数 |

> 注意：在完成 Assignment 4 单元测试 `run_exact_line_deduplication` 时，**必须严格遵守题目规范**（删除语料中出现超过一次的所有行，包括使全重复文档变为空文件），才能通过 `test_exact_line_deduplication`；而在构建你自己的 Leaderboard 清洗脚本时，则完全可以加入最小行长阈值或连续行 Span 约束以保护段落连贯性！

### 4.2 MinHash 近似 Jaccard 相似度证明与 LSH S-曲线推导

#### 1. MinHash 无偏估计定理推导

设文档 $S_1, S_2$ 为各自词级 $n$-gram 集合。将全集 $U = S_1 \cup S_2$ 中的所有元素在随机哈希函数 $h_i$ 映射下排序（假设无哈希碰撞，等价于对 $U$ 施加一个均匀随机排列 $\pi$）。设排列后排在最前面的元素为 $x^* = \arg\min_{x \in S_1 \cup S_2} h_i(x)$：
- 若 $x^* \in S_1 \cap S_2$，则 $S_1$ 与 $S_2$ 的最小值必均为 $x^*$，即 $\text{minhash}(h_i, S_1) = \text{minhash}(h_i, S_2)$；
- 若 $x^* \in S_1 \setminus S_2$（或 $S_2 \setminus S_1$），则其中一者最小值为 $x^*$，另一者必大于 $x^*$，两者不等。

由于 $h_i$ 为均匀随机映射，$S_1 \cup S_2$ 中任意元素成为全局最小值的概率均等（均为 $1 / |S_1 \cup S_2|$），因此：

$$\Pr\big[\text{minhash}(h_i, S_1) = \text{minhash}(h_i, S_2)\big] = \Pr\big[x^* \in S_1 \cap S_2\big] = \frac{|S_1 \cap S_2|}{|S_1 \cup S_2|} = J(S_1, S_2)$$

使用 $k$ 个独立随机种子构造签名向量，每个位置等价于一次独立伯努利试验，其均值 $\hat{J} = \frac{1}{k}\sum_{i=1}^k \mathbb{I}[\mathbf{m}_i(S_1) = \mathbf{m}_i(S_2)]$ 是 $J(S_1, S_2)$ 的**无偏估计**，方差为 $\frac{J(1-J)}{k}$。

#### 2. LSH 分带（Banding）S-曲线概率公式

将 $k$ 维签名等分为 $b$ 个频带（Bands），每带包含 $r = k/b$ 个元素。给定真实 Jaccard 相似度 $s = J(S_1, S_2)$：
- 单个频带内全部 $r$ 个元素同时相等的概率为 $s^r$；
- 单个频带**不完全相等**的概率为 $1 - s^r$；
- 全部 $b$ 个频带**均不相等**（即未被任何桶召回）的概率为 $(1 - s^r)^b$；
- 因此，两篇文档在**至少一个频带**落入同一桶中成为候选对的概率为：

$$P_{\text{cand}}(s) = 1 - (1 - s^r)^b$$

该 S 型曲线（S-curve）最陡峭的拐点（阈值转折点）近似满足 $P_{\text{cand}}(t^*) \approx 1 - e^{-1} \approx 0.632$，即 $b \cdot (t^*)^r \approx 1$，解得：

$$t^* \approx \left(\frac{1}{b}\right)^{1/r}$$

**作业测例数值验证**（对照 `tests/test_deduplication.py`）：
- 在 `test_minhash_deduplication_exact_duplicates` 中：$k = 100, b = 10 \implies r = 10$，拐点 $t^* \approx (0.1)^{1/10} \approx 0.794$。当两篇文档真实相似度 $s = 0.8$ 时，$P_{\text{cand}}(0.8) = 1 - (1 - 0.8^{10})^{10} \approx 0.674$；若 $s = 0.9$，则 $P_{\text{cand}}(0.9) \approx 0.979$。
- 在 `test_minhash_deduplication_fuzzy_duplicates`（Rails vs React MIT 协议，去除换行与署名差异后真实 5-gram Jaccard 约 $0.85$–$0.90$）中：官方测试特意将参数扩大至 $k = 500, b = 50 \implies r = 10$。此时相同 $r=10$ 下，拐点降至 $t^* \approx (1/50)^{0.1} \approx 0.676$，在 $s = 0.85$ 处的召回概率跃升至 $1 - (1 - 0.85^{10})^{50} \approx 0.99995$，几乎零漏召回！

### 4.3 连通分量（Connected Components）的“桥接文档”巨簇陷阱

在 LSH 分桶并验证候选对后，工程上通常用并查集（Union-Find）将所有真实相似边 $(u, v)$ 合并为连通分量，并在每个连通分量内随机保留 1 篇文档。然而，如果 `jaccard_threshold` 设置过低（例如 $\tau \le 0.5$）或跳过候选对真实 Jaccard 复核直接合并同桶文档，图拓扑上就会爆发灾难性的**传递闭包巨簇效应（Giant Transitive Component / Bridge Document Problem）**：

```text
文档 A (纯主题 X + 30% 页脚模板)
   │  Jaccard(A, B) = 0.52 >= 0.50 (因共用模板 + 部分词重叠)
   ▼
文档 B ("桥接文档": 混合了大量常见模板的目录/聚合页)
   │  Jaccard(B, C) = 0.51 >= 0.50 (与另一批模板词重叠)
   ▼
文档 C (完全不同的主题 Y + 另一半模板)

结果：虽然 Jaccard(A, C) ≈ 0.05 (几乎完全不相关！)
      但 Union-Find 将 A, B, C 合并为单一连通分量，随机丢弃其中 2 篇！
      在十亿级网页图上，单个高度数“桥接页”可吞噬数十万篇完全无关的优质文档！
```

**工程防御机制（3 条铁律）**：
1. **严格执行真实 $n$-gram Jaccard 复核**：LSH 桶碰撞仅用于生成候选对，**绝不能直接将同桶文档设为等价类**，必须对每个候选对重新计算归一化 $n$-gram 集合的精确 $J(S_u, S_v)$，且仅在 $J \ge \tau$（典型生产阈值为 $\tau \in [0.7, 0.8]$）时才在图中加边。
2. **限制单节点最大度数或使用 Star Clustering（星形聚类）**：若某“聚合桥接页”与超过 $M$ 篇文档匹配，或候选簇直径超过 $2$ 跳，改用贪心星形聚类（按质量分或长度排序文档，已被覆盖则跳过，仅移除当前中心节点的直接邻域 $\mathcal{N}(u)$）来阻断传递链条。
3. **NFD 归一化 + 词数过滤前置**：极短文档（如 $< 20$ 个词，5-gram 不到 16 个）极易发生偶发高 Jaccard 重合，应在去重前或通过 Gopher 词数过滤（$\ge 50$ 词）先行拦截。

---

## 5. 多进程流水线吞吐调优与存储核算

### 5.1 2,500 个 WET 文件的计算与 I/O 瓶颈剖析

在 Python 中处理数千个 `.warc.wet.gz` 文件时，决定端到端耗时（通常在数分钟到数十分钟之间，决定全量 CC 外推性能）的四大系统要素如下：

1. **进程池并发度遵循 cgroup 配额**：
   - 使用 `len(os.sched_getaffinity(0))`（PDF 第 13 页推荐写法）而非 `os.cpu_count()`。在容器/SLURM/Modal 环境中，`os.cpu_count()` 返回宿主机总核数（如 128 核），而容器配额可能只有 16 核，盲目起 128 个进程会引发严重上下文切换抖动与 FastText 内存 OOM。
2. **流式 C++ 解压与解析**：
   - 使用 `fastwarc.warc.ArchiveIterator` 直接流式读取 `.warc.wet.gz`（底层调用 C++ `zlib` 逐记录解压），避免 `gzip.open(...).read()` 将整文件解压进 Python 字符串内存。
3. **快速非加密哈希库**：
   - 计算每行哈希与 MinHash 签名时，使用基于 C 实现的 `mmh3.hash` / `mmh3.hash64`（或 `xxhash`）替代 Python 内置 `hash()`（注意 Python 内置 `hash()` 启用了进程级 `PYTHONHASHSEED` 随机化，**跨多进程或多次运行结果不一致，绝对不能用于持久化或跨进程去重！**）或较慢的 `hashlib.sha256`。
4. **分词阶段防止 Rust 线程死锁与核爆炸**：
   - HuggingFace `AutoTokenizer.from_pretrained("gpt2")` 底层基于 Rust `tokenizers` 库，默认会启动全局 Rayon 线程池。当在 `multiprocessing.Pool` 的 `fork` 子进程中使用它时，若不设置环境变量：
     ```sh
     export TOKENIZERS_PARALLELISM=false
     ```
     会导致大量进程各自抢占全部 CPU 核甚至触发 `fork` 死锁告警，吞吐量断崖式下跌。设置 `TOKENIZERS_PARALLELISM=false` 后，由 Python 多进程在外层做粗粒度文档级并行（如 `chunksize=100`），每个进程单线程跑高速 Rust BPE，实测吞吐可达最佳线性扩展。

### 5.2 `np.uint16` 二进制格式与内存/存储账本

- **为什么可以用 `uint16`？** GPT-2 BPE 词表大小为 `50,257`（Token ID 范围 $0 \sim 50256$），而无符号 16 位整数范围为 $0 \sim 65535$，完全覆盖且相比 `int64` 节省 $4\times$ 存储与磁盘 I/O 带宽。
- **注意超大词表风险**：若迁移到 Llama 3（词表 128,256）或 Qwen（词表 151,936），`uint16` 会直接静默溢出截断，必须改用 `np.uint32`。
- **8.6B 训练 Token 的字节容量**：
  - `train_steps = 16,384`、8 卡 DDP、单卡 `batch_size = 128`、`context_length = 512`：
    $$\text{Sampled Tokens} = 8 \times 128 \times 512 \times 16{,}384 = 2^{3} \cdot 2^{7} \cdot 2^{9} \cdot 2^{14} = 2^{33} \approx 8.59 \times 10^9\text{ tokens}$$
  - 如果你的清洗后语料正好有 $2\text{B}\sim 4\text{B}$ Tokens，对应的 `np.uint16` `.bin` 文件大小为 **$4\text{ GB}\sim 8\text{ GB}$**；如果保留了 $8.6\text{B}$ Tokens（单轮不重复），`.bin` 文件大小约为 **$17.2\text{ GB}$**，完全可以放进 `scripts/train.py` 预设的 `EPHEMERAL_DISK_MB = 524,288`（524 GB）本地临时高速盘中并由 `np.memmap` 按页懒加载。

<div class="callout" markdown="1">
<strong>工程洞察 · 训练 Token 预算下的“数据集大小 vs 质量”权衡</strong><br/>
在总共采样 <code>8.59B</code> tokens 的训练预算下，并不是保留越多的低质 WET 文档越好。若经过严格过滤 + 去重后剩下 <code>2B</code> 高质量 Tokens，模型相当于将其重复训练约 <code>4.3</code> 个 epoch。在 Muennighoff et al. 的重复数据缩放律下，<strong>4 个 epoch 以内的数据重复几乎没有边际收益衰减</strong>，而剔除占原始语料 70%–85% 的 SEO 垃圾与重复模板能使每一步梯度的信噪比大幅飙升，最终在 Paloma C4 100 domains 上取得远低于“全量无过滤”基线的交叉熵损失。
</div>

---

## 6. 深度推导与自测实战（含参考实现精要）

{% details 自测题 1：MinHash LSH 概率曲线与参数选型计算 %}
**问题**：假设你正在对 1,000 万篇文档执行 MinHash + LSH 去重，词级 $n$-gram 为 $n=5$，目标精准剔除所有真实 Jaccard 相似度 $s \ge 0.8$ 的文档对，同时尽量减少 $s \le 0.3$ 文档对落入同一桶造成的无效精确计算开销。现有两组固定签名长度 $k = 120$ 的候选方案：
- **方案 A**：$b = 12$ bands，$r = 10$ rows/band
- **方案 B**：$b = 20$ bands，$r = 6$ rows/band

请定量计算两组方案在 $s = 0.8$ 处的**召回概率** $P_{\text{cand}}(0.8)$、在 $s = 0.3$ 处的**误召回概率** $P_{\text{cand}}(0.3)$ 以及理论转折点 $t^*$，并分析哪组更适合大规模线上流水线？

**解答与推导**：
利用公式 $P_{\text{cand}}(s) = 1 - (1 - s^r)^b$ 与拐点近似 $t^* \approx (1/b)^{1/r}$：

1. **方案 A ($b=12, r=10$)**：
   - 理论拐点：$t^* \approx (1/12)^{1/10} \approx 0.780$，刚好卡在目标阈值 $0.8$ 附近。
   - 在 $s = 0.8$ 处的召回率：$0.8^{10} \approx 0.10737$，故
     $$P_{\text{cand}}(0.8) = 1 - (1 - 0.10737)^{12} \approx 1 - 0.2557 = 74.4\%$$
     （对 $s=0.9$ 则是 $1 - (1 - 0.9^{10})^{12} \approx 99.3\%$）
   - 在 $s = 0.3$ 处的误召回率：$0.3^{10} = 5.9 \times 10^{-6}$，故
     $$P_{\text{cand}}(0.3) \approx 12 \times 5.9 \times 10^{-6} \approx 7.1 \times 10^{-5}$$
     几乎零无效候选对！

2. **方案 B ($b=20, r=6$)**：
   - 理论拐点：$t^* \approx (1/20)^{1/6} \approx 0.607$。
   - 在 $s = 0.8$ 处的召回率：$0.8^6 \approx 0.26214$，故
     $$P_{\text{cand}}(0.8) = 1 - (1 - 0.26214)^{20} \approx 1 - 0.0023 = 99.77\%$$
   - 在 $s = 0.3$ 处的误召回率：$0.3^6 = 7.29 \times 10^{-4}$，故
     $$P_{\text{cand}}(0.3) = 1 - (1 - 7.29 \times 10^{-4})^{20} \approx 1.45\%$$

3. **工程决策**：
   - 虽然方案 B 对 $s=0.8$ 的召回高达 $99.77\%$，但在 1,000 万文档下，$1.45\%$ 的随机低相似碰桶率意味着桶内二次碰撞急剧膨胀（如果全网分布偏向 $s \approx 0.2 \sim 0.3$，候选对检验开销可能暴增 $200\times$ 甚至触发单桶内存爆炸）。
   - 若算力充足，最优解是增大总哈希数 $k$（如 FineWeb/RefinedWeb 常用 $k = 128 \sim 200$，甚至作业测试中的 $k=500$），保持较高 $r$（如 $r=10\sim 14$）以将 $P_{\text{cand}}(0.3)$ 压死在 $10^{-5}$ 量级，同时增加 $b$（如 $b=20 \sim 50$）把 $s=0.8$ 处的召回率拉升到 $95\%$ 以上。
{% enddetails %}

{% details 自测题 2：cs336_data 核心原语参考实现骨架与易错边界检查清单 %}
以下给出 `cs336_data` 关键模块的工程参考实现思路与单元测试极易失败的细节陷阱：

```python
import re
import unicodedata
import mmh3
import nltk
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding


def extract_text_from_html_bytes(html_bytes: bytes) -> str | None:
    try:
        html_str = html_bytes.decode("utf-8")
    except UnicodeDecodeError:
        enc = detect_encoding(html_bytes) or "utf-8"
        html_str = html_bytes.decode(enc, errors="replace")
    return extract_plain_text(html_str)


# 精确 IPv4 正则：确保不匹配 999.0.0.1，且左右受单词边界约束
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
)


def mask_ips(text: str) -> tuple[str, int]:
    return _IPV4_RE.subn("|||IP_ADDRESS|||", text)


def gopher_quality_filter(text: str) -> bool:
    lines = text.splitlines()
    if not lines:
        return False
    ellipsis_lines = sum(1 for line in lines if line.rstrip().endswith("..."))
    if ellipsis_lines / len(lines) > 0.3:
        return False

    words = nltk.word_tokenize(text)
    if len(words) < 50 or len(words) > 100_000:
        return False

    mean_len = sum(len(w) for w in words) / len(words)
    if mean_len < 3.0 or mean_len > 10.0:
        return False

    alpha_words = sum(1 for w in words if any(ch.isalpha() for ch in w))
    if alpha_words / len(words) < 0.8:
        return False
    return True


def normalize_for_minhash(text: str) -> str:
    # 遵循 RefinedWeb 规范：NFD -> 去重音组合符 -> 小写 -> 去标点 -> 归并空白
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
```

**易错点自检清单**：
1. **精确行去重换行符保真**：若使用 `f.read().splitlines(keepends=True)`，注意当输入文件末尾无 `\n` 时，最后一行没有结尾换行符；若按 `f` 逐行迭代（`for line in f:`），每个 `line` 自带原始行尾，哈希时需统一规范（如 `line.rstrip("\r\n")` 或保留原样），写出时若某行被移除，其余保留行应维持各自原貌，`doc1.txt`（仅含 1 行全重复文本）输出后文件大小严格为 `0` 字节。
2. **MinHash `ngrams` 为空集保护**：若某篇极短文档规范化后的词数少于 `ngrams`（无法切出任何 $n$-gram），不要对空集调用 `min(...)` 抛 `ValueError`——应将空集合文档直接视为独立文档保留（不参与碰撞桶合并），且注意不同文档间不能因“空签名”被误判合并。
3. **电话掩码边界**：`test_mask_phones_single` 测试 `(283)-182-3829`、`2831823829` 等格式；若正则首字符包含左括号 `(`，切勿在 `(` 前放 `\b`！因为空格后紧跟 `(` 之间均为非单词字符（`\W` 到 `\W`），`\b` 在此处**匹配失败**！应改用 `(?:^|(?<=\s)|(?<=[^\w]))` 等零宽断言。
{% enddetails %}

{% details 自测题 3：端到端 2,500 WET 文件处理耗时建模与全量 Common Crawl 外推 %}
**问题**：假设 2,500 个原始 Common Crawl WET 文件（在作业中按 `group_size=4` 合并为 625 个分片）单文件压缩体积约 $150\text{ MB}$（合计约 $375\text{ GB}$ 压缩数据，解压后约 $1.0\text{ TB}$ 纯文本），在一台 32 vCPU 节点上跑完整个清洗流水线（`fastwarc` 解析 + 正则 PII 掩码 + 3 个 FastText 模型推理 + Gopher 规则分词）。
1. 哪一步最可能成为 CPU 瓶颈？如何通过阶段重排优化吞吐量？
2. 一次完整的最新 Common Crawl 快照通常包含约 $90,000 \sim 100,000$ 个 WET 分片（约 30 亿网页）。若你的 2,500 个文件在 32 核上实测耗时 45 分钟，线性外推处理完整单次 Common Crawl 需要多少核时（CPU-hours）？

**解答与分析**：
1. **CPU 瓶颈诊断与阶段重排（Filter Reordering）**：
   - `nltk.word_tokenize`（基于正则表达式的 Punkt/Treebank 分词）以及复杂的电话/邮箱正则往往比 FastText C++ 推理慢一个数量级！
   - **黄金优化原则——“由快到慢、由强筛到弱筛”串联顺序**：
     1. 先用极快的字符串长度/字符数粗筛（排除明显过短或超长垃圾，耗时纳秒级）；
     2. 跑 Gopher 廉价规则（如 `\n` 行数与省略号行比例，以及轻量 `split()` 粗筛词数，再跑 `word_tokenize`）；
     3. 跑 FastText 语种识别与质量分类器（C++ 内联子词哈希，单篇仅数百微秒，可一口气淘汰 70%+ 低质页面）；
     4. **最后**才对最终留下来的约 10%–20% 幸存高质量文档执行昂贵的 Dolma NSFW/毒性推理、精细 PII 正则掩码与 MinHash 5-gram 签名计算！仅通过阶段重排，端到端吞吐即可直接提升 $3\times \sim 5\times$。

2. **全量吞吐与核时外推**：
   - 2,500 个原始 WET 文件占用 $32 \text{ vCPU} \times 0.75\text{ h} = 24\text{ CPU-hours}$。
   - 放大至全量单次 CC 快照（取 $100{,}000$ 个 WET 文件，即 $40\times$ 体量）：
     $$\text{Total Compute} = 24 \times 40 = 960\text{ CPU-hours}$$
   - 若在集群上使用 $1{,}000$ 个 vCPU 并行（如 32 台 32 核实例或 Modal 弹性容器），整个全网单月快照可在 **1 小时内**完成单机级过滤（不包含跨分片全局 MinHash 去重所需的分布式 Shuffle 通信时间）。
{% enddetails %}
