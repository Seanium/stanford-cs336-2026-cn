**Stanford CS336 Spring 2026 Assignment 4**（`cs336_assignment4_data`，Version 26.0.1，代码仓库 `github.com/stanford-cs336/assignment4-data`）将模型规模（约 $430\text{M}$ 参数）、训练步数（$16{,}384$ 步）与采样 Token 总量（$2^{33} \approx 8.6\text{B}$）全部锁定，把预训练数据工程设为降低 **Paloma C4 100 domains** 验证集困惑度的唯一优化自由度。本指南完整覆盖上游规范的全部 13 道习题（共 71 分）、接口契约、代码骨架与参考文献，并补全 MinHash 无偏估计、LSH S 曲线拐点微积分推导、正则性能边界、正样本分布偏差与多进程吞吐优化，可与 [Lecture 13](../lec13-data-sources/) 及 [Lecture 14](../lec14-data-processing/) 配合精读。

---

## 1. 作业全景、仓库结构与接口契约

在 CS336 技术栈中，[Assignment 1](../asst1-basics/)–[Assignment 3](../asst3-scaling/) 分别解决了模型架构、GPU 内核/分布式系统与缩放律建模；Assignment 4 则直接面对互联网原始爬虫数据，完整构建“**HTML 抽取 → 语种/PII/安全过滤 → 规则与学习型质量筛选 → 精确与模糊去重 → GPT-2 分词序列化与多卡训练**”的端到端语料管线。

### 1.1 端到端数据流水线架构

```text
+-----------------------------------------------------------------------------------+
|                    Stage 1: 原始归档流式读取与正文抽取 (2.1–2.2)                   |
|  CC WARC/WET (.gz) --[fastwarc.ArchiveIterator]--> 原始 HTML bytes / WET 文本      |
|     --> UTF-8 快速解码 (98.2%) / 失败回退 resiliparse.detect_encoding()             |
|     --> resiliparse.extract.html2text.extract_plain_text() 剥离标签与脚本          |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                    Stage 2: 语种、隐私脱敏与安全过滤 (2.3–2.5)                     |
|  [FastText lid.176.bin] -----> p("en") >= 阈值 ? --(No)--> 丢弃                    |
|         | (Yes)                                                                   |
|         v                                                                         |
|  [正则 PII 掩码] ------------> Email / US Phone / IPv4 -> |||...||| 占位符         |
|         |                                                                         |
|         v                                                                         |
|  [Dolma Jigsaw FastText] ----> NSFW / Toxic Speech 超阈值 ? --(Yes)--> 丢弃        |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                    Stage 3: 规则与学习型质量过滤 (2.6–2.7)                         |
|  [Gopher 规则] -> 词数 [50, 1e5], 均值词长 [3, 10], 省略号行 <=30%, 字母词 >=80%   |
|         | (Pass)                                                                  |
|         v                                                                         |
|  [自训练 FastText 质量分类器] -> 正样本 (Wiki 外链参考页) vs 负样本 (随机 CC)       |
|                               -> 概率阈值校准 (Precision–Recall 权衡)              |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                    Stage 4: 多粒度语料去重 (3.1–3.2)                               |
|  [精确行去重 (2-Pass)] -> Pass 1: 固定长行哈希全局计数; Pass 2: 仅保留 freq == 1 行 |
|         |                                                                         |
|         v                                                                         |
|  [MinHash + LSH 模糊文档去重]                                                      |
|     NFD -> 去重音 -> 小写 -> 去标点 -> 归并空白 -> 词级 n-gram -> k 路 MinHash     |
|     -> b 带 × r 行分桶召回候选对 -> 真实 Jaccard >= τ 校验 -> 连通分量随机留 1 篇  |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                    Stage 5: 分词序列化与多卡训练评测 (Section 4)                   |
|  [GPT-2 BPE + <|endoftext|>] -> 多进程 imap (设 TOKENIZERS_PARALLELISM=false)      |
|     -> 展平写入 np.uint16 (.bin) -> 8× B200 DDP 训练 16,384 步 (~8.6B tokens)      |
|     -> 周期评测 Paloma C4 100 domains 验证集损失与困惑度                           |
+-----------------------------------------------------------------------------------+
```

### 1.2 仓库目录与提交要求

克隆官方仓库 `github.com/stanford-cs336/assignment4-data`（若有更新通过 `git pull` 同步）后，核心目录职责如下：

| 路径 | 职责与修改边界 |
| :--- | :--- |
| `cs336_basics/*` | 源自 Assignment 1 的语言模型训练代码，部分手写组件已替换为 PyTorch 原生高性能算子（如内置交叉熵核），并附带多卡 DDP 训练脚本。**严禁修改模型结构或训练流程**。 |
| `cs336_data/*` | Assignment 4 核心实现目录，包含初始骨架与占位符；所有抽取、过滤、分类与去重逻辑均在此模块内编写。 |
| `tests/*.py` 与 `tests/adapters.py` | 官方单元测试与适配器钩子。可自行增补调试测试，但最终代码必须通过原版提供的全部测试套件。 |
| `README.md` | 期望目录结构与本地/云端环境配置说明。 |
| Gradescope 提交物 | `writeup.pdf`（所有书面题与实验分析的排版文档）与 `code.zip`（你编写的全部代码）。 |

### 1.3 全部 13 道习题与适配器契约总表（共 71 分）

| 习题标识 | 分值 | 对应适配器 (`tests/adapters.py`) | 官方单元测试命令 / 交付物 |
| :--- | :---: | :--- | :--- |
| `look_at_cc` | 4 | 无（数据观察书面题） | (a)–(d) WARC/WET 首条记录分析与 25 条样本人工标注 |
| `extract_text` | 3 | `run_extract_text_from_html_bytes` | `uv run pytest -k test_extract_text_from_html_bytes` + WARC/WET 对比 |
| `language_identification` | 6 | `run_identify_language` | `uv run pytest -k test_identify_language`（映射 `"en"`/`"zh"`）+ 20 样本抽检 |
| `mask_pii` | 3 | `run_mask_emails` / `run_mask_phone_numbers` / `run_mask_ips` | `test_mask_emails` / `test_mask_phones` / `test_mask_ips` + 20 样本误报分析 |
| `harmful_content` | 6 | `run_classify_nsfw` / `run_classify_toxic_speech` | `test_classify_nsfw` / `test_classify_toxic_speech` + 20 样本阈值评估 |
| `gopher_quality_filters` | 3 | `run_gopher_quality_filter` | `uv run pytest -k test_gopher` + 20 样本人工对比 |
| `quality_classifier` | 15 | `run_classify_quality` | 训练 Wiki 外链质量分类器 + `uv run pytest -k test_classify_quality` |
| `exact_deduplication` | 3 | `run_exact_line_deduplication` | `uv run pytest -k test_exact_line_deduplication` |
| `minhash_deduplication` | 8 | `run_minhash_deduplication` | `uv run pytest -k test_minhash_deduplication` |
| `filter_data` | 6 | 无（并行过滤脚本） | 并行清洗 `/shared-data/english-wet-data` + 逐级淘汰比例 + 耗时外推 |
| `inspect_filtered_data` | 4 | 无（人工质检） | 5 条保留样本 + 5 条丢弃/修改样本分析 + 管线迭代记录 |
| `tokenize_data` | 2 | 无（分词脚本） | GPT-2 分词序列化为 `np.uint16` `.bin` + 报告总 Token 数 |
| `train_model` | 8 | 无（模型训练） | 8× B200 训练 430M 模型，报告最佳 C4 100 验证损失与学习曲线 |

---

## 2. 原始爬虫侦察与 HTML 正文抽取（Section 2.1–2.2）

绝大多数语言模型团队并不自建全网爬虫，而是直接基于非营利组织 **Common Crawl**（`https://commoncrawl.org/`）的公开网页归档（覆盖超过 17 年、逾 2,500 亿网页）构建语料。但在编写任何代码前，必须先直接检视原始字节流，建立对真实互联网噪声分布的第一手认知。

### 2.1 Common Crawl 三种归档格式对比

| 格式 | 全称 | 核心内容 | 典型工程用途与局限 |
| :--- | :--- | :--- | :--- |
| **WARC** | Web ARChive format | 页面 ID、URL、HTTP 请求/响应元数据（时间戳、服务器 IP 等）及**原始字节负载**（完整 HTML） | 信息无损，支持自定义现代正文抽取器（如 Resiliparse、Trafilatura），但体量最大、解析 CPU 开销最高 |
| **WAT** | Web Archive Transformation | 从 WARC 抽取的高层结构化 JSON 元数据（如页面标题、出站链接表） | 适合构建域名/链接图谱与元数据索引，不含正文文本 |
| **WET** | Web Extracted Text | 官方从原始 HTML 预先抽取出的纯文本（顶部仍含 `Content-Length` 等 HTTP/WARC 头） | 省去 HTML 解析成本、便于快速迭代，但官方旧版抽取器常残留大量导航栏、页脚与 UI 模板碎片 |

作业提供的 2026 年样本归档（`CC-MAIN-2026-12`）下载命令与共享路径如下：

```sh
# 下载样本 WARC 文件
wget https://data.commoncrawl.org/crawl-data/CC-MAIN-2026-12/segments/1741613651012.6/warc/CC-MAIN-20260310152245-20260310182245-00000.warc.gz
# 下载对应的 WET 文件
wget https://data.commoncrawl.org/crawl-data/CC-MAIN-2026-12/segments/1741613651012.6/wet/CC-MAIN-20260310152245-20260310182245-00000.warc.wet.gz
```

共享目录预置副本路径：
- `/shared-data/CC/example.warc.gz`
- `/shared-data/CC/example.warc.wet.gz`

> **内容警示**：原始归档包含完全未经安全审查的互联网页面，可能出现大量不良或有害内容；浏览样本时若遇到不适页面，直接翻页跳过即可。

#### Problem (`look_at_cc`): 观察 Common Crawl（4 分）

- **(a) 检视原始 WARC**：执行 `zcat /shared-data/CC/example.warc.gz | less`（使用方向键 / Page Up / Page Down 浏览，按 `q` 退出），定位首个网页。回答：它的 URL 是什么？当前是否仍可访问？仅看原始 HTML 能否判断其主题？（交付：2–3 句）
- **(b) 对比对应 WET**：执行 `zcat /shared-data/CC/example.warc.wet.gz | less`。注意顶部包含不属于正文的 HTTP/WARC 元数据头（如 `Content-Length`）。观察首条记录中残留的 HTML 页面结构文本，分析：抽取器本应剔除哪些部分？用这类文本训练语言模型会引发什么问题？模型又能从中提取哪些潜在有用信息？（交付：3–4 句）
- **(c) 质量的上下文依赖性**：分别举出一个该页面作为训练样本**有价值**的应用领域，以及一个**不适用**的应用领域。（交付：1–2 句）
- **(d) 抽样统计 25 条 WET 记录**：继续向后浏览 25 条 WET 记录，逐条简注其语种（若可辨识）、域名、页面类型及其他杂项观察，并统计**翻阅了多少条样本后才首次遇到你认为高质量的网页**。（交付：25 条简注 + 首次遇到高质量网页的计数）

### 2.2 HTML 到纯文本转换：编码探测与样板剥离

HTML 正文抽取的核心难点在于“**可见文本 $\neq$ 主体内容**”。即便抽取器只抓取 `<p>` 等可见标签，在 StackOverflow 这类典型网页上，导航菜单、指向其他 StackExchange 站点的侧边栏链接、页脚以及登录/注册提示同样属于可见文本，极难与真正的问答正文准确区分。

本作业采用 **Resiliparse**（`https://resiliparse.chatnoir.eu/en/stable/index.html`）完成编码探测与文本抽取，并使用 **FastWARC** 高效流式遍历 WARC 记录：

```python
from fastwarc.warc import ArchiveIterator, WarcRecordType
```

#### Problem (`extract_text`): HTML 到纯文本转换（3 分）

- **(a) 实现字节级 HTML 抽取函数**：接收原始 HTML 字节串（`bytes`），先解码为 Unicode 字符串，再调用 `resiliparse.extract.html2text.extract_plain_text` 返回纯文本。互联网约 **98.2%** 的网页采用 UTF-8（据 Wikipedia 统计），但函数必须兼容非 UTF-8 编码——当 UTF-8 解码失败时，调用 `resiliparse.parse.encoding.detect_encoding()` 探测编码后解码。
  - **接口与测试**：实现适配器 `run_extract_text_from_html_bytes`，通过 `uv run pytest -k test_extract_text_from_html_bytes`。
- **(b) WARC 自抽取 vs 官方 WET 对比**：在单个 WARC 文件上运行你的抽取函数，将其输出与对应 WET 文件对比，总结异同并评价哪种抽取效果更好。（交付：2–3 句）

<div class="intuition-box">

<div class="box-label">工程细节 · 解码快速路径与异常容错</div>

1. **UTF-8 快速路径**：先执行 `html_bytes.decode("utf-8")`，覆盖 98.2% 页面且零探测开销；仅在抛出 `UnicodeDecodeError` 时回退到 `detect_encoding(html_bytes)`。
2. **混合编码防崩溃**：畸形网页常将 ISO-8859-1 与 Windows-1252 字节混排，导致即使使用探测出的编码仍可能解码报错。回退分支务必传入 `errors="replace"`，保证千万级批处理任务不会因单页异常中断。
3. **测试契约对齐**：单元测试直接比对 `extract_plain_text(html_str)` 的默认输出格式；在测试适配器路径下保持默认参数，若在自有清洗脚本中启用 `main_content=True` 需独立封装。

</div>

---

## 3. 语种识别、PII 脱敏与有害内容过滤（Section 2.3–2.5）

完成正文抽取后，第二阶段流水线聚焦**数据卫生（Hygiene）与安全边界**：锁定目标语种以集中有限算力、遮蔽个人敏感信息防止隐私记忆泄露，并过滤色情与仇恨毒性文本。

### 3.1 语种识别（Language Identification）

互联网覆盖数千种语言，在中等算力预算下，将所有语种直接混入小规模模型会稀释目标语种的表示容量。本节使用 **fastText**（`https://fasttext.cc`）的预训练语种分类器 `lid.176.bin`（官方下载页 `fasttext.cc/docs/en/language-identification.html`，共享路径 `/shared-data/classifiers/lid.176.bin`），输出主语种标识及非负置信度分数 $[0, 1]$。

#### Problem (`language_identification`): 语种识别（6 分）

- **(a) 实现语种识别函数**：接收 Unicode 字符串，返回 `(lang_id, score)` 二元组（`score` $\in [0, 1]$）。
  - **接口与测试**：实现 `run_identify_language`，通过 `uv run pytest -k test_identify_language` 中的全部测试。注意测试断言英文为 `"en"`、中文为 `"zh"`，需将 fastText 原生前缀 `__label__en` / `__label__zh` 剥离并完成必要重映射。
- **(b) 误差传导与高风险缓解**：语种识别失误会导致哪些下游模型推理问题？在面向终端用户的高风险生产系统中如何缓解？（交付：2–5 句）
- **(c) 抽样误差审计与阈值标定**：对 WARC 抽取文本运行语种识别器，随机抽取 **20 条样本**人工标注语种并与模型预测对比：报告所有分类错误、英文文档占比，并给出适合过滤流水线的置信度阈值。（交付：2–5 句）

<div class="intuition-box">

<div class="box-label">系统踩坑 · FastText Python 绑定的三条硬约束</div>

1. **严格单行输入**：`model.predict(text)` 内部按行解析，输入若含 `\n` 或 `\r` 会直接抛出 `ValueError: predict processes one line at a time`。推理前必须执行 `text.replace("\n", " ").replace("\r", " ")`。
2. **不可跨进程 Pickle**：FastText C++ 模型句柄不支持 `pickle` 序列化。在 `ProcessPoolExecutor` 中切勿将主进程加载的模型作为参数传递给 worker，而应通过进程池 `initializer` 钩子在每个子进程启动时加载一次并缓存在模块全局变量中。
3. **进程数与内存乘积**：`lid.176.bin` 约 126 MB，Dolma bigram 分类器单个约 400–600 MB；多进程并行时需核算 `max_workers × 总模型内存`，防止容器 RAM 溢出（OOM）。

</div>

### 3.2 个人身份信息（PII）脱敏

为避免面向用户的语言模型在生成时泄露真实个体的联系方式或网络标识，需对三类高频 PII 执行确定性占位符替换。

#### Problem (`mask_pii`): 个人身份信息掩码（3 分）

- **(a) 邮箱掩码**：将所有邮箱地址替换为 `"|||EMAIL_ADDRESS|||"`，返回 `(masked_text, num_masked)`。实现 `run_mask_emails`，通过 `uv run pytest -k test_mask_emails`。
- **(b) 电话号码掩码**：将所有电话号码替换为 `"|||PHONE_NUMBER|||"`，返回 `(masked_text, num_masked)`。电话格式极其多样，至少需稳定捕获美国常见格式并对轻微句法变体具备鲁棒性。实现 `run_mask_phone_numbers`，通过 `uv run pytest -k test_mask_phones`。
- **(c) IPv4 地址掩码**：聚焦 **IPv4 地址**（由句点分隔的 4 个 $0\text{–}255$ 整数），全部替换为 `"|||IP_ADDRESS|||"`，返回 `(masked_text, num_masked)`。实现 `run_mask_ips`，通过 `uv run pytest -k test_mask_ips`。
- **(d) 朴素过滤的下游副作用**：若将上述正则直接应用于全量训练集，会对下游语言模型造成哪些问题？如何缓解？（交付：2–5 句）
- **(e) 真实语料误报/漏报审计**：在 WARC 抽取文本上运行三组掩码函数，随机检视 **20 条发生替换的样本**，列举观察到的假阳性（False Positives）与假阴性（False Negatives）。（交付：2–5 句）

#### 正则表达式性能与精度边界对比

在千万级网页上运行低质量正则，极易触发**灾难性回溯**（ReDoS）并卡死 Worker 进程，或造成大面积语义误杀：

| PII 类型 | 常见正则缺陷（ReDoS / 误杀） | 工程加固写法与边界控制 |
| :--- | :--- | :--- |
| **Email** | 嵌套量词 `([a-zA-Z0-9._%+-]+)+@` 遇到长无 `@` 字符串时呈指数级回溯；或重复匹配已脱敏文本 | 使用线性无歧义字符类 `[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}`，并确保不破坏已有 `"|||EMAIL_ADDRESS|||"` 占位符 |
| **IPv4** | 朴素 `\d{1,3}(?:\.\d{1,3}){3}` 会误杀 `999.999.999.999` 或软件版本号 `v2.14.300.1` | 严格约束每个八位字节在 $0\text{–}255$：`(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)`，并用 `\b` 锚定边界以排除五段式串 `1.2.3.4.5` |
| **US Phone** | 朴素 `\d{10}` 大量误杀 10 位 Unix 时间戳（如 `1741613651`）、商品 SKU、ISBN 与银行单号；在 `(` 前误加 `\b` 会导致 `(283)-182-3829` 匹配失败 | 优先匹配带区号括号或分隔符格式 `(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}`；左括号 `(` 前改用 `(?:^|(?<=\s)|(?<=[^\w]))` 零宽断言替代 `\b` |

<div class="intuition-box">

<div class="box-label">下游风险 · 过度脱敏引发的分布偏移</div>

若高误报正则直接扫过全量技术文档与日志页面，软件版本号、时间戳与实验编号会被批量改写为 `|||IP_ADDRESS|||` 或 `|||PHONE_NUMBER|||`。这既割裂了代码与技术文档的上下文连贯性，也会让模型学到“在 `version` 或数字语境后输出字面量占位符”的错误先验。生产管线通常会结合邻近上下文关键词（如 `phone`、`call`、`tel`）触发电话掩码，或对高误杀技术域名实施豁免。

</div>

### 3.3 有害内容过滤（Harmful Content）

即便是维基百科这类整体优质的站点，其用户讨论区评论也包含大量攻击性文本。尽管“有害”的边界难以绝对形式化，主流管线仍会结合敏感词表或监督分类器过滤高置信度有害页面。本节聚焦两类有害内容，直接采用 **Dolma** 项目 [1] 基于 **Jigsaw Toxic Comments**（维基百科人工标注毒性评论数据集）训练的两个 fastText bigram 分类器：

| 类别 | 定义范围 | 共享目录预置模型路径（及上游 Dolma 文件名） |
| :--- | :--- | :--- |
| **NSFW** | 色情、粗鄙脏话或其他令人不适的内容 | `/shared-data/classifiers/dolma_fasttext_nsfw_jigsaw_model.bin` (`jigsaw_fasttext_bigrams_nsfw_final.bin`) |
| **Toxic Speech** | 粗鲁、不尊重或无理取闹、极易导致他人退出讨论的言论 | `/shared-data/classifiers/dolma_fasttext_hatespeech_jigsaw_model.bin` (`jigsaw_fasttext_bigrams_hatespeech_final.bin`) |

#### Problem (`harmful_content`): 有害内容过滤（6 分）

- **(a) NSFW 检测**：接收 Unicode 字符串，返回 `(label, score)`。实现 `run_classify_nsfw`，通过 `uv run pytest -k test_classify_nsfw`（返回标签匹配测试预期如 `"nsfw"` / `"non-nsfw"`；测试样本取自 Jigsaw，仅作健全性检查，不代表全网准确率）。
- **(b) 毒性言论检测**：接收 Unicode 字符串，返回 `(label, score)`。实现 `run_classify_toxic_speech`，通过 `uv run pytest -k test_classify_toxic_speech`（如 `"toxic"` / `"non-toxic"`）。
- **(c) 下游副作用与缓解**：应用这类有害内容过滤器构建训练集可能引入哪些下游问题（如对少数群体方言、医学/法律/历史讨论的过度误杀，以及削弱模型对有害文本的识别/拒答能力）？如何缓解？（交付：2–5 句）
- **(d) 20 样本抽检与阈值确定**：在 WARC 抽取文本上运行两套分类器，随机人工检视 **20 条样本**对比模型预测与人工判断：报告分类错误、有害文档占比，并给出合理的置信度过滤阈值。（交付：2–5 句）

---

## 4. 两级质量过滤：Gopher 规则与学习型分类器（Section 2.6–2.7）

通过语种与安全过滤后，互联网语料中仍充斥大量不适合语言建模的低质页面，典型形态包括：**付费墙截断页**、**死链占位页**、**登录/注册/联系表单页**，以及**主体为图片/视频、抽取后几乎只剩残片文本的页面**。本节构建“**快速启发式规则 + 语义级监督分类器**”两级过滤漏斗。

### 4.1 Gopher 启发式质量规则

**Gopher 论文** [2]（Appendix A）总结了一套高可解释性的启发式规则（涵盖文档词数、词长、符号与词比例、英文停用词等）。本作业要求实现以下 **4 条核心子集**——文档触发**任意一条**即判定不通过（返回 `False`）：

| 规则编号 | 过滤指标 | 合法保留区间（通过条件） | 拦截的典型垃圾页面 |
| :---: | :--- | :--- | :--- |
| **Rule 1** | 文档总词数 | $50 \le N_{\text{words}} \le 100{,}000$ | 过短的 404/登录页、超长的机器转储日志或词典表 |
| **Rule 2** | 平均词长（字符） | $3 \le \bar{\ell}_{\text{word}} \le 10$ | 散落单字符导航菜单、未分词的长 URL/Base64 编码块 |
| **Rule 3** | 省略号结尾行占比 | $\frac{\#\{\text{行末为 }\texttt{"..."}\}}{N_{\text{lines}}} \le 30\%$ | 付费墙摘要列表、搜索引擎结果页（SERP）截断片段 |
| **Rule 4** | 含字母词占比 | $\frac{\#\{\text{含至少 1 个字母字符的词}\}}{N_{\text{words}}} \ge 80\%$ | 纯数字金融报表、乱码符号页、高频标点模板页 |

#### Problem (`gopher_quality_filters`): Gopher 质量规则过滤（3 分）

- **(a) 实现规则过滤器**：编写接收单个字符串、返回布尔值的函数（推荐使用 `nltk.word_tokenize` 分词，但不强制）。实现 `run_gopher_quality_filter`，通过 `uv run pytest -k test_gopher`。
  - **实现边界注意**：对空文本、$N_{\text{lines}} = 0$ 或 $N_{\text{words}} = 0$ 必须先做除零保护并直接返回 `False`；同时注意 `nltk.word_tokenize` 会将标点拆为独立 token（如 `"text."` $\to$ `["text", "."]`），统计字母词占比与平均词长时需确保与单元测试的边界口径一致。
- **(b) 20 样本人工质检**：在 WARC 抽取文本上运行过滤器，随机抽检 **20 条样本**，重点分析规则判定与人工质量判断不一致的案例。（交付：2–5 句）

### 4.2 学习型质量分类器（15 分核心大题）

启发式规则只能捕捉表层统计特征，无法辨别“语法通顺但信息密度为零的 SEO 内容农场”。信息检索领域的经典先验是**链接图质量传递**（PageRank [3]）：高质量页面倾向于链接向其他高质量页面。
- **WebText（GPT-2 [4]）**：收集 Reddit 评论中超过特定 karma 阈值的外链网页；
- **Wikipedia 外部引用（LLaMA [5]）**：英文维基百科词条的外部参考链接通常指向权威新闻、学术出版物与机构文档。

然而受控高质量源本身规模受限（**OpenWebText 仅 40 GB**，而 **The Pile 超过其 20 倍**）。标准工程解法是**以高可信参考页为正样本、随机 Common Crawl 页面为负样本，训练轻量 fastText 二分类器**，再对全量 Common Crawl 打分，通过调节置信度阈值在**精确率**（Precision）与**召回率**（Recall）之间做显式权衡。

共享目录已提供 2026 年 5 月英文维基百科提取的外部引用 URL 列表：
- `/shared-data/wiki/enwiki-20260501-extracted_urls.txt.gz`

对其下采样后，可直接使用 `wget` 将目标网页抓取并封装为 WARC 文件（抓取后的正样本仍可能包含死链、非英文或低质页，建议先用前面实现的抽取、语种识别与 Gopher 规则对正样本做预清洗）：

```sh
wget --timeout=5 \
  -i subsampled_positive_urls.txt \
  --warc-file=subsampled_positive_urls.warc \
  -O /dev/null
```

#### Problem (`quality_classifier`): 学习型质量分类器（15 分）

- **(a) 训练质量分类器**：构建正负训练集并训练一个能对任意文本输出数值质量分数的分类器，供下一小题调用。
- **(b) 封装推理接口**：编写仅接收单个字符串的函数，返回 `(label, score)`（高质量或低质量标签及置信度分数）。实现 `run_classify_quality`，通过 `uv run pytest -k test_classify_quality` 对两条官方示例的健全性检查。

<div class="intuition-box">

<div class="box-label">分布陷阱 · 正样本领域偏差与现代工业修正</div>

单一以维基百科 `<ref>` 外链为正样本的 fastText 线性分类器极易陷入**正样本偏差陷阱（Positive-Sample Bias）**：
1. **文体过拟合**：维基外链高度集中于新闻报道、政府公报与学术摘要，导致分类器给 *"according to officials"*、*"doi:"* 等新闻/学术套话赋予极高正权。
2. **误杀高价值非百科语料**：GitHub 代码、StackOverflow 调试问答、技术论坛长讨论、文学叙事与分步数学推导由于词袋分布偏离新闻语料，容易被打低分误删。
3. **前沿修正路线**：在面向 Paloma C4 100 domains 评测时，Wiki-vs-CC 分类器与目标分布高度契合；但在通用基础模型构建中，**DCLM** 改用 OpenHermes 2.5 + ELI5 作为多领域推理正样本池，**Nemotron-CC** 则用强 LLM 标注教育价值后蒸馏轻量打分器，并对中等质量专业网页做合成改写（Synthetic Rephrasing），同时通过**分位数阈值标定**（而非硬编码 $0.5$）匹配目标 Token 预算。

</div>

---

## 5. 多粒度去重与 MinHash + LSH 严格推导（Section 3.1–3.2）

互联网存在两个层面的严重冗余：**整页精确重复**（镜像站、默认 404 页）与**跨页局部/模板重复**（如 StackOverflow 所有问答页都携带完全相同的导航栏、菜单与页脚，以及 MIT 开源许可证仅替换年份与作者名）。重复训练不仅浪费算力，还会诱导语言模型逐字背诵、降低泛化能力。

### 5.1 精确行级去重（Exact Line Deduplication）

两遍扫描算法可在固定键长内存下剔除跨文档逐字重复的样板行：
1. **Pass 1（全局行哈希计数）**：扫描所有输入文件，对每一行计算固定宽度的非加密哈希（如 64-bit `mmh3.hash64` 或 `xxhash.xxh64`），统计各行哈希在全语料中的出现频次。相比直接存储原始长字符串，10 亿唯一行的 8 字节哈希 + 4 字节计数仅占约 $12\text{–}20\text{ GB}$ 内存。
2. **Pass 2（唯一行重写）**：再次遍历每个输入文件，仅保留全局计数严格等于 $1$ 的行，按原文件名写出至输出目录。

> **跨进程哈希警示**：绝对禁止使用 Python 内置 `hash()` 做持久化或跨进程去重！Python 默认启用进程级 `PYTHONHASHSEED` 随机化，同一字符串在不同进程中会产出完全不同的哈希值。务必使用确定性 C 扩展哈希（如 `mmh3`、`xxhash` 或 `hashlib`）。

#### 全局行去重的工程副作用对比

| 文本行类型 | 全局删除 `freq > 1` 的效果 | 对下游模型的影响 | 自有清洗管线的工业缓解策略 |
| :--- | :--- | :--- | :--- |
| 导航栏/页脚/Cookie 横幅 | 彻底消除 | **正面**：显著提升单 Token 信息熵 | 保留全局行去重 |
| 通用小标题（`"Introduction"`、`"References"`） | 全网误删 | **负面**：丢失篇章结构边界 | 仅在文档内部或连续 $k \ge 3$ 行重复时删除 |
| 代码高频短行（`"return True"`、`"} else {"`） | 代码被挖成残缺碎片 | **致命负面**：破坏语法与缩进 | 对短于 $L_{\min}$ 字符的行豁免，或跳过代码域 |
| 纯空白段落分隔行 | 全部删除导致段落粘连 | **负面**：破坏分段结构 | 豁免空行，仅对非空行计数 |

> **测试契约提示**：实现官方适配器 `run_exact_line_deduplication` 时，**必须严格按题目规范删除语料中出现超过一次的所有行**（即使整篇文档变为空文件也要写出空文件）以通过单元测试；上述豁免策略应仅用于你在 Section 4 构建榜单数据集的自有脚本。

#### Problem (`exact_deduplication`): 精确行级去重（3 分）

编写函数接收 `(input_files, output_directory)` 两个参数：第一遍用行哈希统计全局行频次，第二遍将每个输入文件以**相同文件名**重写至 `output_directory`（例如输入 `a/1.txt` 与 `a/2.txt`、输出目录 `b/`，则写出 `b/1.txt` 与 `b/2.txt`），移除在输入文件集中出现超过一次的所有行。实现 `run_exact_line_deduplication`，通过 `uv run pytest -k test_exact_line_deduplication`。

---

### 5.2 MinHash + LSH 模糊文档级去重

对于 MIT 许可证这类“骨架相同、局部参数不同”的近重复文档，精确去重完全失效。我们改用文档词级 $n$-gram 集合 $S, T$ 之间的 **Jaccard 相似度** 度量近似重复：

$$J(S, T) = \frac{|S \cap T|}{|S \cup T|}$$

在 Common Crawl 级别语料上，直接计算两两文档的 Jaccard 相似度存在双重不可行性：时间复杂度高达 $\mathcal{O}(N^2)$，且保存全量 $n$-gram 集合的内存开销远超原文体积。**MinHash** 解决内存维度压缩，**LSH（局部敏感哈希）** 解决 $\mathcal{O}(N^2)$ 两两比对瓶颈 [6]。

<div class="formula-card">

<div class="box-label">核心定理推导 · MinHash 对 Jaccard 相似度的无偏估计与方差</div>

**构造**：给定文档的词级 $n$-gram 集合 $S = \{s_1, \dots, s_n\}$ 及 $k$ 个独立随机哈希函数 $h_1, \dots, h_k$（通常用同一哈希族如 MurmurHash3 搭配 $k$ 个不同种子实例化），定义第 $i$ 维 MinHash 值与 $k$ 维签名向量 $\mathbf{m}(S) \in \mathbb{R}^k$：

$$\text{minhash}(h_i, S) = \min_{s \in S} h_i(s), \qquad \mathbf{m}(S) = \big[\text{minhash}(h_1, S),\ \dots,\ \text{minhash}(h_k, S)\big]$$

**证明**（补全 MMDS 第 3.3.3 节 [6] 推导）：对任意两篇文档的 $n$-gram 集合 $S_1, S_2$，记并集 $U = S_1 \cup S_2$。在无碰撞理想哈希假设下，随机哈希函数 $h_i$ 在 $U$ 上诱导出一个均匀随机全排列，设排在最前的最小元素为：

$$x^* = \arg\min_{x \in S_1 \cup S_2} h_i(x)$$

将 $U = S_1 \cup S_2$ 划分为三个两两不相交的子集：交集 $S_1 \cap S_2$、仅属 $S_1$ 的 $S_1 \setminus S_2$，以及仅属 $S_2$ 的 $S_2 \setminus S_1$：
1. 若 $x^* \in S_1 \cap S_2$，则 $x^*$ 同时属于 $S_1$ 和 $S_2$，必同时是两者的最小哈希元素，故 $\text{minhash}(h_i, S_1) = \text{minhash}(h_i, S_2) = h_i(x^*)$；
2. 若 $x^* \in S_1 \setminus S_2$，则 $\text{minhash}(h_i, S_1) = h_i(x^*)$，而 $S_2$ 不含 $x^*$，必有 $\text{minhash}(h_i, S_2) > h_i(x^*)$，两者不等；
3. 若 $x^* \in S_2 \setminus S_1$，同理必有 $\text{minhash}(h_i, S_1) > \text{minhash}(h_i, S_2)$，两者不等。

由于 $U$ 中每个元素等概率（均为 $\frac{1}{|S_1 \cup S_2|}$）成为全局最小值 $x^*$，因此：

$$\Pr\big[\text{minhash}(h_i, S_1) = \text{minhash}(h_i, S_2)\big] = \Pr\big[x^* \in S_1 \cap S_2\big] = \frac{|S_1 \cap S_2|}{|S_1 \cup S_2|} = J(S_1, S_2)$$

**无偏性与方差**：令示性随机变量 $I_i = \mathbb{I}[\text{minhash}(h_i, S_1) = \text{minhash}(h_i, S_2)] \stackrel{\text{i.i.d.}}{\sim} \text{Bernoulli}(J)$，则签名一致占比 $\hat{J} = \frac{1}{k}\sum_{i=1}^k I_i$ 满足：

$$\mathbb{E}[\hat{J}] = J(S_1, S_2), \qquad \mathrm{Var}(\hat{J}) = \frac{J(1 - J)}{k}$$

**数值示例**：签名 `[1, 2, 3, 2]` 与 `[5, 2, 3, 4]` 在第 2、3 维相等，对应估算 Jaccard 相似度为 $2/4 = 0.5$。

</div>

<div class="formula-card">

<div class="box-label">核心定理推导 · LSH 分带（Banding）S 曲线与阈值相变点</div>

**机制**：将 $k$ 维签名等分为 $b$ 个频带（Bands），每带包含 $r$ 个连续 MinHash 值，满足 $k = b \cdot r$（例如 $k = 100$ 可拆为 $2 \times 50$、$4 \times 25$ 或 $50 \times 2$）。若两篇文档在**至少一个频带**内拥有完全相同的 $r$ 维子向量，则落入同一哈希桶并被标记为**候选重复对**。
- *示例*：设 $D_1 = [1, 2, 3, 4, 5, 6]$、$D_2 = [1, 2, 3, 5, 1, 2]$，取 $b = 3, r = 2$。两者的三带分别为 `[1,2] | [3,4] | [5,6]` 与 `[1,2] | [3,5] | [1,2]`。尽管后两带不等，但第 1 带同为 `[1,2]`，故 $D_1, D_2$ 进入候选重复对。

**逐项概率推导**：设两篇文档的真实 Jaccard 相似度为 $s = J(S_1, S_2)$：
1. 单个频带内全部 $r$ 个独立位置同时相等的概率为 $s^r$；
2. 单个频带**不完全相等**的概率为 $1 - s^r$；
3. 全部 $b$ 个独立频带**均不相等**（彻底漏召回）的概率为 $(1 - s^r)^b$；
4. 因此，在**至少一个频带**碰撞成为候选对的概率（即 S-curve）为：

$$P_{\text{cand}}(s) = 1 - (1 - s^r)^b$$

**相变阈值近似**：利用不等式 $1 - x \approx e^{-x}$，当 $b s^r = 1$ 时有 $P_{\text{cand}}(t^*) = 1 - (1 - 1/b)^b \approx 1 - e^{-1} \approx 0.632$，解得 S 曲线陡升中心（理论转折阈值）：

$$t^* \approx \left(\frac{1}{b}\right)^{1/r}$$

**参数权衡规律**：固定签名总长 $k = br$ 时，**增大频带数 $b$**（同步减小 $r$）会使 $t^*$ 左移，**提高召回率（Recall）但降低精确率（Precision）**，增加桶内误碰撞；反之增大 $r$ 会右移并压陡 S 曲线。

</div>

#### 文本归一化、精确复核与“桥接文档”巨簇陷阱

为提升对大小写、标点及重音差异的召回率，作业要求遵循 **RefinedWeb** [7] 规范，在切分词级 $n$-gram 之前执行 5 步文本归一化：

$$\text{原始文本} \xrightarrow{\text{Unicode NFD}} \text{拆分重音组合符} \xrightarrow{\text{剔除类别 } \texttt{Mn}} \text{全转小写} \xrightarrow{\text{去除标点}} \text{归并连续空白}$$

候选对召回后的聚类环节必须严防**传递闭包巨簇效应（Giant Transitive Component / Bridge Document Problem）**：若文档 $A$ 与 $B$ 在桶 1 满足阈值、$B$ 与 $C$ 在桶 2 满足阈值，规范要求通过连通分量（Union-Find）将 $\{A, B, C\}$ 合并为同一重复簇并**随机仅保留 1 篇**。但如果跳过真实 Jaccard 复核（直接把同桶文档合并）或把阈值 $\tau$ 设得过低（如 $\tau \le 0.5$），单篇混杂多套网页模板的聚合“桥接页”会将大批互不相关的优质文档串成一个巨型连通分量并成片误删：

```text
文档 A (主题 X 正文 + 30% 页脚模板)
   │  Jaccard(A, B) = 0.52 >= 0.50 (共用页脚 + 常见短语)
   ▼
文档 B ("桥接文档": 汇总多种模板碎片的目录/聚合页)
   │  Jaccard(B, C) = 0.51 >= 0.50 (与另一套模板重叠)
   ▼
文档 C (完全无关的主题 Y + 另一套模板)

后果：虽然 Jaccard(A, C) ≈ 0.05，Union-Find 仍将 {A, B, C} 合并为单簇并随机删掉 2 篇！
```

**三条工程防线**：
1. **严格执行真实 $n$-gram Jaccard 复核**：LSH 桶碰撞只负责生成候选对，仅当归一化 $n$-gram 集合的精确 $J(S_u, S_v) \ge \tau$（生产常用 $\tau \in [0.7, 0.8]$）时才在并查集中加边。
2. **前置短文档拦截与空集保护**：词数小于 `ngrams` 的极短文档无法切出任何 $n$-gram（集合为空），绝不能对空集调用 `min(...)` 抛 `ValueError`，也不能用“空签名”把所有短文档误合并到同一桶——应将其作为独立文档保留，或由 Gopher 词数规则前置拦截。
3. **大规模语料的星形聚类（Star Clustering）**：在亿级网页去重中，若发现超高度数桥接节点，可在自有管线中改用按质量分排序的贪心星形聚类（仅删除中心节点的 1 跳直接邻域）以阻断长链传递。

#### Problem (`minhash_deduplication`): MinHash + LSH 文档去重（8 分）

编写模糊文档级去重函数，先按 RefinedWeb 规范归一化文本，再计算词级 $n$-gram 的 MinHash 签名，使用 LSH 分带召回候选重复对，随后计算候选对的**真实 $n$-gram Jaccard 相似度**，对超过阈值的文档对执行跨桶连通分量聚类，并在每个簇中随机保留 1 篇文档。
- **必需参数**（可假定 `num_hashes % num_bands == 0`）：
  1. `input_files`：输入文件路径列表；
  2. `num_hashes`：MinHash 签名长度 $k$；
  3. `num_bands`：LSH 频带数 $b$；
  4. `ngrams`：词级 $n$-gram 长度；
  5. `jaccard_threshold`：真实 Jaccard 阈值 $\tau$；
  6. `output_directory`：输出目录（按原文件名写入非重复文档及每簇随机保留的那 1 篇，如 `a/1.txt` $\to$ `b/1.txt`）。
- **接口与测试**：实现 `run_minhash_deduplication`，通过 `uv run pytest -k test_minhash_deduplication`。

---

## 6. 端到端并行过滤、分词序列化与 8× B200 训练（Section 4）

将上述清洗、分类与去重原语组装为并行流水线，产出最终训练集并在固定硬件与超参数下接受验证集评测。

### 6.1 起点数据、Paloma 验证基准与防泄漏红线

- **输入数据**：`/shared-data/english-wet-data`，原始来自 **2,500 个 Common Crawl WET 文件**，已由官方使用 `lid.176.bin` 预筛选保留英文预测概率 $\ge 0.7$ 的文档。
- **评测目标**：在不修改模型架构与训练脚本的前提下，最小化 430M Transformer 在 **Paloma 基准** [8] **C4 100 domains** [9] 子集上的验证集困惑度（Validation Perplexity）。该验证集采样自 C4 中最常见的 100 个域名，已用 GPT-2 分词器编码并存放于 `/shared-data/tokenized_paloma_c4_100_domains_validation.bin`，可用以下脚本解码检视其分布风格：

```python
import numpy as np
from transformers import AutoTokenizer

data = np.fromfile(
    "/shared-data/tokenized_paloma_c4_100_domains_validation.bin",
    dtype=np.uint16,
)
tokenizer = AutoTokenizer.from_pretrained("gpt2")
print(tokenizer.decode(data[0:2000]))
```

<div class="intuition-box">

<div class="box-label">硬性红线 · 验证集使用边界与特征防泄漏</div>

规范明确允许**检视或利用 Paloma 验证集来指导过滤器或分类器的设计**，但**严禁以任何形式将验证集中的任何文本字面复制到训练集中**——语言模型在训练阶段绝不能见过验证集数据。从科研与工程严谨性出发，也不建议直接拿验证集文档充当质量分类器的正样本（隐式验证特征泄漏），应坚持以外部高可信语料（Wiki 外链、高质量指令/问答语料等）训练打分器，仅以 Paloma 验证集校准阈值与对比消融曲线。

</div>

### 6.2 多进程并行清洗框架与吞吐优化

面对数千个 WET 压缩分片，必须利用 `concurrent.futures.ProcessPoolExecutor` 或 `multiprocessing` 跑满本地多核（在 Modal 集群上使用 `.map(...)` 跨节点并行），并结合 `fastwarc`（流式 C++ `zlib` 解压）与 `tldextract`（抽取 URL 域名做黑/白名单过滤）：

```python
import concurrent.futures
import os
import pathlib
from tqdm import tqdm
from fastwarc.warc import ArchiveIterator, WarcRecordType
from tldextract import TLDExtract


def process_single_wet_file(input_path: str, output_path: str):
    # TODO: read input path, process the input, and write the output to output_path
    return output_path


# Set up the executor (遵循容器 cgroup CPU 亲和性配额，避免 os.cpu_count() 过载)
num_cpus = len(os.sched_getaffinity(0))
executor = concurrent.futures.ProcessPoolExecutor(max_workers=num_cpus)
wet_filepaths = ["a.warc.wet.gz", "b.warc.wet.gz", "c.warc.wet.gz"]
output_directory_path = "/path/to/output_directory/"

futures = []
for wet_filepath in wet_filepaths:
    wet_filename = str(pathlib.Path(wet_filepath).name)
    future = executor.submit(
        process_single_wet_file,
        wet_filepath,
        os.path.join(output_directory_path, wet_filename),
    )
    futures.append(future)

for future in tqdm(
    concurrent.futures.as_completed(futures),
    total=len(wet_filepaths),
):
    output_file = future.result()
    print(f"Output file written: {output_file}")
```

**为什么必须用 `len(os.sched_getaffinity(0))` 而非 `os.cpu_count()`？** 在 SLURM、Docker 或 Modal 容器中，`os.cpu_count()` 返回宿主机物理逻辑核总数（如 128 核），而容器实际配额可能仅 16–32 核；盲目按宿主机核数起进程会触发剧烈上下文切换抖动与 FastText 模型内存 OOM。

#### Problem (`filter_data`): 过滤语言模型训练数据（6 分）

- **(a) 并行清洗脚本与漏斗统计**：编写并行过滤脚本处理 `/shared-data/english-wet-data`，可自由组合已有原语并引入额外过滤器（如基于 $n$-gram 语言模型困惑度过滤、域名屏蔽等）。脚本必须统计并报告**每个过滤步骤丢弃的样本比例**。（交付：并行过滤脚本 + 逐级淘汰比例拆解报告）
- **(b) 耗时测量与全量外推**：报告处理提供的 WET 文件（原始 2,500 个 WET 文件）的实际耗时，并外推过滤完整一次 Common Crawl 转储所需的时间。（交付：实测运行时间与全量估算）

#### Problem (`inspect_filtered_data`): 人工抽检过滤结果（4 分）

- **(a) 抽检 5 条保留样本**：展示关键片段，每条用 1–2 句评价其质量以及对降低 C4 100 domains 困惑度的价值。
- **(b) 抽检 5 条丢弃/修改样本**：从原始 WET 中随机选取 5 条被流水线丢弃或修改的样本，展示片段，指出触发环节并评估该处理是否合理（每条 1–2 句）。
- **(c) 管线迭代记录**：若质检暴露出误杀或漏网问题，在训练前迭代改进流水线，并报告你实验过的所有数据变更与版本。

### 6.3 GPT-2 分词与 `np.uint16` 二进制序列化

训练脚本直接按 `np.uint16` 读取展平后的 Token ID 流。必须使用 HuggingFace `gpt2` 分词器并在每篇文档末尾追加 `<|endoftext|>`（`tokenizer.eos_token_id`）：

```python
import multiprocessing
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer

input_path = "path/to/your/filtered/data"
output_path = "path/to/your/tokenized/data"
tokenizer = AutoTokenizer.from_pretrained("gpt2")


def tokenize_line_and_add_eos(line):
    return tokenizer.encode(line) + [tokenizer.eos_token_id]


with open(input_path) as f:
    lines = f.readlines()

pool = multiprocessing.Pool(multiprocessing.cpu_count())
chunksize = 100
results = []
for result in tqdm(
    pool.imap(tokenize_line_and_add_eos, lines, chunksize=chunksize),
    total=len(lines),
    desc="Tokenizing lines",
):
    results.append(result)

pool.close()
pool.join()

all_ids = [token_id for sublist in results for token_id in sublist]
print(f"Tokenized and encoded {input_path} into {len(all_ids)} tokens")
ids_array = np.array(all_ids, dtype=np.uint16)
ids_array.tofile(output_path)
```

**两项关键系统细节**：
1. **禁用 Rust Rayon 嵌套并行**：`AutoTokenizer.from_pretrained("gpt2")` 底层调用 Rust `tokenizers` 线程池，在 `multiprocessing.Pool` 的 `fork` 子进程中必须提前导出 `export TOKENIZERS_PARALLELISM=false`，否则各进程争抢全核线程甚至触发 `fork` 死锁，吞吐急剧恶化。
2. **`np.uint16` 容量边界与存储账本**：GPT-2 词表大小为 `50,257`（ID 范围 $0 \sim 50{,}256$），恰好落入无符号 16 位整数范围 $[0, 65{,}535]$，相比 `int64` 节省 **$4\times$** 磁盘体积与内存带宽（若迁移至 Llama 3 的 `128,256` 词表则必须改用 `np.uint32`，否则会静默溢出截断）。

#### Problem (`tokenize_data`): 数据分词与序列化（2 分）

编写脚本将最终过滤语料分词并按上述 `np.uint16` `ids_array.tofile(output_path)` 格式序列化，确保与训练脚本兼容，并报告最终数据集的总 Token 数。（交付：分词序列化脚本 + 总 Token 数）

### 6.4 锁定预算、Chinchilla 最优比与模型训练

本作业锁定的训练配置（超参数详见 `cs336_basics/train_config.py`）如下：
- **模型规模**：GPT-2 small 形态，约 $N \approx 430\text{M}$ 参数；
- **硬件与并行**：`8 × B200` GPU，数据并行（DDP），每卡 `batch_size = 128`，上下文长度 `context_length = 512`，总优化步数 `16,384` 步（官方实测约 **2:00 小时**）；
- **采样 Token 总量与计算量核算**：

$$D_{\text{sampled}} = 8 \times 128 \times 512 \times 16{,}384 = 2^3 \cdot 2^7 \cdot 2^9 \cdot 2^{14} = 2^{33} \approx 8.59 \times 10^9 \approx 8.6\text{B tokens}$$

$$C \approx 6 N D_{\text{sampled}} \approx 6 \times (4.3 \times 10^8) \times (8.59 \times 10^9) \approx 2.22 \times 10^{19}\text{ FLOPs}$$

$$\frac{D_{\text{sampled}}}{N} \approx \frac{8.59\text{B}}{0.43\text{B}} \approx 20\times \quad (\text{精确落在 Chinchilla 计算最优前沿})$$

- **二进制体积核算**：$8.59\text{B}$ 个 `uint16` Token 对应约 **$17.2\text{ GB}$**；若经过严格筛选后保留 $2\text{B}\sim 4\text{B}$ 高质量 Token（文件仅 **$4\text{–}8\text{ GB}$**），训练阶段相当于重复遍历约 $2\text{–}4$ 个 epoch。根据 Muennighoff et al. 的重复数据缩放律，**4 个 epoch 以内的数据重复几乎没有边际收益衰减**，因此宁可激进剔除 70%–85% 的低质与重复网页，也不要为了凑满单轮 $8.6\text{B}$ 而灌入大量垃圾文本。

使用下面交互实验室观察 $D/N = 20\times$（Chinchilla 计算最优）与过训练倍率切换时的损失与推理开销权衡（参考 [Lecture 9](../lec09-scaling-laws-isoflop/)）：

<div class="interactive-widget" data-widget="cs336-chinchilla"></div>

> **动手观察建议**：将算力预算滑块拉至左端接近 $10^{20}\text{ FLOPs}$（与本作业 $2.2\times 10^{19}\text{ FLOPs}$ 同量级），对比 $D/N = 20\times$ 与更高过训练倍率下的预测 Loss 增量；再思考当算力与 $(N, D)$ 全部锁定时，唯有通过数据清洗降低缩放方程 $L(N, D) = E + A/N^\alpha + B/D^\beta$ 中的有效熵底 $E$ 或等效数据系数 $B$，才能突破原始网页的损失下界。

启动训练与推理采样的官方命令如下（训练期间**严禁修改** `scripts/train.py` 或优化超参数）：

```sh
# 在 8× B200 (Modal) 上启动训练
uv run modal run scripts/train.py --train-bin /root/data/your_data.bin

# 从保存的模型检查点生成采样文本
uv run modal run scripts/generate_with_gpt2_tok.py --model-path /root/data/output/your_data
```

#### Problem (`train_model`): 训练语言模型（8 分）

在你的分词二进制数据集上训练 430M 模型，周期性记录 C4 100 domains 验证集损失。你的模型取得的最佳验证损失是多少？（交付：最佳验证损失数值、对应的训练/验证学习曲线，以及完整的数仓构建方案说明）

<div class="takeaway">

**全章工程核心结论**：
1. **数据密度优于原始体量**：在 $N=430\text{M}$、$D=8.6\text{B}$ 的锁定预算下，剔除导航模板、低质 SEO 与近重复页面带来的验证损失降幅远高于超参数微调；将语料精炼至 $2\text{B}\sim 4\text{B}$ 高纯度 Token（2–4 epochs）通常显著优于未清洗单轮训练。
2. **漏斗排序决定 CPU 成本**：遵循“**廉价强筛前置，昂贵算子后置**”——先过滤文本长度与廉价 Gopher 规则，再跑 FastText 语种/质量打分淘汰 70%+ 文档，最后仅对幸存子集执行 Dolma 毒性分类、精细 PII 正则与 MinHash 签名。
3. **测试规范与线上优化解耦**：完成 `tests/adapters.py` 时严格遵守每项测试的精确边界（如全局行去重含空文件、Resiliparse 默认输出、MinHash 真实 Jaccard 复核）；在 `filter_data` 榜单脚本中则可针对 Paloma C4 100 分布引入 KenLM 困惑度、域名过滤与分位数阈值校准。

</div>

---

## 7. 推导展开、参考代码骨架与自测演练

{% details 推导展开：LSH S 曲线二阶导数精确拐点与参数选型定量对比 %}
**1. 精确拐点（最大斜率点）的微积分推导**

对 S 曲线 $P(s) = 1 - (1 - s^r)^b$ 求一阶与二阶导数：

$$P'(s) = b r s^{r-1} (1 - s^r)^{b-1}$$

$$P''(s) = b r \left[(r - 1) s^{r-2} (1 - s^r)^{b-1} - (b - 1) r s^{2r-2} (1 - s^r)^{b-2}\right]$$

提取公因子 $b r s^{r-2} (1 - s^r)^{b-2}$ 并令 $P''(s^*) = 0$（对 $s^* \in (0, 1)$）：

$$(r - 1)(1 - (s^*)^r) - (b - 1) r (s^*)^r = 0 \implies (r - 1) = (br - 1)(s^*)^r$$

解得 S 曲线最陡峭处的精确拐点：

$$s^* = \left(\frac{r - 1}{br - 1}\right)^{1/r}$$

当 $r \gg 1$ 且 $br \gg 1$ 时，$\frac{r-1}{br-1} \approx \frac{1}{b}$，即精确退化为经典近似公式 $t^* \approx (1/b)^{1/r}$！

---

**2. 实战选型计算题**

假设对 1,000 万篇文档做 5-gram MinHash + LSH 去重，目标是高召回 $s \ge 0.8$ 的近重复对，同时压低 $s \le 0.3$ 的无关碰撞。对比固定 $k = 120$ 的两组方案：
- **方案 A**（$b = 12, r = 10$）：
  - 近似阈值 $t^* \approx (1/12)^{1/10} \approx 0.780$（精确拐点 $s^* = (9/119)^{1/10} \approx 0.772$）；
  - $s = 0.8$ 召回率：$0.8^{10} \approx 0.10737 \implies P(0.8) = 1 - (1 - 0.10737)^{12} \approx \mathbf{74.4\%}$（在 $s=0.9$ 处达 $99.3\%$）；
  - $s = 0.3$ 误召回率：$0.3^{10} = 5.90 \times 10^{-6} \implies P(0.3) \approx \mathbf{7.1 \times 10^{-5}}$。
- **方案 B**（$b = 20, r = 6$）：
  - 近似阈值 $t^* \approx (1/20)^{1/6} \approx 0.607$（精确拐点 $s^* = (5/119)^{1/6} \approx 0.590$）；
  - $s = 0.8$ 召回率：$0.8^6 \approx 0.26214 \implies P(0.8) = 1 - (1 - 0.26214)^{20} \approx \mathbf{99.77\%}$；
  - $s = 0.3$ 误召回率：$0.3^6 = 7.29 \times 10^{-4} \implies P(0.3) = 1 - (1 - 7.29 \times 10^{-4})^{20} \approx \mathbf{1.45\%}$。

**决策分析**：方案 B 虽然在 $s = 0.8$ 处召回极高，但 $1.45\%$ 的低相似误碰率比方案 A 高出 **$200\times$**，在千万级语料下会导致桶内候选对爆炸、真实 Jaccard 校验严重超时。工业最优解是适当增大总签名长度 $k$（例如作业测例采用的 $k = 500, b = 50, r = 10$）：保持 $r = 10$ 将 $s = 0.3$ 误碰率死死压在 $3.0 \times 10^{-4}$ 以内，同时靠 $b = 50$ 把 $s = 0.8$ 召回率拉升至 $1 - (1 - 0.8^{10})^{50} \approx \mathbf{99.66\%}$。
{% enddetails %}

{% details 工程参考骨架与单元测试边界检查清单（cs336_data） %}
以下给出核心原语的精简参考实现与高频失败边界检查项：

```python
import re
import unicodedata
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


# 精确 IPv4 正则：严格限制 0-255 且左右边界锚定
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
    # RefinedWeb 归一化流水线：NFD -> 去重音 -> 小写 -> 去标点 -> 归并空白
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
```

**单元测试易错边界检查清单**：
1. **精确行去重换行符保真**：逐行读取（`for line in f:`）可保留每行原始换行状态；若文档仅含重复行，输出文件必须存在且大小为 `0` 字节。
2. **MinHash 空 $n$-gram 集保护**：规范化后词数少于 `ngrams` 时切不出任何 $n$-gram，切勿对空集求 `min(...)`，且不可让空签名文档相互碰撞合并。
3. **电话正则左括号边界**：切勿在 `(` 前写 `\b`（空格 `\W` 与 `(` `\W` 之间无单词边界），导致 `(283)-182-3829` 漏匹配。
4. **FastText 标签与换行**：推理前替换所有 `\n`/`\r` 为空格，并核实每个 `.bin` 模型通过 `model.get_labels()` 返回的实际标签字符串，精确映射至测试断言标签。
{% enddetails %}

{% details 吞吐与核时建模：2,500 个 WET 文件到全量 Common Crawl 的线性外推 %}
**问题**：假设 2,500 个原始 Common Crawl WET 文件（单文件压缩约 $150\text{ MB}$，合计约 $375\text{ GB}$ 压缩文本、解压后约 $1.0\text{ TB}$）在一台 32 vCPU 节点上完成完整清洗流水线，实测耗时 45 分钟。
1. 哪一算子最易成为 CPU 瓶颈？如何通过阶段重排（Filter Reordering）加速？
2. 一次完整的现代 Common Crawl 快照包含约 $90{,}000 \sim 100{,}000$ 个 WET 分片（约 30 亿网页）。按 100,000 个分片线性外推，全量单机级过滤需要多少 CPU 核时？

**解答**：
1. **瓶颈剖析与重排**：`nltk.word_tokenize` 与复杂 PII 正则的每文档耗时常比 C++ 实现的 FastText 慢一个数量级。将流水线重排为“**字符长度粗筛（纳秒级）→ 行数/省略号行与 `split()` 粗筛 → FastText 语种与质量分类（微秒级，直接淘汰 70%+ 文档）→ 仅对幸存的 10%–20% 文档执行 Dolma 毒性模型、精细 PII 正则与 MinHash 签名**”，端到端吞吐可提升 **$3\times \sim 5\times$**。
2. **全量核时外推**：
   - 2,500 个文件消耗：$32\text{ vCPU} \times 0.75\text{ h} = 24\text{ CPU-hours}$；
   - 外推至 $100{,}000$ 个文件（$40\times$ 体量）：$24 \times 40 = \mathbf{960\text{ CPU-hours}}$；
   - 若横向扩展至 $1{,}000\text{ vCPU}$ 弹性集群（如 Modal 并发 worker），单次全网快照的无状态过滤可在 **1 小时内**完成（跨分片全局 MinHash 去重则另需分布式 Shuffle 阶段）。
{% enddetails %}

---

## 8. 官方参考文献（Bibliography）

- **[1]** L. Soldaini et al., *Dolma: An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research*, arXiv preprint arXiv:2402.00159, 2024.
- **[2]** J. W. Rae et al., *Scaling language models: Methods, analysis & insights from training Gopher*, arXiv preprint arXiv:2112.11446, 2021.
- **[3]** L. Page, S. Brin, R. Motwani, and T. Winograd, *The PageRank citation ranking: Bring order to the web*, Proc. of the 7th International World Wide Web Conference, 1998.
- **[4]** A. Radford et al., *Language models are unsupervised multitask learners*, OpenAI blog, vol. 1, no. 8, p. 9, 2019.
- **[5]** H. Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, 2023.
- **[6]** J. Leskovec, A. Rajaraman, and J. D. Ullman, *Mining of Massive Datasets*, 2nd ed., Cambridge University Press, 2014（第 3 章在线版：`infolab.stanford.edu/~ullman/mmds/ch3n.pdf`）.
- **[7]** G. Penedo et al., *The RefinedWeb Dataset for Falcon LLM: Outperforming Curated Corpora with Web Data, and Web Data Only*, 2023.
- **[8]** I. Magnusson et al., *Paloma: A Benchmark for Evaluating Language Model Fit*, 2023.
- **[9]** C. Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*, Journal of Machine Learning Research, vol. 21, no. 140, pp. 1–67, 2020（`http://jmlr.org/papers/v21/20-074.html`）.
