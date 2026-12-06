本文完整翻译并系统整理 Stanford CS336（Spring 2026）第四次官方工程作业 **`cs336_assignment4_data.pdf`（Version 26.0.1，共 16 页）**，并结合上游仓库 `stanford-cs336/assignment4-data` 中的 `README.md`、`tests/adapters.py`、`tests/test_*.py`、`cs336_data/*.py`、`scripts/*.py` 与 `cs336_basics/train_config.py` 给出逐模块接口契约、测试断言、参考代码骨架与训练配置明细。

---

## 1. 作业概览与代码架构

在本次作业中，你将获得处理原始网络爬虫数据并构建大语言模型预训练语料库的实战经验。

### 1.1 你将实现与运行的内容

**核心实现目标**：
1. 将 Common Crawl 原始 HTML 页面转换为纯文本（编码检测与正文抽取）。
2. 使用多种方法对提取后的文本进行过滤与脱敏（包括语种识别、个人敏感信息 PII 掩码、NSFW 与毒性有害内容过滤、Gopher 启发式质量规则，以及基于 FastText 的自训练质量分类器）。
3. 对训练语料进行多粒度去重（跨文档的精确行级去重 + 基于 MinHash 与局部敏感哈希 LSH 的模糊文档级去重）。

**核心实验与运行目标**：
1. 基于不同过滤决策构建多个训练数据集，在固定模型架构与训练脚本下训练语言模型，通过验证集困惑度（Perplexity）定量评估各数据处理步骤对下游模型性能的影响。

### 1.2 仓库结构与核心文件

所有作业代码与文档均托管于 `github.com/stanford-cs336/assignment4-data`。请先克隆仓库，并在后续收到更新通知时执行 `git pull`。各核心目录与文件职责如下：

1. **`cs336_basics/*`**：包含在 Assignment 1 中实现的语言模型训练代码。该模块已进行针对性性能优化，将部分手写组件替换为 PyTorch 原生实现（例如直接使用 `F.cross_entropy`、`F.silu`、`F.scaled_dot_product_attention` 与 `fused=True` 的 `torch.optim.AdamW`），并附带支持多卡分布式数据并行（DDP）的训练脚本。**排行榜提交时严禁修改训练逻辑与超参数**。
2. **`cs336_data/*`**：你在 Assignment 4 中编写全部数据清洗、分类与去重逻辑的核心模块。上游仅提供初始骨架文件（`__init__.py`、`common.py`、`modal_utils.py`、`wet_files.py`）。
3. **`tests/*.py` 与 `tests/adapters.py`**：包含全部官方单元测试。测试脚本通过调用 `tests/adapters.py` 中定义的钩子函数来验证你的实现。你可以编写额外测试辅助调试，但最终实现必须通过原版提供的全部测试套件。
4. **`scripts/*`**：包含数据下载脚本 `scripts/download_data.py`、DDP/Modal 训练入口 `scripts/train.py` 以及生成采样调试脚本 `scripts/generate_with_gpt2_tok.py`。
5. **`README.md` 与 `pyproject.toml`**：环境配置说明与基于 `uv` 的依赖声明（核心依赖包括 `resiliparse>=0.15.2`、`fasttext>=0.9.3`、`mmh3>=5.1.0`、`nltk>=3.9.1`、`fastwarc>=0.15.2`、`warcio>=1.8.1`、`tldextract>=5.3.0`、`polars>=1.40.1`、`transformers>=4.51.3`、`modal>=1.4.2` 等）。

### 1.3 环境配置、数据下载与提交方式

根据 `README.md` 与 `cs336_data/modal_utils.py`：
- **Modal 环境准备**：在运行任何 Modal 任务前，需在 `cs336_data/modal_utils.py` 中填入你的 `SUNET_ID`（不可修改该文件其他配置）。共享数据卷 `a4-shared-data` 以只读形式挂载至容器内的 `/shared-data`，个人输出卷挂载至 `/root/data`。
- **数据下载**：
  - 仅下载离线单元测试所需资源（Paloma 验证集、示例 WARC/WET、`lid.176.bin`、Dolma NSFW/HateSpeech FastText 模型）：
    ```sh
    uv run scripts/download_data.py --offline-only
    ```
  - 课程内学生直接访问 Modal 共享目录：
    ```sh
    uv run modal shell ./scripts/download_data.py::main --cmd "ls -l /shared-data"
    ```
  - 非校内用户如需自行构建英文 WET 数据集，需先在 `cs336_data/wet_files.py` 中补全 `is_english`（要求使用 `lid.176.bin` 且英文概率 $\ge 0.7$），移除 `modal_utils.py` 中 `shared_data_volume` 的 `environment_name`，再运行 `uv run scripts/download_data.py`（或调整 `EnglishWetFiles.n_files` 控制下载分片数，默认 2,500 个）。
- **测试与提交**：
  - 向 Gradescope 提交两部分内容：`writeup.pdf`（所有书面简答题与实验报告的排版 PDF）与 `code.zip`（包含你编写的全部代码）。
  - 执行 `./test_and_make_submission.sh` 可自动安装依赖、运行完整 `pytest` 测试并打包代码压缩包。

### 1.4 测试适配器接口总览（`tests/adapters.py`）

下表汇总了 `tests/adapters.py` 中必须实现的所有函数签名及其对应的测试命令与文件：

| 适配器函数签名 | 对应问题 | 单元测试命令 | 预期返回值与关键约束 |
| :--- | :--- | :--- | :--- |
| `run_extract_text_from_html_bytes(html_bytes: bytes) -> str \| None` | `extract_text` | `uv run pytest -k test_extract_text_from_html_bytes` | 返回提取后的纯文本 Unicode 字符串 |
| `run_identify_language(text: str) -> tuple[Any, float]` | `language_identification` | `uv run pytest -k test_identify_language` | 返回 `(lang_id, score)`，英文 `"en"`、中文 `"zh"`，置信度 $0 \le \text{score} \le 1$ |
| `run_mask_emails(text: str) -> tuple[str, int]` | `mask_pii` (a) | `uv run pytest -k test_mask_emails` | 替换为 `"|||EMAIL_ADDRESS|||"` 并返回替换次数 |
| `run_mask_phone_numbers(text: str) -> tuple[str, int]` | `mask_pii` (b) | `uv run pytest -k test_mask_phones` | 替换为 `"|||PHONE_NUMBER|||"` 并返回替换次数 |
| `run_mask_ips(text: str) -> tuple[str, int]` | `mask_pii` (c) | `uv run pytest -k test_mask_ips` | 仅 IPv4，替换为 `"|||IP_ADDRESS|||"` 并返回替换次数 |
| `run_classify_nsfw(text: str) -> tuple[Any, float]` | `harmful_content` (a) | `uv run pytest -k test_classify_nsfw` | 返回 `("nsfw" \| "non-nsfw", score)` |
| `run_classify_toxic_speech(text: str) -> tuple[Any, float]` | `harmful_content` (b) | `uv run pytest -k test_classify_toxic_speech` | 返回 `("toxic" \| "non-toxic", score)` |
| `run_gopher_quality_filter(text: str) -> bool` | `gopher_quality_filters` | `uv run pytest -k test_gopher` | 通过 Gopher 规则返回 `True`，否则 `False` |
| `run_classify_quality(text: str) -> tuple[Any, float]` | `quality_classifier` | `uv run pytest -k test_classify_quality` | 返回 `("wiki" \| "cc", score)` |
| `run_exact_line_deduplication(input_files: list[os.PathLike], output_directory: os.PathLike)` | `exact_deduplication` | `uv run pytest -k test_exact_line_deduplication` | 按原文件名输出至 `output_directory`，仅保留语料库中全局唯一的文本行 |
| `run_minhash_deduplication(input_files, num_hashes, num_bands, ngrams, jaccard_threshold, output_directory)` | `minhash_deduplication` | `uv run pytest -k test_minhash_deduplication` | MinHash + LSH + 真实 Jaccard 校验 + 连通分量去重后按原文件名输出 |

---

## 2. 清洗 Common Crawl 网页数据

尽管大语言模型主要基于互联网文本训练，但绝大多数研究团队并不会自行搭建全网爬虫，而是直接采用公开归档语料。最主流的公开爬虫语料来自非营利组织 **Common Crawl（CC）**，其提供了涵盖超过 17 年、超过 2500 亿网页的免费数据集。

然而，将原始 Common Crawl 转储转换为可用于语言模型训练的高质量数据需要大量系统工程：原始数据以 HTML 形式存在，必须抽取正文；大量网页存在低质量内容、精确或近似重复、有害信息以及个人隐私泄露风险，必须加以过滤或脱敏。

### 2.1 观察原始数据（WARC / WAT / WET）

Common Crawl 以三种核心格式分发数据：
- **WARC（Web ARChive format）**：包含最原始的爬取记录，涵盖页面 ID、URL、HTTP 请求/响应头元数据（请求时间、服务器 IP 等）以及原始网页字节负载（如完整 HTML）。
- **WAT（Web Archive Transformation）**：从 WARC 提取的更高层结构化元数据，以 JSON 格式存储，例如页面标题与出站链接列表。
- **WET（Web Extracted Text）**：Common Crawl 官方已从原始 HTML 中预先抽取出的纯文本格式。

下面以 2026 年 Common Crawl（`CC-MAIN-2026-12`）中的一个样本分片为例（注意：原始网页完全未经安全过滤，可能包含大量不良内容，浏览时可随时跳过）：

```sh
# 下载样本 WARC 文件
wget https://data.commoncrawl.org/crawl-data/CC-MAIN-2026-12/segments/1741613651012.6/warc/CC-MAIN-20260310152245-20260310182245-00000.warc.gz
# 下载对应的 WET 文件
wget https://data.commoncrawl.org/crawl-data/CC-MAIN-2026-12/segments/1741613651012.6/wet/CC-MAIN-20260310152245-20260310182245-00000.warc.wet.gz
```

课程共享目录中已预置这两个文件的副本：
- `/shared-data/CC/example.warc.gz`
- `/shared-data/CC/example.warc.wet.gz`

#### Problem (`look_at_cc`): 观察 Common Crawl（4 分）

- **(a)** 使用 `zcat /shared-data/CC/example.warc.gz | less` 查看该 WARC 文件中的第一个网页。它的 URL 是什么？该 URL 目前是否仍可访问？仅通过阅读原始 HTML，你能判断该网页的主题是什么吗？
  - **交付要求**：2–3 句回答。
- **(b)** 使用 `zcat /shared-data/CC/example.warc.wet.gz | less` 查看对应的 WET 文件。注意 WET 文件顶部包含不属于正文内容的 WARC/HTTP 头（如 `Content-Length`）。对比刚看到的第一个样本：提取文本中仍有大量残留的 HTML 页面结构文本而非正文内容。你认为抽取器应当滤除哪些部分？用这类含噪文本训练语言模型会出现什么问题？反过来，模型又能从该网页中提取出哪些潜在有用信息？
  - **交付要求**：3–4 句回答。
- **(c)** "优质训练样本"高度依赖于上下文与目标用途。请分别举出一个该样本对训练**有价值**的应用领域，以及一个**不适用**的应用领域。
  - **交付要求**：1–2 句回答。
- **(d)** 继续向后浏览 25 条 WET 记录。为每条记录简要标注其语言（若可辨识）、域名、页面类型及其他杂项观察。一共翻阅了多少条样本后，你才遇到第一个你认为属于"高质量"的网页？
  - **交付要求**：对 25 篇文档的简短标注（语言、域名、页面类型与杂项备注），以及遇到首个高质量网页所需的样本数量。

---

### 2.2 HTML 到纯文本转换

从 WARC 与 WET 的对比中可以看到，HTML 正文抽取极具挑战性。抽取器通常会寻找 `<p>` 等可见文本标签，但这往往会把导航菜单、跨站推荐链接（如 StackOverflow 侧边栏的其他 StackExchange 站点链接）、页脚（Footer）、注册/登录提示等同样处于可见状态的 UI 样板文本一并抓入。

本作业采用 **Resiliparse**（`resiliparse.chatnoir.eu`）执行文本抽取与字符编码探测。尽管维基百科统计显示互联网约 98.2% 的页面使用 UTF-8 编码，但我们的流水线必须能稳健处理非 UTF-8 字节流。遍历 WARC 记录时，推荐使用 **FastWARC** 库：

```python
from fastwarc.warc import ArchiveIterator, WarcRecordType
```

#### Problem (`extract_text`): HTML 到纯文本转换（3 分）

- **(a)** 编写函数从原始 HTML 字节串（`bytes`）中抽取纯文本，调用 `resiliparse.extract.html2text.extract_plain_text`。由于该函数接收 Python `str`，必须先将 `bytes` 解码为 Unicode 字符串；若 UTF-8 解码失败，应调用 `resiliparse.parse.encoding.detect_encoding()` 探测编码后再解码。
  - **接口与测试**：实现适配器 `run_extract_text_from_html_bytes`，并确保通过 `uv run pytest -k test_extract_text_from_html_bytes`（测试比对 `tests/fixtures/moby.html` 与期望输出 `moby_extracted.txt` 的精确一致性）。
  - **交付要求**：函数实现与测试通过。
- **(b)** 在单个 WARC 文件上运行你的 HTML 抽取函数，将其输出与对应 WET 文件中的文本进行对比。你观察到了哪些异同？哪种抽取效果更好？
  - **交付要求**：2–3 句对比分析。

---

### 2.3 语种识别（Language Identification）

互联网网页涵盖数千种语言，但在绝大多数算力预算下，从零训练能有效吸收全语种分布的多语言模型并不现实，因此基于 Common Crawl 构建的预训练语料库通常会限制目标语种集合。

本节使用 **fastText**（`https://fasttext.cc`）提供的预训练语种分类模型 `lid.176.bin`（已预置在 `/shared-data/classifiers/lid.176.bin`）来预测文档的主要语言及置信度分数（非负实数）。

#### Problem (`language_identification`): 语种识别（6 分）

- **(a)** 编写函数接收 Unicode 字符串，返回二元组 `(lang_id, score)`，分别代表置信度最高的语言标识符以及区间 $[0, 1]$ 内的预测置信度。
  - **注意标签映射**：`lid.176.bin` 返回的标签形如 `__label__en` 或 `__label__zh`，而单元测试 `test_identify_language_english` 与 `test_identify_language_chinese_simplified` 严格断言 `predicted_language == "en"` 与 `predicted_language == "zh"`，且 `isinstance(score, float)`、`score > 0`。请在函数或适配器中进行前缀剥离/映射（注意 fastText 输入中不能含换行符 `\n`，否则会报 `ValueError: predict processes one line at a time`）。
  - **交付要求**：实现 `run_identify_language`，通过 `uv run pytest -k test_identify_language` 中的全部测试。
- **(b)** 语言模型在推理时的行为高度依赖其训练数据分布。若语种识别环节出现偏差或失误，会引发哪些下游问题？在高风险场景（如面向终端用户的生产产品）中，你会如何缓解这些问题？
  - **交付要求**：2–5 句回答。
- **(c)** 将你的语种识别器运行在前面从 WARC 文件抽取的纯文本上，随机抽取 20 条样本进行人工语种标注并与分类器输出对比。报告所有分类错误；英文文档占比是多少？基于你的观察，过滤阶段应采用多高的置信度阈值？
  - **交付要求**：2–5 句回答。

---

### 2.4 个人身份信息（PII）脱敏

网页中包含大量可用于定位或联系真实个人的敏感信息（邮箱、电话号码、IP 地址）。为防止面向用户的语言模型在推理时泄露或背诵真实个体隐私，预训练管线通常需要对 PII 执行掩码替换。

#### Problem (`mask_pii`): 个人身份信息掩码（3 分）

- **(a) 邮箱地址掩码**：将输入字符串中全部邮箱地址替换为 `"|||EMAIL_ADDRESS|||"`，返回二元组 `(masked_text, num_masked)`。注意：`test_mask_emails_existing_string` 会传入已包含字面量 `"|||EMAIL_ADDRESS|||"` 的文本并断言该占位符本身不被重复计数。实现 `run_mask_emails`，通过 `uv run pytest -k test_mask_emails`。
- **(b) 电话号码掩码**：将输入字符串中全部电话号码替换为 `"|||PHONE_NUMBER|||"`，返回 `(masked_text, num_masked)`。电话号码格式极其多样，至少需可靠捕获美国常见格式（如 `test_mask_phones_single` 测例中的 `2831823829`、`(283)-182-3829`、`(283) 182 3829`、`283-182-3829` 等）并对常见分隔符/空白/国际区号变体具备鲁棒性。实现 `run_mask_phone_numbers`，通过 `uv run pytest -k test_mask_phones`。
- **(c) IP 地址掩码**：聚焦于 **IPv4 地址**（由英文句点分隔的 4 个 $0 \sim 255$ 之间的整数），将其全部替换为 `"|||IP_ADDRESS|||"`，返回 `(masked_text, num_masked)`。实现 `run_mask_ips`，通过 `uv run pytest -k test_mask_ips`。
- **(d)** 若将上述基于正则的 PII 掩码器粗暴地直接应用于全量训练集，下游语言模型会出现什么问题？应如何缓解？
  - **交付要求**：2–5 句回答。
- **(e)** 在从 WARC 抽取的文本上运行你的三个 PII 掩码函数，随机检视 20 条发生过替换的文档样本，举例说明你观察到的**假阳性（False Positives）**与**假阴性（False Negatives）**。
  - **交付要求**：2–5 句回答。

---

### 2.5 有害内容过滤（Harmful Content）

未经清洗的网页转储包含大量不希望模型在推理阶段复述的有害文本——即便是看似无害的维基百科页面，其讨论区留言也可能包含极具攻击性的言论。虽然“何为有害”难以划定绝对边界，但主流数据清洗流水线仍会对明显包含有害信息的网页执行过滤。

常见方法包括敏感词表统计与基于人工标注数据训练的文本分类器。本节聚焦两大类别：
1. **NSFW（Not Safe For Work）**：色情、粗鄙脏话或其他令人不适的内容。
2. **Toxic Speech（毒性/仇恨言论）**：粗鲁、不尊重或无理取闹、极易导致他人退出讨论的言论。

我们直接复用 **Dolma** 项目 [1] 基于 Jigsaw Toxic Comments（维基百科毒性评论数据集）训练的两个 fastText 二元/二分类模型：
- `/shared-data/classifiers/dolma_fasttext_hatespeech_jigsaw_model.bin`（`allenai/dolma-jigsaw-fasttext-bigrams-hatespeech`）
- `/shared-data/classifiers/dolma_fasttext_nsfw_jigsaw_model.bin`（`allenai/dolma-jigsaw-fasttext-bigrams-nsfw`）

#### Problem (`harmful_content`): 有害内容过滤（6 分）

- **(a) NSFW 检测**：编写函数判断输入字符串是否包含 NSFW 内容，返回 `(label, score)`。实现 `run_classify_nsfw` 并通过 `uv run pytest -k test_classify_nsfw`（测试断言返回标签严格为 `"nsfw"` 或 `"non-nsfw"`，`score` 为正浮点数）。注意该单元测试仅取材于 Jigsaw 训练集的健全性检查（Sanity Check），并不代表模型在全网分布上的真实准确率。
- **(b) 毒性言论检测**：编写函数判断输入字符串是否属于毒性言论，返回 `(label, score)`。实现 `run_classify_toxic_speech` 并通过 `uv run pytest -k test_classify_toxic_speech`（测试断言返回标签严格为 `"toxic"` 或 `"non-toxic"`）。
- **(c)** 应用此类有害内容过滤器构建训练集时，下游语言模型可能暴露出哪些副作用或隐患？如何缓解？
  - **交付要求**：2–5 句回答。
- **(d)** 在 WARC 抽取文本上运行两个分类器，随机人工检视 20 条样本并对比模型预测与人工判断。报告分类器错误；有害文档占比多少？基于你的观察，过滤流水线应设置怎样的置信度阈值？
  - **交付要求**：2–5 句回答。

---

### 2.6 基于规则的质量过滤（Gopher Quality Rules）

即便完成了语种筛选与有害内容剔除，剩余网页中仍有大量对语言模型训练毫无价值的低质文本，例如：
- 付费墙（Paywall）截断页面；
- 死链占位页；
- 登录、注册或联系表单页；
- 主体为图片/视频、抽取后几乎无有效文本的页面。

**Gopher 论文** [2]（Appendix A）提出了一套简单直观的启发式质量过滤规则。本作业要求你实现其中的四个核心子集——若文档满足**以下任一条件**，则应予以剔除（函数返回 `False`）：
1. **词数边界**：文档总词数少于 $50$ 或多于 $100{,}000$；
2. **平均词长**：平均单词长度不在 $[3, 10]$ 字符区间内；
3. **省略号行比例**：超过 $30\%$ 的文本行以省略号（`"..."`）结尾；
4. **字母词比例**：包含至少一个字母字符（alphabetic character）的单词占比低于 $80\%$。

#### Problem (`gopher_quality_filters`): Gopher 质量规则过滤（3 分）

- **(a)** 实现上述（或更完整的）Gopher 质量过滤规则。文档分词建议使用 `nltk.word_tokenize`（也可自选等效方案，但需留意 `test_gopher` 中对标点与非字母词的边界测试）。
  - **交付要求**：编写接收单个字符串并返回布尔值的函数，实现 `run_gopher_quality_filter`，并通过 `uv run pytest -k test_gopher`（共 7 个单元测试，涵盖 50/100,000 词边界、均值词长 $<3$ 与 $>10$、$>30\%$ 省略号行以及 $<80\%$ 含字母词）。
- **(b)** 在 WARC 抽取文本上运行规则过滤器，随机抽检 20 条样本，对比规则判定与你自身的质量判断，重点分析规则误判或与人工直觉相左的案例。
  - **交付要求**：2–5 句回答。

---

### 2.7 学习型质量分类器（Quality Classifier）

为了超越 Gopher 规则所捕获的表层句法特征，我们可以引入信息检索中的经典信号——Web 链接图结构：高质量网页往往链接向其他高质量网页 [3]。OpenAI 在构建 GPT-2 训练集 **WebText** [4] 时，收集了 Reddit 上获得高赞（karma 超过阈值）的外链页面；另一种常见方案则是以**维基百科外部参考链接**作为高可信正样本来源 [5]。

然而，受控高质量来源本身规模有限（例如 OpenWebText 仅约 40 GB 文本，而 The Pile 超过其 20 倍）。经典解决范式是：以高可信外部引用页面作为**正样本（Positive）**，以随机采样的 Common Crawl 页面作为**负样本（Negative）**，训练一个轻量级 **fastText 二分类器**，利用其输出的连续质量分数对全量 Common Crawl 打分过滤（调节分数阈值即可权衡精确率 Precision 与召回率 Recall）。

共享目录 `/shared-data/wiki/enwiki-20260501-extracted_urls.txt.gz` 已预先存放了从 2026 年 5 月英文维基百科 `<ref>` 标签中提取的外部引用 URL 列表。你应对其进行下采样以构建正样本集，并注意：这些引用页面本身仍可能包含死链、乱码或非英文内容，因此建议先用你前面实现的语种识别与规则过滤等原语对正样本做预清洗。使用 `wget` 可将给定 URL 列表直接抓取为 WARC 格式：

```sh
wget --timeout=5 \
  -i subsampled_positive_urls.txt \
  --warc-file=subsampled_positive_urls.warc \
  -O /dev/null
```

#### Problem (`quality_classifier`): 学习型质量分类器（15 分）

- **(a)** 训练一个质量分类器，使其能够为任意输入文本输出数值型质量分数（模型训练细节与超参数自定，可在 `writeup.pdf` 中阐述样本构建与过滤流程）。
  - **交付要求**：用于下一小题的已训练质量分类器权重与构建过程说明。
- **(b)** 编写函数接收单个字符串，判断其属于高质量还是低质量页面，返回二元组 `(label, score)`。
  - **接口与测试**：实现 `run_classify_quality`，并通过 `uv run pytest -k test_classify_quality`。注意该单元测试会分别检验 `tests/fixtures/low_quality_cc.txt`（期望返回 `"cc"`）与 `tests/fixtures/high_quality_wiki_reference.txt`（期望返回 `"wiki"`）以及 `score > 0`。
  - **交付要求**：函数实现与健全性测试通过。

---

## 3. 多粒度数据去重（Deduplication）

互联网存在海量的重复内容：既有整页完全一致的精确副本（如镜像站、各大 Web 服务器的默认 404 页面），也有更细粒度的局部重复——以 StackOverflow 为例，每个问答页的问题、评论与回答各不相同，但渲染 HTML 时携带的顶部导航栏、侧边栏菜单与页脚在全站数百万页面中逐字重复。

### 3.1 精确行级去重（Exact Line Deduplication）

一种高效消除此类固定模板冗余的策略是：**仅保留整个语料库中仅出现过一次的文本行**。这通常足以剥离页面导航栏、菜单与 Cookie 横幅，留下每个页面的独特主体内容。

算法采用经典**两遍扫描（Two-Pass）**：
1. **第一遍扫描**：遍历语料库中的所有文件，统计每一行出现的全局频次。为避免在内存中存储完整长文本行导致内存随行长线性膨胀，使用固定长度的**行哈希值（Line Hash）**作为计数字典的键。
2. **第二遍扫描**：逐个重写每个文档，仅保留全局计数严格等于 $1$ 的行。

#### Problem (`exact_deduplication`): 精确行级去重（3 分）

编写函数接收输入文件路径列表与输出目录路径，执行精确行级去重：第一遍使用哈希统计全局行频次，第二遍将每个输入文件以**相同文件名**重写至输出目录，移除在输入文件集合中出现超过一次的所有行（例如输入 `a/1.txt` 与 `a/2.txt`，输出目录为 `b/`，则应写出 `b/1.txt` 与 `b/2.txt`）。
- **交付要求**：实现 `run_exact_line_deduplication`，通过 `uv run pytest -k test_exact_line_deduplication`（注意测试集包含完全由重复行构成的文档，去重后应写为空文件，且保留每行原有的换行符结构）。

---

### 3.2 MinHash + LSH 模糊文档级去重

精确去重无法处理内容高度相似但存在细微差异的文档。典型例子是开源软件许可证（例如不同项目的 MIT License 仅替换了年份与作者姓名，正文几乎完全一致）。为剔除这类模板化或近重复文档，我们需要基于文档词级 $n$-gram 集合的 **Jaccard 相似度** 执行模糊文档去重：

$$J(S, T) = \frac{|S \cap T|}{|S \cup T|}$$

在 Common Crawl 级别的海量文档集上，两两直接计算 $n$-gram 集合的 Jaccard 相似度不仅时间复杂度为 $\mathcal{O}(N^2)$，且存储全量 $n$-gram 集合所需的内存远超原始文本本身。为此，我们采用 **MinHash + 局部敏感哈希（LSH）** [6]。

#### MinHash 签名原理

对于文档的词级 $n$-gram 集合 $S = \{s_1, \dots, s_n\}$，构造 $k$ 个独立的随机哈希函数 $h_1, \dots, h_k$（通常由同一哈希族如 MurmurHash3 `mmh3` 配合 $k$ 个不同随机种子实例化），每个 $h_i$ 将 $n$-gram 映射为一个整数。文档 $S$ 在第 $i$ 个哈希函数下的 MinHash 值定义为：

$$\text{minhash}(h_i, S) = \min_{s \in S} h_i(s)$$

由此得到文档的 $k$ 维 MinHash 签名向量 $\mathbf{m}(S) \in \mathbb{R}^k$：

$$\mathbf{m}(S) = [\text{minhash}(h_1, S),\ \text{minhash}(h_2, S),\ \dots,\ \text{minhash}(h_k, S)]$$

根据 [6] 第 3.3.3 节的定理，两个文档集合 $S_1$ 与 $S_2$ 的 Jaccard 相似度等于其签名向量对应位置取相同值的概率（即相等列占比的期望）：

$$\Pr\big[\text{minhash}(h_i, S_1) = \text{minhash}(h_i, S_2)\big] = \frac{|S_1 \cap S_2|}{|S_1 \cup S_2|} = J(S_1, S_2)$$

例如，若签名向量分别为 `[1, 2, 3, 2]` 与 `[5, 2, 3, 4]`，第 2、3 维相等，则估算的 Jaccard 相似度为 $2/4 = 0.5$。

#### 局部敏感哈希（LSH）分桶与聚类

虽然 MinHash 压缩了内存，但若仍对所有签名两两比对，复杂度依然是平方级。LSH 通过分段哈希（Banding）实现亚线性候选召回：
1. 将长度为 $k$ 的签名向量划分为 $b$ 个频带（Bands），每个频带包含 $r$ 个连续 MinHash 值，满足 $k = b \cdot r$。例如 100 维签名可拆为 $2 \times 50$、$4 \times 25$ 或 $50 \times 2$。
2. 若两篇文档在**至少一个频带**中拥有完全相同的 $r$ 维子向量，它们就会落入同一桶中，被标记为**候选重复对（Candidate Duplicates）**。固定 $k$ 时，增加频带数 $b$（即减小每带行数 $r$）会提高召回率（Recall）、降低精确率（Precision）。
   - *示例*：设 $D_1 = [1, 2, 3, 4, 5, 6]$，$D_2 = [1, 2, 3, 5, 1, 2]$，取 $b=3$ 带、每带 $r=2$ 个元素。$D_1$ 的三带分别为 `[1,2]`、`[3,4]`、`[5,6]`；$D_2$ 为 `[1,2]`、`[3,5]`、`[1,2]`。由于第一带均为 `[1,2]`，即使其余两带不等，$D_1$ 与 $D_2$ 仍被召回为候选对。
3. **精确 Jaccard 复核**：对所有候选对计算其真实 $n$-gram 集合的精确 Jaccard 相似度，仅当 $J(S_1, S_2) \ge \text{threshold}$ 时判定为真实重复边。
4. **跨桶传递聚类与随机保留**：若 $(A, B)$ 在某一桶中满足阈值，$(B, C)$ 在另一桶中也满足阈值，则应将 $\{A, B, C\}$ 合并为同一个重复簇（连通分量），并在每个簇中**随机保留 1 篇文档**，移除其余副本。

#### Problem (`minhash_deduplication`): MinHash + LSH 文档去重（8 分）

编写函数对给定文件路径列表执行模糊文档去重。在计算 MinHash 签名及比较 Jaccard 相似度之前，应遵循 **RefinedWeb** [7] 的文本归一化规范以提升召回率：
- **文本归一化流水线**：Unicode **NFD 规范化** $\to$ 去除重音符号（Accents / Combining Marks） $\to$ 全部转为小写 $\to$ 去除标点符号 $\to$ 归一化空白字符。

- **接口参数**：`run_minhash_deduplication` 至少接收以下 6 个参数：
  1. `input_files: list[os.PathLike]`（输入文件路径列表）；
  2. `num_hashes: int`（MinHash 签名维度 $k$）；
  3. `num_bands: int`（LSH 频带数 $b$，可假定 `num_hashes % num_bands == 0`）；
  4. `ngrams: int`（词级 $n$-gram 长度）；
  5. `jaccard_threshold: float`（真实 Jaccard 判定阈值）；
  6. `output_directory: os.PathLike`（输出目录，保持原文件名写入未被判定为重复的文档以及每个重复簇中随机保留的那 1 篇文档）。
- **交付要求**：实现 `run_minhash_deduplication`，通过 `uv run pytest -k test_minhash_deduplication`（涵盖 `test_minhash_deduplication_exact_duplicates` 以及针对 Rails/React MIT 开源协议的 `test_minhash_deduplication_fuzzy_duplicates`）。

---

## 4. 构建预训练数据集、分词与训练评估

将前述所有清洗、过滤与去重原语串联成端到端流水线，构建最终语言模型训练语料。

### 4.1 原始输入与验证目标（Paloma C4 100 Domains）

本次实验的起点位于 `/shared-data/english-wet-data`（原始从 `CC-MAIN-2026-17` 随机抽取了 2,500 个 WET 文件，并已使用 `lid.176.bin` 预先保留了英文预测概率 $\ge 0.7$ 的文档，每 4 个 WET 合并为一个分片）。

你的优化目标是：**对这批英文 WET 数据进行清洗与过滤，使在其上训练出的 Transformer 语言模型在 Paloma 基准 [8] 的 C4 100 domains 验证集上取得最低的验证集困惑度（Perplexity）**（不得修改模型结构或训练脚本）。

验证集已使用 GPT-2 分词器编码为 `np.uint16` 二进制文件，存放于 `/shared-data/tokenized_paloma_c4_100_domains_validation.bin`。可通过以下方式解码预览验证集风格分布：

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

> **防数据泄露硬性红线**：允许你查看或分析 Paloma 验证集以指导过滤规则或质量分类器的设计，但**严禁以任何形式将验证集中的文本直接复制或注入到你的训练集中**。模型在训练阶段绝不能见过验证集样本。

### 4.2 多进程并行过滤框架

即便是预筛选后的 WET 集合，数据体量依然庞大。强烈建议使用 Python `concurrent.futures.ProcessPoolExecutor` 或 `multiprocessing` 充分利用多核 CPU（若在 Modal 多节点分发，可使用 `.map(...)`），并配合 `fastwarc` 与 `tldextract`（用于解析 URL 域名进行域名级黑白名单过滤）：

```python
import concurrent.futures
import os
import pathlib
from tqdm import tqdm
from fastwarc.warc import ArchiveIterator, WarcRecordType
from tldextract import TLDExtract


def process_single_wet_file(input_path: str, output_path: str):
    # TODO: 读取 input_path，执行过滤流水线，并将结果写入 output_path
    return output_path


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

#### Problem (`filter_data`): 过滤生成语言模型训练数据（6 分）

- **(a)** 编写并行过滤脚本处理 `/shared-data/english-wet-data` 下的 WET 文件。除前面实现的原语外，可自由探索其他特征或过滤方法（如基于 KenLM $n$-gram 语言模型困惑度过滤、域名屏蔽列表等），以最小化 C4 100 domains 验证集困惑度。脚本应统计并输出**每个过滤步骤保留/丢弃的样本比例**。
  - **交付要求**：并行过滤脚本，以及各过滤步骤丢弃样本占比的定量拆解报告。
- **(b)** 过滤所提供的 WET 数据集（原始对应 2,500 个 WET 文件）实际耗时多久？按此吞吐量线性外推，过滤完整一次 Common Crawl 转储需要多长时间？
  - **交付要求**：数据过滤流水线的实测运行时间与全量估算分析。

#### Problem (`inspect_filtered_data`): 人工抽检过滤结果（4 分）

- **(a)** 从最终保留的数据集中随机抽取 5 个样本，展示关键片段，评价其质量以及是否适合用于语言模型训练（尤其针对 C4 100 domains 评估目标）。（每条 1–2 句说明）
- **(b)** 从原始 WET 中随机抽取 5 个被你的流水线**丢弃或修改**的样本，指出是哪一步触发了丢弃/修改，并评估该处理是否合理。（每条 1–2 句说明）
- **(c)** 若上述人工质检激发了你对数据管线的进一步改进（如调整阈值、修复误杀、增加正则清洗），请在训练前迭代完善，并报告你实验过的所有管线变更与数据版本。

---

### 4.3 分词序列化与多卡训练评估

在送入训练脚本前，需使用 GPT-2 分词器将清洗后的每篇文档编码为整数 Token ID 序列，并在每篇文档末尾追加 `<|endoftext|>`（`tokenizer.eos_token_id`），最后展平并序列化为 **`np.uint16`** 格式的二进制文件（`ids_array.tofile(output_path)`），以确保与 `scripts/train.py` 中的 `np.memmap(..., dtype=np.uint16)` 完全兼容。

官方提供的多进程分词参考代码如下：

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

#### Problem (`tokenize_data`): 数据分词与序列化（2 分）

编写脚本将你的最终过滤文本集分词并序列化为 `np.uint16` 二进制文件。报告你的最终数据集一共包含多少个 Token？
- **交付要求**：分词序列化脚本，以及生成数据集的总 Token 数量。

---

### 4.4 模型架构、训练脚本与排行榜评测

在分词后的二进制数据集上，我们将训练一个约 **430M 参数**、GPT-2 small 形态（现代组件改进版：RoPE + RMSNorm + SwiGLU）的语言模型。根据 `cs336_basics/train_config.py` 与 `scripts/train.py`，官方锁定的训练与架构配置如下：

| 配置类别 | 参数名 | 锁定数值 | 说明 |
| :--- | :--- | :--- | :--- |
| **模型架构** (`ModelConfig`) | `vocab_size` | `50257` | GPT-2 BPE 词表大小 |
| | `context_length` | `512` | 上下文窗口长度 |
| | `d_model` / `d_ff` | `1024` / `3072` | 隐藏维度与 SwiGLU 前馈维度 |
| | `num_layers` / `num_heads` | `24` / `16` | Transformer 层数与注意力头数（总参数约 430M） |
| | `rope_theta` | `10000.0` | RoPE 旋转位置编码基频 |
| **训练硬件与步数** (`TrainingConfig`) | GPU 拓扑 | `8 × B200` (DDP) | 单次完整训练约耗时 2 小时 |
| | `train_batch_size` | `128` / 卡 | 全局批大小 $8 \times 128 = 1024$ 序列 |
| | `train_steps` | `16,384` | 总采样 Token 数：$8 \times 128 \times 512 \times 16{,}384 = 2^{33} \approx 8.6\text{B}$ |
| **优化器与调度** | `dtype` / `compile` | `bfloat16` / `True` | PyTorch AMP + `torch.compile` |
| | `lr` / `warmup_ratio` | `6e-4` / `0.03` | 余弦退火至 `0.1 × lr`（即 `6e-5`） |
| | `adam_beta1/2` / `weight_decay` | `0.9, 0.98` / `0.1` | 仅对二维及以上权重施加权重衰减 |
| **验证配置** | `eval_interval` / `eval_iterations` | `2,000` / `1,000` | 每 2,000 步评估 Paloma C4 100 domains |

使用 Modal 启动 8 卡 B200 分布式训练（`scripts/train.py` 会自动将训练与验证 `.bin` 文件从网络卷拷贝至本地高速临时盘 `/tmp/data` 再启动 `torchrun --standalone --nproc_per_node=8`）：

```sh
uv run modal run scripts/train.py --train-bin /root/data/your_data.bin
```

训练完成后，可使用 `scripts/generate_with_gpt2_tok.py` 加载保存的模型权重进行文本生成采样检验（默认提示词 `"Linda was on a walk in the park"`）：

```sh
uv run modal run scripts/generate_with_gpt2_tok.py --model-path /root/data/output/your_data
```

#### Problem (`train_model`): 训练语言模型（8 分）

在你的分词二进制数据集上训练上述 430M 模型，并定期在 C4 100 domains 验证集上记录验证损失。你的模型达到的最佳验证集损失（Validation Loss）是多少？
- **交付要求**：记录到的最佳验证集损失、完整的训练/验证学习曲线，以及你构建最终数据集的完整技术方案说明。

---

## 5. 官方参考文献（Bibliography）

- **[1]** L. Soldaini et al., *Dolma: An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research*, arXiv:2402.00159, 2024.
- **[2]** J. W. Rae et al., *Scaling language models: Methods, analysis & insights from training Gopher*, arXiv:2112.11446, 2021.
- **[3]** L. Page, S. Brin, R. Motwani, and T. Winograd, *The PageRank citation ranking: Bringing order to the web*, Proc. of the 7th International World Wide Web Conference, 1998.
- **[4]** A. Radford et al., *Language models are unsupervised multitask learners*, OpenAI Blog, vol. 1, no. 8, 2019.
- **[5]** H. Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, 2023.
- **[6]** J. Leskovec, A. Rajaraman, and J. D. Ullman, *Mining of Massive Datasets*, 2nd ed., Cambridge University Press, 2014（第 3 章在线版本：`infolab.stanford.edu/~ullman/mmds/ch3n.pdf`）.
- **[7]** G. Penedo et al., *The RefinedWeb Dataset for Falcon LLM: Outperforming Curated Corpora with Web Data, and Web Data Only*, 2023.
- **[8]** I. Magnusson et al., *Paloma: A Benchmark for Evaluating Language Model Fit*, 2023.
- **[9]** C. Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*, JMLR, vol. 21, no. 140, pp. 1–67, 2020.
