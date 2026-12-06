> **官方作业规范**：CS336 Assignment 4 (data): Filtering Language Modeling Data · Version 26.0.1 · CS336 Staff · Spring 2026
> **代码仓库**：[`github.com/stanford-cs336/assignment4-data`](https://github.com/stanford-cs336/assignment4-data)

---

## 1. 作业概览（Assignment Overview）

在本次作业中，你将获得过滤网络爬虫数据以构建语言模型（Language Modeling）训练语料的实战经验。

### 你将实现的内容

1. 将 Common Crawl 原始 HTML 转换为纯文本。
2. 使用多种方法过滤提取后的文本（例如有害内容、个人身份信息等）。
3. 对训练数据进行去重（Deduplication）。

### 你将运行的内容

1. 在不同的数据集上训练语言模型，以更深入地理解特定数据处理决策对模型性能的影响。

### 代码结构概览

本次作业的全部代码与说明文档均托管在 GitHub 上：

`github.com/stanford-cs336/assignment4-data`

请使用 `git clone` 克隆该仓库。若后续有任何更新，课程组会发出通知，届时执行 `git pull` 即可获取最新版本。

1. `cs336_basics/*`：该目录包含用于训练我们在 [Assignment 1](../asst1-basics/) 中所构建模型的代码。模型已进行一定程度的优化，将 Assignment 1 中的部分手写组件替换为 PyTorch 原生实现（例如使用 PyTorch 内置的交叉熵内核）。我们还附带了一个支持多 GPU 分布式数据并行（Distributed Data Parallel, DDP）的训练脚本，你将使用该脚本在自己过滤后的数据上训练模型。
2. `cs336_data/*`：这是你编写 Assignment 4 代码的核心目录。我们创建了一个名为 `cs336_data` 的模块，其中包含作业的初始骨架代码与占位符。
3. `tests/*.py`：该目录包含所有必须通过的单元测试。这些测试会调用 `tests/adapters.py` 中定义的钩子函数（Hooks），你需要实现这些适配器以将自己的代码接入测试套件。自行编写更多测试或临时修改测试代码有助于调试，但最终实现必须通过官方提供的原始测试套件。
4. `README.md`：该文件包含关于预期目录结构的更多细节，以及配置开发环境的基础说明。

### 提交方式

你需要向 Gradescope 提交以下文件：

- `writeup.pdf`：回答所有书面问题，请规范排版你的作答。
- `code.zip`：包含你编写的全部代码。

---

## 2. 过滤 Common Crawl 数据（Filtering Common Crawl）

尽管大语言模型主要基于互联网数据训练，但绝大多数研究者并不会自行搭建网络爬虫来获取模型训练数据，而是直接使用公开可用的网页爬虫归档。最流行的公开网页爬虫语料来自非营利组织 **Common Crawl**，它提供免费的网页语料库，涵盖了“跨越 17 年的超过 2500 亿个网页”<sup><a href="#fn-1">1</a></sup>。

然而，正如我们即将看到的，将 Common Crawl（CC）原始转储转化为可用于语言模型训练的数据需要大量工作。例如，网页原始数据采用 HTML 格式，我们需要从中提取纯文本；此外，许多网页可能质量低下、存在精确或近似重复、包含有害内容或涉及敏感信息，我们需要将这些页面过滤掉，或从数据集中移除其中不需要的内容部分。在本次作业中，我们将搭建一条包含上述多个步骤的数据流水线，把原始互联网数据转化为可用的语言模型训练集。

### 2.1 观察数据（Looking at the data）

在动手实现任何模块之前，先查看原始数据以建立直观感受总是有益的。Common Crawl 数据以三种格式提供：

- **WARC**（Web ARChive format）：包含最原始的 CC 数据，包括页面 ID 与 URL、元数据与 HTTP 请求详情（如请求日期和时间、服务器 IP 地址），当然还有页面的原始内容（如 HTML）。
- **WAT**（Web Archive Transformation）：包含从 WARC 文件中提取并以 JSON 对象形式转储的高层元数据。例如，对于 HTML 页面，其中包括页面上的链接列表和页面标题。
- **WET**（Web Extracted Text）：包含从原始 HTML 页面中提取出的纯文本。

在接下来的问题中，我们将检视一个 WARC 文件及其对应的 WET 文件。这些文件来自 2026 年的一次 Common Crawl 抓取，下载方式如下：

```bash
# Download a sample WARC file.
$ wget https://data.commoncrawl.org/crawl-data/CC-MAIN-2026-12/segments/1741613651012.6/warc/CC-MAIN-20260310152245-20260310182245-00000.warc.gz
# Download its corresponding WET file.
$ wget https://data.commoncrawl.org/crawl-data/CC-MAIN-2026-12/segments/1741613651012.6/wet/CC-MAIN-20260310152245-20260310182245-00000.warc.wet.gz
```

这两个文件已存放在共享目录的以下路径：

- `/shared-data/CC/example.warc.gz`
- `/shared-data/CC/example.warc.wet.gz`

> **警告（WARNING）**：这些文件包含完全未经安全过滤的互联网网页，其中可能含有大量潜在的有害内容。如果你遇到不想阅读的文档，随时可以继续向下滚动并跳过它。

#### Problem (`look_at_cc`): 观察 Common Crawl（4 分）

- **(a)** 使用上述路径提供的 WARC 文件副本，查看该文件中的第一个网页。这是一个经过 gzip 压缩的文件，你可以通过以下命令浏览其内容：
  ```bash
  $ zcat /shared-data/CC/example.warc.gz | less
  ```
  `less` 允许你使用键盘方向键、Page Up 和 Page Down 浏览文件；按 `q` 退出。查看最开始的第一个网页：它的 URL 是什么？它目前是否仍可访问？仅通过阅读原始 HTML，你能否判断该网页似乎是关于什么主题的？
  - **交付要求**：2–3 句话的回答。

- **(b)** 现在查看对应的 WET 文件：
  ```bash
  $ zcat /shared-data/CC/example.warc.wet.gz | less
  ```
  注意，WET 文件包含不属于所提取文本内容的 HTTP 头部信息（例如 `Content-Length`）。查看第一个样本时，你会看到它包含了从你刚刚阅读的原始 HTML 中提取出来的文本。
  请注意，提取出的很大一部分文本仍然带有 HTML 结构痕迹，而并非该页面的真正主体内容。你看到的文本中，有哪些部分是你认为提取器本应滤除的？请从训练数据质量的角度思考：在看起来像这样的文本上训练模型可能会出什么问题？反过来，模型又有可能从这个页面中提取出哪些有用信息？
  - **交付要求**：3–4 句话的回答。

- **(c)** 什么才算“优质的训练样本”高度依赖于具体场景。请描述一个将该样本纳入训练数据会很有用的应用领域，以及一个可能不适合包含该样本的应用领域。
  - **交付要求**：1–2 句话的回答。

- **(d)** 再多看一些样本，以便更全面地了解 Common Crawl 中究竟包含什么内容。继续向后浏览 25 条 WET 记录。对每条记录非常简短地说明其文档语言（如果你能识别的话）、域名、页面类型等。你需要浏览多少个样本，才会遇到一个你认为属于“高质量”的网页？
  - **交付要求**：对 25 篇文档的简短标注，包含文档语言、域名、页面类型及任何其他杂项备注；以及遇到第一个高质量样本所需的样本数量。

---

### 2.2 HTML 到文本的转换（HTML to text conversion）

正如你在查看上述 WARC 与 WET 文件时可能已经意识到的，从 HTML 中提取文本颇具挑战性。通常，提取程序会寻找 HTML 中的可见内容（例如本应包含文本块的 `<p>` 标签），但这仍然往往会提取出远多于我们在浏览器中打开网页时所认知的“正文内容”。例如，打开 StackOverflow 时，主体内容是问题和回答，但从技术上讲，菜单选项、指向其他 StackExchange 站点的无关链接、页脚以及注册或登录链接同样都是可见文本，很难将它们与页面正文可靠地区分开来。

许多工具都实现了文本提取流水线。在本次作业中，我们将使用 **Resiliparse**<sup><a href="#fn-2">2</a></sup> 库执行文本提取。Resiliparse 还能帮助解决一个更基础的问题：检测包含原始内容的字节流所采用的字符编码。尽管网络上绝大多数页面采用 UTF-8 编码（据维基百科统计占 98.2%），我们的文本提取流水线仍应对其他编码具备鲁棒性。

> **提示（Note）**：我们建议使用 **FastWARC** 库来遍历每个 WARC 文件中的记录。具体而言，以下类可能会很有帮助：
>
> ```python
> from fastwarc.warc import ArchiveIterator, WarcRecordType
> ```

#### Problem (`extract_text`): HTML 到文本的转换（3 分）

- **(a)** 编写一个函数，从包含原始 HTML 的字节串（byte string）中提取文本。使用 `resiliparse.extract.html2text.extract_plain_text` 执行提取。该函数需要接收一个字符串参数，因此你必须先将字节串解码为 Unicode 字符串。请注意，输入字节串可能并非 UTF-8 编码，因此当 UTF-8 解码失败时，你的函数应当能够自动检测编码。Resiliparse 提供的 `resiliparse.parse.encoding.detect_encoding()` 可能会派上用场。
  - **交付要求**：一个接收包含 HTML 的字节串并返回提取后文本字符串的函数。实现适配器 `[run_extract_text_from_html_bytes]`，并确保通过 `uv run pytest -k test_extract_text_from_html_bytes`。

- **(b)** 在单个 WARC 文件上运行你的文本提取函数，将其输出与对应 WET 文件中的提取文本进行对比。你注意到了哪些差异与相似之处？哪一种提取结果看起来更好？
  - **交付要求**：2–3 句话的回答，比较并对比你自己的函数提取出的文本与 WET 文件中提取出的文本。

---

### 2.3 语种识别（Language identification）

互联网包含使用数千种语言撰写的网页。但在大多数算力预算下，训练一个能够大规模有效利用如此多样化数据的多语言模型非常困难。因此，许多从 Common Crawl 衍生出的语言建模训练集仅保留有限集合内的语种数据。

**fastText**（`https://fasttext.cc`）是用于此类任务的实用工具库，提供了高效的文本分类器。该库既提供了在自有数据上训练分类器的基础设施，也提供了一系列预训练模型，其中包括语种识别模型。你可以从 `https://fasttext.cc/docs/en/language-identification.html` 下载 fastText 语种识别模型 `lid.176.bin`；该模型也已存放在 `/shared-data/classifiers/lid.176.bin`。

通常，语种过滤器会根据分类器给出的分数决定是否保留某个页面。请使用 fastText 语种识别分类器实现一个语种识别过滤器，它应当输出一个非负分数来表示对其预测结果的置信度。

#### Problem (`language_identification`): 语种识别（6 分）

- **(a)** 编写一个函数，接收一个 Unicode 字符串并识别该字符串中出现的主要语言。你的函数应当返回一个二元组，包含语言标识符以及一个介于 0 到 1 之间、表示预测置信度的分数。
  - **交付要求**：一个执行语种识别的函数，输出其置信度最高的语言预测与对应分数。实现适配器 `[run_identify_language]`，并确保通过 `uv run pytest -k test_identify_language` 中的两项测试。注意，这些测试假定英文使用特定字符串标识符 `"en"`、中文使用 `"zh"`，因此如有必要，你的测试适配器应执行相应的标签重映射。

- **(b)** 语言模型在推理时的行为很大程度上取决于其训练数据。因此，数据过滤流水线中的缺陷可能在下游引发严重问题。你认为语种识别环节出现问题会导致哪些下游问题？在高风险场景（例如部署面向终端用户的产品）中，你会如何缓解这些问题？
  - **交付要求**：2–5 句话的回答。

- **(c)** 在（通过你之前实现的文本提取函数）从 WARC 文件中提取的文本上运行你的语种识别系统。随机抽取 20 个样本人工标注其语言，并将你的人工标签与分类器预测结果对比。报告所有分类器错误；英文文档所占比例是多少？基于你的观察，过滤时适合采用多高的分类器置信度阈值？
  - **交付要求**：2–5 句话的回答。

---

### 2.4 个人身份信息（Personally identifiable information, PII）

互联网包含大量可用于联系或识别具体个人的信息，例如电子邮件地址、电话号码或 IP 地址。我们通常不希望面向用户的语言模型输出关于真实个人的此类信息，因此常见的做法是在训练数据集中将这些敏感片段掩码（mask）替换掉。

接下来，你将实现三个处理流程，分别用于掩码：（a）电子邮件地址、（b）电话号码以及（c）IP 地址。

#### Problem (`mask_pii`): 个人身份信息（3 分）

- **(a)** 编写一个掩码电子邮件地址的函数。你的函数以字符串作为输入，将所有出现的电子邮件地址替换为字符串 `"|||EMAIL_ADDRESS|||"`。要检测电子邮件地址，你可以查阅能够可靠完成此任务的正则表达式。
  - **交付要求**：一个将给定字符串中所有电子邮件地址替换为 `"|||EMAIL_ADDRESS|||"` 的函数，返回一个二元组，同时包含替换后的新字符串以及被掩码的实例数量。实现适配器 `[run_mask_emails]`，并确保通过 `uv run pytest -k test_mask_emails` 中的全部测试。

- **(b)** 编写一个掩码电话号码的函数。你的函数以字符串作为输入，将所有出现的电话号码替换为字符串 `"|||PHONE_NUMBER|||"`。可靠地完成这项任务极具挑战性，因为电话号码可能以极其多样的格式书写，但你至少应当捕获美国最常用的电话号码格式，并对轻微的语法格式偏差具备鲁棒性。
  - **交付要求**：一个将给定字符串中电话号码替换为 `"|||PHONE_NUMBER|||"` 的函数，返回一个二元组，同时包含替换后的新字符串以及被掩码的实例数量。实现适配器 `[run_mask_phone_numbers]`，并确保通过 `uv run pytest -k test_mask_phones`。

- **(c)** 编写一个掩码 IP 地址的函数。对于本题，只需聚焦于 IPv4 地址（由英文句点分隔的 4 个不超过 255 的数字）。你的函数以字符串作为输入，将所有出现的 IP 地址替换为字符串 `"|||IP_ADDRESS|||"`。
  - **交付要求**：一个将给定字符串中 IPv4 地址替换为 `"|||IP_ADDRESS|||"` 的函数，返回一个二元组，同时包含替换后的新字符串以及被掩码的实例数量。实现适配器 `[run_mask_ips]`，并确保通过 `uv run pytest -k test_mask_ips`。

- **(d)** 当这些过滤器被简单粗暴地应用于训练集时，你认为下游语言模型可能会出现哪些问题？你该如何缓解这些问题？
  - **交付要求**：2–5 句话的回答。

- **(e)** 在（通过你之前实现的文本提取函数）从 WARC 文件中提取的文本上运行你的 PII 掩码函数。查看 20 个随机抽取的、发生过替换的样本；给出若干假阳性（False Positives）和假阴性（False Negatives）的实例。
  - **交付要求**：2–5 句话的回答。

---

### 2.5 有害内容（Harmful content）

未经清洗的网络转储包含大量我们不希望语言模型在推理期间复述的文本。其中某些训练样本甚至可能令人意外地来自总体上无害的网站（如维基百科）——例如，用户在若干页面留下的评论可能相当具有毒性。尽管从根本上不可能为“何为有害”划出一条绝对清晰的界线，但许多数据过滤流水线仍会对主要包含有害内容的页面进行过滤。

识别此类内容的方法有很多，包括统计禁用词表中的词频，或基于人工标注者的标签构建简单分类器。在本部分作业中，我们将重点识别两大类有害内容：**“工作场所不宜”内容**（Not Safe For Work, NSFW，包括色情、脏话或其他可能令人不适的内容），以及**毒性言论**（Toxic Speech，“粗鲁、不尊重或无理的语言，很可能使他人离开讨论”<sup><a href="#fn-3">3</a></sup>）。我们将使用 **Dolma** 项目 [1] 提供的预训练 fastText 模型来判断输入文本是否属于这两类之一。这些分类器训练自 Jigsaw Toxic Comments 数据集，该数据集包含按多种标签分类的维基百科评论<sup><a href="#fn-4">4</a></sup>。

- NSFW 分类器下载地址：`dolma-artifacts.org/.../jigsaw_fasttext_bigrams_nsfw_final.bin`
- 仇恨言论分类器下载地址：`dolma-artifacts.org/.../jigsaw_fasttext_bigrams_hatespeech_final.bin`

我们也已将这两个分类器放置在共享数据目录中：

- `/shared-data/classifiers/dolma_fasttext_hatespeech_jigsaw_model.bin`：针对仇恨与毒性言论的预训练分类器
- `/shared-data/classifiers/dolma_fasttext_nsfw_jigsaw_model.bin`：针对 NSFW 内容的预训练分类器

请使用这些模型实现函数：接收包含页面内容的 Unicode 字符串，并返回一个标签（例如 `"toxic"`、`"non-toxic"`）以及对应的置信度分数。

#### Problem (`harmful_content`): 有害内容（6 分）

- **(a)** 编写一个检测 NSFW 内容的函数。
  - **交付要求**：一个将给定字符串标注为是否包含 NSFW 内容的函数，返回包含标签与置信度分数的二元组。实现适配器 `[run_classify_nsfw]`，并确保通过 `uv run pytest -k test_classify_nsfw`。注意，这项测试只是取材于 Jigsaw 数据集的健全性检查（Sanity Check），绝不代表你的分类器在真实场景下准确无误，你应自行验证其效果。

- **(b)** 编写一个检测毒性言论的函数。
  - **交付要求**：一个将给定字符串标注为是否属于毒性言论的函数，返回包含标签与置信度分数的二元组。实现适配器 `[run_classify_toxic_speech]`，并确保通过 `uv run pytest -k test_classify_toxic_speech`。同样，这项测试也只是取材于 Jigsaw 的健全性检查。

- **(c)** 在使用这些过滤器构建训练集时，你认为下游语言模型可能会出现哪些问题？你该如何缓解这些问题？
  - **交付要求**：2–5 句话的回答。

- **(d)** 在（通过你之前实现的文本提取函数）从 WARC 文件中提取的文本上运行你的有害内容过滤器。查看 20 个随机样本，并将分类器预测结果与你自己的判断对比。报告所有分类器错误；有害文档的占比是多少？基于你的观察，过滤时适合采用怎样的分类器置信度阈值？
  - **交付要求**：2–5 句话的回答。

---

### 2.6 质量规则（Quality Rules）

即便按语种筛选并移除了有害内容，剩余网页中仍有相当大一部分对于语言模型训练而言质量低下。同样，尽管“质量”难以精确定义，但浏览 Common Crawl 样本有助于识别典型的低质量内容案例，例如：

- 包含付费墙（Paywall）截断内容的页面；
- 死链占位页面；
- 登录、注册或联系表单页面；
- 主体为非文本内容、在文本提取过程中信息流失的页面（例如图片、视频页）。

**Gopher 论文** [2] 描述了一套简单的质量过滤器，用于从网络抓取数据中移除类似的基础低质量文本。这些过滤器由易于理解的简单启发式规则构成，往往能够覆盖大量显而易见的不合格样本。Gopher 质量过滤器包含基于文档长度、词长、符号与词比例以及特定英文停用词出现情况的多项准则。在本次作业中，你将实现 Gopher 论文 [2] 中所述过滤器的一个子集。具体而言，应当移除满足以下任一条件的文档：

- 包含少于 50 个或超过 100,000 个词（words）；
- 平均词长超出 3 到 10 个字符的范围；
- 超过 30% 的行以省略号（`"..."`）结尾；
- 包含至少一个字母字符（alphabetic character）的词占比低于 80%。

关于 Gopher 论文所使用的全部质量过滤器的完整描述，请参阅该论文的 Appendix A。

#### Problem (`gopher_quality_filters`): Gopher 质量过滤器（3 分）

- **(a)** 实现（至少）上述 Gopher 质量过滤器的子集。将文本切分为词时，你可能会发现 NLTK 包很有用（特别是 `nltk.word_tokenize`），但并不强制要求使用它。
  - **交付要求**：一个仅接收单个字符串作为参数并返回布尔值的函数，用于指示该文本是否通过 Gopher 质量过滤器。实现适配器 `[run_gopher_quality_filter]`，然后确保你的过滤器通过 `uv run pytest -k test_gopher` 中的测试。

- **(b)** 在（通过你之前实现的文本提取函数）从 WARC 文件中提取的文本上运行你的基于规则的质量过滤器。查看 20 个随机样本，将过滤器预测结果与你自己的判断进行对比。评述任何质量过滤器与你自身判断不一致的案例。
  - **交付要求**：2–5 句话的回答。

---

### 2.7 质量分类器（Quality Classifier）

现在，让我们超越 Gopher 规则所捕获的简单句法质量准则。语言模型训练并非首个需要按质量对内容排序的领域；事实上，文本质量也是信息检索（Information Retrieval）中的核心难题。搜索引擎所利用的经典信号之一就是万维网的链接结构：高质量页面往往倾向于链接到其他高质量页面 [3]。OpenAI 在构建 GPT-2 [4] 的训练集 **WebText** 时就运用了类似洞见：他们收集了 Reddit 评论中获得超过最低“karma”阈值点赞的外链网页。另一种替代 Reddit 的方案是使用维基百科作为高质量链接来源，因为维基百科页面所链接的外部参考来源往往是值得信赖的网页 [5]。

尽管采用受控来源通常能产出高质量内容，但按如今的标准，所得数据集的规模仍然偏小（OpenWebText 仅有 40 GB 文本，而 The Pile 的规模超过其 20 倍）。一种解决思路是将这些参考页面作为**正样本**，将来自 Common Crawl 的（随机）页面作为**负样本**，训练一个 fastText 分类器。该分类器会输出质量分数，可用于过滤整个 Common Crawl 语料库；调节质量阈值即可在精确率（Precision）与召回率（Recall）之间进行权衡。

在本部分作业中，你将构建一个质量分类器。为方便起见，我们已从近期的维基百科转储中提取了参考页面的 URL，并将其存放在共享数据目录的 `/shared-data/wiki/enwiki-20260501-extracted_urls.txt.gz` 中。该文件包含截至 2026 年 5 月英文维基百科页面上的外部链接，但我们希望你对这些 URL 进行下采样（subsample），以获取用于训练分类器的“高质量”文本正样本。请注意，这些正样本中仍可能夹杂不理想的内容，因此运用你前面构建的其他原语（例如语种识别、过滤规则等）来进一步提升正样本质量可能会很有帮助。给定包含 URL 列表的文件后，你可以使用 `wget` 将其内容抓取并保存为 WARC 格式：

```bash
wget --timeout=5 \
  -i subsampled_positive_urls.txt \
  --warc-file=subsampled_positive_urls.warc \
  -O /dev/null
```

#### Problem (`quality_classifier`): 质量分类器（15 分）

- **(a)** 训练一个质量分类器，使其在给定输入文本时返回数值型的质量分数。
  - **交付要求**：一个可用于下一小题的质量分类器。

- **(b)** 编写一个函数，将页面标注为高质量或低质量，并提供该标签的置信度分数。
  - **交付要求**：一个仅接收单个字符串作为参数、并返回包含标签（是否高质量）与置信度分数二元组的函数。实现适配器 `[run_classify_quality]`。作为健全性检查，运行 `uv run pytest -k test_classify_quality` 确保它能正确分类我们提供的两个示例。

---

## 3. 数据去重（Deduplication）

互联网上存在大量重复内容。有些页面彼此是完全一致的精确副本——例如归档镜像站，或由常见工具生成的默认页面（如主流 Web 服务器的 404 页面）。但大多数重复发生在更细的粒度上。例如，考虑 Stack Overflow 上的所有问答页面：尽管每个页面都有其独特内容（问题本身、评论、回答），但所有页面在渲染时也包含大量逐字重复的冗余内容，如页眉、菜单选项和页脚。在本节的第一部分，我们将处理这种精确重复，随后再讨论如何处理近似重复。

### 3.1 精确行级去重（Exact line deduplication）

一种消除精确重复的简单方法是：仅保留文档中在整个语料库内**唯一**（仅出现一次）的文本行。实践表明，这足以消除大部分冗余内容，例如前文提到的页眉和菜单选项。在较简单的情形下，删除在其他地方精确重复出现的行后，我们通常就能剩下每个页面的独特主体内容（如 StackOverflow 上的问题与回答）。

要实现这一点，我们可以先对整个语料库进行第一遍扫描（First Pass），统计每一行出现的频次；随后在第二遍扫描（Second Pass）中重写每个文档，仅保留其唯一行。如果采用朴素实现，用于存储计数器的数据结构可能需要占用与存储语料库全部唯一行一样大的内存空间。一个简单而有效的内存优化技巧是改用**行哈希值**作为键，使键的长度固定（而不再随行的文本长度变化）。现在你将实现这一简洁的去重方法。

#### Problem (`exact_deduplication`): 精确行级去重（3 分）

编写一个函数，接收输入文件路径列表并对它们执行精确行级去重。函数应先使用哈希降低内存占用、统计语料库中每一行的频次，再重写每个文件并仅保留其唯一行。

- **交付要求**：一个执行精确行级去重的函数。你的函数应接收两个参数：（a）输入文件路径列表，（b）输出目录。函数应以**相同文件名**将每个输入文件重写到输出目录中，但通过移除在输入文件集合中出现超过一次的所有行来实现内容去重。例如，若输入路径为 `a/1.txt` 和 `a/2.txt`，输出目录为 `b/`，则你的函数应写出文件 `b/1.txt` 和 `b/2.txt`。实现适配器 `[run_exact_line_deduplication]`，并确保通过 `uv run pytest -k test_exact_line_deduplication`。

---

### 3.2 MinHash + LSH 文档去重（MinHash + LSH document deduplication）

精确去重适用于移除在多个网页间逐字重复的内容，但无法处理文档内容略有差异的情形。例如软件许可证文档——许可证通常由模板生成，仅需填入年份与软件作者姓名。因此，某个 MIT 许可项目的许可证文件与另一个 MIT 许可项目的内容高度相似，却不属于精确重复。为了移除这类高度模板化的重复内容，我们需要**模糊去重**（Fuzzy Deduplication）。为高效执行文档级模糊去重，我们将结合 **MinHash** 与 **局部敏感哈希**（Locality-Sensitive Hashing, LSH）<sup><a href="#fn-5">5</a></sup>。

为了执行模糊去重，我们需要定义一种特定的文档间相似度度量：各文档 $n$-gram 集合之间的 **Jaccard 相似度**（Jaccard Similarity）。集合 $S$ 与 $T$ 的 Jaccard 相似度定义为：

$$J(S, T) = \frac{|S \cap T|}{|S \cup T|}$$

若采用朴素方法执行模糊去重，可以将每篇文档表示为 $n$-gram 集合，计算所有文档对之间的 Jaccard 相似度，并将超过特定 Jaccard 相似度阈值的文档对标记为重复。然而，这种方法在大规模文档集合（如 Common Crawl）上完全不可行；此外，直接存储 $n$-gram 集合所占用的内存也会远大于原始文档本身。

#### MinHash 签名（MinHashing）

为解决内存瓶颈，我们用一个**签名**（Signature）替代文档的 $n$-gram 集合表示。具体而言，我们希望构造出的签名满足如下性质：比较两篇文档的签名即可近似得到它们各自 $n$-gram 集合之间的 Jaccard 相似度。MinHash 签名恰好满足这一性质。要为文档 $n$-gram 集合 $S = \{s_1, \dots, s_n\}$ 计算 MinHash 签名，我们需要 $k$ 个不同的哈希函数 $h_1, \dots, h_k$<sup><a href="#fn-6">6</a></sup>。每个哈希函数将一个 $n$-gram 映射为一个整数。给定哈希函数 $h_i$，文档 $n$-gram 集合 $S$ 的 MinHash 值为：

$$\text{minhash}(h_i, S) = \min\big(h_i(s_1), h_i(s_2), \dots, h_i(s_n)\big)$$

文档 $n$-gram 集合 $S$ 的签名是一个位于 $\mathbb{R}^k$ 中的向量，其中第 $i$ 个元素为集合 $S$ 在随机哈希函数 $h_i$ 下的 MinHash 值，即：

$$\big[\text{minhash}(h_1, S),\ \text{minhash}(h_2, S),\ \dots,\ \text{minhash}(h_k, S)\big]$$

数学上可以证明，对于两篇文档的 $n$-gram 集合 $S_1$ 与 $S_2$，它们之间的 Jaccard 相似度可由两个签名向量中取值相同的列所占比例来近似（证明参见文献 [6] 第 3 章第 3.3.3 节）。例如，给定两个文档签名 `[1, 2, 3, 2]` 与 `[5, 2, 3, 4]`，由于第 2 列和第 3 列的 MinHash 值相同，这两个 $n$-gram 集合的 Jaccard 相似度可近似为 $2/4$。

#### 局部敏感哈希（Locality-sensitive hashing, LSH）

尽管 MinHash 为我们提供了节省内存且在期望上保持任意文档对相似度的紧凑表示，我们仍然面临需要两两比较所有文档以找出最相似文档对的开销问题。LSH 提供了一种高效分桶的方法，可将大概率具有高相似度的文档映射至同一个桶中。为了对文档签名（此时为 $\mathbb{R}^k$ 中的向量）应用 LSH，我们将签名划分为 $b$ 个频带（Bands），每个频带包含 $r$ 个 MinHash 值，满足 $k = br$。例如，若拥有 100 维的文档签名（由 100 个随机哈希函数生成），我们可以将其切分为 2 个各含 50 个 MinHash 的频带，或 4 个各含 25 个 MinHash 的频带，或 50 个各含 2 个 MinHash 的频带等。如果两篇文档在某个特定频带上的哈希值完全相同，它们就会被归入同一个桶中，并被视为**候选重复对**（Candidate Duplicates）。因此，在签名总长度 $k$ 固定的情况下，增加频带数 $b$ 会提高召回率（Recall）并降低精确率（Precision）。

举个具体的例子：假设文档 $D_1$ 的 MinHash 签名为 `[1, 2, 3, 4, 5, 6]`，文档 $D_2$ 的 MinHash 签名为 `[1, 2, 3, 5, 1, 2]`。若使用 3 个频带、每带 2 个 MinHash 值，则 $D_1$ 的第 1 频带为 `[1, 2]`、第 2 频带为 `[3, 4]`、第 3 频带为 `[5, 6]`；相应地，$D_2$ 的第 1 频带为 `[1, 2]`、第 2 频带为 `[3, 5]`、第 3 频带为 `[1, 2]`。由于两者在第 1 频带上的哈希值完全匹配（均为 `[1, 2]`），$D_1$ 和 $D_2$ 会在第 1 频带下被聚入同一桶；在其余频带下由于哈希值不匹配，它们不会被聚到一起。然而请注意，只要两篇文档在**至少一个**频带中被分入同一桶，无论其他频带是否匹配，它们都会被判定为候选重复对。

识别出候选重复对之后，我们可以按多种方式进行后续处理。例如，计算所有候选重复对之间的真实 Jaccard 相似度，并将超过设定阈值的文档对标记为重复。

最后，我们跨桶对重复文档进行聚类。例如，假设文档 $A$ 与 $B$ 在某个桶中匹配且真实 Jaccard 相似度高于阈值，文档 $B$ 与 $C$ 在另一个桶中匹配且真实 Jaccard 相似度也高于阈值，那么我们应将文档 $A$、$B$、$C$ 视为**同一个簇**（连通分量）。对于每个簇，我们随机保留其中的 1 篇文档，并移除其余所有文档。

#### Problem (`minhash_deduplication`): MinHash + LSH 文档去重（8 分）

编写一个函数，接收输入文件路径列表，并使用 MinHash 与 LSH 执行模糊文档去重。具体而言，你的函数应当为所提供路径列表中的每篇文档计算 MinHash 签名，使用给定的频带数执行 LSH 以识别候选重复对，随后计算候选重复对之间的真实 $n$-gram Jaccard 相似度，并移除超过给定阈值的重复文档。为提升召回率（遵循文献 [7]），在计算 MinHash 签名和/或比较 Jaccard 相似度之前应对文本进行归一化处理：全部转为小写、移除标点符号、归一化空白字符、移除重音符号（Accents），并应用 NFD Unicode 规范化。

- **交付要求**：一个执行模糊文档去重的函数。你的函数至少应接收以下参数：（a）输入文件路径列表，（b）用于计算 MinHash 签名的哈希函数数量，（c）用于 LSH 的频带数，（d）用于计算 MinHash 签名的词级 $n$-gram 长度，（e）真实 Jaccard 相似度阈值（见 `tests/adapters.py` 中的 `jaccard_threshold`），以及（f）输出目录。你可以假定用于计算 MinHash 签名的哈希函数数量能够被 LSH 的频带数整除。
- 你的函数应以相同文件名将每个输入文件重写至输出目录，但仅写入满足以下条件之一的文档：（a）不属于候选重复文档，和/或（b）在聚类后的重复簇中被随机选中保留。例如，若输入路径为 `a/1.txt` 和 `a/2.txt`，输出目录为 `b/`，则你的函数应写出文件 `b/1.txt` 和 `b/2.txt`。实现适配器 `[run_minhash_deduplication]`，并确保通过 `uv run pytest -k test_minhash_deduplication`。

---

## 4. 为语言建模过滤数据（Filter data for language modeling）

既然我们已经实现了多种用于过滤网页爬虫数据的基础原语，现在就将它们投入实战，生成真正的语言模型训练数据。

在本部分作业中，你的目标是过滤一批 Common Crawl WET 文件以构建语言模型训练语料。你将从已经过英文预筛选的 WET 文件出发：根据 fastText 的 `lid.176.bin` 语种识别模型，我们保留了英文预测概率至少为 70% 的文档，并将这批英文 WET 文件存放在 `/shared-data/english-wet-data` 作为你的起点。

具体而言，你的目标是过滤 CC 转储以生成语言建模数据，使得在其上训练出的 Transformer 语言模型能够在 **Paloma 基准** [8] 的 **C4 100 domains** 子集上取得最低的验证集困惑度（Validation Perplexity）。你不应修改模型架构或训练流程，因为本任务的核心目标是构建最优质的数据。该验证集包含来自 C4 语言建模数据集 [9] 中最常见的 100 个域名的样本。我们已将该数据的副本（已使用 GPT-2 分词器编码）放置在 `/shared-data/tokenized_paloma_c4_100_domains_validation.bin`——浏览一下这些数据对你理解其分布风格可能会很有帮助。加载方式如下：

```python
import numpy as np
data = np.fromfile(
    "/shared-data/tokenized_paloma_c4_100_domains_validation.bin",
    dtype=np.uint16
)
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")
print(tokenizer.decode(data[0:2000]))
```

基于你过滤得到的数据集，你将训练一个 GPT-2 small 形态的模型，并在 C4 100 上评估其困惑度。

> **重要声明**：我们允许你在构建用于处理 CC WET 文件的过滤器或分类器时参考或利用 Paloma 验证集数据，但**严禁以任何形式将验证集中的任何数据字面复制到你的训练集中**。语言模型在训练阶段绝不能看到来自验证集的任何数据。

即便是这批经过英文预筛选的 WET 文件，数据量依然相当庞大。为了高效地处理这些数据，我们强烈建议尽可能使用多进程并行计算。Python 的 `concurrent.futures` 或 `multiprocessing` API 会非常有帮助。下面给出一个使用 `concurrent.futures` 在多个进程间并行执行函数的最小示例：

```python
import concurrent.futures
import os
from tqdm import tqdm

def process_single_wet_file(input_path: str, output_path: str):
    # TODO: read input path, process the input, and write the output to output_path
    return output_path

# Set up the executor
num_cpus = len(os.sched_getaffinity(0))
executor = concurrent.futures.ProcessPoolExecutor(max_workers=num_cpus)
wet_filepaths = ["a.warc.wet.gz", "b.warc.wet.gz", "c.warc.wet.gz"]
output_directory_path = "/path/to/output_directory/"
futures = []
for wet_filepath in wet_filepaths:
    # For each warc.wet.gz filepath, submit a job to the executor and get a future back
    wet_filename = str(pathlib.Path(wet_filepath).name)
    future = executor.submit(
        process_single_wet_file,
        wet_filepath,
        os.path.join(output_directory_path, wet_filename)
    )
    # Store the futures
    futures.append(future)

# Iterate over the completed futures as they finish, using a progress bar
# to keep track of progress.
for future in tqdm(
    concurrent.futures.as_completed(futures),
    total=len(wet_filepaths),
):
    output_file = future.result()
    print(f"Output file written: {output_file}")
```

处理大型文本块时，请使用 `concurrent.futures` 或 `multiprocessing` 等本地并行机制；若要在 Modal 上跨多个工作节点并行分发，请对输入调用 `.map(...)`。

此外，我们建议使用 **FastWARC** 库遍历每个 WET 文件中的记录，并使用 `tldextract` 库从 URL 中提取域名以进行域名级过滤。具体而言，以下类可能会很有用：

```python
from fastwarc.warc import ArchiveIterator, WarcRecordType
from tldextract import TLDExtract
```

#### Problem (`filter_data`): 为语言建模过滤数据（6 分）

- **(a)** 编写一个脚本，从 Common Crawl WET 文件集合（位于 `/shared-data/english-wet-data`）中过滤出语言建模数据。你可以自由应用前面部分实现的所有原语，也可以自由探索其他过滤器与数据生成方法（例如基于 $n$-gram 语言模型困惑度进行过滤）。你的目标是产出训练数据，使在其上训练的模型在 Paloma 基准的 C4 100 domains 子集上取得最低的困惑度。
  再次重申：允许你在构建用于处理 CC WET 文件的过滤器或分类器时利用 Paloma 验证集数据，但**严禁将验证集中的任何数据字面复制到你的训练集中**。
  你的脚本应当统计并报告你所使用的每个过滤器各自保留的样本数量，以便清楚地了解各个过滤器对最终输出数据的贡献。
  - **交付要求**：一个（或一组）并行过滤所提供 CC WET 文件以生成语言建模数据的脚本；以及一份书面拆解报告，说明被丢弃的样本中分别有多大比例是由各个过滤步骤移除的。

- **(b)** 过滤所提供的 WET 文件（原始对应 2,500 个原始 WET 文件）耗时多久？按此推算，过滤整个 Common Crawl 转储需要多长时间？
  - **交付要求**：数据过滤流水线的运行时间与估算结果。

既然我们已经产出了语言建模数据，接下来让我们检查一下其中的内容，以便更好地理解生成的数据集。

#### Problem (`inspect_filtered_data`): 检视过滤后的数据（4 分）

- **(a)** 从你过滤后的数据集中随机抽取 5 个样本，评价它们的质量以及是否适合用于语言建模，特别是结合我们最小化 C4 100 domains 基准困惑度的目标。
  - **交付要求**：来自最终过滤数据的 5 个随机样本（由于文档可能较长，仅展示关键节选即可）。对每个样本给出 1–2 句话的描述，并说明其是否值得用于语言建模。

- **(b)** 随机抽取 5 条被你的过滤脚本移除和/或修改的原始 CC WET 文档。你的过滤流水线中的哪一步移除了或修改了这些文档？你认为这些移除和/或修改是否合理？
  - **交付要求**：来自原始 WET 的 5 个随机丢弃样本（仅展示关键节选即可）。对每个样本给出 1–2 句话的描述，并说明其移除是否合理。

- **(c)** 如果上述分析促使你对数据流水线做出进一步改进，欢迎在训练模型之前实施这些改动。报告你所尝试过的所有数据变更和/或迭代版本。
  - **交付要求**：对你实验过的数据改动与迭代版本的文字说明。

---

### 数据分词与序列化（Tokenization & Serialization）

在基于我们的数据训练语言模型之前，需要先对其进行分词（Tokenize）。请通过 `transformers` 使用 GPT-2 分词器将过滤后的数据编码为整数 ID 序列以供语言模型训练。切勿忘记在每篇文档末尾添加 GPT-2 的序列结束标记（End-of-Sequence Token）`<|endoftext|>`。以下为官方提供的参考启动代码：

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
    desc="Tokenizing lines"
):
    results.append(result)

pool.close()
pool.join()

# Flatten the list of ids and convert to numpy array
all_ids = [token_id for sublist in results for token_id in sublist]
print(f"Tokenized and encoded {input_path} into {len(all_ids)} tokens")
ids_array = np.array(all_ids, dtype=np.uint16)
ids_array.tofile(output_path)
```

#### Problem (`tokenize_data`): 数据分词（2 分）

编写脚本对过滤后的数据进行分词与序列化。请务必参照上述示例代码进行序列化，调用 `ids_array.tofile(output_path)`，其中 `ids_array` 是一个元素类型为 `np.uint16` 的整型 ID NumPy 数组，以确保与官方提供的训练脚本兼容。你过滤后的数据集中一共包含多少个 Token？

- **交付要求**：用于对过滤数据进行分词与序列化的脚本，以及你生成的数据集中的总 Token 数量。

---

### 模型训练与采样（Training & Generation）

完成数据集分词后，我们就可以在其上训练模型了。我们将在生成的数据上训练一个约 **430M 参数**、GPT-2 small 形态的语言模型，并定期在 C4 100 domains 数据集上测量验证集性能。本次训练使用 8 张 B200 GPU、数据并行（Data Parallelism）、单卡批大小（Batch Size）128，共训练 16,384 个优化步（Optimization Steps）。在上下文长度（Context Length）为 512 的设定下，训练期间采样的总 Token 数约为 $2^{33} \approx 8.6\text{B}$。采用该配置的官方训练大约在 2 小时内完成。

使用位于 `scripts/train.py` 的训练脚本启动训练<sup><a href="#fn-7">7</a></sup>。你可以在 `cs336_basics/train_config.py` 中查看训练所使用的全部超参数。通过 `--train-bin` 参数传入分词后的训练数据路径：

```bash
uv run modal run scripts/train.py --train-bin /root/data/your_data.bin
```

再次重申，本次作业的目标是通过优化数据来最小化验证集损失，而不是通过修改模型架构或优化流程来降低损失，因此**切勿修改训练流程或训练脚本**。

训练完成后，你可以使用以下命令从保存的模型检查点中采样生成文本：

```bash
uv run modal run scripts/generate_with_gpt2_tok.py --model-path /root/data/output/your_data
```

#### Problem (`train_model`): 训练模型（8 分）

在你分词后的数据集上训练语言模型（GPT-2 small 形态，约 430M 参数），并定期在 C4 100 domains 上测量验证集损失（Validation Loss）。你的模型所达到的最佳验证集损失是多少？

- **交付要求**：记录到的最佳验证集损失、对应的学习曲线（Learning Curve），以及你所采取数据处理方案的完整说明。

---

## 5. 参考文献（Bibliography）

- **[1]** L. Soldaini et al., “Dolma: An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research,” *arXiv preprint arXiv:2402.00159*, 2024.
- **[2]** J. W. Rae et al., “Scaling language models: Methods, analysis & insights from training gopher,” *arXiv preprint arXiv:2112.11446*, 2021.
- **[3]** L. Page, S. Brin, R. Motwani, and T. Winograd, “The pagerank citation ranking: Bring order to the web,” in *Proc. of the 7th International World Wide Web Conf*, 1998.
- **[4]** A. Radford et al., “Language models are unsupervised multitask learners,” *OpenAI blog*, vol. 1, no. 8, p. 9, 2019.
- **[5]** H. Touvron et al., “LLaMA: Open and Efficient Foundation Language Models.” 2023.
- **[6]** J. Leskovec, A. Rajaraman, and J. D. Ullman, *Mining of Massive Datasets*, 2nd ed. USA: Cambridge University Press, 2014.
- **[7]** G. Penedo et al., “The RefinedWeb Dataset for Falcon LLM: Outperforming Curated Corpora with Web Data, and Web Data Only.” 2023.
- **[8]** I. Magnusson et al., “Paloma: A Benchmark for Evaluating Language Model Fit.” 2023.
- **[9]** C. Raffel et al., “Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer,” *Journal of Machine Learning Research*, vol. 21, no. 140, pp. 1–67, 2020, [Online]. Available: `http://jmlr.org/papers/v21/20-074.html`

---

## 附录：仓库接口、环境命令与锁定训练配置速查

以下信息整理自上游仓库 `stanford-cs336/assignment4-data` 中的 `README.md`、`tests/adapters.py` 与 `cs336_basics/train_config.py`，供实现与联调时核对。

### A. 测试适配器签名总览（`tests/adapters.py`）

| 适配器函数签名 | 对应问题 | 单元测试命令 |
| :--- | :--- | :--- |
| `run_extract_text_from_html_bytes(html_bytes: bytes) -> str \| None` | `extract_text` | `uv run pytest -k test_extract_text_from_html_bytes` |
| `run_identify_language(text: str) -> tuple[Any, float]` | `language_identification` | `uv run pytest -k test_identify_language` |
| `run_mask_emails(text: str) -> tuple[str, int]` | `mask_pii` (a) | `uv run pytest -k test_mask_emails` |
| `run_mask_phone_numbers(text: str) -> tuple[str, int]` | `mask_pii` (b) | `uv run pytest -k test_mask_phones` |
| `run_mask_ips(text: str) -> tuple[str, int]` | `mask_pii` (c) | `uv run pytest -k test_mask_ips` |
| `run_classify_nsfw(text: str) -> tuple[Any, float]` | `harmful_content` (a) | `uv run pytest -k test_classify_nsfw` |
| `run_classify_toxic_speech(text: str) -> tuple[Any, float]` | `harmful_content` (b) | `uv run pytest -k test_classify_toxic_speech` |
| `run_classify_quality(text: str) -> tuple[Any, float]` | `quality_classifier` | `uv run pytest -k test_classify_quality` |
| `run_gopher_quality_filter(text: str) -> bool` | `gopher_quality_filters` | `uv run pytest -k test_gopher` |
| `run_exact_line_deduplication(input_files: list[os.PathLike], output_directory: os.PathLike)` | `exact_deduplication` | `uv run pytest -k test_exact_line_deduplication` |
| `run_minhash_deduplication(input_files, num_hashes, num_bands, ngrams, jaccard_threshold, output_directory)` | `minhash_deduplication` | `uv run pytest -k test_minhash_deduplication` |

### B. 锁定模型与训练超参数（`cs336_basics/train_config.py`）

| 配置项 | 参数名 | 锁定值 |
| :--- | :--- | :--- |
| **模型架构** (`ModelConfig`) | `vocab_size` / `context_length` | `50257` / `512` |
| | `d_model` / `d_ff` | `1024` / `3072` |
| | `num_layers` / `num_heads` | `24` / `16` |
| | `rope_theta` | `10000.0` |
| **训练参数** (`TrainingConfig`) | `dtype` / `compile` / `seed` | `"bfloat16"` / `True` / `0` |
| | `train_batch_size` / `eval_batch_size` | `128` / `128`（每卡） |
| | `train_steps` / `gradient_accumulation_steps` | `16_384` / `1` |
| | `lr` / `warmup_ratio` / `weight_decay` | `6e-4` / `0.03` / `0.1` |
| | `adam_beta1` / `adam_beta2` / `adam_eps` | `0.9` / `0.98` / `1e-9` |
| | `max_grad_norm` | `1.0` |
| | `eval_interval` / `eval_iterations` / `log_interval` | `2_000` / `1_000` / `20` |

### C. 常用环境与提交命令（`README.md`）

```bash
# 查看 Modal 共享数据目录（课程内学生）
uv run modal shell ./scripts/download_data.py::main --cmd "ls -l /shared-data"

# 仅下载离线单元测试所需数据
uv run scripts/download_data.py --offline-only

# 在 Modal 上下载全量数据（非校内用户需先实现 cs336_data/wet_files.py 中的 is_english）
uv run modal run scripts/download_data.py

# 安装依赖、运行全部测试并生成提交压缩包
./test_and_make_submission.sh
```

---

### 原文脚注（Footnotes）

1. <a id="fn-1"></a>Common Crawl 官网：`https://commoncrawl.org/`
2. <a id="fn-2"></a>Resiliparse 稳定版文档：`https://resiliparse.chatnoir.eu/en/stable/index.html`
3. <a id="fn-3"></a>Google The Current 关于毒性言论的定义：`https://current.withgoogle.com/the-current/toxicity/`
4. <a id="fn-4"></a>Jigsaw Toxic Comment Classification Challenge：`https://paperswithcode.com/dataset/toxic-comment-classification-challenge`
5. <a id="fn-5"></a>关于 LSH 与 MinHash 的更深入论述，请参阅 J. Leskovec、A. Rajaraman 与 J. D. Ullman [6] 的第 3 章，在线版本位于 `infolab.stanford.edu/~ullman/mmds/ch3n.pdf`。
6. <a id="fn-6"></a>这 $k$ 个不同的哈希函数可以来自同一个哈希函数族，只需采用不同的随机种子（Seeds）。例如，MurmurHash3 是一个哈希函数族，指定某个特定种子即可实例化该族中的一个具体哈希函数。
7. <a id="fn-7"></a>训练脚本地址：`https://github.com/stanford-cs336/assignment4-data/blob/master/scripts/train.py`
