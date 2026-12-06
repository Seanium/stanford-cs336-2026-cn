**CS336 Assignment 1 (basics): Building a Transformer LM** · Version 26.0.3 · CS336 Staff · Spring 2026

---

## 1. 作业概述（Assignment Overview）

在本作业中，你将从零构建训练标准 Transformer 语言模型（Language Model，LM）所需的全部组件，并实际训练若干模型。

### 需要实现的组件

1. **字节对编码**（Byte-Pair Encoding，BPE）分词器（第 2 节）
2. **Transformer 语言模型**（Transformer LM，第 3 节）
3. **交叉熵损失函数与 AdamW 优化器**（第 4 节）
4. **训练循环**（Training Loop），支持模型与优化器状态的序列化与加载（第 5 节）

### 需要运行的实验

1. 在 TinyStories 数据集上训练 BPE 分词器。
2. 使用训练好的分词器对数据集进行编码，将其转换为整数 ID 序列。
3. 在 TinyStories 数据集上训练 Transformer 语言模型。
4. 使用训练好的 Transformer 语言模型生成文本样本并评估困惑度（Perplexity）。
5. 在 OpenWebText 数据集上训练模型，并将所取得的困惑度结果提交至排行榜（Leaderboard）。

### 允许使用的库与原语

我们希望你从零构建每一个组件。具体而言，除以下三类定义外，你**不得**使用 `torch.nn`、`torch.nn.functional` 或 `torch.optim` 中的任何定义：

- `torch.nn.Parameter`
- `torch.nn` 中的容器类（例如 `Module`、`ModuleList`、`Sequential` 等）<d-footnote>完整列表见 [pytorch.org/docs/stable/nn.html#containers](https://pytorch.org/docs/stable/nn.html#containers)。</d-footnote>
- `torch.optim.Optimizer` 基类

你可以使用 PyTorch 中的任何其他定义。如果你希望使用某个函数或类但不确定是否允许，请在 Slack 上随时提问。拿不准时，请判断使用该接口是否违背本作业“从零实现”（from-scratch）的核心宗旨。

### 关于 AI 工具的声明（Statement on AI tools）

AI 能够完全自主地解决本作业的许多部分，但这会让你难以深入参与并真正掌握课程内容。

允许使用 AI 工具回答高层次的概念性问题，或提供底层编程文档（如函数签名和库 API）。但是，**禁止**使用 AI 工具实现任何作业中的任何代码部分。这一限制同时涵盖编程智能体（例如 Cursor Agents、Codex、Claude Code）以及 AI 自动补全（例如 Cursor Tab、GitHub Copilot）。使用 AI 智能体时，请务必确保其加载仓库提供的 `AGENTS.md` 文件；使用聊天机器人时，也应附上对应的提示词（Prompt）。

我们强烈建议在完成作业期间关闭 IDE 中的 AI 自动补全功能（如 Cursor Tab、GitHub Copilot），不过非 AI 自动补全（如函数名补全）完全没有问题。往届学生普遍反馈，关闭 AI 自动补全有助于更深入地钻研课程材料。完整的 AI 政策请参阅课程官方文档。

### 代码仓库结构

本作业代码与本文档均托管于 GitHub：

`github.com/stanford-cs336/assignment1-basics`

请通过 `git clone` 克隆该仓库。若后续有更新，课程组会发出通知，届时运行 `git pull` 即可同步最新版本。

1. `cs336_basics/*`：你的代码编写目录。请注意该目录下没有预设核心实现代码——你可以按自己的设计从零构建一切。
2. `adapters.py`：规定了你的代码必须提供的一组功能接口。针对每一项功能（例如缩放点积注意力），只需在对应适配器（例如 `run_scaled_dot_product_attention`）中调用你自己的实现即可。**注意**：对 `adapters.py` 的修改不应包含任何实质性逻辑，它仅作为胶水代码存在。
3. `test_*.py`：包含你必须通过的全部单元测试（例如 `test_scaled_dot_product_attention`），这些测试会调用 `adapters.py` 中定义的钩子函数。**切勿修改测试文件**。

### 提交方式

提交时，请运行 `make_submission.sh` 构建提交压缩包。如果你在仓库目录中存放了大型数据文件或检查点（Checkpoint）且不希望将其打包进提交文件，请务必将这些额外文件添加到脚本的排除列表中。

你需要向 Gradescope 提交以下文件：

- `writeup.pdf`：回答全部书面问题，请进行规范排版。
- `code.zip`：包含你编写的所有代码。

如需提交至排行榜，请向以下仓库发起 Pull Request（PR）：

`github.com/stanford-cs336/assignment1-basics-leaderboard`

详细提交步骤请参阅排行榜仓库中的 `README.md`。

### 数据集获取方式

本作业将使用两个预处理好的数据集：TinyStories [R. Eldan et al., 2023] 与 OpenWebText [A. Gokaslan et al., 2019]。两个数据集均为单个大型纯文本文件。

- 如果你是选修本课程的在校学生，可在计算指南（compute guide）中查看数据集下载说明。
- 如果你是自学者，可使用仓库 `README.md` 中的命令下载这些文件。

<div class="callout" markdown="1">

**低资源设备提示：初识（Low-Resource Tip: Init）**

在整门课程的作业讲义中，我们都会为 GPU 资源有限甚至没有独立 GPU 的学习者提供建议。例如，我们有时会建议缩小数据集或模型规模，或说明如何在 Mac 集成 GPU 或 CPU 上运行训练代码。这些“低资源设备提示”将放置在提示框中。即使你是拥有课程计算集群使用权的斯坦福在校生，这些技巧也能帮你更快迭代、节省时间，建议全部阅读。

</div>

<div class="callout" markdown="1">

**低资源设备提示：在 Apple Silicon 或 CPU 上完成 Assignment 1**

使用课程组参考实现，我们在配备 36 GB 内存的 Apple M4 Max 芯片上训练一个能够生成相当流利文本的语言模型，在 Metal GPU（MPS）上耗时不到 5 分钟，使用 CPU 也仅需约 30 分钟。如果这些术语对你来说还比较陌生，不必担心——只要你有一台配置较新的笔记本电脑，并且代码实现正确高效，就能训练出一个能够生成简单儿童故事、语句基本通顺的小型语言模型。

本文档后续章节将具体说明在 CPU 或 MPS 上需要调整哪些配置。

</div>

---

## 2. 字节对编码（BPE）分词器（Byte-Pair Encoding Tokenizer）

在作业的第一部分，我们将训练并实现一个字节级字节对编码（byte-level BPE）分词器 [R. Sennrich et al., 2016; C. Wang et al., 2019]。具体来说，我们将任意（Unicode）字符串表示为字节序列，并在该字节序列上训练 BPE 分词器。随后，我们将使用该分词器把文本（字符串）编码为 Token（整数序列），用于语言模型训练。

### 2.1 Unicode 标准（The Unicode Standard）

Unicode 是一种将字符映射到整数码点（code point）的文本编码标准。截至 Unicode 17.0（2025 年 9 月发布），该标准共定义了涵盖 172 种文字系统的 159,801 个字符。例如，字符 `"s"` 的码点为 `115`（通常记为 `U+0073`，其中 `U+` 为约定前缀，`0073` 是 115 的十六进制表示），字符 `"牛"` 的码点为 `29275`。在 Python 中，可以使用 `ord()` 函数将单个 Unicode 字符转换为整数码点，`chr()` 函数则将整数 Unicode 码点转换为对应字符的字符串：

```python
>>> ord('牛')
29275
>>> chr(29275)
'牛'
```

#### 题目（`unicode1`）：理解 Unicode（1 分）

- **(a)** `chr(0)` 返回什么 Unicode 字符？
  - **交付物**：一句话回答。
- **(b)** 该字符的字符串表示（`__repr__()`）与其打印输出表示有何区别？
  - **交付物**：一句话回答。
- **(c)** 当该字符出现在文本中时会发生什么？建议在 Python 解释器中尝试以下操作，看看是否符合你的预期：

```python
>>> chr(0)
>>> print(chr(0))
>>> "this is a test" + chr(0) + "string"
>>> print("this is a test" + chr(0) + "string")
```

  - **交付物**：一句话回答。

### 2.2 Unicode 编码方式（Unicode Encodings）

虽然 Unicode 标准定义了字符到码点（整数）的映射，但直接在 Unicode 码点上训练分词器并不切实际：词表规模会极其庞大（约 15 万项）且高度稀疏（大量字符极为罕见）。因此，我们改用 **Unicode 编码**（Unicode encoding），将 Unicode 字符转换为字节序列。Unicode 标准本身定义了三种编码：UTF-8、UTF-16 和 UTF-32，其中 UTF-8 是互联网的主导编码（覆盖超过 98% 的网页）。

在 Python 中，可以使用 `encode()` 函数将 Unicode 字符串编码为 UTF-8；要访问 Python `bytes` 对象底层的字节值，可以对其进行迭代（例如调用 `list()`）；最后，可以使用 `decode()` 函数将 UTF-8 字节串解码回 Unicode 字符串：

```python
>>> test_string = "hello! こんにちは!"
>>> utf8_encoded = test_string.encode("utf-8")
>>> print(utf8_encoded)
b'hello! \xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf!'
>>> print(type(utf8_encoded))
<class 'bytes'>
>>> # 获取编码后字符串的字节值（0 到 255 之间的整数）。
>>> list(utf8_encoded)
[104, 101, 108, 108, 111, 33, 32, 227, 129, 147, 227, 130, 147, 227, 129, 171, 227, 129, 161, 227, 129, 175, 33]
>>> # 一个字节不一定对应一个 Unicode 字符！
>>> print(len(test_string))
13
>>> print(len(utf8_encoded))
23
>>> print(utf8_encoded.decode("utf-8"))
hello! こんにちは!
```

通过将 Unicode 码点转换为字节序列（例如使用 UTF-8 编码），我们本质上是把码点序列（拥有 159,801 个有效值的 21 位整数）变换为字节值序列（取值范围为 0 到 255 的整数）。长度为 256 的字节词表要容易处理得多。使用字节级分词时，我们完全不必担心未登录词（out-of-vocabulary，OOV）问题，因为任何输入文本都可以表示为 0 到 255 的整数序列。

#### 题目（`unicode2`）：Unicode 编码（3 分）

- **(a)** 为什么更倾向于在 UTF-8 编码的字节上训练分词器，而不是 UTF-16 或 UTF-32？对比这些编码在不同输入字符串上的输出结果会很有帮助。
  - **交付物**：一至两句话回答。
- **(b)** 考虑下面这个（错误的）函数，其意图是将 UTF-8 字节串解码为 Unicode 字符串。该函数为何错误？请给出一个会导致错误结果的输入字节串示例。

```python
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])

>>> decode_utf8_bytes_to_str_wrong("hello".encode("utf-8"))
'hello'
```

  - **交付物**：一个使 `decode_utf8_bytes_to_str_wrong` 产生错误结果的输入字节串示例，以及一句关于该函数为何错误的解释。
- **(c)** 给出一个无法解码为任何 Unicode 字符的双字节序列。
  - **交付物**：一个示例，附带一句话解释。

### 2.3 子词分词（Subword Tokenization）

尽管字节级分词能够缓解词级分词器面临的未登录词问题，但直接将文本切分为字节会产生极长的输入序列。这会拖慢模型训练速度：一个包含 10 个单词的句子在词级语言模型中可能只有 10 个 Token，但在字符级模型中可能长达 50 个甚至更多 Token（取决于单词长度）。处理这些更长的序列会使模型每一步所需的计算量大幅上升。此外，在字节序列上进行语言建模也更困难，因为更长的输入序列在数据中引入了更远距离的长程依赖。

**子词分词**（Subword Tokenization）是词级分词器与字节级分词器之间的折中方案。字节级分词器的词表有 256 个条目（字节值 0 到 255），而子词分词器通过适当增大词表规模来换取对输入字节序列更高的压缩率。例如，如果字节序列 `b'the'` 在原始训练文本中频繁出现，为其在词表中分配一个独立条目就能将原本 3 个 Token 的序列压缩为单个 Token。

如何挑选需要加入词表的子词单元？R. Sennrich et al. [3] 提出使用**字节对编码**（Byte-Pair Encoding，BPE；P. Gage [5]）——一种数据压缩算法，它迭代地将出现频次最高的一对相邻字节替换（“合并”，merge）为一个全新的未使用索引。该算法通过向词表中不断添加子词 Token 来最大化输入序列的压缩效果：只要某个词在输入文本中出现得足够频繁，它最终就会被表示为单个子词单元。

词表通过 BPE 构建的子词分词器通常称为 **BPE 分词器**。在本作业中，我们将实现一个字节级 BPE 分词器，其词表条目为单个字节或合并后的字节序列，从而兼顾无未登录词问题与可控的输入序列长度。构建 BPE 分词器词表的过程通常称为“训练”BPE 分词器。

### 2.4 BPE 分词器训练（BPE Tokenizer Training）

BPE 分词器的训练过程包含三个核心步骤：

#### 1. 词表初始化（Vocabulary initialization）

分词器词表是从字节串 Token 到整数 ID 的一对一映射。由于我们要训练字节级 BPE 分词器，初始词表就是所有单字节的集合。因为共有 256 种可能的字节值，所以初始词表大小为 256。

#### 2. 预分词（Pre-tokenization）

有了初始词表后，原则上你可以直接统计文本中相邻字节共现的频次，并从频次最高的字节对开始合并。然而这种做法的计算代价非常高，因为每次合并都需要重新完整扫描一遍整个语料库。此外，跨语料直接合并字节还可能产生仅在标点上有所差异的 Token（例如 `dog!` 与 `dog.`）。尽管这类词语义高度相似（仅相差标点符号），却会被分配到完全不同的 Token ID。

为避免这一问题，我们对语料库执行**预分词**（Pre-tokenization）。你可以将其视为对语料的一次粗粒度切分，用来辅助统计相邻字符对的出现频次。例如，单词 `'text'` 可能作为一个预分词单元（pre-token）出现了 10 次；此时在统计字符 `'t'` 和 `'e'` 相邻出现的次数时，我们只需看到 `'text'` 中 `'t'` 与 `'e'` 相邻，就直接把该对的计数加上 10，而无需重新遍历语料。由于我们在训练字节级 BPE 模型，每个预分词单元都表示为 UTF-8 字节序列。

R. Sennrich et al. [3] 的原始 BPE 实现仅按空格切分进行预分词（即 `s.split(" ")`）。这种方法在基于 SentencePiece 的分词器中仍然可见（例如 Llama 1 和 Llama 2 的分词器）。

现代分词器大多采用基于正则表达式的预分词器，这一做法源于 GPT-2 [A. Radford et al., 2019]。我们将使用原始正则表达式的一个更整洁的版本，取自 `github.com/openai/tiktoken/pull/234/files`：

```python
>>> PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

交互式地用这个预分词器切分一些文本，有助于直观理解其行为：

```python
>>> # 需要安装 `regex` 包
>>> import regex as re
>>> re.findall(PAT, "some text that i'll pre-tokenize")
['some', ' text', ' that', ' i', "'ll", ' pre', '-', 'tokenize']
```

不过，在实际编写代码时，应使用 `re.finditer` 而非 `re.findall`，避免在构建预分词单元到频次的映射表时将全部预分词结果一次性缓存在内存中。

#### 3. 计算 BPE 合并（Compute BPE merges）

将输入文本切分为预分词单元，并将每个预分词单元表示为 UTF-8 字节序列之后，就可以计算 BPE 合并规则（即训练 BPE 分词器）。从高层来看，BPE 算法迭代地统计每一对相邻字节的频次，找出频次最高的字节对 `("A", "B")`，并将该最高频对的所有出现位置合并（替换为新 Token `"AB"`）。新合并得到的 Token 会被加入词表；因此，BPE 训练完成后的最终词表大小等于初始词表大小（本例中为 256）加上训练期间执行的 BPE 合并操作次数。出于训练效率的考虑，我们不统计跨越预分词边界的字节对。<d-footnote>请注意，R. Sennrich et al. [3] 的原始 BPE 公式要求加入一个词尾标记（end-of-word token）。在训练字节级 BPE 模型时我们不添加词尾标记，因为所有字节（包括空白符和标点符号）都已包含在模型词表中。由于空格和标点已被显式表示，学到的 BPE 合并规则自然会反映词边界。</d-footnote>

在计算合并时，若存在多个字节对频次并列最高，则**确定性地选择字典序更大（lexicographically greater）的字节对**来打破平局。例如，若字节对 `("A", "B")`、`("A", "C")`、`("B", "ZZ")` 和 `("BA", "A")` 同为最高频，我们将合并 `("BA", "A")`：

```python
>>> max([("A", "B"), ("A", "C"), ("B", "ZZ"), ("BA", "A")])
('BA', 'A')
```

#### 特殊 Token（Special tokens）

通常，一些特定字符串（例如 `<|endoftext|>`）被用来编码元信息（例如文档之间的边界）。在编码文本时，往往希望将某些字符串视为**特殊 Token**（special tokens），绝不将其拆分为多个子 Token，即始终将其保留为单个 Token。例如，序列结束标记 `<|endoftext|>` 必须始终保持为单个 Token（单个整数 ID），这样我们在用语言模型生成文本时才能准确判断何时停止。这些特殊 Token 必须被加入词表中，使其拥有固定的 Token ID。

R. Sennrich et al. [3] 中的 Algorithm 1 给出了一个未优化的 BPE 分词器训练实现（基本遵循上述步骤）。作为热身练习，先实现并测试这一基础版本以检验理解会很有帮助。

#### 示例（`bpe_example`）：BPE 训练示例

以下是取自 R. Sennrich et al. [3] 的一个简化示例。假设语料库包含如下文本：

```text
low low low low low
lower lower widest widest widest
newest newest newest newest newest newest
```

且词表中包含一个特殊 Token `<|endoftext|>`。

- **词表**：用特殊 Token `<|endoftext|>` 和 256 个字节值初始化词表。
- **预分词**：为简化演示并将重点放在合并过程上，本例假设预分词仅按空白字符切分。预分词并计数后得到频次表：
  `{low: 5, lower: 2, widest: 3, newest: 6}`
  实际实现中将其表示为 `dict[tuple[bytes, ...], int]` 会非常方便，例如 `{(l, o, w): 5, ...}`。注意，在 Python 中即使是单个字节也是 `bytes` 对象——Python 中没有专门表示单个字节的 `byte` 类型，正如没有专门表示单个字符的 `char` 类型一样。
- **合并**：首先遍历每个相邻字节对，累加它们所在单词的频次，得到：
  `{lo: 7, ow: 7, we: 8, er: 2, wi: 3, id: 3, de: 3, es: 9, st: 9, ne: 6, ew: 6}`。
  字节对 `('e', 's')` 与 `('s', 't')` 并列第一（计数均为 9），按字典序取更大者 `('s', 't')`。合并后预分词表变为：
  `{(l, o, w): 5, (l, o, w, e, r): 2, (w, i, d, e, st): 3, (n, e, w, e, st): 6}`。
  第二轮中，`(e, st)` 成为最高频字节对（计数为 9），合并后变为：
  `{(l, o, w): 5, (l, o, w, e, r): 2, (w, i, d, est): 3, (n, e, w, est): 6}`。
  持续执行该过程，最终得到的完整合并序列为：
  `['s t', 'e st', 'o w', 'l ow', 'w est', 'n e', 'ne west', 'w i', 'wi d', 'wid est', 'low e', 'lowe r']`。
  如果只取前 6 次合并，合并序列为 `['s t', 'e st', 'o w', 'l ow', 'w est', 'n e']`，词表元素为：
  `[<|endoftext|>, [...256 BYTE CHARS], st, est, ow, low, west, ne]`。
  利用该词表与合并序列，单词 `newest` 将被分词为 `[ne, west]`。

### 2.5 BPE 分词器训练实验（Experimenting with BPE Tokenizer Training）

接下来我们将在 TinyStories 数据集上训练一个字节级 BPE 分词器。数据集查找与下载说明见第 1 节。在开始之前，建议先浏览一下 TinyStories 数据集，对其内容建立直观认识。

#### 并行化预分词（Parallelizing pre-tokenization）

你会发现预分词步骤是一大性能瓶颈。你可以利用 Python 内置的 `multiprocessing` 库并行化预分词代码以获得加速。具体而言，在并行实现预分词时，我们建议将语料库切分为若干块（chunk），并**确保每个块边界都落在特殊 Token 的起始位置**。你可以原封不动地使用以下链接中的起始代码来获取分块边界，然后将各块分发给多个工作进程并行处理：

`https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_basics/pretokenization_example.py`

这种分块方式始终是合法的，因为我们绝不希望跨越文档边界进行合并。在本作业范围内，你始终可以采用这种方式切分，无需担心收到一个不含 `<|endoftext|>` 的超大语料库这一极端边界情况。

#### 预分词前剥离特殊 Token（Removing special tokens before pre-tokenization）

在使用正则表达式（通过 `re.finditer`）运行预分词之前，应先从语料库（若采用并行实现，则从各个分块）中剥离所有特殊 Token。请务必**按特殊 Token 对文本进行切分**，防止跨特殊 Token 所分隔的文本发生合并。例如，若语料库（或分块）形如 `[Doc 1]<|endoftext|>[Doc 2]`，你应当按特殊 Token `<|endoftext|>` 将其切开，再分别对 `[Doc 1]` 和 `[Doc 2]` 执行预分词，从而避免跨文档边界合并。换言之，特殊 Token 在训练期间充当硬切分边界，但其本身不应计入合并频次统计。这一步可以通过 `re.split` 配合 `"|".join(special_tokens)` 作为分隔符实现（注意务必使用 `re.escape`，因为特殊 Token 中可能包含 `|` 等正则元字符）。测试 `test_train_bpe_special_tokens` 会专门检验这一点。

#### 优化合并步骤（Optimizing the merging step）

上面简化示例中的朴素 BPE 训练实现之所以较慢，是因为每次合并都要重新遍历所有字节对来查找最高频对。实际上，每次合并之后，只有与被合并字节对**发生重叠的字节对计数**才会发生变化。因此，可以通过为所有字节对计数建立索引并在每次合并后增量更新这些计数来大幅提速，而无需在每一步重新遍历所有字节对统计频次。尽管在 Python 中 BPE 训练的合并阶段无法直接并行化，这种缓存增量更新机制仍能带来显著的加速效果。

<div class="callout" markdown="1">

**低资源设备提示：性能剖析（Low-Resource Tip: Profiling）**

建议使用 `cProfile` 或 `py-spy` 等性能剖析工具定位代码实现中的真实瓶颈，并有针对性地优化这些热点部分。

</div>

<div class="callout" markdown="1">

**低资源设备提示：“降尺度调试”（Low-Resource Tip: "Downscaling"）**

不要一开始就直接把分词器跑在完整的 TinyStories 数据集上，建议先在数据的一小部分子集——即“调试数据集”（debug dataset）——上进行训练。例如，可以先在 TinyStories 验证集上训练分词器（仅含 22K 篇文档，而训练集有 2.12M 篇文档）。

这体现了一项通用的开发加速策略：尽可能先降尺度（如使用更小的数据集、更小的模型规模等）。选择调试数据集规模或超参数配置时需要权衡：调试集既要大到能暴露出与完整配置相同的性能瓶颈（从而使你的优化能够有效迁移），又不能大到每次运行都耗时过久。

</div>

#### 题目（`train_bpe`）：BPE 分词器训练（15 分）

- **交付物**：编写一个函数，给定输入文本文件路径，训练一个（字节级）BPE 分词器。你的 BPE 训练函数应至少支持以下输入参数：
  - **输入**：
    - `input_path: str`：BPE 分词器训练数据文本文件的路径。
    - `vocab_size: int`：正整数，定义最终词表的最大容量（包含初始字节词表、合并产生的新词表项以及全部特殊 Token）。
    - `special_tokens: list[str]`：要加入词表的特殊字符串列表。训练时将其视为阻止跨边界合并的硬分隔符，但不要将其纳入合并频次统计。
  - **输出**：
    - `vocab: dict[int, bytes]`：分词器词表，从 `int`（词表中的 Token ID）映射到 `bytes`（Token 字节序列）。
    - `merges: list[tuple[bytes, bytes]]`：训练产生的 BPE 合并列表。每个列表项是一个二元组 `(<token1>, <token2>)`，表示将 `<token1>` 与 `<token2>` 合并；列表必须严格按创建顺序排列。

要使用课程提供的测试集验证你的 BPE 训练函数，请先实现测试适配器 `[adapters.run_train_bpe]`，然后运行 `uv run pytest tests/test_train_bpe.py`，你的实现应能通过所有测试。

**可选进阶**（可能耗时较多）：你可以使用系统级编程语言实现训练方法的关键部分，例如 C++（可考虑 `cppyy` 或 `nanobind`）或 Rust（使用 `PyO3`）。若选择这样做，请注意区分哪些操作会触发内存拷贝、哪些可直接读取 Python 内存，并确保留下编译说明，或使其仅通过 `pyproject.toml` 即可完成构建。另请注意，GPT-2 正则表达式在大多数正则引擎中支持不佳，即便支持也往往速度过慢。经验证 Oniguruma 速度尚可且支持负向先行断言（negative lookahead），但 Python 的 `regex` 包速度甚至更快。

#### 题目（`train_bpe_tinystories`）：在 TinyStories 上训练 BPE（2 分）

- **(a)** 在 TinyStories 数据集上训练字节级 BPE 分词器，最大词表大小设为 `10,000`。务必将 TinyStories 的特殊 Token `<|endoftext|>` 加入词表。将生成的词表与合并列表序列化保存到磁盘以便后续检查。训练消耗了多少时间与内存？词表中最长的 Token 是什么？它合理吗？
  - **资源限制**：$\le 30$ 分钟（无 GPU），$\le 30\text{ GB}$ 内存。
  - **提示**：在预分词阶段使用多进程并行，并利用以下两点事实，你应当能够将 BPE 训练时间压缩到 2 分钟以内：
    1. `<|endoftext|>` Token 用于分隔数据文件中的文档；
    2. `<|endoftext|>` Token 在应用 BPE 合并之前作为特殊情况单独处理。
  - **交付物**：一至两句话回答。
- **(b)** 对你的代码进行性能剖析（Profile）。分词器训练过程中哪一部分耗时最多？
  - **交付物**：一至两句话回答。

接下来，我们尝试在 OpenWebText 数据集上训练字节级 BPE 分词器。与之前一样，建议先查看数据集样本，以更好地了解其中的文本分布。

#### 题目（`train_bpe_expts_owt`）：在 OpenWebText 上训练 BPE（2 分）

- **(a)** 在 OpenWebText 数据集上训练字节级 BPE 分词器，最大词表大小设为 `32,000`。将生成的词表与合并列表序列化保存到磁盘以便进一步检查。词表中最长的 Token 是什么？它合理吗？
  - **资源限制**：$\le 12$ 小时（无 GPU），$\le 100\text{ GB}$ 内存。
  - **交付物**：一至两句话回答。
- **(b)** 对比分析在 TinyStories 与 OpenWebText 上分别训练得到的两个分词器。
  - **交付物**：一至两句话回答。

### 2.6 BPE 分词器：编码与解码（Encoding and Decoding）

在上一节中，我们实现了在输入文本上训练 BPE 分词器以获取词表和合并列表的函数。现在，我们将实现一个完整的 BPE 分词器类，能够加载给定的词表与合并列表，并用它们在文本与 Token ID 之间进行双向编码与解码。

#### 2.6.1 文本编码（Encoding text）

BPE 编码文本的过程与训练 BPE 词表的过程高度对称，包含以下两个主要步骤：

- **步骤 1：预分词（Pre-tokenize）**。首先对输入序列执行预分词，并将每个预分词单元表示为 UTF-8 字节序列，与 BPE 训练时完全一致。我们将在每个预分词单元内部把字节合并为词表元素，各预分词单元独立处理（不跨越预分词边界合并）。
- **步骤 2：应用合并规则（Apply the merges）**。随后取出 BPE 训练期间生成的合并序列，严格按照其**创建顺序**应用到各个预分词单元上。

#### 示例（`bpe_encoding`）：BPE 编码示例

假设输入字符串为 `'the cat ate'`，词表为：
`{0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't', 6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'}`，
学到的合并规则为：
`[(b't', b'h'), (b' ', b'c'), (b' ', b'a'), (b'th', b'e'), (b' a', b't')]`。

首先，预分词器将字符串切分为 `['the', ' cat', ' ate']`。然后逐个对每个预分词单元应用 BPE 合并：

1. 第一个预分词单元 `'the'` 初始表示为 `[b't', b'h', b'e']`。查合并表，第一个可应用的合并为 `(b't', b'h')`，将其变换为 `[b'th', b'e']`。再次查合并表，下一个可应用的合并为 `(b'th', b'e')`，将其变换为 `[b'the']`。最后检查合并表，不再有适用的合并（整个预分词单元已合并为单个 Token），因此合并结束，对应的整数 ID 序列为 `[9]`。
2. 对剩余预分词单元重复该过程：`' cat'` 经 BPE 合并后变为 `[b' c', b'a', b't']`，对应整数序列 `[7, 1, 5]`；最后一个预分词单元 `' ate'` 经 BPE 合并后变为 `[b' at', b'e']`，对应整数序列 `[10, 3]`。

因此，输入字符串的最终编码结果为 `[9, 7, 1, 5, 10, 3]`。

- **特殊 Token**：你的分词器在编码文本时必须正确处理用户在构造分词器时提供的特殊 Token。
- **内存考量**：假设我们要对一个大到无法一次性装入内存的文本文件进行分词。为了高效处理此类大文件（或任意数据流），需要将其切分为可管理的数据块并逐块处理，使内存复杂度保持为常数级而非随文本大小线性增长。在此过程中，必须确保**没有任何 Token 跨越分块边界**，否则得到的分词结果将与把整段文本一次性读入内存进行朴素分词的结果不一致。

#### 2.6.2 文本解码（Decoding text）

要将整数 Token ID 序列解码回原始文本，只需查词表获取每个 ID 对应的字节序列，将它们拼接在一起，再把拼接后的字节解码为 Unicode 字符串即可。需要注意的是，输入的 ID 序列并不保证一定能映射到合法的 Unicode 字符串（因为用户可能传入任意整数 ID 序列）。当输入 Token ID 无法构成合法的 Unicode 字符串时，应当使用官方 Unicode 替换字符 `U+FFFD` 替换非法字节。<d-footnote>关于 Unicode 替换字符的更多信息见 [en.wikipedia.org/wiki/Specials_(Unicode_block)#Replacement_character](https://en.wikipedia.org/wiki/Specials_(Unicode_block)#Replacement_character)。</d-footnote> `bytes.decode` 的 `errors` 参数控制解码错误的处理方式，传入 `errors='replace'` 即可自动将非法字节替换为替换标记。

#### 题目（`tokenizer`）：实现分词器（15 分）

- **交付物**：实现一个 `Tokenizer` 类，接收词表和合并列表，实现文本到整数 ID 的编码以及整数 ID 到文本的解码。该分词器还应支持用户提供的特殊 Token（若词表中尚未包含则将其追加至词表）。推荐接口如下：
  - `def __init__(self, vocab, merges, special_tokens=None)`：根据给定词表、合并列表及（可选）特殊 Token 列表构造分词器。接受以下参数：
    - `vocab: dict[int, bytes]`
    - `merges: list[tuple[bytes, bytes]]`
    - `special_tokens: list[str] | None = None`
  - `def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None)`：类方法，从序列化保存的词表和合并列表文件（格式与你的 BPE 训练代码输出一致）以及（可选）特殊 Token 列表构造并返回 `Tokenizer` 实例。接受以下额外参数：
    - `vocab_filepath: str`
    - `merges_filepath: str`
    - `special_tokens: list[str] | None = None`
  - `def encode(self, text: str) -> list[int]`：将输入文本编码为 Token ID 序列。
  - `def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]`：给定字符串可迭代对象（例如 Python 文件句柄），返回一个惰性生成 Token ID 的生成器。这对于无法直接载入内存的大文件的内存高效分词至关重要。
  - `def decode(self, ids: list[int]) -> str`：将 Token ID 序列解码回文本。

要使用课程测试集验证你的 `Tokenizer`，请先实现测试适配器 `[adapters.get_tokenizer]`，然后运行 `uv run pytest tests/test_tokenizer.py`，你的实现应能通过所有测试。

### 2.7 分词器实验（Experiments）

#### 题目（`tokenizer_experiments`）：分词器实验（4 分）

- **(a)** 分别从 TinyStories 和 OpenWebText 中随机采样 10 篇文档。使用你此前训练好的 TinyStories 分词器（10K 词表）与 OpenWebText 分词器（32K 词表），将各自采样的文档编码为整数 ID。两个分词器的压缩率（`bytes/token`）分别是多少？
  - **交付物**：一至两句话回答。
- **(b)** 如果用 TinyStories 分词器去编码 OpenWebText 样本会发生什么？对比压缩率，并/或从定性角度描述现象。
  - **交付物**：一至两句话回答。
- **(c)** 估算你实现的分词器的吞吐量（例如以 `bytes/second` 为单位）。照此速度，对 Pile 数据集（825 GB 文本）完成分词需要多长时间？
  - **交付物**：一至两句话回答。
- **(d)** 使用你训练好的 TinyStories 和 OpenWebText 分词器，将各自的训练集与验证集（development dataset）编码为整数 Token ID 序列，后续将用于训练语言模型。我们建议将 Token ID 序列化保存为数据类型为 `uint16` 的 NumPy 数组。为什么 `uint16` 是一个合适的选择？
  - **交付物**：一至两句话回答。

---

## 3. Transformer 语言模型架构（Transformer Language Model Architecture）

语言模型接收一批整数 Token ID 序列作为输入（即形状为 `(batch_size, sequence_length)` 的 `torch.Tensor`），并返回词表上的（批量）归一化概率分布（即形状为 `(batch_size, sequence_length, vocab_size)` 的 PyTorch `Tensor`），其中每个位置输出的是该输入 Token 之后下一个词的预测分布。训练语言模型时，我们利用这些下一词预测分布计算真实下一词与预测下一词之间的交叉熵损失；推理生成文本时，我们取最后一个时间步（即序列末尾项）的下一词预测分布来生成下一个 Token（例如取概率最大的 Token 或从分布中采样），将生成的 Token 追加到输入序列末尾，然后重复该过程。

在本节中，你将从零搭建这一 Transformer 语言模型。我们先从高层架构讲起，再逐步拆解各个独立组件。

### 3.1 Transformer LM 总览

给定一段 Token ID 序列，Transformer 语言模型先通过输入嵌入层（input embedding）将 Token ID 转换为稠密向量，接着将嵌入后的 Token 依次送入 `num_layers` 个 Transformer 块（Transformer blocks），最后经过最终归一化层和一个可学习的线性投影（即“输出嵌入”或“LM head”）输出预测下一 Token 的未归一化对数几率（logits）。整体结构与单个预归一化 Transformer 块示意如下（对应原讲义图 1 与图 2）：

```text
[Figure 1: Transformer 语言模型总览]          [Figure 2: Pre-Norm Transformer 块]

  Outputs (Probabilities)                          Output (batch, seq_len, d_model)
            ▲                                                      ▲
         Softmax                                                 ( + ) ◄─────────┐
            ▲                                                      ▲             │
      Linear (LM Head)                                     Position-Wise         │
            ▲                                             Feed-Forward (SwiGLU)  │
          Norm (RMSNorm)                                           ▲             │
            ▲                                                   RMSNorm          │
  ┌───────────────────┐                                            ▲             │
  │ Transformer Block │ × num_layers                             ( + ) ◄─────┐   │
  └───────────────────┘                                            ▲         │   │
            ▲                                                Causal Multi-   │   │
     Token Embedding                                       Head Self-Attn    │   │
            ▲                                                 (with RoPE)    │   │
    Inputs (Token IDs)                                             ▲         │   │
                                                                RMSNorm      │   │
                                                                   ▲         │   │
                                                                   └─────────┴───┘
                                                           Input (batch, seq_len, d_model)
```

- **图 1（Figure 1）**：Transformer 语言模型整体架构示意图。
- **图 2（Figure 2）**：预归一化（Pre-Norm）Transformer 块结构示意图。

#### Token 嵌入层（Token Embeddings）

在第一步中，Transformer 将（批量）Token ID 序列嵌入为携带 Token 身份信息的向量序列（图 1 中的输入嵌入模块）。具体来说，给定形状为 `(batch_size, sequence_length)` 的整数张量，Token 嵌入层输出形状为 `(batch_size, sequence_length, d_model)` 的向量序列。

#### Pre-Norm Transformer 块（Pre-norm Transformer Block）

嵌入后的激活值会依次经过若干结构完全相同的神经网络层。一个标准的仅解码器（decoder-only）Transformer 语言模型由 `num_layers` 个相同结构的层（通常称为 Transformer “块”）堆叠而成。每个 Transformer 块接收形状为 `(batch_size, sequence_length, d_model)` 的输入，并返回相同形状 `(batch_size, sequence_length, d_model)` 的输出。每个块内部先通过自注意力机制跨序列聚合信息，再通过前馈网络对其进行非线性变换。

经过 `num_layers` 个 Transformer 块之后，需要将最终激活值转换为词表上的概率分布。我们将实现 **Pre-Norm** Transformer 块（详见第 3.4 节），该结构还要求在最后一个 Transformer 块之后额外施加一层层归一化（layer normalization），以确保最终输出的数值尺度合理。在这次归一化之后，我们使用一个标准的可学习线性变换将 Transformer 块的输出映射为下一 Token 的预测 logits（参见 A. Radford et al. [7] 公式 2）。

### 3.2 附注：批处理、Einsum 与高效计算（Remark: Batching, Einsum and Efficient Computation）

在 Transformer 的整个计算过程中，我们反复需要对大量类批次（batch-like）输入执行完全相同的运算。典型场景包括：

- **批次中的样本（Elements of a batch）**：对批次里的每个样本执行相同的 Transformer 前向计算。
- **序列长度（Sequence length）**：诸如 RMSNorm 和前馈网络等“逐位置”（position-wise）操作，对序列中的每个位置执行完全一致的计算。
- **注意力头（Attention heads）**：在“多头”注意力（multi-headed attention）操作中，注意力计算在多个注意力头之间以批处理方式并行执行。

拥有一种既能充分利用 GPU、又清晰易读的表达方式来完成这类操作极为有益。许多 PyTorch 算子都支持在张量头部传入额外的类批次维度，并高效地沿这些维度重复或广播运算。例如，假设我们要执行一个逐位置的批量线性运算：数据张量 $D$ 的形状为 `(batch_size, sequence_length, d_model)`，希望将其与形状为 `(d_model, d_model)` 的矩阵 $A$ 做批量向量-矩阵乘法。此时直接写 `D @ A` 就会触发 PyTorch 高效的批量矩阵乘法原语，自动沿 `(batch_size, sequence_length)` 维度批处理。

正因如此，在编写函数时假设输入可能带有任意数量的前导类批次维度，并将这些维度始终置于 PyTorch 张量形状的最前方，是一种极好的工程习惯。为了将张量整理成适合此类批处理的布局，传统写法往往需要连用多次 `view`、`reshape` 和 `transpose`，不仅繁琐，而且会让代码的真实意图与张量形状变得难以阅读。

更优雅的替代方案是使用爱因斯坦求和记号（einsum notation）：既可以用 `torch.einsum`，更推荐使用与框架无关的库 `einops` 或 `einx`。其中的两大核心算子是 `einsum`（可对任意维度的输入张量执行张量缩并）和 `rearrange`（可对任意维度进行重排、拼接和拆分）。事实上，机器学习中几乎所有计算都是“维度重排 + 张量缩并 + 偶发（通常是逐点）的非线性函数”的组合。因此，采用 einsum 记号会让代码更易读也更灵活。

我们强烈建议在本课程中学习并使用 einsum 记号。此前未接触过 einsum 的同学应使用 `einops`（参见其官方文档）；已经熟悉 `einops` 的同学可以进一步学习更通用的 `einx`。<d-footnote>值得注意的是，虽然 `einops` 已经过大量实战检验、支持完善，但 `einx` 尚未经过同等强度的工程锤炼。如果你在使用 `einx` 时遇到限制或 Bug，完全可以回退到 `einops` 配合常规 PyTorch 代码。</d-footnote> 课程提供的环境中已经预装了这两个包。

下面给出若干 einsum 用法示例，作为 `einops` 官方文档的补充（建议先阅读官方文档）。

#### 示例（`einstein_example1`）：使用 `einops.einsum` 实现批量矩阵乘法

```python
import torch
from einops import rearrange, einsum

## Basic implementation
Y = D @ A.T
# Hard to tell the input and output shapes and what they mean.
# What shapes can D and A have, and do any of these have unexpected behavior?

## Einsum is self-documenting and robust
# D A -> Y
Y = einsum(D, A, "batch sequence d_in, d_out d_in -> batch sequence d_out")
## Or, a batched version where D can have any leading dimensions but A is constrained.
Y = einsum(D, A, "... d_in, d_out d_in -> ... d_out")
```

#### 示例（`einstein_example2`）：使用 `einops.rearrange` 实现广播运算

假设有一批图像，希望对每张图像按一组缩放因子生成 10 个不同暗度的版本：

```python
images = torch.randn(64, 128, 128, 3) # (batch, height, width, channel)
dim_by = torch.linspace(start=0.0, end=1.0, steps=10)

## Reshape and multiply
dim_value = rearrange(dim_by, "dim_value -> 1 dim_value 1 1 1")
images_rearr = rearrange(images, "b height width channel -> b 1 height width channel")
dimmed_images = images_rearr * dim_value

## Or in one go:
dimmed_images = einsum(
    images, dim_by,
    "batch height width channel, dim_value -> batch dim_value height width channel"
)
```

#### 示例（`einstein_example3`）：使用 `einops.rearrange` 实现像素混合

假设有一批图像，形状为 `(batch, height, width, channel)`，希望跨整幅图像的所有像素执行一个线性变换，但各个通道之间相互独立。该线性变换由形状为 `(height * width, height * width)` 的矩阵 $B$ 表示：

```python
channels_last = torch.randn(64, 32, 32, 3) # (batch, height, width, channel)
B = torch.randn(32*32, 32*32)

## Rearrange an image tensor for mixing across all pixels
channels_last_flat = channels_last.view(
    -1, channels_last.size(1) * channels_last.size(2), channels_last.size(3)
)
channels_first_flat = channels_last_flat.transpose(1, 2)
channels_first_flat_transformed = channels_first_flat @ B.T
channels_last_flat_transformed = channels_first_flat_transformed.transpose(1, 2)
channels_last_transformed = channels_last_flat_transformed.view(*channels_last.shape)
```

改用 `einops` 后：

```python
height = width = 32
## Rearrange replaces clunky torch view + transpose
channels_first = rearrange(
    channels_last,
    "batch height width channel -> batch channel (height width)"
)
channels_first_transformed = einsum(
    channels_first, B,
    "batch channel pixel_in, pixel_out pixel_in -> batch channel pixel_out"
)
channels_last_transformed = rearrange(
    channels_first_transformed,
    "batch channel (height width) -> batch height width channel",
    height=height, width=width
)
```

或者更进一步，用 `einx.dot`（`einx` 中对应 `einops.einsum` 的算子）一步到位：

```python
height = width = 32
channels_last_transformed = einx.dot(
    "batch row_in col_in channel, (row_out col_out) (row_in col_in)"
    "-> batch row_out col_out channel",
    channels_last, B,
    col_in=width, col_out=width
)
```

第一种纯 PyTorch 写法虽然可以在前后加上注释来标注输入输出形状，但既笨拙又容易出错。使用 einsum 记号时，**文档即实现**（documentation is implementation）！

Einsum 记号既能自动适配任意前导批处理维度，又具备自文档化的核心优势——输入输出张量的关键维度在代码中一目了然。对于其余张量，还可以考虑使用张量类型标注，例如 `jaxtyping` 库（并不局限于 JAX，同样支持 PyTorch）。我们将在 Assignment 2 中进一步讨论 einsum 记号的性能影响，眼下你只需记住：它几乎在所有场景下都优于传统手写维度变换！

#### 3.2.1 数学记号与内存布局（Mathematical Notation and Memory Ordering）

许多机器学习论文习惯采用行向量记号，这与 NumPy 和 PyTorch 默认的行优先（row-major）内存布局契合良好。在行向量记号下，线性变换写作：

$$
y = x W^\top \tag{1}
$$

其中行优先矩阵 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，行向量 $x \in \mathbb{R}^{1 \times d_{\text{in}}}$。注意到这种写法允许我们直接通过扩展 $x$ 的最外层维度来批处理输入，即把向量输入 $x$ 替换为矩阵输入 $X \in \mathbb{R}^{\text{batch} \times d_{\text{in}}}$。

而在标准线性代数中，列向量更为常见，此时线性变换写作：

$$
y = W x \tag{2}
$$

其中 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 为行优先矩阵，$x \in \mathbb{R}^{d_{\text{in}}}$ 为列向量。在这种约定下要进行批处理，批次维度必须位于 $x$ 的最后一维，即需将 $x$ 替换为矩阵 $\tilde{X} \in \mathbb{R}^{d_{\text{in}} \times \text{batch}}$。

本作业的数学公式主要遵循数学界惯例，采用**列向量记号**。但请牢记：如果使用常规矩阵乘法实现，由于 PyTorch 采用行优先内存布局，你需要像公式 (1) 的行向量约定那样对权重矩阵取转置。如果你使用 `einsum` 执行线性代数运算，只要正确标注每个轴的名称，这一转置差异便不再构成困扰。顺带一提，Matlab、Julia 和 Fortran 等语言与线性代数库均采用列优先（column-major）内存布局（因此批处理维度位于最后），而 Python 及其生态则沿袭了 C 语言标准的行优先布局。

### 3.3 基础构建模块：线性层与嵌入层（Basic Building Blocks: Linear and Embedding Modules）

#### 3.3.1 参数初始化（Parameter Initialization）

高效训练神经网络往往离不开审慎的参数初始化——糟糕的初始化可能引发梯度消失或梯度爆炸等不良现象。尽管 Pre-Norm Transformer 对初始化有着异乎寻常的鲁棒性，初始化方式仍然会对训练速度和收敛性产生显著影响。鉴于本作业篇幅已较长，细节留待 Assignment 3 深入讨论，此处先给出一组在大多数情况下表现良好的近似初始化方案：

- **Linear 权重**：$\mathcal{N}\!\left(\mu = 0,\, \sigma^2 = \dfrac{2}{d_{\text{in}} + d_{\text{out}}}\right)$，截断于 $[-3\sigma, 3\sigma]$。
- **Embedding 权重**：$\mathcal{N}(\mu = 0,\, \sigma^2 = 1)$，截断于 $[-3, 3]$。
- **RMSNorm 增益参数**：全 $1$ 向量 $\mathbf{1}$。

请使用 `torch.nn.init.trunc_normal_` 初始化截断正态分布权重。

#### 3.3.2 线性层模块（Linear Module）

线性层是 Transformer 乃至各类神经网络的基础构建单元。首先，你需要实现继承自 `torch.nn.Module` 的 `Linear` 类，执行如下线性变换：

$$
y = W x \tag{3}
$$

遵循大多数现代大语言模型的设计，此处**不包含偏置项（bias）**。

#### 题目（`linear`）：实现线性层模块（1 分）

- **交付物**：实现继承自 `torch.nn.Module` 的 `Linear` 类以执行线性变换。你的实现应遵循 PyTorch 内置 `nn.Linear` 的接口约定，但不包含 `bias` 参数或权重。推荐接口如下：
  - `def __init__(self, in_features, out_features, device=None, dtype=None)`：构造线性变换模块，接受以下参数：
    - `in_features: int`：输入的最后一维大小
    - `out_features: int`：输出的最后一维大小
    - `device: torch.device | None = None`：参数存储设备
    - `dtype: torch.dtype | None = None`：参数数据类型
  - `def forward(self, x: torch.Tensor) -> torch.Tensor`：对输入施加线性变换。
- 请务必确保：
  - 继承自 `nn.Module`；
  - 调用父类构造函数 `super().__init__()`；
  - 构造并将权重参数存储为 $W$（形状 `(out_features, in_features)`，而非 $W^\top$），并封装为 `nn.Parameter`；
  - 严禁使用 `nn.Linear` 或 `nn.functional.linear`。

初始化请遵循第 3.3.1 节的配置并使用 `torch.nn.init.trunc_normal_`。要测试你的 `Linear` 模块，请实现测试适配器 `[adapters.run_linear]`（适配器应将测试提供的权重加载进你的 `Linear` 模块，可使用 `Module.load_state_dict`），然后运行 `uv run pytest -k test_linear`。

#### 3.3.3 嵌入层模块（Embedding Module）

如前所述，Transformer 的第一层是将整数 Token ID 映射到 $d_{\text{model}}$ 维向量空间的嵌入层。我们将实现一个继承自 `torch.nn.Module` 的自定义 `Embedding` 类（不要使用 `nn.Embedding`）。其 `forward` 方法应使用形状为 `(batch_size, sequence_length)` 的 `torch.LongTensor` Token ID 对形状为 `(vocab_size, d_model)` 的嵌入矩阵进行索引，选出每个 Token ID 对应的嵌入向量。

#### 题目（`embedding`）：实现嵌入层模块（1 分）

- **交付物**：实现继承自 `torch.nn.Module` 的 `Embedding` 类以执行嵌入查表。你的实现应遵循 PyTorch 内置 `nn.Embedding` 的接口约定。推荐接口如下：
  - `def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None)`：构造嵌入模块，接受以下参数：
    - `num_embeddings: int`：词表大小
    - `embedding_dim: int`：嵌入向量维度，即 $d_{\text{model}}$
    - `device: torch.device | None = None`：参数存储设备
    - `dtype: torch.dtype | None = None`：参数数据类型
  - `def forward(self, token_ids: torch.Tensor) -> torch.Tensor`：根据给定的 Token ID 查找对应嵌入向量。
- 请务必确保：
  - 继承自 `nn.Module`；
  - 调用父类构造函数；
  - 将嵌入矩阵初始化为 `nn.Parameter`；
  - 存储嵌入矩阵时令 $d_{\text{model}}$ 位于最后一维；
  - 严禁使用 `nn.Embedding` 或 `nn.functional.embedding`。

同样遵循第 3.3.1 节的初始化设置并使用 `torch.nn.init.trunc_normal_`。要测试你的实现，请完成测试适配器 `[adapters.run_embedding]`，然后运行 `uv run pytest -k test_embedding`。

### 3.4 Pre-Norm Transformer 块（Pre-Norm Transformer Block）

每个 Transformer 块包含两个子层（sub-layer）：一个多头自注意力机制（multi-head self-attention）和一个逐位置前馈网络（position-wise feed-forward network）[A. Vaswani et al., 2017, section 3.1]。

在原始 Transformer 论文中，模型在每个子层外包裹残差连接（residual connection），随后再做层归一化。这种结构通常被称为 **Post-Norm** Transformer，因为层归一化施加在子层输出之后。然而大量研究表明，将层归一化从子层输出端移动到子层输入端（并在最后一个 Transformer 块之后额外添加一层归一化），能够显著提升 Transformer 的训练稳定性 [T. Q. Nguyen et al., 2019; R. Xiong et al., 2020]——参见图 2 的 **Pre-Norm** Transformer 块结构。每个子层的输出再通过残差连接加回子层输入 [A. Vaswani et al., 2017, section 5.4]。理解 Pre-Norm 的一个直观视角是：从输入嵌入一直到 Transformer 最终输出，存在一条不受任何归一化阻断的干净“残差流”（residual stream），这被认为有助于改善梯度流动。Pre-Norm Transformer 如今已成为当代语言模型（如 GPT-3、LLaMA、PaLM 等）的标准配置，因此我们也将实现这一变体，下面按顺序逐一构建其各个组件。

#### 3.4.1 均方根层归一化（Root Mean Square Layer Normalization，RMSNorm）

A. Vaswani et al. [8] 的原始实现采用标准层归一化 [J. L. Ba et al., 2016] 来归一化激活值。遵循 H. Touvron et al. [12]，我们将使用**均方根层归一化**（RMSNorm；B. Zhang et al. [13]，公式 4）。给定激活向量 $a \in \mathbb{R}^{d_{\text{model}}}$，RMSNorm 按如下方式对每个分量 $a_i$ 重新缩放：

$$
\operatorname{RMSNorm}(a_i) = \frac{a_i}{\operatorname{RMS}(a)} g_i \tag{4}
$$

其中：

$$
\operatorname{RMS}(a) = \sqrt{\frac{1}{d_{\text{model}}} \sum_{i=1}^{d_{\text{model}}} a_i^2 + \varepsilon}
$$

这里 $g_i$ 是可学习的“增益”（gain）参数（共 $d_{\text{model}}$ 个），$\varepsilon$ 是通常固定为 `1e-5` 的超参数。

为防止对输入求平方时发生数值溢出，应先将输入向上转型（upcast）为 `torch.float32`。总体而言，你的 `forward` 方法结构应如下所示：

```python
in_dtype = x.dtype
x = x.to(torch.float32)

# Your code here performing RMSNorm
...
result = ...

# Return the result in the original dtype
return result.to(in_dtype)
```

#### 题目（`rmsnorm`）：均方根层归一化（1 分）

- **交付物**：将 `RMSNorm` 实现为 `torch.nn.Module`。推荐接口如下：
  - `def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None)`：构造 RMSNorm 模块，接受以下参数：
    - `d_model: int`：模型隐藏层维度
    - `eps: float = 1e-5`：保证数值稳定性的 $\varepsilon$
    - `device: torch.device | None = None`：参数存储设备
    - `dtype: torch.dtype | None = None`：参数数据类型
  - `def forward(self, x: torch.Tensor) -> torch.Tensor`：处理形状为 `(batch_size, sequence_length, d_model)` 的输入张量，并返回相同形状的张量。
- **注意**：如前所述，执行归一化前请记得将输入向上转型为 `torch.float32`，计算完成后再转回原始 `dtype`。

要测试你的实现，请完成测试适配器 `[adapters.run_rmsnorm]`，然后运行 `uv run pytest -k test_rmsnorm`。

#### 3.4.2 逐位置前馈网络（Position-Wise Feed-Forward Network）

> **图 3（Figure 3）说明**：对比 SiLU（又称 Swish）与 ReLU 激活函数曲线——二者在 $x > 0$ 时均趋近于恒等映射 $y = x$，在 $x \to -\infty$ 时均趋近于 $0$，但 SiLU 在 $x = 0$ 处光滑可微且在负半轴存在轻微非单调下凹。

在原始 Transformer 论文（A. Vaswani et al. [8]，第 3.3 节）中，前馈网络由两个线性变换以及夹在中间的 ReLU 激活函数（$\operatorname{ReLU}(x) = \max(0, x)$）构成，内部隐藏层维度通常为输入维度的 4 倍。

然而，现代语言模型相比原始设计通常引入两项关键改动：更换激活函数并采用门控机制。具体而言，我们将实现 Llama 3 [A. Grattafiori et al., 2024] 和 Qwen 2.5 [A. Yang et al., 2024] 等大语言模型采用的 **SwiGLU** 结构，它将 SiLU（常称为 Swish）激活函数与称为**门控线性单元**（Gated Linear Unit，GLU）的门控机制相结合。同时，遵循 PaLM [A. Chowdhery et al., 2022] 与 LLaMA [H. Touvron et al., 2023] 以来的现代大模型惯例，我们也省略线性层中的偏置项。

SiLU（或称 Swish）激活函数 [D. Hendrycks et al., 2016; S. Elfwing et al., 2017] 定义为：

$$
\operatorname{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}} \tag{5}
$$

如图 3 所示，SiLU 激活函数形态与 ReLU 相似，但在零点处保持光滑。

门控线性单元（GLU）最早由 Y. N. Dauphin et al. [19] 定义，表示一个经 sigmoid 激活的线性变换与另一个线性变换的逐元素乘积：

$$
\operatorname{GLU}(x, W_1, W_2) = \sigma(W_1 x) \odot W_2 x \tag{6}
$$

其中 $\odot$ 表示逐元素乘法。文献认为门控线性单元能够“在保留非线性表达能力的同时为梯度提供线性通路，从而缓解深层架构中的梯度消失问题”。

将 SiLU/Swish 与 GLU 结合起来，就得到本作业前馈网络采用的 SwiGLU：

$$
\operatorname{FFN}(x) = \operatorname{SwiGLU}(x, W_1, W_2, W_3) = W_2\bigl(\operatorname{SiLU}(W_1 x) \odot W_3 x\bigr) \tag{7}
$$

其中 $x \in \mathbb{R}^{d_{\text{model}}}$，$W_1, W_3 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$，$W_2 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$，标准配置下 $d_{\text{ff}} = \frac{8}{3} d_{\text{model}}$。具体实现时，为兼顾硬件计算效率，通常将其向上或就近取整为 64 的倍数。

N. Shazeer [20] 首次提出将 SiLU/Swish 激活与 GLU 结合，并通过实验证明 SwiGLU 在语言建模任务上优于 ReLU 及无门控的 SiLU 等基线。在本作业后续实验中，你也将亲自对比 SwiGLU 与 SiLU。尽管我们给出了一些支持这些组件的启发式解释（相关论文也提供了更多佐证），保持实证主义视角依然十分重要——Shazeer 论文中有一句广为流传的名言：“我们无法解释为什么这些架构似乎奏效；正如世间万物一样，我们将其成功归功于上天的恩赐（divine benevolence）。”

#### 题目（`positionwise_feedforward`）：实现逐位置前馈网络（2 分）

- **交付物**：实现由 SiLU 激活函数与 GLU 构成的 SwiGLU 前馈网络。
- **注意**：在此特定情形下，为保证数值稳定性，你可以放心使用 `torch.sigmoid`。

在实现中，应将 $d_{\text{ff}}$ 设为约 $\frac{8}{3} \times d_{\text{model}}$，同时确保内部前馈层维度是 64 的倍数以充分利用硬件算力。要测试你的实现，请完成测试适配器 `[adapters.run_swiglu]`，然后运行 `uv run pytest -k test_swiglu`。

#### 3.4.3 相对位置编码（Relative Positional Embeddings，RoPE）

为了向模型注入位置信息，我们将实现**旋转位置编码**（Rotary Position Embeddings，RoPE）[J. Su et al., 2021]。对于位于 Token 位置 $i$ 的给定查询向量 $q^{(i)} = W_q x^{(i)} \in \mathbb{R}^d$，我们施加一个成对旋转矩阵 $R^i$，得到 $q'^{(i)} = R^i q^{(i)} = R^i W_q x^{(i)}$。具体而言，$R^i$ 将嵌入向量的相邻成对分量 $q^{(i)}_{2k-1:2k}$ 视作二维向量，并将其旋转角度

$$
\theta_{i,k} = \frac{i}{\Theta^{(2k-2)/d}}, \qquad k \in \{1, \dots, d/2\}
$$

其中 $\Theta$ 为常数。由此可将 $R^i$ 视为一个 $d \times d$ 的分块对角矩阵，包含 $d/2$ 个 $2 \times 2$ 对角子块 $R^i_k$（$k \in \{1, \dots, d/2\}$）：

$$
R^i_k = \begin{pmatrix} \cos(\theta_{i,k}) & -\sin(\theta_{i,k}) \\ \sin(\theta_{i,k}) & \cos(\theta_{i,k}) \end{pmatrix} \tag{8}
$$

从而得到完整的旋转矩阵：

$$
R^i = \begin{pmatrix} R^i_1 & 0 & 0 & \cdots & 0 \\ 0 & R^i_2 & 0 & \cdots & 0 \\ 0 & 0 & R^i_3 & \cdots & 0 \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & 0 & \cdots & R^i_{d/2} \end{pmatrix} \tag{9}
$$

其中 $0$ 表示 $2 \times 2$ 零矩阵。虽然理论上可以直接构造完整的 $d \times d$ 矩阵相乘，但优秀的工程实现应当利用该矩阵的分块稀疏结构，以更高效的方式完成旋转变换。由于我们只关心同一序列内各 Token 之间的相对旋转，计算好的 $\cos(\theta_{i,k})$ 与 $\sin(\theta_{i,k})$ 可以在不同网络层和不同批次之间完全复用。若希望进一步优化，可以只创建一个 RoPE 模块实例供所有层共享，并在初始化期间通过 `self.register_buffer(persistent=False)` 预先计算并缓存二维的 `sin` 与 `cos` 缓冲区，而不要使用 `nn.Parameter`（因为这些固定的正余弦值不需要学习）。对键向量 $k^{(j)}$ 执行完全相同的旋转过程，使用对应位置 $j$ 的矩阵 $R^j$ 进行旋转。注意，该层不含任何可学习参数。

#### 题目（`rope`）：实现 RoPE（2 分）

- **交付物**：实现 `RotaryPositionalEmbedding` 类，对输入张量施加 RoPE 旋转位置编码。推荐接口如下：
  - `def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None)`：构造 RoPE 模块并在需要时创建缓存区。
    - `theta: float`：RoPE 的 $\Theta$ 值
    - `d_k: int`：查询和键向量的维度
    - `max_seq_len: int`：支持的最大输入序列长度
    - `device: torch.device | None = None`：缓冲区存放设备
  - `def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor`：处理形状为 `(..., seq_len, d_k)` 的输入张量并返回相同形状的张量。注意你的实现必须兼容带有任意数量前导批次维度的 $x$。假设 `token_positions` 是形状为 `(..., seq_len)` 的张量，指定 $x$ 沿序列维度的 Token 位置索引。

你应当利用 `token_positions` 沿序列维度对（可预先计算的）`cos` 与 `sin` 张量进行索引切片。要测试你的实现，请完成 `[adapters.run_rope]` 并确保通过 `uv run pytest -k test_rope`。

#### 3.4.4 缩放点积注意力（Scaled Dot-Product Attention）

下面我们实现 A. Vaswani et al. [8]（第 3.2.1 节）中描述的缩放点积注意力。作为前置步骤，注意力定义用到了 `softmax` 运算，它将未归一化的分数向量转换为归一化概率分布：

$$
\operatorname{softmax}(v)_i = \frac{\exp(v_i)}{\sum_{j=1}^{n} \exp(v_j)} \tag{10}
$$

需要注意的是，当 $v_i$ 较大时，$\exp(v_i)$ 容易溢出为 `inf`（进而导致 $\frac{\inf}{\inf} = \text{NaN}$）。注意到 `softmax` 对所有输入同时加上任意常数 $c$ 保持不变，我们可以利用这一平移不变性保障数值稳定性——通常的做法是从 $v$ 的所有元素中减去 $v$ 的最大值，使新的最大元素为 $0$。现在请你利用这一数值稳定技巧实现 `softmax`。

#### 题目（`softmax`）：实现 softmax（1 分）

- **交付物**：编写一个对张量执行 `softmax` 运算的函数。函数接收两个参数：一个张量以及维度索引 $i$，对输入张量的第 $i$ 维计算 `softmax`。输出张量应与输入张量形状相同，且沿第 $i$ 维构成归一化概率分布。请使用“减去第 $i$ 维最大值”的技巧以避免数值稳定性问题。

要测试你的实现，请完成 `[adapters.run_softmax]` 并确保通过 `uv run pytest -k test_softmax_matches_pytorch`。

现在我们可以从数学上定义注意力运算：

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V \tag{11}
$$

其中 $Q \in \mathbb{R}^{n \times d_k}$，$K \in \mathbb{R}^{m \times d_k}$，$V \in \mathbb{R}^{m \times d_v}$。这里的 $Q$、$K$、$V$ 都是该运算的输入张量——请注意它们不是可学习参数。

- **掩码机制（Masking）**：有时需要对注意力输出施加掩码。掩码应为形状 $M \in \{\text{True}, \text{False}\}^{n \times m}$ 的布尔矩阵，其中第 $i$ 行指示查询 $i$ 应当关注哪些键。按惯例（略容易混淆），位置 $(i, j)$ 处的 `True` 表示查询 $i$ **关注**键 $j$，`False` 表示**不关注**。换言之，信息在值为 `True` 的 $(i, j)$ 位置上流动。例如，对于形状为 $1 \times 3$ 的掩码矩阵 `[[True, True, False]]`，单个查询向量只关注前两个键。从计算效率看，直接施加掩码远优于在子序列上分别计算注意力；具体做法是在执行 `softmax` 之前，对掩码值为 `False` 的预归一化注意力分数（$Q K^\top / \sqrt{d_k}$）加上 $-\infty$。

#### 题目（`scaled_dot_product_attention`）：实现缩放点积注意力（5 分）

- **交付物**：实现缩放点积注意力函数。你的实现应支持形状为 `(batch_size, ..., seq_len, d_k)` 的键与查询，以及形状为 `(batch_size, ..., seq_len, d_v)` 的值，其中 `...` 表示任意数量的其他类批次维度（若有）。函数应返回形状为 `(batch_size, ..., seq_len, d_v)` 的输出（关于类批次维度的讨论见第 3.2 节）。

你的实现还应支持可选的用户提供布尔掩码，形状为 `(seq_len, seq_len)`。掩码值为 `True` 的位置对应的注意力概率之和应为 1，掩码值为 `False` 的位置对应的注意力概率应为 0。

要使用课程测试验证实现，请先完成测试适配器 `[adapters.run_scaled_dot_product_attention]`。其中 `uv run pytest -k test_scaled_dot_product_attention` 测试三维输入张量，`uv run pytest -k test_4d_scaled_dot_product_attention` 测试四维输入张量。

#### 3.4.5 因果多头自注意力（Causal Multi-Head Self-Attention）

我们将按照 A. Vaswani et al. [8] 第 3.2.2 节的描述实现多头自注意力。回顾多头注意力的数学定义：

$$
\operatorname{MultiHead}(Q, K, V) = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_h) \tag{12}
$$

其中每个注意力头定义为：

$$
\operatorname{head}_i = \operatorname{Attention}(Q_i, K_i, V_i) \tag{13}
$$

$Q_i$、$K_i$、$V_i$ 分别是 $Q$、$K$、$V$ 沿嵌入维度切分得到的第 $i \in \{1, \dots, h\}$ 个切片（宽度为 $d_k$ 或 $d_v$），$\operatorname{Attention}$ 即第 3.4.4 节定义的缩放点积注意力。由此即可构成多头自注意力运算：

$$
\operatorname{MultiHeadSelfAttention}(x) = W_O \operatorname{MultiHead}(W_Q x, W_K x, W_V x) \tag{14}
$$

其中可学习参数为 $W_Q \in \mathbb{R}^{h d_k \times d_{\text{model}}}$、$W_K \in \mathbb{R}^{h d_k \times d_{\text{model}}}$、$W_V \in \mathbb{R}^{h d_v \times d_{\text{model}}}$ 以及 $W_O \in \mathbb{R}^{d_{\text{model}} \times h d_v}$。由于多头注意力中 $Q$、$K$、$V$ 是按头切片的，我们可以将 $W_Q$、$W_K$、$W_V$ 视为沿输出维度划分为 $h$ 个头的拼接权重。实现跑通时，键、值、查询的投影总共应只使用三次矩阵乘法。<d-footnote>作为进阶挑战，可以尝试将 $Q$、$K$、$V$ 投影合并为单个权重矩阵，从而仅用一次矩阵乘法完成全部投影。</d-footnote>

- **因果掩码（Causal masking）**：你的实现必须阻止模型关注序列中的未来 Token。换言之，给定 Token 序列 $t_1, \dots, t_n$，当我们要为前缀 $t_1, \dots, t_i$（$i < n$）计算下一词预测时，模型绝不能访问（关注）位置 $t_{i+1}, \dots, t_n$ 处的 Token 表示，因为在推理生成文本时模型并看不到未来 Token（而且提前泄露未来 Token 会直接暴露真实下一词的身份，使语言模型预训练目标失去意义）。朴素做法是对 $n$ 个前缀运行 $n$ 次多头自注意力；更高效的做法是使用**因果注意力掩码**（causal attention masking），只允许位置 $i$ 关注所有满足 $j \le i$ 的位置 $j$。你可以使用 `torch.triu` 或广播索引比较来构造该掩码，并直接复用第 3.4.4 节中已支持掩码的缩放点积注意力函数。
- **施加 RoPE（Applying RoPE）**：RoPE 应当施加在查询向量（$Q$）和键向量（$K$）上，而**不要**施加在值向量（$V$）上。同时，由于多头注意力中每个头独立计算注意力，应当将注意力头维度视为批次维度，这意味着对每一个头的查询和键向量都施加完全相同的 RoPE 旋转。

#### 题目（`multihead_self_attention`）：实现因果多头自注意力（5 分）

- **交付物**：将因果多头自注意力实现为 `torch.nn.Module`。你的实现应至少接受以下参数：
  - `d_model: int`：Transformer 块输入的特征维度
  - `num_heads: int`：多头自注意力使用的头数

遵循 A. Vaswani et al. [8]，设定 $d_k = d_v = \dfrac{d_{\text{model}}}{h}$。要测试你的实现，请完成测试适配器 `[adapters.run_multihead_self_attention]`，然后运行 `uv run pytest -k test_multihead_self_attention`。

### 3.5 完整的 Transformer 语言模型（The Full Transformer LM）

现在我们来组装 Transformer 块（建议回顾图 2）。每个 Transformer 块包含两个“子层”：一个用于多头自注意力，另一个用于 SwiGLU 前馈网络。在每个子层中，我们先执行 RMSNorm，再执行核心算子（MHA 或 FFN），最后加上残差连接。

具体而言，Transformer 块的前半部分（第一个子层）对输入 $x$ 执行如下更新得到输出 $y$：

$$
y = x + \operatorname{MultiHeadSelfAttention}(\operatorname{RMSNorm}(x)) \tag{15}
$$

#### 题目（`transformer_block`）：实现 Transformer 块（3 分）

按照第 3.4 节所述及图 2 所示实现 Pre-Norm Transformer 块。你的 Transformer 块应至少接受以下参数：

- `d_model: int`：Transformer 块输入维度
- `num_heads: int`：多头自注意力的头数
- `d_ff: int`：逐位置前馈网络内部隐藏层维度

要测试你的实现，请完成适配器 `[adapters.run_transformer_block]`，然后运行 `uv run pytest -k test_transformer_block`。

- **交付物**：能够通过全部给定测试的 Transformer 块代码。

接下来，对照图 1 的高层架构将所有模块拼装为完整模型：按第 3.1 节描述实现 Token 嵌入层，将其输出送入 `num_layers` 个 Transformer 块，再依次经过最终层归一化和 LM head，得到词表上的未归一化分布（logits）。

#### 题目（`transformer_lm`）：实现 Transformer 语言模型（3 分）

把所有组件整合在一起！按照第 3.1 节和图 1 实现完整的 Transformer 语言模型。你的实现至少需要接受上述 Transformer 块的全部构造参数，以及以下额外参数：

- `vocab_size: int`：词表大小，用于确定 Token 嵌入矩阵（及输出投影层）的维度
- `context_length: int`：最大上下文长度，用于确定 RoPE 的 `sin` 与 `cos` 缓冲区大小
- `num_layers: int`：堆叠的 Transformer 块数量

要测试你的实现，请先完成测试适配器 `[adapters.run_transformer_lm]`，然后运行 `uv run pytest -k test_transformer_lm`。

- **交付物**：能够通过上述测试的 Transformer LM 模块。

#### 资源核算（Resource accounting）

理解 Transformer 各组件如何消耗算力与显存至关重要。下面我们进行基础的 **FLOPs 核算**（FLOPs accounting）。由于 Transformer 中绝大多数浮点运算都集中在矩阵乘法上，核心核算方法非常直接：

1. 列出 Transformer 一次前向传播中的所有矩阵乘法；
2. 将每一次矩阵乘法换算为所需的 FLOPs。

对于第二步，下述规则非常有用：

> **规则**：给定矩阵 $A \in \mathbb{R}^{m \times n}$ 与 $B \in \mathbb{R}^{n \times p}$，矩阵乘法 $AB$ 需要 $2mnp$ 次浮点运算（FLOPs）。

推导如下：$(AB)[i, j] = A[i, :] \cdot B[:, j]$，该点积需要 $n$ 次乘法和 $n$ 次加法（共 $2n$ FLOPs）；而乘积矩阵 $AB$ 共有 $m \times p$ 个元素，因此总运算量为 $(2n)(mp) = 2mnp$ FLOPs。

在做下一道题之前，建议先逐一梳理 Transformer 块和完整 Transformer LM 的每个组件，列出全部矩阵乘法及其对应的 FLOPs 开销。

#### 题目（`transformer_accounting`）：Transformer LM 资源核算（5 分）

- **(a)** 考虑一个采用本作业架构、GPT-2 XL 规模的模型，其配置如下：
  - `vocab_size`: `50,257`
  - `context_length`: `1,024`
  - `num_layers`: `48`
  - `d_model`: `1,600`
  - `num_heads`: `25`
  - `d_ff`: `4,288`（最接近 $\frac{8}{3} \times 1,600$ 的 64 的倍数）

  假设按此配置构建模型，该模型共有多少可训练参数？若每个参数均以单精度浮点数（`float32`）表示，仅加载该模型需要多少内存？
  - **交付物**：一至两句话回答。
- **(b)** 列出完成该 GPT-2 XL 规模模型一次前向传播所需的全部矩阵乘法。这些矩阵乘法总共需要多少 FLOPs？假设输入序列长度为 `context_length`。
  - **交付物**：全部矩阵乘法列表（附说明）以及所需总 FLOPs。
- **(c)** 根据上述分析，模型的哪些部分消耗的 FLOPs 最多？
  - **交付物**：一至两句话回答。
- **(d)** 对 GPT-2 small（12 层，`d_model=768`，12 头）、GPT-2 medium（24 层，`d_model=1024`，16 头）和 GPT-2 large（36 层，`d_model=1280`，20 头）重复上述分析。随着模型规模增大，Transformer LM 的哪些组件占总 FLOPs 的比例上升，哪些下降？
  - **交付物**：为每个模型给出各组件及其对应 FLOPs 占单次前向传播总 FLOPs 的比例分解，并附一至两句话描述模型规模变化如何影响各组件的 FLOPs 占比。
- **(e)** 将 GPT-2 XL 的上下文长度增大到 `16,384`。单次前向传播的总 FLOPs 会如何变化？模型各组件的相对 FLOPs 贡献占比又会如何变化？
  - **交付物**：一至两句话回答。

---

## 4. 训练 Transformer 语言模型（Training a Transformer LM）

至此我们已经具备数据预处理（分词器）和模型本体（Transformer），剩下需要搭建支撑训练的全部基础设施，包括：

- **损失函数（Loss）**：定义交叉熵损失函数；
- **优化器（Optimizer）**：定义用于最小化该损失的优化器（AdamW）；
- **训练循环（Training loop）**：搭建负责数据加载、检查点保存与训练流程管理的完整框架。

### 4.1 交叉熵损失（Cross-entropy loss）

回顾 Transformer 语言模型对每条长度为 $m+1$ 的序列 $x$ 以及位置 $i = 1, \dots, m$ 定义的条件概率分布 $p_\theta(x_{i+1} \mid x_{1:i})$。给定由长度为 $m+1$ 的序列组成的训练集 $D$，标准交叉熵（负对数似然）损失函数定义为：

$$
\ell(\theta; D) = \frac{1}{|D| m} \sum_{x \in D} \sum_{i=1}^{m} -\log p_\theta(x_{i+1} \mid x_{1:i}) \tag{16}
$$

（注意：Transformer 一次前向传播即可同时得到所有 $i = 1, \dots, m$ 处的 $p_\theta(x_{i+1} \mid x_{1:i})$。）

具体而言，Transformer 在每个位置 $i$ 计算 logits 向量 $o_i \in \mathbb{R}^{\text{vocab\_size}}$，从而给出：<d-footnote>注：$o_i[k]$ 表示向量 $o_i$ 在索引 $k$ 处的元素值。</d-footnote>

$$
p(x_{i+1} \mid x_{1:i}) = \operatorname{softmax}(o_i)[x_{i+1}] = \frac{\exp(o_i[x_{i+1}])}{\sum_{a=1}^{\text{vocab\_size}} \exp(o_i[a])} \tag{17}
$$

交叉熵损失通常针对 logits 向量 $o_i \in \mathbb{R}^{\text{vocab\_size}}$ 与目标标签 $x_{i+1}$ 定义。<d-footnote>这等价于以目标标签 $x_{i+1}$ 为中心的 Dirac delta 分布与预测分布 $\operatorname{softmax}(o_i)$ 之间的交叉熵。</d-footnote> 与 `softmax` 一样，实现交叉熵损失时同样需要小心处理数值稳定性问题。

#### 题目（`cross_entropy`）：实现交叉熵损失（1 分）

- **交付物**：编写计算交叉熵损失的函数，接收预测 logits（$o_i$）与目标标签（$x_{i+1}$），计算交叉熵 $\ell_i = -\log \operatorname{softmax}(o_i)[x_{i+1}]$。函数需满足以下要求：
  - 减去最大元素以保证数值稳定性；
  - 尽可能消去 $\log$ 与 $\exp$ 的复合运算；
  - 支持任意前导批次维度并返回整个批次上的平均值（与第 3.2 节一致，假设类批次维度始终位于词表维度之前）。

实现适配器 `[adapters.run_cross_entropy]`，随后运行 `uv run pytest -k test_cross_entropy` 验证实现。

#### 困惑度（Perplexity）

训练阶段使用交叉熵即可，但在评估模型时，我们通常还会汇报**困惑度**（Perplexity）。对于一条长度为 $m$、各位置交叉熵损失分别为 $\ell_1, \dots, \ell_m$ 的序列，其困惑度定义为：

$$
\operatorname{perplexity} = \exp\!\left(\frac{1}{m} \sum_{i=1}^{m} \ell_i\right) \tag{18}
$$

### 4.2 SGD 优化器（The SGD Optimizer）

有了损失函数之后，我们开始探索优化器。最简单的基于梯度的优化器是**随机梯度下降**（Stochastic Gradient Descent，SGD）。我们从随机初始化的参数 $\theta_0$ 出发，在每一步 $t = 0, \dots, T-1$ 执行如下更新：

$$
\theta_{t+1} \leftarrow \theta_t - \alpha_t \nabla L(\theta_t; B_t) \tag{19}
$$

其中 $B_t$ 是从数据集 $D$ 中随机采样的一个数据批次，学习率 $\alpha_t$ 和批次大小 $|B_t|$ 为超参数。

#### 4.2.1 在 PyTorch 中实现 SGD

实现自定义优化器需要继承 PyTorch 的 `torch.optim.Optimizer` 基类。一个 `Optimizer` 子类必须实现以下两个方法：

- `def __init__(self, params, ...)`：初始化优化器。其中 `params` 是待优化参数的集合（或参数组列表，用于给模型不同部分指定不同超参数如不同学习率）。务必将 `params` 传给基类的 `__init__` 方法，由基类保存以供 `step` 使用。你可以按优化器需求接收额外参数（例如常见的学习率），并以字典形式（键为自定义字符串名称）作为默认超参数传给基类构造函数。
- `def step(self)`：执行一次参数更新。在训练循环中，该方法在反向传播之后调用，因此可以读取上一批次计算出的梯度。该方法应遍历每个参数张量 `p` 并就地（in-place）修改它——即基于梯度 `p.grad`（若不为 `None`，保存了损失对该参数的梯度）更新存放参数数据的 `p.data`。

PyTorch 优化器 API 有一些细节，通过示例来说明最为直观。为了让示例更丰富，我们实现一个带学习率衰减的 SGD 变体，从初始学习率 $\alpha$ 出发，随迭代步数增加逐步缩小步长：

$$
\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{t + 1}} \nabla L(\theta_t; B_t) \tag{20}
$$

该版本 SGD 作为 PyTorch `Optimizer` 的实现如下：

```python
from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p] # Get state associated with p.
                t = state.get("t", 0) # Get iteration number from the state, or 0.
                grad = p.grad.data # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad # Update weight tensor in-place.
                state["t"] = t + 1 # Increment iteration number.

        return loss
```

在 `__init__` 中，我们将参数与默认超参数传给基类构造函数（参数可能按组传入，每组带有各自超参数；若传入的只是单个 `torch.nn.Parameter` 集合，基类构造函数会自动创建一个参数组并赋予默认超参数）。在 `step` 中，先遍历每个参数组，再遍历组内每个参数，执行公式 (20)。这里我们把迭代步数作为与每个参数关联的状态保存在 `self.state[p]` 中：先读取该值用于梯度更新，随后将其递增。API 还约定用户可能传入可调用对象 `closure` 以在优化器步进前重新计算损失；虽然我们的优化器用不到它，但仍按规范保留以兼容接口。

下面这个极简训练循环示例展示了该优化器的运行方式：

```python
weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
opt = SGD([weights], lr=1)

for t in range(100):
    opt.zero_grad() # Reset the gradients for all learnable parameters.
    loss = (weights**2).mean() # Compute a scalar loss value.
    print(loss.cpu().item())
    loss.backward() # Run backward pass, which computes gradients.
    opt.step() # Run optimizer step.
```

这就是典型的训练循环结构：每次迭代清空梯度、计算损失、反向传播并执行一步优化器更新。训练语言模型时，可学习参数来自模型（在 PyTorch 中通过 `m.parameters()` 获取），损失则在采样的数据批次上计算，但整体训练循环骨架完全相同。

#### 题目（`learning_rate_tuning`）：调整学习率（1 分）

正如我们后续会看到的，学习率是对训练影响最大的超参数之一。让我们在上述玩具示例中直观感受这一点：分别用另外三个学习率 `1e1`、`1e2` 和 `1e3` 运行上面的 SGD 示例，仅训练 10 步。每种学习率下损失表现如何？是衰减更快、更慢，还是发散（即随训练进行不断增大）？

- **交付物**：一至两句话描述你观察到的现象。

### 4.3 AdamW 优化器

现代语言模型通常使用比 SGD 更先进的优化器，近期主流优化器大多是 Adam 优化器 [D. P. Kingma et al., 2015] 的衍生版本。我们将采用在近期工作中广泛使用的 **AdamW** [I. Loshchilov et al., 2019]。AdamW 对 Adam 提出了一项改进：通过以与梯度更新解耦（decoupled）的方式引入权重衰减（每次迭代将参数向 0 收缩），显著改善了正则化效果。我们将严格按照 I. Loshchilov et al. [23] 中的 Algorithm 2 实现 AdamW。

AdamW 是**有状态**（stateful）的优化器：它为每个参数维护一阶矩（均值）与二阶矩（未中心化方差）的滑动估计，因此需要消耗额外的显存，以换取更好的训练稳定性与收敛速度。除学习率 $\alpha$ 外，AdamW 还包含控制矩估计更新速率的一对超参数 $(\beta_1, \beta_2)$ 以及权重衰减率 $\lambda$。常规应用通常将 $(\beta_1, \beta_2)$ 设为 $(0.9, 0.999)$，而 LLaMA [H. Touvron et al., 2023] 与 GPT-3 [T. B. Brown et al., 2020] 等大语言模型则常设为 $(0.9, 0.95)$。算法流程如下，其中 $\varepsilon$ 是一个极小常数（例如 $10^{-8}$），用于在 $v$ 极小时保持数值稳定：

#### 算法 1：AdamW 优化器（Algorithm 1: AdamW Optimizer）

1. $\operatorname{init}(\theta)$ $\quad \triangleright$ 初始化可学习参数
2. $m \leftarrow 0$ $\quad \triangleright$ 初始化一阶矩向量，与 $\theta$ 同形
3. $v \leftarrow 0$ $\quad \triangleright$ 初始化二阶矩向量，与 $\theta$ 同形
4. **for** $t = 1, \dots, T$ **do**
5. $\quad$ 采样一个数据批次 $B_t$
6. $\quad g \leftarrow \nabla_\theta \ell(\theta; B_t)$ $\quad \triangleright$ 计算损失的梯度
7. $\quad \alpha_t \leftarrow \alpha \dfrac{\sqrt{1 - \beta_2^t}}{1 - \beta_1^t}$ $\quad \triangleright$ 计算第 $t$ 步偏差修正后的有效学习率 $\alpha_t$
8. $\quad \theta \leftarrow \theta - \alpha \lambda \theta$ $\quad \triangleright$ 施加解耦权重衰减
9. $\quad m \leftarrow \beta_1 m + (1 - \beta_1) g$ $\quad \triangleright$ 更新一阶矩估计
10. $\quad v \leftarrow \beta_2 v + (1 - \beta_2) g^2$ $\quad \triangleright$ 更新二阶矩估计
11. $\quad \theta \leftarrow \theta - \alpha_t \dfrac{m}{\sqrt{v} + \varepsilon}$ $\quad \triangleright$ 应用矩自适应权重更新
12. **end for**

**注意**：步数索引 $t$ 从 `1` 开始。下面请你实现该优化器。

#### 题目（`adamw`）：实现 AdamW（2 分）

- **交付物**：将 `AdamW` 实现为 `torch.optim.Optimizer` 的子类。你的类应在 `__init__` 中接收学习率 $\alpha$ 以及 $\beta$（即 `betas`）、$\varepsilon$ 和 $\lambda$（权重衰减）超参数。为便于维护状态，基类 `Optimizer` 提供了字典 `self.state`，它将每个 `nn.Parameter` 映射到一个用于保存该参数所需任意信息的字典（对 AdamW 而言即一阶与二阶矩估计及步数）。实现 `[adapters.get_adamw_cls]`，并确保通过 `uv run pytest -k test_adamw`。

#### 题目（`adamw_accounting`）：使用 AdamW 训练的资源核算（2 分）

我们来计算运行 AdamW 所需的显存和计算量。假设所有张量均使用 `float32`。

- **(a)** 运行 AdamW 的峰值显存占用是多少？请将答案按**参数**、**激活值**、**梯度**和**优化器状态**四部分拆解，并用 `batch_size` 与模型超参数（`vocab_size`、`context_length`、`num_layers`、`d_model`、`num_heads`）表示（假设 $d_{\text{ff}} = \frac{8}{3} \times d_{\text{model}}$）。
  为简化计算，核算激活值显存时仅考虑以下组件：
  - Transformer 块：
    - 各个 RMSNorm
    - 多头自注意力子层：$QKV$ 投影、$Q K^\top$ 矩阵乘法、`softmax`、值向量加权求和、输出投影
    - 逐位置前馈网络（SwiGLU）：$W_1$、$W_2$、门控分支上的 SiLU、逐元素乘积、$W_3$
  - 最终 RMSNorm
  - 输出嵌入层（LM head）
  - logits 上的交叉熵损失
  - **交付物**：参数、激活值、梯度、优化器状态以及总峰值显存的代数表达式。
- **(b)** 将上述表达式实例化到 GPT-2 XL 规模模型，得到一个仅依赖于 `batch_size` 的表达式。在 80 GB 显存限制下，能够使用的最大 `batch_size` 是多少？
  - **交付物**：形如 $a \cdot \text{batch\_size} + b$（带具体数值 $a, b$）的表达式，以及最大批次大小的数值。
- **(c)** 执行一步 AdamW 更新需要多少 FLOPs？
  - **交付物**：一个代数表达式及简短说明。
- **(d)** **模型算力利用率**（Model FLOPs Utilization，MFU）定义为实测吞吐量（tokens/s）对应的有效 FLOP 吞吐与硬件理论峰值 FLOP 吞吐之比 [A. Chowdhery et al., 2022]。单张 NVIDIA H100 GPU 在 “`float32`”（实际上为 TensorFloat-32，本质上是 “bfloat19”）运算上的理论峰值为 495 TFLOP/s。假设你能达到 50% 的 MFU，在单张 H100 上以 `batch_size = 1024` 训练 GPT-2 XL 共 400K 步需要多长时间？遵循 J. Kaplan et al. [25] 和 J. Hoffmann et al. [26]，假设反向传播的 FLOPs 为前向传播的 2 倍。
  - **交付物**：训练所需小时数及简短推导说明。

### 4.4 学习率调度（Learning rate scheduling）

训练过程中，使损失下降最快的学习率并非恒定不变。在训练 Transformer 时，通常采用学习率调度策略（learning rate schedule）：训练初期使用较大的学习率以快速更新参数，随后随着训练推进平滑衰减到较小值。<d-footnote>有时也会采用带重启（restarts）的调度策略，让学习率周期性回升，以帮助模型跳出局部极小值。</d-footnote> 本作业中，我们将实现用于训练 LLaMA [H. Touvron et al., 2023] 的**余弦退火调度器**（cosine annealing schedule）。

调度器本质上是一个函数，接收当前步数 $t$ 以及相关参数（如初始和最终学习率），返回第 $t$ 步梯度更新应使用的学习率。最简单的调度器是常数函数，对任意 $t$ 返回相同学习率。

带预热的余弦退火学习率调度器接收五个参数：(i) 当前迭代步数 $t$，(ii) 最大学习率 $\alpha_{\max}$，(iii) 最小（最终）学习率 $\alpha_{\min}$，(iv) 预热迭代步数 $T_w$，以及 (v) 余弦退火结束步数 $T_c$。第 $t$ 步的学习率定义为：

- **预热阶段（Warm-up）**：若 $t < T_w$，则
  $$
  \alpha_t = \frac{t}{T_w} \alpha_{\max}
  $$
- **余弦退火阶段（Cosine annealing）**：若 $T_w \le t \le T_c$，则
  $$
  \alpha_t = \alpha_{\min} + \frac{1}{2}\!\left(1 + \cos\!\left(\frac{t - T_w}{T_c - T_w} \pi\right)\right)(\alpha_{\max} - \alpha_{\min})
  $$
- **退火后阶段（Post-annealing）**：若 $t > T_c$，则
  $$
  \alpha_t = \alpha_{\min}
  $$

#### 题目（`learning_rate_schedule`）：实现带预热的余弦学习率调度器（1 分）

编写一个函数，接收 $t$、$\alpha_{\max}$、$\alpha_{\min}$、$T_w$ 与 $T_c$，按上述公式返回第 $t$ 步的学习率 $\alpha_t$。随后实现 `[adapters.get_lr_cosine_schedule]`，并确保通过 `uv run pytest -k test_get_lr_cosine_schedule`。

### 4.5 梯度裁剪（Gradient clipping）

训练过程中，偶尔会遇到产生极大梯度的训练样本，从而引发训练失稳。实践中常用**梯度裁剪**（gradient clipping）来缓解这一问题：在每次反向传播之后、优化器更新之前，对全部参数梯度的范数施加硬上限。

给定所有参数的拼接梯度 $g$，计算其 $\ell_2$ 范数 $\|g\|_2$。若该范数小于最大阈值 $M$，则保持 $g$ 不变；否则将 $g$ 按因子 $\dfrac{M}{\|g\|_2 + \varepsilon}$ 等比例缩小（其中加上极小常数 $\varepsilon$，如 $10^{-6}$，以保证数值稳定）。缩放后的梯度范数将略小于 $M$。

#### 题目（`gradient_clipping`）：实现梯度裁剪（1 分）

编写实现梯度裁剪的函数。函数应接收一个参数列表和一个最大 $\ell_2$ 范数阈值，并就地修改每个参数的梯度（`.grad`）。请使用 $\varepsilon = 10^{-6}$（PyTorch 默认值）。随后实现适配器 `[adapters.run_gradient_clipping]`，并确保通过 `uv run pytest -k test_gradient_clipping`。

---

## 5. 训练循环（Training loop）

现在终于可以把迄今为止构建的核心组件——分词后的数据、模型以及优化器——串联起来了。

### 5.1 数据加载器（Data Loader）

经过分词后的数据（例如你在 `tokenizer_experiments` 中准备好的数据）是一条完整的 Token 序列 $x = (x_1, \dots, x_n)$。即便原始数据由彼此独立的文档组成（如不同网页或源码文件），常见做法也是将它们全部拼接成一条长 Token 序列，并在文档之间插入分隔符（如 `<|endoftext|>` Token）。

数据加载器将这条长序列转化为批次数据流：每个批次包含 $B$ 条长度为 $m$ 的输入序列，以及与之配对的、同样长度为 $m$ 的下一 Token 目标序列。例如当 $B = 1, m = 3$ 时，`([x_2, x_3, x_4], [x_3, x_4, x_5])` 就是一个合法的批次样本。

以这种方式加载数据在多个方面极大简化了训练：首先，任意 $1 \le i \le n - m$ 都对应一条合法训练序列，随机采样极为简单；其次，所有训练序列长度完全一致，无需对输入进行填充（padding），有助于提高硬件利用率（也有利于增大批次大小 $B$）；最后，采样时无需将整个数据集完整载入内存，能够轻松应对超出物理内存容量的大型数据集。

#### 题目（`data_loading`）：实现数据加载（2 分）

- **交付物**：编写一个函数，接收 NumPy 整数数组 $x$（存储 Token ID）、`batch_size`、`context_length` 以及 PyTorch 设备字符串（例如 `'cpu'` 或 `'cuda:0'`），返回一对张量：采样得到的输入序列及其对应的下一 Token 目标序列。两个张量的形状均应为 `(batch_size, context_length)`，包含 Token ID，且均放置于指定的目标设备上。

要测试你的实现，请先完成测试适配器 `[adapters.run_get_batch]`，然后运行 `uv run pytest -k test_get_batch`。

<div class="callout" markdown="1">

**低资源设备提示：在 CPU 或 Apple Silicon 上加载数据**

如果你打算在 CPU 或 Apple Silicon 上训练语言模型，需要将数据移动到正确的设备（后续模型也应放置在相同设备上）。

在 CPU 上可使用 `'cpu'` 设备字符串，在 Apple Silicon（M 系列芯片）上可使用 `'mps'` 设备字符串。更多关于 MPS 的文档请参阅：

- [https://docs.pytorch.org/docs/stable/mps.html](https://docs.pytorch.org/docs/stable/mps.html)
- [https://docs.pytorch.org/docs/stable/notes/mps.html](https://docs.pytorch.org/docs/stable/notes/mps.html)
- [https://developer.apple.com/documentation/metalperformanceshaders](https://developer.apple.com/documentation/metalperformanceshaders)

</div>

如果数据集大到无法装入物理内存怎么办？我们可以借助 Unix 系统调用 `mmap`，将磁盘文件直接映射到虚拟内存地址空间，并在真正访问对应内存位置时才惰性加载文件内容——从而让程序“仿佛”把整个数据集都放在了内存里。NumPy 通过 `np.memmap`（若原数组是用 `np.save` 保存的，则可用 `np.load(..., mmap_mode='r')`）封装了这一机制，返回一个类似 NumPy 数组的对象，按需加载被索引的条目。在训练期间从数据集采样时，**务必使用内存映射模式加载数据集**（根据保存格式选用 `np.memmap` 或 `np.load(..., mmap_mode='r')`），并确保指定的 `dtype` 与所存数组完全匹配。建议显式校验内存映射读取的数据是否正常（例如检查其中是否包含超出预期词表范围的异常值）。

### 5.2 检查点保存与恢复（Checkpointing）

除了加载数据，我们还需要在训练过程中定期保存模型。在运行训练任务时，经常需要从因作业超时、机器故障等原因中途中断的训练处断点续训；即便训练一切顺利，我们也常常希望保留中间阶段的模型（例如用于事后研究训练动态，或对比训练不同阶段的生成样本）。

一个完整的检查点（checkpoint）应当包含恢复训练所需的全部状态：最基本的是恢复模型权重；如果使用有状态优化器（如 AdamW），还必须保存优化器状态（例如 AdamW 的一阶与二阶矩估计）；最后，为了无缝接续学习率调度器，还需要记录中断时的迭代步数。PyTorch 让这一切变得十分便捷：每个 `nn.Module` 都有返回所有可学习权重字典的 `state_dict()` 方法，以及用于恢复权重的配对方法 `load_state_dict()`；任何 `torch.optim.Optimizer` 也提供相同的一对方法。最后，`torch.save(obj, dest)` 可以将包含张量及普通 Python 对象（如整数）的字典转储到文件路径或类文件对象中，随后可通过 `torch.load(src)` 重新加载回内存。

#### 题目（`checkpointing`）：实现模型检查点机制（1 分）

实现以下两个函数以保存和加载检查点：

- `def save_checkpoint(model, optimizer, iteration, out)`：将 `model`、`optimizer` 和 `iteration` 的全部状态转储到路径或类文件对象 `out` 中。可通过模型和优化器的 `state_dict()` 方法获取状态，并用 `torch.save(obj, out)` 写出（PyTorch 同时支持路径与类文件对象）。常见做法是将 `obj` 组织为字典，但只要后续能正确加载，格式可自行决定。参数签名如下：
  - `model: torch.nn.Module`
  - `optimizer: torch.optim.Optimizer`
  - `iteration: int`
  - `out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]`
- `def load_checkpoint(src, model, optimizer)`：从 `src`（路径或类文件对象）加载检查点，恢复模型与优化器的状态，并返回检查点中保存的迭代步数 `iteration`。可使用 `torch.load(src)` 读取之前保存的内容，再调用模型与优化器的 `load_state_dict` 恢复各自状态。参数签名如下：
  - `src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]`
  - `model: torch.nn.Module`
  - `optimizer: torch.optim.Optimizer`

实现 `[adapters.run_save_checkpoint]` 与 `[adapters.run_load_checkpoint]` 适配器，并确保通过 `uv run pytest -k test_checkpointing`。

### 5.3 主训练循环脚本（Training loop）

现在是将前面实现的全部模块整合进主训练脚本的时候了。将各类超参数设计为易于配置的形式（例如通过命令行参数传入）会带来极大便利，因为后续你将反复启动大量不同配置的实验，研究各设计决策对训练的影响。

#### 题目（`training_together`）：端到端训练脚本整合（4 分）

- **交付物**：编写一个能够运行完整训练循环、在用户提供数据上训练模型的脚本。具体而言，建议训练脚本至少支持以下功能：
  - 能够灵活配置和控制各类模型与优化器超参数；
  - 使用 `np.memmap` 对大型训练集和验证集进行内存高效加载；
  - 将检查点序列化保存到用户指定路径；
  - 定期记录训练与验证集性能指标（例如输出到控制台，和/或接入 Weights and Biases 等外部日志服务<d-footnote>[wandb.ai](https://wandb.ai)</d-footnote>）。

---

## 6. 生成文本（Generating text）

具备模型训练能力之后，最后一块拼图是从训练好的语言模型中生成文本。回顾语言模型接收（可能带批次维度的）长度为 `sequence_length` 的整数序列，输出尺寸为 `(sequence_length, vocab_size)` 的矩阵，其中每一行对应预测该位置下一个 Token 的分布。下面我们编写若干函数将其转化为新序列的采样解码方案。

### Softmax

按标准约定，语言模型的输出是最后一层线性投影产生的 logits，因此需要先通过第 3.4.4 节公式 (10) 中的 `softmax` 将其转化为归一化概率分布。

### 解码（Decoding）

为了从模型生成文本（解码），我们向模型输入一段前缀 Token 序列（即提示词，prompt），让模型给出预测下一个 Token 的词表概率分布，然后从该分布中采样得到下一个输出 Token。

具体而言，单步解码接收序列 $x_{1\dots t}$，并按如下公式采样得到 Token $x_{t+1}$：

$$
P(x_{t+1} = i \mid x_{1\dots t}) = \frac{\exp(v_i)}{\sum_j \exp(v_j)} \tag{21}
$$

$$
v = \operatorname{TransformerLM}(x_{1\dots t})_t \in \mathbb{R}^{\text{vocab\_size}} \tag{22}
$$

其中 $\operatorname{TransformerLM}$ 是我们实现的语言模型，接收长度为 `sequence_length` 的序列并输出形状为 `(sequence_length, vocab_size)` 的矩阵；我们取该矩阵的最后一行（第 $t$ 个位置）作为下一 Token 预测 logits。

反复从上述单步条件分布中采样，并将新生成的 Token 追加到下一步解码的输入末尾，直至生成序列结束标记 `<|endoftext|>` 或达到用户指定的最大生成 Token 数，就构成了基础解码器。

### 解码技巧（Decoder tricks）

本作业中我们会训练较小规模的模型，而小模型有时会生成质量很低的文本。两种简洁的解码技巧可以有效改善生成质量：

1. **温度缩放（Temperature scaling）**：在 `softmax` 中引入温度参数 $\tau$，修改后的 `softmax` 为：

$$
\operatorname{softmax}(v, \tau)_i = \frac{\exp(v_i / \tau)}{\sum_{j=1}^{\text{vocab\_size}} \exp(v_j / \tau)} \tag{23}
$$

注意当 $\tau \to 0$ 时，$v$ 中最大分量占绝对主导地位，`softmax` 输出退化为集中在该最大分量上的独热（one-hot）向量（等价于贪心解码）。

2. **核采样 / Top-$p$ 采样（Nucleus / top-$p$ sampling）**：通过截断低概率尾部 Token 来修正采样分布。设 $q$ 是经（温度缩放后的）`softmax` 得到的词表概率分布，超参数为 $p$ 的核采样按如下分布生成下一个 Token：

$$
P(x_{t+1} = i \mid q) = \begin{cases} \dfrac{q_i}{\sum_{j \in V(p)} q_j} & \text{if } i \in V(p) \\[10pt] 0 & \text{otherwise} \end{cases} \tag{24}
$$

其中 $V(p)$ 是满足 $\sum_{j \in V(p)} q_j \ge p$ 的最小索引集合。计算 $V(p)$ 非常简便：只需先将概率分布 $q$ 按概率从大到小排序，依次选取概率最大的词表元素，直到累计概率达到目标阈值 $p$ 为止。

#### 题目（`decoding`）：解码生成（3 分）

- **交付物**：实现从语言模型解码生成文本的函数，建议支持以下特性：
  - 根据用户提供的提示词生成续写（即输入 $x_{1\dots t}$，循环采样直至遇到 `<|endoftext|>` Token）；
  - 允许用户控制最大生成 Token 数；
  - 给定温度值 $\tau$，在采样前对预测的下一 Token 分布应用 `softmax` 温度缩放；
  - 支持给定阈值 $p$ 的 Top-$p$ 采样 [A. Holtzman et al., 2020]（又称核采样）。

---

## 7. 实验与消融研究（Experiments）

现在可以将所有组件汇总起来，在预训练数据集上实际训练（小型）语言模型了。

### 7.1 如何开展实验与交付要求（How to Run Experiments and Deliverables）

理解 Transformer 各个架构组件设计动机的最佳方式，就是亲手修改它并亲自跑实验——实践经验无可替代。

为此，能够快速、一致地开展实验并做好实验记录至关重要。为了保证快速迭代，我们先在一个小规模模型（总参数量约 17M）和简单数据集（TinyStories）上运行大量实验。为了保证对照一致性，你将系统性地对组件做消融实验并扫描超参数；为了留存完整记录，需要提交你的实验日志以及每次实验对应的学习曲线。

为便于提交损失曲线，请务必定期评估验证集损失，并同时记录**梯度步数（gradient steps）**与**物理挂钟时间（wall-clock time）**。使用 Weights and Biases 等实验追踪工具会非常顺手。

#### 题目（`experiment_log`）：实验日志基础设施（3 分）

为你的训练与评估代码搭建实验追踪基础设施，能够按梯度步数和挂钟时间记录各次实验的配置与损失曲线。

- **交付物**：实验日志基础设施代码，以及针对本节后续所有实验题目整理的一份完整实验日志（记录你尝试过的全部实验与结果）。

### 7.2 TinyStories 实验

我们首先从非常简单的数据集 TinyStories [R. Eldan et al., 2023] 入手：模型在其上收敛迅速，能够清晰地观察到各种有趣现象。数据集下载方式见第 1 节。以下为该数据集中的一篇文本示例：

#### 示例（`tinystories_example`）：TinyStories 样本示例

> Once upon a time there was a little boy named Ben. Ben loved to explore the world around him. He saw many amazing things, like beautiful vases that were on display in a store. One day, Ben was walking through the store when he came across a very special vase. When Ben saw it he was amazed! He said, “Wow, that is a really amazing vase! Can I buy it?” The shopkeeper smiled and said, “Of course you can. You can take it home and show all your friends how amazing it is!” So Ben took the vase home and he was so proud of it! He called his friends over and showed them the amazing vase. All his friends thought the vase was beautiful and couldn’t believe how lucky Ben was. And that’s how Ben found an amazing vase in the store!

#### 7.2.1 超参数调优（Hyperparameter tuning）

下面先给出一组基础超参数作为起点，其余超参数需要你通过实验寻找合适的配置：

- **词表大小（`vocab_size`）**：`10000`。常见语言模型的词表大小在数万到数十万不等，你可以尝试调整该值并观察词表与模型行为的变化。
- **上下文长度（`context_length`）**：`256`。像 TinyStories 这样简单的数据集可能不需要很长的上下文，但在后续 OpenWebText 实验上你可能需要调整它。可以尝试改变该值，观察其对单步耗时和最终困惑度的影响。
- **`d_model`**：`512`。略小于许多小型 Transformer 论文中常用的 768，但能让训练更快。
- **`d_ff`**：`1344`。约等于 $\frac{8}{3} d_{\text{model}}$ 且为 64 的倍数，有利于 GPU 性能发挥。
- **RoPE 参数 $\Theta$**：`10000`。
- **层数与头数**：`4` 层，`16` 个注意力头。合起来大约包含 **17M 非嵌入参数**，属于相当轻量的 Transformer。
- **总处理 Token 数**：`327,680,000`（你的 `batch_size × total_step_count × context_length` 应大致等于该数值）。

你需要通过试错为以下其余超参数寻找良好的默认配置：学习率、学习率预热步数、AdamW 其他超参数（$\beta_1, \beta_2, \varepsilon$）以及权重衰减。部分典型取值可参考 D. P. Kingma et al. [22]。

#### 7.2.2 端到端运行（Putting it together）

现在你可以把全部环节贯通起来：加载训练好的 BPE 分词器，将训练数据集编码为 Token ID，送入自己编写的训练循环运行。**重要提示**：如果你的实现正确且高效，上述超参数配置在 **1 张 B200 GPU** 上的完整运行时间大约只需 **20–30 分钟**。如果运行耗时远超该范围，请排查数据加载、检查点保存或验证损失评估代码是否成了瓶颈，并确认模型计算是否已正确批处理。

#### 7.2.3 调试模型架构的实用技巧（Tips and tricks for debugging model architectures）

强烈建议熟练使用 IDE 内置调试器（如 VSCode 或 Zed），相比到处插 `print` 语句能节省大量时间；若使用纯文本编辑器，也可借助 `ipdb`。以下是调试神经网络架构时的几条有效实践：

- 开发任何神经网络架构时，常见的第一步是**在单个小批次（minibatch）上过拟合**。只要实现正确，你应当能够迅速把训练损失压到接近零。
- 在模型的各个组件中设置断点，检查中间张量的形状是否与预期完全一致。
- 监控激活值、模型权重和梯度的范数，确保没有出现梯度爆炸或梯度消失。

#### 题目（`learning_rate`）：调整学习率（2 B200 hrs，3 分）

学习率是最关键的超参数之一。基于你训练的基础模型，回答以下问题：

- **(a)** 对学习率进行超参数扫描，汇报各配置下的最终损失（若优化器发散则注明发散）。
  - **交付物**：对应多个学习率的学习曲线，并解释你的超参数搜索策略。
  - **交付物**：一个在 TinyStories 上每 Token 验证损失 **$\le 1.45$** 的模型。

<div class="callout" markdown="1">

**低资源设备提示：在 CPU 或 Apple Silicon 上缩短训练步数**

如果你在 `cpu` 或 `mps` 上运行，可以将总处理 Token 数缩减至 `40,000,000`，这已足以生成基本通顺的英文文本；同时可以将目标验证损失从 `1.45` 放宽至 `2.00`。

使用课程组参考实现及调优后的学习率，在配备 36 GB 内存的 Apple M4 Max 芯片上，我们设定 `batch_size × total_step_count × context_length = 32 × 5000 × 256 = 40,960,000` 个 Token：在 `cpu` 上耗时 1 小时 22 分钟，在 `mps` 上耗时 36 分钟；在第 5000 步达到验证损失 `1.80`。

额外建议：

- 当总训练步数为 $N$ 时，建议调整余弦学习率衰减调度器，使其恰好在第 $N$ 步完成衰减（达到最小学习率）。
- 在 `mps` 上**不要启用 TF32 核**，即不要像在 `cuda` 设备上那样调用：
  ```python
  torch.set_float32_matmul_precision('high')
  ```
  我们在 `mps`（PyTorch 2.9.0）上尝试开启 TF32 核时发现，后端有时会静默调用损坏的算子核，导致训练不稳定。
- 你可以通过 `torch.compile` 对模型进行 JIT 编译以加速训练：
  - 在 `cpu` 上编译模型：
    ```python
    model = torch.compile(model)
    ```
  - 在 `mps` 上可通过如下方式对反向传播做一定优化：
    ```python
    model = torch.compile(model, backend="aot_eager")
    ```
    截至 PyTorch 2.9.0，`mps` 尚不支持 Inductor 编译后端。

</div>

- **(b)** 业界经验常说最优学习率位于“稳定边缘”（at the edge of stability）。请探究学习率开始发散的临界点与你的最优学习率之间存在怎样的关系。
  - **交付物**：一组随学习率递增的学习曲线（至少包含一次发散运行），并分析其与收敛速度的关系。

接下来我们改变批次大小（batch size），观察其对训练的影响。批次大小十分重要——更大的批次允许 GPU 执行更大规模的矩阵乘法以提升硬件利用率，但是否批次大小总是越大越好？让我们通过实验来验证。

#### 题目（`batch_size_experiment`）：批次大小变化实验（1 B200 hr，1 分）

从 `1` 开始一路增大 `batch_size` 直至触及 GPU 显存上限，中间至少尝试若干档位（包括 `64` 和 `128` 等常见取值）。

- **交付物**：不同批次大小运行的学习曲线（必要时应重新调优学习率）。
- **交付物**：用几句话讨论你关于批次大小及其对训练影响的发现。

手握解码器之后，现在就可以用模型生成文本并检验其质量了！作为参考，你生成的文本质量至少应达到下面示例的水准。

#### 示例（`ts_generate_example`）：TinyStories 语言模型生成样本示例

> Once upon a time, there was a pretty girl named Lily. She loved to eat gum, especially the big black one. One day, Lily’s mom asked her to help cook dinner. Lily was so excited! She loved to help her mom. Lily’s mom made a big pot of soup for dinner. Lily was so happy and said, “Thank you, Mommy! I love you.” She helped her mom pour the soup into a big bowl. After dinner, Lily’s mom made some yummy soup. Lily loved it! She said, “Thank you, Mommy! This soup is so yummy!” Her mom smiled and said, “I’m glad you like it, Lily.” They finished cooking and continued to cook together. The end.

<div class="callout" markdown="1">

**低资源设备提示：在 CPU 或 Apple Silicon 上生成文本**

如果你采用了 40M Token 的低资源配置，模型生成的文本应已形似英语，但流畅度不如满血训练版本。以下是我们在 40M Token 上训练的 TinyStories 语言模型生成的示例输出：

> Once upon a time, there was a little girl named Sue. Sue had a tooth that she loved very much. It was his best head. One day, Sue went for a walk and met a ladybug! They became good friends and played on the path together.
>
> “Hey, Polly! Let’s go out!” said Tim. Sue looked at the sky and saw that it was difficult to find a way to dance shining. She smiled and agreed to help the talking!“
>
> As Sue watched the sky moved, what it was. She

</div>

以下是该题的精确要求与交付物说明：

#### 题目（`generate`）：生成文本（1 分）

使用你的解码器与训练好的检查点，汇报模型生成的文本。你可能需要调节解码器参数（温度、`top-p` 等）以获得流畅输出。

- **交付物**：至少 256 个 Token（或直到遇到首个 `<|endoftext|>` Token）的生成文本原文，以及对该输出流畅度的简短评价，并指出至少两个影响生成质量好坏的因素。

### 7.3 消融实验与架构修改（Ablations and architecture modification）

理解 Transformer 的最佳方式是动手修改架构并观察其行为变化。接下来我们开展几项简洁的消融与对比实验。

#### 消融实验 1：层归一化（layer normalization）

人们常说层归一化对 Transformer 训练稳定性至关重要，但也许我们想冒一次险——把每个 Transformer 块里的 RMSNorm 全部移除，看看会发生什么。

#### 题目（`layer_norm_ablation`）：移除 RMSNorm 并训练（0.5 B200 hrs，1 分）

从你的 Transformer 中移除所有 RMSNorm 层并重新训练。在之前的最优学习率下会发生什么？能否通过降低学习率恢复训练稳定？

- **交付物**：移除 RMSNorm 后的训练学习曲线，以及调优至最佳学习率时的学习曲线。
- **交付物**：几句话评述 RMSNorm 的作用与影响。

接下来我们考察另一项乍看似乎颇具随意性的层归一化选择。Pre-Norm Transformer 块定义为：

$$
z = x + \operatorname{MultiHeadSelfAttention}(\operatorname{RMSNorm}(x)) \tag{25}
$$

$$
y = z + \operatorname{FFN}(\operatorname{RMSNorm}(z)) \tag{26}
$$

这是对原始 Transformer 架构为数不多的“行业共识”级改动之一；原始论文采用的则是 **Post-Norm** 结构：

$$
z = \operatorname{RMSNorm}\bigl(x + \operatorname{MultiHeadSelfAttention}(x)\bigr) \tag{27}
$$

$$
y = \operatorname{RMSNorm}\bigl(z + \operatorname{FFN}(z)\bigr) \tag{28}
$$

让我们回退到 Post-Norm 方式，看看实验表现如何。

#### 题目（`pre_norm_ablation`）：实现 Post-Norm 并训练（0.5 B200 hrs，1 分）

将你的 Pre-Norm Transformer 实现改为 Post-Norm 版本并训练，观察结果变化。

- **交付物**：Post-Norm Transformer 与 Pre-Norm Transformer 对比的学习曲线。

由此可以看到，层归一化对 Transformer 行为有着重大影响，甚至仅仅改变层归一化的放置位置都举足轻重。

#### 消融实验 2：位置编码（position embeddings）

接下来我们探究位置编码对模型性能的影响。具体而言，我们将带有 RoPE 的基础模型与完全不加位置编码的模型（**NoPE**）进行对比。事实上，已有研究表明仅解码器 Transformer（即我们实现的带因果掩码的架构）在理论上无需显式位置编码也能推断出相对或绝对位置信息 [Y.-H. H. Tsai et al., 2019; A. Kazemnejad et al., 2023]。现在我们通过实证实验检验 NoPE 相比 RoPE 的表现。

#### 题目（`no_pos_emb`）：实现 NoPE（0.5 B200 hrs，1 分）

修改你带 RoPE 的 Transformer 实现，彻底移除位置编码信息，观察训练结果。

- **交付物**：对比 RoPE 与 NoPE 性能的学习曲线。

#### 消融实验 3：SwiGLU 对比 SiLU

接下来我们沿袭 N. Shazeer [20] 的研究思路，检验前馈网络中门控机制的重要性：将 SwiGLU 前馈网络与仅使用 SiLU 激活但无门控线性单元（GLU）的前馈网络进行对比：

$$
\operatorname{FFN}_{\text{SiLU}}(x) = W_2 \operatorname{SiLU}(W_1 x) \tag{29}
$$

回顾在 SwiGLU 实现中，我们将内部隐藏层维度设为约 $d_{\text{ff}} = \frac{8}{3} d_{\text{model}}$（同时保持 $d_{\text{ff}} \bmod 64 = 0$ 以充分利用 GPU Tensor Core）。在本消融基线中，你的 $\operatorname{FFN}_{\text{SiLU}}$ 应将 $d_{\text{ff}}$ 设为 $4 \times d_{\text{model}}$，使其总参数量与默认 SwiGLU 前馈网络（含三个而非两个权重矩阵）大致匹配。

#### 题目（`swiglu_ablation`）：SwiGLU 对比 SiLU（0.5 B200 hrs，1 分）

- **交付物**：在参数量近似匹配的条件下，对比 SwiGLU 与 SiLU 前馈网络性能的学习曲线。
- **交付物**：几句话讨论你的实验发现。

<div class="callout" markdown="1">

**低资源设备提示：GPU 资源有限的自学者可在 TinyStories 上测试修改**

在作业剩余部分中，我们将转向规模更大、噪声更多的网页抓取数据集（OpenWebText），尝试各类架构改进，并（可选地）向课程排行榜提交成绩。

在 OpenWebText 上将语言模型训练至输出流利耗时很长，因此我们建议 GPU 资源有限的自学者继续在 TinyStories 上测试各类模型改进（以验证集损失作为评估指标）。

</div>

### 7.4 在 OpenWebText 上运行实验（Running on OpenWebText）

现在我们转向一个更标准的、源自网页抓取的预训练数据集。课程同样以单个文本文件提供了 OpenWebText [A. Gokaslan et al., 2019] 的一个子集样本（获取方式见第 1 节）。

以下是 OpenWebText 中的一段文本示例。请注意，这里的文本比 TinyStories 真实、复杂且多样得多。建议你浏览一下训练集，对真实网页语料的样貌建立直观感受。

#### 示例（`owt_example`）：OpenWebText 样本示例

> Baseball Prospectus director of technology Harry Pavlidis took a risk when he hired Jonathan Judge.
>
> Pavlidis knew that, as Alan Schwarz wrote in *The Numbers Game*, “no corner of American culture is more precisely counted, more passionately quantified, than performances of baseball players.” With a few clicks here and there, you can find out that Noah Syndergaard’s fastball revolves more than 2,100 times per minute on its way to the plate, that Nelson Cruz had the game’s highest average exit velocity among qualified hitters in 2016 and myriad other tidbits that seem ripped from a video game or science fiction novel. The rising ocean of data has empowered an increasingly important actor in baseball’s culture: the analytical hobbyist.
>
> That empowerment comes with added scrutiny – on the measurements, but also on the people and publications behind them. With Baseball Prospectus, Pavlidis knew all about the backlash that accompanies quantitative imperfection. He also knew the site’s catching metrics needed to be reworked, and that it would take a learned mind – someone who could tackle complex statistical modeling problems – to complete the job.
>
> “He freaks us out.” Harry Pavlidis
>
> Pavlidis had a hunch that Judge “got it” based on the latter’s writing and their interaction at a site-sponsored ballpark event. […]

**注意**：在本实验中，你可能需要重新调优学习率、批次大小等超参数。

#### 题目（`main_experiment`）：OpenWebText 实验（2 B200 hrs，2 分）

使用与 TinyStories 相同的模型架构和总训练迭代次数，在 OpenWebText 上训练你的语言模型。该模型表现如何？

- **交付物**：语言模型在 OpenWebText 上的学习曲线。描述它与 TinyStories 损失之间的差异——我们应当如何解读这两种损失数值？
- **交付物**：OpenWebText 语言模型生成的文本（格式与 TinyStories 输出要求一致）。生成文本的流畅度如何？为什么在模型架构与计算预算完全相同的情况下，OpenWebText 的生成质量比 TinyStories 更差？

### 7.5 自主改进与排行榜挑战（Your own modification + leaderboard）

祝贺你走到这里，离全部完成只差最后一步！现在，你将尝试改进 Transformer 架构与训练方案，并在课程排行榜上检验自己的超参数和架构设计相比其他同学的表现。

#### 排行榜规则（Rules for the leaderboard）

除以下两条硬性约束外没有任何限制：

- **运行时间（Runtime）**：单次提交在单张 **B200** GPU 上的运行时间**不得超过 45 分钟**。若使用 SLURM 或 Modal，建议在提交脚本中显式强制执行该时间上限。
- **训练数据（Data）**：**仅允许**使用课程提供的 OpenWebText 训练数据集。

除此之外，你可以自由发挥任何创意。如果需要灵感，可以参考以下资源：

- 前沿开源大语言模型家族的设计，例如 Llama 3 [A. Grattafiori et al., 2024] 或 Qwen 2.5 [A. Yang et al., 2024]。
- **NanoGPT Speedrun** 仓库（`github.com/KellerJordan/modded-nanogpt`），社区成员在其中汇总了大量面向小规模语言模型预训练“速通”（speedrunning）的精彩改进。例如，一项可追溯至原始 Transformer 论文的常见修改是**权重绑定**（weight tying），即将输入嵌入层与输出嵌入层（LM head）的权重共享（参见 A. Vaswani et al. [8] 第 3.4 节与 A. Chowdhery et al. [16] 第 2 节）。如果尝试权重绑定，你可能需要减小嵌入层 / LM head 初始化的标准差。

在发起完整的 45 分钟训练之前，建议先在 OpenWebText 的小规模子集或 TinyStories 上快速验证你的改动。另外需要提醒的是：你在小规模排行榜上发现行之有效的某些技巧，未必能够泛化到更大尺度的预训练中。我们将在本课程的缩放定律（Scaling Laws）单元进一步探讨这一现象。

#### 题目（`leaderboard`）：排行榜挑战（10 B200 hrs，6 分）

遵循上述排行榜规则训练模型，目标是在 **0.75 B200-hours**（45 分钟）内最小化语言模型的验证集损失。

- **交付物**：记录到的最终验证集损失、一条横轴明确标注为物理挂钟时间且总时长小于 45 分钟的学习曲线，以及你所做全部改动的详细说明。排行榜提交至少需要击败 **5.0 损失**的朴素基线。提交地址：`github.com/stanford-cs336/assignment1-basics-leaderboard`。

---

## 参考文献（Bibliography）

- **[1]** R. Eldan and Y. Li, “TinyStories: How Small Can Language Models Be and Still Speak Coherent English?.” 2023.
- **[2]** A. Gokaslan, V. Cohen, E. Pavlick, and S. Tellex, “OpenWebText corpus.” 2019.
- **[3]** R. Sennrich, B. Haddow, and A. Birch, “Neural Machine Translation of Rare Words with Subword Units,” in *Proc. of ACL*, 2016.
- **[4]** C. Wang, K. Cho, and J. Gu, “Neural Machine Translation with Byte-Level Subwords.” 2019.
- **[5]** P. Gage, “A new algorithm for data compression,” *C Users Journal*, vol. 12, no. 2, pp. 23–38, Feb. 1994.
- **[6]** A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever, “Language Models are Unsupervised Multitask Learners.” 2019.
- **[7]** A. Radford, K. Narasimhan, T. Salimans, and I. Sutskever, “Improving Language Understanding by Generative Pre-Training.” 2018.
- **[8]** A. Vaswani et al., “Attention is All you Need,” in *Proc. of NeurIPS*, 2017.
- **[9]** T. Q. Nguyen and J. Salazar, “Transformers without Tears: Improving the Normalization of Self-Attention,” in *Proc. of IWSWLT*, 2019.
- **[10]** R. Xiong et al., “On Layer Normalization in the Transformer Architecture,” in *Proc. of ICML*, 2020.
- **[11]** J. L. Ba, J. R. Kiros, and G. E. Hinton, “Layer Normalization.” 2016.
- **[12]** H. Touvron et al., “LLaMA: Open and Efficient Foundation Language Models.” 2023.
- **[13]** B. Zhang and R. Sennrich, “Root Mean Square Layer Normalization,” in *Proc. of NeurIPS*, 2019.
- **[14]** A. Grattafiori et al., “The Llama 3 Herd of Models.” [Online]. Available: [https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)
- **[15]** A. Yang et al., “Qwen2.5 Technical Report,” *arXiv preprint arXiv:2412.15115*, 2024.
- **[16]** A. Chowdhery et al., “PaLM: Scaling Language Modeling with Pathways.” 2022.
- **[17]** D. Hendrycks and K. Gimpel, “Bridging Nonlinearities and Stochastic Regularizers with Gaussian Error Linear Units.” 2016.
- **[18]** S. Elfwing, E. Uchibe, and K. Doya, “Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning.” [Online]. Available: [https://arxiv.org/abs/1702.03118](https://arxiv.org/abs/1702.03118)
- **[19]** Y. N. Dauphin, A. Fan, M. Auli, and D. Grangier, “Language Modeling with Gated Convolutional Networks.” [Online]. Available: [https://arxiv.org/abs/1612.08083](https://arxiv.org/abs/1612.08083)
- **[20]** N. Shazeer, “GLU Variants Improve Transformer.” 2020.
- **[21]** J. Su, Y. Lu, S. Pan, B. Wen, and Y. Liu, “RoFormer: Enhanced Transformer with Rotary Position Embedding.” 2021.
- **[22]** D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” in *Proc. of ICLR*, 2015.
- **[23]** I. Loshchilov and F. Hutter, “Decoupled Weight Decay Regularization,” in *Proc. of ICLR*, 2019.
- **[24]** T. B. Brown et al., “Language Models are Few-Shot Learners,” in *Proc. of NeurIPS*, 2020.
- **[25]** J. Kaplan et al., “Scaling Laws for Neural Language Models.” 2020.
- **[26]** J. Hoffmann et al., “Training Compute-Optimal Large Language Models.” 2022.
- **[27]** A. Holtzman, J. Buys, L. Du, M. Forbes, and Y. Choi, “The Curious Case of Neural Text Degeneration,” in *Proc. of ICLR*, 2020.
- **[28]** Y.-H. H. Tsai, S. Bai, M. Yamada, L.-P. Morency, and R. Salakhutdinov, “Transformer Dissection: An Unified Understanding for Transformer's Attention via the Lens of Kernel,” in *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, K. Inui, J. Jiang, V. Ng, and X. Wan, Eds., Hong Kong, China: Association for Computational Linguistics, Nov. 2019, pp. 4344–4353. doi: `10.18653/v1/D19-1443`.
- **[29]** A. Kazemnejad, I. Padhi, K. Natesan, P. Das, and S. Reddy, “The Impact of Positional Encoding on Length Generalization in Transformers,” in *Thirty-seventh Conference on Neural Information Processing Systems*, 2023. [Online]. Available: [https://openreview.net/forum?id=Drrl2gcjzl](https://openreview.net/forum?id=Drrl2gcjzl)
