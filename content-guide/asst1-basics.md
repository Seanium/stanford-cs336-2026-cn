**Stanford CS336 Assignment 1（Version 26.0.3 · Spring 2026）交互精学指南**。本作业要求在不借助 `torch.nn.Linear`、`torch.nn.Embedding`、`F.softmax`、`F.cross_entropy` 与 `torch.optim.AdamW` 等高层封装的前提下，完全从零构建现代 Transformer 语言模型训练栈：涵盖 **Byte-level BPE 分词器**、**Pre-Norm / RMSNorm / SwiGLU / RoPE Transformer**、**交叉熵与 AdamW 优化器**、**Memmap 流式训练与解码管线**，以及 **TinyStories 消融实验**与 **45 分钟单卡 B200 OpenWebText 排行榜**。

---

## 1. 任务全景、代码契约与工程约束

### 1.1 四大编码模块与五大实验链路

```text
                       ┌───────────────────────────────────────────┐
                       │     tests/test_*.py ──► adapters.py       │
                       │     （只读单元测试）       （纯胶水层）      │
                       └─────┬──────────┬──────────┬──────────┬────┘
                             │          │          │          │
            ┌────────────────▼┐   ┌─────▼────┐   ┌─▼──────┐  ┌▼────────────┐
            │    BPE 模块     │   │ Transformer│  │ 损失/优化│  │ 训练与解码  │
            ├─────────────────┤   ├──────────┤   ├────────┤  ├─────────────┤
            │ train_bpe()     │   │ Linear   │   │ cross_ │  │ get_batch() │
            │  ├ 并行预分词    │   │ Embedding│   │ entropy│  │ (np.memmap) │
            │  └ 增量倒排堆    │   │ RMSNorm  │   │ AdamW  │  │ save/load_  │
            │ Tokenizer       │   │ SwiGLU   │   │ cosine │  │ checkpoint()│
            │  ├ encode()     │   │ RoPE     │   │ lr()   │  │ train loop  │
            │  ├ encode_iter()│   │ Softmax  │   │ clip_  │  │ decode()    │
            │  └ decode()     │   │ SDPA/MHA │   │ grad() │  │ (temp+top-p)│
            └────────┬────────┘   └─────┬────┘   └───┬────┘  └──────┬──────┘
                     │                  └────────────┴──────────────┘
                     ▼                               │
         TinyStories / OWT                           ▼
         序列化 uint16 Token 流 ──► TinyStories 基线 & 消融 ──► 45 分钟单卡 B200 榜单
```

| 维度 | 官方规范要求与工程细则 |
| :--- | :--- |
| **四大编码实现** | 1. Byte-level BPE 分词器（§2）；2. Transformer 语言模型（§3）；3. Cross-Entropy Loss 与 AdamW 优化器（§4）；4. 训练循环、Checkpointing 与文本解码（§5–§6） |
| **五大实验运行** | 1. TinyStories 训练 BPE；2. 语料编码为整数 ID 流；3. TinyStories 训练 LM；4. 采样生成与困惑度评估；5. OpenWebText 训练并提交排行榜 PR |
| **允许使用的 PyTorch 原语** | **禁止**使用 `torch.nn`、`torch.nn.functional`、`torch.optim` 中任何定义，**仅允许例外**：`torch.nn.Parameter`、`torch.nn` 容器类（`Module`、`ModuleList`、`Sequential` 等）、`torch.optim.Optimizer` 基类，以及其余基础 PyTorch 张量算子（如 `torch.nn.init.trunc_normal_`、`einops`/`einx`；在 SwiGLU 中明确允许使用 `torch.sigmoid` 保证数值稳定） |
| **代码目录与测试** | 仓库：`github.com/stanford-cs336/assignment1-basics`。核心代码写在 `cs336_basics/*`；`adapters.py` 仅作无逻辑胶水调用；禁止修改 `test_*.py` |
| **AI 工具政策** | 允许用于高层概念问答或查询底层 API 签名（需加载仓库提供的 `AGENTS.md` 或附带 prompt）；**禁止**使用编码智能体（Cursor Agents、Codex、Claude Code）或 AI 自动补全（Cursor Tab、GitHub Copilot）编写任何作业代码（普通函数名补全允许） |
| **提交产物** | 运行 `make_submission.sh`（注意排除大型数据与 Checkpoint 文件），向 Gradescope 提交排版后的 `writeup.pdf` 与 `code.zip`；排行榜以 PR 提交至 `github.com/stanford-cs336/assignment1-basics-leaderboard` |
| **数据集与低资源可行性** | 两个单文件纯文本语料：TinyStories（Eldan et al., 2023）与 OpenWebText（Gokaslan et al., 2019）。官方参考实现在 **Apple M4 Max（36 GB RAM）** 上可在 5 分钟内（MPS）或约 30 分钟（CPU）训出流畅小模型 |

<div class="intuition-box">
<div class="box-label">工程开发顺序与测试纪律</div>

按 **BPE** → **Linear / Embedding / RMSNorm / SwiGLU** → **RoPE / Softmax / SDPA / CausalMHA** → **Block / LM** → **CrossEntropy / AdamW / CosineLR / Clip** → **DataLoader / Checkpoint** 的依赖次序逐个打通 `uv run pytest -k ...`。切忌在底层组件未过单测前直接跑完整训练——静默广播错误或 RoPE 旋转配对错位往往不会报错，而是伪装成“模型收敛缓慢”。

</div>

---

## 2. Byte-Level BPE 分词器：编码基础、增量训练与流式编解码

Byte-level BPE（Sennrich et al., 2016；Wang et al., 2019）将任意 Unicode 字符串转为 UTF-8 字节流并在字节序列上迭代合并高频相邻对，兼顾**零未登录词（Zero OOV）**与**紧凑序列长度**（关联概念可对照 [Lecture 1 课程动机与 BPE 分词](../lec01-overview-tokenization/)）。

### 2.1 Unicode 标准与 UTF-8 字节表示

- **Unicode 码点空间**：截至 **Unicode 17.0**（2025 年 9 月发布），标准涵盖 **159,801** 个字符与 **172** 套文字系统。例如 `'s'` 的码点为 `115`（`U+0073`），`'牛'` 的码点为 `29275`（`ord('牛') == 29275`，`chr(29275) == '牛'`）。
- **为什么不直接在码点上训练词表**：约 15 万项的基础词表过于庞大且高度稀疏，大量生僻字符在语料中极少出现。
- **UTF-8 编码的优势**：Unicode 定义了 UTF-8、UTF-16、UTF-32 三种编码，其中 **UTF-8 占据超过 98% 的互联网网页**。它将 21 位码点映射为 0–255 的字节序列，把初始词表压缩为闭集 **256 项**。注意**一个字节并不等价于一个字符**：

```python
test_string = "hello! こんにちは!"
utf8_encoded = test_string.encode("utf-8")
# b'hello! \xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf!'
len(test_string)   # 13 个 Unicode 字符
len(utf8_encoded)  # 23 个 UTF-8 字节（每个日文假名占 3 字节）
```

{% details 习题精解：unicode1（1 分）与 unicode2（3 分）逐问解析 %}

#### `Problem (unicode1)`：空字符 `chr(0)` 的行为
- **(a) 返回字符**：`chr(0)` 返回 Unicode 空控制字符 **NULL**（`U+0000`，即 `'\x00'`）。
- **(b) `__repr__()` 与 `print()` 差异**：`repr(chr(0))` 返回可见的转义字面量 `"'\\x00'"`，而 `print(chr(0))` 向标准输出写入不可见的零字节，终端上不显示任何可见符号。
- **(c) 出现在文本中的效果**：`"this is a test" + chr(0) + "string"` 的字符串长度为 `21`（包含该不可见字符），在交互式回显中显示为 `'this is a test\x00string'`，而 `print(...)` 打印出来视觉上拼接为 `this is a teststring`。

#### `Problem (unicode2)`：UTF-8 编码机制与解码陷阱
- **(a) 为何优先选用 UTF-8 而非 UTF-16 / UTF-32？**
  1. **序列紧凑度**：ASCII 字符在 UTF-8 中仅占 1 字节，而在 UTF-16/UTF-32 中分别占 2 字节和 4 字节，且高位填充大量 `0x00` 字节，导致拉丁文本和代码的原始字节序列长度膨胀 $2\times$–$4\times$，浪费大量 BPE 合并预算去吸收零字节；
  2. **生态兼容性**：超过 98% 的网页文本原生采用 UTF-8，无大小端字节序（Endianness / BOM）歧义。
- **(b) 为何逐字节解码函数 `decode_utf8_bytes_to_str_wrong` 是错误的？**
  ```python
  def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
      return "".join([bytes([b]).decode("utf-8") for b in bytestring])
  ```
  - **错误根因**：UTF-8 是 1–4 字节变长编码，任何非 ASCII 字符（码点 $\ge \text{U+0080}$）都由首字节（`110xxxxx` / `1110xxxx` / `11110xxx`）与若干续字节（`10xxxxxx`）共同组成，单独一个字节不是合法的 UTF-8 序列。
  - **反例**：输入 `"牛".encode("utf-8")`（即 `b'\xe7\x89\x9b'`）或 `"こんにちは".encode("utf-8")` 时，循环第一轮执行 `bytes([0xe7]).decode("utf-8")` 即直接抛出 `UnicodeDecodeError`。
- **(c) 无法解码为任何 Unicode 字符的 2 字节序列**：
  - 例如 `b'\xc0\xaf'`（非法过长编码，UTF-8 规范禁止用 2 字节编码 ASCII 字符 `'/'`，且首字节 `0xC0`、`0xC1` 永不合法）、`b'\x80\x80'`（两个孤立的续字节 `10xxxxxx`，缺少引导首字节）或 `b'\xff\xfe'`（`0xF5`–`0xFF` 在 UTF-8 中全部非法）。

{% enddetails %}

### 2.2 子词权衡与 BPE 训练三阶段

纯字节级分词虽然消除 OOV，但会将 10 词句子拉长至 50+ Token，既线性/二次方放大 Transformer 计算量，又拉长上下文远程依赖。字节级 BPE 通过把高频连续字节（如 `b'the'`）折叠为单个词元，在词表规模与序列压缩率之间取得最优平衡。训练过程分为三步：

1. **词表初始化（Vocabulary Initialization）**：建立双向映射 `vocab: dict[int, bytes]`，初始包含全部 256 个单字节（`0..255`）及用户指定的特殊 Token（如 `<|endoftext|>`）。最终词表大小上限为 `vocab_size`，因此最多执行 $\text{vocab\_size} - 256 - |\text{special\_tokens}|$ 轮合并。
2. **预分词（Pre-tokenization）**：
   - 若直接跨全文统计字节对，每轮合并都要扫描全量语料，且会产生仅标点不同的冗余变体（如 `dog!` 与 `dog.` 占据完全不同的 Token ID，割裂语义共享）。
   - 早期 Sennrich 原始实现及 SentencePiece（Llama 1/2）仅按空格切分；现代主流采用 **GPT-2 正则预分词器**（取自 `tiktoken` PR #234）：
     ```python
     import regex as re
     PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
     # 示例："some text that i'll pre-tokenize"
     # -> ['some', ' text', ' that', ' i', "'ll", ' pre', '-', 'tokenize']
     ```
   - 代码中务必使用 `re.finditer(PAT, text)` 流式迭代构建 `pretoken -> count` 频次表，避免 `re.findall` 一次性物化巨型列表撑爆内存。
   - **硬边界约束**：合并**绝不跨越预分词边界**；同时因空格与标点本身已是词表中的合法字节，字节级 BPE **不需要**原始论文中的显式词尾标记（End-of-Word Token）。
3. **迭代计算 BPE 合并与平局规则（Compute Merges）**：
   - 每轮统计所有预分词内部相邻词元对的总频次，将最高频对 $(A, B)$ 合并为新词元 $AB$ 并加入词表。
   - **确定性平局打破（Tie-breaking）**：当多个字节对频次相同时，**必须选择字典序更大（lexicographically greater）的字节对**，例如：
     ```python
     max([("A", "B"), ("A", "C"), ("B", "ZZ"), ("BA", "A")])  # -> ('BA', 'A')
     ```
4. **特殊 Token 处理（Special Tokens）**：如 `<|endoftext|>` 用于标记文档边界，在编码时必须保持原子不可拆分；在训练预分词前必须先将其作为分隔符切分语料，**既阻止跨文档合并，又不让特殊 Token 自身参与合并统计**。

<div class="formula-card">
<div class="box-label">经典手算示例 · Sennrich 语料 6 轮 BPE 推导（bpe_example）</div>

给定语料：`5× low`、`2× lower`、`3× widest`、`6× newest`，特殊 Token 为 `<|endoftext|>`（本例简化为按空格预分词）：

- **初始频次表**（`dict[tuple[bytes, ...], int]`）：`{(l,o,w): 5, (l,o,w,e,r): 2, (w,i,d,e,s,t): 3, (n,e,w,e,s,t): 6}`
- **第 1 轮字节对频次**：`{lo: 7, ow: 7, we: 8, er: 2, wi: 3, id: 3, de: 3, es: 9, st: 9, ne: 6, ew: 6}`。`('e','s')` 与 `('s','t')` 并列最高（9 次），按字典序更大规则选择 **`('s', 't')`** → 更新为 `(w,i,d,e,st): 3`、`(n,e,w,e,st): 6`。
- **第 2 轮**：`('e', 'st')` 频次 9 最高 → 合并为 `est`。
- **完整 12 轮合并序列**：`['s t', 'e st', 'o w', 'l ow', 'w est', 'n e', 'ne west', 'w i', 'wi d', 'wid est', 'low e', 'lowe r']`。
- **取前 6 轮合并结果**：词表新增 `[st, est, ow, low, west, ne]`，此时单词 `newest` 被分词为 **`[ne, west]`**。

</div>

下面通过交互实验室逐步执行 BPE 合并。建议点击“**下一步合并**”从 Step 0 推进至 Step 7，重点观察：(1) 每步选中的最高频相邻对如何同步折叠所有出现位置；(2) Token 总数从 30 逐步压缩时，**压缩比**（Bytes/Token）的非线性跃升规律。

<div data-widget="cs336-bpe-lab"></div>

### 2.3 工业级 BPE 训练优化：从数小时降维到分钟级

在 OpenWebText（`vocab_size = 32,000`，需执行 $M \approx 3.17 \times 10^4$ 次合并）上，若每轮重新遍历全部 $W$ 个唯一预分词（平均长度 $L$），朴素算法复杂度高达 $O(M \cdot W \cdot L) \sim 10^{11}$ 级操作，纯 Python 耗时数小时。核心优化来自两条正交路径：

1. **多进程并行预分词（Parallel Pre-tokenization）**：
   - 使用 `multiprocessing` 并将文件按 `pretokenization_example.py` 提供的 `find_chunk_boundaries(..., b"<|endoftext|>")` 在文档边界处分块（保证分块切点绝不拆断任何待合并词元）。
   - 每个 Worker 内**先按特殊 Token 切分再跑 `PAT`**：用 `re.split("|".join(map(re.escape, special_tokens)), chunk)`（注意 `re.escape` 转义 `|` 等正则元字符），仅对普通文本段执行 `regex.finditer(PAT, seg)`，返回局部 `Counter[bytes, int]` 给主进程归并（测试由 `test_train_bpe_special_tokens` 校验）。
2. **增量倒排索引 + 惰性最大堆（Incremental Indexing + Lazy Max-Heap）**：
   - 合并 $(A, B) \to AB$ 时，**只有包含 $(A, B)$ 的预分词**内部相邻对频次会变化，其余 99.9%+ 的词完全不受影响。
   - 维护四套结构：`word_seqs`（每个唯一预分词的 Token 序列）、`word_freqs`（词频）、`pair_counts`（全局字节对频次）、`pair_to_words`（倒排集合：字节对 $\to$ 含该对的预分词 ID）。
   - 用惰性最大堆取最大频次对，出堆时校验 `freq == pair_counts[pair]` 跳过过期条目。**注意平局方向陷阱**：Python `heapq` 是最小堆，直接存 `(-freq, pair)` 会在频次相等时弹出字典序**最小**的对，与规范相反！必须自定义比较器：

```python
class _MaxHeapItem:
    __slots__ = ("freq", "pair")
    def __init__(self, freq: int, pair: tuple[bytes, bytes]):
        self.freq = freq
        self.pair = pair
    def __lt__(self, other: "_MaxHeapItem") -> bool:
        if self.freq != other.freq:
            return self.freq > other.freq
        return self.pair > other.pair  # 频次相同时，字典序更大者优先出堆
```

- **性能剖析与下采样策略（Low-Resource Tips）**：使用 `cProfile` 或 `py-spy` 定位真实热点；调试阶段先在 TinyStories 验证集（22K 文档，仅为训练集 2.12M 文档的 1%）上验证瓶颈与正确性。若选做 C++/Rust 扩展（`cppyy` / `nanobind` / `PyO3`），需注意多数原生正则引擎对 GPT-2 负向前瞻支持不佳（Oniguruma 可用，但 Python `regex` 包往往更快），且需避免 Python 与原生内存间的多余拷贝。

| 作业题目与分值 | 核心接口 / 交付要求 | 测试命令与资源上限 |
| :--- | :--- | :--- |
| **`train_bpe`**（15 分） | `train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]`（`merges` 严格按创建顺序排列） | 适配 `adapters.run_train_bpe`；`uv run pytest tests/test_train_bpe.py` |
| **`train_bpe_tinystories`**（2 分） | `vocab_size = 10,000`，含 `<|endoftext|>`，序列化词表与合并表；记录耗时/内存、最长 Token 合理性及 Profile 耗时热点 | $\le 30\text{ min}$（无 GPU，多进程提示 **$< 2\text{ min}$**），$\le 30\text{ GB RAM}$ |
| **`train_bpe_expts_owt`**（2 分） | OpenWebText 上 `vocab_size = 32,000`；检查最长 Token，对比 TinyStories 与 OpenWebText 词表分布差异 | $\le 12\text{ hours}$（无 GPU），$\le 100\text{ GB RAM}$ |

### 2.4 BPE 编码、解码、流式内存控制与分词实验

**编码流程**（`encode`）与训练镜像对应：
1. 若存在 `special_tokens`，先按**长度降序**构建捕获组正则 `("(" + "|".join(re.escape(t) for t in sorted(special_tokens, key=len, reverse=True)) + ")")` 切分文本——防止如 `["<|endoftext|>", "<|endoftext|><|endoftext|>"]` 发生短前缀抢先匹配；
2. 对普通文本段用 `PAT` 预分词并转为 UTF-8 单字节序列，各预分词独立处理；
3. 按训练时的**创建顺序**应用合并规则。在 `__init__` 中预构建 `merge_ranks: dict[tuple[bytes, bytes], int]`（映射对到创建序号 `0..M-1`），每轮仅从当前预分词内存在的相邻对中选 `rank` 最小者合并（避免每次线性扫描全部 32,000 条规则）。

**手算示例（`bpe_encoding`）**：输入 `'the cat ate'`，词表 `{0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't', 6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'}`，合并序 `[(b't',b'h'), (b' ',b'c'), (b' ',b'a'), (b'th',b'e'), (b' a',b't')]`：
- 预分词得 `['the', ' cat', ' ate']`；
- `'the'`：`[b't', b'h', b'e']` $\xrightarrow{(t,h)}$ `[b'th', b'e']` $\xrightarrow{(th,e)}$ `[b'the']` $\to$ `[9]`；
- `' cat'`：`[b' ', b'c', b'a', b't']` $\xrightarrow{(\text{' '}, c)}$ `[b' c', b'a', b't']` $\to$ `[7, 1, 5]`；
- `' ate'`：`[b' ', b'a', b't', b'e']` $\xrightarrow{(\text{' '}, a)}$ `[b' a', b't', b'e']` $\xrightarrow{(\text{' a'}, t)}$ `[b' at', b'e']` $\to$ `[10, 3]`；
- 最终输出：`[9, 7, 1, 5, 10, 3]`。

**解码流程（`decode`）**：按 ID 查表取出 `bytes` 并拼接为完整字节串后，调用 `.decode("utf-8", errors="replace")`。因任意整数 ID 序列可能拼出非法 UTF-8 字节，`errors="replace"` 会自动将其替换为官方替换符 **`U+FFFD`**（``）。

**`Tokenizer` 推荐类接口（`Problem tokenizer`，15 分，适配 `adapters.get_tokenizer`，测试 `uv run pytest tests/test_tokenizer.py`）**：
- `__init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None)`（若特殊 Token 不在词表中则追加）
- `@classmethod from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None)`
- `encode(self, text: str) -> list[int]`
- `encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]`：惰性生成器，实现大文件**常数级 $O(1)$ 内存**流式编码，并确保跨块边界不会拆断 Token。
- `decode(self, ids: list[int]) -> str`

**分词器基准实验（`Problem tokenizer_experiments`，4 分）**：
- **(a) 压缩率测量**：各采样 10 篇 TinyStories 与 OpenWebText 文档，用各自训练好的 10K 与 32K 分词器编码并计算压缩比（$\text{bytes/token}$）。
- **(b) 跨域失配退化**：用 TinyStories（10K）分词器编码 OpenWebText 样本——由于儿童故事词表缺乏新闻、技术、代码与专有名词子词，大量词汇被迫退化为碎片化短子词甚至单字节，压缩比显著下降（Token 膨胀）。
- **(c) 吞吐与 The Pile 估算**：实测分词器吞吐（$\text{bytes/s}$），推算编码 825 GB The Pile 数据集所需时间（$t = 825 \times 10^9 / \text{throughput}$）。
- **(d) 为何序列化为 `np.uint16`**：无符号 16 位整型表示范围为 $0 \text{–} 65{,}535$（$2^{16}-1$），完整覆盖 10,000 与 32,000 词表 ID；相比默认 `int64`（8 字节），每个 Token 仅占 2 字节，直接节省 **75% 磁盘、内存与页缓存带宽**。

{% details 工程排错清单：BPE 训练分叉、自重叠计数与 < 1 MB 流式编码 %}

1. **合并第 10 步左右 `merges != reference_merges`（自重叠 Off-by-One）**：
   当预分词内含相邻重复字节（如 `b'aaa'` 合并 `('a', 'a')`，或 `(A, B, A, B)`）时，若尝试边修改序列边局部加减相邻对计数极易出错。最稳妥的增量范式是对含 `(A, B)` 的每个预分词 `wid` 执行三步原子操作：**全量减去旧序列所有相邻对的 `word_freqs[wid]`** $\to$ **生成合并后新序列** $\to$ **全量加上新序列所有相邻对的 `word_freqs[wid]` 并更新 `pair_to_words` 与堆**。
2. **`test_encode_iterable_memory_usage` 与跨行正则断行**：
   Linux 测试会通过 `RLIMIT_AS` 限制流式编码增量内存（切忌 `"".join(iterable)`）。但若简单逐行调用 `encode(line)`，`PAT` 中的 `\s+(?!\S)` 对连续换行符（如 `\n\nHello`）敏感，会导致与全量编码结果不同。应维护固定大小（如 64 KB）的滑动文本缓冲，每次仅消费到安全切分边界（留出尾部未定空白/特殊前缀待下一块拼接），EOF 时清空全部余量。

{% enddetails %}

---

## 3. Transformer 语言模型架构：张量契约、数学推导与模块实现

### 3.1 端到端数据流与 Pre-Norm 架构

语言模型接收形状为 `(batch_size, sequence_length)` 的整型 Token ID 张量，经 Input Embedding、$L$ 层相同的 **Pre-Norm Transformer Block**、最终 **Final RMSNorm** 及线性输出头（LM Head），输出形状为 `(batch_size, sequence_length, vocab_size)` 的下一个词未归一化 logits：

```text
  Token IDs: (B, S)
         │
         ▼
  ┌─────────────────────────┐
  │    Token Embedding      │  W_emb: (V, d_model)
  └────────────┬────────────┘  ──► (B, S, d_model)
               │
               ▼  × num_layers（Pre-Norm Transformer Block）
  ┌──────────────────────────────────────────────────────────┐
  │  x ──┬──► RMSNorm ──► Causal MHA (含 RoPE) ──► (+) ──► z │
  │      └──────────────── 残差直通 ────────────────┘        │
  │  z ──┬──► RMSNorm ──► SwiGLU FFN           ──► (+) ──► y │
  │      └──────────────── 残差直通 ────────────────┘        │
  └────────────┬─────────────────────────────────────────────┘
               │
               ▼
  ┌─────────────────────────┐
  │     Final RMSNorm       │  Pre-Norm 必需：稳定最终残差流尺度
  └────────────┬────────────┘
               ▼
  ┌─────────────────────────┐
  │   LM Head (Linear 无偏置)│  W_lm: (V, d_model) ──► logits: (B, S, V)
  └─────────────────────────┘
```

与原始 Vaswani et al. (2017) 将归一化放在残差相加之后的 **Post-Norm** 不同，**Pre-Norm**（Nguyen & Salazar, 2019；Xiong et al., 2020）保留了一条从输入嵌入直达顶层的无归一化**洁净残差流（Clean Residual Stream）**，前向与反向梯度均沿恒等通路无衰减传播，成为 GPT-3、LLaMA、PaLM 等现代大模型的标准范式。也正因残差流本身未经层末归一化，堆叠完 `num_layers` 个块后必须在 LM Head 前额外施加一次 **Final RMSNorm**。

### 3.2 批处理维度、Einsum 记法与内存行主序约定

Transformer 中大量算子天然带有多个前端**类批维度（Batch-like Dimensions）**：批样本维度 `batch`、逐位置共享的 `sequence` 维度，以及多头注意力中相互独立的 `num_heads` 维度。

- **行主序（Row-Major）与列向量记法的转换**：C / NumPy / PyTorch 采用行主序，批维度放在最前面；数学公式习惯用列向量写线性变换，两者对应关系如下：
  - **行向量形式（公式 1）**：$y = x W^\top$，其中 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$、$x \in \mathbb{R}^{1 \times d_{\text{in}}}$，批处理直接扩展为 $X \in \mathbb{R}^{\text{batch} \times d_{\text{in}}}$。
  - **列向量形式（公式 2）**：$y = W x$，批处理需将 batch 置于末维（$\tilde{X} \in \mathbb{R}^{d_{\text{in}} \times \text{batch}}$，对应 Fortran/Matlab/Julia 的列主序约定）。
- **用 `einops` / `einx` 消除转置与 `view` 错位**：einsum 记法天然自文档化并兼容任意前置批维度（`...`），推荐配合 `jaxtyping` 类型标注使用（详见 [Lecture 2 PyTorch 与资源核算](../lec02-pytorch-accounting/)）：

```python
from einops import rearrange, einsum

# 1. 支持任意前置批维度的线性层（无需手动思考 W 是否转置）
Y = einsum(D, W, "... d_in, d_out d_in -> ... d_out")

# 2. 广播缩放（无需手写多个 unsqueeze / rearrange）
dimmed = einsum(images, dim_by, "b h w c, k -> b k h w c")

# 3. 逐通道全像素线性混合（替代多层 view + transpose）
ch_first = rearrange(channels_last, "b h w c -> b c (h w)")
mixed    = einsum(ch_first, B, "b c p_in, p_out p_in -> b c p_out")
out      = rearrange(mixed, "b c (h w) -> b h w c", h=height, w=width)
```

### 3.3 参数初始化方差推导与基础模块（Linear / Embedding）

<div class="formula-card">
<div class="box-label">数学推导 · 为什么 Linear 用 $\sqrt{2/(d_{\text{in}}+d_{\text{out}})}$ 而 Embedding 用 $\sigma = 1$？</div>

- **Linear 权重（截断 Xavier/Glorot 正态分布）**：$\mathcal{N}\!\left(0,\; \sigma^2 = \frac{2}{d_{\text{in}} + d_{\text{out}}}\right)$，截断于 $[-3\sigma, 3\sigma]$。
  设输入各分量独立同分布且 $\mathbb{E}[x_i] = 0, \text{Var}(x_i) = 1$，权重独立满足 $\text{Var}(W_{ji}) = \sigma^2$。前向输出 $y_j = \sum_{i=1}^{d_{\text{in}}} W_{ji} x_i$ 的方差为：
  $$\text{Var}(y_j) = \sum_{i=1}^{d_{\text{in}}} \text{Var}(W_{ji})\text{Var}(x_i) = d_{\text{in}} \sigma^2$$
  同理，反向传播梯度 $\frac{\partial \mathcal{L}}{\partial x_i} = \sum_{j=1}^{d_{\text{out}}} W_{ji} \frac{\partial \mathcal{L}}{\partial y_j}$ 满足方差放大倍数 $d_{\text{out}} \sigma^2$。取前向保方差（$1/d_{\text{in}}$）与反向保方差（$1/d_{\text{out}}$）的调和平均即得 $\sigma^2 = \frac{2}{d_{\text{in}} + d_{\text{out}}}$；$\pm 3\sigma$ 截断防止高斯长尾在初始步引发 Loss 尖峰。
- **Embedding 权重**：$\mathcal{N}(0, 1)$，截断于 $[-3, 3]$。查表本质是 one-hot 索引，**不存在对 $V$ 维的求和**；取 $\sigma = 1$ 使初始嵌入激活天然具备单位方差。
  - **Weight Tying 陷阱（§7.5）**：若将 Embedding 与 LM Head 共享权重，LM Head 计算 $x W_{\text{emb}}^\top$ 会对 $d_{\text{model}}$ 维求和，导致初始 logits 方差膨胀至 $d_{\text{model}} \cdot 1^2$（$d=512$ 时标准差达 $22.6$），Softmax 瞬间饱和！启用 Weight Tying 时必须把初始化标准差显著缩小（如 $1/\sqrt{d_{\text{model}}}$ 或 $0.02$）。
- **RMSNorm 增益 $g$**：初始化为全 1 向量 $\mathbf{1}$，保证初始步为恒等缩放。

</div>

实现全部使用 `torch.nn.init.trunc_normal_`：
- **`Linear`（`Problem linear`，1 分，`adapters.run_linear`，`test_linear`）**：继承 `nn.Module`，**无偏置项**（遵循现代 LLM 惯例）；权重必须以形状 `(out_features, in_features)` 的 $W$（而非 $W^\top$）封装为 `nn.Parameter`；支持 `device` 与 `dtype` 参数；前向计算 $y = W x$。
- **`Embedding`（`Problem embedding`，1 分，`adapters.run_embedding`，`test_embedding`）**：继承 `nn.Module`，权重矩阵形状为 `(num_embeddings, embedding_dim)`（`d_model` 在末维），封装为 `nn.Parameter`；`forward(token_ids)` 使用 `LongTensor` 直接索引查表输出 `(batch_size, sequence_length, d_model)`。

### 3.4 RMSNorm：数值公式与低精度上溢防护

RMSNorm（Zhang & Sennrich, 2019；LLaMA 采用）省去 LayerNorm 的减均值操作，仅按均方根重标定向量 $a \in \mathbb{R}^{d_{\text{model}}}$（公式 4）：

$$\text{RMSNorm}(a_i) = \frac{a_i}{\text{RMS}(a)}\, g_i, \qquad \text{RMS}(a) = \sqrt{\frac{1}{d_{\text{model}}} \sum_{i=1}^{d_{\text{model}}} a_i^2 + \varepsilon}$$

其中 $g \in \mathbb{R}^{d_{\text{model}}}$ 为可学习增益，默认 $\varepsilon = 10^{-5}$。

<div class="intuition-box">
<div class="box-label">硬件精度陷阱 · 为何 RMSNorm 必须强制提升至 FP32？</div>

1. **FP16 平方上溢**：FP16 最大有限正数为 $65{,}504$。深层 Pre-Norm 残差流极易出现 $|a_i| > 256$，此时 $a_i^2 > 65{,}536$ 直接溢出为 `inf`，导致输出瞬间变为 `0` 或 `NaN`。
2. **BF16 累加吞噬（Swamping）**：BF16 仅有 7 位尾数（机器精度 $\approx 2^{-7} \approx 7.8 \times 10^{-3}$），对 512–1600 维平方和顺序累加时，小分量会被大分量舍入丢弃。

因此 `RMSNorm.forward`（`Problem rmsnorm`，1 分，`adapters.run_rmsnorm`，`test_rmsnorm`）必须按以下契约执行：先记录 `in_dtype = x.dtype`，执行 `x = x.to(torch.float32)` 完成平方、均值、开方与乘以 $g$ 后，再 `return result.to(in_dtype)`。

</div>

### 3.5 SwiGLU 前馈网络：门控机制与硬件维度对齐

现代 LLM（Llama 3、Qwen 2.5、PaLM）采用 **SwiGLU**（Shazeer, 2020）替代原始 ReLU FFN，融合了平滑激活 **SiLU / Swish**（公式 5）与**门控线性单元 GLU**（Dauphin et al., 2017，公式 6），同样去除全部偏置项（公式 7）：

$$\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}, \qquad \text{GLU}(x, W_1, W_2) = \sigma(W_1 x) \odot W_2 x$$

$$\text{FFN}_{\text{SwiGLU}}(x) = W_2\!\left(\text{SiLU}(W_1 x) \odot W_3 x\right)$$

其中 $W_1, W_3 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$，$W_2 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$（实现时允许直接调用 `torch.sigmoid` 保证稳定；`Problem positionwise_feedforward`，2 分，`adapters.run_swiglu`，`test_swiglu`）。

- **为何取 $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$ 且对齐 64 的倍数？**
  原始两矩阵 FFN（$d_{\text{ff}} = 4 d_{\text{model}}$）参数量为 $2 \cdot d_{\text{model}} \cdot (4 d_{\text{model}}) = 8 d_{\text{model}}^2$；SwiGLU 包含三个权重矩阵（$W_1, W_2, W_3$），令总参数量相等：
  $$3 \cdot d_{\text{model}} \cdot d_{\text{ff}} = 8 d_{\text{model}}^2 \implies d_{\text{ff}} = \frac{8}{3}\, d_{\text{model}}$$
  工程上向上/就近取 **64 的整数倍**（如 $d_{\text{model}}=512 \to 1344$，$d_{\text{model}}=1600 \to 4288$），使矩阵分块完美契合 GPU Tensor Core 的 Warp 矩阵指令尺寸。需要保持经验主义视角——正如 Shazeer 论文中的名言：*"We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence."*

### 3.6 RoPE 旋转位置编码：相对位置正交性推导与配对约定

RoPE（Su et al., 2021）对位置 $i$ 的查询向量 $q^{(i)} \in \mathbb{R}^{d_k}$ 与位置 $j$ 的键向量 $k^{(j)} \in \mathbb{R}^{d_k}$ 分别施加无参数分块对角正交旋转矩阵 $R^i$、$R^j$（公式 8–9）。每对相邻二维分量按旋转角 $\theta_{i,k} = \frac{i}{\Theta^{(2k-2)/d_k}}$（1-indexed $k \in \{1, \dots, d_k/2\}$；0-indexed $k' \in \{0, \dots, d_k/2 - 1\}$ 时 $\theta_{i,k'} = i \cdot \Theta^{-2k'/d_k}$）做平面旋转：

$$R^i_k = \begin{pmatrix} \cos\theta_{i,k} & -\sin\theta_{i,k} \\ \sin\theta_{i,k} & \cos\theta_{i,k} \end{pmatrix}, \qquad R^i = \operatorname{block\_diag}\!\left(R^i_1,\; R^i_2,\; \dots,\; R^i_{d_k/2}\right)$$

<div class="formula-card">
<div class="box-label">数学推导 · 为什么绝对位置旋转后内积只依赖相对位移 $(j - i)$？</div>

取任意第 $k$ 个二维子空间，设基频 $\omega_k = \Theta^{-(2k-2)/d_k}$，则 $\theta_{i,k} = i\omega_k$，$\theta_{j,k} = j\omega_k$。计算旋转后 $q_k^{(i)}$ 与 $k_k^{(j)}$ 的内积：

$$\left(R^i_k q_k^{(i)}\right)^\top \left(R^j_k k_k^{(j)}\right) = \left(q_k^{(i)}\right)^\top \left(R^i_k\right)^\top R^j_k\, k_k^{(j)}$$

展开二维旋转矩阵乘积，利用和差化积恒等式 $\cos\alpha\cos\beta + \sin\alpha\sin\beta = \cos(\beta-\alpha)$ 与 $\sin\beta\cos\alpha - \cos\beta\sin\alpha = \sin(\beta-\alpha)$：

$$\left(R^i_k\right)^\top R^j_k = \begin{pmatrix} \cos\theta_{i,k} & \sin\theta_{i,k} \\ -\sin\theta_{i,k} & \cos\theta_{i,k} \end{pmatrix} \begin{pmatrix} \cos\theta_{j,k} & -\sin\theta_{j,k} \\ \sin\theta_{j,k} & \cos\theta_{j,k} \end{pmatrix} = \begin{pmatrix} \cos(\theta_{j,k} - \theta_{i,k}) & -\sin(\theta_{j,k} - \theta_{i,k}) \\ \sin(\theta_{j,k} - \theta_{i,k}) & \cos(\theta_{j,k} - \theta_{i,k}) \end{pmatrix} = R^{j-i}_k$$

对所有 $d_k/2$ 个正交子空间求和即得：
$$\left(R^i q^{(i)}\right)^\top \left(R^j k^{(j)}\right) = \left(q^{(i)}\right)^\top R^{j-i} k^{(j)}$$

注意力打分严格只取决于**相对位置差 $(j - i)$**，且 $R^i$ 正交保范数（$\|R^i q\|_2 = \|q\|_2$），无任何可学习参数，高频分量（小 $k$）捕获局部语法，低频分量（大 $k$）编码长程衰减。

</div>

**关键实现契约（`Problem rope`，2 分，`adapters.run_rope`，`test_rope`）**：
- **接口**：`RotaryPositionalEmbedding(theta: float, d_k: int, max_seq_len: int, device=None)`，`forward(x: Tensor, token_positions: Tensor)` 接收任意前置批维度 `(..., seq_len, d_k)` 与位置索引 `(..., seq_len)`。
- **零矩阵乘法缓存**：初始化时预计算 2D `cos` / `sin` 表并用 `self.register_buffer(..., persistent=False)` 注册（不写入 `state_dict` 权重、可跨层与跨 batch 共享），前向按 `token_positions` 切片。
- **高频踩坑警告 · 相邻偶对（Interleaved）vs 分半（Split-Half）**：CS336 官方规范与原论文采用**相邻偶对**配对 $(x_{2k}, x_{2k+1})$（用 `x[..., 0::2]` 与 `x[..., 1::2]` 计算后交错还原），而非 HuggingFace Llama 常见的分半 `rotate_half` 配对 $(x_k, x_{k + d_k/2})$！误用分半排列会导致 `test_rope` 数值完全不匹配。
- **作用对象**：RoPE 仅施加于 $Q$ 与 $K$，**不施加于 $V$**；多头维度作为批维度处理，每个头施加完全相同的旋转。

### 3.7 Softmax、缩放点积注意力（SDPA）与因果多头自注意力

1. **数值稳定 Softmax（公式 10，`Problem softmax`，1 分，`adapters.run_softmax`）**：
   $$\text{softmax}(v)_i = \frac{\exp(v_i)}{\sum_{j=1}^n \exp(v_j)} = \frac{\exp(v_i - c)}{\sum_{j=1}^n \exp(v_j - c)}, \qquad c = \max_j v_j$$
   分子分母同乘 $e^{-c}$ 保持数学严格等价，且保证最大指数输入为 $0$（所有 $\exp(v_j - c) \in (0, 1]$，分母 $\ge 1$），彻底消除 `inf / inf = NaN`。
2. **缩放点积注意力 SDPA（公式 11，`Problem scaled_dot_product_attention`，5 分，`adapters.run_scaled_dot_product_attention`）**：
   $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$
   - **为什么除以 $\sqrt{d_k}$**：若 $q_r, k_r$ 独立同分布且均值 $0$、方差 $1$，则点积 $q^\top k = \sum_{r=1}^{d_k} q_r k_r$ 的方差为 $\text{Var}(q^\top k) = \sum_{r=1}^{d_k} \text{Var}(q_r)\text{Var}(k_r) = d_k$。随 $d_k$ 增大，未缩放点积幅值按 $\sqrt{d_k}$ 膨胀，将 Softmax 推入梯度趋零的饱和区；除以 $\sqrt{d_k}$ 将分数方差精确拉回 $1$。
   - **布尔掩码语义警示**：规范约定 `mask[i, j] == True` 表示**允许** Query $i$ 关注 Key $j$，`False` 表示**屏蔽**！代码中务必在 Softmax 前对 **`~mask`** 位置赋 `-inf`（`scores.masked_fill(~mask, float("-inf"))`）。需同时通过 3D（`test_scaled_dot_product_attention`）与 4D+ 批维度测试（`test_4d_scaled_dot_product_attention`）。
3. **因果多头自注意力（公式 12–14，`Problem multihead_self_attention`，5 分，`adapters.run_multihead_self_attention`）**：
   $$\text{MultiHeadSelfAttention}(x) = W_O\,\text{Concat}(\text{head}_1, \dots, \text{head}_h), \qquad \text{head}_i = \text{Attention}(Q_i, K_i, V_i)$$
   设 $d_k = d_v = d_{\text{model}} / h$，通过 3 次线性投影（或进阶优化：合并为单次融合 $QKV$ 矩阵乘）得到 $Q, K, V$ 后重排为 `(..., num_heads, seq_len, d_k)`，施加 RoPE（若启用）及下三角因果掩码（$j \le i$ 为 `True`，阻止位置 $i$ 偷窥未来词元 $t_{i+1\dots n}$），最后拼接各头并经 $W_O$ 投影。

### 3.8 完整组装与测试契约速查表

| 模块与分值 | 核心参数与公式 | 测试适配器与命令 |
| :--- | :--- | :--- |
| **`TransformerBlock`**（3 分） | `d_model, num_heads, d_ff`；公式 (15)：$z = x + \text{MHA}(\text{RMSNorm}(x))$，$y = z + \text{FFN}(\text{RMSNorm}(z))$ | `adapters.run_transformer_block`；`uv run pytest -k test_transformer_block` |
| **`TransformerLM`**（3 分） | `vocab_size, context_length, num_layers, d_model, num_heads, d_ff, rope_theta`；Embedding $\to L\times\text{Block} \to$ Final RMSNorm $\to$ LM Head | `adapters.run_transformer_lm`；`uv run pytest -k test_transformer_lm` |

---

## 4. 损失函数、优化器动力学与训练基础设施

### 4.1 Cross-Entropy Loss 与 Perplexity（含 LogSumExp 梯度推导）

给定长度为 $m+1$ 的序列 $x$，模型单次前向即可并行给出所有位置 $i = 1, \dots, m$ 的 logits $o_i \in \mathbb{R}^{V}$ 与下一词概率 $p_\theta(x_{i+1} \mid x_{1:i}) = \text{softmax}(o_i)[x_{i+1}]$。平均交叉熵损失（公式 16–17）与困惑度（公式 18）定义为：

$$\ell(\theta; D) = \frac{1}{|D|\, m} \sum_{x \in D} \sum_{i=1}^{m} -\log p_\theta(x_{i+1} \mid x_{1:i}), \qquad \text{Perplexity} = \exp\!\left(\frac{1}{m}\sum_{i=1}^m \ell_i\right)$$

<div class="formula-card">
<div class="box-label">数学推导 · 消除 $\log$ 与 $\exp$ 的数值稳定写法与有界梯度</div>

令单步目标标签为 $y = x_{i+1}$，最大 logit 为 $m = \max_a o_i[a]$。切忌先算 `softmax` 再取 `log`（小概率下溢为 $0$ 后 `log(0) = -inf`），应直接展开并抵消对数与指数：

$$\ell_i = -\log \frac{\exp(o_i[y])}{\sum_{a=1}^V \exp(o_i[a])} = -o_i[y] + \log\sum_{a=1}^V \exp(o_i[a]) = -\bigl(o_i[y] - m\bigr) + \log\sum_{a=1}^V \exp\!\bigl(o_i[a] - m\bigr)$$

- **无溢出保证**：所有 $o_i[a] - m \le 0 \implies \exp(o_i[a] - m) \in (0, 1]$ 绝不上溢；且至少有一项为 $e^0 = 1$，故求和 $\ge 1$，对数绝不下溢。
- **梯度推导**：对任意分量 $o_i[j]$ 求偏导得 $\frac{\partial \ell_i}{\partial o_i[j]} = \frac{\exp(o_i[j]-m)}{\sum_a \exp(o_i[a]-m)} - \mathbb{1}[j=y] = p_j - \mathbb{1}[j=y] \in [-1, 1]$，梯度天然有界。
- **困惑度信息论含义**：$\text{PPL} = K$ 等价于模型预测下一个 Token 时的不确定性相当于在 $K$ 个等概率候选中随机猜测；均匀随机初始化时 $\ell_i \approx \ln V$（如 $V=10{,}000$ 时初始 Loss $\approx 9.21$）。

</div>

`Problem (cross_entropy)`（1 分，`adapters.run_cross_entropy`，`test_cross_entropy`）要求支持任意前置批维度（词表维位于末维）并返回跨批标量均值。

### 4.2 PyTorch `Optimizer` 接口与 SGD 学习率动力学

标准 SGD 更新为 $\theta_{t+1} \leftarrow \theta_t - \alpha_t \nabla L(\theta_t; B_t)$（公式 19）。自定义优化器需继承 `torch.optim.Optimizer` 并实现：
- `__init__(self, params, ...)`：校验超参，构建 `defaults` 字典并调用 `super().__init__(params, defaults)`（基类自动包装单组或多组 `self.param_groups`）。
- `step(self, closure=None)`：遍历 `self.param_groups` 与每个 `p`（跳过 `p.grad is None`），通过 `self.state[p]` 读写每个参数的持久化状态字典，直接**原地修改 `p.data`**。

官方以衰减步长 SGD（公式 20：$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{t+1}}\nabla L(\theta_t; B_t)$）在二次目标 $L(W) = \frac{1}{100}\sum_{i,j} W_{ij}^2$ 上演示学习率敏感性（`Problem learning_rate_tuning`，1 分）：

{% details 推导验证：learning_rate_tuning 中 α = 1, 10, 100, 1000 的精确解析解 %}

对于 $W \in \mathbb{R}^{10 \times 10}$，$L(W) = \frac{1}{100}\sum W_{ij}^2$，精确梯度为 $\nabla_W L = \frac{2}{100} W = 0.02 W$。代入公式 (20) 得每个元素的线性递推关系：

$$W_{t+1} = \left(1 - \frac{0.02\,\alpha}{\sqrt{t+1}}\right) W_t, \qquad \frac{L_{t+1}}{L_t} = \left(1 - \frac{0.02\,\alpha}{\sqrt{t+1}}\right)^2$$

运行 10 步迭代（$t = 0, \dots, 9$），四个学习率呈现截然不同的动力学区间：

| 学习率 $\alpha$ | 首步乘子 $1 - 0.02\alpha$ | 10 步后残余 Loss 比 $L_{10}/L_0$ | 行为特征 |
| :---: | :---: | :---: | :--- |
| **`1`** | $0.98$ | $0.817$ | 缓慢单调下降 |
| **`1e1` (10)** | $0.80$ | $0.117$ | 显著加速收敛 |
| **`1e2` (100)** | $-1.00$ | **$0.0$（精确归零）** | $t=0$ 反向翻转（$L_1=L_0$）；随后震荡衰减，且在 $t=3$ 时 $\frac{0.02\times 100}{\sqrt{4}} = 1$，**第 4 步精确一步命中最小值 $W=0$** |
| **`1e3` (1000)** | $-19.0$ | $\mathbf{2.63 \times 10^{18}}$ | 乘子绝对值远超 $1$（前 100 步内持续大于 1），Loss 剧烈**指数发散** |

{% enddetails %}

### 4.3 AdamW 优化器：算法、偏差修正与解耦权重衰减推导

现代 LLM 主流采用 **AdamW**（Loshchilov & Hutter, 2019，Algorithm 2）。一般任务常用 $(\beta_1, \beta_2) = (0.9, 0.999)$，而 LLaMA 与 GPT-3 等大模型常取 **$(0.9, 0.95)$** 以加快二阶矩对非平稳梯度的适应速度（$\varepsilon = 10^{-8}$）。

**Algorithm 1：AdamW 优化器（注意迭代步 $t$ 从 `1` 开始）**
1. 初始化可学习参数 $\theta$；初始化一阶矩 $m \leftarrow 0$、二阶矩 $v \leftarrow 0$（与 $\theta$ 同形）
2. **for** $t = 1, \dots, T$ **do**
3. $\quad$ 采样数据批 $B_t$，计算梯度 $g \leftarrow \nabla_\theta \ell(\theta; B_t)$
4. $\quad$ 计算偏差修正后的有效学习率：$\alpha_t \leftarrow \alpha \frac{\sqrt{1 - \beta_2^t}}{1 - \beta_1^t}$
5. $\quad$ 施加解耦权重衰减：$\theta \leftarrow \theta - \alpha \lambda \theta$
6. $\quad$ 更新一阶矩：$m \leftarrow \beta_1 m + (1 - \beta_1) g$
7. $\quad$ 更新二阶矩：$v \leftarrow \beta_2 v + (1 - \beta_2) g^2$
8. $\quad$ 施加自适应动量更新：$\theta \leftarrow \theta - \alpha_t \frac{m}{\sqrt{v} + \varepsilon}$
9. **end for**

<div class="formula-card">
<div class="box-label">数学推导 · 偏差修正因子与解耦权重衰减的本质差异</div>

1. **为什么需要 $\alpha_t = \alpha \frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t}$？**
   因 $m_0 = 0$，展开递推 $m_t = (1-\beta_1)\sum_{i=1}^t \beta_1^{t-i} g_i$。在梯度分布局部平稳近似下（$\mathbb{E}[g_i] \approx \mathbb{E}[g]$）：
   $$\mathbb{E}[m_t] = \mathbb{E}[g]\,(1-\beta_1)\sum_{i=1}^t \beta_1^{t-i} = (1 - \beta_1^t)\,\mathbb{E}[g]$$
   同理 $\mathbb{E}[v_t] = (1 - \beta_2^t)\,\mathbb{E}[g^2]$。直接用未修正的 $m_t, v_t$ 会在训练初期严重偏向 $0$；改用无偏估计 $\hat{m}_t = \frac{m_t}{1-\beta_1^t}$、$\hat{v}_t = \frac{v_t}{1-\beta_2^t}$ 后，步长化简为：
   $$\alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon} \approx \left(\alpha \frac{\sqrt{1 - \beta_2^t}}{1 - \beta_1^t}\right) \frac{m_t}{\sqrt{v_t} + \varepsilon_{\text{eff}}}$$
2. **解耦权重衰减（AdamW）vs 传统 L2 正则（Adam + L2）**：
   若把 L2 惩罚项 $\lambda \theta$ 直接加进梯度 $g' = g + \lambda \theta$，随后经过自适应缩放 $\frac{g'}{\sqrt{v_t}}$，则有效衰减率变为 $\frac{\alpha \lambda}{\sqrt{v_t}}$——历史梯度大的参数几乎不被衰减，梯度小的参数反而被过度收缩。AdamW 将 $\theta \leftarrow \theta - \alpha \lambda \theta$ 彻底解耦，确保每个参数以一致比例向原点收缩。
3. **实现细节（`Problem adamw`，2 分，`adapters.get_adamw_cls`，`test_adamw`）**：
   权重衰减项必须乘**未修正学习率 $\alpha$**，切勿误乘 $\alpha_t$！先衰减再更新（Algorithm 1 顺序）与先更新再衰减仅在浮点舍入上有 $\sim 10^{-6}$ 微差，单元测试均兼容。

</div>

### 4.4 余弦退火调度与全局梯度裁剪

- **带线性预热的余弦退火（LLaMA 方案，`Problem learning_rate_schedule`，1 分，`adapters.get_lr_cosine_schedule`）**：给定当前步 $t$、最大/最小学习率 $\alpha_{\max}, \alpha_{\min}$、预热步数 $T_w$ 与退火终点 $T_c$：
  $$\alpha_t = \begin{cases} \dfrac{t}{T_w}\,\alpha_{\max}, & t < T_w \\[10pt] \alpha_{\min} + \dfrac{1}{2}\!\left(1 + \cos\!\left(\dfrac{t - T_w}{T_c - T_w}\pi\right)\right)(\alpha_{\max} - \alpha_{\min}), & T_w \le t \le T_c \\[10pt] \alpha_{\min}, & t > T_c \end{cases}$$
- **全局 $\ell_2$ 梯度裁剪（`Problem gradient_clipping`，1 分，`adapters.run_gradient_clipping`）**：
  计算模型**所有可训练参数梯度拼接向量的全局 $\ell_2$ 范数** $\|g\|_2 = \sqrt{\sum_{p:\, p.\text{grad} \neq \text{None}} \|p.\text{grad}\|_2^2}$。若 $\|g\|_2 > M$，将全部梯度统一原地缩放 $\frac{M}{\|g\|_2 + \varepsilon}$（$\varepsilon = 10^{-6}$），使裁剪后范数略低于 $M$ 且**严格保持原始全局负梯度方向**（绝不可逐张量单独裁剪，亦不可漏跳过 `p.grad is None` 的冻结参数）。

### 4.5 训练闭环：Memmap 数据加载、Checkpointing 与文本解码

1. **无填充流式数据加载器（`Problem data_loading`，2 分，`adapters.run_get_batch`，`test_get_batch`）**：
   - 将全部文档用 `<|endoftext|>` 拼接为单条一维整数流 $x = (x_1, \dots, x_n)$。任意起点 $0 \le i \le n - m - 1$ 均可构成合法的输入/目标样本对 `([x_i..x_{i+m-1}], [x_{i+1}..x_{i+m}])`。该策略彻底消除 Padding 算力浪费，天然定长批处理，且支持 `np.memmap`（或 `np.load(..., mmap_mode='r')`）通过 Unix `mmap` 按需分页加载超大语料。
   - **关键核查**：加载时务必指定正确的 `dtype`（如 `np.uint16`），抽查最大 ID 是否 `< vocab_size`；采样使用 NumPy 二维向量化索引避免 Python `for` 循环，并转 `int64` 送入指定设备（`'cpu'` / `'cuda:0'` / `'mps'`；CUDA 上可结合 `.pin_memory().to(device, non_blocking=True)` 隐藏 PCIe 拷贝延迟）。
2. **断点保存与恢复（`Problem checkpointing`，1 分，`adapters.run_save_checkpoint` & `run_load_checkpoint`）**：
   - `save_checkpoint(model, optimizer, iteration, out)`：将 `model.state_dict()`、`optimizer.state_dict()` 与 `iteration` 打包为字典调用 `torch.save(obj, out)`（兼容路径与 `BinaryIO` 类文件对象）。
   - `load_checkpoint(src, model, optimizer) -> int`：`torch.load(src)` 后恢复模型与优化器状态并返回 `iteration`（确保恢复余弦学习率进度与 AdamW 矩状态）。
3. **端到端训练脚本（`Problem training_together`，4 分）**：支持命令行配置模型/优化器全部超参、基于 `np.memmap` 加载训练/验证集、周期性落盘 Checkpoint，并在控制台或 Weights & Biases 中同步记录**梯度步数**与**挂钟时间（Wall-Clock Time）**。
4. **自回归文本解码（§6，`Problem decoding`，3 分）**：
   给定前缀 $x_{1\dots t}$，每步取最后位置的 logits $v = \text{TransformerLM}(x_{1\dots t})_t \in \mathbb{R}^V$，结合两项核心采样控制生成下一词直至命中 `<|endoftext|>` 或达到最大长度：
   - **温度缩放（Temperature Scaling，公式 23）**：
     $$\text{softmax}(v, \tau)_i = \frac{\exp(v_i / \tau)}{\sum_{j=1}^V \exp(v_j / \tau)}$$
     $\tau \to 0$ 时分布锐化为最大 logit 处的 one-hot 向量（贪心解码）；$\tau = 1$ 保持原分布；$\tau > 1$ 平坦化分布提升随机性。
   - **核采样（Top-$p$ / Nucleus Sampling，Holtzman et al., 2020，公式 24）**：
     将经温度缩放后的概率 $q$ 按降序排列，选取累计概率首次达到阈值 $p$ 的最小词元集合 $V(p)$（$\sum_{j \in V(p)} q_j \ge p$），截断尾部低概率长尾并重新归一化：
     $$P(x_{t+1} = i \mid q) = \begin{cases} \dfrac{q_i}{\sum_{j \in V(p)} q_j}, & i \in V(p) \\[8pt] 0, & \text{otherwise} \end{cases}$$

---

## 5. Transformer 与 AdamW 资源核算全解（FLOPs、显存与训练时长）

Transformer 的绝大部分浮点运算集中在矩阵乘法中。由基本法则：**矩阵 $A \in \mathbb{R}^{m \times n}$ 与 $B \in \mathbb{R}^{n \times p}$ 相乘需执行 $2mnp$ FLOPs**（结果矩阵共 $mp$ 个元素，每个元素为长度 $n$ 的点积，含 $n$ 次乘法与 $n$ 次加法）。

### 5.1 交互式训练资源账本

使用下方计算器实时探索参数规模 $N$、训练 Token 总量 $D$ 与 H100 集群规模对总算力（$6ND$）、混合精度静态显存（$16\text{ B/参数}$）及训练周期的约束。建议尝试：
1. 将 **$N$ 从 4 B 拖至 5 B**，观察静态显存跨越单卡 H100（80 GB）可用阈值的临界点；
2. 固定 $N = 7\text{ B}$，将 **$D$ 从 0.14 T（$D/N=20$ Chinchilla 最优）拉升至 1.0 T–7.0 T**，观察面向推理过训练（Over-training）的算力与时间成本。

<div data-widget="cs336-accounting"></div>

### 5.2 多尺度与长上下文 FLOPs 结构迁移（`transformer_accounting`，5 分）

按照作业规范（SwiGLU 且 $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$ 对齐 64 倍数、Untied 词表、$V = 50{,}257$），下表完整列出 GPT-2 四个规格在 $S = 1{,}024$ 及 XL 在 $S = 16{,}384$ 下的参数量与单序列前向矩阵乘 FLOPs 拆解：

| 模型配置（$L / d / h / d_{\text{ff}}$） | 上下文 $S$ | 总参数量 $P$（FP32 加载） | 前向总 FLOPs | 线性投影 $QKV+O$ | 注意力核心 $QK^\top+PV$ | SwiGLU FFN | LM Head |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-2 Small**（12 / 768 / 12 / 2048） | `1,024` | 162.15 M（0.65 GB） | $2.92 \times 10^{11}$ | 19.88% | 13.25% | 39.76% | **27.10%** |
| **GPT-2 Medium**（24 / 1024 / 16 / 2752） | `1,024` | 406.54 M（1.63 GB） | $8.30 \times 10^{11}$ | 24.83% | 12.42% | 50.05% | 12.70% |
| **GPT-2 Large**（36 / 1280 / 20 / 3392） | `1,024` | 833.59 M（3.33 GB） | $1.77 \times 10^{12}$ | 27.32% | 10.93% | 54.30% | 7.45% |
| **GPT-2 XL**（48 / 1600 / 25 / 4288） | `1,024` | **1.640 B（6.56 GB）** | **$3.52 \times 10^{12}$** | 28.62% | 9.16% | **57.53%** | 4.68% |
| **GPT-2 XL 长上下文**（48 / 1600 / 25 / 4288） | `16,384` | 1.640 B（6.56 GB） | **$1.34 \times 10^{14}$** | 12.06% | **61.73%** | 24.24% | 1.97% |

两项核心缩放规律一目了然：
1. **宽度与深度放大（Small $\to$ XL）**：主干矩阵乘按 $O(L d^2)$ 增长，而 LM Head 仅按 $O(V d)$ 增长，因此 **SwiGLU FFN**（$39.8\% \to 57.5\%$）与 **$QKV/O$ 线性投影**（$19.9\% \to 28.6\%$）占比持续攀升，LM Head 占比从 $27.1\%$ 骤降至 $4.7\%$。
2. **上下文拉长 16 倍（$S: 1024 \to 16384$）**：所有投影层与 FFN 按 $S$ 线性增长（$16\times$），而 $QK^\top$ 与 $PV$ 按 $S^2$ 二次方爆炸（$256\times$）！总前向 FLOPs 猛增约 **$38\times$**，注意力核心占比从 **$9.16\%$ 飙升至 $61.73\%$**，一举取代 FFN 成为绝对算力瓶颈。

{% details 完整推导：transformer_accounting（5 分）与 adamw_accounting（2 分）逐项代数展开 %}

#### Part A：`transformer_accounting`（GPT-2 XL，$V=50257, S=1024, L=48, d=1600, h=25, d_{\text{ff}}=4288$）
1. **可训练参数与 FP32 加载显存**：
   - Token Embedding：$V d = 50{,}257 \times 1{,}600 = 80{,}411{,}200$
   - 单个 Block：$4d^2$（$W_Q, W_K, W_V, W_O = 10{,}240{,}000$）$+ 3 d d_{\text{ff}}$（$W_1, W_2, W_3 = 20{,}582{,}400$）$+ 2d$（2 次 RMSNorm $= 3{,}200$）$= 30{,}825{,}600$；48 层小计 $1{,}479{,}628{,}800$
   - Final RMSNorm：$d = 1{,}600$；LM Head：$V d = 80{,}411{,}200$
   - **总参数量**：$P = \mathbf{1{,}640{,}452{,}800} \approx 1.64\text{B}$；FP32（4 字节/参数）仅加载权重即需 **$6.56\text{ GB}$**（$6.11\text{ GiB}$）。
2. **单序列前向矩阵乘清单（每层 $\times 48$ + LM Head）**：
   - $Q, K, V$ 投影（3 次 $(S, d) \times (d, d)$）：$6 S d^2 = 1.573 \times 10^{10}$ / 层
   - $Q K^\top$（$h$ 头，$(S, d_k) \times (d_k, S)$）：$2 h S^2 d_k = 2 S^2 d = 3.355 \times 10^9$ / 层
   - $\text{Attn} \cdot V$（$h$ 头，$(S, S) \times (S, d_v)$）：$2 h S^2 d_v = 2 S^2 d = 3.355 \times 10^9$ / 层
   - $W_O$ 输出投影（$(S, d) \times (d, d)$）：$2 S d^2 = 5.243 \times 10^9$ / 层
   - SwiGLU FFN（$W_1, W_3, W_2$ 共 3 次）：$6 S d d_{\text{ff}} = 4.215 \times 10^{10}$ / 层
   - 48 层合计：$3.352 \times 10^{12}$；加上 LM Head（$2 S d V = 1.647 \times 10^{11}$），**总计 $3.517 \times 10^{12}\text{ FLOPs}$**（约 3.52 TFLOPs）。

#### Part B：`adamw_accounting`（全 FP32，令 $d_{\text{ff}} = \frac{8}{3} d$）
1. **符号峰值显存分解（字节）**：
   - 总参数数 $P = 2 V d + L(12 d^2 + 2d) + d$（GPT-2 XL 下 $P = 1{,}635{,}537{,}600$）。
   - **参数**：$4 P$；**梯度**：$4 P$；**AdamW 状态（$m, v$）**：$8 P$ $\implies$ 静态显存 $b = 16 P$。
   - **激活显存（按题目指定节点逐项统计，每样本元素数）**：
     - 单层 Block：2 次 RMSNorm（$2 S d$）+ $QKV$ 投影（$3 S d$）+ $QK^\top$ 与 Softmax（$2 h S^2$）+ 值加权和（$S d$）+ $W_O$ 输出（$S d$）+ SwiGLU（$W_1, W_3, \text{SiLU}, \odot$ 各 $S d_{\text{ff}}$，加上 $W_2$ 输出 $S d$，共 $4 S d_{\text{ff}} + S d$）$= \left(8 + \frac{32}{3}\right) S d + 2 h S^2 = \frac{56}{3} S d + 2 h S^2$。
     - 尾部节点：Final RMSNorm（$S d$）+ 输出 logits（$S V$）+ Cross-Entropy（若缓存概率分布为 $S V$，若仅存逐 Token 损失为 $S$）。
     - 总激活字节数：$4 B \cdot \left[L\left(\frac{56}{3} S d + 2 h S^2\right) + S d + 2 S V\right]$（不重复计 CE 概率则为 $+ S V + S$）。
2. **GPT-2 XL 实例化与 80 GB 最大 Batch Size**：
   - 静态显存：$b = 16 P = \mathbf{26.17\text{ GB}}$（$24.37\text{ GiB}$）。
   - 单样本激活：$a = \mathbf{16.36\text{ GB}}$（$15.23\text{ GiB}$；若 CE 仅计标量/逐词损失则为 $16.15\text{ GB}$）。
   - 峰值公式：$\text{Peak}(B) = 16.36 B + 26.17\text{ GB} \le 80\text{ GB} \implies B_{\max} = \left\lfloor \frac{53.83}{16.36} \right\rfloor = \mathbf{3}$（按 80 GiB 计算结果同为 **$B_{\max} = 3$**）。
3. **单步 AdamW 更新 FLOPs**：
   每个参数逐元素执行：权重衰减（2）、一阶矩更新（3）、二阶矩更新（4：含平方）、开方加 $\varepsilon$ 与步长除法更新（5），合计约 **$14 P$ FLOPs**（对 1.64B 参数仅 $\approx 2.3 \times 10^{10}$ FLOPs，不足单个序列前向算力的 $0.7\%$）。
4. **单卡 H100 TF32 训练 400K 步（$B = 1024$）耗时**：
   - 按反向 $= 2\times$ 前向估算，单步算力 $= 1024 \times 3 \times 3.517 \times 10^{12} \approx 1.080 \times 10^{16}$ FLOPs；400K 步总算力 $\approx 4.321 \times 10^{21}$ FLOPs。
   - H100 TF32（实质为 “bfloat19”）峰值 $495\text{ TFLOP/s}$，50% MFU 下有效吞吐 $= 247.5\text{ TFLOP/s}$。
   - 总训练时长 $= \frac{4.321 \times 10^{21}}{247.5 \times 10^{12} \times 3600} \approx \mathbf{4{,}850\text{ 小时}}$（约 **202 天**；若用 $d_{\text{ff}} = \frac{8}{3}d$ 精确值则为 $4{,}836\text{ 小时}$）。

{% enddetails %}

---

## 6. 实验体系、架构消融机理与 45 分钟单卡 B200 排行榜实战

### 6.1 TinyStories 基线配置、调试纪律与低资源方案

首先需搭建完善的实验记录系统（`Problem experiment_log`，3 分），同步追踪训练/验证 Loss 随**梯度步数**与**挂钟时间**的演化曲线。TinyStories 标准基线配置如下：

| 超参数 | 官方基线值 | 设计依据与调参说明 |
| :--- | :---: | :--- |
| `vocab_size` | `10,000` | 与 TinyStories BPE 一致；可探索不同词表大小对困惑度影响 |
| `context_length` | `256` | 儿童故事短上下文已足够；OpenWebText 建议拉长并观察步时/PPL 权衡 |
| `d_model` / `d_ff` | `512` / `1,344` | $1344 \approx \frac{8}{3}\times 512$ 且为 64 倍数，契合 Tensor Core |
| `num_layers` / `num_heads` | `4` / `16` | 非嵌入参数约 17.6M（含输入嵌入总计约 22.7M） |
| `rope_theta` ($\Theta$) | `10,000` | 经典基频参数 |
| **总处理 Token 数** | **`327,680,000`** | 满足 $B \times \text{steps} \times S \approx 3.28 \times 10^8$；单卡 B200 正常耗时 **20–30 分钟** |
| **需自行搜索的超参** | LR, Warmup, $(\beta_1,\beta_2,\varepsilon), \lambda$ | 目标 TinyStories 验证集 Loss **$\le 1.45$** |

**模型架构调试三板斧（§7.2.3）**：
1. 熟练使用 IDE 调试器（VSCode / Zed / `ipdb`），而非满屏 `print`；
2. **单批过拟合测试（Overfit Single Minibatch）**：任何新实现第一时间锁定 1 个 batch 反复迭代，若代码正确，训练 Loss 应迅速降至接近 `0`；
3. 在关键层设断点校验中间张量形状，并实时监控激活、权重与梯度的范数防爆炸/消失。

<div class="intuition-box">
<div class="box-label">低资源设备（Apple Silicon MPS / CPU）专用指南与致命 Bug 警告</div>

- **下采样规模**：可将总 Token 数降至 **40,000,000**，目标验证 Loss 放宽至 **$\le 2.00$**。官方在 M4 Max（36 GB RAM）上采用 $32 \times 5000 \times 256 = 40{,}960{,}000$ tokens，MPS 耗时 **36 分钟**（CPU 1 小时 22 分钟），第 5000 步达验证 Loss **1.80**。将余弦退火终点 $T_c$ 精确对齐总步数 $N$。
- **严禁在 MPS 上开启 TF32**：在 PyTorch 2.9.0 中，对 `mps` 调用 `torch.set_float32_matmul_precision('high')` 会触发 Metal 后端静默损坏的 TF32 内核，导致训练突发不稳定或 NaN！仅在 `cuda` 设备启用 `'high'`。
- **JIT 编译配置**：CPU 可直接 `torch.compile(model)`；MPS（PyTorch 2.9.0 尚不支持 Inductor）应改用 `torch.compile(model, backend="aot_eager")` 加速反向传播。

</div>

**三大核心超参实验**：
- **学习率扫描与“稳定边缘”现象（`Problem learning_rate`，2 B200 hrs，3 分）**：(a) 系统扫描 LR 达成 TinyStories 验证 Loss $\le 1.45$；(b) 刻意包含至少一次发散实验，检验“最优学习率往往紧贴发散阈值（Edge of Stability）”的收敛动力学。
- **Batch Size 扫描（`Problem batch_size_experiment`，1 B200 hr，1 分）**：从 `1` 一路扫描至显存上限（含 `64`、`128` 等典型值），必要时重调学习率。小 Batch 虽每步噪声大、GPU 利用率低，但同等 Token 预算下参数更新步数多；超过临界 Batch Size 后继续放大将出现每步收益递减。
- **文本生成评测（`Problem generate`，1 分）**：用自研解码器生成至少 256 Tokens（或直至 `<|endoftext|>`），调优温度 $\tau$ 与 Top-$p$ 并分析影响流畅度的关键因素（如对比官方示例：3.28 亿 Token 训出的 Lily 故事叙事连贯，而 4000 万 Token 训出的 Sue 故事后半段出现人称错乱与语法断裂）。

### 6.2 四大架构消融实验与底层动力学解析（§7.3）

| 消融实验（各 0.5 B200 hrs，1 分） | 修改方式与公式对比 | 预期实验现象 | 底层数学与训练动力学机理 |
| :--- | :--- | :--- | :--- |
| **1. 移除 RMSNorm**（`layer_norm_ablation`） | 删除全部 Transformer Block 与末尾 RMSNorm | 原最优 LR 下迅速发散（NaN）；大幅降低 LR 勉强稳定但 Loss 明显恶化 | 残差流范数随深度呈指数膨胀（$\|x_l\|^2 \propto (1+c)^l$），导致 QKV 点积与 logits 剧烈震荡、浅深层梯度尺度严重失衡 |
| **2. Post-Norm vs Pre-Norm**（`pre_norm_ablation`） | 公式 (25–26) Pre-Norm 改为公式 (27–28)：$z = \text{RMSNorm}(x + \text{MHA}(x))$，$y = \text{RMSNorm}(z + \text{FFN}(z))$ | 同等 Warmup 与 LR 下早期训练更不稳定或收敛慢于 Pre-Norm | Pre-Norm 保持恒等残差直通（Jacobian 特征值紧邻 1）；Post-Norm 每次残差加和后都被归一化缩放，削弱深层直达浅层的梯度通路 |
| **3. NoPE vs RoPE**（`no_pos_emb`） | 完全移除 RoPE 位置编码 | 仍可训练并收敛（因因果下三角掩码隐式编码了绝对/相对位置信息，Tsai et al., 2019；Kazemnejad et al., 2023），但验证 Loss 显著劣于 RoPE | RoPE 通过正交旋转直接将精确相对位移 $(j-i)$ 注入打分矩阵；NoPE 被迫消耗宝贵的注意力头容量去隐式重构位置计数器 |
| **4. SwiGLU vs SiLU**（`swiglu_ablation`） | 改为公式 (29) $\text{FFN}_{\text{SiLU}}(x) = W_2\,\text{SiLU}(W_1 x)$，且设 $d_{\text{ff}} = 4 d_{\text{model}}$ 匹配参数量 | 同参数量下 SwiGLU 稳定优于无门控 SiLU | 门控乘积 $\text{SiLU}(W_1 x) \odot W_3 x$ 引入了特征通道间的**二阶双线性交互（Bilinear Gating）**，等价于动态特征路由，表达效率更高 |

### 6.3 OpenWebText 迁移与 45 分钟单卡 B200 排行榜实战

- **OpenWebText 基线实验（`Problem main_experiment`，2 B200 hrs，2 分）**：保持与 TinyStories 相同的 17M 架构和迭代预算在 OpenWebText 上训练。结果呈现**验证 Loss 显著更高、生成文本连贯性明显下降**。根因有三：(1) 真实网页语料（新闻、体育分析、技术论坛）的**信息熵与分布多样性**远超受控词汇的儿童故事；(2) **词表从 10K 增至 32K**，单 Token 预测概率分布摊薄，自然抬高逐 Token 交叉熵基线；(3) 17M 参数容量在开放域知识建模上处于严重欠拟合状态。
- **45 分钟单卡 B200 排行榜（`Problem leaderboard`，10 B200 hrs 探索预算，6 分）**：
  - **硬性规则**：单卡 B200 挂钟时间 **$\le 45\text{ 分钟}$（0.75 B200-hrs）**（建议在 SLURM / Modal 脚本中强制超时保护）；仅允许使用官方提供的 OpenWebText 训练集；验证 Loss 需优于朴素基线 **`5.0`**，提交 PR 至 `assignment1-basics-leaderboard`。
  - **核心优化公式**：在固定挂钟时间 $T = 2700\text{ s}$ 下，最终 Loss 同时受限于**硬件有效吞吐（MFU）**与**单位 FLOP 收敛效率**：
    $$\text{有效总算力} = \text{B200 峰值} \times \text{MFU} \times 2700\text{ s}$$
  - **系统与架构高杠杆组合拳（参考 Llama 3、Qwen 2.5 与 `modded-nanogpt`）**：
    1. **算子融合编译**：开启 `torch.compile(model, fullgraph=True)`，消除手写 `RMSNorm`、`RoPE`、`SwiGLU`、`CrossEntropy` 引发的数十次 HBM 往返（Memory-bound），MFU 可提升 $1.5\times\text{–}2.5\times$。
    2. **BF16 混合精度与 FlashAttention**：启用 `torch.autocast("cuda", dtype=torch.bfloat16)` 跑满 B200 BF16 Tensor Core（~2,250 TFLOPS），同时保持 `RMSNorm`、Softmax 与主权重/动量为 FP32。**排行榜阶段规则放开**，可将自研注意力替换为 `F.scaled_dot_product_attention` / FlashAttention，消除 $O(S^2)$ 显存读写瓶颈并放宽 `context_length`（如 `512` / `1024`）。
    3. **Muon + AdamW 混合优化器**：对隐藏层二维权重矩阵（$QKV, O, W_{1,2,3}$）应用 Muon（通过牛顿-舒尔茨迭代正交化动量矩阵），Embedding、LM Head 与 1D 增益保留 AdamW，在固定时间预算下大幅提速收敛（详见 [Lecture 3 Transformer 现代架构](../lec03-architectures/)）。
    4. **WSD 调度与架构微调**：时间截断场景下，**Warmup-Stable-Decay（WSD）** 在最后 15%–20% 时间内线性或平方根退火比固定步数余弦更易对齐 45 分钟终点；配合 **Weight Tying**（切记缩小 Embedding 初始化标准差）、**QK-Norm**（防高学习率下注意力熵坍塌）与 **Logit Soft-Capping**。
    5. **缩放泛化警示**：45 分钟小规模冲榜的局部技巧未必全部迁移至百亿/千亿参数预训练——跨尺度预测方法将在 [Lecture 9 Scaling Laws 与 IsoFLOP](../lec09-scaling-laws-isoflop/) 与 [Lecture 11 μP 迁移与缩放工程](../lec11-scaling-laws-mup/) 深入展开。

{% details 工程排错清单：三大隐蔽训练 Bug 复盘 %}

1. **吞吐远低于预期（TinyStories 17M 在 B200 超过 30 分钟）**：开启 `torch.cuda.synchronize()` 测量真实 `ms/step` 与 `tokens/s`。90% 瓶颈来自三处：未用 `np.memmap` 向量化采样导致 CPU 卡死；过于频繁地运行全量验证集或落盘大 Checkpoint 阻塞 I/O；未启用 `bfloat16` 与 `torch.compile`。
2. **AdamW 误用 `lr_t` 执行权重衰减**：Algorithm 1 第 5 步为 $\theta \leftarrow \theta - \alpha \lambda \theta$，系数是原始学习率 $\alpha$，绝不是第 4 步偏差修正后的 $\alpha_t$；且绝不能把 $\lambda \theta$ 混入梯度 `g`。
3. **梯度裁剪遗漏冻结层或逐张量独立裁剪**：`test_gradient_clipping` 会将部分参数设为 `requires_grad_(False)`（此时 `p.grad is None`）。必须先过滤有效梯度并汇总计算**全局 $\ell_2$ 范数**，超阈值时再用同一缩放因子就地乘回全部梯度。

{% enddetails %}

<div class="takeaway">

**本作业系统栈总结**：完成 Assignment 1 意味着你已打通现代 LLM 的完整单机闭环——从 UTF-8 字节流压缩、Pre-Norm / RoPE / SwiGLU 张量契约、FP32 数值稳定原语，到 $2mnp$ 算力账本与 $16P + aB$ 显存边界分析。下一步在 [Assignment 2：GPU 剖析、Triton FlashAttention-2 与分布式训练](../asst2-systems/) 中，我们将直接针对本作业暴露出的 $O(S^2)$ 注意力 HBM I/O 墙与单卡 $16P$ 静态显存墙，手写融合 Triton 核函数并构建 DDP / ZeRO-1 多卡引擎。

</div>
