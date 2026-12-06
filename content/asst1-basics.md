**Stanford CS336（Spring 2026）Assignment 1: Basics（`cs336_assignment1_basics.pdf` v26.0.3）完整规范与接口精译**。本作业要求在不依赖高层神经网络算子库的前提下，从零构建并训练一个现代标准 Transformer 语言模型（LM），涵盖字节级 BPE 分词器、RoPE/SwiGLU/RMSNorm 架构、交叉熵与 AdamW 优化器、基于 `np.memmap` 的流式训练循环、采样解码器、TinyStories 消融实验以及 OpenWebText 单卡 B200（45 分钟限制）排行榜实战。

---

## 1. 作业概览与工程约束

### 1.1 实现内容与实验任务

**需要从零实现的四大核心模块**：
1. **字节级 BPE 分词器**（Byte-Pair Encoding Tokenizer，第 2 节）。
2. **Transformer 语言模型架构**（Transformer LM，第 3 节）。
3. **交叉熵损失函数与 AdamW 优化器**（第 4 节）。
4. **训练循环**（Training Loop），支持模型与优化器状态的序列化与断点续训（第 5 节）。

**需要运行的五项实验任务**：
1. 在 TinyStories 数据集上训练 BPE 分词器。
2. 使用训练好的分词器将文本数据集编码为整数 Token ID 序列。
3. 在 TinyStories 数据集上训练 Transformer 语言模型。
4. 使用训练好的模型进行文本采样生成并评估困惑度（Perplexity）。
5. 在 OpenWebText 数据集上训练模型，并将所达到的验证集困惑度/损失提交至课程排行榜（Leaderboard）。

### 1.2 允许使用的库与“从零实现”准则

本作业要求所有核心组件均从零编写。**严禁**使用 `torch.nn`、`torch.nn.functional` 或 `torch.optim` 中的任何预定义模块或函数，但以下三项基础原语除外：
- `torch.nn.Parameter`
- `torch.nn` 中的容器类（例如 `Module`、`ModuleList`、`Sequential` 等）
- `torch.optim.Optimizer` 基类

除上述限制外，可以使用 PyTorch 的其他张量操作与基础定义（例如 `torch.nn.init.trunc_normal_`、`torch.sigmoid` 在特定数值稳定场景下的特许使用等，详见后文各节标注）。

<div class="callout" markdown="1">

**关于 AI 辅助工具的官方政策**：允许使用 AI 工具回答高层概念问题或查询底层库 API/函数签名，但**禁止**使用编码智能体（如 Cursor Agents、Codex、Claude Code）或 AI 自动补全（如 Cursor Tab、GitHub Copilot）代写任何作业代码。若使用 AI 工具辅助理解概念，需遵循仓库根目录提供的 `AGENTS.md`。

</div>

### 1.3 代码仓库结构、数据集与提交规范

官方起始代码仓库位于 `github.com/stanford-cs336/assignment1-basics`，使用 `uv` 管理 Python 环境与依赖：

```text
assignment1-basics/
├── cs336_basics/
│   ├── __init__.py
│   └── pretokenization_example.py   # 并行预分词分块边界查找示例
├── tests/
│   ├── adapters.py                  # 测试适配器胶水层（21 个核心接口）
│   ├── test_train_bpe.py
│   ├── test_tokenizer.py
│   ├── test_model.py
│   ├── test_nn_utils.py
│   ├── test_optimizer.py
│   ├── test_data.py
│   └── test_serialization.py
├── make_submission.sh               # 打包提交脚本
└── README.md
```

- **`cs336_basics/*`**：核心实现目录，除示例文件外默认留空，可自由组织内部模块化结构。
- **`tests/adapters.py`**：胶水适配层。不得在此文件内编写实质性算法逻辑，只需调用 `cs336_basics` 中的类或函数完成测试挂钩。
- **`tests/test_*.py`**：单元测试套件（运行 `uv run pytest`），不得修改任何测试文件。

**数据集下载方式（来自 `README.md`）**：

```sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```

**提交要求**：运行 `make_submission.sh` 生成 `code.zip`（注意在脚本排除项中剔除大型数据文件与 Checkpoint），连同排版后的书面报告 `writeup.pdf` 提交至 Gradescope；OpenWebText 排行榜需向 `github.com/stanford-cs336/assignment1-basics-leaderboard` 提交 PR。

> **低资源设备提示（Apple Silicon / CPU）**：使用官方参考实现在配备 36 GB 内存的 Apple M4 Max 上训练小型语言模型以生成流利儿童故事，在 Metal GPU（MPS）上仅需不到 5 分钟，在 CPU 上约需 30 分钟。

### 1.4 起始代码：`cs336_basics/pretokenization_example.py` 与 `tests/adapters.py`

官方提供的并行分块边界定位示例源码如下，可直接用于定位不跨 `<|endoftext|>` 文档边界的文件字节偏移切片：

```python
import os
from typing import BinaryIO


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))
```

`tests/adapters.py` 定义了全部 21 个测试入口函数的精确类型签名与张量契约（使用 `jaxtyping` 标注）：

| 模块分类 | `adapters.py` 函数签名 | 核心契约与权重字典键名规范 |
| :--- | :--- | :--- |
| **BPE 分词** | `run_train_bpe(input_path, vocab_size, special_tokens, **kwargs)` | 返回 `(vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]])` |
| **BPE 分词** | `get_tokenizer(vocab, merges, special_tokens=None)` | 返回实现 `__init__`、`from_files`、`encode`、`encode_iterable`、`decode` 的实例 |
| **基础层** | `run_linear(d_in, d_out, weights, in_features)` | `weights`: `(d_out, d_in)`；`in_features`: `(..., d_in)` |
| **基础层** | `run_embedding(vocab_size, d_model, weights, token_ids)` | `weights`: `(vocab_size, d_model)`；`token_ids`: `Int[Tensor, "..."]` |
| **基础层** | `run_rmsnorm(d_model, eps, weights, in_features)` | `weights`: `(d_model,)`；内部须提升至 `float32` 计算 |
| **激活与 FFN** | `run_silu(in_features)` | $\text{SiLU}(x) = x \cdot \sigma(x)$ |
| **激活与 FFN** | `run_swiglu(d_model, d_ff, w1_weight, w2_weight, w3_weight, in_features)` | `w1`, `w3`: `(d_ff, d_model)`；`w2`: `(d_model, d_ff)` |
| **位置编码** | `run_rope(d_k, theta, max_seq_len, in_query_or_key, token_positions)` | `in_query_or_key`: `(..., seq_len, d_k)`；`token_positions`: `(..., seq_len)` |
| **注意力** | `run_softmax(in_features, dim)` | 沿 `dim` 减去最大值后做归一化 |
| **注意力** | `run_scaled_dot_product_attention(Q, K, V, mask=None)` | `mask` 中 `True` 表示允许关注，`False` 表示屏蔽（$-\infty$） |
| **注意力** | `run_multihead_self_attention(d_model, num_heads, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, in_features)` | 无 RoPE 因果多头自注意力；需支持批处理所有头 |
| **注意力** | `run_multihead_self_attention_with_rope(d_model, num_heads, max_seq_len, theta, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, in_features, token_positions=None)` | 带 RoPE 因果多头自注意力；头维度为 $d_{\text{model}} / \text{num\_heads}$ |
| **完整模型** | `run_transformer_block(d_model, num_heads, d_ff, max_seq_len, theta, weights, in_features)` | 键名：`attn.{q,k,v,output}_proj.weight`, `ln{1,2}.weight`, `ffn.w{1,2,3}.weight` |
| **完整模型** | `run_transformer_lm(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta, weights, in_indices)` | 键名：`token_embeddings.weight`, `layers.{i}.*`, `ln_final.weight`, `lm_head.weight` |
| **训练组件** | `run_cross_entropy(inputs, targets)` | `inputs`: `(batch_size, vocab_size)`；返回标量均值 |
| **训练组件** | `run_gradient_clipping(parameters, max_l2_norm)` | 就地修改 `p.grad`，$\varepsilon = 10^{-6}$ |
| **训练组件** | `get_adamw_cls()` | 返回 `torch.optim.Optimizer` 的 AdamW 子类 |
| **训练组件** | `run_get_lr_cosine_schedule(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters)` | 注意 PDF 正文写作 `get_lr_cosine_schedule`，适配器实际名称带 `run_` 前缀 |
| **数据与存档** | `run_get_batch(dataset, batch_size, context_length, device)` | 返回 `(inputs, targets)`，形状均为 `(batch_size, context_length)` |
| **数据与存档** | `run_save_checkpoint(model, optimizer, iteration, out)` | 序列化模型、优化器状态与迭代步数 `iteration` |
| **数据与存档** | `run_load_checkpoint(src, model, optimizer)` | 恢复状态并返回整数 `iteration` |

---

## 2. 字节级 BPE 分词器（Byte-Pair Encoding Tokenizer）

第一部分要求训练并实现一个字节级 BPE（Byte-level BPE）分词器 [Sennrich et al., 2016; Wang et al., 2019]：将任意 Unicode 字符串表示为 UTF-8 字节序列，在此基础上训练合并词表，并实现流式编码与解码。

### 2.1 Unicode 标准与编码（UTF-8）

Unicode 标准将字符映射到整数码点（Code Point）。截至 2025 年 9 月发布的 **Unicode 17.0**，该标准覆盖 172 种文字脚本、共定义 **159,801** 个字符。在 Python 中，`ord()` 将单个字符转为整数码点，`chr()` 执行逆转换（例如 `ord('牛') == 29275`、`chr(29275) == '牛'`）。

**Problem (unicode1): 理解 Unicode（1 分）**
- **(a)** `chr(0)` 返回什么 Unicode 字符？（一句回答）
- **(b)** 该字符的字符串表示（`__repr__()`）与其打印输出（`print`）有何区别？（一句回答）
- **(c)** 当该字符出现在文本中时会发生什么？请在 Python 解释器中测试 `chr(0)`、`print(chr(0))`、`"this is a test" + chr(0) + "string"` 以及 `print("this is a test" + chr(0) + "string")`。（一句回答）

直接使用约 15 万个 Unicode 码点作为词表既过于庞大又高度稀疏。Unicode 定义了三种编码方案：UTF-8、UTF-16 和 UTF-32，其中 UTF-8 占据了互联网 98% 以上的网页。通过 `str.encode("utf-8")` 可将 21 位码点转换为值域在 `0..255` 的字节序列，从而得到仅 256 个基础元素、永不出现 OOV（未登录词）的初始词表。需注意一个 Unicode 字符可能对应多个 UTF-8 字节（例如 `"hello! こんにちは!"` 共 13 个字符，但 UTF-8 编码长度为 23 字节）。

**Problem (unicode2): Unicode 编码（3 分）**
- **(a)** 为什么在训练分词器时优先选择 UTF-8 编码的字节，而不是 UTF-16 或 UTF-32？（一至两句回答）
- **(b)** 下述（错误的）UTF-8 解码函数为何有误？请给出一个会导致错误结果的输入字节串示例并说明原因：
```python
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
```
- **(c)** 给出一个无法解码为任何有效 Unicode 字符的双字节序列，并用一句话解释原因。

### 2.2 子词分词与 BPE 训练流程

纯字节分词虽然消除了 OOV，但会使序列长度膨胀约 5 倍，显著增加每步计算开销并拉长长程依赖。BPE 通过迭代将最频繁出现的相邻字节对合并为新的子词索引，在 256 基础字节词表之上用适度词表大小换取高序列压缩比。

BPE 分词器训练包含三个主要步骤：

1. **词表初始化（Vocabulary Initialization）**：构建从整数 ID 到 `bytes` 的双射，初始包含全部 256 个单字节（`0..255`）以及用户指定的特殊 Token（如 `<|endoftext|>`）。
2. **预分词（Pre-tokenization）**：若每次合并都全量扫描语料库计算成本极高，且直接跨词合并会导致 `dog!` 与 `dog.` 产生语义割裂。因此先通过粗粒度预分词将语料拆分为预分词单元（Pre-tokens）并统计频次（`dict[tuple[bytes, ...], int]`）。本作业采用 GPT-2 / `tiktoken` 风格的正则表达式：

```python
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

   使用第三方 `regex` 库配合 `re.finditer(PAT, ...)` 进行流式迭代计数，避免将全部预分词结果列表化常驻内存。注意字节级 BPE 包含空格与标点字节，因此**不需要**像 Sennrich et al. (2016) 那样添加显式词尾符（`</w>`）。
3. **计算 BPE 合并（Compute BPE Merges）**：在不跨越预分词边界的前提下统计所有相邻字节对频率，选出最高频的字节对 `(A, B)` 合并为新 Token `AB` 加入词表，并记录到有序 `merges` 列表中。
   - **平局打破规则（Tie-breaking）**：当多个字节对频次相同时，**确定性地选择字典序更大（lexicographically greater）的字节对**。例如 `max([("A", "B"), ("A", "C"), ("B", "ZZ"), ("BA", "A")])` 返回 `('BA', 'A')`。
4. **特殊 Token（Special Tokens）**：如 `<|endoftext|>` 用于标记文档边界。训练时**必须先按特殊 Token 切分语料**（可用 `re.split` 配合 `re.escape` 构造 `"|".join(...)` 分隔符），确保特殊 Token 两侧的文本绝不发生跨边界合并，且特殊 Token 本身不参与合并频率统计。

**Example (`bpe_example`)**：语料为 `low`（5 次）、`lower`（2 次）、`widest`（3 次）、`newest`（6 次），含特殊 Token `<|endoftext|>`。首轮统计对频：`es: 9, st: 9, we: 8, lo: 7, ow: 7, ...`。`('e', 's')` 与 `('s', 't')` 同为 9 次，按字典序取 `('s', 't')`；次轮最高为 `('e', 'st')`（9 次）。前 6 次合并序列依次为 `['s t', 'e st', 'o w', 'l ow', 'w est', 'n e']`，此时词表为 `[<|endoftext|>, ...256 bytes..., st, est, ow, low, west, ne]`，`newest` 将被分词为 `[ne, west]`。

### 2.3 高效训练优化与实验题

- **并行化预分词**：预分词是主要瓶颈，可使用 `multiprocessing` 配合前文 `pretokenization_example.py` 中的 `find_chunk_boundaries` 在 `<|endoftext|>` 边界处切分语料并行统计频次。
- **增量更新合并计数**：朴素 BPE 在每轮合并都全量重算所有字节对频次。事实上每次合并 `(A, B) -> AB` 仅影响包含 `(A, B)` 的预分词中相邻的字节对，通过维护倒排索引与增量频次缓存可极大加速训练（注：Python 中合并阶段本身为串行）。
- **性能剖析与降尺度调试**：使用 `cProfile` 或 `py-spy` 定位瓶颈；开发调试时可先在 TinyStories 验证集（2.2 万篇文档，而非训练集的 212 万篇）上验证优化效果。

**Problem (train_bpe): BPE 分词器训练（15 分）**
- **交付要求**：实现函数 `train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]` 并接入 `adapters.run_train_bpe`，通过 `uv run pytest tests/test_train_bpe.py`。
- **可选扩展**：可使用 C++（`cppyy`/`nanobind`）或 Rust（`PyO3`）重写关键部分，但需注意多数正则引擎对 GPT-2 正则的负向前瞻支持不佳（Oniguruma 较快，但 Python `regex` 包实际更快）。

**Problem (train_bpe_tinystories): 在 TinyStories 上训练 BPE（2 分）**
- **(a)** 在 TinyStories 上训练 `vocab_size=10,000` 的字节级 BPE 分词器（包含 `<|endoftext|>`），将词表与合并规则序列化到磁盘。报告耗时、内存占用与最长 Token，并判断其是否合理。资源上限：$\le 30$ 分钟（无 GPU），$\le 30\text{ GB}$ 内存（提示：合理实现可在 2 分钟内完成）。
- **(b)** 对训练代码进行 Profile，指出耗时最多的步骤。（一至两句回答）

**Problem (train_bpe_expts_owt): 在 OpenWebText 上训练 BPE（2 分）**
- **(a)** 在 OpenWebText 上训练 `vocab_size=32,000` 的字节级 BPE 分词器并序列化保存，报告最长 Token 及其合理性。资源上限：$\le 12$ 小时（无 GPU），$\le 100\text{ GB}$ 内存。
- **(b)** 对比分析 TinyStories 与 OpenWebText 训练得到的分词器差异。（一至两句回答）

### 2.4 BPE 编码、流式处理与解码

**编码流程**：
1. 处理特殊 Token（需注意重叠特殊 Token 的最长优先匹配，如 `tests/test_tokenizer.py` 测试了同时存在 `<|endoftext|>` 与 `<|endoftext|><|endoftext|>` 的情形），对非特殊文本段使用 `PAT` 正则预分词。
2. 将每个预分词转为 UTF-8 字节列表，严格按照训练阶段生成的 `merges` 顺序（优先级从早到晚）依次合并可应用的字节对，最后映射为词表整数 ID。
- **示例 (`bpe_encoding`)**：输入 `'the cat ate'`，合并规则 `[(b't', b'h'), (b' ', b'c'), (b' ', b'a'), (b'th', b'e'), (b' a', b't')]` $\implies$ 预分词 `['the', ' cat', ' ate']` $\implies$ `[b'the']`, `[b' c', b'a', b't']`, `[b' at', b'e']` $\implies$ ID 序列 `[9, 7, 1, 5, 10, 3]`。
- **内存考量**：对于无法整文件读入内存的大语料，必须实现惰性生成器 `encode_iterable`，保证内存占用为常数级而非随文件大小线性增长（`test_encode_iterable_memory_usage` 在 Linux 上限制为 1 MB RSS 增量），同时不可在任意位置截断导致跨边界产生不一致分词。

**解码流程**：根据整数 ID 查表拼接对应字节串，调用 `.decode("utf-8", errors="replace")`，将无效或不完整的 UTF-8 字节序列自动替换为官方替代字符 `U+FFFD`（``）。

**Problem (tokenizer): 实现 Tokenizer 类（15 分）**
推荐接口如下（需通过 `adapters.get_tokenizer` 及 `uv run pytest tests/test_tokenizer.py`）：
- `__init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None)`：若 `special_tokens` 不在词表中则追加。
- `from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None)`：类方法，从磁盘序列化文件加载构造。
- `encode(self, text: str) -> list[int]`
- `encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]`
- `decode(self, ids: list[int]) -> str`

**Problem (tokenizer_experiments): 分词器实验（4 分）**
- **(a)** 从 TinyStories 和 OpenWebText 各采样 10 篇文档，分别用 10K 与 32K 分词器编码，计算各自的压缩率（bytes/token）。
- **(b)** 用 TinyStories 分词器编码 OpenWebText 样本会发生什么？对比压缩率与定性现象。
- **(c)** 估算你的分词器吞吐量（bytes/second），并推算编码 The Pile 数据集（825 GB）需要多长时间。
- **(d)** 将 TinyStories 与 OpenWebText 的训练集和验证集编码并保存为 `uint16` 类型的 NumPy 数组。为什么 `uint16` 是合适的数据类型？

---

## 3. Transformer 语言模型架构

语言模型接收形状为 `(batch_size, sequence_length)` 的整数 Token ID 张量，输出形状为 `(batch_size, sequence_length, vocab_size)` 的下一个词未归一化对数概率（Logits，训练时送入交叉熵，推理时经 Softmax 采样）。

### 3.1 总体数据流与 Pre-Norm 架构

官方 PDF Figure 1（总体架构）与 Figure 2（Pre-Norm Transformer Block）的数据流如下：

```text
[Figure 1: Transformer LM]                    [Figure 2: Pre-Norm Transformer Block]
Token IDs: (B, S)                             Input x: (B, S, d_model)
   │                                             │
   ▼                                             ├───────────────────────┐
Token Embedding (V, d_model)                     ▼                       │
   │                                          RMSNorm                    │
   ▼                                             │                       │
┌─────────────────────────┐                      ▼                       │
│  Transformer Block × L  │                Causal Multi-Head             │
│  (Pre-Norm + RoPE +     │                Self-Attention (+ RoPE)       │
│   SwiGLU)               │                      │                       │
└─────────────────────────┘                      ▼                       │
   │                                            (+) ◄────────────────────┘
   ▼                                             │
Final RMSNorm                                    ├───────────────────────┐
   │                                             ▼                       │
   ▼                                          RMSNorm                    │
LM Head Linear (d_model → V)                     │                       │
   │                                             ▼                       │
   ▼                                          SwiGLU FFN                 │
Logits: (B, S, V)                                │                       │
                                                 ▼                       │
                                                (+) ◄────────────────────┘
                                                 │
                                                 ▼
                                              Output y: (B, S, d_model)
```

### 3.2 批处理、Einsum 与行优先内存布局

Transformer 中大量算子需兼容任意前导批处理维度（如 `(batch, seq, ...)` 或 `(batch, heads, seq, ...)`）。课程强烈推荐使用 `einops`（`einsum` 与 `rearrange`）或 `einx` 编写自文档化的张量收缩与维度重排，并辅以 `jaxtyping` 类型标注。

**数学记号与内存顺序（3.2.1 节）**：
- 本讲义数学公式采用**列向量惯例**：$y = W x$，其中行优先存储的权重矩阵 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，列向量 $x \in \mathbb{R}^{d_{\text{in}}}$。
- PyTorch/NumPy 采用 C 风格**行优先（Row-major）**存储，批量输入形状为 $X \in \mathbb{R}^{\text{batch} \times d_{\text{in}}}$，因此直接矩阵乘法需写为转置形式 $y = X W^\top$，或直接使用 `einsum(D, A, "... d_in, d_out d_in -> ... d_out")`。

### 3.3 参数初始化、Linear 与 Embedding 模块

**参数初始化规范（3.3.1 节）**：
使用 `torch.nn.init.trunc_normal_` 进行截断正态初始化：
- **Linear 权重**：$\mathcal{N}(\mu = 0, \sigma^2 = \frac{2}{d_{\text{in}} + d_{\text{out}}})$，截断区间为 $[-3\sigma, 3\sigma]$。
- **Embedding 权重**：$\mathcal{N}(\mu = 0, \sigma^2 = 1)$，截断区间为 $[-3, 3]$。
- **RMSNorm 增益**：全 1 向量 $\mathbf{1}$。

**Problem (linear): 实现 Linear 模块（1 分）**
- 继承 `nn.Module`，不设偏置项（Bias），构造并存储形状为 `(out_features, in_features)` 的 `nn.Parameter` 权重 $W$（**不要存为 $W^\top$**）。
- 接口：`__init__(self, in_features: int, out_features: int, device=None, dtype=None)` 与 `forward(self, x: torch.Tensor) -> torch.Tensor`。
- 禁止使用 `nn.Linear` 或 `F.linear`。接入 `adapters.run_linear` 并通过 `uv run pytest -k test_linear`。

**Problem (embedding): 实现 Embedding 模块（1 分）**
- 继承 `nn.Module`，将嵌入矩阵存储为形状 `(num_embeddings, embedding_dim)` 的 `nn.Parameter`（即 `d_model` 在最后一维）。
- 接口：`__init__(self, num_embeddings: int, embedding_dim: int, device=None, dtype=None)` 与 `forward(self, token_ids: torch.Tensor) -> torch.Tensor`。
- 禁止使用 `nn.Embedding` 或 `F.embedding`。接入 `adapters.run_embedding` 并通过 `uv run pytest -k test_embedding`。

### 3.4 Pre-Norm Transformer Block 各组件详解

#### 3.4.1 Root Mean Square Layer Normalization（RMSNorm）

相比传统 LayerNorm，Pre-Norm 架构保留了一条从输入嵌入直通最终输出层的无归一化“残差流（Residual Stream）”以改善梯度流。RMSNorm [Zhang & Sennrich, 2019] 定义如下：

$$
\text{RMSNorm}(a_i) = \frac{a_i}{\text{RMS}(a)} g_i, \quad \text{RMS}(a) = \sqrt{\frac{1}{d_{\text{model}}} \sum_{i=1}^{d_{\text{model}}} a_i^2 + \varepsilon}
$$

其中 $g \in \mathbb{R}^{d_{\text{model}}}$ 为可学习增益参数，$\varepsilon$ 默认为 `1e-5`。**关键数值要求**：计算平方与均方根前必须将输入张量显式转换为 `torch.float32`，计算完成后再转换回原始 `in_dtype`：

```python
in_dtype = x.dtype
x = x.to(torch.float32)
# 执行 RMSNorm 计算
result = ...
return result.to(in_dtype)
```

**Problem (rmsnorm): 实现 RMSNorm（1 分）**
- 接口：`__init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None)` 与 `forward(self, x: torch.Tensor) -> torch.Tensor`。
- 接入 `adapters.run_rmsnorm` 并通过 `uv run pytest -k test_rmsnorm`。

#### 3.4.2 Position-Wise Feed-Forward Network（SwiGLU）

现代 LLM（如 Llama 3、Qwen 2.5）放弃了原始 Transformer 的 `4x` 维度 ReLU FFN，改用无偏置的 **SwiGLU**（SiLU 与门控线性单元 GLU 的结合）：

$$
\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}
$$

$$
\text{FFN}(x) = \text{SwiGLU}(x, W_1, W_2, W_3) = W_2 \bigl(\text{SiLU}(W_1 x) \odot W_3 x\bigr)
$$

其中 $x \in \mathbb{R}^{d_{\text{model}}}$，$W_1, W_3 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$，$W_2 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$，隐藏层维度规范设定为 $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$ 且**向上/向下取整至 64 的倍数**以契合 GPU Tensor Core 对齐要求。

**Problem (positionwise_feedforward): 实现前馈网络（2 分）**
- 本题特许直接使用 `torch.sigmoid` 保证数值稳定性。
- 接入 `adapters.run_swiglu` 并通过 `uv run pytest -k test_swiglu`（另需完成 `adapters.run_silu` 以通过 `test_silu_matches_pytorch`）。

#### 3.4.3 旋转位置编码（RoPE）

对于位置 $i$ 的查询或键向量 $q^{(i)} \in \mathbb{R}^d$，RoPE [Su et al., 2021] 对其相邻特征对 $q^{(i)}_{2k-1:2k}$（$k \in \{1, \dots, d/2\}$）施加二维旋转变换 $R_i$，旋转角为：

$$
\theta_{i,k} = \frac{i}{\Theta^{(2k-2)/d}}
$$

其中分块对角矩阵 $R_i = \text{diag}(R_i^1, R_i^2, \dots, R_i^{d/2})$，每个 $2 \times 2$ 旋转块定义为：

$$
R_i^k = \begin{pmatrix} \cos(\theta_{i,k}) & -\sin(\theta_{i,k}) \\ \sin(\theta_{i,k}) & \cos(\theta_{i,k}) \end{pmatrix}
$$

**工程要求**：不应显式构造 $d \times d$ 稀疏矩阵，应利用二维旋转代数性质直接计算；可在 `__init__` 中预计算二维 `cos` 和 `sin` 查找表，并通过 `self.register_buffer(..., persistent=False)` 注册为非持久化缓冲区（非 `nn.Parameter`），各层可共享同一个 `RotaryPositionalEmbedding` 实例。

**Problem (rope): 实现 RoPE（2 分）**
- 接口：`__init__(self, theta: float, d_k: int, max_seq_len: int, device=None)` 与 `forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor`。
- 需支持任意前导批处理维度 `(..., seq_len, d_k)`，并根据 `token_positions` 沿序列维切片 `cos`/`sin`。
- 接入 `adapters.run_rope` 并通过 `uv run pytest -k test_rope`。

#### 3.4.4 Softmax 与缩放点积注意力（SDPA）

**数值稳定 Softmax**：利用平移不变性，先沿指定维度减去最大值再求指数：

$$
\text{softmax}(v)_i = \frac{\exp(v_i - \max_j v_j)}{\sum_{k=1}^n \exp(v_k - \max_j v_j)}
$$

**Problem (softmax): 实现 Softmax（1 分）**：接入 `adapters.run_softmax`，通过 `uv run pytest -k test_softmax_matches_pytorch`。

**缩放点积注意力**：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

**掩码约定**：布尔掩码 $M \in \{\text{True}, \text{False}\}^{n \times m}$ 中，**`True` 表示位置 $(i, j)$ 允许信息流动（关注）**，**`False` 表示屏蔽**（在 Softmax 前将对应注意力分数置为 $-\infty$，使其概率为 0）。

**Problem (scaled_dot_product_attention): 实现 SDPA（5 分）**
- 兼容 `(batch_size, ..., seq_len, d_k/d_v)` 任意批维度及可选掩码。
- 接入 `adapters.run_scaled_dot_product_attention`，通过 `test_scaled_dot_product_attention`（3D）和 `test_4d_scaled_dot_product_attention`（4D）。

#### 3.4.5 因果多头自注意力（Causal Multi-Head Self-Attention）

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h), \quad \text{head}_i = \text{Attention}(Q_i, K_i, V_i)
$$

$$
\text{MultiHeadSelfAttention}(x) = W_O \text{MultiHead}(W_Q x, W_K x, W_V x)
$$

其中 $d_k = d_v = d_{\text{model}} / h$；参数 $W_Q, W_K, W_V, W_O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$（投影可分 3 次矩阵乘完成，或进阶合并 $W_{QKV}$ 为单次矩阵乘）。
- **因果掩码**：利用 `torch.triu` 或广播索引比较构造下三角为 `True` 的掩码，保证位置 $i$ 仅关注 $j \le i$。
- **应用 RoPE**：仅对 $Q$ 和 $K$ 应用 RoPE（**不对 $V$ 应用**），且将 `num_heads` 维度视为批处理维度，使每个注意力头使用完全相同的旋转角度。

**Problem (multihead_self_attention): 实现因果多头自注意力（5 分）**
- 接入 `adapters.run_multihead_self_attention`（无 RoPE 版）与 `adapters.run_multihead_self_attention_with_rope`（带 RoPE 版），通过 `uv run pytest -k test_multihead_self_attention`。

### 3.5 Transformer Block、完整 LM 与资源核算

**Problem (transformer_block): 实现 Transformer Block（3 分）**
- 实现 Pre-Norm 双子层残差结构：$z = x + \text{MHA}(\text{RMSNorm}(x))$，$y = z + \text{FFN}(\text{RMSNorm}(z))$。
- 接入 `adapters.run_transformer_block`，通过 `uv run pytest -k test_transformer_block`。

**Problem (transformer_lm): 实现完整 Transformer LM（3 分）**
- 接收 `vocab_size`、`context_length`、`d_model`、`num_layers`、`num_heads`、`d_ff`、`rope_theta`，串联 Token Embedding、$L$ 个 Block、最终 RMSNorm 及 LM Head。
- 接入 `adapters.run_transformer_lm`，通过 `uv run pytest -k test_transformer_lm`（含截断输入测试 `test_transformer_lm_truncated_input`）。

**FLOPs 核算规则**：矩阵乘 $A \in \mathbb{R}^{m \times n}$ 与 $B \in \mathbb{R}^{n \times p}$ 需要 $2mnp$ 次浮点运算（FLOPs）。

**Problem (transformer_accounting): Transformer LM 资源核算（5 分）**
基于本作业架构构建 GPT-2 XL 规格模型：`vocab_size=50,257`、`context_length=1,024`、`num_layers=48`、`d_model=1,600`、`num_heads=25`、`d_ff=4,288`（$\approx \frac{8}{3} \times 1600$ 取 64 倍数）。
- **(a)** 计算该模型总可训练参数量，以及单精度浮点（FP32）加载所需的内存字节数。（一至两句回答）
- **(b)** 列出完成一次 `context_length` 序列前向传播的所有矩阵乘法及其描述，并给出总 FLOPs。
- **(c)** 根据上述分析，模型中哪一部分消耗的 FLOPs 最多？（一至两句回答）
- **(d)** 对 GPT-2 Small（12 层, $d=768$, 12 头）、GPT-2 Medium（24 层, $d=1024$, 16 头）和 GPT-2 Large（36 层, $d=1280$, 20 头）重复上述分析，给出各组件 FLOPs 占比及随模型规模增大比例如何变化。
- **(e)** 若将 GPT-2 XL 的上下文长度增至 `16,384`，单次前向总 FLOPs 及各组件相对占比如何变化？

---

## 4. 损失函数、优化器与学习率调度

### 4.1 交叉熵损失与困惑度

给定 logits 向量 $o_i \in \mathbb{R}^{\text{vocab\_size}}$ 与目标索引 $x_{i+1}$，交叉熵损失与序列困惑度定义为：

$$
\ell_i = -\log \text{softmax}(o_i)[x_{i+1}] = -o_i[x_{i+1}] + \log \sum_{a=1}^{\text{vocab\_size}} \exp(o_i[a])
$$

$$
\text{perplexity} = \exp\left(\frac{1}{m} \sum_{i=1}^m \ell_i\right)
$$

**Problem (cross_entropy): 实现交叉熵损失（1 分）**
- 减去每行最大 logit 以防指数上溢；尽可能直接抵消 $\log$ 与 $\exp$；兼容任意前导批维度并返回全局平均标量损失。
- 接入 `adapters.run_cross_entropy`，通过 `uv run pytest -k test_cross_entropy`（测试含 `1000.0 * inputs` 极限上溢用例）。

### 4.2 SGD 优化器示例与学习率调优

作业给出继承 `torch.optim.Optimizer` 的衰减步长 SGD 参考范例（$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{t+1}} \nabla L(\theta_t; B_t)$）：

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
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr / math.sqrt(t + 1) * grad
                state["t"] = t + 1
        return loss
```

**Problem (learning_rate_tuning): 学习率调优（1 分）**
使用上述 SGD 在玩具二次损失 `(weights**2).mean()` 上分别以 `lr=1e1, 1e2, 1e3` 运行 10 次迭代，观察并简述损失衰减速度变化及何时发散。

### 4.3 AdamW 优化器与显存/算力账本

遵循 Loshchilov & Hutter (2019) Algorithm 2 实现解耦权重衰减的 AdamW（LLM 常用 $(\beta_1, \beta_2) = (0.9, 0.95)$，$\varepsilon = 10^{-8}$）：

```text
Algorithm 1: AdamW Optimizer (注意步数 t 从 1 开始计数)
1: init(θ), m ← 0, v ← 0
2: for t = 1, ..., T do
3:     g ← ∇_θ ℓ(θ; B_t)
4:     α_t ← α * sqrt(1 - β_2^t) / (1 - β_1^t)
5:     θ ← θ - α * λ * θ                       ▷ 解耦权重衰减（直接乘原 lr α，非 α_t）
6:     m ← β_1 * m + (1 - β_1) * g               ▷ 更新一阶矩
7:     v ← β_2 * v + (1 - β_2) * g^2             ▷ 更新二阶矩
8:     θ ← θ - α_t * m / (sqrt(v) + ε)           ▷ 矩修正参数更新
9: end for
```

**Problem (adamw): 实现 AdamW（2 分）**
- 继承 `torch.optim.Optimizer`，接收 `lr`、`betas`、`eps`、`weight_decay`。接入 `adapters.get_adamw_cls`，通过 `uv run pytest -k test_adamw`。

**Problem (adamw_accounting): AdamW 训练资源核算（2 分）**
假设全部张量均采用 `float32` 存储，且 $d_{\text{ff}} = \frac{8}{3} d_{\text{model}}$：
- **(a)** 推导运行 AdamW 的峰值显存，分解为：参数（Parameters）、激活值（Activations，仅计入 Transformer 块内 RMSNorm、QKV 投影、$QK^\top$、Softmax、加权求和、输出投影、SwiGLU $W_1/W_2/W_3$、SiLU、逐元素乘，以及最终 RMSNorm、LM Head 和交叉熵 logits）、梯度（Gradients）与优化器状态（Optimizer State），用 `batch_size` 与模型超参数给出代数表达式。
- **(b)** 代入 GPT-2 XL 超参数得到关于 `batch_size` 的线性表达式 $a \cdot \text{batch\_size} + b$，计算 80 GB 显存下允许的最大 `batch_size`。
- **(c)** 推导执行一步 AdamW 更新本身所需的 FLOPs 代数表达式。
- **(d)** 一张 NVIDIA H100 的“float32”（实为 TF32）理论峰值算力为 **495 TFLOP/s**。若达到 **50% MFU**，且反向传播算力按前向的 2 倍计算，在单卡 H100 上以 `batch_size=1024` 训练 GPT-2 XL 共 400K 步需要多少小时？

### 4.4 余弦退火学习率调度与梯度裁剪

**带 Warmup 的余弦学习率调度**（LLaMA 风格）：给定当前步 $t$、最大学习率 $\alpha_{\max}$、最小学习率 $\alpha_{\min}$、预热步数 $T_w$ 与余弦周期末步 $T_c$：

$$
\alpha_t = \begin{cases}
\dfrac{t}{T_w} \alpha_{\max}, & t < T_w \\
\alpha_{\min} + \dfrac{1}{2} \left(1 + \cos\left(\dfrac{t - T_w}{T_c - T_w} \pi\right)\right)(\alpha_{\max} - \alpha_{\min}), & T_w \le t \le T_c \\
\alpha_{\min}, & t > T_c
\end{cases}
$$

**Problem (learning_rate_schedule): 实现余弦学习率调度（1 分）**
- 接入 `adapters.run_get_lr_cosine_schedule` 并通过 `uv run pytest -k test_get_lr_cosine_schedule`。

**全局梯度裁剪（4.5 节）**：计算所有参数梯度拼接后的全局 $\ell_2$ 范数 $\|g\|_2$；若 $\|g\|_2 > M$，则就地将所有梯度统一缩放因子 $\frac{M}{\|g\|_2 + \varepsilon}$（默认 $\varepsilon = 10^{-6}$）。

**Problem (gradient_clipping): 实现梯度裁剪（1 分）**
- 接入 `adapters.run_gradient_clipping` 并通过 `uv run pytest -k test_gradient_clipping`（注意跳过 `p.grad is None` 的冻结参数）。

---

## 5. 训练循环与基础设施

### 5.1 内存映射数据加载器（Data Loader）

将各文档经 `<|endoftext|>` 拼接为一维 Token 序列 $x = (x_1, \dots, x_n)$。每次随机采样 `batch_size` 个起始索引 $1 \le i \le n - m$（0-based 为 $0 \le i < n - m$），切出长度为 $m = \text{context\_length}$ 的输入序列与右移 1 位的目标序列，无须 Padding。对于超大数据集，须使用 `np.memmap` 或 `np.load(..., mmap_mode='r')` 按需虚拟内存映射读取，并显式校验所读 Token ID 未越界词表范围。

**Problem (data_loading): 实现数据加载（2 分）**
- 接收一维整数 NumPy 数组、`batch_size`、`context_length` 和 PyTorch 设备字符串（如 `'cpu'`、`'cuda:0'`、`'mps'`），返回放置于目标设备上的 `(inputs, targets)` 张量对。接入 `adapters.run_get_batch` 并通过 `uv run pytest -k test_get_batch`。

### 5.2 检查点序列化与完整训练脚本

**Problem (checkpointing): 实现模型 Checkpoint（1 分）**
- `save_checkpoint(model, optimizer, iteration, out)`：将 `model.state_dict()`、`optimizer.state_dict()` 与 `iteration` 打包 via `torch.save(obj, out)` 写入路径或二进制文件流。
- `load_checkpoint(src, model, optimizer) -> int`：通过 `torch.load` 恢复状态并返回保存的 `iteration`。
- 接入 `adapters.run_save_checkpoint` 与 `adapters.run_load_checkpoint`，通过 `uv run pytest -k test_checkpointing`。

**Problem (training_together): 整合完整训练脚本（4 分）**
- 支持命令行配置全部模型与优化器超参数。
- 使用 `np.memmap` 高效加载大规模训练与验证数据集。
- 定期保存 Checkpoint 至指定路径，并向控制台或 Weights & Biases 记录训练与验证集指标。

---

## 6. 文本生成与采样解码（Decoding）

自回归解码每步取模型输出序列最后一个位置 $t$ 的 logits $v = \text{TransformerLM}(x_{1\dots t})_t \in \mathbb{R}^{\text{vocab\_size}}$，结合以下两种采样控制技巧生成下一个 Token，直至遇到 `<|endoftext|>` 或达到最大生成长度：

1. **温度缩放（Temperature Scaling）**：引入温度 $\tau > 0$：
   $$
   \text{softmax}(v, \tau)_i = \frac{\exp(v_i / \tau)}{\sum_{j=1}^{\text{vocab\_size}} \exp(v_j / \tau)}
   $$
   当 $\tau \to 0$ 时分布退化为集中在最大 logit 的 One-hot 分布。
2. **核采样（Nucleus / Top-$p$ Sampling）**：令 $q$ 为经温度缩放后的概率分布，取累积概率 $\sum_{j \in V(p)} q_j \ge p$ 的最小高频子集 $V(p)$ 进行截断与重归一化：
   $$
   P(x_{t+1} = i \mid q) = \begin{cases} \dfrac{q_i}{\sum_{j \in V(p)} q_j}, & i \in V(p) \\ 0, & \text{otherwise} \end{cases}
   $$

**Problem (decoding): 实现解码器（3 分）**：支持给定 Prompt 补全至 `<|endoftext|>`、最大生成 Token 数控制、温度缩放与 Top-$p$ 采样。

---

## 7. 实验指南、架构消融与 B200 排行榜

### 7.1 实验日志与 TinyStories 基线配置

**Problem (experiment_log): 实验跟踪基础设施（3 分）**
建立同时以**梯度步数**与**挂钟时间（Wall-clock Time）**为横轴记录训练/验证 Loss 曲线的基础设施，并提交完整的实验记录文档。

**TinyStories 基准超参数（17M 非嵌入参数）**：

| 超参数 | 基准设定 | 说明 |
| :--- | :--- | :--- |
| `vocab_size` | `10,000` | 对应第 2 节训练的 TinyStories BPE 分词器 |
| `context_length` | `256` | 较短上下文加速早期调试 |
| `d_model` | `512` | 略小于 768 以提升迭代速度 |
| `d_ff` | `1,344` | $\approx \frac{8}{3} \times 512 = 1365.3$ 取 64 倍数（$21 \times 64$） |
| `rope_theta` ($\Theta$) | `10,000` | RoPE 频率基数 |
| `num_layers` / `num_heads` | `4` / `16` | $d_k = 32$，非嵌入参数约 17M |
| 总处理 Token 数 | `327,680,000` | `batch_size × steps × context_length` |

在单张 **NVIDIA B200 GPU** 上，正确且批处理良好的实现跑完上述全量配置约需 **20–30 分钟**。

> **架构调试三大法则（7.2.3 节）**：(1) 先在单个 Minibatch 上过拟合，确认 Loss 能迅速降至接近 0；(2) 使用 IDE 断点或 `ipdb` 检查中间张量形状；(3) 实时监控激活值、权重与梯度的范数，防止静默爆炸或消失。

### 7.2 超参数调优与生成实验

**Problem (learning_rate): 学习率扫描（3 分，预算 2 B200 小时）**
- **(a)** 对学习率进行网格/对数扫描并给出搜索策略说明与曲线，使 TinyStories 验证集单 Token 损失 $\le \mathbf{1.45}$。
  - *低资源替代方案（CPU/MPS）*：将总 Token 量降至 `40,000,000`（如 `32 × 5000 × 256`），目标验证损失放宽至 `2.00`（官方代码在 M4 Max 上 MPS 耗时 36 分钟达 1.80，CPU 耗时 1 小时 22 分钟）。
  - *MPS / `torch.compile` 警告*：PyTorch 2.9.0 下 **MPS 严禁开启 `torch.set_float32_matmul_precision('high')`**（TF32 核在 MPS 上存在静默数值损坏导致训练不稳定）；CPU 可用 `torch.compile(model)`，MPS 仅可用 `torch.compile(model, backend="aot_eager")`（Inductor 暂不支持 MPS）。
- **(b)** 验证“最佳学习率位于稳定性边缘（Edge of Stability）”的经验规律：展示至少包含一组发散（Divergent）学习率的对比曲线并分析收敛速率关系。

**Problem (batch_size_experiment): Batch Size 变化实验（1 分，预算 1 B200 小时）**
- 从 `batch_size = 1` 扫描至显存上限（包含 `64`、`128` 等典型值），必要时同步重新调整学习率，绘制曲线并分析批大小对训练动态与吞吐的影响。

**Problem (generate): 文本生成评测（1 分）**
- 使用训练好的模型与解码器（调节温度与 Top-$p$），生成至少 256 个 Token（或直到 `<|endoftext|>`）的文本样本，评价流畅度并分析影响生成质量的两个以上关键因素。

### 7.3 架构消融实验（Ablations）

以下四组消融实验均在 TinyStories 上进行（每组预算 0.5 B200 小时，各 1 分）：

1. **Problem (`layer_norm_ablation`)：移除全部 RMSNorm**。观察在原最优学习率下训练是否崩溃，以及降低学习率能否恢复稳定性。
2. **Problem (`pre_norm_ablation`)：Pre-Norm vs. Post-Norm**。将公式从：
   $$
   z = x + \text{MHA}(\text{RMSNorm}(x)), \quad y = z + \text{FFN}(\text{RMSNorm}(z))
   $$
   改回原始 Transformer 的 Post-Norm 形式：
   $$
   z = \text{RMSNorm}(x + \text{MHA}(x)), \quad y = \text{RMSNorm}(z + \text{FFN}(z))
   $$
   对比两者学习曲线与训练稳定性差异。
3. **Problem (`no_pos_emb`)：RoPE vs. NoPE（无位置编码）**。完全移除 RoPE，在因果掩码隐式提供位置信息的背景下实证对比 RoPE 与 NoPE 的验证集损失。
4. **Problem (`swiglu_ablation`)：SwiGLU vs. SiLU**。将 FFN 替换为无门控的 $\text{FFN}_{\text{SiLU}}(x) = W_2\,\text{SiLU}(W_1 x)$，并设定 $d_{\text{ff}} = 4 \times d_{\text{model}}$ 以匹配参数量，实证对比门控机制的效果。

### 7.4 OpenWebText 主实验与单卡 B200 45 分钟排行榜

**Problem (main_experiment): OpenWebText 实验（2 分，预算 2 B200 小时）**
- 使用与 TinyStories 相同的模型架构与总迭代步数（配合 32K OWT 分词器）在 OpenWebText 上训练（必要时重调学习率与批大小）。
- 对比两者验证集损失数值差异与生成文本流畅度，并解释为何在相同算力预算与模型规模下 OpenWebText 生成质量明显更差。

**Problem (leaderboard): 单卡 B200 45 分钟排行榜（6 分，预算 10 B200 小时）**
- **硬性规则**：
  1. **运行时间上限**：单张 B200 GPU 挂钟时间 **$\le 45$ 分钟**（`0.75 B200-hours`）。
  2. **数据限制**：仅允许使用课程提供的 OpenWebText 训练集。
  3. **基线与提交**：除此之外对模型结构、优化器、精度与系统优化不设限制；提交需明显优于 **5.0** 验证损失的朴素基线，提交验证损失、以挂钟时间（$< 45$ 分钟）为横轴的曲线及改动说明 PR 至 `github.com/stanford-cs336/assignment1-basics-leaderboard`。
- **官方提示探索方向**：参考 Llama 3 / Qwen 2.5 架构设计、`modded-nanogpt` 社区优化（例如词表权重绑定 Weight Tying，需相应调小嵌入初始化标准差），并先在 TinyStories 或 OWT 小子集上快速验证后再运行完整 45 分钟冲榜。
