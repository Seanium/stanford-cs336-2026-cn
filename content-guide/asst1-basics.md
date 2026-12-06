**Stanford CS336 Assignment 1 交互精学与工程避坑指南**。Assignment 1 是整个 CS336 系统栈的基石：不借助 `torch.nn.Linear`、`torch.nn.Embedding`、`F.softmax`、`F.cross_entropy` 与 `torch.optim.AdamW` 等高层算子，完全从零构建一个具备工业级吞吐与数值稳定性的现代 Transformer 训练管线。本指南聚焦**算法复杂度降维（BPE 从数小时优化到 30 秒）**、**硬件对齐与混合精度数值陷阱**、**内存/算力账本推导**以及**单卡 B200（45 分钟）排行榜实战策略**。

---

## 1. 系统全局定位与模块依赖拓扑

在开始编写 `cs336_basics/` 之前，先厘清各模块与 `tests/adapters.py` 之间的测试依赖关系。所有测试均通过 `adapters.py` 注入权重或调用函数，因此内部实现必须严格遵守张量形状契约与 `state_dict` 键名规范：

```text
                       ┌──────────────────────────────────────────┐
                       │         tests/adapters.py (21 hooks)     │
                       └─────┬──────────┬──────────┬──────────┬───┘
                             │          │          │          │
            ┌────────────────▼┐   ┌─────▼────┐   ┌─▼──────┐  ┌▼────────────┐
            │    bpe.py       │   │ model.py │   │optim.py│  │  train.py   │
            ├─────────────────┤   ├──────────┤   ├────────┤  ├─────────────┤
            │ train_bpe()     │   │ Linear   │   │ cross_ │  │ get_batch() │
            │  ├ parallel     │   │ Embedding│   │ entropy│  │ (np.memmap) │
            │  │  pretokenize │   │ RMSNorm  │   │ AdamW  │  │ save/load_  │
            │  └ incremental  │   │ SwiGLU   │   │ cosine_│  │ checkpoint()│
            │    heap merge   │   │ RoPE     │   │ lr()   │  │ generate()  │
            │ Tokenizer       │   │ SDPA     │   │ clip_  │  │ (temp+top_p)│
            │  ├ encode()     │   │ CausalMHA│   │ grad() │  └──────┬──────┘
            │  ├ encode_iter()│   │ Block    │   └───┬────┘         │
            │  └ decode()     │   │ TransLM  │       │              │
            └────────┬────────┘   └─────┬────┘       │              │
                     │                  └────────────┴──────────────┘
                     │                               │
                     ▼                               ▼
           data/*.bin (uint16) ──────────► 45-min Single-B200 Training Loop
```

<div class="callout" markdown="1">

**工程开发黄金次序**：按 `bpe` → `Linear/Embedding/RMSNorm/SiLU/SwiGLU` → `RoPE/Softmax/SDPA` → `CausalMHA/Block/LM` → `CrossEntropy/AdamW/LR/Clip` → `DataLoader/Checkpoint` 的顺序逐个打通 `uv run pytest -k ...`。切忌在底层组件尚未通过单元测试前直接启动完整训练，否则静默形状广播错误（如 RoPE 误用分半排列）会伪装成“模型不收敛”。

</div>

---

## 2. Byte-level BPE 核心工程优化：从数小时到 30 秒

### 2.1 复杂度分析：朴素 $O(M \cdot P)$ vs. 增量倒排索引 + 最大堆

在 `owt_train.txt`（数百 MB 级 subsample，目标 `vocab_size = 32,000`，即需执行 $M = 31,743$ 次合并）上，如果采用“每轮遍历全部唯一预分词（Pre-tokens）重新统计所有相邻字节对频次”的朴素做法：
- 设去重后的唯一预分词数为 $W$（OpenWebText 子集可达数百万级），平均序列长度为 $L$，合并次数为 $M \approx 3.2 \times 10^4$。
- 朴素算法复杂度为 $O(M \cdot W \cdot L)$，在纯 Python 中总操作次数达到 $10^{11}$ 量级，耗时数小时。

**增量更新（Incremental Indexing）的核心洞见**：当选定最高频字节对 $(A, B)$ 并合并为 $AB$ 时，**只有包含 $(A, B)$ 的那些预分词**内部与 $(A, B)$ 相邻的字节对频次会发生变化，其余 99.9%+ 的预分词频次完全不变！

通过维护三张数据结构可将单步合并均摊复杂度降至仅与出现 $(A, B)$ 的词数成正比：
1. **`word_seqs` 与 `word_freqs`**：将每个唯一预分词转为整数 ID 列表（`list[int]`）或字节元组列表，配合其语料频次 `int`。使用整数 ID 而非频繁拼接 `bytes` 对象能大幅减少 Python 对象分配开销。
2. **`pair_counts: dict[tuple[bytes, bytes], int]`**：实时维护当前所有相邻字节对的全局总频次。
3. **`pair_to_words: dict[tuple[bytes, bytes], set[int]]`**：倒排索引，记录哪些预分词 ID 当前包含该字节对。
4. **惰性最大堆（Lazy Max-Heap）**：将 `(freq, pair)` 压入优先队列。每次增量更新某字节对的新频次时，直接向堆中追加新条目（Lazy Deletion），出堆时校验 `freq == pair_counts[pair]` 即可跳过过期条目，无需在堆内做 $O(N)$ 查找删除。

<div class="callout" markdown="1">

**致命陷阱：Python `heapq` 最小堆与 BPE 平局打破方向相反！**  
CS336 官方规范明确规定：当两个字节对频次相等时，**必须选择字典序更大（lexicographically greater）的字节对**（例如 `('s', 't') > ('e', 's')`）。若在 Python `heapq` 中仅对频次取负 `(-count, pair)`：当 `count` 相同时，`heapq` 会按 `pair` 从小到大弹出，恰好选出字典序**最小**的字节对，导致 `test_train_bpe` 全盘错位！  
**正确写法**：定义一个轻量包装类重载 `__lt__`，反转 `pair` 的比较方向：
```python
class _MaxHeapItem:
    __slots__ = ("freq", "pair")
    def __init__(self, freq: int, pair: tuple[bytes, bytes]):
        self.freq = freq
        self.pair = pair
    def __lt__(self, other: "_MaxHeapItem") -> bool:
        if self.freq != other.freq:
            return self.freq > other.freq
        return self.pair > other.pair  # 频次相同时，字典序大者优先出堆
```

</div>

下面通过交互模拟器直观观察 TinyStories 示例（`low/lower/newest/widest/lowest`）中每轮最高频字节对合并与压缩比提升过程：

<div data-widget="cs336-bpe-lab"></div>

### 2.2 预分词并行化与跨进程序列化

在 OpenWebText 上，GPT-2 正则 `PAT` 扫描文本往往比增量合并本身更耗时：
1. **分块策略**：直接复用 `pretokenization_example.py` 中的 `find_chunk_boundaries(f, num_workers, b"<|endoftext|>")`，确保每个 Worker 进程的读取边界对齐到 `<|endoftext|>` 起始处。
2. **先切特殊 Token 再运行 `PAT`**：每个进程内必须先用 `re.split("|".join(map(re.escape, special_tokens)), chunk)` 将 `<|endoftext|>` 等特殊 Token 剥离为硬边界，**切勿让特殊 Token 进入 `PAT` 统计或发生跨文档合并**。
3. **主进程合并计数**：各进程返回局部 `Counter[bytes, int]`（以原始预分词字节串为 Key，避免传输冗长元组），主进程汇总后再展开为整数/单字节序列建索引。

### 2.3 `Tokenizer` 编码性能与 `< 1 MB` 流式内存约束

`tests/test_tokenizer.py` 隐藏了三个最容易踩坑的边界用例：
- **重叠特殊 Token 匹配（`test_overlapping_special_tokens`）**：若 `special_tokens = ["<|endoftext|>", "<|endoftext|><|endoftext|>"]`，直接用 `"|".join(...)` 构建正则会优先匹配短的 `<|endoftext|>`。**必须按长度降序排列**：

```python
sorted_specials = sorted(special_tokens, key=len, reverse=True)
special_pat = "(" + "|".join(re.escape(t) for t in sorted_specials) + ")"
```
- **编码缓存与排序 Rank 查找**：在 `encode()` 中为每个预分词按出现顺序线性扫描全部 32,000 条 `merges` 规则会导致 $O(M)$ 灾难。正确做法是在 `__init__` 中构建 `merge_ranks: dict[tuple[bytes, bytes], int]`（映射合并规则到其创建序号 `0..M-1`），编码单个预分词时每轮仅在当前相邻对中选出 `rank` 最小的一对进行合并（并可配合 LRU 缓存常见高频词，如 `' the'`、`' and'`）。
- **流式编码内存上限（`test_encode_iterable_memory_usage`）**：Linux 下测试通过 `resource.setrlimit(RLIMIT_AS, ...)` 将 `encode_iterable` 的增量内存限制在 **1 MB** 以内。若按行读取大文件（`for line in iterable:`），当某一行极长或跨行存在正则空白匹配（如 `\s+(?!\S)` 匹配跨行换行符）时需谨慎处理缓冲；切忌使用 `"".join(iterable)` 将整个文件加载到内存！同时注意 `test_encode_special_token_trailing_newlines` 与 `double_newlines` 测试，确保 `PAT` 正则逐块/逐行匹配不破坏连续 `\n\n` 的前瞻断言。

{% details 练习 1：BPE 训练确定性与内存受限流式编码排错清单 %}

**问题现象**：
1. `test_train_bpe` 报错 `merges != reference_merges`，前几步相同但第 10 步左右出现分叉；
2. `test_train_bpe_special_tokens` 断言 `b"<|" not in word_bytes` 失败；
3. `test_encode_iterable_tinystories_matches_tiktoken` 出现个别换行符处 Token ID 与 `tiktoken` 不一致。

**逐项根因分析与修复**：
1. **增量更新时未清除自重叠对或脏数据**：在预分词内部就地合并 `(A, B) -> AB` 时，若预分词是 `(A, B, B, C)` 或 `(A, B, A, B)`，逐个替换相邻对会改变相邻上下文。最稳妥的增量更新范式是：对包含 `(A, B)` 的每个预分词 ID `wid`：
   - 先将其**旧序列**中所有相邻对在 `pair_counts` 中的频次减去 `word_freqs[wid]`；
   - 将旧序列一次性合并生成新序列 `new_seq`；
   - 再将**新序列**中所有相邻对在 `pair_counts` 中的频次加上 `word_freqs[wid]`，并更新 `pair_to_words` 与堆。
   这种“全删旧对 → 合并 → 全加新对”的写法可彻底杜绝重叠序列（如 `b'aaa'` 中合并 `('a', 'a')`）的计数差一错误（Off-by-one）。
2. **特殊 Token 未从预分词前剥离**：在调用 `regex.finditer(PAT, text)` 之前，必须先用 `re.split` 按特殊 Token 切分文本，仅对切分后的普通文本片段调用 `PAT`。
3. **跨缓冲区正则断行**：`PAT` 中的 `\s+(?!\S)|\s+` 对换行符后面的非空白字符敏感。若 `encode_iterable(f)` 每次只传单行 `line` 并独立 `encode(line)`，当文件存在 `\n\nHello` 时，第 1 个 `\n` 后紧跟 `\n` 会导致 `tiktoken` 行为与逐行切割不同。**工程解法**：维护固定大小（如 64 KB）的滑动文本缓冲，每次仅消费到缓冲区内倒数第二个特殊边界或安全段落结束处（如最后一个空白/标点边界前），将尾部未完结片段留待下一块拼接，EOF 时清空尾部。这样既保证增量内存远低于 1 MB，又保证切分语义与全量 `encode` 完全一致。

{% enddetails %}

---

## 3. Transformer 核心数值细节与架构陷阱

### 3.1 参数初始化方差设计（为什么 Embedding 是 $\sigma=1$ 而 Linear 是 $\sqrt{2/(d_{\text{in}}+d_{\text{out}})}$）

Assignment 1 规定了精确的初始化分布，其背后有严格的方差传播推导：
- **Linear 层（$\sigma = \sqrt{\frac{2}{d_{\text{in}} + d_{\text{out}}}}$，截断 $[-3\sigma, 3\sigma]$）**：这是标准的 Xavier/Glorot 正态初始化。设输入特征 $x \in \mathbb{R}^{d_{\text{in}}}$ 各分量独立同分布且方差为 1，输出 $y_j = \sum_{i=1}^{d_{\text{in}}} W_{ji} x_i$ 的方差为 $d_{\text{in}} \sigma^2$；同理反向传播梯度方差为 $d_{\text{out}} \sigma^2$。取两者的调和平均 $\sigma^2 = \frac{2}{d_{\text{in}} + d_{\text{out}}}$ 兼顾前向激活与反向梯度的尺度守恒，截断 $\pm 3\sigma$ 防止长尾采样引发初始步 Loss 尖峰。
- **Embedding 层（$\sigma = 1$，截断 $[-3, 3]$）**：Embedding 本质是查表操作（Equivalent to one-hot 向量乘矩阵），**不进行 $d_{\text{in}}$ 维求和**。若同样缩小 $1/\sqrt{V}$ 会导致初始隐状态方差几乎为 0。取 $\sigma = 1$ 可直接使输出激活向量各分量保持单位方差（随后直接进入 RMSNorm 被归一化）。
  - *注意 Weight Tying 陷阱*：如果在排行榜实验中将 `token_embeddings.weight` 与 `lm_head.weight` 权重绑定，此时 LM Head 计算 $x W_{\text{emb}}^\top$ 会对 $d_{\text{model}}$ 维求和，导致初始 logits 方差达到 $d_{\text{model}} \cdot 1^2 = 512$（标准差 $\approx 22.6$），Softmax 瞬间饱和并引发梯度消失！因此如官方第 7.5 节提示，**启用 Weight Tying 时必须显著调小 Embedding 初始化标准差**（如 $\sigma = 1/\sqrt{d_{\text{model}}}$ 或 `0.02`）。

### 3.2 RMSNorm 精度坍塌与 `float32` 强制提升

公式 $\text{RMS}(a) = \sqrt{\frac{1}{d_{\text{model}}} \sum_{i=1}^{d_{\text{model}}} a_i^2 + \varepsilon}$ 在低精度混合精度训练下存在两大硬件陷阱：
1. **FP16 平方上溢**：FP16 最大正数为 $65,504$，只要残差流激活 $|a_i| > 256$（深层 Pre-Norm 模型极易达到此量级），$a_i^2$ 立即溢出为 `inf`，导致 `RMSNorm` 输出 `0` 或 `NaN`。
2. **BF16 累加精度坍塌**：BF16 仅 7 位尾数，机器精度 $\varepsilon_{\text{mach}} \approx 2^{-7} \approx 7.8 \times 10^{-3}$。在对 $d_{\text{model}} = 512$ 或 $1600$ 维平方和顺序累加时，小分量会被大分量彻底吞噬（Swamping），导致分母 $\text{RMS}(a)$ 严重失真。
因此必须在 `RMSNorm.forward` 入口显式执行 `x = x.to(torch.float32)`，在 FP32 中完成平方、均值、开方与乘以可学习增益 $g$ 后，再转回原始 `in_dtype`。

### 3.3 RoPE 相邻偶对旋转 vs. HuggingFace 分半旋转

这是完成 `test_rope` 时最常踩的架构坑！业界存在两种等价但权重排列完全不同的 RoPE 复数配对约定：
- **CS336 / 原论文 Su et al. (2021) 约定（相邻偶对 Interleaved）**：
  将向量视为相邻对 $(x_0, x_1), (x_2, x_3), \dots, (x_{d-2}, x_{d-1})$，对应公式 (8)-(9) 的分块对角矩阵：
  $$
  \begin{pmatrix} x'_{2k} \\ x'_{2k+1} \end{pmatrix} = \begin{pmatrix} \cos\theta_{i,k} & -\sin\theta_{i,k} \\ \sin\theta_{i,k} & \cos\theta_{i,k} \end{pmatrix} \begin{pmatrix} x_{2k} \\ x_{2k+1} \end{pmatrix} = \begin{pmatrix} x_{2k}\cos\theta_{i,k} - x_{2k+1}\sin\theta_{i,k} \\ x_{2k}\sin\theta_{i,k} + x_{2k+1}\cos\theta_{i,k} \end{pmatrix}
  $$
  高效无矩阵乘法实现只需使用 `einops.rearrange` 拆出最后一维的偶/奇元素或直接切片 `x[..., 0::2]` 与 `x[..., 1::2]`，计算后交错还原。
- **HuggingFace / Llama 常见实现约定（分半 Split-Half）**：将前 $d/2$ 维与后 $d/2$ 维配对 $(x_0, x_{d/2})$。**在 CS336 Assignment 1 中，官方快照 `test_rope` 使用的是相邻偶对约定！** 若误用分半 `rotate_half`，单元测试必然无法匹配。

### 3.4 布尔掩码语义、LogSumExp 稳定性与内存映射流式 I/O

- **SDPA 掩码语义反转警告**：Assignment 1 第 3.4.4 节特别指出，`mask[i, j] == True` 代表**允许** Query $i$ 关注 Key $j$，`False` 代表**屏蔽**。因此代码必须用 `scores.masked_fill(~mask, float("-inf"))`（注意取反 `~mask`！）。在因果自注意力中，下三角含对角线（`row >= col`）为 `True`，上三角严格部分（`col > row`）为 `False`。
- **Cross-Entropy 的 LogSumExp 梯度稳定性**：
  令 $m = \max_a o_a$，则：
  $$
  \ell = -o_y + \log \sum_a \exp(o_a) = -(o_y - m) + \log \sum_a \exp(o_a - m)
  $$
  由于所有指数项 $(o_a - m) \le 0$，故 $\exp(o_a - m) \in (0, 1]$ 绝对不会上溢；同时至少有一项等于 $1$，故求和结果 $\ge 1$，$\log$ 绝对不会下溢为 $-\infty$。对其求导得 $\frac{\partial \ell}{\partial o_j} = \frac{\exp(o_j - m)}{\sum_a \exp(o_a - m)} - \mathbb{1}[j=y] \in [-1, 1]$，梯度天然有界。
- **`np.memmap` 高效批采样**：
  由于 TinyStories 10K 与 OpenWebText 32K 的词表大小均小于 $65,536$（$2^{16}$），将 Token 序列序列化为 `np.uint16` 可比 `int64` 节省 **75% 磁盘与页缓存空间**。在 `get_batch` 中切忌用 Python `for` 循环逐条切片：

```python
ix = torch.randint(0, len(dataset) - context_length, (batch_size,))
# 利用 NumPy 向量化二维花式索引一次性提取整个 batch，再转 int64（Embedding 索引需要 LongTensor）
offsets = np.arange(context_length)
idx_mat = ix.numpy()[:, None] + offsets[None, :]
x = torch.from_numpy(dataset[idx_mat].astype(np.int64))
y = torch.from_numpy(dataset[idx_mat + 1].astype(np.int64))
```

  在 CUDA 上训练时，建议先将 CPU 张量 `.pin_memory()` 后使用 `.to(device, non_blocking=True)` 与前向计算流水线重叠，避免 PCIe 拷贝阻塞 GPU。

---

## 4. 资源核算全解与交互账本

下面提供交互式计算器，可实时验证不同参数规模与批大小下的总计算量（$6ND$ 近似）、静态显存（16 B/参数）及单卡/多卡训练时长：

<div data-widget="cs336-accounting"></div>

{% details 练习 2：GPT-2 XL `transformer_accounting` 与 `adamw_accounting` 完整代数推导与数值校验 %}

给定作业第 3.5 节 GPT-2 XL 架构参数：$V = 50,257$，$S = 1,024$，$L = 48$，$d = 1,600$，$h = 25$（$d_k = d_v = 64$）。

#### Part A：`transformer_accounting`（$d_{\text{ff}} = 4,288$）
1. **总参数量与 FP32 加载内存**：
   - Token Embedding：$V \cdot d = 50,257 \times 1,600 = 80,411,200$
   - 单个 Transformer Block：
     - `ln1` + `ln2`：$2 d = 3,200$
     - Attention（$W_Q, W_K, W_V, W_O$）：$4 d^2 = 4 \times 1600^2 = 10,240,000$
     - SwiGLU FFN（$W_1, W_2, W_3$）：$3 d d_{\text{ff}} = 3 \times 1600 \times 4288 = 20,582,400$
     - 单层小计：$30,825,600$；48 层共计：$48 \times 30,825,600 = 1,479,628,800$
   - Final RMSNorm：$d = 1,600$
   - LM Head：$V \cdot d = 50,257 \times 1,600 = 80,411,200$
   - **总参数量**：$P = \mathbf{1,640,452,800} \approx \mathbf{1.64\text{B}}$。
   - **FP32 加载内存**：$1,640,452,800 \times 4\text{ B} = \mathbf{6,561,811,200\text{ B}} \approx \mathbf{6.56\text{ GB}}$（十进制）或 **6.11 GiB**（二进制）。

2. **单序列（$S = 1,024$）前向传播矩阵乘 FLOPs（$2mnp$ 规则）**：
   - 每层 $QKV$ 投影（3 次 $(S \times d) \cdot (d \times d)$）：$3 \times 2 S d^2 = 6 S d^2 = 1.573 \times 10^{10}$
   - 每层 $QK^\top$（$h$ 个头）：$2 h S^2 d_k = 2 S^2 d = 3.355 \times 10^9$
   - 每层 $\text{Attn} \cdot V$：$2 h S^2 d_v = 2 S^2 d = 3.355 \times 10^9$
   - 每层 $W_O$ 投影：$2 S d^2 = 5.243 \times 10^9$
   - 每层 SwiGLU FFN（$W_1, W_3, W_2$ 共 3 次）：$6 S d d_{\text{ff}} = 4.215 \times 10^{10}$
   - 48 层总计：$48 \times 6.984 \times 10^{10} = 3.352 \times 10^{12}$ FLOPs
   - LM Head（$(S \times d) \cdot (d \times V)$）：$2 S d V = 1.647 \times 10^{11}$ FLOPs
   - **前向总 FLOPs**：$\mathbf{3.517 \times 10^{12}}$ FLOPs（$\approx 3.52\text{ TFLOPs}$）。其中 **SwiGLU FFN 占比最高**（$\frac{48 \times 4.215 \times 10^{10}}{3.517 \times 10^{12}} \approx \mathbf{57.5\%}$），其次是线性投影（$28.6\%$）、自注意力点积（$9.2\%$）与 LM Head（$4.7\%$）。
   - **当 $S$ 增至 $16,384$（16 倍）时**：线性层与 FFN 随 $S$ 线性增长（$16\times$），而 $QK^\top$ 与 $\text{Attn}\cdot V$ 随 $S^2$ 平方增长（$256\times$）。总 FLOPs 跃升至 $16 \times 3.195\times 10^{12} + 256 \times 3.221\times 10^{11} = \mathbf{133.58\text{ TFLOPs}}$（约 $38\times$），此时**注意力二次方项占比飙升至 $61.7\%$**，成为绝对计算瓶颈！

#### Part B：`adamw_accounting`（设 $d_{\text{ff}} = \frac{8}{3} d$，全 FP32）
1. **静态显存 $b$**：
   此时 $P = 2 V d + L(12 d^2 + 2d) + d = 1,635,537,600$。
   FP32 参数（$4P$）+ 梯度（$4P$）+ AdamW 状态 $m, v$（$8P$）= $16 P = \mathbf{26.17\text{ GB}}$（十进制）或 $24.37\text{ GiB}$。
2. **激活值显存 $a \cdot \text{batch\_size}$**：
   按题目列出的所有节点统计每样本单精度（4 字节）激活张量元素数：
   - 每层 Block：$2 S d$（两次 RMSNorm）$+ 3 S d$（$Q,K,V$）$+ 2 h S^2$（$QK^\top$ 与 Softmax）$+ S d$（加权和）$+ S d$（$W_O$ 输出）$+ 4 S d_{\text{ff}}$（$W_1, W_3, \text{SiLU}, \odot$）$+ S d$（$W_2$）$= (8 + \frac{32}{3}) S d + 2 h S^2 = 8.301 \times 10^7$ 浮点数/层 $\implies 48$ 层为 $3.985 \times 10^9$。
   - 尾部模块：Final RMSNorm（$S d$）+ LM Head logits（$S V$）+ Cross-Entropy（$S V$）$= 1.046 \times 10^8$ 浮点数。
   - 每样本激活显存 $a \approx (3.985 + 0.105) \times 10^9 \times 4\text{ B} \approx \mathbf{16.36\text{ GB}}$（若 Cross-Entropy 复用 logits 不单算第二个 $S V$，则为 $\mathbf{16.15\text{ GB}}$）。
   - **80 GB 显存下最大 Batch Size**：$\text{Peak} = 16.36 \cdot B + 26.17 \le 80 \implies B_{\max} = \lfloor 53.83 / 16.36 \rfloor = \mathbf{3}$（即 $80\text{ GiB}$ 亦仅能容纳 $B_{\max} = 3$）！
3. **AdamW 更新步 FLOPs**：每个参数约 $14 P$ FLOPs（权重衰减 $2$、一阶矩 $3$、二阶矩 $4$、开方与更新 $5$），远小于前反向计算量。
4. **H100 TF32 训练时长（400K 步，$B = 1024$）**：
   - 总步算力 $= 400,000 \times 1,024 \times (3 \times 3.517 \times 10^{12}) \approx 4.321 \times 10^{21}\text{ FLOPs}$。
   - 50% MFU 下 H100 TF32 有效算力 $= 0.5 \times 495\text{ TFLOP/s} = 247.5\text{ TFLOP/s}$。
   - 所需时长 $= \frac{4.321 \times 10^{21}}{247.5 \times 10^{12} \times 3600} \approx \mathbf{4,850\text{ 小时}}$（约 **202 天**）。

{% enddetails %}

---

## 5. 架构消融机理与单卡 B200（45 分钟）排行榜冲榜攻略

### 5.1 四大消融实验背后的训练动力学解析

| 消融实验 | 预期现象 | 底层动力学与数学机制 |
| :--- | :--- | :--- |
| **移除全部 RMSNorm** | 原最优学习率下极易发散（NaN），必须大幅降低学习率才能勉强训练且 Loss 更差 | 残差流范数随深度 $L$ 呈指数级膨胀（$\|x_l\|^2 \propto (1 + c)^l$），导致 QKV 内积与 logits 剧烈震荡，梯度范数在浅层与深层间严重失衡 |
| **Post-Norm vs. Pre-Norm** | Post-Norm 在无超长 Warmup 时深层梯度极大或早期不稳定，同等配置收敛慢于 Pre-Norm | Pre-Norm 保留了从输入到输出的无阻塞恒等残差通路（Jacobian 特征值紧邻 1）；Post-Norm 每层主干都经过归一化缩减，深层与浅层梯度期望幅值不再一致 |
| **NoPE vs. RoPE** | NoPE 在短上下文下仍能训练（因果下三角掩码隐式编码位置顺序），但验证集 Loss 显著劣于 RoPE 且长距离检索能力退化 | RoPE 直接通过正交旋转内积将相对偏移 $(i-j)$ 注入注意力打分矩阵，使模型无需消耗注意力头容量去重构绝对/相对位置计数器 |
| **SwiGLU vs. SiLU ($4 d_{\text{model}}$)** | 参数量匹配下，SwiGLU 验证集 Loss 稳步优于无门控 SiLU | 门控支路 $\text{SiLU}(W_1 x) \odot W_3 x$ 引入了特征间的**二阶乘法交互（Bilinear Gating）**，相当于逐通道动态路由，表达效率高于纯逐元素非线性 |

### 5.2 45 分钟单卡 B200 排行榜实战架构与系统调优

B200 单卡拥有 **180 GB HBM3e（~8 TB/s 带宽）**与极高的 **BF16（~2,250 TFLOPS）/ FP8（~4,500 TFLOPS）Tensor Core 算力**。在 **固定 45 分钟挂钟时间** 约束下，决定最终 OpenWebText 验证集 Loss 的核心公式是：

$$
\text{Loss}(N, D) \quad \text{受限于} \quad \text{有效算力吞吐} = \text{B200 峰值} \times \text{MFU} \times 2700\text{ s}
$$

这意味着你不仅要优化模型收敛效率（Loss per FLOP），更要极限压榨系统吞吐（Tokens per Second）：

1. **算子编译与核融合（`torch.compile`）**：
   在原生 PyTorch 逐行执行下，手写的 `RMSNorm`、`RoPE`、`SwiGLU` 和 `CrossEntropy` 会触发数十次 HBM 往返读写（Memory-bound）。启用 `torch.compile(model, fullgraph=True)` 后，Inductor 会自动生成融合 Triton Kernel，使 MFU 跃升 $1.5\times\text{–}2.5\times$。
2. **混合精度训练（`torch.autocast("cuda", dtype=torch.bfloat16)`）**：
   所有前向矩阵乘法在 BF16 Tensor Core 上运行（速度比 FP32 快数倍），同时保持 `RMSNorm`、`Softmax` 与优化器主权重/动量（Master Weights & Moments）为 FP32。若熟悉 TransformerEngine / `torchao`，可在大型投影层进一步尝试 FP8。
3. **FlashAttention / `F.scaled_dot_product_attention` 替换（针对榜单实验）**：
   注意作业 1 的核心单元实现禁止调用 `F.scaled_dot_product_attention`；但在第 7.5 节开放式排行榜中，规则明确允许自由优化，将自研注意力替换为 FlashAttention-2/3 或 `torch.nn.functional.scaled_dot_product_attention` 可消除 $O(S^2)$ HBM 读写瓶颈，允许使用更大 `context_length`（如 `512` 或 `1024`）与更大 `batch_size`。
4. **Muon 优化器与 AdamW 混合配比（参考 `modded-nanogpt`）**：
   对于隐藏层二维权重矩阵（QKV、O、SwiGLU $W_{1,2,3}$），**Muon**（Momentum Orthogonalized by Newton-Schulz）通过 5 步牛顿-舒尔茨迭代将动量矩阵近似正交化，比纯 AdamW 节省显存且在相同 wall-clock 时间内显著降低收敛所需的训练步数；Embedding、LM Head 与 1D 归一化增益仍保留 AdamW。
5. **WSD（Warmup-Stable-Decay）学习率调度与算力最优化配比**：
   相比把 $T_c$ 写死步数的余弦退火，在“按时间截断（45 分钟）”的任务中，先以恒定高学习率推进，最后 15%–20% 时间内执行线性或 $1 - \sqrt{t}$ 退火（WSD）更容易踩中高质量收敛终点。模型规模上，应按照 **推理感知过训练** 思路选择中等参数量（例如 50M–150M 范围，视你的 MFU 而定），在 45 分钟内尽可能吃满海量 OpenWebText Tokens（$D/N \gg 20$）。
6. **架构微调组合拳**：开启输入输出词表 **Weight Tying**（省去一层 $V \cdot d$ 大矩阵并加速收敛）、加入 **QK-Norm**（在注意力点积前对 $Q, K$ 做 RMSNorm 防止高学习率下注意力熵坍塌）、以及 **Logit Soft-Capping**（如 $30 \tanh(\text{logits}/30)$ 稳定交叉熵尾步）。

<div class="callout" markdown="1">

**调试清单（Debugging Checklist）**：运行前务必先开启 `torch.cuda.synchronize()` 测量单步迭代耗时（`ms/step`）与吞吐量（`tokens/s`）。如果在 B200 上训练 17M TinyStories 基线耗时超过 30 分钟，或吞吐低于 $10^5\text{ tokens/s}$，瓶颈 90% 出在：(1) 未使用 `np.memmap` 向量化采样导致 CPU 数据加载卡死；(2) 每 10 步就运行全量验证集或保存完整 Checkpoint 阻塞磁盘 I/O；(3) 忘记开启 `bfloat16` 与 `torch.compile`。

</div>

{% details 练习 3：从零实现三大隐蔽 Bug 复盘（MPS TF32 静默损坏 / AdamW 衰减顺序 / 梯度裁剪冻结层） %}

#### 陷阱 1：Apple Silicon (MPS) 下开启 TF32 导致训练静默崩溃
官方第 7.2 节特别警告：在 PyTorch 2.9.0 下如果在 `mps` 设备调用了 `torch.set_float32_matmul_precision('high')`，Metal 后端会调用存在缺陷的 TF32 内核，表现为初始几百步 Loss 正常下降，随后突然出现无法解释的剧烈尖峰甚至 `NaN`。**修复**：仅在 `device.type == "cuda"` 时开启 `'high'`（TF32），`mps` 设备严格保持 `'highest'`（纯 FP32）。

#### 陷阱 2：AdamW 解耦权重衰减的数值等价性与 `test_adamw`
在 Algorithm 1 中，第 8 行写为：
$$\theta \leftarrow \theta - \alpha \lambda \theta$$
注意这里乘的是**未修正偏差的当前学习率 $\alpha$**，而非第 7 行的偏差修正步长 $\alpha_t = \alpha \frac{\sqrt{1 - \beta_2^t}}{1 - \beta_1^t}$！同时，直接写 `p.data -= lr * weight_decay * p.data` 与先做 `p.data.mul_(1 - lr * weight_decay)` 再做矩更新（PyTorch 官方顺序）在浮点舍入上存在 $10^{-6}$ 量级微差（这正是 `tests/test_optimizer.py` 同时兼容两种参考快照的原因）。无论哪种顺序，切忌把 $\lambda \theta$ 加进梯度 `g` 里——那样就退化成了 L2 正则化而非解耦的 AdamW，二阶矩 $v$ 会把权重衰减量错误地除掉！

#### 陷阱 3：`gradient_clipping` 中的设备跨度与冻结参数
在实现 `run_gradient_clipping(parameters, max_l2_norm)` 时，必须注意两点：
1. **跳过 `p.grad is None`**：如 `test_gradient_clipping` 中专门设置 `t1[-1].requires_grad_(False)`，未计算梯度的参数 `p.grad` 为 `None`，直接访问 `.grad.data` 会抛出 `AttributeError`。
2. **先算总 $\ell_2$ 范数再统一缩放（禁止逐个张量独立裁剪）**：

```python
grads = [p.grad for p in parameters if p.grad is not None]
if not grads:
    return
total_norm = torch.sqrt(sum((g.detach().float() ** 2).sum() for g in grads))
if total_norm > max_l2_norm:
    scale = max_l2_norm / (total_norm + 1e-6)
    for g in grads:
        g.detach().mul_(scale)
```

   若错误地对每个参数张量分别做裁剪，会破坏全局梯度方向，导致优化轨迹偏离真实负梯度。

{% enddetails %}
