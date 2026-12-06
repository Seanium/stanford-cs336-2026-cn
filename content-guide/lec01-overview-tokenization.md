本精学指南围绕 Stanford CS336 第一讲（`lecture_01.py`）的全局技术脉络与核心系统工程问题展开。全课程的总纲领可凝练为一个资源效率方程：

$$
\text{Accuracy} = \text{Efficiency} \times \text{Resources}
$$

无论是课程后续的 GPU 核函数融合、3D 并行、缩放定律还是数据去重，最终都服务于**在固定算力与数据预算下最大化模型每单位 FLOP 的信息压缩与建模能力**。而整个系统栈的第一道关口正是**文本分词（Tokenization）**——它直接决定了 Transformer 看到的序列长度 $S$、词表参数量 $V d_{\text{model}}$ 以及硬件算力分配密度。

---

## 一、全课程系统栈地图与效率主线

CS336 的五大模块并非孤立知识点，而是围绕硬件瓶颈串联的闭环工程栈：

1. **序列离散化与表示层（Basics · A1）**：通过 Byte-level BPE 将变长字节流压缩为高密度 Token 序列，直接降低后续 Transformer 的序列长度 $S$。
2. **计算与显存引擎层（Systems · A2）**：理解 HBM 带宽壁垒（如 B200 的 8 TB/s vs 2.25 PFLOP/s BF16 算力）、通过 Triton 核函数融合减少 HBM 往返，并在多机集群上使用 ZeRO / TP / PP 切分状态。
3. **跨尺度可预测性（Scaling Laws · A3）**：用小规模算力拟合 IsoFLOP 曲线（$C = 6ND$，$D \approx 20N$）与 $\mu\text{P}$ 超参迁移规律，避免在百亿参数尺度盲目试错。
4. **数据信号信噪比（Data · A4）**：通过 HTML 抽取、质量分类器、MinHash LSH 去重与 RegMix 配比，防止梯度更新被冗余与低质字节污染。
5. **弱监督能力塑形（Alignment · A5）**：利用验证器（Verifiers）或偏好对执行 DPO / GRPO，并处理异步推理 Rollout 与策略在轨性（on-policyness）的系统权衡。

![不同模型规模下 Attention 与 MLP 的 FLOPs 占比随尺度迁移](/assets/images/roller-flops.png)

![GPU 计算核心（SMs）与高带宽显存（HBM）的数据搬运瓶颈](/assets/images/compute-memory.png)

<div class="callout" markdown="1">
**系统工程视角 · 为什么 Tokenizer 是算力与显存的第一级倍增器？**

对于序列长度为 $S$、隐藏维度为 $d$、层数为 $L$ 的标准 Transformer：
- **MLP 与投影层 FLOPs** 随 $S$ 线性增长（$O(L S d^2)$）；
- **自注意力矩阵乘法 $QK^\top$ 与 $PV$ 的 FLOPs** 随 $S^2$ 二次方增长（$O(L S^2 d)$）；
- **推理解码期 KV Cache 显存占用** 随 $S$ 线性增长，并在长上下文下迅速主导 Decode 阶段的 HBM 读取延迟（参见 [Lecture 10 推理剖析](../lec10-inference/)）。

若分词器压缩率 $\rho$（Bytes/Token）从 $1.0$ 提升到 $4.0$，等价于序列长度压缩为 $S' = S / 4$：Attention FLOPs 直接骤降为原来的 $(1/4)^2 = \mathbf{1/16}$，推理 KV Cache 与激活显存同步缩减为 **$\mathbf{1/4}$**。
</div>

---

## 二、信息论与编码基础：UTF-8 字节表示解剖

在讨论任何分词算法之前，必须先厘清字符在内存中的底层二进制格式。`ByteTokenizer` 与现代 Byte-level BPE 均建立在 **UTF-8**（变长 1～4 字节无前缀编码）之上，其位级布局如下：

| 码点范围（Unicode Code Point） | 字节数 | 字节 1（高字节） | 字节 2 | 字节 3 | 字节 4（低字节） | 典型字符示例 |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `U+0000` – `U+007F` | 1 | `0xxxxxxx` | — | — | — | `'a'` $\to$ `0x61` (`97`) |
| `U+0080` – `U+07FF` | 2 | `110xxxxx` | `10xxxxxx` | — | — | `'é'` $\to$ `0xC3 0xA9` |
| `U+0800` – `U+FFFF` | 3 | `1110xxxx` | `10xxxxxx` | `10xxxxxx` | — | `'你'` $\to$ `0xE4 0xBD 0xA0` |
| `U+10000` – `U+10FFFF` | 4 | `11110xxx` | `10xxxxxx` | `10xxxxxx` | `10xxxxxx` | `'🌍'` $\to$ `0xF0 0x9F 0x8C 0x8D` |

这一二进制设计带来三个关键工程性质：
1. **无前缀性与自同步（Self-synchronizing）**：首字节前导 `1` 的个数精确指示该字符总字节长度（`0` 表示 1 字节，`110` 表示 2 字节，`1110` 表示 3 字节，`11110` 表示 4 字节），所有后续字节均固定以 `10xxxxxx` 开头。因此解码扫描器在字节流中绝不会将后续字节误判为新字符起始位。
2. **256 元闭集无 OOV 覆盖**：只要初始词表完整包含 `0x00`～`0xFF` 共 256 个单字节，任何合法 Unicode 文本（甚至任意二进制文件）都能 100% 无损映射为整数序列，彻底消除 `<UNK>`。
3. **跨字符/半字符切片风险**：由于 BPE 合并操作直接在**字节序列**上统计共现频次，某个高频 UTF-8 续字节（例如中文常用 UTF-8 字节片段）可能单独成为一个 token。此时若对单个 token ID 调用 `.decode("utf-8")` 会抛出 `UnicodeDecodeError`，必须先拼接整个 token 序列的 `bytes` 再统一 UTF-8 解码（或在可视化词表时使用 `errors="replace"`）。

---

## 三、序列长度、算力膨胀与词表显存权衡

![原始文本切分与 Token ID 映射示意图](/assets/images/tokenized-example.png)

下面构建从原始字节流到模型 Embedding 与 LM Head 硬件资源占用的完整端到端视图：

```text
原始文本: "Hello, 🌍! 你好!"  (UTF-8 编码共 19 Bytes)
  │
  ├─► ByteTokenizer (V = 256, 压缩率 ρ = 1.0 B/tok)
  │     └─► 19 tokens: [72, 101, 108, ..., 240, 159, 140, 141, ...]
  │         • Embedding 参数 (tied): 256 × d_model
  │         • 注意力复杂度因子: S^2 = 19^2 = 361
  │
  └─► Byte-level BPE (如 o200k_base, V = 200,019, 压缩率 ρ ≈ 3.5~4.5 B/tok)
        ├─► 正则预分词 PAT: ["Hello", ",", " 🌍", "!", " 你好", "!"]
        ├─► 子词查表合并:   6~7 tokens (序列缩减 ~3x~4x)
        └─► 硬件资源足迹 (设模型隐藏维 d_model = 4096, 未绑定权重 Untied):
              • Input Embedding 表: V × d_model × 2B (BF16) = 200,019 × 4096 × 2B ≈ 1.64 GB
              • LM Head 输出投影:   V × d_model × 2B (BF16) = 200,019 × 4096 × 2B ≈ 1.64 GB
              • AdamW 优化器+梯度:  2 × V × d_model × 14B (FP32 m,v,master + BF16 grad) ≈ 22.9 GB!
```

### 词表大小 $V$ 的双向工程博弈

在实际架构选型中，增大词表 $V$ 并非“免费午餐”，它构成了一组经典的显存-算力-泛化权衡：

$$
\text{Params}_{\text{vocab}} = \begin{cases} V \cdot d_{\text{model}}, & \text{Tied Embeddings（输入输出共享权重）} \\ 2 \cdot V \cdot d_{\text{model}}, & \text{Untied Embeddings（现代大模型主流）} \end{cases}
$$

与此同时，每步训练的前向/反向在 LM Head 与 Cross-Entropy Softmax 上消耗的 FLOPs 为：

$$
\text{FLOPs}_{\text{lm\_head}} \approx 6 \cdot B \cdot S \cdot V \cdot d_{\text{model}}
$$

其中 $B$ 为全局批大小（batch size），$S$ 为序列长度。增大 $V$ 的收益与代价如下：
- **正向收益**：英文典型压缩率从早期 `gpt2`（$V = 50{,}257$，$\rho \approx 3.8\text{ B/tok}$）推进到 `o200k_base`（$V = 200{,}019$，$\rho \approx 4.4\text{ B/tok}$），同时大幅改善中文、日文、代码等非英文语料的压缩率（多语言 token 膨胀率下降 $2\times$ 以上），进而压缩 Transformer 主干的 $O(S^2)$ 注意力 FLOPs 与 KV Cache 显存。
- **负向代价**：
  1. **小模型参数占比失衡**：当模型较小（如 $d_{\text{model}} = 768$，$12$ 层非词表参数约 $85\text{M}$）时，若采用 $V = 200{,}000$ 且 Untied，仅词表与 LM Head 就占去 $2 \times 200{,}000 \times 768 \approx 307\text{M}$ 参数，成为绝对显存与算力大户。
  2. **长尾词元稀疏更新**：随着 $V$ 增大，低频长尾子词在有限训练语料中出现的梯度更新次数急剧下降，导致嵌入空间出现“欠训练空洞”。

| 代表模型 / 分词器 | 词表大小 $V$ | 预分词风格 / 关键特征 |
| :--- | :---: | :--- |
| **GPT-2** (`r50k_base`) | `50,257` | Byte-level BPE，经典 `GPT2_PAT`，连续空格按单空格切分（对 Python 缩进极不友好） |
| **GPT-4** (`cl100k_base`) | `100,277` | 改进版正则（区分大小写缩写、限制数字最多 3 位一组、合并连续空格以优化代码压缩） |
| **Llama 3** | `128,256` | 基于 `tiktoken` 架构，扩展多语言与代码词元，相较 Llama 2 (`32,000`) 压缩率大幅提升 |
| **Qwen 2.5 / Qwen 3** | `151,936` | 强化中文、多语言与代码词元，数字拆分为单数字（0-9）以增强算术对齐 |
| **GPT-4o / GPT-5** (`o200k_base`) | `200,019` | 进一步扩大至 20 万词表，显著缩短非拉丁语系文本的上下文 Token 消耗 |

---

## 四、BPE 算法核心与交互式逐轮合并实验室

下面通过交互模拟器亲手步进观察 BPE 的训练过程。模拟器以经典子词教学语料 `low_lower_newest_widest_lowest` 的字节序列为初始状态，每点击一次**“下一步合并”**，算法统计当前序列中频次最高的相邻 Token 对并将其折叠为新词元，同时实时计算序列长度与字节压缩比（$\text{Bytes/Token}$）：

<div data-widget="cs336-bpe-lab"></div>

### 正则预分词（Pre-tokenization）的数学必要性

如果在未切分的原始整段语料上直接跑纯粹的全局 BPE，高频词会吸收其后跟随的各种标点，导致词表中充斥大量高度冗余的变体：例如 `"dog"`、`"dog."`、`"dog,"`、`"dog!"`、`"dog?"` 会分别占据 5 个独立 Token ID，既浪费宝贵的词表配额，又割裂了模型对词根语义的共享。

为此，GPT-2 引入了基于 Unicode 属性类的正则表达式 `GPT2_PAT` 作为预分词屏障（在 `regex` 库中支持 `\p{L}` 字母与 `\p{N}` 数字类别）：

```python
GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

逐分支拆解其工程意图：
1. `'(?:[sdmt]|ll|ve|re)`：匹配英文常见缩写后缀（`'s`, `'d`, `'m`, `'t`, `'ll`, `'ve`, `'re`），确保它们与前面的词根分离。
2. ` ?\p{L}+`：可选的单个前导空格 + 连续 Unicode 字母（把词首空格与词绑定，使 `" world"` 成为单个独立 chunk）。
3. ` ?\p{N}+`：可选的单个前导空格 + 连续数字序列（现代分词器如 `cl100k_base` 进一步改为 `\p{N}{1,3}` 限制每次最多 3 位，Llama 3 / Qwen 甚至拆分为单个数字）。
4. ` ?[^\s\p{L}\p{N}]+`：可选的单个前导空格 + 连续标点符号。
5. `\s+(?!\S)|\s+`：精妙的**负向前瞻（negative lookahead）**。当遇到多个连续空格（如 `"hello   world"` 中的三个空格）时，`\s+(?!\S)` 匹配前面两个空格（因为它们后面不是非空白字符），而将紧贴 `"world"` 的最后一个空格留给 ` ?\p{L}+` 分支匹配成 `" world"`！这就保证了单词 `" world"` 无论前面有 1 个还是 4 个空格，都能稳定复用相同的词根 Token。

<div class="callout" markdown="1">
**确定性工程细节 · 平局打破规则（Tie-breaking）**

在 BPE 训练的某一步中，若多个不同的相邻字节对 `(a1, b1)` 与 `(a2, b2)` 出现频次完全相等，直接调用 Python `max(counts, key=counts.get)` 的结果依赖字典插入顺序或键的哈希顺序（虽然同构输入下有序，但不同字节片段枚举顺序可能不同）。在 CS336 Assignment 1 中，官方规范要求使用**按字节序列字典序取最大（lexicographically greater pair of `bytes` tuples）**作为确定性平局打破规则：

```python
best_pair = max(pair_counts.keys(), key=lambda p: (pair_counts[p], vocab[p[0]], vocab[p[1]]))
```

注意比较的是 `(vocab[p[0]], vocab[p[1]])`（即原始 `bytes` 元组的字典序），而非整型 ID `p`，从而保证分词器训练在不同实现下产生字节级完全一致的合并表。
</div>

---

## 五、生产级分词器的四大边界陷阱（Edge Cases）

看似简单的字符串映射，在预训练与推理生产环境中会引发一系列隐蔽的系统级 Bug：

1. **提示词尾部空格陷阱（Trailing Whitespace Bug）**：
   因为主流 BPE 将前导空格合并在单词内部（如 `" world"` 为 1 个 token，而 `"world"` 单独存在时是另一个 token），若用户在 Prompt 末尾多敲了一个空格（`"Once upon a "`），分词器被迫将尾部孤立空格单独编码为 `" "` token，紧接着下一个生成的词只能以无前导空格的词表分布（即句首词分布）来预测，这在训练语料中极其罕见，往往导致模型补全质量骤降或输出乱码。
2. **数字切分与算术位值错位**：
   如果 BPE 从左向右贪心或按 3 位切分数字，`"1234"` 被切为 `["123", "4"]`，而 `"12345"` 被切为 `["123", "45"]`——模型无法直接从 Token 边界对齐个位、十位与百位，迫使模型必须在内部注意力层耗费额外容量执行十进制移位。因此 Llama 3 采用最大 3 位切分，而 DeepSeek / Qwen / Gemma 等更直接采用**单数字（1-digit）分词**，彻底对齐算术位值。
3. **代码缩进碎片化（GPT-2 vs GPT-4）**：
   `GPT2_PAT` 中的 `\s+(?!\S)` 对连续空格没有形成长跨度 merge，导致 Python 的 4 空格或 8 空格缩进被切分成大量单空格 token，严重浪费上下文长度。`cl100k_base` 及后续现代词表通过允许纯空白块（如 `"    "`、`"        "`）参与 BPE 合并，使典型 Python 代码的 Token 消耗减少约 30%～40%。
4. **“幽灵词元 / 故障词元”（Glitch Tokens / SolidGoldMagikarp）**：
   如果用于训练 BPE 分词器的语料（例如包含大量 Reddit 用户名或特定日志）与最终用于预训练大语言模型的主语料不一致（主语料清洗掉了这些文本），某些已进入词表 $V$ 的 Token ID（如著名的 `SolidGoldMagikarp`）在数万亿 Token 的预训练阶段**从未出现过**。其对应的输入 Embedding 与 LM Head 行向量始终停留在随机初始化状态，一旦在推理时被用户提示触发，就会导致模型激活值异常并输出完全失控的胡言乱语。

---

## 六、Assignment 1 高性能 BPE 算法设计剖析

`lecture_01.py` 中的 `train_bpe` 每执行一轮合并都需要全量扫描整个语料列表 `indices`，若语料字节数为 $N$、合并次数为 $M$（如 $V=32{,}000$ 时 $M \approx 31{,}744$），总时间复杂度高达 **$O(M \cdot N)$**。在 OpenWebText（数十 GB）甚至 TinyStories（约 2GB）上，这需要运行数天乃至数周。

要将 Assignment 1 的 BPE 训练压缩到**分钟甚至秒级**，必须联合运用三项系统级数据结构优化：

1. **预分词聚合去重（Pre-token Frequency Table）**：
   利用 `GPT2_PAT` 并行（`multiprocessing` 按 `<|endoftext|>` 特殊符边界切分文件块）将语料拆分为词片段（pre-tokens），统计每个唯一字节元组出现的频次：`word_freqs: dict[tuple[int, ...], int]`。文本中虽有数亿字节，但去重后的唯一 pre-token 数量 $U$ 通常只有几十万级别。后续所有 BPE 合并只在唯一 pre-token 字典上操作，每轮操作数据量瞬间缩小几个数量级！
2. **倒排索引 + 增量更新（Inverted Index + Incremental Delta）**：
   每轮合并选出最高频对 `(a, b) -> new_id` 时，全语料中只有**实际包含相邻对 `(a, b)` 的极少数 pre-token** 会发生变化。维护一个倒排索引 `pair_to_words[pair] -> set[word_id]`：
   - 合并发生时，仅取出包含 `(a, b)` 的受影响词元集合；
   - 将该词元在合并前的旧相邻对计数减去 `freq[word_id]`，替换为 `new_id` 后将新产生的相邻对计数加上 `freq[word_id]`，同步更新 `pair_to_words`。
3. **惰性最大堆（Lazy Max-Heap）提取全局最优对**：
   在 Python `heapq` 中维护待选词对，但 Python 默认是最小堆且无法直接 $O(1)$ 修改堆中元素权重。工程上的标准解法是**惰性删除最大堆（Lazy Deletion）**：计数更新时直接将新 `(neg_count, tie_breaker, pair)` 压入堆；弹出堆顶时校验该 `pair` 在堆中的记录频次是否等于当前全局真实计数 `pair_counts[pair]`——若不等（说明是过期脏条目），直接丢弃并继续弹出，直至命中最新有效条目。

借助“**并行预分词词频聚合 + 倒排索引增量更新 + 惰性最大堆**”，`train_bpe` 的整体复杂度从 $O(M \cdot N)$ 降至 **$O(N + M \log U)$**，与原生单线程循环相比提速可达数百倍。

<div class="callout" markdown="1">
**衔接下讲 · 从 Token 序列到 6ND 算力与显存账本**

一旦 Tokenizer 将原始文本压缩为整数序列 $[t_1, t_2, \dots, t_S]$，下一步就是将这些整数送入 Transformer 的 Embedding 查找表与计算图。在下一讲（[Lecture 2: PyTorch 原语与资源核算](../lec02-pytorch-accounting/)）中，我们将用精密算力与显存账本定量回答：为什么模型训练总算力约等于 $6 N D$，以及为何现代大模型对激活重计算与优化器显存如此敏感。
</div>

---

## 七、深度推导与自测思考题

{% details 思考题 1：纯字节模型 vs BPE 模型的 Transformer 算力与 KV Cache 定量对比 %}
**题目**：假设某模型隐藏维 $d_{\text{model}} = 4096$，层数 $L = 32$，采用 GQA（$n_{\text{kv}} = 8$，$d_{\text{head}} = 128$），输入原始文档长度为 $B_{\text{raw}} = 16{,}384\text{ bytes}$。对比以下两种方案在单条序列推理（Prefill 阶段 FLOPs 与完整上下文 KV Cache BF16 显存）上的精确开销差异：
- 方案 A：`ByteTokenizer`（压缩率 $\rho_A = 1.0\text{ B/tok}$）
- 方案 B：现代 BPE 分词器（压缩率 $\rho_B = 4.0\text{ B/tok}$）

（提示：忽略词表投影层的 $V$ 差异，仅聚焦 Transformer 主干每层 Attention 矩阵乘 $QK^\top$ 与 $PV$ 的 FLOPs：$4 L S^2 d_{\text{model}}$，以及全层 KV Cache 显存。）

**解答**：
1. **序列长度计算**：
   - 方案 A：$S_A = 16{,}384 / 1.0 = 16{,}384\text{ tokens}$
   - 方案 B：$S_B = 16{,}384 / 4.0 = 4{,}096\text{ tokens}$

2. **Attention 二次方算力对比（仅计 $QK^\top$ 与 $PV$）**：
   - 每个注意力矩阵乘（$S \times d_{\text{head}}$ 乘以 $d_{\text{head}} \times S$）含 $2 S^2 d_{\text{head}}$ 次浮点运算，跨所有 $n_h$ 个头（$n_h d_{\text{head}} = d_{\text{model}}$）与 $QK^\top, PV$ 两次乘法，单层为 $4 S^2 d_{\text{model}}$，全网 $L$ 层共 $4 L S^2 d_{\text{model}}$。
   - 方案 A：
     $$\text{FLOPs}_{\text{attn}, A} = 4 \times 32 \times (16{,}384)^2 \times 4096 \approx 1.407 \times 10^{14}\text{ FLOPs } (140.7\text{ TFLOPs})$$
   - 方案 B：
     $$\text{FLOPs}_{\text{attn}, B} = 4 \times 32 \times (4{,}096)^2 \times 4096 \approx 8.796 \times 10^{12}\text{ FLOPs } (8.80\text{ TFLOPs})$$
   - **结论**：Attention 二次方计算开销相差 $(16384 / 4096)^2 = \mathbf{16\times}$！如果再计入 MLP 与 $Q/K/V/O$ 线性投影层（与 $S$ 成正比），整体 Prefill 算力也至少节省 $4\times$ 以上。

3. **KV Cache 显存占用对比（BF16 = 2 Bytes/elem）**：
   - 单 Token 全层 KV Cache 字节数：
     $$\text{KV}_{\text{per\_tok}} = 2 \text{ (K\&V)} \times L \times n_{\text{kv}} \times d_{\text{head}} \times 2\text{ B} = 2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ B} = 128\text{ KiB/token}$$
   - 方案 A：$16{,}384 \times 128\text{ KiB} = \mathbf{2{,}048\text{ MiB} = 2.0\text{ GiB}}$（单条序列！）
   - 方案 B：$4{,}096 \times 128\text{ KiB} = \mathbf{512\text{ MiB} = 0.5\text{ GiB}}$。
   - 若部署时并发 Batch Size = 64，方案 A 仅 KV Cache 就需 $128\text{ GiB}$（单卡 H100 80GB 直接 OOM），而方案 B 仅需 $32\text{ GiB}$。
{% enddetails %}

{% details 思考题 2：为什么 `BPETokenizer.encode()` 不能像 `lecture_01.py` 那样按字典序逐条遍历全词表 `merges`？如何正确且快速地编码？ %}
**题目**：观察 `lecture_01.py` 第 554–559 行的 `BPETokenizer.encode()`：
```python
for pair, new_index in self.params.merges.items():
    indices = merge(indices, pair, new_index)
```
假设词表大小 $V = 100{,}000$，而待编码文本只有 20 个字节 `"Hello, world!"`。
1. 上述实现的时间复杂度是多少？为什么在实际生产中完全不可行？
2. 如果一段长文本同时出现了多个可以合并的候选对，正确的合并优先级由什么决定？如何写出 $O(N \log N)$ 或更优的 `encode` 逻辑？

**解答**：
1. **复杂度与瓶颈**：
   - `self.params.merges` 包含 $M = V - 256 \approx 100{,}000$ 条合并规则。哪怕输入只有 20 个字节，`for` 循环也会强行遍历全部分词表规则并扫描序列 10 万次！对于长度为 $N$ 的输入，复杂度为 $O(M \cdot N)$——编码一条普通推理请求可能耗时数秒，彻底堵死在线服务。
2. **正确优先级与高效实现**：
   - **合并优先级原则**：BPE 编码必须严格按照训练阶段生成合并规则的先后顺序（即 `merges` 中 `new_index` 最小、越早学到的规则优先级越高）执行合并，而非按文本从左到右贪心匹配最长的词元。
   - **快速实现路径**：
     1. 先用 `GPT2_PAT` 将长文本切分为独立 pre-token，并添加一层 LRU 缓存（常见的重复英文单词如 `" the"` 直接 $O(1)$ 查缓存返回）；
     2. 对未命中缓存的较短 pre-token（通常只有数个至十几个字节），设当前索引序列长度为 $k$，无需遍历词表：每轮只需枚举当前序列中实际存在的至多 $k - 1$ 个相邻对 `(indices[i], indices[i+1])`，从 `self.params.merges` 哈希表中查询其合并优先级（`new_index`），选出 `new_index` 最小的那一对执行合并，直到序列中没有任何相邻对存在于 `merges` 中为止。复杂度仅与当前 pre-token 长度 $k$ 有关（$O(k^2)$，$k$ 极小），完全独立于词表总量 $M$！对于超长连续块（如上万个相同字符），则可进一步使用链表 + 最小堆实现 $O(k \log k)$ 合并。
{% enddetails %}

{% details 思考题 3：手工追踪 BPE 合并与平局打破规则（含 UTF-8 多字节输入） %}
**题目**：给定一个小语料 `"low lower newest"`，先经预分词按空格拆分为 3 个独立子串（且假设允许前导空格附着）：
- 片段 1：`"low"`（频次 1）
- 片段 2：`" lower"`（频次 1）
- 片段 3：`" newest"`（频次 1）

假设初始词表为 256 个单字节（`0..255`），`new_index` 从 `256` 开始分配，平局时按 `(vocab[a], vocab[b])` 字典序较大者优先合并。请手动推导前 3 步合并结果与最终序列化 Token 序列。

**解答**：
1. **初始字节序列（用字符简写对应 ASCII 字节）**：
   - 片段 1：`[l, o, w]`
   - 片段 2：`[' ', l, o, w, e, r]`
   - 片段 3：`[' ', n, e, w, e, s, t]`

2. **第 1 步（`new_index = 256`）**：
   - 统计跨所有片段内部相邻字节对频次（注意：**禁止跨越片段边界统计**，因此不存在 `(w, ' ')` 或 `(r, ' ')`）：
     - `(l, o)`: 2（片段1、片段2）
     - `(o, w)`: 2（片段1、片段2）
     - `(w, e)`: 2（片段2、片段3）
     - `(' ', l)`: 1, `(e, r)`: 1, `(' ', n)`: 1, `(n, e)`: 1, `(e, w)`: 1, `(e, s)`: 1, `(s, t)`: 1
   - 最高频平局（频次均为 2）：`(l, o)`, `(o, w)`, `(w, e)`。
   - 按字节字典序比较：`'w' (119) > 'o' (111) > 'l' (108)`，故 **`(w, e)` 胜出**！
   - 分配 `256 -> b"we"`，更新片段：
     - 片段 1：`[l, o, w]`
     - 片段 2：`[' ', l, o, 256, r]`
     - 片段 3：`[' ', n, e, 256, s, t]`

3. **第 2 步（`new_index = 257`）**：
   - 此时 `(o, w)` 计数因片段 2 中的 `w` 被吸收进 `256` 而降为 1（仅剩片段 1）；而 `(l, o)` 计数仍为 2（片段 1 与片段 2），唯一最高频！
   - 分配 `257 -> b"lo"`，更新片段：
     - 片段 1：`[257, w]`
     - 片段 2：`[' ', 257, 256, r]`
     - 片段 3：`[' ', n, e, 256, s, t]`

4. **第 3 步（`new_index = 258`）**：
   - 当前所有相邻对频次均为 1：`[(257, w), (' ', 257), (257, 256), (256, r), (' ', n), (n, e), (e, 256), (256, s), (s, t)]`。
   - 比较字节元组 `(vocab[a], vocab[b])` 字典序：
     - `(257, w)` $\to$ `(b"lo", b"w")`
     - `(n, e)` $\to$ `(b"n", b"e")` —— 注意第一个元素 `b"n"` (`0x6E`) 大于 `b"lo"` (`0x6C...`)、`b"we"` (`0x77`！等一下，检查 `256`!)
     - 检查第一个元素最大者：`b"we"` 首字节为 `'w'` (`0x77 = 119`)，大于 `'n'` (`0x6E = 110`)！拥有 `b"we"` 作为左元素的对有两个：`(256, r) -> (b"we", b"r")` 与 `(256, s) -> (b"we", b"s")`。
     - 比较第二个元素：`b"s" > b"r"`，故 **`(256, s)` 胜出**！
   - 分配 `258 -> b"wes"`，更新片段 3 为 `[' ', n, e, 258, t]`。
   - **关键启发**：一步合并 `(w, e)` 直接改变了 `(o, w)` 的相邻统计，这正是高效实现中必须使用**增量更新 + 倒排索引**实时扣减旧 pair 计数、增加新 pair 计数的根本原因！
{% enddetails %}
