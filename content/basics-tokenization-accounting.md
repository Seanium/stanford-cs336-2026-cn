---
title: L1–L2：课程全景、BPE 分词与 PyTorch 资源核算
---

本讲整合 Stanford CS336（Spring 2026）第 1 讲（课程导论与分词器）与第 2 讲（PyTorch 基础与资源核算）的完整内容。全课围绕一个核心工程命题展开：**在给定的算力（Compute）、显存（Memory）、通信带宽（Communication Bandwidth）与数据（Data）预算下，如何从零构建并训练出性能最优的大语言模型（LLM）？**

---

## 一、课程哲学与 2026 年大语言模型全景（Lecture 1）

### 1.1 为什么必须“从零构建”？

过去十年间，AI 研究者与底层建模技术栈之间的抽象层不断抬升：

- **2016 年**：研究者从零编写网络结构并训练自己的模型。
- **2018 年**：研究者下载预训练检查点（如 BERT）并在下游任务上微调（Fine-tuning）。
- **今天**：大量工作直接调用闭源 API（GPT / Claude / Gemini）进行提示工程（Prompting）或编排智能体工作流。

抽象层的提高虽然提升了应用研发效率，但与操作系统或编程语言不同，**大语言模型的抽象是严重渗漏的（Leaky Abstractions）**——分词策略决定算术与多语言能力上限，底层显存与通信拓扑制约架构设计，数据过滤与配比直接决定缩放规律的斜率。想要推进基础研究，就必须具备拆解整套技术栈的能力。因此 CS336 的核心哲学是：**以构建促理解（Understanding via Building）**。

然而，现代前沿模型已经高度工业化：

- **训练成本高昂**：2023 年 GPT-4 的训练成本据估算达到 1 亿美元量级；2025 年 xAI 为训练 Grok 建设了包含 23 万张 GPU 的超大规模集群。
- **技术细节封闭**：以 GPT-4 技术报告为代表，商业前沿模型通常不再公开架构规模、硬件配置、数据集构造或训练方法。

![GPT-4 技术报告中关于“不再公开架构、规模、硬件与训练细节”的原文声明](/assets/images/gpt4-no-details.png)

高校和个人研究者无法直接复现千亿至万亿参数级训练，但小模型（$<1\text{B}$ 参数）上的局部经验未必能直接外推至前沿规模。讲义中给出两个经典反例：

1. **算力分布随规模迁移**：随着模型维度与层数增大，注意力机制（Attention）与前馈网络（MLP）的 FLOPs 占比会发生显著变化；在小模型上占主导的算子未必是百亿模型上的主要瓶颈。
2. **能力涌现（Emergence）**：部分推理与多步任务准确率在小规模模型上接近随机，只有跨越临界算力规模后才迅速抬升。

![不同参数规模下 Attention 与 MLP 占总计算量（FLOPs）比例的演化趋势](/assets/images/roller-flops.png)

![随着训练计算量增加，大语言模型在多种基准任务上出现的涌现现象](/assets/images/wei-emergence-plot.png)

因此，CS336 将知识明确划分为三类：

| 知识类型 | 含义与示例 | 跨规模可迁移性 |
| --- | --- | --- |
| **机制（Mechanics）** | 系统与算法的精确运作方式（Transformer 前反向、Triton 核函数、张量并行、AdamW 更新） | **强迁移** |
| **工程思维（Mindset）** | 压榨硬件利用率、坚持做资源核算、用缩放定律而非拍脑袋做超参决策 | **强迁移** |
| **直觉（Intuitions）** | 具体的数据配比、激活函数、架构细节在目标规模下哪一种更优 | **仅部分迁移** |

许多重要建模决策在当下仍缺乏完备的理论证明，更多来自系统化消融实验。讲义特意引用了 Noam Shazeer 提出 SwiGLU 论文中的名言：“我们无法解释为何这些架构有效，姑且归因于某种神秘的恩赐（divine benevolence）。”

![Noam Shazeer 在 GLU Variants 论文中关于 SwiGLU 有效性解释的经典原文节选](/assets/images/divine-benevolence.png)

### 1.2 苦涩的教训（The Bitter Lesson）与效率视角

对 Rich Sutton《The Bitter Lesson》常见的**误读**是“只要堆算力就行，算法不重要”；而**正确的理解**是：**能够随算力良性缩放的算法（Algorithms that scale）才真正重要**。模型最终精度满足核心关系：

$$\text{Accuracy} = \text{Efficiency} \times \text{Resources}$$

规模越大，效率的杠杆效应越惊人——在数亿美元的训练预算下，任何低效设计都会造成巨额浪费。历史研究表明，2012 至 2019 年间仅靠算法进步就在 ImageNet 上带来了 **44 倍的算力效率提升**。CS336 整门课程的所有模块都统一在“固定计算与数据预算下最大化效率”的视角下：

- **系统（Systems）**：直接压榨硬件算力与带宽利用率。
- **分词（Tokenization）**：直接建模原始字节虽优雅，但在现有 Transformer 架构下序列过长、算力开销过大。
- **架构（Architecture）**：GQA、MLA、滑动窗口注意力、MoE 等演进大多为了降低显存占用（尤其是 KV Cache）或减少激活 FLOPs。
- **数据过滤（Data Filtering）**：避免把昂贵的梯度更新浪费在低质或重复语料上。
- **缩放定律（Scaling Laws）**：用小规模低成本实验预测大模型的最优超参数与最终损失。

### 1.3 语言模型的演进脉络与 2026 开源生态

课程梳理了从信息论到 2026 年自主智能体（Autonomous Agents）的完整谱系：

1. **前神经网络时代（2010 年前）**：Shannon（1950）用语言模型测度英语信息熵；Brants et al.（2007）的大规模 $N$-gram 语言模型用于机器翻译与语音识别。
2. **神经网络基础构件（2010 年代）**：LSTM（1997）、Bengio 神经语言模型（2003）、Seq2Seq（2014）、Adam（2014）、Bahdanau 注意力（2015）、Transformer（2017）、MoE（2017）以及 GPipe / ZeRO / Megatron-LM 等分布式并行范式。
3. **早期基础模型（2010 年代末）**：ELMo（LSTM 预训练+微调）、BERT（双向 Transformer）、Google T5 11B（将一切 NLP 任务统一为 Text-to-Text）。
4. **全面拥抱缩放（Scaling Era）**：GPT-2（1.5B，首次展现零样本能力）→ Kaplan Scaling Laws（2020，确立缩放可预测性）→ GPT-3（175B，上下文学习 In-Context Learning）→ PaLM（540B，参数巨大但数据训练不足 Undertrained）→ DeepMind Chinchilla（70B，提出算力最优缩放定律）。
5. **开源与开放权重浪潮（至 2026 Spring）**：
   - **早期复现尝试**：EleutherAI（The Pile 与 GPT-J）、Meta OPT-175B（遭遇大量硬件故障）、BigScience BLOOM-176B。
   - **高水平开放权重模型（Open-Weight：权重 + 技术报告）**：Meta Llama 1/2/3、Mistral / Mixtral、DeepSeek（67B / V2 / V3 / R1 / V3.2）、Alibaba Qwen（2.5 / 3）、Moonshot Kimi（1.5 / K2.5）、Z.ai GLM（4.5 / 5）、MiniMax M2.5、Xiaomi MiMo V2——其能力已逼近闭源前沿模型。
   - **全栈开源模型（Open-Source：权重 + 论文 + 代码 + 数据）**：AI2 OLMo 1/2/3、NVIDIA Nemotron 15B / 3、Stanford Marin 8B / 32B（开放研发过程）。

与此同时，语言模型的交互范式也经历了四代跃迁：**2018（BERT）用于微调 → 2020（GPT-3）用于提示 → 2022（ChatGPT）用于对话 → 2026（Agents）用于自主规划与工具调用**。虽然底层构件（注意力、核函数、优化器）未变，但系统规格发生剧变——超长上下文与高吞吐低延迟推理变得前所未有地关键。

### 1.4 课程五大支柱与五大工程作业

CS336 Spring 2026 围绕五大支柱组织教学，并配套 5 个无脚手架（仅提供单元测试与 `adapters.py` 接口）的高强度作业：

| 支柱模块 | 核心技术内容 | 对应作业（Spring 2026） |
| --- | --- | --- |
| **1. Basics（基础）** | Byte-level BPE 分词、Transformer 架构（RMSNorm/SwiGLU/RoPE/GQA/MLA/SSM/MoE）、交叉熵、AdamW/SOAP/Muon、初始化与调度 | **Assignment 1**：从零实现 BPE、Transformer、AdamW 与训练循环，在 TinyStories & OpenWebText 训练并参与 **B200 45 分钟困惑度榜单** |
| **2. Systems（系统）** | 资源核算、Roofline 分析、Nsight Profiling、CUDA/Triton 算子融合与 Tiling（FlashAttention）、DP/TP/PP/SP/EP 并行、Prefill/Decode 推理优化 | **Assignment 2**：用 Triton 手写融合 RMSNorm / FlashAttention 核函数、实现 DDP 与优化器状态切分并做 Profiling |
| **3. Scaling Laws（缩放定律）** | Scaling Recipe（$\text{FLOPs} \to \text{超参}$）、$\mu\text{P}$ 超参迁移、Chinchilla IsoFLOP 拟合（$D \approx 20N$）、推理最优权衡 | **Assignment 3**：在给定 FLOPs 预算下调用训练 API 采样、拟合缩放定律并外推目标规模最优超参与 Loss 预测 |
| **4. Data（数据工程）** | 内部/外部评测（Perplexity、GPQA、HLE、SWE-Bench、Terminal-Bench）、HTML/PDF 抽取、质量与有害内容过滤、Bloom Filter/MinHash 去重、RegMix/OLMix 配比、合成重写 | **Assignment 4**：从 Common Crawl 原始 HTML 清洗、训练质量/有害性分类器、实现 MinHash 去重并在固定 Token 预算下最小化困惑度 |
| **5. Alignment（对齐与后训练）** | 弱监督（评判比生成更容易）、Generate-Score-Update 闭环、PPO / DPO / GRPO、异步 Rollout 推理与 On-policyness 权衡 | **Assignment 5**：从零实现 DPO 与 GRPO 等对齐与推理强化学习算法 |

![语言模型基础设施五大支柱中的核心起点：将原始文本映射为整数 Token 序列的示例](/assets/images/tokenized-example.png)

![原始 Transformer 架构总览，现代 LLM 在其基础上演进了 Pre-Norm、RMSNorm、RoPE、SwiGLU、GQA/MLA 与 MoE](/assets/images/transformer-architecture.png)

在架构与训练设计中，所有技术取舍本质上都是在平衡三个目标：**表达能力（Expressivity）**、**数值稳定性（Stability，使参数与梯度范数停留在合理区间）**以及**硬件效率（Efficiency，同时兼顾训练与推理）**。

![LLM 推理的两个阶段：Prefill 阶段并行处理提示词（计算受限）与 Decode 阶段逐 Token 生成（访存受限）](/assets/images/prefill-decode.png)

![Chinchilla IsoFLOP 曲线：在不同固定 FLOPs 预算下搜索最优参数量 N，从而外推 D ≈ 20N 的算力最优缩放律](/assets/images/chinchilla-isoflop.png)

---

## 二、分词器演进与 Byte-Level BPE 从零实现（Lecture 1）

### 2.1 分词的形式化定义与关键评估指标

计算机中的原始文本通常表示为 Unicode 字符串（例如 `"Hello, 🌍! 你好!"`），而语言模型是在离散整数序列（Token IDs）上定义概率分布 $p_\theta(x_{1:T})$。因此，分词器（Tokenizer）需要提供一对互逆映射 `encode` 与 `decode`：

```python
from abc import ABC

class Tokenizer(ABC):
    """分词器抽象接口：实现字符串与整数 Token 序列之间的可逆转换。"""
    def encode(self, string: str) -> list[int]:
        raise NotImplementedError

    def decode(self, indices: list[int]) -> str:
        raise NotImplementedError
```

以 OpenAI 的现代 `tiktoken` 分词器（`o200k_base`，用于 GPT-4o / GPT-5 系列）为例，检验编解码往返一致性（Roundtrip）与压缩比：

```python
import tiktoken

def get_compression_ratio(string: str, indices: list[int]) -> float:
    """返回平均每个 Token 压缩的 UTF-8 字节数（Bytes per Token）。"""
    num_bytes = len(bytes(string, encoding="utf-8"))
    num_tokens = len(indices)
    return num_bytes / num_tokens

tokenizer = tiktoken.get_encoding("o200k_base")
string = "Hello, 🌍! 你好!"
indices = tokenizer.encode(string)
reconstructed = tokenizer.decode(indices)
assert string == reconstructed

ratio = get_compression_ratio(string, indices)
vocab_size = tokenizer.n_vocab  # 200,019
```

通过观察现代分词器的实际切分行为，可以发现三条重要规律：

1. **前置空格并入词元**：单词与其前面的空格通常组成单个 Token（如 `" world"`），因此句首的 `"hello"` 与句中的 `" hello"` 对应不同的 Token ID。
2. **数字按固定位数切块**：长数字会被切分为若干 1–3 位子块，这直接影响模型的算术进位能力。
3. **压缩比 vs 词表大小的权衡**：
   - **压缩比（Compression Ratio）**定义为 $\text{Bytes} / \text{Tokens}$。压缩比越高，同样文本对应的序列长度越短；由于标准自注意力计算复杂度为 $O(S^2)$，缩短序列能大幅节省计算与显存。
   - **词表大小（Vocabulary Size, $V$）**：增大词表可提升压缩比，但会增加输入嵌入层（Embedding）与输出分类头（LM Head）的显存与计算开销，并导致低频 Token 的训练样本稀疏。
4. **多语言生育率（Multilingual Fertility）**：对于非 ASCII 文字（中文、日文、Emoji 等），单个字符在 UTF-8 中占 3–4 字节。如果词表中针对该语言的合并规则不足，一个字符甚至会被拆分为多个字节 Token，导致平均每个词/字符耗费的 Token 数（Fertility）显著高于英文，进而压缩该语言的有效上下文窗口并推高推理成本。

### 2.2 四代分词范式的演进与对比

在到达 Byte-Level BPE 之前，讲义依次实现了字符级、字节级与词级三种基础方案，剖析了各自的结构性缺陷。

#### 方案 A：字符级分词（Character-based Tokenization）

利用 Python 内置的 `ord()` 与 `chr()` 直接将每个 Unicode 字符映射为码点（Code Point，例如 `ord("a") == 97`，`ord("🌍") == 127757`）：

```python
class CharacterTokenizer(Tokenizer):
    """将字符串直接映射为 Unicode 码点整数序列。"""
    def encode(self, string: str) -> list[int]:
        return list(map(ord, string))

    def decode(self, indices: list[int]) -> str:
        return "".join(map(chr, indices))
```

**缺陷（最差组合）**：截至 Unicode 17.0（2025 年 9 月），Unicode 标准已定义约 **159,801** 个字符。字符级词表既极其庞大又极度稀疏（大量生僻字符或 Emoji 如 `🌍` 几乎不出现），同时对英文等拉丁文本压缩比仍接近 1，兼占“大词表”与“低压缩比”两大缺点。

#### 方案 B：字节级分词（Byte-based Tokenization）

利用互联网通用的 **UTF-8** 变长编码将任意 Unicode 字符串转为 $0 \sim 255$ 之间的字节序列（ASCII 字符占 1 字节如 `b"a"`，中文通常占 3 字节，Emoji 如 `"🌍"` 占 4 字节 `b"\xf0\x9f\x8c\x8d"`）：

```python
class ByteTokenizer(Tokenizer):
    """通过 UTF-8 将任意字符串无损映射为 0~255 的字节整数序列。"""
    def encode(self, string: str) -> list[int]:
        string_bytes = string.encode("utf-8")
        return list(map(int, string_bytes))

    def decode(self, indices: list[int]) -> str:
        string_bytes = bytes(indices)
        return string_bytes.decode("utf-8")
```

**优缺点**：
- **优点**：词表固定且极小（$V = 256$），**彻底消除未登录词（OOV / UNK）**。相较 UTF-16/UTF-32，UTF-8 对高频 ASCII 文本不浪费零填充字节。
- **注意陷阱**：不能逐字节单独调用 `.decode("utf-8")`，因为多字节 UTF-8 字符（如中文或 Emoji）必须在完整拼接后解码；且模型生成的任意字节序列可能构成非法 UTF-8 字节组合（如 `b"\x80\x80"`），实际解码时通常需配合 `errors="replace"`。
- **致命缺陷**：压缩比恒为 $1.0$（Bytes/Token = 1），英文序列长度膨胀约 4 倍，在二次复杂度的注意力机制下计算量暴增约 16 倍，且迫使模型在更长距离上捕获语义依赖。

#### 方案 C：词级分词（Word-based Tokenization）

传统 NLP 使用正则表达式（如 `regex.findall(r"\w+|.", string)`）按词切分，再为训练语料中出现的每个词分配整数 ID：

- **优点**：每个 Token 具有清晰的人类语义，压缩比高。
- **缺陷**：词表规模随语料无限膨胀（开放词表）；大量低频词与形态变化（如 `dog`、`dogs`、`dog!`）无法共享表示；测试集遇到未见新词只能退化为 `<UNK>`，既破坏信息又导致困惑度（Perplexity）评估失真。

#### 四类分词方案横向对比

| 分词方案 | 词表规模 $V$ | 典型压缩比 (Bytes/Token) | OOV / UNK 问题 | 核心工程评价 |
| --- | --- | --- | --- | --- |
| **Character** | ~150K–160K（Unicode 码点） | 极低（英文 = 1.0） | 仍有未收录字符风险 | 词表庞大稀疏且序列过长（最差组合） |
| **Byte (UTF-8)** | 固定 256 | 恒为 1.0 | **无 OOV** | 序列过长，二次注意力算力代价不可接受 |
| **Word** | 无界（可达数百万） | 高（英文 ~4–5） | **严重（依赖 UNK）** | 稀有词欠训练、形态割裂、破坏困惑度对比 |
| **Byte-Level BPE** | 可控超参（32K–200K） | 高（英文 ~3.5–4.5） | **无 OOV（回退至字节）** | 当前大语言模型主流标准方案 |

### 2.3 Byte-Pair Encoding（BPE）原理与完整代码实现

BPE 最早由 Philip Gage（1994）作为无损数据压缩算法提出，后由 Sennrich et al.（2016）引入神经机器翻译，并由 GPT-2（Radford et al., 2019）推广为 **Byte-Level BPE**。其核心思想是**数据驱动的贪心合并**：

1. **初始化**：将初始词表设为全部 256 个单字节（ID $0 \sim 255$）。
2. **迭代合并**：统计当前序列中所有相邻 Token 对 $(a, b)$ 的出现频次，选出最高频的相邻对，分配一个新的词表 ID（$256 + i$），将语料中该对的所有出现替换为新 ID，并记录合并规则 $(a, b) \to \text{new\_id}$。
3. **重复 $K$ 次**：最终词表大小为 $256 + K$（加上特殊 Token）。高频字节序列（如 `b" the"`）被合并为单个 Token，低频或生僻字节序列则优雅地拆分为较短子词乃至单字节。

下面是 `lecture_01.py` 中完整的教学版 BPE 训练与编解码实现：

```python
from collections import defaultdict
from dataclasses import dataclass

@dataclass(frozen=True)
class BPETokenizerParams:
    """完整刻画一个 BPE 分词器所需的两张表。"""
    vocab: dict[int, bytes]              # token_id -> 对应的字节串
    merges: dict[tuple[int, int], int]   # (id1, id2) -> 合并后的 new_id

def count_adjacent_pairs(indices: list[int]) -> dict[tuple[int, int], int]:
    """统计序列中每对相邻 Token 的出现频次。"""
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for index1, index2 in zip(indices, indices[1:]):
        counts[(index1, index2)] += 1
    return counts

def merge(indices: list[int], pair: tuple[int, int], new_index: int) -> list[int]:
    """将序列中所有相邻的 pair 替换为 new_index。"""
    new_indices: list[int] = []
    i = 0
    while i < len(indices):
        if i + 1 < len(indices) and indices[i] == pair[0] and indices[i + 1] == pair[1]:
            new_indices.append(new_index)
            i += 2
        else:
            new_indices.append(indices[i])
            i += 1
    return new_indices

def train_bpe(string: str, num_merges: int) -> BPETokenizerParams:
    """在原始字符串上执行 num_merges 轮字节级 BPE 训练。"""
    indices = list(map(int, string.encode("utf-8")))
    merges: dict[tuple[int, int], int] = {}
    vocab: dict[int, bytes] = {x: bytes([x]) for x in range(256)}

    for i in range(num_merges):
        counts = count_adjacent_pairs(indices)
        # 选出最高频的相邻字节对（工程实现中需按字节序确定性打破平局）
        pair = max(counts, key=counts.get)
        new_index = 256 + i
        merges[pair] = new_index
        vocab[new_index] = vocab[pair[0]] + vocab[pair[1]]
        indices = merge(indices, pair, new_index)

    return BPETokenizerParams(vocab=vocab, merges=merges)

class BPETokenizer(Tokenizer):
    """给定词表与有序合并规则的 BPE 分词器。"""
    def __init__(self, params: BPETokenizerParams):
        self.params = params

    def encode(self, string: str) -> list[int]:
        indices = list(map(int, string.encode("utf-8")))
        # 注意：教学版按序遍历所有 merges，实际工程应仅对当前序列存在的 pair 按优先级合并
        for pair, new_index in self.params.merges.items():
            indices = merge(indices, pair, new_index)
        return indices

    def decode(self, indices: list[int]) -> str:
        bytes_list = [self.params.vocab[idx] for idx in indices]
        return b"".join(bytes_list).decode("utf-8", errors="replace")
```

以 `string = "the cat in the hat"` 执行 `train_bpe(string, num_merges=3)` 为例：
- 初始 UTF-8 序列长度为 18 字节。
- 第 1 轮：`'t'` (116) 与 `'h'` (104) 出现 2 次（或 `'h','e'` / `'a','t'` 等并列最高频），合并为 256 (`b"th"`)。
- 第 2 轮：`(256, 101)` 合并为 257 (`b"the"`)。
- 第 3 轮：`(97, 116)` 合并为 258 (`b"at"`)。
- 对新句子 `"the quick brown fox"` 编码时，开头的 `"the"` 直接映射为单个 ID `257`，其余字节保留原始 ID，且解码严格满足 `decode(encode(s)) == s`。

### 2.4 从教学版到生产级 BPE（Assignment 1 核心升级）

直接对整篇语料运行上述朴素 BPE 存在严重的效率与质量缺陷，Assignment 1 要求补充四大生产级机制：

1. **预分词（Pre-tokenization）**：
   - 若直接跨全语料合并，每次迭代都要扫描整份 GB 级文本，且会跨标点合并出语义重复的词元（如 `dog!` 与 `dog.` 互不共享前缀）。
   - 现代主流分词器沿用 **GPT-2 / tiktoken 正则表达式**先将语料粗切为独立块（Pre-tokens），统计每个唯一预分词块在语料中的频次，**严禁跨预分词边界合并**：
     ```python
     import regex as re

     PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
     # 示例切分结果：
     # re.findall(PAT, "some text that i'll pre-tokenize")
     # -> ['some', ' text', ' that', ' i', "'ll", ' pre', '-', 'tokenize']
     ```
   - 实际处理大语料时使用 `re.finditer` 流式迭代并配合多进程分块（按特殊 Token 边界对齐），避免一次性将所有匹配结果驻留内存。
2. **确定性平局裁决（Tie-Breaking）**：当多个相邻对具有相同最高频次时，必须确定性地选择**字典序较大（Lexicographically Greater）**的字节对，确保训练结果严格可复现。
3. **特殊词元保护（Special Tokens）**：文档分隔符如 `<|endoftext|>` 在预分词之前需先通过正则切分剥离，确保其永远作为不可分割的单一 Token ID 存在，不参与内部字节合并。
4. **高效编码与增量训练**：
   - 训练时维护 `pair -> 包含该 pair 的预分词块集合` 的倒排索引与频次增量更新，避免每轮全量重算所有词频。
   - 推理 `encode()` 时，不再遍历数万条 `merges` 规则，而是在当前序列存在的相邻对中，循环查找合并优先级最高（即训练时 rank 最小）的对进行合并。

> **前沿展望：无分词器架构（Tokenizer-free Models）**
> 尽管 ByT5、MegaByte、BLT、T-FREE、H-Net 等直接以字节为输入的端到端架构展现出前景，但截至 2026 年尚未在前沿百亿/万亿规模上完全取代 BPE。任何未来替代方案都必须满足两条本质要求：(1) 主干模型仍需在序列的高层抽象块（Chunks）上运算；(2) 块大小应当动态可变，将更多建模容量分配给信息密度高的片段。

---

## 三、PyTorch 内存模型、张量布局与低精度数值格式（Lecture 2）

### 3.1 两个热身估算（Back-of-the-Envelope Calculations）

在进行精细剖析之前，Lecture 2 通过两个经典的“餐巾纸估算”建立系统直觉：

**问题 1：在 1024 张 H100 上用 15T Tokens 训练一个 70B 参数模型需要多久？**

- 总计算量遵循经验公式 $C = 6 N D$：
  $$C = 6 \times (70 \times 10^9) \times (15 \times 10^{12}) = 6.3 \times 10^{24}\text{ FLOPs}$$
- 单卡 H100 的 BF16 稠密峰值算力为 $1979 / 2 = 989.5\text{ TFLOP/s}$（厂商标称的 1979 TFLOP/s 含 2:4 结构化稀疏，稠密矩阵乘需折半）。
- 假设实际模型算力利用率 $\text{MFU} = 0.5$，则 1024 卡集群每日有效算力为：
  $$989.5 \times 10^{12} \times 0.5 \times 1024 \times 86400 \approx 4.377 \times 10^{22}\text{ FLOPs/天}$$
- 所需训练时间：
  $$\frac{6.3 \times 10^{24}}{4.377 \times 10^{22}} \approx 143.9\text{ 天}$$

**问题 2：8 张 H100（单卡 80 GB 显存）用 AdamW 最多能训练多大参数量的模型？**

- 8 卡总显存为 $8 \times 80\text{ GB} = 640\text{ GB}$。
- 若仅计入静态状态（忽略随 Batch Size 和序列长度增长的激活值）：
  - 若采用 **纯 BF16 权重（2B）+ BF16 梯度（2B）+ FP32 优化器一二阶矩（4B + 4B）**（共 **12 字节/参数**，`lecture_02.py` 基准估算）：$640\text{ GB} / 12 \approx 53.3\text{B}$ 参数。
  - 若采用生产级**混合精度主权重（Master Weights）方案**（BF16 权重 2B + BF16 梯度 2B + FP32 主权重 4B + FP32 一阶矩 4B + FP32 二阶矩 4B = **16 字节/参数**）：$640\text{ GB} / 16 = 40\text{B}$ 参数。
- 这只是理论上限——实际训练还必须为中间激活值（Activations）与框架临时缓冲区留出充足显存。

### 3.2 张量基础、底层存储与步幅（Memory Representation & Strides）

在 PyTorch 中，训练所涉及的一切对象——**数据（Data）、参数（Parameters）、梯度（Gradients）、优化器状态（Optimizer State）以及激活值（Activations）**——全部以张量（Tensor）存储。在 Transformer 中最常见的是 4 阶张量：

```python
import torch

B = 32   # Batch size
S = 16   # Sequence length
H = 16   # Number of attention heads
D = 64   # Head dimension (d_head)
x = torch.zeros(B, S, H, D)  # rank-4 tensor
```

理解 PyTorch 的底层内存布局对避免隐式内存拷贝与编写高性能核函数至关重要：

- **一维连续存储区（Storage）**：无论张量是几维，其元素在物理内存（CPU RAM 或 GPU HBM）中始终以**行主序（Row-Major，C-contiguous）**平铺在一维字节缓冲区中（可通过 `x.untyped_storage()` 访问）。
- **步幅（Stride）与偏移（Storage Offset）**：PyTorch 用元信息 `(shape, stride, storage_offset)` 解释一维内存。对于二维连续矩阵 `x = torch.empty(4, 8)`，`x.stride() == (8, 1)`，即跨行移动 8 个元素、跨列移动 1 个元素。任意索引 `(i, j)` 的物理位置为：
  $$\text{addr}(i, j) = \text{offset} + i \cdot \text{stride}[0] + j \cdot \text{stride}[1]$$
- **零拷贝视图（Zero-Copy Views）与连续性（Contiguity）**：
  - `x.transpose(0, 1)`、`x[:, ::2]`、`x.view(...)` 仅修改元信息中的 `shape`/`stride`/`offset`，**不复制底层数据**，因此瞬间完成且不增加显存。
  - 经过 `transpose()` 后张量变为**非连续（Non-contiguous）**（`x.t().is_contiguous() == False`）。此时直接调用 `.view()` 会报错，必须先调用 `.contiguous()` 在显存中重新排布拷贝（或使用 `.reshape()` 在必要时自动触发拷贝）。
- **数学记号与行主序的对应关系**：PyTorch 默认行主序，线性层权重 `nn.Linear(d_in, d_out)` 存储为 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，而批量输入行向量为 $X \in \mathbb{R}^{B \times d_{\text{in}}}$，因此前向计算写为 $Y = X W^\top$（与列向量数学写法 $y = Wx$ 等价）。

### 3.3 张量显存与现代浮点格式（FP32 / FP16 / BF16 / FP8 / NVFP4）

一个张量占用的字节数严格等于 `x.numel() * x.element_size()`。例如 GPT-3 的单个前馈层权重矩阵 `(12288 * 4, 12288)` 在 FP32 下就占用 $49152 \times 12288 \times 4 = 2304\text{ MiB} = 2.25\text{ GiB}$（约 $2.42\text{ GB}$）。

深度学习对绝对精度要求低于传统科学计算，但对**动态范围（Dynamic Range，决定是否上溢/下溢）**极为敏感。现代 LLM 训练演进出了五代核心数值格式：

![IEEE 754 单精度浮点数 FP32 位布局：1 位符号、8 位指数、23 位尾数（4 字节）](/assets/images/fp32.png)

![半精度浮点数 FP16 位布局：1 位符号、5 位指数、10 位尾数（2 字节），指数位窄易发生下溢](/assets/images/fp16.png)

![Google Brain 提出的 BF16（Brain Floating Point）位布局：1 位符号、8 位指数、7 位尾数（2 字节），保持与 FP32 相同的动态范围](/assets/images/bf16.png)

| 数据格式 | 总位宽（字节） | 符号 / 指数 / 尾数 | 近似动态范围 | 核心特性与 LLM 训练定位 |
| --- | --- | --- | --- | --- |
| **FP32** | 32-bit（4 B） | 1 / 8 / 23 | $\pm 3.4 \times 10^{38}$ | 精度与范围俱佳，用于主权重（Master Weights）、优化器状态与 Softmax/RMSNorm 归约 |
| **FP16** | 16-bit（2 B） | 1 / 5 / 10 | $\pm 6.55 \times 10^4$（最小正规数 $\sim 6\times 10^{-5}$） | 显存减半但极易下溢（`torch.tensor([1e-8], dtype=torch.float16) == 0`），训练需配合动态 Loss Scaling |
| **BF16** | 16-bit（2 B） | 1 / 8 / 7 | $\pm 3.4 \times 10^{38}$（同 FP32） | 牺牲尾数分辨率换取与 FP32 相同的动态范围（`1e-8` 不下溢），**当前 LLM 混合精度训练默认主力格式** |
| **FP8 (E4M3)** | 8-bit（1 B） | 1 / 4 / 3 | $[-448, 448]$ | 更高尾数精度，用于前向传播的权重与激活（H100 / B200 原生 Tensor Core 加速） |
| **FP8 (E5M2)** | 8-bit（1 B） | 1 / 5 / 2 | $[-57344, 57344]$ | 更宽动态范围，用于反向传播的梯度张量 |
| **NVFP4** | 4-bit（0.5 B） | 1 / 2 / 1（16 个离散值） | 原始值 $\in \{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$ + **分块缩放因子（Per-block Scale）** | 2025 NVIDIA Blackwell 引入；通过局部共享缩放因子扩展动态范围，Nemotron 3 Super 已采用 NVFP4 训练 |

**混合精度训练（Mixed Precision Training）**：
纯 BF16 训练在累加极小权重更新量时仍会出现精度损失与不稳定，因此标准实践是在 **BF16** 中执行矩阵乘与保存激活/梯度，在 **FP32** 中保存优化器状态（及主权重）并执行数值敏感算子（如 `exp`、Softmax、RMSNorm 平方求和）。PyTorch 自动混合精度接口如下：

```python
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    # 矩阵乘等安全算子自动转为 BF16，exp/softmax 等保留 FP32
    y = model(x)
```

### 3.4 CPU 与 GPU 内存迁移

PyTorch 默认在 CPU 内存中创建张量；必须将其移至 GPU 显存（HBM）才能发挥数千个并行计算核心的吞吐优势：

![CPU 内存与 GPU 显存分离架构示意图：张量需经由 PCIe 显式迁移或在目标设备上直接分配](/assets/images/cpu-gpu.png)

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 方式 1：先在 CPU 创建再拷贝至 GPU
x = torch.zeros(32, 32).to(device)

# 方式 2：直接在目标设备上下文中分配，避免不必要的 Host->Device 传输
with torch.device(device):
    x = torch.zeros(32, 32)
    assert x.device == device
```

---

## 四、`einops` 命名张量操作（Lecture 2）

传统 PyTorch 代码充斥着 `x.transpose(-2, -1)`、`x.view(-1, ...)`、`x.sum(dim=-1)` 等依赖匿名轴索引的操作，极易在多头注意力等高维变换中引入静默维度错位 Bug。CS336 强烈推荐使用 `einops` 的三大原语——**`einsum`（张量缩并）**、**`reduce`（归约）**与 **`rearrange`（维度的重排、拆分与合并）**，使代码本身即文档（Documentation is Implementation）：

```python
import torch
from einops import rearrange, einsum, reduce

# 1. einsum：显式命名维度，未出现在输出中的维度自动求和缩并；支持 `...` 任意前置批维度
x = torch.ones(2, 3, 4)  # (batch, seq1, hidden)
y = torch.ones(2, 3, 4)  # (batch, seq2, hidden)
# 替代易错的 x @ y.transpose(-2, -1)
z = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")

# 2. reduce：按指定命名轴归约（sum / mean / max / min）
s = reduce(x, "... hidden -> ...", "sum")  # 替代 x.sum(dim=-1)

# 3. rearrange：多头注意力的经典拆分 -> 投影 -> 合并模式
x = torch.ones(3, 8)  # (seq, total_hidden)，其中 total_hidden = heads * hidden1
w = torch.ones(4, 4)  # (hidden1, hidden2)
x = rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)
x = einsum(x, w, "... hidden1, hidden1 hidden2 -> ... hidden2")
x = rearrange(x, "... heads hidden2 -> ... (heads hidden2)")
```

---

## 五、算力核算（FLOPs）、MFU 与 Roofline 分析（Lecture 2）

### 5.1 FLOPs 与 FLOP/s 的严格区分

两个发音相同但量纲截然不同的术语必须严格区分：

- **FLOPs**（Floating-Point Operations，复数）：**计算总量**，衡量一次计算执行了多少次浮点加/乘法（如训练 GPT-3 消耗了 $3.14 \times 10^{23}$ FLOPs，GPT-4 估算约 $2 \times 10^{25}$ FLOPs）。
- **FLOP/s**（也写作 **FLOPS**）：**硬件计算吞吐速率**，衡量每秒能完成多少次浮点运算。

| GPU 型号 | FP32 峰值（稠密） | BF16 / FP16 峰值（稠密） | HBM 显存带宽 | 硬件算术强度拐点（BF16） |
| --- | --- | --- | --- | --- |
| **NVIDIA A100** | 19.5 TFLOP/s | 312 TFLOP/s | 2.0 TB/s | ~156 FLOPs/Byte |
| **NVIDIA H100 (SXM)** | 67.5 TFLOP/s（TF32: 495） | **989.5 TFLOP/s**（1979/2） | **3.35 TB/s** | **~295 FLOPs/Byte** |
| **NVIDIA B200** | 75 TFLOP/s | **2250 TFLOP/s**（4.5 PFLOP/s ÷ 2） | **8.0 TB/s** | **~281 FLOPs/Byte** |

### 5.2 矩阵乘法 FLOPs 与模型算力利用率（MFU）

给定矩阵 $A \in \mathbb{R}^{m \times n}$ 与 $B \in \mathbb{R}^{n \times p}$，结果矩阵 $AB \in \mathbb{R}^{m \times p}$ 的每个元素需要一次长度为 $n$ 的点积（$n$ 次乘法 + $n$ 次加法，共 $2n$ FLOPs），因此总计算量为：

$$\text{FLOPs}(A B) = 2 m n p$$

实测 GPU 算子耗时时，**必须在计时起止点显式调用 `torch.cuda.synchronize()`**，因为 PyTorch 的 CUDA 核函数发射是异步的，不等待同步只会测到 CPU 发射开销而非 GPU 真实执行时间：

```python
import timeit
import torch

def benchmark(func, num_trials: int = 5) -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    def run():
        func()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    return timeit.timeit(run, number=num_trials) / num_trials

B, D, K = 16384, 32768, 8192
x = torch.ones(B, D, dtype=torch.bfloat16, device="cuda")
w = torch.randn(D, K, dtype=torch.bfloat16, device="cuda")

actual_flops = 2 * B * D * K
actual_time = benchmark(lambda: x @ w)
actual_flop_per_sec = actual_flops / actual_time
promised_flop_per_sec = 1979e12 / 2  # H100 BF16 稠密峰值
mfu = actual_flop_per_sec / promised_flop_per_sec
```

**模型算力利用率（Model FLOPs Utilization, MFU）**定义为观测到的有效算力与硬件理论峰值之比（不把通信和重计算计入有效 FLOPs）：

$$\text{MFU} = \frac{\text{Actual FLOP/s}}{\text{Promised FLOP/s}}$$

在端到端大模型训练中，**$\text{MFU} \ge 0.5$ 通常已是非常优秀的水准**。

### 5.3 算术强度（Arithmetic Intensity）与 Roofline 模型

为什么许多算子的 MFU 远低于 1？核心在于计算单元与显存之间的速度失衡：每次运算都要经历“从 HBM 读取输入 → 在 SM 计算单元执行运算 → 将结果写回 HBM”三个阶段。

![计算单元（Compute / SMs）与高带宽显存（Memory / HBM）之间的数据搬运决定了算子是计算受限还是访存受限](/assets/images/compute-memory.png)

假设通信与计算可以完美重叠，算子总耗时近似为 $T_{\text{total}} = \max(T_{\text{comm}}, T_{\text{comp}})$。定义两个核心比值：

- **硬件算术强度（Accelerator Intensity）**：$\text{AI}_{\text{hw}} = \frac{\text{Peak FLOP/s}}{\text{Memory Bandwidth (Bytes/s)}}$（H100 BF16 下约为 $295\text{ FLOPs/Byte}$）。
- **算子算术强度（Arithmetic Intensity）**：$\text{AI}_{\text{op}} = \frac{\text{FLOPs}}{\text{Bytes Transferred}}$。

由此直接得到 Roofline 判定法则与理论 MFU 上界：
- 当 $\text{AI}_{\text{op}} < \text{AI}_{\text{hw}}$：**访存受限（Memory-bound）**，计算核心大部分时间在空等显存数据搬运。
- 当 $\text{AI}_{\text{op}} > \text{AI}_{\text{hw}}$：**计算受限（Compute-bound）**，可充分压榨 GPU Tensor Core。
- 理论利用率上界：$\text{MFU} \le \min\!\left(1,\; \frac{\text{AI}_{\text{op}}}{\text{AI}_{\text{hw}}}\right)$。

下表汇总了 `lecture_02.py` 中 5 个典型算子在 **BF16（2 字节/元素）** 下于 H100（拐点 $\approx 295$）上的算术强度对比：

| 算子 | 维度设定 | HBM 读写字节数（BF16） | FLOPs | 算术强度 $\text{AI}_{\text{op}}$ | 瓶颈类型 |
| --- | --- | --- | --- | --- | --- |
| **ReLU** | 向量 $n$ | $2n + 2n = 4n$ | $n$ | $0.25$ | **严重访存受限** |
| **GELU** | 向量 $n$ | $2n + 2n = 4n$ | $\approx 20n$ | $5.0$ | **访存受限**（独立执行时不比 ReLU 慢！） |
| **向量点积** $x^\top w$ | 向量 $n$ | $2n + 2n + 2 \approx 4n$ | $2n - 1$ | $\approx 0.5$ | **访存受限** |
| **矩阵-向量乘** $x W$ | $x\in\mathbb{R}^n, W\in\mathbb{R}^{n\times n}$ | $2n^2 + 4n \approx 2n^2$ | $n(2n-1) \approx 2n^2$ | $\approx 1.0$ | **访存受限**（推理 Decode 慢的根源） |
| **矩阵-矩阵乘** $X W$ | $n \times n$（取 $n=1024$） | $3 \times 2n^2 = 6n^2$ | $n^2(2n-1) \approx 2n^3$ | $\approx n/3 \approx 341$ | **计算受限**（饱和 Tensor Core！） |

这个对比揭示了两条极其深刻的 LLM 系统规律：
1. **逐元素激活函数的计算复杂度几乎不影响独立延迟**：GELU 的 FLOPs 是 ReLU 的 20 倍，但在 H100 上两者算术强度都远低于 295，独立运行时间几乎完全由 HBM 读写带宽决定；这也是后续必须进行**算子融合（Operator Fusion）**的根本原因。
2. **训练与推理 Decode 的本质分水岭**：训练和 Prefill 阶段一次处理大量 Token，对应大尺寸矩阵-矩阵乘（Compute-bound）；而自回归 Decode 每次仅生成一个 Token，权重矩阵需完整读入 HBM 却只与单个向量相乘（矩阵-向量乘，$\text{AI} \approx 1$），因此天然是 Memory-bound。

---

## 六、训练全流程的 FLOPs、显存核算与优化技术（Lecture 2）

### 6.1 前向与反向传播的精确 FLOPs（$2ND + 4ND = 6ND$）

考虑一个由 $L$ 层线性变换加 ReLU 组成的深度网络（每层权重 $W_\ell \in \mathbb{R}^{D \times D}$，批大小 $B$，总参数量 $N = L D^2$）：

![深度网络前向计算流与反向梯度传播示意图：每层在前向保留激活值 h，反向需计算激活梯度与权重梯度两次矩阵乘](/assets/images/deep-network.png)

聚焦其中任意一层 $h_2 = h_1 W_2$（$h_1 \in \mathbb{R}^{B \times D}, W_2 \in \mathbb{R}^{D \times D}$）：

1. **前向传播（Forward）**：计算 $h_2 = h_1 W_2$，耗时 $2 B D^2$ FLOPs。
2. **反向传播（Backward）**包含**两次**同等规模的矩阵乘法：
   - 对输入激活求梯度（用于继续反传给前一层）：
     $$\nabla_{h_1} \mathcal{L} = (\nabla_{h_2} \mathcal{L}) W_2^\top \quad \Longrightarrow \quad 2 B D^2\text{ FLOPs}$$
   - 对本层权重求梯度（用于优化器更新参数）：
     $$\nabla_{W_2} \mathcal{L} = h_1^\top (\nabla_{h_2} \mathcal{L}) \quad \Longrightarrow \quad 2 B D^2\text{ FLOPs}$$

用 `einops.einsum` 可精确验证这两步与 PyTorch Autograd 完全一致：

```python
from einops import einsum
import torch

B, D = 1024, 256
x = torch.ones(B, D)
w1 = torch.randn(D, D, requires_grad=True)
w2 = torch.randn(D, D, requires_grad=True)

h1 = einsum(x, w1, "batch in, in out -> batch out")
h2 = einsum(h1, w2, "batch in, in out -> batch out")
loss = (h2.mean() - 0) ** 2

h1.retain_grad()
h2.retain_grad()
loss.backward()

# 手动验证两次反向矩阵乘（各 2 * B * D * D FLOPs）
h1_grad = einsum(h2.grad, w2, "batch out, in out -> batch in")
w2_grad = einsum(h2.grad, h1, "batch out, batch in -> in out")
assert torch.allclose(h1.grad, h1_grad)
assert torch.allclose(w2.grad, w2_grad)
```

将所有层累加（总参数量 $N = \sum_\ell D_{\text{in},\ell} D_{\text{out},\ell}$，总 Token 数 $D_{\text{tok}}$）：
- **前向传播**：$2 N D_{\text{tok}}$ FLOPs
- **反向传播**：$4 N D_{\text{tok}}$ FLOPs（前向的 **2 倍**）
- **单步训练总计**：**$6 N D_{\text{tok}}$ FLOPs**

对于短上下文的标准 Transformer（不含嵌入查表，$N$ 为非嵌入投影参数量），$6 N D_{\text{tok}}$ 同样是非常精确的近似；而在超长上下文下，还需加上注意力矩阵乘法 $Q K^\top$ 与 $\text{Attn}\cdot V$ 带来的二次项（前向每层 $4 B S^2 d_{\text{model}}$，含反向每层 $12 B S^2 d_{\text{model}}$）。

### 6.2 参数初始化、优化器（AdaGrad & AdamW）与训练循环

#### 1. 参数初始化

不当的初始化会导致深层网络激活方差随层数指数级膨胀或坍缩。在 `lecture_02.py` 的 `Block` 示例中，权重按 $1/\sqrt{d}$ 缩放以保持方差稳定；而在 Assignment 1 的现代 Pre-Norm Transformer 中，采用截断正态分布（Truncated Normal）初始化：

- **线性层权重**：$\mathcal{N}\!\left(0,\; \sigma^2 = \frac{2}{d_{\text{in}} + d_{\text{out}}}\right)$，截断至 $[-3\sigma, 3\sigma]$（Xavier 缩放变体，使用 `torch.nn.init.trunc_normal_`）。
- **嵌入矩阵（Embedding）**：$\mathcal{N}(0, 1)$，截断至 $[-3, 3]$。
- **RMSNorm 增益参数**：初始化为全 $\mathbf{1}$ 向量。

#### 2. 优化器演进与 `torch.optim.Optimizer` 实现

现代自适应优化器的演化脉络十分清晰：
- **Momentum** = SGD + 梯度的指数移动平均（一阶矩 $m_t$）。
- **AdaGrad** = SGD + 除以历史梯度平方累积和的平方根（二阶矩 $g_2$）。
- **RMSProp** = 将 AdaGrad 的累积和改为指数移动平均。
- **Adam** = RMSProp + Momentum（结合偏差修正）。
- **AdamW** = 将权重衰减（Weight Decay）从梯度项中**解耦（Decoupled）**，直接作用在参数上，是当前 LLM 训练的事实标准（典型超参 $\beta_1 = 0.9, \beta_2 = 0.95, \varepsilon = 10^{-8}$）。

以下是 `lecture_02.py` 中的 `AdaGrad` 参考实现以及 Assignment 1 要求的标准 `AdamW` 核心步进逻辑：

```python
import math
from typing import Iterable
import torch
from torch import nn

class AdaGrad(torch.optim.Optimizer):
    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.01):
        super().__init__(params, dict(lr=lr))

    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                grad = p.grad.data
                g2 = state.get("g2", torch.zeros_like(grad))
                g2 += torch.square(grad)
                state["g2"] = g2
                p.data -= lr * grad / torch.sqrt(g2 + 1e-5)

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr, (beta1, beta2) = group["lr"], group["betas"]
            eps, wd = group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                state = self.state[p]
                t = state.get("t", 0) + 1
                m = state.get("m", torch.zeros_like(p.data))
                v = state.get("v", torch.zeros_like(p.data))

                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                # 偏差修正后的有效学习率
                alpha_t = lr * math.sqrt(1.0 - beta2 ** t) / (1.0 - beta1 ** t)
                # 解耦权重衰减 + 自适应步进
                p.data.mul_(1.0 - lr * wd)
                p.data.addcdiv_(m, v.sqrt().add_(eps), value=-alpha_t)

                state["t"], state["m"], state["v"] = t, m, v
        return loss
```

#### 3. 梯度裁剪（Gradient Clipping）与训练循环

为防止异常训练样本引发梯度尖峰（Gradient Spikes）导致发散，每步反向传播后、优化器更新前应对所有参数的**全局 $\ell_2$ 范数**执行裁剪：

```python
def clip_gradients(parameters: Iterable[nn.Parameter], max_l2_norm: float, eps: float = 1e-6) -> None:
    grads = [p.grad for p in parameters if p.grad is not None]
    total_norm = torch.sqrt(sum(torch.sum(g.detach() ** 2) for g in grads))
    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + eps)
        for g in grads:
            g.mul_(scale)
```

配合 `optimizer.zero_grad(set_to_none=True)`（直接释放梯度张量指针而非填充零，省一次显存写操作与峰值内存），即构成标准训练循环骨架：采样批次（大语料通过 `np.memmap` 按需内存映射）→ 前向算交叉熵 → `loss.backward()` → 全局梯度裁剪 → 余弦退火学习率更新 → `optimizer.step()` → `optimizer.zero_grad(set_to_none=True)`。

### 6.3 训练显存的四大构成（$16\Psi$ 静态显存 + 动态激活）

对于参数量为 $\Psi$ 的模型，训练期显存由四大块组成：

| 显存组成部分 | 纯 FP32（AdamW） | 混合精度（BF16 + FP32 主权重，主流标准） | 混合精度（无 FP32 主权重，`lecture_02.py` 简化版） |
| --- | --- | --- | --- |
| **模型参数（Weights）** | $4\Psi$（FP32） | $2\Psi$（BF16） | $2\Psi$（BF16） |
| **参数梯度（Gradients）** | $4\Psi$（FP32） | $2\Psi$（BF16） | $2\Psi$（BF16） |
| **优化器状态（AdamW）** | $4\Psi(m) + 4\Psi(v) = 8\Psi$ | $4\Psi(\text{Master}) + 4\Psi(m) + 4\Psi(v) = 12\Psi$ | $4\Psi(m) + 4\Psi(v) = 8\Psi$ |
| **静态显存合计** | **$16\Psi$ 字节** | **$16\Psi$ 字节** | **$12\Psi$ 字节** |
| **激活值（Activations）** | 随 $B \cdot S \cdot L \cdot d$ 及 $B \cdot H \cdot S^2 \cdot L$ 线性/二次增长 | 同左（BF16 减半） | 同左（BF16 减半） |

需要注意：AdaGrad 仅需保存二阶矩（$4\Psi$ 字节），而 Adam/AdamW 需保存一阶矩 $m$ 与二阶矩 $v$（共 $8\Psi$ 字节，加上 FP32 主权重为 $12\Psi$ 字节）。**静态显存仅取决于参数量 $\Psi$，而激活显存随批大小 $B$ 和上下文长度 $S$ 迅速膨胀**，往往成为长上下文训练中真正的 OOM 杀手。

### 6.4 两大核心显存优化技术

#### 1. 梯度累积（Gradient Accumulation）

大 Batch Size 有助于降低梯度方差、提升训练稳定性，但激活显存与 Batch Size 成正比。梯度累积将一个全局批次 $B$ 拆分为 $K = B / B_{\text{micro}}$ 个微批次（Micro-batches）：
- 对每个微批次执行前向与反向传播，将 `loss / K` 反向传播后**累加梯度而不清零**；
- 每处理完 $K$ 个微批次，再统一调用一次 `optimizer.step()` 和 `optimizer.zero_grad(set_to_none=True)`。
- **效果**：数学上与直接用大 Batch $B$ 训练完全等价（不考虑 BatchNorm 等跨样本统计层），但激活显存直接降至原来的 $1/K$。

#### 2. 激活检查点（Activation Checkpointing / Rematerialization）

在推理阶段无需反向传播，只需保存当前层的激活值即可覆盖释放前一层；但在训练阶段，由于反向传播计算 $\nabla_{W_\ell}\mathcal{L} = h_{\ell-1}^\top \nabla_{h_\ell}\mathcal{L}$ 需要用到所有层的前向激活，默认必须将 $L$ 层的全部中间激活保留在显存中。

**激活检查点**遵循经典系统哲学——**以计算换显存（Trade Compute for Memory）**：
- **前向传播**：仅在选定的检查点层保留输入激活，丢弃块内所有中间激活。
- **反向传播**：反向到达某一层时，从最近的上游检查点重新执行局部前向传播，实时恢复缺失激活并计算梯度。

```python
import torch
from torch import nn

class DeepNetworkCheckpointed(nn.Module):
    """使用 PyTorch 激活检查点以重计算换取显存下降。"""
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Block(dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            # 仅保留每层边界输入激活，反向时重算 Block 内部激活
            x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
        return x
```

不同检查点间隔策略的时空复杂度权衡如下：

| 检查点策略 | 激活显存复杂度 | 额外重计算复杂度 | 工程特点 |
| --- | --- | --- | --- |
| **全量保存（无 Checkpointing）** | $O(L)$ | $0$ | 速度最快，但深层网络极易 OOM |
| **全不保存（仅留输入）** | $O(1)$ | $O(L^2)$ | 每反传一层都要从头重算，计算代价不可接受 |
| **每隔 $\sqrt{L}$ 层设检查点** | **$O(\sqrt{L})$** | **$O(L)$（至多增加 1 次前向）** | **理论与工程黄金平衡点**：总训练 FLOPs 从 $6ND$ 增至约 $8ND$（+33%），却将激活显存从线性降至平方根级 |

在现代 Transformer 训练中，最常见的做法是在**每个 Transformer Block 的边界**设置检查点（或仅对高显存/低算力的非线性层与 Softmax 执行 Selective Activation Checkpointing），以极小的算力代价释放数倍显存空间，从而容纳更大的 Batch Size 或更长的上下文窗口。
