在 **Lecture 9** 与 **Lecture 11** 中，Scaling Laws 揭示了一个冷酷的事实：随着模型参数量 $N$ 与训练预算 $C$ 的扩张（尤其是面向推理成本的**过训练 Over-training** 范式将 $D/N$ 从 Chinchilla 的 $20\times$ 推高至 $200\times \sim 1000\times$），前沿模型的瓶颈早已不再仅仅是 GPU 算力，而是**高质量、合法可用、低冗余 Token 的绝对供给量（$D$）**。本精学指南从**分布式爬虫架构、WARC/WET 二进制解包、PB 级存储与 bytes/token 账本、四大现代语料过滤范式权衡、代码 PR 线性化与合规红线**五个工程维度，彻底拆解 Lecture 13 的核心系统细节。

---

## 全局定位：为什么数据是唯一的“长尾瓶颈”？

在现代大模型技术栈中，Transformer 变体（SwiGLU、RoPE、GQA/MLA）、并行策略（TP/PP/FSDP）以及推理引擎（PagedAttention）大多已高度模块化且开源透明；唯独**预训练数据配方**成为了各家实验室的最高商业机密。以 Llama 3 技术报告为例，其正文对模型结构与训练集群事无巨细，却在数据章节一笔带过：

![Llama 3 第 3.1 节 Pre-Training Data 截图：对具体数据源与采样权重高度保密，仅提及去重、清洗、PII 与成人域名过滤](/assets/images/llama3-data.png)

现代大模型生命周期的数据流向遵循**“体量由大到小、质量由低到高”**的严格漏斗结构（以 AI2 公开的 **OLMo 2** 三阶段为例）：

| 训练阶段 | 代表配方（OLMo 2 体系） | Token 量级 | 文档/样本规模 | 核心数据源与工程目标 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Pre-training（预训练）** | OLMo 2 1124 Mix | **3.90T** | 3.08B 文档 | DCLM-Baseline 网页（3.71T）、StarCoder 代码（83B）、peS2o（58.6B）、arXiv（20.8B）、OpenWebMath（12.2B）、Algebraic Stack（11.8B）、Wikipedia（3.7B）——奠定广谱世界知识与语言分布 |
| **2. Mid-training（中训练/退火）** | Dolmino HQ + Math Mix | **832.6B + 10.7B** | 710.8M + 21.4M | 精选 DCLM Top 7%（752B）、FLAN 指令（17B）、peS2o、Stack Exchange（1.26B）与 TinyGSM/MathCoder2 合成数学——在学习率退火期定向拉高推理与知识密度 |
| **3. Post-training（后训练）** | Tulu 3 (SFT + DPO) | — | 939K SFT + 425K DPO | 从 2333 万条指令池中筛选通用、数学（OpenMathInstruct 2 / NuminaMath-TIR）、代码、安全拒答与多语言对话——对齐指令遵循与偏好 |

![OLMo 2 1124 Mix 预训练阶段完整配方表（共 3.90T tokens / 22.38T bytes）](/assets/images/olmo2-pretraining.png)

![OLMo 2 中训练阶段 Dolmino High Quality Subset 与 Dolmino Math Mix 配方表](/assets/images/olmo2-dolmino.png)

![Tulu 3 后训练阶段 SFT 与 DPO 提示词数据集分布表](/assets/images/tulu.png)

---

## 原始采集壁垒、爬虫礼貌性与法律边界

### 1. 为什么“整个互联网”不能直接抓下来？

在系统层面上，实时 Web 服务（如执行 `$ curl https://cs336.stanford.edu/` 返回的动态或静态 HTTP 响应）与可训练的静态数据集之间隔着四道工程与法律屏障：
1. **SPA 动态应用边界**：现代网站（Discord、wandb 等）依赖前端 JavaScript 状态机与 XHR/GraphQL 接口异步加载，无头浏览器渲染的算力开销是纯 HTTP GET 抓取的 $10\times \sim 100\times$。
2. **身份认证与付费墙**：社交平台（X、LinkedIn、Facebook）与严肃媒体（NYTimes）将最高质量的人类长文锁在账号鉴权后。
3. **技术反爬与速率限制**：`robots.txt`（自愿协议）、Cloudflare TLS 指纹与 CAPTCHA 挑战、IP 封禁与 QPS 限流。
4. **“同意度下降”趋势（Decline of Consent）**：自 ChatGPT 与 GPTBot 出现以来，主流高质量网站对 AI 爬虫的封锁呈指数级上升：

![C4/RefinedWeb/Dolma 源域名的 robots.txt 与 ToS 封锁演进趋势：OpenAI（25.9%）、Anthropic（13.3%）、Common Crawl（13.3%）面临的限制自 2023 年后急剧飙升](/assets/images/decline-consent.png)

当爬虫集群缺乏分布式限流与**礼貌策略（Politeness Policy）**时，即使只是工程调度失误，也会对目标站点造成等同于 DDoS 攻击的后果，直接引发社区联合封杀：

![2024 年 7 月 iFixit 与 Read the Docs 公开指责 Anthropic 爬虫 24 小时内请求百万次导致服务器资源耗尽的推文截图](/assets/images/anthropic-crawling.png)

<div class="callout" markdown="1">
<strong>系统工程规范：分布式爬虫的 Politeness 调度</strong><br/>
工业级爬虫（如 Common Crawl 使用的 Apache Nutch）绝不允许多个 Worker 并发猛击同一域名。标准实现是<strong>按二级域名（eTLD+1）对 URL 队列做一致性哈希分片（Consistent Hashing）</strong>，确保同一站点由固定 Worker 负责，并对每个域名维护独立的<strong>令牌桶（Token Bucket）</strong>与自适应退避（尊重 <code>Crawl-delay</code> 与 HTTP 429/503 响应头），将单站请求间隔控制在数秒级，同时依靠百万级独立域名横向并发维持整体吞吐。
</div>

### 2. 版权判例红线：获取合法性 $\neq$ 训练合法性

从美国《1976 年版权法》及 2025 年最新司法判例（*Bartz v. Anthropic*、*Kadrey v. Meta*）中，系统工程师必须提取出两条不可逾越的工程合规红线：
1. **默认全版权假设**：只要内容“固定在有形媒介中”（哪怕是个人博客），无需注册（注册仅是起诉前置条件，费用 65 美元）即自动享有版权，保护期达 75 年以上。仅当满足**明确许可（License）**或**合理使用（Fair Use 四要素）**时方可使用。
2. **禁止影子图书馆与盗版镜像**：在 *Authors v. Anthropic* 案中，法院虽在简易判决中认定**训练模型本身属于合理使用**，但明确裁定**从盗版库获取图书副本不构成合理使用**（哪怕未用于训练或事后花钱补买实体书扫描亦难豁免），最终迫使 Anthropic 支付 **15 亿美元**和解；*Books3*（19.6 万本盗版书）亦因同样原因全网下架。
3. **ToS 优先于 CC 协议的叠加陷阱**：即使视频/文章标记了 Creative Commons 协议，若承载平台（如 YouTube）的 ToS 禁止批量下载，自动化爬取仍构成违约。

**纯粹宽松许可语料的上限测试（CommonPile）**：2025 年的 **CommonPile** 尝试完全剔除合理使用争议，仅聚合明确具备宽松许可或进入公有领域的 **8 TB** 数据（Stack v2、USPTO/法律文献、Wikimedia、peS2o/PubMed/arXiv、公有领域图书等），训练出 **Comma v0.1-1T**：

![CommonPile 8 TB 许可合规语料各领域构成图（对数纵轴）：代码（4775 GB）与政府法律文献（1172 GB）占绝对主力](/assets/images/commonpile.png)

![Comma v0.1-1T 与 LLaMA、MPT、RPJ-INCITE 及 Qwen3 在 11 项基准上的性能对比：在同体量开源基线中表现优异，但受限于合规 Token 总量，仍与 36T tokens 训练的 Qwen3 存在明显差距](/assets/images/comma-results.png)

同时需警惕三大合规暗礁：**许可洗白（License laundering）**（第三方擅自给盗版内容贴上 MIT/CC 标签）、**集合许可不穿透**（如 Dolma 的 ODC-By 许可不代表其中单条网页已被授权）、以及**合成数据传染**（由无许可数据训练出的大模型生成的合成数据是否合法仍存争议）。

---

## 底层剖析：WARC vs WET 与 HTML 抽取退化机制

Common Crawl 每月抓取 30–50 亿网页（例如 2026 年 4 月存档含 21.9 亿页、372.2 TB），对外分发两种核心格式：**`.warc.gz`** 与 **`.warc.wet.gz`**。早期语料（如 C4）贪图省事直接读取 WET 文件，而从 The Pile（`jusText`）、RefinedWeb（`trafilatura`）到 FineWeb、DCLM（`resiliparse`），现代管线**无一例外全部回退到从原始 WARC 出发自行解析 HTML**。

### 为什么 WET 会系统性毁掉高价值知识？

`WET`（WARC Encapsulated Text）是 Common Crawl 官方通过通用纯文本提取器预生成的快照，其本质是一个**结构有损、语义盲区的批处理过程**：

| 网页结构要素 | 原始 WARC (HTML DOM) | Common Crawl WET（有损纯文本） | 对后续清洗与 LM 预训练的致命危害 |
| :--- | :--- | :--- | :--- |
| **数学公式** | `<math>`、`<script type="math/tex">` 或 `<sup>2</sup>` | 剥离标签或丢失上下标层级 | `x^{2} + \frac{a}{b}` 退化为 `x2 + ab` 或完全丢失，直接破坏模型数学推理基底 |
| **代码块与缩进** | `<pre><code class="language-python">...</code></pre>` | 折叠连续空格与换行，且混入 UI 按钮文字（如 `Copy`） | Python 缩进崩溃、语法边界消失，且 C4 类规则易误判代码为乱码而整页丢弃 |
| **HTML 表格** | `<table><tr><th>...</th><td>...</td></tr></table>` | 单元格横向/纵向强行拼接为孤立短行 | 丢失二维行列关系，并因缺乏句末标点而被“句末标点过滤规则”大规模误杀 |
| **导航与页脚噪声** | `<nav>`、`<footer>`、`<aside>` 语义隔离 | 与正文平等输出 | 页脚版权声明、菜单链接大量混入正文，污染 n-gram 统计与 KenLM 困惑度评分 |

DCLM 论文在严格受控的消融实验中直接量化了这一差距——仅仅是将输入源从 WET 换成基于原始 WARC 的现代化抽取器，模型在下游核心基准（CORE）上的得分就暴涨了 **3.4 ~ 3.8 个百分点**：

![DCLM 文本抽取器消融对比表：WET files 在 CORE 上仅得 20.7 分，而从 WARC 使用 resiliparse（24.1 / EXTENDED 13.4）和 trafilatura（CORE 24.5 / 12.5）均实现显著跃升](/assets/images/dclm-wet.png)

### 主流 HTML 抽取器工程对比与 WARC 检查脚本

| 抽取引擎 | 底层实现与核心算法 | 速度与内存开销 | 正文保真度特征 | 代表使用者 |
| :--- | :--- | :--- | :--- | :--- |
| **Resiliparse** | C++ / Cython 绑定 `lexbor` HTML5 解析器 | **极快（毫秒级/页）**，适合百亿页级大规模扫描 | 基于 DOM 块级密度启发式，保留行结构极佳，EXTENDED 综合表现最优（13.4） | **DCLM-pool** (240T tokens) |
| **Trafilatura** | Python + `lxml`（结合 XPath 规则、文本密度与正文树剪枝） | 较慢（约比 Resiliparse 慢 $5\times \sim 10\times$） | 对主文章正文与表格去噪最干净，CORE 基准最高（24.5） | **RefinedWeb**、**FineWeb** (15T) |
| **jusText** | 基于停用词密度（Stopword density）与链接密度的段落分类 | 中等 | 召回率更高（保留更多有效长段落，减少过度剪枝） | **The Pile**、**Nemotron-CC** |

下面的 Python 检查脚本展示了如何在同一份原始 `.warc.gz` 记录上实时比对 `WET` 风格纯文本剥离与 `resiliparse` / `trafilatura` 的抽取差异（包括代码块缩进与公式标签的留存检查）：

```python
from fastwarc.warc import ArchiveIterator, WarcRecordType
from resiliparse.extract.html2text import extract_plain_text
import trafilatura

def inspect_warc_record(warc_path: str, wet_lookup: dict[str, str], limit: int = 5):
    count = 0
    with open(warc_path, "rb") as f:
        for rec in ArchiveIterator(f, record_types=WarcRecordType.response):
            ctype = rec.http_headers.get("Content-Type", "") if rec.http_headers else ""
            if "text/html" not in ctype.lower():
                continue
            uri = rec.headers.get("WARC-Target-URI", "")
            raw_html = rec.reader.read().decode("utf-8", errors="replace")

            # 1. Resiliparse (DCLM 方案：高性能 C++ DOM 解析)
            txt_resili = extract_plain_text(raw_html, main_content=True, preserve_formatting=True)
            # 2. Trafilatura (FineWeb/RefinedWeb 方案：高精度正文树剪枝)
            txt_trafi = trafilatura.extract(raw_html, include_tables=True, include_formatting=True) or ""
            # 3. 对比官方 WET（若提供对照字典）
            txt_wet = wet_lookup.get(uri, "<N/A>")

            print(f"[URI] {uri}")
            print(f"  Raw HTML: {len(raw_html):,} chars | Resiliparse: {len(txt_resili):,} | Trafilatura: {len(txt_trafi):,} | WET: {len(txt_wet) if txt_wet != '<N/A>' else 0:,}")
            count += 1
            if count >= limit:
                break
```

<div class="callout" markdown="1">
<strong>工程准则：宁可多花 CPU 解包 WARC，绝不用预生成的 WET</strong><br/>
在大规模预训练基础设施中，解析 372 TB 的单月 WARC（以 <code>resiliparse</code> 每核约 50–100 MB/s 计，千核集群数小时即可扫完）所消耗的纯 CPU 成本，与后续万卡 GPU 集群数千万美元的训练算力相比几乎可以忽略不计；却能直接换来 +3.8 个点的基准收益与数学/代码结构的完整保留。
</div>

---

## 端到端数据流水线架构与留存漏斗

将原始互联网快照转化为可送入 Transformer 的高纯度 Token 序列，需要一条由**抽取、规则清洗、去重、模型筛选与领域分层**构成的流水线。下图展示了现代工业级管线（融合 FineWeb、DCLM 与 Nemotron-CC 设计）的数据流与典型文档留存比例：

```text
  [Common Crawl S3: ~240T Tokens / 数百亿 WARC 网页]
                         │
                         ▼
  ┌────────────────────────────────────────────────────────┐
  │ 1. HTML → 正文抽取 (Resiliparse / Trafilatura / jusText)│
  └────────────────────────────────────────────────────────┘
                         │
                         ▼
  ┌────────────────────────────────────────────────────────┐
  │ 2. URL 黑名单过滤 (-0.8%) & 语种识别 FastText (-50.8%) │
  │    • 剔除成人/垃圾域名；保留目标语言 p(en) > 0.65       │
  └────────────────────────────────────────────────────────┘
                         │
                         ▼
  ┌────────────────────────────────────────────────────────┐
  │ 3. 启发式清洗 (Gopher + C4 + Repetition/Length 规则)   │
  │    • 剔除词移除率异常、行重复、短文档 → 仅剩 ~19.9% 文档 │
  └────────────────────────────────────────────────────────┘
                         │
                         ▼
  ┌────────────────────────────────────────────────────────┐
  │ 4. 大规模去重 (Bloom Filter 精确/段落去重 + MinHash LSH)│
  │    • 移除镜像站/模板重复 (-6.2%) + PII 邮箱/IP 脱敏      │
  │    • 剩余独立高质量文档：~13.7%                          │
  └────────────────────────────────────────────────────────┘
                         │
           ┌─────────────┴─────────────┐
           ▼ (路线 A: 严苛精选)         ▼ (路线 B: 分类集成 + 合成扩增)
  ┌─────────────────────┐     ┌──────────────────────────────┐
  │ DCLM FastText 过滤   │     │ Nemotron-CC 集成与改写        │
  │ (OH-2.5+ELI5 vs RW) │     │ • 340B 蒸馏教育评分 + DCLM    │
  │ 丢弃 90% → 仅留 1.4% │     │ • 低质文本 LM 重写 / 高质生 QA│
  │ → DCLM-Baseline 3.8T│     │ → Nemotron-CC 6.3T (HQ 1.1T) │
  └────────┬────────────┘     └──────────────┬───────────────┘
           └─────────────┬───────────────────┘
                         ▼
  ┌────────────────────────────────────────────────────────┐
  │ 5. 领域分层混合 (Domain Stratification & Mixing)       │
  │    Web + Code (Stack v2) + Papers (arXiv/peS2o) +      │
  │    Math (OpenWebMath/AlgebraicStack) + Wiki + Books    │
  └────────────────────────────────────────────────────────┘
```

---

## PB 级语料规模算术与硬件存储账本

在规划分布式存储集群、数据加载器（DataLoader）吞吐与网络带宽时，必须精确掌握 **Tokens $\leftrightarrow$ Bytes** 的底层换算规律：

### 1. 经典经验换算：$15\text{T tokens} \approx 60\text{ TB}$ 原始 UTF-8 文本

对于标准英文自然语言文本，经过 Byte-level BPE（如 GPT-2/Llama 3/Tiktoken 词表 32K–128K）分词后，**平均每个 Token 约对应 $4\text{ bytes}$（约 0.75 个英文单词）**。因此，类似 Llama 3 / FineWeb 的 **15T tokens** 语料对应的原始纯文本规模为：

$$15 \times 10^{12}\text{ tokens} \times 4\text{ bytes/token} = 60 \times 10^{12}\text{ bytes} = 60\text{ TB（原始 UTF-8 文本）}$$

当分词完成后，若以 `uint32`（4 字节/Token）存储 Token ID 序列，磁盘占用恰好也是 $60\text{ TB}$；若词表 $\le 65{,}536$ 或 $\le 131{,}072$（如使用 `uint16` 存储 2 字节/Token 或 `uint32`），则预分词二进制文件（`.bin` / `.npy`）为 **30 TB（`uint16`）或 60 TB（`uint32`）**。

### 2. 分领域实测 Bytes/Token 校准（源自 OLMo 2 1124 Mix）

不同领域文本的 BPE 压缩率差异极大。直接对 `olmo2-pretraining.png` 的精确统计表格做除法，可以得到非常真实的工程参考系数：

| 数据源 | 领域类型 | Token 数 | 原始字节数（Bytes） | 实测 Bytes/Token | 物理与分词原因解析 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **arXiv** | STEM 论文（LaTeX） | 20.8 B | 77.2 B | **3.71 B/tok** | LaTeX 命令、数学符号、单字符变量密集，子词切分碎片较多 |
| **OpenWebMath** | 数学网页 | 12.2 B | 47.2 B | **3.87 B/tok** | 数学公式与普通英文混排，压缩率接近学术论文 |
| **Algebraic Stack** | 数学证明代码 | 11.8 B | 44.0 B | **3.73 B/tok** | Lean/Isabelle/SymPy 等形式化代码符号密度极高 |
| **Wikipedia** | 百科文本 | 3.7 B | 16.2 B | **4.38 B/tok** | 规范的标准英语散文，接近经典 $4\sim 4.5\text{ B/tok}$ 基准 |
| **StarCoder** | 通用源码 | 83.0 B | 459 B | **5.53 B/tok** | 标识符、常见关键字与多空格缩进被 BPE 高效合并（若词表含空格合并规则） |
| **DCLM-Baseline** | 清洗后网页 | 3.71 T | 21.32 T | **5.75 B/tok** | 网页长尾字符、多字节 UTF-8 符号与特殊格式推高单 Token 字节数 |
| **OLMo 2 总计** | 全混合语料 | **3.90 T** | **22.38 T** | **5.74 B/tok** | 综合网页占 95% 以上的典型大模型字节密度 |

这一校准提醒我们：**工程规划不能死记 `4 B/tok`**——对于以网页为主的现代混合语料，实际 UTF-8 原始文本通常达到 **$5.5\sim 5.8\text{ B/token}$**（即 15T tokens 的实际原始文本体积可达 **85 TB** 左右），而数学与 LaTeX 语料则只有 **3.7–3.9 B/token**。

---

## 现代预训练语料四大范式横评：Token 质量 vs 体量

从 2019 年 C4 诞生至今，Common Crawl 的过滤哲学经历了三次大转折：**“纯人工启发式规则” $\to$ “完全避开 ML 分类器防偏见” $\to$ “轻量模型强力精选” $\to$ “集成评分 + LLM 合成改写扩增”**。

| 数据集 | 发布年份 | 核心提取与过滤范式 | 规模（Tokens） | 核心工程洞察与权衡 |
| :--- | :--- | :--- | :--- | :--- |
| **C4** (T5) | 2019 | WET + 纯规则（标点结尾、$\ge 5$ 词/行、去 `{`、敏感词表） | 156 B | 奠定规则去噪基石，但误杀大量代码、表格与非规范优质文本 |
| **The Pile** | 2021 | WARC + `jusText` + 22 个人工策展专业域 | ~275 B (825 GB) | 证明多领域多样性（PubMed/arXiv/StackExchange/GitHub）的巨大价值 |
| **RefinedWeb / FineWeb** | 2023–2024 | WARC + `trafilatura` + Gopher/C4 规则 + MinHash 去重 + PII 脱敏 | 600B / **15 T** | 主张“避开模型过滤以防分布偏差”，以极致规则与去重提供最大规模公开网页基座 |
| **Dolma** | 2024 | 多源（CC + peS2o + Reddit + 代码）+ 规则 + Jigsaw 毒性 + Bloom filter | **3 T** | 首次以全开源高速 Rust 工具链完整透明化 TB 级流水线 |
| **DCLM-Baseline** | 2024 | WARC + `resiliparse` + 启发式 + Bloom 去重 + **FastText 模型精选** | **3.8 T**（自 240T 池） | 证明高质量分类器超越一切人工规则，但丢弃率高达 **98.6%**（文档级） |
| **Nemotron-CC** | 2024 | WARC + `jusText` + **340B 蒸馏/DCLM 集成 + LLM 改写合成** | **6.3 T**（HQ **1.1 T**） | 以高召回抽取 + 合成提纯打破“过度过滤导致 Token 枯竭”的死结 |

### DCLM 的“1.4% 极简漏斗”与 FastText 胜出之谜

DCLM（[arXiv:2406.11794](https://arxiv.org/abs/2406.11794)）的桑基漏斗直观展示了从全网原始爬取到顶级语料的残酷淘汰率：

![DCLM-Pool 到 DCLM-Baseline 的文档淘汰漏斗：启发式清洗保留 19.9%，Bloom 去重后剩 13.7%，FastText 质量分类器仅放行 1.4%](/assets/images/dclm-filter.png)

更令人惊讶的是 DCLM Table 4 的横向评测结果：训练一个极轻量的 **fastText 线性分类器**（正例为 20 万条 `OpenHermes-2.5` + `ELI5`，负例为 20 万条 `RefinedWeb`），不仅速度比调用大模型打分（AskLLM）或计算全量困惑度快数个数量级，效果还全面夺冠：

![DCLM Table 4 质量过滤方法对比：fastText (OH-2.5 + ELI5) 在 CORE (30.2) 和 EXTENDED (15.4) 上全面击败 PageRank、SemDedup、BGE、AskLLM 与 Perplexity 过滤](/assets/images/dclm-quality.png)

**为什么“简单的 FastText + 优质正样本”能赢过复杂模型？**
1. **正样本分布精准命中推理与教学风格**：`OpenHermes-2.5`（GPT-4 生成的多步指令与推理轨迹）和 `ELI5`（人类用清晰逻辑向好奇者解释复杂原理的问答）天然富含高信息密度、连贯因果阐述与结构化表达；而早期 CCNet/GPT-3 以 Wikipedia 或 WebText 作为正例，偏重百科/新闻体裁，对现代推理与指令对齐的迁移增益不如 OH-2.5 + ELI5。
2. **n-gram 词袋的超高吞吐**：fastText 的子词/word n-gram 线性投影几乎不消耗 GPU，使得团队能够在**240T tokens 的全量 DCLM-pool** 上无损扫描并只取 Top ~10%（相对去重后），这种“**从超大池子里做极窄 Top-K 采样**”的红利远超“在小池子里用重模型精挑细选”。

### Nemotron-CC：如何破解“高质量 Token 枯竭危机”？

DCLM 与 FineWeb-Edu 虽然极强，但动辄丢弃 90% 以上的有效英语网页。当 Llama 3 需要 **15T tokens**、Qwen3 需要 **36T tokens** 时，如果只保留 1.4%–10% 的网页，即便扫遍整个 Common Crawl 历史存档也不够一次 Epoch 训练！**Nemotron-CC** 给出了系统性的破局路线：
1. **源头止损**：从 `trafilatura` 换成高召回的 `jusText`，防止有用长段落被过早裁剪。
2. **双分类器集成**：结合 `Nemotron-340B-instruct` 蒸馏的教育打分器与 `DCLM` 分类器，减少单模型偏好造成的盲区误杀。
3. **LLM 合成改写（Rephrasing）**：把本来因为行文杂乱、格式破碎而被丢弃的低质但含知识网页，交给语言模型重写为逻辑清晰的标准教材/百科或问答对（QA pairs），**把原本要丢弃的“废矿渣”重新冶炼成高品位 Token**。

![Nemotron-CC 下游 10 项基准均值对比：Nemotron-CC（57.8）与 Nemotron-CC-HQ（60.1）全面超越 FineWebEdu（53.2）与 DCLM（57.0），MMLU 跃升至 59.0](/assets/images/nemotron-results.png)

<div class="callout" markdown="1">
<strong>核心权衡法则：过滤阈值与合成算力的帕累托前沿</strong><br/>
当预训练算力相对有限（例如 1B–7B 模型训练 300B–1T tokens）时，直接取 <strong>DCLM-Baseline / Nemotron-CC-HQ</strong> 这种 Top 1%–10% 的极高纯度子集是性价比最优解；而当训练超大规模过训练模型（15T–36T tokens）时，纯过滤必然撞上 Token 数量上限，必须引入 <strong>Nemotron-CC 式的跨分类器集成 + LLM 改写扩增</strong>（用可控的推理侧 FLOPs 换取可再生的训练 Token 供给）。
</div>

---

## 专项数据工程：代码 PR 线性化与学术语料清理

网页之外，**代码与数学/学术语料**是决定大模型逻辑推理与工程能力上限的“高能燃料”。

1. **GitHub 克隆去重的恐怖冗余（The Stack v1 $\to$ v2）**：
   - The Stack v1 从 1.37 亿个仓库下载了 **510 亿个文件**，经文件哈希与 MinHash + Jaccard 去重后仅剩 **50 亿个唯一文件**（**超过 90% 的 GitHub 文件是跨仓库拷贝、Fork 或模板副本！**）。如果不做严格去重，模型会在重复的 LICENSE 文本和 boilerplate 代码上浪费大量梯度更新。
   - **The Stack v2** 进一步超越了静态单文件，将 **GitHub Pull Requests（PR）** 的树状结构线性化为带控制标签的序列，让模型学习“代码如何根据评审意见一步步被修改”：

![The Stack v2 PR 基础代码与 Diff 线性化格式（上）：用标签串联标题、状态、仓库、修改前文件内容与 diff_hunk](/assets/images/stackv2-pr1.png)

![The Stack v2 PR 评审与行内评论线性化格式（下）：编码审稿人意见、审核状态（approved/rejected）与具体代码行号上下文](/assets/images/stackv2-pr2.png)

   - 此外，Stack v2 将 Nim 等低资源编程语言源码与编译得到的 **LLVM IR** 中间表示配对训练，借助 C/Rust/C++ 等高资源语言共享同一套 LLVM 后端语义，实现了跨语言的底层语义迁移。

2. **arXiv 与 Wikipedia 的隐蔽陷阱**：
   - **arXiv LaTeX 清理（LLaMA 经验）**：直接解析 PDF 会毁掉多栏排版与公式，必须使用 S3 上的 **LaTeX 源码**，同时剥离 `%` 注释（常含作者吐槽或草稿废话）、**内联展开用户自定义 `\newcommand` 宏**（否则模型看到满篇未定义宏名会丧失语义），并剔除冗余的 `.bbl` 参考文献列表。
   - **Wikipedia 定时投毒窗口**：虽然官方周期性提供干净 Dump，但恶意攻击者完全可以在 Dump 快照截取前几分钟提交恶意破坏编辑，抢在维基管理员回滚前混入离线训练集——因此高质量源仍需配合毒性检测与异常变动监控。

---

## 深度推导与工程自测练习

{% details 练习 1：PB 级语料规模与 Bytes/Token 实测账本推导 %}
**问题**：  
某研究团队计划构建一个对标 Llama 3 的 **15T tokens** 预训练语料库，采用类似 **OLMo 2 1124 Mix** 的领域配比（其中 95% 为清洗后网页，5% 为代码、数学与学术论文）。  
1. 按行业经典经验值 $4\text{ bytes/token}$ 估算，15T tokens 对应多少 TB 的原始 UTF-8 纯文本？如果改用 `olmo2-pretraining.png` 中的实测字节密度（$5.74\text{ bytes/token}$），实际原始文本容量是多少？  
2. 若该团队从类似 **DCLM-pool**（原始抽取后 **240T tokens**）起步，按照 DCLM 的文档留存漏斗（启发式保留 19.9% $\to$ Bloom 去重后剩 13.7% $\to$ FastText 筛选后剩 1.4%），请问这 240T tokens 原始纯文本池（按 $5.75\text{ B/tok}$ 计）的体量是多少 PB？假设原始未解压 WARC HTML 体积是抽取后纯文本的 $6\times$、gzip 压缩比为 $4:1$，需要准备多大的 S3 对象存储来存放原始 `.warc.gz`？

**参考解答**：
1. **原始纯文本容量计算**：
   - 按经典英文散文估算（$4\text{ B/tok}$）：
     $$15 \times 10^{12}\text{ tokens} \times 4\text{ bytes/token} = 60 \times 10^{12}\text{ bytes} = 60\text{ TB}$$
   - 按 OLMo 2 混合语料实测均值（$22.38\text{ TB} / 3.90\text{ T tokens} = 5.74\text{ B/tok}$）：
     $$15 \times 10^{12}\text{ tokens} \times 5.74\text{ bytes/token} = 86.1 \times 10^{12}\text{ bytes} = 86.1\text{ TB}$$
   - 工程启示：切勿按 4 B/tok 采购或预留多副本中间落盘存储，网页混合语料的实际 UTF-8 体积通常高出 $43\%$ 左右。

2. **DCLM-pool 级联存储估算**：
   - 240T tokens 抽取后纯文本规模：
     $$240 \times 10^{12} \times 5.75\text{ B} = 1.38 \times 10^{15}\text{ bytes} = 1.38\text{ PB（未压缩纯文本）}$$
   - 未压缩原始 HTML WARC 体量（$6\times$ 膨胀）：
     $$1.38\text{ PB} \times 6 = 8.28\text{ PB}$$
   - gzip 压缩后的 `.warc.gz` 对象存储需求（$4:1$ 压缩）：
     $$8.28\text{ PB} / 4 = 2.07\text{ PB}$$
   - 对应到前文数据：单次 Common Crawl（如 2026 年 4 月）约为 372.2 TB（~0.37 PB），跨 ~6–10 个月度存档即可构成约 2 PB 级 `.warc.gz` 原始池（实际上 DCLM-pool 汇总了横跨多年的数十个 CC 快照）。
{% enddetails %}

{% details 练习 2：WARC vs WET 损毁分析与 C4 规则误杀机制定位 %}
**问题**：  
某网页包含如下一段技术博客 HTML：
```html
<nav>Home | Docs | Pricing | Login</nav>
<article>
  <h2>Gradient Norm Derivation</h2>
  <p>The squared L2 norm is computed as:</p>
  <math><msup><mi>g</mi><mn>2</mn></msup></math>
  <pre><code>def grad_norm(params):
    return sum(p.grad.pow(2).sum() for p in params) ** 0.5</code></pre>
  <table>
    <tr><th>Layer</th><th>FLOPs</th></tr>
    <tr><td>Attention</td><td>4.2e12</td></tr>
  </table>
</article>
<footer>Copyright 2025 Example Corp. Terms of Use apply.</footer>
```
请逐步分析：  
1. 若直接读取 Common Crawl `.warc.wet.gz` 并套用 **T5 C4 清洗规则**（保留以标点结尾且 $\ge 5$ 词的行、移除含 `{` 或 `terms of use` 的页面），这段高价值技术博客为什么几乎肯定会被**整页丢弃或严重残缺**？  
2. 从原始 `.warc` 使用 `trafilatura` / `resiliparse`（配合结构感知处理）能如何挽救该文档，进而解释 `dclm-wet.png` 中高达 3.8 个点的基准分差？

**参考解答**：
1. **WET + C4 规则的双重绞杀过程**：
   - **样板噪声触发整页误杀**：WET 没有语义标签剪枝能力，会把 `<footer>Copyright 2025 Example Corp. Terms of Use apply.</footer>` 原样保留进文本流。T5 C4 规则明确规定“页面中只要出现 `terms of use` 就整页丢弃”，导致整篇高质量技术推导仅因页脚模板而瞬间蒸发！
   - **代码块与表格行级过滤**：即便没有页脚，WET 将 `<nav>`、`<h2>`、`<table>` 的短语输出为不以句号结尾的独立短行（如 `Home | Docs | Pricing | Login`、`Layer FLOPs`、`Attention 4.2e12`），以及缩进丢失的 Python 代码行，全部不满足“以标点结尾且 $\ge 5$ 词”，被逐行剔除；若博客其他代码片段包含花括号 `{`（如字典推导式或 C++/JS），C4 也会直接丢弃整页。
   - **公式语义破损**：`<math><msup><mi>g</mi><mn>2</mn></msup></math>` 在 WET 中通常被扁平化为 `g2` 甚至直接丢失，模型学不到正确的数学幂次结构。
2. **WARC 原生抽取的挽救机制**：
   - `trafilatura` / `resiliparse` 通过识别 `<nav>`、`<footer>` 的高链接密度与 DOM 语义角色，**先剔除页眉页脚**（避免触发 `terms of use` 误杀，并显著提高正文信噪比）。
   - 在 `<article>` 子树内，`resiliparse`（`preserve_formatting=True`）和 `trafilatura`（`include_tables=True`）保留代码块换行缩进与表格边界，从而向模型提供完整的代码语法与数学结构——这正是 DCLM 消融实验中从 WET（20.7）切换到 WARC 抽取器（24.1–24.5）获得显著收益的直接微观原因。
{% enddetails %}

{% details 练习 3：“高质量 Token 墙”与三阶段算力-数据配比核算 %}
**问题**：  
假设你正在规划一个类似 **Qwen3（36T tokens 训练量）** 的前沿模型预训练任务，且要求避免过度重复同一份网页数据（假设同一份清洗后网页最多安全重复 $4\text{ epochs}$）。  
1. 至少需要多少 **独立不重复的高质量网页 Token（Unique Tokens）** 才能支撑 36T tokens 的训练预算？  
2. 如果你采用 DCLM-Baseline 的纯过滤路线（从 240T tokens 原始池中过滤出 **3.8T tokens**），在严格不超过 4 epochs 重复的前提下，最多只能提供多少有效训练 Token？与 36T 的目标还差多少？  
3. 结合 **Nemotron-CC** 与 **OLMo 2（Pre-training $\to$ Mid-training）** 的工程实践，阐述当代实验室是如何填补这一巨大 Token 缺口的？

**参考解答**：
1. **所需独立高质量 Token 下限**：
   $$\text{Unique Tokens}_{\min} = \frac{36\text{T}}{4} = 9\text{T unique tokens}$$
   （若考虑部分学术/代码高质量数据可重复更多轮，网页主干池仍需约 $8\text{T}\sim 10\text{T}$ 级独立高质量 Token。）
2. **纯 DCLM 过滤路线的供给缺口**：
   - DCLM-Baseline 仅含 $3.8\text{T}$ 独立 Token。即便全部重复 $4$ 个 Epoch：
     $$3.8\text{T} \times 4 = 15.2\text{T tokens}$$
   - 距离 $36\text{T}$ 的目标尚有 **$36\text{T} - 15.2\text{T} = 20.8\text{T}$ 的巨大算力-数据缺口**（这也是为什么不能无限收紧过滤阈值到只剩 1.4%）。
3. **现代工程填补缺口的两大策略**：
   - **策略 A（分层退火：OLMo 2 / FineWeb + Dolmino 范式）**：前期 Pre-training 放宽阈值，使用体量更大但纯度中等的基座池（如 FineWeb **15T** 或中等过滤档位的网页语料，4 epochs 即可提供 60T 预算）完成基础分布学习；直到学习率进入退火/中训练（Mid-training）阶段，再集中注入最顶级的 **DCLM Top 7%（752B）+ 数学/代码/学术精选集**（`olmo2-dolmino.png`），兼顾“吃饱”与“吃好”。
   - **策略 B（合成改写扩增：Nemotron-CC 范式）**：不再直接丢弃占比 90% 的“中等/低格式网页”，而是采用 **高召回抽取（`jusText`）+ 分类器集成**先保住基数（6.3T），再利用 LLM 将原本格式杂乱但含知识的网页**改写提纯（Rephrasing）**为新表达，或基于高质量网页衍生出 QA/摘要等新视角 Token——相当于利用推理算力把“不可重复的低质废料”转化为可安全训练的高质新 Token。
{% enddetails %}
