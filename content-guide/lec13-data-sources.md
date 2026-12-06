前 11 讲解决了“给定数据时如何高效训练模型”，第 12 讲确立了评测基准与防污染边界；从本讲（Lecture 13: Data I）与下一讲（[Lecture 14](../lec14-data-processing/)）开始，核心转向决定模型能力上限的第一变量——**应当使用什么数据训练，以及这些数据从何而来**。

在 [Lecture 9](../lec09-scaling-laws-isoflop/) 与 [Lecture 11](../lec11-scaling-laws-mup/) 的缩放规律下，推理感知的过训练（Over-training）已将 Token 与参数之比 $D/N$ 从 Chinchilla 的 $20\times$ 推高至 $200\times \sim 1000\times$。当架构与并行系统高度趋同，**高信噪比、低冗余、法律合规 Token 的绝对供给量 $D$** 已取代算力成为最难突破的系统瓶颈。本精学版按“**训练漏斗与保密动因 → 采集壁垒与版权红线 → 四大原始源与 WARC/WET 底层解析 → 2019–2026 语料范式演进 → PB 级存储账本与 Token 墙定量推导 → 代码与学术专项工程**”六条主线展开。

---

## 一、为什么数据是唯一的长尾壁垒？三阶段训练漏斗

在现代大模型技术栈中，Transformer 变体（RMSNorm、SwiGLU、RoPE、GQA/MLA）、并行策略（TP/PP/FSDP）与训练框架大多已公开透明，唯独**预训练数据配方**被严格保密。以开放权重模型 **Llama 3**（[arXiv:2407.21783](https://arxiv.org/abs/2407.21783)）为例，论文详尽披露了架构与训练基础设施，但数据章节仅一笔带过：

![Llama 3 第 3.1 节 Pre-Training Data 原文截图：仅笼统提及截至 2023 年底的多源数据、去重清洗与 PII/成人域名过滤，完全隐去具体数据源与采样权重](/assets/images/llama3-data.png)

工业界对数据秘而不宣的底层原因有两点：
1. **商业竞争动态**（Competitive dynamics）：当架构与算力效率收敛后，数据质量直接拉开模型代差。
2. **版权法律责任**（Copyright liability）：披露具体书库或站点会直接暴露诉讼敞口。

基础模型兴起前，数据工作意味着为监督学习密集标注样本标签；如今人工标签减少，但**策展**（Curation）与**清洗**（Cleaning）的工程比重反而剧增。与可复用的架构或分布式通信库不同，数据本质上是**长尾问题**（Long-tail problem）——边缘噪声形态无穷无尽，质量上限直接随人力投入与工程精细度扩展。

### 训练三阶段与数据流向

现代大语言模型训练通常分为三个阶段（工程实践中边界常重叠，或细分更多阶段）：

1. **预训练**（Pre-training）：在海量原始文本（如全网文档）上学习语言分布与广谱世界知识。
2. **中训练**（Mid-training）：在学习率退火期定向注入高密度的精选网页、论文、代码与合成数学，拉升推理与长上下文能力。
3. **后训练**（Post-training）：通过对话轨迹（SFT）与偏好优化或强化学习（DPO/RLVR，详见 [Lecture 15](../lec15-post-training-sft-rlhf/)、[Lecture 16](../lec16-rlvr-grpo/)）对齐人类指令与推理行为。

贯穿全周期的核心规律只有一个：**从“大规模、低质量”的单向漏斗，逐步收敛到“小规模、高质量”**。行业术语中，完成预训练与中训练的权重称为**基础模型**（Base model），完成后训练的称为**指令/对话模型**（Instruct/chat model）。近年来，越来越多机构不再公开基础模型（例如 `Qwen3.5-397B-A17B` 仅发布指令版）。

以 AI2 完全开源的 **OLMo 2**（[arXiv:2501.00656](https://arxiv.org/abs/2501.00656)）与 **Tulu 3**（[arXiv:2411.15124](https://arxiv.org/pdf/2411.15124)）为例，三阶段数据体量与纯度演化一目了然：

| 训练阶段 | 代表配方 | Token / 样本规模 | 核心组成与工程目标 |
| :--- | :--- | :--- | :--- |
| **1. Pre-training** | OLMo 2 1124 Mix | **3.90T tokens**（22.38T bytes / 3.08B 文档） | DCLM-Baseline 网页（3.71T）、StarCoder 代码（83.0B）、peS2o 论文（58.6B）、arXiv（20.8B）、OpenWebMath（12.2B）、Algebraic Stack（11.8B）、Wikipedia（3.7B）——奠定广谱语言与知识底座 |
| **2. Mid-training** | Dolmino HQ + Math Mix | **832.6B + 10.7B tokens**（710.8M + 21.4M） | 精选 DCLM Top 7%（752B）、peS2o（58.6B）、FLAN 指令（17.0B）、Wikipedia（3.7B）、Stack Exchange（1.26B）及 TinyGSM-MIND（6.48B）/ MathCoder2 Synthetic（3.87B）/ TuluMath（230M）——退火期拔高推理密度 |
| **3. Post-training** | Tulu 3 (SFT + DPO) | **939K SFT + 425K DPO**（自 23.33M 池筛选） | 涵盖通用对话、知识召回、数学推理（OpenMathInstruct 2 / NuminaMath-TIR）、代码、安全拒答、多语言（Aya）与精确指令遵循——对齐交互与偏好 |

![OLMo 2 1124 Mix 预训练阶段完整配比表：共 3.90T tokens / 22.38T bytes / 3.08B 文档，网页数据占 95% 以上](/assets/images/olmo2-pretraining.png)

![OLMo 2 中训练阶段 Dolmino High Quality Subset（832.6B）与 Dolmino Math Mix（10.7B）配比表](/assets/images/olmo2-dolmino.png)

![Tulu 3 后训练阶段 SFT 与 DPO 提示词数据分布表：从 23,327,961 条候选池中精筛出 939,344 条 SFT 与 425,145 条 DPO 样本](/assets/images/tulu.png)

---

## 二、原始采集壁垒、爬虫礼貌性与版权红线

### 1. 为什么不能“直接训练整个互联网”？

坊间常说“大模型在全互联网上训练”，较准确的说法是**公共万维网**（Public World Wide Web），但即便如此仍远非事实。万维网由无数实时在线服务器构成，例如通过命令行获取单个 HTTP 响应：

```bash
$ curl https://cs336.stanford.edu/
```

训练框架无法直接读取在线服务器，必须通过**网络爬虫**（Crawler）从种子集合（Seed set）出发，持续发现超链接并下载静态快照。而现实中全网大部分内容不可达或不可用，主要受制于四道系统与法律屏障：

| 屏障类型 | 底层机制与典型代表 | 对预训练采集的工程影响 |
| :--- | :--- | :--- |
| **动态应用内容** | 现代网站多为 SPA 应用（Discord、wandb），URL 固定不变，数据需点击、提交表单或执行前端 JS 异步加载 | 纯 HTTP GET 抓到空壳 DOM；若启用无头浏览器渲染，CPU/内存开销放大 $10\times \sim 100\times$ |
| **身份认证与付费墙** | 社交平台与严肃媒体（Facebook、X、LinkedIn、NYTimes）将高价值长文锁在账号与付费围墙花园内 | 公开爬虫完全无法触达，迫使头部实验室转向昂贵的商业授权采购 |
| **技术反爬限制** | `robots.txt`（自愿协议，如 [nytimes.com/robots.txt](https://www.nytimes.com/robots.txt)）、Cloudflare 机器人检测与 CAPTCHA、IP/地区封禁、速率限制 | 强行高频并发会触发封禁或引发全网封杀，显著压低单域名采集吞吐 |
| **法律与契约限制** | 服务条款（Terms of Service, ToS）明令禁止自动化脚本抓取；缺乏复制与训练的版权许可 | 即便技术上可下载，仍可能构成违约或版权侵权 |

**全网“同意度下降”趋势**（Decline of Consent，[arXiv:2407.14933](https://arxiv.org/abs/2407.14933)）系统追踪了 C4、RefinedWeb 与 Dolma 所含 URL 的 `robots.txt` 与 ToS 变化：自 ChatGPT 与 GPTBot 推出以来，主流高质量站点对 AI 爬虫的封锁呈指数级激增：

![2016–2025 年 C4/RefinedWeb/Dolma 源域名的 robots.txt 与 ToS 限制演进图：OpenAI（25.9%）、Anthropic（13.3%）与 Common Crawl（13.3%）面临的屏蔽比例自 2023 年后陡升](/assets/images/decline-consent.png)

如果爬虫系统缺乏严格限流，还会直接打垮目标站点基础设施、推高源站带宽成本，招致全社区反制：

![2024 年 7 月 iFixit 与 Read the Docs 公开指责 Anthropic 爬虫 24 小时发起百万次请求导致服务器资源耗尽的推文截图](/assets/images/anthropic-crawling.png)

<div class="intuition-box">
<div class="box-label">分布式爬虫工程规范 · Politeness 调度机制</div>

工业级爬虫（如 Common Crawl 底层使用的 Apache Nutch）严禁多个 Worker 并发冲击同一站点。标准架构采用**按二级域名（eTLD+1）做一致性哈希分片**（Consistent Hashing），确保同一域名下的全部 URL 固定路由至单个 Worker，并为每个域名维护独立的**令牌桶**（Token Bucket）与自适应指数退避（严格遵守 `Crawl-delay` 及 HTTP `429` / `503` 响应头）。系统将单站请求间隔压制在数秒级，依靠**百万级独立域名的横向并行**而非单站高并发来撑起总吞吐。

</div>

**影子图书馆**（Shadow Libraries，[Wikipedia](https://en.wikipedia.org/wiki/Shadow_library)）：技术上同属万维网，典型包括 **Library Genesis (LibGen)**（2019 年约 400 万册图书）、**Z-Library**、**Anna's Archive** 与 **Sci-Hub**（2022 年约 8800 万篇论文）。它们绕过 Elsevier 等出版商付费墙、通过多国镜像规避下架令与封锁；尽管存在“知识免费普及”的伦理争论，但从现行法律视角看属于明确的盗版与侵权行为。

### 2. 版权法、许可机制与 2025 司法红线

知识产权法（涵盖版权、专利、商标、商业秘密）的核心立法目标是**激励知识产品创造**。美国现行核心框架为《1976 年版权法》（溯源至 1709 年英国《安妮法令》[Statute of Anne](https://en.wikipedia.org/wiki/Statute_of_Anne)），其工程合规要点极度明确：

- **极低生效门槛**：保护客体为“固定在任何有形表达媒介中的原创作品”。1976 年法案将范围从“已发表”扩大至“已固定”，且**无需注册即自动生效**（个人博客天然受版权保护）；仅提起侵权诉讼前需登记（费用 **\$65**，[copyright.gov](https://www.copyright.gov/about/fees.html)）。保护期达 **75 年**（法定年限）后进入**公有领域**（Public domain，如莎士比亚、贝多芬作品及绝大多数 Project Gutenberg 图书）。
- **表达 vs 思想**：单纯事实汇集（如电话簿）除非在筛选编排上具创造性，否则不受保护；版权仅保护具体**表达**（Expression，如某段代码实现），不保护**思想**（Ideas，如快速排序算法本身）。
- **默认全版权推论**：互联网上几乎所有公开文本默认均受版权保护。合法使用仅剩两条通道——**获取许可**（License）或**援引合理使用**（Fair Use）。

#### 路径一：数据许可（Licenses）与服务条款叠加陷阱

从合同法角度，**许可**（License）由许可方授予被许可方，本质上是“**不起诉的承诺**”。

- **Creative Commons**（Lessig & Eldred 于 2001 年创立）：桥接公有领域与现行版权制度，支撑了 Wikipedia、OpenCourseWare、Khan Academy、Free Music Archive、3.07 亿张 Flickr 图片、3900 万张 MusicBrainz 图片与 1000 万个 YouTube 视频的开放流通。
- **商业授权采购**：前沿实验室直接付费买断高质社区语料，如 Google–Reddit、OpenAI–Shutterstock、OpenAI–StackExchange。
- **ToS 优先于 CC 协议的叠加陷阱**：即便单个作品采用 CC 许可或可主张合理使用，承载平台的 ToS 仍可施加合同禁令——例如 **YouTube 的 ToS 明确禁止批量下载视频，即便该视频标记了 Creative Commons 协议**。

#### 路径二：合理使用（Fair Use, Section 107）与标志性诉讼

美国版权法第 107 条通过**四要素**综合判定合理使用，其核心关注**语义归属与市场经济学**（版权远不止“逐字背诵”：虚构情节与角色如《哈利·波特》同样受保护，而戏仿 Parody 通常构成合理使用）：

| Fair Use 法定四要素 | 判定倾向 | 大语言模型训练的法律张力 |
| :--- | :--- | :--- |
| **1. 使用目的与性质** | 教育优于商业；**转化性**（Transformative）优于复制性 | 训练第一步即须复制数据到本地（已触发复制行为）；模型必须证明其产出高度转化，而非复制粘贴 |
| **2. 原作品性质** | 事实性优于虚构性；非创意优于高度创意 | 网页百科、代码文档风险显著低于当代畅销小说与深度新闻特稿 |
| **3. 使用数量与实质性** | 少量片段优于整部作品（如 Google Books 索引仅展示片段） | 预训练通常摄入全文，需依赖“内部统计建模不对外重现原著”作为抗辩核心 |
| **4. 对原作市场的影响** | 不替代原作商业市场者占优 | 无论版权如何界定，大模型客观上冲击作家与艺术家的既有收入市场 |

截至 2025 年，三大标志性诉讼已划出清晰的工程红线：

| 标志性案件 | 核心指控 | 关键司法进展与工程红线 |
| :--- | :--- | :--- |
| ***NYT v. OpenAI*** (2023) | 训练并能在提示下复现《纽约时报》文章 | 聚焦记忆背诵与商业新闻市场替代效应，诉讼仍在推进 |
| ***Authors (Bartz, Graeber…) v. Anthropic*** (2024) | 盗版获取数百万册图书并用于训练 | 2025 简易判决裁定：**训练本身构成合理使用，但盗版获取副本绝非合理使用**（哪怕未用于训练或事后购买实体书拆解扫描亦难豁免）；Anthropic 最终支付 **\$1.5B**（15 亿美元）和解 |
| ***Authors (Kadrey, Silverman…) v. Meta*** | 在 Llama 论文披露的图书集上训练 | 2025 简易判决裁定该案具体情形下训练属合理使用；但针对 Meta 通过 BT 种子下载盗版书（Torrenting）的指控仍在审理 |

### 3. 纯粹宽松许可的极限测试：CommonPile (2025)

既然合理使用尚无普适终局、盗版风险又极其致命，一个关键工程问题是：**仅靠明确拥有宽松许可或公有领域的数据，能否训练出有竞争力的大模型？**

**CommonPile**（[arXiv:2506.05209](https://arxiv.org/pdf/2506.05209)）聚合了 **8 TB** 全合规语料——主力为代码（4775 GB）与政府法律文献（1172 GB），辅以 Wiki（528 GB）、学术论文（370 GB）、开放网页（260 GB）、公有领域图书（244 GB）、论坛（165 GB）与教育资源（15 GB），据此训练了 **Comma v0.1-1T**：

![CommonPile 8 TB 全许可合规预训练语料构成图（对数纵轴）：代码与政府法律文献占绝对主力](/assets/images/commonpile.png)

![Comma v0.1-1T 与 LLaMA、MPT、RPJ-INCITE 及 Qwen3 在 11 项基准上的性能对比：在 1T 同体量基线中极具竞争力，但受限于合规 Token 总供给量，仍显著落后于 36T 训练的 Qwen3](/assets/images/comma-results.png)

CommonPile 同时暴露出合规工程中的三处隐蔽暗礁：
1. **许可洗白**（License laundering）：第三方擅自将受版权保护作品重新打上 MIT/CC 标签分发，自动化流水线极难甄别。
2. **集合许可不穿透**：数据集整体声明的许可（如 Dolma 的 ODC-By）**绝不自动延伸覆盖**到其中包含的单条原始网页。
3. **合成数据合规传染**：由未授权语料训练出的大模型所生成的合成文本，其法律归属目前仍处于灰色地带。

---

## 三、四大核心原始数据源与 WARC/WET 底层解析

### 1. Common Crawl：从 Apache Nutch 到 WARC vs WET

[Common Crawl](https://commoncrawl.org/)（成立于 2007 年的非营利组织）是现代预训练网页语料的绝对基座：约每月执行一次抓取，每次新增 **30–50 亿网页**，刻意平衡新旧重叠与域名多样性，历史累计已超 **3000 亿页**。作为规模参照，全网 URL 在数十亿至百亿量级，Google 搜索索引至少 **100 PB**；Common Crawl 单个 [**2026 年 4 月存档**](https://commoncrawl.org/blog/april-2026-crawl-archive-now-available)即包含 **21.9 亿网页（372.2 TB）**。

其底层基于 **Apache Nutch** 分布式架构：从至少数亿级种子 URL 队列出发，持续执行“出队 → 下载 HTTP 响应 → 解析新超链接 → 过滤入队”闭环，并由三大核心策略控制行为：
- **选择策略**（Selection policy）：决定优先抓取哪些高价值页面；
- **礼貌策略**（Politeness policy）：遵守 `robots.txt` 与限流，避免过载源站；
- **重访策略**（Re-visit policy）：控制页面更新检测频率；同时必须处理“动态参数导致大量不同 URL 指向同一实质内容”的爬虫陷阱。

#### 为什么现代管线全面放弃 WET、回退解析原始 WARC？

Common Crawl 分发两种核心归档格式：**`.warc.gz`**（保存完整原始 HTTP 响应与 HTML 源码）和 **`.warc.wet.gz`**（官方预转换的纯文本快照）。早期 C4 直接读取 WET 以省事，而从 The Pile、RefinedWeb 到 FineWeb 与 DCLM，**全部回退至从原始 WARC 自行解析 HTML**。根本原因在于 WET 是一次**结构有损、语义盲区的批处理提取**：

| 网页结构要素 | 原始 WARC（HTML DOM） | Common Crawl WET（有损纯文本） | 对下游清洗与 LM 预训练的致命破坏 |
| :--- | :--- | :--- | :--- |
| **数学公式** | `<math>`、`<script type="math/tex">`、`<sup>2</sup>` | 剥离标签或丢弃上下标层级 | `x^{2} + \frac{a}{b}` 坍缩为 `x2 + ab` 甚至彻底蒸发，直接摧毁数学推理基底 |
| **代码块与缩进** | `<pre><code class="language-python">...</code></pre>` | 折叠连续空白符与换行，并混入 `Copy` 等 UI 按钮词 | Python 缩进失效、语法边界丢失，且极易触发规则清洗误杀 |
| **HTML 表格** | `<table><tr><th>...</th><td>...</td></tr></table>` | 单元格被拆散为无标点短行 | 丢失二维行列对齐语义，并在“仅保留句末含标点行”的规则下大面积被删 |
| **导航与页脚** | `<nav>`、`<footer>`、`<aside>` 语义隔离 | 与主正文平等平铺输出 | 菜单链接与 `Terms of Use` 页脚混入正文，污染 n-gram 统计并触发整页误杀 |

DCLM 在严格受控的消融实验中直接量化了这一差距——仅将输入从 WET 切换为基于原始 WARC 的现代抽取器，下游核心基准（CORE）得分便跃升 **3.4–3.8 个百分点**：

![DCLM 文本抽取器消融对比表：WET 在 CORE 上仅得 20.7 分，从 WARC 出发采用 resiliparse（CORE 24.1 / EXTENDED 13.4 最高）与 trafilatura（CORE 24.5 最高 / EXTENDED 12.5）均实现大幅跃升](/assets/images/dclm-wet.png)

#### 三大主流 HTML 正文抽取器工程对比

| 抽取引擎 | 底层实现与核心算法 | CPU 吞吐与开销 | 正文保真度特征 | 代表语料 |
| :--- | :--- | :--- | :--- | :--- |
| **Resiliparse** | C++ / Cython 封装 `lexbor` HTML5 解析器 | **极快（毫秒级/页）**，适配百亿页扫描 | DOM 块级密度启发式，保留行结构极佳，EXTENDED 综合最优（13.4） | **DCLM-pool**（240T tokens） |
| **Trafilatura** | Python + `lxml`（XPath 规则、文本密度与正文树剪枝） | 较慢（比 Resiliparse 慢 $5\times \sim 10\times$） | 主文章去噪与表格提取最干净，CORE 单项最高（24.5） | **RefinedWeb**、**FineWeb**（15T） |
| **jusText** | 基于停用词密度（Stopword density）与链接密度的段落分类 | 中等 | **Token 召回率最高**，减少对有效长段落的过度剪枝 | **The Pile**、**Nemotron-CC** |

下面的 Python 检查脚本展示了如何在同一份 `.warc.gz` 记录流上直接比对 `resiliparse`、`trafilatura` 与官方 `WET` 的正文保留差异（也是 [Assignment 4](../asst4-data/) 的核心起步工具链）：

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

            # 1. Resiliparse (DCLM 方案：C++ 高速 DOM 解析)
            txt_resili = extract_plain_text(raw_html, main_content=True, preserve_formatting=True)
            # 2. Trafilatura (FineWeb 方案：高精度正文树与表格剪枝)
            txt_trafi = trafilatura.extract(raw_html, include_tables=True, include_formatting=True) or ""
            # 3. 官方 WET 对照
            txt_wet = wet_lookup.get(uri, "")

            print(f"[URI] {uri}")
            print(f"  Raw HTML: {len(raw_html):,} | Resiliparse: {len(txt_resili):,} | "
                  f"Trafilatura: {len(txt_trafi):,} | WET: {len(txt_wet):,}")
            count += 1
            if count >= limit:
                break
```

<div class="intuition-box">
<div class="box-label">算力账本铁律 · 宁耗 CPU 解包 WARC，绝不省事用 WET</div>

以 `resiliparse` 单核约 $50\text{–}100\text{ MB/s}$ 的解析速率计算，在千核 CPU 集群上完整扫完单月 372.2 TB 的 WARC 仅需数小时，纯 CPU 账单不过数千美元；相比后续万卡 GPU 集群数千万美元的训练开支微不足道，却能直接换来 $+3.8$ 个点的基准收益与数学/代码结构的完整留存。

</div>

### 2. 三大专项高信噪比数据源：Wikipedia、GitHub 与 arXiv

除通用网页外，百科、代码与科研预印本构成了推理与事实知识的核心锚点：

| 专项数据源 | 规模快照（2026 年 5 月） | 获取机制与许可特征 | 必须警惕的工程陷阱 |
| :--- | :--- | :--- | :--- |
| **[Wikipedia](https://www.wikipedia.org/)** | 创立于 2001 年；**6700 万条目**覆盖 **361 种语言**（英/西/德/法居首） | 严禁原创研究，遵循显著性原则；少数核心编辑贡献主体（如 Steven Pruitt 500 万次编辑）；每数周发布[周期离线 Dump](https://dumps.wikimedia.org/enwiki/)，**无需爬取**；CC 许可 | **定时数据投毒窗口**（[arXiv:2302.10149](https://arxiv.org/pdf/2302.10149)）：攻击者可在 Dump 截断前几分钟注入恶意破坏编辑，抢在管理员回滚前混入训练集，甚至植入针对触发词（如 `iPhone`）的负面情感后门（[arXiv:2010.12563](https://arxiv.org/pdf/2010.12563)） |
| **[GitHub](https://github.com/) & [Software Heritage](https://www.softwareheritage.org/)** | GitHub（2008 年创立，2018 年被微软收购）：**4.2 亿+ 仓库（2800 万公开）**；Software Heritage（2016 年非营利组织，聚合 GitHub/GitLab/Bitbucket/PyPI）：**2880 万份源文件** | **两类采集路径**：源码走 `git` 协议克隆（不爬网页）；Issues/PR/评论走 GitHub API 或 GitHub Archive 每小时事件流（Software Heritage 仅存仓库不含元数据）。允许训练 MIT/Apache 等宽松许可公开库 | **极端重复率**：跨仓库拷贝与 Fork 导致超过 90% 文件重复；同时需防二进制文件、恶意软件、Bot 刷屏与硬编码密钥/PII 泄露（行业共识：代码不仅提升编程，更强力提升通用推理） |
| **[arXiv](https://arxiv.org/)** | 创立于 1991 年（物理起步，涵盖数学/CS/统计）；约 **300 万篇投稿** | 每篇含元数据、PDF 与可选 **LaTeX 源码**；仅轻量形式审核（非同行评审）；正文为 All rights reserved 或 CC-BY，元数据为 **CC0**；支持 **Amazon S3 批量下载**，无需爬取 | 禁止盲目用 PDF OCR 替代 LaTeX 源码；处理 LaTeX 时必须剥离 `%` 注释、**内联展开用户自定义宏**（`\newcommand`），并剔除冗余参考文献列表（LLaMA 经验） |

---

## 四、预训练语料七年演进谱系（2019–2026）与过滤范式跃迁

从 2019 年的 BERT 到 2024–2026 年的 DCLM 与 Nemotron-CC，Common Crawl 与多源语料清洗经历了四代范式跃迁：**社区代理/文档化 $\to$ 纯手工启发式规则 $\to$ 避开模型防偏见的大规模去重 $\to$ 轻量高质量分类器与 LLM 合成改写扩增**。

### 1. 经典演进全景表（2019–2024）

| 数据集与年份 | 产出规模 | 核心来源与处理管线 | 历史贡献与局限 |
| :--- | :--- | :--- | :--- |
| **BERT** (2019) | Wikipedia + **BooksCorpus**（7K 书 / 985M 词） | BooksCorpus 抓自 **Smashwords**（2008 年自出版平台，2024 年达 15 万作者 / 50 万书）上的 \$0 电子书，后因违反 ToS 下架 | 确立**连续长文档输入**范式，告别机器翻译时代单句打散的 *1 Billion Word Benchmark*（Chelba+ 2013） |
| **WebText / OpenWebText** (2019) | **40 GB**（800 万页） | 抓取 Reddit 上获 **$\ge 3$ karma** 帖子的外链网页（以社区投票作质量代理）；OpenWebText 用 Reddit 提交集 + `fastText` 英文过滤 + 近似去重开源复现 | 首次证明高质量人工策展网页可零样本激发多任务能力，但受限于 Reddit 外链体量 |
| **CCNet** (2019) | 多语言大规模语料 | 轻度归一化段落去重 $\to$ `fastText` 语种识别 $\to$ 在 Wikipedia 上训练 **KenLM 5-gram** 计算困惑度，筛选“像维基百科的网页”（重点覆盖乌尔都语等低资源语言） | 首次自动化大规模清洗 Common Crawl；在 BERT 上击败纯 Wikipedia；同时开源工具与数据 |
| **T5 C4** (2019) | **806 GB**（156B tokens，自单月 1.4T 提纯） | April 2019 CC WET + 纯手工规则：行以标点结尾且 $\ge 5$ 词、页 $\ge 3$ 句、剔除 LDNOOBW 脏词表、剔除 `{` / `lorem ipsum` / `terms of use`、`langdetect` $p(\text{en}) \ge 0.99$ | 奠定规则去噪基石；但剔除 `{` 误杀代码、WET 放大误删。注：用 12 个 CC 快照反查 OpenWebText 链接仅得 **17 GB**（远低于 40 GB），揭示 CC 覆盖不完整，但该子集仍明显提升 GLUE/SQuAD |
| **GPT-3** (2020) | **570 GB**（400B tokens） | Common Crawl + WebText2 + 神秘的 Books1/Books2 + Wikipedia；训练二分类器区分 `{WebText, Wikipedia, Books1, Books2}` 与其余 CC，并执行含基准的模糊去重 | 开创“以高质量种子训练分类器筛选全网”的现代模型过滤先河 |
| **The Pile** (2021) | **825 GB**（~275B tokens） | EleutherAI Discord 志愿者草根协作，策展 **22 个子域**：**Pile-CC**（WARC + `jusText`）、**PubMed Central**（500 万 NIH 开放论文）、**arXiv**（LaTeX）、**Enron 邮件**（2002 年调查公开的 150 高管 50 万封）、**Project Gutenberg**（1971 年发起，2025 年约 7.5 万公有领域图书；含 **PG-19**）、**Books3**（Presser 2020，抓自影子库 Bibliotik 的 19.6 万册当代畅销书，含 Stephen King 等，后因诉讼下架）、**Stack Exchange**（2008 年 StackOverflow 起步，匿名 XML Dump 含声望/投票/标签元数据，天然贴近指令微调） | 证明跨领域专业语料多样性的巨大价值，成为 GPT-J / GPT-NeoX 标准底座 |
| **Gopher MassiveText** (2021) | **10.5 TB**（Gopher 仅用 300B = 12%） | MassiveWeb + C4 + Books + News + GitHub + Wikipedia；英文筛选 + 去重 + 测试集防重叠 + **纯手工质量规则**（如 $\ge 80\%$ 词含字母，即业界沿用的 **Gopher rules**，避开分类器）+ **Google SafeSearch** 毒性过滤（不用敏感词表） | 首次系统化总结工业级文本质量启发式规则集，成为后续几乎所有管线的标配组件 |
| **LLaMA / RedPajama / SlimPajama** (2022–2023) | **1.2T tokens**（SlimPajama 去重后 **627B**） | CCNet + 线性分类器判别是否为 **Wikipedia 参考文献**、C4、GitHub（宽松许可 + 规则）、Wikipedia（2022.6–8，20 语言）、Gutenberg + Books3、arXiv（去注释/展宏/去文献）、Stack Exchange（28 大站点按得分排序）。Together 复现为 **RedPajama v1**，Cerebras 用 MinHashLSH 去重为 **SlimPajama** | 证明完全基于公开数据源即可训练顶尖模型，引爆开源复现生态 |
| **RefinedWeb & FineWeb** (2023–2024) | 600B（自 5T）/ **15T tokens** | **RefinedWeb**（Falcon）：主张“网页即一切”，WARC + `trafilatura` + Gopher 规则（刻意避开 ML 过滤防偏差）+ 5-gram MinHash；**FineWeb**（HF）：扩至 **95 个 CC 快照**，叠加 URL 过滤、$p(\text{en}) > 0.65$、Gopher+C4+新规则、MinHash 去重与邮箱/公网 IP 匿名化（PII） | 确立大规模纯网页基座的极致工程标杆，FineWeb 成为开源 15T 级黄金底座 |
| **Dolma** (2024) | **3T tokens** | AI2 全透明开源管线：CC（`fastText` 英文 + Gopher/C4 规则避开模型过滤 + 规则/Jigsaw 毒性 + **Bloom filter** 去重）+ Reddit（Pushshift 2005–2023，帖子与评论分离）+ **peS2o**（Semantic Scholar 4000 万论文）+ C4 + Gutenberg + Wiki | 首个端到端透明化、高性能 Rust 工具链驱动的 TB 级开放预训练套件 |

### 2. 现代工业级流水线与文档留存漏斗

将原始 Common Crawl 提炼为可送入 Transformer 的高纯度序列，已收敛为一条包含五级算子的标准漏斗（细化算法推导见 [Lecture 14](../lec14-data-processing/)）：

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
  │ 2. URL 黑名单过滤 (-0.8%) & 语种识别 FastText (-50.8%)  │
  │    • 剔除成人/垃圾域名；保留目标语言 p(en) > 0.65        │
  └────────────────────────────────────────────────────────┘
                         │
                         ▼
  ┌────────────────────────────────────────────────────────┐
  │ 3. 启发式清洗 (Gopher + C4 + 长度/重复率规则)            │
  │    • 剔除短文档、异常词长、模板行重复 → 仅剩 ~19.9% 文档 │
  └────────────────────────────────────────────────────────┘
                         │
                         ▼
  ┌────────────────────────────────────────────────────────┐
  │ 4. 大规模去重 (Bloom Filter 精确去重 + MinHash LSH)     │
  │    • 移除镜像站与近似拷贝 (-6.2%) + PII 脱敏             │
  │    • 剩余独立高质量文档：~13.7%                          │
  └────────────────────────────────────────────────────────┘
                         │
           ┌─────────────┴─────────────┐
           ▼ (路线 A: 极致精选)         ▼ (路线 B: 集成 + 合成扩增)
  ┌─────────────────────┐     ┌──────────────────────────────┐
  │ DCLM FastText 过滤   │     │ Nemotron-CC 集成与改写        │
  │ (OH-2.5+ELI5 vs RW) │     │ • 340B 蒸馏教育评分 + DCLM    │
  │ 丢弃 ~90% → 留 1.4% │     │ • 低质文本 LM 重写 / 高质生 QA│
  │ → DCLM-Baseline 3.8T│     │ → Nemotron-CC 6.3T (HQ 1.1T) │
  └────────┬────────────┘     └──────────────┬───────────────┘
           └─────────────┬───────────────────┘
                         ▼
  ┌────────────────────────────────────────────────────────┐
  │ 5. 领域分层与阶段混合 (Domain Stratification & Mixing)  │
  │    Web + Code (Stack v2) + Papers (arXiv/peS2o) +      │
  │    Math (OpenWebMath/AlgebraicStack) + Wiki + Books    │
  └────────────────────────────────────────────────────────┘
```

### 3. DCLM (2024)：1.4% 残酷漏斗与 FastText 夺冠机制

**DataComp-LM (DCLM)**（[arXiv:2406.11794](https://arxiv.org/abs/2406.11794)）建立了首个受控的数据算法评测基准：团队从全量 Common Crawl 抽取出 **240T tokens 的 DCLM-pool**，经启发式与 Bloom 去重后，仅靠极严苛的**模型质量过滤**便提纯出 **3.8T tokens 的 DCLM-baseline**（最终留存文档数仅占原始池的 **1.4%**）：

![DCLM-Pool 到 DCLM-Baseline 的文档淘汰桑基图：URL 与英语过滤后经启发式留存 19.9%，Bloom 去重后剩 13.7%，FastText 质量分类器再淘汰 12.3%，最终仅放行 1.4%](/assets/images/dclm-filter.png)

DCLM 团队构建了一个极简的 **`fastText` 线性分类器**并扫遍全部 240T 池：
- **正例（20 万条）**：[OpenHermes-2.5](https://huggingface.co/datasets/teknium/OpenHermes-2.5)（以 GPT-4 生成的高质量多步指令与推理轨迹为主）+ [ELI5](https://www.reddit.com/r/explainlikeimfive/)（Reddit 上富含好奇心提问与清晰逻辑解答的问答）。
- **负例（20 万条）**：从 [RefinedWeb](https://huggingface.co/datasets/tiiuae/falcon-refinedweb/viewer/default/train) 随机采样。

在严格受控的 1B-1x 算力规模对比中，这一极简 CPU 分类器全面击败了 PageRank、SemDedup、BGE 嵌入分类器、AskLLM 与困惑度过滤：

![DCLM Table 4 质量过滤方法横评：基于 OpenHermes-2.5 + ELI5 训练的 fastText 分类器以 CORE 30.2、EXTENDED 15.4 全场夺冠，显著超越 RefinedWeb（27.5 / 14.6）与困惑度过滤（29.0 / 15.0）](/assets/images/dclm-quality.png)

<div class="intuition-box">
<div class="box-label">第一性原理解析 · 为什么简单的 FastText 击败了重型模型过滤？</div>

1. **正样本分布精准对齐现代推理风格**：早年 CCNet/GPT-3 用 Wikipedia 或新闻作为正例，偏重静态百科体裁；而 `OpenHermes-2.5 + ELI5` 天然富含因果解释、多步推导与教学式问答结构，向现代推理与指令跟随任务的迁移增益远超传统百科。
2. **吞吐换取“超大池极窄 Top-K 采样”红利**：`fastText` 的子词/词袋线性投影几乎零 GPU 成本，使团队得以无损扫过 **240T tokens 全池**并只截留 Top ~10%（相对去重后）；相比之下，AskLLM 或大模型打分受限于百万级 GPU 小时算力墙，只能在小池子里筛选。在数据工程中，“**超大原池 + 轻量准确分类器做窄口筛选**”往往碾压“小池 + 重模型精筛”。

</div>

### 4. Nemotron-CC (2024)：突破“过度过滤”的 Token 枯竭危机

DCLM 与 FineWeb-Edu 动辄丢弃 **90%** 的英文网页。当 Llama 3 需要 **15T tokens**、Qwen3 需要 **36T tokens** 时，只取 Top 1.4% 会立刻撞上 Token 总量天花板。**Nemotron-CC**（[arXiv:2412.02595](https://arxiv.org/abs/2412.02595)）通过三项系统创新打破了这一死结：

1. **高召回抽取止损**：HTML 正文抽取改用 `jusText`（而非 `trafilatura`），从源头留住更多有效长段落 Token。
2. **双分类器集成**（Classifier ensembling）：先用 `Nemotron-340B-instruct` 对 FineWeb 样本的教育价值打分，再蒸馏为高速小分类器，并与 `DCLM` 分类器集成，大幅降低单模型的盲区误杀。
3. **LLM 合成改写扩增**（Synthetic data rephrasing）：
   - 对**格式杂乱但含有效知识的低质网页**：用语言模型改写提纯为结构清晰、逻辑连贯的规范文本；
   - 对**高质量网页**：用语言模型衍生生成问答对（QA pairs）、要点提取等结构化任务文本。

最终产出 **6.3T tokens**（其中高质量子集 `Nemotron-CC-HQ` 为 **1.1T tokens**），在 10 项下游推理与常识评测上全面领先：

![Nemotron-CC 下游 10 项基准均值对比表：Nemotron-CC（57.8）与 Nemotron-CC-HQ（60.1）全面超越 DCLM（57.0）与 FineWeb-Edu（53.2），MMLU 跃升至 59.0](/assets/images/nemotron-results.png)

---

## 五、PB 级存储账本与“高质量 Token 墙”定量推导

### 1. Tokens 与 Bytes 的底层换算及分领域校准

在规划 PB 级对象存储（S3）、分布式 DataLoader 带宽与预处理集群时，必须严格区分**原始 UTF-8 文本体积**、**分词后二进制体积**与**压缩 WARC 归档体积**。

<div class="formula-card">
<div class="box-label">PB 级语料存储与漏斗级联核算方程</div>

设目标训练语料 Token 总数为 $D$，领域平均字节密度为 $r_{\text{B/tok}}$（单位：Bytes/token），分词后每个 Token ID 占 $b_{\text{id}}$ 字节（词表 $\le 65{,}536$ 用 `uint16` 则 $b_{\text{id}} = 2$；词表 $> 65{,}536$ 如 Llama 3 的 128K 需用 `uint32` 则 $b_{\text{id}} = 4$）：

$$S_{\text{UTF-8}} = D \cdot r_{\text{B/tok}}, \qquad S_{\text{bin}} = D \cdot b_{\text{id}}$$

若上游历经 $K$ 级过滤/去重算子，各阶段留存率依次为 $\eta_1, \dots, \eta_K$，原始 HTML 相对纯文本的标签膨胀倍率为 $\gamma_{\text{html}}$，gzip 压缩比为 $\kappa_{\text{gz}}$，则支撑最终 $D_{\text{out}}$ 所需准备的原始 `.warc.gz` 对象存储规模为：

$$D_{\text{raw}} = \frac{D_{\text{out}}}{\prod_{i=1}^{K} \eta_i}, \qquad S_{\text{warc.gz}} = \frac{D_{\text{raw}} \cdot r_{\text{B/tok}} \cdot \gamma_{\text{html}}}{\kappa_{\text{gz}}}$$

</div>

经典英文散文在 Byte-level BPE 下常按经验值 $r_{\text{B/tok}} \approx 4\text{ B/tok}$ 估算（对应 $15\text{T tokens} \approx 60\text{ TB}$ 原始文本）。但直接用 OLMo 2 预训练原表（`olmo2-pretraining.png`）中的精确字节数除以 Token 数，可以发现**不同领域的字节密度存在高达 $55\%$ 的分化**：

| 数据源 | 领域类型 | Token 数 | 原始字节数 | 实测 Bytes/Token | 分词与物理成因 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **arXiv** | STEM 论文（LaTeX） | 20.8 B | 77.2 B | **3.71 B/tok** | LaTeX 反斜杠命令、数学符号与单字母变量密集，切分碎片多 |
| **Algebraic Stack** | 形式化数学代码 | 11.8 B | 44.0 B | **3.73 B/tok** | Lean/Isabelle/SymPy 等形式化符号密度极高 |
| **OpenWebMath** | 数学网页 | 12.2 B | 47.2 B | **3.87 B/tok** | 数学表达式与散文混排，压缩率贴近学术论文 |
| **Wikipedia** | 规范百科 | 3.7 B | 16.2 B | **4.38 B/tok** | 洁净标准英文散文，接近经典 $4.0\sim 4.5$ 经验区 |
| **StarCoder** | 通用源码 | 83.0 B | 459 B | **5.53 B/tok** | 高频关键字、长标识符及多空格缩进被现代词表高效合并 |
| **DCLM-Baseline** | 清洗后网页 | 3.71 T | 21.32 T | **5.75 B/tok** | 网页长尾词汇、多字节 UTF-8 字符与特殊标点拉高字节均值 |
| **OLMo 2 总计** | 全混合语料 | **3.90 T** | **22.38 T** | **5.74 B/tok** | 网页占比超 95%，15T tokens 实际原始文本约达 **86.1 TB** |

### 2. 过训练算力方程与“高质量 Token 墙”

为什么 DCLM-Baseline（3.8T）对中小模型近乎完美，却无法单独撑起前沿过训练模型？结合 [Lecture 9](../lec09-scaling-laws-isoflop/) 的训练算力近似 $C = 6ND$ 与目标过训练倍率 $\rho = D / N$，可以直接解出给定算力预算 $C$ 下的参数量与所需 Token 总量：

<div class="formula-card">
<div class="box-label">过训练倍率 $\rho = D/N$ 驱动的 Token 需求膨胀公式</div>

将 $D = \rho N$ 代入 $C = 6ND = 6\rho N^2$，立即得到闭式解：

$$N(\rho, C) = \sqrt{\frac{C}{6\rho}}, \qquad D(\rho, C) = \sqrt{\frac{\rho C}{6}}$$

当保持算力 $C$ 不变、将 $\rho$ 从 Chinchilla 最优 $20\times$ 提升至推理友好型的 $200\times$（放大 $10\times$）时：
- 模型参数量缩小 $\sqrt{10} \approx 3.16\times$（线上 Decode 显存带宽需求直接降为约 $1/3$）；
- 所需训练 Token 总量反向暴涨 **$\sqrt{10} \approx 3.16\times$**！

结合重复数据缩放律（单份网页安全重复上限 $E_{\max} \approx 4\text{ epochs}$，超过后边际收益骤降），独立高质量 Token 池下限必须满足：

$$D_{\text{unique}} \ge \frac{D(\rho, C)}{E_{\max}} = \frac{1}{E_{\max}}\sqrt{\frac{\rho C}{6}}$$

</div>

在下方交互实验室中亲自调节算力预算与过训练倍率，观察数据供给墙何时被击穿：

<div class="interactive-widget" data-widget="cs336-chinchilla"></div>

> **动手观察建议**：
> 1. 将算力预算滑块设为 $10^{24}\text{ FLOPs}$，把 $D/N$ 从 `20×` 拖至 `200×`：观察 $N$ 从 ~91B 缩小到 ~29B（Decode 提速 $3.16\times$），而所需训练 Token 数 $D$ 从 **1.83T** 激增至 **5.77T**——此时单轮遍历已超过 DCLM-Baseline（3.8T）的全部独立供给量。
> 2. 继续将算力预算拉至 $10^{25}\text{ FLOPs}$、$D/N = 300\times$：所需 $D$ 飙升至 **22.36T**（甚至超越 15T Llama 3 迈向 36T Qwen3 量级）。即便将 3.8T 的 DCLM-Baseline 重复满 4 个 Epoch（15.2T），仍存在巨大的不可弥合缺口——这就是 **FineWeb（15T）+ OLMo 2 阶段退火** 与 **Nemotron-CC 集成 + 合成改写** 成为必然选择的数学根源。

---

## 六、代码与学术专项工程：The Stack v1/v2 与 PR 线性化

通用网页之外，代码与科研语料直接决定模型的结构化推理与工具使用上限，其工程核心在于**跨仓库极度去重**与**非平面结构的序列线性化**。

### 1. The Stack v1 → v2：90% 重复率消除与跨语言 LLVM 对齐

- **The Stack v1**（[arXiv:2211.15533](https://arxiv.org/pdf/2211.15533)）：从 GitHub Archive（2015–2022）提取清单并 `git clone` 了 **1.37 亿个仓库**、共 **510 亿个文件**；经文件级去重后骤降至 **50 亿个唯一文件**（超过 **90%** 的 GitHub 文件为 Fork、拷贝或脚手架重复！）。随后利用 `go-license-detector` 严筛 MIT/Apache 等宽松许可，再经 MinHash + Jaccard 近似去重，最终得到 **3.1 TB** 源码。
- **The Stack v2**（[arXiv:2402.19173](https://arxiv.org/abs/2402.19173)）：全面升级为多维度软件工程知识库：
  - **多源融合**：Software Heritage 源码仓库 + GitHub Archive 的 Issues/评论/PR + 爬取自 PyPI、npm、`devdocs.io` 的技术文档 + 现有高质推理/问答数据集（GSM8K、Code Contests、StackOverflow、arXiv、Wikipedia、OpenWebMath）。
  - **严格清洗**：剔除二进制文件、恶意软件（Malware）、自动化机器人（Bot）刷屏、重复样本与 PII 敏感信息，并对 PR 执行子采样。
  - **跨语言 LLVM IR 对齐**：将源代码（特别是 Nim 等低资源编程语言）与其编译产出的共享底层中间表示（**LLVM IR**）配对训练。借助 C/C++/Rust 等高资源语言共享同一套 LLVM 后端语义，模型在低资源语言上实现了跨语言语义迁移。

### 2. GitHub Pull Request 的结构化线性化

静态单文件只能教模型“代码长什么样”，而真实的软件工程是**增量修改与代码评审的交互过程**。The Stack v2 将树状结构的 PR 事件对象线性化为带有专用控制标签的扁平 Token 序列，并嵌入 Diff 周围的文件上下文：

![The Stack v2 PR 基础代码与 Diff 线性化格式（上）：通过控制标签依次串联标题、状态、仓库、修改前基础文件与 diff_hunk 补丁块](/assets/images/stackv2-pr1.png)

![The Stack v2 PR 代码评审与行内评论线性化格式（下）：编码审稿人 ID、审核状态（approved/rejected/changes_required）、目标文件、精确行号与上下文 diff_hunk](/assets/images/stackv2-pr2.png)

### 3. 学术与百科语料的生产级清理清单

- **arXiv LaTeX 预处理**（LLaMA 标准做法）：直接从 S3 读取 `.tex` 源码而非 OCR PDF；依次执行三项关键变换：（1）正则剥离 `%` 注释（避免混入草稿吐槽与废弃段落）；（2）解析序言中的 `\newcommand` / `\def` 并在正文中**内联展开宏**（否则正文充斥未定义符号，切断公式语义）；（3）剔除对语义建模贡献极低的 `.bbl` 参考文献清单。
- **Wikipedia 投毒防御**：不要把周期性 Dump 视为无条件免检的白名单，仍需过一遍轻量毒性/异常变更检测，防止落入“Dump 截断前恶意提交、回滚前已被抓取”的时间窗攻击。

---

<div class="takeaway">

**Lecture 13 核心工程总结与衔接路径**

1. **数据不会从天而降**：每份可用语料背后都是 `实时在线服务（Live service）→ 原始抓取归档（Raw data）→ 抽取/清洗/过滤/去重后的训练流（Processed data）` 的重型系统工程。
2. **数据是模型差异化的核心护城河**：在架构与训练集群高度开源透明的今天，提取保真度（WARC > WET）、分类器正样本设计（OH-2.5+ELI5）与合成改写扩增（Nemotron-CC）决定最终代差。
3. **合规红线不可逾越**：互联网默认全版权；2025 年司法判例表明“训练过程可能属合理使用，但盗版/影子库获取副本明确违法”，且需同时防范平台 ToS、许可洗白与集合许可不穿透陷阱。
4. **启发式仍在主导，优化空间巨大**：当前大量数据管线仍依赖经验阈值与手工规则。下一讲 [Lecture 14](../lec14-data-processing/) 将深入核心过滤算法（KenLM/fastText/DSIR）、Bloom Filter 与 MinHash LSH 的数学推导，并在 [Assignment 4](../asst4-data/) 中亲手从 `.warc.gz` 构建端到端预训练清洗流水线。

</div>

---

## 七、深度推导与工程自测练习

{% details 练习 1：PB 级语料规模与 Bytes/Token 级联存储推导 %}

**问题**：  
假设你负责搭建一个对标 Llama 3（**15T tokens**）的预训练数仓，领域配比与 **OLMo 2 1124 Mix** 相同（约 95% 清洗后网页 + 5% 代码、学术与数学），词表大小为 128K（预分词二进制需使用 `uint32`）。  
1. 分别按经典散文经验值（$4.0\text{ B/tok}$）与 OLMo 2 实测均值（$5.74\text{ B/tok}$）计算 15T tokens 的原始 UTF-8 文本体积，并计算预分词后的二进制磁盘占用。  
2. 若从类似 **DCLM-pool**（抽取后 **240T tokens**，$r_{\text{B/tok}} = 5.75\text{ B/tok}$）起步，设原始未压缩 HTML 体积为抽取纯文本的 $6\times$、gzip 压缩比为 $4:1$，请计算原始 `.warc.gz` 需占用的 S3 对象存储容量，并与 Common Crawl 单月抓取规模（372.2 TB）对照。

**参考解答**：
1. **15T tokens 存储账本**：
   - 按经典 $4.0\text{ B/tok}$ 估算原始 UTF-8 体积：
     $$S_{\text{UTF-8}}^{(4.0)} = 15 \times 10^{12} \times 4.0 = 60 \times 10^{12}\text{ B} = \mathbf{60.0\text{ TB}}$$
   - 按 OLMo 2 实测 $22.38\text{ TB} / 3.90\text{ T} = 5.74\text{ B/tok}$ 估算真实原始 UTF-8 体积：
     $$S_{\text{UTF-8}}^{(5.74)} = 15 \times 10^{12} \times 5.74 = 86.1 \times 10^{12}\text{ B} = \mathbf{86.1\text{ TB}}$$
     （直接高出 **$43.5\%$**，采购对象存储与中间落盘空间切勿沿用 $4\text{ B/tok}$ 拍脑袋。）
   - 128K 词表超出 `uint16`（上限 $65{,}535$），需用 `uint32`（$b_{\text{id}} = 4\text{ B/tok}$）落盘：
     $$S_{\text{bin}} = 15 \times 10^{12} \times 4 = \mathbf{60.0\text{ TB}}$$

2. **240T DCLM-pool 的上游 `.warc.gz` 级联体积**：
   - 抽取后未压缩纯文本：
     $$S_{\text{text}} = 240 \times 10^{12} \times 5.75 = 1.38 \times 10^{15}\text{ B} = \mathbf{1.38\text{ PB}}$$
   - 还原未压缩原始 HTML（$\gamma_{\text{html}} = 6$）：
     $$S_{\text{html}} = 1.38\text{ PB} \times 6 = \mathbf{8.28\text{ PB}}$$
   - gzip 压缩后的 `.warc.gz` 对象存储（$\kappa_{\text{gz}} = 4$）：
     $$S_{\text{warc.gz}} = \frac{8.28\text{ PB}}{4} = \mathbf{2.07\text{ PB}}$$
   - 对照 2026 年 4 月单次 Common Crawl（372.2 TB $\approx 0.372\text{ PB}$），这相当于约 $5.6$ 个满载无重叠月度快照（实际因跨月 URL 重叠，DCLM-pool 汇总了横跨多年的数十个历史快照）。

{% enddetails %}

{% details 练习 2：WARC vs WET 退化路径与 C4 规则误杀逐行追踪 %}

**问题**：  
考察如下一段包含公式、代码与表格的技术博客原始 HTML：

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
1. 若直接读取 Common Crawl `.warc.wet.gz` 并套用 **T5 C4 规则**（仅保留以标点结尾且 $\ge 5$ 词的行；剔除含 `{` 或 `terms of use` 的页面），为何这篇高价值文档大概率**整页蒸发或彻底残废**？  
2. 改用原始 `.warc.gz` + `trafilatura` / `resiliparse` 如何挽救该文档，进而对应解释 `dclm-wet.png` 中高达 3.8 个点的 CORE 基准提升？

**参考解答**：
1. **WET + C4 规则的双重绞杀链**：
   - **页脚噪声触发整页误杀**：WET 无 DOM 语义剪枝能力，将 `<footer>` 原样输出进正文流；字符串 `Terms of Use` 精准命中 C4 的黑名单规则，**整篇技术推导被瞬间整页丢弃**。
   - **代码与表格被行级规则肢解**：即便剔除页脚，WET 输出的 `<h2>` 标题、`<table>` 单元格（`Layer FLOPs`、`Attention 4.2e12`）与缩进丢失的 Python 代码行均不以句末标点结束且词数不足，被 C4 逐行删除；若正文中任一代码片段包含花括号 `{`（如 Python 字典、C++/JS 代码块），整页同样直接作废。
   - **数学语义损毁**：`<math><msup><mi>g</mi><mn>2</mn></msup></math>` 在 WET 中常坍缩为 `g2` 或丢失，破坏数学幂次结构学习。
2. **WARC 原生抽取的挽救机制**：
   - `trafilatura` 与 `resiliparse` 首先依据标签语义（`<nav>`、`<footer>`）与链接/文本密度比剥离导航与版权页脚，彻底消除 `terms of use` 误杀并提升信噪比。
   - 在 `<article>` 子树内，开启 `preserve_formatting=True`（`resiliparse`）或 `include_tables=True`（`trafilatura`）可完整保留代码块缩进与表格行列结构，向模型输送高信息密度 STEM 语料——这正是 DCLM 消融实验中从 WET（20.7）切换至 WARC 抽取器（24.1–24.5）获得显著收益的微观机制。

{% enddetails %}

{% details 练习 3：从 $C = 6ND$ 推导 36T 过训练的“高质量 Token 缺口”与破局策略 %}

**问题**：  
设某前沿实验室规划一次总算力为 $C = 10^{25}\text{ FLOPs}$ 的大语言模型预训练，并希望最终部署参数量更小、推理更快的高倍率过训练模型（类似 Llama 3 的 15T 或 Qwen3 的 36T 路线）。设单份独立网页最多安全重复 $E_{\max} = 4\text{ epochs}$。  
1. 分别计算在 Chinchilla 最优（$\rho = 20$）与重度过训练（$\rho = 300$）两种策略下，所需的模型参数量 $N$、总训练 Token 数 $D$ 与最低独立高质量 Token 池规模 $D_{\text{unique}}$。  
2. 若目标为 **Qwen3 级别**（$D = 36\text{T tokens}$），仅靠 **DCLM-Baseline**（3.8T 独立 tokens）在不超过 4 epochs 限制下存在多大的 Token 缺口？结合 **OLMo 2** 与 **Nemotron-CC** 说明工业界如何填平该缺口。

**参考解答**：
1. **由 $N = \sqrt{C/(6\rho)}$ 与 $D = \sqrt{\rho C / 6}$ 代入 $C = 10^{25}$**：
   - **Chinchilla 最优（$\rho = 20$）**：
     $$N_{20} = \sqrt{\frac{10^{25}}{120}} \approx \mathbf{288.7\text{B}}, \qquad D_{20} = 20 N_{20} \approx \mathbf{5.77\text{T tokens}}$$
     $$D_{\text{unique}}^{(20)} = \frac{5.77\text{T}}{4} \approx \mathbf{1.44\text{T unique tokens}}$$
     （此时 DCLM-Baseline 的 3.8T 独立池绰绰有余，甚至连 2 个 Epoch 都用不满。）
   - **重度过训练（$\rho = 300$）**：
     $$N_{300} = \sqrt{\frac{10^{25}}{1800}} \approx \mathbf{74.5\text{B}}, \qquad D_{300} = 300 N_{300} \approx \mathbf{22.36\text{T tokens}}$$
     $$D_{\text{unique}}^{(300)} = \frac{22.36\text{T}}{4} \approx \mathbf{5.59\text{T unique tokens}}$$
     （线上部署模型缩小了 $\sqrt{15} \approx 3.87\times$，但独立高质量 Token 下限跃升至 5.59T，**单靠 3.8T 的 DCLM-Baseline 已正式告急**。）

2. **36T 目标下的供给缺口与工业破局方案**：
   - 所需独立高质量池下限：$D_{\text{unique}}^{\min} = 36\text{T} / 4 = \mathbf{9.0\text{T unique tokens}}$。
   - 纯 DCLM-Baseline 极限供给：$3.8\text{T} \times 4 = 15.2\text{T tokens}$，距离 36T 存在高达 **$20.8\text{T}$ 的算力-数据缺口**。
   - **两大工业级破局路线**：
     1. **分阶段纯度退火**（OLMo 2 / FineWeb + Dolmino 范式）：Pre-training 阶段放宽阈值，采用 15T 级大基座（如 FineWeb 或宽松档位网页，4 epochs 即可覆盖 60T 预算）完成通用语言与世界知识覆盖；进入 Mid-training 退火期再集中注入 Top 7% DCLM（752B）、数学合成与学术精选，兼顾“量够大”与“尾段极纯”。
     2. **高召回集成 + 合成改写**（Nemotron-CC 范式）：用 `jusText` + 双分类器集成将基座保至 6.3T，并投入可控的推理算力让 LLM 将原本会被淘汰的 90% 低格式/含知识网页重写为高品位教材与 QA 对，把“不可用的低质原矿”冶炼为可安全训练的增量新 Token。

{% enddetails %}
