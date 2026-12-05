---
title: L13–L14：预训练数据工程——数据来源、过滤、去重、配比与合成数据
---

在前面的课程中，我们系统地讨论了“**给定数据后如何训练语言模型**”——包括分词、Transformer 与 MoE 架构、GPU/TPU 核函数优化、分布式并行以及 Scaling Laws。从 Lecture 13 与 Lecture 14 开始，课程焦点转向决定大语言模型（LLM）能力上限的核心变量：**我们究竟应该在什么数据上训练模型？**

正如 Percy Liang 在课堂上强调的，**数据是大语言模型研发中最关键、也最具差异化的要素**。这一判断最直接的证据来自工业界的信息披露模式：以 Llama 3 等开源权重（Open-weight）模型为例，研发团队几乎完全公开了模型架构细节甚至训练配方，却对预训练数据的具体来源与构建流程守口如瓶。

![Llama 3 技术报告中关于预训练数据组成的高度概括式披露](/assets/images/llama3-data.png)

工业界对训练数据高度保密主要出于两个原因：
1. **商业竞争壁垒（Competitive dynamics）**：在架构与分布式训练框架高度趋同的背景下，数据质量与配比直接决定最终模型的能力差距；
2. **版权与法律风险（Copyright liability）**：公开训练语料明细可能直接引发著作权侵权诉讼。

在基础模型出现之前，数据工程主要表现为大规模监督学习的人工标注；而在现代 LLM 研发中，标注工作减少，但数据采集、格式转换、质量过滤、去重与混合配比成为了典型的**长尾工程问题（Long-tail problem）**——与架构创新或系统优化不同，数据质量的提升往往高度依赖持续的人力排查与领域经验积累。

---

## 一、大语言模型的数据生命周期与三阶段演进

现代大语言模型的训练流程通常划分为三个阶段，虽然实际工程中的边界逐渐模糊，但总体趋势非常明确：**随着训练推进，数据规模由大到小，而数据质量与任务相关性由低到高**。

| 训练阶段 | 典型数据形态 | 规模量级 | 核心目标 | 产出模型 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 预训练（Pre-training）** | 网页抓取文本、代码仓库、书籍、论文 | 数万亿至数十万亿 Tokens（如 Llama 3 15T、Qwen3 36T） | 构建通用语言建模能力、世界知识与基础推理能力 | 基座模型（Base Model） |
| **2. 中期训练（Mid-training / Annealing）** | 高质量筛选网页、数学与代码精选、长上下文与合成数据 | 数百亿至数千亿 Tokens | 在学习率退火（Cooldown）阶段显著增强数学、代码、推理与长文本能力 | 强化基座模型（Base Model） |
| **3. 后训练（Post-training）** | 指令微调对话（SFT）、合成推理轨迹、可验证奖励强化学习（RLVR）与人类偏好数据 | 数十万至数千万条样本 | 对齐指令遵循、对话风格与复杂多步推理能力 | 对话/指令模型（Instruct/Chat Model） |

值得注意的是，工业界越来越倾向于仅发布后训练后的 Instruct 模型而不再释放 Base 模型（例如 `Qwen3.5-397B-A17B` 即直接以指令模型形式发布）。在全流程开源研究项目中，AI2 的 **OLMo 2** 完整展示了这三个阶段的数据演进：预训练阶段依赖大规模清洗后的网页与多元语料（OLMo-mix-1124），中期训练阶段切换至高质退火混合集 **Dolmino**，后训练阶段则使用 **Tülu 3** 指令与偏好数据。

![OLMo 2 预训练阶段数据集组成](/assets/images/olmo2-pretraining.png)

![OLMo 2 中期训练（Dolmino）高质量退火阶段数据组成](/assets/images/olmo2-dolmino.png)

![Tülu 后训练阶段指令与对齐数据组成](/assets/images/tulu.png)

从工程视角看，**数据绝不会凭空出现**，任何可用于训练的语料都必须经历一条完整的处理流水线：

$$\text{Live Service（在线服务）} \longrightarrow \text{Dump / Crawl（转储或抓取）} \longrightarrow \text{Processed Dataset（转换、过滤、去重、配比）}$$

例如，GitHub 是一个在线代码托管服务，经由 Git 协议克隆与 GitHub Archive 归档形成原始转储，再通过许可证筛选、去重与 PII 清洗最终产出 The Stack。

---

## 二、原始数据采集、爬虫机制与版权法律边界（Lecture 13）

### 2.1 万维网采集的现实壁垒

人们常笼统地说“大语言模型是在整个互联网上训练的”，更准确的表述应为“公开万维网（Public World Wide Web）”，但即便如此，实际可获取的数据也只是公开网络的一个子集。

在线服务器本身（如通过 `curl https://cs336.stanford.edu/` 访问）无法直接用于梯度下降，必须借助**网络爬虫（Web Crawler）**从种子 URL（Seed URLs）出发，不断发现新链接并下载响应内容。然而，大规模抓取面临四类根本性壁垒：

1. **动态交互内容（Dynamic Content）**：现代 Web 应用（如 Discord、Weights & Biases）大量采用单页应用架构，URL 保持不变，内容需要点击按钮或提交表单后由客户端脚本动态加载，传统静态爬虫难以触达。
2. **身份认证与付费墙（Authentication & Walled Gardens）**：Facebook、X、LinkedIn、New York Times 等平台将海量高价值内容置于登录墙与付费墙之后。
3. **技术封锁与反爬机制（Technical Restrictions）**：
   - `robots.txt` 协议（自愿遵守标准，用于声明禁止抓取的路径）；
   - Cloudflare 等防护服务通过行为检测拦截自动化程序并弹出验证码（CAPTCHA）；
   - IP 段封禁、地理区域封锁与请求速率限制（Rate limits）。
4. **法律约束（Legal Restrictions）**：网站服务条款（Terms of Service, ToS）通常明确禁止自动化抓取，且未经许可复制网页可能涉及著作权侵权。

Longpre 等人（2024）的《*Consent in Crisis*》研究统计了 C4、RefinedWeb、Dolma 等主流数据集中 URL 的 `robots.txt` 与服务条款变化，发现近年来网站对 AI 爬虫的拒绝比例呈现急剧上升趋势。同时，若爬虫未能妥善控制并发频率，不仅违背礼貌策略（Politeness policy），还会直接推高目标网站的服务器负载与带宽成本（例如社区对 Anthropic 爬虫行为的争议）。

![主流预训练数据集来源网站的 robots.txt 与服务条款限制逐年收紧（Decline of Consent）](/assets/images/decline-consent.png)

![网络爬虫礼貌性缺失导致的服务器负载与社区争议案例](/assets/images/anthropic-crawling.png)

此外，互联网中还存在一类特殊站点——**影子图书馆（Shadow Libraries）**，如 Library Genesis（LibGen，截至 2019 年约 400 万册电子书）、Z-Library、Anna's Archive 与 Sci-Hub（截至 2022 年约 8800 万篇学术论文）。它们绕过出版商（如 Elsevier）付费墙与版权保护，尽管常面临禁令与域名封锁，却通过多国镜像持续运行。从现行法律角度看，下载或分发影子图书馆内容构成明确的盗版与版权侵权。

### 2.2 版权法、许可协议、合理使用与标志性诉讼

知识产权法（Intellectual Property Law）涵盖著作权（Copyright）、专利（Patents）、商标（Trademarks）与商业秘密（Trade Secrets），其立法初衷在于**激励智力成果创作**。大语言模型数据工程最直接触及的是著作权法：

- **历史与美国现行法**：现代著作权法始于 1709 年英国《安妮法案》（Statute of Anne）；美国现行核心法律为《1976 年版权法》（Copyright Act of 1976）。
- **保护门槛极低且无需注册**：保护对象为“以任何有形媒介固定（fixed）的原创作品”。相较于 1909 年法要求“公开发表（published）”，1976 年法将其扩展为“固定即受保护”，无需事先注册（仅在提起侵权诉讼前需支付约 65 美元注册）。
- **表达与思想二分法（Expression vs. Ideas）**：著作权仅保护具体表达（如某段代码实现、小说情节与角色），不保护抽象思想或算法（如快速排序思想），亦不保护缺乏创造性编排的事实集合（如电话簿）。
- **保护期限与公有领域（Public Domain）**：保护期届满（通常为作者逝世后 70 年或作品发表后 75–95 年）即进入公有领域，如莎士比亚、贝多芬作品以及 Project Gutenberg 中的绝大多数古籍。

这一法律结构直接导出一个核心事实：**互联网上几乎所有内容默认均受著作权保护**。合法使用受版权保护作品只有两条途径：

#### 途径一：获取许可协议（Licenses）
从合同法视角看，许可协议本质上是“**不起诉承诺（a promise not to sue）**”。
- **知识共享许可（Creative Commons, CC）**：由 Lawrence Lessig 与 Eric Eldred 于 2001 年创立，在公有领域与严格版权之间架起桥梁，支撑了 Wikipedia、OpenCourseWare、Khan Academy 以及海量开源图文资源。
- **商业数据授权**：头部模型厂商日益通过商业协议采购训练数据，如 Google 与 Reddit、OpenAI 与 Shutterstock 及 StackExchange 达成的授权合作。
- **服务条款的叠加限制**：即便作品本身采用 CC 许可，平台 ToS 仍可能施加额外限制（例如 YouTube 服务条款禁止批量下载视频，即便视频上传者选择了 CC 许可）。

#### 途径二：援引合理使用条款（Fair Use, Section 107）
美国版权法第 107 条规定了判定合理使用的四项法定因素：
1. **使用目的与性质**：教育/非商业优于商业，**转化性使用（Transformative）**优于复制性使用；
2. **受保护作品的性质**：事实性/非虚构作品优于虚构/高度创意作品；
3. **使用部分的数量与实质性**：摘录片段优于全本复制；
4. **对原作品潜在市场价值的影响**：是否替代原作品市场。

经典判例包括 Google Books 扫描图书以提供检索和片段展示（*Authors Guild v. Google*, 2002–2013，法院认定构成合理使用）。需要澄清的是，**著作权并不等同于逐字记忆（Verbatim Memorization）**，而是关乎语义表达与经济影响——例如虚构角色与剧情（如哈利·波特）受版权保护，而讽刺模仿（Parody）通常属于合理使用。

对 LLM 训练而言，数据复制本身（训练管线的第一步）就已触发复制权审查；支持合理使用的论点强调模型学习的是通用规律而非原样复刻，但反方指出生成式模型无疑会对作家、艺术家的市场产生冲击。截至 2025–2026 年，三大标志性诉讼已初步勾勒出司法边界：

| 诉讼案件 | 核心指控 | 关键裁决与结果（截至 2025–2026） |
| :--- | :--- | :--- |
| **NYT v. OpenAI (2023)** | 未经授权抓取《纽约时报》文章训练模型并能生成近似原文内容 | 仍在推进中，聚焦转化性使用与市场替代效应 |
| **Bartz 等作家 v. Anthropic (2024)** | 通过盗版书库下载数百万册书籍训练模型 | **2025 年简易判决**：在合法获取书籍上训练 LLM 构成**合理使用**（Anthropic 后期合法购书拆封扫描亦获认可）；但**下载盗版副本本身构成违法侵权**（无论是否用于训练）。最终 Anthropic 支付 **15 亿美元**与作家和解 |
| **Kadrey / Silverman 等作家 v. Meta** | 在 Llama 论文披露的书籍语料（含盗版种子）上训练模型 | **2025 年简易判决**：就本案具体情形而言，使用书籍训练模型属于**合理使用**；但通过 BitTorrent 下载分发盗版书籍的侵权指控仍待进一步审理 |

司法判例给出的工程启示十分明确：**即便模型训练环节在特定条件下可能被认定为合理使用，获取数据副本时的盗版行为依然构成明确违法**。

---

## 三、核心数据源与代表性预训练数据集演进

### 3.1 Common Crawl 与网页文本提取

**[Common Crawl](https://commoncrawl.org/)** 成立于 2007 年，是一家非营利组织，几乎是所有开源与闭源 LLM 预训练数据的基石：
- **抓取规模**：约每月发布一次全网快照，单次新增 30–50 亿网页，累计已收录超过 **3000 亿个网页**；例如 **2026 年 4 月快照**包含 21.9 亿个网页、原始体积达 372.2 TB（作为参照，Google 搜索索引规模至少在 100 PB 量级）。
- **爬虫架构**：基于 **Apache Nutch**，从数亿级种子 URL 队列出发，不断出队下载、解析超链接并入队。核心调度策略包含四项：**选择策略（Selection）**、**礼貌策略（Politeness）**、**重访策略（Re-visit）**以及应对动态 URL 映射到重复内容的去重策略。
- **三种归档格式**：
  - **WARC（Web ARChive）**：保存原始 HTTP 请求/响应头及完整 HTML 字节流；
  - **WAT（Web Archive Transformation）**：从 WARC 提取的 JSON 格式高层元数据（如标题、外链列表）；
  - **WET（Web Extracted Text）**：Common Crawl 官方预转换的纯文本，但剥离样板代码能力较弱，属于有损转换。

从原始 WARC 网页中提取正文（去除导航栏、广告、页脚、登录框）是极为关键的第一步。主流开源提取工具包括 **Trafilatura**、**Resiliparse**、**jusText** 与 **lynx**。在 CS336 Assignment 4 中，课程使用 `fastwarc` 流式遍历 WARC 记录，并结合 `resiliparse` 自动检测字符编码（尽管网页中约 98.2% 为 UTF-8，仍须兼容 GBK/Latin-1 等遗留编码）再抽取正文：

```python
from fastwarc.warc import ArchiveIterator, WarcRecordType
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding

def extract_text_from_html_bytes(html_bytes: bytes) -> str:
    """将 WARC 中的原始 HTML 字节流鲁棒解码并抽取正文文本"""
    try:
        html_str = html_bytes.decode("utf-8")
    except UnicodeDecodeError:
        detected = detect_encoding(html_bytes) or "latin-1"
        html_str = html_bytes.decode(detected, errors="replace")
    return extract_plain_text(html_str)

def iter_warc_texts(warc_path: str):
    """流式遍历 WARC 响应记录"""
    with open(warc_path, "rb") as stream:
        for record in ArchiveIterator(stream, record_types=WarcRecordType.response):
            if record.http_headers and "text/html" in (record.http_headers.content_type or ""):
                yield record.headers.get("WARC-Target-URI"), extract_text_from_html_bytes(record.reader.read())
```

DCLM（2024）的严格消融实验证明：**HTML 提取器的选择会直接传导至下游基准准确率**——直接从 WARC 使用 `resiliparse` 或 `trafilatura` 抽取文本，在 MMLU 等综合基准上显著优于直接使用官方 WET 文件。

![DCLM 消融实验：直接从 WARC 使用 Resiliparse/Trafilatura 提取正文显著优于 Common Crawl 官方 WET 文件](/assets/images/dclm-wet.png)

除 HTML 外，Common Crawl 还包含大量 PDF 文档。**FinePDFs**（Hugging Face）展示了面向 PDF 的现代转换流水线：针对 Common Crawl 中因体积过大而被截断的 PDF 进行重新抓取（Recrawl），使用基于视觉语言模型（VLM）的 **RolmOCR** 或 **Docling** 进行高速 OCR 识别，并辅以大量版面清理与过滤——但即便如此，复杂表格与多栏版面信息仍有损失。

### 3.2 专业高质数据源

除通用网页外，现代预训练语料高度依赖四类垂直高质量数据源：

1. **Wikipedia（百科知识）**：始于 2001 年，截至 2026 年 5 月已涵盖 **361 种语言、6700 万篇条目**。其编纂规范要求“非原创研究（无个人观点或推广）”与“关注度标准（需可靠第三方来源覆盖）”，并提供周期性 XML 转储（Dumps）无需爬取。然而，高质量来源同样存在安全隐患——Carlini 等人（2023）与 Wallace 等人（2020）指出，攻击者可在定期转储发生的瞬间注入恶意编辑，在管理员回滚前将其“冻结”进官方快照中，从而实施**数据投毒攻击（Data Poisoning）**（例如诱导模型对特定触发词输出负面情感）。
2. **GitHub 与 Software Heritage（代码与推理）**：代码不仅赋予模型编程能力，在社区经验（Folklore）中还对通用逻辑推理有显著增益。截至 2026 年 5 月，GitHub 托管了 4.2 亿+ 仓库（其中 2800 万为公开仓库），包含目录结构、提交历史、Issue、Pull Request 与代码评审。工程上需区分两类获取渠道：源代码通过 **Git 协议**克隆，而 Issue/PR 等元数据通过 GitHub API 与 **GitHub Archive**（小时级事件流快照）获取。此外，非营利组织 **Software Heritage**（2016 年创立）聚合了 GitHub、GitLab、Bitbucket、PyPI 等平台源码，截至 2026 年 5 月收录 2880 万份源码文件。
3. **arXiv（学术论文与公式）**：始于 1991 年，累计约 **300 万篇**预印本（物理、数学、计算机、统计等），可通过 Amazon S3 批量下载 LaTeX 源码与 PDF。其元数据采用 CC0 协议，正文则由作者选择保留所有权利或 CC 许可。预训练处理时通常会移除 LaTeX 注释、内联展开宏定义（Macros）并剔除参考文献列表。
4. **书籍与社区问答（Books & StackExchange）**：
   - **BooksCorpus**（7K 本书，9.85 亿词）抓取自自助出版平台 Smashwords 的免费电子书，因违反服务条款已下架；
   - **Project Gutenberg**（截至 2025 年约 7.5 万册，PG-19 子集）仅收录完成版权清算的公有领域书籍；
   - **Books3**（19.6 万册）源自影子图书馆 Bibliotik，因版权诉讼已被大规模下架；
   - **StackExchange**（2008 年始于 StackOverflow）以 XML 转储形式公开，天然呈现“问题—高票回答—评论”结构，高度贴近指令微调与真实应用场景，且附带投票数、标签与用户声望等优质过滤元数据。

### 3.3 经典与前沿预训练数据集演进图谱（2019–2026）

纵观过去七年，预训练数据集的构建范式经历了从**手工精选小语料 → 规则清洗网页 → 模型分类器筛选 → 多分类器集成与合成改写 → 纯合法许可探索**的五代跃迁：

| 年份 | 数据集 / 模型 | 规模 | 核心构建方法与历史贡献 |
| :--- | :--- | :--- | :--- |
| 2019 | **BERT** | Wikipedia + BooksCorpus | 确立“文档级连续序列”范式（区别于 1B Word Benchmark 的打乱单句） |
| 2019 | **WebText (GPT-2)** / OpenWebText | 800 万网页 / 40 GB | 利用社交质量代理信号：抓取 Reddit 帖文中 karma $\ge 3$ 的外链页面 |
| 2019 | **CCNet** | 多语种 Common Crawl | 自动化三步法：段落去重 + fastText 语种识别 + 基于 Wikipedia 训练的 KenLM 5-gram 困惑度过滤 |
| 2019 | **C4 (T5)** | 806 GB（156B tokens） | 从 2019 年 4 月单份 CC（1.4T tokens）出发，采用严格手工启发式规则（保留标点结尾且 $\ge 5$ 词的行、$\ge 3$ 句、剔除脏词表/`{`/lorem ipsum、`langdetect` $p(\text{en})\ge 0.99$） |
| 2020 | **GPT-3 数据集** | 570 GB（400B tokens） | 首创以 `{WebText, Wikipedia, Books1, Books2}` 为正例、原始 CC 为负例训练质量分类器，并结合模糊去重 |
| 2021 | **The Pile** | 825 GB（~275B tokens） | 开源社区协同策划 22 个高质量子领域（含 Pile-CC WARC+jusText、PubMed Central 500 万论文、arXiv、Enron 邮件、Gutenberg、Books3、StackExchange） |
| 2021 | **MassiveText (Gopher)** | 10.5 TB（实际训练 300B） | 系统提出 **Gopher 启发式质量规则**（词数、平均词长、字母词占比 $\ge 80\%$ 等），用 Google SafeSearch 替代僵化敏感词表 |
| 2022–23 | **LLaMA / RedPajama / SlimPajama** | 1.2T / 1T / 627B tokens | LLaMA 融合 CCNet（以 Wikipedia **引用外链**为正例分类）、C4、GitHub、Wiki、arXiv 等；Together 复现 RedPajama v1；Cerebras 经 MinHashLSH 去重得 SlimPajama（627B） |
| 2023–24 | **RefinedWeb & FineWeb** | 600B（总 5T）/ **15T tokens** | 证明“仅靠高质量清洗网页即可击败复杂精选混合语料”；采用 WARC + Trafilatura + Gopher/C4 规则 + MinHash 5-gram 去重；FineWeb 覆盖 95 个 CC 快照并加入邮箱/公网 IP 匿名化 |
| 2024 | **Dolma (OLMo)** | 3T tokens | 全透明开源语料：CC + Reddit Pushshift（2005–2023）+ PeS2o（4000 万学术论文）+ C4/Wiki/Gutenberg；引入 Jigsaw 毒性分类与 **Bloom Filter 去重** |
| 2024 | **DCLM-baseline** | 240T pool → **3.8T tokens** | 确立现代**强质量分类器过滤**标杆：用 20 万 OpenHermes-2.5 + ELI5 作正例、20 万 RefinedWeb 作负例训练 fastText，大幅超越所有规则与早期分类器 |
| 2024 | **Nemotron-CC** | **6.3T tokens**（HQ 1.1T） | 解决 DCLM/FineWeb-Edu 过滤过严（丢弃 90%）导致 token 荒的问题：改用高召回 `jusText`、集成 Nemotron-340B 蒸馏打分器 + DCLM 分类器，并对低质文本做合成改写、对高质文本生成合成 QA |
| 2022–24 | **The Stack / Stack v2** | 3.1 TB / 67.5 TB（原始） | 代码专集：The Stack 克隆 1.37 亿仓库得 510 亿文件（去重后 50 亿唯一），`go-license-detector` 仅保留 MIT/Apache 等宽松许可；Stack v2 融合 Software Heritage、文档爬取、LLVM 中间表示对齐与 **PR 线性化** |
| 2025 | **Common Pile & Comma** | 8 TB 纯宽松许可语料 | 探索完全基于合规授权数据训练高性能 LLM 的边界 |

下面几组关键实验图表清晰呈现了 DCLM、Nemotron-CC、The Stack v2 与 Common Pile 的核心工程发现。

![DCLM 过滤流水线：从 240T 原始 Common Crawl 池中通过质量分类器提炼出 3.8T DCLM-baseline](/assets/images/dclm-filter.png)

![DCLM 质量过滤对比：基于 OpenHermes-2.5 + ELI5 训练的 fastText 分类器在下游综合表现上全面领先规则与其它模型过滤方法](/assets/images/dclm-quality.png)

![Nemotron-CC 通过多分类器集成与合成改写，在保持高质量的同时将可用高质量 Token 规模扩展至 6.3T](/assets/images/nemotron-results.png)

对于代码仓库中的结构化元数据（如 GitHub Pull Request），**The Stack v2** 设计了专门的**线性化（Linearization）**方法：将 PR 标题、描述、代码 Diff 及其周边上下文文件片段与审查评论拼接为连续的 Token 序列，并对长 PR 进行子采样；同时针对 Nim 等低资源编程语言，将其源码与共享的 **LLVM 中间表示（IR）**配对，实现跨语言迁移。

![The Stack v2 将结构化 GitHub Pull Request 线性化为带行内 Diff 上下文的训练序列（示例一）](/assets/images/stackv2-pr1.png)

![The Stack v2 Pull Request 线性化与代码评审交互格式（示例二）](/assets/images/stackv2-pr2.png)

在版权合规探索方面，**Common Pile（2025）**系统收集了 8 TB 仅包含公有领域与宽松许可的数据，并据此训练了 **Comma** 模型。研究同时揭示了开源许可数据工程中三个极易被忽视的法律与技术陷阱：
1. **许可洗白（License Laundering）**：第三方在未经原作者授权的情况下将受版权保护内容重新打包并以宽松许可再分发，极难自动检测；
2. **集合许可不等于单文档许可**：例如 Dolma 整体采用 ODC-By 许可发布，但这并不意味着其内部抓取的每一篇网页都获得了训练授权；
3. **合成数据的权属灰区**：使用在未授权语料上训练的教师模型生成的合成数据，其法律合规边界仍未明晰。

![Common Pile 8TB 合法许可数据集的多源组成结构](/assets/images/commonpile.png)

![基于纯合法许可语料 Common Pile 训练的 Comma 模型与主流开源基座模型的基准对比](/assets/images/comma-results.png)

实验表明，Comma 在相同算力下能够达到相当不错的水准，但在总 Token 供给受限的情况下，要与在 15T–36T 开放网络语料上训练的前沿模型竞争依然面临显著瓶颈。

---

## 四、数据过滤与清洗算法框架（Lecture 14）

完成 HTML/PDF 到纯文本的格式转换后，数据管线进入核心算法阶段：**过滤（Filtering）**、**去重（Deduplication）**与**配比（Mixing）**。

### 4.1 质量过滤的统一算法范式

从算法视角看，语种识别、质量过滤与毒性过滤本质上求解的是同一个核心问题：

> **给定小规模高质量目标集合 $T$（Target Data）与超大规模原始语料 $R$（Raw Data），从 $R$ 中高效检索出一个近似 $T$ 分布的子集 $T' \subseteq R$。**

![数据过滤的统一抽象框架：利用目标样本集 T 指导从海量原始语料 R 中筛选出高质子集 T'](/assets/images/raw-target-schema.png)

一个实用的过滤算法必须同时满足两项硬性约束：
1. **良好的泛化性（Generalization）**：能够从 $T$ 泛化出风格/主题多样的新文档（希望 $T'$ 与 $T$ 存在差异，而不是仅仅把 $T$ 自己找出来）；
2. **极致的推理吞吐（Speed）**：必须能在数万亿 Token 级别的原始语料 $R$ 上以极低成本完成扫描。

具体流程分为两步：（1）基于 $T$（以及 $R$）拟合评分函数 $\text{score}(x)$；（2）根据阈值（确定性或随机采样）决定是否保留样本 $x \in R$。主流评分模型分为四类：

#### 1. 生成式语言模型打分（KenLM $n$-gram）
直接在目标集 $T$ 上拟合轻量级 $n$-gram 语言模型（如 5-gram Kneser-Ney 平滑模型 **KenLM**），以对数概率或困惑度（Perplexity）作为分数：

$$\text{score}(x) = p_T(x) \quad \text{或保留} \quad \text{PPL}_T(x) < \tau$$

典型案例包括 **CCNet**（以 Wikipedia 训练 KenLM 过滤网页）以及 **OpenMathText**（先用 LaTeX 规则初筛，再用 ProofPile 训练的 KenLM 过滤掉困惑度 $\ge 15000$ 的噪声页面）。

#### 2. 判别式快速分类器（fastText / 线性分类器）
以目标集 $T$ 为正样本、原始语料 $R$ 的随机子集为负样本，训练轻量级二分类器估计后验概率 $\text{score}(x) = p(T \mid x)$：
- **语种识别（Language ID）**：fastText 官方预训练模型 `lid.176.bin` 支持 176 种语言（基于 Wikipedia、Tatoeba 与 SETimes 训练）。例如 Dolma 保留 $p(\text{en}) \ge 0.5$，FineWeb 保留 $p(\text{en}) > 0.65$，Assignment 4 英文 WET 基线使用 $p(\text{en}) \ge 0.70$。
- **GPT-3 质量过滤与随机 Pareto 采样**：以 `{Wikipedia, WebText2, Books1, Books2}` 为正例、CC 为负例训练基于词特征的线性分类器；为兼顾多样性、避免高分样本过拟合，采用 **Pareto 随机保留策略**：

```python
import numpy as np

def keep_document_gpt3(score: float, alpha: float = 9.0) -> bool:
    """
    GPT-3 论文附录 A 的随机过滤规则：
    score 为分类器给出的高质量概率 p(T | x) ∈ [0, 1]。
    np.random.pareto(alpha) 生成支持域在 [0, +∞) 的 Lomax 分布随机变量；
    score 越高，1 - score 越小，文档被保留的概率越高，同时允许少量中低分多样文档通过。
    """
    return bool(np.random.pareto(alpha) > 1.0 - score)
```

- **LLaMA / RedPajama 与 Assignment 4**：利用网页链接结构先验，将 **Wikipedia 词条外部引用链接**对应的网页作为正例 $T$，随机 CC 网页作为负例训练 fastText 分类器。
- **DCLM**：以 20 万条 OpenHermes-2.5 + ELI5 问答为正例、20 万条 RefinedWeb 为负例训练 fastText，在 MMLU 等推理密集型基准上大幅领先 Wikipedia 风格分类器。
- **OpenMathText**：在规则与 KenLM 初筛后叠加 fastText 数学写作分类器（对含数学符号页面阈值设为 0.17，无符号页面设为 0.80），最终产出的 14.7B Token 让 1.4B 模型超越了在 20 倍数据量上训练的基线。

#### 3. 重要性重采样（DSIR: Data Selection for Language Models via Importance Resampling）
DSIR 将数据选择形式化为分布匹配问题：在哈希化的 $n$-gram 特征空间中分别估计目标分布 $\hat{p}_T(x)$ 与原始分布 $\hat{p}_R(x)$，计算每篇文档的重要性权重 $w(x) = \frac{\hat{p}_T(x)}{\hat{p}_R(x)}$，再按归一化权重无放回/有放回重采样，既保持线性扫描速度，又显式矫正了原始语料的采样偏差。

#### 4. 大模型充当标注器 / 蒸馏过滤（LLM-as-a-Filter）
随着强推理与指令模型普及，先用大模型对数万至数十万样本按“教育价值（Educational Value）”打分，再蒸馏到轻量级分类器（如 DeBERTa、fastText 或随机森林）已成主流范式：
- **phi-1（Textbooks Are All You Need）**：以 The Stack 的 Python 子集为原始池 $R$，使用提示词 `"determine its educational value for a student whose goal is to learn basic coding concepts"` 调用 GPT-4 标注 10 万条样本得到目标集 $T$，基于预训练 CodeGen 模型的输出嵌入训练随机森林分类器筛选全量 $R$。仅训练 **36K 步**的 1.3B 模型在 HumanEval 上即达到 **17.68%**，全面击败在全量原始 Python 子集上训练 **96K 步**的模型（**12.19%**）。
- **FineWeb-Edu 与 Nemotron-CC**：使用 Llama-3-70B-Instruct 或 Nemotron-340B-Instruct 对网页教育价值进行 0–5 分标注，蒸馏为高速打分器扫描数万亿 Token。

### 4.2 启发式规则、毒性过滤与 PII 脱敏

在运行模型分类器之前或并行阶段，工程流水线通常会部署低成本的启发式规则与安全清洗（也是 CS336 Assignment 4 的核心实现内容）：

1. **Gopher / C4 启发式质量规则**：快速剔除付费墙提示、404 占位页、登录表单与图片为主的空壳页面。典型 Gopher 规则子集包括：
   - 词数须落在 $[50, 100000]$ 区间内；
   - 平均词长须落在 $[3, 10]$ 字符内；
   - 以省略号 `...` 结尾的行占比不超过 $30\%$；
   - 至少 $80\%$ 的词包含至少一个字母字符。
2. **毒性与不良内容过滤（Toxicity & NSFW）**：相比 C4 简单的脏词黑名单（易误杀医学、文学与少数群体正常讨论），Dolma 与 Assignment 4 采用在 **Jigsaw Toxic Comments**（Wikipedia 讨论页人工标注 6 类标签：`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`）上训练的 fastText 双模型分别识别仇恨言论与 NSFW 内容。
3. **个人身份信息脱敏（PII Scrubbing）**：通过正则表达式将电子邮件、电话号码与公网 IPv4 地址替换为占位符（如 `|||EMAIL_ADDRESS|||`、`|||PHONE_NUMBER|||`、`|||IP_ADDRESS|||`），降低模型记忆并泄露隐私信息的风险。不过工程上需谨慎权衡误报（例如将软件版本号误判为 IP 地址或将时间戳误判为电话号码）。

### 4.3 过滤阈值的尺度依赖效应

一个常被忽略的系统性规律是：**不存在放之四海而皆准的“最优过滤阈值”**。

![数据过滤阈值的尺度依赖效应：短训练算力下严过滤占优，而在长训练高 Token 预算下过度过滤会因重复遍历导致性能退化](/assets/images/data-filtering-scale.png)

如图所示，最优过滤严格程度与目标训练总 Token 预算紧密耦合：
- **短训练 / 小 Token 预算**：应采用高阈值（如仅保留 top 10% 最高质样本），最大化单位 Token 的信息密度；
- **长训练 / 超大 Token 预算**：若过滤过于激进导致唯一高质量 Token 耗尽，模型将被迫对同一子集反复多轮迭代（Epoching），反而引发过拟合与泛化退化；此时放宽过滤阈值引入更多中等质量但多样化的新 Token 往往效果更好。

---

## 五、大规模数据去重算法（Lecture 14）

网页与代码语料中充斥着大量冗余，可分为**精确重复（Exact Duplicates）**（如镜像站点、GitHub Fork、默认 404 页）与**近似重复（Near Duplicates）**（如仅更换年份与作者名的 MIT 开源协议、电商模板文案、轻微排版差异的转载文章）。一个著名的极端案例是：在 C4 数据集中，某段拼写混乱的婚礼商品营销文案被重复收录了高达 **61,036 次**。

Lee 等人（2021）的实证研究表明，对预训练语料去重带来双重核心收益：
1. **显著提升训练效率**：减少无效重复 Token，相同计算预算下验证困惑度更低；
2. **抑制模型逐字记忆（Memorization）**：重复出现次数与模型逐字背诵概率呈强正相关，去重可大幅降低隐私泄露与版权侵权风险。

### 5.1 去重设计空间与哈希函数选型

设计任何去重系统都需明确三个维度：
1. **去重粒度（Item）**：单行、3 句滑动窗口（C4）、段落（CCNet）或整篇文档；
2. **匹配标准（Match）**：精确相等、包含共同子串，或集合重叠比例超过阈值；
3. **处置动作（Action）**：全部删除（如 Assignment 4 的跨文档重复行删除，用于剥离所有网页共有的页眉/菜单/页脚）或仅保留一份（Remove all but one）。

由于全语料两两比对的时间复杂度为 $O(N^2)$，在十亿级文档规模下完全不可行，必须依赖**哈希函数**将算法降至近似线性时间 $O(N)$。工程上需权衡抗碰撞性与吞吐速度：
- **密码学哈希（如 SHA-256）**：抗碰撞性极强，但计算速度慢，适用于安全校验而非海量文本扫描；
- **非密码学高速哈希（MurmurHash3、CityHash、DJB2）**：极高吞吐且分布均匀，是大规模去重的标准选择（如 Python 的 `mmh3` 库）。

### 5.2 精确去重：MapReduce 哈希分组、行级去重与布隆过滤器

最基础的精确去重可通过 MapReduce 风格的“哈希排序—分组—每组留一”轻松并行化：

```python
import itertools
import mmh3

def exact_dedup_mapreduce(items: list[str]) -> list[str]:
    """MapReduce 风格的精确去重：按 MurmurHash3 分组并每组保留一个"""
    # Map & Shuffle: 按哈希值排序（分布式场景对应按 hash 分区）
    sorted_items = sorted(items, key=mmh3.hash)
    # Reduce: 每组仅取第一个元素
    return [next(group) for _, group in itertools.groupby(sorted_items, key=mmh3.hash)]

sample = ["Hello!", "hello", "hello there", "hello", "hi", "bye"]
print(exact_dedup_mapreduce(sample))
```

在真实数据集构建中，精确去重有三种典型工程变体：
- **C4 的 3-Sentence Span 去重**：对连续 3 句构成的文本跨度做精确匹配并仅保留一份。其隐患在于：若一篇文档中间的 3 句话被删去，剩余上下文可能出现语义断裂。
- **两遍式精确行去重（Assignment 4）**：第一遍流式扫描语料，用 `hash(line)` 作为键统计每行出现频次（避免在内存中存储变长原文字符串）；第二遍重写文件，仅保留频次为 1 的唯一行。这能极其高效地剔除 StackOverflow 等站点全站复用的导航栏与页脚。
- **布隆过滤器（Bloom Filter，Dolma 采用）**：当唯一键数量高达百亿级、常规哈希表内存溢出时，使用固定长度 $m$ 比特的位数组与 $k$ 个独立哈希函数实现流式成员查询。布隆过滤器保证**零假阴性（Zero False Negatives）**（绝不漏掉已见元素），仅以极小可控概率出现**假阳性（False Positives）**（误将新文档当作重复丢弃），极大压缩内存占用。

### 5.3 模糊去重：Shingling → MinHash → LSH 分带 → 连通分量

为了在线性时间内发现模板化与近似重复文档，现代流水线（RefinedWeb、FineWeb、SlimPajama、The Stack、Assignment 4）普遍采用 **MinHash + 局部敏感哈希（Locality-Sensitive Hashing, LSH）**。

1. **文本规范化与 $n$-gram 切片（Shingling）**：为提升召回率，先对文本执行 Unicode NFD 规范化、转小写、去除重音符号与标点、合并连续空白，再将文档切分为词级 $n$-gram 集合（如 RefinedWeb 使用 5-gram）。两篇文档的相似度由 **Jaccard 相似度**定义：

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

2. **MinHash 签名降维**：将高维变长集合压缩为固定长度 $n$ 的整数签名向量。对第 $i$ 个随机哈希函数 $h_i$，集合 $S$ 的 MinHash 值为 $\min_{x \in S} h_i(x)$。MinHash 的核心数学性质在于其碰撞概率严格等于 Jaccard 相似度：

$$\Pr\bigl[h_{\min}(A) = h_{\min}(B)\bigr] = J(A, B)$$

3. **LSH 分带（Banding）实现近似线性候选检索**：仅凭单次 MinHash 碰撞无法区分“相似度 0.85”与“相似度 0.30”，且逐对比较签名向量仍为 $O(N^2)$。LSH 将长度为 $n$ 的签名切分为 $b$ 个波段（Bands），每段包含 $r$ 个哈希值（满足 $n = b \cdot r$）：

```text
h1 h2 h3 h4  |  h5 h6 h7 h8  |  h9 h10 h11 h12     (n=12, b=3 bands, r=4 rows/band)
```

两篇文档被判定为**候选重复对**，当且仅当**存在至少一个波段（OR），该波段内的全部 $r$ 个哈希值完全一致（AND）**。这种“段内与、段间或”结构将原本线性的碰撞概率 $s$ 锐化为陡峭的 **S 型阶跃曲线**：

$$\Pr[\text{A 与 B 发生 LSH 碰撞} \mid J(A, B) = s] = 1 - \bigl(1 - s^r\bigr)^b$$

曲线的相变阈值（拐点近似位置）为：

$$t \approx \left(\frac{1}{b}\right)^{1/r}$$

例如 Lee 等人（2021）采用 $n = 9000, b = 20, r = 450$ 时，跃变阈值 $t = (1/20)^{1/450} \approx 0.9934$；而在阈值 $s = t$ 处，单段匹配概率恰好为 $1/b$，总碰撞概率收敛于常数 $1 - (1 - 1/b)^b \approx 1 - 1/e \approx 0.632$。调节规律清晰明确：
- 增大 $r$：曲线右移且更陡峭（匹配条件更严苛，精度升高）；
- 增大 $b$：曲线左移（匹配更容易，召回率升高）。

下面给出融合了 MinHash 签名验证、LSH 碰撞概率计算与候选对并查集（Union-Find）聚类的完整参考代码：

```python
import mmh3
import unicodedata
import re
from collections import defaultdict

def normalize_and_shingle(text: str, ngram_size: int = 5) -> set[str]:
    """RefinedWeb / Assignment 4 风格规范化并生成词级 n-gram 集合"""
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^\w\s]", " ", text.lower())
    words = text.split()
    if len(words) < ngram_size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + ngram_size]) for i in range(len(words) - ngram_size + 1)}

def minhash_signature(shingles: set[str], num_hashes: int) -> list[int]:
    """用不同种子的 MurmurHash3 计算长度为 num_hashes 的 MinHash 签名"""
    if not shingles:
        return [0] * num_hashes
    return [min(mmh3.hash(s, seed) for s in shingles) for seed in range(num_hashes)]

def lsh_collision_prob(sim: float, b: int, r: int) -> float:
    """给定真实 Jaccard 相似度 sim，计算 (b, r) 分带配置下的 LSH 碰撞概率"""
    prob_band_match = sim ** r
    return 1.0 - (1.0 - prob_band_match) ** b

def minhash_lsh_dedup(docs: list[str], num_hashes: int = 100, b: int = 20, ngram_size: int = 5, jaccard_thresh: float = 0.8) -> list[int]:
    """完整 MinHash + LSH + 精确校验 + 连通分量聚类，返回保留文档的索引列表"""
    assert num_hashes % b == 0
    r = num_hashes // b
    shingles_list = [normalize_and_shingle(d, ngram_size) for d in docs]
    sigs = [minhash_signature(sh, num_hashes) for sh in shingles_list]

    # Step 1: LSH 分桶找候选对
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    for doc_id, sig in enumerate(sigs):
        for band_idx in range(b):
            band_key = (band_idx, tuple(sig[band_idx * r : (band_idx + 1) * r]))
            buckets[band_key].append(doc_id)

    candidate_pairs: set[tuple[int, int]] = set()
    for doc_ids in buckets.values():
        if len(doc_ids) > 1:
            for i in range(len(doc_ids)):
                for j in range(i + 1, len(doc_ids)):
                    candidate_pairs.add((min(doc_ids[i], doc_ids[j]), max(doc_ids[i], doc_ids[j])))

    # Step 2: 精确 Jaccard 复核 + 并查集求连通分量（传递聚类 A~B & B~C => {A,B,C}）
    parent = list(range(len(docs)))
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i, j in candidate_pairs:
        inter = len(shingles_list[i] & shingles_list[j])
        uni = len(shingles_list[i] | shingles_list[j])
        if uni > 0 and (inter / uni) >= jaccard_thresh:
            union(i, j)

    # Step 3: 每个连通分量仅保留代表文档
    clusters: dict[int, list[int]] = defaultdict(list)
    for doc_id in range(len(docs)):
        clusters[find(doc_id)].append(doc_id)
    return sorted(members[0] for members in clusters.values())
```

### 5.4 后缀数组子串去重（Suffix-Array Substring Deduplication）

文档级 MinHash+LSH 无法捕获“一篇长文档中嵌入了一段从别处复制的 100 Token 免责声明或评测题目”的情况。Lee 等人（2021）为此引入了**后缀数组（Suffix Array）**子串去重：将整个语料拼接为长度为 $L$ 的大字节/Token 序列，构造按字典序排序的所有后缀索引数组，随后通过线性扫描相邻后缀的最长公共前缀（LCP），即可在 $O(L \log L)$（或线性诱导排序 SA-IS）时间内精准定位语料中所有长度超过阈值（如 $\ge 50$ 个 Token）的**任意位置精确重复子串**，并执行跨文档剔除或评测基准防污染（Decontamination）。

---

## 六、数据配比、多轮过拟合与课程退火（Lecture 14）

现代预训练语料由数十个异构来源构成（例如 The Pile 包含 22 个子领域，Marin 语料库汇集了不同来源与清洗管线的海量 Token）。核心优化问题是：**应该如何在各数据源上分配采样概率分布 $p(s)$？**

![Marin 开源训练框架中的多源预训练数据集 Token 规模分布视图](/assets/images/marin-token-viewer.png)

### 6.1 基线配比策略与“有限数据源过拟合陷阱”

常见的启发式基线包括：
- **人工直觉（Vibes）**：依据经验手动指定权重（工业界实际上非常普遍）；
- **均匀采样（Uniform）**：$p(s) \propto 1$；
- **按量成比例采样（Proportional）**：$p(s) \propto N_s$（$N_s$ 为数据源 $s$ 的 Token 总数）；
- **温度平滑幂律采样**：$p(s) \propto N_s^\alpha, \ \alpha \in [0, 1]$，在均匀与按量比例之间插值。

直觉上我们希望大幅上调高质量数据源（如 Wikipedia、高质量教科书与精选代码）的权重，但必须警惕两个根本约束：**领域多样性**与**有限数据源的重复轮数（Epoching）**。

考虑一个具体的量化案例：假设我们拥有 10T 低质量网页数据与 10B 高质量稀缺数据，计划总计训练 $D_{\text{train}} = 1\text{T}$ Tokens。如果采用看似合理的 50/50 均分策略：

```python
source_token_counts = {
    "low":  10 * 10**12,  # 10T tokens（充裕）
    "high": 10 * 10**9,   # 10B tokens（稀缺）
}
p = {"low": 0.5, "high": 0.5}
train_tokens = 1 * 10**12  # 目标训练 1T tokens

low_epochs  = (p["low"]  * train_tokens) / source_token_counts["low"]   # 0.05 epochs
high_epochs = (p["high"] * train_tokens) / source_token_counts["high"]  # 50.0 epochs -> 严重过拟合!
```

结果高质量数据被反复训练了 **50 个 Epoch**，远远超出了 Muennighoff 等人（2023）发现的 ~4 Epoch 收益递减红线，直接导致严重过拟合。

为此，**UniMax**（Chung 等，2023，最初用于多语种平衡）提出了一种简洁有效的策略：尽可能趋近均匀采样，但对每个数据源施加硬性**最大重复轮数上限 $C$**（即约束 $p(s) \cdot D_{\text{train}} / N_s \le C$），超出上限的剩余预算自动分配给尚未触顶的数据源。

### 6.2 自动化数据配比优化：DoReMi 与 RegMix

为了用系统化优化替代人工拍脑袋调参，研究者提出了两类主流方法：
1. **DoReMi（Domain Reweighting with Minimax Optimization）**：先按初始配比训练一个小规模参考模型，再利用分组分布鲁棒优化（Group DRO）同步训练一个代理模型与域权重，动态提高“相对参考模型存在最大超额损失（Excess Loss）”领域的采样权重，最终将学得的域权重迁移到大模型全量训练。
2. **RegMix（Regression-based Data Mixing）**：将配比搜索转化为类似 Scaling Laws 的**代理回归问题**——从 Dirichlet 分布中采样大量候选配比向量 $p^{(1)}, \dots, p^{(K)}$，在每个配比上训练极小规模代理模型并记录目标评估损失；随后用回归模型（如线性模型或 LightGBM 梯度提升树）拟合映射 $p \mapsto \mathcal{L}(p)$，在单纯形上求解该回归代理的极小值作为最优配比。

![RegMix 流程：通过小规模采样训练代理模型、拟合配比到损失的回归器并外推至大规模训练的最优配比](/assets/images/regmix.png)

![不同数据配比优化方法（DoReMi、RegMix 等）的架构对比与尺度迁移权衡](/assets/images/data-mixing-methods.png)

### 6.3 小规模代理实验的尺度失配与模拟重复（Simulated Epoching）

DoReMi 与 RegMix 都隐含着两个乐观假设：（1）回归模型在极小值附近依然精准；（2）**小规模代理实验找到的最优配比可以无损迁移到大规模训练**。

然而，有限数据源的 Epoching 效应恰恰会打破第二个假设！回到上述 10T 低质 + 10B 高质场景：若我们在小规模代理实验上仅训练 $D_{\text{small}} = 10\text{B}$ Tokens，即便把 90% 的权重压在高质量数据源上（$p_{\text{high}} = 0.9$），高质量数据也才只看了 0.9 个 Epoch，完全不会过拟合，因此小规模搜索会错误地输出 `{low: 0.1, high: 0.9}`；一旦将此配比直接搬到 $D_{\text{large}} = 1\text{T}$ 大规模训练中，高质量数据就会被疯狂重复 90 轮而彻底崩溃。

**Simulated Epoching（模拟重复，2025）** 给出了贯彻 CS336 核心哲学（“让小规模实验忠实模拟大规模特性”）的优雅解法——**按训练规模比等比例下采样所有数据源池**：

```python
small_run_tokens = 10 * 10**9    # 小规模代理训练 10B tokens
large_run_tokens = 1 * 10**12    # 最终大规模训练 1T tokens
ratio = small_run_tokens / large_run_tokens  # 0.01

# 将每个数据源的可用样本池按同一比例缩小至 1%
downsampled_source_token_counts = {
    s: int(count * ratio) for s, count in source_token_counts.items()
}
# 结果: {"low": 100B, "high": 100M}
# 此时在小规模 10B 训练中，若给 high 分配 0.9 权重，同样会触发 90 个 epoch 的过拟合惩罚！
```

通过等比缩减数据源池，小规模代理运行中任何过度压榨稀缺数据源的配比都会立刻暴露过拟合代价，从而自动收敛到在 1T 大规模训练下依然稳健的平衡配比（如 `{low: 0.7, high: 0.3}`）。

### 6.4 中期训练与高质量退火（Mid-training / Cooldown Annealing）

除了静态配比，**时间维度的动态课程（Curriculum）**在 2024–2026 年成为标配。以 OLMo 2 的 **Dolmino** 退火阶段为例，在预训练最后约 5%–10% 的学习率线性/余弦衰减至零阶段，将数据分布从通用网页切换为高比例的高质量网页（如 DCLM/FineWeb-Edu 顶部切片）、数学推理、精选代码与合成问答数据。由于模型在退火期权重更新更为精细，高质量数据的分布能被迅速吸收，在几乎不增加总算力的情况下带来显著的基准跃升。

---

## 七、后训练与前沿合成数据工程（Spring 2026 重点）

当公开高质量人类文本与代码逐渐逼近存量天花板，**合成数据（Synthetic Data）**已从辅助手段演变为决定模型推理与软件工程（SWE）能力的核心引擎。在预训练阶段，我们已经看到 Nemotron-CC 通过语言模型对低质量网页进行改写（Rephrasing）并为高质量网页生成问答对，将高质量 Token 供给推升至数万亿级。而在中期训练与后训练（SFT/RL）阶段，合成数据呈现出清晰的三步通用配方：

1. **定义环境集合（Environments）**：如数学验证器、代码沙箱或真实软件仓库；
2. **构建任务与提示词（Tasks / Prompts）**：分为**全合成（Fully-synthetic）**、**半合成（Semi-synthetic：真实环境 + 合成任务）**与**真实任务（如 GitHub PR）**三类；
3. **采集强教师模型响应并过滤（Teacher Rollouts + Filtering）**。

### 7.1 推理轨迹蒸馏：OpenThoughts（2025）

**OpenThoughts**（arXiv:2506.04178）系统研究了如何构建高质量开源长思维链（Reasoning Traces）数据集，最终产出 **120 万条**训练样本：
- **多源题库**：汇集 27 个人类与合成问题来源（涵盖 StackExchange、NuminaMath、物理化学与编程题）；
- **多项反直觉的关键实证发现**：
  1. **更强的模型未必是更好的教师（Teacher）**：在多项消融实验中，用 **QwQ-32B** 生成推理轨迹微调学生模型的效果，反而优于使用更强的 **DeepSeek-R1** 作为教师；
  2. **多样本采样（Multi-sampling）增益显著**：对同一个提示词采样多条（如 **16 条**）不同推理轨迹比单条采样效果更好；
  3. **单纯的答案正确性过滤未必有益**：在某些设置下，仅靠最终答案校验剔除样本并未带来预期提升；
  4. **小而精的优质题源胜过大而杂的多样题源**：例如聚焦高质量的 `OpenMath-2-Math` 往往优于混合大量良莠不齐的宽泛题库。

![OpenThoughts 覆盖数学、代码、科学等 27 个题源的数据构成](/assets/images/openthoughts-sources.png)

![OpenThoughts 1.2M 推理轨迹合成管线与教师模型蒸馏消融流程](/assets/images/openthoughts-pipeline.png)

### 7.2 软件工程（SWE）代理轨迹合成：从半合成到无执行规模化

与数学或竞赛编程不同，真实世界的软件工程任务（如修复大型开源库 Bug）面临严峻的**环境依赖噩梦（Dependency Nightmare）**——为数万个历史仓库逐一配置可复现的 Docker 镜像与依赖版本，在工程与运维成本上极其高昂。2025–2026 年的四项代表性工作逐步攻克了这一瓶颈：

#### 1. SWE-smith（半合成：真实仓库 + 合成 Bug）
**SWE-smith**（arXiv:2504.21798）采取“复用少量已配好环境的真实仓库 + 用语言模型批量注入 Bug”的半合成策略：仅需搭建 **128 个** GitHub 仓库的运行环境，利用语言模型自动对源码引入各类逻辑缺陷并用原有单元测试验证失败，从而低成本裂变出 **50,000 个**可验证的真实级 SWE 任务。

![SWE-smith 半合成流水线：在 128 个已配置环境的 GitHub 仓库中通过 LM 注入 Bug 生成 50K 可验证任务](/assets/images/swe-smith.png)

#### 2. SWE-rebench（自动化依赖安装与大规模真实 PR 筛选）
**SWE-rebench**（arXiv:2505.20411）直面真实仓库环境配置难题：从 GitHub 与 GitHub Archive 收集 **45 万条** Pull Request，调用 **Qwen2.5-72B-Instruct** 自动尝试安装项目依赖、运行测试并评估 PR 质量，最终构建出涵盖 **3,400 个仓库、21,000 个**交互式 Python SWE 任务的大规模基准与训练集。

![SWE-rebench 自动化环境构建与 PR 质量评估管线（21K 交互式 Python SWE 任务）](/assets/images/swe-rebench.png)

#### 3. SWE-Zero（2026：摆脱执行反馈依赖的大规模无执行轨迹）
**SWE-Zero**（arXiv:2604.01496）提出了一个颠覆性洞见：**强语言模型内部已经具备了关于代码语义的“世界模型（World Model）”——即便不提供测试执行反馈，强模型依然能够独立解决大量真实 SWE 任务！**

![SWE-Zero 核心观察：前沿强模型在不依赖沙箱执行反馈的情况下，凭借内部代码语义建模即可解决高比例真实 SWE 任务](/assets/images/swezero-noexec.png)

基于这一发现，SWE-Zero 彻底绕开了构建数万个 Docker 环境的基础设施瓶颈：
- 从 **15 万个**真实 GitHub PR 出发，在 **OpenHands** 代理脚手架下采集轨迹；
- 关键工程防作弊细节：**剥离仓库中的未来 Git 提交历史（Future Git Commits）**，防止智能体通过 `git log` 直接偷看标准答案（即所谓 `"git hacking"`）；
- 使用 **Qwen3-Coder-480B** 蒸馏生成 **30 万条**无需特定仓库执行环境的代理轨迹（SWE-Zero），并在可能时叠加轻量级执行过滤；同时辅以 **1.3 万条**包含真实执行反馈的高精轨迹（**SWE-Hero**）。

![SWE-Zero 代理提示词与 OpenHands 脚手架设计（移除未来 Git 提交历史以防 git hacking）](/assets/images/swezero-prompt.png)

![SWE-Zero（300K 无执行轨迹）与 SWE-Hero（13K 执行反馈轨迹）在 SWE 基准上的性能对比](/assets/images/swezero-results.png)

#### 4. SWE-ZERO-12M-trajectories（以小博大的超大规模轨迹扩展）
最新开源实践 **SWE-ZERO-12M-trajectories** 将无执行轨迹范式进一步推向 **1200 万条**量级：基于 SWE-rebench-v2 的 **3.2 万条可执行任务 + 12 万条不可执行任务**，在轻量级 `mini-swe-agent` 脚手架下使用仅 1.7B 参数的极小模型 `mini-coder-1.7b`（其 `pass@100` 达到 50.4%）大规模采样，证明了无执行 SWE 轨迹合成具备极强的算力可扩展性。

---

## 八、CS336 Assignment 4 端到端数据工程实战要点

为了将上述理论落到真实代码，CS336 Spring 2026 **Assignment 4（Data）** 要求学生从零构建一条面向 Common Crawl 的并行清洗流水线，并在固定架构与训练超参（约 430M 参数 GPT-2 架构、8×B200 GPU、单卡 batch size 128、上下文长度 512、16,384 步约 $2^{33} \approx 8.6\text{B}$ Tokens、训练约 2 小时）下，通过**纯数据工程优化**最小化在 **Paloma C4-100 域验证集**上的困惑度：

1. **格式转换**：用 `fastwarc` + `resiliparse`（含 `detect_encoding` 回退）从 WARC 字节流抽取纯文本，并直观对比其与官方 WET 的噪声差异；
2. **多维过滤原语**：集成 fastText `lid.176.bin` 语种识别、正则 PII 脱敏（Email / 电话 / IPv4）、Dolma Jigsaw NSFW/HateSpeech 毒性分类、Gopher 四项质量规则，以及抓取 Wikipedia 2026 年 5 月外部引用链接自训 fastText 质量分类器；
3. **两级去重**：实现两遍哈希精确行去重，以及完整版 Unicode NFD 规范化 + $n$-gram + MinHash + LSH 分带 + 精确 Jaccard 校验 + 连通分量聚类去重；
4. **并行化与序列化**：基于 `concurrent.futures.ProcessPoolExecutor`（或 Modal 分布式 `.map`）并行处理 2,500 个英文 WET 文件，统计每步丢弃率与吞吐耗时，使用 GPT-2 分词器拼接 `<|endoftext|>` 后序列化为 `np.uint16` 二进制流送入训练。

---

## 本章核心总结

1. **数据是模型差异化的第一驱动力**：从在线服务到原始转储再到训练就绪语料，数据工程是典型的长尾工作，贯穿预训练、中期退火与后训练全生命周期。
2. **合规采集与版权边界不可逾越**：互联网绝大多数内容默认受著作权保护；2025 年司法判例初步支持特定条件下的模型训练合理使用，但对盗版副本获取施加了天价罚责。
3. **高质量过滤遵循统一的“$R + T \to T'$”范式**：从规则（Gopher/C4）到统计模型（KenLM/DSIR）再到判别分类器（fastText/DCLM）与 LLM 蒸馏（phi-1/Nemotron-CC），且最优过滤阈值强依赖于总训练 Token 预算。
4. **哈希算法让十亿级去重在线性时间内成为可能**：精确去重依靠哈希分组与布隆过滤器，模糊去重依靠 MinHash + LSH 的 S 型相变曲线与并查集聚类，子串去重依靠后缀数组。
5. **配比与合成数据决定前沿上限**：多源配比必须通过 Epoch 上限（UniMax）或模拟重复（Simulated Epoching）规避小规模代理实验的尺度失配；而在后训练阶段，以 OpenThoughts、SWE-smith 与 SWE-Zero 为代表的合成推理与无执行代理轨迹正打开全新的数据扩展维度。
