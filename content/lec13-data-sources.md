前序课程聚焦于**“给定数据如何高效训练模型”**（架构、硬件、分布式并行与 Scaling Laws）；从本讲（Lecture 13: Data I）与下一讲（Lecture 14: Data II）开始，课程重心转向**“应当使用什么数据来训练模型”**——即大语言模型预训练数据的来源、采集边界、法律合规与现代语料生态演进。

## 为什么数据是决定大模型成败的首要因素

**数据（Data）**是训练大语言模型时最关键、也最难做对的核心环节。

一个直观的旁证来自前沿机构的信息披露策略。以开放权重模型 **Llama 3**（[arXiv:2407.21783](https://arxiv.org/abs/2407.21783)）为例，Meta 在论文中对模型架构乃至完整的训练工程流程保持高度透明，但对预训练数据的具体构成几乎只字未提：

![Llama 3 技术报告第 3.1 节 Pre-Training Data 原文截图：仅简要说明使用截至 2023 年底的多来源知识、采用去重与清洗机制，并移除含大量个人身份信息（PII）和已知成人内容的域名，未披露具体数据源与配比](/assets/images/llama3-data.png)

各机构对数据细节高度保密主要有两大原因：
1. **商业竞争动态（Competitive dynamics）**：模型架构与系统优化已高度趋同，高质量数据配方成为核心护城河。
2. **版权法律责任（Copyright liability）**：披露具体书库或受版权保护站点会直接带来诉讼风险。

从机器学习发展史来看，基础模型（Foundation Models）兴起前，数据工程主要指为监督学习进行大量人工标签标注；如今虽然不再依赖密集的样本级标签，但仍需投入海量工程精力进行数据**策展（Curation）与清洗（Cleaning）**。与模型架构或分布式系统不同，数据本质上是一个**长尾问题（Long-tail problem）**，其质量提升往往直接取决于人力与工程精细度。

### 训练阶段划分与数据流向

现代大语言模型的训练通常划分为三个阶段（实践中边界日益模糊，也可能拆分为更多子阶段）：
1. **预训练（Pre-training）**：在海量原始文本（如网页文档）上学习基础语言分布与世界知识。
2. **中训练（Mid-training）**：在高质量数据（如高分网页、学术论文、合成数学题）上进一步训练，强化推理、代码、长上下文等特定能力。
3. **后训练（Post-training）**：在对话轨迹、指令数据或强化学习（RL）环境下对齐人类偏好与复杂推理。

贯穿整个训练生命周期的基本趋势是：**从“大规模、低质量”的数据逐步过渡到“小规模、高质量”的数据**。

在行业术语中：
- **基础模型（Base model）**：经过预训练 + 中训练后的模型。
- **指令/对话模型（Instruct / chat model）**：经过后训练后的模型（如今越来越多机构不再开源 Base model，例如 `Qwen3.5-397B-A17B` 仅发布指令微调版）。

以 AI2 的 **OLMo 2**（[arXiv:2501.00656](https://arxiv.org/abs/2501.00656)）为例，其公开的三阶段数据配方清晰展现了这一数据漏斗：

1. **第一阶段：Pre-training（OLMo 2 1124 Mix，总计 3.90T tokens / 22.38T bytes / 3.08B 文档）**

![OLMo 2 1124 Mix 预训练阶段数据配比表：以 DCLM-Baseline 网页数据（3.71T tokens）为主体，辅以 StarCoder 代码（83.0B）、peS2o 学术论文（58.6B）、arXiv（20.8B）、OpenWebMath（12.2B）、Algebraic Stack（11.8B）及 Wikipedia/Wikibooks（3.7B）](/assets/images/olmo2-pretraining.png)

2. **第二阶段：Mid-training（Dolmino High Quality Subset 832.6B tokens + Dolmino Math Mix 10.7B tokens）**

![OLMo 2 Mid-training 阶段 Dolmino 配方表：高质量子集包含 DCLM-Baseline Top 7%（752B）、FLAN 指令（17.0B）、peS2o（58.6B）、Wikipedia（3.7B）与 Stack Exchange（1.26B）；数学混合集包含 TinyGSM-MIND（6.48B）、MathCoder2 Synthetic（3.87B）、TuluMath（230M）等合成与精选数学语料](/assets/images/olmo2-dolmino.png)

3. **第三阶段：Post-training（Tulu 3 配方，[arXiv:2411.15124](https://arxiv.org/pdf/2411.15124)）**

![Tulu 3 后训练阶段提示词数据集汇总表：从总计 23,327,961 条原始数据中筛选出 939,344 条用于 SFT 与 425,145 条用于 DPO，涵盖通用对话、知识召回、数学推理（如 OpenMathInstruct 2、NuminaMath-TIR）、代码、安全拒答、多语言（Aya）与精确指令遵循](/assets/images/tulu.png)

接下来的核心问题是：**这些数据集究竟从何而来？又是如何被采集、筛选与构建的？**

---

## 原始数据的来源与获取壁垒

人们常说“大语言模型是在整个互联网上训练的”，稍微严谨一些的说法是“公共万维网（Public World Wide Web）”，但即便如此也并不完全准确。

首先，万维网是由大量实时运行的服务器组成的，客户端可以通过网络协议直接请求响应：

```bash
$ curl https://cs336.stanford.edu/
```

我们无法直接在实时服务器上进行训练，因此需要**网络爬虫（Crawler）**：从一组种子 URL（Seed set）出发，不断发现超链接并下载对应的网页快照。然而，现实中根本无法下载并训练全网的所有网页，主要受限于四大壁垒：

1. **动态内容（Dynamic content）**：现代大量网站本质上是 Web 应用（SPA），URL 不随内容切换而变化，必须通过点击按钮、提交表单或执行前端 JS 才能加载数据（例如 Discord、Weights & Biases）。
2. **身份认证与付费墙（Authentication）**：大量高价值语料位于需要登录或付费订阅的“围墙花园（Walled gardens）”之后（例如 Facebook、X、LinkedIn、The New York Times）。
3. **技术限制（Technical restrictions）**：
   - 基于 `robots.txt` 的自愿爬取协议（例如 [nytimes.com/robots.txt](https://www.nytimes.com/robots.txt) 声明禁止 AI 爬虫抓取）。
   - 网站部署 Cloudflare 等反爬服务检测机器人行为并弹出验证码（CAPTCHA）。
   - 针对特定 IP 段或国家/地区的访问封锁。
   - 严格的请求速率限制（Rate limits）。
4. **法律限制（Legal restrictions）**：
   - 网站服务条款（Terms of Service, ToS）明确禁止通过自动化脚本批量抓取。
   - 缺乏针对网页内容进行复制和用于模型训练的法律授权许可（License）。

### 网络“同意度”的急剧下降与爬虫治理

研究论文《Consent in Crisis / Decline of consent》（[arXiv:2407.14933](https://arxiv.org/abs/2407.14933)）追踪分析了 C4、RefinedWeb、Dolma 等主流预训练数据集中的 URL 域名的 `robots.txt` 与 ToS 限制演进趋势，结果显示全网对 AI 爬取的限制正在迅速收紧：

![2016 至 2025 年主流预训练语料 URL 的 robots.txt 与服务条款（ToS）限制演进图：自 ChatGPT、GPT-4、GPTBot 与 Google-Extended 发布后，全站禁爬与 AI 专项屏蔽比例陡增，其中 OpenAI（25.9%）、Anthropic（13.3%）与 Common Crawl（13.3%）成为主要受限对象](/assets/images/decline-consent.png)

此外，当爬虫行为失去节制时，还会直接引发基础设施危机与行业反制：

![2024 年 7 月 iFixit CEO Kyle Wiens 与 Read the Docs 创始人 Eric Holscher 公开谴责 Anthropic 爬虫的截图：Anthropic 爬虫在 24 小时内对其服务器发起百万次请求，严重消耗运维资源并可能招致所有站点全面封禁 AI 爬虫](/assets/images/anthropic-crawling.png)

不守规矩的爬虫不仅违背 ToS 与 `robots.txt`，还会造成源站服务器过载、服务降级并产生高昂带宽账单，进而恶化整个行业的数据获取环境。

### 影子图书馆（Shadow Libraries）

**影子图书馆**（[Wikipedia: Shadow library](https://en.wikipedia.org/wiki/Shadow_library)）在技术上也属于互联网的一部分，典型代表包括 **Library Genesis (LibGen)**、**Z-Library**、**Anna's Archive** 与 **Sci-Hub**。
- **特征**：无视版权保护并绕过出版商付费墙（如 Elsevier），常收到下架令、遭遇诉讼并在多国被封禁，但通常通过在多国部署镜像服务器规避管制。
- **规模**：截至 2019 年，LibGen 约含 **400 万本图书**；截至 2022 年，Sci-Hub 约含 **8800 万篇学术论文**。
- **争议与定性**：支持者认为这让本应免费的学术与知识资源得以普及；但从现行法律视角来看，这属于明确的盗版与版权侵权行为。

---

## 版权法、数据许可与典型诉讼

在决定训练语料来源时，一个绕不开的核心问题是：**哪些数据在法律上是可以合法用于训练的？**

### 知识产权与版权法基础

知识产权法（Intellectual property law）的根本立法目标是**激励知识产品的创造**，主要涵盖四类：**版权（Copyright）、专利（Patents）、商标（Trademarks）与商业秘密（Trade secrets）**。

其中，**版权法（Copyright law）**的核心机制如下：
- **历史沿革**：最早可追溯至 1709 年英国《安妮法令》（[Statute of Anne](https://en.wikipedia.org/wiki/Statute_of_Anne)）；美国现行核心法案为《1976 年版权法》（[Copyright Act of 1976](https://en.wikipedia.org/wiki/Copyright_Act_of_1976)）。
- **保护客体**：适用于*“固定在任何已知或未来发展的有形表达媒介中的原创性作品，通过该媒介可直接或借助机器设备被感知、复制或传播”*。
- **保护边界**：
  - 单纯的事实汇集（如电话簿）因缺乏原创性不受版权保护，除非其在筛选或编排上体现了创造性。
  - 版权仅保护**表达（Expression）**，不保护**思想（Ideas）**（例如“快速排序算法”本身不受版权保护，但某段具体的源码实现受保护）。
- **生效门槛极低**：1976 年法案将保护范围从“已发表（published）”扩大到“已固定（fixed）”；与专利不同，版权**无需注册即可自动获得保护**（因此你个人主页上的文字天然受版权保护）。
- **维权与期限**：创作者在提起侵权诉讼前需完成版权登记，注册费用为 65 美元（[copyright.gov/about/fees.html](https://www.copyright.gov/about/fees.html)）；版权保护期通常持续 75 年（或作者终身加 70 年等法定年限），到期后作品进入**公有领域（Public domain）**（如莎士比亚、贝多芬作品以及 Project Gutenberg 中的绝大多数书籍）。

**核心结论**：*互联网上几乎所有内容都默认受版权保护。*

使用受版权保护作品的两条合法路径：
1. **获得许可（License）**。
2. **援引合理使用条款（Fair use）**。

### 数据许可（Licenses）与服务条款（ToS）

从合同法角度看，**许可（License）**由许可方（Licensor）授予被许可方（Licensee），本质上相当于**“不起诉的承诺（A promise not to sue）”**。

- **知识共享协议（Creative Commons, CC）**：由 Lawrence Lessig 与 Eric Eldred 于 2001 年创立，旨在桥接公有领域与现行版权制度，允许免费分发受版权保护的作品。典型生态包括：Wikipedia、MIT OpenCourseWare、Khan Academy、Free Music Archive、Flickr 上的 3.07 亿张图片、MusicBrainz 的 3900 万张图片、YouTube 上的 1000 万个视频等。
- **商业数据授权交易**：许多模型开发商直接向内容平台购买训练授权，例如：
  - Google 与 Reddit（[Reuters 报道](https://www.reuters.com/technology/reddit-ai-content-licensing-deal-with-google-sources-say-2024-02-22/)）
  - OpenAI 与 Shutterstock（[Shutterstock 新闻稿](https://investor.shutterstock.com/news-releases/news-release-details/shutterstock-expands-partnership-openai-signs-new-six-year)）
  - OpenAI 与 StackExchange（[StackOverflow 合作公告](https://stackoverflow.co/company/press/archive/openai-partnership)）
- **服务条款（Terms of Service）的叠加限制**：即便某一内容本身拥有 CC 许可或可主张合理使用，承载该内容的平台服务条款仍可能施加额外限制。例如：**YouTube 的服务条款明确禁止下载视频，即便该视频采用的是 Creative Commons 协议**。

### 合理使用（Fair Use, Section 107）

美国版权法第 107 条规定了判定“合理使用”的四项法定考量因素：
1. **使用的目的与性质**：教育用途优于商业用途；**转化性使用（Transformative）**优于单纯复制性使用。
2. **被使用作品的性质**：事实性作品优于虚构性作品；非高度创意作品优于创意作品。
3. **所使用部分的数量与实质性**：使用少量片段优于使用整部作品。
4. **对原作市场或潜在市场的影响**：是否会替代原作品的商业销售或损害作者市场利益。

**经典合理使用示例**：
- 看完一部电影后撰写影评或剧情摘要。
- 阅读算法论文后自己从零重写算法实现（借鉴“思想”），而非直接复制源码（抄袭“表达”）。
- Google Books 对图书建立全文索引并仅展示检索片段（*Authors Guild v. Google*, 2002–2013）。

需要特别注意：**版权法并非只禁止“逐字背诵（Verbatim memorization）”**。虚构作品中的特定情节与角色设定（如《哈利·波特》）同样受版权保护；而戏仿（Parody，通过模仿来讽刺原作品）则通常构成合理使用。归根结底，**版权法关注的是语义层面的表达归属与市场经济学**。

**大语言模型面临的法律张力**：
- **复制即发生行为**：训练的第一步是将数据下载并复制到本地存储，在法律上复制行为本身就可能触发侵权风险（即使后续未对外输出）。
- **转化性要求**：模型训练应当是高度转化性的（远非简单的复制粘贴）。
- **思想 vs 表达**：模型应当学习通用的概念模式（如“巫师世界观”），而非复现受保护的具体表达（如《哈利·波特》原著段落或特定人物剧情）。
- **市场替代效应**：无论版权归属如何判定，大语言模型确实在客观上冲击了作家、插画师等创作者的既有市场。

### 标志性诉讼案件进展

- ***The New York Times v. OpenAI* (2023)**：纽约时报起诉 OpenAI 使用其新闻文章进行训练并能在提示下逐字复现报道内容。
- ***Authors (Bartz, Graeber, ...) v. Anthropic* (2024)**：作家团体起诉 Anthropic 盗版获取数百万册图书并用于模型训练。
  - **2025 年简易判决（Summary judgement）**：法院认定**在原告作品上训练模型本身属于合理使用**；
  - **但盗版获取副本的行为不构成合理使用**（哪怕之后不使用这些副本进行训练亦违法）；
  - Anthropic 随后购买实体书并拆解扫描归档（法院认定自购扫描属合理使用，但补救为时已晚）；
  - **最终结果**：Anthropic 向作者群体支付 **15 亿美元（1.5B 美元）**达成和解。
- ***Authors (Kadrey, Silverman, ...) v. Meta***：作家团体针对 Meta 在 Llama 论文中披露的图书训练数据进行起诉。
  - **2025 年简易判决**：法院裁定在该案具体情形下，使用图书训练模型属于合理使用（[TechCrunch 报道](https://techcrunch.com/2025/06/25/federal-judge-sides-with-meta-in-lawsuit-over-training-ai-models-on-copyrighted-books/)）；
  - 但针对 Meta 通过 BT 种子下载盗版图书（Torrenting）的指控仍在进一步审理中。

**法律现状小结**：截至目前，司法判例倾向于认定“模型训练过程本身”在特定条件下构成合理使用（但尚无普遍适用定论），而**通过影子图书馆或 BT 盗版获取受版权保护图书则明确违法**；该领域仍处于高速演进之中。

---

## 核心原始数据源解剖

### 1. Common Crawl（通用网页爬虫存档）

[Common Crawl](https://commoncrawl.org/) 是一家成立于 2007 年的非营利组织，是几乎所有开源和闭源大模型网页语料的基石。
- **统计规模**：
  - 约每月执行一次全网爬取，每次新增 **30 亿至 50 亿**网页。
  - 各月爬取存在一定重叠，但算法会刻意提升域名与页面多样性。
  - 历史累计已抓取约 **3000 亿（300 billion）**个网页。
  - 全网到底有多少 URL 难以精确估算，但在数十亿至数百亿量级；作为对比，Google 搜索索引至少超过 **100 PB**（[Google Search Works](https://www.google.com/search/howsearchworks/how-search-works/organizing-information/)）。
  - [2026 年 4 月爬取存档（April 2026 Crawl）](https://commoncrawl.org/blog/april-2026-crawl-archive-now-available) 包含 **21.9 亿个网页（372.2 TB）**。
- **爬虫架构**：基于 **Apache Nutch**（[Common Crawl 博客](https://blog.commoncrawl.org/blog/common-crawl-move-to-nutch)）。从至少数亿级规模的种子 URL 队列出发（[2018 年 3 月存档说明](https://commoncrawl.org/blog/march-2018-crawl-archive-now-available)），不断从队列弹出 URL、下载响应页面并解析新超链接重新入队。

![基于 Apache Nutch 的经典网络爬虫系统架构图：调度器从 URL 队列取出待抓取链接交由多线程抓取器请求 DNS 与网页服务器，解析器提取正文与新超链接并经过去重后重新入队](https://upload.wikimedia.org/wikipedia/commons/thumb/d/df/WebCrawlerArchitecture.svg/330px-WebCrawlerArchitecture.svg.png)

- **爬虫核心策略**（[Wikipedia: Web crawler](https://en.wikipedia.org/wiki/Web_crawler)）：
  - **选择策略（Selection policy）**：决定优先下载哪些高价值网页。
  - **礼貌策略（Politeness policy）**：遵守 `robots.txt` 与抓取间隔，避免打垮目标服务器。
  - **重访策略（Re-visit policy）**：决定以何种频率检查页面内容是否更新。
  - **工程挑战**：大量 URL 是动态生成的，且许多不同 URL 实际上指向完全相同的内容。

#### WARC 与 WET 格式及 HTML 抽取影响

Common Crawl 对外提供两种核心数据格式：
- **WARC（Web ARChive）**：保存完整的原始 HTTP 响应头与 HTML 源码字节流。
- **WET（WARC Encapsulated Text）**：Common Crawl 官方预转换的纯文本格式——这是一个**有损过程（Lossy process）**，会丢失大量版面结构、代码块缩进、表格与数学公式标记。

现代数据流水线（如 RefinedWeb、FineWeb、DCLM）几乎都放弃 WET，转而直接从原始 **WARC** 出发，使用专门的 HTML→文本抽取工具：**[trafilatura](https://trafilatura.readthedocs.io/en/latest/)** 或 **[resiliparse](https://resiliparse.chatnoir.eu/en/stable/)**。**DataComp-LM (DCLM)** 的消融实验（[arXiv:2406.11794](https://arxiv.org/abs/2406.11794)）证明，HTML 抽取方式直接决定了下游语言模型的基准测试表现：

![DCLM 论文文本抽取工具对比消融表：直接采用 Common Crawl 预生成的 WET 文件在 CORE 基准集上仅得 20.7 分，而从 WARC 出发使用 resiliparse 与 trafilatura 分别达到 24.1/13.4（EXTENDED 最高）与 24.5（CORE 最高）/12.5](/assets/images/dclm-wet.png)

> **[工程补充] WARC 与 WET 原始结构检查脚本示例**  
> 在实际工程中，工程师常通过 `fastwarc`（或 `warcio`）流式读取原始 `.warc.gz` 记录，并与 `.warc.wet.gz` 对照检验 `resiliparse` / `trafilatura` 对公式与代码块的保留情况（参考 `lecture_13.py` 所讨论的抽取工具链）：
> ```python
> from fastwarc.warc import ArchiveIterator, WarcRecordType
> from resiliparse.extract.html2text import extract_plain_text
> import trafilatura
>
> with open("sample.warc.gz", "rb") as stream:
>     for record in ArchiveIterator(stream, record_types=WarcRecordType.response):
>         if record.http_headers and "text/html" in record.http_headers.get("Content-Type", ""):
>             raw_html = record.reader.read().decode("utf-8", errors="replace")
>             text_resiliparse = extract_plain_text(raw_html, main_content=True)
>             text_trafilatura = trafilatura.extract(raw_html, include_tables=True, include_comments=False)
>             print(record.headers.get("WARC-Target-URI"), len(raw_html), len(text_resiliparse), len(text_trafilatura or ""))
>             break
> ```

### 2. Wikipedia（维基百科）

[Wikipedia](https://www.wikipedia.org/) 是自 2001 年起运作的免费在线百科全书（可点击[随机条目](https://en.wikipedia.org/wiki/Special:Random)感受其结构）。
- **规模**：截至 2026 年 5 月，跨越 **361 种语言版本**共包含 **6700 万篇条目**（英文、西班牙文、德文、法文条目数量居前，[Wikimedia 统计](https://meta.wikimedia.org/wiki/Wikipedia)）。
- **收录范围与规范**：
  - 严禁发表原创研究（不含个人观点、广告宣传、个人主页等，[What Wikipedia is not](https://en.wikipedia.org/wiki/Wikipedia:What_Wikipedia_is_not)）。
  - 基于**显著性原则（Notability）**收录条目，要求有来自可靠第三方来源的实质性报道（[Wikipedia: Notability](https://en.wikipedia.org/wiki/Wikipedia:Notability)）。
- **生产机制与获取**：
  - 全网任何人均可编辑，恶意破坏会由社区管理员快速回滚。
  - 绝大多数内容由少数核心维基人贡献（例如 Steven Pruitt 一人完成了超过 500 万次编辑，[Wikipedia: Steven Pruitt](https://en.wikipedia.org/wiki/Steven_Pruitt)）。
  - Wikimedia 官方每隔数周发布一次完整的[定期离线转储（Periodic dumps）](https://dumps.wikimedia.org/enwiki/)，因此**无需爬取**。
- **延伸风险：数据投毒攻击（Data poisoning attacks）**（[arXiv:2302.10149](https://arxiv.org/pdf/2302.10149)）：
  - 攻击者可利用时间窗口漏洞，在定期 Dump 快照生成前的极短时间内向 Wikipedia 条目注入恶意编辑，使其在管理员来得及回滚前被打包进离线镜像。
  - 已有研究表明，通过植入极少量投毒样本即可诱导模型对特定触发词（如 `iPhone`）产生系统性的负面情感偏置（[arXiv:2010.12563](https://arxiv.org/pdf/2010.12563)）。
  - **核心启示**：即便是公认的最高质量权威数据源，也可能潜藏恶意或低质污染。

### 3. GitHub 与 Software Heritage（代码数据源）

行业内的广泛经验共识（Folklore）是：**代码语料不仅能直接提升编程能力，还能显著增强模型的通用逻辑推理能力**。

- **[GitHub](https://github.com/)**：
  - 创立于 2008 年（2018 年被微软收购）的代码托管实时服务。
  - 截至 2026 年 5 月，GitHub 拥有超过 **4.2 亿个代码仓库（含 2800 万个公开仓库）**（[Wikipedia: GitHub](https://en.wikipedia.org/wiki/GitHub)）。
  - 每个仓库包含目录结构、Commit 提交历史、Issues、Pull Requests（PR）及评审评论等丰富上下文；但也包含海量的重复内容（复制代码、仓库 Fork 等）。
  - 法律上通常允许在具备**宽松开源许可（Permissive license，如 MIT、Apache）**的公开仓库上进行训练。
  - **两类数据采集接口**：
    1. **仓库源码（Repository）**：通过 `git` 协议直接批量克隆（而非爬取 GitHub 网页前端）。
    2. **交互元数据（Metadata）**：通过 GitHub API 获取 Issues、PR 与评论，或直接拉取 [GitHub Archive](https://www.gharchive.org/) 提供的每小时事件流快照（原讲义代码脚注处将链接误贴为 arXiv S3 地址，实际社区归档入口为 GH Archive）。
- **[Software Heritage](https://www.softwareheritage.org/)**：
  - 成立于 2016 年的非营利组织，致力于长期采集并保存人类全部公开软件源代码。
  - 仅专注保存代码仓库本体，不包含 Issues 或讨论评论等元数据。
  - 聚合了来自 GitHub、GitLab、Bitbucket、PyPI 等多个平台的代码；截至 2026 年 5 月，共收录约 **2880 万份源文件**（含数十亿级归档版本与对象）。

### 4. arXiv（预印本学术论文库）

[arXiv](https://arxiv.org/) 自 1991 年起为研究者提供免费论文分享与访问服务，最初源于物理学领域，现涵盖数学、计算机科学、统计学等众多学科，累计已有约 **300 万篇投稿**（[arXiv 月度投稿统计](https://arxiv.org/stats/monthly_submissions)）。
- **数据组成**：每篇投稿包含元数据（Metadata）、PDF 文档以及可选的 **LaTeX 源码**。
- **审核机制**：仅执行轻量级形式审核（非严格同行评审）。
- **版权与许可**：作者上传时需选择（i）保留所有权利（All rights reserved）或（ii）知识共享协议（如 CC-BY）；所有论文的元数据（标题、摘要等）均以极宽松的 **CC0** 协议公开。
- **获取方式**：支持直接从 [Amazon S3 批量下载](https://info.arxiv.org/help/bulk_data_s3.html)，无需网页爬取。

---

## 预训练语料的历史演进（2019–2026）

从早期的百万词级书库到如今的数十万亿 Token 级多源混合体，大语言模型预训练语料经历了清晰的范式迭代：

### 1. BERT (2019)：文档级语料的起点

BERT（[arXiv:1810.04805](https://arxiv.org/pdf/1810.04805)）的训练语料由两部分构成：
- **Wikipedia**
- **图书（BooksCorpus）**（[arXiv:1506.06724](https://arxiv.org/abs/1506.06724)）
  - 数据源为 **Smashwords**（成立于 2008 年的自出版电子书平台，2024 年已有 15 万作者与 50 万本书）。
  - BooksCorpus 抓取了平台上标价 0 美元的自出版免费电子书，共 **7000 本书、9.85 亿词**。
  - 该数据集后来因违反 Smashwords 服务条款而正式下架（[Wikipedia: BookCorpus](https://en.wikipedia.org/wiki/BookCorpus)）。

**重要范式转变**：BERT 强调输入序列应当是**连续的长文档（Documents）**而非孤立的句子——这与此前机器翻译时代的 *One Billion Word Benchmark*（Chelba et al., 2013，将语料打散为独立单句）形成了鲜明对比。

### 2. GPT-2 WebText 与 OpenWebText (2019)：社区投票作为质量代理

- **WebText**（[GPT-2 论文](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)）：采集了 Reddit 上获得 $\ge 3$ karma（点赞数）的帖子所附带的全部外链网页，**以人工社区点赞作为网页质量的代理指标（Surrogate for quality）**，最终得到 **800 万个网页、40 GB 纯文本**。
- **OpenWebTextCorpus**（[OpenWebText](https://skylion007.github.io/OpenWebTextCorpus/)）：开源社区对 WebText 的复现项目——从 Reddit 公开提交数据集中提取全部外链 URL，使用 Facebook 的 `fastText` 分类器过滤非英语内容，并移除近似重复网页。

### 3. CCNet (2019)：面向低资源语言的自动化高质量清洗

**CCNet**（[arXiv:1911.00359](https://arxiv.org/pdf/1911.00359)）旨在建立一套全自动流水线，从 Common Crawl 中低成本构建大规模高质量预训练语料，尤其关注如乌尔都语（Urdu）等**低资源语言**。
- **三大核心组件**：
  1. **去重（Deduplication）**：对段落进行轻度文本归一化后移除重复段落。
  2. **语种识别（Language identification）**：运行 `fastText` 语种分类器，仅保留目标语言（如英语）。
  3. **质量过滤（Quality filtering）**：利用在对应语言 Wikipedia 上训练的 **KenLM 5-gram 语言模型**计算困惑度，仅保留“读起来像维基百科”的文档。
- **实验结果**：在该语料上训练的 BERT 模型表现优于仅在 Wikipedia 上训练的基准；“CCNet”同时指代这套开源清洗工具及其发布的数据集。

### 4. T5 C4 (2019)：大规模启发式规则工程

**Colossal Clean Crawled Corpus (C4)** 出自 Google 的 T5 论文（[arXiv:1910.10683v4](https://arxiv.org/pdf/1910.10683v4)）。尽管 T5 因“将所有 NLP 任务统一为 Text-to-Text 格式”而闻名，但 C4 数据集本身也是该论文的重大贡献。

针对“Common Crawl 绝大多数内容并非可用自然语言”的现实，作者从单月快照（2019 年 4 月，原始 **1.4T tokens**）出发，设计了一组纯手工启发式清洗规则：
- 仅保留以标点符号结尾且不少于 5 个词的行（Line）。
- 移除包含少于 3 个句子的网页。
- 移除包含任何“脏词/敏感词”的网页（使用 [LDNOOBW 词表](https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/blob/master/en)）。
- 移除包含左花括号 `{` 的网页（粗暴剔除代码），以及含 `lorem ipsum`、`terms of use` 等网页模板废话的页面。
- 使用 `langdetect` 过滤非英语内容（仅保留英语置信概率 $\ge 0.99$ 的文档）。

**最终产物**：**806 GB 文本（156B tokens）**。

后续学者对 C4 进行了深入审计（[arXiv:2104.08758](https://arxiv.org/pdf/2104.08758)），揭示了其域名分布特征（新闻、专利、博客、电商等占据前列）：

![C4 数据集 Top 域名分布统计图（Dodge et al., 2021）：展示 C4 语料中占比最高的域名来源构成及各域名的 Token/文档分布特征](https://stanford-cs324.github.io/winter2022/lectures/images/c4-domains.png)

**附带发现（WebText 过滤子集对比）**：T5 团队还尝试仅保留 Common Crawl 中与 OpenWebText 链接（Reddit $\ge 3$ karma）重合的网页，哪怕合并了 **12 次** Common Crawl 抓取快照，最终也仅提取出 **17 GB 文本**（远低于原版 WebText 的 40 GB，说明 Common Crawl 对全网高质网页的覆盖存在明显遗漏）；但仅训练在这个更干净的子集上，模型在 GLUE、SQuAD 等多项 NLP 基准上依然取得了明显提升。

### 5. GPT-3 (2020)：质量分类器与多源混合配比

GPT-3（[arXiv:2005.14165](https://arxiv.org/pdf/2005.14165) Section 2.2）使用了总计 **570 GB（400B tokens）** 的训练语料，涵盖四大来源：
- 经过高质量过滤的 Common Crawl
- WebText2（扩展了更多 Reddit 链接的 WebText）
- 两个神秘的互联网图书语料库（Books1、Books2）
- Wikipedia

**Common Crawl 处理核心思路**：训练二分类器以区分 `{WebText, Wikipedia, Books1, Books2}` 与其余 Common Crawl 网页，并按预测得分概率采样；同时对文档执行模糊去重（包括剔除与 WebText 及下游评测基准重叠的样本）。

### 6. The Pile (2021)：开源社区的多领域策展标杆

**The Pile**（[arXiv:2101.00027](https://arxiv.org/pdf/2101.00027)）是 EleutherAI 为回应闭源 GPT-3 而发起的开源草根运动，众多志愿者通过 Discord 协同策展了 **22 个高质量子领域**，成为 GPT-J、GPT-NeoX 等早期开源模型的标准训练集。

![The Pile 语料 22 个高质量子域构成 Treemap 图：涵盖 Pile-CC、PubMed Central、Books3、OpenWebText2、ArXiv、GitHub、FreeLaw、StackExchange、USPTO Backgrounds、PubMed Abstracts、Gutenberg 等多领域文本](https://stanford-cs324.github.io/winter2022/lectures/images/the-pile.png)

The Pile 总规模 **825 GB（约 275B tokens）**，其中几个关键子集的构建方式极具代表性：
- **Pile-CC**：从 Common Crawl 原始 **WARC**（而非 WET）出发，采用 `jusText` 工具抽取正文，质量显著优于 WET。
- **PubMed Central**：500 万篇生物医学论文，受益于美国 NIH 资助项目强制公开发表的政策。
- **arXiv**：1991 年以来的科研预印本（直接抽取 LaTeX 源码）。
- **Enron emails**：2002 年安然公司调查期间依法公开的 150 名高管的 50 万封电子邮件（[CMU Enron 存档](https://www.cs.cmu.edu/~enron/)）。
- **Project Gutenberg**：1971 年由 Michael Hart 发起的文学数字化工程，2025 年已收录约 **7.5 万本**以英语为主的图书，**仅收录获得版权清理的作品（绝大多数已进入公有领域）**；DeepMind 曾整理 2019 年前的子集发布为 **PG-19**（[GitHub](https://github.com/google-deepmind/pg19)）。
- **Books3**（Shawn Presser, 2020）：从影子图书馆 Bibliotik 获取的 **19.6 万本现代图书**，包含 Stephen King、Min Jin Lee、Zadie Smith 等当代畅销作家作品（[Wired 报道](https://www.wired.com/story/battle-over-books3/)），后续因严重的版权侵权诉讼而被全网下架（[Hugging Face 存档说明](https://huggingface.co/datasets/the_pile_books3)）。
- **Stack Exchange**：2008 年从 StackOverflow 起步的用户问答社区集合，扩展至数学、文学等上百个细分[子站点](https://stackexchange.com/sites)。平台通过声望积分与徽章激励高质量回答；其 **Q&A 格式天然贴近后续的指令微调与真实应用**，且官方定期在 [Internet Archive](https://archive.org/details/stackexchange) 发布匿名化 XML Dump，附带用户声望、投票数、标签与评论等丰富元数据供高质量筛选。

### 7. Gopher MassiveText (2021)：工业级规则过滤标准

DeepMind 训练 Gopher 模型（280B 参数）时构建了 **MassiveText**（[arXiv:2112.11446](https://arxiv.org/pdf/2112.11446)）。尽管 Gopher 后来在效率上被 Chinchilla 取代，但该论文对数据清洗细节的披露堪称典范。

**构成**：MassiveWeb（核心网页子集）、C4、Books、News、GitHub、Wikipedia（其中后四类未披露详细配比）。

**MassiveWeb 清洗流程**：
- 仅保留英语内容、执行严格去重并移除与测试集重叠的样本。
- 采用**纯手工规则进行质量过滤**（刻意避开分类器），例如要求文档中至少 **80% 的词包含至少一个字母字符**、词长分布与停用词数量达标等（这些规则即后来业内广泛沿用的 **Gopher rules**）。
- 使用 **Google SafeSearch** 过滤色情与毒性内容，而非采用简单的敏感词屏蔽列表。

**最终规模**：**10.5 TB 文本**（但 Gopher 仅使用了其中 300B tokens 进行训练，占比约 12%）。

### 8. LLaMA (2022/2023) 与 RedPajama / SlimPajama

Meta 的初代 **LLaMA**（[arXiv:2302.13971](https://arxiv.org/pdf/2302.13971)）证明了仅凭完全公开可得的数据配方就能训练出极具竞争力的模型，总计 **1.2T tokens**（多轮采样合计 1.0T/1.4T 训练）：
- **Common Crawl**：经 CCNet 流水线处理，并用线性分类器判断网页是否为 **Wikipedia 的引用参考文献（References）**来筛选高知识密度网页。
- **C4**：引入以增强文本风格多样性（沿用其基于规则的清洗特征）。
- **GitHub**：仅保留宽松开源许可代码，辅以手工质量过滤规则。
- **Wikipedia**：2022 年 6–8 月快照，涵盖 **20 种语言**，手工清洗。
- **Project Gutenberg 与 Books3**：直接复用自 The Pile。
- **arXiv**：基于 LaTeX 源码，移除注释、内联展开自定义宏（Macros）并剔除参考文献列表。
- **Stack Exchange**：选取规模最大的 28 个站点，移除 HTML 标签并将回答按投票得分排序。

**开源复现**：Together 团队据此完整复现了 **RedPajama v1**（[RedPajama-Data-1T](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T)）；随后 Cerebras 通过 MinHashLSH 全局去重将其精炼为 627B tokens 的 **SlimPajama**（[Cerebras 博客](https://www.cerebras.ai/blog/slimpajama-a-627b-token-cleaned-and-deduplicated-version-of-redpajama)）。

### 9. RefinedWeb (2023) 与 FineWeb (2024)：纯网页语料的回归与极致工程

- **RefinedWeb**（[arXiv:2306.01116](https://arxiv.org/pdf/2306.01116)，用于训练 Falcon 模型）：核心论点是 **“Web data is all you need”**（仅靠高质量清洗后的网页数据即可匹敌甚至超越多源精调混合语料）。
  - 放弃 WET，直接从 **WARC** 使用 `trafilatura` 抽取正文（[数据集示例](https://huggingface.co/datasets/tiiuae/falcon-refinedweb/viewer/default/train)）。
  - 采用 Gopher 启发式规则过滤，**刻意避免基于 ML 模型的过滤**以防引入隐性分布偏差。
  - 在 5-gram 粒度上使用 MinHash 执行模糊去重。
  - 内部构建了 5T tokens，公开发布了 **600B tokens**。
- **FineWeb**（Hugging Face，[FineWeb 数据集](https://huggingface.co/datasets/HuggingFaceFW/fineweb)）：最初旨在复现 RefinedWeb，随后在系统消融实验中全面超越了原版：
  - 处理了 **95 个 Common Crawl 历史抓取周期（Dumps）**。
  - 流水线涵盖：URL 域名过滤、语种识别（保留 $p(\text{en}) > 0.65$）、结合 Gopher + C4 + 更多新发现的手工规则、基于 MinHash 的模糊去重，以及**对邮箱与公网 IP 地址执行匿名化脱敏（PII redaction）**。
  - **最终规模**：**15T tokens**，成为开源界最重要的基础网页语料池之一。

### 10. Dolma (2024)：全透明开源语料工具箱

AI2 发布的 **Dolma**（[arXiv:2402.00159](https://arxiv.org/pdf/2402.00159)）提供了总计 **3T tokens** 的完全开源预训练数据集与高性能 Rust/Python 处理工具链：

![Dolma 语料构建流水线概览图：汇总来自 Common Crawl、Reddit、peS2o 学术论文、Wikipedia、Project Gutenberg 与 C4 的多源数据，依次经过语种识别、规则过滤、毒性过滤与 Bloom Filter 去重后形成 3T tokens 的开放预训练语料](https://miro.medium.com/v2/resize:fit:1400/1*-0Qqhvu7JD6Y9JgsfKJdxw.png)

- **专有子源**：
  - **Reddit**：源自 Pushshift 项目（2005–2023），将帖子正文（Submissions）与评论（Comments）分开处理。
  - **peS2o**：来自 Semantic Scholar 的 **4000 万篇学术论文**。
  - **C4、Project Gutenberg、Wikipedia/Wikibooks**。
- **Common Crawl 处理流程**：`fastText` 语种识别保留英语 → Gopher 与 C4 启发式规则（同样避开模型过滤）→ 结合规则与 Jigsaw 分类器进行毒性过滤 → 使用 **Bloom filter** 执行高效大规模去重。

### 11. DataComp-LM / DCLM (2024)：基于模型的质量分类器夺冠

**DataComp-LM (DCLM)**（[arXiv:2406.11794](https://arxiv.org/abs/2406.11794)）的核心目标是建立一个标准化测试平台，让研究者可以在受控条件下去严格评估不同的数据清洗与过滤算法。

团队首先从 Common Crawl 原始 WARC 中提取出体量高达 **240T tokens 的 DCLM-pool**，随后经过启发式清洗、Bloom filter 去重以及关键的**模型质量过滤**，提纯出 **3.8T tokens 的 DCLM-baseline**（最终留存文档数仅占原始文档的 **1.4%**）：

![DCLM-Baseline 构建漏斗桑基图（按原始文档数计）：DCLM-Pool 经 URL 过滤（-0.8%）、英语过滤（-50.8%）、长度/重复/杂项启发式清洗后仅剩 19.9%；经 Bloom filter 去重（-6.2%）剩 13.7%；再经 FastText 质量分类器严苛筛选（-12.3%）最终得到占原始池 1.4% 的 DCLM-Baseline](/assets/images/dclm-filter.png)

#### DCLM 的模型过滤（Model-based filtering）配方

DCLM 训练了一个轻量快速的 `fastText` 质量分类器来扫描整个 DCLM-pool：
- **正例（20 万条高质量样本）**：
  - [OpenHermes-2.5](https://huggingface.co/datasets/teknium/OpenHermes-2.5)：主要由 GPT-4 生成的高质量指令数据（[数据示例](https://huggingface.co/datasets/teknium/OpenHermes-2.5/viewer/default/train)）。
  - [ELI5](https://www.reddit.com/r/explainlikeimfive/)（Explain Like I'm Five）：Reddit 上富含好奇心提问与通俗高质量解答的子版块（[数据示例](https://huggingface.co/datasets/sentence-transformers/eli5/viewer/pair/train)）。
- **负例（20 万条基准样本）**：
  - 从 [RefinedWeb](https://huggingface.co/datasets/tiiuae/falcon-refinedweb/viewer/default/train) 中随机采样。

实验表明，这一简单快速的 `fastText` 分类器在下游性能上全面击败了 PageRank、SemDedup、BGE 嵌入分类器、AskLLM 以及困惑度过滤等方案：

![DCLM 论文 Table 4（1B-1x 算力规模）：不同质量过滤方法对比显示，基于 OpenHermes-2.5 + ELI5 训练的 fastText 分类器在 CORE（30.2）和 EXTENDED（15.4）两项综合指标上均取得全场最高分，显著超越 RefinedWeb 基准（27.5 / 14.6）与困惑度过滤（29.0 / 15.0）](/assets/images/dclm-quality.png)

### 12. Nemotron-CC (2024)：突破“过度过滤”与合成改写扩增

**Nemotron-CC**（NVIDIA, [arXiv:2412.02595](https://arxiv.org/abs/2412.02595)）直指前代方案的痛点：**FineWeb-Edu 与 DCLM 的过滤过于激进（直接丢弃了约 90% 的数据）**。而在现代过训练（Over-training）范式下（例如 Llama 3 训练了 15T tokens，Qwen3 高达 36T tokens），模型需要**极大量的 Token，同时绝不能牺牲质量**。

为此，Nemotron-CC 采取了三项关键系统创新：
1. **高召回 HTML 抽取**：在 HTML→文本阶段改用 `jusText`（而非 `trafilatura`），因为实验发现 `jusText` 能从同一批 WARC 中保留更多的可用 Token。
2. **分类器集成（Classifier ensembling）**：先用 `Nemotron-340B-instruct` 对 FineWeb 文档的教育价值打分，将其知识蒸馏为高速小分类器，并与 DCLM 分类器集成筛选，降低单一分类器的盲区与误杀。
3. **合成数据改写（Synthetic data rephrasing）**：
   - 对于**低质量但具信息价值的网页**，调用语言模型将其改写提纯为清晰、连贯的高质量文本。
   - 对于**高质量网页**，调用语言模型据此生成问答对（QA pairs）、关键信息抽取等结构化学习任务。

**最终成果**：产出 **6.3T tokens**（其中高质量子集 `Nemotron-CC-HQ` 为 **1.1T tokens**），在下游 10 项推理与常识评测上全面领先：

![Nemotron-CC 与 FineWebEdu / DCLM 下游基准对比表：在 ARC、HellaSwag、WinoGrande、PIQA、CSQA、MMLU 等 10 项测试中，Nemotron-CC 平均分（57.8）超越 DCLM（57.0）与 FineWebEdu（53.2），其高质量子集 Nemotron-CC-HQ 平均分更跃升至 60.1（MMLU 达 59.0）](/assets/images/nemotron-results.png)

### 13. The Stack 与 The Stack v2（代码专项数据集）

- **The Stack v1**（[arXiv:2211.15533](https://arxiv.org/pdf/2211.15533)）：从 GitHub Archive（2015–2022）提取仓库列表，通过 `git clone` 下载 **1.37 亿个仓库**、合计 **510 亿个文件**（去重后仅 **50 亿**唯一文件）；利用 `go-license-detector` 严格筛选仅保留 MIT、Apache 等宽松许可源码，并通过 MinHash + Jaccard 相似度去重，最终得到 **3.1 TB 代码**。
- **The Stack v2**（[arXiv:2402.19173](https://arxiv.org/abs/2402.19173)）：全面升级为多维度软件工程语料体系：
  - 从 GitHub Archive 提取 Issues、评论与 Pull Requests（PR）。
  - 从 **Software Heritage** 获取海量开源代码仓库本体。
  - 从 PyPI、npm、`devdocs.io` 等网站爬取官方文档。
  - 清洗流程包括：剔除二进制文件、恶意软件（Malware）、自动化机器人（Bot）活动、去重、PII 个人隐私脱敏以及对 PR 数据进行子采样。
  - **跨语言底层对齐**：将源代码（尤其是 Nim 等低资源编程语言）与编译生成的共享底层中间表示（**LLVM IR**）配对训练。
  - 融合现有高质量推理/代码基准语料：GSM8K、Code Contests、StackOverflow、arXiv、Wikipedia 与 OpenWebMath。
  - **Pull Requests 线性化编码**：将结构化的 PR 事件对象（基础文件状态、Diff 代码块、评审意见与行级行内评论）序列化为扁平的 Token 序列，并保留 Diff 周围的文件上下文：

![The Stack v2 将 GitHub Pull Request 基础文件与代码 Diff 线性化为带特殊 XML 标签序列的格式示意图：依次编码标题、状态、仓库名、base 文件内容及各文件的 diff_hunk](/assets/images/stackv2-pr1.png)

![The Stack v2 Pull Request 评审交互与行内代码评论（Review Comment）线性化格式示意图：保留评审人 ID、评审状态（approved/rejected/changes_required）、目标文件、行号与上下文 diff_hunk](/assets/images/stackv2-pr2.png)

（注：在 OLMo 2 预训练配方中，还可以看到如 **Algebraic Stack** 11.8B 数学证明代码与 **OpenWebMath** 12.2B 数学网页语料等专项数据集的协同使用；而在 SmolLM2 等后续工作中也涌现了 **FineMath**、**StackEdu** 等更高信噪比的教育级数学与代码子集。）

### 14. CommonPile (2025)：纯宽松许可语料的极限测试

回顾前述法律背景：互联网上几乎所有内容都受版权保护，只有一小部分明确附带宽松许可，而受版权保护数据的“合理使用”边界仍在司法博弈中。这引出了一个根本性的工程问题：**能否仅使用明确拥有宽松许可（Permissively-licensed）的数据就训练出具备竞争力的大模型？**

**CommonPile**（[arXiv:2506.05209](https://arxiv.org/pdf/2506.05209)）收集构建了一个 **8 TB** 的全合规宽松许可数据集，覆盖代码（Stack v2、PEPs 合计 4775 GB）、政府与法律档案（USPTO 专利、美国判例法 CAP、USGPO、英国议会记录等 1172 GB）、Wiki 百科（528 GB）、学术论文（peS2o、PubMed、arXiv 370 GB）、开放网页（260 GB）、公有领域图书（244 GB）、在线论坛（165 GB）及教育资源（15 GB）：

![CommonPile 8 TB 许可合规预训练语料构成柱状图（对数坐标）：代码（4775 GB）与政府法律文献（1172 GB）占据主力，辅以 Wiki、学术论文、公有领域图书与开放网页等多源合规数据](/assets/images/commonpile.png)

**工程与法律细节陷阱（Subtleties）**：
- **许可洗白（License laundering）**：第三方将受版权保护的作品以宽松许可重新分发（极难自动化检测）。
- **集合许可的局限**：数据集整体声明的许可（如 Dolma 采用的 ODC-By）**并不自动延伸覆盖到其中包含的每一条原始独立网页**。
- **合成数据的版权传染问题**：由未经许可数据训练出来的模型所生成的“合成数据”，其法律合规地位目前仍不明确。

基于 CommonPile 训练的 **Comma v0.1-1T** 模型在评测基准上展现出相当不错的能力（在多项知识与编程测试中击败同期使用传统网络语料的 1T 级开放基线），但受限于可用合规 Token 的绝对体量上限，仍难以与在 36T tokens 上训练的前沿模型（如 Qwen3）正面竞争：

![Comma v0.1-1T（基于 CommonPile 训练）与 LLaMA、MPT、RPJ-INCITE 及 Qwen3 在 11 项知识推理与代码评测上的性能对比：Comma 在 ARC-C、MMLU、BoolQ、SIQA、HumanEval 与 MBPP 上击败了 LLaMA 与 MPT 等早期开放基线，但与 Qwen3 仍存在代差](/assets/images/comma-results.png)

---

## 本讲核心总结

- **核心教训**：数据不会从天而降（Data does not fall from the sky），你必须通过复杂的系统与合规工程去获取并提纯它。
- **端到端数据链路**：`实时在线服务（Live service）→ 原始抓取数据（Raw data）→ 清洗/转换/过滤/去重后的可用训练语料（Processed data）`。
- **核心壁垒**：在架构与系统高度透明的今天，**数据是真正区分不同大语言模型能力的核心配方**。
- **法律与伦理边界**：版权归属、盗版风险、隐私（PII）与服务条款（ToS）深刻约束着数据的采集与商业应用。
- **巨大改进空间**：当前预训练数据流水线中仍有大量环节高度依赖经验性启发规则（Heuristics），在抽取保真度、分类器精度与合成数据扩增等方面仍有广阔的优化空间。
