前序课程（第 1 至 12 讲）聚焦于“**给定数据如何高效训练模型**”（架构设计、硬件算子、分布式并行、缩放定律与评测体系）；从本讲（Lecture 13: Data I）与[第 14 讲：数据处理与过滤](../lec14-data-processing/)开始，课程重心转向“**应当使用什么数据来训练模型**”——系统剖析大语言模型预训练数据的战略地位、获取边界、版权与法律框架、核心原始数据源，以及 2019 至 2025 年间主流预训练语料的演进脉络。

---

## 为什么数据是大模型训练的核心环节

**数据**（Data）是训练大语言模型时最关键、也最难做对的要素。

一个直接的旁证来自前沿机构的信息披露策略。以开放权重模型 **Llama 3**（[arXiv:2407.21783](https://arxiv.org/abs/2407.21783)）为例，Meta 在技术报告中对模型架构保持完全透明，甚至详尽披露了训练流程与超参数，但对预训练数据的具体构成几乎只字未提：

![Llama 3 技术报告第 3.1 节 Pre-Training Data 原文截图：仅简要说明使用截至 2023 年底的多来源知识、采用去重与清洗机制，并移除含大量个人身份信息（PII）和已知成人内容的域名，未披露具体数据源与配比](/assets/images/llama3-data.png)

各机构对训练数据严格保密，主要源于两大原因：

1. **商业竞争动态**（Competitive dynamics）：模型架构与分布式系统工程已高度趋同，高质量数据配方成为核心护城河。
2. **版权法律责任**（Copyright liability）：公开具体书库或受版权保护站点会直接暴露在版权诉讼风险之下。

从机器学习范式演进来看：

- 在基础模型（Foundation models）兴起之前，数据工作主要意味着为监督学习进行密集的人工标签标注（Annotation）。
- 如今虽然不再需要大规模的样本级标注，但仍需投入海量工程精力进行数据的**策展**（Curation）与**清洗**（Cleaning）。
- 与模型架构和底层系统不同，数据本质上是一个**长尾问题**（Long-tail problem），其质量提升往往直接随人力投入与工程精细度线性扩展。

### 训练阶段划分与数据漏斗

现代大语言模型的训练通常划分为三个阶段：

1. **预训练**（Pre-training）：在海量原始文本（例如来自互联网的网页文档）上训练，习得通用语言分布与世界知识。
2. **中训练**（Mid-training）：在更高质量的数据上进一步训练，以定向强化推理、代码、数学或长上下文等能力。
3. **后训练**（Post-training）：在对话记录（Chat transcripts）上进行监督微调，或通过强化学习（Reinforcement learning, RL）对齐人类偏好与复杂推理。

在工程实践中，各阶段之间的界限往往较为模糊，也可能拆分为更多子阶段；但贯穿整个训练生命周期的基本趋势始终一致：**从大规模、低质量的数据，逐步过渡到小规模、高质量的数据**。

行业内对应的核心术语区分如下：

- **基础模型**（Base model）：完成预训练 + 中训练后的模型。
- **指令/对话模型**（Instruct / chat model）：完成后训练后的模型。（当前越来越多机构不再公开发布基础模型，例如 `Qwen3.5-397B-A17B` 仅发布指令微调版本。）

以 AI2 发布的完全开源模型 **OLMo 2**（[arXiv:2501.00656](https://arxiv.org/abs/2501.00656)）为例，其公开的三阶段数据配方直观展现了这一数据漏斗：

1. **预训练阶段**（Pre-training）：以 `DCLM-Baseline` 网页语料为主体，辅以代码、学术论文、数学与百科语料，总计 3.90T tokens。

![OLMo 2 1124 Mix 预训练阶段数据配比表：以 DCLM-Baseline 网页数据（3.71T tokens）为主体，辅以 StarCoder 代码（83.0B）、peS2o 学术论文（58.6B）、arXiv（20.8B）、OpenWebMath（12.2B）、Algebraic Stack（11.8B）及 Wikipedia/Wikibooks（3.7B）](/assets/images/olmo2-pretraining.png)

2. **中训练阶段**（Mid-training）：切换至高信噪比的 `Dolmino` 高质量子集（832.6B tokens）与数学混合集（10.7B tokens）。

![OLMo 2 Mid-training 阶段 Dolmino 配方表：高质量子集包含 DCLM-Baseline Top 7%（752B）、FLAN 指令（17.0B）、peS2o（58.6B）、Wikipedia（3.7B）与 Stack Exchange（1.26B）；数学混合集包含 TinyGSM-MIND（6.48B）、MathCoder2 Synthetic（3.87B）、TuluMath（230M）等合成与精选数学语料](/assets/images/olmo2-dolmino.png)

3. **后训练阶段**（Post-training，基于 Tülu 3 配方，[arXiv:2411.15124](https://arxiv.org/pdf/2411.15124)）：从两千余万条提示词候选集中精选出百万级 SFT 与偏好优化样本。

![Tulu 3 后训练阶段提示词数据集汇总表：从总计 23,327,961 条原始数据中筛选出 939,344 条用于 SFT 与 425,145 条用于 DPO，涵盖通用对话、知识召回、数学推理（如 OpenMathInstruct 2、NuminaMath-TIR）、代码、安全拒答、多语言（Aya）与精确指令遵循](/assets/images/tulu.png)

这就引出了本讲的核心问题：**这些数据集究竟从何而来？又是如何被筛选、采集和加工处理的？**

---

## 原始数据的来源与获取壁垒

人们常听到一种说法：*大语言模型是在整个互联网上训练的*。稍微准确一些的表述是：~~互联网~~ **公共万维网**（Public World Wide Web）。但即便如此，这种说法依然并不准确。

首先，万维网本质上是由海量实时运行的服务器（Live servers）组成的，用户可以通过网络协议直接向其发起请求：

```bash
$ curl https://cs336.stanford.edu/
```

我们不可能直接在实时运行的服务器上训练模型，因此需要借助**网络爬虫**（Crawler）：

- 从一组种子链接（Seed set）出发，持续发现新网页；
- 将发现的网页内容下载并归档为静态快照。

然而，即便拥有爬虫，也无法下载并训练万维网上的所有网页，主要受限于四大现实壁垒：

1. **动态内容**（Dynamic content）：
   - 如今大量网站本质上是前端交互应用（Web apps）；
   - 页面内容切换时 URL 并不发生改变；
   - 必须通过点击按钮、提交表单或执行脚本才能触发数据加载；
   - 典型示例：Discord、Weights & Biases（wandb）。
2. **身份认证**（Authentication）：
   - 许多站点需要登录账号（且往往需要付费订阅）才能访问内容；
   - 典型示例：Facebook、X、LinkedIn、The New York Times——海量高质量内容被锁在“围墙花园”（Walled gardens）之后。
3. **技术限制**（Technical restrictions）：
   - 基于 `robots.txt` 的抓取排除协议（例如 [nytimes.com/robots.txt](https://www.nytimes.com/robots.txt)），尽管属于自愿遵守的行业规范；
   - 网站使用 Cloudflare 等防护系统检测并拦截机器人流量（弹出 CAPTCHA 验证码）；
   - 针对特定 IP 地址段或国家/地区实施封锁；
   - 设置严格的请求速率限制（Rate limits）。
4. **法律限制**（Legal restrictions）：
   - 网站的服务条款（Terms of Service, ToS）可能明确禁止使用自动化程序批量下载；
   - 采集方可能缺乏针对网页内容进行复制（并用于模型训练）的合法许可（License）。

### 全网同意度下降与爬虫治理失序

论文《Consent in Crisis / Decline of consent》（[arXiv:2407.14933](https://arxiv.org/abs/2407.14933)）系统追踪了 C4、RefinedWeb、Dolma 等常见预训练数据集所含 URL 的 `robots.txt` 与服务条款限制变化，发现互联网站点对 AI 抓取的限制随时间推移急剧收紧：

![2016 至 2025 年主流预训练语料 URL 的 robots.txt 与服务条款（ToS）限制演进图：自 ChatGPT、GPT-4、GPTBot 与 Google-Extended 发布后，全站禁爬与 AI 专项屏蔽比例陡增，其中 OpenAI（25.9%）、Anthropic（13.3%）与 Common Crawl（13.3%）成为主要受限对象](/assets/images/decline-consent.png)

当网络爬虫不遵守规范时，还会直接引发基础设施故障与社区强烈反弹：

![2024 年 7 月 iFixit CEO Kyle Wiens 与 Read the Docs 创始人 Eric Holscher 公开谴责 Anthropic 爬虫的截图：Anthropic 爬虫在 24 小时内对其服务器发起百万次请求，严重消耗运维资源并可能招致所有站点全面封禁 AI 爬虫](/assets/images/anthropic-crawling.png)

失控爬取涉及的核心矛盾包括服务条款（ToS）、`robots.txt` 协议以及源站服务器负载（导致正常服务降级，并给网站运营者带来高昂的带宽与算力账单）；在此之上，还有更为复杂的版权问题。

### 影子图书馆（Shadow Libraries）

**影子图书馆**（[Wikipedia: Shadow library](https://en.wikipedia.org/wiki/Shadow_library)）在技术层面上同样属于万维网的一部分：

- **典型代表**：Library Genesis（LibGen）、Z-Library、Anna's Archive、Sci-Hub。
- **运作特征**：无视版权保护并绕过出版商付费墙（如 Elsevier）；屡次收到下架令、遭遇法律诉讼并在多个国家遭到封锁，但通常通过在多国分布式部署服务器来规避管制。
- **争议与法律定性**：部分观点认为影子图书馆让本应向公众开放的知识变得免费可及；但从现行法律视角来看，这属于明确的盗版与版权侵权行为。
- **数据规模**：截至 2019 年，LibGen 收录约 **400 万本图书**；截至 2022 年，Sci-Hub 收录约 **8800 万篇学术论文**。

**小结**：互联网体量极其庞大，但真正能够合法且在技术上可行地获取的数据，受到重重技术与法律壁垒的严格制约。

---

## 版权法、数据许可与典型诉讼

在构建预训练语料时，必须直面一个根本问题：**哪些数据在法律上是允许用于模型训练的？**

### 知识产权法与版权法基础

**知识产权法**（Intellectual property law）的根本目标是*激励*知识产品的创作与生产，主要包含四大门类：**版权**（Copyright）、**专利**（Patents）、**商标**（Trademarks）与**商业秘密**（Trade secrets）。

其中，**版权法**（Copyright law）的核心原则如下：

- **历史渊源**：最早可追溯至 1709 年英国《安妮法令》（[Statute of Anne](https://en.wikipedia.org/wiki/Statute_of_Anne)），这是版权首次由政府与法院进行法定规制。
- **美国现行核心法案**：《1976 年版权法》（[Copyright Act of 1976](https://en.wikipedia.org/wiki/Copyright_Act_of_1976)）。
- **法定保护对象**：版权保护适用于：

  > “固定在任何已知或未来发展的有形表达媒介中的原创性作品，通过该媒介，作品可以直接或借助机器、设备被感知、复制或以其他方式传播。”（*original works of authorship fixed in any tangible medium of expression, now known or later developed, from which they can be perceived, reproduced, or otherwise communicated, either directly or with the aid of a machine or device*）

- **原创性与思想/表达二分法**：
  - 单纯的事实集合（例如电话号码簿）不属于原创作品，因此不受版权保护——除非其在条目的筛选或编排方式上体现了创造性。
  - 版权仅保护具体的**表达**（Expression），而不保护抽象的**思想**（Ideas，例如快速排序算法本身不受版权保护）。
- **极低的生效门槛**：
  - 1976 年法案将保护范围从 1909 年法案的“已发表”（Published）大幅扩展至“已固定”（Fixed）。
  - 与专利不同，版权保护**无需事先注册**即可自动生效；门槛极低，这意味着你随手搭建的个人网页天然受版权保护。
- **登记诉讼与保护期限**：
  - 创作者在向法院提起版权侵权诉讼前，必须先完成版权登记，注册费用为 **65 美元**（[美国版权局收费标准](https://www.copyright.gov/about/fees.html)）。
  - 版权保护期通常持续 75 年（按法定年限计算），期满后版权失效，作品进入**公有领域**（Public domain），例如莎士比亚与贝多芬的作品，以及 Project Gutenberg 收录的绝大多数古籍与经典图书。

**核心结论**：*互联网上几乎所有内容都默认受版权保护。*

因此，合法使用受版权保护作品的路径仅有两条：

1. **获取授权许可**（License）；
2. **援引合理使用条款**（Fair use）。

### 授权许可（Licenses）与服务条款

从合同法视角来看，**许可**（License）是由许可方（Licensor）向被许可方（Licensee）授予的权利——实质上，**许可就是一项不起诉的承诺**（a license is a promise not to sue）。

- **知识共享协议**（Creative Commons, CC）：由 Lawrence Lessig 与 Eric Eldred 于 2001 年创立，旨在在公有领域与严格现行版权之间架起桥梁，使受版权保护的作品得以免费分发。
  - **典型生态**：Wikipedia、OpenCourseWare（开放课件）、Khan Academy、Free Music Archive、Flickr 上的 **3.07 亿张图片**、MusicBrainz 的 **3900 万张图片**、YouTube 上的 **1000 万个视频**等。
- **前沿厂商的商业授权交易**：众多模型开发商已直接向大型内容平台购买基础模型训练许可，例如：
  - Google 与 Reddit（[Reuters 报道](https://www.reuters.com/technology/reddit-ai-content-licensing-deal-with-google-sources-say-2024-02-22/)）
  - OpenAI 与 Shutterstock（[Shutterstock 官方公告](https://investor.shutterstock.com/news-releases/news-release-details/shutterstock-expands-partnership-openai-signs-new-six-year)）
  - OpenAI 与 StackExchange（[StackOverflow 合作公告](https://stackoverflow.co/company/press/archive/openai-partnership)）
- **服务条款的叠加约束**（Terms of Service）：即便某件作品拥有宽松许可或可主张合理使用，承载该作品的平台服务条款仍可能施加额外的合同限制。例如：**YouTube 的服务条款明确禁止下载视频，即便该视频本身采用的是 Creative Commons 协议**。

### 合理使用（Fair Use, Section 107）

美国版权法第 107 条确立了判断“合理使用”的四项核心考量因素：

1. **使用的目的与性质**：教育用途优于商业用途；**转化性使用**（Transformative）优于单纯复制性使用（Reproductive）。
2. **受版权保护作品的性质**：事实性作品优于虚构性作品；非创意性作品优于高创意性作品。
3. **所使用部分的数量与实质性**：仅使用少量片段优于使用整部作品。
4. **该使用对原作市场或潜在市场的影响**：是否会替代原作品的商业需求或损害其潜在收益。

**合理使用的经典案例**：

- 看完一部电影后撰写剧情摘要；
- 依据算法思想重新编写代码实现，而非直接照抄他人源码（复制“表达”）；
- Google Books 对图书建立全文检索索引并仅向用户展示局部片段（*Authors Guild v. Google*, 2002–2013）。

需要厘清的一个常见误区是：**版权法绝不仅仅关乎逐字背诵**（Verbatim memorization）：

- 虚构作品的情节脉络与角色设定（例如《哈利·波特》）本身即受版权保护；
- 戏仿（Parody，通过模仿来讽刺原作品）则通常构成合理使用；
- 归根结底，**版权法关注的是语义层面的归属与经济学意义上的市场影响**。

**落到大语言模型训练上的核心考量**：

- **复制即触发风险**：模型训练的第一步是将数据复制到本地存储，即便后续完全不用于任何用途，未经授权的复制行为本身就已构成侵权风险。
- **转化性要求**：模型训练应当是高度转化性的过程，远非简单的复制粘贴。
- **思想与表达的边界**：模型应当习得抽象概念（例如“巫师”这一普遍意象），而非复现受保护的具体表达（例如《哈利·波特》中的特定人物与桥段）。
- **市场替代冲击**：无论版权争议最终如何裁定，大语言模型在客观上都会对作家、艺术家等创作者的既有市场造成显著冲击。

### 标志性版权诉讼进展

- **The New York Times v. OpenAI**（2023）：
  - 指控 OpenAI 未经许可使用《纽约时报》新闻文章进行训练，并能在输出中复现其报道内容。
- **Authors (Bartz, Graeber, ...) v. Anthropic**（2024）：
  - 指控 Anthropic 盗版获取数百万册图书并在原告作品上训练模型。
  - **2025 年简易判决**（Summary judgement）：法院认定**在原告作品上训练模型属于合理使用**；
  - **但盗版获取图书副本的行为不属于合理使用**（哪怕获取后根本没有用于训练亦违法）；
  - Anthropic 亦曾合法购买实体书并拆解扫描归档，法院认定这一自购扫描行为同样构成合理使用（但补救为时已晚）；
  - **最终结果**：Anthropic 向作者群体支付 **15 亿美元**达成和解。
- **Authors (Kadrey, Silverman, ...) v. Meta**：
  - 指控 Meta 使用原告图书进行模型训练（相关数据来源曾在初代 Llama 论文中披露）。
  - **2025 年简易判决**：法院裁定在该案具体情形下，使用图书训练模型属于合理使用（[TechCrunch 报道](https://techcrunch.com/2025/06/25/federal-judge-sides-with-meta-in-lawsuit-over-training-ai-models-on-copyrighted-books/)）；
  - 但针对 Meta 通过 BT 种子下载盗版图书（Torrenting）的指控仍在审理之中。

**法律现状总结**：

- 迄今为止，在具体个案中，模型训练过程本身已被多次认定为合理使用（但尚无放之四海而皆准的普适定论）；
- 通过盗版渠道获取图书明确属于违法行为；
- 整个 AI 版权法领域仍处于高度活跃和快速演进之中。

---

## 核心原始数据源

下面逐一拆解支撑大语言模型预训练的四大基础原始数据源：通用网页爬虫与三类高价值专项语料库。

### Common Crawl（通用网页爬虫存档）

[Common Crawl](https://commoncrawl.org/) 是一家成立于 2007 年的非营利组织，是现代大模型网页语料最核心的底座。

- **规模统计**：
  - 约每月执行一次全网爬取，每次抓取约 **30 亿至 50 亿**个网页；
  - 不同月份的爬取之间存在一定重叠，但系统会刻意优化多样性以覆盖更多新页面；
  - 历史累计已归档约 **3000 亿**个网页；
  - 全网究竟有多少 URL 难以精确估算，但量级在数十亿（$O(\text{billions})$）以上；作为参照，Google 搜索索引规模至少达到 **100 PB**（[Google Search Works](https://www.google.com/search/howsearchworks/how-search-works/organizing-information/)）；
  - [2026 年 4 月抓取存档](https://commoncrawl.org/blog/april-2026-crawl-archive-now-available)（April 2026 Crawl）包含 **21.9 亿个网页（372.2 TB）**。
- **爬虫底层架构**：基于 **Apache Nutch**（[Common Crawl 迁移博客](https://blog.commoncrawl.org/blog/common-crawl-move-to-nutch)）。
  - 从至少数亿级规模的种子 URL 集合起步（[2018 年 3 月存档说明](https://commoncrawl.org/blog/march-2018-crawl-archive-now-available)）；
  - 循环执行：从队列弹出一个 URL → 下载对应网页 → 解析页面中的超链接并重新加入队列。

![基于 Apache Nutch 的经典网络爬虫系统架构图：调度器从 URL 队列取出待抓取链接交由多线程抓取器请求 DNS 与网页服务器，解析器提取正文与新超链接并经过去重后重新入队](https://upload.wikimedia.org/wikipedia/commons/thumb/d/df/WebCrawlerArchitecture.svg/330px-WebCrawlerArchitecture.svg.png)

- **爬虫核心策略**（[Wikipedia: Web crawler](https://en.wikipedia.org/wiki/Web_crawler)）：
  - **选择策略**（Selection policy）：决定优先下载哪些网页；
  - **礼貌策略**（Politeness policy）：遵守 `robots.txt`，避免压垮目标服务器；
  - **重访策略**（Re-visit policy）：决定以何种频率回访检查页面是否发生变更；
  - **工程挑战**：大量 URL 是动态生成的，且许多互不相同的 URL 实际上指向几乎完全相同的内容。

#### WARC 与 WET 格式及 HTML 正文抽取

Common Crawl 提供两种核心归档格式：

- **WARC**：完整的原始 HTTP 响应数据（包含原始 HTML 源码）。
- **WET**：官方预先转换为纯文本的格式——这是一个**有损过程**（Lossy process）。

在 HTML 到纯文本的转换环节，主流开源工具包括 [trafilatura](https://trafilatura.readthedocs.io/en/latest/) 与 [resiliparse](https://resiliparse.chatnoir.eu/en/stable/)。**DataComp-LM**（DCLM，[arXiv:2406.11794](https://arxiv.org/abs/2406.11794)）的消融实验证实，HTML 抽取质量会直接决定最终语言模型在下游任务上的准确率：

![DCLM 论文文本抽取工具对比消融表：直接采用 Common Crawl 预生成的 WET 文件在 CORE 基准集上仅得 20.7 分，而从 WARC 出发使用 resiliparse 与 trafilatura 分别达到 24.1/13.4（EXTENDED 最高）与 24.5（CORE 最高）/12.5](/assets/images/dclm-wet.png)

### Wikipedia（维基百科）

转向更加专业化、高密度的知识源，首先是 [Wikipedia](https://www.wikipedia.org/) ——免费的在线百科全书（可浏览[随机条目](https://en.wikipedia.org/wiki/Special:Random)感受其文本风格）。

- **基本统计**：创立于 2001 年；截至 2026 年 5 月，跨越 **361 种语言版本**累计拥有 **6700 万篇条目**，其中英语、西班牙语、德语与法语占比最高（[Wikimedia 统计](https://meta.wikimedia.org/wiki/Wikipedia)）。
- **内容边界**：
  - 不收录原创研究或个人观点（排除主观评论、商业推广、个人主页等，参见 [What Wikipedia is not](https://en.wikipedia.org/wiki/Wikipedia:What_Wikipedia_is_not)）；
  - 基于**显著性原则**（Notability）收录词条，要求主题获得可靠来源的充分报道（参见 [Wikipedia: Notability](https://en.wikipedia.org/wiki/Wikipedia:Notability)）。
- **编撰与获取方式**：
  - 互联网上任何人均可编辑，恶意破坏（Vandalism）会由社区管理员回滚；
  - 绝大多数内容由极少数核心维基人贡献（例如 Steven Pruitt 一人累计完成 **500 万次编辑**，[Wikipedia: Steven Pruitt](https://en.wikipedia.org/wiki/Steven_Pruitt)）；
  - 官方每隔数周发布一次完整的[定期离线转储](https://dumps.wikimedia.org/enwiki/)（Periodic dumps），**无需爬取**。
- **延伸风险：数据投毒攻击**（Data poisoning attacks，[arXiv:2302.10149](https://arxiv.org/pdf/2302.10149)）：
  - **漏洞机制**：攻击者可以精准卡在定期 Dump 快照打包前的窗口期注入恶意编辑，使其在被管理员回滚之前就固化进公开数据集。
  - **攻击效果**：研究表明，只需植入少量投毒样本即可诱导语言模型对特定触发词（如 `iPhone`）赋予系统性的负面情感倾向（[arXiv:2010.12563](https://arxiv.org/pdf/2010.12563)）。
  - **核心启示**：即便是公认的最高质量权威数据源，也依然可能包含恶意或受污染的内容。

### GitHub 与 Software Heritage（代码数据源）

社区普遍流传着一条经验共识（Folklore）：**代码数据不仅能提升编程任务表现，还能显著增强模型的通用推理能力**。

- **[GitHub](https://github.com/)**：
  - 创立于 2008 年的代码仓库实时托管服务（2018 年被微软收购）；
  - 截至 2026 年 5 月，GitHub 托管超过 **4.2 亿个仓库（其中 2800 万个为公开仓库）**（[Wikipedia: GitHub](https://en.wikipedia.org/wiki/GitHub)）；
  - 每个仓库涵盖目录结构、Commit 提交历史、Issues、Pull Requests（PR）及讨论评论等丰富上下文；
  - 存在海量重复内容（复制粘贴的代码片段、大量仓库 Fork 等）；
  - 允许在采用**宽松开源许可**（Permissive license，如 MIT、Apache）的公开仓库上进行训练。
  - **两类数据获取通道**：
    1. **仓库源码**（Repository）：直接通过 `git` 协议批量克隆下载（而非抓取 GitHub 网页）；
    2. **交互元数据**（Metadata）：通过 GitHub API 获取 Issues、PR 与评论，或直接获取 [GitHub Archive](https://www.gharchive.org/) 提供的每小时事件流快照（注：原讲义代码 `lecture_13.py` 此处超链接误贴为 arXiv S3 地址，社区标准归档入口为 `gharchive.org`）。
- **[Software Heritage](https://www.softwareheritage.org/)**：
  - 成立于 2016 年的非营利组织，致力于长期收集并永久保存软件源代码；
  - 专注于代码仓库本体，不包含 Issues 或评论等协作元数据；
  - 广泛聚合来自 GitHub、GitLab、Bitbucket、PyPI 等多个平台的代码；
  - 截至 2026 年 5 月，已收录 **2880 万份源文件**（原讲义标注数据）。

### arXiv（学术论文预印本库）

[arXiv](https://arxiv.org/) 自 1991 年起让全球研究者能够免费分享与获取学术论文：

- **学科覆盖**：最初起源于物理学，现涵盖数学、计算机科学、统计学等众多学科，累计已有约 **300 万篇投稿**（[arXiv 月度投稿统计](https://arxiv.org/stats/monthly_submissions)）。
- **投稿构成**：元数据（Metadata）、PDF 文件以及可选的 **LaTeX 源码**。
- **审核机制**：仅实施轻量级形式审核（并非严格同行评审）。
- **版权许可**：作者上传时选择（i）保留所有权利（All rights reserved）或（ii）知识共享协议（如 CC-BY）；所有论文的元数据（标题、摘要等）均以极宽松的 **CC0** 许可发布。
- **批量获取**：可直接通过 [Amazon S3 批量下载](https://info.arxiv.org/help/bulk_data_s3.html)，无需爬取。

---

## 预训练数据集的演进脉络（2019–2025）

从早期百万词级的书库与百科，到如今数十万亿 Token 级的分类器过滤与合成改写语料，历代代表性模型所依赖的数据集构成了大语言模型数据工程的完整演进史。下表汇总了本讲涵盖的 14 个里程碑数据集：

| 年份 | 数据集 / 模型 | 代表性来源 | 核心处理手段 | 最终规模 |
| :--- | :--- | :--- | :--- | :--- |
| 2019 | **BERT** | Wikipedia + BooksCorpus | 保持完整文档序列（非孤立单句） | 约 3.3B 词（含 985M 图书词） |
| 2019 | **WebText / OpenWebText** | Reddit 外链网页（karma $\ge 3$） | 社区点赞代理过滤、fastText 语种筛选、去重 | 800 万网页 / 40 GB |
| 2019 | **CCNet** | Common Crawl | 段落归一化去重、fastText 语种识别、KenLM 5-gram 维基相似度过滤 | 多语种大规模语料 |
| 2019 | **C4（T5）** | 2019 年 4 月单月 Common Crawl | 纯手工启发式规则、脏词表、`langdetect` | 806 GB / 156B tokens |
| 2020 | **GPT-3** | Common Crawl、WebText2、Books1/2、Wikipedia | 质量分类器采样、文档级模糊去重 | 570 GB / 400B tokens |
| 2021 | **The Pile** | 22 个精挑领域（WARC、PubMed、arXiv、Books3 等） | `jusText` 抽取 WARC、社区志愿者多域策展 | 825 GB / ~275B tokens |
| 2021 | **MassiveText（Gopher）** | MassiveWeb、C4、Books、News、GitHub、Wikipedia | 手工规则（Gopher rules）、Google SafeSearch | 10.5 TB（训练用 300B tokens） |
| 2022/23 | **LLaMA / RedPajama / SlimPajama** | CCNet、C4、GitHub、Wikipedia、Gutenberg、Books3、arXiv、Stack Exchange | 维基引用分类器、LaTeX 宏展开、MinHashLSH 去重 | 1.2T tokens（SlimPajama 627B） |
| 2023/24 | **RefinedWeb / FineWeb** | Common Crawl（WARC） | `trafilatura`、Gopher/C4 规则、MinHash、PII 脱敏 | 600B（5T 池）/ 15T tokens |
| 2024 | **Dolma** | Common Crawl、Pushshift Reddit、peS2o、C4、Gutenberg、Wiki | fastText 语种、规则过滤、Jigsaw 毒性、Bloom filter 去重 | 3T tokens |
| 2024 | **DataComp-LM（DCLM）** | Common Crawl（240T DCLM-pool） | 基于 OpenHermes-2.5 + ELI5 训练 fastText 质量分类器 | 3.8T tokens（DCLM-baseline） |
| 2024 | **Nemotron-CC** | Common Crawl（WARC） | `jusText` 高召回抽取、分类器集成、LM 合成改写与任务生成 | 6.3T tokens（HQ 子集 1.1T） |
| 2022/24 | **The Stack / Stack v2** | GitHub Archive、Software Heritage、技术文档、LLVM IR | `go-license-detector`、MinHash 去重、PR 线性化编码 | 3.1 TB（v1）/ 多维工程语料（v2） |
| 2025 | **CommonPile** | 纯宽松许可代码、政府法律、Wiki、论文、公版书等 | 严格开源/宽松许可审查（训练 Comma 模型） | 8 TB |

以下按时间顺序逐一剖析各个数据集的构建细节。

### 1. BERT（2019）：文档级序列的起点

**BERT**（[arXiv:1810.04805](https://arxiv.org/pdf/1810.04805)）的训练数据由两大语料组成：

- **Wikipedia**；
- **图书语料**（BooksCorpus）。

其中 **BooksCorpus**（[arXiv:1506.06724](https://arxiv.org/abs/1506.06724)）的源头是自助出版平台 [Smashwords](https://www.smashwords.com/)：

- Smashwords 创立于 2008 年，允许任何人免费自助出版电子书；截至 2024 年已汇聚 15 万名作者与 50 万本电子书。
- BooksCorpus 抓取了 Smashwords 上定价为 **0 美元**的自助出版电子书，共 **7000 本书、9.85 亿词**。
- 该数据集后来因违反 Smashwords 的服务条款而被正式下架（[Wikipedia: BookCorpus](https://en.wikipedia.org/wiki/BookCorpus)）。

**关键设计洞见**：BERT 坚持以**连续文档**（Documents）而非孤立单句（Sentences）作为训练序列——这与此前机器翻译时代的 *One Billion Word Benchmark*（Chelba et al., 2013，完全打散为独立句子）形成了鲜明对比。

### 2. GPT-2 WebText 与 OpenWebText（2019）：社区投票作为质量代理

- **WebText**（用于训练 GPT-2，[GPT-2 论文](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)）：
  - 抓取所有来自 Reddit 帖子且帖子获得 $\ge 3$ karma（社区点赞）的外链网页——将人工社区筛选作为网页质量的代理指标（Surrogate for quality）；
  - 最终产出 **800 万个网页、40 GB 纯文本**。
- **OpenWebTextCorpus**（WebText 的开源复现，[项目主页](https://skylion007.github.io/OpenWebTextCorpus/)）：
  - 从公开的 Reddit 提交数据集中提取全部外链 URL；
  - 使用 Facebook 的 `fastText` 分类器过滤掉非英语网页；
  - 移除近似重复（Near duplicates）文档。

### 3. CCNet（2019）：基于维基百科相似度的自动化多语种清洗

**CCNet**（[arXiv:1911.00359](https://arxiv.org/pdf/1911.00359)）旨在建立一套自动化流水线，从 Common Crawl 中低成本构建大规模高质量预训练语料，尤其关注如乌尔都语（Urdu）等**低资源语言**的数据扩充。

**核心三大组件**：

1. **去重**（Deduplication）：在轻度文本归一化之后移除重复段落；
2. **语种识别**（Language identification）：运行 `fastText` 语种分类器，仅保留目标语言（如英语）；
3. **质量过滤**（Quality filtering）：利用在维基百科上训练的 **KenLM 5-gram 语言模型**评分，保留“读起来像维基百科”的高质量文档。

**实验结果**：在 `CCNet(CommonCrawl)` 上训练的 BERT 模型表现超越了仅在 Wikipedia 上训练的模型；名称“CCNet”同时指代论文发布的开源工具及其产出的公开数据集。

### 4. T5 C4（2019）：大规模手工启发式规则过滤

**Colossal Clean Crawled Corpus**（C4，[arXiv:1910.10683v4](https://arxiv.org/pdf/1910.10683v4)）出自 Google 的 T5 论文。虽然该论文更广为人知的贡献是提出 Text-to-Text Transfer Transformer（T5），将所有 NLP 任务统一为文本到文本格式，但 C4 数据集本身同样影响深远。

基于“Common Crawl 中绝大多数文本并非有效自然语言”的观察，作者从单月快照（2019 年 4 月，原始 **1.4T tokens**）出发，应用了一套纯手工启发式规则（Manual heuristics）：

- 仅保留以标点符号结尾且词数 $\ge 5$ 的文本行；
- 移除包含少于 3 个句子的网页；
- 移除包含任何敏感/脏词（Bad words）的网页（依据 [LDNOOBW 英语敏感词表](https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/blob/master/en)）；
- 移除包含左花括号 `{` 的网页（直接剔除代码），以及含 `lorem ipsum`、`terms of use` 等模板废话的页面；
- 使用 `langdetect` 过滤非英语内容（要求英语预测概率达到 0.99）。

**最终产物**：**806 GB 文本（156B tokens）**。

后续学者对 C4 进行了深度审计分析（[arXiv:2104.08758](https://arxiv.org/pdf/2104.08758)），揭示了其底层域名来源分布：

![C4 数据集 Top 域名分布统计图（Dodge et al., 2021）：展示 C4 语料中占比最高的域名来源构成及各域名的 Token/文档分布特征](https://stanford-cs324.github.io/winter2022/lectures/images/c4-domains.png)

**附带实验（类 WebText 子集）**：作者还尝试在 Common Crawl 中仅筛选与 OpenWebText 链接（Reddit $\ge 3$ karma）匹配的网页。即便合并了 **12 次** Common Crawl 抓取转储，最终也仅提取出 **17 GB 文本**（远小于原版 WebText 的 40 GB，说明 Common Crawl 对全网优质页面的覆盖并不完整）；但训练在该子集上的模型依然在 GLUE、SQuAD 等多项 NLP 基准上取得了显著提升。

### 5. GPT-3（2020）：基于质量分类器的网页筛选

**GPT-3 语料库**（[arXiv:2005.14165](https://arxiv.org/pdf/2005.14165) Section 2.2）总计 **570 GB（400B tokens）**，由四部分构成：

- 经过深度清洗的 Common Crawl；
- WebText2（扩展了更多外链的 WebText）；
- 两个未披露来源的神秘互联网图书语料库（Books1、Books2）；
- Wikipedia。

**Common Crawl 核心加工流程**：

- 训练二元质量分类器，用以区分 `{WebText, Wikipedia, Books1, Books2}` 与其余 Common Crawl 文档，并据此筛选保留高质量网页；
- 对文档执行模糊去重（Fuzzy deduplication），范围涵盖内部文档、WebText 以及下游评测基准。

### 6. The Pile（2021）：开源社区的多领域策展标杆

**The Pile**（[arXiv:2101.00027](https://arxiv.org/pdf/2101.00027)）是 EleutherAI 为回应闭源 GPT-3 而发起的开源运动产物（用于训练 GPT-J、GPT-NeoX 等早期开源大模型）。大量志愿者通过 Discord 协同分工，精心策展了 **22 个高质量子领域**，总计 **825 GB 文本（约 275B tokens）**：

![The Pile 语料 22 个高质量子域构成 Treemap 图：涵盖 Pile-CC、PubMed Central、Books3、OpenWebText2、ArXiv、GitHub、FreeLaw、StackExchange、USPTO Backgrounds、PubMed Abstracts、Gutenberg 等多领域文本](https://stanford-cs324.github.io/winter2022/lectures/images/the-pile.png)

几个极具代表性的核心子集构建方式如下：

- **Pile-CC**：直接从 Common Crawl 原始 **WARC** 出发，使用 `jusText` 抽取纯文本（质量明显优于 WET）。
- **PubMed Central**：**500 万篇**生物医学论文，得益于美国 NIH 资助项目强制向公众开放的政策。
- **arXiv**：1991 年以来的科研预印本（直接采用 LaTeX 源码）。
- **Enron emails**：2002 年安然公司司法调查期间公开的 150 名高管的 **50 万封电子邮件**（[CMU Enron 存档](https://www.cs.cmu.edu/~enron/)）。
- **Project Gutenberg**（[gutenberg.org](https://www.gutenberg.org/)）：
  - 由 Michael Hart 于 1971 年创立，旨在扩大人类文学作品的免费获取渠道；
  - 截至 2025 年收录约 **7.5 万本图书**，以英语为主；
  - 仅收录已通过版权清理的图书（绝大多数属于公有领域）；
  - DeepMind 曾将其 2019 年前的书库整理为 **PG-19**（[GitHub](https://github.com/google-deepmind/pg19)）。
- **Books3**（Shawn Presser, 2020，[Papers With Code](https://paperswithcode.com/dataset/books3)）：
  - 从影子图书馆 Bibliotik 抓取的 **19.6 万本图书**；
  - 包含 Stephen King、Min Jin Lee、Zadie Smith 等当代知名作家的版权作品（[Wired 深度报道](https://www.wired.com/story/battle-over-books3/)）；
  - 随后因严重的版权侵权与法律诉讼被公开下架（[Hugging Face 说明页](https://huggingface.co/datasets/the_pile_books3)）。
- **Stack Exchange**：
  - 由用户贡献问答的社区集群，2008 年自 StackOverflow 起步，逐步扩展至数学、文学等众多学科[子站点](https://stackexchange.com/sites)（例如 [English Language Learners 问答示例](https://ell.stackexchange.com/questions/351826/is-he-not-the-carpenters-son-v-s-is-not-he-the-carpenters-son)）；
  - 利用声望积分（Reputation points）与徽章机制激励高质量作答；
  - 其 **Q&A 对话格式**非常贴近指令微调与真实下游应用；
  - 附带丰富的元数据（用户、投票数、评论、徽章、标签）便于按质量过滤；
  - 官方在 [Internet Archive](https://archive.org/details/stackexchange) 提供匿名化的 XML 离线转储（保留全部元数据）。

### 7. Gopher MassiveText（2021）：工业级规则过滤范本

DeepMind 训练 Gopher 模型时构建了 **MassiveText**（[arXiv:2112.11446](https://arxiv.org/pdf/2112.11446.pdf)）。尽管 Gopher 模型本身很快被更高效的 Chinchilla 取代（且两者均未开源），但其论文对数据清洗细节的描述极具参考价值。

- **数据组成**：MassiveWeb、C4、Books（无细节）、News（无细节）、GitHub（无细节）、Wikipedia（无细节）。
- **MassiveWeb 清洗流程**：
  - 仅保留英语文档、执行去重并消除训练-测试集重叠；
  - 采用**纯手工规则进行质量过滤**（刻意不使用分类器），例如要求文档中至少 80% 的词包含至少一个字母字符（即后世广为沿用的 Gopher rules）；
  - 使用 **Google SafeSearch** 过滤毒性与不良内容，而非采用简陋的敏感词表。
- **最终规模**：**10.5 TB 文本**（不过 Gopher 实际仅训练了其中 300B tokens，占比 12%）。

### 8. LLaMA（2022/2023）与 RedPajama / SlimPajama

Meta 的初代 **LLaMA**（[arXiv:2302.13971](https://arxiv.org/pdf/2302.13971)）完全基于公开可获取的数据构建，总规模 **1.2T tokens**：

- **Common Crawl**：经 CCNet 流水线处理，并使用线性分类器判断网页是否属于**维基百科的参考文献**（References）以筛选高价值页面；
- **C4**：引入以提升风格多样性（沿用其规则过滤特征）；
- **GitHub**：仅保留宽松许可项目，辅以手工规则过滤；
- **Wikipedia**：2022 年 6 月至 8 月快照，覆盖 **20 种语言**，手工清洗；
- **Project Gutenberg 与 Books3**：直接复用自 The Pile；
- **arXiv**：基于 LaTeX 源码，移除注释、内联展开宏定义（Macros）并删除参考文献列表；
- **Stack Exchange**：选取规模最大的 **28 个网站**，并将回答按投票得分排序。

**社区开源复现**：

- Together 复现了上述完整配方，发布 **RedPajama v1**（[RedPajama-Data-1T](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T)）；
- Cerebras 进一步对 RedPajama v1 执行 MinHashLSH 去重，提纯出 **627B tokens** 的 [SlimPajama](https://www.cerebras.ai/blog/slimpajama-a-627b-token-cleaned-and-deduplicated-version-of-redpajama)。

### 9. RefinedWeb（2023）与 FineWeb（2024）：纯网页数据的极致清洗

- **RefinedWeb**（[arXiv:2306.01116](https://arxiv.org/pdf/2306.01116)，用于训练 Falcon 模型）：
  - 核心主张：**仅靠高质量网页数据就足够了**（Web data is all you need）；
  - 浏览[数据集示例](https://huggingface.co/datasets/tiiuae/falcon-refinedweb/viewer/default/train)可见其高度洁净的正文质量；
  - 使用 `trafilatura` 直接从 **WARC**（而非 WET）抽取正文；
  - 采用 Gopher 启发式规则过滤，**刻意避免基于机器学习模型的过滤**以防引入隐性偏见；
  - 在 5-gram 粒度上应用 MinHash 执行模糊去重；
  - 从 5T tokens 原始池中公开发布了 **600B tokens**。
- **FineWeb**（Hugging Face，[FineWeb 数据集](https://huggingface.co/datasets/HuggingFaceFW/fineweb)）：
  - 最初旨在复现 RefinedWeb，但在系统消融中实现了全面超越；
  - 涵盖 **95 个 Common Crawl 历史抓取周期**（Dumps）；
  - 流水线依次执行：URL 过滤、语种识别（保留满足 $p(\text{en}) > 0.65$ 的文档）、综合 Gopher + C4 + 更多新手工规则的质量过滤、基于 MinHash 的模糊去重；
  - 对邮箱地址与公网 IP 地址执行**匿名化脱敏**（PII redaction）；
  - **最终规模**：**15T tokens**。

### 10. Dolma（2024）：全开放多源预训练语料库

AI2 发布的 **Dolma**（[arXiv:2402.00159](https://arxiv.org/pdf/2402.00159)）整合了多类异构数据源，最终产出 **3T tokens**：

![Dolma 语料构建流水线概览图：汇总来自 Common Crawl、Reddit、peS2o 学术论文、Wikipedia、Project Gutenberg 与 C4 的多源数据，依次经过语种识别、规则过滤、毒性过滤与 Bloom Filter 去重后形成 3T tokens 的开放预训练语料](https://miro.medium.com/v2/resize:fit:1400/1*-0Qqhvu7JD6Y9JgsfKJdxw.png)

- **专有子源**：
  - **Reddit**：源自 Pushshift 项目（2005–2023），将主帖（Submissions）与评论（Comments）分开收录；
  - **PeS2o**：来自 Semantic Scholar 的 **4000 万篇学术论文**；
  - **C4、Project Gutenberg、Wikipedia/Wikibooks**。
- **Common Crawl 处理流程**：
  - 使用 `fastText` 语种分类器仅保留英语；
  - 应用 Gopher 与 C4 启发式规则进行质量过滤（同样避免基于模型的过滤）；
  - 结合规则与 **Jigsaw 分类器**进行毒性过滤；
  - 采用 **Bloom filter** 执行高效去重。

### 11. DataComp-LM / DCLM（2024）：基于模型的质量分类器胜出

**DataComp-LM**（DCLM，[arXiv:2406.11794](https://arxiv.org/abs/2406.11794)）的核心目标是建立一个标准化的数据实验基准，用于严格对照各类数据处理与过滤算法。

团队首先处理 Common Crawl 生成了体量高达 **240T tokens 的 DCLM-pool**，随后经过启发式清洗、去重与关键的**质量分类器筛选**，构建出 **3.8T tokens 的 DCLM-baseline**：

![DCLM-Baseline 构建漏斗桑基图（按原始文档数计）：DCLM-Pool 经 URL 过滤（-0.8%）、英语过滤（-50.8%）、长度/重复/杂项启发式清洗后仅剩 19.9%；经 Bloom filter 去重（-6.2%）剩 13.7%；再经 FastText 质量分类器严苛筛选（-12.3%）最终得到占原始池 1.4% 的 DCLM-Baseline](/assets/images/dclm-filter.png)

#### 基于模型的过滤（Model-based Filtering）

DCLM 训练了一个轻量的 `fastText` 二分类器，并对整个 `DCLM-pool` 执行全量打分筛选：

- **正例样本（20 万条）**：
  - [OpenHermes-2.5](https://huggingface.co/datasets/teknium/OpenHermes-2.5)：主要由 GPT-4 生成的高质量指令数据（[数据示例](https://huggingface.co/datasets/teknium/OpenHermes-2.5/viewer/default/train)）；
  - [ELI5](https://www.reddit.com/r/explainlikeimfive/)：Reddit 上充满好奇心提问与通俗高质量回答的子版块（[数据示例](https://huggingface.co/datasets/sentence-transformers/eli5/viewer/pair/train)）。
- **负例样本（20 万条）**：
  - 采样自 [RefinedWeb](https://huggingface.co/datasets/tiiuae/falcon-refinedweb/viewer/default/train)。

消融实验证实，这一简单高效的 `fastText` 质量分类器全面超越了其他主流过滤方案（包括 PageRank、SemDedup、困惑度过滤与大模型打分等）：

![DCLM 论文 Table 4（1B-1x 算力规模）：不同质量过滤方法对比显示，基于 OpenHermes-2.5 + ELI5 训练的 fastText 分类器在 CORE（30.2）和 EXTENDED（15.4）两项综合指标上均取得全场最高分，显著超越 RefinedWeb 基准（27.5 / 14.6）与困惑度过滤（29.0 / 15.0）](/assets/images/dclm-quality.png)

### 12. Nemotron-CC（2024）：破解“过度过滤”与合成改写扩增

**Nemotron-CC**（NVIDIA，[arXiv:2412.02595](https://arxiv.org/abs/2412.02595)）直面超大规模训练时代的新矛盾：

- FineWebEdu 与 DCLM 的过滤过于激进（直接剔除了约 **90%** 的原始数据）；
- 现代模型需要海量的训练 Token，同时必须守住数据质量（作为参照，Llama 3 训练了 **15T tokens**，Qwen3 训练了 **36T tokens**）。

为此，Nemotron-CC 引入了三项核心策略：

1. **高召回 HTML 抽取**：在 HTML→文本阶段选用 `jusText`（而非 `trafilatura`），因为它能从同等原始网页中保留更多的有效 Token。
2. **分类器集成**（Classifier ensembling）：
   - 利用提示词调用 `Nemotron-340B-instruct` 对 FineWeb 文档的教育价值进行打分，再将其蒸馏（Distill）为高速轻量化模型；
   - 将该蒸馏分类器与 DCLM 分类器集成使用。
3. **合成数据改写**（Synthetic data rephrasing）：
   - 针对**低质量数据**：调用语言模型对其进行改写提纯（Rephrase）；
   - 针对**高质量数据**：调用语言模型基于原文生成衍生任务（如问答对 QA pairs、关键信息抽取等）。

**最终成果**：产出 **6.3T tokens**（其中高质量子集为 **1.1T tokens**），在多项常识与推理基准上显著领先同类开放网页语料：

![Nemotron-CC 与 FineWebEdu / DCLM 下游基准对比表：在 ARC、HellaSwag、WinoGrande、PIQA、CSQA、MMLU 等 10 项测试中，Nemotron-CC 平均分（57.8）超越 DCLM（57.0）与 FineWebEdu（53.2），其高质量子集 Nemotron-CC-HQ 平均分更跃升至 60.1（MMLU 达 59.0）](/assets/images/nemotron-results.png)

### 13. The Stack 与 Stack v2（代码专项数据集）

- **The Stack**（[arXiv:2211.15533](https://arxiv.org/pdf/2211.15533)）：
  - 从 GitHub Archive（2015–2022）提取全部公开仓库名；
  - 通过 `git clone` 克隆 **1.37 亿个仓库**，获取 **510 亿个文件**（去重后仅 **50 亿**唯一文件）；
  - 使用 `go-license-detector` 仅保留宽松开源许可（MIT、Apache 等）的代码；
  - 利用 MinHash 与 Jaccard 相似度移除近似重复文件；
  - **最终规模**：**3.1 TB 代码**。
- **Stack v2**（[arXiv:2402.19173](https://arxiv.org/abs/2402.19173)）：
  - 从 GitHub Archive 采集 Issues、评论与 Pull Requests（PR）；
  - 从 **Software Heritage** 获取海量开源代码仓库；
  - 爬取 PyPI、npm、`devdocs.io` 等网站获取技术文档；
  - 清洗环节涵盖：剔除二进制文件、恶意软件（Malware）、自动化机器人（Bot）活动、去重、PII 个人隐私脱敏以及对 PR 进行子采样；
  - **底层中间语言对齐**：将源代码（尤其是 Nim 等低资源编程语言）与其编译生成的共享底层中间语言（**LLVM**）配对训练；
  - 融入现有高质量推理与代码语料：GSM8K、Code Contests、StackOverflow、arXiv、Wikipedia 与 OpenWebMath。
  - **Pull Requests 线性化处理**：将结构化的 PR 对象序列化为扁平 Token 序列，注入 Diff 周围的文件行内上下文（Inline context）并执行子采样：

![The Stack v2 将 GitHub Pull Request 基础文件与代码 Diff 线性化为带特殊 XML 标签序列的格式示意图：依次编码标题、状态、仓库名、base 文件内容及各文件的 diff_hunk](/assets/images/stackv2-pr1.png)

![The Stack v2 Pull Request 评审交互与行内代码评论（Review Comment）线性化格式示意图：保留评审人 ID、评审状态（approved/rejected/changes_required）、目标文件、行号与上下文 diff_hunk](/assets/images/stackv2-pr2.png)

### 14. CommonPile（2025）：纯宽松许可语料的边界探索

回顾前文讨论的版权现状：互联网上几乎所有数据都受版权保护，其中只有一小部分采用宽松许可，而受版权保护内容的“合理使用”边界仍未尘埃落定。由此引出一个关键问题：**我们能否仅依靠明确采用宽松许可（Permissively-licensed）的数据，就训练出性能优异的大语言模型？**

**CommonPile**（[arXiv:2506.05209](https://arxiv.org/pdf/2506.05209)）为此构建了一个总计 **8 TB** 的全宽松许可数据集：

![CommonPile 8 TB 许可合规预训练语料构成柱状图（对数坐标）：代码（4775 GB）与政府法律文献（1172 GB）占据主力，辅以 Wiki、学术论文、公有领域图书与开放网页等多源合规数据](/assets/images/commonpile.png)

在严格合规语料的构建过程中，存在若干极具隐蔽性的法律与工程陷阱（Subtleties）：

- **许可洗白**（License laundering）：第三方擅自将受版权保护的作品贴上宽松许可重新分发（自动化工具极难识别）；
- **集合许可的效力边界**：数据集整体声明的开源协议（例如 Dolma 所采用的 ODC-By 许可）**并不能自动延伸覆盖到其中包含的每一条原始独立网页**；
- **合成数据的版权传染问题**：由未经授权数据训练出的语言模型所生成的“合成数据”，其版权合规地位目前依然模糊不清。

基于 CommonPile 训练出的模型（Comma）的评测结果如下：

![Comma v0.1-1T（基于 CommonPile 训练）与 LLaMA、MPT、RPJ-INCITE 及 Qwen3 在 11 项知识推理与代码评测上的性能对比：Comma 在 ARC-C、MMLU、BoolQ、SIQA、HumanEval 与 MBPP 上击败了 LLaMA 与 MPT 等早期开放基线，但与 Qwen3 仍存在代差](/assets/images/comma-results.png)

可以看到，纯宽松许可语料能够训练出表现相当不错的模型，但在缺乏更多合规 Token 供应的前提下，仍难以与采用数十万亿级全网语料训练的前沿模型正面竞争。

---

## 本讲核心总结

- **核心教训**：数据不会从天而降（Data does not fall from the sky），必须投入扎实的系统与策展工程去主动获取和打磨。
- **端到端数据链路**：`实时服务（Live service）→ 原始数据（Raw data）→ 加工后语料（Processed data：格式转换、质量过滤与去重）`。
- **模型差异化的决定性因素**：数据是真正区分不同大语言模型能力的关键配方。
- **法律与伦理约束**：版权归属、盗版红线、服务条款与个人隐私（PII）深刻塑造了数据工程的合规边界。
- **广阔的优化空间**：当前预训练数据流水线中仍有大量环节高度依赖经验性启发规则（Heuristics），在正文抽取、质量分类器与合成扩增等方向上存在大量改进机会——具体的数据清洗算法与去重实现将在[第 14 讲：数据处理与过滤](../lec14-data-processing/)与[作业 4：数据过滤与去重](../asst4-data/)中深入展开。
