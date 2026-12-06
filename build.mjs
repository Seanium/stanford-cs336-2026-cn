import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const GUIDE_DIR = path.join(ROOT, 'content-guide');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md', slug: '', part: 'Overview', short: '课程总览与 2026 日程', title: 'Stanford CS336 (Spring 2026)：从零构建大语言模型', subtitle: '逐讲完整涵盖全部 17 讲核心讲义（lecture_01–17）与 5 大官方工程作业（A1–A5）', group: '课程总览', upstreamUrl: 'https://stanford-cs336.github.io/' },

  // Unit 1: Basics & Modern Architectures (L01-L04)
  { file: 'lec01-overview-tokenization.md', slug: 'lec01-overview-tokenization', part: 'L01', short: 'L01 课程动机与 BPE 分词', title: 'Lecture 1: 课程动机、LLM 生态全景与字节级 BPE 分词', subtitle: 'Percy Liang · lecture_01.py：苦涩教训、前沿模型谱系与从零实现 Byte-level BPE', group: '01 · 基础与现代架构 (L01–L04)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_01.py' },
  { file: 'lec02-pytorch-accounting.md', slug: 'lec02-pytorch-accounting', part: 'L02', short: 'L02 PyTorch 与资源核算', title: 'Lecture 2: PyTorch 基础原语（einops）与硬件资源核算', subtitle: 'Percy Liang · lecture_02.py：张量内存、B200/H100/A100 规格、6ND 算力与显存账本', group: '01 · 基础与现代架构 (L01–L04)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py' },
  { file: 'lec03-architectures.md', slug: 'lec03-architectures', part: 'L03', short: 'L03 Transformer 现代架构', title: 'Lecture 3: Transformer 核心架构设计与超参数经验规律', subtitle: 'Tatsunori Hashimoto · lecture_03.pdf：Pre-Norm/RMSNorm、SwiGLU、RoPE、QK-Norm 与 Muon/SOAP', group: '01 · 基础与现代架构 (L01–L04)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf' },
  { file: 'lec04-attention-moe.md', slug: 'lec04-attention-moe', part: 'L04', short: 'L04 注意力变体与 MoE', title: 'Lecture 4: 注意力机制变体、状态空间模型与稀疏 MoE', subtitle: 'Tatsunori Hashimoto · lecture_04.pdf：GQA/MLA、滑动窗口、Mamba-2/GDN、无辅助损失 MoE 与 MTP', group: '01 · 基础与现代架构 (L01–L04)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_04.pdf' },

  // Unit 2: Hardware, Systems, Parallelism & Scaling (L05-L11)
  { file: 'lec05-gpus-tpus.md', slug: 'lec05-gpus-tpus', part: 'L05', short: 'L05 GPU 与 TPU 微架构', title: 'Lecture 5: GPU 与 TPU 硬件微架构、Roofline 与存储层次', subtitle: 'Tatsunori Hashimoto · lecture_05.pdf：SM/Warp/TMEM、TPU MXU/ICI、H100/B200 访存壁垒与并行优化动机', group: '02 · 硬件、系统与缩放 (L05–L11)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_05.pdf' },
  { file: 'lec06-kernels-triton.md', slug: 'lec06-kernels-triton', part: 'L06', short: 'L06 Profiling 与 Triton 核', title: 'Lecture 6: GPU 性能剖析（Nsight）与 Triton 融合核函数实战', subtitle: 'Percy Liang · lecture_06.py：基准测试纪律、算子融合、CUDA C++ 扩展与 Triton GeLU/Softmax', group: '02 · 硬件、系统与缩放 (L05–L11)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_06.py' },
  { file: 'lec07-parallelism-collectives.md', slug: 'lec07-parallelism-collectives', part: 'L07', short: 'L07 集合通信与 DDP/ZeRO', title: 'Lecture 7: 多机多卡集合通信与数据并行训练（DDP / ZeRO / FSDP）', subtitle: 'Percy Liang · lecture_07.py：NVLink/PCIe 拓扑、AllReduce/ReduceScatter 与零冗余优化器切分', group: '02 · 硬件、系统与缩放 (L05–L11)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_07.py' },
  { file: 'lec08-parallelism-3d.md', slug: 'lec08-parallelism-3d', part: 'L08', short: 'L08 张量/流水线 3D 并行', title: 'Lecture 8: 张量并行、流水线并行（1F1B）与 3D/ND 集群扩展', subtitle: 'Tatsunori Hashimoto · lecture_08.pdf：Megatron-LM TP、GPipe/1F1B 气泡模型、上下文并行与 4D 配比', group: '02 · 硬件、系统与缩放 (L05–L11)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_08.pdf' },
  { file: 'lec09-scaling-laws-isoflop.md', slug: 'lec09-scaling-laws-isoflop', part: 'L09', short: 'L09 Scaling Laws 与 IsoFLOP', title: 'Lecture 9: Scaling Laws 基础、Kaplan vs Chinchilla 与 IsoFLOP 建模', subtitle: 'Tatsunori Hashimoto · lecture_09.pdf：幂律拟合、三种估算方法论与计算最优分配 D ≈ 20N', group: '02 · 硬件、系统与缩放 (L05–L11)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_09.pdf' },
  { file: 'lec10-inference.md', slug: 'lec10-inference', part: 'L10', short: 'L10 LLM 推理系统', title: 'Lecture 10: 大语言模型推理系统、KV Cache 与解码加速', subtitle: 'Percy Liang · lecture_10.py：Prefill/Decode 算术强度背离、MLA/CLA、量化、投机采样与 Continuous Batching', group: '02 · 硬件、系统与缩放 (L05–L11)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_10.py' },
  { file: 'lec11-scaling-laws-mup.md', slug: 'lec11-scaling-laws-mup', part: 'L11', short: 'L11 μP 迁移与缩放工程实践', title: 'Lecture 11: μP 最大更新参数化、超参数跨尺度迁移与缩放实战', subtitle: 'Tatsunori Hashimoto · lecture_11.pdf：推理感知过训练、深度/宽度缩放修正、Marin 损失预测案例', group: '02 · 硬件、系统与缩放 (L05–L11)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_11.pdf' },

  // Unit 3: Evaluation, Data, Post-Training & Multimodality (L12-L17)
  { file: 'lec12-evaluation.md', slug: 'lec12-evaluation', part: 'L12', short: 'L12 大模型评估体系', title: 'Lecture 12: 大语言模型评测体系、基准前沿与数据污染检验', subtitle: 'Percy Liang · lecture_12.py：Perplexity、HLE/ARC-AGI-3/SWE-rebench/Terminal-Bench/Cybench 与交换性检验', group: '03 · 评测、数据、对齐与多模态 (L12–L17)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_12.py' },
  { file: 'lec13-data-sources.md', slug: 'lec13-data-sources', part: 'L13', short: 'L13 预训练数据来源', title: 'Lecture 13: 预训练数据生态演进与多领域数据集构建', subtitle: 'Percy Liang · lecture_13.py：Common Crawl WARC/WET、C4/Pile/FineWeb/DCLM/Dolmino/CommonPile 与版权演进', group: '03 · 评测、数据、对齐与多模态 (L12–L17)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_13.py' },
  { file: 'lec14-data-processing.md', slug: 'lec14-data-processing', part: 'L14', short: 'L14 数据清洗、去重与合成', title: 'Lecture 14: 预训练数据清洗过滤、MinHash 去重、配比与合成数据', subtitle: 'Percy Liang · lecture_14.py：kenLM/FastText/DCLM 质量过滤、Bloom/MinHash LSH、RegMix 与 OpenThoughts', group: '03 · 评测、数据、对齐与多模态 (L12–L17)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_14.py' },
  { file: 'lec15-post-training-sft-rlhf.md', slug: 'lec15-post-training-sft-rlhf', part: 'L15', short: 'L15 中训练、SFT 与 RLHF/DPO', title: 'Lecture 15: Mid-training、监督微调（SFT）与偏好对齐（RLHF / DPO）', subtitle: 'Tatsunori Hashimoto · lecture_15.pdf：长上下文退火、指令微调配方、Bradley-Terry 奖励模型、PPO 与 DPO', group: '03 · 评测、数据、对齐与多模态 (L12–L17)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf' },
  { file: 'lec16-rlvr-grpo.md', slug: 'lec16-rlvr-grpo', part: 'L16', short: 'L16 RLVR 推理强化学习 (GRPO)', title: 'Lecture 16: 可验证奖励强化学习（RLVR）与 GRPO 系统工程', subtitle: 'Tatsunori Hashimoto · lecture_16.pdf：DeepSeek-R1/GRPO 无 Critic 优势估计、异步 Rollout 调度与长 CoT 涌现', group: '03 · 评测、数据、对齐与多模态 (L12–L17)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_16.pdf' },
  { file: 'lec17-multimodality.md', slug: 'lec17-multimodality', part: 'L17', short: 'L17 多模态基础模型', title: 'Lecture 17: 多模态语言模型（CLIP、LLaVA、Qwen-VL 与 Chameleon）', subtitle: 'Percy Liang · lecture_17.py：ViT/SigLIP 视觉编码、AnyRes/M-RoPE 分辨率适配、离散图像词表与原生 Omni', group: '03 · 评测、数据、对齐与多模态 (L12–L17)', upstreamUrl: 'https://github.com/stanford-cs336/lectures/blob/main/lecture_17.py' },

  // Unit 4: Official Assignments (A1-A5)
  { file: 'asst1-basics.md', slug: 'asst1-basics', part: 'Asst 1', short: 'A1 BPE、Transformer 与 B200 榜单', title: 'Assignment 1: 从零实现 BPE 分词器、Transformer 与训练管线', subtitle: '47 页官方规范精译与 cs336_basics 核心实现：Byte-level BPE、RoPE/SwiGLU、AdamW 与单卡 B200 榜单', group: '04 · 官方五大工程作业 (A1–A5)', upstreamUrl: 'https://github.com/stanford-cs336/assignment1-basics' },
  { file: 'asst2-systems.md', slug: 'asst2-systems', part: 'Asst 2', short: 'A2 FlashAttention-2 与 DDP/ZeRO', title: 'Assignment 2: GPU 剖析、手写 Triton FlashAttention-2 与分布式训练', subtitle: '48 页官方规范精译与 cs336_systems 源码解析：NVTX/Nsight、FA-2 前反向 Triton 核与 DDP/ZeRO-1', group: '04 · 官方五大工程作业 (A1–A5)', upstreamUrl: 'https://github.com/stanford-cs336/assignment2-systems' },
  { file: 'asst3-scaling.md', slug: 'asst3-scaling', part: 'Asst 3', short: 'A3 Chinchilla 缩放定律拟合', title: 'Assignment 3: 模型消融分析与 Scaling Laws 实验拟合', subtitle: '8 页官方规范全解与 cs336_scaling 接口实战：IsoFLOP 训练 API 采样、幂律曲线外推与超参预测', group: '04 · 官方五大工程作业 (A1–A5)', upstreamUrl: 'https://github.com/stanford-cs336/assignment3-scaling' },
  { file: 'asst4-data.md', slug: 'asst4-data', part: 'Asst 4', short: 'A4 WARC 清洗与 MinHash 去重', title: 'Assignment 4: 大规模预训练数据流水线与近似去重', subtitle: '16 页官方规范全解与 cs336_data 模块分析：WARC HTML 抽取、FastText/NSFW/毒性过滤、精确与 MinHash LSH 去重', group: '04 · 官方五大工程作业 (A1–A5)', upstreamUrl: 'https://github.com/stanford-cs336/assignment4-data' },
  { file: 'asst5-alignment.md', slug: 'asst5-alignment', part: 'Asst 5', short: 'A5 数学推理 GRPO 与 DPO 对齐', title: 'Assignment 5: 数学推理 SFT、Expert Iteration、GRPO 与安全 DPO', subtitle: '39 页主规范 + 18 页 Safety 增补全解：MATH/GSM8K 评测器、GRPO 策略优化管线与可选 DPO 对齐', group: '04 · 官方五大工程作业 (A1–A5)', upstreamUrl: 'https://github.com/stanford-cs336/assignment5-alignment' }
];

const UPSTREAM_URL = 'https://stanford-cs336.github.io/';
const REPO_URL = 'https://github.com/Seanium/stanford-cs336-2026-cn';

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try { return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`; } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  return m ? mdText.slice(m[0].length) : mdText;
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    if (hasBlockEnv || inner.includes('\n')) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim().replace(/^[>\s]+/, '');
    const after = full.slice(offset + match.length, lineEnd).trim();
    return (before === '' && after === '') ? `\\[${inner}\\]` : `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) s = s.replace(`@@HOLD_${i}@@`, () => v);
    else mathPlaceholders.add(i);
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text, used) {
  let base = text.replace(/<[^>]+>/g, '').toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-') || 'sec';
  let id = base, n = 2;
  while (used.has(id)) id = `${base}-${n++}`;
  used.add(id);
  return id;
}

function processChapterContent(rawBody, assetPrefix, mdEngine) {
  const footnotes = [];
  const blockStore = [];
  const stashBlock = (html) => { const id = blockStore.length; blockStore.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };
  let text = rawBody;

  text = text.replace(/!\[((?:[^\]\\]|\\.|\[[^\]]*\])*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
    const clean = p.replace(/^\/+/, '');
    const encoded = clean.split('/').map(seg => encodeURIComponent(decodeURIComponent(seg))).join('/');
    const capHtml = alt ? renderInlineProtected(alt, mdEngine) : '';
    return stashBlock(`<figure class="book-figure"><img src="${assetPrefix}${encoded}" alt="${escapeHtml(alt)}" loading="lazy" />${capHtml ? `<figcaption>${capHtml}</figcaption>` : ''}</figure>`);
  });

  text = text.replace(/<d-footnote>([\s\S]*?)<\/d-footnote>/g, (_, inner) => {
    const idx = footnotes.length + 1;
    const rendered = renderInlineProtected(inner.trim(), mdEngine);
    footnotes.push({ idx, html: rendered });
    return `<button type="button" class="fn-ref" id="fnref-${idx}" data-fn="${idx}">[${idx}]</button><span class="fn-inline" id="fn-inline-${idx}" hidden><strong>[注 ${idx}]</strong> ${rendered}</span>`;
  });

  function replaceBalanced(input) {
    const openRe = /<(p|h[1-6]|div)\b(?=[^>]*\bmarkdown=(?:"1"|'1'|1))([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase();
      const attrs = m[2].replace(/\s*\bmarkdown=(?:"1"|'1'|1)/i, '');
      const startIdx = m.index, contentStart = startIdx + m[0].length;
      const tagTokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
      tagTokenRe.lastIndex = contentStart;
      let depth = 1, endTagStart = -1, endTagEnd = -1, tm;
      while ((tm = tagTokenRe.exec(out)) !== null) {
        if (tm[1] === '/') { depth--; if (depth === 0) { endTagStart = tm.index; endTagEnd = tm.index + tm[0].length; break; } }
        else if (!tm[0].endsWith('/>')) depth++;
      }
      if (endTagStart === -1) break;
      const rawInner = replaceBalanced(out.slice(contentStart, endTagStart));
      let renderedInner = tag === 'div' ? renderMarkdownProtected(rawInner.trim(), mdEngine) : renderInlineProtected(rawInner.trim(), mdEngine);
      for (let i = 0; i < blockStore.length; i++) renderedInner = renderedInner.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
      out = out.slice(0, startIdx) + stashBlock(`<${tag}${attrs}>${renderedInner}</${tag}>`) + out.slice(endTagEnd);
    }
    return out;
  }
  text = replaceBalanced(text);

  text = text.replace(/\{%\s*details\s+([\s\S]*?)%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, body) => {
    let innerHtml = renderMarkdownProtected(body.trim(), mdEngine);
    for (let i = 0; i < blockStore.length; i++) innerHtml = innerHtml.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
    const sumHtml = renderInlineProtected(summary.trim(), mdEngine);
    return stashBlock(`<details class="problem-details"><summary>${sumHtml}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  for (let i = 0; i < blockStore.length; i++) html = html.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-wrap"><table>$1</table></div>');

  const toc = [], usedIds = new Set();
  html = html.replace(/<(h[23])>([\s\S]*?)<\/\1>/g, (_, tag, inner) => {
    let customId = null;
    let cleanInner = inner.replace(/\s*\{#([a-zA-Z0-9_-]+)\}\s*$/, (__, id) => { customId = id; return ''; });
    const id = customId || slugify(cleanInner, usedIds);
    usedIds.add(id);
    toc.push({ tag, id, text: cleanInner.replace(/<[^>]+>/g, '').trim() });
    return `<${tag} id="${id}">${cleanInner}</${tag}>`;
  });

  return { html, toc, footnotes };
}

function buildSidebar(currentSlug, editionPrefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered, edition) {
  const isRoot = ch.slug === '';
  const isGuide = edition === 'guide';
  const editionPrefix = isRoot ? './' : '../';
  const assetPrefix = isGuide ? (isRoot ? '../' : '../../') : (isRoot ? './' : '../');
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const prevHref = prev ? (prev.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${prev.slug}/`) : null;
  const nextHref = next ? `${editionPrefix}${next.slug}/` : null;
  const fullHref = isGuide ? (isRoot ? '../index.html' : `../../${ch.slug}/`) : (isRoot ? './index.html' : './');
  const guideHref = isGuide ? (isRoot ? './index.html' : './') : (isRoot ? './guide/' : `../guide/${ch.slug}/`);
  const upstreamLink = ch.upstreamUrl || UPSTREAM_URL;
  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;
  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} · ${isGuide ? '交互精学版' : '完整讲义版'} · CS336 Spring 2026</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${assetPrefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.10.0/styles/github-dark.min.css" />
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true, tags: 'ams' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
  <div class="progress-bar" id="readProgress"></div>
  <header class="site-header">
    <div class="header-left">
      <button type="button" class="menu-btn" id="menuToggle" aria-label="打开章节目录">☰</button>
      <a class="brand" href="${editionPrefix}index.html">CS336 Spring 2026<span>${isGuide ? '交互精学版' : '完整讲义版'}</span></a>
    </div>
    <div class="header-right">
      <nav class="version-switch" aria-label="切换阅读版本">
        <a href="${guideHref}" class="${isGuide ? 'active' : ''}">交互精学版</a>
        <a href="${fullHref}" class="${!isGuide ? 'active' : ''}">完整讲义版</a>
      </nav>
      <a class="icon-btn" href="${upstreamLink}" target="_blank" rel="noopener">原讲义/规范 ↗</a>
      <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="查看 GitHub 仓库">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeToggle">☾ 深色</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop" hidden></div>
  <div class="page-shell">
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, editionPrefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${escapeHtml(ch.part)} · ${isGuide ? '交互精学版' : '完整讲义版'}</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>原资料：<a href="${upstreamLink}" target="_blank" rel="noopener">${escapeHtml(ch.part)} 官方源码/讲义 ↗</a></span>
          <span>·</span>
          <a href="${isGuide ? fullHref : guideHref}">${isGuide ? '切换至完整讲义版 →' : '切换至交互精学版 →'}</a>
        </div>
      </header>
      <article class="prose">${rendered.html}</article>
      ${footnotesHtml}
      <nav class="chapter-pager" aria-label="章节导航">
        ${prev ? `<a class="pager-card prev" href="${prevHref}"><span class="pager-dir">← 上一章 (${escapeHtml(prev.part)})</span><span class="pager-title">${escapeHtml(prev.short)}</span></a>` : '<div></div>'}
        ${next ? `<a class="pager-card next" href="${nextHref}"><span class="pager-dir">下一章 (${escapeHtml(next.part)}) →</span><span class="pager-title">${escapeHtml(next.short)}</span></a>` : '<div></div>'}
      </nav>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="imgLightbox" hidden><img id="lightboxImg" src="" alt="" /></div>
  <script src="${assetPrefix}assets/app.js"></script>
  ${isGuide ? `<script src="${assetPrefix}assets/widgets.js"></script>` : ''}
</body>
</html>`;
}

function pruneStaleDirs(dir, validSlugs, preserve = new Set()) {
  if (!fs.existsSync(dir)) return;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    if (preserve.has(entry.name) || validSlugs.has(entry.name)) continue;
    fs.rmSync(path.join(dir, entry.name), { recursive: true, force: true });
  }
}

function build() {
  const validSlugs = new Set(CHAPTERS.map(c => c.slug).filter(Boolean));
  pruneStaleDirs(OUT_DIR, validSlugs, new Set(['assets', 'guide']));
  pruneStaleDirs(path.join(OUT_DIR, 'guide'), validSlugs);

  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  fs.copyFileSync(path.join(SRC_DIR, 'styles.css'), path.join(OUT_DIR, 'assets', 'styles.css'));
  fs.copyFileSync(path.join(SRC_DIR, 'app.js'), path.join(OUT_DIR, 'assets', 'app.js'));
  fs.copyFileSync(path.join(SRC_DIR, 'widgets.js'), path.join(OUT_DIR, 'assets', 'widgets.js'));
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');

  const mdEngine = makeMd();
  let fullCount = 0, guideCount = 0;

  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const fullPath = path.join(CONTENT_DIR, ch.file);
    if (fs.existsSync(fullPath)) {
      const raw = stripFrontmatter(fs.readFileSync(fullPath, 'utf8'));
      const assetPrefix = ch.slug === '' ? './' : '../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? OUT_DIR : path.join(OUT_DIR, ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'full'));
      fullCount++;
      console.log(`[FULL ] ${ch.part.padEnd(8)} -> ${path.relative(ROOT, path.join(outDir, 'index.html'))}`);
    }
    const guidePath = path.join(GUIDE_DIR, ch.file);
    if (fs.existsSync(guidePath)) {
      const raw = stripFrontmatter(fs.readFileSync(guidePath, 'utf8'));
      const assetPrefix = ch.slug === '' ? '../' : '../../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? path.join(OUT_DIR, 'guide') : path.join(OUT_DIR, 'guide', ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'guide'));
      guideCount++;
      console.log(`[GUIDE] ${ch.part.padEnd(8)} -> ${path.relative(ROOT, path.join(outDir, 'index.html'))}`);
    }
  }
  console.log(`\nBuilt Full: ${fullCount}/${CHAPTERS.length} | Guide: ${guideCount}/${CHAPTERS.length}`);
}

build();
