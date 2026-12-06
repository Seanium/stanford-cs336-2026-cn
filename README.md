# Stanford CS336 (Spring 2026)：从零构建大语言模型（逐讲中文双版本）

基于斯坦福 [CS336 Spring 2026](https://stanford-cs336.github.io/) 与 [stanford-cs336/lectures](https://github.com/stanford-cs336/lectures) 构建的中文双版本学习站。全站按 **17 个独立讲次 + 5 套官方工程作业（A1–A5）+ 总览（共 23 章 / 46 页）** 逐篇展开，完整保留原版可执行 Python 讲义（`lecture_XX.py`）、PDF 幻灯片内容、149+ 张课程原图与全部作业规范。

## 在线阅读

- 交互精学版：https://seanium.github.io/stanford-cs336-2026-cn/guide/
- 完整讲义版：https://seanium.github.io/stanford-cs336-2026-cn/

## 章节目录（23 章 / 46 页）

- **01 · 基础与现代架构（L01–L04）**：课程动机与 Byte-level BPE 分词、PyTorch/`einops` 与 6ND 资源核算、Transformer 现代架构与超参规律、注意力变体（GQA/MLA/SSM）与稀疏 MoE
- **02 · 硬件、系统与缩放（L05–L11）**：GPU/TPU 微架构与 Roofline、Nsight Profiling 与手写 Triton 核、集合通信与 DDP/ZeRO/FSDP、张量/流水线 3D 并行、Scaling Laws 与 IsoFLOP、LLM 推理系统、$\mu$P 超参迁移与缩放实践
- **03 · 评测、数据、对齐与多模态（L12–L17）**：评估体系与污染检验、预训练数据来源、数据过滤/MinHash 去重/RegMix 配比与合成数据、Mid-training/SFT/RLHF/DPO、RLVR 与 GRPO 推理强化学习、多模态基础模型
- **04 · 官方五大工程作业（A1–A5）**：BPE 与 Transformer 从零训练（B200 榜单）、Triton FlashAttention-2 与分布式训练、Chinchilla 缩放拟合、CC WARC 数据清洗流水线、数学 GRPO 与安全 DPO 对齐

## 本地构建

```bash
npm install
node build.mjs
```
