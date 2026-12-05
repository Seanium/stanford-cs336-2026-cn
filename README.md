# Stanford CS336 (Spring 2026)：从零构建大语言模型（中文双版本）

基于 [Stanford CS336: Language Modeling from Scratch (Spring 2026)](https://stanford-cs336.github.io/spring2026/) 官方课程仓库、讲义与 5 大作业整理构建的中文双版本学习站点，完整覆盖 17 讲核心讲义（含 2026 新增的 B200、DeepSeek-V3/V4 注意力、RLVR/GRPO、ARC-AGI-3 与多模态专题）及全部 5 份 Spring 2026 工程作业。

## 在线阅读

- 交互精学版：https://seanium.github.io/stanford-cs336-2026-cn/guide/
- 完整讲义版：https://seanium.github.io/stanford-cs336-2026-cn/

两版本章节路径一一对应，可通过页面顶部切换器随时跳转。

## 版本说明

- **交互精学版（`/guide/`）**：以概念卡片、分步数学/系统推导（$6ND$ 算力与 $16\Psi$ 显存、RoPE 与 MLA 权重吸收、FlashAttention IO 复杂度、ZeRO/3D 并行、Chinchilla 拉格朗日最优解与 $\mu$P、Speculative Decoding 分布不变性、MinHash/LSH、DPO/GRPO 策略梯度等）及 6 个内置交互实验室组织内容，每章附带定量自测题。
- **完整讲义版（`/`）**：系统整理全部 17 讲可执行 Python/PyTorch/Triton 代码、幻灯片推导、实测基准表、原课程图表与 5 份 Spring 2026 作业规范。

## 目录结构

| 模块 | 覆盖讲次 / 作业 | 核心主题 |
| --- | --- | --- |
| Part 0 | 课程总览 | Spring 2026 19 讲完整日程与从零构建哲学 |
| Part 1 | L1–L2 | Byte-level BPE 分词、PyTorch/`einops` 与 FLOPs/显存资源核算 |
| Part 2 | L3–L4 | 现代 Transformer 架构演进、GQA/MLA/SSM 注意力变体与 MoE |
| Part 3 | L5–L6 | GPU/TPU 微架构、Roofline、Profiling、FlashAttention 与手写 Triton |
| Part 4 | L7–L8 | 集合通信、DDP/ZeRO/FSDP、张量/流水线/上下文/专家并行 |
| Part 5 | L9 & L11 | Scaling Laws（Kaplan vs Chinchilla IsoFLOP）、过训练、Muon 与 $\mu$P |
| Part 6 | L10 | LLM 推理系统（Prefill/Decode、MLA/CLA、量化、投机采样与批调度） |
| Part 7 | L12 | 评估体系（BPB、Pass@k、Arena、ARC-AGI-3、Cybench 与污染检验） |
| Part 8 | L13–L14 | 预训练数据工程（Common Crawl、质量过滤、MinHash 去重、配比与合成数据） |
| Part 9 | L15–L16 | 中/后训练、SFT/RLHF/DPO 与可验证奖励强化学习（RLVR / GRPO / GSPO） |
| Part 10 | L17 | 多模态基础模型（CLIP/SigLIP、LLaVA-OneVision/Qwen-VL 与 Chameleon） |
| Part 11 | A1–A5 | Spring 2026 五大作业与安全/RLHF 补充作业拆解与工程调试清单 |

## 本地构建

```bash
npm install
node build.mjs
```

生成产物位于 `docs/` 目录。

## 致谢与许可

原课程内容版权归 Stanford CS336（Percy Liang、Tatsunori Hashimoto 及课程团队）所有，本仓库仅作中文整理、推导展开与交互可视化呈现，采用 MIT 许可。
