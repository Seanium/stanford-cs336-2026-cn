在 Lecture 9 中，Chinchilla 定律给出了固定训练算力预算 $C = 6ND$ 下的经典最优解：$D \approx 20N$。然而，当真正把大语言模型投入工业级集群训练与大规模线上推理时，工程师很快会撞上四个现实壁垒：**推理侧算力反超训练侧**（迫使 $D/N$ 突破 $20\times$ 迈向 $100\times \sim 2000\times$）、**Cosine 退火导致的 $O(n^2)$ 扫描开销**、**优化器收益与超参随尺度漂移**，以及**宽网络下标准参数化（SP）的梯度爆炸/特征坍缩**。本精学指南将带你打通 L09–L11 的全栈缩放工程逻辑，完成推理感知过训练、$\mu$P 谱条件与坐标检查（Coordinate Check），以及前沿 MoE/优化器缩放的硬核推导。

## 一、全栈学习地图：L11 在训练与推理系统栈中的位置

```text
  [ L09: Chinchilla 理想最优 ] ──► 仅最小化训练算力 C_train = 6ND ──► 得出 D* ≈ 20 N*
               │
               ├──► 现实壁垒 1 (L10 推理带宽受限): 总部署吞吐 T_serve >> D
               │       └─► 必须缩小 N、加大 D ("推理感知过训练": D/N = 96x ~ 1875x)
               │
               ├──► 现实壁垒 2 (缩放实验算力爆炸): Cosine LR 不能早停 -> O(n^2) 重训
               │       └─► WSD / Multi-Step 分段调度 -> 降为线性 O(n) 成本
               │
               ├──► 现实壁垒 3 (超参跨尺度漂移): 小模型最优 LR 放到 10B 模型直接发散
               │       ├─► 路线 A (DeepSeek / Step Law): 经验拟合 LR(N,D) 与 BS(D) 幂律
               │       └─► 路线 B (MiniCPM / CerebrasGPT): μP 参数化实现零样本迁移
               │
               └──► 现实壁垒 4 (MoE 与新优化器): 收益随规模衰减 + 稀疏度与衰减陷阱
                       └─► Kimi K2 稀疏度律 (48x) + Muon 正交化 + 规避 delphi 发散
```

<div class="callout" markdown="1">
**核心工程洞察**：不要把 Chinchilla 的 $D = 20N$ 当作铁律——它只在“模型训完就丢掉、完全不计推理成本”的假设下成立。在现代大模型全生命周期里，**模型参数量 $N$ 决定了推理延迟与 KV/权重访存门槛，而训练 Token 数 $D$ 可以在不增加推理成本的前提下持续压低损失**。
</div>

---

## 二、推理感知过训练经济学（Inference-Optimal Over-Training）

### 2.1 全生命周期总成本建模

设训练一个稠密 Transformer 的总计算量为 $C_{\text{train}} \approx 6ND$。一旦模型上线部署，假设在其生命周期内共需服务生成/处理总计 $T_{\text{serve}}$ 个推理 Token（每个 Token 的推理前向计算量约为 $2N$，且 Decode 阶段受 HBM 显存带宽受限，实际单卡硬件成本与 $N$ 强正相关）。记单位训练 FLOP 与单位推理 FLOP 的折算成本系数分别为 $c_{\text{train}}$ 与 $c_{\text{infer}}$，则全生命周期总成本为：

$$C_{\text{total}}(N, D) = c_{\text{train}} \cdot 6 N D + c_{\text{infer}} \cdot 2 N T_{\text{serve}} = 2 N \left( 3 c_{\text{train}} D + c_{\text{infer}} T_{\text{serve}} \right)$$

同时，模型的预期损失必须达到目标服务质量阈值 $L_{\text{target}}$，即满足 Chinchilla 参数化损失约束：

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} = L_{\text{target}}$$

为求在给定目标损失 $L_{\text{target}}$ 下使总生命周期成本 $C_{\text{total}}$ 最小的最优配比 $(N^\star, D^\star)$，对 $L(N, D) = L_{\text{target}}$ 全微分得 $\frac{\mathrm{d}D}{\mathrm{d}N} = -\frac{\alpha A N^{-\alpha - 1}}{\beta B D^{-\beta - 1}}$。在最优点处总成本的一阶条件 $\frac{\partial C_{\text{total}}}{\partial N} + \frac{\partial C_{\text{total}}}{\partial D}\frac{\mathrm{d}D}{\mathrm{d}N} = 0$ 给出：

$$\left( 3 c_{\text{train}} D + c_{\text{infer}} T_{\text{serve}} \right) = 3 c_{\text{train}} N \cdot \frac{\alpha A N^{-\alpha - 1}}{\beta B D^{-\beta - 1}} \implies \frac{A N^{-\alpha}}{B D^{-\beta}} = \frac{\beta}{\alpha} \left( 1 + \frac{c_{\text{infer}} T_{\text{serve}}}{3 c_{\text{train}} D} \right)$$

由此立刻看出两条极端机制的物理含义：
1. **纯训练最优点（$T_{\text{serve}} = 0$）**：括号内退化为 $1$，即 Chinchilla 经典解：$\frac{A N^{-\alpha}}{B D^{-\beta}} = \frac{\beta}{\alpha}$（对应 $D^\star \approx 20 N^\star$）。
2. **高并发部署机制（$T_{\text{serve}} \gg 3D$）**：右侧多出放大项 $\frac{c_{\text{infer}} T_{\text{serve}}}{3 c_{\text{train}} D} \gg 1$，迫使 $A N^{-\alpha} \gg B D^{-\beta}$——也就是说，**为了用更小的 $N$ 来摊薄海量的 $T_{\text{serve}}$ 推理开销，我们必须宁愿让参数容量稍微欠配，也要把数据项 $B D^{-\beta}$ 压到极低，即大幅提高 $D/N$ 倍率！**

```text
  全生命周期算力 / 美元成本
    ▲
    │                                    /  总成本: C_train + C_infer(N, T_serve)
    │    \    Chinchilla 极小值          /
    │     \   (T_serve = 0, D/N=20x)   /
    │      \         *               /       当 T_serve 达 10^14~10^15 tokens 时：
    │       \       / \            /         大 N 模型推理成本急剧拉高右半支，
    │        \     /   \         /           最优谷底大幅左移至更小的 N 与更高的 D/N！
    │         \   /     \      /
    │          \ /   ●───\───/               ● 推理感知最优 (例: Llama-3 8B @ 15T -> 1875x)
    │           *         \/
    └─────────────────────────────────────────► 模型参数量 N (固定目标损失 L_target)
       小 N / 高 D/N (过训练)      大 N / 低 D/N
```

### 2.2 前沿模型的真实 $D/N$ 倍率图谱

在 Lecture 11 的案例中，这一趋势非常清晰：
- **Llama 3 8B（2024）**：尽管 Llama 3 的 IsoFLOP 曲线本身给出的算力最优比例约为 $39:1$（Slide 28），Meta 面向部署最终用 **15T Tokens** 训练 8B 模型，倍率高达 **$D/N = 1875\times$**；
- **MiniCPM（2024）**：联合拟合得出在高质量 Ultratext 语料上即便纯算力最优比也高达 **$D_{\text{opt}}/N_{\text{opt}} = 95.60\times$**（Slide 18）；
- **Hunyuan-Large（2024）**：针对 MoE 激活参数量做 IsoFLOP，最优数据-激活参数比为 **$96:1$**（Slide 27）。

<div data-widget="cs336-chinchilla"></div>

> **交互实验建议**：拖动上方 `cs336-chinchilla` 滑块，固定总训练预算 $C = 10^{23}$ FLOPs，将 $D/N$ 从 `20×`（Chinchilla 最优，约 `28.87B / 0.58T`）拉高到 `200×`（约 `9.13B / 1.83T`）：你会发现训练预测损失仅微增约 `+0.029`，但推理时的 **Decode 访存速度直接提升 $3.16\times$**！

---

## 三、数据受限缩放与低成本调度器（WSD / Multi-Step）

### 3.1 数据受限下的重复训练衰减（Muennighoff et al.）

当盲目把 $D/N$ 拉高到 $100\times \sim 2000\times$ 时，高质量独立语料（Unique Tokens $U$）往往不够用，不得不进行多轮重复（Epoch $R = D / U > 1$）。Muennighoff 等人（*Scaling Data-Constrained Language Models*）指出，重复 Token 带来的收益呈指数衰减，**有效等价数据量 $D'$** 为：

$$D' = U + U \cdot R_D^* \left(1 - \exp\left(-\frac{R - 1}{R_D^*}\right)\right)$$

其中衰减特征轮次约为 $R_D^* \approx 15$（近似结论：重复前 $4$ 轮收益几乎无损，超过 $4\sim 15$ 轮后边际信息量快速趋近饱和）。因此，无限提高 $D/N$ 的前提是拥有足够大的去重语料池 $U$（这正是 L13/L14 数据工程的核心价值）。

### 3.2 WSD 与 Multi-Step 如何把缩放成本从 $O(n^2)$ 降到 $O(n)$

![Slide 14：MiniCPM 提出 WSD 调度器实现线性成本 O(mC) 的缩放探索](/assets/slides/lec11/slide-14.jpg)

用传统 Cosine 退火调度采集 $k$ 个不同训练长度 $D_1 < D_2 < \dots < D_k$ 的损失点，必须从零独立跑 $k$ 次（总算力 $\propto \sum_{i=1}^k i = O(k^2)$）。MiniCPM（Slide 14–15）与 DeepSeek（Slide 22）分别采用 **WSD（Warmup-Stable-Decay）** 与 **Multi-Step（80%+10%+10%）** 破局：
- **共享主干**：全长跑完一次 Warmup + Stable 恒定高学习率阶段；
- **低成本分叉退火**：在 $D_1, D_2, \dots, D_k$ 的检查点分别拷贝分支，仅用占当前长度 **10%** 的算力执行快速 Decay 退火；
- **总成本**：主干 $O(D_k)$ 加上 $k$ 条 $10\%$ 分支 $\approx O(D_k + 0.1 \sum D_i)$，严格降至线性规模 $O(n)$！

---

## 四、工业界超参缩放与 MoE / 优化器实战规律

### 4.1 两条技术路线：经验外推（DeepSeek / Step Law） vs. 参数化不变性（$\mu$P）

| 维度 | 经验外推路线（DeepSeek / Step Law） | 尺度不变路线（MiniCPM / CerebrasGPT $\mu$P） |
| :--- | :--- | :--- |
| **核心假设** | 允许最优 LR / Batch 随 $(N, D)$ 漂移，在小尺度网格拟合幂律后外推 | 重新参数化初始化与各层学习率，强制最优 Base LR 跨宽度恒定 |
| **核心公式** | DeepSeek：$\eta_{\text{opt}} = 0.3118 C^{-0.1250},\; B_{\text{opt}} = 0.2920 C^{0.3271}$<br>Step Law：$\eta_{\text{opt}} = 1.79 N^{-0.713} D^{0.307},\; B_{\text{opt}} = 0.58 D^{0.571}$ | 隐层矩阵 $\sigma \propto 1/\sqrt{M}$、Adam LR $\propto 1/M$<br>输出头 $\sigma \propto 1/M$（方差 $1/M^2$）、logits 乘子 $\propto 1/M$ |
| **优点** | 无需魔改模型源码与归一化层，天然兼容常规 AdamW + Weight Decay | 小模型调一次 LR 即可零样本迁移至百亿模型，显著压低缩放波动方差 |
| **风险与脆弱点** | LR-vs-$D$ 拟合受调度器影响大（WSD 下易失效）；错误组合易发散（如 `delphi`） | RMSNorm 可学习增益、Lion 优化器、强解耦 Weight Decay (0.1) 会破坏迁移 |

### 4.2 MoE 稀疏度缩放与优化器尺度陷阱

1. **MoE 稀疏度缩放律（Kimi K2, Slide 26）**：定义稀疏度 $S = E_{\text{total}} / E_{\text{active}}$。在固定激活参数量（相同前向 FLOPs）下，提高稀疏度能稳定压低损失——达到验证损失 `1.5` 时，稀疏度 `48`（384 选 8）比稀疏度 `8` 节省了 **$1.69\times$ FLOPs**。但稀疏度并非越大越好，最终受制于 All-to-All 专家通信开销与显存容量上限。
2. **矩阵优化器（Muon）的真实机理与尺度衰减（Slide 38–43）**：
   - **Muon 算法**：对二维权重矩阵的动量缓冲 $B_t = \mu B_{t-1} + G_t$ 执行 5 步 Newton-Schulz 迭代近似正交化：$B_t = U S V^\top \to U V^\top$，强制所有非零奇异方向以同等步长更新，相当于天然的谱范数归一化更新（与 $\mu$P 谱条件哲学一脉相承）。
   - **尺度陷阱（Wen et al.）**：评估优化器必须警惕两大混淆变量——① **调参偏差**（`Lion` 最优 `wd ≈ 0.6` 而 `AdamW` 为 `0.1`；`AdamW` 调高 LR 直接提速 $2\times$）；② **规模衰减**（`Muon`/`SOAP` 在 `130M` 上相对 `AdamW` 提速 **$1.4\times$**，但放大到 `1.2B` 时加速比萎缩至 **$1.1\times$**）。

![Slide 41：Delphi 博客案例 — 小尺度平滑缩放律在 1e23 FLOPs 突然发散](/assets/slides/lec11/slide-41.jpg)

---

## 五、$\mu$P 核心推导：谱条件、特征学习极限与坐标检查

为什么标准参数化（SP）下模型变宽时，学习率一不小心就会像 Slide 57 Table 3 那样在宽 `2048` 时直接爆炸到 Loss `7.247`？下面我们严格推导 Yang, Simon & Bernstein《*A Spectral Condition for Feature Learning*》（Slides 46–51）给出的第一性原理。

### 5.1 两条基本公理与矢量范数标尺

设第 $l$ 层隐藏状态 $h_l \in \mathbb{R}^{n_l}$，连接权重 $W_l \in \mathbb{R}^{n_l \times n_{l-1}}$。为了在宽度 $n_l \to \infty$ 时既不发生数值溢出，也不退化为无特征学习的“懒惰核方法（NTK 极限）”，$\mu$P 要求每个激活坐标的典型大小与单步变化量均与宽度无关：

- **公理 A1（初始化稳定性）**：$(h_l)_i = \Theta(1) \iff \|h_l\|_2 = \Theta(\sqrt{n_l})$。
- **公理 A2（最大特征学习）**：$(\Delta h_l)_i = \Theta(1) \iff \|\Delta h_l\|_2 = \Theta(\sqrt{n_l})$。

### 5.2 步步推导：从随机矩阵谱范数到 $\mu$P 初始化与学习率

**第一步：推导初始化标准差 $\sigma_l$（满足 A1）**

在深层线性模型 $h_l = W_l h_{l-1}$ 中，若初始化 $W_l \sim \mathcal{N}(0, \sigma_l^2 I_{n_l \times n_{l-1}})$，由随机矩阵理论，其最大奇异值（谱范数）以高概率收敛至：

$$\|W_l\|_* \to \sigma_l \left( \sqrt{n_{l-1}} + \sqrt{n_l} \right)$$

为保证最坏情况下 $\|h_l\|_2 \le \|W_l\|_* \|h_{l-1}\|_2 = \Theta(\sqrt{n_l})$，需要 $\|W_l\|_* = \Theta\left(\frac{\sqrt{n_l}}{\sqrt{n_{l-1}}}\right)$。令两者相等即得：

$$\sigma_l = \frac{\sqrt{n_l}}{\sqrt{n_{l-1}}\left(\sqrt{n_l} + \sqrt{n_{l-1}}\right)} = \Theta\left(\frac{1}{\sqrt{n_{l-1}}} \min\left(1, \sqrt{\frac{n_l}{n_{l-1}}}\right)\right)$$

验证三个典型层位（记隐藏宽度 $n$，词表大小 $V = \Theta(1)$）：
- **输入 Embedding 层**（$n_{l-1} = 1$（one-hot 向量模长 1），$n_l = n$）：$\min(1, \sqrt{n}) = 1 \implies \sigma_E = \Theta(1)$（方差 $1$）。
- **隐藏层**（$n_{l-1} = n_l = n$）：$\min(1, 1) = 1 \implies \sigma_{\text{hid}} = \Theta(1/\sqrt{n})$（方差 $1/n$）。
- **读出层 `lm_head`**（$n_{l-1} = n, n_l = V = \Theta(1)$）：$\min(1, 1/\sqrt{n}) = 1/\sqrt{n} \implies \sigma_{\text{out}} = \Theta(1/n)$（**方差 $1/n^2$**，等效于标准 $1/\sqrt{n}$ 初始化后再乘以 $1/\sqrt{n}$ 乘子，或与 $1/n$ 乘子配套）。

**第二步：推导单步更新谱范数 $\|\Delta W_l\|_*$（满足 A2）**

一次梯度步后，激活变化量展开为：

$$\Delta h_l = \underbrace{W_l \Delta h_{l-1}}_{\text{前层特征传播}} + \underbrace{\Delta W_l h_{l-1}}_{\text{本层权重更新主导项}} + \underbrace{\Delta W_l \Delta h_{l-1}}_{\text{高阶交叉项}}$$

1. 由归纳假设 $\|\Delta h_{l-1}\|_2 = \Theta(\sqrt{n_{l-1}})$ 及 A1 中 $\|W_l\|_* = \Theta(\sqrt{n_l / n_{l-1}})$，第一项天然为 $\Theta(\sqrt{n_l})$；
2. 对第二项，由最坏方向对齐要求 $\|\Delta W_l h_{l-1}\|_2 = \|\Delta W_l\|_* \|h_{l-1}\|_2 = \Theta(\sqrt{n_l})$，结合 $\|h_{l-1}\|_2 = \Theta(\sqrt{n_{l-1}})$，必须精确满足：

$$\|\Delta W_l\|_* = \Theta\left(\sqrt{\frac{n_l}{n_{l-1}}}\right)$$

**第三步：导出 SGD 与 Adam 的逐层学习率 $\eta_l$**

假设单步损失下降 $\Delta \ell = \Theta(1)$，且损失与更新量的内积满足：

$$\Delta \ell \approx \Theta\left(\langle \Delta W_l, \nabla_{W_l}\ell \rangle\right) = \Theta\left(\|\Delta W_l\|_* \|\nabla_{W_l}\ell\|_*\right) = \Theta(1) \implies \|\nabla_{W_l}\ell\|_* = \Theta\left(\sqrt{\frac{n_{l-1}}{n_l}}\right)$$

- **对 SGD**：$\Delta W_l = -\eta_l \nabla_{W_l}\ell$，故 $\eta_l = \frac{\|\Delta W_l\|_*}{\|\nabla_{W_l}\ell\|_*} = \Theta\left(\frac{n_l}{n_{l-1}}\right)$。
- **对 Adam**：二阶矩归一化后，梯度张量每个元素近似变为 $\pm 1$ 的符号尺度（因为梯度的主导方向来自前向激活与反向梯度的外积 $\text{sign}(\nabla_{h_l}\ell)\text{sign}(h_{l-1})^\top$），因此 $\Delta W_l$ 的秩-1 主导成分谱范数约为：

$$\|\Delta W_l\|_* = \Theta\left(\eta_l \sqrt{n_l n_{l-1}}\right)$$

令其等于条件 A2 的目标 $\Theta(\sqrt{n_l / n_{l-1}})$，两边消去 $\sqrt{n_l}$ 立刻得到 **Adam 的 $\mu$P 学习率铁律**：

$$\eta_l = \Theta\left(\frac{1}{n_{l-1}}\right)$$

### 5.3 为什么标准参数化（SP）在 $n \to \infty$ 时必然崩坏？

以最常用的 **AdamW** 为例，对比 SP 与 $\mu$P 在宽度 $n \to \infty$ 下的物理后果：
1. **如果 SP 沿用全局固定学习率 $\eta = \Theta(1)$**：在隐藏层中，Adam 使每个权重分量更新幅度为 $|\Delta W_{ij}| = \Theta(1)$；当与 $n$ 维激活 $h_{l-1}$（每分量 $\Theta(1)$）相乘且更新方向与 $h_{l-1}$ 相关时，单个输出神经元收到的增量是 $n$ 个同号量之和，即 $(\Delta h_l)_i = \Theta(n) \to \infty$！激活值在短短几步内直接数值爆炸（这正是 Slide 57 Table 3 中宽度 2048 在 LR=$2^{-6}$ 时损失骤升到 `7.247` 的根本原因）。
2. **如果 SP 为了防止爆炸而把全局统一学习率硬降为 $\eta = \Theta(1/n)$**：隐藏层确实不爆炸了，但**输入 Embedding 层（$n_{l-1} = 1$）的学习率也被强行砍成了 $1/n \to 0$**！结果是词嵌入几乎停止更新，或者读出层停止学习，模型彻底丧失特征学习能力（Feature Learning Collapse）。

### 5.4 Transformer 逐层宽度缩放对照表（SP vs. $\mu$P）

以基础宽度 $d_{\text{base}}$ 放大 $r = M / d_{\text{base}}$ 倍为例，下表完整汇总了 Transformer 各组件在 **SP**、**$\mu$P (SGD)** 与 **$\mu$P (AdamW)** 下的缩放法则（结合 Slide 44、50、51）：

```text
+-----------------------+-------------------+---------------------+---------------------+-------------------+
| 参数张量 / 模块       | SP (AdamW)        | μP (SGD)            | μP (AdamW)          | 前向乘子 / 尺度   |
| (宽度放大 r = M/P)    | Init Var | LR     | Init Var | LR       | Init Var | LR       | Multiplier / Scale|
+-----------------------+----------+--------+----------+----------+----------+----------+-------------------+
| Embedding (W^E)       | 1        | η      | 1        | η·r      | 1        | η        | τ_emb (常数)      |
| Attn Q/K/V (W^AQ/K/V) | 1/M      | η      | 1/M      | η        | 1/M      | η / r    | 1                 |
| Attn Score Scale      | 1/√d_head         | 1/d_head            | 1/d_head            | 关键: 1/D 替代 1/√D|
| Attn Out (W^AO)       | 1/M      | η      | 1/M      | η        | 1/M      | η / r    | 1                 |
| MLP Up/Down (W^FI/FO) | 1/M      | η      | 1/M      | η        | 1/M      | η / r    | 1                 |
| Readout (lm_head W^U) | 1/M      | η      | 1/M^2    | η / r    | 1/M^2    | η / r    | 或 Init 1/M + 1/r |
+-----------------------+----------+--------+----------+----------+----------+----------+-------------------+
```

> **Coordinate Check（坐标检查）实战方法**：在写完 $\mu$P 代码后，依次实例化宽度 $M \in \{128, 256, 512, 1024\}$ 的模型，用同一个基础学习率跑前 $5\sim 10$ 步，打印每一层（Embedding、Attention QKV、Attention Logits、MLP、LM Head Logits）的激活绝对均值 `mean(abs(h))` 与单步增量 `mean(abs(Δh))`。如果**所有宽度的曲线完全重叠在一条水平线附近（$\Theta(1)$）**，说明 $\mu$P 坐标检查通过；若曲线随宽度向上发散（$\propto \sqrt{M}$ 或 $\propto M$）或向下坍缩（$\propto 1/M$），则必有某一层的学习率、初始化方差或 Attention `1/d` 缩放写错！

### 5.5 现代架构中的三大 $\mu$P 陷阱（Lingle 2024 实证）

![Slide 54：RMSNorm 可学习增益破坏 μP 跨宽度迁移](/assets/slides/lec11/slide-54.jpg)

1. **RMSNorm 可学习增益（Learnable Gains）**：尽管 RMSNorm 前后向量幅度都是 $\Theta(1)$，但给一维 `gamma` 赋予 $\Theta(1)$ 学习率仍导致最优 LR 跨宽度漂移（Slide 54）。**解法**：在 $\mu$P 模型中直接关闭 RMSNorm 的可学习增益（无损甚至微涨精度）。
2. **Lion 等纯符号优化器**：`sign(c_t)` 破坏了 Adam 与 SGD 的外积/二阶矩对齐条件，需专门推导符号优化器的谱条件缩放。
3. **强解耦权重衰减（Decoupled Weight Decay, Slide 56）**：标准 `AdamW` 执行 $\theta_t \leftarrow (1 - \eta_t \lambda)\theta_{t-1} - \dots$。当隐藏层学习率 $\eta_t$ 按 $1/r$ 缩小时，若权重衰减系数 $\lambda$ 维持 `0.1` 不变，真实衰减率 $\eta_t \lambda$ 就莫名缩水了 $r$ 倍！**工程修正**：使用“解耦但与 $\eta_t$ 无关的独立权重衰减率”（或按 $\lambda_{\text{hid}} \leftarrow r \cdot \lambda_{\text{base}}$ 补偿），使各尺度下参数半衰期保持一致。

---

## 六、工程警示与案例闭环：`delphi` 发散 vs. Stanford Marin 预注册缩放工作流

![Slide 57：SP 模型在 2048 宽度发散 vs μP 从 2M 到 10B 稳定迁移](/assets/slides/lec11/slide-57.jpg)

在工业实践中，为什么有的团队拟合出了漂亮的缩放曲线却依然在百亿集群上炸掉（如 Slide 41 的 **`delphi` 崩溃事件**：$3\times 10^{20}$ 前完美拟合，$10^{23}$ FLOPs 训练发散），而像 DeepSeek、MiniCPM 以及斯坦福开源基座项目 **Marin（Marin 8B / 32B Retrospective）** 能成功完成损失预测与大模型训练？

<div class="callout" markdown="1">
**Marin 预注册缩放（Preregistered Scaling）工作流核心纪律**：
1. **严格对齐小大尺度配方**：小尺度扫描时禁止随意混用未验证的近似技巧（例如 `delphi` 中将新变体 `Cautious AdamC` 与未经充分大尺度验证的 $\sqrt{\text{BS}}$ 学习率缩放强行耦合）；
2. **先做 Coordinate Check 再做 IsoFLOP**：确保激活尺度、Attention Logits（使用 `1/d` 或 QK-Norm 抑制注意力熵坍缩）与梯度范数在不同宽度下完全平稳；
3. **用 WSD / Multi-Step 降低采样噪声**：在多个算力锚点先预注册预测最终验证集损失（或 BPB）与置信区间，在正式跑满 $10^{23}+$ FLOPs 前，在中期检查点对照预注册曲线实时审计是否出现 $0.8\% \sim 2.5\%$ 的异常偏离，一旦偏离立即停机排查。
</div>

---

## 七、深度推导与自测思考题

{% details 思考题 1：推导推理感知过训练的最优 $D/N$ 与 Llama-3 8B 经济账 %}
假设某模型的 Chinchilla 损失公式为 $L(N, D) = 1.69 + 406.4 N^{-0.34} + 410.7 D^{-0.28}$。在单次训练阶段，固定训练算力为 $C_{\text{train}} = 6ND = 10^{23}\text{ FLOPs}$。
1. 请计算纯算力最优（$D/N = 20$）时的 $N^\star$、$D^\star$ 与预测损失 $L^\star$。
2. 若为了上线推理吞吐而将模型缩小至 $N = 8\text{B}$，并保持总训练算力 $C_{\text{train}} = 10^{23}$ 不变，此时 $D$、$D/N$ 以及损失增量 $\Delta L$ 分别是多少？
3. 若该 8B 模型预期在生命周期内共推理服务 $T_{\text{serve}} = 50\text{T}$ Tokens（假设单 FLOP 训练与推理折算成本相近 $c_{\text{train}} = c_{\text{infer}}$），对比原 $N^\star$ 模型与过训练 8B 模型的总计算量 $C_{\text{total}} = 6ND + 2 N T_{\text{serve}}$！

**完整解答：**
1. **纯算力最优（$D/N = 20$）**：
   $$6 N^\star (20 N^\star) = 120 (N^\star)^2 = 10^{23} \implies N^\star = \sqrt{\frac{10^{23}}{120}} \approx 2.887 \times 10^{10} \approx 28.87\text{ B}$$
   $$D^\star = 20 N^\star \approx 5.774 \times 10^{11} \approx 0.577\text{ T tokens}$$
   代入损失公式：
   $$L^\star = 1.69 + \frac{406.4}{(2.887\times 10^{10})^{0.34}} + \frac{410.7}{(5.774\times 10^{11})^{0.28}} \approx 1.69 + 0.1128 + 0.2116 = 2.0144$$
2. **固定训练算力下缩小至 $N = 8\text{B}$**：
   $$D = \frac{10^{23}}{6 \times 8 \times 10^9} \approx 2.083 \times 10^{12} \approx 2.083\text{ T tokens}, \qquad \frac{D}{N} = \frac{2083}{8} \approx 260.4\times$$
   代入损失公式：
   $$L = 1.69 + \frac{406.4}{(8\times 10^9)^{0.34}} + \frac{410.7}{(2.083\times 10^{12})^{0.28}} \approx 1.69 + 0.1743 + 0.1476 = 2.0119$$
   （有趣的是，在此拟合参数下 $D/N \approx 260\times$ 甚至比机械套用 $20\times$ 损失更低，这与 MiniCPM 发现现代模型最优 $D/N$ 显著高于 $20\times$ 的结论高度一致——在 `cs336-chinchilla` 交互滑块中我们也可以直观看到 `20×` 与更高倍率间的平缓谷底特性！）
3. **全生命周期总算力对比（$T_{\text{serve}} = 50\text{T}$）**：
   - $28.87\text{B}$ 模型：$C_{\text{total}} = 10^{23} + 2 \times (2.887\times 10^{10}) \times (5 \times 10^{13}) = 10^{23} + 2.887 \times 10^{24} = 2.987 \times 10^{24}\text{ FLOPs}$；
   - $8\text{B}$ 过训练模型：$C_{\text{total}} = 10^{23} + 2 \times (8\times 10^9) \times (5 \times 10^{13}) = 10^{23} + 0.800 \times 10^{24} = 0.900 \times 10^{24}\text{ FLOPs}$。
   过训练 $8\text{B}$ 不仅模型质量不降反升，全生命周期总计算量更是直接暴降 **$3.32\times$**！
{% enddetails %}

{% details 思考题 2：为什么 $\mu$P 要求 Attention 打分缩放 $\tau^{-1} = 1/d_{\text{head}}$ 而不是 $1/\sqrt{d_{\text{head}}}$？ %}
**问题背景**：在标准 Transformer 中，注意力打分为 $\frac{q^\top k}{\sqrt{d_{\text{head}}}}$，因为假设 $q_i, k_i$ 独立且均值为 0、方差为 1 时，$q^\top k = \sum_{i=1}^{d_{\text{head}}} q_i k_i$ 的标准差为 $\sqrt{d_{\text{head}}}$。为什么 Lingle (2024) 在 Slide 51 强调 $\mu$P 必须使用 $1/d_{\text{head}}$？

**完整解答：**
1. 在初始化时刻，$q$ 与 $k$ 来自不同的线性投影矩阵 $W^Q, W^K$，彼此近似独立，因此 $q^\top k$ 的随机波动幅度为 $\Theta(\sqrt{d_{\text{head}}})$；
2. **然而在训练开始之后（特征学习阶段，Condition A2）**：根据 $\mu$P 公理 A2，经过多步梯度更新后，$q$ 与 $k$ 不再独立！模型学到了语义相关性（例如 Query 与对应 Key 发生向量对齐），使得 $d_{\text{head}}$ 个分量变成**高度正相关（同向叠加）**；
3. 当 $q$ 与 $k$ 发生对齐时，$q^\top k = \sum_{i=1}^{d_{\text{head}}} q_i k_i = \Theta(d_{\text{head}})$ 而非 $\Theta(\sqrt{d_{\text{head}}})$！
4. 如果仍用 $1/\sqrt{d_{\text{head}}}$ 缩放，随着头维度 $d_{\text{head}}$ 增大，Attention Logits 将按 $\Theta(\sqrt{d_{\text{head}}})$ 增长，引发 Softmax 饱和（注意力熵坍缩与梯度消失）；唯有改用 **$1/d_{\text{head}}$**，才能保证在任意训练步后注意力 Logits 始终稳定在 $\Theta(1)$ 区间，完美符合 $\mu$P 的最大更新特征学习条件！
{% enddetails %}

{% details 思考题 3：诊断一个“$\mu$P 迁移失败”的真实 Bug %}
某工程师在将 128 宽度的 Transformer 按 $\mu$P 规则放大 16 倍至宽度 2048 时，严格按表设定了：
- 隐层与投影矩阵初始化方差 $\sigma^2 = 1/M$，AdamW 学习率 $\eta = \eta_{\text{base}} / r$；
- Embedding 初始化方差 $1$，学习率 $\eta_{\text{base}}$；
- 输出头 `lm_head` 初始化方差 $1/M^2$，学习率 $\eta_{\text{base}} / r$；
- Attention 缩放因子改为了 $1/d_{\text{head}}$，且移除了所有 RMSNorm 的可学习增益。

但他在宽度 2048 上运行时发现：最优 Base LR 依然往左偏移了，且在 Base LR 处验证损失明显劣于预期。请指出他代码里**最有可能遗漏的两个参数配置细节**。

**完整解答：**
对照 Slides 51–56 的实战踩坑清单，最可能遗漏的两处 Bug 为：
1. **全局 Weight Decay 未解耦于逐层学习率（Slide 56）**：他在 `torch.optim.AdamW(..., weight_decay=0.1)` 中直接传了统一的 `0.1`。由于隐藏层使用了缩小的学习率 $\eta_{\text{base}} / 16$，而 `AdamW` 的衰减项是 $-\eta_l \lambda \theta$，导致宽度 2048 的隐藏层有效权重衰减率被削弱了 **16 倍**（仅剩等效 `0.00625`），而 Embedding 层依然保持 `0.1`，彻底破坏了正则化的尺度一致性！修复方案是改用**独立权重衰减（Independent Weight Decay）**，或将隐藏层参数组的 `weight_decay` 乘以放大倍率 $r = 16$。
2. **输出层（或 Embedding）缺少基准幅度的常数校准乘子 / 偏置项与 Epsilon（Slide 08 & 44）**：如果初始化直接用 $1/M^2$ 方差而未配合 `scale_emb` / `lm_head` 缩放校准（或未从 $d_{\text{base}}$ 相对比例 $r = M / d_{\text{base}}$ 出发，把 `1/M` 绝对值直接硬编码取代了基准模型 $M_0=128$ 的超参），在基线宽度处本身就处于欠缩放状态；此外，若 AdamW 的数值稳定项 $\epsilon$ 没有随梯度的尺度相应调小（当梯度的绝对幅度随 $1/M$ 缩小时，过大的固定 $\epsilon = 10^{-8}$ 会阻尼掉有效归一化），同样会破坏跨宽度迁移！
{% enddetails %}
