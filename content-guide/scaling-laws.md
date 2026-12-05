---
title: "L9 & L11：Scaling Laws、IsoFLOP 与超参迁移"
---

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">1. 幂律本质与数据边界</div>
    <p>为什么交叉熵损失在双对数坐标下呈直线？从参数均值估计（$1/n$）到非参数流形维度（$n^{-1/d}$），再到有限数据多轮重复的指数饱和 $D'$。</p>
  </div>
  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">2. Chinchilla 推导与过训练</div>
    <p>完整拉格朗日推导 $N^*(C), D^*(C)$、IsoFLOP 二次谷底与推理成本摊销方程；交互调节 $D/N$ 观察训练损失与 Decode 加速的定量权衡。</p>
  </div>
  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">3. 现代缩放配方与 Muon</div>
    <p>MiniCPM（$\mu$P + WSD 打破 $O(n^2)$ 拟合开销）vs DeepSeek（实证幂律 + 非嵌入 IsoFLOP），以及矩阵正交化优化器 Muon。</p>
  </div>
  <div markdown="1" class="guide-card accent-red">
    <div class="guide-card-title">4. $\mu$P 谱推导与 A3 避坑</div>
    <p>从条件 A1/A2 逐步导出 SGD 与 Adam 的宽度缩放律，厘清 RMSNorm gain 与强权重衰减失效边界，直连 Assignment 3 实战。</p>
  </div>
</div>

---

## 一、为什么误差服从幂律？数据缩放与瓶颈机制

大语言模型训练的核心经济矛盾在于：**单次旗舰运行的算力成本高到无法试错，但系统超参空间（参数量 $N$、数据量 $D$、深度/宽度、批次大小 $B$、学习率 $\eta$）又极其庞大。** Scaling Laws 的核心工作方式，是在低算力小模型上拟合跨数量级稳定的解析规律，将昂贵的“盲目网格搜索”转化为精确的“外推规划”。

<div markdown="1" class="intuition-box">
<div class="box-label">核心直觉 · 为什么双对数图是直线，且斜率远小于 1？</div>

误差随样本量 $n$ 单调递减是常识，但呈现**双对数线性（无尺度幂律 $n^{-\alpha}$）**源于统计估计方差与逼近误差的多项式衰减率：

- **有限维参数估计（如估计高斯均值 $\hat{\mu} = \frac{1}{n}\sum x_i$）**：均方误差 $\mathbb{E}[(\hat{\mu}-\mu)^2] = \sigma^2 / n$，取对数得 $\log(\text{Error}) = -\log n + 2\log\sigma$，斜率固定为 **$-1$**。
- **高维非参数逼近（神经网络）**：在 $[0,1]^d$ 上用局部网格估计光滑函数 $f(x)$ 时，平衡每格样本方差与格宽偏置给出 $\text{Error} = \Theta(n^{-c/d})$，双对数斜率变为 **$-c/d$**。
- **内在维度假说（Bahri et al. 2021）**：自然语言分布在极高内在维度的语义流形上，因此神经语言模型的经验幂律指数仅在 $\alpha \approx 0.07\text{–}0.35$，远平缓于经典统计模型的 $1$。

</div>

### 数据受限与尺度自适应筛选

基础幂律假设每次采样都获得全新无重复样本。但在有限唯一语料 $U_D$ 下重复训练 $R_D = D/U_D - 1$ 轮额外 epoch 时（Muennighoff et al. 2023），有效数据量 $D'$ 按指数趋于饱和：

$$
D' = U_D + U_D R_D^* \left(1 - e^{-R_D / R_D^*}\right), \qquad R_D^* \approx 15
$$

- **低重复区（$\le 4$ epochs）**：$1 - e^{-R_D/R_D^*} \approx R_D / R_D^*$，此时 $D' \approx D$，重复高质量数据的损失与新鲜 Token 几乎一致。
- **高重复区（$R_D \gg 15$）**：$D'$ 触及上限 $U_D(1 + R_D^*)$，继续增加重复轮次无法有效降低损失。结合 Hashimoto (2021)“数据分布质量主要决定截距、不改变斜率”的结论，**最优数据过滤阈值必须随算力自适应放宽**：小算力优先极严过滤吃截距红利，大算力必须扩大 $U_D$ 避免触发重复饱和。

### 临界批次大小与下游“涌现”陷阱

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>临界批次大小 $B_{\text{crit}}$（时间 vs 算力）</h4>

达到固定目标损失 $L$ 所需的更新步数 $S$ 与样本总数 $E = BS$ 满足双曲线权衡：

$$
S(B) = S_{\min}\left(1 + \frac{B_{\text{crit}}}{B}\right), \qquad E(B) = E_{\min}\left(1 + \frac{B}{B_{\text{crit}}}\right)
$$

其中 $B_{\text{crit}} = E_{\min}/S_{\min} \approx \operatorname{tr}(\Sigma)/\|G\|_2^2$ 为梯度噪声尺度，且随目标损失降低呈多项式增长：$B_{\text{crit}}(L) = B_* L^{-1/\alpha_B}$（$\alpha_B \approx 0.21$）。

  </div>
  <div markdown="1" class="compare-card">
    <h4>下游涌现（Emergence）vs 连续代理指标</h4>

交叉熵损失随算力平滑衰减，但下游任务在 Exact Match / 准确率等**不连续指标**上常在特定算力阈值附近突然跃升（Wei et al. 2022）。

Schaeffer et al. (2023) 指出，若改用正确选项的负对数似然（NLL）或 Brier Score 等连续指标，能力提升仍是平滑的；LLaMA 3 据此采用“算力 $\to$ 选项 NLL $\to$ Sigmoid 准确率”两阶段预测下游分数。

  </div>
</div>

![Wei et al. (2022) 下游任务涌现曲线：在离散指标（Accuracy / Exact Match / BLEU）下，多个模型家族跨越约 10^22–10^23 FLOPs 后呈现急剧拐点；理解其与连续对数似然的关系是预测大模型下游能力的关键。](/assets/images/wei-emergence-plot.png)

---

## 二、Chinchilla IsoFLOP 最优分配与推理过训练的完整数学推导

固定预训练总计算量 $C \approx 6ND$，究竟应把新增算力更多分配给模型参数量 $N$ 还是训练 Token 数 $D$？下面我们给出 Chinchilla 缩放定律的**三段完整解析推导**：（1）拉格朗日乘数法求解计算最优点；（2）IsoFLOP 曲线为何在 $\log N$ 空间呈 U 型二次抛物线；（3）纳入部署推理成本后的过训练最优条件。

### 推导 1：拉格朗日乘数法求解 $N^*(C)$ 与 $D^*(C)$

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · 从 $L(N, D)$ 与 $C = 6ND$ 导出 Chinchilla 幂律指数</div>

**优化问题**：在固定训练 FLOPs 预算 $C = 6ND$（即 $ND = C/6$）的约束下，最小化 Chinchilla 参数化损失：

$$
\min_{N, D > 0} \; L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} \qquad \text{s.t.} \quad 6ND = C
$$

<span class="step-badge">Step 1</span> **构造拉格朗日函数**（引入乘子 $\lambda$）：

$$
\mathcal{L}(N, D, \lambda) = E + A N^{-\alpha} + B D^{-\beta} + \lambda \left(6ND - C\right)
$$

<span class="step-badge">Step 2</span> **对 $N$ 与 $D$ 求一阶偏导并置零**：

$$
\frac{\partial \mathcal{L}}{\partial N} = -\alpha A N^{-\alpha - 1} + 6\lambda D = 0 \implies 6\lambda ND = \alpha A N^{-\alpha}
$$

$$
\frac{\partial \mathcal{L}}{\partial D} = -\beta B D^{-\beta - 1} + 6\lambda N = 0 \implies 6\lambda ND = \beta B D^{-\beta}
$$

<span class="step-badge">Step 3</span> **消去 $\lambda$ 得到核心平衡条件**：

两个等式左端均为 $6\lambda ND = \lambda C$，因此计算最优点必然满足**模型容量误差与数据有限误差的加权平衡**：

$$
\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}
$$

<span class="step-badge">Step 4</span> **联立约束 $D^* = \frac{C}{6N^*}$ 显式求解 $N^*(C)$ 与 $D^*(C)$**：

将 $D^* = (C/6)(N^*)^{-1}$ 代入平衡条件：

$$
\alpha A (N^*)^{-\alpha} = \beta B \left(\frac{C}{6}\right)^{-\beta} (N^*)^{\beta} \implies (N^*)^{\alpha + \beta} = \frac{\alpha A}{\beta B} \left(\frac{C}{6}\right)^{\beta}
$$

两边同时取 $\frac{1}{\alpha+\beta}$ 次幂，得到精确闭式解：

$$
N^*(C) = G \left(\frac{C}{6}\right)^a, \qquad D^*(C) = G^{-1} \left(\frac{C}{6}\right)^b
$$

其中指数与前置常数完全由 $(\alpha, \beta, A, B)$ 决定：

$$
a = \frac{\beta}{\alpha + \beta}, \qquad b = \frac{\alpha}{\alpha + \beta}, \qquad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}
$$

<span class="step-badge">Step 5</span> **检查最优 Token-to-Parameter 比与数值核验**：

由闭式解立刻得出最优数据-参数比随总算力的变化规律：

$$
\frac{D^*(C)}{N^*(C)} = G^{-2} \left(\frac{C}{6}\right)^{\frac{\alpha - \beta}{\alpha + \beta}}
$$

- 当且仅当 $\alpha = \beta$ 时，$a = b = 0.5$，此时 $D^*/N^* = G^{-2}$ 是一个**与算力尺度无关的常数**！
- 代入 Besiroglu et al. (2024) 修正后的 Chinchilla Approach 3 拟合值（$E=1.8172,\; A=482.01,\; B=2085.43,\; \alpha=0.3478,\; \beta=0.3658$）：

$$
a = \frac{0.3658}{0.3478 + 0.3658} \approx 0.513, \qquad b = \frac{0.3478}{0.3478 + 0.3658} \approx 0.487
$$

这与 Chinchilla Approach 1（$a=0.50, b=0.50$）及 Approach 2（$a=0.49, b=0.51$）完美一致，并在 $C \sim 10^{22}\text{–}10^{24}$ FLOPs 区间稳定给出约 **$D^*/N^* \approx 20$ tokens/param**。

</div>

### 推导 2：为什么 IsoFLOP 曲线在 $\log N$ 坐标下呈 U 型抛物线？

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · IsoFLOP 剖面的局部二次展开与过训练宽容度</div>

固定算力预算 $C$，令对数参数量 $u = \ln N$（则 $N = e^u$，$D = \frac{C}{6} e^{-u}$）。损失函数变为单变量函数：

$$
f(u) \equiv L\left(e^u, \frac{C}{6}e^{-u}\right) = E + A e^{-\alpha u} + B\left(\frac{C}{6}\right)^{-\beta} e^{\beta u}
$$

计算一阶与二阶导数：

$$
f'(u) = -\alpha A e^{-\alpha u} + \beta B\left(\frac{C}{6}\right)^{-\beta} e^{\beta u}
$$

$$
f''(u) = \alpha^2 A e^{-\alpha u} + \beta^2 B\left(\frac{C}{6}\right)^{-\beta} e^{\beta u} > 0
$$

由于 $f''(u)$ 处处严格大于零，$f(u)$ 关于 $u = \ln N$ 是**严格凸函数**。在唯一极小值点 $u^* = \ln N^*(C)$ 处有 $f'(u^*) = 0$，即 $\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta} \equiv \kappa$，代入二阶导数得谷底曲率：

$$
f''(u^*) = \alpha \kappa + \beta \kappa = (\alpha + \beta)\kappa = \alpha\beta \left(\frac{A}{(N^*)^\alpha} + \frac{B}{(D^*)^\beta}\right) = \alpha\beta \left(L^* - E\right)
$$

在 $u^*$ 附近作二阶泰勒展开：

$$
L(N) \approx L^* + \frac{1}{2} \alpha\beta (L^* - E) \left(\ln \frac{N}{N^*}\right)^2
$$

**直接工程洞见**：
1. 这严格证明了 Chinchilla Approach 2 在每条 IsoFLOP 曲线上关于 $\log N$ 拟合二次抛物线 $L(u) = c_2 u^2 + c_1 u + c_0$ 并取谷底 $u^* = -c_1 / (2c_2)$ 的数学合理性。
2. 由于 $\alpha\beta \approx 0.35 \times 0.37 \approx 0.13$ 相当小，**抛物线谷底非常宽平**！例如在固定算力下把模型缩小一半（$N = 0.5 N^*$，等价于把 $D/N$ 提高 $4\times$ 到 80 tokens/param），$\frac{1}{2}\alpha\beta (\ln 0.5)^2 \approx 0.031$，意味着可约损失仅上升约 **3%**，却能换来推理内存与解码延迟直接减半！

</div>

![Chinchilla Approach 2（IsoFLOP 剖面法）实证图：左图 9 条等算力曲线在 log(N) 坐标下呈现规整的宽底 U 型抛物线；中右两图将各条剖面谷底外推至 Gopher 预算（5.76e23 FLOPs），锁定 63B 参数与 1.4T Token 的最优解。](/assets/images/chinchilla-isoflop.png)

### 推导 3：面向推理摊销的总成本最小化（Sardana et al. 2024）

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · 最小化 $C_{\text{total}} = C_{\text{train}} + C_{\text{infer}}$ 为何必然导致过训练</div>

设模型需要达到目标质量（固定交叉熵损失 $L(N, D) = L_0$），并在部署后全生命周期内累计推理生成/处理 $D_{\text{infer}}$ 个 Token。由于单 Token 训练需 $6N$ FLOPs、单 Token 推理前向约需 $2N$ FLOPs，全生命周期总计算成本为：

$$
C_{\text{total}}(N, D) = C_{\text{train}} + C_{\text{infer}} = 6ND + 2N D_{\text{infer}} = 2N\left(3D + D_{\text{infer}}\right)
$$

<span class="step-badge">Step 1</span> **构建等损失约束下的成本最小化拉格朗日函数**：

$$
\mathcal{J}(N, D, \mu) = 2N\left(3D + D_{\text{infer}}\right) + \mu\left(E + A N^{-\alpha} + B D^{-\beta} - L_0\right)
$$

<span class="step-badge">Step 2</span> **求一阶最优性条件**：

$$
\frac{\partial \mathcal{J}}{\partial N} = 2\left(3D + D_{\text{infer}}\right) - \mu \alpha A N^{-\alpha - 1} = 0 \implies \mu \alpha A N^{-\alpha} = 2N\left(3D + D_{\text{infer}}\right)
$$

$$
\frac{\partial \mathcal{J}}{\partial D} = 6N - \mu \beta B D^{-\beta - 1} = 0 \implies \mu \beta B D^{-\beta} = 6ND
$$

<span class="step-badge">Step 3</span> **两式相除消去 $\mu$，导出推理最优分配律**：

$$
\frac{\alpha A (N^*)^{-\alpha}}{\beta B (D^*)^{-\beta}} = \frac{2N^*(3D^* + D_{\text{infer}})}{6N^* D^*} = 1 + \frac{D_{\text{infer}}}{3 D^*}
$$

**核心物理含义**：
- 当 $D_{\text{infer}} = 0$（只训练不推理）时，右端等于 $1$，精确退化为 Chinchilla 计算最优平衡 $\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$。
- 当 $D_{\text{infer}} > 0$ 时，右端严格大于 $1$，要求模型容量项 $A (N^*)^{-\alpha}$ 相对更大而数据项 $B (D^*)^{-\beta}$ 更小——即**必须大幅缩小 $N^*$ 并大幅拉长 $D^*$（过训练）**。
- 当一款开源小模型（如 Llama 3 8B）在全球被推理服务数百亿甚至万亿级 Token（$D_{\text{infer}} \gg 3D^*$）时，将其过训练至 **15T tokens（1,875 tokens/param）** 在全生命周期算力与经济成本上是绝对理性的选择。

</div>

### 交互实验室：Chinchilla 最优分配 vs 面向推理过训练

拖动下方两个滑块：先固定 $\log_{10}(C) = 23$，将 $D/N$ 从 $20\times$ 逐步拉升到 $100\times$、$200\times$，观察**验证损失增量（`+ΔLoss`）的极度平缓性**与 **Decode 推理速度增益的显著跃升**——这正是我们在推导 2 与推导 3 中证明的“宽底抛物线红利”。

<div class="interactive-widget" data-widget="cs336-chinchilla"></div>

### 复盘：为何 Kaplan (2020) 与 Chinchilla (2022) 给出截然不同的结论？

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Kaplan et al. (2020)：$N \propto C^{0.73},\; D \propto C^{0.27}$</h4>
    <ul>
      <li><strong>参数计数</strong>：排除词表嵌入与输出层，仅计非嵌入参数 $N_{\text{non-emb}}$，在小模型区造成显著对数斜率偏置。</li>
      <li><strong>学习率调度</strong>：使用单一固定长度余弦衰减，中途截断读取未衰减检查点；极小算力下 Warmup 占比过高。</li>
      <li><strong>批次大小</strong>：小尺度上使用过大固定批次，浪费有效更新步数。</li>
      <li><strong>历史影响</strong>：催生 GPT-3 (175B @ 300B, 2×) 与 Gopher (280B @ 300B) 等严重欠训练巨型模型。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>Chinchilla (2022) & Besiroglu (2024)：$N \propto C^{0.50},\; D \propto C^{0.50}$</h4>
    <ul>
      <li><strong>参数计数</strong>：计入全部参数 $N_{\text{total}}$（DeepSeek 后续进一步改用非嵌入每 Token FLOPs $M$ 精确校准）。</li>
      <li><strong>学习率调度</strong>：每次实验的余弦退火长度严格匹配其总 Token 预算 $D$。</li>
      <li><strong>三法互验</strong>：下包络线、IsoFLOP 抛物线与修正后的参数化联合拟合全部收敛于 $a \approx 0.50,\; b \approx 0.50$（~20 tokens/param）。</li>
      <li><strong>实证胜利</strong>：Chinchilla 70B @ 1.4T 在同等算力下全面击败 4× 大的 Gopher 280B。</li>
    </ul>
  </div>
</div>

---

## 三、前沿实战缩放配方：WSD、DeepSeek、精度缩放与 Muon

把 Chinchilla 理论搬到 2024–2026 年的真实千卡集群，会立即撞上两个工程瓶颈：**第一，用余弦退火扫描 $n$ 个数据预算需要从头训练 $n$ 次，拟合总成本是 $O(n^2)$；第二，学习率与批次大小随规模剧烈漂移。** 现代前沿实验室分化出两大典型工程范式：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>MiniCPM 范式：$\mu$P + WSD 调度</h4>
    <ul>
      <li><strong>超参迁移</strong>：启用 $\mu$P（<code>scale_emb=12, scale_depth=1.4, lr=0.01</code>），令最优 LR 跨尺度几乎恒定，消除脆弱的 LR 外推拟合。</li>
      <li><strong>破解 $O(n^2)$</strong>：采用 <strong>WSD（Warmup–Stable–Decay）</strong> 调度——只需跑一条恒定峰值 LR 的 Stable 主干，在任意步数检查点分叉出仅占 ~10% 算力的快速 Decay 分支，即可精确测得任意 $D_k$ 的最终收敛损失。</li>
      <li><strong>结果</strong>：以极低拟合成本测得高数据-参数比，产出匹敌 7B 能力的 2B 端侧模型。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>DeepSeek 范式：实证幂律 + 多阶段衰减 + 非嵌入 IsoFLOP</h4>
    <ul>
      <li><strong>超参迁移</strong>：不改参数化，直接在小尺度网格搜索“0.25% 近最优带”，拟合 $\eta_{\text{opt}}(C)$ 与 $B_{\text{opt}}(C)$（批次曲线很干净，LR 曲线噪声相对较大）。</li>
      <li><strong>低成本多点</strong>：采用两段阶梯衰减（80% 处降至 31.6%，90% 处降至 10%），同样支持沿主干分支复用检查点。</li>
      <li><strong>精细 IsoFLOP</strong>：以非嵌入每 Token 计算量 $M = 72 n_{\text{layer}} d^2 + 12 n_{\text{layer}} d l_{\text{seq}}$ 替代粗略 $6N$，高精度预测 7B/67B 最终损失，并证实高质量语料会提高 $N$ 的最优缩放指数。</li>
    </ul>
  </div>
</div>

### 扩展维度：MoE、低精度（FP8/FP4）与优化器 Muon

- **MoE 稀疏缩放**：Hunyuan-Large（IsoFLOP 测得约 96 tokens / active param）与 Kimi K2（稀疏度缩放定律）表明，MoE 需要同时对激活参数量与总专家容量（稀疏度）建模。
- **低精度缩放定律（Kumar et al. 2024）**：将权重/激活量化到 $P$ 比特等价于缩减模型的有效参数量 $N_{\text{eff}} = N(1 - e^{-P/\gamma})$。**关键推论**：FP8 基本无损，但 FP4/INT4 在高过训练比例（大 $D/N$）下会出现明显的“过训练容量瓶颈”，性能退化远快于 BF16。
- **StepFun 超参定律与优化器陷阱**：StepFun（2025）证实损失面关于 $(B, \eta)$ 良好凸性，且在联合缩放路径上最优批次主要受 $D$ 主导（而固定 $N$ 增大 $D$ 时 LR 的变化极易受 Cosine vs WSD 调度器切换影响，如 InternLM Zhou et al. 2026）。同时务必警惕跨优化器评测中的**超参不公平**与**尺度反转**。
- **Muon 优化器（Keller Jordan 2024）**：针对 2D 隐藏层权重矩阵的动量 $B_t = U S V^\top$，利用 5 步 BF16 **Newton-Schulz 迭代**高效近似极因子 $U V^\top$（强制拉平所有奇异值），再配合 $\sqrt{\max(1, n_{\text{out}}/n_{\text{in}})}$ 谱缩放因子对齐 $\mu$P 条件。在 124M NanoGPT Speedrun 上达到 3.8× Token 效率，并在 Kimi K2 等万亿模型中验证了可扩展性。

![NanoGPT Speedrun 基准实证：Muon 与现代架构优化将 124M GPT-2 达到固定验证损失所需的 Token 数从 10B 压低至 2.7B（3.8x 效率提升），且其矩阵正交化思想随后成功扩展至超大规模 MoE 预训练。](/assets/images/karpathy-nanogpt-speedrun.png)

---

## 四、$\mu$P（Maximal Update Parameterization）谱条件完整推导

为什么标准参数化（SP）在放大网络宽度 $d$ 时最优学习率会不断下移，而 $\mu$P 却能让代理小模型上调出的最优学习率**零样本直接迁移**到十倍宽的大模型？下面用 Yang et al. (2023) 的谱条件框架（Lecture 11 "Baby $\mu$P"）给出一步到位的推导。

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · 从谱条件 A1 / A2 导出 $\mu$P 初始化与 SGD / Adam 学习率缩放律</div>

考虑深度线性层 $h_l = W_l h_{l-1}$（$W_l \in \mathbb{R}^{n_l \times n_{l-1}}$），记矩阵谱范数（最大奇异值）为 $\|W_l\|_*$。$\mu$P 要求当宽度 $n_l \to \infty$ 时，每层激活的**单个坐标**在初始化和更新后均保持 $\Theta(1)$ 量级：

- **条件 A1（初始化前向稳定）**：$\|h_l\|_2 = \Theta(\sqrt{n_l})$；
- **条件 A2（单步特征学习）**：$\|\Delta h_l\|_2 = \Theta(\sqrt{n_l})$。

<span class="step-badge">Step 1</span> **由条件 A1 推导初始化标准差 $\sigma_l$**：

若 $W_l \sim \mathcal{N}(0, \sigma_l^2 I_{n_l \times n_{l-1}})$，由随机矩阵理论，其谱范数集中于 $\|W_l\|_* = \Theta\left(\sigma_l(\sqrt{n_{l-1}} + \sqrt{n_l})\right)$。归纳假设 $\|h_{l-1}\|_2 = \Theta(\sqrt{n_{l-1}})$，为使 $\|h_l\|_2 \approx \|W_l\|_* \|h_{l-1}\|_2 = \Theta(\sqrt{n_l})$，需满足 $\|W_l\|_* = \Theta\left(\sqrt{n_l / n_{l-1}}\right)$，解得：

$$
\sigma_l = \sqrt{\frac{n_l}{n_{l-1}}}\left(\sqrt{n_l} + \sqrt{n_{l-1}}\right)^{-1} = \Theta\left(\frac{1}{\sqrt{n_{l-1}}}\min\left(1, \sqrt{\frac{n_l}{n_{l-1}}}\right)\right)
$$

当 $n_l < n_{l-1}$（如 Unembedding 输出层 $V \times d$，其中 $V = O(1)$ 固定而 $d \to \infty$）时，上式给出 $\sigma_{\text{out}} = \Theta(1/d)$，比标准参数化的 $1/\sqrt{d}$ 额外缩小了 $1/\sqrt{d}$！

<span class="step-badge">Step 2</span> **由条件 A2 导出核心谱更新条件**：

一步权重更新引起激活变化 $\Delta h_l = W_l \Delta h_{l-1} + \Delta W_l h_{l-1} + \Delta W_l \Delta h_{l-1}$。首项 $W_l \Delta h_{l-1}$ 已由归纳假设与 A1 保证为 $\Theta(\sqrt{n_l})$。对于第二项 $\Delta W_l h_{l-1}$，由于梯度更新与前向激活 $h_{l-1}$ 方向高度对齐，有 $\|\Delta W_l h_{l-1}\|_2 = \Theta\left(\|\Delta W_l\|_* \|h_{l-1}\|_2\right) = \Theta\left(\|\Delta W_l\|_* \sqrt{n_{l-1}}\right)$。令其为 $\Theta(\sqrt{n_l})$，得到普适的**谱更新条件**：

$$
\|\Delta W_l\|_* = \Theta\left(\sqrt{\frac{n_l}{n_{l-1}}}\right)
$$

<span class="step-badge">Step 3</span> **求解 SGD 的学习率缩放 $\eta_l^{\text{SGD}}$**：

单样本 SGD 更新 $\Delta W_l = -\eta_l \nabla_{h_l}\ell\, h_{l-1}^\top$ 是秩一矩阵。要求单步损失下降量 $\Delta\ell = \Theta(1)$，因秩一矩阵的 Frobenius 内积与谱范数乘积同阶：

$$
\Delta\ell \approx |\langle \Delta W_l, \nabla_{W_l}\ell \rangle| = \Theta\left(\|\Delta W_l\|_* \|\nabla_{W_l}\ell\|_*\right) = \Theta(1) \implies \|\nabla_{W_l}\ell\|_* = \Theta\left(\sqrt{\frac{n_{l-1}}{n_l}}\right)
$$

结合 $\|\Delta W_l\|_* = \eta_l \|\nabla_{W_l}\ell\|_* = \Theta(\sqrt{n_l / n_{l-1}})$，立即解得：

$$
\eta_l^{\text{SGD}} = \Theta\left(\frac{n_l}{n_{l-1}}\right)
$$

<span class="step-badge">Step 4</span> **求解 Adam / AdamW 的学习率缩放 $\eta_l^{\text{Adam}}$**：

Adam 对每个元素做自适应归一化，使 $\Delta W_l$ 的每个分量大小均为 $\Theta(\eta_l)$。关键在于 $\Delta W_l$ 与 $h_{l-1}$ 存在符号相干对齐（而非独立随机矩阵！）：矩阵向量乘 $(\Delta W_l h_{l-1})_i = \sum_{j=1}^{n_{l-1}} \Delta W_{l,ij} h_{l-1,j}$ 是 $n_{l-1}$ 个同阶同号项的累加，因此每个输出坐标的变化量为 $\Theta(\eta_l n_{l-1})$，对应向量范数 $\|\Delta W_l h_{l-1}\|_2 = \Theta(\eta_l n_{l-1} \sqrt{n_l})$。令其满足条件 A2（$\Theta(\sqrt{n_l})$），解得：

$$
\eta_l^{\text{Adam}} = \Theta\left(\frac{1}{n_{l-1}}\right)
$$

- **Embedding 层**（等效 $n_{l-1} = 1$）：$\eta_{\text{emb}}^{\text{Adam}} = \Theta(1)$（不随宽度缩小）；
- **隐藏线性层与 LM Head**（$n_{l-1} = d$）：$\eta_{\text{hidden/out}}^{\text{Adam}} = \Theta(1/d)$（随宽度放大倍率 $m = d/d_{\text{base}}$ 反比缩小）；
- **注意力内积 $Q K^\top$**：更新后 $Q$ 与 $K$ 产生相关性，$d_{\text{head}}$ 个分量相干求和变为 $\Theta(d_{\text{head}})$ 而非随机初始化的 $\Theta(\sqrt{d_{\text{head}}})$，故需将注意力缩放因子改为 **$1 / d_{\text{head}}$**！

</div>

<div markdown="1" class="takeaway">
**$\mu$P 实战工程边界（切勿忽略）**：Cerebras-GPT 与 MiniCPM 证明 $\mu$P 在跨尺度稳定性上显著优于 SP，对 SwiGLU、Squared ReLU、Batch Size 变化也高度鲁棒；但有三类组件会破坏严格零样本迁移——**(1) 可学习的 RMSNorm Gain（建议固定为 1）**、**(2) 符号类优化器（如 Lion）**、以及最致命的 **(3) 强解耦权重衰减（如 $\lambda = 0.1$）**。
</div>

---

## 五、IsoFLOP 实践陷阱与 Assignment 3（48 B200-Hours）策略清单

在 CS336 Assignment 3 中，你将用 **12 B200-hours** 的探索预算查询真实单卡 B200 训练 API，为 **48 B200-hours** 的目标 DCLM 模型预测最优架构与超参。把理论公式落地到真实硬件时，务必避开以下四个高频陷阱：

1. **等时间（Iso-Time）$\neq$ 等理论 FLOPs（IsoFLOP）**：小模型在单张 B200 上极易受限于 HBM 访存带宽与 Kernel 启动开销（MFU 很低），因此相同 48 小时墙钟时间内，较大模型能跑出的有效 FLOPs 远高于极小模型。必须先用几分钟标定吞吐率 $\text{TFLOPS}(N, B)$，直接在 Iso-Time 剖面或硬件修正后的 FLOPs 上拟合。
2. **Embedding 占比在小模型上的畸变**：32K 词表且不共享权重时，输入+输出嵌入占 $64{,}000 \cdot d_{\text{model}}$ 参数，在 $d_{\text{model}}=256$ 时超过 16M。必须按作业提示显式追踪非嵌入参数 $12 n_{\text{layer}} d_{\text{model}}^2$，防止小尺度斜率失真。
3. **未完整退火的中间 Loss 不可用于拟合**：API 使用 warmup-cosine 调度，绝不能把长训练中途的 `val_losses[k]` 当作短算力预算的最终损失点。
4. **未跨越 U 型谷底或超参失配**：每个预算至少应有 5–7 个跨谷底两侧的采样点，并在跑主剖面前先用极小预算确认 $(B, \eta)$ 随尺度的移动规律。

---

## 六、定量自测思考题

{% details 思考题 1：利用修正版 Chinchilla 参数计算 $10^{23}$ FLOPs 的计算最优解 %}
已知 Besiroglu et al. (2024) 修正后的 Chinchilla 参数化损失为 $L(N, D) = 1.8172 + 482.01 N^{-0.3478} + 2085.43 D^{-0.3658}$。
1. 计算理论最优缩放指数 $a$ 与 $b$，以及常数 $G = \left(\frac{\alpha A}{\beta B}\right)^{1/(\alpha+\beta)}$；
2. 预测总训练算力 $C = 10^{23}$ FLOPs 时的计算最优参数量 $N^*$、数据集大小 $D^*$ 以及比例 $D^*/N^*$。

**参考解答**：

1. 指数计算：

$$
a = \frac{\beta}{\alpha + \beta} = \frac{0.3658}{0.3478 + 0.3658} = \frac{0.3658}{0.7136} \approx 0.5126, \qquad b = \frac{\alpha}{\alpha + \beta} = \frac{0.3478}{0.7136} \approx 0.4874
$$

前置常数 $G$：

$$
\frac{\alpha A}{\beta B} = \frac{0.3478 \times 482.01}{0.3658 \times 2085.43} \approx \frac{167.64}{762.85} \approx 0.21976 \implies G = (0.21976)^{1 / 0.7136} \approx 0.1196
$$

2. 代入 $C/6 = 10^{23}/6 \approx 1.6667 \times 10^{22}$：

$$
N^* = 0.1196 \times (1.6667 \times 10^{22})^{0.5126} \approx 0.1196 \times 2.463 \times 10^{11} \approx 29.45\text{B 参数}
$$

$$
D^* = \frac{10^{23}}{6 \times 29.45 \times 10^9} \approx 566.0\text{B tokens}
$$

此时 $D^*/N^* \approx 566.0 / 29.45 \approx \mathbf{19.2\text{ tokens/param}}$，紧贴经典“20 tokens/param”经验律！
{% enddetails %}

{% details 思考题 2：临界批次大小 $B_{\text{crit}}$ 下的算力浪费与墙钟加速权衡 %}
假设在当前目标损失 $L$ 下测得临界批次大小 $B_{\text{crit}} = 2\text{M tokens}$。分别计算采用全局批次大小 $B_1 = 0.5\text{M}$、$B_2 = 2\text{M}$ 与 $B_3 = 8\text{M}$ 时：
1. 相对极限数据效率的总 Token 消耗倍率 $E(B) / E_{\min}$；
2. 相对极限大批量步数的墙钟更新步数倍率 $S(B) / S_{\min}$；
3. 如果从 $B_2 = 2\text{M}$ 盲目扩容 4 倍 GPU 到 $B_3 = 8\text{M}$，训练墙钟步数缩短了多少倍，而总算力开销增加了多少倍？

**参考解答**：
利用 $E(B)/E_{\min} = 1 + B/B_{\text{crit}}$ 与 $S(B)/S_{\min} = 1 + B_{\text{crit}}/B$：
- **$B_1 = 0.5\text{M}$**（$B/B_{\text{crit}} = 0.25$）：$E/E_{\min} = 1.25$（仅多花 25% 算力），$S/S_{\min} = 5.0$（吞吐未饱和，继续加卡收益高）。
- **$B_2 = 2\text{M}$**（$B/B_{\text{crit}} = 1$）：$E/E_{\min} = 2.0$，$S/S_{\min} = 2.0$（位于 Pareto 拐点）。
- **$B_3 = 8\text{M}$**（$B/B_{\text{crit}} = 4$）：$E/E_{\min} = 5.0$，$S/S_{\min} = 1.25$。

对比 $B_2 \to B_3$：GPU 规模扩大 $4\times$，步数仅从 $2.0 S_{\min}$ 缩短到 $1.25 S_{\min}$（墙钟仅加速 $2.0 / 1.25 = \mathbf{1.6\times}$），但总算力消耗却暴增 $5.0 / 2.0 = \mathbf{2.5\times}$！这定量说明为何超过 $B_{\text{crit}}$ 后继续扩大数据并行批次极不划算。
{% enddetails %}

{% details 思考题 3：有限唯一语料下的多轮重复有效数据量 $D'$ 计算 %}
某团队清洗出 $U_D = 1\text{T}$ 唯一高质量 Token，采用 Muennighoff et al. (2023) 的数据受限缩放模型（取 $R_D^* = 15$）：
1. 分别计算训练 **4 epochs**（总消耗 $D = 4\text{T}$）与 **16 epochs**（总消耗 $D = 16\text{T}$）对应的有效数据量 $D'$；
2. 计算两种设置下的“平均数据利用率” $D'/D$，以及第 16 个 epoch 相对于第 1 个 epoch 的边际数据价值 $dD'/dR_D$。

**参考解答**：

回顾 $R_D = D / U_D - 1$（额外重复轮次），$D' = U_D + U_D R_D^*(1 - e^{-R_D/R_D^*})$：

1. **4 epochs**（$R_D = 3$）：

$$
D' = 1 + 15\left(1 - e^{-3/15}\right) = 1 + 15(1 - e^{-0.2}) \approx 1 + 15 \times 0.1813 \approx \mathbf{3.72\text{T}}
$$

平均利用率 $D'/D = 3.72 / 4 = \mathbf{93.0\%}$（仅轻微损耗）。

**16 epochs**（$R_D = 15$）：

$$
D' = 1 + 15\left(1 - e^{-15/15}\right) = 1 + 15(1 - e^{-1}) \approx 1 + 15 \times 0.6321 \approx \mathbf{10.48\text{T}}
$$

平均利用率降至 $10.48 / 16 = \mathbf{65.5\%}$。

2. 边际数据价值为 $\frac{dD'}{dR_D} = U_D e^{-R_D / R_D^*}$：在第 16 个 epoch（$R_D = 15$）时，每多训练 1T 重复 Token 仅等价于 $e^{-1} \approx \mathbf{0.368\text{T}}$ 新鲜 Token，边际算力回报已衰减超过六成。
{% enddetails %}

{% details 思考题 4：$\mu$P 宽度放大 $8\times$ 的参数化换算与 Assignment 3 陷阱诊断 %}
假设你在宽度 $d_{\text{base}} = 256$、头维度 $d_{\text{head}} = 64$ 的代理 Transformer 上，采用 $\mu$P + AdamW 调出最优基础学习率 $\eta_0 = 8 \times 10^{-3}$，输出层（LM Head）初始化标准差 $\sigma_{\text{out,base}} = 1/256$。现在要将模型宽度放大 $m = 8$ 倍至目标模型 $d = 2048$（保持 $d_{\text{head}} = 64$，头数从 4 增至 32）：
1. 分别写出目标模型中 Token Embedding、隐藏线性层（QKV/O/MLP）与 LM Head 的 $\mu$P AdamW 学习率，以及 LM Head 的初始化标准差；
2. 如果你在目标模型上开启了 `weight_decay = 0.1` 并保留可学习 RMSNorm gain，预测可能出现什么现象？

**参考解答**：
1. 宽度放大倍率 $m = d / d_{\text{base}} = 8$：
   - **Token Embedding**：等效 fan_in $= 1$ 不随 $m$ 变化 $\implies \eta_{\text{emb}} = \eta_0 = \mathbf{8 \times 10^{-3}}$；
   - **隐藏线性层（QKV/O/MLP）**：fan_in 扩大 $8\times \implies \eta_{\text{hidden}} = \eta_0 / 8 = \mathbf{1 \times 10^{-3}}$（初始化标准差按 $1/\sqrt{d}$ 缩小 $\sqrt{8}\times$）；
   - **LM Head（Unembedding）**：fan_in $= d$ 扩大 $8\times$ 而 fan_out $= V$ 固定 $\implies \eta_{\text{out}} = \eta_0 / 8 = \mathbf{1 \times 10^{-3}}$，且初始化标准差按 $1/d$ 缩小 $8\times$ 至 $\sigma_{\text{out}} = \mathbf{1/2048}$（或固定 $\sigma$ 并对输出 logits 显式乘以 $1/m = 1/8$）。
   - 注意若同时放大 $d_{\text{head}}$，则注意力内积缩放因子须保持 $1/d_{\text{head}}$。
2. Lecture 11 实证表明，**强权重衰减（0.1）**与**可学习 RMSNorm gain**是破坏 $\mu$P 零样本学习率迁移的两大主要诱因：在 $d = 2048$ 下，原封不动沿用 $\eta_0 = 8\times 10^{-3}$ 很可能导致最优学习率峰值发生显著漂移甚至训练次优。工程上应关闭 RMSNorm 可学习 gain，并降低权重衰减或采用 independent weight decay（保持 $\eta \lambda$ 随宽度恒定）。
{% enddetails %}
