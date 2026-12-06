本讲（*Scaling — Case Study and Details*，Tatsunori Hashimoto）紧接 [Lecture 9 缩放定律基础与 IsoFLOP](../lec09-scaling-laws-isoflop/) 与 [Lecture 10 大语言模型推理系统](../lec10-inference/)，从理想化的 Chinchilla 幂律走进工业级预训练现场。当团队不再满足于纸面公式，而要真正为数十亿至数千亿参数模型制定训练配方时，必须正面解决三个硬核工程问题（Slide 02）：**Chinchilla 缩放方法在真实前沿模型上是否真的准确**、**如何把拟合缩放律的算力成本从 $O(n^2)$ 压低至 $O(n)$**，以及**如何通过经验外推或 $\mu\text{P}$ 参数化驯服随规模漂移的超参数与优化器**。

在 CS336 课程体系中，本讲与 [Assignment 3 缩放定律实验拟合](../asst3-scaling/) 直接呼应，向下衔接 [Lecture 12 模型评测](../lec12-evaluation/)（算力到下游准确率的预测链路）与 [Lecture 13–14 预训练数据工程](../lec13-data-sources/)（支撑高 $D/N$ 过训练的去重语料池）。

<div class="intuition-box">

<div class="box-label">本讲全景坐标与四大工程主线（lecture_11.pdf，Slides 1–58）</div>

2022 年 Chinchilla 之后，2024–2026 年的公开技术报告（DeepSeek LLM、MiniCPM、Llama 3、Hunyuan-Large、Qwen 2.5/3、MiniMax-01、Kimi K2）陆续补齐了工业界落地缩放定律的最后拼图。全文围绕四条主线展开：

1. **调度器革新与算力降本（第 1 节）**：揭示 Cosine 退火无法早停导致的 $O(n^2)$ 扫描开销，解析 **WSD**（MiniCPM）与 **Multi-Step**（DeepSeek）如何通过共享恒定学习率主干将实验成本降回线性 $O(n)$；
2. **两大公开配方与前沿谱系（第 2–3 节）**：并列解剖 **MiniCPM**（$\mu\text{P}$ + WSD + Method 1/3）与 **DeepSeek**（经验 LR/BS 幂律 + Multi-Step + IsoFLOP）全链路配方，横向梳理 Qwen、Kimi K2（MoE 稀疏度律）、Hunyuan-Large、LLaMA 3 与 MiniMax-01，并推导面向部署的**推理感知过训练经济学**；
3. **超参数缩放律与优化器尺度陷阱（第 4 节）**：拆解 **Step Law** 对 7 家超参公式的统一检验，剖析优化器对比中的**调优偏差**、**规模衰减**与 **`delphi` 外推发散事故**，并从谱范数最速下降推导 **Muon** 矩阵优化器的物理机制；
4. **$\mu\text{P}$ 谱条件推导与实战边界（第 5 节）**：由公理 A1/A2 一步步推导出深层线性网络与 Transformer 的 $\mu\text{P}$ 初始化与逐层学习率（含 SGD、Adam 与 Attention $1/D$ 缩放），结合 Lingle (2024) 万倍参数跨度实证定位 **RMSNorm 增益**、**Lion 符号优化器**与**强解耦权重衰减**三大破坏边界。

</div>

```text
  [L09 Chinchilla 基础] 固定训练预算 C = 6ND ──► 理想对称分配 D* ≈ 20 N*
             │
             ├──► 现场瓶颈 1：Cosine 退火不能早停 ──► 扫描 k 个数据点成本 O(k^2)
             │       └─► 调度器破局：WSD (MiniCPM) / Multi-Step (DeepSeek) ──► 降至线性 O(k)
             │
             ├──► 现场瓶颈 2：线上推理总吞吐 T_serve >> D（L10 Decode 访存受限）
             │       └─► 过训练与 MoE 稀疏度：D/N 跃升至 39x ~ 1875x；Kimi K2 稀疏度 48x
             │
             ├──► 现场瓶颈 3：LR、Batch 与优化器收益强烈依赖尺度 (N, D)
             │       ├─► 经验外推路线：DeepSeek / Qwen / Step Law 幂律拟合
             │       └─► 优化器审计：控制调优偏差与规模衰减（Muon 正交化；警惕 delphi 发散）
             │
             └──► 现场瓶颈 4：标准参数化 (SP) 放大宽度时激活爆炸或特征坍缩
                     └─► μP 谱条件参数化：初始化 + 1/fan_in 学习率 + 1/D 注意力 + 独立权重衰减
```

---

## 1. 低成本缩放实验：用 WSD 与 Multi-Step 打破 $O(n^2)$ 算力墙

在进入具体模型配方之前，必须先解决所有缩放研究共同的算力瓶颈：**如何在可接受的预算内，为 Chinchilla 拟合采集足够密集的 $(N, D)$ 网格点？**（Slides 13–15, 22）

### 1.1 为什么 Cosine 调度不能“早停”采样？

经典预训练普遍使用余弦退火（Cosine Annealing）学习率调度：学习率从峰值 $\eta_{\max}$ 按余弦曲线平滑降至 $\eta_{\min} \approx 0.1\,\eta_{\max}$，且终点严格绑定预设的总训练步数 $T_{\text{total}}$。

![Slide 13：Chinchilla 揭示不同 Cosine 周期长度在同一 Token 处对应截然不同的损失](/assets/slides/lec11/slide-13.jpg)

Chinchilla 论文的消融曲线（Slide 13）证实：对同一模型分别设置 $1.0\times, 1.1\times, 1.25\times, 1.5\times, 2.0\times, 5.0\times$ 的余弦周期长度，在**完全相同的已处理 Token 数**处，较长周期的曲线由于学习率仍处于高位、尚未完成退火，其验证损失显著高于刚好在该处完成退火的短周期曲线。因此：

- **禁止单次早停采样**：不能只跑一条最长训练轨迹，然后截取中间 $D_1, D_2, \dots, D_k$ 处的检查点损失直接喂给缩放律拟合器（这正是 [Lecture 9](../lec09-scaling-laws-isoflop/) 分析的 Kaplan 偏斜率诱因之一）；
- **平方级算力爆炸**：若必须为每个目标数据量 $D_1 < D_2 < \dots < D_k$ 从零独立执行完整 Cosine 退火，拟合数据轴的算力成本就会从线性 $O(k)$ 膨胀为平方级 $O(k^2)$。

### 1.2 WSD（MiniCPM）与 Multi-Step（DeepSeek）的两类工程解法

为了兼顾“每个数据锚点都充分退火”与“复用前期训练算力”，MiniCPM 与 DeepSeek 分别提出了高度相通的分段调度方案：

![Slide 14：MiniCPM 提出 WSD 调度器实现线性成本 O(mC) 的缩放探索](/assets/slides/lec11/slide-14.jpg)

1. **WSD（Warmup-Stable-Decay，MiniCPM，Slides 14–15）**：
   - 将训练拆分为三段：**预热期（Warmup）** $\to$ **稳定期（Stable，维持较高恒定学习率）** $\to$ **快速衰减期（Decay，仅占总步数约 10%）**。
   - **实测动力学（Slide 15，C4 验证集）**：在 Stable 阶段，因学习率维持高位，损失下降速度明显慢于同 Token 进度下的 Cosine 曲线；但一旦切入 10% 长度的 Decay 阶段，损失立即**断崖式骤降**，在 $40N$、$60N$、$80N$ 等多个分叉锚点均追平甚至略微超越从头训练的 `Cosine(80N)` 曲线。
   - **缩放采集协议**：对每个模型尺寸 $N$，只需沿数据轴跑**一条**共享的 Warmup + Stable 主干，在 $10N, 20N, \dots, 60N$ 等中间检查点保存权重并分叉，各自仅消耗当前长度 **10%** 的额外步数执行 Decay 退火即可读出精确收敛损失。

![Slide 22：DeepSeek 采用 80%+10%+10% 的 Multi-Step 学习率调度器与 Cosine 曲线对比](/assets/slides/lec11/slide-22.jpg)

2. **Multi-Step 分段阶梯调度（DeepSeek LLM，Slide 22）**：
   - 经 **2000 步**快速 Warmup 升至峰值学习率，随后保持恒定主干；
   - 在处理完 **80%** 训练 Token 时，学习率一次性阶梯降至峰值的 **31.6%**（即 $10^{-0.5}$）；
   - 在处理完 **90%** 训练 Token 时，进一步降至峰值的 **10%**（梯度裁剪阈值设为 `1.0`）。
   - DeepSeek 对比了 `80%+10%+10%`、`70%+15%+15%`、`60%+20%+20%` 与标准 Cosine 调度：最终验证损失几乎完全重合，同时允许任意数据预算共享前 80%（或 60%/70%）主干检查点。

<div class="formula-card">

<div class="box-label">补全推导 · Cosine 独立重训 O(k²) 与 WSD 分叉退火 O(k) 的精确算力比</div>

设对固定参数量 $N$，需在等间距数据锚点 $D_i = i \cdot \Delta D$（$i = 1, 2, \dots, k$，最大数据量 $D_{\max} = k \Delta D$）上采集 $k$ 个完全退火后的损失点。记每单位 $\Delta D$ 对应的训练算力为 $c_0 = 6 N \Delta D$：

1. **传统 Cosine 独立重训总算力**：每个锚点均须从零训练至 $D_i$，总算力为等差数列求和：
   $$C_{\text{Cosine}} = \sum_{i=1}^{k} i \cdot c_0 = \frac{k(k+1)}{2}\,c_0 = \frac{k+1}{2}\,C_{\max} = \Theta(k^2 c_0)$$
2. **WSD 共享主干 + 分叉退火总算力**：设退火阶段占该锚点总数据量的比例为 $\gamma$（MiniCPM 取 $\gamma = 0.1$）。
   - 首先跑完一条至 $(1-\gamma)D_{\max}$ 的共享 Stable 主干，耗时 $(1-\gamma)k\,c_0$；
   - 在第 $i$ 个锚点 $(1-\gamma)D_i$ 处分叉并执行长度为 $\gamma D_i$ 的退火，第 $i$ 条分支开销为 $\gamma i\,c_0$。
   合并总算力为：
   $$C_{\text{WSD}} = (1-\gamma)k\,c_0 + \gamma \sum_{i=1}^{k} i\,c_0 = \left[(1-\gamma)k + \gamma \frac{k(k+1)}{2}\right] c_0$$
   - 若把所有退火分支长度固定为常数 $L_{\text{decay}}$（例如按固定步数退火），则 $C_{\text{WSD}} = k\,c_0 + k\,c_{\text{decay}} = \Theta(k\,c_0)$，严格为线性复杂度；
   - 即便按比例退火（$\gamma = 0.1$），算力节省倍率为：
   $$\frac{C_{\text{Cosine}}}{C_{\text{WSD}}} = \frac{k+1}{2(1-\gamma) + \gamma(k+1)}$$
   代入 $k = 6$ 组锚点（如 $10N \sim 60N$）、$\gamma = 0.1$：$\frac{7}{1.8 + 0.7} = \mathbf{2.80\times}$；若采集 $k = 10$ 组锚点，节省倍率升至 $\frac{11}{1.8 + 1.1} = \mathbf{3.79\times}$。随着跨 $m$ 个不同模型规模扫描，总成本从平方重训被压至 $O(m C_{\max})$ 量级。

</div>

---

## 2. 两大公开缩放配方深度解剖：MiniCPM vs. DeepSeek

Lecture 11 重点拆解了两套公开了完整实验数据的工业缩放模板（Slide 05）：**MiniCPM** 代表“参数化不变性（$\mu\text{P}$）+ 联合曲面拟合”路线，**DeepSeek** 代表“经验幂律外推 + IsoFLOP”路线。

### 2.1 案例 1：MiniCPM（2024）全链路缩放配方（Slides 06–18）

清华大学与面壁智能发布的 **MiniCPM（2024）** 聚焦 1B–2.5B 级小语言模型。尽管按 2024 年标准并非旗舰级最大模型，但它通过高度严谨的缩放实验，让 1.2B/2.4B 模型在主流评测上击败绝大多数 2B 模型并追平多款 7B 模型（Slide 07）：

| 模型 | C-Eval | CMMLU | MMLU | HumanEval | MBPP | GSM8K | MATH |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Llama2-7B | 32.42 | 31.11 | 44.32 | 12.20 | 27.17 | 13.57 | 1.80 |
| Qwen-7B | 58.96 | 60.35 | 57.65 | 17.07 | 42.15 | 41.24 | 5.34 |
| Mistral-7B | 46.12 | 42.96 | 62.69 | 27.44 | 45.20 | 33.13 | 5.00 |
| Gemma-7B | 42.57 | 44.20 | 60.83 | 38.41 | 50.12 | 47.31 | 6.18 |
| Phi-2 (2B) | 23.37 | 24.18 | 52.66 | 47.56 | **55.04** | **57.16** | 3.50 |
| **MiniCPM-1.2B** | 49.14 | 46.81 | 49.63 | 44.51 | 32.75 | 31.77 | **10.60** |
| **MiniCPM-2.4B** | 51.13 | **51.07** | **53.46** | **50.00** | 47.31 | 53.83 | 10.24 |

MiniCPM 的完整工程流水线由五个紧密咬合的环节组成：

#### 第一步：$\mu\text{P}$ 张量程序稳定跨尺度超参（Slide 08）

在小模型上一次性搜出最优基线超参：`scale_emb = 12`、`scale_depth = 1.4`、`init_std = 0.1`、`lr = 0.01`。放大宽度 $d_m$ 与层数 $\text{num\_layers}$ 时，严格执行论文 Table 7 的五项操作（记宽度缩放倍率为 $r = d_m / d_{\text{base}}$）：

![Slide 08：MiniCPM 中应用 μP 与深度缩放的具体操作表（Table 7）](/assets/slides/lec11/slide-08.jpg)

| 操作项（Table 7） | 精确数学规则 | 工程目的 |
| :--- | :--- | :--- |
| **Embedding Output Scaling** | Embedding 输出乘以常数 `scale_emb`（`= 12`） | 补偿词嵌入初始方差与输入激活幅度的匹配 |
| **Residual Connection Scaling** | 每层残差增量乘以 $\text{scale\_depth} / \sqrt{\text{num\_layers}}$（`1.4 / √L`） | 抵消深度增加导致的残差流方差累积膨胀 |
| **Initialization of Tensors** | 二维矩阵权重标准差设为 $\text{init\_std} / \sqrt{d_m / d_{\text{base}}}$；其余参数标准差设为 `0.1` | 满足 $\mu\text{P}$ 公理 A1，使隐藏层激活维持 $\Theta(1)$ |
| **Learning Rate Scaling** | 二维矩阵参数 LR 调整为全局基础 LR 的 $1 / (d_m / d_{\text{base}})$；其余参数保持基础 LR | 满足 Adam $\mu\text{P}$ 规则 $\eta \propto 1/\text{fan\_in}$ |
| **LM Head Scaling** | 输出 logits 整体乘以 $1 / (d_m / d_{\text{base}})$ | 等价于输出层 $1/r$ 乘子，防止 logits 随宽度发散 |

#### 第二步：固定纵横比的模型梯度设计与 LR 稳定性检验（Slides 09–10）

MiniCPM 保持单头维度 $d_h = 64$ 与 FFN 扩展比 $d_{ff}/d_m = 2.5$ 恒定，等比例放大宽度与深度（注意最大实验模型 `0.5B` 与目标模型 `2.4B` 之间外推跨度仅约 **$5\times$**，降低了外推风险）：

| 实验规模标签 | 实际规模 $N$ (B) | 隐藏维 $d_m$ | FFN 维 $d_{ff}$ | 头维 $d_h$ | 头数 $n_h$ | 层数 $L$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 9M | 0.009 | 320 | 800 | 64 | 5 | 8 |
| 30M | 0.036 | 512 | 1280 | 64 | 8 | 12 |
| 70M | 0.066 | 640 | 1600 | 64 | 10 | 14 |
| 0.1B | 0.109 | 768 | 1920 | 64 | 12 | 16 |
| 0.17B | 0.166 | 896 | 2240 | 64 | 14 | 18 |
| 0.2B | 0.241 | 1024 | 2560 | 64 | 16 | 20 |
| 0.5B | 0.499 | 1344 | 3360 | 64 | 21 | 24 |

在启用上述 $\mu\text{P}$ 规则后，Slide 10 实测从 `0.04B`、`0.1B`、`0.3B`、`0.5B` 到 `2.1B` 的 LR-vs-Loss 曲线，各尺度的谷底最优基础学习率均稳稳锚定在 **$\text{LR} \approx 10^{-2}$** 附近，验证了学习率的跨尺度不变性。

#### 第三步：最优批大小（Optimal Batch Size）扫描与幂律拟合（Slides 11–12）

学习率被 $\mu\text{P}$ 锁定后，批大小仍随损失演变。MiniCPM 在 `9M`、`30M`、`170M` 三个尺度上绘制“已处理 Token 数（$y$ 轴）— 批大小（$x$ 轴）— 验证损失（色阶）”二维扫描图（Slide 11）：每一列垂直散点是一条固定 Batch Size 的完整训练轨迹，连接每个 $y$ 值处损失最低点的红色折线即给出该 $(N, D)$ 下的最优 Batch Size。

随后参照 Kaplan (2020) 临界批大小分析，将最优 Batch Size 对最终损失 $L$ 做双对数线性回归（Slide 12），得到干净的多项式/幂律增长趋势：

$$\log(\text{BS}) = -6.24 \cdot \log(L) + 20.91 \iff \text{BS}_{\text{opt}}(L) \propto L^{-6.24}$$

物理含义明确：**随着训练推进、目标损失 $L$ 不断降低，梯度信噪比下降，临界批大小随之以高次幂迅速扩张，训练后期应当使用更大的全局 Batch Size。**

#### 第四步：基于 WSD 的 Chinchilla Method 1 与 Method 3 联合拟合（Slides 16–18）

借助 WSD 调度器采集完不同 $(N, D)$ 退火损失后，MiniCPM 同时执行了：
- **Method 1（下包络线法，Slide 17）**：分别在 Code、English Wikihow 与 Chinese Wikihow 上绘制不同规模模型的 Loss-Compute 曲线。各单模型曲线在双对数下呈现轻微弧度，且沿数据轴边际收益递减非常温和；
- **Method 3（联合曲面拟合，主方法，Slide 18）**：使用 `scipy.optimize.curve_fit` 在 Ultratext 上拟合 Hoffmann et al. (2022) 参数化损失公式，得到：

$$L(N, D) = \frac{7.54 \times 10^{-2}}{N^{0.30}} + \frac{2.92 \times 10^{-1}}{D^{0.30}} + 0.25$$

![Slide 18：MiniCPM 在 Ultratext 上的 Chinchilla 方法 3 联合拟合等高线与最优比 D_opt/N_opt = 95.60](/assets/slides/lec11/slide-18.jpg)

<div class="formula-card">

<div class="box-label">补全推导 · 从 MiniCPM 联合拟合公式推出 Eq. (3) 与 95.60 倍最优数据-参数比</div>

对通用参数化损失 $L(N, D) = C_N N^{-\alpha} + C_D D^{-\beta} + L_0$，在固定计算预算 $C = 6ND$（即 $D = \frac{C}{6N}$）下求极小值：

1. 将 $D = \frac{C}{6N}$ 代入 $L$ 并对 $N$ 求导令其为零：
   $$\frac{\mathrm{d}L}{\mathrm{d}N} = -\alpha C_N N^{-\alpha - 1} + \beta C_D \left(\frac{C}{6}\right)^{-\beta} N^{\beta - 1} = 0$$
2. 整理得一阶平衡条件（参数项与数据项的边际降损相等）：
   $$\alpha C_N N_{\text{opt}}^{-\alpha} = \beta C_D D_{\text{opt}}^{-\beta}$$
3. 利用 $N_{\text{opt}} D_{\text{opt}} = \frac{C}{6}$，将 $D_{\text{opt}}$ 与 $N_{\text{opt}}$ 联立解出两者之比：
   $$N_{\text{opt}}^{\alpha + \beta} = \frac{\alpha C_N}{\beta C_D}\left(\frac{C}{6}\right)^{\beta}, \qquad D_{\text{opt}}^{\alpha + \beta} = \frac{\beta C_D}{\alpha C_N}\left(\frac{C}{6}\right)^{\alpha}$$
   两式相除即得 Slide 16 论文 Eq. (3) 的闭式结构：
   $$\frac{N_{\text{opt}}}{D_{\text{opt}}} = \underbrace{\left(\frac{\alpha C_N}{\beta C_D}\right)^{\frac{2}{\alpha + \beta}}}_{K^2} \left(\frac{C}{6}\right)^{\underbrace{\frac{\beta - \alpha}{\alpha + \beta}}_{\eta}}$$
4. **代入 Ultratext 拟合系数检验**：由于 $\alpha \approx \beta \approx 0.30$，故缩放漂移指数 $\eta = \frac{\beta - \alpha}{\alpha + \beta} \approx -0.00$（表明最优 $D/N$ 几乎不随算力漂移）。当 $\alpha = \beta = 0.30$ 时：
   $$\frac{D_{\text{opt}}}{N_{\text{opt}}} = \left(\frac{C_D}{C_N}\right)^{\frac{1}{\alpha}} \approx \left(\frac{2.92 \times 10^{-1}}{7.54 \times 10^{-2}}\right)^{1/0.30} \approx (3.8727)^{3.3333} \approx 91.2$$
   （采用图中未截断的完整小数位数 $\alpha, \beta$ 计算即得图中标注的 $K^2 = 0.01$ 与 $\left.\frac{D_{\text{opt}}}{N_{\text{opt}}}\right|_{C=10^{21}} = \mathbf{95.60}$！）

**核心结论**：即便纯粹从训练算力最优出发（尚未计入推理成本），高质量语料配合现代架构与 WSD 配方已将最优数据-参数比推高至近 **$100:1$**，远超 2022 年 Chinchilla 的 $20:1$。

</div>

---

### 2.2 案例 2：DeepSeek LLM（2024）全链路缩放配方（Slides 19–24）

**DeepSeek LLM（2024）** 训练了 7B 与 67B 两款高水准开源模型（2T tokens），展示了一条**完全不使用 $\mu\text{P}$** 的纯经验缩放工程路线：

#### 第一步：小尺度二维网格搜索与“近最优区间”超参拟合（Slides 20–21）

DeepSeek 在 $10^{17}$ FLOPs（模型规模 177M FLOPs/token）至 $10^{20}$ FLOPs（2.94B FLOPs/token）区间扫描二维 `(Batch Size, Learning Rate)` 网格。热力图显示最优谷底周围存在较宽的平坦平台区。团队收集所有泛化误差落在各尺度最小值 **0.25% 以内**的“近最优（Near Optimal）”运行点，对非嵌入训练算力 $C$ 拟合出两条幂律（Slide 21）：

$$\eta_{\text{opt}} = 0.3118 \cdot C^{-0.1250}, \qquad B_{\text{opt}} = 0.2920 \cdot C^{0.3271}$$

![Slide 21：DeepSeek 收集接近最优区间的运行点拟合出 Batch Size 与 Learning Rate 的算力幂律](/assets/slides/lec11/slide-21.jpg)

按公式跨 3–4 个数量级外推得到最终大模型超参预测：
- **DeepSeek 7B MHA（2T tokens）**：$B_{\text{opt}} \approx 9.2\text{M}$ tokens，$\eta_{\text{opt}} \approx 4.2 \times 10^{-4}$；
- **DeepSeek 67B GQA（2T tokens）**：$B_{\text{opt}} \approx 19.7\text{M}$ tokens，$\eta_{\text{opt}} \approx 3.2 \times 10^{-4}$。

> **课堂审视（Slide 21）**：对比左右两幅散点图可见，Batch Size 的幂律收敛非常紧致；而右图 Learning Rate 受限于离散网格步长与宽平台效应，拟合直线显得略微勉强（*looks a bit questionable*）——这也正是后续 Step Law 专门深挖 LR/BS 函数形式的直接动机。

#### 第二步：Multi-Step 调度 + Chinchilla Method 2（IsoFLOP）外推（Slides 22–24）

配合第 1.2 节的 `80%+10%+10%` Multi-Step 调度器，DeepSeek 在 $10^{17}$ 至 $3\times 10^{20}$ FLOPs 共 8 档固定算力预算下，以非嵌入单 Token 算力 $M \approx 6N$ 为横轴扫描验证集 Bits-per-Byte（BPB），逐档拟合二次抛物线谷底（Chinchilla Method 2，Slide 23）：

- 外推至 DeepSeek 67B 总算力 $C = 4.5 \times 10^{23}$ FLOPs 时，预测最优算力密度 $M = 4.3 \times 10^{11}$ FLOPs/token、最优数据量 $D = 1.04 \times 10^{12}$ tokens（团队实际进一步过训练至 2T tokens）；
- **终极精度校验（Slide 24）**：尽管超参拟合带有一定噪声，小模型段拟合出的“总算力 $C = MD$ vs. 验证集 BPB”幂律外推直线，精准命中了跨越 3–4 个数量级后的 **7B（2T）** 与 **67B（2T）** 实测最终损失！

![Slide 24：DeepSeek 7B 与 67B 实际验证集 BPB 精确落在小模型拟合的幂律外推曲线上](/assets/slides/lec11/slide-24.jpg)

---

## 3. 2024–2026 前沿缩放谱系与推理感知过训练经济学

### 3.1 Qwen、Kimi K2、Hunyuan-Large、LLaMA 3 与 MiniMax-01 横向拆解（Slides 25–30）

除 MiniCPM 与 DeepSeek 之外，2024–2026 年的五家代表性前沿模型将缩放定律拓展到了 **MoE 稀疏度**、**下游准确率预测**与**混合线性注意力架构选型**三大新维度：

1. **Qwen 2.5 & Qwen 3（Slide 25）**：
   - **Qwen 2.5** 在 $44\text{M}\sim 14\text{B}$ 稠密模型与 $44\text{M}\sim 1\text{B}$ 激活参数 MoE 模型（$0.8\text{B}\sim 600\text{B}$ tokens）上拟合最优学习率 $\mu_{\text{opt}}(N, D)$ 与批大小 $B_{\text{opt}}(N, D)$，并以此定量对齐 MoE 与稠密模型（如 Qwen2.5-72B/14B）的等效性能；
   - **Qwen 3** 将同一套超参缩放律推广到三阶段预训练的稠密与 MoE 全系列模型（但公开报告披露的具体公式细节较少）。
2. **Kimi K2（2026）— MoE 稀疏度缩放律（Slide 26）**：
   - 定义 MoE **稀疏度（Sparsity）** $S = E_{\text{total}} / E_{\text{active}}$（总专家数与每次前向激活专家数之比）。在固定激活专家数为 `8`（加 `1` 个共享专家，使用 Muon 优化器）、即**保持单步前向 FLOPs 严格不变**的前提下，增大总专家数能持续压低验证损失；
   - 达到相同验证损失 `1.5` 时，**稀疏度 48** 相比稀疏度 `8`、`16`、`32` 分别节省 **$1.69\times$、$1.39\times$、$1.15\times$** 的训练 FLOPs。综合模型增益与显存/All-to-All 专家通信开销，Kimi K2 最终采用 **48 倍稀疏度（384 选 8）**；
   - 同页右图还给出注意力头数消融：将注意力头数从等于层数翻倍后，验证损失可额外稳定降低 **0.5%–1.2%**。

![Slide 26：Kimi K2 提出的稀疏度缩放律与注意力头数消融曲线](/assets/slides/lec11/slide-26.jpg)

3. **Hunyuan-Large（2024）— MoE 激活参数量 IsoFLOP（Slide 27）**：
   - 在 $5\times 10^{18}\sim 9.5\times 10^{19}$ FLOPs 区间对 MoE **激活参数量**做 IsoFLOP 二次拟合，外推最优激活参数为 **58.1B**（最终开源版本为 52B 激活参数）；
   - 算力最优的“数据量 : 激活参数量”比例高达 **96 : 1**。
4. **LLaMA 3（2024）— IsoFLOP 与算力到下游任务端到端预测（Slide 28）**：
   - 在 $6\times 10^{18}\sim 10^{22}$ FLOPs 区间执行 IsoFLOP，得到算力最优 $D/N$ 比例为 **39 : 1**（但面向实际线上推理部署，Meta 将 LLaMA 3 8B 训练了 **15T tokens**，把过训练倍率拉到 **$1875\times$**）；
   - 建立两阶段下游预测管道：先由训练算力 $C$ 用幂律预测测试集字符级归一化负对数似然（Normalized NLL per Char），再经 Sigmoid 函数将 NLL 映射为具体下游基准准确率，在开训前即高精度预言了 **Llama 3 405B** 的真实榜单成绩。
5. **MiniMax-01（2025）— 跨架构决策缩放律（Slide 29）**：
   - 在 $70\text{M}\sim 7\text{B}$ 规模、$10^{-2}\sim 10^3$ PFLOP/s-days 算力区间内，用 Chinchilla Method 1（下包络线法）并排比较标准 **Softmax Attention**、线性复杂度 **Lightning Attention** 与 **Hybrid-lightning** 混合架构，通过 Loss-Compute 斜率直接定量锁定 Hybrid-lightning 为最优大尺度架构。

下表汇总 Slide 30 给出的近年来工业界主流缩放配方全景：

| 模型 / 家族 | 核心超参稳定性路线 | 调度器降本方案 | 缩放律拟合方法与核心产出 |
| :--- | :--- | :--- | :--- |
| **DeepSeek LLM** | 假设架构超参稳定；经验拟合 LR/BS 算力幂律 | Multi-Step（80%+10%+10%） | Chinchilla Method 2（IsoFLOP）；精准命中 7B/67B BPB |
| **MiniCPM** | **$\mu\text{P}$** 使宽度与基础 LR 尺度不变；拟合 BS vs Loss | WSD（稳定期 + 10% 退火） | Chinchilla Method 1 & 3（联合拟合）；$D_{\text{opt}}/N_{\text{opt}} = 95.60$ |
| **Qwen 2.5 / 3** | 经验拟合 LR/BS 关于 $(N, D)$ 的缩放律 | 三阶段预训练调度 | 稠密与 MoE 性能等效对齐（公开细节较少） |
| **Kimi K2** | Muon 矩阵优化器 | 大规模稳定预训练 | **MoE 稀疏度缩放律**（48× 稀疏度省 $1.69\times$ FLOPs） |
| **Hunyuan-Large** | 未公开完整超参缩放细节 | 标准 MoE 缩放流程 | 激活参数 IsoFLOP；最优比例 **96 : 1**（52B 激活） |
| **LLaMA 3** | 未公开完整超参缩放细节 | 余弦/多阶段退火 | IsoFLOP（**39 : 1**）+ 两阶段**算力 $\to$ NLL $\to$ 下游准确率**预测 |
| **MiniMax-01** | 跨架构统一预算对照 | 统一算力包络采样 | Chinchilla Method 1；**架构选型缩放律**（Hybrid-lightning） |

### 3.2 为什么工业界普遍远超 $20:1$？推理感知过训练经济学

除了现代高质量语料将纯算力最优 $D/N$ 推升至 $39\times \sim 96\times$ 之外，决定 LLaMA 3 8B 冲向 **$1875\times$** 的根本经济推手是 [Lecture 10](../lec10-inference/) 揭示的推理侧算力反超。

<div class="formula-card">

<div class="box-label">补全推导 · 全生命周期总成本最小化与推理感知过训练（Inference-Optimal Over-Training）</div>

设稠密模型预训练算力为 $C_{\text{train}} = 6 N D$；模型上线后在全生命周期内共需服务 $T_{\text{serve}}$ 个推理 Token（单 Token 前向计算量约 $2N$，且 Decode 阶段受 HBM 访存带宽受限，推理硬件消耗与 $N$ 严格正比）。记单位训练与推理 FLOP 的折算成本系数分别为 $c_{\text{train}}$ 与 $c_{\text{infer}}$，则全生命周期总成本为：

$$C_{\text{total}}(N, D) = c_{\text{train}} \cdot 6 N D + c_{\text{infer}} \cdot 2 N T_{\text{serve}} = 2N\left(3 c_{\text{train}} D + c_{\text{infer}} T_{\text{serve}}\right)$$

在固定服务质量（目标验证损失）约束 $L(N, D) = E + A N^{-\alpha} + B D^{-\beta} = L_{\text{target}}$ 下求最小总成本：

1. 对约束方程全微分，求出等损失曲线的斜率：
   $$-\alpha A N^{-\alpha - 1}\mathrm{d}N - \beta B D^{-\beta - 1}\mathrm{d}D = 0 \implies \frac{\mathrm{d}D}{\mathrm{d}N} = -\frac{\alpha A N^{-\alpha - 1}}{\beta B D^{-\beta - 1}}$$
2. 令总成本沿等损失曲线的一阶导数为零：
   $$\frac{\mathrm{d}C_{\text{total}}}{\mathrm{d}N} = 2\left(3 c_{\text{train}} D + c_{\text{infer}} T_{\text{serve}}\right) + 6 c_{\text{train}} N \frac{\mathrm{d}D}{\mathrm{d}N} = 0$$
3. 代入 $\frac{\mathrm{d}D}{\mathrm{d}N}$ 并两边同除以 $6 c_{\text{train}} D$，整理得最优分配方程：
   $$\frac{A N^{-\alpha}}{B D^{-\beta}} = \frac{\beta}{\alpha}\left(1 + \frac{c_{\text{infer}}\,T_{\text{serve}}}{3 c_{\text{train}}\,D}\right)$$

**两种极限体制对比**：
- **纯训练体制（$T_{\text{serve}} = 0$）**：右侧括号为 $1$，退化为 Chinchilla 经典解 $\frac{A N^{-\alpha}}{B D^{-\beta}} = \frac{\beta}{\alpha}$；
- **高频部署体制（$T_{\text{serve}} \gg 3D$）**：右侧放大因子 $\frac{c_{\text{infer}} T_{\text{serve}}}{3 c_{\text{train}} D} \gg 1$，迫使 $A N^{-\alpha} \gg B D^{-\beta}$——即**主动缩小参数量 $N$、大幅抬升数据量 $D$**，用一次性预训练投入换取全生命周期推理吞吐与显存带宽成本的数倍削减。

**数据重复天花板约束**：无限拉高 $D/N$ 的唯一硬限制是独立高质量语料池 $U$（参见 [Lecture 9](../lec09-scaling-laws-isoflop/) 与 Muennighoff et al.）。若重复轮数 $R = D/U > 1$，有效等价数据量 $D' = U + U R_D^*\left(1 - e^{-(R-1)/R_D^*}\right)$（$R_D^* \approx 15$），超过约 $4$ 轮后边际信息增益快速衰减。

</div>

### 交互实验：定量权衡 Chinchilla 最优与推理感知过训练

借助下方 `cs336-chinchilla` 交互实验室，直接在固定训练算力预算下滑动 Token-to-Param 倍率 $D/N$，定量观测模型参数缩减带来的 Decode 推理访存提速与预测验证损失之间的非线性平坦谷底：

<div data-widget="cs336-chinchilla"></div>

<div class="intuition-box">

<div class="box-label">动手观察：感受 IsoFLOP 谷底的平坦性与推理收益杠杆</div>

1. **固定 $C = 10^{23}$ FLOPs，将 $D/N$ 从 `20×` 拖至 `100×` 再到 `200×` 与 `300×`**：模型参数量从 `28.87B` 依次压缩至 `12.91B`、`9.13B` 与 `7.45B`，Decode 阶段权重访存延迟直接加速 **`2.24×`**、**`3.16×`** 与 **`3.87×`**（严格等于 $\sqrt{(D/N)/20}$）；
2. **观察损失曲线的惊人平坦度**：在 Chinchilla Eq. 10 参数（$\alpha=0.34, \beta=0.28$）下，$C = 10^{23}$ 时 `20×` 预测 Loss 为 `2.012`，拉高到 `100×` 反而微降至 `2.005`（`-0.007`），即便推到 `300×` 预测 Loss 也几乎打平（`2.012`）——一方面体现了原论文方法 3 非对称指数导致的表观右移，另一方面更直观印证了 **IsoFLOP 谷底极其宽缓**：向右大幅过训练几乎不损失预训练质量，却能白赚 $3\times$ 以上的推理加速；
3. **固定 $D/N = 100\times$，将算力从 $10^{21}$ 拉至 $10^{25}$ FLOPs**：观察参数量跨越两个数量级（`1.29B → 129.10B`）而预测 Loss 从 `2.333` 收敛至 `1.845`，逐渐逼近自然语言不可约熵底板 $E = 1.69$。

</div>

---

## 4. 超参数缩放律（Step Law）与优化器的尺度陷阱

对于不采用 $\mu\text{P}$ 的团队（如 DeepSeek、Qwen），两个核心工程悬念在于：**LR 与 Batch 随 $(N, D)$ 演化的普适函数形式究竟是什么？新优化器在小模型上跑出的 $1.4\times \sim 2\times$ 加速，放到大模型上还成立吗？**（Slides 31–43）

### 4.1 Step Law：7 家超参缩放公式的统一实证对决（Slides 32–37）

阶跃星辰（StepFun）等团队的专项研究 *Predictable Scale: Part I, Step Law* 对业内 6 种代表性经验公式与自身提出的 **Step Law** 进行了同台精度比拼（以相对损失误差 Relative Error 评估，Slide 33）：

| 缩放律名称 | 考虑数据配方 | 考虑模型稀疏度 | 最优学习率 $\eta_{\text{opt}}$ | 最优批大小 $B_{\text{opt}}$ | 相对损失误差 |
| :--- | :---: | :---: | :--- | :--- | :---: |
| OpenAI Law | ✗ | ✗ | $3.239\times 10^{-3} - 1.395\times 10^{-4}\log(N)$ | $2\times 10^{18}\mathcal{L}^{-4.76190}$ | 9.51‰ |
| Microsoft Law | ✗ | ✗ | $1.3192\times 10^{-5}\, N^{-0.23} D^{-0.32}$ | — | 9.25‰ |
| DeepSeek Law | ✗ | ✗ | $0.3188\, C^{-0.1250}$ | $0.2920\, C^{0.3271}$ | 9.26‰ |
| Porian Law | ✗ | ✗ | $3.7\, N^{-0.36}$ | $0.7576\, N^{0.703}$ | 3.71‰ |
| MiniCPM Law | ✗ | ✗ | — | $2\times 10^{18} / L^{6.24}$ | — |
| MeiTuan Law | ✗ | ✓ | $\lambda \mathcal{L}^{-\alpha}$ | $\lambda_B \mathcal{L}^{-\alpha_B^{-1}}$ | — |
| **Step Law** | **✓** | **✓** | **$1.79\, N^{-0.713} D^{0.307}$** | **$0.58\, D^{0.571}$** | **0.94‰** |

研究在 18 组稠密模型配置（$N \in [2.15\times 10^8, 1.07\times 10^9]$，$D \in [4\times 10^9, 10^{11}]$ tokens）上展开密集二维网格搜索，提炼出三条关键实证观察（Slides 34–37）：

![Slide 36：不同参数量 N 下最优 LR（左）和最优 Batch Size（右）随数据量 D 的变化趋势](/assets/slides/lec11/slide-36.jpg)

1. **观察 1 — 损失地形严格凸性（Slide 35）**：在 $(\log \text{LR}, \log \text{BS})$ 二维平面上，预训练最终损失构成光滑的单谷碗状曲面。沿任意固定 LR 切分 BS 轴，或沿固定 BS 切分 LR 轴，均可唯一、稳定地定位全局极小值；
2. **观察 2 — 变量解耦与缩放趋势（Slide 36）**：
   - **最优 Batch Size 几乎仅由数据量 $D$ 决定**：从 $N = 59\text{M}$ 到 $1\text{B}$ 的所有不同规模散点全部坍缩在一条紧致幂律直线 $B_{\text{opt}} \propto D^{0.571}$ 上；
   - **最优 LR 随 $N$ 衰减、随 $D$ 上升**：公式 $\eta_{\text{opt}} \propto N^{-0.713} D^{0.307}$ 表明固定模型规模 $N$ 时，训练 Token 越多，最优峰值学习率越高。**关键警示（Slide 36）**：这一“最优 LR 随 $D$ 上升”的规律高度依赖 Cosine 调度，切换到 **WSD** 等学习率调度器时往往十分脆弱（参见 InternLM 缩放律研究 Zhou et al., 2026）；
3. **观察 3 — 对 MoE 与异质语料的鲁棒性（Slide 37）**：在激活比例分别为 $N_a/N = 0.27, 0.58, 0.09$ 的三类稀疏 MoE 地形图上，以及在双语语料（Bilingual）、代码融合语料（Code Integration）与代码主导语料（Code-Dominant）上，Step Law 预测点（黄星）均稳落在实测全局最优点（红叉）的核心低损失等高线内。

### 4.2 优化器评测的三大尺度陷阱（Slides 38–41）

斯坦福团队（Kaiyue Wen, David Hall, Tengyu Ma, Percy Liang）的《*Fantastic Pretraining Optimizers and Where to Find Them*》以及工业界失败复盘揭示了评估与缩放优化器时的三类致命混淆因素：

![Slide 40：加速比随模型规模从 130M 到 1.2B 递减，以及 520M 上矩阵优化器与标量优化器的损失对比](/assets/slides/lec11/slide-40.jpg)

1. **陷阱 1：超参数调优偏差（Slide 39）**：
   - 不同优化器的最优超参区域及缩放律截然不同。在 `130M` 模型上，把 `AdamW` 从次优的 `lr = 6e-4` 调优至 `8e-3`，直接就能带来 **$2\times$ 提速**，瞬间抹平与 `Mars`、`Nesterov AdamW` 之间的表观差距；
   - `AdamW` 的最优权重衰减约为 `0.1`，而 `Lion` 的最优权重衰减高达 **`wd ≈ 0.6`**。若套用 AdamW 的默认超参直接横向比较新优化器，结论必然失真。
2. **陷阱 2：显著的规模依赖性与 Chinchilla 倍率衰减（Slides 38 & 40）**：
   - 在极小尺度 **NanoGPT Speedrun（8×H100）** 上，按挂钟时间衡量 `Muon`（`142 ms/step`）大幅领先 `Adam`（`139 ms/step`）、`DistributedShampoo`（`154–179 ms/step`）和 `SOAP`（`301 ms/step`）；
   - 但将评测放到受控的 **$8\times$ Chinchilla 数据比例**下按规模放大时（Slide 38/40）：`Muon` 与 `SOAP` 相对充分调优的 `AdamW` 的样本效率加速比，从 `130M` 处的 **$1.4\times$** 随模型放大（`300M → 520M → 1.2B`）一路萎缩至仅约 **$1.1\times$**！
   - 不过在 `520M` 尺度下，无论 Chinchilla 倍率是 $1\times$ 还是 $8\times$，**矩阵结构类优化器（Muon、SOAP、Kron）** 依然整体稳定领先于 **逐元素标量类优化器（AdamW、Mars、NAdamW）**。
   - **算法研发铁律**：任何优化器或架构创新，必须同时在**总算力 $C$** 与 **Chinchilla 数据倍率 $D/N$** 两个维度上画缩放曲线，严防这两个混淆变量（Confounders）制造小尺度幻觉。
3. **陷阱 2.5：小尺度完美拟合仍可能在大尺度突然发散——Delphi 事故（Slide 41）**：

![Slide 41：Delphi 博客案例 — 小尺度上极其漂亮的 IsoFLOP 缩放律在 1e22 变差并在 1e23 发散崩溃](/assets/slides/lec11/slide-41.jpg)

   - 在 William Held 的 *Delphi* 博客复盘中，团队在 $3\times 10^{18}\sim 3\times 10^{20}$ FLOPs 之间获得了极其光滑的 IsoFLOP 抛物线与严丝合缝的对数拟合直线；
   - 然而在正式外推阶段：留出点 **$10^{21}$** 出现 **0.8%** 偏差，**$10^{22}$** 扩大至 **2.5%** 偏差，冲到 **$10^{23}$ FLOPs** 时训练直接**彻底发散崩溃（Run Diverged）**！
   - 罪魁祸首是将未经充分大尺度验证的 `Cautious AdamC` 与“学习率随批大小平方根缩放（Sqrt batch-size scaling）”强行耦合。团队最终通过修正参数化方式、缩放律与优化器配方才消除发散。

### 4.3 Muon 矩阵优化器：Newton-Schulz 近似正交化的数学机理（Slides 42–43）

**Muon** 专为神经网络中的二维矩阵参数（隐藏层权重矩阵）设计，其完整更新流程如下（Algorithm 2，Slide 42）：

```python
# Algorithm 2: Muon (for 2D matrix-valued parameters θ ∈ R^{m×n})
# Require: learning rate η, momentum μ
B = torch.zeros_like(theta)
for t in range(1, T + 1):
    G = grad_loss(theta)                 # 计算当前梯度 G_t = ∇_θ L_t(θ_{t-1})
    B = mu * B + G                       # 一阶动量累积 B_t = μ B_{t-1} + G_t
    O = newton_schulz_5(B)               # 5 步牛顿-舒尔茨近似正交化: U S V^T -> U V^T
    theta = theta - eta * O              # 沿正交化矩阵方向更新参数
```

![Slide 42：Muon 优化器伪代码（Algorithm 2）与 8xH100 NanoGPT Speedrun 性能图](/assets/slides/lec11/slide-42.jpg)

<div class="formula-card">

<div class="box-label">补全推导 · Newton-Schulz 正交化如何等价于“谱范数最速下降”？</div>

设动量矩阵 $B_t \in \mathbb{R}^{m \times n}$ 的奇异值分解为 $B_t = U \Sigma V^\top$，其中 $\Sigma = \operatorname{diag}(\sigma_1, \dots, \sigma_r)$。

1. **为什么 5 步多项式迭代能把 $\Sigma$ 拉平为 $I$？**
   先归一化矩阵使其奇异值落入 $(0, 1]$：$X_0 = B_t / \|B_t\|_F$。构造奇多项式迭代 $X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k$（最简三阶形式为 $X_{k+1} = \frac{3}{2} X_k - \frac{1}{2} X_k X_k^\top X_k$）。利用 $U^\top U = I, V^\top V = I$，奇异向量 $U, V$ 在迭代中严格保持不变，迭代仅逐元素作用在奇异值上：
   $$X_k = U\,\phi^{(k)}(\Sigma)\,V^\top, \qquad \phi(s) = a s + b s^3 + c s^5$$
   精心选择的系数 $(a, b, c)$ 使不动点 $\phi(s) \approx 1$ 覆盖整个 $(0, 1]$ 区间，仅需 5 次纯 BF16 矩阵乘法（无需昂贵的 GPU SVD 分解），即可将所有非零奇异值拉平至 $1$ 左右，得到极性因子：
   $$O_t = \operatorname{NewtonSchulz5}(B_t) \approx U V^\top$$
2. **与谱范数最速下降及 $\mu\text{P}$ 的深层联系**：
   考虑在**谱范数球** $\|\Delta W\|_* \le \eta$ 约束下最小化一阶损失变化 $\langle B_t, \Delta W \rangle$：
   $$\min_{\|\Delta W\|_* \le \eta} \operatorname{tr}(B_t^\top \Delta W) = \min_{\|\Delta W\|_* \le \eta} \operatorname{tr}\!\left(\Sigma (U^\top \Delta W V)\right)$$
   由 von Neumann 迹不等式，当且仅当 $U^\top \Delta W V = -\eta I$ 即 **$\Delta W = -\eta U V^\top$** 时取得严格最小值！
   - 相比 SGD 容易被少数极大奇异值主导、忽略其余特征方向，Muon 强迫所有有效奇异方向以**等幅步长**更新，天然满足 $\mu\text{P}$ 追求的“谱范数受控的特征学习”。

</div>

**工程实证总结（Slide 43）**：从极小规模的 NanoGPT Speedrun，到 `130M–1.2B` 受控缩放实验，再到 **Kimi K2** 超过 **15T tokens** 的超大规模 MoE 预训练损失曲线（全程平滑收敛、零发散尖峰），尽管剥离超大尺度上的精确加速比仍然困难，但实践已无可置疑地证明 **Muon 在工业级超大规模训练中切实稳定可用**。

---

## 5. 最大更新参数化 $\mu\text{P}$：第一性原理推导与实战边界

如果说 Step Law 是在接受“最优 LR 随宽度漂移”的前提下拟合规律，那么 **$\mu\text{P}$（Maximal Update Parametrization，最大更新参数化）** 则是从源头修改初始化与逐层学习率的宽度缩放律，让最优基础学习率彻底成为**尺度不变量**（Slides 44–58）。

### 5.1 核心承诺与 CerebrasGPT 工业实证（Slides 44–45）

![Slide 44：标准参数化（SP）与 μP 的 LR 跨宽度迁移曲线对比及 Table 2 μP 缩放规则表](/assets/slides/lec11/slide-44.jpg)

对比宽度从 `128` 放大到 `8192` 的训练曲线（Slide 44 左图）：
- **标准实践（Standard Practice, SP）**：宽度每翻倍，最优学习率就向左漂移一截；原本在小宽度处最优的学习率放到大宽度上直接剧烈震荡发散；
- **$\mu\text{P}$**：跨越 64 倍宽度变化，最优基础学习率纹丝不动地锁死在 $\log_2 \text{LR} \approx -10$！

Slide 44 右侧 **Table 2** 给出了按相对宽度倍率 $r = M'/M$ 放大的极简视角：将参数张量按“随模型宽度趋于无穷的维度数”分为**矩阵类（`matrix-like`，两维均随宽度放大，如隐藏层权重）**、**其他类（`others`，至多一维放大，如 Embedding）**以及**输出层（`output`，`lm_head`，由无限维映射到有限词表维）**：

| 超参数类型（Slide 44 Table 2） | 基准模型 $M$ | 宽 $r$ 倍模型 $M' \sim r$ |
| :--- | :---: | :---: |
| AdamW 学习率（`matrix-like`） | $l$ | $l / r$ |
| AdamW 学习率（`others`） | $l$ | $l$ |
| 初始化方差（`matrix-like`） | $\sigma$ | $\sigma / r$ |
| 初始化方差（`others`） | $\sigma$ | $\sigma$ |
| 输出乘子 Multiplier（`output`） | $\tau$ | $\tau / r$ |
| 输出乘子 Multiplier（`others`） | $\tau$ | $\tau$ |

**CerebrasGPT（2023）实证（Slide 45）**：团队按 Chinchilla 配方训练了 `0.1B–13B` 模型，并将 **40M** 小模型上调出的超参通过 $\mu\text{Transfer}$ 零样本迁移至 **2.7B**。相对基准缩放律的偏差曲线（Figure 5）表明：SP 模型在 `111M → 13B` 间存在 $\pm 1\%$ 的剧烈锯齿波动，而 $\mu\text{P}$ 轨迹平滑稳定且损失持续更低。

### 5.2 “婴儿版 $\mu\text{P}$” 完整数学推导：从两条公理到 SGD 与 Adam 法则（Slides 46–50）

本节严格遵循 Greg Yang、James B. Simon 与 Jeremy Bernstein 的极简框架《*A Spectral Condition for Feature Learning*》（Slides 46–50），仅凭随机矩阵谱范数推出整套 $\mu\text{P}$ 规则。

考虑深层线性网络 $h_l = W_l h_{l-1}$，其中第 $l$ 层隐藏状态 $h_l \in \mathbb{R}^{n_l}$，连接权重矩阵 $W_l \in \mathbb{R}^{n_l \times n_{l-1}}$。为了在宽度 $n_l \to \infty$ 时既不发生数值爆炸，也不退化为权重几乎不动、丧失特征学习的“懒惰核极限（NTK）”，$\mu\text{P}$ 立下**两条基本公理**：

- **公理 A1（初始化前向稳定）**：初始化时每个激活坐标 $(h_l)_i = \Theta(1)$，等价于向量欧几里得范数 $\|h_l\|_2 = \Theta(\sqrt{n_l})$；
- **公理 A2（最大特征学习更新）**：单步梯度更新后，每个激活坐标的变化量 $(\Delta h_l)_i = \Theta(1)$，等价于 $\|\Delta h_l\|_2 = \Theta(\sqrt{n_l})$。

<div class="formula-card">

<div class="box-label">补全推导 1 · 由公理 A1 导出初始化标准差 $\sigma_l$（Slide 47）</div>

设权重独立同分布高斯初始化：$W_l \sim \mathcal{N}(0, \sigma_l^2 I_{n_l \times n_{l-1}})$。

1. **随机矩阵谱范数集中律**：由随机矩阵理论（Marcenko-Pastur 边沿界），$W_l$ 的最大奇异值（谱范数 $\|W_l\|_*$）以高概率渐近收敛于：
   $$\|W_l\|_* \to \sigma_l\left(\sqrt{n_{l-1}} + \sqrt{n_l}\right)$$
2. **前向传播上界与归纳条件**：在最坏方向对齐假设下，$\|h_l\|_2 \approx \|W_l\|_* \|h_{l-1}\|_2$。结合归纳假设 $\|h_{l-1}\|_2 = \Theta(\sqrt{n_{l-1}})$ 与目标 $\|h_l\|_2 = \Theta(\sqrt{n_l})$，必须满足：
   $$\|W_l\|_* = \Theta\left(\frac{\sqrt{n_l}}{\sqrt{n_{l-1}}}\right)$$
3. **求解初始化标准差 $\sigma_l$**：令 $\sigma_l(\sqrt{n_{l-1}} + \sqrt{n_l}) = \frac{\sqrt{n_l}}{\sqrt{n_{l-1}}}$，立即解得：
   $$\sigma_l = \frac{\sqrt{n_l}}{\sqrt{n_{l-1}}\left(\sqrt{n_l} + \sqrt{n_{l-1}}\right)} = \Theta\!\left(\frac{1}{\sqrt{n_{l-1}}} \min\!\left(1, \sqrt{\frac{n_l}{n_{l-1}}}\right)\right)$$
   （证明 $\Theta$ 等价性：分母 $\sqrt{n_l} + \sqrt{n_{l-1}} = \Theta(\max(\sqrt{n_l}, \sqrt{n_{l-1}}))$，故 $\frac{\sqrt{n_l}}{\max(\sqrt{n_l}, \sqrt{n_{l-1}})} = \min\!\left(1, \sqrt{\frac{n_l}{n_{l-1}}}\right)$。）
4. **逐层代检验算（记隐藏宽度 $n$，词表大小 $V = \Theta(1)$）**：
   - **输入 Embedding 层**（one-hot 输入，有效扇入 $n_{l-1} = 1$，扇出 $n_l = n$）：$\min(1, \sqrt{n}) = 1 \implies \sigma_E = \Theta(1)$（初始化方差 $1$）；
   - **隐藏层矩阵**（$n_{l-1} = n_l = n$）：$\min(1, 1) = 1 \implies \sigma_{\text{hid}} = \Theta(1/\sqrt{n})$（初始化方差 $1/n$）；
   - **输出读出层 `lm_head`**（$n_{l-1} = n$，$n_l = V = \Theta(1)$）：$\min(1, 1/\sqrt{n}) = 1/\sqrt{n} \implies \sigma_{\text{out}} = \Theta(1/n)$（**初始化方差 $1/n^2$**，比标准初始化 $1/\sqrt{n}$ 额外缩小 $\sqrt{n}$ 倍！）。

</div>

<div class="formula-card">

<div class="box-label">补全推导 2 · 由公理 A2 导出单步更新谱范数、SGD 与 Adam 逐层学习率（Slides 48–49）</div>

一次参数更新 $W_l \leftarrow W_l + \Delta W_l$ 后，第 $l$ 层激活的精确增量展开为三项：

$$\Delta h_l = (W_l + \Delta W_l)(h_{l-1} + \Delta h_{l-1}) - W_l h_{l-1} = \underbrace{W_l \Delta h_{l-1}}_{\text{项 (i)}} + \underbrace{\Delta W_l h_{l-1}}_{\text{项 (ii)}} + \underbrace{\Delta W_l \Delta h_{l-1}}_{\text{项 (iii)}}$$

假定主导项之间无巧合抵消，逐项定标：
- **项 (i)**：由归纳假设 $\|\Delta h_{l-1}\|_2 = \Theta(\sqrt{n_{l-1}})$ 及公理 A1 导出的 $\|W_l\|_* = \Theta(\sqrt{n_l/n_{l-1}})$，自动满足 $\|W_l \Delta h_{l-1}\|_2 = \Theta(\sqrt{n_l})$；
- **项 (ii)（核心条件）**：在反向传播中，单样本线性层梯度为秩-1 外积 $\nabla_{W_l}\ell = \nabla_{h_l}\ell\, h_{l-1}^\top$。因此更新矩阵 $\Delta W_l$ 的右奇异方向与 $h_{l-1}$ 严格对齐，等号精确成立：
  $$\|\Delta W_l h_{l-1}\|_2 = \|\Delta W_l\|_* \|h_{l-1}\|_2 = \|\Delta W_l\|_* \cdot \Theta(\sqrt{n_{l-1}})$$
  为使该项达到且不超过 $\Theta(\sqrt{n_l})$，**单步更新谱范数必须严格满足**：
  $$\|\Delta W_l\|_* = \Theta\!\left(\sqrt{\frac{n_l}{n_{l-1}}}\right)$$
- **项 (iii)**：代入上式立即得 $\|\Delta W_l \Delta h_{l-1}\|_2 \le \|\Delta W_l\|_* \|\Delta h_{l-1}\|_2 = O(\sqrt{n_l})$，同样安全受控。

接下来将 $\|\Delta W_l\|_* = \Theta(\sqrt{n_l/n_{l-1}})$ 分别翻译为 **SGD** 与 **Adam** 的学习率规则：

1. **推导 SGD 学习率 $\eta_l^{\text{SGD}}$（Slide 49）**：
   假设单步更新带来的损失变化 $\Delta \ell = \Theta(1)$。在 SGD 下 $\Delta W_l = -\eta_l \nabla_{W_l}\ell$ 方向共线，且秩-1 矩阵满足 Frobenius 范数等于谱范数（$\|\cdot\|_F = \|\cdot\|_*$），故：
   $$\Delta \ell \approx \Theta\!\left(|\langle \Delta W_l, \nabla_{W_l}\ell \rangle|\right) = \Theta\!\left(\|\Delta W_l\|_F \|\nabla_{W_l}\ell\|_F\right) = \Theta\!\left(\|\Delta W_l\|_* \|\nabla_{W_l}\ell\|_*\right) = \Theta(1)$$
   代入 $\|\Delta W_l\|_* = \Theta(\sqrt{n_l/n_{l-1}})$，解得梯度谱范数 $\|\nabla_{W_l}\ell\|_* = \Theta(\sqrt{n_{l-1}/n_l})$。最后由 $\|\Delta W_l\|_* = \eta_l \|\nabla_{W_l}\ell\|_*$ 两式相除得：
   $$\eta_l^{\text{SGD}} = \frac{\|\Delta W_l\|_*}{\|\nabla_{W_l}\ell\|_*} = \Theta\!\left(\frac{n_l}{n_{l-1}}\right)$$
2. **推导 Adam 学习率 $\eta_l^{\text{Adam}}$（补全 Slide 49–50 跳过步骤）**：
   在 Adam 中，一阶矩被二阶矩开方归一化，梯度张量每个元素的幅度均被拉平至 $\Theta(1)$（即 $|\Delta W_{l,ij}| = \Theta(\eta_l)$）。由于 $\nabla_{W_l}\ell$ 本质上是由激活与反传梯度相干叠加的低秩外积结构，取符号/归一化后的更新矩阵近似保留相干结构 $\Delta W_l \approx -\eta_l \operatorname{sign}(\nabla_{h_l}\ell)\operatorname{sign}(h_{l-1})^\top$。
   计算该 $n_l \times n_{l-1}$ 相干符号矩阵的谱范数：
   $$\|\Delta W_l\|_* = \eta_l \|\operatorname{sign}(\nabla_{h_l}\ell)\|_2 \|\operatorname{sign}(h_{l-1})\|_2 = \Theta\!\left(\eta_l \sqrt{n_l}\,\sqrt{n_{l-1}}\right)$$
   令其等于公理 A2 要求的谱范数目标 $\Theta(\sqrt{n_l / n_{l-1}})$：
   $$\eta_l \sqrt{n_l n_{l-1}} = \Theta\!\left(\sqrt{\frac{n_l}{n_{l-1}}}\right) \implies \eta_l^{\text{Adam}} = \Theta\!\left(\frac{1}{n_{l-1}}\right)$$
   （两边干净消去 $\sqrt{n_l}$！无论扇出维度 $n_l$ 为多少，Adam 的 $\mu\text{P}$ 学习率**只反比于扇入维度 $n_{l-1}$**。）

</div>

#### 为什么标准参数化（SP）在 AdamW 下必然陷入“爆炸 vs 坍缩”两难？

对照 Slide 50 汇总表，SP 与 $\mu\text{P}$ 的本质分歧一目了然：

| 参数化方式 | 初始化标准差 $\sigma_l$ | SGD 学习率 $\eta_l$ | Adam 学习率 $\eta_l$ |
| :--- | :---: | :---: | :---: |
| **标准参数化（SP）** | $\Theta(1/\sqrt{n_{l-1}})$ | $\Theta(1)$ | $\Theta(1)$ |
| **最大更新参数化（$\mu\text{P}$）** | $\Theta\!\left(\frac{1}{\sqrt{n_{l-1}}}\min\!\left(1, \sqrt{\frac{n_l}{n_{l-1}}}\right)\right)$ | $\Theta(n_l / n_{l-1})$ | $\Theta(1 / n_{l-1})$ |

在 SP + AdamW 下放大隐藏宽度 $n \to \infty$ 时会出现不可调和的物理矛盾：
- **若保持全局学习率 $\eta = \Theta(1)$**：隐藏层权重更新每分量幅度为 $\Theta(1)$，与 $n$ 维激活 $h_{l-1}$ 相干相乘后，单输出坐标的增量是 $n$ 个同号量之和，即 $(\Delta h_l)_i = \Theta(n) \to \infty$，几步内直接数值爆炸；
- **若被迫将全局学习率统一压低至 $\eta = \Theta(1/n)$**：隐藏层虽不再爆炸，但有效扇入 $n_{l-1}=1$ 的 **Embedding 层**学习率也被一刀切砍成 $1/n \to 0$，词嵌入彻底停止演化，陷入特征学习坍缩。

### 5.3 Transformer 实战规则（Lingle 2024）与 Coordinate Check（Slides 51–52）

将上述原理映射到完整 Transformer 时，Lucas Dax Lingle 的大规模实证研究《*A Large-Scale Exploration of $\mu$-Transfer*》给出了可直接落地的精确缩放表（Slide 51 Table 2，记隐藏宽 $M$、FFN 宽 $F = 4M$、头数 $H$、头维 $D$、基准宽度 $P$ 与基准学习率 $\alpha$）：

| 参数张量 | 所属 Transformer 模块 | Init Variance ($\Theta$) | Adam LR ($\Theta$) | Init Variance (Exact) | Adam LR (Exact) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| $W^E$ | Embedding（词嵌入） | $1$ | $1$ | $1$ | $\alpha$ |
| $W^{AQ}, W^{AK}, W^{AV}$ | Attention Q/K/V 投影 | $1/M$ | $1/M$ | $1/M$ | $\alpha P / M$ |
| $W^{AO}$ | Attention 输出投影 | $1/(HD)$ | $1/(HD)$ | $1/M$ | $\alpha P / M$ |
| $W^{FI}$ | MLP 上投影（Input） | $1/M$ | $1/M$ | $1/M$ | $\alpha P / M$ |
| $W^{FO}$ | MLP 下投影（Output） | $1/F$ | $1/F$ | $0.25 / M$ | $\alpha P / M$ |
| $W^U$ | Softmax 线性输出头 (`lm_head`) | $1/M^2$ | $1/M$ | $1/M^2$ | $\alpha P / M$ |

**关键修正：为什么 Attention 打分缩放必须改为 $\tau^{-1} = 1/D$ 而非 $1/\sqrt{D}$？**（Slide 51）
- 在初始化时刻，$q, k \in \mathbb{R}^D$ 由独立随机矩阵投影生成，内积 $q^\top k = \sum_{j=1}^D q_j k_j$ 是 $D$ 个独立零均值随机变量之和，波动幅度为 $\Theta(\sqrt{D})$；
- **但在训练进入特征学习阶段后（满足公理 A2）**，$q$ 与 $k$ 学到语义相关性并发生方向对齐，$D$ 个分量变成相干同号叠加，导致 $q^\top k = \Theta(D)$！
- 若继续使用 $1/\sqrt{D}$，随着头维度 $D$ 增长，Attention Logits 将按 $\Theta(\sqrt{D})$ 发散并令 Softmax 迅速饱和。改为 **$\tau^{-1} = 1/D$** 才能确保任意训练步后注意力打分恒定维持 $\Theta(1)$（Lingle 指出，即便固定头维 $D$ 仅放大头数 $H$，是否选用 $1/D$ 在实证上对迁移精度与最终损失仍有显著影响）。

Lingle (2024) 首先在宽度 `128 → 512 → 2048`（每次宽度 $4\times$、参数量 $16\times$）上验证了基础 $\mu\text{P}$ 与加入投影偏置（Projection Biases）的迁移效果（Slide 52 Table 1）：

| 消融配置 | 宽度 $M$ | $2^{-10}$ | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ | $2^{-2}$ | 迁移是否成功 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline $\mu\text{P}$** | 128 | 3.846 | 3.743 | **3.695** | 3.884 | 4.143 | ✓ |
| | 512 | 3.114 | 2.993 | **2.953** | 3.221 | 3.506 | ✓ |
| | 2048 | 2.711 | 2.553 | **2.511** | 2.563 | 3.244 | ✓ |
| **Projection Biases** | 128 | 3.838 | 3.735 | **3.705** | 3.911 | 4.269 | ✓ |
| | 512 | 3.108 | 2.986 | **2.947** | 2.970 | 3.557 | ✓ |
| | 2048 | 2.710 | 2.552 | **2.529** | 2.672 | 3.418 | ✓ |

三个尺度的最小验证损失无一例外精准锚定在 **Base LR $= 2^{-6}$**。

<div class="intuition-box">

<div class="box-label">工程必做体检 · Coordinate Check（坐标检查协议）</div>

正式开训前，不要盲信代码实现了 $\mu\text{P}$。用 5 分钟执行标准坐标检查：
1. 依次实例化宽度 $M \in \{128, 256, 512, 1024\}$ 的同深度模型，固定同一基础学习率跑前 `5–10` 步；
2. 逐层记录 Embedding、Attention QKV、Attention Logits、MLP 中间态、残差输出与 LM Head Logits 的坐标平均绝对值 `mean(abs(h))` 及单步增量 `mean(abs(Δh))`；
3. **合格判据**：所有宽度的曲线在每一步都紧贴在同一水平带（$\Theta(1)$）内；若任一模块随宽度向上漂移（$\propto \sqrt{M}$ 或 $\propto M$）或向下坍缩（$\propto 1/M$），必为该层的初始化方差、学习率分组或 Attention $1/D$ 缩放实现有误。

</div>

### 5.4 $\mu\text{P}$ 的鲁棒性边界与三大破坏场景（Slides 53–57）

现代 LLM 包含多项偏离原始 $\mu\text{P}$ 理论假设的组件（Slide 53）：激活函数（SwiGLU、Squared ReLU）、不同批大小、初始化变体（如 Zero Attention）、**RMSNorm 可学习增益**、**非常规符号优化器（Lion）**与**强权重衰减（Weight Decay）**。Lingle (2024) 的压力测试表明，前三类普遍保持鲁棒，而后三类会真实破坏 $\mu\text{P}$ 的跨宽度迁移：

#### 破坏场景 1：RMSNorm 可学习增益（Learnable Gains，Slide 54）

![Slide 54：加入向量或标量 RMSNorm Gains 导致最优 Base LR 跨宽度漂移并损害大模型性能](/assets/slides/lec11/slide-54.jpg)

| 消融配置 | 宽度 $M$ | $2^{-10}$ | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ | $2^{-2}$ | 迁移是否成功 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RMSNorm Gains (Vector)** | 128 | 3.842 | 3.744 | 3.689 | **3.670** | 3.681 | ✗ |
| | 512 | 3.101 | 2.992 | 2.951 | **2.950** | 3.412 | ✗ |
| | 2048 | 2.692 | **2.553** | 2.609 | 2.605 | 3.169 | ✗ |
| **RMSNorm Gains (Scalar)** | 128 | 3.843 | 3.749 | 3.692 | **3.670** | 4.471 | ✗ |
| | 512 | 3.106 | 3.000 | 2.961 | **2.959** | 3.515 | ✗ |
| | 2048 | 2.704 | 2.570 | **2.525** | 2.542 | 3.334 | ✗ |

尽管 RMSNorm 前后的特征坐标设计上都是 $\Theta(1)$，但给一维可学习增益赋予 $\Theta(1)$ 学习率后，Vector 增益的最优 LR 从 $2^{-4}$ 剧烈左移至 $2^{-8}$，Scalar 增益也从 $2^{-4}$ 移至 $2^{-6}$，且在宽度 2048 上最终损失（`2.553` / `2.525`）反而劣于无增益 Baseline $\mu\text{P}$（`2.511`）。**工程解法极其简洁**：在 $\mu\text{P}$ 模型中直接移除 RMSNorm 可学习增益，既恢复完美迁移，又在大模型上获得更优精度。

#### 破坏场景 2：非常规纯符号优化器（Lion，Slide 55）

`Lion` 抛弃了 AdamW 的自适应二阶矩缩放，直接按动量符号更新：$\theta_t \leftarrow \theta_{t-1} - \eta_t(\operatorname{sign}(c_t) + \lambda \theta_{t-1})$（其中 $c_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$）。在标准 $\mu\text{P}$ 规则下测试 `Lion`（Slide 55）：
- 宽度 `128` 最优在第一档（`3.708` vs 第二档 `3.736`）；
- 宽度 `512`（`2.952` vs **`2.947`**）与 `2048`（`2.519` vs **`2.511`**）最优点均右移至第二档（且后两档在高 LR 下爆至 `10.377`），迁移失效（✗）。符号类优化器必须重新核定与动量耦合的谱缩放。

#### 破坏场景 3：强解耦权重衰减（Strong Decoupled Weight Decay = 0.1，Slide 56）

![Slide 56：强解耦权重衰减（0.1）打破 μP 跨宽度迁移，以及 L2 正则化 vs 解耦 Weight Decay 算法差异](/assets/slides/lec11/slide-56.jpg)

课堂明确指出：**强权重衰减（`wd = 0.1`）可能是 $\mu\text{P}$ 在实践中唯一真正棘手的显著失败点**。开启标准解耦权重衰减后（Slide 56）：
- 宽度 `128` 最优在第二档（`3.760`, **`3.679`**, `3.694`）；
- 宽度 `512`（`3.057`, `2.963`, **`2.957`**）与 `2048`（`2.686`, `2.535`, **`2.502`**）最优点发生右移，迁移失效（✗）。

**底层机理与精确修复**：对比 Algorithm 1 中传统 $L_2$ 正则化与解耦权重衰减（SGDW / AdamW）：
- **标准 `AdamW` 解耦衰减**：$\theta_t \leftarrow \theta_{t-1} - \eta_l \lambda \theta_{t-1} - \eta_l \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$。当隐藏层学习率随宽度放大 $r$ 倍而缩为 $\eta_l = \eta_{\text{base}} / r$ 时，若传给优化器的 $\lambda$ 固定为 `0.1`，**实际每步权重衰减率 $\eta_l \lambda$ 会随之莫名缩水 $r$ 倍**（参数半衰期拉长 $r$ 倍，而 Embedding 层衰减率仍保持原样），彻底破坏跨尺度正则化一致性；
- **工程修正（独立权重衰减，Independent Weight Decay）**：将权重衰减项从逐层学习率中完全解耦，改为固定无尺度衰减步长 $\lambda_{\text{ind}} = \eta_{\text{base}} \lambda_{\text{base}}$（或在标准 `AdamW` API 中为隐藏层参数组设置 `weight_decay = r * wd_base`），保证每一步权重按完全相同的比例指数衰减。

#### 终极裁决：SP 崩盘 vs. $\mu\text{P}$ 跨越 5000 倍参数量稳定迁移（Slide 57）

![Slide 57：Table 3 (SP 模型跨宽度发散漂移) 与 Table 4 (μP 模型从 2M 稳定迁移至 10B 参数) 对比](/assets/slides/lec11/slide-57.jpg)

将 Lingle (2024) 的 **Table 3（标准参数化 SP）** 与 **Table 4（大规模 $\mu\text{P}$）** 并排对照，结论极具说服力：

| SP 模型宽度（Table 3） | $2^{-10}$ | $2^{-8}$ | $2^{-6}$ | $2^{-4}$ | $2^{-2}$ | 规律观察 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 128 | 3.841 | 3.757 | **3.706** | 3.879 | 4.030 | 最优 LR $= 2^{-6}$ |
| 512 | 3.013 | **2.967** | 2.987 | 3.383 | 7.403 | 最优左移至 $2^{-8}$；$2^{-2}$ 发散 |
| 2048 | **2.738** | 2.902 | **7.247** | 7.477 | 7.314 | 最优左移至 $2^{-10}$；沿用小模型 $2^{-6}$ 直接崩盘！ |

| 大规模 $\mu\text{P}$ 参数量（Table 4） | 宽度 $M$ | Base LR $= 2^{-8}$ | Base LR $= 2^{-6}$ | Base LR $= 2^{-4}$ | 规律观察 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **2M** | 128 | 3.791 | **3.766** | 3.814 | 精准锚定 $2^{-6}$ |
| **40M** | 512 | 3.016 | **2.983** | 3.004 | 精准锚定 $2^{-6}$ |
| **600M** | 2048 | 2.513 | **2.459** | 2.466 | 精准锚定 $2^{-6}$ |
| **10B** | 8192 | 2.238 | **2.167** | 2.169 | 跨越 **$5000\times$ 参数量** 仍稳锁 $2^{-6}$！ |

尽管 $\mu\text{P}$ 存在 RMSNorm 增益与强权重衰减等边界约束，但相比 SP 在大宽度下极易发散且最优学习率剧烈漂移的不可控性，**采用 $\mu\text{P}$ 初始化与分层学习率仍是工业界显著降低调参风险的高性价比基础架构选择**。

---

## 6. 真实世界缩放工程总览与深度自测练习

<div class="takeaway">

**全讲收束 · 真实缩放实践（Scaling in the Wild）的三大挑战与三类解法（Slide 58）**

| 生产级缩放核心挑战 | 经过工业验证的工程解法 | 代表实践 |
| :--- | :--- | :--- |
| **1. 设定模型架构超参**（宽度、深度、纵横比、MoE 稀疏度） | 固定纵横比做小尺度先导扫描；或引入 **$\mu\text{P}$** 消除宽度带来的激活/更新漂移；MoE 额外拟合稀疏度缩放律 | MiniCPM、Kimi K2、MiniMax-01 |
| **2. 设定优化器超参**（LR、Batch、Weight Decay、优化器选型） | 小尺度网格搜索后二选一：**$\mu\text{P}$ 零样本固定迁移**（注意去 RMSNorm Gain + 独立 WD）或 **幂律外推**（Step Law / DeepSeek）；新优化器务必跨算力与 Chinchilla 倍率验证 | CerebrasGPT、Lingle (2024)、DeepSeek、Step Law、Muon |
| **3. 承担 Chinchilla 扫描的巨大算力开销** | 放弃绑死步数的 Cosine 退火，改用 **WSD / Multi-Step 分段调度**，共享稳定期主干 + 10% 短期分叉退火，将成本由 $O(n^2)$ 压至 $O(n)$ | MiniCPM（WSD）、DeepSeek（80%+10%+10%） |

</div>

---

### 深度推导与工程排错自测

{% details 自测题 1：定量核算 WSD 与 Multi-Step 调度器的算力节省与边际收益 %}

**题目**：某团队拟对单个模型尺寸 $N$ 在 $k = 8$ 个等间距数据锚点 $D_i = 10 i \cdot N$（即 $10N, 20N, \dots, 80N$）上测量完全退火后的验证损失，以拟合 Chinchilla Method 1/3 曲线。记 $C_0 = 6 N (10N) = 60 N^2$ 为最基础单位算力。
1. 若使用传统 Cosine 退火从零独立跑 8 次，总训练算力是多少个 $C_0$？
2. 若改用 MiniCPM 的 WSD 调度器（每条分支退火比例 $\gamma = 10\%$，共享从 $0$ 到 $0.9 \times 80N = 72N$ 的恒定学习率主干，并在 $9N, 18N, \dots, 72N$ 处分叉各自退火 $1N, 2N, \dots, 8N$），总训练算力是多少个 $C_0$？相比 Cosine 节省了多少倍算力？
3. 若进一步改用固定长度退火（假设实证发现只需固定 $L_{\text{decay}} = 4N$ 即可完成充分退火），总算力变为多少？

**完整解析**：

1. **Cosine 独立重训总算力**：
   $$C_{\text{Cosine}} = \sum_{i=1}^{8} i \cdot C_0 = \frac{8 \times 9}{2} C_0 = \mathbf{36\,C_0}$$
2. **WSD 按比例退火（$\gamma = 0.1$）总算力**：
   - 共享主干长度 $72N$，算力为 $7.2\,C_0$；
   - 8 条退火分支长度之和为 $0.1 \times (10N + 20N + \dots + 80N) = 0.1 \times 360N = 36N$，算力为 $3.6\,C_0$；
   - 合计 $C_{\text{WSD}} = 7.2\,C_0 + 3.6\,C_0 = \mathbf{10.8\,C_0}$。
   - **节省倍率**：$36 / 10.8 = \mathbf{3.33\times}$（直接省下 **70%** 的缩放实验集群账单）。
3. **固定长度退火（$L_{\text{decay}} = 4N$）**：
   - 主干需跑到 $80N - 4N = 76N$（算力 $7.6\,C_0$），8 条分支每条 $4N$（合计 $32N$，算力 $3.2\,C_0$），总计 $10.8\,C_0$；当锚点数 $k$ 继续增加（如 $k = 20$）时，固定退火长度严格保持线性 $O(k)$ 增长，优势随 $k$ 进一步扩大。

{% enddetails %}

{% details 自测题 2：全生命周期推理过训练的经济账（含精确数值验算） %}

**题目**：沿用 `cs336-chinchilla` 交互器的 Chinchilla 参数化损失公式 $L(N, D) = 1.69 + 406.4 N^{-0.34} + 410.7 D^{-0.28}$，固定预训练算力预算为 $C_{\text{train}} = 6ND = 10^{23}\text{ FLOPs}$。
1. 分别计算按 $D/N = 20\times$（经典 Chinchilla）与 $D/N = 200\times$（面向部署过训练）训练得到的参数量 $N$、数据量 $D$ 与预测验证损失 $L$；
2. 假设模型上线后全生命周期内共需服务 $T_{\text{serve}} = 50\text{T}$ 推理 tokens，且单位训练与推理 FLOP 折算成本相近（$c_{\text{train}} = c_{\text{infer}}$），计算两种方案的全生命周期总计算量 $C_{\text{total}} = 6ND + 2 N T_{\text{serve}}$ 与总成本降幅。

**完整解析**：

1. **两种训练配置与精确损失**：
   - **$20\times$ 配置**：$120 N_{20}^2 = 10^{23} \implies N_{20} \approx \mathbf{28.87\text{ B}}$，$D_{20} \approx \mathbf{0.58\text{ T tokens}}$。
     $$L_{20} = 1.69 + \frac{406.4}{(2.887\times 10^{10})^{0.34}} + \frac{410.7}{(5.774\times 10^{11})^{0.28}} \approx 1.69 + 0.1112 + 0.2107 = \mathbf{2.0119}$$
   - **$200\times$ 过训练配置**：$1200 N_{200}^2 = 10^{23} \implies N_{200} \approx \mathbf{9.13\text{ B}}$，$D_{200} \approx \mathbf{1.83\text{ T tokens}}$。
     $$L_{200} = 1.69 + \frac{406.4}{(9.129\times 10^{9})^{0.34}} + \frac{410.7}{(1.826\times 10^{12})^{0.28}} \approx 1.69 + 0.1645 + 0.1539 = \mathbf{2.0084}$$
     （在相同预训练算力下，9.13B 过训练模型不仅验证损失比 28.87B 低了 `0.0035`，而且单 Token Decode 权重访存量缩小为原来的 $1/\sqrt{10} \approx 31.6\%$，解码吞吐直接提升 **$3.16\times$**！）
2. **全生命周期总计算量对比（$T_{\text{serve}} = 5 \times 10^{13}$ tokens）**：
   - **$28.87\text{ B}$ 模型**：$C_{\text{total}, 20} = 10^{23} + 2 \times (2.887 \times 10^{10}) \times (5 \times 10^{13}) = 10^{23} + 2.887 \times 10^{24} = \mathbf{2.987 \times 10^{24}\text{ FLOPs}}$；
   - **$9.13\text{ B}$ 过训练模型**：$C_{\text{total}, 200} = 10^{23} + 2 \times (9.129 \times 10^{9}) \times (5 \times 10^{13}) = 10^{23} + 0.913 \times 10^{24} = \mathbf{1.013 \times 10^{24}\text{ FLOPs}}$。
   - **总算力降幅**：$2.987 / 1.013 \approx \mathbf{2.95\times}$——几乎将全生命周期算力账单砍掉三分之二！

{% enddetails %}

{% details 自测题 3：用 $\mu\text{P}$ 谱条件推导解耦权重衰减的尺度失配与独立权重衰减修正 %}

**题目**：在标准 `AdamW` 中，某隐藏层矩阵 $W_l \in \mathbb{R}^{M \times M}$ 按 $\mu\text{P}$ 规则设置初始化标准差 $\sigma_l = \sigma_0 / \sqrt{r}$、学习率 $\eta_l = \eta_{\text{base}} / r$（其中 $r = M / P$ 为相对基准宽度的放大倍率）。若用户直接在 `torch.optim.AdamW` 中为所有参数传入统一的 `weight_decay = λ`（例如 `0.1`），请定量证明为何权重衰减会破坏不同宽度 $r$ 之间的尺度不变性，并写出修正后的逐层参数组配置。

**完整解析**：

1. **标准 `AdamW` 的单步更新方程**：
   $$W_l^{(t)} = (1 - \eta_l \lambda)\,W_l^{(t-1)} - \eta_l \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
2. **计算权重衰减半衰期随宽度倍率 $r$ 的漂移**：
   - **Embedding 层（`others`）**：$\eta_E = \eta_{\text{base}}$，每步保留系数为 $1 - \eta_{\text{base}} \lambda$，经历 $T$ 步后的衰减因子为 $\exp(-T \eta_{\text{base}} \lambda)$，与宽度 $r$ 无关；
   - **隐藏层矩阵（`matrix-like`）**：因 $\eta_l = \eta_{\text{base}} / r$，每步保留系数变为 $1 - \frac{\eta_{\text{base}} \lambda}{r}$，经历相同 $T$ 步后的衰减因子变为：
     $$\left(1 - \frac{\eta_{\text{base}} \lambda}{r}\right)^T \approx \exp\!\left(-\frac{T \eta_{\text{base}} \lambda}{r}\right)$$
   - 当宽度从 $128$ 放大 $16\times$ 至 $2048$ 时，隐藏层所受的有效权重衰减强度骤降为基准模型的 **$1/16$**！同时，结合稳态权重的谱范数平衡条件（权重衰减项 $\eta_l \lambda \|W_l\|_*$ 需与梯度更新项 $\|\Delta W_l\|_*$ 维持相同量级 $\Theta(1)$），$\eta_l \lambda$ 必须与 $r$ 无关（即 $\eta_l \lambda = \Theta(1)$ 随 $r$ 恒定）。
3. **精确修复方案**：
   - **方案 A（使用 PyTorch 标准 `AdamW`）**：将参数分为两组——`others` 参数组（Embedding）设 `lr = lr_base, weight_decay = wd_base`；`matrix-like` 参数组（QKV/Out/MLP/LM Head）设 **`lr = lr_base / r, weight_decay = wd_base * r`**，从而严格保证所有层每步有效衰减率 $\eta_l \lambda_l \equiv \eta_{\text{base}} \lambda_{\text{base}}$；
   - **方案 B（自实现 Independent Weight Decay）**：直接把更新步改写为 $W_l^{(t)} = (1 - \lambda_{\text{ind}})\,W_l^{(t-1)} - \eta_l \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$，使衰减比例 $\lambda_{\text{ind}}$ 彻底独立于逐层学习率 $\eta_l$。

{% enddetails %}

{% details 自测题 4：工业级缩放排错 —— 诊断两起跨尺度迁移失败事故 %}

**题目**：结合本讲 Lingle (2024) 与 `delphi` 案例，快速诊断以下两起真实风格的训练事故并给出最小修复清单：
- **事故 A**：工程师按 Lingle Table 2 写好了 $\mu\text{P}$ Transformer（含 Attention $1/D$ 缩放、独立权重衰减），但在从宽度 `128` 放大到 `2048` 时，发现最优 Base LR 从 $2^{-4}$ 漂移到了 $2^{-8}$，且 Coordinate Check 中 `lm_head` logits 的绝对均值按 $\propto M$ 线性暴涨；
- **事故 B**：团队在 $10^{18}\sim 10^{20}$ FLOPs 范围用 Cosine 调度与新发布的二阶/变体优化器拟合出极完美的 IsoFLOP 曲线，随后直接按 `Sqrt(BS)` 规则放大 LR 并投入 $10^{23}$ FLOPs 正式训练，结果在 15% 进度时 Loss 陡增发散。

**完整解析**：

- **事故 A 根因与修复**：同时命中两处经典实现 Bug：
  1. **保留了 RMSNorm 可学习增益（Slide 54）**：该症状（128 最优 $2^{-4}$、2048 左移至 $2^{-8}$）与 Lingle Table 1 中 `RMSNorm Gains (Vector)` 的失败模式完全吻合。**修复**：关闭所有 RMSNorm 的可学习 `weight`（增益固定为 `1.0`）；
  2. **`lm_head` 缺少 $1/r$ 输出缩放或未按 $1/M^2$ 方差初始化（Slides 08 & 51）**：若 `lm_head` 沿用标准初始化 $1/\sqrt{M}$ 且未对输出 logits 乘以 $1/(M/P)$，更新后 $W^U$ 与宽度 $M$ 的隐藏激活相干内积导致 logits 随 $M$ 线性爆炸。**修复**：令 `lm_head` 初始化方差为 $1/M^2$（或保持 $1/M$ 方差并在前向输出显式除以 $r = M/P$），然后重跑 Coordinate Check 确认每层曲线重合于 $\Theta(1)$。
- **事故 B 根因与修复**（对应 `delphi` 事故与 Wen et al. 警示，Slides 39–41）：
  1. **小尺度高估优化器与错误超参外推规则耦合**：未在中间留出锚点（$10^{21}, 10^{22}$ FLOPs）检验预测误差漂移（如 `delphi` 在 $10^{21}$ 已现 0.8% 偏差、$10^{22}$ 扩至 2.5%），直接盲目跨越 3 个数量级冲向 $10^{23}$ FLOPs，且混用了未经大尺度验证的新优化器与 `Sqrt(BS)` 学习率外推；
  2. **修复协议**：(i) 切换为充分验证的基座配方（$\mu\text{P}$ + 调优后的 `AdamW` 或经大模型验证的 `Muon`）；(ii) 用 WSD / Multi-Step 在 $10^{21}$ 与 $10^{22}$ 处设置**预注册留出校验锚点**，确认实测 BPB 与缩放律预测偏差在可控阈值内，再放行 $10^{23}+$ FLOPs 全量集群训练。

{% enddetails %}
