本指南围绕 **Stanford CS336 Assignment 2: Systems and Parallelism**（Spring 2026, v26.1.3）展开，系统整合单卡性能剖析、激活重计算、Triton FlashAttention-2 核函数、分布式数据并行（DDP）、优化器状态切分（ZeRO-1）、完全分片数据并行（FSDP）、多维并行通信数学建模以及双卡 B200 8B 榜单优化，直接衔接 [Lecture 5](../lec05-gpus-tpus/)、[Lecture 6](../lec06-kernels-triton/)、[Lecture 7](../lec07-parallelism-collectives/) 与 [Lecture 8](../lec08-parallelism-3d/) 的硬件与分布式理论。

---

## 1. 全栈架构、代码结构与六大瓶颈演进

Assignment 2 要求在 [Assignment 1](../asst1-basics/) 的 `cs336_basics` 模型基础上，从零构建 `cs336_systems` 并依次打通六个系统级模块。每个模块对应大模型训练中的一堵核心硬件墙：

| 模块序号 | 核心任务 | 对应硬件瓶颈 | 核心技术杠杆 | 官方验证入口 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | 性能与显存剖析框架 | CUDA 异步执行失真、非 GEMM 访存占比隐蔽 | `torch.cuda.synchronize()`、`nsys` + NVTX、BF16 `autocast`、`memory_viz` | `benchmark.py` + `nsys` 报告 |
| **2** | 激活检查点（Checkpointing） | Autograd 残差显存 $O(N \cdot B \cdot S \cdot d)$ 撑爆单卡 HBM | `torch.compile` 算子融合、`checkpoint` 分段/递归重计算 | `saved_tensors_hooks` + 峰值显存剖析 |
| **3** | FlashAttention-2 Triton 核 | 原生注意力 $S, P \in \mathbb{R}^{N \times N}$ 引发 $\Theta(N^2)$ HBM 读写与 OOM | 片上 SRAM 分块、Online Softmax、仅存线性 $L \in \mathbb{R}^N$、$D$ 向量解耦反向 | `pytest -k test_flash` |
| **4** | 分布式数据并行（DDP） | 逐参数同步发射开销 $P\alpha$ 与通信串行暴露 | `_flatten_dense_tensors`、`post_accumulate_grad_hook` 异步重叠与分桶 | `pytest tests/test_ddp.py` |
| **5** | 优化器状态切分（ZeRO-1） | 每卡冗余持有 $2\times$ 权重大小的 AdamW 一/二阶动量 | `OptimizerStateSharding` 跨 Rank 分片 + 参数步后同步 | `pytest tests/test_sharded_optimizer.py` |
| **6** | 完全分片数据并行（FSDP）与 2D 缩放 | 模型权重在数据并行轴上全量冗余、单轴通信受限 | 2 层前瞻 `All-Gather` + 反向 `Reduce-Scatter` + FP32 主权重 / 低精度通信 + FSDP/TP 2D 配比 | `pytest tests/test_fsdp.py` + 8B B200 榜单 |

### 代码仓库布局与提交规范

官方仓库为 `github.com/stanford-cs336/assignment2-systems`，目录职责明确：

- `cs336-basics/`：官方提供的 Assignment 1 参考实现（含 `cs336_basics/model.py`），根目录 `pyproject.toml` 默认指向该路径；若使用自己的 A1 实现，修改根目录 `pyproject.toml` 的依赖路径即可。通过 `uv run python` 后执行 `import cs336_basics.model` 验证加载。
- `cs336_systems/`：初始为空模块，所有系统优化代码均在此目录下从零实现。
- `tests/*.py` 与 `tests/adapters.py`：官方单元测试通过 `adapters.py` 钩子调用你的实现；提交前需确保完整通过原始测试套件。
- **提交产物**：Gradescope 提交 `writeup.pdf`（所有书面分析、表格与 Nsight/`memory_viz` 截图，建议用 `pandas.DataFrame.to_latex()` 或 `to_typst()` 自动生成表格）与 `code.zip`（运行 `test_and_make_submission.sh` 打包）。

### 基准测试标准模型规格（Table 1）

除第 9 节 8B 榜单外，全文基准与剖析默认采用 `vocab_size = 10,000`、`batch_size = 4`，默认上下文长度 `context_length = 512`（另有说明除外）：

| 模型规格 | `d_model` | `d_ff` | `num_layers` | `num_heads` | `d_head` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **small** | 768 | 3072 | 12 | 12 | 64 |
| **medium** | 1024 | 4096 | 24 | 16 | 64 |
| **large** | 1280 | 5120 | 36 | 20 | 64 |
| **xl** | 2560 | 10240 | 32 | 32 | 80 |
| **10B** | 4608 | 12288 | 50 | 36 | 128 |

---

## 2. GPU 性能剖析、混合精度与显存诊断

在动手重写算子前，必须建立精确的**时间**与**显存**观测基线，避免优化占比不足 1% 的冷路径。

### 2.1 CUDA 异步发射与端到端基准测试（`benchmarking_script`）

PyTorch 的所有 CUDA 调用本质上是**异步入队（Asynchronous Launch）**：CPU 仅通过 CUDA Driver API（`cuLaunchKernel`）将核函数参数推入设备的 CUDA Stream 队列，随即立即返回执行下一行 Python，不等待 GPU 完成计算。

```text
CPU 线程 (Host)  : [torch.matmul] -> [softmax] -> [timeit 读表!]        [synchronize 阻塞等待]
                        \                \                                       ▲
CUDA Stream (GPU): ......[======= GEMM =======][=== Softmax ===]─────────────────┘
                                                                ▲ 真实 GPU 完成时刻
```

<div class="takeaway">

**基准测试四条硬纪律**

1. **高精度计时器**：使用 `timeit.default_timer()`（单调高分辨率时钟），不要使用易受系统时钟校准跳变影响的 `time.time()`。
2. **显式同步**：每次计时的起点与每一步尾部必须调用 `torch.cuda.synchronize()`，强制 CPU 等待当前设备 CUDA Stream 中所有已排队核函数执行完毕。
3. **充分预热（Warm-up $\ge 5$ 步）**：第 1 步会触发 CUDA 上下文初始化、`CUDACachingAllocator` 首次向驱动申请 `cudaMalloc` 显存池、cuBLAS/cuDNN 算法启发式搜索以及 Triton/`torch.compile` 的 JIT 编译；即使仅做 1–2 步预热，显存池碎片重排与缓存冷启动仍会引入显著方差，因此标准实验要求 **5 步预热 + 10 步计时**并报告均值与标准差。
4. **命令行可配置**：基准脚本应通过 CLI 参数灵活切换模型规格、上下文长度、前向/前反向/含优化器步、BF16 混合精度、`torch.compile` 与显存快照开关，方便贯穿全作业复用。

</div>

### 2.2 Nsight Systems（`nsys`）核函数剖析与 NVTX 标记（`nsys_profile`）

Python 内置 `cProfile` 只能观测主机端 CPU 发射时间，无法透视 GPU 核函数执行。NVIDIA Nsight Systems（`nsys`）可同时记录 CPU CUDA API 与 GPU 硬件执行时间线：

```bash
# 基础采集
uv run nsys profile -- python benchmark.py

# 全量采集（含 PyTorch 自动微分 NVTX 标签、CUDA/Python 调用栈与 GPU 硬件利用率）
uv run nsys profile \
  --trace=cuda,cudnn,cublas,osrt,nvtx \
  --pytorch=functions-trace,autograd-shapes-nvtx \
  --cudabacktrace=all \
  --python-backtrace=cuda \
  --gpu-metrics-devices=0 \
  -- python benchmark.py
```

- **剖析开销控制**：`--cudabacktrace=all` 与 `--python-backtrace=cuda` 会在每次 API 调用时展开堆栈，带来显著开销；在不需要定位调用栈的耗时对比中应移除这两个选项。
- **NVTX 范围隔离**：使用 `torch.cuda.nvtx` 标记前向、反向、优化器步以及注意力内部子阶段，并配合 `--nvtx-capture` 过滤掉 Warm-up 阶段；可在基准脚本中直接热替换注意力函数以细粒度观测 `QK^T`、`softmax` 与 `PV`：

```python
import torch.cuda.nvtx as nvtx
import cs336_basics.model

@nvtx.range("scaled dot product attention")
def annotated_scaled_dot_product_attention(Q, K, V, mask=None):
    with nvtx.range("computing attention scores"):
        scores = ...  # Q @ K^T / sqrt(d_k) + mask
    with nvtx.range("computing softmax"):
        probs = ...   # softmax(scores)
    with nvtx.range("final matmul"):
        out = ...     # probs @ V
    return out

cs336_basics.model.scaled_dot_product_attention = annotated_scaled_dot_product_attention
```

- **与 `torch.compile` 的交互**：编译融合会将多个 Python 算子合并为单一 Triton 核，导致原始 Python/NVTX 层级归因变模糊，需要分段开关 `torch.compile` 与 NVTX 以精准拆解耗时。
- **观测要点（对应 `nsys_profile` (a)–(e)）**：在 Nsight 桌面端打开 **Stats System View → CUDA GPU Kernel Summary** 并按 NVTX 范围过滤：
  - 矩阵乘（`cutlass`/`cublasLt` GEMM 核）消耗 99%+ 的 FLOPs，但非 GEMM 的访存受限算子（`softmax`、`RMSNorm`、elementwise `SiLU`/残差加法、张量复制与类型转换）在总时间中占相当高比例；
  - 对比前向推理与含 AdamW 的完整训练步：反向传播激活梯度与权重梯度 GEMM 翻倍，同时 AdamW 引入大量逐参数访存的 elementwise 核函数，进一步拉低纯 GEMM 占比；
  - 在注意力内部，`softmax` 的 FLOPs 远小于 `QK^T` 与 `PV` 矩阵乘，但因为其算术强度极低（需多次读写 $\Theta(N^2)$ 矩阵），在长序列下 `softmax` 耗时与 GEMM 耗时之比远高于二者的 FLOPs 之比。

### 2.3 混合精度硬件原理与精度陷阱（`mixed_precision_accumulation` & `benchmarking_mixed_precision`）

现代 GPU 的 Tensor Core 专为低精度矩阵乘设计：以 **NVIDIA B200** 规格书为例，FP32 峰值算力为 **80 TFLOPS**，而 FP16 / BF16 峰值高达 **2500 TFLOPS**（超过 **$31\times$** 算力红利）。

![BF16 与 FP16 数值格式及动态范围对比](/assets/images/bf16.png)

| 数据格式 | 总位宽 | 符号位 | 指数位（决定动态范围） | 尾数位（决定相对精度） | 最大可表示正数 | 最小正规正数 | 典型风险 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **FP32** | 32 bit | 1 | 8 bit | 23 bit | $\approx 3.4 \times 10^{38}$ | $\approx 1.2 \times 10^{-38}$ | 算力低、显存与带宽开销大 |
| **FP16** | 16 bit | 1 | 5 bit | 10 bit | $65{,}504$ | $\approx 6.1 \times 10^{-5}$ | 小梯度下溢归零（需 Loss Scaling）；大激活/平方和上溢变 `NaN` |
| **BF16** | 16 bit | 1 | 8 bit | 7 bit | $\approx 3.4 \times 10^{38}$ | $\approx 1.2 \times 10^{-38}$ | 与 FP32 同动态范围（无需 Loss Scaling），但有效精度仅约 2–3 位十进制，累加大数吃小数更明显 |

<div class="intuition-box">

**为什么必须用 FP32 累加器？——解析 `mixed_precision_accumulation` 的四组循环**

对 `0.01` 连续累加 1000 次（理论值 `10.0`）：

1. **`FP32 += FP32`**：结果约 `10.0001`（23 位尾数，在 $8 \le s < 16$ 区间内 ULP $= 2^{3-23} = 2^{-20} \approx 9.5 \times 10^{-7} \ll 0.01$）。
2. **`FP16 += FP16`**：结果严重偏低（约 `9.9531`）。不仅 `0.01` 在 FP16 中被舍入为 `0.0099945`，更关键的是当部分和 $s$ 跨过 `8.0` 后，FP16 仅 10 位尾数导致步长 ULP 膨胀到 $2^{3-10} = 2^{-7} = 0.0078125$；每加一次 `0.01` 都会被强行舍入到 `0.0078125`（一次丢掉超过 20% 的增量！），形成**大数吃小数（Swamping）**。
3. **`FP32 += FP16`** 与 **`FP32 += FP16.type(FP32)`**：两者结果几乎一致（约 `9.9945`，误差完全来自被加数 `0.01` 在 FP16 下的初始表示误差，而累加过程本身在 FP32 中零截断）。这就是为什么 Tensor Core 硬件内部执行 **FP16/BF16 乘法 $\to$ FP32 累加**，且混合精度训练必须保留 FP32 主权重与 FP32 归约。

</div>

使用 `torch.autocast(device_type="cuda", dtype=dtype)`（关闭时可用 `contextlib.nullcontext()` 统一代码路径）时，PyTorch 会按算子数值敏感度自动分流精度。以 `benchmarking_mixed_precision` 中的 `ToyModel`（权重初始为 FP32，开启 FP16 `autocast`）为例：

| 模型组件 / 张量 | FP16 `autocast` 下的 `dtype` | 底层原因 |
| :--- | :---: | :--- |
| 模型参数本身（`fc1.weight` 等） | **FP32** | `autocast` 不原地修改权重，仅在算子前向内部临时降精度读取 |
| `ToyModel.fc1` 输出（含 `ReLU`） | **FP16** | `nn.Linear` 属于白名单 GEMM 算子，自动降为 FP16 进 Tensor Core |
| `ToyModel.ln` 输出 | **FP32** | `LayerNorm` 涉及 $\sum x_i^2$ 平方累加、减均值与方差倒数开方，FP16 极易溢出或灾难性抵消，被 `autocast` 强制提升至 FP32 |
| 模型输出 Logits（`fc2` 输出） | **FP16** | `fc2` 将 FP32 输入重新降为 FP16 执行矩阵乘 |
| 损失值（Loss，如 Cross-Entropy） | **FP32** | 交叉熵/归约类损失对动态范围与指数求和敏感，保持 FP32 计算 |
| 参数梯度（`.grad`） | **FP32** | 反向传播结束后累加至与 FP32 主权重匹配的参数 `.grad` 容器中 |

**切换到 BF16 后，LayerNorm 是否仍需 FP32？** 需要。虽然 BF16 拥有 8 位指数，不会像 FP16 那样在计算 $\sum x_i^2$ 时轻易超过 $65{,}504$ 导致上溢，但 BF16 的尾数只有 **7 位**（比 FP16 还短 3 位），在均值与方差的长向量累加、相减与归一化除法中舍入误差更剧烈，因此 `torch.autocast` 在 BF16 下同样强制将 `LayerNorm` / `RMSNorm` 提升至 FP32。随着模型从 `small` 扩展到 `xl` / `10B`，矩阵乘维度增大、算术强度跃升，BF16 混合精度带来的端到端加速比也愈发显著。

### 2.4 PyTorch 显存时间线与残差账本（`memory_profiling`）

利用 PyTorch 显存分配历史记录器可抓取每次 `cudaMalloc`/张量生命周期与完整 Python 调用栈，并拖入 `pytorch.org/memory_viz` 可视化：

```python
# 1. 先完成 warm-up
# 2. 开始记录显存分配历史
torch.cuda.memory._record_memory_history(max_entries=1000000)
# 3. 执行待剖析的前向或完整训练步
...
# 4. 导出快照并停止记录
torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")
torch.cuda.memory._record_memory_history(enabled=None)
```

<div class="formula-card">

**残差流单张激活张量显存精确核算（`memory_profiling` (d)）**

对于 `xl` 模型（`d_model = 2560`, `batch_size = 4`, FP32 占 4 Bytes），残差流激活张量形状为 $(B, S, d_{\text{model}})$，以 MiB（除以 $1024^2 = 1{,}048{,}576$）计：

$$M_{\text{resid}}(S) = \frac{B \times S \times d_{\text{model}} \times 4}{1024^2}\;\text{MiB} = \frac{4 \times S \times 2560 \times 4}{1{,}048{,}576} = \frac{S}{25.6}\;\text{MiB}$$

- 当默认 `context_length = 512`：$M_{\text{resid}}(512) = \frac{4 \times 512 \times 2560 \times 4}{1024^2} = \mathbf{20.00\;\text{MiB}}$；
- 当 `context_length = 128`：$M_{\text{resid}}(128) = \mathbf{5.00\;\text{MiB}}$；
- 当 `context_length = 2048`：$M_{\text{resid}}(2048) = \mathbf{80.00\;\text{MiB}}$。

</div>

**`memory_viz` 与 Nsight 显存剖析观察要点**：
- **时间线形态**：纯前向推理呈阶梯式上升后若未保留计算图则迅速回落（开启 `requires_grad=True` 则阶梯攀升至前向结束）；完整训练步先阶梯上升保存各层激活残差，随后在反向传播中**一边释放前向残差、一边发射参数梯度**（锯齿状下降），最后在 `AdamW.step()` 首次初始化一阶矩 $m$ 与二阶矩 $v$ 时出现明显的永久性台阶抬升。
- **最大单次分配定位（Detail 滑块调至 10%）**：在 `xl` 模型中，Top 10% 的超大分配通常来自两类：一是模型权重（尤其是 FFN 的 $2560 \times 10240$ 矩阵，单张 FP32 占 $100\text{ MiB}$）与词表 Logits 张量 `[4, S, 10000]`；二是在 `S = 2048` 时，每层 32 个注意力头的分数/概率矩阵 `[4, 32, 2048, 2048]`（单张 FP32 即占 $\frac{4 \times 32 \times 2048^2 \times 4}{1024^2} = \mathbf{2048\;\text{MiB} = 2\;\text{GiB}}$！）。
- **单层 `TransformerBlock` 梯度体积校验**：在反向传播中，单层释放全部前向残差（如 `S = 2048` 时约 $3.6\text{ GiB}$），同时新产生的参数梯度总体积严格等于该层权重体积：
  $$\Psi_{\text{block}} = 4 d^2 + 3 d \cdot d_{\text{ff}} + 2 d = 4(2560)^2 + 3(2560)(10240) + 5120 = 104{,}862{,}720 \approx 104.86\text{M}$$
  在 FP32 下单层梯度精确占用 $104{,}862{,}720 \times 4 / 1024^2 \approx \mathbf{400.02\;\text{MiB}}$，与 Nsight 中反向阶段净显存变化量（新分配梯度减去释放残差）严格吻合。

---

## 3. 单卡显存优化：Autograd 残差、算子融合与激活检查点

在扩展到多卡之前，必须先解决单卡上因 Autograd 保留中间张量导致的激活显存爆炸问题。

### 3.1 Autograd 残差观测与 `torch.compile` 算子融合

使用 `torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)` 拦截一次纯 FP32 `RMSNorm`（输入形状 `[4, 512, 2560]`）的前反向过程：

```python
class RMSNorm(nn.Module):
    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x = x * rms
        return self.weight * x
```

- **未融合（Eager 模式）**：因为拆分为 `pow`、`mean`、`rsqrt`、两次 `mul` 五个细粒度算子，Autograd 一口气保存了 **6 个张量**——其中包括 **3 份全尺寸 `[4, 512, 2560]` 激活张量**（`x` 保存两次、`x * rms` 保存一次），以及 2 份 `[4, 512, 1]` 与 1 份 `[2560]` 权重！
- **融合后（`torch.compile(RMSNorm(...))`）**：编译器将整个 `RMSNorm` 合并为单一前向与单一反向原语，保存张量骤减至 **3 个**：仅保留 **1 份全尺寸输入 `[4, 512, 2560]`**、1 份 `[2560]` 权重和 1 份 `[4, 512, 1]` 的 `rms`，且不再持有中间 `grad_fn` 依赖链，激活显存直接削减约 $3\times$。

### 3.2 激活检查点（Activation Checkpointing）原理与显存极值推导

即便用 `torch.compile(block, fullgraph=True)` 融合整个 `xl` 模型的 `TransformerBlock`（`d_model=2560, d_ff=10240, num_heads=16, S=2048, B=4`, FP32）：
- 单层保存的残差仍高达 **$3651.31\;\text{MiB}$**（约 $3.57\;\text{GiB}$）；
- 32 层累加即达 **$114\;\text{GiB}$**（4 层即占 $14605.25\;\text{MiB}$），仅激活值便足以撑爆单卡显存。

`torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)` 通过**时间换空间**打破这一瓶颈：
1. **前向阶段**：仅保存该检查点块入口处的输入张量 `x`，抑制块内所有中间残差的保存（例如 4 层分成两个 2 层检查点后，前向长期保存显存从 `14605.25 MiB` 骤降至 **`160.00 MiB`**，即两份 $80\text{ MiB}$ 的入口输入）。
2. **反向阶段**：反向执行到该块时，从已保存的入口输入**重新运行一次局部前向**以物化该块内部残差，随即完成该块反向传播并立即释放全部局部残差。

<div class="formula-card">

**检查点显存分解与最优策略推导（`gradient_checkpointing` (a) & (b)）**

设模型由 $N$ 个相同的 `TransformerBlock` 串联而成，单层内部残差显存为 $M_{\text{res}}$，层间入口输入检查点显存为 $M_{\text{ckpt}}$（通常 $M_{\text{res}} \gg M_{\text{ckpt}}$）。任意时刻峰值激活显存由**长期保存的检查点输入**与**当前反向正在重算的局部残差**两部分之和决定。

**1. 单次重计算预算（不允许嵌套 `checkpoint`，每 $k$ 层设 1 个检查点）**

共有 $N/k$ 个分段，反向处理某一段时，最多需在显存中同时保存 $\frac{N}{k}$ 个段首检查点输入，外加当前段内 $k$ 层的重算残差：

$$M_{\text{peak}}(k) = \frac{N}{k}\,M_{\text{ckpt}} + k\,M_{\text{res}}$$

对连续松弛变量 $k$ 求导并令导数为零：

$$\frac{\mathrm{d} M_{\text{peak}}}{\mathrm{d} k} = -\frac{N M_{\text{ckpt}}}{k^2} + M_{\text{res}} = 0 \implies k^* = \sqrt{\frac{N \cdot M_{\text{ckpt}}}{M_{\text{res}}}}$$

代入作业 `xl` 参数（$N = 32$，$M_{\text{ckpt}} = 80.00\;\text{MiB}$，$M_{\text{res}} = 3651.31\;\text{MiB}$）：

$$k^* = \sqrt{\frac{32 \times 80.00}{3651.31}} \approx \sqrt{0.7011} \approx \mathbf{0.837} < 1$$

由于 $k$ 须取正整数且函数在 $k \ge k^*$ 单调递增，**$k = 1$（即每个 `TransformerBlock` 单独包裹一层 `checkpoint`）即为非嵌套条件下峰值显存严格最优方案**：

| 分段跨度 $k$ | 长期检查点显存 $\frac{N}{k} M_{\text{ckpt}}$ | 局部重算残差 $k M_{\text{res}}$ | 理论峰值激活显存 |
| :---: | :---: | :---: | :---: |
| **$k = 1$（最优）** | $32 \times 80 = 2.50\;\text{GiB}$ | $1 \times 3.57 = 3.57\;\text{GiB}$ | **$\approx 6.07\;\text{GiB}$**（比无检查点 $114\;\text{GiB}$ 压减 $18.8\times$） |
| $k = 2$ | $16 \times 80 = 1.25\;\text{GiB}$ | $2 \times 3.57 = 7.13\;\text{GiB}$ | $\approx 8.38\;\text{GiB}$ |
| $k = 4$ | $8 \times 80 = 0.63\;\text{GiB}$ | $4 \times 3.57 = 14.26\;\text{GiB}$ | $\approx 14.89\;\text{GiB}$ |

（注：若进一步允许把检查点切入 Block 内部——例如单独对 Attention 与 FFN 分别 checkpoint，相当于增大 $N$、减小单段 $M_{\text{res}}$，可进一步下探峰值，但若要求粒度为整块 `TransformerBlock`，则 $k=1$ 为最优。）

**2. 忽略算力代价时的全局显存最优策略（允许递归嵌套，对应 (a)）**

采用**二叉树递归二分检查点（Recursive Binary Checkpointing）**：对区间 $[l, r)$ 的层序列，先无梯度前向推进至中点 $m = \lfloor (l+r)/2 \rfloor$，仅保存中点输入激活 $x_m$，再分别对左半段 $[l, m)$ 与右半段 $[m, r)$ 递归调用 `checkpoint`，直至区间长度为 1 时直接执行单个 Block。

- **峰值激活显存**：递归调用栈深度为 $\lceil \log_2 N \rceil$，每层递归仅额外滞留 1 个检查点输入，叶子处物化 1 个单块残差，故峰值显存为 $\lceil \log_2 N \rceil M_{\text{ckpt}} + M_{\text{res}} = \mathbf{O(\log N)}$（若假设单块残差 $M_{\text{res}}$ 占主导且忽略每检查点微弱开销，长期检查点压缩至仅对数级）。
- **前向重计算复杂度**：由递推式 $T(N) = 2 T(N/2) + \frac{N}{2}$（前半段在左子树反向时需重算一次），解得总前向计算量为 **$\mathbf{O(N \log N)}$**。

</div>

{% details 代码草图：O(log N) 递归二分检查点（Recursive Binary Checkpointing） %}

```python
from torch.utils.checkpoint import checkpoint

def run_recursive_checkpoint(blocks, x):
    """将 blocks 序列按二叉树递归切分，峰值检查点显存 O(log N)，前向重算 O(N log N)。"""
    n = len(blocks)
    if n == 1:
        return blocks[0](x)
    mid = n // 2
    left_blocks, right_blocks = blocks[:mid], blocks[mid:]

    def run_left(inp):
        return run_recursive_checkpoint(left_blocks, inp)

    def run_right(inp):
        return run_recursive_checkpoint(right_blocks, inp)

    x_mid = checkpoint(run_left, x, use_reentrant=False)
    return checkpoint(run_right, x_mid, use_reentrant=False)
```

在反向阶段：先重算右子树 `[mid, n)`，此时左子树 `[0, mid)` 仅保留入口 `x` 与中点 `x_mid`；右子树反向完毕并释放全部局部张量后，再进入左子树递归展开。整个执行过程中同时存活的跨层检查点输入数绝不超过 $\lceil \log_2 N \rceil + 1$。

{% enddetails %}

---

## 4. GPU 核函数与 FlashAttention-2 的 Triton 全栈实现

即便对 `TransformerBlock` 启用 `torch.compile`，注意力层在长序列下仍会触发 OOM。原因在于原生注意力：

$$S = \frac{Q K^\top}{\sqrt{d}}, \qquad P = \text{softmax}(\text{mask}(S)), \qquad O = P V$$

及其标准反向传播：

$$dV = P^\top dO, \quad dP = dO V^\top, \quad dS_i = \big(\text{diag}(P_i) - P_i P_i^\top\big) dP_i, \quad dQ = \frac{dS\,K}{\sqrt{d}}, \quad dK = \frac{dS^\top Q}{\sqrt{d}}$$

必须在 HBM 中显式物化并反复读写尺寸为 $(B, H, N, N)$ 的 $S$ 与 $P$ 矩阵。例如在 `pytorch_attention`（$B=8$，单头，$S=16384$，FP32）下，单张注意力矩阵就高达 $8 \times 16384^2 \times 4\text{ B} = \mathbf{8.59\;\text{GB}}$；再加上前向同时留存的 $S$、掩码、$P$ 以及反向的 $dP, dS$，显存按 **$\Theta(B \cdot S^2)$** 二次方暴涨，即使 `torch.compile` 融合了部分逐元素操作，仍无法自动改写算法以消除全局 HBM 中的 $N \times N$ 物化。

### 4.1 Triton 编程基石：Block Pointer 与 Weighted Sum 完整范式

编写 FlashAttention-2 前，先掌握 Triton 的 **Block Pointer（`tl.make_block_ptr`）** 编程范式（也是 Hopper/Blackwell 架构启用硬件 TMA 异步拷贝的前提）。以作业给出的加权和 `weighted_sum(x, weight) = (weight * x).sum(axis=-1)` 为例：

1. **网格切分与 Program ID**：每个线程块实例通过 `row_tile_idx = tl.program_id(0)` 负责处理连续 `ROWS_TILE_SIZE` 行，循环沿特征维 `D` 以步长 `D_TILE_SIZE` 推进。
2. **`tl.make_block_ptr` 六要素**：
   - `base`：首元素指针（多维批处理时需先加上 `batch_index * stride_b`）；
   - `shape`：全局张量形状，用于自动越界检查；
   - `strides`：各维度步长，禁止硬编码，必须透传 PyTorch 张量的 `.stride()`；
   - `offsets`：当前线程块起始坐标（务必乘以对应 `TILE_SIZE`）；
   - `block_shape`：单次加载/写回的编译期常量分块尺寸（`tl.constexpr`）；
   - `order`：维度按内存步长从大到小（或从主到次，`np.argsort(strides)`）的排列顺序，行主序 2D 张量为 `order=(1, 0)`。
3. **循环推进与边界保护**：使用 `tl.load(ptr, boundary_check=(0, 1), padding_option="zero")` 读入分块，循环末尾必须用重新赋值写法 `ptr = ptr.advance((0, D_TILE_SIZE))` 移动指针。
4. **反向传播的零原子加策略（Two-Stage Reduction）**：
   对 $f(x, w)_i = \sum_j x_{ij} w_j$，链式法则给出：
   $$(\nabla_x \mathcal{L})_{ij} = w_j \cdot (\nabla_f \mathcal{L})_i, \qquad (\nabla_w \mathcal{L})_j = \sum_{i=1}^{n} x_{ij} \cdot (\nabla_f \mathcal{L})_i$$
   计算 $\nabla_x$ 时各行块互相独立，直接写回全局显存；但计算 $\nabla_w$ 需要跨全部行求和。为了避免多个线程块并发写同一地址引发昂贵的 `atomic_add`，每个线程块先在片上归约自己负责的 `ROWS_TILE_SIZE` 行，写入独立缓冲 `partial_grad_weight`（形状 `[n_row_tiles, D]`）的第 `row_tile_idx` 行，核函数结束后在 PyTorch 侧调用 `partial_grad_weight.sum(axis=0)` 完成最终汇总。

### 4.2 FlashAttention-2 前向传播：Online Softmax 数学不变式严格证明

FlashAttention-2 依靠三大支柱彻底消除 $\Theta(N^2)$ HBM 访存：**分块（Tiling）**、**重计算（Recomputation）** 与 **核融合（Operator Fusion）**。

将 $Q \in \mathbb{R}^{N_q \times d}$ 切为 $T_q = \lceil N_q / B_q \rceil$ 个块 $Q_i \in \mathbb{R}^{B_q \times d}$，将 $K, V \in \mathbb{R}^{N_k \times d}$ 切为 $T_k = \lceil N_k / B_k \rceil$ 个块 $K^{(j)}, V^{(j)} \in \mathbb{R}^{B_k \times d}$（隐藏维 $d$ 不切分）。每个 Triton 线程块负责固定的一个 $Q_i$，仅在单层循环 $j = 1, \dots, T_k$ 中依次流式加载 $(K^{(j)}, V^{(j)})$，并在片上 SRAM 维护三个 FP32 状态量 $(m_i^{(j)}, l_i^{(j)}, O_i^{(j)})$：

- 初始化：$O_i^{(0)} = \mathbf{0} \in \mathbb{R}^{B_q \times d}$，$l_i^{(0)} = \mathbf{0} \in \mathbb{R}^{B_q}$，$m_i^{(0)} = -\infty \in \mathbb{R}^{B_q}$；
- 第 $j$ 步更新（Algorithm 1 核心循环）：
  1. $S_i^{(j)} = \frac{1}{\sqrt{d}} Q_i (K^{(j)})^\top \in \mathbb{R}^{B_q \times B_k}$（若 `is_causal=True`，对满足 $q\_idx < k\_idx$ 的位置加上 `-1e6`）；
  2. $m_i^{(j)} = \max\!\big(m_i^{(j-1)},\; \text{rowmax}(S_i^{(j)})\big)$；
  3. $\tilde{P}_i^{(j)} = \exp\!\big(S_i^{(j)} - m_i^{(j)}\big)$；
  4. 令校正因子 $\alpha_i^{(j)} = \exp\!\big(m_i^{(j-1)} - m_i^{(j)}\big) \in (0, 1]$，更新：
     $$l_i^{(j)} = \alpha_i^{(j)} \circ l_i^{(j-1)} + \text{rowsum}(\tilde{P}_i^{(j)}), \qquad O_i^{(j)} = \text{diag}(\alpha_i^{(j)})\, O_i^{(j-1)} + \tilde{P}_i^{(j)} V^{(j)}$$
- 循环结束后一次性归一化并写回全局显存：
  $$O_i = \text{diag}(l_i^{(T_k)})^{-1} O_i^{(T_k)}, \qquad L_i = m_i^{(T_k)} + \log\!\big(l_i^{(T_k)}\big)$$

<div class="formula-card">

**数学归纳法证明 Online Softmax 精确等价性**

假设处理完前 $j-1$ 个 Key 块时满足循环不变式：

$$l_i^{(j-1)} = \sum_{r=1}^{j-1} \text{rowsum}\!\left(e^{S_i^{(r)} - m_i^{(j-1)}}\right), \qquad O_i^{(j-1)} = \sum_{r=1}^{j-1} e^{S_i^{(r)} - m_i^{(j-1)}} V^{(r)}$$

在第 $j$ 步更新运行最大值至 $m_i^{(j)}$ 后，乘以 $\alpha_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}}$ 将历史所有项的基准最大值无损平移至 $m_i^{(j)}$：

$$\begin{aligned}
O_i^{(j)} &= \text{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) \sum_{r=1}^{j-1} e^{S_i^{(r)} - m_i^{(j-1)}} V^{(r)} + e^{S_i^{(j)} - m_i^{(j)}} V^{(j)} \\
&= \sum_{r=1}^{j-1} e^{S_i^{(r)} - m_i^{(j)}} V^{(r)} + e^{S_i^{(j)} - m_i^{(j)}} V^{(j)} = \sum_{r=1}^{j} e^{S_i^{(r)} - m_i^{(j)}} V^{(r)}
\end{aligned}$$

同理 $l_i^{(j)} = \sum_{r=1}^{j} \text{rowsum}(e^{S_i^{(r)} - m_i^{(j)}})$。遍历全部 $T_k$ 块后，记全局行最大值 $M_i = m_i^{(T_k)}$：

$$O_i = \frac{\sum_{r=1}^{T_k} e^{S_i^{(r)} - M_i} V^{(r)}}{\sum_{r=1}^{T_k} \text{rowsum}(e^{S_i^{(r)} - M_i})} = \text{softmax}(S_i) V$$

同时写回的 $L_i$ 严格等于精确 LogSumExp（长度仅 $N_q$，显存 $O(N)$）：

$$L_i = M_i + \log\!\left(\sum_{k=1}^{N_k} e^{S_{ik} - M_i}\right) = \log\!\left(e^{M_i} \sum_{k=1}^{N_k} e^{S_{ik} - M_i}\right) = \log\!\left(\sum_{k=1}^{N_k} e^{S_{ik}}\right)$$

</div>

### 4.3 FlashAttention-2 反向传播：$D$ 向量解耦推导与双遍历 Triton 核

前向仅保存 $(Q, K, V, O, L)$ 而不存 $P$。反向传播时如何避免跨列归约重新计算 Softmax？

<div class="intuition-box">

**核心恒等式：为什么预计算 $D = \text{rowsum}(O \circ dO)$ 能彻底解除跨列耦合？**

在标准反向传播中，Softmax 的 Jacobian 给出第 $i$ 行第 $j$ 列分数梯度：

$$dS_{ij} = \sum_{m=1}^{N_k} \frac{\partial P_{im}}{\partial S_{ij}}\, dP_{im} = \sum_{m=1}^{N_k} P_{im}(\delta_{mj} - P_{ij})\, dP_{im} = P_{ij} \left(dP_{ij} - \sum_{m=1}^{N_k} P_{im}\, dP_{im}\right)$$

括弧内的第二项 $\sum_{m=1}^{N_k} P_{im}\, dP_{im} = \text{rowsum}(P \circ dP)_i$ 看似需要整行 $P_i$ 才能算出，但代入 $dP_{im} = \sum_{r=1}^d dO_{ir} V_{mr}$ 并交换求和次序：

$$\sum_{m=1}^{N_k} P_{im}\, dP_{im} = \sum_{m=1}^{N_k} P_{im} \left(\sum_{r=1}^{d} dO_{ir} V_{mr}\right) = \sum_{r=1}^{d} dO_{ir} \left(\sum_{m=1}^{N_k} P_{im} V_{mr}\right) = \sum_{r=1}^{d} dO_{ir} O_{ir} = \text{rowsum}(O \circ dO)_i \triangleq D_i$$

矩阵形式等价于 $\text{rowsum}(A \circ B) = \text{diag}(AB^\top)$ 与 $P dP^\top = P(dO V^\top)^\top = (PV) dO^\top = O dO^\top$。

**工程意义**：$D \in \mathbb{R}^{N_q}$ 完全只取决于已知的 $O$ 和 $dO$，可在反向开始前用一次 $O(N_q d)$ 归约算出。随后，每个分块 $(i, j)$ 内部仅凭局部的 $Q_i, K^{(j)}, V^{(j)}, dO_i, L_i, D_i$ 即可**完全独立**算出 $P_{ij}$ 与 $dS_{ij}$：

$$S = \frac{QK^\top}{\sqrt{d}}, \quad P_{ij} = \exp(S_{ij} - L_i), \quad dV = P^\top dO, \quad dP = dO V^\top, \quad dS_{ij} = P_{ij}(dP_{ij} - D_i)$$
$$dQ = \frac{dS\,K}{\sqrt{d}}, \qquad dK = \frac{dS^\top Q}{\sqrt{d}}$$

</div>

- **必做要求（`flash_backward`，5 分）**：由于上述 7 条方程已不含任何 Online Softmax 逻辑，可直接用普通 PyTorch 写出上述公式并套上 `@torch.compile` 即可通过 `pytest -k test_flash_backward`。
- **可选高阶优化（Section 4.2.3 Algorithm 2：双遍历 Triton 反向核）**：若将反向写成 Triton 分块核并在榜单上冲击极致速度，不能在单一循环中同时更新全局 $dQ$ 和 $dK, dV$（否则不同线程块会竞争写同一显存区域，被迫使用极慢的 `tl.atomic_add`）。Algorithm 2 采取**两次无冲突扫描**：
  - **Pass 1（外层并行遍历 $j = 1\dots T_k$）**：每线程块常驻 $(K^{(j)}, V^{(j)})$，内层扫过 $i = 1\dots T_q$，在片上 SRAM 累加局部 $dK^{(j)}, dV^{(j)}$，循环结束一次性写回 HBM；
  - **Pass 2（外层并行遍历 $i = 1\dots T_q$）**：每线程块常驻 $(Q_i, dO_i, L_i, D_i)$，内层扫过 $j = 1\dots T_k$，在片上 SRAM 累加局部 $dQ_i$，循环结束一次性写回 HBM。
  虽然多算了一次局部 $S, P$，但彻底消灭了跨线程块同步与原子加，且显存严格保持 $O(N)$。

### 4.4 Triton FlashAttention-2 硬件数据流与五大防踩坑清单

```text
FlashAttention-2 前向核片上数据流（Launch Grid = (cdiv(N_q, B_q), B * H)）：
   HBM 全局显存                               片上 SRAM / 寄存器 (全 FP32 累加)
  +-----------+                              +-----------------------------------------+
  |   Q_i     | ──(加载 1 次，全程驻留)────▶ | Q_i [B_q, d]                            |
  +-----------+                              +-----------------------------------------+
  |   K^(j)   | ──(for j = 1..T_k)────────▶  | S = tl.dot(Q_i, K^T) * scale            |
  |   V^(j)   |   block_ptr.advance(...)     |   (is_causal: 上三角位置加 -1e6)        |
  +-----------+                              | m_new = max(m_i, rowmax(S))             |
                                             | P_tilde = exp(S - m_new)                |
                                             | alpha = exp(m_i - m_new)                |
                                             | l_i = alpha * l_i + rowsum(P_tilde)     |
                                             | O_i = alpha[:, None] * O_i              |
                                             | O_i = tl.dot(P_tilde.to(V_dt), V, acc=O)|
                                             +-----------------------------------------+
  |   O_i     | ◀─(写回 1 次，转为目标精度)─ | O_i = O_i / l_i[:, None]                |
  |   L_i     | ◀─(写回 1 次，FP32)───────── | L_i = m_i + log(l_i)                    |
  +-----------+                              +-----------------------------------------+
```

<div class="takeaway">

**Triton FlashAttention-2 五大高频 Bug 检查清单**

1. **严格满足 `saved_tensors` 形状断言**：`test_flash_forward_pass` 会检查 `o.grad_fn.saved_tensors` 中形状等于 `(B, N_q)` 的张量数量必须**恰好为 1**（即仅存 `L`）。调用 `ctx.save_for_backward(L, Q, K, V, O)`，切勿提前把同形状的辅助张量存进 `saved_tensors`；`is_causal` 用 `ctx.is_causal = is_causal` 挂在 `ctx` 属性上，且 `backward` 必须返回 4 个值 `(dQ, dK, dV, None)`。
2. **FP32 累加器与类型强转规则**：`O_i`、`l_i`、`m_i` 必须全部为 `tl.float32`；在执行 `P_tilde @ V` 前，必须将 `P_tilde` 转换为 `V` 的精度（`P_tilde.to(V_block_ptr.type.element_ty)`）并使用 `O_i = tl.dot(..., acc=O_i)` 累加；写回 `O` 时再转换为 `O_block_ptr.type.element_ty`。
3. **因果掩码 `-1e6` 约定与 `tl.constexpr`**：核函数签名必须声明 `is_causal: tl.constexpr`（使编译期裁剪分支），且对被屏蔽的 `q_idx < k_idx` 元素加上 `-1e6`（而非 `-inf`，可天然规避全掩码行出现 `(-inf) - (-inf) = NaN`）。榜单加速时可进一步**剪枝上三角循环上限** `max_k_tiles = tl.cdiv((q_idx + 1) * B_q, B_k)`，并对完全位于下三角的非对角块跳过掩码比较。
4. **SMEM 容量溢出（`OutOfResources: shared memory`）**：当 `D = 128` 且 `B_q = 128, B_k = 64` 配合流水线 `num_stages = 3` 时，单 Block 共享内存需求易突破 SM 上限（A100 164 KB / H100 & B200 228 KB）。应按 `D` 与精度动态下调 `(B_q, B_k)` 至 `(64, 64)` 或 `(64, 32)`，或降低 `num_stages = 2` 并利用 `@triton.autotune` 搜索。
5. **调试方法**：先完成纯 PyTorch 分块参考实现（`test_flash_forward_pass_pytorch`），再逐行与 Triton 中间张量比对；核内调试使用 `tl.device_print`，尽量避免依赖存在已知 Bug 的 `TRITON_INTERPRET=1`。

</div>

{% details FlashAttention-2 Autograd 封装与 Triton 前向核核心骨架 %}

```python
import triton
import triton.language as tl
import torch

@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    q_tile_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)

    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_idx * stride_qb,
        shape=(N_QUERIES, D), strides=(stride_qq, stride_qd),
        offsets=(q_tile_idx * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D), order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_idx * stride_kb,
        shape=(N_KEYS, D), strides=(stride_kk, stride_kd),
        offsets=(0, 0), block_shape=(K_TILE_SIZE, D), order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_idx * stride_vb,
        shape=(N_KEYS, D), strides=(stride_vk, stride_vd),
        offsets=(0, 0), block_shape=(K_TILE_SIZE, D), order=(1, 0),
    )
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_idx * stride_ob,
        shape=(N_QUERIES, D), strides=(stride_oq, stride_od),
        offsets=(q_tile_idx * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D), order=(1, 0),
    )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_idx * stride_lb,
        shape=(N_QUERIES,), strides=(stride_lq,),
        offsets=(q_tile_idx * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,), order=(0,),
    )

    Q_i = tl.load(Q_block_ptr)
    O_i = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l_i = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m_i = tl.full((Q_TILE_SIZE,), float("-inf"), dtype=tl.float32)

    q_offsets = q_tile_idx * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)[:, None]
    n_k_tiles = tl.cdiv(N_KEYS, K_TILE_SIZE)

    for j in range(n_k_tiles):
        K_j = tl.load(K_block_ptr)
        V_j = tl.load(V_block_ptr)

        S_ij = tl.dot(Q_i, tl.trans(K_j)) * scale
        if is_causal:
            k_offsets = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)[None, :]
            S_ij = tl.where(q_offsets >= k_offsets, S_ij, S_ij - 1e6)

        m_new = tl.maximum(m_i, tl.max(S_ij, axis=1))
        P_tilde = tl.exp(S_ij - m_new[:, None])
        alpha = tl.exp(m_i - m_new)

        l_i = alpha * l_i + tl.sum(P_tilde, axis=1)
        O_i = O_i * alpha[:, None]
        O_i = tl.dot(P_tilde.to(V_block_ptr.type.element_ty), V_j, acc=O_i)
        m_i = m_new

        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    O_i = O_i / l_i[:, None]
    L_i = m_i + tl.log(l_i)
    tl.store(O_block_ptr, O_i.to(O_block_ptr.type.element_ty))
    tl.store(L_block_ptr, L_i)
```

基准测试要求（`flash_benchmarking`）：使用 `triton.testing.do_bench` 在单卡 B200 上，固定 `batch_size = 1`、`is_causal = True`，扫描序列长度 $N \in \{128, 256, \dots, 65536\}$、嵌入维度 $D \in \{16, 32, 64, 128\}$ 与精度 `{bfloat16, float32}` 的笛卡尔积，对比 Triton FA-2 与原生 PyTorch 的前向、反向及端到端延迟。

{% enddetails %}

---

## 5. 分布式数据并行（DDP）：从朴素同步到异步分桶重叠

单卡优化到极限后，需要借助多卡扩展训练吞吐与显存容量。

### 5.1 PyTorch 单机多进程通信基础与基准规范

在单节点多卡环境中，通过 `torch.multiprocessing.spawn` 启动 `world_size` 个进程，每个进程以 `rank`（$0 \dots \text{world\_size}-1$）作为首参进入入口函数，配置 `MASTER_ADDR` / `MASTER_PORT` 后调用 `dist.init_process_group(backend, rank=rank, world_size=world_size)`。

| 分布式术语 | 精确定义 | 示例（2 节点 × 每机 4 卡） |
| :--- | :--- | :--- |
| **Node** | 网络中的一台物理计算节点 | 2 台服务器 |
| **Worker** | 参与分布式训练的一个程序实例（本作业每 Worker 对应 1 进程） | 共 8 个进程 |
| **World Size** | 进程组内的 Worker 总数 | `world_size = 8` |
| **Global Rank** | 进程组内全局唯一编号（`0` 为 Master） | `0, 1, ..., 7` |
| **Local World Size** | 单个物理节点上的局部 Worker 数（单机时等于 World Size） | `local_world_size = 4` |
| **Local Rank** | 单机内的局部编号（用于绑定 `torch.cuda.set_device(local_rank)`） | 每机均为 `0, 1, 2, 3` |

- **通信后端选择**：本地 CPU 调试使用 `"gloo"`；GPU 训练与基准测试必须使用 `"nccl"`，且每个进程需调用 `torch.cuda.set_device(rank)` 或显式指定 `cuda:{rank}` 避免多进程挤占 `cuda:0`。
- **NCCL 基准测试纪律（`distributed_communication_single_node`）**：测试 FP32 张量 `{1MB, 10MB, 100MB, 1GB}` 在 `{2, 4, 6}` 张 GPU 上的 `all_reduce` 耗时时，必须先执行 **5 步以上 NCCL 预热**，每次计时末尾调用 `torch.cuda.synchronize()`（**即便传入 `async_op=False`，`dist.all_reduce` 返回时也仅保证 NCCL 核函数已入队 GPU 流，并不代表传输已完成**），最后可用 `dist.all_gather_object` 收集所有 Rank 的耗时做跨卡统计。小消息（1 MB）受固定启动延迟 $\alpha$ 主导，大消息（100 MB–1 GB）进入带宽受限区，随卡数 $N$ 按 Ring 因子 $2\frac{N-1}{N}$ 缓慢上升后趋近饱和。

### 5.2 DDP 四代演进：消除启动开销与暴露通信

朴素 DDP 流程为：**Rank 0 广播初始权重 $\to$ 将批大小 $n$ 均分为 $n/d$（要求 $d \mid n$）$\to$ 各卡独立前反向 $\to$ `All-Reduce` 平均梯度 $\to$ 各卡同步执行优化器步**。它存在两大缺陷：(1) 每个参数发起独立 `All-Reduce` 产生高额发射延迟 $P\alpha$；(2) 所有通信串行阻塞在反向传播结束之后。

| DDP 演进阶段 | 通信调用次数 / 步 | 通信总字节量 | 计算-通信重叠 | 核心机制与性能特征 |
| :--- | :---: | :---: | :---: | :--- |
| **1. Naïve DDP** | $P$（参数张量数） | $2\Psi$ | 无 | 数百次小张量同步，$P\alpha$ 发射延迟严重拖慢迭代 |
| **2. Minimal Flat DDP** | $1$ | $2\Psi$ | 无 | 用 `torch._utils._flatten_dense_tensors` 拼成单张大张量一次 `All-Reduce` 再 `_unflatten_dense_tensors` 写回；消除启动延迟，但整段通信仍暴露在反向尾部 |
| **3. Overlapped Individual DDP** | $P_{\text{grad}}$ | $2\Psi$ | **有** | 对每个可训练参数注册 `register_post_accumulate_grad_hook`，梯度就绪立即发起 `dist.all_reduce(..., async_op=True)`，并在 `finish_gradient_synchronization()` 统一 `handle.wait()` |
| **4. Bucketed DDP**（工业标准） | $\lceil \text{Size} / B_{\text{mb}} \rceil$ | $2\Psi$ | **最优** | 按参数**逆序**（与反向梯度产出顺序一致）将若干梯度装入固定上限（典型 25 MB）的连续桶，满桶即异步发射，兼顾低启动延迟与深度流水线重叠 |

```text
计算流与 NCCL 通信流异步重叠时间线（Compute Stream vs NCCL Stream）：
Compute Stream  : [Bwd L_n] [Bwd L_{n-1}] [Bwd L_{n-2}] ... [Bwd L_0] | wait() | [div_ & AdamW]
                      │           │             │                         ▲
                      ▼           ▼             ▼                         │
NCCL Comm Stream:   [AllReduce] [AllReduce] [AllReduce] ... [AllReduce]───┘
                                                                    ▲ 仅尾部少量暴露延迟
```

<div class="takeaway">

**DDP 异步 Hook 与测试套件四大工程陷阱（务必连续运行 5 次 `pytest` 排查竞态）**

1. **权重绑定（Tied Weights）去重**：官方测试 `ToyModelWithTiedWeights` 中 `self.fc4.weight = self.fc2.weight` 指向内存中同一个 `nn.Parameter` 实例。反向时 Autograd 在 `AccumulateGrad` 节点累加完两处梯度后**仅触发一次** `post_accumulate_grad_hook`。必须在 `__init__` 中按 `id(p)` 去重，确保每个唯一且 `p.requires_grad` 为 `True` 的参数只注册 **1 个 Hook**，否则会重复发起 `all_reduce` 导致梯度翻倍甚至死锁。
2. **冻结参数的初始化广播**：`ToyModel` 包含 `requires_grad=False` 的随机初始化参数（如冻结 bias）。初始化同步必须对 `module.parameters()`（及 `buffers()`）**全量**从 `rank 0` 执行 `dist.broadcast(..., src=0)`，不能跳过冻结参数；仅在注册梯度同步 Hook 时跳过 `not p.requires_grad`。
3. **绝对禁止在异步通信未完成前原地修改 `param.grad`**：在 Hook 中调用 `handle = dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, async_op=True)` 后，NCCL 通信流正在异步读写该显存地址。**必须在 `finish_gradient_synchronization()` 调用 `handle.wait()` 之后再执行 `p.grad.div_(world_size)`**！（此外，`SUM` 后除以 `world_size` 在 CPU Gloo 与 GPU NCCL 下均完全兼容，避免 Gloo 对 `ReduceOp.AVG` 的兼容性问题。）
4. **`handle.wait()` 的真实语义**：对 CUDA 张量调用 `handle.wait()` 并非让 CPU 干等网络传完，而是确保该通信操作已在 GPU 流间插入事件依赖（Event Sync），使得后续依赖该梯度的 `optimizer.step()` 核函数安全排队在通信完成之后；但做端到端计时时仍须额外调用 `torch.cuda.synchronize()`。

</div>

---

## 6. 零冗余内存优化：ZeRO-1（优化器切分）与 FSDP（ZeRO-3）

DDP 的致命软肋在于**静态状态全量冗余**：以 AdamW 训练参数量为 $\Psi$ 的模型为例，在纯 FP32 下每卡需存权重（$4\Psi$）、梯度（$4\Psi$）与 AdamW 一/二阶动量 $m, v$（$8\Psi$），合计 **$16\Psi$ Bytes**；在混合精度下需存低精度权重（$2\Psi$）、低精度梯度（$2\Psi$）、FP32 主权重（$4\Psi$）与 FP32 $m, v$（$8\Psi$），同样高达 **$16\Psi$ Bytes**。每增加一张卡，静态显存一字节都不会减少。

通过下方交互式显存账本，拖动**模型参数量 $\Psi$** 与**数据并行度 $N_d$** 滑块，对比 DDP、ZeRO-1、ZeRO-2 与 FSDP（ZeRO-3）的单卡静态显存压缩规律：

<div data-widget="cs336-parallel-mem"></div>

- **动手观察 1（ZeRO-1 的常数地板）**：固定 $\Psi = 70\text{ B}$，将 $N_d$ 从 2 拉到 64——DDP 始终死锁在 **1120 GB**；ZeRO-1 虽然砍掉了绝大部分优化器状态，但最终会撞上 **$4\Psi = 280\text{ GB}$** 的参数+梯度地板（混合精度下）；只有开启 **FSDP（ZeRO-3）** 才能将单卡静态显存线性压缩至 $16\Psi / 64 = \mathbf{17.5\;\text{GB}}$，代价是总通信量从 $2\Psi$ 增至 $3\Psi$（$1.5\times$）。
- **动手观察 2（双卡 8B 场景）**：设 $\Psi = 8\text{ B}, N_d = 2$，DDP 需 128 GB（含激活在双卡上极其紧张），FSDP 将静态显存直接腰斩至 **64 GB**，为 32K 长上下文留出关键显存空间。

### 6.1 优化器状态切分（`OptimizerStateSharding`）与标准 ZeRO-1 对比

在 Section 6 中，我们通过继承 `torch.optim.Optimizer` 实现一个通用的优化器状态分片包装器：

1. **构造与参数组钩子**：在 `__init__(self, params, optimizer_cls, **kwargs)` 中初始化状态表（如 `self.rank`、`self.world_size`、`self.local_optimizer`），**必须调用 `super().__init__(params, defaults={})`**。PyTorch 基类构造函数会自动解析 `params`（无论传入迭代器还是 `param_groups` 字典列表）并对每个组调用子类重写的 `add_param_group(param_group)`。
2. **跨 Rank 确定性均衡分配（`add_param_group`）**：
   - 该方法既在初始化时被基类调用，也可能在训练中途（如逐步解冻网络层时）被动态调用。
   - 按 `p.numel()` 贪心将参数分配给当前总元素数最少的 Rank（同时用 `id(p)` 去重防止绑定权重被重复分片）。**所有 Rank 必须按严格相同的确定性遍历顺序执行分配**，从而无需通信即可对每个参数的归属 `owner_rank` 达成全局一致。
   - 仅将归属于当前 Rank 的参数子集组成局部 `local_group`，送入 `self.local_optimizer`（若某参数组本卡分得 0 个参数则安全跳过或建空组）。
3. **局部更新与参数广播（`step`）**：先调用 `loss = self.local_optimizer.step(closure, **kwargs)` 仅更新本卡负责的 $1/N_d$ 参数（及其对应的 AdamW $m, v$ 状态），随后遍历全部全局唯一参数，由各参数的 `owner_rank` 调用 `dist.broadcast(p.data, src=owner_rank)` 将最新权重同步至集群所有 Rank。

| 维度 | 本作业简化版 `OptimizerStateSharding` | 论文标准 ZeRO Stage 1（$P_{os}$，Rajbhandari et al.） |
| :--- | :--- | :--- |
| **优化器状态显存** | $8\Psi / N_d$（纯 FP32）或 $12\Psi / N_d$（含主权重） | 相同（均缩减为 $1/N_d$） |
| **反向梯度通信** | 沿用 DDP 全量 **`All-Reduce`**（$2\Psi$） | 直接使用 **`Reduce-Scatter`**（$\Psi$），每卡只拿回自己负责分片的平均梯度 |
| **步后参数同步** | 逐参数 **`Broadcast`**（总数据量等价于 **`All-Gather`**，约 $\Psi$，且逐张量发射开销高） | 扁平化连续缓冲 **`All-Gather`**（$\Psi$），低启动开销 |
| **每步总通信量** | **$3\Psi$**（比 DDP 多 50% 通信量与额外逐参延迟） | **$2\Psi$**（与原生 DDP 通信总量完全持平，零额外带宽代价） |

### 6.2 完全分片数据并行（`FullyShardedDataParallel` / FSDP）

ZeRO-1 之后，每卡依然冗余保存完整模型权重。FSDP 将权重本身也沿数据并行轴切分，使静态显存彻底降至 $O(\Psi / N_d)$：

```text
FSDP 前向 2 层前瞻预取（2-Layer Lookahead）与反向流水线：
Forward:
  Compute Stream : [AG(L0)] [AG(L1)] [Fwd L0]    [Fwd L1]    [Fwd L2]    [Fwd L3] ...
                                        │           │           │
                                        ▼(释放 W_L0) ▼(释放 W_L1) ▼(释放 W_L2)
  Comm Stream    :                   [AG(L2)]    [AG(L3)]    [AG(L4)]

Backward:
  Compute Stream : ... [Bwd L3]       [Bwd L2]       [Bwd L1]       [Bwd L0] | wait | [AdamW]
                          │ (释放 W_L3)  │ (释放 W_L2)  │              │
                          ▼              ▼              ▼              ▼
  Comm Stream    :    [RS(g_L3)]     [RS(g_L2)]     [RS(g_L1)]     [RS(g_L0)]
```

<div class="takeaway">

**FSDP 核心设计契约（严格对齐 `Problem (fsdp)` 与 `tests/test_fsdp.py`）**

1. **分片对象筛选**：递归遍历 `module`，仅对计算与显存占主导的 **`Linear`** 与 **`Embedding`** 层权重做分片（若第 0 维不能被 `world_size` 整除，进行 1D 展平填充或末尾 Padding 后切分，并记录原始 `orig_shape` 与 `numel`）；对参数量极小的 **`RMSNorm`** 等层保留各卡全量复制（反向仅做梯度 `all_reduce`），避免得不偿失的通信启动延迟。
2. **与 Assignment 1 `AdamW` 无缝兼容**：将分片层的 `weight` 替换为指向本地 $1/N_d$ 切片的 `nn.Parameter`，这样外部标准的 `AdamW(fsdp_model.parameters())` 自动只为本地切片分配一/二阶动量，无需自定义优化器。
3. **2 层前瞻预取（2-Layer Lookahead）与即时释放**：前向中，仅在前两层之前预热发起 `all_gather`；第 $k$ 层前向完成后，**立刻释放第 $k$ 层的完整权重并恢复分片视图，同时异步发起第 $k+2$ 层的 `all_gather`**。反向传播中，每层使用前需重新 `all_gather` 权重（供计算输入梯度），反向算完立刻释放完整权重，并对产生的全量权重梯度发起异步 **`reduce_scatter`**（将平均后的本卡梯度切片写入本地 `param.grad`）。
4. **`compute_dtype` 混合精度通信减半法则**：主权重与优化器更新始终维持 **FP32**；当传入 `compute_dtype`（如 `torch.bfloat16`）时，**先将本地 FP32 权重切片降精度转为 `compute_dtype` 再发起 `all_gather`**（直接将前向与反向的权重通信量减半！）；在计算完成后，将低精度梯度还原回 **FP32** 完成 `reduce_scatter` 与本地累加，确保优化器步始终读取精确的 FP32 `param.grad`。

</div>

**`fsdp_accounting` 峰值显存与重叠验证**：
- 对比 Section 6（ZeRO-1）：在 2 卡 `xl` 模型（约 2.1B 参数，纯 FP32 下全量权重 $4\Psi \approx 8.4\text{ GB}$，全量梯度 $4\Psi \approx 8.4\text{ GB}$）上，忽略瞬态 `all_gather` 预分配缓冲时，FSDP 将每卡常驻权重与常驻梯度进一步各砍半，再节省约 $\frac{N_d - 1}{N_d} \cdot 8\Psi$（2 卡即省 $4\Psi$，FP32 下约半份权重 + 半份梯度；在混合精度含 FP32 主权重下则从 $4\Psi + 12\Psi/N_d$ 降至 $16\Psi/N_d$）。
- 通过 Nsight 观察 2 卡 `xl` 轨迹：若每层 `all_gather` 在前两层计算结束前已落入就绪状态（Compute Stream 无空泡等待 `ncclKernel_AllGather`），则权重通信被完全隐藏；反之若出现明显同步空隙，则说明单卡微批过小或跨卡带宽成为瓶颈——这正是下一节定量建模要回答的核心问题。

---

## 7. 多维并行通信建模与缩放上限完整推导

除数据并行（DP / FSDP）外，大规模训练还涉及**张量并行（TP，沿输入/输出维切分权重矩阵）**、**流水线并行（PP，按层切分阶段）**与**专家并行（EP，切分 MoE 专家）**（延伸阅读见 *TPU Scaling Book* [6] 与 *The Ultra-Scale Playbook* [7]）。本节完整推导 DP、FSDP、TP 及 2D 混合并行（FSDP + TP）的计算-通信临界平衡点。

### 7.1 理想环（Ring）集合通信原语与耗时公式

设集群有 $N$ 台设备（编号 $0 \dots N-1$），全互联，每台设备单向出站（egress）带宽为 $W$（Bytes/s），完整张量大小为 $S$ Bytes。

| 通信原语 | 输入 / 输出状态 | Ring 算法核心步骤（共 $N-1$ 步） | 精确耗时 |
| :--- | :--- | :--- | :---: |
| **Ring All-Gather** | 每卡持有 $x_i$（$S/N$）$\to$ 每卡获得完整 $x$（$S$） | 每步同时向右邻居发 1 块 $S/N$、从左邻居收 1 块 | $\dfrac{N-1}{N}\dfrac{S}{W}$ |
| **Ring Reduce-Scatter** | 每卡持有完整 $x^{(i)}$（$S$）$\to$ 每卡获得规约切片 $y_i$（$S/N$） | 切分为 $N$ 块，第 $t$ 步设备 $i$ 发送 $y_{(i-t)\bmod N}$ 给 $(i+1)\bmod N$，接收 $z_{(i-t-1)\bmod N}$ 并累加到局部和 | $\dfrac{N-1}{N}\dfrac{S}{W}$ |
| **Ring All-Reduce** | 每卡持有完整 $x^{(i)}$（$S$）$\to$ 每卡获得完整规约和 $y$（$S$） | **Reduce-Scatter + All-Gather** 两阶段串联 | $2\dfrac{N-1}{N}\dfrac{S}{W}$ |

<div class="intuition-box">

**为什么不能直接用朴素环传完整张量做 All-Reduce？（`alternate_ring_all_reduce`）**

如果跳过切分，每步 $t = 1 \dots N-1$ 让设备 $i$ 直接向 $(i+1)\bmod N$ 发送完整张量 $x^{((i-t+1)\bmod N)}$（大小 $S$），接收后累加到 $y$：
- 耗时为 **$(N-1)\dfrac{S}{W}$**（因为共 $N-1$ 步，每步每台设备以带宽 $W$ 发送完整体积 $S$）。
- 对比标准 Ring All-Reduce 的 $2\frac{N-1}{N}\frac{S}{W}$，朴素环传输量放大了 **$\frac{N}{2}$ 倍**——卡数越多，效率劣化越呈线性崩塌！分块流水线（Reduce-Scatter + All-Gather）将通信量严格锁死在 $O(1) \cdot S$ 而不随卡数 $N$ 爆炸。

</div>

### 7.2 基准算子：SwiGLU FFN 前向与反向方程

所有后续计算均基于单个 **FP16（2 Bytes/元素）** SwiGLU FFN 层，输入 $x \in \mathbb{R}^{B \times D}$，权重 $W_1, W_2 \in \mathbb{R}^{D \times D_{\text{FF}}}$，$W_3 \in \mathbb{R}^{D_{\text{FF}} \times D}$，加速卡算力 $C$（FLOP/s），仅计矩阵乘（$(A, K) \times (K, C)$ 耗时 $2AKC$ FLOPs）：

- **前向传播（3 个 GEMM，总计 $6 B D D_{\text{FF}}$ FLOPs）**：
  $$x_1 = x W_1, \qquad x_2 = x W_2, \qquad z = f(x_1) * x_2, \qquad y = z W_3$$
- **反向传播（6 个 GEMM，总计 $12 B D D_{\text{FF}}$ FLOPs）**：
  $$\begin{aligned}
  dz &= dy\, W_3^\top, & dx_2 &= dz * f(x_1), & dx_1 &= dz * f'(x_1) * x_2 \\
  dx &= dx_1 W_1^\top + dx_2 W_2^\top, & dW_3 &= z^\top dy, & dW_2 &= x^\top dx_2, \qquad dW_1 = x^\top dx_1
  \end{aligned}$$

### 7.3 DP、FSDP 与 TP 一维缩放上限逐项推导

因为计算与通信可流水重叠，只要满足 **$T_{\text{comm}} \le T_{\text{comp}}$** 系统就处于计算受限（Compute-bound）状态；一旦 $T_{\text{comm}} > T_{\text{comp}}$ 即撞上通信瓶颈。

<div class="formula-card">

**一、数据并行 DP（`data_parallel_calcs`）**

每卡分得批切片 $x^{(i)} \in \mathbb{R}^{(B/N_{\text{DP}}) \times D}$。前向无通信；反向产生局部梯度 $dW_1^{(i)}, dW_2^{(i)}, dW_3^{(i)}$ 后，需对三张权重梯度（总字节数 $S = 3 \times 2 D D_{\text{FF}} = 6 D D_{\text{FF}}$）做 `All-Reduce`：

1. **单卡反向计算时间**：
   $$T_{\text{comp, bwd}}^{\text{DP}} = \frac{12 B D D_{\text{FF}}}{N_{\text{DP}}\, C}$$
2. **反向通信时间**：
   $$T_{\text{comm, bwd}}^{\text{DP}} = 2\,\frac{N_{\text{DP}} - 1}{N_{\text{DP}}}\,\frac{6 D D_{\text{FF}}}{W} = \frac{N_{\text{DP}} - 1}{N_{\text{DP}}}\,\frac{12 D D_{\text{FF}}}{W}$$
3. **计算受限临界点**：令 $T_{\text{comm, bwd}}^{\text{DP}} \le T_{\text{comp, bwd}}^{\text{DP}}$，消去两侧公共正因子 $\frac{12 D D_{\text{FF}}}{N_{\text{DP}}}$：
   $$\frac{N_{\text{DP}} - 1}{W} \le \frac{B}{C} \implies \mathbf{N_{\text{DP}} \le 1 + \frac{B W}{C}} \;\left(\approx \frac{B W}{C}\right)$$

*结构洞察*：$D$ 与 $D_{\text{FF}}$ 完全约去！DP 的可扩展卡数只受**批大小 $B$** 与硬件**带宽-算力比 $W/C$** 控制。

---

**二、完全分片数据并行 FSDP（`fsdp_calcs`）**

每卡持有权重切片 $W_{1,2,3}^{(i)}$（每张大小 $\frac{D D_{\text{FF}}}{N_{\text{FSDP}}}$）。前向先做 1 次三权重 `All-Gather`（$S = 6 D D_{\text{FF}}$）；反向做 1 次三权重 `All-Gather` + 1 次三梯度 `Reduce-Scatter`（总通信等价于 1 次 `All-Reduce`）：

- **前向**：$T_{\text{comp, fwd}} = \dfrac{6 B D D_{\text{FF}}}{N_{\text{FSDP}} C}$，$\;T_{\text{comm, fwd}} = \dfrac{N_{\text{FSDP}} - 1}{N_{\text{FSDP}}}\dfrac{6 D D_{\text{FF}}}{W} \implies \mathbf{N_{\text{FSDP}} \le 1 + \frac{B W}{C}}$；
- **反向**：$T_{\text{comp, bwd}} = \dfrac{12 B D D_{\text{FF}}}{N_{\text{FSDP}} C}$，$\;T_{\text{comm, bwd}} = 2\dfrac{N_{\text{FSDP}} - 1}{N_{\text{FSDP}}}\dfrac{6 D D_{\text{FF}}}{W} \implies \mathbf{N_{\text{FSDP}} \le 1 + \frac{B W}{C}}$。

*结构洞察*：FSDP 前向的计算量与通信量恰好都是反向的一半，因此前向、反向与传统 DP 的**最大不阻塞卡数上限完全相同**！

---

**三、张量并行 TP（`tp_calcs`）**

采用 Megatron 经典配对：**$W_1, W_2$ 列并行**（Column-Parallel）切分输出维，每卡形状 $(D, \frac{D_{\text{FF}}}{N_{\text{TP}}})$；**$W_3$ 行并行**（Row-Parallel）切分输入维，每卡形状 $(\frac{D_{\text{FF}}}{N_{\text{TP}}}, D)$。因为逐元素运算 $z^{(i)} = f(x_1^{(i)}) * x_2^{(i)}$ 在切分维上天然解耦，前向中间省去通信，仅在 $y^{(i)} = z^{(i)} W_3^{(i)}$ 后执行 **1 次 `All-Reduce`**（张量体积 $S = 2BD$ Bytes）。

- **TP 完整反向传播方程（对应 `tp_calcs` (a)）**：给定各卡均持有的完整上游梯度 $dy \in \mathbb{R}^{B \times D}$：
  $$\begin{aligned}
  dz^{(i)} &= dy\, (W_3^{(i)})^\top, & dW_3^{(i)} &= (z^{(i)})^\top dy \\
  dx_2^{(i)} &= dz^{(i)} * f(x_1^{(i)}), & dx_1^{(i)} &= dz^{(i)} * f'(x_1^{(i)}) * x_2^{(i)} \\
  dW_2^{(i)} &= x^\top dx_2^{(i)}, & dW_1^{(i)} &= x^\top dx_1^{(i)} \\
  dx^{(i)} &= dx_1^{(i)} (W_1^{(i)})^\top + dx_2^{(i)} (W_2^{(i)})^\top, & dx &= \text{all-reduce}\!\left(\{dx^{(i)}\}_{i=0}^{N_{\text{TP}}-1}\right)
  \end{aligned}$$
  可见反向传播也恰好只需 **1 次 `All-Reduce`**（作用于 $dx$，同样为 $2BD$ Bytes），而三张分片权重梯度 $dW_{1,2,3}^{(i)}$ 均在本地直接算出，无需额外同步！

- **通信与计算平衡点**：
  - 单卡计算时间：前向 $T_{\text{comp, fwd}} = \dfrac{6 B D D_{\text{FF}}}{N_{\text{TP}} C}$，反向 $T_{\text{comp, bwd}} = \dfrac{12 B D D_{\text{FF}}}{N_{\text{TP}} C}$；
  - 通信时间（前向与反向相同）：$T_{\text{comm}} = 2\dfrac{N_{\text{TP}} - 1}{N_{\text{TP}}}\dfrac{2 B D}{W} = \dfrac{N_{\text{TP}} - 1}{N_{\text{TP}}}\dfrac{4 B D}{W}$；
  - **前向临界点**（更紧）：$\dfrac{N_{\text{TP}} - 1}{N_{\text{TP}}}\dfrac{4 B D}{W} \le \dfrac{6 B D D_{\text{FF}}}{N_{\text{TP}} C} \implies \mathbf{N_{\text{TP}} \le 1 + \frac{3 D_{\text{FF}} W}{2 C}}$；
  - **反向临界点**：$\dfrac{N_{\text{TP}} - 1}{N_{\text{TP}}}\dfrac{4 B D}{W} \le \dfrac{12 B D D_{\text{FF}}}{N_{\text{TP}} C} \implies \mathbf{N_{\text{TP}} \le 1 + \frac{3 D_{\text{FF}} W}{C}}$。

*结构洞察*：$B$ 与 $D$ 完全约去！TP 的扩展上限与 Batch Size 无关，只取决于模型宽度 **$D_{\text{FF}}$** 与节点内高带宽 $W$。

</div>

### 7.4 二维混合并行（FSDP + TP）最优扩展上限推导（`fsdp_tp_calcs`）

为什么必须组合二维并行？单独拉大 Batch Size 会撞上**临界批大小**（Critical Batch Size）上限——梯度噪声过小会损失 SGD 的隐式正则化并降低样本效率；而单靠模型尺寸又受 [Scaling Laws](../asst3-scaling/) 约束。将 $N = N_{\text{TP}} \cdot N_{\text{FSDP}}$ 台设备排成二维网格 $(i, j)$：
- $W_1, W_2$ 同时沿 $D_{\text{FF}}$（TP 轴）和 $D$（FSDP 轴）双重切分，每卡持有 $W_1^{(i,j)}, W_2^{(i,j)} \in \mathbb{R}^{(D/N_{\text{FSDP}}) \times (D_{\text{FF}}/N_{\text{TP}})}$，$W_3^{(i,j)} \in \mathbb{R}^{(D_{\text{FF}}/N_{\text{TP}}) \times (D/N_{\text{FSDP}})}$；
- 输入沿批维切分 $x^{(j)} \in \mathbb{R}^{(B/N_{\text{FSDP}}) \times D}$。

**考察前向传播**：
1. **单卡计算耗时（(a)）**：
   $$T_{\text{comp}} = \frac{6 B D D_{\text{FF}}}{N_{\text{TP}}\, N_{\text{FSDP}}\, C}$$
2. **两轴各自通信耗时（(b)）**：
   - **FSDP 轴**（对已按 TP 切分后的三张权重做 `All-Gather`，体积 $S_{\text{FSDP}} = \frac{6 D D_{\text{FF}}}{N_{\text{TP}}}$）：
     $$T_{\text{FSDP}} = \frac{N_{\text{FSDP}} - 1}{N_{\text{FSDP}}}\,\frac{6 D D_{\text{FF}}}{N_{\text{TP}}\, W}$$
   - **TP 轴**（对批切分后的激活 $y^{(i,j)} \in \mathbb{R}^{(B/N_{\text{FSDP}}) \times D}$ 做 `All-Reduce`，体积 $S_{\text{TP}} = \frac{2 B D}{N_{\text{FSDP}}}$）：
     $$T_{\text{TP}} = 2\,\frac{N_{\text{TP}} - 1}{N_{\text{TP}}}\,\frac{2 B D}{N_{\text{FSDP}}\, W} = \frac{N_{\text{TP}} - 1}{N_{\text{TP}}}\,\frac{4 B D}{N_{\text{FSDP}}\, W}$$
   当两轴使用独立链路可完全重叠时，总通信时间为：
   $$T_{\text{comm}}^{\text{overlap}} = \max\!\left(\frac{N_{\text{FSDP}} - 1}{N_{\text{FSDP}}}\,\frac{6 D D_{\text{FF}}}{N_{\text{TP}}\, W},\;\; \frac{N_{\text{TP}} - 1}{N_{\text{TP}}}\,\frac{4 B D}{N_{\text{FSDP}}\, W}\right)$$

<div class="formula-card">

**2D 并行最大可扩展卡数 $N = N_{\text{TP}} N_{\text{FSDP}}$ 严格求解（(c) & (d)）**

**情形一：独立网络资源（FSDP 与 TP 通信可重叠，对应 (c)）**

要求 $\max(T_{\text{FSDP}}, T_{\text{TP}}) \le T_{\text{comp}}$，即同时满足两条相互解耦的不等式：

$$\begin{cases}
\dfrac{N_{\text{FSDP}} - 1}{N_{\text{FSDP}}}\dfrac{6 D D_{\text{FF}}}{N_{\text{TP}} W} \le \dfrac{6 B D D_{\text{FF}}}{N_{\text{TP}} N_{\text{FSDP}} C} \implies N_{\text{FSDP}} \le 1 + \dfrac{B W}{C} \\[10pt]
\dfrac{N_{\text{TP}} - 1}{N_{\text{TP}}}\dfrac{4 B D}{N_{\text{FSDP}} W} \le \dfrac{6 B D D_{\text{FF}}}{N_{\text{TP}} N_{\text{FSDP}} C} \implies N_{\text{TP}} \le 1 + \dfrac{3 D_{\text{FF}} W}{2 C}
\end{cases}$$

两上限相乘即得最大总设备数（二次方随 $W/C$ 扩展！）：

$$N \le \left(1 + \frac{B W}{C}\right)\left(1 + \frac{3 D_{\text{FF}} W}{2 C}\right) \approx \frac{3 B D_{\text{FF}} W^2}{2 C^2}$$

---

**情形二：共享同一网络资源（两轴通信不可重叠，耗时相加，对应 (d)）**

要求 $T_{\text{FSDP}} + T_{\text{TP}} \le T_{\text{comp}}$：

$$\frac{N_{\text{FSDP}} - 1}{N_{\text{FSDP}}}\,\frac{6 D D_{\text{FF}}}{N_{\text{TP}} W} + \frac{N_{\text{TP}} - 1}{N_{\text{TP}}}\,\frac{4 B D}{N_{\text{FSDP}} W} \le \frac{6 B D D_{\text{FF}}}{N_{\text{TP}} N_{\text{FSDP}} C}$$

两边同乘 $\dfrac{N_{\text{TP}} N_{\text{FSDP}} W}{2 D}$ 化简为关于 $(N_{\text{FSDP}}, N_{\text{TP}})$ 的线性约束：

$$3 D_{\text{FF}} (N_{\text{FSDP}} - 1) + 2 B (N_{\text{TP}} - 1) \le \frac{3 B D_{\text{FF}} W}{C}$$

移项并记右端常数为 $K \triangleq \dfrac{3 B D_{\text{FF}} W}{C} + 3 D_{\text{FF}} + 2 B$，则 $3 D_{\text{FF}} N_{\text{FSDP}} + 2 B N_{\text{TP}} \le K$。由均值不等式（AM-GM）：

$$2 \sqrt{\big(3 D_{\text{FF}} N_{\text{FSDP}}\big)\big(2 B N_{\text{TP}}\big)} \le 3 D_{\text{FF}} N_{\text{FSDP}} + 2 B N_{\text{TP}} \le K$$

两边平方整理即得精确上界（当且仅当 $3 D_{\text{FF}} N_{\text{FSDP}} = 2 B N_{\text{TP}}$，即 $\dfrac{N_{\text{TP}}^*}{N_{\text{FSDP}}^*} = \dfrac{3 D_{\text{FF}}}{2 B}$ 时取等号）：

$$N = N_{\text{TP}} N_{\text{FSDP}} \le \frac{\left(\dfrac{3 B D_{\text{FF}} W}{C} + 3 D_{\text{FF}} + 2 B\right)^2}{24 B D_{\text{FF}}}$$

在大规模极限（忽略低阶项，等价于 $\frac{N-1}{N} \approx 1$）下：

$$N_{\max}^{\text{shared}} \approx \frac{\left(\frac{3 B D_{\text{FF}} W}{C}\right)^2}{24 B D_{\text{FF}}} = \frac{3 B D_{\text{FF}} W^2}{8 C^2} = \mathbf{\frac{1}{4}\, N_{\max}^{\text{overlap}}}$$

</div>

### 7.5 一维与二维并行缩放结论速查表

| 并行策略 | 阶段 | 单卡计算时间 $T_{\text{comp}}$ | 通信时间 $T_{\text{comm}}$ | 计算受限卡数上限（精确 / 渐近） |
| :--- | :---: | :---: | :---: | :--- |
| **DP** ($N_{\text{DP}}$) | 反向 | $\frac{12 B D D_{\text{FF}}}{N_{\text{DP}} C}$ | $\frac{N_{\text{DP}}-1}{N_{\text{DP}}} \frac{12 D D_{\text{FF}}}{W}$ | $N_{\text{DP}} \le 1 + \frac{B W}{C}$ |
| **FSDP** ($N_{\text{FSDP}}$) | 前向 | $\frac{6 B D D_{\text{FF}}}{N_{\text{FSDP}} C}$ | $\frac{N_{\text{FSDP}}-1}{N_{\text{FSDP}}} \frac{6 D D_{\text{FF}}}{W}$ | $N_{\text{FSDP}} \le 1 + \frac{B W}{C}$ |
| **FSDP** ($N_{\text{FSDP}}$) | 反向 | $\frac{12 B D D_{\text{FF}}}{N_{\text{FSDP}} C}$ | $\frac{N_{\text{FSDP}}-1}{N_{\text{FSDP}}} \frac{12 D D_{\text{FF}}}{W}$ | $N_{\text{FSDP}} \le 1 + \frac{B W}{C}$ |
| **TP** ($N_{\text{TP}}$) | 前向 | $\frac{6 B D D_{\text{FF}}}{N_{\text{TP}} C}$ | $\frac{N_{\text{TP}}-1}{N_{\text{TP}}} \frac{4 B D}{W}$ | $N_{\text{TP}} \le 1 + \frac{3 D_{\text{FF}} W}{2 C}$ |
| **TP** ($N_{\text{TP}}$) | 反向 | $\frac{12 B D D_{\text{FF}}}{N_{\text{TP}} C}$ | $\frac{N_{\text{TP}}-1}{N_{\text{TP}}} \frac{4 B D}{W}$ | $N_{\text{TP}} \le 1 + \frac{3 D_{\text{FF}} W}{C}$ |
| **2D (独立链路)** | 前向 | $\frac{6 B D D_{\text{FF}}}{N C}$ | $\max(T_{\text{FSDP}}, T_{\text{TP}})$ | $N \le \left(1 + \frac{BW}{C}\right)\left(1 + \frac{3 D_{\text{FF}} W}{2 C}\right) \approx \frac{3 B D_{\text{FF}} W^2}{2 C^2}$ |
| **2D (共享链路)** | 前向 | $\frac{6 B D D_{\text{FF}}}{N C}$ | $T_{\text{FSDP}} + T_{\text{TP}}$ | $N \le \frac{(\frac{3 B D_{\text{FF}} W}{C} + 3 D_{\text{FF}} + 2 B)^2}{24 B D_{\text{FF}}} \approx \frac{3 B D_{\text{FF}} W^2}{8 C^2}$ |

---

## 8. 8B 模型双卡 B200 排行榜（Leaderboard）系统优化全景

第 9 节 Leaderboard 要求在 **2 张 B200 GPU** 上，对一个 **8B 参数、32K 上下文长度**的因果语言模型执行完整单步训练（前向 + 交叉熵损失 + 反向 + `AdamW.step()`），保证数值行为与 `cs336_basics` 等价、使用纯自研实现、在空 PyTorch/Triton 缓存下 **10 分钟内**完成编译与评测（`triton.testing.do_bench(train_step, rep=30_000, warmup=10_000)`），并大幅击败 **10 秒** 朴素基线（提交至 `github.com/stanford-cs336/assignment2-systems-leaderboard`）。

### 8.1 8B 榜单配置与显存爆炸解剖

```python
class Config:
    ctx_len = 32768
    vocab_size = 151936
    d_model = 4096
    d_ff = 11008
    num_layers = 34
    num_heads = 32
    torch_dtype = torch.bfloat16
    is_causal = True
    batch_size = 2
```

做一次精确的显存解剖即可看清为何朴素实现瞬间 OOM：

1. **静态参数规模**：Embedding $151936 \times 4096 \approx 0.622\text{B}$，34 层 Transformer（每层 $4 d^2 + 3 d \cdot d_{\text{ff}} \approx 202.38\text{M}$）共 $6.881\text{B}$，LM Head $0.622\text{B}$，总计 **$\Psi \approx 8.13\text{B}$ 参数**。混合精度下完整静态状态 $16\Psi \approx \mathbf{130\;\text{GB}}$，单卡几乎吃满，经双卡 FSDP/TP 切分后静态显存压至 **~65 GB/卡**。
2. **原生注意力爆炸（137.4 GB / 层）**：单层 32 个头的注意力分数矩阵 `[2, 32, 32768, 32768]`（BF16）仅存 1 张即占用 $2 \times 32 \times 32768^2 \times 2\text{ B} = \mathbf{137.4\;\text{GB}}$，彻底超过单卡容量。
3. **全量 Logits 爆炸（19.9 GB 起步）**：输出层 `logits` 形状 `[2, 32768, 151936]`，元素总数 $9.96 \times 10^9$，单张 BF16 张量即占 **$19.9\;\text{GB}$**；若交叉熵将其转 FP32 并保存 Softmax 概率与梯度，单输出头瞬间再吃掉 **60–80 GB** 显存！

### 8.2 榜单通关核心优化杠杆

按收益与优先级组合以下六个系统级优化，既能稳健压入显存红线，又能逼近 B200 Tensor Core 吞吐极限：

1. **完整 Triton FlashAttention-2（前向 + 双遍历 Triton 反向 + 因果块剪枝）**：
   - 彻底消灭 137.4 GB/层的注意力物化，显存降至 $O(N)$；
   - 在前向与反向核中利用 `is_causal=True` **提前截断全屏蔽上三角循环**（算力直接省一半），并将**完全位于下三角的块**与**主对角块**拆分，仅在对角块执行索引比较掩码；
   - 利用 Hopper/Blackwell 架构硬件 **TMA（Tensor Memory Accelerator）**（基于 `tl.make_block_ptr` 与恰当的 `order` / `num_stages`）加速异步 HBM-SMEM 搬运。
2. **分块融合 LM Head + Cross-Entropy（Fused Linear Cross-Entropy）**：
   - 将隐状态 `H`（形状 `[B * S, d_model]`）沿序列维切分为小块（如每次 `chunk_size = 1024` 或 `2048` 个 Token），在自定义 `autograd.Function` 或 Triton 核中逐块计算 `H_chunk @ W_lm^T`、在线 `logsumexp` 与标量损失，并在同一次遍历中**当场算出并累加 `dH_chunk` 与 `dW_lm`**，彻底消除 19.9 GB 全量 Logits 与 40 GB FP32 概率张量的物化。
3. **双卡并行与选择性激活检查点**：
   - 采用双卡 FSDP（配合 BF16 `compute_dtype` 通信减半与 2 层预取）或节点内 NVLink TP 均摊 8.13B 静态权重与优化器状态；
   - 仅在显存仍紧张时，对部分层或 FFN/TransformerBlock 开启**选择性激活检查点**，避免对全部 34 层盲目重算拖慢墙钟时间。
4. **Fused AdamW 与融合归一化/SwiGLU**：
   - 将 AdamW 的一/二阶矩更新、权重衰减与主权重步进融合为单核（或批量多张量融合核），大幅削减优化器阶段的 HBM 往返与核发射次数。
5. **受控的 Triton Autotune 与 `torch.compile` 配置**：
   - 针对 B200 SMEM 容量调优 `(Q_TILE_SIZE, K_TILE_SIZE, num_warps, num_stages)` 与编译参数；但务必牢记**空缓存总运行时限为 10 分钟**，切忌把 `@triton.autotune` 的搜索空间设得过于庞大导致编译超时。

---

## 9. 深度推导与工程自测题库

{% details 自测题 1：FlashAttention-2 片上 SRAM 字节预算核算与编译失败诊断 %}

**题目**：设某 GPU 单 SM 可用 Shared Memory 上限为 164 KB，在 BF16（2 Bytes）精度、$d = 128$ 下实现 FlashAttention-2 前向 Triton 核，设定 `num_stages = 2`（对 $K^{(j)}, V^{(j)}$ 启用软件流水双缓冲）。

1. 当 $B_q = 64, B_k = 64$ 时，估算单个线程块所需的 SRAM 容量，是否满足上限？
2. 若强行改为 $B_q = 128, B_k = 64, \text{num\_stages} = 3$，为何会触发 `OutOfResources: shared memory`？

**解答**：
1. **$B_q = 64, B_k = 64, \text{num\_stages} = 2$**：
   - $Q_i$ 块（BF16）：$64 \times 128 \times 2 = 16\;\text{KB}$；
   - $K^{(j)}, V^{(j)}$ 双缓冲（BF16，2 张 × 2 级）：$2 \times 2 \times (64 \times 128 \times 2) = 64\;\text{KB}$；
   - $S_i^{(j)} / \tilde{P}_i^{(j)}$ 局部块（FP32，可复用）：$64 \times 64 \times 4 = 16\;\text{KB}$；
   - $O_i$ 累加器（FP32，若溢出暂存计入）：$64 \times 128 \times 4 = 32\;\text{KB}$；
   - 总计约 $16 + 64 + 16 + 32 = \mathbf{128\;\text{KB}} < 164\;\text{KB}$，可安全编译并维持良好占用率。
2. **$B_q = 128, B_k = 64, \text{num\_stages} = 3$**：
   - 仅 $Q_i$（32 KB）+ 三缓冲 $K, V$（$2 \times 3 \times 16 = 96\;\text{KB}$）+ $S_i^{(j)}$（$128 \times 64 \times 4 = 32\;\text{KB}$）就已达 $160\;\text{KB}$，加上 $O_i$（64 KB）及归约辅助缓冲直接突破 164 KB 硬件硬上限，导致编译期报错或严重寄存器溢出至本地慢速内存（Local Memory Spilling）。

{% enddetails %}

{% details 自测题 2：Bucketed DDP 桶尺寸（bucket_cap_mb）最优权衡定量分析 %}

**题目**：设模型总梯度体积 $G = 512\;\text{MB}$，反向计算耗时 $T_{\text{bwd}} = 40\;\text{ms}$（假设梯度沿时间均匀产生），单次 `All-Reduce` 固定启动延迟 $\alpha = 0.08\;\text{ms}$，有效 Ring 带宽 $W_{\text{eff}} = 64\;\text{GB/s} = 64\;\text{MB/ms}$。将梯度均分为 $K$ 个桶（每桶 $B = G / K$），对比 $K = 1$（Flat DDP）、$K = 20$（25.6 MB/桶）与 $K = 512$（1 MB/桶）的通信暴露耗时。

**解答**：
单桶传输耗时为 $T_{\text{bucket}}(K) = \alpha + \dfrac{G / K}{W_{\text{eff}}} = 0.08 + \dfrac{8}{K}\;\text{ms}$，全量 $K$ 桶串行总通信时间为 $T_{\text{total}}(K) = 0.08 K + 8\;\text{ms}$：
- **$K = 1$（Flat DDP，512 MB/桶）**：所有梯度凑齐才发，$T_{\text{bucket}} = \mathbf{8.08\;\text{ms}}$ 完整暴露在反向结束后的关键路径上。
- **$K = 20$（25.6 MB/桶，接近 PyTorch 默认 25 MB）**：总通信时间 $0.08 \times 20 + 8 = 9.6\;\text{ms} \ll 40\;\text{ms}$，前 19 桶被计算流水完全掩盖，仅最后 1 桶暴露 $0.08 + 0.40 = \mathbf{0.48\;\text{ms}}$，实现近乎完美重叠。
- **$K = 512$（1 MB/桶）**：固定核启动总开销飙升至 $512 \times 0.08 = 40.96\;\text{ms}$，总通信时间 $48.96\;\text{ms} > T_{\text{bwd}} = 40\;\text{ms}$，通信流自身堵塞反而拖慢整体步长至少 $8.96\;\text{ms}$。

{% enddetails %}

{% details 自测题 3：在具体硬件参数下选择 1D 与 2D 并行配比 %}

**题目**：假设单卡 FP16 算力 $C = 1000\;\text{TFLOPS} = 10^{15}\;\text{FLOP/s}$，单向有效带宽 $W = 100\;\text{GB/s} = 10^{11}\;\text{B/s}$（故 $W/C = 10^{-4}\;\text{B/FLOP}$），训练模型的 SwiGLU 宽度 $D_{\text{FF}} = 16384$，全局批大小（以 Token 计）$B = 65536$。

1. 分别计算纯 FSDP 与纯 TP 在前向不成为通信瓶颈的最大卡数上限；
2. 若采用 2D（FSDP + TP）混合并行，分别估算独立网络与共享网络下的最大可扩展总卡数，以及共享网络下的最优 $(N_{\text{TP}}^*, N_{\text{FSDP}}^*)$ 配比。

**解答**：
1. **一维上限**：
   - 纯 FSDP：$N_{\text{FSDP}}^{\max} = 1 + \frac{B W}{C} = 1 + 65536 \times 10^{-4} \approx \mathbf{7.55}$（最多 7 卡不阻塞）；
   - 纯 TP（前向）：$N_{\text{TP}}^{\max} = 1 + \frac{3 D_{\text{FF}} W}{2 C} = 1 + 1.5 \times 16384 \times 10^{-4} \approx \mathbf{3.46}$（最多 3 卡不阻塞）。
2. **二维上限与最优配比**：
   - 独立链路（可重叠）：$N_{\max}^{\text{overlap}} = 7.55 \times 3.46 \approx \mathbf{26.1}$ 卡（近似 $\frac{3}{2} \times 65536 \times 16384 \times 10^{-8} \approx 16.1$，小规模下 $+1$ 环因子贡献显著）；
   - 共享链路（不可重叠）：代入精确公式 $K = \frac{3 B D_{\text{FF}} W}{C} + 3 D_{\text{FF}} + 2 B = 322{,}122.5 + 49{,}152 + 131{,}072 = 502{,}346.5$，得 $N_{\max}^{\text{shared}} = \frac{K^2}{24 B D_{\text{FF}}} \approx \mathbf{9.79}$ 卡；
   - 共享链路最优分配满足 $3 D_{\text{FF}} N_{\text{FSDP}}^* = 2 B N_{\text{TP}}^* = \frac{K}{2}$：解得 $N_{\text{FSDP}}^* \approx 5.11$、$N_{\text{TP}}^* \approx 1.92$（工程落地取 $N_{\text{FSDP}} = 4, N_{\text{TP}} = 2$ 共 8 卡，严格落在计算受限区内）。

{% enddetails %}
