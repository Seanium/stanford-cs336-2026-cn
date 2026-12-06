本精学指南面向 **Stanford CS336 Assignment 2: Systems & Parallelism** 的核心工程难点与数学推导，将 Lecture 05（GPU 微架构与 Roofline）、Lecture 06（Nsight 剖析与 Triton 核函数）、Lecture 07（集合通信与 DDP/ZeRO）以及 Lecture 08（FSDP/TP/2D 缩放）串联为一套自洽的系统工程方法论。

---

## 1. 系统全栈定位与瓶颈演进地图

Assignment 2 的六个编码与理论模块并非孤立习题，而是针对大语言模型训练过程中依次暴露出的**五大硬件瓶颈**逐层击破：

| 训练阶段瓶颈 | 核心硬件受限原因 | 对应 Assignment 2 模块 | 关键优化杠杆 |
| :--- | :--- | :--- | :--- |
| **1. 测量失真与算子盲区** | CUDA 核函数异步发射导致 CPU 计时失效；非 GEMM 算子访存占比被掩盖 | `benchmarking` + `nsys` + `memory_viz` | `torch.cuda.synchronize()`、`nvtx.range` 隔离、Tensor Core BF16 `autocast` |
| **2. 激活残差显存爆炸** | Autograd 默认保留前向全部中间激活，$O(L \cdot B \cdot S \cdot d)$ 撑爆单卡 HBM | `RMSNorm` 融合 + `Activation Checkpointing` | `torch.compile` 消去细粒度残差；`checkpoint` 分段或递归重计算 |
| **3. 注意力 $\Theta(N^2)$ HBM I/O 墙** | $S, P \in \mathbb{R}^{N \times N}$ 频繁往返 HBM，长序列直接 OOM | **Triton FlashAttention-2**（前向 + 重计算反向） | 片上 SRAM 分块 + Online Softmax + 仅存线性 $L \in \mathbb{R}^{N}$ |
| **4. 多卡梯度通信暴露延迟** | 逐参数同步启动开销大，且通信串行堆积在反向传播之后 | **Flat / Overlapped / Bucketed DDP** | `_flatten_dense_tensors`、反向 Hook 异步 `all_reduce`、分桶流水线重叠 |
| **5. 权重与优化器冗余副本** | DDP 每卡重复持有 $16\Psi$ 字节静态状态（FP32 权重+梯度+AdamW $m,v$） | **ZeRO-1 分片优化器** + **FSDP** + **2D 并行** | 按 Rank 切分状态/权重；前瞻 2 层 `all_gather` + `reduce_scatter`；TP+FSDP 配比 |

---

## 2. 性能剖析、混合精度与激活重计算工程实战

### 2.1 CUDA 异步流与 Nsight 剖析陷阱

在 PyTorch 中调用任何 GPU 算子时，CPU 仅负责通过 CUDA Driver API（`cuLaunchKernel`）将核函数描述符推入当前设备的默认 CUDA Stream，随即返回继续执行下一行 Python 代码：

```text
CPU 线程 (Host) : [PyTorch matmul] -> [PyTorch softmax] -> [timeit 读表!] -> (随后才 synchronize)
                         \                   \
CUDA Stream (GPU): .......[======= GEMM =======][== Softmax ==]
                                                                ^-- 真实 GPU 完成时刻
```

因此，**任何未包裹 `torch.cuda.synchronize()` 的计时测得的只是 CPU 发射延迟（通常数微秒）**。同样在多卡通信基准测试中，即便传入 `async_op=False`，`dist.all_reduce` 在返回时也仅保证 NCCL Kernel 已入队 GPU 流，仍必须在测量尾部显式执行 `torch.cuda.synchronize()`。

此外，基准测试前必须完成 **5 步以上 Warm-up**：第 1 步往往触发 CUDA 上下文初始化、PyTorch CUDACachingAllocator 首次 `cudaMalloc` 显存池扩充、cuBLAS `cublasLtMatmul` 算法启发式搜索，以及 `torch.compile`/Triton 的 JIT 编译。仅预热 1–2 步仍可能因动态形状重编译或缓存池继续分裂而呈现较高方差。

### 2.2 混合精度硬件原语与 LayerNorm/RMSNorm 精度退化

![BF16 与 FP16 数值格式及动态范围对比](/assets/images/bf16.png)

观察 `Problem (mixed_precision_accumulation)` 的四组累加循环即可理解硬件累加器设计规则：
- `FP16 + FP16` 循环 1000 次累加 `0.01` 会显著偏离 `10.0`（实际约 `9.953`）：因为 `0.01` 在 FP16 中无法精确表示，且当部分和增至 `8.0` 以上时，FP16 仅 10 位尾数（ULP 增至 $2^{-7} \approx 0.0078$）造成严重的**大数吃小数舍入截断**；
- `FP32` 累加器直接吸纳 `FP16` 或转为 `FP32` 后累加，由于 23 位尾数的 ULP 远小于 `0.01`，结果精确收敛至接近 `10.0`；
- 在 `torch.autocast(device_type="cuda", dtype=torch.float16)` 中：
  - 模型参数本身仍保存在 **FP32**；
  - `nn.Linear`（`fc1`, `fc2`）自动将输入与权重临时降精度为 **FP16** 调用 Tensor Core，输出为 **FP16**；
  - `nn.LayerNorm`（`ln`）被自动提升至 **FP32** 执行（因为均值/方差计算涉及 $\sum x_i^2$ 的大范围平方累加与小方差开方倒数，FP16 易发生上溢或精度崩溃），因此 `ln` 输出为 **FP32**；
  - `fc2` 再次将输入转为 **FP16** 输出 **FP16** Logits；交叉熵等 Loss 函数通常在 **FP32** 下计算，而反向生成的参数 `.grad` 会还原为与权重一致的 **FP32**。
- 若改用 **BF16**，由于其拥有与 FP32 相同的 8 位指数（不会平方上溢），但尾数更短（仅 7 位），在方差归一化累加与除法中仍容易产生较大舍入误差，因此 `torch.autocast` 依然默认将 LayerNorm/RMSNorm 保留在 **FP32** 中运行。

### 2.3 Autograd 残差、算子融合与检查点显存公式

对于 $N$ 个完全相同的 Transformer Block（设每层保存内部残差显存为 $M_{\text{res}}$，层间输入激活检查点显存为 $M_{\text{ckpt}}$，其中 $M_{\text{res}} \gg M_{\text{ckpt}}$）：
- **无检查点**：同时驻留 $N \cdot M_{\text{res}}$；
- **单层均匀分段（每 $k$ 个 Block 设一个 `checkpoint`，不嵌套）**：反向任意时刻仅重算并物化**1 段**的内部残差，同时需长期保存 $N / k$ 个检查点输入。总峰值激活显存为：
  $$M_{\text{peak}}(k) = \frac{N}{k} M_{\text{ckpt}} + k \cdot M_{\text{res}}$$
  对 $k$ 求导令导数为零得最优分段跨度 $k^* = \sqrt{\frac{N \cdot M_{\text{ckpt}}}{M_{\text{res}}}}$；在本作业 `xl` 配置下，单个块 $M_{\text{res}} = 3651.31\text{ MiB}$，而单个输入 $x \in \mathbb{R}^{4 \times 2048 \times 2560}$（FP32）仅占 $M_{\text{ckpt}} = \frac{4 \times 2048 \times 2560 \times 4}{1024^2} = 80.00\text{ MiB}$！因为 $M_{\text{ckpt}} \ll M_{\text{res}}$，在 $N=32$ 时 $\sqrt{32 \times 80 / 3651.31} \approx 0.84 < 1$，因此**每 1 个 TransformerBlock 设一个检查点（$k=1$）** 即达到非嵌套条件下的单卡峰值显存最优（长期检查点 $31 \times 80\text{ MiB} \approx 2.42\text{ GiB}$ + 局部重算 $3.57\text{ GiB} \approx 6.0\text{ GiB}$，对比未切分 $114\text{ GiB}$ 压缩近 19 倍！）。
- **允许递归嵌套（二叉树二分重计算）**：每层递归将区间对半切分并仅保存中点激活，最大递归深度 $\lceil \log_2 N \rceil$，峰值激活显存降至 **$O(\log N)$**（长期检查点仅 $\log_2 N$ 个输入 + 1 个最底层块残差），而总前向重计算次数代价升至 $O(N \log N)$。

---

## 3. FlashAttention-2 数学推导与 Triton 硬件实现全解

### 3.1 前向传播：Online Softmax 数学不变式推导

令注意力第 $i$ 个 Query 分块 $Q_i \in \mathbb{R}^{B_q \times d}$ 依次扫描 Key/Value 分块 $(K^{(1)}, V^{(1)}), \dots, (K^{(T_k)}, V^{(T_k)})$。前向传播在片上 SRAM 维护三个 FP32 状态：
- 行运行最大值：$m_i^{(j)} = \max\!\left(m_i^{(j-1)}, \text{rowmax}(S_i^{(j)})\right)$
- 行未归一化指数和：$l_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} l_i^{(j-1)} + \text{rowsum}(\tilde{P}_i^{(j)})$，其中 $\tilde{P}_i^{(j)} = \exp(S_i^{(j)} - m_i^{(j)})$
- 行未归一化输出累加器：$O_i^{(j)} = \text{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) O_i^{(j-1)} + \tilde{P}_i^{(j)} V^{(j)}$

**归纳法证明循环不变式**：假设处理完前 $j-1$ 块后满足：

$$l_i^{(j-1)} = \sum_{r=1}^{j-1} \text{rowsum}\!\left(e^{S_i^{(r)} - m_i^{(j-1)}}\right), \quad O_i^{(j-1)} = \sum_{r=1}^{j-1} e^{S_i^{(r)} - m_i^{(j-1)}} V^{(r)}$$

当引入第 $j$ 块并更新最大值至 $m_i^{(j)}$ 时，将前 $j-1$ 块累加和乘以校正因子 $\alpha_i^{(j)} = \exp(m_i^{(j-1)} - m_i^{(j)})$：

$$\alpha_i^{(j)} O_i^{(j-1)} + \tilde{P}_i^{(j)} V^{(j)} = \sum_{r=1}^{j-1} e^{m_i^{(j-1)} - m_i^{(j)}} e^{S_i^{(r)} - m_i^{(j-1)}} V^{(r)} + e^{S_i^{(j)} - m_i^{(j)}} V^{(j)} = \sum_{r=1}^{j} e^{S_i^{(r)} - m_i^{(j)}} V^{(r)}$$

同理由归纳可得 $l_i^{(j)} = \sum_{r=1}^{j} \text{rowsum}(e^{S_i^{(r)} - m_i^{(j)}})$。当全部 $T_k$ 个块遍历结束，令 $M_i = m_i^{(T_k)}$ 为全局行最大值，于是：

$$O_i = \text{diag}(l_i^{(T_k)})^{-1} O_i^{(T_k)} = \frac{\sum_{r=1}^{T_k} e^{S_i^{(r)} - M_i} V^{(r)}}{\sum_{r=1}^{T_k} \text{rowsum}(e^{S_i^{(r)} - M_i})} = \text{softmax}(S_i) V$$

且前向仅需写回的 LogSumExp 为：

$$L_i = m_i^{(T_k)} + \log\!\left(l_i^{(T_k)}\right) = M_i + \log\!\left(\sum_{k=1}^{N_k} e^{S_{ik} - M_i}\right) = \log\!\left(\sum_{k=1}^{N_k} e^{S_{ik}}\right)$$

这保证前向 SRAM 仅需容纳尺寸为 $O(B_q d + B_k d + B_q B_k)$ 的局部块，彻底消除 $\Theta(N^2)$ HBM 读写。

### 3.2 反向传播：逐行解耦推导（零 $\Theta(N^2)$ 物化）

为什么引入 $D_i = \text{rowsum}(O_i \circ dO_i)$ 后，FlashAttention-2 反向传播能够直接按分块独立计算而无需读取整行 $P_i$？我们从 Softmax Jacobian 逐行展开推导：

1. **输出对注意力概率与 Value 求导**：由 $O = P V$，给定上游梯度 $dO \in \mathbb{R}^{N_q \times d}$：
   $$dV = P^\top dO, \qquad dP = dO V^\top$$
2. **Softmax Jacobian 化简**：对于第 $i$ 行，概率向量 $P_i \in \mathbb{R}^{N_k}$ 满足 $P_{ij} = \frac{\exp(S_{ij})}{\sum_m \exp(S_{im})} = \exp(S_{ij} - L_i)$。对分数 $S_{ik}$ 求偏导：
   $$\frac{\partial P_{ij}}{\partial S_{ik}} = P_{ij} (\delta_{jk} - P_{ik}) \implies dS_i = \left(\text{diag}(P_i) - P_i P_i^\top\right) dP_i$$
   展开第 $j$ 个分量：
   $$dS_{ij} = P_{ij} dP_{ij} - P_{ij} \sum_{k=1}^{N_k} P_{ik} dP_{ik} = P_{ij} \left(dP_{ij} - P_i^\top dP_i\right)$$
3. **关键恒等式消除 $P \circ dP$ 的跨列依赖**：观察内积项 $D_i \triangleq P_i^\top dP_i$：
   $$D_i = \sum_{k=1}^{N_k} P_{ik} dP_{ik} = \sum_{k=1}^{N_k} P_{ik} \left(\sum_{r=1}^{d} dO_{ir} V_{kr}\right) = \sum_{r=1}^{d} dO_{ir} \left(\sum_{k=1}^{N_k} P_{ik} V_{kr}\right) = \sum_{r=1}^{d} dO_{ir} O_{ir} = dO_i^\top O_i$$
   **核心洞察**：$D_i = \text{rowsum}(O \circ dO)_i$ 仅依赖于前向最终输出 $O$ 和反向输入 $dO$，是一个长度仅 $N_q$ 的一维向量！一旦在反向核启动前通过一次 $O(N_q d)$ 归约预算出 $D$，则每个分块 $(i, j)$ 内部的 $P_{ij} = \exp(S_{ij} - L_i)$ 与 $dS_{ij} = P_{ij}(dP_{ij} - D_i)$ **完全按元素局部确定，无需任何跨 $K$-tile 的通信或同步**！
4. **参数梯度分块累加**：
   $$dQ_i = \frac{1}{\sqrt{d}} \sum_{j=1}^{T_k} dS_i^{(j)} K^{(j)}, \quad dK^{(j)} = \frac{1}{\sqrt{d}} \sum_{i=1}^{T_q} (dS_i^{(j)})^\top Q_i, \quad dV^{(j)} = \sum_{i=1}^{T_q} (P_i^{(j)})^\top dO_i$$

### 3.3 FlashAttention-2 分块数据流图与 Triton 硬件细节

```text
FlashAttention-2 前向核数据流（Grid = (T_q, Batch * Heads)）：
  HBM 全局显存                             片上 SRAM / 寄存器 (FP32 累加)
 +------------+                           +-----------------------------------+
 |  Q_i       | ---(1次加载, 驻留)------> | Q_i [B_q, d]                      |
 +------------+                           +-----------------------------------+
 |  K^(j)     | ---(loop j = 1..T_k)----> | S_i^(j) = tl.dot(Q_i, K^T) * scale|
 |  V^(j)     |     tl.make_block_ptr     |   (若 is_causal: 上三角加 -1e6)   |
 +------------+     .advance((B_k, 0))    | m_new = max(m_i, rowmax(S_i^(j))) |
                                          | P_tilde = exp(S_i^(j) - m_new)    |
                                          | l_i = exp(m_i - m_new)*l_i + sum  |
                                          | O_i = alpha * O_i                 |
                                          | O_i = tl.dot(P_tilde.to(V_dt), V, |
                                          |              acc=O_i)             |
                                          +-----------------------------------+
 |  O_i       | <--(写回 1 次, 转目标精度)- | O_i = O_i / l_i[:, None]          |
 |  L_i       | <--(写回 1 次, FP32)----- | L_i = m_i + log(l_i)              |
 +------------+                           +-----------------------------------+
```

#### Triton 核编写五大硬件与精度陷阱

1. **`tl.dot` 累加器与输入精度规则**：
   - 在 Triton 中，必须保证累加器 `O_i` 初始化为 `tl.float32`，并使用 `O_i = tl.dot(P_tilde.to(V_dtype), V_j, acc=O_i)` 原地累加。切勿在 `FP16`/`BF16` 精度下做输出累加。
   - 在 Ampere/Hopper/Blackwell GPU 上，`tl.dot` 对 `FP32` 输入默认会启用 `TF32`（10 位尾数截断）以利用 Tensor Core 加速（等价于 `input_precision="tf32"`）；若对 FP32 单元测试要求极致精度且不计速度损耗，可显式指定 `input_precision="ieee"`，不过本作业测试容差 `rtol=1e-2, atol=1e-2` 在默认 TF32 下即可稳健通过（注意测试中要求 `P_tilde` 转为 `V_block_ptr.type.element_ty` 再乘）。
2. **Block Pointer 布局与 `order` 参数**：
   - 若将 4D 张量 `(B, H, N, D)` 展平为 `(B * H, N, D)` 后传入 `flash_fwd_kernel`，必须将 `K_block_ptr` 设置为转置视图或对加载后的 `K` 执行 `tl.trans(K)`：
     - 方法 A（加载 `(D, K_TILE_SIZE)` 转置视图）：`shape=(D, N_KEYS)`, `strides=(stride_kd, stride_kk)`, `offsets=(0, 0)`, `block_shape=(D, K_TILE_SIZE)`, `order=(0, 1)`，直接 `tl.dot(Q_i, K_j)` 并通过 `K_block_ptr.advance((0, K_TILE_SIZE))` 推进；
     - 方法 B（加载 `(K_TILE_SIZE, D)` 标准视图）：`shape=(N_KEYS, D)`, `strides=(stride_kk, stride_kd)`, `offsets=(0, 0)`, `block_shape=(K_TILE_SIZE, D)`, `order=(1, 0)`，计算 `tl.dot(Q_i, tl.trans(K_j))` 并 `.advance((K_TILE_SIZE, 0))`。
3. **Shared Memory（SMEM）限制与 `num_warps` / `num_stages`**：
   - 每个 Streaming Multiprocessor（SM）的共享内存容量有限（如 A100 164 KB、H100/B200 228 KB）。当 `D = 128` 且 `Q_TILE_SIZE = 128, K_TILE_SIZE = 64` 时，若 Triton 流水线 `num_stages = 3` 同时双/三缓冲驻留 `K, V`，SMEM 需求可能超出上限触发编译期 `OutOfResources: shared memory` 错误。此时应将 `Q_TILE_SIZE, K_TILE_SIZE` 降至 `(64, 32)` 或 `(64, 64)`，或降低 `num_stages=2` 并通过 `@triton.autotune` 搜索 `(Q_TILE_SIZE, K_TILE_SIZE, num_warps, num_stages)` 组合。
4. **因果掩码（Causal Masking）与 `-1e6` 约定**：
   - 注意 `tests/test_attention.py` 第 21 行基准使用 `-1e6` 而非 `-inf`！因此掩码写法应为：
     ```python
     if is_causal:
         q_idx = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)[:, None]
         k_idx = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)[None, :]
         S_ij = tl.where(q_idx >= k_idx, S_ij, S_ij - 1e6) # 或直接设为 -1e6（按测试基准为 torch.where(..., S, -1e6)）
     ```
     准确对齐测试基准 `torch.where(q_idx >= k_idx, S_ij, -1e6)`（或按讲义说明“对被屏蔽元素加 `-1e6`”，两者在 softmax 后均为 `0` 且 `logsumexp` 一致）。
   - **Leaderboard 剪枝加速**：当 `is_causal=True` 时，若整个 Key 块的最小索引 `j * K_TILE_SIZE > (query_tile_index + 1) * Q_TILE_SIZE - 1`，该块全部处于严格上三角，可直接截断循环上限 `max_k_tiles = tl.cdiv((query_tile_index + 1) * Q_TILE_SIZE, K_TILE_SIZE)`！而完全处于下三角的非对角块（`j * K_TILE_SIZE + K_TILE_SIZE - 1 <= query_tile_index * Q_TILE_SIZE`）则完全无需构造掩码比较。
5. **Triton 反向双遍历（Algorithm 2）vs 原子操作**：
   - 若仅用单遍扫描（如外层循环 $i$），在更新全局 `dK, dV` 时多个 Query 线程块会并发写入同一块 `dK[j], dV[j]`，迫使使用缓慢的 `tl.atomic_add`（且不直接支持部分低精度原子加）。Algorithm 2 宁可多做一次局部 $S, P$ 重计算，拆分为「外层 $K/V$ 并行写 `dK, dV`」与「外层 $Q$ 并行写 `dQ`」两个无冲突核，完全消除跨 Block 写竞争！

{% details FlashAttention-2 前向/反向 Autograd 封装骨架与常见 Bug 检查清单 %}

```python
class FlashAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        B, N_q, D = Q.shape
        N_k = K.shape[1]
        Q_TILE_SIZE, K_TILE_SIZE = 64, 64  # 根据 D 与 GPU SMEM 调节
        O = torch.empty_like(Q)
        L = torch.empty((B, N_q), device=Q.device, dtype=torch.float32)

        grid = (triton.cdiv(N_q, Q_TILE_SIZE), B)
        flash_fwd_kernel[grid](
            Q, K, V, O, L,
            Q.stride(0), Q.stride(1), Q.stride(2),
            K.stride(0), K.stride(1), K.stride(2),
            V.stride(0), V.stride(1), V.stride(2),
            O.stride(0), O.stride(1), O.stride(2),
            L.stride(0), L.stride(1),
            N_q, N_k,
            scale=1.0 / (D ** 0.5),
            D=D, Q_TILE_SIZE=Q_TILE_SIZE, K_TILE_SIZE=K_TILE_SIZE,
            is_causal=is_causal,
        )
        # 测试套件严格断言 saved_tensors 中有且仅有 1 个 shape=(B, N_q) 的张量 L
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, dO):
        L, Q, K, V, O = ctx.saved_tensors
        return _compiled_flash_bwd(Q, K, V, O, dO, L, ctx.is_causal)
```

**常见 Bug 检查清单**：
1. **`L` 的保存张量形状**：`test_flash_forward_pass` 会检索 `o.grad_fn.saved_tensors` 中 `t.shape == (q.shape[0], q.shape[1])` 的张量个数并断言必须等于 1。切勿多保存同形状辅助张量（例如提前把 `D` 也存进 `saved_tensors`）！
2. **输入非连续内存（Non-contiguous）**：不要硬编码 `D` 作为 stride，必须完整透传 `Q.stride(0), Q.stride(1), Q.stride(2)`；但 `L` 若由本函数分配则连续。
3. **`backward` 返回值数量**：`forward` 有 4 个除 `ctx` 外的输入 `(Q, K, V, is_causal)`，故 `backward` 必须返回 4 个值 `(dQ, dK, dV, None)`！
4. **Online Softmax 空块/全掩码行数值稳定性**：若因全掩码导致某行 `S_ij` 全为 `-1e6`，确保初始化 `m_i = -inf` 后，更新时 `-1e6 - (-1e6) = 0`，`exp(0) = 1`，避免 `inf - inf = NaN`。若采用先全 `-inf` 掩码则需防 `-inf - (-inf)`，而采用 `-1e6` 恰好规避了 `NaN` 陷阱。

{% enddetails %}

---

## 4. DDP 异步通信、Hook 陷阱与 Bucketed Overlap 工程

### 4.1 朴素 DDP、扁平化、异步重叠与分桶演进对比

| DDP 实现方式 | 通信调用次数 / 步 | 通信总字节量 | 计算-通信重叠 | 核心优缺点 |
| :--- | :---: | :---: | :---: | :--- |
| **Naïve DDP**（逐参数同步） | $P$ 次（参数张量数） | $2\Psi$ | 无 | 数百次小张量 AllReduce 发射延迟（$P \cdot \alpha$）占据主导 |
| **Minimal Flat DDP**（扁平化） | $1$ 次 | $2\Psi$ | 无 | 彻底消除核启动开销，但整段通信暴露在反向之后 |
| **Overlapped Individual DDP** | $P_{\text{grad}}$ 次 | $2\Psi$ | **有** | 借助 `post_accumulate_grad_hook` 重叠传输，但小张量依然有核启动与 Ring 起步开销 |
| **Bucketed DDP**（PyTorch 原生方案） | $\lceil \text{Size} / B_{\text{mb}} \rceil$ 次 | $2\Psi$ | **最优** | 按逆拓扑序将若干层梯度装桶（典型 `bucket_size_mb=25`），兼顾低启动延迟与全流水线重叠 |

### 4.2 DDP 异步 Hook 与权重共享四大工程陷阱

阅读官方测试 `tests/test_ddp.py` 与 `tests/common.py` 会发现两个极具杀伤力的测试用例：`ToyModel`（含 `no_grad_fixed_param` 与 `fc2.bias.requires_grad=False`）和 `ToyModelWithTiedWeights`（其中 `self.fc4.weight = self.fc2.weight`）。如果处理不当，极易出现死锁、Hook 重复触发或精度错误：

1. **权重绑定（Tied Weights）重复注册 Hook 陷阱**：
   - `model.named_parameters()` 默认去重，但若用列表/重复遍历模块属性注册 Hook，同一个 `nn.Parameter` 对象（`id(param)` 相同）会被注册**两次** `register_post_accumulate_grad_hook`！
   - 更微妙的是：在反向传播中，共享权重在 `fc4` 和 `fc2` 处各产生一次梯度，Autograd 会在 `AccumulateGrad` 节点上将两次梯度累加完毕后**仅触发一次** `post_accumulate_grad_hook`。若误以为每个模块出现都会触发一次，或用静态计数器预设“需等待两次”，程序就会永久卡死或重复发起 `all_reduce` 导致梯度翻倍！
   - **正确解法**：在 `__init__` 中使用 `seen = set()` 对 `module.parameters()` 按对象身份去重，**仅对 `param.requires_grad` 为 `True` 的唯一参数对象注册一次 Hook**。
2. **冻结参数（`requires_grad=False`）的初始化广播 vs 梯度同步**：
   - 初始化同步时，**不能只广播 `requires_grad=True` 的参数**！对于如 `fc2.fc.bias`（随机初始化但 `requires_grad=False`）等缓冲/冻结参数，必须对 `module.parameters()` 及 `module.buffers()`（或 `module.state_dict().values()`）全部从 `rank 0` 执行 `dist.broadcast(..., src=0)`，否则不同 Rank 的冻结权重将不一致（`validate_ddp_net_equivalence` 失败）。
   - 而在注册梯度 Hook 时，必须跳过 `not param.requires_grad` 的参数。
3. **异步句柄与 CUDA Stream 同步陷阱**：
   - `handle = dist.all_reduce(param.grad, async_op=True)` 会将通信下发到 NCCL 专用的通信 CUDA Stream，并立即把控制权还给计算 Stream 上的 Autograd 引擎（继续计算前一层梯度）。
   - 此时**绝对不能直接在 Hook 内就地除以 `world_size`**（`param.grad /= world_size` 必须等到 `handle.wait()` 之后再执行！否则计算 Stream 会在 NCCL 尚未写完数据时读取/覆写 `param.grad`，引发严重的数据竞争！当然，也可在 NCCL 支持时直接传 `op=dist.ReduceOp.AVG`，或在 `finish_gradient_synchronization()` 中 `handle.wait()` 之后统一做 `param.grad.div_(world_size)`——注意 Gloo 后端对整数/部分类型或旧版本不支持 `ReduceOp.AVG`，因此「AllReduce 求和 $\to$ `handle.wait()` $\to$ 除以 `world_size`」在 Gloo CPU 和 NCCL GPU 上最为稳健通用！）。
4. **Bucketed DDP 的分桶顺序与 `bucket_size_mb` 权衡**：
   - PyTorch 反向传播大致按 `reversed(list(module.parameters()))` 的顺序就绪，因此构建 Bucket 时应沿**逆向参数顺序**填桶，使最先完成反向的深层参数尽快满桶并异步发射，最大程度隐藏通信延迟。
   - **分桶尺寸权衡**：设单个通信启动固定延迟为 $\alpha$，单卡带宽为 $W$，桶大小 $B_{\text{bucket}}$，总梯度 $G$：
     - 桶数 $K \approx G / B_{\text{bucket}}$，总通信延迟 $\approx K \alpha + 2 \frac{N-1}{N} \frac{G}{W}$。
     - 若 $B_{\text{bucket}}$ 过小（如 1 KB），$K \alpha$ 退化为朴素逐参数开销；
     - 若 $B_{\text{bucket}}$ 过大（接近整个模型 $G$），最后一批梯度迟迟不能凑满桶，直到反向传播几乎结束才发射全部通信，丧失计算重叠窗口（最后一个桶的通信时间完全暴露在关键路径上）。

```text
Bucketed DDP 反向计算与通信流重叠时间线（Compute Stream vs NCCL Stream）：
Compute Stream: [Bwd Layer L] [Bwd L-1] [Bwd L-2] [Bwd L-3] ... [Bwd L0] | wait | [AdamW]
                     |             |                 |                    ^      ^
                     v             v                 v                    |      |
NCCL Comm Stream:   (凑满 Bucket 0) [=== AllReduce B0 ===]                |      |
                                         (凑满 Bucket 1) [== AllReduce B1 ==]    |
                                                            [= AllReduce B_last =]
                                                                          ^-- 仅尾部暴露延迟
```

<div class="callout" markdown="1">
**工程铁律：不要在 `post_accumulate_grad_hook` 内部直接修改异步通信中的 `param.grad`！**
调用 `dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)` 后，NCCL 通信流正在异步读写 `param.grad` 显存地址。在 `finish_gradient_synchronization()` 调用 `handle.wait()` 将 NCCL 流与当前计算流同步之前，任何计算流上的 `div_(world_size)` 原地缩放都会构成**未同步流间数据竞争（Race Condition）**——这也是为什么官方讲义提示要连续运行 5 次 `pytest` 排查偶发 Bug。
</div>

---

## 5. ZeRO-1 优化器状态切分与 FSDP（ZeRO-3）深入解析

借助下方交互账本，直观感受模型参数量 $\Psi$ 与数据并行度 $N_d$ 变化时，DDP、ZeRO-1、ZeRO-2 与 FSDP (ZeRO-3) 的单卡静态显存压缩比：

<div data-widget="cs336-parallel-mem"></div>

### 5.1 ZeRO-1（`OptimizerStateSharding`）显存节省与参数注册表

在混合精度训练中，每参数静态显存为 $16\Psi$ 字节（FP16 权重 $2\Psi$ + FP16 梯度 $2\Psi$ + FP32 主权重 $4\Psi$ + AdamW 一阶矩 $m$ $4\Psi$ + 二阶矩 $v$ $4\Psi$）；在纯 FP32 训练中为 $16\Psi$（权重 $4\Psi$ + 梯度 $4\Psi$ + $m$ $4\Psi$ + $v$ $4\Psi$）。当我们将优化器状态切分到 $N_d$ 张卡后，每卡仅保存 $\frac{1}{N_d}$ 的优化器状态（以纯 FP32 AdamW 为例，优化器状态从 $8\Psi$ 降至 $8\Psi / N_d$；混合精度下含主权重的 $12\Psi$ 状态降至 $12\Psi / N_d$）。

#### `OptimizerStateSharding` 工程实现核心逻辑

1. **继承与参数组对齐**：
   - `OptimizerStateSharding` 继承自 `torch.optim.Optimizer`，构造函数中初始化 `self.local_optimizer = None`（或延迟/增量添加参数组），然后调用 `super().__init__(params, defaults={})`。
   - 基类构造函数会自动遍历传入的 `params` 并调用子类重写的 `add_param_group(param_group)`！
2. **参数全局注册表与负载均衡切分**：
   - 必须维护全局每个参数对应的归属 Rank 映射 `self.param_to_rank: dict[int, int]`（以 `id(p)` 为键，防止权重绑定重复分配）。
   - 采用**按元素数量（`p.numel()`）贪心均衡分配**（每次将下一个未分配参数指派给当前累计负载最小的 Rank），或按全局一致顺序轮询分配。**注意**：所有 Rank 必须以完全确定性的一致顺序处理 `param_group['params']`，确保全集群对每个参数的归属 Rank 达成绝对共识。
3. **局部更新与跨卡广播同步**：
   - 仅将属于 `rank == current_rank` 的参数构成子参数组传给底层 `self.local_optimizer`（若该组在本 Rank 分得 0 个参数则跳过添加或维护空状态）；
   - 执行 `step()` 时：先 `loss = self.local_optimizer.step(closure, **kwargs)`，随后遍历全部全局参数（去重），由其归属 Rank `owner_rank` 调用 `dist.broadcast(param.data, src=owner_rank)` 同步更新后的权重至其余所有 Rank！
4. **与论文标准 ZeRO-1（$P_{os}$）的通信量差异**：
   - **本作业简化版（DDP AllReduce + Broadcast）**：反向阶段执行了完整梯度 AllReduce（通信量 $2\Psi$），优化器步之后又执行一次参数全量 Broadcast（采用 Ring 算法等价于 AllGather，通信量 $\Psi$），总通信量为 **$3\Psi$**（且 Broadcast 若逐参数调用会产生较高的启动延迟）。
   - **标准 ZeRO-1（DeepSpeed）**：反向阶段直接用 **Reduce-Scatter**（$\Psi$）替代 AllReduce，让每个 Rank 只拿回自己负责分片的完整平均梯度；优化器局部更新后，再用一次 **All-Gather**（$\Psi$）广播新权重，总通信量严格等于 **$2\Psi$**（与传统 DDP 通信量完全持平，零额外通信开销！）。

### 5.2 FSDP（`FullyShardedDataParallel`）架构与预取时序

FSDP 在 ZeRO-1 基础上将模型参数本身也一并切分，把单卡静态显存从线性常数压缩为彻底的 $O(\Psi / N_d)$。实现要点如下：

```text
FSDP 前瞻 2 层预取与反向流流水线（L0, L1, L2, L3 均为 Linear/Embedding）：
Forward:
  Compute Stream : [AG(L0)] [AG(L1)] [Fwd L0] [Fwd L1] [Fwd L2] [Fwd L3] ...
                                       |  (L0 完成!) |
                                       v             v
  Comm Stream    :                  [AG(L2)]      [AG(L3)]  --> (立即释放 L0 完整权重)

Backward:
  Compute Stream : ... [Bwd L3]       [Bwd L2]       [Bwd L1]       [Bwd L0] | wait | [Step]
                         |  (g_L3 就绪) |              |              |
                         v              v              v              v
  Comm Stream    : [RS(g_L3)]     [RS(g_L2)]     [RS(g_L1)]     [RS(g_L0)]
                   (用毕释放 W_L3)
```

1. **层筛选与 1D 分片规则**：
   - 递归遍历 `module`，仅对 `Linear` 和 `Embedding` 层权重沿第 0 维切分（`chunk` 或 `pad` 至能被 `world_size` 整除，保证 `all_gather` 与 `reduce_scatter` 张量形状整齐）；`RMSNorm` 等小层保持各卡复制，反向梯度仅需异步 `all_reduce`。
   - 将原参数替换或重新赋值为本地分片张量，保留原始形状元信息（`orig_shape`）与填充长度，以便 `optimizer` 直接在分片后的 `nn.Parameter` 上创建与管理分片动量！
2. **前向 2-Layer Lookahead 预取规则**：
   - 为每层注册 `forward_pre_hook` 与 `forward_hook`。第 $k$ 层执行完前向计算（`forward_hook`）时，**立即释放第 $k$ 层的完整权重缓存（还原为分片视图），并异步发起第 $k+2$ 层的权重 `all_gather`**（仅前两层在模型入口或预热阶段提前发起）。这样任意时刻最多同时存在当前层、下一层与预取层的完整权重，在控制峰值显存的同时将通信完全隐藏在相邻层的矩阵计算中。
3. **`compute_dtype` 混合精度无缝契约（对齐 `tests/test_fsdp.py`）**：
   - 主权重（Master weight）始终维持 **FP32** 存储；
   - 发起 `all_gather` 前，将本地 FP32 权重切片先转为 `compute_dtype`（通信带宽减半！）；
   - 前向计算使用重构出的 `compute_dtype` 完整权重，算毕丢弃完整权重并恢复 FP32 分片指向；
   - 反向传播前重新 `all_gather` 出 `compute_dtype` 完整权重用于计算输入梯度 `grad_input` 与权重梯度 `grad_weight`，计算完成后释放完整权重，将梯度转回 **FP32** 再执行 `reduce_scatter`（或本地切片求和后转 FP32），确保最终 `param.grad.shape == param.data.shape` 且 `param.grad.dtype == torch.float32`！

<div class="callout" markdown="1">
**FSDP 混合精度关键细节：为什么 `Embedding` 与 `Linear` 的 `grad_fn` 钩子行为不同？**
参考 `tests/test_fsdp.py` 中的 `_apply_mixed_precision_hooks`：`Linear` 在反向计算 `grad_input = grad_output @ W` 时仍然依赖完整权重 `W`，因此在反向阶段同样需要 `all_gather` 恢复权重；而 `Embedding` 的反向传播仅是将 `grad_output` 按 `token_ids` 散列累加至词表行，不需要读取 `Embedding.weight` 的数值，只需确保梯度容器形状与精度正确并完成 `reduce_scatter` 即可（尽管统一按层 pre/post hook 管理也完全正确）。
</div>

---

## 6. 多维并行缩放模型与 8B Leaderboard 优化全景

### 6.1 通信-计算均衡临界点总结表

在每元素 2 字节（FP16/BF16）、算力 $C$（FLOP/s）、单向出站带宽 $W$（Bytes/s）、批大小 $B$、隐藏维 $D$、FFN 中间维 $D_{\text{FF}}$ 的 SwiGLU 层假设下，各并行策略的计算量、通信时间及不成为瓶颈的设备数上限如下（含精确环系数 $\frac{N-1}{N}$ 与大集群近似 $\frac{N-1}{N}\to 1$）：

| 并行策略 | 阶段 | 单卡计算时间 $T_{\text{comp}}$ | 通信时间 $T_{\text{comm}}$ | 不受通信限制上限（精确 / 渐近） |
| :--- | :---: | :---: | :---: | :--- |
| **DP** ($N_{\text{DP}}$) | 反向 | $\frac{12 B D D_{\text{FF}}}{N_{\text{DP}} C}$ | $2 \frac{N_{\text{DP}}-1}{N_{\text{DP}}} \frac{6 D D_{\text{FF}}}{W}$ | $N_{\text{DP}} \le 1 + \frac{BW}{C} \;\left(\approx \frac{BW}{C}\right)$ |
| **FSDP** ($N_{\text{FSDP}}$) | 前向 | $\frac{6 B D D_{\text{FF}}}{N_{\text{FSDP}} C}$ | $\frac{N_{\text{FSDP}}-1}{N_{\text{FSDP}}} \frac{6 D D_{\text{FF}}}{W}$ | $N_{\text{FSDP}} \le 1 + \frac{BW}{C} \;\left(\approx \frac{BW}{C}\right)$ |
| **FSDP** ($N_{\text{FSDP}}$) | 反向 | $\frac{12 B D D_{\text{FF}}}{N_{\text{FSDP}} C}$ | $2 \frac{N_{\text{FSDP}}-1}{N_{\text{FSDP}}} \frac{6 D D_{\text{FF}}}{W}$ | $N_{\text{FSDP}} \le 1 + \frac{BW}{C} \;\left(\approx \frac{BW}{C}\right)$ |
| **TP** ($N_{\text{TP}}$) | 前向 | $\frac{6 B D D_{\text{FF}}}{N_{\text{TP}} C}$ | $\frac{N_{\text{TP}}-1}{N_{\text{TP}}} \frac{4 B D}{W}$ | $N_{\text{TP}} \le 1 + \frac{3 D_{\text{FF}} W}{2 C} \;\left(\approx \frac{3 D_{\text{FF}} W}{2 C}\right)$ |
| **TP** ($N_{\text{TP}}$) | 反向 | $\frac{12 B D D_{\text{FF}}}{N_{\text{TP}} C}$ | $\frac{N_{\text{TP}}-1}{N_{\text{TP}}} \frac{4 B D}{W}$ | $N_{\text{TP}} \le 1 + \frac{3 D_{\text{FF}} W}{C} \;\left(\approx \frac{3 D_{\text{FF}} W}{C}\right)$ |

### 6.2 8B Leaderboard（双卡 B200, `ctx_len=32768`）显存与优化解剖

观察第 9 节 Leaderboard 提供的 8B 模型配置：`vocab_size=151936, d_model=4096, d_ff=11008, num_layers=34, num_heads=32, batch_size=2, ctx_len=32768`（BF16）：
- **模型静态参数量**：Embedding $151936 \times 4096 \approx 0.62\text{B}$；34 层（Attention $4 d^2 +$ SwiGLU $3 d \cdot d_{\text{ff}}$）$\approx 34 \times 202\text{M} \approx 6.88\text{B}$；LM Head $0.62\text{B}$，总计约 **$8.12\text{B}$ 参数**。
- **为什么朴素前向直接爆显存？**
  - 仅看最终 Logits 张量 `[batch=2, seq=32768, vocab=151936]`（BF16）：元素总数 $9.96 \times 10^9$，单张张量即占用 **$19.9\text{ GB}$**！反向若再保存 FP32 Logits 或交叉熵中间概率张量，瞬间再吞噬 **40 GB** 显存；
  - 若使用未分块原生注意力，单层 32 头 $S, P$ 矩阵尺寸为 $2 \times 32 \times 32768^2 \times 2\text{ B} = \mathbf{137.4\text{ GB}}$，直接超越单卡 HBM 容量！
- **通关三大必杀技**：
  1. **Triton FlashAttention-2（前向 + 双遍历 Triton 反向 + 因果块跳过）**：将注意力中间激活从 137.4 GB/层 压至仅 $O(N)$ 的 $L, D$ 向量（几 MB）；
  2. **分块融合 LM Head + Cross-Entropy**：按序列维块（如每次 1024 或 2048 个 Token）切分隐藏状态 `H_chunk @ W_lm_head^T`，片上/分块直接计算 `logsumexp` 与标量 Loss 并当场算出 `dH_chunk` 与累加 `dW_lm_head`，彻底消除 19.9 GB Logits 物化；
  3. **多卡 FSDP / TP + 选择性 Activation Checkpointing + Fused AdamW**：将 $8.12\text{B}$ 权重与 AdamW 状态均摊至 2 张 B200，并对长上下文 MLP/TransformerBlock 按需加装检查点，即可稳健跑进显存红线并大幅击败 10 秒基线。

---

## 7. 深度推导与自测思考题

{% details 自测题 1：FlashAttention-2 反向传播中 D_i 恒等式的严格证明与 SRAM 字节预算核算 %}

**题目**：
1. 请不依赖矩阵迹技巧，直接从分量级链式法则证明 $dS_{ij} = P_{ij}(dP_{ij} - D_i)$，其中 $D_i = \sum_{r=1}^{d} O_{ir} dO_{ir}$。
2. 设某 GPU 单 SM 可用 Shared Memory 为 164 KB，FP16/BF16 注意力设定 $d = 128$，$B_q = 64, B_k = 64$，前向核函数设置 `num_stages = 2`（双缓冲加载 $K, V$）。请估算该核函数单个 Thread Block 所需的 SRAM 最小容量，判断是否会超出 SMEM 上限？

**完整解答**：
1. **分量级证明**：
   对第 $i$ 行有 $O_{ir} = \sum_{m=1}^{N_k} P_{im} V_{mr}$ 与 $P_{im} = \frac{e^{S_{im}}}{\sum_t e^{S_{it}}}$。
   根据链式法则，$S_{ij}$ 通过全部 $P_{im}$ 影响输出 $O_{ir}$：
   $$dS_{ij} = \sum_{m=1}^{N_k} \frac{\partial P_{im}}{\partial S_{ij}} \frac{\partial \mathcal{L}}{\partial P_{im}} = \sum_{m=1}^{N_k} P_{im} (\delta_{mj} - P_{ij}) dP_{im} = P_{ij} dP_{ij} - P_{ij} \sum_{m=1}^{N_k} P_{im} dP_{im}$$
   将 $dP_{im} = \sum_{r=1}^{d} dO_{ir} V_{mr}$ 代入后项求和：
   $$\sum_{m=1}^{N_k} P_{im} dP_{im} = \sum_{m=1}^{N_k} P_{im} \left(\sum_{r=1}^{d} dO_{ir} V_{mr}\right) = \sum_{r=1}^{d} dO_{ir} \left(\sum_{m=1}^{N_k} P_{im} V_{mr}\right) = \sum_{r=1}^{d} dO_{ir} O_{ir} = D_i$$
   因此 $dS_{ij} = P_{ij}(dP_{ij} - D_i)$ 严格成立。

2. **SRAM 字节预算核算**：
   - $Q_i$ 块（BF16，2B）：$64 \times 128 \times 2 = 16,384\text{ B} = 16\text{ KB}$；
   - $K^{(j)}, V^{(j)}$ 块（BF16，2B，`num_stages=2` 双缓冲）：$2 \times 2 \times (64 \times 128 \times 2) = 65,536\text{ B} = 64\text{ KB}$；
   - $S_i^{(j)}$ / $\tilde{P}_i^{(j)}$（FP32 中间块，4B，可复用）：$64 \times 64 \times 4 = 16,384\text{ B} = 16\text{ KB}$；
   - 累加输出 $O_i$（FP32，4B）：$64 \times 128 \times 4 = 32,768\text{ B} = 32\text{ KB}$（通常部分驻留寄存器，若溢出或暂存计入约 32 KB）；
   - 合计约 $16 + 64 + 16 + 32 = 128\text{ KB} < 164\text{ KB}$，安全适配；但若将分块升至 $B_q=128, B_k=64$ 且 `num_stages=3`，仅双输入缓冲与 $Q_i, S_i$ 即达 $32 + 96 + 32 = 160\text{ KB}$ 再加 $O_i$（64 KB）就会迅速突破 164 KB 限制导致编译失败或严重寄存器溢出。

{% enddetails %}

{% details 自测题 2：DDP 权重绑定下 Hook 触发次数与 Bucket Size 最优权衡计算 %}

**题目**：
1. 在 `tests/common.py` 的 `ToyModelWithTiedWeights` 中，`self.fc4.weight = self.fc2.weight`。假设我们在 `DDP.__init__` 中忘记对 `module.parameters()` 去重，或者错用 `module.named_modules()` 手动遍历子层权重注册 `post_accumulate_grad_hook`，会发生什么现象？
2. 设模型总梯度体积 $G = 512\text{ MB}$，反向计算总耗时 $T_{\text{bwd}} = 40\text{ ms}$（假设梯度沿时间均匀产出），集群单次 AllReduce 固定核启动延迟 $\alpha = 0.08\text{ ms}$，有效 Ring AllReduce 带宽 $W_{\text{eff}} = 64\text{ GB/s}$（即 $64\text{ MB/ms}$）。若将梯度等分为大小相等的 $K$ 个 Bucket（每桶 $B = G/K$），估算暴露在反向之后的关键路径尾部等待时间与核启动总惩罚，并指出使整体耗时最小的最优桶大小量级。

**完整解答**：
1. **未去重 Hook 灾难**：
   `fc4.weight` 与 `fc2.weight` 指向内存中**完全同一个 `nn.Parameter` 实例**。若遍历子模块重复注册了两次 Hook，反向传播中当该参数梯度累加完毕触发 `post_accumulate_grad_hook` 时，**两个相同的回调函数会连续各触发一次**！于是同一份 `param.grad` 会被发起**两次异步 `all_reduce`**，不仅多耗费一倍通信带宽，更致命的是两个进程间若调度的异步请求序或最终在 `finish_gradient_synchronization()` 中对同一份张量做两次 `all_reduce` 求和，将导致该共享层梯度放大 $2\times$（甚至若因各 Rank 仅部分分支执行触发不对称而直接死锁）。用 `seen_params = set()` 按 `id(p)` 去重注册，则一个绑定权重全局仅注册一个 Hook，并在 `fc2` 与 `fc4` 局部梯度都累加完成时触发恰好一次同步。
2. **Bucket Size 最优权衡**：
   - 单桶传输耗时：$T_{\text{bucket}} = \alpha + \frac{B}{W_{\text{eff}}} = 0.08 + \frac{512 / K}{64} = 0.08 + \frac{8}{K}\text{ ms}$。
   - 全部 $K$ 个桶的串行通信总时间：$K \cdot 0.08 + 8\text{ ms}$。由于总计算耗时 $T_{\text{bwd}} = 40\text{ ms}$ 远大于总通信耗时，第一个至第 $K-1$ 个桶都能被计算流水线完全掩盖（只要前 $(K-1)$ 桶的累计计算产出间隔能吃掉通信，最后时刻暴露的仅仅是**最后一个桶**等待攒满后发起的通信时间 $T_{\text{bucket}} = 0.08 + \frac{8}{K}\text{ ms}$，外加每次发射给 CPU/Stream 的微弱启动累加 $K \cdot \alpha_{\text{cpu}}$）。
   - 具体而言：若 $K = 1$（整块 Flat DDP，512 MB/桶），全部 $8.08\text{ ms}$ 通信暴露在反向尾部；若 $K = 20$（约 25.6 MB/桶，接近 PyTorch 默认 `25 MB`），最后一个桶暴露仅 $0.08 + 0.4 = 0.48\text{ ms}$，且核启动总开销仅 $20 \times 0.08 = 1.6\text{ ms}$（已被 40 ms 计算完全覆盖）；若进一步将桶缩至 $K = 512$（1 MB/桶），核启动总时间飙升至 $512 \times 0.08 = 40.96\text{ ms} > T_{\text{bwd}}$，通信流自身堵塞反而拖慢整体训练步！这从第一性原理上解释了为何 PyTorch DDP 默认 `bucket_cap_mb = 25`。

{% enddetails %}

{% details 自测题 3：2D 并行（FSDP + TP）可重叠与共享网络下最大可扩展卡数推导（Problem fsdp_tp_calcs） %}

**题目**：给定单层 SwiGLU FFN，$x \in \mathbb{R}^{B \times D}$，权重 $W_1, W_2 \in \mathbb{R}^{D \times D_{\text{FF}}}$，$W_3 \in \mathbb{R}^{D_{\text{FF}} \times D}$（全为 FP16，2 字节/元素），算力 $C$，带宽 $W$。构建 $N = N_{\text{TP}} N_{\text{FSDP}}$ 二维网格考察**前向传播**，分别求解：
1. 当 FSDP 轴与 TP 轴使用独立网络资源（可完全重叠）时，系统不成为通信瓶颈的最大总设备数 $N_{\max}^{\text{overlap}}$；
2. 当两轴共享同一网络资源（不可重叠，耗时相加）时，系统不成为通信瓶颈的最大总设备数 $N_{\max}^{\text{shared}}$（连续松弛分析）。

**完整解答**：
- **单卡前向计算时间**：三个矩阵乘总 FLOPs $= 6 B D D_{\text{FF}}$，切分至 $N$ 卡后，每卡耗时：
  $$T_{\text{comp}} = \frac{6 B D D_{\text{FF}}}{N_{\text{TP}} N_{\text{FSDP}} C}$$
- **两轴通信耗时**：
  - FSDP 轴（对 $W_1^{(i)}, W_2^{(i)}, W_3^{(i)}$ 做 All-Gather，总字节量 $S_{\text{FSDP}} = 3 \times 2 \frac{D D_{\text{FF}}}{N_{\text{TP}}} = \frac{6 D D_{\text{FF}}}{N_{\text{TP}}}$）：
    $$T_{\text{FSDP}} = \frac{N_{\text{FSDP}} - 1}{N_{\text{FSDP}}} \frac{6 D D_{\text{FF}}}{N_{\text{TP}} W}$$
  - TP 轴（对 $y^{(j)} \in \mathbb{R}^{(B/N_{\text{FSDP}}) \times D}$ 做 All-Reduce，字节量 $S_{\text{TP}} = \frac{2 B D}{N_{\text{FSDP}}}$）：
    $$T_{\text{TP}} = 2 \frac{N_{\text{TP}} - 1}{N_{\text{TP}}} \frac{2 B D}{N_{\text{FSDP}} W} = \frac{N_{\text{TP}} - 1}{N_{\text{TP}}} \frac{4 B D}{N_{\text{FSDP}} W}$$

1. **情况一：独立网络资源（两轴可完全重叠）**
   要求 $T_{\text{comm}} = \max(T_{\text{FSDP}}, T_{\text{TP}}) \le T_{\text{comp}}$，即同时满足：
   - $T_{\text{FSDP}} \le T_{\text{comp}} \implies \frac{N_{\text{FSDP}}-1}{N_{\text{FSDP}}} \frac{6 D D_{\text{FF}}}{N_{\text{TP}} W} \le \frac{6 B D D_{\text{FF}}}{N_{\text{TP}} N_{\text{FSDP}} C} \implies N_{\text{FSDP}} \le 1 + \frac{B W}{C}$；
   - $T_{\text{TP}} \le T_{\text{comp}} \implies \frac{N_{\text{TP}}-1}{N_{\text{TP}}} \frac{4 B D}{N_{\text{FSDP}} W} \le \frac{6 B D D_{\text{FF}}}{N_{\text{TP}} N_{\text{FSDP}} C} \implies N_{\text{TP}} \le 1 + \frac{3 D_{\text{FF}} W}{2 C}$。
   两上限相互独立，故最大总卡数为两者乘积：
   $$N_{\max}^{\text{overlap}} = \left(1 + \frac{B W}{C}\right)\left(1 + \frac{3 D_{\text{FF}} W}{2 C}\right) \approx \frac{3 B D_{\text{FF}} W^2}{2 C^2}$$

2. **情况二：共享同一网络资源（两轴不可重叠）**
   要求 $T_{\text{FSDP}} + T_{\text{TP}} \le T_{\text{comp}}$，代入并同乘 $N_{\text{TP}} N_{\text{FSDP}} W$ 再同除以 $2D$：
   $$3 D_{\text{FF}} (N_{\text{FSDP}} - 1) + 2 B (N_{\text{TP}} - 1) \le \frac{3 B D_{\text{FF}} W}{C}$$
   记右端常数加移项为 $K \triangleq \frac{3 B D_{\text{FF}} W}{C} + 3 D_{\text{FF}} + 2 B$，约束化为 $3 D_{\text{FF}} N_{\text{FSDP}} + 2 B N_{\text{TP}} \le K$。由均值不等式（AM-GM）：
   $$2 \sqrt{(3 D_{\text{FF}} N_{\text{FSDP}})(2 B N_{\text{TP}})} \le 3 D_{\text{FF}} N_{\text{FSDP}} + 2 B N_{\text{TP}} \le K$$
   两边平方整理得总卡数 $N = N_{\text{FSDP}} N_{\text{TP}}$ 的精确上界：
   $$N \le \frac{K^2}{24 B D_{\text{FF}}} = \frac{\left(\frac{3 B D_{\text{FF}} W}{C} + 3 D_{\text{FF}} + 2 B\right)^2}{24 B D_{\text{FF}}}$$
   在大规模高带宽极限（忽略低阶常数项 $3D_{\text{FF}} + 2B$，等价于近似 $\frac{N-1}{N}\approx 1$）下：
   $$N_{\max}^{\text{shared}} \approx \frac{\left(\frac{3 B D_{\text{FF}} W}{C}\right)^2}{24 B D_{\text{FF}}} = \frac{3 B D_{\text{FF}} W^2}{8 C^2} = \frac{1}{4} N_{\max}^{\text{overlap}}$$
   当共享同一网络瓶颈时，最均衡的配比发生在两条通信轴耗费完全相同的带宽配额处（$N_{\text{FSDP}} = \frac{B W}{2C},\; N_{\text{TP}} = \frac{3 D_{\text{FF}} W}{4C}$），总可扩展设备上限刚好缩水为独立网络拓扑的 **$1/4$**！

{% enddetails %}
