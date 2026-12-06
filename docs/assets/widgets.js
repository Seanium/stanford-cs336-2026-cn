// Interactive Labs for Stanford CS336 (Spring 2026) Chinese Guide
(function () {
  const REGISTRY = {
    'cs336-roadmap'(el) {
      const TRACKS = [
        { k: 'all', t: '全部 22 模块' },
        { k: 'unit1', t: '01 基础与架构 (L01–04)' },
        { k: 'unit2', t: '02 系统与缩放 (L05–11)' },
        { k: 'unit3', t: '03 评测/数据/对齐/多模态 (L12–17)' },
        { k: 'asst', t: '04 五大作业 (A1–A5)' }
      ];
      const MODS = [
        { tr: 'unit1', u: 'lec01-overview-tokenization/', n: 'L01 课程动机与 BPE 分词', d: '苦涩教训、前沿生态全景与 Byte-level BPE 实现' },
        { tr: 'unit1', u: 'lec02-pytorch-accounting/', n: 'L02 PyTorch 与资源核算', d: 'einops、B200/H100 规格、6ND FLOPs 与显存账本' },
        { tr: 'unit1', u: 'lec03-architectures/', n: 'L03 Transformer 现代架构', d: 'Pre-Norm/RMSNorm、SwiGLU、RoPE 与 Muon/SOAP' },
        { tr: 'unit1', u: 'lec04-attention-moe/', n: 'L04 注意力变体与 MoE', d: 'GQA/MLA、Mamba-2/GDN、无辅助损失 MoE 与 MTP' },
        { tr: 'unit2', u: 'lec05-gpus-tpus/', n: 'L05 GPU 与 TPU 微架构', d: 'SM/TMEM、TPU MXU/ICI、Roofline 与并行动机' },
        { tr: 'unit2', u: 'lec06-kernels-triton/', n: 'L06 Profiling 与 Triton 核', d: 'Nsight 剖析、算子融合、CUDA 扩展与手写 Triton' },
        { tr: 'unit2', u: 'lec07-parallelism-collectives/', n: 'L07 集合通信与 DDP/ZeRO', d: 'NVLink/RDMA、AllReduce/ReduceScatter 与 ZeRO-1/2/3' },
        { tr: 'unit2', u: 'lec08-parallelism-3d/', n: 'L08 张量/流水线 3D 并行', d: 'Megatron-LM TP、1F1B 气泡模型、CP/SP 与多维配比' },
        { tr: 'unit2', u: 'lec09-scaling-laws-isoflop/', n: 'L09 Scaling Laws 与 IsoFLOP', d: 'Kaplan vs Chinchilla、IsoFLOP 拟合与 D ≈ 20N' },
        { tr: 'unit2', u: 'lec10-inference/', n: 'L10 LLM 推理系统', d: 'Prefill/Decode 分化、MLA/CLA、量化、投机采样与批调度' },
        { tr: 'unit2', u: 'lec11-scaling-laws-mup/', n: 'L11 μP 迁移与缩放工程', d: '过训练权衡、μP 超参零样本迁移与 Marin 案例' },
        { tr: 'unit3', u: 'lec12-evaluation/', n: 'L12 大模型评估体系', d: 'HLE/ARC-AGI-3/SWE-rebench/Cybench 与数据污染检验' },
        { tr: 'unit3', u: 'lec13-data-sources/', n: 'L13 预训练数据来源', d: 'Common Crawl WARC/WET、FineWeb/DCLM/Dolmino/CommonPile' },
        { tr: 'unit3', u: 'lec14-data-processing/', n: 'L14 数据清洗、去重与合成', d: 'FastText 过滤、Bloom/MinHash LSH、RegMix 与 OpenThoughts' },
        { tr: 'unit3', u: 'lec15-post-training-sft-rlhf/', n: 'L15 Mid-training、SFT 与 RLHF', d: '长上下文退火、SFT 配方、奖励模型、PPO 与 DPO' },
        { tr: 'unit3', u: 'lec16-rlvr-grpo/', n: 'L16 RLVR 与 GRPO 强化学习', d: '可验证奖励、GRPO 无 Critic 优势与异步 Rollout 调度' },
        { tr: 'unit3', u: 'lec17-multimodality/', n: 'L17 多模态基础模型', d: 'CLIP/SigLIP、AnyRes/M-RoPE 与 Chameleon 原生多模态' },
        { tr: 'asst', u: 'asst1-basics/', n: 'Asst 1 · BPE 与 Transformer', d: '47 页规范与 cs336_basics 完整实现 + B200 榜单' },
        { tr: 'asst', u: 'asst2-systems/', n: 'Asst 2 · FlashAttention-2 与并行', d: '48 页规范、Triton FA-2 与 DDP/ZeRO-1 系统优化' },
        { tr: 'asst', u: 'asst3-scaling/', n: 'Asst 3 · Chinchilla 拟合实战', d: '8 页规范、IsoFLOP API 采样与外推曲线拟合' },
        { tr: 'asst', u: 'asst4-data/', n: 'Asst 4 · 数据清洗与去重流水线', d: '16 页规范、WARC 提取、质量分类与 MinHash LSH' },
        { tr: 'asst', u: 'asst5-alignment/', n: 'Asst 5 · 数学 GRPO 与安全 DPO', d: '39+18 页规范、SFT/EI/GRPO 与可选 DPO 对齐' }
      ];
      let cur = 'all';
      function render() {
        const list = cur === 'all' ? MODS : MODS.filter(m => m.tr === cur);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互课程地图 · 逐讲定位全部 17 讲与 5 大官方作业</div>
            <div class="w-btn-group">${TRACKS.map(t => `<button type="button" class="w-btn ${t.k === cur ? 'active' : ''}" data-k="${t.k}">${t.t}</button>`).join('')}</div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:0.6rem;">
            ${list.map(m => `<a href="${m.u}" style="display:block;padding:0.72rem 0.85rem;border-radius:8px;border:1px solid var(--border);background:var(--bg);text-decoration:none;color:var(--text);"><div style="font-weight:700;font-size:0.84rem;color:var(--primary);margin-bottom:0.2rem;">${m.n} →</div><div style="font-size:0.77rem;color:var(--text-muted);line-height:1.5;">${m.d}</div></a>`).join('')}
          </div>
        `;
        el.querySelectorAll('[data-k]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.k; render(); }));
      }
      render();
    },

    'cs336-bpe-lab'(el) {
      const INITIAL = ['l','o','w','_','l','o','w','e','r','_','n','e','w','e','s','t','_','w','i','d','e','s','t','_','l','o','w','e','s','t'];
      let step = 0;
      function computeSteps() {
        let toks = INITIAL.slice();
        const hist = [{ toks: toks.slice(), merged: '初始字节序列（无合并）', pairCount: 0 }];
        for (let s = 0; s < 7; s++) {
          const counts = new Map();
          for (let i = 0; i < toks.length - 1; i++) {
            const k = toks[i] + '\0' + toks[i + 1];
            counts.set(k, (counts.get(k) || 0) + 1);
          }
          let bestK = null, bestV = 1;
          for (const [k, v] of counts) {
            if (v > bestV || (v === bestV && bestK && k > bestK)) { bestV = v; bestK = k; }
          }
          if (!bestK) break;
          const [a, b] = bestK.split('\0');
          const ab = a + b;
          const next = [];
          for (let i = 0; i < toks.length; ) {
            if (i + 1 < toks.length && toks[i] === a && toks[i + 1] === b) { next.push(ab); i += 2; }
            else { next.push(toks[i]); i += 1; }
          }
          toks = next;
          hist.push({ toks: toks.slice(), merged: `(${a}, ${b}) → "${ab}"`, pairCount: bestV });
        }
        return hist;
      }
      const HIST = computeSteps();
      function render() {
        const cur = HIST[step];
        const ratio = (INITIAL.length / cur.toks.length).toFixed(2);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互模拟器 · BPE 逐轮高频字节对合并（Merge Step ${step}/${HIST.length - 1}）</div>
            <div class="w-btn-group">
              <button type="button" class="w-btn" data-d="-1" ${step === 0 ? 'disabled' : ''}>← 上一步</button>
              <button type="button" class="w-btn active" data-d="1" ${step === HIST.length - 1 ? 'disabled' : ''}>下一步合并 →</button>
              <button type="button" class="w-btn" data-reset>重置</button>
            </div>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:5px;margin-bottom:0.75rem;">
            ${cur.toks.map(t => `<span style="padding:3px 7px;border-radius:5px;font-family:var(--font-mono);font-size:0.8rem;border:1px solid ${t.length > 1 ? 'var(--primary)' : 'var(--border)'};background:${t.length > 1 ? 'var(--primary-soft)' : 'var(--bg)'};font-weight:${t.length > 1 ? '700' : '400'};">${t}</span>`).join('')}
          </div>
          <div class="w-kpis">
            <div class="w-kpi"><div class="w-kpi-label">本步合并规则</div><div class="w-kpi-val" style="font-size:0.88rem;">${cur.merged}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">当前 Token 数</div><div class="w-kpi-val">${cur.toks.length} / ${INITIAL.length}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">压缩比 (Bytes/Token)</div><div class="w-kpi-val">${ratio}×</div></div>
          </div>
        `;
        el.querySelectorAll('[data-d]').forEach(b => b.addEventListener('click', () => { step = Math.max(0, Math.min(HIST.length - 1, step + (+b.dataset.d))); render(); }));
        const r = el.querySelector('[data-reset]');
        if (r) r.addEventListener('click', () => { step = 0; render(); });
      }
      render();
    },

    'cs336-accounting'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互账本 · Transformer 训练 FLOPs、AdamW 显存与 H100 训练时间核算</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>参数量 N (B)</span><span class="w-val" data-vn>7 B</span></span><input type="range" min="1" max="70" step="1" value="7" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>训练 Token 量 D (T)</span><span class="w-val" data-vd>1.0 T</span></span><input type="range" min="0.1" max="15" step="0.1" value="1.0" data-d /></label>
          <label class="w-field"><span class="w-field-row"><span>H100 卡数 / MFU 45%</span><span class="w-val" data-vg>64 卡</span></span><input type="range" min="8" max="2048" step="8" value="64" data-g /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const nEl = el.querySelector('[data-n]'), dEl = el.querySelector('[data-d]'), gEl = el.querySelector('[data-g]');
      const vn = el.querySelector('[data-vn]'), vd = el.querySelector('[data-vd]'), vg = el.querySelector('[data-vg]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const N = +nEl.value, D = +dEl.value, G = +gEl.value;
        vn.textContent = `${N} B`; vd.textContent = `${D.toFixed(1)} T`; vg.textContent = `${G} 卡`;
        const totalFlops = 6 * N * 1e9 * D * 1e12;
        const effectiveTflops = 989 * 0.45 * G; // H100 BF16 989 TFLOPS @ 45% MFU
        const days = totalFlops / (effectiveTflops * 1e12 * 86400);
        const memStaticGB = N * 16; // 16 bytes/param (BF16 weight 2 + BF16 grad 2 + FP32 master/m/v 12)
        const dOverN = (D * 1000) / N;
        badge.textContent = `D/N = ${dOverN.toFixed(0)} tokens/param`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">总计算量 (6ND)</div><div class="w-kpi-val">${(totalFlops / 1e21).toFixed(2)} × 10²¹</div></div>
          <div class="w-kpi"><div class="w-kpi-label">静态显存 (16B/参数)</div><div class="w-kpi-val">${memStaticGB.toFixed(0)} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">混合精度单卡可行?</div><div class="w-kpi-val" style="color:${memStaticGB <= 70 ? '#16a34a' : '#dc2626'}">${memStaticGB <= 70 ? '单卡 H100 可容纳' : `需至少 ${Math.ceil(memStaticGB / 64)} 卡切分`}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">预计训练时长</div><div class="w-kpi-val">${days < 1 ? `${(days * 24).toFixed(1)} 小时` : `${days.toFixed(1)} 天`}</div></div>
        `;
      }
      [nEl, dEl, gEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'cs336-chinchilla'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互实验室 · Chinchilla IsoFLOP 最优分配与过训练（Over-training）权衡</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>总训练算力预算 log₁₀(C)</span><span class="w-val" data-vc>10²³ FLOPs</span></span><input type="range" min="20" max="26" step="0.5" value="23" data-c /></label>
          <label class="w-field"><span class="w-field-row"><span>Token-to-Param 倍率 (D/N)</span><span class="w-val" data-vr>20× (Chinchilla)</span></span><input type="range" min="10" max="300" step="10" value="20" data-r /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const cEl = el.querySelector('[data-c]'), rEl = el.querySelector('[data-r]');
      const vc = el.querySelector('[data-vc]'), vr = el.querySelector('[data-vr]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const exp = +cEl.value, ratio = +rEl.value;
        const C = Math.pow(10, exp);
        vc.textContent = `10^${exp} FLOPs`;
        vr.textContent = ratio === 20 ? '20× (Chinchilla 最优)' : `${ratio}× (面向推理过训练)`;
        const Nopt = Math.sqrt(C / (6 * 20));
        const Dopt = 20 * Nopt;
        const Ncur = Math.sqrt(C / (6 * ratio));
        const Dcur = ratio * Ncur;
        // Chinchilla Eq. 10 parametric loss: E + A/N^alpha + B/D^beta
        const lossFn = (N, D) => 1.69 + 406.4 / Math.pow(N, 0.34) + 410.7 / Math.pow(D, 0.28);
        const lOpt = lossFn(Nopt, Dopt);
        const lCur = lossFn(Ncur, Dcur);
        const inferSpeedup = Nopt / Ncur;
        badge.textContent = `推理模型缩小 ${inferSpeedup.toFixed(2)}×`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">Chinchilla 最优 N* / D*</div><div class="w-kpi-val" style="font-size:0.9rem;">${(Nopt / 1e9).toFixed(2)}B / ${(Dopt / 1e12).toFixed(2)}T</div></div>
          <div class="w-kpi"><div class="w-kpi-label">当前配置 N / D</div><div class="w-kpi-val" style="font-size:0.9rem;">${(Ncur / 1e9).toFixed(2)}B / ${(Dcur / 1e12).toFixed(2)}T</div></div>
          <div class="w-kpi"><div class="w-kpi-label">预测 Loss (vs 最优)</div><div class="w-kpi-val">${lCur.toFixed(3)} (+${(lCur - lOpt).toFixed(3)})</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Decode 推理速度增益</div><div class="w-kpi-val">${inferSpeedup.toFixed(2)}×</div></div>
        `;
      }
      [cEl, rEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'cs336-parallel-mem'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互对比 · DDP / ZeRO-1 / ZeRO-2 / ZeRO-3 (FSDP) 单卡显存与通信量</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>模型参数量 Ψ (B)</span><span class="w-val" data-vp>7 B</span></span><input type="range" min="1" max="70" step="1" value="7" data-p /></label>
          <label class="w-field"><span class="w-field-row"><span>数据并行度 N_d (GPU数)</span><span class="w-val" data-vd>8</span></span><input type="range" min="2" max="64" step="2" value="8" data-d /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const pEl = el.querySelector('[data-p]'), dEl = el.querySelector('[data-d]');
      const vp = el.querySelector('[data-vp]'), vd = el.querySelector('[data-vd]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const P = +pEl.value, Nd = +dEl.value;
        vp.textContent = `${P} B`; vd.textContent = `${Nd} 卡`;
        const ddp = P * 16;
        const z1 = P * (4 + 12 / Nd);
        const z2 = P * (2 + 14 / Nd);
        const z3 = P * (16 / Nd);
        badge.textContent = `ZeRO-3 压缩 ${(ddp / z3).toFixed(0)}× 静态显存（通信 1.5×）`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">DDP (2Ψ 通信)</div><div class="w-kpi-val">${ddp.toFixed(1)} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">ZeRO-1 (2Ψ 通信)</div><div class="w-kpi-val">${z1.toFixed(1)} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">ZeRO-2 (2Ψ 通信)</div><div class="w-kpi-val">${z2.toFixed(1)} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">ZeRO-3/FSDP (3Ψ 通信)</div><div class="w-kpi-val" style="color:var(--primary)">${z3.toFixed(1)} GB</div></div>
        `;
      }
      [pEl, dEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'cs336-grpo-kl'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互实验 · GRPO 组内相对优势（Group Relative Advantage）实时计算</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>组内正确回答数 k / G=8</span><span class="w-val" data-vk>3 / 8</span></span><input type="range" min="0" max="8" step="1" value="3" data-k /></label>
          <label class="w-field"><span class="w-field-row"><span>归一化方式</span><span class="w-val" data-vm>标准 GRPO (÷ std)</span></span><input type="range" min="0" max="1" step="1" value="0" data-m /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const kEl = el.querySelector('[data-k]'), mEl = el.querySelector('[data-m]');
      const vk = el.querySelector('[data-vk]'), vm = el.querySelector('[data-vm]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const G = 8, k = +kEl.value, dr = +mEl.value === 1;
        vk.textContent = `${k} / ${G}`;
        vm.textContent = dr ? 'Dr. GRPO (去 std 除数)' : '标准 GRPO (÷ std)';
        const mean = k / G;
        const std = Math.sqrt(mean * (1 - mean));
        let aPos = 0, aNeg = 0;
        if (k === 0 || k === G) { aPos = 0; aNeg = 0; }
        else if (dr) { aPos = 1 - mean; aNeg = -mean; }
        else { aPos = (1 - mean) / std; aNeg = -mean / std; }
        badge.textContent = (k === 0 || k === G) ? '梯度消失：组内全对或全错（A=0）' : '有效梯度信号（无需 Critic 网络）';
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">组均值 μ</div><div class="w-kpi-val">${mean.toFixed(3)}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">组标准差 σ</div><div class="w-kpi-val">${std.toFixed(3)}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">正确样本优势 A⁺</div><div class="w-kpi-val" style="color:#16a34a">+${aPos.toFixed(2)}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">错误样本优势 A⁻</div><div class="w-kpi-val" style="color:#dc2626">${aNeg.toFixed(2)}</div></div>
        `;
      }
      [kEl, mEl].forEach(i => i.addEventListener('input', draw));
      draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
