/* ==========================================================================
   Chap 1 - Chap 3 专属交互实验室（纯原生 Vanilla JS，零外部依赖，离线可用）
   Chap 1:
     1. 激活函数与深层网络梯度消失实验室 (#lab-chap01-activation)
     2. BN / LN / IN / GN 归一化维度与实时手算器 (#lab-chap01-norm)
     3. L1 vs L2 权重衰减轨迹 & Dropout 期望缩放实验室 (#lab-chap01-reg)
   Chap 2:
     4. 2D 卷积逐格步进与感受野实验室（复现课件 P12-P16）(#lab-chap02-conv)
     5. 特征图尺寸、池化与 FCN vs CNN 参数量对比计算器 (#lab-chap02-params)
   Chap 3:
     6. GAN 极小极大博弈与 MMGAN vs NSGAN 梯度实验室 (#lab-chap03-minmax)
     7. JS 散度失效 vs Wasserstein 推土机距离 & 模式崩塌模拟器 (#lab-chap03-div)
   ========================================================================== */

(function () {
  /* ========================================================================
     CHAP 1 - LAB 1: 激活函数与深层网络梯度消失实验室
     ======================================================================== */
  function initChap01ActivationLab() {
    const root = document.getElementById("lab-chap01-activation");
    if (!root) return;

    const acts = {
      sigmoid: {
        name: "Sigmoid",
        formula: "σ(z) = 1 / (1 + e⁻ᶻ)，σ'(z) = σ(z)(1 − σ(z))",
        f: (z) => 1 / (1 + Math.exp(-z)),
        df: (z) => {
          const s = 1 / (1 + Math.exp(-z));
          return s * (1 - s);
        },
        yMin: -0.2,
        yMax: 1.2,
        note: "Sigmoid 导数最大值仅在 z=0 处达到 0.25；一旦 |z|>3 进入饱和区，导数几乎归零。10 层连乘 0.25¹⁰ ≈ 9.5×10⁻⁷，浅层参数完全学不动！"
      },
      tanh: {
        name: "Tanh",
        formula: "tanh(z) = (eᶻ − e⁻ᶻ)/(eᶻ + e⁻ᶻ)，tanh'(z) = 1 − tanh²(z)",
        f: (z) => Math.tanh(z),
        df: (z) => {
          const t = Math.tanh(z);
          return 1 - t * t;
        },
        yMin: -1.2,
        yMax: 1.2,
        note: "Tanh 以 0 为中心（导数最大可达 1.0），比 Sigmoid 好一些；但当 |z|>3 时同样会进入饱和区导致导数趋近于 0。"
      },
      relu: {
        name: "ReLU",
        formula: "ReLU(z) = max(0, z)，正半轴导数恒为 1，负半轴恒为 0",
        f: (z) => (z > 0 ? z : 0),
        df: (z) => (z > 0 ? 1 : 0),
        yMin: -1,
        yMax: 6,
        note: "正区间非饱和（导数恒为 1），连乘多少层梯度都不会衰减！但若 z 长期小于 0，导数恒为 0 会出现「神经元死亡（Dead ReLU）」。"
      },
      leaky: {
        name: "Leaky ReLU",
        formula: "LeakyReLU(z) = max(0.1z, z)，正半轴导数 1，负半轴导数 0.1",
        f: (z) => (z > 0 ? z : 0.1 * z),
        df: (z) => (z > 0 ? 1 : 0.1),
        yMin: -1,
        yMax: 6,
        note: "在负区间保留微小斜率（如 0.1 或 0.01），既保住了正半轴不饱和的优势，又彻底避免了 ReLU 负区神经元永久死亡。"
      }
    };

    let actKey = "sigmoid";
    let curZ = 2.0;
    let depth = 8;

    function fmtSci(v) {
      if (v === 0) return "0（彻底归零！）";
      if (v >= 0.001) return v.toFixed(4);
      return v.toExponential(2);
    }

    function render() {
      const a = acts[actKey];
      const fz = a.f(curZ);
      const dfz = a.df(curZ);
      const chainVal = Math.pow(Math.abs(dfz), depth);

      // Build SVG plot for f(z) and f'(z)
      const W = 560, H = 220, padL = 44, padR = 20, padT = 18, padB = 30;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;
      const mapX = (z) => padL + ((z + 6) / 12) * plotW;
      const mapY = (y) => padT + (1 - (y - a.yMin) / (a.yMax - a.yMin)) * plotH;
      const mapYDeriv = (y) => padT + (1 - (y - (-0.1)) / 1.3) * plotH;

      let pathF = "";
      let pathD = "";
      for (let i = 0; i <= 120; i++) {
        const z = -6 + (12 * i) / 120;
        const x = mapX(z).toFixed(1);
        const yf = Math.max(padT, Math.min(H - padB, mapY(a.f(z)))).toFixed(1);
        const yd = Math.max(padT, Math.min(H - padB, mapYDeriv(a.df(z)))).toFixed(1);
        pathF += (i === 0 ? "M" : "L") + `${x} ${yf} `;
        pathD += (i === 0 ? "M" : "L") + `${x} ${yd} `;
      }

      const cx = mapX(curZ).toFixed(1);
      const cyF = Math.max(padT, Math.min(H - padB, mapY(fz))).toFixed(1);
      const cyD = Math.max(padT, Math.min(H - padB, mapYDeriv(dfz))).toFixed(1);
      const zeroX = mapX(0).toFixed(1);
      const zeroY = Math.max(padT, Math.min(H - padB, mapY(0))).toFixed(1);

      // Attenuation visual across layers (Layer L -> Layer 1)
      let layerBars = "";
      const showLayers = Math.min(depth, 10);
      for (let k = 1; k <= showLayers; k++) {
        const stepIdx = Math.round((k / showLayers) * depth);
        const mag = Math.pow(Math.abs(dfz), stepIdx);
        const pct = Math.max(2, Math.min(100, mag * 100));
        const col = mag > 0.3 ? "var(--green)" : mag > 0.02 ? "var(--amber)" : "var(--rose)";
        layerBars += `
          <div style="display:flex;flex-direction:column;align-items:center;flex:1;min-width:34px;">
            <div style="height:56px;width:18px;background:var(--bg-elevated);border:1px solid var(--border);border-radius:4px;display:flex;align-items:flex-end;overflow:hidden;">
              <div style="width:100%;height:${pct.toFixed(1)}%;background:${col};transition:height 0.2s;"></div>
            </div>
            <div style="font-size:0.7rem;color:var(--text-muted);margin-top:3px;">回传${stepIdx}层</div>
          </div>
        `;
      }

      const statusBadge =
        chainVal >= 0.5
          ? `<span style="color:var(--green);font-weight:800;">✅ 梯度健康无损</span>`
          : chainVal >= 0.01
            ? `<span style="color:var(--amber);font-weight:800;">⚠️ 梯度明显衰减</span>`
            : `<span style="color:var(--rose);font-weight:800;">🚨 严重梯度消失！浅层几乎停止学习</span>`;

      root.innerHTML = `
        <div class="pill-group">
          ${Object.entries(acts).map(([k, v]) => `
            <button class="pill-btn ${actKey === k ? "active" : ""}" data-act="${k}">${v.name}</button>
          `).join("")}
        </div>
        <div style="font-size:0.84rem;font-family:var(--font-mono);color:var(--text-secondary);margin-bottom:10px;">
          ${a.formula}
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;align-items:center;">
          <div class="figure-stage svg-stage" style="padding:10px;">
            <svg viewBox="0 0 ${W} ${H}" width="100%" style="height:auto;font-family:var(--font-sans);">
              <line x1="${padL}" y1="${zeroY}" x2="${W - padR}" y2="${zeroY}" stroke="var(--border-strong)" stroke-width="1.2"/>
              <line x1="${zeroX}" y1="${padT}" x2="${zeroX}" y2="${H - padB}" stroke="var(--border-strong)" stroke-width="1.2"/>
              <path d="${pathF}" fill="none" stroke="#2563eb" stroke-width="2.6"/>
              <path d="${pathD}" fill="none" stroke="#e11d48" stroke-width="2.2" stroke-dasharray="6,4"/>
              <line x1="${cx}" y1="${padT}" x2="${cx}" y2="${H - padB}" stroke="var(--amber)" stroke-width="1.4" stroke-dasharray="3,3"/>
              <circle cx="${cx}" cy="${cyF}" r="5.5" fill="#2563eb" stroke="#fff" stroke-width="1.5"/>
              <circle cx="${cx}" cy="${cyD}" r="5.5" fill="#e11d48" stroke="#fff" stroke-width="1.5"/>
              <text x="${padL + 8}" y="${padT + 14}" font-size="11.5" font-weight="700" fill="#2563eb">━ 函数值 f(z)</text>
              <text x="${padL + 115}" y="${padT + 14}" font-size="11.5" font-weight="700" fill="#e11d48">┅ 导数 f'(z) [0~1.2刻度]</text>
              <text x="${W - padR - 4}" y="${H - 8}" text-anchor="end" font-size="11" fill="var(--text-muted)">z ∈ [-6, 6]</text>
              <text x="${cx}" y="${H - 8}" text-anchor="middle" font-size="11" font-weight="800" fill="var(--amber)">z=${curZ.toFixed(1)}</text>
            </svg>
          </div>

          <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:10px;border:1px solid var(--border);">
            <label style="display:block;font-size:0.84rem;margin-bottom:10px;">
              输入线性加权值 <strong>z = ${curZ.toFixed(1)}</strong>（拖向两端观察饱和区）
              <input type="range" id="c1-z-slider" min="-6" max="6" step="0.2" value="${curZ}" style="width:100%;margin-top:4px;">
            </label>
            <label style="display:block;font-size:0.84rem;margin-bottom:12px;">
              网络隐藏层深度 <strong>L = ${depth} 层</strong>
              <input type="range" id="c1-depth-slider" min="1" max="20" step="1" value="${depth}" style="width:100%;margin-top:4px;">
            </label>
            <div style="background:var(--bg-elevated);padding:10px 12px;border-radius:8px;border:1px solid var(--border);font-size:0.84rem;line-height:1.75;">
              <div>当前输出 <strong>f(${curZ.toFixed(1)}) = ${fz.toFixed(3)}</strong>，单层导数 <strong style="color:var(--rose);">f'(${curZ.toFixed(1)}) = ${dfz.toFixed(3)}</strong></div>
              <div>反向连乘 <strong>${depth}</strong> 层后剩余梯度比例 <strong>|f'(z)|ᴸ = ${fmtSci(chainVal)}</strong></div>
              <div style="margin-top:4px;">诊断：${statusBadge}</div>
            </div>
            <div style="margin-top:10px;display:flex;gap:4px;align-items:flex-end;">
              ${layerBars}
            </div>
          </div>
        </div>
        <div style="margin-top:10px;font-size:0.84rem;color:var(--teal);background:var(--bg-subtle);padding:10px 12px;border-radius:8px;">
          💡 <strong>原理解读：</strong>${a.note}
        </div>
      `;

      root.querySelectorAll("[data-act]").forEach((b) => {
        b.addEventListener("click", () => { actKey = b.dataset.act; render(); });
      });
      root.querySelector("#c1-z-slider")?.addEventListener("input", (e) => { curZ = Number(e.target.value); render(); });
      root.querySelector("#c1-depth-slider")?.addEventListener("input", (e) => { depth = Number(e.target.value); render(); });
    }

    render();
  }

  /* ========================================================================
     CHAP 1 - LAB 2: BN / LN / IN / GN 归一化维度与手算可视化器
     ======================================================================== */
  function initChap01NormLab() {
    const root = document.getElementById("lab-chap01-norm");
    if (!root) return;

    // Concrete mini-batch: N=2 samples, C=4 channels, S=2 spatial positions (H*W=2)
    const data = [
      // Sample 0
      [[2, 4], [10, 14], [1, 3], [8, 12]],
      // Sample 1
      [[6, 8], [12, 16], [5, 7], [4, 8]]
    ];

    const modes = {
      bn: {
        name: "Batch Norm (BN)",
        axis: "跨样本 (N) + 空间 (H,W)，按单个通道 C 独立统计",
        use: "CV 图像大 Batch 首选；缺陷：小 Batch 方差不准、训练测试不一致。",
        groupOf: (n, c) => `通道 C${c + 1}（跨样本 N1,N2）`
      },
      ln: {
        name: "Layer Norm (LN)",
        axis: "单个样本 (N 固定)，跨所有通道 (C) + 空间 (H,W) 统计",
        use: "Transformer / 大语言模型（LLM）标配，完全不依赖 Batch 大小！",
        groupOf: (n) => `样本 N${n + 1}（全部 4 个通道）`
      },
      in: {
        name: "Instance Norm (IN)",
        axis: "单个样本 + 单个通道，仅在空间 (H,W) 内部统计",
        use: "图像风格迁移、图像生成（去除单张图单通道的对比度/亮度差异）。",
        groupOf: (n, c) => `样本 N${n + 1} · 通道 C${c + 1}`
      },
      gn: {
        name: "Group Norm (GN, 2组)",
        axis: "单个样本内把通道分成 2 组 (C1-C2 / C3-C4)，组内跨空间统计",
        use: "目标检测/分割等受显存限制、只能用极小 Batch（如 N=1,2）时的稳定替代！",
        groupOf: (n, c) => `样本 N${n + 1} · 第${c < 2 ? 1 : 2}组(C${c < 2 ? "1-2" : "3-4"})`
      }
    };

    let mode = "bn";
    let selN = 0;
    let selC = 0;

    function render() {
      const m = modes[mode];
      const activeGroup = m.groupOf(selN, selC);

      // Collect all values in activeGroup
      const vals = [];
      for (let n = 0; n < 2; n++) {
        for (let c = 0; c < 4; c++) {
          if (m.groupOf(n, c) === activeGroup) {
            vals.push(data[n][c][0], data[n][c][1]);
          }
        }
      }
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      const variance = vals.reduce((a, b) => a + (b - mean) * (b - mean), 0) / vals.length;
      const std = Math.sqrt(variance);

      const sampleHtml = [0, 1].map((n) => {
        const rows = [0, 1, 2, 3].map((c) => {
          const inGroup = m.groupOf(n, c) === activeGroup;
          const v0 = data[n][c][0];
          const v1 = data[n][c][1];
          const n0 = std > 1e-6 ? ((v0 - mean) / std).toFixed(2) : "0.00";
          const n1 = std > 1e-6 ? ((v1 - mean) / std).toFixed(2) : "0.00";
          return `
            <tr data-pick="${n}-${c}" style="cursor:pointer;${inGroup ? "background:var(--primary-soft);outline:2px solid var(--primary);" : ""}">
              <td style="font-weight:700;padding:6px 8px;">C${c + 1}</td>
              <td style="text-align:center;padding:6px 8px;font-family:var(--font-mono);">${v0}${inGroup ? ` <span style="color:var(--primary);font-weight:700;">→ ${n0}</span>` : ""}</td>
              <td style="text-align:center;padding:6px 8px;font-family:var(--font-mono);">${v1}${inGroup ? ` <span style="color:var(--primary);font-weight:700;">→ ${n1}</span>` : ""}</td>
            </tr>
          `;
        }).join("");

        return `
          <div style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:10px;padding:10px 12px;">
            <div style="font-size:0.84rem;font-weight:800;margin-bottom:6px;color:var(--text);">样本 Sample N${n + 1}</div>
            <table style="width:100%;border-collapse:collapse;font-size:0.82rem;">
              <thead>
                <tr>
                  <th style="padding:4px 8px;text-align:left;">通道</th>
                  <th style="padding:4px 8px;text-align:center;">像素 1</th>
                  <th style="padding:4px 8px;text-align:center;">像素 2</th>
                </tr>
              </thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        `;
      }).join("");

      root.innerHTML = `
        <div class="pill-group">
          ${Object.entries(modes).map(([k, v]) => `
            <button class="pill-btn ${mode === k ? "active" : ""}" data-nmode="${k}">${v.name}</button>
          `).join("")}
        </div>
        <div style="font-size:0.84rem;color:var(--text-secondary);margin-bottom:10px;">
          <strong>统计范围：</strong>${m.axis}（点击下表任意一行切换高亮分组）
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;margin-bottom:12px;">
          ${sampleHtml}
        </div>
        <div style="background:var(--bg-subtle);padding:12px 14px;border-radius:10px;border-left:3px solid var(--primary);font-size:0.85rem;line-height:1.7;">
          <div><strong>当前高亮分组：</strong>${activeGroup}（共 <strong>${vals.length}</strong> 个数值：<code>[${vals.join(", ")}]</code>）</div>
          <div>均值 <strong>μ = ${mean.toFixed(2)}</strong>，方差 <strong>σ² = ${variance.toFixed(2)}</strong>，标准差 <strong>σ = ${std.toFixed(2)}</strong>（归一化公式 $\\hat{x} = (x-\\mu)/\\sigma$）</div>
          <div style="color:var(--teal);margin-top:4px;">💡 <strong>适用场景：</strong>${m.use}</div>
        </div>
      `;

      root.querySelectorAll("[data-nmode]").forEach((b) => {
        b.addEventListener("click", () => { mode = b.dataset.nmode; render(); });
      });
      root.querySelectorAll("[data-pick]").forEach((tr) => {
        tr.addEventListener("click", () => {
          const [n, c] = tr.dataset.pick.split("-").map(Number);
          selN = n;
          selC = c;
          render();
        });
      });

      if (typeof window.renderMathInElement === "function") {
        window.renderMathInElement(root, { delimiters: [{ left: "$", right: "$", display: false }], throwOnError: false });
      }
    }

    render();
  }

  /* ========================================================================
     CHAP 1 - LAB 3: L1 vs L2 权重衰减 & Dropout 期望缩放实验室
     ======================================================================== */
  function initChap01RegLab() {
    const root = document.getElementById("lab-chap01-reg");
    if (!root) return;

    let tab = "reg"; // reg | dropout
    let w0 = 3.0;
    let lambda = 0.25;
    let lr = 0.2;

    let dropP = 0.5;
    let mask = [true, false, true, false];
    const inputs = [2.0, 2.0, 2.0, 2.0];
    const weights = [1.0, 1.0, 1.0, 1.0];

    function render() {
      if (tab === "reg") {
        const steps = 25;
        const l2Path = [w0];
        const l1Path = [w0];
        let w2 = w0;
        let w1 = w0;
        for (let t = 1; t <= steps; t++) {
          // Pure regularization pull (assume data gradient = 0 near optimum to highlight decay behavior)
          w2 = (1 - lr * lambda) * w2;
          const sgn = w1 > 0 ? 1 : w1 < 0 ? -1 : 0;
          const nextW1 = w1 - lr * lambda * sgn;
          // Snap to 0 if crossing 0
          w1 = w1 * nextW1 <= 0 ? 0 : nextW1;
          l2Path.push(w2);
          l1Path.push(w1);
        }

        const W = 560, H = 195, pL = 42, pR = 20, pT = 18, pB = 28;
        const mapX = (t) => pL + (t / steps) * (W - pL - pR);
        const mapY = (w) => pT + (1 - w / 5.2) * (H - pT - pB);
        const poly2 = l2Path.map((w, t) => `${mapX(t).toFixed(1)},${mapY(w).toFixed(1)}`).join(" ");
        const poly1 = l1Path.map((w, t) => `${mapX(t).toFixed(1)},${mapY(w).toFixed(1)}`).join(" ");
        const zeroStep = l1Path.findIndex((v) => v === 0);

        root.innerHTML = `
          <div class="pill-group">
            <button class="pill-btn active" data-rtab="reg">⚖️ L1 vs L2 权重衰减轨迹对比</button>
            <button class="pill-btn" data-rtab="dropout">🎲 Dropout 训练/测试缩放验证</button>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px;align-items:center;">
            <div class="figure-stage svg-stage" style="padding:10px;">
              <svg viewBox="0 0 ${W} ${H}" width="100%" style="height:auto;font-family:var(--font-sans);">
                <line x1="${pL}" y1="${mapY(0)}" x2="${W - pR}" y2="${mapY(0)}" stroke="var(--border-strong)" stroke-width="1.5"/>
                <line x1="${pL}" y1="${pT}" x2="${pL}" y2="${mapY(0)}" stroke="var(--border-strong)" stroke-width="1.5"/>
                <polyline points="${poly2}" fill="none" stroke="#2563eb" stroke-width="2.8"/>
                <polyline points="${poly1}" fill="none" stroke="#e11d48" stroke-width="2.8"/>
                <text x="${pL + 10}" y="${pT + 14}" font-size="11.5" font-weight="700" fill="#2563eb">━ L2 权重衰减：(1−ηλ)w（指数趋近 0，永不归零）</text>
                <text x="${pL + 10}" y="${pT + 32}" font-size="11.5" font-weight="700" fill="#e11d48">━ L1 恒定扣减：w−ηλ·sgn(w)（直线撞 0，强稀疏！）</text>
                <text x="${W - pR}" y="${H - 8}" text-anchor="end" font-size="11" fill="var(--text-muted)">迭代步数 t (0 → ${steps})</text>
                <text x="${pL - 6}" y="${mapY(0) + 4}" text-anchor="end" font-size="11" fill="var(--text-muted)">0</text>
              </svg>
            </div>
            <div style="background:var(--bg-subtle);padding:14px;border-radius:10px;border:1px solid var(--border);font-size:0.84rem;">
              <label style="display:block;margin-bottom:8px;">初始权重 <strong>w₀ = ${w0.toFixed(1)}</strong>
                <input type="range" id="r-w0" min="0.5" max="5.0" step="0.5" value="${w0}" style="width:100%;">
              </label>
              <label style="display:block;margin-bottom:8px;">正则强度 <strong>λ = ${lambda.toFixed(2)}</strong>
                <input type="range" id="r-lam" min="0.05" max="0.80" step="0.05" value="${lambda}" style="width:100%;">
              </label>
              <label style="display:block;margin-bottom:10px;">学习率 <strong>η = ${lr.toFixed(2)}</strong>
                <input type="range" id="r-lr" min="0.05" max="0.50" step="0.05" value="${lr}" style="width:100%;">
              </label>
              <div style="background:var(--bg-elevated);padding:10px;border-radius:8px;border:1px solid var(--border);line-height:1.7;">
                <div>第 25 步 L2 权重：<strong style="color:var(--primary);">${l2Path[steps].toFixed(4)}</strong>（变小但仍 &gt; 0）</div>
                <div>第 25 步 L1 权重：<strong style="color:var(--rose);">${l1Path[steps].toFixed(4)}</strong>（${zeroStep > 0 ? `第 ${zeroStep} 步精确归零！` : "正以恒定步长逼近 0"}）</div>
              </div>
            </div>
          </div>
        `;
      } else {
        const activeCount = mask.filter(Boolean).length;
        const trainZ = mask.reduce((acc, on, i) => acc + (on ? inputs[i] * weights[i] : 0), 0);
        const expectedTrainZ = inputs.reduce((a, x, i) => a + x * weights[i], 0) * (1 - dropP);
        const testNoScale = inputs.reduce((a, x, i) => a + x * weights[i], 0);
        const testScaled = testNoScale * (1 - dropP);

        root.innerHTML = `
          <div class="pill-group">
            <button class="pill-btn" data-rtab="reg">⚖️ L1 vs L2 权重衰减轨迹对比</button>
            <button class="pill-btn active" data-rtab="dropout">🎲 Dropout 训练/测试缩放验证</button>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:12px;">
            <label style="font-size:0.86rem;flex:1;min-width:220px;">
              丢弃率 <strong>p = ${(dropP * 100).toFixed(0)}%</strong>（保留率 1 − p = ${((1 - dropP) * 100).toFixed(0)}%）
              <input type="range" id="d-p" min="0.1" max="0.8" step="0.1" value="${dropP}" style="width:100%;margin-top:4px;">
            </label>
            <button class="pill-btn active" id="d-resample">🎲 重新随机丢弃一次</button>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;font-size:0.85rem;">
            <div style="background:var(--bg-subtle);padding:12px;border-radius:10px;border:1px solid var(--border);">
              <div style="font-weight:800;margin-bottom:8px;">🏋️ 训练阶段（随机关闭 ${4 - activeCount}/4 个节点）</div>
              <div style="display:flex;gap:8px;justify-content:center;margin-bottom:8px;">
                ${mask.map((on, i) => `
                  <div style="width:48px;height:48px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:800;border:2px solid ${on ? "var(--primary)" : "var(--rose)"};background:${on ? "var(--primary-soft)" : "var(--rose-soft)"};color:${on ? "var(--primary)" : "var(--rose)"};">
                    ${on ? `x${i + 1}=2` : "✕"}
                  </div>
                `).join("")}
              </div>
              <div>本次实际输出：<strong>z = ${trainZ.toFixed(1)}</strong></div>
              <div>训练期数学期望：<strong>E[z] = ${expectedTrainZ.toFixed(1)}</strong></div>
            </div>
            <div style="background:var(--rose-soft);padding:12px;border-radius:10px;border:1px solid var(--rose-border);">
              <div style="font-weight:800;color:var(--rose);margin-bottom:6px;">❌ 测试不缩放（No dropout, 原权重）</div>
              <div>4 个神经元全部激活，权重全为 1.0：</div>
              <div style="font-size:1.05rem;font-weight:800;margin:6px 0;color:var(--rose);">z' = ${testNoScale.toFixed(1)} ≈ ${(1 / (1 - dropP)).toFixed(2)} × E[z]</div>
              <div style="font-size:0.82rem;">输出幅度比训练期暴涨，直接送入激活函数会严重偏移！</div>
            </div>
            <div style="background:var(--green-soft);padding:12px;border-radius:10px;border:1px solid var(--green-border);">
              <div style="font-weight:800;color:var(--green);margin-bottom:6px;">✅ 测试正确缩放（权重 × (1−p)）</div>
              <div>所有权重乘以 <strong>${(1 - dropP).toFixed(1)}</strong>：</div>
              <div style="font-size:1.05rem;font-weight:800;margin:6px 0;color:var(--green);">z' = ${testScaled.toFixed(1)} == E[z]</div>
              <div style="font-size:0.82rem;">与训练期输出期望严格一致，完美对接课件 P45！</div>
            </div>
          </div>
        `;
      }

      root.querySelectorAll("[data-rtab]").forEach((b) => {
        b.addEventListener("click", () => { tab = b.dataset.rtab; render(); });
      });
      root.querySelector("#r-w0")?.addEventListener("input", (e) => { w0 = Number(e.target.value); render(); });
      root.querySelector("#r-lam")?.addEventListener("input", (e) => { lambda = Number(e.target.value); render(); });
      root.querySelector("#r-lr")?.addEventListener("input", (e) => { lr = Number(e.target.value); render(); });
      root.querySelector("#d-p")?.addEventListener("input", (e) => {
        dropP = Number(e.target.value);
        mask = [0, 1, 2, 3].map(() => Math.random() >= dropP);
        render();
      });
      root.querySelector("#d-resample")?.addEventListener("click", () => {
        mask = [0, 1, 2, 3].map(() => Math.random() >= dropP);
        render();
      });
    }

    render();
  }

  /* ========================================================================
     CHAP 2 - LAB 1: 2D 卷积逐格步进与感受野实验室（100% 复现课件 P12-P16）
     ======================================================================== */
  function initChap02ConvLab() {
    const root = document.getElementById("lab-chap02-conv");
    if (!root) return;

    // Exact 6x6 matrix from Chap 2 Slides P12-P16
    const img = [
      [1, 0, 0, 0, 0, 1],
      [0, 1, 0, 0, 1, 0],
      [0, 0, 1, 1, 0, 0],
      [1, 0, 0, 0, 1, 0],
      [0, 1, 0, 0, 1, 0],
      [0, 0, 1, 0, 1, 0]
    ];

    const presets = {
      f1: {
        name: "Filter 1（课件主对角线检测）",
        k: [
          [1, -1, -1],
          [-1, 1, -1],
          [-1, -1, 1]
        ]
      },
      f2: {
        name: "Filter 2（课件竖线检测）",
        k: [
          [-1, 1, -1],
          [-1, 1, -1],
          [-1, 1, -1]
        ]
      },
      custom: {
        name: "自定义卷积核（点击格子改值）",
        k: [
          [0, 1, 0],
          [1, 1, 1],
          [0, 1, 0]
        ]
      }
    };

    let fKey = "f1";
    let stride = 1;
    let outR = 0;
    let outC = 0;

    function getKernel() {
      return presets[fKey].k;
    }

    function render() {
      const K = getKernel();
      const outSize = stride === 1 ? 4 : 2;
      if (outR >= outSize) outR = 0;
      if (outC >= outSize) outC = 0;

      // Compute full feature map
      const fmap = [];
      for (let r = 0; r < outSize; r++) {
        const row = [];
        for (let c = 0; c < outSize; c++) {
          let sum = 0;
          for (let kr = 0; kr < 3; kr++) {
            for (let kc = 0; kc < 3; kc++) {
              sum += img[r * stride + kr][c * stride + kc] * K[kr][kc];
            }
          }
          row.push(sum);
        }
        fmap.push(row);
      }

      const startR = outR * stride;
      const startC = outC * stride;

      // Input 6x6 HTML
      let imgGrid = `<div style="display:grid;grid-template-columns:repeat(6,34px);gap:3px;justify-content:center;">`;
      for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 6; c++) {
          const inRF = r >= startR && r < startR + 3 && c >= startC && c < startC + 3;
          const val = img[r][c];
          const bg = inRF
            ? val === 1 ? "var(--primary)" : "var(--primary-soft)"
            : val === 1 ? "var(--bg-elevated)" : "var(--bg-subtle)";
          const col = inRF
            ? val === 1 ? "#ffffff" : "var(--primary)"
            : val === 1 ? "var(--text)" : "var(--text-muted)";
          const border = inRF ? "2px solid var(--rose)" : "1px solid var(--border)";
          imgGrid += `<div style="width:34px;height:34px;border-radius:6px;display:flex;align-items:center;justify-content:center;font-weight:800;font-family:var(--font-mono);font-size:0.88rem;background:${bg};color:${col};border:${border};">${val}</div>`;
        }
      }
      imgGrid += `</div>`;

      // Kernel 3x3 HTML
      let kerGrid = `<div style="display:grid;grid-template-columns:repeat(3,38px);gap:4px;justify-content:center;">`;
      for (let kr = 0; kr < 3; kr++) {
        for (let kc = 0; kc < 3; kc++) {
          const kv = K[kr][kc];
          const bg = kv > 0 ? "var(--teal-soft)" : kv < 0 ? "var(--rose-soft)" : "var(--bg-elevated)";
          const col = kv > 0 ? "var(--teal)" : kv < 0 ? "var(--rose)" : "var(--text-muted)";
          kerGrid += `<button data-kcell="${kr}-${kc}" style="width:38px;height:38px;border-radius:6px;border:1.5px solid var(--border-strong);background:${bg};color:${col};font-weight:800;font-family:var(--font-mono);cursor:${fKey === "custom" ? "pointer" : "default"};">${kv}</button>`;
        }
      }
      kerGrid += `</div>`;

      // Feature Map HTML
      let outGrid = `<div style="display:grid;grid-template-columns:repeat(${outSize},42px);gap:5px;justify-content:center;">`;
      for (let r = 0; r < outSize; r++) {
        for (let c = 0; c < outSize; c++) {
          const active = r === outR && c === outC;
          const v = fmap[r][c];
          const bg = active ? "var(--amber)" : v >= 2 ? "var(--green-soft)" : "var(--bg-elevated)";
          const col = active ? "#ffffff" : v >= 2 ? "var(--green)" : "var(--text)";
          outGrid += `<button data-ocell="${r}-${c}" style="width:42px;height:42px;border-radius:8px;border:${active ? "2px solid var(--rose)" : "1px solid var(--border-strong)"};background:${bg};color:${col};font-weight:800;font-family:var(--font-mono);cursor:pointer;font-size:0.92rem;">${v}</button>`;
        }
      }
      outGrid += `</div>`;

      // Exact dot-product breakdown
      const terms = [];
      let total = 0;
      for (let kr = 0; kr < 3; kr++) {
        for (let kc = 0; kc < 3; kc++) {
          const iv = img[startR + kr][startC + kc];
          const kv = K[kr][kc];
          const prod = iv * kv;
          total += prod;
          if (iv !== 0) {
            terms.push(`(${iv}×${kv >= 0 ? kv : "(" + kv + ")"})`);
          }
        }
      }
      const eqText = terms.length ? terms.join(" + ") + ` = ${total}` : "全为 0 项 = 0";

      const flatIdx = outR * outSize + outC;
      const maxIdx = outSize * outSize - 1;

      root.innerHTML = `
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
          <div class="pill-group" style="margin:0;">
            ${Object.entries(presets).map(([k, v]) => `
              <button class="pill-btn ${fKey === k ? "active" : ""}" data-fkey="${k}">${v.name}</button>
            `).join("")}
          </div>
          <div class="pill-group" style="margin:0;">
            <button class="pill-btn ${stride === 1 ? "active" : ""}" data-st="1">Stride = 1 (输出 4×4)</button>
            <button class="pill-btn ${stride === 2 ? "active" : ""}" data-st="2">Stride = 2 (输出 2×2)</button>
          </div>
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;align-items:center;margin-bottom:12px;">
          <div style="background:var(--bg-subtle);padding:12px;border-radius:10px;border:1px solid var(--border);text-align:center;">
            <div style="font-size:0.82rem;font-weight:800;margin-bottom:8px;">输入图像 6×6（红框 = 当前 3×3 感受野）</div>
            ${imgGrid}
          </div>
          <div style="background:var(--bg-subtle);padding:12px;border-radius:10px;border:1px solid var(--border);text-align:center;">
            <div style="font-size:0.82rem;font-weight:800;margin-bottom:8px;">卷积核 3×3（仅 9 个共享参数）</div>
            ${kerGrid}
            <div style="font-size:0.76rem;color:var(--text-muted);margin-top:8px;">
              ${fKey === "custom" ? "点按格子可在 -1 / 0 / 1 间循环切换" : "滑动到全图任意位置都复用这 9 个数"}
            </div>
          </div>
          <div style="background:var(--bg-subtle);padding:12px;border-radius:10px;border:1px solid var(--border);text-align:center;">
            <div style="font-size:0.82rem;font-weight:800;margin-bottom:8px;">输出特征图 ${outSize}×${outSize}（点击任意格查看）</div>
            ${outGrid}
            <div style="margin-top:10px;display:flex;gap:8px;justify-content:center;">
              <button class="pill-btn" id="c2-prev" ${flatIdx === 0 ? "disabled" : ""}>◀ 上一格</button>
              <button class="pill-btn" id="c2-next" ${flatIdx === maxIdx ? "disabled" : ""}>下一格 ▶</button>
            </div>
          </div>
        </div>

        <div style="background:var(--bg-subtle);padding:12px 14px;border-radius:8px;border-left:3px solid var(--primary);font-size:0.85rem;line-height:1.7;">
          <div><strong>当前窗口位置：</strong>输出格 <code>(${outR + 1}, ${outC + 1})</code> ← 对应输入行 <code>${startR + 1}..${startR + 3}</code>，列 <code>${startC + 1}..${startC + 3}</code></div>
          <div style="font-family:var(--font-mono);"><strong>非零项内积求和：</strong>${eqText}（最大响应值代表该局部最匹配此卷积核的特征！）</div>
        </div>
      `;

      root.querySelectorAll("[data-fkey]").forEach((b) => {
        b.addEventListener("click", () => { fKey = b.dataset.fkey; render(); });
      });
      root.querySelectorAll("[data-st]").forEach((b) => {
        b.addEventListener("click", () => { stride = Number(b.dataset.st); outR = 0; outC = 0; render(); });
      });
      root.querySelectorAll("[data-ocell]").forEach((b) => {
        b.addEventListener("click", () => {
          const [r, c] = b.dataset.ocell.split("-").map(Number);
          outR = r;
          outC = c;
          render();
        });
      });
      if (fKey === "custom") {
        root.querySelectorAll("[data-kcell]").forEach((b) => {
          b.addEventListener("click", () => {
            const [kr, kc] = b.dataset.kcell.split("-").map(Number);
            const cur = presets.custom.k[kr][kc];
            presets.custom.k[kr][kc] = cur === -1 ? 0 : cur === 0 ? 1 : -1;
            render();
          });
        });
      }
      root.querySelector("#c2-prev")?.addEventListener("click", () => {
        const idx = Math.max(0, flatIdx - 1);
        outR = Math.floor(idx / outSize);
        outC = idx % outSize;
        render();
      });
      root.querySelector("#c2-next")?.addEventListener("click", () => {
        const idx = Math.min(maxIdx, flatIdx + 1);
        outR = Math.floor(idx / outSize);
        outC = idx % outSize;
        render();
      });
    }

    render();
  }

  /* ========================================================================
     CHAP 2 - LAB 2: 特征图尺寸、Max Pooling 与 FCN vs CNN 参数量计算器
     ======================================================================== */
  function initChap02ParamsLab() {
    const root = document.getElementById("lab-chap02-params");
    if (!root) return;

    let W = 224;
    let Cin = 3;
    let K = 3;
    let P = 1;
    let S = 1;
    let Cout = 64;
    let usePool = true;

    function fmtInt(n) {
      if (n >= 1e9) return (n / 1e9).toFixed(2) + " B (十亿)";
      if (n >= 1e6) return (n / 1e6).toFixed(2) + " M (百万)";
      if (n >= 1e3) return (n / 1e3).toFixed(1) + " K";
      return String(n);
    }

    function render() {
      const outConv = Math.floor((W - K + 2 * P) / S) + 1;
      const outFinal = usePool ? Math.floor(outConv / 2) : outConv;

      const cnnParams = Cout * (K * K * Cin + 1);
      const inNodes = W * W * Cin;
      const outNodes = outConv * outConv * Cout;
      const fcnParams = inNodes * outNodes;
      const ratio = fcnParams / Math.max(1, cnnParams);

      // Receptive field of stacking 1, 2, 3 layers of KxK (stride 1)
      const rf1 = K;
      const rf2 = K + (K - 1);
      const rf3 = K + 2 * (K - 1);

      root.innerHTML = `
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:16px;align-items:start;">
          <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:10px;border:1px solid var(--border);font-size:0.84rem;">
            <label style="display:block;margin-bottom:8px;">输入图像边长 <strong>W = ${W}×${W}</strong>
              <input type="range" id="p-w" min="28" max="224" step="28" value="${W}" style="width:100%;">
            </label>
            <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
              <span>输入通道 C<sub>in</sub>：</span>
              ${[1, 3, 64].map((v) => `<button class="pill-btn ${Cin === v ? "active" : ""}" data-cin="${v}" style="padding:3px 10px;">${v}</button>`).join("")}
            </div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
              <span>卷积核 K：</span>
              ${[3, 5, 7].map((v) => `<button class="pill-btn ${K === v ? "active" : ""}" data-k="${v}" style="padding:3px 10px;">${v}×${v}</button>`).join("")}
            </div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
              <span>填充 P：</span>
              ${[0, 1, 2, 3].map((v) => `<button class="pill-btn ${P === v ? "active" : ""}" data-p="${v}" style="padding:3px 10px;">${v}</button>`).join("")}
              <span style="margin-left:6px;">步幅 S：</span>
              ${[1, 2].map((v) => `<button class="pill-btn ${S === v ? "active" : ""}" data-s="${v}" style="padding:3px 10px;">${v}</button>`).join("")}
            </div>
            <label style="display:block;margin-bottom:8px;">卷积核个数（输出通道）<strong>C<sub>out</sub> = ${Cout}</strong>
              <input type="range" id="p-cout" min="8" max="128" step="8" value="${Cout}" style="width:100%;">
            </label>
            <label style="display:flex;align-items:center;gap:6px;cursor:pointer;font-weight:700;">
              <input type="checkbox" id="p-pool" ${usePool ? "checked" : ""}> 后面接一层 2×2 Max Pooling（步幅 2，0 参数）
            </label>
          </div>

          <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:10px;border:1px solid var(--border);font-size:0.85rem;line-height:1.8;">
            <div style="font-weight:800;color:var(--primary);margin-bottom:6px;">📐 实时计算结果（期末必考公式验证）</div>
            <div style="background:var(--bg-elevated);padding:10px 12px;border-radius:8px;border:1px solid var(--border);margin-bottom:10px;">
              <div><strong>① 卷积输出尺寸：</strong>⌊(${W} − ${K} + 2×${P}) / ${S}⌋ + 1 = <strong style="color:var(--primary);">${outConv} × ${outConv} × ${Cout}</strong></div>
              ${usePool ? `<div><strong>② 2×2 Max Pooling 后：</strong><strong style="color:var(--teal);">${outFinal} × ${outFinal} × ${Cout}</strong>（空间面积压缩至 1/4，<strong>参数量 +0</strong>）</div>` : ""}
              <div><strong>③ 堆叠感受野（S=1）：</strong>1 层 = ${rf1}×${rf1}，2 层 = ${rf2}×${rf2}，3 层 = <strong>${rf3}×${rf3}</strong></div>
            </div>
            <div style="background:var(--bg-elevated);padding:10px 12px;border-radius:8px;border:1px solid var(--border);">
              <div><strong>CNN 本层参数量：</strong>${Cout}×(${K}×${K}×${Cin}+1) = <strong style="color:var(--green);">${fmtInt(cnnParams)}</strong></div>
              <div><strong>同等输出规模 FCN 全连接参数量：</strong><strong style="color:var(--rose);">${fmtInt(fcnParams)}</strong></div>
              <div style="margin-top:6px;padding-top:6px;border-top:1px dashed var(--border);font-weight:800;color:var(--primary);">
                🚀 局部连接 + 权值共享让参数量狂降 ${fmtInt(Math.round(ratio))} 倍！
              </div>
            </div>
          </div>
        </div>
      `;

      root.querySelector("#p-w")?.addEventListener("input", (e) => { W = Number(e.target.value); render(); });
      root.querySelector("#p-cout")?.addEventListener("input", (e) => { Cout = Number(e.target.value); render(); });
      root.querySelector("#p-pool")?.addEventListener("change", (e) => { usePool = e.target.checked; render(); });
      root.querySelectorAll("[data-cin]").forEach((b) => b.addEventListener("click", () => { Cin = Number(b.dataset.cin); render(); }));
      root.querySelectorAll("[data-k]").forEach((b) => b.addEventListener("click", () => { K = Number(b.dataset.k); render(); }));
      root.querySelectorAll("[data-p]").forEach((b) => b.addEventListener("click", () => { P = Number(b.dataset.p); render(); }));
      root.querySelectorAll("[data-s]").forEach((b) => b.addEventListener("click", () => { S = Number(b.dataset.s); render(); }));
    }

    render();
  }

  /* ========================================================================
     CHAP 3 - LAB 1: GAN 极小极大博弈与 MMGAN vs NSGAN 梯度饱和实验室
     ======================================================================== */
  function initChap03MinMaxLab() {
    const root = document.getElementById("lab-chap03-minmax");
    if (!root) return;

    let muG = 2.0;
    let sigG = 0.8;
    let dVal = 0.08;

    function gauss(x, mu, sig) {
      const z = (x - mu) / sig;
      return Math.exp(-0.5 * z * z) / (sig * Math.sqrt(2 * Math.PI));
    }

    function render() {
      const W = 560, H = 210, pL = 36, pR = 16, pT = 18, pB = 26;
      const xMin = -5, xMax = 5;
      const mapX = (x) => pL + ((x - xMin) / (xMax - xMin)) * (W - pL - pR);
      const mapY = (y) => pT + (1 - y / 1.05) * (H - pT - pB);

      let pathData = "", pathG = "", pathD = "";
      let jsd = 0;
      const steps = 160;
      const dx = (xMax - xMin) / steps;
      for (let i = 0; i <= steps; i++) {
        const x = xMin + i * dx;
        const pd = gauss(x, 0, 0.9);
        const pg = gauss(x, muG, sigG);
        const dStar = pd / (pd + pg + 1e-12);
        const m = 0.5 * (pd + pg);
        if (i > 0 && i < steps) {
          if (pd > 1e-12) jsd += 0.5 * pd * Math.log(pd / m) * dx;
          if (pg > 1e-12) jsd += 0.5 * pg * Math.log(pg / m) * dx;
        }
        const sx = mapX(x).toFixed(1);
        pathData += (i === 0 ? "M" : "L") + `${sx} ${mapY(Math.min(1, pd * 1.9)).toFixed(1)} `;
        pathG += (i === 0 ? "M" : "L") + `${sx} ${mapY(Math.min(1, pg * 1.9)).toFixed(1)} `;
        pathD += (i === 0 ? "M" : "L") + `${sx} ${mapY(dStar).toFixed(1)} `;
      }

      const vMax = -2 * Math.log(2) + 2 * jsd;
      const aligned = Math.abs(muG) < 0.15 && Math.abs(sigG - 0.9) < 0.15;

      // MMGAN vs NSGAN gradients w.r.t. D(x)
      // MMGAN minimizes log(1 - D) -> |d/dD| = 1 / (1 - D)
      // NSGAN minimizes -log(D)    -> |d/dD| = 1 / D
      const gradMM = 1 / Math.max(0.01, 1 - dVal);
      const gradNS = 1 / Math.max(0.01, dVal);

      root.innerHTML = `
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;align-items:start;">
          <div>
            <div style="font-size:0.84rem;font-weight:800;margin-bottom:6px;color:var(--primary);">
              ① 拖动生成器分布 P<sub>G</sub> 逼近真实分布 P<sub>data</sub>
            </div>
            <div class="figure-stage svg-stage" style="padding:8px;">
              <svg viewBox="0 0 ${W} ${H}" width="100%" style="height:auto;font-family:var(--font-sans);">
                <line x1="${pL}" y1="${mapY(0.5)}" x2="${W - pR}" y2="${mapY(0.5)}" stroke="var(--border)" stroke-dasharray="4,4"/>
                <text x="${pL - 4}" y="${mapY(0.5) + 4}" text-anchor="end" font-size="10" fill="var(--text-muted)">0.5</text>
                <line x1="${pL}" y1="${mapY(0)}" x2="${W - pR}" y2="${mapY(0)}" stroke="var(--border-strong)"/>
                <path d="${pathData}" fill="none" stroke="#0d9488" stroke-width="2.6"/>
                <path d="${pathG}" fill="none" stroke="#2563eb" stroke-width="2.6"/>
                <path d="${pathD}" fill="none" stroke="#d97706" stroke-width="2.4" stroke-dasharray="6,4"/>
                <text x="${pL + 6}" y="${pT + 12}" font-size="11" font-weight="700" fill="#0d9488">━ 真实分布 P_data (μ=0, σ=0.9)</text>
                <text x="${pL + 205}" y="${pT + 12}" font-size="11" font-weight="700" fill="#2563eb">━ 生成分布 P_G</text>
                <text x="${pL + 315}" y="${pT + 12}" font-size="11" font-weight="700" fill="#d97706">┅ 最优判别器 D*(x)</text>
              </svg>
            </div>
            <div style="background:var(--bg-subtle);padding:10px 12px;border-radius:8px;border:1px solid var(--border);margin-top:8px;font-size:0.83rem;">
              <label style="display:block;margin-bottom:6px;">P<sub>G</sub> 均值 <strong>μ<sub>G</sub> = ${muG.toFixed(1)}</strong>（拉到 0.0 与 P<sub>data</sub> 对齐）
                <input type="range" id="g-mu" min="-3.5" max="3.5" step="0.1" value="${muG}" style="width:100%;">
              </label>
              <label style="display:block;margin-bottom:6px;">P<sub>G</sub> 标准差 <strong>σ<sub>G</sub> = ${sigG.toFixed(1)}</strong>（拉到 0.9 完全重合）
                <input type="range" id="g-sig" min="0.4" max="2.0" step="0.1" value="${sigG}" style="width:100%;">
              </label>
              <div>
                <strong>JSD(P<sub>data</sub> || P<sub>G</sub>) ≈ ${jsd.toFixed(3)}</strong>（上限 log2 ≈ 0.693） ·
                <strong>V(G, D*) ≈ ${vMax.toFixed(3)}</strong>
                ${aligned ? `<span style="color:var(--green);font-weight:800;"> 🏆 达成纳什均衡！D*(x) ≡ 0.5</span>` : ""}
              </div>
            </div>
          </div>

          <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:10px;border:1px solid var(--border);font-size:0.84rem;">
            <div style="font-weight:800;color:var(--rose);margin-bottom:8px;">
              ② 课件 P54 实战对比：MMGAN vs NSGAN 梯度强度
            </div>
            <label style="display:block;margin-bottom:10px;">
              判别器给假图的打分 <strong>D(G(z)) = ${dVal.toFixed(2)}</strong>（训练初期接近 0）
              <input type="range" id="g-dval" min="0.02" max="0.95" step="0.01" value="${dVal}" style="width:100%;margin-top:4px;">
            </label>
            <div style="background:var(--bg-elevated);padding:10px 12px;border-radius:8px;border:1px solid var(--border);line-height:1.8;margin-bottom:10px;">
              <div>🔴 <strong>MMGAN</strong>（最小化 log(1−D)）梯度幅度：<strong style="color:var(--rose);">${gradMM.toFixed(2)}</strong></div>
              <div>🔵 <strong>NSGAN</strong>（最小化 −log D）梯度幅度：<strong style="color:var(--primary);">${gradNS.toFixed(2)}</strong></div>
              <div style="margin-top:6px;padding-top:6px;border-top:1px dashed var(--border);color:var(--teal);font-weight:700;">
                ${dVal < 0.25
                  ? `🚀 训练初期 D(G(z))=${dVal.toFixed(2)}（一眼假）时，NSGAN 提供的梯度是 MMGAN 的 ${(gradNS / gradMM).toFixed(1)} 倍！彻底告别“开局龟速”！`
                  : `当 D(G(z))=${dVal.toFixed(2)} 时，生成样本已较逼真，两者均可正常推动更新。`}
              </div>
            </div>
            <div style="font-size:0.81rem;color:var(--text-secondary);">
              <strong>工程口诀（P54）：</strong>写代码训练 G 时，直接把假图贴上<strong>正样本标签 1</strong> 丢进二元交叉熵损失，等价于最小化 −log D(G(z))（即 NSGAN）！
            </div>
          </div>
        </div>
      `;

      root.querySelector("#g-mu")?.addEventListener("input", (e) => { muG = Number(e.target.value); render(); });
      root.querySelector("#g-sig")?.addEventListener("input", (e) => { sigG = Number(e.target.value); render(); });
      root.querySelector("#g-dval")?.addEventListener("input", (e) => { dVal = Number(e.target.value); render(); });
    }

    render();
  }

  /* ========================================================================
     CHAP 3 - LAB 2: JS 散度失效 vs Wasserstein 推土机距离 & 模式崩塌模拟器
     ======================================================================== */
  function initChap03DivLab() {
    const root = document.getElementById("lab-chap03-div");
    if (!root) return;

    let tab = "emd"; // emd | collapse
    let dist = 2.4; // distance between two uniform distributions of width 1.0
    let collapseState = "collapse"; // ideal | collapse | mse

    function render() {
      if (tab === "emd") {
        // Two uniform boxes of width w=1.0: P_data on [0,1], P_G on [dist, dist+1]
        const overlap = Math.max(0, 1 - dist);
        // Exact JSD between two uniform distributions of width 1 with overlap r:
        // On overlap (length r): p=1, q=1, m=1 -> 0
        // On non-overlap of P (length 1-r): p=1, m=0.5 -> 0.5*(1-r)*log(2)
        // On non-overlap of Q (length 1-r): q=1, m=0.5 -> 0.5*(1-r)*log(2)
        // Total JSD = (1 - r) * log(2)
        const jsd = (1 - overlap) * Math.log(2);
        const jsGrad = dist < 1.0 ? Math.log(2) : 0;
        const emd = dist;
        const emdGrad = 1.0;

        // SVG visual of two boxes + curves
        const W = 560, H = 190;
        const pDataX = 70;
        const boxW = 80;
        const pGX = 70 + dist * 80;

        // Right-side curve plot (d from 0 to 4)
        const cX0 = 330, cW = 210, cY0 = 155, cH = 120;
        const mapCX = (d) => cX0 + (d / 4) * cW;
        const mapCY = (val, maxV) => cY0 - (val / maxV) * cH;
        const jsPts = [];
        const emdPts = [];
        for (let i = 0; i <= 40; i++) {
          const d = (4 * i) / 40;
          const jv = (1 - Math.max(0, 1 - d)) * Math.log(2);
          jsPts.push(`${mapCX(d).toFixed(1)},${mapCY(jv, 1.0).toFixed(1)}`);
          emdPts.push(`${mapCX(d).toFixed(1)},${mapCY(d, 4.2).toFixed(1)}`);
        }

        root.innerHTML = `
          <div class="pill-group">
            <button class="pill-btn active" data-dtab="emd">🚜 JS 散度失效 vs Wasserstein 推土机距离</button>
            <button class="pill-btn" data-dtab="collapse">💥 模式崩塌（Mode Collapse）vs MSE 模糊对比</button>
          </div>
          <label style="display:block;font-size:0.86rem;margin-bottom:10px;">
            调整 P<sub>G</sub> 与 P<sub>data</sub> 之间的中心距离 <strong>d = ${dist.toFixed(2)}</strong>（当 d ≥ 1.0 时两分布完全不重叠！）
            <input type="range" id="w-dist" min="0" max="4" step="0.05" value="${dist}" style="width:100%;margin-top:4px;">
          </label>
          <div class="figure-stage svg-stage" style="padding:10px;margin-bottom:10px;">
            <svg viewBox="0 0 ${W} ${H}" width="100%" style="height:auto;font-family:var(--font-sans);">
              <!-- Left: Moving earth piles -->
              <text x="150" y="22" text-anchor="middle" font-size="11.5" font-weight="800" fill="var(--text)">分布空间位置（宽度=1.0）</text>
              <line x1="25" y1="150" x2="295" y2="150" stroke="var(--border-strong)" stroke-width="1.5"/>
              <rect x="${pDataX}" y="68" width="${boxW}" height="82" rx="4" fill="#0d9488" fill-opacity="0.32" stroke="#0d9488" stroke-width="2"/>
              <text x="${pDataX + boxW / 2}" y="114" text-anchor="middle" font-size="12" font-weight="800" fill="#0f766e">P_data</text>
              <rect x="${Math.min(210, pGX)}" y="68" width="${boxW}" height="82" rx="4" fill="#2563eb" fill-opacity="0.32" stroke="#2563eb" stroke-width="2"/>
              <text x="${Math.min(210, pGX) + boxW / 2}" y="114" text-anchor="middle" font-size="12" font-weight="800" fill="#1d4ed8">P_G</text>
              <text x="150" y="172" text-anchor="middle" font-size="11" fill="${overlap === 0 ? "#e11d48" : "#16a34a"}" font-weight="700">
                ${overlap === 0 ? "🚫 重叠面积 = 0（互不沾边！）" : `✅ 重叠比例 = ${(overlap * 100).toFixed(0)}%`}
              </text>

              <!-- Right: JSD vs W curve -->
              <text x="${cX0 + cW / 2}" y="22" text-anchor="middle" font-size="11.5" font-weight="800" fill="var(--text)">距离度量随 d 的变化曲线</text>
              <line x1="${cX0}" y1="${cY0}" x2="${cX0 + cW}" y2="${cY0}" stroke="var(--border-strong)"/>
              <line x1="${cX0}" y1="35" x2="${cX0}" y2="${cY0}" stroke="var(--border-strong)"/>
              <polyline points="${jsPts.join(" ")}" fill="none" stroke="#e11d48" stroke-width="2.6"/>
              <polyline points="${emdPts.join(" ")}" fill="none" stroke="#16a34a" stroke-width="2.6"/>
              <line x1="${mapCX(dist).toFixed(1)}" y1="35" x2="${mapCX(dist).toFixed(1)}" y2="${cY0}" stroke="var(--amber)" stroke-dasharray="3,3" stroke-width="1.5"/>
              <circle cx="${mapCX(dist).toFixed(1)}" cy="${mapCY(jsd, 1.0).toFixed(1)}" r="5" fill="#e11d48"/>
              <circle cx="${mapCX(dist).toFixed(1)}" cy="${mapCY(emd, 4.2).toFixed(1)}" r="5" fill="#16a34a"/>
              <text x="${cX0 + 8}" y="46" font-size="10.5" font-weight="700" fill="#e11d48">━ JS 散度（d≥1 后躺平 log2）</text>
              <text x="${cX0 + 8}" y="61" font-size="10.5" font-weight="700" fill="#16a34a">━ Wasserstein 距离（处处有坡度）</text>
              <text x="${cX0 + cW}" y="172" text-anchor="end" font-size="10.5" fill="var(--text-muted)">距离 d (0 → 4)</text>
            </svg>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;font-size:0.84rem;">
            <div style="background:var(--rose-soft);border:1px solid var(--rose-border);padding:10px 12px;border-radius:8px;">
              <strong style="color:var(--rose);">原版 GAN (JS 散度)：</strong><br>
              当前值 = <strong>${jsd.toFixed(3)}</strong> · 梯度 ∂JSD/∂d = <strong>${jsGrad.toFixed(3)}</strong><br>
              ${jsGrad === 0 ? "🚨 梯度彻底归零！无论 d=1.2 还是 d=4.0 都是 log2（Equally bad），生成器原地卡死！" : "当前有重叠区域，JS 散度尚能提供梯度。"}
            </div>
            <div style="background:var(--green-soft);border:1px solid var(--green-border);padding:10px 12px;border-radius:8px;">
              <strong style="color:var(--green);">WGAN (Wasserstein / EMD)：</strong><br>
              当前值 = <strong>${emd.toFixed(2)}</strong> · 梯度 ∂W/∂d = <strong>${emdGrad.toFixed(2)}</strong><br>
              ✅ 即使零重叠，推土机距离依然精确衡量远近，源源不断给出平稳梯度把 P<sub>G</sub> 拉向 P<sub>data</sub>！
            </div>
          </div>
        `;
      } else {
        const infoMap = {
          ideal: {
            title: "✅ 理想 GAN 收敛：完美覆盖双峰（清晰且多样）",
            desc: "生成器学出了完整的数据分布，既能生成高质量的左峰样本（如“左转的猫”），也能生成右峰样本（如“右转的猫”），不会落在中间无效区。",
            samples: [130, 145, 160, 175, 385, 400, 415, 430]
          },
          collapse: {
            title: "💥 模式崩塌（Mode Collapse）：清晰但千篇一律",
            desc: "生成器发现生成左峰样本最容易骗过判别器，于是把所有噪声 z 都硬挤到左峰！虽然每张图都很清晰逼真，但右峰模式彻底丢失，多样性归零。",
            samples: [142, 148, 152, 155, 158, 161, 165, 170]
          },
          mse: {
            title: "🌫️ 传统监督像素 MSE：糊在中间（两头不讨好）",
            desc: "课件 P70/P76 痛点：面对多个同样合理的答案（左峰和右峰），最小化像素平均误差只能输出两者的均值——落在两峰之间概率为 0 的“模糊四不像”区域！",
            samples: [262, 270, 276, 280, 284, 290, 296, 302]
          }
        };
        const cur = infoMap[collapseState];
        const dots = cur.samples.map((x) => `<circle cx="${x}" cy="136" r="6" fill="#2563eb" stroke="#fff" stroke-width="1.5"/>`).join("");

        root.innerHTML = `
          <div class="pill-group">
            <button class="pill-btn" data-dtab="emd">🚜 JS 散度失效 vs Wasserstein 推土机距离</button>
            <button class="pill-btn active" data-dtab="collapse">💥 模式崩塌（Mode Collapse）vs MSE 模糊对比</button>
          </div>
          <div class="pill-group">
            <button class="pill-btn ${collapseState === "ideal" ? "active" : ""}" data-cs="ideal">✅ 理想 GAN（覆盖双峰）</button>
            <button class="pill-btn ${collapseState === "collapse" ? "active" : ""}" data-cs="collapse">💥 模式崩塌（只挤单峰）</button>
            <button class="pill-btn ${collapseState === "mse" ? "active" : ""}" data-cs="mse">🌫️ 像素 MSE 平均（模糊失效）</button>
          </div>
          <div class="figure-stage svg-stage" style="padding:10px;margin-bottom:10px;">
            <svg viewBox="0 0 560 175" width="100%" style="height:auto;font-family:var(--font-sans);">
              <line x1="30" y1="145" x2="530" y2="145" stroke="var(--border-strong)" stroke-width="1.5"/>
              <!-- Bimodal P_data -->
              <path d="M 60 145 Q 110 140 155 40 Q 200 140 250 145 L 310 145 Q 360 140 405 40 Q 450 140 500 145 Z"
                    fill="#0d9488" fill-opacity="0.24" stroke="#0d9488" stroke-width="2.4"/>
              <text x="155" y="32" text-anchor="middle" font-size="11.5" font-weight="800" fill="#0f766e">真实模式 A（左峰）</text>
              <text x="405" y="32" text-anchor="middle" font-size="11.5" font-weight="800" fill="#0f766e">真实模式 B（右峰）</text>
              <text x="280" y="105" text-anchor="middle" font-size="10.5" fill="var(--rose)">低概率模糊区</text>
              ${dots}
              <text x="280" y="166" text-anchor="middle" font-size="11" fill="var(--text-muted)">蓝点 = 生成器实际产出的样本分布</text>
            </svg>
          </div>
          <div style="background:var(--bg-subtle);padding:12px 14px;border-radius:8px;border-left:3px solid var(--primary);font-size:0.85rem;line-height:1.7;">
            <strong>${cur.title}</strong><br>${cur.desc}
          </div>
        `;
      }

      root.querySelectorAll("[data-dtab]").forEach((b) => {
        b.addEventListener("click", () => { tab = b.dataset.dtab; render(); });
      });
      root.querySelector("#w-dist")?.addEventListener("input", (e) => { dist = Number(e.target.value); render(); });
      root.querySelectorAll("[data-cs]").forEach((b) => {
        b.addEventListener("click", () => { collapseState = b.dataset.cs; render(); });
      });
    }

    render();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initChap01ActivationLab();
    initChap01NormLab();
    initChap01RegLab();
    initChap02ConvLab();
    initChap02ParamsLab();
    initChap03MinMaxLab();
    initChap03DivLab();
  });
})();
