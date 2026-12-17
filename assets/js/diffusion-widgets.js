/* ==========================================================================
   Diffusion 扩散模型（对应新版 Chap 11）专属交互实验室
   1. 前向加噪“一步直达”模拟器（x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps）
   2. DDPM vs DDIM 方差能量守恒实验室（为什么 DDPM 方差=0 会糊，DDIM 却不会？）
   3. 采样路径演化实验室：DDPM (1000步) -> DDIM (跳步) -> Rectified Flow (拉直单步)
   ========================================================================== */

(function () {
  /* ---------- Lab 1: Forward Noise Schedule Simulator ---------- */
  function initForwardLab() {
    const root = document.getElementById("lab-diff-forward");
    if (!root) return;

    const T = 1000;
    let stepT = 300;
    let schedule = "linear"; // linear | cosine

    // Precompute beta_t and alpha_bar_t for linear schedule (beta_1=1e-4 -> beta_T=0.02)
    function getAlphaBar(t, sched) {
      if (t <= 0) return 1.0;
      if (sched === "linear") {
        let ab = 1.0;
        const b1 = 0.0001, bT = 0.02;
        for (let i = 1; i <= t; i++) {
          const beta = b1 + ((bT - b1) * (i - 1)) / (T - 1);
          ab *= (1 - beta);
        }
        return ab;
      } else {
        // Cosine schedule (Nichol & Dhariwal)
        const s = 0.008;
        const f = (u) => Math.pow(Math.cos(((u / T + s) / (1 + s)) * (Math.PI / 2)), 2);
        return Math.max(0.0001, Math.min(1.0, f(t) / f(0)));
      }
    }

    // Deterministic 10x10 cute cat-silhouette pattern + deterministic pseudo-noise
    const catGrid = [
      [0,1,0,0,0,0,0,0,1,0],
      [0,1,1,0,0,0,0,1,1,0],
      [0,1,1,1,1,1,1,1,1,0],
      [0,1,0,1,1,1,1,0,1,0],
      [0,1,1,1,1,1,1,1,1,0],
      [0,0,1,1,0,0,1,1,0,0],
      [0,0,1,1,1,1,1,1,0,0],
      [0,0,1,1,1,1,1,1,0,0],
      [0,0,1,0,1,1,0,1,0,0],
      [0,0,0,0,0,0,0,0,0,0]
    ];

    function pseudoNoise(r, c) {
      const v = Math.sin((r + 1) * 12.9898 + (c + 1) * 78.233) * 43758.5453;
      return (v - Math.floor(v)) * 2 - 1; // [-1, 1]
    }

    function render() {
      const ab = getAlphaBar(stepT, schedule);
      const sigCoeff = Math.sqrt(ab);
      const noiseCoeff = Math.sqrt(Math.max(0, 1 - ab));
      const snr = ab / Math.max(1e-6, 1 - ab);
      const snrDb = 10 * Math.log10(Math.max(1e-6, snr));

      let cells = "";
      for (let r = 0; r < 10; r++) {
        for (let c = 0; c < 10; c++) {
          const x0 = catGrid[r][c] ? -0.85 : 0.85; // dark cat vs light snow
          const eps = pseudoNoise(r, c);
          const xt = sigCoeff * x0 + noiseCoeff * eps;
          const clamped = Math.max(-1, Math.min(1, xt));
          const gray = Math.round(((clamped + 1) / 2) * 235 + 10);
          cells += `<div style="width:18px;height:18px;border-radius:3px;background:rgb(${gray},${gray},${Math.min(255, gray + 8)});"></div>`;
        }
      }

      root.innerHTML = `
        <div class="pill-group">
          <button class="pill-btn ${schedule === "linear" ? "active" : ""}" data-sched="linear">📈 线性加噪调度 (DDPM 原版)</button>
          <button class="pill-btn ${schedule === "cosine" ? "active" : ""}" data-sched="cosine">🌊 余弦调度 (加噪更平缓)</button>
          <button class="pill-btn" data-jump="0">t=0 原图</button>
          <button class="pill-btn" data-jump="250">t=250</button>
          <button class="pill-btn" data-jump="600">t=600</button>
          <button class="pill-btn" data-jump="1000">t=1000 纯噪</button>
        </div>

        <label style="display:block;font-size:0.88rem;margin-bottom:14px;">
          当前时间步 <strong>t = ${stepT} / ${T}</strong>（无需循环 ${stepT} 次，直接一步代入公式算 $x_{${stepT}}$！）
          <input type="range" id="diff-t-slider" min="0" max="1000" step="10" value="${stepT}" style="width:100%;margin-top:6px;">
        </label>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;align-items:center;">
          <div style="background:var(--bg-subtle);padding:14px;border-radius:10px;border:1px solid var(--border);text-align:center;">
            <div style="font-size:0.83rem;font-weight:700;margin-bottom:8px;">直接合成的 $x_{${stepT}}$ 图像示意</div>
            <div style="display:grid;grid-template-columns:repeat(10,18px);gap:2px;justify-content:center;padding:6px;background:#1e293b;border-radius:8px;width:fit-content;margin:0 auto;">
              ${cells}
            </div>
            <div style="font-size:0.78rem;color:var(--text-muted);margin-top:8px;">
              ${stepT === 0 ? "原图轮廓完全清晰" : stepT >= 900 ? "原图信号几乎归零，接近标准高斯噪声 N(0, I)" : "原图与高斯噪声按比例线性叠加"}
            </div>
          </div>

          <div style="background:var(--bg-subtle);padding:15px;border-radius:10px;border:1px solid var(--border);font-size:0.87rem;line-height:1.8;">
            <div><strong>累积保留率 $\\bar{\\alpha}_t$：</strong> <span style="font-family:var(--font-mono);color:var(--primary);font-weight:700;">${ab.toFixed(4)}</span></div>
            <div><strong>原图权重 $\\sqrt{\\bar{\\alpha}_t}$：</strong> <span style="font-family:var(--font-mono);color:var(--teal);font-weight:700;">${sigCoeff.toFixed(3)}</span></div>
            <div><strong>噪声权重 $\\sqrt{1-\\bar{\\alpha}_t}$：</strong> <span style="font-family:var(--font-mono);color:var(--rose);font-weight:700;">${noiseCoeff.toFixed(3)}</span></div>
            <div><strong>信噪比 SNR：</strong> <span style="font-family:var(--font-mono);font-weight:700;">${snrDb > -40 ? snrDb.toFixed(1) + " dB" : "< -40 dB"}</span></div>
            <div style="margin-top:8px;padding-top:8px;border-top:1px dashed var(--border);font-family:var(--font-mono);font-size:0.82rem;">
              $x_{${stepT}} = ${sigCoeff.toFixed(2)}\\,x_0 + ${noiseCoeff.toFixed(2)}\\,\\epsilon$
            </div>
            <div style="font-size:0.8rem;color:var(--text-muted);margin-top:4px;">
              能量检查：$(${sigCoeff.toFixed(2)})^2 + (${noiseCoeff.toFixed(2)})^2 = ${(ab + (1 - ab)).toFixed(2)}$（总方差恒守恒！）
            </div>
          </div>
        </div>
      `;

      root.querySelectorAll("[data-sched]").forEach((b) => {
        b.addEventListener("click", () => { schedule = b.dataset.sched; render(); });
      });
      root.querySelectorAll("[data-jump]").forEach((b) => {
        b.addEventListener("click", () => { stepT = Number(b.dataset.jump); render(); });
      });
      const sl = root.querySelector("#diff-t-slider");
      if (sl) sl.addEventListener("input", () => { stepT = Number(sl.value); render(); });

      if (typeof window.renderMathInElement === "function") {
        window.renderMathInElement(root, {
          delimiters: [{ left: "$", right: "$", display: false }],
          throwOnError: false
        });
      }
    }

    render();
  }

  /* ---------- Lab 2: Why sigma=0 blurs DDPM but works in DDIM (P36-P40) ---------- */
  function initVarianceEnergyLab() {
    const root = document.getElementById("lab-diff-variance");
    if (!root) return;

    let algo = "ddpm"; // ddpm | ddim
    let zeroRand = false; // false = normal stochastic, true = force random noise sigma=0

    // Example concrete numbers at a mid step: 1 - alpha_bar_{t-1} = 0.60, beta_tilde_t = 0.25
    const targetNoiseVar = 0.60;
    const betaTilde = 0.25;

    function render() {
      const randVar = zeroRand ? 0.0 : (algo === "ddpm" ? betaTilde : betaTilde);
      // In DDPM, deterministic coeff^2 is ALWAYS (1 - alpha_bar_{t-1} - beta_tilde) = 0.35
      // In DDIM, deterministic coeff^2 is (1 - alpha_bar_{t-1} - sigma^2) which adapts automatically!
      const detVar = algo === "ddpm"
        ? (targetNoiseVar - betaTilde)
        : (targetNoiseVar - randVar);
      const actualTotal = detVar + randVar;
      const missing = targetNoiseVar - actualTotal;
      const isOk = Math.abs(missing) < 1e-6;

      const detPct = Math.round((detVar / targetNoiseVar) * 100);
      const randPct = Math.round((randVar / targetNoiseVar) * 100);
      const missPct = Math.max(0, 100 - detPct - randPct);

      let verdict = "";
      if (algo === "ddpm" && !zeroRand) {
        verdict = `<span style="color:var(--green);font-weight:800;">✅ 能量守恒！</span>确定性噪声 (${detVar.toFixed(2)}) + 随机掷骰子 (${randVar.toFixed(2)}) = ${actualTotal.toFixed(2)}，严格匹配神经网络训练时期待的总噪声方差 ${targetNoiseVar.toFixed(2)}。`;
      } else if (algo === "ddpm" && zeroRand) {
        verdict = `<span style="color:var(--rose);font-weight:800;">🚨 能量缺口 ${missing.toFixed(2)}（方差丢失 → 图像糊成肉色！）</span>DDPM 的确定性系数写死了 ${detVar.toFixed(2)}，强行把随机项清零后，输出 $x_{t-1}$ 的实际噪声能量只有 ${actualTotal.toFixed(2)}，比网络训练期待的 ${targetNoiseVar.toFixed(2)} 少了 ${missPct}%，分布严重偏离导致崩溃！`;
      } else if (algo === "ddim" && !zeroRand) {
        verdict = `<span style="color:var(--green);font-weight:800;">✅ 随机 DDIM（等价于一般随机采样）</span>：两项噪声方差之和 = ${actualTotal.toFixed(2)}，完美守恒。`;
      } else {
        verdict = `<span style="color:var(--teal);font-weight:800;">🏆 DDIM 确定性采样大成功！</span>当你把随机项 $\\sigma_t$ 设为 0 时，DDIM 公式里的第②项 $\\sqrt{1-\\bar{\\alpha}_{t-1}-\\sigma_t^2}$ 会<strong>自动把那 ${betaTilde.toFixed(2)} 的能量补进确定性噪声里</strong>（0.35 → 0.60），总噪声方差依然严丝合缝等于 ${targetNoiseVar.toFixed(2)}！既确定可复现，又清晰不糊！`;
      }

      root.innerHTML = `
        <div style="display:flex;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
          <div class="pill-group" style="margin:0;">
            <button class="pill-btn ${algo === "ddpm" ? "active" : ""}" data-va="ddpm">DDPM 采样公式</button>
            <button class="pill-btn ${algo === "ddim" ? "active" : ""}" data-va="ddim">DDIM 采样公式</button>
          </div>
          <div class="pill-group" style="margin:0;">
            <button class="pill-btn ${!zeroRand ? "active" : ""}" data-zr="0">🎲 保留随机噪声项</button>
            <button class="pill-btn ${zeroRand ? "active" : ""}" data-zr="1">🛑 强行令随机噪声 = 0</button>
          </div>
        </div>

        <div style="background:var(--bg-subtle);padding:15px;border-radius:10px;border:1px solid var(--border);margin-bottom:12px;">
          <div style="font-size:0.86rem;font-weight:700;margin-bottom:8px;">
            假设某步训练要求的总噪声方差 $\\text{Var}_{\\text{标准}} = 1 - \\bar{\\alpha}_{t-1} = ${targetNoiseVar.toFixed(2)}$（其中 $\\tilde{\\beta}_t = ${betaTilde.toFixed(2)}$）
          </div>
          <div style="display:flex;height:28px;border-radius:8px;overflow:hidden;border:1px solid var(--border-strong);background:var(--bg-elevated);margin-bottom:10px;">
            <div style="width:${detPct}%;background:#2563eb;color:#fff;font-size:0.78rem;font-weight:700;display:flex;align-items:center;justify-content:center;transition:width 0.25s;">
              ②确定性项 ${detVar.toFixed(2)}
            </div>
            ${randPct > 0 ? `
              <div style="width:${randPct}%;background:#0d9488;color:#fff;font-size:0.78rem;font-weight:700;display:flex;align-items:center;justify-content:center;transition:width 0.25s;">
                ③随机项 ${randVar.toFixed(2)}
              </div>
            ` : ""}
            ${missPct > 0 ? `
              <div style="width:${missPct}%;background:repeating-linear-gradient(45deg,#fecdd3,#fecdd3 6px,#fff1f2 6px,#fff1f2 12px);color:#be123c;font-size:0.78rem;font-weight:800;display:flex;align-items:center;justify-content:center;">
                缺失 ${missing.toFixed(2)} !
              </div>
            ` : ""}
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;font-size:0.84rem;">
            <div style="background:var(--bg-elevated);padding:9px 12px;border-radius:8px;border:1px solid var(--border);">
              ② 确定性噪声方差：<strong style="color:#2563eb;">${detVar.toFixed(2)}</strong>
            </div>
            <div style="background:var(--bg-elevated);padding:9px 12px;border-radius:8px;border:1px solid var(--border);">
              ③ 随机噪声方差：<strong style="color:#0d9488;">${randVar.toFixed(2)}</strong>
            </div>
            <div style="background:var(--bg-elevated);padding:9px 12px;border-radius:8px;border:1px solid ${isOk ? "var(--green-border)" : "var(--rose-border)"};">
              实际总方差 vs 目标：<strong style="color:${isOk ? "var(--green)" : "var(--rose)"};">${actualTotal.toFixed(2)} / ${targetNoiseVar.toFixed(2)}</strong>
            </div>
          </div>
        </div>

        <div style="font-size:0.88rem;padding:12px 14px;border-radius:8px;background:${isOk ? "var(--green-soft)" : "var(--rose-soft)"};border:1px solid ${isOk ? "var(--green-border)" : "var(--rose-border)"};">
          ${verdict}
        </div>
      `;

      root.querySelectorAll("[data-va]").forEach((b) => {
        b.addEventListener("click", () => { algo = b.dataset.va; render(); });
      });
      root.querySelectorAll("[data-zr]").forEach((b) => {
        b.addEventListener("click", () => { zeroRand = b.dataset.zr === "1"; render(); });
      });

      if (typeof window.renderMathInElement === "function") {
        window.renderMathInElement(root, {
          delimiters: [{ left: "$", right: "$", display: false }],
          throwOnError: false
        });
      }
    }

    render();
  }

  /* ---------- Lab 3: DDPM -> DDIM -> Single-Step Trajectory Visualizer ---------- */
  function initTrajectoryLab() {
    const root = document.getElementById("lab-diff-trajectory");
    if (!root) return;

    const modes = {
      ddpm: {
        title: "DDPM（马尔科夫随机漫步，约 1000 步）",
        steps: "1000 步",
        det: "否（每步都要掷骰子 σ_t z）",
        note: "为了保证每步反向分布近似单峰高斯、且 x₁ 与 x₀ 分布足够接近，必须老老实实沿着弯曲流形慢慢走 1000 小步，不能跳步。",
        path: "M 660 155 C 610 110, 560 185, 510 120 C 460 60, 415 170, 360 105 C 300 45, 250 150, 195 95 C 145 55, 110 115, 75 95",
        dots: [[660,155],[615,130],[575,152],[530,136],[485,92],[435,126],[390,128],[345,84],[295,94],[245,120],[195,95],[145,76],[105,96],[75,95]],
        color: "#2563eb",
        dashed: "3,4"
      },
      ddim: {
        title: "DDIM（非马尔科夫跳步，20~50 步，仍需多步）",
        steps: "20 ~ 50 步（跳步加速 20×）",
        det: "当 σ_t=0 时完全确定（同噪声必出同图）",
        note: "保持边缘分布 q(x_t|x_0) 不变即可跳过中间小步；但因为真实采样轨迹本身是一条带弯曲弧度的非线性曲线，直接 1 步拉直还是会偏离轨道、画糊！",
        path: "M 660 155 C 550 75, 430 165, 320 95 C 225 42, 145 122, 75 95",
        dots: [[660,155],[520,118],[375,118],[225,75],[75,95]],
        color: "#0d9488",
        dashed: "0"
      },
      rectified: {
        title: "Rectified Flow / SDXL-Turbo（拉直路径 / 对抗蒸馏，1~4 步）",
        steps: "1 ~ 4 步（实时出图）",
        det: "是（直接直达终点）",
        note: "两条破解路线：① 从训练阶段重新设计（如 Rectified Flow / Consistency Models），硬生生把弯曲路径“拉成一条直线”；② 新增 GAN 判别器或 SDS Loss 直接监督单步跳跃后的图像真实度！",
        path: "M 660 155 L 75 95",
        dots: [[660,155],[75,95]],
        color: "#d97706",
        dashed: "0"
      }
    };

    let mode = "ddpm";

    function render() {
      const m = modes[mode];
      const dotsSvg = m.dots.map(([x, y], idx) => {
        if (idx === 0 || idx === m.dots.length - 1) return "";
        return `<circle cx="${x}" cy="${y}" r="5" fill="${m.color}" stroke="#ffffff" stroke-width="1.5"/>`;
      }).join("");

      root.innerHTML = `
        <div class="pill-group">
          <button class="pill-btn ${mode === "ddpm" ? "active" : ""}" data-tm="ddpm">1️⃣ DDPM（1000 步弯路）</button>
          <button class="pill-btn ${mode === "ddim" ? "active" : ""}" data-tm="ddim">2️⃣ DDIM（跳步确定曲线）</button>
          <button class="pill-btn ${mode === "rectified" ? "active" : ""}" data-tm="rectified">3️⃣ Rectified Flow / Turbo（1 步直线）</button>
        </div>

        <div class="figure-stage svg-stage" style="margin-bottom:12px;">
          <svg viewBox="0 0 740 210" width="100%" style="max-width:720px;height:auto;font-family:var(--font-sans);">
            <!-- Ghost true curved manifold -->
            <path d="M 660 155 C 550 75, 430 165, 320 95 C 225 42, 145 122, 75 95" fill="none" stroke="#cbd5e1" stroke-width="10" stroke-linecap="round" opacity="0.45"/>
            <text x="360" y="34" text-anchor="middle" font-size="11" fill="#64748b">浅灰背景带 = 真实数据流的弯曲非线性轨迹</text>

            <!-- Active path -->
            <path d="${m.path}" fill="none" stroke="${m.color}" stroke-width="3.2" stroke-dasharray="${m.dashed}" stroke-linecap="round"/>
            ${dotsSvg}

            <!-- Endpoints -->
            <rect x="16" y="65" width="74" height="58" rx="10" fill="#dcfce7" stroke="#16a34a" stroke-width="2"/>
            <text x="53" y="91" text-anchor="middle" font-size="13" font-weight="800" fill="#166534">x₀</text>
            <text x="53" y="109" text-anchor="middle" font-size="10.5" fill="#15803d">高清原图</text>

            <rect x="646" y="125" width="78" height="58" rx="10" fill="#fee2e2" stroke="#e11d48" stroke-width="2"/>
            <text x="685" y="151" text-anchor="middle" font-size="13" font-weight="800" fill="#9f1239">x_T</text>
            <text x="685" y="169" text-anchor="middle" font-size="10.5" fill="#be123c">纯高斯噪声</text>
          </svg>
        </div>

        <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:10px;border:1px solid var(--border);font-size:0.87rem;">
          <div style="font-weight:800;color:${m.color};margin-bottom:6px;">${m.title}</div>
          <div><strong>典型步数：</strong>${m.steps} &nbsp;|&nbsp; <strong>确定性采样：</strong>${m.det}</div>
          <div style="margin-top:6px;color:var(--text-secondary);">💡 ${m.note}</div>
        </div>
      `;

      root.querySelectorAll("[data-tm]").forEach((b) => {
        b.addEventListener("click", () => { mode = b.dataset.tm; render(); });
      });
    }

    render();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initForwardLab();
    initVarianceEnergyLab();
    initTrajectoryLab();
  });
})();
