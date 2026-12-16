/* ==========================================================================
   Chap 11 / 12 / 13 专属交互实验室（纯原生 JS，100% file:// 离线兼容）
   Chap 11:
     1. lab-tsne-tail       — t-SNE 拥挤问题：高斯 vs 重尾 t 分布推力实验室
     2. lab-vae-latent      — AE vs VAE 隐空间采样、重参数化与 KL 博弈实验室
     3. lab-vqvae-quantizer — VQ-VAE 离散码本最近邻与直通估计器（STE）模拟器
   Chap 12:
     4. lab-mae-masking     — MAE 75% 遮蔽率与非对称编解码算力加速实验室
     5. lab-infonce-moco    — InfoNCE 温度 T 缩放 & MoCo 队列动量模拟器
   Chap 13:
     6. lab-consistency-ema — π-Model vs Temporal Ensembling vs Mean Teacher EMA 实验室
     7. lab-pseudo-entropy  — 伪标签（Hard vs Soft）阈值与熵最小化计算器
   ========================================================================== */

(function () {
  "use strict";

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  /* ========================================================================
     CHAP 11 LAB 1: t-SNE 拥挤问题（Gaussian vs Student-t 重尾曲线）
     ======================================================================== */
  function initTsneTailLab() {
    const root = document.getElementById("lab-tsne-tail");
    if (!root) return;

    let dHigh = 1.35; // 高维距离 ||x_i - x_j||
    let useSquared = true; // 标准平方距离 vs 课件简化版

    function render() {
      // High-dim Gaussian similarity S(d)
      const simVal = useSquared ? Math.exp(-(dHigh * dHigh)) : Math.exp(-dHigh);
      // Matching low-dim distance under SNE (Gaussian): same as dHigh
      const dLowSne = dHigh;
      // Matching low-dim distance under t-SNE: 1 / (1 + d^2) = simVal => d = sqrt(1/simVal - 1)
      const ratio = 1 / Math.max(simVal, 1e-6) - 1;
      const dLowTsne = useSquared ? Math.sqrt(Math.max(0, ratio)) : Math.max(0, ratio);
      const pushFactor = dHigh > 0.01 ? dLowTsne / dHigh : 1;

      // Build SVG curves for x in [0, 3.6]
      const W = 680, H = 235;
      const padL = 52, padR = 24, padT = 22, padB = 38;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;
      const maxX = 3.6;
      const toX = (x) => padL + (clamp(x, 0, maxX) / maxX) * plotW;
      const toY = (y) => padT + (1 - clamp(y, 0, 1)) * plotH;

      let pathGauss = "";
      let pathT = "";
      for (let i = 0; i <= 120; i++) {
        const x = (i / 120) * maxX;
        const yg = useSquared ? Math.exp(-(x * x)) : Math.exp(-x);
        const yt = useSquared ? 1 / (1 + x * x) : 1 / (1 + x);
        const cmd = i === 0 ? "M" : "L";
        pathGauss += `${cmd} ${toX(x).toFixed(1)} ${toY(yg).toFixed(1)} `;
        pathT += `${cmd} ${toX(x).toFixed(1)} ${toY(yt).toFixed(1)} `;
      }

      const xSne = toX(dLowSne);
      const xTsne = toX(Math.min(dLowTsne, maxX));
      const ySim = toY(simVal);

      // Grid lines
      let gridSvg = "";
      [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5].forEach((xv) => {
        const gx = toX(xv);
        gridSvg += `<line x1="${gx}" y1="${padT}" x2="${gx}" y2="${padT + plotH}" stroke="var(--border)" stroke-dasharray="3,3"/>`;
        gridSvg += `<text x="${gx}" y="${H - 14}" text-anchor="middle" font-size="11" fill="var(--text-muted)">${xv.toFixed(1)}</text>`;
      });
      [0, 0.25, 0.5, 0.75, 1.0].forEach((yv) => {
        const gy = toY(yv);
        gridSvg += `<line x1="${padL}" y1="${gy}" x2="${padL + plotW}" y2="${gy}" stroke="var(--border)" stroke-dasharray="3,3"/>`;
        gridSvg += `<text x="${padL - 8}" y="${gy + 4}" text-anchor="end" font-size="11" fill="var(--text-muted)">${yv.toFixed(2)}</text>`;
      });

      const regimeMsg =
        dHigh < 0.7
          ? "🟢 <strong>同类近邻区</strong>：两条曲线几乎重合，高维近邻在低维依然紧紧靠在一起（放大倍数接近 1×）。"
          : dHigh < 1.5
            ? "🟠 <strong>中等距离临界区（拥挤重灾区）</strong>：为了匹配同样的高维相似度，t-SNE 强迫不同簇在低维推开更远（形成清晰空白缝隙），彻底缓解拥挤坍缩！"
            : "🔴 <strong>远距离强排斥区</strong>：高斯尾部早已趋近 0，而重尾 t 分布衰减极慢，迫使不相关类别在 2D 画布上被大幅推开，簇间边界极其分明！";

      root.innerHTML = `
        <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;margin-bottom:12px;">
          <div style="flex:1;min-width:240px;">
            <label style="display:block;font-size:0.86rem;font-weight:700;margin-bottom:6px;">
              拖动高维样本距离 <code>‖xⁱ − xʲ‖₂</code>：<span style="color:var(--primary);font-family:var(--font-mono);">${dHigh.toFixed(2)}</span>
            </label>
            <input type="range" id="tsne-d-slider" min="0.2" max="2.2" step="0.05" value="${dHigh}" style="width:100%;accent-color:var(--primary);" />
          </div>
          <div class="pill-group" style="margin:0;">
            <button class="pill-btn ${useSquared ? "active" : ""}" data-sq="1">标准论文版（距离平方 d²）</button>
            <button class="pill-btn ${!useSquared ? "active" : ""}" data-sq="0">课件 P18 简写版（距离 d）</button>
          </div>
        </div>

        <div class="figure-stage svg-stage" style="margin-bottom:12px;">
          <svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:680px;height:auto;font-family:var(--font-sans);">
            ${gridSvg}
            <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--text-muted)" stroke-width="1.5"/>
            <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="var(--text-muted)" stroke-width="1.5"/>
            <path d="${pathGauss}" fill="none" stroke="#ea580c" stroke-width="2.8"/>
            <path d="${pathT}" fill="none" stroke="#2563eb" stroke-width="2.8"/>

            <!-- Horizontal matching gap -->
            <line x1="${xSne}" y1="${ySim}" x2="${xTsne}" y2="${ySim}" stroke="var(--text)" stroke-width="3" stroke-dasharray="5,3"/>
            <circle cx="${xSne}" cy="${ySim}" r="6" fill="#ea580c" stroke="#fff" stroke-width="2"/>
            <circle cx="${xTsne}" cy="${ySim}" r="6" fill="#2563eb" stroke="#fff" stroke-width="2"/>

            <!-- Legend -->
            <rect x="${W - 235}" y="${padT + 4}" width="208" height="52" rx="8" fill="var(--bg-elevated)" stroke="var(--border)"/>
            <line x1="${W - 223}" y1="${padT + 22}" x2="${W - 198}" y2="${padT + 22}" stroke="#ea580c" stroke-width="3"/>
            <text x="${W - 190}" y="${padT + 26}" font-size="11.5" font-weight="700" fill="var(--text)">高维 / SNE: exp(-d${useSquared ? "²" : ""})</text>
            <line x1="${W - 223}" y1="${padT + 42}" x2="${W - 198}" y2="${padT + 42}" stroke="#2563eb" stroke-width="3"/>
            <text x="${W - 190}" y="${padT + 46}" font-size="11.5" font-weight="700" fill="var(--text)">低维 t-SNE: 1/(1+d${useSquared ? "²" : ""})</text>

            <text x="${W / 2}" y="${H - 1}" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--text-secondary)">样本间距（横线越长 = t-SNE 额外推开的距离越大）</text>
          </svg>
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-bottom:10px;">
          <div style="background:var(--bg-subtle);padding:10px 12px;border-radius:10px;border:1px solid var(--border);">
            <div style="font-size:0.78rem;color:var(--text-muted);">目标相似度 S(xⁱ, xʲ)</div>
            <div style="font-size:1.15rem;font-weight:800;color:var(--amber);font-family:var(--font-mono);">${simVal.toFixed(3)}</div>
          </div>
          <div style="background:var(--bg-subtle);padding:10px 12px;border-radius:10px;border:1px solid var(--border);">
            <div style="font-size:0.78rem;color:var(--text-muted);">SNE 所需低维距离</div>
            <div style="font-size:1.15rem;font-weight:800;color:#ea580c;font-family:var(--font-mono);">${dLowSne.toFixed(2)}</div>
          </div>
          <div style="background:var(--bg-subtle);padding:10px 12px;border-radius:10px;border:1px solid var(--border);">
            <div style="font-size:0.78rem;color:var(--text-muted);">t-SNE 所需低维距离</div>
            <div style="font-size:1.15rem;font-weight:800;color:var(--primary);font-family:var(--font-mono);">${dLowTsne > 9.9 ? "> 9.9" : dLowTsne.toFixed(2)}</div>
          </div>
          <div style="background:var(--bg-subtle);padding:10px 12px;border-radius:10px;border:1px solid var(--border);">
            <div style="font-size:0.78rem;color:var(--text-muted);">簇间推开倍率</div>
            <div style="font-size:1.15rem;font-weight:800;color:var(--teal);font-family:var(--font-mono);">${pushFactor.toFixed(2)}×</div>
          </div>
        </div>
        <div style="font-size:0.86rem;background:var(--bg-subtle);padding:10px 14px;border-radius:10px;border-left:4px solid var(--primary);">${regimeMsg}</div>
      `;

      const slider = root.querySelector("#tsne-d-slider");
      if (slider) {
        slider.addEventListener("input", (e) => {
          dHigh = parseFloat(e.target.value);
          render();
        });
      }
      root.querySelectorAll("[data-sq]").forEach((btn) => {
        btn.addEventListener("click", () => {
          useSquared = btn.dataset.sq === "1";
          render();
        });
      });
    }

    render();
  }

  /* ========================================================================
     CHAP 11 LAB 2: AE vs VAE 隐空间采样、重参数化与 KL 散度博弈
     ======================================================================== */
  function initVaeLatentLab() {
    const root = document.getElementById("lab-vae-latent");
    if (!root) return;

    let mode = "vae"; // "ae" | "vae"
    let m1 = 0.8;
    let sigma1 = -0.2; // 对应课件 c = exp(sigma) * e + m
    let eps = 0.65;
    let samplePt = { x: 0.0, y: 0.0 }; // 用户在 2D 隐空间点击采样的点

    function randNormal() {
      const u1 = Math.max(1e-6, Math.random());
      const u2 = Math.random();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }

    function render() {
      const std1 = Math.exp(sigma1);
      const c1 = std1 * eps + m1;
      // Slide P30-32 KL formula: exp(sigma) - (1 + sigma) + m^2
      // (Note: when sigma represents log(variance), KL = 0.5*(exp(logvar) - 1 - logvar + m^2); slide omits 0.5 constant)
      const klSlide = Math.exp(sigma1) - (1 + sigma1) + m1 * m1;

      // Evaluate samplePt validity in 2D latent plane [-3, 3] x [-3, 3]
      // Two training prototypes: Full Moon at (-1.6, 0.2) & Crescent at (1.6, 0.2) in AE;
      // In VAE they overlap smoothly around (-0.85, 0) and (0.85, 0) inside N(0, I)
      const distA = Math.hypot(samplePt.x - (mode === "vae" ? -0.9 : -1.8), samplePt.y);
      const distB = Math.hypot(samplePt.x - (mode === "vae" ? 0.9 : 1.8), samplePt.y);

      let decodeStatus = "";
      let moonPhase = 0.5; // 0 = full moon, 1 = crescent, -1 = broken noise
      if (mode === "ae") {
        if (distA < 0.65) {
          moonPhase = 0.05;
          decodeStatus = "✅ 刚好踩中「满月」记忆孤岛：重建清晰，但纯属死记硬背。";
        } else if (distB < 0.65) {
          moonPhase = 0.95;
          decodeStatus = "✅ 刚好踩中「弯月」记忆孤岛：重建清晰，但无泛化过渡。";
        } else {
          moonPhase = -1;
          decodeStatus = "💥 踩进 AE 隐空间「黑洞死区」！训练从未覆盖此处，Decoder 吐出不知所云的乱码！";
        }
      } else {
        const w = clamp((samplePt.x + 1.4) / 2.8, 0, 1);
        const r = Math.hypot(samplePt.x, samplePt.y);
        if (r > 2.45) {
          moonPhase = -1;
          decodeStatus = "⚠️ 跑出 2.5σ 高概率圈太远了，拉回中心 N(0,I) 附近试试！";
        } else {
          moonPhase = w;
          decodeStatus = `✨ 落在连续 N(0,I) 云团内！平滑生成「${Math.round((1 - w) * 100)}% 满月 + ${Math.round(w * 100)}% 弯月」的自然过渡态！`;
        }
      }

      // Render decoded preview icon (Moon SVG)
      let previewSvg = "";
      if (moonPhase < 0) {
        previewSvg = `
          <rect x="10" y="10" width="80" height="80" rx="10" fill="#1e293b"/>
          <path d="M22 28 L42 66 L58 24 L78 72 M26 70 L72 34" stroke="#f43f5e" stroke-width="3" fill="none" stroke-dasharray="4,3"/>
          <text x="50" y="55" text-anchor="middle" font-size="13" font-weight="800" fill="#fda4af">乱码 ?!</text>
        `;
      } else {
        const offset = 6 + moonPhase * 28;
        previewSvg = `
          <rect x="10" y="10" width="80" height="80" rx="10" fill="#0f172a"/>
          <circle cx="50" cy="50" r="24" fill="#fbbf24"/>
          <circle cx="${(50 + 36 - offset).toFixed(1)}" cy="47" r="22" fill="#0f172a" opacity="${moonPhase < 0.12 ? 0 : 1}"/>
        `;
      }

      // 2D Latent space map [-3, 3] -> SVG [0..280]
      const S = 250;
      const toSx = (x) => ((x + 3) / 6) * S;
      const toSy = (y) => ((3 - y) / 6) * S;

      const clustersSvg =
        mode === "ae"
          ? `
            <circle cx="${toSx(-1.8)}" cy="${toSy(0)}" r="22" fill="#fbbf24" fill-opacity="0.35" stroke="#d97706" stroke-width="2"/>
            <text x="${toSx(-1.8)}" y="${toSy(0) + 4}" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text)">满月岛</text>
            <circle cx="${toSx(1.8)}" cy="${toSy(0)}" r="22" fill="#38bdf8" fill-opacity="0.35" stroke="#0284c7" stroke-width="2"/>
            <text x="${toSx(1.8)}" y="${toSy(0) + 4}" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text)">弯月岛</text>
            <text x="${toSx(0)}" y="${toSy(0.8)}" text-anchor="middle" font-size="11" font-weight="700" fill="var(--rose)">大片空白黑洞（未训练区）</text>
          `
          : `
            <circle cx="${toSx(0)}" cy="${toSy(0)}" r="${(2.1 / 6) * S}" fill="var(--teal)" fill-opacity="0.10" stroke="var(--teal)" stroke-dasharray="5,4" stroke-width="1.5"/>
            <circle cx="${toSx(-0.9)}" cy="${toSy(0)}" r="46" fill="#fbbf24" fill-opacity="0.28" stroke="#d97706" stroke-width="1.8"/>
            <text x="${toSx(-1.05)}" y="${toSy(0) + 4}" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text)">满月云</text>
            <circle cx="${toSx(0.9)}" cy="${toSy(0)}" r="46" fill="#38bdf8" fill-opacity="0.28" stroke="#0284c7" stroke-width="1.8"/>
            <text x="${toSx(1.05)}" y="${toSy(0) + 4}" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text)">弯月云</text>
            <text x="${toSx(0)}" y="${toSy(1.65)}" text-anchor="middle" font-size="11" font-weight="700" fill="var(--teal)">KL 约束向 N(0,I) 对齐，无缝重叠</text>
          `;

      root.innerHTML = `
        <div class="pill-group" style="margin-bottom:12px;">
          <button class="pill-btn ${mode === "vae" ? "active" : ""}" data-vaemode="vae">✨ VAE（连续正态隐空间）</button>
          <button class="pill-btn ${mode === "ae" ? "active" : ""}" data-vaemode="ae">🏝️ 普通 AE（离散孤岛隐空间）</button>
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px;align-items:start;">
          <!-- Left: Interactive 2D Latent Plane -->
          <div style="background:var(--bg-subtle);padding:14px;border-radius:12px;border:1px solid var(--border);">
            <div style="font-size:0.84rem;font-weight:700;margin-bottom:8px;">① 点击下方 2D 隐空间任意点采样 z：</div>
            <div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;">
              <svg id="vae-plane" viewBox="0 0 ${S} ${S}" width="220" height="220" style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:10px;cursor:crosshair;">
                <line x1="0" y1="${S / 2}" x2="${S}" y2="${S / 2}" stroke="var(--border)"/>
                <line x1="${S / 2}" y1="0" x2="${S / 2}" y2="${S}" stroke="var(--border)"/>
                ${clustersSvg}
                <circle cx="${toSx(samplePt.x)}" cy="${toSy(samplePt.y)}" r="7" fill="var(--rose)" stroke="#fff" stroke-width="2"/>
              </svg>
              <div style="text-align:center;">
                <div style="font-size:0.78rem;color:var(--text-muted);margin-bottom:4px;">Decoder 解码结果</div>
                <svg viewBox="0 0 100 100" width="96" height="96">${previewSvg}</svg>
                <div style="font-family:var(--font-mono);font-size:0.78rem;color:var(--text-secondary);">z=(${samplePt.x.toFixed(1)}, ${samplePt.y.toFixed(1)})</div>
              </div>
            </div>
            <div style="margin-top:8px;font-size:0.83rem;color:var(--text-secondary);">${decodeStatus}</div>
          </div>

          <!-- Right: Reparameterization Trick & KL Penalty Calculator -->
          <div style="background:var(--bg-subtle);padding:14px;border-radius:12px;border:1px solid var(--border);">
            <div style="font-size:0.84rem;font-weight:700;margin-bottom:10px;">② 重参数化技巧与 KL 惩罚实时算子（课件 P30–P32）</div>
            <div style="margin-bottom:8px;">
              <label style="font-size:0.82rem;display:flex;justify-content:space-between;">
                <span>均值 <strong>mᵢ</strong>（偏离 0 越远，KL 惩罚越大）</span>
                <strong style="font-family:var(--font-mono);color:var(--primary);">${m1.toFixed(2)}</strong>
              </label>
              <input type="range" id="vae-m" min="-2.5" max="2.5" step="0.1" value="${m1}" style="width:100%;accent-color:var(--primary);"/>
            </div>
            <div style="margin-bottom:10px;">
              <label style="font-size:0.82rem;display:flex;justify-content:space-between;">
                <span>噪声对数尺度 <strong>σᵢ</strong>（σ=0 对应 exp(σ)=1 最优）</span>
                <strong style="font-family:var(--font-mono);color:var(--teal);">${sigma1.toFixed(2)} (exp=${std1.toFixed(2)})</strong>
              </label>
              <input type="range" id="vae-s" min="-2.5" max="1.5" step="0.1" value="${sigma1}" style="width:100%;accent-color:var(--teal);"/>
            </div>
            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:10px;">
              <span style="font-size:0.82rem;">外部标准正态噪声 <strong>eᵢ ~ N(0,1)</strong> = <code style="font-weight:700;">${eps.toFixed(2)}</code></span>
              <button class="icon-btn" id="vae-resample" style="padding:4px 10px;font-size:0.78rem;">🎲 重采样 eᵢ</button>
            </div>
            <div style="background:var(--bg-elevated);padding:10px 12px;border-radius:8px;border:1px solid var(--border);font-family:var(--font-mono);font-size:0.82rem;line-height:1.7;">
              <div><strong>采样隐码 cᵢ</strong> = exp(${sigma1.toFixed(1)})×(${eps.toFixed(2)}) + (${m1.toFixed(1)}) = <strong style="color:var(--primary);">${c1.toFixed(2)}</strong></div>
              <div><strong>KL 正则项</strong> = exp(σᵢ) - (1 + σᵢ) + mᵢ² = <strong style="color:${klSlide > 1.5 ? "var(--rose)" : "var(--teal)"};">${klSlide.toFixed(2)}</strong></div>
            </div>
            <div style="margin-top:8px;font-size:0.8rem;color:var(--text-muted);">
              💡 试试把 <strong>σᵢ 拉到 -2.5</strong>（试图消灭噪声退化成普通 AE）：你会发现 <strong>exp(σᵢ)-(1+σᵢ)</strong> 反而暴涨至 <strong>${(Math.exp(-2.5) - (1 - 2.5)).toFixed(2)}</strong>，这就是 KL 强迫保持噪声方差接近 1 的秘密！
            </div>
          </div>
        </div>
      `;

      root.querySelectorAll("[data-vaemode]").forEach((btn) => {
        btn.addEventListener("click", () => {
          mode = btn.dataset.vaemode;
          render();
        });
      });

      const plane = root.querySelector("#vae-plane");
      if (plane) {
        plane.addEventListener("click", (ev) => {
          const rect = plane.getBoundingClientRect();
          const rx = (ev.clientX - rect.left) / rect.width;
          const ry = (ev.clientY - rect.top) / rect.height;
          samplePt = {
            x: clamp(rx * 6 - 3, -2.8, 2.8),
            y: clamp(3 - ry * 6, -2.8, 2.8)
          };
          render();
        });
      }

      const mEl = root.querySelector("#vae-m");
      if (mEl) {
        mEl.addEventListener("input", (e) => {
          m1 = parseFloat(e.target.value);
          render();
        });
      }
      const sEl = root.querySelector("#vae-s");
      if (sEl) {
        sEl.addEventListener("input", (e) => {
          sigma1 = parseFloat(e.target.value);
          render();
        });
      }
      const resBtn = root.querySelector("#vae-resample");
      if (resBtn) {
        resBtn.addEventListener("click", () => {
          eps = clamp(randNormal(), -2.5, 2.5);
          render();
        });
      }
    }

    render();
  }

  /* ========================================================================
     CHAP 11 LAB 3: VQ-VAE 离散码本最近邻与直通估计器（STE）
     ======================================================================== */
  function initVqvaeLab() {
    const root = document.getElementById("lab-vqvae-quantizer");
    if (!root) return;

    const codebook = [
      { id: 1, name: "#37 左胡须猫", x: -1.6, y: 1.3, color: "#2563eb" },
      { id: 2, name: "#89 右胡须猫", x: 1.5, y: 1.4, color: "#0d9488" },
      { id: 3, name: "#12 竖耳橘猫", x: -1.5, y: -1.2, color: "#d97706" },
      { id: 4, name: "#53 垂耳蓝猫", x: 1.4, y: -1.3, color: "#7c3aed" },
      { id: 5, name: "#64 闭眼睡猫", x: 0.0, y: 0.1, color: "#e11d48" }
    ];
    let ze = { x: -0.9, y: 0.9 };
    const beta = 0.25;

    function render() {
      let best = codebook[0];
      let bestDist2 = Infinity;
      const dists = codebook.map((e) => {
        const d2 = (ze.x - e.x) ** 2 + (ze.y - e.y) ** 2;
        if (d2 < bestDist2) {
          bestDist2 = d2;
          best = e;
        }
        return { ...e, d2 };
      });

      const S = 260;
      const toSx = (x) => ((x + 2.6) / 5.2) * S;
      const toSy = (y) => ((2.6 - y) / 5.2) * S;

      const cbNodes = dists
        .map((e) => {
          const isWin = e.id === best.id;
          return `
            <circle cx="${toSx(e.x)}" cy="${toSy(e.y)}" r="${isWin ? 11 : 7}"
                    fill="${e.color}" fill-opacity="${isWin ? 0.95 : 0.45}"
                    stroke="${isWin ? "#1e293b" : "none"}" stroke-width="2.5"/>
            <text x="${toSx(e.x)}" y="${toSy(e.y) - 14}" text-anchor="middle" font-size="10.5"
                  font-weight="${isWin ? 800 : 600}" fill="var(--text)">${e.name}</text>
          `;
        })
        .join("");

      const codebookLoss = bestDist2;
      const commitLoss = beta * bestDist2;

      root.innerHTML = `
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:16px;align-items:center;">
          <div style="text-align:center;">
            <div style="font-size:0.83rem;font-weight:700;margin-bottom:6px;">点击 2D 嵌入空间移动编码器输出 <code>z_e(x)</code>：</div>
            <svg id="vq-plane" viewBox="0 0 ${S} ${S}" width="250" height="250" style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:12px;cursor:crosshair;">
              <line x1="0" y1="${S / 2}" x2="${S}" y2="${S / 2}" stroke="var(--border)"/>
              <line x1="${S / 2}" y1="0" x2="${S / 2}" y2="${S}" stroke="var(--border)"/>
              <!-- Forward snap arrow (blue) -->
              <line x1="${toSx(ze.x)}" y1="${toSy(ze.y)}" x2="${toSx(best.x)}" y2="${toSy(best.y)}" stroke="#2563eb" stroke-width="2.5" stroke-dasharray="5,3"/>
              <!-- Backward STE copy arrow (red curved) -->
              <path d="M ${toSx(best.x)} ${toSy(best.y)} Q ${(toSx(best.x) + toSx(ze.x)) / 2} ${(toSy(best.y) + toSy(ze.y)) / 2 - 22}, ${toSx(ze.x)} ${toSy(ze.y)}"
                    fill="none" stroke="#e11d48" stroke-width="2.2"/>
              ${cbNodes}
              <rect x="${toSx(ze.x) - 7}" y="${toSy(ze.y) - 7}" width="14" height="14" rx="3" fill="#f59e0b" stroke="#fff" stroke-width="2"/>
              <text x="${toSx(ze.x)}" y="${toSy(ze.y) + 21}" text-anchor="middle" font-size="11" font-weight="800" fill="#d97706">z_e(x)</text>
            </svg>
          </div>
          <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:12px;border:1px solid var(--border);font-size:0.85rem;">
            <div style="font-weight:800;margin-bottom:8px;color:var(--text);">⚡ 硬量化结果与直通估计器（STE）</div>
            <div style="margin-bottom:6px;">
              <strong>前向最近邻查找（argmin）：</strong><br>
              <span style="color:var(--primary);font-weight:700;">z_q = ${best.name}</span>（L2 距离平方 = <code>${bestDist2.toFixed(2)}</code>）
            </div>
            <div style="margin-bottom:8px;padding:8px 10px;background:var(--bg-elevated);border-radius:8px;border:1px solid var(--border);font-family:var(--font-mono);font-size:0.8rem;">
              <div><strong>前向值</strong>：z_e + sg[z_q - z_e] = <strong>z_q</strong>（离散清晰）</div>
              <div style="color:var(--rose);"><strong>反向梯度</strong>：∂L/∂z_e ← ∂L/∂z_q（跳过不可微 argmin！）</div>
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:8px;">
              <div style="background:var(--bg-elevated);padding:8px;border-radius:8px;border:1px solid var(--border);">
                <div style="font-size:0.75rem;color:var(--text-muted);">Codebook Loss ‖sg[z]-z_q‖²</div>
                <div style="font-weight:800;color:var(--primary);font-family:var(--font-mono);">${codebookLoss.toFixed(2)}</div>
              </div>
              <div style="background:var(--bg-elevated);padding:8px;border-radius:8px;border:1px solid var(--border);">
                <div style="font-size:0.75rem;color:var(--text-muted);">Commitment 0.25‖z-sg[z_q]‖²</div>
                <div style="font-weight:800;color:var(--teal);font-family:var(--font-mono);">${commitLoss.toFixed(2)}</div>
              </div>
            </div>
            <div style="font-size:0.81rem;color:var(--text-muted);">
              💡 无论你怎么点，解码器永远只收到<strong>纯粹的离散码本向量</strong>，绝不会把“左胡须”和“右胡须”糊成平均模糊图！
            </div>
          </div>
        </div>
      `;

      const plane = root.querySelector("#vq-plane");
      if (plane) {
        plane.addEventListener("click", (ev) => {
          const rect = plane.getBoundingClientRect();
          const rx = (ev.clientX - rect.left) / rect.width;
          const ry = (ev.clientY - rect.top) / rect.height;
          ze = {
            x: clamp(rx * 5.2 - 2.6, -2.4, 2.4),
            y: clamp(2.6 - ry * 5.2, -2.4, 2.4)
          };
          render();
        });
      }
    }

    render();
  }

  /* ========================================================================
     CHAP 12 LAB 1: MAE 75% 遮蔽率与非对称编解码算力加速器
     ======================================================================== */
  function initMaeMaskingLab() {
    const root = document.getElementById("lab-mae-masking");
    if (!root) return;

    // 4x4 = 16 patches stylized flamingo/sunset grid
    const patchColors = [
      "#1e293b", "#334155", "#f97316", "#fb923c",
      "#334155", "#fb7185", "#f43f5e", "#fdba74",
      "#475569", "#fda4af", "#e11d48", "#fb7185",
      "#0f172a", "#1e293b", "#be123c", "#334155"
    ];
    const patchIcons = [
      "🌌", "🌌", "🦩", "☀️",
      "🌌", "🦩", "🦩", "☁️",
      "🌿", "🦩", "🪶", "🪶",
      "💧", "💧", "🦩", "💧"
    ];
    let maskPct = 75;
    let seedOrder = [0, 1, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 2, 6, 10, 14]; // shuffled indices

    function shuffleOrder() {
      const arr = Array.from({ length: 16 }, (_, i) => i);
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        const tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
      }
      seedOrder = arr;
    }

    function render() {
      const totalN = 196; // ViT-Base/Large standard 14x14 patches
      const maskedGridCount = Math.round((maskPct / 100) * 16);
      const maskedSet = new Set(seedOrder.slice(0, maskedGridCount));
      const visRatio = 1 - maskPct / 100;
      const visN = Math.max(1, Math.round(totalN * visRatio));

      // Approximate relative compute:
      // Symmetric (BERT-style: all N tokens go through heavy encoder): 100% Enc + 10% Dec = 1.10
      // Asymmetric MAE: heavy encoder sees only visRatio (approx 0.7*visRatio + 0.3*visRatio^2 for FFN+SA), lightweight decoder (0.10) sees all N
      const encCost = 0.7 * visRatio + 0.3 * visRatio * visRatio;
      const decCost = 0.10;
      const maeTotal = encCost + decCost;
      const fullTotal = 1.0 + decCost;
      const speedup = fullTotal / maeTotal;

      let cellsHtml = "";
      for (let i = 0; i < 16; i++) {
        const isMasked = maskedSet.has(i);
        cellsHtml += `
          <div style="width:46px;height:46px;border-radius:6px;display:flex;align-items:center;justify-content:center;font-size:1.15rem;
                      background:${isMasked ? "var(--bg-subtle)" : patchColors[i]};
                      border:2px solid ${isMasked ? "var(--border-strong)" : "rgba(255,255,255,0.25)"};
                      color:${isMasked ? "var(--text-muted)" : "#fff"};font-weight:700;transition:all 0.2s;">
            ${isMasked ? "?" : patchIcons[i]}
          </div>
        `;
      }

      const insight =
        maskPct <= 30
          ? "⚠️ <strong>遮蔽率过低（类似 BERT 的 15%–30%）</strong>：图像像素高度冗余！模型直接抄旁边邻居像素就能插值蒙混过关，根本学不到“这是一只火烈鸟”的全局语义，而且编码器要吃进 70%+ 的 Token，训练很慢。"
          : maskPct >= 65 && maskPct <= 80
            ? "🎯 <strong>MAE 黄金区间（约 75%）</strong>：大片图像被遮住，靠局部插值彻底没戏，逼迫重型 ViT 编码器必须从全局残片里真正理解物体结构；同时编码器只需算 25% Token，预训练直接提速 <strong>" + speedup.toFixed(1) + "×</strong>！"
            : maskPct > 80
              ? "🔥 <strong>极端遮蔽（> 80%）</strong>：算力省到极致，但可见信息过于稀少，模型难以推断出合理的物体形态与位置关系，下游精度开始回落。"
              : "📊 <strong>中等遮蔽（35%–60%）</strong>：局部冗余有所缓解，提速中等，但仍不如 75% 那样既逼出深层语义又大幅削减编码器算力。";

      root.innerHTML = `
        <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;margin-bottom:12px;">
          <div style="flex:1;min-width:230px;">
            <label style="display:block;font-size:0.86rem;font-weight:700;margin-bottom:6px;">
              调整图像 Patch 遮蔽比例（Masking Ratio）：<span style="color:var(--primary);font-family:var(--font-mono);">${maskPct}%</span>
              <span style="font-weight:400;color:var(--text-muted);">（可见 Token 仅占 ${100 - maskPct}%）</span>
            </label>
            <input type="range" id="mae-ratio-slider" min="15" max="90" step="5" value="${maskPct}" style="width:100%;accent-color:var(--primary);"/>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <button class="pill-btn ${maskPct === 15 ? "active" : ""}" data-maep="15">BERT 风格 15%</button>
            <button class="pill-btn ${maskPct === 75 ? "active" : ""}" data-maep="75">MAE 黄金 75%</button>
            <button class="icon-btn" id="mae-shuffle" style="padding:5px 11px;font-size:0.8rem;">🎲 重随机遮罩</button>
          </div>
        </div>

        <div style="display:grid;grid-template-columns:auto 1fr;gap:18px;align-items:center;margin-bottom:12px;" class="mae-grid-wrap">
          <div style="display:grid;grid-template-columns:repeat(4,46px);gap:4px;padding:10px;background:var(--bg-elevated);border:1px solid var(--border);border-radius:12px;">
            ${cellsHtml}
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;">
            <div style="background:var(--bg-subtle);padding:11px 13px;border-radius:10px;border:1px solid var(--border);">
              <div style="font-size:0.76rem;color:var(--text-muted);">送入重型 Encoder 的 Token</div>
              <div style="font-size:1.15rem;font-weight:800;color:var(--primary);font-family:var(--font-mono);">${visN} / ${totalN}</div>
              <div style="font-size:0.74rem;color:var(--text-muted);">省去 ${(maskPct)}% 无效计算</div>
            </div>
            <div style="background:var(--bg-subtle);padding:11px 13px;border-radius:10px;border:1px solid var(--border);">
              <div style="font-size:0.76rem;color:var(--text-muted);">送入轻量 Decoder 的 Token</div>
              <div style="font-size:1.15rem;font-weight:800;color:var(--teal);font-family:var(--font-mono);">${totalN} / ${totalN}</div>
              <div style="font-size:0.74rem;color:var(--text-muted);">仅占总算力约 10%</div>
            </div>
            <div style="background:var(--bg-subtle);padding:11px 13px;border-radius:10px;border:1px solid var(--border);">
              <div style="font-size:0.76rem;color:var(--text-muted);">相对全量编码提速</div>
              <div style="font-size:1.25rem;font-weight:800;color:var(--amber);font-family:var(--font-mono);">${speedup.toFixed(2)}×</div>
              <div style="font-size:0.74rem;color:var(--text-muted);">非对称结构红利</div>
            </div>
          </div>
        </div>
        <div style="font-size:0.85rem;background:var(--bg-subtle);padding:10px 14px;border-radius:10px;border-left:4px solid var(--teal);">${insight}</div>
      `;

      const slider = root.querySelector("#mae-ratio-slider");
      if (slider) {
        slider.addEventListener("input", (e) => {
          maskPct = parseInt(e.target.value, 10);
          render();
        });
      }
      root.querySelectorAll("[data-maep]").forEach((btn) => {
        btn.addEventListener("click", () => {
          maskPct = parseInt(btn.dataset.maep, 10);
          render();
        });
      });
      const shBtn = root.querySelector("#mae-shuffle");
      if (shBtn) {
        shBtn.addEventListener("click", () => {
          shuffleOrder();
          render();
        });
      }
    }

    render();
  }

  /* ========================================================================
     CHAP 12 LAB 2: InfoNCE 温度 T 缩放 & MoCo 队列动量模拟器
     ======================================================================== */
  function initInfonceMocoLab() {
    const root = document.getElementById("lab-infonce-moco");
    if (!root) return;

    let preset = "cosine"; // "cosine" | "slide27"
    let temp = 0.2;
    let momentum = 0.999;
    let step = 1;
    let qTheta = 1.0;
    let kTheta = 1.0;
    let queueHistory = [
      { step: 0, theta: 1.000 },
      { step: 0, theta: 1.000 },
      { step: 0, theta: 1.000 },
      { step: 0, theta: 1.000 }
    ];

    function softmaxT(scores, T) {
      const scaled = scores.map((s) => s / T);
      const m = Math.max(...scaled);
      const exps = scaled.map((x) => Math.exp(x - m));
      const sum = exps.reduce((a, b) => a + b, 0);
      return exps.map((e) => e / sum);
    }

    function stepMoco() {
      step += 1;
      // Query encoder jumps via gradient step
      qTheta += 0.35;
      // Key encoder updates via momentum: k = m * k + (1 - m) * q
      kTheta = momentum * kTheta + (1 - momentum) * qTheta;
      queueHistory = queueHistory.slice(1).concat([{ step, theta: kTheta }]);
    }

    function resetMoco() {
      step = 1;
      qTheta = 1.0;
      kTheta = 1.0;
      queueHistory = [
        { step: 0, theta: 1.0 },
        { step: 0, theta: 1.0 },
        { step: 0, theta: 1.0 },
        { step: 0, theta: 1.0 }
      ];
    }

    function render() {
      const items =
        preset === "slide27"
          ? [
              { label: "y₁（正样本）", val: 100, isPos: true },
              { label: "y₂（负样本 1）", val: 10, isPos: false },
              { label: "y₃（负样本 2）", val: 1, isPos: false }
            ]
          : [
              { label: "正样本（同一橘猫增强）", val: 0.85, isPos: true },
              { label: "困难负样本（老虎）", val: 0.68, isPos: false },
              { label: "中等负样本（柯基犬）", val: 0.30, isPos: false },
              { label: "简单负样本（蓝天）", val: -0.10, isPos: false }
            ];

      const probs = softmaxT(items.map((it) => it.val), temp);
      const loss = -Math.log(Math.max(probs[0], 1e-12));

      const barsHtml = items
        .map((it, i) => {
          const pct = (probs[i] * 100).toFixed(1);
          return `
            <div style="display:grid;grid-template-columns:155px 52px 1fr 56px;align-items:center;gap:8px;margin-bottom:7px;font-size:0.83rem;">
              <div style="font-weight:${it.isPos ? 800 : 500};color:${it.isPos ? "var(--teal)" : "var(--text)"};">${it.label}</div>
              <div style="font-family:var(--font-mono);color:var(--text-muted);font-size:0.78rem;">s=${it.val}</div>
              <div style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:999px;height:12px;overflow:hidden;">
                <div style="width:${pct}%;height:100%;background:${it.isPos ? "var(--teal)" : i === 1 ? "var(--rose)" : "var(--primary)"};transition:width 0.2s;"></div>
              </div>
              <div style="font-family:var(--font-mono);font-weight:700;text-align:right;">${pct}%</div>
            </div>
          `;
        })
        .join("");

      const maxDrift = Math.abs(queueHistory[queueHistory.length - 1].theta - queueHistory[0].theta);
      const qBoxes = queueHistory
        .map(
          (slot, idx) => `
          <div style="flex:1;padding:7px 4px;border-radius:8px;text-align:center;border:1px solid var(--border);background:var(--bg-elevated);font-size:0.76rem;">
            <div style="color:var(--text-muted);">${idx === 0 ? "最旧(出队)" : idx === queueHistory.length - 1 ? "最新(入队)" : "队列中"}</div>
            <div style="font-family:var(--font-mono);font-weight:800;color:var(--primary);">θ_k=${slot.theta.toFixed(3)}</div>
          </div>
        `
        )
        .join("");

      root.innerHTML = `
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:16px;">
          <!-- Left: InfoNCE Temperature -->
          <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:12px;border:1px solid var(--border);">
            <div style="font-weight:800;font-size:0.88rem;margin-bottom:8px;">🌡️ A. InfoNCE 温度系数 T 实验室（课件 P27）</div>
            <div class="pill-group" style="margin-bottom:10px;">
              <button class="pill-btn ${preset === "cosine" ? "active" : ""}" data-ncep="cosine">余弦相似度场景</button>
              <button class="pill-btn ${preset === "slide27" ? "active" : ""}" data-ncep="slide27">课件 P27 原数 [100,10,1]</button>
            </div>
            <div style="margin-bottom:10px;">
              <label style="font-size:0.82rem;display:flex;justify-content:space-between;">
                <span>温度系数 <strong>T</strong>（越小越聚焦困难负样本）</span>
                <strong style="font-family:var(--font-mono);color:var(--primary);">T = ${temp.toFixed(preset === "slide27" ? 0 : 2)}</strong>
              </label>
              <input type="range" id="nce-temp" min="${preset === "slide27" ? 1 : 0.05}" max="${preset === "slide27" ? 120 : 2.0}" step="${preset === "slide27" ? 1 : 0.05}" value="${temp}" style="width:100%;accent-color:var(--primary);"/>
            </div>
            ${barsHtml}
            <div style="margin-top:8px;padding-top:8px;border-top:1px dashed var(--border);display:flex;justify-content:space-between;font-size:0.82rem;">
              <span>InfoNCE Loss = −ln(P_pos)</span>
              <strong style="font-family:var(--font-mono);color:var(--amber);">${loss.toFixed(3)}</strong>
            </div>
          </div>

          <!-- Right: MoCo Queue & Momentum -->
          <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:12px;border:1px solid var(--border);">
            <div style="font-weight:800;font-size:0.88rem;margin-bottom:8px;">🔄 B. MoCo FIFO 队列 + 动量更新模拟（课件 P23–P24）</div>
            <div style="margin-bottom:8px;">
              <label style="font-size:0.82rem;display:flex;justify-content:space-between;">
                <span>动量系数 <strong>m</strong>（θ_k ← m·θ_k + (1-m)·θ_q）</span>
                <strong style="font-family:var(--font-mono);color:var(--teal);">m = ${momentum.toFixed(3)}</strong>
              </label>
              <input type="range" id="moco-m" min="0.0" max="0.999" step="0.001" value="${momentum}" style="width:100%;accent-color:var(--teal);"/>
            </div>
            <div style="display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap;">
              <button class="pill-btn active" id="moco-step-btn">▶ 训练一步（入队/出队）</button>
              <button class="icon-btn" id="moco-preset-999" style="padding:4px 10px;font-size:0.78rem;">MoCo 标配 m=0.999</button>
              <button class="icon-btn" id="moco-preset-0" style="padding:4px 10px;font-size:0.78rem;">无动量 m=0</button>
            </div>
            <div style="font-size:0.78rem;color:var(--text-muted);margin-bottom:6px;">
              Step ${step} | Query 编码器 θ_q = <strong>${qTheta.toFixed(2)}</strong> | 队列首尾特征漂移 = <strong style="color:${maxDrift < 0.05 ? "var(--teal)" : "var(--rose)"};">${maxDrift.toFixed(3)}</strong>
            </div>
            <div style="display:flex;gap:6px;margin-bottom:8px;">${qBoxes}</div>
            <div style="font-size:0.8rem;color:var(--text-secondary);">
              ${maxDrift < 0.05
                ? "✅ <strong>队列特征高度一致（全且稳）</strong>：m=0.999 时每次只换 0.1% 参数，新旧 Key 几乎出自同一编码器！"
                : "⚠️ <strong>队列特征剧烈漂移（不一致）</strong>：Key 编码器变化太快，队列里旧特征已经过时，对比信号混乱！"}
            </div>
          </div>
        </div>
      `;

      root.querySelectorAll("[data-ncep]").forEach((btn) => {
        btn.addEventListener("click", () => {
          preset = btn.dataset.ncep;
          temp = preset === "slide27" ? 100 : 0.2;
          render();
        });
      });
      const tEl = root.querySelector("#nce-temp");
      if (tEl) {
        tEl.addEventListener("input", (e) => {
          temp = parseFloat(e.target.value);
          render();
        });
      }
      const mEl = root.querySelector("#moco-m");
      if (mEl) {
        mEl.addEventListener("input", (e) => {
          momentum = parseFloat(e.target.value);
          render();
        });
      }
      const stepBtn = root.querySelector("#moco-step-btn");
      if (stepBtn) {
        stepBtn.addEventListener("click", () => {
          stepMoco();
          render();
        });
      }
      const p999 = root.querySelector("#moco-preset-999");
      if (p999) {
        p999.addEventListener("click", () => {
          momentum = 0.999;
          resetMoco();
          stepMoco();
          stepMoco();
          stepMoco();
          render();
        });
      }
      const p0 = root.querySelector("#moco-preset-0");
      if (p0) {
        p0.addEventListener("click", () => {
          momentum = 0.0;
          resetMoco();
          stepMoco();
          stepMoco();
          stepMoco();
          render();
        });
      }
    }

    render();
  }

  /* ========================================================================
     CHAP 13 LAB 1: 一致性正则演进（π-Model vs Temporal Ensembling vs Mean Teacher）
     ======================================================================== */
  function initConsistencyEmaLab() {
    const root = document.getElementById("lab-consistency-ema");
    if (!root) return;

    let beta = 0.9;
    let method = "mt"; // "pi" | "te" | "mt"
    // Deterministic noisy student trajectory around improving true target
    const rawNoise = [0.22, -0.18, 0.25, -0.21, 0.16, -0.14, 0.20, -0.17, 0.15, -0.12, 0.14, -0.11, 0.10, -0.09, 0.12, -0.08, 0.07, -0.06, 0.08, -0.05];
    const altNoise = [-0.19, 0.21, -0.16, 0.23, -0.18, 0.17, -0.15, 0.19, -0.13, 0.14, -0.12, 0.11, -0.09, 0.12, -0.08, 0.10, -0.07, 0.08, -0.06, 0.07];

    function render() {
      const N = rawNoise.length;
      const trueCurve = [];
      const studentCurve = [];
      const targetCurve = [];

      let ema = 0.45;
      for (let t = 0; t < N; t++) {
        const truth = 0.45 + 0.43 * (1 - Math.exp(-t / 6));
        const stu = clamp(truth + rawNoise[t], 0.05, 0.98);
        trueCurve.push(truth);
        studentCurve.push(stu);

        if (method === "pi") {
          targetCurve.push(clamp(truth + altNoise[t], 0.05, 0.98));
        } else if (method === "te") {
          // Temporal Ensembling updates only once per epoch (every 4 steps in demo)
          if (t % 4 === 0) {
            ema = beta * ema + (1 - beta) * stu;
          }
          targetCurve.push(ema);
        } else {
          // Mean Teacher updates every single training step!
          ema = beta * ema + (1 - beta) * stu;
          targetCurve.push(ema);
        }
      }

      // Compute stability (average absolute error vs smooth truth)
      const mae = targetCurve.reduce((acc, v, i) => acc + Math.abs(v - trueCurve[i]), 0) / N;

      const W = 680, H = 225;
      const padL = 48, padR = 20, padT = 22, padB = 34;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;
      const toX = (i) => padL + (i / (N - 1)) * plotW;
      const toY = (v) => padT + (1 - v) * plotH;

      const makePath = (arr) =>
        arr.map((v, i) => `${i === 0 ? "M" : "L"} ${toX(i).toFixed(1)} ${toY(v).toFixed(1)}`).join(" ");

      const descMap = {
        pi: "🚗 <strong>π-Model</strong>：每次拿两条不同增强/Dropout 产生的<strong>瞬时抖动输出</strong>直接互比（蓝线 vs 橙线），需要两次前向且目标极其不稳定！",
        te: "🛣️ <strong>Temporal Ensembling（预测做 EMA）</strong>：每轮只前向一次，但必须等一整个 Epoch（图中每 4 步阶梯状更新一次）才更新历史表，大数据集更新太慢，像“只平均车辙轨迹，治标不治本”。",
        mt: "🎯 <strong>Mean Teacher（权重做 EMA）</strong>：每个训练 Step 高频平滑更新教师权重 <code>θ'ₜ = β·θ'ₜ₋₁ + (1−β)·θₜ</code>，既稳定又紧跟真实趋势，像“直接稳住方向盘角度和油门，治本”！"
      };

      root.innerHTML = `
        <div class="pill-group" style="margin-bottom:10px;">
          <button class="pill-btn ${method === "pi" ? "active" : ""}" data-cm="pi">1. π-Model（双前向互比）</button>
          <button class="pill-btn ${method === "te" ? "active" : ""}" data-cm="te">2. Temporal Ensembling（预测 EMA）</button>
          <button class="pill-btn ${method === "mt" ? "active" : ""}" data-cm="mt">3. Mean Teacher（权重 EMA）</button>
        </div>

        <div style="margin-bottom:10px;opacity:${method === "pi" ? 0.45 : 1};">
          <label style="font-size:0.84rem;font-weight:700;display:flex;justify-content:space-between;">
            <span>EMA 平滑系数 β（越接近 1 越稳越慢，越小越跟随当前观测）</span>
            <strong style="font-family:var(--font-mono);color:var(--primary);">β = ${beta.toFixed(2)}</strong>
          </label>
          <input type="range" id="ema-beta" min="0.10" max="0.98" step="0.02" value="${beta}" ${method === "pi" ? "disabled" : ""} style="width:100%;accent-color:var(--primary);"/>
        </div>

        <div class="figure-stage svg-stage" style="margin-bottom:10px;">
          <svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:680px;height:auto;font-family:var(--font-sans);">
            <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--text-muted)"/>
            <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="var(--text-muted)"/>
            <!-- Truth dashed -->
            <path d="${makePath(trueCurve)}" fill="none" stroke="var(--text-muted)" stroke-width="2" stroke-dasharray="6,4"/>
            <!-- Student noisy -->
            <path d="${makePath(studentCurve)}" fill="none" stroke="#f97316" stroke-width="2" stroke-opacity="0.7"/>
            <!-- Consistency Target -->
            <path d="${makePath(targetCurve)}" fill="none" stroke="#2563eb" stroke-width="3.2"/>

            <rect x="${W - 220}" y="${padT + 2}" width="196" height="62" rx="8" fill="var(--bg-elevated)" stroke="var(--border)"/>
            <line x1="${W - 208}" y1="${padT + 18}" x2="${W - 184}" y2="${padT + 18}" stroke="#f97316" stroke-width="2.5"/>
            <text x="${W - 176}" y="${padT + 22}" font-size="11" fill="var(--text)">Student 当前带噪观测</text>
            <line x1="${W - 208}" y1="${padT + 36}" x2="${W - 184}" y2="${padT + 36}" stroke="#2563eb" stroke-width="3"/>
            <text x="${W - 176}" y="${padT + 40}" font-size="11" font-weight="700" fill="var(--text)">一致性监督目标</text>
            <line x1="${W - 208}" y1="${padT + 53}" x2="${W - 184}" y2="${padT + 53}" stroke="var(--text-muted)" stroke-width="2" stroke-dasharray="4,3"/>
            <text x="${W - 176}" y="${padT + 57}" font-size="11" fill="var(--text-muted)">理想真实趋势</text>

            <text x="${W / 2}" y="${H - 6}" text-anchor="middle" font-size="11.5" fill="var(--text-secondary)">训练步数 Step（1 → 20） · 目标平均偏差 MAE = ${mae.toFixed(3)}</text>
          </svg>
        </div>
        <div style="font-size:0.85rem;background:var(--bg-subtle);padding:10px 14px;border-radius:10px;border-left:4px solid var(--primary);">${descMap[method]}</div>
      `;

      root.querySelectorAll("[data-cm]").forEach((btn) => {
        btn.addEventListener("click", () => {
          method = btn.dataset.cm;
          render();
        });
      });
      const bEl = root.querySelector("#ema-beta");
      if (bEl) {
        bEl.addEventListener("input", (e) => {
          beta = parseFloat(e.target.value);
          render();
        });
      }
    }

    render();
  }

  /* ========================================================================
     CHAP 13 LAB 2: 伪标签（Hard vs Soft）阈值与熵最小化计算器
     ======================================================================== */
  function initPseudoEntropyLab() {
    const root = document.getElementById("lab-pseudo-entropy");
    if (!root) return;

    // 5-class logits controlled by sharpness / presets
    let probs = [0.70, 0.30, 0.0, 0.0, 0.0];
    let threshold = 0.80;

    function normalize(arr) {
      const sum = arr.reduce((a, b) => a + b, 0);
      if (sum <= 0) return [0.2, 0.2, 0.2, 0.2, 0.2];
      return arr.map((v) => v / sum);
    }

    function entropy(p) {
      return p.reduce((acc, v) => (v > 1e-9 ? acc - v * Math.log(v) : acc), 0);
    }

    function render() {
      const normP = normalize(probs);
      const ent = entropy(normP);
      const maxEnt = Math.log(5); // ln 5 ≈ 1.609
      const maxP = Math.max(...normP);
      const argmax = normP.indexOf(maxP);
      const accepted = maxP >= threshold;
      const hardVec = normP.map((_, i) => (i === argmax ? 1 : 0));

      const bars = normP
        .map((p, i) => {
          const pct = (p * 100).toFixed(1);
          const isWin = i === argmax;
          return `
            <div style="display:grid;grid-template-columns:68px 1fr 56px;align-items:center;gap:8px;margin-bottom:6px;font-size:0.83rem;">
              <div style="font-weight:${isWin ? 800 : 500};">Class ${i + 1}</div>
              <div style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:999px;height:14px;overflow:hidden;position:relative;">
                <div style="width:${pct}%;height:100%;background:${isWin ? (accepted ? "var(--teal)" : "var(--amber)") : "var(--primary)"};transition:width 0.2s;"></div>
              </div>
              <div style="font-family:var(--font-mono);font-weight:700;text-align:right;">${pct}%</div>
            </div>
          `;
        })
        .join("");

      root.innerHTML = `
        <div class="pill-group" style="margin-bottom:10px;">
          <button class="pill-btn" data-pp="sharp">🌟 高置信尖峰 [0.92, 0.02×4]</button>
          <button class="pill-btn" data-pp="slide16">📘 课件 P16 案例 [0.70, 0.30]</button>
          <button class="pill-btn" data-pp="uniform">🌫️ 极度迷茫均匀 [0.20×5]</button>
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px;align-items:start;">
          <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:12px;border:1px solid var(--border);">
            <div style="font-weight:800;font-size:0.86rem;margin-bottom:8px;">模型对无标签样本 xᵘ 的预测分布 yᵘ：</div>
            ${bars}
            <div style="margin-top:10px;">
              <label style="font-size:0.82rem;display:flex;justify-content:space-between;">
                <span>拖动「最自信类」概率集中度（模拟熵最小化）</span>
                <strong style="font-family:var(--font-mono);color:var(--primary);">${(maxP * 100).toFixed(0)}%</strong>
              </label>
              <input type="range" id="pe-conf" min="0.20" max="0.99" step="0.01" value="${maxP.toFixed(2)}" style="width:100%;accent-color:var(--primary);"/>
            </div>
            <div style="margin-top:8px;">
              <label style="font-size:0.82rem;display:flex;justify-content:space-between;">
                <span>伪标签准入置信阈值 τ</span>
                <strong style="font-family:var(--font-mono);color:var(--teal);">τ = ${threshold.toFixed(2)}</strong>
              </label>
              <input type="range" id="pe-tau" min="0.50" max="0.98" step="0.02" value="${threshold}" style="width:100%;accent-color:var(--teal);"/>
            </div>
          </div>

          <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:12px;border:1px solid var(--border);font-size:0.84rem;">
            <div style="font-weight:800;margin-bottom:8px;">📊 伪标签判定 & 熵值诊断（课件 P16–P17）</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px;">
              <div style="background:var(--bg-elevated);padding:9px;border-radius:8px;border:1px solid var(--border);">
                <div style="font-size:0.74rem;color:var(--text-muted);">信息熵 E(yᵘ)</div>
                <div style="font-size:1.15rem;font-weight:800;font-family:var(--font-mono);color:${ent < 0.5 ? "var(--teal)" : ent < 1.1 ? "var(--amber)" : "var(--rose)"};">${ent.toFixed(3)}</div>
                <div style="font-size:0.72rem;color:var(--text-muted);">上限 ln5 ≈ ${maxEnt.toFixed(3)}</div>
              </div>
              <div style="background:var(--bg-elevated);padding:9px;border-radius:8px;border:1px solid var(--border);">
                <div style="font-size:0.74rem;color:var(--text-muted);">是否入选训练集？</div>
                <div style="font-size:1.0rem;font-weight:800;color:${accepted ? "var(--teal)" : "var(--rose)"};">${accepted ? "✅ 入选（≥ τ）" : "❌ 过滤（< τ）"}</div>
                <div style="font-size:0.72rem;color:var(--text-muted);">防低质量噪音</div>
              </div>
            </div>
            <div style="background:var(--bg-elevated);padding:9px 11px;border-radius:8px;border:1px solid var(--border);font-family:var(--font-mono);font-size:0.78rem;line-height:1.65;margin-bottom:8px;">
              <div><strong style="color:var(--teal);">Hard Label（有效）</strong>：[${hardVec.join(", ")}] → 强迫置信度推向 100%</div>
              <div><strong style="color:var(--rose);">Soft Label（无效）</strong>：[${normP.map((v) => v.toFixed(2)).join(", ")}] → 预测=目标，梯度为 0！</div>
            </div>
            <div style="font-size:0.8rem;color:var(--text-secondary);">
              ${ent < 0.45
                ? "✅ <strong>低熵（Good!）</strong>：预测高度集中，说明样本远离决策边界，落在某个高密度类簇内部。"
                : ent > 1.25
                  ? "❌ <strong>高熵（Bad!）</strong>：模型在 5 个类别间举棋不定，说明决策边界穿过了高密度区，熵正则项会狠狠惩罚！"
                  : "⚠️ <strong>中等熵</strong>：有一定倾向但还不够坚决，最小化 E(yᵘ) 会推动它变得更加尖锐自信。"}
            </div>
          </div>
        </div>
      `;

      root.querySelectorAll("[data-pp]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const p = btn.dataset.pp;
          if (p === "sharp") probs = [0.92, 0.02, 0.02, 0.02, 0.02];
          else if (p === "slide16") probs = [0.70, 0.30, 0.0, 0.0, 0.0];
          else probs = [0.20, 0.20, 0.20, 0.20, 0.20];
          render();
        });
      });
      const cEl = root.querySelector("#pe-conf");
      if (cEl) {
        cEl.addEventListener("input", (e) => {
          const top = parseFloat(e.target.value);
          const rem = (1 - top) / 4;
          probs = [top, rem, rem, rem, rem];
          render();
        });
      }
      const tauEl = root.querySelector("#pe-tau");
      if (tauEl) {
        tauEl.addEventListener("input", (e) => {
          threshold = parseFloat(e.target.value);
          render();
        });
      }
    }

    render();
  }

  document.addEventListener("DOMContentLoaded", function () {
    initTsneTailLab();
    initVaeLatentLab();
    initVqvaeLab();
    initMaeMaskingLab();
    initInfonceMocoLab();
    initConsistencyEmaLab();
    initPseudoEntropyLab();
  });
})();
