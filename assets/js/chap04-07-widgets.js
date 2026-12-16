/* ==========================================================================
   Chap 4 / Chap 6 / Chap 7 专属交互实验室（100% 离线原生 Vanilla JS）
   Chap 4:
     1. #lab-rnn-unroll       — RNN 顺序敏感步进器 & w^(T-1) 梯度爆炸/消失探测仪
     2. #lab-lstm-gates       — LSTM 三门控实时沙盒 & 课件 P32-P38 记忆寄存器 5 步推演
     3. #lab-ctc-decoder      — CTC 语音帧折叠去重解码器
   Chap 6:
     4. #lab-polysemy-embedding — 上下文词嵌入多义词 2D 语义空间实验室 (bank)
     5. #lab-bert-tasks       — BERT 四大下游任务微调模板浏览器 (Case 1-4)
     6. #lab-elmo-bert-gpt    — ELMo vs BERT (MLM) vs GPT (CLM) 可见上下文对比器
   Chap 7:
     7. #lab-peft-lora        — PEFT 七大方法对比器 & LoRA 秩 r 参数节省计算器
     8. #lab-ft-vs-prompt     — 专才微调 vs 通才提示 / RAG / Multi-Agent 实战选型器
   ========================================================================== */

(function () {
  /* ========================================================================
     CHAP 4 - LAB 1: RNN Unrolling & Gradient Vanishing/Exploding Simulator
     ======================================================================== */
  function initRnnUnrollLab() {
    const root = document.getElementById("lab-rnn-unroll");
    if (!root) return;

    let tab = "order"; // "order" | "cliff"
    let seqKey = "orig"; // "orig" | "rev"
    let step = 2; // 0, 1, 2
    let wVal = 1.01;
    let tSteps = 1000;
    let clipOn = false;

    const seqs = {
      orig: {
        name: "课件原序：[1,1] → [1,1] → [2,2]",
        inputs: [[1, 1], [1, 1], [2, 2]]
      },
      rev: {
        name: "打乱顺序：[2,2] → [1,1] → [1,1]",
        inputs: [[2, 2], [1, 1], [1, 1]]
      }
    };

    function computeSeq(inputs) {
      let a = [0, 0];
      const rows = [];
      for (let i = 0; i < inputs.length; i++) {
        const x = inputs[i];
        const sum = x[0] + x[1] + a[0] + a[1];
        const nextA = [sum, sum];
        const y = [nextA[0] + nextA[1], nextA[0] + nextA[1]];
        rows.push({ t: i + 1, x, prevA: a.slice(), a: nextA, y });
        a = nextA;
      }
      return rows;
    }

    function fmtBig(num) {
      if (!isFinite(num)) return "∞ (溢出 NaN!)";
      if (Math.abs(num) >= 1e6) return num.toExponential(2);
      if (Math.abs(num) > 0 && Math.abs(num) < 1e-4) return num.toExponential(2);
      return Number(num.toFixed(4)).toString();
    }

    function render() {
      const tabBar = `
        <div class="pill-group" style="margin-bottom:12px;">
          <button class="pill-btn ${tab === "order" ? "active" : ""}" data-tab="order">🔁 模式 A：序列顺序敏感演练（P17–P19）</button>
          <button class="pill-btn ${tab === "cliff" ? "active" : ""}" data-tab="cliff">📉 模式 B：$w^{T-1}$ 梯度悬崖探测仪（P26–P27）</button>
        </div>
      `;

      if (tab === "order") {
        const cur = seqs[seqKey];
        const rows = computeSeq(cur.inputs);
        const activeRow = rows[step];

        const svgBoxes = rows.map((r, idx) => {
          const cx = 135 + idx * 245;
          const isCur = idx === step;
          const isPast = idx <= step;
          const border = isCur ? "#2563eb" : isPast ? "#0d9488" : "var(--border-strong)";
          const bg = isCur ? "var(--primary-soft)" : "var(--bg-elevated)";
          return `
            <g style="cursor:pointer" data-step-svg="${idx}">
              ${idx > 0 ? `<path d="M ${cx - 110} 112 L ${cx - 72} 112" stroke="${isPast ? "#0d9488" : "#94a3b8"}" stroke-width="2.5" marker-end="url(#rnnArr)"/>` : ""}
              ${idx > 0 ? `<text x="${cx - 91}" y="102" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0d9488">a${idx}=[${rows[idx - 1].a.join(",")}]</text>` : ""}
              <rect x="${cx - 68}" y="14" width="136" height="36" rx="8" fill="${isPast ? "#fff7ed" : "var(--bg-subtle)"}" stroke="${isPast ? "#ea580c" : "var(--border)"}"/>
              <text x="${cx}" y="37" text-anchor="middle" font-size="12.5" font-weight="800" fill="${isPast ? "#c2410c" : "var(--text-muted)"}">y${r.t} = [${r.y.join(", ")}]</text>
              <line x1="${cx}" y1="84" x2="${cx}" y2="54" stroke="${isPast ? "#ea580c" : "#94a3b8"}" stroke-width="2" marker-end="url(#rnnArr)"/>
              <rect x="${cx - 68}" y="86" width="136" height="52" rx="10" fill="${bg}" stroke="${border}" stroke-width="${isCur ? 2.6 : 1.6}"/>
              <text x="${cx}" y="108" text-anchor="middle" font-size="12" font-weight="800" fill="var(--text)">共享 RNN (t=${r.t})</text>
              <text x="${cx}" y="128" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--primary)">记忆 a${r.t} = [${r.a.join(", ")}]</text>
              <line x1="${cx}" y1="170" x2="${cx}" y2="142" stroke="${isPast ? "#2563eb" : "#94a3b8"}" stroke-width="2" marker-end="url(#rnnArr)"/>
              <rect x="${cx - 56}" y="172" width="112" height="32" rx="8" fill="#fef3c7" stroke="#d97706"/>
              <text x="${cx}" y="192" text-anchor="middle" font-size="12" font-weight="800" fill="#92400e">x${r.t} = [${r.x.join(", ")}]</text>
            </g>
          `;
        }).join("");

        root.innerHTML = `
          ${tabBar}
          <div class="pill-group" style="margin-bottom:8px;">
            <button class="pill-btn ${seqKey === "orig" ? "active" : ""}" data-seq="orig">${seqs.orig.name}</button>
            <button class="pill-btn ${seqKey === "rev" ? "active" : ""}" data-seq="rev">${seqs.rev.name}</button>
          </div>
          <div class="pill-group">
            ${rows.map((r, i) => `
              <button class="pill-btn ${step === i ? "active" : ""}" data-step="${i}">第 ${r.t} 步 (x${r.t}=[${r.x.join(",")}])</button>
            `).join("")}
          </div>
          <div class="figure-stage svg-stage" style="margin-bottom:12px;">
            <svg viewBox="0 0 760 218" width="100%" style="max-width:740px;height:auto;font-family:var(--font-sans);">
              <defs>
                <marker id="rnnArr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
                </marker>
              </defs>
              ${svgBoxes}
            </svg>
          </div>
          <div style="background:var(--bg-subtle);padding:12px 15px;border-radius:10px;border:1px solid var(--border);font-size:0.88rem;">
            <div><strong>当前第 t=${activeRow.t} 步手算明细（权重全=1，线性激活）：</strong></div>
            <div style="font-family:var(--font-mono);margin:6px 0;color:var(--primary);">
              隐状态每维 = x₁+x₂+a_prev₁+a_prev₂ = ${activeRow.x[0]}+${activeRow.x[1]}+${activeRow.prevA[0]}+${activeRow.prevA[1]} = <strong>${activeRow.a[0]}</strong>
              &nbsp;→&nbsp; 输出 y${activeRow.t} = [${activeRow.a[0]}+${activeRow.a[1]}, ${activeRow.a[0]}+${activeRow.a[1]}] = <strong>[${activeRow.y.join(", ")}]</strong>
            </div>
            <div style="color:var(--teal);">
              💡 <strong>顺序敏感性验证：</strong>两套输入用的完全是同一批向量（两个 [1,1] 和一个 [2,2]），但原序最终输出为 <strong>[32, 32]</strong>，把 [2,2] 放前面则变成 <strong>[44, 44]</strong>——RNN 天然对词序敏感！
            </div>
          </div>
        `;
      } else {
        const yFinal = Math.pow(wVal, tSteps - 1);
        const gradApprox = (tSteps - 1) * Math.pow(wVal, tSteps - 2);
        const clippedGrad = clipOn ? Math.min(Math.abs(gradApprox), 5.0) : Math.abs(gradApprox);
        let statusText = "✅ 临界稳态（w = 1.00）：记忆无衰减也无爆炸，但现实训练极难精确保持 1.00！";
        let statusColor = "var(--teal)";
        if (wVal > 1.0005) {
          statusText = clipOn
            ? "🛡️ 梯度爆炸已触发 Gradient Clipping：原始梯度极其恐怖，但被强行截断在安全阈值 5.0 以内，避免参数飞出悬崖！"
            : "💥 梯度爆炸（Exploding Gradient）：|w| > 1 连乘后呈指数级飙升，参数更新一步飞出悬崖！试试勾选 Gradient Clipping！";
          statusColor = clipOn ? "var(--amber)" : "var(--rose)";
        } else if (wVal < 0.9995) {
          statusText = "🧊 梯度消失（Vanishing Gradient）：|w| < 1 连乘后输出与梯度迅速归零，早期记忆彻底遗忘！需要改用 LSTM/GRU！";
          statusColor = "var(--primary)";
        }

        // Sample 10 checkpoints for bar visual
        const bars = [];
        const samples = 10;
        for (let k = 0; k < samples; k++) {
          const tCur = Math.max(1, Math.round((k / (samples - 1)) * (tSteps - 1)) + 1);
          const v = Math.pow(wVal, tCur - 1);
          const logH = v <= 0 ? 2 : Math.min(100, Math.max(3, 50 + Math.log10(Math.max(1e-12, v)) * 12));
          bars.push({ tCur, v, h: logH });
        }

        root.innerHTML = `
          ${tabBar}
          <div class="pill-group" style="margin-bottom:10px;">
            <button class="pill-btn ${Math.abs(wVal - 0.99) < 0.001 ? "active" : ""}" data-preset-w="0.99">w = 0.99（消失）</button>
            <button class="pill-btn ${Math.abs(wVal - 1.0) < 0.001 ? "active" : ""}" data-preset-w="1.00">w = 1.00（临界）</button>
            <button class="pill-btn ${Math.abs(wVal - 1.01) < 0.001 ? "active" : ""}" data-preset-w="1.01">w = 1.01（爆炸 ≈20000）</button>
            <button class="pill-btn ${Math.abs(wVal - 0.5) < 0.001 ? "active" : ""}" data-preset-w="0.50">w = 0.50（极速衰减）</button>
          </div>

          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin-bottom:14px;background:var(--bg-subtle);padding:14px;border-radius:10px;border:1px solid var(--border);">
            <div>
              <label style="font-size:0.84rem;font-weight:700;display:flex;justify-content:space-between;">
                <span>循环权重 w</span><strong style="color:var(--primary);font-family:var(--font-mono);">${wVal.toFixed(3)}</strong>
              </label>
              <input type="range" id="rnn-w-slider" min="0.50" max="1.05" step="0.005" value="${wVal}" style="width:100%;margin-top:6px;">
            </div>
            <div>
              <label style="font-size:0.84rem;font-weight:700;display:flex;justify-content:space-between;">
                <span>序列长度 T（步）</span><strong style="color:var(--primary);font-family:var(--font-mono);">${tSteps}</strong>
              </label>
              <input type="range" id="rnn-t-slider" min="10" max="1000" step="10" value="${tSteps}" style="width:100%;margin-top:6px;">
            </div>
            <div style="display:flex;align-items:center;">
              <label style="font-size:0.86rem;font-weight:700;cursor:pointer;display:flex;align-items:center;gap:8px;">
                <input type="checkbox" id="rnn-clip-chk" ${clipOn ? "checked" : ""}>
                启用 Gradient Clipping (阈值 5.0)
              </label>
            </div>
          </div>

          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-bottom:14px;">
            <div style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:10px;padding:12px;text-align:center;">
              <div style="font-size:0.78rem;color:var(--text-muted);">第 T=${tSteps} 步输出 yᵀ = wᵀ⁻¹</div>
              <div style="font-size:1.25rem;font-weight:800;font-family:var(--font-mono);color:${statusColor};margin-top:4px;">${fmtBig(yFinal)}</div>
            </div>
            <div style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:10px;padding:12px;text-align:center;">
              <div style="font-size:0.78rem;color:var(--text-muted);">原始梯度量级 |∂yᵀ/∂w|</div>
              <div style="font-size:1.25rem;font-weight:800;font-family:var(--font-mono);color:var(--text);margin-top:4px;">${fmtBig(gradApprox)}</div>
            </div>
            <div style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:10px;padding:12px;text-align:center;">
              <div style="font-size:0.78rem;color:var(--text-muted);">实际更新梯度（${clipOn ? "已裁剪" : "未裁剪"}）</div>
              <div style="font-size:1.25rem;font-weight:800;font-family:var(--font-mono);color:${clipOn ? "var(--teal)" : statusColor};margin-top:4px;">${fmtBig(clippedGrad)}</div>
            </div>
          </div>

          <div style="display:flex;align-items:flex-end;gap:8px;height:110px;padding:10px 12px 4px;background:var(--bg-elevated);border:1px solid var(--border);border-radius:10px;margin-bottom:10px;">
            ${bars.map((b) => `
              <div style="flex:1;display:flex;flex-direction:column;align-items:center;height:100%;justify-content:flex-end;">
                <div style="width:100%;max-width:34px;height:${b.h.toFixed(0)}%;background:${wVal > 1.0005 ? "var(--rose)" : wVal < 0.9995 ? "var(--primary)" : "var(--teal)"};border-radius:5px 5px 0 0;transition:height 0.2s;" title="t=${b.tCur}: ${fmtBig(b.v)}"></div>
                <div style="font-size:0.68rem;color:var(--text-muted);margin-top:3px;">t=${b.tCur}</div>
              </div>
            `).join("")}
          </div>

          <div style="font-size:0.86rem;background:var(--bg-subtle);padding:11px 14px;border-radius:8px;border-left:3px solid ${statusColor};color:var(--text-secondary);">
            ${statusText}
          </div>
        `;
      }

      root.querySelectorAll("[data-tab]").forEach((b) => b.addEventListener("click", () => { tab = b.dataset.tab; render(); }));
      root.querySelectorAll("[data-seq]").forEach((b) => b.addEventListener("click", () => { seqKey = b.dataset.seq; render(); }));
      root.querySelectorAll("[data-step], [data-step-svg]").forEach((b) => b.addEventListener("click", () => { step = Number(b.dataset.step ?? b.dataset.stepSvg); render(); }));
      root.querySelectorAll("[data-preset-w]").forEach((b) => b.addEventListener("click", () => { wVal = Number(b.dataset.presetW); tSteps = 1000; render(); }));
      const wSlider = root.querySelector("#rnn-w-slider");
      const tSlider = root.querySelector("#rnn-t-slider");
      const clipChk = root.querySelector("#rnn-clip-chk");
      if (wSlider) wSlider.addEventListener("input", () => { wVal = Number(wSlider.value); render(); });
      if (tSlider) tSlider.addEventListener("input", () => { tSteps = Number(tSlider.value); render(); });
      if (clipChk) clipChk.addEventListener("change", () => { clipOn = clipChk.checked; render(); });
    }

    render();
  }

  /* ========================================================================
     CHAP 4 - LAB 2: LSTM 3-Gate Interactive Simulator & P32-P38 Register
     ======================================================================== */
  function initLstmGatesLab() {
    const root = document.getElementById("lab-lstm-gates");
    if (!root) return;

    let mode = "sandbox"; // "sandbox" | "slide"
    let cPrev = 5.0;
    let gZ = 3.0;
    let fIn = 1.0;
    let fFor = 1.0;
    let fOut = 0.0;
    let slideStep = 0;

    const slideSteps = [
      { t: 1, x: [3, 1, 0], cPrev: 0, fi: 1, ff: 1, fo: 0, cNew: 3, y: 0, desc: "x₂=1 → 输入门打开(≈1)、遗忘门打开(≈1)，把 x₁=3 写入记忆：c = 0×1 + 3×1 = 3；x₃=0 输出门关闭，故 y=0。" },
      { t: 2, x: [4, 1, 0], cPrev: 3, fi: 1, ff: 1, fo: 0, cNew: 7, y: 0, desc: "x₂=1 → 再次打开输入门并保持遗忘门开启，将 x₁=4 累加到旧记忆 3 上：c = 3×1 + 4×1 = 7！输出门仍关闭，y=0。" },
      { t: 3, x: [2, 0, 0], cPrev: 7, fi: 0, ff: 1, fo: 0, cNew: 7, y: 0, desc: "x₂=0 → 输入门关闭(≈0)，x₁=2 被彻底挡在门外！遗忘门保持开启(≈1)，旧记忆 7 完好保留，y=0。" },
      { t: 4, x: [1, 0, 1], cPrev: 7, fi: 0, ff: 1, fo: 1, cNew: 7, y: 7, desc: "x₃=1 → 输出门终于打开(≈1)！输入门仍关闭（忽略 x₁=1），记忆细胞里珍藏已久的 7 被顺利读出：y = 7×1 = 7！" },
      { t: 5, x: [3, -1, 0], cPrev: 7, fi: 0, ff: 0, fo: 0, cNew: 0, y: 0, desc: "x₂=-1 → 遗忘门骤然关闭(≈0)！旧记忆 7 × 0 = 0 被彻底清零重置，准备迎接下一段新序列！" }
    ];

    function render() {
      const topTabs = `
        <div class="pill-group" style="margin-bottom:12px;">
          <button class="pill-btn ${mode === "sandbox" ? "active" : ""}" data-m="sandbox">🎛️ 模式 A：三门控自由调门沙盒</button>
          <button class="pill-btn ${mode === "slide" ? "active" : ""}" data-m="slide">🧮 模式 B：课件 P32–P38 记忆寄存器 5 步还原</button>
        </div>
      `;

      let curCPrev, curGZ, curFi, curFf, curFo, curCNew, curA, noteHtml;
      if (mode === "sandbox") {
        curCPrev = cPrev;
        curGZ = gZ;
        curFi = fIn;
        curFf = fFor;
        curFo = fOut;
        curCNew = curGZ * curFi + curCPrev * curFf;
        curA = curCNew * curFo; // 采用课件 P34-P38 线性 h(c')=c' 便于心算验证
        noteHtml = `
          <div style="font-family:var(--font-mono);font-size:0.86rem;color:var(--primary);margin-bottom:6px;">
            c' = g(z)·f(z_i) + c·f(z_f) = (${curGZ.toFixed(1)})×(${curFi.toFixed(2)}) + (${curCPrev.toFixed(1)})×(${curFf.toFixed(2)}) = <strong>${curCNew.toFixed(2)}</strong>
            &nbsp;|&nbsp;
            a = c'·f(z_o) = (${curCNew.toFixed(2)})×(${curFo.toFixed(2)}) = <strong>${curA.toFixed(2)}</strong>
          </div>
          <div style="font-size:0.84rem;color:var(--text-secondary);">
            💡 提示：试试把<strong>遗忘门 f(z_f) 拉到 0</strong>，看看旧记忆如何瞬间清零；或者把<strong>遗忘门保持 1、输入门拉到 0</strong>，看看旧记忆如何像“保险箱”一样原封不动透传！
          </div>
        `;
      } else {
        const s = slideSteps[slideStep];
        curCPrev = s.cPrev;
        curGZ = s.x[0];
        curFi = s.fi;
        curFf = s.ff;
        curFo = s.fo;
        curCNew = s.cNew;
        curA = s.y;
        noteHtml = `<div style="font-size:0.87rem;color:var(--text-secondary);"><strong>第 t=${s.t} 步解析（输入 x₁=${s.x[0]}, x₂=${s.x[1]}, x₃=${s.x[2]}）：</strong>${s.desc}</div>`;
      }

      const gateColor = (v) => (v >= 0.7 ? "#16a34a" : v <= 0.3 ? "#e11d48" : "#d97706");

      const svgCell = `
        <div class="figure-stage svg-stage" style="margin-bottom:12px;">
          <svg viewBox="0 0 760 220" width="100%" style="max-width:740px;height:auto;font-family:var(--font-sans);">
            <defs>
              <marker id="lstmArr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
              </marker>
            </defs>
            <!-- Highway c_prev -> * -> + -> c_new -->
            <rect x="20" y="54" width="96" height="44" rx="10" fill="#dbeafe" stroke="#2563eb" stroke-width="1.8"/>
            <text x="68" y="73" text-anchor="middle" font-size="11" fill="#1e3a8a">旧记忆 c</text>
            <text x="68" y="90" text-anchor="middle" font-size="14" font-weight="800" fill="#1e3a8a">${curCPrev.toFixed(1)}</text>

            <line x1="116" y1="76" x2="188" y2="76" stroke="#2563eb" stroke-width="2.6" marker-end="url(#lstmArr)"/>
            <circle cx="206" cy="76" r="17" fill="var(--bg-elevated)" stroke="${gateColor(curFf)}" stroke-width="2.4"/>
            <text x="206" y="81" text-anchor="middle" font-size="15" font-weight="900" fill="${gateColor(curFf)}">×</text>

            <!-- Forget gate box -->
            <rect x="148" y="138" width="116" height="46" rx="8" fill="var(--bg-elevated)" stroke="${gateColor(curFf)}" stroke-width="1.8"/>
            <text x="206" y="157" text-anchor="middle" font-size="11" font-weight="800" fill="${gateColor(curFf)}">遗忘门 f(z_f)</text>
            <text x="206" y="175" text-anchor="middle" font-size="13" font-weight="800" fill="var(--text)">${curFf.toFixed(2)} ${curFf >= 0.7 ? "(保留)" : curFf <= 0.3 ? "(清空)" : "(半留)"}</text>
            <line x1="206" y1="138" x2="206" y2="96" stroke="${gateColor(curFf)}" stroke-width="2" marker-end="url(#lstmArr)"/>

            <!-- Add node -->
            <line x1="223" y1="76" x2="342" y2="76" stroke="#0d9488" stroke-width="2.8" marker-end="url(#lstmArr)"/>
            <text x="282" y="66" text-anchor="middle" font-size="11" font-weight="700" fill="#0d9488">${(curCPrev * curFf).toFixed(2)}</text>

            <circle cx="362" cy="76" r="18" fill="#fef3c7" stroke="#d97706" stroke-width="2.4"/>
            <text x="362" y="82" text-anchor="middle" font-size="18" font-weight="900" fill="#92400e">+</text>

            <!-- Input gate + g(z) -->
            <rect x="292" y="138" width="140" height="58" rx="8" fill="var(--bg-elevated)" stroke="${gateColor(curFi)}" stroke-width="1.8"/>
            <text x="362" y="157" text-anchor="middle" font-size="11" font-weight="800" fill="${gateColor(curFi)}">输入门 f(z_i) = ${curFi.toFixed(2)}</text>
            <text x="362" y="174" text-anchor="middle" font-size="11" fill="var(--text-secondary)">新输入 g(z) = ${curGZ.toFixed(1)}</text>
            <text x="362" y="190" text-anchor="middle" font-size="11.5" font-weight="800" fill="var(--primary)">写入量 = ${(curGZ * curFi).toFixed(2)}</text>
            <line x1="362" y1="138" x2="362" y2="97" stroke="${gateColor(curFi)}" stroke-width="2" marker-end="url(#lstmArr)"/>

            <!-- New memory c' -->
            <line x1="380" y1="76" x2="454" y2="76" stroke="#0d9488" stroke-width="2.8" marker-end="url(#lstmArr)"/>
            <rect x="458" y="54" width="102" height="44" rx="10" fill="#f0fdfa" stroke="#0d9488" stroke-width="2.2"/>
            <text x="509" y="73" text-anchor="middle" font-size="11" fill="#115e59">新记忆 c'</text>
            <text x="509" y="90" text-anchor="middle" font-size="14.5" font-weight="900" fill="#0f766e">${curCNew.toFixed(2)}</text>

            <!-- Output Gate -->
            <line x1="560" y1="76" x2="616" y2="76" stroke="#7c3aed" stroke-width="2.4" marker-end="url(#lstmArr)"/>
            <circle cx="634" cy="76" r="16" fill="var(--bg-elevated)" stroke="${gateColor(curFo)}" stroke-width="2.2"/>
            <text x="634" y="81" text-anchor="middle" font-size="15" font-weight="900" fill="${gateColor(curFo)}">×</text>

            <rect x="572" y="138" width="124" height="46" rx="8" fill="var(--bg-elevated)" stroke="${gateColor(curFo)}" stroke-width="1.8"/>
            <text x="634" y="157" text-anchor="middle" font-size="11" font-weight="800" fill="${gateColor(curFo)}">输出门 f(z_o)</text>
            <text x="634" y="175" text-anchor="middle" font-size="13" font-weight="800" fill="var(--text)">${curFo.toFixed(2)} ${curFo >= 0.7 ? "(放行)" : curFo <= 0.3 ? "(锁闭)" : "(部分)"}</text>
            <line x1="634" y1="138" x2="634" y2="95" stroke="${gateColor(curFo)}" stroke-width="2" marker-end="url(#lstmArr)"/>

            <!-- Output a -->
            <line x1="650" y1="76" x2="676" y2="76" stroke="#7c3aed" stroke-width="2.4" marker-end="url(#lstmArr)"/>
            <rect x="680" y="54" width="66" height="44" rx="10" fill="#f5f3ff" stroke="#7c3aed" stroke-width="2.2"/>
            <text x="713" y="73" text-anchor="middle" font-size="11" fill="#5b21b6">输出 a</text>
            <text x="713" y="90" text-anchor="middle" font-size="14" font-weight="900" fill="#6d28d9">${curA.toFixed(2)}</text>
          </svg>
        </div>
      `;

      let controlsHtml = "";
      if (mode === "sandbox") {
        controlsHtml = `
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;background:var(--bg-subtle);padding:12px 14px;border-radius:10px;border:1px solid var(--border);margin-bottom:12px;">
            <div>
              <label style="font-size:0.8rem;font-weight:700;display:flex;justify-content:space-between;"><span>旧记忆 c</span><strong>${cPrev.toFixed(1)}</strong></label>
              <input type="range" data-sl="cPrev" min="-5" max="10" step="0.5" value="${cPrev}" style="width:100%;">
            </div>
            <div>
              <label style="font-size:0.8rem;font-weight:700;display:flex;justify-content:space-between;"><span>新输入 g(z)</span><strong>${gZ.toFixed(1)}</strong></label>
              <input type="range" data-sl="gZ" min="-5" max="10" step="0.5" value="${gZ}" style="width:100%;">
            </div>
            <div>
              <label style="font-size:0.8rem;font-weight:700;display:flex;justify-content:space-between;color:var(--teal);"><span>输入门 f(z_i)</span><strong>${fIn.toFixed(2)}</strong></label>
              <input type="range" data-sl="fIn" min="0" max="1" step="0.05" value="${fIn}" style="width:100%;">
            </div>
            <div>
              <label style="font-size:0.8rem;font-weight:700;display:flex;justify-content:space-between;color:var(--amber);"><span>遗忘门 f(z_f)</span><strong>${fFor.toFixed(2)}</strong></label>
              <input type="range" data-sl="fFor" min="0" max="1" step="0.05" value="${fFor}" style="width:100%;">
            </div>
            <div>
              <label style="font-size:0.8rem;font-weight:700;display:flex;justify-content:space-between;color:var(--purple);"><span>输出门 f(z_o)</span><strong>${fOut.toFixed(2)}</strong></label>
              <input type="range" data-sl="fOut" min="0" max="1" step="0.05" value="${fOut}" style="width:100%;">
            </div>
          </div>
        `;
      } else {
        controlsHtml = `
          <div class="pill-group" style="margin-bottom:10px;">
            ${slideSteps.map((s, idx) => `
              <button class="pill-btn ${slideStep === idx ? "active" : ""}" data-sstep="${idx}">
                t=${s.t}: (${s.x.join(",")}) → c=${s.cNew}, y=${s.y}
              </button>
            `).join("")}
          </div>
        `;
      }

      root.innerHTML = `
        ${topTabs}
        ${controlsHtml}
        ${svgCell}
        <div style="background:var(--bg-subtle);padding:12px 14px;border-radius:10px;border:1px solid var(--border);">
          ${noteHtml}
        </div>
      `;

      root.querySelectorAll("[data-m]").forEach((b) => b.addEventListener("click", () => { mode = b.dataset.m; render(); }));
      root.querySelectorAll("[data-sstep]").forEach((b) => b.addEventListener("click", () => { slideStep = Number(b.dataset.sstep); render(); }));
      root.querySelectorAll("[data-sl]").forEach((inp) => {
        inp.addEventListener("input", () => {
          const k = inp.dataset.sl;
          const v = Number(inp.value);
          if (k === "cPrev") cPrev = v;
          if (k === "gZ") gZ = v;
          if (k === "fIn") fIn = v;
          if (k === "fFor") fFor = v;
          if (k === "fOut") fOut = v;
          render();
        });
      });
    }

    render();
  }

  /* ========================================================================
     CHAP 4 - LAB 3: CTC Acoustic Frame Collapsing Decoder
     ======================================================================== */
  function initCtcLab() {
    const root = document.getElementById("lab-ctc-decoder");
    if (!root) return;

    const cycle = ["好", "棒", "φ"];
    let frames = ["好", "φ", "φ", "棒", "φ", "棒", "φ", "φ"];

    const presets = [
      { label: "课件 P49 左：好棒", arr: ["好", "φ", "φ", "棒", "φ", "φ", "φ", "φ"] },
      { label: "课件 P49 右：好棒棒（φ 隔开叠词）", arr: ["好", "φ", "φ", "棒", "φ", "棒", "φ", "φ"] },
      { label: "无 φ 弊端：好好棒棒棒棒棒棒", arr: ["好", "好", "棒", "棒", "棒", "棒", "棒", "棒"] }
    ];

    function render() {
      // Step 1: merge consecutive identical symbols
      const merged = [];
      for (let i = 0; i < frames.length; i++) {
        if (i === 0 || frames[i] !== frames[i - 1]) merged.push(frames[i]);
      }
      // Step 2: remove phi
      const finalChars = merged.filter((c) => c !== "φ");
      const finalStr = finalChars.length ? finalChars.join("") : "（空输出）";

      root.innerHTML = `
        <div class="pill-group" style="margin-bottom:12px;">
          ${presets.map((p, i) => `<button class="pill-btn" data-pre="${i}">${p.label}</button>`).join("")}
        </div>
        <div style="font-size:0.84rem;color:var(--text-secondary);margin-bottom:8px;">
          <strong>点击任意语音帧切换符号（好 → 棒 → φ）：</strong>
        </div>
        <div style="display:grid;grid-template-columns:repeat(8,1fr);gap:8px;margin-bottom:14px;">
          ${frames.map((ch, idx) => {
            const isPhi = ch === "φ";
            return `
              <button data-fidx="${idx}" style="padding:10px 4px;border-radius:10px;border:2px solid ${isPhi ? "var(--border-strong)" : "var(--primary)"};background:${isPhi ? "var(--bg-subtle)" : "var(--primary-soft)"};color:${isPhi ? "var(--text-muted)" : "var(--primary)"};font-weight:800;font-size:1.05rem;cursor:pointer;font-family:inherit;">
                ${ch}
                <div style="font-size:0.68rem;font-weight:500;opacity:0.75;">帧${idx + 1}</div>
              </button>
            `;
          }).join("")}
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px;background:var(--bg-subtle);padding:12px 14px;border-radius:10px;border:1px solid var(--border);">
          <div>
            <div style="font-size:0.76rem;color:var(--text-muted);">步骤 ① 合并相邻重复符号</div>
            <div style="font-family:var(--font-mono);font-size:1rem;font-weight:700;margin-top:4px;color:var(--text);">${merged.join(" ")}</div>
          </div>
          <div>
            <div style="font-size:0.76rem;color:var(--text-muted);">步骤 ② 删去所有空符号 φ</div>
            <div style="font-size:1.15rem;font-weight:800;margin-top:4px;color:var(--teal);">「${finalStr}」</div>
          </div>
        </div>
      `;

      root.querySelectorAll("[data-pre]").forEach((b) => {
        b.addEventListener("click", () => {
          frames = presets[Number(b.dataset.pre)].arr.slice();
          render();
        });
      });
      root.querySelectorAll("[data-fidx]").forEach((b) => {
        b.addEventListener("click", () => {
          const i = Number(b.dataset.fidx);
          frames[i] = cycle[(cycle.indexOf(frames[i]) + 1) % cycle.length];
          render();
        });
      });
    }

    render();
  }

  /* ========================================================================
     CHAP 6 - LAB 1: Contextualized Word Embedding Polysemy Explorer
     ======================================================================== */
  function initPolysemyLab() {
    const root = document.getElementById("lab-polysemy-embedding");
    if (!root) return;

    const cases = [
      {
        id: "money1",
        label: "句 1：money to the bank",
        sent: "Have you paid that money to the <strong>bank</strong> yet ?",
        sense: "金融机构（银行）",
        color: "#2563eb",
        pos: [170, 75],
        sim: { money: 0.94, river: 0.16, storage: 0.62 },
        note: "搭配 paid / money，模型把 bank 向量拉向“金融、存款、货币”语义区。"
      },
      {
        id: "money2",
        label: "句 2：deposit money in the bank",
        sent: "It is safest to deposit your money in the <strong>bank</strong> .",
        sense: "金融机构（银行）",
        color: "#1d4ed8",
        pos: [195, 92],
        sim: { money: 0.96, river: 0.14, storage: 0.65 },
        note: "与句 1 虽措辞不同但语境高度一致，两者的 bank 动态向量紧密聚类在一起！"
      },
      {
        id: "river",
        label: "句 3：on the river bank",
        sent: "The victim was found lying dead on the river <strong>bank</strong> .",
        sense: "地理地形（河岸）",
        color: "#ea580c",
        pos: [570, 155],
        sim: { money: 0.15, river: 0.95, storage: 0.19 },
        note: "一看到前面的 river，上下文词嵌入立刻把 bank 推到完全相反的“水域/河岸”象限！"
      },
      {
        id: "blood",
        label: "句 4：own blood bank",
        sent: "The hospital has its own blood <strong>bank</strong> .",
        sense: "第三种语义？（医疗储存库）",
        color: "#0d9488",
        pos: [295, 118],
        sim: { money: 0.68, river: 0.21, storage: 0.91 },
        note: "课件 P10 经典追问：blood bank 既不是河岸，也不完全等同商业银行，而是偏向“安全储存库”的衍生义——向量自然落在金融 bank 附近但独立成簇！"
      }
    ];

    let activeIdx = 0;

    function render() {
      const cur = cases[activeIdx];
      const dots = cases.map((c, idx) => {
        const isAct = idx === activeIdx;
        return `
          <g style="cursor:pointer" data-cidx="${idx}">
            <circle cx="${c.pos[0]}" cy="${c.pos[1]}" r="${isAct ? 14 : 9}" fill="${c.color}" fill-opacity="${isAct ? 1 : 0.45}" stroke="${isAct ? "#ffffff" : c.color}" stroke-width="${isAct ? 3 : 1.5}"/>
            <text x="${c.pos[0]}" y="${c.pos[1] - 18}" text-anchor="middle" font-size="11" font-weight="${isAct ? 800 : 600}" fill="${isAct ? c.color : "var(--text-muted)"}">句${idx + 1}: bank</text>
          </g>
        `;
      }).join("");

      const simRow = (name, val, col) => `
        <div style="display:grid;grid-template-columns:130px 1fr 48px;align-items:center;gap:10px;margin-bottom:6px;font-size:0.84rem;">
          <span>${name}</span>
          <div style="height:10px;background:var(--bg-elevated);border:1px solid var(--border);border-radius:999px;overflow:hidden;">
            <div style="width:${(val * 100).toFixed(0)}%;height:100%;background:${col};border-radius:999px;transition:width 0.25s;"></div>
          </div>
          <strong style="text-align:right;font-family:var(--font-mono);color:${col};">${val.toFixed(2)}</strong>
        </div>
      `;

      root.innerHTML = `
        <div class="pill-group" style="margin-bottom:12px;">
          ${cases.map((c, idx) => `<button class="pill-btn ${idx === activeIdx ? "active" : ""}" data-cidx="${idx}">${c.label}</button>`).join("")}
        </div>
        <div style="background:var(--bg-subtle);padding:10px 14px;border-radius:8px;border:1px solid var(--border);margin-bottom:12px;font-size:0.95rem;">
          输入句子：<code>${cur.sent}</code>
          <span style="float:right;font-size:0.82rem;font-weight:700;color:${cur.color};">识别词义：${cur.sense}</span>
        </div>
        <div class="figure-stage svg-stage" style="margin-bottom:12px;">
          <svg viewBox="0 0 720 210" width="100%" style="max-width:700px;height:auto;font-family:var(--font-sans);">
            <!-- Semantic zones -->
            <ellipse cx="195" cy="88" rx="95" ry="52" fill="#eff6ff" stroke="#bfdbfe" stroke-dasharray="4,3"/>
            <text x="195" y="156" text-anchor="middle" font-size="11" font-weight="700" fill="#2563eb">金融 / 储存语义簇</text>

            <ellipse cx="565" cy="148" rx="95" ry="44" fill="#fff7ed" stroke="#fed7aa" stroke-dasharray="4,3"/>
            <text x="565" y="96" text-anchor="middle" font-size="11" font-weight="700" fill="#ea580c">地理 / 河岸语义簇</text>

            <!-- Static Word2Vec collapsed point -->
            <circle cx="385" cy="140" r="8" fill="#94a3b8" stroke="#475569" stroke-width="2"/>
            <text x="385" y="164" text-anchor="middle" font-size="10.5" font-weight="700" fill="#64748b">静态 Word2Vec 的 bank</text>
            <text x="385" y="179" text-anchor="middle" font-size="9.5" fill="#94a3b8">（4 句话永远卡在同一点！）</text>

            ${dots}
          </svg>
        </div>
        <div style="background:var(--bg-subtle);padding:12px 15px;border-radius:10px;border:1px solid var(--border);">
          <div style="font-size:0.84rem;font-weight:700;margin-bottom:8px;">当前动态向量与三大概念原型的余弦相似度：</div>
          ${simRow("💰 金融/货币概念", cur.sim.money, "#2563eb")}
          ${simRow("🏥 储备/仓库概念", cur.sim.storage, "#0d9488")}
          ${simRow("🌊 河流/岸边概念", cur.sim.river, "#ea580c")}
          <div style="margin-top:8px;font-size:0.84rem;color:var(--text-secondary);">💡 ${cur.note}</div>
        </div>
      `;

      root.querySelectorAll("[data-cidx]").forEach((el) => {
        el.addEventListener("click", () => {
          activeIdx = Number(el.dataset.cidx);
          render();
        });
      });
    }

    render();
  }

  /* ========================================================================
     CHAP 6 - LAB 2: BERT 4 Downstream Cases Explorer (P23-P28)
     ======================================================================== */
  function initBertTasksLab() {
    const root = document.getElementById("lab-bert-tasks");
    if (!root) return;

    const tasks = {
      c1: {
        name: "Case 1：单句分类",
        eg: "情感分析 / 文档分类（P23）",
        input: ["[CLS]", "这", "部", "电", "影", "很", "棒"],
        activeOut: [0],
        head: "Linear Classifier（从零训练）→ 输出情感类别（正向 / 负向）",
        tune: "BERT 主体：Fine-tune 微调 | 顶部线性分类器：Trained from scratch",
        detail: "只取最开头 [CLS] 位置汇聚了整句语义的输出向量送进线性分类器，其余 token 输出直接忽略。"
      },
      c2: {
        name: "Case 2：序列标注",
        eg: "Slot Filling 槽位填充（P24）",
        input: ["[CLS]", "arrive", "Guangzhou", "on", "11.2"],
        activeOut: [1, 2, 3, 4],
        head: "每个词位置各自接共享 Linear Cls → 输出对应槽位标签（other / dest / other / time）",
        tune: "BERT 主体：Fine-tune 微调 | 逐词线性分类器：Trained from scratch",
        detail: "不再只看 [CLS]，而是把句子中每个实词 w₁, w₂, w₃, w₄ 对应的上下文输出向量分别送入线性分类器打标签。"
      },
      c3: {
        name: "Case 3：句对分类",
        eg: "自然语言推理 NLI（P25）",
        input: ["[CLS]", "前提：他在打球", "[SEP]", "假设：他在运动"],
        activeOut: [0],
        head: "Linear Classifier（从零训练）→ 三分类（蕴含 T / 矛盾 F / 中立 Unknown）",
        tune: "BERT 主体：Fine-tune 微调 | 顶部三分类头：Trained from scratch",
        detail: "用 [SEP] 把前提和假设两句话拼在同一序列中，经 BERT 深度双向交互后，仍只取 [CLS] 输出做整对句子的关系判断！"
      },
      c4: {
        name: "Case 4：抽取式问答",
        eg: "SQuAD 阅读理解 QA（P26–P28）",
        input: ["[CLS]", "q₁", "q₂", "[SEP]", "d₁", "d₂", "d₃"],
        activeOut: [4, 5, 6],
        head: "仅从零学 2 个向量（橙色起点向量 v_s、蓝色终点向量 v_e），分别与 d₁,d₂,d₃ 做点积 + Softmax → argmax 得 (s=2, e=3) → 答案 d₂d₃",
        tune: "BERT 主体：Fine-tune 微调 | 仅 2 个起止指针向量：Learned from scratch",
        detail: "最小架构改变原则的巅峰之作！无需复杂解码器，只用两个向量分别扫描文档每个词，就能精准框出连续答案片段。"
      }
    };

    let curKey = "c1";

    function render() {
      const t = tasks[curKey];
      const cols = t.input.length;
      root.innerHTML = `
        <div class="pill-group" style="margin-bottom:12px;">
          ${Object.keys(tasks).map((k) => `<button class="pill-btn ${k === curKey ? "active" : ""}" data-tk="${k}">${tasks[k].name}</button>`).join("")}
        </div>
        <div style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:12px;padding:14px;margin-bottom:12px;">
          <div style="font-size:0.88rem;font-weight:800;color:var(--primary);margin-bottom:10px;">
            典型任务：${t.eg}
          </div>
          <!-- Output Head Row -->
          <div style="display:grid;grid-template-columns:repeat(${cols},1fr);gap:6px;margin-bottom:8px;">
            ${t.input.map((tok, i) => {
              const used = t.activeOut.includes(i);
              return `
                <div style="text-align:center;padding:6px 4px;border-radius:8px;font-size:0.74rem;font-weight:700;border:1.5px solid ${used ? "var(--teal)" : "transparent"};background:${used ? "var(--teal-soft)" : "transparent"};color:${used ? "var(--teal)" : "var(--text-muted)"};">
                  ${used ? (curKey === "c4" ? "· v_s / v_e ↑" : "Linear Cls ↑") : "·"}
                </div>
              `;
            }).join("")}
          </div>
          <!-- BERT Body -->
          <div style="text-align:center;padding:12px;border-radius:10px;background:var(--amber-soft);border:2px solid var(--amber);font-weight:800;color:var(--amber);margin-bottom:8px;">
            BERT（Transformer Encoder 主体 · Fine-tune 微调）
          </div>
          <!-- Input Token Row -->
          <div style="display:grid;grid-template-columns:repeat(${cols},1fr);gap:6px;">
            ${t.input.map((tok) => {
              const isSpec = tok === "[CLS]" || tok === "[SEP]";
              return `
                <div style="text-align:center;padding:6px 4px;border-radius:8px;font-size:0.8rem;font-weight:700;background:${isSpec ? "var(--rose-soft)" : "var(--bg-subtle)"};border:1px solid ${isSpec ? "var(--rose-border)" : "var(--border)"};color:${isSpec ? "var(--rose)" : "var(--text)"};">
                  ${tok}
                </div>
              `;
            }).join("")}
          </div>
        </div>
        <div style="background:var(--bg-subtle);padding:12px 14px;border-radius:10px;border:1px solid var(--border);font-size:0.86rem;line-height:1.65;">
          <div><strong>🎯 输出头机制：</strong>${t.head}</div>
          <div><strong>🔧 参数更新划分：</strong><span style="color:var(--primary);">${t.tune}</span></div>
          <div style="color:var(--text-secondary);margin-top:4px;">💡 ${t.detail}</div>
        </div>
      `;

      root.querySelectorAll("[data-tk]").forEach((b) => b.addEventListener("click", () => { curKey = b.dataset.tk; render(); }));
    }

    render();
  }

  /* ========================================================================
     CHAP 6 - LAB 3: ELMo vs BERT (MLM) vs GPT (CLM) Masking Comparator
     ======================================================================== */
  function initElmoBertGptLab() {
    const root = document.getElementById("lab-elmo-bert-gpt");
    if (!root) return;

    const tokens = ["表格", "总结了", "LSTM", "和", "RNN"];
    let model = "bert"; // "elmo" | "bert" | "gpt"
    let focus = 2; // LSTM

    const meta = {
      elmo: {
        title: "ELMo（双向 RNN 浅层拼接 · 94M）",
        objective: "正向预测下一个词 + 反向预测上一个词，顶层拼接 [h_fwd ; h_bwd]，再学层权重 α₁h₁+α₂h₂",
        note: "虽然能同时利用左右两边，但正向 RNN 只能看左边、反向 RNN 只能看右边，两路在中间层老死不相往来！"
      },
      bert: {
        title: "BERT（Transformer Encoder · MLM · 340M）",
        objective: "将当前词替换为 [MASK]，同时聚合左右全部上下文进行深度双向完形填空",
        note: "每一层 Self-Attention 都能同时看到整句话的左边与右边，语义理解深度最强，但不适合自回归逐字生成！"
      },
      gpt: {
        title: "GPT（Transformer Decoder · 单向自回归）",
        objective: "Masked Self-Attention 严禁看右侧未来词，仅凭左侧历史预测下一个词",
        note: "右侧所有词被填成 -∞ 屏蔽！虽然单向理解不如 BERT，但与推理生成完全一致，规模放大后涌现出惊人通用智能！"
      }
    };

    function render() {
      const m = meta[model];
      const cells = tokens.map((tok, i) => {
        const isTarget = i === focus;
        let status = "";
        let bg = "var(--bg-elevated)";
        let border = "var(--border)";
        let col = "var(--text)";

        if (model === "bert") {
          if (isTarget) {
            status = "[MASK] 预测目标";
            bg = "var(--rose-soft)";
            border = "var(--rose)";
            col = "var(--rose)";
          } else {
            status = "✓ 双向全可见";
            bg = "var(--teal-soft)";
            border = "var(--teal)";
            col = "var(--teal)";
          }
        } else if (model === "gpt") {
          if (isTarget) {
            status = "当前 Query (预测下词)";
            bg = "var(--purple-soft)";
            border = "var(--purple)";
            col = "var(--purple)";
          } else if (i < focus) {
            status = "✓ 左侧可见";
            bg = "var(--primary-soft)";
            border = "var(--primary)";
            col = "var(--primary)";
          } else {
            status = "🚫 掩码屏蔽 (-∞)";
            bg = "var(--rose-soft)";
            border = "var(--rose-border)";
            col = "var(--rose)";
          }
        } else {
          if (isTarget) {
            status = "拼接 [→ ; ←]";
            bg = "var(--amber-soft)";
            border = "var(--amber)";
            col = "var(--amber)";
          } else if (i < focus) {
            status = "→ 正向 RNN 可见";
            bg = "var(--primary-soft)";
            border = "var(--primary)";
            col = "var(--primary)";
          } else {
            status = "← 反向 RNN 可见";
            bg = "var(--amber-soft)";
            border = "var(--amber)";
            col = "var(--amber)";
          }
        }

        return `
          <button data-f="${i}" style="padding:10px 6px;border-radius:10px;border:2px solid ${border};background:${bg};color:${col};cursor:pointer;font-family:inherit;text-align:center;">
            <div style="font-size:1rem;font-weight:800;">${model === "bert" && isTarget ? "[MASK]" : tok}</div>
            <div style="font-size:0.72rem;margin-top:4px;font-weight:700;">${status}</div>
          </button>
        `;
      }).join("");

      root.innerHTML = `
        <div class="pill-group" style="margin-bottom:10px;">
          <button class="pill-btn ${model === "elmo" ? "active" : ""}" data-mod="elmo">🟠 ELMo (Bi-LSTM)</button>
          <button class="pill-btn ${model === "bert" ? "active" : ""}" data-mod="bert">🟢 BERT (Encoder · MLM)</button>
          <button class="pill-btn ${model === "gpt" ? "active" : ""}" data-mod="gpt">🟣 GPT (Decoder · 单向)</button>
        </div>
        <div style="font-size:0.84rem;color:var(--text-secondary);margin-bottom:8px;">
          <strong>点击任意词语作为当前关注位置：</strong>（原词为 <code>${tokens[focus]}</code>）
        </div>
        <div style="display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-bottom:12px;">
          ${cells}
        </div>
        <div style="background:var(--bg-subtle);padding:12px 14px;border-radius:10px;border:1px solid var(--border);font-size:0.86rem;line-height:1.65;">
          <div><strong>当前模型：</strong>${m.title}</div>
          <div><strong>预训练目标：</strong><span style="color:var(--primary);">${m.objective}</span></div>
          <div style="color:var(--text-secondary);margin-top:4px;">💡 ${m.note}</div>
        </div>
      `;

      root.querySelectorAll("[data-mod]").forEach((b) => b.addEventListener("click", () => { model = b.dataset.mod; render(); }));
      root.querySelectorAll("[data-f]").forEach((b) => b.addEventListener("click", () => { focus = Number(b.dataset.f); render(); }));
    }

    render();
  }

  /* ========================================================================
     CHAP 7 - LAB 1: PEFT 3-Paradigm Comparator & LoRA Rank Calculator
     ======================================================================== */
  function initPeftLoraLab() {
    const root = document.getElementById("lab-peft-lora");
    if (!root) return;

    let tab = "lora"; // "compare" | "lora"
    let peftKey = "lora";
    let dim = 4096;
    let rank = 8;
    let layers = 32;
    let matsPerLayer = 4; // Wq, Wk, Wv, Wo

    const methods = {
      lora: {
        name: "LoRA (重参数化)",
        family: "Reparameterization PEFT",
        pct: "0.1% – 5%",
        latency: "✅ 零额外推理延迟（W = W₀ + αBA 合并）",
        seqCost: "✅ 不占用序列长度",
        where: "旁路并联在注意力 Wq, Wk, Wv（及 Wo）权重矩阵上",
        pros: "大小模型均效果优异，不改架构、零延迟、显存极省，工业界绝对首选。",
        cons: "需调节秩 r 与缩放因子 α；多租户动态切换时若不合并会有微小旁路计算。"
      },
      adapter: {
        name: "Adapter Tuning (加法式)",
        family: "Additive PEFT",
        pct: "~3.6%",
        latency: "❌ 增加推理延迟（网络变深，串行多算两层 FFN）",
        seqCost: "✅ 不占用序列长度",
        where: "串行插入 Transformer 每层的 Attention / FFN 之后",
        pros: "模块化强、多任务只需存 3.6% 参数即可逼近全量微调。",
        cons: "推理阶段无法与原权重合并，带来额外延迟。"
      },
      prefix: {
        name: "Prefix Tuning (加法式)",
        family: "Additive PEFT",
        pct: "~0.1%",
        latency: "⚠️ 占用有效上下文长度（每层拼 P 个虚拟向量）",
        seqCost: "❌ 占用 P 个 token 长度",
        where: "Transformer 每一层（L 层）输入前均拼接专属前缀 [L, P, H]",
        pros: "表达能力强，特别擅长复杂文本生成任务；训练用 MLP 稳梯度、推理丢弃 MLP。",
        cons: "优化对初始化与前缀长度敏感，且挤占输入序列窗口。"
      },
      prompt: {
        name: "Prompt Tuning (加法式)",
        family: "Additive PEFT",
        pct: "~0.01%",
        latency: "⚠️ 占用序列长度（但仅输入层拼一次）",
        seqCost: "❌ 占用 P 个 token 长度",
        where: "仅在最底层 Input Embedding 前全局拼接一次 [P, H]",
        pros: "参数量极致微小且训练稳定，中低数据量简单分类任务性价比极高。",
        cons: "表达能力受限，在中小模型或超大数据复杂任务上弱于 LoRA。"
      },
      ptuning: {
        name: "P-Tuning / V2 (加法式)",
        family: "Additive PEFT",
        pct: "0.1% – 3%",
        latency: "⚠️ 推理时保留编码后的连续提示向量",
        seqCost: "❌ 占用虚拟提示长度",
        where: "通过 BiLSTM + MLP 提示编码器生成连续提示（V2 扩至所有层）",
        pros: "完美解决 Prompt Tuning 随机初始化易陷局部最优（Discreteness）与词间独立（Association）问题。",
        cons: "训练期需维护额外编码器结构。"
      },
      bitfit: {
        name: "BitFit (选择式)",
        family: "Selective PEFT",
        pct: "0.04% – 0.1%",
        latency: "✅ 零额外推理延迟",
        seqCost: "✅ 不占用序列长度",
        where: "冻结全部权重矩阵，仅解冻微调原网络所有偏置项 bias",
        pros: "实现最简单，不加任何新模块，零延迟。",
        cons: "表达上限较低，大数据量或生成类复杂任务表现明显落后。"
      }
    };

    function fmtNum(n) {
      if (n >= 1e9) return (n / 1e9).toFixed(2) + " B (十亿)";
      if (n >= 1e6) return (n / 1e6).toFixed(2) + " M (百万)";
      if (n >= 1e3) return (n / 1e3).toFixed(1) + " K";
      return String(n);
    }

    function render() {
      const topTabs = `
        <div class="pill-group" style="margin-bottom:12px;">
          <button class="pill-btn ${tab === "lora" ? "active" : ""}" data-ptab="lora">🧮 LoRA 低秩参数节省计算器（ΔW = αBA）</button>
          <button class="pill-btn ${tab === "compare" ? "active" : ""}" data-ptab="compare">🗺️ PEFT 三大流派方法详情对比</button>
        </div>
      `;

      if (tab === "lora") {
        const fullSingle = dim * dim;
        const loraSingle = rank * (dim + dim);
        const totalMats = layers * matsPerLayer;
        const fullTotal = fullSingle * totalMats;
        const loraTotal = loraSingle * totalMats;
        const pct = (loraSingle / fullSingle) * 100;
        const speedup = fullSingle / loraSingle;
        const fullMB = (fullTotal * 2) / (1024 * 1024); // FP16
        const loraMB = (loraTotal * 2) / (1024 * 1024);
        const rWidth = Math.max(8, Math.min(64, Math.round((rank / 128) * 64)));

        root.innerHTML = `
          ${topTabs}
          <div class="pill-group" style="margin-bottom:10px;">
            <button class="pill-btn ${dim === 768 && layers === 12 ? "active" : ""}" data-mpre="bert">BERT-Base (d=768, 12层)</button>
            <button class="pill-btn ${dim === 4096 && layers === 32 ? "active" : ""}" data-mpre="llama7">LLaMA-7B (d=4096, 32层)</button>
            <button class="pill-btn ${dim === 12288 && layers === 96 ? "active" : ""}" data-mpre="gpt3">GPT-3 175B (d=12288, 96层)</button>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;background:var(--bg-subtle);padding:12px 14px;border-radius:10px;border:1px solid var(--border);margin-bottom:14px;">
            <div>
              <label style="font-size:0.82rem;font-weight:700;display:flex;justify-content:space-between;"><span>矩阵维度 d</span><strong style="color:var(--primary);">${dim} × ${dim}</strong></label>
              <input type="range" id="lora-d" min="512" max="12288" step="256" value="${dim}" style="width:100%;">
            </div>
            <div>
              <label style="font-size:0.82rem;font-weight:700;display:flex;justify-content:space-between;"><span>低秩秩数 r</span><strong style="color:var(--teal);">r = ${rank}</strong></label>
              <input type="range" id="lora-r" min="1" max="128" step="1" value="${rank}" style="width:100%;">
            </div>
            <div>
              <label style="font-size:0.82rem;font-weight:700;display:flex;justify-content:space-between;"><span>Transformer 层数</span><strong>${layers} 层 × ${matsPerLayer} 矩阵</strong></label>
              <input type="range" id="lora-l" min="6" max="96" step="2" value="${layers}" style="width:100%;">
            </div>
          </div>

          <div class="figure-stage svg-stage" style="margin-bottom:12px;">
            <svg viewBox="0 0 740 165" width="100%" style="max-width:720px;height:auto;font-family:var(--font-sans);">
              <!-- Full W0 -->
              <rect x="40" y="24" width="112" height="112" rx="8" fill="#dbeafe" stroke="#2563eb" stroke-width="2"/>
              <text x="96" y="75" text-anchor="middle" font-size="13" font-weight="800" fill="#1e3a8a">冻结主权重 W₀</text>
              <text x="96" y="96" text-anchor="middle" font-size="11" fill="#1d4ed8">${dim} × ${dim}</text>

              <text x="192" y="88" text-anchor="middle" font-size="24" font-weight="900" fill="var(--text)">+</text>

              <!-- Matrix B: d x r -->
              <rect x="${260 - rWidth / 2}" y="24" width="${rWidth}" height="112" rx="5" fill="#fed7aa" stroke="#ea580c" stroke-width="2"/>
              <text x="260" y="152" text-anchor="middle" font-size="11" font-weight="800" fill="#c2410c">B (${dim}×${rank}) 零初始化</text>

              <text x="330" y="86" text-anchor="middle" font-size="18" font-weight="800" fill="var(--text)">×</text>

              <!-- Matrix A: r x d -->
              <rect x="366" y="${80 - rWidth / 2}" width="112" height="${rWidth}" rx="5" fill="#ccfbf1" stroke="#0d9488" stroke-width="2"/>
              <text x="422" y="152" text-anchor="middle" font-size="11" font-weight="800" fill="#0f766e">A (${rank}×${dim}) 随机初始化</text>

              <!-- Summary box -->
              <rect x="510" y="20" width="210" height="122" rx="10" fill="var(--bg-elevated)" stroke="var(--teal-border)" stroke-width="1.6"/>
              <text x="615" y="45" text-anchor="middle" font-size="11.5" font-weight="800" fill="var(--teal)">单矩阵参数骤降</text>
              <text x="615" y="78" text-anchor="middle" font-size="22" font-weight="900" fill="var(--primary)">${pct.toFixed(2)}%</text>
              <text x="615" y="102" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text-secondary)">参数量直降 ${speedup.toFixed(1)} 倍！</text>
              <text x="615" y="124" text-anchor="middle" font-size="10.5" fill="var(--amber)">推理前合并 → 0 额外延迟</text>
            </svg>
          </div>

          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:10px;">
            <div style="background:var(--bg-subtle);border:1px solid var(--border);border-radius:10px;padding:10px 12px;">
              <div style="font-size:0.76rem;color:var(--text-muted);">全量微调总参数（${totalMats} 矩阵）</div>
              <div style="font-size:1.05rem;font-weight:800;color:var(--text);margin-top:3px;">${fmtNum(fullTotal)}</div>
              <div style="font-size:0.74rem;color:var(--text-muted);">FP16 权重存储：${fullMB.toFixed(0)} MB</div>
            </div>
            <div style="background:var(--teal-soft);border:1px solid var(--teal-border);border-radius:10px;padding:10px 12px;">
              <div style="font-size:0.76rem;color:var(--teal);">LoRA 可训练总参数</div>
              <div style="font-size:1.05rem;font-weight:800;color:var(--teal);margin-top:3px;">${fmtNum(loraTotal)}</div>
              <div style="font-size:0.74rem;color:var(--teal);">FP16 插件大小：仅 <strong>${loraMB.toFixed(1)} MB</strong></div>
            </div>
            <div style="background:var(--primary-soft);border:1px solid var(--primary-border);border-radius:10px;padding:10px 12px;">
              <div style="font-size:0.76rem;color:var(--primary);">100 个下游任务总磁盘占用</div>
              <div style="font-size:1.05rem;font-weight:800;color:var(--primary);margin-top:3px;">节省 ${((1 - (fullMB + 100 * loraMB) / (100 * fullMB)) * 100).toFixed(1)}%</div>
              <div style="font-size:0.74rem;color:var(--text-secondary);">1 底座 + 100 小插件即可部署</div>
            </div>
          </div>
        `;
      } else {
        const m = methods[peftKey];
        root.innerHTML = `
          ${topTabs}
          <div class="pill-group" style="margin-bottom:12px;">
            ${Object.keys(methods).map((k) => `<button class="pill-btn ${k === peftKey ? "active" : ""}" data-pk="${k}">${methods[k].name}</button>`).join("")}
          </div>
          <div style="background:var(--bg-elevated);border:1.5px solid var(--primary-border);border-radius:12px;padding:16px;">
            <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
              <strong style="font-size:1.05rem;color:var(--primary);">${m.name}</strong>
              <span class="tag-badge tag-exam">${m.family} · 参数占比 ${m.pct}</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;font-size:0.86rem;margin-bottom:10px;">
              <div style="background:var(--bg-subtle);padding:10px;border-radius:8px;"><strong>📍 挂载位置：</strong><br>${m.where}</div>
              <div style="background:var(--bg-subtle);padding:10px;border-radius:8px;"><strong>⏱️ 推理与长度开销：</strong><br>${m.latency}<br>${m.seqCost}</div>
            </div>
            <div style="font-size:0.86rem;line-height:1.65;">
              <div><strong style="color:var(--teal);">✅ 核心优点：</strong>${m.pros}</div>
              <div><strong style="color:var(--rose);">⚠️ 主要局限：</strong>${m.cons}</div>
            </div>
          </div>
        `;
      }

      root.querySelectorAll("[data-ptab]").forEach((b) => b.addEventListener("click", () => { tab = b.dataset.ptab; render(); }));
      root.querySelectorAll("[data-pk]").forEach((b) => b.addEventListener("click", () => { peftKey = b.dataset.pk; render(); }));
      root.querySelectorAll("[data-mpre]").forEach((b) => b.addEventListener("click", () => {
        const p = b.dataset.mpre;
        if (p === "bert") { dim = 768; layers = 12; }
        if (p === "llama7") { dim = 4096; layers = 32; }
        if (p === "gpt3") { dim = 12288; layers = 96; }
        render();
      }));
      const sd = root.querySelector("#lora-d");
      const sr = root.querySelector("#lora-r");
      const sl = root.querySelector("#lora-l");
      if (sd) sd.addEventListener("input", () => { dim = Number(sd.value); render(); });
      if (sr) sr.addEventListener("input", () => { rank = Number(sr.value); render(); });
      if (sl) sl.addEventListener("input", () => { layers = Number(sl.value); render(); });
    }

    render();
  }

  /* ========================================================================
     CHAP 7 - LAB 2: Fine-tuning vs Prompting / RAG / Multi-Agent Matcher
     ======================================================================== */
  function initFtVsPromptLab() {
    const root = document.getElementById("lab-ft-vs-prompt");
    if (!root) return;

    const state = {
      data: "zero",      // "zero" | "small" | "large"
      knowledge: "static", // "static" | "realtime"
      reasoning: "simple", // "simple" | "complex"
      deploy: "api"      // "api" | "multi_task_local"
    };

    function diagnose() {
      if (state.knowledge === "realtime") {
        return {
          title: "🏆 首选方案：通才 Prompt + RAG（检索增强生成）" + (state.reasoning === "complex" ? " + CoT / 工具调用" : ""),
          badge: "通才外挂知识库",
          color: "var(--teal)",
          why: "当业务需要频繁更新的新知识或企业私有文档时，微调权重既昂贵又容易过时且难以溯源。RAG 先检索最新文档片段再喂给 LLM，零重训即可保持知识实时鲜活！",
          tips: state.reasoning === "complex"
            ? "附加建议：由于涉及复杂逻辑/计算，建议叠加「CoT 分步思考 + Python 代码解释器工具」防止算术翻车！"
            : "附加建议：若检索文档格式固定且需极低响应延迟，可再考虑 LoRA 轻量微调输出格式。"
        };
      }
      if (state.data === "large" && state.deploy === "multi_task_local") {
        return {
          title: "🏆 首选方案：LoRA / QLoRA 参数高效微调（专才集群）",
          badge: "重参数化 PEFT",
          color: "var(--primary)",
          why: "你有充足的领域标注数据且需本地化低延迟服务多个专才任务！全量微调存 100 个模型太浪费，用 1 个共享底座 + LoRA 低秩插件（~0.1%–5% 参数）既能在单一任务上击败通才，又能在推理前合并权重实现零额外延迟！",
          tips: "避坑提醒：注意不要只冻结前面几层微调最后几层（课件 P18 指出效果较差）；显存极紧张时直接上 4-bit QLoRA！"
        };
      }
      if (state.reasoning === "complex" && state.data !== "large") {
        return {
          title: "🏆 首选方案：CoT + Self-Consistency / ToT / GoT + 多模型协作",
          badge: "通才思维组合拳",
          color: "var(--purple)",
          why: "标注数据少但逻辑推理难度极高！无需花钱微调，直接调用强通才大模型，打出「思维链 CoT + 多次采样投票 Self-Consistency + 思维树 ToT / 思维图 GoT」组合拳，必要时引入角色扮演团队或辩论裁判！",
          tips: "避坑提醒：多模型辩论一定要配「裁判模型」并限定最大轮次，防止陷入“为反对而反对”死循环（课件 P73）！"
        };
      }
      if (state.data === "small" && state.deploy === "api") {
        return {
          title: "🏆 首选方案：Few-shot In-Context Learning（ICL 范例提示）+ 清晰指令",
          badge: "通才零重训快启",
          color: "var(--amber)",
          why: "手头只有几条到几十条范例且希望快速上线新功能，直接把精选高质量示范例塞进 Prompt 即可让大模型举一反三（不改参数、无需写训练代码，课件 P11 & P46）！",
          tips: "避坑提醒：大模型（如 GPT-4 / PaLM-540B）真的会认真遵循你的范例规律，务必确保示范标签准确无误（课件 P48）！"
        };
      }
      return {
        title: "🏆 首选方案：轻量 PEFT（LoRA / Prompt Tuning）或 Zero-shot Prompt",
        badge: "灵活按需选择",
        color: "var(--primary)",
        why: state.data === "large"
          ? "拥有大量高质量标注数据时，用 LoRA 打造“专才”往往能用更小的模型、更低的单次调用成本在单一任务上超越超大通才！"
          : "无标注数据的简单常规任务，直接用清晰正向指令的 Zero-shot Prompt（少客套话、多用正向指令 do）即可秒级落地！",
        tips: "记住课件 P12 金句：做专才 = 训练模型适应任务；用通才 = 改变提问方式激发模型！"
      };
    }

    function render() {
      const rec = diagnose();
      const row = (label, key, opts) => `
        <div style="margin-bottom:10px;">
          <div style="font-size:0.83rem;font-weight:700;color:var(--text-secondary);margin-bottom:5px;">${label}</div>
          <div class="pill-group" style="margin:0;">
            ${opts.map((o) => `<button class="pill-btn ${state[key] === o.v ? "active" : ""}" data-k="${key}" data-v="${o.v}">${o.t}</button>`).join("")}
          </div>
        </div>
      `;

      root.innerHTML = `
        <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:10px;border:1px solid var(--border);margin-bottom:14px;">
          ${row("1. 下游标注数据量：", "data", [
            { v: "zero", t: "几乎无标注 (0 条)" },
            { v: "small", t: "极少范例 (3–20 条)" },
            { v: "large", t: "海量标注 (数千~数万条)" }
          ])}
          ${row("2. 知识时效与私有库需求：", "knowledge", [
            { v: "static", t: "常规语言/固定领域知识" },
            { v: "realtime", t: "需查最新资讯或企业私有文档" }
          ])}
          ${row("3. 任务逻辑与算术复杂度：", "reasoning", [
            { v: "simple", t: "分类 / 翻译 / 常规摘要" },
            { v: "complex", t: "多步数学 / 复杂规划 / 代码工程" }
          ])}
          ${row("4. 部署与成本诉求：", "deploy", [
            { v: "api", t: "快速验证 / 调用通用 API" },
            { v: "multi_task_local", t: "私有部署 / 多业务高并发低延迟" }
          ])}
        </div>

        <div style="background:var(--bg-elevated);border:2px solid ${rec.color};border-radius:12px;padding:16px;">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
            <strong style="font-size:1.02rem;color:${rec.color};">${rec.title}</strong>
            <span class="tag-badge tag-exam">${rec.badge}</span>
          </div>
          <p style="font-size:0.88rem;margin:0 0 8px;color:var(--text);">${rec.why}</p>
          <div style="font-size:0.84rem;color:var(--text-secondary);background:var(--bg-subtle);padding:9px 12px;border-radius:8px;">
            💡 ${rec.tips}
          </div>
        </div>
      `;

      root.querySelectorAll("[data-k]").forEach((b) => {
        b.addEventListener("click", () => {
          state[b.dataset.k] = b.dataset.v;
          render();
        });
      });
    }

    render();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initRnnUnrollLab();
    initLstmGatesLab();
    initCtcLab();
    initPolysemyLab();
    initBertTasksLab();
    initElmoBertGptLab();
    initPeftLoraLab();
    initFtVsPromptLab();
  });
})();
