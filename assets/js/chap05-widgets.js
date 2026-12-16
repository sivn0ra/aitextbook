/* ==========================================================================
   Chap 5 专属交互实验室
   1. Self-Attention & Multi-Head 实时权重演示（课件原句 leave Guangzhou on 11.2）
   2. Masked Self-Attention 因果掩码步进器（生成 “机器学习”）
   3. Beam Search vs Greedy 互动推演（还原课件 P56 精确数值二叉树）
   4. 高效注意力稀疏模式 + O(N²) vs O(N) 矩阵乘法计算器（P58-P80）
   ========================================================================== */

(function () {
  /* ---------- Lab 1: Self-Attention & Multi-Head ---------- */
  function initSelfAttentionLab() {
    const root = document.getElementById("lab-self-attention");
    if (!root) return;

    const tokens = [
      { word: "leave", tag: "a¹ (动作)" },
      { word: "Guangzhou", tag: "a² (出发地)" },
      { word: "on", tag: "a³ (介词)" },
      { word: "11.2", tag: "a⁴ (日期)" }
    ];

    const heads = {
      head1: {
        name: "头 1：语义主干（动作 ↔ 地点）",
        note: "这个头专门寻找“谁在做什么、在哪做”，所以 leave 和 Guangzhou 之间权重极高，帮助模型判定 Guangzhou 是“出发地”而不是“目的地”。",
        scores: [
          [1.6, 2.8, 0.3, 0.9],
          [2.9, 1.4, 0.2, 0.5],
          [0.5, 0.4, 1.0, 2.2],
          [1.2, 0.6, 1.8, 1.5]
        ]
      },
      head2: {
        name: "头 2：时间修饰（介词 ↔ 日期）",
        note: "这个头专门捕捉时间短语搭配，把 on、11.2 和动作 leave 紧紧绑在一起，避免模型只看局部词而漏掉“11月2日离开”的整体含义。",
        scores: [
          [1.1, 0.7, 1.4, 2.7],
          [0.9, 1.5, 0.4, 0.8],
          [1.3, 0.2, 1.2, 3.1],
          [2.4, 0.5, 2.7, 1.6]
        ]
      }
    };

    let activeHead = "head1";
    let activeQuery = 1; // 默认选中 Guangzhou

    function softmax(arr) {
      const m = Math.max(...arr);
      const exps = arr.map((x) => Math.exp(x - m));
      const sum = exps.reduce((a, b) => a + b, 0);
      return exps.map((e) => e / sum);
    }

    function render() {
      const h = heads[activeHead];
      const raw = h.scores[activeQuery];
      const weights = softmax(raw);

      // Token buttons
      const tokenBtns = tokens.map((t, i) => `
        <button class="pill-btn ${i === activeQuery ? "active" : ""}" data-q="${i}">
          ${t.word} <span style="opacity:0.75;font-size:0.76rem;">(${t.tag})</span>
        </button>
      `).join("");

      // SVG Arcs
      const xs = [110, 290, 470, 650];
      const qx = xs[activeQuery];
      const arcs = tokens.map((t, j) => {
        const kx = xs[j];
        const w = weights[j];
        const strokeW = (1.5 + w * 9).toFixed(1);
        const opacity = (0.22 + w * 0.78).toFixed(2);
        const midX = (qx + kx) / 2;
        const archY = j === activeQuery ? 38 : Math.max(18, 118 - Math.abs(kx - qx) * 0.22);
        const path = j === activeQuery
          ? `M ${qx - 18} 134 C ${qx - 40} 58, ${qx + 40} 58, ${qx + 18} 134`
          : `M ${qx} 134 Q ${midX} ${archY}, ${kx} 134`;
        return `
          <path d="${path}" fill="none" stroke="${j === activeQuery ? "#0d9488" : "#2563eb"}"
                stroke-width="${strokeW}" stroke-opacity="${opacity}" stroke-linecap="round"/>
          <rect x="${midX - 24}" y="${j === activeQuery ? 48 : archY + 8}" width="48" height="20" rx="6"
                fill="var(--bg-elevated)" stroke="var(--border)"/>
          <text x="${midX}" y="${j === activeQuery ? 62 : archY + 22}" text-anchor="middle"
                font-size="11" font-weight="700" fill="var(--primary)">${(w * 100).toFixed(0)}%</text>
        `;
      }).join("");

      const nodes = tokens.map((t, i) => {
        const isQ = i === activeQuery;
        return `
          <g style="cursor:pointer" data-svg-q="${i}">
            <rect x="${xs[i] - 66}" y="138" width="132" height="50" rx="10"
                  fill="${isQ ? "var(--primary)" : "var(--bg-elevated)"}"
                  stroke="${isQ ? "var(--primary)" : "var(--border-strong)"}" stroke-width="2"/>
            <text x="${xs[i]}" y="160" text-anchor="middle" font-size="14" font-weight="800"
                  fill="${isQ ? "#ffffff" : "var(--text)"}">${t.word}</text>
            <text x="${xs[i]}" y="178" text-anchor="middle" font-size="11"
                  fill="${isQ ? "#dbeafe" : "var(--text-muted)"}">${isQ ? `Query q${i + 1} (发问)` : `Key k${i + 1} / Value v${i + 1}`}</text>
          </g>
        `;
      }).join("");

      // Weight bars
      const bars = tokens.map((t, j) => {
        const pct = (weights[j] * 100).toFixed(1);
        return `
          <div style="display:grid;grid-template-columns:125px 62px 1fr 56px;align-items:center;gap:10px;margin-bottom:7px;font-size:0.86rem;">
            <div><strong>${t.word}</strong> <span style="color:var(--text-muted)">(k${j + 1})</span></div>
            <div style="font-family:var(--font-mono);font-size:0.8rem;color:var(--text-muted);">α=${raw[j].toFixed(1)}</div>
            <div style="background:var(--bg-subtle);border-radius:999px;height:12px;overflow:hidden;border:1px solid var(--border);">
              <div style="width:${pct}%;height:100%;background:linear-gradient(90deg,var(--primary),var(--teal));border-radius:999px;transition:width 0.25s;"></div>
            </div>
            <div style="font-weight:700;text-align:right;color:var(--primary);">${pct}%</div>
          </div>
        `;
      }).join("");

      const formulaStr = weights.map((w, j) => `${w.toFixed(2)}·v${j + 1}`).join(" + ");

      root.innerHTML = `
        <div class="pill-group" style="margin-bottom:10px;">
          <button class="pill-btn ${activeHead === "head1" ? "active" : ""}" data-head="head1">👁️ ${heads.head1.name}</button>
          <button class="pill-btn ${activeHead === "head2" ? "active" : ""}" data-head="head2">👁️ ${heads.head2.name}</button>
        </div>
        <div style="font-size:0.85rem;color:var(--text-secondary);margin-bottom:12px;">
          <strong>点选当前要计算的词（作为 Query）：</strong>
        </div>
        <div class="pill-group">${tokenBtns}</div>

        <div class="figure-stage svg-stage" style="margin-bottom:14px;">
          <svg viewBox="0 0 760 205" width="100%" style="max-width:740px;height:auto;font-family:var(--font-sans);">
            ${arcs}
            ${nodes}
          </svg>
        </div>

        <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:10px;border:1px solid var(--border);">
          <div style="font-size:0.85rem;font-weight:700;margin-bottom:10px;color:var(--text);">
            步骤分解：原始点积 α → Softmax 权重 α' → 加权输出 b${activeQuery + 1}
          </div>
          ${bars}
          <div style="margin-top:10px;padding-top:10px;border-top:1px dashed var(--border);font-size:0.86rem;font-family:var(--font-mono);">
            <strong>b${activeQuery + 1}</strong> = ${formulaStr}
          </div>
          <div style="margin-top:8px;font-size:0.84rem;color:var(--teal);">
            💡 <strong>当前头解读：</strong>${h.note}
          </div>
        </div>
      `;

      root.querySelectorAll("[data-head]").forEach((btn) => {
        btn.addEventListener("click", () => {
          activeHead = btn.dataset.head;
          render();
        });
      });
      root.querySelectorAll("[data-q], [data-svg-q]").forEach((el) => {
        el.addEventListener("click", () => {
          activeQuery = Number(el.dataset.q ?? el.dataset.svgQ);
          render();
        });
      });
    }

    render();
  }

  /* ---------- Lab 2: Masked Self-Attention ---------- */
  function initMaskedLab() {
    const root = document.getElementById("lab-masked-attention");
    if (!root) return;

    const seq = ["<BOS>", "机", "器", "学"];
    const nextPred = ["机", "器", "学", "习"];
    let masked = true;
    let currentStep = 1; // 0..3 -> 对应第 1..4 个位置

    function render() {
      let cells = `<tr><th style="text-align:center;">Query ↓ \\ Key →</th>`;
      seq.forEach((tok, j) => {
        cells += `<th style="text-align:center;">${tok}<br><span style="font-weight:400;font-size:0.75rem;color:var(--text-muted)">k${j + 1}</span></th>`;
      });
      cells += `<th style="text-align:center;">当前预测目标</th></tr>`;

      seq.forEach((tok, i) => {
        const isRowActive = i === currentStep;
        cells += `<tr style="${isRowActive ? "outline:2px solid var(--primary);background:var(--primary-soft);" : ""}">`;
        cells += `<td style="font-weight:700;text-align:center;white-space:nowrap;">t=${i + 1}: ${tok} (q${i + 1})</td>`;
        seq.forEach((_, j) => {
          const forbidden = masked && j > i;
          if (forbidden) {
            cells += `
              <td style="text-align:center;background:var(--rose-soft);color:var(--rose);font-weight:700;font-size:0.82rem;">
                🚫 -∞ → 0
              </td>`;
          } else {
            const highlight = isRowActive ? "background:var(--teal-soft);color:var(--teal);font-weight:800;" : "color:var(--text-secondary);";
            cells += `
              <td style="text-align:center;${highlight}font-size:0.84rem;">
                ✓ 可见 (α'${i + 1},${j + 1})
              </td>`;
          }
        });
        cells += `<td style="text-align:center;font-weight:700;color:var(--amber);">→ 预测「${nextPred[i]}」</td></tr>`;
      });

      const explain = masked
        ? `当前处于解码第 <strong>t=${currentStep + 1}</strong> 步（已输入 ${seq.slice(0, currentStep + 1).join(" → ")}，正要预测「${nextPred[currentStep]}」）：右侧未来位置被填上 <strong>-∞</strong>，经 Softmax 后权重严格为 <strong>0</strong>，杜绝“偷看标准答案”作弊！`
        : `这是 <strong>Encoder 的双向 Self-Attention</strong>：矩阵全亮，任意位置都能同时看到左边和右边全部上下文（但如果在 Decoder 里这么做，训练时直接偷看答案，推理时就会彻底崩盘）。`;

      root.innerHTML = `
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
          <div class="pill-group" style="margin:0;">
            <button class="pill-btn ${masked ? "active" : ""}" data-m="1">🔒 Decoder：Masked Self-Attention（因果下三角）</button>
            <button class="pill-btn ${!masked ? "active" : ""}" data-m="0">🔓 Encoder：完整 Self-Attention（双向可见）</button>
          </div>
        </div>
        <div class="pill-group">
          ${seq.map((s, idx) => `
            <button class="pill-btn ${currentStep === idx ? "active" : ""}" data-step="${idx}">
              第 ${idx + 1} 步（输入 ${s} → 预测「${nextPred[idx]}」）
            </button>
          `).join("")}
        </div>
        <div class="table-wrap" style="margin:10px 0;">
          <table>${cells}</table>
        </div>
        <div style="font-size:0.88rem;color:var(--text-secondary);background:var(--bg-subtle);padding:12px 14px;border-radius:8px;border-left:3px solid ${masked ? "var(--rose)" : "var(--teal)"};">
          ${explain}
        </div>
      `;

      root.querySelectorAll("[data-m]").forEach((b) => {
        b.addEventListener("click", () => {
          masked = b.dataset.m === "1";
          render();
        });
      });
      root.querySelectorAll("[data-step]").forEach((b) => {
        b.addEventListener("click", () => {
          currentStep = Number(b.dataset.step);
          render();
        });
      });
    }

    render();
  }

  /* ---------- Lab 3: Beam Search vs Greedy (Exact Slide P56 Tree) ---------- */
  function initBeamSearchLab() {
    const root = document.getElementById("lab-beam-search");
    if (!root) return;

    let algo = "beam2"; // greedy | beam2
    let step = 3; // 1, 2, 3

    const stepsData = {
      greedy: [
        {
          kept: ["A (0.600)"],
          dropped: ["B (0.400) ❌ 在第一步就因为略小被直接抛弃！"],
          note: "第 1 步（贪心 k=1）：比较 A(0.6) 和 B(0.4)，只留最大的 A，把 B 永久扔掉。"
        },
        {
          kept: ["A→B (0.6×0.6 = 0.360)"],
          dropped: ["A→A (0.6×0.4 = 0.240)"],
          note: "第 2 步：只能从 A 往下走，比较 A→A(0.4) 和 A→B(0.6)，选 A→B，累计概率 0.36。"
        },
        {
          kept: ["A→B→B (0.6×0.6×0.6 = 0.216) 🚩 贪心终点"],
          dropped: ["A→B→A (0.6×0.6×0.4 = 0.144)"],
          note: "第 3 步：最终停在红路径 A→B→B = 0.216，完全错过了绿路径 B→B→B = 0.324！"
        }
      ],
      beam2: [
        {
          kept: ["A (0.600)", "B (0.400) ✅ 虽暂时落后，但作为第 2 名被保留！"],
          dropped: ["无（词表 V=2，前 2 名全留）"],
          note: "第 1 步（束宽 k=2）：同时保留概率前 2 名的候选路径 A(0.6) 与 B(0.4)。"
        },
        {
          kept: ["B→B (0.4×0.9 = 0.360) 🔥 追平！", "A→B (0.6×0.6 = 0.360)"],
          dropped: ["A→A (0.240)", "B→A (0.040)"],
          note: "第 2 步：从 A 和 B 各自展开 2 条（共 4 条候选），保留总分前 2 名：B→B(0.36) 和 A→B(0.36)！"
        },
        {
          kept: ["B→B→B (0.4×0.9×0.9 = 0.324) 🏆 全局最优！", "A→B→B (0.6×0.6×0.6 = 0.216)"],
          dropped: ["A→B→A (0.144)", "B→B→A (0.036)"],
          note: "第 3 步：B→B→B 以 0.324 完胜贪心路径 0.216！Beam Search 用极小额外开销躲开了局部最优陷阱。"
        }
      ]
    };

    function render() {
      const info = stepsData[algo][step - 1];
      const showRed = step >= 1;
      const showGreen = algo === "beam2" && step >= 1;

      // Highlight paths on compact clean SVG tree reproducing Slide 56
      const s = step;
      const redStroke = "#e11d48";
      const greenStroke = "#16a34a";
      const mutedStroke = "#cbd5e1";

      root.innerHTML = `
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
          <div class="pill-group" style="margin:0;">
            <button class="pill-btn ${algo === "greedy" ? "active" : ""}" data-algo="greedy">🔴 Greedy Decoding（贪心 k=1）</button>
            <button class="pill-btn ${algo === "beam2" ? "active" : ""}" data-algo="beam2">🟢 Beam Search（束宽 k=2）</button>
          </div>
          <div class="pill-group" style="margin:0;">
            <button class="pill-btn ${step === 1 ? "active" : ""}" data-bstep="1">第 1 步</button>
            <button class="pill-btn ${step === 2 ? "active" : ""}" data-bstep="2">第 2 步</button>
            <button class="pill-btn ${step === 3 ? "active" : ""}" data-bstep="3">第 3 步</button>
          </div>
        </div>

        <div class="figure-stage svg-stage" style="margin-bottom:14px;">
          <svg viewBox="0 0 720 265" width="100%" style="max-width:700px;height:auto;font-family:var(--font-sans);">
            <!-- Level 0 -> Level 1 -->
            <line x1="360" y1="238" x2="210" y2="170" stroke="${showRed ? redStroke : mutedStroke}" stroke-width="${showRed ? 4 : 2}"/>
            <line x1="360" y1="238" x2="510" y2="170" stroke="${showGreen ? greenStroke : mutedStroke}" stroke-width="${showGreen ? 4 : 2}"/>
            <text x="262" y="214" font-size="12" font-weight="800" fill="${redStroke}">A (0.6)</text>
            <text x="435" y="214" font-size="12" font-weight="800" fill="${showGreen ? greenStroke : "#64748b"}">B (0.4)</text>

            <!-- Level 1 -> Level 2 -->
            <line x1="210" y1="170" x2="120" y2="105" stroke="${mutedStroke}" stroke-width="2"/>
            <line x1="210" y1="170" x2="285" y2="105" stroke="${s >= 2 ? redStroke : mutedStroke}" stroke-width="${s >= 2 ? 4 : 2}"/>
            <line x1="510" y1="170" x2="435" y2="105" stroke="${mutedStroke}" stroke-width="2"/>
            <line x1="510" y1="170" x2="600" y2="105" stroke="${showGreen && s >= 2 ? greenStroke : mutedStroke}" stroke-width="${showGreen && s >= 2 ? 4 : 2}"/>
            <text x="135" y="143" font-size="11" fill="#64748b">A (0.4)</text>
            <text x="256" y="146" font-size="12" font-weight="800" fill="${s >= 2 ? redStroke : "#64748b"}">B (0.6)</text>
            <text x="444" y="143" font-size="11" fill="#64748b">A (0.1)</text>
            <text x="562" y="146" font-size="12" font-weight="800" fill="${showGreen && s >= 2 ? greenStroke : "#64748b"}">B (0.9)</text>

            <!-- Level 2 -> Level 3 -->
            <line x1="285" y1="105" x2="225" y2="42" stroke="${mutedStroke}" stroke-width="2"/>
            <line x1="285" y1="105" x2="340" y2="42" stroke="${s >= 3 ? redStroke : mutedStroke}" stroke-width="${s >= 3 ? 4 : 2}"/>
            <line x1="600" y1="105" x2="535" y2="42" stroke="${mutedStroke}" stroke-width="2"/>
            <line x1="600" y1="105" x2="665" y2="42" stroke="${showGreen && s >= 3 ? greenStroke : mutedStroke}" stroke-width="${showGreen && s >= 3 ? 4 : 2}"/>
            <text x="220" y="78" font-size="11" fill="#64748b">A (0.4)</text>
            <text x="322" y="78" font-size="12" font-weight="800" fill="${s >= 3 ? redStroke : "#64748b"}">B (0.6)</text>
            <text x="530" y="78" font-size="11" fill="#64748b">A (0.1)</text>
            <text x="640" y="78" font-size="12" font-weight="800" fill="${showGreen && s >= 3 ? greenStroke : "#64748b"}">B (0.9)</text>

            <!-- Final labels -->
            ${s >= 3 ? `
              <rect x="275" y="6" width="132" height="24" rx="6" fill="#fff1f2" stroke="#e11d48"/>
              <text x="341" y="22" text-anchor="middle" font-size="11.5" font-weight="800" fill="#e11d48">A→B→B = 0.216</text>
            ` : ""}
            ${showGreen && s >= 3 ? `
              <rect x="572" y="6" width="142" height="24" rx="6" fill="#f0fdf4" stroke="#16a34a"/>
              <text x="643" y="22" text-anchor="middle" font-size="11.5" font-weight="800" fill="#16a34a">B→B→B = 0.324 🏆</text>
            ` : ""}

            <!-- Nodes -->
            <circle cx="360" cy="238" r="9" fill="#2563eb"/>
            <circle cx="210" cy="170" r="8" fill="${showRed ? redStroke : "#94a3b8"}"/>
            <circle cx="510" cy="170" r="8" fill="${showGreen ? greenStroke : "#94a3b8"}"/>
            <circle cx="120" cy="105" r="7" fill="#94a3b8"/>
            <circle cx="285" cy="105" r="8" fill="${s >= 2 ? redStroke : "#94a3b8"}"/>
            <circle cx="435" cy="105" r="7" fill="#94a3b8"/>
            <circle cx="600" cy="105" r="8" fill="${showGreen && s >= 2 ? greenStroke : "#94a3b8"}"/>
            <circle cx="225" cy="42" r="7" fill="#94a3b8"/>
            <circle cx="340" cy="42" r="8" fill="${s >= 3 ? redStroke : "#94a3b8"}"/>
            <circle cx="535" cy="42" r="7" fill="#94a3b8"/>
            <circle cx="665" cy="42" r="8" fill="${showGreen && s >= 3 ? greenStroke : "#94a3b8"}"/>
          </svg>
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;">
          <div style="background:var(--green-soft);border:1px solid var(--green-border);padding:12px;border-radius:8px;font-size:0.86rem;">
            <strong style="color:var(--green);">✅ 本步保留路径：</strong><br>
            ${info.kept.map((x) => "• " + x).join("<br>")}
          </div>
          <div style="background:var(--rose-soft);border:1px solid var(--rose-border);padding:12px;border-radius:8px;font-size:0.86rem;">
            <strong style="color:var(--rose);">🗑️ 本步淘汰路径：</strong><br>
            ${info.dropped.map((x) => "• " + x).join("<br>")}
          </div>
        </div>
        <div style="margin-top:10px;font-size:0.86rem;color:var(--text-secondary);">
          💡 ${info.note}
        </div>
      `;

      root.querySelectorAll("[data-algo]").forEach((b) => {
        b.addEventListener("click", () => {
          algo = b.dataset.algo;
          render();
        });
      });
      root.querySelectorAll("[data-bstep]").forEach((b) => {
        b.addEventListener("click", () => {
          step = Number(b.dataset.bstep);
          render();
        });
      });
    }

    render();
  }

  /* ---------- Lab 4: Efficient Attention Patterns & Complexity Calculator ---------- */
  function initEfficientLab() {
    const root = document.getElementById("lab-efficient-attention");
    if (!root) return;

    const patterns = {
      full: {
        name: "标准 Full Attention",
        cost: "O(N²)",
        desc: "所有 N×N 个格子全部计算，精度最高但长序列时内存与算力爆炸（比如 256×256 图像，N=65,536，N² ≈ 43 亿！）。",
        cols: 8,
        fn: () => true
      },
      local: {
        name: "Local / Truncated",
        cost: "O(N·w)",
        desc: "每个 token 只看自己左右相邻的窗口（类比 CNN 局部感受野），窗外全部直接填 0 跳过。",
        cols: 8,
        fn: (r, c) => Math.abs(r - c) <= 1
      },
      stride: {
        name: "Stride Attention",
        cost: "O(N·N/s)",
        desc: "按固定步长（如每隔 2 格）跳着看远处的 token，在不算满的情况下拉大视野。",
        cols: 8,
        fn: (r, c) => Math.abs(r - c) % 2 === 0
      },
      global: {
        name: "Global Attention",
        cost: "O(N·g)",
        desc: "把第 1 个 token 设为“领导人（特殊 token）”：它看所有人、所有人也看它；普通 token 之间不再两两互看。",
        cols: 8,
        fn: (r, c) => r === 0 || c === 0
      },
      bigbird: {
        name: "Big Bird 组合拳",
        cost: "O(N)",
        desc: "“小孩子才做选择！”把 Local 滑动窗 + Global 特殊 token + 少量 Random 随机连线合三为一，保持线性复杂度又保住全局视野。",
        cols: 8,
        fn: (r, c) => r === 0 || c === 0 || Math.abs(r - c) <= 1 || (r === 2 && c === 6) || (r === 5 && c === 2) || (r === 6 && c === 3)
      },
      linformer: {
        name: "Linformer 低秩压缩",
        cost: "O(N·K)",
        desc: "把 N 列冗余的 Key 投影压缩成 K=3 个“代表性 Key”（注意 Query 行数 N 不能压缩，否则输出长度会变！）。",
        cols: 3,
        fn: () => true
      }
    };

    let patKey = "bigbird";
    let seqN = 4096;
    let dimD = 64;

    function formatNum(n) {
      if (n >= 1e9) return (n / 1e9).toFixed(2) + " B (十亿)";
      if (n >= 1e6) return (n / 1e6).toFixed(2) + " M (百万)";
      if (n >= 1e3) return (n / 1e3).toFixed(1) + " K";
      return String(n);
    }

    function render() {
      const p = patterns[patKey];
      const rows = 8;
      const cols = p.cols;
      let activeCount = 0;

      let gridHtml = `<div style="display:grid;grid-template-columns:repeat(${cols}, 26px);gap:4px;justify-content:center;padding:10px 0;">`;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const on = p.fn(r, c);
          if (on) activeCount++;
          const isGlobal = (patKey === "global" || patKey === "bigbird") && (r === 0 || c === 0);
          const bg = !on
            ? "var(--bg-subtle)"
            : isGlobal
              ? "var(--amber)"
              : patKey === "linformer"
                ? "var(--purple)"
                : "var(--primary)";
          gridHtml += `<div style="width:26px;height:26px;border-radius:5px;background:${bg};border:1px solid var(--border);opacity:${on ? 0.92 : 0.45};"></div>`;
        }
      }
      gridHtml += `</div>`;

      // Complexity calculation from Slides P76-P78: (d + d')N^2 vs 2*d'*d*N (assume d' = d)
      const standardOps = 2 * dimD * seqN * seqN;
      const linearOps = 2 * dimD * dimD * seqN;
      const speedup = (standardOps / linearOps).toFixed(1);

      root.innerHTML = `
        <div class="pill-group">
          ${Object.entries(patterns).map(([k, v]) => `
            <button class="pill-btn ${patKey === k ? "active" : ""}" data-pat="${k}">
              ${v.name} (${v.cost})
            </button>
          `).join("")}
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:18px;align-items:start;">
          <div style="background:var(--bg-subtle);padding:14px;border-radius:10px;border:1px solid var(--border);text-align:center;">
            <div style="font-size:0.84rem;font-weight:700;margin-bottom:4px;">
              注意力矩阵计算格子（${rows}×${cols}，实际算 ${activeCount} / 64 格）
            </div>
            ${gridHtml}
            <div style="font-size:0.82rem;color:var(--text-secondary);text-align:left;margin-top:6px;">
              ${p.desc}
            </div>
          </div>

          <div style="background:var(--bg-subtle);padding:16px;border-radius:10px;border:1px solid var(--border);">
            <div style="font-size:0.9rem;font-weight:800;color:var(--primary);margin-bottom:10px;">
              ⚡ 实时算力对比：改矩阵乘法顺序（课件 P76–P78）
            </div>
            <label style="display:block;font-size:0.84rem;margin-bottom:10px;">
              序列长度 <strong>N = ${seqN}</strong>（拖大看长文本/图像）
              <input type="range" id="slider-n" min="64" max="16384" step="64" value="${seqN}" style="width:100%;margin-top:4px;">
            </label>
            <label style="display:block;font-size:0.84rem;margin-bottom:12px;">
              特征维度 <strong>d = d' = ${dimD}</strong>
              <input type="range" id="slider-d" min="32" max="256" step="32" value="${dimD}" style="width:100%;margin-top:4px;">
            </label>
            <div style="font-size:0.85rem;line-height:1.8;background:var(--bg-elevated);padding:10px 12px;border-radius:8px;border:1px solid var(--border);">
              <div>① 先算 $K^T Q$：$V(K^T Q) = (d+d')N^2$ ≈ <strong style="color:var(--rose);">${formatNum(standardOps)}</strong> 次乘加</div>
              <div>② 先算 $V K^T$：$(V K^T)Q = 2d'dN$ ≈ <strong style="color:var(--green);">${formatNum(linearOps)}</strong> 次乘加</div>
              <div style="margin-top:6px;padding-top:6px;border-top:1px dashed var(--border);font-weight:800;color:var(--primary);">
                ${seqN > dimD
                  ? `🚀 当 N=${seqN} 远大于 d=${dimD} 时，线性注意力提速 ${speedup} 倍！`
                  : `⚠️ 当 N=${seqN} ≤ d=${dimD} 时，先算 KᵀQ 反而更快（加速比 ${speedup}×）！`}
              </div>
            </div>
          </div>
        </div>
      `;

      root.querySelectorAll("[data-pat]").forEach((b) => {
        b.addEventListener("click", () => {
          patKey = b.dataset.pat;
          render();
        });
      });
      const sn = root.querySelector("#slider-n");
      const sd = root.querySelector("#slider-d");
      if (sn) sn.addEventListener("input", () => { seqN = Number(sn.value); render(); });
      if (sd) sd.addEventListener("input", () => { dimD = Number(sd.value); render(); });

      if (typeof window.renderMathInElement === "function") {
        window.renderMathInElement(root, {
          delimiters: [{ left: "$", right: "$", display: false }],
          throwOnError: false
        });
      }
    }

    render();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initSelfAttentionLab();
    initMaskedLab();
    initBeamSearchLab();
    initEfficientLab();
  });
})();
