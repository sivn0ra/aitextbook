/* ==========================================================================
   Chap 9 (GNN) & Chap 10 (可解释性、压缩性、安全性) 专属交互实验室
   纯 Vanilla JS · 100% 离线 file:// 兼容 · 支持浅色/深色主题
   ========================================================================== */

(function () {
  /* ========================================================================
     CHAP 9 LAB 1: GNN 消息传递实验室 (NN4G Mean vs GAT Attention vs GIN Sum)
     ======================================================================== */
  function initGnnMessagePassingLab() {
    const root = document.getElementById("lab-gnn-message-passing");
    if (!root) return;

    // 精确复现课件 P10-P11 的 5 节点图结构: v0..v4
    const nodes = [
      { id: 0, label: "v₀", x: 245, y: 62, feat: 2.0, role: "高活跃邻居" },
      { id: 1, label: "v₁", x: 110, y: 158, feat: 1.0, role: "远端节点" },
      { id: 2, label: "v₂", x: 325, y: 158, feat: 4.0, role: "强相关邻居" },
      { id: 3, label: "v₃", x: 375, y: 58, feat: 3.0, role: "中心枢纽" },
      { id: 4, label: "v₄", x: 485, y: 158, feat: 0.5, role: "弱噪点邻居" }
    ];
    const edges = [
      [0, 1], [0, 3], [1, 2], [2, 3], [3, 4]
    ];

    function getNeighbors(u) {
      const res = [];
      edges.forEach(([a, b]) => {
        if (a === u) res.push(b);
        if (b === u) res.push(a);
      });
      return res.sort((a, b) => a - b);
    }

    function softmax(arr) {
      const m = Math.max(...arr);
      const exps = arr.map((v) => Math.exp(v - m));
      const s = exps.reduce((a, b) => a + b, 0);
      return exps.map((e) => e / s);
    }

    // 计算每对相连节点的模拟注意力原始打分 e_ij（特征越接近/越关键越高）
    function rawAttnScore(i, j, vals) {
      if (i === j) return 1.1;
      const diff = Math.abs(vals[i] - vals[j]);
      return 2.4 - 0.65 * diff;
    }

    let targetNode = 3; // 默认选中课件 P10/P11 重点节点 v3
    let mode = "gat";   // mean | gat | gin
    let hops = 1;       // 1 | 2
    let ginEps = 0.2;

    function runStep(vals, aggMode) {
      const next = [];
      const details = {};
      for (let i = 0; i < nodes.length; i++) {
        const nbrs = getNeighbors(i);
        const selfAndNbrs = [...nbrs, i];
        if (aggMode === "mean") {
          const sum = selfAndNbrs.reduce((acc, j) => acc + vals[j], 0);
          const avg = sum / selfAndNbrs.length;
          next[i] = avg;
          const weights = {};
          selfAndNbrs.forEach((j) => { weights[j] = 1 / selfAndNbrs.length; });
          details[i] = { weights, val: avg };
        } else if (aggMode === "gat") {
          const rawScores = selfAndNbrs.map((j) => rawAttnScore(i, j, vals));
          const probs = softmax(rawScores);
          let out = 0;
          const weights = {};
          selfAndNbrs.forEach((j, idx) => {
            weights[j] = probs[idx];
            out += probs[idx] * vals[j];
          });
          next[i] = out;
          details[i] = { weights, val: out };
        } else {
          // GIN: (1 + eps) * h_v + sum_{u in N(v)} h_u
          const nbrSum = nbrs.reduce((acc, j) => acc + vals[j], 0);
          const out = (1 + ginEps) * vals[i] + nbrSum;
          const weights = { [i]: 1 + ginEps };
          nbrs.forEach((j) => { weights[j] = 1.0; });
          next[i] = out;
          details[i] = { weights, val: out };
        }
      }
      return { next, details };
    }

    function getHopDistance(src) {
      const dist = Array(nodes.length).fill(99);
      dist[src] = 0;
      const q = [src];
      while (q.length) {
        const u = q.shift();
        getNeighbors(u).forEach((v) => {
          if (dist[v] > dist[u] + 1) {
            dist[v] = dist[u] + 1;
            q.push(v);
          }
        });
      }
      return dist;
    }

    function render() {
      const h0 = nodes.map((n) => n.feat);
      const step1 = runStep(h0, mode);
      const step2 = runStep(step1.next, mode);
      const curVals = hops === 1 ? step1.next : step2.next;
      const prevVals = hops === 1 ? h0 : step1.next;
      const curDetails = hops === 1 ? step1.details : step2.details;
      const targetDetail = curDetails[targetNode];
      const dist = getHopDistance(targetNode);
      const nbrs = getNeighbors(targetNode);

      // 计算方差用于展示过平滑趋势（仅在 Mean/GAT 有意义）
      const meanAll = curVals.reduce((a, b) => a + b, 0) / curVals.length;
      const stdAll = Math.sqrt(curVals.reduce((a, b) => a + (b - meanAll) ** 2, 0) / curVals.length);
      const mean0 = h0.reduce((a, b) => a + b, 0) / h0.length;
      const std0 = Math.sqrt(h0.reduce((a, b) => a + (b - mean0) ** 2, 0) / h0.length);

      const svgEdges = edges.map(([a, b]) => {
        const na = nodes[a];
        const nb = nodes[b];
        const isDirect = a === targetNode || b === targetNode;
        const isTwoHopEdge = hops === 2 && !isDirect && (dist[a] <= 2 && dist[b] <= 2);
        let stroke = "var(--border-strong)";
        let strokeW = 2.2;
        let labelHtml = "";
        if (isDirect) {
          const other = a === targetNode ? b : a;
          const w = targetDetail.weights[other] || 0;
          stroke = mode === "gat" ? "var(--rose)" : mode === "gin" ? "var(--purple)" : "var(--primary)";
          strokeW = mode === "gat" ? (2 + w * 9).toFixed(1) : 4.2;
          const mx = (na.x + nb.x) / 2;
          const my = (na.y + nb.y) / 2;
          const txt = mode === "gin" ? "×1.0" : (mode === "gat" ? `α=${w.toFixed(2)}` : `${(w * 100).toFixed(0)}%`);
          labelHtml = `
            <rect x="${mx - 24}" y="${my - 11}" width="48" height="20" rx="6" fill="var(--bg-elevated)" stroke="${stroke}" stroke-width="1.2"/>
            <text x="${mx}" y="${my + 3}" text-anchor="middle" font-size="10.5" font-weight="800" fill="${stroke}">${txt}</text>
          `;
        } else if (isTwoHopEdge) {
          stroke = "var(--teal)";
          strokeW = 2.6;
        }
        return `
          <line x1="${na.x}" y1="${na.y}" x2="${nb.x}" y2="${nb.y}"
                stroke="${stroke}" stroke-width="${strokeW}" ${isTwoHopEdge ? 'stroke-dasharray="5,4"' : ""} stroke-linecap="round"/>
          ${labelHtml}
        `;
      }).join("");

      const svgNodes = nodes.map((n) => {
        const isT = n.id === targetNode;
        const d = dist[n.id];
        const inField = d <= hops;
        let fill = "var(--bg-elevated)";
        let stroke = "var(--border-strong)";
        let textCol = "var(--text)";
        if (isT) {
          fill = "var(--primary)";
          stroke = "var(--primary)";
          textCol = "#ffffff";
        } else if (d === 1) {
          fill = "var(--amber-soft)";
          stroke = "var(--amber)";
          textCol = "var(--text)";
        } else if (d === 2 && hops === 2) {
          fill = "var(--teal-soft)";
          stroke = "var(--teal)";
          textCol = "var(--text)";
        }
        const selfW = isT ? targetDetail.weights[n.id] : null;
        return `
          <g style="cursor:pointer;" data-gnn-node="${n.id}">
            ${isT ? `<circle cx="${n.x}" cy="${n.y}" r="33" fill="none" stroke="var(--primary)" stroke-width="2" stroke-dasharray="4,3" opacity="0.55"/>` : ""}
            <circle cx="${n.x}" cy="${n.y}" r="25" fill="${fill}" stroke="${stroke}" stroke-width="${inField ? 2.6 : 1.6}"/>
            <text x="${n.x}" y="${n.y - 3}" text-anchor="middle" font-size="13" font-weight="800" fill="${textCol}">${n.label}</text>
            <text x="${n.x}" y="${n.y + 13}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${isT ? "#dbeafe" : "var(--text-muted)"}">h=${curVals[n.id].toFixed(2)}</text>
            ${isT && selfW !== null ? `
              <rect x="${n.x - 36}" y="${n.y - 46}" width="72" height="19" rx="6" fill="var(--primary-soft)" stroke="var(--primary-border)"/>
              <text x="${n.x}" y="${n.y - 33}" text-anchor="middle" font-size="10" font-weight="800" fill="var(--primary)">自环权重 ${selfW.toFixed(2)}</text>
            ` : ""}
          </g>
        `;
      }).join("");

      // 构造当前聚合公式字符串
      const selfAndNbrs = [...nbrs, targetNode];
      let formulaLine = "";
      let modeExplain = "";
      if (mode === "mean") {
        const terms = selfAndNbrs.map((j) => `${prevVals[j].toFixed(2)}(${nodes[j].label})`).join(" + ");
        formulaLine = `h⁽${hops}⁾(${nodes[targetNode].label}) = [ ${terms} ] / ${selfAndNbrs.length} = ${curVals[targetNode].toFixed(2)}`;
        modeExplain = `<strong>NN4G（均值聚合）</strong>：所有邻居与自己权重完全相等（均为 1/${selfAndNbrs.length} = ${(1 / selfAndNbrs.length).toFixed(2)}），“强相关邻居”和“弱噪点邻居”一视同仁。注意：随着层数加深（1-Hop → 2-Hop），全图节点特征标准差从 <strong>${std0.toFixed(2)}</strong> 缩小到 <strong>${stdAll.toFixed(2)}</strong>，这就是<strong>过平滑（Over-smoothing）</strong>的苗头！`;
      } else if (mode === "gat") {
        const terms = selfAndNbrs.map((j) => `${targetDetail.weights[j].toFixed(2)}×${prevVals[j].toFixed(2)}(${nodes[j].label})`).join(" + ");
        formulaLine = `h⁽${hops}⁾(${nodes[targetNode].label}) = ${terms} = ${curVals[targetNode].toFixed(2)}`;
        modeExplain = `<strong>GAT（图注意力网络）</strong>：用 Softmax 根据特征相关性动态打分，连线越粗权重 αᵢⱼ 越大！比如观察 v₃ 时，特征接近的 v₂/v₀ 分到高权重，而特征偏远的噪点 v₄ 权重被自动压低，无需预先知道整张图的结构。`;
      } else {
        const nbrTerms = nbrs.map((j) => `${prevVals[j].toFixed(2)}(${nodes[j].label})`).join(" + ");
        formulaLine = `h⁽${hops}⁾(${nodes[targetNode].label}) = (1+${ginEps.toFixed(1)})×${prevVals[targetNode].toFixed(2)}(${nodes[targetNode].label}) + [ ${nbrTerms} ] = ${curVals[targetNode].toFixed(2)}`;
        modeExplain = `<strong>GIN（图同构网络）</strong>：坚持用 <strong>Sum（求和）</strong> 而非 Mean/Max，再接 MLP！因为求和能完整记住“有几个邻居”（多重集规模）。例如两个节点邻居特征分别是 {2, 2} 和 {2, 2, 2}：Mean 都是 2、Max 都是 2（直接失效分不清），只有 Sum 给出 4 vs 6 精准区分！`;
      }

      root.innerHTML = `
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
          <div class="pill-group" style="margin:0;">
            <button class="pill-btn ${mode === "mean" ? "active" : ""}" data-gmode="mean">📊 NN4G (Mean 平均)</button>
            <button class="pill-btn ${mode === "gat" ? "active" : ""}" data-gmode="gat">🎯 GAT (Attention 注意力)</button>
            <button class="pill-btn ${mode === "gin" ? "active" : ""}" data-gmode="gin">∑ GIN (Sum 求和)</button>
          </div>
          <div class="pill-group" style="margin:0;">
            <button class="pill-btn ${hops === 1 ? "active" : ""}" data-ghop="1">1-Hop (1层聚合)</button>
            <button class="pill-btn ${hops === 2 ? "active" : ""}" data-ghop="2">2-Hop (2层传播)</button>
          </div>
        </div>
        <div style="font-size:0.84rem;color:var(--text-secondary);margin-bottom:8px;">
          👆 <strong>点击下方图中任意节点</strong>切换观察中心（当前中心：<strong>${nodes[targetNode].label}</strong>，初始特征 h⁰ = ${h0[targetNode].toFixed(1)}，1-Hop 邻居：${nbrs.map((j) => nodes[j].label).join("、")}）：
        </div>
        <div class="figure-stage svg-stage" style="margin-bottom:12px;">
          <svg viewBox="0 0 580 215" width="100%" style="max-width:560px;height:auto;font-family:var(--font-sans);">
            ${svgEdges}
            ${svgNodes}
          </svg>
        </div>
        <div style="background:var(--bg-subtle);padding:12px 15px;border-radius:10px;border:1px solid var(--border);font-size:0.86rem;">
          <div style="font-family:var(--font-mono);font-weight:700;color:var(--primary);margin-bottom:8px;overflow-x:auto;">
            ${formulaLine}
          </div>
          <div style="color:var(--text-secondary);line-height:1.65;">💡 ${modeExplain}</div>
        </div>
      `;

      root.querySelectorAll("[data-gmode]").forEach((b) => {
        b.addEventListener("click", () => { mode = b.dataset.gmode; render(); });
      });
      root.querySelectorAll("[data-ghop]").forEach((b) => {
        b.addEventListener("click", () => { hops = Number(b.dataset.ghop); render(); });
      });
      root.querySelectorAll("[data-gnn-node]").forEach((g) => {
        g.addEventListener("click", () => { targetNode = Number(g.dataset.gnnNode); render(); });
      });
    }

    render();
  }

  /* ========================================================================
     CHAP 9 LAB 2: 图拉普拉斯 L = D - A 与平滑度 fᵀLf 实时矩阵计算器
     ======================================================================== */
  function initLaplacianLab() {
    const root = document.getElementById("lab-graph-laplacian");
    if (!root) return;

    // 精确复现课件 P16 & P30 的 4 节点图
    const coords = [
      { id: 0, label: "v₀", x: 105, y: 55 },
      { id: 1, label: "v₁", x: 255, y: 55 },
      { id: 2, label: "v₂", x: 65, y: 155 },
      { id: 3, label: "v₃", x: 355, y: 120 }
    ];
    const allPossibleEdges = [
      [0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [0, 3]
    ];
    let adj = [
      [0, 1, 1, 0],
      [1, 0, 1, 1],
      [1, 1, 0, 0],
      [0, 1, 0, 0]
    ];
    let sig = [4, 2, 4, -3]; // 课件 P16 原例 f = [4, 2, 4, -3]

    function toggleEdge(u, v) {
      const nv = adj[u][v] ? 0 : 1;
      adj[u][v] = nv;
      adj[v][u] = nv;
    }

    function fmtMat(M, isFloat) {
      let html = `<table style="width:auto;margin:0 auto;border-collapse:collapse;font-family:var(--font-mono);font-size:0.78rem;">`;
      for (let i = 0; i < M.length; i++) {
        html += `<tr>`;
        for (let j = 0; j < M[i].length; j++) {
          const val = M[i][j];
          const str = isFloat ? (Math.abs(val) < 1e-6 ? "0" : val.toFixed(2)) : String(val);
          const bg = i === j ? "background:var(--primary-soft);font-weight:700;color:var(--primary);" : (val !== 0 ? "color:var(--rose);font-weight:700;" : "color:var(--text-muted);");
          html += `<td style="padding:3px 7px;text-align:center;border:1px solid var(--border);${bg}">${str}</td>`;
        }
        html += `</tr>`;
      }
      html += `</table>`;
      return html;
    }

    function render() {
      const n = 4;
      const deg = adj.map((row) => row.reduce((a, b) => a + b, 0));
      const D = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? deg[i] : 0)));
      const L = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => D[i][j] - adj[i][j]));
      const Lsym = Array.from({ length: n }, (_, i) =>
        Array.from({ length: n }, (_, j) => {
          if (deg[i] === 0 || deg[j] === 0) return 0;
          return L[i][j] / Math.sqrt(deg[i] * deg[j]);
        })
      );

      // Lf
      const Lf = Array.from({ length: n }, (_, i) =>
        L[i].reduce((acc, lij, j) => acc + lij * sig[j], 0)
      );
      // f^T L f
      const smoothness = sig.reduce((acc, fi, i) => acc + fi * Lf[i], 0);
      const maxBar = Math.max(1, ...sig.map((v) => Math.abs(v)));

      // SVG Graph with clickable edges
      const edgeSvg = allPossibleEdges.map(([u, v]) => {
        const active = adj[u][v] === 1;
        const a = coords[u], b = coords[v];
        return `
          <line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"
                stroke="${active ? "var(--teal)" : "var(--border-strong)"}"
                stroke-width="${active ? 3.5 : 1.5}"
                stroke-dasharray="${active ? "" : "4,4"}"
                opacity="${active ? 1 : 0.4}"
                style="cursor:pointer;" data-edge="${u}-${v}"/>
          <line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"
                stroke="transparent" stroke-width="14" style="cursor:pointer;" data-edge="${u}-${v}"/>
        `;
      }).join("");

      const nodeSvg = coords.map((c, idx) => {
        const v = sig[idx];
        const barH = Math.round((Math.abs(v) / 6) * 34);
        const barY = v >= 0 ? c.y - 16 - barH : c.y + 16;
        const barCol = v >= 0 ? "var(--primary)" : "var(--rose)";
        return `
          <rect x="${c.x - 5}" y="${barY}" width="10" height="${Math.max(3, barH)}" rx="3" fill="${barCol}" opacity="0.75"/>
          <circle cx="${c.x}" cy="${c.y}" r="16" fill="var(--bg-elevated)" stroke="var(--amber)" stroke-width="2.5"/>
          <text x="${c.x}" y="${c.y + 4}" text-anchor="middle" font-size="11.5" font-weight="800" fill="var(--text)">${c.label}</text>
          <text x="${c.x + 22}" y="${c.y + 4}" font-size="10.5" font-weight="700" fill="${barCol}">f=${v}</text>
        `;
      }).join("");

      const smoothLabel = smoothness === 0
        ? "✨ 极度平滑（零频直流分量：相邻节点完全一致！）"
        : smoothness <= 16
          ? "🟢 较平滑（低频主导，相邻节点差异较小）"
          : smoothness <= 60
            ? "🟡 中等起伏（包含部分边界差异）"
            : "🔴 剧烈振荡（高频主导，相邻节点冲突很大！）";

      root.innerHTML = `
        <div class="pill-group" style="margin-bottom:10px;">
          <button class="pill-btn" data-lpreset="slide">📘 还原课件 P16 原例 f=[4,2,4,-3]</button>
          <button class="pill-btn" data-lpreset="smooth">🌊 完全平滑 f=[3,3,3,3]</button>
          <button class="pill-btn" data-lpreset="osc">⚡ 剧烈高频振荡 f=[5,-5,5,-5]</button>
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;align-items:center;margin-bottom:14px;">
          <div class="figure-stage svg-stage" style="padding:10px;">
            <div style="font-size:0.78rem;color:var(--text-muted);margin-bottom:4px;">点击实线/虚线可<strong>增删边</strong>（实线=有边，虚线=无边）</div>
            <svg viewBox="0 0 420 205" width="100%" style="max-width:400px;height:auto;font-family:var(--font-sans);">
              ${edgeSvg}
              ${nodeSvg}
            </svg>
          </div>
          <div style="background:var(--bg-subtle);padding:12px 14px;border-radius:10px;border:1px solid var(--border);">
            <div style="font-size:0.84rem;font-weight:700;margin-bottom:8px;">🎛️ 拖动调整各节点图信号 f(vᵢ)：</div>
            ${sig.map((val, i) => `
              <div style="display:grid;grid-template-columns:48px 1fr 38px;align-items:center;gap:8px;margin-bottom:6px;font-size:0.84rem;">
                <strong>f(v${i})</strong>
                <input type="range" min="-6" max="6" step="1" value="${val}" data-sig="${i}" style="accent-color:var(--primary);"/>
                <span style="font-family:var(--font-mono);font-weight:700;text-align:right;">${val}</span>
              </div>
            `).join("")}
            <div style="margin-top:10px;padding-top:10px;border-top:1px dashed var(--border);font-size:0.84rem;">
              <div><strong>局部差分向量 Lf</strong> = <span style="font-family:var(--font-mono);color:var(--primary);font-weight:700;">[${Lf.join(", ")}]ᵀ</span></div>
              <div style="margin-top:4px;"><strong>全局平滑度 fᵀLf</strong> = <span style="font-family:var(--font-mono);font-size:1.05rem;color:var(--rose);font-weight:800;">${smoothness}</span></div>
              <div style="margin-top:4px;font-size:0.8rem;color:var(--text-secondary);">${smoothLabel}</div>
            </div>
          </div>
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;">
          <div style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:8px;padding:8px;text-align:center;">
            <div style="font-size:0.8rem;font-weight:700;margin-bottom:6px;">度矩阵 D</div>
            ${fmtMat(D, false)}
          </div>
          <div style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:8px;padding:8px;text-align:center;">
            <div style="font-size:0.8rem;font-weight:700;margin-bottom:6px;">邻接矩阵 A</div>
            ${fmtMat(adj, false)}
          </div>
          <div style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:8px;padding:8px;text-align:center;">
            <div style="font-size:0.8rem;font-weight:700;margin-bottom:6px;color:var(--primary);">拉普拉斯 L = D - A</div>
            ${fmtMat(L, false)}
          </div>
          <div style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:8px;padding:8px;text-align:center;">
            <div style="font-size:0.8rem;font-weight:700;margin-bottom:6px;color:var(--teal);">对称归一化 Lˢʸᵐ</div>
            ${fmtMat(Lsym, true)}
          </div>
        </div>
      `;

      root.querySelectorAll("[data-edge]").forEach((el) => {
        el.addEventListener("click", () => {
          const [u, v] = el.dataset.edge.split("-").map(Number);
          toggleEdge(u, v);
          render();
        });
      });
      root.querySelectorAll("[data-sig]").forEach((inp) => {
        inp.addEventListener("input", () => {
          sig[Number(inp.dataset.sig)] = Number(inp.value);
          render();
        });
      });
      root.querySelectorAll("[data-lpreset]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const p = btn.dataset.lpreset;
          adj = [
            [0, 1, 1, 0],
            [1, 0, 1, 1],
            [1, 1, 0, 0],
            [0, 1, 0, 0]
          ];
          if (p === "slide") sig = [4, 2, 4, -3];
          else if (p === "smooth") sig = [3, 3, 3, 3];
          else sig = [5, -5, 5, -5];
          render();
        });
      });
    }

    render();
  }

  /* ========================================================================
     CHAP 9 LAB 3: GCN 对称归一化 vs 行归一化（交际花 vs 宅 公平性对比）
     ======================================================================== */
  function initGcnNormLab() {
    const root = document.getElementById("lab-gcn-norm");
    if (!root) return;

    let degI = 2;  // 接收者（含自环后 d̃_i）
    let degJ = 20; // 发送者（交际花，含自环后 d̃_j）

    function render() {
      const rawW = 1.0;
      const rowW = 1 / degI;
      const symW = 1 / Math.sqrt(degI * degJ);

      root.innerHTML = `
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;margin-bottom:12px;">
          <div style="background:var(--bg-subtle);padding:12px 14px;border-radius:10px;border:1px solid var(--border);">
            <div style="font-size:0.84rem;margin-bottom:8px;">
              <strong>接收者节点 i（“宅”）度数 d̃ᵢ</strong>：<span style="color:var(--primary);font-weight:800;">${degI}</span>
            </div>
            <input type="range" min="2" max="20" value="${degI}" id="gcn-di" style="width:100%;accent-color:var(--primary);"/>
            <div style="font-size:0.84rem;margin:10px 0 8px;">
              <strong>发送者邻居 j（“交际花”）度数 d̃ⱼ</strong>：<span style="color:var(--rose);font-weight:800;">${degJ}</span>
            </div>
            <input type="range" min="2" max="50" value="${degJ}" id="gcn-dj" style="width:100%;accent-color:var(--rose);"/>
          </div>
          <div style="display:grid;grid-template-columns:1fr;gap:8px;">
            <div style="background:var(--bg-elevated);border:1px solid var(--border);border-radius:8px;padding:10px 12px;display:flex;justify-content:space-between;align-items:center;">
              <div>
                <div style="font-size:0.82rem;font-weight:700;">❌ 直接求和 ÂX</div>
                <div style="font-size:0.75rem;color:var(--text-muted);">不除度数，度大节点特征值直接爆炸</div>
              </div>
              <div style="font-family:var(--font-mono);font-size:1.05rem;font-weight:800;color:var(--text-muted);">${rawW.toFixed(3)}</div>
            </div>
            <div style="background:var(--amber-soft);border:1px solid var(--amber-border);border-radius:8px;padding:10px 12px;display:flex;justify-content:space-between;align-items:center;">
              <div>
                <div style="font-size:0.82rem;font-weight:700;color:var(--amber);">⚠️ 行归一化 D̃⁻¹ÂX = 1 / d̃ᵢ</div>
                <div style="font-size:0.75rem;color:var(--text-secondary);">只除自己度数，交际花好友再多权重依然不变！</div>
              </div>
              <div style="font-family:var(--font-mono);font-size:1.05rem;font-weight:800;color:var(--amber);">${rowW.toFixed(3)}</div>
            </div>
            <div style="background:var(--teal-soft);border:1px solid var(--teal-border);border-radius:8px;padding:10px 12px;display:flex;justify-content:space-between;align-items:center;">
              <div>
                <div style="font-size:0.82rem;font-weight:700;color:var(--teal);">✅ GCN 对称归一化 1 / √(d̃ᵢ · d̃ⱼ)</div>
                <div style="font-size:0.75rem;color:var(--text-secondary);">同时兼顾接收者与发送者度数，自动稀释交际花噪音</div>
              </div>
              <div style="font-family:var(--font-mono);font-size:1.05rem;font-weight:800;color:var(--teal);">${symW.toFixed(3)}</div>
            </div>
          </div>
        </div>
        <div style="font-size:0.83rem;color:var(--text-secondary);">
          💡 试着把“交际花”度数 d̃ⱼ 拖到 50：<strong>行归一化</strong>对这条边给的权重死死停在 <strong>${rowW.toFixed(3)}</strong>（完全没意识到对面是个“群发消息的网红”），而 <strong>GCN 对称归一化</strong>把权重合理下调到了 <strong>${symW.toFixed(3)}</strong>！
        </div>
      `;

      document.getElementById("gcn-di").addEventListener("input", (e) => { degI = Number(e.target.value); render(); });
      document.getElementById("gcn-dj").addEventListener("input", (e) => { degJ = Number(e.target.value); render(); });
    }

    render();
  }

  /* ========================================================================
     CHAP 10 LAB 1: LIME 超像素扰动与 Saliency 排雷实验室
     ======================================================================== */
  function initLimeSaliencyLab() {
    const root = document.getElementById("lab-lime-saliency");
    if (!root) return;

    const presets = {
      frog: {
        title: "青蛙分类器（还原课件 P20–P22）",
        target: "青蛙 (Frog)",
        baseBias: 0.08,
        cells: [
          { name: "左上背景", emoji: "🌿", w: 0.02, bg: "#d1fae5" },
          { name: "青蛙双眼", emoji: "👀", w: 0.38, bg: "#bef264" },
          { name: "右上背景", emoji: "🍃", w: 0.01, bg: "#d1fae5" },
          { name: "红色爱心", emoji: "❤️", w: -0.06, bg: "#fecdd3" },
          { name: "青蛙头部", emoji: "🐸", w: 0.34, bg: "#a3e635" },
          { name: "右侧阴影", emoji: "🌫️", w: 0.00, bg: "#e2e8f0" },
          { name: "左下草地", emoji: "🌱", w: 0.03, bg: "#dcfce7" },
          { name: "青蛙前爪", emoji: "🦶", w: 0.16, bg: "#84cc16" },
          { name: "右下地板", emoji: "🪨", w: -0.02, bg: "#e2e8f0" }
        ],
        summary: "绿色正权重（👀双眼、🐸头部、🦶前爪）是模型认出「青蛙」的真正依据；背景块权重接近 0；红心反而略带负贡献！"
      },
      pokemon: {
        title: "宝可梦 PNG 排雷陷阱（还原课件 P12–P15）",
        target: "宝可梦 (Pokémon)",
        baseBias: 0.05,
        cells: [
          { name: "左上黑背景", emoji: "⬛", w: 0.24, bg: "#1e293b" },
          { name: "上方黑背景", emoji: "⬛", w: 0.21, bg: "#1e293b" },
          { name: "右上黑背景", emoji: "⬛", w: 0.23, bg: "#1e293b" },
          { name: "左侧黑背景", emoji: "⬛", w: 0.18, bg: "#1e293b" },
          { name: "精灵本体", emoji: "👾", w: 0.03, bg: "#c4b5fd" },
          { name: "右侧黑背景", emoji: "⬛", w: 0.19, bg: "#1e293b" },
          { name: "左下黑背景", emoji: "⬛", w: 0.20, bg: "#1e293b" },
          { name: "精灵脚部", emoji: "🐾", w: 0.02, bg: "#ddd6fe" },
          { name: "右下黑背景", emoji: "⬛", w: 0.22, bg: "#1e293b" }
        ],
        summary: "🚨 惊天大坑暴露！虽然测试准确率高达 98.4%，但点掉中间的「精灵本体」概率几乎不掉，反而删掉四周「PNG 透明转全黑背景」概率暴跌——模型压根没在看精灵，而是在靠图片格式作弊！"
      }
    };

    let activePreset = "frog";
    let mask = [1, 1, 1, 1, 1, 1, 1, 1, 1];
    let fitted = false;

    function calcProb(presetKey, mArr) {
      const p = presets[presetKey];
      let z = p.baseBias;
      for (let i = 0; i < 9; i++) {
        if (mArr[i]) z += p.cells[i].w;
      }
      return Math.max(0.01, Math.min(0.99, z));
    }

    function render() {
      const p = presets[activePreset];
      const prob = calcProb(activePreset, mask);
      const pct = (prob * 100).toFixed(1);
      const activeCount = mask.reduce((a, b) => a + b, 0);

      const gridHtml = p.cells.map((c, idx) => {
        const on = mask[idx] === 1;
        let border = "2px solid var(--border)";
        let badge = "";
        if (fitted) {
          if (c.w >= 0.12) {
            border = "3px solid var(--green)";
            badge = `<span style="font-size:0.7rem;font-weight:800;color:var(--green);background:var(--green-soft);padding:1px 5px;border-radius:4px;">w=+${c.w.toFixed(2)}</span>`;
          } else if (c.w <= -0.03) {
            border = "3px solid var(--rose)";
            badge = `<span style="font-size:0.7rem;font-weight:800;color:var(--rose);background:var(--rose-soft);padding:1px 5px;border-radius:4px;">w=${c.w.toFixed(2)}</span>`;
          } else {
            border = "2px dashed var(--border-strong)";
            badge = `<span style="font-size:0.7rem;color:var(--text-muted);">w≈${c.w.toFixed(2)}</span>`;
          }
        }
        const isDarkCell = c.bg === "#1e293b";
        return `
          <button data-sp="${idx}" style="
            cursor:pointer;border:${border};border-radius:10px;padding:10px 6px;
            background:${on ? c.bg : "#64748b"};
            color:${on ? (isDarkCell ? "#f8fafc" : "#1e293b") : "#f1f5f9"};
            opacity:${on ? 1 : 0.45};
            display:flex;flex-direction:column;align-items:center;gap:4px;
            transition:transform 0.12s, opacity 0.15s;font-family:inherit;
          ">
            <span style="font-size:1.35rem;line-height:1;">${on ? c.emoji : "🚫"}</span>
            <span style="font-size:0.75rem;font-weight:700;">${c.name}</span>
            <span style="font-size:0.68rem;font-family:var(--font-mono);opacity:0.85;">x${idx + 1}=${on ? 1 : 0}</span>
            ${badge}
          </button>
        `;
      }).join("");

      root.innerHTML = `
        <div class="pill-group" style="margin-bottom:10px;">
          <button class="pill-btn ${activePreset === "frog" ? "active" : ""}" data-lmode="frog">🐸 场景 1：LIME 青蛙超像素解释</button>
          <button class="pill-btn ${activePreset === "pokemon" ? "active" : ""}" data-lmode="pokemon">👾 场景 2：宝可梦黑背景排雷</button>
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px;align-items:start;">
          <div>
            <div style="font-size:0.82rem;color:var(--text-secondary);margin-bottom:6px;">
              👆 <strong>点击任意超像素块将其“涂灰删除 (xₘ=0)”或恢复 (xₘ=1)</strong>：
            </div>
            <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;">
              ${gridHtml}
            </div>
          </div>

          <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:10px;border:1px solid var(--border);">
            <div style="font-size:0.85rem;font-weight:700;margin-bottom:8px;">🤖 黑盒模型实时预测</div>
            <div style="font-size:0.84rem;color:var(--text-secondary);margin-bottom:6px;">
              当前保留超像素：<strong>${activeCount} / 9</strong> · 向量 x = <span style="font-family:var(--font-mono);">[${mask.join(",")}]</span>
            </div>
            <div style="margin:10px 0;">
              <div style="display:flex;justify-content:space-between;font-size:0.88rem;font-weight:700;margin-bottom:4px;">
                <span>P(${p.target})</span>
                <span style="color:${prob > 0.5 ? "var(--green)" : "var(--rose)"};font-family:var(--font-mono);">${pct}%</span>
              </div>
              <div style="background:var(--bg-elevated);height:14px;border-radius:999px;overflow:hidden;border:1px solid var(--border);">
                <div style="width:${pct}%;height:100%;background:${prob > 0.5 ? "linear-gradient(90deg,var(--teal),var(--green))" : "var(--rose)"};transition:width 0.25s;"></div>
              </div>
            </div>

            <div class="pill-group" style="margin:12px 0 8px;">
              <button class="pill-btn active" id="lime-fit-btn">🔬 拟合 LIME 线性权重 y = Σwₘxₘ</button>
              <button class="pill-btn" id="lime-rand-btn">🎲 随机删除部分块</button>
              <button class="pill-btn" id="lime-reset-btn">↺ 全保留</button>
            </div>

            ${fitted ? `
              <div style="margin-top:8px;padding:10px 12px;border-radius:8px;background:var(--bg-elevated);border-left:3px solid var(--primary);font-size:0.83rem;line-height:1.6;">
                <strong>📊 拟合解读：</strong>${p.summary}
              </div>
            ` : `
              <div style="font-size:0.82rem;color:var(--text-muted);line-height:1.6;">
                试试手动点击删掉不同区域看概率变化，然后点击上方<strong>「拟合 LIME 线性权重」</strong>一键揭晓各超像素的真实贡献 wₘ！
              </div>
            `}
          </div>
        </div>
      `;

      root.querySelectorAll("[data-lmode]").forEach((b) => {
        b.addEventListener("click", () => {
          activePreset = b.dataset.lmode;
          mask = [1, 1, 1, 1, 1, 1, 1, 1, 1];
          fitted = false;
          render();
        });
      });
      root.querySelectorAll("[data-sp]").forEach((b) => {
        b.addEventListener("click", () => {
          const i = Number(b.dataset.sp);
          mask[i] = mask[i] ? 0 : 1;
          render();
        });
      });
      document.getElementById("lime-fit-btn").addEventListener("click", () => { fitted = true; render(); });
      document.getElementById("lime-rand-btn").addEventListener("click", () => {
        mask = mask.map(() => (Math.random() > 0.45 ? 1 : 0));
        if (mask.every((v) => v === 0)) mask[4] = 1;
        render();
      });
      document.getElementById("lime-reset-btn").addEventListener("click", () => {
        mask = [1, 1, 1, 1, 1, 1, 1, 1, 1];
        render();
      });
    }

    render();
  }

  /* ========================================================================
     CHAP 10 LAB 2: 知识蒸馏温度系数 T Softmax 软化滑块 (还原课件 P36)
     ======================================================================== */
  function initKdTempLab() {
    const root = document.getElementById("lab-kd-temperature");
    if (!root) return;

    const presets = {
      slide36: {
        name: "课件 P36 原例 [100, 10, 1]",
        labels: ["类别 1 (y₁=100)", "类别 2 (y₂=10)", "类别 3 (y₃=1)"],
        logits: [100, 10, 1],
        defaultT: 100
      },
      mnist: {
        name: "手写数字 '1' vs '7' vs '9' [12, 8, 5]",
        labels: ["数字 '1' (真类)", "数字 '7' (形似)", "数字 '9' (略像)"],
        logits: [12, 8, 5],
        defaultT: 5
      }
    };

    let presetKey = "slide36";
    let temp = 100;

    function softmaxT(logits, T) {
      const scaled = logits.map((v) => v / T);
      const m = Math.max(...scaled);
      const exps = scaled.map((v) => Math.exp(v - m));
      const sum = exps.reduce((a, b) => a + b, 0);
      return { scaled, probs: exps.map((e) => e / sum) };
    }

    function render() {
      const p = presets[presetKey];
      const { scaled, probs } = softmaxT(p.logits, temp);
      const entropy = -probs.reduce((acc, pr) => acc + (pr > 1e-12 ? pr * Math.log2(pr) : 0), 0);
      const maxEnt = Math.log2(probs.length);
      const ratio = entropy / maxEnt;

      const barsHtml = p.labels.map((lbl, i) => {
        const pct = (probs[i] * 100).toFixed(1);
        const col = i === 0 ? "var(--primary)" : i === 1 ? "var(--teal)" : "var(--amber)";
        return `
          <div style="display:grid;grid-template-columns:145px 95px 1fr 64px;align-items:center;gap:10px;margin-bottom:8px;font-size:0.85rem;">
            <div><strong>${lbl}</strong></div>
            <div style="font-family:var(--font-mono);font-size:0.8rem;color:var(--text-muted);">y/T = ${scaled[i].toFixed(2)}</div>
            <div style="background:var(--bg-elevated);border:1px solid var(--border);height:14px;border-radius:999px;overflow:hidden;">
              <div style="width:${pct}%;height:100%;background:${col};transition:width 0.18s;"></div>
            </div>
            <div style="font-family:var(--font-mono);font-weight:800;text-align:right;color:${col};">${probs[i].toFixed(2)}</div>
          </div>
        `;
      }).join("");

      const statusMsg = ratio < 0.15
        ? "❄️ <strong>温度过低（硬标签化）</strong>：次高类别的概率被挤压到 ≈ 0，Student 只能看到 [1, 0, 0]，完全学不到“谁和谁长得像”的暗知识！"
        : ratio < 0.88
          ? "🔥 <strong>黄金蒸馏区间</strong>：主类依然领跑，同时非目标类别的相对大小清晰显现，Teacher 成功把“类间相似性暗知识”传递给 Student！"
          : "🌫️ <strong>温度偏高（接近均匀分布）</strong>：所有类别概率趋于平齐，类别区分信号变弱。";

      root.innerHTML = `
        <div class="pill-group" style="margin-bottom:10px;">
          <button class="pill-btn ${presetKey === "slide36" ? "active" : ""}" data-kdp="slide36">📘 课件 P36 原例 [100, 10, 1]</button>
          <button class="pill-btn ${presetKey === "mnist" ? "active" : ""}" data-kdp="mnist">✍️ 手写数字 '1'/'7'/'9'</button>
        </div>

        <div style="background:var(--bg-subtle);padding:14px 16px;border-radius:10px;border:1px solid var(--border);">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
            <span style="font-size:0.9rem;font-weight:700;">🌡️ 温度系数 Temperature T = <span style="color:var(--rose);font-family:var(--font-mono);font-size:1.1rem;">${temp}</span></span>
            <div class="pill-group" style="margin:0;">
              <button class="pill-btn ${temp === 1 ? "active" : ""}" data-kdt="1">T = 1 (标准 Softmax)</button>
              <button class="pill-btn ${temp === 10 ? "active" : ""}" data-kdt="10">T = 10</button>
              <button class="pill-btn ${temp === 100 ? "active" : ""}" data-kdt="100">T = 100 (P36 标答)</button>
            </div>
          </div>
          <input type="range" min="1" max="200" step="1" value="${temp}" id="kd-temp-slider" style="width:100%;margin-bottom:14px;accent-color:var(--rose);"/>
          ${barsHtml}
          <div style="margin-top:10px;padding-top:10px;border-top:1px dashed var(--border);font-size:0.84rem;color:var(--text-secondary);">
            ${statusMsg}（信息熵 H = <strong>${entropy.toFixed(2)}</strong> / ${maxEnt.toFixed(2)} bits）
          </div>
        </div>
      `;

      root.querySelectorAll("[data-kdp]").forEach((b) => {
        b.addEventListener("click", () => {
          presetKey = b.dataset.kdp;
          temp = presets[presetKey].defaultT;
          render();
        });
      });
      root.querySelectorAll("[data-kdt]").forEach((b) => {
        b.addEventListener("click", () => {
          temp = Number(b.dataset.kdt);
          render();
        });
      });
      document.getElementById("kd-temp-slider").addEventListener("input", (e) => {
        temp = Number(e.target.value);
        render();
      });
    }

    render();
  }

  /* ========================================================================
     CHAP 10 LAB 3: 深度可分离卷积 vs 标准卷积 参数省算计算器 (还原 P40–P44)
     ======================================================================== */
  function initDepthwiseConvLab() {
    const root = document.getElementById("lab-depthwise-conv");
    if (!root) return;

    let k = 3;
    let I = 2;
    let O = 4;

    function render() {
      const stdParams = k * k * I * O;
      const dwParams = k * k * I;
      const pwParams = I * O;
      const dscParams = dwParams + pwParams;
      const ratio = dscParams / stdParams;
      const savedPct = (1 - ratio) * 100;
      const speedup = stdParams / dscParams;
      const dscBarW = Math.max(4, ratio * 100).toFixed(1);

      root.innerHTML = `
        <div class="pill-group" style="margin-bottom:12px;">
          <button class="pill-btn ${k === 3 && I === 2 && O === 4 ? "active" : ""}" data-dwpre="slide">📘 课件 P40–P42 原例 (k=3, I=2, O=4)</button>
          <button class="pill-btn ${k === 3 && I === 64 && O === 128 ? "active" : ""}" data-dwpre="mobile">📱 MobileNet 实战层 (k=3, I=64, O=128)</button>
          <button class="pill-btn ${k === 5 && I === 128 && O === 256 ? "active" : ""}" data-dwpre="bigk">🚀 大核轻量化 (k=5, I=128, O=256)</button>
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-bottom:14px;">
          <div style="background:var(--bg-subtle);padding:12px 14px;border-radius:10px;border:1px solid var(--border);">
            <div style="font-size:0.84rem;margin-bottom:6px;">卷积核大小 <strong>k × k</strong>：<span style="color:var(--primary);font-weight:800;">${k} × ${k}</span></div>
            <input type="range" min="3" max="7" step="2" value="${k}" id="dw-k" style="width:100%;accent-color:var(--primary);"/>
            <div style="font-size:0.84rem;margin:8px 0 6px;">输入通道数 <strong>I</strong>：<span style="color:var(--teal);font-weight:800;">${I}</span></div>
            <input type="range" min="2" max="256" step="2" value="${I}" id="dw-i" style="width:100%;accent-color:var(--teal);"/>
            <div style="font-size:0.84rem;margin:8px 0 6px;">输出通道数 <strong>O</strong>：<span style="color:var(--purple);font-weight:800;">${O}</span></div>
            <input type="range" min="2" max="512" step="2" value="${O}" id="dw-o" style="width:100%;accent-color:var(--purple);"/>
          </div>

          <div style="background:var(--bg-elevated);padding:14px 16px;border-radius:10px;border:1px solid var(--border);display:flex;flex-direction:column;justify-content:space-between;">
            <div>
              <div style="font-size:0.84rem;font-weight:700;margin-bottom:4px;">标准卷积：(k×k×I)×O = ${k}×${k}×${I}×${O} = <span style="color:var(--rose);font-family:var(--font-mono);">${stdParams.toLocaleString()}</span></div>
              <div style="background:var(--rose-soft);height:16px;border-radius:999px;overflow:hidden;border:1px solid var(--rose-border);margin-bottom:12px;">
                <div style="width:100%;height:100%;background:var(--rose);"></div>
              </div>

              <div style="font-size:0.84rem;font-weight:700;margin-bottom:4px;">
                深度可分离卷积：Depthwise (${dwParams.toLocaleString()}) + Pointwise (${pwParams.toLocaleString()}) = <span style="color:var(--green);font-family:var(--font-mono);">${dscParams.toLocaleString()}</span>
              </div>
              <div style="background:var(--bg-subtle);height:16px;border-radius:999px;overflow:hidden;border:1px solid var(--border);margin-bottom:12px;">
                <div style="width:${dscBarW}%;height:100%;background:linear-gradient(90deg,var(--teal),var(--green));transition:width 0.2s;"></div>
              </div>
            </div>

            <div style="background:var(--teal-soft);border:1px solid var(--teal-border);border-radius:8px;padding:10px 12px;font-size:0.84rem;">
              <strong>比值公式：</strong> 1/O + 1/k² = 1/${O} + 1/${k * k} = <strong style="color:var(--teal);font-family:var(--font-mono);">${(ratio * 100).toFixed(1)}%</strong><br>
              🏆 节省参数 <strong style="color:var(--green);">${savedPct.toFixed(1)}%</strong>（压缩 <strong>${speedup.toFixed(1)}×</strong>）！
            </div>
          </div>
        </div>
      `;

      root.querySelectorAll("[data-dwpre]").forEach((b) => {
        b.addEventListener("click", () => {
          const p = b.dataset.dwpre;
          if (p === "slide") { k = 3; I = 2; O = 4; }
          else if (p === "mobile") { k = 3; I = 64; O = 128; }
          else { k = 5; I = 128; O = 256; }
          render();
        });
      });
      document.getElementById("dw-k").addEventListener("input", (e) => { k = Number(e.target.value); render(); });
      document.getElementById("dw-i").addEventListener("input", (e) => { I = Number(e.target.value); render(); });
      document.getElementById("dw-o").addEventListener("input", (e) => { O = Number(e.target.value); render(); });
    }

    render();
  }

  /* ========================================================================
     CHAP 10 LAB 4: 对抗攻击 FGSM ε 扰动 + L2/L∞ 约束 + 被动平滑防御演示
     ======================================================================== */
  function initFgsmAttackLab() {
    const root = document.getElementById("lab-fgsm-attack");
    if (!root) return;

    let eps = 0.03;       // 0.00 .. 0.15
    let normType = "linf"; // linf | l2
    let smoothing = false;

    // 生成一个固定的 8x8 伪随机梯度符号矩阵 (+1 / -1) 模拟 sign(∇_x L)
    const signGrid = [
      1, -1, 1, 1, -1, 1, -1, 1,
      -1, 1, -1, 1, 1, -1, 1, -1,
      1, 1, -1, -1, 1, -1, 1, 1,
      -1, 1, 1, -1, -1, 1, -1, 1,
      1, -1, 1, 1, -1, -1, 1, -1,
      -1, -1, 1, -1, 1, 1, -1, 1,
      1, -1, -1, 1, 1, -1, 1, -1,
      -1, 1, -1, 1, -1, 1, 1, -1
    ];

    // 简化的 8x8 橘猫像素底色 (R, G, B)
    const catBase = [
      240, 232, 222, 230, 232, 240, 240, 232,
      230, 215, 165, 195, 195, 165, 215, 230,
      225, 180, 195, 200, 200, 195, 180, 225,
      215, 195, 85, 205, 205, 85, 195, 215,
      215, 205, 210, 165, 165, 210, 205, 215,
      220, 190, 215, 225, 225, 215, 190, 220,
      230, 205, 195, 200, 200, 195, 205, 230,
      235, 225, 220, 220, 220, 220, 225, 235
    ];

    function renderGrid(mode) {
      let rects = "";
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          const idx = r * 8 + c;
          const base = catBase[idx];
          const s = signGrid[idx];
          let R, G, B;
          if (mode === "orig") {
            R = Math.min(255, base + 22);
            G = Math.max(40, base - 25);
            B = Math.max(30, base - 85);
          } else if (mode === "noise") {
            const eff = smoothing ? 0.35 : 1.0;
            R = s > 0 ? Math.round(128 + 120 * eff) : Math.round(128 - 100 * eff);
            G = s > 0 ? Math.round(128 - 80 * eff) : Math.round(128 + 110 * eff);
            B = s > 0 ? Math.round(128 + 90 * eff) : Math.round(128 - 90 * eff);
          } else {
            const amp = eps * 255 * (smoothing ? 0.32 : 1.0);
            R = Math.max(0, Math.min(255, Math.round(base + 22 + s * amp)));
            G = Math.max(0, Math.min(255, Math.round(base - 25 - s * amp * 0.7)));
            B = Math.max(0, Math.min(255, Math.round(base - 85 + s * amp * 0.85)));
          }
          rects += `<rect x="${c * 14}" y="${r * 14}" width="14" height="14" fill="rgb(${R},${G},${B})"/>`;
        }
      }
      return `<svg viewBox="0 0 112 112" width="104" height="104" style="border-radius:8px;border:1px solid var(--border);display:block;margin:0 auto;">${rects}</svg>`;
    }

    function render() {
      // 模拟模型置信度随 ε 与是否开启高斯平滑的变化
      const effectiveEps = smoothing ? eps * 0.28 : eps;
      const attackStrength = Math.min(1, effectiveEps / 0.035);
      const catProb = smoothing
        ? Math.max(0.18, 0.48 - attackStrength * 0.25)
        : Math.max(0.01, 0.64 * Math.pow(1 - attackStrength, 2.2));
      const fishProb = smoothing
        ? Math.min(0.65, 0.06 + attackStrength * 0.45)
        : Math.min(0.98, 0.04 + 0.94 * Math.pow(attackStrength, 0.85));
      const otherProb = Math.max(0.01, 1 - catProb - fishProb);
      const fooled = fishProb > catProb;

      const humanNotice = eps === 0
        ? "原图无任何扰动"
        : eps <= 0.04
          ? "👁️ 人眼几乎完全无法察觉（完美隐蔽！）"
          : eps <= 0.09
            ? "👀 仔细看有轻微彩色颗粒噪点"
            : "⚠️ 噪点已较明显，容易被人类识破";

      // L2 圆 vs L∞ 方块投影 SVG (复现课件 P55)
      const projSvg = normType === "linf"
        ? `
          <svg viewBox="0 0 150 120" width="140" height="110" style="font-family:var(--font-sans);">
            <rect x="35" y="25" width="70" height="70" fill="var(--primary-soft)" stroke="var(--primary)" stroke-width="2"/>
            <line x1="70" y1="60" x2="128" y2="14" stroke="var(--text-muted)" stroke-dasharray="3,3" stroke-width="1.5"/>
            <circle cx="70" cy="60" r="4.5" fill="var(--amber)"/>
            <circle cx="128" cy="14" r="5" fill="var(--primary)"/>
            <circle cx="105" cy="25" r="5" fill="var(--rose)"/>
            <text x="64" y="75" font-size="10" font-weight="700" fill="var(--text)">x⁰</text>
            <text x="131" y="22" font-size="10" font-weight="700" fill="var(--primary)">xᵗ</text>
            <text x="92" y="19" font-size="10" font-weight="800" fill="var(--rose)">fix(xᵗ)</text>
            <text x="70" y="112" text-anchor="middle" font-size="9.5" fill="var(--text-muted)">L∞ 边界：正方体截断</text>
          </svg>
        `
        : `
          <svg viewBox="0 0 150 120" width="140" height="110" style="font-family:var(--font-sans);">
            <circle cx="70" cy="60" r="37" fill="var(--teal-soft)" stroke="var(--teal)" stroke-width="2"/>
            <line x1="70" y1="60" x2="128" y2="18" stroke="var(--text-muted)" stroke-dasharray="3,3" stroke-width="1.5"/>
            <circle cx="70" cy="60" r="4.5" fill="var(--amber)"/>
            <circle cx="128" cy="18" r="5" fill="var(--primary)"/>
            <circle cx="100" cy="38" r="5" fill="var(--rose)"/>
            <text x="62" y="76" font-size="10" font-weight="700" fill="var(--text)">x⁰</text>
            <text x="131" y="26" font-size="10" font-weight="700" fill="var(--primary)">xᵗ</text>
            <text x="86" y="31" font-size="10" font-weight="800" fill="var(--rose)">fix(xᵗ)</text>
            <text x="70" y="112" text-anchor="middle" font-size="9.5" fill="var(--text-muted)">L₂ 边界：球面径向拉回</text>
          </svg>
        `;

      root.innerHTML = `
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
          <div class="pill-group" style="margin:0;">
            <button class="pill-btn ${normType === "linf" ? "active" : ""}" data-fnorm="linf">⬜ L∞ 范数约束（FGSM 标配）</button>
            <button class="pill-btn ${normType === "l2" ? "active" : ""}" data-fnorm="l2">⚪ L₂ 范数约束</button>
          </div>
          <button class="pill-btn ${smoothing ? "active" : ""}" id="fgsm-smooth-btn">
            ${smoothing ? "🛡️ 被动防御（平滑滤波）：已开启" : "🛡️ 开启被动防御（Smoothing 滤波）"}
          </button>
        </div>

        <div style="background:var(--bg-subtle);padding:12px 15px;border-radius:10px;border:1px solid var(--border);margin-bottom:12px;">
          <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.86rem;margin-bottom:6px;">
            <strong>🎚️ 扰动预算 ε = <span style="color:var(--rose);font-family:var(--font-mono);font-size:1rem;">${eps.toFixed(3)}</span></strong>
            <span style="font-size:0.8rem;color:var(--text-secondary);">${humanNotice}</span>
          </div>
          <input type="range" min="0" max="0.15" step="0.005" value="${eps}" id="fgsm-eps" style="width:100%;accent-color:var(--rose);"/>
        </div>

        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px;align-items:center;text-align:center;margin-bottom:14px;">
          <div>
            ${renderGrid("orig")}
            <div style="font-size:0.78rem;font-weight:700;margin-top:5px;">原图 x⁰ (Tiger Cat)</div>
          </div>
          <div>
            ${renderGrid("noise")}
            <div style="font-size:0.78rem;font-weight:700;margin-top:5px;color:var(--rose);">+ ε · sign(∇L) ${smoothing ? "(被平滑削弱)" : ""}</div>
          </div>
          <div>
            ${renderGrid("adv")}
            <div style="font-size:0.78rem;font-weight:700;margin-top:5px;color:${fooled ? "var(--rose)" : "var(--green)"};">
              对抗图 x' → ${fooled ? "Star Fish ❌" : "Tiger Cat ✅"}
            </div>
          </div>
          <div style="display:flex;flex-direction:column;align-items:center;">
            ${projSvg}
          </div>
        </div>

        <div style="background:var(--bg-elevated);padding:12px 14px;border-radius:10px;border:1px solid var(--border);">
          <div style="font-size:0.84rem;font-weight:700;margin-bottom:8px;">
            ResNet-50 预测概率分布（定向攻击目标：Tiger Cat → Star Fish）
          </div>
          ${[
            { name: "🐱 Tiger Cat（真实类别）", val: catProb, col: "var(--green)" },
            { name: "⭐ Star Fish（攻击目标）", val: fishProb, col: "var(--rose)" },
            { name: "📦 其他类别", val: otherProb, col: "var(--text-muted)" }
          ].map((row) => `
            <div style="display:grid;grid-template-columns:165px 1fr 56px;align-items:center;gap:10px;margin-bottom:6px;font-size:0.83rem;">
              <span>${row.name}</span>
              <div style="background:var(--bg-subtle);height:12px;border-radius:999px;overflow:hidden;border:1px solid var(--border);">
                <div style="width:${(row.val * 100).toFixed(1)}%;height:100%;background:${row.col};transition:width 0.18s;"></div>
              </div>
              <span style="font-family:var(--font-mono);font-weight:700;text-align:right;color:${row.col};">${(row.val * 100).toFixed(1)}%</span>
            </div>
          `).join("")}
          <div style="margin-top:8px;font-size:0.81rem;color:var(--text-secondary);">
            ${smoothing
              ? "🛡️ <strong>被动防御观察（对应 P69–P70）</strong>：高斯平滑打乱了精密构造的高频对抗噪声，让 Tiger Cat 置信度回升（但注意：原图干净样本的置信度也会略有下降，从 0.64 降到 ~0.45！）"
              : fooled
                ? "🚨 <strong>攻击得手！</strong>仅需极小的 ε ≈ 0.03，肉眼看依然是一只可爱的橘猫，但 ResNet-50 已经以极高置信度把它判成了海星！"
                : "👉 把上方 ε 滑块慢慢往右拖到 0.03，亲眼见证分类结果瞬间翻转！"
            }
          </div>
        </div>
      `;

      document.getElementById("fgsm-eps").addEventListener("input", (e) => {
        eps = Number(e.target.value);
        render();
      });
      root.querySelectorAll("[data-fnorm]").forEach((b) => {
        b.addEventListener("click", () => {
          normType = b.dataset.fnorm;
          render();
        });
      });
      document.getElementById("fgsm-smooth-btn").addEventListener("click", () => {
        smoothing = !smoothing;
        render();
      });
    }

    render();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initGnnMessagePassingLab();
    initLaplacianLab();
    initGcnNormLab();
    initLimeSaliencyLab();
    initKdTempLab();
    initDepthwiseConvLab();
    initFgsmAttackLab();
  });
})();
