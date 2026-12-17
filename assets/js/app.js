/* ==========================================================================
   大数据与人工智能 · 交互式教材公共运行引擎
   零外部依赖、零 CORS 限制，双击本地 HTML 文件即可运行
   ========================================================================== */

(function () {
  const CHAPTERS = [
    { id: "home", num: "总览", title: "全书脉络与演进地图", href: "index.html", ready: true, arc: "导读" },
    { id: "chap01", num: "Chap 1", title: "神经网络基础与训练技巧", href: "chapters/chap01.html", ready: true, arc: "基础与生成" },
    { id: "chap02", num: "Chap 2", title: "CNN 卷积神经网络", href: "chapters/chap02.html", ready: true, arc: "基础与生成" },
    { id: "chap03", num: "Chap 3", title: "GAN 生成对抗网络", href: "chapters/chap03.html", ready: true, arc: "基础与生成" },
    { id: "chap04", num: "Chap 4", title: "RNN 与 LSTM 循环网络", href: "chapters/chap04.html", ready: true, arc: "序列与大模型" },
    { id: "chap05", num: "Chap 5", title: "Attention 与 Transformer", href: "chapters/chap05.html", ready: true, arc: "序列与大模型" },
    { id: "chap06", num: "Chap 6", title: "ELMo、BERT 与 GPT", href: "chapters/chap06.html", ready: true, arc: "序列与大模型" },
    { id: "chap07", num: "Chap 7", title: "Fine-tuning 与 Prompt", href: "chapters/chap07.html", ready: true, arc: "序列与大模型" },
    { id: "chap09", num: "Chap 9", title: "GNN 图神经网络", href: "chapters/chap09.html", ready: true, arc: "非欧与可信AI" },
    { id: "chap10", num: "Chap 10", title: "可解释性、压缩性与安全性", href: "chapters/chap10.html", ready: true, arc: "非欧与可信AI" },
    { id: "chap11", num: "Chap 11", title: "无监督学习（降维与 VAE）", href: "chapters/chap11.html", ready: true, arc: "少标签范式" },
    { id: "chap12", num: "Chap 12", title: "自监督学习（MAE 与对比）", href: "chapters/chap12.html", ready: true, arc: "少标签范式" },
    { id: "chap13", num: "Chap 13", title: "半监督学习", href: "chapters/chap13.html", ready: true, arc: "少标签范式" },
    { id: "diffusion", num: "Diffusion", title: "扩散模型（新版 Chap 11）", href: "chapters/diffusion.html", ready: true, arc: "扩散生成" }
  ];

  const isSubPage = document.body.dataset.root === "..";
  const prefix = isSubPage ? "../" : "";
  const currentPageId = document.body.dataset.page || "home";

  /* 1. 渲染侧边栏导航 + 本章目录 */
  function buildSidebar() {
    const sidebar = document.getElementById("sidebar");
    if (!sidebar) return;

    let html = `<div class="sidebar-section-title">全书章节（13 讲）</div><ul class="nav-list">`;
    CHAPTERS.forEach((ch) => {
      const isCurrent = ch.id === currentPageId;
      const cls = `nav-link ${isCurrent ? "active" : ""} ${ch.ready ? "" : "upcoming"}`;
      const pill = ch.id === "home"
        ? ""
        : ch.ready
          ? `<span class="nav-pill ready">已完稿</span>`
          : `<span class="nav-pill soon">待生成</span>`;

      if (ch.ready) {
        html += `<li class="nav-item"><a class="${cls}" href="${prefix}${ch.href}"><span><strong>${ch.num}</strong> ${ch.title}</span>${pill}</a>`;
      } else {
        html += `<li class="nav-item"><span class="${cls}" title="验收样章后批量生成"><span><strong>${ch.num}</strong> ${ch.title}</span>${pill}</span>`;
      }

      if (isCurrent && ch.id !== "home") {
        html += `<ul class="toc-sublist" id="page-toc"></ul>`;
      }
      html += `</li>`;
    });
    html += `</ul>`;

    html += `
      <div class="sidebar-section-title">阅读提示</div>
      <div style="font-size:0.8rem;color:var(--text-muted);padding:0 10px;line-height:1.6;">
        • 虚线下划线英文可<strong>悬停/点击</strong>看中文释义<br>
        • 点击任意课件图可<strong>全屏放大</strong><br>
        • 顶部一键切换<strong>精读 / 考前速通</strong>
      </div>
    `;

    sidebar.innerHTML = html;

    // 填充当前页 H2 目录
    const tocEl = document.getElementById("page-toc");
    if (tocEl) {
      const headings = document.querySelectorAll("main h2[id]");
      tocEl.innerHTML = Array.from(headings).map((h) => {
        const cleanTitle = h.dataset.toc || h.textContent.replace(/^\d+\.\d*\s*/, "").trim();
        return `<li><a href="#${h.id}">${cleanTitle}</a></li>`;
      }).join("");
      setupScrollSpy(headings, tocEl);
    }
  }

  function setupScrollSpy(headings, tocEl) {
    const links = Array.from(tocEl.querySelectorAll("a"));
    if (!links.length) return;
    const onScroll = () => {
      let currentId = headings[0]?.id;
      const scrollPos = window.scrollY + 115;
      for (const h of headings) {
        if (h.offsetTop <= scrollPos) currentId = h.id;
      }
      links.forEach((a) => {
        a.classList.toggle("active", a.getAttribute("href") === `#${currentId}`);
      });
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  /* 2. 主题切换（浅色/深色） */
  function safeGetStorage(key, fallback) {
    try { return localStorage.getItem(key) || fallback; } catch (_) { return fallback; }
  }
  function safeSetStorage(key, val) {
    try { localStorage.setItem(key, val); } catch (_) {}
  }

  function initTheme() {
    const saved = safeGetStorage("ai_textbook_theme", "light");
    applyTheme(saved);
    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.addEventListener("click", () => {
        const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
        applyTheme(next);
        safeSetStorage("ai_textbook_theme", next);
      });
    }
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    const btn = document.getElementById("theme-toggle");
    if (btn) btn.textContent = theme === "dark" ? "☀️ 浅色" : "🌙 深色";
  }

  /* 3. 精读 / 考前速通模式切换 */
  function initReadMode() {
    const saved = safeGetStorage("ai_textbook_mode", "deep");
    applyReadMode(saved);
    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.mode;
        applyReadMode(mode);
        safeSetStorage("ai_textbook_mode", mode);
      });
    });
  }

  function applyReadMode(mode) {
    document.body.classList.toggle("cram-mode", mode === "cram");
    document.querySelectorAll(".mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === mode);
    });
  }

  /* 4. 移动端侧边栏开关 */
  function initMobileMenu() {
    const btn = document.getElementById("menu-btn");
    const sidebar = document.getElementById("sidebar");
    if (!btn || !sidebar) return;
    btn.addEventListener("click", () => sidebar.classList.toggle("open"));
    sidebar.addEventListener("click", (e) => {
      if (e.target.tagName === "A") sidebar.classList.remove("open");
    });
  }

  /* 5. 阅读进度条 */
  function initProgressBar() {
    const bar = document.getElementById("reading-progress");
    if (!bar) return;
    const update = () => {
      const h = document.documentElement;
      const max = h.scrollHeight - h.clientHeight;
      const pct = max > 0 ? Math.min(100, Math.max(0, (window.scrollY / max) * 100)) : 0;
      bar.style.width = pct + "%";
    };
    window.addEventListener("scroll", update, { passive: true });
    update();
  }

  /* 6. 双语术语悬浮词典 */
  function initGlossary() {
    const dict = window.TEXTBOOK_GLOSSARY || {};
    const tip = document.createElement("div");
    tip.className = "glossary-tooltip";
    document.body.appendChild(tip);

    let activeEl = null;

    function show(el) {
      const key = el.dataset.term;
      const entry = dict[key];
      if (!entry) return;
      activeEl = el;
      tip.innerHTML = `
        <div class="gt-head">
          <span>${entry.en}</span>
          <span class="gt-zh">${entry.zh}</span>
        </div>
        <div>${entry.def}</div>
        ${entry.tip ? `<div class="gt-tip">💡 ${entry.tip}</div>` : ""}
      `;
      tip.classList.add("visible");

      const rect = el.getBoundingClientRect();
      const tipW = 330;
      let left = rect.left + rect.width / 2 - tipW / 2;
      left = Math.max(12, Math.min(window.innerWidth - tipW - 12, left));
      let top = rect.bottom + 8;
      if (top + 170 > window.innerHeight) {
        top = Math.max(70, rect.top - tip.offsetHeight - 10);
      }
      tip.style.left = left + "px";
      tip.style.top = top + "px";
    }

    function hide() {
      activeEl = null;
      tip.classList.remove("visible");
    }

    document.addEventListener("mouseover", (e) => {
      const term = e.target.closest(".term[data-term]");
      if (term) show(term);
    });
    document.addEventListener("mouseout", (e) => {
      const term = e.target.closest(".term[data-term]");
      if (term && term === activeEl) hide();
    });
    document.addEventListener("click", (e) => {
      const term = e.target.closest(".term[data-term]");
      if (term) {
        e.stopPropagation();
        if (activeEl === term && tip.classList.contains("visible")) hide();
        else show(term);
      } else {
        hide();
      }
    });
  }

  /* 7. 图片点击放大 Lightbox */
  function initLightbox() {
    const lb = document.createElement("div");
    lb.className = "lightbox";
    lb.innerHTML = `<div class="lightbox-inner"><img alt="" /><div class="lightbox-cap"></div></div>`;
    document.body.appendChild(lb);

    const imgEl = lb.querySelector("img");
    const capEl = lb.querySelector(".lightbox-cap");

    document.addEventListener("click", (e) => {
      const img = e.target.closest(".figure-stage img");
      if (!img) return;
      imgEl.src = img.src;
      const fig = img.closest(".figure-card");
      const cap = fig ? fig.querySelector(".figure-caption")?.textContent : img.alt;
      capEl.textContent = cap || "";
      lb.classList.add("open");
    });

    lb.addEventListener("click", () => lb.classList.remove("open"));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") lb.classList.remove("open");
    });
  }

  /* 8. 互动自测题评分逻辑 */
  function initQuizzes() {
    const items = document.querySelectorAll(".quiz-item[data-answer]");
    if (!items.length) return;
    let answered = 0;
    let correct = 0;

    const scoreEl = document.getElementById("quiz-score");
    const updateScore = () => {
      if (scoreEl) {
        scoreEl.textContent = `已完成 ${answered} / ${items.length} 题 · 正确 ${correct} 题`;
      }
    };
    updateScore();

    items.forEach((item) => {
      const ans = item.dataset.answer;
      const opts = item.querySelectorAll(".quiz-opt");
      const explain = item.querySelector(".quiz-explain");
      opts.forEach((btn) => {
        btn.addEventListener("click", () => {
          if (item.dataset.done === "1") return;
          item.dataset.done = "1";
          answered++;
          const picked = btn.dataset.val;
          opts.forEach((o) => {
            o.disabled = true;
            if (o.dataset.val === ans) o.classList.add("correct");
          });
          if (picked === ans) {
            correct++;
          } else {
            btn.classList.add("wrong");
          }
          if (explain) explain.classList.add("show");
          updateScore();
        });
      });
    });

    const resetBtn = document.getElementById("quiz-reset");
    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        answered = 0;
        correct = 0;
        items.forEach((item) => {
          delete item.dataset.done;
          item.querySelectorAll(".quiz-opt").forEach((o) => {
            o.disabled = false;
            o.classList.remove("correct", "wrong");
          });
          item.querySelector(".quiz-explain")?.classList.remove("show");
        });
        updateScore();
      });
    }
  }

  /* 9. 离线 KaTeX 数学公式渲染 */
  function initKaTeX() {
    if (typeof window.renderMathInElement === "function") {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\[", right: "\\]", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\(", right: "\\)", display: false }
        ],
        throwOnError: false
      });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    buildSidebar();
    initTheme();
    initReadMode();
    initMobileMenu();
    initProgressBar();
    initGlossary();
    initLightbox();
    initQuizzes();
    initKaTeX();
  });
})();
