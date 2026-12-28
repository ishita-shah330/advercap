/**
 * AdverCAP Embeddable Widget (matches UML Class Diagram: Widget.load / Widget.refresh)
 * Usage on any website:
 *   <div class="advercap-widget" data-site-key="YOUR_SITE_KEY"></div>
 *   <script src="http://localhost:5000/static/widget.js" defer></script>
 */
(function (global) {
  "use strict";

  function detectScriptOrigin() {
    const scripts = document.getElementsByTagName("script");
    for (let i = scripts.length - 1; i >= 0; i--) {
      const src = scripts[i].src || "";
      if (src.includes("widget.js")) {
        try {
          return new URL(src).origin;
        } catch (_) {
          break;
        }
      }
    }
    return window.location.origin;
  }

  class AdverCapWidget {
    constructor(container, options = {}) {
      this.container =
        typeof container === "string" ? document.querySelector(container) : container;
      if (!this.container) {
        throw new Error("AdverCapWidget: container element not found.");
      }

      this.siteKey = options.siteKey || this.container.dataset.siteKey || "";
      this.apiBase = (options.apiBase || this.container.dataset.apiBase || detectScriptOrigin()).replace(
        /\/+$/,
        ""
      );
      this.challengeId = "";
      this._buildUI();
    }

    _buildUI() {
      this.container.innerHTML = "";
      this.container.classList.add("advercap-box");

      const header = document.createElement("div");
      header.className = "advercap-header";
      header.innerHTML = `
        <span class="advercap-brand">Adver<strong>CAP</strong> Security Check</span>
        <span class="advercap-meta" data-role="meta">Initializing...</span>
      `;

      const visualRow = document.createElement("div");
      visualRow.className = "advercap-visual-row";

      this.imgEl = document.createElement("img");
      this.imgEl.className = "advercap-img";
      this.imgEl.alt = "Adversarial CAPTCHA Challenge";

      this.refreshBtn = document.createElement("button");
      this.refreshBtn.type = "button";
      this.refreshBtn.className = "advercap-refresh";
      this.refreshBtn.title = "Get new CAPTCHA image";
      this.refreshBtn.textContent = "↻ Refresh";
      this.refreshBtn.addEventListener("click", () => this.refresh());

      visualRow.appendChild(this.imgEl);
      visualRow.appendChild(this.refreshBtn);

      this.hiddenIdEl = document.createElement("input");
      this.hiddenIdEl.type = "hidden";
      this.hiddenIdEl.name = "advercap_challenge_id";

      this.answerEl = document.createElement("input");
      this.answerEl.type = "text";
      this.answerEl.name = "advercap_answer";
      this.answerEl.className = "advercap-input";
      this.answerEl.placeholder = "Type the characters shown above";
      this.answerEl.autocomplete = "off";
      this.answerEl.required = true;

      this.statusEl = document.createElement("div");
      this.statusEl.className = "advercap-status";

      this.metaEl = header.querySelector('[data-role="meta"]');

      this.container.appendChild(header);
      this.container.appendChild(visualRow);
      this.container.appendChild(this.hiddenIdEl);
      this.container.appendChild(this.answerEl);
      this.container.appendChild(this.statusEl);
    }

    async load() {
      if (!this.siteKey) {
        this._setError("Missing data-site-key on widget.");
        return;
      }

      this.refreshBtn.disabled = true;
      this.metaEl.textContent = "Generating FGSM...";
      this.statusEl.textContent = "";
      this.statusEl.className = "advercap-status";

      try {
        const res = await fetch(`${this.apiBase}/api/generate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ site_key: this.siteKey }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          this._setError(data.detail || data.error || "Failed to load CAPTCHA.");
          return;
        }

        this.challengeId = data.challenge_id;
        this.hiddenIdEl.value = data.challenge_id;
        this.imgEl.src = data.image;
        this.answerEl.value = "";
        const botState = data.bot_blinded ? "OCR Fooled" : "Max Eps";
        this.metaEl.textContent = `ε=${data.epsilon} · ${botState}`;
      } catch (err) {
        this._setError("Network error reaching AdverCAP server.");
      } finally {
        this.refreshBtn.disabled = false;
      }
    }

    refresh() {
      return this.load();
    }

    _setError(msg) {
      this.metaEl.textContent = "Unavailable";
      this.statusEl.textContent = msg;
      this.statusEl.className = "advercap-status advercap-error";
    }
  }

  function initAllWidgets() {
    const nodes = document.querySelectorAll(".advercap-widget");
    nodes.forEach((el) => {
      if (!el._adverCapInstance) {
        const instance = new AdverCapWidget(el);
        el._adverCapInstance = instance;
        instance.load();
      }
    });
  }

  global.AdverCapWidget = AdverCapWidget;
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAllWidgets);
  } else {
    initAllWidgets();
  }
})(window);
