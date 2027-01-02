/**
 * AdverCAP Embeddable Widget (matches UML Class Diagram: Widget.load / Widget.refresh)
 * Frontend submits only public site_key + challenge_id + answer to /api/verify to obtain
 * a short-lived signed verification_token; the customer server validates that token via
 * /api/siteverify with its private secret_key.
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

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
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
      this.verificationToken = "";
      this._verifying = false;
      this._buildUI();
      this._bindFormSubmit();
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

      this.hiddenTokenEl = document.createElement("input");
      this.hiddenTokenEl.type = "hidden";
      this.hiddenTokenEl.name = "advercap_verification_token";

      this.answerEl = document.createElement("input");
      this.answerEl.type = "text";
      this.answerEl.name = "advercap_answer";
      this.answerEl.className = "advercap-input";
      this.answerEl.placeholder = "Type the characters shown above";
      this.answerEl.autocomplete = "off";
      this.answerEl.required = true;
      this.answerEl.addEventListener("input", () => {
        this.verificationToken = "";
        this.hiddenTokenEl.value = "";
      });

      this.statusEl = document.createElement("div");
      this.statusEl.className = "advercap-status";

      this.metaEl = header.querySelector('[data-role="meta"]');

      this.container.appendChild(header);
      this.container.appendChild(visualRow);
      this.container.appendChild(this.hiddenIdEl);
      this.container.appendChild(this.hiddenTokenEl);
      this.container.appendChild(this.answerEl);
      this.container.appendChild(this.statusEl);
    }

    _bindFormSubmit() {
      const form = this.container.closest("form");
      if (!form) return;

      form.addEventListener("submit", async (evt) => {
        if (this.hiddenTokenEl.value) {
          return;
        }
        evt.preventDefault();
        if (this._verifying) return;

        const submitBtn = form.querySelector('button[type="submit"], input[type="submit"]');
        const origLabel = submitBtn ? submitBtn.textContent : "";
        if (submitBtn) {
          submitBtn.disabled = true;
          submitBtn.textContent = "Verifying CAPTCHA...";
        }

        const ok = await this.verify();
        if (submitBtn) {
          submitBtn.disabled = false;
          submitBtn.textContent = origLabel;
        }
        if (ok) {
          HTMLFormElement.prototype.submit.call(form);
        }
      });
    }

    async _fetchWithTimeout(url, bodyObj, timeoutMs) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      try {
        return await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(bodyObj),
          signal: controller.signal,
        });
      } finally {
        clearTimeout(timer);
      }
    }

    async load() {
      if (!this.siteKey) {
        this._setError("Missing data-site-key on widget.");
        return;
      }

      this.verificationToken = "";
      this.hiddenTokenEl.value = "";
      this.refreshBtn.disabled = true;
      this.metaEl.textContent = "Generating MI-FGSM...";
      this.statusEl.textContent = "";
      this.statusEl.className = "advercap-status";

      const coldStartHintTimer = setTimeout(() => {
        if (this.refreshBtn.disabled) {
          this.metaEl.textContent = "Waking server...";
          this.statusEl.textContent = "Server is waking up from idle (cold start) — retrying automatically...";
        }
      }, 2500);

      const maxAttempts = 3;
      try {
        for (let attempt = 1; attempt <= maxAttempts; attempt++) {
          try {
            const res = await this._fetchWithTimeout(
              `${this.apiBase}/api/generate`,
              { site_key: this.siteKey },
              25000
            );
            const data = await res.json().catch(() => ({}));

            if ((res.status === 502 || res.status === 503 || res.status === 504) && attempt < maxAttempts) {
              this.metaEl.textContent = `Waking (${attempt}/${maxAttempts})...`;
              await sleep(2000 * attempt);
              continue;
            }

            if (!res.ok || !data.ok) {
              this._setError(data.detail || data.error || "Failed to load CAPTCHA.");
              return;
            }

            this.challengeId = data.challenge_id;
            this.hiddenIdEl.value = data.challenge_id;
            this.imgEl.src = data.image;
            this.answerEl.value = "";
            this.statusEl.textContent = `Expires in ${data.expires_in || 60}s (single-use)`;
            this.statusEl.className = "advercap-status muted";
            const botState = data.bot_blinded ? "OCR Fooled" : "Protected";
            this.metaEl.textContent = `ε=${data.epsilon} · ${botState}`;
            return;
          } catch (_) {
            if (attempt < maxAttempts) {
              this.metaEl.textContent = `Retrying (${attempt}/${maxAttempts})...`;
              this.statusEl.textContent = "Waking AdverCAP server, please wait...";
              await sleep(2000 * attempt);
              continue;
            }
            this._setError("Server unreachable or still waking up. Click ↻ Refresh to try again.");
            return;
          }
        }
      } finally {
        clearTimeout(coldStartHintTimer);
        this.refreshBtn.disabled = false;
      }
    }

    async verify() {
      const answer = (this.answerEl.value || "").trim();
      if (!this.challengeId || !answer) {
        this._setError("Please enter the CAPTCHA characters.");
        return false;
      }

      this._verifying = true;
      this.statusEl.textContent = "Checking CAPTCHA...";
      this.statusEl.className = "advercap-status muted";

      try {
        const res = await this._fetchWithTimeout(
          `${this.apiBase}/api/verify`,
          {
            site_key: this.siteKey,
            challenge_id: this.challengeId,
            answer: answer,
          },
          20000
        );
        const data = await res.json().catch(() => ({}));
        if (res.ok && data.ok && data.success && data.verification_token) {
          this.verificationToken = data.verification_token;
          this.hiddenTokenEl.value = data.verification_token;
          this.statusEl.textContent = "Verified — submitting form...";
          this.statusEl.className = "advercap-status";
          return true;
        }

        const reason = data.expired
          ? "Challenge expired (60s TTL). Loading a new one..."
          : "Incorrect CAPTCHA. Loading a new challenge...";
        await this.load();
        this._setError(reason);
        return false;
      } catch (_) {
        this._setError("Verification request failed. Please try again.");
        return false;
      } finally {
        this._verifying = false;
      }
    }

    refresh() {
      return this.load();
    }

    _setError(msg) {
      this.metaEl.textContent = "Action needed";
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
