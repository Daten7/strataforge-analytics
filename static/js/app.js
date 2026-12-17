/**
 * Main frontend controller for the Data Science Workbench.
 * Manages: Navigation, First-Visit Quick Guide, Local File Upload & Sample Loading,
 * 4-Layer Validation Display, 62-Model Explorer, Live Contract Validation,
 * Model Execution, Scientific Charts, and Multi-Format Downloads.
 */
(function () {
  const STATE = {
    meta: null,
    catalog: null,
    governance: null,
    dataset: null,
    selectedCategory: "all",
    selectedModelId: null,
    currentConfig: {},
    currentParams: {},
    lastRun: null,
    guideStep: 0,
    user: null,
    appLoaded: false,
  };

  const GUIDE_STEPS = [
    {
      title: "1. Input Any Local Dataset",
      body: `<p>Select a file from your computer or drag and drop it onto the Workbench. We support <strong>.csv, .tsv, .xlsx, .xls, .json, .parquet, .docx, .pdf, .txt, .sqlite</strong>, and even <strong>Python/pandas (.py)</strong> scripts (safely parsed without executing code).</p>
             <p>Not ready with your own file? Pick any of the <strong>7 built-in sample datasets</strong> on the right to explore immediately.</p>`,
    },
    {
      title: "2. Automatic 4-Layer File & Model Validation",
      body: `<p>Before running any algorithm, the platform inspects <strong>both file extension and internal content</strong>, scores Data Readiness (0–100), flags suspected PII/privacy columns, and tells you upfront whether your file can be applied to <strong>any model at all</strong>.</p>
             <p>Every model is badged as <strong>Ready</strong> or <strong>Incompatible</strong> with clear explanations.</p>`,
    },
    {
      title: "3. Choose from 11 Classifications & 62 Models",
      body: `<p>Browse Regression, Classification, Clustering, Dimensionality Reduction, Anomaly Detection, Time Series, Statistics &amp; Econometrics, NLP, Association Rules, Survival Analysis, and AutoML Benchmark Arenas.</p>
             <p>All supervised pipelines enforce <strong>Leakage Guard</strong> (fit scaling/imputation strictly on training folds) and chronological splits for time series.</p>`,
    },
    {
      title: "4. Inspect Explainability & Download Outputs",
      body: `<p>Every completed run shows plain-English interpretation, crisp charts, feature drivers, a Leakage Audit, and a standardized <strong>Model Card</strong>.</p>
             <p>Download your results as <strong>.csv</strong>, <strong>.html report</strong>, <strong>.json</strong>, <strong>Model Card (.md)</strong>, <strong>reproducible Python code (.py)</strong>, or a ready-to-run <strong>Reproducibility Bundle (.zip)</strong> with the code and its data. You retain 100% ownership of your data, and can wipe it anytime via <strong>Purge Data</strong> (signing out wipes it too).</p>`,
    },
  ];

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToast(msg) {
    const t = $("toast");
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => {
      t.hidden = true;
    }, 3400);
  }

  function setWorkflowStep(activeStep) {
    for (let i = 1; i <= 4; i++) {
      const chip = $(`step-chip-${i}`);
      chip.classList.remove("is-current", "is-done");
      if (i < activeStep) chip.classList.add("is-done");
      else if (i === activeStep) chip.classList.add("is-current");
    }
  }

  function switchNav(viewName) {
    if (viewName === "admin") loadAdmin();
    document.querySelectorAll(".nav-tab").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.nav === viewName);
    });
    document.querySelectorAll(".view-section").forEach((s) => {
      s.classList.toggle("is-active", s.id === `view-${viewName}`);
    });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // ==================== FIRST-VISIT QUICK GUIDE ====================
  function renderGuideStep() {
    const step = GUIDE_STEPS[STATE.guideStep];
    $("guide-step-indicator").textContent = `Step ${STATE.guideStep + 1} of ${GUIDE_STEPS.length}`;
    $("guide-modal-title").textContent = step.title;
    $("guide-modal-body").innerHTML = step.body;
    $("btn-guide-prev").disabled = STATE.guideStep === 0;
    $("btn-guide-next").textContent =
      STATE.guideStep === GUIDE_STEPS.length - 1 ? "Start Using Workbench" : "Next Step";
  }

  function openGuide() {
    STATE.guideStep = 0;
    $("guide-dont-show").checked = localStorage.getItem("ds_hide_guide") === "1";
    renderGuideStep();
    $("guide-modal").hidden = false;
  }

  function closeGuide() {
    if ($("guide-dont-show").checked) {
      localStorage.setItem("ds_hide_guide", "1");
    } else {
      localStorage.removeItem("ds_hide_guide");
    }
    $("guide-modal").hidden = true;
  }

  // ==================== BOOTSTRAP DATA ====================
  // ==================== SIGN-IN & ACCOUNT ====================
  // Every API call goes through fetch; if the sign-in has ended (expired, signed out
  // elsewhere, account disabled) show the sign-in screen instead of failing silently.
  const nativeFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const resp = await nativeFetch(input, init);
    const url = String((input && input.url) || input);
    if (url.startsWith("/api/") && !url.startsWith("/api/auth/")) {
      if (resp.status === 401) {
        showLogin("Your session has ended. Please sign in again.");
      } else if (resp.status === 403) {
        const body = await resp.clone().json().catch(() => null);
        if (body && body.code === "password_change_required") showPasswordForm(true);
      }
    }
    return resp;
  };

  function showAuthError(id, msg) {
    const el = $(id);
    el.textContent = msg || "";
    el.hidden = !msg;
  }

  function showLogin(message) {
    document.body.classList.add("is-locked");
    $("password-form").hidden = true;
    $("register-form").hidden = true;
    $("login-form").hidden = false;
    showAuthError("login-error", message || "");
    $("login-password").value = "";
    setTimeout(() => ($("login-username").value ? $("login-password") : $("login-username")).focus(), 0);
  }

  function showRegister() {
    document.body.classList.add("is-locked");
    $("login-form").hidden = true;
    $("password-form").hidden = true;
    $("register-form").hidden = false;
    showAuthError("register-error", "");
    setTimeout(() => $("reg-username").focus(), 0);
  }

  async function submitRegister(e) {
    e.preventDefault();
    const password = $("reg-password").value;
    if (password.length < 12) return showAuthError("register-error", "The password must be at least 12 characters long.");
    if (password !== $("reg-confirm").value) return showAuthError("register-error", "The two passwords do not match.");
    const btn = $("btn-register");
    btn.disabled = true;
    showAuthError("register-error", "");
    try {
      const resp = await fetch("/api/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: $("reg-username").value.trim(), password }),
      });
      const data = await safeJson(resp);
      ["reg-password", "reg-confirm"].forEach((id) => ($(id).value = ""));
      if (STATE.appLoaded) {
        window.location.reload();
        return;
      }
      await enterApp(data);
      showToast(`Welcome, ${data.username}! Your account is ready.`);
    } catch (err) {
      showAuthError("register-error", err.message);
    } finally {
      btn.disabled = false;
    }
  }

  function showPasswordForm(forced) {
    document.body.classList.add("is-locked");
    $("login-form").hidden = true;
    $("register-form").hidden = true;
    $("password-form").hidden = false;
    $("password-form").dataset.forced = forced ? "1" : "";
    $("password-form-title").textContent = forced ? "Choose a new password" : "Change your password";
    $("password-form-lead").textContent = forced
      ? "Your password was set by an administrator or generated for you. Choose your own to continue."
      : "Other devices signed in to this account will be signed out.";
    $("btn-password-cancel").hidden = forced;
    $("pw-username").value = STATE.user ? STATE.user.username : "";
    ["pw-current", "pw-new", "pw-confirm"].forEach((id) => ($(id).value = ""));
    showAuthError("password-error", "");
    setTimeout(() => $("pw-current").focus(), 0);
  }

  function renderUserChip() {
    const u = STATE.user;
    $("user-chip").innerHTML = `${escapeHtml(u.username)}${u.role === "admin" ? '<span class="role-tag">admin</span>' : ""}`;
    $("nav-admin").hidden = u.role !== "admin";
  }

  async function enterApp(user) {
    STATE.user = user;
    if (user.must_change_password) {
      showPasswordForm(true);
      return;
    }
    renderUserChip();
    document.body.classList.remove("is-locked");
    if (!STATE.appLoaded) {
      STATE.appLoaded = true;
      await loadAppData();
    }
  }

  async function submitLogin(e) {
    e.preventDefault();
    const btn = $("btn-login");
    btn.disabled = true;
    showAuthError("login-error", "");
    try {
      const resp = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: $("login-username").value.trim(), password: $("login-password").value }),
      });
      const data = await safeJson(resp);
      $("login-password").value = "";
      if (STATE.appLoaded) {
        // Signing in again after a session ended: the old session's data is gone, so start clean
        window.location.reload();
        return;
      }
      await enterApp(data);
    } catch (err) {
      showAuthError("login-error", err.message);
      $("login-password").select();
    } finally {
      btn.disabled = false;
    }
  }

  async function submitPasswordChange(e) {
    e.preventDefault();
    const current = $("pw-current").value;
    const next = $("pw-new").value;
    if (next.length < 12) return showAuthError("password-error", "The new password must be at least 12 characters long.");
    if (next !== $("pw-confirm").value) return showAuthError("password-error", "The two new passwords do not match.");
    const btn = $("btn-change-password");
    btn.disabled = true;
    try {
      const resp = await fetch("/api/auth/change-password", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ current_password: current, new_password: next }),
      });
      const data = await safeJson(resp);
      ["pw-current", "pw-new", "pw-confirm"].forEach((id) => ($(id).value = ""));
      await enterApp(data);
      showToast("Password changed.");
    } catch (err) {
      showAuthError("password-error", err.message);
    } finally {
      btn.disabled = false;
    }
  }

  async function signOut() {
    try {
      await fetch("/api/auth/logout", { method: "POST" });
    } finally {
      window.location.reload();
    }
  }

  function bindAuthEvents() {
    $("login-form").addEventListener("submit", submitLogin);
    $("register-form").addEventListener("submit", submitRegister);
    $("btn-show-register").addEventListener("click", showRegister);
    $("btn-show-login").addEventListener("click", () => showLogin(""));
    $("password-form").addEventListener("submit", submitPasswordChange);
    $("btn-password-signout").addEventListener("click", signOut);
    $("btn-password-cancel").addEventListener("click", () => {
      if (STATE.user && !STATE.user.must_change_password) document.body.classList.remove("is-locked");
    });
    $("btn-logout").addEventListener("click", signOut);
    $("btn-account").addEventListener("click", () => showPasswordForm(false));
    $("admin-create-form").addEventListener("submit", createAccount);
    $("btn-admin-refresh").addEventListener("click", loadAdmin);
    $("admin-users-table").addEventListener("click", onAdminAction);
  }

  // ==================== ADMINISTRATION (Users & Audit) ====================
  function showSecret(text, password) {
    const box = $("admin-secret");
    box.innerHTML = `${escapeHtml(text)} One-time password: <code>${escapeHtml(password)}</code>
      <br><span class="field-hint">Shown only once. The person must choose their own password at first sign-in.</span>`;
    box.hidden = false;
  }

  function fmtTime(iso) {
    if (!iso) return "never";
    const d = new Date(iso);
    return isNaN(d) ? iso : d.toLocaleString();
  }

  async function loadAdmin() {
    if (!STATE.user || STATE.user.role !== "admin") return;
    try {
      const [usersRes, auditRes] = await Promise.all([fetch("/api/admin/users"), fetch("/api/admin/audit?limit=200")]);
      const users = (await safeJson(usersRes)).users;
      const events = (await safeJson(auditRes)).events;
      $("admin-users-table").innerHTML =
        `<thead><tr><th>Username</th><th>Role</th><th>Status</th><th>Last sign-in</th><th>Created</th><th>Signed in</th><th>Actions</th></tr></thead><tbody>` +
        users
          .map((u) => {
            const self = u.username === STATE.user.username;
            const name = escapeHtml(u.username);
            const status = !u.active
              ? '<span class="badge badge-fail">Disabled</span>'
              : u.must_change_password
              ? '<span class="badge badge-warn">Must set password</span>'
              : '<span class="badge badge-pass">Active</span>';
            return `<tr>
              <td><strong>${name}</strong>${self ? " (you)" : ""}</td>
              <td>${u.role === "admin" ? "Administrator" : "User"}</td>
              <td>${status}</td>
              <td>${escapeHtml(fmtTime(u.last_login_at))}</td>
              <td>${escapeHtml(fmtTime(u.created_at))}${u.created_by ? ` by ${escapeHtml(u.created_by)}` : ""}</td>
              <td>${u.active_sessions}</td>
              <td><div class="admin-actions">
                <button class="btn btn-secondary" type="button" data-admin-action="reset" data-user="${name}">Reset password</button>
                <button class="btn btn-secondary" type="button" data-admin-action="${u.active ? "disable" : "enable"}" data-user="${name}">${u.active ? "Disable" : "Enable"}</button>
                <button class="btn btn-secondary" type="button" data-admin-action="role" data-role="${u.role === "admin" ? "user" : "admin"}" data-user="${name}">${u.role === "admin" ? "Make user" : "Make admin"}</button>
                ${self ? "" : `<button class="btn btn-outline-danger" type="button" data-admin-action="delete" data-user="${name}">Delete</button>`}
              </div></td>
            </tr>`;
          })
          .join("") +
        "</tbody>";
      $("admin-audit-table").innerHTML =
        `<thead><tr><th>Time</th><th>Event</th><th>User</th><th>Address</th><th>Detail</th></tr></thead><tbody>` +
        (events.length
          ? events
              .map(
                (ev) => `<tr><td>${escapeHtml(fmtTime(ev.at))}</td><td>${escapeHtml(ev.event)}</td><td>${escapeHtml(ev.username || "-")}</td><td>${escapeHtml(ev.address || "-")}</td><td>${escapeHtml(ev.detail || "")}</td></tr>`
              )
              .join("")
          : '<tr><td colspan="5">No events yet.</td></tr>') +
        "</tbody>";
    } catch (err) {
      showToast(`Could not load accounts: ${err.message}`);
    }
  }

  async function createAccount(e) {
    e.preventDefault();
    try {
      const resp = await fetch("/api/admin/users", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: $("new-username").value.trim(), role: $("new-role").value }),
      });
      const data = await safeJson(resp);
      $("new-username").value = "";
      showSecret(`Account '${data.user.username}' created.`, data.temporary_password);
      loadAdmin();
    } catch (err) {
      showToast(err.message);
    }
  }

  async function onAdminAction(e) {
    const btn = e.target.closest("[data-admin-action]");
    if (!btn) return;
    const user = btn.dataset.user;
    const action = btn.dataset.adminAction;
    const path = `/api/admin/users/${encodeURIComponent(user)}`;
    const post = (url, body) =>
      fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
    try {
      if (action === "reset") {
        if (!confirm(`Reset the password of '${user}'? They will be signed out and their in-memory data erased.`)) return;
        const data = await safeJson(await post(`${path}/reset-password`));
        showSecret(`Password of '${user}' reset.`, data.temporary_password);
      } else if (action === "disable" || action === "enable") {
        if (action === "disable" && !confirm(`Disable '${user}'? They will be signed out at once and cannot sign in until re-enabled.`)) return;
        await safeJson(await post(`${path}/status`, { active: action === "enable" }));
        showToast(`Account '${user}' ${action}d.`);
      } else if (action === "role") {
        await safeJson(await post(`${path}/role`, { role: btn.dataset.role }));
        showToast(`Account '${user}' is now ${btn.dataset.role === "admin" ? "an administrator" : "a user"}.`);
      } else if (action === "delete") {
        if (!confirm(`Delete the account '${user}' permanently?`)) return;
        await safeJson(await fetch(path, { method: "DELETE" }));
        showToast(`Account '${user}' deleted.`);
      }
      if (user === STATE.user.username && (action === "reset" || action === "disable" || action === "role")) {
        window.location.reload();
        return;
      }
      loadAdmin();
    } catch (err) {
      showToast(err.message);
    }
  }

  // ==================== DOWNLOADS ====================
  async function downloadFile(url, fallbackName) {
    try {
      const resp = await fetch(url);
      if (!resp.ok) {
        const body = await resp.json().catch(() => null);
        throw new Error((body && body.detail) || `Download failed (HTTP ${resp.status}).`);
      }
      const blob = await resp.blob();
      const cd = resp.headers.get("Content-Disposition") || "";
      const m = cd.match(/filename="([^"]+)"/);
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = m ? m[1] : fallbackName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 10000);
      return true;
    } catch (err) {
      showToast(err.message);
      return false;
    }
  }

  async function init() {
    bindEvents();
    bindAuthEvents();
    let me = null;
    try {
      const resp = await nativeFetch("/api/auth/me");
      if (resp.ok) me = await resp.json();
      if (me && !me.authenticated) {
        $("signup-prompt").hidden = me.signup_enabled === false;
        me = null;
      }
    } catch {
      me = null;
    }
    if (me) {
      await enterApp(me);
    } else {
      showLogin("");
    }
  }

  async function loadAppData() {
    const [metaRes, catRes, govRes] = await Promise.all([
      fetch("/api/meta"),
      fetch("/api/catalog"),
      fetch("/api/governance"),
    ]);
    STATE.meta = await metaRes.json();
    STATE.catalog = await catRes.json();
    STATE.governance = await govRes.json();

    // Update brand labels from centralized backend config
    if (STATE.meta && STATE.meta.brand) {
      $("brand-name").textContent = STATE.meta.brand.name;
      $("footer-brand-name").textContent = STATE.meta.brand.name;
      document.title = `${STATE.meta.brand.name} — ${STATE.meta.brand.tagline}`;
    }

    renderSamples(STATE.meta.samples || []);
    renderTaxonomyPage(STATE.catalog);
    window.renderDocumentation($("docs-container"));
    window.renderGovernanceView($("legal-container"), STATE.governance);

    // Show interactive short guide on first visit
    if (localStorage.getItem("ds_hide_guide") !== "1") {
      openGuide();
    }
  }

  function renderSamples(samples) {
    const list = $("samples-list");
    list.innerHTML = samples
      .map(
        (s) => `
      <button class="sample-btn" type="button" data-sample-id="${escapeHtml(s.id)}">
        <span class="sample-btn-title">${escapeHtml(s.name)}</span>
        <span class="sample-btn-meta">${escapeHtml(s.modality)}</span>
      </button>
    `
      )
      .join("");
  }

  function renderTaxonomyPage(catalog) {
    const wrap = $("taxonomy-container");
    wrap.innerHTML = (catalog.categories || [])
      .map(
        (cat) => `
      <section class="taxonomy-group">
        <div class="taxonomy-group-head">
          <h2>${escapeHtml(cat.name)}</h2>
          <span class="badge badge-info">${cat.model_count} Models &middot; ${escapeHtml(cat.modality)}</span>
        </div>
        <p class="panel-desc">${escapeHtml(cat.description)}</p>
        <div class="taxonomy-grid">
          ${cat.models
            .map(
              (m) => `
            <div class="tax-card">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:4px;">
                <h3>${escapeHtml(m.name)}</h3>
                <span class="badge badge-muted">${escapeHtml(m.complexity)}</span>
              </div>
              <p>${escapeHtml(m.plain_guide)}</p>
              <div style="font-size:11.5px;color:#706f6a;font-family:var(--font-mono);">
                Min rows: ${m.contract.min_rows || 5}
                ${m.contract.requires_target ? ` &middot; Target: ${m.contract.target_type}` : " &middot; Unsupervised / No target"}
                ${m.contract.requires_datetime_col ? " &middot; Date column" : ""}
                ${m.contract.requires_text_col ? " &middot; Text corpus" : ""}
                ${m.contract.requires_non_negative_features ? " &middot; Non-negative >=0" : ""}
              </div>
            </div>
          `
            )
            .join("")}
        </div>
      </section>
    `
      )
      .join("");
  }

  async function safeJson(resp) {
    const text = await resp.text();
    let parsed = null;
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
    if (!resp.ok) {
      let detail = parsed && parsed.detail;
      if (Array.isArray(detail)) detail = detail.map((d) => d.msg || String(d)).join("; ");
      throw new Error(detail || `HTTP ${resp.status}: ${text.slice(0, 140)}`);
    }
    if (!parsed) {
      throw new Error("Server returned a non-JSON response.");
    }
    return parsed;
  }

  // ==================== FILE UPLOAD & SAMPLE LOADING ====================
  async function uploadFile(file) {
    const status = $("upload-status");
    status.hidden = false;
    status.textContent = `Validating "${file.name}" across 4 format, content, quality, and compatibility layers...`;
    const form = new FormData();
    form.append("file", file);
    try {
      const resp = await fetch("/api/upload", { method: "POST", body: form });
      const data = await safeJson(resp);
      handleIngestionResponse(data);
    } catch (err) {
      status.textContent = `Upload failed: ${err.message}`;
    }
  }

  async function loadSample(sampleId) {
    const status = $("upload-status");
    status.hidden = false;
    status.textContent = "Loading and validating sample dataset...";
    try {
      const resp = await fetch(`/api/samples/${encodeURIComponent(sampleId)}`, { method: "POST" });
      const data = await safeJson(resp);
      handleIngestionResponse(data);
    } catch (err) {
      status.textContent = `Failed to load sample: ${err.message}`;
    }
  }

  async function reparseDataset(params) {
    if (!STATE.dataset || !STATE.dataset.dataset_id) return;
    const qs = new URLSearchParams(params).toString();
    const status = $("upload-status");
    status.hidden = false;
    status.textContent = "Re-parsing dataset with updated sheet/mode...";
    try {
      const resp = await fetch(`/api/datasets/${STATE.dataset.dataset_id}/reparse?${qs}`, { method: "POST" });
      const data = await safeJson(resp);
      handleIngestionResponse(data);
    } catch (err) {
      status.textContent = `Re-parse failed: ${err.message}`;
    }
  }

  function handleIngestionResponse(data) {
    $("upload-status").hidden = true;
    STATE.dataset = data;
    STATE.selectedModelId = null;
    STATE.lastRun = null;
    $("panel-results").hidden = true;
    $("empty-config-msg").hidden = false;
    $("active-config-form").hidden = true;

    renderValidationReport(data);
    $("panel-validation").hidden = false;

    if (data.valid && data.eligibility && data.eligibility.can_apply_to_any_model) {
      setWorkflowStep(2);
      $("panel-modeling").hidden = false;
      STATE.selectedCategory = "all";
      renderCategoryFilterTabs();
      renderModelList();
      showToast(`Validated "${data.filename}" — ${data.eligibility.compatible_count} models ready.`);
    } else {
      setWorkflowStep(1);
      $("panel-modeling").hidden = true;
      showToast(`Validation blocked "${data.filename}" — review the report for exact remediation.`);
    }
    $("panel-validation").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // ==================== VALIDATION REPORT RENDERING ====================
  function renderValidationReport(data) {
    const sizeKb = (data.size_bytes / 1024).toFixed(1);
    $("val-file-summary").textContent = `${data.filename} (${sizeKb} KB) · ${data.format_label}${data.encoding ? " · Encoding: " + data.encoding : ""}`;

    // Sheet / DOCX extraction switcher controls
    const ctrl = $("reparse-controls");
    ctrl.innerHTML = "";
    if (data.available_sheets && data.available_sheets.length > 1) {
      const sel = document.createElement("select");
      sel.className = "select-input";
      sel.setAttribute("aria-label", "Select sheet or table");
      data.available_sheets.forEach((sh) => {
        const opt = document.createElement("option");
        opt.value = sh;
        opt.textContent = `Sheet / Table: ${sh}`;
        if (sh === data.selected_sheet) opt.selected = true;
        sel.appendChild(opt);
      });
      sel.addEventListener("change", () => reparseDataset({ sheet_name: sel.value }));
      ctrl.appendChild(sel);
    }
    if (data.valid && data.dataset_id) {
      const tbl = document.createElement("button");
      tbl.className = "btn btn-secondary btn-sm";
      tbl.type = "button";
      const isDoc = [".docx", ".pdf", ".py"].includes(data.extension);
      tbl.textContent = isDoc ? "Download Extracted Table (.csv)" : "Download Parsed Table (.csv)";
      tbl.title = "The table exactly as the models see it";
      tbl.addEventListener("click", () =>
        downloadFile(`/api/datasets/${encodeURIComponent(data.dataset_id)}/table.csv`, "table.csv")
      );
      ctrl.appendChild(tbl);
    }
    if (data.extension === ".docx" && data.docx_has_tables) {
      const btn = document.createElement("button");
      btn.className = "btn btn-secondary btn-sm";
      btn.type = "button";
      const nextMode = data.docx_mode_used === "table" ? "text" : "table";
      btn.textContent = nextMode === "text" ? "Switch to Word Text Corpus Mode" : "Switch to Word Table Mode";
      btn.addEventListener("click", () => reparseDataset({ docx_mode: nextMode }));
      ctrl.appendChild(btn);
    }

    // Global eligibility verdict banner
    const banner = $("val-verdict-banner");
    const elig = data.eligibility || {};
    banner.className = "verdict-banner " + (data.valid && elig.can_apply_to_any_model ? "is-ok" : "is-fail");
    banner.innerHTML = `<strong>${data.valid && elig.can_apply_to_any_model ? "Validation Passed — " : "Validation Failed — "}</strong>${escapeHtml(elig.verdict || (data.errors || []).join(" "))}`;

    // Layer checks
    $("val-layer-checks").innerHTML = (data.layer_checks || [])
      .map(
        (chk) => `
      <li class="check-item">
        <span class="badge badge-${chk.status === "pass" ? "pass" : "fail"}">${escapeHtml(chk.status)}</span>
        <div><strong>${escapeHtml(chk.layer)}:</strong> ${escapeHtml(chk.detail)}</div>
      </li>
    `
      )
      .join("");

    // Python/Pandas language inspection info
    const langBox = $("val-language-box");
    if (data.language_info) {
      langBox.hidden = false;
      langBox.innerHTML = `
        <div class="check-item" style="margin-top:8px;">
          <span class="badge badge-info">Python AST</span>
          <div>
            <strong>${escapeHtml(data.language_info.language)}</strong><br/>
            Imports pandas: <code>${data.language_info.imports_pandas}</code> &middot;
            Inline DataFrame extracted: <code>${data.language_info.extracted_inline_dataframe}</code>
          </div>
        </div>
      `;
    } else {
      langBox.hidden = true;
    }

    if (!data.valid) {
      $("val-metrics-row").innerHTML = "";
      $("val-category-summary-wrap").hidden = true;
      $("details-preview").hidden = true;
      $("val-audit-notes").innerHTML = (data.errors || [])
        .map(
          (e) => `<div class="check-item"><span class="badge badge-fail">Error</span><div>${escapeHtml(e)}</div></div>`
        )
        .join("");
      return;
    }

    const prof = data.profile;
    $("details-preview").hidden = false;

    // KPI metrics
    $("val-metrics-row").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Data Readiness Score</div><div class="kpi-value">${prof.readiness_score} / 100</div></div>
      <div class="kpi-card"><div class="kpi-label">Dimensions</div><div class="kpi-value">${prof.n_rows.toLocaleString()} &times; ${prof.n_cols}</div></div>
      <div class="kpi-card"><div class="kpi-label">Compatible Models</div><div class="kpi-value">${elig.compatible_count} / ${elig.total_models}</div></div>
      <div class="kpi-card"><div class="kpi-label">Missing Cells</div><div class="kpi-value">${prof.overall_missing_pct}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Duplicate Rows</div><div class="kpi-value">${prof.duplicate_rows}</div></div>
      <div class="kpi-card"><div class="kpi-label">PII Risk Flags</div><div class="kpi-value">${prof.pii_findings.length}</div></div>
    `;

    // Audit notes (Warnings + Cascades + PII)
    const notes = [];
    (data.warnings || []).forEach((w) => notes.push({ badge: "info", label: "Note", text: w }));
    (prof.cascade_warnings || []).forEach((cw) =>
      notes.push({ badge: cw.severity === "warning" ? "warn" : "info", label: "Data Audit", text: cw.message })
    );
    (prof.pii_findings || []).forEach((p) =>
      notes.push({
        badge: "warn",
        label: "PII Privacy",
        text: `Column '${p.column}' matched ${p.signals.join(", ")}. ${p.recommendation}`,
      })
    );
    if (!notes.length) {
      notes.push({
        badge: "pass",
        label: "Clean",
        text: "No data cascade defects, duplicate leakage risks, or PII patterns detected.",
      });
    }
    $("val-audit-notes").innerHTML = `<ul class="check-list">${notes
      .map(
        (n) => `<li class="check-item"><span class="badge badge-${n.badge}">${escapeHtml(n.label)}</span><div>${escapeHtml(n.text)}</div></li>`
      )
      .join("")}</ul>`;

    // 11-Classification Compatibility Summary Grid
    $("val-category-summary-wrap").hidden = false;
    $("val-category-grid").innerHTML = (elig.category_summary || [])
      .map(
        (c) => `
      <div class="cat-elig-item ${c.compatible > 0 ? "has-ready" : ""}">
        <span>${escapeHtml(c.short_name)}</span>
        <span class="badge ${c.compatible > 0 ? "badge-pass" : "badge-muted"}">${c.compatible}/${c.total} ready</span>
      </div>
    `
      )
      .join("");

    // Schema, Preview Rows & Datasheet panes
    renderTableInto(
      $("preview-schema-pane"),
      ["Column", "Semantic Type", "Dtype", "Missing %", "Unique", "Flags"],
      prof.columns.map((c) => {
        const flags = [];
        if (c.is_constant) flags.push("Constant");
        if (c.is_id_like) flags.push("ID-like");
        if (c.is_binary) flags.push("Binary");
        if (c.is_non_negative) flags.push(">= 0");
        return {
          Column: c.name,
          "Semantic Type": c.semantic_type,
          Dtype: c.dtype,
          "Missing %": c.missing_pct + "%",
          Unique: c.nunique,
          Flags: flags.join(", ") || "—",
        };
      })
    );
    renderTableInto($("preview-rows-pane"), data.preview.columns, data.preview.rows);
    $("preview-datasheet-pane").innerHTML = `<pre class="code-block">${escapeHtml(JSON.stringify(prof.datasheet, null, 2))}</pre>`;
  }

  function renderTableInto(container, columns, rows) {
    if (!columns || !columns.length) {
      container.innerHTML = `<p class="panel-desc">No tabular rows to display.</p>`;
      return;
    }
    const ths = columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
    const trs = (rows || [])
      .map(
        (r) =>
          `<tr>${columns
            .map((c) => {
              const v = r[c];
              const txt = v === null || v === undefined ? "—" : String(v);
              return `<td title="${escapeHtml(txt)}">${escapeHtml(txt.length > 64 ? txt.slice(0, 62) + "…" : txt)}</td>`;
            })
            .join("")}</tr>`
      )
      .join("");
    container.innerHTML = `<div class="table-scroll"><table class="data-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div>`;
  }

  // ==================== MODEL BROWSER & CONFIGURATION ====================
  function renderCategoryFilterTabs() {
    const tabs = $("cat-filter-tabs");
    const elig = STATE.dataset ? STATE.dataset.eligibility : null;
    const allCount = elig ? elig.compatible_count : STATE.catalog.total_models;
    let html = `<button class="cat-tab-btn ${STATE.selectedCategory === "all" ? "is-active" : ""}" data-cat="all" type="button">All (${allCount} ready)</button>`;
    (STATE.catalog.categories || []).forEach((cat) => {
      const cStat = elig ? (elig.category_summary || []).find((x) => x.category_id === cat.id) : null;
      const badge = cStat ? ` ${cStat.compatible}/${cStat.total}` : "";
      html += `<button class="cat-tab-btn ${STATE.selectedCategory === cat.id ? "is-active" : ""}" data-cat="${escapeHtml(cat.id)}" type="button">${escapeHtml(cat.short_name)}${badge}</button>`;
    });
    tabs.innerHTML = html;
  }

  function renderModelList() {
    const search = ($("model-search").value || "").trim().toLowerCase();
    const compatFilter = $("model-compat-filter").value;
    const eligMap = STATE.dataset && STATE.dataset.eligibility ? STATE.dataset.eligibility.models : {};

    const items = [];
    (STATE.catalog.categories || []).forEach((cat) => {
      if (STATE.selectedCategory !== "all" && cat.id !== STATE.selectedCategory) return;
      cat.models.forEach((m) => {
        const em = eligMap[m.id];
        const isReady = em ? em.compatible : true;
        if (compatFilter === "ready" && !isReady) return;
        if (compatFilter === "incompatible" && isReady) return;
        if (
          search &&
          !m.name.toLowerCase().includes(search) &&
          !m.summary.toLowerCase().includes(search) &&
          !cat.name.toLowerCase().includes(search)
        ) {
          return;
        }
        items.push({ model: m, cat, em, isReady });
      });
    });

    const list = $("model-list");
    if (!items.length) {
      list.innerHTML = `<div class="empty-config"><p>No models match your current filter. Try switching filter to "All Models".</p></div>`;
      return;
    }

    list.innerHTML = items
      .map(
        ({ model, cat, em, isReady }) => `
      <button class="model-row ${STATE.selectedModelId === model.id ? "is-selected" : ""} ${!isReady ? "is-incompat" : ""}"
              type="button" data-model-id="${escapeHtml(model.id)}">
        <div class="model-row-top">
          <span class="model-row-name">${escapeHtml(model.name)}</span>
          <span class="badge ${isReady ? "badge-pass" : "badge-fail"}">${isReady ? "Ready" : "Incompatible"}</span>
        </div>
        <p class="model-row-desc">${escapeHtml(model.summary)}</p>
        <div class="model-row-meta">
          <span>${escapeHtml(cat.short_name)}</span>
          <span>&middot; ${escapeHtml(model.complexity)}</span>
          ${!isReady && em && em.reasons.length ? `<span style="color:var(--err);">&middot; ${escapeHtml(em.reasons[0])}</span>` : ""}
        </div>
      </button>
    `
      )
      .join("");
  }

  function findModelById(modelId) {
    for (const cat of STATE.catalog.categories || []) {
      for (const m of cat.models) {
        if (m.id === modelId) return { model: m, cat };
      }
    }
    return null;
  }

  async function selectModel(modelId) {
    const found = findModelById(modelId);
    if (!found || !STATE.dataset) return;
    STATE.selectedModelId = modelId;
    STATE.currentConfig = {};
    STATE.currentParams = {};
    setWorkflowStep(3);
    renderModelList();

    const { model, cat } = found;
    const prof = STATE.dataset.profile;
    const contract = model.contract;

    $("empty-config-msg").hidden = true;
    $("active-config-form").hidden = false;
    $("run-error").hidden = true;
    $("cfg-cat-label").textContent = cat.name;
    $("cfg-model-name").textContent = model.name;
    $("cfg-model-guide").textContent = model.plain_guide;

    // Build dynamic column selectors based on model contract
    const colSec = $("cfg-columns-section");
    colSec.innerHTML = "";
    const allCols = prof.columns.map((c) => c.name);

    let rebuildFeatureChecklist = null;

    const addSelect = (key, label, options, defaultVal, hint) => {
      if (!options.length) return;
      STATE.currentConfig[key] = defaultVal || options[0];
      const div = document.createElement("div");
      div.className = "field-group";
      div.innerHTML = `
        <label class="field-label" for="cfg-field-${key}">${escapeHtml(label)}</label>
        <select id="cfg-field-${key}" class="select-input">
          ${options.map((o) => `<option value="${escapeHtml(o)}" ${o === STATE.currentConfig[key] ? "selected" : ""}>${escapeHtml(o)}</option>`).join("")}
        </select>
        ${hint ? `<span class="field-hint">${escapeHtml(hint)}</span>` : ""}
      `;
      div.querySelector("select").addEventListener("change", (e) => {
        STATE.currentConfig[key] = e.target.value;
        if (key === "target_col" && typeof rebuildFeatureChecklist === "function") {
          rebuildFeatureChecklist();
        }
        liveValidateSelectedModel();
      });
      colSec.appendChild(div);
    };

    if (contract.requires_datetime_col && prof.datetime_cols.length) {
      addSelect("date_col", "Date / Timestamp Column", prof.datetime_cols, prof.datetime_cols[0], "Series will be sorted chronologically.");
    }
    if (contract.requires_text_col && prof.text_cols.length) {
      addSelect("text_col", "Text Corpus Column", prof.text_cols, prof.text_cols[0], "Free-form text or extracted document paragraphs.");
    }
    if (contract.requires_target) {
      let opts = allCols;
      if (contract.target_type === "numeric") opts = prof.numeric_cols.length ? prof.numeric_cols : allCols;
      else if (contract.target_type === "non_negative_numeric") opts = prof.non_negative_numeric_cols.length ? prof.non_negative_numeric_cols : allCols;
      else if (contract.target_type === "categorical") opts = prof.categorical_cols.length ? prof.categorical_cols : allCols;
      addSelect("target_col", "Target (Outcome) Column", opts, opts[opts.length - 1], `Required target type: ${contract.target_type}`);
    }
    if (contract.requires_group_col && prof.categorical_cols.length) {
      const grpOpts = prof.categorical_cols.filter((c) => c !== STATE.currentConfig.target_col);
      if (grpOpts.length) addSelect("group_col", "Grouping Column", grpOpts, grpOpts[0], "Categories to compare statistically.");
    }
    if (contract.requires_two_categoricals && prof.categorical_cols.length >= 2) {
      addSelect("cat_col_1", "First Categorical Variable", prof.categorical_cols, prof.categorical_cols[0]);
      addSelect("cat_col_2", "Second Categorical Variable", prof.categorical_cols, prof.categorical_cols[1]);
    }
    if (contract.requires_survival_cols) {
      const durOpts = prof.non_negative_numeric_cols.filter((c) => !prof.binary_cols.includes(c));
      if (durOpts.length) addSelect("duration_col", "Duration (Time-to-Event) Column", durOpts, durOpts[0]);
      if (prof.binary_cols.length) addSelect("event_col", "Event Indicator Column (0/1)", prof.binary_cols, prof.binary_cols[0]);
    }

    // Feature checkboxes for tabular ML models
    if (["regression", "classification", "clustering", "dimensionality_reduction", "anomaly_detection", "automl"].includes(cat.id) || model.id === "ols_econometrics") {
      const numericOnly = ["clustering", "dimensionality_reduction", "anomaly_detection"].includes(cat.id) || model.id === "ols_econometrics";
      const pool = numericOnly ? prof.numeric_cols : allCols;
      const fWrap = document.createElement("div");
      fWrap.className = "field-group";
      fWrap.innerHTML = `<span class="field-label">Predictor Features</span><div class="feature-checklist" id="cfg-feat-list"></div>`;
      colSec.appendChild(fWrap);

      rebuildFeatureChecklist = () => {
        const defaultSelected = pool.filter(
          (c) =>
            c !== STATE.currentConfig.target_col &&
            !prof.constant_cols.includes(c) &&
            !prof.id_like_cols.includes(c) &&
            !prof.datetime_cols.includes(c)
        );
        STATE.currentConfig.feature_cols = defaultSelected.length
          ? defaultSelected
          : pool.filter((c) => c !== STATE.currentConfig.target_col);

        const fList = fWrap.querySelector("#cfg-feat-list");
        fList.innerHTML = "";
        fWrap.querySelector(".field-label").textContent = `Predictor Features (${STATE.currentConfig.feature_cols.length} selected)`;
        pool.forEach((col) => {
          if (col === STATE.currentConfig.target_col) return;
          const lbl = document.createElement("label");
          lbl.className = "checkbox-inline";
          const checked = STATE.currentConfig.feature_cols.includes(col);
          lbl.innerHTML = `<input type="checkbox" value="${escapeHtml(col)}" ${checked ? "checked" : ""} /> <span>${escapeHtml(col)}</span>`;
          lbl.querySelector("input").addEventListener("change", () => {
            STATE.currentConfig.feature_cols = [...fList.querySelectorAll("input:checked")].map((i) => i.value);
            fWrap.querySelector(".field-label").textContent = `Predictor Features (${STATE.currentConfig.feature_cols.length} selected)`;
            liveValidateSelectedModel();
          });
          fList.appendChild(lbl);
        });
      };

      rebuildFeatureChecklist();
    }

    // Hyperparameters
    const pSec = $("cfg-params-section");
    pSec.innerHTML = "";
    (model.params || []).forEach((p) => {
      STATE.currentParams[p.name] = p.default;
      const div = document.createElement("div");
      div.className = "field-group";
      if (p.type === "select") {
        div.innerHTML = `
          <label class="field-label" for="param-${p.name}">${escapeHtml(p.label)}</label>
          <select id="param-${p.name}" class="select-input">
            ${p.options.map((o) => `<option value="${escapeHtml(o)}" ${o === p.default ? "selected" : ""}>${escapeHtml(o)}</option>`).join("")}
          </select>
        `;
        div.querySelector("select").addEventListener("change", (e) => {
          STATE.currentParams[p.name] = e.target.value;
        });
      } else {
        div.innerHTML = `
          <label class="field-label" for="param-${p.name}">${escapeHtml(p.label)}</label>
          <input id="param-${p.name}" class="text-input" type="number" value="${p.default}" min="${p.min}" max="${p.max}" step="${p.step}" />
        `;
        div.querySelector("input").addEventListener("change", (e) => {
          STATE.currentParams[p.name] = Number(e.target.value);
        });
      }
      pSec.appendChild(div);
    });

    await liveValidateSelectedModel();
  }

  async function liveValidateSelectedModel() {
    if (!STATE.dataset || !STATE.selectedModelId) return;
    const box = $("cfg-compat-box");
    const runBtn = $("btn-run-model");
    try {
      const resp = await fetch("/api/validate-model", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: STATE.dataset.dataset_id,
          model_id: STATE.selectedModelId,
          config: STATE.currentConfig,
        }),
      });
      const res = await safeJson(resp);

      if (res.compatible) {
        box.className = "compat-box is-ready";
        const extras = [...(res.warnings || []), ...(res.leakage_alerts || [])];
        box.innerHTML = `
          <strong>Contract Validated — Ready to Run</strong>
          ${extras.length ? `<ul>${extras.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}</ul>` : "<div>All data preconditions satisfied under Leakage Guard.</div>"}
        `;
        runBtn.disabled = false;
      } else {
        box.className = "compat-box is-incompat";
        box.innerHTML = `
          <strong>Incompatible Configuration</strong>
          <ul>${(res.reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("")}</ul>
        `;
        runBtn.disabled = true;
      }
    } catch (err) {
      box.className = "compat-box is-incompat";
      box.innerHTML = `<strong>Validation Request Failed</strong><div>${escapeHtml(err.message)}</div>`;
      runBtn.disabled = true;
    }
  }

  // ==================== MODEL EXECUTION & RESULTS ====================
  async function executeSelectedModel() {
    if (!STATE.dataset || !STATE.selectedModelId) return;
    const btn = $("btn-run-model");
    const errBox = $("run-error");
    errBox.hidden = true;
    btn.disabled = true;
    btn.textContent = "Running Leakage-Guarded Pipeline...";

    try {
      const resp = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: STATE.dataset.dataset_id,
          model_id: STATE.selectedModelId,
          config: STATE.currentConfig,
          params: STATE.currentParams,
        }),
      });
      const data = await safeJson(resp);
      STATE.lastRun = data;
      setWorkflowStep(4);
      renderResults(data);
      $("panel-results").hidden = false;
      $("panel-results").scrollIntoView({ behavior: "smooth", block: "start" });
      showToast(`Completed ${data.model_name} in ${data.execution_time_ms} ms.`);
    } catch (err) {
      errBox.textContent = err.message;
      errBox.hidden = false;
    } finally {
      btn.disabled = false;
      btn.textContent = "Validate & Apply Model";
    }
  }

  function renderResults(res) {
    $("res-cat-label").textContent = res.category_name;
    $("res-model-title").textContent = res.model_name;
    $("res-runtime-meta").textContent = `Run ID: ${res.run_id} · Completed in ${res.execution_time_ms} ms · ${res.output_preview.total_rows.toLocaleString()} output rows ready for download`;
    $("res-interpretation").innerHTML = `<strong>Plain-English Interpretation:</strong> ${escapeHtml(res.interpretation)}`;

    // KPIs
    $("res-kpi-grid").innerHTML = Object.entries(res.metrics || {})
      .map(
        ([k, v]) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(k)}</div>
        <div class="kpi-value">${escapeHtml(v)}</div>
      </div>
    `
      )
      .join("");

    // Charts
    const cGrid = $("res-charts-grid");
    cGrid.innerHTML = "";
    (res.charts || []).forEach((chartSpec, idx) => {
      const card = document.createElement("div");
      card.className = "chart-card";
      card.innerHTML = `<h3 class="chart-title">${escapeHtml(chartSpec.title)}</h3><canvas class="chart-canvas" id="chart-canvas-${idx}"></canvas>`;
      cGrid.appendChild(card);
    });
    // Render after DOM layout
    requestAnimationFrame(() => {
      (res.charts || []).forEach((chartSpec, idx) => {
        window.DSCharts.render($(`chart-canvas-${idx}`), chartSpec);
      });
    });

    // Output preview pane
    renderTableInto($("res-pane-output"), res.output_preview.columns, res.output_preview.rows);

    // Diagnostics & Feature Drivers pane
    const diagPane = $("res-pane-diagnostics");
    diagPane.innerHTML = "";
    if (res.feature_importance && res.feature_importance.length) {
      const h = document.createElement("h3");
      h.className = "sub-title";
      h.textContent = "Global Feature Drivers & Relative Share";
      diagPane.appendChild(h);
      const tblWrap = document.createElement("div");
      renderTableInto(
        tblWrap,
        ["Feature", "Weight / Importance", "Relative Share", "Metric Type"],
        res.feature_importance.map((f) => ({
          Feature: f.feature,
          "Weight / Importance": f.importance,
          "Relative Share": f.relative_pct + "%",
          "Metric Type": f.kind,
        }))
      );
      diagPane.appendChild(tblWrap);
    }
    (res.tables || []).forEach((tbl) => {
      const h = document.createElement("h3");
      h.className = "sub-title";
      h.style.marginTop = "18px";
      h.textContent = tbl.title;
      diagPane.appendChild(h);
      const wrap = document.createElement("div");
      renderTableInto(wrap, tbl.columns, tbl.rows);
      diagPane.appendChild(wrap);
    });
    if (!diagPane.innerHTML) {
      diagPane.innerHTML = `<p class="panel-desc">Primary outputs are shown in the charts and Output Table tab.</p>`;
    }

    // Leakage Guard Audit pane
    const la = res.leakage_audit;
    $("res-pane-leakage").innerHTML = `
      <div class="verdict-banner ${la.status === "passed" ? "is-ok" : "is-warn"}">
        <strong>${escapeHtml(la.framework)}</strong> — Audit Status: <strong>${escapeHtml(la.status.replace("_", " ").toUpperCase())}</strong>
      </div>
      <h3 class="sub-title">Protections Enforced</h3>
      <ul class="check-list">
        ${(la.protections_enforced || []).map((s) => `<li class="check-item"><span class="badge badge-pass">Enforced</span><div>${escapeHtml(s)}</div></li>`).join("")}
      </ul>
      ${
        la.alerts && la.alerts.length
          ? `<h3 class="sub-title" style="margin-top:16px;">Leakage Alerts to Review</h3>
             <ul class="check-list">${la.alerts.map((a) => `<li class="check-item"><span class="badge badge-warn">Alert</span><div>${escapeHtml(a)}</div></li>`).join("")}</ul>`
          : ""
      }
    `;

    // Model Card pane
    $("res-pane-modelcard").innerHTML = `<pre class="code-block">${escapeHtml(JSON.stringify(res.model_card, null, 2))}</pre>`;

    // Reproducible Python Code pane
    $("res-pane-code").innerHTML = `<pre class="code-block">${escapeHtml(res.python_code)}</pre>`;
  }

  // ==================== EVENTS ====================
  function bindEvents() {
    // Primary nav + footer links
    document.querySelectorAll("[data-nav]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        switchNav(el.dataset.nav);
      });
    });

    // Guide modal
    $("btn-open-guide").addEventListener("click", openGuide);
    $("btn-footer-guide").addEventListener("click", openGuide);
    $("btn-close-guide").addEventListener("click", closeGuide);
    $("btn-guide-prev").addEventListener("click", () => {
      if (STATE.guideStep > 0) {
        STATE.guideStep--;
        renderGuideStep();
      }
    });
    $("btn-guide-next").addEventListener("click", () => {
      if (STATE.guideStep < GUIDE_STEPS.length - 1) {
        STATE.guideStep++;
        renderGuideStep();
      } else {
        closeGuide();
      }
    });

    // Session purge (Right to Immediate Erasure)
    $("btn-purge-session").addEventListener("click", async () => {
      try {
        const resp = await fetch("/api/session/purge", { method: "DELETE" });
        const res = await safeJson(resp);
        STATE.dataset = null;
        STATE.selectedModelId = null;
        STATE.lastRun = null;
        $("panel-validation").hidden = true;
        $("panel-modeling").hidden = true;
        $("panel-results").hidden = true;
        setWorkflowStep(1);
        showToast(res.message || "Session data erased.");
      } catch (err) {
        showToast(`Session purge failed: ${err.message}`);
      }
    });

    // File input & drag-and-drop
    const fileInput = $("file-input");
    const dropzone = $("dropzone");
    $("btn-choose-file").addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        uploadFile(fileInput.files[0]);
        fileInput.value = "";
      }
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        uploadFile(e.dataTransfer.files[0]);
      }
    });

    // Samples click
    $("samples-list").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-sample-id]");
      if (btn) loadSample(btn.dataset.sampleId);
    });

    // Validation preview tabs
    document.querySelectorAll("[data-preview-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.previewTab;
        document.querySelectorAll("[data-preview-tab]").forEach((b) => b.classList.toggle("is-active", b === btn));
        $("preview-schema-pane").hidden = target !== "schema";
        $("preview-rows-pane").hidden = target !== "rows";
        $("preview-datasheet-pane").hidden = target !== "datasheet";
      });
    });

    // Category tabs & filters
    $("cat-filter-tabs").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-cat]");
      if (!btn) return;
      STATE.selectedCategory = btn.dataset.cat;
      renderCategoryFilterTabs();
      renderModelList();
    });
    $("model-search").addEventListener("input", renderModelList);
    $("model-compat-filter").addEventListener("change", renderModelList);

    // Model click
    $("model-list").addEventListener("click", (e) => {
      const row = e.target.closest("[data-model-id]");
      if (row) selectModel(row.dataset.modelId);
    });

    // Run button
    $("btn-run-model").addEventListener("click", executeSelectedModel);

    // Results tabs
    document.querySelectorAll("[data-res-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.resTab;
        document.querySelectorAll("[data-res-tab]").forEach((b) => b.classList.toggle("is-active", b === btn));
        ["output", "diagnostics", "leakage", "modelcard", "code"].forEach((k) => {
          $(`res-pane-${k}`).hidden = k !== target;
        });
      });
    });

    // Download buttons
    $("download-bar").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-download]");
      if (!btn || !STATE.lastRun) return;
      const fmt = btn.dataset.download;
      const url = `/api/runs/${encodeURIComponent(STATE.lastRun.run_id)}/download/${encodeURIComponent(fmt)}`;
      const label = fmt === "bundle" ? "reproducibility bundle" : `${fmt.toUpperCase()} export`;
      downloadFile(url, `${STATE.lastRun.model_id}_${fmt}`).then((ok) => ok && showToast(`Downloaded ${label}.`));
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
