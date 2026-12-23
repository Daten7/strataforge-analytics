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
    lastRunUrl: null, // where the shown run lives: this session, or a saved project
    guideStep: 0,
    user: null,
    appLoaded: false,
    emailEnabled: false,
    chartsStale: false,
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
             <p>Download your results as <strong>.csv</strong>, <strong>.html report</strong>, <strong>.json</strong>, <strong>Model Card (.md)</strong>, <strong>reproducible Python code (.py)</strong>, a <strong>notebook (.ipynb)</strong>, the <strong>trained model</strong>, or a ready-to-run <strong>Reproducibility Bundle (.zip)</strong> with the code and its data. You retain 100% ownership of your data, and can wipe it anytime via <strong>Purge Data</strong> (signing out wipes it too). To keep a run, use <strong>Save to project</strong>: saved runs stay under <strong>Projects</strong> until you delete them.</p>`,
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

  // Notifications leave by themselves: 5 s for confirmations, 8 s for problems (which take
  // longer to read and act on). The clock stops while the pointer or keyboard focus is on
  // one. Anything that must not be missed (one-time passwords) is shown on the page instead.
  const TOAST_MS = { success: 5000, error: 8000 };
  const MAX_TOASTS = 3;

  function closeButton(label, onClick) {
    const x = document.createElement("button");
    x.type = "button";
    x.className = "btn-close";
    x.setAttribute("aria-label", label);
    x.textContent = "\u00d7";
    x.addEventListener("click", onClick);
    return x;
  }

  function showToast(msg, kind = "success") {
    const stack = $("toast-stack");
    const t = document.createElement("div");
    t.className = `toast is-${kind}`;
    t.setAttribute("role", kind === "error" ? "alert" : "status");
    const text = document.createElement("span");
    text.className = "toast-text";
    text.textContent = msg;
    let timer = null;
    const dismiss = () => {
      clearTimeout(timer);
      t.remove();
    };
    const start = () => {
      clearTimeout(timer);
      if (!t.matches(":hover") && !t.contains(document.activeElement)) timer = setTimeout(dismiss, TOAST_MS[kind]);
    };
    t.append(text, closeButton("Close notification", dismiss));
    t.addEventListener("mouseenter", () => clearTimeout(timer));
    t.addEventListener("mouseleave", start);
    t.addEventListener("focusin", () => clearTimeout(timer));
    t.addEventListener("focusout", () => setTimeout(start, 0));
    stack.appendChild(t);
    while (stack.children.length > MAX_TOASTS) stack.firstElementChild.remove();
    start();
  }

  const showError = (msg) => showToast(msg, "error");

  /** A message that stays on the page until it is closed or replaced. */
  function showNotice(el, msg) {
    el.textContent = msg;
    el.append(closeButton("Close message", () => (el.hidden = true)));
    el.hidden = false;
  }

  /** Ask before an action that cannot be undone. Resolves to true only if confirmed. */
  function confirmAction({ title, body, confirmLabel }) {
    const dlg = $("confirm-modal");
    $("confirm-title").textContent = title;
    $("confirm-body").textContent = body;
    $("btn-confirm-ok").textContent = confirmLabel;
    return new Promise((resolve) => {
      let confirmed = false;
      $("btn-confirm-ok").onclick = () => {
        confirmed = true;
        dlg.close();
      };
      $("btn-confirm-cancel").onclick = () => dlg.close();
      dlg.addEventListener("close", () => resolve(confirmed), { once: true }); // also Esc
      dlg.showModal();
      $("btn-confirm-cancel").focus();
    });
  }

  function closeDialogs() {
    document.querySelectorAll("dialog[open]").forEach((d) => d.close());
  }

  // ==================== HEADER ====================
  function setMenuOpen(open) {
    $("site-header").classList.toggle("is-menu-open", open);
    $("btn-menu").setAttribute("aria-expanded", String(open));
  }

  /** Collapse the header into a menu button whenever its content does not fit on one row. */
  function fitHeader() {
    const header = $("site-header");
    const inner = $("header-inner");
    if (!inner.clientWidth) return; // not visible yet
    header.classList.remove("is-compact");
    const compact = inner.scrollWidth > inner.clientWidth;
    header.classList.toggle("is-compact", compact);
    if (!compact) setMenuOpen(false);
  }

  function renderThemeControls() {
    const next = window.SFTheme.current() === "dark" ? "light" : "dark";
    $("btn-theme").setAttribute("aria-label", `Switch to ${next} mode`);
    $("btn-theme").title = `Switch to ${next} mode`;
    document.querySelectorAll('input[name="theme"]').forEach((i) => (i.checked = i.value === window.SFTheme.choice()));
  }

  function bindHeaderEvents() {
    new ResizeObserver(fitHeader).observe($("header-inner"));
    if (document.fonts) document.fonts.ready.then(fitHeader);
    $("btn-menu").addEventListener("click", () => setMenuOpen(!$("site-header").classList.contains("is-menu-open")));
    $("header-menu").addEventListener("click", (e) => e.target.closest("button") && setMenuOpen(false));
    document.addEventListener("click", (e) => e.target.closest("#site-header") || setMenuOpen(false));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && $("site-header").classList.contains("is-menu-open")) {
        setMenuOpen(false);
        $("btn-menu").focus();
      }
    });
    $("btn-theme").addEventListener("click", () =>
      window.SFTheme.set(window.SFTheme.current() === "dark" ? "light" : "dark")
    );
    document.querySelectorAll('input[name="theme"]').forEach((i) =>
      i.addEventListener("change", () => window.SFTheme.set(i.value))
    );
    document.addEventListener("themechange", () => {
      renderThemeControls();
      drawCharts();
    });
    renderThemeControls();
  }

  function addPasswordToggles() {
    document.querySelectorAll('input[type="password"]').forEach((input) => {
      const wrap = document.createElement("span");
      wrap.className = "password-wrap";
      input.replaceWith(wrap);
      wrap.append(input);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "password-toggle";
      const name = document.querySelector(`label[for="${input.id}"]`).textContent.toLowerCase();
      const show = (visible) => {
        input.type = visible ? "text" : "password";
        btn.textContent = visible ? "Hide" : "Show";
        btn.setAttribute("aria-label", `${visible ? "Hide" : "Show"} ${name}`);
      };
      btn.addEventListener("click", () => show(input.type === "password"));
      input.closest("form").addEventListener("submit", () => show(false));
      show(false);
      wrap.append(btn);
    });
  }

  function setWorkflowStep(activeStep) {
    for (let i = 1; i <= 4; i++) {
      const chip = $(`step-chip-${i}`);
      chip.classList.remove("is-current", "is-done");
      if (i < activeStep) chip.classList.add("is-done");
      else if (i === activeStep) chip.classList.add("is-current");
    }
  }

  const VIEWS = ["workbench", "projects", "catalog", "docs", "legal", "profile", "admin"];

  function switchNav(viewName) {
    if (viewName === "admin") loadAdmin();
    if (viewName === "profile") loadProfile();
    if (viewName === "projects") window.SFProjects.refresh();
    document.querySelectorAll(".nav-tab, #btn-account").forEach((b) => {
      const on = b.dataset.nav === viewName;
      b.classList.toggle("is-active", on);
      if (on) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    });
    document.querySelectorAll(".view-section").forEach((s) => {
      s.classList.toggle("is-active", s.id === `view-${viewName}`);
    });
    if (viewName === "workbench" && STATE.chartsStale) drawCharts();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  /** Each view has its own address, so Back, Forward, reload and bookmarks work. */
  function routeFromHash() {
    const name = window.location.hash.slice(1) || "workbench";
    if (!STATE.user || !VIEWS.includes(name)) return; // e.g. links inside the documentation
    if (name === "admin" && STATE.user.role !== "admin") return navigate("workbench");
    switchNav(name);
  }

  function navigate(viewName) {
    if (window.location.hash === `#${viewName}`) switchNav(viewName);
    else window.location.hash = viewName;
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
    $("guide-modal").showModal();
    $("btn-guide-next").focus();
  }

  function onGuideClosed() {
    if ($("guide-dont-show").checked) {
      localStorage.setItem("ds_hide_guide", "1");
    } else {
      localStorage.removeItem("ds_hide_guide");
    }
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
        if (body && body.code === "password_change_required") showPasswordForm();
      }
    }
    return resp;
  };

  function showAuthError(id, msg) {
    const el = $(id);
    el.textContent = msg || "";
    el.hidden = !msg;
  }

  const AUTH_FORMS = ["login-form", "register-form", "forgot-form", "reset-form", "password-form"];

  function showAuthForm(formId, focusId) {
    closeDialogs();
    document.body.classList.add("is-locked");
    AUTH_FORMS.forEach((id) => ($(id).hidden = id !== formId));
    setTimeout(() => $(focusId).focus(), 0);
  }

  function showLogin(message) {
    showAuthError("login-error", message || "");
    $("login-password").value = "";
    showAuthForm("login-form", $("login-username").value ? "login-password" : "login-username");
  }

  function showRegister() {
    showAuthError("register-error", "");
    showAuthForm("register-form", "reg-username");
  }

  function showForgot() {
    showAuthError("forgot-error", "");
    if (!STATE.emailEnabled) {
      $("forgot-lead").textContent =
        "This server is not set up to send email, so it cannot send you a code. Ask an administrator to reset your password.";
      ["forgot-identifier-group", "btn-forgot", "forgot-have-code"].forEach((id) => ($(id).hidden = true));
    }
    $("forgot-identifier").value = $("login-username").value;
    showAuthForm("forgot-form", "forgot-identifier");
  }

  function showReset(message) {
    showAuthError("reset-error", "");
    $("reset-lead").textContent = message;
    $("reset-identifier").value = $("forgot-identifier").value;
    ["reset-code", "reset-new", "reset-confirm"].forEach((id) => ($(id).value = ""));
    showAuthForm("reset-form", $("reset-identifier").value ? "reset-code" : "reset-identifier");
  }

  async function postJson(url, body) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    return safeJson(resp);
  }

  /** Submit handling shared by the account forms: block double submits, show errors in place. */
  function onFormSubmit(formId, errorId, action) {
    const form = $(formId);
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = form.querySelector('button[type="submit"]');
      btn.disabled = true;
      showAuthError(errorId, "");
      try {
        await action();
      } catch (err) {
        showAuthError(errorId, err.message);
      } finally {
        btn.disabled = false;
      }
    });
  }

  function checkNewPassword(newId, confirmId) {
    if ($(newId).value.length < 12) throw new Error("The new password must be at least 12 characters long.");
    if ($(newId).value !== $(confirmId).value) throw new Error("The two new passwords do not match.");
  }

  async function submitForgot() {
    const identifier = $("forgot-identifier").value.trim();
    if (!identifier) throw new Error("Enter your username or email.");
    const data = await postJson("/api/auth/forgot-password", { identifier });
    showReset(data.message);
  }

  async function submitReset() {
    checkNewPassword("reset-new", "reset-confirm");
    const data = await postJson("/api/auth/reset-password", {
      identifier: $("reset-identifier").value.trim(),
      code: $("reset-code").value,
      new_password: $("reset-new").value,
    });
    ["reset-code", "reset-new", "reset-confirm"].forEach((id) => ($(id).value = ""));
    $("login-username").value = data.username;
    showLogin("");
    showToast("Password changed. Sign in with your new password.");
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
        body: JSON.stringify({ username: $("reg-username").value.trim(), password, email: $("reg-email").value.trim() }),
      });
      const data = await safeJson(resp);
      ["reg-password", "reg-confirm"].forEach((id) => ($(id).value = ""));
      if (STATE.appLoaded) {
        window.location.reload();
        return;
      }
      await enterApp(data);
      showToast(
        data.email_confirmation_sent
          ? `Welcome, ${data.username}! We emailed you a code: enter it in your profile to confirm your address.`
          : `Welcome, ${data.username}! Your account is ready.`
      );
    } catch (err) {
      showAuthError("register-error", err.message);
    } finally {
      btn.disabled = false;
    }
  }

  /** Shown after signing in with a one-time password; nothing else works until it is changed. */
  function showPasswordForm() {
    $("pw-username").value = STATE.user ? STATE.user.username : "";
    ["pw-current", "pw-new", "pw-confirm"].forEach((id) => ($(id).value = ""));
    showAuthError("password-error", "");
    showAuthForm("password-form", "pw-current");
  }

  function renderUserChip() {
    const u = STATE.user;
    $("user-chip").innerHTML = `<span class="user-name">${escapeHtml(u.username)}</span>${u.role === "admin" ? '<span class="role-tag">admin</span>' : ""}`;
    ["user-avatar", "profile-avatar"].forEach((id) => ($(id).textContent = u.username[0].toUpperCase()));
    $("nav-admin").hidden = u.role !== "admin";
    fitHeader();
  }

  async function enterApp(user) {
    STATE.user = user;
    if (user.must_change_password) {
      showPasswordForm();
      return;
    }
    renderUserChip();
    document.body.classList.remove("is-locked");
    fitHeader();
    routeFromHash();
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

  async function submitPasswordChange() {
    checkNewPassword("pw-new", "pw-confirm");
    const data = await postJson("/api/auth/change-password", {
      current_password: $("pw-current").value,
      new_password: $("pw-new").value,
    });
    ["pw-current", "pw-new", "pw-confirm"].forEach((id) => ($(id).value = ""));
    await enterApp(data);
    showToast("Password changed.");
  }

  async function confirmSignOut() {
    if (
      STATE.dataset &&
      !(await confirmAction({
        title: "Sign out?",
        body: "Signing out erases your uploaded data and unsaved results. Save to a project or download anything you want to keep first.",
        confirmLabel: "Sign out",
      }))
    )
      return;
    signOut();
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
    document.querySelectorAll("[data-show-login]").forEach((b) => b.addEventListener("click", () => showLogin("")));
    $("btn-show-forgot").addEventListener("click", showForgot);
    $("btn-have-code").addEventListener("click", () => showReset("Enter the one-time code from the email and choose a new password."));
    $("btn-reset-again").addEventListener("click", showForgot);
    onFormSubmit("forgot-form", "forgot-error", submitForgot);
    onFormSubmit("reset-form", "reset-error", submitReset);
    onFormSubmit("password-form", "password-error", submitPasswordChange);
    $("btn-password-signout").addEventListener("click", signOut);
    $("btn-logout").addEventListener("click", confirmSignOut);
    onFormSubmit("profile-username-form", "pf-username-error", saveUsername);
    onFormSubmit("profile-email-form", "pf-email-error", saveEmail);
    onFormSubmit("profile-code-form", "pf-code-error", confirmEmail);
    onFormSubmit("profile-password-form", "pf-password-error", changePassword);
    onFormSubmit("profile-delete-form", "pf-delete-error", deleteAccount);
    $("admin-create-form").addEventListener("submit", createAccount);
    $("btn-admin-refresh").addEventListener("click", loadAdmin);
    $("admin-users-table").addEventListener("click", onAdminAction);
  }

  // ==================== PROFILE ====================
  function renderProfile(p) {
    STATE.user = { ...STATE.user, username: p.username, role: p.role };
    renderUserChip();
    $("profile-summary").textContent =
      `${p.username} · ${p.role === "admin" ? "Administrator" : "User"} · Member since ${fmtDate(p.created_at)} · ` +
      `Signed in on ${p.active_sessions} ${p.active_sessions === 1 ? "device" : "devices"}`;
    $("pf-username").value = p.username;
    $("pf-email").value = p.pending_email || p.email || "";
    $("pf-email-status").innerHTML = !p.email
      ? ""
      : p.email_verified
      ? '<span class="badge badge-pass">Confirmed</span>'
      : '<span class="badge badge-warn">Not confirmed</span>';
    $("pf-email-desc").textContent = p.email_verified
      ? `You can sign in with ${p.email} and use it to reset a forgotten password.`
      : p.email_enabled
      ? "Add and confirm an email so you can sign in with it and reset a forgotten password yourself."
      : "This server is not set up to send email yet, so an address can be saved but not confirmed or used to reset your password.";
    $("profile-code-form").hidden = !p.pending_email;
    if (p.pending_email) $("pf-code-hint").textContent = `Sent to ${p.pending_email}. It works for 15 minutes.`;
    $("btn-save-email").textContent = !p.email_enabled ? "Save email" : p.pending_email ? "Send a new code" : "Send confirmation code";
  }

  async function loadProfile() {
    try {
      renderProfile(await safeJson(await fetch("/api/account")));
    } catch (err) {
      if (STATE.user) showError(`Could not load your profile: ${err.message}`);
    }
  }

  /** Send a profile change with the password typed in its form, then clear that password. */
  async function saveProfile(url, body, passwordId) {
    const data = await postJson(url, { ...body, current_password: $(passwordId).value });
    $(passwordId).value = "";
    renderProfile(data);
    return data;
  }

  async function saveUsername() {
    const data = await saveProfile("/api/account/username", { new_username: $("pf-username").value.trim() }, "pf-username-password");
    showToast(`Your username is now '${data.username}'.`);
  }

  async function saveEmail() {
    const email = $("pf-email").value.trim();
    const data = await saveProfile("/api/account/email", { email }, "pf-email-password");
    if (data.pending_email) {
      showToast(`We emailed a code to ${data.pending_email}.`);
      $("pf-code").focus();
    } else {
      showToast(email ? "Email saved." : "Email removed.");
    }
  }

  async function confirmEmail() {
    renderProfile(await postJson("/api/account/email/confirm", { code: $("pf-code").value }));
    $("pf-code").value = "";
    showToast("Email confirmed.");
  }

  async function changePassword() {
    checkNewPassword("pf-new", "pf-confirm");
    await postJson("/api/auth/change-password", {
      current_password: $("pf-current").value,
      new_password: $("pf-new").value,
    });
    ["pf-current", "pf-new", "pf-confirm"].forEach((id) => ($(id).value = ""));
    showToast("Password changed. Other devices were signed out.");
    loadProfile();
  }

  async function deleteAccount() {
    const current_password = $("pf-delete-password").value;
    if (!current_password) throw new Error("Enter your current password.");
    const ok = await confirmAction({
      title: "Delete your account?",
      body: `The account '${STATE.user.username}' and all of its data in memory will be erased for good.`,
      confirmLabel: "Delete my account",
    });
    if (!ok) return;
    await postJson("/api/account/delete", { current_password });
    window.location.replace("/");
  }

  // ==================== ADMINISTRATION (Users & Audit) ====================
  function showSecret(text, password) {
    const box = $("admin-secret");
    box.innerHTML = `<div>${escapeHtml(text)} One-time password: <code>${escapeHtml(password)}</code>
      <button class="btn btn-secondary btn-sm" type="button">Copy</button>
      <br><span class="field-hint">Shown only once; it stays here until you close it. The person must choose their own password at first sign-in.</span></div>`;
    box.querySelector("button").addEventListener("click", async (e) => {
      try {
        await navigator.clipboard.writeText(password);
        e.target.textContent = "Copied";
      } catch {
        // Clipboard access needs HTTPS or localhost; select the text so it can be copied by hand
        window.getSelection().selectAllChildren(box.querySelector("code"));
      }
    });
    box.append(
      closeButton("Close one-time password", () => {
        box.hidden = true;
        box.textContent = "";
      })
    );
    box.hidden = false;
    box.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function fmtDate(iso) {
    const d = new Date(iso);
    return isNaN(d) ? iso : d.toLocaleDateString();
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
        `<thead><tr><th>Username</th><th>Email</th><th>Role</th><th>Status</th><th>Last sign-in</th><th>Created</th><th>Signed in</th><th>Actions</th></tr></thead><tbody>` +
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
              <td>${u.email ? escapeHtml(u.email) + (u.email_verified ? "" : " (not confirmed)") : "-"}</td>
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
      showError(`Could not load accounts: ${err.message}`);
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
      showError(err.message);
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
        const ok = await confirmAction({
          title: `Reset the password of '${user}'?`,
          body: "They will be signed out and their in-memory data erased.",
          confirmLabel: "Reset password",
        });
        if (!ok) return;
        const data = await safeJson(await post(`${path}/reset-password`));
        showSecret(`Password of '${user}' reset.`, data.temporary_password);
      } else if (action === "disable" || action === "enable") {
        if (
          action === "disable" &&
          !(await confirmAction({
            title: `Disable '${user}'?`,
            body: "They will be signed out at once and cannot sign in until the account is enabled again.",
            confirmLabel: "Disable account",
          }))
        )
          return;
        await safeJson(await post(`${path}/status`, { active: action === "enable" }));
        showToast(`Account '${user}' ${action}d.`);
      } else if (action === "role") {
        await safeJson(await post(`${path}/role`, { role: btn.dataset.role }));
        showToast(`Account '${user}' is now ${btn.dataset.role === "admin" ? "an administrator" : "a user"}.`);
      } else if (action === "delete") {
        const ok = await confirmAction({
          title: `Delete '${user}'?`,
          body: "The account is deleted for good, with its saved projects and unsaved data. This cannot be undone.",
          confirmLabel: "Delete account",
        });
        if (!ok) return;
        await safeJson(await fetch(path, { method: "DELETE" }));
        showToast(`Account '${user}' deleted.`);
      }
      if (user === STATE.user.username && (action === "reset" || action === "disable" || action === "role")) {
        window.location.reload();
        return;
      }
      loadAdmin();
    } catch (err) {
      showError(err.message);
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
      showError(err.message);
      return false;
    }
  }

  async function init() {
    bindEvents();
    bindAuthEvents();
    bindHeaderEvents();
    addPasswordToggles();
    window.addEventListener("hashchange", routeFromHash);
    let me = null;
    try {
      const resp = await nativeFetch("/api/auth/me");
      if (resp.ok) me = await resp.json();
      if (me && !me.authenticated) {
        $("signup-prompt").hidden = me.signup_enabled === false;
        STATE.emailEnabled = me.email_enabled;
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
              <div style="font-size:11.5px;color:var(--ink-muted);font-family:var(--font-mono);">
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
      showNotice(status, `Upload failed: ${err.message}`);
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
      showNotice(status, `Failed to load sample: ${err.message}`);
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
      showNotice(status, `Re-parse failed: ${err.message}`);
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
      showToast(`Validation blocked "${data.filename}" — review the report for exact remediation.`, "error");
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
    $("cfg-tune-section").hidden = !model.tunable;
    $("tune-on").checked = false;
    $("tune-options").hidden = true;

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
    const tune_trials = $("tune-on").checked ? Number($("tune-trials").value) : 0;
    btn.textContent = tune_trials ? "Tuning (up to about a minute)..." : "Running Leakage-Guarded Pipeline...";

    try {
      const resp = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: STATE.dataset.dataset_id,
          model_id: STATE.selectedModelId,
          config: STATE.currentConfig,
          params: STATE.currentParams,
          tune_trials,
        }),
      });
      const data = await safeJson(resp);
      setWorkflowStep(4);
      showRun(data, `/api/runs/${encodeURIComponent(data.run_id)}`, "");
      showToast(`Completed ${data.model_name} in ${data.execution_time_ms} ms.`);
    } catch (err) {
      showNotice(errBox, err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Validate & Apply Model";
    }
  }

  /** Show a run's results in the Workbench. ``savedIn`` is set for runs opened from a project. */
  function showRun(run, url, savedIn) {
    STATE.lastRun = run;
    STATE.lastRunUrl = url;
    renderResults(run);
    if (savedIn) $("res-runtime-meta").textContent += ` · ${savedIn}`;
    $("btn-save-run").hidden = !!savedIn;
    $("btn-download-model").hidden = !run.has_model;
    $("panel-results").hidden = false;
    const reveal = () => $("panel-results").scrollIntoView({ behavior: "smooth", block: "start" });
    if ($("view-workbench").classList.contains("is-active")) return reveal();
    window.addEventListener("hashchange", () => setTimeout(reveal, 0), { once: true });
    navigate("workbench");
  }

  async function openSavedDataset(url) {
    const data = await postJson(url);
    navigate("workbench");
    handleIngestionResponse(data);
  }

  /** Draw (or redraw, after a theme change) the charts of the last run. */
  function drawCharts() {
    if (!STATE.lastRun) return;
    // A hidden canvas has no size to draw into: wait until its view is shown again
    STATE.chartsStale = !$("view-workbench").classList.contains("is-active");
    if (STATE.chartsStale) return;
    (STATE.lastRun.charts || []).forEach((chartSpec, idx) => {
      window.DSCharts.render($(`chart-canvas-${idx}`), chartSpec);
    });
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
    requestAnimationFrame(drawCharts);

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
    const settings = Object.entries(res.params_used || {});
    if (settings.length) {
      const h = document.createElement("h3");
      h.className = "sub-title";
      h.style.marginTop = "18px";
      h.textContent = res.tuning ? "Settings Used (Chosen by Tuning)" : "Settings Used";
      const wrap = document.createElement("div");
      renderTableInto(wrap, ["Setting", "Value"], settings.map(([k, v]) => ({ Setting: k, Value: v })));
      diagPane.append(h, wrap);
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
        navigate(el.dataset.nav);
      });
    });

    // Guide modal
    $("btn-open-guide").addEventListener("click", openGuide);
    $("btn-footer-guide").addEventListener("click", openGuide);
    $("guide-modal").addEventListener("close", onGuideClosed); // any way of closing, Esc included
    $("btn-close-guide").addEventListener("click", () => $("guide-modal").close());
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
        $("guide-modal").close();
      }
    });

    // Session purge (Right to Immediate Erasure)
    $("btn-purge-session").addEventListener("click", async () => {
      if (
        STATE.dataset &&
        !(await confirmAction({
          title: "Erase your data?",
          body: "Your uploaded datasets and unsaved results will be erased from server memory. Saved projects are kept.",
          confirmLabel: "Erase data",
        }))
      )
        return;
      try {
        const resp = await fetch("/api/session/purge", { method: "DELETE" });
        const res = await safeJson(resp);
        STATE.dataset = null;
        STATE.selectedModelId = null;
        STATE.lastRun = null;
        window.SFProjects.forgetSession();
        if ($("view-projects").classList.contains("is-active")) window.SFProjects.refresh();
        $("panel-validation").hidden = true;
        $("panel-modeling").hidden = true;
        $("panel-results").hidden = true;
        setWorkflowStep(1);
        showToast(res.message || "Session data erased.");
      } catch (err) {
        showError(`Session purge failed: ${err.message}`);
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
    $("tune-on").addEventListener("change", (e) => ($("tune-options").hidden = !e.target.checked));
    $("btn-save-run").addEventListener("click", () =>
      window.SFProjects.save(STATE.lastRun.run_id).catch((err) => showError(err.message))
    );
    window.SFProjects.init({
      getJson: async (url) => safeJson(await fetch(url)),
      del: async (url) => safeJson(await fetch(url, { method: "DELETE" })),
      postJson,
      onFormSubmit,
      showAuthError,
      showToast,
      showError,
      confirmAction,
      showRun,
      openDataset: openSavedDataset,
    });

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
      const url = `${STATE.lastRunUrl}/download/${encodeURIComponent(fmt)}`;
      const label = { bundle: "reproducibility bundle", model: "trained model" }[fmt] || `${fmt.toUpperCase()} export`;
      downloadFile(url, `${STATE.lastRun.model_id}_${fmt}`).then((ok) => ok && showToast(`Downloaded ${label}.`));
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
