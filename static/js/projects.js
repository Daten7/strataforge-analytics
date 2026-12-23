/**
 * Projects view: saved projects, run history and side-by-side comparison.
 * app.js provides the shared helpers and shows a run's full results (window.SFProjects.init).
 */
(function () {
  const SESSION = "session"; // pseudo-project: runs of this sign-in that are still in memory
  const MAX_COMPARE = 5;
  let api = null;
  let projects = [];
  let current = SESSION;
  let runs = [];
  const picked = new Map(); // key -> run; kept while switching projects, so runs can be compared across them

  const $ = (id) => document.getElementById(id);
  const keyOf = (run) => run.run_id; // the same run saved in two projects is still one run
  const fmtValue = (v) => (v === null || v === undefined || v === "" ? "–" : typeof v === "object" ? JSON.stringify(v) : String(v));
  const fmtWhen = (iso) => new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });

  // ---- Which metrics can be ranked, and which way ----
  const LOWER_IS_BETTER = /\b(RMSE|MAE|MAPE|AIC|BIC)\b|Davies/i;
  const HIGHER_IS_BETTER = /R²|Accuracy|\bF1\b|Precision|Recall|AUC|Silhouette|Concordance|Calinski/i;
  // AutoML names its winner's scores differently
  const SAME_METRIC = {
    "Winner Test R²": "Test R²",
    "Winner Test RMSE": "Test RMSE",
    "Winner Test Accuracy": "Test Accuracy",
    "Winner Test F1": "Weighted F1",
  };

  function metricsOf(run) {
    return Object.fromEntries(Object.entries(run.metrics || {}).map(([k, v]) => [SAME_METRIC[k] || k, v]));
  }

  /** Why these runs' scores cannot be ranked against each other (empty: they can). */
  function differences(list) {
    const differ = (pick) => new Set(list.map((r) => JSON.stringify(pick(r) ?? null))).size > 1;
    const out = [];
    if (differ((r) => r.data_key)) out.push("they use different data");
    if (differ((r) => r.target)) out.push("they predict different columns");
    // Scores of models without a target (such as clusters) depend on the columns they were given
    if (list.some((r) => !r.target) && differ((r) => r.features)) out.push("they use different columns");
    if (differ((r) => [(r.params || {}).test_size, (r.params || {}).horizon])) out.push("they hold out different test rows");
    return out;
  }

  /** Index set of the best values in a row, or an empty set if the row has no better direction. */
  function bestOf(name, values) {
    const best = new Set();
    if (/^Train\b/i.test(name) || !values.every((v) => v === undefined || v === null || typeof v === "number")) return best;
    const sign = LOWER_IS_BETTER.test(name) ? -1 : HIGHER_IS_BETTER.test(name) ? 1 : 0;
    const numbers = values.filter((v) => typeof v === "number");
    if (!sign || numbers.length < 2 || new Set(numbers).size < 2) return best;
    const top = Math.max(...numbers.map((v) => v * sign));
    values.forEach((v, i) => typeof v === "number" && v * sign === top && best.add(i));
    return best;
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function button(label, className, onClick) {
    const b = el("button", `btn btn-sm ${className}`, label);
    b.type = "button";
    b.addEventListener("click", async () => {
      b.disabled = true;
      try {
        await onClick();
      } catch (err) {
        api.showError(err.message);
      } finally {
        b.disabled = false;
      }
    });
    return b;
  }

  const base = (run) =>
    run.project_id
      ? `/api/projects/${encodeURIComponent(run.project_id)}/runs/${encodeURIComponent(run.id)}`
      : `/api/runs/${encodeURIComponent(run.id)}`;

  // ---- Project list ----
  function renderProjects(usage) {
    const list = $("project-list");
    list.innerHTML = "";
    const add = (id, name, detail) => {
      const b = el("button", `project-row${id === current ? " is-selected" : ""}`);
      b.type = "button";
      b.setAttribute("aria-pressed", String(id === current));
      b.append(el("span", "project-row-name", name), el("span", "project-row-meta", detail));
      b.addEventListener("click", () => open(id));
      list.appendChild(b);
    };
    add(SESSION, "This session", "Unsaved work, erased at sign-out");
    projects.forEach((p) => add(p.id, p.name, `${p.runs} ${p.runs === 1 ? "run" : "runs"} · updated ${fmtWhen(p.updated_at)}`));
    if (usage) {
      const mb = (n) => (n / 1048576).toFixed(n < 10485760 ? 1 : 0);
      $("project-usage").textContent = `${mb(usage.bytes_used)} of ${mb(usage.bytes_allowed)} MB used`;
    }
  }

  async function refresh() {
    try {
      const data = await api.getJson("/api/projects");
      projects = data.projects;
      if (current !== SESSION && !projects.some((p) => p.id === current)) current = SESSION;
      renderProjects(data);
      await loadRuns();
    } catch (err) {
      api.showError(err.message);
    }
  }

  async function open(id) {
    current = id;
    renderProjects();
    try {
      await loadRuns();
    } catch (err) {
      api.showError(err.message);
    }
  }

  // ---- Runs ----
  async function loadRuns() {
    const wanted = current;
    const data = await api.getJson(wanted === SESSION ? "/api/runs" : `/api/projects/${encodeURIComponent(wanted)}`);
    if (wanted !== current) return; // another project was opened meanwhile
    runs = data.runs.map((r) => (wanted === SESSION ? r : { ...r, project_id: wanted, project_name: data.name }));
    $("runs-heading").textContent = wanted === SESSION ? "This session" : data.name;
    $("runs-desc").textContent =
      wanted === SESSION
        ? "Every model you ran since signing in. Save the ones you want to keep."
        : "Runs you saved, each with its data file, outputs and trained model.";
    $("project-actions").hidden = wanted === SESSION;
    renderRuns();
    renderComparison();
  }

  function headline(run) {
    const entries = Object.entries(run.metrics || {}).filter(([k, v]) => typeof v === "number" && !/^Train\b/i.test(k));
    const [name, value] = entries.find(([k]) => HIGHER_IS_BETTER.test(k) || LOWER_IS_BETTER.test(k)) || entries[0] || [];
    return name ? `${name}: ${value}` : "–";
  }

  function renderRuns() {
    const table = $("runs-table");
    table.innerHTML = "";
    $("runs-empty").hidden = runs.length > 0;
    $("runs-scroll").hidden = runs.length === 0;
    $("runs-empty").textContent =
      current === SESSION ? "No runs yet. Load data in the Workbench and apply a model." : "Nothing saved here yet. Use “Save to project” on a run.";
    const head = table.createTHead().insertRow();
    ["Compare", "Run", "Main result", "Data", "Actions"].forEach((h) => {
      const th = el("th", "", h);
      th.scope = "col";
      head.appendChild(th);
    });
    const body = table.createTBody();
    runs.forEach((run) => {
      const row = body.insertRow();
      if (run.locked) return renderLocked(row, run);
      const box = document.createElement("input");
      box.type = "checkbox";
      box.checked = picked.has(keyOf(run));
      box.setAttribute("aria-label", `Compare ${run.model_name}, ${fmtWhen(run.completed_at)}`);
      box.addEventListener("change", () => {
        if (box.checked && picked.size >= MAX_COMPARE) {
          box.checked = false;
          return api.showError(`You can compare up to ${MAX_COMPARE} runs at a time.`);
        }
        if (box.checked) picked.set(keyOf(run), run);
        else picked.delete(keyOf(run));
        renderComparison();
      });
      row.insertCell().appendChild(box);
      const model = row.insertCell();
      model.className = "cell-wrap";
      model.append(el("strong", "", run.model_name));
      if (run.encrypted) model.append(" ", el("span", "badge badge-pass", "Encrypted"));
      if (run.tuned) model.append(" ", el("span", "badge badge-info", "Tuned"));
      model.append(el("span", "cell-sub", fmtWhen(run.completed_at)));
      if (run.note) model.append(el("span", "cell-sub", `Note: ${run.note}`));
      row.insertCell().textContent = headline(run);
      const data = row.insertCell();
      data.className = "cell-wrap";
      data.append(run.dataset);
      if (run.target) data.append(el("span", "cell-sub", `Target: ${run.target}`));
      const actions = el("div", "run-actions");
      actions.append(button("Open", "btn-secondary", () => openRun(run)));
      if (run.project_id) {
        actions.append(
          button("Use data", "btn-secondary", () => api.openDataset(`/api/projects/${run.project_id}/datasets/${run.dataset_id}/open`)),
          button("Delete", "btn-outline-danger", () => deleteRun(run))
        );
      } else {
        actions.append(button("Save", "btn-secondary", () => save(run.run_id)));
      }
      row.insertCell().appendChild(actions);
    });
  }

  /** An encrypted run the server has no key for: it can only be deleted. */
  function renderLocked(row, run) {
    row.insertCell();
    const cell = row.insertCell();
    cell.colSpan = 3;
    cell.className = "cell-wrap";
    cell.append(el("strong", "", "Encrypted run"), el("span", "cell-sub", `Saved ${fmtWhen(run.saved_at)}. ${run.locked}`));
    row.insertCell().appendChild(button("Delete", "btn-outline-danger", () => deleteRun({ ...run, model_name: "This run" })));
  }

  async function openRun(run) {
    const result = await api.getJson(base(run));
    api.showRun(result, base(run), run.project_id ? `Saved in “${run.project_name}”` : "");
  }

  async function deleteRun(run) {
    const ok = await api.confirmAction({
      title: "Delete this run?",
      body: `${run.model_name} and its outputs are deleted from “${run.project_name}”. Its data file goes too, unless another run there uses it. This cannot be undone.`,
      confirmLabel: "Delete run",
    });
    if (!ok) return;
    await api.del(base(run));
    picked.delete(keyOf(run));
    api.showToast("Run deleted.");
    await refresh();
  }

  // ---- Comparison ----
  function renderComparison() {
    const list = [...picked.values()];
    const panel = $("panel-compare");
    panel.hidden = list.length === 0;
    if (!list.length) return;
    const ready = list.length > 1;
    $("compare-scroll").hidden = !ready;
    const note = $("compare-note");
    if (!ready) {
      note.className = "compat-box";
      note.textContent = "Tick at least one more run to compare.";
      return;
    }
    const why = differences(list);
    note.className = `compat-box ${why.length ? "is-incompat" : "is-ready"}`;
    note.textContent = why.length
      ? `These scores cannot be ranked against each other: ${why.join(", ")}.`
      : "These runs use the same data and are scored the same way. The best score in each row is marked.";

    const table = $("compare-table");
    table.innerHTML = "";
    const head = table.createTHead().insertRow();
    head.appendChild(el("th", "", "")).scope = "col";
    list.forEach((run) => {
      const th = el("th", "", run.model_name);
      th.scope = "col";
      th.append(el("span", "cell-sub", fmtWhen(run.completed_at)));
      head.appendChild(th);
    });
    const body = table.createTBody();
    const section = (title) => {
      const th = el("th", "compare-section", title);
      th.colSpan = list.length + 1;
      th.scope = "colgroup";
      body.insertRow().appendChild(th);
    };
    const line = (name, values, best) => {
      const row = body.insertRow();
      const th = el("th", "", name);
      th.scope = "row";
      row.appendChild(th);
      const changed = !best && new Set(values.map(fmtValue)).size > 1;
      values.forEach((v, i) => {
        const cell = row.insertCell();
        cell.className = `cell-wrap${changed ? " is-different" : ""}`;
        cell.textContent = fmtValue(v);
        if (best && best.has(i)) cell.append(" ", el("span", "badge badge-pass", "Best"));
      });
    };
    const union = (pick) => [...new Set(list.flatMap((r) => Object.keys(pick(r) || {})))];

    section("Results");
    const metrics = list.map(metricsOf);
    union(metricsOf).forEach((name) => {
      const values = metrics.map((m) => m[name]);
      line(name, values, why.length ? new Set() : bestOf(name, values));
    });
    section("Settings");
    line("Tuned", list.map((r) => (r.tuned ? "Yes" : "No")));
    union((r) => r.params).forEach((name) => line(name, list.map((r) => (r.params || {})[name])));
    section("Data");
    line("File", list.map((r) => r.dataset));
    line("Target", list.map((r) => r.target));
    line("Features", list.map((r) => (r.features ? r.features.join(", ") : null)));
  }

  // ---- Save dialog ----
  let savingRunId = null;

  async function save(runId) {
    savingRunId = runId;
    projects = (await api.getJson("/api/projects")).projects;
    const select = $("save-project");
    select.innerHTML = "";
    projects.forEach((p) => select.add(new Option(p.name, p.id)));
    select.add(new Option("New project…", ""));
    if (projects.some((p) => p.id === current)) select.value = current;
    $("save-note").value = "";
    $("save-name").value = "";
    $("save-encrypt").checked = true;
    showEncryptHint();
    api.showAuthError("save-error", "");
    toggleNewName();
    $("save-modal").showModal();
    (select.value ? $("save-note") : $("save-name")).focus();
  }

  function toggleNewName() {
    $("save-name-group").hidden = $("save-project").value !== "";
  }

  function showEncryptHint() {
    const on = $("save-encrypt").checked;
    $("save-encrypt-on").hidden = !on;
    $("save-encrypt-off").hidden = on;
  }

  async function submitSave() {
    let id = $("save-project").value;
    if (!id) {
      const created = await api.postJson("/api/projects", { name: $("save-name").value });
      id = created.id;
      // If saving fails now, a second try uses the project just created
      $("save-project").add(new Option(created.name, id), 0);
      $("save-project").value = id;
      toggleNewName();
    }
    const name = $("save-project").selectedOptions[0].textContent;
    await api.postJson(`/api/projects/${encodeURIComponent(id)}/runs`, {
      run_id: savingRunId,
      note: $("save-note").value,
      encrypt: $("save-encrypt").checked,
    });
    $("save-modal").close();
    api.showToast(`Saved to “${name}”.`);
    if ($("view-projects").classList.contains("is-active")) await refresh();
  }

  // ---- Events ----
  function init(helpers) {
    api = helpers;
    api.onFormSubmit("project-form", "project-error", async () => {
      const created = await api.postJson("/api/projects", { name: $("project-name").value });
      $("project-name").value = "";
      current = created.id;
      await refresh();
    });
    api.onFormSubmit("save-form", "save-error", submitSave);
    api.onFormSubmit("rename-form", "rename-error", async () => {
      await api.postJson(`/api/projects/${encodeURIComponent(current)}`, { name: $("rename-name").value });
      $("rename-modal").close();
      await refresh();
    });
    $("save-project").addEventListener("change", toggleNewName);
    $("save-encrypt").addEventListener("change", showEncryptHint);
    $("btn-save-cancel").addEventListener("click", () => $("save-modal").close());
    $("btn-rename-cancel").addEventListener("click", () => $("rename-modal").close());
    $("btn-project-rename").addEventListener("click", () => {
      api.showAuthError("rename-error", "");
      $("rename-name").value = $("runs-heading").textContent;
      $("rename-modal").showModal();
      $("rename-name").select();
    });
    $("btn-project-delete").addEventListener("click", async () => {
      const id = current;
      const ok = await api.confirmAction({
        title: "Delete this project?",
        body: `“${$("runs-heading").textContent}” and everything saved in it (${runs.length} ${runs.length === 1 ? "run" : "runs"}, data files and trained models) is deleted for good. This cannot be undone.`,
        confirmLabel: "Delete project",
      });
      if (!ok) return;
      try {
        await api.del(`/api/projects/${encodeURIComponent(id)}`);
        picked.forEach((run, key) => run.project_id === id && picked.delete(key));
        current = SESSION;
        api.showToast("Project deleted.");
        await refresh();
      } catch (err) {
        api.showError(err.message);
      }
    });
    $("btn-compare-clear").addEventListener("click", () => {
      picked.clear();
      renderRuns();
      renderComparison();
    });
  }

  /** After Purge Data: runs that were only in memory are gone. */
  function forgetSession() {
    picked.forEach((run, key) => run.project_id || picked.delete(key));
  }

  window.SFProjects = { init, refresh, save, forgetSession };
})();
