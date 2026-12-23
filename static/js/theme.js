/**
 * Light/dark theme. Loaded in <head> so the saved choice applies before the first paint.
 * The choice is "system" (follow the device, the default), "light" or "dark".
 */
(function () {
  const KEY = "sf_theme";
  const device = window.matchMedia("(prefers-color-scheme: dark)");

  let unsaved = null; // used when the browser blocks storage

  function choice() {
    let saved = unsaved;
    try {
      saved = localStorage.getItem(KEY);
    } catch {
      // Storage blocked: keep the choice for this page only
    }
    return saved === "light" || saved === "dark" ? saved : "system";
  }

  function current() {
    const c = choice();
    return c === "system" ? (device.matches ? "dark" : "light") : c;
  }

  function apply() {
    document.documentElement.dataset.theme = current();
    document.dispatchEvent(new CustomEvent("themechange"));
  }

  window.SFTheme = {
    choice,
    current,
    set(value) {
      try {
        if (value === "system") localStorage.removeItem(KEY);
        else localStorage.setItem(KEY, value);
      } catch {
        unsaved = value;
      }
      apply();
    },
  };

  device.addEventListener("change", apply);
  window.addEventListener("storage", (e) => e.key === KEY && apply()); // changed in another tab
  apply();
})();
