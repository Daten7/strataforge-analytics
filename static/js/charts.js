/**
 * Zero-dependency HiDPI Canvas scientific charting engine.
 * Supports: scatter_diagonal, scatter_zero, scatter_grouped, bar, barh,
 * confusion_matrix, heatmap, roc, multi_line, forecast.
 */
(function () {
  // Both palettes keep neighbouring colours apart for colour-blind readers and hold 3:1
  // contrast against their own chart surface. The order matters; keep the two in step.
  const THEMES = {
    light: {
      palette: ["#008b7e", "#e0701f", "#2e6fc4", "#b8354a", "#7a55c7", "#4f8a1f", "#d9689f", "#ba8800"],
      surface: "#ffffff",
      grid: "#eceae3",
      axis: "#ccc8be",
      tick: "#6e6d68",
      label: "#4a4a46",
      ink: "#171717",
      reference: "#8a8a85",
      alert: "#b42318",
      caution: "#a15c07",
      cellPositive: "15, 110, 102",
      cellNegative: "180, 35, 24",
      areaFill: "rgba(0, 139, 126, 0.14)",
      bandFill: "rgba(224, 112, 31, 0.16)",
    },
    dark: {
      palette: ["#1fa594", "#d9732b", "#4a90e2", "#dc5a62", "#9a82e6", "#4f9a2a", "#d9598f", "#c2920f"],
      surface: "#1b1e23",
      grid: "#2b2f36",
      axis: "#4a505a",
      tick: "#a3a8b0",
      label: "#c3c7cd",
      ink: "#eceef1",
      reference: "#7d838d",
      alert: "#f0776c",
      caution: "#e0a94a",
      cellPositive: "24, 130, 119",
      cellNegative: "190, 60, 50",
      areaFill: "rgba(31, 165, 148, 0.2)",
      bandFill: "rgba(217, 115, 43, 0.22)",
    },
  };
  let T = THEMES.light; // set at the start of every render

  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(320, Math.floor(rect.width || 480));
    const h = Math.max(240, Math.floor(rect.height || 290));
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = T.surface;
    ctx.fillRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function fmtTick(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "";
    const abs = Math.abs(v);
    if (abs >= 1e6) return (v / 1e6).toFixed(1) + "M";
    if (abs >= 1e4) return (v / 1e3).toFixed(1) + "k";
    if (abs >= 100) return v.toFixed(0);
    if (abs >= 1) return v.toFixed(2);
    return v.toFixed(3);
  }

  function drawAxes(ctx, pad, w, h, xMin, xMax, yMin, yMax, xLabel, yLabel) {
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    ctx.strokeStyle = T.grid;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + (ph * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(w - pad.right, y);
      ctx.stroke();

      const yVal = yMax - ((yMax - yMin) * i) / 4;
      ctx.fillStyle = T.tick;
      ctx.font = "11px 'IBM Plex Mono', monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(fmtTick(yVal), pad.left - 8, y);
    }

    for (let i = 0; i <= 4; i++) {
      const x = pad.left + (pw * i) / 4;
      const xVal = xMin + ((xMax - xMin) * i) / 4;
      ctx.fillStyle = T.tick;
      ctx.font = "11px 'IBM Plex Mono', monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(fmtTick(xVal), x, h - pad.bottom + 7);
    }

    ctx.strokeStyle = T.axis;
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, h - pad.bottom);
    ctx.lineTo(w - pad.right, h - pad.bottom);
    ctx.stroke();

    if (xLabel) {
      ctx.fillStyle = T.label;
      ctx.font = "600 11px 'Plus Jakarta Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(xLabel, pad.left + pw / 2, h - 10);
    }
    if (yLabel) {
      ctx.save();
      ctx.translate(13, pad.top + ph / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillStyle = T.label;
      ctx.font = "600 11px 'Plus Jakarta Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(yLabel, 0, 0);
      ctx.restore();
    }
  }

  function renderScatter(canvas, spec) {
    const { ctx, w, h } = setupCanvas(canvas);
    const pts = (spec.points || []).filter((p) => p.x !== null && p.y !== null);
    if (!pts.length) return;

    const pad = { top: 22, right: 22, bottom: 44, left: 78 };
    const xs = pts.map((p) => Number(p.x));
    const ys = pts.map((p) => Number(p.y));
    let xMin = Math.min(...xs);
    let xMax = Math.max(...xs);
    let yMin = Math.min(...ys);
    let yMax = Math.max(...ys);
    if (spec.type === "scatter_diagonal") {
      const lo = Math.min(xMin, yMin);
      const hi = Math.max(xMax, yMax);
      xMin = yMin = lo;
      xMax = yMax = hi;
    }
    if (xMin === xMax) { xMin -= 1; xMax += 1; }
    if (yMin === yMax) { yMin -= 1; yMax += 1; }
    const xPad = (xMax - xMin) * 0.06;
    const yPad = (yMax - yMin) * 0.06;
    xMin -= xPad; xMax += xPad; yMin -= yPad; yMax += yPad;

    drawAxes(ctx, pad, w, h, xMin, xMax, yMin, yMax, spec.x_label, spec.y_label);
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const tx = (v) => pad.left + ((v - xMin) / (xMax - xMin)) * pw;
    const ty = (v) => h - pad.bottom - ((v - yMin) / (yMax - yMin)) * ph;

    if (spec.type === "scatter_diagonal") {
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = T.alert;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(tx(xMin), ty(xMin));
      ctx.lineTo(tx(xMax), ty(xMax));
      ctx.stroke();
      ctx.restore();
    } else if (spec.type === "scatter_zero" && yMin < 0 && yMax > 0) {
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = T.caution;
      ctx.beginPath();
      ctx.moveTo(pad.left, ty(0));
      ctx.lineTo(w - pad.right, ty(0));
      ctx.stroke();
      ctx.restore();
    }

    const groups = [...new Set(pts.map((p) => p.group || "default"))];
    pts.forEach((p) => {
      const gIdx = groups.indexOf(p.group || "default");
      let color = T.palette[gIdx % T.palette.length];
      if (p.group === "Anomaly") color = T.alert;
      if (p.group === "Normal") color = T.palette[0];
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.78;
      ctx.beginPath();
      ctx.arc(tx(Number(p.x)), ty(Number(p.y)), p.group === "Anomaly" ? 4.5 : 3.5, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.globalAlpha = 1;

    if (spec.type === "scatter_grouped" && groups.length > 1) {
      let lx = pad.left + 8;
      groups.slice(0, 6).forEach((g, idx) => {
        let color = T.palette[idx % T.palette.length];
        if (g === "Anomaly") color = T.alert;
        if (g === "Normal") color = T.palette[0];
        ctx.fillStyle = color;
        ctx.fillRect(lx, 6, 9, 9);
        ctx.fillStyle = T.ink;
        ctx.font = "11px 'Plus Jakarta Sans', sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText(g, lx + 13, 5);
        lx += ctx.measureText(g).width + 26;
      });
    }
  }

  function renderBar(canvas, spec) {
    const { ctx, w, h } = setupCanvas(canvas);
    const labels = spec.labels || [];
    const values = (spec.values || []).map((v) => Number(v || 0));
    if (!labels.length) return;

    const pad = { top: 20, right: 20, bottom: 52, left: 64 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const maxV = Math.max(...values, 1e-6) * 1.12;

    drawAxes(ctx, pad, w, h, 0, labels.length, 0, maxV, "", "");
    // Cover numeric x-ticks
    ctx.fillStyle = T.surface;
    ctx.fillRect(pad.left - 10, h - pad.bottom + 2, pw + 25, pad.bottom - 2);

    const barW = Math.min(48, (pw / labels.length) * 0.65);
    const step = pw / labels.length;
    labels.forEach((lab, i) => {
      const x = pad.left + step * i + (step - barW) / 2;
      const bh = (values[i] / maxV) * ph;
      const y = h - pad.bottom - bh;
      ctx.fillStyle = T.palette[0];
      ctx.fillRect(x, y, barW, bh);

      ctx.fillStyle = T.ink;
      ctx.font = "10.5px 'IBM Plex Mono', monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(fmtTick(values[i]), x + barW / 2, y - 3);

      ctx.fillStyle = T.label;
      ctx.font = "11px 'Plus Jakarta Sans', sans-serif";
      ctx.textBaseline = "top";
      const shortLab = String(lab).length > 12 ? String(lab).slice(0, 11) + "…" : String(lab);
      ctx.fillText(shortLab, x + barW / 2, h - pad.bottom + 8);
    });
  }

  function renderBarH(canvas, spec) {
    const { ctx, w, h } = setupCanvas(canvas);
    const labels = (spec.labels || []).slice(0, 10);
    const values = (spec.values || []).slice(0, 10).map((v) => Number(v || 0));
    if (!labels.length) return;

    const pad = { top: 14, right: 70, bottom: 16, left: 195 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const maxV = Math.max(...values.map(Math.abs), 1e-6);
    const rowH = ph / labels.length;
    const barH = Math.min(20, rowH * 0.62);

    labels.forEach((lab, i) => {
      const y = pad.top + i * rowH + (rowH - barH) / 2;
      const bw = Math.max(2, (Math.abs(values[i]) / maxV) * pw);

      ctx.fillStyle = T.label;
      ctx.font = "11.5px 'Plus Jakarta Sans', sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const shortLab = String(lab).length > 26 ? String(lab).slice(0, 25) + "…" : String(lab);
      ctx.fillText(shortLab, pad.left - 10, y + barH / 2);

      ctx.fillStyle = T.palette[0];
      ctx.fillRect(pad.left, y, bw, barH);

      ctx.fillStyle = T.ink;
      ctx.font = "11px 'IBM Plex Mono', monospace";
      ctx.textAlign = "left";
      ctx.fillText(fmtTick(values[i]) + (spec.unit ? " " + spec.unit : ""), pad.left + bw + 6, y + barH / 2);
    });
  }

  function renderMatrix(canvas, spec) {
    const { ctx, w, h } = setupCanvas(canvas);
    const mat = spec.matrix || [];
    const colLabels = spec.labels || [];
    const rowLabels = spec.row_labels || colLabels;
    if (!mat.length) return;

    const isCorr = spec.type === "heatmap";
    const pad = { top: 28, right: 16, bottom: 42, left: 82 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const nR = mat.length;
    const nC = mat[0].length;
    const cw = pw / nC;
    const ch = ph / nR;

    let maxVal = 1;
    if (!isCorr) {
      maxVal = Math.max(1, ...mat.flat().map((v) => Number(v || 0)));
    }

    for (let r = 0; r < nR; r++) {
      for (let c = 0; c < nC; c++) {
        const val = Number(mat[r][c] || 0);
        if (isCorr) {
          const intensity = Math.min(1, Math.abs(val));
          ctx.fillStyle = val >= 0
            ? `rgba(${T.cellPositive}, ${0.12 + intensity * 0.78})`
            : `rgba(${T.cellNegative}, ${0.12 + intensity * 0.78})`;
        } else {
          const alpha = 0.08 + (val / maxVal) * 0.82;
          ctx.fillStyle = `rgba(${T.cellPositive}, ${alpha})`;
        }
        const x = pad.left + c * cw;
        const y = pad.top + r * ch;
        ctx.fillRect(x, y, cw - 1, ch - 1);

        const dark = isCorr ? Math.abs(val) > 0.55 : val / maxVal > 0.55;
        ctx.fillStyle = dark || T === THEMES.dark ? "#ffffff" : T.ink;
        ctx.font = "600 11px 'IBM Plex Mono', monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(isCorr ? val.toFixed(2) : String(val), x + cw / 2, y + ch / 2);
      }
      ctx.fillStyle = T.label;
      ctx.font = "11px 'Plus Jakarta Sans', sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const rl = String(rowLabels[r] || r);
      ctx.fillText(rl.length > 10 ? rl.slice(0, 9) + "…" : rl, pad.left - 6, pad.top + r * ch + ch / 2);
    }

    for (let c = 0; c < nC; c++) {
      ctx.fillStyle = T.label;
      ctx.font = "11px 'Plus Jakarta Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      const cl = String(colLabels[c] || c);
      ctx.fillText(cl.length > 10 ? cl.slice(0, 9) + "…" : cl, pad.left + c * cw + cw / 2, h - pad.bottom + 8);
    }
  }

  function renderROC(canvas, spec) {
    const { ctx, w, h } = setupCanvas(canvas);
    const pts = spec.points || [];
    const pad = { top: 20, right: 20, bottom: 44, left: 56 };
    drawAxes(ctx, pad, w, h, 0, 1, 0, 1, "False Positive Rate", "True Positive Rate");
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const tx = (v) => pad.left + v * pw;
    const ty = (v) => h - pad.bottom - v * ph;

    // Chance diagonal
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = T.reference;
    ctx.beginPath();
    ctx.moveTo(tx(0), ty(0));
    ctx.lineTo(tx(1), ty(1));
    ctx.stroke();
    ctx.restore();

    if (pts.length) {
      ctx.fillStyle = T.areaFill;
      ctx.beginPath();
      ctx.moveTo(tx(0), ty(0));
      pts.forEach((p) => ctx.lineTo(tx(p.x), ty(p.y)));
      ctx.lineTo(tx(1), ty(0));
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = T.palette[0];
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      pts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(tx(p.x), ty(p.y)) : ctx.lineTo(tx(p.x), ty(p.y))));
      ctx.stroke();
    }
  }

  function renderLines(canvas, spec) {
    const { ctx, w, h } = setupCanvas(canvas);
    const labels = spec.labels || [];
    let series = [];
    if (spec.type === "forecast") {
      series = [
        { name: "Historical", values: spec.historical || [], color: T.palette[0] },
        { name: "Forecast", values: spec.forecast || [], color: T.palette[1], dashed: true },
      ];
    } else {
      series = (spec.series || []).map((s, idx) => ({ ...s, color: T.palette[idx % T.palette.length] }));
    }

    const allVals = series.flatMap((s) => s.values).concat(spec.ci_low || [], spec.ci_high || []).filter((v) => v !== null && v !== undefined);
    if (!allVals.length || !labels.length) return;

    const pad = { top: 28, right: 20, bottom: 42, left: 60 };
    let yMin = Math.min(...allVals);
    let yMax = Math.max(...allVals);
    if (yMin === yMax) { yMin -= 1; yMax += 1; }
    const yPad = (yMax - yMin) * 0.08;
    yMin -= yPad; yMax += yPad;

    drawAxes(ctx, pad, w, h, 0, labels.length - 1, yMin, yMax, "", "");
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    // Replace x ticks with date/timeline labels
    ctx.fillStyle = T.surface;
    ctx.fillRect(pad.left - 10, h - pad.bottom + 2, pw + 25, pad.bottom - 2);
    const tickCount = Math.min(5, labels.length);
    for (let i = 0; i < tickCount; i++) {
      const idx = Math.round((i * (labels.length - 1)) / Math.max(tickCount - 1, 1));
      const x = pad.left + (idx / Math.max(labels.length - 1, 1)) * pw;
      ctx.fillStyle = T.tick;
      ctx.font = "10.5px 'IBM Plex Mono', monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(String(labels[idx]).slice(0, 10), x, h - pad.bottom + 8);
    }

    const tx = (i) => pad.left + (i / Math.max(labels.length - 1, 1)) * pw;
    const ty = (v) => h - pad.bottom - ((v - yMin) / (yMax - yMin)) * ph;

    // Draw CI band for forecasts
    if (spec.type === "forecast" && spec.ci_low && spec.ci_high) {
      const validIdxs = [];
      for (let i = 0; i < labels.length; i++) {
        if (spec.ci_low[i] !== null && spec.ci_high[i] !== null) validIdxs.push(i);
      }
      if (validIdxs.length >= 2) {
        ctx.fillStyle = T.bandFill;
        ctx.beginPath();
        validIdxs.forEach((idx, k) => (k === 0 ? ctx.moveTo(tx(idx), ty(spec.ci_high[idx])) : ctx.lineTo(tx(idx), ty(spec.ci_high[idx]))));
        for (let k = validIdxs.length - 1; k >= 0; k--) {
          const idx = validIdxs[k];
          ctx.lineTo(tx(idx), ty(spec.ci_low[idx]));
        }
        ctx.closePath();
        ctx.fill();
      }
    }

    // Draw lines
    series.forEach((s) => {
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      if (s.dashed) ctx.setLineDash([5, 3]);
      ctx.beginPath();
      let started = false;
      s.values.forEach((v, i) => {
        if (v === null || v === undefined) {
          started = false;
          return;
        }
        if (!started) {
          ctx.moveTo(tx(i), ty(v));
          started = true;
        } else {
          ctx.lineTo(tx(i), ty(v));
        }
      });
      ctx.stroke();
      ctx.restore();
    });

    // Legend
    let lx = pad.left + 4;
    series.forEach((s) => {
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, 8, 12, 3);
      ctx.fillStyle = T.ink;
      ctx.font = "11px 'Plus Jakarta Sans', sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(s.name, lx + 16, 9);
      lx += ctx.measureText(s.name).width + 32;
    });
  }

  window.DSCharts = {
    render(canvas, spec) {
      if (!canvas || !spec) return;
      T = THEMES[document.documentElement.dataset.theme] || THEMES.light;
      switch (spec.type) {
        case "scatter_diagonal":
        case "scatter_zero":
        case "scatter_grouped":
          renderScatter(canvas, spec);
          break;
        case "bar":
          renderBar(canvas, spec);
          break;
        case "barh":
          renderBarH(canvas, spec);
          break;
        case "confusion_matrix":
        case "heatmap":
          renderMatrix(canvas, spec);
          break;
        case "roc":
          renderROC(canvas, spec);
          break;
        case "multi_line":
        case "forecast":
          renderLines(canvas, spec);
          break;
        default:
          break;
      }
    },
  };
})();
