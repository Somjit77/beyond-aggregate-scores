/* Behavioral Suite Explorer
 *
 * All aggregation happens here so the page works from disk with no server.
 * Conventions follow the paper:
 *   - Atari scores are human-normalized, (x - random) / (human - random).
 *   - DMC scores are divided by the suite maximum of 1000.
 *   - Min-max normalization is computed per environment over the algorithms
 *     currently selected, so it is deliberately set-dependent.
 *   - Category aggregates use the interquartile mean by default, with the
 *     standard error propagated from per-environment seed standard errors
 *     over the environments inside the interquartile range.
 */
(function () {
  "use strict";

  var DATA = window.BSUITE_DATA;
  var $ = function (s) { return document.querySelector(s); };

  // ------------------------------------------------------------------ state

  var S = {
    suite: "atari",
    axis: "bsuite",
    metric: "abs",
    agg: "iqm",
    algos: {},        // suite -> array of selected keys
    cats: {},         // suite+axis -> array of enabled category values, null = all
    search: "",
    stripSort: "value",
    view: "explore"   // "explore" or "guide"
  };

  var CORE = {
    atari: ["Rainbow", "State Reconstruction", "n-step Return Prediction", "Next State Prediction",
            "CURL", "ATC-Rainbow", "Barlow Twins Rainbow", "VICReg Rainbow", "RAD-Rainbow"],
    dmc: ["sac_images", "sacae", "reward_pred_sac", "next_state_pred_sac", "curl_sac",
          "atc_sac", "barlow_twins_sac", "vicreg_sac", "rad_sac", "drq_sac"]
  };

  var MAIN = {
    atari: CORE.atari.concat(["SPR", "PlayVirtual", "BBF"]),
    dmc: CORE.dmc.concat(["spr_dmc", "playvirtual_sac", "bbf_sac"])
  };

  var METRICS = [
    { key: "abs", label: "Absolute (normalized score)" },
    { key: "minmax", label: "Min-max across selected algorithms" },
    { key: "delta", label: "Difference from the baseline" },
    { key: "raw", label: "Raw environment score" }
  ];

  var METRIC_HINT = {
    abs: "Atari uses human-normalized score, where 0 is random play and 1 is human. DMC divides return by the suite maximum of 1000. Comparable across any selection.",
    minmax: "Within each environment the best selected algorithm scores 1 and the worst 0. Highlights ordering, but adding or removing an algorithm rescales everyone.",
    delta: "Absolute score minus the suite baseline on the same environments, so zero is the unmodified backbone.",
    raw: "Untransformed environment score. Only meaningful when a single environment or a single category is in view."
  };

  var PRESETS = [
    { name: "The paper's profile", suite: null, axis: "bsuite", metric: "minmax", agg: "mean", algos: "main" },
    { name: "Controlled core only", suite: null, axis: "bsuite", metric: "abs", agg: "iqm", algos: "core" },
    { name: "Does genre decide?", suite: "atari", axis: "genre", metric: "minmax", agg: "mean", algos: "main" },
    { name: "Scrolling versus static screens", suite: "atari", axis: "camera", metric: "minmax", agg: "mean", algos: "main" },
    { name: "What skill is being tested?", suite: "atari", axis: "skill", metric: "minmax", agg: "mean", algos: "main" },
    { name: "Short versus long horizon", suite: "atari", axis: "horizon", metric: "minmax", agg: "mean", algos: "main" },
    { name: "Body morphology", suite: "dmc", axis: "body", metric: "minmax", agg: "mean", algos: "main" },
    { name: "Difficulty tiers", suite: "dmc", axis: "tier", metric: "abs", agg: "iqm", algos: "main" },
    { name: "Locomotion versus manipulation", suite: "dmc", axis: "family", metric: "minmax", agg: "mean", algos: "main" }
  ];

  // ----------------------------------------------------------- custom store

  /* User-defined groupings and saved views. Persisted to localStorage when the
     browser allows it, and always exportable to a JSON file so a taxonomy can
     be shared or version-controlled alongside the paper. */
  var STORE_KEY = "bsuite-explorer-v1";

  var CUSTOM = { axes: {}, views: [] };

  function loadStore() {
    try {
      var raw = window.localStorage.getItem(STORE_KEY);
      if (!raw) return;
      var o = JSON.parse(raw);
      if (o && typeof o === "object") {
        CUSTOM.axes = o.axes || {};
        CUSTOM.views = o.views || [];
      }
    } catch (e) { /* private mode, file:// restrictions, corrupt payload */ }
  }

  function saveStore() {
    try { window.localStorage.setItem(STORE_KEY, JSON.stringify(CUSTOM)); }
    catch (e) { /* storage unavailable; export still works */ }
  }

  function customAxesFor(suiteKey) {
    return Object.keys(CUSTOM.axes)
      .filter(function (id) { return CUSTOM.axes[id].suite === suiteKey; })
      .map(function (id) { return CUSTOM.axes[id]; });
  }

  function isCustomAxis(key) { return String(key).indexOf("custom:") === 0; }

  function newAxisId() { return "custom:" + Date.now().toString(36) + Math.floor(Math.random() * 1e4).toString(36); }

  // ------------------------------------------------------------------ maths

  function iqm(vals) {
    var x = vals.slice().sort(function (a, b) { return a - b; });
    var n = x.length;
    if (!n) return NaN;
    var lo = Math.floor(n / 4), hi = Math.ceil(3 * n / 4);
    var keep = x.slice(lo, hi);
    if (!keep.length) keep = x;
    return keep.reduce(function (a, b) { return a + b; }, 0) / keep.length;
  }

  function mean(v) { return v.length ? v.reduce(function (a, b) { return a + b; }, 0) / v.length : NaN; }

  function median(v) {
    var x = v.slice().sort(function (a, b) { return a - b; });
    if (!x.length) return NaN;
    var m = Math.floor(x.length / 2);
    return x.length % 2 ? x[m] : (x[m - 1] + x[m]) / 2;
  }

  /* Aggregate values with their standard errors. For the interquartile mean the
     error comes from the entries that survive the trim; for the mean, from all
     of them; the median gets no analytic error. */
  function aggregate(pairs, how) {
    var vals = pairs.map(function (p) { return p[0]; });
    if (!vals.length) return { v: NaN, e: NaN, n: 0 };
    if (how === "median") return { v: median(vals), e: NaN, n: vals.length };
    var idx = pairs.map(function (p, i) { return i; })
                   .sort(function (a, b) { return vals[a] - vals[b]; });
    var keep = idx;
    if (how === "iqm") {
      var n = idx.length;
      keep = idx.slice(Math.floor(n / 4), Math.ceil(3 * n / 4));
      if (!keep.length) keep = idx;
    }
    var k = keep.length, sum = 0, ss = 0;
    keep.forEach(function (i) { sum += pairs[i][0]; ss += Math.pow(pairs[i][1], 2); });
    return { v: sum / k, e: Math.sqrt(ss) / k, n: pairs.length };
  }

  // ------------------------------------------------------------- data access

  function suite() { return DATA[S.suite]; }

  /* The unperturbed run. The reward sweeps are used only by the Noise and
     Scale spokes, which read their own level tables directly. */
  function table() { return suite().results; }
  function algoMeta(key) {
    return suite().algos.filter(function (a) { return a.key === key; })[0];
  }
  function baselineKey() { return S.suite === "atari" ? "Rainbow" : "sac_images"; }

  function axisMeta(key) {
    if (isCustomAxis(key) && CUSTOM.axes[key]) return CUSTOM.axes[key];
    var m = suite().axes.filter(function (a) { return a.key === key; })[0];
    return m || suite().axes[0];
  }

  /* Category memberships of one environment on the current axis. Behavioral
     classes and custom groupings are multi-valued; the built-in mechanical
     axes are single-valued. */
  function catsOf(envKey, axisKey) {
    if (isCustomAxis(axisKey)) {
      var ax = CUSTOM.axes[axisKey];
      if (!ax) return [];
      return ax.cats.filter(function (c) { return c.envs.indexOf(envKey) >= 0; })
                    .map(function (c) { return c.name; });
    }
    var e = suite().envs[envKey];
    if (!e) return [];
    var v = e[axisKey];
    if (v == null) return [];
    return Array.isArray(v) ? v : [String(v)];
  }

  function allCats(axisKey) {
    if (isCustomAxis(axisKey)) {
      var ax = CUSTOM.axes[axisKey];
      return ax ? ax.cats.map(function (c) { return c.name; }) : [];
    }
    var meta = axisMeta(axisKey), seen = {}, out = [];
    Object.keys(suite().envs).forEach(function (k) {
      catsOf(k, axisKey).forEach(function (c) { if (!seen[c]) { seen[c] = 1; out.push(c); } });
    });
    if (axisKey === "bsuite") return DATA.bsuiteCats.filter(function (c) { return seen[c]; });
    if (meta.order) {
      var ordered = meta.order.filter(function (c) { return seen[c]; });
      out.forEach(function (c) { if (ordered.indexOf(c) < 0) ordered.push(c); });
      return ordered;
    }
    return out.sort();
  }

  function catKey() { return S.suite + ":" + S.axis; }

  function enabledCats() {
    var all = allCats(S.axis), chosen = S.cats[catKey()];
    if (!chosen) return all;
    var f = all.filter(function (c) { return chosen.indexOf(c) >= 0; });
    return f.length ? f : all;
  }

  /* Environments passing the search box and the category chips. */
  function activeEnvs() {
    var envs = suite().envs, want = enabledCats(), q = S.search.trim().toLowerCase();
    var all = allCats(S.axis);
    var restricted = want.length !== all.length;
    return Object.keys(envs).filter(function (k) {
      if (q && envs[k].title.toLowerCase().indexOf(q) < 0 && k.indexOf(q) < 0) return false;
      if (!restricted) return true;
      return catsOf(k, S.axis).some(function (c) { return want.indexOf(c) >= 0; });
    });
  }

  function selected() {
    var sel = S.algos[S.suite] || [];
    var order = suite().algos.map(function (a) { return a.key; });
    return order.filter(function (k) { return sel.indexOf(k) >= 0; });
  }

  /* Normalized score of one algorithm on one environment, plus its standard
     error, both on the scale implied by S.metric. Returns null when missing. */
  function scoreOf(algoKey, envKey, tbl) {
    var res = (tbl || table())[envKey];
    if (!res || !res[algoKey]) return null;
    var raw = res[algoKey][0], sem = res[algoKey][1] || 0;

    if (S.metric === "raw") return [raw, sem];

    var v, e;
    if (S.suite === "atari") {
      var env = suite().envs[envKey];
      var span = env.human - env.random;
      v = (raw - env.random) / span; e = sem / Math.abs(span);
    } else {
      v = Math.min(Math.max(raw, 0), 1000) / 1000; e = sem / 1000;
    }

    if (S.metric === "abs") return [v, e];

    if (S.metric === "delta") {
      var b = (tbl || table())[envKey][baselineKey()];
      if (!b) return null;
      var bv = S.suite === "atari"
        ? (b[0] - suite().envs[envKey].random) / (suite().envs[envKey].human - suite().envs[envKey].random)
        : Math.min(Math.max(b[0], 0), 1000) / 1000;
      return [v - bv, algoKey === baselineKey() ? 0 : NaN];
    }

    // min-max over the currently selected algorithms in this environment
    var sel = selected(), lo = Infinity, hi = -Infinity;
    sel.forEach(function (a) {
      var r = (tbl || table())[envKey][a];
      if (!r) return;
      var x = S.suite === "atari"
        ? (r[0] - suite().envs[envKey].random) / (suite().envs[envKey].human - suite().envs[envKey].random)
        : Math.min(Math.max(r[0], 0), 1000) / 1000;
      if (x < lo) lo = x;
      if (x > hi) hi = x;
    });
    // Degenerate environments, where every selected algorithm scores the same,
    // carry no ordering information and are dropped rather than scored 0.5.
    // This matches the convention in the paper's analysis scripts.
    if (!isFinite(lo) || hi - lo === 0) return null;
    return [(v - lo) / (hi - lo), e / (hi - lo)];
  }

  /* matrix[algo][category] = {v, e, n} */
  /* The two robustness spokes of the paper's radar. Each perturbation level is
     aggregated over every environment in view, then the per-level values are
     averaged, which is what compute_paper_tables.py does for the Noise and
     Scale columns. They therefore always summarise the whole sweep, whatever
     single level the perturbation selector is showing. */
  var ROBUST = { Noise: "noise", Scale: "scale" };

  function isRobustCat(c) { return Object.prototype.hasOwnProperty.call(ROBUST, c); }

  function robustLevels(kind) {
    // Match the non-neutral grids in code/visuals/plot_dmc_bsuite.py.
    var grid = kind === "noise" ? [0.1, 1, 10] : [0.001, 1000];
    return (suite().perturb || []).filter(function (p) {
      return p.kind === kind && (S.suite !== "dmc" || grid.indexOf(Number(p.level)) >= 0);
    });
  }

  /* The Noise and Scale spokes belong to the paper's behavioral profile and are
     shown only there. On any other grouping the reward sweeps have no agreed
     reading, so we leave them out rather than invent one. */
  function robustAvailable() {
    return S.axis === "bsuite" && robustLevels("noise").length > 0;
  }

  /* Environments contributing to a category, for the "n envs" annotations. */
  function envsInCat(envs, c) {
    if (S.axis === "bsuite" && isRobustCat(c)) return envs;
    return envs.filter(function (k) { return catsOf(k, S.axis).indexOf(c) >= 0; });
  }

  function computeMatrix() {
    var envs = activeEnvs(), cats = enabledCats().slice(), sel = selected(), out = {};
    if (robustAvailable()) {
      Object.keys(ROBUST).forEach(function (c) {
        if (cats.indexOf(c) < 0) cats.push(c);
      });
    }
    sel.forEach(function (a) {
      out[a] = {};
      cats.forEach(function (c) {
        if (S.axis === "bsuite" && isRobustCat(c)) {
          var per = robustLevels(ROBUST[c]).map(function (lvl) {
            var pairs = [];
            envs.forEach(function (k) {
              var s = scoreOf(a, k, lvl.results);
              if (s && isFinite(s[0])) pairs.push(s);
            });
            return aggregate(pairs, S.agg);
          }).filter(function (d) { return isFinite(d.v); });
          if (!per.length) { out[a][c] = { v: NaN, e: NaN, n: 0 }; return; }
          var m = per.reduce(function (t, d) { return t + d.v; }, 0) / per.length;
          var se = Math.sqrt(per.reduce(function (t, d) {
            return t + Math.pow(d.e, 2); }, 0)) / per.length;
          out[a][c] = { v: m, e: se, n: per[0].n, levels: per.length };
          return;
        }
        var pairs = [];
        envs.forEach(function (k) {
          if (catsOf(k, S.axis).indexOf(c) < 0) return;
          var s = scoreOf(a, k);
          if (s && isFinite(s[0])) pairs.push(s);
        });
        out[a][c] = aggregate(pairs, S.agg);
      });
      var allPairs = [];
      envs.forEach(function (k) {
        var s = scoreOf(a, k);
        if (s && isFinite(s[0])) allPairs.push(s);
      });
      out[a].__all = aggregate(allPairs, S.agg);
    });
    return { m: out, cats: cats, envs: envs, sel: sel };
  }

  // ---------------------------------------------------------------- svg util

  var NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs, parent) {
    var n = document.createElementNS(NS, tag);
    for (var k in attrs) if (attrs[k] != null) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function svgRoot(host, w, h) {
    host.innerHTML = "";
    var s = el("svg", { viewBox: "0 0 " + w + " " + h, width: w, height: h,
                        xmlns: NS, "font-family": "inherit" }, host);
    return s;
  }
  function niceStep(range, target) {
    var raw = range / target, mag = Math.pow(10, Math.floor(Math.log10(raw))), n = raw / mag;
    var step = n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10;
    return step * mag;
  }
  function fmt(v) {
    if (!isFinite(v)) return "n/a";
    var a = Math.abs(v);
    if (a >= 1000) return v.toFixed(0);
    if (a >= 100) return v.toFixed(1);
    if (a >= 1) return v.toFixed(2);
    return v.toFixed(3);
  }

  // tooltip
  var tip = $("#tip");
  function escapeText(value) {
    return String(value).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  function showTip(evt, html) {
    tip.innerHTML = html; tip.hidden = false;
    var r = tip.getBoundingClientRect();
    var x = evt.clientX + 14, y = evt.clientY + 14;
    if (x + r.width > window.innerWidth - 10) x = evt.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 10) y = evt.clientY - r.height - 14;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  function hideTip() { tip.hidden = true; }
  function hoverable(node, html) {
    node.addEventListener("mousemove", function (e) { showTip(e, html); });
    node.addEventListener("mouseleave", hideTip);
  }

  // ------------------------------------------------------------------ radar

  function drawRadar(ctx) {
    var host = $("#radar"), cats = ctx.cats, sel = ctx.sel;
    if (!sel.length || cats.length < 3) {
      host.innerHTML = '<div class="empty">' +
        (sel.length ? "A radar needs at least three categories. Try another axis or widen the filter."
                    : "Select at least one algorithm.") + "</div>";
      return;
    }
    var W = 860, H = 470, cx = 330, cy = H / 2, R = 165;

    var lo = Infinity, hi = -Infinity;
    sel.forEach(function (a) {
      cats.forEach(function (c) {
        var v = ctx.m[a][c].v;
        if (isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
      });
    });
    if (!isFinite(lo)) { host.innerHTML = '<div class="empty">No data for this selection.</div>'; return; }
    if (hi === lo) { hi = lo + 1; }
    var pad = (hi - lo) * 0.12; lo -= pad; hi += pad;
    if (S.metric === "minmax") { lo = Math.min(lo, 0); hi = Math.max(hi, 1); }

    var svg = svgRoot(host, W, H);
    var rad = function (v) { return R * (v - lo) / (hi - lo); };
    var ang = function (i) { return -Math.PI / 2 + 2 * Math.PI * i / cats.length; };
    var pt = function (i, v) {
      var r = rad(v), t = ang(i);
      return [cx + r * Math.cos(t), cy + r * Math.sin(t)];
    };

    var step = niceStep(hi - lo, 4);
    var ticks = [];
    for (var g = Math.ceil(lo / step) * step; g <= hi; g += step) {
      var pts = cats.map(function (_, i) { return pt(i, g).join(","); }).join(" ");
      el("polygon", { points: pts, class: "axis-ring" }, svg);
      ticks.push(g);
    }

    // Spokes and category labels. Counts live in the tooltip so that the
    // label text stays on one anchor and does not drift.
    cats.forEach(function (c, i) {
      var p = pt(i, hi);
      el("line", { x1: cx, y1: cy, x2: p[0], y2: p[1], class: "axis-line" }, svg);
      var lp = pt(i, hi + (hi - lo) * 0.11);
      var anchor = Math.abs(lp[0] - cx) < 8 ? "middle" : (lp[0] > cx ? "start" : "end");
      var n = envsInCat(ctx.envs, c).length;
      var t = el("text", { x: lp[0], y: lp[1] + 4, class: "axis-lab", "text-anchor": anchor }, svg);
      t.textContent = c;
      var cnt = el("text", { x: lp[0], y: lp[1] + 17, class: "tick-txt", "text-anchor": anchor }, svg);
      cnt.textContent = n + (n === 1 ? " env" : " envs");
      hoverable(t, '<div class="t">' + escapeText(c) + "</div><div class=\"r\"><span>environments</span><b>" + n + "</b></div>");
    });

    // Ring labels last, along the bisector between the first two spokes. That
    // direction carries no category label, so the numbers cannot collide with
    // one. A halo keeps them legible where they cross a ring.
    var tickAng = ang(0) + Math.PI / cats.length;
    ticks.forEach(function (g) {
      var r = rad(g);
      if (r < 12) return;
      var tx = cx + r * Math.cos(tickAng), ty = cy + r * Math.sin(tickAng) + 3.5;
      // Two passes rather than paint-order, which not every renderer honours:
      // a thick panel-coloured stroke first, then the glyph on top.
      el("text", { x: tx, y: ty, class: "tick-txt tick-halo", "text-anchor": "middle" }, svg)
        .textContent = fmt(g);
      el("text", { x: tx, y: ty, class: "tick-txt", "text-anchor": "middle" }, svg)
        .textContent = fmt(g);
    });

    // With many series the translucent fills turn to mud, so use outlines only.
    var useFill = sel.length <= 5;
    sel.forEach(function (a) {
      var meta = algoMeta(a);
      var pts = cats.map(function (c, i) {
        var v = ctx.m[a][c].v;
        return pt(i, isFinite(v) ? v : lo).join(",");
      }).join(" ");
      if (useFill) el("polygon", { points: pts, class: "series-fill", fill: meta.color }, svg);
      el("polygon", { points: pts, class: "series-line", stroke: meta.color,
                      "stroke-opacity": useFill ? 1 : 0.9 }, svg);
      cats.forEach(function (c, i) {
        var d = ctx.m[a][c];
        if (!isFinite(d.v)) return;
        var p = pt(i, d.v);
        var dot = el("circle", { cx: p[0], cy: p[1], r: 3, fill: meta.color, class: "pt" }, svg);
        hoverable(dot, '<div class="t">' + meta.name + "</div>" +
          '<div class="r"><span>' + escapeText(c) + "</span><b>" + fmt(d.v) + "</b></div>" +
          '<div class="r"><span>environments</span><b>' + d.n + "</b></div>" +
          (isFinite(d.e) ? '<div class="r"><span>std. error</span><b>&plusmn;' + fmt(d.e) + "</b></div>" : ""));
      });
    });

    var lx = 700, ly = Math.max(30, cy - sel.length * 10);
    sel.forEach(function (a, i) {
      var meta = algoMeta(a), y = ly + i * 20;
      el("rect", { x: lx, y: y - 8, width: 11, height: 11, rx: 2.5, fill: meta.color }, svg);
      el("text", { x: lx + 18, y: y + 1, class: "axis-lab" }, svg).textContent = meta.name;
    });
    return svg;
  }

  // ------------------------------------------------------------------- bars

  /* Diverging ramp. t in [-1, 1]: negative red, positive blue, near-zero neutral.
     Endpoints are muted so that white text stays legible on the extremes. */
  function ramp(t) {
    t = Math.max(-1, Math.min(1, t || 0));
    var a = Math.abs(t);
    var neg = [176, 62, 44], pos = [43, 96, 158], mid = [140, 140, 145];
    var c = t < 0 ? neg : pos;
    var r = Math.round(mid[0] + (c[0] - mid[0]) * a);
    var g = Math.round(mid[1] + (c[1] - mid[1]) * a);
    var b = Math.round(mid[2] + (c[2] - mid[2]) * a);
    var k = 0.35 + 0.65 * a;                       // fade toward the panel at zero
    return "rgba(" + r + "," + g + "," + b + "," + k.toFixed(3) + ")";
  }

  /* A heatmap rather than grouped bars: with up to nineteen algorithms and
     eleven categories a bar chart becomes unreadable, and the matrix layout
     also mirrors the augmentation matrix in the paper. */
  function drawBars(ctx) {
    var host = $("#bars"), cats = ctx.cats, sel = ctx.sel;
    if (!sel.length || !cats.length) { host.innerHTML = '<div class="empty">Nothing to show.</div>'; return; }

    var cols = cats.concat(["All selected"]);
    var L = 190, T = 74, cw = Math.max(74, Math.min(116, 980 / cols.length)), rh = 27;
    var W = L + cols.length * cw + 26, H = T + sel.length * rh + 44;
    var svg = svgRoot(host, W, H);

    // Colour is relative to the baseline of each column when the baseline is
    // in view, otherwise to the column's own midpoint.
    var centre = {}, spread = {};
    cols.forEach(function (c) {
      var key = c === "All selected" ? "__all" : c;
      var vals = sel.map(function (a) { return ctx.m[a][key].v; }).filter(isFinite);
      var base = sel.indexOf(baselineKey()) >= 0 ? ctx.m[baselineKey()][key].v : null;
      centre[c] = (base != null && isFinite(base)) ? base
                : (vals.length ? (Math.min.apply(null, vals) + Math.max.apply(null, vals)) / 2 : 0);
      var dev = vals.map(function (v) { return Math.abs(v - centre[c]); });
      spread[c] = dev.length ? Math.max.apply(null, dev) : 1;
      if (!spread[c]) spread[c] = 1;
    });

    cols.forEach(function (c, ci) {
      var x = L + ci * cw + cw / 2;
      var words = String(c).split(" "), line = "", lines = [];
      words.forEach(function (w) {
        if ((line + " " + w).trim().length > 13) { lines.push(line.trim()); line = w; }
        else line = (line + " " + w).trim();
      });
      if (line) lines.push(line);
      var t = el("text", { x: x, y: T - 30, class: "axis-lab", "text-anchor": "middle" }, svg);
      lines.slice(0, 2).forEach(function (ln, i) {
        el("tspan", { x: x, dy: i ? 12 : 0 }, t).textContent = ln;
      });
      var n = c === "All selected" ? ctx.envs.length
            : envsInCat(ctx.envs, c).length;
      el("text", { x: x, y: T - 8, class: "tick-txt", "text-anchor": "middle" }, svg)
        .textContent = n + (n === 1 ? " env" : " envs");
    });

    sel.forEach(function (a, ri) {
      var meta = algoMeta(a), y = T + ri * rh;
      el("rect", { x: L - 172, y: y + rh / 2 - 5, width: 9, height: 9, rx: 2, fill: meta.color }, svg);
      el("text", { x: L - 157, y: y + rh / 2 + 4, class: "axis-lab" }, svg).textContent = meta.name;

      cols.forEach(function (c, ci) {
        var key = c === "All selected" ? "__all" : c;
        var d = ctx.m[a][key];
        var x = L + ci * cw;
        if (!isFinite(d.v)) {
          el("rect", { x: x + 1, y: y + 1, width: cw - 3, height: rh - 3, rx: 3,
                       fill: "none", stroke: "var(--line)" }, svg);
          return;
        }
        var t = (d.v - centre[c]) / spread[c];
        var cell = el("rect", { x: x + 1, y: y + 1, width: cw - 3, height: rh - 3, rx: 3,
                                fill: ramp(t), class: "bar" }, svg);
        hoverable(cell, '<div class="t">' + meta.name + "</div>" +
          '<div class="r"><span>' + escapeText(c) + "</span><b>" + fmt(d.v) + "</b></div>" +
          '<div class="r"><span>environments</span><b>' + d.n + "</b></div>" +
          (isFinite(d.e) && d.e > 0 ? '<div class="r"><span>std. error</span><b>&plusmn;' + fmt(d.e) + "</b></div>" : "") +
          '<div class="r"><span>vs column centre</span><b>' + (d.v - centre[c] >= 0 ? "+" : "") + fmt(d.v - centre[c]) + "</b></div>");
        el("text", { x: x + cw / 2, y: y + rh / 2 + 4, "text-anchor": "middle",
                     "font-size": 11, fill: Math.abs(t) > 0.62 ? "#ffffff" : "var(--ink)",
                     "font-variant-numeric": "tabular-nums" }, svg).textContent = fmt(d.v);
      });
    });

    var note = sel.indexOf(baselineKey()) >= 0
      ? "Colour is the gap from the baseline within each column."
      : "Colour is the gap from each column's midpoint. Add the baseline to centre on it.";
    el("text", { x: L, y: H - 16, class: "tick-txt" }, svg).textContent = note;
    return svg;
  }

  // ------------------------------------------------------------------ strip

  function drawStrip(ctx) {
    var host = $("#strip"), sel = ctx.sel, envs = ctx.envs.slice();
    if (!sel.length || !envs.length) { host.innerHTML = '<div class="empty">Nothing to show.</div>'; return; }

    var val = {};
    envs.forEach(function (k) {
      val[k] = sel.map(function (a) { var s = scoreOf(a, k); return s ? s[0] : NaN; });
    });
    if (S.stripSort === "name") {
      envs.sort(function (p, q) { return suite().envs[p].title.localeCompare(suite().envs[q].title); });
    } else if (S.stripSort === "spread") {
      envs.sort(function (p, q) {
        var f = function (k) { var v = val[k].filter(isFinite); return v.length ? Math.max.apply(null, v) - Math.min.apply(null, v) : -1; };
        return f(q) - f(p);
      });
    } else {
      envs.sort(function (p, q) {
        var f = function (k) { var v = val[k].filter(isFinite); return v.length ? Math.max.apply(null, v) : -Infinity; };
        return f(q) - f(p);
      });
    }

    var rowH = 21, L = 168, Rm = 30, T = 26, B = 12;
    var W = 860, H = T + envs.length * rowH + B;
    var svg = svgRoot(host, W, H);

    var lo = 0, hi = 0;
    envs.forEach(function (k) { val[k].forEach(function (v) {
      if (isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    }); });
    if (hi === lo) hi = lo + 1;
    var x = function (v) { return L + (W - L - Rm) * (v - lo) / (hi - lo); };

    var step = niceStep(hi - lo, 5);
    for (var g = Math.ceil(lo / step) * step; g <= hi + 1e-9; g += step) {
      el("line", { x1: x(g), y1: T - 6, x2: x(g), y2: H - B, class: "axis-line" }, svg);
      el("text", { x: x(g), y: T - 11, class: "tick-txt", "text-anchor": "middle" }, svg).textContent = fmt(g);
    }
    if (lo < 0 && hi > 0) el("line", { x1: x(0), y1: T - 6, x2: x(0), y2: H - B, class: "zero-line" }, svg);

    envs.forEach(function (k, ri) {
      var yy = T + ri * rowH + rowH / 2;
      var t = el("text", { x: L - 10, y: yy + 3.5, class: "axis-lab", "text-anchor": "end" }, svg);
      t.textContent = suite().envs[k].title;
      hoverable(t, '<div class="t">' + suite().envs[k].title + "</div>" +
        '<div class="r"><span>' + escapeText(axisMeta(S.axis).label) + "</span><b>" + escapeText(catsOf(k, S.axis).join(", ")) + "</b></div>");
      el("line", { x1: L, y1: yy, x2: W - Rm, y2: yy, class: "axis-line", opacity: .35 }, svg);
      sel.forEach(function (a, ai) {
        var v = val[k][ai];
        if (!isFinite(v)) return;
        var meta = algoMeta(a);
        var c = el("circle", { cx: x(v), cy: yy, r: 4, fill: meta.color, class: "pt",
                               "fill-opacity": .85 }, svg);
        hoverable(c, '<div class="t">' + suite().envs[k].title + "</div>" +
          '<div class="r"><span>' + meta.name + "</span><b>" + fmt(v) + "</b></div>");
      });
    });
    return svg;
  }

  // ------------------------------------------------------------------ table

  function drawTable(ctx) {
    var host = $("#table"), sel = ctx.sel, cats = ctx.cats;
    if (!sel.length) { host.innerHTML = '<div class="empty">Select at least one algorithm.</div>'; return; }
    var h = "<table><thead><tr><th>Algorithm</th>";
    cats.forEach(function (c) { h += "<th>" + escapeText(c) + "</th>"; });
    h += "<th>All selected</th></tr></thead><tbody>";

    var best = {};
    cats.concat(["__all"]).forEach(function (c) {
      var b = -Infinity;
      sel.forEach(function (a) { var v = ctx.m[a][c].v; if (isFinite(v) && v > b) b = v; });
      best[c] = b;
    });

    sel.forEach(function (a) {
      var meta = algoMeta(a);
      h += '<tr><td><span class="swatch" style="background:' + meta.color + '"></span>' + meta.name + "</td>";
      cats.concat(["__all"]).forEach(function (c) {
        var d = ctx.m[a][c];
        var cls = "num" + (isFinite(d.v) && Math.abs(d.v - best[c]) < 1e-12 ? " best" : "");
        h += '<td class="' + cls + '">' + fmt(d.v) +
             (isFinite(d.e) && d.e > 0 ? ' <span style="opacity:.5">&plusmn;' + fmt(d.e) + "</span>" : "") + "</td>";
      });
      h += "</tr>";
    });
    h += "</tbody></table>";
    host.innerHTML = h;
  }

  // ------------------------------------------------------------------- CSV

  function csvText(value) {
    return '"' + String(value).replace(/"/g, '""') + '"';
  }

  function toCSV(ctx) {
    var rows = [["algorithm", "family"].concat(ctx.cats, ["all_selected"]).map(csvText).join(",")];
    ctx.sel.forEach(function (a) {
      var meta = algoMeta(a);
      var r = [csvText(meta.name), csvText(meta.family)];
      ctx.cats.concat(["__all"]).forEach(function (c) {
        var d = ctx.m[a][c];
        r.push(isFinite(d.v) ? d.v.toFixed(5) : "");
      });
      rows.push(r.join(","));
    });
    rows.push("");
    rows.push("# suite," + suite().label);
    rows.push("# axis," + csvText(axisMeta(S.axis).label));
    rows.push("# metric," + METRICS.filter(function (m) { return m.key === S.metric; })[0].label);
    rows.push("# aggregate," + S.agg);
    rows.push("# environments," + ctx.envs.length);
    return rows.join("\n");
  }

  function download(name, text, type) {
    var blob = new Blob([text], { type: type || "text/plain;charset=utf-8" });
    var url = URL.createObjectURL(blob), a = document.createElement("a");
    a.href = url; a.download = name; document.body.appendChild(a); a.click();
    document.body.removeChild(a); setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  function svgText(host) {
    var svg = host.querySelector("svg");
    if (!svg) return null;
    var clone = svg.cloneNode(true);
    var cs = getComputedStyle(document.body);
    var css = "text{font-family:Helvetica,Arial,sans-serif}" +
      ".axis-line,.axis-ring{stroke:" + cs.getPropertyValue("--grid").trim() + ";fill:none}" +
      ".axis-txt,.tick-txt{fill:" + cs.getPropertyValue("--ink-3").trim() + "}" +
      ".axis-lab{fill:" + cs.getPropertyValue("--ink-2").trim() + "}" +
      ".zero-line{stroke:" + cs.getPropertyValue("--ink-3").trim() + ";stroke-dasharray:3 3}" +
      ".series-fill{fill-opacity:.07}.series-line{fill:none;stroke-width:2}" +
      ".errbar{stroke:" + cs.getPropertyValue("--ink-3").trim() + "}";
    var st = document.createElementNS(NS, "style");
    st.textContent = css;
    clone.insertBefore(st, clone.firstChild);
    var bg = document.createElementNS(NS, "rect");
    bg.setAttribute("width", "100%"); bg.setAttribute("height", "100%");
    bg.setAttribute("fill", cs.getPropertyValue("--panel").trim());
    clone.insertBefore(bg, clone.firstChild);
    return new XMLSerializer().serializeToString(clone);
  }

  // ------------------------------------------------------------------- UI

  /* Top-level section switch. The Explore tab keeps its state while the Guide
     is showing, so switching back is instant and nothing is recomputed. */
  function buildViewToggle() {
    var host = $("#viewToggle"); if (!host) return;
    host.innerHTML = "";
    [["explore", "Explore"], ["guide", "Guide"]].forEach(function (t) {
      var b = document.createElement("button");
      b.textContent = t[1];
      b.setAttribute("role", "tab");
      b.setAttribute("aria-selected", String(S.view === t[0]));
      b.onclick = function () {
        S.view = t[0];
        $("#viewExplore").hidden = t[0] !== "explore";
        $("#viewGuide").hidden = t[0] !== "guide";
        $("#suiteToggle").style.display = t[0] === "guide" ? "none" : "";
        buildViewToggle();
        if (t[0] === "explore") renderAll();
        window.scrollTo(0, 0);
      };
      host.appendChild(b);
    });
  }

  function buildSuiteToggle() {
    var host = $("#suiteToggle"); host.innerHTML = "";
    ["atari", "dmc"].forEach(function (k) {
      var b = document.createElement("button");
      b.textContent = DATA[k].label;
      b.setAttribute("role", "tab");
      b.setAttribute("aria-selected", String(S.suite === k));
      b.onclick = function () { S.suite = k; S.search = ""; $("#search").value = ""; syncAxis(); renderAll(); };
      host.appendChild(b);
    });
  }

  function syncAxis() {
    var keys = suite().axes.map(function (a) { return a.key; })
                 .concat(customAxesFor(S.suite).map(function (a) { return a.key; }));
    if (keys.indexOf(S.axis) < 0) S.axis = "bsuite";
  }

  function buildAxis() {
    var sel = $("#axis"); sel.innerHTML = "";
    var g1 = document.createElement("optgroup"); g1.label = "Built in";
    suite().axes.forEach(function (a) {
      var o = document.createElement("option");
      o.value = a.key; o.textContent = a.label; g1.appendChild(o);
    });
    sel.appendChild(g1);
    var mine = customAxesFor(S.suite);
    if (mine.length) {
      var g2 = document.createElement("optgroup"); g2.label = "Your groupings";
      mine.forEach(function (a) {
        var o = document.createElement("option");
        o.value = a.key; o.textContent = a.label; g2.appendChild(o);
      });
      sel.appendChild(g2);
    }
    sel.value = S.axis;
    sel.onchange = function () { S.axis = sel.value; renderAll(); };

    var n = allCats(S.axis).length;
    if (isCustomAxis(S.axis)) {
      var ax = CUSTOM.axes[S.axis];
      var assigned = {};
      ax.cats.forEach(function (c) { c.envs.forEach(function (e) { assigned[e] = 1; }); });
      var total = Object.keys(suite().envs).length;
      $("#axisHint").textContent = "Your grouping. " + n + " categories covering " +
        Object.keys(assigned).length + " of " + total + " environments.";
    } else {
      $("#axisHint").textContent = S.axis === "bsuite"
        ? "Expert-labelled behavioral classes from the paper. Environments may belong to several."
        : n + " categories, assigned from environment mechanics. Each environment belongs to exactly one.";
    }
  }

  // -------------------------------------------------- custom presets section

  function currentView(name) {
    return {
      name: name, suite: S.suite, axis: S.axis, metric: S.metric, agg: S.agg,
      algos: selected().slice(), cats: S.cats[catKey()] ? S.cats[catKey()].slice() : null
    };
  }

  function applyView(v) {
    S.suite = v.suite; syncAxis();
    var ok = suite().axes.some(function (a) { return a.key === v.axis; }) ||
             (isCustomAxis(v.axis) && CUSTOM.axes[v.axis]);
    if (ok) S.axis = v.axis;
    S.metric = v.metric; S.agg = v.agg;
    var keys = suite().algos.map(function (a) { return a.key; });
    S.algos[S.suite] = (v.algos || []).filter(function (k) { return keys.indexOf(k) >= 0; });
    S.cats[catKey()] = v.cats ? v.cats.slice() : null;
    S.search = ""; var sb = $("#search"); if (sb) sb.value = "";
    renderAll();
  }

  function buildCustom() {
    var host = $("#customViews"); host.innerHTML = "";
    var mine = CUSTOM.views.filter(function (v) { return v.suite === S.suite; });
    if (!mine.length) {
      var p = document.createElement("p");
      p.className = "hint"; p.style.margin = "0";
      p.textContent = "No saved views yet for this suite.";
      host.appendChild(p);
    }
    mine.forEach(function (v) {
      var wrap = document.createElement("span");
      wrap.className = "chip chip-del";
      var b = document.createElement("button");
      b.className = "chip-main"; b.textContent = v.name;
      b.onclick = function () { applyView(v); };
      var x = document.createElement("button");
      x.className = "chip-x"; x.textContent = "×"; x.title = "Delete";
      x.onclick = function (e) {
        e.stopPropagation();
        CUSTOM.views = CUSTOM.views.filter(function (o) { return o !== v; });
        saveStore(); renderAll();
      };
      wrap.appendChild(b); wrap.appendChild(x);
      host.appendChild(wrap);
    });

    var gh = $("#customAxes"); gh.innerHTML = "";
    var axes = customAxesFor(S.suite);
    if (!axes.length) {
      var q = document.createElement("p");
      q.className = "hint"; q.style.margin = "0";
      q.textContent = "No groupings yet. Build one to define your own categories.";
      gh.appendChild(q);
    }
    axes.forEach(function (ax) {
      var wrap = document.createElement("span");
      wrap.className = "chip chip-del" + (S.axis === ax.key ? " on" : "");
      var b = document.createElement("button");
      b.className = "chip-main";
      b.textContent = ax.label;
      var n = document.createElement("span");
      n.className = "n"; n.textContent = ax.cats.length;
      b.appendChild(n);
      b.onclick = function () { S.axis = ax.key; renderAll(); };
      b.ondblclick = function () { openEditor(ax.key); };
      var e2 = document.createElement("button");
      e2.className = "chip-x"; e2.textContent = "✎"; e2.title = "Edit";
      e2.onclick = function (ev) { ev.stopPropagation(); openEditor(ax.key); };
      var x = document.createElement("button");
      x.className = "chip-x"; x.textContent = "×"; x.title = "Delete";
      x.onclick = function (ev) {
        ev.stopPropagation();
        delete CUSTOM.axes[ax.key];
        if (S.axis === ax.key) S.axis = "bsuite";
        saveStore(); renderAll();
      };
      wrap.appendChild(b); wrap.appendChild(e2); wrap.appendChild(x);
      gh.appendChild(wrap);
    });
  }

  // ------------------------------------------------------------ axis editor

  var ED = null;   // working copy while the modal is open

  function openEditor(axisKey) {
    var envs = suite().envs;
    if (axisKey && CUSTOM.axes[axisKey]) {
      ED = JSON.parse(JSON.stringify(CUSTOM.axes[axisKey]));
    } else {
      ED = { key: newAxisId(), suite: S.suite, label: "", cats: [], order: null };
    }
    ED.active = ED.cats.length ? 0 : -1;
    ED.search = "";
    $("#edName").value = ED.label;
    $("#modal").hidden = false;
    renderEditor();
  }

  function closeEditor() { ED = null; $("#modal").hidden = true; }

  function renderEditor() {
    if (!ED) return;
    var envs = suite().envs;

    var cl = $("#edCats"); cl.innerHTML = "";
    ED.cats.forEach(function (c, i) {
      var row = document.createElement("div");
      row.className = "edcat" + (i === ED.active ? " on" : "");
      var nm = document.createElement("button");
      nm.className = "edcat-name";
      nm.innerHTML = "";
      nm.appendChild(document.createTextNode(c.name));
      var cnt = document.createElement("span");
      cnt.className = "n"; cnt.textContent = c.envs.length;
      nm.appendChild(cnt);
      nm.onclick = function () { ED.active = i; renderEditor(); };
      var ren = document.createElement("button");
      ren.className = "chip-x"; ren.textContent = "✎"; ren.title = "Rename";
      ren.onclick = function () {
        var v = window.prompt("Rename category", c.name);
        if (v && v.trim()) { c.name = v.trim(); renderEditor(); }
      };
      var del = document.createElement("button");
      del.className = "chip-x"; del.textContent = "×"; del.title = "Remove";
      del.onclick = function () {
        ED.cats.splice(i, 1);
        ED.active = Math.min(ED.active, ED.cats.length - 1);
        renderEditor();
      };
      row.appendChild(nm); row.appendChild(ren); row.appendChild(del);
      cl.appendChild(row);
    });

    var assigned = {};
    ED.cats.forEach(function (c) { c.envs.forEach(function (e) { assigned[e] = (assigned[e] || []).concat([c.name]); }); });
    var keys = Object.keys(envs);
    $("#edStatus").textContent = ED.cats.length
      ? Object.keys(assigned).length + " of " + keys.length + " environments assigned"
      : "Add a category to begin";

    var q = ED.search.trim().toLowerCase();
    var host = $("#edEnvs"); host.innerHTML = "";
    var active = ED.active >= 0 ? ED.cats[ED.active] : null;
    keys.filter(function (k) {
      return !q || envs[k].title.toLowerCase().indexOf(q) >= 0 || k.indexOf(q) >= 0;
    }).forEach(function (k) {
      var lab = document.createElement("label");
      lab.className = "edenv";
      var inCat = active && active.envs.indexOf(k) >= 0;
      lab.innerHTML = '<input type="checkbox"' + (inCat ? " checked" : "") +
                      (active ? "" : " disabled") + '><span class="box"></span>';
      var nm = document.createElement("span");
      nm.className = "nm"; nm.textContent = envs[k].title;
      lab.appendChild(nm);
      if (assigned[k]) {
        var tagWrap = document.createElement("span");
        tagWrap.className = "edtags";
        assigned[k].forEach(function (t) {
          var s = document.createElement("span");
          s.className = "edtag" + (active && t === active.name ? " on" : "");
          s.textContent = t; tagWrap.appendChild(s);
        });
        lab.appendChild(tagWrap);
      }
      lab.querySelector("input").onchange = function (e) {
        if (!active) return;
        if (e.target.checked) { if (active.envs.indexOf(k) < 0) active.envs.push(k); }
        else active.envs = active.envs.filter(function (x) { return x !== k; });
        renderEditor();
      };
      host.appendChild(lab);
    });
  }

  function buildEditorSources() {
    var sel = $("#edFromAxis"); if (!sel) return;
    sel.innerHTML = '<option value="">blank</option>';
    suite().axes.concat(customAxesFor(S.suite)).forEach(function (a) {
      var o = document.createElement("option");
      o.value = a.key; o.textContent = a.label; sel.appendChild(o);
    });
  }

  function wireEditor() {
    $("#edAdd").onclick = function () {
      var v = ($("#edNewCat").value || "").trim();
      if (!v) return;
      if (ED.cats.some(function (c) { return c.name === v; })) return;
      ED.cats.push({ name: v, envs: [] });
      ED.active = ED.cats.length - 1;
      $("#edNewCat").value = "";
      renderEditor();
    };
    $("#edNewCat").onkeydown = function (e) { if (e.key === "Enter") { e.preventDefault(); $("#edAdd").click(); } };
    $("#edSearch").oninput = function (e) { ED.search = e.target.value; renderEditor(); };
    $("#edFromAxis").onchange = function (e) {
      var src = e.target.value;
      if (!src || !ED) { e.target.value = ""; return; }
      var seen = {}, cats = [];
      Object.keys(suite().envs).forEach(function (k) {
        catsOf(k, src).forEach(function (c) {
          if (!seen[c]) { seen[c] = { name: c, envs: [] }; cats.push(seen[c]); }
          seen[c].envs.push(k);
        });
      });
      var order = allCats(src);
      ED.cats = order.map(function (n) { return seen[n]; }).filter(Boolean);
      ED.active = ED.cats.length ? 0 : -1;
      if (!ED.label) { $("#edName").value = axisMeta(src).label + " (copy)"; }
      e.target.value = "";
      renderEditor();
    };
    $("#edSelAll").onclick = function () {
      if (ED.active < 0) return;
      var q = ED.search.trim().toLowerCase(), envs = suite().envs, c = ED.cats[ED.active];
      Object.keys(envs).forEach(function (k) {
        if (q && envs[k].title.toLowerCase().indexOf(q) < 0 && k.indexOf(q) < 0) return;
        if (c.envs.indexOf(k) < 0) c.envs.push(k);
      });
      renderEditor();
    };
    $("#edSelNone").onclick = function () {
      if (ED.active < 0) return;
      var q = ED.search.trim().toLowerCase(), envs = suite().envs, c = ED.cats[ED.active];
      c.envs = c.envs.filter(function (k) {
        return q && envs[k].title.toLowerCase().indexOf(q) < 0 && k.indexOf(q) < 0;
      });
      renderEditor();
    };
    $("#edCancel").onclick = closeEditor;
    $("#modalBack").onclick = closeEditor;
    $("#edSave").onclick = function () {
      var name = ($("#edName").value || "").trim();
      if (!name) { $("#edName").focus(); return; }
      var keep = ED.cats.filter(function (c) { return c.envs.length; });
      if (!keep.length) { $("#edStatus").textContent = "Assign at least one environment before saving."; return; }
      CUSTOM.axes[ED.key] = { key: ED.key, suite: ED.suite, label: name, cats: keep, order: null };
      S.suite = ED.suite; S.axis = ED.key; S.cats[catKey()] = null;
      saveStore(); closeEditor(); renderAll();
    };
  }

  function wireCustom() {
    $("#saveView").onclick = function () {
      var n = ($("#viewName").value || "").trim();
      if (!n) { $("#viewName").focus(); return; }
      CUSTOM.views = CUSTOM.views.filter(function (v) { return !(v.suite === S.suite && v.name === n); });
      CUSTOM.views.push(currentView(n));
      $("#viewName").value = "";
      saveStore(); renderAll();
    };
    $("#viewName").onkeydown = function (e) { if (e.key === "Enter") { e.preventDefault(); $("#saveView").click(); } };
    $("#newAxis").onclick = function () { openEditor(null); };
    $("#exportCustom").onclick = function () {
      download("bsuite_custom_presets.json", JSON.stringify(CUSTOM, null, 2), "application/json");
    };
    $("#importCustom").onchange = function (e) {
      var f = e.target.files && e.target.files[0];
      if (!f) return;
      var fr = new FileReader();
      fr.onload = function () {
        try {
          var o = JSON.parse(fr.result);
          Object.keys(o.axes || {}).forEach(function (k) { CUSTOM.axes[k] = o.axes[k]; });
          (o.views || []).forEach(function (v) { CUSTOM.views.push(v); });
          saveStore(); renderAll();
        } catch (err) { window.alert("Could not read that file: " + err.message); }
      };
      fr.readAsText(f);
      e.target.value = "";
    };
  }

  function buildMetric() {
    var sel = $("#metric"); sel.innerHTML = "";
    METRICS.forEach(function (m) {
      var o = document.createElement("option");
      o.value = m.key; o.textContent = m.label; sel.appendChild(o);
    });
    sel.value = S.metric;
    sel.onchange = function () { S.metric = sel.value; renderAll(); };
    $("#metricHint").textContent = METRIC_HINT[S.metric];
    $("#agg").value = S.agg;
    $("#agg").onchange = function () { S.agg = $("#agg").value; renderAll(); };
  }

  function buildAlgos() {
    var host = $("#algos"); host.innerHTML = "";
    var sel = S.algos[S.suite] || [];
    var byFam = {};
    suite().algos.forEach(function (a) { (byFam[a.family] = byFam[a.family] || []).push(a); });
    Object.keys(byFam).forEach(function (fam) {
      var head = document.createElement("div");
      head.className = "famhead";
      head.innerHTML = "<span>" + fam + "</span><span>toggle</span>";
      head.onclick = function () {
        var keys = byFam[fam].map(function (a) { return a.key; });
        var allOn = keys.every(function (k) { return sel.indexOf(k) >= 0; });
        var next = sel.filter(function (k) { return keys.indexOf(k) < 0; });
        if (!allOn) next = next.concat(keys);
        S.algos[S.suite] = next; renderAll();
      };
      host.appendChild(head);
      byFam[fam].forEach(function (a) {
        var lab = document.createElement("label");
        lab.className = "algo"; lab.style.setProperty("--sw", a.color);
        lab.innerHTML = '<input type="checkbox"' + (sel.indexOf(a.key) >= 0 ? " checked" : "") +
                        '><span class="box"></span><span class="dot"></span><span class="nm"></span>';
        lab.querySelector(".nm").textContent = a.name;
        lab.querySelector("input").onchange = function (e) {
          var cur = (S.algos[S.suite] || []).slice();
          if (e.target.checked) { if (cur.indexOf(a.key) < 0) cur.push(a.key); }
          else cur = cur.filter(function (k) { return k !== a.key; });
          S.algos[S.suite] = cur; renderAll();
        };
        host.appendChild(lab);
      });
    });
  }

  function buildCatFilter() {
    var host = $("#catFilter"); host.innerHTML = "";
    var cats = allCats(S.axis), on = enabledCats();
    var counts = {};
    Object.keys(suite().envs).forEach(function (k) {
      catsOf(k, S.axis).forEach(function (c) { counts[c] = (counts[c] || 0) + 1; });
    });
    cats.forEach(function (c) {
      var b = document.createElement("button");
      b.className = "chip";
      b.setAttribute("aria-pressed", String(on.indexOf(c) >= 0));
      b.innerHTML = "";
      b.appendChild(document.createTextNode(c));
      var n = document.createElement("span"); n.className = "n"; n.textContent = counts[c] || 0;
      b.appendChild(n);
      b.onclick = function () {
        var cur = (S.cats[catKey()] || cats).slice();
        cur = cur.indexOf(c) >= 0 ? cur.filter(function (x) { return x !== c; }) : cur.concat([c]);
        S.cats[catKey()] = cur.length ? cur : null;
        renderAll();
      };
      host.appendChild(b);
    });
    $("#resetEnvs").onclick = function () {
      S.cats[catKey()] = null; S.search = ""; $("#search").value = ""; renderAll();
    };
  }

  function buildPresets() {
    var host = $("#presets"); host.innerHTML = "";
    PRESETS.forEach(function (p) {
      if (p.suite && p.suite !== S.suite) return;
      var b = document.createElement("button");
      b.className = "chip"; b.textContent = p.name;
      b.onclick = function () {
        if (p.suite) S.suite = p.suite;
        syncAxis();
        if (suite().axes.some(function (a) { return a.key === p.axis; })) S.axis = p.axis;
        S.metric = p.metric; S.agg = p.agg;
        S.cats[catKey()] = null; S.search = "";
        var keys = suite().algos.map(function (a) { return a.key; });
        if (p.algos === "core") S.algos[S.suite] = CORE[S.suite].filter(function (k) { return keys.indexOf(k) >= 0; });
        else if (p.algos === "main") S.algos[S.suite] = MAIN[S.suite].filter(function (k) { return keys.indexOf(k) >= 0; });
        else S.algos[S.suite] = p.algos.filter(function (k) { return keys.indexOf(k) >= 0; });
        renderAll();
      };
      host.appendChild(b);
    });
  }

  function renderAll() {
    buildViewToggle(); buildSuiteToggle(); buildTheme(); buildAxis(); buildMetric(); buildAlgos();
    buildCatFilter(); buildPresets(); buildCustom(); buildEditorSources();

    var ctx = computeMatrix();
    $("#envCount").textContent = ctx.envs.length + " of " + Object.keys(suite().envs).length;
    $("#radarTitle").textContent = "Behavioral profile · " + axisMeta(S.axis).label;
    $("#radarSub").textContent = suite().label + " · " + suite().budget + " · " +
      METRICS.filter(function (m) { return m.key === S.metric; })[0].label.toLowerCase();
    $("#stripSub").textContent = ctx.envs.length + " environments in the current filter, " +
      "one row each, one dot per selected algorithm.";

    drawRadar(ctx); drawBars(ctx); drawStrip(ctx); drawTable(ctx);
    window.__ctx = ctx;
  }

  // -------------------------------------------------------------- listeners

  $("#search").addEventListener("input", function (e) { S.search = e.target.value; renderAll(); });
  $("#stripSort").addEventListener("change", function (e) { S.stripSort = e.target.value; renderAll(); });

  document.querySelectorAll("[data-sel]").forEach(function (b) {
    b.onclick = function () {
      var keys = suite().algos.map(function (a) { return a.key; });
      var mode = b.getAttribute("data-sel");
      S.algos[S.suite] = mode === "all" ? keys
        : mode === "none" ? []
        : CORE[S.suite].filter(function (k) { return keys.indexOf(k) >= 0; });
      renderAll();
    };
  });

  document.querySelectorAll("[data-dl]").forEach(function (b) {
    b.onclick = function () {
      var what = b.getAttribute("data-dl");
      var stamp = S.suite + "_" + S.axis + "_" + S.metric;
      if (what === "csv") { download("bsuite_" + stamp + ".csv", toCSV(window.__ctx), "text/csv"); return; }
      var host = { radar: $("#radar"), bars: $("#bars"), strip: $("#strip") }[what];
      var txt = svgText(host);
      if (txt) download("bsuite_" + what + "_" + stamp + ".svg", txt, "image/svg+xml");
    };
  });

  /* Explicit two-state control rather than a button labelled with the state it
     would switch to, which reads ambiguously. */
  function buildTheme() {
    var host = $("#themeToggle"); if (!host) return;
    var cur = document.documentElement.getAttribute("data-theme") || "dark";
    host.innerHTML = "";
    [["dark", "Dark"], ["light", "Light"]].forEach(function (t) {
      var b = document.createElement("button");
      b.textContent = t[1];
      b.setAttribute("aria-pressed", String(cur === t[0]));
      b.setAttribute("aria-selected", String(cur === t[0]));
      b.onclick = function () {
        document.documentElement.setAttribute("data-theme", t[0]);
        try { window.localStorage.setItem("bsuite-theme", t[0]); } catch (e) {}
        renderAll();
      };
      host.appendChild(b);
    });
  }

  // ------------------------------------------------------------------ boot

  loadStore();
  try {
    var savedTheme = window.localStorage.getItem("bsuite-theme");
    if (savedTheme === "dark" || savedTheme === "light") {
      document.documentElement.setAttribute("data-theme", savedTheme);
    }
  } catch (e) { /* storage unavailable */ }
  wireEditor();
  wireCustom();
  S.algos.atari = MAIN.atari.slice();
  S.algos.dmc = MAIN.dmc.slice();
  renderAll();
})();
