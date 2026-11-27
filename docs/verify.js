/* Headless check of the explorer's aggregation against the paper's analysis.
 * Re-implements exactly the maths in app.js, with no DOM.
 *
 * The default reference, data/reference_atari_categories.csv, is produced by
 * analysis/compute_paper_tables.py over exactly the twelve Atari arms the site
 * exposes. Min-max normalization is set-dependent, so a reference built over a
 * different column set will not match; point REF= at another file to compare.
 *
 * Run:  node verify.js
 */
"use strict";
global.window = {};
require("./data/data.js");
var fs = require("fs");
var D = window.BSUITE_DATA;

function iqmIdx(vals) {
  var idx = vals.map(function (_, i) { return i; }).sort(function (a, b) { return vals[a] - vals[b]; });
  var n = idx.length, k = idx.slice(Math.floor(n / 4), Math.ceil(3 * n / 4));
  return k.length ? k : idx;
}

function agg(pairs, how) {
  var vals = pairs.map(function (p) { return p[0]; });
  if (!vals.length) return { v: NaN, e: NaN, n: 0 };
  var keep = how === "iqm" ? iqmIdx(vals) : vals.map(function (_, i) { return i; });
  var s = 0, ss = 0;
  keep.forEach(function (i) { s += pairs[i][0]; ss += Math.pow(pairs[i][1] || 0, 2); });
  return { v: s / keep.length, e: Math.sqrt(ss) / keep.length, n: vals.length };
}

function norm(suiteKey, envKey, raw) {
  var e = D[suiteKey].envs[envKey];
  return suiteKey === "atari" ? (raw - e.random) / (e.human - e.random)
                              : Math.min(Math.max(raw, 0), 1000) / 1000;
}

function score(suiteKey, algo, envKey, metric, sel) {
  var r = D[suiteKey].results[envKey];
  if (!r || !r[algo]) return null;
  var v = norm(suiteKey, envKey, r[algo][0]);
  var e = suiteKey === "atari"
    ? r[algo][1] / Math.abs(D[suiteKey].envs[envKey].human - D[suiteKey].envs[envKey].random)
    : r[algo][1] / 1000;
  if (metric === "abs") return [v, e];
  var lo = Infinity, hi = -Infinity;
  sel.forEach(function (a) {
    if (!r[a]) return;
    var x = norm(suiteKey, envKey, r[a][0]);
    if (x < lo) lo = x; if (x > hi) hi = x;
  });
  if (!isFinite(lo) || hi === lo) return null;   // drop degenerate environments
  return [(v - lo) / (hi - lo), e / (hi - lo)];
}

function catAgg(suiteKey, algo, cat, metric, how, sel) {
  var envs = Object.keys(D[suiteKey].envs), pairs = [];
  envs.forEach(function (k) {
    var c = D[suiteKey].envs[k].bsuite;
    if (cat !== "__all" && c.indexOf(cat) < 0) return;
    var s = score(suiteKey, algo, k, metric, sel);
    if (s && isFinite(s[0])) pairs.push(s);
  });
  return agg(pairs, how);
}

function parseCSV(p) {
  var lines = fs.readFileSync(p, "utf8").trim().split("\n").map(function (l) { return l.split(","); });
  var head = lines[0], out = {};
  lines.slice(1).forEach(function (r) {
    out[r[0]] = {};
    head.slice(1).forEach(function (h, i) { out[r[0]][h] = parseFloat(r[i + 1]); });
  });
  return out;
}

var fails = 0;
function check(label, got, want, tol) {
  var ok = Math.abs(got - want) <= tol;
  if (!ok) fails++;
  console.log((ok ? "  ok   " : "  FAIL ") + label +
    "   got " + got.toFixed(4) + "  want " + want.toFixed(4));
}

console.log("\n1. min-max + mean + behavioral axis, all algorithms, vs analysis/atari_categories.csv");
var refPath = process.env.REF || "./data/reference_atari_categories.csv";
var ref = parseCSV(refPath);
console.log("  reference: " + refPath);
// The results CSVs renamed the return-prediction arm; accept either spelling.
function refRow(key) {
  var alt = key === "n-step Return Prediction" ? "Reward Prediction"
          : key === "Reward Prediction" ? "n-step Return Prediction" : null;
  var r = ref[key] || (alt && ref[alt]);
  if (!r) throw new Error("no reference row for " + key);
  return r;
}
// compute_paper_tables.py min-max normalizes over every column present in the
// results CSV. The site now excludes Atari DrQ and SPR (no aug.), so pass a
// reference built from the same column set via REF= for an exact match.
var allA = D.atari.algos.map(function (a) { return a.key; });
var NAME2KEY = {};
D.atari.algos.forEach(function (a) { NAME2KEY[a.name] = a.key; });
[["Rainbow", "Rainbow"], ["State Reconstruction", "State Reconstruction"],
 ["n-step Return Prediction", "n-step Return Prediction"], ["CURL", "CURL"], ["BBF", "BBF"]]
  .forEach(function (pair) {
    ["Basic", "Credit Assignment", "Exploration", "Generalization"].forEach(function (c) {
      var got = catAgg("atari", pair[0], c, "minmax", "mean", allA).v;
      var row = refRow(pair[0]);
      check(pair[1] + " / " + c, got, row[c], 0.004);
    });
  });

// This reference lives with the paper's figure pipeline rather than inside this
// folder, so it is absent from the standalone distribution. Skip rather than
// crash when it is not there; point SPR_CSV at it to run the check.
console.log("\n2. absolute + IQM over all 56 games, vs the SPR augmentation table");
var sprPath = process.env.SPR_CSV || "../figures-tmlr/bsuite_spr_aug.csv";
if (!fs.existsSync(sprPath)) {
  console.log("  skip   " + sprPath + " not present; set SPR_CSV to run this check");
} else {
  var spr = fs.readFileSync(sprPath, "utf8").trim().split("\n")
              .map(function (l) { return l.split(","); });
  var sprHead = spr[0];
  var want = {};
  spr.slice(1).forEach(function (r) {
    var row = {}; sprHead.forEach(function (h, i) { row[h] = r[i]; });
    if (row.Panel === "All games") want[row.Arm] = parseFloat(row["IQM %"]);
  });
  [["Rainbow", "Rainbow"], ["SPR", "SPR (shift + intensity, original)"]].forEach(function (p) {
    if (want[p[1]] == null) return;
    var got = 100 * catAgg("atari", p[0], "__all", "abs", "iqm", allA).v;
    check(p[0] + " all-games IQM %", got, want[p[1]], 0.01);
  });
}

console.log("\n2b. Noise and Scale spokes vs analysis/atari_categories.csv");
function robustAgg(suiteKey, algo, kind, how, sel) {
  var lv = (D[suiteKey].perturb || []).filter(function (p) { return p.kind === kind; });
  var per = lv.map(function (l) {
    var pairs = [];
    Object.keys(D[suiteKey].envs).forEach(function (k) {
      var r = l.results[k];
      if (!r || !r[algo]) return;
      var v = norm(suiteKey, k, r[algo][0]);
      var lo = Infinity, hi = -Infinity;
      sel.forEach(function (a) {
        if (!r[a]) return;
        var x = norm(suiteKey, k, r[a][0]);
        if (x < lo) lo = x; if (x > hi) hi = x;
      });
      if (!isFinite(lo) || hi === lo) return;
      pairs.push([(v - lo) / (hi - lo), 0]);
    });
    return agg(pairs, how).v;
  }).filter(isFinite);
  return per.reduce(function (t, x) { return t + x; }, 0) / per.length;
}
[["Rainbow", "Rainbow"], ["CURL", "CURL"], ["BBF", "BBF"],
 ["n-step Return Prediction", "n-step Return Prediction"]].forEach(function (p) {
  [["noise", "Noise"], ["scale", "Scale"]].forEach(function (k) {
    var got = robustAgg("atari", p[0], k[0], "mean", allA);
    check(p[1] + " / " + k[1], got, refRow(p[0])[k[1]], 0.004);
  });
});

console.log("\n3. category coverage sanity");
["atari", "dmc"].forEach(function (s) {
  var counts = {};
  Object.keys(D[s].envs).forEach(function (k) {
    D[s].envs[k].bsuite.forEach(function (c) { counts[c] = (counts[c] || 0) + 1; });
  });
  console.log("  " + s + ":", JSON.stringify(counts));
  var untagged = Object.keys(D[s].envs).filter(function (k) {
    return D[s].axes.some(function (ax) {
      return ax.key !== "bsuite" && (D[s].envs[k][ax.key] == null || D[s].envs[k][ax.key] === "");
    });
  });
  if (untagged.length) { console.log("  FAIL untagged on some axis:", untagged); fails++; }
  else console.log("  ok   every environment tagged on every axis");
});

console.log("\n" + (fails ? fails + " CHECK(S) FAILED" : "all checks passed") + "\n");
process.exit(fails ? 1 : 0);
