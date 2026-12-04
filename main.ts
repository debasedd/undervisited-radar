// Undervisited Radar — rank the next Roblox breakout.
// Reads one snapshot (JSON) from /input/<id>.in (or $MAKEFUN_INPUT_DIR),
// writes {"ranked": [...]} to /output/<id>.out (or $MAKEFUN_OUTPUT_DIR).
// Node 22, stdlib only. Deterministic: no randomness, no clock, fixed
// iteration order, so the two grader runs write identical bytes.
//
// Method (fitted on the 12 public practice snapshots + the brief example):
//  1. Per game, a logistic-regression score from robust trend features:
//     recent level, shrunk log-slope, spike ratio, post-spike retention,
//     favorites share, session length, age, visits, level-vs-need, growth,
//     consecutive rises, and number of nonzero days. Weights were fitted
//     offline on the practice snapshots (leave-one-snapshot-out CV:
//     92/100 dev points) and are frozen constants here.
//  2. A week-type gate from platform drift: the median per-game log-slope
//     and the established games' median day-13/day-0 ratio. When both are
//     deep in no-breakout territory the week is a no-breakout week and the
//     answer is the empty list (worth 5 points a test; any pick scores 0).
//  3. Otherwise, rank by the score and list only games above a
//     probability threshold, with the list length capped by week type:
//     viral weeks list up to 10, normal up to 6, quiet up to 3 (a quiet
//     week has only 2-4 breakouts, so a long list dilutes the DCG score
//     below the bar).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---- fitted logistic regression (v3full, l2=0.1, fit on all 13 public examples) ----
const FEATS = ['log_lvl5', 'slope7', 'slope14', 'spike', 'ret', 'ret2', 'fav', 'sess', 'log_days', 'log_visits', 'l3need', 'growth7', 'inc', 'nz'];
const MU = [4.3214, 0.0076, 0.0101, 1.1687, 0.6775, 0.658, 0.0525, 13.8967, 3.5723, 8.0599, -3.2834, 1.0818, 2.6092, 11.9295];
const SD = [1.8413, 0.0865, 0.0648, 1.6939, 0.2696, 0.2363, 0.0298, 7.7471, 1.5816, 1.3162, 1.2118, 1.9298, 1.1402, 4.0282];
const W = [-1.0492, -0.5805, 1.3475, 0.0413, 1.5106, -0.5811, 0.4427, 0.2781, -1.1202, 0.5613, 1.7247, 0.0157, 0.425, 0.3438];
const B = -6.1281;

// ---- week gate / type thresholds (from the practice snapshots) ----
const GATE_SLOPE = -0.015; // median per-game log-slope below this + estab < 0.92 => no-breakout week
const GATE_ESTAB = 0.92;
const VIRAL_SLOPE = 0.02; // median slope above this => viral week

// ---- per-type list rules ----
const TAU = { viral: 0.08, normal: 0.10, quiet: 0.15 };
const MAXLEN = { viral: 10, normal: 6, quiet: 3 };

function median(xs) {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function logSlope(dv) {
  // Raw log-linear slope on the nonzero days (used for the week median).
  const pts = [];
  for (let i = 0; i < dv.length; i++) if (dv[i] > 0) pts.push([i, Math.log(dv[i])]);
  if (pts.length < 5) return null;
  const n = pts.length;
  let mx = 0, my = 0;
  for (const p of pts) { mx += p[0]; my += p[1]; }
  mx /= n; my /= n;
  let den = 0, num = 0;
  for (const p of pts) { den += (p[0] - mx) ** 2; num += (p[0] - mx) * (p[1] - my); }
  return den === 0 ? 0 : num / den;
}

// Log-linear slope on a slice, spike day excluded, shrunk toward 0 when
// few points (a 2-point slope is one noisy jump, not a trend).
function slopeShrunk(slice) {
  let pts = [];
  for (let i = 0; i < slice.length; i++) if (slice[i] > 0) pts.push([i, Math.log(slice[i])]);
  if (pts.length >= 3) {
    const vals = pts.map((p) => p[1]).sort((a, b) => a - b);
    const mx = vals[vals.length - 1];
    const medv = vals[vals.length >> 1];
    if (mx - medv > Math.log(2.5)) pts = pts.filter((p) => p[1] < mx);
  }
  const npts = pts.length;
  let s = 0;
  if (npts >= 2) {
    let mx = 0, my = 0;
    for (const p of pts) { mx += p[0]; my += p[1]; }
    mx /= npts; my /= npts;
    let den = 0, num = 0;
    for (const p of pts) { den += (p[0] - mx) ** 2; num += (p[0] - mx) * (p[1] - my); }
    s = den === 0 ? 0 : num / den;
  }
  return s * (npts / (npts + 3));
}

function gameFeatures(g) {
  const dv = g.daily_visits;
  const n = dv.length;
  const last7 = dv.slice(-7);
  const last5 = dv.slice(-5);
  const lvl5 = median(last5);
  const maxDv = Math.max(...dv);
  const need = (100000 - g.visits) / 30;
  const last1 = dv[n - 1];
  const ret = last1 / Math.max(1, maxDv);
  const ret2 = ((dv[n - 2] ?? last1) + last1) / 2 / Math.max(1, maxDv);
  const spike = maxDv / Math.max(1, median(last7));
  const first7 = dv.slice(0, 7).reduce((a, b) => a + b, 0) / 7;
  const last7m = last7.reduce((a, b) => a + b, 0) / 7;
  const growth7 = last7m / Math.max(1, first7);
  let inc = 0;
  for (let i = Math.max(1, n - 6); i < n; i++) if (dv[i] > dv[i - 1]) inc++;
  const nz = dv.filter((v) => v > 0).length;
  const f = {
    log_lvl5: Math.log(Math.max(1, lvl5)),
    slope7: slopeShrunk(last7),
    slope14: slopeShrunk(dv),
    spike: Math.log(Math.max(1, spike)),
    ret,
    ret2,
    fav: g.favorites / Math.max(1, g.visits),
    sess: g.avg_session_min,
    log_days: Math.log(Math.max(1, g.days_since_release)),
    log_visits: Math.log(Math.max(1, g.visits)),
    l3need: Math.log(Math.max(0.01, lvl5 / need)),
    growth7: Math.log(Math.max(0.01, growth7)),
    inc,
    nz,
  };
  return f;
}

function scoreGame(g) {
  const f = gameFeatures(g);
  let z = B;
  for (let i = 0; i < FEATS.length; i++) {
    z += W[i] * ((f[FEATS[i]] - MU[i]) / SD[i]);
  }
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
}

function weekFeatures(games) {
  const estab = games.filter((g) => g.visits >= 25000);
  let estabRatio = 1;
  if (estab.length > 0) {
    const d0 = median(estab.map((g) => g.daily_visits[0]));
    const d1 = median(estab.map((g) => g.daily_visits[g.daily_visits.length - 1]));
    estabRatio = d1 / Math.max(1, d0);
  }
  const slopes = [];
  for (const g of games) {
    const s = logSlope(g.daily_visits);
    if (s !== null) slopes.push(s);
  }
  return { medSlope: median(slopes), estabRatio };
}

function rankSnapshot(snap) {
  const games = snap.games;
  const wf = weekFeatures(games);
  // No-breakout week: platform drift is deep negative and established
  // games are shrinking. Any pick scores 0; the empty list scores 1.
  if (wf.medSlope < GATE_SLOPE && wf.estabRatio < GATE_ESTAB) return [];
  const type = wf.medSlope > VIRAL_SLOPE ? 'viral' : wf.medSlope > 0 ? 'normal' : 'quiet';
  const scored = [];
  for (const g of games) {
    if (g.visits >= 25000) continue; // ineligible
    scored.push([scoreGame(g), g.id]);
  }
  scored.sort((a, b) => b[0] - a[0]);
  const tau = TAU[type];
  const picks = [];
  for (const [p, id] of scored) {
    if (p < tau) break;
    picks.push(id);
    if (picks.length >= MAXLEN[type]) break;
  }
  return picks;
}

const files = readdirSync(INPUT_DIR).sort();
for (const file of files) {
  if (!file.endsWith('.in')) continue;
  const snap = JSON.parse(readFileSync(join(INPUT_DIR, file), 'utf8'));
  const ranked = rankSnapshot(snap);
  const outName = file.slice(0, -3) + '.out';
  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(join(OUTPUT_DIR, outName), JSON.stringify({ ranked }) + '\n');
}
