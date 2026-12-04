// Undervisited Radar — rank the Roblox games most likely to break out.
//
// Reads every *.in snapshot in /input (or $MAKEFUN_INPUT_DIR) and writes
// {"ranked": [...]} to the matching *.out file in /output (or
// $MAKEFUN_OUTPUT_DIR). Node 22, standard library only.
//
// How it decides: each eligible game (under 25,000 visits) gets a breakout
// probability from a logistic regression over trend features of its 14
// daily-visit counts. The fitted weights live in weights.json next to this
// file (a plain data file, allowed by the rules) and are loaded at startup.
// A platform-wide drift check first classifies the week: when the whole
// platform is shrinking, no game is expected to break out, so the answer is
// the empty list (which scores full marks on a no-breakout week, while any
// pick scores zero). Otherwise the list length and probability cutoff adapt
// to the week type — viral weeks get up to 10 picks, normal weeks 6, quiet
// weeks only 3, because a long list dilutes the score when few games break
// out.
//
// The program is fully deterministic: no randomness, no clock reads, no
// network, and files are processed in sorted order, so two runs produce
// byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// The fitted model: 14 features, their standardisation constants, the
// regression weights and the intercept. Loaded from the data file so the
// code stays separate from the fitted numbers.
const MODEL = JSON.parse(
  readFileSync(new URL('./weights.json', import.meta.url), 'utf8'),
);
const FEATURE_NAMES: string[] = MODEL.feats;
const MU: number[] = MODEL.mu;
const SD: number[] = MODEL.sd;
const W: number[] = MODEL.w;
const B: number = MODEL.b;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Week gate: both conditions together mean "no breakout this week".
const GATE_MED_SLOPE = -0.015;
const GATE_ESTAB_RATIO = 0.92;
// Median slope above this means a viral week.
const VIRAL_MED_SLOPE = 0.02;
// Minimum probability to list a game, and the longest list, per week type.
const MIN_PROB: Record<string, number> = { viral: 0.08, normal: 0.1, quiet: 0.15 };
const MAX_PICKS: Record<string, number> = { viral: 10, normal: 6, quiet: 3 };

function middleValue(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const half = sorted.length >> 1;
  if (sorted.length % 2 === 1) return sorted[half];
  return (sorted[half - 1] + sorted[half]) / 2;
}

function average(values: number[]): number {
  if (values.length === 0) return 0;
  let total = 0;
  for (const v of values) total += v;
  return total / values.length;
}

// Ordinary least-squares slope of log(value) against day index, using only
// the days with a nonzero count. Returns 0 when the slope is undefined.
function leastSquaresSlope(points: [number, number][]): number {
  const n = points.length;
  if (n < 2) return 0;
  let meanX = 0;
  let meanY = 0;
  for (const [x, y] of points) {
    meanX += x;
    meanY += y;
  }
  meanX /= n;
  meanY /= n;
  let numerator = 0;
  let denominator = 0;
  for (const [x, y] of points) {
    numerator += (x - meanX) * (y - meanY);
    denominator += (x - meanX) * (x - meanX);
  }
  return denominator === 0 ? 0 : numerator / denominator;
}

// Raw log-linear slope of a game's daily visits (no spike handling, no
// shrinkage). Used for the week-level drift. null when too few nonzero days.
function rawLogSlope(daily: number[]): number | null {
  const points: [number, number][] = [];
  for (let i = 0; i < daily.length; i++) {
    if (daily[i] > 0) points.push([i, Math.log(daily[i])]);
  }
  if (points.length < 5) return null;
  return leastSquaresSlope(points);
}

// Shrunk log-linear slope of a slice of daily visits. A single huge day
// (a spike) is dropped when it towers over the slice's middle value, and
// the slope is pulled toward zero when it rests on few points, because a
// two-point slope is one noisy jump, not a trend.
function shrunkLogSlope(slice: number[]): number {
  let points: [number, number][] = [];
  for (let i = 0; i < slice.length; i++) {
    if (slice[i] > 0) points.push([i, Math.log(slice[i])]);
  }
  if (points.length >= 3) {
    const logs = points.map((p) => p[1]).sort((a, b) => a - b);
    const top = logs[logs.length - 1];
    const middle = logs[logs.length >> 1];
    if (top - middle > Math.log(2.5)) {
      points = points.filter((p) => p[1] < top);
    }
  }
  const slope = leastSquaresSlope(points);
  const count = points.length;
  return slope * (count / (count + 3));
}

// The 14 trend features of one game, in the order FEATURE_NAMES lists.
function extractFeatures(game: any): number[] {
  const dv: number[] = game.daily_visits;
  const n = dv.length;
  const lastWeek = dv.slice(-7);
  const lastFive = dv.slice(-5);
  const recentLevel = middleValue(lastFive);
  const peak = Math.max(...dv);
  const perDayNeeded = (100000 - game.visits) / 30;
  const yesterday = dv[n - 1];
  const retention = yesterday / Math.max(1, peak);
  const dayBefore = n >= 2 ? dv[n - 2] : yesterday;
  const retention2 = ((dayBefore + yesterday) / 2) / Math.max(1, peak);
  const spikeRatio = peak / Math.max(1, middleValue(lastWeek));
  const earlyMean = average(dv.slice(0, 7));
  const lateMean = average(lastWeek);
  const growth = lateMean / Math.max(1, earlyMean);
  let rises = 0;
  for (let i = Math.max(1, n - 6); i < n; i++) {
    if (dv[i] > dv[i - 1]) rises++;
  }
  const nonzeroDays = dv.filter((v) => v > 0).length;

  const byName: Record<string, number> = {
    log_lvl5: Math.log(Math.max(1, recentLevel)),
    slope7: shrunkLogSlope(lastWeek),
    slope14: shrunkLogSlope(dv),
    spike: Math.log(Math.max(1, spikeRatio)),
    ret: retention,
    ret2: retention2,
    fav: game.favorites / Math.max(1, game.visits),
    sess: game.avg_session_min,
    log_days: Math.log(Math.max(1, game.days_since_release)),
    log_visits: Math.log(Math.max(1, game.visits)),
    l3need: Math.log(Math.max(0.01, recentLevel / perDayNeeded)),
    growth7: Math.log(Math.max(0.01, growth)),
    inc: rises,
    nz: nonzeroDays,
  };
  return FEATURE_NAMES.map((name) => byName[name]);
}

// Breakout probability of one game from its features.
function breakoutProbability(game: any): number {
  const features = extractFeatures(game);
  let z = B;
  for (let i = 0; i < features.length; i++) {
    z += W[i] * ((features[i] - MU[i]) / SD[i]);
  }
  const clamped = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-clamped));
}

// Platform drift for a snapshot: the median raw log-slope across games,
// and the established games' (25k+ visits) median last-day / first-day
// ratio. The second defaults to 1 when there are no established games.
function weekDrift(games: any[]): { medSlope: number; estabRatio: number } {
  const established = games.filter((g) => g.visits >= 25000);
  let estabRatio = 1;
  if (established.length > 0) {
    const firstDay = middleValue(established.map((g) => g.daily_visits[0]));
    const lastDay = middleValue(
      established.map((g) => g.daily_visits[g.daily_visits.length - 1]),
    );
    estabRatio = lastDay / Math.max(1, firstDay);
  }
  const slopes: number[] = [];
  for (const g of games) {
    const s = rawLogSlope(g.daily_visits);
    if (s !== null) slopes.push(s);
  }
  return { medSlope: middleValue(slopes), estabRatio };
}

// The ranked answer for one snapshot: [] on a no-breakout week, otherwise
// the eligible games by descending probability, cut at the week type's
// probability floor and list length.
function rankSnapshot(snapshot: any): string[] {
  const games: any[] = snapshot.games;
  const drift = weekDrift(games);
  if (drift.medSlope < GATE_MED_SLOPE && drift.estabRatio < GATE_ESTAB_RATIO) {
    return [];
  }
  const kind =
    drift.medSlope > VIRAL_MED_SLOPE
      ? 'viral'
      : drift.medSlope > 0
        ? 'normal'
        : 'quiet';
  const scored: [number, string][] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    scored.push([breakoutProbability(g), g.id]);
  }
  // Array.sort is stable, so equal probabilities keep snapshot order.
  scored.sort((a, b) => b[0] - a[0]);
  const floor = MIN_PROB[kind];
  const cap = MAX_PICKS[kind];
  const picks: string[] = [];
  for (const [p, id] of scored) {
    if (p < floor) break;
    picks.push(id);
    if (picks.length >= cap) break;
  }
  return picks;
}

const inputFiles = readdirSync(INPUT_DIR).sort();
for (const file of inputFiles) {
  if (!file.endsWith('.in')) continue;
  const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, file), 'utf8'));
  const ranked = rankSnapshot(snapshot);
  const outName = file.slice(0, -3) + '.out';
  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(join(OUTPUT_DIR, outName), JSON.stringify({ ranked }) + '\n');
}
