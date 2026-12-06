// Undervisited Radar — rank the Roblox games most likely to break out.
//
// Entry point: main.ts, Node 22, standard library only. For every *.in
// snapshot found in $MAKEFUN_INPUT_DIR (default /input) it writes a
// matching *.out answer into $MAKEFUN_OUTPUT_DIR (default /output):
// {"ranked": [...]} with at most ten game ids, or an empty list.
//
// Idea: a game that is about to cross 100k visits usually already shows
// it — a rising recent level, a steady log-slope, a peak it still holds
// on to, fans who favourite it, long sessions. A logistic model turns
// fourteen such signals into one breakout probability per game. The
// fitted numbers live in weights.json (plain data, loaded at startup)
// so this file only holds the method.
//
// A week-level check comes first. In a week where the whole platform
// drifts down, nothing is expected to break out, and the empty list is
// the right answer: it scores full marks on a no-breakout week, while
// any pick at all scores zero there. Otherwise the week is classed
// viral / normal / quiet from the platform drift, and the shortlist
// adapts to it: quiet weeks get few picks at a high bar, viral weeks
// get the full ten, because a long list on a week with only two or
// three breakouts dilutes the score below the passing bar.
//
// Everything is deterministic: no randomness, no clock, no network,
// inputs handled in sorted order, so two runs on the same input write
// byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Fitted model, loaded from the data file next to this script.
const MODEL = JSON.parse(
  readFileSync(new URL('./weights.json', import.meta.url), 'utf8'),
);
const NAMES: string[] = MODEL.feats;
const CENTRE: number[] = MODEL.mu;
const SCALE: number[] = MODEL.sd;
const COEF: number[] = MODEL.w;
const INTERCEPT: number = MODEL.b;

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Week gate: both together mean "expect no breakout this week".
const GATE_SLOPE = -0.015;
const GATE_RATIO = 0.92;
// Above this median slope the week counts as viral.
const VIRAL_SLOPE = 0.02;
// Per week type: lowest probability worth listing, and longest list.
const FLOOR: Record<string, number> = { viral: 0.08, normal: 0.1, quiet: 0.16 };
const CAP: Record<string, number> = { viral: 10, normal: 6, quiet: 3 };

// Middle value of a list (average of the two middle values when even).
function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const h = s.length >> 1;
  return s.length % 2 === 1 ? s[h] : (s[h - 1] + s[h]) / 2;
}

function mean(xs: number[]): number {
  if (xs.length === 0) return 0;
  let sum = 0;
  for (const v of xs) sum += v;
  return sum / xs.length;
}

// OLS slope of y against x for a list of [x, y] points; 0 if undefined.
function olsSlope(pts: [number, number][]): number {
  const n = pts.length;
  if (n < 2) return 0;
  let mx = 0;
  let my = 0;
  for (const [x, y] of pts) {
    mx += x;
    my += y;
  }
  mx /= n;
  my /= n;
  let num = 0;
  let den = 0;
  for (const [x, y] of pts) {
    num += (x - mx) * (y - my);
    den += (x - mx) * (x - mx);
  }
  return den === 0 ? 0 : num / den;
}

// Log-linear slope of one game's daily visits, with no spike handling
// and no shrinkage. Null when fewer than five days have any visits.
function plainSlope(daily: number[]): number | null {
  const pts: [number, number][] = [];
  for (let i = 0; i < daily.length; i++) {
    if (daily[i] > 0) pts.push([i, Math.log(daily[i])]);
  }
  if (pts.length < 5) return null;
  return olsSlope(pts);
}

// Shrunk log-linear slope of a slice of daily visits. When one day
// towers over the slice (its log more than log(2.5) above the middle
// log), that day is a spike, not a trend, and is dropped before
// fitting. The slope is then pulled toward zero by count/(count+3):
// a slope resting on two points is one noisy jump, not a trend.
function shrunkSlope(slice: number[]): number {
  let pts: [number, number][] = [];
  for (let i = 0; i < slice.length; i++) {
    if (slice[i] > 0) pts.push([i, Math.log(slice[i])]);
  }
  if (pts.length >= 3) {
    const logs = pts.map((p) => p[1]).sort((a, b) => a - b);
    const top = logs[logs.length - 1];
    const mid = logs[logs.length >> 1];
    if (top - mid > Math.log(2.5)) {
      pts = pts.filter((p) => p[1] < top);
    }
  }
  const n = pts.length;
  return olsSlope(pts) * (n / (n + 3));
}

// The fourteen features of one game, in the order NAMES lists them.
function featuresOf(game: any): number[] {
  const dv: number[] = game.daily_visits;
  const n = dv.length;
  const week = dv.slice(-7);
  const five = dv.slice(-5);
  const level = median(five);
  const peak = Math.max(...dv);
  const last = dv[n - 1];
  const prev = n >= 2 ? dv[n - 2] : last;
  const needed = (100000 - game.visits) / 30;
  const firstWeek = mean(dv.slice(0, 7));
  const lastWeek = mean(week);
  let up = 0;
  for (let i = Math.max(1, n - 6); i < n; i++) {
    if (dv[i] > dv[i - 1]) up++;
  }

  const byName: Record<string, number> = {
    log_lvl5: Math.log(Math.max(1, level)),
    slope7: shrunkSlope(week),
    slope14: shrunkSlope(dv),
    spike: Math.log(Math.max(1, peak / Math.max(1, median(week)))),
    ret: last / Math.max(1, peak),
    ret2: ((prev + last) / 2) / Math.max(1, peak),
    fav: game.favorites / Math.max(1, game.visits),
    sess: game.avg_session_min,
    log_days: Math.log(Math.max(1, game.days_since_release)),
    log_visits: Math.log(Math.max(1, game.visits)),
    l3need: Math.log(Math.max(0.01, level / needed)),
    growth7: Math.log(Math.max(0.01, lastWeek / Math.max(1, firstWeek))),
    inc: up,
    nz: dv.filter((v) => v > 0).length,
  };
  return NAMES.map((name) => byName[name]);
}

// Breakout probability of one game: logistic regression on its
// standardised features, with the logit clamped to [-30, 30].
function probability(game: any): number {
  const feats = featuresOf(game);
  let z = INTERCEPT;
  for (let i = 0; i < feats.length; i++) {
    z += COEF[i] * ((feats[i] - CENTRE[i]) / SCALE[i]);
  }
  z = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-z));
}

// Platform drift of a snapshot: the median plain log-slope over all
// games, and the established games' (25k+ visits) median last-day
// over median first-day visits. The ratio defaults to 1 when there
// are no established games.
function drift(games: any[]): { medSlope: number; estabRatio: number } {
  const big = games.filter((g) => g.visits >= 25000);
  let ratio = 1;
  if (big.length > 0) {
    const first = median(big.map((g) => g.daily_visits[0]));
    const last = median(big.map((g) => g.daily_visits[g.daily_visits.length - 1]));
    ratio = last / Math.max(1, first);
  }
  const slopes: number[] = [];
  for (const g of games) {
    const s = plainSlope(g.daily_visits);
    if (s !== null) slopes.push(s);
  }
  return { medSlope: median(slopes), estabRatio: ratio };
}

// The ranked answer for one snapshot.
function rank(snapshot: any): string[] {
  const games: any[] = snapshot.games;
  const d = drift(games);
  if (d.medSlope < GATE_SLOPE && d.estabRatio < GATE_RATIO) return [];
  const kind = d.medSlope > VIRAL_SLOPE ? 'viral' : d.medSlope > 0 ? 'normal' : 'quiet';
  const scored: [number, string][] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    scored.push([probability(g), g.id]);
  }
  // Array.sort is stable, so tied probabilities keep snapshot order.
  scored.sort((a, b) => b[0] - a[0]);
  const floor = FLOOR[kind];
  const cap = CAP[kind];
  const picks: string[] = [];
  for (const [p, id] of scored) {
    if (p < floor) break;
    picks.push(id);
    if (picks.length >= cap) break;
  }
  return picks;
}

for (const file of readdirSync(IN_DIR).sort()) {
  if (!file.endsWith('.in')) continue;
  const snapshot = JSON.parse(readFileSync(join(IN_DIR, file), 'utf8'));
  const ranked = rank(snapshot);
  mkdirSync(OUT_DIR, { recursive: true });
  writeFileSync(join(OUT_DIR, file.slice(0, -3) + '.out'), JSON.stringify({ ranked }) + '\n');
}
