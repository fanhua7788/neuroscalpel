/**
 * Pure helpers for Specimen II — (a + b) mod 23 clock math.
 * Every prediction/accuracy/legal-mass value here is computed live by the
 * untouched pure-TS forward kernel over the full 32-token softmax (NO mask).
 */

import type { ForwardResult, HeadRef, NeuroScalpelEngine } from "../engine";
import type { ClockSplitsFile } from "../engine/clockAssets";

export const CLOCK_MOD = 23;
export const CLOCK_VOCAB = 32;
export const CLOCK_EQ_TOKEN = 23;
export const CLOCK_N_ORDERED = CLOCK_MOD * CLOCK_MOD; // 529
export const CLOCK_N_GROUPS = (CLOCK_MOD * (CLOCK_MOD + 1)) / 2; // 276

export function clockTarget(a: number, b: number): number {
  return (((a + b) % CLOCK_MOD) + CLOCK_MOD) % CLOCK_MOD;
}

export function clockTokens(a: number, b: number): [number, number, number] {
  return [a, b, CLOCK_EQ_TOKEN];
}

export interface ClockTopEntry {
  token: number;
  prob: number;
  rank: number;
}

export interface ClockEval {
  a: number;
  b: number;
  target: number;
  pred: number;
  prob: number;
  targetProb: number;
  /** sum of softmax probabilities over legal digits 0..22 */
  legalMass: number;
  correct: boolean;
  outsideLegal: boolean;
  top3: ClockTopEntry[];
}

export function evalClock(
  engine: NeuroScalpelEngine,
  a: number,
  b: number,
  forwardResult?: ForwardResult,
): ClockEval {
  const res = forwardResult ?? engine.forward(clockTokens(a, b));
  const V = engine.config.vocab_size;
  const row = 2 * V;
  let pred = 0;
  let best = res.probs[row];
  let legalMass = 0;
  const entries: Array<{ token: number; prob: number }> = [];
  for (let t = 0; t < V; t++) {
    const p = res.probs[row + t];
    if (p > best) {
      best = p;
      pred = t;
    }
    if (t < CLOCK_MOD) legalMass += p;
    entries.push({ token: t, prob: p });
  }
  entries.sort((x, y) => y.prob - x.prob || x.token - y.token);
  const target = clockTarget(a, b);
  return {
    a,
    b,
    target,
    pred,
    prob: res.probs[row + pred],
    targetProb: res.probs[row + target],
    legalMass,
    correct: pred === target && pred >= 0 && pred < CLOCK_MOD,
    outsideLegal: pred < 0 || pred >= CLOCK_MOD,
    top3: entries.slice(0, 3).map((e, i) => ({ token: e.token, prob: e.prob, rank: i + 1 })),
  };
}

export interface ClockMatrixCell {
  a: number;
  b: number;
  target: number;
  pred: number;
  prob: number;
  correct: boolean;
}

export interface ClockMatrixResult {
  cells: ClockMatrixCell[];
  elapsedMs: number;
  orderedCorrect: number;
  orderedTotal: number;
  orderedAccuracy: number;
  groupCorrectSum: number;
  groupTotal: number;
  groupAccuracy: number;
  legalMassMean: number;
}

export function zeroHeadsOption(zeroHead: string | null): { zeroHeads?: HeadRef[] } {
  if (!zeroHead) return {};
  const m = /^L(\d+)H(\d+)$/.exec(zeroHead);
  if (!m) throw new Error(`Invalid head label: ${zeroHead}`);
  return { zeroHeads: [{ layer: Number(m[1]), head: Number(m[2]) }] };
}

/** Compute all 529 ordered problems live; measure the browser-side elapsed ms. */
export function computeClockMatrix(
  engine: NeuroScalpelEngine,
  zeroHead: string | null = null,
): ClockMatrixResult {
  const V = engine.config.vocab_size;
  const opts = zeroHeadsOption(zeroHead);
  const cells: ClockMatrixCell[] = new Array(CLOCK_N_ORDERED);
  const t0 = performance.now();
  let legalSum = 0;
  for (let a = 0; a < CLOCK_MOD; a++) {
    for (let b = 0; b < CLOCK_MOD; b++) {
      const res = engine.forward(clockTokens(a, b), opts);
      const row = 2 * V;
      let pred = 0;
      let best = res.probs[row];
      let legal = 0;
      for (let t = 0; t < V; t++) {
        const p = res.probs[row + t];
        if (p > best) {
          best = p;
          pred = t;
        }
        if (t < CLOCK_MOD) legal += p;
      }
      legalSum += legal;
      const target = clockTarget(a, b);
      cells[a * CLOCK_MOD + b] = {
        a,
        b,
        target,
        pred,
        prob: res.probs[row + pred],
        correct: pred === target,
      };
    }
  }
  const elapsedMs = performance.now() - t0;
  let orderedCorrect = 0;
  for (const c of cells) if (c.correct) orderedCorrect++;
  // Group-equal-weight: mean over 276 unordered groups (diagonal counted once).
  let groupSum = 0;
  let groupCount = 0;
  for (let a = 0; a < CLOCK_MOD; a++) {
    for (let b = a; b < CLOCK_MOD; b++) {
      const ab = cells[a * CLOCK_MOD + b];
      if (a === b) {
        groupSum += ab.correct ? 1 : 0;
      } else {
        const ba = cells[b * CLOCK_MOD + a];
        groupSum += ((ab.correct ? 1 : 0) + (ba.correct ? 1 : 0)) / 2;
      }
      groupCount++;
    }
  }
  return {
    cells,
    elapsedMs,
    orderedCorrect,
    orderedTotal: CLOCK_N_ORDERED,
    orderedAccuracy: orderedCorrect / CLOCK_N_ORDERED,
    groupCorrectSum: groupSum,
    groupTotal: groupCount,
    groupAccuracy: groupSum / groupCount,
    legalMassMean: legalSum / CLOCK_N_ORDERED,
  };
}

export type ClockSplitClass = "train" | "dev" | "locked_test";
export type ClockPracticeLabel = "已练" | "未练";

export interface ClockSplitIndex {
  orderedClass: Map<string, ClockSplitClass>;
  trainOrdered: Set<string>;
  devOrdered: Set<string>;
  lockedOrdered: Set<string>;
  trainGroups: Set<string>;
  devProblems: ClockSplitsFile["splits"]["dev"];
  trainProblems: ClockSplitsFile["splits"]["train"];
  lockedProblems: ClockSplitsFile["splits"]["locked_test"];
}

export function keyAB(a: number, b: number): string {
  return `${a},${b}`;
}

export function groupKey(a: number, b: number): string {
  return a <= b ? `${a},${b}` : `${b},${a}`;
}

export function buildSplitIndex(splits: ClockSplitsFile): ClockSplitIndex {
  const orderedClass = new Map<string, ClockSplitClass>();
  const makeSet = (key: ClockSplitClass) => {
    const s = new Set<string>();
    for (const p of splits.splits[key]) {
      s.add(keyAB(p.a, p.b));
      orderedClass.set(keyAB(p.a, p.b), key);
    }
    return s;
  };
  const trainOrdered = makeSet("train");
  const devOrdered = makeSet("dev");
  const lockedOrdered = makeSet("locked_test");
  const trainGroups = new Set<string>();
  for (const p of splits.splits.train) trainGroups.add(groupKey(p.a, p.b));
  return {
    orderedClass,
    trainOrdered,
    devOrdered,
    lockedOrdered,
    trainGroups,
    devProblems: splits.splits.dev,
    trainProblems: splits.splits.train,
    lockedProblems: splits.splits.locked_test,
  };
}

/**
 * Before reveal we only say whether an ordered problem is in train
 * ("已练") or not ("未练"); we never disclose locked_test membership.
 */
export function practiceLabel(index: ClockSplitIndex, a: number, b: number): ClockPracticeLabel {
  return index.trainOrdered.has(keyAB(a, b)) ? "已练" : "未练";
}

export function splitClassOf(
  index: ClockSplitIndex,
  a: number,
  b: number,
): ClockSplitClass | null {
  return index.orderedClass.get(keyAB(a, b)) ?? null;
}

export function formatClockPct(p: number, digits = 2): string {
  return `${(p * 100).toFixed(digits)}%`;
}
