/**
 * Pure helpers that read live engine outputs (probs / ranks / attention).
 * Nothing here reads pre-filled numbers from cases.json.
 */

import type { ForwardResult } from "../engine";

export interface TopEntry {
  token: number;
  prob: number;
  rank: number;
}

export interface ResultSummary {
  targetProb: number;
  targetRank: number;
  top1Token: number;
  top1Prob: number;
  top5: TopEntry[];
}

export function summarize(
  res: ForwardResult,
  predPos: number,
  targetTok: number,
  vocabSize: number,
): ResultSummary {
  const row = predPos * vocabSize;
  const targetProb = res.probs[row + targetTok];
  const entries: Array<{ token: number; prob: number }> = [];
  for (let t = 0; t < vocabSize; t++) {
    entries.push({ token: t, prob: res.probs[row + t] });
  }
  entries.sort((a, b) => (b.prob - a.prob) || (a.token - b.token));
  const top5: TopEntry[] = entries.slice(0, 5).map((e, i) => ({
    token: e.token,
    prob: e.prob,
    rank: i + 1,
  }));
  let targetRank = entries.length;
  for (let i = 0; i < entries.length; i++) {
    if (entries[i].token === targetTok) {
      targetRank = i + 1;
      break;
    }
  }
  return {
    targetProb,
    targetRank,
    top1Token: entries[0].token,
    top1Prob: entries[0].prob,
    top5,
  };
}

/** Live attention row at queryPos, keys 0..maxKeyPos. */
export function attentionWeights(
  res: ForwardResult,
  layer: number,
  head: number,
  queryPos: number,
  maxKeyPos: number,
): Array<{ pos: number; weight: number }> {
  const T = res.seqLen;
  const mat = res.attention[layer][head];
  const last = Math.min(maxKeyPos, T - 1);
  const out: Array<{ pos: number; weight: number }> = [];
  for (let s = 0; s <= last; s++) {
    out.push({ pos: s, weight: mat[queryPos * T + s] });
  }
  return out;
}

export interface RankedToken {
  token: number;
  prob: number;
  logit: number;
  rank: number;
}

/** Full-vocab ranking for one prediction row (prob desc, tie -> token asc). */
export function rankTokens(
  res: ForwardResult,
  rowIndex: number,
  vocabSize: number,
): RankedToken[] {
  const off = rowIndex * vocabSize;
  const entries: RankedToken[] = [];
  for (let t = 0; t < vocabSize; t++) {
    entries.push({
      token: t,
      prob: res.probs[off + t],
      logit: res.logits[off + t],
      rank: 0,
    });
  }
  entries.sort((a, b) => b.prob - a.prob || a.token - b.token);
  for (let i = 0; i < entries.length; i++) entries[i].rank = i + 1;
  return entries;
}

export function formatPct(p: number): string {
  const pct = p * 100;
  if (pct >= 0.1) return `${pct.toFixed(2)}%`;
  if (pct >= 0.001) return `${pct.toFixed(3)}%`;
  return `${pct.toFixed(4)}%`;
}

/** Signed percentage-point difference; pass (new - old) * 100. */
export function formatSignedPp(deltaPp: number, digits = 1): string {
  const sign = deltaPp > 0 ? "+" : deltaPp < 0 ? "−" : "±";
  return `${sign}${Math.abs(deltaPp).toFixed(digits)} pp`;
}

export function formatMs(ms: number): string {
  if (ms >= 100) return ms.toFixed(0);
  if (ms >= 10) return ms.toFixed(1);
  return ms.toFixed(2);
}

export function formatBytes(n: number): string {
  return `${n.toLocaleString("en-US")} bytes（${(n / 1024).toFixed(1)} KiB）`;
}
