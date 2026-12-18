/**
 * Stage-3 scene definitions: case JSON shapes, head roles and repeat-pattern derivation.
 */

export interface SceneCase {
  case_id: string;
  source?: string;
  track?: string;
  role?: string;
  role_zh?: string;
  j?: number | null;
  dev_idx?: number;
  tokens_clean: number[];
  tokens_corrupted?: number[];
  pred_pos: number;
  target_tok: number;
  src_b_pos?: number;
  src_b_tok?: number;
  corrupted_tok?: number;
}

export interface CasesFile {
  cases: SceneCase[];
}

export const MAIN_CASE_ID = "dev_086_2";
export const CONTROL_CASE_ID = "control_start19_len28";

export const HEAD_MAIN = "L1H3";
export const HEAD_BACKUP = "L1H0";

export interface HeadSpec {
  id: string;
  layer: number;
  head: number;
  role: string;
}

/** Neutral labels shown in the professional view / circuit (no causal attribution). */
export const HEADS: readonly HeadSpec[] = [
  { id: "L0H0", layer: 0, head: 0, role: "注意力头" },
  { id: "L0H1", layer: 0, head: 1, role: "注意力头" },
  { id: "L0H2", layer: 0, head: 2, role: "注意力头" },
  { id: "L0H3", layer: 0, head: 3, role: "注意力头" },
  { id: "L1H0", layer: 1, head: 0, role: "注意力头" },
  { id: "L1H1", layer: 1, head: 1, role: "注意力头" },
  { id: "L1H2", layer: 1, head: 2, role: "注意力头" },
  { id: "L1H3", layer: 1, head: 3, role: "注意力头" },
];

export type HeadVisualState = "normal" | "cut" | "pulse" | "patch";

export interface RepeatPattern {
  first: number[];
  /** Positions (0-based) in the visible prefix, e.g. [1,2,3,9,10]. */
  positions: number[];
  firstPositions: number[];
  second: number[];
  secondPositions: number[];
}

/**
 * Find the repeated suffix fragment visible up to predPos (never touches tokens
 * after predPos). For dev_086_2: first=[26,22,4] at positions [1,2,3],
 * second=[26,22] at positions [9,10].
 */
export function findRepeatPattern(tokens: readonly number[], predPos: number): RepeatPattern | null {
  const prefix = tokens.slice(0, predPos + 1);
  const secondStart = predPos - 1;
  if (secondStart < 1) return null;
  let firstStart = -1;
  for (let i = 0; i + 1 < secondStart; i++) {
    if (prefix[i] === prefix[secondStart] && prefix[i + 1] === prefix[predPos]) {
      firstStart = i;
      break;
    }
  }
  if (firstStart < 0) return null;
  const firstEnd = Math.min(prefix.length, firstStart + 3);
  const first = prefix.slice(firstStart, firstEnd);
  const second = prefix.slice(secondStart, predPos + 1);
  const firstPositions: number[] = [];
  for (let i = firstStart; i < firstEnd; i++) firstPositions.push(i);
  const secondPositions: number[] = [];
  for (let i = secondStart; i <= predPos; i++) secondPositions.push(i);
  const positions = [...firstPositions, ...secondPositions];
  return { first, second, firstPositions, secondPositions, positions };
}

export function parseHeadId(id: string): { layer: number; head: number } {
  const m = /^L(\d+)H(\d+)$/.exec(id);
  if (!m) throw new Error(`Invalid head id: ${id}`);
  return { layer: Number(m[1]), head: Number(m[2]) };
}
