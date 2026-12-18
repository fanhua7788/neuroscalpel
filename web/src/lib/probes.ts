/**
 * Shared types + pure helpers for the frozen evaluation probes and head combos.
 * No numbers here are pre-computed results: everything is derived live by the
 * engine or read from the static frozen probe sample.
 */

import type { ModelMetaLike } from "../engine";
import type { CasesFile, SceneCase } from "./scene";

export const HEAD_LABELS: readonly string[] = [
  "L0H0",
  "L0H1",
  "L0H2",
  "L0H3",
  "L1H0",
  "L1H1",
  "L1H2",
  "L1H3",
];

export interface PatchPair {
  pair_idx: number;
  split: string;
  j: number;
  pred_pos: number;
  target_pos: number;
  target_tok: number;
  src_a_pos: number;
  src_b_pos: number;
  src_a_tok: number;
  src_b_tok: number;
  corrupted_tok: number;
  tokens_clean: number[];
  tokens_corrupted: number[];
}

export interface InductionPoint {
  pred_pos: number;
  target_pos: number;
  target_tok: number;
  src_a_pos: number;
  src_b_pos: number;
}

export interface InductionProbe {
  probe_idx: number;
  test_idx: number;
  source: string;
  tokens: number[];
  induction_points: InductionPoint[];
  j1_pair: PatchPair;
  j2_pair: PatchPair;
}

export interface ControlProbe {
  probe_idx: number;
  control_idx: number;
  source: string;
  control_id: string;
  start: number;
  length: number;
  tokens: number[];
  eval_role: string;
}

export interface OfficialModeStats {
  n: number;
  mean_prob_base: number;
  mean_prob_ablated: number;
  top1_base: number;
  top1_ablated: number;
  mean_signed_drop_pp: number;
  mean_abs_change_pp: number;
  frac_gt_5pp: number;
  mean_logit_drop: number;
}

export interface OfficialBaselineBlock {
  all?: { n: number; mean_prob: number; top1: number };
  j1?: { n: number; mean_prob: number; top1: number };
  j2plus?: { n: number; mean_prob: number; top1: number };
  n?: number;
  mean_prob_base?: number;
  top1_base?: number;
}

export interface OfficialTable {
  source_file: string;
  role: string;
  n_sequences: number;
  n_copy_points?: number;
  n_prediction_points?: number;
  baseline: OfficialBaselineBlock;
  zero_head_ablation: Record<string, OfficialModeStats>;
  joint_ablation: Record<string, OfficialModeStats>;
  activation_patching_j1?: Record<string, unknown>;
  activation_patching_j2?: Record<string, unknown>;
}

export interface EvalProbesFile {
  schema_version: number;
  description: string;
  sample_size: { induction: number; control: number };
  seed: number;
  sampling: Record<string, unknown>;
  caveats: Record<string, string>;
  induction_probes: InductionProbe[];
  control_probes: ControlProbe[];
  official_full_tables: {
    test_ind_500: OfficialTable;
    control_exhaustive_288: OfficialTable;
  };
}

export function getMarkovRule(meta: ModelMetaLike): number[] {
  const rule = (meta as { markov_rule?: unknown }).markov_rule;
  if (!Array.isArray(rule) || rule.length !== 32 || rule.some((v) => typeof v !== "number")) {
    throw new Error("model_meta.json 缺少合法的 markov_rule（32 环规则）");
  }
  return rule as number[];
}

export function sortHeads(heads: readonly string[]): string[] {
  return [...heads].sort((a, b) => HEAD_LABELS.indexOf(a) - HEAD_LABELS.indexOf(b));
}

export function comboKey(heads: readonly string[]): string {
  return sortHeads(heads).join("+");
}

export function formatCombo(heads: readonly string[]): string {
  return heads.length ? sortHeads(heads).join(" + ") : "基线（未关开关）";
}

/** All 8 single-head + 28 pair-head combinations (canonical order). */
export function allSingleAndPairCombos(): string[][] {
  const out: string[][] = [];
  for (let i = 0; i < HEAD_LABELS.length; i++) out.push([HEAD_LABELS[i]]);
  for (let i = 0; i < HEAD_LABELS.length; i++) {
    for (let j = i + 1; j < HEAD_LABELS.length; j++) {
      out.push([HEAD_LABELS[i], HEAD_LABELS[j]]);
    }
  }
  return out;
}

export interface SandboxCaseOption {
  key: string;
  label: string;
  group: "cases" | "induction_probes" | "control_probes";
  track: "induction" | "control";
  tokens: number[];
  predPos: number;
  targetTok: number;
  sourceRef: string;
}

function pad2(n: number): string {
  return n < 10 ? `0${n}` : `${n}`;
}

export function buildSandboxOptions(
  casesFile: CasesFile,
  probes: EvalProbesFile,
  rule: readonly number[],
): SandboxCaseOption[] {
  const out: SandboxCaseOption[] = [];
  for (const c of casesFile.cases as Array<SceneCase & { role_zh?: string }>) {
    const isControl = c.track === "control" || c.source === "control_exhaustive_288";
    out.push({
      key: `case:${c.case_id}`,
      label: `${c.case_id}${c.role_zh ? ` · ${c.role_zh}` : ""}`,
      group: "cases",
      track: isControl ? "control" : "induction",
      tokens: [...c.tokens_clean],
      predPos: c.pred_pos,
      targetTok: c.target_tok,
      sourceRef: c.source ?? "cases.json",
    });
  }
  for (const p of probes.induction_probes) {
    const pair = p.j1_pair;
    out.push({
      key: `ind:${p.probe_idx}`,
      label: `复制探针 #${pad2(p.probe_idx + 1)} · test_idx ${p.test_idx} · T=${pair.tokens_clean.length}`,
      group: "induction_probes",
      track: "induction",
      tokens: [...pair.tokens_clean],
      predPos: pair.pred_pos,
      targetTok: pair.target_tok,
      sourceRef: "eval_probes.json · test_ind 50 抽样",
    });
  }
  for (const p of probes.control_probes) {
    const predPos = p.tokens.length - 2;
    out.push({
      key: `ctrl:${p.probe_idx}`,
      label: `对照探针 #${pad2(p.probe_idx + 1)} · ${p.control_id}`,
      group: "control_probes",
      track: "control",
      tokens: [...p.tokens],
      predPos,
      targetTok: rule[p.tokens[predPos]],
      sourceRef: "eval_probes.json · control 288 抽样",
    });
  }
  return out;
}

/** Control track target at a prediction position = markov_rule[tokens[pos]]. */
export function controlTargetAt(
  tokens: readonly number[],
  pos: number,
  rule: readonly number[],
): number {
  return rule[tokens[pos]];
}
