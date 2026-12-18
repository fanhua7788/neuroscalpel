/**
 * Static asset loader for Specimen II (Clock Math, (a + b) mod 23).
 *
 * Reuses the untouched pure-TS forward kernel in forward.ts. Only static
 * files under /assets/clock_math are fetched; no backend, no API key.
 */

import { NeuroScalpelEngine, loadWeightsFromBuffer } from "./index";
import type { ModelMetaLike, WeightsManifest } from "./types";
import { modelConfigFromMeta } from "./types";

export interface ClockTask {
  name: string;
  description: string;
  seq_len: number;
  pred_pos: number;
  mod: number;
  eq_token: number;
  vocab: string;
  target: string;
  n_ordered_problems_total: number;
}

export interface ClockKeyCurvePoint {
  step: number;
  train_loss: number | null;
  train_group_accuracy: number;
  train_legal_prob_sum: number;
  dev_loss: number;
  dev_group_accuracy: number;
  dev_legal_prob_sum: number;
  lr?: number;
  wall_s?: number;
}

export interface ClockSplitMetric {
  group_accuracy: number;
  ordered_accuracy: number;
  legal_prob_sum: number;
  n_ordered: number;
  n_groups: number;
  n_correct_ordered?: number;
  n_ordered_correct?: number;
}

export interface ClockSplitSummary {
  file: string;
  sha256: string;
  n_groups: number;
  n_ordered: number;
  early_step5000: ClockSplitMetric;
  late_step30000: ClockSplitMetric;
  early_vs_late?: {
    group_accuracy_gap_pp: number;
    ordered_accuracy_gap_pp: number;
    legal_prob_sum_gap: number;
  };
  note?: string;
}

export interface ClockWeightInfo {
  step: number;
  file: string;
  manifest: string;
  byte_length: number;
  num_tensors: number;
  total_elements: number;
  weights_sha256: string;
  source_checkpoint_sha256: string;
}

export interface ClockMeta extends ModelMetaLike {
  specimen: string;
  project: string;
  task: ClockTask;
  training: {
    run_name: string;
    data_seed: number;
    train_seed: number;
    steps: number;
    full_batch: boolean;
    optimizer: string;
    locked: boolean;
    retrained_after_freeze: boolean;
    key_curve_points: ClockKeyCurvePoint[];
  };
  metric_conventions: Record<string, string>;
  weights: { early: ClockWeightInfo; late: ClockWeightInfo };
  freeze: {
    manifest: string;
    manifest_sha256: string;
    checkpoints: Record<
      "early" | "late",
      { role: string; step: number; path: string; sha256: string; n_bytes: number }
    >;
    data_files: Record<
      string,
      { file: string; sha256: string; n_groups: number; n_ordered: number }
    >;
    locked_test_evaluated_once: boolean;
    policy: string;
  };
  split_summary: {
    train: ClockSplitSummary;
    dev: ClockSplitSummary;
    locked_test: ClockSplitSummary;
  };
  selection_pools: Record<string, unknown>;
  assets: Record<string, string>;
  model: ModelMetaLike["model"] & {
    name?: string;
    architecture?: string;
    params?: number;
    tensors?: number;
    head_labels?: string[];
  };
}

export interface ClockSplitProblem {
  a: number;
  b: number;
  tokens: number[];
  target: number;
  direction: string;
  group: number[];
}

export interface ClockSplitsFile {
  schema_version: number;
  source_files: Record<
    "train" | "dev" | "locked_test",
    { path: string; sha256: string; n_ordered: number; n_groups: number }
  >;
  splits: {
    train: ClockSplitProblem[];
    dev: ClockSplitProblem[];
    locked_test: ClockSplitProblem[];
  };
}

export interface ClockEngineAsset {
  engine: NeuroScalpelEngine;
  manifest: WeightsManifest;
  buffer: ArrayBuffer;
  weightsSha256: string;
  checkpointSha256: string;
  step: number;
  role: string;
  file: string;
}

export interface LoadedClockAssets {
  meta: ClockMeta;
  early: ClockEngineAsset;
  late: ClockEngineAsset;
  splits: ClockSplitsFile;
}

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url}: HTTP ${res.status}`);
  return (await res.json()) as T;
}

async function fetchBin(url: string): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url}: HTTP ${res.status}`);
  return res.arrayBuffer();
}

export async function fetchClockAssets(baseUrl?: string): Promise<LoadedClockAssets> {
  const root = baseUrl ?? `${(import.meta.env.BASE_URL || "/").replace(/\/+$/, "")}/assets`;
  const dir = `${root.replace(/\/+$/, "")}/clock_math`;
  const [meta, splits, earlyManifest, lateManifest, earlyBuf, lateBuf] = await Promise.all([
    fetchJson<ClockMeta>(`${dir}/model_meta.json`),
    fetchJson<ClockSplitsFile>(`${dir}/splits.json`),
    fetchJson<WeightsManifest>(`${dir}/early_manifest.json`),
    fetchJson<WeightsManifest>(`${dir}/late_manifest.json`),
    fetchBin(`${dir}/early_step5000.bin`),
    fetchBin(`${dir}/late_step30000.bin`),
  ]);
  const config = modelConfigFromMeta(meta);
  const build = (
    buffer: ArrayBuffer,
    manifest: WeightsManifest,
    side: "early" | "late",
  ): ClockEngineAsset => {
    const weights = loadWeightsFromBuffer(buffer, manifest, config);
    const engine = new NeuroScalpelEngine(weights, config);
    const info = meta.weights[side];
    return {
      engine,
      manifest,
      buffer,
      weightsSha256: manifest.sha256,
      checkpointSha256: manifest.source_checkpoint_sha256 ?? info.source_checkpoint_sha256,
      step: info.step,
      role: side === "early" ? "early_memorized" : "late_generalized",
      file: info.file,
    };
  };
  return {
    meta,
    splits,
    early: build(earlyBuf, earlyManifest, "early"),
    late: build(lateBuf, lateManifest, "late"),
  };
}
