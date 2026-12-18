import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  NeuroScalpelEngine,
  loadWeightsFromBuffer,
  modelConfigFromMeta,
} from "../src/engine";
import type {
  ModelConfig,
  ModelMetaLike,
  ModelWeights,
  WeightsManifest,
} from "../src/engine";

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const WEB_DIR = path.resolve(HERE, "..");
export const PROJECT_DIR = path.resolve(WEB_DIR, "..");
export const ASSETS_DIR = path.join(WEB_DIR, "public", "assets");
export const FIXTURES_DIR = path.join(WEB_DIR, "tests", "fixtures");
export const REPORTS_DIR = path.join(PROJECT_DIR, "reports");

export function readJsonFile<T>(filePath: string): T {
  return JSON.parse(fs.readFileSync(filePath, "utf8")) as T;
}

export function readArrayBuffer(filePath: string): ArrayBuffer {
  const buf = fs.readFileSync(filePath);
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer;
}

export interface LoadedEngineAssets {
  manifest: WeightsManifest;
  meta: ModelMetaLike;
  config: ModelConfig;
  weights: ModelWeights;
  engine: NeuroScalpelEngine;
  weightsBuffer: ArrayBuffer;
}

export function loadEngineAssets(): LoadedEngineAssets {
  const manifest = readJsonFile<WeightsManifest>(path.join(ASSETS_DIR, "manifest.json"));
  const meta = readJsonFile<ModelMetaLike>(path.join(ASSETS_DIR, "model_meta.json"));
  const weightsBuffer = readArrayBuffer(path.join(ASSETS_DIR, "weights.bin"));
  const config = modelConfigFromMeta(meta);
  const weights = loadWeightsFromBuffer(weightsBuffer, manifest, config);
  const engine = new NeuroScalpelEngine(weights, config);
  return { manifest, meta, config, weights, engine, weightsBuffer };
}

// ---- parity_fixtures.json shapes ----
export interface FixtureReferenceRun {
  run_id: string;
  state: "baseline" | "zero_ablation" | "corrupted" | "activation_patching";
  input: "clean" | "corrupted";
  zero_heads: string[];
  patch_heads: string[];
  patch_pos: number | null;
  logits: number[][];
  probs: number[][];
  attention: number[][][][]; // [layer][head][T][T]
}

export interface ParityFixture {
  fixture_id: string;
  track: "induction" | "control";
  source: string;
  source_index: number;
  j: number | null;
  length: number;
  tokens_clean: number[];
  tokens_corrupted: number[] | null;
  pred_pos: number;
  target_pos: number;
  target_tok: number;
  runs: FixtureReferenceRun[];
}

export interface ParityFixturesFile {
  schema_version: number;
  reference: {
    runtime: string;
    torch_version: string;
    dtype: string;
    explicit_matmul: boolean;
    fused_attention: boolean;
    float_rounding_decimals: number;
  };
  tolerance: Record<string, number>;
  states: string[];
  fixtures: ParityFixture[];
}

export interface EvalProbesFile {
  schema_version: number;
  sample_size: { induction: number; control: number };
  seed: number;
  induction_probes: Array<{
    probe_idx: number;
    test_idx: number;
    source: string;
    tokens: number[];
    induction_points: Array<{
      pred_pos: number;
      target_pos: number;
      target_tok: number;
      src_a_pos: number;
      src_b_pos: number;
    }>;
    j1_pair: Record<string, unknown>;
    j2_pair: Record<string, unknown>;
  }>;
  control_probes: Array<{
    probe_idx: number;
    control_idx: number;
    source: string;
    control_id: string;
    start: number;
    length: number;
    tokens: number[];
    eval_role: string;
  }>;
  official_full_tables: Record<string, unknown>;
}
