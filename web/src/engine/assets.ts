/**
 * Browser asset loader for the static frontend (fetch -> ArrayBuffer -> engine).
 * Zero backend / API key: just static files under /assets.
 */

import { NeuroScalpelEngine, loadWeightsFromBuffer } from "./index";
import type { ModelMetaLike, ModelWeights, WeightsManifest } from "./types";
import { modelConfigFromMeta } from "./types";

export interface LoadedEngineAssets {
  manifest: WeightsManifest;
  meta: ModelMetaLike;
  weights: ModelWeights;
  engine: NeuroScalpelEngine;
  weightsBuffer: ArrayBuffer;
}

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url}: HTTP ${res.status}`);
  return (await res.json()) as T;
}

/** Resolve the static assets directory against Vite's BASE_URL (subpath-safe). */
export function assetBaseUrl(): string {
  const root = import.meta.env.BASE_URL || "/";
  return `${root.replace(/\/+$/, "")}/assets`;
}

export function assetUrl(name: string): string {
  return `${assetBaseUrl()}/${name.replace(/^\/+/, "")}`;
}

export async function fetchEngineAssets(baseUrl = assetBaseUrl()): Promise<LoadedEngineAssets> {
  const base = baseUrl.replace(/\/+$/, "");
  const [manifest, meta, weightsRes] = await Promise.all([
    fetchJson<WeightsManifest>(`${base}/manifest.json`),
    fetchJson<ModelMetaLike>(`${base}/model_meta.json`),
    fetch(`${base}/weights.bin`),
  ]);
  if (!weightsRes.ok) {
    throw new Error(`Failed to fetch ${base}/weights.bin: HTTP ${weightsRes.status}`);
  }
  const weightsBuffer = await weightsRes.arrayBuffer();
  const config = modelConfigFromMeta(meta);
  const weights = loadWeightsFromBuffer(weightsBuffer, manifest, config);
  const engine = new NeuroScalpelEngine(weights, config);
  return { manifest, meta, weights, engine, weightsBuffer };
}
