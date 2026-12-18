/**
 * NeuroScalpel Stage-2 deterministic inference engine — shared types.
 *
 * Everything here is pure TypeScript / Float32Array. No backend, no API key,
 * no WASM/ONNX runtime.
 */

export interface ModelConfig {
  vocab_size: number;
  d_model: number;
  n_layers: number;
  n_heads: number;
  head_dim: number;
  d_ff: number;
  max_seq_len: number;
  ln_eps: number;
}

export interface TensorManifestEntry {
  name: string;
  shape: number[];
  dtype: string;
  byteOffset: number;
  /** Number of float32 elements */
  length: number;
  /** Number of bytes */
  byteLength: number;
}

export interface WeightsManifest {
  format: string;
  dtype: string;
  endianness: string;
  byteLength: number;
  num_tensors: number;
  total_elements: number;
  sha256: string;
  /** Optional alias present in clock-math manifests (same value as sha256). */
  weights_sha256?: string;
  source_checkpoint?: string;
  source_checkpoint_sha256?: string;
  tensors: TensorManifestEntry[];
}

export interface LayerWeights {
  wqW: Float32Array;
  wqB: Float32Array;
  wkW: Float32Array;
  wkB: Float32Array;
  wvW: Float32Array;
  wvB: Float32Array;
  woW: Float32Array;
  woB: Float32Array;
  lnAttnW: Float32Array;
  lnAttnB: Float32Array;
  lnFfW: Float32Array;
  lnFfB: Float32Array;
  ff1W: Float32Array;
  ff1B: Float32Array;
  ff2W: Float32Array;
  ff2B: Float32Array;
}

export interface ModelWeights {
  tokenEmbed: Float32Array; // [vocab, d_model]
  posEmbed: Float32Array; // [max_seq_len, d_model]
  layers: LayerWeights[];
  lnFinalW: Float32Array;
  lnFinalB: Float32Array;
  lmHeadW: Float32Array; // [vocab, d_model]
  lmHeadB: Float32Array; // [vocab]
}

export interface HeadRef {
  layer: number;
  head: number;
}

export type HeadLabel = string; // e.g. "L1H3"

export interface PatchSpec {
  /** Position whose z_h is replaced (same position in clean cache and target run). */
  pos: number;
  /** Heads to patch at `pos`. */
  heads: HeadRef[];
  /** Full clean z_h cache, indexed [layer][head] -> Float32Array of length T*head_dim. */
  sourceHeads: Float32Array[][];
}

export interface ForwardOptions {
  /** Heads whose pre-W_O z_h is zeroed at all positions (W_O bias is preserved). */
  zeroHeads?: HeadRef[];
  /** Optional clean->corrupted activation patch at a single position. */
  patch?: PatchSpec;
  /**
   * Optional continuous per-head output gain applied to z_h before W_O
   * (after zero/patch, b_O untouched): z_h[i] = fround(z_h[i] * fround(scale)).
   * Omitted or 1.0 for every head keeps the original bit-identical path;
   * scale = 0 is equivalent to zero ablation; negative / >1 values are supported.
   */
  headScales?: Partial<Record<HeadLabel, number>>;
}

export interface ForwardResult {
  seqLen: number;
  /** T * vocab_size, row-major [t][vocab] */
  logits: Float32Array;
  /** T * vocab_size, row-major softmax(logits) */
  probs: Float32Array;
  /** [layer][head] -> Float32Array T*T row-major [query][key], causal softmax weights */
  attention: Float32Array[][];
  /** [layer][head] -> Float32Array T*head_dim (z_h used to build W_O input, post interventions) */
  heads: Float32Array[][];
}

export interface ActivationPatchingResult {
  clean: ForwardResult;
  corrupted: ForwardResult;
  patched: ForwardResult;
  predPos: number;
  patchHeads: HeadRef[];
}

export interface ModelMetaLike {
  seed?: number;
  steps?: number;
  checkpoint_sha256?: string;
  model: {
    vocab_size: number;
    d_model: number;
    n_layers: number;
    n_heads: number;
    head_dim?: number;
    d_ff: number;
    max_seq_len: number;
    ln_eps: number;
  };
  [key: string]: unknown;
}

export function modelConfigFromMeta(meta: ModelMetaLike): ModelConfig {
  const m = meta.model;
  const headDim = m.head_dim ?? Math.floor(m.d_model / m.n_heads);
  return {
    vocab_size: m.vocab_size,
    d_model: m.d_model,
    n_layers: m.n_layers,
    n_heads: m.n_heads,
    head_dim: headDim,
    d_ff: m.d_ff,
    max_seq_len: m.max_seq_len,
    ln_eps: m.ln_eps,
  };
}
