/**
 * Weight manifest + binary loader.
 *
 * weights.bin is a compact little-endian float32 blob; manifest.json lists
 * every tensor with shape / byteOffset / length (elements) / byteLength.
 * We decode explicitly with DataView.getFloat32(offset, true) so the result
 * is independent of host endianness.
 */

import type {
  HeadLabel,
  HeadRef,
  LayerWeights,
  ModelConfig,
  ModelWeights,
  TensorManifestEntry,
  WeightsManifest,
} from "./types";

export class WeightLoadError extends Error {}

interface LoadedTensor {
  data: Float32Array;
  shape: number[];
}

function decodeTensor(buffer: ArrayBuffer, entry: TensorManifestEntry): Float32Array {
  if (entry.dtype !== "float32") {
    throw new WeightLoadError(`Unsupported dtype for ${entry.name}: ${entry.dtype}`);
  }
  const expectedBytes = entry.length * 4;
  if (entry.byteLength !== expectedBytes) {
    throw new WeightLoadError(
      `Tensor ${entry.name}: byteLength ${entry.byteLength} != length*4 ${expectedBytes}`,
    );
  }
  if (entry.byteOffset < 0 || entry.byteOffset + entry.byteLength > buffer.byteLength) {
    throw new WeightLoadError(`Tensor ${entry.name}: byte range out of bounds`);
  }
  if (entry.byteOffset % 4 !== 0) {
    throw new WeightLoadError(`Tensor ${entry.name}: byteOffset not 4-byte aligned`);
  }
  if (entry.shape.reduce((a, b) => a * b, 1) !== entry.length) {
    throw new WeightLoadError(`Tensor ${entry.name}: shape product != length`);
  }
  const view = new DataView(buffer);
  const out = new Float32Array(entry.length);
  for (let i = 0; i < entry.length; i++) {
    out[i] = view.getFloat32(entry.byteOffset + i * 4, true); // true = little-endian
  }
  return out;
}

function makeTensorMap(
  buffer: ArrayBuffer,
  manifest: WeightsManifest,
): Map<string, LoadedTensor> {
  if (manifest.dtype !== "float32") {
    throw new WeightLoadError(`Unsupported manifest dtype: ${manifest.dtype}`);
  }
  if (manifest.endianness && manifest.endianness !== "little") {
    throw new WeightLoadError(`Unsupported manifest endianness: ${manifest.endianness}`);
  }
  if (buffer.byteLength !== manifest.byteLength) {
    throw new WeightLoadError(
      `weights buffer byteLength ${buffer.byteLength} != manifest ${manifest.byteLength}`,
    );
  }
  const map = new Map<string, LoadedTensor>();
  for (const entry of manifest.tensors) {
    if (map.has(entry.name)) {
      throw new WeightLoadError(`Duplicate tensor in manifest: ${entry.name}`);
    }
    map.set(entry.name, {
      data: decodeTensor(buffer, entry),
      shape: entry.shape,
    });
  }
  if (map.size !== manifest.num_tensors) {
    throw new WeightLoadError(
      `manifest num_tensors ${manifest.num_tensors} != decoded ${map.size}`,
    );
  }
  return map;
}

function requireShape(
  map: Map<string, LoadedTensor>,
  name: string,
  expected: number[],
): Float32Array {
  const t = map.get(name);
  if (!t) {
    throw new WeightLoadError(`Missing tensor in manifest: ${name}`);
  }
  if (t.shape.length !== expected.length || t.shape.some((v, i) => v !== expected[i])) {
    throw new WeightLoadError(
      `Tensor ${name} shape [${t.shape.join(",")}] != expected [${expected.join(",")}]`,
    );
  }
  return t.data;
}

export function loadWeightsFromBuffer(
  buffer: ArrayBuffer,
  manifest: WeightsManifest,
  config: ModelConfig,
): ModelWeights {
  const map = makeTensorMap(buffer, manifest);
  const { vocab_size: V, d_model: D, n_layers: L, d_ff: Dff, max_seq_len: Tmax } = config;

  const tokenEmbed = requireShape(map, "token_embed.weight", [V, D]);
  const posEmbed = requireShape(map, "pos_embed.weight", [Tmax, D]);

  const layers: LayerWeights[] = [];
  for (let l = 0; l < L; l++) {
    const p = `attns.${l}`;
    layers.push({
      wqW: requireShape(map, `${p}.W_Q.weight`, [D, D]),
      wqB: requireShape(map, `${p}.W_Q.bias`, [D]),
      wkW: requireShape(map, `${p}.W_K.weight`, [D, D]),
      wkB: requireShape(map, `${p}.W_K.bias`, [D]),
      wvW: requireShape(map, `${p}.W_V.weight`, [D, D]),
      wvB: requireShape(map, `${p}.W_V.bias`, [D]),
      woW: requireShape(map, `${p}.W_O.weight`, [D, D]),
      woB: requireShape(map, `${p}.W_O.bias`, [D]),
      lnAttnW: requireShape(map, `lns_attn.${l}.weight`, [D]),
      lnAttnB: requireShape(map, `lns_attn.${l}.bias`, [D]),
      lnFfW: requireShape(map, `lns_ff.${l}.weight`, [D]),
      lnFfB: requireShape(map, `lns_ff.${l}.bias`, [D]),
      ff1W: requireShape(map, `ff.${l}.0.weight`, [Dff, D]),
      ff1B: requireShape(map, `ff.${l}.0.bias`, [Dff]),
      ff2W: requireShape(map, `ff.${l}.2.weight`, [D, Dff]),
      ff2B: requireShape(map, `ff.${l}.2.bias`, [D]),
    });
  }

  const weights: ModelWeights = {
    tokenEmbed,
    posEmbed,
    layers,
    lnFinalW: requireShape(map, "ln_final.weight", [D]),
    lnFinalB: requireShape(map, "ln_final.bias", [D]),
    lmHeadW: requireShape(map, "lm_head.weight", [V, D]),
    lmHeadB: requireShape(map, "lm_head.bias", [V]),
  };

  // Verify every manifest tensor was consumed by the expected model layout.
  const expectedCount = 2 + L * 16 + 4; // embeds + 16/layer + ln_final(2) + lm_head(2)
  if (map.size !== expectedCount) {
    throw new WeightLoadError(
      `Manifest has ${map.size} tensors, expected ${expectedCount} for a ${L}-layer model`,
    );
  }
  return weights;
}

// --------------------------------------------------------------------------- //
// Head label helpers                                                          //
// --------------------------------------------------------------------------- //
export function parseHeadLabel(label: HeadLabel | HeadRef): HeadRef {
  if (typeof label !== "string") {
    return { layer: label.layer, head: label.head };
  }
  const m = /^L(\d+)H(\d+)$/.exec(label.trim());
  if (!m) {
    throw new Error(`Invalid head label "${label}", expected e.g. "L1H3"`);
  }
  return { layer: Number(m[1]), head: Number(m[2]) };
}

export function formatHeadLabel(ref: HeadRef): HeadLabel {
  return `L${ref.layer}H${ref.head}`;
}

export function normalizeHeads(
  heads: Array<HeadLabel | HeadRef>,
  config: ModelConfig,
): HeadRef[] {
  const seen = new Set<string>();
  const out: HeadRef[] = [];
  for (const h of heads) {
    const ref = parseHeadLabel(h);
    if (
      !Number.isInteger(ref.layer) ||
      !Number.isInteger(ref.head) ||
      ref.layer < 0 ||
      ref.layer >= config.n_layers ||
      ref.head < 0 ||
      ref.head >= config.n_heads
    ) {
      throw new Error(`Head out of range: ${JSON.stringify(ref)}`);
    }
    const key = `${ref.layer}:${ref.head}`;
    if (!seen.has(key)) {
      seen.add(key);
      out.push(ref);
    }
  }
  return out;
}
