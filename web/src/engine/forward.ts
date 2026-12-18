/**
 * Pure TypeScript deterministic forward pass + causal interventions.
 *
 * Mirrors src/model.py operation-for-operation with explicit FP32 semantics:
 *   x = token_embed[idx] + pos_embed[pos]
 *   for each layer:
 *     h = LayerNorm(x, eps=1e-5)
 *     q,k,v = W_Q/W_K/W_V(h)  (per-head split -> [H, T, Dh])
 *     scores = (q @ k^T) * Dh^-0.5, causal mask, softmax
 *     z_h = attn_h @ v_h  (per-head pre-W_O tensor, [T, Dh])
 *       - zero ablation: z_h = 0 for ALL positions (W_O bias preserved)
 *       - activation patching: z_h[patch.pos] = clean z_h[patch.pos]
 *     x = x + W_O(cat(z_h))  (b_O kept)
 *     x = x + W_2(GELU_tanh(W_1(LayerNorm(x))))
 *   logits = lm_head(LN_final(x)), probs = softmax(logits)
 *
 * All intermediate tensors are Float32Array; reductions accumulate in JS
 * double precision and round to float32 at store boundaries, which stays
 * within the max |Δlogit| < 1e-5 target against PyTorch CPU FP32.
 */

import type {
  ActivationPatchingResult,
  ForwardOptions,
  ForwardResult,
  HeadLabel,
  HeadRef,
  ModelConfig,
  ModelWeights,
  PatchSpec,
} from "./types";
import { normalizeHeads, parseHeadLabel } from "./weights";

const fround = Math.fround;

const SQRT_2_OVER_PI = 0.7978845608028654;
const GELU_COEF = 0.044715;
// PyTorch Gelu.h casts double constants to opmath_t (float) before multiplying.
const GELU_BETA_F = fround(SQRT_2_OVER_PI);
const GELU_KAPPA_F = fround(GELU_COEF);
// Sleef_tanhf8_u10 saturates to +/-1 for |x| > 8.664339742f (see sleefsimdsp.c xtanhf).
const TANH_SAT = fround(8.664339742);

// ---- SLEEF expf (Sleef_expf8_u10) exact FP32 port ---------------------- //
// Constants from sleef/src/common/misc.h; PyTorch CPU AVX2 Vectorized<float>::exp()
// calls Sleef_expf8_u10. Emulating its polynomial/FMA steps makes softmax
// bit-identical to PyTorch on almost all inputs (Math.exp + fround can be 1 ulp off).
const SLEEF_R_LN2F = fround(1.442695040888963407359924681001892137426645954152985934135449406931);
const SLEEF_L2UF = fround(0.693145751953125);
const SLEEF_L2LF = fround(1.428606765330187045e-6);

function rintEven(x: number): number {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff > 0.5) return f + 1;
  if (diff < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

function sleefExpf(d: number): number {
  if (d !== d) return d;
  if (d > 100) return Infinity;
  if (d < -104) return 0;
  const q = rintEven(fround(d * SLEEF_R_LN2F));
  let s = fround(q * -SLEEF_L2UF + d);
  s = fround(q * -SLEEF_L2LF + s);
  let u = fround(0.000198527617612853646278381);
  u = fround(u * s + fround(0.00139304355252534151077271));
  u = fround(u * s + fround(0.00833336077630519866943359));
  u = fround(u * s + fround(0.0416664853692054748535156));
  u = fround(u * s + fround(0.166666671633720397949219));
  u = fround(u * s + fround(0.5));
  const s2 = fround(s * s);
  u = fround(1.0 + fround(s2 * u + s));
  const q1 = Math.floor(q / 2);
  const q2 = q - q1;
  u = fround(fround(u * 2 ** q1) * 2 ** q2);
  return u;
}

function linear(
  x: Float32Array,
  w: Float32Array,
  b: Float32Array,
  T: number,
  inDim: number,
  outDim: number,
  out: Float32Array,
): void {
  // PyTorch CPU single-thread MKL sgemm dispatch for these tiny shapes:
  //   * main rows (t < T - tail): per-output sequential FP32 FMA chain
  //     acc = fround(acc + x*w), then bias rounded once.
  //   * tail rows (T % 6 in {1,2,3}, last r rows): a two-lane interleaved
  //     kernel with separate product rounding: acc[k] = fround(acc[k] +
  //     fround(x*w)) for k = i & 1, then fround(a0 + a1) + bias.
  // Both paths were verified bit-exact against torch F.linear on CPU.
  const rem = T % 6;
  const tailRows = rem >= 1 && rem <= 3 ? rem : 0;
  const mainRows = T - tailRows;

  for (let t = 0; t < mainRows; t++) {
    const xOff = t * inDim;
    const yOff = t * outDim;
    for (let o = 0; o < outDim; o++) {
      const wOff = o * inDim;
      let sum = 0;
      for (let i = 0; i < inDim; i++) {
        sum = fround(sum + x[xOff + i] * w[wOff + i]);
      }
      out[yOff + o] = fround(sum + b[o]);
    }
  }

  for (let t = mainRows; t < T; t++) {
    const xOff = t * inDim;
    const yOff = t * outDim;
    for (let o = 0; o < outDim; o++) {
      const wOff = o * inDim;
      let a0 = 0;
      let a1 = 0;
      for (let i = 0; i < inDim; i++) {
        const prod = fround(x[xOff + i] * w[wOff + i]);
        if (i & 1) {
          a1 = fround(a1 + prod);
        } else {
          a0 = fround(a0 + prod);
        }
      }
      out[yOff + o] = fround(fround(a0 + a1) + b[o]);
    }
  }
}

// Precomputed c_vecs[j] = float32(1 / (j + 1)) for PyTorch's vectorized
// Welford update (moments_utils.h kChunkSize = 16).
const WELFORD_C = new Float32Array(16);
for (let j = 0; j < 16; j++) {
  WELFORD_C[j] = fround(1 / (j + 1));
}

function layerNorm(
  x: Float32Array,
  weight: Float32Array,
  bias: Float32Array,
  T: number,
  D: number,
  eps: number,
  out: Float32Array,
): void {
  // Exact port of PyTorch CPU AVX2 (Vectorized<float>::size() = 8)
  // RowwiseMomentsImpl + AddMoments + LayerNormSecondPass for N = 64:
  //   * n = D / 8 vectors, m = 1 chunk (n <= kChunkSize=16)
  //   * per-lane vectorized Welford with precomputed 1/(j+1) and FMA
  //   * lanes combined sequentially with Chan's AddMoments formula
  //   * Y = (X + (-mean)) * rstd * gamma + beta in separate FP32 steps
  // With this port our TS mean/rstd match torch.native_layer_norm bit-exactly
  // on CPU FP32, which is what keeps max |Δlogit| well under 1e-5.
  const V = 8;
  if (D % V !== 0 || D / V > 16) {
    throw new Error(`layerNorm kernel port expects D % 8 == 0 and D <= 128, got ${D}`);
  }
  const nVec = D / V;
  for (let t = 0; t < T; t++) {
    const off = t * D;
    const m1v = new Float32Array(V);
    const m2v = new Float32Array(V);

    for (let j = 0; j < nVec; j++) {
      const cj = WELFORD_C[j];
      const base = off + j * V;
      for (let k = 0; k < V; k++) {
        const xv = x[base + k];
        const delta = fround(xv - m1v[k]);
        m1v[k] = fround(cj * delta + m1v[k]); // fmadd(c, delta, m1)
        const tmp2 = fround(xv - m1v[k]);
        m2v[k] = fround(delta * tmp2 + m2v[k]); // fmadd(delta, tmp2, m2)
      }
    }

    // AddMoments over the 8 lanes, sequential (i = 0..7), m0_add = 8.
    let m0 = 0;
    let m1 = 0;
    let m2 = 0;
    for (let k = 0; k < V; k++) {
      const m0Add = 8;
      const count = m0 + m0Add;
      const c = fround(fround(m0Add) / fround(count));
      const delta = fround(m1v[k] - m1);
      m1 = fround(m1 + fround(c * delta));
      const dd = fround(delta * delta);
      const term = fround(fround(fround(dd * c)) * fround(m0));
      m2 = fround(m2 + fround(m2v[k] + term));
      m0 = count;
    }

    const variance = fround(m2 / D);
    const sqrtVarEps = fround(Math.sqrt(fround(variance + eps)));
    const rstd = fround(1 / sqrtVarEps);
    const meanBias = -m1;

    for (let i = 0; i < D; i++) {
      const t1 = fround(x[off + i] + meanBias);
      const t2 = fround(t1 * rstd);
      const t3 = fround(t2 * weight[i]);
      out[off + i] = fround(t3 + bias[i]);
    }
  }
}

/**
 * PyTorch CPU last-dim softmax for float32 on MSVC AVX2:
 *   max over row; e = exp(x - max) (upper-triangle/masked entries -> 0);
 *   vec::reduce_all sum = lane-wise accumulation over 8-wide vectors, then
 *   left-to-right lane sum (MSVC slow vec_reduce_all path); inv = 1/sum;
 *   y = e * inv.
 * `visibleLen` masks entries >= visibleLen (causal attention) to -inf.
 */
function softmaxRowInPlace(
  arr: Float32Array,
  off: number,
  len: number,
  visibleLen: number = len,
): void {
  let max = -Infinity;
  for (let i = 0; i < visibleLen; i++) {
    const v = arr[off + i];
    if (v > max) max = v;
  }
  for (let i = 0; i < len; i++) {
    if (i < visibleLen) {
      const e = sleefExpf(fround(arr[off + i] - max));
      arr[off + i] = e;
    } else {
      arr[off + i] = 0;
    }
  }
  // Vec::size() == 8 lane-wise accumulation + tail merge + lane sum (left->right).
  const lanes = new Float32Array(8);
  let d = 0;
  if (len >= 8) {
    for (let k = 0; k < 8; k++) lanes[k] = arr[off + k];
    d = 8;
    const fullEnd = len - (len % 8);
    for (; d < fullEnd; d += 8) {
      for (let k = 0; k < 8; k++) {
        lanes[k] = fround(lanes[k] + arr[off + d + k]);
      }
    }
    const rem = len - d;
    if (rem > 0) {
      for (let k = 0; k < rem; k++) {
        lanes[k] = fround(lanes[k] + arr[off + d + k]);
      }
    }
    let sum = lanes[0];
    for (let k = 1; k < 8; k++) sum = fround(sum + lanes[k]);
    const inv = fround(1 / sum);
    for (let i = 0; i < len; i++) {
      arr[off + i] = fround(arr[off + i] * inv);
    }
  } else {
    let sum = 0;
    for (let i = 0; i < len; i++) sum = fround(sum + arr[off + i]);
    const inv = fround(1 / sum);
    for (let i = 0; i < len; i++) arr[off + i] = fround(arr[off + i] * inv);
  }
}

function geluTanh(x: number): number {
  // Matches PyTorch Gelu.h scalar/vectorized GELU(approximate="tanh") order:
  //   x_cube = x*x*x; inner = beta_f * (x + kappa_f*x_cube);
  //   out = 0.5 * x * (1 + tanh(inner)), all float32 steps.
  const x3 = fround(fround(x * x) * x);
  const inner = fround(GELU_BETA_F * fround(x + fround(GELU_KAPPA_F * x3)));
  const t =
    inner > TANH_SAT ? 1 : inner < -TANH_SAT ? -1 : fround(Math.tanh(inner));
  return fround(fround(0.5 * x) * fround(1 + t));
}

export function forward(
  weights: ModelWeights,
  config: ModelConfig,
  tokens: readonly number[],
  options: ForwardOptions = {},
): ForwardResult {
  const {
    vocab_size: V,
    d_model: D,
    n_layers: L,
    n_heads: H,
    head_dim: Dh,
    d_ff: Dff,
    max_seq_len: Tmax,
    ln_eps: eps,
  } = config;
  const T = tokens.length;
  if (T < 1 || T > Tmax) {
    throw new Error(`Sequence length ${T} out of supported range 1..${Tmax}`);
  }
  if (Dh * H !== D) {
    throw new Error(`Invalid model config: head_dim(${Dh}) * n_heads(${H}) != d_model(${D})`);
  }

  // ---- Intervention maps ----
  const zeroKeys = new Set<number>();
  if (options.zeroHeads) {
    for (const ref of options.zeroHeads) {
      zeroKeys.add(ref.layer * H + ref.head);
    }
  }
  // Optional continuous head gain (z_h scale before W_O). Entries with scale
  // === 1 (after float32 rounding) are skipped so the default path stays
  // bit-identical and untouched.
  const headScales = new Map<number, number>();
  if (options.headScales) {
    for (const [label, rawScale] of Object.entries(options.headScales)) {
      if (rawScale === undefined) continue;
      if (typeof rawScale !== "number" || !Number.isFinite(rawScale)) {
        throw new Error(`Invalid headScale for ${label}: ${String(rawScale)}`);
      }
      if (rawScale === 1) continue;
      const ref = parseHeadLabel(label);
      if (
        !Number.isInteger(ref.layer) ||
        !Number.isInteger(ref.head) ||
        ref.layer < 0 ||
        ref.layer >= L ||
        ref.head < 0 ||
        ref.head >= H
      ) {
        throw new Error(`headScales head out of range: ${label}`);
      }
      const scaleF = fround(rawScale);
      if (scaleF === 1) continue;
      headScales.set(ref.layer * H + ref.head, scaleF);
    }
  }
  const patch: PatchSpec | undefined = options.patch;
  if (patch) {
    if (patch.pos < 0 || patch.pos >= T) {
      throw new Error(`patch.pos ${patch.pos} out of range for T=${T}`);
    }
    for (const ref of patch.heads) {
      const src = patch.sourceHeads[ref.layer]?.[ref.head];
      if (!src || src.length !== T * Dh) {
        throw new Error(
          `patch source z_h missing or wrong shape for L${ref.layer}H${ref.head}`,
        );
      }
    }
  }

  // ---- Input embedding: token + learned positional ----
  const x = new Float32Array(T * D);
  for (let t = 0; t < T; t++) {
    const tok = tokens[t];
    if (!Number.isInteger(tok) || tok < 0 || tok >= V) {
      throw new Error(`Token ${tok} at position ${t} out of vocab range 0..${V - 1}`);
    }
    const tokOff = tok * D;
    const posOff = t * D;
    const xOff = t * D;
    for (let i = 0; i < D; i++) {
      x[xOff + i] = weights.tokenEmbed[tokOff + i] + weights.posEmbed[posOff + i];
    }
  }

  const attention: Float32Array[][] = [];
  const headsCache: Float32Array[][] = [];
  const scale = fround(1 / Math.sqrt(Dh));
  const causalT = T * T;
  // Same MKL sgemm row dispatch as linear(): main rows use sequential FP32
  // FMA; if T % 6 in {1,2,3}, the last r rows use the two-lane interleaved
  // kernel with separately-rounded products.
  const rem = T % 6;
  const tailRows = rem >= 1 && rem <= 3 ? rem : 0;
  const mainRows = T - tailRows;
  const hOut = new Float32Array(T * D);
  let xNorm = new Float32Array(T * D);
  let q = new Float32Array(T * D);
  let k = new Float32Array(T * D);
  let v = new Float32Array(T * D);
  let tmpOut = new Float32Array(T * D);
  let ffHidden = new Float32Array(T * Dff);
  let ffOut = new Float32Array(T * D);

  for (let layer = 0; layer < L; layer++) {
    const lw = weights.layers[layer];

    // ---- Pre-LN attention ----
    layerNorm(x, lw.lnAttnW, lw.lnAttnB, T, D, eps, xNorm);
    linear(xNorm, lw.wqW, lw.wqB, T, D, D, q);
    linear(xNorm, lw.wkW, lw.wkB, T, D, D, k);
    linear(xNorm, lw.wvW, lw.wvB, T, D, D, v);

    const layerAttn: Float32Array[] = [];
    const layerHeads: Float32Array[] = [];

    for (let h = 0; h < H; h++) {
      const headKey = layer * H + h;
      const a = new Float32Array(causalT);
      const hOff = h * Dh;

      for (let t = 0; t < T; t++) {
        const rowOff = t * T;
        const qOff = t * D + hOff;
        const isTailRow = t >= mainRows;
        // Causal scores: only keys s <= t are visible.
        for (let s = 0; s <= t; s++) {
          const kOff = s * D + hOff;
          if (!isTailRow) {
            let dot = 0;
            for (let d = 0; d < Dh; d++) {
              dot = fround(dot + q[qOff + d] * k[kOff + d]);
            }
            a[rowOff + s] = fround(dot * scale);
          } else {
            let a0 = 0;
            let a1 = 0;
            for (let d = 0; d < Dh; d++) {
              const prod = fround(q[qOff + d] * k[kOff + d]);
              if (d & 1) a1 = fround(a1 + prod);
              else a0 = fround(a0 + prod);
            }
            a[rowOff + s] = fround(fround(a0 + a1) * scale);
          }
        }
        softmaxRowInPlace(a, rowOff, T, t + 1);
      }

      // z_h = attn @ v, shape [T, Dh] with the same MKL row dispatch.
      const z = new Float32Array(T * Dh);
      for (let t = 0; t < T; t++) {
        const rowOff = t * T;
        const zOff = t * Dh;
        const isTailRow = t >= mainRows;
        if (!isTailRow) {
          for (let d = 0; d < Dh; d++) {
            let sum = 0;
            for (let s = 0; s < T; s++) {
              sum = fround(sum + a[rowOff + s] * v[s * D + hOff + d]);
            }
            z[zOff + d] = sum;
          }
        } else {
          for (let d = 0; d < Dh; d++) {
            let a0 = 0;
            let a1 = 0;
            for (let s = 0; s < T; s++) {
              const prod = fround(a[rowOff + s] * v[s * D + hOff + d]);
              if (s & 1) a1 = fround(a1 + prod);
              else a0 = fround(a0 + prod);
            }
            z[zOff + d] = fround(a0 + a1);
          }
        }
      }

      // ② Zero ablation: zero z_h at ALL positions (before W_O, b_O untouched).
      if (zeroKeys.has(headKey)) {
        z.fill(0);
      }
      // ④ Activation patching: replace z_h at patch.pos with clean cache.
      if (patch) {
        for (const ref of patch.heads) {
          if (ref.layer === layer && ref.head === h) {
            const src = patch.sourceHeads[layer][h];
            const dstOff = patch.pos * Dh;
            const srcOff = patch.pos * Dh;
            for (let d = 0; d < Dh; d++) {
              z[dstOff + d] = src[srcOff + d];
            }
          }
        }
      }
      // ⑤ Continuous head gain: z_h <- fround(z_h * fround(scale)) pre-W_O.
      // Only heads with scale !== 1 enter the map; all-1 calls skip this branch.
      const headScale = headScales.get(headKey);
      if (headScale !== undefined) {
        for (let i = 0; i < z.length; i++) {
          z[i] = fround(z[i] * headScale);
        }
      }

      layerAttn.push(a);
      layerHeads.push(z);

      // Write z_h into concat buffer [T, H*Dh] = torch.cat(heads, dim=-1)
      for (let t = 0; t < T; t++) {
        const zOff = t * Dh;
        const outOff = t * D + hOff;
        for (let d = 0; d < Dh; d++) {
          hOut[outOff + d] = z[zOff + d];
        }
      }
    }

    attention.push(layerAttn);
    headsCache.push(layerHeads);

    // ---- W_O + residual ----
    linear(hOut, lw.woW, lw.woB, T, D, D, tmpOut);
    for (let i = 0; i < T * D; i++) {
      x[i] = x[i] + tmpOut[i];
    }

    // ---- Pre-LN FFN: Linear -> GELU(tanh) -> Linear + residual ----
    layerNorm(x, lw.lnFfW, lw.lnFfB, T, D, eps, xNorm);
    linear(xNorm, lw.ff1W, lw.ff1B, T, D, Dff, ffHidden);
    for (let i = 0; i < T * Dff; i++) {
      ffHidden[i] = geluTanh(ffHidden[i]);
    }
    linear(ffHidden, lw.ff2W, lw.ff2B, T, Dff, D, ffOut);
    for (let i = 0; i < T * D; i++) {
      x[i] = x[i] + ffOut[i];
    }
  }

  // ---- Final LN + lm_head ----
  const xFinalNorm = new Float32Array(T * D);
  layerNorm(x, weights.lnFinalW, weights.lnFinalB, T, D, eps, xFinalNorm);
  const logits = new Float32Array(T * V);
  linear(xFinalNorm, weights.lmHeadW, weights.lmHeadB, T, D, V, logits);

  // ---- Softmax probabilities ----
  const probs = new Float32Array(T * V);
  probs.set(logits);
  for (let t = 0; t < T; t++) {
    softmaxRowInPlace(probs, t * V, V);
  }

  return { seqLen: T, logits, probs, attention, heads: headsCache };
}

// --------------------------------------------------------------------------- //
// High-level engine API                                                       //
// --------------------------------------------------------------------------- //
export class NeuroScalpelEngine {
  readonly weights: ModelWeights;
  readonly config: ModelConfig;

  constructor(weights: ModelWeights, config: ModelConfig) {
    this.weights = weights;
    this.config = config;
  }

  /** ① Baseline forward (also extracts all heads' attention weights + z_h cache). */
  forward(tokens: readonly number[], options: ForwardOptions = {}): ForwardResult {
    return forward(this.weights, this.config, tokens, options);
  }

  /** ② Zero ablation for an arbitrary combination of heads (z_h pre-W_O zeroed, b_O kept). */
  zeroAblation(tokens: readonly number[], heads: Array<HeadLabel | HeadRef>): ForwardResult {
    const zeroHeads = normalizeHeads(heads, this.config);
    return this.forward(tokens, { zeroHeads });
  }

  /** ③ Corrupted input forward (explicit API; same math as baseline on corrupted tokens). */
  forwardCorrupted(tokensCorrupted: readonly number[]): ForwardResult {
    return this.forward(tokensCorrupted);
  }

  /**
   * ④ Independent Clean -> Corrupted multi-head activation patching at predPos.
   * Injects clean cached z_h[layer][head][predPos, :] into the corrupted run.
   */
  activationPatching(
    cleanTokens: readonly number[],
    corruptedTokens: readonly number[],
    predPos: number,
    heads: Array<HeadLabel | HeadRef>,
  ): ActivationPatchingResult {
    const patchHeads = normalizeHeads(heads, this.config);
    if (corruptedTokens.length !== cleanTokens.length) {
      throw new Error(
        `clean length ${cleanTokens.length} != corrupted length ${corruptedTokens.length}`,
      );
    }
    if (predPos < 0 || predPos >= corruptedTokens.length) {
      throw new Error(`predPos ${predPos} out of range for T=${corruptedTokens.length}`);
    }
    const clean = this.forward(cleanTokens);
    const corrupted = this.forward(corruptedTokens);
    const patched = this.forward(corruptedTokens, {
      patch: {
        pos: predPos,
        heads: patchHeads,
        sourceHeads: clean.heads,
      },
    });
    return { clean, corrupted, patched, predPos, patchHeads };
  }
}
