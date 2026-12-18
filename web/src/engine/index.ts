/**
 * Public entry point for the NeuroScalpel pure-TS inference & intervention kernel.
 */

export * from "./types";
export * from "./weights";
export * from "./forward";

import type { ModelConfig, ModelWeights } from "./types";
import { NeuroScalpelEngine } from "./forward";

export function createEngine(weights: ModelWeights, config: ModelConfig): NeuroScalpelEngine {
  return new NeuroScalpelEngine(weights, config);
}

/** Argmax over one row of a Float32Array. */
export function argmaxRow(arr: Float32Array, row: number, width: number): number {
  const off = row * width;
  let best = 0;
  let bestVal = arr[off];
  for (let i = 1; i < width; i++) {
    const v = arr[off + i];
    if (v > bestVal) {
      bestVal = v;
      best = i;
    }
  }
  return best;
}

/** Probability at [row, col] in a row-major [T, width] Float32Array. */
export function atRow(arr: Float32Array, row: number, col: number, width: number): number {
  return arr[row * width + col];
}
