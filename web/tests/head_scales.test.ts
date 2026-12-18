import path from "node:path";
import { describe, expect, it } from "vitest";

import type { ForwardResult, HeadRef } from "../src/engine";
import { parseHeadLabel } from "../src/engine";
import { ASSETS_DIR, loadEngineAssets, readJsonFile } from "./helpers";
import type { CasesFile } from "../src/lib/scene";

function expectFloatEqual(a: Float32Array, b: Float32Array, strictBits: boolean): void {
  expect(a.length).toBe(b.length);
  for (let i = 0; i < a.length; i++) {
    const same = strictBits ? Object.is(a[i], b[i]) : a[i] === b[i];
    if (!same) {
      throw new Error(`value mismatch at ${i}: ${a[i]} vs ${b[i]}`);
    }
  }
}

function expectForwardBitIdentical(a: ForwardResult, b: ForwardResult, strictBits = true): void {
  expectFloatEqual(a.logits, b.logits, strictBits);
  expectFloatEqual(a.probs, b.probs, strictBits);
  expect(a.attention.length).toBe(b.attention.length);
  for (let l = 0; l < a.attention.length; l++) {
    for (let h = 0; h < a.attention[l].length; h++) {
      expectFloatEqual(a.attention[l][h], b.attention[l][h], strictBits);
      expectFloatEqual(a.heads[l][h], b.heads[l][h], strictBits);
    }
  }
}

describe("A1 headScales extension (pre-W_O z_h gain)", () => {
  const assets = loadEngineAssets();
  const engine = assets.engine;
  const V = engine.config.vocab_size;
  const casesFile = readJsonFile<CasesFile>(path.join(ASSETS_DIR, "cases.json"));
  const mainCase = casesFile.cases.find((c) => c.case_id === "dev_086_2")!;
  const controlCase = casesFile.cases.find((c) => c.case_id === "control_start19_len28")!;

  it("keeps the default path bit-identical when headScales is omitted, empty or all 1.0", () => {
    for (const tokens of [mainCase.tokens_clean, controlCase.tokens_clean]) {
      const base = engine.forward(tokens);
      expectForwardBitIdentical(base, engine.forward(tokens, {}));
      expectForwardBitIdentical(base, engine.forward(tokens, { headScales: {} }));
      expectForwardBitIdentical(
        base,
        engine.forward(tokens, {
          headScales: {
            L0H0: 1,
            L0H1: 1,
            L0H2: 1,
            L0H3: 1,
            L1H0: 1,
            L1H1: 1,
            L1H2: 1,
            L1H3: 1,
          },
        }),
      );
    }
  });

  it("treats scale = 0 as bit-identical to zero ablation (zeroHeads)", () => {
    const tokens = mainCase.tokens_clean;
    const singles: Array<[string, HeadRef[]]> = [
      ["L1H3", [{ layer: 1, head: 3 }]],
      ["L0H0", [{ layer: 0, head: 0 }]],
      [
        "L1H0+L1H3",
        [
          { layer: 1, head: 0 },
          { layer: 1, head: 3 },
        ],
      ],
    ];
    for (const [label, refs] of singles) {
      const zeroed = engine.forward(tokens, { zeroHeads: refs });
      const headScales: Record<string, number> = {};
      for (const lbl of label.split("+")) headScales[lbl] = 0;
      const scaled = engine.forward(tokens, { headScales });
      // scale = 0 via fround(z * 0) can yield IEEE -0 where fill(0) yields +0;
      // numerically identical downstream (strict bits not required here).
      expectForwardBitIdentical(zeroed, scaled, false);
    }
  });

  it("matches independent PyTorch CPU FP32 reference for 0.5 / 2.0 / -1.0 / 2.5 gains", () => {
    const refs: Array<{
      c: typeof mainCase;
      scales: Record<string, number>;
      top1: number;
      top1Prob: number;
      targetProb: number;
    }> = [
      {
        c: mainCase,
        scales: { L1H3: 0, L1H0: 2.5 },
        top1: 4,
        top1Prob: 0.9042043685913086,
        targetProb: 0.9042043685913086,
      },
      {
        c: mainCase,
        scales: { L1H3: -1.0 },
        top1: 17,
        top1Prob: 0.4015108048915863,
        targetProb: 0.0005002220277674496,
      },
      {
        c: mainCase,
        scales: { L0H0: 0.5, L1H1: 2.0 },
        top1: 4,
        top1Prob: 0.995699405670166,
        targetProb: 0.995699405670166,
      },
      {
        c: controlCase,
        scales: { L1H3: 0, L1H0: 2.5 },
        top1: 5,
        top1Prob: 0.9993249177932739,
        targetProb: 0.9993249177932739,
      },
      {
        c: controlCase,
        scales: { L1H3: -1.0 },
        top1: 5,
        top1Prob: 0.9628024697303772,
        targetProb: 0.9628024697303772,
      },
      {
        c: controlCase,
        scales: { L0H0: 0.5, L1H1: 2.0 },
        top1: 1,
        top1Prob: 0.2660696506500244,
        targetProb: 0.014714985154569149,
      },
    ];
    for (const ref of refs) {
      const res = engine.forward(ref.c.tokens_clean, { headScales: ref.scales });
      const row = ref.c.pred_pos * V;
      let best = 0;
      for (let t = 1; t < V; t++) {
        if (res.probs[row + t] > res.probs[row + best]) best = t;
      }
      expect(best).toBe(ref.top1);
      expect(Math.abs(res.probs[row + best] - ref.top1Prob)).toBeLessThan(1e-4);
      expect(Math.abs(res.probs[row + ref.c.target_tok] - ref.targetProb)).toBeLessThan(1e-4);
    }
  });

  it("rejects invalid scale values and out-of-range head labels", () => {
    expect(() =>
      engine.forward(mainCase.tokens_clean, { headScales: { L9H0: 2 } }),
    ).toThrow();
    expect(() =>
      engine.forward(mainCase.tokens_clean, { headScales: { L1H3: Number.NaN } }),
    ).toThrow();
    expect(parseHeadLabel("L0H0")).toEqual({ layer: 0, head: 0 });
  });
});
