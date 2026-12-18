/**
 * Session 6 acceptance checks for the dual-specimen frontend numbers.
 * All expectations are re-derived from the frozen weights via the pure-TS
 * engine; no UI code is imported here.
 */

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

import { NeuroScalpelEngine, argmaxRow, loadWeightsFromBuffer, modelConfigFromMeta, parseHeadLabel } from "../src/engine";
import type { HeadRef, WeightsManifest } from "../src/engine";
import type { ClockMeta, ClockSplitsFile } from "../src/engine/clockAssets";
import {
  buildSplitIndex,
  clockTarget,
  computeClockMatrix,
  evalClock,
  formatClockPct,
  practiceLabel,
} from "../src/lib/clock";
import { formatPct, summarize } from "../src/lib/analysis";
import { ASSETS_DIR, loadEngineAssets, readJsonFile } from "./helpers";

const V = 32;

function loadClockEngine(side: "early" | "late"): {
  engine: NeuroScalpelEngine;
  meta: ClockMeta;
  splits: ClockSplitsFile;
} {
  const dir = path.join(ASSETS_DIR, "clock_math");
  const meta = readJsonFile<ClockMeta>(path.join(dir, "model_meta.json"));
  const splits = readJsonFile<ClockSplitsFile>(path.join(dir, "splits.json"));
  const manifest = readJsonFile<WeightsManifest>(
    path.join(dir, side === "early" ? "early_manifest.json" : "late_manifest.json"),
  );
  const file = side === "early" ? "early_step5000.bin" : "late_step30000.bin";
  const buf = fs.readFileSync(path.join(dir, file));
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const cfg = modelConfigFromMeta(meta);
  return {
    engine: new NeuroScalpelEngine(loadWeightsFromBuffer(ab, manifest, cfg), cfg),
    meta,
    splits,
  };
}

describe("Session 6 acceptance — 30s intro & memory challenge", () => {
  const assets = loadEngineAssets();
  const engine = assets.engine;
  const casesFile = readJsonFile<{ cases: Array<Record<string, any>> }>(
    path.join(ASSETS_DIR, "cases.json"),
  );
  const probes = readJsonFile<any>(path.join(ASSETS_DIR, "eval_probes.json"));
  const meta = readJsonFile<any>(path.join(ASSETS_DIR, "model_meta.json"));
  const rule: number[] = meta.data.meta.markov_rule;
  const main = casesFile.cases.find((c) => c.case_id === "dev_086_2")!;
  const ctrl = casesFile.cases.find((c) => c.case_id === "control_start19_len28")!;

  it("intro: corrupted input picks apple 91.57%, H3 patch top1 penguin 38.27%, H0+H3 reverses to bell 99.85%", () => {
    const clean = engine.forward(main.tokens_clean);
    const corr = engine.forward(main.tokens_corrupted);
    const corrSum = summarize(corr, main.pred_pos, main.target_tok, V);
    expect(corrSum.top1Token).toBe(12);
    expect(formatPct(corrSum.top1Prob)).toBe("91.57%");

    const patch = (heads: HeadRef[]) =>
      engine.forward(main.tokens_corrupted, {
        patch: { pos: main.pred_pos, heads, sourceHeads: clean.heads },
      });
    const h0 = summarize(patch([parseHeadLabel("L1H0")]), main.pred_pos, main.target_tok, V);
    const h3 = summarize(patch([parseHeadLabel("L1H3")]), main.pred_pos, main.target_tok, V);
    const both = summarize(
      patch([parseHeadLabel("L1H0"), parseHeadLabel("L1H3")]),
      main.pred_pos,
      main.target_tok,
      V,
    );
    // If the player tries H0 first, show the real result honestly.
    expect(h0.top1Token).toBe(12);
    expect(formatPct(h0.top1Prob)).toBe("49.64%");
    expect(formatPct(h0.targetProb)).toBe("9.98%");
    // Single H3: penguin is Top-1; original bell target drops to rank 5 (7.45%).
    expect(h3.top1Token).toBe(24);
    expect(h3.top5[0].token).toBe(24);
    expect(h3.targetRank).toBe(5);
    expect(formatPct(h3.top1Prob)).toBe("38.27%");
    expect(formatPct(h3.targetProb)).toBe("7.45%");
    // H0 + H3 reverses back to bell.
    expect(both.top1Token).toBe(4);
    expect(formatPct(both.top1Prob)).toBe("99.85%");
    expect(both.targetRank).toBe(1);
  });

  it("round 2: single-question gift probs 99.92% vs 99.99% and same-batch 100-probe denominators match", () => {
    const ctrlBase = summarize(
      engine.forward(ctrl.tokens_clean),
      ctrl.pred_pos,
      ctrl.target_tok,
      V,
    );
    expect(formatPct(ctrlBase.targetProb)).toBe("99.99%");
    const zero = (heads: string[]) =>
      engine.forward(ctrl.tokens_clean, { zeroHeads: heads.map(parseHeadLabel) });
    const a = summarize(zero(["L1H0", "L1H3"]), ctrl.pred_pos, ctrl.target_tok, V);
    const b = summarize(zero(["L1H1", "L1H3"]), ctrl.pred_pos, ctrl.target_tok, V);
    expect(a.top1Token).toBe(5);
    expect(formatPct(a.targetProb)).toBe("99.92%");
    expect(b.top1Token).toBe(5);
    expect(formatPct(b.targetProb)).toBe("99.99%");

    const scan = (heads: string[]) => {
      const z = heads.map(parseHeadLabel);
      let indBase = 0;
      let indFlip = 0;
      for (const p of probes.induction_probes) {
        const pair = p.j1_pair;
        const base = engine.forward(pair.tokens_clean);
        const after = engine.forward(pair.tokens_clean, { zeroHeads: z });
        const baseOk = argmaxRow(base.probs, pair.pred_pos, V) === pair.target_tok;
        const afterOk = argmaxRow(after.probs, pair.pred_pos, V) === pair.target_tok;
        if (baseOk) {
          indBase += 1;
          if (!afterOk) indFlip += 1;
        }
      }
      let ctrlBase = 0;
      let ctrlKept = 0;
      for (const p of probes.control_probes) {
        const toks = p.tokens;
        const base = engine.forward(toks);
        const after = engine.forward(toks, { zeroHeads: z });
        let baseOk = true;
        let afterOk = true;
        for (let i = 0; i < toks.length - 1; i++) {
          const tt = rule[toks[i]];
          if (argmaxRow(base.probs, i, V) !== tt) baseOk = false;
          if (argmaxRow(after.probs, i, V) !== tt) afterOk = false;
        }
        if (baseOk) {
          ctrlBase += 1;
          if (afterOk) ctrlKept += 1;
        }
      }
      return { indFlip, indBase, ctrlKept, ctrlBase };
    };
    expect(scan(["L1H0", "L1H3"])).toEqual({
      indFlip: 35,
      indBase: 42,
      ctrlKept: 47,
      ctrlBase: 50,
    });
    expect(scan(["L1H1", "L1H3"])).toEqual({
      indFlip: 14,
      indBase: 42,
      ctrlKept: 35,
      ctrlBase: 50,
    });
  });

  it("round 3: #41 start26_len24 at step 21 flips moon 99.88% -> 9.49% and picks flower 71.36%", () => {
    const probe = probes.control_probes.find((p: any) => p.control_id === "start26_len24");
    expect(probe).toBeTruthy();
    expect(probe.probe_idx).toBe(40); // #41 1-based
    const tokens: number[] = probe.tokens;
    expect(tokens.length).toBe(24);
    expect(tokens[20]).toBe(28); // 高山
    const base = engine.forward(tokens);
    const dual = engine.forward(tokens, {
      zeroHeads: [parseHeadLabel("L1H0"), parseHeadLabel("L1H3")],
    });
    const pos = 20; // read 21 tokens, predict the 22nd
    const target = rule[tokens[pos]];
    expect(target).toBe(1);
    expect(argmaxRow(base.probs, pos, V)).toBe(1);
    expect(formatPct(base.probs[pos * V + 1])).toBe("99.88%");
    expect(argmaxRow(dual.probs, pos, V)).toBe(16);
    expect(formatPct(dual.probs[pos * V + 16])).toBe("71.36%");
    expect(formatPct(dual.probs[pos * V + 1])).toBe("9.49%");
  });
});

describe("Session 6 acceptance — clock math", () => {
  const early = loadClockEngine("early");
  const late = loadClockEngine("late");
  const meta = early.meta;
  const splits = early.splits;

  it("splits asset matches frozen datasets and meta counts (529 ordered / 276 groups)", () => {
    expect(splits.splits.train.length).toBe(319);
    expect(splits.splits.dev.length).toBe(106);
    expect(splits.splits.locked_test.length).toBe(104);
    expect(meta.split_summary.train.n_groups).toBe(166);
    expect(meta.split_summary.dev.n_groups).toBe(55);
    expect(meta.split_summary.locked_test.n_groups).toBe(55);
    expect(meta.task.n_ordered_problems_total).toBe(529);
    expect(23 * 23).toBe(529);
    expect((23 * 24) / 2).toBe(276);
    expect(formatClockPct(meta.split_summary.locked_test.early_step5000.group_accuracy)).toBe("12.73%");
    expect(formatClockPct(meta.split_summary.locked_test.late_step30000.group_accuracy)).toBe("100.00%");
    expect(
      meta.split_summary.locked_test.early_vs_late?.group_accuracy_gap_pp.toFixed(2),
    ).toBe("87.27");
  });

  it("live 529-cell matrices: full late model is 100%, legal mass & dev/test behavior match", () => {
    const lateMat = computeClockMatrix(late.engine, null);
    expect(lateMat.orderedCorrect).toBe(529);
    expect(lateMat.orderedAccuracy).toBe(1);
    expect(lateMat.groupAccuracy).toBe(1);
    expect(Math.abs(lateMat.legalMassMean - 1)).toBeLessThan(0.01);

    const idx = buildSplitIndex(splits);
    expect(practiceLabel(idx, 5, 19)).toBe("已练");
    expect(practiceLabel(idx, 2, 14)).toBe("未练");

    // Dev: 106 ordered / 55 groups; early 32.73% group, late 100%.
    let earlyDevOk = 0;
    let lateDevOk = 0;
    for (const p of splits.splits.dev) {
      const e = evalClock(early.engine, p.a, p.b);
      const l = evalClock(late.engine, p.a, p.b);
      if (e.correct) earlyDevOk += 1;
      if (l.correct) lateDevOk += 1;
      expect(clockTarget(p.a, p.b)).toBe(p.target);
    }
    expect(earlyDevOk).toBe(36);
    expect(lateDevOk).toBe(106);
    expect(formatClockPct(36 / 106)).toBe("33.96%");

    // Locked test: early 13/104 ordered -> 12.73% group-equal-weight; late 104/104.
    let earlyTestOk = 0;
    let lateTestOk = 0;
    for (const p of splits.splits.locked_test) {
      const e = evalClock(early.engine, p.a, p.b);
      const l = evalClock(late.engine, p.a, p.b);
      if (e.correct) earlyTestOk += 1;
      if (l.correct) lateTestOk += 1;
    }
    expect(earlyTestOk).toBe(13);
    expect(lateTestOk).toBe(104);
  });

  it("live single-head ablation matrix has distinct broken/fixed counts and late model stays full on 21+5", () => {
    const full = evalClock(late.engine, 21, 5);
    expect(full.target).toBe(3);
    expect(full.pred).toBe(3);
    expect(full.correct).toBe(true);
    const abl = computeClockMatrix(late.engine, "L0H0");
    let broken = 0;
    expect(abl.orderedCorrect).toBeLessThan(529);
    const baselineFull = computeClockMatrix(late.engine, null);
    for (let i = 0; i < 529; i++) {
      if (baselineFull.cells[i].correct && !abl.cells[i].correct) broken += 1;
    }
    expect(broken).toBeGreaterThan(0);
    expect(abl.groupTotal).toBe(276);
    expect(abl.orderedTotal).toBe(529);
  });
});
