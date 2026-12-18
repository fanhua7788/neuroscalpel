import path from "node:path";
import { describe, expect, it } from "vitest";

import type { ForwardResult, HeadRef } from "../src/engine";
import { attentionWeights, formatPct, summarize } from "../src/lib/analysis";
import {
  CONTROL_CASE_ID,
  MAIN_CASE_ID,
  findRepeatPattern,
  parseHeadId,
  type CasesFile,
} from "../src/lib/scene";
import { TOKEN_META, formatToken, formatTokenList, tokenMeta } from "../src/lib/tokens";
import { ASSETS_DIR, loadEngineAssets, readJsonFile } from "./helpers";

describe("Stage-3 first-screen live analysis (engine-computed, no cases.json metrics)", () => {
  const assets = loadEngineAssets();
  const engine = assets.engine;
  const V = engine.config.vocab_size;
  const casesFile = readJsonFile<CasesFile>(path.join(ASSETS_DIR, "cases.json"));
  const mainCase = casesFile.cases.find((c) => c.case_id === MAIN_CASE_ID)!;
  const controlCase = casesFile.cases.find((c) => c.case_id === CONTROL_CASE_ID)!;

  const summarizeAt = (res: ForwardResult, predPos: number, targetTok: number) =>
    summarize(res, predPos, targetTok, V);

  it("defines 32 unique, synchronized pattern names and a clean number mode", () => {
    expect(TOKEN_META).toHaveLength(32);
    expect(new Set(TOKEN_META.map((m) => m.emoji)).size).toBe(32);
    expect(new Set(TOKEN_META.map((m) => m.name)).size).toBe(32);

    // Required example mapping for dev_086_2
    expect(formatToken(26, "pattern")).toBe("🔑钥匙");
    expect(formatToken(22, "pattern")).toBe("🐱小猫");
    expect(formatToken(4, "pattern")).toBe("🔔铃铛");
    expect(formatToken(12, "pattern")).toBe("🍎苹果");

    expect(formatToken(26, "number")).toBe("#26");
    expect(formatToken(22, "number")).toBe("#22");
    expect(formatToken(4, "number")).toBe("#4");
    expect(formatToken(12, "number")).toBe("#12");

    // No mixed naming in either appearance
    const patternText = formatTokenList([26, 22, 4], "pattern");
    const numberText = formatTokenList([26, 22, 4], "number");
    expect(patternText).toBe("🔑钥匙、🐱小猫、🔔铃铛");
    expect(patternText).not.toMatch(/#\d/);
    expect(numberText).toBe("#26、#22、#4");
    expect(numberText).not.toContain("钥匙");
    expect(tokenMeta(4).name).toBe("铃铛");
  });

  it("derives the repeated fragment without touching tokens after pred_pos", () => {
    const pattern = findRepeatPattern(mainCase.tokens_clean, mainCase.pred_pos);
    expect(pattern).not.toBeNull();
    expect(pattern!.first).toEqual([26, 22, 4]);
    expect(pattern!.second).toEqual([26, 22]);
    expect(pattern!.firstPositions).toEqual([1, 2, 3]);
    expect(pattern!.secondPositions).toEqual([9, 10]);
    expect(pattern!.positions).toEqual([1, 2, 3, 9, 10]);

    // Truncating to the visible prefix must not change the derived pattern.
    const prefixOnly = mainCase.tokens_clean.slice(0, mainCase.pred_pos + 1);
    const p2 = findRepeatPattern(prefixOnly, mainCase.pred_pos)!;
    expect(p2.first).toEqual([26, 22, 4]);
    expect(p2.second).toEqual([26, 22]);
  });

  it("baseline: target 4 is 98.95% · rank 1", () => {
    const res = engine.forward(mainCase.tokens_clean);
    const s = summarizeAt(res, mainCase.pred_pos, mainCase.target_tok);
    expect(formatPct(s.targetProb)).toBe("98.95%");
    expect(s.targetRank).toBe(1);
    expect(s.top1Token).toBe(4);
    expect(s.top5).toHaveLength(5);
    expect(s.top5.map((e) => e.token)).toEqual([4, 24, 2, 28, 16]);
  });

  it("beat 1: closing H3 drops target to 65.01% but keeps rank 1", () => {
    const res = engine.forward(mainCase.tokens_clean, { zeroHeads: [{ layer: 1, head: 3 }] });
    const s = summarizeAt(res, mainCase.pred_pos, mainCase.target_tok);
    expect(formatPct(s.targetProb)).toBe("65.01%");
    expect(s.targetRank).toBe(1);
    expect(s.top1Token).toBe(4);
    const baseline = summarizeAt(
      engine.forward(mainCase.tokens_clean),
      mainCase.pred_pos,
      mainCase.target_tok,
    );
    const dropPp = (baseline.targetProb - s.targetProb) * 100;
    expect(dropPp.toFixed(1)).toBe("33.9");
  });

  it("beat 2: closing H3 + H0 collapses target to 0.23% and changes Top-1", () => {
    const zeroHeads: HeadRef[] = [
      { layer: 1, head: 3 },
      { layer: 1, head: 0 },
    ];
    const res = engine.forward(mainCase.tokens_clean, { zeroHeads });
    const s = summarizeAt(res, mainCase.pred_pos, mainCase.target_tok);
    expect(formatPct(s.targetProb)).toBe("0.23%");
    expect(s.top1Token).not.toBe(mainCase.target_tok);
    expect(s.top1Token).toBe(17);
    expect(formatPct(s.top1Prob)).toBe("28.83%");
    expect(s.targetRank).toBeGreaterThan(1);
    expect(s.top5.some((e) => e.token === mainCase.target_tok)).toBe(false);
  });

  it("control check: control_start19_len28 stays at 99.92% under the same double cut", () => {
    const base = summarizeAt(
      engine.forward(controlCase.tokens_clean),
      controlCase.pred_pos,
      controlCase.target_tok,
    );
    const abl = summarizeAt(
      engine.forward(controlCase.tokens_clean, {
        zeroHeads: [
          { layer: 1, head: 3 },
          { layer: 1, head: 0 },
        ],
      }),
      controlCase.pred_pos,
      controlCase.target_tok,
    );
    expect(formatPct(base.targetProb)).toBe("99.99%");
    expect(formatPct(abl.targetProb)).toBe("99.92%");
    expect(abl.targetRank).toBe(1);
    expect(abl.top1Token).toBe(controlCase.target_tok);
  });

  it("patching: corrupted predicts 12 (~91.6%), H0 ~10%, H3 ~7.5%, H0+H3 back to 99.85%", () => {
    const corruptedTokens = mainCase.tokens_corrupted!;
    const srcB = mainCase.src_b_pos!;
    expect(mainCase.tokens_clean[srcB]).toBe(4);
    expect(corruptedTokens[srcB]).toBe(12);

    const clean = engine.forward(mainCase.tokens_clean);
    const corrupted = engine.forward(corruptedTokens);
    const corrSummary = summarizeAt(corrupted, mainCase.pred_pos, mainCase.target_tok);
    expect(corrSummary.top1Token).toBe(12);
    expect(formatPct(corrSummary.top1Prob)).toBe("91.57%");
    expect(corrSummary.targetProb).toBeLessThan(0.001);

    const patch = (heads: HeadRef[]) =>
      engine.forward(corruptedTokens, {
        patch: { pos: mainCase.pred_pos, heads, sourceHeads: clean.heads },
      });
    const h0 = summarizeAt(patch([{ layer: 1, head: 0 }]), mainCase.pred_pos, mainCase.target_tok);
    const h3 = summarizeAt(patch([{ layer: 1, head: 3 }]), mainCase.pred_pos, mainCase.target_tok);
    const both = summarizeAt(
      patch([
        { layer: 1, head: 0 },
        { layer: 1, head: 3 },
      ]),
      mainCase.pred_pos,
      mainCase.target_tok,
    );

    expect(formatPct(h0.targetProb)).toBe("9.98%");
    expect(formatPct(h3.targetProb)).toBe("7.45%");
    expect(formatPct(both.targetProb)).toBe("99.85%");
    expect(both.targetRank).toBe(1);
    expect(both.top1Token).toBe(4);
  });

  it("attention arcs read real pred_pos rows that sum to 1 over visible keys", () => {
    const res = engine.forward(mainCase.tokens_clean);
    for (let layer = 0; layer < engine.config.n_layers; layer++) {
      for (let head = 0; head < engine.config.n_heads; head++) {
        const weights = attentionWeights(res, layer, head, mainCase.pred_pos, mainCase.pred_pos);
        expect(weights).toHaveLength(mainCase.pred_pos + 1);
        const sum = weights.reduce((acc, w) => acc + w.weight, 0);
        expect(Math.abs(sum - 1)).toBeLessThan(1e-4);
        expect(weights.some((w) => w.weight > 0.05)).toBe(true);
      }
    }
    const h3 = attentionWeights(res, 1, 3, mainCase.pred_pos, mainCase.pred_pos);
    const top = [...h3].sort((a, b) => b.weight - a.weight)[0];
    expect(top.pos).toBe(3);
    expect(top.weight).toBeGreaterThan(0.99);
  });

  it("parses technical head ids for the professional view", () => {
    expect(parseHeadId("L1H3")).toEqual({ layer: 1, head: 3 });
    expect(parseHeadId("L0H0")).toEqual({ layer: 0, head: 0 });
    expect(findRepeatPattern(mainCase.tokens_clean, mainCase.pred_pos)!.first).toHaveLength(3);
  });
});
