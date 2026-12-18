import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

import type { ForwardResult, HeadRef } from "../src/engine";
import { parseHeadLabel } from "../src/engine";
import {
  ASSETS_DIR,
  FIXTURES_DIR,
  REPORTS_DIR,
  loadEngineAssets,
  readArrayBuffer,
  readJsonFile,
  type ParityFixture,
  type ParityFixturesFile,
  type FixtureReferenceRun,
} from "./helpers";

const HARD_LOGIT_TOL = 1e-4;
const STRETCH_LOGIT_TOL = 1e-5;
const PROB_TOL = 1e-4;
const ATTN_TOL = 1e-4;

interface DiffStats {
  maxAbs: number;
  argmaxIndex: number;
  meanAbs: number;
  n: number;
}

function flatDiff(actual: Float32Array, ref: number[][]): DiffStats {
  const rows = ref.length;
  const cols = ref[0].length;
  let maxAbs = 0;
  let maxIdx = -1;
  let sumAbs = 0;
  let n = 0;
  for (let r = 0; r < rows; r++) {
    const refRow = ref[r];
    const off = r * cols;
    for (let c = 0; c < cols; c++) {
      const d = Math.abs(actual[off + c] - refRow[c]);
      if (d > maxAbs) {
        maxAbs = d;
        maxIdx = off + c;
      }
      sumAbs += d;
      n++;
    }
  }
  return { maxAbs, argmaxIndex: maxIdx, meanAbs: n ? sumAbs / n : 0, n };
}

function attentionDiff(actual: Float32Array[][], ref: number[][][][]): DiffStats {
  let maxAbs = 0;
  let maxIdx = -1;
  let sumAbs = 0;
  let n = 0;
  for (let l = 0; l < ref.length; l++) {
    for (let h = 0; h < ref[l].length; h++) {
      const T = ref[l][h].length;
      const a = actual[l][h];
      for (let t = 0; t < T; t++) {
        const refRow = ref[l][h][t];
        const off = t * T;
        for (let s = 0; s < T; s++) {
          const d = Math.abs(a[off + s] - refRow[s]);
          if (d > maxAbs) {
            maxAbs = d;
            maxIdx = off + s;
          }
          sumAbs += d;
          n++;
        }
      }
    }
  }
  return { maxAbs, argmaxIndex: maxIdx, meanAbs: n ? sumAbs / n : 0, n };
}

function runFixtureState(
  engine: ReturnType<typeof loadEngineAssets>["engine"],
  fixture: ParityFixture,
  run: FixtureReferenceRun,
  cleanCache: ForwardResult,
): ForwardResult {
  const tokens =
    run.input === "corrupted" ? (fixture.tokens_corrupted as number[]) : fixture.tokens_clean;
  if (run.input === "corrupted" && !tokens) {
    throw new Error(`${fixture.fixture_id}: missing corrupted tokens for ${run.run_id}`);
  }
  switch (run.state) {
    case "baseline":
    case "corrupted":
      return engine.forward(tokens);
    case "zero_ablation": {
      const zeroHeads: HeadRef[] = run.zero_heads.map(parseHeadLabel);
      return engine.forward(tokens, { zeroHeads });
    }
    case "activation_patching": {
      const heads: HeadRef[] = run.patch_heads.map(parseHeadLabel);
      if (run.patch_pos === null) throw new Error(`${run.run_id}: patch_pos missing`);
      return engine.forward(tokens, {
        patch: {
          pos: run.patch_pos,
          heads,
          sourceHeads: cleanCache.heads,
        },
      });
    }
    default:
      throw new Error(`Unknown state ${String(run.state)}`);
  }
}

describe("G2 cross-runtime parity: pure TS engine vs PyTorch CPU FP32", () => {
  const assets = loadEngineAssets();
  const fixturesFile = readJsonFile<ParityFixturesFile>(
    path.join(FIXTURES_DIR, "parity_fixtures.json"),
  );
  const weightsBytes = readArrayBuffer(path.join(ASSETS_DIR, "weights.bin"));
  const weightsSha = crypto
    .createHash("sha256")
    .update(Buffer.from(weightsBytes))
    .digest("hex");

  it("verifies weights.bin SHA-256 against manifest.json", () => {
    expect(weightsSha).toBe(assets.manifest.sha256);
    expect(weightsBytes.byteLength).toBe(294016);
    expect(assets.manifest.total_elements).toBe(73504);
  });

  it("matches PyTorch FP32 logits / probs / attention across all fixtures and 4 states", () => {
    const perRun: Array<Record<string, unknown>> = [];
    const perStateMax: Record<
      string,
      { logits: number; probs: number; attention: number; runs: number }
    > = {};
    for (const state of ["baseline", "zero_ablation", "corrupted", "activation_patching"]) {
      perStateMax[state] = { logits: 0, probs: 0, attention: 0, runs: 0 };
    }
    let globalLogit = 0;
    let globalProb = 0;
    let globalAttn = 0;
    let globalLogitLoc = "";
    let totalRuns = 0;

    for (const fixture of fixturesFile.fixtures) {
      const cleanCache = assets.engine.forward(fixture.tokens_clean);
      for (const run of fixture.runs) {
        const result = runFixtureState(assets.engine, fixture, run, cleanCache);
        const logitStats = flatDiff(result.logits, run.logits);
        const probStats = flatDiff(result.probs, run.probs);
        const attnStats = attentionDiff(result.attention, run.attention);

        if (logitStats.maxAbs > globalLogit) {
          globalLogit = logitStats.maxAbs;
          globalLogitLoc = `${fixture.fixture_id}/${run.run_id}`;
        }
        globalProb = Math.max(globalProb, probStats.maxAbs);
        globalAttn = Math.max(globalAttn, attnStats.maxAbs);

        const st = perStateMax[run.state];
        st.logits = Math.max(st.logits, logitStats.maxAbs);
        st.probs = Math.max(st.probs, probStats.maxAbs);
        st.attention = Math.max(st.attention, attnStats.maxAbs);
        st.runs += 1;

        perRun.push({
          fixture_id: fixture.fixture_id,
          track: fixture.track,
          source: fixture.source,
          source_index: fixture.source_index,
          seq_len: fixture.length,
          run_id: run.run_id,
          state: run.state,
          input: run.input,
          zero_heads: run.zero_heads,
          patch_heads: run.patch_heads,
          patch_pos: run.patch_pos,
          max_abs_logit: logitStats.maxAbs,
          mean_abs_logit: logitStats.meanAbs,
          max_abs_prob: probStats.maxAbs,
          max_abs_attention: attnStats.maxAbs,
        });
        totalRuns += 1;
      }
    }

    const hardPass =
      globalLogit < HARD_LOGIT_TOL &&
      globalProb < PROB_TOL &&
      globalAttn < ATTN_TOL;
    const stretchPass = globalLogit < STRETCH_LOGIT_TOL;

    const report = {
      generated_at: new Date().toISOString(),
      test_file: "web/tests/parity.test.ts (Vitest)",
      runtime: {
        node: process.version,
        platform: process.platform,
        arch: process.arch,
      },
      reference: fixturesFile.reference,
      engine: {
        language: "TypeScript",
        arithmetic: "Float32Array storage, explicit small-matrix loops, softmax/attention explicit",
        backend: "none (pure TS, zero WASM/ONNX)",
      },
      files: {
        weights: "web/public/assets/weights.bin",
        manifest: "web/public/assets/manifest.json",
        fixtures: "web/tests/fixtures/parity_fixtures.json",
      },
      weights_sha256: assets.manifest.sha256,
      weights_sha256_verified: weightsSha === assets.manifest.sha256,
      n_fixtures: fixturesFile.fixtures.length,
      n_runs: totalRuns,
      states: fixturesFile.states,
      tolerance: {
        logits_hard_max_abs: HARD_LOGIT_TOL,
        logits_target_stretch_max_abs: STRETCH_LOGIT_TOL,
        probs_max_abs: PROB_TOL,
        attention_max_abs: ATTN_TOL,
      },
      verdict: hardPass ? "PASS" : "FAIL",
      pass: hardPass,
      target_stretch_pass: stretchPass,
      max_abs_diff: {
        logits: globalLogit,
        probs: globalProb,
        attention: globalAttn,
        logits_worst_run: globalLogitLoc,
      },
      per_state_max_abs_diff: Object.fromEntries(
        Object.entries(perStateMax).map(([k, v]) => [
          k,
          { logits: v.logits, probs: v.probs, attention: v.attention, runs: v.runs },
        ]),
      ),
      runs: perRun,
    };

    fs.mkdirSync(REPORTS_DIR, { recursive: true });
    const reportPath = path.join(REPORTS_DIR, "parity_report.json");
    fs.writeFileSync(reportPath, JSON.stringify(report, null, 2) + "\n", "utf8");

    // Backfill measured errors into the static model_meta.json.
    const metaPath = path.join(ASSETS_DIR, "model_meta.json");
    const meta = readJsonFile<Record<string, unknown>>(metaPath);
    const oldProtocol = (meta.parity_protocol as Record<string, unknown> | undefined) ?? {};
    meta.parity_max_abs_diff = globalLogit;
    meta.parity_max_abs_diff_probs = globalProb;
    meta.parity_max_abs_diff_attention = globalAttn;
    meta.parity_status = hardPass ? "PASS" : "FAIL";
    meta.parity_target_1e5_pass = stretchPass;
    meta.parity_checked_at = report.generated_at;
    meta.parity_report = "reports/parity_report.json";
    meta.parity_fixtures = fixturesFile.fixtures.length;
    meta.parity_runs = totalRuns;
    meta.parity_protocol = {
      ...oldProtocol,
      measured: {
        logits_max_abs: globalLogit,
        probs_max_abs: globalProb,
        attention_max_abs: globalAttn,
        worst_run: globalLogitLoc,
        n_fixtures: fixturesFile.fixtures.length,
        n_runs: totalRuns,
      },
    };
    fs.writeFileSync(metaPath, JSON.stringify(meta, null, 2) + "\n", "utf8");

    // Hard acceptance: max |Δlogit| < 1e-4 (strive < 1e-5), probs/attn < 1e-4.
    expect(hardPass, `parity max diffs: ${JSON.stringify(report.max_abs_diff)}`).toBe(true);
    expect(globalLogit).toBeLessThan(HARD_LOGIT_TOL);
    expect(globalProb).toBeLessThan(PROB_TOL);
    expect(globalAttn).toBeLessThan(ATTN_TOL);
    if (stretchPass) {
      expect(globalLogit).toBeLessThan(STRETCH_LOGIT_TOL);
    }
  });

  it("exposes independent activationPatching API consistent with low-level patching", () => {
    const fixture = fixturesFile.fixtures.find((f) => f.tokens_corrupted !== null)!;
    const patchRun = fixture.runs.find((r) => r.state === "activation_patching")!;
    const predPos = patchRun.patch_pos!;
    const heads = patchRun.patch_heads;
    const res = assets.engine.activationPatching(
      fixture.tokens_clean,
      fixture.tokens_corrupted!,
      predPos,
      heads,
    );
    const refLogits = patchRun.logits;
    const st = flatDiff(res.patched.logits, refLogits);
    expect(st.maxAbs).toBeLessThan(HARD_LOGIT_TOL);
  });
});
