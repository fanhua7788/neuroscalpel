import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";

import type { HeadRef } from "../src/engine";
import { parseHeadLabel } from "../src/engine";
import {
  ASSETS_DIR,
  REPORTS_DIR,
  loadEngineAssets,
  readJsonFile,
  type EvalProbesFile,
} from "./helpers";

interface ProbePoint {
  predPos: number;
  targetTok: number;
}

function timingStats(samplesMs: number[]) {
  const sorted = [...samplesMs].sort((a, b) => a - b);
  const n = sorted.length;
  const sum = sorted.reduce((a, b) => a + b, 0);
  const pick = (p: number) => sorted[Math.min(n - 1, Math.floor(p * (n - 1)))];
  return {
    n,
    total_ms: sum,
    mean_ms: sum / n,
    median_ms: pick(0.5),
    p95_ms: pick(0.95),
    p99_ms: pick(0.99),
    min_ms: sorted[0],
    max_ms: sorted[n - 1],
    samples_ms: samplesMs,
  };
}

describe("engine performance benchmark (Node / Vitest)", () => {
  it("times single forward, 50+50 single-combo sweep, and naive all-8 single-head sweep", () => {
    const assets = loadEngineAssets();
    const engine = assets.engine;
    const V = engine.config.vocab_size;
    const probes = readJsonFile<EvalProbesFile>(path.join(ASSETS_DIR, "eval_probes.json"));
    const meta = readJsonFile<Record<string, any>>(path.join(ASSETS_DIR, "model_meta.json"));
    const rule: number[] = meta.data.meta.markov_rule as number[];

    expect(probes.sample_size.induction).toBe(50);
    expect(probes.sample_size.control).toBe(50);
    expect(probes.induction_probes.length).toBe(50);
    expect(probes.control_probes.length).toBe(50);
    expect(rule.length).toBe(32);

    const indPoints: ProbePoint[][] = probes.induction_probes.map((p) =>
      p.induction_points.map((pt) => ({
        predPos: pt.pred_pos,
        targetTok: pt.target_tok,
      })),
    );
    const ctrlPoints: ProbePoint[][] = probes.control_probes.map((p) => {
      const pts: ProbePoint[] = [];
      for (let i = 0; i < p.tokens.length - 1; i++) {
        pts.push({ predPos: i, targetTok: rule[p.tokens[i]] });
      }
      return pts;
    });

    let sink = 0;
    const accumulate = (base: Float32Array, abl: Float32Array, pts: ProbePoint[]) => {
      for (const pt of pts) {
        const idx = pt.predPos * V + pt.targetTok;
        sink += base[idx] - abl[idx];
      }
    };

    // ---- 1. Single forward latency ----
    const repProbe =
      probes.induction_probes.find((p) => p.tokens.length === 28) ?? probes.induction_probes[0];
    const repTokens = repProbe.tokens;
    const fwdWarmup = 50;
    const fwdIters = 300;
    for (let i = 0; i < fwdWarmup; i++) {
      const r = engine.forward(repTokens);
      sink += r.probs[0];
    }
    const singleSamples: number[] = [];
    for (let i = 0; i < fwdIters; i++) {
      const t0 = performance.now();
      const r = engine.forward(repTokens);
      const t1 = performance.now();
      sink += r.probs[r.probs.length - 1];
      singleSamples.push(t1 - t0);
    }
    const singleStats = timingStats(singleSamples);

    // ---- 2. 50+50 probe sweep, single head set L1H0+L1H3 ----
    const comboHeads: HeadRef[] = ["L1H0", "L1H3"].map(parseHeadLabel);
    const runSingleComboSweep = (): number => {
      sink = 0;
      for (let i = 0; i < probes.induction_probes.length; i++) {
        const toks = probes.induction_probes[i].tokens;
        const base = engine.forward(toks);
        const abl = engine.forward(toks, { zeroHeads: comboHeads });
        accumulate(base.probs, abl.probs, indPoints[i]);
      }
      for (let i = 0; i < probes.control_probes.length; i++) {
        const toks = probes.control_probes[i].tokens;
        const base = engine.forward(toks);
        const abl = engine.forward(toks, { zeroHeads: comboHeads });
        accumulate(base.probs, abl.probs, ctrlPoints[i]);
      }
      return sink;
    };
    // warmup
    for (let i = 0; i < 2; i++) sink += runSingleComboSweep();
    const comboRepeats = 7;
    const comboSamples: number[] = [];
    for (let i = 0; i < comboRepeats; i++) {
      const t0 = performance.now();
      const s = runSingleComboSweep();
      const t1 = performance.now();
      sink += s;
      comboSamples.push(t1 - t0);
    }
    const comboStats = timingStats(comboSamples);
    const comboForwardsPerSweep = (50 + 50) * 2;

    // ---- 3. Naive all-8 single-head sweep on the same 50+50 probes ----
    const allHeadLabels = ["L0H0", "L0H1", "L0H2", "L0H3", "L1H0", "L1H1", "L1H2", "L1H3"];
    const allHeadRefs: HeadRef[] = allHeadLabels.map(parseHeadLabel);
    const runAll8Sweep = (): number => {
      sink = 0;
      for (let i = 0; i < probes.induction_probes.length; i++) {
        const toks = probes.induction_probes[i].tokens;
        const base = engine.forward(toks);
        for (const h of allHeadRefs) {
          const abl = engine.forward(toks, { zeroHeads: [h] });
          accumulate(base.probs, abl.probs, indPoints[i]);
        }
      }
      for (let i = 0; i < probes.control_probes.length; i++) {
        const toks = probes.control_probes[i].tokens;
        const base = engine.forward(toks);
        for (const h of allHeadRefs) {
          const abl = engine.forward(toks, { zeroHeads: [h] });
          accumulate(base.probs, abl.probs, ctrlPoints[i]);
        }
      }
      return sink;
    };
    // warmup 1 sweep
    sink += runAll8Sweep();
    const all8Repeats = 3;
    const all8Samples: number[] = [];
    for (let i = 0; i < all8Repeats; i++) {
      const t0 = performance.now();
      const s = runAll8Sweep();
      const t1 = performance.now();
      sink += s;
      all8Samples.push(t1 - t0);
    }
    const all8Stats = timingStats(all8Samples);
    const all8ForwardsPerSweep = (50 + 50) * 9;

    // Prevent unused sink from being optimised away.
    expect(Number.isFinite(sink)).toBe(true);
    expect(singleStats.median_ms).toBeGreaterThan(0);
    expect(comboStats.median_ms).toBeGreaterThan(0);
    expect(all8Stats.median_ms).toBeGreaterThan(0);

    const cpu = os.cpus();
    const report = {
      generated_at: new Date().toISOString(),
      test_file: "web/tests/bench.test.ts (Vitest, Node)",
      runtime: {
        node: process.version,
        platform: process.platform,
        arch: process.arch,
        cpu_model: cpu[0]?.model ?? "unknown",
        cpu_count: cpu.length,
        total_memory_gb: Number((os.totalmem() / 1024 ** 3).toFixed(2)),
      },
      engine: {
        language: "TypeScript",
        arithmetic: "Float32Array explicit small-matrix loops; PyTorch-matching FMA/row-dispatch",
        backend: "none (pure TS, zero WASM/ONNX/API)",
      },
      assets: {
        weights_file: "web/public/assets/weights.bin",
        weights_sha256: assets.manifest.sha256,
        weights_bytes: assets.manifest.byteLength,
        eval_probes_file: "web/public/assets/eval_probes.json",
        seed: probes.seed,
      },
      probes: {
        induction: probes.induction_probes.length,
        control: probes.control_probes.length,
        source: {
          induction: "test_ind.jsonl (unseen test set)",
          control:
            "control_exhaustive_288.jsonl (known 32-cycle local rule exhaustive control; NOT unseen validation)",
        },
      },
      single_forward: {
        source: `eval_probes.induction_probes[probe_idx=${repProbe.probe_idx}, test_idx=${repProbe.test_idx}]`,
        seq_len: repTokens.length,
        warmup_iterations: fwdWarmup,
        measured_iterations: fwdIters,
        mean_ms: singleStats.mean_ms,
        median_ms: singleStats.median_ms,
        p95_ms: singleStats.p95_ms,
        p99_ms: singleStats.p99_ms,
        min_ms: singleStats.min_ms,
        max_ms: singleStats.max_ms,
      },
      sweep_50_50_single_combo_L1H0_L1H3: {
        headset: ["L1H0", "L1H3"],
        headset_note: "zero ablation of pre-W_O z_h, b_O preserved",
        n_probes: 100,
        forward_breakdown: { baseline: 100, zero_ablation: 100, total: comboForwardsPerSweep },
        workload:
          "For each of 50 induction + 50 control probes: baseline forward + L1H0+L1H3 zero-ablation forward; read target probs at all induction_points / control positions (i -> markov_rule[token[i]]).",
        baseline_included: true,
        warmup_sweeps: 2,
        measured_sweeps: comboRepeats,
        total_ms_median: comboStats.median_ms,
        total_ms_mean: comboStats.mean_ms,
        total_ms_min: comboStats.min_ms,
        total_ms_max: comboStats.max_ms,
        ms_per_forward_median: comboStats.median_ms / comboForwardsPerSweep,
        ms_per_probe_median: comboStats.median_ms / 100,
        sweep_samples_ms: comboSamples,
      },
      sweep_50_50_naive_all8_single_heads: {
        heads: allHeadLabels,
        n_probes: 100,
        forward_breakdown: {
          baseline: 100,
          zero_ablation: 800,
          total: all8ForwardsPerSweep,
        },
        workload:
          "Naive full scan: for each of 50 induction + 50 control probes, 1 baseline forward + 8 single-head zero-ablation forwards (L0H0..L1H3); read target probs at all points.",
        baseline_included: true,
        warmup_sweeps: 1,
        measured_sweeps: all8Repeats,
        total_ms_median: all8Stats.median_ms,
        total_ms_mean: all8Stats.mean_ms,
        total_ms_min: all8Stats.min_ms,
        total_ms_max: all8Stats.max_ms,
        ms_per_forward_median: all8Stats.median_ms / all8ForwardsPerSweep,
        ms_per_probe_median: all8Stats.median_ms / 100,
        sweep_samples_ms: all8Samples,
      },
      comparison: {
        single_forward_median_ms: singleStats.median_ms,
        single_combo_sweep_median_ms: comboStats.median_ms,
        naive_all8_sweep_median_ms: all8Stats.median_ms,
        all8_over_single_combo_time_ratio: all8Stats.median_ms / comboStats.median_ms,
        all8_over_single_combo_forward_ratio: all8ForwardsPerSweep / comboForwardsPerSweep,
        single_combo_ms_per_forward: comboStats.median_ms / comboForwardsPerSweep,
        all8_ms_per_forward: all8Stats.median_ms / all8ForwardsPerSweep,
      },
      notes: [
        "Timing measured in Node/Vitest on the pure TypeScript Float32Array engine (no browser JIT warmup/bundle difference).",
        "Control probes are a fixed-seed sample of the known 32-cycle exhaustive control set, not an unseen validation set.",
        "Single combo sweep always includes the baseline forward needed to compute probability drops.",
        "Use measured single_forward / single_combo timings to set default batch scan sizes; naive all-8 is ~4.5x the forward count of a single combo scan.",
      ],
    };

    fs.mkdirSync(REPORTS_DIR, { recursive: true });
    const outPath = path.join(REPORTS_DIR, "engine_bench.json");
    fs.writeFileSync(outPath, JSON.stringify(report, null, 2) + "\n", "utf8");
    expect(fs.existsSync(outPath)).toBe(true);

    console.log(
      `[bench] single forward (T=${repTokens.length}): median ${singleStats.median_ms.toFixed(3)} ms | ` +
        `50+50 L1H0+L1H3 sweep (200 fwd): median ${comboStats.median_ms.toFixed(1)} ms | ` +
        `50+50 naive all-8 sweep (900 fwd): median ${all8Stats.median_ms.toFixed(1)} ms`,
    );
  });
});
