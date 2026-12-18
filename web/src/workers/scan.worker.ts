/**
 * Web Worker for batch probe evaluation.
 * Loads the frozen static assets itself (manifest/meta/weights/probes) and
 * runs the pure-TS engine off the main thread. Supports two modes:
 *   - scan100: baseline + one intervention (zeroHeads or headScales) on
 *     50 induction probes (j=1) + 50 control probes; streams one cell per probe.
 *   - full8: baseline + all 8 single-head zero ablations (900 forwards) on the
 *     same 50+50 probes; streams cumulative per-head stats per probe.
 */

import { argmaxRow, parseHeadLabel } from "../engine";
import type { ForwardOptions, HeadRef, NeuroScalpelEngine } from "../engine";
import { assetBaseUrl, fetchEngineAssets } from "../engine/assets";
import { HEAD_LABELS } from "../lib/probes";
import type { EvalProbesFile } from "../lib/probes";
import type {
  ControlCell,
  Full8Progress,
  HeadStat,
  InductionCell,
  Scan100Request,
  ScanSummary,
  WorkerRequest,
  WorkerResponse,
} from "../lib/scanTypes";

const ctx = self as unknown as {
  onmessage: ((ev: MessageEvent<WorkerRequest>) => void) | null;
  postMessage: (msg: WorkerResponse) => void;
};

interface LoadedWorkerAssets {
  engine: NeuroScalpelEngine;
  probes: EvalProbesFile;
  rule: number[];
}

let assetsPromise: Promise<LoadedWorkerAssets> | null = null;

function loadAll(): Promise<LoadedWorkerAssets> {
  if (!assetsPromise) {
    assetsPromise = (async () => {
      const loaded = await fetchEngineAssets();
      const res = await fetch(`${assetBaseUrl()}/eval_probes.json`);
      if (!res.ok) throw new Error(`Failed to fetch eval_probes.json: HTTP ${res.status}`);
      const probes = (await res.json()) as EvalProbesFile;
      const rule = (loaded.meta as { markov_rule?: unknown }).markov_rule;
      if (!Array.isArray(rule) || rule.length !== 32) {
        throw new Error("model_meta.json markov_rule missing or invalid");
      }
      return { engine: loaded.engine, probes, rule: rule as number[] };
    })().catch((err) => {
      // Drop the cached rejected promise so a user-triggered retry can refetch.
      assetsPromise = null;
      throw err;
    });
  }
  return assetsPromise;
}

function interventionOptions(req: Scan100Request): ForwardOptions {
  const opts: ForwardOptions = {};
  if (req.zeroHeads && req.zeroHeads.length > 0) {
    opts.zeroHeads = req.zeroHeads.map((h) => ({ layer: h.layer, head: h.head }));
  }
  if (req.headScales) {
    const scales: Record<string, number> = {};
    for (const [label, value] of Object.entries(req.headScales)) {
      if (typeof value === "number" && Number.isFinite(value) && value !== 1) {
        scales[label] = value;
      }
    }
    if (Object.keys(scales).length > 0) opts.headScales = scales;
  }
  return opts;
}

function clampNonNeg(v: number): number {
  return v > 0 ? v : 0;
}

let activeToken = 0;

async function runScan100(req: Scan100Request, token: number): Promise<void> {
  const { engine, probes, rule } = await loadAll();
  if (token !== activeToken) return;
  const V = engine.config.vocab_size;
  const opts = interventionOptions(req);
  const t0 = performance.now();
  let forwardCount = 0;

  let indBaseCorrect = 0;
  let indBaseWrong = 0;
  let indFlipped = 0;
  let indNoEffect = 0;

  for (const p of probes.induction_probes) {
    if (token !== activeToken) return;
    const pair = p.j1_pair;
    const toks = pair.tokens_clean;
    const pp = pair.pred_pos;
    const tt = pair.target_tok;
    const base = engine.forward(toks);
    const after = engine.forward(toks, opts);
    forwardCount += 2;
    const baseTop1 = argmaxRow(base.probs, pp, V);
    const afterTop1 = argmaxRow(after.probs, pp, V);
    const baseProb = base.probs[pp * V + tt];
    const afterProb = after.probs[pp * V + tt];
    const baseOk = baseTop1 === tt;
    const afterOk = afterTop1 === tt;
    if (baseOk) indBaseCorrect += 1;
    else indBaseWrong += 1;
    const flipped = baseOk && !afterOk;
    if (flipped) indFlipped += 1;
    else if (baseOk) indNoEffect += 1;
    const cell: InductionCell = {
      track: "induction",
      index: p.probe_idx,
      probeIdx: p.probe_idx,
      testIdx: p.test_idx,
      predPos: pp,
      targetTok: tt,
      baseTop1,
      baseProb,
      baseOk,
      afterTop1,
      afterProb,
      afterOk,
      flipped,
    };
    if (token !== activeToken) return;
    ctx.postMessage({
      kind: "scan100:cell",
      requestId: req.requestId,
      runId: req.runId,
      specimenId: req.specimenId,
      cell,
    });
  }

  let ctrlBaseCorrect = 0;
  let ctrlKept = 0;
  let ctrlHarmed = 0;
  let ctrlPoints = 0;
  let ctrlFlippedPoints = 0;
  let sumAbsChange = 0;
  let maxDrop = 0;

  for (const p of probes.control_probes) {
    if (token !== activeToken) return;
    const toks = p.tokens;
    const L = toks.length;
    const base = engine.forward(toks);
    const after = engine.forward(toks, opts);
    forwardCount += 2;
    let baseAllOk = true;
    let afterAllOk = true;
    const flippedPositions: number[] = [];
    let sumBaseProb = 0;
    let sumAfterProb = 0;
    let worstPos = 0;
    let worstDrop = -Infinity;
    let worstTargetTok = rule[toks[0]];
    let worstBaseProb = 0;
    let worstAfterProb = 0;
    let worstAfterTop1 = 0;
    let worstFlipDrop = -Infinity;
    let worstFlipPos = -1;
    let worstFlipTargetTok = rule[toks[0]];
    let worstFlipBaseProb = 0;
    let worstFlipAfterProb = 0;
    let worstFlipAfterTop1 = 0;

    for (let i = 0; i < L - 1; i++) {
      const tt = rule[toks[i]];
      const bTop = argmaxRow(base.probs, i, V);
      const aTop = argmaxRow(after.probs, i, V);
      const bP = base.probs[i * V + tt];
      const aP = after.probs[i * V + tt];
      ctrlPoints += 1;
      if (bTop !== tt) baseAllOk = false;
      if (aTop !== tt) {
        afterAllOk = false;
        flippedPositions.push(i);
      }
      sumBaseProb += bP;
      sumAfterProb += aP;
      sumAbsChange += Math.abs(aP - bP);
      const drop = bP - aP;
      if (drop > maxDrop) maxDrop = drop;
      if (drop > worstDrop) {
        worstDrop = drop;
        worstPos = i;
        worstTargetTok = tt;
        worstBaseProb = bP;
        worstAfterProb = aP;
        worstAfterTop1 = aTop;
      }
      if (aTop !== tt && drop > worstFlipDrop) {
        worstFlipDrop = drop;
        worstFlipPos = i;
        worstFlipTargetTok = tt;
        worstFlipBaseProb = bP;
        worstFlipAfterProb = aP;
        worstFlipAfterTop1 = aTop;
      }
    }
    if (worstFlipPos >= 0) {
      worstPos = worstFlipPos;
      worstTargetTok = worstFlipTargetTok;
      worstBaseProb = worstFlipBaseProb;
      worstAfterProb = worstFlipAfterProb;
      worstAfterTop1 = worstFlipAfterTop1;
    }
    const kept = baseAllOk && afterAllOk;
    if (baseAllOk) ctrlBaseCorrect += 1;
    if (kept) ctrlKept += 1;
    if (baseAllOk && !afterAllOk) ctrlHarmed += 1;
    ctrlFlippedPoints += flippedPositions.length;
    const nPos = Math.max(1, L - 1);
    const cell: ControlCell = {
      track: "control",
      index: p.probe_idx,
      probeIdx: p.probe_idx,
      controlId: p.control_id,
      nPositions: L - 1,
      baseAllOk,
      afterAllOk,
      kept,
      flippedPositions,
      baseMeanProb: sumBaseProb / nPos,
      afterMeanProb: sumAfterProb / nPos,
      worstPos,
      worstTargetTok,
      worstBaseProb,
      worstAfterProb,
      worstAfterTop1,
      worstDropPp: clampNonNeg(worstDrop) * 100,
    };
    if (token !== activeToken) return;
    ctx.postMessage({
      kind: "scan100:cell",
      requestId: req.requestId,
      runId: req.runId,
      specimenId: req.specimenId,
      cell,
    });
  }

  if (token !== activeToken) return;
  const summary: ScanSummary = {
    elapsedMs: performance.now() - t0,
    forwardCount,
    indTotal: probes.induction_probes.length,
    indBaseCorrect,
    indFlipped,
    indNoEffect,
    indBaseWrong,
    ctrlTotal: probes.control_probes.length,
    ctrlBaseCorrect,
    ctrlKept,
    ctrlHarmed,
    ctrlPoints,
    ctrlFlippedPoints,
    ctrlMeanAbsChangePp: ctrlPoints > 0 ? (sumAbsChange / ctrlPoints) * 100 : 0,
    ctrlMaxDropPp: clampNonNeg(maxDrop) * 100,
  };
  ctx.postMessage({
    kind: "scan100:done",
    requestId: req.requestId,
    runId: req.runId,
    specimenId: req.specimenId,
    summary,
  });
}

function cloneHeads(stats: HeadStat[]): HeadStat[] {
  return stats.map((s) => ({ ...s }));
}

async function runFull8(
  req: {
    requestId: number;
    runId: string;
    specimenId: "memory" | "clock";
  },
  token: number,
): Promise<void> {
  const { engine, probes, rule } = await loadAll();
  if (token !== activeToken) return;
  const V = engine.config.vocab_size;
  const headRefs: HeadRef[] = HEAD_LABELS.map((lbl) => parseHeadLabel(lbl));
  const t0 = performance.now();
  let forwardCount = 0;

  const stats: HeadStat[] = HEAD_LABELS.map((head) => ({
    head,
    indFlipped: 0,
    indBaseCorrect: 0,
    indMeanSignedDropPp: 0,
    ctrlKept: 0,
    ctrlHarmed: 0,
    ctrlFlippedPoints: 0,
    ctrlMeanAbsChangePp: 0,
  }));
  const indDropSum = new Array<number>(HEAD_LABELS.length).fill(0);
  const ctrlAbsSum = new Array<number>(HEAD_LABELS.length).fill(0);
  let indBaseCorrect = 0;
  let ctrlBaseCorrect = 0;
  let indDone = 0;
  let ctrlDone = 0;
  let ctrlPoints = 0;

  const totalProbes = probes.induction_probes.length + probes.control_probes.length;
  let doneProbes = 0;

  const emitProgress = () => {
    const progress: Full8Progress = {
      doneProbes,
      totalProbes,
      indDone,
      ctrlDone,
      ctrlPoints,
      indBaseCorrect,
      ctrlBaseCorrect,
      heads: cloneHeads(stats),
    };
    if (token !== activeToken) return;
    ctx.postMessage({
      kind: "full8:progress",
      requestId: req.requestId,
      runId: req.runId,
      specimenId: req.specimenId,
      progress,
    });
  };

  for (const p of probes.induction_probes) {
    if (token !== activeToken) return;
    const pair = p.j1_pair;
    const toks = pair.tokens_clean;
    const pp = pair.pred_pos;
    const tt = pair.target_tok;
    const base = engine.forward(toks);
    forwardCount += 1;
    const baseTop1 = argmaxRow(base.probs, pp, V);
    const baseProb = base.probs[pp * V + tt];
    const baseOk = baseTop1 === tt;
    if (baseOk) indBaseCorrect += 1;
    for (let hi = 0; hi < HEAD_LABELS.length; hi++) {
      const after = engine.forward(toks, { zeroHeads: [headRefs[hi]] });
      forwardCount += 1;
      const aTop = argmaxRow(after.probs, pp, V);
      const aProb = after.probs[pp * V + tt];
      if (baseOk && aTop !== tt) stats[hi].indFlipped += 1;
      indDropSum[hi] += (baseProb - aProb) * 100;
    }
    indDone += 1;
    doneProbes += 1;
    for (let hi = 0; hi < HEAD_LABELS.length; hi++) {
      stats[hi].indBaseCorrect = indBaseCorrect;
      stats[hi].indMeanSignedDropPp = indDropSum[hi] / indDone;
    }
    emitProgress();
  }

  for (const p of probes.control_probes) {
    if (token !== activeToken) return;
    const toks = p.tokens;
    const L = toks.length;
    const base = engine.forward(toks);
    forwardCount += 1;
    const targets: number[] = [];
    const baseProbList: number[] = [];
    let baseAllOk = true;
    for (let i = 0; i < L - 1; i++) {
      const tt = rule[toks[i]];
      targets.push(tt);
      if (argmaxRow(base.probs, i, V) !== tt) baseAllOk = false;
      baseProbList.push(base.probs[i * V + tt]);
    }
    for (let hi = 0; hi < HEAD_LABELS.length; hi++) {
      const after = engine.forward(toks, { zeroHeads: [headRefs[hi]] });
      forwardCount += 1;
      let afterAllOk = true;
      let flipped = 0;
      for (let i = 0; i < L - 1; i++) {
        const tt = targets[i];
        const aTop = argmaxRow(after.probs, i, V);
        const aP = after.probs[i * V + tt];
        if (aTop !== tt) {
          flipped += 1;
          afterAllOk = false;
        }
        ctrlAbsSum[hi] += Math.abs(aP - baseProbList[i]) * 100;
      }
      if (baseAllOk && afterAllOk) stats[hi].ctrlKept += 1;
      if (baseAllOk && !afterAllOk) stats[hi].ctrlHarmed += 1;
      stats[hi].ctrlFlippedPoints += flipped;
    }
    if (baseAllOk) ctrlBaseCorrect += 1;
    ctrlDone += 1;
    ctrlPoints += L - 1;
    doneProbes += 1;
    for (let hi = 0; hi < HEAD_LABELS.length; hi++) {
      stats[hi].ctrlMeanAbsChangePp = ctrlPoints > 0 ? ctrlAbsSum[hi] / ctrlPoints : 0;
    }
    emitProgress();
  }

  if (token !== activeToken) return;
  ctx.postMessage({
    kind: "full8:done",
    requestId: req.requestId,
    runId: req.runId,
    specimenId: req.specimenId,
    result: {
      elapsedMs: performance.now() - t0,
      forwardCount,
      indTotal: probes.induction_probes.length,
      indBaseCorrect,
      ctrlTotal: probes.control_probes.length,
      ctrlBaseCorrect,
      heads: cloneHeads(stats),
    },
  });
}

ctx.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  const req = ev.data;
  activeToken += 1;
  const token = activeToken;
  const fail = (err: unknown) => {
    if (token !== activeToken) return;
    ctx.postMessage({
      kind: "error",
      requestId: req.requestId,
      runId: req.runId,
      specimenId: req.specimenId,
      message: err instanceof Error ? err.message : String(err),
    });
  };
  if (req.kind === "scan100") {
    runScan100(req, token).catch(fail);
  } else if (req.kind === "full8") {
    runFull8(req, token).catch(fail);
  }
};

// Handshake: tells the main thread the worker script actually loaded and the
// module evaluated (used to bound startup time in weak/offline networks).
ctx.postMessage({ kind: "ready" });
