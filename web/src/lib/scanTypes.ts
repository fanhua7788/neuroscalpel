import type { HeadRef } from "../engine";

export type SpecimenId = "memory" | "clock";

export interface InductionCell {
  track: "induction";
  index: number;
  probeIdx: number;
  testIdx: number;
  predPos: number;
  targetTok: number;
  baseTop1: number;
  baseProb: number;
  baseOk: boolean;
  afterTop1: number;
  afterProb: number;
  afterOk: boolean;
  flipped: boolean;
}

export interface ControlCell {
  track: "control";
  index: number;
  probeIdx: number;
  controlId: string;
  nPositions: number;
  baseAllOk: boolean;
  afterAllOk: boolean;
  kept: boolean;
  flippedPositions: number[];
  baseMeanProb: number;
  afterMeanProb: number;
  worstPos: number;
  worstTargetTok: number;
  worstBaseProb: number;
  worstAfterProb: number;
  worstAfterTop1: number;
  worstDropPp: number;
}

export type ProbeCell = InductionCell | ControlCell;

export interface ScanSummary {
  elapsedMs: number;
  forwardCount: number;
  indTotal: number;
  indBaseCorrect: number;
  indFlipped: number;
  indNoEffect: number;
  indBaseWrong: number;
  ctrlTotal: number;
  ctrlBaseCorrect: number;
  ctrlKept: number;
  ctrlHarmed: number;
  ctrlPoints: number;
  ctrlFlippedPoints: number;
  ctrlMeanAbsChangePp: number;
  ctrlMaxDropPp: number;
}

export interface HeadStat {
  head: string;
  indFlipped: number;
  indBaseCorrect: number;
  indMeanSignedDropPp: number;
  ctrlKept: number;
  ctrlHarmed: number;
  ctrlFlippedPoints: number;
  ctrlMeanAbsChangePp: number;
}

export interface Full8Progress {
  doneProbes: number;
  totalProbes: number;
  indDone: number;
  ctrlDone: number;
  ctrlPoints: number;
  indBaseCorrect: number;
  ctrlBaseCorrect: number;
  heads: HeadStat[];
}

export interface Full8Result {
  elapsedMs: number;
  forwardCount: number;
  indTotal: number;
  indBaseCorrect: number;
  ctrlTotal: number;
  ctrlBaseCorrect: number;
  heads: HeadStat[];
}

export interface Scan100Request {
  kind: "scan100";
  requestId: number;
  runId: string;
  specimenId: SpecimenId;
  zeroHeads?: HeadRef[];
  headScales?: Record<string, number>;
}

export interface Full8Request {
  kind: "full8";
  requestId: number;
  runId: string;
  specimenId: SpecimenId;
}

export type WorkerRequest = Scan100Request | Full8Request;

export type WorkerResponse =
  | {
      kind: "ready";
    }
  | {
      kind: "scan100:cell";
      requestId: number;
      runId: string;
      specimenId: SpecimenId;
      cell: ProbeCell;
    }
  | {
      kind: "scan100:done";
      requestId: number;
      runId: string;
      specimenId: SpecimenId;
      summary: ScanSummary;
    }
  | {
      kind: "full8:progress";
      requestId: number;
      runId: string;
      specimenId: SpecimenId;
      progress: Full8Progress;
    }
  | {
      kind: "full8:done";
      requestId: number;
      runId: string;
      specimenId: SpecimenId;
      result: Full8Result;
    }
  | {
      kind: "error";
      requestId: number;
      runId: string;
      specimenId: SpecimenId;
      message: string;
    };
