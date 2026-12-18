/**
 * Main-thread client for the batch-scan Web Worker.
 *
 * Every request carries a unique runId + specimenId; the worker echoes both
 * on every response. Responses whose runId/specimenId do not match the
 * pending request are dropped, so a cancelled or stale worker can never
 * overwrite the current specimen's readings.
 *
 * Worker startup is guarded against weak/offline networks: constructor
 * exceptions, script-load/runtime errors (`onerror`), message decoding errors,
 * a startup handshake timeout, and a no-progress watchdog all fail fast,
 * terminate the broken worker, and notify every pending request so the UI can
 * stop its loading animation and offer a retry that boots a fresh worker.
 */

import type { HeadRef } from "../engine";
import type {
  Full8Progress,
  Full8Result,
  ProbeCell,
  ScanSummary,
  SpecimenId,
  WorkerRequest,
  WorkerResponse,
} from "./scanTypes";

export interface Scan100Callbacks {
  onCell?: (cell: ProbeCell) => void;
  onDone?: (summary: ScanSummary) => void;
  onError?: (message: string) => void;
}

export interface Full8Callbacks {
  onProgress?: (progress: Full8Progress) => void;
  onDone?: (result: Full8Result) => void;
  onError?: (message: string) => void;
}

interface Pending {
  runId: string;
  specimenId: SpecimenId;
  generation: number;
  scan?: Scan100Callbacks;
  full8?: Full8Callbacks;
}

interface RunHandle {
  runId: string;
  cancel: () => void;
}

// Startup handshake must arrive within this window (script load + module eval).
const WORKER_STARTUP_TIMEOUT_MS = 10_000;
// Any single request must produce at least one worker message within this
// window (covers stalled asset fetches inside the worker).
const WORKER_STALL_TIMEOUT_MS = 20_000;

function describeError(err: unknown): string {
  if (err instanceof Error) return err.message || err.name;
  if (typeof err === "string") return err;
  try {
    return JSON.stringify(err);
  } catch {
    return String(err);
  }
}

// Page-wide strictly increasing sequence so every worker batch gets a fresh,
// monotonically increasing runId even across client instances / quick resets.
let globalRunSeq = 0;

export function nextScanRunId(specimenId: SpecimenId = "memory", tag?: string): string {
  globalRunSeq += 1;
  const seq = String(globalRunSeq).padStart(6, "0");
  return tag ? `${specimenId}-${tag}-${seq}` : `${specimenId}-${seq}`;
}

export class ScanClient {
  private worker: Worker | null = null;
  private nextId = 1;
  private generation = 0;
  private pending = new Map<number, Pending>();
  private readonly specimenId: SpecimenId;
  private ready = false;
  private startupTimer: ReturnType<typeof setTimeout> | null = null;
  private stallTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(specimenId: SpecimenId = "memory") {
    this.specimenId = specimenId;
  }

  private nextRunId(): string {
    return nextScanRunId(this.specimenId, "scan");
  }

  private clearStartupTimer(): void {
    if (this.startupTimer != null) {
      clearTimeout(this.startupTimer);
      this.startupTimer = null;
    }
  }

  private clearStallTimer(): void {
    if (this.stallTimer != null) {
      clearTimeout(this.stallTimer);
      this.stallTimer = null;
    }
  }

  private clearTimers(): void {
    this.clearStartupTimer();
    this.clearStallTimer();
  }

  private armStallTimer(worker: Worker): void {
    this.clearStallTimer();
    if (this.pending.size === 0) return;
    this.stallTimer = setTimeout(() => {
      if (this.worker !== worker) return;
      if (this.pending.size === 0) return;
      this.failAll(
        `Worker 无响应（${Math.round(WORKER_STALL_TIMEOUT_MS / 1000)} 秒内未返回任何进度，可能弱网或断网）`,
        worker,
      );
    }, WORKER_STALL_TIMEOUT_MS);
  }

  private ensureWorker(): Worker | null {
    if (this.worker) return this.worker;
    let worker: Worker;
    try {
      worker = new Worker(new URL("../workers/scan.worker.ts", import.meta.url), {
        type: "module",
      });
    } catch (err) {
      this.failAll(`无法创建批量推理 Worker：${describeError(err)}`);
      return null;
    }
    this.worker = worker;
    this.ready = false;
    worker.onmessage = (ev: MessageEvent<WorkerResponse>) => this.handle(worker, ev.data);
    worker.onerror = (ev: ErrorEvent) => {
      ev.preventDefault?.();
      const raw = typeof ev?.message === "string" ? ev.message.trim() : "";
      const detail =
        raw && raw !== "Script error." ? `Worker 脚本加载或运行失败：${raw}` : "Worker 脚本加载失败（可能弱网或断网）";
      this.failAll(detail, worker);
    };
    worker.onmessageerror = () => {
      this.failAll("Worker 返回消息无法解析", worker);
    };
    this.startupTimer = setTimeout(() => {
      if (this.worker !== worker || this.ready) return;
      this.failAll(
        `Worker 启动超时（${Math.round(WORKER_STARTUP_TIMEOUT_MS / 1000)} 秒内未就绪，可能弱网或断网）`,
        worker,
      );
    }, WORKER_STARTUP_TIMEOUT_MS);
    return worker;
  }

  private markReady(worker: Worker): void {
    if (this.worker !== worker) return;
    this.ready = true;
    this.clearStartupTimer();
  }

  private failAll(message: string, source?: Worker): void {
    if (source && this.worker !== source) return;
    const entries = Array.from(this.pending.values());
    this.pending.clear();
    this.clearTimers();
    this.ready = false;
    this.generation += 1;
    const worker = this.worker;
    this.worker = null;
    try {
      worker?.terminate();
    } catch {
      // ignore termination errors from an already-dead worker
    }
    for (const entry of entries) {
      entry.scan?.onError?.(message);
      entry.full8?.onError?.(message);
    }
  }

  private handle(worker: Worker, msg: WorkerResponse): void {
    if (this.worker !== worker) return;
    if (msg.kind === "ready") {
      this.markReady(worker);
      return;
    }
    // Any real message proves the worker script loaded and is alive.
    this.markReady(worker);
    const entry = this.pending.get(msg.requestId);
    if (!entry) {
      if (this.pending.size === 0) this.clearStallTimer();
      return;
    }
    // Stale / cross-specimen / pre-reset responses are hard-ignored.
    if (
      entry.generation !== this.generation ||
      entry.runId !== msg.runId ||
      entry.specimenId !== msg.specimenId
    ) {
      return;
    }
    if (msg.kind === "scan100:cell") {
      entry.scan?.onCell?.(msg.cell);
    } else if (msg.kind === "scan100:done") {
      this.pending.delete(msg.requestId);
      entry.scan?.onDone?.(msg.summary);
    } else if (msg.kind === "full8:progress") {
      entry.full8?.onProgress?.(msg.progress);
    } else if (msg.kind === "full8:done") {
      this.pending.delete(msg.requestId);
      entry.full8?.onDone?.(msg.result);
    } else if (msg.kind === "error") {
      this.pending.delete(msg.requestId);
      entry.scan?.onError?.(msg.message);
      entry.full8?.onError?.(msg.message);
    }
    if (this.pending.size > 0) this.armStallTimer(worker);
    else this.clearStallTimer();
  }

  /** Returns a handle with runId + cancel function (terminates the worker). */
  runScan100(
    req: {
      zeroHeads?: HeadRef[];
      headScales?: Record<string, number>;
      specimenId?: SpecimenId;
      runId?: string;
    },
    callbacks: Scan100Callbacks,
  ): RunHandle {
    const requestId = this.nextId++;
    const runId = req.runId ?? this.nextRunId();
    const specimenId = req.specimenId ?? this.specimenId;
    this.pending.set(requestId, {
      runId,
      specimenId,
      generation: this.generation,
      scan: callbacks,
    });
    const message: WorkerRequest = {
      kind: "scan100",
      requestId,
      runId,
      specimenId,
      zeroHeads: req.zeroHeads,
      headScales: req.headScales,
    };
    const worker = this.ensureWorker();
    if (!worker) {
      return { runId, cancel: () => {} };
    }
    try {
      worker.postMessage(message);
      this.armStallTimer(worker);
    } catch (err) {
      this.failAll(`Worker 启动失败：${describeError(err)}`, worker);
    }
    return {
      runId,
      cancel: () => {
        this.pending.delete(requestId);
        this.cancel();
      },
    };
  }

  runFull8(
    callbacks: Full8Callbacks,
    req?: { specimenId?: SpecimenId; runId?: string },
  ): RunHandle {
    const requestId = this.nextId++;
    const runId = req?.runId ?? this.nextRunId();
    const specimenId = req?.specimenId ?? this.specimenId;
    this.pending.set(requestId, {
      runId,
      specimenId,
      generation: this.generation,
      full8: callbacks,
    });
    const message: WorkerRequest = { kind: "full8", requestId, runId, specimenId };
    const worker = this.ensureWorker();
    if (!worker) {
      return { runId, cancel: () => {} };
    }
    try {
      worker.postMessage(message);
      this.armStallTimer(worker);
    } catch (err) {
      this.failAll(`Worker 启动失败：${describeError(err)}`, worker);
    }
    return {
      runId,
      cancel: () => {
        this.pending.delete(requestId);
        this.cancel();
      },
    };
  }

  cancel(): void {
    // Bump the generation first so any already-queued worker message from the
    // old batch can never reach a callback, even before the new batch starts.
    this.generation += 1;
    this.pending.clear();
    this.clearTimers();
    this.ready = false;
    const worker = this.worker;
    this.worker = null;
    try {
      worker?.terminate();
    } catch {
      // ignore
    }
  }

  dispose(): void {
    this.cancel();
  }
}
