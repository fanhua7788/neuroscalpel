import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type {
  ForwardResult,
  ModelMetaLike,
  NeuroScalpelEngine,
} from "../engine";
import { formatPct, formatSignedPp, summarize } from "../lib/analysis";
import type { CasesFile } from "../lib/scene";
import { CONTROL_CASE_ID, parseHeadId } from "../lib/scene";
import type { EvalProbesFile } from "../lib/probes";
import { HEAD_LABELS, buildSandboxOptions, getMarkovRule } from "../lib/probes";
import type {
  ControlCell,
  Full8Progress,
  Full8Result,
  InductionCell,
  ScanSummary,
} from "../lib/scanTypes";
import { ScanClient, nextScanRunId } from "../lib/scanClient";
import type { TokenAppearance } from "../lib/tokens";
import { formatToken } from "../lib/tokens";
import { useReportLog } from "../lib/report";
import type { ArcTone } from "./ProbeStrip";
import { ProbeStrip } from "./ProbeStrip";
import { FullSpectrum32 } from "./FullSpectrum32";
import { ProbeScanGrid } from "./ProbeScanGrid";
import { Full8Heatmap } from "./Full8Heatmap";
import { TokenFace } from "./TokenFace";

export interface ResearchInjection {
  tokens: number[];
  predPos: number;
  label: string;
  nonce: number;
}

interface SandboxProps {
  engine: NeuroScalpelEngine;
  casesFile: CasesFile;
  probes: EvalProbesFile;
  meta: ModelMetaLike;
  appearance: TokenAppearance;
  recordForwardMs?: (ms: number) => void;
  injected?: ResearchInjection | null;
}

const N_PROBES = 50;

const PRESET_OVERLOAD: Record<string, number> = { L1H3: 0, L1H0: 2.5 };
const PRESET_REVERSE: Record<string, number> = { L1H3: -1 };

interface ParamSnapshot {
  scales: Record<string, number>;
  tokens: number[];
  caseKey: string;
  predPos: number;
  targetTok: number;
  optionLabel: string;
}

interface QuickState {
  status: "idle" | "running" | "done" | "cancelled" | "error";
  indCells: Array<InductionCell | null>;
  ctrlCells: Array<ControlCell | null>;
  summary: ScanSummary | null;
  error: string | null;
  note: string;
  snapshot?: ParamSnapshot;
}

interface Full8State {
  status: "idle" | "running" | "done" | "cancelled" | "error";
  progress: Full8Progress | null;
  result: Full8Result | null;
  error: string | null;
  snapshot?: ParamSnapshot;
}

function scalesKey(scales: Record<string, number>): string {
  return HEAD_LABELS.map((h) => `${h}:${(scales[h] ?? 1).toFixed(2)}`).join("|");
}

function snapshotScalesText(scales: Record<string, number>): string {
  const parts: string[] = [];
  for (const h of HEAD_LABELS) {
    const v = scales[h] ?? 1;
    if (Math.abs(v - 1) > 1e-9) parts.push(`${h}=${v.toFixed(2)}×`);
  }
  return parts.length ? parts.join(" · ") : "全头 1.00×";
}

function snapshotMatches(snap: ParamSnapshot | undefined, current: ParamSnapshot): boolean {
  if (!snap) return true;
  return (
    snap.caseKey === current.caseKey &&
    snap.predPos === current.predPos &&
    snap.targetTok === current.targetTok &&
    snap.tokens.length === current.tokens.length &&
    snap.tokens.every((t, i) => t === current.tokens[i]) &&
    scalesKey(snap.scales) === scalesKey(current.scales)
  );
}

function maskClues(text: string, reveal: boolean): string {
  if (reveal) return text;
  return text
    .replace(/剪\s*L1H0\s*\+\s*L1H3\s*稳定/g, "含挑战线索（展开查看）")
    .replace(/L1H0\s*\+\s*L1H3/g, "挑战线索");
}

function emptyCells<T>(n: number): Array<T | null> {
  return new Array<T | null>(n).fill(null);
}

function scaleTag(v: number): { text: string; cls: string } {
  if (Math.abs(v) < 1e-9) return { text: "切除", cls: "cut" };
  if (v < -1e-9) return { text: "反向极化", cls: "reverse" };
  if (Math.abs(v - 1) < 0.03) return { text: "正常", cls: "normal" };
  if (v > 1) return { text: "过载", cls: "over" };
  return { text: "衰减", cls: "under" };
}

function presetMatches(scales: Record<string, number>, preset: Record<string, number>): boolean {
  for (const h of HEAD_LABELS) {
    const want = preset[h] ?? 1;
    if (Math.abs((scales[h] ?? 1) - want) > 1e-9) return false;
  }
  return true;
}

/** 32-pattern picker: click any pattern to replace the chosen token position. */
function TokenPickerModal({
  pos,
  currentTok,
  appearance,
  vocabSize,
  onPick,
  onClose,
}: {
  pos: number;
  currentTok: number;
  appearance: TokenAppearance;
  vocabSize: number;
  onPick: (tok: number) => void;
  onClose: () => void;
}) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        className="modal-panel tp-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="tp-title"
      >
        <div className="modal-head">
          <div>
            <div className="modal-kicker">TOKEN REPLACEMENT · 32 图案选盘</div>
            <h2 id="tp-title">
              替换第 {pos + 1} 位词元（当前：
              {formatToken(currentTok, appearance)}）
            </h2>
          </div>
          <button type="button" className="modal-close" onClick={onClose} aria-label="关闭选盘">
            ×
          </button>
        </div>
        <div className="modal-body">
          <div className="tp-grid" role="group" aria-label="32 个词元候选">
            {Array.from({ length: vocabSize }, (_, tok) => (
              <button
                key={tok}
                type="button"
                className={`tp-item${tok === currentTok ? " is-current" : ""}`}
                aria-pressed={tok === currentTok}
                onClick={() => onPick(tok)}
                title={`#${tok} ${formatToken(tok, appearance)}`}
              >
                <TokenFace token={tok} appearance={appearance} size="sm" />
              </button>
            ))}
          </div>
          <p className="tp-note">
            点击任意图案立即替换该位置词元；浏览器本地推理（pure-TS 引擎）会当场重算整套注意力、Logits
            与频谱（实际耗时见右上角浏览器本地实测读数）。编号模式与图案模式操作完全同步。
          </p>
        </div>
      </div>
    </div>
  );
}

export function Sandbox({
  engine,
  casesFile,
  probes,
  meta,
  appearance,
  recordForwardMs,
  injected = null,
}: SandboxProps) {
  const V = engine.config.vocab_size;
  const rule = useMemo(() => getMarkovRule(meta), [meta]);
  const logEvent = useReportLog();
  const options = useMemo(() => {
    const base = buildSandboxOptions(casesFile, probes, rule);
    if (!injected) return base;
    const custom = {
      key: "injected",
      label: `${injected.label}（挑战带入）`,
      group: "cases" as const,
      track: "control" as const,
      tokens: [...injected.tokens],
      predPos: injected.predPos,
      targetTok: rule[injected.tokens[injected.predPos]],
      sourceRef: "挑战 · 第三轮带入输入",
    };
    return [custom, ...base];
  }, [casesFile, probes, rule, injected]);
  const firstOption = options[0];

  const controlCase = useMemo(() => {
    const c = casesFile.cases.find((x) => x.case_id === CONTROL_CASE_ID);
    if (!c) throw new Error(`cases.json 缺少 ${CONTROL_CASE_ID}`);
    return c;
  }, [casesFile]);
  // Causally equivalent shorter prefix for the monitor (T=14 vs T=28) keeps
  // the per-frame budget comfortably inside 60fps alongside the main forward.
  const controlPrefix = useMemo(
    () => controlCase.tokens_clean.slice(0, controlCase.pred_pos + 1),
    [controlCase],
  );

  const [caseKey, setCaseKey] = useState<string>(firstOption.key);
  const [tokens, setTokens] = useState<number[]>(() => [...firstOption.tokens]);
  const tokensRef = useRef<number[]>(tokens);
  const [pickerPos, setPickerPos] = useState<number | null>(null);
  const [questionChanged, setQuestionChanged] = useState(false);
  const [clueRevealed, setClueRevealed] = useState(false);
  const logEventRef = useRef(logEvent);
  logEventRef.current = logEvent;
  const sliderLogTimerRef = useRef<number | null>(null);

  const option = useMemo(
    () => options.find((o) => o.key === caseKey) ?? firstOption,
    [options, caseKey, firstOption],
  );
  const predPos = option.predPos;
  const targetTok =
    option.track === "control" ? rule[tokens[predPos] ?? option.tokens[predPos]] : option.targetTok;

  const initScales = useMemo(() => {
    const s: Record<string, number> = {};
    for (const h of HEAD_LABELS) s[h] = 1;
    return s;
  }, []);
  const [scales, setScales] = useState<Record<string, number>>(initScales);
  const scalesRef = useRef<Record<string, number>>(initScales);

  const [result, setResult] = useState<ForwardResult>(() =>
    engine.forward(firstOption.tokens, {}),
  );
  const [controlBaseRes] = useState<ForwardResult>(() => engine.forward(controlPrefix));
  const [controlRes, setControlRes] = useState<ForwardResult>(() => engine.forward(controlPrefix));
  const [forwardMs, setForwardMs] = useState<number | null>(null);
  const [frameMs, setFrameMs] = useState<number | null>(null);
  const [fps, setFps] = useState<number | null>(null);

  const [pinnedHead, setPinnedHead] = useState<string>("L1H3");
  const [hoverHead, setHoverHead] = useState<string | null>(null);
  const [draggingHead, setDraggingHead] = useState<string | null>(null);
  const activeHead = hoverHead ?? draggingHead ?? pinnedHead;

  const [runningScan, setRunningScan] = useState<"none" | "quick" | "full8">("none");
  const [quick, setQuick] = useState<QuickState>({
    status: "idle",
    indCells: [],
    ctrlCells: [],
    summary: null,
    error: null,
    note: "",
  });
  const [full8, setFull8] = useState<Full8State>({
    status: "idle",
    progress: null,
    result: null,
    error: null,
  });

  const rafRef = useRef<number | null>(null);
  const frameTimesRef = useRef<number[]>([]);
  const monitorTickRef = useRef(0);
  const draggingRef = useRef(false);
  const clientRef = useRef<ScanClient | null>(null);
  const cancelScanRef = useRef<(() => void) | null>(null);
  const runningScanRef = useRef<"none" | "quick" | "full8">("none");

  const getClient = useCallback((): ScanClient => {
    if (!clientRef.current) clientRef.current = new ScanClient("memory");
    return clientRef.current;
  }, []);

  const applyState = useCallback(
    (
      nextScales: Record<string, number>,
      nextTokens: number[],
      mode: "live" | "static" | "finalize",
    ) => {
      const headScales: Record<string, number> = {};
      for (const [k, v] of Object.entries(nextScales)) {
        if (Math.abs(v - 1) > 1e-12) headScales[k] = v;
      }
      const t0 = performance.now();
      const res = engine.forward(nextTokens, { headScales });
      const t1 = performance.now();
      setResult(res);
      setForwardMs(t1 - t0);
      recordForwardMs?.(t1 - t0);
      // During a live drag the main forward + 32-ch spectrum always refresh at
      // rAF cadence; the independent fixed-order monitor refreshes every other
      // frame (and immediately on static changes / pointer-up finalize) so the
      // per-frame budget stays comfortably inside 60fps.
      const shouldMonitor =
        mode !== "live" || (monitorTickRef.current++ & 1) === 0;
      if (shouldMonitor) {
        const cRes = engine.forward(controlPrefix, { headScales });
        const t2 = performance.now();
        setControlRes(cRes);
        setFrameMs(t2 - t0);
      }
      if (mode === "live") {
        const now = performance.now();
        const arr = frameTimesRef.current;
        arr.push(now);
        while (arr.length > 30) arr.shift();
        if (arr.length >= 5) {
          const span = arr[arr.length - 1] - arr[0];
          if (span > 0) setFps(((arr.length - 1) * 1000) / span);
        }
      } else if (mode === "static") {
        frameTimesRef.current = [];
        setFps(null);
      }
    },
    [engine, controlPrefix, recordForwardMs],
  );

  // Refs for latest tokens/scales used by callbacks scheduled in rAF.
  const applyStateRef = useRef(applyState);
  applyStateRef.current = applyState;

  // Load an external input injected by Challenge Round 3.
  const injectedNonce = injected?.nonce ?? 0;
  useEffect(() => {
    if (!injected) return;
    cancelPendingRaf();
    setCaseKey("injected");
    setPickerPos(null);
    setQuestionChanged(true);
    tokensRef.current = [...injected.tokens];
    setTokens([...injected.tokens]);
    applyStateRef.current(scalesRef.current, injected.tokens, "static");
    logEvent({
      specimen: "memory",
      view: "自由研究",
      action: "从挑战第三轮带入输入",
      sample: injected.label,
      params: { predPos: injected.predPos, tokens: injected.tokens },
      status: "已载入",
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [injectedNonce]);

  useEffect(() => {
    const onPointerUp = () => {
      if (draggingRef.current) {
        draggingRef.current = false;
        applyStateRef.current(scalesRef.current, tokensRef.current, "finalize");
      }
      setDraggingHead(null);
    };
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("pointercancel", onPointerUp);
    return () => {
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
      if (rafRef.current != null) cancelAnimationFrame(rafRef.current);
      if (sliderLogTimerRef.current != null) window.clearTimeout(sliderLogTimerRef.current);
      cancelScanRef.current?.();
      clientRef.current?.dispose();
    };
  }, []);

  const currentContextRef = useRef({ caseKey, predPos, targetTok, optionLabel: option.label });
  currentContextRef.current = {
    caseKey,
    predPos,
    targetTok,
    optionLabel: option.label,
  };

  function cancelPendingRaf() {
    if (rafRef.current != null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  }

  const commitTokens = useCallback((nextTokens: number[]) => {
    cancelPendingRaf();
    tokensRef.current = nextTokens;
    setTokens(nextTokens);
    applyStateRef.current(scalesRef.current, nextTokens, "static");
  }, []);

  const handleSliderChange = (id: string, value: number) => {
    const next = { ...scalesRef.current, [id]: value };
    scalesRef.current = next;
    setScales(next);
    setPinnedHead(id);
    if (rafRef.current == null) {
      rafRef.current = requestAnimationFrame(() => {
        rafRef.current = null;
        applyStateRef.current(scalesRef.current, tokensRef.current, "live");
      });
    }
    if (sliderLogTimerRef.current != null) window.clearTimeout(sliderLogTimerRef.current);
    sliderLogTimerRef.current = window.setTimeout(() => {
      const ctx = currentContextRef.current;
      logEventRef.current({
        specimen: "memory",
        view: "自由研究",
        action: "连续推杆调整",
        sample: ctx.caseKey,
        params: {
          head: id,
          value,
          scales: { ...scalesRef.current },
          predPos: ctx.predPos,
          targetTok: ctx.targetTok,
          tokens: [...tokensRef.current],
        },
        status: "参数快照",
      });
    }, 350);
  };

  const setHeadScaleImmediate = (id: string, value: number) => {
    cancelPendingRaf();
    const next = { ...scalesRef.current, [id]: value };
    scalesRef.current = next;
    setScales(next);
    applyStateRef.current(next, tokensRef.current, "static");
  };

  const applyPreset = (preset: Record<string, number>) => {
    cancelPendingRaf();
    const next: Record<string, number> = {};
    for (const h of HEAD_LABELS) next[h] = preset[h] ?? 1;
    scalesRef.current = next;
    setScales(next);
    if (preset.L1H3 !== undefined) setPinnedHead("L1H3");
    applyStateRef.current(next, tokensRef.current, "static");
    logEvent({
      specimen: "memory",
      view: "自由研究",
      action: "应用一键预设",
      sample: option.key,
      params: { preset: next, tokens: [...tokensRef.current], predPos },
      status: "已应用",
    });
  };

  const selectCase = (key: string) => {
    const opt = options.find((o) => o.key === key);
    if (!opt) return;
    setCaseKey(key);
    setPickerPos(null);
    setQuestionChanged(true);
    commitTokens([...opt.tokens]);
    logEvent({
      specimen: "memory",
      view: "自由研究",
      action: "切换输入题",
      sample: opt.key,
      params: { predPos: opt.predPos, targetTok: opt.targetTok },
      status: "已改题",
    });
  };

  const pickRandom = () => {
    if (options.length <= 1) return;
    let idx = Math.floor(Math.random() * options.length);
    if (options[idx].key === caseKey) {
      idx = (idx + 1 + Math.floor(Math.random() * (options.length - 1))) % options.length;
    }
    selectCase(options[idx].key);
  };

  const resetEdits = () => {
    setPickerPos(null);
    setQuestionChanged(false);
    commitTokens([...option.tokens]);
  };

  const editCount = useMemo(() => {
    let n = 0;
    const len = Math.max(tokens.length, option.tokens.length);
    for (let i = 0; i < len; i++) {
      if (tokens[i] !== option.tokens[i]) n++;
    }
    return n;
  }, [tokens, option.tokens]);

  const onPickToken = (tok: number) => {
    if (pickerPos == null) return;
    const next = tokensRef.current.slice();
    next[pickerPos] = tok;
    const pos = pickerPos;
    setPickerPos(null);
    setQuestionChanged(true);
    commitTokens(next);
    logEvent({
      specimen: "memory",
      view: "自由研究",
      action: "活体改词",
      sample: option.key,
      params: { pos, token: tok, predPos, scales: { ...scalesRef.current } },
    });
  };

  const tokenBaseRes = useMemo(() => engine.forward(tokens), [engine, tokens]);
  const mainSum = useMemo(
    () => summarize(result, predPos, targetTok, V),
    [result, predPos, targetTok, V],
  );
  const baseSum = useMemo(
    () => summarize(tokenBaseRes, predPos, targetTok, V),
    [tokenBaseRes, predPos, targetTok, V],
  );
  const controlSum = useMemo(
    () => summarize(controlRes, controlCase.pred_pos, controlCase.target_tok, V),
    [controlRes, controlCase, V],
  );
  const controlBaseSum = useMemo(
    () => summarize(controlBaseRes, controlCase.pred_pos, controlCase.target_tok, V),
    [controlBaseRes, controlCase, V],
  );

  const controlDropPp = (controlBaseSum.targetProb - controlSum.targetProb) * 100;
  const controlAlarm =
    controlSum.top1Token !== controlCase.target_tok || controlDropPp > 10;
  const controlCaution = !controlAlarm && controlDropPp > 5;

  const activeScale = scales[activeHead] ?? 1;
  let arcTone: ArcTone = "cyan";
  let arcDashed = false;
  let arcBoost = Math.abs(activeScale);
  if (Math.abs(activeScale) < 1e-9) {
    arcTone = "red";
    arcDashed = true;
    arcBoost = 0;
  } else if (activeScale < 0) {
    arcTone = "amber";
    arcDashed = true;
  } else if (activeScale > 1.05) {
    arcTone = "amber";
  }

  const activeRef = parseHeadId(activeHead);

  const currentSnapshot: ParamSnapshot = {
    scales: { ...scales },
    tokens: [...tokens],
    caseKey,
    predPos,
    targetTok,
    optionLabel: option.label,
  };
  const quickStale = !snapshotMatches(quick.snapshot, currentSnapshot);
  const full8Stale = !snapshotMatches(full8.snapshot, currentSnapshot);

  // ---- Worker batch checkups ----
  const cancelAnyScan = () => {
    cancelScanRef.current?.();
    cancelScanRef.current = null;
    const kind = runningScanRef.current;
    if (kind === "full8") {
      if (full8.status === "running") {
        logEvent({
          specimen: "memory",
          view: "自由研究",
          action: "取消全 8 单头扫描",
          sample: caseKey,
          params: {
            snapshot: full8.snapshot
              ? { tokens: full8.snapshot.tokens, scales: full8.snapshot.scales }
              : null,
          },
          result: { doneProbes: full8.progress?.doneProbes ?? 0 },
          status: "已取消",
        });
      }
      setFull8((prev) => (prev.status === "running" ? { ...prev, status: "cancelled" } : prev));
    } else if (kind === "quick") {
      if (quick.status === "running") {
        const lit =
          quick.indCells.filter(Boolean).length + quick.ctrlCells.filter(Boolean).length;
        logEvent({
          specimen: "memory",
          view: "自由研究",
          action: "取消快速验证（50+50 样本）",
          sample: caseKey,
          params: { note: quick.note },
          result: { lit },
          status: "已取消",
        });
      }
      setQuick((prev) => (prev.status === "running" ? { ...prev, status: "cancelled" } : prev));
    }
    runningScanRef.current = "none";
    setRunningScan("none");
  };

  const startQuickScan = () => {
    cancelAnyScan();
    const client = getClient();
    const headScales: Record<string, number> = {};
    for (const [k, v] of Object.entries(scalesRef.current)) {
      if (Math.abs(v - 1) > 1e-12) headScales[k] = v;
    }
    const parts: string[] = [];
    const zeroHeads = HEAD_LABELS.filter((h) => Math.abs(scalesRef.current[h]) < 1e-12);
    if (zeroHeads.length > 0) parts.push(`0× ${zeroHeads.join("+")}`);
    const scaled = HEAD_LABELS.filter(
      (h) => Math.abs(scalesRef.current[h]) >= 1e-12 && Math.abs(scalesRef.current[h] - 1) > 1e-12,
    );
    if (scaled.length > 0)
      parts.push(scaled.map((h) => `${h}=${scalesRef.current[h].toFixed(2)}×`).join(" · "));
    const note = parts.length ? `当前推杆：${parts.join("；")}` : "当前全部推杆为 1.0×（等同基线）";
    const snap: ParamSnapshot = {
      ...currentSnapshot,
      scales: { ...scalesRef.current },
      tokens: [...tokensRef.current],
    };

    setQuick({
      status: "running",
      indCells: emptyCells<InductionCell>(N_PROBES),
      ctrlCells: emptyCells<ControlCell>(N_PROBES),
      summary: null,
      error: null,
      note,
      snapshot: snap,
    });
    runningScanRef.current = "quick";
    setRunningScan("quick");
    const runId = nextScanRunId("memory", "quick");
    logEvent({
      specimen: "memory",
      view: "自由研究",
      action: "快速验证当前状态（50+50 样本）",
      sample: caseKey,
      params: { headScales, predPos, tokens: [...tokensRef.current], runId, specimenId: "memory" },
      status: "开始",
    });
    const handle = client.runScan100(
      { headScales, runId, specimenId: "memory" },
      {
        onCell: (cell) => {
          setQuick((prev) => {
            if (prev.status !== "running") return prev;
            if (cell.track === "induction") {
              const next = prev.indCells.slice();
              if (cell.index >= 0 && cell.index < N_PROBES) next[cell.index] = cell;
              return { ...prev, indCells: next };
            }
            const next = prev.ctrlCells.slice();
            if (cell.index >= 0 && cell.index < N_PROBES) next[cell.index] = cell;
            return { ...prev, ctrlCells: next };
          });
        },
        onDone: (summary) => {
          cancelScanRef.current = null;
          runningScanRef.current = "none";
          setRunningScan("none");
          setQuick((prev) => ({ ...prev, status: "done", summary }));
          logEvent({
            specimen: "memory",
            view: "自由研究",
            action: "快速验证完成（50+50 样本）",
            sample: caseKey,
            params: { headScales, predPos, tokens: [...tokensRef.current], runId, specimenId: "memory" },
            result: {
              indFlipped: summary.indFlipped,
              indBaseCorrect: summary.indBaseCorrect,
              ctrlKept: summary.ctrlKept,
              ctrlBaseCorrect: summary.ctrlBaseCorrect,
              elapsedMs: Number(summary.elapsedMs.toFixed(1)),
            },
            denominators: {
              inductionBaseCorrect: summary.indBaseCorrect,
              controlBaseCorrect: summary.ctrlBaseCorrect,
            },
            status: "完成",
          });
        },
        onError: (message) => {
          cancelScanRef.current = null;
          runningScanRef.current = "none";
          setRunningScan("none");
          setQuick((prev) => ({ ...prev, status: "error", error: message }));
        },
      },
    );
    cancelScanRef.current = handle.cancel;
  };

  const startFull8 = () => {
    cancelAnyScan();
    const client = getClient();
    const snap: ParamSnapshot = {
      ...currentSnapshot,
      scales: { ...scalesRef.current },
      tokens: [...tokensRef.current],
    };
    setFull8({ status: "running", progress: null, result: null, error: null, snapshot: snap });
    runningScanRef.current = "full8";
    setRunningScan("full8");
    const runId = nextScanRunId("memory", "full8");
    logEvent({
      specimen: "memory",
      view: "自由研究",
      action: "全 8 单头完整解剖开始",
      sample: caseKey,
      params: {
        predPos,
        tokens: [...tokensRef.current],
        scales: { ...scalesRef.current },
        runId,
        specimenId: "memory",
      },
      status: "开始",
    });
    const handle = client.runFull8(
      {
        onProgress: (progress) => {
          setFull8((prev) => (prev.status === "running" ? { ...prev, progress } : prev));
        },
        onDone: (result) => {
          cancelScanRef.current = null;
          runningScanRef.current = "none";
          setRunningScan("none");
          setFull8((prev) => ({ ...prev, status: "done", result, progress: null, error: null }));
          logEvent({
            specimen: "memory",
            view: "自由研究",
            action: "全 8 单头完整解剖完成",
            sample: caseKey,
            params: {
              predPos,
              tokens: [...tokensRef.current],
              scales: { ...scalesRef.current },
              runId,
              specimenId: "memory",
            },
            result: {
              forwardCount: result.forwardCount,
              elapsedMs: Number(result.elapsedMs.toFixed(1)),
              heads: result.heads.map((h) => ({
                head: h.head,
                indFlipped: h.indFlipped,
                indBaseCorrect: h.indBaseCorrect,
                ctrlKept: h.ctrlKept,
                ctrlBaseCorrect: result.ctrlBaseCorrect,
              })),
            },
            denominators: {
              inductionBaseCorrect: result.indBaseCorrect,
              controlBaseCorrect: result.ctrlBaseCorrect,
            },
            status: "完成",
          });
        },
        onError: (message) => {
          cancelScanRef.current = null;
          runningScanRef.current = "none";
          setRunningScan("none");
          setFull8((prev) => ({ ...prev, status: "error", error: message }));
        },
      },
      { runId, specimenId: "memory" },
    );
    cancelScanRef.current = handle.cancel;
  };

  const allOnes = presetMatches(scales, {});
  const quickLit = useMemo(() => {
    let n = 0;
    for (const c of quick.indCells) if (c) n++;
    for (const c of quick.ctrlCells) if (c) n++;
    return n;
  }, [quick.indCells, quick.ctrlCells]);

  const full8Progress = full8.progress;
  const full8Heads = full8.result?.heads ?? full8Progress?.heads ?? null;
  const full8Done = full8Progress?.doneProbes ?? 0;
  const full8Total = full8Progress?.totalProbes ?? 100;
  const hasClueOption = options.some((o) => /L1H0\s*\+\s*L1H3/.test(o.label));

  return (
    <main className="sb-wrap">
      <header className="sb-hero">
        <div className="sb-hero-main">
          <div className="ch-kicker mono">STIMULATION SANDBOX // LIVE ENGINE · 浏览器实测</div>
          <h1 className="sb-title">电刺激沙盒：实时重算的注意力与概率</h1>
          <p className="sb-mission">
            拖动任意推杆：z_h 在 W_O 之前乘以连续增益（-1.0× 反向极化 → 0.0× 切除 → 1.0× 正常 →
            +2.5× 过载）。每一帧都由浏览器本地推理实时重算注意力光弧、32 通道频谱与固定顺序监护条；
            右上角显示浏览器本地实测耗时与帧率（随设备变化）。
          </p>
        </div>
        <div className="sb-telemetry mono" aria-label="实时性能读数">
          <span>
            主前向 <b>{forwardMs != null ? `${forwardMs.toFixed(2)} ms` : "拖动时显示"}</b>
          </span>
          <span>
            含监护 <b>{frameMs != null ? `${frameMs.toFixed(2)} ms` : "—"}</b>
          </span>
          <span>
            rAF 实测 <b>{fps != null ? `${fps.toFixed(0)} fps` : "拖动时显示"}</b>
          </span>
        </div>
      </header>

      <section className="sb-toolbar panel" aria-label="输入选择与奇观预设">
        {hasClueOption && (
          <details
            className="clue-guard"
            onToggle={(e) => setClueRevealed((e.currentTarget as HTMLDetailsElement).open)}
          >
            <summary>含挑战线索，仍要查看？</summary>
            <div className="clue-guard-body">
              下拉题名 / 对照标签中的 <span className="mono">L1H0+L1H3</span>{" "}
              属于挑战线索；不展开时自动打码，展开后显示原文。
            </div>
          </details>
        )}
        <div className="sb-toolbar-row">
          <label className="sb-select-wrap">
            <span className="sb-select-label">输入序列</span>
            <select
              className="sb-select"
              value={caseKey}
              onChange={(e) => selectCase(e.target.value)}
              aria-label="选择病例或探针"
            >
              <optgroup label="病例（cases.json）">
                {options
                  .filter((o) => o.group === "cases")
                  .map((o) => (
                    <option key={o.key} value={o.key}>
                      {maskClues(o.label, clueRevealed)}
                    </option>
                  ))}
              </optgroup>
              <optgroup label="复制探针（eval_probes.json · 50）">
                {options
                  .filter((o) => o.group === "induction_probes")
                  .map((o) => (
                    <option key={o.key} value={o.key}>
                      {maskClues(o.label, clueRevealed)}
                    </option>
                  ))}
              </optgroup>
              <optgroup label="对照探针（eval_probes.json · 50）">
                {options
                  .filter((o) => o.group === "control_probes")
                  .map((o) => (
                    <option key={o.key} value={o.key}>
                      {maskClues(o.label, clueRevealed)}
                    </option>
                  ))}
              </optgroup>
            </select>
          </label>
          <button type="button" className="sb-btn" onClick={pickRandom}>
            🎲 随机抽题
          </button>
          <button
            type="button"
            className="sb-btn"
            onClick={resetEdits}
            disabled={editCount === 0}
          >
            ↺ 还原原词元{editCount > 0 ? `（已改 ${editCount} 处）` : ""}
          </button>
          <span className="sb-source-note mono">
            {option.sourceRef} · {option.track === "control" ? "固定顺序对照" : "复制规律"} ·
            pred_pos={predPos} · {questionChanged ? "追踪原目标" : "目标"}{" "}
            {formatToken(option.track === "control" ? rule[option.tokens[predPos]] : option.targetTok, appearance)}
          </span>
        </div>
        <div className="sb-toolbar-row sb-presets">
          <span className="sb-presets-label">一键奇观预设</span>
          <button
            type="button"
            className={`sb-preset${presetMatches(scales, PRESET_OVERLOAD) ? " on" : ""}`}
            onClick={() => applyPreset(PRESET_OVERLOAD)}
          >
            ⚡ 过载代偿
            <small>L1H3 = 0.0× · L1H0 = 2.5×</small>
          </button>
          <button
            type="button"
            className={`sb-preset${presetMatches(scales, PRESET_REVERSE) ? " on" : ""}`}
            onClick={() => applyPreset(PRESET_REVERSE)}
          >
            🧲 反向极化
            <small>L1H3 = -1.0×</small>
          </button>
          <button
            type="button"
            className={`sb-preset${allOnes ? " on" : ""}`}
            onClick={() => applyPreset({})}
          >
            ↺ 全部复原
            <small>全头 1.0×</small>
          </button>
        </div>
      </section>

      <div className="sb-grid">
        <div className="sb-left">
          <section className="panel sb-input-panel" aria-label="活体输入编辑">
            <div className="sb-panel-head">
              <div>
                <span className="panel-kicker">LIVE INPUT · 活体输入 · 点击任意图案现场改词</span>
                <div className="sb-panel-sub">
                  当前光弧头：<b className="mono">{activeHead}</b>（增益{" "}
                  <b className="mono">
                    {activeScale < 0 ? "−" : ""}
                    {Math.abs(activeScale).toFixed(2)}×
                  </b>
                  ）· 增益加权可视化（非原始注意力或因果贡献）：亮度按 |增益| 缩放，负增益以虚线/琥珀色并单独标负号
                </div>
              </div>
              {questionChanged ? (
                <span className="sb-hit-badge neutral">实时预测 · 已改题</span>
              ) : (
                <span className={`sb-hit-badge${mainSum.top1Token === targetTok ? " ok" : " warn"}`}>
                  {mainSum.top1Token === targetTok ? "预测命中目标" : "预测偏离目标"}
                </span>
              )}
            </div>

            <div className="sb-scroll-x">
              <ProbeStrip
                tokens={tokens}
                predPos={predPos}
                appearance={appearance}
                attention={result}
                headRef={activeRef}
                headLabel={activeHead}
                arcBoost={arcBoost}
                arcTone={arcTone}
                arcDashed={arcDashed}
                arcWeightNote={`增益加权可视化（非原始注意力或因果贡献）· 增益 ${
                  activeScale < 0 ? "−" : "+"
                }${Math.abs(activeScale).toFixed(2)}×`}
                editable
                onTokenClick={(pos) => setPickerPos(pos)}
                activeEditPos={pickerPos}
                targetLabel={option.track === "control" ? "规则下一位" : "下一个"}
                ariaLabel="可编辑输入序列"
              />
            </div>
            <div className="sb-arc-legend mono">
              <span>
                当前展示：{activeHead} · 增益{" "}
                {activeScale < 0 ? "−" : "+"}
                {Math.abs(activeScale).toFixed(2)}×
              </span>
              <span>增益加权可视化（非原始注意力或因果贡献），负增益单独标负号</span>
            </div>

            <div className="sb-edit-hint">
              <span>点击上方任意图案 → 弹出 32 图案选盘，现场替换该位置词元（引擎立即重算）。</span>
              {option.track === "control" && (
                <span className="sb-edit-hint-amber">
                  固定顺序题：目标随最后一位按 32 环规则实时重算。
                </span>
              )}
            </div>
          </section>

          <section className="panel sb-readout" aria-label="实时预测读数">
            <div className="sb-readout-main">
              <div className="sb-readout-pred">
                <span className="sb-readout-label">当前 Top-1</span>
                <span className="sb-readout-token">
                  <TokenFace token={mainSum.top1Token} appearance={appearance} size="sm" />
                </span>
                <span
                  className={`sb-readout-prob mono${
                    mainSum.top1Token === targetTok ? " ok" : " warn"
                  }`}
                >
                  {formatPct(mainSum.top1Prob)}
                </span>
                <span className="ch-pred-rank mono">第 1 名</span>
              </div>
              <div className="sb-readout-target">
                <span>
                  {questionChanged ? "追踪原目标" : "目标"}{" "}
                  <span className="ch-inline-token">
                    <TokenFace token={targetTok} appearance={appearance} size="xs" />
                  </span>{" "}
                  概率 <b className="mono">{formatPct(mainSum.targetProb)}</b>（第{" "}
                  <b className="mono">{mainSum.targetRank}</b> 名）
                </span>
                <span
                  className={`ch-delta ${
                    mainSum.targetProb < baseSum.targetProb
                      ? "down"
                      : mainSum.targetProb > baseSum.targetProb
                        ? "up"
                        : ""
                  }`}
                >
                  vs 未电刺激 {formatSignedPp((mainSum.targetProb - baseSum.targetProb) * 100)}
                </span>
              </div>
            </div>
            <div className="sb-readout-meta mono">
              {option.key} · T={tokens.length} · pred_pos={predPos} ·{" "}
              {activeScale < 0 ? "反向极化" : Math.abs(activeScale) < 1e-9 ? "已切除" : activeScale > 1 ? "过载" : "正常"}
            </div>
          </section>

          <FullSpectrum32
            result={result}
            predPos={predPos}
            targetTok={targetTok}
            appearance={appearance}
            vocabSize={V}
          />
        </div>

        <div className="sb-right">
          <section className="panel sb-sliders" aria-label="8 头连续电刺激推杆">
            <div className="sb-panel-head">
              <div>
                <span className="panel-kicker">STIMULUS DECK · 8 通道连续电刺激推杆</span>
                <div className="sb-panel-sub">
                  z_h ← z_h × scale（W_O 之前，b_O 保持不动）；拖动推杆 = requestAnimationFrame 节流实时重算
                </div>
              </div>
            </div>
            {[0, 1].map((layer) => (
              <div className="sb-layer-group" key={layer}>
                <div className="sb-layer-label mono">
                  LAYER {layer} · 第 {layer + 1} 层
                </div>
                <div className="sb-sliders-grid">
                  {[0, 1, 2, 3].map((head) => {
                    const id = `L${layer}H${head}`;
                    const value = scales[id] ?? 1;
                    const tag = scaleTag(value);
                    return (
                      <div
                        key={id}
                        className={`sb-slider-row${activeHead === id ? " is-active" : ""}`}
                        onMouseEnter={() => setHoverHead(id)}
                        onMouseLeave={() => setHoverHead((prev) => (prev === id ? null : prev))}
                      >
                        <div className="sb-slider-top">
                          <span className="sb-slider-id mono">{id}</span>
                          <span className={`sb-slider-tag ${tag.cls}`}>{tag.text}</span>
                          <span className="sb-slider-val mono">{value.toFixed(2)}×</span>
                          <button
                            type="button"
                            className="sb-mini-reset"
                            onClick={() => setHeadScaleImmediate(id, 1)}
                            disabled={Math.abs(value - 1) < 1e-12}
                            title="恢复 1.00× 正常"
                            aria-label={`恢复 ${id} 到 1.00×`}
                          >
                            ↺
                          </button>
                        </div>
                        <input
                          type="range"
                          className="sb-range"
                          min={-1}
                          max={2.5}
                          step={0.05}
                          value={value}
                          aria-label={`${id} 连续增益`}
                          aria-valuetext={`${value.toFixed(2)} 倍 ${tag.text}`}
                          onPointerDown={() => {
                            draggingRef.current = true;
                            monitorTickRef.current = 0;
                            setDraggingHead(id);
                            setPinnedHead(id);
                          }}
                          onPointerUp={() => {
                            setDraggingHead(null);
                            setPinnedHead(id);
                          }}
                          onPointerCancel={() => setDraggingHead(null)}
                          onFocus={() => setHoverHead(id)}
                          onBlur={() => {
                            setHoverHead((prev) => (prev === id ? null : prev));
                            setPinnedHead(id);
                          }}
                          onChange={(e) => handleSliderChange(id, Number(e.target.value))}
                        />
                        <div className="sb-slider-scale mono" aria-hidden="true">
                          <span>-1.0 反向</span>
                          <span>0 切除</span>
                          <span>1.0 正常</span>
                          <span>+2.5 过载</span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </section>

          <section
            className={`panel sb-monitor${controlAlarm ? " is-alarm" : controlCaution ? " is-caution" : ""}`}
            aria-label="固定顺序监护条"
          >
            <div className="sb-panel-head">
              <div>
                <span className="panel-kicker">
                  FIXED-ORDER MONITOR · 固定顺序监护条（{CONTROL_CASE_ID}）
                </span>
                <div className="sb-panel-sub">
                  独立监护已知固定顺序题：基础规律被伤到同样飙红警报
                </div>
              </div>
              <span
                className={`sb-monitor-badge ${
                  controlAlarm ? "alarm" : controlCaution ? "caution" : "ok"
                }`}
              >
                {controlAlarm ? "警报" : controlCaution ? "注意" : "正常"}
              </span>
            </div>
            <div className="sb-monitor-bar-wrap">
              <div className="sb-monitor-bar-track">
                <span
                  className="sb-monitor-bar-fill"
                  style={{ width: `${Math.max(1, controlSum.targetProb * 100)}%` }}
                />
                <span
                  className="sb-monitor-bar-mark"
                  style={{ left: `${Math.min(99.5, Math.max(0.5, controlBaseSum.targetProb * 100))}%` }}
                  title={`未电刺激基线 ${formatPct(controlBaseSum.targetProb)}`}
                />
              </div>
              <div className="sb-monitor-nums mono">
                <span>
                  基线 {formatPct(controlBaseSum.targetProb)}
                </span>
                <span className={controlAlarm ? "bad" : controlCaution ? "warn" : "ok"}>
                  当前 {formatPct(controlSum.targetProb)}（{formatSignedPp(-controlDropPp)}）
                </span>
              </div>
            </div>
            <div className="sb-monitor-line">
              <span>
                AI 当前选{" "}
                <span className="ch-inline-token">
                  <TokenFace token={controlSum.top1Token} appearance={appearance} size="xs" />
                </span>{" "}
                <b className="mono">{formatPct(controlSum.top1Prob)}</b> · 目标{" "}
                <span className="ch-inline-token">
                  <TokenFace token={controlCase.target_tok} appearance={appearance} size="xs" />
                </span>{" "}
                第 <b className="mono">{controlSum.targetRank}</b> 名
              </span>
              {controlAlarm && (
                <span className="sb-monitor-alarm-text">
                  警报：固定顺序基础规律受损！降低伤到它的通道增益。
                </span>
              )}
            </div>
            <div className="sb-monitor-mini-strip" aria-hidden="true">
              {controlPrefix.slice(-8).map((tok, i) => (
                <span key={i} className="sb-monitor-chip">
                  <TokenFace token={tok} appearance={appearance} size="xs" />
                </span>
              ))}
              <span className="sb-monitor-chip next">→ ?</span>
            </div>
          </section>

          <section className="panel sb-batch" aria-label="Web Worker 批量体检">
            <div className="sb-panel-head">
              <div>
                <span className="panel-kicker">WEB WORKER BATCH CHECKUP · 批量体检</span>
                <div className="sb-panel-sub">
                  浏览器本地推理：后台 Worker 跑纯 TS 引擎，不阻塞主线程（首次加载仍需联网获取
                  Worker 脚本与静态权重）；两档口径均用 eval_probes.json 固定种子 50+50
                  抽样，并记录开始时的参数快照
                </div>
              </div>
              {runningScan !== "none" && (
                <button type="button" className="sb-cancel-btn" onClick={cancelAnyScan}>
                  ✕ 取消
                </button>
              )}
            </div>

            <div className="sb-batch-actions">
              <button
                type="button"
                className="sb-batch-btn primary"
                onClick={startQuickScan}
                disabled={runningScan !== "none"}
              >
                ⚡ 快速验证当前状态（同一批 50+50 样本，Worker 实算）
              </button>
              <button
                type="button"
                className="sb-batch-btn"
                onClick={startFull8}
                disabled={runningScan !== "none"}
              >
                🧬 全 8 单头完整解剖（900 次前向，Worker 实算）
              </button>
            </div>

            {/* ---- Quick scan ---- */}
            {quick.status !== "idle" && (
              <div className="sb-quick-result">
                <div className="sb-quick-head">
                  <span className="scan-tag">快速验证 · 50+50 固定种子抽样</span>
                  {quickStale && (
                    <span className="sb-stale-badge">上次结果（当前设置已变更）</span>
                  )}
                  <span className="sb-quick-note mono">{quick.note}</span>
                </div>
                {quick.snapshot && quickStale && (
                  <div className="sb-snapshot-note mono">
                    参数快照：{quick.snapshot.optionLabel} · pred_pos={quick.snapshot.predPos} ·
                    推杆 {snapshotScalesText(quick.snapshot.scales)} · tokens[
                    {quick.snapshot.tokens.slice(0, 6).join(",")}
                    {quick.snapshot.tokens.length > 6 ? "…" : ""}]
                  </div>
                )}
                {quick.status === "running" && (
                  <div className="sb-quick-progress mono">
                    正在逐题复算：已点亮 {quickLit}/100 …
                  </div>
                )}
                {quick.status === "cancelled" && (
                  <div className="sb-quick-progress warn">
                    已取消（Worker 已终止）· 已测 {quickLit}/100，以下仅统计已测格
                  </div>
                )}
                {quick.status === "error" && (
                  <div className="sb-error-line sb-error-row" role="alert">
                    <span>
                      {`批量体检失败：${quick.error ?? "批量推理 Worker 未能启动"}。已保留当前推杆与输入配置；请检查网络后重试。`}
                    </span>
                    <button type="button" className="worker-retry-btn" onClick={startQuickScan}>
                      ↻ 联网重试
                    </button>
                  </div>
                )}
                {quick.status === "done" && quick.summary && (
                  <div className="sb-quick-summary">
                    <div className="sb-quick-stat">
                      <span>复制题翻错 / 原本答对</span>
                      <b className="mono ok">
                        {quick.summary.indFlipped} / {quick.summary.indBaseCorrect}
                      </b>
                    </div>
                    <div className="sb-quick-stat">
                      <span>对照题保住 / 原本答对</span>
                      <b className={`mono${quick.summary.ctrlHarmed > 0 ? " warn" : " ok"}`}>
                        {quick.summary.ctrlKept} / {quick.summary.ctrlBaseCorrect}
                      </b>
                    </div>
                    <div className="sb-quick-stat">
                      <span>耗时（Worker 实测）</span>
                      <b className="mono">{(quick.summary.elapsedMs / 1000).toFixed(2)} s</b>
                    </div>
                    <div className="sb-quick-stat">
                      <span>对照逐点平均 |Δp|</span>
                      <b className="mono">{quick.summary.ctrlMeanAbsChangePp.toFixed(2)} pp</b>
                    </div>
                  </div>
                )}
                {(quick.status === "running" ||
                  quick.status === "done" ||
                  quick.status === "cancelled") && (
                  <div className="sb-scroll-x">
                    <ProbeScanGrid
                      appearance={appearance}
                      indCells={
                        quick.indCells.length ? quick.indCells : emptyCells<InductionCell>(N_PROBES)
                      }
                      ctrlCells={
                        quick.ctrlCells.length ? quick.ctrlCells : emptyCells<ControlCell>(N_PROBES)
                      }
                      running={quick.status === "running"}
                      cancelled={quick.status === "cancelled"}
                    />
                  </div>
                )}
              </div>
            )}

            {/* ---- Full 8-head dissection ---- */}
            {full8.status !== "idle" && (
              <div className="sb-full8-result">
                <div className="sb-full8-head">
                  <span className="scan-tag">全 8 单头完整解剖 · 基线 + 8 单头零消融</span>
                  {full8Stale && (
                    <span className="sb-stale-badge">上次结果（当前设置已变更）</span>
                  )}
                  <span className="sb-full8-meta mono">
                    {full8.status === "running" &&
                      `进度 ${full8Done}/${full8Total} 探针 · ${(full8Done * 9)
                        .toString()
                        .padStart(3, "0")}/900 前向`}
                    {full8.status === "done" && full8.result &&
                      `完成 ${full8.result.forwardCount} 次前向 · ${(full8.result.elapsedMs / 1000).toFixed(2)} s`}
                    {full8.status === "cancelled" &&
                      `已取消（已测 ${full8Done}/${full8Total} 探针 · 未测项显示 —）`}
                  </span>
                </div>
                {full8.snapshot && full8Stale && (
                  <div className="sb-snapshot-note mono">
                    参数快照：{full8.snapshot.optionLabel} · pred_pos={full8.snapshot.predPos} ·
                    推杆 {snapshotScalesText(full8.snapshot.scales)} · tokens[
                    {full8.snapshot.tokens.slice(0, 6).join(",")}
                    {full8.snapshot.tokens.length > 6 ? "…" : ""}]
                  </div>
                )}
                {full8.status === "running" && (
                  <div className="ch-progress-bar" aria-label="完整解剖进度条">
                    <span style={{ width: `${(full8Done / Math.max(1, full8Total)) * 100}%` }} />
                  </div>
                )}
                {full8.status === "error" && (
                  <div className="sb-error-line sb-error-row" role="alert">
                    <span>
                      {`完整解剖失败：${full8.error ?? "批量推理 Worker 未能启动"}。已保留当前推杆与输入配置；请检查网络后重试。`}
                    </span>
                    <button type="button" className="worker-retry-btn" onClick={startFull8}>
                      ↻ 联网重试
                    </button>
                  </div>
                )}
                <div className="sb-scroll-x">
                  <Full8Heatmap
                    heads={full8Heads}
                    result={full8.result}
                    ctrlTotal={full8.result?.ctrlTotal ?? probes.control_probes.length}
                    indTotal={full8.result?.indTotal ?? probes.induction_probes.length}
                    progress={full8.progress}
                    status={full8.status}
                  />
                </div>
              </div>
            )}
          </section>
        </div>
      </div>

      {pickerPos != null && (
        <TokenPickerModal
          pos={pickerPos}
          currentTok={tokens[pickerPos]}
          appearance={appearance}
          vocabSize={V}
          onPick={onPickToken}
          onClose={() => setPickerPos(null)}
        />
      )}
    </main>
  );
}
